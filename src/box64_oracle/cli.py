# SPDX-License-Identifier: MIT
"""Single-command CLI for verifying x86_64 instructions against Box64's DynaRec."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .ab import run_ab_harness
from .assembler import (
    AssemblyError,
    build_test_elf,
    generate_seeded_state,
    parse_hex_bytes,
    parse_u64,
    parse_u128,
    parse_u256,
)
from .batch import build_batch_cases, parse_seeds_spec, run_batch
from .fuzzer import fuzz_opcode_gaps, load_opcode_gaps
from .runner import ARCH_PROFILES, RunConfig, resolve_qemu_and_sysroot, run_oracle
from .rv64 import RV64_CPU_PROFILES, parse_rv64_profiles_spec, probe_qemu_cpu_support

YMM_MENTION_RE = re.compile(r"\bymm(?:1[0-5]|[0-9])\b", re.IGNORECASE)


def _parse_kv(items: Sequence[str], flag_name: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"{flag_name} expects NAME=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent_verify_inst.py",
        description=(
            "Assemble an x86_64 instruction or raw hex bytes into a minimal ELF, "
            "execute it under Box64 (+ QEMU-user) with BOX64_DYNAREC_TEST and "
            "BOX64_DYNAREC_DUMP, optionally compare against native x86_64 silicon "
            "or sweep multiple seeds/FP edge cases/MXCSR rounding modes, and emit "
            "a structured JSON pass/fail report."
        ),
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--asm",
        help="x86_64 assembly snippet (Intel syntax by default; separate instructions with ';').",
    )
    src.add_argument(
        "--hex",
        dest="hex_bytes",
        help="Raw x86_64 machine-code bytes in hex (e.g. '48 01 d8' or 'c4e275a8c2').",
    )
    src.add_argument(
        "--fuzz-gaps-from",
        default=None,
        metavar="BOX64_REPO",
        help="Load opcode gaps for --arch from box64-opcode-matrix and fuzz all synthesizable user-mode gaps.",
    )
    src.add_argument(
        "--gaps-json",
        default=None,
        metavar="PATH",
        help="Load pre-computed box64-opcode-matrix gaps JSON file and fuzz all synthesizable user-mode gaps.",
    )
    src.add_argument(
        "--list-rv64-profiles",
        action="store_true",
        help="List named RV64 QEMU CPU profiles and probe local qemu-riscv64 support.",
    )

    p.add_argument(
        "--syntax",
        choices=("intel", "att"),
        default="intel",
        help="Assembly syntax for --asm (default: intel).",
    )
    p.add_argument(
        "--m32",
        "--box32",
        dest="m32",
        action="store_true",
        help="Assemble and link a 32-bit i386 (ELFCLASS32) test binary for Box32 DynaRec verification.",
    )
    p.add_argument(
        "--arch",
        choices=sorted(ARCH_PROFILES.keys()),
        default="arm64",
        help="Target Box64 host architecture (default: arm64).",
    )
    p.add_argument(
        "--box64",
        default=os.environ.get("BOX64_BIN", "box64"),
        help="Path to the Box64 binary (default: $BOX64_BIN or 'box64').",
    )
    p.add_argument(
        "--box64-b",
        default=None,
        help="Optional second Box64 binary for A/B comparison against --box64.",
    )
    p.add_argument(
        "--qemu",
        default=None,
        help="Explicit path to QEMU user-mode binary (auto-detected from --arch by default).",
    )
    p.add_argument(
        "--qemu-cpu",
        default=None,
        help="Optional QEMU -cpu model (e.g. 'rv64,v=true,vlen=256,zba=true,zbb=true,zbs=true,zfa=true').",
    )
    p.add_argument(
        "--rv64-profile",
        choices=sorted(RV64_CPU_PROFILES.keys()),
        default=None,
        help="Named RV64 QEMU CPU extension profile (e.g. vlen128, vlen256, vlen256_zfa, vlen256_zfa_zacas).",
    )
    p.add_argument(
        "--rv64-profiles",
        default=None,
        metavar="SPEC",
        help="Sweep multiple RV64 CPU profiles in A/B harness mode ('default', 'all', or comma-separated names).",
    )
    p.add_argument(
        "--no-qemu",
        action="store_true",
        help="Run Box64 natively without QEMU-user.",
    )
    p.add_argument(
        "--sysroot",
        default=None,
        help="Target sysroot passed to QEMU -L (auto-detected if omitted).",
    )

    # Initial state seeding
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministically seed all GPRs and XMM (or YMM with --seed-avx) registers.",
    )
    p.add_argument(
        "--seed-avx",
        action="store_true",
        help="When seeding (or running --fp-edges), seed full 256-bit YMM registers via vmovdqa.",
    )
    p.add_argument(
        "--reg",
        action="append",
        default=[],
        metavar="REG=HEX",
        help="Set initial 64-bit GPR value (repeatable, e.g. --reg rax=0x1234).",
    )
    p.add_argument(
        "--xmm",
        action="append",
        default=[],
        metavar="XMM=HEX",
        help="Set initial 128-bit XMM value (repeatable, e.g. --xmm xmm0=0x3f800000_3f800000).",
    )
    p.add_argument(
        "--ymm",
        action="append",
        default=[],
        metavar="YMM=HEX",
        help="Set initial 256-bit YMM value (repeatable, e.g. --ymm ymm0=0x...).",
    )
    p.add_argument(
        "--mxcsr",
        default=None,
        help="Initial 32-bit MXCSR value (e.g. 0x1f80).",
    )
    p.add_argument(
        "--scratch-reg",
        default=None,
        help="Point this GPR to the center of a 4KB writable scratch buffer.",
    )

    # Native x86_64 ground-truth comparison
    p.add_argument(
        "--compare-native",
        action="store_true",
        help=(
            "Also execute the exact same ELF natively on the x86_64 host and diff final "
            "GPR, RFLAGS, MXCSR, XMM/YMM, and scratch memory state against Box64 "
            "(catches shared Interpreter+DynaRec bugs)."
        ),
    )
    p.add_argument(
        "--capture-avx",
        action="store_true",
        help="Capture full 256-bit YMM0-YMM15 registers in --compare-native snapshots.",
    )
    p.add_argument(
        "--ignore-mxcsr-flags",
        action="store_true",
        help=(
            "When using --compare-native, mask MXCSR sticky exception bits (0-5: IE/DE/ZE/OE/UE/PE) "
            "while still checking MXCSR control/rounding bits and all register values."
        ),
    )

    # Batch sweep options
    p.add_argument(
        "--seeds",
        default=None,
        metavar="SPEC",
        help="Batch-run across multiple PRNG seeds (e.g. '5' for 0..4, '1,7,42', or '10..15').",
    )
    p.add_argument(
        "--fp-edges",
        action="store_true",
        help="Batch-run curated IEEE-754 FP edge cases (+/-0, normals, subnormals, +/-Inf, qNaN/sNaN, int bounds).",
    )
    p.add_argument(
        "--fp-precision",
        choices=("f32", "f64", "both"),
        default="both",
        help="Floating-point precision sets used with --fp-edges (default: both).",
    )
    p.add_argument(
        "--rounding-modes",
        action="store_true",
        help="Sweep all 4 IEEE-754 MXCSR rounding modes (RNE, RDN, RUP, RTZ).",
    )
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="In batch mode, stop after the first failing or errored case.",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of parallel worker threads for batch and A/B profile sweeps (default: min(4, cpu_count)).",
    )

    # EFLAGS verification
    p.add_argument(
        "--no-check-flags",
        action="store_true",
        help="Do not append 'pushfq; pop <flags-reg>' to check EFLAGS via x64test.",
    )
    p.add_argument(
        "--flags-reg",
        default="r15",
        help="GPR used to materialize RFLAGS for x64test comparison (default: r15).",
    )

    # Box64 DynaRec knobs
    p.add_argument("--avx", type=int, choices=(0, 1, 2), default=2, help="BOX64_AVX level (default: 2).")
    p.add_argument("--strongmem", type=int, default=None, help="BOX64_DYNAREC_STRONGMEM level (0-4).")
    p.add_argument("--fastnan", type=int, choices=(0, 1), default=None, help="BOX64_DYNAREC_FASTNAN (0-1).")
    p.add_argument("--fastround", type=int, choices=(0, 1, 2), default=None, help="BOX64_DYNAREC_FASTROUND (0-2).")
    p.add_argument("--safeflags", type=int, choices=(0, 1, 2), default=None, help="BOX64_DYNAREC_SAFEFLAGS (0-2).")
    p.add_argument("--x87double", type=int, choices=(0, 1, 2), default=None, help="BOX64_DYNAREC_X87DOUBLE (0-2).")
    p.add_argument(
        "--nativeflags",
        type=int,
        choices=(0, 1),
        default=None,
        help="BOX64_DYNAREC_NATIVEFLAGS (0-1). Use 0 on RV64/LA64 to work around #3527 under BOX64_DYNAREC_TEST.",
    )
    p.add_argument(
        "--nohostext",
        default=None,
        help="BOX64_DYNAREC_NOHOSTEXT comma-separated extensions to mask off (e.g. 'zfa' or 'v').",
    )
    p.add_argument(
        "--gap-prefix",
        default=None,
        help="Filter --fuzz-gaps-from / --gaps-json to a specific opcode prefix (e.g. VEX_0x66_0x0F_0x38).",
    )
    p.add_argument(
        "--gap-limit",
        type=int,
        default=None,
        help="Maximum number of opcode gaps to fuzz from --fuzz-gaps-from / --gaps-json.",
    )
    p.add_argument(
        "--tools-root",
        default=None,
        help="Directory containing sibling box64-* companion repos (auto-detected if omitted).",
    )
    p.add_argument(
        "--no-dynarec-test",
        action="store_true",
        help="Disable BOX64_DYNAREC_TEST (use with --compare-native to test NATIVEFLAGS=1 without hitting #3527).",
    )
    p.add_argument(
        "--cosim-3527",
        action="store_true",
        help=(
            "Run the 3-way #3527 (SPILL_NF_REGISTERS) cosim probe: NATIVEFLAGS=0 + DYNAREC_TEST, "
            "NATIVEFLAGS=1 + DYNAREC_TEST, and NATIVEFLAGS=1 + native x86_64 comparison."
        ),
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Additional environment variable passed to Box64 (repeatable).",
    )
    p.add_argument(
        "--full-range",
        action="store_true",
        help="Use BOX64_DYNAREC_TEST=1 over the whole binary instead of scoping to the test snippet.",
    )
    p.add_argument("--timeout", type=float, default=30.0, help="Subprocess timeout in seconds (default: 30).")
    p.add_argument(
        "--include-raw",
        action="store_true",
        help="Include raw combined Box64 stdout/stderr in the JSON output.",
    )
    p.add_argument(
        "--keep-elf",
        default=None,
        help="Optional directory path to preserve the generated .s and ELF files (single-run mode).",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of indented JSON.",
    )
    return p


def _emit_json(payload: Dict[str, object], compact: bool) -> None:
    if compact:
        print(json.dumps(payload, separators=(",", ":")))
    else:
        print(json.dumps(payload, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_rv64_profiles:
        qemu_bin = args.qemu
        if not qemu_bin:
            try:
                qemu_bin, _ = resolve_qemu_and_sysroot("rv64", None, None, True)
            except FileNotFoundError:
                qemu_bin = None
        profiles_out = []
        for prof in RV64_CPU_PROFILES.values():
            entry = prof.to_dict()
            if qemu_bin:
                supported, reason = probe_qemu_cpu_support(qemu_bin, prof.qemu_cpu)
                entry["supported"] = supported
                entry["probe_error"] = reason
            else:
                entry["supported"] = None
                entry["probe_error"] = "qemu-riscv64 not found"
            profiles_out.append(entry)
        _emit_json(
            {"mode": "list_rv64_profiles", "qemu_bin": qemu_bin, "profiles": profiles_out},
            args.compact,
        )
        return 0

    try:
        base_gprs: Dict[str, int] = {}
        base_xmms: Dict[str, Tuple[int, int]] = {}
        base_ymms: Dict[str, Tuple[int, int, int, int]] = {}

        for k, v in _parse_kv(args.reg, "--reg"):
            base_gprs[k.lower()] = parse_u64(v)
        for k, v in _parse_kv(args.xmm, "--xmm"):
            base_xmms[k.lower()] = parse_u128(v)
        for k, v in _parse_kv(args.ymm, "--ymm"):
            base_ymms[k.lower()] = parse_u256(v)

        mxcsr = int(args.mxcsr, 0) if args.mxcsr is not None else None
        extra_env = dict(_parse_kv(args.env, "--env"))
        raw_bytes = parse_hex_bytes(args.hex_bytes) if args.hex_bytes is not None else None
        seeds_list = parse_seeds_spec(args.seeds) if args.seeds is not None else None
        if args.jobs < 1:
            raise ValueError(f"--jobs must be >= 1, got {args.jobs}")
        rv64_profiles = (
            parse_rv64_profiles_spec(args.rv64_profiles)
            if args.rv64_profiles is not None
            else None
        )
    except ValueError as exc:
        _emit_json({"status": "error", "error": f"Invalid argument: {exc}"}, args.compact)
        return 2

    mentions_ymm = bool(args.asm and YMM_MENTION_RE.search(args.asm))
    effective_seed_avx = bool(args.seed_avx or mentions_ymm or base_ymms) and not args.m32
    capture_state = bool(args.compare_native or args.cosim_3527) and not args.m32
    capture_avx = bool(args.capture_avx or (capture_state and effective_seed_avx)) and not args.m32

    config = RunConfig(
        arch=args.arch,
        box64_bin=args.box64,
        qemu_bin=args.qemu,
        use_qemu=not args.no_qemu,
        sysroot=args.sysroot,
        qemu_cpu=args.qemu_cpu,
        rv64_profile=args.rv64_profile,
        avx=args.avx,
        strongmem=args.strongmem,
        fastnan=args.fastnan,
        fastround=args.fastround,
        safeflags=args.safeflags,
        x87double=args.x87double,
        nativeflags=args.nativeflags,
        nohostext=args.nohostext,
        dynarec_test=not args.no_dynarec_test,
        full_range=args.full_range,
        compare_native=args.compare_native and not args.m32,
        ignore_mxcsr_flags=args.ignore_mxcsr_flags,
        extra_env=extra_env,
        timeout_sec=args.timeout,
    )

    if args.fuzz_gaps_from or args.gaps_json:
        try:
            gaps = load_opcode_gaps(
                box64_repo=args.fuzz_gaps_from,
                gaps_json_path=args.gaps_json,
                arch=args.arch,
                tools_root=args.tools_root,
                prefix=args.gap_prefix,
                limit=args.gap_limit,
            )
            fuzz_seeds = seeds_list if seeds_list is not None else ([args.seed] if args.seed is not None else [1])
            config_b = (
                RunConfig(
                    arch=args.arch,
                    box64_bin=args.box64_b,
                    qemu_bin=args.qemu,
                    use_qemu=not args.no_qemu,
                    sysroot=args.sysroot,
                    qemu_cpu=args.qemu_cpu,
                    rv64_profile=args.rv64_profile,
                    avx=args.avx,
                    strongmem=args.strongmem,
                    fastnan=args.fastnan,
                    fastround=args.fastround,
                    safeflags=args.safeflags,
                    x87double=args.x87double,
                    nativeflags=args.nativeflags,
                    nohostext=args.nohostext,
                    dynarec_test=not args.no_dynarec_test,
                    full_range=args.full_range,
                    compare_native=args.compare_native,
                    ignore_mxcsr_flags=args.ignore_mxcsr_flags,
                    extra_env=dict(extra_env),
                    timeout_sec=args.timeout,
                )
                if args.box64_b
                else None
            )
            fuzz_report = fuzz_opcode_gaps(
                gaps,
                config,
                config_b=config_b,
                seeds=fuzz_seeds,
                fail_fast=args.fail_fast,
                include_raw=args.include_raw,
            )
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            _emit_json({"status": "error", "error": str(exc)}, args.compact)
            return 2

        _emit_json(fuzz_report, args.compact)
        status = fuzz_report["status"]
        if status == "pass":
            return 0
        if status == "fail":
            return 1
        return 2

    is_batch = bool(seeds_list is not None or args.fp_edges or args.rounding_modes)
    batch_cases = None
    if is_batch:
        if args.seed is not None and seeds_list is None:
            seeds_list = [args.seed]
        batch_cases = build_batch_cases(
            seeds=seeds_list,
            fp_edges=args.fp_edges,
            fp_precision=args.fp_precision,
            rounding_modes=args.rounding_modes,
            seed_avx=effective_seed_avx,
            base_gprs=base_gprs,
            base_xmms=base_xmms,
            base_ymms=base_ymms,
            base_mxcsr=mxcsr,
            scratch_reg=args.scratch_reg,
        )

    is_ab = bool(args.box64_b or rv64_profiles or args.cosim_3527)
    if is_ab:
        ab_gprs = dict(base_gprs)
        ab_xmms = dict(base_xmms)
        ab_ymms = dict(base_ymms)
        if not is_batch and args.seed is not None:
            sg, sx, sy = generate_seeded_state(
                args.seed,
                seed_avx=effective_seed_avx,
                scratch_reg=args.scratch_reg,
            )
            sg.update(ab_gprs)
            sx.update(ab_xmms)
            sy.update(ab_ymms)
            ab_gprs, ab_xmms, ab_ymms = sg, sx, sy

        ab_report = run_ab_harness(
            config,
            box64_b=args.box64_b,
            rv64_profiles=rv64_profiles,
            cosim_3527=args.cosim_3527,
            asm_snippet=args.asm,
            raw_bytes=raw_bytes,
            syntax=args.syntax,
            base_gprs=ab_gprs,
            base_xmms=ab_xmms,
            base_ymms=ab_ymms,
            mxcsr=mxcsr,
            scratch_reg=args.scratch_reg,
            check_flags=not args.no_check_flags,
            flags_reg=args.flags_reg,
            capture_state=capture_state,
            capture_avx=capture_avx,
            m32=args.m32,
            batch_cases=batch_cases,
            fail_fast=args.fail_fast,
            include_raw=args.include_raw,
            jobs=args.jobs,
        )
        _emit_json(ab_report, args.compact)
        status = ab_report["status"]
        if status in ("pass", "skipped"):
            return 0
        if status == "fail":
            return 1
        return 2

    if is_batch:
        assert batch_cases is not None
        try:
            batch_report = run_batch(
                batch_cases,
                asm=args.asm,
                hex_bytes=raw_bytes,
                syntax=args.syntax,
                scratch_reg=args.scratch_reg,
                check_flags=not args.no_check_flags,
                flags_reg=args.flags_reg,
                capture_state=capture_state,
                capture_avx=capture_avx,
                m32=args.m32,
                config=config,
                fail_fast=args.fail_fast,
                include_raw=args.include_raw,
                jobs=args.jobs,
            )
        except (FileNotFoundError, ValueError) as exc:
            _emit_json({"status": "error", "error": str(exc)}, args.compact)
            return 2

        _emit_json(batch_report, args.compact)
        status = batch_report["status"]
        if status == "pass":
            return 0
        if status == "fail":
            return 1
        return 2

    # Single-run mode
    gprs = dict(base_gprs)
    xmms = dict(base_xmms)
    ymms = dict(base_ymms)
    if args.seed is not None:
        sg, sx, sy = generate_seeded_state(
            args.seed,
            seed_avx=effective_seed_avx,
            scratch_reg=args.scratch_reg,
        )
        sg.update(gprs)
        sx.update(xmms)
        sy.update(ymms)
        gprs, xmms, ymms = sg, sx, sy

    def _run_in_dir(work_dir: Path) -> int:
        try:
            built = build_test_elf(
                work_dir,
                asm=args.asm,
                hex_bytes=raw_bytes,
                syntax=args.syntax,
                gprs=gprs,
                xmms=xmms,
                ymms=ymms,
                mxcsr=mxcsr,
                scratch_reg=args.scratch_reg,
                check_flags=not args.no_check_flags,
                flags_reg=args.flags_reg,
                capture_state=capture_state,
                capture_avx=capture_avx,
                m32=args.m32,
            )
        except (AssemblyError, ValueError, OSError) as exc:
            _emit_json({"status": "error", "error": str(exc)}, args.compact)
            return 2

        try:
            report = run_oracle(built, config, include_raw=args.include_raw)
        except (FileNotFoundError, ValueError) as exc:
            _emit_json({"status": "error", "error": str(exc)}, args.compact)
            return 2

        _emit_json(report.to_dict(), args.compact)
        if report.status == "pass":
            return 0
        if report.status == "fail":
            return 1
        return 2

    if args.keep_elf:
        keep_dir = Path(args.keep_elf)
        keep_dir.mkdir(parents=True, exist_ok=True)
        return _run_in_dir(keep_dir)

    with tempfile.TemporaryDirectory(prefix="box64-oracle-") as td:
        return _run_in_dir(Path(td))


if __name__ == "__main__":
    raise SystemExit(main())
