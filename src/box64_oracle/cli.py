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
from .runner import ARCH_PROFILES, RunConfig, run_oracle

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

    p.add_argument(
        "--syntax",
        choices=("intel", "att"),
        default="intel",
        help="Assembly syntax for --asm (default: intel).",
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
        "--qemu",
        default=None,
        help="Explicit path to QEMU user-mode binary (auto-detected from --arch by default).",
    )
    p.add_argument(
        "--qemu-cpu",
        default=None,
        help="Optional QEMU -cpu model (e.g. 'max' for RV64 vector/extension testing).",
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
    except ValueError as exc:
        _emit_json({"status": "error", "error": f"Invalid argument: {exc}"}, args.compact)
        return 2

    mentions_ymm = bool(args.asm and YMM_MENTION_RE.search(args.asm))
    effective_seed_avx = bool(args.seed_avx or mentions_ymm or base_ymms)
    capture_state = bool(args.compare_native)
    capture_avx = bool(args.capture_avx or (capture_state and effective_seed_avx))

    config = RunConfig(
        arch=args.arch,
        box64_bin=args.box64,
        qemu_bin=args.qemu,
        use_qemu=not args.no_qemu,
        sysroot=args.sysroot,
        qemu_cpu=args.qemu_cpu,
        avx=args.avx,
        strongmem=args.strongmem,
        fastnan=args.fastnan,
        fastround=args.fastround,
        safeflags=args.safeflags,
        x87double=args.x87double,
        full_range=args.full_range,
        compare_native=args.compare_native,
        ignore_mxcsr_flags=args.ignore_mxcsr_flags,
        extra_env=extra_env,
        timeout_sec=args.timeout,
    )

    is_batch = bool(seeds_list is not None or args.fp_edges or args.rounding_modes)
    if is_batch:
        if args.seed is not None and seeds_list is None:
            seeds_list = [args.seed]
        cases = build_batch_cases(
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
        try:
            batch_report = run_batch(
                cases,
                asm=args.asm,
                hex_bytes=raw_bytes,
                syntax=args.syntax,
                scratch_reg=args.scratch_reg,
                check_flags=not args.no_check_flags,
                flags_reg=args.flags_reg,
                capture_state=capture_state,
                capture_avx=capture_avx,
                config=config,
                fail_fast=args.fail_fast,
                include_raw=args.include_raw,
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
