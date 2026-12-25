# SPDX-License-Identifier: MIT
"""RV64 CPU extension profile matrix, Binary A/B comparison, and #3527 SPILL_NF_REGISTERS cosim harness."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

from .assembler import AssemblyError, build_test_elf
from .batch import BatchCase, run_batch
from .runner import OracleReport, RunConfig, resolve_qemu_and_sysroot, run_oracle
from .rv64 import Rv64CpuProfile, probe_qemu_cpu_support


def _snippet_host_inst_count(report_dict: Dict[str, object]) -> Optional[int]:
    """Sum emitted host instruction counts across the tested x86_64 snippet."""
    dumped = report_dict.get("snippet_host_disassembly")
    if not isinstance(dumped, list) or not dumped:
        if report_dict.get("mode") == "batch":
            cases = report_dict.get("cases")
            if isinstance(cases, list) and cases and isinstance(cases[0], dict):
                return _snippet_host_inst_count(cases[0])
        return None
    total = 0
    for item in dumped:
        if isinstance(item, dict):
            insts = item.get("host_instructions")
            if isinstance(insts, list):
                total += len(insts)
    return total


def _run_single_or_batch(
    config: RunConfig,
    *,
    asm_snippet: Optional[str],
    raw_bytes: Optional[bytes],
    syntax: str,
    base_gprs: Dict[str, int],
    base_xmms: Dict[str, Tuple[int, int]],
    base_ymms: Dict[str, Tuple[int, int, int, int]],
    mxcsr: Optional[int],
    scratch_reg: Optional[str],
    check_flags: bool,
    flags_reg: str,
    capture_state: bool,
    capture_avx: bool,
    m32: bool,
    batch_cases: Optional[Sequence[BatchCase]],
    fail_fast: bool,
    include_raw: bool,
) -> Dict[str, object]:
    if batch_cases is not None:
        return run_batch(
            batch_cases,
            asm=asm_snippet,
            hex_bytes=raw_bytes,
            syntax=syntax,
            scratch_reg=scratch_reg,
            check_flags=check_flags,
            flags_reg=flags_reg,
            capture_state=capture_state,
            capture_avx=capture_avx,
            m32=m32,
            config=config,
            fail_fast=fail_fast,
            include_raw=include_raw,
        )

    with tempfile.TemporaryDirectory(prefix="box64_oracle_ab_") as td:
        built = build_test_elf(
            Path(td),
            asm=asm_snippet,
            hex_bytes=raw_bytes,
            syntax=syntax,
            gprs=base_gprs,
            xmms=base_xmms,
            ymms=base_ymms,
            mxcsr=mxcsr,
            scratch_reg=scratch_reg,
            check_flags=check_flags,
            flags_reg=flags_reg,
            capture_state=capture_state,
            capture_avx=capture_avx,
            m32=m32,
        )
        rep: OracleReport = run_oracle(built, config, include_raw=include_raw)
        return rep.to_dict()


def _classify_ab_verdict(a_status: str, b_status: str) -> str:
    if a_status == "skipped" or b_status == "skipped":
        return "skipped"
    if a_status == "pass" and b_status == "pass":
        return "both_pass"
    if a_status != "pass" and b_status == "pass":
        return "improved"
    if a_status == "pass" and b_status != "pass":
        return "regressed"
    return "both_fail"


def _classify_cosim_3527(
    nf0_status: str,
    nf1_status: str,
    nf1_native_status: Optional[str],
) -> str:
    if nf0_status == "pass" and nf1_status == "pass":
        return "spill_nf_registers_fixed"
    if nf0_status == "pass" and nf1_status != "pass":
        if nf1_native_status in (None, "pass", "skipped"):
            return "spill_nf_registers_bug_present"
        return "real_dynarec_bug_with_nativeflags"
    if nf0_status != "pass":
        return "real_dynarec_bug"
    return "inconclusive"


def _run_cosim_3527_probe(
    base_config: RunConfig,
    **kwargs: object,
) -> Dict[str, object]:
    """Run the 3-way #3527 (SPILL_NF_REGISTERS) cosim diagnostic matrix."""
    cfg_nf0 = dataclasses.replace(base_config, nativeflags=0, dynarec_test=True)
    cfg_nf1 = dataclasses.replace(base_config, nativeflags=1, dynarec_test=True)

    rep_nf0 = _run_single_or_batch(cfg_nf0, **kwargs)  # type: ignore[arg-type]
    rep_nf1 = _run_single_or_batch(cfg_nf1, **kwargs)  # type: ignore[arg-type]

    nf1_native_rep: Optional[Dict[str, object]] = None
    nf1_native_status: Optional[str] = None
    if kwargs.get("capture_state"):
        cfg_nf1_native = dataclasses.replace(
            base_config,
            nativeflags=1,
            dynarec_test=False,
            compare_native=True,
        )
        nf1_native_rep = _run_single_or_batch(cfg_nf1_native, **kwargs)  # type: ignore[arg-type]
        nf1_native_status = str(nf1_native_rep.get("status", "error"))

    nf0_status = str(rep_nf0.get("status", "error"))
    nf1_status = str(rep_nf1.get("status", "error"))
    verdict = _classify_cosim_3527(nf0_status, nf1_status, nf1_native_status)

    result: Dict[str, object] = {
        "verdict": verdict,
        "issue": "https://github.com/ptitSeb/box64/issues/3527",
        "nf0_dynarec_test": {
            "status": nf0_status,
            "mismatch_count": rep_nf0.get("mismatch_count", rep_nf0.get("failed", 0)),
            "host_inst_count": _snippet_host_inst_count(rep_nf0),
            "report": rep_nf0,
        },
        "nf1_dynarec_test": {
            "status": nf1_status,
            "mismatch_count": rep_nf1.get("mismatch_count", rep_nf1.get("failed", 0)),
            "host_inst_count": _snippet_host_inst_count(rep_nf1),
            "report": rep_nf1,
        },
    }
    if nf1_native_rep is not None:
        result["nf1_native_compare"] = {
            "status": nf1_native_status,
            "host_inst_count": _snippet_host_inst_count(nf1_native_rep),
            "report": nf1_native_rep,
        }
    return result


def run_ab_harness(
    base_config: RunConfig,
    *,
    box64_b: Optional[str] = None,
    rv64_profiles: Optional[Sequence[Rv64CpuProfile]] = None,
    cosim_3527: bool = False,
    asm_snippet: Optional[str] = None,
    raw_bytes: Optional[bytes] = None,
    syntax: str = "intel",
    base_gprs: Optional[Dict[str, int]] = None,
    base_xmms: Optional[Dict[str, Tuple[int, int]]] = None,
    base_ymms: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    mxcsr: Optional[int] = None,
    scratch_reg: Optional[str] = None,
    check_flags: bool = True,
    flags_reg: str = "r15",
    capture_state: bool = False,
    capture_avx: bool = False,
    m32: bool = False,
    batch_cases: Optional[Sequence[BatchCase]] = None,
    fail_fast: bool = False,
    include_raw: bool = False,
) -> Dict[str, object]:
    """Run an A/B and/or multi-profile RV64 matrix harness with optional #3527 cosim diagnostics."""
    try:
        resolve_qemu_and_sysroot(
            base_config.arch, base_config.qemu_bin, base_config.sysroot, base_config.use_qemu
        )
    except (ValueError, FileNotFoundError) as exc:
        return {
            "mode": "ab_harness",
            "status": "error",
            "arch": base_config.arch,
            "error": str(exc),
            "entries": [],
        }

    profiles_to_run: List[Optional[Rv64CpuProfile]] = (
        list(rv64_profiles) if rv64_profiles else [None]
    )

    run_kwargs = dict(
        asm_snippet=asm_snippet,
        raw_bytes=raw_bytes,
        syntax=syntax,
        base_gprs=base_gprs or {},
        base_xmms=base_xmms or {},
        base_ymms=base_ymms or {},
        mxcsr=mxcsr,
        scratch_reg=scratch_reg,
        check_flags=check_flags,
        flags_reg=flags_reg,
        capture_state=(capture_state or cosim_3527) and not m32,
        capture_avx=capture_avx and not m32,
        m32=m32,
        batch_cases=batch_cases,
        fail_fast=fail_fast,
        include_raw=include_raw,
    )

    entries: List[Dict[str, object]] = []
    passed = 0
    failed = 0
    errored = 0
    skipped = 0
    improved = 0
    regressed = 0

    for prof in profiles_to_run:
        profile_name = prof.name if prof else (base_config.rv64_profile or "default")
        qemu_cpu = prof.qemu_cpu if prof else base_config.qemu_cpu

        prof_qemu_bin, _ = resolve_qemu_and_sysroot(
            base_config.arch,
            base_config.qemu_bin,
            base_config.sysroot,
            base_config.use_qemu,
            qemu_cpu=qemu_cpu,
        )
        if prof_qemu_bin and qemu_cpu:
            supported, reason = probe_qemu_cpu_support(prof_qemu_bin, qemu_cpu)
            if not supported:
                skipped += 1
                entries.append(
                    {
                        "profile": profile_name,
                        "qemu_cpu": qemu_cpu,
                        "status": "skipped",
                        "skip_reason": (
                            f"{reason} (upgrade to QEMU >= 9.1/10.0 for newer RV64 extensions)"
                        ),
                    }
                )
                continue

        cfg_a = dataclasses.replace(
            base_config,
            qemu_cpu=qemu_cpu,
            rv64_profile=prof.name if prof else base_config.rv64_profile,
        )

        try:
            if cosim_3527:
                cosim_a = _run_cosim_3527_probe(cfg_a, **run_kwargs)
                a_status = (
                    "pass"
                    if cosim_a["verdict"] in ("spill_nf_registers_fixed", "spill_nf_registers_bug_present")
                    and cosim_a["nf0_dynarec_test"]["status"] == "pass"  # type: ignore[index]
                    else "fail"
                )
                entry: Dict[str, object] = {
                    "profile": profile_name,
                    "qemu_cpu": qemu_cpu,
                    "status": a_status,
                    "cosim_3527": cosim_a,
                }
                effective_status = a_status
                if box64_b:
                    cfg_b = dataclasses.replace(cfg_a, box64_bin=box64_b)
                    cosim_b = _run_cosim_3527_probe(cfg_b, **run_kwargs)
                    b_status = (
                        "pass"
                        if cosim_b["verdict"] in ("spill_nf_registers_fixed", "spill_nf_registers_bug_present")
                        and cosim_b["nf0_dynarec_test"]["status"] == "pass"  # type: ignore[index]
                        else "fail"
                    )
                    entry["cosim_3527_b"] = cosim_b
                    entry["ab_verdict"] = _classify_ab_verdict(
                        str(cosim_a["nf1_dynarec_test"]["status"]),  # type: ignore[index]
                        str(cosim_b["nf1_dynarec_test"]["status"]),  # type: ignore[index]
                    )
                    entry["status"] = b_status
                    effective_status = b_status
                    if entry["ab_verdict"] == "improved":
                        improved += 1
                    elif entry["ab_verdict"] == "regressed":
                        regressed += 1
                if effective_status == "pass":
                    passed += 1
                else:
                    failed += 1
                entries.append(entry)
            else:
                rep_a = _run_single_or_batch(cfg_a, **run_kwargs)
                a_status = str(rep_a.get("status", "error"))
                a_insts = _snippet_host_inst_count(rep_a)
                entry = {
                    "profile": profile_name,
                    "qemu_cpu": qemu_cpu,
                    "status": a_status,
                    "a_status": a_status,
                    "a_host_inst_count": a_insts,
                    "a_report": rep_a,
                }
                if box64_b:
                    cfg_b = dataclasses.replace(cfg_a, box64_bin=box64_b)
                    rep_b = _run_single_or_batch(cfg_b, **run_kwargs)
                    b_status = str(rep_b.get("status", "error"))
                    b_insts = _snippet_host_inst_count(rep_b)
                    verdict = _classify_ab_verdict(a_status, b_status)
                    entry.update(
                        {
                            "b_status": b_status,
                            "b_host_inst_count": b_insts,
                            "emitted_inst_delta": (
                                (b_insts - a_insts)
                                if (a_insts is not None and b_insts is not None)
                                else None
                            ),
                            "ab_verdict": verdict,
                            "b_report": rep_b,
                            "status": b_status,
                        }
                    )
                    if verdict == "improved":
                        improved += 1
                    elif verdict == "regressed":
                        regressed += 1
                    effective_status = b_status
                else:
                    effective_status = a_status

                if effective_status == "pass":
                    passed += 1
                elif effective_status == "fail":
                    failed += 1
                else:
                    errored += 1
                entries.append(entry)
        except AssemblyError as exc:
            errored += 1
            entries.append(
                {
                    "profile": profile_name,
                    "qemu_cpu": qemu_cpu,
                    "status": "error",
                    "error": f"Assembly error: {exc}",
                }
            )
            if fail_fast:
                break

        if fail_fast and (failed > 0 or errored > 0):
            break

    if errored > 0:
        overall = "error"
    elif failed > 0:
        overall = "fail"
    elif passed == 0 and skipped > 0:
        overall = "skipped"
    else:
        overall = "pass"

    return {
        "mode": "ab_harness",
        "status": overall,
        "arch": base_config.arch,
        "box64_a": base_config.box64_bin,
        "box64_b": box64_b,
        "cosim_3527": cosim_3527,
        "total_profiles": len(entries),
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "skipped": skipped,
        "improved": improved,
        "regressed": regressed,
        "entries": entries,
    }
