# SPDX-License-Identifier: MIT
"""Multi-seed, IEEE-754 FP edge-case, and MXCSR rounding-mode batch runner."""

from __future__ import annotations

import dataclasses
import struct
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .assembler import AssemblyError, build_test_elf, generate_seeded_state
from .runner import OracleReport, RunConfig, run_oracle

MXCSR_ROUNDING_MODES: Tuple[Tuple[str, int], ...] = (
    ("rne", 0x1F80),  # Round to nearest even
    ("rdn", 0x3F80),  # Round down (-inf)
    ("rup", 0x5F80),  # Round up (+inf)
    ("rtz", 0x7F80),  # Round toward zero
)


def _pack_f32x4(lanes: Sequence[int]) -> Tuple[int, int]:
    """Pack 4 uint32 IEEE-754 single-precision bit patterns into (lo64, hi64)."""
    assert len(lanes) == 4
    raw = struct.pack("<4I", *(x & 0xFFFFFFFF for x in lanes))
    lo, hi = struct.unpack("<2Q", raw)
    return lo, hi


def _pack_f32x8(lanes: Sequence[int]) -> Tuple[int, int, int, int]:
    """Pack 8 uint32 IEEE-754 single-precision bit patterns into (q0, q1, q2, q3)."""
    assert len(lanes) == 8
    raw = struct.pack("<8I", *(x & 0xFFFFFFFF for x in lanes))
    q0, q1, q2, q3 = struct.unpack("<4Q", raw)
    return q0, q1, q2, q3


def _pack_f64x2(lanes: Sequence[int]) -> Tuple[int, int]:
    assert len(lanes) == 2
    return lanes[0] & 0xFFFFFFFFFFFFFFFF, lanes[1] & 0xFFFFFFFFFFFFFFFF


def _pack_f64x4(lanes: Sequence[int]) -> Tuple[int, int, int, int]:
    assert len(lanes) == 4
    m = 0xFFFFFFFFFFFFFFFF
    return lanes[0] & m, lanes[1] & m, lanes[2] & m, lanes[3] & m


# IEEE-754 f32 raw bit constants
F32_POS_ZERO = 0x00000000
F32_NEG_ZERO = 0x80000000
F32_ONE = 0x3F800000
F32_NEG_ONE = 0xBF800000
F32_1P5 = 0x3FC00000
F32_NEG_2P5 = 0xC0200000
F32_SUBNORM_MIN = 0x00000001
F32_NEG_SUBNORM = 0x80000001
F32_FLT_MIN = 0x00800000
F32_FLT_MAX = 0x7F7FFFFF
F32_NEG_FLT_MAX = 0xFF7FFFFF
F32_POS_INF = 0x7F800000
F32_NEG_INF = 0xFF800000
F32_QNAN = 0x7FC00000
F32_NEG_QNAN = 0xFFC00000
F32_SNAN = 0x7F800001
F32_PAYLOAD_NAN = 0x7FC0BEEF
F32_2P31 = 0x4F000000       # +2^31 (int32 overflow boundary)
F32_NEG_2P31 = 0xCF000000   # -2^31 (exact INT32_MIN)
F32_2P63 = 0x5F000000       # +2^63 (int64 overflow boundary)
F32_NEG_2P63 = 0xDF000000   # -2^63 (exact INT64_MIN)

# IEEE-754 f64 raw bit constants
F64_POS_ZERO = 0x0000000000000000
F64_NEG_ZERO = 0x8000000000000000
F64_ONE = 0x3FF0000000000000
F64_NEG_ONE = 0xBFF0000000000000
F64_1P5 = 0x3FF8000000000000
F64_NEG_2P5 = 0xC004000000000000
F64_SUBNORM_MIN = 0x0000000000000001
F64_NEG_SUBNORM = 0x8000000000000001
F64_DBL_MIN = 0x0010000000000000
F64_DBL_MAX = 0x7FEFFFFFFFFFFFFF
F64_NEG_DBL_MAX = 0xFFEFFFFFFFFFFFFF
F64_POS_INF = 0x7FF0000000000000
F64_NEG_INF = 0xFFF0000000000000
F64_QNAN = 0x7FF8000000000000
F64_NEG_QNAN = 0xFFF8000000000000
F64_SNAN = 0x7FF0000000000001
F64_PAYLOAD_NAN = 0x7FF80000DEADBEEF
F64_2P31 = 0x41E0000000000000
F64_NEG_2P31 = 0xC1E0000000000000
F64_2P63 = 0x43E0000000000000
F64_NEG_2P63 = 0xC3E0000000000000


@dataclasses.dataclass
class BatchCase:
    name: str
    gprs: Dict[str, int]
    xmms: Dict[str, Tuple[int, int]]
    ymms: Dict[str, Tuple[int, int, int, int]]
    mxcsr: Optional[int]


def parse_seeds_spec(spec: str) -> List[int]:
    """Parse --seeds spec: '5' -> [0..4], '1,7,42' -> [1,7,42], '10..15' -> [10..15]."""
    s = spec.strip()
    if not s:
        raise ValueError("Empty --seeds specification")
    if "," in s:
        out: List[int] = []
        for part in s.split(","):
            part = part.strip()
            if ".." in part:
                lo_s, hi_s = part.split("..", 1)
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    raise ValueError(f"Invalid seed range: {part!r}")
                out.extend(range(lo, hi + 1))
            else:
                out.append(int(part))
        return out
    if ".." in s:
        lo_s, hi_s = s.split("..", 1)
        lo, hi = int(lo_s), int(hi_s)
        if hi < lo:
            raise ValueError(f"Invalid seed range: {s!r}")
        return list(range(lo, hi + 1))
    count = int(s)
    if count <= 0:
        raise ValueError(f"--seeds count must be > 0, got {count}")
    return list(range(count))


def _make_fp_edge_presets(precision: str, use_avx: bool) -> List[Tuple[str, Dict[str, int], Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int, int, int]]]]:
    """Build curated IEEE-754 edge-case register sets across xmm0-xmm3 / ymm0-ymm3."""
    if precision not in ("f32", "f64", "both"):
        raise ValueError(f"Unsupported fp_precision: {precision!r}")

    f32_sets: List[Tuple[str, List[int], List[int], List[int], List[int]]] = [
        (
            "f32_zeros",
            [F32_POS_ZERO, F32_NEG_ZERO, F32_POS_ZERO, F32_NEG_ZERO],
            [F32_NEG_ZERO, F32_POS_ZERO, F32_NEG_ZERO, F32_NEG_ZERO],
            [F32_POS_ZERO, F32_NEG_ZERO, F32_ONE, F32_NEG_ONE],
            [F32_NEG_ZERO, F32_ONE, F32_POS_ZERO, F32_NEG_ONE],
        ),
        (
            "f32_normals",
            [F32_ONE, F32_NEG_ONE, F32_1P5, F32_NEG_2P5],
            [F32_1P5, F32_NEG_2P5, F32_ONE, F32_NEG_ONE],
            [F32_NEG_ONE, F32_1P5, F32_NEG_2P5, F32_ONE],
            [F32_NEG_2P5, F32_ONE, F32_NEG_ONE, F32_1P5],
        ),
        (
            "f32_subnormals",
            [F32_SUBNORM_MIN, F32_NEG_SUBNORM, F32_FLT_MIN, F32_SUBNORM_MIN],
            [F32_NEG_SUBNORM, F32_SUBNORM_MIN, F32_SUBNORM_MIN, F32_FLT_MIN],
            [F32_POS_ZERO, F32_NEG_ZERO, F32_SUBNORM_MIN, F32_NEG_SUBNORM],
            [F32_ONE, F32_NEG_ONE, F32_FLT_MIN, F32_SUBNORM_MIN],
        ),
        (
            "f32_extremes_inf",
            [F32_FLT_MAX, F32_NEG_FLT_MAX, F32_POS_INF, F32_NEG_INF],
            [F32_POS_INF, F32_NEG_INF, F32_FLT_MAX, F32_POS_ZERO],
            [F32_NEG_INF, F32_POS_INF, F32_NEG_FLT_MAX, F32_NEG_ZERO],
            [F32_FLT_MAX, F32_FLT_MAX, F32_POS_INF, F32_NEG_INF],
        ),
        (
            "f32_nans",
            [F32_QNAN, F32_NEG_QNAN, F32_SNAN, F32_PAYLOAD_NAN],
            [F32_ONE, F32_QNAN, F32_NEG_QNAN, F32_POS_INF],
            [F32_SNAN, F32_PAYLOAD_NAN, F32_POS_ZERO, F32_NEG_ONE],
            [F32_PAYLOAD_NAN, F32_SNAN, F32_QNAN, F32_NEG_QNAN],
        ),
        (
            "f32_int_bounds",
            [F32_2P31, F32_NEG_2P31, F32_2P63, F32_NEG_2P63],
            [F32_NEG_2P31, F32_2P31, F32_NEG_2P63, F32_2P63],
            [F32_1P5, F32_NEG_2P5, F32_ONE, F32_NEG_ONE],
            [F32_POS_INF, F32_NEG_INF, F32_QNAN, F32_NEG_ZERO],
        ),
    ]

    f64_sets: List[Tuple[str, List[int], List[int], List[int], List[int]]] = [
        (
            "f64_zeros",
            [F64_POS_ZERO, F64_NEG_ZERO],
            [F64_NEG_ZERO, F64_POS_ZERO],
            [F64_POS_ZERO, F64_NEG_ONE],
            [F64_NEG_ZERO, F64_ONE],
        ),
        (
            "f64_normals",
            [F64_1P5, F64_NEG_2P5],
            [F64_NEG_ONE, F64_ONE],
            [F64_NEG_2P5, F64_1P5],
            [F64_ONE, F64_NEG_ONE],
        ),
        (
            "f64_subnormals",
            [F64_SUBNORM_MIN, F64_NEG_SUBNORM],
            [F64_NEG_SUBNORM, F64_DBL_MIN],
            [F64_DBL_MIN, F64_SUBNORM_MIN],
            [F64_POS_ZERO, F64_NEG_SUBNORM],
        ),
        (
            "f64_extremes_inf",
            [F64_DBL_MAX, F64_POS_INF],
            [F64_NEG_DBL_MAX, F64_NEG_INF],
            [F64_POS_INF, F64_POS_ZERO],
            [F64_NEG_INF, F64_NEG_ZERO],
        ),
        (
            "f64_nans",
            [F64_QNAN, F64_SNAN],
            [F64_NEG_QNAN, F64_PAYLOAD_NAN],
            [F64_ONE, F64_QNAN],
            [F64_PAYLOAD_NAN, F64_NEG_QNAN],
        ),
        (
            "f64_int_bounds",
            [F64_2P31, F64_NEG_2P31],
            [F64_2P63, F64_NEG_2P63],
            [F64_1P5, F64_NEG_2P5],
            [F64_POS_INF, F64_QNAN],
        ),
    ]

    gpr_edges = {
        "rax": 0x0000000000000000,
        "rbx": 0xFFFFFFFFFFFFFFFF,
        "rcx": 0x7FFFFFFF00000001,
        "rdx": 0x8000000000000000,
        "rsi": 0x7FFFFFFFFFFFFFFF,
        "rdi": 0x0000000080000000,
    }

    out = []
    if precision in ("f32", "both"):
        for name, l0, l1, l2, l3 in f32_sets:
            if use_avx:
                ymms = {
                    "ymm0": _pack_f32x8(l0 + l1),
                    "ymm1": _pack_f32x8(l1 + l2),
                    "ymm2": _pack_f32x8(l2 + l3),
                    "ymm3": _pack_f32x8(l3 + l0),
                }
                out.append((name, dict(gpr_edges), {}, ymms))
            else:
                xmms = {
                    "xmm0": _pack_f32x4(l0),
                    "xmm1": _pack_f32x4(l1),
                    "xmm2": _pack_f32x4(l2),
                    "xmm3": _pack_f32x4(l3),
                }
                out.append((name, dict(gpr_edges), xmms, {}))

    if precision in ("f64", "both"):
        for name, l0, l1, l2, l3 in f64_sets:
            if use_avx:
                ymms = {
                    "ymm0": _pack_f64x4(l0 + l1),
                    "ymm1": _pack_f64x4(l1 + l2),
                    "ymm2": _pack_f64x4(l2 + l3),
                    "ymm3": _pack_f64x4(l3 + l0),
                }
                out.append((name, dict(gpr_edges), {}, ymms))
            else:
                xmms = {
                    "xmm0": _pack_f64x2(l0),
                    "xmm1": _pack_f64x2(l1),
                    "xmm2": _pack_f64x2(l2),
                    "xmm3": _pack_f64x2(l3),
                }
                out.append((name, dict(gpr_edges), xmms, {}))

    return out


def build_batch_cases(
    *,
    seeds: Optional[Sequence[int]] = None,
    fp_edges: bool = False,
    fp_precision: str = "both",
    rounding_modes: bool = False,
    seed_avx: bool = False,
    base_gprs: Optional[Dict[str, int]] = None,
    base_xmms: Optional[Dict[str, Tuple[int, int]]] = None,
    base_ymms: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    base_mxcsr: Optional[int] = None,
    scratch_reg: Optional[str] = None,
) -> List[BatchCase]:
    """Construct the list of BatchCase inputs for a multi-case sweep."""
    raw_cases: List[Tuple[str, Dict[str, int], Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int, int, int]]]] = []

    if seeds:
        for s in seeds:
            gprs, xmms, ymms = generate_seeded_state(s, seed_avx=seed_avx, scratch_reg=scratch_reg)
            if base_gprs:
                gprs.update(base_gprs)
            if base_xmms:
                xmms.update(base_xmms)
            if base_ymms:
                ymms.update(base_ymms)
            raw_cases.append((f"seed_{s}", gprs, xmms, ymms))

    if fp_edges:
        for name, gprs, xmms, ymms in _make_fp_edge_presets(fp_precision, use_avx=seed_avx):
            if scratch_reg:
                gprs.pop(scratch_reg.lower(), None)
            if base_gprs:
                gprs.update(base_gprs)
            if base_xmms:
                xmms.update(base_xmms)
            if base_ymms:
                ymms.update(base_ymms)
            raw_cases.append((name, gprs, xmms, ymms))

    if not raw_cases:
        # e.g., --rounding-modes alone with explicit or default registers
        raw_cases.append((
            "default",
            dict(base_gprs or {}),
            dict(base_xmms or {}),
            dict(base_ymms or {}),
        ))

    cases: List[BatchCase] = []
    if rounding_modes:
        for name, gprs, xmms, ymms in raw_cases:
            for rname, rval in MXCSR_ROUNDING_MODES:
                cases.append(
                    BatchCase(
                        name=f"{name}_mxcsr_{rname}",
                        gprs=dict(gprs),
                        xmms=dict(xmms),
                        ymms=dict(ymms),
                        mxcsr=rval,
                    )
                )
    else:
        for name, gprs, xmms, ymms in raw_cases:
            cases.append(
                BatchCase(
                    name=name,
                    gprs=gprs,
                    xmms=xmms,
                    ymms=ymms,
                    mxcsr=base_mxcsr,
                )
            )
    return cases


def run_batch(
    cases: Sequence[BatchCase],
    *,
    asm: Optional[str],
    hex_bytes: Optional[bytes],
    syntax: str,
    scratch_reg: Optional[str],
    check_flags: bool,
    flags_reg: str,
    capture_state: bool,
    capture_avx: bool,
    m32: bool = False,
    config: RunConfig,
    fail_fast: bool = False,
    include_raw: bool = False,
) -> Dict[str, object]:
    """Run all BatchCases and return a compact JSON-serializable batch report."""
    passed = 0
    failed = 0
    errored = 0
    dynarec_failures = 0
    native_failures = 0
    x64_disassembly: List[str] = []
    snippet_host_disassembly: List[Dict[str, object]] = []
    case_summaries: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="box64-oracle-batch-") as td:
        base_dir = Path(td)
        for idx, case in enumerate(cases):
            cdir = base_dir / f"case_{idx:03d}"
            cdir.mkdir(parents=True, exist_ok=True)
            try:
                built = build_test_elf(
                    cdir,
                    asm=asm,
                    hex_bytes=hex_bytes,
                    syntax=syntax,
                    gprs=case.gprs,
                    xmms=case.xmms,
                    ymms=case.ymms,
                    mxcsr=case.mxcsr,
                    scratch_reg=scratch_reg,
                    check_flags=check_flags,
                    flags_reg=flags_reg,
                    capture_state=capture_state,
                    capture_avx=capture_avx,
                    m32=m32,
                )
            except (AssemblyError, ValueError, OSError) as exc:
                errored += 1
                err_entry = {
                    "case": case.name,
                    "status": "error",
                    "error": str(exc),
                }
                case_summaries.append(err_entry)
                failures.append(err_entry)
                if fail_fast:
                    break
                continue

            if not x64_disassembly:
                x64_disassembly = built.disassembly

            report: OracleReport = run_oracle(built, config, include_raw=include_raw)
            if not snippet_host_disassembly and report.snippet_host_disassembly:
                snippet_host_disassembly = [d.to_dict() for d in report.snippet_host_disassembly]

            has_dyn_fail = len(report.mismatches) > 0
            has_nat_fail = bool(
                report.native_comparison and report.native_comparison.get("status") == "fail"
            )
            if has_dyn_fail:
                dynarec_failures += 1
            if has_nat_fail:
                native_failures += 1

            summary_item: Dict[str, object] = {
                "case": case.name,
                "status": report.status,
                "mxcsr": f"0x{case.mxcsr:08x}" if case.mxcsr is not None else None,
                "dynarec_mismatch_count": len(report.mismatches),
            }
            if report.native_comparison is not None:
                summary_item["native_status"] = report.native_comparison.get("status")
                summary_item["native_diff_count"] = report.native_comparison.get("diff_count", 0)
            if report.error:
                summary_item["error"] = report.error
            case_summaries.append(summary_item)

            if report.status == "pass":
                passed += 1
            elif report.status == "fail":
                failed += 1
                detail = report.to_dict()
                detail["case"] = case.name
                failures.append(detail)
                if fail_fast:
                    break
            else:
                errored += 1
                detail = report.to_dict()
                detail["case"] = case.name
                failures.append(detail)
                if fail_fast:
                    break

    if failed > 0:
        overall = "fail"
    elif errored > 0:
        overall = "error"
    else:
        overall = "pass"

    return {
        "mode": "batch",
        "status": overall,
        "arch": config.arch,
        "compare_native": config.compare_native,
        "x64_disassembly": x64_disassembly,
        "total_cases": len(cases),
        "executed_cases": len(case_summaries),
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "dynarec_failures": dynarec_failures,
        "native_failures": native_failures,
        "snippet_host_disassembly": snippet_host_disassembly,
        "cases": case_summaries,
        "failures": failures,
    }
