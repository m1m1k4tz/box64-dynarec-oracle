# SPDX-License-Identifier: MIT
"""Binary CPU state snapshot parsing and native x86_64 vs Box64 comparison."""

from __future__ import annotations

import dataclasses
import platform
import struct
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .assembler import GPR_NAMES
from .parser import decode_eflags_diff

# Fixed 736-byte snapshot layout emitted by the test ELF epilogue:
#   0..119   : 15 x uint64 GPRs in GPR_NAMES order (rax..r15 excluding rsp)
#   120..127 : uint64 RFLAGS
#   128..131 : uint32 MXCSR
#   132..135 : uint32 meta_flags (bit 0 = has_ymm, bit 1 = has_scratch)
#   136..159 : 24 bytes padding (aligns YMM array to 32-byte boundary at 160)
#   160..671 : 16 x 32-byte vector slots (YMM0..YMM15; high 16B zero if !has_ymm)
#   672..735 : 64-byte center window of __oracle_scratch (__oracle_scratch + 2048)
SNAPSHOT_SIZE = 736
OFFSET_GPRS = 0
OFFSET_RFLAGS = 120
OFFSET_MXCSR = 128
OFFSET_META = 132
OFFSET_VECS = 160
OFFSET_SCRATCH = 672
SCRATCH_CAPTURE_LEN = 64

META_HAS_YMM = 1 << 0
META_HAS_SCRATCH = 1 << 1

# Deterministic status + direction flags: CF(0), PF(2), AF(4), ZF(6), SF(7), DF(10), OF(11)
STATUS_RFLAGS_MASK = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 10) | (1 << 11)


@dataclasses.dataclass
class CapturedState:
    gprs: Dict[str, int]
    rflags: int
    mxcsr: int
    has_ymm: bool
    has_scratch: bool
    vecs: List[Tuple[int, int, int, int]]  # 16 x (q0, q1, q2, q3)
    scratch: bytes


def parse_state_snapshot(raw: bytes) -> CapturedState:
    if len(raw) != SNAPSHOT_SIZE:
        raise ValueError(f"Expected {SNAPSHOT_SIZE}-byte state snapshot, got {len(raw)} bytes")

    gpr_vals = struct.unpack_from("<15Q", raw, OFFSET_GPRS)
    gprs = {name: val for name, val in zip(GPR_NAMES, gpr_vals)}
    (rflags,) = struct.unpack_from("<Q", raw, OFFSET_RFLAGS)
    mxcsr, meta = struct.unpack_from("<II", raw, OFFSET_MXCSR)

    vecs: List[Tuple[int, int, int, int]] = []
    for i in range(16):
        q0, q1, q2, q3 = struct.unpack_from("<4Q", raw, OFFSET_VECS + i * 32)
        vecs.append((q0, q1, q2, q3))

    scratch = raw[OFFSET_SCRATCH : OFFSET_SCRATCH + SCRATCH_CAPTURE_LEN]
    return CapturedState(
        gprs=gprs,
        rflags=rflags,
        mxcsr=mxcsr,
        has_ymm=bool(meta & META_HAS_YMM),
        has_scratch=bool(meta & META_HAS_SCRATCH),
        vecs=vecs,
        scratch=scratch,
    )


def _fmt_u128(lo: int, hi: int) -> str:
    return f"{hi:016x}-{lo:016x}"


def _fmt_u256(q0: int, q1: int, q2: int, q3: int) -> str:
    return f"{q3:016x}-{q2:016x}-{q1:016x}-{q0:016x}"


_GPR32_TO_64: Dict[str, str] = {
    "eax": "rax",
    "ebx": "rbx",
    "ecx": "rcx",
    "edx": "rdx",
    "esi": "rsi",
    "edi": "rdi",
    "ebp": "rbp",
}


def diff_states(
    expected: CapturedState,
    actual: CapturedState,
    *,
    compare_scratch: bool = False,
    check_flags: bool = True,
    flags_reg: Optional[str] = None,
    ignore_mxcsr_flags: bool = False,
) -> List[Dict[str, object]]:
    """Diff native x86/x86_64 state (expected) against Box64 state (actual)."""
    diffs: List[Dict[str, object]] = []
    skip_reg = None
    if check_flags and flags_reg:
        fl = flags_reg.lower()
        skip_reg = _GPR32_TO_64.get(fl, fl)

    for reg in GPR_NAMES:
        if reg == skip_reg:
            continue
        exp_v = expected.gprs[reg]
        act_v = actual.gprs[reg]
        if exp_v != act_v:
            diffs.append({
                "register": reg.upper(),
                "expected": f"{exp_v:016x}",
                "actual": f"{act_v:016x}",
            })

    if check_flags:
        exp_f = expected.rflags & STATUS_RFLAGS_MASK
        act_f = actual.rflags & STATUS_RFLAGS_MASK
        if exp_f != act_f:
            diffs.append({
                "register": "RFLAGS",
                "expected": f"{exp_f:016x}",
                "actual": f"{act_f:016x}",
                "eflags_diff": decode_eflags_diff(exp_f, act_f),
            })

    mxcsr_mask = ~0x3F & 0xFFFFFFFF if ignore_mxcsr_flags else 0xFFFFFFFF
    exp_mx = expected.mxcsr & mxcsr_mask
    act_mx = actual.mxcsr & mxcsr_mask
    if exp_mx != act_mx:
        diffs.append({
            "register": "MXCSR",
            "expected": f"{exp_mx:08x}",
            "actual": f"{act_mx:08x}",
        })

    use_ymm = expected.has_ymm and actual.has_ymm
    for i in range(16):
        eq0, eq1, eq2, eq3 = expected.vecs[i]
        aq0, aq1, aq2, aq3 = actual.vecs[i]
        if use_ymm:
            if (eq0, eq1, eq2, eq3) != (aq0, aq1, aq2, aq3):
                diffs.append({
                    "register": f"YMM[{i:02d}]",
                    "expected": _fmt_u256(eq0, eq1, eq2, eq3),
                    "actual": _fmt_u256(aq0, aq1, aq2, aq3),
                })
        else:
            if (eq0, eq1) != (aq0, aq1):
                diffs.append({
                    "register": f"XMM[{i:02d}]",
                    "expected": _fmt_u128(eq0, eq1),
                    "actual": _fmt_u128(aq0, aq1),
                })

    if compare_scratch and expected.scratch != actual.scratch:
        diffs.append({
            "register": "SCRATCH_MEM",
            "expected": " ".join(f"{b:02x}" for b in expected.scratch),
            "actual": " ".join(f"{b:02x}" for b in actual.scratch),
        })

    return diffs


def get_host_cpu_flags() -> Set[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return set()
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("flags"):
            _, _, rhs = line.partition(":")
            return set(rhs.strip().split())
    return set()


def check_native_x86_64_support(require_avx: bool = False) -> Tuple[bool, Optional[str]]:
    """Verify the current host can execute x86_64 (and optionally AVX) ELFs natively."""
    mach = platform.machine().lower()
    if mach not in ("x86_64", "amd64"):
        return False, f"Host architecture is {mach!r}, not x86_64"
    if require_avx:
        flags = get_host_cpu_flags()
        if flags and "avx" not in flags:
            return False, "Host x86_64 CPU does not advertise AVX support"
    return True, None
