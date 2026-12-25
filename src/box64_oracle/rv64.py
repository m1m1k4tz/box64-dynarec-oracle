# SPDX-License-Identifier: MIT
"""RV64 QEMU CPU extension profiles, capability probing, and #3527 cosim helpers."""

from __future__ import annotations

import dataclasses
import functools
import re
import subprocess
from typing import Dict, List, Optional, Tuple


@dataclasses.dataclass(frozen=True)
class Rv64CpuProfile:
    name: str
    qemu_cpu: str
    description: str
    vlen: Optional[int]
    extensions: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "qemu_cpu": self.qemu_cpu,
            "description": self.description,
            "vlen": self.vlen,
            "extensions": list(self.extensions),
        }


RV64_CPU_PROFILES: Dict[str, Rv64CpuProfile] = {
    "scalar": Rv64CpuProfile(
        name="scalar",
        qemu_cpu="rv64,v=false",
        description="RV64GC scalar baseline (Vector disabled)",
        vlen=None,
        extensions=(),
    ),
    "bitmanip": Rv64CpuProfile(
        name="bitmanip",
        qemu_cpu="rv64,v=false,zba=true,zbb=true,zbc=true,zbs=true",
        description="RV64GC + Zba/Zbb/Zbc/Zbs (Vector disabled)",
        vlen=None,
        extensions=("zba", "zbb", "zbc", "zbs"),
    ),
    "vlen128": Rv64CpuProfile(
        name="vlen128",
        qemu_cpu="rv64,v=true,vlen=128,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=false",
        description="RVV 1.0 VLEN=128 + Zba/Zbb/Zbs (Zfa disabled)",
        vlen=128,
        extensions=("v", "zba", "zbb", "zbs"),
    ),
    "vlen256": Rv64CpuProfile(
        name="vlen256",
        qemu_cpu="rv64,v=true,vlen=256,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=false",
        description="RVV 1.0 VLEN=256 + Zba/Zbb/Zbs (Zfa disabled)",
        vlen=256,
        extensions=("v", "zba", "zbb", "zbs"),
    ),
    "vlen128_zfa": Rv64CpuProfile(
        name="vlen128_zfa",
        qemu_cpu="rv64,v=true,vlen=128,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=true",
        description="RVV 1.0 VLEN=128 + Zba/Zbb/Zbs + Zfa",
        vlen=128,
        extensions=("v", "zba", "zbb", "zbs", "zfa"),
    ),
    "vlen256_zfa": Rv64CpuProfile(
        name="vlen256_zfa",
        qemu_cpu="rv64,v=true,vlen=256,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=true",
        description="RVV 1.0 VLEN=256 + Zba/Zbb/Zbs + Zfa",
        vlen=256,
        extensions=("v", "zba", "zbb", "zbs", "zfa"),
    ),
    "vlen256_full": Rv64CpuProfile(
        name="vlen256_full",
        qemu_cpu="rv64,v=true,vlen=256,vext_spec=v1.0,zba=true,zbb=true,zbc=true,zbs=true,zfa=true,zicond=true,zvkned=true,zvbc=true,zvfh=true",
        description="RVV 1.0 VLEN=256 + Zba/Zbb/Zbc/Zbs + Zfa + Zicond + Zvkned + Zvbc + Zvfh",
        vlen=256,
        extensions=("v", "zba", "zbb", "zbc", "zbs", "zfa", "zicond", "zvkned", "zvbc", "zvfh"),
    ),
    "vlen128_zvbb": Rv64CpuProfile(
        name="vlen128_zvbb",
        qemu_cpu="rv64,v=true,vlen=128,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zvbb=true,zfa=false",
        description="RVV 1.0 VLEN=128 + Zba/Zbb/Zbs + Zvbb (VUNPCKHPS / VPHMINPOSUW fast paths)",
        vlen=128,
        extensions=("v", "zba", "zbb", "zbs", "zvbb"),
    ),
    "vlen256_zvbb": Rv64CpuProfile(
        name="vlen256_zvbb",
        qemu_cpu="rv64,v=true,vlen=256,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zvbb=true,zfa=false",
        description="RVV 1.0 VLEN=256 + Zba/Zbb/Zbs + Zvbb (VUNPCKHPS / VPHMINPOSUW fast paths)",
        vlen=256,
        extensions=("v", "zba", "zbb", "zbs", "zvbb"),
    ),
    "vlen128_zfa_zacas": Rv64CpuProfile(
        name="vlen128_zfa_zacas",
        qemu_cpu="rv64,v=true,vlen=128,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=true,zacas=true",
        description="RVV 1.0 VLEN=128 + Zba/Zbb/Zbs + Zfa + Zacas",
        vlen=128,
        extensions=("v", "zba", "zbb", "zbs", "zfa", "zacas"),
    ),
    "vlen256_zfa_zacas": Rv64CpuProfile(
        name="vlen256_zfa_zacas",
        qemu_cpu="rv64,v=true,vlen=256,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=true,zacas=true",
        description="RVV 1.0 VLEN=256 + Zba/Zbb/Zbs + Zfa + Zacas",
        vlen=256,
        extensions=("v", "zba", "zbb", "zbs", "zfa", "zacas"),
    ),
    "thead": Rv64CpuProfile(
        name="thead",
        qemu_cpu="thead-c906",
        description="T-Head C906 (XThead*)",
        vlen=128,
        extensions=("xthead",),
    ),
    "xtheadvector": Rv64CpuProfile(
        name="xtheadvector",
        qemu_cpu="rv64,xtheadvector=true",
        description="RV64 + XTheadVector 0.7.1 (requires QEMU with xtheadvector support)",
        vlen=128,
        extensions=("xtheadvector",),
    ),
}


@dataclasses.dataclass(frozen=True)
class Rv64RegressionCase:
    """Targeted x86_64 AVX/SIMD test case for RV64 VLEN=128 / RVV edge-case verification."""

    name: str
    asm: str
    hazard: str
    xmms: Dict[str, Tuple[int, int]] = dataclasses.field(default_factory=dict)
    ymms: Dict[str, Tuple[int, int, int, int]] = dataclasses.field(default_factory=dict)
    requires_zvbb: bool = False
    requires_fastnan: bool = False


# Curated VEX.128 (vex.l == 0) regression cases covering all 7 audited VLEN=128 RVV
# emitter hazards (10 opcodes) plus vector-only VEX.128 FMA/VDPPD paths.
# Upper 128-bit YMM halves are seeded with non-zero sentinels to verify VEX.128 zeroing.
_SENTINEL_HI = (0xDEADBEEFCAFEBABE, 0x0123456789ABCDEF)
_F32_LANES_A = (0x3F80000040000000, 0x4040000040800000)  # [2.0, 1.0, 4.0, 3.0]
_F32_LANES_B = (0x40A0000040C00000, 0x40E0000041000000)  # [6.0, 5.0, 8.0, 7.0]
_F64_LANES_A = (0x3FF8000000000000, 0x4004000000000000)  # [1.5, 2.5]
_F64_LANES_B = (0x4008000000000000, 0x4010000000000000)  # [3.0, 4.0]

RV64_VLEN128_AVX_HAZARDS: Tuple[Rv64RegressionCase, ...] = (
    Rv64RegressionCase(
        name="vunpckhps_128",
        asm="vunpckhps xmm0, xmm1, xmm2",
        hazard="LMULF2 VLMAX=8B VSLIDEDOWN_VI(..., 2) zeroes upper lanes under zvbb",
        ymms={
            "ymm0": (0x1111111122222222, 0x3333333344444444, *_SENTINEL_HI),
            "ymm1": (*_F32_LANES_A, *_SENTINEL_HI),
            "ymm2": (*_F32_LANES_B, *_SENTINEL_HI),
        },
        requires_zvbb=True,
    ),
    Rv64RegressionCase(
        name="vpunpckhbw_128",
        asm="vpunpckhbw xmm0, xmm1, xmm2",
        hazard="LMULF2 VLMAX=8B VSLIDEDOWN_VI(..., 8) zeroes upper bytes",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (0x0807060504030201, 0x100F0E0D0C0B0A09, *_SENTINEL_HI),
            "ymm2": (0x8887868584838281, 0x908F8E8D8C8B8A89, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vpunpckhwd_128",
        asm="vpunpckhwd xmm0, xmm1, xmm2",
        hazard="LMULF2 VLMAX=8B VSLIDEDOWN_VI(..., 4) zeroes upper words",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (0x0004000300020001, 0x0008000700060005, *_SENTINEL_HI),
            "ymm2": (0x1004100310021001, 0x1008100710061005, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vpunpckhdq_128",
        asm="vpunpckhdq xmm0, xmm1, xmm2",
        hazard="LMULF2 VLMAX=8B VSLIDEDOWN_VI(..., 2) zeroes upper dwords",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (0x0000000200000001, 0x0000000400000003, *_SENTINEL_HI),
            "ymm2": (0x1000000210000001, 0x1000000410000003, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vpackuswb_128",
        asm="vpackuswb xmm0, xmm1, xmm2",
        hazard="simd_set_width(32) clamps vl to 16B on VLEN=128; VSLIDEUP_VI leaves joined+1 uninitialized",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (0x00FF0080FFFE0001, 0x0123007F00008000, *_SENTINEL_HI),
            "ymm2": (0x0010002000300040, 0x0200FFFF00AA0055, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vpackusdw_128",
        asm="vpackusdw xmm0, xmm1, xmm2",
        hazard="simd_set_width(32) clamps vl to 16B on VLEN=128; VSLIDEUP_VI leaves joined+1 uninitialized",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (0x0000FFFF00000001, 0x8000000000012345, *_SENTINEL_HI),
            "ymm2": (0x0000123400005678, 0xFFFFFFFF0000ABCD, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vhaddps_128",
        asm="vhaddps xmm0, xmm1, xmm2",
        hazard="simd_set_width(32) clamps vl to 2 on VLEN=128; VSLIDEUP_VI leaves grouped+1 uninitialized",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (*_F32_LANES_A, *_SENTINEL_HI),
            "ymm2": (*_F32_LANES_B, *_SENTINEL_HI),
        },
        requires_fastnan=True,
    ),
    Rv64RegressionCase(
        name="vhsubps_128",
        asm="vhsubps xmm0, xmm1, xmm2",
        hazard="simd_set_width(32) clamps vl to 2 on VLEN=128; VSLIDEUP_VI leaves grouped+1 uninitialized",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (*_F32_LANES_A, *_SENTINEL_HI),
            "ymm2": (*_F32_LANES_B, *_SENTINEL_HI),
        },
        requires_fastnan=True,
    ),
    Rv64RegressionCase(
        name="vphminposuw_128",
        asm="vphminposuw xmm0, xmm1",
        hazard="rvv_set_config(SEW32, LMUL1, 8) clamps vl=4 on VLEN=128 under zvbb, missing min in lanes 4..7",
        ymms={
            "ymm0": (0xAAAAAAAAAAAAAAAA, 0xBBBBBBBBBBBBBBBB, *_SENTINEL_HI),
            # Minimum u16 (0x0003) deliberately placed in lane 6 (upper 64 bits)
            "ymm1": (0x0050004000300020, 0x0090000300700060, *_SENTINEL_HI),
        },
        requires_zvbb=True,
    ),
    Rv64RegressionCase(
        name="vmpsadbw_128",
        asm="vmpsadbw xmm0, xmm1, xmm2, 0x00",
        hazard="rvv_set_config(SEW8, LMUL1, 32) clamps vl=16 on VLEN=128; VSLIDEDOWN_VI(..., 16) zeroes terms",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (0x0807060504030201, 0x100F0E0D0C0B0A09, *_SENTINEL_HI),
            "ymm2": (0x020406080A0C0E10, 0x121416181A1C1E20, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vfmadd231ps_128",
        asm="vfmadd231ps xmm0, xmm1, xmm2",
        hazard="Vector-only FMA3 opcode drops to C interpreter on VLEN=128 while vlen>=32 gate is active",
        ymms={
            "ymm0": (*_F32_LANES_A, *_SENTINEL_HI),
            "ymm1": (*_F32_LANES_B, *_SENTINEL_HI),
            "ymm2": (*_F32_LANES_A, *_SENTINEL_HI),
        },
    ),
    Rv64RegressionCase(
        name="vdppd_128",
        asm="vdppd xmm0, xmm1, xmm2, 0x31",
        hazard="Vector-only VDPPD opcode drops to C interpreter on VLEN=128 while vlen>=32 gate is active",
        ymms={
            "ymm0": (0, 0, *_SENTINEL_HI),
            "ymm1": (*_F64_LANES_A, *_SENTINEL_HI),
            "ymm2": (*_F64_LANES_B, *_SENTINEL_HI),
        },
    ),
)

DEFAULT_RV64_AB_PROFILES: Tuple[str, ...] = (
    "vlen128",
    "vlen256",
    "vlen256_zfa",
    "vlen256_zfa_zacas",
)

_UNSUPPORTED_PROP_RE = re.compile(
    r"(?:Property '[^']+' not found|can't apply global [^\n]+|unable to find CPU model [^\n]+)",
    re.IGNORECASE,
)


def resolve_rv64_profile(profile_name: str) -> Rv64CpuProfile:
    key = profile_name.strip().lower()
    if key not in RV64_CPU_PROFILES:
        raise ValueError(
            f"Unknown RV64 profile {profile_name!r}. "
            f"Choose from: {', '.join(sorted(RV64_CPU_PROFILES))}"
        )
    return RV64_CPU_PROFILES[key]


def parse_rv64_profiles_spec(spec: str) -> List[Rv64CpuProfile]:
    """Parse --rv64-profiles spec ('default', 'all', or comma-separated profile names)."""
    raw = spec.strip().lower()
    if not raw:
        raise ValueError("Empty --rv64-profiles specification")
    if raw == "default":
        return [RV64_CPU_PROFILES[k] for k in DEFAULT_RV64_AB_PROFILES]
    if raw == "all":
        return list(RV64_CPU_PROFILES.values())
    out: List[Rv64CpuProfile] = []
    seen = set()
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        prof = resolve_rv64_profile(p)
        if prof.name not in seen:
            seen.add(prof.name)
            out.append(prof)
    if not out:
        raise ValueError("No valid profiles in --rv64-profiles")
    return out


@functools.lru_cache(maxsize=64)
def probe_qemu_cpu_support(qemu_bin: str, qemu_cpu: str) -> Tuple[bool, Optional[str]]:
    """Check whether qemu_bin accepts -cpu <qemu_cpu> without rejecting properties."""
    try:
        proc = subprocess.run(
            [qemu_bin, "-cpu", qemu_cpu, "/dev/null"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Failed to probe {qemu_bin}: {exc}"

    output = proc.stdout or ""
    match = _UNSUPPORTED_PROP_RE.search(output)
    if match:
        return False, match.group(0).strip()
    return True, None


def issue_3527_diagnostic_hint(
    arch: str,
    *,
    dynarec_test: bool,
    nativeflags: Optional[int],
    status: str,
) -> Optional[str]:
    """Return a targeted hint when RV64/LA64 BOX64_DYNAREC_TEST fails with nativeflags enabled."""
    if arch not in ("rv64", "la64"):
        return None
    if not dynarec_test or nativeflags == 0 or status == "pass":
        return None
    return (
        "Box64 #3527 (dynarec_native_pass.c:275-290 missing SPILL_NF_REGISTERS/RESTORE_NF_REGISTERS "
        "around x64test_step) can cause false failures/crashes under BOX64_DYNAREC_TEST with "
        "BOX64_DYNAREC_NATIVEFLAGS=1 on RV64/LA64. Re-run with --nativeflags 0, --no-dynarec-test "
        "--compare-native, or --cosim-3527 to isolate."
    )
