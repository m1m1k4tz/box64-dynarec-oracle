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
