# SPDX-License-Identifier: MIT
"""Execute minimal x86_64 test ELFs under Box64 (+ optional QEMU-user)."""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .assembler import BuiltElf
from .parser import DumpedInstruction, MismatchEvent, parse_dynarec_dump, parse_test_mismatches


@dataclasses.dataclass(frozen=True)
class ArchProfile:
    name: str
    qemu_candidates: Tuple[str, ...]
    sysroot_candidates: Tuple[str, ...]


ARCH_PROFILES: Dict[str, ArchProfile] = {
    "arm64": ArchProfile(
        name="arm64",
        qemu_candidates=("qemu-aarch64", "qemu-aarch64-static"),
        sysroot_candidates=("/usr/aarch64-linux-gnu",),
    ),
    "rv64": ArchProfile(
        name="rv64",
        qemu_candidates=("qemu-riscv64", "qemu-riscv64-static"),
        sysroot_candidates=("/usr/riscv64-linux-gnu",),
    ),
    "la64": ArchProfile(
        name="la64",
        qemu_candidates=("qemu-loongarch64", "qemu-loongarch64-static"),
        sysroot_candidates=("/usr/loongarch64-linux-gnu",),
    ),
    "ppc64le": ArchProfile(
        name="ppc64le",
        qemu_candidates=("qemu-ppc64le", "qemu-ppc64le-static"),
        sysroot_candidates=("/usr/powerpc64le-linux-gnu",),
    ),
    "native": ArchProfile(
        name="native",
        qemu_candidates=(),
        sysroot_candidates=(),
    ),
}


@dataclasses.dataclass
class RunConfig:
    arch: str
    box64_bin: str
    qemu_bin: Optional[str] = None
    use_qemu: bool = True
    sysroot: Optional[str] = None
    qemu_cpu: Optional[str] = None
    avx: Optional[int] = 2
    strongmem: Optional[int] = None
    fastnan: Optional[int] = None
    fastround: Optional[int] = None
    safeflags: Optional[int] = None
    x87double: Optional[int] = None
    full_range: bool = False
    extra_env: Dict[str, str] = dataclasses.field(default_factory=dict)
    timeout_sec: float = 30.0


@dataclasses.dataclass
class OracleReport:
    status: str  # "pass" | "fail" | "error"
    arch: str
    exit_code: Optional[int]
    error: Optional[str]
    x64_disassembly: List[str]
    test_range: str
    initial_state: Dict[str, object]
    snippet_host_disassembly: List[DumpedInstruction]
    mismatches: List[MismatchEvent]
    command: List[str]
    box64_env: Dict[str, str]
    raw_output: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "status": self.status,
            "arch": self.arch,
            "exit_code": self.exit_code,
            "error": self.error,
            "test_range": self.test_range,
            "x64_disassembly": self.x64_disassembly,
            "initial_state": self.initial_state,
            "mismatch_count": len(self.mismatches),
            "mismatches": [m.to_dict() for m in self.mismatches],
            "snippet_host_disassembly": [
                d.to_dict() for d in self.snippet_host_disassembly
            ],
            "command": self.command,
            "box64_env": self.box64_env,
        }
        if self.raw_output is not None:
            out["raw_output"] = self.raw_output
        return out


def resolve_qemu_and_sysroot(
    arch: str,
    qemu_override: Optional[str],
    sysroot_override: Optional[str],
    use_qemu: bool,
) -> Tuple[Optional[str], Optional[str]]:
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported arch: {arch!r}. Choose from {sorted(ARCH_PROFILES)}")

    if not use_qemu or arch == "native":
        return None, None

    profile = ARCH_PROFILES[arch]
    qemu_bin = qemu_override
    if not qemu_bin:
        for cand in profile.qemu_candidates:
            found = shutil.which(cand)
            if found:
                qemu_bin = found
                break
    if not qemu_bin:
        raise FileNotFoundError(
            f"No QEMU user-mode binary found for arch={arch!r} "
            f"(tried {', '.join(profile.qemu_candidates)}). "
            "Install qemu-user or pass --qemu / --no-qemu."
        )

    sysroot = sysroot_override
    if sysroot is None:
        for cand in profile.sysroot_candidates:
            if Path(cand).is_dir():
                sysroot = cand
                break

    return qemu_bin, sysroot


def run_oracle(
    built: BuiltElf,
    config: RunConfig,
    *,
    include_raw: bool = False,
) -> OracleReport:
    """Execute the compiled test ELF under Box64 and parse results into an OracleReport."""
    qemu_bin, sysroot = resolve_qemu_and_sysroot(
        config.arch, config.qemu_bin, config.sysroot, config.use_qemu
    )

    test_range = (
        "1" if config.full_range else f"0x{built.test_start:x}-0x{built.test_end:x}"
    )

    box64_env: Dict[str, str] = {
        "BOX64_NOBANNER": "1",
        "BOX64_DYNAREC": "1",
        "BOX64_DYNAREC_TEST": test_range,
        "BOX64_DYNAREC_DUMP": "1",
        "BOX64_DYNAREC_TEST_NODUMP": "1",
        "BOX64_DYNAREC_LOG": "0",
        "BOX64_LOG": "0",
    }
    if config.avx is not None:
        box64_env["BOX64_AVX"] = str(config.avx)
    if config.strongmem is not None:
        box64_env["BOX64_DYNAREC_STRONGMEM"] = str(config.strongmem)
    if config.fastnan is not None:
        box64_env["BOX64_DYNAREC_FASTNAN"] = str(config.fastnan)
    if config.fastround is not None:
        box64_env["BOX64_DYNAREC_FASTROUND"] = str(config.fastround)
    if config.safeflags is not None:
        box64_env["BOX64_DYNAREC_SAFEFLAGS"] = str(config.safeflags)
    if config.x87double is not None:
        box64_env["BOX64_DYNAREC_X87DOUBLE"] = str(config.x87double)
    box64_env.update(config.extra_env)

    cmd: List[str] = []
    if qemu_bin:
        cmd.append(qemu_bin)
        if config.qemu_cpu:
            cmd.extend(["-cpu", config.qemu_cpu])
        if sysroot:
            cmd.extend(["-L", sysroot])
    cmd.extend([config.box64_bin, str(built.elf_path)])

    env = os.environ.copy()
    env.update(box64_env)

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=config.timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raw = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return OracleReport(
            status="error",
            arch=config.arch,
            exit_code=None,
            error=f"Execution timed out after {config.timeout_sec}s",
            x64_disassembly=built.disassembly,
            test_range=test_range,
            initial_state=built.initial_state,
            snippet_host_disassembly=[],
            mismatches=[],
            command=cmd,
            box64_env=box64_env,
            raw_output=raw if include_raw else None,
        )
    except FileNotFoundError as exc:
        return OracleReport(
            status="error",
            arch=config.arch,
            exit_code=None,
            error=f"Executable not found: {exc}",
            x64_disassembly=built.disassembly,
            test_range=test_range,
            initial_state=built.initial_state,
            snippet_host_disassembly=[],
            mismatches=[],
            command=cmd,
            box64_env=box64_env,
        )

    combined = proc.stdout or ""
    dumped = parse_dynarec_dump(combined)
    mismatches = parse_test_mismatches(
        combined,
        dumped,
        test_start=built.test_start,
        snippet_end=built.snippet_end,
        flags_push_addr=built.flags_push_addr,
        flags_pop_addr=built.flags_pop_addr,
        flags_reg=built.flags_reg,
    )

    snippet_dumped = [
        inst
        for addr, inst in sorted(dumped.items())
        if built.test_start <= addr < built.snippet_end
    ]

    error: Optional[str] = None
    if mismatches:
        status = "fail"
    elif proc.returncode != 0:
        status = "error"
        error = f"Box64 process exited with non-zero status {proc.returncode}"
    elif not snippet_dumped:
        status = "error"
        error = (
            "No DynaRec dump was captured for the test range "
            f"(0x{built.test_start:x}-0x{built.snippet_end:x}); "
            "the instruction may have fallen back to the interpreter or failed to emit."
        )
    else:
        status = "pass"

    return OracleReport(
        status=status,
        arch=config.arch,
        exit_code=proc.returncode,
        error=error,
        x64_disassembly=built.disassembly,
        test_range=test_range,
        initial_state=built.initial_state,
        snippet_host_disassembly=snippet_dumped,
        mismatches=mismatches,
        command=cmd,
        box64_env=box64_env,
        raw_output=combined if include_raw else None,
    )
