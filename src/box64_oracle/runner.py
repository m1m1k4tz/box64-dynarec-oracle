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
from .parser import (
    DumpedInstruction,
    MismatchEvent,
    compute_codegen_metrics,
    parse_dynarec_dump,
    parse_emitted_blocks,
    parse_test_mismatches,
)
from .rv64 import issue_3527_diagnostic_hint, resolve_rv64_profile
from .state import CapturedState, check_native_x86_64_support, diff_states, parse_state_snapshot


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
        qemu_candidates=("qemu-riscv64-static", "qemu-riscv64"),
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
    rv64_profile: Optional[str] = None
    avx: Optional[int] = 2
    strongmem: Optional[int] = None
    fastnan: Optional[int] = None
    fastround: Optional[int] = None
    safeflags: Optional[int] = None
    x87double: Optional[int] = None
    nativeflags: Optional[int] = None
    nohostext: Optional[str] = None
    dynarec_test: bool = True
    full_range: bool = False
    compare_native: bool = False
    ignore_mxcsr_flags: bool = False
    allow_interpreter_fallback: bool = False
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
    native_comparison: Optional[Dict[str, object]] = None
    cosim_3527_hint: Optional[str] = None
    interpreter_fallback: bool = False
    box64_state: Optional[CapturedState] = None
    codegen_metrics: Optional[Dict[str, object]] = None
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
        if self.codegen_metrics is not None:
            out["codegen_metrics"] = self.codegen_metrics
        if self.interpreter_fallback:
            out["interpreter_fallback"] = True
        if self.native_comparison is not None:
            out["native_comparison"] = self.native_comparison
        if self.cosim_3527_hint is not None:
            out["cosim_3527_hint"] = self.cosim_3527_hint
        if self.raw_output is not None:
            out["raw_output"] = self.raw_output
        return out


def resolve_qemu_and_sysroot(
    arch: str,
    qemu_override: Optional[str],
    sysroot_override: Optional[str],
    use_qemu: bool,
    *,
    qemu_cpu: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported arch: {arch!r}. Choose from {sorted(ARCH_PROFILES)}")

    if not use_qemu or arch == "native":
        return None, None

    profile = ARCH_PROFILES[arch]
    qemu_bin = qemu_override
    if not qemu_bin:
        found_cands: List[str] = []
        for cand in profile.qemu_candidates:
            found = shutil.which(cand)
            if found and found not in found_cands:
                found_cands.append(found)
        if found_cands:
            qemu_bin = found_cands[0]
            if qemu_cpu and len(found_cands) > 1:
                from .rv64 import probe_qemu_cpu_support

                for cand_path in found_cands:
                    ok, _ = probe_qemu_cpu_support(cand_path, qemu_cpu)
                    if ok:
                        qemu_bin = cand_path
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


def run_native_snapshot(
    built: BuiltElf,
    *,
    timeout_sec: float = 30.0,
    state_path: Optional[Path] = None,
) -> Tuple[Optional[CapturedState], Optional[Dict[str, object]]]:
    """Execute the test ELF natively on x86_64 once and return (CapturedState, None) or (None, status_dict)."""
    if not built.capture_state:
        return None, {
            "status": "skipped",
            "reason": "ELF was built without capture_state=True",
            "diffs": [],
        }
    ok_host, skip_reason = check_native_x86_64_support(require_avx=built.capture_avx)
    if not ok_host:
        return None, {
            "status": "skipped",
            "reason": skip_reason,
            "diffs": [],
        }

    native_state_path = state_path or (built.elf_path.parent / "native_state.bin")
    native_state_path.unlink(missing_ok=True)
    try:
        nproc = subprocess.run(
            [str(built.elf_path), str(native_state_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec,
            check=False,
        )
        if nproc.returncode != 0:
            return None, {
                "status": "error",
                "reason": f"Native x86_64 execution exited with status {nproc.returncode}",
                "exit_code": nproc.returncode,
                "diffs": [],
            }
        if not native_state_path.is_file():
            return None, {
                "status": "error",
                "reason": "State snapshot missing (native=False)",
                "diffs": [],
            }
        return parse_state_snapshot(native_state_path.read_bytes()), None
    except subprocess.TimeoutExpired:
        return None, {
            "status": "error",
            "reason": f"Native x86_64 execution timed out after {timeout_sec}s",
            "diffs": [],
        }
    except (OSError, ValueError) as exc:
        return None, {
            "status": "error",
            "reason": str(exc),
            "diffs": [],
        }


def run_oracle(
    built: BuiltElf,
    config: RunConfig,
    *,
    include_raw: bool = False,
    state_suffix: str = "",
    native_state_override: Optional[Tuple[Optional[CapturedState], Optional[Dict[str, object]]]] = None,
) -> OracleReport:
    """Execute the compiled test ELF under Box64 and parse results into an OracleReport."""
    effective_qemu_cpu = config.qemu_cpu
    if not effective_qemu_cpu and config.rv64_profile:
        effective_qemu_cpu = resolve_rv64_profile(config.rv64_profile).qemu_cpu

    qemu_bin, sysroot = resolve_qemu_and_sysroot(
        config.arch,
        config.qemu_bin,
        config.sysroot,
        config.use_qemu,
        qemu_cpu=effective_qemu_cpu,
    )

    if not config.dynarec_test:
        test_range = "disabled"
    elif config.full_range:
        test_range = "1"
    else:
        test_range = f"0x{built.test_start:x}-0x{built.test_end:x}"

    box64_env: Dict[str, str] = {
        "BOX64_NOBANNER": "1",
        "BOX64_DYNAREC": "1",
        "BOX64_DYNAREC_TEST": "0" if not config.dynarec_test else test_range,
        "BOX64_DYNAREC_DUMP": "1",
        "BOX64_DYNAREC_TEST_NODUMP": "1",
        "BOX64_DYNAREC_LOG": "0",
        "BOX64_LOG": "0",
    }
    if built.m32:
        box64_env["BOX32_PERSONA32BITS"] = "1"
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
    if config.nativeflags is not None:
        box64_env["BOX64_DYNAREC_NATIVEFLAGS"] = str(config.nativeflags)
    if config.nohostext is not None:
        box64_env["BOX64_DYNAREC_NOHOSTEXT"] = config.nohostext
    box64_env.update(config.extra_env)

    box64_state_path = built.elf_path.parent / f"box64_state{state_suffix}.bin"
    native_state_path = built.elf_path.parent / f"native_state{state_suffix}.bin"
    if built.capture_state:
        box64_state_path.unlink(missing_ok=True)
        if native_state_override is None:
            native_state_path.unlink(missing_ok=True)

    cmd: List[str] = []
    if qemu_bin:
        cmd.append(qemu_bin)
        if effective_qemu_cpu:
            cmd.extend(["-cpu", effective_qemu_cpu])
        if sysroot:
            cmd.extend(["-L", sysroot])
    cmd.extend([config.box64_bin, str(built.elf_path)])
    if built.capture_state:
        cmd.append(str(box64_state_path))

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
    emitted_blocks = parse_emitted_blocks(combined)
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
    codegen_metrics = compute_codegen_metrics(snippet_dumped, emitted_blocks)

    box64_state: Optional[CapturedState] = None
    if built.capture_state and box64_state_path.is_file():
        try:
            box64_state = parse_state_snapshot(box64_state_path.read_bytes())
        except (OSError, ValueError):
            box64_state = None

    native_comparison: Optional[Dict[str, object]] = None
    native_failed = False
    if config.compare_native:
        if native_state_override is not None:
            native_st, native_err = native_state_override
        else:
            native_st, native_err = run_native_snapshot(
                built,
                timeout_sec=config.timeout_sec,
                state_path=native_state_path,
            )

        if native_err is not None:
            native_comparison = dict(native_err)
        elif native_st is None or box64_state is None:
            native_comparison = {
                "status": "error",
                "reason": (
                    "State snapshot missing "
                    f"(native={native_st is not None}, box64={box64_state is not None})"
                ),
                "diffs": [],
            }
        else:
            ndiffs = diff_states(
                native_st,
                box64_state,
                compare_scratch=built.scratch_reg is not None,
                check_flags=built.flags_reg is not None,
                flags_reg=built.flags_reg,
                ignore_mxcsr_flags=config.ignore_mxcsr_flags,
            )
            native_failed = len(ndiffs) > 0
            native_comparison = {
                "status": "fail" if native_failed else "pass",
                "diff_count": len(ndiffs),
                "diffs": ndiffs,
            }

    interpreter_fallback = not snippet_dumped
    error: Optional[str] = None
    if mismatches or native_failed:
        status = "fail"
    elif proc.returncode != 0:
        status = "error"
        error = f"Box64 process exited with non-zero status {proc.returncode}"
    elif interpreter_fallback and not config.allow_interpreter_fallback:
        status = "error"
        error = (
            "No DynaRec dump was captured for the test range "
            f"(0x{built.test_start:x}-0x{built.snippet_end:x}); "
            "the instruction may have fallen back to the interpreter or failed to emit."
        )
    elif native_comparison and native_comparison.get("status") == "error":
        status = "error"
        error = str(native_comparison.get("reason"))
    else:
        status = "pass"

    hint_3527 = issue_3527_diagnostic_hint(
        config.arch,
        dynarec_test=config.dynarec_test,
        nativeflags=config.nativeflags,
        status=status,
    )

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
        native_comparison=native_comparison,
        cosim_3527_hint=hint_3527,
        interpreter_fallback=interpreter_fallback,
        box64_state=box64_state,
        codegen_metrics=codegen_metrics,
        raw_output=combined if include_raw else None,
    )
