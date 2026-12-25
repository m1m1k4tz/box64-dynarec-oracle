# SPDX-License-Identifier: MIT
"""Assemble x86_64 snippets or raw hex bytes into minimal static ELF binaries."""

from __future__ import annotations

import dataclasses
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

GPR_NAMES: Tuple[str, ...] = (
    "rax", "rcx", "rdx", "rbx", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
GPR32_NAMES: Tuple[str, ...] = ("eax", "ecx", "edx", "ebx", "ebp", "esi", "edi")
_GPR64_TO_32: Dict[str, str] = {
    "rax": "eax",
    "rcx": "ecx",
    "rdx": "edx",
    "rbx": "ebx",
    "rbp": "ebp",
    "rsi": "esi",
    "rdi": "edi",
}
XMM_NAMES: Tuple[str, ...] = tuple(f"xmm{i}" for i in range(16))
YMM_NAMES: Tuple[str, ...] = tuple(f"ymm{i}" for i in range(16))


class AssemblyError(RuntimeError):
    """Raised when assembling or linking the test snippet fails."""


@dataclasses.dataclass
class BuiltElf:
    """Metadata and path for a compiled test ELF binary."""

    elf_path: Path
    asm_source: str
    test_start: int
    test_end: int
    snippet_end: int
    flags_push_addr: Optional[int]
    flags_pop_addr: Optional[int]
    flags_reg: Optional[str]
    disassembly: List[str]
    initial_state: Dict[str, object]
    capture_state: bool = False
    capture_avx: bool = False
    scratch_reg: Optional[str] = None
    m32: bool = False


def parse_hex_bytes(spec: str) -> bytes:
    """Parse raw x86_64 hex bytes from flexible formats (spaces, commas, 0x prefixes)."""
    cleaned = re.sub(r"0[xX]", " ", spec)
    cleaned = re.sub(r"[,;:\t\r\n]+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("Empty hex byte string")

    tokens = cleaned.split()
    out = bytearray()
    for tok in tokens:
        if not re.fullmatch(r"[0-9a-fA-F]+", tok):
            raise ValueError(f"Invalid hex token: {tok!r}")
        if len(tok) % 2 != 0:
            raise ValueError(f"Odd-length hex token: {tok!r}")
        for i in range(0, len(tok), 2):
            out.append(int(tok[i : i + 2], 16))
    return bytes(out)


def parse_u64(val: str) -> int:
    v = int(val.strip(), 0)
    if v < 0:
        v &= (1 << 64) - 1
    if v >= (1 << 64):
        raise ValueError(f"Value out of 64-bit range: {val!r}")
    return v


def parse_u128(val: str) -> Tuple[int, int]:
    """Parse a 128-bit hex value (optionally 'hi-lo' or single 0x... hex) -> (lo64, hi64)."""
    s = val.strip().replace("_", "")
    if "-" in s and not s.startswith("-"):
        hi_s, lo_s = s.split("-", 1)
        hi = int(hi_s, 16)
        lo = int(lo_s, 16)
        return lo & ((1 << 64) - 1), hi & ((1 << 64) - 1)
    v = int(s, 16) if not s.lower().startswith("0x") else int(s, 0)
    if v < 0 or v >= (1 << 128):
        raise ValueError(f"Value out of 128-bit range: {val!r}")
    return v & ((1 << 64) - 1), (v >> 64) & ((1 << 64) - 1)


def parse_u256(val: str) -> Tuple[int, int, int, int]:
    """Parse a 256-bit hex value -> (q0, q1, q2, q3) little-endian 64-bit lanes."""
    s = val.strip().replace("_", "").replace("-", "")
    v = int(s, 16) if not s.lower().startswith("0x") else int(s, 0)
    if v < 0 or v >= (1 << 256):
        raise ValueError(f"Value out of 256-bit range: {val!r}")
    mask = (1 << 64) - 1
    return (v & mask, (v >> 64) & mask, (v >> 128) & mask, (v >> 192) & mask)


def generate_seeded_state(
    seed: int,
    seed_avx: bool = False,
    scratch_reg: Optional[str] = None,
) -> Tuple[Dict[str, int], Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int, int, int]]]:
    """Deterministically generate non-trivial GPR/XMM/YMM values from an integer seed."""
    rng = random.Random(seed)
    gprs: Dict[str, int] = {}
    for reg in GPR_NAMES:
        if scratch_reg and reg == scratch_reg.lower():
            continue
        gprs[reg] = rng.getrandbits(64)

    xmms: Dict[str, Tuple[int, int]] = {}
    ymms: Dict[str, Tuple[int, int, int, int]] = {}
    if seed_avx:
        for reg in YMM_NAMES:
            ymms[reg] = (
                rng.getrandbits(64),
                rng.getrandbits(64),
                rng.getrandbits(64),
                rng.getrandbits(64),
            )
    else:
        for reg in XMM_NAMES:
            xmms[reg] = (rng.getrandbits(64), rng.getrandbits(64))
    return gprs, xmms, ymms


def _normalize_asm_lines(asm: str) -> List[str]:
    lines: List[str] = []
    for raw in asm.splitlines():
        for part in raw.split(";"):
            stripped = part.strip()
            if stripped:
                lines.append(stripped)
    return lines


def _generate_assembly_source_32(
    *,
    asm: Optional[str],
    hex_bytes: Optional[bytes],
    syntax: str,
    gprs: Dict[str, int],
    xmms: Dict[str, Tuple[int, int]],
    mxcsr: Optional[int],
    scratch_reg: Optional[str],
    check_flags: bool,
    flags_reg: str,
    capture_state: bool = False,
) -> Tuple[str, Dict[str, object]]:
    """Generate 32-bit i386 GNU assembler (.s) source for Box32 testing."""
    norm_gprs: Dict[str, int] = {}
    for k, v in gprs.items():
        kl = k.lower()
        if kl in GPR32_NAMES:
            norm_gprs[kl] = v & 0xFFFFFFFF
        elif kl in _GPR64_TO_32:
            norm_gprs[_GPR64_TO_32[kl]] = v & 0xFFFFFFFF
        elif kl in GPR_NAMES:
            # Drop r8-r15 from 64-bit seeded state in 32-bit mode
            continue
        else:
            raise ValueError(f"Unsupported 32-bit GPR: {k!r}")

    scratch_reg_l: Optional[str] = None
    if scratch_reg:
        sl = scratch_reg.lower()
        scratch_reg_l = _GPR64_TO_32.get(sl, sl)
        if scratch_reg_l not in GPR32_NAMES:
            raise ValueError(f"Unsupported 32-bit scratch register: {scratch_reg!r}")

    fl = flags_reg.lower()
    if fl == "r15":
        flags_reg_l = "esi" if scratch_reg_l == "ebp" else "ebp"
    else:
        flags_reg_l = _GPR64_TO_32.get(fl, fl)
    if check_flags and flags_reg_l not in GPR32_NAMES:
        raise ValueError(f"Unsupported 32-bit flags capture register: {flags_reg!r}")

    effective_mxcsr = mxcsr if mxcsr is not None else (0x1F80 if capture_state else None)

    rodata: List[str] = [".section .rodata", ".align 16"]
    init_code: List[str] = []

    if capture_state:
        init_code.append("    mov DWORD PTR [__oracle_saved_esp], esp")

    if effective_mxcsr is not None:
        rodata.append("__oracle_mxcsr:")
        rodata.append(f"    .long 0x{effective_mxcsr & 0xFFFFFFFF:08x}")
        init_code.append("    ldmxcsr DWORD PTR [__oracle_mxcsr]")

    for reg, (lo, hi) in sorted(xmms.items()):
        idx = int(reg[3:])
        if idx >= 8:
            continue
        lbl = f"__oracle_{reg}"
        rodata.append(".align 16")
        rodata.append(f"{lbl}:")
        rodata.append(f"    .quad 0x{lo:016x}, 0x{hi:016x}")
        init_code.append(f"    movdqa {reg}, XMMWORD PTR [{lbl}]")

    init_code.append("    push 0x202")
    init_code.append("    popfd")

    for reg in GPR32_NAMES:
        if scratch_reg_l and reg == scratch_reg_l:
            continue
        if reg in norm_gprs:
            init_code.append(f"    mov {reg}, 0x{norm_gprs[reg]:08x}")
        elif capture_state:
            init_code.append(f"    xor {reg}, {reg}")

    if scratch_reg_l:
        init_code.append(f"    lea {scratch_reg_l}, [__oracle_scratch + 2048]")

    body: List[str] = []
    if hex_bytes is not None:
        byte_list = ", ".join(f"0x{b:02x}" for b in hex_bytes)
        body.append(f"    .byte {byte_list}")
    else:
        assert asm is not None
        if syntax == "att":
            body.append(".att_syntax prefix")
        for line in _normalize_asm_lines(asm):
            body.append(f"    {line}")
        if syntax == "att":
            body.append(".intel_syntax noprefix")

    bss_lines: List[str] = [
        ".bss",
        ".align 64",
        "__oracle_scratch:",
        "    .skip 4096",
    ]
    if capture_state:
        bss_lines.extend([
            ".align 32",
            "__oracle_state:",
            "    .skip 736",
            ".align 4",
            "__oracle_saved_esp:",
            "    .skip 4",
        ])

    out: List[str] = [
        ".code32",
        ".intel_syntax noprefix",
        *rodata,
        *bss_lines,
        ".text",
        ".globl _start",
        ".globl __oracle_test_start",
        ".globl __oracle_snippet_end",
        ".globl __oracle_test_end",
        "_start:",
        *init_code,
        "__oracle_test_start:",
        *body,
        "__oracle_snippet_end:",
    ]
    if check_flags:
        out.extend([
            ".globl __oracle_flags_push",
            ".globl __oracle_flags_pop",
            "__oracle_flags_push:",
            "    pushfd",
            "__oracle_flags_pop:",
            f"    pop {flags_reg_l}",
        ])
    out.extend([
        "    nop",
        "__oracle_test_end:",
    ])

    if capture_state:
        meta_flags = 2 if scratch_reg_l else 0
        # Save 32-bit GPRs into low 32-bit half of GPR_NAMES[0..6] slots (high 32 bits remain 0).
        for idx, reg in enumerate(GPR32_NAMES):
            out.append(f"    mov DWORD PTR [__oracle_state + {idx * 8}], {reg}")
        out.extend([
            "    pushfd",
            "    pop eax",
            "    mov DWORD PTR [__oracle_state + 120], eax",
            "    stmxcsr DWORD PTR [__oracle_state + 128]",
            f"    mov DWORD PTR [__oracle_state + 132], {meta_flags}",
        ])
        for i in range(8):
            off = 160 + i * 32
            out.append(f"    movdqu XMMWORD PTR [__oracle_state + {off}], xmm{i}")
        for d in range(16):
            out.append(f"    mov eax, DWORD PTR [__oracle_scratch + {2048 + d * 4}]")
            out.append(f"    mov DWORD PTR [__oracle_state + {672 + d * 4}], eax")
        # Write 736-byte snapshot via i386 int 0x80 (open=5, write=4, close=6) when argv[1] is passed.
        out.extend([
            "    mov esp, DWORD PTR [__oracle_saved_esp]",
            "    cmp DWORD PTR [esp], 2",
            "    jl __oracle_exit",
            "    mov eax, 5",
            "    mov ebx, DWORD PTR [esp + 8]",
            "    mov ecx, 0x241",
            "    mov edx, 0x1a4",
            "    int 0x80",
            "    test eax, eax",
            "    js __oracle_exit",
            "    mov esi, eax",
            "    mov eax, 4",
            "    mov ebx, esi",
            "    lea ecx, [__oracle_state]",
            "    mov edx, 736",
            "    int 0x80",
            "    mov eax, 6",
            "    mov ebx, esi",
            "    int 0x80",
            "__oracle_exit:",
        ])

    out.extend([
        "    mov eax, 252",
        "    xor ebx, ebx",
        "    int 0x80",
        "",
    ])

    initial_state: Dict[str, object] = {
        "m32": True,
        "gprs": {k: f"0x{v:08x}" for k, v in sorted(norm_gprs.items()) if k != scratch_reg_l},
        "xmms": {
            k: f"0x{hi:016x}_{lo:016x}"
            for k, (lo, hi) in sorted(xmms.items())
            if int(k[3:]) < 8
        },
        "ymms": {},
        "mxcsr": f"0x{effective_mxcsr & 0xFFFFFFFF:08x}" if effective_mxcsr is not None else None,
        "scratch_reg": scratch_reg_l,
        "check_flags": check_flags,
        "flags_reg": flags_reg_l if check_flags else None,
        "capture_state": capture_state,
        "capture_avx": False,
    }
    return "\n".join(out), initial_state


def generate_assembly_source(
    *,
    asm: Optional[str] = None,
    hex_bytes: Optional[bytes] = None,
    syntax: str = "intel",
    gprs: Optional[Dict[str, int]] = None,
    xmms: Optional[Dict[str, Tuple[int, int]]] = None,
    ymms: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    mxcsr: Optional[int] = None,
    scratch_reg: Optional[str] = None,
    check_flags: bool = True,
    flags_reg: str = "r15",
    capture_state: bool = False,
    capture_avx: bool = False,
    m32: bool = False,
) -> Tuple[str, Dict[str, object]]:
    """Generate GNU assembler (.s) source wrapping the snippet in a minimal static ELF."""
    if (asm is None) == (hex_bytes is None):
        raise ValueError("Provide exactly one of 'asm' or 'hex_bytes'")
    if syntax not in ("intel", "att"):
        raise ValueError(f"Unsupported syntax: {syntax!r}")

    if m32:
        return _generate_assembly_source_32(
            asm=asm,
            hex_bytes=hex_bytes,
            syntax=syntax,
            gprs=gprs or {},
            xmms={k.lower(): v for k, v in (xmms or {}).items()},
            mxcsr=mxcsr,
            scratch_reg=scratch_reg,
            check_flags=check_flags,
            flags_reg=flags_reg,
            capture_state=capture_state,
        )

    gprs = {k.lower(): v for k, v in (gprs or {}).items()}
    xmms = {k.lower(): v for k, v in (xmms or {}).items()}
    ymms = {k.lower(): v for k, v in (ymms or {}).items()}

    for reg in gprs:
        if reg not in GPR_NAMES:
            raise ValueError(f"Unsupported GPR: {reg!r}")
    for reg in xmms:
        if reg not in XMM_NAMES:
            raise ValueError(f"Unsupported XMM register: {reg!r}")
    for reg in ymms:
        if reg not in YMM_NAMES:
            raise ValueError(f"Unsupported YMM register: {reg!r}")

    flags_reg_l = flags_reg.lower()
    if check_flags and flags_reg_l not in GPR_NAMES:
        raise ValueError(f"Unsupported flags capture register: {flags_reg!r}")

    scratch_reg_l = scratch_reg.lower() if scratch_reg else None
    if scratch_reg_l and scratch_reg_l not in GPR_NAMES:
        raise ValueError(f"Unsupported scratch register: {scratch_reg!r}")

    effective_mxcsr = mxcsr if mxcsr is not None else (0x1F80 if capture_state else None)

    rodata: List[str] = [".section .rodata", ".align 32"]
    init_code: List[str] = []

    if capture_state:
        # Save entry rsp (pointing to argc/argv) before touching stack or registers.
        init_code.append("    mov qword ptr [rip + __oracle_saved_rsp], rsp")

    if effective_mxcsr is not None:
        rodata.append("__oracle_mxcsr:")
        rodata.append(f"    .long 0x{effective_mxcsr & 0xFFFFFFFF:08x}")
        init_code.append("    ldmxcsr DWORD PTR [rip + __oracle_mxcsr]")

    # When capturing final state for native comparison, zero unseeded vector regs
    # so native x86_64 and Box64 start from identical architectural state.
    if capture_state:
        for i in range(16):
            xname = f"xmm{i}"
            yname = f"ymm{i}"
            if xname not in xmms and yname not in ymms:
                if capture_avx:
                    init_code.append(f"    vpxor {yname}, {yname}, {yname}")
                else:
                    init_code.append(f"    pxor {xname}, {xname}")

    for reg, (lo, hi) in sorted(xmms.items()):
        # Skip XMM if the matching YMM register is also explicitly seeded.
        if f"y{reg[1:]}" in ymms:
            continue
        lbl = f"__oracle_{reg}"
        rodata.append(".align 16")
        rodata.append(f"{lbl}:")
        rodata.append(f"    .quad 0x{lo:016x}, 0x{hi:016x}")
        init_code.append(f"    movdqa {reg}, XMMWORD PTR [rip + {lbl}]")

    for reg, (q0, q1, q2, q3) in sorted(ymms.items()):
        lbl = f"__oracle_{reg}"
        rodata.append(".align 32")
        rodata.append(f"{lbl}:")
        rodata.append(f"    .quad 0x{q0:016x}, 0x{q1:016x}, 0x{q2:016x}, 0x{q3:016x}")
        init_code.append(f"    vmovdqa {reg}, YMMWORD PTR [rip + {lbl}]")

    # Deterministic initial RFLAGS (IF=1, reserved bit 1=1 -> 0x202)
    init_code.append("    push 0x202")
    init_code.append("    popfq")

    for reg in GPR_NAMES:
        if scratch_reg_l and reg == scratch_reg_l:
            continue
        if reg in gprs:
            init_code.append(f"    movabs {reg}, 0x{gprs[reg]:016x}")
        elif capture_state:
            init_code.append(f"    movabs {reg}, 0x0000000000000000")

    if scratch_reg_l:
        # Point scratch_reg to the middle of the 4KB scratch buffer so both + and - offsets are safe.
        init_code.append(f"    lea {scratch_reg_l}, [rip + __oracle_scratch + 2048]")

    body: List[str] = []
    if hex_bytes is not None:
        byte_list = ", ".join(f"0x{b:02x}" for b in hex_bytes)
        body.append(f"    .byte {byte_list}")
    else:
        assert asm is not None
        if syntax == "att":
            body.append(".att_syntax prefix")
        for line in _normalize_asm_lines(asm):
            body.append(f"    {line}")
        if syntax == "att":
            body.append(".intel_syntax noprefix")

    bss: List[str] = [
        ".bss",
        ".align 64",
        "__oracle_scratch:",
        "    .skip 4096",
    ]
    if capture_state:
        bss.extend([
            ".align 8",
            "__oracle_saved_rsp:",
            "    .skip 8",
            ".align 64",
            "__oracle_state:",
            "    .skip 736",
        ])

    out: List[str] = [
        ".intel_syntax noprefix",
        *bss,
        "",
    ]
    if len(rodata) > 2:
        out.extend(rodata)
        out.append("")

    out.extend([
        ".text",
        ".global _start",
        ".global __oracle_test_start",
        ".global __oracle_snippet_end",
        ".global __oracle_test_end",
    ])
    if check_flags:
        out.extend([
            ".global __oracle_flags_push",
            ".global __oracle_flags_pop",
        ])

    out.extend([
        "_start:",
        *init_code,
        "__oracle_test_start:",
        *body,
        "__oracle_snippet_end:",
    ])

    if check_flags:
        out.extend([
            "__oracle_flags_push:",
            "    pushfq",
            "__oracle_flags_pop:",
            f"    pop {flags_reg_l}",
        ])

    # Trailing NOP inside the BOX64_DYNAREC_TEST range ensures x64test_step()
    # runs x64test_check() on the last instruction under test before exiting.
    out.extend([
        "    nop",
        "__oracle_test_end:",
    ])

    if capture_state:
        meta_flags = (1 if capture_avx else 0) | (2 if scratch_reg_l else 0)
        # Save all 15 GPRs before clobbering any register (RIP-relative mov preserves flags).
        for idx, reg in enumerate(GPR_NAMES):
            out.append(f"    mov qword ptr [rip + __oracle_state + {idx * 8}], {reg}")
        out.extend([
            "    pushfq",
            "    pop rax",
            "    mov qword ptr [rip + __oracle_state + 120], rax",
            "    stmxcsr dword ptr [rip + __oracle_state + 128]",
            f"    mov dword ptr [rip + __oracle_state + 132], {meta_flags}",
        ])
        for i in range(16):
            off = 160 + i * 32
            if capture_avx:
                out.append(f"    vmovdqu YMMWORD PTR [rip + __oracle_state + {off}], ymm{i}")
            else:
                out.append(f"    movdqu XMMWORD PTR [rip + __oracle_state + {off}], xmm{i}")
        # Copy 64-byte center window of __oracle_scratch into offset 672..735.
        for q in range(8):
            out.append(f"    mov rax, qword ptr [rip + __oracle_scratch + {2048 + q * 8}]")
            out.append(f"    mov qword ptr [rip + __oracle_state + {672 + q * 8}], rax")
        # If argv[1] is provided, write the 736-byte snapshot to that path.
        out.extend([
            "    mov rsp, qword ptr [rip + __oracle_saved_rsp]",
            "    cmp qword ptr [rsp], 2",
            "    jl __oracle_exit",
            "    mov eax, 257",
            "    mov edi, -100",
            "    mov rsi, qword ptr [rsp + 16]",
            "    mov edx, 0x241",
            "    mov r10d, 0x1a4",
            "    syscall",
            "    test rax, rax",
            "    js __oracle_exit",
            "    mov r12, rax",
            "    mov eax, 1",
            "    mov rdi, r12",
            "    lea rsi, [rip + __oracle_state]",
            "    mov edx, 736",
            "    syscall",
            "    mov eax, 3",
            "    mov rdi, r12",
            "    syscall",
            "__oracle_exit:",
        ])

    out.extend([
        "    mov eax, 231",
        "    xor edi, edi",
        "    syscall",
        "",
    ])

    initial_state: Dict[str, object] = {
        "gprs": {k: f"0x{v:016x}" for k, v in sorted(gprs.items()) if k != scratch_reg_l},
        "xmms": {
            k: f"0x{hi:016x}_{lo:016x}"
            for k, (lo, hi) in sorted(xmms.items())
            if f"y{k[1:]}" not in ymms
        },
        "ymms": {
            k: f"0x{q3:016x}_{q2:016x}_{q1:016x}_{q0:016x}"
            for k, (q0, q1, q2, q3) in sorted(ymms.items())
        },
        "mxcsr": f"0x{effective_mxcsr & 0xFFFFFFFF:08x}" if effective_mxcsr is not None else None,
        "scratch_reg": scratch_reg_l,
        "check_flags": check_flags,
        "flags_reg": flags_reg_l if check_flags else None,
        "capture_state": capture_state,
        "capture_avx": capture_avx,
    }
    return "\n".join(out), initial_state


def _read_symbols(elf_path: Path) -> Dict[str, int]:
    proc = subprocess.run(
        ["nm", "-n", str(elf_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    syms: Dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            addr_s, _kind, name = parts
            syms[name] = int(addr_s, 16)
    return syms


def _disassemble_range(elf_path: Path, start: int, end: int) -> List[str]:
    proc = subprocess.run(
        [
            "objdump",
            "-d",
            "-M",
            "intel",
            f"--start-address=0x{start:x}",
            f"--stop-address=0x{end:x}",
            str(elf_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    insns: List[str] = []
    for line in proc.stdout.splitlines():
        if re.match(r"^\s*[0-9a-fA-F]+:\s", line):
            insns.append(line.strip())
    return insns


def build_test_elf(
    work_dir: Path,
    *,
    asm: Optional[str] = None,
    hex_bytes: Optional[bytes] = None,
    syntax: str = "intel",
    gprs: Optional[Dict[str, int]] = None,
    xmms: Optional[Dict[str, Tuple[int, int]]] = None,
    ymms: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    mxcsr: Optional[int] = None,
    scratch_reg: Optional[str] = None,
    check_flags: bool = True,
    flags_reg: str = "r15",
    capture_state: bool = False,
    capture_avx: bool = False,
    m32: bool = False,
    assembler_bin: str = "as",
    linker_bin: str = "ld",
) -> BuiltElf:
    """Assemble and link a minimal static x86_64 (or i386 with m32=True) ELF in work_dir."""
    eff_capture_state = bool(capture_state)
    eff_capture_avx = capture_avx and not m32
    asm_source, initial_state = generate_assembly_source(
        asm=asm,
        hex_bytes=hex_bytes,
        syntax=syntax,
        gprs=gprs,
        xmms=xmms,
        ymms=ymms,
        mxcsr=mxcsr,
        scratch_reg=scratch_reg,
        check_flags=check_flags,
        flags_reg=flags_reg,
        capture_state=eff_capture_state,
        capture_avx=eff_capture_avx,
        m32=m32,
    )
    src_path = work_dir / "oracle_test.s"
    obj_path = work_dir / "oracle_test.o"
    elf_path = work_dir / "oracle_test"
    src_path.write_text(asm_source, encoding="utf-8")

    as_flag = "--32" if m32 else "-64"
    as_proc = subprocess.run(
        [assembler_bin, as_flag, str(src_path), "-o", str(obj_path)],
        capture_output=True,
        text=True,
    )
    if as_proc.returncode != 0:
        raise AssemblyError(
            f"Assembler ({assembler_bin}) failed:\n{as_proc.stderr.strip() or as_proc.stdout.strip()}"
        )

    ld_cmd = [linker_bin]
    if m32:
        ld_cmd.extend(["-m", "elf_i386"])
    ld_cmd.extend(["-static", "-nostdlib", str(obj_path), "-o", str(elf_path)])
    ld_proc = subprocess.run(
        ld_cmd,
        capture_output=True,
        text=True,
    )
    if ld_proc.returncode != 0:
        raise AssemblyError(
            f"Linker ({linker_bin}) failed:\n{ld_proc.stderr.strip() or ld_proc.stdout.strip()}"
        )

    syms = _read_symbols(elf_path)
    test_start = syms["__oracle_test_start"]
    snippet_end = syms["__oracle_snippet_end"]
    test_end = syms["__oracle_test_end"]
    flags_push_addr = syms.get("__oracle_flags_push")
    flags_pop_addr = syms.get("__oracle_flags_pop")
    disasm = _disassemble_range(elf_path, test_start, snippet_end)

    eff_flags_reg = initial_state.get("flags_reg")
    eff_scratch_reg = initial_state.get("scratch_reg")
    return BuiltElf(
        elf_path=elf_path,
        asm_source=asm_source,
        test_start=test_start,
        test_end=test_end,
        snippet_end=snippet_end,
        flags_push_addr=flags_push_addr,
        flags_pop_addr=flags_pop_addr,
        flags_reg=str(eff_flags_reg) if isinstance(eff_flags_reg, str) else None,
        disassembly=disasm,
        initial_state=initial_state,
        capture_state=eff_capture_state,
        capture_avx=eff_capture_avx,
        scratch_reg=str(eff_scratch_reg) if isinstance(eff_scratch_reg, str) else None,
        m32=m32,
    )
