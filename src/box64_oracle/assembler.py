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
) -> Tuple[str, Dict[str, object]]:
    """Generate GNU assembler (.s) source wrapping the snippet in a minimal static ELF."""
    if (asm is None) == (hex_bytes is None):
        raise ValueError("Provide exactly one of 'asm' or 'hex_bytes'")
    if syntax not in ("intel", "att"):
        raise ValueError(f"Unsupported syntax: {syntax!r}")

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

    rodata: List[str] = [".section .rodata", ".align 32"]
    init_code: List[str] = []

    if mxcsr is not None:
        rodata.append("__oracle_mxcsr:")
        rodata.append(f"    .long 0x{mxcsr & 0xFFFFFFFF:08x}")
        init_code.append("    ldmxcsr DWORD PTR [rip + __oracle_mxcsr]")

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

    for reg, val in sorted(gprs.items()):
        if scratch_reg_l and reg == scratch_reg_l:
            continue
        init_code.append(f"    movabs {reg}, 0x{val:016x}")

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

    out: List[str] = [
        ".intel_syntax noprefix",
        ".bss",
        ".align 64",
        "__oracle_scratch:",
        "    .skip 4096",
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
        "mxcsr": f"0x{mxcsr & 0xFFFFFFFF:08x}" if mxcsr is not None else None,
        "scratch_reg": scratch_reg_l,
        "check_flags": check_flags,
        "flags_reg": flags_reg_l if check_flags else None,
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
    assembler_bin: str = "as",
    linker_bin: str = "ld",
) -> BuiltElf:
    """Assemble and link a minimal static x86_64 ELF in work_dir."""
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
    )
    src_path = work_dir / "oracle_test.s"
    obj_path = work_dir / "oracle_test.o"
    elf_path = work_dir / "oracle_test"
    src_path.write_text(asm_source, encoding="utf-8")

    as_proc = subprocess.run(
        [assembler_bin, "-64", str(src_path), "-o", str(obj_path)],
        capture_output=True,
        text=True,
    )
    if as_proc.returncode != 0:
        raise AssemblyError(
            f"Assembler ({assembler_bin}) failed:\n{as_proc.stderr.strip() or as_proc.stdout.strip()}"
        )

    ld_proc = subprocess.run(
        [linker_bin, "-static", "-nostdlib", str(obj_path), "-o", str(elf_path)],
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

    return BuiltElf(
        elf_path=elf_path,
        asm_source=asm_source,
        test_start=test_start,
        test_end=test_end,
        snippet_end=snippet_end,
        flags_push_addr=flags_push_addr,
        flags_pop_addr=flags_pop_addr,
        flags_reg=flags_reg.lower() if check_flags else None,
        disassembly=disasm,
        initial_state=initial_state,
    )
