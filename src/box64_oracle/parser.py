# SPDX-License-Identifier: MIT
"""Parse Box64 BOX64_DYNAREC_DUMP and BOX64_DYNAREC_TEST output into structured JSON."""

from __future__ import annotations

import dataclasses
import re
from typing import Dict, List, Optional, Sequence, Tuple

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PREFIX_RE = re.compile(r"^\[BOX(?:64|32)\]\s*")

NEW_INST_RE = re.compile(
    r"^New Instruction x(?:64|86):0x([0-9a-fA-F]+),\s*native:0x([0-9a-fA-F]+)"
)
X64_DECODE_RE = re.compile(
    r"^0x([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$"
)
EMITTED_META_RE = re.compile(
    r"^0x([0-9a-fA-F]+):\s+(\d+)\s+emitted opcodes,\s+inst=(\d+)(.*)$"
)
EMITTING_BLOCK_RE = re.compile(
    r"^(?:\d+\|)?Emitting\s+(\d+)\s+bytes\s+for\s+(\d+)\s+(x64|x86)\s+bytes\s*"
    r"\(native=(\d+),\s*table64=(\d+),\s*instsize=(\d+),\s*arch=(\d+),\s*callrets=(\d+),\s*entry=(0x[0-9a-fA-F]+|\(nil\))\)"
)
HOST_INST_RE = re.compile(r"^\t([0-9a-fA-F]{4,8})\t(.+)$")
CACHE_TRANSFORM_START_RE = re.compile(r"^\s*Cache Transform\s*-+")
CACHE_TRANSFORM_END_RE = re.compile(r"^\s*-+\s*Cache Transform\s*$")
TEST_STEP_RE = re.compile(r"^\s*TEST STEP\s*-+")
EMU_ZERO_STORE_RE = re.compile(r"^(?:SD|SW)\s+(?:zero|x0)\s*,\s*emu_", re.IGNORECASE)

BANNER_RE = re.compile(
    r"^Warning,\s+difference between (x64|x86) Interpreter and Dynarec in 0x([0-9a-fA-F]+)\s*\((.*)\)\s*$"
)
DIFF_SEPARATOR_RE = re.compile(r"^-{10,}$")
DIFF_HEADER_RE = re.compile(r"^DIFF:\s*Dynarec\s*\|\s*Interpreter\s*$")
MEM_HEADER_RE = re.compile(r"^MEM:\s*@0x([0-9a-fA-F]+)\s*:\s*$")
REG_DIFF_RE = re.compile(r"^\s*([A-Z0-9 \[\]]+?):\s*(.+?)\s*\|\s*(.+?)\s*$")
HEX_BYTES_LINE_RE = re.compile(r"^(?:\s*[0-9a-fA-F]{2})+\s*$")

EFLAGS_BITS: Tuple[Tuple[int, str], ...] = (
    (0, "CF"),
    (2, "PF"),
    (4, "AF"),
    (6, "ZF"),
    (7, "SF"),
    (8, "TF"),
    (9, "IF"),
    (10, "DF"),
    (11, "OF"),
)


@dataclasses.dataclass
class HostInstruction:
    encoding: str
    disasm: str

    def to_dict(self) -> Dict[str, str]:
        return {"encoding": self.encoding, "disasm": self.disasm}


@dataclasses.dataclass
class DumpedInstruction:
    x64_addr: int
    native_addr: int
    x64_bytes: str = ""
    x64_decode: str = ""
    emitted_count: Optional[int] = None
    inst_index: Optional[int] = None
    metadata: str = ""
    host_instructions: List[HostInstruction] = dataclasses.field(default_factory=list)
    cache_transform_count: int = 0
    cache_transform_inst_count: int = 0

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "x64_addr": f"0x{self.x64_addr:x}",
            "native_addr": f"0x{self.native_addr:x}",
            "x64_bytes": self.x64_bytes,
            "x64_decode": self.x64_decode,
            "emitted_count": self.emitted_count,
            "inst_index": self.inst_index,
            "host_instructions": [h.to_dict() for h in self.host_instructions],
        }
        if self.cache_transform_count:
            out["cache_transform_count"] = self.cache_transform_count
            out["cache_transform_inst_count"] = self.cache_transform_inst_count
        return out


@dataclasses.dataclass
class EmittedBlockMetrics:
    total_bytes: int
    x86_bytes: int
    mode: str
    native_bytes: int
    table64_bytes: int
    instsize_bytes: int
    arch_bytes: int
    callrets_bytes: int
    entry: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_bytes": self.total_bytes,
            "x86_bytes": self.x86_bytes,
            "mode": self.mode,
            "native_bytes": self.native_bytes,
            "table64_bytes": self.table64_bytes,
            "instsize_bytes": self.instsize_bytes,
            "arch_bytes": self.arch_bytes,
            "callrets_bytes": self.callrets_bytes,
            "entry": self.entry,
        }


@dataclasses.dataclass
class RegisterDiff:
    register: str
    expected: str  # Interpreter (reference)
    actual: str    # Dynarec (under test)
    eflags_diff: Optional[Dict[str, Dict[str, int]]] = None

    def to_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "register": self.register,
            "expected": self.expected,
            "actual": self.actual,
        }
        if self.eflags_diff is not None:
            d["eflags_diff"] = self.eflags_diff
        return d


@dataclasses.dataclass
class MemoryDiff:
    address: str
    expected_bytes: str  # Interpreter
    actual_bytes: str    # Dynarec

    def to_dict(self) -> Dict[str, str]:
        return {
            "address": self.address,
            "expected_bytes": self.expected_bytes,
            "actual_bytes": self.actual_bytes,
        }


@dataclasses.dataclass
class MismatchEvent:
    mode: str
    x64_addr: int
    x64_context: str
    register_diffs: List[RegisterDiff] = dataclasses.field(default_factory=list)
    memory_diffs: List[MemoryDiff] = dataclasses.field(default_factory=list)
    is_eflags_capture: bool = False
    dumped_instruction: Optional[DumpedInstruction] = None
    related_test_instructions: List[DumpedInstruction] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "mode": self.mode,
            "x64_addr": f"0x{self.x64_addr:x}",
            "x64_context": self.x64_context,
            "is_eflags_capture": self.is_eflags_capture,
            "register_diffs": [r.to_dict() for r in self.register_diffs],
            "memory_diffs": [m.to_dict() for m in self.memory_diffs],
        }
        if self.dumped_instruction is not None:
            out["host_disassembly"] = self.dumped_instruction.to_dict()
        if self.related_test_instructions:
            out["snippet_host_disassembly"] = [
                inst.to_dict() for inst in self.related_test_instructions
            ]
        return out


def decode_eflags_diff(expected_val: int, actual_val: int) -> Dict[str, Dict[str, int]]:
    """Return a mapping of differing x86_64 RFLAGS bits: flag -> {expected, actual}."""
    diffs: Dict[str, Dict[str, int]] = {}
    for bit, name in EFLAGS_BITS:
        exp_b = (expected_val >> bit) & 1
        act_b = (actual_val >> bit) & 1
        if exp_b != act_b:
            diffs[name] = {"expected": exp_b, "actual": act_b}
    return diffs


def _strip_prefix(line: str) -> str:
    return PREFIX_RE.sub("", ANSI_RE.sub("", line))


def parse_dynarec_dump(output: str) -> Dict[int, DumpedInstruction]:
    """Parse BOX64_DYNAREC_DUMP=1 blocks keyed by x64 instruction address."""
    dumped: Dict[int, DumpedInstruction] = {}
    current: Optional[DumpedInstruction] = None
    seen_meta = False
    in_cache_transform = False
    in_test_step = False

    for raw_line in output.splitlines():
        stripped = _strip_prefix(raw_line)

        m_new = NEW_INST_RE.match(stripped)
        if m_new:
            x64_addr = int(m_new.group(1), 16)
            native_addr = int(m_new.group(2), 16)
            current = DumpedInstruction(x64_addr=x64_addr, native_addr=native_addr)
            dumped[x64_addr] = current
            seen_meta = False
            in_cache_transform = False
            in_test_step = False
            continue

        if current is None:
            continue

        m_dec = X64_DECODE_RE.match(stripped)
        if m_dec and int(m_dec.group(1), 16) == current.x64_addr:
            current.x64_bytes = " ".join(m_dec.group(2).split())
            current.x64_decode = m_dec.group(3).strip()
            continue

        m_meta = EMITTED_META_RE.match(stripped)
        if m_meta:
            current.emitted_count = int(m_meta.group(2))
            current.inst_index = int(m_meta.group(3))
            current.metadata = m_meta.group(4).strip()
            seen_meta = True
            in_cache_transform = False
            in_test_step = False
            continue

        if not seen_meta:
            if TEST_STEP_RE.match(stripped):
                in_test_step = True
                continue
            if stripped.startswith("Stopping block") or "Emitting " in stripped:
                current = None
                seen_meta = False
                in_cache_transform = False
                in_test_step = False
                continue
            # Box64 emits pred_sz>1 SMEND(), WILLWRITE(), and volatile fences in
            # dynarec_native_pass.c before INST_NAME prints the decode/meta lines.
            # Keep those real barriers while still skipping GOTEST and TEST STEP hooks.
            if not in_test_step:
                m_host = HOST_INST_RE.match(raw_line)
                if m_host:
                    disasm_norm = " ".join(m_host.group(2).split())
                    parts = disasm_norm.split()
                    if parts and parts[0].upper().rstrip(",") in _FENCE_EXACT:
                        current.host_instructions.append(
                            HostInstruction(
                                encoding=m_host.group(1).strip(),
                                disasm=disasm_norm,
                            )
                        )
            continue

        # Record host instructions emitted for this x64 opcode after the metadata line.
        if CACHE_TRANSFORM_START_RE.match(stripped):
            current.cache_transform_count += 1
            in_cache_transform = True
            continue
        if CACHE_TRANSFORM_END_RE.match(stripped):
            in_cache_transform = False
            continue
        m_host = HOST_INST_RE.match(raw_line)
        if m_host:
            current.host_instructions.append(
                HostInstruction(
                    encoding=m_host.group(1).strip(),
                    disasm=" ".join(m_host.group(2).split()),
                )
            )
            if in_cache_transform:
                current.cache_transform_inst_count += 1
        elif stripped.startswith("Stopping block") or "Emitting " in stripped:
            current = None
            seen_meta = False
            in_cache_transform = False
            in_test_step = False

    return dumped


def _parse_hex_or_none(s: str) -> Optional[int]:
    try:
        return int(s.strip(), 16)
    except ValueError:
        return None


def _parse_le_bytes_to_int(hex_bytes_line: str) -> Optional[int]:
    parts = hex_bytes_line.strip().split()
    if not parts:
        return None
    try:
        raw = bytes(int(p, 16) for p in parts)
    except ValueError:
        return None
    return int.from_bytes(raw, byteorder="little", signed=False)


def parse_test_mismatches(
    output: str,
    dumped: Optional[Dict[int, DumpedInstruction]] = None,
    *,
    test_start: Optional[int] = None,
    snippet_end: Optional[int] = None,
    flags_push_addr: Optional[int] = None,
    flags_pop_addr: Optional[int] = None,
    flags_reg: Optional[str] = None,
) -> List[MismatchEvent]:
    """Parse BOX64_DYNAREC_TEST=1 mismatch blocks and attach host disassembly."""
    dumped = dumped or {}
    lines = output.splitlines()
    mismatches: List[MismatchEvent] = []
    i = 0
    n = len(lines)
    flags_reg_upper = flags_reg.upper() if flags_reg else None

    snippet_insts: List[DumpedInstruction] = []
    if test_start is not None and snippet_end is not None:
        snippet_insts = [
            inst
            for addr, inst in sorted(dumped.items())
            if test_start <= addr < snippet_end
        ]

    while i < n:
        stripped = _strip_prefix(lines[i])
        m_ban = BANNER_RE.match(stripped)
        if not m_ban:
            i += 1
            continue

        mode = m_ban.group(1)
        x64_addr = int(m_ban.group(2), 16)
        x64_ctx = m_ban.group(3).strip()
        event = MismatchEvent(
            mode=mode,
            x64_addr=x64_addr,
            x64_context=x64_ctx,
            dumped_instruction=dumped.get(x64_addr),
        )
        i += 1

        # Skip banner separator / DIFF header lines.
        while i < n:
            s = _strip_prefix(lines[i])
            if DIFF_SEPARATOR_RE.match(s) or DIFF_HEADER_RE.match(s):
                i += 1
            else:
                break

        # Consume register and memory diffs belonging to this mismatch block.
        while i < n:
            raw = lines[i]
            s = _strip_prefix(raw)
            if not s.strip():
                break
            if BANNER_RE.match(s) or NEW_INST_RE.match(s):
                break

            m_mem = MEM_HEADER_RE.match(s)
            if m_mem:
                mem_addr = f"0x{m_mem.group(1)}"
                actual_line = lines[i + 1].strip() if i + 1 < n else ""
                expected_line = lines[i + 2].strip() if i + 2 < n else ""
                if HEX_BYTES_LINE_RE.match(actual_line) and HEX_BYTES_LINE_RE.match(expected_line):
                    event.memory_diffs.append(
                        MemoryDiff(
                            address=mem_addr,
                            expected_bytes=" ".join(expected_line.split()),
                            actual_bytes=" ".join(actual_line.split()),
                        )
                    )
                    if flags_push_addr is not None and x64_addr == flags_push_addr:
                        act_v = _parse_le_bytes_to_int(actual_line)
                        exp_v = _parse_le_bytes_to_int(expected_line)
                        if act_v is not None and exp_v is not None:
                            ef_diff = decode_eflags_diff(exp_v, act_v)
                            if ef_diff:
                                event.is_eflags_capture = True
                                event.register_diffs.append(
                                    RegisterDiff(
                                        register="RFLAGS",
                                        expected=f"0x{exp_v:016x}",
                                        actual=f"0x{act_v:016x}",
                                        eflags_diff=ef_diff,
                                    )
                                )
                                event.related_test_instructions = snippet_insts
                    i += 3
                    continue
                i += 1
                continue

            m_reg = REG_DIFF_RE.match(s)
            if m_reg and not s.startswith("0x") and not s.startswith("Emitting"):
                reg_name = m_reg.group(1).strip()
                actual_val = m_reg.group(2).strip()
                expected_val = m_reg.group(3).strip()
                eflags_diff = None

                if (
                    flags_pop_addr is not None
                    and x64_addr == flags_pop_addr
                    and flags_reg_upper is not None
                    and reg_name == flags_reg_upper
                ):
                    act_int = _parse_hex_or_none(actual_val)
                    exp_int = _parse_hex_or_none(expected_val)
                    if act_int is not None and exp_int is not None:
                        eflags_diff = decode_eflags_diff(exp_int, act_int)
                        event.is_eflags_capture = True
                        event.related_test_instructions = snippet_insts

                event.register_diffs.append(
                    RegisterDiff(
                        register=reg_name,
                        expected=expected_val,
                        actual=actual_val,
                        eflags_diff=eflags_diff,
                    )
                )
                i += 1
                continue

            # Stop consuming if we hit non-diff Box64 logs.
            break

        mismatches.append(event)

    return mismatches


_BRANCH_EXACT = frozenset({
    # RV64 branches / jumps / calls / compressed
    "BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU",
    "BEQZ", "BNEZ", "BLEZ", "BGEZ", "BLTZ", "BGTZ",
    "BGT", "BLE", "BGTU", "BLEU",
    "J", "JR", "JAL", "JALR", "RET",
    "C.J", "C.JR", "C.JAL", "C.JALR", "C.BEQZ", "C.BNEZ",
    # ARM64 / LA64 branches / calls
    "B", "BL", "BR", "BLR", "CBZ", "CBNZ", "TBZ", "TBNZ",
    "BLT", "BGE", "JIRL",
})

_FENCE_EXACT = frozenset({
    "FENCE", "FENCE.I", "FENCE.TSO",
    "DMB", "DSB", "ISB",
    "DBAR", "IBAR",
})

_MEM_EXACT = frozenset({
    # RV64 scalar / FP / compressed loads & stores & LR/SC
    "LB", "LH", "LW", "LD", "LBU", "LHU", "LWU",
    "SB", "SH", "SW", "SD",
    "FLH", "FLW", "FLD", "FSH", "FSW", "FSD",
    "C.LW", "C.LD", "C.SW", "C.SD", "C.FLW", "C.FLD", "C.FSW", "C.FSD",
    "C.LWSP", "C.LDSP", "C.SWSP", "C.SDSP",
    "LR.W", "LR.D", "SC.W", "SC.D",
    # LA64 common loads & stores
    "LD.B", "LD.H", "LD.W", "LD.D", "LD.BU", "LD.HU", "LD.WU",
    "ST.B", "ST.H", "ST.W", "ST.D",
    "FLD.S", "FLD.D", "FST.S", "FST.D",
})

_MEM_PREFIXES = (
    # RV64 atomics & RVV vector loads/stores (avoid matching VSETVLI via 'VSE')
    "AMO", "AMOCAS",
    "VLE8", "VLE16", "VLE32", "VLE64",
    "VSE8", "VSE16", "VSE32", "VSE64",
    "VLSE", "VSSE", "VLUXEI", "VSUXEI",
    "VLOXEI", "VSOXEI", "VLM.", "VSM.", "VL1R", "VS1R", "VL2R", "VS2R",
    "VL4R", "VS4R", "VL8R", "VS8R",
    # ARM64 loads/stores/atomics
    "LDR", "STR", "LDP", "STP", "LDUR", "STUR",
    "LDXR", "STXR", "LDAXR", "STLXR", "LDAR", "STLR",
    "CAS", "LDADD", "SWP", "LD1", "ST1", "LD2", "ST2", "LD3", "ST3", "LD4", "ST4",
)


def parse_emitted_blocks(output: str) -> List[EmittedBlockMetrics]:
    """Parse Box64 BOX64_DYNAREC_DUMP / BOX64_DYNAREC_LOG 'Emitting ...' block headers."""
    blocks: List[EmittedBlockMetrics] = []
    for raw_line in output.splitlines():
        stripped = _strip_prefix(raw_line).strip()
        m = EMITTING_BLOCK_RE.match(stripped)
        if not m:
            continue
        blocks.append(
            EmittedBlockMetrics(
                total_bytes=int(m.group(1)),
                x86_bytes=int(m.group(2)),
                mode=m.group(3),
                native_bytes=int(m.group(4)),
                table64_bytes=int(m.group(5)),
                instsize_bytes=int(m.group(6)),
                arch_bytes=int(m.group(7)),
                callrets_bytes=int(m.group(8)),
                entry=m.group(9),
            )
        )
    return blocks


def summarize_host_disassembly(dumped_insts: Sequence[DumpedInstruction]) -> Dict[str, int]:
    """Classify host instructions emitted for a snippet into codegen optimization counters."""
    host_inst_count = 0
    vsetvli_count = 0
    rvv_inst_count = 0
    branch_count = 0
    fence_count = 0
    mem_op_count = 0
    cache_transform_count = 0
    cache_transform_inst_count = 0
    emu_zero_store_count = 0
    snippet_native_bytes = 0
    snippet_x86_bytes = 0

    for inst in dumped_insts:
        cache_transform_count += inst.cache_transform_count
        cache_transform_inst_count += inst.cache_transform_inst_count
        if inst.x64_bytes:
            snippet_x86_bytes += len(inst.x64_bytes.split())
        for h in inst.host_instructions:
            host_inst_count += 1
            enc = h.encoding.strip()
            if enc and len(enc) % 2 == 0:
                snippet_native_bytes += len(enc) // 2
            disasm_stripped = h.disasm.strip()
            if EMU_ZERO_STORE_RE.match(disasm_stripped):
                emu_zero_store_count += 1
            parts = disasm_stripped.split()
            if not parts:
                continue
            mnem = parts[0].upper().rstrip(",")
            if mnem in ("VSETVLI", "VSETIVLI", "VSETVL"):
                vsetvli_count += 1
            if mnem.startswith("V"):
                rvv_inst_count += 1
            if mnem in _BRANCH_EXACT or mnem.startswith("B."):
                branch_count += 1
            if mnem in _FENCE_EXACT:
                fence_count += 1
            if mnem in _MEM_EXACT or mnem.startswith(_MEM_PREFIXES):
                mem_op_count += 1

    return {
        "x64_inst_count": len(dumped_insts),
        "host_inst_count": host_inst_count,
        "vsetvli_count": vsetvli_count,
        "rvv_inst_count": rvv_inst_count,
        "branch_count": branch_count,
        "fence_count": fence_count,
        "mem_op_count": mem_op_count,
        "cache_transform_count": cache_transform_count,
        "cache_transform_inst_count": cache_transform_inst_count,
        "emu_zero_store_count": emu_zero_store_count,
        "snippet_native_bytes": snippet_native_bytes,
        "snippet_x86_bytes": snippet_x86_bytes,
    }


def compute_codegen_metrics(
    snippet_dumped: Sequence[DumpedInstruction],
    emitted_blocks: Optional[Sequence[EmittedBlockMetrics]] = None,
) -> Dict[str, object]:
    """Combine snippet host disassembly counters with Box64 block-emission byte metrics."""
    summary: Dict[str, object] = dict(summarize_host_disassembly(snippet_dumped))
    snip_x86 = int(summary["snippet_x86_bytes"])  # type: ignore[arg-type]
    snip_nat = int(summary["snippet_native_bytes"])  # type: ignore[arg-type]
    summary["snippet_expansion_ratio"] = (
        round(snip_nat / snip_x86, 3) if snip_x86 > 0 else None
    )

    blocks = list(emitted_blocks) if emitted_blocks else []
    block_native = sum(b.native_bytes for b in blocks)
    block_x86 = sum(b.x86_bytes for b in blocks)
    block_table64 = sum(b.table64_bytes for b in blocks)
    block_callrets = sum(b.callrets_bytes for b in blocks)
    block_total = sum(b.total_bytes for b in blocks)
    summary.update(
        {
            "block_count": len(blocks),
            "native_bytes": block_native,
            "x86_bytes": block_x86,
            "table64_bytes": block_table64,
            "callrets_bytes": block_callrets,
            "total_emitted_bytes": block_total,
            "expansion_ratio": (
                round(block_native / block_x86, 3) if block_x86 > 0 else None
            ),
        }
    )
    return summary

