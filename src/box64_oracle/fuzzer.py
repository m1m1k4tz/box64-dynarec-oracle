# SPDX-License-Identifier: MIT
"""Opcode-gap differential fuzzer integrating box64-opcode-matrix with box64-dynarec-oracle."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .assembler import AssemblyError, build_test_elf, generate_seeded_state, parse_hex_bytes
from .runner import OracleReport, RunConfig, run_native_snapshot, run_oracle
from .state import diff_states, get_host_cpu_flags


@dataclasses.dataclass(frozen=True)
class GapProbe:
    """Synthesizable user-mode x86_64 test probe (or explicit skip reason) for a matrix gap key."""

    key: str
    asm: Optional[str] = None
    hex_bytes: Optional[str] = None
    scratch_reg: Optional[str] = None
    seed_avx: bool = False
    check_flags: bool = True
    gprs: Dict[str, int] = dataclasses.field(default_factory=dict)
    xmms: Dict[str, Tuple[int, int]] = dataclasses.field(default_factory=dict)
    ymms: Dict[str, Tuple[int, int, int, int]] = dataclasses.field(default_factory=dict)
    required_host_flag: Optional[str] = None
    approx_native: bool = False
    skip_reason: Optional[str] = None


# Explicit non-user-mode, privileged, 32-bit-only, invalid, or non-deterministic opcodes.
NON_USERMODE_SKIPS: Dict[str, str] = {
    "0x00_0x27": "32-bit BCD opcode (DAA) invalid in 64-bit mode",
    "0x00_0x2F": "32-bit BCD opcode (DAS) invalid in 64-bit mode",
    "0x00_0x37": "32-bit BCD opcode (AAA) invalid in 64-bit mode",
    "0x00_0x3F": "32-bit BCD opcode (AAS) invalid in 64-bit mode",
    "0x00_0x60": "32-bit PUSHA invalid in 64-bit mode",
    "0x00_0x61": "32-bit POPA invalid in 64-bit mode",
    "0x00_0x62": "32-bit BOUND invalid in 64-bit mode",
    "0x00_0x6C": "Privileged port I/O (INSB)",
    "0x00_0x6D": "Privileged port I/O (INSD)",
    "0x00_0x6E": "Privileged port I/O (OUTSB)",
    "0x00_0x6F": "Privileged port I/O (OUTSD)",
    "0x00_0x82": "Invalid opcode 0x82 in 64-bit mode",
    "0x00_0x9A": "32-bit far CALL invalid in 64-bit mode",
    "0x00_0xC4": "32-bit LES / VEX prefix byte",
    "0x00_0xC5": "32-bit LDS / VEX prefix byte",
    "0x00_0xD4": "32-bit AAM invalid in 64-bit mode",
    "0x00_0xD5": "32-bit AAD invalid in 64-bit mode",
    "0x00_0xD6": "Undocumented 32-bit SALC invalid in 64-bit mode",
    "0x00_0xE4": "Privileged port I/O (IN AL, imm8)",
    "0x00_0xE5": "Privileged port I/O (IN EAX, imm8)",
    "0x00_0xE6": "Privileged port I/O (OUT imm8, AL)",
    "0x00_0xE7": "Privileged port I/O (OUT imm8, EAX)",
    "0x00_0xEC": "Privileged port I/O (IN AL, DX)",
    "0x00_0xED": "Privileged port I/O (IN EAX, DX)",
    "0x00_0xEE": "Privileged port I/O (OUT DX, AL)",
    "0x00_0xEF": "Privileged port I/O (OUT DX, EAX)",
    "0x00_0xF4": "Privileged HLT instruction",
    "0x00_0xFA": "Privileged CLI instruction",
    "0x00_0xFB": "Privileged STI instruction",
    "0x0F_0x00": "System descriptor instruction (SLDT/STR/LLDT/LTR)",
    "0x0F_0x02": "System segment instruction (LAR)",
    "0x0F_0x03": "System segment instruction (LSL)",
    "0x0F_0x06": "Privileged CLTS instruction",
    "0x0F_0x08": "Privileged INVD instruction",
    "0x0F_0x20": "Privileged MOV from CR0-CR15",
    "0x0F_0x21": "Privileged MOV from DR0-DR7",
    "0x0F_0x22": "Privileged MOV to CR0-CR15",
    "0x0F_0x23": "Privileged MOV to DR0-DR7",
    "0x0F_0x30": "Privileged WRMSR instruction",
    "0x0F_0x32": "Privileged RDMSR instruction",
    "0x0F_0x34": "Ring-transition SYSENTER instruction",
    "0x0F_0x35": "Privileged SYSEXIT instruction",
    "0x0F_0x3F": "Undefined / emulator-internal opcode 0F 3F",
    "0x0F_0xA0": "Segment register stack op (PUSH FS) alters segment/TLS assumptions",
    "0x0F_0xA1": "Segment register stack op (POP FS) alters segment/TLS assumptions",
    "0x0F_0xA8": "Segment register stack op (PUSH GS) alters segment/TLS assumptions",
    "0x0F_0xA9": "Segment register stack op (POP GS) alters segment/TLS assumptions",
    "0x66_0x0F_0x38_0x82": "Privileged INVPCID instruction",
    "0x66_0x0F_0xC7": "Non-deterministic hardware entropy instruction (RDSEED)",
    "0x66_0x6C": "Privileged port I/O (66 INSB)",
    "0x66_0x6D": "Privileged port I/O (66 INSW)",
    "0x66_0x6E": "Privileged port I/O (66 OUTSB)",
    "0x66_0x6F": "Privileged port I/O (66 OUTSW)",
    "0x66_0xE4": "Privileged port I/O (66 IN AL, imm8)",
    "0x66_0xE5": "Privileged port I/O (66 IN AX, imm8)",
    "0x66_0xE6": "Privileged port I/O (66 OUT imm8, AL)",
    "0x66_0xE7": "Privileged port I/O (66 OUT imm8, AX)",
    "0x66_0xE8": "16-bit operand-size CALL truncates RIP in 64-bit mode",
    "0x66_0xEC": "Privileged port I/O (66 IN AL, DX)",
    "0x66_0xED": "Privileged port I/O (66 IN AX, DX)",
    "0x66_0xEE": "Privileged port I/O (66 OUT DX, AL)",
    "0x66_0xEF": "Privileged port I/O (66 OUT DX, AX)",
    "0x66_0xF0": "Prefix dispatcher entry (66 F0 LOCK prefix itself, tested via 0x66_0xF0_0x87)",
    "0xF2_0x0F_0xCD": "Unassigned / invalid F2 0F CD entry",
    "0xF3_0x0F_0xC7": "Host-CPU-dependent processor ID instruction (RDPID)",
    "0xF3_0x0F_0xCD": "Unassigned / invalid F3 0F CD entry",
}


def _build_rv64_gap_probe_table() -> Dict[str, GapProbe]:
    """Build deterministic user-mode x86_64 test probes covering synthesizable RV64 opcode gaps."""
    table: Dict[str, GapProbe] = {}

    # AVX2 Gather instructions (VEX 66 0F 38 90 / 91 / 93) with safe in-bounds VSIB indices
    # xmm1/ymm1 indices = {0, 1, 2, 3} -> offsets {0, 4, 8, 12} bytes inside 4KB scratch at [rdi]
    # xmm2/ymm2 mask = all sign bits set (0x80000000 / 0x8000000000000000) so all lanes gather
    table["VEX_0x66_0x0F_0x38_0x90"] = GapProbe(
        key="VEX_0x66_0x0F_0x38_0x90",
        asm="vpgatherdd xmm0, dword ptr [rdi + xmm1*4], xmm2",
        scratch_reg="rdi",
        xmms={
            "xmm0": (0x1111111122222222, 0x3333333344444444),
            "xmm1": (0x0000000100000000, 0x0000000300000002),
            "xmm2": (0x8000000080000000, 0x8000000080000000),
        },
    )
    table["VEX_0x66_0x0F_0x38_0x91"] = GapProbe(
        key="VEX_0x66_0x0F_0x38_0x91",
        asm="vpgatherqd xmm0, dword ptr [rdi + xmm1*4], xmm2",
        scratch_reg="rdi",
        xmms={
            "xmm0": (0x1111111122222222, 0x3333333344444444),
            "xmm1": (0x0000000000000000, 0x0000000000000002),
            "xmm2": (0x8000000080000000, 0x0000000000000000),
        },
    )
    table["VEX_0x66_0x0F_0x38_0x93"] = GapProbe(
        key="VEX_0x66_0x0F_0x38_0x93",
        asm="vgatherqps xmm0, dword ptr [rdi + xmm1*4], xmm2",
        scratch_reg="rdi",
        xmms={
            "xmm0": (0x3F80000040000000, 0x4040000040800000),
            "xmm1": (0x0000000000000000, 0x0000000000000002),
            "xmm2": (0x8000000080000000, 0x0000000000000000),
        },
    )

    # AVX scalar reciprocal / reciprocal-sqrt (VEX F3 0F 52 / 53)
    # x86_64 hardware returns 12-bit approximate mantissa; Box64 interpreter computes exact float.
    table["VEX_0xF3_0x0F_0x52"] = GapProbe(
        key="VEX_0xF3_0x0F_0x52",
        asm="vrsqrtss xmm0, xmm1, xmm2",
        approx_native=True,
        xmms={
            "xmm1": (0x3F80000040000000, 0x4040000040800000),
            "xmm2": (0x3F80000040800000, 0x4100000041800000),
        },
    )
    table["VEX_0xF3_0x0F_0x53"] = GapProbe(
        key="VEX_0xF3_0x0F_0x53",
        asm="vrcpss xmm0, xmm1, xmm2",
        approx_native=True,
        xmms={
            "xmm1": (0x3F80000040000000, 0x4040000040800000),
            "xmm2": (0x3F80000040800000, 0x4100000041800000),
        },
    )

    # Atomic LOCK XCHG byte/word (F0 86, 66 F0 87 — directly relevant to RV64 Zacas / LR/SC atomics)
    table["0xF0_0x86"] = GapProbe(
        key="0xF0_0x86",
        asm="lock xchg byte ptr [rdi], al",
        scratch_reg="rdi",
    )
    table["0x66_0xF0_0x87"] = GapProbe(
        key="0x66_0xF0_0x87",
        asm="lock xchg word ptr [rdi], ax",
        scratch_reg="rdi",
    )

    # SSE4a EXTRQ / INSERTQ (AMD-specific) & 66 0F MOVZX/MOVSX
    table["0x66_0x0F_0x78"] = GapProbe(
        key="0x66_0x0F_0x78",
        hex_bytes="66 0f 78 c0 08 04",  # extrq xmm0, 8, 4
        required_host_flag="sse4a",
    )
    table["0x66_0x0F_0x79"] = GapProbe(
        key="0x66_0x0F_0x79",
        hex_bytes="66 0f 79 c1",  # extrq xmm0, xmm1
        xmms={"xmm1": (0x0000000000000408, 0)},
        required_host_flag="sse4a",
    )
    table["0xF2_0x0F_0x78"] = GapProbe(
        key="0xF2_0x0F_0x78",
        hex_bytes="f2 0f 78 c1 08 04",  # insertq xmm0, xmm1, 8, 4
        required_host_flag="sse4a",
    )
    table["0xF2_0x0F_0x79"] = GapProbe(
        key="0xF2_0x0F_0x79",
        hex_bytes="f2 0f 79 c1",  # insertq xmm0, xmm1
        xmms={"xmm1": (0x0123456789ABCDEF, 0x0000000000000408)},
        required_host_flag="sse4a",
    )
    table["0x66_0x0F_0xB7"] = GapProbe(
        key="0x66_0x0F_0xB7",
        hex_bytes="66 0f b7 c3",  # movzx ax, bx
    )
    table["0x66_0x0F_0xBF"] = GapProbe(
        key="0x66_0x0F_0xBF",
        hex_bytes="66 0f bf c3",  # movsx ax, bx
    )

    # Non-temporal scalar stores & NOP & FEMMS (3DNow)
    table["0xF2_0x0F_0x1E"] = GapProbe(key="0xF2_0x0F_0x1E", hex_bytes="f2 0f 1e c0")
    table["0xF2_0x0F_0x2B"] = GapProbe(
        key="0xF2_0x0F_0x2B",
        asm="movntsd qword ptr [rdi], xmm0",
        scratch_reg="rdi",
    )
    table["0xF3_0x0F_0x2B"] = GapProbe(
        key="0xF3_0x0F_0x2B",
        asm="movntss dword ptr [rdi], xmm0",
        scratch_reg="rdi",
    )
    table["0x0F_0x0E"] = GapProbe(
        key="0x0F_0x0E",
        hex_bytes="0f 0e",  # femms
        required_host_flag="3dnow",
    )

    # 66-prefixed scalar opcodes
    table["0x66_0x63"] = GapProbe(key="0x66_0x63", hex_bytes="66 63 c3")  # movsxd ax, bx
    table["0x66_0x8F"] = GapProbe(
        key="0x66_0x8F",
        asm="push ax; pop word ptr [rdi]",
        scratch_reg="rdi",
    )
    table["0x66_0xA4"] = GapProbe(
        key="0x66_0xA4",
        hex_bytes="66 a4",  # 66 movsb (copies [rsi] -> [rdi]; alias rsi=rdi to stay in scratch)
        asm=None,
        scratch_reg="rdi",
        skip_reason="Requires two initialized scratch pointers (rsi and rdi); test directly via --asm",
    )
    table["0x66_0xC8"] = GapProbe(
        key="0x66_0xC8",
        asm="enter 0, 0; leave",
        skip_reason="16-bit operand-size ENTER (66 C8) truncates RBP/RSP in 64-bit mode",
    )
    table["0x66_0xC9"] = GapProbe(
        key="0x66_0xC9",
        skip_reason="16-bit operand-size LEAVE (66 C9) truncates RBP/RSP in 64-bit mode",
    )
    table["0x66_0xD9"] = GapProbe(
        key="0x66_0xD9",
        hex_bytes="66 d9 37",  # 66 fnstenv [rdi]
        scratch_reg="rdi",
    )
    table["0x66_0xDD"] = GapProbe(
        key="0x66_0xDD",
        asm=".byte 0x66, 0xdd, 0x37; .byte 0x66, 0xdd, 0x27",  # 66 fnsave [rdi]; 66 frstor [rdi]
        scratch_reg="rdi",
    )
    table["0x66_0xE9"] = GapProbe(
        key="0x66_0xE9",
        skip_reason="16-bit operand-size JMP rel16 (66 E9) truncates RIP to 16 bits",
    )
    table["0x66_0xEB"] = GapProbe(key="0x66_0xEB", hex_bytes="66 eb 00")  # 66 jmp +0
    table["0x66_0xF8"] = GapProbe(key="0x66_0xF8", hex_bytes="66 f8")  # 66 clc
    table["0x66_0xF9"] = GapProbe(key="0x66_0xF9", hex_bytes="66 f9")  # 66 stc

    # 66-prefixed short Jcc (66 70..7F rel8=0)
    for op in range(0x70, 0x80):
        key = f"0x66_0x{op:02X}"
        table[key] = GapProbe(key=key, hex_bytes=f"66 {op:02x} 00")

    # F2-prefixed near Jcc (F2 0F 80..8F rel32=0)
    for op in range(0x80, 0x90):
        key = f"0xF2_0x0F_0x{op:02X}"
        table[key] = GapProbe(key=key, hex_bytes=f"f2 0f {op:02x} 00 00 00 00")

    # x87 FSTP ST(i) undocumented DF D0..D7 aliases
    for op in range(0xD0, 0xD8):
        key = f"0xDF_0x{op:02X}"
        table[key] = GapProbe(
            key=key,
            asm=f"fld1; fld1; .byte 0xdf, 0x{op:02x}; fstp st(0)",
            check_flags=False,
        )

    # Ignored F2 / F3 prefixes on standard 0F integer opcodes
    ignored_prefix_payloads: Dict[str, str] = {
        "0xA3": "0f a3 d8",        # bt eax, ebx
        "0xA4": "0f a4 d8 03",     # shld eax, ebx, 3
        "0xA5": "0f a5 d8",        # shld eax, ebx, cl
        "0xAB": "0f ab d8",        # bts eax, ebx
        "0xAC": "0f ac d8 03",     # shrd eax, ebx, 3
        "0xAD": "0f ad d8",        # shrd eax, ebx, cl
        "0xAF": "0f af c3",        # imul eax, ebx
        "0xB3": "0f b3 d8",        # btr eax, ebx
        "0xB7": "0f b7 c3",        # movzx eax, bx
        "0xBA": "0f ba e0 03",     # bt eax, 3
        "0xBB": "0f bb d8",        # btc eax, ebx
        "0xBC": "0f bc c3",        # bsf eax, ebx (with F2 ignored)
        "0xBD": "0f bd c3",        # bsr eax, ebx (with F2 ignored)
        "0xBF": "0f bf c3",        # movsx eax, bx
        "0xC1": "0f c1 d8",        # xadd eax, ebx
    }
    for pref_byte, pref_key in (("f2", "0xF2_0x0F"), ("f3", "0xF3_0x0F")):
        for op_hex, payload in ignored_prefix_payloads.items():
            key = f"{pref_key}_{op_hex}"
            table[key] = GapProbe(key=key, hex_bytes=f"{pref_byte} {payload}")

    return table


RV64_GAP_PROBES: Dict[str, GapProbe] = _build_rv64_gap_probe_table()


def resolve_gap_probe(gap_entry: Dict[str, object]) -> GapProbe:
    """Resolve a box64-opcode-matrix gap dict into an executable GapProbe or explicit skip."""
    key = str(gap_entry.get("key", ""))
    if key in NON_USERMODE_SKIPS:
        return GapProbe(key=key, skip_reason=NON_USERMODE_SKIPS[key])
    if key in RV64_GAP_PROBES:
        return RV64_GAP_PROBES[key]
    return GapProbe(
        key=key,
        skip_reason=f"No automatic user-mode probe template for {key} ({gap_entry.get('instruction')})",
    )


def load_opcode_gaps(
    *,
    box64_repo: Optional[str] = None,
    gaps_json_path: Optional[str] = None,
    arch: str = "rv64",
    prefix: Optional[str] = None,
    limit: Optional[int] = None,
    tools_root: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Load missing opcodes from box64-opcode-matrix CLI or a pre-generated JSON file."""
    if gaps_json_path:
        data = json.loads(Path(gaps_json_path).read_text(encoding="utf-8"))
        missing = list(data.get("missing", []))
    else:
        if not box64_repo:
            raise ValueError("Provide either box64_repo or gaps_json_path to load opcode gaps")
        candidates: List[Path] = []
        if tools_root:
            candidates.append(Path(tools_root) / "box64-opcode-matrix" / "scripts" / "box64_matrix.py")
        candidates.append(
            Path(__file__).resolve().parents[3] / "box64-opcode-matrix" / "scripts" / "box64_matrix.py"
        )
        cmd: Optional[List[str]] = None
        for cand in candidates:
            if cand.is_file():
                cmd = ["python3", str(cand)]
                break
        if cmd is None:
            which_bin = shutil.which("box64-matrix")
            if which_bin:
                cmd = [which_bin]
        if cmd is None:
            raise FileNotFoundError(
                "box64-opcode-matrix not found alongside box64-dynarec-oracle or on PATH. "
                "Pass --tools-root or pre-generate gaps JSON via --gaps-json."
            )

        full_cmd = [*cmd, "--repo", str(box64_repo), "gaps", "--arch", arch]
        if prefix:
            full_cmd.extend(["--prefix", prefix])
        proc = subprocess.run(full_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(
                f"box64-opcode-matrix gaps exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
            )
        data = json.loads(proc.stdout)
        missing = list(data.get("missing", []))

    if prefix:
        norm = prefix.upper()
        missing = [
            m for m in missing if str(m.get("prefix", "")).upper().replace("0X", "") == norm.replace("0X", "")
            or str(m.get("prefix", "")).upper() == norm
        ]
    if limit is not None and limit > 0:
        missing = missing[:limit]
    return missing


def _classify_gap_run(rep: OracleReport) -> str:
    if rep.status == "unsupported_profile":
        return "unsupported_profile"
    if rep.interpreter_fallback:
        if rep.status == "pass":
            return "interpreter_fallback_pass"
        if rep.status == "fail":
            return "interpreter_fallback_fail"
        return "error"
    if rep.status == "pass":
        return "dynarec_pass"
    if rep.status == "fail":
        return "dynarec_fail"
    return "error"


_AB_DELTA_TO_COUNT_KEY: Dict[str, str] = {
    "newly_emitted_pass_in_b": "newly_emitted_pass_in_b",
    "regression": "regressions",
    "fixed": "fixes",
    "state_diverged": "state_diverged",
}


def fuzz_opcode_gaps(
    gaps: Sequence[Dict[str, object]],
    config_a: RunConfig,
    *,
    config_b: Optional[RunConfig] = None,
    seeds: Sequence[int] = (1,),
    fail_fast: bool = False,
    include_raw: bool = False,
    jobs: int = 1,
) -> Dict[str, object]:
    """Fuzz all synthesizable opcode gaps from box64-opcode-matrix (optionally A/B vs config_b)."""
    cfg_a = dataclasses.replace(
        config_a,
        allow_interpreter_fallback=True,
        extra_env=dict(config_a.extra_env),
    )
    cfg_b = (
        dataclasses.replace(
            config_b,
            allow_interpreter_fallback=True,
            extra_env=dict(config_b.extra_env),
        )
        if config_b is not None
        else None
    )

    counts: Dict[str, int] = {
        "dynarec_pass": 0,
        "dynarec_fail": 0,
        "interpreter_fallback_pass": 0,
        "interpreter_fallback_fail": 0,
        "error": 0,
        "skipped": 0,
        "unsupported_profile": 0,
    }
    ab_counts: Dict[str, int] = {
        "newly_emitted_pass_in_b": 0,
        "regressions": 0,
        "fixes": 0,
        "state_diverged": 0,
    }
    host_flags = get_host_cpu_flags() if (cfg_a.compare_native or (cfg_b and cfg_b.compare_native)) else set()
    results: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []

    rank = {
        "dynarec_pass": 0,
        "interpreter_fallback_pass": 1,
        "unsupported_profile": 2,
        "interpreter_fallback_fail": 3,
        "dynarec_fail": 4,
        "error": 5,
    }

    with tempfile.TemporaryDirectory(prefix="box64-oracle-gapfuzz-") as td:
        base_dir = Path(td)

        def _fuzz_one_gap(
            gidx: int, gap: Dict[str, object]
        ) -> Tuple[str, Optional[str], Dict[str, object], List[Dict[str, object]]]:
            probe = resolve_gap_probe(gap)
            if probe.skip_reason is not None:
                return (
                    "skipped",
                    None,
                    {
                        "key": probe.key,
                        "mnemonic": gap.get("mnemonic"),
                        "instruction": gap.get("instruction"),
                        "classification": "skipped",
                        "skip_reason": probe.skip_reason,
                    },
                    [],
                )

            raw_bytes = parse_hex_bytes(probe.hex_bytes) if probe.hex_bytes else None
            probe_allows_native = (
                not probe.approx_native
                and (probe.required_host_flag is None or probe.required_host_flag in host_flags)
            )
            eff_cfg_a = (
                cfg_a
                if (probe_allows_native or not cfg_a.compare_native)
                else dataclasses.replace(cfg_a, compare_native=False)
            )
            eff_cfg_b = (
                None
                if cfg_b is None
                else (
                    cfg_b
                    if (probe_allows_native or not cfg_b.compare_native)
                    else dataclasses.replace(cfg_b, compare_native=False)
                )
            )

            gap_worst = "dynarec_pass"
            gap_seeds_ran = 0
            gap_emitted_a = False
            gap_emitted_b = False
            gap_error: Optional[str] = None
            gap_ab_delta: Optional[str] = None
            local_failures: List[Dict[str, object]] = []

            for seed in seeds:
                cdir = base_dir / f"g{gidx:03d}_s{seed}"
                cdir.mkdir(parents=True, exist_ok=True)
                sg, sx, sy = generate_seeded_state(
                    seed,
                    seed_avx=probe.seed_avx,
                    scratch_reg=probe.scratch_reg,
                )
                sg.update(probe.gprs)
                sx.update(probe.xmms)
                sy.update(probe.ymms)

                capture_state = bool(eff_cfg_a.compare_native or eff_cfg_b is not None)
                try:
                    built = build_test_elf(
                        cdir,
                        asm=probe.asm,
                        hex_bytes=raw_bytes,
                        syntax="intel",
                        gprs=sg,
                        xmms=sx,
                        ymms=sy,
                        scratch_reg=probe.scratch_reg,
                        check_flags=probe.check_flags,
                        flags_reg="r15",
                        capture_state=capture_state,
                        capture_avx=probe.seed_avx,
                    )
                except (AssemblyError, ValueError, OSError) as exc:
                    gap_worst = "error"
                    gap_error = str(exc)
                    break

                # Cache native x86_64 snapshot once per (gap, seed) when comparing both A and B.
                native_override = None
                if (
                    capture_state
                    and eff_cfg_b is not None
                    and (eff_cfg_a.compare_native or eff_cfg_b.compare_native)
                ):
                    native_override = run_native_snapshot(
                        built,
                        timeout_sec=eff_cfg_a.timeout_sec,
                        state_path=cdir / "native_state_cached.bin",
                    )

                rep_a = run_oracle(
                    built,
                    eff_cfg_a,
                    include_raw=include_raw,
                    state_suffix="_a",
                    native_state_override=native_override if eff_cfg_a.compare_native else None,
                )
                cls_a = _classify_gap_run(rep_a)
                gap_seeds_ran += 1
                if not rep_a.interpreter_fallback and rep_a.snippet_host_disassembly:
                    gap_emitted_a = True

                if rank.get(cls_a, 5) >= rank.get(gap_worst, 0):
                    gap_worst = cls_a
                    if rep_a.error:
                        gap_error = rep_a.error

                if eff_cfg_b is not None:
                    rep_b = run_oracle(
                        built,
                        eff_cfg_b,
                        include_raw=include_raw,
                        state_suffix="_b",
                        native_state_override=native_override if eff_cfg_b.compare_native else None,
                    )
                    cls_b = _classify_gap_run(rep_b)
                    if not rep_b.interpreter_fallback and rep_b.snippet_host_disassembly:
                        gap_emitted_b = True
                    st_diffs = (
                        diff_states(
                            rep_a.box64_state,
                            rep_b.box64_state,
                            compare_scratch=built.scratch_reg is not None,
                            check_flags=built.flags_reg is not None,
                            flags_reg=built.flags_reg,
                            ignore_mxcsr_flags=cfg_a.ignore_mxcsr_flags or cfg_b.ignore_mxcsr_flags,
                        )
                        if (rep_a.box64_state and rep_b.box64_state)
                        else []
                    )
                    if cls_a == "interpreter_fallback_pass" and cls_b == "dynarec_pass" and not st_diffs:
                        gap_ab_delta = "newly_emitted_pass_in_b"
                    elif rep_a.status == "pass" and rep_b.status != "pass":
                        gap_ab_delta = "regression"
                    elif rep_a.status != "pass" and rep_b.status == "pass":
                        gap_ab_delta = "fixed"
                    elif st_diffs:
                        gap_ab_delta = "state_diverged"

                if cls_a in ("dynarec_fail", "interpreter_fallback_fail", "error") or gap_ab_delta in (
                    "regression",
                    "state_diverged",
                ):
                    local_failures.append(
                        {
                            "key": probe.key,
                            "seed": seed,
                            "classification": cls_a,
                            "ab_delta": gap_ab_delta,
                            "report": rep_a.to_dict(),
                        }
                    )
                    if fail_fast:
                        break

            entry: Dict[str, object] = {
                "key": probe.key,
                "mnemonic": gap.get("mnemonic"),
                "instruction": gap.get("instruction"),
                "classification": gap_worst,
                "seeds_ran": gap_seeds_ran,
                "emitted_by_dynarec": gap_emitted_a,
            }
            if cfg_b is not None:
                entry["emitted_by_dynarec_b"] = gap_emitted_b
                entry["ab_delta"] = gap_ab_delta or "unchanged"
            if gap_error:
                entry["error"] = gap_error
            return gap_worst, gap_ab_delta, entry, local_failures

        effective_jobs = 1 if fail_fast else max(1, min(jobs, len(gaps) or 1))
        if effective_jobs == 1:
            outcomes = []
            for gidx, gap in enumerate(gaps):
                outcome = _fuzz_one_gap(gidx, gap)
                outcomes.append(outcome)
                if fail_fast and outcome[3]:
                    break
        else:
            with ThreadPoolExecutor(max_workers=effective_jobs) as pool:
                outcomes = list(
                    pool.map(lambda arg: _fuzz_one_gap(arg[0], arg[1]), enumerate(gaps))
                )

        for gap_worst, gap_ab_delta, entry, local_failures in outcomes:
            counts[gap_worst] = counts.get(gap_worst, 0) + 1
            if gap_ab_delta:
                count_key = _AB_DELTA_TO_COUNT_KEY.get(gap_ab_delta)
                if count_key and count_key in ab_counts:
                    ab_counts[count_key] += 1
            results.append(entry)
            failures.extend(local_failures)

    has_fail = (
        counts["dynarec_fail"] > 0
        or counts["interpreter_fallback_fail"] > 0
        or ab_counts["regressions"] > 0
        or ab_counts["state_diverged"] > 0
    )
    if has_fail:
        status = "fail"
    elif counts["error"] > 0:
        status = "error"
    else:
        status = "pass"

    out: Dict[str, object] = {
        "mode": "gap_fuzz",
        "status": status,
        "arch": cfg_a.arch,
        "box64_bin": cfg_a.box64_bin,
        "qemu_cpu": cfg_a.qemu_cpu,
        "rv64_profile": cfg_a.rv64_profile,
        "compare_native": cfg_a.compare_native,
        "total_gaps": len(gaps),
        "synthesizable_gaps": len(gaps) - counts["skipped"],
        "seeds_per_gap": len(seeds),
        "summary": counts,
        "results": results,
        "failures": failures,
    }
    if cfg_b is not None:
        out["box64_b"] = cfg_b.box64_bin
        out["ab_summary"] = ab_counts
    return out
