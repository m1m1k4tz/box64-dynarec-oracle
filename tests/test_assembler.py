# SPDX-License-Identifier: MIT
"""Unit tests for the x86_64 ELF assembler module."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from box64_oracle.assembler import (
    AssemblyError,
    build_test_elf,
    generate_assembly_source,
    generate_seeded_state,
    parse_hex_bytes,
    parse_u128,
    parse_u256,
)


class TestAssembler(unittest.TestCase):
    def test_parse_hex_bytes_formats(self) -> None:
        self.assertEqual(parse_hex_bytes("48 01 d8"), b"\x48\x01\xd8")
        self.assertEqual(parse_hex_bytes("0xc4, 0xe2, 0x75, 0xa8, 0xc2"), b"\xc4\xe2\x75\xa8\xc2")
        self.assertEqual(parse_hex_bytes("4801d8"), b"\x48\x01\xd8")
        with self.assertRaises(ValueError):
            parse_hex_bytes("")
        with self.assertRaises(ValueError):
            parse_hex_bytes("48 1")
        with self.assertRaises(ValueError):
            parse_hex_bytes("zz")

    def test_parse_wide_registers(self) -> None:
        lo, hi = parse_u128("0x1122334455667788_99aabbccddeeff00")
        self.assertEqual(hi, 0x1122334455667788)
        self.assertEqual(lo, 0x99AABBCCDDEEFF00)
        lo2, hi2 = parse_u128("1122334455667788-99aabbccddeeff00")
        self.assertEqual((lo2, hi2), (lo, hi))

        q0, q1, q2, q3 = parse_u256(
            "0x0000000000000003_0000000000000002_0000000000000001_0000000000000000"
        )
        self.assertEqual((q0, q1, q2, q3), (0, 1, 2, 3))

    def test_seeded_state_is_deterministic(self) -> None:
        s1 = generate_seeded_state(123, seed_avx=True, scratch_reg="rdi")
        s2 = generate_seeded_state(123, seed_avx=True, scratch_reg="rdi")
        self.assertEqual(s1, s2)
        self.assertNotIn("rdi", s1[0])
        self.assertEqual(len(s1[2]), 16)

    def test_build_elf_asm_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            built = build_test_elf(
                Path(td),
                asm="vfmadd213ps ymm0, ymm1, ymm2",
                ymms={"ymm0": (1, 2, 3, 4)},
                mxcsr=0x1F80,
                check_flags=True,
                flags_reg="r15",
            )
            self.assertTrue(built.elf_path.is_file())
            self.assertLess(built.test_start, built.snippet_end)
            self.assertLess(built.snippet_end, built.test_end)
            self.assertIsNotNone(built.flags_push_addr)
            self.assertIsNotNone(built.flags_pop_addr)
            self.assertTrue(any("vfmadd213ps" in line for line in built.disassembly))

    def test_build_elf_hex_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            built = build_test_elf(
                Path(td),
                hex_bytes=parse_hex_bytes("48 01 d8"),
                gprs={"rax": 1, "rbx": 2},
                check_flags=False,
            )
            self.assertTrue(built.elf_path.is_file())
            self.assertIsNone(built.flags_push_addr)
            self.assertTrue(any("add" in line for line in built.disassembly))

    def test_invalid_asm_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssemblyError):
                build_test_elf(Path(td), asm="not_a_real_opcode eax, ebx")

    def test_build_elf_m32_box32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            built = build_test_elf(
                Path(td),
                asm="add eax, ebx; pushfd; pop ecx",
                gprs={"eax": 0x1234, "rbx": 0x5678, "r12": 0x9999},
                check_flags=True,
                m32=True,
            )
            self.assertTrue(built.m32)
            self.assertTrue(built.elf_path.is_file())
            hdr = built.elf_path.read_bytes()[:20]
            self.assertEqual(hdr[:4], b"\x7fELF")
            self.assertEqual(hdr[4], 1)  # ELFCLASS32
            self.assertEqual(int.from_bytes(hdr[18:20], "little"), 3)  # EM_386
            self.assertEqual(built.flags_reg, "ebp")
            self.assertIn(".code32", built.asm_source)

    def test_build_elf_m32_capture_state_snapshot(self) -> None:
        import os
        import subprocess
        from box64_oracle.state import SNAPSHOT_SIZE, parse_state_snapshot

        with tempfile.TemporaryDirectory() as td:
            built = build_test_elf(
                Path(td),
                asm="add eax, ebx; addps xmm0, xmm1",
                gprs={"eax": 0x1000, "ebx": 0x0234},
                xmms={
                    "xmm0": (0x3F800000_3F800000, 0x3F800000_3F800000),
                    "xmm1": (0x40000000_40000000, 0x40000000_40000000),
                },
                check_flags=True,
                capture_state=True,
                m32=True,
            )
            self.assertTrue(built.m32)
            self.assertTrue(built.capture_state)
            self.assertIn("int 0x80", built.asm_source)
            if os.uname().machine == "x86_64":
                state_path = Path(td) / "oracle_state.bin"
                proc = subprocess.run(
                    [str(built.elf_path), str(state_path)], capture_output=True, check=False
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                raw = state_path.read_bytes()
                self.assertEqual(len(raw), SNAPSHOT_SIZE)
                snap = parse_state_snapshot(raw)
                self.assertEqual(snap.gprs["rax"], 0x1234)
                self.assertEqual(snap.vecs[0][:2], (0x40400000_40400000, 0x40400000_40400000))

    def test_generate_source_rejects_bad_args(self) -> None:
        with self.assertRaises(ValueError):
            generate_assembly_source()
        with self.assertRaises(ValueError):
            generate_assembly_source(asm="nop", gprs={"rsp": 0})


if __name__ == "__main__":
    unittest.main()
