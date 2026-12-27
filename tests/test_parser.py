# SPDX-License-Identifier: MIT
"""Unit tests for Box64 DYNAREC_DUMP and x64test mismatch parsing."""

from __future__ import annotations

import unittest

from box64_oracle.parser import (
    compute_codegen_metrics,
    decode_eflags_diff,
    parse_dynarec_dump,
    parse_emitted_blocks,
    parse_test_mismatches,
    summarize_host_disassembly,
)

SAMPLE_ARM64_OUTPUT = """\
[BOX64] 134732|Emitting 1124 bytes for 32 x64 bytes (native=1128, table64=40, instsize=32, arch=20, callrets=0, entry=0x4000015f6040)
New Instruction x64:0x40100e, native:0x4000015f609c
\t52800022\tMOVZ w2, 0x1
\tb9057c02\tSTR w2, [xEmu, 0x57c]
[BOX64] 0x40100e: F2 48 0F 2D C0  CVTSD2SI Gd, Ex
[BOX64] 0x4000015f609c: 48 emitted opcodes, inst=3, barrier=0 state=0/none
\t1e69c018\t18C0691E ???
\t9e78030a\tFCVTZS xRAX, D24
New Instruction x64:0x401013, native:0x4000015f615c
[BOX64] 0x401013: 9C  PUSHF
[BOX64] 0x4000015f615c: 47 emitted opcodes, inst=4, barrier=0 state=0/none
\tf81f8dda\tSTR xFlags, [xRSP, -0x8]!
New Instruction x64:0x401014, native:0x4000015f6218
[BOX64] 0x401014: 41 5F  POP reg
[BOX64] 0x4000015f6218: 47 emitted opcodes, inst=5, barrier=0 state=0/none
\tf84085d9\tLDUR xR15, [xRSP], 0x8
[\x1b[31mBOX64\x1b[0m] Warning, difference between x64 Interpreter and Dynarec in 0x40100e(f2 48 0f 2d c0 9c 41 5f)
[\x1b[31mBOX64\x1b[0m] ------------------------------------------------
[\x1b[31mBOX64\x1b[0m] DIFF: Dynarec |  Interpreter
[\x1b[31mBOX64\x1b[0m] ------------------------------------------------
[\x1b[31mBOX64\x1b[0m] RAX: 0000000000000000 | 8000000000000000
[\x1b[31mBOX64\x1b[0m] MXCSR: 1f80 | 1f81
[\x1b[31mBOX64\x1b[0m] Warning, difference between x64 Interpreter and Dynarec in 0x401014 (POP r15)
[\x1b[31mBOX64\x1b[0m] ------------------------------------------------
[\x1b[31mBOX64\x1b[0m] DIFF: Dynarec |  Interpreter
[\x1b[31mBOX64\x1b[0m] ------------------------------------------------
[\x1b[31mBOX64\x1b[0m] R15: 0000000000000246 | 0000000000000203
"""

SAMPLE_RV64_MEM_YMM_OUTPUT = """\
[BOX64] New Instruction x64:0x401020, native:0x2aaaabfe022c
[BOX64] 0x401020: C4 E2 75 A8 C2  VFMADD213PS Gx, Vx, Ex
[BOX64] 0x2aaaabfe022c: 12 emitted opcodes, inst=2, barrier=0
\t01880833\tADD             rax_a6, rax_a6, rbx_s8
[BOX64] Warning, difference between x64 Interpreter and Dynarec in 0x401020 (vfmadd213ps ymm0, ymm1, ymm2)
[BOX64] ------------------------------------------------
[BOX64] DIFF: Dynarec |  Interpreter
[BOX64] ------------------------------------------------
[BOX64] YMM[00]: 0000000000000001-0000000000000002 | 0000000000000003-0000000000000004
[BOX64] MEM: @0x402800 :
 aa bb cc dd
 11 22 33 44
"""


class TestParser(unittest.TestCase):
    def test_decode_eflags_diff(self) -> None:
        # expected=0x203 (CF=1, IF=1), actual=0x246 (PF=1, ZF=1, IF=1)
        diff = decode_eflags_diff(0x203, 0x246)
        self.assertEqual(
            diff,
            {
                "CF": {"expected": 1, "actual": 0},
                "PF": {"expected": 0, "actual": 1},
                "ZF": {"expected": 0, "actual": 1},
            },
        )

    def test_parse_arm64_ansi_mismatches_and_eflags(self) -> None:
        dumped = parse_dynarec_dump(SAMPLE_ARM64_OUTPUT)
        self.assertIn(0x40100E, dumped)
        # Preamble MOVZ/STR hook lines must be excluded from host_instructions
        self.assertEqual(len(dumped[0x40100E].host_instructions), 2)
        self.assertEqual(dumped[0x40100E].host_instructions[1].disasm, "FCVTZS xRAX, D24")

        mismatches = parse_test_mismatches(
            SAMPLE_ARM64_OUTPUT,
            dumped,
            test_start=0x40100E,
            snippet_end=0x401013,
            flags_push_addr=0x401013,
            flags_pop_addr=0x401014,
            flags_reg="r15",
        )
        self.assertEqual(len(mismatches), 2)

        m0 = mismatches[0]
        self.assertEqual(m0.x64_addr, 0x40100E)
        self.assertFalse(m0.is_eflags_capture)
        self.assertEqual(len(m0.register_diffs), 2)
        self.assertEqual(m0.register_diffs[0].register, "RAX")
        self.assertEqual(m0.register_diffs[0].actual, "0000000000000000")
        self.assertEqual(m0.register_diffs[0].expected, "8000000000000000")
        self.assertIsNotNone(m0.dumped_instruction)

        m1 = mismatches[1]
        self.assertEqual(m1.x64_addr, 0x401014)
        self.assertTrue(m1.is_eflags_capture)
        self.assertEqual(m1.register_diffs[0].register, "R15")
        self.assertEqual(
            m1.register_diffs[0].eflags_diff,
            {
                "CF": {"expected": 1, "actual": 0},
                "PF": {"expected": 0, "actual": 1},
                "ZF": {"expected": 0, "actual": 1},
            },
        )
        self.assertEqual(len(m1.related_test_instructions), 1)
        self.assertEqual(m1.related_test_instructions[0].x64_addr, 0x40100E)

    def test_parse_rv64_ymm_and_mem_diff(self) -> None:
        dumped = parse_dynarec_dump(SAMPLE_RV64_MEM_YMM_OUTPUT)
        self.assertIn(0x401020, dumped)
        self.assertEqual(dumped[0x401020].host_instructions[0].disasm, "ADD rax_a6, rax_a6, rbx_s8")

        mismatches = parse_test_mismatches(SAMPLE_RV64_MEM_YMM_OUTPUT, dumped)
        self.assertEqual(len(mismatches), 1)
        m = mismatches[0]
        self.assertEqual(m.register_diffs[0].register, "YMM[00]")
        self.assertEqual(m.register_diffs[0].actual, "0000000000000001-0000000000000002")
        self.assertEqual(m.register_diffs[0].expected, "0000000000000003-0000000000000004")
        self.assertEqual(len(m.memory_diffs), 1)
        self.assertEqual(m.memory_diffs[0].address, "0x402800")
        self.assertEqual(m.memory_diffs[0].actual_bytes, "aa bb cc dd")
        self.assertEqual(m.memory_diffs[0].expected_bytes, "11 22 33 44")

    def test_parse_box32_x86_dump(self) -> None:
        sample = (
            "[BOX32] New Instruction x86:0x8049006, native:0x10020107c\n"
            "[BOX32] 0x8049006: D9 E8  FLD1\n"
            "[BOX32] 0x10020107c: 2 emitted opcodes, inst=2, barrier=0 state=0\n"
            "\t3ff00313\tADDI            t1, zero, 0x3ff(1023)\n"
            "\tf2030453\tFMV.D.X         f8, t1\n"
        )
        dumped = parse_dynarec_dump(sample)
        self.assertIn(0x8049006, dumped)
        inst = dumped[0x8049006]
        self.assertEqual(inst.x64_decode, "FLD1")
        self.assertEqual(len(inst.host_instructions), 2)
        self.assertEqual(inst.host_instructions[1].disasm, "FMV.D.X f8, t1")

    def test_parse_emitted_blocks_and_codegen_metrics(self) -> None:
        sample = (
            "[BOX64] 0001|Emitting 256 bytes for 16 x64 bytes "
            "(native=180, table64=16, instsize=24, arch=12, callrets=8, entry=0x2aaaabfe0000)\n"
            "[BOX64] New Instruction x64:0x401000, native:0x2aaaabfe0040\n"
            "[BOX64] 0x401000: C4 E2 75 A8 C2  VFMADD213PS Gx, Vx, Ex\n"
            "[BOX64] 0x2aaaabfe0040: 6 emitted opcodes, inst=1, barrier=0\n"
            "\tc1007057\tVSETVLI zero, zero, e32, m1, ta, ma\n"
            "\t02056087\tVLE32.V v1, (a0)\n"
            "\tba209057\tVFMACC.VV v0, v1, v2\n"
            "\t0330000f\tFENCE rw, rw\n"
            "\t00050463\tBEQ a0, zero, +8\n"
            "\t02056027\tVSE32.V v0, (a0)\n"
            "[BOX32] 0002|Emitting 96 bytes for 8 x86 bytes "
            "(native=64, table64=8, instsize=8, arch=4, callrets=0, entry=0x100201000)\n"
        )
        blocks = parse_emitted_blocks(sample)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].mode, "x64")
        self.assertEqual(blocks[0].native_bytes, 180)
        self.assertEqual(blocks[0].table64_bytes, 16)
        self.assertEqual(blocks[0].callrets_bytes, 8)
        self.assertEqual(blocks[1].mode, "x86")
        self.assertEqual(blocks[1].x86_bytes, 8)

        dumped = parse_dynarec_dump(sample)
        snippet = [dumped[0x401000]]
        summary = summarize_host_disassembly(snippet)
        self.assertEqual(summary["host_inst_count"], 6)
        self.assertEqual(summary["vsetvli_count"], 1)
        self.assertEqual(summary["rvv_inst_count"], 4)
        self.assertEqual(summary["branch_count"], 1)
        self.assertEqual(summary["fence_count"], 1)
        self.assertEqual(summary["mem_op_count"], 2)
        self.assertEqual(summary["snippet_native_bytes"], 24)
        self.assertEqual(summary["snippet_x86_bytes"], 5)

        metrics = compute_codegen_metrics(snippet, blocks)
        self.assertEqual(metrics["block_count"], 2)
        self.assertEqual(metrics["native_bytes"], 244)
        self.assertEqual(metrics["x86_bytes"], 24)
        self.assertEqual(metrics["table64_bytes"], 24)
        self.assertEqual(metrics["callrets_bytes"], 8)
        self.assertEqual(metrics["snippet_expansion_ratio"], 4.8)
        self.assertAlmostEqual(metrics["expansion_ratio"], round(244 / 24, 3))

    def test_parse_cache_transform_and_emu_zero_stores(self) -> None:
        sample = (
            "[BOX64] New Instruction x64:0x1000012f6, native:0x2aaaac0105dc\n"
            "[BOX64] 0x1000012f6: 7F E0  JG ib\n"
            "[BOX64] 0x2aaaac0105dc: 8 emitted opcodes, inst=13, barrier=0\n"
            "\t03cedc63\tBGE             t4, t3, 0x38(56)\n"
            "\t00000013\tNOP\n"
            "[BOX64] \tCache Transform ---- ninst=13 -> 7\n"
            "\t0c0cb023\tSD              zero, emu_s9, 0xc0(192)\n"
            "\t0c0cb423\tSD              zero, emu_s9, 0xc8(200)\n"
            "\t0f0c8313\tADDI            t1, emu_s9, 0xf0(240)\n"
            "\t020369a7\tVSE32.V         v19, t1, none, 1\n"
            "[BOX64] \t---- Cache Transform\n"
            "\tc0087057\tVSETIVLI        zero, 16, e8, m1, tu, mu\n"
            "\tf75ff06f\tJAL             zero, -140\n"
        )
        dumped = parse_dynarec_dump(sample)
        inst = dumped[0x1000012F6]
        self.assertEqual(inst.cache_transform_count, 1)
        self.assertEqual(inst.cache_transform_inst_count, 4)
        self.assertEqual(inst.to_dict()["cache_transform_inst_count"], 4)

        summary = summarize_host_disassembly([inst])
        self.assertEqual(summary["host_inst_count"], 8)
        self.assertEqual(summary["cache_transform_count"], 1)
        self.assertEqual(summary["cache_transform_inst_count"], 4)
        self.assertEqual(summary["emu_zero_store_count"], 2)
        self.assertEqual(summary["vsetvli_count"], 1)

    def test_parse_pre_meta_willwrite_fences_and_skip_test_step(self) -> None:
        sample = (
            "[BOX64] New Instruction x64:0x40113b, native:0x2aaaabfe02f0\n"
            "\t0230000f\tFENCE          \n"
            "[BOX64] TEST STEP ----\n"
            "\t0330000f\tFENCE          \n"
            "\t00000013\tNOP\n"
            "[BOX64] 0x40113b: 48 89 44 24 08  MOV Ed, Gd\n"
            "[BOX64] 0x2aaaabfe02f0: 2 emitted opcodes, inst=37, barrier=0\n"
            "\t0104b423\tSD              rax_a6, rsp_s1, 0x8(8)\n"
        )
        dumped = parse_dynarec_dump(sample)
        inst = dumped[0x40113B]
        self.assertEqual([h.disasm for h in inst.host_instructions], ["FENCE", "SD rax_a6, rsp_s1, 0x8(8)"])
        summary = summarize_host_disassembly([inst])
        self.assertEqual(summary["host_inst_count"], 2)
        self.assertEqual(summary["fence_count"], 1)
        self.assertEqual(summary["mem_op_count"], 1)


if __name__ == "__main__":
    unittest.main()
