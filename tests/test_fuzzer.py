# SPDX-License-Identifier: MIT
"""Unit and live RV64 E2E tests for the box64-opcode-matrix gap fuzzer."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from box64_oracle.cli import build_arg_parser
from box64_oracle.fuzzer import (
    NON_USERMODE_SKIPS,
    RV64_GAP_PROBES,
    fuzz_opcode_gaps,
    load_opcode_gaps,
    resolve_gap_probe,
)
from box64_oracle.parser import DumpedInstruction, HostInstruction
from box64_oracle.runner import OracleReport, RunConfig

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "agent_verify_inst.py"
RV64_BOX64 = os.environ.get("BOX64_RV64_BIN")


class TestOpcodeGapFuzzer(unittest.TestCase):
    def test_gap_probe_resolution_and_json_loader(self) -> None:
        for key in (
            "VEX_0x66_0x0F_0x38_0x90",
            "VEX_0x66_0x0F_0x38_0x91",
            "VEX_0x66_0x0F_0x38_0x93",
            "VEX_0xF3_0x0F_0x52",
            "VEX_0xF3_0x0F_0x53",
            "0xF0_0x86",
            "0x66_0xF0_0x87",
            "0xF2_0x0F_0x2B",
            "0xF3_0x0F_0x2B",
            "0xDF_0xD0",
            "0x66_0x74",
            "0xF2_0x0F_0x84",
        ):
            self.assertIn(key, RV64_GAP_PROBES)
            probe = resolve_gap_probe({"key": key})
            self.assertIsNone(probe.skip_reason)
            self.assertTrue(probe.asm is not None or probe.hex_bytes is not None)

        self.assertTrue(RV64_GAP_PROBES["VEX_0xF3_0x0F_0x52"].approx_native)
        self.assertTrue(RV64_GAP_PROBES["VEX_0xF3_0x0F_0x53"].approx_native)

        for key in ("0x00_0x27", "0x00_0xFA", "0x0F_0x30", "0x66_0x0F_0x38_0x82"):
            self.assertIn(key, NON_USERMODE_SKIPS)
            probe = resolve_gap_probe({"key": key})
            self.assertIsNotNone(probe.skip_reason)

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "gaps.json"
            jpath.write_text(
                json.dumps(
                    {
                        "missing": [
                            {"key": "VEX_0xF3_0x0F_0x52", "prefix": "VEX_0xF3_0x0F", "opcode": "0x52"},
                            {"key": "VEX_0xF3_0x0F_0x53", "prefix": "VEX_0xF3_0x0F", "opcode": "0x53"},
                            {"key": "0xF0_0x86", "prefix": "0xF0", "opcode": "0x86"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_opcode_gaps(gaps_json_path=str(jpath), prefix="VEX_0xF3_0x0F", limit=1)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["key"], "VEX_0xF3_0x0F_0x52")

    def test_cli_parses_fuzzer_and_profile_list_flags(self) -> None:
        parser = build_arg_parser()
        a1 = parser.parse_args(["--list-rv64-profiles"])
        self.assertTrue(a1.list_rv64_profiles)

        a2 = parser.parse_args(
            [
                "--fuzz-gaps-from", "/tmp/box64",
                "--arch", "rv64",
                "--rv64-profile", "vlen256_zfa",
                "--gap-prefix", "VEX_0x66_0x0F_0x38",
                "--gap-limit", "5",
                "--nohostext", "zfa",
            ]
        )
        self.assertEqual(a2.fuzz_gaps_from, "/tmp/box64")
        self.assertEqual(a2.gap_prefix, "VEX_0x66_0x0F_0x38")
        self.assertEqual(a2.gap_limit, 5)
        self.assertEqual(a2.nohostext, "zfa")

    def test_fuzz_opcode_gaps_ab_tracks_newly_emitted_in_b(self) -> None:
        def _fake_report(*, interp: bool) -> OracleReport:
            dumped = (
                []
                if interp
                else [
                    DumpedInstruction(
                        x64_addr=0x401000,
                        native_addr=0x1000,
                        host_instructions=[HostInstruction("00000013", "VFADD.VV v0, v0, v1")],
                    )
                ]
            )
            return OracleReport(
                status="pass",
                arch="rv64",
                exit_code=0,
                error=None,
                x64_disassembly=["vrcpss xmm0, xmm1, xmm2"],
                test_range="0x401000-0x401004",
                initial_state={},
                snippet_host_disassembly=dumped,
                mismatches=[],
                command=["qemu-riscv64", "box64", "test"],
                box64_env={},
                interpreter_fallback=interp,
            )

        def _oracle(_built, cfg: RunConfig, **_kw) -> OracleReport:
            return _fake_report(interp=(cfg.box64_bin == "/tmp/a"))

        with mock.patch("box64_oracle.fuzzer.run_oracle", side_effect=_oracle):
            frep = fuzz_opcode_gaps(
                [
                    {"key": "VEX_0xF3_0x0F_0x53", "mnemonic": "VRCPSS", "instruction": "VRCPSS Gx, Vx, Ex"},
                    {"key": "0x00_0xFA", "mnemonic": "CLI", "instruction": "CLI"},
                ],
                RunConfig(arch="rv64", box64_bin="/tmp/a"),
                config_b=RunConfig(arch="rv64", box64_bin="/tmp/b"),
                seeds=[1],
            )
        self.assertEqual(frep["status"], "pass")
        self.assertEqual(frep["summary"]["interpreter_fallback_pass"], 1)
        self.assertEqual(frep["summary"]["skipped"], 1)
        self.assertEqual(frep["ab_summary"]["newly_emitted_pass_in_b"], 1)

    def test_fuzz_opcode_gaps_ab_counts_regressions_and_fixes_and_parallel_jobs(self) -> None:
        def _fake_report(*, status: str) -> OracleReport:
            return OracleReport(
                status=status,
                arch="rv64",
                exit_code=0 if status == "pass" else 1,
                error=None if status == "pass" else "mismatch",
                x64_disassembly=["nop"],
                test_range="0x401000-0x401004",
                initial_state={},
                snippet_host_disassembly=[
                    DumpedInstruction(
                        x64_addr=0x401000,
                        native_addr=0x1000,
                        host_instructions=[HostInstruction("00000013", "NOP")],
                    )
                ],
                mismatches=[],
                command=["qemu-riscv64", "box64", "test"],
                box64_env={},
                interpreter_fallback=False,
            )

        # First gap regresses (A pass -> B fail), second gap is fixed (A fail -> B pass).
        def _oracle(built, cfg: RunConfig, **_kw) -> OracleReport:
            is_vrcpss = "vrcpss" in built.asm_source
            if is_vrcpss:
                return _fake_report(status="pass" if cfg.box64_bin == "/tmp/a" else "fail")
            return _fake_report(status="fail" if cfg.box64_bin == "/tmp/a" else "pass")

        with mock.patch("box64_oracle.fuzzer.run_oracle", side_effect=_oracle):
            frep = fuzz_opcode_gaps(
                [
                    {"key": "VEX_0xF3_0x0F_0x53", "mnemonic": "VRCPSS"},
                    {"key": "VEX_0xF3_0x0F_0x52", "mnemonic": "VRSQRTSS"},
                ],
                RunConfig(arch="rv64", box64_bin="/tmp/a"),
                config_b=RunConfig(arch="rv64", box64_bin="/tmp/b"),
                seeds=[1],
                jobs=2,
            )
        self.assertEqual(frep["status"], "fail")
        self.assertEqual(frep["ab_summary"]["regressions"], 1)
        self.assertEqual(frep["ab_summary"]["fixes"], 1)
        self.assertEqual(
            [e["key"] for e in frep["results"]],
            ["VEX_0xF3_0x0F_0x53", "VEX_0xF3_0x0F_0x52"],
        )
        self.assertEqual(frep["results"][0]["ab_delta"], "regression")
        self.assertEqual(frep["results"][1]["ab_delta"], "fixed")

    @unittest.skipUnless(
        RV64_BOX64
        and Path(RV64_BOX64).is_file()
        and shutil.which("qemu-riscv64")
        and os.environ.get("BOX64_REPO"),
        "Set BOX64_RV64_BIN, BOX64_REPO, and install qemu-riscv64 to run RV64 gap-fuzzer E2E test",
    )
    def test_live_rv64_gap_fuzzer_gathers_and_reciprocals(self) -> None:
        for prefix, expected_count in (("VEX_0x66_0x0F_0x38", 3), ("VEX_0xF3_0x0F", 2)):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--arch", "rv64",
                    "--box64", RV64_BOX64,
                    "--rv64-profile", "vlen256_zfa",
                    "--fuzz-gaps-from", os.environ["BOX64_REPO"],
                    "--gap-prefix", prefix,
                    "--compare-native",
                    "--ignore-mxcsr-flags",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["mode"], "gap_fuzz")
            self.assertEqual(data["status"], "pass")
            self.assertEqual(data["total_gaps"], expected_count)


if __name__ == "__main__":
    unittest.main()
