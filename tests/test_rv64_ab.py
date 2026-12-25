# SPDX-License-Identifier: MIT
"""Unit and optional live E2E tests for RV64 profiles, A/B harness, and #3527 cosim."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest import mock

from box64_oracle.ab import _classify_ab_verdict, _classify_cosim_3527, run_ab_harness
from box64_oracle.runner import RunConfig
from box64_oracle.rv64 import (
    DEFAULT_RV64_AB_PROFILES,
    RV64_CPU_PROFILES,
    issue_3527_diagnostic_hint,
    parse_rv64_profiles_spec,
    resolve_rv64_profile,
)

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "agent_verify_inst.py"
RV64_BOX64 = os.environ.get("BOX64_RV64_BIN")


class TestRv64ProfilesAndCosimUnit(unittest.TestCase):
    def test_profile_resolution_and_specs(self) -> None:
        p = resolve_rv64_profile("vlen256_zfa")
        self.assertEqual(
            p.qemu_cpu,
            "rv64,v=true,vlen=256,vext_spec=v1.0,zba=true,zbb=true,zbs=true,zfa=true",
        )
        self.assertEqual(p.vlen, 256)
        self.assertIn("zfa", p.extensions)

        zacas = resolve_rv64_profile("vlen256_zfa_zacas")
        self.assertIn("zacas=true", zacas.qemu_cpu)

        default_list = parse_rv64_profiles_spec("default")
        self.assertEqual([x.name for x in default_list], list(DEFAULT_RV64_AB_PROFILES))

        all_list = parse_rv64_profiles_spec("all")
        self.assertEqual(len(all_list), len(RV64_CPU_PROFILES))

        custom = parse_rv64_profiles_spec("vlen128, vlen256_zfa, vlen128")
        self.assertEqual([x.name for x in custom], ["vlen128", "vlen256_zfa"])

        with self.assertRaises(ValueError):
            resolve_rv64_profile("nonexistent")

    def test_cosim_3527_verdict_and_hint(self) -> None:
        self.assertEqual(
            _classify_cosim_3527("pass", "fail", "pass"),
            "spill_nf_registers_bug_present",
        )
        self.assertEqual(
            _classify_cosim_3527("pass", "pass", "pass"),
            "spill_nf_registers_fixed",
        )
        self.assertEqual(
            _classify_cosim_3527("fail", "fail", "fail"),
            "real_dynarec_bug",
        )
        self.assertEqual(_classify_ab_verdict("fail", "pass"), "improved")
        self.assertEqual(_classify_ab_verdict("pass", "fail"), "regressed")
        self.assertEqual(_classify_ab_verdict("pass", "pass"), "both_pass")

        hint = issue_3527_diagnostic_hint("rv64", dynarec_test=True, nativeflags=1, status="fail")
        self.assertIsNotNone(hint)
        self.assertIn("SPILL_NF_REGISTERS", hint or "")
        self.assertIsNone(
            issue_3527_diagnostic_hint("rv64", dynarec_test=True, nativeflags=0, status="fail")
        )
        self.assertIsNone(
            issue_3527_diagnostic_hint("arm64", dynarec_test=True, nativeflags=1, status="fail")
        )

    def test_ab_harness_skips_unsupported_qemu_extension(self) -> None:
        cfg = RunConfig(arch="rv64", box64_bin="/fake/box64", qemu_bin="/fake/qemu-riscv64")
        profiles = parse_rv64_profiles_spec("vlen256_zfa,vlen256_zfa_zacas")

        def fake_probe(_qemu: str, cpu: str):
            if "zacas=true" in cpu:
                return False, "Property 'rv64-riscv-cpu.zacas' not found"
            return True, None

        fake_rep_a = {
            "status": "pass",
            "mismatch_count": 0,
            "snippet_host_disassembly": [{"host_instructions": [{"disasm": "a"}, {"disasm": "b"}]}],
        }
        fake_rep_b = {
            "status": "pass",
            "mismatch_count": 0,
            "snippet_host_disassembly": [{"host_instructions": [{"disasm": "a"}]}],
        }

        with (
            mock.patch("box64_oracle.ab.resolve_qemu_and_sysroot", return_value=("/fake/qemu-riscv64", "/usr/riscv64-linux-gnu")),
            mock.patch("box64_oracle.ab.probe_qemu_cpu_support", side_effect=fake_probe),
            mock.patch("box64_oracle.ab._run_single_or_batch", side_effect=[fake_rep_a, fake_rep_b]),
        ):
            res = run_ab_harness(
                cfg,
                box64_b="/fake/box64_b",
                rv64_profiles=profiles,
                asm_snippet="add rax, rbx",
            )
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["passed"], 1)
        self.assertEqual(res["skipped"], 1)
        entries = res["entries"]
        self.assertEqual(entries[0]["profile"], "vlen256_zfa")
        self.assertEqual(entries[0]["emitted_inst_delta"], -1)
        self.assertEqual(entries[1]["profile"], "vlen256_zfa_zacas")
        self.assertEqual(entries[1]["status"], "skipped")
        self.assertIn("zacas", entries[1]["skip_reason"])


class TestRv64AbEndToEnd(unittest.TestCase):
    @unittest.skipUnless(
        RV64_BOX64 and Path(RV64_BOX64).is_file() and shutil.which("qemu-riscv64"),
        "Set BOX64_RV64_BIN and install qemu-riscv64 to run RV64 A/B E2E tests",
    )
    def test_rv64_profile_matrix_and_cosim_3527(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch",
                "rv64",
                "--box64",
                RV64_BOX64,
                "--asm",
                "addps xmm0, xmm1",
                "--seed",
                "42",
                "--rv64-profiles",
                "vlen128,vlen256_zfa,vlen256_zfa_zacas",
                "--nativeflags",
                "0",
                "--compare-native",
                "--ignore-mxcsr-flags",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["mode"], "ab_harness")
        self.assertEqual(data["status"], "pass")
        self.assertGreaterEqual(data["passed"], 2)

        # Also exercise --cosim-3527 on a flag-setting instruction
        proc_3527 = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch",
                "rv64",
                "--box64",
                RV64_BOX64,
                "--asm",
                "add rax, rbx; adc rcx, rdx",
                "--seed",
                "7",
                "--rv64-profile",
                "vlen256_zfa",
                "--cosim-3527",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_3527.returncode, 0, proc_3527.stdout + proc_3527.stderr)
        d3527 = json.loads(proc_3527.stdout)
        self.assertEqual(d3527["mode"], "ab_harness")
        self.assertTrue(d3527["cosim_3527"])
        verdict = d3527["entries"][0]["cosim_3527"]["verdict"]
        self.assertIn(verdict, ("spill_nf_registers_fixed", "spill_nf_registers_bug_present"))


if __name__ == "__main__":
    unittest.main()
