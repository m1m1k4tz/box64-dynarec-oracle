# SPDX-License-Identifier: MIT
"""Optional end-to-end tests against real cross-compiled Box64 binaries under QEMU."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "agent_verify_inst.py"
ARM64_BOX64 = os.environ.get("BOX64_ARM64_BIN")
RV64_BOX64 = os.environ.get("BOX64_RV64_BIN")


class TestEndToEnd(unittest.TestCase):
    @unittest.skipUnless(
        ARM64_BOX64 and Path(ARM64_BOX64).is_file() and shutil.which("qemu-aarch64"),
        "Set BOX64_ARM64_BIN and install qemu-aarch64 to run ARM64 E2E tests",
    )
    def test_arm64_avx_pass_and_fastround_fail(self) -> None:
        proc_ok = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch", "arm64",
                "--box64", ARM64_BOX64,
                "--asm", "vfmadd213ps ymm0, ymm1, ymm2",
                "--seed", "42",
                "--seed-avx",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
        data = json.loads(proc_ok.stdout)
        self.assertEqual(data["status"], "pass")
        self.assertEqual(data["mismatch_count"], 0)
        self.assertTrue(len(data["snippet_host_disassembly"][0]["host_instructions"]) > 0)

        proc_fail = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch", "arm64",
                "--box64", ARM64_BOX64,
                "--asm", "cvtsd2si rax, xmm0",
                "--xmm", "xmm0=0x0000000000000000_7ff8000000000000",
                "--fastround", "2",
                "--fastnan", "1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_fail.returncode, 1, proc_fail.stdout + proc_fail.stderr)
        fail_data = json.loads(proc_fail.stdout)
        self.assertEqual(fail_data["status"], "fail")
        self.assertGreaterEqual(fail_data["mismatch_count"], 1)
        self.assertIn("host_disassembly", fail_data["mismatches"][0])

    @unittest.skipUnless(
        RV64_BOX64 and Path(RV64_BOX64).is_file() and shutil.which("qemu-riscv64"),
        "Set BOX64_RV64_BIN and install qemu-riscv64 to run RV64 E2E tests",
    )
    def test_rv64_hex_bytes_pass(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch", "rv64",
                "--box64", RV64_BOX64,
                "--hex", "48 01 d8",
                "--reg", "rax=0x12345678",
                "--reg", "rbx=0x9abcdef0",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "pass")
        self.assertEqual(data["mismatch_count"], 0)
        self.assertTrue(len(data["snippet_host_disassembly"][0]["host_instructions"]) > 0)

    @unittest.skipUnless(
        ARM64_BOX64 and Path(ARM64_BOX64).is_file() and shutil.which("qemu-aarch64"),
        "Set BOX64_ARM64_BIN and install qemu-aarch64 to run ARM64 E2E tests",
    )
    def test_arm64_fp_edges_and_native_comparison(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch", "arm64",
                "--box64", ARM64_BOX64,
                "--asm", "addps xmm0, xmm1",
                "--fp-edges",
                "--fp-precision", "f32",
                "--rounding-modes",
                "--compare-native",
                "--ignore-mxcsr-flags",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["mode"], "batch")
        self.assertEqual(data["status"], "pass")
        self.assertEqual(data["total_cases"], 24)
        self.assertEqual(data["passed"], 24)

    @unittest.skipUnless(
        RV64_BOX64 and Path(RV64_BOX64).is_file() and shutil.which("qemu-riscv64"),
        "Set BOX64_RV64_BIN and install qemu-riscv64 to run RV64 E2E tests",
    )
    def test_rv64_native_x86_64_ground_truth(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch", "rv64",
                "--box64", RV64_BOX64,
                "--asm", "add rax, rbx",
                "--reg", "rax=0x7fffffffffffffff",
                "--reg", "rbx=1",
                "--compare-native",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "pass")
        self.assertEqual(data["native_comparison"]["status"], "pass")
        self.assertEqual(data["native_comparison"]["diff_count"], 0)


if __name__ == "__main__":
    unittest.main()
