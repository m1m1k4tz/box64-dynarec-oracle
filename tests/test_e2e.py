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

    @staticmethod
    def _collect_host_disasm(data: dict) -> list[str]:
        out: list[str] = []
        for inst in data.get("snippet_host_disassembly", []):
            for h in inst.get("host_instructions", []):
                if isinstance(h, dict):
                    out.append(str(h.get("disasm", "")))
                else:
                    out.append(str(h))
        return out

    @unittest.skipUnless(
        ARM64_BOX64 and Path(ARM64_BOX64).is_file() and shutil.which("qemu-aarch64"),
        "Set BOX64_ARM64_BIN and install qemu-aarch64 to run ARM64 E2E tests",
    )
    def test_arm64_strongmem_barriers_cortex_a53_vs_max(self) -> None:
        """Verify ARM64 STRONGMEM barrier emission across non-USCAT (cortex-a53) vs USCAT/LRCPC2 (max)."""
        loads_asm = "mov eax, dword ptr [rdi]; mov edx, dword ptr [rdi+8]"
        stores_asm = "mov dword ptr [rdi], 1; mov dword ptr [rdi+8], 2; mov dword ptr [rdi+16], 3"

        def run_case(cpu: str, sm: str, asm: str) -> list[str]:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--arch", "arm64",
                    "--box64", ARM64_BOX64,
                    "--qemu-cpu", cpu,
                    "--strongmem", sm,
                    "--scratch-reg", "rdi",
                    "--asm", asm,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["status"], "pass")
            return self._collect_host_disasm(data)

        # Non-USCAT/LRCPC2 (cortex-a53): SM=2 emits no read DMB, SM=3 emits DMB ISHLD before loads (#5027)
        a53_sm2_loads = run_case("cortex-a53", "2", loads_asm)
        self.assertEqual(sum("DMB ISHLD" in d for d in a53_sm2_loads), 0, a53_sm2_loads)

        a53_sm3_loads = run_case("cortex-a53", "3", loads_asm)
        self.assertGreaterEqual(sum("DMB ISHLD" in d for d in a53_sm3_loads), 2, a53_sm3_loads)

        # Non-USCAT/LRCPC2 (cortex-a53): SM=1 emits trailing DMB ISHST at block end (#4606)
        a53_sm1_stores = run_case("cortex-a53", "1", stores_asm)
        self.assertGreaterEqual(sum("DMB ISHST" in d for d in a53_sm1_stores), 2, a53_sm1_stores)

        # USCAT+LRCPC2 (max): uses hardware LDAPUR/STLUR with zero DMB barriers
        max_sm3_loads = run_case("max", "3", loads_asm)
        self.assertGreaterEqual(sum("LDAPUR" in d for d in max_sm3_loads), 2, max_sm3_loads)
        self.assertEqual(sum("DMB" in d for d in max_sm3_loads), 0, max_sm3_loads)

        max_sm1_stores = run_case("max", "1", stores_asm)
        self.assertGreaterEqual(sum("STLUR" in d for d in max_sm1_stores), 3, max_sm1_stores)
        self.assertEqual(sum("DMB" in d for d in max_sm1_stores), 0, max_sm1_stores)

        # Store 1 -> Load -> Store 2 (not last_write) -> Store 3: Load->Store2 must have DMB ISHLD
        sls_asm = (
            "mov dword ptr [rdi], eax; "
            "mov ebx, dword ptr [rdi+8]; "
            "mov dword ptr [rdi+16], ecx; "
            "mov dword ptr [rdi+24], edx"
        )
        a53_sm3_sls = run_case("cortex-a53", "3", sls_asm)
        self.assertGreaterEqual(sum("DMB ISHLD" in d for d in a53_sm3_sls), 3, a53_sm3_sls)

    @unittest.skipUnless(
        RV64_BOX64 and Path(RV64_BOX64).is_file() and shutil.which("qemu-riscv64"),
        "Set BOX64_RV64_BIN and install qemu-riscv64 to run RV64 E2E tests",
    )
    def test_rv64_strongmem_read_and_end_barriers(self) -> None:
        """Verify RV64 STRONGMEM=3 read FENCE (#5027) and STRONGMEM=1 trailing store FENCE (#4606)."""
        loads_asm = "mov eax, dword ptr [rdi]; mov edx, dword ptr [rdi+8]"
        stores_asm = "mov dword ptr [rdi], 1; mov dword ptr [rdi+8], 2; mov dword ptr [rdi+16], 3"

        def run_case(sm: str, asm: str) -> list[str]:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--arch", "rv64",
                    "--box64", RV64_BOX64,
                    "--strongmem", sm,
                    "--scratch-reg", "rdi",
                    "--asm", asm,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["status"], "pass")
            return self._collect_host_disasm(data)

        sm2_loads = run_case("2", loads_asm)
        self.assertEqual(sum("FENCE" in d for d in sm2_loads), 0, sm2_loads)

        sm3_loads = run_case("3", loads_asm)
        self.assertGreaterEqual(sum("FENCE" in d for d in sm3_loads), 2, sm3_loads)

        sm1_stores = run_case("1", stores_asm)
        self.assertGreaterEqual(sum("FENCE" in d for d in sm1_stores), 3, sm1_stores)

        sls_asm = (
            "mov dword ptr [rdi], eax; "
            "mov ebx, dword ptr [rdi+8]; "
            "mov dword ptr [rdi+16], ecx; "
            "mov dword ptr [rdi+24], edx"
        )
        sm3_sls = run_case("3", sls_asm)
        self.assertGreaterEqual(sum("FENCE" in d for d in sm3_sls), 5, sm3_sls)


if __name__ == "__main__":
    unittest.main()
