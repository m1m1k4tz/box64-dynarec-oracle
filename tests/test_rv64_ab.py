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
    RV64_VLEN128_AVX_HAZARDS,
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

        v256 = resolve_rv64_profile("vlen256")
        self.assertIn("zfa=false", v256.qemu_cpu)

        v128_zvbb = resolve_rv64_profile("vlen128_zvbb")
        self.assertEqual(v128_zvbb.vlen, 128)
        self.assertIn("zvbb=true", v128_zvbb.qemu_cpu)
        self.assertIn("zvbb", v128_zvbb.extensions)

        v256_zvbb = resolve_rv64_profile("vlen256_zvbb")
        self.assertEqual(v256_zvbb.vlen, 256)
        self.assertIn("zvbb=true", v256_zvbb.qemu_cpu)

        full = resolve_rv64_profile("vlen256_full")
        self.assertIn("zicond=true", full.qemu_cpu)
        self.assertIn("zvkned=true", full.qemu_cpu)
        self.assertIn("zvbc=true", full.qemu_cpu)
        self.assertIn("zvfh=true", full.qemu_cpu)

        thead = resolve_rv64_profile("xtheadvector")
        self.assertIn("xtheadvector=true", thead.qemu_cpu)
        self.assertIn("xtheadvector", thead.extensions)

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

    def test_vlen128_avx_hazard_suite_definitions(self) -> None:
        names = [c.name for c in RV64_VLEN128_AVX_HAZARDS]
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(names), 12)
        for required in (
            "vunpckhps_128",
            "vpunpckhbw_128",
            "vpunpckhwd_128",
            "vpunpckhdq_128",
            "vpackuswb_128",
            "vpackusdw_128",
            "vhaddps_128",
            "vhsubps_128",
            "vphminposuw_128",
            "vmpsadbw_128",
            "vfmadd231ps_128",
            "vdppd_128",
        ):
            self.assertIn(required, names)
        for case in RV64_VLEN128_AVX_HAZARDS:
            self.assertTrue(case.asm.strip())
            self.assertTrue(case.hazard.strip())
            self.assertIn("ymm0", case.ymms)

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

    def test_ab_harness_codegen_deltas_and_build_once_cache(self) -> None:
        cfg = RunConfig(arch="rv64", box64_bin="/fake/box64_a", qemu_bin="/fake/qemu-riscv64")
        profiles = parse_rv64_profiles_spec("vlen128,vlen256")

        def fake_run(run_cfg: RunConfig, **kwargs):
            # Verify ELF was prebuilt once and reused across profiles and A/B binaries.
            self.assertIsNotNone(kwargs.get("prebuilt_single"))
            if run_cfg.box64_bin == "/fake/box64_a":
                return {
                    "status": "pass",
                    "mismatch_count": 0,
                    "snippet_host_disassembly": [{"host_instructions": [{"disasm": "a"}] * 6}],
                    "codegen_metrics": {
                        "host_inst_count": 6,
                        "vsetvli_count": 2,
                        "rvv_inst_count": 4,
                        "branch_count": 1,
                        "fence_count": 1,
                        "mem_op_count": 2,
                        "snippet_native_bytes": 24,
                        "native_bytes": 120,
                        "table64_bytes": 16,
                        "callrets_bytes": 0,
                    },
                }
            return {
                "status": "pass",
                "mismatch_count": 0,
                "snippet_host_disassembly": [{"host_instructions": [{"disasm": "a"}] * 4}],
                "codegen_metrics": {
                    "host_inst_count": 4,
                    "vsetvli_count": 1,
                    "rvv_inst_count": 3,
                    "branch_count": 0,
                    "fence_count": 1,
                    "mem_op_count": 2,
                    "snippet_native_bytes": 16,
                    "native_bytes": 96,
                    "table64_bytes": 8,
                    "callrets_bytes": 0,
                },
            }

        with (
            mock.patch("box64_oracle.ab.resolve_qemu_and_sysroot", return_value=("/fake/qemu-riscv64", None)),
            mock.patch("box64_oracle.ab.probe_qemu_cpu_support", return_value=(True, None)),
            mock.patch("box64_oracle.ab.build_test_elf", wraps=__import__("box64_oracle.assembler", fromlist=["build_test_elf"]).build_test_elf) as mock_build,
            mock.patch("box64_oracle.ab._run_single_or_batch", side_effect=fake_run),
        ):
            res = run_ab_harness(
                cfg,
                box64_b="/fake/box64_b",
                rv64_profiles=profiles,
                asm_snippet="add rax, rbx",
                jobs=2,
            )

        self.assertEqual(mock_build.call_count, 1)
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["passed"], 2)
        entries = res["entries"]
        self.assertEqual([e["profile"] for e in entries], ["vlen128", "vlen256"])
        for entry in entries:
            self.assertEqual(entry["emitted_inst_delta"], -2)
            self.assertEqual(entry["a_codegen_metrics"]["vsetvli_count"], 2)
            self.assertEqual(entry["b_codegen_metrics"]["vsetvli_count"], 1)
            self.assertEqual(
                entry["codegen_deltas"],
                {
                    "host_inst_count": -2,
                    "vsetvli_count": -1,
                    "rvv_inst_count": -1,
                    "branch_count": -1,
                    "fence_count": 0,
                    "mem_op_count": 0,
                    "snippet_native_bytes": -8,
                    "native_bytes": -24,
                    "table64_bytes": -8,
                    "callrets_bytes": 0,
                },
            )


def _extract_host_ops(report: dict) -> set[str]:
    """Extract emitted RV64 mnemonic tokens from a single-run or batch report."""
    ops: set[str] = set()
    for inst in report.get("snippet_host_disassembly") or []:
        for hi in inst.get("host_instructions") or []:
            disasm = str(hi.get("disasm", "")).strip()
            if disasm:
                ops.add(disasm.split()[0])
    return ops


def _has_qemu_riscv64() -> bool:
    return bool(shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static"))


@unittest.skipUnless(
    bool(RV64_BOX64) and Path(RV64_BOX64 or "").is_file() and _has_qemu_riscv64(),
    "Set BOX64_RV64_BIN and install qemu-riscv64 to run RV64 A/B E2E tests",
)
class TestRv64AbEndToEnd(unittest.TestCase):
    def _run_oracle(self, *extra_args: str) -> tuple[int, dict]:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--arch",
                "rv64",
                "--box64",
                RV64_BOX64,
                "--compact",
                *extra_args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertTrue(proc.stdout.strip(), proc.stderr)
        return proc.returncode, json.loads(proc.stdout)

    def test_rv64_profile_matrix_and_cosim_3527(self) -> None:
        rc, data = self._run_oracle(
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
        )
        self.assertEqual(rc, 0, data)
        self.assertEqual(data["mode"], "ab_harness")
        self.assertEqual(data["status"], "pass")
        self.assertGreaterEqual(data["passed"], 2)

        rc_3527, d3527 = self._run_oracle(
            "--asm",
            "add rax, rbx; adc rcx, rdx",
            "--seed",
            "7",
            "--rv64-profile",
            "vlen256_zfa",
            "--cosim-3527",
        )
        self.assertEqual(rc_3527, 0, d3527)
        self.assertEqual(d3527["mode"], "ab_harness")
        self.assertTrue(d3527["cosim_3527"])
        verdict = d3527["entries"][0]["cosim_3527"]["verdict"]
        self.assertIn(verdict, ("spill_nf_registers_fixed", "spill_nf_registers_bug_present"))

    def test_rv64_rvv_avx2_fma_sweep(self) -> None:
        """RVV 256-bit AVX2/FMA sweep across scalar, vlen128, vlen256 with RVV op assertions."""
        # (asm, expected_vlen256_ops, requires_vlen256_for_dynarec)
        cases = [
            ("vfmadd213ps ymm0, ymm1, ymm2", {"VSETVLI", "VFMADD.VV"}, True),
            ("vpshufb ymm0, ymm1, ymm2", {"VSETVLI", "VRGATHER.VV"}, False),
            ("vperm2i128 ymm0, ymm1, ymm2, 0x21", {"VSETVLI", "VSLIDEDOWN.VI"}, False),
        ]
        for asm, expected_rvv_ops, requires_vlen256 in cases:
            with self.subTest(asm=asm):
                rc, data = self._run_oracle(
                    "--asm",
                    asm,
                    "--seeds",
                    "5",
                    "--seed-avx",
                    "--rv64-profiles",
                    "scalar,vlen128,vlen256",
                    "--nativeflags",
                    "0",
                    "--compare-native",
                    "--ignore-mxcsr-flags",
                )
                by_prof = {e["profile"]: e for e in data["entries"]}
                self.assertEqual(by_prof["vlen256"]["status"], "pass", by_prof["vlen256"])
                v256_ops = _extract_host_ops(by_prof["vlen256"]["a_report"])
                for op in expected_rvv_ops:
                    self.assertIn(op, v256_ops, f"Expected {op} in vlen256 ops for {asm}: {sorted(v256_ops)}")

                for prof in ("scalar", "vlen128"):
                    rep = by_prof[prof]["a_report"]
                    self.assertEqual(rep["native_failures"], 0, rep)
                    if not requires_vlen256:
                        self.assertEqual(by_prof[prof]["status"], "pass", by_prof[prof])
                    else:
                        # On VLEN<256 / scalar, Box64 RV64 falls back to interpreter for YMM FMA
                        # while still matching native x86_64 bit-for-bit across all 5 seeds.
                        self.assertEqual(rep["dynarec_failures"], 0, rep)
                        for case_row in rep["cases"]:
                            self.assertEqual(case_row["native_status"], "pass")
                            self.assertEqual(case_row["native_diff_count"], 0)
                if not requires_vlen256:
                    self.assertEqual(rc, 0, data)

    def test_rv64_zfa_fp_edges_and_rounding_modes(self) -> None:
        """Zfa IEEE-754 rounding & NaN/Inf edge-case matrix comparing vlen256 vs vlen256_zfa."""
        # (asm, fp_precision, expect_zfa_smaller, extra_flags)
        zfa_cases = [
            ("roundss xmm0, xmm1, 0", "f32", True, ()),
            ("roundsd xmm0, xmm1, 0", "f64", True, ()),
            ("roundps xmm0, xmm1, 0", "f32", False, ()),
            ("minss xmm0, xmm1", "f32", False, ()),
            ("maxsd xmm0, xmm1", "f64", False, ()),
            ("cvttsd2si rax, xmm0", "f64", False, ("--no-dynarec-test", "--fastround", "0")),
        ]
        for asm, prec, expect_zfa_smaller, extra in zfa_cases:
            with self.subTest(asm=asm):
                rc, data = self._run_oracle(
                    "--asm",
                    asm,
                    "--fp-edges",
                    "--fp-precision",
                    prec,
                    "--rounding-modes",
                    "--rv64-profiles",
                    "vlen256,vlen256_zfa",
                    "--nativeflags",
                    "0",
                    "--compare-native",
                    "--ignore-mxcsr-flags",
                    *extra,
                )
                self.assertEqual(rc, 0, data)
                self.assertEqual(data["status"], "pass")
                by_prof = {e["profile"]: e for e in data["entries"]}
                self.assertEqual(by_prof["vlen256"]["status"], "pass")
                self.assertEqual(by_prof["vlen256_zfa"]["status"], "pass")
                if expect_zfa_smaller:
                    self.assertIsNotNone(by_prof["vlen256_zfa"]["a_host_inst_count"])
                    self.assertIsNotNone(by_prof["vlen256"]["a_host_inst_count"])
                    self.assertLess(
                        by_prof["vlen256_zfa"]["a_host_inst_count"],
                        by_prof["vlen256"]["a_host_inst_count"],
                        f"Expected Zfa FROUND emission to reduce host instructions for {asm}",
                    )

    def test_rv64_cosim_3527_nativeflags_chain(self) -> None:
        """Multi-instruction nativeflags producer/consumer chain under --cosim-3527."""
        rc, data = self._run_oracle(
            "--asm",
            "cmp rax, rbx; sub rcx, rdx; setg r8b; cmovl r9, r10; sbb r11, r12",
            "--seed",
            "7",
            "--rv64-profile",
            "vlen256_zfa",
            "--cosim-3527",
        )
        self.assertEqual(rc, 0, data)
        cosim = data["entries"][0]["cosim_3527"]
        self.assertIn(
            cosim["verdict"],
            ("spill_nf_registers_fixed", "spill_nf_registers_bug_present"),
        )
        self.assertEqual(cosim["nf0_dynarec_test"]["status"], "pass")
        self.assertEqual(cosim["nf1_native_compare"]["status"], "pass")

    def test_rv64_bitmanip_zicond_zvkned_disassembly(self) -> None:
        """Bitmanip (Zba/Zbb/Zbc/Zbs), Zicond, and Zvkned (AES) native equivalence + op assertions."""
        cases = [
            ("popcnt rax, rbx", {"CPOP"}),
            ("tzcnt rax, rbx", {"CTZ"}),
            ("lzcnt rax, rbx", {"CLZ"}),
            ("bswap rax", {"REV8"}),
            ("cmp rcx, rdx; cmovne rax, rbx", {"CZERO.EQZ", "CZERO.NEZ"}),
            ("aesenc xmm0, xmm1", {"VAESEM.VV"}),
            ("vaesenc xmm0, xmm1, xmm2", {"VAESEM.VV"}),
        ]
        for asm, expected_ops in cases:
            with self.subTest(asm=asm):
                rc, data = self._run_oracle(
                    "--asm",
                    asm,
                    "--seed",
                    "13",
                    "--rv64-profile",
                    "vlen256_full",
                    "--nativeflags",
                    "0",
                    "--compare-native",
                )
                self.assertEqual(rc, 0, data)
                self.assertEqual(data["status"], "pass")
                self.assertEqual(data["native_comparison"]["status"], "pass")
                ops = _extract_host_ops(data)
                for op in expected_ops:
                    self.assertIn(op, ops, f"Expected {op} in vlen256_full ops for {asm}: {sorted(ops)}")

    def test_rv64_lock_atomics_zacas_and_strongmem(self) -> None:
        """LOCK atomics across vlen256_zfa vs vlen256_zfa_zacas and --strongmem 0/1/2."""
        atomic_cases = [
            "lock cmpxchg qword ptr [rdi], rbx",
            "lock xadd qword ptr [rdi], rax",
            "lock cmpxchg16b xmmword ptr [rdi]",
        ]
        for asm in atomic_cases:
            with self.subTest(asm=asm):
                rc, data = self._run_oracle(
                    "--asm",
                    asm,
                    "--scratch-reg",
                    "rdi",
                    "--seed",
                    "11",
                    "--rv64-profiles",
                    "vlen256_zfa,vlen256_zfa_zacas",
                    "--nativeflags",
                    "0",
                    "--compare-native",
                )
                self.assertEqual(rc, 0, data)
                self.assertEqual(data["status"], "pass")
                by_prof = {e["profile"]: e for e in data["entries"]}
                self.assertEqual(by_prof["vlen256_zfa"]["status"], "pass")
                self.assertIn(by_prof["vlen256_zfa_zacas"]["status"], ("pass", "skipped"))

        for sm in ("0", "1", "2"):
            with self.subTest(strongmem=sm):
                rc, data = self._run_oracle(
                    "--asm",
                    "lock cmpxchg qword ptr [rdi], rbx",
                    "--scratch-reg",
                    "rdi",
                    "--seed",
                    "11",
                    "--rv64-profile",
                    "vlen256_zfa",
                    "--strongmem",
                    sm,
                    "--nativeflags",
                    "0",
                    "--compare-native",
                )
                self.assertEqual(rc, 0, data)
                self.assertEqual(data["status"], "pass")

    def test_rv64_fastround_negative_regression(self) -> None:
        """Intentional failure regression test on RV64 (cvtsd2si on qNaN with fastround=2)."""
        rc, data = self._run_oracle(
            "--asm",
            "cvtsd2si rax, xmm0",
            "--xmm",
            "xmm0=0x0000000000000000_7ff8000000000000",
            "--fastround",
            "2",
            "--fastnan",
            "1",
            "--nativeflags",
            "0",
            "--rv64-profile",
            "vlen256_zfa",
        )
        self.assertEqual(rc, 1, data)
        self.assertEqual(data["status"], "fail")
        self.assertGreaterEqual(data["mismatch_count"], 1)
        mm0 = data["mismatches"][0]
        self.assertIn("host_disassembly", mm0)
        self.assertGreater(len(mm0["host_disassembly"]["host_instructions"]), 0)

    def test_rv64_m32_box32_x87_and_flags(self) -> None:
        """Live 32-bit Box32 (--m32) verification on RV64 with [BOX32] dump parsing."""
        rc, data = self._run_oracle(
            "--m32",
            "--asm",
            "fld1; fldpi; faddp st(1), st(0); fstp dword ptr [esp-4]",
            "--nativeflags",
            "0",
            "--rv64-profile",
            "vlen256_zfa",
        )
        self.assertEqual(rc, 0, data)
        self.assertEqual(data["status"], "pass")
        self.assertTrue(data["initial_state"]["m32"])
        self.assertGreater(len(data["snippet_host_disassembly"]), 0)

    def test_rv64_m32_box32_compare_native(self) -> None:
        """Live 32-bit Box32 (--m32 --compare-native) snapshot comparison against native i386."""
        rc, data = self._run_oracle(
            "--m32",
            "--asm",
            "add eax, ebx; addps xmm0, xmm1",
            "--reg",
            "eax=0x1000",
            "--reg",
            "ebx=0x234",
            "--xmm",
            "xmm0=0x3f8000003f800000_3f8000003f800000",
            "--xmm",
            "xmm1=0x4000000040000000_4000000040000000",
            "--nativeflags",
            "0",
            "--compare-native",
            "--ignore-mxcsr-flags",
            "--rv64-profile",
            "vlen256_zfa",
        )
        self.assertEqual(rc, 0, data)
        self.assertEqual(data["status"], "pass")
        self.assertTrue(data["initial_state"]["m32"])
        self.assertEqual(data["native_comparison"]["status"], "pass")

    def test_rv64_vlen128_avx_hazards_baseline_vlen256_zvbb(self) -> None:
        """Verify all 12 curated VEX.128 VLEN=128 hazard cases pass on vlen256_zvbb vs native x86_64."""
        for case in RV64_VLEN128_AVX_HAZARDS:
            args = [
                "--asm",
                case.asm,
                "--nativeflags",
                "0",
                "--compare-native",
                "--ignore-mxcsr-flags",
                "--rv64-profile",
                "vlen256_zvbb",
            ]
            if case.requires_fastnan:
                # BOX64_DYNAREC_TEST forces FASTNAN=0 in Box64; use --no-dynarec-test
                # with --compare-native so the FASTNAN=1 RVV vector emitter executes.
                args.extend(["--fastnan", "1", "--no-dynarec-test"])
            for reg_name, (q0, q1, q2, q3) in case.ymms.items():
                args.extend(["--ymm", f"{reg_name}=0x{q3:016x}_{q2:016x}_{q1:016x}_{q0:016x}"])
            with self.subTest(case=case.name):
                rc, data = self._run_oracle(*args)
                self.assertEqual(rc, 0, data)
                self.assertEqual(data["status"], "pass", data)
                self.assertEqual(data["native_comparison"]["status"], "pass", data)
                metrics = data.get("codegen_metrics") or {}
                self.assertGreater(metrics.get("rvv_inst_count", 0), 0, data)


if __name__ == "__main__":
    unittest.main()
