# SPDX-License-Identifier: MIT
"""Unit tests for binary state snapshots, native diffing, and batch case generation."""

from __future__ import annotations

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from box64_oracle.assembler import build_test_elf
from box64_oracle.batch import (
    MXCSR_ROUNDING_MODES,
    build_batch_cases,
    parse_seeds_spec,
)
from box64_oracle.state import (
    META_HAS_SCRATCH,
    META_HAS_YMM,
    OFFSET_GPRS,
    OFFSET_META,
    OFFSET_MXCSR,
    OFFSET_RFLAGS,
    OFFSET_SCRATCH,
    OFFSET_VECS,
    SNAPSHOT_SIZE,
    check_native_x86_64_support,
    diff_states,
    parse_state_snapshot,
)


def _make_raw_snapshot(
    *,
    rax: int = 0,
    rflags: int = 0x202,
    mxcsr: int = 0x1F80,
    has_ymm: bool = False,
    has_scratch: bool = False,
    vec0: tuple[int, int, int, int] = (0, 0, 0, 0),
    scratch: bytes = b"\x00" * 64,
) -> bytes:
    buf = bytearray(SNAPSHOT_SIZE)
    struct.pack_into("<Q", buf, OFFSET_GPRS, rax)
    struct.pack_into("<Q", buf, OFFSET_RFLAGS, rflags)
    meta = (META_HAS_YMM if has_ymm else 0) | (META_HAS_SCRATCH if has_scratch else 0)
    struct.pack_into("<II", buf, OFFSET_MXCSR, mxcsr, meta)
    struct.pack_into("<4Q", buf, OFFSET_VECS, *vec0)
    buf[OFFSET_SCRATCH : OFFSET_SCRATCH + 64] = scratch
    return bytes(buf)


class TestStateAndBatch(unittest.TestCase):
    def test_parse_and_diff_state_snapshots(self) -> None:
        exp = parse_state_snapshot(
            _make_raw_snapshot(
                rax=0x1111,
                rflags=0x246,  # ZF=1, PF=1
                mxcsr=0x1FA0,  # PE=1 sticky flag
                has_ymm=True,
                has_scratch=True,
                vec0=(1, 2, 3, 4),
                scratch=b"\xaa" * 64,
            )
        )
        act = parse_state_snapshot(
            _make_raw_snapshot(
                rax=0x2222,
                rflags=0x203,  # CF=1
                mxcsr=0x1F80,
                has_ymm=True,
                has_scratch=True,
                vec0=(1, 2, 3, 5),
                scratch=b"\xbb" * 64,
            )
        )

        diffs = diff_states(exp, act, compare_scratch=True, check_flags=True)
        regs = {d["register"]: d for d in diffs}
        self.assertEqual(set(regs.keys()), {"RAX", "RFLAGS", "MXCSR", "YMM[00]", "SCRATCH_MEM"})
        self.assertEqual(
            regs["RFLAGS"]["eflags_diff"],
            {
                "CF": {"expected": 0, "actual": 1},
                "PF": {"expected": 1, "actual": 0},
                "ZF": {"expected": 1, "actual": 0},
            },
        )

        # Masking MXCSR sticky exception bits should suppress the 0x1fa0 vs 0x1f80 diff
        diffs_masked = diff_states(
            exp, act, compare_scratch=False, check_flags=True, ignore_mxcsr_flags=True
        )
        self.assertNotIn("MXCSR", {d["register"] for d in diffs_masked})

    def test_parse_seeds_spec(self) -> None:
        self.assertEqual(parse_seeds_spec("4"), [0, 1, 2, 3])
        self.assertEqual(parse_seeds_spec("1,7,42"), [1, 7, 42])
        self.assertEqual(parse_seeds_spec("10..12"), [10, 11, 12])
        self.assertEqual(parse_seeds_spec("1,5..7"), [1, 5, 6, 7])
        with self.assertRaises(ValueError):
            parse_seeds_spec("0")
        with self.assertRaises(ValueError):
            parse_seeds_spec("5..2")

    def test_build_batch_cases_combinations(self) -> None:
        cases = build_batch_cases(
            seeds=[1, 2],
            fp_edges=True,
            fp_precision="f32",
            rounding_modes=True,
            seed_avx=True,
        )
        # (2 seeds + 6 f32 FP edge presets) * 4 MXCSR rounding modes = 32
        self.assertEqual(len(cases), (2 + 6) * len(MXCSR_ROUNDING_MODES))
        self.assertTrue(all(len(c.ymms) > 0 for c in cases))
        self.assertEqual(
            {c.mxcsr for c in cases},
            {val for _name, val in MXCSR_ROUNDING_MODES},
        )

    def test_native_elf_state_capture_on_x86_64_host(self) -> None:
        ok, reason = check_native_x86_64_support(require_avx=False)
        if not ok:
            self.skipTest(reason or "Not an x86_64 host")

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            built = build_test_elf(
                work,
                asm="add rax, rbx; mov qword ptr [rdi], rax",
                gprs={"rax": 0x7FFFFFFFFFFFFFFF, "rbx": 1},
                scratch_reg="rdi",
                capture_state=True,
                capture_avx=False,
            )
            snap_path = work / "native.bin"
            proc = subprocess.run([str(built.elf_path), str(snap_path)], check=False)
            self.assertEqual(proc.returncode, 0)
            self.assertTrue(snap_path.is_file())

            st = parse_state_snapshot(snap_path.read_bytes())
            self.assertEqual(st.gprs["rax"], 0x8000000000000000)
            # OF (bit 11) and SF (bit 7) must be set on 0x7fff... + 1
            self.assertEqual((st.rflags >> 11) & 1, 1)
            self.assertEqual((st.rflags >> 7) & 1, 1)
            self.assertEqual(struct.unpack_from("<Q", st.scratch, 0)[0], 0x8000000000000000)


if __name__ == "__main__":
    unittest.main()
