# box64-dynarec-oracle

A single-command differential test oracle for [Box64](https://github.com/ptitSeb/box64)'s DynaRec backends (**ARM64**, **RV64**, **LA64**, **PPC64LE**, or native).

Given an x86_64 assembly snippet or raw machine-code hex bytes, `agent_verify_inst.py`:

1. **Assembles a minimal static x86_64 ELF** with optional deterministic GPR / XMM / YMM / MXCSR seeding and a 4 KB scratch memory buffer (`--scratch-reg`).
2. **Materializes `RFLAGS`** right after the instruction under test (`pushfq; pop r15`, enabled by default) plus a trailing `nop` inside the test window—working around the fact that Box64's `x64test_check()` skips volatile `eflags` unless materialized into a GPR and only checks instruction `N` when stepping instruction `N+1`.
3. **Executes under Box64 (+ QEMU-user)** with `BOX64_DYNAREC_TEST=<start>-<end>` and `BOX64_DYNAREC_DUMP=1`.
4. **Outputs a clean JSON pass/fail report** joining every register, XMM/YMM, x87/MMX, MXCSR, EFLAGS, or memory mismatch directly to the exact emitted host disassembly (ARM64/RV64/LA64/PPC64LE).

Zero third-party Python dependencies (Python 3.10+ stdlib only).

## Requirements

- Linux host with GNU binutils (`as`, `ld`, `nm`, `objdump`)
- A compiled `box64` binary for your target architecture
- `qemu-user` (`qemu-aarch64`, `qemu-riscv64`, `qemu-loongarch64`, or `qemu-ppc64le`) + target sysroot when running cross-compiled Box64 binaries on an `x86_64` host (or pass `--no-qemu` / `--arch native` on native hardware)

## Quick Start

Run directly from the repository:

```bash
# Verify an AVX FMA instruction on ARM64 with deterministic 256-bit YMM seeding
./scripts/agent_verify_inst.py \
  --arch arm64 \
  --box64 /path/to/arm64/box64 \
  --asm "vfmadd213ps ymm0, ymm1, ymm2" \
  --seed 42 --seed-avx

# Verify raw x86_64 hex bytes on RV64 with explicit GPR inputs
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/rv64/box64 \
  --hex "48 01 d8" \
  --reg rax=0x12345678 --reg rbx=0x9abcdef0

# Verify memory operands using a 4 KB scratch buffer pointed to by rdi
./scripts/agent_verify_inst.py \
  --arch arm64 \
  --box64 /path/to/arm64/box64 \
  --asm "mov qword ptr [rdi], rax; add qword ptr [rdi], rbx; mov rcx, qword ptr [rdi]" \
  --scratch-reg rdi --seed 7

# Compare Box64 directly against native x86_64 silicon (catches shared Interpreter+DynaRec bugs)
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/rv64/box64 \
  --asm "add rax, rbx" \
  --reg rax=0x7fffffffffffffff --reg rbx=1 \
  --compare-native

# Multi-seed + IEEE-754 FP edge-case + all 4 MXCSR rounding modes batch sweep
./scripts/agent_verify_inst.py \
  --arch arm64 \
  --box64 /path/to/arm64/box64 \
  --asm "addps xmm0, xmm1" \
  --fp-edges --fp-precision f32 --rounding-modes \
  --compare-native --ignore-mxcsr-flags

# Multi-seed AVX2/FMA sweep (auto-enables 256-bit YMM seeding & capture)
./scripts/agent_verify_inst.py \
  --arch arm64 \
  --box64 /path/to/arm64/box64 \
  --asm "vfmadd213ps ymm0, ymm1, ymm2" \
  --seeds 5 --compare-native --ignore-mxcsr-flags
```

### Batch Sweep & Native Ground-Truth Flags

| Flag | Description |
|---|---|
| `--compare-native` | Runs the exact same ELF natively on an `x86_64` host and diffs final GPRs, `RFLAGS`, `MXCSR`, `XMM0`–`XMM15` (or `YMM0`–`YMM15`), and the 64-byte scratch window against Box64. |
| `--capture-avx` | Force full 256-bit `YMM` snapshot capture in `--compare-native` (auto-enabled when `ymm*` or `--seed-avx` is used). |
| `--ignore-mxcsr-flags` | Mask `MXCSR` sticky exception bits (`0`–`5`: `IE/DE/ZE/OE/UE/PE`) during `--compare-native` while still verifying rounding/control bits and exact register values. |
| `--seeds SPEC` | Batch-run multiple deterministic PRNG seeds (`5` → `0..4`, `1,7,42`, or `10..15`). |
| `--fp-edges` | Sweep curated IEEE-754 edge sets (`±0.0`, normals, subnormals, `FLT/DBL_MAX`, `±Inf`, `qNaN`/`sNaN`/payload NaN, and `±2^31`/`±2^63` integer conversion bounds). |
| `--fp-precision {f32,f64,both}` | Select single-precision, double-precision, or both FP edge sets (default: `both`). |
| `--rounding-modes` | Cross-product each case with all 4 IEEE-754 MXCSR rounding modes (`RNE=0x1f80`, `RDN=0x3f80`, `RUP=0x5f80`, `RTZ=0x7f80`). |
| `--fail-fast` | Stop a batch sweep on the first failing or errored case. |

## RV64 A/B Harness, `#3527` Cosim & Opcode-Gap Fuzzer

Test RV64 extension combinations (`VLEN=128/256`, `Zba/Zbb/Zbc/Zbs`, `Zfa`, `Zicond`, `Zvkned`, `Zacas`), compare candidate builds A vs B, isolate `#3527` (`SPILL_NF_REGISTERS`), and fuzz all RV64 opcode gaps from `box64-opcode-matrix` under `qemu-riscv64`:

```bash
# List named RV64 CPU profiles and probe local qemu-riscv64 support
./scripts/agent_verify_inst.py --list-rv64-profiles

# Sweep multiple RV64 CPU profiles on a single instruction (gracefully skips unsupported QEMU extensions)
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/rv64/box64 \
  --rv64-profiles scalar,vlen128,vlen256,vlen256_zfa \
  --asm "roundsd xmm0, xmm1, 0" \
  --fp-edges --fp-precision f64 --compare-native --ignore-mxcsr-flags

# A/B compare two Box64 binaries (diffing final state + host RV64 disassembly)
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/baseline/box64 \
  --box64-b /path/to/candidate/box64 \
  --rv64-profile vlen256_zfa \
  --asm "vfmadd213ps ymm0, ymm1, ymm2" \
  --seeds 5 --compare-native --ignore-mxcsr-flags

# Mask a host extension via BOX64_DYNAREC_NOHOSTEXT (e.g. isolate Zfa codegen)
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/rv64/box64 \
  --rv64-profile vlen256_zfa \
  --nohostext zfa \
  --asm "roundsd xmm0, xmm1, 0" \
  --compare-native --ignore-mxcsr-flags

# 3-way #3527 (SPILL_NF_REGISTERS) cosim probe:
# compares NATIVEFLAGS=0 + DYNAREC_TEST, NATIVEFLAGS=1 + DYNAREC_TEST, and NATIVEFLAGS=1 vs native x86_64
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/rv64/box64 \
  --rv64-profile vlen256_zfa \
  --cosim-3527 --compare-native \
  --asm "cmp rax, rbx; jl 1f; mov rcx, 1; 1: nop" \
  --reg rax=0xfffffffffffffffb --reg rbx=10

# Fuzz RV64 opcode gaps from box64-opcode-matrix (optionally filtered by prefix/limit)
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/rv64/box64 \
  --rv64-profile vlen256_zfa \
  --fuzz-gaps-from /path/to/box64 \
  --gap-prefix VEX_0x66_0x0F_0x38 \
  --compare-native --ignore-mxcsr-flags

# Track newly implemented DynaRec ops across A vs B using a precomputed gaps JSON
./scripts/agent_verify_inst.py \
  --arch rv64 \
  --box64 /path/to/baseline/box64 \
  --box64-b /path/to/candidate/box64 \
  --rv64-profile vlen256_zfa \
  --gaps-json /tmp/rv64_gaps.json \
  --compare-native --ignore-mxcsr-flags
```

| Flag | Description |
|---|---|
| `--list-rv64-profiles` | Print all named RV64 QEMU CPU profiles and probe whether local `qemu-riscv64` supports each extension. |
| `--rv64-profile NAME` | Select a single RV64 profile (e.g. `scalar`, `bitmanip`, `vlen128`, `vlen256`, `vlen128_zfa`, `vlen256_zfa`, `vlen256_full`, `vlen256_zfa_zacas`). |
| `--rv64-profiles SPEC` | Sweep multiple profiles (`default`, `all`, or comma-separated names) in A/B harness mode. |
| `--box64-b PATH` | Second Box64 binary for A/B comparison against `--box64` (works in single, batch, and gap-fuzzer modes). |
| `--nativeflags {0,1}` | Set `BOX64_DYNAREC_NATIVEFLAGS` (`0` works around `#3527` under `BOX64_DYNAREC_TEST` on RV64/LA64). |
| `--nohostext LIST` | Set `BOX64_DYNAREC_NOHOSTEXT` (e.g. `zfa`, `v`) to mask host extensions at runtime. |
| `--no-dynarec-test` | Disable `BOX64_DYNAREC_TEST` (pair with `--compare-native` to test `NATIVEFLAGS=1` directly). |
| `--cosim-3527` | Run the 3-way `#3527` (`SPILL_NF_REGISTERS`) cosimulation probe. |
| `--fuzz-gaps-from REPO` / `--gaps-json PATH` | Fuzz synthesizable user-mode gaps from `box64-opcode-matrix` (skips privileged/32-bit-only ops, marks `VRSQRTSS`/`VRCPSS` as `approx_native`, tracks `newly_emitted_pass_in_b` in A/B mode). |
| `--gap-prefix PREFIX` / `--gap-limit N` | Filter gap fuzzing to a specific opcode prefix or maximum count. |

Or install as a CLI package:

```bash
pip install -e .
agent-verify-inst --help
# or: box64-oracle --help
```

## Exit Codes

| Exit Code | `status` | Meaning |
|---|---|---|
| `0` | `"pass"` | DynaRec and Interpreter matched across the test window |
| `1` | `"fail"` | One or more register, EFLAGS, MXCSR, or memory mismatches detected |
| `2` | `"error"` | Assembly error, missing binary/QEMU, timeout, non-zero Box64 exit, or no DynaRec emission captured |

## Example JSON Output (Mismatch)

```json
{
  "status": "fail",
  "arch": "arm64",
  "exit_code": 0,
  "error": null,
  "test_range": "0x40100e-0x401017",
  "x64_disassembly": [
    "40100e:\tf2 48 0f 2d c0       \tcvtsd2si rax,xmm0"
  ],
  "mismatch_count": 1,
  "mismatches": [
    {
      "mode": "x64",
      "x64_addr": "0x40100e",
      "x64_context": "f2 48 0f 2d c0 9c 41 5f",
      "is_eflags_capture": false,
      "register_diffs": [
        {
          "register": "MXCSR",
          "expected": "1f81",
          "actual": "1f80"
        }
      ],
      "memory_diffs": [],
      "host_disassembly": {
        "x64_addr": "0x40100e",
        "native_addr": "0x4000015f609c",
        "x64_bytes": "F2 48 0F 2D C0",
        "x64_decode": "CVTSD2SI Gd, Ex",
        "emitted_count": 48,
        "inst_index": 3,
        "host_instructions": [
          { "encoding": "1e69c018", "disasm": "18C0691E ???" },
          { "encoding": "9e78030a", "disasm": "FCVTZS xRAX, D24" }
        ]
      }
    }
  ]
}
```

When an EFLAGS mismatch is caught via the materialized `pushfq; pop <flags-reg>` capture, the mismatch entry sets `"is_eflags_capture": true`, decodes individual differing flag bits (`CF`, `PF`, `AF`, `ZF`, `SF`, `TF`, `IF`, `DF`, `OF`) under `eflags_diff`, and attaches `snippet_host_disassembly` for the tested instructions.

## Use Cases for Maintainers

### General
- **Turn any bug report into a deterministic minimal reproducer**: Copy the faulting instruction bytes from a user's `BOX64_SHOWSEGV=1` log into `--hex "..."` (or `--asm "..."`) with `--seed` or explicit `--reg`/`--xmm`/`--ymm` values to reproduce a mismatch in seconds without needing the full game or binary.
- **Catch bugs shared by both Interpreter and DynaRec**: `BOX64_DYNAREC_TEST` only catches *differences* between Box64's Interpreter and DynaRec. Adding `--compare-native` on an `x86_64` host checks both against real silicon across GPRs, `RFLAGS`, `MXCSR`, `XMM`/`YMM`, and scratch memory.
- **Verify IEEE-754 corner cases during PR review**: Combine `--fp-edges --fp-precision {f32,f64,both} --rounding-modes` to sweep `±0`, subnormals, `±Inf`, `qNaN`/`sNaN`, and int-conversion bounds across all four MXCSR rounding modes before merging floating-point or SIMD changes.
- **Review PRs with side-by-side host disassembly diffs**: Pass `--box64 <base> --box64-b <pr>` to confirm both state equivalence and the exact emitted host instructions (ARM64/RV64/LA64/PPC64LE) that changed in a PR.

### RISC-V (RV64) Specific
- **Develop and review RV64 DynaRec changes without hardware**: Run `RV64` builds under `qemu-riscv64` with `--arch rv64 --rv64-profile ...` to verify RVV, Zba/Zbb/Zbc/Zbs, Zfa, Zicond, Zvkned, and `LOCK` atomics deterministically from an `x86_64` workstation or CI runner.
- **Verify `Zfa` and `VLEN` fallback paths**: Use `--rv64-profiles scalar,vlen128,vlen256,vlen256_zfa` or `--nohostext zfa` to ensure that disabling `Zfa` or running on `VLEN=128` vs. `VLEN=256` produces identical results and exercises the intended fallback codegen.
- **Validate `LOCK` atomics and `STRONGMEM` ordering**: Test `lock cmpxchg`, `lock xadd`, and `lock cmpxchg16b` with `--scratch-reg rdi --strongmem 0/1/2` (and `vlen256_zfa_zacas` when QEMU/hardware exposes `Zacas`) to verify atomic sequences and barriers.
- **Diagnose `#3527` (`SPILL_NF_REGISTERS`) without false positives**: Use `--cosim-3527 --compare-native` to compare `NATIVEFLAGS=0 + DYNAREC_TEST`, `NATIVEFLAGS=1 + DYNAREC_TEST`, and `NATIVEFLAGS=1` against native `x86_64` silicon so you can tell whether a failure is real nativeflags fusion corruption or `env.c` disabling nativeflags under test.
- **Track RV64 opcode-gap PRs automatically**: Run `--fuzz-gaps-from /path/to/box64` (or `--gaps-json`) against `--box64 <base> --box64-b <pr>` to fuzz synthesizable RV64 opcode gaps from `box64-opcode-matrix` and report `newly_emitted_pass_in_b` whenever a PR moves an instruction from interpreter fallback to DynaRec.

## Running Tests

```bash
# Unit tests (no Box64 binary required)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Include live ARM64 / RV64 end-to-end tests
BOX64_ARM64_BIN=/path/to/arm64/box64 \
BOX64_RV64_BIN=/path/to/rv64/box64 \
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
