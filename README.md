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
```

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
