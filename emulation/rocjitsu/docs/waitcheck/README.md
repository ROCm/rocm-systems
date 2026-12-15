# Static wait checking

`rj_waitcheck` reports possible dependencies on unfinished operations in
compiled AMDGPU kernels. It works on final device ELFs, HIP bundles and host
ELFs that contain HIP bundles, including compressed bundles. By default it
checks every supported image in each file. Run `rj_waitcheck --help` for the
target list and options.

## Instruction hazards

In addition to counter waits, the tool checks selected software-managed
instruction dependencies. `instruction-spacing` diagnostics give the physical
register, the two instruction locations and the additional separation needed.
For these diagnostics, `required_count` counts missing wait states or VALU
slots. The C API returns an invalid counter because no memory counter applies.

| Targets | Examples |
|---|---|
| gfx942, gfx950 | Scalar and vector dependencies, DPP, lane operations, TRANS, wide store data, dot products and dense MFMA. gfx950 also checks lane permutations. |
| gfx1100 | TRANS result read within both the VALU and TRANS forwarding windows |
| gfx1200, gfx1201 | SGPR pair or VCC read by a VALU, then written and read again. A SALU write requires SA_SDST(0) before a scalar or vector read, including a scalar branch on VCC. |
| gfx1250, gfx1251 | TRANS result reads and source overwrites, opposite-half writes after a true16 TRANS, and dense 16×16×32 FP16/BF16 WMMA overlaps with an ordinary VALU |

On gfx942, `v_sqrt_f32 v1, v0` immediately followed by `v_add_f32 v3, v1, v2`
needs one wait state. Either `s_nop 0` or an independent instruction fills
it. On gfx1250 a scalar move cannot cover the co-execution slot. Use
`v_nop` or an independent VALU. An optional `s_delay_alu` scheduling hint
can issue in zero cycles and does not prove a mandatory wait.

On gfx942 and gfx950 the check covers dense SGEMM, DGEMM and XDL
results in VGPRs and accumulator registers. It reports a VALU read or
overwrite, a VMEM or LDS read, and dependencies between matrix operations.
The required wait depends on the producer and which operand consumes it.
For example, a VALU reading a four-pass FP16 MFMA result needs seven wait
states on gfx942 and eight on gfx950. An `s_nop N` contributes N + 1
states, up to 16 per instruction. The windows follow [CDNA3 ISA
section 7.5](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=63)
and [CDNA4 ISA section 7.6](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=75).
Scaled and sparse forms are outside the dense matrix table.

A product used as factor A or B has a different deadline from a product
forwarded to accumulator C. A VALU overwrite of an XDL input C needs
one fewer state than the number of passes. DGEMM and SGEMM have no
such restriction. Forwarding requires a single known physical tuple.
For SGEMM to XDL C, CDNA3 Table 37 requires separation unless the
register range and pass count match. CDNA4 allows any overlap without
a wait. LLVM permits both forms on both targets.
Within each matrix family the checker also requires the same opcode
to use the exact-match delay. Two-pass forms and 4×4 DGEMM
still need spacing. Each producer keeps its own deadline, even when a
more recent MFMA forwards. This follows [LLVM's per-producer
check](https://github.com/llvm/llvm-project/pull/225989). A DOT can forward
to C of the same opcode immediately. An overlapping A or B, a different
opcode or an immediate store of the DOT result still needs three states.

For a non-matrix VALU write followed by MFMA, the checker protects
VGPRs and AGPR factors A and B for two states. The ISA lists VGPRs.
LLVM also protects an AGPR used only as C. The checker follows the
[SuperAssembler no-delay control](https://github.com/ROCm/SuperAssembler/blob/3f36dde2298a7a3783bb65af9d2467a351ae0e4e/tests/test_hazards.py#L903-L923)
for this last case. SuperAssembler labels that control an assumption.
It still needs physical GPU validation.

Section 4.5 of the same manuals lists the scalar, vector and memory
rules. For example, `v_cmp` followed by `v_mov_b32 v1, src_vccz` needs
five states. For a named VCC data read, the checker uses the one
state in the specific VCC row, as SuperAssembler does. Numbered SGPR
data reads use the general two-state row. LLVM conservatively uses
two states for named VCC too. Carry-in needs none. The checker
tracks both VCC halves and the numbered SGPRs they alias in the
kernel's allocation. Other checks cover lane selectors, shifted
subword results, writes to M0 before direct LDS transfers, LDS add-TID,
gfx942 GWS or scalar relative moves, and accesses to MODE.VSKIP.

A wide store protects its data registers against early overwrite. The
checker follows [LLVM's SGPR-offset rule](https://github.com/llvm/llvm-project/pull/197267)
for buffer stores. LLVM applies a one-state window measured on gfx950
to both targets. The ISA tables list zero for that case. With an inline
offset the window for a VALU overwrite is two states. A wait that proves
store completion also protects the data. An asynchronous load writes its
destination when it returns, so the checker excludes load issue from
this overwrite test.

On gfx1250 the WMMA check assumes co-execution is enabled. The
[CDNA5 ISA, sections 5.7.2 and 7.12.1](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf#page=108)
specifies four independent slots for these overlaps and zero when
co-execution is disabled. Neither checker measures an individual GPU's
stall timing. A report identifies an instruction dependency under the
stated scheduling rules. It does not establish a numerical error.

These checks use the same instruction rules as the
[optional per-wave checker](../memory-wait-diagnostics.md#instruction-hazards).
Static analysis retains possible register aliases and paths. A dynamic input
can select an indexed register, skip a lane read on a loop backedge, or
suppress an intervening VALU through EXEC. For example, an unconditional
WMMA followed by four masked moves and an EXEC restore can violate the
gap if EXEC suppressed the moves. The dynamic checker
identifies the producer and consumer on the path taken. An unresolved indirect branch still makes the
static result incomplete.

The RDNA1 qualification entry point also checks scalar overwrites of
VMEM and DS sources in ordinary scheduling mode. The per-wave checker
covers EXEC, including the implicit definition in `s_and_saveexec_b32`.
The qualification API does not add gfx101x to the CLI's target list.

## Check a kernel

```sh
rj_waitcheck --target gfx942 bwd_hd64_dq_convert_fp16.co
```

In the gfx942 AITER kernel shipped with PyTorch on December 8, 2026, the
first two warnings identify these accesses.

```text
missing s_waitcnt lgkmcnt(1) before use of v12
  producer .text+0x2e0: ds_read_b32 v12, v14
  consumer .text+0x310: buffer_store_dword v12, v7, s[16:19], 0 offen
missing s_waitcnt lgkmcnt(0) before use of v13
  producer .text+0x2e8: ds_read_b32 v13, v15
  consumer .text+0x31c: buffer_store_dword v13, v7, s[16:19], 0 offen
```

The barrier between the LDS reads and buffer stores does not drain the
reads. A single `s_waitcnt lgkmcnt(0)` before these stores covers both.
The [PyTorch tracking issue](https://github.com/ROCm/rocm-systems/issues/18029#kernel-libraries)
links the code object and a [simulator](../memory-wait-diagnostics.md)
reproduction. A static warning describes a possible path. A runtime
warning identifies a conflict on a path the simulator executed.

The simulator's register checker can be quiet when a direct load into LDS
races with a DS read. Use the [race detector](../race-detector.md) to check
the executed LDS accesses. For a suspected missing workgroup barrier, use
the race detector or [ConSan](../consan.md) to check for conflicts between
waves.

## Sweep and replay

```sh
rj_waitcheck --exhaustive --target gfx942 --summary-only -j 4 \
  --diagnostics-jsonl hazards.jsonl --no-fail /path/to/kernels
rj_waitcheck --list-kernels --target gfx942 libkernels.so
rj_waitcheck --target gfx942 --code-object-index 0 \
  --kernel-entry 0x0 --wave-size 64 libkernels.so
```

Each JSONL warning includes `repro_argv` and `repro_command` with the input,
image index, entry offset and wave size. Descriptors with the same entry
and wave size are checked together. Check `code-objects` and `kernels` for
completed versus discovered counts. Recursive sweeps ignore unrelated files
and other targets. Unpack wheels and archives before scanning them.

The checker finds embedded HIP bundles by the `.hip_fatbin` section name.
If the host ELF has no section headers, a sweep can ignore it. Check the
original host ELF or the device code object directly.

- Exit `0` means the requested check completed with no hazards or with
  `--no-fail`. Exit `4` means it completed with hazards.
- Exit `1` means invalid arguments. Exit `2` means an input, output or
  analysis error, including incomplete coverage. Warnings from completed
  entries can still be useful. `--no-fail` never hides these errors.
- `--counter-parity-jsonl waits.jsonl` reports waits stronger than the model
  requires or with no modeled dependency. These findings do not change the
  hazard exit code. Some waits enforce ordering the checker cannot infer.
- Use `--assume-trap-two-aborts` only if `s_trap 2` cannot resume. The
  default follows possible fallthrough. Replay commands preserve the assumption.

## Check a device ELF in memory with the experimental C API

The `rj_experimental_waitcheck_*` API may change or be removed without notice.
Source and binary compatibility across releases are not guaranteed.

Link with `-lrocjitsu_waitcheck`. This example returns the same status codes
as the CLI for a complete check or an analysis error.

```c
#include <rocjitsu/analysis/rj_waitcheck.h>

int check_elf(const void *image, size_t size) {
  rj_experimental_waitcheck_result_t result;
  if (rj_experimental_waitcheck_result_init(&result, sizeof(result)) != ROCJITSU_STATUS_SUCCESS)
    return 2;
  if (rj_experimental_waitcheck_analyze(image, size, NULL, &result) != ROCJITSU_STATUS_SUCCESS)
    return 2;
  return result.passed ? 0 : 4;
}
```

To receive diagnostics through callbacks, initialize
`rj_experimental_waitcheck_options_t` with `rj_experimental_waitcheck_options_init`.
Use `rj_experimental_waitcheck_analyze_kernel` to restrict analysis to a
byte offset in `.text`. The public header documents the result fields and
callback lifetimes.
