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
| gfx900, gfx906, gfx908, gfx90c, gfx90a | DPP, mask zero tests, mixed VCC aliases, lane selection, M0, MODE and wide store data. gfx908 and gfx90a have distinct dense MFMA rules. |
| gfx942, gfx950 | Scalar and vector dependencies, DPP, lane operations, TRANS, wide store data, dot products and dense MFMA. gfx950 also checks lane permutations. |
| gfx1010–gfx1012 | VMEM and DS scalar sources, compare to lane permutation, floating-point atomic to denorm mode |
| gfx1030–gfx1036 | Compare to lane permutation, floating-point atomic to denorm mode |
| gfx1100–gfx1103 | Compare to lane permutation, TRANS result read within both the VALU and TRANS forwarding windows |
| gfx1150–gfx1153 | Compare to lane permutation |
| gfx1200, gfx1201 | Compare to lane permutation, SGPR and VCC dependencies following a VALU read and subsequent write. A SALU write requires SA_SDST(0) before a scalar or vector read, including a scalar branch on VCC. |
| gfx1250, gfx1251 | Compare to lane permutation, TRANS result reads and source overwrites, opposite-half writes after a true16 TRANS, and dense 16×16×32 FP16/BF16 WMMA overlaps with an ordinary VALU |

The standalone tool and `librocjitsu_waitcheck` keep the ELF machine
identity when several targets share an ISA model. gfx900, gfx906 and
gfx90c use the gfx908 decoder. gfx1011–12, gfx1031–36, gfx1101–03 and
gfx1152–53 use their family's decoder. Instruction support is limited
to that decoder. These analysis bindings do not enable execution or
translation of additional targets. No gfx117* target is supported.

### Wait states and vector issue

On gfx942, `v_sqrt_f32 v1, v0` immediately followed by `v_add_f32 v3, v1, v2`
needs one wait state. Either `s_nop 0` or an independent instruction fills
it. On gfx1250 a scalar move cannot cover the co-execution slot. Use
`v_nop` or an independent VALU. An optional `s_delay_alu` scheduling hint
can issue in zero cycles and does not prove a mandatory wait.

On gfx10–12, a `v_cmpx` that changes EXEC followed by a
`v_permlane*` needs an intervening VALU. A copy of the permutation's
source to itself works. The checker follows [LLVM's hazard
recognizer](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp#L1990)
and excludes `v_nop` because the scheduler can discard it. Some ISA
manuals give `v_nop` as an example. A scalar delay, a dependency
wait, `s_wait_idle` or a move suppressed by empty EXEC cannot guarantee
vector issue. If WMMA also protects the source of PERMLANE, at least
one slot must contain a non-NOP VALU independent of the matrix operation.
The [RDNA2 ISA, section 6.10](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture)
also specifies this restriction. Both checkers enforce it on gfx103x,
where LLVM [omits the feature](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/AMDGPU.td#L2278).

On gfx101x and gfx103x, [LLVM's floating-point atomic
rule](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp#L3104)
requires three states before `s_denorm_mode`. A VALU or a memory
counter wait also closes the window. `s_version` can issue in the
same cycle as the next instruction and contributes no wait state.

### Earlier gfx9 targets

On gfx908 an accumulator write can feed a matrix factor after three
states and C after one. An eight-pass MFMA result needs ten states
before `v_accvgpr_read_b32`. On gfx90a the result can be in either
bank and an ordinary VALU read or overwrite needs eleven states.
For overlapping matrix inputs the checker distinguishes exact
forwarding from partial overlap and checks each producer separately.
See the [MI100 ISA, section 7.2](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi100-cdna1-shader-instruction-set-architecture.pdf#page=57)
and [MI200 ISA, section 7.2](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/instinct-mi200-cdna2-instruction-set-architecture.pdf#page=57).
For an early overwrite of XDL input C, MI200 Table 26 lists 11 or
19 states for an eight- or sixteen-pass instruction. LLVM uses 7
or 15. Both checkers use the ISA values. Treat such differences as
candidates for hardware testing.

On gfx90a, a DGEMM between a VALU write and a memory read of the
same VGPR can defeat the hardware interlock. The two operations
must be separated by two states. DGEMM itself supplies one. See
[LLVM's gfx90a rule](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp#L3824).

On gfx90a, gfx942 and gfx950, both checkers follow
[LLVM's DGEMM-to-FMA rule](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp#L3906).
After DGEMM, `v_fma_f64` and `v_fmac_f64` need two states even with
disjoint registers. In this case the diagnostic identifies the PC
because the restriction applies to issue. A longer register dependency
takes precedence.

The earlier gfx9 tables specify one state when VCC is accessed through
both a numbered SGPR and a named selector. The checker interprets
this as a mixed-alias rule. It does not apply the newer general
scalar-data or TRANS delay here. VCCZ and a scalar lane selector
have separate deadlines of five and four states. A wide store with
an inline offset needs one state before an overwrite. A buffer
store with an SGPR offset needs none.

### gfx942 and gfx950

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
a wait. In [LLVM's hazard recognizer](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp#L3410),
the same SGEMM-to-XDL partial overlap needs zero states on both targets.
An exact match with a two-pass producer needs two states in that LLVM
revision, even when the ISA table lists zero.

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

### gfx1250 and gfx1251

On gfx1250 the WMMA check assumes co-execution is enabled. The
[CDNA5 ISA, sections 5.7.2 and 7.12.1](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf#page=108)
specifies four independent slots for these overlaps and zero when
co-execution is disabled. Neither checker measures an individual GPU's
stall timing. A report identifies an instruction dependency under the
stated scheduling rules. It does not establish a numerical error.

### Static and per-wave evidence

These checks use the same instruction rules as the
[optional per-wave checker](../memory-wait-diagnostics.md#instruction-hazards).
Static analysis retains possible register aliases and paths. A dynamic input
can select an indexed register, skip a lane read on a loop backedge, or
suppress an intervening VALU through EXEC. For example, an unconditional
WMMA followed by four masked moves and an EXEC restore can violate the
gap if EXEC suppressed the moves. The dynamic checker
identifies the producer and consumer on the path taken. An unresolved indirect branch still makes the
static result incomplete.

On gfx101x, the static checker also tracks scalar overwrites of VMEM
and DS sources in ordinary scheduling mode. The per-wave checker
covers EXEC, including the implicit definition in `s_and_saveexec_b32`.
To match its treatment of operand-free `buffer_gl0_inv` and
`buffer_gl1_inv`, pass `--assume-gfx101x-scalar-invalidations`.
The CLI otherwise treats both operations as potential EXEC readers.
Summaries and replay commands record the assumption.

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
