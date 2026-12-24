# Design of the rj-arith library

[`lib/arith`](../lib/arith/) is a collection of C entry points, each with the
arithmetic contract of a GPU instruction. Each call is stateless and reentrant.
It executes synchronously on the calling CPU thread and writes its results to
caller-supplied storage. It allocates no dynamic memory, uses no threading or
synchronization primitives, performs no I/O and makes no system calls. It
assumes the [default host floating-point environment](style.md#host-floating-point-environment)
and never explicitly changes it.

Each instruction takes a `flags` parameter. The caller supplies the
[numerical semantics](#one-semantics-control), guest FP controls and
[available CPU features](cpu-design.md#from-the-host-to-a-call) in that word.
The entry point uses those features to select a compiled implementation. It
performs no hardware detection, including CPU feature detection.

## Instruction interface

### C interface and instruction names

The [public header](../lib/arith/include/rj_arith/rj_arith.h) is usable from C23
and C++17. Entry points retain the ISA mnemonic. A wave-width suffix precedes
any architecture suffix, following Clang's AMDGPU builtins where they distinguish
the same operations. Scalar instructions omit the wave width. Architectures can
share an entry point when they share its contract. See [coverage by architecture](../lib/arith/COVERAGE.md).

For example, `rj_internal_arith_v_wmma_f32_16x16x16_f16_w32_gfx12` computes a 16×16
matrix product plus an accumulator for a gfx12 Wave32. A and B each occupy
four VGPRs of packed FP16 inputs. C and D each occupy eight VGPRs of FP32
values. The ISA ignores EXEC for this instruction, so its signature has no
execution mask. The [worked example](../lib/arith/README.md#api-example) shows
the prototype, how to supply the registers and how to read back the matrix.

### Operands, masks and errors

Scalar inputs are values and scalar outputs are pointers. An operand that names
one VGPR takes a pointer to its 32 or 64 contiguous lane words. A word is a
`uint32_t` carrying the register's raw bits, including packed elements. An
operand that can span multiple VGPRs takes a table of pointers, one per
register in ISA order. Each operand has its own width and separate VGPRs need
not be adjacent. Relative moves and swaps take bounded register-file tables
because M0 selects the register. The family declarations describe decoded
inputs such as the gradient records for IMAGE_GET_LOD. Explicit operands follow
assembly order, followed by implicit inputs.

A source and destination can name the same whole VGPR. Reads observe the
original sources. Distinct VGPRs must not partially overlap. The
[family declarations](../lib/arith/include/rj_arith/detail/) specify additional
alias and write-order rules. Instructions that honor EXEC take a mask of the
wave's width and preserve inactive destination lanes. Comparison and carry
masks follow their instruction's inactive-bit rules. Concurrent calls may share
read-only storage. Conflicting accesses require caller synchronization.

The separate `instruction_flags` parameter encodes decoded
modifiers such as negation, clamping and source-lane selection. A call returns
`RJ_INTERNAL_ARITH_SUCCESS` or an error distinguishing invalid controls, unsupported
numerical semantics and unavailable FP status reporting. Errors leave
**all outputs unchanged**.
Reserved semantics are rejected even for an empty EXEC mask. Supplying valid
operand storage is a caller precondition.

## Numerical semantics and FP state

### One semantics control

The semantics field chooses both the numerical guarantee and whether to report
guest FP status. The [common header](../lib/arith/include/rj_arith/detail/rj_arith_common.h)
defines the shifted constants. The [configuration guide](configuration.md#cpu-arithmetic-policy)
gives their JSON spellings and the simulator default.

| Mode | `RJ_INTERNAL_ARITH_SEMANTICS_` suffix | Numerical result | Guest FP status |
|---:|---|---|---|
| 0 | `LOOSE` | Approximations allowed | Unused |
| 1 | `BIT_EXACT_BEST_EFFORT` | Bit-exact where supported, otherwise Loose | Unused |
| 2 | `BIT_EXACT_STRICT` | Bit-exact or error | Unused |
| 3 | `BIT_EXACT_STRICT_WITH_FP_STATUS` | Bit-exact or error | Required where applicable, or error |
| 4–7 | Reserved | Rejected | |

Modes 0–3 are ordered by guarantee. Loose can use native CPU arithmetic with
different intermediate rounding, overflow or accumulation order. It still
computes the specified operation on the selected operands and preserves exact
integer results, masks and side effects where specified. Bit-exact means
matching the target GPU, including its approximations, for **all** input bit
patterns under the supported guest controls. Signed zeros, subnormals,
infinities and NaN payloads are part of that contract.

### Guest and host FP state

Guest rounding, denormal handling and NaN policy are instruction inputs. A
zero field selects the instruction's default, which can include mandatory
flushing. A kernel can emulate guest rounding with integer arithmetic or an
instruction-local rounding control. Ordinary host arithmetic may raise sticky
flags.

Where an instruction reports guest FP exceptions, the entry point ORs causes
from participating lanes into the supplied status register. Modes 0–2 never
access that pointer. A reporting mode requires valid storage without a null
check. An instruction with no applicable FP status needs no extra pointer in
mode 3. Comparison masks, SCC, EXEC and explicit register writes remain
ordinary instruction results in every mode.

RDNA special functions (F16/F32 RCP, RSQ, EXP, LOG, SIN and COS, F16 SQRT,
FP64 RCP, RSQ and SQRT) and gfx1030 FP32 interpolation report causes in mode 3.
Unlike the general contract, these entries check for null storage and return
`RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS` before any write. Their gfx1250 forms do not inherit this reporting.

## Implementing an instruction

Establish the numerical model before optimizing it. Keep the ISA rule or
hardware evidence beside the code and tests that depend on it. Conversion
helpers belong here because GPU rounding and special-value rules can vary by
instruction and architecture.

Share arithmetic between reporting and numeric-only paths where possible.
Compute guest FP status only when required. Apply EXEC at the stores where the
instruction permits it. If some lanes need scalar handling, retain SIMD work on
the remaining lanes when practical. Arithmetic kernels and [array kernels](array-design.md)
follow the same [compilation and linkage rules](cpu-design.md#keeping-compiled-cpu-paths-separate).

### When a speedup justifies more code

The gain must justify maintaining the path. Measure against the implementation
that would run without it, at the same semantics. A stricter kernel can serve a Loose
request. To evaluate a separate Loose kernel, time both implementations for the
same request at the same CPU level.
This isolates the gain from relaxing the numerical contract.

| Instruction use | Guideline for an additional path |
|---|---|
| Dense WMMA/MFMA and other hot instructions | Generally omit gains below 1.1×, discuss 1.1–1.2× and keep gains above 1.2×. |
| Sparse WMMA/MFMA | Less frequent use raises the discussion range to 1.2–1.4×. |
| Rarely critical instructions, e.g. sine or cosine | Look for at least 2×. |

For matrices, assess the relevant element types and tile shapes. The same
trade-off applies to extra code within a kernel, such as unrolling.

## Checking results

Give each entry point a named test. Family helpers share input generation,
calls and comparisons. Use the high bits of default-seeded `std::minstd_rand`,
whose algorithm and seed are specified across toolchains. Add explicit boundary
values. Implementation-dependent engines and distribution algorithms would
break reproducibility.

Loose FP tests compare against an independent reference using
`abs(actual - expected) <= atol + rtol * abs(expected)`. Calibrate the
tolerances for the tested domain, handle NaNs and signed infinities explicitly,
and check masks and preserved storage exactly. Exact tests use hardware or
model goldens, or computed references with established bit-for-bit agreement.
Agreement between two production backends alone cannot validate the GPU model.

Reuse operands across CPU paths, modes and alias cases. For example, a full
matrix with rounding-sensitive values and selected nonfinite entries tests
both operand layout and arithmetic. Include cases that expose inactive-lane
writes, lost status bits and partially written outputs on error.

## Benchmarking

[`rj_arith_benchmark`](../lib/arith/tests/benchmark/) measures successful
instruction calls for WMMA, dot, floating-point, math and graphics operations. It
interleaves a fixed number of repetitions and reports median nanoseconds per
wave. Finite and one-NaN variants expose fallbacks that a typical finite input
can hide. Rows that restore an implicit accumulator include the copy in the timing.

CSV speedup is relative to baseline. To evaluate a V4 kernel replacing V3,
divide V3 latency by V4 latency for the same instruction, semantics, variant
and inputs. The [README](../lib/arith/README.md#build-and-run) gives build and
run instructions.
