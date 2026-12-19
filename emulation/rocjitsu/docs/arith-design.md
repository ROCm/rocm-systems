# Design of the rj-arith library

[`lib/arith`](../lib/arith/) is a collection of C entry points, each with the
arithmetic contract of a GPU instruction. Each call is stateless and reentrant.
It executes synchronously on the calling CPU thread and writes its results to
caller-supplied storage. It allocates no dynamic memory, uses no threading or
synchronization primitives, performs no I/O and makes no system calls. It
assumes the [default host floating-point environment](style.md#host-floating-point-environment)
and never explicitly changes it.

Each instruction takes a `flags` parameter. The caller supplies the
[numerical semantics and strictness](#numerical-guarantees-and-strictness), guest FP controls and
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
**all outputs unchanged**, including for an empty EXEC mask. Supplying valid
operand storage is a caller precondition.

## Numerical semantics and FP state

### Numerical guarantees and strictness

Bits 16–17 of `flags` select an ordered numerical guarantee. Bit 18,
`RJ_INTERNAL_ARITH_STRICT`, independently controls fallback. The
[common header](../lib/arith/include/rj_arith/detail/rj_arith_common.h)
defines these flags. The [configuration guide](configuration.md#cpu-arithmetic-policy)
describes the corresponding JSON settings and launcher shortcut.

| Level | `RJ_INTERNAL_ARITH_SEMANTICS_` suffix | Guarantee |
|---:|---|---|
| 0 | `LOOSE` | Floating-point approximations are allowed, including differences in intermediate rounding and accumulation order. |
| 1 | `BIT_EXACT` | Match all non-NaN result bits, including signed zeros and subnormals. Match whether a result is NaN and, where the format distinguishes them, whether it is quiet or signaling. |
| 2 | `BIT_EXACT_NAN` | Also match the sign and every payload bit of a NaN result. |
| 3 | `BIT_EXACT_NAN_FP_STATUS` | Also report the GPU instruction's applicable FP exception causes. |

The reference for exactness is the target GPU, including its approximations.
Every level preserves specified integer results, masks, raw register copies
and instruction side effects. Several levels can use the same kernel.

With strictness set, an entry point returns an error before writing any output
if it cannot provide the requested guarantee. With strictness clear, it falls
back to the strongest supported level up to the request. Support can depend on
the architecture, decoded modifiers and guest FP controls. If a reporting
request falls back to a numerical result alone, the status word stays untouched.

### Guest and host FP state

Guest rounding, denormal handling and NaN policy are instruction inputs. A
zero field selects the instruction's default, which can include mandatory
flushing. A kernel can emulate guest rounding with integer arithmetic or an
instruction-local rounding control. Ordinary host arithmetic may raise sticky
flags.

When a call resolves to level 3 and FP exceptions apply, the entry point ORs
causes from participating lanes into the supplied status register. The caller
must supply valid storage in that case. An instruction with no applicable FP
status can satisfy level 3 without a status pointer. Comparison masks, SCC,
EXEC and explicit register writes remain ordinary results at every level.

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

### Preserving NaN bits

In AMD binary formats that distinguish quiet and signaling NaNs, the high
fraction bit encodes that distinction. When two operands are NaNs,
IEEE 754-2019 §6.2.3 leaves the choice of payload open. A GPU can give one
operand priority, making the result bits of even addition or multiplication
depend on operand order. A compiler may exchange the machine operands of an
ordinary floating-point expression. Integer operations on the encodings make
payload selection explicit and are immune to that reordering.

Discuss substantial new uses of inline assembly before introducing them.
Prefer a non-volatile, single-instruction helper whose only effect is writing
its destination register. For example, an ordered `addss` can suffice when
its NaN priority matches the GPU and only operand order needs enforcing.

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
