# rocjitsu Arithmetic Library design

This document describes the rocjitsu Arithmetic Library (`rj-arith`), located in
[`lib/arith/`](../lib/arith/). It implements GPU arithmetic on a CPU. Its interface follows GPU
instructions and register layouts; its implementation uses portable C++ and
CPU-specific SIMD arithmetic.

## Scope and contract

GETREG/SETREG hardware-register access stays in rocjitsu’s VM. Its register mapping,
privilege checks, topology, and execution side effects are outside this arithmetic library.

The library is a collection of C entry points mapping one-to-one to GPU instructions.
Each aims to reproduce the instruction's arithmetic, synchronously on the calling
CPU thread. Operation is stateless: operands and controls arrive as arguments,
and results are written through destination pointers supplied by the caller.
The user explicitly chooses between loose and bit-exact semantics through the
[semantics control](#one-semantics-control).

Graphics arithmetic includes interpolation, BVH intersection and image LOD queries.
Rocjitsu supplies decoded operands, fetched node bytes or captured quad gradients;
resource validation, image-memory operations, texture sampling and format decoding
remain in the VM. LOD footprint arithmetic is shared with the sampler.

Entry points are reentrant. Concurrent calls may share read-only operands, but
execution is not guaranteed to be correct if one call writes storage that another
concurrent call reads or writes.

Calls use no threading or synchronization primitives, allocate no dynamic memory,
and make no system calls. They never explicitly change the CPU FP environment,
including rounding modes, denormal flushing, or exception controls. Ordinary
arithmetic may raise sticky exception flags. The same no-mutation contract applies
to all rocjitsu production code; see [the host FP contract](style.md#host-floating-point-environment).

The library assumes the CPU's default floating-point environment: nearest-even
rounding, denormal flushing disabled, and exceptions masked. Results are not
guaranteed to be correct under a nondefault environment. The rest of rocjitsu makes
the same assumption.

The caller explicitly selects the CPU feature level through each entry point's
`flags` argument, enabling internal SIMD paths such as AVX-512. Instruction calls
never detect CPU features. Only the convenience function
`rj_arith_init_cpu_flags()` performs detection; callers can cache its result.

## Public API

### C interface and instruction names

The public interface is usable from C23 and C++17, through
[`rj_arith/rj_arith.h`](../lib/arith/include/rj_arith/rj_arith.h). Names follow
`rj_arith_<mnemonic>[_w32|_w64][_<architecture>]`: wave width precedes architecture.
Names retain ISA mnemonics. Where a corresponding Clang AMDGPU builtin exists,
its architecture and wave-width suffixes guide ours; suffixes do not encode
implementation order. For example, gfx11 WMMA is unsuffixed, while the gfx12
forms use `_w32_gfx12` or `_w64_gfx12`, matching those builtins.
Vector entry points retain explicit wave widths even when a lane-wise builtin
has none. Where no builtin distinguishes different instruction contracts,
architecture suffixes disambiguate them. Scalar instructions omit wave width.

The C interface constrains the API to a narrow, hermetic surface rather than
making rocjitsu a C project. Typed `constexpr` constants work in both languages.
C++17 header checks always run; C23 checks run only when a compiler probe succeeds.
Skipping C checks on older toolchains is intentional, including current CI.
The project itself does not require C23.

### A representative instruction

`rj_arith_v_wmma_f32_16x16x16_f16_w32_gfx12` computes `D = A × B + C`
with 16×16 FP16 factors and FP32 accumulation:

```c
int rj_arith_v_wmma_f32_16x16x16_f16_w32_gfx12(
    uint64_t flags,
    uint64_t instruction_flags,
    uint32_t *const *d,
    const uint32_t *const *a,
    const uint32_t *const *b,
    const uint32_t *const *c);
```

A and B each occupy four VGPRs; C and D each occupy eight, with 32 lane words
per VGPR. A/B words pack two FP16 elements; C/D words contain FP32 bit patterns.
The matrices are distributed across the wave, not replicated per lane.
WMMA ignores EXEC, so the API has no execution-mask parameter.
The [README example](../lib/arith/README.md#api-example) constructs these operands and decodes the result.

Sparse SWMMAC instead reads the initial accumulator from `d`; its fourth pointer
operand is `index`, not a separate `c`. See the
[sparse instruction contracts](../lib/arith/include/rj_arith/detail/rj_arith_wmma.h)
for operand layouts and metadata selectors.

### Operands and register storage

Scalar inputs are values; scalar outputs are pointers. Vector operands are
arrays of VGPR pointers, with `uint32_t` words carrying raw bits in ISA layout.
Each VGPR contains contiguous lane words in lane order (VGPR-major layout).
Input words are const-qualified. VGPRs need not be adjacent in CPU memory,
so callers can use their own register storage without copying operand data.
Raw integer words also avoid requiring FP16 or other nonstandard floating types
in the public ABI. Explicit operands follow assembly order; implicit scalar
inputs follow the explicit operands.

### Aliasing and execution masks

Whole-VGPR aliases are supported: reads observe the original sources before
writes change destinations. Distinct VGPRs must not partially overlap.
Instruction-specific contracts define the write order when destination pointers
alias one another or scalar outputs overlap vector storage.

Instructions affected by EXEC take `uint32_t exec_mask` for Wave32 or
`uint64_t exec_mask` for Wave64 and preserve inactive vector destinations.
Instructions that ignore EXEC omit the parameter. Scalar comparison and carry
masks follow their own inactive-bit rules.

### Controls and errors

`flags` combines CPU selection, semantics, and guest FP state;
`instruction_flags` carries decoded modifiers such as sign negation (NEG),
absolute value (ABS), clamping (CLAMP), and cross-lane source selection (DPP).
CPU levels and semantics are enums within `flags`, not independent feature bits.
The [common header](../lib/arith/include/rj_arith/detail/rj_arith_common.h) defines these fields;
[family headers](../lib/arith/include/rj_arith/detail/) specify each instruction's accepted controls.

Calls return `RJ_ARITH_SUCCESS` or an error distinguishing invalid controls,
unsupported numerical semantics, unsupported FP status, and unsupported register
effects. Host `errno` is not part of this interface. Errors leave all outputs
unchanged, including FP status storage.
Reserved semantics are rejected even for empty EXEC. Valid operand storage is
an unchecked caller precondition unless the instruction explicitly permits null.

## Numerical semantics and FP state

### One semantics control

Modes 0–3 form an ordered choice: each higher mode requires more faithful behavior.
The constants include their bit position in `flags` and can be OR-ed with CPU
and guest FP controls.

| Mode | Constant | Requirement |
|---|---|---|
| 0 | `RJ_ARITH_SEMANTICS_LOOSE` | Loose arithmetic; no FP status reporting |
| 1 | `RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_ALLOW_LOOSE` | Prefer empirical bit-exact arithmetic, allow loose fallback; no FP status reporting |
| 2 | `RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS` | Require empirical bit-exact arithmetic; no FP status reporting |
| 3 | `RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL` | Require empirical bit-exact arithmetic and FP status reporting |
| 4–6 | Reserved | Rejected |
| 7 | `RJ_ARITH_SEMANTICS_COMPATIBILITY` | Instruction-specific policy, outside the ordering |

Loose semantics permit numerical approximations, not wrong operands, missing
operations, or incorrect integer and comparison results. Native floating-point
arithmetic may overflow intermediate values or use a different accumulation order,
including returning infinity where the GPU returns a finite value. Loose paths
need not reorder terms or check operand ranges to prevent these discrepancies.
Modes 2 and 3 reject unsupported behavior rather than silently falling back to
loose arithmetic.

### Compatibility mode

Mode 7 is a temporary, instruction-specific policy outside the ordered modes.
Each entry point selects the arithmetic and FP status policy matching rocjitsu's
previous behavior. This can retain instruction-specific details beyond the
other modes, such as rounding FP16 results before applying OMOD.
FP32 MUL retains rocjitsu's inherited numerical model for Compatibility and reports
one hardware-fitted exception classifier in every guest mode, shared with explicit
mode 3 inside its separately qualified reporting domain; gfx1250 MUL keeps the
inherited range-only classifier because the shared rule has no capture there. Gfx12
binary arithmetic and selection likewise own their inherited Compatibility causes in
the library. Their status storage must be valid when these policies report. Gfx1250
selection has a separate entry-point suffix because its inherited Compatibility
policy does not report causes.

Overflow and underflow causes for scalar arithmetic and conversions, FP32 MUL and
FP16 FMA share one rule fitted to gfx1201 captures: the significand is rounded with the
guest rounding mode and an unbounded exponent, and the result overflows or is tiny by
that rounding, not by its stored encoding. A product stored as the minimum normal still
raises UNDERFLOW when the unbounded rounding stays below it.

Gfx12 scalar FP Compatibility computes the inherited numerical result and FP
status inside the library; the VM commits the destination and raises guest traps.
For arithmetic and conversion, this inherited reporting does not qualify explicit
mode 3, which continues to reject unsupported status. Compatibility requires
valid status storage for these operations, as specified by their declarations.
Compatibility may retain demonstrated hardware-fidelity improvements over the
previous interpreter; instruction contracts document such exceptions.
On RDNA4 the library also records invalid inputs to FP32 binary arithmetic
and min/max, overflow of FP32 add/subtract before OMOD, and signaling
floating-point compares on NaN. The comparison library owns the inherited
Compatibility reporting gate: a nonfinite selected operand enables signaling
causes across the wave, including denormal pairs in the other Wave64 half.
The simulator only commits the comparison mask and causes.
Dual FP32 arithmetic slots share the wave's exception flags. Gfx12 dual MUL
owns its inherited FMA-style Compatibility classifier inside the library,
including guest rounding and denormal controls; its VM adapter commits only
results and causes. Explicit numeric-only modes suppress these additional flags.
Rocjitsu's [`arithmetic.semantics`](configuration.md#cpu-arithmetic-policy)
setting maps directly to these modes and defaults to compatibility. Its string
values are the lowercase constant names without `RJ_ARITH_SEMANTICS_`.
[Instruction coverage](../lib/arith/COVERAGE.md) describes the migrated families.
Other handlers retain their existing implementations.

### Guest FP controls

Guest rounding, denormal handling, and NaN policies are emulated explicitly,
without changing the host environment. Guest controls are instruction-specific:
a zero flag field selects the instruction's default policy, which can include
mandatory denormal flushing. Loose paths may ignore guest rounding where their
contract permits it. Instruction-local CPU rounding controls are usable because
they do not change the host FP environment.

### FP status and other instruction results

FP status outputs are trailing register pointers, such as `excp_flag_user` or
`trapsts`. Modes 0–2 leave them unused; mode 3 requires valid storage without a
null check. A pointer does not select reporting: null is allowed in modes 0–2,
and non-null storage is left unchanged. Instructions without FP status outputs
have no additional pointer requirement in mode 3.

Reporting accumulates participating-lane exception causes with bitwise OR,
preserving existing register bits. Each applicable register has one trailing
output parameter of its native width. Guest status is computed from the GPU
model, not by reading the host CPU's exception flags.

Comparison masks, SCC, EXEC, and explicit register writes remain required results
in every mode. In particular, an instruction that explicitly writes TRAPSTS is
not performing optional FP status reporting just because it names that register.

### What bit-exact support means

A supported bit-exact implementation covers all input values under its supported
guest policy, including signed zeros, subnormals, infinities, and NaNs.
The target is the GPU's behavior, including its approximations and rounding steps,
not necessarily the correctly rounded mathematical result. Missing required support returns an error.

## Implementation strategy

Conversion helpers belong to `lib/arith/`, independently of `util/`: GPU rounding
and special-value behavior can differ by architecture, and CPU SIMD paths must
implement the same instruction contracts. This small duplication keeps those
hardware-specific policies under the arithmetic library's ownership.


Exact arithmetic follows validated rocjitsu models or simple ISA-defined behavior.
Sources and evidence stay beside the code and tests; optimizing a model does not
establish that it matches hardware.

SIMD and scalar paths implement the same contract. Scalar fallbacks handle values
outside a fast path without unnecessarily discarding SIMD work for other lanes.
Reporting and non-reporting modes share arithmetic, with FP status calculations
performed only when requested. EXEC masks generally control stores, not computation.

### ISA-specific implementation boundaries

CPU backends are compiled separately. Externally linkable implementation helpers
carry their CPU tier in a namespace or name; runtime standard-library definitions
must not be emitted from these objects. The Debug symbol audit checks both rules.

Models shared with VM memory operations stay behind an out-of-line arithmetic
interface, such as the internal sampler helpers in
[`image_footprint.h`](../lib/arith/include/rj_arith/detail/image_footprint.h).
The VM does not instantiate the library's ISA-specific implementation headers.

### When a speedup justifies more code

An extra code path must earn its size and complexity through speedup. The same
trade-off applies within a path, for example when unrolling a loop.

#### CPU paths

`RJ_ARITH_CPU_*` paths implement equivalent behavior. Always keep
`RJ_ARITH_CPU_BASELINE` as a simple reference for even the oldest supported
CPUs. Its speed is secondary, and it never needs extra complexity for speed.

Benchmark each additional path against the implementation dispatch would select
without it, on the same host with the same inputs and requested semantics. If
a Zen 4 host would fall back to V3 for that entry point, compare against V3.

Run `rj_arith_benchmark > results.csv` to obtain the measurements. The CSV's
`Speedup` column compares against scalar, not against the path being replaced.
For a V4 path that otherwise falls back to V3, divide V3 `ns/wave` by V4
`ns/wave`, matching the instruction, requested semantics, variant and input kind.
A V4 speedup above 1.2x against scalar does not establish a 1.2x gain over V3.

Use these thresholds as guidelines. Raise borderline cases and exceptions for
discussion.

- **Dense WMMA/MFMA and other typically performance-critical instructions.**
  Unless a different threshold applies, generally omit paths below 1.1x speedup,
  discuss 1.1x through 1.2x, and keep paths above 1.2x.
- **Sparse WMMA/MFMA.** Less frequent use raises the discussion range to
  1.2x–1.4x. For both dense and sparse WMMA/MFMA, the thresholds apply across
  element types and tile shapes.
- **Other instructions.** Adjust the threshold to the instruction's importance
  in real workloads. For rarely performance-critical operations such as sine
  and cosine, use at least 2x.

`RJ_ARITH_CPU_X86_64_V3` is the effective baseline for many older CPUs. With
no feature level between V3 and baseline x86-64, V3 should readily clear the
usual thresholds.

`RJ_ARITH_CPU_X86_64_V4` plays a narrower role between V3 and
`RJ_ARITH_CPU_X86_64_ZEN4`. Use V4 when it lets older CPUs run the same
AVX-512 code. Require Zen 4 features when they help. Keeping both paths for
the same instruction and semantics should be rare and warrants discussion.

#### Semantics paths

A stricter implementation already satisfies the looser semantics contract, so a
separate looser path must justify its cost with a speedup. Benchmark the same
request with and without the looser path, applying the same instruction-specific
thresholds used for CPU paths. Share common arithmetic when both paths earn
their place.

To isolate the gain from looser semantics, compare reasonably optimized paths
at the same CPU feature level. If dispatch falls back to a different level,
the measured gain includes both CPU specialization and the change in semantics.

## Testing

### Explicit tests with shared family helpers

Every entry point has a named test that calls it explicitly. Related operations,
element types, and wave sizes share source files and helpers where useful.
Tests sample essential differences in modifiers, EXEC, aliases, CPU paths, and
semantics rather than multiplying every combination into an exhaustive suite.

### Deterministic inputs and trustworthy references

Tests use default-seeded `std::minstd_rand` and its high bits, with explicit
special values and boundary cases. The engine and default seed are fully specified,
so input sequences are reproducible across standard-library implementations, not
just repeated runs. Input generation avoids implementation-dependent choices such
as `std::default_random_engine` and the algorithms used by `std::uniform_int_distribution`.

Loose-semantics validation uses fuzzy comparisons with empirically calibrated
`atol` and `rtol` tolerances against independent references:
`abs(actual - expected) <= atol + rtol * abs(expected)`.
These bounds apply to the tested input domain, not to arbitrary floating-point
inputs. Within that domain, NaNs match NaNs and infinities must match in sign.
Cases requiring GPU-specific cancellation or overflow behavior belong in exact
tests; loose tests must not impose those guarantees on native arithmetic. Masks
and preserved storage are checked exactly. Bounds live beside the instruction
tests or family helpers.

Exact-semantics validation uses golden results or computed references whose
bit-exact equivalence is established, rather than assumed from mathematical
plausibility. Fixtures record their model or hardware provenance. Production
output is never its own correctness oracle; scalar/SIMD agreement alone cannot
establish that both match the GPU.

### Matrix tests

Each matrix entry point has one arithmetic test with full logical operands,
rounding-sensitive values, and a small set of NaN and infinity inputs where representable.
The same data serves semantics, CPU-path, and aliasing checks. Floating goldens
use hexadecimal literals; instruction layouts and expected results remain easy to find.

### State, errors, and validation

Tests check preserved storage, inactive lanes, aliases, status accumulation, and
unchanged outputs on errors, alongside numerical results. Header checks and
benchmark smoke tests complement these checks. GCC, Clang, portable builds, and
sanitizers provide broader validation; ordinary tests need no GPU.
Each `*_test.cpp` builds as a separate executable, with individual GTest cases
exposed to CTest. Public headers are compiled independently as C23 and C++17.

## Benchmarking

No benchmark executable is built at this stage. The following describes its intended interface.

### Workloads and reported results

The benchmark covers WMMA, DOT, FP, and math entry points across supported CPU
levels and semantics. Floating workloads include finite inputs and a single-NaN
variant to expose fallbacks triggered by a nonfinite input. Workloads use full
EXEC and default modifiers and guest FP controls. CSV contains successful
measurements only; unsupported modes are not timed as if they performed arithmetic.
Speedups compare the same workload and semantics against the scalar path.

Operations with an implicit accumulator restore it before each call to prevent
repeated execution from changing the input distribution. That copy is included
in the timing and identified in the `Variant` column. CSV goes to stdout;
progress and errors go to stderr.

### Measurement method

Each workload runs a fixed number of repetitions. The outer loop advances the
repetition and the inner loop visits every workload, spacing out samples of the
same workload. Its call count is doubled until the first repetition reaches the
minimum duration, then reused for subsequent repetitions.

Results report median nanoseconds per wave. Defaults are five repetitions and
one millisecond, controlled by `--repetitions` and `--min-ms`. CPU affinity and
other external controls address timing noise; the benchmark does not adapt its
repetition count to measured noise.
