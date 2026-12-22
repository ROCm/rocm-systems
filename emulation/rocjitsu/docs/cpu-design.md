# Design of rj-cpu and runtime-dispatched SIMD libraries

[`rj-cpu`](../lib/cpu/) reports which instructions the host CPU and operating
system allow a process to execute. It is self-contained. Libraries such as
[rj-arith](arith-design.md) and [rj-array](array-design.md) use its result to
select their own implementations.

The first section describes rj-cpu itself. The [shared design rules](#design-rules-for-simd-libraries)
apply to any rocjitsu library that compiles multiple CPU implementations of
the same operation.

## From the host to a call

1. At initialization, call `rj_internal_cpu_init_flags(nullptr)` and cache its result.
   It combines CPU capabilities with the OS policy on which registers userspace
   may use, since the OS must preserve their contents across context switches.
   A caller can pass a CPU-level name to bypass detection. Rocjitsu takes this
   trusted override from the simulation's [configuration](configuration.md#host-cpu-level)
   and shares the resulting flags between arithmetic and array dispatch.
2. Pass the cached flags, or a supported lower level, to each operation. The
   [public header](../lib/cpu/include/rj_cpu/rj_cpu.h) owns bits 0–15. Bits 0–3
   hold **one** level. Bits 4–15 are reserved for independent CPU features and
   are currently zero. Baseline is zero on every architecture. Other level
   values have meaning within a host architecture.

The [detector](../lib/cpu/src/cpu.cpp) collects hardware state separately from
the [decoder](../lib/cpu/src/cpu_decode.cpp) that assigns a level. The Zen 4
level denotes a set of instructions, including AVX512BF16 and VPOPCNTDQ.
[CPU tests](../lib/cpu/tests/cpu_test.cpp) can remove individual features or
OS state bits from synthetic inputs and verify the fallback on any build host.

## Design rules for SIMD libraries

### SIMD-independent interfaces

Express each operation in its own units. For rj-array these are words and bit
counts. For rj-arith a Wave32 operand contains 32 guest lanes regardless of
how many host lanes fit in a SIMD vector. Public signatures use scalar types,
pointers and logical extents. Intrinsic types, host vector lengths and
register blocking belong to the implementation. This keeps SIMD details out
of callers and lets each kernel choose widths and layouts suited to its work.

Accept naturally aligned operands and handle lengths that end partway through
a vector. This can cost an unaligned load or store and a scalar, narrower or
masked loop epilogue. In exchange, the data structure needs no vector-sized
padding. For example, the [AVX-512 liveness kernel](../lib/array/src/liveness_x86_64_v4.cpp)
processes 35 words as four groups of eight, followed by two words and one word.
Every access stays within the supplied array.

A caller can still align its own hot data to reduce cache-line crossings.
[`BlockLiveness`](../lib/rocjitsu/src/rocjitsu/code/analysis/liveness.h)
aligns four fields to 32 bytes. On the common 64-byte x86 cache line, this
keeps consecutive 32-byte accesses within individual lines. The choice is
local to that structure. Ordinary `RegisterSet` objects keep their natural
alignment, and every backend accepts them.

### Keeping compiled CPU paths separate

Compile the dispatcher for the baseline and each specialized translation unit
with private target options. This lets a binary built for x86-64-v3 call an
AVX-512 kernel on a capable host. Two distinct hazards determine how the
kernels and their helpers are named:

- **C++ one-definition rule (ODR) violations.** An externally linked inline
  function defined in several translation units must have equivalent
  definitions under the ODR. If an `#if __AVX2__` changes its body between
  compilations, the program violates that rule.
- **Linker selection of an unexpected inline definition.** Even identical,
  ODR-equivalent C++ definitions can compile to different machine code under
  different target options. If a helper is emitted out of line under the same
  symbol, the linker can retain the AVX-512 copy for an AVX2 call site, causing
  an illegal instruction on an AVX2-only CPU. Retaining the AVX2 copy for an
  AVX-512 call site can silently lose the intended speedup.

To prevent both hazards, give each CPU tier its own namespace for linkable
C++ helpers and templates. For example, rj-arith defines its `encode` helper
in [`x86_64_v3::scaled_widen_detail`](../lib/arith/src/conversion/x86_64/scaled_widen_x86_64_v3.h)
and [`x86_64_v4::scaled_widen_detail`](../lib/arith/src/conversion/x86_64/scaled_widen_x86_64_v4.h)
under `rocjitsu::arith`. The qualified names identify **distinct C++ functions**,
so their bodies may differ without violating the ODR. The namespace also forms
part of the **linker symbol**, so an out-of-line call from the V3 backend names
the V3 helper specifically. The linker cannot satisfy it with the V4 definition,
even when both tiers compile identical source.

rj-array uses the same scheme, for example [`rocjitsu::array::x86_64_v4`](../lib/array/src/scan_x86_64_v4.cpp).
Give file-local helpers internal linkage. Backend entry points can encode the
tier in a suffix, as in `rj_array_first_intersection_x86_64_v4`. The public
entry point keeps one baseline-compiled dispatch definition.

Standard-library symbols have no library-specific tier namespace. Specialized
objects must therefore avoid emitting linkable runtime `std::` definitions.
The [symbol audit](../cmake/rj_check_isa_symbols.cmake) checks the compiled
archives for those definitions, specialized functions missing their tier, and
callable symbols defined in multiple tiers.

### Choosing a specialization

Each operation keeps a portable baseline. Compare a candidate specialization
with the path it would actually replace, on the same host and inputs. One
AVX-512 implementation can usually serve both V4 and Zen 4. Select the higher
level only when the kernel needs its additional instructions. The
[rj-arith](arith-design.md#when-a-speedup-justifies-more-code) and
[rj-array](array-design.md#measuring-a-kernel) guides give the criteria for
their respective workloads.
