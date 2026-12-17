# Design of the rj-array library

[`lib/array`](../lib/array/) is a collection of C functions that scan, copy
and combine caller-owned arrays of fixed-width integers. Rocjitsu’s C++ classes own the data
structures and define their operations. Only the performance-critical array
work is factored into rj-array. Its API has no one-to-one correspondence with
the classes or their methods. For example,
[`RegisterSet::size()` and `RegisterSet::ordinary_size()`](../lib/rocjitsu/src/rocjitsu/isa/register_set.h)
both call `rj_internal_array_count_bits_u64`. The class chooses which words represent
the requested registers. The routine counts the set bits in those words.

Each call is stateless and reentrant. It runs synchronously on the calling CPU
thread and returns a scalar result or writes into supplied storage, or both.
It allocates no dynamic memory, uses no threading or synchronization primitives, performs no I/O or
system calls, and leaves host floating-point controls untouched.

Each function takes an explicit `cpu_flags` parameter. It selects a compiled
implementation within the supplied CPU level and performs no hardware detection.
Every implementation has the same results, memory-access bounds and aliasing
guarantees. Array and [arithmetic](arith-design.md) kernels follow the same
[CPU dispatch and linkage rules](cpu-design.md#keeping-compiled-cpu-paths-separate).

## Storage contract

The [C23/C++ header](../lib/array/include/rj_array/rj_array.h) expresses each
operation in pointers, logical lengths and scalar values. Arrays require only
natural element alignment and storage for exactly their logical extent. See
[SIMD-independent interfaces](cpu-design.md#simd-independent-interfaces) for
how kernels handle alignment and tails.

Each function specifies which buffers may overlap and which elements it may
access. For example, a whole-array copy accepts identical or disjoint buffers.
A masked copy also permits partial overlap. It accesses only selected elements,
and its writes take effect in ascending index order. An earlier write can
therefore supply the value read at a later index.

## Choosing a function boundary

An entry point encompasses enough work to dispatch once for the whole
operation. Its result should express what the caller needs. For example, a
first-intersection scan returns the first matching bit index, allowing it to
stop without constructing an intersection set. A liveness update combines
the successor union and kill/gen transfer in one pass, writes both output
sets and reports whether the live-in set changed.

## Measuring a kernel

Measure both the kernel and the complete caller operation. Include dispatch
cost, common lengths, masks and short tails. Compare optimized GCC and Clang
builds and inspect their assembly. On Zen 4, a gain of about 5% over AVX2 can
justify an AVX-512 path given Zen 5’s wider execution datapath. The
[microbenchmark](../lib/array/tests/benchmark.cpp) reports nanoseconds per call
for each input shape and requested CPU level.

The [tests](../lib/array/tests/) exercise every implementation the host can
run. They check which backend executed as well as its result, so an accidental
fallback is visible. Guard pages expose reads and writes beyond the logical end.
