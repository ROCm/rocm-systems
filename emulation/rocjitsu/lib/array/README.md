# Host array operations

`rj_array` implements optimized operations on caller-owned arrays. Its
[public C23/C++ header](include/rj_array/rj_array.h) exposes pointers, counts,
masks and scalar results. Classes, architectural register meanings, access
observers and allocation remain in their callers.

Pass cached capabilities from [`rj_cpu_init_flags()`](../cpu/README.md) to each
operation. The library dispatches among its compiled scalar and SIMD kernels;
it does not query CPU features, allocate memory, synchronize, or change FP
controls during a call. Inputs need only natural element alignment and their
logical extent: vector alignment and extra padding are not required.

The stride scan returns the number of consecutive addresses matching the given
stride before the first mismatch or overflow. The LDS pipeline uses that length
to choose a power-of-two access. The memory coalescer reuses the validated prefix after checking
whether later lanes require reordering. A callback may stop after any emitted run.

## Implementation boundaries

Compile the dispatcher for baseline x86-64 and specialized kernels in separate
files with private target options. Every linkable specialized helper carries
its ISA tier in its name or namespace. Public headers never vary definitions
with host ISA macros. Specialized objects must not emit runtime `std::` symbols;
Debug and Release symbol audits enforce this, including misleading names in
parameter types. This prevents the linker from retaining a different ISA's
inline definition. Keep intrinsics and any shared templates behind this boundary.
Specialized kernels take raw storage; they do not include RegisterSet or other
caller class headers. File-local helpers use internal linkage; deliberately shared
inline arithmetic has one definition per tier.

Each operation keeps a simple scalar reference. Additional paths must earn their
complexity against the fallback actually replaced, using GCC and Clang timings
and assembly inspection. On the local Zen4 host, roughly 1.05x is sufficient to
justify an AVX-512 path given the priority placed on future Zen5 performance.
Use one useful AVX-512 variant rather than duplicating V4 and Zen4 kernels.

Register transport copies whole lane windows. The VM validates each window before
publication and retains ownership of shared-register mirroring. Tiny scalar
writes stay inline; FP64 operands retain separate low/high word arrays rather
than packing and immediately splitting numeric values. Masked copies access only
selected elements, including reads, so callers need no padding for inactive lanes.

## Word arrays

Population count operates on compact `uint64_t` arrays, including arbitrary
nonnegative counts and short tails. The x86-64-v3 kernel specializes the 34- and 35-word
register sets with a fixed-length reduction and uses nibble shuffles for longer
arbitrary arrays. The Zen4 kernel uses AVX-512 VPOPCNTDQ.

Whole-block liveness updates compute the successor union and kill/gen transfer,
then publish the resulting `in`/`out` sets and report whether `in` changed.
A scalar reference accepts arbitrary word counts. AVX2 and AVX-512 kernels
specialize the common 35-word case, including an unaligned three-word tail.
Keeping the whole update together preserves fusion without exposing SIMD storage
to callers. RegisterSet expresses fixed-size instruction transfers and
set-difference accumulation with one inline word loop.

First-intersection and first-difference scans avoid temporary sets and stop at
the first qualifying bit. Free-run search skips occupied words and checks many
candidate starts with word operations, retaining a general path for long tuples.
All operate on the exact logical extent; no vector padding is needed.

`RegisterSet` retains its inline C++ range edits, individual algebra, equality,
Boolean predicates and mutation-aware iteration. Wait checking uses fused scans
for first-member queries and allocation-free lexicographic ordering. Its 35 naturally
aligned words include the special singletons in the last word; no vector-dependent types or definitions are needed.

## Tests and measurements

The stride, transport, count, liveness and bitset tests check all runnable CPU levels,
not only the one production would choose. Linker-wrapped witnesses verify that those implementations
actually execute. Bounds tests place arrays against an inaccessible page;
standalone checks compile the public header as C++ and, when supported, C23.
The VM's separate coalescing tests verify publication/run behavior and runtime
selection through its scalar-override seam.

`rj_array_benchmark` emits CSV for the requested host-supported CPU levels.
Higher levels can share a lower-level specialization. Pass `--min-ms 0` for a
process smoke check; the default is five samples with a 1 ms minimum calibration.
