# Shared Utilities

The `util` library provides low-level building blocks shared across
rocjitsu and simdojo. The header-only `util` CMake target supplies public headers
and their thread dependency, including the statistics registry and JSONL exporter.

## Headers

### Bit Manipulation

| File | Description |
|------|-------------|
| `bit.h` | Bit masks, insertion, extraction, counting, alignment. Provides `mask()`, `insert_bits()`, `bits()`, `is_power_of_2()`, `align_up()`. |
| `bitfield.h` | Typed bitfield access over integral or array storage. `Bitfield<N>` with templated `get<>()` / `set()` for arbitrary bit ranges. |

### Data Types and Conversions

| File | Description |
|------|-------------|
| `data_types.h` | Basic FP16/BF16 conversions for graphics, memory formats and inline operands. |
| `convert.h` | Type-erasing conversion between opaque C API handles and internal object pointers. |

### SIMD

| File | Description |
|------|-------------|
| `simd.h` | Native-width raw register blocks, broadcasts and masked stores for operand transport. |
| `simd_test_hooks.h` | Test-only seam for forcing scalar execution to compare against SIMD paths. |

### Memory and Concurrency

| File | Description |
|------|-------------|
| `arena_alloc.h` | Fixed-size block pool allocator with free-list. `ArenaAlloc<BlockSize, NumBlocks, BlockAlign>` provides O(1) alloc/dealloc with global-allocator fallback. |
| `spinlock.h` | TTAS spinlock optimized for sub-microsecond critical sections. Uses C++20 `atomic::wait()` with ThreadSanitizer annotations. |
| `conditional_wake_spinlock.h` | Parking lock for many independent, rarely contended critical sections where release cost dominates. A caller-supplied host policy provides timed waits and wakes, keeping native/interposed API selection outside util. Linux uses a store release; a missed wake waits up to the current timeout (capped at 2 ms) plus scheduling delay. Sustained contention may be slower than `Spinlock`. The lock must outlive every in-flight `unlock()` call; other hosts use `Spinlock`. |
| `shared_memory.h` | Access to memory that other threads and another process access at the same time at widths of their own choosing, such as guest RAM and a device aperture shared by descriptor. `store_once()` and `load_once()` copy in and out as naturally aligned 1-, 2-, 4- and 8-byte relaxed atomic accesses, so each shared byte is stored or loaded exactly once and a concurrent compare-exchange is never undone by the repeated store a libc `memcpy` may make. `shared_load()`, `shared_store()` and `shared_compare_exchange()` act on one aligned word, with `_word` forms for a width known only at run time. Built on the `__atomic` built-ins over `may_alias` word types rather than `std::atomic_ref`. Not ISO C++: indivisibility against overlapping accesses of other widths is a property of the processor, established for x86-64 only; the header states the contract. |
| `intrusive_list.h` | Bidirectional intrusive linked list with optional parent-pointer tracking. `IntrusiveList<T>` and `IListNode<T>` with O(1) insert/erase. |
| `unique_handle.h` | Move-only RAII ownership for POSIX file descriptors, Win32 handles, and custom handle traits. |
| `intrusive_shared_ptr.h` | Strong-only shared ownership with object-provided ownership hooks, plus atomic `RefCounted<T>` and counter-isolated `RefCountedCacheAligned<T>` storage helpers. `RefCountedNonAtomic<T>` supports non-atomic ownership when all ownership operations, destruction, and count inspection stay on one thread or are externally synchronized across all handles sharing the object. |

### Diagnostics

| File | Description |
|------|-------------|
| `log.h` | Compile-time and runtime configurable logging with named groups (VM, CP). Thread-safe, supports lazy evaluation via lambda forms. Use `Logger::print<GroupId>()` for group-filtered output. |
| `result.h` | No-throw `Result` and `FailureOr<T>` return types for expected failures. |
| `diagnostic.h` | Non-owning diagnostic sinks and stream-style error construction for result-returning APIs. |

### Statistics

`statistics.h` supplies owner-local accumulators and a reusable statistics
registry in the standalone `stats` namespace. The namespace describes the
package; its header-only implementation belongs to the `util` target.
Neither API depends on the simulator, ISA, configuration loader, or plugin
system. The accumulators have no clock or output dependency; callers must
synchronize their shared updates and snapshots.

| Type | Description |
|------|-------------|
| `stats::Counter` | Monotonic `uint64_t` counter. Addition and merging saturate on overflow and retain an explicit overflow flag. |
| `stats::SampledValue` | Current `int64_t` value. An unset value is distinct from an observed zero. It has no implicit merge policy. |
| `stats::SampleSummary` | Mergeable count, sum, minimum, maximum, mean, and population variance. Nonfinite input and arithmetic overflow set an explicit invalid flag. |
| `stats::Histogram` | Fixed, finite, strictly increasing upper bounds with inclusive endpoints and an unbounded final bucket. Each bucket accumulates samples in its own interval over the recorder's lifetime; merging requires identical bounds. |

Construct histogram layouts with `stats::Histogram::create()` before recording.
Updates and successful merges allocate no storage. Snapshot values own their
data, including histogram bounds and counts, and can outlive the accumulator.
`merge()` combines observations from independent accumulators; it is not a copy
operation. Use ordinary copy construction or assignment to duplicate their state.
An empty summary has count zero and placeholder numeric fields. An invalid
summary retains a saturated count of finite samples, but its numeric aggregates
must be treated as unavailable. Neither snapshots nor accumulator merges
establish a concurrency barrier.

For histogram bounds `{0, 4, 8}`, snapshot counts `{2, 2, 2, 1}` describe seven
samples: two in each bounded interval and one above `8` in the unbounded bucket.
The counts are not prefix sums across buckets. `HistogramSnapshot::overflowed`
means at least one bucket counter exceeded `UINT64_MAX` and saturated; a sample
in the unbounded bucket does not indicate overflow. The summary separately
reports count overflow through `SampleSummarySnapshot::count_overflowed`.

The registry and JSONL exporter are also defined inline in `statistics.h`;
consumers need no compiled statistics library. Shared handles use
`util::IntrusiveSharedPtr` with atomic `util::RefCounted` storage. Access the
owned object through `handle->value`. `CounterHandle`, `SampledValueHandle`,
`HistogramHandle`, and `SampleSummaryHandle` retain each concrete metric type;
the registry stores a variant of those handles and reuses matching registrations
without base/derived pointer conversions. `ScopeHandle` and `SessionHandle`
use the same ownership policy. Configuration is copied into immutable shared
storage. Handles can outlive their scopes and sessions, and reference counting
remains atomic when handles are copied or released by different threads.

| Type | Description |
|------|-------------|
| `stats::RegisteredCounter`, `stats::RegisteredSampledValue` | Registered atomic values with owned descriptors and stable shared handles. |
| `stats::RegisteredSampleSummary`, `stats::RegisteredHistogram` | Registered distributions protected by a metric-local mutex. Recording does not allocate. |
| `stats::Scope` | Named collection of metrics with copied attributes, metric selection, and descriptor-conflict detection. |
| `stats::Session` | Registry and output owner. Creates an exclusive JSONL file and exports a final snapshot after producers stop. |
| `stats::Config` | Metric selection, output directory and format, schema identifier, and default measurement domain. |

Generic scopes use caller-supplied keys and display names. Applications can add
JSON metadata to scope, run, and session-end records through metadata writers;
the writers append comma-prefixed JSON members and must not reenter the
registry. `stats::json_string()` escapes string values. Scope writers own
their captures for the scope lifetime. The session adds no background thread;
call `finish(complete)` only after producers are quiescent. Registration conflicts
make the exported snapshot incomplete even when the caller passes `true`.

`stats::RegisteredSampledValue` exports `unavailable` until its first `set()` or
`add()`. An owner that knows a queue starts empty should call `set(0)` when
registering its current value; an unobserved queue must remain distinguishable
from an empty one.
Register these observations with `stats::Scope::sampled_value()`. The exported
metric kind is `gauge`, the standard telemetry term for an instantaneous value.

Rocjitsu's adapter in `rocjitsu/stats/statistics.h` supplies GPU identities,
component/dispatch selection, the dispatch scope limit, build provenance, reset
metadata, and VM completion policy. Those concepts are not part of the generic
utility API.

The default `util.statistics.v1` JSONL output is accepted by
`scripts/rocjitsu-stats.py` for SQLite and CSV conversion. The rocjitsu adapter
adds its own metadata under the also-supported `rocjitsu.statistics.v1` schema.

### Miscellaneous

| File | Description |
|------|-------------|
| `dynamic_loader.h` | Runtime symbol resolution via `dlsym` (Linux) / `GetProcAddress` (Windows). `lookup_symbol<T>()` returns a typed function pointer. |
| `meta_programming.h` | Type traits and concepts: `IsIntegral`, `IsUnsigned`, `IsArithmetic`, `IsVoid`. Also provides `GetOption` for template option extraction and `always_false_v<T>` for deferred static assertions. |

## Usage

All headers are under `lib/util/include/util/` and can be included as:

```cpp
#include "util/log.h"
#include "util/bit.h"
```

Consumers link the `util` interface target in CMake to obtain its include path
and thread dependency. It does not link rocjitsu core libraries.
