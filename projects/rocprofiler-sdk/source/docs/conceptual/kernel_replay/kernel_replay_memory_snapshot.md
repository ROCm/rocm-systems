(kernel-replay-memory-snapshot)=
# Kernel Replay — Memory Snapshot and Restore

Replaying a kernel is only meaningful if every pass sees the same inputs. Kernel replay achieves that
by capturing the replaying agent's device memory before the first pass and writing it back between
passes. This page describes what is captured, what is deliberately excluded, what happens when
capture fails, where the snapshot is kept, how restores choose what to copy, and the limitations
that follow from the capture mechanism.

Implementation lives in `source/lib/rocprofiler-sdk/kernel_replay/memory_snapshot.cpp` (capture and
restore) and `memory_tracker.cpp` plus `utils.cpp` (the allocation inventory).

## Snapshot mechanism

**The snapshot is a full copy; a restore copies what changed.** `snap()` copies every tracked device
allocation owned by the agent, and the module-scope variables, into storage the SDK allocates.
Between passes the SDK writes back the parts the kernel changed, or everything when that is cheaper.

| | What the SDK does |
|---|---|
| Backing store | Device memory first, pinned host memory for what does not fit. A region that does not fit what is left of the device budget is cut on a 16 KiB boundary, and the rest goes to pinned host memory. |
| Budget | By default at most half of the device's memory, leaving the application at least 5% of what is free, and at most half of the host's available memory. A tool can choose the memory through `replay_options` ({ref}`kernel-replay-snapshot-placement`), which drops the SDK's own limits apart from the 5% reserve. |
| Lifetime | With the defaults, the SDK keeps one arena per memory for the agent's later replays, so allocation is paid once, or again when a snapshot outgrows the arena. With `replay_options` flags set, it frees the memory when the replay ends. |
| Copies | Copy kernels the SDK builds for the GPU (`__kernel_replay_*`), which cut regions into 16 KiB tiles. The capture runs before the first pass; each restore is queued in the same packet chain as its pass. |
| Changed-tile detection | The capture keeps a digest per tile. A hashed restore recomputes the digests on the GPU and copies back only the tiles that differ. |
| Without copy kernels for the GPU | The snapshot goes to pinned host memory and is copied with `hsa_memory_copy`; restores are full copies. A tool that allows only device memory gets no replay for that dispatch. |

Snapshots are never spilled to pageable host memory or to disk. The option flags that name those are
reserved and not honored.

### How a restore chooses what to copy

For each replayed dispatch the SDK picks one of three ways to restore, from the pass count, the
snapshot's size, and what earlier dispatches of the same kernel on the same agent changed:

- **Full:** copy everything back before every pass. Used for small snapshots, when no digests were
  kept, and when hashing would move more bytes than it saves.
- **Hash before every pass:** recompute the digests and copy back the tiles that changed. Used when
  a dispatch has two or three passes.
- **Hash once:** after the first pass, hash, restore the changed tiles, and keep their list. Later
  passes restore only that list, and a check after the last pass reports an error if the kernel
  wrote a tile outside the list. This relies on a replayed kernel writing the same memory in every
  pass.

`rocprofv3 --log-level info` logs the choice for each replayed dispatch, with the snapshot's bytes in
device and pinned host memory and the number of tiles a pass changed.
`ROCPROFILER_INTERNAL_REPLAY_RESTORE_FORCE_MODE=auto|full|hash-every-pass|hash-once` overrides the
choice; it is an internal setting for testing.

## Allocation tracking

The tracker maintains an inventory of live device allocations. It is populated by wrappers installed
over four HSA entry points:

| Wrapped function | Table |
|---|---|
| `hsa_amd_memory_pool_allocate` | AMD extension |
| `hsa_amd_memory_pool_free` | AMD extension |
| `hsa_memory_allocate` | core |
| `hsa_memory_free` | core |

Wrappers are installed only for the first library instance; a later instance would capture the
already-installed wrapper as its own chained `next_` pointer and recurse. Recording is gated on a
relaxed atomic flag that is set when a tool configures the kernel replay callback tracing service, so
a run that never uses replay pays only that load plus the chained call.

The inventory itself lives behind a `common::Synchronized` wrapper, so every access goes through
`rlock`/`wlock` rather than a bare mutex.

### Teardown guard

The installed wrappers stay live for the whole process, which means HIP's own `__cxa_finalize` can
call the free wrapper *after* rocprofiler has destroyed the inventory's static object.
`record_alloc()`, `record_free()` and `snap_inventory()` therefore early-out on
`registration::get_fini_status() > 0`. Without that guard they lock a freed mutex, which throws
`std::system_error` into HIP's `noexcept` teardown and aborts the process.

### What is tracked

Each recorded pointer is classified by `query_alloc()`, which queries `hsa_amd_pointer_info` and
keeps the allocation only when it is **coarse-grained and not kernarg**. The exclusions are
load-bearing, not incidental:

| Excluded | Why |
|---|---|
| Kernarg memory | It holds the pointer arguments of kernels. A torn or stale restore landing on kernarg faults the GPU. |
| Host and fine-grained memory | Out of scope for replay and precarious to restore. |
| Executable allocations | HIP places its per-stream and per-graph kernarg pools — and rocprofiler its trace buffers — in the coarse-grained segment with the executable flag, so they would otherwise pass the kernarg check. They hold live kernel arguments and runtime state rather than application data; snapshotting them means a later `restore()` clobbers the in-flight kernargs of a concurrent dispatch. This is filtered from the allocation flags directly, before the `hsa_amd_pointer_info` query. |

Each surviving entry is tagged with its owning agent (`hsa_amd_pointer_info::agentOwner`), which is
what makes snapshots agent-scoped.

## What `snap()` captures

`snap()` produces a snapshot that lists each captured region and where its copy is stored. It
captures two categories:

1. **Tracked allocations** owned by `agent`, as filtered above.
2. **Module-scope `__device__` and `__constant__` variables** exposed as HSA variable symbols to `agent`.

The SDK plans first: it assigns every region to device or pinned host storage against the budgets,
allocates at most one arena per memory, and reads application memory only after every arena it
needs exists. The copy kernels then capture both memories in one batch. Without them, capture is a
device-to-host copy through `hsa_memory_copy`, taken from rocprofiler's captured HSA table so it
uses the original, un-wrapped function.

### Module-scope variables

Module-scope variables are not `hipMalloc` allocations. They live in the loaded executable's data
segment, so the allocation tracker never sees them — yet a kernel that mutates a `__device__` global
would leak that mutation into the next pass. `snap()` therefore discovers them separately: it
iterates the loaded code objects and, for each one, calls `hsa_executable_iterate_agent_symbols` for
the replaying agent, collecting symbols of kind `HSA_SYMBOL_KIND_VARIABLE` along with their device
address and size. Symbols with a zero address or size are skipped, as is anything larger than 1 GiB
(a sanity cap). Internal or static device state that is not exposed as an HSA variable symbol is
not discovered or restored; writes to it can accumulate across replay passes.

Iterating for a specific agent naturally scopes the walk to executables loaded on that agent —
others yield no symbols — which matches `snap()`'s per-agent contract.

This discovery must run at snapshot time rather than at executable-load time, because constant memory
is not necessarily populated when the executable loads.

## Failure handling: an incomplete snapshot declines replay

Capture fails if the snapshot does not fit in the memory the budgets or the tool's options allow,
if an arena cannot be allocated, or if a copy fails. Any of these leaves the snapshot incomplete.

Two whole-snapshot conditions produce the same result. Reserving the inventory metadata can itself
run out of host memory, and HSA may refuse to enumerate the module-scope variables of a loaded
executable. The second matters because a `__device__` global that was never discovered is one that
is never restored, so passes 2..N would read state accumulated by pass 1 and report counters for
inputs that differ from the first pass. Neither is fatal: both log which condition was hit and
decline replay for that dispatch.

The replay loop treats that as a decision point, not an error to push through: restoring a partial
snapshot between passes would write back some regions and leave others carrying a later pass's
mutations, corrupting application data. So on an incomplete snapshot the loop warns, closes the CONFIG
callback sequence, and runs the dispatch **exactly once** with its original completion signal, still
under the agent writer lock. The application sees a normal, un-replayed execution.

## What `restore()` writes back

A restore copies captured memory back to its live device address and reports whether all required
copies succeeded. Which bytes it copies is described under
[How a restore chooses what to copy](#how-a-restore-chooses-what-to-copy). The two categories are
handled differently:

- **Tracked allocations** are re-validated first. The SDK holds the inventory read lock from each
  restore until its pass completes, so a concurrent free cannot race between the check, the write,
  and the pass. For the same reason, tool callbacks must not allocate or free device memory during
  a replay: such a call waits on that lock. If the
  pointer is no longer a live allocation of at least the captured size — freed or reallocated since
  the snapshot — the region is skipped with a warning rather than written to memory that no longer
  belongs to it.
- **Module-scope variables** live in the loaded executable and are always present, so they are
  restored directly.

A failed individual copy returns failure; the replay loop aborts rather than executing another
pass with partially restored memory.

## HIP graphs

HIP graph launches are not replayed. The interceptor warns once (process-wide) and the graph runs
once on the ordinary path. Excluding `graph_launch_active` from the replay gate is what makes that
a graceful decline rather than an abort: snapshot and restore around a graph's runtime-managed
memory and ordering is undefined, so the dispatch is not replayed.

A graph with no other consumers runs un-replayed through the interceptor's fast path. The warning
is emitted once so a large graph workload does not flood the log.

Graph replay is future work.

## Known limitations

Stated plainly, because each one has a concrete cause in the mechanism above.

- **The capture is always a full copy.** Restores copy only changed tiles when the copy kernels and
  digests are available, but every replayed dispatch still captures the whole tracked footprint;
  see [Snapshot mechanism](#snapshot-mechanism).
- **A replayed kernel must write the same memory in every pass** for a restore that reuses the
  first pass's list of changed tiles. The SDK checks after the last pass and reports an error if it
  did not.
- **Virtual-memory mappings are not tracked.** The tracker wraps only the four allocate and free
  entry points listed above, plus the `hsa_amd_pointer_info` query used to classify them. It does not
  wrap `hsa_amd_vmem_map` / `hsa_amd_vmem_unmap` or any other part of the virtual-memory API. (Those
  functions do appear in the SDK's HSA API *tracing* tables, but that is a separate mechanism and
  does not feed the replay inventory.) Anything that becomes addressable through a `vmem` mapping
  rather than through one of the wrapped allocations is therefore invisible to the snapshot — which
  covers **`hipMallocAsync` and other pool-backed, stream-ordered allocations**. A kernel that writes
  such a buffer will not have those writes reverted between passes.
- **Async SDMA copies are not fenced by the replay window.** `hsa_amd_memory_async_copy` and its
  variants are not kernel dispatches, so they bypass both the AQL queues and the per-agent replay
  gate. The source marks serializing them as a follow-up. See
  [Concurrency and isolation](kernel_replay_concurrency_and_isolation.md#what-is-not-isolated).
- **Coarse-grained device memory only in the tracker.** Kernarg, host, fine-grained and executable
  allocations are excluded by design, as is unified and managed memory. Detected argument pointers
  to memory outside the snapshot cause the dispatch to run once without replay. Pointer discovery
  is best effort: indirect pointers and some aggregate fields can be missed, allowing writes
  outside the snapshot to accumulate across passes. Scalar values can also cause false declines.
- **Kernarg-buffer access fails closed.** If the allocation extent cannot be verified or the buffer
  cannot be copied safely for inspection, the dispatch runs once without replay.
- **Selected runtime copy/fill kernels bypass argument checks.** Overlapping copies are not
  detected and may not be repeatable.
- **HIP graph launches are not replayed** (warn once, run once), as described above.
- **Only single-packet, single-dispatch submissions are replayed.** The replay gate requires exactly
  one packet in the batch and exactly one dispatch packet in it; anything else takes the normal path.
- **The snapshot needs memory as large as the tracked device footprint**, in device memory and
  pinned host memory, for the lifetime of the replay, and with the defaults the SDK keeps it between
  replays. A snapshot that does not fit is declined. An application that allocates device memory as
  it runs competes with a snapshot kept on the device.
- **Capture cost scales linearly with the tracked footprint**, once per replayed dispatch, so a
  short kernel over a large footprint can still spend more time in the capture than in its passes.

## Source reference

All paths are relative to `projects/rocprofiler-sdk/`.

| Component | File | Symbol |
|---|---|---|
| Snapshot capture | `source/lib/rocprofiler-sdk/kernel_replay/memory_snapshot.cpp` | `snap()` |
| Module-variable discovery | `source/lib/rocprofiler-sdk/kernel_replay/memory_snapshot.cpp` | `discover_module_variables()`, `collect_module_variable()` |
| Restore | `source/lib/rocprofiler-sdk/kernel_replay/memory_snapshot.cpp` | `restore()` |
| Snapshot types | `source/lib/rocprofiler-sdk/kernel_replay/memory_snapshot.hpp` | `device_snapshot_t`, `mem_block_t` |
| HSA hook installation | `source/lib/rocprofiler-sdk/kernel_replay/memory_tracker.cpp` | `memory_tracker_init()` |
| Allocation recording | `source/lib/rocprofiler-sdk/kernel_replay/memory_tracker.cpp` | `record_alloc()`, `record_free()` |
| Agent-scoped inventory | `source/lib/rocprofiler-sdk/kernel_replay/memory_tracker.cpp` | `snap_inventory()` |
| Trackability classifier | `source/lib/rocprofiler-sdk/kernel_replay/utils.cpp` | `query_alloc()` |
| Untracked-argument guard | `source/lib/rocprofiler-sdk/kernel_replay/untracked_memory.cpp` | `can_replay_dispatch()`, `scan_kernarg()` |
| Argument layout from metadata | `source/lib/rocprofiler-sdk/code_object/hip/code_object.cpp` | `get_metadata_from_executable()` |
| Tracking activation | `source/lib/rocprofiler-sdk/callback_tracing.cpp` | `rocprofiler_configure_callback_tracing_service()` |
| Snapshot-declined fallback | `source/lib/rocprofiler-sdk/hsa/queue.cpp` | `snapshot.ok` branch in `WriteInterceptor` |
| HIP graph warn-once + run-once | `source/lib/rocprofiler-sdk/hsa/queue.cpp` | `_warned_graph_replay`; `graph_launch_active` excluded from the replay gate |
| Tests | `source/lib/rocprofiler-sdk/kernel_replay/tests/` | `snap_restore.cpp`, `snap_kernels.{hpp,cpp}` |
