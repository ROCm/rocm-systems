(range-replay-soundness)=
# Range Replay — Soundness and Declining

Re-executing a range is only meaningful if the passes are comparable to each other and to the
application's own execution. That requires the range to be **self-contained under the snapshot's
coverage**: everything the range's dispatches read is either captured by the device-memory snapshot
(and the registered host regions) taken at range entry, or unchanged across passes.

The SDK cannot make that true — it would have to constrain the application. What it can do is check
the conditions it is able to observe, and *decline* a range that fails one. This page covers what is
checked and why, what the checks cannot see, and the optional verification that catches the
remainder.

This page is the packet path. Host replay does not record packets, so the one-queue, one-agent, graph, and own-thread-copy rows do not apply to it. Its decline table is on [Host range replay](range_replay_host.md).

A decline is not an error and not a warning the tool has to hunt for. The application's own
execution of the range is forwarded unmodified in every case; a decline only means the extra passes
are skipped, and the reason arrives as the `CLOSE` callback's `status`.

Extra passes exist only for host replay (see [Host range replay](range_replay_host.md)). The SDK
does not record dispatch packets and does not re-submit them, so the packet-level conditions that
older revisions of range replay checked (one queue and one agent, no graph launch, a record budget,
kernarg layout) do not exist.

## What has to hold

| Requirement | Why | How it is handled |
|---|---|---|
| No device work from outside the range's own thread | Another thread's dispatch or copy writes state the range does not produce, and a restore would race with it or erase it | declined |
| Free device memory you allocate inside the range, and leave pre-existing tracked allocations in place | The snapshot names specific base pointers, sizes, and lifetimes. A leak, a free of an entry allocation, or a reused address means a restore would write into memory the application has repurposed. See [Free the device memory you allocate](#free-the-device-memory-you-allocate) | declined |
| Code stays loaded, and its module variables are in the snapshot | An unload frees code and invalidates the addresses of executable globals; a code object first loaded inside the range has `__device__` / `__constant__` globals the snapshot never saw | an unload declines; a first-pass load warns and those globals are not rewound |
| All GPU work is complete at every fence | A restore must not race a kernel or copy still running | fenced on every GPU queue; the range declines when the fence timeout runs out |
| The dispatch path is one the SDK can see | The SDK counts dispatches and detects foreign ones through queue interception | queue interposition declines |
| Everything read is in the snapshot | Unified memory, unregistered host memory, and host-side state are not captured | **not checkable** — see the divergence check |

## The decline decision table

Eligibility lives in `range_record_t` (`range_replay/range_state.cpp`), which is deliberately free of
GPU dependencies so the table below can be unit tested directly.

| Condition | Status | Detected at |
|---|---|---|
| Tool asked for replay, application did not arm the jump | `HOST_JMP_NOT_SET` | `begin` |
| Queue interposition is enabled | `UNSUPPORTED_QUEUE_PATH` | `begin` |
| Another thread dispatches to any GPU while a host range is open | `CONCURRENT_DISPATCH` | cross-thread, folded in |
| A fence still has GPU work running when the fence timeout runs out | `FENCE_TIMEOUT` | `begin`, end of each pass |
| Another thread copies into device memory while a host range is open | `MEMORY_COPY_IN_RANGE` | cross-thread, folded in |
| Any code object is unloaded while a host range is open | `CODE_OBJECT_CHANGED_IN_RANGE` | cross-thread, folded in |
| Device allocation created or freed across a pass, including a free followed by an allocation at the same address | `ALLOCATION_CHANGED_IN_RANGE` | end of each pass |
| The entry snapshot could not be captured | `SNAPSHOT_FAILED` | `begin` |
| Nothing was dispatched in the application's own run | `NO_DISPATCH` | `end` |
| Tool asked for one pass or none | `NO_PASS_COUNT` | `end` |

**First reason wins.** A declined range stops counting dispatches, and a later observation cannot
mask the original cause.

The observed dispatch count is kept across a decline, because "how many dispatches were in this
phase" is still what the tool wants to report.

## Free the device memory you allocate

This rule is the same for packet replay and host replay. Device memory allocated inside a pass must
be freed before that pass ends. A tracked device allocation that already existed when the range
opened must still be allocated at the end of the pass, at the same address, size, and lifetime.
`allocations_match` compares the live inventory with the entry snapshot. A leak, a free of a
pre-existing buffer, or a reallocation of the same pointer declines
`ALLOCATION_CHANGED_IN_RANGE`. CLOSE carries that status. The application's own run is left as it
finished, and the restore does not run.

A `hipMalloc` / `hipFree` pair inside the pass meets the rule, because the allocation is gone when
the check runs. A pool that keeps the block after free, such as `hipMallocAsync`, does not.

Registered host memory is a different lifetime. A region passed to
`rocprofiler_range_replay_host_track_memory` must stay valid until the range closes. Host replay's
contract for that, and for host memory that was never registered, is on
[Host range replay](range_replay_host.md#free-the-device-memory-you-allocate).

## Cross-thread declines

Three of the conditions above are observed by a thread that does not own the range: a foreign
dispatch, an async copy writing device memory, and a code object unload. None may touch the owning
thread's `range_record_t` — it is single-threaded by construction, which is what keeps the dispatch
path cheap.

Instead each open range publishes a small `external_decline_t` channel (one atomic) into a
process-wide registry. Only host-replay ranges are matched: they snapshot every GPU agent, so an
event on any agent breaks them, while a range the tool did not open for host replay is never
replayed and has nothing to invalidate. A foreign observer compare-exchanges its reason into that
channel, and the owning thread folds it into the record the next time it counts a dispatch and
again at close. The compare-exchange is what gives "first reason wins" across threads for free.

A device write from the range's own thread is not a decline: it is part of the program a host range
re-executes. It is only counted, so that the pass loop can tell a copy the tool's callbacks
submitted after the fence from one the application made.

Unregistration happens *before* the final fold at close, so no reason can be published into a channel
nobody will read.

The whole mechanism is fronted by a process-global count of open ranges, read as a relaxed atomic.
A run in which no thread has a range open pays exactly one load on the dispatch path and one on the
copy path.

## The replay window

`rocprofiler_range_replay_end()` runs the following on the calling thread, which blocks for the
duration of each pass boundary:

```text
PASS PHASE_EXIT (for a re-executed pass), then ask the tool whether to continue
fence every GPU queue (one deadline over all queues and agents)
verify the tracked allocation set still matches the entry snapshot's
take the per-agent WRITER locks, in agent order
  re-fence anything a callback submitted, then re-read the decline channel
  restore(entry snapshot) and the registered host regions
release the per-agent WRITER locks
PASS PHASE_ENTER
siglongjmp into the application, which runs the range's code again
... end() is reached again ...
```

When the tool says stop, or the pass count is reached, the optional digest comparison runs and
`CLOSE` is delivered instead of the restore.

The per-agent writer lock is the replay window: ordinary dispatches take the matching reader lock on
the submit path, so a dispatch from another thread cannot slip between the fence and the restore.
The writer locks are held only across the restore. They are not held across the fence or the tool
callbacks, because the fence needs a queue lock that a foreign submitter can hold while it waits for
the reader lock, and a callback that submits on this thread would wait for its own writer lock. GPU
work a callback submitted after the fence is caught by a per-agent submit epoch and fenced again.

There is one snapshot. The **entry** snapshot is what each pass rewinds to. No exit snapshot is
taken or restored: the last pass re-ran the host code as well, so host and device state at the end
are consistent with each other and the application continues from them.

A failed `restore()` is fatal rather than a decline. A partial host-to-device copy leaves device
memory in a state that is neither the application's nor the snapshot's, and continuing would hand
that corruption to the application. This matches kernel replay's convention for the same situation.

## The divergence check

The checks above cover interference the SDK can see. They cannot cover a range that reads state the
snapshot does not capture — unified or managed memory, fine-grained or unregistered host memory,
virtual-memory-mapped allocations, or a value the host recomputed inside the range from state nobody
registered. Such a range passes every check and is replayed, and its passes quietly describe
different inputs.

Setting `ROCPROFILER_RANGE_REPLAY_VERIFY` turns on a check for exactly that residue. After the
application's execution the SDK hashes each snapshot region (FNV-1a) and each registered host
region, and again after the final replayed pass, and reports how many regions differ as the `CLOSE`
callback's `divergence_count`.

Regions are ordered by device address before hashing, because the allocation inventory itself is
unordered and the two snapshots must compare positionally. A region-count mismatch is reported as
fully divergent rather than as a partial comparison.

A non-zero `divergence_count` means the final pass did not reproduce the application's result from
the same starting memory, so the range is not self-contained under the snapshot's coverage and its
per-pass measurements describe different inputs. It is a diagnostic, not a decline: by the time it is
known, the passes have already run. The intended use is to validate a range once during tool
development, then leave the check off.

It is deliberately one-sided. Zero divergence does not prove the range was self-contained — a range
could read uncaptured state that happens not to change the captured regions. Non-zero divergence
proves it was not only when the range's kernels are bitwise deterministic. The comparison is
byte-exact, and some kernels produce different bytes from identical inputs: floating-point atomics
(including the hardware atomics `-munsafe-fp-atomics` selects), and reductions or split-K GEMMs whose
summation order follows wave scheduling. For such a range, divergence is expected even when the
range is self-contained, so validate with deterministic kernels, or with the non-deterministic ones
configured to be deterministic, before trusting the check.

## What the compiler and runtime add

A kernel touches more state than the buffers its source names. The compiler and the HIP runtime add
state of their own, and each piece is covered, declined, or outside what range replay can see:

| State | Where it lives | How it is handled |
|---|---|---|
| Module variables (`__device__`, `__constant__`) | The loaded executable's data segment, not a tracked allocation | Captured: the snapshot enumerates every loaded executable's variables when it is taken |
| Code objects loaded inside the range | A new executable. HIP loads a module lazily on its first launch, and JITs (hipRTC, Triton) load at run time | A load during the application's own run warns, and that code object's module variables are not rewound; launch each kernel once before the range. Unloading any code object declines (`CODE_OBJECT_CHANGED_IN_RANGE`) |
| Kernel arguments | A kernarg block the application's launch fills | Not held by the SDK: each pass is the application launching its kernels again, so it builds its own arguments |
| `printf` | Host memory the runtime names in a hidden argument. The compiler picks the path: with `-mprintf-kind=hostcall`, HIP's default, a host thread prints each call while the kernel runs; with `-mprintf-kind=buffered`, the runtime clears a host buffer before the launch and prints it after the kernel completes | **Not handled.** Re-executed passes run the calls again. With hostcall `printf`, every pass prints again. With buffered `printf`, the output is printed after each kernel completes, as it is for the application's own run. Kernel replay differs: its passes run before that drain, so buffered output appears once per pass |

In practice: run a range once before measuring it, so lazily loaded modules are already resident when
it opens, and keep kernels that call `printf` out of ranges.

Replay passes run inside `end()`, after the application's own execution of the range, so GPU event
timings the application records inside the range during pass 0 are unaffected. Kernel replay differs
here: its passes run before a dispatch's completion signal fires, which stretches event-based
timings, and those are what autotuners (Triton's autotuner, PyTorch TunableOp, MIOpen's find mode)
measure. Host timers that span `end()` do include the replay window.

## Other tools that intercept queues

rocprofiler-sdk installs its queue wrappers before it hands the HSA API table to tools registered
with `rocprofiler_at_intercept_table_registration`. A tool that then replaces `hsa_queue_create` or
`hsa_amd_queue_create` with its own `hsa_amd_queue_intercept_create` call, instead of calling the
entry it replaced, takes those queues away from the SDK. kerncap does this to capture dispatches. No
queue-based service, range replay included, sees dispatches on those queues, so every range closes
with `NO_DISPATCH`. Run such a tool in a separate process from range replay.

## Source reference

All paths are relative to `projects/rocprofiler-sdk/`.

| Component | File | Symbol |
|---|---|---|
| Eligibility table | `source/lib/rocprofiler-sdk/range_replay/range_state.cpp` | `range_record_t::decline()` |
| Dispatch counting hook | `source/lib/rocprofiler-sdk/range_replay/range_state.cpp` | `note_submission()` |
| Cross-thread declines | `source/lib/rocprofiler-sdk/range_replay/range_state.cpp` | `note_foreign_dispatch()`, `note_device_write()`, `note_code_object_unload()`, `fold_external_decline()` |
| Unload hook | `source/lib/rocprofiler-sdk/code_object/code_object.cpp` | `executable_destroy_internal()` |
| Open-range fast gate | `source/lib/rocprofiler-sdk/range_replay/range_state.cpp` | `any_range_open()` |
| Entry snapshot, pass loop and restore | `source/lib/rocprofiler-sdk/range_replay/host_replay.cpp` | `host::enter_range()`, `host::finish_pass()` |
| Divergence hashing | `source/lib/rocprofiler-sdk/range_replay/digest.cpp` | `hash_bytes()`, `count_divergent()`, `snapshot_digests()` |
| Replay window and queue fence | `source/lib/rocprofiler-sdk/hsa/replay_window.cpp` | `replay_barrier_and_wait()`, `agent_replay_mutex()` |
| Snapshot and restore | `source/lib/rocprofiler-sdk/kernel_replay/memory_snapshot.cpp` | `snap()`, `restore()` |
