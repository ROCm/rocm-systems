(range-replay-performance)=
# Range replay performance

Range replay's cost model is the reason the service exists: a phase of many dispatches pays the
replay window's cost once, not once per dispatch.

## The cost model

A host-replayed range pays three kinds of cost:

| Cost | Scales with | Paid |
| --- | --- | --- |
| Fence of every compute queue, entry snapshot of the tracked inventory on every GPU agent, copy of each registered host region | Tracked device memory footprint, registered host bytes | Once per range |
| Fence, restore of the entry snapshot, and `memcpy` of each registered host region before each extra pass | Tracked device memory footprint, registered host bytes | Once per pass |
| Execution of the application's own code for the range | The range's own runtime | Per pass, at the application's own speed |

Kernel replay opens a window per dispatch, so a phase of `K` dispatches pays the window cost and
the per-pass restores `K` times. Range replay opens one window for the whole range and pays them
once. That difference is the service's entire justification, and it grows with `K`.

It also means the two services are not interchangeable at small `K`. For a single dispatch the two
do the same work, and range replay adds the fences for no benefit. The win begins as soon as a range
holds more than one dispatch and increases from there.

Size ranges so the snapshot is small relative to the range's runtime. A range of microseconds over a
multi-gigabyte footprint spends nearly all its time in the restore.

## What range replay shares with kernel replay

Range replay takes and restores its snapshots with kernel replay's snapshot code
(`kernel_replay/memory_snapshot`). Anything that makes a kernel replay snapshot or restore cheaper
--- fewer regions captured, cheaper host staging, faster copies --- lowers range replay's per-range
and per-pass costs the same way, with no change on the range replay side.

Two differences from kernel replay matter when changing the shared snapshot code:

- Host replay snapshots every GPU agent, not one, and keeps the snapshots until the range closes. A
  snapshot is captured with `snap(hsa_agent_t)`, which stores it in one arena of pinned host memory
  and frees that arena when the snapshot is destroyed. A range keeps no snapshot memory once it
  closes, so every range allocates its arenas again.
- The divergence check reads the snapshots' copies from the host, which is why range replay stores
  them in pinned host memory. A snapshot stored in device memory would have to be read back, or
  hashed on the device, before the check could compare it.

### Reading the phase timings

With `ROCPROFILER_LOG_LEVEL=info`, each host range logs one line when its entry snapshot is taken:

```text
range replay: host range <id> entry: fence <t> ms, snapshot <t> ms (<bytes> device bytes on <n> agents,
    <bytes> host bytes in <n> regions)
```

With `ROCPROFILER_LOG_LEVEL=trace`, each pass boundary also logs how long its restore took:

```text
range replay: host range <id> restore before pass <n>: <t> ms
```

The entry line is the once-per-range cost. The restore lines are the per-pass cost and grow with the
pass count.

## Why a declined range cannot be timed

A range that declines at `begin` takes no snapshot and runs no extra pass, and one that declines
after a pass stops there. A declined range is therefore dramatically *faster* than a replayed one.

A harness that only timed the application would read a newly introduced decline --- a regression that
made ordinary ranges ineligible --- as a large improvement, and go green. So measure a range only
alongside proof that it was replayed: assert that every range reached `CLOSE` with status `REPLAYED`
and reported the dispatch count the application issued.

## Interpreting a slowdown

1. Check whether the footprint changed. Both the once-per-range and the per-pass costs move with the
   tracked inventory, so a change in what the memory tracker considers live moves them without any
   replay regression.
2. Check how many bytes of host memory the application registers (via `roctxTrackHostMemory` or
   `rocprofiler_range_replay_host_track_memory`). Each registered region is copied at entry and
   again before every re-executed pass.
3. Check whether another GPU is running a long kernel. Host replay fences every GPU's compute queues,
   so a long kernel elsewhere holds the range in the fence until it finishes or the fence timeout
   (`ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`) declines the range.
4. Rerun with `ROCPROFILER_LOG_LEVEL=info` and compare the entry line against a good run: a change in
   the snapshot time points at the shared snapshot code, a change in the fence time at other GPU
   work.

## Closed-form model

Write `P` for the total pass count (`pass_count_cb`, counting the application's own run as pass 0),
`K` for the dispatches inside the range, and `B` for the tracked device bytes on the agents the
range snapshots.

**Kernel replay** opens a snapshot/restore window once per dispatch:

```text
T_kernel(P, K, B) = K * (T_window_k(B) + (P - 1) * T_restore(B)) + K * P * t_kernel
```

**Host range replay** does not record packets and does not take an exit snapshot. It snapshots every
GPU agent once per range, because the range may use any of them. `A` is the time of one execution of
the application code inside the range (marked with `roctxRangePushA` / `roctxRangePop` or the
optional `#ifdef`-guarded macro front-end). `B_h` is the sum of the registered host region sizes,
not the size of their union: overlapping registrations are separate copies, newest first, so each
byte ends on its earliest capture and the copy cost is the sum.

```text
T_host(P, B, B_h, A) = T_entry + (P - 1) * (T_fence + T_restore(B) + T_restore_host(B_h) + A)

T_entry = T_fence + T_snapshot(B) + T_capture_host(B_h)
```

When kernels are cheap next to the device snapshot and `B_h` is small, `T_kernel / T_host` scales
with `K` because host range replay pays the snapshot/restore window once per range rather than once
per dispatch. `T_fence` is a barrier on every compute queue, plus the dispatch-handler drain.
Asynchronous copies and non-compute queues are not waited on here; the application synchronizes
those before range entry and before range exit. A tool callback that submits after that barrier is
caught by the per-agent submit epoch: the writer locks are dropped, the queues are fenced again, and
the epochs are re-checked, at most 8 times, then the range declines `CONCURRENT_DISPATCH`. A range
whose application has already synchronized pays one fence. The passes run at the application's own
speed, overlapping streams included, which is why `A` can be smaller than `K * t_kernel`.

Registrations do not carry from one range to the next. A loop of `R` ranges pays `T_capture_host`
once per range.

### Host-region term, measured without a GPU

`T_snapshot` and `T_restore` move device memory and are what `ROCPROFILER_LOG_LEVEL=info` phase lines
and GPU perf tests report. The host terms are ordinary copies, and were measured by repeating the
same operations the implementation uses: `vector::assign` of the source bytes for capture, and
`memcpy` back for restore. Overlap was checked against the earliest-capture rule (0 mismatched
bytes).

| Bytes | Capture | Restore |
| --- | --- | --- |
| 4 KiB | 0.14 µs | 0.03 µs |
| 64 KiB | 1.3 µs | 1.2 µs |
| 1 MiB | 37 µs | 34 µs |
| 8 MiB | 0.76 ms (11 GB/s) | 0.52 ms (16 GB/s) |
| 32 MiB | 11 ms (3.1 GB/s) | 2.1 ms (16 GB/s) |

Capture of a fresh buffer pays the allocator, which is why 32 MiB capture is much slower than the
restore of a buffer the range is already holding. Per-pass cost is the restore column. Once the
region misses cache, restore is about **16 GB/s** on this CPU (Intel Xeon, 8 threads, no GPU). A
registered struct or a boundary row of a few kibibytes is under a microsecond and disappears next
to a device snapshot. A multi-megabyte host region is a real per-pass copy, and overlap multiplies
it: three nested regions covering 1 MiB copied 2.25 MiB.

A single straight line through those rows is the wrong model. The 4–64 KiB rows are cache-resident;
the 8–32 MiB restore rows are DRAM. Use the row closest to the region size, or 16 GB/s for a host
region large enough to miss cache.

### Submit-path lookup

With range replay or kernel replay configured, every dispatch looks up its agent's replay state.
The hit path compares a thread-local agent id and returns the cached state. A model of that hit,
a volatile load plus a compare, measured **0.25 ns**. The previous exclusive map lock, modeled as
`std::shared_mutex` plus `unordered_map::find`, measured **16 ns**. The hit is the common case:
a thread that keeps submitting to the same agent never takes the map lock. A new agent still takes
it, once.

### Recording timing samples

A host range that declines after entry has already paid `T_entry`, so a declined sample is still the
wrong thing to record as a speedup. Always store a timing sample only when `CLOSE` says `REPLAYED`.
