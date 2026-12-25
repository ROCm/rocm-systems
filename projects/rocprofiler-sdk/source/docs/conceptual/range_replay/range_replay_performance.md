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

A range that declines at entry (`roctxRangePushA` or `rocprofiler_range_replay_begin`) takes no
snapshot and runs no extra pass, and one that declines after a pass stops there. A declined range is
therefore dramatically *faster* than a replayed one.

A harness that only timed the application would read a newly introduced decline --- a regression that
made ordinary ranges ineligible --- as a large improvement, and go green. So measure a range only
alongside proof that it was replayed: assert that every range reached `CLOSE` with status `REPLAYED`
and reported the dispatch count the application issued.

When no range-replay tool is loaded (or when a tool opts a range out), `roctxRangePushAReplayable`
takes a fast path: it dispatches to the ROCTx table, sees a null jump-buffer pointer, and returns
the nesting level without calling `__sigsetjmp` or taking any snapshot. `test-range-replay-host-roctx-perf-notool`
and `test-range-replay-host-roctx-perf-replay` verify that zero-replay fast-path overhead and
function-call vs. macro per-pass parity.

## Interpreting a slowdown

1. Check whether the footprint changed. Both the once-per-range and the per-pass costs move with the
   tracked inventory, so a change in what the memory tracker considers live moves them without any
   replay regression.
2. Check how many bytes of host memory the application registers (`roctxTrackHostMemory` /
   `rocprofiler_range_replay_host_track_memory`). Each registered region is copied at range entry
   and again before every pass.
3. Check whether another GPU is running a long kernel. Host replay fences every GPU's compute queues,
   so a long kernel elsewhere holds the range in the fence until it finishes or the fence timeout
   (`ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`) declines the range with `FENCE_TIMEOUT`.
4. Rerun with `ROCPROFILER_LOG_LEVEL=info` and compare the entry line against a good run: a change in
   the snapshot time points at the shared snapshot code, a change in the fence time at other GPU
   work.
