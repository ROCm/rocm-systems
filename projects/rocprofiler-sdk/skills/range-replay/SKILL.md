---
name: range-replay
description: Collects several hardware counter groups over a marked phase of an AMD GPU application (a time step, solver iteration, or training step) in a single run using rocprofv3 range replay (beta), then checks that the passes matched and analyzes the counters. Use when the user wants counters for a whole phase whose kernels feed each other, or when a phase has many launches so that per-kernel kernel replay would be costly.
---

# Range Replay

`rocprofv3 --replay-mode range-host` runs a phase the application marks with two macros several times inside one run. Before the first pass it snapshots GPU memory and registered host memory. Between passes it restores that state and jumps back to the begin marker, so each pass collects one counter group over the same inputs. The application's own copies, streams, and host code run again on every pass.

Range replay is experimental. Its SDK header is `rocprofiler-sdk/experimental/range_replay.h`, and the flags can change. This skill describes the planned behavior in the range replay user guide (`using-range-replay-rocprofv3.rst`). Confirm that the installed `rocprofv3` supports it before you use it.

## Prerequisites

- A ROCm install with an AMD GPU (`amd-smi` lists at least one device).
- The range replay feature is present: `rocprofv3 --help | grep -- --replay-mode` must list `range-host`. If it does not, this build cannot run range replay. Use kernel replay or application replay instead (see the rocprofv3 skill's counter-collection reference).
- The application source can be changed, and the phase can follow the rules below. If not, use application replay or kernel replay.
- Python 3 for the analysis script (standard library only).

## Choose the replay mode

| Situation | Use |
| --- | --- |
| One kernel launch is the unit of interest, and the program can't change | Kernel replay |
| The phase has many launches, and the kernels of the phase read each other's output | **Range replay** |
| The phase talks to another process, or its code can't follow the rules below | Application replay |
| The phase's communication cannot be separated from its compute (MPI, collectives) | Application replay |

Range replay snapshots once per phase. Kernel replay snapshots once per kernel launch, so the saving grows with the number of launches in the phase.

## Mark the phase

Add two macros around the phase in the same function on the same thread, and register host memory the phase reads or writes:

```cpp
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <setjmp.h>

rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
hipDeviceSynchronize();
rocprofiler_range_replay_host_track_memory(host_buffer, bytes);   // before the begin marker
ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(1, status);
time_step();                       // runs once per counter group
hipDeviceSynchronize();
rocprofiler_range_replay_end();    // jumps back for each extra group, then returns
```

Follow the rules in [resources/host-contract.md](resources/host-contract.md) before you run. The main ones:

- Wait for all GPU work on every device the phase uses, before the begin marker and before the end call. `hipDeviceSynchronize` on each device is the usual call.
- No C++ object with a destructor is alive across the end call. Put such objects in a nested block or in a function the phase calls.
- Launch every kernel of the phase once before the measured phase, so modules are loaded and first-use allocations happen before the snapshot.
- Once-only work, such as writing a file, goes on pass 0. Use `rocprofiler_range_replay_get_host_pass()` to check the pass.
- No other thread launches kernels or copies into device memory while the phase is open.

## Collect

Use one `--pmc` per group. The number of passes equals the number of groups.

```bash
rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
          --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
          --replay-mode range-host --kernel-replay-beta-enabled \
          --output-format json -d range_out -o run -- ./app
```

- `--kernel-replay-beta-enabled` is required with `--replay-mode range-host`.
- Put a stable counter such as `SQ_WAVES` in every group, so the passes can be compared.
- `--att`, `--spm`, and PC sampling are rejected with range replay. Collect them in a separate run without the replay flags. Without a replay mode the phase runs once, so the trace covers the whole run.
- Do not use `--replay-mode range` for this. The guide says that mode runs the phase once and collects only the first group.
- Use JSON output: each counter record carries `replay_pass`. CSV has no pass column.
- Turn on `ROCPROF_RANGE_REPLAY_VERIFY=1` for one run when the phase is meant to be deterministic. It hashes device and registered host memory after pass 0 and after the last pass, then reports `divergence_count` on close. A non-zero count means the passes saw different inputs. The check is byte-exact, so kernels with floating-point atomics or order-dependent reductions can show a difference even when they are correct.

## Verify

```bash
python3 <this-skill-dir>/scripts/show_range_passes.py range_out/run_results.json -o range_report.md
```

The report prints one row per launch and pass, then findings:

- **Different numbers of launches per pass, or a launch missing from a pass.** The passes did not repeat the same work, so their counters cannot be compared. Check the rules in the host contract, and that no other thread launches work during the phase.
- **No counter shared by every pass.** Nothing was compared. Add `SQ_WAVES` to every group and re-run.
- **A shared counter differs between passes.** Passes must start from the same state. Check for host memory the phase changes but did not register, and for memory the snapshot does not restore (unified, managed, `hipMallocAsync` pools, fine-grained memory). Do not use the counters from that phase until this is resolved.
- **Only one pass recorded.** Either only one group was given, or the phase was declined. A declined phase runs once with no error and no reason in the counter file. Check the profiler's stderr and the rules in [resources/host-contract.md](resources/host-contract.md#when-a-phase-is-declined).

Only interpret counters after the verification is clean. Then use the rocprofv3 skill's counter-collection reference to explain memory-bound, latency-bound, or compute-bound behavior for each kernel of the phase.

## Procedure Checklist

1. confirm the prerequisites, including that `rocprofv3 --help` lists `range-host`
2. decide that range replay fits, not kernel or application replay
3. mark the phase, register its host memory, and check the rules in the host contract
4. run once without profiling and keep the output, so you can compare it with the profiled run
5. collect with `--replay-mode range-host --kernel-replay-beta-enabled --output-format json`, and one `--pmc` per group, with `SQ_WAVES` in each
6. run `show_range_passes.py` and fix any finding before using the numbers
7. compare the application's output with the unprofiled run
8. give the user the counters, the pass count, any declined phases, and the evidence for each conclusion

## Misc. Tips

- The last pass is not restored, so the application keeps the results of that pass. The application's output should match the unprofiled run.
- Pass count is fixed when the range opens, and it equals the number of groups. Every GPU in the phase needs the same groups.
- A phase opened while `roctxProfilerPause` has stopped counter collection asks for one pass. Kernel replay decides this per dispatch; range replay decides once at the marker.
- Clocks and caches are not pinned or flushed between passes. A later pass can hit in cache that an earlier pass filled. Pin the performance level when comparing groups.
- A large snapshot makes the run slow. Shrink the phase until the snapshot is small next to the phase's runtime.
- When the guide and `rocprofv3 --help` disagree, trust the installed tool.
