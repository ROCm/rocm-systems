---
name: range-replay
description: >-
  Collects multiple hardware counter groups over a marked phase of an AMD GPU application
  (time step, solver iteration, or training step) in a single run using rocprofv3 /
  ROCprofiler-SDK range replay (experimental), emphasizing the function-based ROCTx API
  (roctxRangePushA, roctxRangePop, roctxTrackHostMemory) with the removable
  ROCPROFILER_RANGE_REPLAY_HOST_BEGIN macro as a side option. Use when the user wants counters
  for a multi-kernel phase whose kernels feed each other, wants lower snapshot overhead than
  per-dispatch kernel replay, or needs to diagnose range replay declines and divergence.
---

# Range Replay

Range replay re-executes a marked phase of an application's own code several times inside one
process run. Before pass 0, the SDK fences all GPU compute queues and snapshots tracked device
memory on every GPU agent plus any host memory the application registered. Between passes it
restores that entry snapshot and `siglongjmp`s back to re-run the phase, so each pass collects a
different counter group (or custom tool service) over identical inputs while preserving the phase's
streams, copies, memsets, HIP graphs, balanced allocations, and host computation.

Range replay is **experimental**. The primary application API is `<rocprofiler-sdk-roctx/roctx.h>`
(`roctxRangePushA`, `roctxRangePop`, `roctxTrackHostMemory`), and the tool-side SDK header is
`<rocprofiler-sdk/experimental/range_replay.h>`. Confirm that the installed `rocprofv3` supports
range replay before invoking it from the CLI.

## Prerequisites

- A ROCm install with an AMD GPU (`amd-smi list` or `rocminfo | grep gfx`).
- For `rocprofv3` CLI collection: confirm `rocprofv3 --help | grep -- --replay-mode` lists
  `range-host`. If not, this build only has SDK/tool support or lacks range replay; fall back to
  kernel replay or application replay (see the `rocprofv3` skill's counter-collection reference).
- For primary function-based ROCTx replay: x86-64 Linux with GCC or Clang, built against the
  replay-aware `<rocprofiler-sdk-roctx/roctx.h>` without `-DROCTX_DISABLE_RANGE_REPLAY`, linking
  `librocprofiler-sdk-roctx`.
- Python 3 for `scripts/show_range_passes.py` (standard library only).

## Choose the replay mode

| Mode | Replay unit | Snapshots | Source changes | Best fit |
| --- | --- | --- | --- | --- |
| **Range replay** | Marked phase (kernels, copies, graphs, host code) | Once per phase (every GPU + registered host memory) | Add `roctxRangePushA` / `roctxRangePop` (+ `roctxTrackHostMemory`) | Multi-kernel phases whose kernels feed each other, or phases with many dispatches where per-dispatch snapshots are costly |
| **Kernel replay** | Single kernel dispatch | Once per targeted dispatch (one GPU) | None | Measuring one or a few independent kernels when the binary cannot be recompiled, or when application replay is non-deterministic |
| **Application replay** | Whole application process | None (re-runs entire process) | None | Deterministic short workloads, unmodifiable binaries, or phases tightly coupled to inter-process / network I/O (MPI collectives, files, sockets) |

Range replay pays the fence and snapshot cost once per phase instead of `K` times for `K`
dispatches, and keeps pass-0 GPU event timings intact (replay passes run at `roctxRangePop()` /
`rocprofiler_range_replay_end()`, after pass 0 finishes).

## Instrument the application

### Primary workflow: function-based ROCTx API

Include `<rocprofiler-sdk-roctx/roctx.h>` and link `librocprofiler-sdk-roctx` — no experimental SDK
header, no `<setjmp.h>`, and no explicit `sigsetjmp` macro:

```cpp
#include <rocprofiler-sdk-roctx/roctx.h>

// Register host memory mutated inside the phase so it is rewound between passes.
roctxTrackHostMemory(host_buffer, bytes);
hipDeviceSynchronize();  // every participating GPU, including async copies

const int pass = roctxRangePushA("timestep");
{
    // Put C++ objects with non-trivial destructors in this nested block or in a helper function.
    // Nested roctxRangePushA / roctxRangePop calls run as ordinary markers on every pass.
    time_step(host_buffer);
    if(pass == 0)
        write_once_log(host_buffer);
    hipDeviceSynchronize();
}
roctxRangePop();  // rewinds device + tracked host memory and replays passes 1..N-1
```

Key properties of the ROCTx front-end:

- **`returns_twice` + `roctxRangePushAReplayable`:** On x86-64 Linux with GCC or Clang, `roctx.h`
  binds `roctxRangePushA` to `roctxRangePushAReplayable` with `__attribute__((returns_twice))`. Its
  assembly trampoline (`roctx_stub.S`) dispatches through the ROCTx table, restores `%rsp` to the
  caller's exact call-site state, and tail-calls `__sigsetjmp@PLT` when a tool armed replay.
- **Return value:** Returns `0` on pass 0 and the 1-based pass index (`1..N-1`) on replayed passes
  (or the ordinary nesting level when not replayed).
- **Old-binary safety & opt-out:** Binaries built against an older `roctx.h` or compiled with
  `-DROCTX_DISABLE_RANGE_REPLAY` bind to the plain `roctxRangePushA` symbol (`jmpbuf == NULL`) and
  are never replayed.
- **Tool range selection:** Custom SDK tools match the range by `data->range_name` (and
  `data->range_id`, its FNV-1a hash) during `ROCPROFILER_RANGE_REPLAY_CONFIG`. Opting an outer
  range out (leaving `pass_count_cb == nullptr` or returning `1`) does not discard pending
  `roctxTrackHostMemory` registrations and allows inner ROCTx ranges to replay.

### Side / removable option: `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` macro

> **Temporary / removable:** `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` and
> `rocprofiler_range_replay_host_jmpbuf()` are guarded by
> `#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)` and are planned for removal in favor
> of the ROCTx function-call API above. Prefer `roctxRangePushA` / `roctxRangePop` for new code.

Use the macro only when `librocprofiler-sdk-roctx` cannot be used or on non-x86-64 POSIX targets:

```cpp
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <setjmp.h>

rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
rocprofiler_range_replay_host_track_memory(host_buffer, bytes);
hipDeviceSynchronize();
ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(1, status);
{
    uint64_t pass = 0;
    rocprofiler_range_replay_get_host_pass(&pass);
    time_step(host_buffer);
    if(pass == 0)
        write_once_log(host_buffer);
    hipDeviceSynchronize();
}
rocprofiler_range_replay_end();
```

See [resources/host-contract.md](resources/host-contract.md) for the complete application contract
and the full Function-Call vs. Macro comparison table.

## Collect with `rocprofv3`

Use one `--pmc` flag per hardware counter group. The number of passes equals the number of groups.

```bash
rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
          --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
          --replay-mode range-host --kernel-replay-beta-enabled \
          --output-format json -d range_out -o run -- ./app
```

- `--kernel-replay-beta-enabled` is required with `--replay-mode range-host`.
- Include a stable sanity-check counter such as `SQ_WAVES` in every `--pmc` group so passes can be
  cross-checked.
- `--att`, `--spm`, and PC sampling cannot be combined with range replay; collect them in a
  separate run without replay flags.
- Use `--output-format json` when verifying passes: each counter record carries `replay_pass`,
  whereas CSV has no pass column.
- Do not use legacy `--replay-mode range` (packet replay was removed; host replay is the only
  replay path).

### Divergence verification and timing logs

- **Divergence check:** Run once with `ROCPROFILER_RANGE_REPLAY_VERIFY=1` on a deterministic phase.
  The SDK hashes every device snapshot region and registered host region after pass 0 and after the
  final pass, reporting mismatches as `divergence_count` on `CLOSE` (or `SNAPSHOT_FAILED` if a
  verification snapshot fails). A non-zero count means the range depends on uncaptured state. Note
  that the comparison is byte-exact, so floating-point atomics or wave-order-dependent reductions
  can report non-zero divergence even when mathematically valid.
- **Fence timeout:** Tune `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` (default `60000`, valid
  range `1..3600000`) if another GPU runs long unrelated kernels and you prefer a quick
  `FENCE_TIMEOUT` decline over waiting 60 s.
- **Phase timings:** Set `ROCPROFILER_LOG_LEVEL=info` to log per-range entry fence + snapshot time
  and footprint, or `ROCPROFILER_LOG_LEVEL=trace` to also log per-pass restore times.

## Verify passes and diagnose declines

```bash
python3 <this-skill-dir>/scripts/show_range_passes.py range_out/run_results.json -o range_report.md
```

Check the findings before interpreting any counter numbers:

- **Different launch counts or missing launches across passes:** The phase did not repeat the same
  work. Verify the host contract (registered host state, `volatile` modified enclosing locals, no
  other thread using the GPU).
- **No shared counter across passes:** Add `SQ_WAVES` to every `--pmc` group and re-run.
- **Shared counter differs between passes:** Passes started from different state. Check for
  unregistered host state or unrestored memory (unified/managed, `hipMallocAsync`, fine-grained).
- **Only one pass recorded:** Either one group was passed, the binary was compiled with
  `-DROCTX_DISABLE_RANGE_REPLAY` / an old `roctx.h`, or the range was **declined**.

### Decline status diagnosis

A declined range never aborts the application; pass 0 completes unmodified and extra passes are
skipped. Inspect `ROCPROFILER_LOG_LEVEL=info` logs or a custom tool's `CLOSE` callback `status`:

| `rocprofiler_range_replay_status_t` | Root cause | Fix |
| --- | --- | --- |
| `FENCE_TIMEOUT` | GPU work on some agent did not finish within `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` (default 60 s) | Synchronize all devices/streams before push/pop; stop long unrelated kernels on other GPUs or raise the timeout |
| `CONCURRENT_DISPATCH` | Another CPU thread dispatched to any GPU while the range was open | Isolate the phase so no other thread submits GPU work while open |
| `MEMORY_COPY_IN_RANGE` | Another CPU thread copied into device memory while the range was open | Keep concurrent H2D/D2D copies off other threads during the phase |
| `ALLOCATION_CHANGED_IN_RANGE` | A device allocation was leaked, freed, or replaced across a pass (including lazy library init or `hipMallocAsync` pool reuse) | Warm up kernels/libraries before the range; keep `hipMalloc`/`hipFree` pairs balanced inside the pass; avoid `hipMallocAsync` inside the range |
| `CODE_OBJECT_CHANGED_IN_RANGE` | A code object (`hipModuleUnload`) was unloaded while the range was open | Keep modules loaded across the range; launch each kernel once before entry |
| `SNAPSHOT_FAILED` | Entry or `ROCPROFILER_RANGE_REPLAY_VERIFY=1` snapshot could not be allocated/captured (host memory pressure) | Reduce tracked device footprint or free unused allocations before the range |
| `UNSUPPORTED_QUEUE_PATH` | Queue interposition (write-pointer virtualization) is enabled | Disable queue interposition when using range replay |
| `NO_DISPATCH` | Zero GPU dispatches were observed in pass 0 (or another tool hijacked HSA queues) | Confirm the phase launches kernels on the same thread and no other tool replaces `hsa_queue_create` |
| `NO_PASS_COUNT` | Tool opted out (pass count `<= 1` or `pass_count_cb == NULL`, or paused via `roctxProfilerPause`) | Supply > 1 `--pmc` group / pass count and ensure profiling is not paused |
| `HOST_JMP_NOT_SET` | Removable direct-SDK path: called `rocprofiler_range_replay_begin()` without `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` | Switch to primary `roctxRangePushA`/`roctxRangePop` (recommended) or open with `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` |

## Procedure checklist

1. Confirm prerequisites and check `rocprofv3 --help | grep -- --replay-mode` for `range-host`.
2. Confirm range replay fits better than kernel replay or application replay.
3. Instrument the phase with `roctxRangePushA` / `roctxRangePop` / `roctxTrackHostMemory` (primary),
   add warm-up launches before the phase, and verify every rule in
   [resources/host-contract.md](resources/host-contract.md).
4. Run once without profiling and save the application's reference output.
5. Collect with `--replay-mode range-host --kernel-replay-beta-enabled --output-format json`,
   multiple `--pmc` groups (with `SQ_WAVES` in each), and `ROCPROFILER_RANGE_REPLAY_VERIFY=1` on
   an initial validation run.
6. Run `scripts/show_range_passes.py` and resolve any pass mismatch, decline, or divergence before
   interpreting counters.
7. Confirm the profiled run's application output matches the unprofiled baseline.
8. Interpret counters using the `rocprofv3` skill's counter-collection reference and report the
   pass count, any declines, and evidence for each finding.
