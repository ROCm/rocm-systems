# Range replay samples

Small **custom tools** plus a HIP application, following the same layout as
`samples/kernel_replay/`: each sample is a shared-library client (`.so`) preloaded onto a minimal
app (`main.cpp`). These are **not** `rocprofv3` integration tests.

Build with `-DROCPROFILER_BUILD_SAMPLES=ON`.

## How range replay differs from kernel replay

Kernel replay re-executes one dispatch **in place**, before the application observes its
completion, so the application never knows it happened and the tool alone drives it.

A range covers a *sequence* of work the application has **already run**. There is no "in place"
left, so range replay re-runs the application's own code:

- **pass 0** is the application's own execution, which the SDK observes rather than drives, and
  which raises no PASS callback
- **passes 1..N-1** are host re-executions. `rocprofiler_range_replay_end()` restores the memory
  state captured at range entry and `siglongjmp`s back to the `sigsetjmp` the application took
  just before `begin()`, so the application runs the range's code again

The SDK does not record or re-submit packets. A range the tool did not open for host replay runs
once.

That is why the application is a participant here and not just a subject: only it knows where its
range boundaries are, and only it can take the `sigsetjmp` in its own frame. `main.cpp` opens the
range with the equivalent of `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` and closes it with
`rocprofiler_range_replay_end`. It resolves the entry points with `dlsym` out of the preloaded
client rather than linking the SDK, because linking the SDK into the HIP executable makes HIP
report `hipErrorInvalidDeviceFunction` on the first kernel launch on gfx942.

## The application

`main.cpp` runs three dispatches of one kernel inside a range:

```
acc = 0  ->  acc*3+1  ->  acc*3+2  ->  acc*3+3   ==  18
```

Each dispatch reads what its predecessor wrote, so the chain is order-dependent and not
idempotent. Two separate checks use it, and they verify different things:

- **`acc == 18` in the application** says the replay window was **transparent**: the application
  saw exactly the value its own execution produced. A pass that began from state the SDK failed to
  rewind, or a window that wrote outside the regions it captured, leaves a different number. Every
  sample checks it, including the ones where no pass runs.
- **`divergence_count == 0` at `CLOSE`** says the range was **repeatable**: the state after the
  final replayed pass matched the state the application's own execution left behind. It needs
  `ROCPROF_RANGE_REPLAY_VERIFY=1`, which the `range-replay-basic` CTest target sets.

`RR_APP_MODE` selects how the application opens the range (the CTest targets set it):

| Mode | Range is opened with |
|---|---|
| `host` (default) | `sigsetjmp` in the application's frame, so a tool can `siglongjmp` back to the top of the range |
| `unarmed` | A bare `rocprofiler_range_replay_begin`, with no jump buffer armed |

## What each sample shows

| Sample | Tool asks for | CLOSE status | Shows |
|---|---|---|---|
| `range-replay-basic` | 4 passes, `host_replay` | `REPLAYED` | The whole loop: one CONFIG, three PASS callbacks (passes 1-3), one CLOSE, and a zero divergence count. |
| `range-replay-counters` | 4 passes, `host_replay`, a counter per pass | `REPLAYED` | The reason to replay a range: pass 0 collects `SQ_WAVES`, pass 1 `GRBM_COUNT`, pass 2 `GRBM_GUI_ACTIVE`, pass 3 `SQ_WAVES` again, each over the same three dispatches. |
| `range-replay-early-exit` | open-ended passes, stopped by `replay_continue_cb` | `REPLAYED` | `pass_count_cb` returns 0 and `replay_continue_cb` decides after each pass whether to run another. |
| `range-replay-opt-out` | nothing | `NO_PASS_COUNT` | Leaving `pass_count_cb` NULL is the per-range opt-out: the range is still opened, tracked and closed, but no pass runs. |
| `range-replay-decline` | 4 passes, `host_replay`, application runs `unarmed` | `HOST_JMP_NOT_SET` | A range the SDK declines. CLOSE names the reason, no PASS callback is raised, and the application's result is untouched. |

`range-replay-decline` is the shape every decline takes, not a special case. A host-replay range is
declined when another thread dispatches or copies to a device while it is open, when a device
allocation is made or freed across it, when a code object is unloaded inside it, or when a
snapshot or fence fails. Each of those has its own `rocprofiler_range_replay_status_t`, and all of
them reach the tool the same way: the application's live run completes normally, and CLOSE reports
why the extra passes were skipped. The sample triggers `HOST_JMP_NOT_SET` because it is the one
decline an application can provoke deterministically on a single GPU.

A tool that does not set `host_replay` also gets one execution, closed with
`PACKET_REPLAY_UNSUPPORTED`. That path is covered by `tests/range-replay-host`, which also holds the
heavier host replay integration tests (several streams, copies, a HIP graph, scratch allocations,
local counter stops and fence timeouts).

## Divergence checking

Set `ROCPROF_RANGE_REPLAY_VERIFY=1` to have the SDK hash the snapshot regions after the final pass
and compare them against the state the application's own execution produced. CLOSE then reports
`divergence_count`: the number of regions that differed. A non-zero count means the range is not
self-contained under the snapshot's coverage, so per-pass measurements describe different inputs.
It is off by default because it costs an extra snapshot and a full hash of it.

`range-replay-basic` runs with it on, because it is the only way the sample can tell a repeatable
replay from a replay that merely finished. Everything else a tool observes -- the pass callbacks,
the `REPLAYED` status, and the application's own result -- looks identical whether or not the
between-pass rewind worked.

## Run

From the sample build directory:

```bash
ctest -R '^range-replay-' --output-on-failure
```

Or manually:

```bash
export LD_PRELOAD=./librange-replay-basic-client.so
ROCPROF_RANGE_REPLAY_VERIFY=1 ./range-replay-basic
```

## See also

- `source/docs/conceptual/range_replay/index.md` -- the model, and what makes a range a candidate
- `source/docs/conceptual/range_replay/range_replay_host.md` -- the host replay contract
- `source/docs/conceptual/range_replay/range_replay_soundness.md` -- what replay does and does not
  preserve
- `samples/kernel_replay/` -- the single-dispatch service this one extends
