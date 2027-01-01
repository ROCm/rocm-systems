(range-replay-host)=
# Host range replay (`sigsetjmp` / `siglongjmp`)

A real time-stepping loop mixes kernels on several streams, device-to-device and host-device copies,
memsets, graph launches, scratch allocations, and host computation whose results feed the next
step's kernels. Re-submitting recorded dispatch packets cannot reproduce that, so this line does not
do it.

Host replay is the only replay path. Nothing is recorded. The application's own code between the
range's push and pop (or begin and end) *is* the program, and each extra pass runs it again:

```text
 roctxRangePushA("step_chain")        <-----------------------------+
   (roctxRangePushAReplayable stub: CONFIG + snapshot;              |
    tail-calls __sigsetjmp@PLT in caller's frame -> returns 0)      |
                                                                    |
   ... application code: kernels, copies, memsets, graphs,          |
       malloc/free pairs, host computation, several streams ...     |
                                                                    |
 roctxRangePop()                                                    |
   fence compute queues, PASS exit                                  |
   more passes?  yes -> restore device memory + registered host     |
                        memory, PASS enter, siglongjmp(pass) -------+
                 no  -> CLOSE, return
```

Range replay provides two application-side front-ends onto the same host-replay engine:

1. **Function-based ROCTx API (primary):** `roctxRangePushA()`, `roctxRangePop()`, and
   `roctxTrackHostMemory()` from `<rocprofiler-sdk-roctx/roctx.h>`. Applications use ordinary ROCTx
   annotations and link only `librocprofiler-sdk-roctx`.
2. **Macro-based SDK API (side / removable option):** `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` and
   `rocprofiler_range_replay_end()` from `<rocprofiler-sdk/experimental/range_replay.h>`, guarded by
   `#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)` and planned for removal once the
   ROCTx front-end covers all target workflows.

## Primary workflow: function-based ROCTx API

### Application side

Include only `<rocprofiler-sdk-roctx/roctx.h>` and link `librocprofiler-sdk-roctx`:

```cpp
#include <rocprofiler-sdk-roctx/roctx.h>

// Register host memory mutated inside the range so it is rewound between passes.
roctxTrackHostMemory(&host_state, sizeof(host_state));
hipDeviceSynchronize();  // every participating device; async copies included

// Non-replayed ROCTx ranges work normally; opting "setup" out does not discard pending
// roctxTrackHostMemory registrations.
roctxRangePushA("setup");
roctxRangePop();

const int pass = roctxRangePushA("step_chain");
{
    // Put C++ objects with non-trivial destructors in this nested block or in a helper function.
    // Nested roctxRangePushA / roctxRangePop calls run as normal markers on every pass.
    for(int step = 0; step < n_steps; ++step)
    {
        roctxRangePushA("inner_step");
        time_step(step, host_state);  // kernels, copies, host computation, ...
        roctxRangePop();
    }
    if(pass == 0)
        log_once(host_state);
    hipDeviceSynchronize();
}
roctxRangePop();  // jumps back to roctxRangePushA for passes 1..N-1, then returns
```

### Tool side

The tool subscribes to `ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY` and selects ranges by
`data->range_name` (or by `data->range_id`, which is the FNV-1a 64-bit hash of `range_name`) during
`ROCPROFILER_RANGE_REPLAY_CONFIG`:

```cpp
case ROCPROFILER_RANGE_REPLAY_CONFIG:
    if(data->range_name != nullptr && std::strcmp(data->range_name, "step_chain") == 0)
        data->pass_count_cb = my_pass_count;
    break;
```

Leaving `data->pass_count_cb == nullptr` (or returning `1`) opts that ROCTx range out of replay.
When a tool opts an outer ROCTx range out, the SDK closes it immediately (`NO_PASS_COUNT`) without
consuming pending `roctxTrackHostMemory()` registrations and without preventing an inner ROCTx range
from being replayed.

### How `returns_twice` + `roctxRangePushAReplayable` works

On x86-64 Linux with GCC or Clang (unless `ROCTX_DISABLE_RANGE_REPLAY` is defined), `roctx.h`
declares:

```c
int
roctxRangePushA(const char* message) __asm__("roctxRangePushAReplayable")
    __attribute__((returns_twice));
```

- **`__attribute__((returns_twice))`** tells the compiler at every call site that
  `roctxRangePushA` may return more than once (just like `setjmp`/`sigsetjmp`), so the compiler
  avoids unsafe register-allocation and control-flow assumptions across the call.
- **`roctx_stub.S` (`roctxRangePushAReplayable`)** is a small CET-marked assembly trampoline in
  `librocprofiler-sdk-roctx`. It allocates a stack slot for a `sigjmp_buf*`, calls the hidden
  dispatch table entry `roctxRangePushAReplayable_fn(message, &jmpbuf)`, and then **restores `%rsp`
  to the caller's exact call-site state**.
  - If a range-replay tool armed replay (`jmpbuf != NULL`), the stub tail-calls
    `__sigsetjmp@PLT(jmpbuf, 1)` directly. Because `%rsp` is back to the caller's frame, glibc saves
    the caller's context, returns `0` on pass 0, and returns the 1-based pass number (`1..N-1`) when
    `roctxRangePop()` calls `siglongjmp`.
  - If no tool is attached or the tool opted this range out (`jmpbuf == NULL`), the stub simply
    returns the nesting level from the marker push in `%eax`, matching plain `roctxRangePushA`.
- **Nested ROCTx ranges:** While a replayed range is active on the thread, inner `roctxRangePushA` /
  `roctxRangePop` calls increment/decrement a thread-local nesting counter and forward to the
  ordinary marker path. On passes `0..N-2`, the outer `roctxRangePop` leaves the underlying marker
  push on the stack so nesting levels remain balanced, and pops it once after the final pass.

### Old-binary safety and `-DROCTX_DISABLE_RANGE_REPLAY`

Binaries compiled against an older `roctx.h` — before `roctxRangePushA` was annotated
`returns_twice` — call the plain `roctxRangePushA` symbol in `librocprofiler-sdk-roctx`, which
passes `jmpbuf == NULL` into the dispatch table. The SDK never replays a call site with
`jmpbuf == NULL`, because the compiler was not informed that the call can return twice.

To explicitly opt a translation unit or target out of replayable ROCTx ranges at compile time, build
with `-DROCTX_DISABLE_RANGE_REPLAY`. That makes `roctx.h` declare the plain `roctxRangePushA`
symbol, so ranges opened in that translation unit behave strictly as markers even when a
range-replay tool is loaded. (Nested `-DROCTX_DISABLE_RANGE_REPLAY` ranges inside an active
replayable range still work normally as inner markers.)

## Side / removable option: `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` macro

> **Planned removal:** The macro front-end (`ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` and
> `rocprofiler_range_replay_host_jmpbuf()`) is temporary and planned for removal in favor of the
> function-based ROCTx API above. Both declarations and the `rocprofiler_range_replay_host_jmpbuf`
> definition are guarded by:
>
> ```c
> #if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
> ```
>
> Define `-DROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO` to test building the SDK and tools without
> the macro surface. When removed, the macro block in `experimental/range_replay.h`, the
> `rocprofiler_range_replay_host_jmpbuf` accessor in `api.cpp`, and the macro-specific samples and
> tests will be removed together.

When using the macro front-end, the application includes
`<rocprofiler-sdk/experimental/range_replay.h>` and `<setjmp.h>`, and opens the range with
`ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` instead of calling `rocprofiler_range_replay_begin` directly.
The macro takes the jump target in the caller's frame, which is the only place it stays valid: a
`sigsetjmp` inside `begin()` would be dead as soon as `begin()` returned.

```cpp
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <setjmp.h>

rocprofiler_status_t status;
hipDeviceSynchronize();             // on every participating device
rocprofiler_range_replay_host_track_memory(&host_state, sizeof(host_state));
ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(range_id, status);

for(int step = 0; step < n_steps; ++step)
    time_step(step);                  // kernels, copies, host computation, ...
hipDeviceSynchronize();

rocprofiler_range_replay_end();       // jumps back to the macro N-1 times, then returns
```

The macro expands to a statement. ISO C only allows `sigsetjmp` as the entire controlling
expression of an `if`, `switch`, or loop, or compared against a constant there. So the jump target is
taken in an `if`, never in a ternary or behind `||`. `CONFIG` is delivered once. On re-entry the
macro writes `ROCPROFILER_STATUS_SUCCESS` to `status` without calling `begin` again.

An application that resolves the SDK with `dlsym` cannot use the macro directly, because the macro
names the SDK functions. It spells the same thing out:

```cpp
if(sigsetjmp(*static_cast<sigjmp_buf*>(jmpbuf_fn()), 1) == 0)
    begin_status = begin_fn(range_id);
```

`rocprofiler_range_replay_host_jmpbuf()` arms the jump for the next `begin` on the thread. `begin`
consumes the arming whether or not host replay is then used, so a buffer from an earlier range is
never a jump target.

| Tool asks for passes (> 1 or 0) | Application armed the jump | Result (macro / direct-SDK path) |
|---|---|---|
| no | either | one run, `NO_PASS_COUNT` |
| yes | yes | host replay |
| yes | no | declined, `HOST_JMP_NOT_SET` (the range runs once) |

## Function-call vs. macro comparison

| Aspect | ROCTx function-call API (primary) | `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` (side / removable) |
|---|---|---|
| Headers & linking | `<rocprofiler-sdk-roctx/roctx.h>`, link `librocprofiler-sdk-roctx` | `<rocprofiler-sdk/experimental/range_replay.h>` + `<setjmp.h>`, link SDK or `dlsym` |
| Jump setup | `returns_twice` + `roctx_stub.S` tail-call to `__sigsetjmp@PLT` | `sigsetjmp` expanded inline by macro in caller's frame |
| Old-binary safety | Safe: pre-existing binaries bind to plain `roctxRangePushA` and never replay | N/A (new macro call site required) |
| Compile-time opt-out | `-DROCTX_DISABLE_RANGE_REPLAY` | `-DROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO` |
| Range identity in tool | `data->range_name` (string) + `data->range_id` (FNV-1a hash) | `data->range_id` (`uint64_t`), `data->range_name == NULL` |
| Checking pass index in app | Return value of `roctxRangePushA()` (or `rocprofiler_range_replay_get_host_pass`) | `rocprofiler_range_replay_get_host_pass(&pass)` |
| Tracking host memory | `roctxTrackHostMemory(ptr, size)` | `rocprofiler_range_replay_host_track_memory(ptr, size)` |
| Nested ranges | Inner `roctxRangePushA`/`roctxRangePop` run as normal markers | Rejected (`ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT`) |
| Architecture coverage | x86-64 Linux with GCC or Clang (falls back to plain marker elsewhere) | Any POSIX target with `sigsetjmp` |
| Planned lifecycle | Primary user-facing API | Temporary; guarded for removal |

## What is restored before each extra pass

- **Device memory on every GPU agent.** This is the same snapshot kernel replay uses: tracked
  coarse-grained device allocations plus module-scope `__device__` / `__constant__` variables. Host
  replay snapshots every agent, because the range may touch any of them.
- **Host memory the application registered** with `roctxTrackHostMemory(ptr, size)` (or
  `rocprofiler_range_replay_host_track_memory(ptr, size)`). A region registered while no range is
  open is captured when the next replayed range opens on the thread. A region registered during the
  application's own run of the range is captured at the call. Registrations made during re-executed
  passes are ignored. Registrations last until the range closes. Where registered regions overlap,
  each byte is restored from the earliest capture that covers it.

Nothing else is rewound. That includes unregistered host memory, files, sockets, HIP's own host-side
state, random-number generators, and the clock. The application decides what the range depends on,
and registers it.

No exit snapshot is taken or restored. The last pass re-ran the host code as well, so host and
device state at the end are consistent with each other, and the application continues from them.
For a deterministic range they are what pass 0 produced. With `ROCPROFILER_RANGE_REPLAY_VERIFY=1`,
the device and registered-host digests at the end of the last pass are compared with the end of
pass 0. Any difference is reported as `divergence_count` on `CLOSE` (or `SNAPSHOT_FAILED` if a
verification snapshot cannot be captured).

## What still declines

Host replay is the only replay path; legacy packet-replay statuses have been removed from
`rocprofiler_range_replay_status_t`.

| Condition | Status |
|---|---|
| Direct `rocprofiler_range_replay_begin` called without arming `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` | `HOST_JMP_NOT_SET` |
| Another thread dispatches to any GPU while the range is open | `CONCURRENT_DISPATCH` |
| A fence at range entry or at the end of a pass still has GPU work running on some GPU when the fence timeout (below) runs out | `FENCE_TIMEOUT` |
| Another thread copies into device memory while the range is open | `MEMORY_COPY_IN_RANGE` |
| Tracked device allocation addresses, sizes, or lifetimes differ at the end of a pass (a leak, or freeing/replacing pre-existing memory) | `ALLOCATION_CHANGED_IN_RANGE` |
| A code object is unloaded while the range is open | `CODE_OBJECT_CHANGED_IN_RANGE` |
| The entry snapshot (or verification snapshot) could not be captured | `SNAPSHOT_FAILED` |
| No dispatch in the application's own run | `NO_DISPATCH` |
| Tool asked for <= 1 pass (opt-out) | `NO_PASS_COUNT` |
| Queue interposition (write-pointer virtualization) is in use | `UNSUPPORTED_QUEUE_PATH` |

A range is not declined for using several queues or agents, a HIP graph launch, a long range, or a
copy made by the range's own thread.

A decline detected at the end of a re-executed pass stops the range there. `CLOSE` reports the
reason, and the `PASS` callbacks already delivered stand.

### Fence timeout

Host replay fences the compute queues of every GPU, not only the ones the range uses. A long kernel
still running on another stream or another GPU at range entry or at the end of a pass therefore
holds the range in that fence until the kernel finishes or the fence times out. A fence waits at
most `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` milliseconds in total, over all of its queues
and GPUs (including any re-fence retries and any wait for room in a full queue), and then declines
the range with `FENCE_TIMEOUT`. While a queue is pinned for fencing, a concurrent `hipStreamDestroy`
on that queue blocks until the fence completes or hits the deadline. The default is 60000
(60 seconds). The application keeps running, and the range runs once.

If other GPUs run kernels longer than the range can usefully wait, a lower value turns that stall
into a quick decline, for example `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS=1000`. A value
that is not a whole number of milliseconds from 1 to 3600000 is ignored with a warning. A fence that
times out leaves at most one barrier in a queue to retire later, and with it one HSA signal that the
SDK does not reuse. Only host replay reads this setting. Kernel replay keeps its 60-second wait and
stops the application when it runs out.

A code object loaded during the application's own run of the range does not decline. HIP loads a
module on the first launch of one of its kernels, so declining would refuse ordinary applications.
The module variables of such a code object are not in the entry snapshot, so they are not rewound,
and the SDK logs a warning. Launch every kernel once before the range (a warm-up step) to avoid
both. Do the same for any library that allocates lazily, such as FFT plans or BLAS workspaces, or
the first-use allocation declines `ALLOCATION_CHANGED_IN_RANGE`.

## The application's contract

`siglongjmp` restores registers and the stack pointer. It does not run destructors or restore
enclosing stack locals. Whether opened with `roctxRangePushA()` / `roctxRangePop()` or with the
removable `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` / `rocprofiler_range_replay_end()`, the code inside
the range must follow these rules:

1. **Same thread, same function.** The stack frame that called `roctxRangePushA()` (or expanded
   `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`) must still be live at the matching `roctxRangePop()` (or
   `rocprofiler_range_replay_end()`).
2. **No C++ object with a non-trivial destructor may be live across the jump.** Put the range body
   in a helper function, or in a nested `{ ... }` block that closes before `roctxRangePop()` /
   `rocprofiler_range_replay_end()`, so its `std::vector`s, `std::string`s, and RAII guards are
   destroyed before the jump.
3. **Locals of the enclosing function that the range modifies** must be `volatile` or re-initialized
   inside the range. ISO C leaves non-volatile enclosing locals modified between `sigsetjmp` and
   `siglongjmp` indeterminate after the jump. Variables declared inside the range's nested block or
   helper function are fine.
4. **Register host state the range reads and writes** with `roctxTrackHostMemory(ptr, size)` (or
   `rocprofiler_range_replay_host_track_memory(ptr, size)`).
5. **Synchronize all GPU work before push/begin and before pop/end on every pass.** This includes
   asynchronous copies and non-compute queues on every participating device. Use their supported
   completion mechanisms (for example, `hipDeviceSynchronize` on each participating device). The SDK
   additionally fences compute queues and drains dispatch handlers, but these do not wait for
   untracked asynchronous copies or non-compute work. A fence gives up once its waits, over all
   queues and GPUs together, reach `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`, declining the
   range with `FENCE_TIMEOUT` while the application keeps running. No other thread may submit GPU
   work or copy into device memory while the range is open.
6. **Keep once-only side effects out of re-executed passes.** Check `pass == 0` from the return
   value of `roctxRangePushA()` (or call `rocprofiler_range_replay_get_host_pass(&pass)`, which
   returns `0` on pass 0 and `1..N-1` on replayed passes) before logging, file output, or network
   I/O.
7. **Balanced allocations only.** `hipMalloc` / `hipFree` pairs inside the range are fine. So is
   `hipStreamCreate` / `hipStreamDestroy`, as long as it does not allocate device memory that
   outlives the pass. Pool allocators that cache across frees (`hipMallocAsync`) are not.
8. **Warm up kernels and lazy libraries before the range.** Launch every kernel once and initialize
   lazy library workspaces (FFT plans, BLAS handles) before opening the measured range.

## Interaction with services

Re-executed passes are the application's own submissions, so every service sees them as ordinary
dispatches. That includes counters, thread trace, SPM, PC sampling, and API and kernel tracing.
A pass is not serialized dispatch by dispatch: streams overlap exactly as they did in pass 0.

The `PASS` context toggles work as in kernel replay. They are legal during `PASS` `PHASE_ENTER` and
sticky for the rest of the range. The override is installed for the whole host pass rather than only
around a submit, because the dispatches that must honor it are the application's.

## Cost

Per range, host replay pays one fence of every compute queue and one snapshot of all tracked device
memory on every GPU agent (held in pinned host memory until `CLOSE`). Per extra pass it pays one
fence and one restore of that snapshot, plus a `memcpy` of each registered host region. The passes
themselves run at the application's own speed. Size ranges so the snapshot is small relative to the
range's runtime. See [Performance](range_replay_performance.md).

## Samples and tests

- **Samples (`samples/range_replay/`):**
  - `range-replay-roctx` (primary): function-based ROCTx sample (`roctx_main.cpp` +
    `roctx_client.cpp`) exercising `roctxRangePushA`, `roctxRangePop`, `roctxTrackHostMemory`,
    opted-out `"setup"` range, nested `"inner_step"` markers, and `ROCPROFILER_RANGE_REPLAY_VERIFY=1`.
  - `range-replay-roctx-disabled`: same `roctx_main.cpp` compiled with
    `-DROCTX_DISABLE_RANGE_REPLAY`, verifying that opt-out / old-header callers are never replayed.
  - `range-replay-basic`, `range-replay-counters`, `range-replay-early-exit`,
    `range-replay-opt-out`, `range-replay-decline`: removable macro front-end samples (`main.cpp`).
- **GPU-free unit tests (`range-replay-tests`, `range-replay-abi-test`):**
  - `roctx_replay.cpp` + `roctx_replay_disabled.cpp`: replayable ROCTx dispatch table,
    `roctxRangePushAReplayable` `returns_twice` jump loop, nested ranges, opted-out outer ranges,
    `-DROCTX_DISABLE_RANGE_REPLAY` / old-header safety, and multithreaded replay.
  - `range_replay_host`: arming consumption, `HOST_BEGIN` macro's two returns, host-region capture
    and restore, fake-queue fence timeouts (`FENCE_TIMEOUT`), and
    `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` parsing.
  - `replay_abi.cpp` + `replay_abi_c.c`: C/C++ ABI layout, enum stability, and
    `ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO` guard coverage.
- **GPU integration and performance tests (`tests/range-replay-host/`):**
  - `test-range-replay-host-roctx-correctness` and `test-range-replay-host-roctx-continue-cb`:
    function-based ROCTx correctness, `ROCPROFILER_RANGE_REPLAY_VERIFY=1`, ROCTx marker tracing
    coexistence, `-DROCTX_DISABLE_RANGE_REPLAY` negative case, and macro-vs-ROCTx equivalence.
  - `test-range-replay-host-roctx-perf-notool` and `test-range-replay-host-roctx-perf-replay`:
    zero-replay fast-path overhead without a tool and function-based vs. macro per-pass overhead.
  - `tests/range-replay-host` time-stepping solver variants (FFT, spectral filter, stencil, Jacobi,
    D2D copy, memset, D2H residual, host boundary update across two streams, HIP graphs, balanced
    scratch allocations, `replay_continue_cb`, local counter stop, and unarmed `HOST_JMP_NOT_SET`).
  - `test-range-replay-host-fence-timeout`: sets `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS=1000`
    while a kernel on another stream spins on a host flag, verifying `FENCE_TIMEOUT` decline and
    clean replay of a subsequent range.
