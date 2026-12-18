(range-replay-host)=
# Host range replay (`sigsetjmp` / `siglongjmp`)

A real time-stepping loop mixes kernels on several streams, device-to-device and host-device copies,
memsets, graph launches, scratch allocations, and host computation whose results feed the next
step's kernels. Re-submitting recorded dispatch packets cannot reproduce that, so this line does not
do it.

Host replay is the replay path. Nothing is recorded. The application's own code between begin and
end *is* the program, and each extra pass runs it again:

```text
 ROCPROFILER_RANGE_REPLAY_HOST_BEGIN  <-----------------------------+
   (sigsetjmp in the caller's frame; begin + CONFIG on first entry)  |
                                                                     |
   ... application code: kernels, copies, memsets, graphs,           |
       malloc/free pairs, host computation, several streams ...      |
                                                                     |
 rocprofiler_range_replay_end()                                      |
   fence compute queues, PASS exit                                  |
   more passes?  yes -> restore device memory + registered host      |
                        memory, PASS enter, siglongjmp  -------------+
                 no  -> CLOSE, return
```

## Opting in

Both sides have to opt in.

The tool supplies `pass_count_cb` on the CONFIG record:

```cpp
case ROCPROFILER_RANGE_REPLAY_CONFIG:
    data->pass_count_cb = my_pass_count;
    break;
```

The application opens the range with the macro instead of calling `rocprofiler_range_replay_begin`
directly. The macro takes the jump target in the caller's frame, which is the only place it stays
valid: a `sigsetjmp` inside `begin()` would be dead as soon as `begin()` returned.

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
taken in an `if`, never in a ternary or behind `||`. CONFIG is delivered once. On re-entry the macro
writes `ROCPROFILER_STATUS_SUCCESS` to `status` without calling begin again.

An application that resolves the SDK with `dlsym` cannot use the macro, because the macro names the
SDK functions directly. It spells the same thing out:

```cpp
if(sigsetjmp(*static_cast<sigjmp_buf*>(jmpbuf_fn()), 1) == 0)
    begin_status = begin_fn(range_id);
```

`rocprofiler_range_replay_host_jmpbuf()` arms the jump for the next begin on the thread. Begin
consumes the arming whether or not host replay is then used, so a buffer from an earlier range is
never a jump target.

| Tool asks for passes (> 1 or 0) | Application armed the jump | Result |
|---|---|---|
| no | either | one run, `NO_PASS_COUNT` |
| yes | yes | host replay |
| yes | no | declined, `HOST_JMP_NOT_SET` (the range runs once) |

## What is restored before each extra pass

- **Device memory on every GPU agent.** This is the same snapshot kernel replay uses: tracked
  coarse-grained device allocations plus module-scope `__device__` / `__constant__` variables. Host
  replay snapshots every agent, because the range may touch any of them.
- **Host memory the application registered** with
  `rocprofiler_range_replay_host_track_memory(ptr, size)`. A region registered while no range is
  open is captured when the next range opens on the thread. A region registered during the
  application's own run of the range is captured at the call. Registrations made during re-executed
  passes are ignored. Registrations last until the range closes. Where registered regions overlap,
  each byte is restored from the earliest capture that covers it.

Nothing else is rewound. That includes unregistered host memory, files, sockets, HIP's own host-side
state, random-number generators, and the clock. The application decides what the range depends on,
and registers it.

No exit snapshot is taken or restored. The last pass re-ran the host code as well, so host and
device state at the end are consistent with each other, and the application continues from them.
For a deterministic range they are what pass 0 produced. With `ROCPROFILER_RANGE_REPLAY_VERIFY=1`, the
device and registered-host digests at the end of the last pass are compared with the end of pass 0.
Any difference is reported as `divergence_count` on CLOSE.

## What still declines

| Condition | Status |
|---|---|
| Tool asked for host replay, application did not arm the jump | `HOST_JMP_NOT_SET` |
| Another thread dispatches to any GPU while the range is open | `CONCURRENT_DISPATCH` |
| A fence at `begin` or at the end of a pass still has GPU work running on some GPU when the fence timeout (below) runs out | `CONCURRENT_DISPATCH` |
| Another thread copies into device memory while the range is open | `MEMORY_COPY_IN_RANGE` |
| Tracked device allocation addresses, sizes, or lifetimes differ at the end of a pass (a leak, or freeing/replacing pre-existing memory) | `ALLOCATION_CHANGED_IN_RANGE` |
| A code object is unloaded while the range is open | `CODE_OBJECT_CHANGED_IN_RANGE` |
| The entry snapshot could not be captured (host memory pressure) | `SNAPSHOT_FAILED` |
| No dispatch in the application's own run | `NO_DISPATCH` |
| Queue interposition (write-pointer virtualization) is in use | `UNSUPPORTED_QUEUE_PATH` |
| Another process of the job declined, or could not be reached (`peer_sync_cb` returned 0) | `PEER_DECLINED` |

A range is not declined for using several queues or agents, a HIP graph launch, a long range, or a
copy made by the range's own thread.

A decline detected at the end of a re-executed pass stops the range there. CLOSE reports the reason,
and the PASS callbacks already delivered stand.

### Fence timeout

Host replay fences the compute queues of every GPU, not only the ones the range uses. A long kernel
still running on another stream or another GPU at `begin` or at the end of a pass therefore holds
the range in that fence until the kernel finishes or the fence times out. A fence waits at most
`ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` milliseconds in total, over all of its queues and
GPUs (including any re-fence retries and any wait for room in a full queue), and then declines the
range with `FENCE_TIMEOUT`. While a queue is pinned for fencing, a concurrent `hipStreamDestroy` on
that queue blocks until the fence completes or hits the deadline. The default is 60000 (60 seconds).
The application keeps running, and the range runs once.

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
locals. The code between the macro and `end` must follow these rules:

1. **Same thread, same function.** The frame that expanded the macro must still be live at `end`.
2. **No C++ object with a non-trivial destructor may be live across the jump.** Put the range body
   in a function, or in a block that closes before `end`, so its `std::vector`s and similar objects
   are destroyed before the jump.
3. **Locals of the enclosing function that the range modifies** must be `volatile` or re-initialized
   inside the range. ISO C leaves them indeterminate after the jump. A loop counter declared inside
   the range is fine.
4. **Register host state the range reads and writes** with
   `rocprofiler_range_replay_host_track_memory`.
5. **Synchronize all GPU work before begin and before `end` on every pass.** This includes
   asynchronous copies and non-compute queues on every participating device. Use their supported
   completion mechanisms (for example, `hipDeviceSynchronize` on each participating device).
   The SDK additionally fences compute queues and drains dispatch handlers, but these do not wait
   for untracked asynchronous copies or non-compute work. A fence gives up once its waits, over all
   queues and GPUs together, reach the fence timeout described under "What still declines", and the
   range then declines with `CONCURRENT_DISPATCH` while the application keeps running. No other
   thread may submit GPU work or copy into device memory while the range is open.
6. **Keep once-only side effects out of re-executed passes.** `rocprofiler_range_replay_get_host_pass`
   returns 0 on the application's own run and 1..N-1 after that.
7. **Balanced allocations only.** `hipMalloc` / `hipFree` pairs inside the range are fine. So is
   `hipStreamCreate` / `hipStreamDestroy`, as long as it does not allocate device memory that
   outlives the pass. Pool allocators that cache across frees (`hipMallocAsync`) are not.

## Multi-process jobs (MPI)

A range that runs in several cooperating processes must be replayed by all of them or by none. A
process that re-ran its range while its neighbor did not would call `MPI_Sendrecv` or
`MPI_Allreduce` with nobody to pair with, and the job would hang. Host replay re-executes the
application's own code, MPI calls included, so every rank re-runs them in the same order: the
collectives pair up on every pass provided the ranks agree which pass they are on.

The tool provides that agreement through `peer_sync_cb`, a collective it implements with MPI (or
any other transport) and sets during CONFIG on every rank. With the primary function-based ROCTx
front-end (`roctxRangePushA` / `roctxRangePop` / `roctxTrackHostMemory`), every rank pushes the
same range name, which hashes to the same deterministic `range_id` across the job so tools can
match ranges by `range_name` or `range_id`. The `#ifdef`-guarded
`ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` / `rocprofiler_range_replay_end` macro option uses the same
`peer_sync_cb` protocol:

1. At the end of every pass, on every rank, the SDK calls `peer_sync_cb(PASS_END)` with two flags:
   `ELIGIBLE` (nothing declined this range here) and `CONTINUE` (this rank wants another pass). The
   tool returns the bitwise AND over the job, which is an `MPI_Allreduce` with `MPI_BAND`. The call
   is made under the writer locks and before the restore, so a peer that is still reading this
   rank's device memory (xGMI peer-to-peer) has finished before the memory is rewound.
2. If every rank is eligible and wants to continue, every rank restores and re-executes. A
   `RESTORED` barrier follows the restore, so no rank starts the next pass while a peer's memory is
   still being rewound.
3. Otherwise every rank stops at this boundary. A rank that was eligible reports `PEER_DECLINED`
   when the stop is because another rank declined or opted out at pass 0, and `REPLAYED` when it is
   only because a rank wanted fewer passes after at least one extra pass ran (the job runs the
   smallest pass count any rank asks for).

Every rank calls the collective exactly once per pass boundary, however that rank's pass ended, so a
rank that declined early, opted out with 1 pass, or never armed the macro jump still meets its
peers. The agreement happens before any rank rewinds anything, which is what makes the decline safe. The one case that cannot be
undone is a rank that fails *after* every rank agreed to restore (another thread dispatched at the
last moment, or the restore itself failed): its peers are already re-running, so the job aborts with
an error that names the range.

Within a node, peer-to-peer device writes land in each rank's own allocations, so per-rank snapshots
cover them. Inter-node transfers involve NIC and proxy state that no device snapshot rewinds; bracket
the compute phases around communication for those jobs. Buffers shared between processes (IPC
handles, peer-mapped allocations) are not rewound consistently and should not be used inside a range.
The callback must not submit GPU work.

## Interaction with services

Re-executed passes are the application's own submissions, so every service sees them as ordinary
dispatches. That includes counters, thread trace, SPM, PC sampling, and API and kernel tracing.
A pass is not serialized dispatch by dispatch: streams overlap exactly as they did in pass 0.

The PASS context toggles work as in kernel replay. They are legal during PASS
`PHASE_ENTER` and sticky for the rest of the range. The override is installed for the whole host pass
rather than only around a submit, because the dispatches that must honor it are the application's.

## Cost

Per range, host replay pays one fence of every compute queue and one snapshot of all tracked device
memory on every GPU agent (held in pinned host memory until CLOSE). Per extra pass it pays one fence
and one restore of that snapshot, plus a `memcpy` of each registered host region. The passes
themselves run at the application's own speed. Size ranges so the snapshot is small relative to the
range's runtime. See [Performance](range_replay_performance.md).

## Tests

- The `range_replay_host` suite in `range-replay-tests` needs no GPU. It covers the arming
  consumption, the begin macro's two returns, the registry rules for host ranges, and
  host-region capture and restore, including a full jump-and-rewind loop. On fake queues it covers
  fences that time out: a barrier that outlasts the fence, a queue whose ring stays full, one
  timeout shared by several queues, and the parsing of
  `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`.
- `tests/range-replay-host` is the integration test. A time-stepping solver runs inside one range.
  Each step does an FFT, a spectral filter, an inverse FFT, a 5-point stencil, Jacobi sweeps, a
  device-to-device copy, a memset, a device-to-host residual reduced on the host, and a
  host-computed boundary row copied back for the next step. The work runs on two streams joined by
  events. Variants add a HIP graph launch per step, a scratch `hipMalloc` / `hipFree` per step, an
  open-ended pass count stopped by `replay_continue_cb`, and a local counter stop. The checks are
  that every pass ends with the same device checksum and host state and that registered host state
  was rewound. They also check the PASS order, a divergence count of 0, and the exact counter record
  count. A negative variant checks that an unarmed application declines `HOST_JMP_NOT_SET`.
- `test-range-replay-host-fence-timeout`, in the same directory, sets
  `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS=1000` and opens a range while a kernel on another
  stream spins on a flag in host memory. The range must decline with `FENCE_TIMEOUT` after
  about a second and run once. Its body releases the kernel, and a second range opened after that
  must replay every pass from the restored state.
- `tests/range-replay-host-mpi` is the MPI integration test (built and run only when MPI is found).
  Two ranks run a ring halo-exchange solver (`MPI_Sendrecv` and `MPI_Allreduce` every step) in one
  range, with the tool implementing `peer_sync_cb` with MPI collectives. By default ranks mark the
  range with `roctxRangePushA` / `roctxRangePop` / `roctxTrackHostMemory` (`RR_MPI_FRONTEND=roctx`);
  the `#ifdef`-guarded macro front-end is also covered (`RR_MPI_FRONTEND=macro`). The scenarios are
  four lockstep passes (ROCTx and macro), ranks asking for different pass counts (the job runs the
  smaller), one rank opting out with 1 pass (`NO_PASS_COUNT` and `PEER_DECLINED`), one rank leaking
  a device allocation (`ALLOCATION_CHANGED_IN_RANGE` and `PEER_DECLINED`), and one macro rank not
  arming the jump (`HOST_JMP_NOT_SET` and `PEER_DECLINED`). Every pass must end in the same device
  checksum and reduced value, and the MPI call count must match the pass count.
- The `range_replay_peer_sync` suite in `range-replay-tests` needs no GPU. It tests the agreement
  rule, including an exhaustive check that all ranks leave at the same pass boundary.
