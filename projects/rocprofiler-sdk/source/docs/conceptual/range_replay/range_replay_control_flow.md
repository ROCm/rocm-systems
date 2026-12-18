(range-replay-control-flow)=

# Control flow

Host range replay re-enters the application. The SDK does not record AQL packets and write them
back to a queue. One thread owns the range. Another thread's dispatch or device write declines it.

## Passes

```mermaid
sequenceDiagram
  participant App as Application thread
  participant ROCTx as libroctx stub
  participant SDK as rocprofiler-sdk
  participant GPU as GPU queues

  App->>ROCTx: roctxRangePushA("name") [returns_twice]
  ROCTx->>SDK: roctxRangePushAReplayable("name", &jmpbuf)
  SDK->>App: CONFIG enter (range_name = "name")
  App->>SDK: pass_count_cb (> 1 passes)
  SDK->>App: CONFIG exit
  SDK->>GPU: fence compute queues
  SDK->>SDK: snapshot every agent's tracked device memory and registered host bytes
  ROCTx->>App: tail-call __sigsetjmp(*jmpbuf, 1) -> returns marker level

  Note over App,GPU: Pass 0. No PASS callback.
  App->>GPU: kernels, copies, hipDeviceSynchronize
  App->>App: host computation
  App->>ROCTx: roctxRangePop()
  ROCTx->>SDK: roctxRangePopReplayable(&jmpbuf, &pass)
  SDK->>GPU: fence
  SDK->>SDK: restore device memory and registered host bytes
  SDK->>App: PASS enter, pass 1
  ROCTx-->>App: siglongjmp(*jmpbuf, 1). Pop does not return.

  Note over App,GPU: Same instructions, pass 1.
  App->>GPU: kernels, copies, hipDeviceSynchronize
  App->>ROCTx: roctxRangePop()
  ROCTx->>SDK: roctxRangePopReplayable(&jmpbuf, &pass)
  SDK->>GPU: fence
  SDK->>App: PASS exit
  SDK->>App: CLOSE, status REPLAYED
  ROCTx-->>App: pop marker and return
```

The same flow also works via the optional `#ifdef`-guarded macro front-end
(`ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` / `rocprofiler_range_replay_end`), which calls `sigsetjmp`
directly in the caller's frame instead of tail-calling `__sigsetjmp` from `roctxRangePushA`.

`sigsetjmp` is the bookmark. It stores the program counter, the stack pointer, the callee-saved
registers, and the signal mask. `siglongjmp` puts the thread back in that posture. The heap is not
in that photograph, so the SDK restores device memory and the host regions registered with
`roctxTrackHostMemory` (or `rocprofiler_range_replay_host_track_memory`) before the jump.

## The stack at the jump

```text
high addresses
  caller of the function that pushed the range
  that function                                 <-- SP saved in the jmp_buf (tail-call from stub)
    kernels, hipDeviceSynchronize, host math
      roctxRangePop / rocprofiler_range_replay_end  <-- SP is here
        siglongjmp sets SP back to the saved frame
        pop/end's frame is discarded
        C++ destructors between push/begin and pop/end do not run
```

After the last pass, pop/end does not jump. It raises CLOSE and returns. The application continues
with the state the last pass produced.

## One pass, inside `end_range`

```text
finish_pass
  |
  +-- read submit epochs
  +-- fence intercepted compute queues on every GPU agent
  +-- snapshot the owning thread's device-write count
  |
  +-- if pass > 0: PASS exit
  |     a dispatch here advances the epoch and is fenced again
  |     a device write from this thread declines MEMORY_COPY_IN_RANGE
  |
  +-- if a pass remains:
  |     writer locks, in agent order, after the fence
  |     restore entry snapshot and registered host regions
  |     drop the locks
  |     host.pass = next          (before the callback, so it is not still pass 0)
  |     PASS enter
  |     return next to roctx_pop_replayable / end()
  |     siglongjmp(next)
  |
  +-- if this was the last pass:
        re-fence callback dispatches
        count divergence
        return 0
        raise CLOSE and return
```

The writer locks are not held across the fence or across a tool callback. The fence rings a queue
doorbell, and that queue's intercept lock can be held by a submitter that is waiting for the
replay lock. A callback that submitted on this thread would otherwise wait for a lock it already
holds.

The compute-queue fence does not wait for an untracked asynchronous copy. The application
synchronizes those, with `hipDeviceSynchronize` or the equivalent, before range entry and before
every range exit.

## Opt-out path

When the tool leaves `pass_count_cb` null or returns `<= 1` at `CONFIG`:

- No entry snapshot of device memory is taken, and no `siglongjmp` happens.
- On the ROCTx path, `roctx_push_replayable` closes the range immediately with `NO_PASS_COUNT`
  without consuming pending host-memory registrations, so inner ROCTx ranges can still be replayed.
- On the macro/begin path, the range runs once and `rocprofiler_range_replay_end` closes it with
  `NO_PASS_COUNT`.

## Components

```text
application
  primary:  roctxRangePushA / roctxRangePop / roctxTrackHostMemory  (libroctx + stub)
  optional: ROCPROFILER_RANGE_REPLAY_HOST_BEGIN / rocprofiler_range_replay_end
        |
        v
range_replay/roctx_replay.cpp             4th ROCTx API table hooks (roctxRangeReplayApiTable_t)
range_replay/api.cpp                      begin, end, track_host_memory, get_host_pass
range_replay/host_replay.cpp              fence, snapshot, restore, pass number
range_replay/replay_callbacks.cpp         CONFIG, PASS, CLOSE
range_replay/range_state.cpp              one range per thread, decline channel
        |
        +-- hsa/queue_controller.cpp      queue lifetime. sync runs without that lock
        +-- hsa/replay_window.cpp         per-agent replay lock, queue drain
        +-- hsa/queue.cpp                 submit epoch, so a dispatch after the fence is seen
        +-- hsa/async_copy.cpp            device-write decline for another thread
        |
        +-- kernel_replay/memory_snapshot device allocations and module variables
        +-- kernel_replay/local_context   PASS toggles, sticky for the later passes
```
