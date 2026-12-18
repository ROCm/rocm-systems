# Host replay contract

Range replay jumps back over the code between `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` and
`rocprofiler_range_replay_end()`. The jump restores registers and the stack pointer, as
`siglongjmp` does, and it does not run C++ destructors. Code inside the phase must follow these rules.

1. **Same thread, same function.** The frame that expanded the begin macro must still be live at the end call.
2. **No live object with a destructor across the jump.** Put such objects in a nested block that closes before the end call, or in a function the phase calls.
3. **Locals the phase modifies are `volatile`, or are set again inside the phase.** A local declared inside the phase is fine.
4. **Host memory the phase reads and writes is registered** with `rocprofiler_range_replay_host_track_memory(ptr, size)` before the begin marker. Unregistered host memory, files, sockets, and random-number state are not restored.
5. **Wait for GPU work before begin, and before end on every pass.** Include async copies and non-compute queues. `hipDeviceSynchronize` on each device the phase uses is the usual call. A fence waits at most `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` in total (60 seconds by default). Past that, the phase is declined with `CONCURRENT_DISPATCH`, and the application keeps running.
6. **No other thread submits GPU work or copies into device memory while the phase is open.**
7. **`hipMalloc` and `hipFree` pairs inside the phase are balanced.** `hipMallocAsync` caches across frees and is not a balanced pair.
8. **Once-only work stays on pass 0.** `rocprofiler_range_replay_get_host_pass()` returns 0 for the application's own run, and 1, 2, ... for the extra passes.
9. **Ranges are per thread and do not nest.**
10. **Launch every kernel of the phase once before the phase** so that modules load and first-use allocations happen before the snapshot.

## Pass count on more than one GPU

A range has one pass count, chosen when it opens. It uses the widest counter-group list any GPU was given. Give every GPU in the phase the same groups.

## What is restored between passes

Restored:

- Coarse-grained device allocations (for example from `hipMalloc`) on every GPU
- Module-scope `__device__` and `__constant__` variables
- Host regions registered with `rocprofiler_range_replay_host_track_memory`

Not restored:

- Unified and managed memory, and `hipMallocAsync` pools
- Fine-grained device memory
- Unregistered host memory, files, sockets, random-number generator state, and the clock

## When a phase is declined

Range replay declines a phase it cannot repeat safely. The phase then runs once, the application's results are unchanged, and the extra groups are missing from the counter file. The file does not record the reason. A custom tool reads the reason from the `CLOSE` callback.

Declines happen when:

- another thread launches kernels or copies into device memory while the phase is open
- GPU work is still running at the begin marker, or at the end of a pass, when the fence times out
- the phase leaks a device allocation or frees a buffer that existed before it
- a module is unloaded inside the phase
- the phase was not opened with `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`
- the snapshot cannot be allocated

## Cost

Range replay takes one snapshot of every GPU per phase, held until the range closes. Each extra pass costs one restore of that snapshot plus a copy of each registered host region. The passes run at the application's speed. Shrink the phase so the snapshot is small relative to the phase's runtime.
