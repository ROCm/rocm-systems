# Host replay contract

Range replay re-executes the application's own code between `roctxRangePushA()` and
`roctxRangePop()` (or between the removable `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` macro and
`rocprofiler_range_replay_end()`). Between passes, `siglongjmp` restores registers and the stack
pointer without running C++ destructors or restoring non-volatile enclosing locals.

## Application contract rules

1. **Same thread, same stack frame.** The frame that called `roctxRangePushA()` (or expanded
   `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`) must still be live at the matching `roctxRangePop()` (or
   `rocprofiler_range_replay_end()`).
2. **No live C++ object with a non-trivial destructor across the jump.** Place `std::vector`,
   `std::string`, locks, and RAII guards in a nested `{ ... }` block that closes before
   `roctxRangePop()` / `rocprofiler_range_replay_end()`, or in a helper function called inside the
   range.
3. **Modified locals of the enclosing function must be `volatile`** (or re-initialized inside the
   range). ISO C leaves non-volatile enclosing locals modified between `sigsetjmp` and `siglongjmp`
   indeterminate after re-entry. Locals declared inside the range's nested block or helper function
   are safe.
4. **Register host memory the phase reads and writes** with `roctxTrackHostMemory(ptr, size)` (or
   `rocprofiler_range_replay_host_track_memory(ptr, size)`). Unregistered host memory, files,
   sockets, HIP host state, RNG state, and clocks are not restored.
5. **Synchronize all GPU work before entry and before exit on every pass.** Include asynchronous
   copies and non-compute queues on every participating device (for example,
   `hipDeviceSynchronize()` on each device). The SDK fences every GPU's compute queues against one
   total deadline (`ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`, default `60000` ms); exceeding
   that deadline declines the range with `FENCE_TIMEOUT` while the application keeps running.
6. **No other thread submits GPU work or copies into device memory while the range is open.** Doing
   so declines the range with `CONCURRENT_DISPATCH` or `MEMORY_COPY_IN_RANGE`.
7. **Balanced device allocations only.** `hipMalloc` / `hipFree` pairs inside a pass are accepted.
   Leaking an allocation, freeing/replacing a pre-existing allocation, or using a caching pool
   allocator (`hipMallocAsync`) declines with `ALLOCATION_CHANGED_IN_RANGE`.
8. **Keep once-only side effects on pass 0.** Check `pass == 0` from the return value of
   `roctxRangePushA()` (0 on pass 0, 1..N-1 on replayed passes) or call
   `rocprofiler_range_replay_get_host_pass(&pass)`.
9. **Warm up kernels and lazy libraries before the range.** Launch every kernel of the phase once
   and initialize lazy library workspaces (FFT plans, BLAS handles) before opening the range so
   code objects are already loaded (their `__device__` / `__constant__` globals are captured in the
   entry snapshot) and first-use allocations do not trigger `ALLOCATION_CHANGED_IN_RANGE`.
10. **Nesting behavior:** With primary ROCTx, inner `roctxRangePushA` / `roctxRangePop` pairs
    inside an active replayed range execute as normal markers on every pass. With the removable
    direct-SDK macro path, nested `rocprofiler_range_replay_begin` calls return
    `ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT`.

## Function-call vs. macro comparison

| Aspect | ROCTx function-call API (primary) | `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` (side / removable) |
| --- | --- | --- |
| Header & link | `<rocprofiler-sdk-roctx/roctx.h>`, link `librocprofiler-sdk-roctx` | `<rocprofiler-sdk/experimental/range_replay.h>` + `<setjmp.h>`, link SDK or `dlsym` |
| Jump mechanism | `returns_twice` + `roctxRangePushAReplayable` (`roctx_stub.S` -> `__sigsetjmp@PLT`) | Inline `sigsetjmp` in caller frame |
| Old-binary safety | Safe: old binaries bind to plain `roctxRangePushA` and never replay | N/A |
| Compile-time opt-out | `-DROCTX_DISABLE_RANGE_REPLAY` | `-DROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO` |
| Tool range identity | `data->range_name` (string) + `data->range_id` (FNV-1a hash) | `data->range_id` (`uint64_t`), `data->range_name == NULL` |
| Pass index | Return value of `roctxRangePushA()` (or `rocprofiler_range_replay_get_host_pass`) | `rocprofiler_range_replay_get_host_pass(&pass)` |
| Host memory tracking | `roctxTrackHostMemory(ptr, size)` | `rocprofiler_range_replay_host_track_memory(ptr, size)` |
| Lifecycle | Primary supported API | Temporary; planned for removal |

## What is restored between passes

Restored:

- Tracked coarse-grained device allocations (such as `hipMalloc`) on every GPU agent
- Module-scope `__device__` and `__constant__` variables of executables loaded before range entry
- Host memory regions registered with `roctxTrackHostMemory` /
  `rocprofiler_range_replay_host_track_memory` (overlapping regions restore each byte from the
  earliest capture covering it)

Not restored:

- Unified / managed memory, VM-mapped allocations, and `hipMallocAsync` pools
- Fine-grained device memory
- Unregistered host memory, files, sockets, RNG state, clocks, and `printf` output

## Complete decline status table

Host replay is the only replay path; legacy packet-replay statuses have been removed.

| Status | Meaning |
| --- | --- |
| `REPLAYED` | At least one extra pass ran |
| `NO_DISPATCH` | No GPU dispatch was recorded in pass 0 |
| `NO_PASS_COUNT` | Tool opted out (pass count `<= 1` or `pass_count_cb == NULL`) |
| `MEMORY_COPY_IN_RANGE` | Another thread copied into device memory while the range was open |
| `CONCURRENT_DISPATCH` | Another thread dispatched to a GPU while the range was open |
| `FENCE_TIMEOUT` | Compute-queue fence exceeded `ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS` |
| `SNAPSHOT_FAILED` | Entry or verification (`ROCPROFILER_RANGE_REPLAY_VERIFY=1`) snapshot failed |
| `ALLOCATION_CHANGED_IN_RANGE` | Tracked device allocations changed across a pass |
| `UNSUPPORTED_QUEUE_PATH` | Queue interposition (write-pointer virtualization) is enabled |
| `CODE_OBJECT_CHANGED_IN_RANGE` | A code object was unloaded while the range was open |
| `HOST_JMP_NOT_SET` | Removable direct-SDK path: `begin` called without arming `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` |

## Cost

Per range, host replay pays one fence of every GPU's compute queues and one snapshot of all tracked
device memory on every GPU agent (stored in pinned host memory until `CLOSE`) plus copies of
registered host regions. Per extra pass, it pays one fence, one snapshot restore, and one `memcpy`
per registered host region. Size ranges so snapshot + restore time is small relative to the phase's
own runtime.
