// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Function-based ROCTx host range-replay sample application.
//
// Compare this file side-by-side with main.cpp (the macro/sigsetjmp front-end):
//   - Includes only <rocprofiler-sdk-roctx/roctx.h> — no experimental range_replay.h, no dlsym,
//     no explicit sigsetjmp, no volatile local variables, and no
//     ROCPROFILER_RANGE_REPLAY_HOST_BEGIN macro.
//   - Runs the exact same non-idempotent 3-dispatch GPU kernel chain (0 -> 1 -> 5 -> 18) plus a
//     host accumulator tracked with roctxTrackHostMemory(), an opted-out "setup" range, and a
//     nested plain "inner_step" range inside the replayed "step_chain" range.

#include "range.hpp"

#include <rocprofiler-sdk-roctx/roctx.h>

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(call)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t _err = (call);                                                                  \
        if(_err != hipSuccess)                                                                     \
        {                                                                                          \
            fprintf(                                                                               \
                stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_err), __FILE__, __LINE__); \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

namespace
{
// Identical non-idempotent kernel chain as main.cpp: 0 -> 1 -> 5 -> 18.
__global__ void
step(int* acc, int add)
{
    if(threadIdx.x == 0) *acc = (*acc * 3) + add;
}
}  // namespace

int
main()
{
    int* acc = nullptr;
    HIP_CHECK(hipMalloc(&acc, sizeof(int)));
    HIP_CHECK(hipMemset(acc, 0, sizeof(int)));
    HIP_CHECK(hipDeviceSynchronize());

    // Host state mutated inside the range: register it with roctxTrackHostMemory() so the SDK
    // snapshots and rewinds it between replay passes alongside GPU memory.
    int host_acc = 0;
    roctxTrackHostMemory(&host_acc, sizeof(host_acc));

    // A replay range before the target range that is not replayed: the client opts "setup" out by
    // leaving pass_count_cb == nullptr, and opting out must not discard pending host memory
    // registrations.
    roctxRangeReplayPush("setup");
    roctxRangeReplayPop();

    // roctxRangeReplayPush() opens a range that a tool can replay. When a tool requests host
    // replay, the matching roctxRangeReplayPop() rewinds GPU + tracked host memory and replays the
    // body. Plain roctxRangePushA() ranges are never replayed.
    roctxRangeReplayPush("step_chain");
    {
        for(uint64_t add = 1; add <= kRangeDispatches; ++add)
        {
            // Plain ROCTx ranges inside a replayed range execute as normal markers on each pass.
            roctxRangePushA("inner_step");
            host_acc = (host_acc * 3) + static_cast<int>(add);
            step<<<1, kRangeBlockX>>>(acc, static_cast<int>(add));
            HIP_CHECK(hipGetLastError());
            roctxRangePop();
        }
        HIP_CHECK(hipDeviceSynchronize());
    }
    roctxRangeReplayPop();

    int acc_h = 0;
    HIP_CHECK(hipMemcpy(&acc_h, acc, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(acc));

    printf("[roctx-app] device_acc=%d host_acc=%d\n", acc_h, host_acc);

    if(acc_h != kExpectedResult || host_acc != kExpectedResult)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: device_acc=%d host_acc=%d (expected %d)\n",
                acc_h,
                host_acc,
                kExpectedResult);
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
