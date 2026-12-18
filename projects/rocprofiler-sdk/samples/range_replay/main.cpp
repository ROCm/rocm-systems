// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Application half of the optional macro-path range replay samples: a multi-dispatch range opened
// with ROCPROFILER_REPLAY_RANGE_BEGIN / ROCPROFILER_REPLAY_RANGE_END (or, in unarmed mode, a bare
// rocprofiler_range_replay_begin / rocprofiler_range_replay_end).
//
// New applications should prefer the function-based ROCTx front-end demonstrated in roctx_main.cpp
// (roctxRangePushA / roctxRangePop / roctxTrackHostMemory). This sample exercises the optional
// #ifdef-guarded macro front-end.
//
// The tool library is LD_PRELOADed. The executable does not link librocprofiler-sdk, because that
// link makes HIP report hipErrorInvalidDeviceFunction on the first kernel launch on gfx942 (see
// samples/kernel_replay/CMakeLists.txt).
//
// RR_APP_MODE selects how the application opens the range:
//   host      (default) the range is opened with ROCPROFILER_REPLAY_RANGE_BEGIN / _END
//   unarmed   the range is opened with a bare begin(): no jump buffer is armed, so a tool that
//             asks for replay is declined with HOST_JMP_NOT_SET and the range runs once

#include "range.hpp"

#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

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
// Advance the accumulator. Each dispatch reads what its predecessor wrote, so the three dispatches
// below are order-dependent and not idempotent: a pass that skipped a dispatch, ran them out of
// order, or started from a state the SDK failed to rewind produces a different number.
__global__ void
step(int* acc, int add)
{
    if(threadIdx.x == 0) *acc = (*acc * 3) + add;
}
}  // namespace

int
main()
{
    const auto* mode_env = getenv("RR_APP_MODE");
    const auto* mode     = mode_env != nullptr ? mode_env : "host";
    if(std::strcmp(mode, "host") != 0 && std::strcmp(mode, "unarmed") != 0)
    {
        fprintf(stderr, "[app] FAIL: unknown RR_APP_MODE '%s' (host or unarmed)\n", mode);
        return EXIT_FAILURE;
    }
    const bool host_replay = std::strcmp(mode, "host") == 0;

    int* acc = nullptr;
    HIP_CHECK(hipMalloc(&acc, sizeof(int)));
    HIP_CHECK(hipMemset(acc, 0, sizeof(int)));

    // Everything the range depends on is allocated and settled before it opens: a device
    // allocation left allocated or freed across a range is a decline reason.
    HIP_CHECK(hipDeviceSynchronize());

    const auto launch = [&]() -> int {
        // 0 -> 1 -> 5 -> 18
        for(uint64_t add = 1; add <= kRangeDispatches; ++add)
        {
            step<<<1, kRangeBlockX>>>(acc, static_cast<int>(add));
            HIP_CHECK(hipGetLastError());
        }

        // The range's own work has to be complete before it closes: end() snapshots the state the
        // application's run left behind, and the host has to have observed the live run first.
        HIP_CHECK(hipDeviceSynchronize());
        return EXIT_SUCCESS;
    };

    if(host_replay)
    {
#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
        ROCPROFILER_REPLAY_RANGE_BEGIN(kRangeId)
        {
            const auto begin_status = rocp_begin_status_;
            if(begin_status != ROCPROFILER_STATUS_SUCCESS)
            {
                fprintf(stderr,
                        "[app] FAIL: rocprofiler_range_replay_begin returned status %d\n",
                        static_cast<int>(begin_status));
                return EXIT_FAILURE;
            }
            if(launch() != EXIT_SUCCESS) return EXIT_FAILURE;
        }
        ROCPROFILER_REPLAY_RANGE_END()
#else
        fprintf(stderr, "[app] FAIL: built with ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO\n");
        return EXIT_FAILURE;
#endif
    }
    else
    {
        if(const auto status = rocprofiler_range_replay_begin(kRangeId);
           status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr,
                    "[app] FAIL: rocprofiler_range_replay_begin returned status %d\n",
                    static_cast<int>(status));
            return EXIT_FAILURE;
        }
        if(launch() != EXIT_SUCCESS) return EXIT_FAILURE;
        if(const auto status = rocprofiler_range_replay_end(); status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr,
                    "[app] FAIL: rocprofiler_range_replay_end returned status %d\n",
                    static_cast<int>(status));
            return EXIT_FAILURE;
        }
    }

    int acc_h = 0;
    HIP_CHECK(hipMemcpy(&acc_h, acc, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(acc));

    printf("[app] mode=%s acc=%d\n", mode, acc_h);

    if(acc_h != kExpectedResult)
    {
        fprintf(stderr,
                "[app] FAIL: acc=%d (expected %d; the replay did not hand back the "
                "application's own result)\n",
                acc_h,
                kExpectedResult);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
