// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// One range of three order-dependent dispatches, for rocprofv3 --replay-mode range-host.
//
// RR_V3_MODE=roctx (default) marks the range with the function-based ROCTx API
// (roctxRangePushA / roctxRangePop / roctxTrackHostMemory).
// RR_V3_MODE=macro opens the same dispatches with the #ifdef-guarded
// ROCPROFILER_RANGE_REPLAY_HOST_BEGIN macro side option.
// When RR_V3_SETUP_RANGE=1 is set in roctx mode, a separate "setup" range launches rr_v3_setup
// before "step_range" so --replay-range-name step_range can be validated.
// Each extra pass re-runs the range code: 0 -> 1 -> 5 -> 18 on device and 0 -> 3 on the tracked
// host counter. The process prints [rr-v3] PASS when the post-range values match one execution.

#include <rocprofiler-sdk-roctx/roctx.h>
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
constexpr uint64_t    kRangeId         = 1;
constexpr const char* kSetupRangeName  = "setup";
constexpr const char* kStepRangeName   = "step_range";
constexpr int         kRangeDispatches = 3;
constexpr int         kExpected        = 18;

__global__ void
rr_v3_setup(int* acc)
{
    if(threadIdx.x == 0) *acc = 0;
}

__global__ void
rr_v3_step(int* acc, int add)
{
    if(threadIdx.x == 0) *acc = (*acc * 3) + add;
}

int
launch_range(int* acc, int* host_steps)
{
    for(int add = 1; add <= kRangeDispatches; ++add)
    {
        rr_v3_step<<<1, 1>>>(acc, add);
        HIP_CHECK(hipGetLastError());
        *host_steps += 1;
    }
    HIP_CHECK(hipDeviceSynchronize());
    return EXIT_SUCCESS;
}
}  // namespace

int
main()
{
    const char* mode_env  = std::getenv("RR_V3_MODE");
    const bool  use_macro = mode_env != nullptr && std::strcmp(mode_env, "macro") == 0;
    const char* setup_env = std::getenv("RR_V3_SETUP_RANGE");
    const bool  run_setup = setup_env != nullptr && std::strcmp(setup_env, "1") == 0;

    int* acc = nullptr;
    HIP_CHECK(hipMalloc(&acc, sizeof(int)));
    HIP_CHECK(hipMemset(acc, 0, sizeof(int)));
    HIP_CHECK(hipDeviceSynchronize());

    int host_steps = 0;

    if(use_macro)
    {
#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
        if(const auto status =
               rocprofiler_range_replay_track_host_memory(&host_steps, sizeof(host_steps));
           status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr, "[rr-v3] FAIL track_host_memory status %d\n", static_cast<int>(status));
            return EXIT_FAILURE;
        }
        rocprofiler_status_t begin_status = ROCPROFILER_STATUS_SUCCESS;
        ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(kRangeId, begin_status);
        if(begin_status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr, "[rr-v3] FAIL begin status %d\n", static_cast<int>(begin_status));
            return EXIT_FAILURE;
        }
        if(launch_range(acc, &host_steps) != EXIT_SUCCESS) return EXIT_FAILURE;
        if(const auto status = rocprofiler_range_replay_end(); status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr, "[rr-v3] FAIL end status %d\n", static_cast<int>(status));
            return EXIT_FAILURE;
        }
#else
        fprintf(stderr, "[rr-v3] FAIL built with ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO\n");
        return EXIT_FAILURE;
#endif
    }
    else
    {
        if(run_setup)
        {
            roctxRangePushA(kSetupRangeName);
            rr_v3_setup<<<1, 1>>>(acc);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
            roctxRangePop();
        }

        roctxTrackHostMemory(&host_steps, sizeof(host_steps));
        roctxRangePushA(kStepRangeName);
        if(launch_range(acc, &host_steps) != EXIT_SUCCESS) return EXIT_FAILURE;
        roctxRangePop();
    }

    int acc_h = 0;
    HIP_CHECK(hipMemcpy(&acc_h, acc, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(acc));

    printf(
        "[rr-v3] mode=%s acc=%d host_steps=%d\n", use_macro ? "macro" : "roctx", acc_h, host_steps);
    if(acc_h != kExpected || host_steps != kRangeDispatches)
    {
        fprintf(stderr,
                "[rr-v3] FAIL acc=%d (expected %d) host_steps=%d (expected %d)\n",
                acc_h,
                kExpected,
                host_steps,
                kRangeDispatches);
        return EXIT_FAILURE;
    }
    printf("[rr-v3] PASS\n");
    return EXIT_SUCCESS;
}
