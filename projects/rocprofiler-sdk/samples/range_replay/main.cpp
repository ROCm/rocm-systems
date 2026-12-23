// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Application half of the range replay samples: a multi-dispatch range opened with
// ROCPROFILER_RANGE_REPLAY_HOST_BEGIN (or, in unarmed mode, a bare rocprofiler_range_replay_begin)
// and closed with rocprofiler_range_replay_end.
//
// Range replay is the one replay service the application drives, so unlike the kernel replay
// samples this main has to call into the SDK. It resolves the two entry points with dlsym rather
// than linking rocprofiler-sdk, because linking the SDK into the HIP executable makes HIP report
// hipErrorInvalidDeviceFunction on the first kernel launch on gfx942 (see
// samples/kernel_replay/CMakeLists.txt). The tool library is LD_PRELOADed, so the SDK is already
// in the process and RTLD_DEFAULT finds the symbols.
//
// Extra passes exist only for host replay: end() restores the range's entry state and siglongjmps
// back to the sigsetjmp this application took just before begin(), so the application runs the
// range's code again. RR_APP_MODE selects how the application opens the range, so one application
// can serve the clients that expect a replay and the ones that expect a decline:
//
//   host      (default) the range is armed with sigsetjmp, so a tool that sets host_replay can
//             siglongjmp back to the top of the range
//   unarmed   the range is opened with a bare begin(): no jump buffer is armed, so a tool that
//             asks for host replay is declined with HOST_JMP_NOT_SET and the range runs once

#include "range.hpp"

#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <csetjmp>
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
    auto* begin_fn = reinterpret_cast<decltype(&rocprofiler_range_replay_begin)>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_begin"));
    auto* end_fn = reinterpret_cast<decltype(&rocprofiler_range_replay_end)>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_end"));

    if(begin_fn == nullptr || end_fn == nullptr)
    {
        fprintf(stderr, "[app] FAIL: the range replay API is not in this process\n");
        return EXIT_FAILURE;
    }

    const auto* mode_env = getenv("RR_APP_MODE");
    const auto* mode     = mode_env != nullptr ? mode_env : "host";
    if(std::strcmp(mode, "host") != 0 && std::strcmp(mode, "unarmed") != 0)
    {
        fprintf(stderr, "[app] FAIL: unknown RR_APP_MODE '%s' (host or unarmed)\n", mode);
        return EXIT_FAILURE;
    }
    const bool host_replay = std::strcmp(mode, "host") == 0;

    using jmpbuf_fn_t = void* (*) ();
    auto* jmp_fn      = host_replay ? reinterpret_cast<jmpbuf_fn_t>(
                                     dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_host_jmpbuf"))
                                    : nullptr;
    if(host_replay && jmp_fn == nullptr)
    {
        fprintf(stderr,
                "[app] FAIL: rocprofiler_range_replay_host_jmpbuf is not in this process\n");
        return EXIT_FAILURE;
    }

    int* acc = nullptr;
    HIP_CHECK(hipMalloc(&acc, sizeof(int)));
    HIP_CHECK(hipMemset(acc, 0, sizeof(int)));

    // Everything the range depends on is allocated and settled before it opens: a device
    // allocation left allocated or freed across a range is a decline reason.
    HIP_CHECK(hipDeviceSynchronize());

    // Host replay's sigsetjmp has to be in this frame. end() longjmps back to it, and a setjmp
    // inside begin() would be invalid the moment begin() returned. The first return calls begin;
    // every later return is a replay pass and must not open the range again. sigsetjmp may only be
    // the whole controlling expression of the if (or compared with a constant there), so the two
    // modes open the range in separate branches rather than through one combined condition.
    // begin_status is written after the sigsetjmp and read after the siglongjmp, so it is volatile.
    volatile auto begin_status = ROCPROFILER_STATUS_SUCCESS;
    if(host_replay)
    {
        if(sigsetjmp(*static_cast<sigjmp_buf*>(jmp_fn()), 1) == 0)
            begin_status = begin_fn(kRangeId);
    }
    else
    {
        begin_status = begin_fn(kRangeId);
    }

    if(begin_status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[app] FAIL: rocprofiler_range_replay_begin returned status %d\n",
                static_cast<int>(begin_status));
        return EXIT_FAILURE;
    }

    // 0 -> 1 -> 5 -> 18
    for(uint64_t add = 1; add <= kRangeDispatches; ++add)
    {
        step<<<1, kRangeBlockX>>>(acc, static_cast<int>(add));
        HIP_CHECK(hipGetLastError());
    }

    // The range's own work has to be complete before it closes: end() snapshots the state the
    // application's run left behind, and the host has to have observed the live run first.
    HIP_CHECK(hipDeviceSynchronize());

    if(const auto status = end_fn(); status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[app] FAIL: rocprofiler_range_replay_end returned status %d\n",
                static_cast<int>(status));
        return EXIT_FAILURE;
    }

    int acc_h = 0;
    HIP_CHECK(hipMemcpy(&acc_h, acc, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(acc));

    printf("[app] mode=%s acc=%d\n", mode, acc_h);

    // The application must see exactly the value its own execution of the range produced, whether
    // the range was replayed or declined: the replay window has to be transparent to the
    // application that opened it. The last pass re-ran the range's code too, so a pass that began
    // from state the SDK failed to rewind, or a window that wrote outside the regions it captured,
    // leaves a different number here.
    //
    // That the passes agree with each other is what divergence checking reports, which is why the
    // basic sample runs with ROCPROFILER_RANGE_REPLAY_VERIFY=1.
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
