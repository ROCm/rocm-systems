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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// Application half of the range replay benchmark workload.
//
// Times a number of ranges, each containing a configurable number of dispatches over a
// configurable device-memory footprint. A range replay's fixed cost -- agent drain, snapshot of the
// tracked inventory, restore -- is paid once per range instead of once per dispatch, so the three
// arguments are the three terms of that cost and the benchmark sweeps them independently:
//
//   range-replay-perf <ballast_mb> <dispatches> <ranges> <warmup>
//
//   ballast_mb  device memory held live across the range, which is the snapshot footprint
//   dispatches  dispatches inside each range
//   ranges      ranges timed in one run
//   warmup      untimed ranges first: the first range pays for ballast page faults, code object
//               load and the profiler's attach, none of which repeat
//
// The ranges are host-replay ranges: the extra passes siglongjmp back to the top of the range and
// run it again, which is why the range body is one function with no non-trivial automatic objects.
//
// RR_PERF_USE_RANGE=0 issues the same dispatches without opening a range, so the same workload can
// be measured under kernel replay, which replays one dispatch at a time and needs no range API.
//
// Like the range replay samples, the two API entry points are resolved with dlsym rather than by
// linking rocprofiler-sdk: linking the SDK into a HIP executable makes HIP report
// hipErrorInvalidDeviceFunction on the first launch on gfx942. The tool is loaded into the process
// before main, so the symbols are already there.

#include "client.hpp"

#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <setjmp.h>

#include <chrono>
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
// Elements each dispatch actually writes. Deliberately tiny and independent of the ballast size.
//
// The snapshot and the between-pass restores are proportional to the tracked footprint and are
// paid once per range, while the dispatches are paid per dispatch per pass. Sizing the kernel's
// working set to the ballast would tie the two together, and the dispatches-per-range sweep would
// then measure GPU work growing with the dispatch count and conclude nothing about whether the
// window cost was amortized. A cheap dispatch over a large footprint is what makes the window cost
// the dominant term.
constexpr int kWorkElems = 16384;

// Bumps a counter so the application can tell afterwards whether replay handed back its own
// result, and writes a small slice of the ballast so the dispatches are not optimized away.
__global__ void
touch(float* ballast, int n, int* counter)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        ballast[i] = ballast[i] * 1.0001f + 0.001f;
    if(blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(counter, 1);
}

using range_begin_fn_t  = decltype(&rocprofiler_range_replay_begin);
using range_end_fn_t    = decltype(&rocprofiler_range_replay_end);
using range_jmpbuf_fn_t = decltype(&rocprofiler_range_replay_host_jmpbuf);

struct range_api
{
    range_begin_fn_t  begin  = nullptr;
    range_end_fn_t    end    = nullptr;
    range_jmpbuf_fn_t jmpbuf = nullptr;
};

struct workload
{
    float* ballast;
    int*   counter;
    int    work_elems;
    int    dispatches;
};

hipError_t
launch_dispatches(const workload& w)
{
    for(int i = 0; i < w.dispatches; ++i)
    {
        touch<<<32, 64>>>(w.ballast, w.work_elems, w.counter);
        if(auto err = hipGetLastError(); err != hipSuccess) return err;
    }
    return hipSuccess;
}

// One range, start to finish. Allocation inside a range is a decline reason, so everything the
// range touches is allocated by the caller and only launches happen in here.
//
// The jump target is a frame that must still be live at _end, so the whole range is this function.
// Nothing here holds a destructor across the jump. ROCPROFILER_RANGE_REPLAY_HOST_BEGIN is spelled
// out because the entry points are resolved with dlsym, not linked. status is written after the
// sigsetjmp and read after a siglongjmp, so it is volatile.
hipError_t
run_range(const range_api& api, const workload& w)
{
    volatile rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
    if(sigsetjmp(*static_cast<sigjmp_buf*>(api.jmpbuf()), 1) == 0)
        status = api.begin(kPerfRangeId);
    else
        status = ROCPROFILER_STATUS_SUCCESS;

    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        // Distinct from a decline, which is reported to the tool at CLOSE and leaves this call
        // successful. Reaching here means the range never opened at all.
        fprintf(stderr,
                "[rr-perf] FAIL rocprofiler_range_replay_begin returned status %d\n",
                static_cast<int>(status));
        return hipErrorUnknown;
    }

    if(auto err = launch_dispatches(w); err != hipSuccess) return err;

    // Synchronize before the range closes: _end re-executes the range from the entry state, and
    // the host has to have observed the application's own execution first.
    if(auto err = hipDeviceSynchronize(); err != hipSuccess) return err;

    status = api.end();
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rr-perf] FAIL rocprofiler_range_replay_end returned status %d\n",
                static_cast<int>(status));
        return hipErrorUnknown;
    }
    return hipSuccess;
}

hipError_t
run_unranged(const workload& w)
{
    if(auto err = launch_dispatches(w); err != hipSuccess) return err;
    return hipDeviceSynchronize();
}

int
read_arg(int argc, char** argv, int index, int fallback, int minimum)
{
    const int v = (argc > index) ? std::atoi(argv[index]) : fallback;
    return (v < minimum) ? minimum : v;
}
}  // namespace

int
main(int argc, char** argv)
{
    const int ballast_mb = read_arg(argc, argv, 1, 32, 1);
    const int dispatches = read_arg(argc, argv, 2, 4, 1);
    const int ranges     = read_arg(argc, argv, 3, 2, 1);
    const int warmup     = read_arg(argc, argv, 4, 1, 0);

    const char* use_range_env = std::getenv("RR_PERF_USE_RANGE");
    const bool  use_range     = (use_range_env == nullptr || std::atoi(use_range_env) != 0);

    range_api api{};
    if(use_range)
    {
        api.begin = reinterpret_cast<range_begin_fn_t>(
            dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_begin"));
        api.end =
            reinterpret_cast<range_end_fn_t>(dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_end"));
        api.jmpbuf = reinterpret_cast<range_jmpbuf_fn_t>(
            dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_host_jmpbuf"));
        if(api.begin == nullptr || api.end == nullptr || api.jmpbuf == nullptr)
        {
            fprintf(stderr, "[rr-perf] FAIL the range replay API is not in this process\n");
            return EXIT_FAILURE;
        }
    }

    const size_t ballast_bytes = static_cast<size_t>(ballast_mb) * 1024U * 1024U;
    const int    ballast_elems = static_cast<int>(ballast_bytes / sizeof(float));

    workload w{};
    w.dispatches = dispatches;
    w.work_elems = (ballast_elems < kWorkElems) ? ballast_elems : kWorkElems;
    HIP_CHECK(hipMalloc(&w.ballast, ballast_bytes));
    HIP_CHECK(hipMalloc(&w.counter, sizeof(int)));
    HIP_CHECK(hipMemset(w.ballast, 0, ballast_bytes));
    HIP_CHECK(hipMemset(w.counter, 0, sizeof(int)));

    // Launch every kernel once before the first range: a code object loaded inside a host range
    // has its __device__ variables left out of the between-pass rewind.
    HIP_CHECK(run_unranged(w));
    HIP_CHECK(hipMemset(w.counter, 0, sizeof(int)));

    const auto run = [&]() -> hipError_t {
        return use_range ? run_range(api, w) : run_unranged(w);
    };

    for(int i = 0; i < warmup; ++i)
        HIP_CHECK(run());

    // Warmup dispatches must not be in the counter: it is the transparency check below.
    HIP_CHECK(hipMemset(w.counter, 0, sizeof(int)));

    using clock      = std::chrono::steady_clock;
    const auto start = clock::now();
    for(int i = 0; i < ranges; ++i)
        HIP_CHECK(run());
    const auto   end     = clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(end - start).count();

    int counter_h = 0;
    HIP_CHECK(hipMemcpy(&counter_h, w.counter, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(w.ballast));
    HIP_CHECK(hipFree(w.counter));

    std::printf("[rr-perf] ballast_mb=%d dispatches=%d ranges=%d warmup=%d use_range=%d "
                "wall_ms=%.3f counter=%d\n",
                ballast_mb,
                dispatches,
                ranges,
                warmup,
                use_range ? 1 : 0,
                wall_ms,
                counter_h);

    // The range-exit restore puts back the state the application's own execution produced, so the
    // counter must read exactly the number of dispatches the application issued -- no more, even
    // though replay ran them several more times. A replay that leaked a pass's writes past the
    // window, or failed to restore, lands here.
    const int expected = dispatches * ranges;
    if(counter_h != expected)
    {
        std::fprintf(stderr,
                     "[rr-perf] FAIL counter=%d expected %d (the replay did not hand back the "
                     "application's own result)\n",
                     counter_h,
                     expected);
        return EXIT_FAILURE;
    }

    std::printf("[rr-perf] PASS\n");
    return EXIT_SUCCESS;
}
