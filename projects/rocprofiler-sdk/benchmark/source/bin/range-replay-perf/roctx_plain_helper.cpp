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

// Compiled with ROCTX_DISABLE_RANGE_REPLAY so roctxRangePushA binds to the plain non-replayable
// symbol. Placing the timed loop inside this translation unit avoids cross-TU call overhead in
// the nanosecond comparison against roctxRangePushAReplayable.

#ifndef ROCTX_DISABLE_RANGE_REPLAY
#    define ROCTX_DISABLE_RANGE_REPLAY
#endif

#include "roctx_plain_helper.hpp"

#ifndef ROCPROFILER_BENCHMARK_HAS_ROCTX
#    define ROCPROFILER_BENCHMARK_HAS_ROCTX 0
#endif

#if ROCPROFILER_BENCHMARK_HAS_ROCTX
#    include <rocprofiler-sdk-roctx/roctx.h>
#else
#    include <dlfcn.h>
#endif

#include <chrono>

double
rr_perf_benchmark_roctx_plain_ns(const char* name, int warmup_iters, int timed_iters)
{
    if(timed_iters <= 0) return -1.0;

    using clock_t_steady = std::chrono::steady_clock;
    volatile int sink    = 0;

#if ROCPROFILER_BENCHMARK_HAS_ROCTX
    for(volatile int i = 0; i < warmup_iters; ++i)
    {
        sink += roctxRangePushA(name);
        sink += roctxRangePop();
    }

    const auto t0 = clock_t_steady::now();
    for(volatile int i = 0; i < timed_iters; ++i)
    {
        sink += roctxRangePushA(name);
        sink += roctxRangePop();
    }
    const auto t1 = clock_t_steady::now();
    (void) sink;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() /
           static_cast<double>(timed_iters);
#else
    using push_fn_t = int (*)(const char*);
    using pop_fn_t  = int (*)(void);

    auto* push_fn = reinterpret_cast<push_fn_t>(dlsym(RTLD_DEFAULT, "roctxRangePushA"));
    auto* pop_fn  = reinterpret_cast<pop_fn_t>(dlsym(RTLD_DEFAULT, "roctxRangePop"));
    if(push_fn == nullptr || pop_fn == nullptr) return -1.0;

    for(volatile int i = 0; i < warmup_iters; ++i)
    {
        sink += push_fn(name);
        sink += pop_fn();
    }

    const auto t0 = clock_t_steady::now();
    for(volatile int i = 0; i < timed_iters; ++i)
    {
        sink += push_fn(name);
        sink += pop_fn();
    }
    const auto t1 = clock_t_steady::now();
    (void) sink;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() /
           static_cast<double>(timed_iters);
#endif
}
