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

// CI performance & overhead regression test for function-based ROCTx host range replay.
//
// Modes (selected via RR_PERF_MODE):
//   notool  No range-replay tool loaded. Measures the zero-replay fast-path overhead of
//           roctxRangePushAReplayable + roctxRangePop vs. plain ROCTX_DISABLE_RANGE_REPLAY
//           roctxRangePushA + roctxRangePop over 200k iterations and enforces a bounded ceiling
//           (catches accidental sigsetjmp, locks, or allocations on the no-tool fast path).
//   replay  Preloaded with range-replay-host-perf-client. Measures:
//             1. Opted-out ROCTx range overhead ("perf_opt_out", 1000 iterations).
//             2. Pass-0, total, and per-replayed-pass GPU replay latency for function-based ROCTx
//                ("perf_roctx") vs. macro/sigsetjmp (kPerfMacroRangeId) across identical GPU
//                workloads, enforcing bounded overhead and exact checksum/pass equivalence.

#include "roctx_range.hpp"

#include <rocprofiler-sdk-roctx/roctx.h>
#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <setjmp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
constexpr const char* kPerfRoctxName   = "perf_roctx";
constexpr const char* kPerfOptOutName  = "perf_opt_out";
constexpr uint64_t    kPerfMacroId     = 0x5E4059;
constexpr int         kPerfElems       = 4096;
constexpr int         kPerfDispatches  = 4;
constexpr int         kPerfFastIters   = 200000;
constexpr int         kPerfOptOutIters = 1000;
constexpr int         kPerfTrials      = 5;

using clock_t_steady = std::chrono::steady_clock;

__global__ void
rr_perf_step(uint32_t* buf, int n, uint32_t bias)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) buf[i] = buf[i] * 3u + bias;
}

int
env_int(const char* name, int fallback)
{
    const char* v = std::getenv(name);
    if(!v || *v == '\0') return fallback;
    return static_cast<int>(std::strtol(v, nullptr, 10));
}

double
median(std::vector<double> v)
{
    if(v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

int
run_notool_benchmark()
{
    // Warm up lazy roctx table initialization before timing.
    roctxRangePushAReplayable("warmup");
    roctxRangePop();
    rr_roctx_disabled_run_range("warmup", nullptr, nullptr);

    const auto t0 = clock_t_steady::now();
    for(int i = 0; i < kPerfFastIters; ++i)
    {
        roctxRangePushAReplayable("fast_path");
        roctxRangePop();
    }
    const auto t1 = clock_t_steady::now();

    const auto t2 = clock_t_steady::now();
    for(int i = 0; i < kPerfFastIters; ++i)
    {
        rr_roctx_disabled_run_range("fast_path", nullptr, nullptr);
    }
    const auto t3 = clock_t_steady::now();

    const double replayable_ns =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / kPerfFastIters;
    const double plain_ns =
        std::chrono::duration<double, std::nano>(t3 - t2).count() / kPerfFastIters;

    printf("[rr-perf] notool fast-path (%d iters): replayable=%.1f ns/pair plain=%.1f ns/pair "
           "ratio=%.2fx\n",
           kPerfFastIters,
           replayable_ns,
           plain_ns,
           plain_ns > 0.0 ? replayable_ns / plain_ns : 1.0);

    // Generous CI-safe ceiling (Debug / ASan / busy VM) that still catches accidental sigsetjmp,
    // heap allocation, or global mutex contention on the zero-replay fast path.
    constexpr double kMaxFastPathNs = 5000.0;
    if(replayable_ns > kMaxFastPathNs)
    {
        fprintf(stderr,
                "[rr-perf] FAIL: no-tool fast-path %.1f ns/pair exceeded ceiling %.1f ns/pair\n",
                replayable_ns,
                kMaxFastPathNs);
        return EXIT_FAILURE;
    }

    printf("[rr-perf] PASS\n");
    return EXIT_SUCCESS;
}

int
run_replay_benchmark()
{
    const int expected_passes = env_int("RR_PERF_PASSES", 4);

    auto* begin_fn = reinterpret_cast<decltype(&rocprofiler_range_replay_begin)>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_begin"));
    auto* end_fn = reinterpret_cast<decltype(&rocprofiler_range_replay_end)>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_end"));
    using jmpbuf_fn_t = void* (*) ();
    auto* jmp_fn =
        reinterpret_cast<jmpbuf_fn_t>(dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_host_jmpbuf"));
    auto* track_fn = reinterpret_cast<decltype(&rocprofiler_range_replay_host_track_memory)>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_host_track_memory"));

    if(begin_fn == nullptr || end_fn == nullptr || jmp_fn == nullptr || track_fn == nullptr)
    {
        fprintf(stderr, "[rr-perf] FAIL: range replay symbols not found in process\n");
        return EXIT_FAILURE;
    }

    // 1. Opted-out ROCTx range overhead when a range-replay tool is attached.
    roctxRangePushA(kPerfOptOutName);
    roctxRangePop();

    const auto opt0 = clock_t_steady::now();
    for(int i = 0; i < kPerfOptOutIters; ++i)
    {
        roctxRangePushA(kPerfOptOutName);
        roctxRangePop();
    }
    const auto   opt1 = clock_t_steady::now();
    const double opt_out_us =
        std::chrono::duration<double, std::micro>(opt1 - opt0).count() / kPerfOptOutIters;

    printf("[rr-perf] opted-out range (%d iters): %.2f us/pair\n", kPerfOptOutIters, opt_out_us);
    constexpr double kMaxOptOutUs = 500.0;
    if(opt_out_us > kMaxOptOutUs)
    {
        fprintf(stderr,
                "[rr-perf] FAIL: opted-out range %.2f us/pair exceeded ceiling %.2f us/pair\n",
                opt_out_us,
                kMaxOptOutUs);
        return EXIT_FAILURE;
    }

    // 2. Function-based ROCTx vs. macro/sigsetjmp GPU replay latency comparison.
    uint32_t* d_buf = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, sizeof(uint32_t) * kPerfElems));
    std::vector<uint32_t> h_init(kPerfElems, 1u);
    std::vector<uint32_t> h_roctx(kPerfElems, 0u);
    std::vector<uint32_t> h_macro(kPerfElems, 0u);

    const int block = 256;
    const int grid  = (kPerfElems + block - 1) / block;

    std::vector<double> roctx_pass0_us{};
    std::vector<double> roctx_total_us{};
    std::vector<double> macro_pass0_us{};
    std::vector<double> macro_total_us{};

    for(int trial = -1; trial < kPerfTrials; ++trial)
    {
        // --- ROCTx trial ---
        HIP_CHECK(
            hipMemcpy(d_buf, h_init.data(), sizeof(uint32_t) * kPerfElems, hipMemcpyHostToDevice));
        HIP_CHECK(hipDeviceSynchronize());

        uint32_t     host_acc   = 3u;
        volatile int pass_count = 0;
        roctxTrackHostMemory(&host_acc, sizeof(host_acc));

        const auto      rt0 = clock_t_steady::now();
        volatile double p0  = 0.0;
        roctxRangePushAReplayable(kPerfRoctxName);
        {
            const auto pt0 = clock_t_steady::now();
            for(int s = 0; s < kPerfDispatches; ++s)
            {
                host_acc = host_acc * 3u + static_cast<uint32_t>(s + 1);
                rr_perf_step<<<grid, block>>>(d_buf, kPerfElems, host_acc);
                HIP_CHECK(hipGetLastError());
            }
            HIP_CHECK(hipDeviceSynchronize());
            const auto pt1 = clock_t_steady::now();
            if(pass_count == 0) p0 = std::chrono::duration<double, std::micro>(pt1 - pt0).count();
            pass_count = pass_count + 1;
        }
        roctxRangePop();
        const auto rt1 = clock_t_steady::now();

        HIP_CHECK(
            hipMemcpy(h_roctx.data(), d_buf, sizeof(uint32_t) * kPerfElems, hipMemcpyDeviceToHost));

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
        const int expect_roctx = expected_passes;
#else
        const int expect_roctx = 1;
#endif
        if(pass_count != expect_roctx)
        {
            fprintf(stderr,
                    "[rr-perf] FAIL: roctx trial %d ran %d passes (expected %d)\n",
                    trial,
                    static_cast<int>(pass_count),
                    expect_roctx);
            return EXIT_FAILURE;
        }

        if(trial >= 0)
        {
            roctx_pass0_us.push_back(static_cast<double>(p0));
            roctx_total_us.push_back(std::chrono::duration<double, std::micro>(rt1 - rt0).count());
        }

        // --- Macro/sigsetjmp trial ---
        HIP_CHECK(
            hipMemcpy(d_buf, h_init.data(), sizeof(uint32_t) * kPerfElems, hipMemcpyHostToDevice));
        HIP_CHECK(hipDeviceSynchronize());

        uint32_t     m_host_acc   = 3u;
        volatile int m_pass_count = 0;
        if(track_fn(&m_host_acc, sizeof(m_host_acc)) != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr, "[rr-perf] FAIL: host_track_memory failed\n");
            return EXIT_FAILURE;
        }

        const auto      mt0 = clock_t_steady::now();
        volatile double mp0 = 0.0;
        volatile auto   st  = ROCPROFILER_STATUS_SUCCESS;
        if(sigsetjmp(*static_cast<sigjmp_buf*>(jmp_fn()), 1) == 0) st = begin_fn(kPerfMacroId);
        if(st != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr, "[rr-perf] FAIL: macro begin failed (%d)\n", static_cast<int>(st));
            return EXIT_FAILURE;
        }
        {
            const auto pt0 = clock_t_steady::now();
            for(int s = 0; s < kPerfDispatches; ++s)
            {
                m_host_acc = m_host_acc * 3u + static_cast<uint32_t>(s + 1);
                rr_perf_step<<<grid, block>>>(d_buf, kPerfElems, m_host_acc);
                HIP_CHECK(hipGetLastError());
            }
            HIP_CHECK(hipDeviceSynchronize());
            const auto pt1 = clock_t_steady::now();
            if(m_pass_count == 0)
                mp0 = std::chrono::duration<double, std::micro>(pt1 - pt0).count();
            m_pass_count = m_pass_count + 1;
        }
        if(end_fn() != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr, "[rr-perf] FAIL: macro end failed\n");
            return EXIT_FAILURE;
        }
        const auto mt1 = clock_t_steady::now();

        HIP_CHECK(
            hipMemcpy(h_macro.data(), d_buf, sizeof(uint32_t) * kPerfElems, hipMemcpyDeviceToHost));

        if(m_pass_count != expected_passes)
        {
            fprintf(stderr,
                    "[rr-perf] FAIL: macro trial %d ran %d passes (expected %d)\n",
                    trial,
                    static_cast<int>(m_pass_count),
                    expected_passes);
            return EXIT_FAILURE;
        }

        if(h_roctx != h_macro || host_acc != m_host_acc)
        {
            fprintf(stderr, "[rr-perf] FAIL: roctx vs macro output mismatch on trial %d\n", trial);
            return EXIT_FAILURE;
        }

        if(trial >= 0)
        {
            macro_pass0_us.push_back(static_cast<double>(mp0));
            macro_total_us.push_back(std::chrono::duration<double, std::micro>(mt1 - mt0).count());
        }
    }

    HIP_CHECK(hipFree(d_buf));

    const double r_p0    = median(roctx_pass0_us);
    const double r_tot   = median(roctx_total_us);
    const double m_p0    = median(macro_pass0_us);
    const double m_tot   = median(macro_total_us);
    const int    replays = std::max(1, expected_passes - 1);
    const double r_pass  = std::max(0.0, r_tot - r_p0) / replays;
    const double m_pass  = std::max(0.0, m_tot - m_p0) / replays;
    const double ratio   = m_tot > 0.0 ? r_tot / m_tot : 1.0;

    printf("[rr-perf] replay (%d passes, median of %d): "
           "roctx pass0=%.1f us total=%.1f us per_replay=%.1f us | "
           "macro pass0=%.1f us total=%.1f us per_replay=%.1f us | "
           "roctx/macro=%.2fx\n",
           expected_passes,
           kPerfTrials,
           r_p0,
           r_tot,
           r_pass,
           m_p0,
           m_tot,
           m_pass,
           ratio);

    // Function-based ROCTx replay uses the exact same host replay engine as macro replay;
    // enforce a generous CI-safe envelope so noisy GPU runners do not flake while catching
    // catastrophic overhead regressions (e.g., extra snapshots or hangs).
    const double ceiling_us = m_tot * 3.0 + 10000.0;
    if(r_tot > ceiling_us)
    {
        fprintf(stderr,
                "[rr-perf] FAIL: roctx total %.1f us exceeded envelope %.1f us (macro=%.1f us)\n",
                r_tot,
                ceiling_us,
                m_tot);
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
}  // namespace

int
main()
{
    const char* mode = std::getenv("RR_PERF_MODE");
    if(mode != nullptr && std::strcmp(mode, "notool") == 0) return run_notool_benchmark();
    return run_replay_benchmark();
}
