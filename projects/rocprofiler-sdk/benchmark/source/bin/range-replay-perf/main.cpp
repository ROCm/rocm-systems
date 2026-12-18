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
// configurable device-memory footprint plus a tracked host buffer. A range replay's fixed cost --
// agent drain, snapshot of the tracked inventory, restore -- is paid once per range instead of once
// per dispatch, so the four positional arguments sweep those terms independently:
//
//   range-replay-perf [ballast_mb] [dispatches] [ranges] [warmup] [options]
//
//   ballast_mb  device memory held live across the range, which is the snapshot footprint
//   dispatches  dispatches inside each range
//   ranges      ranges timed in one run
//   warmup      untimed ranges first: the first range pays for ballast page faults, code object
//               load and the profiler's attach, none of which repeat
//
// Options (also configurable via RR_PERF_* environment variables):
//   --frontend <roctx|macro|both>  Range frontend to benchmark (default: roctx).
//                                  roctx: primary function-based roctxRangePushA / roctxRangePop /
//                                         roctxTrackHostMemory API.
//                                  macro: comparison ROCPROFILER_RANGE_REPLAY_HOST_BEGIN /
//                                         rocprofiler_range_replay_end API (guarded by
//                                         ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO).
//                                  both:  runs roctx and macro back-to-back and reports the
//                                         macro-vs-roctx delta.
//   --mode <replay|notool-fastpath|all>
//                                  Benchmark mode (default: replay).
//                                  notool-fastpath measures zero-replay overhead of
//                                  roctxRangePushAReplayable vs. plain roctxRangePushA vs. macro.
//   --fastpath-iters <N>           Iterations for notool-fastpath (default: 200000).
//   --fastpath-warmup <N>          Warmup iterations for notool-fastpath (default: 1000).
//   --output-json <path>           Write structured JSON metrics to <path>.
//   --output-csv <path>            Append structured CSV rows to <path>.
//
// RR_PERF_USE_RANGE=0 issues the same dispatches without opening a range, so the same workload can
// be measured under kernel replay, which replays one dispatch at a time and needs no range API.
//
// For the macro comparison frontend, the SDK range entry points are resolved with dlsym rather than
// by linking librocprofiler-sdk.so: linking the SDK into a HIP executable makes HIP report
// hipErrorInvalidDeviceFunction on the first launch on gfx942. The function-based ROCTx frontend
// links only librocprofiler-sdk-roctx.so directly.

#include "client.hpp"
#include "roctx_plain_helper.hpp"

#include <rocprofiler-sdk/experimental/range_replay.h>

#ifndef ROCPROFILER_BENCHMARK_HAS_ROCTX
#    define ROCPROFILER_BENCHMARK_HAS_ROCTX 0
#endif

#ifndef ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY
#    define ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY 0
#endif

#if ROCPROFILER_BENCHMARK_HAS_ROCTX
#    include <rocprofiler-sdk-roctx/roctx.h>
#endif

#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <setjmp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
using clock_t_steady = std::chrono::steady_clock;

// Elements each dispatch actually writes. Deliberately tiny and independent of the ballast size.
//
// The snapshot and the between-pass restores are proportional to the tracked footprint and are
// paid once per range, while the dispatches are paid per dispatch per pass. Sizing the kernel's
// working set to the ballast would tie the two together, and the dispatches-per-range sweep would
// then measure GPU work growing with the dispatch count and conclude nothing about whether the
// window cost was amortized. A cheap dispatch over a large footprint is what makes the window cost
// the dominant term.
constexpr int kWorkElems      = 16384;
constexpr int kHostTrackElems = 1024;  // 4 KiB tracked host state rewound across passes

constexpr bool kHasRoctxReplayable =
#if ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY && defined(__x86_64__) && defined(__linux__) &&   \
    (defined(__GNUC__) || defined(__clang__)) && !defined(ROCTX_DISABLE_RANGE_REPLAY)
    true;
#else
    false;
#endif

constexpr bool kHasMacroFrontend =
#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
    true;
#else
    false;
#endif

enum class bench_frontend_t
{
    ROCTX,
    MACRO,
    BOTH,
};

enum class bench_mode_t
{
    REPLAY,
    NOTOOL_FASTPATH,
    ALL,
};

const char*
frontend_name(bench_frontend_t f)
{
    switch(f)
    {
        case bench_frontend_t::ROCTX: return "roctx";
        case bench_frontend_t::MACRO: return "macro";
        case bench_frontend_t::BOTH: return "both";
    }
    return "unknown";
}

const char*
mode_name(bench_mode_t m)
{
    switch(m)
    {
        case bench_mode_t::REPLAY: return "replay";
        case bench_mode_t::NOTOOL_FASTPATH: return "notool-fastpath";
        case bench_mode_t::ALL: return "all";
    }
    return "unknown";
}

bool
parse_frontend(const char* str, bench_frontend_t* out)
{
    if(str == nullptr) return false;
    if(std::strcmp(str, "roctx") == 0)
    {
        *out = bench_frontend_t::ROCTX;
        return true;
    }
    if(std::strcmp(str, "macro") == 0)
    {
        *out = bench_frontend_t::MACRO;
        return true;
    }
    if(std::strcmp(str, "both") == 0)
    {
        *out = bench_frontend_t::BOTH;
        return true;
    }
    return false;
}

bool
parse_mode(const char* str, bench_mode_t* out)
{
    if(str == nullptr) return false;
    if(std::strcmp(str, "replay") == 0)
    {
        *out = bench_mode_t::REPLAY;
        return true;
    }
    if(std::strcmp(str, "notool-fastpath") == 0)
    {
        *out = bench_mode_t::NOTOOL_FASTPATH;
        return true;
    }
    if(std::strcmp(str, "all") == 0)
    {
        *out = bench_mode_t::ALL;
        return true;
    }
    return false;
}

struct options_t
{
    int              ballast_mb      = 32;
    int              dispatches      = 4;
    int              ranges          = 2;
    int              warmup          = 1;
    bool             use_range       = true;
    bench_frontend_t frontend        = bench_frontend_t::ROCTX;
    bench_mode_t     mode            = bench_mode_t::REPLAY;
    int              fastpath_iters  = 200000;
    int              fastpath_warmup = 1000;
    std::string      output_json;
    std::string      output_csv;
    bool             show_help = false;
};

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

using roctx_push_fn_t  = int (*)(const char*);
using roctx_pop_fn_t   = int (*)(void);
using roctx_track_fn_t = void (*)(void*, size_t);

struct roctx_dlsym_api
{
    roctx_push_fn_t  push_replayable = nullptr;
    roctx_push_fn_t  push_plain      = nullptr;
    roctx_pop_fn_t   pop             = nullptr;
    roctx_track_fn_t track_host      = nullptr;
};

roctx_dlsym_api
resolve_roctx_dlsym()
{
    roctx_dlsym_api api{};
    api.push_replayable =
        reinterpret_cast<roctx_push_fn_t>(dlsym(RTLD_DEFAULT, "roctxRangePushAReplayable"));
    api.push_plain = reinterpret_cast<roctx_push_fn_t>(dlsym(RTLD_DEFAULT, "roctxRangePushA"));
    api.pop        = reinterpret_cast<roctx_pop_fn_t>(dlsym(RTLD_DEFAULT, "roctxRangePop"));
    api.track_host =
        reinterpret_cast<roctx_track_fn_t>(dlsym(RTLD_DEFAULT, "roctxTrackHostMemory"));
    return api;
}

#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
using range_begin_fn_t      = rocprofiler_status_t (*)(uint64_t);
using range_end_fn_t        = rocprofiler_status_t (*)(void);
using range_jmpbuf_fn_t     = void* (*) (void);
using range_host_track_fn_t = rocprofiler_status_t (*)(void*, uint64_t);

struct macro_range_api
{
    range_begin_fn_t      begin      = nullptr;
    range_end_fn_t        end        = nullptr;
    range_jmpbuf_fn_t     jmpbuf     = nullptr;
    range_host_track_fn_t host_track = nullptr;
};

macro_range_api
resolve_macro_api()
{
    macro_range_api api{};
    api.begin =
        reinterpret_cast<range_begin_fn_t>(dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_begin"));
    api.end = reinterpret_cast<range_end_fn_t>(dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_end"));
    api.jmpbuf = reinterpret_cast<range_jmpbuf_fn_t>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_host_jmpbuf"));
    api.host_track = reinterpret_cast<range_host_track_fn_t>(
        dlsym(RTLD_DEFAULT, "rocprofiler_range_replay_host_track_memory"));
    return api;
}
#endif

struct workload
{
    float* ballast    = nullptr;
    int*   counter    = nullptr;
    int*   host_buf   = nullptr;
    int    work_elems = 0;
    int    host_elems = 0;
    size_t host_bytes = 0;
    int    dispatches = 0;
};

// Lives in caller memory (outside tracked host regions) so siglongjmp / returns_twice never
// clobbers or rewinds pass accounting or timestamps.
struct range_timing_state
{
    clock_t_steady::time_point t_start{};
    int                        pass_execs    = 0;
    double                     begin_ns      = 0.0;
    double                     pass0_work_ns = 0.0;
    double                     total_ns      = 0.0;
    bool                       host_tracked  = false;
};

struct replay_metrics
{
    bool        valid = false;
    std::string frontend;
    int         ranges               = 0;
    int         total_passes         = 0;
    double      passes_per_range     = 0.0;
    double      wall_ms              = 0.0;
    double      begin_ms             = 0.0;
    double      pass0_work_ms        = 0.0;
    double      replay_ms            = 0.0;
    double      per_range_ms         = 0.0;
    double      per_pass_ms          = 0.0;
    double      per_replayed_pass_ms = 0.0;
    double      per_pass_overhead_ms = 0.0;
    int         counter              = 0;
    int         host_acc             = 0;
    bool        host_tracked         = false;
    bool        ok                   = false;
};

struct comparison_delta
{
    bool   valid                      = false;
    double wall_delta_ms              = 0.0;
    double wall_delta_pct             = 0.0;
    double per_pass_delta_ms          = 0.0;
    double per_replayed_pass_delta_ms = 0.0;
    double begin_delta_ms             = 0.0;
};

struct fastpath_metrics
{
    bool        valid                   = false;
    int         iterations              = 0;
    double      roctx_replayable_ns     = -1.0;
    double      roctx_plain_ns          = -1.0;
    double      macro_ns                = -1.0;
    std::string macro_kind              = "disabled";
    double      roctx_vs_plain_delta_ns = 0.0;
    double      roctx_vs_plain_ratio    = 0.0;
    double      macro_vs_roctx_delta_ns = 0.0;
    double      macro_vs_roctx_ratio    = 0.0;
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

void
touch_host_workload(const workload& w)
{
    for(int i = 0; i < w.host_elems; ++i)
        w.host_buf[i] += w.dispatches;
}

bool
track_host_memory_roctx(const roctx_dlsym_api& dlsym_api, void* ptr, size_t bytes)
{
#if ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY
    (void) dlsym_api;
    roctxTrackHostMemory(ptr, bytes);
    return true;
#else
    if(dlsym_api.track_host != nullptr)
    {
        dlsym_api.track_host(ptr, bytes);
        return true;
    }
    return false;
#endif
}

// Primary function-based ROCTx range. roctxRangePushA and roctxRangePop are called directly in
// this stack frame so the returns_twice stub captures a frame that stays live through the pop.
hipError_t
run_range_roctx(const roctx_dlsym_api& dlsym_api, const workload& w, range_timing_state* state)
{
    state->pass_execs   = 0;
    state->host_tracked = track_host_memory_roctx(dlsym_api, w.host_buf, w.host_bytes);
    state->t_start      = clock_t_steady::now();

#if ROCPROFILER_BENCHMARK_HAS_ROCTX
    (void) roctxRangePushA(kPerfRangeName);
#else
    if(dlsym_api.push_plain != nullptr) (void) dlsym_api.push_plain(kPerfRangeName);
#endif

    const int exec_idx = state->pass_execs++;
    if(exec_idx == 0)
    {
        const auto t_after_begin = clock_t_steady::now();
        state->begin_ns +=
            std::chrono::duration<double, std::nano>(t_after_begin - state->t_start).count();
    }

    const auto t_work_start = clock_t_steady::now();
    if(auto err = launch_dispatches(w); err != hipSuccess) return err;
    touch_host_workload(w);
    if(auto err = hipDeviceSynchronize(); err != hipSuccess) return err;

    if(exec_idx == 0)
    {
        const auto t_work_end = clock_t_steady::now();
        state->pass0_work_ns +=
            std::chrono::duration<double, std::nano>(t_work_end - t_work_start).count();
    }

#if ROCPROFILER_BENCHMARK_HAS_ROCTX
    (void) roctxRangePop();
#else
    if(dlsym_api.pop != nullptr) (void) dlsym_api.pop();
#endif

    const auto t_end = clock_t_steady::now();
    state->total_ns += std::chrono::duration<double, std::nano>(t_end - state->t_start).count();
    return hipSuccess;
}

#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
// Comparison macro-based host range (ROCPROFILER_RANGE_REPLAY_HOST_BEGIN semantics, spelled out
// because the SDK entry points are resolved via dlsym rather than linked into the HIP binary).
hipError_t
run_range_macro(const macro_range_api& api, const workload& w, range_timing_state* state)
{
    state->pass_execs   = 0;
    state->host_tracked = false;
    if(api.host_track != nullptr)
    {
        if(api.host_track(w.host_buf, static_cast<uint64_t>(w.host_bytes)) ==
           ROCPROFILER_STATUS_SUCCESS)
            state->host_tracked = true;
    }

    state->t_start                       = clock_t_steady::now();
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

    const int exec_idx = state->pass_execs++;
    if(exec_idx == 0)
    {
        const auto t_after_begin = clock_t_steady::now();
        state->begin_ns +=
            std::chrono::duration<double, std::nano>(t_after_begin - state->t_start).count();
    }

    const auto t_work_start = clock_t_steady::now();
    if(auto err = launch_dispatches(w); err != hipSuccess) return err;
    touch_host_workload(w);

    // Synchronize before the range closes: _end re-executes the range from the entry state, and
    // the host has to have observed the application's own execution first.
    if(auto err = hipDeviceSynchronize(); err != hipSuccess) return err;

    if(exec_idx == 0)
    {
        const auto t_work_end = clock_t_steady::now();
        state->pass0_work_ns +=
            std::chrono::duration<double, std::nano>(t_work_end - t_work_start).count();
    }

    status = api.end();
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rr-perf] FAIL rocprofiler_range_replay_end returned status %d\n",
                static_cast<int>(status));
        return hipErrorUnknown;
    }

    const auto t_end = clock_t_steady::now();
    state->total_ns += std::chrono::duration<double, std::nano>(t_end - state->t_start).count();
    return hipSuccess;
}
#endif

hipError_t
run_unranged(const workload& w, range_timing_state* state)
{
    const auto t0 = clock_t_steady::now();
    if(auto err = launch_dispatches(w); err != hipSuccess) return err;
    touch_host_workload(w);
    if(auto err = hipDeviceSynchronize(); err != hipSuccess) return err;
    const auto t1 = clock_t_steady::now();

    if(state != nullptr)
    {
        const double ns   = std::chrono::duration<double, std::nano>(t1 - t0).count();
        state->pass_execs = 1;
        state->pass0_work_ns += ns;
        state->total_ns += ns;
    }
    return hipSuccess;
}

template <typename RunnerFn>
hipError_t
measure_replay_series(const char*      label,
                      const options_t& opts,
                      workload&        w,
                      RunnerFn&&       runner,
                      replay_metrics*  out)
{
    out->valid    = false;
    out->frontend = label;
    out->ranges   = opts.ranges;

    std::memset(w.host_buf, 0, w.host_bytes);
    if(auto err = hipMemset(w.counter, 0, sizeof(int)); err != hipSuccess) return err;

    range_timing_state warmup_state{};
    for(int i = 0; i < opts.warmup; ++i)
    {
        if(auto err = runner(&warmup_state); err != hipSuccess) return err;
    }

    // Warmup dispatches and host updates must not be in the transparency counters below.
    std::memset(w.host_buf, 0, w.host_bytes);
    if(auto err = hipMemset(w.counter, 0, sizeof(int)); err != hipSuccess) return err;

    range_timing_state timed{};
    int                total_passes = 0;
    bool               host_tracked = false;

    const auto wall_start = clock_t_steady::now();
    for(int i = 0; i < opts.ranges; ++i)
    {
        if(auto err = runner(&timed); err != hipSuccess) return err;
        total_passes += timed.pass_execs;
        host_tracked = host_tracked || timed.host_tracked;
    }
    const auto wall_end = clock_t_steady::now();

    int counter_h = 0;
    if(auto err = hipMemcpy(&counter_h, w.counter, sizeof(int), hipMemcpyDeviceToHost);
       err != hipSuccess)
        return err;

    const double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double begin_ms      = timed.begin_ns * 1e-6;
    const double pass0_work_ms = timed.pass0_work_ns * 1e-6;
    const double replay_ms     = wall_ms - pass0_work_ms;
    const int    extra_passes  = total_passes - opts.ranges;
    const double passes_per_range =
        (opts.ranges > 0) ? static_cast<double>(total_passes) / static_cast<double>(opts.ranges)
                          : 0.0;

    out->valid            = true;
    out->total_passes     = total_passes;
    out->passes_per_range = passes_per_range;
    out->wall_ms          = wall_ms;
    out->begin_ms         = begin_ms;
    out->pass0_work_ms    = pass0_work_ms;
    out->replay_ms        = replay_ms;
    out->per_range_ms     = (opts.ranges > 0) ? wall_ms / static_cast<double>(opts.ranges) : 0.0;
    out->per_pass_ms      = (total_passes > 0) ? wall_ms / static_cast<double>(total_passes) : 0.0;
    out->per_replayed_pass_ms =
        (extra_passes > 0) ? replay_ms / static_cast<double>(extra_passes) : 0.0;
    out->per_pass_overhead_ms = (total_passes > 0) ? (wall_ms - pass0_work_ms * passes_per_range) /
                                                         static_cast<double>(total_passes)
                                                   : 0.0;
    out->counter              = counter_h;
    out->host_acc             = w.host_buf[0];
    out->host_tracked         = host_tracked;

    const int  expected   = opts.dispatches * opts.ranges;
    const bool device_ok  = (counter_h == expected);
    const bool check_host = (host_tracked || total_passes == opts.ranges);
    const bool host_ok    = (!check_host || w.host_buf[0] == expected);
    out->ok               = device_ok && host_ok;

    std::printf(
        "[rr-perf] frontend=%s ballast_mb=%d dispatches=%d ranges=%d warmup=%d use_range=%d "
        "passes=%.2f wall_ms=%.3f begin_ms=%.3f pass0_work_ms=%.3f per_range_ms=%.3f "
        "per_pass_ms=%.3f per_replayed_pass_ms=%.3f per_pass_overhead_ms=%.3f "
        "counter=%d host_acc=%d host_tracked=%d\n",
        out->frontend.c_str(),
        opts.ballast_mb,
        opts.dispatches,
        opts.ranges,
        opts.warmup,
        opts.use_range ? 1 : 0,
        out->passes_per_range,
        out->wall_ms,
        out->begin_ms,
        out->pass0_work_ms,
        out->per_range_ms,
        out->per_pass_ms,
        out->per_replayed_pass_ms,
        out->per_pass_overhead_ms,
        out->counter,
        out->host_acc,
        out->host_tracked ? 1 : 0);

    if(!device_ok)
    {
        std::fprintf(stderr,
                     "[rr-perf] FAIL (%s) counter=%d expected %d (the replay did not hand back "
                     "the application's own device result)\n",
                     out->frontend.c_str(),
                     counter_h,
                     expected);
    }
    if(!host_ok)
    {
        std::fprintf(stderr,
                     "[rr-perf] FAIL (%s) host_acc=%d expected %d (tracked host memory was not "
                     "rewound cleanly)\n",
                     out->frontend.c_str(),
                     w.host_buf[0],
                     expected);
    }
    return hipSuccess;
}

comparison_delta
compute_delta(const replay_metrics& roctx_m, const replay_metrics& macro_m)
{
    comparison_delta d{};
    if(!roctx_m.valid || !macro_m.valid) return d;

    d.valid          = true;
    d.wall_delta_ms  = macro_m.wall_ms - roctx_m.wall_ms;
    d.wall_delta_pct = (roctx_m.wall_ms > 0.0) ? (100.0 * d.wall_delta_ms / roctx_m.wall_ms) : 0.0;
    d.per_pass_delta_ms          = macro_m.per_pass_ms - roctx_m.per_pass_ms;
    d.per_replayed_pass_delta_ms = macro_m.per_replayed_pass_ms - roctx_m.per_replayed_pass_ms;
    d.begin_delta_ms             = macro_m.begin_ms - roctx_m.begin_ms;

    std::printf("[rr-perf] delta=macro_vs_roctx wall_delta_ms=%+.3f wall_delta_pct=%+.2f%% "
                "per_pass_delta_ms=%+.3f per_replayed_pass_delta_ms=%+.3f begin_delta_ms=%+.3f\n",
                d.wall_delta_ms,
                d.wall_delta_pct,
                d.per_pass_delta_ms,
                d.per_replayed_pass_delta_ms,
                d.begin_delta_ms);
    return d;
}

fastpath_metrics
run_notool_fastpath(const options_t& opts, const roctx_dlsym_api& dlsym_api)
{
    fastpath_metrics m{};
    m.valid      = true;
    m.iterations = opts.fastpath_iters;

    volatile int sink = 0;

    // 1. Replayable ROCTx entry point (roctxRangePushAReplayable + roctxRangePop) with no replay
    // armed.
#if ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY
    if(kHasRoctxReplayable)
    {
        for(volatile int i = 0; i < opts.fastpath_warmup; ++i)
        {
            sink += roctxRangePushA(kPerfFastPathName);
            sink += roctxRangePop();
        }
        const auto t0 = clock_t_steady::now();
        for(volatile int i = 0; i < opts.fastpath_iters; ++i)
        {
            sink += roctxRangePushA(kPerfFastPathName);
            sink += roctxRangePop();
        }
        const auto t1         = clock_t_steady::now();
        m.roctx_replayable_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                                static_cast<double>(opts.fastpath_iters);
    }
#endif
    if(m.roctx_replayable_ns < 0.0 && dlsym_api.push_replayable != nullptr &&
       dlsym_api.pop != nullptr)
    {
        for(volatile int i = 0; i < opts.fastpath_warmup; ++i)
        {
            sink += dlsym_api.push_replayable(kPerfFastPathName);
            sink += dlsym_api.pop();
        }
        const auto t0 = clock_t_steady::now();
        for(volatile int i = 0; i < opts.fastpath_iters; ++i)
        {
            sink += dlsym_api.push_replayable(kPerfFastPathName);
            sink += dlsym_api.pop();
        }
        const auto t1         = clock_t_steady::now();
        m.roctx_replayable_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                                static_cast<double>(opts.fastpath_iters);
    }

    // 2. Plain ROCTx entry point (compiled with ROCTX_DISABLE_RANGE_REPLAY).
    m.roctx_plain_ns = rr_perf_benchmark_roctx_plain_ns(
        kPerfFastPathName, opts.fastpath_warmup, opts.fastpath_iters);

    // 3. Macro entry point (guarded by ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO).
#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
    const auto macro_api = resolve_macro_api();
    if(macro_api.begin != nullptr && macro_api.end != nullptr && macro_api.jmpbuf != nullptr)
    {
        m.macro_kind                         = "sdk";
        volatile rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
        for(volatile int i = 0; i < opts.fastpath_warmup; ++i)
        {
            if(sigsetjmp(*static_cast<sigjmp_buf*>(macro_api.jmpbuf()), 1) == 0)
                status = macro_api.begin(kPerfFastPathId);
            else
                status = ROCPROFILER_STATUS_SUCCESS;
            if(status == ROCPROFILER_STATUS_SUCCESS) (void) macro_api.end();
        }
        const auto t0 = clock_t_steady::now();
        for(volatile int i = 0; i < opts.fastpath_iters; ++i)
        {
            if(sigsetjmp(*static_cast<sigjmp_buf*>(macro_api.jmpbuf()), 1) == 0)
                status = macro_api.begin(kPerfFastPathId);
            else
                status = ROCPROFILER_STATUS_SUCCESS;
            if(status == ROCPROFILER_STATUS_SUCCESS) (void) macro_api.end();
        }
        const auto t1 = clock_t_steady::now();
        m.macro_ns    = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                     static_cast<double>(opts.fastpath_iters);
    }
    else
    {
        // SDK not loaded: ROCPROFILER_RANGE_REPLAY_HOST_BEGIN still executes sigsetjmp(..., 1)
        // unconditionally at the call site, which is the lower bound of its no-tool cost.
        m.macro_kind = "sigsetjmp_floor";
        sigjmp_buf env;
        for(volatile int i = 0; i < opts.fastpath_warmup; ++i)
        {
            if(sigsetjmp(env, 1) == 0) sink += 1;
        }
        const auto t0 = clock_t_steady::now();
        for(volatile int i = 0; i < opts.fastpath_iters; ++i)
        {
            if(sigsetjmp(env, 1) == 0) sink += 1;
        }
        const auto t1 = clock_t_steady::now();
        m.macro_ns    = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                     static_cast<double>(opts.fastpath_iters);
    }
#else
    m.macro_kind = "disabled";
    m.macro_ns   = -1.0;
#endif

    (void) sink;

    if(m.roctx_replayable_ns >= 0.0 && m.roctx_plain_ns > 0.0)
    {
        m.roctx_vs_plain_delta_ns = m.roctx_replayable_ns - m.roctx_plain_ns;
        m.roctx_vs_plain_ratio    = m.roctx_replayable_ns / m.roctx_plain_ns;
    }
    if(m.macro_ns >= 0.0 && m.roctx_replayable_ns > 0.0)
    {
        m.macro_vs_roctx_delta_ns = m.macro_ns - m.roctx_replayable_ns;
        m.macro_vs_roctx_ratio    = m.macro_ns / m.roctx_replayable_ns;
    }

    std::printf(
        "[rr-perf] notool_fastpath iters=%d roctx_replayable_ns=%.2f roctx_plain_ns=%.2f "
        "roctx_vs_plain_delta_ns=%+.2f roctx_vs_plain_ratio=%.2fx macro_ns=%.2f macro_kind=%s "
        "macro_vs_roctx_delta_ns=%+.2f macro_vs_roctx_ratio=%.2fx\n",
        m.iterations,
        m.roctx_replayable_ns,
        m.roctx_plain_ns,
        m.roctx_vs_plain_delta_ns,
        m.roctx_vs_plain_ratio,
        m.macro_ns,
        m.macro_kind.c_str(),
        m.macro_vs_roctx_delta_ns,
        m.macro_vs_roctx_ratio);

    return m;
}

void
write_replay_json_object(std::FILE* fp, const replay_metrics& m)
{
    std::fprintf(fp,
                 "{\n"
                 "      \"frontend\": \"%s\",\n"
                 "      \"ranges\": %d,\n"
                 "      \"total_passes\": %d,\n"
                 "      \"passes_per_range\": %.6f,\n"
                 "      \"wall_ms\": %.6f,\n"
                 "      \"begin_ms\": %.6f,\n"
                 "      \"pass0_work_ms\": %.6f,\n"
                 "      \"replay_ms\": %.6f,\n"
                 "      \"per_range_ms\": %.6f,\n"
                 "      \"per_pass_ms\": %.6f,\n"
                 "      \"per_replayed_pass_ms\": %.6f,\n"
                 "      \"per_pass_overhead_ms\": %.6f,\n"
                 "      \"counter\": %d,\n"
                 "      \"host_acc\": %d,\n"
                 "      \"host_tracked\": %s,\n"
                 "      \"ok\": %s\n"
                 "    }",
                 m.frontend.c_str(),
                 m.ranges,
                 m.total_passes,
                 m.passes_per_range,
                 m.wall_ms,
                 m.begin_ms,
                 m.pass0_work_ms,
                 m.replay_ms,
                 m.per_range_ms,
                 m.per_pass_ms,
                 m.per_replayed_pass_ms,
                 m.per_pass_overhead_ms,
                 m.counter,
                 m.host_acc,
                 m.host_tracked ? "true" : "false",
                 m.ok ? "true" : "false");
}

bool
write_json_report(const std::string&      path,
                  const options_t&        opts,
                  const replay_metrics&   roctx_m,
                  const replay_metrics&   macro_m,
                  const replay_metrics&   unranged_m,
                  const comparison_delta& delta,
                  const fastpath_metrics& fastpath)
{
    std::FILE* fp = std::fopen(path.c_str(), "w");
    if(fp == nullptr)
    {
        std::fprintf(stderr, "[rr-perf] FAIL could not open JSON output '%s'\n", path.c_str());
        return false;
    }

    std::fprintf(fp,
                 "{\n"
                 "  \"config\": {\n"
                 "    \"ballast_mb\": %d,\n"
                 "    \"dispatches\": %d,\n"
                 "    \"ranges\": %d,\n"
                 "    \"warmup\": %d,\n"
                 "    \"use_range\": %s,\n"
                 "    \"frontend\": \"%s\",\n"
                 "    \"mode\": \"%s\",\n"
                 "    \"host_track_bytes\": %zu,\n"
                 "    \"roctx_replayable_compiled\": %s,\n"
                 "    \"macro_frontend_compiled\": %s\n"
                 "  },\n"
                 "  \"replay\": {\n",
                 opts.ballast_mb,
                 opts.dispatches,
                 opts.ranges,
                 opts.warmup,
                 opts.use_range ? "true" : "false",
                 frontend_name(opts.frontend),
                 mode_name(opts.mode),
                 static_cast<size_t>(kHostTrackElems) * sizeof(int),
                 kHasRoctxReplayable ? "true" : "false",
                 kHasMacroFrontend ? "true" : "false");

    bool first_replay_field = true;
    auto emit_sep           = [&]() {
        if(!first_replay_field) std::fprintf(fp, ",\n");
        first_replay_field = false;
    };

    if(roctx_m.valid)
    {
        emit_sep();
        std::fprintf(fp, "    \"roctx\": ");
        write_replay_json_object(fp, roctx_m);
    }
    if(macro_m.valid)
    {
        emit_sep();
        std::fprintf(fp, "    \"macro\": ");
        write_replay_json_object(fp, macro_m);
    }
    if(unranged_m.valid)
    {
        emit_sep();
        std::fprintf(fp, "    \"unranged\": ");
        write_replay_json_object(fp, unranged_m);
    }
    if(delta.valid)
    {
        emit_sep();
        std::fprintf(fp,
                     "    \"macro_vs_roctx\": {\n"
                     "      \"wall_delta_ms\": %.6f,\n"
                     "      \"wall_delta_pct\": %.6f,\n"
                     "      \"per_pass_delta_ms\": %.6f,\n"
                     "      \"per_replayed_pass_delta_ms\": %.6f,\n"
                     "      \"begin_delta_ms\": %.6f\n"
                     "    }",
                     delta.wall_delta_ms,
                     delta.wall_delta_pct,
                     delta.per_pass_delta_ms,
                     delta.per_replayed_pass_delta_ms,
                     delta.begin_delta_ms);
    }

    std::fprintf(fp, "\n  }");

    if(fastpath.valid)
    {
        std::fprintf(fp,
                     ",\n"
                     "  \"notool_fastpath\": {\n"
                     "    \"iterations\": %d,\n"
                     "    \"roctx_replayable_ns\": %.6f,\n"
                     "    \"roctx_plain_ns\": %.6f,\n"
                     "    \"macro_ns\": %.6f,\n"
                     "    \"macro_kind\": \"%s\",\n"
                     "    \"roctx_vs_plain_delta_ns\": %.6f,\n"
                     "    \"roctx_vs_plain_ratio\": %.6f,\n"
                     "    \"macro_vs_roctx_delta_ns\": %.6f,\n"
                     "    \"macro_vs_roctx_ratio\": %.6f\n"
                     "  }",
                     fastpath.iterations,
                     fastpath.roctx_replayable_ns,
                     fastpath.roctx_plain_ns,
                     fastpath.macro_ns,
                     fastpath.macro_kind.c_str(),
                     fastpath.roctx_vs_plain_delta_ns,
                     fastpath.roctx_vs_plain_ratio,
                     fastpath.macro_vs_roctx_delta_ns,
                     fastpath.macro_vs_roctx_ratio);
    }

    std::fprintf(fp, "\n}\n");
    std::fclose(fp);
    return true;
}

bool
write_csv_report(const std::string&      path,
                 const options_t&        opts,
                 const replay_metrics&   roctx_m,
                 const replay_metrics&   macro_m,
                 const replay_metrics&   unranged_m,
                 const comparison_delta& delta,
                 const fastpath_metrics& fastpath)
{
    bool write_header = true;
    if(std::FILE* probe = std::fopen(path.c_str(), "r"))
    {
        std::fseek(probe, 0, SEEK_END);
        write_header = (std::ftell(probe) <= 0);
        std::fclose(probe);
    }

    std::FILE* fp = std::fopen(path.c_str(), "a");
    if(fp == nullptr)
    {
        std::fprintf(stderr, "[rr-perf] FAIL could not open CSV output '%s'\n", path.c_str());
        return false;
    }

    if(write_header)
    {
        std::fprintf(fp,
                     "kind,frontend,ballast_mb,dispatches,ranges,warmup,passes_per_range,wall_ms,"
                     "begin_ms,pass0_work_ms,per_range_ms,per_pass_ms,per_replayed_pass_ms,"
                     "per_pass_overhead_ms,macro_vs_roctx_delta_ms,macro_vs_roctx_delta_pct,"
                     "fastpath_iters,roctx_replayable_ns,roctx_plain_ns,macro_ns,macro_kind,"
                     "roctx_vs_plain_delta_ns,macro_vs_roctx_ns\n");
    }

    auto write_replay_row = [&](const replay_metrics& m) {
        if(!m.valid) return;
        std::fprintf(fp,
                     "replay,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,,,,,,,,,\n",
                     m.frontend.c_str(),
                     opts.ballast_mb,
                     opts.dispatches,
                     opts.ranges,
                     opts.warmup,
                     m.passes_per_range,
                     m.wall_ms,
                     m.begin_ms,
                     m.pass0_work_ms,
                     m.per_range_ms,
                     m.per_pass_ms,
                     m.per_replayed_pass_ms,
                     m.per_pass_overhead_ms);
    };

    write_replay_row(roctx_m);
    write_replay_row(macro_m);
    write_replay_row(unranged_m);

    if(delta.valid)
    {
        std::fprintf(fp,
                     "delta,macro_vs_roctx,%d,%d,%d,%d,,,,,,%.6f,%.6f,,%.6f,%.6f,,,,,,,\n",
                     opts.ballast_mb,
                     opts.dispatches,
                     opts.ranges,
                     opts.warmup,
                     delta.per_pass_delta_ms,
                     delta.per_replayed_pass_delta_ms,
                     delta.wall_delta_ms,
                     delta.wall_delta_pct);
    }

    if(fastpath.valid)
    {
        std::fprintf(
            fp,
            "notool_fastpath,comparison,%d,%d,%d,%d,,,,,,,,,,,%d,%.6f,%.6f,%.6f,%s,%.6f,%.6f\n",
            opts.ballast_mb,
            opts.dispatches,
            opts.ranges,
            opts.warmup,
            fastpath.iterations,
            fastpath.roctx_replayable_ns,
            fastpath.roctx_plain_ns,
            fastpath.macro_ns,
            fastpath.macro_kind.c_str(),
            fastpath.roctx_vs_plain_delta_ns,
            fastpath.macro_vs_roctx_delta_ns);
    }

    std::fclose(fp);
    return true;
}

void
print_usage(const char* prog)
{
    std::printf(
        "Usage: %s [ballast_mb] [dispatches] [ranges] [warmup] [options]\n"
        "\n"
        "Options:\n"
        "  --frontend <roctx|macro|both>        Range frontend (default: roctx, env "
        "RR_PERF_FRONTEND)\n"
        "  --mode <replay|notool-fastpath|all>  Benchmark mode (default: replay, env "
        "RR_PERF_MODE)\n"
        "  --fastpath-iters <N>                 Iterations for notool-fastpath (default: 200000)\n"
        "  --fastpath-warmup <N>                Warmup iterations for notool-fastpath (default: "
        "1000)\n"
        "  --output-json <path>                 Write JSON report (env RR_PERF_OUTPUT_JSON)\n"
        "  --output-csv <path>                  Append CSV rows (env RR_PERF_OUTPUT_CSV)\n"
        "  -h, --help                           Show this help\n",
        prog);
}

bool
parse_options(int argc, char** argv, options_t* opts)
{
    if(const char* env = std::getenv("RR_PERF_USE_RANGE")) opts->use_range = (std::atoi(env) != 0);

    if(const char* env = std::getenv("RR_PERF_FRONTEND"))
    {
        if(!parse_frontend(env, &opts->frontend))
        {
            std::fprintf(stderr, "[rr-perf] FAIL invalid RR_PERF_FRONTEND='%s'\n", env);
            return false;
        }
    }

    if(const char* env = std::getenv("RR_PERF_MODE"))
    {
        if(!parse_mode(env, &opts->mode))
        {
            std::fprintf(stderr, "[rr-perf] FAIL invalid RR_PERF_MODE='%s'\n", env);
            return false;
        }
    }

    if(const char* env = std::getenv("RR_PERF_FASTPATH_ITERS"))
    {
        const int v = std::atoi(env);
        if(v >= 1) opts->fastpath_iters = v;
    }

    if(const char* env = std::getenv("RR_PERF_OUTPUT_JSON")) opts->output_json = env;
    if(const char* env = std::getenv("RR_PERF_OUTPUT_CSV")) opts->output_csv = env;

    std::vector<int> positional;
    for(int i = 1; i < argc; ++i)
    {
        const char* arg      = argv[i];
        auto        next_val = [&](const char* opt_name) -> const char* {
            const size_t len = std::strlen(opt_name);
            if(std::strncmp(arg, opt_name, len) == 0 && arg[len] == '=') return arg + len + 1;
            if(std::strcmp(arg, opt_name) == 0)
            {
                if(i + 1 < argc) return argv[++i];
                std::fprintf(stderr, "[rr-perf] FAIL missing value for %s\n", opt_name);
                return nullptr;
            }
            return nullptr;
        };

        if(std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0)
        {
            opts->show_help = true;
            return true;
        }
        if(std::strncmp(arg, "--frontend", 10) == 0 && (arg[10] == '\0' || arg[10] == '='))
        {
            const char* val = next_val("--frontend");
            if(!parse_frontend(val, &opts->frontend))
            {
                std::fprintf(stderr,
                             "[rr-perf] FAIL invalid --frontend '%s' (expected roctx|macro|both)\n",
                             val ? val : "");
                return false;
            }
            continue;
        }
        if(std::strncmp(arg, "--mode", 6) == 0 && (arg[6] == '\0' || arg[6] == '='))
        {
            const char* val = next_val("--mode");
            if(!parse_mode(val, &opts->mode))
            {
                std::fprintf(
                    stderr,
                    "[rr-perf] FAIL invalid --mode '%s' (expected replay|notool-fastpath|all)\n",
                    val ? val : "");
                return false;
            }
            continue;
        }
        if(std::strncmp(arg, "--fastpath-iters", 16) == 0 && (arg[16] == '\0' || arg[16] == '='))
        {
            const char* val = next_val("--fastpath-iters");
            if(val == nullptr) return false;
            const int v          = std::atoi(val);
            opts->fastpath_iters = (v < 1) ? 1 : v;
            continue;
        }
        if(std::strncmp(arg, "--fastpath-warmup", 17) == 0 && (arg[17] == '\0' || arg[17] == '='))
        {
            const char* val = next_val("--fastpath-warmup");
            if(val == nullptr) return false;
            const int v           = std::atoi(val);
            opts->fastpath_warmup = (v < 0) ? 0 : v;
            continue;
        }
        if(std::strncmp(arg, "--output-json", 13) == 0 && (arg[13] == '\0' || arg[13] == '='))
        {
            const char* val = next_val("--output-json");
            if(val == nullptr) return false;
            opts->output_json = val;
            continue;
        }
        if(std::strncmp(arg, "--output-csv", 12) == 0 && (arg[12] == '\0' || arg[12] == '='))
        {
            const char* val = next_val("--output-csv");
            if(val == nullptr) return false;
            opts->output_csv = val;
            continue;
        }
        if(arg[0] == '-')
        {
            std::fprintf(stderr, "[rr-perf] FAIL unknown option '%s'\n", arg);
            return false;
        }
        positional.push_back(std::atoi(arg));
    }

    if(positional.size() > 0) opts->ballast_mb = (positional[0] < 1) ? 1 : positional[0];
    if(positional.size() > 1) opts->dispatches = (positional[1] < 1) ? 1 : positional[1];
    if(positional.size() > 2) opts->ranges = (positional[2] < 1) ? 1 : positional[2];
    if(positional.size() > 3) opts->warmup = (positional[3] < 0) ? 0 : positional[3];
    return true;
}
}  // namespace

int
main(int argc, char** argv)
{
    options_t opts{};
    if(!parse_options(argc, argv, &opts)) return EXIT_FAILURE;
    if(opts.show_help)
    {
        print_usage(argv[0]);
        return EXIT_SUCCESS;
    }

    const auto roctx_dlsym = resolve_roctx_dlsym();

    fastpath_metrics fastpath{};
    replay_metrics   roctx_m{};
    replay_metrics   macro_m{};
    replay_metrics   unranged_m{};
    comparison_delta delta{};

    if(opts.mode == bench_mode_t::NOTOOL_FASTPATH || opts.mode == bench_mode_t::ALL)
    {
        fastpath = run_notool_fastpath(opts, roctx_dlsym);
    }

    bool all_ok = true;

    if(opts.mode == bench_mode_t::REPLAY || opts.mode == bench_mode_t::ALL)
    {
        const bool want_roctx = opts.use_range && (opts.frontend == bench_frontend_t::ROCTX ||
                                                   opts.frontend == bench_frontend_t::BOTH);
        const bool want_macro = opts.use_range && (opts.frontend == bench_frontend_t::MACRO ||
                                                   opts.frontend == bench_frontend_t::BOTH);

        if(want_roctx && !kHasRoctxReplayable)
        {
            std::fprintf(
                stderr,
                "[rr-perf] FAIL roctx frontend requires replay-aware roctx.h "
                "(roctxRangePushAReplayable + roctxTrackHostMemory); rebuild against updated "
                "rocprofiler-sdk-roctx or pass --frontend macro\n");
            return EXIT_FAILURE;
        }

#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
        macro_range_api macro_api{};
        if(want_macro)
        {
            macro_api = resolve_macro_api();
            if(macro_api.begin == nullptr || macro_api.end == nullptr ||
               macro_api.jmpbuf == nullptr)
            {
                std::fprintf(stderr,
                             "[rr-perf] FAIL the macro range replay API is not in this process\n");
                return EXIT_FAILURE;
            }
        }
#else
        if(want_macro)
        {
            std::fprintf(stderr,
                         "[rr-perf] FAIL macro frontend disabled at compile time "
                         "(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)\n");
            return EXIT_FAILURE;
        }
#endif

        const size_t ballast_bytes = static_cast<size_t>(opts.ballast_mb) * 1024U * 1024U;
        const int    ballast_elems = static_cast<int>(ballast_bytes / sizeof(float));

        std::vector<int> host_storage(static_cast<size_t>(kHostTrackElems), 0);

        workload w{};
        w.dispatches = opts.dispatches;
        w.work_elems = (ballast_elems < kWorkElems) ? ballast_elems : kWorkElems;
        w.host_buf   = host_storage.data();
        w.host_elems = kHostTrackElems;
        w.host_bytes = host_storage.size() * sizeof(int);

        HIP_CHECK(hipMalloc(&w.ballast, ballast_bytes));
        HIP_CHECK(hipMalloc(&w.counter, sizeof(int)));
        HIP_CHECK(hipMemset(w.ballast, 0, ballast_bytes));
        HIP_CHECK(hipMemset(w.counter, 0, sizeof(int)));

        // Launch every kernel once before the first range: a code object loaded inside a host
        // range has its __device__ variables left out of the between-pass rewind.
        HIP_CHECK(run_unranged(w, nullptr));
        HIP_CHECK(hipMemset(w.counter, 0, sizeof(int)));

        if(!opts.use_range)
        {
            HIP_CHECK(measure_replay_series(
                "unranged",
                opts,
                w,
                [&](range_timing_state* st) { return run_unranged(w, st); },
                &unranged_m));
            all_ok = all_ok && unranged_m.ok;
        }
        else
        {
            if(want_roctx)
            {
                HIP_CHECK(measure_replay_series(
                    "roctx",
                    opts,
                    w,
                    [&](range_timing_state* st) { return run_range_roctx(roctx_dlsym, w, st); },
                    &roctx_m));
                all_ok = all_ok && roctx_m.ok;
            }
#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
            if(want_macro)
            {
                HIP_CHECK(measure_replay_series(
                    "macro",
                    opts,
                    w,
                    [&](range_timing_state* st) { return run_range_macro(macro_api, w, st); },
                    &macro_m));
                all_ok = all_ok && macro_m.ok;
            }
#endif
            if(roctx_m.valid && macro_m.valid) delta = compute_delta(roctx_m, macro_m);
        }

        HIP_CHECK(hipFree(w.ballast));
        HIP_CHECK(hipFree(w.counter));
    }

    if(!opts.output_json.empty())
    {
        if(!write_json_report(
               opts.output_json, opts, roctx_m, macro_m, unranged_m, delta, fastpath))
            return EXIT_FAILURE;
    }
    if(!opts.output_csv.empty())
    {
        if(!write_csv_report(opts.output_csv, opts, roctx_m, macro_m, unranged_m, delta, fastpath))
            return EXIT_FAILURE;
    }

    if(!all_ok) return EXIT_FAILURE;

    std::printf("[rr-perf] PASS\n");
    return EXIT_SUCCESS;
}
