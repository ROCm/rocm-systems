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

// Integration correctness test for the function-based ROCTx host range-replay front-end.
//
// Verifies on a real GPU workload:
//  1. Function-based roctxRangePushAReplayable("roctx_solver") / roctxRangePop() replays a
//  non-idempotent
//     multi-dispatch GPU kernel chain + host-computed feedback + tracked host memory
//     (roctxTrackHostMemory) identically on every pass.
//  2. Opted-out "roctx_setup" range before the target does not drop pending host-memory tracking.
//  3. Nested replayable ("roctx_inner") and disabled ("roctx_disabled_inner") ranges inside the
//     replayed range keep nesting depth balanced and execute on every pass.
//  4. Top-level ROCTX_DISABLE_RANGE_REPLAY range targeting the exact same range name
//     ("roctx_solver") runs exactly once and is never replayed.
//  5. Equivalence with the macro/sigsetjmp front-end (ROCPROFILER_RANGE_REPLAY_HOST_BEGIN /
//     rocprofiler_range_replay_end): running the identical GPU + tracked host workload produces
//     the exact same device checksum, host state, pass count, and counter record count.

#include "roctx_range.hpp"

#include <rocprofiler-sdk-roctx/roctx.h>
#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <setjmp.h>

#include <cstdint>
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
// Non-idempotent affine step on device memory incorporating a host-computed bias.
__global__ void
rr_roctx_step(uint32_t* buf, int n, uint32_t bias)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) buf[i] = buf[i] * 3u + bias + static_cast<uint32_t>(i & 7);
}

uint64_t
checksum_u32(const uint32_t* buf, int n)
{
    uint64_t h = 14695981039346656037ULL;
    for(int i = 0; i < n; ++i)
    {
        h ^= static_cast<uint64_t>(buf[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

int
env_int(const char* name, int fallback)
{
    const char* v = std::getenv(name);
    if(!v || *v == '\0') return fallback;
    return static_cast<int>(std::strtol(v, nullptr, 10));
}

struct workload_result_t
{
    int      passes_seen                            = 0;
    int      inner_runs                             = 0;
    int      disabled_inner_runs                    = 0;
    uint64_t final_device_checksum                  = 0;
    uint32_t final_host_acc                         = 0;
    uint64_t pass_device_checksums[kRoctxMaxPasses] = {};
    uint32_t pass_host_accs[kRoctxMaxPasses]        = {};
};

int
init_buffers(uint32_t* d_buf, uint32_t* h_buf, uint32_t& host_acc)
{
    for(int i = 0; i < kRoctxElems; ++i)
        h_buf[i] = static_cast<uint32_t>(i + 1);
    host_acc = 7u;
    HIP_CHECK(hipMemcpy(d_buf, h_buf, sizeof(uint32_t) * kRoctxElems, hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());
    return EXIT_SUCCESS;
}

int
run_solver_body(uint32_t*          d_buf,
                uint32_t*          h_buf,
                uint32_t&          host_acc,
                bool               emit_nested_roctx,
                workload_result_t& res)
{
    for(int step = 0; step < kRoctxSteps; ++step)
    {
        if(emit_nested_roctx)
        {
            roctxRangePushA(kRoctxInnerRangeName);
            ++res.inner_runs;
        }

        // Host-side state update feeds the next GPU kernel launch.
        host_acc = host_acc * 5u + static_cast<uint32_t>(step + 1);

        const int block = 256;
        const int grid  = (kRoctxElems + block - 1) / block;
        rr_roctx_step<<<grid, block>>>(d_buf, kRoctxElems, host_acc);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        // Copy back element 0 so host state depends on device execution too.
        uint32_t head = 0;
        HIP_CHECK(hipMemcpy(&head, d_buf, sizeof(uint32_t), hipMemcpyDeviceToHost));
        host_acc ^= (head & 0xFFu);

        if(emit_nested_roctx) roctxRangePop();
    }

    if(emit_nested_roctx)
    {
        rr_roctx_disabled_run_range(
            kRoctxDisabledInnerName,
            [](void* ud) { ++(*static_cast<int*>(ud)); },
            &res.disabled_inner_runs);
    }

    HIP_CHECK(hipMemcpy(h_buf, d_buf, sizeof(uint32_t) * kRoctxElems, hipMemcpyDeviceToHost));
    const int p = res.passes_seen;
    if(p < kRoctxMaxPasses)
    {
        res.pass_device_checksums[p] = checksum_u32(h_buf, kRoctxElems);
        res.pass_host_accs[p]        = host_acc;
    }
    ++res.passes_seen;
    return EXIT_SUCCESS;
}
}  // namespace

int
main()
{
    const int expected_passes = env_int("RR_ROCTX_PASSES", 4);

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
        fprintf(stderr, "[roctx-app] FAIL: range replay symbols not found in process\n");
        return EXIT_FAILURE;
    }

    uint32_t* d_buf = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, sizeof(uint32_t) * kRoctxElems));
    uint32_t h_buf[kRoctxElems];

    // -------------------------------------------------------------------------
    // Part 1: Function-based ROCTx host range replay
    // -------------------------------------------------------------------------
    uint32_t          roctx_host_acc = 0;
    workload_result_t roctx_res{};
    if(init_buffers(d_buf, h_buf, roctx_host_acc) != EXIT_SUCCESS) return EXIT_FAILURE;

    // Register host memory BEFORE an opted-out "roctx_setup" range to verify that opting out does
    // not discard pending host memory registrations.
    roctxTrackHostMemory(&roctx_host_acc, sizeof(roctx_host_acc));

    int setup_runs = 0;
    roctxRangePushA(kRoctxSetupRangeName);
    ++setup_runs;
    roctxRangePop();

    roctxRangePushAReplayable(kRoctxTargetRangeName);
    {
        if(run_solver_body(d_buf, h_buf, roctx_host_acc, true, roctx_res) != EXIT_SUCCESS)
            return EXIT_FAILURE;
    }
    roctxRangePop();

    HIP_CHECK(hipMemcpy(h_buf, d_buf, sizeof(uint32_t) * kRoctxElems, hipMemcpyDeviceToHost));
    roctx_res.final_device_checksum = checksum_u32(h_buf, kRoctxElems);
    roctx_res.final_host_acc        = roctx_host_acc;

    // -------------------------------------------------------------------------
    // Part 2: ROCTX_DISABLE_RANGE_REPLAY negative test (same range name, must never replay)
    // -------------------------------------------------------------------------
    int disabled_top_runs = 0;
    struct disabled_ctx_t
    {
        uint32_t* d_buf;
        int*      runs;
    } dctx{d_buf, &disabled_top_runs};

    rr_roctx_disabled_run_range(
        kRoctxTargetRangeName,
        [](void* ud) {
            auto* c = static_cast<disabled_ctx_t*>(ud);
            ++(*c->runs);
            const int block = 256;
            const int grid  = (kRoctxElems + block - 1) / block;
            rr_roctx_step<<<grid, block>>>(c->d_buf, kRoctxElems, 1u);
            (void) hipDeviceSynchronize();
        },
        &dctx);

    // -------------------------------------------------------------------------
    // Part 3: Macro/sigsetjmp front-end equivalence on the exact same workload
    // -------------------------------------------------------------------------
    uint32_t          macro_host_acc = 0;
    workload_result_t macro_res{};
    if(init_buffers(d_buf, h_buf, macro_host_acc) != EXIT_SUCCESS) return EXIT_FAILURE;

    if(track_fn(&macro_host_acc, sizeof(macro_host_acc)) != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr, "[roctx-app] FAIL: host_track_memory failed for macro range\n");
        return EXIT_FAILURE;
    }

    volatile auto begin_status = ROCPROFILER_STATUS_SUCCESS;
    if(sigsetjmp(*static_cast<sigjmp_buf*>(jmp_fn()), 1) == 0)
        begin_status = begin_fn(kMacroEquivRangeId);

    if(begin_status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(
            stderr, "[roctx-app] FAIL: macro begin returned %d\n", static_cast<int>(begin_status));
        return EXIT_FAILURE;
    }

    if(run_solver_body(d_buf, h_buf, macro_host_acc, false, macro_res) != EXIT_SUCCESS)
        return EXIT_FAILURE;

    if(const auto end_status = end_fn(); end_status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr, "[roctx-app] FAIL: macro end returned %d\n", static_cast<int>(end_status));
        return EXIT_FAILURE;
    }

    HIP_CHECK(hipMemcpy(h_buf, d_buf, sizeof(uint32_t) * kRoctxElems, hipMemcpyDeviceToHost));
    macro_res.final_device_checksum = checksum_u32(h_buf, kRoctxElems);
    macro_res.final_host_acc        = macro_host_acc;

    HIP_CHECK(hipFree(d_buf));

    // -------------------------------------------------------------------------
    // Verify all application-side invariants
    // -------------------------------------------------------------------------
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    const int expected_roctx_passes = expected_passes;
#else
    const int expected_roctx_passes = 1;
#endif

    bool ok = true;
    if(setup_runs != 1)
    {
        fprintf(stderr, "[roctx-app] FAIL: setup_runs=%d (expected 1)\n", setup_runs);
        ok = false;
    }
    if(disabled_top_runs != 1)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: ROCTX_DISABLE_RANGE_REPLAY ran %d times (expected 1)\n",
                disabled_top_runs);
        ok = false;
    }
    if(roctx_res.passes_seen != expected_roctx_passes)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: roctx passes_seen=%d (expected %d)\n",
                roctx_res.passes_seen,
                expected_roctx_passes);
        ok = false;
    }
    if(macro_res.passes_seen != expected_passes)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: macro passes_seen=%d (expected %d)\n",
                macro_res.passes_seen,
                expected_passes);
        ok = false;
    }
    if(roctx_res.inner_runs != expected_roctx_passes * kRoctxSteps)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: inner_runs=%d (expected %d)\n",
                roctx_res.inner_runs,
                expected_roctx_passes * kRoctxSteps);
        ok = false;
    }
    if(roctx_res.disabled_inner_runs != expected_roctx_passes)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: disabled_inner_runs=%d (expected %d)\n",
                roctx_res.disabled_inner_runs,
                expected_roctx_passes);
        ok = false;
    }

    for(int p = 1; p < roctx_res.passes_seen && p < kRoctxMaxPasses; ++p)
    {
        if(roctx_res.pass_device_checksums[p] != roctx_res.pass_device_checksums[0] ||
           roctx_res.pass_host_accs[p] != roctx_res.pass_host_accs[0])
        {
            fprintf(stderr,
                    "[roctx-app] FAIL: roctx pass %d diverged from pass 0 "
                    "(dev %016llx vs %016llx, host %u vs %u)\n",
                    p,
                    static_cast<unsigned long long>(roctx_res.pass_device_checksums[p]),
                    static_cast<unsigned long long>(roctx_res.pass_device_checksums[0]),
                    roctx_res.pass_host_accs[p],
                    roctx_res.pass_host_accs[0]);
            ok = false;
        }
    }

    if(roctx_res.final_device_checksum != macro_res.final_device_checksum ||
       roctx_res.final_host_acc != macro_res.final_host_acc)
    {
        fprintf(stderr,
                "[roctx-app] FAIL: ROCTx vs macro mismatch "
                "(dev %016llx vs %016llx, host %u vs %u)\n",
                static_cast<unsigned long long>(roctx_res.final_device_checksum),
                static_cast<unsigned long long>(macro_res.final_device_checksum),
                roctx_res.final_host_acc,
                macro_res.final_host_acc);
        ok = false;
    }

    printf("[roctx-app] roctx_passes=%d macro_passes=%d dev_hash=%016llx host_acc=%u\n",
           roctx_res.passes_seen,
           macro_res.passes_seen,
           static_cast<unsigned long long>(roctx_res.final_device_checksum),
           roctx_res.final_host_acc);

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
