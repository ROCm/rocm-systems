// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Integration test for host range replay containing multi-GPU RCCL collectives.
//
// Primary path: function-based roctxRangePushA / roctxRangePop / roctxTrackHostMemory.
// Side option: macro/sigsetjmp host range replay on the identical multi-GPU RCCL workload.
//
// Inside each range:
//   - Updates a tracked host accumulator (which feeds a non-idempotent pre-collective GPU kernel).
//   - Runs a grouped multi-GPU ncclAllReduce (in-place on pass buffers) across all active GPUs.
//   - Runs a post-collective GPU kernel incorporating the collective result and updates host state.
// Verifies that every replayed pass produces the identical device checksum across all GPUs and
// identical host accumulator, and that function-based ROCTx and macro front-ends match bit-for-bit.

#include "range.hpp"

#include <rocprofiler-sdk-roctx/roctx.h>
#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <dlfcn.h>
#include <setjmp.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t _err = (call);                                                                  \
        if(_err != hipSuccess)                                                                     \
        {                                                                                          \
            fprintf(stderr,                                                                        \
                    "[app] HIP error '%s' at %s:%d\n",                                             \
                    hipGetErrorString(_err),                                                       \
                    __FILE__,                                                                      \
                    __LINE__);                                                                     \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

#define NCCL_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        ncclResult_t _res = (call);                                                                \
        if(_res != ncclSuccess)                                                                    \
        {                                                                                          \
            fprintf(stderr,                                                                        \
                    "[app] NCCL error '%s' at %s:%d\n",                                            \
                    ncclGetErrorString(_res),                                                      \
                    __FILE__,                                                                      \
                    __LINE__);                                                                     \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

namespace
{
__global__ void
pre_collective_scale(int32_t* buf, int n, int32_t bias)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) buf[i] = buf[i] * 2 + bias + (i & 7);
}

__global__ void
post_collective_mix(int32_t* dst, const int32_t* src, int n, int32_t rank_tag)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) dst[i] = src[i] + rank_tag + 1;
}

uint64_t
checksum_i32(const std::vector<int32_t>& buf)
{
    uint64_t h = 14695981039346656037ULL;
    for(const int32_t v : buf)
    {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(v));
        h *= 1099511628211ULL;
    }
    return h;
}

struct workload_result_t
{
    int      passes_seen                   = 0;
    uint64_t pass_hashes[kRcclMaxPasses]   = {};
    int32_t  pass_host_acc[kRcclMaxPasses] = {};
    uint64_t final_hash                    = 0;
    int32_t  final_host_acc                = 0;
};

int
init_device_buffers(int                       n_devs,
                    std::vector<int32_t*>&    send_bufs,
                    std::vector<int32_t*>&    recv_bufs,
                    std::vector<hipStream_t>& streams,
                    int32_t&                  host_acc)
{
    std::vector<int32_t> h_init(kRcclElems, 0);
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        for(int i = 0; i < kRcclElems; ++i)
            h_init[i] = (d + 1) * 10 + (i % 13);
        HIP_CHECK(hipMemcpyAsync(send_bufs[d],
                                 h_init.data(),
                                 sizeof(int32_t) * kRcclElems,
                                 hipMemcpyHostToDevice,
                                 streams[d]));
        HIP_CHECK(hipMemsetAsync(recv_bufs[d], 0, sizeof(int32_t) * kRcclElems, streams[d]));
    }
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(streams[d]));
    }
    host_acc = 5;
    return EXIT_SUCCESS;
}

int
run_rccl_range_body(int                       n_devs,
                    std::vector<ncclComm_t>&  comms,
                    std::vector<int32_t*>&    send_bufs,
                    std::vector<int32_t*>&    recv_bufs,
                    std::vector<hipStream_t>& streams,
                    int32_t&                  host_acc,
                    workload_result_t&        res)
{
    // Mutate tracked host state before dispatching so rewind of host memory is required for
    // bit-exact repeatability across passes.
    host_acc = host_acc * 3 + 7;

    constexpr int block = 256;
    constexpr int grid  = (kRcclElems + block - 1) / block;

    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        pre_collective_scale<<<grid, block, 0, streams[d]>>>(
            send_bufs[d], kRcclElems, host_acc + d);
        HIP_CHECK(hipGetLastError());
    }

    // Grouped multi-GPU collective across all participating GPUs.
    NCCL_CHECK(ncclGroupStart());
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        NCCL_CHECK(ncclAllReduce(
            send_bufs[d], recv_bufs[d], kRcclElems, ncclInt32, ncclSum, comms[d], streams[d]));
    }
    NCCL_CHECK(ncclGroupEnd());

    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        post_collective_mix<<<grid, block, 0, streams[d]>>>(
            send_bufs[d], recv_bufs[d], kRcclElems, d);
        HIP_CHECK(hipGetLastError());
    }

    std::vector<int32_t> h_out(kRcclElems, 0);
    uint64_t             combined_hash = 14695981039346656037ULL;
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(streams[d]));
        HIP_CHECK(hipMemcpy(
            h_out.data(), send_bufs[d], sizeof(int32_t) * kRcclElems, hipMemcpyDeviceToHost));
        combined_hash ^= checksum_i32(h_out);
        combined_hash *= 1099511628211ULL;
    }

    host_acc ^= (h_out[0] & 0xFF);

    const int p = res.passes_seen;
    if(p < kRcclMaxPasses)
    {
        res.pass_hashes[p]   = combined_hash;
        res.pass_host_acc[p] = host_acc;
    }
    ++res.passes_seen;
    return EXIT_SUCCESS;
}
}  // namespace

int
main()
{
    int expected_passes = 4;
    if(const char* v = std::getenv("RR_RCCL_PASSES"); v != nullptr && *v != '\0')
    {
        const auto parsed = static_cast<int>(std::strtol(v, nullptr, 10));
        if(parsed >= 2 && parsed <= kRcclMaxPasses) expected_passes = parsed;
    }

    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if(dev_count < 1)
    {
        fprintf(stderr, "[app] FAIL: no HIP devices found\n");
        return EXIT_FAILURE;
    }
    const int n_devs = std::min(dev_count, kRcclMaxDevs);

    std::vector<int>         devs(n_devs);
    std::vector<ncclComm_t>  comms(n_devs);
    std::vector<hipStream_t> streams(n_devs);
    std::vector<int32_t*>    send_bufs(n_devs, nullptr);
    std::vector<int32_t*>    recv_bufs(n_devs, nullptr);

    for(int d = 0; d < n_devs; ++d)
    {
        devs[d] = d;
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamCreate(&streams[d]));
        HIP_CHECK(hipMalloc(&send_bufs[d], sizeof(int32_t) * kRcclElems));
        HIP_CHECK(hipMalloc(&recv_bufs[d], sizeof(int32_t) * kRcclElems));
    }

    NCCL_CHECK(ncclCommInitAll(comms.data(), n_devs, devs.data()));

    // Warm up RCCL and HIP kernels once before the range so code objects are loaded before range
    // entry.
    int32_t           warmup_acc = 0;
    workload_result_t warmup_res{};
    if(init_device_buffers(n_devs, send_bufs, recv_bufs, streams, warmup_acc) != EXIT_SUCCESS)
        return EXIT_FAILURE;
    if(run_rccl_range_body(n_devs, comms, send_bufs, recv_bufs, streams, warmup_acc, warmup_res) !=
       EXIT_SUCCESS)
        return EXIT_FAILURE;

    // -------------------------------------------------------------------------
    // Primary path: function-based roctxRangePushA / roctxRangePop / roctxTrackHostMemory
    // -------------------------------------------------------------------------
    int32_t           roctx_host_acc = 0;
    workload_result_t roctx_res{};
    if(init_device_buffers(n_devs, send_bufs, recv_bufs, streams, roctx_host_acc) != EXIT_SUCCESS)
        return EXIT_FAILURE;

    roctxTrackHostMemory(&roctx_host_acc, sizeof(roctx_host_acc));
    roctxRangePushA(kRcclRoctxRangeName);
    {
        if(run_rccl_range_body(
               n_devs, comms, send_bufs, recv_bufs, streams, roctx_host_acc, roctx_res) !=
           EXIT_SUCCESS)
            return EXIT_FAILURE;
    }
    roctxRangePop();
    roctx_res.final_hash     = roctx_res.pass_hashes[roctx_res.passes_seen - 1];
    roctx_res.final_host_acc = roctx_host_acc;

    // -------------------------------------------------------------------------
    // Side option: macro/sigsetjmp equivalence on the exact same RCCL workload
    // -------------------------------------------------------------------------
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
        fprintf(stderr, "[app] FAIL: range replay symbols not found in process\n");
        return EXIT_FAILURE;
    }

    int32_t           macro_host_acc = 0;
    workload_result_t macro_res{};
    if(init_device_buffers(n_devs, send_bufs, recv_bufs, streams, macro_host_acc) != EXIT_SUCCESS)
        return EXIT_FAILURE;

    if(track_fn(&macro_host_acc, sizeof(macro_host_acc)) != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr, "[app] FAIL: host_track_memory failed\n");
        return EXIT_FAILURE;
    }

    volatile auto begin_status = ROCPROFILER_STATUS_SUCCESS;
    if(sigsetjmp(*static_cast<sigjmp_buf*>(jmp_fn()), 1) == 0)
        begin_status = begin_fn(kRcclMacroRangeId);

    if(begin_status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr, "[app] FAIL: macro begin returned %d\n", static_cast<int>(begin_status));
        return EXIT_FAILURE;
    }

    if(run_rccl_range_body(
           n_devs, comms, send_bufs, recv_bufs, streams, macro_host_acc, macro_res) != EXIT_SUCCESS)
        return EXIT_FAILURE;

    if(const auto end_status = end_fn(); end_status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr, "[app] FAIL: macro end returned %d\n", static_cast<int>(end_status));
        return EXIT_FAILURE;
    }
    macro_res.final_hash     = macro_res.pass_hashes[macro_res.passes_seen - 1];
    macro_res.final_host_acc = macro_host_acc;

    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        NCCL_CHECK(ncclCommDestroy(comms[d]));
        HIP_CHECK(hipFree(send_bufs[d]));
        HIP_CHECK(hipFree(recv_bufs[d]));
        HIP_CHECK(hipStreamDestroy(streams[d]));
    }

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    const int expected_roctx_passes = expected_passes;
#else
    const int expected_roctx_passes = 1;
#endif

    bool ok = true;
    if(roctx_res.passes_seen != expected_roctx_passes)
    {
        fprintf(stderr,
                "[app] FAIL: roctx passes_seen=%d (expected %d)\n",
                roctx_res.passes_seen,
                expected_roctx_passes);
        ok = false;
    }
    if(macro_res.passes_seen != expected_passes)
    {
        fprintf(stderr,
                "[app] FAIL: macro passes_seen=%d (expected %d)\n",
                macro_res.passes_seen,
                expected_passes);
        ok = false;
    }

    for(int p = 1; p < roctx_res.passes_seen && p < kRcclMaxPasses; ++p)
    {
        if(roctx_res.pass_hashes[p] != roctx_res.pass_hashes[0] ||
           roctx_res.pass_host_acc[p] != roctx_res.pass_host_acc[0])
        {
            fprintf(stderr,
                    "[app] FAIL: roctx pass %d diverged from pass 0 (%016llx vs %016llx, host %d "
                    "vs %d)\n",
                    p,
                    static_cast<unsigned long long>(roctx_res.pass_hashes[p]),
                    static_cast<unsigned long long>(roctx_res.pass_hashes[0]),
                    roctx_res.pass_host_acc[p],
                    roctx_res.pass_host_acc[0]);
            ok = false;
        }
    }

    for(int p = 1; p < macro_res.passes_seen && p < kRcclMaxPasses; ++p)
    {
        if(macro_res.pass_hashes[p] != macro_res.pass_hashes[0] ||
           macro_res.pass_host_acc[p] != macro_res.pass_host_acc[0])
        {
            fprintf(stderr,
                    "[app] FAIL: macro pass %d diverged from pass 0 (%016llx vs %016llx, host %d "
                    "vs %d)\n",
                    p,
                    static_cast<unsigned long long>(macro_res.pass_hashes[p]),
                    static_cast<unsigned long long>(macro_res.pass_hashes[0]),
                    macro_res.pass_host_acc[p],
                    macro_res.pass_host_acc[0]);
            ok = false;
        }
    }

    if(roctx_res.final_hash != macro_res.final_hash ||
       roctx_res.final_host_acc != macro_res.final_host_acc)
    {
        fprintf(stderr,
                "[app] FAIL: roctx vs macro mismatch (%016llx vs %016llx, host %d vs %d)\n",
                static_cast<unsigned long long>(roctx_res.final_hash),
                static_cast<unsigned long long>(macro_res.final_hash),
                roctx_res.final_host_acc,
                macro_res.final_host_acc);
        ok = false;
    }

    printf("[app] n_devs=%d roctx_passes=%d macro_passes=%d hash=%016llx host_acc=%d\n",
           n_devs,
           roctx_res.passes_seen,
           macro_res.passes_seen,
           static_cast<unsigned long long>(roctx_res.final_hash),
           roctx_res.final_host_acc);

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
