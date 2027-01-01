// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Function-based ROCTx host range-replay sample containing a multi-GPU RCCL collective.
//
// Demonstrates profiling a host range that executes pre/post GPU kernels and a grouped
// ncclAllReduce across all available GPUs using only roctxTrackHostMemory / roctxRangePushA /
// roctxRangePop (no experimental/range_replay.h, dlsym, or sigsetjmp boilerplate required).

#include <rocprofiler-sdk-roctx/roctx.h>

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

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
            fprintf(                                                                               \
                stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_err), __FILE__, __LINE__); \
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
                    "NCCL error '%s' at %s:%d\n",                                                  \
                    ncclGetErrorString(_res),                                                      \
                    __FILE__,                                                                      \
                    __LINE__);                                                                     \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

namespace
{
constexpr const char* kRcclSampleRangeName = "rccl_allreduce_step";
constexpr int         kElems               = 2048;
constexpr int         kMaxDevs             = 4;

__global__ void
scale_input(float* buf, int n, float bias)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) buf[i] = buf[i] + bias;
}
}  // namespace

int
main()
{
    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if(dev_count < 1) return EXIT_FAILURE;
    const int n_devs = std::min(dev_count, kMaxDevs);

    std::vector<int>         devs(n_devs);
    std::vector<ncclComm_t>  comms(n_devs);
    std::vector<hipStream_t> streams(n_devs);
    std::vector<float*>      send_bufs(n_devs, nullptr);
    std::vector<float*>      recv_bufs(n_devs, nullptr);

    std::vector<float> h_init(kElems, 1.0f);
    for(int d = 0; d < n_devs; ++d)
    {
        devs[d] = d;
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamCreate(&streams[d]));
        HIP_CHECK(hipMalloc(&send_bufs[d], sizeof(float) * kElems));
        HIP_CHECK(hipMalloc(&recv_bufs[d], sizeof(float) * kElems));
        HIP_CHECK(
            hipMemcpy(send_bufs[d], h_init.data(), sizeof(float) * kElems, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(recv_bufs[d], 0, sizeof(float) * kElems));
    }

    NCCL_CHECK(ncclCommInitAll(comms.data(), n_devs, devs.data()));

    constexpr int block = 256;
    constexpr int grid  = (kElems + block - 1) / block;

    // Warm up once before the range so RCCL/HIP code objects are loaded ahead of entry snapshot.
    NCCL_CHECK(ncclGroupStart());
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        scale_input<<<grid, block, 0, streams[d]>>>(send_bufs[d], kElems, 0.0f);
        HIP_CHECK(hipGetLastError());
        NCCL_CHECK(ncclAllReduce(
            send_bufs[d], recv_bufs[d], kElems, ncclFloat, ncclSum, comms[d], streams[d]));
    }
    NCCL_CHECK(ncclGroupEnd());
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(streams[d]));
    }

    // Track host state mutated inside the range so every replayed pass starts identically.
    int step_index = 0;
    roctxTrackHostMemory(&step_index, sizeof(step_index));

    roctxRangePushA(kRcclSampleRangeName);
    {
        ++step_index;
        const float bias = static_cast<float>(step_index);

        for(int d = 0; d < n_devs; ++d)
        {
            HIP_CHECK(hipSetDevice(d));
            scale_input<<<grid, block, 0, streams[d]>>>(send_bufs[d], kElems, bias);
            HIP_CHECK(hipGetLastError());
        }

        NCCL_CHECK(ncclGroupStart());
        for(int d = 0; d < n_devs; ++d)
        {
            HIP_CHECK(hipSetDevice(d));
            NCCL_CHECK(ncclAllReduce(
                send_bufs[d], recv_bufs[d], kElems, ncclFloat, ncclSum, comms[d], streams[d]));
        }
        NCCL_CHECK(ncclGroupEnd());

        for(int d = 0; d < n_devs; ++d)
        {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(streams[d]));
        }
    }
    roctxRangePop();

    // Expected: send_buf started at 1.0f, +1.0f in range -> 2.0f per rank -> sum = 2.0f * n_devs.
    const float        expected = 2.0f * static_cast<float>(n_devs);
    std::vector<float> h_out(kElems, 0.0f);
    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(
            hipMemcpy(h_out.data(), recv_bufs[d], sizeof(float) * kElems, hipMemcpyDeviceToHost));
        if(h_out[0] != expected)
        {
            fprintf(stderr,
                    "[rccl-roctx-sample] FAIL: dev %d got %f (expected %f)\n",
                    d,
                    static_cast<double>(h_out[0]),
                    static_cast<double>(expected));
            return EXIT_FAILURE;
        }
    }

    for(int d = 0; d < n_devs; ++d)
    {
        HIP_CHECK(hipSetDevice(d));
        NCCL_CHECK(ncclCommDestroy(comms[d]));
        HIP_CHECK(hipFree(send_bufs[d]));
        HIP_CHECK(hipFree(recv_bufs[d]));
        HIP_CHECK(hipStreamDestroy(streams[d]));
    }

    printf("[rccl-roctx-sample] n_devs=%d step_index=%d out0=%f\n",
           n_devs,
           step_index,
           static_cast<double>(h_out[0]));
    return EXIT_SUCCESS;
}
