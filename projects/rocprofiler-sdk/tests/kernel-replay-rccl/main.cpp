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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Single-process RCCL collective workload for kernel replay verification.
//
// Uses up to 2 GPUs (falls back to 1 GPU on single-GPU runners). Launches grouped ncclAllReduce
// collectives (both out-of-place and in-place) and verifies exact numerical results after every
// collective so any pass desynchronization, stale P2P ring counter, or double-accumulation fails.

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t _err = (call);                                                                  \
        if(_err != hipSuccess)                                                                     \
        {                                                                                          \
            std::fprintf(stderr,                                                                   \
                         "[kr-rccl-app] FAIL: HIP error '%s' at %s:%d\n",                          \
                         hipGetErrorString(_err),                                                  \
                         __FILE__,                                                                 \
                         __LINE__);                                                                \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

#define RCCL_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        ncclResult_t _res = (call);                                                                \
        if(_res != ncclSuccess)                                                                    \
        {                                                                                          \
            std::fprintf(stderr,                                                                   \
                         "[kr-rccl-app] FAIL: RCCL error '%s' at %s:%d\n",                         \
                         ncclGetErrorString(_res),                                                 \
                         __FILE__,                                                                 \
                         __LINE__);                                                                \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

int
main(int argc, char** argv)
{
    const int launches = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 3;

    int device_count = 0;
    if(hipGetDeviceCount(&device_count) != hipSuccess || device_count <= 0)
    {
        std::fprintf(stderr, "[kr-rccl-app] SKIP: no HIP GPUs available\n");
        return EXIT_SUCCESS;
    }

    const int    ndev  = std::min(device_count, 2);
    const size_t count = 16384;
    const size_t bytes = count * sizeof(float);

    std::vector<int>         devs(static_cast<size_t>(ndev));
    std::vector<ncclComm_t>  comms(static_cast<size_t>(ndev), nullptr);
    std::vector<hipStream_t> streams(static_cast<size_t>(ndev), nullptr);
    std::vector<float*>      sendbuf(static_cast<size_t>(ndev), nullptr);
    std::vector<float*>      recvbuf(static_cast<size_t>(ndev), nullptr);

    for(int i = 0; i < ndev; ++i)
    {
        devs[static_cast<size_t>(i)] = i;
        HIP_CHECK(hipSetDevice(i));
        HIP_CHECK(hipStreamCreate(&streams[static_cast<size_t>(i)]));
        HIP_CHECK(hipMalloc(&sendbuf[static_cast<size_t>(i)], bytes));
        HIP_CHECK(hipMalloc(&recvbuf[static_cast<size_t>(i)], bytes));
    }

    RCCL_CHECK(ncclCommInitAll(comms.data(), ndev, devs.data()));

    std::vector<float> h_buf(count, 0.0f);

    for(int iter = 0; iter < launches; ++iter)
    {
        const float base         = static_cast<float>(iter + 1);
        float       expected_sum = 0.0f;
        for(int i = 0; i < ndev; ++i)
        {
            const float val = base + static_cast<float>(i + 1);
            expected_sum += val;
            std::fill(h_buf.begin(), h_buf.end(), val);
            HIP_CHECK(hipSetDevice(i));
            HIP_CHECK(hipMemcpy(
                sendbuf[static_cast<size_t>(i)], h_buf.data(), bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(recvbuf[static_cast<size_t>(i)], 0, bytes));
        }

        // Alternate out-of-place and in-place collectives to verify that snapshot/restore rewinds
        // both user buffers and RCCL internal P2P channel state across passes.
        const bool in_place = (iter % 2 == 1);
        RCCL_CHECK(ncclGroupStart());
        for(int i = 0; i < ndev; ++i)
        {
            float* src = sendbuf[static_cast<size_t>(i)];
            float* dst = in_place ? src : recvbuf[static_cast<size_t>(i)];
            RCCL_CHECK(ncclAllReduce(src,
                                     dst,
                                     count,
                                     ncclFloat,
                                     ncclSum,
                                     comms[static_cast<size_t>(i)],
                                     streams[static_cast<size_t>(i)]));
        }
        RCCL_CHECK(ncclGroupEnd());

        for(int i = 0; i < ndev; ++i)
        {
            HIP_CHECK(hipSetDevice(i));
            HIP_CHECK(hipStreamSynchronize(streams[static_cast<size_t>(i)]));
            const float* out =
                in_place ? sendbuf[static_cast<size_t>(i)] : recvbuf[static_cast<size_t>(i)];
            HIP_CHECK(hipMemcpy(h_buf.data(), out, bytes, hipMemcpyDeviceToHost));
            for(size_t k = 0; k < count; ++k)
            {
                if(std::fabs(h_buf[k] - expected_sum) > 1e-4f)
                {
                    std::fprintf(stderr,
                                 "[kr-rccl-app] FAIL: iter=%d rank=%d idx=%zu got=%f expected=%f\n",
                                 iter,
                                 i,
                                 k,
                                 h_buf[k],
                                 expected_sum);
                    return EXIT_FAILURE;
                }
            }
        }
    }

    for(int i = 0; i < ndev; ++i)
    {
        RCCL_CHECK(ncclCommDestroy(comms[static_cast<size_t>(i)]));
        HIP_CHECK(hipSetDevice(i));
        HIP_CHECK(hipFree(sendbuf[static_cast<size_t>(i)]));
        HIP_CHECK(hipFree(recvbuf[static_cast<size_t>(i)]));
        HIP_CHECK(hipStreamDestroy(streams[static_cast<size_t>(i)]));
    }

    std::fprintf(stderr, "[kr-rccl-app] PASS: %d launches across %d GPU(s)\n", launches, ndev);
    return EXIT_SUCCESS;
}
