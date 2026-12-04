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

// Create and destroy CU-masked streams in a loop, one kernel per stream.
//
// HIP gives every stream created by hipExtStreamCreateWithCUMask its own hardware queue and
// destroys that queue with hsa_queue_destroy when the stream is destroyed. The kernel driver
// limits a process to 127 queues per device (255 on some devices), so if destroyed queues are
// not released, stream creation fails with hipErrorOutOfMemory long before the last cycle.

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(CALL)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t error_ = (CALL);                                                                \
        if(error_ != hipSuccess)                                                                   \
        {                                                                                          \
            fprintf(stderr,                                                                        \
                    "cycle %d: %s failed: %s (%d)\n",                                              \
                    cycle,                                                                         \
                    #CALL,                                                                         \
                    hipGetErrorString(error_),                                                     \
                    static_cast<int>(error_));                                                     \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

__global__ void
cumask_kernel(int* data)
{
    data[threadIdx.x] += 1;
}

int
main(int argc, char** argv)
{
    const int      cycles  = (argc > 1) ? atoi(argv[1]) : 300;
    const uint32_t mask[2] = {0x0000ffffu, 0u};
    int            cycle   = -1;
    int*           data    = nullptr;

    HIP_CHECK(hipMalloc(&data, 64 * sizeof(int)));
    HIP_CHECK(hipMemset(data, 0, 64 * sizeof(int)));

    for(cycle = 0; cycle < cycles; ++cycle)
    {
        hipStream_t stream = nullptr;
        HIP_CHECK(hipExtStreamCreateWithCUMask(&stream, 2, mask));
        hipLaunchKernelGGL(cumask_kernel, dim3(1), dim3(64), 0, stream, data);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipStreamDestroy(stream));
    }

    int result = 0;
    HIP_CHECK(hipMemcpy(&result, data, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(data));
    if(result != cycles)
    {
        fprintf(stderr, "expected %d kernel runs, found %d\n", cycles, result);
        return EXIT_FAILURE;
    }
    printf("%d CU-masked streams created and destroyed\n", cycles);
    return EXIT_SUCCESS;
}
