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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Eval fixture for the kernel-replay skill: updates a hipMallocManaged buffer in place.
// Kernel replay snapshots only coarse-grained hipMalloc memory, so a dispatch that writes
// managed memory cannot be replayed safely and the skill must not trust its counters.
//
// Build:
//   hipcc -O3 -g myManagedProgram.hip.cpp -o myManagedProgram
//
// Run:
//   ./myManagedProgram [steps]     # steps defaults to 4

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(expr)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t err_ = (expr);                                                                  \
        if(err_ != hipSuccess)                                                                     \
        {                                                                                          \
            std::fprintf(stderr,                                                                   \
                         "HIP error '%s' at %s:%d: %s\n",                                          \
                         #expr,                                                                    \
                         __FILE__,                                                                 \
                         __LINE__,                                                                 \
                         hipGetErrorString(err_));                                                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while(0)

constexpr int kN     = 1 << 22;
constexpr int kBlock = 256;

__global__
__launch_bounds__(kBlock) void accumulate(float* __restrict__ total, float step, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) total[i] += step * static_cast<float>(i & 15);
}

int
main(int argc, char** argv)
{
    const int steps = argc > 1 ? std::atoi(argv[1]) : 4;
    float*    total = nullptr;
    HIP_CHECK(hipMallocManaged(&total, static_cast<size_t>(kN) * sizeof(float)));
    for(int i = 0; i < kN; ++i)
        total[i] = 0.0f;

    const dim3 block(kBlock);
    const dim3 grid((kN + kBlock - 1) / kBlock);
    for(int step = 0; step < steps; ++step)
        accumulate<<<grid, block>>>(total, 0.5f, kN);
    HIP_CHECK(hipDeviceSynchronize());

    double checksum = 0.0;
    for(int i = 0; i < kN; ++i)
        checksum += total[i];
    std::printf("checksum %.6f\n", checksum);
    HIP_CHECK(hipFree(total));
    return 0;
}
