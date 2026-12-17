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

// Eval fixture for the kernel-replay skill. Both kernels update device buffers in place
// (state = f(state)), so counters from separate application runs line up only if every run
// starts from the same data, and a kernel replay pass is only meaningful if the buffers are
// restored between passes. The program prints a checksum so a profiled run can be compared
// with an unprofiled one.
//
// Build:
//   hipcc -O3 -g myHipProgram.hip.cpp -o myHipProgram
//
// Run:
//   ./myHipProgram [steps]     # steps defaults to 4

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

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

constexpr int kN     = 1 << 24;
constexpr int kBlock = 256;

// state[i] = state[i] * decay + drive[i]: reads and writes the same buffer.
__global__
__launch_bounds__(kBlock) void relax_state(float* __restrict__ state,
                                           const float* __restrict__ drive,
                                           float decay,
                                           int   n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) state[i] = state[i] * decay + drive[i];
}

// Strided read of the state buffer: poor coalescing, memory bound.
__global__
__launch_bounds__(kBlock) void gather_strided(const float* __restrict__ state,
                                              float* __restrict__ out,
                                              int n,
                                              int stride)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) out[i] = state[(static_cast<long long>(i) * stride) % n];
}

int
main(int argc, char** argv)
{
    const int    steps = argc > 1 ? std::atoi(argv[1]) : 4;
    const size_t bytes = static_cast<size_t>(kN) * sizeof(float);

    // Start away from the update's fixed point (drive / (1 - decay) = 1) so that every extra,
    // unrestored execution of relax_state changes the checksum.
    std::vector<float> host_state(kN, 2.0f);
    std::vector<float> host_drive(kN, 0.001f);

    float *state = nullptr, *drive = nullptr, *out = nullptr;
    HIP_CHECK(hipMalloc(&state, bytes));
    HIP_CHECK(hipMalloc(&drive, bytes));
    HIP_CHECK(hipMalloc(&out, bytes));
    HIP_CHECK(hipMemcpy(state, host_state.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(drive, host_drive.data(), bytes, hipMemcpyHostToDevice));

    const dim3 block(kBlock);
    const dim3 grid((kN + kBlock - 1) / kBlock);
    for(int step = 0; step < steps; ++step)
    {
        relax_state<<<grid, block>>>(state, drive, 0.999f, kN);
        gather_strided<<<grid, block>>>(state, out, kN, 33);
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> result(kN);
    HIP_CHECK(hipMemcpy(result.data(), out, bytes, hipMemcpyDeviceToHost));
    double checksum = 0.0;
    for(int i = 0; i < kN; ++i)
        checksum += result[i];
    std::printf("checksum %.6f\n", checksum);

    HIP_CHECK(hipFree(state));
    HIP_CHECK(hipFree(drive));
    HIP_CHECK(hipFree(out));
    return 0;
}
