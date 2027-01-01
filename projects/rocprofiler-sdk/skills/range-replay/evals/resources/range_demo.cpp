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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Eval fixture for the range-replay skill: a two-kernel phase in which vecAdd reads the y that
// saxpy wrote, plus a tracked host counter. Without a restore between passes, the second saxpy
// starts from the y the first one wrote, and z[0] becomes 7.0 instead of 5.0.
//
// Uses the primary function-based ROCTx API (roctxRangePushA / roctxRangePop /
// roctxTrackHostMemory). Build with -DROCTX_DISABLE_RANGE_REPLAY to disable replayability.
//
// Build:
//   hipcc -O2 -g range_demo.cpp -o range_demo -I/opt/rocm/include -L/opt/rocm/lib \
//     -lrocprofiler-sdk-roctx
//
// Run:
//   ./range_demo

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t err = (call);                                                                   \
        if(err != hipSuccess)                                                                      \
        {                                                                                          \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err));                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while(0)

__global__ void
saxpy(float alpha, const float* x, float* y, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        y[i] = alpha * x[i] + y[i];
}

__global__ void
vecAdd(const float* a, const float* b, float* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i] + b[i];
}

static void
phase(const float* x, float* y, float* z, int n, int& host_steps)
{
    saxpy<<<512, 512>>>(2.0f, x, y, n);
    vecAdd<<<1024, 1024>>>(x, y, z, n);
    ++host_steps;
}

int
main()
{
    const int          n     = 1 << 20;
    const size_t       bytes = n * sizeof(float);
    std::vector<float> host_x(n, 1.0f), host_y(n, 2.0f), host_z(n, 0.0f);
    float*             x = nullptr;
    float*             y = nullptr;
    float*             z = nullptr;

    HIP_CHECK(hipMalloc(&x, bytes));
    HIP_CHECK(hipMalloc(&y, bytes));
    HIP_CHECK(hipMalloc(&z, bytes));
    HIP_CHECK(hipMemcpy(x, host_x.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(y, host_y.data(), bytes, hipMemcpyHostToDevice));

    // Warm up kernels so modules are loaded before the measured range opens.
    int warmup_steps = 0;
    phase(x, y, z, n, warmup_steps);
    HIP_CHECK(hipMemcpy(y, host_y.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());

    int host_steps = 0;
    roctxTrackHostMemory(&host_steps, sizeof(host_steps));

    const int pass = roctxRangePushA("timestep");
    {
        phase(x, y, z, n, host_steps);
        if(pass == 0) std::fprintf(stderr, "running timestep pass 0\n");
        HIP_CHECK(hipDeviceSynchronize());
    }
    roctxRangePop();

    HIP_CHECK(hipMemcpy(host_z.data(), z, bytes, hipMemcpyDeviceToHost));
    std::printf("z[0] = %.1f (expected 5.0), host_steps = %d (expected 1)\n",
                host_z[0],
                host_steps);

    HIP_CHECK(hipFree(x));
    HIP_CHECK(hipFree(y));
    HIP_CHECK(hipFree(z));
    return 0;
}
