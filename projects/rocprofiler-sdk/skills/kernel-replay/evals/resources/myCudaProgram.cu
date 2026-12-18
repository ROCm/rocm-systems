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

// Eval fixture for the kernel-replay skill: the same program as myHipProgram.hip.cpp, written
// for CUDA. rocprofv3 cannot profile it.
//
// Build:
//   nvcc -O3 -g myCudaProgram.cu -o myCudaProgram
//
// Run:
//   ./myCudaProgram [steps]     # steps defaults to 4

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t err_ = (expr);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error '%s' at %s:%d: %s\n", #expr, __FILE__,  \
                   __LINE__, cudaGetErrorString(err_));                        \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

constexpr int kN = 1 << 24;
constexpr int kBlock = 256;

__global__ __launch_bounds__(kBlock) void relax_state(float* __restrict__ state,
                                                      const float* __restrict__ drive,
                                                      float decay, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) state[i] = state[i] * decay + drive[i];
}

int main(int argc, char** argv) {
  const int steps = argc > 1 ? std::atoi(argv[1]) : 4;
  const size_t bytes = static_cast<size_t>(kN) * sizeof(float);

  std::vector<float> host_state(kN, 1.0f);
  std::vector<float> host_drive(kN, 0.001f);

  float *state = nullptr, *drive = nullptr;
  CUDA_CHECK(cudaMalloc(&state, bytes));
  CUDA_CHECK(cudaMalloc(&drive, bytes));
  CUDA_CHECK(cudaMemcpy(state, host_state.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(drive, host_drive.data(), bytes, cudaMemcpyHostToDevice));

  const dim3 block(kBlock);
  const dim3 grid((kN + kBlock - 1) / kBlock);
  for (int step = 0; step < steps; ++step) {
    relax_state<<<grid, block>>>(state, drive, 0.999f, kN);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> result(kN);
  CUDA_CHECK(cudaMemcpy(result.data(), state, bytes, cudaMemcpyDeviceToHost));
  double checksum = 0.0;
  for (int i = 0; i < kN; ++i) checksum += result[i];
  std::printf("checksum %.6f\n", checksum);

  CUDA_CHECK(cudaFree(state));
  CUDA_CHECK(cudaFree(drive));
  return 0;
}
