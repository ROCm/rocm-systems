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


// Exercise the default overload set without HIP_ENABLE_EXTRA_WARP_SYNC_TYPES.
#include <hip_test_common.hh>
#include <hip/hip_cooperative_groups.h>
#include <hip/cooperative_groups/hip_reduce.h>

namespace {
namespace cg = cooperative_groups;

struct FloatAdd {
  __device__ float operator()(float a, float b) const { return a + b; }
};

struct Results {
  float single, customSingle, sum, customSum, cancellation;
};

__global__ void reduceFloatBits(Results* out, float input) {
  auto block = cg::this_thread_block();
  auto single = cg::tiled_partition<1>(block);
  auto pair = cg::tiled_partition<2>(block);
  auto tile = cg::tiled_partition<16>(block);
  const float value = threadIdx.x < 16 ? input : -input;
  const float last = tile.thread_rank() == 15 ? value : 0.0f;
  out[threadIdx.x].single = cg::reduce(single, value, cg::plus<float>{});
  out[threadIdx.x].customSingle = cg::reduce(single, value, FloatAdd{});
  out[threadIdx.x].sum = cg::reduce(tile, last, cg::plus<float>{});
  out[threadIdx.x].customSum = cg::reduce(tile, last, FloatAdd{});
  const float term = pair.thread_rank() == 0 ? value : -value;
  out[threadIdx.x].cancellation = cg::reduce(pair, term, FloatAdd{});
}
}  // namespace

HIP_TEST_CASE(Unit_Thread_Block_Tile_Reduce_Float_Bits) {
  // Both a singleton and a sum with only one nonzero term must preserve every bit.
  const float input = 0x1.000002p0f;
  Results result[32];
  Results* device;
  HIP_CHECK(hipMalloc(&device, sizeof(result)));
  hipLaunchKernelGGL(reduceFloatBits, 1, 32, 0, 0, device, input);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpy(result, device, sizeof(result), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(device));

  for (int i = 0; i < 32; ++i) {
    CAPTURE(i);
    const float expected = i < 16 ? input : -input;
    CHECK(result[i].single == expected);
    CHECK(result[i].customSingle == expected);
    CHECK(result[i].sum == expected);
    CHECK(result[i].customSum == expected);
    CHECK(result[i].cancellation == 0.0f);
  }
}
