/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <hip/hip_fp8.h>
#include <resource_guards.hh>
#include <type_traits>

namespace {
struct PairOrderResult {
  unsigned int bits;
  float4 lanes;
};

template <typename Quad>
__global__ void packFp8Pairs(float2 low, float2 high, PairOrderResult* out) {
  constexpr bool fnuz =
      std::is_same_v<Quad, __hip_fp8x4_e4m3_fnuz> || std::is_same_v<Quad, __hip_fp8x4_e5m2_fnuz>;
  if constexpr (fnuz ? HIP_FP8_TYPE_FNUZ : HIP_FP8_TYPE_OCP) {
    const Quad half_pair(__float22half2_rn(low), __float22half2_rn(high));
    const Quad bfloat_pair(__float22bfloat162_rn(low), __float22bfloat162_rn(high));
    out[0] = {half_pair.__x, static_cast<float4>(half_pair)};
    out[1] = {bfloat_pair.__x, static_cast<float4>(bfloat_pair)};
  }
}

template <typename Quad, typename Pair> void checkDevicePairOrder() {
  const float2 low{1.0f, -2.0f};
  const float2 high{3.0f, -4.0f};
  const unsigned int expected = Pair(low).__x | (static_cast<unsigned int>(Pair(high).__x) << 16);
  PairOrderResult results[2];
  LinearAllocGuard<PairOrderResult> device(LinearAllocs::hipMalloc, sizeof(results));
  packFp8Pairs<Quad><<<1, 1>>>(low, high, device.ptr());
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpy(results, device.ptr(), sizeof(results), hipMemcpyDeviceToHost));
  for (int i = 0; i < 2; ++i) {
    INFO("Input type " << (i == 0 ? "__half2" : "__hip_bfloat162"));
    CHECK(results[i].bits == expected);
    CHECK(results[i].lanes == float4{low.x, low.y, high.x, high.y});
  }
}
}  // namespace
