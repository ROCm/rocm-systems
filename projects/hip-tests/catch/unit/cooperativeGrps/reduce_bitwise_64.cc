/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Keep this test separate from warp_common.hh, which enables extra warp sync overloads.
#include <hip_test_common.hh>
#include <limits>
#include <hip/hip_cooperative_groups.h>
#include <hip/cooperative_groups/hip_reduce.h>

namespace {
namespace cg = cooperative_groups;
template <typename T> __global__ void reduceBitwise(T* out, const T* input) {
  auto tile = cg::tiled_partition<32>(cg::this_thread_block());
  const auto lane = tile.thread_rank();
  const T value = input[lane];
  const T odd = lane == 29 ? T{0} : value;
  out[lane] = cg::reduce(tile, value, cg::bit_and<T>{});
  out[32 + lane] = cg::reduce(tile, value, cg::bit_or<T>{});
  out[64 + lane] = cg::reduce(tile, odd, cg::bit_xor<T>{});
}

template <typename T> void checkBitwise() {
  // Keep the sign bit set and vary the low bits. Use an odd number of nonzero
  // inputs for XOR so that all three operations must retain the high word.
  const T top = std::numeric_limits<T>::is_signed ? std::numeric_limits<T>::lowest()
                                                 : static_cast<T>(1ull << (8 * sizeof(T) - 1));
  const T common = top | static_cast<T>(sizeof(T) == 8 ? (1ull << 48) : (1ull << 16));
  T input[32];
  T expectedAnd = common | 31;
  T expectedOr = 0, expectedXor = 0;
  for (int lane = 0; lane < 32; ++lane) {
    input[lane] = common | lane;
    expectedAnd &= input[lane];
    expectedOr |= input[lane];
    if (lane != 29) expectedXor ^= input[lane];
  }

  T result[3 * 32];
  T *deviceInput, *deviceResult;
  HIP_CHECK(hipMalloc(&deviceInput, sizeof(input)));
  HIP_CHECK(hipMalloc(&deviceResult, sizeof(result)));
  HIP_CHECK(hipMemcpy(deviceInput, input, sizeof(input), hipMemcpyHostToDevice));
  hipLaunchKernelGGL(reduceBitwise<T>, 1, 32, 0, 0, deviceResult, deviceInput);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpy(result, deviceResult, sizeof(result), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(deviceResult));
  HIP_CHECK(hipFree(deviceInput));

  for (int lane = 0; lane < 32; ++lane) {
    CAPTURE(lane);
    CHECK(result[lane] == expectedAnd);
    CHECK(result[32 + lane] == expectedOr);
    CHECK(result[64 + lane] == expectedXor);
  }
}
}  // namespace

HIP_TEST_CASE(Unit_Thread_Block_Tile_Bitwise_Reduce_Widths) {
  SECTION("int") { checkBitwise<int>(); }
  SECTION("unsigned int") { checkBitwise<unsigned int>(); }
  SECTION("long long") { checkBitwise<long long>(); }
  SECTION("unsigned long long") { checkBitwise<unsigned long long>(); }
}
