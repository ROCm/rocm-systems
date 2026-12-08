// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 mixed BF16 FMA: eight FP32 lanes or two groups of four FP64 sums.
#include "fp/x86_64/mixed_bf16_x86_64_v3.h"
#include "fp/mixed_bf16.h"
#include "rj_arith/detail/rj_arith_common.h"
#include <immintrin.h>
#include <stdint.h>

namespace {
// Preserve the exact FP32 product and residual while rounding four results to BF16.
} // namespace

// Execute validated mixed BF16 controls, retaining masked lanes and destination halves.
void rocjitsu::arith::mixed_bf16_x86_64_v3(MixedFma destination, uint64_t, uint32_t exec_mask,
                                           uint32_t mode, uint32_t *d, const uint32_t *a,
                                           const uint32_t *b, const uint32_t *c) {
  const bool clamp = mode & RJ_ARITH_ALU_CLAMP;

  for (int lane = 0; lane < 32; lane += 8) {
    const auto x = mixed_bf16_input8(a + lane, mode);
    const auto y = mixed_bf16_input8(b + lane, mode >> 1);
    const auto z = mixed_bf16_input8(c + lane, mode >> 2);
    __m256i result;
    auto value = _mm256_fmadd_ps(x, y, z);
    if (clamp) {
      value = _mm256_min_ps(_mm256_max_ps(value, _mm256_setzero_ps()), _mm256_set1_ps(1));
    }
    result = destination == MixedFma::Float ? _mm256_castps_si256(value)
                                            : mixed_bf16_loose_narrow8(value);

    result = mixed_bf16_merge8(destination, result, d + lane);
    const auto active = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                          _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), active, result);
  }
}
