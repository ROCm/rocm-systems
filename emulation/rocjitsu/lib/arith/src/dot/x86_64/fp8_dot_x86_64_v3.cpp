// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 loose FP8/BF8 vector dot products with FP32 accumulation.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/compiler.h"
#include "common/simd.h"
#include "common/x86_64/fp8.h"
#include "rj_arith/detail/rj_arith_dot.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Accumulate loose FP8/BF8 dot products for the selected lanes. Requires validated controls;
// preserve inactive destination lanes.
template <bool Bf8A, bool Bf8B>
void dot(uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d, const uint32_t *a,
         const uint32_t *b, const uint32_t *c) {
  const auto keep =
      _mm256_set1_epi32(instruction_flags & RJ_INTERNAL_ARITH_DOT_ABS_C ? 0x7fffffff : -1);
  const auto flip =
      _mm256_set1_epi32(instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_C ? INT32_MIN : 0);
  for (int lane = 0; lane < 32; lane += 8) {
    auto va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    auto vb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    auto acc = _mm256_castsi256_ps(_mm256_xor_si256(
        _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + lane)), keep),
        flip));
    RJ_ARITH_UNROLL(4)
    for (int shift = 0; shift < 32; shift += 8) {
      acc = _mm256_fmadd_ps(widen_fp8<Bf8A>(_mm256_srl_epi32(va, _mm_cvtsi32_si128(shift))),
                            widen_fp8<Bf8B>(_mm256_srl_epi32(vb, _mm_cvtsi32_si128(shift))), acc);
    }
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask,
                           _mm256_castps_si256(acc));
  }
}

} // namespace

// Accumulate loose FP8/BF8 dot products. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void fp8_dot_x86_64_v3(bool bf8_a, bool bf8_b, uint32_t exec_mask, uint32_t instruction_flags,
                       uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  if (bf8_a) {
    if (bf8_b) {
      dot<true, true>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      dot<true, false>(exec_mask, instruction_flags, d, a, b, c);
    }
  } else {
    if (bf8_b) {
      dot<false, true>(exec_mask, instruction_flags, d, a, b, c);
    } else {
      dot<false, false>(exec_mask, instruction_flags, d, a, b, c);
    }
  }
}

} // namespace rocjitsu::arith
