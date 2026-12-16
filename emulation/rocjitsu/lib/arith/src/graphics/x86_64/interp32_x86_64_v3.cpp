// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP32 interpolation stages with source-lane selection.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/validation.h"
#include "graphics/interp.h"
#include "rj_arith/detail/rj_arith_graphics.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

// Evaluate an FP32 interpolation stage. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <bool P2>
uint32_t interp32_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  const bool exact = is_exact(flags);
  auto flip_a = _mm256_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? INT32_MIN : 0);
  auto flip_b = _mm256_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_NEG_B ? INT32_MIN : 0);
  auto flip_c = _mm256_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_NEG_C ? INT32_MIN : 0);
  for (int lane = 0; lane < 32; lane += 8) {
    auto x = _mm256_castsi256_ps(
        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane)), flip_a));
    auto y = _mm256_castsi256_ps(
        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane)), flip_b));
    auto z = _mm256_castsi256_ps(
        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + lane)), flip_c));

    // Each shuffle reads all four source lanes, regardless of EXEC.
    x = _mm256_permute_ps(x, P2 ? _MM_SHUFFLE(2, 2, 2, 2) : _MM_SHUFFLE(1, 1, 1, 1));
    if constexpr (!P2) {
      z = _mm256_permute_ps(z, _MM_SHUFFLE(0, 0, 0, 0));
    }
    auto value = _mm256_fmadd_ps(x, y, z);
    if (exact && ((exec_mask >> lane) &
                  uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(value, value, _CMP_UNORD_Q))))) {
      return exec_mask & (~uint32_t{0} << lane);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      auto original = value;
      value = _mm256_min_ps(_mm256_max_ps(value, _mm256_setzero_ps()), _mm256_set1_ps(1));
      if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
        value = _mm256_blendv_ps(value, original, _mm256_cmp_ps(original, original, _CMP_UNORD_Q));
      }
    }
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask,
                           _mm256_castps_si256(value));
  }
  return 0;
}

template uint32_t interp32_x86_64_v3<true>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                           const uint32_t *, const uint32_t *, const uint32_t *);
template uint32_t interp32_x86_64_v3<false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                            const uint32_t *, const uint32_t *, const uint32_t *);

} // namespace rocjitsu::arith
