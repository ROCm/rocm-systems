// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 packed FP16 FMA/FMAC with independent low/high operand selectors.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/packed_alu.h"
#include "common/sdwa_output.h"
#include "common/x86_64/half_x86_64_v3.h"
#include "conversion/x86_64/lanes.h"
#include "fp/packed_fma.h"
#include "fp/x86_64/half_fma_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

namespace {

// Evaluate one packed FP16 FMA result half under the supplied per-half selectors and guest
// controls.
__m256i compute_half(__m256i a, __m256i b, __m256i c, uint64_t flags, uint32_t mode) {
  auto x = half_input(a, mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0, mode);
  auto y = half_input(b, mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0, mode >> 1);
  auto z = half_input(c, mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0, mode >> 2);
  if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
    x = flush_denorm_f16(x);
    y = flush_denorm_f16(y);
    z = flush_denorm_f16(z);
  }
  return half_fma_value(x, y, z, flags & RJ_INTERNAL_ARITH_FP16_OVFL, mode,
                        flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                        flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
}

} // namespace

// Evaluate paired FP16 fused multiply-adds. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <bool Accumulate>
void packed_fma_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                          const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  const auto output = sdwa_output_policy(flags, mode);
  uint32_t low_mode, high_mode;
  if constexpr (Accumulate) {
    low_mode = mode & ~RJ_INTERNAL_ARITH_ALU_SDWA;
    high_mode = low_mode | RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
                RJ_INTERNAL_ARITH_ALU_HIGH_C;
  } else {
    low_mode = packed_half_instruction_flags(mode, false);
    high_mode = packed_half_instruction_flags(mode, true);
  }
  for (int lane = 0; lane < 32; lane += 8) {
    auto va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    auto vb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    auto vc = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + lane));
    auto low = compute_half(va, vb, vc, flags, low_mode);
    auto high = compute_half(va, vb, vc, flags, high_mode);
    auto result = _mm256_or_si256(low, _mm256_slli_epi32(high, 16));
    if constexpr (Accumulate) {
      if (mode & RJ_INTERNAL_ARITH_ALU_SDWA) {
        result = sdwa_finalize_packed_f16(conversion_simd::Lanes<32>(result), output).bits;
      }
    }
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask, result);
  }
}

template void packed_fma_x86_64_v3<false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                          const uint32_t *, const uint32_t *, const uint32_t *);
template void packed_fma_x86_64_v3<true>(uint64_t, uint32_t, uint32_t, uint32_t *, const uint32_t *,
                                         const uint32_t *, const uint32_t *);

} // namespace rocjitsu::arith
