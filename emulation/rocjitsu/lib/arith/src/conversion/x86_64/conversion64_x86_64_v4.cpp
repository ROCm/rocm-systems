// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 conversions between FP64 and FP32 or 32-bit integers in split VGPR layouts.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/x86_64/alu_x86_64_v3.h"
#include "common/x86_64/alu_x86_64_v4.h"
#include "conversion/conversion64.h"
#include "conversion/float_conversion.h"
#include "conversion/x86_64/lanes.h"
#include "conversion/x86_64/native.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

// Convert FP64, FP32, or 32-bit integers. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <Conversion64 Op>
void conversion64_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
                            const uint32_t *const *a, bool quiet_nan) {
  constexpr bool from_integer =
      Op == Conversion64::SignedToDouble || Op == Conversion64::UnsignedToDouble;
  constexpr bool to_double = from_integer || Op == Conversion64::FloatToDouble;
  if constexpr (to_double || Op == Conversion64::DoubleToFloat) {
    using V = conversion_simd::Lanes<64>;
    for (int lane = 0; lane < 32; lane += V::size()) {
      V raw = V::load_words(a[0] + lane);
      if constexpr (!to_double) {
        raw |= V::load_words(a[1] + lane) << 32;
      }
      V bits;
      if constexpr (to_double) {
        bits = conversion_simd::to_double<Op>(raw, flags, mode, quiet_nan);
      } else {
        bits = conversion_simd::double_to_float(raw, flags, mode);
      }
      // Consume both source words before either store. Whole-VGPR aliases
      // cannot affect another lane group, so a wave-sized snapshot is unnecessary.
      const auto lane_exec_mask = __mmask8(exec_mask >> lane);
      _mm256_mask_storeu_epi32(d[0] + lane, lane_exec_mask, bits.low_words());
      if constexpr (to_double) {
        _mm256_mask_storeu_epi32(d[1] + lane, lane_exec_mask, (bits >> 32).low_words());
      }
    }
  } else {
    const auto zero = _mm512_setzero_pd();
    uint32_t result[1][32];
    for (int lane = 0; lane < 32; lane += 8) {
      auto low = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[0] + lane));
      auto high = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[1] + lane));
      auto raw = _mm512_or_si512(_mm512_cvtepu32_epi64(low),
                                 _mm512_slli_epi64(_mm512_cvtepu32_epi64(high), 32));
      raw = _mm512_and_si512(
          raw, _mm512_set1_epi64(mode & RJ_INTERNAL_ARITH_ALU_ABS_A ? INT64_MAX : -1));
      raw = _mm512_xor_si512(raw,
                             _mm512_set1_epi64(mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? INT64_MIN : 0));
      auto value = _mm512_castsi512_pd(raw);
      __m256i output;
      if constexpr (Op == Conversion64::DoubleToUnsigned) {
        value = _mm512_min_pd(_mm512_max_pd(value, zero), _mm512_set1_pd(4294967295.0));
        output = _mm512_cvttpd_epu32(value);
      } else {
        auto nan = _mm512_cmp_pd_mask(value, value, _CMP_UNORD_Q);
        value = _mm512_min_pd(_mm512_max_pd(value, _mm512_set1_pd(-2147483648.0)),
                              _mm512_set1_pd(2147483647.0));
        output = _mm512_cvttpd_epi32(value);
        output = _mm256_mask_mov_epi32(output, nan, _mm256_setzero_si256());
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(result[0] + lane), output);
    }
    // Delay stores to allow the destination to alias either source word.
    for (int reg = 0; reg < 1; ++reg) {
      for (int lane = 0; lane < 32; lane += 16) {
        _mm512_mask_storeu_epi32(d[reg] + lane, __mmask16(exec_mask >> lane),
                                 _mm512_loadu_si512(result[reg] + lane));
      }
    }
  }
}

template void conversion64_x86_64_v4<Conversion64::SignedToDouble>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *const *,
                                                                   const uint32_t *const *, bool);
template void conversion64_x86_64_v4<Conversion64::UnsignedToDouble>(uint64_t, uint32_t, uint32_t,
                                                                     uint32_t *const *,
                                                                     const uint32_t *const *, bool);
template void conversion64_x86_64_v4<Conversion64::DoubleToSigned>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *const *,
                                                                   const uint32_t *const *, bool);
template void conversion64_x86_64_v4<Conversion64::DoubleToUnsigned>(uint64_t, uint32_t, uint32_t,
                                                                     uint32_t *const *,
                                                                     const uint32_t *const *, bool);
template void conversion64_x86_64_v4<Conversion64::FloatToDouble>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *const *,
                                                                  const uint32_t *const *, bool);
template void conversion64_x86_64_v4<Conversion64::DoubleToFloat>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *const *,
                                                                  const uint32_t *const *, bool);

} // namespace rocjitsu::arith
