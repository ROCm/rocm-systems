// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// SIMD conversion with guest rounding and denormal policies shared with scalar execution.
#include "conversion/float_conversion.h"
#include "conversion/x86_64/lanes.h"
#include "conversion/x86_64/native.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

template <Conversion32 Op, bool ReportStatus>
void conversion32_impl(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                       const uint32_t *a, uint32_t *fp_status) {
  using V = conversion_simd::Lanes<32>;
  struct StatusAcc {
    uint32_t inv = 0;
    uint32_t den = 0;
    uint32_t inx = 0;
  };
  [[maybe_unused]] StatusAcc acc;
  for (int lane = 0; lane < 32; lane += V::size()) {
    V raw(a + lane);
    V result;
    if constexpr (Op == Conversion32::FloatToSigned || Op == Conversion32::FloatToUnsigned) {
      // Truncation maps subnormals to zero regardless of the guest flushing policy.
      // Apply source modifiers before selecting saturation and NaN results.
      raw = (raw & V(mode & RJ_ARITH_ALU_ABS_A ? 0x7fffffffU : 0xffffffffU)) ^
            V(mode & RJ_ARITH_ALU_NEG_A ? 0x80000000U : 0U);
      if constexpr (ReportStatus) {
        const uint32_t active = (exec_mask >> lane) & 0xffU;
        const auto mag = _mm256_and_si256(raw.bits, _mm256_set1_epi32(0x7fffffff));
        const auto zero = _mm256_setzero_si256();
        if constexpr (Op == Conversion32::FloatToSigned) {
          const auto inv =
              _mm256_or_si256(_mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x4f000000)),
                              _mm256_cmpeq_epi32(raw.bits, _mm256_set1_epi32(0x4f000000)));
          acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
          if (!(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
            const auto den =
                _mm256_and_si256(_mm256_cmpgt_epi32(mag, zero),
                                 _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), mag));
            acc.den |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(den))) & active;
          }
        } else {
          const auto neg = _mm256_srai_epi32(raw.bits, 31);
          const auto high = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x4f7fffff));
          if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
            const auto inv = _mm256_or_si256(
                high,
                _mm256_and_si256(neg, _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x007fffff))));
            acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
          } else {
            const auto nonzero = _mm256_cmpgt_epi32(mag, zero);
            const auto inv = _mm256_or_si256(high, _mm256_and_si256(neg, nonzero));
            acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
            const auto den = _mm256_andnot_si256(
                neg,
                _mm256_and_si256(nonzero, _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), mag)));
            acc.den |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(den))) & active;
          }
        }
      }
      auto value = _mm256_castsi256_ps(raw.bits);
      if constexpr (Op == Conversion32::FloatToSigned) {
        auto bits = _mm256_cvttps_epi32(value);
        bits = _mm256_blendv_epi8(
            bits, _mm256_set1_epi32(INT32_MAX),
            _mm256_castps_si256(_mm256_cmp_ps(value, _mm256_set1_ps(0x1p31f), _CMP_GE_OQ)));
        result =
            V(_mm256_and_si256(bits, _mm256_castps_si256(_mm256_cmp_ps(value, value, _CMP_ORD_Q))));
      } else {
        value = _mm256_max_ps(value, _mm256_setzero_ps()); // Negative values and NaNs become zero.
        // Values in the upper half of uint32_t become signed-convertible after an exact
        // subtraction.
        auto high = _mm256_cmp_ps(value, _mm256_set1_ps(0x1p31f), _CMP_GE_OQ);
        auto adjusted = _mm256_sub_ps(value, _mm256_and_ps(high, _mm256_set1_ps(0x1p31f)));
        auto bits = _mm256_xor_si256(
            _mm256_cvttps_epi32(adjusted),
            _mm256_and_si256(_mm256_castps_si256(high), _mm256_set1_epi32(INT32_MIN)));
        result = V(_mm256_or_si256(
            bits, _mm256_castps_si256(_mm256_cmp_ps(value, _mm256_set1_ps(0x1p32f), _CMP_GE_OQ))));
      }
    } else if constexpr (Op == Conversion32::SignedToFloat || Op == Conversion32::UnsignedToFloat) {
      if constexpr (ReportStatus) {
        // Smear bits above the 24-bit FP32 significand into a mask of discarded low bits.
        const uint32_t active = (exec_mask >> lane) & 0xffU;
        const auto u = Op == Conversion32::UnsignedToFloat ? raw.bits : _mm256_abs_epi32(raw.bits);
        auto t = _mm256_srli_epi32(u, 24);
        t = _mm256_or_si256(t, _mm256_srli_epi32(t, 1));
        t = _mm256_or_si256(t, _mm256_srli_epi32(t, 2));
        t = _mm256_or_si256(t, _mm256_srli_epi32(t, 4));
        const auto exact = _mm256_cmpeq_epi32(_mm256_and_si256(u, t), _mm256_setzero_si256());
        acc.inx |= (~uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(exact)))) & active;
      }
      result =
          conversion_simd::integer_to_float<Op == Conversion32::UnsignedToFloat>(raw, flags, mode);
    } else {
      result = conversion_detail::convert32<Op>(raw, flags, mode);
    }
    result.store(d + lane, exec_mask >> lane);
  }
  if constexpr (ReportStatus) {
    const uint32_t causes = (acc.inv ? RJ_ARITH_EXCEPTION_INVALID : 0U) |
                            (acc.den ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0U) |
                            (acc.inx ? RJ_ARITH_EXCEPTION_INEXACT : 0U);
    if (causes) {
      *fp_status |= causes;
    }
  }
}

} // namespace

// Convert a wave and write full 32-bit results, preserving inactive lanes.
template <Conversion32 Op>
void conversion32_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, uint32_t *fp_status) {
  if constexpr (Op != Conversion32::Nearest && Op != Conversion32::Floor) {
    if (fp_status) {
      conversion32_impl<Op, true>(flags, exec_mask, mode, d, a, fp_status);
      return;
    }
  }
  conversion32_impl<Op, false>(flags, exec_mask, mode, d, a, nullptr);
}

template void conversion32_x86_64_v3<Conversion32::SignedToFloat>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  uint32_t *);
template void conversion32_x86_64_v3<Conversion32::UnsignedToFloat>(uint64_t, uint32_t, uint32_t,
                                                                    uint32_t *, const uint32_t *,
                                                                    uint32_t *);
template void conversion32_x86_64_v3<Conversion32::Nearest>(uint64_t, uint32_t, uint32_t,
                                                            uint32_t *, const uint32_t *,
                                                            uint32_t *);
template void conversion32_x86_64_v3<Conversion32::Floor>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, uint32_t *);

template void conversion32_x86_64_v3<Conversion32::FloatToSigned>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  uint32_t *);
template void conversion32_x86_64_v3<Conversion32::FloatToUnsigned>(uint64_t, uint32_t, uint32_t,
                                                                    uint32_t *, const uint32_t *,
                                                                    uint32_t *);

} // namespace rocjitsu::arith
