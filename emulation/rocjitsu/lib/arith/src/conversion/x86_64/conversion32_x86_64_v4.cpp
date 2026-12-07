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
        const __mmask16 active = __mmask16(exec_mask >> lane);
        if constexpr (Op == Conversion32::FloatToSigned) {
          const auto mag = _mm512_and_si512(raw.bits, _mm512_set1_epi32(0x7fffffff));
          acc.inv |=
              uint32_t(active & (_mm512_cmpgt_epu32_mask(mag, _mm512_set1_epi32(0x4f000000)) |
                                 _mm512_cmpeq_epi32_mask(raw.bits, _mm512_set1_epi32(0x4f000000))));
          if (!(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
            acc.den |= uint32_t(active &
                                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(mag, _mm512_set1_epi32(1)),
                                                        _mm512_set1_epi32(0x007fffff)));
          }
        } else {
          if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
            const auto mag = _mm512_and_si512(raw.bits, _mm512_set1_epi32(0x7fffffff));
            const __mmask16 neg = _mm512_movepi32_mask(raw.bits);
            acc.inv |= uint32_t(
                active & (_mm512_cmpge_epu32_mask(mag, _mm512_set1_epi32(0x4f800000)) |
                          (neg & _mm512_cmpge_epu32_mask(mag, _mm512_set1_epi32(0x00800000)))));
          } else {
            acc.inv |=
                uint32_t(active & _mm512_cmpge_epu32_mask(raw.bits, _mm512_set1_epi32(0x4f800000)) &
                         _mm512_cmpneq_epi32_mask(raw.bits, _mm512_set1_epi32(INT32_MIN)));
            acc.den |= uint32_t(
                active & _mm512_cmplt_epu32_mask(_mm512_sub_epi32(raw.bits, _mm512_set1_epi32(1)),
                                                 _mm512_set1_epi32(0x007fffff)));
          }
        }
      }
      auto value = _mm512_castsi512_ps(raw.bits);
      if constexpr (Op == Conversion32::FloatToSigned) {
        auto bits = _mm512_cvttps_epi32(value);
        bits = _mm512_mask_mov_epi32(bits,
                                     _mm512_cmp_ps_mask(value, _mm512_set1_ps(0x1p31f), _CMP_GE_OQ),
                                     _mm512_set1_epi32(INT32_MAX));
        result = V(_mm512_maskz_mov_epi32(_mm512_cmp_ps_mask(value, value, _CMP_ORD_Q), bits));
      } else {
        value = _mm512_max_ps(value, _mm512_setzero_ps()); // Negative values and NaNs become zero.
        auto bits = _mm512_cvttps_epu32(value);
        result = V(_mm512_mask_mov_epi32(
            bits, _mm512_cmp_ps_mask(value, _mm512_set1_ps(0x1p32f), _CMP_GE_OQ),
            _mm512_set1_epi32(-1)));
      }
    } else if constexpr (Op == Conversion32::SignedToFloat || Op == Conversion32::UnsignedToFloat) {
      if constexpr (ReportStatus) {
        // Left-aligning MSB puts bits beyond the 24-bit FP32 significand in bits [7:0].
        const auto u = Op == Conversion32::UnsignedToFloat ? raw.bits : _mm512_abs_epi32(raw.bits);
        const auto shifted = _mm512_sllv_epi32(u, _mm512_lzcnt_epi32(u));
        acc.inx |= uint32_t(__mmask16(exec_mask >> lane) &
                            _mm512_test_epi32_mask(shifted, _mm512_set1_epi32(0xff)));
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
void conversion32_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, uint32_t *fp_status) {
  if constexpr (Op != Conversion32::Nearest && Op != Conversion32::Floor) {
    if (fp_status) {
      conversion32_impl<Op, true>(flags, exec_mask, mode, d, a, fp_status);
      return;
    }
  }
  conversion32_impl<Op, false>(flags, exec_mask, mode, d, a, nullptr);
}

template void conversion32_x86_64_v4<Conversion32::SignedToFloat>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  uint32_t *);
template void conversion32_x86_64_v4<Conversion32::UnsignedToFloat>(uint64_t, uint32_t, uint32_t,
                                                                    uint32_t *, const uint32_t *,
                                                                    uint32_t *);
template void conversion32_x86_64_v4<Conversion32::FloatToSigned>(uint64_t, uint32_t, uint32_t,
                                                                  uint32_t *, const uint32_t *,
                                                                  uint32_t *);
template void conversion32_x86_64_v4<Conversion32::FloatToUnsigned>(uint64_t, uint32_t, uint32_t,
                                                                    uint32_t *, const uint32_t *,
                                                                    uint32_t *);
template void conversion32_x86_64_v4<Conversion32::Nearest>(uint64_t, uint32_t, uint32_t,
                                                            uint32_t *, const uint32_t *,
                                                            uint32_t *);
template void conversion32_x86_64_v4<Conversion32::Floor>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, uint32_t *);

} // namespace rocjitsu::arith
