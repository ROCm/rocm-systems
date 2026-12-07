// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// SIMD conversion with guest rounding and denormal policies shared with scalar execution.
#include "conversion/conversion16_status.h"
#include "conversion/float_conversion.h"
#include "conversion/x86_64/half_widen.h"
#include "conversion/x86_64/lanes.h"
#include "conversion/x86_64/native.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Classify active boundary or non-normal lanes using the shared scalar model.
template <Conversion16 Op>
[[gnu::noinline]] uint32_t repair_causes(uint32_t bad_mask, const uint32_t *a, uint64_t flags,
                                         uint32_t mode) {
  uint32_t causes = 0;
  for (; bad_mask; bad_mask &= bad_mask - 1) {
    const int i = __builtin_ctz(bad_mask);
    causes |= conversion16_lane_causes<Op>(a[i], flags, mode);
  }
  return causes;
}

template <Conversion16 Op, bool ReportStatus>
void conversion16_impl(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                       const uint32_t *a, bool quiet_nan, bool preserve_half, uint32_t *fp_status) {
  using V = conversion_simd::Lanes<32>;
  struct StatusAcc {
    uint32_t causes = 0;
    uint32_t inv = 0;
    uint32_t den = 0;
    uint32_t ovf = 0;
    uint32_t inx = 0;
  };
  [[maybe_unused]] StatusAcc acc;
  for (int lane = 0; lane < 32; lane += V::size()) {
    V raw(a + lane);
    V result;
    if constexpr (Op == Conversion16::HalfToFloat) {
      result = conversion_simd::half_to_float(raw, flags, mode, quiet_nan);
    } else if constexpr (Op == Conversion16::FloatToHalf || Op == Conversion16::SignedToHalf ||
                         Op == Conversion16::UnsignedToHalf) {
      if ((mode & RJ_ARITH_CVT_SDWA) && (mode & RJ_ARITH_ALU_OMOD_MASK)) {
        result = conversion_detail::convert16<Op>(raw, flags, mode, quiet_nan);
      } else if constexpr (Op == Conversion16::FloatToHalf) {
        result = conversion_simd::float_to_half(raw, flags, mode);
      } else {
        result =
            conversion_simd::integer_to_half<Op == Conversion16::UnsignedToHalf>(raw, flags, mode);
      }
    } else {
      result = conversion_detail::convert16<Op>(raw, flags, mode, quiet_nan);
    }
    if constexpr (ReportStatus) {
      const __mmask16 active = __mmask16(exec_mask >> lane);
      if constexpr (Op == Conversion16::FloatToHalf) {
        const auto mag = _mm512_and_si512(raw.bits, _mm512_set1_epi32(0x7fffffff));
        const __mmask16 zero = _mm512_cmpeq_epi32_mask(mag, _mm512_setzero_si512());
        if (mode & RJ_ARITH_ALU_OMOD_MASK) {
          // Finite normal inputs below 16376 stay below FP16 overflow even after mul:4.
          const __mmask16 safe =
              zero | _mm512_cmplt_epu32_mask(_mm512_sub_epi32(mag, _mm512_set1_epi32(0x00800000)),
                                             _mm512_set1_epi32(0x467fe000 - 0x00800000));
          const __mmask16 bad = active & __mmask16(~safe);
          if (bad) {
            acc.causes |= repair_causes<Op>(uint32_t(bad), a + lane, flags, mode);
          }
        } else {
          // Finite normals in [2^-14, 65504) cannot overflow or underflow; low 13 bits test exact.
          const __mmask16 safe =
              zero | _mm512_cmplt_epu32_mask(_mm512_sub_epi32(mag, _mm512_set1_epi32(0x38800000)),
                                             _mm512_set1_epi32(0x477fe000 - 0x38800000));
          const __mmask16 bad = active & __mmask16(~safe);
          acc.inx |=
              uint32_t(active & safe & _mm512_test_epi32_mask(mag, _mm512_set1_epi32(0x1fff)));
          if (bad) {
            acc.causes |= repair_causes<Op>(uint32_t(bad), a + lane, flags, mode);
          }
        }
      } else if constexpr (Op == Conversion16::HalfToFloat) {
        const auto h = (mode & RJ_ARITH_ALU_HIGH_A) ? _mm512_srli_epi32(raw.bits, 16) : raw.bits;
        const auto mag = _mm512_and_si512(h, _mm512_set1_epi32(0x7fff));
        acc.inv |= uint32_t(active & _mm512_cmpgt_epi32_mask(mag, _mm512_set1_epi32(0x7c00)) &
                            _mm512_testn_epi32_mask(mag, _mm512_set1_epi32(0x200)));
        if (!(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
          acc.den |=
              uint32_t(active & _mm512_cmplt_epu32_mask(_mm512_sub_epi32(mag, _mm512_set1_epi32(1)),
                                                        _mm512_set1_epi32(0x3ff)));
        }
      } else if constexpr (Op == Conversion16::SignedToHalf || Op == Conversion16::UnsignedToHalf) {
        if (mode & RJ_ARITH_ALU_OMOD_MASK) {
          if (active) {
            acc.causes |= repair_causes<Op>(uint32_t(active), a + lane, flags, mode);
          }
        } else {
          const auto h = (mode & RJ_ARITH_ALU_HIGH_A) ? _mm512_srli_epi32(raw.bits, 16) : raw.bits;
          __m512i u;
          if constexpr (Op == Conversion16::SignedToHalf) {
            const auto s = _mm512_srai_epi32(_mm512_slli_epi32(h, 16), 16);
            u = _mm512_abs_epi32(s);
          } else {
            u = _mm512_and_si512(h, _mm512_set1_epi32(0xffff));
            const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
            if (rounding <= 1) {
              const int threshold = rounding == 0 ? 65520 : 65505;
              acc.ovf |=
                  uint32_t(active & _mm512_cmpge_epi32_mask(u, _mm512_set1_epi32(threshold)));
            }
          }
          // Left-aligning MSB puts bits beyond the 11-bit FP16 significand in bits [20:0].
          const auto shifted = _mm512_sllv_epi32(u, _mm512_lzcnt_epi32(u));
          acc.inx |=
              uint32_t(active & _mm512_test_epi32_mask(shifted, _mm512_set1_epi32(0x001fffff)));
        }
      } else {
        auto h = (mode & RJ_ARITH_ALU_HIGH_A) ? _mm512_srli_epi32(raw.bits, 16) : raw.bits;
        h = _mm512_and_si512(h, _mm512_set1_epi32(mode & RJ_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
        if (mode & RJ_ARITH_ALU_NEG_A) {
          h = _mm512_xor_si512(h, _mm512_set1_epi32(0x8000));
        }
        const auto mag = _mm512_and_si512(h, _mm512_set1_epi32(0x7fff));
        if constexpr (Op == Conversion16::HalfToSigned) {
          acc.inv |= uint32_t(active & (_mm512_cmpgt_epi32_mask(mag, _mm512_set1_epi32(0x7800)) |
                                        _mm512_cmpeq_epi32_mask(h, _mm512_set1_epi32(0x7800))));
          if (!(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
            acc.den |= uint32_t(active &
                                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(mag, _mm512_set1_epi32(1)),
                                                        _mm512_set1_epi32(0x3ff)));
          }
        } else {
          const __mmask16 neg = _mm512_test_epi32_mask(h, _mm512_set1_epi32(0x8000));
          const __mmask16 nf = _mm512_cmpge_epi32_mask(mag, _mm512_set1_epi32(0x7c00));
          if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
            acc.inv |= uint32_t(
                active & (nf | (neg & _mm512_cmpge_epi32_mask(mag, _mm512_set1_epi32(0x400)))));
          } else {
            const __mmask16 nz = _mm512_cmpneq_epi32_mask(mag, _mm512_setzero_si512());
            acc.inv |= uint32_t(active & (nf | (neg & nz)));
            acc.den |= uint32_t(active & __mmask16(~neg) & nz &
                                _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(0x400)));
          }
        }
      }
    }
    if constexpr (Op != Conversion16::HalfToFloat) {
      const int shift = (mode & RJ_ARITH_ALU_HIGH_D) ? 16 : 0;
      if (preserve_half || (mode & RJ_ARITH_ALU_HIGH_D)) {
        result = (V(d + lane) & V(~(0xffffU << shift))) | (result << shift);
      }
    }
    result.store(d + lane, exec_mask >> lane);
  }
  if constexpr (ReportStatus) {
    const uint32_t causes = acc.causes | (acc.inv ? RJ_ARITH_EXCEPTION_INVALID : 0U) |
                            (acc.den ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0U) |
                            (acc.ovf ? RJ_ARITH_EXCEPTION_OVERFLOW : 0U) |
                            (acc.inx ? RJ_ARITH_EXCEPTION_INEXACT : 0U);
    if (causes) {
      *fp_status |= causes;
    }
  }
}

} // namespace

// Convert a wave and preserve inactive lanes and unselected destination halves.
template <Conversion16 Op>
void conversion16_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, bool quiet_nan, bool preserve_half,
                            uint32_t *fp_status) {
  if (fp_status) {
    conversion16_impl<Op, true>(flags, exec_mask, mode, d, a, quiet_nan, preserve_half, fp_status);
  } else {
    conversion16_impl<Op, false>(flags, exec_mask, mode, d, a, quiet_nan, preserve_half, nullptr);
  }
}

template void conversion16_x86_64_v4<Conversion16::SignedToHalf>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *, bool,
                                                                 bool, uint32_t *);
template void conversion16_x86_64_v4<Conversion16::UnsignedToHalf>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *, const uint32_t *,
                                                                   bool, bool, uint32_t *);
template void conversion16_x86_64_v4<Conversion16::HalfToSigned>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *, bool,
                                                                 bool, uint32_t *);
template void conversion16_x86_64_v4<Conversion16::HalfToUnsigned>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *, const uint32_t *,
                                                                   bool, bool, uint32_t *);
template void conversion16_x86_64_v4<Conversion16::FloatToHalf>(uint64_t, uint32_t, uint32_t,
                                                                uint32_t *, const uint32_t *, bool,
                                                                bool, uint32_t *);
template void conversion16_x86_64_v4<Conversion16::HalfToFloat>(uint64_t, uint32_t, uint32_t,
                                                                uint32_t *, const uint32_t *, bool,
                                                                bool, uint32_t *);

} // namespace rocjitsu::arith
