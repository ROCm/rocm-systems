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
      const uint32_t active = (exec_mask >> lane) & 0xffU;
      if constexpr (Op == Conversion16::FloatToHalf) {
        const auto mag = _mm256_and_si256(raw.bits, _mm256_set1_epi32(0x7fffffff));
        const auto zero = _mm256_setzero_si256();
        const auto nonzero = _mm256_cmpgt_epi32(mag, zero);
        if (mode & RJ_ARITH_ALU_OMOD_MASK) {
          // Finite normal inputs below 16376 stay below FP16 overflow even after mul:4.
          const auto bad_vec = _mm256_or_si256(
              _mm256_and_si256(nonzero, _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), mag)),
              _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x467fdfff)));
          const uint32_t bad = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(bad_vec))) & active;
          if (bad) {
            acc.causes |= repair_causes<Op>(bad, a + lane, flags, mode);
          }
        } else {
          // Finite normals in [2^-14, 65504) cannot overflow or underflow; low 13 bits test exact.
          const auto bad_vec = _mm256_or_si256(
              _mm256_and_si256(nonzero, _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000), mag)),
              _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x477fdfff)));
          const uint32_t bad = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(bad_vec))) & active;
          const auto exact_vec =
              _mm256_cmpeq_epi32(_mm256_and_si256(mag, _mm256_set1_epi32(0x1fff)), zero);
          acc.inx |=
              (~uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(exact_vec)))) & active & ~bad;
          if (bad) {
            acc.causes |= repair_causes<Op>(bad, a + lane, flags, mode);
          }
        }
      } else if constexpr (Op == Conversion16::HalfToFloat) {
        const auto h = (mode & RJ_ARITH_ALU_HIGH_A) ? _mm256_srli_epi32(raw.bits, 16) : raw.bits;
        const auto mag = _mm256_and_si256(h, _mm256_set1_epi32(0x7fff));
        const auto zero = _mm256_setzero_si256();
        const auto inv = _mm256_and_si256(
            _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7c00)),
            _mm256_cmpeq_epi32(_mm256_and_si256(mag, _mm256_set1_epi32(0x200)), zero));
        acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
        if (!(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
          const auto den = _mm256_and_si256(_mm256_cmpgt_epi32(mag, zero),
                                            _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), mag));
          acc.den |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(den))) & active;
        }
      } else if constexpr (Op == Conversion16::SignedToHalf || Op == Conversion16::UnsignedToHalf) {
        if (mode & RJ_ARITH_ALU_OMOD_MASK) {
          if (active) {
            acc.causes |= repair_causes<Op>(active, a + lane, flags, mode);
          }
        } else {
          const auto h = (mode & RJ_ARITH_ALU_HIGH_A) ? _mm256_srli_epi32(raw.bits, 16) : raw.bits;
          __m256i u;
          if constexpr (Op == Conversion16::SignedToHalf) {
            const auto s = _mm256_srai_epi32(_mm256_slli_epi32(h, 16), 16);
            u = _mm256_abs_epi32(s);
          } else {
            u = _mm256_and_si256(h, _mm256_set1_epi32(0xffff));
            const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
            if (rounding <= 1) {
              const int limit = rounding == 0 ? 65519 : 65504;
              const auto ovf = _mm256_cmpgt_epi32(u, _mm256_set1_epi32(limit));
              acc.ovf |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(ovf))) & active;
            }
          }
          // Smear bits above the 11-bit FP16 significand into a mask of discarded low bits.
          auto t = _mm256_srli_epi32(u, 11);
          t = _mm256_or_si256(t, _mm256_srli_epi32(t, 1));
          t = _mm256_or_si256(t, _mm256_srli_epi32(t, 2));
          t = _mm256_or_si256(t, _mm256_srli_epi32(t, 4));
          const auto exact = _mm256_cmpeq_epi32(_mm256_and_si256(u, t), _mm256_setzero_si256());
          acc.inx |= (~uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(exact)))) & active;
        }
      } else {
        auto h = (mode & RJ_ARITH_ALU_HIGH_A) ? _mm256_srli_epi32(raw.bits, 16) : raw.bits;
        h = _mm256_and_si256(h, _mm256_set1_epi32(mode & RJ_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
        if (mode & RJ_ARITH_ALU_NEG_A) {
          h = _mm256_xor_si256(h, _mm256_set1_epi32(0x8000));
        }
        const auto mag = _mm256_and_si256(h, _mm256_set1_epi32(0x7fff));
        const auto zero = _mm256_setzero_si256();
        if constexpr (Op == Conversion16::HalfToSigned) {
          const auto inv = _mm256_or_si256(_mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7800)),
                                           _mm256_cmpeq_epi32(h, _mm256_set1_epi32(0x7800)));
          acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
          if (!(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
            const auto den = _mm256_and_si256(_mm256_cmpgt_epi32(mag, zero),
                                              _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), mag));
            acc.den |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(den))) & active;
          }
        } else {
          const auto neg = _mm256_cmpgt_epi32(h, _mm256_set1_epi32(0x7fff));
          const auto nf = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7bff));
          if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
            const auto inv = _mm256_or_si256(
                nf, _mm256_and_si256(neg, _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x3ff))));
            acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
          } else {
            const auto nonzero = _mm256_cmpgt_epi32(mag, zero);
            const auto inv = _mm256_or_si256(nf, _mm256_and_si256(neg, nonzero));
            acc.inv |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(inv))) & active;
            const auto den = _mm256_andnot_si256(
                neg, _mm256_and_si256(nonzero, _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), mag)));
            acc.den |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(den))) & active;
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
void conversion16_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, bool quiet_nan, bool preserve_half,
                            uint32_t *fp_status) {
  if (fp_status) {
    conversion16_impl<Op, true>(flags, exec_mask, mode, d, a, quiet_nan, preserve_half, fp_status);
  } else {
    conversion16_impl<Op, false>(flags, exec_mask, mode, d, a, quiet_nan, preserve_half, nullptr);
  }
}

template void conversion16_x86_64_v3<Conversion16::SignedToHalf>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *, bool,
                                                                 bool, uint32_t *);
template void conversion16_x86_64_v3<Conversion16::UnsignedToHalf>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *, const uint32_t *,
                                                                   bool, bool, uint32_t *);
template void conversion16_x86_64_v3<Conversion16::HalfToSigned>(uint64_t, uint32_t, uint32_t,
                                                                 uint32_t *, const uint32_t *, bool,
                                                                 bool, uint32_t *);
template void conversion16_x86_64_v3<Conversion16::HalfToUnsigned>(uint64_t, uint32_t, uint32_t,
                                                                   uint32_t *, const uint32_t *,
                                                                   bool, bool, uint32_t *);
template void conversion16_x86_64_v3<Conversion16::FloatToHalf>(uint64_t, uint32_t, uint32_t,
                                                                uint32_t *, const uint32_t *, bool,
                                                                bool, uint32_t *);
template void conversion16_x86_64_v3<Conversion16::HalfToFloat>(uint64_t, uint32_t, uint32_t,
                                                                uint32_t *, const uint32_t *, bool,
                                                                bool, uint32_t *);

} // namespace rocjitsu::arith
