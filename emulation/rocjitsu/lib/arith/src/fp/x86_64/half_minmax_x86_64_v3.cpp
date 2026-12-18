// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP16 three-input minimum, maximum, median, and combined selections, ordinary and packed.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/packed_alu.h"
#include "common/x86_64/half_x86_64_v3.h"
#include "fp/half_binary.h"
#include "fp/half_minmax.h"
#include "fp/x86_64/minmax_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

// Select among three FP16 values. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <Minmax3 Op>
void half_minmax3_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                            const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  using Policy = rocjitsu::arith::MinmaxPolicy<Op>;
  constexpr bool FirstMaximum = Policy::first_maximum;
  constexpr bool SecondMaximum = Policy::second_maximum;
  constexpr bool PropagateNaN = Policy::propagate_nan;
  constexpr bool Legacy = Policy::legacy;
  constexpr bool Median = Policy::median;
  constexpr bool preserve_nan_inputs = Legacy || PropagateNaN;

  int a_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  int b_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
  int c_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0;
  int d_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  auto keep = _mm256_set1_epi32(d_shift ? 65535 : -65536);
  const float scales[] = {1, 2, 4, 0.5f};
  const auto scale = _mm256_set1_ps(scales[(mode >> 6) & 3]);
  for (int lane = 0; lane < 32; lane += 8) {
    auto x = half_input<preserve_nan_inputs>(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane)), a_shift, mode);
    auto y = half_input<preserve_nan_inputs>(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane)), b_shift, mode >> 1);
    auto z = half_input<preserve_nan_inputs>(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + lane)), c_shift, mode >> 2);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      // Replace subnormal FP32 lanes with signed zero.
      auto flush = [](__m256 input) {
        auto bits = _mm256_castps_si256(input);
        auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000),
                                       _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)));
        return _mm256_castsi256_ps(
            _mm256_blendv_epi8(bits, _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MIN)), tiny));
      };
      x = flush(x);
      y = flush(y);
      z = flush(z);
    }
    __m256 value;
    if constexpr (Legacy) {
      value = minmax3_legacy<FirstMaximum, SecondMaximum, Median, !Policy::cdna>(
          x, y, z, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
    } else {
      value = minmax3_value<FirstMaximum, SecondMaximum, PropagateNaN, Median>(x, y, z);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
      value = selection_omod_round<16>(value, _mm256_mul_ps(prepare_omod_f16(value, mode), scale),
                                       flags);
      if constexpr (Legacy) {
        if (!(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
          auto all_nan = _mm256_and_ps(
              _mm256_cmp_ps(x, x, _CMP_UNORD_Q),
              _mm256_and_ps(_mm256_cmp_ps(y, y, _CMP_UNORD_Q), _mm256_cmp_ps(z, z, _CMP_UNORD_Q)));
          value = _mm256_blendv_ps(value, Policy::cdna ? z : x, all_nan);
        }
      }
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      auto clamped = _mm256_min_ps(_mm256_max_ps(value, _mm256_setzero_ps()), _mm256_set1_ps(1));
      value = Legacy && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)
                  ? _mm256_blendv_ps(clamped, value, _mm256_cmp_ps(value, value, _CMP_UNORD_Q))
                  : clamped;
    }
    auto result = _mm256_sll_epi32(half_narrow<Legacy>(value, flags & RJ_INTERNAL_ARITH_FP16_OVFL),
                                   _mm_cvtsi32_si128(d_shift));
    auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
    result = _mm256_or_si256(result, _mm256_and_si256(old, keep));
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask, result);
  }
}

template void half_minmax3_x86_64_v3<Minmax3::Min3Num>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *,
                                                       const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::Max3Num>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                       const uint32_t *, const uint32_t *,
                                                       const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MinmaxNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                         const uint32_t *, const uint32_t *,
                                                         const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MaxminNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                         const uint32_t *, const uint32_t *,
                                                         const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::Minimum3>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *,
                                                        const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::Maximum3>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *,
                                                        const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MinimumMaximum>(uint64_t, uint32_t, uint32_t,
                                                              uint32_t *, const uint32_t *,
                                                              const uint32_t *, const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MaximumMinimum>(uint64_t, uint32_t, uint32_t,
                                                              uint32_t *, const uint32_t *,
                                                              const uint32_t *, const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MedianNum>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                         const uint32_t *, const uint32_t *,
                                                         const uint32_t *);

template void half_minmax3_x86_64_v3<Minmax3::Min3Legacy>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *,
                                                          const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::Max3Legacy>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *,
                                                          const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MinmaxLegacy>(uint64_t, uint32_t, uint32_t,
                                                            uint32_t *, const uint32_t *,
                                                            const uint32_t *, const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MaxminLegacy>(uint64_t, uint32_t, uint32_t,
                                                            uint32_t *, const uint32_t *,
                                                            const uint32_t *, const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MedianLegacy>(uint64_t, uint32_t, uint32_t,
                                                            uint32_t *, const uint32_t *,
                                                            const uint32_t *, const uint32_t *);

template void half_minmax3_x86_64_v3<Minmax3::Min3Cdna>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *,
                                                        const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::Max3Cdna>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                        const uint32_t *, const uint32_t *,
                                                        const uint32_t *);
template void half_minmax3_x86_64_v3<Minmax3::MedianCdna>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                          const uint32_t *, const uint32_t *,
                                                          const uint32_t *);

// Check whether any active selected FP16 operand half is NaN without reading inactive lanes.
// A NaN here forces an unsupported-semantics error, so an inactive lane holding guest
// garbage must not contribute; masked loads zero those lanes instead of reading them.
bool packed_f16_has_nan_x86_64_v3(uint64_t exec_mask, int lanes, uint32_t mode,
                                  const uint32_t *const *inputs, int count) {
  // A zero-EXEC call carries no operands: callers validate that way, so read none.
  if (!exec_mask) {
    return false;
  }
  // Selector bit set means that result half reads the operand's high halfword.
  const uint32_t sel0 = packed_half_instruction_flags(mode, false) >> 9;
  const uint32_t sel1 = packed_half_instruction_flags(mode, true) >> 9;
  const auto inf16 = _mm256_set1_epi16(0x7c00);
  // Move exec bit i into the sign bit of lane i, the form maskload and maskstore read.
  const auto shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  for (int op = 0; op < count; ++op) {
    const bool uses_lo = !((sel0 >> op) & 1) || !((sel1 >> op) & 1);
    const bool uses_hi = ((sel0 >> op) & 1) || ((sel1 >> op) & 1);
    // Keep only the magnitudes of the halves this operand actually contributes.
    const auto mask =
        _mm256_set1_epi32(int((uses_lo ? 0x00007fffU : 0U) | (uses_hi ? 0x7fff0000U : 0U)));
    const uint32_t *src = inputs[op];
    for (int lane = 0; lane < lanes; lane += 8) {
      const uint32_t active = uint32_t(exec_mask >> lane) & 0xffu;
      if (!active) {
        continue;
      }
      auto v =
          active == 0xffu
              ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + lane))
              : _mm256_maskload_epi32(reinterpret_cast<const int *>(src + lane),
                                      _mm256_sllv_epi32(_mm256_set1_epi32(int(active)), shifts));
      // Bit 15 is cleared by mask, so signed 16-bit compare matches unsigned compare.
      auto nan = _mm256_cmpgt_epi16(_mm256_and_si256(v, mask), inf16);
      if (!_mm256_testz_si256(nan, nan)) {
        return true;
      }
    }
  }
  return false;
}

namespace {
// Pack selected FP16 source halves and sign flips across eight 32-bit lanes.
// The low result reads the even halfword and the high result the odd one, so each
// shuffle immediate names the source halfword each position must end up holding:
// 0xB1 swaps the pair, 0xF5 broadcasts the odd halfword, 0xA0 broadcasts the even one.
__m256i prepare_packed(__m256i v, uint32_t lo, uint32_t hi) {
  const bool lo_hi = (lo & RJ_INTERNAL_ARITH_ALU_HIGH_A) != 0;
  const bool hi_lo = !(hi & RJ_INTERNAL_ARITH_ALU_HIGH_A);
  if (lo_hi && hi_lo) {
    v = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0xB1), 0xB1);
  } else if (lo_hi) {
    v = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0xF5), 0xF5);
  } else if (hi_lo) {
    v = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(v, 0xA0), 0xA0);
  }
  const uint32_t sign = ((lo & RJ_INTERNAL_ARITH_ALU_NEG_A) ? 0x8000U : 0U) |
                        ((hi & RJ_INTERNAL_ARITH_ALU_NEG_A) ? 0x80000000U : 0U);
  return sign ? _mm256_xor_si256(v, _mm256_set1_epi32(int(sign))) : v;
}

// Select FP16 encodings directly. Signed integer keys distinguish opposite zeros.
// A NaN operand takes priority over the ordered comparison: propagate returns the first
// NaN quieted, otherwise the numeric operand wins and only two NaNs yield a quieted x.
__m256i pick_halfword(__m256i x, __m256i y, uint64_t flags, bool maximum, bool propagate) {
  const auto mag = _mm256_set1_epi16(0x7fff);
  const auto inf = _mm256_set1_epi16(0x7c00);
  auto mx = _mm256_and_si256(x, mag), my = _mm256_and_si256(y, mag);
  if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
    // Below the smallest FP16 normal, keep the sign and drop the magnitude.
    const auto tiny = _mm256_set1_epi16(0x400);
    auto tx = _mm256_cmpgt_epi16(tiny, mx);
    auto ty = _mm256_cmpgt_epi16(tiny, my);
    x = _mm256_blendv_epi8(x, _mm256_andnot_si256(mag, x), tx);
    y = _mm256_blendv_epi8(y, _mm256_andnot_si256(mag, y), ty);
  }
  auto nx = _mm256_cmpgt_epi16(mx, inf), ny = _mm256_cmpgt_epi16(my, inf);
  // Sign-magnitude to ordered two's complement: flipping the magnitude of a negative
  // encoding makes a signed 16-bit compare agree with the FP16 ordering, -0 below +0.
  auto key = [](__m256i v) {
    return _mm256_xor_si256(v, _mm256_srli_epi16(_mm256_srai_epi16(v, 15), 1));
  };
  auto kx = key(x), ky = key(y);
  auto take_y = maximum ? _mm256_cmpgt_epi16(ky, kx) : _mm256_cmpgt_epi16(kx, ky);
  auto chosen = _mm256_blendv_epi8(x, y, take_y);
  auto any_nan = _mm256_or_si256(nx, ny);
  if (!_mm256_testz_si256(any_nan, any_nan)) {
    // FP16 quiet bit.
    const auto q = _mm256_set1_epi16(0x0200);
    if (propagate) {
      auto first = _mm256_blendv_epi8(y, x, nx);
      chosen = _mm256_blendv_epi8(chosen, _mm256_or_si256(first, q), any_nan);
    } else {
      chosen = _mm256_blendv_epi8(chosen, y, nx);
      chosen = _mm256_blendv_epi8(chosen, x, ny);
      chosen = _mm256_blendv_epi8(chosen, _mm256_or_si256(x, q), _mm256_and_si256(nx, ny));
    }
  }
  return chosen;
}
} // namespace

// Evaluate packed FP16 ternary min/max directly on 16-bit halfwords.
// Two binary selections reproduce the ternary order the scalar route uses, with the
// same per-half source and sign modifiers packed binary selection applies.
// Results stage in registers so D may alias a source; the stores drop inactive lanes.
void packed_minmax3_f16_x86_64_v3(bool maximum, bool propagate, bool canonical_nan, int lanes,
                                  uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *d,
                                  const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  const uint32_t lo = packed_half_instruction_flags(mode, false);
  const uint32_t hi = packed_half_instruction_flags(mode, true);
  const bool clamp = (mode & RJ_INTERNAL_ARITH_PK_CLAMP) != 0;
  const auto zero = _mm256_setzero_si256();
  const auto mag = _mm256_set1_epi16(0x7fff);
  const auto inf = _mm256_set1_epi16(0x7c00);
  // Move exec bit i into the sign bit of lane i, the form maskload and maskstore read.
  const auto shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  __m256i results[8];
  const int parts = lanes / 8;
  for (int part = 0; part < parts; ++part) {
    auto x =
        prepare_packed(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + 8 * part)), lo, hi);
    auto y = prepare_packed(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 8 * part)),
                            lo >> 1, hi >> 1);
    auto z = prepare_packed(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + 8 * part)),
                            lo >> 2, hi >> 2);
    // Clamp only after the canonical NaN substitution below, so the selections run unclamped.
    auto chosen = pick_halfword(x, y, flags, maximum, propagate);
    chosen = pick_halfword(chosen, z, flags, maximum, propagate);
    if (canonical_nan) {
      const auto canonical_quiet_nan = _mm256_set1_epi16(0x7e00);
      auto n = _mm256_cmpgt_epi16(_mm256_and_si256(chosen, mag), inf);
      if (!_mm256_testz_si256(n, n)) {
        chosen = _mm256_blendv_epi8(chosen, canonical_quiet_nan, n);
      }
    }
    if (clamp) {
      // Signed saturation to [+0, 1.0] also maps every negative encoding, -0 included, to +0.
      const auto one = _mm256_set1_epi16(0x3c00);
      auto n = _mm256_cmpgt_epi16(_mm256_and_si256(chosen, mag), inf);
      auto bounded = _mm256_max_epi16(zero, _mm256_min_epi16(chosen, one));
      chosen = _mm256_blendv_epi8(bounded,
                                  (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ? chosen : zero, n);
    }
    results[part] = chosen;
  }
  for (int part = 0; part < parts; ++part) {
    auto lane_mask =
        _mm256_sllv_epi32(_mm256_set1_epi32(int(uint32_t(exec_mask >> (8 * part)))), shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + 8 * part), lane_mask, results[part]);
  }
}

} // namespace rocjitsu::arith
