// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Bit-exact gfx12 FP8/BF8 byte-factor arithmetic across independent SIMD columns.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.
#pragma once

#include "common/compiler.h"
#include "dot/dot.h"
#include "dot/x86_64/exact_dot_simd.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exact_dot8 {

using namespace exact_dot;

#if defined(RJ_ARITH_TARGET_X86_64_V4)
using Vec = __m512i;
inline Vec floor_shift(Vec x, Vec n) { return _mm512_srav_epi32(x, n); }
inline Vec mul_units(int32_t a_unit, Vec b_units) { return mul(constant<Vec>(a_unit), b_units); }
// Both factors vary per column when each lane holds its own packed operands.
inline Vec mul_units(Vec a_units, Vec b_units) { return mul(a_units, b_units); }
inline Vec pack_f32(Vec total, Vec grid, Vec acc, Vec magnitude) {
  // Round once with embedded RNE, then scale the normal result by 2^grid.
  constexpr int Nearest = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  auto bits = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(total, Nearest));
  auto normal =
      _mm512_maskz_add_epi32(_mm512_test_epi32_mask(total, total), bits, shift_left(grid, 23));
  // The smallest nonzero BF8 factor has alignment exponent -14. Two Q12
  // factors give a minimum product grid of 2 * (-14 - 12) = -52. Below it,
  // both groups sum to zero and C passes through, with either zero sign cleared.
  __m512i passthrough = _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(magnitude, magnitude), acc);
  return _mm512_mask_mov_epi32(normal, _mm512_cmplt_epi32_mask(grid, constant<Vec>(-52)),
                               passthrough);
}
#else
using Vec = __m256i;
inline Vec floor_shift(Vec x, Vec n) { return _mm256_srav_epi32(x, n); }
// All FP8/BF8 Q12 units (and +/-Infinity, +/-Nan) fit in signed int16_t.
// Zero-extending a_unit lets VPMADDWD compute exact 32-bit products at 2x throughput.
inline Vec mul_units(int32_t a_unit_u16, Vec b_units) {
  return _mm256_madd_epi16(constant<Vec>(a_unit_u16), b_units);
}
// Both factors vary per column when each lane holds its own packed operands.
// Clearing A's upper halfword leaves VPMADDWD with a single nonzero product.
inline Vec mul_units(Vec a_units, Vec b_units) {
  return _mm256_madd_epi16(bit_and(a_units, constant<Vec>(0xffff)), b_units);
}
inline Vec pack_f32(Vec total, Vec grid, Vec acc, Vec magnitude) {
  // Minimum nonzero FP8/BF8 product grid is -52 and max biased exponent is < 163,
  // so every nonzero normal total rounds to a normal FP32 with one VCVTDQ2PS.
  __m256i bits = _mm256_castps_si256(_mm256_cvtepi32_ps(total));
  __m256i normal = andnot(equal(total, constant<Vec>(0)), add(bits, shift_left(grid, 23)));
  return choose(greater(constant<Vec>(-52), grid), andnot(equal(magnitude, constant<Vec>(0)), acc),
                normal);
}
#endif

constexpr int Columns = sizeof(Vec) / sizeof(uint32_t);
constexpr int Empty = gfx12_dot_detail::kEmptyExponent;
// Finite significands have magnitude < 8192. These tags let the cold path
// classify both byte formats using their decoded units alone. Infinity is the
// one exact tag: classify() reads any larger magnitude as a NaN, so Nan is the
// smallest of them rather than the only one. The AVX-512 decode relies on that
// and emits 8704 (FP8) or 9216..11264 (BF8), which keeps its tagging to a
// single instruction; every other decode emits Nan itself.
constexpr int Infinity = 8192, Nan = 8193;

struct ScalarFactor {
  // Full-width fields allow direct vector broadcasts of the row factor.
  int32_t units;
  int32_t grid;
};
struct Factor {
  Vec units;
  Vec grid;
};
template <bool Bf8>
using Encoding = gfx12_dot_detail::Factor<Bf8 ? gfx12_dot_detail::InputFormat::Bf8
                                              : gfx12_dot_detail::InputFormat::Fp8>;

template <bool Bf8>
constexpr int FirstNan = Bf8 ? Encoding<Bf8>::infinity + 1 : Encoding<Bf8>::magnitude_mask;
template <bool Bf8> constexpr int FirstSpecial = Bf8 ? Encoding<Bf8>::infinity : FirstNan<Bf8>;

#if defined(RJ_ARITH_TARGET_X86_64_V4)
// One flag per decoded byte holding a NaN or an infinity, accumulated across
// the word vectors of a stage. Decoding stays branch-free, so the tags those
// bytes need are restored once per word on the cold path below.
using SpecialBytes = __mmask64;
inline SpecialBytes no_special() { return 0; }

// Decode 4 packed K-slices (16 lanes x 4 bytes) from one 512-bit word vector.
// All 64 bytes decode in one epi8 pass: the signed significand of either byte
// format fits a signed byte and its biased alignment exponent fits an unsigned
// one, so only the final unpack needs 32-bit lanes.
template <bool Bf8> inline void decode_word4(Vec words, Factor (&out)[4], SpecialBytes &seen) {
  constexpr int F = Encoding<Bf8>::fraction_bits;
  constexpr int ExponentMask = (1 << (7 - F)) - 1;
  // Sign-extend each byte from the top of its lane and scale to Q12 in one shift.
  constexpr int Significand = 24 - (12 - F);
  // A zero byte decodes to a biased grid of 0, which unbiases to -157 (FP8) or
  // -165 (BF8). Both sit below the -52 minimum product grid, so a zero never
  // wins an align4 maximum, and even paired with the largest factor grid
  // (-157 + 4) they stay under the -152 minimum accumulator grid, so a zero
  // never perturbs the alignment C is rounded on either.
  constexpr int GridBias = Encoding<Bf8>::bias + 12 + 138;
  const __m512i fraction_mask = _mm512_set1_epi8(Encoding<Bf8>::fraction_mask);

  const __m512i magnitude = bit_and(words, _mm512_set1_epi8(0x7f));
  const __mmask64 special = _mm512_cmpge_epu8_mask(magnitude, _mm512_set1_epi8(FirstSpecial<Bf8>));
  seen |= special;

  // Signed significand before scaling: -15..15 (FP8) or -7..7 (BF8). A second
  // masked add lifts the special magnitudes clear of every finite one, so the
  // tags cost one instruction instead of a branch: BF8 sends its infinity 0x7c
  // from 4 to exactly 8 (8192 = Infinity) and its NaNs 0x7d..0x7f to 9..11,
  // while the sole FP8 NaN 0x7f goes from 15 to 17 (8704). Finite magnitudes
  // stop at 15 (7680) and 7 (7168), so nothing finite reaches a tag.
  __mmask64 normal = _mm512_cmpgt_epu8_mask(magnitude, fraction_mask);
  __m512i fraction = bit_and(words, fraction_mask);
  __m512i signless = _mm512_mask_add_epi8(fraction, normal, fraction, _mm512_set1_epi8(1 << F));
  signless = _mm512_mask_add_epi8(signless, special, signless, _mm512_set1_epi8(Bf8 ? 4 : 2));
  __m512i units =
      _mm512_mask_sub_epi8(signless, _mm512_movepi8_mask(words), _mm512_setzero_si512(), signless);

  // Biased alignment exponent: 0 for a zero byte, max(exponent, 1) + 138 otherwise.
  __m512i exponent = bit_and(shift_right(magnitude, F), _mm512_set1_epi8(ExponentMask));
  __m512i raised = _mm512_max_epu8(exponent, _mm512_set1_epi8(1));
  __m512i grid = _mm512_maskz_add_epi8(_mm512_test_epi8_mask(magnitude, magnitude), raised,
                                       _mm512_set1_epi8(char(138)));

  // Lift each byte to the top of its lane, where one arithmetic shift both
  // sign-extends it and scales it to Q12. The shift drags the bytes below it
  // along, but a Q12 significand has 12 - F low zero bits and the strays land
  // exactly inside them, so one mask clears every slice but the first.
  const __m512i low = constant<Vec>(0xff), bias = constant<Vec>(GridBias);
  const __m512i scaled = constant<Vec>(~((1 << (12 - F)) - 1));
  out[0].units = _mm512_srai_epi32(shift_left(units, 24), Significand);
  out[1].units = bit_and(_mm512_srai_epi32(shift_left(units, 16), Significand), scaled);
  out[2].units = bit_and(_mm512_srai_epi32(shift_left(units, 8), Significand), scaled);
  out[3].units = bit_and(_mm512_srai_epi32(units, Significand), scaled);
  out[0].grid = sub(bit_and(grid, low), bias);
  out[1].grid = sub(bit_and(shift_right(grid, 8), low), bias);
  out[2].grid = sub(bit_and(shift_right(grid, 16), low), bias);
  out[3].grid = sub(shift_right(grid, 24), bias);
}

template <bool Bf8> inline uint32_t special_mask(SpecialBytes seen) {
  // Fold the four byte flags of each 32-bit lane into one row or column bit.
  __m512i bytes = _mm512_movm_epi8(seen);
  return uint32_t(_mm512_test_epi32_mask(bytes, bytes));
}
#else
// The running maximum magnitude over the decoded bytes of a stage.
using SpecialBytes = Vec;
inline SpecialBytes no_special() { return constant<Vec>(0); }

// Decode packed operand bytes into signed Q12 units and their alignment grids.
template <bool Bf8> inline Factor decode_factor(Vec bits, Vec &largest) {
  constexpr int F = Encoding<Bf8>::fraction_bits, Bias = Encoding<Bf8>::bias;
  Vec magnitude = bit_and(bits, constant<Vec>(127));
  largest = maximum(largest, magnitude);
  Vec exp = shift_right(magnitude, F),
      frac = bit_and(magnitude, constant<Vec>(Encoding<Bf8>::fraction_mask));
  Vec units = shift_left(bit_or(frac, _mm256_sign_epi32(constant<Vec>(1 << F), exp)), 12 - F);
  Vec grid = choose(equal(magnitude, constant<Vec>(0)), constant<Vec>(Empty),
                    sub(maximum(exp, constant<Vec>(1)), constant<Vec>(Bias + 12)));
  if constexpr (Bf8) {
    units = choose(equal(magnitude, constant<Vec>(Encoding<Bf8>::infinity)),
                   constant<Vec>(Infinity), units);
  }
  units = choose(greater(magnitude, constant<Vec>(FirstNan<Bf8> - 1)), constant<Vec>(Nan), units);
  Vec sign_src = shift_left(bits, 24);
  // Negate units when bit 7 is set (note: bits == 0x80 -> units == 0 -> -0 == 0).
  Vec sign = signed_shift_right(sign_src, 31);
  return {sub(bit_xor(units, sign), sign), grid};
}

template <bool Bf8> inline void decode_word4(Vec words, Factor (&out)[4], SpecialBytes &seen) {
  RJ_ARITH_UNROLL(4)
  for (int i = 0; i < 4; ++i) {
    Vec bits = bit_and(shift_right(words, 8 * i), constant<Vec>(255));
    out[i] = decode_factor<Bf8>(bits, seen);
  }
}

template <bool Bf8> inline uint32_t special_mask(SpecialBytes seen) {
  return uint32_t(lane_mask(greater(seen, constant<Vec>(FirstSpecial<Bf8> - 1))));
}
#endif

struct Group {
  Vec sum;
  Vec grid;
};

// Finite products have magnitude below 2^26. Their four-term sums and the
// final eight terms with C fit signed 32-bit lanes. Tagged products reach
// 2^27 where a decode spells NaN with a magnitude above Nan, which still
// leaves the eight terms and C inside a lane; those lanes are discarded by
// resolve() regardless.
// Each group of four first aligns its signed products to its own maximum
// grid. Arithmetic shifts implement floor, including negative discarded units.
inline Group align4(const Vec *products, const Vec *grids) {
  Vec grid = maximum(maximum(grids[0], grids[1]), maximum(grids[2], grids[3]));
  Vec aligned[4];
  RJ_ARITH_UNROLL(4)
  for (int i = 0; i < 4; ++i) {
    aligned[i] = floor_shift(products[i], sub(grid, grids[i]));
  }
  Vec sum = add(add(aligned[0], aligned[1]), add(aligned[2], aligned[3]));
  return {sum, grid};
}

// Nonfinite products seen so far within one DOT8 stage.
struct Exceptions {
  Vec invalid;
  Vec positive;
  Vec negative;
};

// Record a factor NaN, a zero times infinity, or a signed infinite product
// from the decoded units x and y.
inline void classify(Exceptions &seen, Vec x, Vec y) {
  Vec ax = absolute(x), ay = absolute(y);
  Vec xi = equal(ax, constant<Vec>(Infinity)), yi = equal(ay, constant<Vec>(Infinity));
  seen.invalid = bit_or(seen.invalid, greater(maximum(ax, ay), constant<Vec>(Infinity)));
  seen.invalid = bit_or(seen.invalid, bit_or(bit_and(xi, equal(ay, constant<Vec>(0))),
                                             bit_and(yi, equal(ax, constant<Vec>(0)))));
  Vec inf = bit_or(xi, yi), sign = signed_shift_right(bit_xor(x, y), 31);
  seen.positive = bit_or(seen.positive, andnot(sign, inf));
  seen.negative = bit_or(seen.negative, bit_and(sign, inf));
}

// Factor NaNs and invalid products have priority over the incoming payload.
// A lone infinity of either sign propagates through the stage.
inline Vec resolve(const Exceptions &seen, Vec acc, Vec result) {
  Vec invalid = bit_or(seen.invalid, bit_and(seen.positive, seen.negative));
  Vec sign = bit_and(seen.negative, constant<Vec>(INT32_MIN));
  Vec inf = bit_or(sign, constant<Vec>(0x7f800000));
  Vec has_inf = bit_or(seen.positive, seen.negative);
  Vec magnitude = bit_and(acc, constant<Vec>(INT32_MAX));
  Vec c_nan = greater(magnitude, constant<Vec>(0x7f800000));
  Vec opposite = equal(acc, bit_xor(inf, constant<Vec>(INT32_MIN)));
  invalid = bit_or(invalid, bit_and(has_inf, opposite));
  result = choose(andnot(c_nan, has_inf), inf, result);
  return choose(invalid, constant<Vec>(int32_t(gfx12_dot_detail::kFactorNan)), result);
}

// Round independently aligned group totals and the incoming FP32 accumulator.
// DOT4 supplies one group and DOT8 two; an empty group's grid sits far below
// every finite grid, so its zero sum shifts out whatever the other terms choose.
template <int Groups> inline Vec round_groups(const Group (&groups)[Groups], Vec acc) {
  Vec mag = bit_and(acc, constant<Vec>(INT32_MAX)), exp = shift_right(mag, 23);
  Vec cgrid = sub(maximum(exp, constant<Vec>(1)), constant<Vec>(127 + 26));
  Vec grid = cgrid;
  RJ_ARITH_UNROLL(2)
  for (int i = 0; i < Groups; ++i) {
    grid = maximum(grid, groups[i].grid);
  }
  Vec shift = sub(grid, cgrid);
#if defined(RJ_ARITH_TARGET_X86_64_V4)
  __m512i cf3 = bit_and(shift_left(acc, 3), constant<Vec>(0x7fffff << 3));
  __m512i cu = _mm512_mask_or_epi32(cf3, _mm512_test_epi32_mask(acc, constant<Vec>(255 << 23)), cf3,
                                    constant<Vec>(1 << 26));
  cu = _mm512_mask_sub_epi32(cu, _mm512_movepi32_mask(acc), constant<Vec>(0), cu);
  Vec total = _mm512_maskz_srav_epi32(_mm512_cmplt_epi32_mask(shift, constant<Vec>(27)), cu, shift);
  RJ_ARITH_UNROLL(2)
  for (int i = 0; i < Groups; ++i) {
    total = add(total, floor_shift(groups[i].sum, sub(grid, groups[i].grid)));
  }
  Vec result = pack_f32(total, grid, acc, mag);
  __mmask16 special_c = _mm512_cmpeq_epi32_mask(exp, constant<Vec>(255));
  __m512i quiet_c =
      _mm512_mask_or_epi32(acc, _mm512_cmpgt_epi32_mask(mag, constant<Vec>(0x7f800000)), acc,
                           constant<Vec>(gfx12_dot_detail::kQuietNanBit));
  return _mm512_mask_mov_epi32(result, special_c, quiet_c);
#else
  Vec cf3 = shift_left(bit_and(acc, constant<Vec>(0x7fffff)), 3);
  Vec cu = bit_or(cf3, _mm256_sign_epi32(constant<Vec>(1 << 26), exp));
  cu = _mm256_sign_epi32(cu, acc);
  Vec total = bit_and(greater(constant<Vec>(27), shift), floor_shift(cu, shift));
  RJ_ARITH_UNROLL(2)
  for (int i = 0; i < Groups; ++i) {
    total = add(total, floor_shift(groups[i].sum, sub(grid, groups[i].grid)));
  }
  Vec result = pack_f32(total, grid, acc, mag);
  Vec special_c = equal(exp, constant<Vec>(255));
  Vec quiet = bit_and(greater(mag, constant<Vec>(0x7f800000)),
                      constant<Vec>(gfx12_dot_detail::kQuietNanBit));
  return choose(special_c, bit_or(acc, quiet), result);
#endif
}

// Retain the two-group DOT8 call shape used by the dense and sparse WMMA kernels.
inline Vec round_groups(Group lo, Group hi, Vec acc) {
  const Group groups[2] = {lo, hi};
  return round_groups(groups, acc);
}

// Apply one DOT8 stage of broadcast A factors to the B columns selected by k.
using Result = Vec[8][32 / Columns];

inline void store_result(uint32_t *const *d, const Result &result) {
  // Whole VGPRs can alias each other. Commit snapshotted results in the same
  // ascending 32-lane section order as the scalar entry point.
  for (int reg = 0; reg < 8; ++reg) {
    for (int lane = 0; lane < 32; lane += Columns) {
      store(d[reg] + lane, result[reg][lane / Columns]);
    }
  }
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exact_dot8
