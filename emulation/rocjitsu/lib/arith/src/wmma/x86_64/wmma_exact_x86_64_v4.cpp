// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 dense FP16/BF16 WMMA. Each DOT2 or DOT4 stage processes all 16
// independent rows branchlessly with unpacked accumulators kept across stages,
// deferring rare nonfinite/subnormal/overflow repair to a cold helper.

#include "common/bits.h"
#include "common/simd.h"
#include "rj_arith/detail/rj_arith_wmma.h"
#include "wmma/layout.h"
#include "wmma/x86_64/wmma_dot_x86_64_v4.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

namespace RJ_ARITH_IMPL_NAMESPACE::wmma_v4 {

// Scalar-addressable decoded A fields for one stage. Only sign is kept on Rdna3.
template <bool Rdna3> struct alignas(64) StageLeft {
  int32_t units[16];
  int32_t grid[16];
  int32_t sign[Rdna3 ? 16 : 1];
};

// Cold exact fallback for rows that encounter infinite factors, nonfinite B,
// intermediate overflow, or gradual FP32 subnormal underflow.
template <bool Bf16, bool Rdna3, bool Packed, int Groups>
[[gnu::noinline]] void repair_rows(uint32_t row_mask, uint32_t instruction_flags, bool saturate,
                                   __m512i (&acc)[16], const __m512i (&c_init)[16],
                                   const uint32_t *const (&a)[8],
                                   const uint32_t *const (&b)[Groups][8]) {
  using namespace exact_dot;
  constexpr int Step = Rdna3 ? 2 : 4;
  constexpr int Infinity = Bf16 ? 0x7f80 : 0x7c00;
  for (int group = 0; group < Groups; ++group) {
    uint32_t group_mask = row_mask & wmma_group_row_mask<Groups>(group);
    if (!group_mask) {
      continue;
    }
    for (uint32_t m = group_mask; m; m &= m - 1) {
      int row = __builtin_ctz(m);
      acc[row] = wmma_extend<Packed>(c_init[row]);
    }
    for (int step = 0; step < 16; step += Step) {
      WmmaFactor right_factors[Step];
      __m512i bmax = splat(0);
      RJ_ARITH_UNROLL(2)
      for (int p = 0; p < Step / 2; ++p) {
        int pair = step / 2 + p;
        __m512i b_packed = load<__m512i>(b[group][pair]);
        __m512i bh[2] = {
            bit_xor(bit_and(b_packed, splat(0xffff)),
                    splat(instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_LO_B ? 0x8000 : 0)),
            bit_xor(shift_right(b_packed, 16),
                    splat(instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_HI_B ? 0x8000 : 0))};
        RJ_ARITH_UNROLL(2)
        for (int h = 0; h < 2; ++h) {
          int j = 2 * p + h;
          right_factors[j] = wmma_factor<Bf16, Rdna3>(bh[h], kWmmaGridBias<Bf16, Packed>);
          bmax = maximum(bmax, bit_and(bh[h], splat(0x7fff)));
        }
      }
      __mmask16 right_special = _mm512_cmpge_epi32_mask(bmax, splat(Infinity));
      for (uint32_t m = group_mask; m; m &= m - 1) {
        int row = __builtin_ctz(m);
        WmmaFactor left_factors[Step];
        int amax_scalar = 0;
        RJ_ARITH_UNROLL(4)
        for (int j = 0; j < Step; ++j) {
          int pair = (step + j) / 2, shift = 16 * (j % 2);
          uint32_t neg_a =
              j % 2 ? RJ_INTERNAL_ARITH_WMMA_NEG_HI_A : RJ_INTERNAL_ARITH_WMMA_NEG_LO_A;
          int abits =
              int(((a[pair][row] >> shift) & 0xffffu) ^ (instruction_flags & neg_a ? 0x8000u : 0u));
          int amag = abits & 0x7fff;
          if (amag > amax_scalar) {
            amax_scalar = amag;
          }
          left_factors[j] = wmma_factor<Bf16, Rdna3>(splat(abits));
        }
        __mmask16 special;
        __m512i result =
            wmma_dot<Bf16, Rdna3, Packed>(left_factors, right_factors, acc[row], saturate, special);
        special = __mmask16(special | right_special | (amax_scalar >= Infinity ? 0xffff : 0));
        if (special) {
          result = _mm512_mask_mov_epi32(
              result, special,
              wmma_special<Bf16, Rdna3, Packed>(left_factors, right_factors,
                                                maximum(bmax, splat(amax_scalar)), acc[row]));
        }
        acc[row] = result;
      }
    }
  }
}

// Decode both halves before widening. Twelve-bit fractional units, the grid
// (including its empty sentinel), and the gfx11 sign mask all fit in int16_t.
template <bool Bf16, bool Rdna3> struct WmmaFactorPair {
  __m512i magnitude, units, grid, sign;

  explicit WmmaFactorPair(__m512i bits, int grid_bias = 0) {
    constexpr int Fraction = Bf16 ? 7 : 10, Bias = Bf16 ? 127 : 15;
    magnitude = _mm512_and_si512(bits, _mm512_set1_epi16(0x7fff));
    const auto exponent = _mm512_srli_epi16(magnitude, Fraction);
    const auto normal = _mm512_test_epi16_mask(exponent, exponent);
    const auto fraction = _mm512_and_si512(bits, _mm512_set1_epi16((1 << Fraction) - 1));
    const auto keep = Bf16 && Rdna3 ? normal : _mm512_test_epi16_mask(magnitude, magnitude);
    units = _mm512_mask_add_epi16(Bf16 && Rdna3 ? splat(0) : fraction, normal, fraction,
                                  _mm512_set1_epi16(1 << Fraction));
    units = _mm512_slli_epi16(units, 12 - Fraction);
    grid = _mm512_mask_sub_epi16(_mm512_set1_epi16(gfx12_dot_detail::kEmptyExponent), keep,
                                 _mm512_max_epi16(exponent, _mm512_set1_epi16(1)),
                                 _mm512_set1_epi16(Bias + 12 - grid_bias));
    if constexpr (Rdna3) {
      sign = _mm512_srai_epi16(bits, 15);
    } else {
      units = _mm512_mask_sub_epi16(units, _mm512_movepi16_mask(bits), splat(0), units);
    }
  }
};

// Each mask bit represents one half of a packed input. Collapse both
// positions before accumulating the set of exceptional rows.
inline uint32_t factor_rows(__mmask32 mask) { return _pext_u32(mask | (mask >> 1), 0x55555555u); }

inline __m512i unpack_half(__m512i pair, int h) {
  return _mm512_srai_epi32(h ? pair : _mm512_slli_epi32(pair, 16), 16);
}

// Decode one stage of A (Step = 2 for gfx11, Step = 4 for gfx12) and classify
// nonfinite A rows into NaN vs Inf.
template <bool Bf16, bool Rdna3>
inline void decode_a_stage(int step, uint32_t instruction_flags, const uint32_t *const (&a)[8],
                           StageLeft<Rdna3> (&left)[Rdna3 ? 2 : 4], uint32_t &a_nan_rows,
                           uint32_t &a_inf_rows) {
  using namespace exact_dot;
  constexpr int Step = Rdna3 ? 2 : 4;
  constexpr int Infinity = Bf16 ? 0x7f80 : 0x7c00;
  const __m512i neg_a =
      splat(int((instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_LO_A ? 0x8000u : 0) |
                (instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_HI_A ? 0x80000000u : 0)));
  __m512i amax = splat(0);
  __m512i a_mags[Step / 2];

  RJ_ARITH_UNROLL(2)
  for (int p = 0; p < Step / 2; ++p) {
    int pair = step / 2 + p;
    WmmaFactorPair<Bf16, Rdna3> af(bit_xor(load<__m512i>(a[pair]), neg_a));
    RJ_ARITH_UNROLL(2)
    for (int h = 0; h < 2; ++h) {
      int j = 2 * p + h;
      _mm512_store_si512(left[j].units, unpack_half(af.units, h));
      _mm512_store_si512(left[j].grid, unpack_half(af.grid, h));
      if constexpr (Rdna3) {
        _mm512_store_si512(left[j].sign, unpack_half(af.sign, h));
      }
    }
    a_mags[p] = af.magnitude;
    amax = _mm512_max_epi16(amax, af.magnitude);
  }
  const auto infinity = _mm512_set1_epi16(Infinity);
  const auto stage_a_special = _mm512_cmpge_epi16_mask(amax, infinity);
  if (stage_a_special) [[unlikely]] {
    uint32_t stage_nan = _mm512_cmpgt_epi16_mask(amax, infinity);
    uint32_t stage_inf = 0;
    RJ_ARITH_UNROLL(2)
    for (int p = 0; p < Step / 2; ++p) {
      stage_inf |= _mm512_cmpeq_epi16_mask(a_mags[p], infinity);
    }
    a_nan_rows |= factor_rows(stage_nan);
    a_inf_rows |= factor_rows(stage_inf);
    // Zero nonfinite A rows so they do not trigger spurious overflow in any_bad.
    for (uint32_t m = factor_rows(stage_a_special); m; m &= m - 1) {
      int r = __builtin_ctz(m);
      RJ_ARITH_UNROLL(4)
      for (int j = 0; j < Step; ++j) {
        left[j].units[r] = 0;
        left[j].grid[r] = gfx12_dot_detail::kEmptyExponent;
      }
    }
  }
}

// Decode one stage of B for one factor group.
template <bool Bf16, bool Rdna3, bool Packed>
inline void decode_b_stage(int step, uint32_t instruction_flags, const uint32_t *const (&b)[8],
                           __m512i (&b_units)[Rdna3 ? 2 : 4], __m512i (&b_grid)[Rdna3 ? 2 : 4],
                           __m512i (&b_sign)[Rdna3 ? 2 : 1], uint32_t &b_special) {
  using namespace exact_dot;
  constexpr int Step = Rdna3 ? 2 : 4;
  constexpr int Infinity = Bf16 ? 0x7f80 : 0x7c00;
  const __m512i neg_b =
      splat(int((instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_LO_B ? 0x8000u : 0) |
                (instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_HI_B ? 0x80000000u : 0)));
  __m512i bmax = splat(0);

  RJ_ARITH_UNROLL(2)
  for (int p = 0; p < Step / 2; ++p) {
    int pair = step / 2 + p;
    WmmaFactorPair<Bf16, Rdna3> bf(bit_xor(load<__m512i>(b[pair]), neg_b),
                                   kWmmaGridBias<Bf16, Packed>);
    RJ_ARITH_UNROLL(2)
    for (int h = 0; h < 2; ++h) {
      int j = 2 * p + h;
      b_units[j] = unpack_half(bf.units, h);
      b_grid[j] = unpack_half(bf.grid, h);
      if constexpr (Rdna3) {
        b_sign[j] = unpack_half(bf.sign, h);
      }
    }
    bmax = _mm512_max_epi16(bmax, bf.magnitude);
  }
  b_special |= _mm512_cmpge_epi16_mask(bmax, _mm512_set1_epi16(Infinity));
}

// Finish trailing zero rows of A and return the number of rows left to process.
// With only zero products, each gfx12 FP32 DOT4 preserves C, including
// subnormals. Negative zero becomes positive and signaling NaNs are quieted.
// NaN and infinite factors still need ordinary exceptional-product handling.
template <bool Bf16>
inline int finish_empty_rows(__m512i (&acc)[16], const __m512i (&c_init)[16],
                             const uint32_t *const (&a)[8], const uint32_t *const (&b)[8]) {
  using namespace exact_dot;
  // A slice supplies two factors of each A row. Common dense tiles
  // establish that every row is active on the first pair.
  __m512i bits = load<__m512i>(a[0]);
  const __m512i magnitude_mask = splat(0x7fff7fff);
  if (_mm512_test_epi32_mask(bits, magnitude_mask) == 0xffffu) {
    return 16;
  }
  for (int pair = 1; pair < 8; ++pair) {
    bits = bit_or(bits, load<__m512i>(a[pair]));
  }
  const uint32_t rows = _mm512_test_epi32_mask(bits, magnitude_mask);
  const int count = rocjitsu::arith::bit_width(rows);
  // An empty A would bypass decode_b_stage. Check for a nonfinite B and
  // fall back to the full tile to resolve any exceptional products.
  if (count == 0) {
    __m512i max_magnitude = splat(0);
    for (int pair = 0; pair < 8; ++pair) {
      __m512i magnitude = bit_and(load<__m512i>(b[pair]), magnitude_mask);
      max_magnitude = _mm512_max_epi16(max_magnitude, magnitude);
    }
    if (_mm512_cmpge_epi16_mask(max_magnitude, _mm512_set1_epi16(Bf16 ? 0x7f80 : 0x7c00))) {
      return 16;
    }
  }
  // For partial tiles, decode_b_stage still sees every B column and a
  // nonfinite B invokes repair_rows for the whole tile.
  for (int row = count; row < 16; ++row) {
    const __m512i c = c_init[row];
    const __m512i mag = bit_and(c, splat(0x7fffffff));
    const __mmask16 nan = _mm512_cmpgt_epi32_mask(mag, splat(0x7f800000));
    const __m512i value = _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(mag, mag), c);
    acc[row] = _mm512_mask_or_epi32(value, nan, c, splat(int(gfx12_dot_detail::kQuietNanBit)));
  }
  return count;
}

// Accumulate independent rows per stage. Keep the ordinary row loop free
// of exceptional-value branches and calls.
template <bool Bf16, bool Rdna3, bool Packed, int Groups>
void accumulate_tile(uint32_t instruction_flags, bool saturate, __m512i (&acc)[16],
                     const __m512i (&c_init)[16], const uint32_t *const (&a)[8],
                     const uint32_t *const (&b)[Groups][8]) {
  using namespace exact_dot;
  constexpr int Step = Rdna3 ? 2 : 4;
  constexpr int GroupRows = 16 / Groups;
  constexpr bool Half = Packed && !Bf16;
  constexpr int Nearest = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
  constexpr int Sign = int(0x80000000u);

  uint32_t c_special_rows = 0;
  __mmask16 c_special_mask[16];

  if constexpr (!Half) {
    constexpr int CFrac = Packed ? 7 : 23;
    constexpr int CInf = Packed ? 0x7f80 : 0x7f800000;
    constexpr int CQuiet = Packed ? 0x0040 : int(gfx12_dot_detail::kQuietNanBit);
    const int FactorNan = Packed ? int(packed16::special<Bf16>(gfx12_dot_detail::kFactorNan))
                                 : int(gfx12_dot_detail::kFactorNan);
    constexpr int FracMaskShl3 = Packed ? (0x7f0000 << 3) : (0x7fffff << 3);
    __m512i c_val[16], c_grid[16], c_sign[Rdna3 ? 16 : 1];

    int rows = 16;
    if constexpr (!Rdna3 && !Packed) {
      rows = finish_empty_rows<Bf16>(acc, c_init, a, b[0]);
      if (rows == 0) {
        return;
      }
    }
    for (int row = 0; row < rows; ++row) {
      __m512i ext = wmma_extend<Packed>(c_init[row]);
      __m512i ce = bit_and(shift_right(ext, CFrac), splat(255));
      __mmask16 cspec = _mm512_cmpeq_epi32_mask(ce, splat(255));
      if (cspec) [[unlikely]] {
        c_special_mask[row] = cspec;
        c_special_rows |= 1u << row;
        // Nonfinite accumulators are resolved after the integer stages.
        // Substitute a positive zero in those lanes until then.
        ext = _mm512_maskz_mov_epi32(~cspec, ext);
        ce = _mm512_maskz_mov_epi32(~cspec, ce);
      }
      __m512i cf = bit_and(ext, splat((1 << CFrac) - 1));
      __mmask16 normal = _mm512_test_epi32_mask(ce, ce);
      __m512i cm = _mm512_mask_or_epi32(Rdna3 ? splat(0) : cf, normal, cf, splat(1 << CFrac));
      __m512i cv = shift_left(cm, 26 - CFrac);
      __m512i cg = add(maximum(ce, splat(1)), splat(-153));
      if constexpr (Rdna3) {
        c_val[row] = cv;
        c_grid[row] = _mm512_mask_mov_epi32(splat(gfx12_dot_detail::kEmptyExponent), normal, cg);
        c_sign[row] = _mm512_srai_epi32(ext, 31);
      } else {
        c_val[row] = _mm512_mask_sub_epi32(cv, _mm512_movepi32_mask(ext), splat(0), cv);
        c_grid[row] = cg;
      }
    }

    uint32_t a_nan_rows = 0, a_inf_rows = 0, b_special[Groups] = {};
    __mmask16 any_bad = 0;

    for (int step = 0; step < 16 - Step; step += Step) {
      StageLeft<Rdna3> left[Step];
      decode_a_stage<Bf16, Rdna3>(step, instruction_flags, a, left, a_nan_rows, a_inf_rows);
      const int limit = Rdna3 ? GroupRows : rows;
      for (int group = 0; group < Groups; ++group) {
        __m512i b_units[Step], b_grid[Step], b_sign[Rdna3 ? Step : 1];
        decode_b_stage<Bf16, Rdna3, Packed>(step, instruction_flags, b[group], b_units, b_grid,
                                            b_sign, b_special[group]);
        for (int i = 0; i < limit; ++i) {
          int row = Rdna3 ? i * Groups + group : i;
          __m512i total, grid;
          if constexpr (Rdna3) {
            __m512i g0 = add(splat(left[0].grid[row]), b_grid[0]);
            __m512i v0 = mul(splat(left[0].units[row]), b_units[0]);
            __m512i g1 = add(splat(left[1].grid[row]), b_grid[1]);
            __m512i v1 = mul(splat(left[1].units[row]), b_units[1]);
            __m512i cg = c_grid[row];
            __m512i cs = c_sign[row];
            grid = maximum(maximum(g0, g1), cg);
            total = shift_right(c_val[row], sub(grid, cg));
            __m512i m0 = shift_right(v0, sub(grid, g0));
            __m512i ps0 = bit_xor(splat(left[0].sign[row]), b_sign[0]);
            total = add(total, _mm512_ternarylogic_epi32(m0, ps0, cs, 0x96));
            __m512i m1 = shift_right(v1, sub(grid, g1));
            __m512i ps1 = bit_xor(splat(left[1].sign[row]), b_sign[1]);
            total = add(total, _mm512_ternarylogic_epi32(m1, ps1, cs, 0x96));

            __m512i rounded = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(total, Nearest));
            __m512i exp = bit_and(shift_right(rounded, 23), splat(255));
            __m512i ce = add(exp, grid);
            __mmask16 nz = _mm512_test_epi32_mask(total, total);
            __mmask16 keep = _mm512_mask_cmpgt_epi32_mask(nz, ce, splat(0));
            any_bad |= _mm512_mask_cmpge_epi32_mask(keep, ce, splat(255));
            __m512i r3 = shift_left(rounded, 3);
            c_val[row] = _mm512_maskz_ternarylogic_epi32(keep, r3, splat(FracMaskShl3),
                                                         splat(1 << 26), 0xea);
            c_grid[row] = _mm512_mask_add_epi32(splat(gfx12_dot_detail::kEmptyExponent), keep, ce,
                                                splat(-153));
            c_sign[row] = _mm512_maskz_srai_epi32(keep, bit_xor(total, cs), 31);
          } else {
            __m512i g0 = add(splat(left[0].grid[row]), b_grid[0]);
            __m512i v0 = mul(splat(left[0].units[row]), b_units[0]);
            __m512i g1 = add(splat(left[1].grid[row]), b_grid[1]);
            __m512i v1 = mul(splat(left[1].units[row]), b_units[1]);
            __m512i pg0 = maximum(g0, g1);
            __m512i p0 =
                add(_mm512_srav_epi32(v0, sub(pg0, g0)), _mm512_srav_epi32(v1, sub(pg0, g1)));

            __m512i g2 = add(splat(left[2].grid[row]), b_grid[2]);
            __m512i v2 = mul(splat(left[2].units[row]), b_units[2]);
            __m512i g3 = add(splat(left[3].grid[row]), b_grid[3]);
            __m512i v3 = mul(splat(left[3].units[row]), b_units[3]);
            __m512i pg1 = maximum(g2, g3);
            __m512i p1 =
                add(_mm512_srav_epi32(v2, sub(pg1, g2)), _mm512_srav_epi32(v3, sub(pg1, g3)));

            __m512i cg = c_grid[row];
            grid = maximum(maximum(pg0, pg1), cg);
            __m512i cshift = sub(grid, cg);
            total = _mm512_maskz_srav_epi32(_mm512_cmplt_epi32_mask(cshift, splat(27)), c_val[row],
                                            cshift);
            total = add(total, _mm512_srav_epi32(p0, sub(grid, pg0)));
            total = add(total, _mm512_srav_epi32(p1, sub(grid, pg1)));

            __m512i rounded = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(total, Nearest));
            __m512i exp = bit_and(shift_right(rounded, 23), splat(255));
            __m512i ce = add(exp, grid);
            __mmask16 nz = _mm512_test_epi32_mask(total, total);
            any_bad |= _mm512_mask_cmpge_epu32_mask(nz, sub(ce, splat(1)), splat(254));
            __m512i r3 = shift_left(rounded, 3);
            __m512i cv =
                _mm512_maskz_ternarylogic_epi32(nz, r3, splat(FracMaskShl3), splat(1 << 26), 0xea);
            c_val[row] = _mm512_mask_sub_epi32(cv, _mm512_movepi32_mask(total), splat(0), cv);
            c_grid[row] = _mm512_mask_add_epi32(splat(-152), nz, ce, splat(-153));
          }
        }
      }
    }

    // Final stage: pack branchlessly into FP32 or Packed BF16.
    {
      StageLeft<Rdna3> left[Step];
      decode_a_stage<Bf16, Rdna3>(16 - Step, instruction_flags, a, left, a_nan_rows, a_inf_rows);
      const int limit = Rdna3 ? GroupRows : rows;
      for (int group = 0; group < Groups; ++group) {
        __m512i b_units[Step], b_grid[Step], b_sign[Rdna3 ? Step : 1];
        decode_b_stage<Bf16, Rdna3, Packed>(16 - Step, instruction_flags, b[group], b_units, b_grid,
                                            b_sign, b_special[group]);
        for (int i = 0; i < limit; ++i) {
          int row = Rdna3 ? i * Groups + group : i;
          __m512i total, grid;
          if constexpr (Rdna3) {
            __m512i g0 = add(splat(left[0].grid[row]), b_grid[0]);
            __m512i v0 = mul(splat(left[0].units[row]), b_units[0]);
            __m512i g1 = add(splat(left[1].grid[row]), b_grid[1]);
            __m512i v1 = mul(splat(left[1].units[row]), b_units[1]);
            __m512i cg = c_grid[row];
            __m512i cs = c_sign[row];
            grid = maximum(maximum(g0, g1), cg);
            total = shift_right(c_val[row], sub(grid, cg));
            __m512i m0 = shift_right(v0, sub(grid, g0));
            __m512i ps0 = bit_xor(splat(left[0].sign[row]), b_sign[0]);
            total = add(total, _mm512_ternarylogic_epi32(m0, ps0, cs, 0x96));
            __m512i m1 = shift_right(v1, sub(grid, g1));
            __m512i ps1 = bit_xor(splat(left[1].sign[row]), b_sign[1]);
            total = add(total, _mm512_ternarylogic_epi32(m1, ps1, cs, 0x96));

            __m512i rounded = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(total, Nearest));
            __m512i mag = bit_and(rounded, splat(0x7fffffff));
            __m512i exp = add(shift_right(mag, 23), grid);
            __m512i bits = _mm512_min_epu32(add(mag, shift_left(grid, 23)), splat(0x7f800000));
            __mmask16 keep =
                _mm512_mask_cmpgt_epi32_mask(_mm512_test_epi32_mask(total, total), exp, splat(0));
            bits = _mm512_maskz_ternarylogic_epi32(keep, bits, bit_xor(rounded, cs), splat(Sign),
                                                   0xf8);
            if constexpr (Packed) {
              bits = shift_right(bits, 16);
            }
            acc[row] = bits;
          } else {
            __m512i g0 = add(splat(left[0].grid[row]), b_grid[0]);
            __m512i v0 = mul(splat(left[0].units[row]), b_units[0]);
            __m512i g1 = add(splat(left[1].grid[row]), b_grid[1]);
            __m512i v1 = mul(splat(left[1].units[row]), b_units[1]);
            __m512i pg0 = maximum(g0, g1);
            __m512i p0 =
                add(_mm512_srav_epi32(v0, sub(pg0, g0)), _mm512_srav_epi32(v1, sub(pg0, g1)));

            __m512i g2 = add(splat(left[2].grid[row]), b_grid[2]);
            __m512i v2 = mul(splat(left[2].units[row]), b_units[2]);
            __m512i g3 = add(splat(left[3].grid[row]), b_grid[3]);
            __m512i v3 = mul(splat(left[3].units[row]), b_units[3]);
            __m512i pg1 = maximum(g2, g3);
            __m512i p1 =
                add(_mm512_srav_epi32(v2, sub(pg1, g2)), _mm512_srav_epi32(v3, sub(pg1, g3)));

            __m512i cg = c_grid[row];
            grid = maximum(maximum(pg0, pg1), cg);
            __m512i cshift = sub(grid, cg);
            total = _mm512_maskz_srav_epi32(_mm512_cmplt_epi32_mask(cshift, splat(27)), c_val[row],
                                            cshift);
            total = add(total, _mm512_srav_epi32(p0, sub(grid, pg0)));
            total = add(total, _mm512_srav_epi32(p1, sub(grid, pg1)));

            __m512i rounded = _mm512_castps_si512(_mm512_cvt_roundepi32_ps(total, Nearest));
            __m512i mag = bit_and(rounded, splat(0x7fffffff));
            __m512i exp = add(shift_right(mag, 23), grid);
            __mmask16 keep = _mm512_test_epi32_mask(total, total);
            any_bad |= _mm512_mask_cmple_epi32_mask(keep, exp, splat(0));
            __m512i bits = _mm512_min_epu32(add(mag, shift_left(grid, 23)), splat(0x7f800000));
            bits = _mm512_maskz_ternarylogic_epi32(keep, bits, rounded, splat(Sign), 0xf8);
            if constexpr (Packed) {
              bits = shift_right(bits, 16);
            }
            acc[row] = bits;
          }
        }
      }
    }

    uint32_t b_special_rows = 0;
    for (int group = 0; group < Groups; ++group) {
      if (b_special[group]) {
        b_special_rows |= wmma_group_row_mask<Groups>(group);
      }
    }
    if (b_special_rows || a_inf_rows || any_bad) [[unlikely]] {
      uint32_t repair_mask =
          any_bad ? 0xffffu : (b_special_rows | a_inf_rows | a_nan_rows | c_special_rows);
      repair_rows<Bf16, Rdna3, Packed, Groups>(repair_mask, instruction_flags, saturate, acc,
                                               c_init, a, b);
      if constexpr (Packed) {
        for (uint32_t m = repair_mask; m; m &= m - 1) {
          int row = __builtin_ctz(m);
          acc[row] = bit_and(acc[row], splat(0xffff));
        }
      }
    } else if (c_special_rows | a_nan_rows) [[unlikely]] {
      for (uint32_t m = c_special_rows; m; m &= m - 1) {
        int row = __builtin_ctz(m);
        __m512i cv = c_init[row];
        __mmask16 cnan =
            _mm512_cmpgt_epi32_mask(bit_and(cv, splat(Packed ? 0x7fff : 0x7fffffff)), splat(CInf));
        __m512i resolved = _mm512_mask_or_epi32(cv, cnan, cv, splat(CQuiet));
        acc[row] = _mm512_mask_mov_epi32(acc[row], c_special_mask[row], resolved);
      }
      for (uint32_t m = a_nan_rows; m; m &= m - 1) {
        acc[__builtin_ctz(m)] = splat(FactorNan);
      }
    }
  } else {
    // Packed FP16: branchless 16-row stages using fast SAE VCVTPS2PH rounding.
    constexpr int CInf = 0x7c00, CQuiet = 0x0200;
    const int FactorNan = int(packed16::special<false>(gfx12_dot_detail::kFactorNan));
    for (int row = 0; row < 16; ++row) {
      __m512i ext = wmma_extend<true>(c_init[row]);
      __m512i ce = bit_and(shift_right(ext, 10), splat(31));
      __mmask16 cspec = _mm512_cmpeq_epi32_mask(ce, splat(31));
      c_special_mask[row] = cspec;
      if (cspec) [[unlikely]] {
        c_special_rows |= 1u << row;
      }
      acc[row] = _mm512_maskz_mov_epi32(__mmask16(~cspec), ext);
    }
    uint32_t a_nan_rows = 0, a_inf_rows = 0, b_special[Groups] = {};
    __mmask16 any_bad = 0;
    for (int step = 0; step < 16; step += Step) {
      StageLeft<Rdna3> left[Step];
      decode_a_stage<false, Rdna3>(step, instruction_flags, a, left, a_nan_rows, a_inf_rows);
      for (int group = 0; group < Groups; ++group) {
        __m512i b_units[Step], b_grid[Step], b_sign[Rdna3 ? Step : 1];
        decode_b_stage<false, Rdna3, true>(step, instruction_flags, b[group], b_units, b_grid,
                                           b_sign, b_special[group]);
        for (int i = 0; i < GroupRows; ++i) {
          int row = Rdna3 ? i * Groups + group : i;
          __m512i cur = acc[row];
          __m512i ce = bit_and(shift_right(cur, 10), splat(31));
          any_bad |= _mm512_cmpeq_epi32_mask(ce, splat(31));
          __m512i cf = bit_and(cur, splat(1023));
          __mmask16 normal = _mm512_test_epi32_mask(cur, splat(31 << 10));
          __m512i cm = _mm512_mask_or_epi32(cf, normal, cf, splat(1024));
          __m512i cv = shift_left(cm, 16);
          __m512i cg = add(maximum(ce, splat(1)), splat(127 - 15 - 26));
          __m512i total, grid, frame;
          if constexpr (Rdna3) {
            frame = signed_shift_right(cur, 31);
            __m512i g0 = add(splat(left[0].grid[row]), b_grid[0]);
            __m512i v0 = mul(splat(left[0].units[row]), b_units[0]);
            __m512i g1 = add(splat(left[1].grid[row]), b_grid[1]);
            __m512i v1 = mul(splat(left[1].units[row]), b_units[1]);
            grid = maximum(maximum(g0, g1), cg);
            total = shift_right(cv, sub(grid, cg));
            __m512i m0 = shift_right(v0, sub(grid, g0));
            __m512i ps0 = bit_xor(splat(left[0].sign[row]), b_sign[0]);
            total = add(total, _mm512_ternarylogic_epi32(m0, ps0, frame, 0x96));
            __m512i m1 = shift_right(v1, sub(grid, g1));
            __m512i ps1 = bit_xor(splat(left[1].sign[row]), b_sign[1]);
            total = add(total, _mm512_ternarylogic_epi32(m1, ps1, frame, 0x96));
          } else {
            frame = splat(0);
            __m512i g0 = add(splat(left[0].grid[row]), b_grid[0]);
            __m512i v0 = mul(splat(left[0].units[row]), b_units[0]);
            __m512i g1 = add(splat(left[1].grid[row]), b_grid[1]);
            __m512i v1 = mul(splat(left[1].units[row]), b_units[1]);
            __m512i pg0 = maximum(g0, g1);
            __m512i p0 =
                add(_mm512_srav_epi32(v0, sub(pg0, g0)), _mm512_srav_epi32(v1, sub(pg0, g1)));
            __m512i g2 = add(splat(left[2].grid[row]), b_grid[2]);
            __m512i v2 = mul(splat(left[2].units[row]), b_units[2]);
            __m512i g3 = add(splat(left[3].grid[row]), b_grid[3]);
            __m512i v3 = mul(splat(left[3].units[row]), b_units[3]);
            __m512i pg1 = maximum(g2, g3);
            __m512i p1 =
                add(_mm512_srav_epi32(v2, sub(pg1, g2)), _mm512_srav_epi32(v3, sub(pg1, g3)));
            grid = maximum(maximum(pg0, pg1), cg);
            __m512i cshift = sub(grid, cg);
            __m512i sc = _mm512_mask_sub_epi32(cv, _mm512_movepi32_mask(cur), splat(0), cv);
            total = _mm512_maskz_srav_epi32(_mm512_cmplt_epi32_mask(cshift, splat(27)), sc, cshift);
            total = add(total, _mm512_srav_epi32(p0, sub(grid, pg0)));
            total = add(total, _mm512_srav_epi32(p1, sub(grid, pg1)));
          }
          acc[row] = wmma_pack<false, Rdna3, true>(total, grid, frame, saturate);
        }
      }
    }
    uint32_t b_special_rows = 0;
    for (int group = 0; group < Groups; ++group) {
      if (b_special[group]) {
        b_special_rows |= wmma_group_row_mask<Groups>(group);
      }
    }
    if (b_special_rows || a_inf_rows || any_bad) [[unlikely]] {
      uint32_t repair_mask =
          any_bad ? 0xffffu : (b_special_rows | a_inf_rows | a_nan_rows | c_special_rows);
      repair_rows<false, Rdna3, true, Groups>(repair_mask, instruction_flags, saturate, acc, c_init,
                                              a, b);
    } else if (c_special_rows | a_nan_rows) [[unlikely]] {
      for (uint32_t m = c_special_rows; m; m &= m - 1) {
        int row = __builtin_ctz(m);
        __m512i cv = c_init[row];
        __mmask16 cnan = _mm512_cmpgt_epi32_mask(bit_and(cv, splat(0x7fff)), splat(CInf));
        __m512i resolved = _mm512_mask_or_epi32(cv, cnan, cv, splat(CQuiet));
        acc[row] = _mm512_mask_mov_epi32(acc[row], c_special_mask[row], resolved);
      }
      for (uint32_t m = a_nan_rows; m; m &= m - 1) {
        acc[__builtin_ctz(m)] = splat(FactorNan);
      }
    }
    for (int row = 0; row < 16; ++row) {
      acc[row] = bit_and(acc[row], splat(0xffff));
    }
  }
}

} // namespace RJ_ARITH_IMPL_NAMESPACE::wmma_v4

// Compute bit-exact A*B+C with validated controls. D may alias any input.
// gfx11 packed results preserve the unselected half of each destination.
template <bool Bf16, int Lanes, bool Rdna3, bool Packed>
void wmma_exact_x86_64_v4(uint32_t instruction_flags, bool saturate, uint32_t *const *d,
                          const uint32_t *const *a, const uint32_t *const *b,
                          const uint32_t *const *c) {
  using namespace exact_dot;
  using namespace wmma_v4;
  constexpr int Registers = 256 / Lanes,
                DestinationRegisters = Packed && !Rdna3 ? Registers / 2 : Registers;
  const int high = instruction_flags & RJ_INTERNAL_ARITH_WMMA_HIGH_C_D ? 16 : 0;
  auto layout = [](int row, int &reg, int &lane) {
    reg = Rdna3 ? row / (Lanes / 16) : row % Registers;
    lane = Rdna3 ? 16 * (row % (Lanes / 16))
                 : 16 * (row / 8) + (Lanes == 64 ? 32 * ((row / 4) % 2) : 0);
  };
  __m512i c_init[16], acc[16];
  __m512i preserved[Rdna3 && Packed ? 16 : 1];
  for (int row = 0; row < 16; ++row) {
    int reg, lane;
    layout(row, reg, lane);
    int dest_reg = Packed && !Rdna3 ? reg / 2 : reg;
    auto v = load<__m512i>(c[dest_reg] + lane);
    if constexpr (Rdna3 && Packed) {
      __m512i old = load<__m512i>(d[dest_reg] + lane);
      preserved[row] = andnot(splat(int(0xffffu << high)), old);
    }
    if constexpr (Packed) {
      int shift = Rdna3 ? high : 16 * (reg % 2);
      v = bit_and(shift_right(v, splat(shift)), splat(0xffff));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_WMMA_ABS_C) {
      v = bit_and(v, splat(Packed ? 0x7fff : 0x7fffffff));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_WMMA_NEG_C) {
      v = bit_xor(v, splat(Packed ? 0x8000 : int(0x80000000U)));
    }
    c_init[row] = v;
  }
  constexpr int FactorGroups = wmma_groups<Lanes, Rdna3>();
  alignas(64) uint32_t a_staged[Rdna3 ? 8 : 1][16];
  const uint32_t *left[8], *right[FactorGroups][8];
  for (int pair = 0; pair < 8; ++pair) {
    if constexpr (Rdna3) {
      // Blend each row's A word from its own sixteen-lane factor group.
      __m512i aw = load<__m512i>(a[pair]);
      if constexpr (Lanes == 32) {
        aw = _mm512_mask_loadu_epi32(aw, 0xaaaa, a[pair] + 16);
      } else {
        aw = _mm512_mask_loadu_epi32(aw, 0x2222, a[pair] + 16);
        aw = _mm512_mask_loadu_epi32(aw, 0x4444, a[pair] + 32);
        aw = _mm512_mask_loadu_epi32(aw, 0x8888, a[pair] + 48);
      }
      _mm512_store_si512(a_staged[pair], aw);
      left[pair] = a_staged[pair];
      for (int group = 0; group < FactorGroups; ++group) {
        right[group][pair] = b[pair] + 16 * group;
      }
    } else {
      int k = Lanes == 32 ? wmma_gfx12_w32_k(2 * pair) : 2 * pair;
      int reg = (k % Registers) / 2;
      int lane = 16 * (k / Registers);
      left[pair] = a[reg] + lane;
      right[0][pair] = b[reg] + lane;
    }
  }
  accumulate_tile<Bf16, Rdna3, Packed, FactorGroups>(instruction_flags, saturate, acc, c_init, left,
                                                     right);

  // All inputs and preserved halves have been read; write destinations in
  // ascending register order so the last store wins if D pointers alias.
  if constexpr (Packed && !Rdna3) {
    constexpr int Groups = Lanes / 16;
    for (int dest_reg = 0; dest_reg < DestinationRegisters; ++dest_reg) {
      for (int g = 0; g < Groups; ++g) {
        int base_row = 2 * dest_reg + (Lanes == 64 ? 8 * (g & 1) + 4 * (g >> 1) : 8 * g);
        __m512i packed = bit_or(acc[base_row], shift_left(acc[base_row + 1], 16));
        store(d[dest_reg] + 16 * g, packed);
      }
    }
  } else {
    constexpr int Groups = Lanes / 16;
    for (int reg = 0; reg < DestinationRegisters; ++reg) {
      for (int g = 0; g < Groups; ++g) {
        int row =
            Rdna3 ? reg * Groups + g : reg + (Lanes == 64 ? 8 * (g & 1) + 4 * (g >> 1) : 8 * g);
        __m512i v = acc[row];
        if constexpr (Rdna3 && Packed) {
          v = bit_or(shift_left(v, splat(high)), preserved[row]);
        }
        store(d[reg] + 16 * g, v);
      }
    }
  }
}

template void wmma_exact_x86_64_v4<false, 32, false, false>(uint32_t, bool, uint32_t *const *,
                                                            const uint32_t *const *,
                                                            const uint32_t *const *,
                                                            const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 32, false, true>(uint32_t, bool, uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 32, true, false>(uint32_t, bool, uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 32, true, true>(uint32_t, bool, uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 64, false, false>(uint32_t, bool, uint32_t *const *,
                                                            const uint32_t *const *,
                                                            const uint32_t *const *,
                                                            const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 64, false, true>(uint32_t, bool, uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 64, true, false>(uint32_t, bool, uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *);
template void wmma_exact_x86_64_v4<false, 64, true, true>(uint32_t, bool, uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 32, false, false>(uint32_t, bool, uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 32, false, true>(uint32_t, bool, uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 32, true, false>(uint32_t, bool, uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 32, true, true>(uint32_t, bool, uint32_t *const *,
                                                         const uint32_t *const *,
                                                         const uint32_t *const *,
                                                         const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 64, false, false>(uint32_t, bool, uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *,
                                                           const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 64, false, true>(uint32_t, bool, uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 64, true, false>(uint32_t, bool, uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *,
                                                          const uint32_t *const *);
template void wmma_exact_x86_64_v4<true, 64, true, true>(uint32_t, bool, uint32_t *const *,
                                                         const uint32_t *const *,
                                                         const uint32_t *const *,
                                                         const uint32_t *const *);

} // namespace rocjitsu::arith
