// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 BF16 (vdpbf16ps) pair-dot backends for loose gfx1250 BF16, FP8/BF8, and mixed f8f6f4
// WMMA. Decode K-pairs once, then accumulate with native dot products.
#include "common/compiler.h"
#include "common/x86_64/bf16_broadcast.h"
#include "mfma/mixed_formats.h"
#include "rj_arith/detail/rj_arith_mfma.h"
#include "wmma/gfx1250_backends.h"
#include "wmma/x86_64/gfx1250_accumulator.h"
#include "wmma/x86_64/gfx1250_fp8_decode.h"
#include "wmma/x86_64/gfx1250_mixed_fast.h"
#include <immintrin.h>
#include <limits.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {
using namespace RJ_ARITH_IMPL_NAMESPACE;

// Duplicate each byte to put its sign in bit 15 while arranging even K in the high half
// of each dword. VPSHUFB applies these selectors independently in each 128-bit lane.
template <int K, bool Bf8>
void decode_fp8_pairs(const uint32_t *const *input, uint32_t out[K / 2][16]) {
  const __m512i low =
      _mm512_broadcast_i32x4(_mm_setr_epi8(1, 1, 0, 0, 5, 5, 4, 4, 9, 9, 8, 8, 13, 13, 12, 12));
  const __m512i high = _mm512_add_epi8(low, _mm512_set1_epi8(2));
  for (int reg = 0; reg < K / 8; ++reg) {
    for (int hw = 0; hw < 2; ++hw) {
      const __m512i words = _mm512_loadu_si512(input[reg] + 16 * hw);
      const int p = 16 * (reg / 4) + 8 * hw + 2 * (reg % 4);
      _mm512_store_si512(out[p], gfx1250_lookup_fp8_bf16<Bf8>(_mm512_shuffle_epi8(words, low)));
      _mm512_store_si512(out[p + 1],
                         gfx1250_lookup_fp8_bf16<Bf8>(_mm512_shuffle_epi8(words, high)));
    }
  }
}

// Decode a 16-row gfx1250 f8f6f4 operand directly to K-paired BF16 (high half = even K, low half =
// odd K so VDPBF16PS preserves guest K order without extra rotations).
void gfx1250_mixed_decode_bf16_16(const uint32_t *const *input, int format, bool interleave_four,
                                  uint32_t out[64][16]) {
  if (format == RJ_INTERNAL_ARITH_MATRIX_FORMAT_FP8) {
    return decode_fp8_pairs<128, false>(input, out);
  }
  if (format == RJ_INTERNAL_ARITH_MATRIX_FORMAT_BF8) {
    return decode_fp8_pairs<128, true>(input, out);
  }

  if (format == RJ_INTERNAL_ARITH_MATRIX_FORMAT_FP4) {
    struct Fp4Bf16 {
      uint16_t bits[32]{};
      constexpr Fp4Bf16() {
        for (int i = 0; i < 16; ++i) {
          bits[i] = bits[i + 16] = uint16_t(
              bit_cast<uint32_t>(matrix_decode_subbyte(i, RJ_INTERNAL_ARITH_MATRIX_FORMAT_FP4)) >>
              16);
        }
      }
    };
    alignas(64) static constexpr Fp4Bf16 table;
    const __m512i lut = _mm512_load_si512(table.bits);
    // Duplicate each packed halfword. The two copies supply odd and even nibbles in
    // VDPBF16PS order. Repeating the LUT makes VPERMW insensitive to index bit 4.
    const __m512i low =
        _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13));
    const __m512i high = _mm512_add_epi8(low, _mm512_set1_epi8(2));
    const __m512i first = _mm512_set1_epi32(4);
    const __m512i second = _mm512_set1_epi32((8 << 16) | 12);
    auto decode = [&](__m512i halfwords, int p) {
      const __m512i i0 = _mm512_srlv_epi16(halfwords, first);
      const __m512i i1 = _mm512_srlv_epi16(halfwords, second);
      _mm512_store_si512(out[p], _mm512_permutexvar_epi16(i0, lut));
      _mm512_store_si512(out[p + 1], _mm512_permutexvar_epi16(i1, lut));
    };
    for (int reg = 0; reg < 8; ++reg) {
      for (int hw = 0; hw < 2; ++hw) {
        const __m512i w = _mm512_loadu_si512(input[reg] + 16 * hw);
        const int p0 =
            interleave_four ? 8 * reg + 2 * hw : 32 * (reg / 4) + 16 * hw + 4 * (reg % 4);
        const int p1 = interleave_four ? p0 + 4 : p0 + 2;
        decode(_mm512_shuffle_epi8(w, low), p0);
        decode(_mm512_shuffle_epi8(w, high), p1);
      }
    }
    return;
  }

  auto decode_6 = [&]<int Fmt>() {
    alignas(64) static constexpr Gfx1250Mag6Table<Fmt> table;
    const __m512i lut = _mm512_load_si512(table.bits);
    const __m512i mask_3f = _mm512_set1_epi32(0x3f);
    const __m512i mask_3f_hi = _mm512_set1_epi32(0x003f0000);
    const __m512i sign_16 = _mm512_set1_epi32(int(0x80008000U));
    auto pair6 = [&](__m512i c_even, __m512i c_odd) {
      const __m512i idx = _mm512_ternarylogic_epi32(
          _mm512_and_si512(c_odd, mask_3f), _mm512_slli_epi32(c_even, 16), mask_3f_hi, 0xf8);
      const __m512i mag = _mm512_permutexvar_epi16(idx, lut);
      const __m512i sgn = _mm512_slli_epi16(idx, 10);
      return _mm512_ternarylogic_epi32(mag, sgn, sign_16, 0xf8);
    };
    for (int hw = 0; hw < 2; ++hw) {
      const int lane = 16 * hw;
      for (int g = 0; g < 4; ++g) {
        const int vb = 3 * g;
        const __m512i w0 = _mm512_loadu_si512(input[vb] + lane);
        const __m512i w1 = _mm512_loadu_si512(input[vb + 1] + lane);
        const __m512i w2 = _mm512_loadu_si512(input[vb + 2] + lane);
        const int p0 =
            (interleave_four ? 32 * g + 4 * hw : (g / 2) * 64 + 32 * hw + (g % 2) * 16) / 2;
        const int pstride = interleave_four ? 4 : 2;
        const int p1 = p0 + pstride, p2 = p0 + 2 * pstride, p3 = p0 + 3 * pstride;
        _mm512_store_si512(out[p0 + 0], pair6(w0, _mm512_srli_epi32(w0, 6)));
        _mm512_store_si512(out[p0 + 1],
                           pair6(_mm512_srli_epi32(w0, 12), _mm512_srli_epi32(w0, 18)));
        _mm512_store_si512(out[p1 + 0], pair6(_mm512_srli_epi32(w0, 24),
                                              _mm512_or_si512(_mm512_srli_epi32(w0, 30),
                                                              _mm512_slli_epi32(w1, 2))));
        _mm512_store_si512(out[p1 + 1], pair6(_mm512_srli_epi32(w1, 4), _mm512_srli_epi32(w1, 10)));
        _mm512_store_si512(out[p2 + 0],
                           pair6(_mm512_srli_epi32(w1, 16), _mm512_srli_epi32(w1, 22)));
        _mm512_store_si512(
            out[p2 + 1], pair6(_mm512_or_si512(_mm512_srli_epi32(w1, 28), _mm512_slli_epi32(w2, 4)),
                               _mm512_srli_epi32(w2, 2)));
        _mm512_store_si512(out[p3 + 0], pair6(_mm512_srli_epi32(w2, 8), _mm512_srli_epi32(w2, 14)));
        _mm512_store_si512(out[p3 + 1],
                           pair6(_mm512_srli_epi32(w2, 20), _mm512_srli_epi32(w2, 26)));
      }
    }
  };
  if (format == RJ_INTERNAL_ARITH_MATRIX_FORMAT_FP6) {
    decode_6.template operator()<RJ_INTERNAL_ARITH_MATRIX_FORMAT_FP6>();
  } else {
    decode_6.template operator()<RJ_INTERNAL_ARITH_MATRIX_FORMAT_BF6>();
  }
}

// Reject dense tiles using the first packed word of each column. Otherwise
// check every word so that only positive zero padding is shared across columns.
template <int Registers> int single_column(const uint32_t *const *b) {
  __m512i words = _mm512_loadu_si512(b[0]);
  unsigned mask = _mm512_test_epi32_mask(words, words);
  if (mask & (mask - 1)) {
    return -1;
  }
  words = _mm512_or_si512(words, _mm512_loadu_si512(b[0] + 16));
  for (int reg = 1; reg < Registers; ++reg) {
    words = _mm512_ternarylogic_epi32(words, _mm512_loadu_si512(b[reg]),
                                      _mm512_loadu_si512(b[reg] + 16), 0xfe);
  }
  mask = _mm512_test_epi32_mask(words, words);
  if (mask & (mask - 1)) {
    return -1;
  }
  // For an empty tile any column supplies an all-zeros input.
  return __builtin_ctz(mask | (1u << 15));
}

// When C follows the dot and B has at most one active column, vectorize
// across A rows. Keep a separate dot against zero because A may be nonfinite.
[[gnu::always_inline]] inline bool
single_column_bf16_dots(const uint32_t *const *a, const uint32_t *const *b, __m512 (&acc)[16]) {
  const int col = single_column<8>(b);
  if (col < 0) {
    return false;
  }
  __m512 dot = _mm512_setzero_ps(), zero_dot = _mm512_setzero_ps();
  RJ_ARITH_UNROLL(8)
  for (int step = 0; step < 16; ++step) {
    const int reg = 4 * (step / 8) + (step % 4);
    const int lane = 16 * ((step / 4) % 2);
    const auto av = bit_cast<__m512bh>(_mm512_rol_epi32(_mm512_loadu_si512(a[reg] + lane), 16));
    const auto bv =
        bit_cast<__m512bh>(_mm512_rol_epi32(broadcast_bf16_pair(b[reg] + lane + col), 16));
    dot = _mm512_dpbf16_ps(dot, bv, av);
    zero_dot = _mm512_dpbf16_ps(zero_dot, bit_cast<__m512bh>(_mm512_setzero_si512()), av);
  }
  // Bit 4 selects the active column's dot. The low four bits select the row.
  const __m512i select = _mm512_maskz_set1_epi32(1u << col, 16);
  RJ_ARITH_UNROLL(16)
  for (int row = 0; row < 16; ++row) {
    const auto lane = _mm512_or_si512(_mm512_set1_epi32(row), select);
    acc[row] = _mm512_permutex2var_ps(zero_dot, lane, dot);
  }
  return true;
}

// SIMD lanes hold the 16 rows of a column. Interleave independent scale
// groups while preserving K order inside each group.
template <int Block>
#if defined(__clang__) && __clang_major__ <= 17
// Inlining this helper exposes a BF16 splat that crashes Clang 17's VectorCombine pass.
[[gnu::noinline]]
#endif
void column_dots(const uint32_t (*left)[16], const uint32_t *const *b, bool bf8, int col,
                 float dots[128 / Block][16]) {
  alignas(64) uint32_t right[64];
  for (int reg = 0; reg < 16; reg += 4) {
    // Four registers in each halfwave supply 32 consecutive K bytes.
    alignas(32) uint32_t bytes[8];
    for (int i = 0; i < 4; ++i) {
      bytes[i] = b[reg + i][col];
      bytes[4 + i] = b[reg + i][16 + col];
    }
    const auto w = _mm256_load_si256(reinterpret_cast<const __m256i *>(bytes));
    const auto pairs =
        bf8 ? gfx1250_fp8_to_bf16_pairs<true>(w) : gfx1250_fp8_to_bf16_pairs<false>(w);
    _mm512_store_si512(right + 4 * reg, _mm512_rol_epi32(pairs, 16));
  }
  constexpr int groups = 128 / Block;
  __m512 partial[groups]{};
  for (int k = 0; k < Block / 2; ++k) {
    RJ_ARITH_UNROLL(8)
    for (int blk = 0; blk < groups; ++blk) {
      const int p = blk * (Block / 2) + k;
      const auto av = bit_cast<__m512bh>(_mm512_load_si512(left[p]));
      const auto bv = bit_cast<__m512bh>(broadcast_bf16_pair(right + p));
      partial[blk] = _mm512_dpbf16_ps(partial[blk], bv, av);
    }
  }
  for (int blk = 0; blk < groups; ++blk) {
    _mm512_store_ps(dots[blk], partial[blk]);
  }
}
} // namespace

// Loose gfx1250 16x16x32 BF16 WMMA using native VDPBF16PS directly on packed VGPR pairs.
template <Wmma1250Form Form>
void wmma_gfx1250_half_x86_64_v4_bf16(uint64_t flags, uint64_t controls, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c) {
  static_assert(Form == Wmma1250Form::F32Bf16 || Form == Wmma1250Form::Bf16 ||
                Form == Wmma1250Form::Bf16F32);

  constexpr bool DotFirst = Form != Wmma1250Form::Bf16;

  __m512 acc[16];
  if (!DotFirst || !single_column_bf16_dots(a, b, acc)) {
    alignas(64) uint32_t left[16][16], right[16][16];
    RJ_ARITH_UNROLL(16)
    for (int step = 0; step < 16; ++step) {
      const int reg = 4 * (step / 8) + (step % 4);
      const int lane = 16 * ((step / 4) % 2);
      const __m512i aw = _mm512_loadu_si512(a[reg] + lane);
      const __m512i bw = _mm512_loadu_si512(b[reg] + lane);

      // Rotate 16-bit pairs so vdpbf16ps evaluates the low K element before the high K element.
      _mm512_store_si512(left[step], _mm512_rol_epi32(aw, 16));
      _mm512_store_si512(right[step], _mm512_rol_epi32(bw, 16));
    }

    if constexpr (DotFirst) {
      RJ_ARITH_UNROLL(16)
      for (int row = 0; row < 16; ++row) {
        acc[row] = _mm512_setzero_ps();
      }
    } else {
      gfx1250_load_acc_zmm<Form>(c, controls, acc);
    }

    for (int step = 0; step < 16; ++step) {
      const __m512bh bv = bit_cast<__m512bh>(_mm512_load_si512(right[step]));
      RJ_ARITH_UNROLL(16)
      for (int row = 0; row < 16; ++row) {
        const __m512bh av = bit_cast<__m512bh>(broadcast_bf16_pair(&left[step][row]));
        acc[row] = _mm512_dpbf16_ps(acc[row], bv, av);
      }
    }
  }

  if constexpr (DotFirst) {
    const __m512i keep =
        _mm512_set1_epi32((controls & RJ_INTERNAL_ARITH_WMMA_ABS_C) ? INT32_MAX : -1);
    const __m512i negate =
        _mm512_set1_epi32((controls & RJ_INTERNAL_ARITH_WMMA_NEG_C) ? INT32_MIN : 0);
    RJ_ARITH_UNROLL(8)
    for (int reg = 0; reg < 8; ++reg) {
      RJ_ARITH_UNROLL(2)
      for (int group = 0; group < 2; ++group) {
        const __m512i bits = _mm512_loadu_si512(c[reg] + 16 * group);
        const __m512i init_bits = _mm512_xor_si512(_mm512_and_si512(bits, keep), negate);
        acc[reg + 8 * group] = _mm512_add_ps(acc[reg + 8 * group], _mm512_castsi512_ps(init_bits));
      }
    }
  }
  gfx1250_store_acc_zmm<Form>(flags, d, acc);
}

// Loose gfx1250 OCP FP8/BF8 WMMA via 128-entry vpermi2w BF16 LUT + native VDPBF16PS.
// Every finite OCP FP8/BF8 value is exact in BF16 and every finite product is >= 2^-32,
// so finite inputs never underflow or overflow inside VDPBF16PS.
template <int K, bool Bf8A, bool Bf8B, bool Packed>
void wmma_gfx1250_fp8_x86_64_v4_bf16(uint64_t flags, uint64_t controls, uint32_t *const *d,
                                     const uint32_t *const *a, const uint32_t *const *b,
                                     const uint32_t *const *c) {
  constexpr Wmma1250Form form = Packed ? Wmma1250Form::F16 : Wmma1250Form::F32F16;
  // Decode A/B first while all 32 ZMMs are available for the vpermi2w LUT tables.
  alignas(64) uint32_t left[K / 2][16], right[K / 2][16];
  decode_fp8_pairs<K, Bf8A>(a, left);
  decode_fp8_pairs<K, Bf8B>(b, right);

  __m512 acc[16];
  gfx1250_load_acc_zmm<form>(c, controls, acc);

  for (int step = 0; step < K / 2; ++step) {
    const __m512bh bv = bit_cast<__m512bh>(_mm512_load_si512(right[step]));
    RJ_ARITH_UNROLL(16)
    for (int row = 0; row < 16; ++row) {
      const __m512bh av = bit_cast<__m512bh>(broadcast_bf16_pair(&left[step][row]));
      acc[row] = _mm512_dpbf16_ps(acc[row], bv, av);
    }
  }
  gfx1250_store_acc_zmm<form>(flags, d, acc, flags & RJ_INTERNAL_ARITH_FP16_OVFL);
}

// Loose gfx1250 16x16x128 mixed and block-scaled f8f6f4 WMMA via native VDPBF16PS.
// Every finite value in FP8, BF8, FP6, BF6, and FP4 is exact in BF16 and every finite dot
// stays >= 2^-32 and <= 4.21e11, avoiding VDPBF16PS subnormal/overflow hazards. For unscaled
// Block == 0, seeding each dot accumulator with -0.0f preserves -0.0f when C and all products are
// -0.0f without affecting any other sum (x + (-0.0f) == x). Scales and C (including
// subnormal/Inf/NaN) are applied in exact FP32.
template <int Block>
void wmma_gfx1250_mixed_x86_64_v4_bf16(uint64_t, uint64_t controls, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       const uint32_t *const *c, const uint32_t *const *scale_a,
                                       const uint32_t *const *scale_b) {
  const int fa = int(controls & 7);
  const int fb = int((controls >> 3) & 7);
  const bool interleave_four = Block == 0 && fa >= 2 && fb >= 2;

  alignas(64) uint32_t left[64][16], right[64][16];

  gfx1250_mixed_decode_bf16_16(a, fa, interleave_four, left);
  if constexpr (Block == 0) {
    gfx1250_mixed_decode_bf16_16(b, fb, interleave_four, right);
    __m512 acc[16];
    RJ_ARITH_UNROLL(16)
    for (int row = 0; row < 16; ++row) {
      acc[row] = _mm512_set1_ps(-0.0f);
    }
    for (int p = 0; p < 64; ++p) {
      const __m512bh bv = bit_cast<__m512bh>(_mm512_load_si512(right[p]));
      RJ_ARITH_UNROLL(16)
      for (int row = 0; row < 16; ++row) {
        acc[row] =
            _mm512_dpbf16_ps(acc[row], bv, bit_cast<__m512bh>(broadcast_bf16_pair(&left[p][row])));
      }
    }
    const __m512i kv = _mm512_set1_epi32(
        int((controls & RJ_INTERNAL_ARITH_WMMA_MIXED_ABS_C) ? 0x7fffffffU : 0xffffffffU));
    const __m512i nv =
        _mm512_set1_epi32(int((controls & RJ_INTERNAL_ARITH_WMMA_MIXED_NEG_C) ? 0x80000000U : 0U));
    RJ_ARITH_UNROLL(8)
    for (int r = 0; r < 8; ++r) {
      const __m512 c_lo =
          _mm512_castsi512_ps(_mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(c[r]), kv), nv));
      const __m512 c_hi = _mm512_castsi512_ps(
          _mm512_xor_si512(_mm512_and_si512(_mm512_loadu_si512(c[r] + 16), kv), nv));
      acc[r] = _mm512_add_ps(c_lo, acc[r]);
      acc[8 + r] = _mm512_add_ps(c_hi, acc[8 + r]);
    }
    RJ_ARITH_UNROLL(8)
    for (int r = 0; r < 8; ++r) {
      _mm512_storeu_ps(d[r], acc[r]);
      _mm512_storeu_ps(d[r] + 16, acc[8 + r]);
    }
  } else {
    const int col = fa >= 2 && fb < 2 ? single_column<16>(b) : -1;
    alignas(64) float dots[128 / Block][16];
    if (col >= 0) {
      column_dots<Block>(left, b, fb != 0, col, dots);
    } else {
      gfx1250_mixed_decode_bf16_16(b, fb, false, right);
    }
    constexpr int groups = 128 / Block;
    constexpr int pairs_per_block = Block / 2;
    alignas(64) float result[16][16];
    gfx1250_mixed_load_c<16>(c, controls, result);

    alignas(64) float sa[groups][16], sb[groups][16];
    const int asf = int((controls >> 8) & 3);
    const int bsf = int((controls >> 10) & 3);
    const int a_lane = 16 * int((controls >> 12) & 1);
    const int b_lane = 16 * int((controls >> 13) & 1);
    for (int blk = 0; blk < groups; ++blk) {
      gfx1250_decode_scales_16(scale_a, a_lane, blk, asf, sa[blk]);
      gfx1250_decode_scales_16(scale_b, b_lane, blk, bsf, sb[blk]);
    }

    for (int blk = 0; blk < groups; ++blk) {
      __m512 acc[16];
      if (col >= 0) {
        // With finite FP4/FP6/BF6 left factors and a +0 seed, each
        // zero-column dot is +0. Both scales and C still apply to every output.
        for (int row = 0; row < 16; ++row) {
          acc[row] = _mm512_maskz_broadcastss_ps(1u << col, _mm_load_ss(&dots[blk][row]));
        }
      } else {
        RJ_ARITH_UNROLL(16)
        for (int row = 0; row < 16; ++row) {
          acc[row] = _mm512_setzero_ps();
        }
        for (int p = blk * pairs_per_block; p < (blk + 1) * pairs_per_block; ++p) {
          const __m512bh bv = bit_cast<__m512bh>(_mm512_load_si512(right[p]));
          RJ_ARITH_UNROLL(16)
          for (int row = 0; row < 16; ++row) {
            acc[row] = _mm512_dpbf16_ps(acc[row], bv,
                                        bit_cast<__m512bh>(broadcast_bf16_pair(&left[p][row])));
          }
        }
      }
      const __m512 sbv = _mm512_load_ps(sb[blk]);
      RJ_ARITH_UNROLL(16)
      for (int row = 0; row < 16; ++row) {
        const __m512 scaled =
            _mm512_mul_ps(_mm512_mul_ps(acc[row], _mm512_set1_ps(sa[blk][row])), sbv);
        _mm512_store_ps(result[row], _mm512_add_ps(_mm512_load_ps(result[row]), scaled));
      }
    }
    gfx1250_mixed_store_d<16>(d, result);
  }
}

template void wmma_gfx1250_half_x86_64_v4_bf16<Wmma1250Form::F32Bf16>(uint64_t, uint64_t,
                                                                      uint32_t *const *,
                                                                      const uint32_t *const *,
                                                                      const uint32_t *const *,
                                                                      const uint32_t *const *);
template void wmma_gfx1250_half_x86_64_v4_bf16<Wmma1250Form::Bf16>(uint64_t, uint64_t,
                                                                   uint32_t *const *,
                                                                   const uint32_t *const *,
                                                                   const uint32_t *const *,
                                                                   const uint32_t *const *);
template void wmma_gfx1250_half_x86_64_v4_bf16<Wmma1250Form::Bf16F32>(uint64_t, uint64_t,
                                                                      uint32_t *const *,
                                                                      const uint32_t *const *,
                                                                      const uint32_t *const *,
                                                                      const uint32_t *const *);

#define INSTANTIATE_FP8_BF16(K, A, B, P)                                                           \
  template void wmma_gfx1250_fp8_x86_64_v4_bf16<K, A, B, P>(                                       \
      uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *, const uint32_t *const *,     \
      const uint32_t *const *)
INSTANTIATE_FP8_BF16(64, false, false, false);
INSTANTIATE_FP8_BF16(64, false, false, true);
INSTANTIATE_FP8_BF16(64, false, true, false);
INSTANTIATE_FP8_BF16(64, false, true, true);
INSTANTIATE_FP8_BF16(64, true, false, false);
INSTANTIATE_FP8_BF16(64, true, false, true);
INSTANTIATE_FP8_BF16(64, true, true, false);
INSTANTIATE_FP8_BF16(64, true, true, true);
INSTANTIATE_FP8_BF16(128, false, false, false);
INSTANTIATE_FP8_BF16(128, false, false, true);
INSTANTIATE_FP8_BF16(128, false, true, false);
INSTANTIATE_FP8_BF16(128, false, true, true);
INSTANTIATE_FP8_BF16(128, true, false, false);
INSTANTIATE_FP8_BF16(128, true, false, true);
INSTANTIATE_FP8_BF16(128, true, true, false);
INSTANTIATE_FP8_BF16(128, true, true, true);
#undef INSTANTIATE_FP8_BF16

template void wmma_gfx1250_mixed_x86_64_v4_bf16<0>(uint64_t, uint64_t, uint32_t *const *,
                                                   const uint32_t *const *, const uint32_t *const *,
                                                   const uint32_t *const *, const uint32_t *const *,
                                                   const uint32_t *const *);
template void wmma_gfx1250_mixed_x86_64_v4_bf16<16>(
    uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *, const uint32_t *const *,
    const uint32_t *const *, const uint32_t *const *, const uint32_t *const *);
template void wmma_gfx1250_mixed_x86_64_v4_bf16<32>(
    uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *, const uint32_t *const *,
    const uint32_t *const *, const uint32_t *const *, const uint32_t *const *);
} // namespace rocjitsu::arith
