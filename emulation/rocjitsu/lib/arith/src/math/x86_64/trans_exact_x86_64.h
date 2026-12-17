// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// x86 SIMD shared SIMD polynomial, correction lookup, and output-policy helpers for exact
// math.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "common/bits.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::trans_simd {

using U4 [[gnu::vector_size(32)]] = uint64_t;

// Multiply the low unsigned 32-bit factors of each 64-bit lane, returning full 64-bit
// products.
inline U4 mul32(U4 a, U4 b) { return (U4)_mm256_mul_epu32((__m256i)a, (__m256i)b); }
#if defined(__AVX512F__)
using U8 [[gnu::vector_size(64)]] = uint64_t;
using Vec64 = U8;
using Words [[gnu::vector_size(64)]] = uint32_t;
using SWords [[gnu::vector_size(64)]] = int32_t;
constexpr int kWordLanes = 16;

// Multiply the low unsigned 32-bit factors of each 64-bit lane, returning full 64-bit
// products.
inline U8 mul32(U8 a, U8 b) { return (U8)_mm512_mul_epu32((__m512i)a, (__m512i)b); }
#else
using Vec64 = U4;
using Words [[gnu::vector_size(32)]] = uint32_t;
using SWords [[gnu::vector_size(32)]] = int32_t;
constexpr int kWordLanes = 8;
#endif

// Two helper families live here. The `w_` family works on `Words`, one 32-bit
// lane per guest lane, and is what the f32 kernels use. The unprefixed family
// below works on `U4`/`U8`, one 64-bit lane per guest lane, holding the widened
// operands the fixed-point polynomials and the f64 kernels need.

// Load kWordLanes consecutive 32-bit words into a vector register.
[[gnu::always_inline]] inline Words w_load(const uint32_t *words) {
  Words v;
  std::memcpy(&v, words, sizeof(v));
  return v;
}

// Store active 32-bit lanes directly into d, preserving inactive lanes.
[[gnu::always_inline]] inline void w_masked_store(uint32_t *d, Words v, uint32_t mask) {
#if defined(__AVX512F__)
  _mm512_mask_storeu_epi32(d, __mmask16(mask), (__m512i)v);
#else
  __m256i lanes = _mm256_sllv_epi32(_mm256_set1_epi32(int(mask)),
                                    _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
  _mm256_maskstore_epi32(reinterpret_cast<int *>(d), lanes, (__m256i)v);
#endif
}

// Select 32-bit lanes from all-bits-set predicates.
[[gnu::always_inline]] inline Words w_choose(Words mask, Words yes, Words no) {
#if defined(__AVX512F__)
  return (mask & yes) | (~mask & no);
#else
  return (Words)_mm256_blendv_ps((__m256)no, (__m256)yes, (__m256)mask);
#endif
}

#if !defined(__AVX512F__)
// Hide a pointer's value from the optimizer without emitting an instruction.
// AVX2 has 16 YMM registers, so hoisting a 32-entry table's four vectors out of
// the wave loop costs more in stack spills and reloads than reloading them.
[[gnu::always_inline]] inline const uint32_t *hide_pointer(const uint32_t *p) {
  asm("" : "+r"(p));
  return p;
}
#endif

// Look up 32-bit entries across a 32-entry table using register permutes.
[[gnu::always_inline]] inline Words w_lookup32(Words idx, const uint32_t *table) {
#if defined(__AVX512F__)
  return (Words)_mm512_permutex2var_epi32(_mm512_loadu_si512(table), (__m512i)idx,
                                          _mm512_loadu_si512(table + 16));
#else
  const auto *rows = reinterpret_cast<const __m256i *>(hide_pointer(table));
  Words row0 = (Words)_mm256_permutevar8x32_epi32(_mm256_loadu_si256(rows), (__m256i)idx);
  Words row1 = (Words)_mm256_permutevar8x32_epi32(_mm256_loadu_si256(rows + 1), (__m256i)idx);
  Words row2 = (Words)_mm256_permutevar8x32_epi32(_mm256_loadu_si256(rows + 2), (__m256i)idx);
  Words row3 = (Words)_mm256_permutevar8x32_epi32(_mm256_loadu_si256(rows + 3), (__m256i)idx);
  Words bit3 = (Words)((idx & 8U) != 0U);
  Words bit4 = (Words)((idx & 16U) != 0U);
  return w_choose(bit4, w_choose(bit3, row3, row2), w_choose(bit3, row1, row0));
#endif
}

// Look up 32-bit entries across a 64-entry table. AVX-512 uses two register
// permutes; AVX2 uses one 8-lane gather.
[[gnu::always_inline]] inline Words w_lookup64(Words idx, const uint32_t *table) {
#if defined(__AVX512F__)
  __m512i low = _mm512_permutex2var_epi32(_mm512_loadu_si512(table), (__m512i)idx,
                                          _mm512_loadu_si512(table + 16));
  __m512i high = _mm512_permutex2var_epi32(_mm512_loadu_si512(table + 32), (__m512i)idx,
                                           _mm512_loadu_si512(table + 48));
  return (Words)_mm512_mask_mov_epi32(
      low, _mm512_test_epi32_mask((__m512i)idx, _mm512_set1_epi32(32)), high);
#else
  return (Words)_mm256_i32gather_epi32(reinterpret_cast<const int *>(table), (__m256i)idx, 4);
#endif
}

// Collect 32-bit lane sign bits into a scalar bitmask.
[[gnu::always_inline]] inline uint32_t w_movemask(Words mask) {
#if defined(__AVX512F__)
  return uint32_t(_mm512_movepi32_mask((__m512i)mask));
#else
  return uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps((__m256i)mask)));
#endif
}

// Recombine low 32-bit results from even and odd 64-bit lane halves.
[[gnu::always_inline]] inline Words w_merge(Vec64 even, Vec64 odd) {
  return (Words)((even & 0xffffffffULL) | (odd << 32));
}

// Structure-of-arrays view of a 32-interval polynomial coefficient table.
// A register permute reads one field across all intervals, so the transposed
// form replaces the per-field gather the interleaved table required.
struct CoefficientsSoA {
  alignas(64) uint32_t constant[32];
  alignas(64) uint32_t linear[32];
  alignas(64) uint32_t quadratic[32];
  alignas(64) uint32_t cubic[32];
};

// Transpose the first 32 intervals of an inherited coefficient table. Tables
// with a refinement entry past interval 31 keep it out of the permute range.
template <typename Coefficient, size_t N>
constexpr CoefficientsSoA transpose_coefficients(const Coefficient (&table)[N]) {
  static_assert(N >= 32);
  CoefficientsSoA soa{};
  for (int interval = 0; interval < 32; ++interval) {
    soa.constant[interval] = table[interval].constant;
    soa.linear[interval] = table[interval].linear;
    soa.quadratic[interval] = table[interval].quadratic;
    soa.cubic[interval] = table[interval].cubic;
  }
  return soa;
}

// Out-of-line post-pass for OMOD/CLAMP across the active lanes of a wave.
// Keeping this outside the polynomial loop avoids live-across-call vector
// register spills on the common unmodified (mode == 0) path.
[[gnu::noinline]] inline void apply_output_cold(uint32_t *d, uint32_t exec_mask, uint64_t flags,
                                                uint32_t mode) {
  for (int base = 0; base < 32; base += kWordLanes) {
    Words value = w_load(d + base);
    Words zero{};
    unsigned omod = (mode >> 6) & 3;
    if (omod) {
      Words magnitude = value & 0x7fffffffU;
      Words exponent = magnitude >> 23;
      Words scaled;
      if (omod == 3) {
        scaled = value - 0x800000U;
        scaled = w_choose((Words)(exponent == 1U), value & 0x80000000U, scaled);
      } else {
        scaled = value + (omod << 23);
        scaled =
            w_choose((Words)(exponent + omod >= 255U), (value & 0x80000000U) | 0x7f800000U, scaled);
      }
      scaled = w_choose((Words)(exponent == 0U), zero, scaled);
      value = w_choose((Words)(magnitude < 0x7f800000U), scaled, value);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      Words nan = (Words)((value & 0x7fffffffU) > 0x7f800000U);
      Words clamped = w_choose((Words)(value > 0x3f800000U), zero + 0x3f800000U, value);
      clamped = w_choose((Words)((value & 0x80000000U) != 0U) | nan, zero, clamped);
      value =
          (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ? w_choose(nan, value, clamped) : clamped;
    }
    w_masked_store(d + base, value, exec_mask >> base);
  }
}

// Apply the output modifiers a wave requested, if any. Callers store the
// unmodified result first, so the common path leaves this a single test.
[[gnu::always_inline]] inline void finish_wave_output(uint32_t *d, uint32_t exec_mask,
                                                      uint64_t flags, uint32_t mode) {
  if (mode & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP)) [[unlikely]] {
    apply_output_cold(d, exec_mask, flags, mode);
  }
}

// Each field contains 32 dwords. AVX2 selects between four eight-entry
// register tables; AVX512 selects directly from two sixteen-entry tables.
// Only the even dwords are retained as widened uint64_t coefficients.
inline U4 lookup32(U4 index, const uint32_t *words) {
  const auto *table = reinterpret_cast<const __m256i *>(words);
  auto a = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(table), (__m256i)index);
  auto b = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(table + 1), (__m256i)index);
  auto c = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(table + 2), (__m256i)index);
  auto d = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(table + 3), (__m256i)index);
  auto bit3 = (__m256i)((index & 8ULL) != 0ULL);
  auto bit4 = (__m256i)((index & 16ULL) != 0ULL);
  auto lo = _mm256_blendv_epi8(a, b, bit3);
  auto hi = _mm256_blendv_epi8(c, d, bit3);
  return (U4)_mm256_blendv_epi8(lo, hi, bit4) & 0xffffffffULL;
}
#if defined(__AVX512F__)
// Look up 32-bit table entries at the supplied indices.
inline U8 lookup32(U8 indices, const uint32_t *words) {
  auto index = (__m512i)indices;
  const auto *table = words;
  auto selected =
      _mm512_permutex2var_epi32(_mm512_loadu_si512(table), index, _mm512_loadu_si512(table + 16));
  return (U8)selected & 0xffffffffULL;
}
#endif

// Select values lane by lane according to the supplied predicate.
template <typename V> inline V choose(V mask, V yes, V no) { return (mask & yes) | (~mask & no); }

// Load unsigned 32-bit source words into consecutive 64-bit vector lanes.
inline U4 load(const uint32_t *p, U4) {
  return (U4)_mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

// Store the low 32 bits of each 64-bit vector lane into consecutive words.
inline void store(uint32_t *p, U4 value) {
  auto words =
      _mm256_permutevar8x32_epi32((__m256i)value, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(words));
}

#if defined(__AVX512F__)

// Load unsigned 32-bit source words into consecutive 64-bit vector lanes.
inline U8 load(const uint32_t *p, U8) {
  return (U8)_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}

// Store the low 32 bits of each 64-bit vector lane into consecutive words.
inline void store(uint32_t *p, U8 value) {
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), _mm512_cvtepi64_epi32((__m512i)value));
}

#endif

// Compare up to 16 (AVX2) or 32 (AVX512) residual entries. Loads near the table's
// end are shifted backwards; the caller excludes entries outside the bucket.
inline uint32_t matches(const uint16_t *p, uint16_t key, U4) {
  auto entries = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
  auto equal = _mm256_cmpeq_epi16(_mm256_and_si256(entries, _mm256_set1_epi16(0x7fff)),
                                  _mm256_set1_epi16(key));
  return uint32_t(_mm256_movemask_epi8(equal));
}
#if defined(__AVX512F__)
// Match the low 15 bits of 32 consecutive 16-bit correction entries against key.
inline uint32_t matches(const uint16_t *p, uint16_t key, U8) {
  auto entries = _mm512_loadu_si512(p);
  return _mm512_cmpeq_epi16_mask(_mm512_and_si512(entries, _mm512_set1_epi16(0x7fff)),
                                 _mm512_set1_epi16(key));
}
#endif

// Match the low 15 bits of 32 consecutive 16-bit correction entries against key.
inline uint64_t matches32(const uint16_t *p, uint16_t key, U4 v) {
  return uint64_t(matches(p, key, v)) | (uint64_t(matches(p + 16, key, v)) << 32);
}
#if defined(__AVX512F__)
// Match the low 15 bits of 32 consecutive 16-bit correction entries against key.
inline uint64_t matches32(const uint16_t *p, uint16_t key, U8 v) { return matches(p, key, v); }
#endif

// Cold sparse-correction repair for lanes whose polynomial sum fell inside the
// midpoint guard window. Uses branchless SIMD bucket matching plus the exact
// boundary adjustments for the single-multiply quadratic reduction.
template <bool Rsq, size_t N>
[[gnu::noinline]] inline Words repair_rcp_rsq_cold(Words indices, Words values, uint32_t near_mask,
                                                   const uint16_t *offsets,
                                                   const uint16_t (&corrections)[N]) {
  uint32_t idx_arr[kWordLanes], val_arr[kWordLanes];
  std::memcpy(idx_arr, &indices, sizeof(idx_arr));
  std::memcpy(val_arr, &values, sizeof(val_arr));
  constexpr int Bits = sizeof(Vec64) == 32 ? 2 : 1;
  constexpr int Count = int(N);
  while (near_mask) {
    int lane = __builtin_ctz(near_mask);
    near_mask &= near_mask - 1;
    uint32_t m = idx_arr[lane];
    int bucket = int(m >> 15);
    int first = offsets[bucket];
    int end = offsets[bucket + 1];
    int base = first < Count - 32 ? first : Count - 32;
    int last_bit = Bits * (end - base);
    uint64_t valid = last_bit == 64 ? ~0ULL : (1ULL << last_bit) - 1;
    int first_bit = Bits * (first - base);
    valid &= first_bit == 64 ? 0 : ~((1ULL << first_bit) - 1);
    uint64_t found = matches32(corrections + base, uint16_t(m & 0x7fffU), Vec64{}) & valid;
    if (found) {
      int idx = base + __builtin_ctzll(found) / Bits;
      val_arr[lane] += (corrections[idx] & 0x8000U) ? 1U : -1U;
    }
    // Single-multiply quadratic truncation ((inner >> 2) * (square >> 4) >> 45)
    // differs in the rounded output from the full 128-bit product on only these
    // inputs, all of which lie inside the midpoint guard window.
    if constexpr (!Rsq) {
      if (m == 0x021906U || m == 0x23fdb1U || m == 0x6dcef6U) [[unlikely]] {
        val_arr[lane] += 1U;
      }
    } else {
      if (m == 0x075e51U || m == 0x3a678eU || m == 0x46d3a2U || m == 0x8bf88bU || m == 0x97f35fU ||
          m == 0xb9777bU || m == 0xdb8749U || m == 0xf655eaU || m == 0xfffd29U) [[unlikely]] {
        val_arr[lane] += 1U;
      }
    }
  }
  std::memcpy(&values, val_arr, sizeof(val_arr));
  return values;
}

// Shared fixed-point RCP/RSQ polynomial returning the pre-rounded sum so callers
// can guard the sparse correction lookup on the fractional midpoint window.
template <bool Rsq>
[[gnu::always_inline]] inline Vec64 reciprocal_poly_sum(Vec64 mantissa, Vec64 constant,
                                                        Vec64 linear, Vec64 packed) {
  Vec64 quadratic = packed & 0xffffULL;
  Vec64 cubic = packed >> 16;
  constexpr int BaseShift = Rsq ? 13 : 14;
  Vec64 fraction = mantissa & 0x3ffffULL;
  Vec64 product = mul32(linear, fraction);

#if defined(__AVX512F__)
  __m512i p = (__m512i)product;
  __mmask8 big = _mm512_cmpge_epu64_mask(p, _mm512_set1_epi64(1LL << (BaseShift + 24)));
  __m512i q = _mm512_srli_epi64(p, BaseShift);
  __m512i tie = _mm512_mask_srli_epi64(q, big, q, 1);
  __m512i biased = _mm512_add_epi64(p, _mm512_set1_epi64((1LL << (BaseShift - 1)) - 1));
  biased = _mm512_mask_add_epi64(biased, big, biased, _mm512_set1_epi64(1LL << (BaseShift - 1)));
  __m512i rounded = _mm512_srli_epi64(
      _mm512_add_epi64(biased, _mm512_and_si512(tie, _mm512_set1_epi64(1))), BaseShift);
  linear = (Vec64)_mm512_mask_and_epi64(rounded, big, rounded, _mm512_set1_epi64(~1LL));
#else
  Vec64 big = product >> (BaseShift + 24);
  Vec64 pS = product >> BaseShift;
  Vec64 bit = (pS ^ ((pS ^ (pS >> 1)) & (Vec64{} - big))) & 1ULL;
  Vec64 half_m1 = (Vec64{} + uint64_t((1ULL << (BaseShift - 1)) - 1ULL)) + (big << (BaseShift - 1));
  linear = ((product + half_m1 + bit) >> BaseShift) & ~big;
#endif

  Vec64 inner = (quadratic << 18) - mul32(cubic, fraction);
  Vec64 sq_in = fraction & ~1ULL;
  Vec64 square = mul32(sq_in, sq_in);
  // Pre-shifting inner (34-bit) and square (36-bit) replaces the four-limb
  // 128-bit multiply with one 32x32->64 product; the few rounded boundary deltas
  // lie inside the midpoint guard and are repaired in repair_rcp_rsq_cold.
  quadratic = mul32(inner >> 2, square >> 4) >> 45;

  if constexpr (Rsq) {
    return constant * 32ULL - linear + quadratic * 4ULL;
  } else {
    return constant * 16ULL - linear + quadratic * 2ULL;
  }
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::trans_simd
