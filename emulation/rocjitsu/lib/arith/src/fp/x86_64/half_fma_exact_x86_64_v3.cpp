// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 exact FP16 FMA and packed FMA using guarded native FP32 FMA, exact FP64
// round-to-odd fallback, and per-lane scalar repair.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/compiler.h"
#include "common/sdwa_output.h"
#include "common/simd.h"
#include "common/validation.h"
#include "common/x86_64/half_x86_64_v3.h"
#include "conversion/x86_64/lanes.h"
#include "fp/packed_fma.h"
#include "fp/scalar_repair.h"
#include "fp/x86_64/mixed_half_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Convert exact FP64 FMA (x*y + z = s + err) of four finite FP16 lanes to a
// round-to-odd FP32 intermediate suitable for exact single-rounded RNE FP16 narrowing.
__m128i fma_odd32_4(__m128 a, __m128 b, __m128 c) {
  auto x = _mm256_cvtps_pd(a), y = _mm256_cvtps_pd(b), z = _mm256_cvtps_pd(c);
  auto p = _mm256_mul_pd(x, y);
  auto s = _mm256_add_pd(p, z);
  auto v = _mm256_sub_pd(s, p);
  auto err = _mm256_add_pd(_mm256_sub_pd(p, _mm256_sub_pd(s, v)), _mm256_sub_pd(z, v));

  auto s_bits = _mm256_castpd_si256(s);
  auto e_bits = _mm256_castpd_si256(err);
  auto zero = _mm256_setzero_si256();
  auto abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
  auto sign_mask = _mm256_set1_epi64x(INT64_MIN);

  auto mag64 = _mm256_and_si256(s_bits, abs_mask);
  auto s_nz = _mm256_cmpgt_epi64(mag64, zero);
  auto err_nz = _mm256_cmpgt_epi64(_mm256_and_si256(e_bits, abs_mask), zero);
  auto opp = _mm256_and_si256(err_nz, _mm256_cmpgt_epi64(zero, _mm256_xor_si256(s_bits, e_bits)));
  auto mag_adj = _mm256_add_epi64(mag64, opp);
  auto lo29_nz =
      _mm256_cmpgt_epi64(_mm256_and_si256(mag64, _mm256_set1_epi64x(0x1fffffffLL)), zero);
  auto sticky = _mm256_and_si256(_mm256_or_si256(lo29_nz, err_nz), _mm256_set1_epi64x(1));

  // Every nonzero finite FP16 a*b+c has exponent in [-48, 32], normal in FP32.
  auto mag32 = _mm256_sub_epi64(_mm256_srli_epi64(mag_adj, 29), _mm256_set1_epi64x(896LL << 23));
  mag32 = _mm256_and_si256(s_nz, _mm256_or_si256(mag32, sticky));
  auto sign32 = _mm256_srli_epi64(_mm256_and_si256(s_bits, sign_mask), 32);
  auto res64 = _mm256_or_si256(sign32, mag32);
  auto shuf = _mm256_shuffle_epi32(res64, _MM_SHUFFLE(2, 0, 2, 0));
  return _mm_unpacklo_epi64(_mm256_castsi256_si128(shuf), _mm256_extracti128_si256(shuf, 1));
}

// Compute 8 exact FP16 RNE FMA results from finite FP32 inputs.
// Uses native 8-wide FP32 FMA whenever no lane lands on an FP16 midpoint or below the
// smallest FP16 normal, falling back to exact FP64 round-to-odd only for those chunks.
// This backend never accumulates FP status; see common/simd.h for the caller's obligation.
__m128i eval_half8_rne(__m256 xa, __m256 xb, __m256 xc, uint64_t flags, uint32_t mode,
                       unsigned active_finite) {
  const unsigned omod = (mode >> 6) & 3;
  const bool saturate = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
  const bool ftz_out = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) != 0;
  const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;

  auto rf = _mm256_fmadd_ps(xa, xb, xc);
  auto ri = _mm256_castps_si256(rf);
  auto rmag = _mm256_and_si256(ri, _mm256_set1_epi32(0x7fffffff));
  auto low13 = _mm256_and_si256(ri, _mm256_set1_epi32(0x1fff));
  // The native FMA is single-rounded, so narrowing it again is safe only where the second
  // rounding cannot see a different tie than the exact product-sum would. 0x38800000 is 2^-14,
  // the smallest FP16 normal: at or below it the result may be FP16 subnormal and the 13
  // discarded bits no longer carry the whole rounding decision. 0x1000 is the low-13-bit
  // pattern of an exact FP16 midpoint. Away from both, the FP32 result is a full ulp32 from
  // any midpoint while the exact value lies within half an ulp32 of it, so both narrow alike.
  auto need_odd_v = _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800001), rmag),
                                    _mm256_cmpeq_epi32(low13, _mm256_set1_epi32(0x1000)));
  bool need_odd =
      (unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(need_odd_v))) & active_finite) != 0;

  __m256i odd32 = ri;
  if (need_odd) {
    auto lo = fma_odd32_4(_mm256_castps256_ps128(xa), _mm256_castps256_ps128(xb),
                          _mm256_castps256_ps128(xc));
    auto hi = fma_odd32_4(_mm256_extractf128_ps(xa, 1), _mm256_extractf128_ps(xb, 1),
                          _mm256_extractf128_ps(xc, 1));
    odd32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
  }

  auto h =
      _mm256_cvtps_ph(_mm256_castsi256_ps(odd32), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  if (saturate) {
    auto inf16 = _mm_cmpeq_epi16(_mm_and_si128(h, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
    h = _mm_add_epi16(h, inf16);
  }
  // Both tininess tests below read odd32. The native route runs only when every lane is above
  // 2^-14, so no lane is tiny there; the output flush is skipped outright rather than computed.
  if (omod) {
    auto omag = _mm256_and_si256(odd32, _mm256_set1_epi32(0x7fffffff));
    auto tiny32 = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x387ff000), omag);
    auto tiny16 =
        _mm_packs_epi32(_mm256_castsi256_si128(tiny32), _mm256_extracti128_si256(tiny32, 1));
    auto hm16 = _mm_and_si128(h, _mm_set1_epi16(0x7fff));
    tiny16 = _mm_or_si128(_mm_cmpgt_epi16(_mm_set1_epi16(0x400), hm16),
                          _mm_and_si128(tiny16, _mm_cmpeq_epi16(hm16, _mm_set1_epi16(0x400))));
    h = _mm_andnot_si128(tiny16, h);
    if (omod == 3) {
      auto u16 = _mm_cmpgt_epi16(_mm_set1_epi16(0x800), _mm_and_si128(h, _mm_set1_epi16(0x7fff)));
      h = _mm_blendv_epi8(h, _mm_and_si128(h, _mm_set1_epi16(short(0x8000))), u16);
    }
    const float scales[] = {1.0f, 2.0f, 4.0f, 0.5f};
    auto wide = _mm256_mul_ps(_mm256_cvtph_ps(h), _mm256_set1_ps(scales[omod]));
    h = _mm256_cvtps_ph(wide, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    if (saturate) {
      auto inf16 =
          _mm_cmpeq_epi16(_mm_and_si128(h, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
      h = _mm_add_epi16(h, inf16);
    }
  } else if (ftz_out && need_odd) {
    auto omag = _mm256_and_si256(odd32, _mm256_set1_epi32(0x7fffffff));
    auto tiny32 = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x387ff000), omag);
    auto tiny16 =
        _mm_packs_epi32(_mm256_castsi256_si128(tiny32), _mm256_extracti128_si256(tiny32, 1));
    auto hm16 = _mm_and_si128(h, _mm_set1_epi16(0x7fff));
    tiny16 = _mm_or_si128(_mm_cmpgt_epi16(_mm_set1_epi16(0x400), hm16),
                          _mm_and_si128(tiny16, _mm_cmpeq_epi16(hm16, _mm_set1_epi16(0x400))));
    h = _mm_blendv_epi8(h, _mm_and_si128(h, _mm_set1_epi16(short(0x8000))), tiny16);
  }
  if (clamp) {
    h = _mm_max_epi16(_mm_setzero_si128(), _mm_min_epi16(h, _mm_set1_epi16(0x3c00)));
  }
  return h;
}

// Replace infinity/NaN input lanes with the ordinary scalar half-FMA model, which owns the
// special-value and NaN-quieting rules the SIMD route deliberately does not implement.
[[gnu::noinline]] void repair_lanes_v3(unsigned bad, int base, uint64_t flags, uint32_t mode,
                                       const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                       bool rdna3, uint16_t *out) {
  const int as = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  const int bs = mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
  const int cs = mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0;
  for (; bad; bad &= bad - 1) {
    const int i = __builtin_ctz(bad);
    uint16_t x = uint16_t(a[base + i] >> as);
    uint16_t y = uint16_t(b[base + i] >> bs);
    uint16_t z = uint16_t(c[base + i] >> cs);
    out[i] = repair_fma_f16(x, y, z, flags, mode, rdna3);
  }
}

// As repair_lanes_v3, but indexed by packed half so each half uses its own mode.
[[gnu::noinline]] void repair_packed_halves_v3(unsigned bad_halves, int base, uint64_t flags,
                                               const uint32_t modes[2], const uint32_t *a,
                                               const uint32_t *b, const uint32_t *c, bool rdna3,
                                               uint16_t *out) {
  for (; bad_halves; bad_halves &= bad_halves - 1) {
    const int hidx = __builtin_ctz(bad_halves);
    const int lane = base + (hidx >> 1);
    const int half = hidx & 1;
    const uint32_t mode = modes[half];
    uint16_t x = uint16_t(a[lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
    uint16_t y = uint16_t(b[lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0));
    uint16_t z = uint16_t(c[lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0));
    out[hidx] = repair_fma_f16(x, y, z, flags, mode, rdna3);
  }
}

// Directed rounding path using compensated FP64/integer narrowing (status reporting is disallowed
// under directed rounding).
void half_fma_directed_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                          uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c,
                          bool rdna3) {
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  uint32_t output[32];
  for (int lane = 0; lane < 32; lane += 8) {
    const uint32_t *sources[] = {a, b, c};
    __m256 values[3];
    auto bad = _mm256_setzero_si256();
    RJ_ARITH_UNROLL(3)
    for (int src = 0; src < 3; ++src) {
      auto x =
          half_input(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sources[src] + lane)),
                     instruction_flags & (RJ_INTERNAL_ARITH_ALU_HIGH_A << src) ? 16 : 0,
                     instruction_flags >> src);
      auto bits = _mm256_castps_si256(x);
      auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX));
      bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f7fffff)));
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        x = flush_denorm_f16(x);
      }
      values[src] = x;
    }
    RJ_ARITH_UNROLL(3)
    for (auto &value : values) {
      value = _mm256_andnot_ps(_mm256_castsi256_ps(bad), value);
    }
    unsigned omod = (instruction_flags >> 6) & 3;
    __m128i halves[2];
    RJ_ARITH_UNROLL(2)
    for (int part = 0; part < 2; ++part) {
      auto x = part ? _mm256_extractf128_ps(values[0], 1) : _mm256_castps256_ps128(values[0]);
      auto y = part ? _mm256_extractf128_ps(values[1], 1) : _mm256_castps256_ps128(values[1]);
      auto z = part ? _mm256_extractf128_ps(values[2], 1) : _mm256_castps256_ps128(values[2]);
      halves[part] = mixed_half_value4(
          x, y, z, flags & RJ_INTERNAL_ARITH_FP16_OVFL, false,
          omod || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS), false, rounding);
    }
    auto result = _mm256_inserti128_si256(_mm256_castsi128_si256(halves[0]), halves[1], 1);
    if (omod) {
      const float scales[] = {1, 2, 4, 0.5f};
      auto wide = prepare_omod_f16(half_input(result, 0, 0), instruction_flags);
      wide = _mm256_mul_ps(wide, _mm256_set1_ps(scales[omod]));
      result = half_narrow(wide, flags & RJ_INTERNAL_ARITH_FP16_OVFL, rounding);
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      auto negative = _mm256_cmpgt_epi32(result, _mm256_set1_epi32(0x7fff));
      result = _mm256_andnot_si256(negative, _mm256_min_epi32(result, _mm256_set1_epi32(0x3c00)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(output + lane), result);
    unsigned repair = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(bad)));
    if (repair) {
      for (int i = 0; i < 8; ++i) {
        if (!((repair >> i) & 1)) {
          continue;
        }
        uint16_t x =
            uint16_t(a[lane + i] >> (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
        uint16_t y =
            uint16_t(b[lane + i] >> (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0));
        uint16_t z =
            uint16_t(c[lane + i] >> (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0));
        output[lane + i] = repair_fma_f16(x, y, z, flags, instruction_flags, rdna3);
      }
    }
  }
  int shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  for (int lane = 0; lane < 32; lane += 8) {
    auto result =
        _mm256_sll_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(output + lane)),
                         _mm_cvtsi32_si128(shift));
    result = _mm256_or_si256(
        result, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane)),
                                 _mm256_set1_epi32(shift ? 0xffff : int(0xffff0000U))));
    auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                  _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), mask, result);
  }
}

// Expand 4 lane-active bits into 8 half-active bits (each lane bit duplicated for lo/hi half).
inline unsigned dup_4_to_8(unsigned mask4) {
  unsigned m = mask4 & 0xfu;
  return ((m & 1u) ? 0x03u : 0u) | ((m & 2u) ? 0x0cu : 0u) | ((m & 4u) ? 0x30u : 0u) |
         ((m & 8u) ? 0xc0u : 0u);
}

} // namespace

void half_fma_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                              uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c,
                              bool rdna3) {
  if (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) {
    half_fma_directed_v3(flags, exec_mask, instruction_flags, d, a, b, c, rdna3);
    return;
  }
  const bool ftz_in = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
  __m128i out16[4];

  auto load_half8 = [&](const uint32_t *src, int lane, int op, __m256i &bad_v) -> __m256 {
    auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + lane));
    if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_HIGH_A << op)) {
      w = _mm256_srli_epi32(w, 16);
    }
    w = _mm256_and_si256(
        w, _mm256_set1_epi32((instruction_flags & (RJ_INTERNAL_ARITH_ALU_ABS_A << op)) ? 0x7fff
                                                                                       : 0xffff));
    if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_A << op)) {
      w = _mm256_xor_si256(w, _mm256_set1_epi32(0x8000));
    }
    auto mag = _mm256_and_si256(w, _mm256_set1_epi32(0x7fff));
    bad_v = _mm256_or_si256(bad_v, _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7bff)));
    if (ftz_in) {
      auto den = _mm256_and_si256(_mm256_cmpgt_epi32(mag, _mm256_setzero_si256()),
                                  _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), mag));
      w = _mm256_blendv_epi8(w, _mm256_and_si256(w, _mm256_set1_epi32(0x8000)), den);
    }
    auto packed = _mm_packus_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
    return _mm256_cvtph_ps(packed);
  };

  for (int chunk = 0; chunk < 4; ++chunk) {
    const int lane = 8 * chunk;
    auto bad_v = _mm256_setzero_si256();
    auto xa = load_half8(a, lane, 0, bad_v);
    auto xb = load_half8(b, lane, 1, bad_v);
    auto xc = load_half8(c, lane, 2, bad_v);
    unsigned bad = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(bad_v)));
    if (bad) {
      xa = _mm256_andnot_ps(_mm256_castsi256_ps(bad_v), xa);
      xb = _mm256_andnot_ps(_mm256_castsi256_ps(bad_v), xb);
      xc = _mm256_andnot_ps(_mm256_castsi256_ps(bad_v), xc);
    }
    unsigned active = (exec_mask >> lane) & 0xffu;
    auto h = eval_half8_rne(xa, xb, xc, flags, instruction_flags, active & ~bad);
    if (bad & active) {
      alignas(16) uint16_t tmp[8];
      _mm_store_si128(reinterpret_cast<__m128i *>(tmp), h);
      repair_lanes_v3(bad & active, lane, flags, instruction_flags, a, b, c, rdna3, tmp);
      h = _mm_load_si128(reinterpret_cast<const __m128i *>(tmp));
    }
    out16[chunk] = h;
  }

  const int shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const auto keep = _mm256_set1_epi32(shift ? 0xffff : int(0xffff0000U));
  for (int chunk = 0; chunk < 4; ++chunk) {
    auto v = _mm256_sll_epi32(_mm256_cvtepu16_epi32(out16[chunk]), _mm_cvtsi32_si128(shift));
    auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + 8 * chunk));
    v = _mm256_or_si256(v, _mm256_and_si256(old, keep));
    auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> (8 * chunk))),
                                  _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + 8 * chunk), mask, v);
  }
}

// Evaluate packed FP16 FMA, preserving inactive lanes and allowing destination overlap.
// Requires AVX2 and the rounding/reporting domain documented in fp/packed_fma.h.
// Return false without changing D when scalar evaluation is required.
bool packed_fma_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, const uint32_t modes[2],
                                uint32_t *d, const uint32_t *a, const uint32_t *b,
                                const uint32_t *c, uint32_t *, bool rdna3) {
  if (reports_fp_status(flags) &&
      (!(modes[0] & RJ_INTERNAL_ARITH_ALU_CLAMP) || !(modes[1] & RJ_INTERNAL_ARITH_ALU_CLAMP))) {
    return false;
  }
  constexpr uint32_t kHighABC =
      RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_C;
  const bool identity_opsel = !(modes[0] & kHighABC) && ((modes[1] & kHighABC) == kHighABC);
  const bool uniform_omod_clamp =
      ((modes[0] & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP)) ==
       (modes[1] & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP)));
  if (!(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) && identity_opsel && uniform_omod_clamp) {
    // Process 4 packed lanes (8 contiguous FP16 values) per YMM in one pass.
    const uint32_t common_mode =
        modes[0] & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP);
    const bool ftz_in = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
    const uint32_t abs_m[3] = {
        ((modes[0] & RJ_INTERNAL_ARITH_ALU_ABS_A) ? 0x00007fffU : 0x0000ffffU) |
            ((modes[1] & RJ_INTERNAL_ARITH_ALU_ABS_A) ? 0x7fff0000U : 0xffff0000U),
        ((modes[0] & RJ_INTERNAL_ARITH_ALU_ABS_B) ? 0x00007fffU : 0x0000ffffU) |
            ((modes[1] & RJ_INTERNAL_ARITH_ALU_ABS_B) ? 0x7fff0000U : 0xffff0000U),
        ((modes[0] & RJ_INTERNAL_ARITH_ALU_ABS_C) ? 0x00007fffU : 0x0000ffffU) |
            ((modes[1] & RJ_INTERNAL_ARITH_ALU_ABS_C) ? 0x7fff0000U : 0xffff0000U),
    };
    const uint32_t neg_m[3] = {
        ((modes[0] & RJ_INTERNAL_ARITH_ALU_NEG_A) ? 0x00008000U : 0U) |
            ((modes[1] & RJ_INTERNAL_ARITH_ALU_NEG_A) ? 0x80000000U : 0U),
        ((modes[0] & RJ_INTERNAL_ARITH_ALU_NEG_B) ? 0x00008000U : 0U) |
            ((modes[1] & RJ_INTERNAL_ARITH_ALU_NEG_B) ? 0x80000000U : 0U),
        ((modes[0] & RJ_INTERNAL_ARITH_ALU_NEG_C) ? 0x00008000U : 0U) |
            ((modes[1] & RJ_INTERNAL_ARITH_ALU_NEG_C) ? 0x80000000U : 0U),
    };
    __m128i out[8];
    const uint32_t *srcs[3] = {a, b, c};
    for (int chunk = 0; chunk < 8; ++chunk) {
      const int lane = 4 * chunk;
      __m256 vals[3];
      auto bad16 = _mm_setzero_si128();
      RJ_ARITH_UNROLL(3)
      for (int op = 0; op < 3; ++op) {
        auto h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(srcs[op] + lane));
        if (abs_m[op] != 0xffffffffU) {
          h = _mm_and_si128(h, _mm_set1_epi32(int(abs_m[op])));
        }
        if (neg_m[op]) {
          h = _mm_xor_si128(h, _mm_set1_epi32(int(neg_m[op])));
        }
        auto mag = _mm_and_si128(h, _mm_set1_epi16(0x7fff));
        bad16 = _mm_or_si128(bad16, _mm_cmpgt_epi16(mag, _mm_set1_epi16(0x7bff)));
        if (ftz_in) {
          auto den = _mm_and_si128(_mm_cmpgt_epi16(mag, _mm_setzero_si128()),
                                   _mm_cmpgt_epi16(_mm_set1_epi16(0x400), mag));
          h = _mm_blendv_epi8(h, _mm_and_si128(h, _mm_set1_epi16(short(0x8000))), den);
        }
        vals[op] = _mm256_cvtph_ps(h);
      }
      auto bad32 = _mm256_cvtepi16_epi32(bad16);
      unsigned bad_bits = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(bad32)));
      if (bad_bits) {
        auto bm = _mm256_castsi256_ps(bad32);
        vals[0] = _mm256_andnot_ps(bm, vals[0]);
        vals[1] = _mm256_andnot_ps(bm, vals[1]);
        vals[2] = _mm256_andnot_ps(bm, vals[2]);
      }
      unsigned active_halves = dup_4_to_8(exec_mask >> lane);
      auto res =
          eval_half8_rne(vals[0], vals[1], vals[2], flags, common_mode, active_halves & ~bad_bits);
      if (bad_bits & active_halves) {
        alignas(16) uint16_t tmp[8];
        _mm_store_si128(reinterpret_cast<__m128i *>(tmp), res);
        repair_packed_halves_v3(bad_bits & active_halves, lane, flags, modes, a, b, c, rdna3, tmp);
        res = _mm_load_si128(reinterpret_cast<const __m128i *>(tmp));
      }
      out[chunk] = res;
    }
    for (int chunk = 0; chunk < 4; ++chunk) {
      auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> (8 * chunk))),
                                    _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
      auto result =
          _mm256_inserti128_si256(_mm256_castsi128_si256(out[2 * chunk]), out[2 * chunk + 1], 1);
      if (modes[0] & RJ_INTERNAL_ARITH_ALU_SDWA) {
        result = sdwa_finalize_packed_f16(conversion_simd::Lanes<32>(result),
                                          sdwa_output_policy(flags, modes[0]))
                     .bits;
      }
      _mm256_maskstore_epi32(reinterpret_cast<int *>(d + 8 * chunk), mask, result);
    }
    return true;
  }

  uint32_t staged[32];
  for (int lane = 0; lane < 32; ++lane) {
    staged[lane] = d[lane];
  }
  half_fma_exact_x86_64_v3(flags, exec_mask, modes[0] & ~RJ_INTERNAL_ARITH_ALU_SDWA, staged, a, b,
                           c, rdna3);
  half_fma_exact_x86_64_v3(flags, exec_mask,
                           (modes[1] & ~RJ_INTERNAL_ARITH_ALU_SDWA) | RJ_INTERNAL_ARITH_ALU_HIGH_D,
                           staged, a, b, c, rdna3);
  for (int lane = 0; lane < 32; lane += 8) {
    auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                  _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    auto result = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(staged + lane));
    if (modes[0] & RJ_INTERNAL_ARITH_ALU_SDWA) {
      result = sdwa_finalize_packed_f16(conversion_simd::Lanes<32>(result),
                                        sdwa_output_policy(flags, modes[0]))
                   .bits;
    }
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), mask, result);
  }
  return true;
}

} // namespace rocjitsu::arith
