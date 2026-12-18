// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP32/FP64 scaling by powers of two with guest rounding and denormal policies.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/bits.h"
#include "common/compiler.h"
#include "common/x86_64/alu_x86_64_v3.h"
#include "fp/ldexp.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Clamp signed 64-bit lanes to the supplied inclusive bounds.
__m256i clamp64(__m256i value, int low, int high) {
  auto lo = _mm256_set1_epi64x(low), hi = _mm256_set1_epi64x(high);
  value = _mm256_blendv_epi8(value, lo, _mm256_cmpgt_epi64(lo, value));
  return _mm256_blendv_epi8(value, hi, _mm256_cmpgt_epi64(value, hi));
}

// Scale FP64 by powers of two, including subnormal inputs and outputs.
template <bool GuestDenormals>
void run64(uint64_t flags, uint32_t instruction_flags, uint32_t result[2][32],
           const uint32_t *const *a, const uint32_t *b) {
  auto keep = _mm256_set1_epi64x(instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A ? INT64_MAX : -1);
  auto flip = _mm256_set1_epi64x(instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A ? INT64_MIN : 0);
  const double scales[] = {1, 2, 4, 0.5};
  for (int lane = 0; lane < 32; lane += 4) {
    auto low =
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a[0] + lane)));
    auto high =
        _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a[1] + lane)));
    auto raw = _mm256_or_si256(low, _mm256_slli_epi64(high, 32));
    auto power = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + lane));
    power = _mm_min_epi32(_mm_max_epi32(power, _mm_set1_epi32(-4096)), _mm_set1_epi32(4096));
    auto adjustment = _mm256_cvtepi32_epi64(power);
    raw = _mm256_xor_si256(_mm256_and_si256(raw, keep), flip);
    if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
      raw = _mm256_castpd_si256(flush_denorm_f64(_mm256_castsi256_pd(raw)));
    }
    auto magnitude = _mm256_and_si256(raw, _mm256_set1_epi64x(INT64_MAX));
    auto subnormal = _mm256_cmpgt_epi64(_mm256_set1_epi64x(INT64_C(0x10000000000000)), magnitude);
    auto small = _mm256_and_si256(raw, subnormal);
    auto scaled =
        _mm256_castpd_si256(_mm256_mul_pd(_mm256_castsi256_pd(small), _mm256_set1_pd(0x1p54)));
    auto normalized = _mm256_blendv_epi8(raw, scaled, subnormal);
    auto exponent =
        _mm256_srli_epi64(_mm256_and_si256(normalized, _mm256_set1_epi64x(INT64_MAX)), 52);
    exponent = _mm256_add_epi64(exponent, adjustment);
    exponent = _mm256_sub_epi64(exponent, _mm256_and_si256(subnormal, _mm256_set1_epi64x(54)));
    auto significand =
        _mm256_and_si256(normalized, _mm256_set1_epi64x((INT64_MIN | INT64_C(0xfffffffffffff))));
    auto normal = _mm256_or_si256(significand, _mm256_slli_epi64(clamp64(exponent, 1, 2046), 52));

    // Move an underflowing value into the normal range, then round once on
    // scaling back down. Clamping the integer exponent prevents wraparound.
    auto raised = _mm256_add_epi64(exponent, _mm256_set1_epi64x(54));
    auto tiny = _mm256_or_si256(significand, _mm256_slli_epi64(clamp64(raised, 1, 2046), 52));
    auto underflow =
        _mm256_castpd_si256(_mm256_mul_pd(_mm256_castsi256_pd(tiny), _mm256_set1_pd(0x1p-54)));
    auto bits =
        _mm256_blendv_epi8(normal, underflow, _mm256_cmpgt_epi64(_mm256_set1_epi64x(1), exponent));
    auto sign = _mm256_and_si256(raw, _mm256_set1_epi64x(INT64_MIN));
    bits = _mm256_blendv_epi8(bits, sign, _mm256_cmpgt_epi64(_mm256_set1_epi64x(-52), exponent));
    bits = _mm256_blendv_epi8(
        bits, _mm256_or_si256(sign, _mm256_set1_epi64x(INT64_C(0x7ff0000000000000))),
        _mm256_cmpgt_epi64(exponent, _mm256_set1_epi64x(2046)));
    auto special = _mm256_or_si256(
        _mm256_cmpeq_epi64(magnitude, _mm256_setzero_si256()),
        _mm256_cmpgt_epi64(magnitude, _mm256_set1_epi64x(INT64_C(0x7ff0000000000000) - 1)));
    auto quiet = _mm256_and_si256(
        _mm256_cmpgt_epi64(magnitude, _mm256_set1_epi64x(INT64_C(0x7ff0000000000000))),
        _mm256_set1_epi64x(INT64_C(0x8000000000000)));
    bits = _mm256_blendv_epi8(bits, _mm256_or_si256(raw, quiet), special);
    auto value = _mm256_castsi256_pd(bits);
    if ((instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) ||
        (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
      auto finite = _mm256_cmpgt_epi64(_mm256_set1_epi64x(INT64_C(0x7ff0000000000000)), magnitude);
      auto tiny_before_rounding =
          _mm256_and_si256(finite, _mm256_cmpgt_epi64(_mm256_set1_epi64x(1), exponent));
      auto zero = instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF ? _mm256_setzero_pd()
                                                                      : _mm256_castsi256_pd(sign);
      value = _mm256_blendv_pd(value, zero, _mm256_castsi256_pd(tiny_before_rounding));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
      value = prepare_omod_f64(value, instruction_flags);
      value = _mm256_mul_pd(value, _mm256_set1_pd(scales[(instruction_flags >> 6) & 3]));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      auto clamped = _mm256_min_pd(_mm256_max_pd(value, _mm256_setzero_pd()), _mm256_set1_pd(1));
      if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
        clamped = _mm256_blendv_pd(clamped, value, _mm256_cmp_pd(value, value, _CMP_UNORD_Q));
      }
      value = clamped;
    }
    if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      value = flush_denorm_f64(value);
    }
    bits = _mm256_castpd_si256(value);
    auto packed = _mm256_permutevar8x32_epi32(bits, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(result[0] + lane), _mm256_castsi256_si128(packed));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(result[1] + lane),
                     _mm256_extracti128_si256(packed, 1));
  }
}

// Unsigned range test 1 <= x <= MaxNorm using a single signed AVX2 compare.
[[gnu::always_inline]] inline __m256i in_normal_range(__m256i x, int max_norm) {
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(INT32_MIN + max_norm),
                            _mm256_sub_epi32(x, _mm256_set1_epi32(INT32_MIN + 1)));
}

[[gnu::noinline]] __m256i repair_f32_cold(__m256i a_orig, __m256i b_orig, __m256i value,
                                          uint32_t repairs, uint64_t flags,
                                          uint32_t instruction_flags, bool quiet_snan) {
  alignas(32) uint32_t a_arr[8], b_arr[8], v_arr[8];
  _mm256_store_si256(reinterpret_cast<__m256i *>(a_arr), a_orig);
  _mm256_store_si256(reinterpret_cast<__m256i *>(b_arr), b_orig);
  _mm256_store_si256(reinterpret_cast<__m256i *>(v_arr), value);
  while (repairs) {
    const int lane = int(bit_count_zero<true>(repairs));
    repairs &= repairs - 1;
    v_arr[lane] = ldexp_f32_value_baseline(a_arr[lane], bit_cast<int32_t>(b_arr[lane]), flags,
                                           instruction_flags, quiet_snan);
  }
  return _mm256_load_si256(reinterpret_cast<const __m256i *>(v_arr));
}

[[gnu::noinline]] void repair_f64_cold(__m256i a_lo, __m256i a_hi, __m256i b_orig, __m256i &v_lo,
                                       __m256i &v_hi, uint32_t repairs, uint64_t flags,
                                       uint32_t instruction_flags, bool quiet_snan) {
  alignas(32) uint32_t alo[8], ahi[8], barr[8], vlo[8], vhi[8];
  _mm256_store_si256(reinterpret_cast<__m256i *>(alo), a_lo);
  _mm256_store_si256(reinterpret_cast<__m256i *>(ahi), a_hi);
  _mm256_store_si256(reinterpret_cast<__m256i *>(barr), b_orig);
  _mm256_store_si256(reinterpret_cast<__m256i *>(vlo), v_lo);
  _mm256_store_si256(reinterpret_cast<__m256i *>(vhi), v_hi);
  while (repairs) {
    const int lane = int(bit_count_zero<true>(repairs));
    repairs &= repairs - 1;
    const uint64_t input = uint64_t(alo[lane]) | (uint64_t(ahi[lane]) << 32);
    const uint64_t out = ldexp_f64_value_baseline(input, bit_cast<int32_t>(barr[lane]), flags,
                                                  instruction_flags, quiet_snan);
    vlo[lane] = uint32_t(out);
    vhi[lane] = uint32_t(out >> 32);
  }
  v_lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(vlo));
  v_hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(vhi));
}

[[gnu::noinline]] void clamp_f64_cold(__m256i &lo, __m256i &hi, uint64_t flags) {
  const auto zero = _mm256_setzero_si256();
  const auto mag_hi = _mm256_and_si256(hi, _mm256_set1_epi32(INT32_MAX));
  const auto exp = _mm256_srli_epi32(mag_hi, 20);
  const auto frac_nz = _mm256_xor_si256(
      _mm256_cmpeq_epi32(_mm256_or_si256(_mm256_and_si256(mag_hi, _mm256_set1_epi32(0xfffff)), lo),
                         zero),
      _mm256_set1_epi32(-1));
  const auto is_nan = _mm256_and_si256(_mm256_cmpeq_epi32(exp, _mm256_set1_epi32(2047)), frac_nz);
  const auto is_neg = _mm256_cmpgt_epi32(zero, hi);
  const auto gt_one = _mm256_cmpgt_epi32(mag_hi, _mm256_set1_epi32(0x3fefffff));
  auto clo = _mm256_andnot_si256(gt_one, lo);
  auto chi = _mm256_blendv_epi8(hi, _mm256_set1_epi32(0x3ff00000), gt_one);
  const auto to_zero = _mm256_or_si256(is_neg, is_nan);
  clo = _mm256_andnot_si256(to_zero, clo);
  chi = _mm256_andnot_si256(to_zero, chi);
  if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
    lo = _mm256_blendv_epi8(clo, lo, is_nan);
    hi = _mm256_blendv_epi8(chi, hi, is_nan);
  } else {
    lo = clo;
    hi = chi;
  }
}

// Scale FP64 by powers of two for the selected lanes. Requires validated controls; preserve
// inactive destination lanes.
template <bool GuestDenormals>
void run(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
         const uint32_t *const *a, const uint32_t *b) {
  uint32_t result[2][32];
  run64<GuestDenormals>(flags, instruction_flags, result, a, b);
  for (int reg = 0; reg < 2; ++reg) {
    for (int lane = 0; lane < 32; lane += 8) {
      auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                              _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
      _mm256_maskstore_epi32(
          reinterpret_cast<int *>(d[reg] + lane), lane_exec_mask,
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(result[reg] + lane)));
    }
  }
}

// Cold full-featured AVX2 FP64 exact path (modifiers, input flush, or repairs).
// Encodes start_lane in flags[61:56] and quiet_snan in flags[63] for a 6-reg-arg jmp tail call.
[[gnu::noinline]] void ldexp_f64_exact_cold_v3(uint64_t flags, uint32_t exec_mask,
                                               uint32_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *b) {
  const bool quiet_snan = ldexp_quiet_snan(flags);
  const int start_lane = ldexp_start_lane(flags);
  flags = ldexp_guest_flags(flags);
  const unsigned omod = (instruction_flags >> 6) & 3;
  const auto delta = _mm256_set1_epi32(omod == 3 ? -1 : int(omod));
  const auto zero = _mm256_setzero_si256();
  const auto inf_exp = _mm256_set1_epi32(2047);
  const auto bit_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  for (int lane = start_lane; lane < 32; lane += 8) {
    const auto a_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[0] + lane));
    const auto a_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[1] + lane));
    const auto b_orig = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    auto hi = a_hi;
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      hi = _mm256_and_si256(hi, _mm256_set1_epi32(INT32_MAX));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      hi = _mm256_xor_si256(hi, _mm256_set1_epi32(INT32_MIN));
    }
    const auto mag_hi = _mm256_and_si256(hi, _mm256_set1_epi32(INT32_MAX));
    const auto exp = _mm256_srli_epi32(mag_hi, 20);
    const auto adj = _mm256_min_epi32(_mm256_max_epi32(b_orig, _mm256_set1_epi32(-4096)),
                                      _mm256_set1_epi32(4096));
    const auto scaled = _mm256_add_epi32(exp, adj);
    auto normal = _mm256_and_si256(in_normal_range(exp, 2046), in_normal_range(scaled, 2046));
    auto total_adj = adj;
    if (omod) {
      const auto final_exp = _mm256_add_epi32(scaled, delta);
      normal = _mm256_and_si256(normal, in_normal_range(final_exp, 2046));
      total_adj = _mm256_add_epi32(adj, delta);
    }

    auto out_lo = a_lo;
    auto out_hi = _mm256_add_epi32(hi, _mm256_slli_epi32(total_adj, 20));
    auto is_zero =
        _mm256_and_si256(_mm256_cmpeq_epi32(mag_hi, zero), _mm256_cmpeq_epi32(a_lo, zero));
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      const auto tiny = _mm256_cmpeq_epi32(exp, zero);
      out_lo = _mm256_andnot_si256(tiny, out_lo);
      is_zero = _mm256_or_si256(is_zero, tiny);
    }
    const auto is_inf_nan = _mm256_cmpeq_epi32(exp, inf_exp);
    const auto special = _mm256_or_si256(is_zero, is_inf_nan);
    if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) {
      auto spec_hi = hi;
      if (quiet_snan) {
        const auto frac_nz = _mm256_xor_si256(
            _mm256_cmpeq_epi32(
                _mm256_or_si256(_mm256_and_si256(mag_hi, _mm256_set1_epi32(0xfffff)), a_lo), zero),
            _mm256_set1_epi32(-1));
        const auto is_nan = _mm256_and_si256(is_inf_nan, frac_nz);
        spec_hi = _mm256_or_si256(spec_hi, _mm256_and_si256(is_nan, _mm256_set1_epi32(0x00080000)));
      }
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        spec_hi = _mm256_blendv_epi8(
            spec_hi, _mm256_and_si256(spec_hi, _mm256_set1_epi32(INT32_MIN)), is_zero);
      }
      if (omod) {
        spec_hi = _mm256_andnot_si256(is_zero, spec_hi);
      }
      out_hi = _mm256_blendv_epi8(out_hi, spec_hi, special);
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      clamp_f64_cold(out_lo, out_hi, flags);
    }
    const uint32_t repairs =
        (~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(normal, special))))) &
        unsigned(exec_mask >> lane) & 0xffU;
    if (repairs) {
      repair_f64_cold(a_lo, a_hi, b_orig, out_lo, out_hi, repairs, flags, instruction_flags,
                      quiet_snan);
    }
    const auto active = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)), bit_shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[0] + lane), active, out_lo);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[1] + lane), active, out_hi);
  }
}

// Cold full-featured AVX2 FP32 exact path (modifiers, input flush, or repairs).
// Encodes start_lane in flags[61:56] and quiet_snan in flags[63] for a 6-reg-arg jmp tail call.
[[gnu::noinline]] void ldexp_f32_exact_cold_v3(uint64_t flags, uint32_t exec_mask,
                                               uint32_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b) {
  const bool quiet_snan = ldexp_quiet_snan(flags);
  const int start_lane = ldexp_start_lane(flags);
  flags = ldexp_guest_flags(flags);
  const unsigned omod = (instruction_flags >> 6) & 3;
  const auto delta = _mm256_set1_epi32(omod == 3 ? -1 : int(omod));
  const auto zero = _mm256_setzero_si256(), infinity = _mm256_set1_epi32(0x7f800000);
  const auto bit_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  for (int lane = start_lane; lane < 32; lane += 8) {
    const auto a_orig = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    const auto b_orig = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    auto raw = a_orig;
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      raw = _mm256_and_si256(raw, _mm256_set1_epi32(INT32_MAX));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      raw = _mm256_xor_si256(raw, _mm256_set1_epi32(INT32_MIN));
    }
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      raw = _mm256_castps_si256(flush_denorm_f32(_mm256_castsi256_ps(raw)));
    }
    const auto magnitude = _mm256_and_si256(raw, _mm256_set1_epi32(INT32_MAX));
    const auto exponent = _mm256_srli_epi32(magnitude, 23);
    const auto adjustment = _mm256_min_epi32(_mm256_max_epi32(b_orig, _mm256_set1_epi32(-4096)),
                                             _mm256_set1_epi32(4096));
    const auto scaled = _mm256_add_epi32(exponent, adjustment);
    auto normal = _mm256_and_si256(in_normal_range(exponent, 254), in_normal_range(scaled, 254));
    auto total_adj = adjustment;
    if (omod) {
      const auto final_exponent = _mm256_add_epi32(scaled, delta);
      normal = _mm256_and_si256(normal, in_normal_range(final_exponent, 254));
      total_adj = _mm256_add_epi32(adjustment, delta);
    }
    auto value = _mm256_add_epi32(raw, _mm256_slli_epi32(total_adj, 23));
    const auto zeros = _mm256_cmpeq_epi32(magnitude, zero);
    const auto special =
        _mm256_or_si256(zeros, _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f7fffff)));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) {
      const auto quiet = _mm256_and_si256(_mm256_cmpgt_epi32(magnitude, infinity),
                                          _mm256_set1_epi32(quiet_snan ? 0x00400000 : 0));
      auto special_value = _mm256_or_si256(raw, quiet);
      if (omod) {
        special_value = _mm256_andnot_si256(zeros, special_value);
      }
      value = _mm256_blendv_epi8(value, special_value, special);
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      value = _mm256_castps_si256(
          clamp_f32(_mm256_castsi256_ps(value), flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF));
    }
    const uint32_t repairs =
        (~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(normal, special))))) &
        unsigned(exec_mask >> lane) & 0xffU;
    if (repairs) {
      value = repair_f32_cold(a_orig, b_orig, value, repairs, flags, instruction_flags, quiet_snan);
    }
    const auto active = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)), bit_shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), active, value);
  }
}

} // namespace

// Frameless AVX2 exact FP64 scaling in native 32-bit word lanes (8 lanes/iter).
void ldexp_f64_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, const uint32_t *b) {
  if (instruction_flags || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) [[unlikely]] {
    return ldexp_f64_exact_cold_v3(flags, exec_mask, instruction_flags, d, a, b);
  }
  const auto zero = _mm256_setzero_si256();
  const auto inf_exp = _mm256_set1_epi32(2047);
  const auto bit_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  const auto qbit = _mm256_set1_epi32(ldexp_quiet_snan(flags) ? 0x00080000 : 0);
  RJ_ARITH_UNROLL(4)
  for (int lane = 0; lane < 32; lane += 8) {
    const auto a_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[0] + lane));
    const auto a_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[1] + lane));
    const auto b_orig = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    const auto mag_hi = _mm256_and_si256(a_hi, _mm256_set1_epi32(INT32_MAX));
    const auto exp = _mm256_srli_epi32(mag_hi, 20);
    const auto adj = _mm256_min_epi32(_mm256_max_epi32(b_orig, _mm256_set1_epi32(-4096)),
                                      _mm256_set1_epi32(4096));
    const auto scaled = _mm256_add_epi32(exp, adj);
    const auto normal = _mm256_and_si256(in_normal_range(exp, 2046), in_normal_range(scaled, 2046));
    const auto is_zero = _mm256_cmpeq_epi32(_mm256_or_si256(mag_hi, a_lo), zero);
    const auto is_inf_nan = _mm256_cmpeq_epi32(exp, inf_exp);
    const auto special = _mm256_or_si256(is_zero, is_inf_nan);
    if ((~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(normal, special))))) &
        unsigned(exec_mask >> lane) & 0xffU) [[unlikely]] {
      return ldexp_f64_exact_cold_v3(pack_ldexp_start_lane(flags, lane), exec_mask,
                                     instruction_flags, d, a, b);
    }
    auto out_hi = _mm256_add_epi32(a_hi, _mm256_slli_epi32(adj, 20));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) [[unlikely]] {
      const auto frac_nz = _mm256_xor_si256(
          _mm256_cmpeq_epi32(
              _mm256_or_si256(_mm256_and_si256(mag_hi, _mm256_set1_epi32(0xfffff)), a_lo), zero),
          _mm256_set1_epi32(-1));
      const auto spec_hi =
          _mm256_or_si256(a_hi, _mm256_and_si256(_mm256_and_si256(is_inf_nan, frac_nz), qbit));
      out_hi = _mm256_blendv_epi8(out_hi, spec_hi, special);
    }
    const auto active = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)), bit_shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[0] + lane), active, a_lo);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d[1] + lane), active, out_hi);
  }
}

// Scale FP64 with nearest rounding and guest denormal/output controls.
void ldexp_f64_loose_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, const uint32_t *b) {
  (void)run<false>;
  (void)run<true>;
  return ldexp_f64_exact_x86_64_v3(pack_ldexp_flags(flags, true), exec_mask, instruction_flags, d,
                                   a, b);
}

// Frameless AVX2 exact FP32 scaling: zero pushes, zero stack spills, true jmp tail call.
void ldexp_f32_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *d, const uint32_t *a, const uint32_t *b) {
  if (instruction_flags || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) [[unlikely]] {
    return ldexp_f32_exact_cold_v3(flags, exec_mask, instruction_flags, d, a, b);
  }
  const auto zero = _mm256_setzero_si256(), infinity = _mm256_set1_epi32(0x7f800000);
  const auto bit_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  const auto qbit = _mm256_set1_epi32(ldexp_quiet_snan(flags) ? 0x00400000 : 0);
  RJ_ARITH_UNROLL(4)
  for (int lane = 0; lane < 32; lane += 8) {
    const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    const auto b_orig = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane));
    const auto magnitude = _mm256_and_si256(raw, _mm256_set1_epi32(INT32_MAX));
    const auto exponent = _mm256_srli_epi32(magnitude, 23);
    const auto adjustment = _mm256_min_epi32(_mm256_max_epi32(b_orig, _mm256_set1_epi32(-4096)),
                                             _mm256_set1_epi32(4096));
    const auto scaled = _mm256_add_epi32(exponent, adjustment);
    const auto normal =
        _mm256_and_si256(in_normal_range(exponent, 254), in_normal_range(scaled, 254));
    const auto special =
        _mm256_or_si256(_mm256_cmpeq_epi32(magnitude, zero),
                        _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f7fffff)));
    if ((~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(normal, special))))) &
        unsigned(exec_mask >> lane) & 0xffU) [[unlikely]] {
      return ldexp_f32_exact_cold_v3(pack_ldexp_start_lane(flags, lane), exec_mask,
                                     instruction_flags, d, a, b);
    }
    auto value = _mm256_add_epi32(raw, _mm256_slli_epi32(adjustment, 23));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) [[unlikely]] {
      const auto quiet = _mm256_and_si256(_mm256_cmpgt_epi32(magnitude, infinity), qbit);
      value = _mm256_blendv_epi8(value, _mm256_or_si256(raw, quiet), special);
    }
    const auto active = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)), bit_shifts);
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), active, value);
  }
}

} // namespace rocjitsu::arith
