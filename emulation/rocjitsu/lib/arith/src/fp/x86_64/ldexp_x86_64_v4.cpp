// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 FP32/FP64 scaling by powers of two with guest rounding and denormal policies.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/bits.h"
#include "common/compiler.h"
#include "common/x86_64/alu_x86_64_v4.h"
#include "fp/ldexp.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Scale FP32 by powers of two for the selected lanes. Requires validated controls; preserve
// inactive destination lanes.
template <bool Fp64, bool GuestDenormals>
void run(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
         const uint32_t *const *a, const uint32_t *b) {
  uint32_t result[Fp64 ? 2 : 1][32];
  const double scales[] = {1, 2, 4, 0.5};
  for (int lane = 0; lane < 32; lane += Fp64 ? 8 : 16) {
    if constexpr (Fp64) {
      auto low =
          _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[0] + lane)));
      auto high =
          _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a[1] + lane)));
      auto bits = _mm512_or_si512(low, _mm512_slli_epi64(high, 32));
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        bits = _mm512_and_si512(bits, _mm512_set1_epi64(INT64_MAX));
      }
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        bits = _mm512_xor_si512(bits, _mm512_set1_epi64(INT64_MIN));
      }
      if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
        bits = _mm512_castpd_si512(flush_denorm_f64(_mm512_castsi512_pd(bits)));
      }
      auto exponent =
          _mm512_cvtepi32_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + lane)));
      auto value = _mm512_scalef_pd(_mm512_castsi512_pd(bits), exponent);
      if ((instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) ||
          (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
        auto exact_exponent = _mm512_add_pd(_mm512_getexp_pd(_mm512_castsi512_pd(bits)), exponent);
        auto tiny_before_rounding =
            _mm512_cmp_pd_mask(exact_exponent, _mm512_set1_pd(-1022), _CMP_LT_OQ);
        auto zero = instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF
                        ? _mm512_setzero_pd()
                        : _mm512_castsi512_pd(_mm512_and_si512(bits, _mm512_set1_epi64(INT64_MIN)));
        value = _mm512_mask_mov_pd(value, tiny_before_rounding, zero);
      }
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
        value = prepare_omod_f64(value, instruction_flags);
        value = _mm512_mul_pd(value, _mm512_set1_pd(scales[(instruction_flags >> 6) & 3]));
      }
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        auto clamped = _mm512_min_pd(_mm512_max_pd(value, _mm512_setzero_pd()), _mm512_set1_pd(1));
        if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
          clamped =
              _mm512_mask_mov_pd(clamped, _mm512_cmp_pd_mask(value, value, _CMP_UNORD_Q), value);
        }
        value = clamped;
      }
      if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
        value = flush_denorm_f64(value);
      }
      bits = _mm512_castpd_si512(value);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(result[0] + lane),
                          _mm512_cvtepi64_epi32(bits));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(result[1] + lane),
                          _mm512_cvtepi64_epi32(_mm512_srli_epi64(bits, 32)));
    } else {
      auto bits = _mm512_loadu_si512(a[0] + lane);
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        bits = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MAX));
      }
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        bits = _mm512_xor_si512(bits, _mm512_set1_epi32(INT32_MIN));
      }
      if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
        bits = _mm512_castps_si512(flush_denorm_f32(_mm512_castsi512_ps(bits)));
      }
      auto exponent = _mm512_loadu_si512(b + lane);

      // Exponents beyond these bounds have the same overflow/underflow result;
      // bounding them also makes the integer-to-float conversion exact.
      exponent = _mm512_min_epi32(_mm512_max_epi32(exponent, _mm512_set1_epi32(-4096)),
                                  _mm512_set1_epi32(4096));
      auto value = _mm512_scalef_ps(_mm512_castsi512_ps(bits), _mm512_cvtepi32_ps(exponent));
      if ((instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) ||
          (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
        auto exact_exponent = _mm512_add_ps(_mm512_getexp_ps(_mm512_castsi512_ps(bits)),
                                            _mm512_cvtepi32_ps(exponent));
        auto tiny_before_rounding =
            _mm512_cmp_ps_mask(exact_exponent, _mm512_set1_ps(-126), _CMP_LT_OQ);
        auto zero = instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF
                        ? _mm512_setzero_ps()
                        : _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(INT32_MIN)));
        value = _mm512_mask_mov_ps(value, tiny_before_rounding, zero);
      }
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
        value = prepare_omod_f32(value, instruction_flags);
        value = _mm512_mul_ps(value, _mm512_set1_ps(scales[(instruction_flags >> 6) & 3]));
      }
      if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        auto clamped = _mm512_min_ps(_mm512_max_ps(value, _mm512_setzero_ps()), _mm512_set1_ps(1));
        if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
          clamped =
              _mm512_mask_mov_ps(clamped, _mm512_cmp_ps_mask(value, value, _CMP_UNORD_Q), value);
        }
        value = clamped;
      }
      if (GuestDenormals && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
        value = flush_denorm_f32(value);
      }
      _mm512_storeu_si512(result[0] + lane, _mm512_castps_si512(value));
    }
  }
  for (int reg = 0; reg < (Fp64 ? 2 : 1); ++reg) {
    for (int lane = 0; lane < 32; lane += 16) {
      _mm512_mask_storeu_epi32(d[reg] + lane, __mmask16(exec_mask >> lane),
                               _mm512_loadu_si512(result[reg] + lane));
    }
  }
}

// Cold repair for exceptional FP32 lanes (subnormals, overflow, underflow).
// Keeping this out of line keeps the common normal/special path frameless.
[[gnu::noinline]] __m512i repair_f32_cold(__m512i a_orig, __m512i b_orig, __m512i value,
                                          uint32_t repairs, uint64_t flags,
                                          uint32_t instruction_flags, bool quiet_snan) {
  alignas(64) uint32_t a_arr[16], b_arr[16], v_arr[16];
  _mm512_store_si512(a_arr, a_orig);
  _mm512_store_si512(b_arr, b_orig);
  _mm512_store_si512(v_arr, value);
  while (repairs) {
    const int lane = int(bit_count_zero<true>(repairs));
    repairs &= repairs - 1;
    v_arr[lane] = ldexp_f32_value_baseline(a_arr[lane], bit_cast<int32_t>(b_arr[lane]), flags,
                                           instruction_flags, quiet_snan);
  }
  return _mm512_load_si512(v_arr);
}

// Cold repair for exceptional FP64 lanes (subnormals, overflow, underflow).
[[gnu::noinline]] void repair_f64_cold(__m512i a_lo, __m512i a_hi, __m512i b_orig, __m512i &v_lo,
                                       __m512i &v_hi, uint32_t repairs, uint64_t flags,
                                       uint32_t instruction_flags, bool quiet_snan) {
  alignas(64) uint32_t alo[16], ahi[16], barr[16], vlo[16], vhi[16];
  _mm512_store_si512(alo, a_lo);
  _mm512_store_si512(ahi, a_hi);
  _mm512_store_si512(barr, b_orig);
  _mm512_store_si512(vlo, v_lo);
  _mm512_store_si512(vhi, v_hi);
  while (repairs) {
    const int lane = int(bit_count_zero<true>(repairs));
    repairs &= repairs - 1;
    const uint64_t input = uint64_t(alo[lane]) | (uint64_t(ahi[lane]) << 32);
    const uint64_t out = ldexp_f64_value_baseline(input, bit_cast<int32_t>(barr[lane]), flags,
                                                  instruction_flags, quiet_snan);
    vlo[lane] = uint32_t(out);
    vhi[lane] = uint32_t(out >> 32);
  }
  v_lo = _mm512_load_si512(vlo);
  v_hi = _mm512_load_si512(vhi);
}

// Cold FP64 clamp on 16 split-word lanes (lo, hi).
[[gnu::noinline]] void clamp_f64_cold(__m512i &lo, __m512i &hi, uint64_t flags) {
  const auto zero = _mm512_setzero_si512();
  const auto mag_hi = _mm512_and_si512(hi, _mm512_set1_epi32(INT32_MAX));
  const auto exp = _mm512_srli_epi32(mag_hi, 20);
  const __mmask16 is_nan =
      _mm512_cmpeq_epi32_mask(exp, _mm512_set1_epi32(2047)) &
      _mm512_test_epi32_mask(
          _mm512_or_si512(_mm512_and_si512(mag_hi, _mm512_set1_epi32(0xfffff)), lo),
          _mm512_set1_epi32(-1));
  const __mmask16 is_neg = _mm512_test_epi32_mask(hi, _mm512_set1_epi32(INT32_MIN));
  const __mmask16 gt_one = _mm512_cmpge_epu32_mask(mag_hi, _mm512_set1_epi32(0x3ff00000));
  __m512i clo = _mm512_mask_mov_epi32(lo, gt_one, zero);
  __m512i chi = _mm512_mask_mov_epi32(hi, gt_one, _mm512_set1_epi32(0x3ff00000));
  const __mmask16 to_zero = is_neg | is_nan;
  clo = _mm512_mask_mov_epi32(clo, to_zero, zero);
  chi = _mm512_mask_mov_epi32(chi, to_zero, zero);
  if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
    lo = _mm512_mask_mov_epi32(clo, is_nan, lo);
    hi = _mm512_mask_mov_epi32(chi, is_nan, hi);
  } else {
    lo = clo;
    hi = chi;
  }
}

// Cold full-featured FP64 exact path (modifiers, input flush, or boundary/subnormal repairs).
// Signature matches ldexp_f64_exact_x86_64_v4 (6 register args) for a frameless jmp tail call.
[[gnu::noinline]] void ldexp_f64_exact_cold_v4(uint64_t flags, uint32_t exec_mask,
                                               uint32_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *b) {
  const bool quiet_snan = ldexp_quiet_snan(flags);
  flags = ldexp_guest_flags(flags);
  const unsigned omod = (instruction_flags >> 6) & 3;
  const int delta_i = omod == 3 ? -1 : int(omod);
  const auto delta = _mm512_set1_epi32(delta_i);
  const auto zero = _mm512_setzero_si512();
  const auto one = _mm512_set1_epi32(1);
  const auto max_norm = _mm512_set1_epi32(2046);
  const auto inf_exp = _mm512_set1_epi32(2047);
  for (int lane = 0; lane < 32; lane += 16) {
    const auto a_lo = _mm512_loadu_si512(a[0] + lane);
    const auto a_hi = _mm512_loadu_si512(a[1] + lane);
    const auto b_orig = _mm512_loadu_si512(b + lane);
    auto hi = a_hi;
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      hi = _mm512_and_si512(hi, _mm512_set1_epi32(INT32_MAX));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      hi = _mm512_xor_si512(hi, _mm512_set1_epi32(INT32_MIN));
    }
    const auto mag_hi = _mm512_and_si512(hi, _mm512_set1_epi32(INT32_MAX));
    const auto exp = _mm512_srli_epi32(mag_hi, 20);
    auto adj = _mm512_min_epi32(_mm512_max_epi32(b_orig, _mm512_set1_epi32(-4096)),
                                _mm512_set1_epi32(4096));
    const auto scaled = _mm512_add_epi32(exp, adj);
    __mmask16 normal = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(exp, one), max_norm) &
                       _mm512_cmplt_epu32_mask(_mm512_sub_epi32(scaled, one), max_norm);
    auto total_adj = adj;
    if (omod) {
      const auto final_exp = _mm512_add_epi32(scaled, delta);
      normal &= _mm512_cmplt_epu32_mask(_mm512_sub_epi32(final_exp, one), max_norm);
      total_adj = _mm512_add_epi32(adj, delta);
    }

    auto out_lo = a_lo;
    auto out_hi = _mm512_add_epi32(hi, _mm512_slli_epi32(total_adj, 20));
    __mmask16 is_zero = _mm512_cmpeq_epi32_mask(mag_hi, zero) & _mm512_cmpeq_epi32_mask(a_lo, zero);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      const __mmask16 tiny = _mm512_cmpeq_epi32_mask(exp, zero);
      out_lo = _mm512_mask_mov_epi32(out_lo, tiny, zero);
      is_zero |= tiny;
    }
    const __mmask16 is_inf_nan = _mm512_cmpeq_epi32_mask(exp, inf_exp);
    const __mmask16 special = is_zero | is_inf_nan;
    if (special) {
      auto spec_hi = hi;
      if (quiet_snan) {
        const __mmask16 is_nan =
            is_inf_nan &
            _mm512_test_epi32_mask(
                _mm512_or_si512(_mm512_and_si512(mag_hi, _mm512_set1_epi32(0xfffff)), a_lo),
                _mm512_set1_epi32(-1));
        spec_hi = _mm512_mask_or_epi32(spec_hi, is_nan, spec_hi, _mm512_set1_epi32(0x00080000));
      }
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        spec_hi = _mm512_mask_and_epi32(spec_hi, is_zero, spec_hi, _mm512_set1_epi32(INT32_MIN));
      }
      if (omod) {
        spec_hi = _mm512_mask_mov_epi32(spec_hi, is_zero, zero);
      }
      out_hi = _mm512_mask_mov_epi32(out_hi, special, spec_hi);
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      clamp_f64_cold(out_lo, out_hi, flags);
    }
    uint32_t repairs = uint16_t(~(normal | special));
    if (repairs) {
      repair_f64_cold(a_lo, a_hi, b_orig, out_lo, out_hi, repairs, flags, instruction_flags,
                      quiet_snan);
    }
    const __mmask16 active = __mmask16(exec_mask >> lane);
    _mm512_mask_storeu_epi32(d[0] + lane, active, out_lo);
    _mm512_mask_storeu_epi32(d[1] + lane, active, out_hi);
  }
}

// Cold full-featured FP32 exact path (modifiers, input flush, or boundary/subnormal repairs).
// Signature matches ldexp_f32_exact_x86_64_v4 (6 register args) for a frameless jmp tail call.
[[gnu::noinline]] void ldexp_f32_exact_cold_v4(uint64_t flags, uint32_t exec_mask,
                                               uint32_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b) {
  const bool quiet_snan = ldexp_quiet_snan(flags);
  flags = ldexp_guest_flags(flags);
  const unsigned omod = (instruction_flags >> 6) & 3;
  const auto delta = _mm512_set1_epi32(omod == 3 ? -1 : int(omod));
  const auto zero = _mm512_setzero_si512();
  const auto one = _mm512_set1_epi32(1);
  const auto max_norm = _mm512_set1_epi32(254);
  const auto infinity = _mm512_set1_epi32(0x7f800000);
  for (int lane = 0; lane < 32; lane += 16) {
    const auto a_orig = _mm512_loadu_si512(a + lane);
    const auto b_orig = _mm512_loadu_si512(b + lane);
    auto raw = a_orig;
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      raw = _mm512_and_si512(raw, _mm512_set1_epi32(INT32_MAX));
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      raw = _mm512_xor_si512(raw, _mm512_set1_epi32(INT32_MIN));
    }
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      raw = _mm512_castps_si512(flush_denorm_f32(_mm512_castsi512_ps(raw)));
    }
    const auto magnitude = _mm512_and_si512(raw, _mm512_set1_epi32(INT32_MAX));
    const auto exponent = _mm512_srli_epi32(magnitude, 23);
    const auto adjustment = _mm512_min_epi32(_mm512_max_epi32(b_orig, _mm512_set1_epi32(-4096)),
                                             _mm512_set1_epi32(4096));
    const auto scaled = _mm512_add_epi32(exponent, adjustment);
    __mmask16 normal = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(exponent, one), max_norm) &
                       _mm512_cmplt_epu32_mask(_mm512_sub_epi32(scaled, one), max_norm);
    auto total_adj = adjustment;
    if (omod) {
      const auto final_exponent = _mm512_add_epi32(scaled, delta);
      normal &= _mm512_cmplt_epu32_mask(_mm512_sub_epi32(final_exponent, one), max_norm);
      total_adj = _mm512_add_epi32(adjustment, delta);
    }
    auto value = _mm512_add_epi32(raw, _mm512_slli_epi32(total_adj, 23));
    const __mmask16 zeros = _mm512_cmpeq_epi32_mask(magnitude, zero);
    const __mmask16 special = zeros | _mm512_cmpge_epi32_mask(magnitude, infinity);
    if (special) {
      const __mmask16 nan = _mm512_cmpgt_epi32_mask(magnitude, infinity);
      auto special_value =
          _mm512_mask_or_epi32(raw, nan, raw, _mm512_set1_epi32(quiet_snan ? 0x00400000 : 0));
      if (omod) {
        special_value = _mm512_mask_mov_epi32(special_value, zeros, zero);
      }
      value = _mm512_mask_mov_epi32(value, special, special_value);
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      value = _mm512_castps_si512(
          clamp_f32(_mm512_castsi512_ps(value), flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF));
    }
    const uint32_t repairs = uint16_t(~(normal | special));
    if (repairs) {
      value = repair_f32_cold(a_orig, b_orig, value, repairs, flags, instruction_flags, quiet_snan);
    }
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), value);
  }
}

} // namespace

// Frameless AVX-512 exact FP64 scaling in native 32-bit word lanes (both 16-lane
// chunks computed in registers before storing, enabling a true jmp tail call on
// modifiers, input-denorm flush, or boundary/subnormal repairs).
void ldexp_f64_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, const uint32_t *b) {
  if (instruction_flags || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) [[unlikely]] {
    return ldexp_f64_exact_cold_v4(flags, exec_mask, instruction_flags, d, a, b);
  }
  const auto zero = _mm512_setzero_si512();
  const auto one = _mm512_set1_epi32(1);
  const auto max_norm = _mm512_set1_epi32(2046);
  const auto inf_exp = _mm512_set1_epi32(2047);
  const auto qbit = _mm512_set1_epi32(ldexp_quiet_snan(flags) ? 0x00080000 : 0);

  auto eval = [&](int lane, __m512i &lo_out, __m512i &hi_out) -> uint32_t {
    const auto a_lo = _mm512_loadu_si512(a[0] + lane);
    const auto a_hi = _mm512_loadu_si512(a[1] + lane);
    const auto b_orig = _mm512_loadu_si512(b + lane);
    const auto mag_hi = _mm512_and_si512(a_hi, _mm512_set1_epi32(INT32_MAX));
    const auto exp = _mm512_srli_epi32(mag_hi, 20);
    const auto adj = _mm512_min_epi32(_mm512_max_epi32(b_orig, _mm512_set1_epi32(-4096)),
                                      _mm512_set1_epi32(4096));
    const auto scaled = _mm512_add_epi32(exp, adj);
    const __mmask16 normal = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(exp, one), max_norm) &
                             _mm512_cmplt_epu32_mask(_mm512_sub_epi32(scaled, one), max_norm);
    const __mmask16 is_zero = _mm512_cmpeq_epi32_mask(_mm512_or_si512(mag_hi, a_lo), zero);
    const __mmask16 is_inf_nan = _mm512_cmpeq_epi32_mask(exp, inf_exp);
    const __mmask16 special = is_zero | is_inf_nan;
    auto out_hi = _mm512_add_epi32(a_hi, _mm512_slli_epi32(adj, 20));
    if (special) [[unlikely]] {
      const __mmask16 is_nan =
          is_inf_nan &
          _mm512_test_epi32_mask(
              _mm512_or_si512(_mm512_and_si512(mag_hi, _mm512_set1_epi32(0xfffff)), a_lo),
              _mm512_set1_epi32(-1));
      out_hi =
          _mm512_mask_mov_epi32(out_hi, special, _mm512_mask_or_epi32(a_hi, is_nan, a_hi, qbit));
    }
    lo_out = a_lo;
    hi_out = out_hi;
    return uint16_t(~(normal | special));
  };

  __m512i lo0, hi0, lo1, hi1;
  const uint32_t bad = eval(0, lo0, hi0) | eval(16, lo1, hi1);
  if (bad) [[unlikely]] {
    return ldexp_f64_exact_cold_v4(flags, exec_mask, instruction_flags, d, a, b);
  }
  const __mmask16 m0 = __mmask16(exec_mask);
  const __mmask16 m1 = __mmask16(exec_mask >> 16);
  _mm512_mask_storeu_epi32(d[0], m0, lo0);
  _mm512_mask_storeu_epi32(d[1], m0, hi0);
  _mm512_mask_storeu_epi32(d[0] + 16, m1, lo1);
  _mm512_mask_storeu_epi32(d[1] + 16, m1, hi1);
}

// Scale FP32 by powers of two. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void ldexp_x86_64_v4(bool fp64, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
                     const uint32_t *const *a, const uint32_t *b) {
  if (fp64) {
    run<true, false>(0, exec_mask, instruction_flags, d, a, b);
  } else {
    run<false, false>(0, exec_mask, instruction_flags, d, a, b);
  }
}

// Scale FP32 by powers of two. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void ldexp_guest_x86_64_v4(bool fp64, uint64_t flags, uint32_t exec_mask,
                           uint32_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
                           const uint32_t *b) {
  if (fp64) {
    run<true, true>(flags, exec_mask, instruction_flags, d, a, b);
  } else {
    run<false, true>(flags, exec_mask, instruction_flags, d, a, b);
  }
}

// Frameless AVX-512 exact FP32 scaling: zero pushes, zero stack spills, true
// jmp tail call for modifiers, input flush, or boundary/subnormal lanes.
void ldexp_f32_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *d, const uint32_t *a, const uint32_t *b) {
  if (instruction_flags || (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) [[unlikely]] {
    return ldexp_f32_exact_cold_v4(flags, exec_mask, instruction_flags, d, a, b);
  }
  const auto zero = _mm512_setzero_si512();
  const auto one = _mm512_set1_epi32(1);
  const auto max_norm = _mm512_set1_epi32(254);
  const auto infinity = _mm512_set1_epi32(0x7f800000);
  const auto qbit = _mm512_set1_epi32(ldexp_quiet_snan(flags) ? 0x00400000 : 0);

  auto eval = [&](int lane, __m512i &out) -> uint32_t {
    const auto raw = _mm512_loadu_si512(a + lane);
    const auto b_orig = _mm512_loadu_si512(b + lane);
    const auto magnitude = _mm512_and_si512(raw, _mm512_set1_epi32(INT32_MAX));
    const auto exponent = _mm512_srli_epi32(magnitude, 23);
    const auto adjustment = _mm512_min_epi32(_mm512_max_epi32(b_orig, _mm512_set1_epi32(-4096)),
                                             _mm512_set1_epi32(4096));
    const auto scaled = _mm512_add_epi32(exponent, adjustment);
    const __mmask16 normal = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(exponent, one), max_norm) &
                             _mm512_cmplt_epu32_mask(_mm512_sub_epi32(scaled, one), max_norm);
    const __mmask16 special =
        _mm512_cmpeq_epi32_mask(magnitude, zero) | _mm512_cmpge_epi32_mask(magnitude, infinity);
    auto value = _mm512_add_epi32(raw, _mm512_slli_epi32(adjustment, 23));
    if (special) [[unlikely]] {
      const __mmask16 nan = _mm512_cmpgt_epi32_mask(magnitude, infinity);
      value = _mm512_mask_mov_epi32(value, special, _mm512_mask_or_epi32(raw, nan, raw, qbit));
    }
    out = value;
    return uint16_t(~(normal | special));
  };

  __m512i v0, v1;
  const uint32_t bad = eval(0, v0) | eval(16, v1);
  if (bad) [[unlikely]] {
    return ldexp_f32_exact_cold_v4(flags, exec_mask, instruction_flags, d, a, b);
  }
  _mm512_mask_storeu_epi32(d, __mmask16(exec_mask), v0);
  _mm512_mask_storeu_epi32(d + 16, __mmask16(exec_mask >> 16), v1);
}

} // namespace rocjitsu::arith
