// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX-512 exact FP16 FMA and packed FMA fast paths using instruction-local rounding and scalar
// repair. CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/compiler.h"
#include "common/sdwa_output.h"
#include "common/simd.h"
#include "common/validation.h"
#include "conversion/x86_64/lanes.h"
#include "fp/packed_fma.h"
#include "fp/scalar_repair.h"
#include "fp/x86_64/fma_exact_x86_64_v4.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

namespace {

// Replace bad FP16 FMA lanes with scalar-model results and accumulate causes for reporting
// lanes.
[[gnu::noinline]] __m512i repair_half_fma(__m512i result, __mmask16 bad, uint64_t flags,
                                          uint32_t instruction_flags, const uint32_t *a,
                                          const uint32_t *b, const uint32_t *c, bool rdna3,
                                          __mmask16 reporting, uint32_t &causes) {
  uint32_t repaired[16];
  _mm512_storeu_si512(repaired, result);
  for (int i = 0; i < 16; ++i) {
    if (!((bad >> i) & 1)) {
      continue;
    }
    uint16_t x = uint16_t(a[i] >> (instruction_flags & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
    uint16_t y = uint16_t(b[i] >> (instruction_flags & RJ_ARITH_ALU_HIGH_B ? 16 : 0));
    uint16_t z = uint16_t(c[i] >> (instruction_flags & RJ_ARITH_ALU_HIGH_C ? 16 : 0));
    auto status = (reporting >> i) & 1 ? &causes : nullptr;
    repaired[i] = repair_fma_f16(x, y, z, flags, instruction_flags, rdna3, status);
  }
  return _mm512_loadu_si512(repaired);
}

} // namespace

// Round-to-odd staging implements the inherited fp_mode.h
// finite FP16 FMA model without FP32/FP64 double rounding. Every finite FP16
// product and nonzero cancellation is normal in FP32. Existing rj-arith status
// rules are derived from the same bounds; CLAMP suppresses all half-FMA causes.
void half_fma_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                              uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c,
                              uint32_t *state, bool rdna3) {
  const unsigned omod = (instruction_flags >> 6) & 3;
  const bool report = reports_fp_status(flags) && !(instruction_flags & RJ_ARITH_ALU_CLAMP);
  const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
  __m512i results[2];
  uint32_t causes = 0;
  for (int lane = 0; lane < 32; lane += 16) {
    const uint32_t *inputs[] = {a, b, c};
    __m512 values[3];
    __mmask16 input_denormal = 0, bad = 0;
    RJ_ARITH_UNROLL(3)
    for (int operand = 0; operand < 3; ++operand) {
      auto bits = _mm512_loadu_si512(inputs[operand] + lane);
      if (instruction_flags & (RJ_ARITH_ALU_HIGH_A << operand)) {
        bits = _mm512_srli_epi32(bits, 16);
      }
      bits = _mm512_and_si512(bits, _mm512_set1_epi32(0xffff));
      if (instruction_flags & (RJ_ARITH_ALU_ABS_A << operand)) {
        bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fff));
      }
      if (instruction_flags & (RJ_ARITH_ALU_NEG_A << operand)) {
        bits = _mm512_xor_si512(bits, _mm512_set1_epi32(0x8000));
      }
      auto magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fff));
      bad |= _mm512_cmpge_epu32_mask(magnitude, _mm512_set1_epi32(0x7c00));
      auto denormal = _mm512_cmplt_epu32_mask(_mm512_sub_epi32(magnitude, _mm512_set1_epi32(1)),
                                              _mm512_set1_epi32(0x3ff));
      if (report) {
        input_denormal |= denormal;
      }
      if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        bits = _mm512_mask_and_epi32(bits, denormal, bits, _mm512_set1_epi32(0x8000));
      }
      values[operand] = _mm512_cvt_roundph_ps(_mm512_cvtepi32_epi16(bits), _MM_FROUND_NO_EXC);
    }
    __m256i h;
    __m512i odd;
    __m512 down, up;
    // Status reporting always keeps the round-to-odd staging below, because the status rules
    // read its directed bounds, which the native route does not produce.
    bool used_odd = true;
    if (rounding == 0 && !report) {
      auto rf = _mm512_fmadd_round_ps(values[0], values[1], values[2],
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      auto ri = _mm512_castps_si512(rf);
      auto rmag = _mm512_and_si512(ri, _mm512_set1_epi32(0x7fffffff));
      auto low13 = _mm512_and_si512(ri, _mm512_set1_epi32(0x1fff));
      // 0x38800000 is 2^-14, the smallest FP16 normal; 0x1000 is the low-13-bit pattern of an
      // exact FP16 midpoint. Away from both, the single-rounded FP32 result is a full ulp32
      // from any midpoint and the exact product-sum is within half an ulp32 of it, so the
      // second rounding cannot resolve a tie differently than the exact value would.
      __mmask16 need = _mm512_cmple_epu32_mask(rmag, _mm512_set1_epi32(0x38800000)) |
                       _mm512_cmpeq_epi32_mask(low13, _mm512_set1_epi32(0x1000));
      if (!need) {
        odd = ri;
        h = _mm512_cvt_roundps_ph(rf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        used_odd = false;
      }
    }
    if (used_odd) {
      odd = half_fma_odd(values, rounding, down, up);
      h = narrow_half(_mm512_castsi512_ps(odd), rounding);
    }
    auto half = _mm512_cvtepu16_epi32(h);
    if (report) {
      const __mmask16 active = __mmask16(exec_mask >> lane) & ~bad;
      auto different = _mm512_cmp_ps_mask(down, up, _CMP_NEQ_OQ);
      auto rounded = _mm512_cvt_roundph_ps(h, _MM_FROUND_NO_EXC);
      auto inexact = active & (different | _mm512_cmp_ps_mask(rounded, down, _CMP_NEQ_OQ));
      auto magnitude = _mm512_and_si512(odd, _mm512_set1_epi32(0x7fffffff));

      // Existing tininess threshold: 2^-14 - 2^-26, excluding the midpoint.
      auto tiny = _mm512_cmplt_epu32_mask(magnitude, _mm512_set1_epi32(0x387ff000));
      auto hm = _mm512_and_si512(half, _mm512_set1_epi32(0x7fff));
      if (!omod && inexact) {
        causes |= RJ_ARITH_EXCEPTION_INEXACT;
      }
      if (!omod && (inexact & tiny)) {
        causes |= RJ_ARITH_EXCEPTION_UNDERFLOW;
      }
      if (active & _mm512_cmpeq_epi32_mask(hm, _mm512_set1_epi32(0x7c00))) {
        causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
      }
      if ((omod == 1 || omod == 2) &&
          (active & _mm512_cmplt_epi32_mask(hm, _mm512_set1_epi32(0x7c00)) &
           _mm512_cmpge_epi32_mask(_mm512_srli_epi32(hm, 10), _mm512_set1_epi32(31 - omod)))) {
        causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
      }
      if (active & input_denormal) {
        causes |= RJ_ARITH_EXCEPTION_INPUT_DENORM;
      }
    }
    if (omod) {
      // Inherited OMOD acts on the already-rounded half, flushes tiny
      // intermediates, then scales and narrows with guest rounding.
      half = finish_half_fma(half, odd, flags & ~RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                             instruction_flags & ~RJ_ARITH_ALU_CLAMP);
      auto magnitude = _mm512_and_si512(half, _mm512_set1_epi32(0x7fff));
      auto tiny = half_fma_tiny_mask(half, odd, rounding);
      half = _mm512_mask_mov_epi32(half, tiny, _mm512_setzero_si512());
      if (omod == 3) {
        half = _mm512_mask_and_epi32(half,
                                     _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(0x800)),
                                     half, _mm512_set1_epi32(0x8000));
      }
      auto wide = _mm512_cvt_roundph_ps(_mm512_cvtepi32_epi16(half), _MM_FROUND_NO_EXC);
      wide = _mm512_mul_ps(wide, _mm512_set1_ps(omod == 3 ? 0.5f : omod == 1 ? 2.0f : 4.0f));
      half = _mm512_cvtepu16_epi32(narrow_half(wide, rounding));
      half = finish_half_fma(half, odd, flags & ~RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                             instruction_flags);
    } else {
      half = finish_half_fma(half, odd, flags, instruction_flags);
    }
    if (bad) {
      half = repair_half_fma(half, bad, flags, instruction_flags, a + lane, b + lane, c + lane,
                             rdna3, report ? __mmask16(exec_mask >> lane) : 0, causes);
    }
    const unsigned shift = instruction_flags & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
    results[lane / 16] = _mm512_or_si512(
        _mm512_slli_epi32(half, shift),
        _mm512_and_si512(_mm512_loadu_si512(d + lane), _mm512_set1_epi32(~(0xffffU << shift))));
  }
  for (int lane = 0; lane < 32; lane += 16) {
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), results[lane / 16]);
  }
  if (reports_fp_status(flags)) {
    *state |= causes;
  }
}

namespace {

// Replace infinity/NaN input halves with the scalar half-FMA model, which owns the special-value
// and NaN-quieting rules. Indexed by packed half so each half uses its own mode. The contiguous
// packed route runs only without status reporting, so no causes are accumulated here.
[[gnu::noinline]] __m256i repair_packed_half_fma(__m256i result, __mmask16 bad_halves, int base,
                                                 uint64_t flags, const uint32_t modes[2],
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, bool rdna3) {
  alignas(32) uint16_t repaired[16];
  _mm256_store_si256(reinterpret_cast<__m256i *>(repaired), result);
  for (unsigned m = bad_halves; m; m &= m - 1) {
    const int hidx = __builtin_ctz(m);
    const int lane = base + (hidx >> 1);
    const int half = hidx & 1;
    const uint32_t mode = modes[half];
    uint16_t x = uint16_t(a[lane] >> (mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
    uint16_t y = uint16_t(b[lane] >> (mode & RJ_ARITH_ALU_HIGH_B ? 16 : 0));
    uint16_t z = uint16_t(c[lane] >> (mode & RJ_ARITH_ALU_HIGH_C ? 16 : 0));
    repaired[hidx] = repair_fma_f16(x, y, z, flags, mode, rdna3);
  }
  return _mm256_load_si256(reinterpret_cast<const __m256i *>(repaired));
}

// Expand 8 lane-active bits into 16 half-active bits (each bit duplicated for lo/hi half).
inline __mmask16 dup_8_to_16(uint32_t mask8) {
  uint32_t x = mask8 & 0xffu;
  x = (x | (x << 4)) & 0x0f0fu;
  x = (x | (x << 2)) & 0x3333u;
  x = (x | (x << 1)) & 0x5555u;
  return __mmask16(x | (x << 1));
}

} // namespace

// Preserve original sources until both packed halves are computed, including
// when D aliases an input selected by the second half.
void packed_fma_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, const uint32_t modes[2],
                                uint32_t *d, const uint32_t *a, const uint32_t *b,
                                const uint32_t *c, uint32_t *state, bool rdna3) {
  constexpr uint32_t kHighABC = RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_HIGH_B | RJ_ARITH_ALU_HIGH_C;
  const bool identity_opsel = !(modes[0] & kHighABC) && ((modes[1] & kHighABC) == kHighABC);
  const bool uniform_omod_clamp = ((modes[0] & (RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP)) ==
                                   (modes[1] & (RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP)));
  const unsigned omod = (modes[0] >> 6) & 3;
  // FP status stays on the two-pass route, which derives it from the round-to-odd model.
  if (!reports_fp_status(flags) && identity_opsel && uniform_omod_clamp && !omod &&
      !(modes[0] & RJ_ARITH_ALU_SDWA)) {
    // Process 8 packed lanes (16 contiguous FP16 values) per ZMM in one pass.
    const uint32_t common_mode = modes[0] & RJ_ARITH_ALU_CLAMP;
    const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
    const bool ftz_in = (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
    const uint32_t abs_m[3] = {
        ((modes[0] & RJ_ARITH_ALU_ABS_A) ? 0x00007fffU : 0x0000ffffU) |
            ((modes[1] & RJ_ARITH_ALU_ABS_A) ? 0x7fff0000U : 0xffff0000U),
        ((modes[0] & RJ_ARITH_ALU_ABS_B) ? 0x00007fffU : 0x0000ffffU) |
            ((modes[1] & RJ_ARITH_ALU_ABS_B) ? 0x7fff0000U : 0xffff0000U),
        ((modes[0] & RJ_ARITH_ALU_ABS_C) ? 0x00007fffU : 0x0000ffffU) |
            ((modes[1] & RJ_ARITH_ALU_ABS_C) ? 0x7fff0000U : 0xffff0000U),
    };
    const uint32_t neg_m[3] = {
        ((modes[0] & RJ_ARITH_ALU_NEG_A) ? 0x00008000U : 0U) |
            ((modes[1] & RJ_ARITH_ALU_NEG_A) ? 0x80000000U : 0U),
        ((modes[0] & RJ_ARITH_ALU_NEG_B) ? 0x00008000U : 0U) |
            ((modes[1] & RJ_ARITH_ALU_NEG_B) ? 0x80000000U : 0U),
        ((modes[0] & RJ_ARITH_ALU_NEG_C) ? 0x00008000U : 0U) |
            ((modes[1] & RJ_ARITH_ALU_NEG_C) ? 0x80000000U : 0U),
    };
    const uint32_t *srcs[3] = {a, b, c};
    __m256i out[4];
    for (int chunk = 0; chunk < 4; ++chunk) {
      const int lane = 8 * chunk;
      __m512 values[3];
      __mmask16 bad = 0;
      RJ_ARITH_UNROLL(3)
      for (int op = 0; op < 3; ++op) {
        auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcs[op] + lane));
        if (abs_m[op] != 0xffffffffU) {
          bits = _mm256_and_si256(bits, _mm256_set1_epi32(int(abs_m[op])));
        }
        if (neg_m[op]) {
          bits = _mm256_xor_si256(bits, _mm256_set1_epi32(int(neg_m[op])));
        }
        auto mag = _mm256_and_si256(bits, _mm256_set1_epi16(0x7fff));
        bad |= _mm256_cmpge_epu16_mask(mag, _mm256_set1_epi16(0x7c00));
        if (ftz_in) {
          auto den = _mm256_cmplt_epu16_mask(_mm256_sub_epi16(mag, _mm256_set1_epi16(1)),
                                             _mm256_set1_epi16(0x3ff));
          bits = _mm256_mask_mov_epi16(bits, den,
                                       _mm256_and_si256(bits, _mm256_set1_epi16(short(0x8000))));
        }
        values[op] = _mm512_cvt_roundph_ps(bits, _MM_FROUND_NO_EXC);
      }
      __mmask16 active_halves = dup_8_to_16(exec_mask >> lane);
      __m256i h;
      __m512i odd;
      bool used_odd = true;
      if (rounding == 0) {
        auto rf = _mm512_fmadd_round_ps(values[0], values[1], values[2],
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        auto ri = _mm512_castps_si512(rf);
        auto rmag = _mm512_and_si512(ri, _mm512_set1_epi32(0x7fffffff));
        auto low13 = _mm512_and_si512(ri, _mm512_set1_epi32(0x1fff));
        // 0x38800000 is 2^-14, the smallest FP16 normal; 0x1000 is the low-13-bit pattern of an
        // exact FP16 midpoint. Away from both, the single-rounded FP32 result is a full ulp32
        // from any midpoint and the exact product-sum is within half an ulp32 of it, so the
        // second rounding cannot resolve a tie differently than the exact value would.
        __mmask16 need = _mm512_cmple_epu32_mask(rmag, _mm512_set1_epi32(0x38800000)) |
                         _mm512_cmpeq_epi32_mask(low13, _mm512_set1_epi32(0x1000));
        if (!need) {
          odd = ri;
          h = _mm512_cvt_roundps_ph(rf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          used_odd = false;
        }
      }
      if (used_odd) {
        __m512 down, up;
        odd = half_fma_odd(values, rounding, down, up);
        h = narrow_half(_mm512_castsi512_ps(odd), rounding);
      }
      if (flags & RJ_ARITH_FP16_OVFL) {
        auto inf16 = _mm256_cmpeq_epi16_mask(_mm256_and_si256(h, _mm256_set1_epi16(0x7fff)),
                                             _mm256_set1_epi16(0x7c00));
        h = _mm256_mask_sub_epi16(h, inf16, h, _mm256_set1_epi16(1));
      }
      // half_fma_tiny_mask reads odd. The native route runs only when every lane is above 2^-14,
      // so no lane is tiny there; the output flush is skipped outright rather than computed.
      if ((flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && used_odd) {
        auto half32 = _mm512_cvtepu16_epi32(h);
        auto flush = half_fma_tiny_mask(half32, odd, rounding);
        h = _mm256_mask_mov_epi16(h, flush, _mm256_and_si256(h, _mm256_set1_epi16(short(0x8000))));
      }
      if (common_mode) {
        h = _mm256_max_epi16(_mm256_setzero_si256(),
                             _mm256_min_epi16(h, _mm256_set1_epi16(0x3c00)));
      }
      if (bad & active_halves) {
        h = repair_packed_half_fma(h, bad & active_halves, lane, flags, modes, a, b, c, rdna3);
      }
      out[chunk] = h;
    }
    for (int chunk = 0; chunk < 4; ++chunk) {
      auto result = out[chunk];
      if (modes[0] & RJ_ARITH_ALU_SDWA) {
        auto widened = _mm512_castsi256_si512(result);
        result =
            _mm512_castsi512_si256(sdwa_finalize_packed_f16(conversion_simd::Lanes<32>(widened),
                                                            sdwa_output_policy(flags, modes[0]))
                                       .bits);
      }
      _mm256_mask_storeu_epi32(d + 8 * chunk, __mmask8(exec_mask >> (8 * chunk)), result);
    }
    return;
  }

  uint32_t staged[32], causes = 0;
  for (int lane = 0; lane < 32; lane += 16) {
    _mm512_storeu_si512(staged + lane, _mm512_loadu_si512(d + lane));
  }
  half_fma_exact_x86_64_v4(flags, exec_mask, modes[0] & ~RJ_ARITH_ALU_SDWA, staged, a, b, c,
                           &causes, rdna3);
  half_fma_exact_x86_64_v4(flags, exec_mask, (modes[1] & ~RJ_ARITH_ALU_SDWA) | RJ_ARITH_ALU_HIGH_D,
                           staged, a, b, c, &causes, rdna3);
  for (int lane = 0; lane < 32; lane += 16) {
    auto result = _mm512_loadu_si512(staged + lane);
    if (modes[0] & RJ_ARITH_ALU_SDWA) {
      result = sdwa_finalize_packed_f16(conversion_simd::Lanes<32>(result),
                                        sdwa_output_policy(flags, modes[0]))
                   .bits;
    }
    _mm512_mask_storeu_epi32(d + lane, __mmask16(exec_mask >> lane), result);
  }
  if (reports_fp_status(flags)) {
    *state |= causes;
  }
}

} // namespace rocjitsu::arith
