// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 guarded exact FP32 FMA using native fused arithmetic and scalar exceptional-lane
// repair.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/compiler.h"
#include "common/simd.h"
#include "common/x86_64/alu_x86_64_v3.h"
#include "fp/scalar_repair.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

// FP32 products fit exactly in FP64. When the rounded double sum equals the
// FP32 result, FastTwoSum's residual distinguishes an exact sum from lost low bits.
static unsigned fma_inexact4(__m128 x, __m128 y, __m128 z, __m128 value) {
  const auto product = _mm256_mul_pd(_mm256_cvtps_pd(x), _mm256_cvtps_pd(y));
  const auto addend = _mm256_cvtps_pd(z);
  const auto sum = _mm256_add_pd(product, addend);
  const auto rounded = _mm256_cvtps_pd(value);
  const auto sign = _mm256_set1_pd(-0.0);
  const auto order =
      _mm256_cmp_pd(_mm256_andnot_pd(sign, product), _mm256_andnot_pd(sign, addend), _CMP_GE_OQ);
  const auto hi = _mm256_blendv_pd(addend, product, order);
  const auto lo = _mm256_blendv_pd(product, addend, order);
  return unsigned(
      _mm256_movemask_pd(_mm256_or_pd(_mm256_cmp_pd(sum, rounded, _CMP_NEQ_UQ),
                                      _mm256_cmp_pd(_mm256_sub_pd(sum, hi), lo, _CMP_NEQ_UQ))));
}

// Native nearest FMA implements the inherited normal-result model. Repair
// special/tiny lanes with that same scalar model; stage every result before
// masked stores so repair remains safe when operands alias D. Directed guest
// rounding requires AVX512 instruction-local rounding or the scalar path.
template <bool Report = false>
[[gnu::always_inline]] static inline uint32_t
fma_exact_wave(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d,
               const uint32_t *a, const uint32_t *b, const uint32_t *c, bool dx9_zero, bool rdna3) {
  uint32_t result[32];
  uint32_t causes = 0;
  for (int lane = 0; lane < 32; lane += 8) {
    const uint32_t *inputs[] = {a, b, c};
    __m256 values[3];
    auto bad = _mm256_setzero_si256();
    auto status_bad = _mm256_setzero_si256();
    RJ_ARITH_UNROLL(3)
    for (int operand = 0; operand < 3; ++operand) {
      auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(inputs[operand] + lane));
      if (instruction_flags & (RJ_ARITH_ALU_ABS_A << operand)) {
        x = _mm256_and_si256(x, _mm256_set1_epi32(INT32_MAX));
      }
      if (instruction_flags & (RJ_ARITH_ALU_NEG_A << operand)) {
        x = _mm256_xor_si256(x, _mm256_set1_epi32(INT32_MIN));
      }
      auto mag = _mm256_and_si256(x, _mm256_set1_epi32(INT32_MAX));
      bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7f7fffff)));
      if constexpr (Report) {
        status_bad =
            _mm256_or_si256(status_bad, _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), mag));
      }
      if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        x = _mm256_blendv_epi8(x, _mm256_and_si256(x, _mm256_set1_epi32(INT32_MIN)),
                               _mm256_cmpgt_epi32(_mm256_set1_epi32(0x800000), mag));
      }
      values[operand] = _mm256_castsi256_ps(x);
    }
    if (dx9_zero) {
      auto zeros = _mm256_or_ps(_mm256_cmp_ps(values[0], _mm256_setzero_ps(), _CMP_EQ_OQ),
                                _mm256_cmp_ps(values[1], _mm256_setzero_ps(), _CMP_EQ_OQ));
      values[0] = _mm256_blendv_ps(values[0], _mm256_setzero_ps(), zeros);
      values[1] = _mm256_blendv_ps(values[1], _mm256_set1_ps(1), zeros);
    }
    auto value = _mm256_fmadd_ps(values[0], values[1], values[2]);
    auto mag = _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(INT32_MAX));
    bad =
        _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7f7fffff)),
                                             _mm256_cmpgt_epi32(_mm256_set1_epi32(0x800001), mag)));
    if constexpr (Report) {
      const unsigned active = (exec_mask >> lane) & 255;
      status_bad = _mm256_or_si256(
          status_bad, _mm256_or_si256(bad, _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7effffff))));
      unsigned special = active & unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(status_bad)));
      const unsigned normal = active & ~special;
      for (; special; special &= special - 1) {
        const unsigned i = lane + __builtin_ctz(special);
        causes |= repair_fma_f32_status(a[i], b[i], c[i], flags, instruction_flags);
      }
      if (normal && !(causes & RJ_ARITH_EXCEPTION_INEXACT)) {
        const unsigned low =
            fma_inexact4(_mm256_castps256_ps128(values[0]), _mm256_castps256_ps128(values[1]),
                         _mm256_castps256_ps128(values[2]), _mm256_castps256_ps128(value));
        const unsigned high =
            fma_inexact4(_mm256_extractf128_ps(values[0], 1), _mm256_extractf128_ps(values[1], 1),
                         _mm256_extractf128_ps(values[2], 1), _mm256_extractf128_ps(value, 1));
        if (normal & (low | (high << 4))) {
          causes |= RJ_ARITH_EXCEPTION_INEXACT;
        }
      }
    }
    if (unsigned omod = (instruction_flags >> 6) & 3) {
      const float scales[] = {1, 2, 4, 0.5f};
      value = prepare_omod_f32(value, instruction_flags);
      value = _mm256_mul_ps(value, _mm256_set1_ps(scales[omod]));
    }
    if (instruction_flags & RJ_ARITH_ALU_CLAMP) {
      value = clamp_f32(value, flags & RJ_ARITH_FP_DX10_CLAMP_OFF);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(result + lane), _mm256_castps_si256(value));
    // Repair exceptional or tiny lanes with the scalar model; ordinary lanes retain the native
    // fused result.
    unsigned repair = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(bad)));
    if (repair) {
      for (int i = 0; i < 8; ++i) {
        if ((repair >> i) & 1) {
          result[lane + i] = repair_fma_f32(a[lane + i], b[lane + i], c[lane + i], flags,
                                            instruction_flags, rdna3, dx9_zero);
        }
      }
    }
  }
  for (int lane = 0; lane < 32; lane += 8) {
    auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                  _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), mask,
                           _mm256_loadu_si256(reinterpret_cast<const __m256i *>(result + lane)));
  }
  return causes;
}

void fma_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                         uint32_t *d, const uint32_t *a, const uint32_t *b, const uint32_t *c,
                         bool dx9_zero, bool rdna3) {
  // A full, unmodified wave needs neither per-input modifier tests nor masked stores.
  if (!instruction_flags && !dx9_zero && exec_mask == UINT32_MAX) {
    fma_exact_wave(flags, UINT32_MAX, 0, d, a, b, c, false, rdna3);
  } else {
    fma_exact_wave(flags, exec_mask, instruction_flags, d, a, b, c, dx9_zero, rdna3);
  }
}

uint32_t fma_exact_status_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t modifiers,
                                    uint32_t *d, const uint32_t *a, const uint32_t *b,
                                    const uint32_t *c, bool rdna3) {
  return fma_exact_wave<true>(flags, exec_mask, modifiers, d, a, b, c, false, rdna3);
}

} // namespace rocjitsu::arith
