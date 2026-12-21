// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 loose vector sine/cosine approximation and input/output modifiers.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "math/x86_64/trig_x86_64_v3.h"
#include "common/x86_64/alu_x86_64_v3.h"
#include "math/trig.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {
namespace {

// Evaluate loose sine/cosine for the selected lanes. Requires validated controls; preserve
// inactive destination lanes.
template <bool Cosine>
void run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a) {
  const __m256i keep = _mm256_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0x7fffffff : -1);
  const __m256i flip = _mm256_set1_epi32(mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? INT32_MIN : 0);
  const float scales[] = {1, 2, 4, 0.5f};
  const __m256 scale = _mm256_set1_ps(scales[(mode >> 6) & 3]);
  for (int lane = 0; lane < 32; lane += 8) {
    __m256i bits = _mm256_xor_si256(
        _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane)), keep),
        flip);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      bits = _mm256_castps_si256(flush_denorm_f32(_mm256_castsi256_ps(bits)));
    }
    __m256 value = trig_value<Cosine>(bits);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) {
      value = flush_denorm_f32(value);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) {
      const __m256i magnitude =
          _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7fffffff));
      value = _mm256_andnot_ps(
          _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x800000), magnitude)), value);
      value = _mm256_mul_ps(value, scale);
    }
    // Preserve the inherited signaling-NaN policy without a scalar preparation pass.
    if (!(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
      const auto nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)),
                                          _mm256_set1_epi32(0x7f800000));
      value = _mm256_blendv_ps(value, _mm256_castsi256_ps(bits), _mm256_castsi256_ps(nan));
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      value = clamp_f32(value, flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) {
      const __m256i magnitude =
          _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7fffffff));
      const __m256 tiny =
          _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x800000), magnitude));
      // SIN preserves the sign when output scaling creates a subnormal.
      const __m256 zero =
          !Cosine ? _mm256_and_ps(value, _mm256_set1_ps(-0.0f)) : _mm256_setzero_ps();
      value = _mm256_blendv_ps(value, zero, tiny);
    }
    const __m256i lane_exec_mask =
        _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                          _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask,
                           _mm256_castps_si256(value));
  }
}

} // namespace

// Evaluate loose sine/cosine. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void trig_x86_64_v3(bool cosine, uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                    const uint32_t *a) {
  if (cosine) {
    run<true>(flags, exec_mask, mode, d, a);
  } else {
    run<false>(flags, exec_mask, mode, d, a);
  }
}

} // namespace rocjitsu::arith
