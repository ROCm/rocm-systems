// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AVX2 FP16 unary math, integral rounding, and special-value policies.
// CPU-specific arithmetic stays here; public entry points select this backend.

#include "common/x86_64/alu_x86_64_v3.h"
#include "common/x86_64/half_x86_64_v3.h"
#include "math/fract.h"
#include "math/half_unary.h"
#include "math/unary_impl.h"
#include "math/x86_64/fract_status.h"
#include "math/x86_64/unary_x86_64_v3.h"
#include "rj_arith/detail/rj_arith_math.h"

#include <immintrin.h>
#include <stdint.h>

namespace rocjitsu::arith {

// Evaluate FP16 unary math. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
template <Unary Op, bool GuestDenormals, bool FractRounding, bool Report = false>
static void run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
                uint32_t *causes = nullptr) {
  bool saturate = flags & RJ_ARITH_FP16_OVFL;
  int a_shift = mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0;
  int d_shift = mode & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
  auto keep = _mm256_set1_epi32(d_shift ? 65535 : -65536);
  const float scales[] = {1, 2, 4, 0.5f};
  auto scale = _mm256_set1_ps(scales[(mode >> 6) & 3]);
  for (int lane = 0; lane < 32; lane += 8) {
    if constexpr (Report) {
      if (!((exec_mask >> lane) & 0xffU)) {
        continue;
      }
    }
    auto words = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane));
    if constexpr (Report) {
      *causes |= fract_chunk_causes<16>(conversion_simd::Lanes<32>(words), a + lane,
                                        exec_mask >> lane, mode, flags);
    }
    auto x = half_input<false>(words, a_shift, mode);
    if constexpr (unary_rounds_f32<Op> || Op == Unary::Fract || half_unary_rcp_rsq_sqrt<Op> ||
                  Op == Unary::Exp || Op == Unary::Log || Op == Unary::FrexpMant) {
      if (GuestDenormals && (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
        auto bits = _mm256_castps_si256(x);
        auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
        auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000), magnitude);
        auto sign = _mm256_and_si256(bits, _mm256_set1_epi32(int(0x80000000U)));
        x = _mm256_castsi256_ps(_mm256_blendv_epi8(bits, sign, tiny));
      }
    }
    auto value = unary_value<Op, true>(x);
    if constexpr (FractRounding) {
      static_assert(Op == Unary::Fract);
      // Half inputs give an exact FP32 difference. Round at half precision before
      // output flushing/OMOD; F16C's immediate selects the guest rounding mode.
      value = half_input<false>(
          half_narrow<false>(value, false, unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24)), 0, 0);
    }

    if constexpr (Op == Unary::Fract || half_unary_rcp_rsq_sqrt<Op>) {
      if (GuestDenormals && (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
        auto sign = _mm256_and_ps(value, _mm256_set1_ps(-0.0f));
        auto magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), value);
        auto tiny = _mm256_cmp_ps(magnitude, _mm256_set1_ps(0x1p-14f), _CMP_LT_OQ);
        value = _mm256_blendv_ps(value, sign, tiny);
      }
    }
    if constexpr (Op == Unary::Log) {
      if (saturate) {
        value = _mm256_blendv_ps(value, _mm256_set1_ps(-65504),
                                 _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_EQ_OQ));
      }
    }
    if constexpr (Op == Unary::Rcp || Op == Unary::Rsq) {
      if (saturate) {
        auto maximum =
            _mm256_or_ps(_mm256_set1_ps(65504.0f), _mm256_and_ps(value, _mm256_set1_ps(-0.0f)));
        value = _mm256_blendv_ps(value, maximum, _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_EQ_OQ));
      }
    }
    if constexpr (Op == Unary::Exp || Op == Unary::Log || half_unary_rcp_rsq_sqrt<Op>) {
      // CLAMP makes intermediate math overflow irrelevant; normal half rounding
      // commutes with the power-of-two output scale.
      if ((mode & RJ_ARITH_ALU_OMOD_MASK) &&
          (!half_unary_rcp_rsq_sqrt<Op> || !(mode & RJ_ARITH_ALU_CLAMP))) {
        value = half_input<false>(half_narrow<false>(value, saturate), 0, 0);
      }
    }
    if constexpr (Op == Unary::Exp || Op == Unary::Log) {
      if (GuestDenormals && (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
        auto rounded = half_narrow<false>(value, saturate);
        auto magnitude = _mm256_and_si256(rounded, _mm256_set1_epi32(0x7fff));
        auto tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x400), magnitude);
        auto sign = _mm256_and_si256(rounded, _mm256_set1_epi32(0x8000));
        value = half_input<false>(_mm256_blendv_epi8(rounded, sign, tiny), 0, 0);
      }
    }
    if (mode & RJ_ARITH_ALU_OMOD_MASK) {
      value = _mm256_mul_ps(prepare_omod_f16(value, mode), scale);
    }
    if (mode & RJ_ARITH_ALU_CLAMP) {
      value = clamp_f32(value, flags & RJ_ARITH_FP_DX10_CLAMP_OFF);
    }
    auto narrowed = half_narrow<false>(value, saturate);
    if constexpr (unary_rounds_f32<Op> || Op == Unary::Fract || Op == Unary::FrexpMant) {
      if (!(flags & RJ_ARITH_FP_IEEE_MODE) &&
          (!(mode & RJ_ARITH_ALU_CLAMP) || (flags & RJ_ARITH_FP_DX10_CLAMP_OFF))) {
        auto raw = _mm256_and_si256(
            _mm256_srl_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + lane)),
                             _mm_cvtsi32_si128(a_shift)),
            _mm256_set1_epi32(mode & RJ_ARITH_ALU_ABS_A ? 0x7fff : 0xffff));
        raw = _mm256_xor_si256(raw, _mm256_set1_epi32(mode & RJ_ARITH_ALU_NEG_A ? 0x8000 : 0));
        auto nan = _mm256_cmpgt_epi32(_mm256_and_si256(raw, _mm256_set1_epi32(0x7fff)),
                                      _mm256_set1_epi32(0x7c00));
        narrowed = _mm256_blendv_epi8(narrowed, raw, nan);
      }
    }
    auto result = _mm256_sll_epi32(narrowed, _mm_cvtsi32_si128(d_shift));
    auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + lane));
    result = _mm256_or_si256(result, _mm256_and_si256(old, keep));
    auto lane_exec_mask = _mm256_sllv_epi32(_mm256_set1_epi32(int(exec_mask >> lane)),
                                            _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24));
    _mm256_maskstore_epi32(reinterpret_cast<int *>(d + lane), lane_exec_mask, result);
  }
}

template <Unary Op, bool GuestDenormals, bool FractRounding>
void half_unary_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                          const uint32_t *a) {
  run<Op, GuestDenormals, FractRounding>(flags, exec_mask, mode, d, a);
}

uint32_t fract_f16_status_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                    const uint32_t *a) {
  uint32_t causes = 0;
  if (flags & RJ_ARITH_FP_ROUND_MASK) {
    run<Unary::Fract, true, true, true>(flags, exec_mask, mode, d, a, &causes);
  } else {
    run<Unary::Fract, true, false, true>(flags, exec_mask, mode, d, a, &causes);
  }
  return causes;
}

template void half_unary_x86_64_v3<Unary::Trunc>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *);
template void half_unary_x86_64_v3<Unary::Ceil>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                const uint32_t *);
template void half_unary_x86_64_v3<Unary::Rndne>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *);
template void half_unary_x86_64_v3<Unary::Floor>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *);
template void half_unary_x86_64_v3<Unary::Sqrt>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                const uint32_t *);
template void half_unary_x86_64_v3<Unary::Rcp>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                               const uint32_t *);
template void half_unary_x86_64_v3<Unary::Rsq>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                               const uint32_t *);
template void half_unary_x86_64_v3<Unary::Fract>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                 const uint32_t *);
template void half_unary_x86_64_v3<Unary::FrexpMant>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                     const uint32_t *);

template void half_unary_x86_64_v3<Unary::Exp>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                               const uint32_t *);
template void half_unary_x86_64_v3<Unary::Log>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                               const uint32_t *);

template void half_unary_x86_64_v3<Unary::Exp, false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                      const uint32_t *);
template void half_unary_x86_64_v3<Unary::Log, false>(uint64_t, uint32_t, uint32_t, uint32_t *,
                                                      const uint32_t *);

template void half_unary_x86_64_v3<Unary::Fract, true, true>(uint64_t, uint32_t, uint32_t,
                                                             uint32_t *, const uint32_t *);

} // namespace rocjitsu::arith
