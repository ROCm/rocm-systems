// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16/BF16 MFMA validation, conversion, and target-specific accumulation policy.
#include "common/float_formats.h"
#include "common/internal.h"
#include "mfma/backends.h"
#include "mfma/gfx942_exact.h"
#include "mfma/reduction.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_mfma.h"
#include "rj_cpu/rj_cpu.h"

namespace {
// Keep the scalar stack buffer out of the SIMD dispatch prologue.
template <int M, int K, int Batch, bool Bf16, rocjitsu::arith::MfmaF32Model Model>
[[gnu::noinline]] void mfma_half_scalar(uint64_t instruction_flags, uint64_t flags,
                                        bool clamp_overflow, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c) {
  using namespace rocjitsu::arith;
  // Convert each source once, even when multiple output rows reuse it.
  float left[M * K * Batch], right[M * K * Batch];
  for (int i = 0; i < M * K * Batch; ++i) {
    uint16_t x = static_cast<uint16_t>(a[i / 128][i / 2 % 64] >> (16 * (i % 2)));
    uint16_t y = static_cast<uint16_t>(b[i / 128][i / 2 % 64] >> (16 * (i % 2)));
    if constexpr (Model == MfmaF32Model::Gfx90a) {
      constexpr uint16_t Exponent = Bf16 ? 0x7f80U : 0x7c00U;
      x = (x & Exponent) ? x : x & 0x8000U;
      y = (y & Exponent) ? y : y & 0x8000U;
    }
    left[i] = Bf16 ? bf16_to_float(x) : f16_to_float(x);
    right[i] = Bf16 ? bf16_to_float(y) : f16_to_float(y);
  }
  mfma_reduce_scalar<M, K, Batch, 2, Bf16, Model>(instruction_flags, d, left, right, c,
                                                  clamp_overflow, flags);
}

// Dispatch a pre-validated, pre-staged (or unpermuted) MFMA wave.
template <int M, int K, int Batch, bool Bf16, bool Gfx942 = false,
          rocjitsu::arith::MfmaF32Model Model = rocjitsu::arith::MfmaF32Model::Default>
int mfma_dispatched(uint64_t flags, [[maybe_unused]] uint64_t implementation_flags,
                    uint64_t instruction_flags, bool exact_qualified, uint32_t *const *d,
                    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;
  if constexpr (Gfx942) {
    // Captured gfx942 forms with qualified CBSZ/ABID/BLGP controls support exact modes for
    // both FP16_OVFL=0 and 1. Loose retains the fast approximate reduction.
    if (exact_qualified) {
      constexpr MfmaGfx942Format format = Bf16 ? MfmaGfx942Format::Bf16 : MfmaGfx942Format::F16;
      const bool no_inf_nan = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
      if (!no_inf_nan && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
        mfma_gfx942_exact_x86_64_v4<format, M, K, Batch>(d, a, b, c);
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
      if (!no_inf_nan && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
        mfma_gfx942_exact_x86_64_v3<format, M, K, Batch>(d, a, b, c);
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
#endif
      mfma_gfx942_exact(format, M, K, Batch, no_inf_nan, d, a, b, c);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
    // Exact gfx942 modes clamp each K-step above; gfx942 approximate arithmetic
    // ignores FP16_OVFL in every backend, including SIMD implementations.
    flags &= ~RJ_INTERNAL_ARITH_FP16_OVFL;
  }
  const bool clamp_overflow =
      Model == MfmaF32Model::Default && !Gfx942 && Bf16 && (flags & RJ_INTERNAL_ARITH_FP16_OVFL);
  // CDNA2 half-input MFMA fixes both denormal policies, independently of MODE.
  if constexpr (Model == MfmaF32Model::Gfx90a) {
    flags |=
        RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16)
  if constexpr (Bf16 && (Batch == 1 || M == 4)) {
    constexpr int ABlockLanes =
        Model == MfmaF32Model::Gfx90a || (Model == MfmaF32Model::Default && Batch > 1) ? M : 0;
    if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_ZEN4) &&
        mfma_half_x86_64_v4_bf16<M, K, Batch, ABlockLanes>(
            instruction_flags,
            implementation_flags &
                ~(Gfx942 || Model != MfmaF32Model::Default ? RJ_INTERNAL_ARITH_FP16_OVFL : 0ULL),
            d, a, b, c)) {
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    mfma_half_x86_64_v4<M, K, Batch, Bf16, Model>(instruction_flags, flags, d, a, b, c);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    mfma_half_x86_64_v3<M, K, Batch, Bf16, Model>(instruction_flags, flags, d, a, b, c);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  mfma_half_scalar<M, K, Batch, Bf16, Model>(instruction_flags, flags, clamp_overflow, d, a, b, c);
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Keep cold permuted source buffers out of the hot instruction_flags == 0 SIMD prologue.
template <int M, int K, int Batch, bool Bf16, rocjitsu::arith::MfmaF32Model Model>
[[gnu::noinline]] int mfma_gfx942_batched_permuted(uint64_t flags, uint64_t implementation_flags,
                                                   uint64_t instruction_flags, bool exact_qualified,
                                                   uint32_t *const *d, const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  static_assert(M * K * Batch == 256);
  alignas(64) uint32_t permuted_a[2][64], permuted_b[2][64];
  const uint32_t *permuted_a_ptrs[2] = {permuted_a[0], permuted_a[1]};
  const uint32_t *permuted_b_ptrs[2] = {permuted_b[0], permuted_b[1]};
  const uint32_t cbsz = static_cast<uint32_t>(instruction_flags & 7ULL);
  const uint32_t abid = static_cast<uint32_t>((instruction_flags >> 3) & 15ULL);
  for (int lane = 0; lane < 64; ++lane) {
    const uint32_t al =
        rj_internal_arith_gfx942_batched_mfma_a_lane(static_cast<uint32_t>(lane), cbsz, abid, M);
    const int bl = rocjitsu::arith::mfma_b_lane(lane, instruction_flags);
    permuted_a[0][lane] = a[0][al];
    permuted_a[1][lane] = a[1][al];
    permuted_b[0][lane] = b[0][bl];
    permuted_b[1][lane] = b[1][bl];
  }
  return mfma_dispatched<M, K, Batch, Bf16, true, Model>(flags, implementation_flags,
                                                         /*instruction_flags=*/0, exact_qualified,
                                                         d, permuted_a_ptrs, permuted_b_ptrs, c);
}

// Evaluate a full MFMA wave after validating controls; errors do not access
// operands.
template <int M, int K, int Batch, bool Bf16, bool Gfx942 = false,
          rocjitsu::arith::MfmaF32Model Model = rocjitsu::arith::MfmaF32Model::Default>
int mfma(uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
         const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;
  const uint64_t implementation_flags = flags;
  if (int error = validate(flags, instruction_flags & ~0x3ffULL,
                           kMatrixIgnoredFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  const bool exact_qualified =
      Gfx942 && is_exact(flags) && is_gfx942_mfma_controls_qualified(instruction_flags);
  if (!exact_qualified &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  // MI300X single-batch forms ignore CBSZ/ABID/BLGP; multi-batch forms broadcast A within
  // adjacent M-lane block groups (clamping to lane % 16 when (M << CBSZ) > 64) and permute B.
  if constexpr (Gfx942) {
    if constexpr (Batch == 1) {
      instruction_flags = 0;
    } else if (instruction_flags != 0) {
      return mfma_gfx942_batched_permuted<M, K, Batch, Bf16, Model>(
          flags, implementation_flags, instruction_flags, exact_qualified, d, a, b, c);
    }
  }
  return mfma_dispatched<M, K, Batch, Bf16, Gfx942, Model>(
      flags, implementation_flags, instruction_flags, exact_qualified, d, a, b, c);
}
} // namespace

// Evaluate 32x32x4 FP16 MFMA with 2 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_32x32x4_2b_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *const *c) {
  return mfma<32, 4, 2, false, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 16x16x4 FP16 MFMA with 4 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_16x16x4_4b_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *const *c) {
  return mfma<16, 4, 4, false, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 4x4x4 FP16 MFMA with 16 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_4x4x4_16b_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                   uint32_t *const *d, const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  return mfma<4, 4, 16, false, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 32x32x8 FP16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_32x32x8_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return mfma<32, 8, 1, false, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 16x16x16 FP16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_16x16x16_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return mfma<16, 16, 1, false, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 16x16x32 FP16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_16x16x32_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return mfma<16, 32, 1, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 32x32x16 FP16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_32x32x16_f16_w64(uint64_t flags, uint64_t instruction_flags,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return mfma<32, 16, 1, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 32x32x4 BF16 MFMA with 2 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_32x32x4_2b_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                     uint32_t *const *d, const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c) {
  return mfma<32, 4, 2, true, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 16x16x4 BF16 MFMA with 4 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_16x16x4_4b_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                     uint32_t *const *d, const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *const *c) {
  return mfma<16, 4, 4, true, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 4x4x4 BF16 MFMA with 16 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_4x4x4_16b_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *const *c) {
  return mfma<4, 4, 16, true, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 32x32x8 BF16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_32x32x8_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return mfma<32, 8, 1, true, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 16x16x16 BF16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_16x16x16_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                   uint32_t *const *d, const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  return mfma<16, 16, 1, true, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 16x16x32 BF16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_16x16x32_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                   uint32_t *const *d, const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  return mfma<16, 32, 1, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 32x32x16 BF16 MFMA with 1 independent matrix block(s).
int rj_internal_arith_v_mfma_f32_32x32x16_bf16_w64(uint64_t flags, uint64_t instruction_flags,
                                                   uint32_t *const *d, const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  return mfma<32, 16, 1, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_32x32x4_2b_f16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<32, 4, 2, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_16x16x4_4b_f16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<16, 4, 4, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_4x4x4_16b_f16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<4, 4, 16, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_32x32x8_f16_w64_gfx950(uint64_t flags, uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *const *c) {
  return mfma<32, 8, 1, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_16x16x16_f16_w64_gfx950(uint64_t flags, uint64_t instruction_flags,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *const *c) {
  return mfma<16, 16, 1, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_32x32x4_2b_bf16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<32, 4, 2, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_16x16x4_4b_bf16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<16, 4, 4, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_4x4x4_16b_bf16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<4, 4, 16, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_32x32x8_bf16_w64_gfx950(uint64_t flags, uint64_t instruction_flags,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *const *c) {
  return mfma<32, 8, 1, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate the gfx950 form using the existing approximate model.
int rj_internal_arith_v_mfma_f32_16x16x16_bf16_w64_gfx950(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<16, 16, 1, true>(flags, instruction_flags, d, a, b, c);
}

// Evaluate 2 32x32x2 BF16 matrix block(s) with the inherited gfx908 policy.
int rj_internal_arith_v_mfma_f32_32x32x2_2b_bf16_w64_gfx908(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d, const uint32_t *a,
                                                            const uint32_t *b,
                                                            const uint32_t *const *c) {
  return mfma<32, 2, 2, true, false, rocjitsu::arith::MfmaF32Model::Gfx908>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 4 16x16x2 BF16 matrix block(s) with the inherited gfx908 policy.
int rj_internal_arith_v_mfma_f32_16x16x2_4b_bf16_w64_gfx908(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d, const uint32_t *a,
                                                            const uint32_t *b,
                                                            const uint32_t *const *c) {
  return mfma<16, 2, 4, true, false, rocjitsu::arith::MfmaF32Model::Gfx908>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 16 4x4x2 BF16 matrix block(s) with the inherited gfx908 policy.
int rj_internal_arith_v_mfma_f32_4x4x2_16b_bf16_w64_gfx908(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b,
                                                           const uint32_t *const *c) {
  return mfma<4, 2, 16, true, false, rocjitsu::arith::MfmaF32Model::Gfx908>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 1 32x32x4 BF16 matrix block(s) with the inherited gfx908 policy.
int rj_internal_arith_v_mfma_f32_32x32x4_bf16_w64_gfx908(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d, const uint32_t *a,
                                                         const uint32_t *b,
                                                         const uint32_t *const *c) {
  return mfma<32, 4, 1, true, false, rocjitsu::arith::MfmaF32Model::Gfx908>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 1 16x16x8 BF16 matrix block(s) with the inherited gfx908 policy.
int rj_internal_arith_v_mfma_f32_16x16x8_bf16_w64_gfx908(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d, const uint32_t *a,
                                                         const uint32_t *b,
                                                         const uint32_t *const *c) {
  return mfma<16, 8, 1, true, false, rocjitsu::arith::MfmaF32Model::Gfx908>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 2 32x32x4 F16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_32x32x4_2b_f16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b,
                                                           const uint32_t *const *c) {
  return mfma<32, 4, 2, false, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                             b, c);
}

// Evaluate 4 16x16x4 F16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_16x16x4_4b_f16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b,
                                                           const uint32_t *const *c) {
  return mfma<16, 4, 4, false, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                             b, c);
}

// Evaluate 16 4x4x4 F16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_4x4x4_16b_f16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b,
                                                          const uint32_t *const *c) {
  return mfma<4, 4, 16, false, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                             b, c);
}

// Evaluate 1 32x32x8 F16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_32x32x8_f16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *const *c) {
  return mfma<32, 8, 1, false, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                             b, c);
}

// Evaluate 1 16x16x16 F16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_16x16x16_f16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *const *c) {
  return mfma<16, 16, 1, false, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                              b, c);
}

// Evaluate 2 32x32x2 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_32x32x2_2b_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d, const uint32_t *a,
                                                            const uint32_t *b,
                                                            const uint32_t *const *c) {
  return mfma<32, 2, 2, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 4 16x16x2 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_16x16x2_4b_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d, const uint32_t *a,
                                                            const uint32_t *b,
                                                            const uint32_t *const *c) {
  return mfma<16, 2, 4, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 16 4x4x2 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_4x4x2_16b_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b,
                                                           const uint32_t *const *c) {
  return mfma<4, 2, 16, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 1 32x32x4 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_32x32x4_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d, const uint32_t *a,
                                                         const uint32_t *b,
                                                         const uint32_t *const *c) {
  return mfma<32, 4, 1, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 1 16x16x8 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_16x16x8_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d, const uint32_t *a,
                                                         const uint32_t *b,
                                                         const uint32_t *const *c) {
  return mfma<16, 8, 1, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, &a,
                                                                            &b, c);
}

// Evaluate 2 32x32x4 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_32x32x4_2b_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b,
                                                            const uint32_t *const *c) {
  return mfma<32, 4, 2, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                            b, c);
}

// Evaluate 4 16x16x4 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_16x16x4_4b_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b,
                                                            const uint32_t *const *c) {
  return mfma<16, 4, 4, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                            b, c);
}

// Evaluate 16 4x4x4 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_4x4x4_16b_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b,
                                                           const uint32_t *const *c) {
  return mfma<4, 4, 16, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                            b, c);
}

// Evaluate 1 32x32x8 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_32x32x8_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *const *c) {
  return mfma<32, 8, 1, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                            b, c);
}

// Evaluate 1 16x16x16 BF16 matrix block(s) with the inherited gfx90a policy.
int rj_internal_arith_v_mfma_f32_16x16x16_bf16_w64_gfx90a(uint64_t flags, uint64_t controls,
                                                          uint32_t *const *d,
                                                          const uint32_t *const *a,
                                                          const uint32_t *const *b,
                                                          const uint32_t *const *c) {
  return mfma<16, 16, 1, true, false, rocjitsu::arith::MfmaF32Model::Gfx90a>(flags, controls, d, a,
                                                                             b, c);
}

// Evaluate gfx908 FP16 with its inherited approximate arithmetic policy.
int rj_internal_arith_v_mfma_f32_32x32x4_2b_f16_w64_gfx908(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<32, 4, 2, false, false, rocjitsu::arith::MfmaF32Model::Gfx908>(
      flags, instruction_flags, d, a, b, c);
}

// Evaluate gfx908 FP16 with its inherited approximate arithmetic policy.
int rj_internal_arith_v_mfma_f32_16x16x4_4b_f16_w64_gfx908(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<16, 4, 4, false, false, rocjitsu::arith::MfmaF32Model::Gfx908>(
      flags, instruction_flags, d, a, b, c);
}

// Evaluate gfx908 FP16 with its inherited approximate arithmetic policy.
int rj_internal_arith_v_mfma_f32_4x4x4_16b_f16_w64_gfx908(
    uint64_t flags, uint64_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
    const uint32_t *const *b, const uint32_t *const *c) {
  return mfma<4, 4, 16, false, false, rocjitsu::arith::MfmaF32Model::Gfx908>(
      flags, instruction_flags, d, a, b, c);
}

// Evaluate gfx908 FP16 with its inherited approximate arithmetic policy.
int rj_internal_arith_v_mfma_f32_32x32x8_f16_w64_gfx908(uint64_t flags, uint64_t instruction_flags,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *const *c) {
  return mfma<32, 8, 1, false>(flags, instruction_flags, d, a, b, c);
}

// Evaluate gfx908 FP16 with its inherited approximate arithmetic policy.
int rj_internal_arith_v_mfma_f32_16x16x16_f16_w64_gfx908(uint64_t flags, uint64_t instruction_flags,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *const *c) {
  return mfma<16, 16, 1, false>(flags, instruction_flags, d, a, b, c);
}
