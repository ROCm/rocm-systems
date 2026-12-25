// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Sparse floating matrix validation and dispatch, with MI300X/MI350X exact modes.
#include "mfma/backends.h"
#include "mfma/gfx942_exact.h"
#include "mfma/gfx950_exact.h"
#include "mfma/sparse_float.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_mfma.h"
#include "rj_cpu/rj_cpu.h"
namespace {
// Validate policy and controls before accessing any operand.
template <int M, int K, int Bits, bool BfA, bool BfB, bool Fnuz, bool Gfx942 = false>
int evaluate(uint64_t flags, uint64_t controls, uint32_t *const *d, const uint32_t *const *a,
             const uint32_t *const *b, const uint32_t *index) {
  using namespace rocjitsu::arith;

  if (int error = validate(flags, controls & ~0x7fULL,
                           kMatrixIgnoredFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  // gfx942 compact forms and gfx950 compact/wide forms are qualified across all CBSZ/ABID
  // metadata selectors and both FP16_OVFL states. Loose retains the approximate path.
  if constexpr (Gfx942) {
    if (is_exact(flags)) {
      constexpr MfmaGfx942Format format =
          Bits == 16 ? (BfA ? MfmaGfx942Format::Bf16 : MfmaGfx942Format::F16)
                     : (BfA ? (BfB ? MfmaGfx942Format::Bf8Bf8 : MfmaGfx942Format::Bf8Fp8)
                            : (BfB ? MfmaGfx942Format::Fp8Bf8 : MfmaGfx942Format::Fp8Fp8));
      const bool no_inf_nan = (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
      if (!no_inf_nan && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
        smfmac_gfx942_exact_x86_64_v4<format, M, K>(controls, d, a, b, index);
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
      if (!no_inf_nan && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
        smfmac_gfx942_exact_x86_64_v3<format, M, K>(controls, d, a, b, index);
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
#endif
      smfmac_gfx942_exact(format, M, controls, no_inf_nan, d, a, b, index);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  } else if (is_exact(flags)) {
    constexpr auto format =
        Bits == 16 ? (BfA ? MfmaGfx950Format::Bf16 : MfmaGfx950Format::F16)
                   : (BfA ? (BfB ? MfmaGfx950Format::Bf8Bf8 : MfmaGfx950Format::Bf8Fp8)
                          : (BfB ? MfmaGfx950Format::Fp8Bf8 : MfmaGfx950Format::Fp8Fp8));
    smfmac_gfx950_exact(format, M, K, controls, (flags & RJ_INTERNAL_ARITH_FP16_OVFL) != 0, d, a, b,
                        index);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  // gfx942's inherited approximate policy ignores RJ_INTERNAL_ARITH_FP16_OVFL; approximate
  // saturation belongs to the gfx950 variants.
  const bool clamp_overflow = !Gfx942 && (flags & RJ_INTERNAL_ARITH_FP16_OVFL);
  // Metadata sets occupy 8 bits for compact F16/BF16, 16 bits for
  // wide F16/BF16 or compact FP8/BF8, and all 32 bits for wide FP8/BF8.
  constexpr int set_bits = M * K / 64;
  const int shift = (controls & 3) == 0 ? set_bits * ((controls >> 3) & (32 / set_bits - 1)) : 0;
  uint32_t selected[64];
  if (shift) {
    for (int lane = 0; lane < 64; ++lane) {
      selected[lane] = index[lane] >> shift;
    }
    index = selected;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    smfmac_float_x86_64_v4<M, K, Bits, BfA, BfB, Fnuz>(d, a, b, index, clamp_overflow);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    smfmac_float_x86_64_v3<M, K, Bits, BfA, BfB, Fnuz>(d, a, b, index, clamp_overflow);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  smfmac_float_kernel<M, K, Bits, BfA, BfB, Fnuz>(d, a, b, index, clamp_overflow);
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x32_f16_w64(uint64_t flags, uint64_t controls,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *index) {
  return evaluate<16, 32, 16, false, false, false, true>(flags, controls, d, a, b, index);
}

int rj_internal_arith_v_smfmac_f32_16x16x32_f16_w64_gfx950(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b,
                                                           const uint32_t *index) {
  return evaluate<16, 32, 16, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x32_bf16_w64(uint64_t flags, uint64_t controls,
                                                     uint32_t *const *d, const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *index) {
  return evaluate<16, 32, 16, true, true, false, true>(flags, controls, d, a, b, index);
}

int rj_internal_arith_v_smfmac_f32_16x16x32_bf16_w64_gfx950(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b,
                                                            const uint32_t *index) {
  return evaluate<16, 32, 16, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x16_f16_w64(uint64_t flags, uint64_t controls,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *index) {
  return evaluate<32, 16, 16, false, false, false, true>(flags, controls, d, a, b, index);
}

int rj_internal_arith_v_smfmac_f32_32x32x16_f16_w64_gfx950(uint64_t flags, uint64_t controls,
                                                           uint32_t *const *d,
                                                           const uint32_t *const *a,
                                                           const uint32_t *const *b,
                                                           const uint32_t *index) {
  return evaluate<32, 16, 16, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x16_bf16_w64(uint64_t flags, uint64_t controls,
                                                     uint32_t *const *d, const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *index) {
  return evaluate<32, 16, 16, true, true, false, true>(flags, controls, d, a, b, index);
}

int rj_internal_arith_v_smfmac_f32_32x32x16_bf16_w64_gfx950(uint64_t flags, uint64_t controls,
                                                            uint32_t *const *d,
                                                            const uint32_t *const *a,
                                                            const uint32_t *const *b,
                                                            const uint32_t *index) {
  return evaluate<32, 16, 16, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_f16_w64(uint64_t flags, uint64_t controls,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *index) {
  return evaluate<16, 64, 16, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_bf16_w64(uint64_t flags, uint64_t controls,
                                                     uint32_t *const *d, const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *index) {
  return evaluate<16, 64, 16, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_f16_w64(uint64_t flags, uint64_t controls,
                                                    uint32_t *const *d, const uint32_t *const *a,
                                                    const uint32_t *const *b,
                                                    const uint32_t *index) {
  return evaluate<32, 32, 16, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_bf16_w64(uint64_t flags, uint64_t controls,
                                                     uint32_t *const *d, const uint32_t *const *a,
                                                     const uint32_t *const *b,
                                                     const uint32_t *index) {
  return evaluate<32, 32, 16, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_fp8_fp8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<16, 64, 8, false, false, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_fp8_fp8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<16, 64, 8, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_fp8_bf8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<16, 64, 8, false, true, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_fp8_bf8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<16, 64, 8, false, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_bf8_fp8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<16, 64, 8, true, false, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_bf8_fp8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<16, 64, 8, true, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_bf8_bf8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<16, 64, 8, true, true, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x64_bf8_bf8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<16, 64, 8, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_fp8_fp8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 32, 8, false, false, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_fp8_fp8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<32, 32, 8, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_fp8_bf8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 32, 8, false, true, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_fp8_bf8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<32, 32, 8, false, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_bf8_fp8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 32, 8, true, false, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_bf8_fp8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<32, 32, 8, true, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_bf8_bf8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 32, 8, true, true, true, true>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x32_bf8_bf8_w64_gfx950(uint64_t flags, uint64_t controls,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *const *b,
                                                               const uint32_t *index) {
  return evaluate<32, 32, 8, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x128_fp8_fp8_w64(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *index) {
  return evaluate<16, 128, 8, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x128_fp8_bf8_w64(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *index) {
  return evaluate<16, 128, 8, false, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x128_bf8_fp8_w64(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *index) {
  return evaluate<16, 128, 8, true, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_16x16x128_bf8_bf8_w64(uint64_t flags, uint64_t controls,
                                                         uint32_t *const *d,
                                                         const uint32_t *const *a,
                                                         const uint32_t *const *b,
                                                         const uint32_t *index) {
  return evaluate<16, 128, 8, true, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x64_fp8_fp8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 64, 8, false, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x64_fp8_bf8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 64, 8, false, true, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x64_bf8_fp8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 64, 8, true, false, false>(flags, controls, d, a, b, index);
}

// Accumulate the selected sparse products into the tied destination.
int rj_internal_arith_v_smfmac_f32_32x32x64_bf8_bf8_w64(uint64_t flags, uint64_t controls,
                                                        uint32_t *const *d,
                                                        const uint32_t *const *a,
                                                        const uint32_t *const *b,
                                                        const uint32_t *index) {
  return evaluate<32, 64, 8, true, true, false>(flags, controls, d, a, b, index);
}
