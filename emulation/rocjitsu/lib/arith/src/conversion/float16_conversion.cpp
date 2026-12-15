// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Public FP16/BF16 conversion entry points, validation, Wave64 splitting and dispatch.
#include "conversion/float16_conversion.h"
#include "common/alu.h"
#include "common/sdwa_output.h"
#include "common/validation.h"
#include "conversion/float16_conversion_impl.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
using rocjitsu::arith::Float16Conversion;
using rocjitsu::arith::Float16Format;

// Convert one wave half after validation, retaining aliased inputs until consumed.
// Gfx1250 selects the MI455X packed stochastic BF16 model.
template <Float16Format Format, Float16Conversion Op, bool Gfx950 = false, bool Gfx1250 = false>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  if ((mode >> 32) && (mode & RJ_INTERNAL_ARITH_CVT_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, mode, a,
                                        [&](uint32_t exec_mask, const uint32_t *const *source) {
                                          return convert<Format, Op, Gfx950, Gfx1250>(
                                              flags, exec_mask, uint32_t(mode), d, source, b, c);
                                        });
  }
  constexpr uint32_t arithmetic_modifiers =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
      RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  constexpr uint32_t known =
      arithmetic_modifiers |
      (Op == Float16Conversion::Widen ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_CVT_SDWA
       : Op == Float16Conversion::Stochastic ? RJ_INTERNAL_ARITH_ALU_HIGH_D
                                             : 0);
  static_assert(!Gfx1250 ||
                (Format == Float16Format::Bf16 && Op == Float16Conversion::StochasticPack));
  uint64_t supported_fp_flags =
      Gfx1250 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS
      : Gfx950
          ? (Format == Float16Format::Bf16
                 ? (Op == Float16Conversion::Widen
                        ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                              RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                              RJ_INTERNAL_ARITH_FP_ROUND_MASK
                        : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)
                 : (Op == Float16Conversion::Pack ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                                        RJ_INTERNAL_ARITH_FP_ROUND_MASK
                                                  : 0))
          : (Format == Float16Format::F16 && Op == Float16Conversion::Pack
                 ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                 : 0);
  if constexpr (Op == Float16Conversion::Widen) {
    if (mode & RJ_INTERNAL_ARITH_CVT_SDWA) {
      supported_fp_flags |= RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                            RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    }
  }
  if (int error = rocjitsu::arith::validate(flags, mode & ~uint64_t(known), supported_fp_flags)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::float16_conversion_x86_64_v4(Format, Op, flags, exec_mask, mode, d[0], a[0],
                                                  b ? b[0] : nullptr, c ? c[0] : nullptr, Gfx950,
                                                  Gfx1250);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::float16_conversion_x86_64_v3(Format, Op, flags, exec_mask, mode, d[0], a[0],
                                                  b ? b[0] : nullptr, c ? c[0] : nullptr, Gfx950,
                                                  Gfx1250);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  const auto source = [&](uint32_t raw, int operand) {
    if constexpr (Op == Float16Conversion::Pack || Op == Float16Conversion::Stochastic) {
      if (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A << operand)) {
        raw &= 0x7fffffffU;
      }
      if (mode & (RJ_INTERNAL_ARITH_ALU_NEG_A << operand)) {
        raw ^= 0x80000000U;
      }
    }
    return raw;
  };
  bool saturate = flags & RJ_INTERNAL_ARITH_FP16_OVFL;
  bool flush_in = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  const uint32_t effective_mode = uint32_t(rocjitsu::arith::rdna3_output_modifiers(flags, mode));
  const auto output = rocjitsu::arith::sdwa_output_policy(flags, effective_mode);
  const bool legacy_sdwa_widen = (mode & RJ_INTERNAL_ARITH_CVT_SDWA) && !Gfx950;
  for (int lane = 0; lane < 32; ++lane) {
    if constexpr (Op == Float16Conversion::Widen) {
      if (legacy_sdwa_widen) {
        result[lane] = rocjitsu::arith::sdwa_output_f32(
            (a[0][lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) << 16, output);
      } else if constexpr (Gfx950) {
        result[lane] = rocjitsu::arith::widen_bf16_gfx950(a[0][lane], flags, uint32_t(mode));
      } else {
        result[lane] = (a[0][lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) << 16;
      }
    } else if constexpr (Op == Float16Conversion::Stochastic) {
      uint32_t value;
      if constexpr (Gfx950) {
        value = Format == Float16Format::Bf16
                    ? rocjitsu::arith::narrow_bf16_gfx950(source(a[0][lane], 0), b[0][lane], true,
                                                          saturate, flush_in)
                    : rocjitsu::arith::narrow_f16_sr_gfx950(source(a[0][lane], 0), b[0][lane],
                                                            saturate);
      } else {
        value = rocjitsu::arith::narrow_float16<Format>(source(a[0][lane], 0), b[0][lane], true,
                                                        saturate);
      }
      int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
      result[lane] = (d[0][lane] & ~(0xffffU << shift)) | (value << shift);
    } else if constexpr (Op == Float16Conversion::StochasticPack) {
      // Each half-seed occupies the high half of the single-result converter's seed.
      const uint32_t seeds = c[0][lane];
      if constexpr (Gfx1250) {
        result[lane] = rocjitsu::arith::narrow_bf16_sr_pk_gfx1250(a[0][lane], seeds << 16, saturate,
                                                                  flush_in) |
                       (rocjitsu::arith::narrow_bf16_sr_pk_gfx1250(b[0][lane], seeds & 0xffff0000u,
                                                                   saturate, flush_in)
                        << 16);
      } else {
        result[lane] =
            rocjitsu::arith::narrow_float16<Format>(a[0][lane], seeds << 16, true, saturate) |
            (rocjitsu::arith::narrow_float16<Format>(b[0][lane], seeds & 0xffff0000u, true,
                                                     saturate)
             << 16);
      }
    } else if constexpr (Gfx950) {
      if constexpr (Format == Float16Format::Bf16) {
        const uint32_t low = rocjitsu::arith::narrow_bf16_gfx950(source(a[0][lane], 0), 0U, false,
                                                                 saturate, flush_in);
        const uint32_t high = rocjitsu::arith::narrow_bf16_gfx950(source(b[0][lane], 1), 0U, false,
                                                                  saturate, flush_in);
        result[lane] = low | (high << 16);
      } else {
        const uint32_t low = rocjitsu::arith::narrow_f16_pk_gfx950(source(a[0][lane], 0), flags);
        const uint32_t high = rocjitsu::arith::narrow_f16_pk_gfx950(source(b[0][lane], 1), flags);
        result[lane] = low | (high << 16);
      }
    } else {
      const uint32_t low =
          rocjitsu::arith::narrow_float16<Format>(source(a[0][lane], 0), 0, false, saturate);
      const uint32_t high =
          rocjitsu::arith::narrow_float16<Format>(source(b[0][lane], 1), 0, false, saturate);
      result[lane] = rocjitsu::arith::pack_rounded_halves(
          low, high, flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Validate every control before splitting Wave64; pointers are one VGPR per operand.
template <Float16Format Format, Float16Conversion Op, int Lanes, bool Gfx950 = false,
          bool Gfx1250 = false>
int execute(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b = nullptr,
            const uint32_t *const *c = nullptr) {
  // The inherited gfx1250 packed FP16 model is not hardware-qualified for
  // output-denormal and stochastic boundary behavior. Non-gfx950 SDWA output is
  // inherited without new hardware qualification; MI350X (gfx950) SDWA widening
  // ignores OMOD across all guest MODE presets and raises no TRAPSTS, while the
  // status-less gfx950 narrowing entry points reject explicit FP-status mode.
  // The unsuffixed BF16 widening, packed RNE and packed SR entries keep the inherited NaN and
  // denormal rules, which MI350X and MI455X contradict (MI455X widens 0x7f81 to 0x7fc10000, the
  // inherited model returns 0x7f810000); the _gfx950/_gfx1250 entries carry the measured models.
  // No MI455X capture sets ABS/NEG on A or B of the gfx1250 packed SR entry, which ignores them.
  const bool uncaptured_sdwa_widen = (mode & RJ_INTERNAL_ARITH_CVT_SDWA) && !Gfx950;
  const bool uncalibrated_bf16 = !Gfx950 && !Gfx1250 && Format == Float16Format::Bf16;
  const bool uncaptured_source_signs =
      Gfx1250 && (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                          RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B));
  const bool qualified =
      (Gfx950 || Gfx1250 || Format != Float16Format::F16 ||
       (Op != Float16Conversion::Pack && Op != Float16Conversion::StochasticPack)) &&
      (Op != Float16Conversion::Widen || !uncaptured_sdwa_widen) && !uncalibrated_bf16 &&
      !uncaptured_source_signs;

  if (!qualified) {
    if (rocjitsu::arith::is_exact(flags) && (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) !=
                                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (int error = convert<Format, Op, Gfx950, Gfx1250>(flags, 0, mode, nullptr, nullptr, nullptr,
                                                       nullptr)) {
    return error;
  }
  if constexpr ((Gfx950 || Gfx1250) && Op != Float16Conversion::Widen) {
    if (rocjitsu::arith::reports_fp_status(flags)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < Lanes / 32; ++half) {
    uint32_t *dest = d[0] + 32 * half;
    const uint32_t *av = a[0] + 32 * half, *bv = b ? b[0] + 32 * half : nullptr,
                   *cv = c ? c[0] + 32 * half : nullptr;
    if (int error = convert<Format, Op, Gfx950, Gfx1250>(
            flags, uint32_t(exec_mask >> (32 * half)),
            rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half), &dest, &av,
            b ? &bv : nullptr, c ? &cv : nullptr)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Widen the selected BF16 half to FP32; preserve inactive lanes.
int rj_internal_arith_v_cvt_f32_bf16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a) {
  return execute<Float16Format::Bf16, Float16Conversion::Widen, 32>(flags, exec_mask, mode, d, a);
}

// Widen the selected BF16 half to FP32; preserve inactive lanes.
int rj_internal_arith_v_cvt_f32_bf16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a) {
  return execute<Float16Format::Bf16, Float16Conversion::Widen, 64>(flags, exec_mask, mode, d, a);
}

// Pack two FP32 operands into BF16 using nearest-even rounding; preserve inactive lanes.
int rj_internal_arith_v_cvt_pk_bf16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b) {
  return execute<Float16Format::Bf16, Float16Conversion::Pack, 32>(flags, exec_mask, mode, d, a, b);
}

// Pack two FP32 operands into BF16 using nearest-even rounding; preserve inactive lanes.
int rj_internal_arith_v_cvt_pk_bf16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b) {
  return execute<Float16Format::Bf16, Float16Conversion::Pack, 64>(flags, exec_mask, mode, d, a, b);
}

// Pack two FP32 operands into BF16 using successive stochastic seeds; preserve inactive lanes.
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c) {
  return execute<Float16Format::Bf16, Float16Conversion::StochasticPack, 32>(flags, exec_mask, mode,
                                                                             d, a, b, c);
}

// Pack two FP32 operands into BF16 using successive stochastic seeds; preserve inactive lanes.
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                               uint32_t *const *d, const uint32_t *const *a,
                                               const uint32_t *const *b, const uint32_t *const *c) {
  return execute<Float16Format::Bf16, Float16Conversion::StochasticPack, 64>(flags, exec_mask, mode,
                                                                             d, a, b, c);
}

// Pack two FP32 operands into FP16 using nearest-even rounding; preserve inactive lanes.
int rj_internal_arith_v_cvt_pk_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Pack, 32>(flags, exec_mask, mode, d, a, b);
}

// Pack two FP32 operands into FP16 using nearest-even rounding; preserve inactive lanes.
int rj_internal_arith_v_cvt_pk_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Pack, 64>(flags, exec_mask, mode, d, a, b);
}

// Narrow FP32 to one FP16 half using a seed; preserve the other half; preserve inactive lanes.
int rj_internal_arith_v_cvt_sr_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Stochastic, 32>(flags, exec_mask, mode, d,
                                                                        a, b);
}

// Narrow FP32 to one FP16 half using a seed; preserve the other half; preserve inactive lanes.
int rj_internal_arith_v_cvt_sr_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Stochastic, 64>(flags, exec_mask, mode, d,
                                                                        a, b);
}

// Pack two FP32 operands into FP16 using successive stochastic seeds; preserve inactive lanes.
int rj_internal_arith_v_cvt_sr_pk_f16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, const uint32_t *const *c) {
  return execute<Float16Format::F16, Float16Conversion::StochasticPack, 32>(flags, exec_mask, mode,
                                                                            d, a, b, c);
}

// Pack two FP32 operands into FP16 using successive stochastic seeds; preserve inactive lanes.
int rj_internal_arith_v_cvt_sr_pk_f16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, const uint32_t *const *c) {
  return execute<Float16Format::F16, Float16Conversion::StochasticPack, 64>(flags, exec_mask, mode,
                                                                            d, a, b, c);
}

// Widen the selected BF16 half to FP32 with MI350X (gfx950) modifier, NaN, and denormal rules.
int rj_internal_arith_v_cvt_f32_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a) {
  return execute<Float16Format::Bf16, Float16Conversion::Widen, 32, true>(flags, exec_mask, mode, d,
                                                                          a);
}

// Widen the selected BF16 half to FP32 with MI350X (gfx950) modifier, NaN, and denormal rules.
int rj_internal_arith_v_cvt_f32_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a) {
  return execute<Float16Format::Bf16, Float16Conversion::Widen, 64, true>(flags, exec_mask, mode, d,
                                                                          a);
}

// Pack two FP32 operands into BF16 with MI350X (gfx950) NaN-quieting and input-denormal rules.
int rj_internal_arith_v_cvt_pk_bf16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b) {
  return execute<Float16Format::Bf16, Float16Conversion::Pack, 32, true>(flags, exec_mask, mode, d,
                                                                         a, b);
}

// Pack two FP32 operands into BF16 with MI350X (gfx950) NaN-quieting and input-denormal rules.
int rj_internal_arith_v_cvt_pk_bf16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b) {
  return execute<Float16Format::Bf16, Float16Conversion::Pack, 64, true>(flags, exec_mask, mode, d,
                                                                         a, b);
}

// Narrow FP32 to one BF16 half using a seed with MI350X (gfx950) NaN, overflow, and denormal rules.
int rj_internal_arith_v_cvt_sr_bf16_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b) {
  return execute<Float16Format::Bf16, Float16Conversion::Stochastic, 32, true>(flags, exec_mask,
                                                                               mode, d, a, b);
}

// Narrow FP32 to one BF16 half using a seed with MI350X (gfx950) NaN, overflow, and denormal rules.
int rj_internal_arith_v_cvt_sr_bf16_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                            uint32_t *const *d, const uint32_t *const *a,
                                            const uint32_t *const *b) {
  return execute<Float16Format::Bf16, Float16Conversion::Stochastic, 64, true>(flags, exec_mask,
                                                                               mode, d, a, b);
}

// Alternate spelling of the same measured gfx950 operation.
int rj_internal_arith_v_cvt_sr_bf16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b) {
  return rj_internal_arith_v_cvt_sr_bf16_f32_w32(flags, exec_mask, mode, d, a, b);
}
int rj_internal_arith_v_cvt_sr_bf16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b) {
  return rj_internal_arith_v_cvt_sr_bf16_f32_w64(flags, exec_mask, mode, d, a, b);
}

// Pack two FP32 operands into FP16 with MI350X (gfx950) guest rounding, denormal, and NaN rules.
int rj_internal_arith_v_cvt_pk_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Pack, 32, true>(flags, exec_mask, mode, d,
                                                                        a, b);
}

// Pack two FP32 operands into FP16 with MI350X (gfx950) guest rounding, denormal, and NaN rules.
int rj_internal_arith_v_cvt_pk_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Pack, 64, true>(flags, exec_mask, mode, d,
                                                                        a, b);
}

// Narrow FP32 to one FP16 half using a seed with MI350X (gfx950) NaN and overflow rules.
int rj_internal_arith_v_cvt_sr_f16_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Stochastic, 32, true>(flags, exec_mask,
                                                                              mode, d, a, b);
}

// Narrow FP32 to one FP16 half using a seed with MI350X (gfx950) NaN and overflow rules.
int rj_internal_arith_v_cvt_sr_f16_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *const *b) {
  return execute<Float16Format::F16, Float16Conversion::Stochastic, 64, true>(flags, exec_mask,
                                                                              mode, d, a, b);
}

// Pack two FP32 operands into BF16 using successive stochastic seeds with MI455X (gfx1250) NaN,
// overflow, and input-denormal rules.
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                       uint64_t mode, uint32_t *const *d,
                                                       const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       const uint32_t *const *c) {
  return execute<Float16Format::Bf16, Float16Conversion::StochasticPack, 32, false, true>(
      flags, exec_mask, mode, d, a, b, c);
}

// Pack two FP32 operands into BF16 using successive stochastic seeds with MI455X (gfx1250) NaN,
// overflow, and input-denormal rules.
int rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                       uint64_t mode, uint32_t *const *d,
                                                       const uint32_t *const *a,
                                                       const uint32_t *const *b,
                                                       const uint32_t *const *c) {
  return execute<Float16Format::Bf16, Float16Conversion::StochasticPack, 64, false, true>(
      flags, exec_mask, mode, d, a, b, c);
}
