// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 unary math, integral rounding, and mantissa decomposition.
// Owns public entry points and their validation/dispatch policy.
// FP32 transcendental flushing follows rocjitsu's shared execution models
// and is checked against gfx1201 hardware captures.

#include "math/unary.h"
#include "common/alu.h"
#include "common/input_status.h"
#include "common/sdwa_dispatch.h"
#include "common/sdwa_output.h"
#include "common/validation.h"
#include "fp/fma_scalar.h"
#include "fp/frexp_status.h"
#include "math/fract.h"
#include "math/frexp_mant.h"
#include "math/integral_status.h"
#include "math/sfu_status.h"
#include "math/unary_exact.h"
#include "math/unary_impl.h"
#include "math/x86_64/exp_exact.h"
#include "math/x86_64/log_exact.h"
#include "math/x86_64/rcp_exact.h"
#include "math/x86_64/root_exact.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

using rocjitsu::arith::FpArch;

namespace {
// Exact unary mappings with the inherited scalar models as fallback.
template <rocjitsu::arith::Unary Op, bool QuietNan = false>
[[gnu::noinline]] int unary_exact(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a, FpArch arch,
                                  uint32_t *state) {
  const bool pre_gfx12 = arch == FpArch::PreGfx12;
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return unary_exact<Op, QuietNan>(flags, exec_mask, uint32_t(mode), d, source, arch,
                                           state);
        });
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
              RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              (pre_gfx12 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0))) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if constexpr (rocjitsu::arith::reciprocal_or_exp_log<Op>) {
    if (rocjitsu::arith::reports_fp_status(flags)) {
      if (!state) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
      if (!(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
          (!pre_gfx12 || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                          !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)))) {
        return rocjitsu::arith::classify_sfu_wave<false,
                                                  rocjitsu::arith::sfu_input_causes<Op, false>>(
            flags, exec_mask, uint32_t(mode), d[0], a[0], state, [&](uint32_t *out) {
              return unary_exact<Op, QuietNan>(numeric_flags, exec_mask, mode, &out, a, arch,
                                               nullptr);
            });
      }
      flags = numeric_flags;
    }
  }
  // A pre-GFX12 encoded OMOD suppresses SQRT causes even when IEEE disables its scaling.
  const bool report = rocjitsu::arith::reports_fp_status(flags) &&
                      !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
                      (!pre_gfx12 || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                                      !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)));
  if (pre_gfx12 && ((flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) ||
                    (!rocjitsu::arith::unary_flushes_f32<Op> &&
                     !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)))) {
    mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
  }
  // CDNA integral operations quiet NaNs independently of the guest IEEE gate.
  // Resolve OMOD above before using IEEE to select the shared NaN policy.
  if constexpr (QuietNan) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  if constexpr (rocjitsu::arith::unary_flushes_f32<Op>) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
    if (!rocjitsu::arith::reports_fp_status(flags) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::frexp_mant_x86_64_v4(flags, exec_mask, uint32_t(mode), d, a,
                                            !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
    if (!rocjitsu::arith::reports_fp_status(flags) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      rocjitsu::arith::unary_x86_64_v3(Op, exec_mask, uint32_t(mode), d[0], a[0],
                                       flags | (pre_gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
  if constexpr (Op == rocjitsu::arith::Unary::Exp) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::exp_exact_x86_64_v4(flags, exec_mask, uint32_t(mode), d[0], a[0],
                                           !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      rocjitsu::arith::exp_exact_x86_64_v3(flags, exec_mask, uint32_t(mode), d[0], a[0],
                                           !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
  }
  if constexpr (Op == rocjitsu::arith::Unary::Log) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::log_exact_x86_64_v4(flags, exec_mask, uint32_t(mode), d[0], a[0],
                                           !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      rocjitsu::arith::log_exact_x86_64_v3(flags, exec_mask, uint32_t(mode), d[0], a[0],
                                           !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
  }
  if constexpr (Op == rocjitsu::arith::Unary::Rcp) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (!((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) && (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::rcp_exact_x86_64_v4(flags, exec_mask, uint32_t(mode), d[0], a[0],
                                           !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (!((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) && (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      rocjitsu::arith::rcp_exact_x86_64_v3(flags, exec_mask, uint32_t(mode), d[0], a[0],
                                           !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
  }
  if constexpr (Op == rocjitsu::arith::Unary::Rsq || Op == rocjitsu::arith::Unary::Sqrt) {
    // RDNA SQRT status is classified only by the scalar loop below.
    [[maybe_unused]] const bool simd_root =
        !(Op == rocjitsu::arith::Unary::Sqrt && rocjitsu::arith::reports_fp_status(flags));
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (simd_root &&
        !((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) && (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      uint32_t causes = rocjitsu::arith::root_exact_x86_64_v4(
          Op == rocjitsu::arith::Unary::Rsq, flags, exec_mask, uint32_t(mode), d[0], a[0],
          !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE),
          rocjitsu::arith::reports_fp_status(flags));
      if (rocjitsu::arith::reports_fp_status(flags)) {
        *state |= causes;
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (simd_root &&
        !((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) && (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      uint32_t causes = rocjitsu::arith::root_exact_x86_64_v3(
          Op == rocjitsu::arith::Unary::Rsq, flags, exec_mask, uint32_t(mode), d[0], a[0],
          !pre_gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE),
          rocjitsu::arith::reports_fp_status(flags));
      if (rocjitsu::arith::reports_fp_status(flags)) {
        *state |= causes;
      }
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
  }
  if constexpr (rocjitsu::arith::unary_rounds_f32<Op>) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (!rocjitsu::arith::reports_fp_status(flags) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::round_exact_x86_64_v4(Op, exec_mask, uint32_t(mode), d[0], a[0],
                                             flags |
                                                 (pre_gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (!rocjitsu::arith::reports_fp_status(flags) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      rocjitsu::arith::round_exact_x86_64_v3(Op, exec_mask, uint32_t(mode), d[0], a[0],
                                             flags |
                                                 (pre_gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
#endif
  }
  uint32_t causes = 0;
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    if constexpr (rocjitsu::arith::unary_rounds_f32<Op>) {
      if (rocjitsu::arith::reports_fp_status(flags)) {
        causes |=
            rocjitsu::arith::integral_causes<32>(a[0][lane], (exec_mask >> lane) & 1, flags, mode);
      }
    }
    if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
      if (rocjitsu::arith::reports_fp_status(flags)) {
        causes |= rocjitsu::arith::frexp_causes(rocjitsu::arith::classify_input<32>(a[0][lane]),
                                                (exec_mask >> lane) & 1,
                                                flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
      }
    }
    result[lane] =
        rocjitsu::arith::unary_exact_value<Op>(flags, uint32_t(mode), a[0][lane], pre_gfx12);
    if constexpr (Op == rocjitsu::arith::Unary::Sqrt) {
      if (report && ((exec_mask >> lane) & 1)) {
        uint32_t input = a[0][lane];
        if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
          input &= 0x7fffffffU;
        }
        if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
          input ^= 0x80000000U;
        }
        const uint32_t magnitude = input & 0x7fffffffU;
        if (magnitude > 0x7f800000U) {
          if (!(magnitude & 0x400000U)) {
            causes |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
          }
        } else if ((input >> 31) && magnitude >= 0x800000U) {
          causes |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
        } else if (!(input >> 31) && magnitude >= 0x800000U && magnitude < 0x7f800000U &&
                   !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) {
          // Only powers of four have a clear INEXACT on silicon, even for exact roots.
          const bool power_of_four = (magnitude & 0x00ffffffU) == 0x00800000U;
          if (!power_of_four) {
            causes |= RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
          }
        }
      }
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    *state |= causes;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Separate the two scalar clamp policies at compile time so the default loop
// retains its existing vectorization. Both architectures share these kernels.
// FRACT has one model and no exact kernel; entry points checked against their architecture's
// captures pass AcceptExact so strict exact runs this path.
template <rocjitsu::arith::Unary Op, bool PreserveClampNan = false, bool AcceptExact = false>
int unary_loose(uint64_t flags, uint32_t exec_mask, uint64_t modifiers, uint32_t *const *d,
                const uint32_t *const *a) {
  if (modifiers >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, modifiers, a,
                                        [&](uint32_t exec_mask, const uint32_t *const *source) {
                                          return unary_loose<Op, PreserveClampNan, AcceptExact>(
                                              flags, exec_mask, uint32_t(modifiers), d, source);
                                        });
  }

  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
                         (Op == rocjitsu::arith::Unary::Fract ? RJ_INTERNAL_ARITH_ALU_SDWA : 0);
  constexpr uint64_t fp_flags =
      RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
      (PreserveClampNan ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (int error = rocjitsu::arith::validate(flags, modifiers & ~known, fp_flags)) {
    return error;
  }
  if (!AcceptExact &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (rocjitsu::arith::unary_flushes_f32<Op>) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::unary_loose_x86_64_v4<Op>(flags, exec_mask, uint32_t(modifiers), d[0], a[0]);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (Op == rocjitsu::arith::Unary::Fract) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::fract_x86_64_v4(flags, exec_mask, uint32_t(modifiers), d, a,
                                       flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::frexp_mant_x86_64_v4(flags, exec_mask, uint32_t(modifiers), d, a,
                                            flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  if constexpr (rocjitsu::arith::unary_rounds_f32<Op>) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::round_exact_x86_64_v4(Op, exec_mask, uint32_t(modifiers), d[0], a[0], flags);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::unary_x86_64_v3(Op, exec_mask, modifiers, d[0], a[0], flags);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  const auto sdwa_output = rocjitsu::arith::sdwa_output_policy(flags, uint32_t(modifiers));
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    float value = rocjitsu::arith::alu_input(a[0][lane], modifiers);

    // Some special functions flush unconditionally; other operations follow the guest denormal
    // controls.
    if constexpr (rocjitsu::arith::unary_flushes_f32<Op>) {
      value = rocjitsu::arith::flush_denorm_f32(value);
    } else {
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        value = rocjitsu::arith::flush_denorm_f32(value);
      }
    }
    if constexpr (Op == rocjitsu::arith::Unary::Fract) {
      if ((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) && __builtin_isfinite(value)) {
        // Reuse inherited directed FMA rounding for the subtraction x - floor(x).
        uint32_t bits = rocjitsu::arith::fma_value_f32(
            rocjitsu::arith::as_bits(value), 0x3f800000U,
            rocjitsu::arith::as_bits(-__builtin_floorf(value)), flags, false);
        value = rocjitsu::arith::as_float(bits & 0x7fffffffU ? bits : 0);
        if (value > 0x1.fffffep-1f) {
          value = 0x1.fffffep-1f;
        }
      } else {
        value = rocjitsu::arith::unary_value<Op>(value);
      }
    } else {
      value = rocjitsu::arith::unary_value<Op>(value);
    }
    if constexpr (Op == rocjitsu::arith::Unary::Fract) {
      const uint32_t raw =
          rocjitsu::arith::as_bits(rocjitsu::arith::alu_input(a[0][lane], modifiers));
      const uint32_t magnitude = raw & 0x7fffffff;
      // Inherited FRACT preserves a NaN payload and maps either infinity to negative quiet NaN.
      if (magnitude >= 0x7f800000) {
        value = rocjitsu::arith::as_float(
            magnitude == 0x7f800000
                ? 0xffc00000U
                : raw | (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE ? 0x00400000U : 0));
      }
    }
    if constexpr (rocjitsu::arith::unary_flushes_f32<Op>) {
      value = rocjitsu::arith::flush_denorm_f32(value);
    } else if constexpr (Op == rocjitsu::arith::Unary::Fract) {
      if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
          (!(modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) ||
           (modifiers & RJ_INTERNAL_ARITH_ALU_SDWA))) {
        value = rocjitsu::arith::flush_denorm_f32(value);
      }
    }
    uint32_t output_mode = modifiers;
    if constexpr (PreserveClampNan) {
      if ((rocjitsu::arith::as_bits(value) & 0x7fffffff) > 0x7f800000) {
        output_mode &= ~RJ_INTERNAL_ARITH_ALU_CLAMP;
      }
    }
    if (modifiers & RJ_INTERNAL_ARITH_ALU_SDWA) {
      result[lane] = rocjitsu::arith::sdwa_output_f32(rocjitsu::arith::as_bits(value), sdwa_output);
    } else if constexpr (rocjitsu::arith::unary_rounds_f32<Op>) {
      result[lane] =
          rocjitsu::arith::unary_exact_output(flags, output_mode, rocjitsu::arith::as_bits(value));
    } else {
      result[lane] = rocjitsu::arith::as_bits(rocjitsu::arith::alu_output_f32(value, output_mode));
    }
    if constexpr (Op == rocjitsu::arith::Unary::Fract || Op == rocjitsu::arith::Unary::FrexpMant) {
      uint32_t raw = rocjitsu::arith::as_bits(rocjitsu::arith::alu_input(a[0][lane], modifiers));
      if (!(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) && (raw & 0x7fffffff) > 0x7f800000 &&
          (!(modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP) || PreserveClampNan)) {
        result[lane] = raw;
      }
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP32 unary math for the selected lanes. Requires validated controls; preserve
// inactive destination lanes.
template <rocjitsu::arith::Unary Op, FpArch Arch = FpArch::Gfx12, bool QuietNan = false,
          bool AcceptExact = false, bool AllowSdwa = false, bool ReportIntegral = false>
int unary(uint64_t flags, uint32_t exec_mask, uint64_t modifiers, uint32_t *const *d,
          const uint32_t *const *a, uint32_t *excp_flag_user = nullptr) {
  if (modifiers & RJ_INTERNAL_ARITH_ALU_SDWA) {
    if constexpr (!AllowSdwa) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (modifiers >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
      // Normalized finite mantissas stay normal under every OMOD; their policies coincide.
      modifiers &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
    }
  }
  if (!rocjitsu::arith::reciprocal_or_exp_log<Op> && rocjitsu::arith::reports_fp_status(flags) &&
      ((!ReportIntegral && Op != rocjitsu::arith::Unary::Sqrt &&
        Op != rocjitsu::arith::Unary::FrexpMant) ||
       !rocjitsu::arith::is_exact(flags))) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if constexpr (Op != rocjitsu::arith::Unary::Fract) {
    if (QuietNan || rocjitsu::arith::is_exact(flags)) {
      return unary_exact<Op, QuietNan>(flags, exec_mask, modifiers, d, a, Arch, excp_flag_user);
    }
  }
  if constexpr (Arch == FpArch::PreGfx12) {
    // Transcendentals use forced-flush OMOD policy. Other unary operations
    // use the guest output-denormal policy, even where their result cannot
    // be subnormal. Both policies also honor RDNA3 IEEE mode.
    if ((flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) ||
        (!rocjitsu::arith::unary_flushes_f32<Op> &&
         !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
      modifiers &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
    }
    // CDNA keeps the existing guest OMOD gate but always quiets NaNs.
    if constexpr (QuietNan) {
      flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
    }
    if (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) {
      return unary_loose<Op, true, AcceptExact>(flags, exec_mask, modifiers, d, a);
    }
  }
  return unary_loose<Op, false, AcceptExact>(
      flags | (Arch == FpArch::PreGfx12 ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE), exec_mask, modifiers,
      d, a);
}

// Evaluate FP32 unary math for Wave64. Reject invalid controls before changing outputs.
template <rocjitsu::arith::Unary Op, FpArch Arch = FpArch::Gfx12, bool QuietNan = false,
          bool AcceptExact = false, bool AllowSdwa = false, bool ReportIntegral = false>
int unary_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                 const uint32_t *const *a, uint32_t *excp_flag_user = nullptr) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = unary<Op, Arch, QuietNan, AcceptExact, AllowSdwa, ReportIntegral>(
          flags, 0, mode, nullptr, nullptr, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t staged_causes = 0;
  uint32_t *half_status = excp_flag_user;
  if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
    if (rocjitsu::arith::reports_fp_status(flags)) {
      half_status = &staged_causes;
    }
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = mode;
    if (mode & RJ_INTERNAL_ARITH_DPP16) {
      // Each half-wave uses only its own two DPP16 rows.
      uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
      half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                               (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
    }
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source = a[0] + half * 32;
    if (int error = unary<Op, Arch, QuietNan, AcceptExact, AllowSdwa, ReportIntegral>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &source,
            half_status)) {
      return error;
    }
  }
  if constexpr (Op == rocjitsu::arith::Unary::FrexpMant) {
    if (rocjitsu::arith::reports_fp_status(flags)) {
      *excp_flag_user |= staged_causes;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

template <rocjitsu::arith::Unary Op, typename Mask>
int gfx950_unary_f32(uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *const *d,
                     const uint32_t *const *a, uint32_t *trapsts) {
  const bool requested_mode2 =
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  const uint64_t core_flags =
      Op == rocjitsu::arith::Unary::Fract
          ? flags
          : rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags);
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        if (int error = unary<Op, FpArch::PreGfx12, false, true>(core_flags, 0, core_mode, nullptr,
                                                                 nullptr, trapsts)) {
          return error;
        }
        const bool active_sdwa_omod =
            (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) &&
            (rocjitsu::arith::effective_output_modifiers(flags, instruction_flags) &
             RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
        if (requested_mode2 && ((instruction_flags >> 32) || active_sdwa_omod)) {
          return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
        }
        if constexpr (sizeof(Mask) == 4) {
          return unary<Op, FpArch::PreGfx12, false, true>(core_flags, exec_mask, core_mode, d, a,
                                                          trapsts);
        } else {
          return unary_wave64<Op, FpArch::PreGfx12, false, true>(core_flags, exec_mask, core_mode,
                                                                 d, a, trapsts);
        }
      });
}

template <typename Call, typename Mask>
int gfx10_sfu(Call call, uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
              uint32_t *const *d, const uint32_t *const *a, uint32_t *trapsts) {
  // The SDWA finalizer consumes the encoded OMOD/CLAMP. On GFX10 these
  // controls suppress all causes even when MODE suppresses numeric OMOD.
  const bool muted =
      (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) &&
      (instruction_flags & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP));
  if (muted && exec_mask && rocjitsu::arith::reports_fp_status(flags) && !trapsts) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t core_flags = muted ? rocjitsu::arith::without_fp_status(flags) : flags;
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Nearest>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core) {
        return call(core_flags, exec_mask, core, d, a, muted ? nullptr : trapsts);
      });
}

} // namespace

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Trunc, FpArch::PreGfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Trunc, FpArch::Gfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_trunc_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::Trunc>(flags, exec_mask, instruction_flags, d, a,
                                              excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Ceil, FpArch::PreGfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Ceil, FpArch::Gfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_ceil_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::Ceil>(flags, exec_mask, instruction_flags, d, a,
                                             excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Rndne, FpArch::PreGfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Rndne, FpArch::Gfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_rndne_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::Rndne>(flags, exec_mask, instruction_flags, d, a,
                                              excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Floor, FpArch::PreGfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary<rocjitsu::arith::Unary::Floor, FpArch::Gfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_floor_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::Floor>(flags, exec_mask, instruction_flags, d, a,
                                              excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (exec_mask && !trapsts && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Sqrt, FpArch::PreGfx12>(flags, exec_mask, instruction_flags,
                                                               d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts) {
  if (exec_mask && !trapsts && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Native SDWA applies encoded output controls after the fixed-rounding SQRT core.
  const bool suppressed =
      (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) &&
      (instruction_flags & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP));
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Nearest>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        uint64_t core_flags = rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags);
        if (suppressed && rocjitsu::arith::reports_fp_status(core_flags)) {
          core_flags = rocjitsu::arith::without_fp_status(core_flags);
        }
        return rj_internal_arith_v_sqrt_f32_w32(core_flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Sqrt>(flags, exec_mask, instruction_flags, d, a,
                                             excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Rcp, FpArch::PreGfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, trapsts);
}

int rj_internal_arith_v_rcp_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_rcp_f32_w32, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Rcp>(flags, exec_mask, instruction_flags, d, a,
                                            excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Rsq, FpArch::PreGfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_rsq_f32_w32, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Rsq>(flags, exec_mask, instruction_flags, d, a,
                                            excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_exp_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Exp, FpArch::PreGfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_exp_f32_w32, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_exp_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Exp>(flags, exec_mask, instruction_flags, d, a,
                                            excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_log_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Log, FpArch::PreGfx12>(flags, exec_mask, instruction_flags,
                                                              d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_log_f32_w32, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_log_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::Log>(flags, exec_mask, instruction_flags, d, a,
                                            excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f32_w32(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::Fract, FpArch::PreGfx12, false, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rocjitsu::arith::gfx12_fract_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::Fract, FpArch::Gfx12, false, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_fract_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rj_internal_arith_v_fract_f32_w32_gfx1201(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

int rj_internal_arith_v_fract_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::gfx12_fract_f32_w32_numeric(flags, exec_mask, instruction_flags, d, a,
                                                      excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12>(flags, exec_mask, mode, d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *excp_flag_user) {
  if (int error =
          rocjitsu::arith::resolve_frexp_flags<false>(flags, exec_mask, mode, excp_flag_user)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::FrexpMant>(flags, exec_mask, mode, d, a, excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Trunc, FpArch::PreGfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Trunc, FpArch::Gfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_trunc_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Trunc>(flags, exec_mask, instruction_flags, d, a,
                                                     excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Ceil, FpArch::PreGfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Ceil, FpArch::Gfx12, false, false, false, true>(
            flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_ceil_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Ceil>(flags, exec_mask, instruction_flags, d, a,
                                                    excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Rndne, FpArch::PreGfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Rndne, FpArch::Gfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_rndne_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Rndne>(flags, exec_mask, instruction_flags, d, a,
                                                     excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_integral<true, true>(
      flags, exec_mask, instruction_flags, trapsts,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Floor, FpArch::PreGfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_integral<false, true>(
      flags, exec_mask, instruction_flags, excp_flag_user,
      [&](uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *status) {
        return unary_wave64<rocjitsu::arith::Unary::Floor, FpArch::Gfx12, false, false, false,
                            true>(flags, exec_mask, mode, d, a, status);
      });
}

// Keep the inherited CDNA5 arithmetic and validation policy.
int rj_internal_arith_v_floor_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Floor>(flags, exec_mask, instruction_flags, d, a,
                                                     excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     uint32_t *trapsts) {
  if (exec_mask && !trapsts && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Sqrt, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_sqrt_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *trapsts) {
  if (exec_mask && !trapsts && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Native SDWA applies encoded output controls after the fixed-rounding SQRT core.
  const bool suppressed =
      (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) &&
      (instruction_flags & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP));
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Nearest>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        uint64_t core_flags = rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags);
        if (suppressed && rocjitsu::arith::reports_fp_status(core_flags)) {
          core_flags = rocjitsu::arith::without_fp_status(core_flags);
        }
        return rj_internal_arith_v_sqrt_f32_w64(core_flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_sqrt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Sqrt>(flags, exec_mask, instruction_flags, d, a,
                                                    excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Rcp, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rcp_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_rcp_f32_w64, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rcp_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Rcp>(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Rsq, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_rsq_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_rsq_f32_w64, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rsq_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Rsq>(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_exp_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Exp, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_exp_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_exp_f32_w64, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_exp_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Exp>(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_log_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Log, FpArch::PreGfx12>(
      flags, exec_mask, instruction_flags, d, a, trapsts);
}

int rj_internal_arith_v_log_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *trapsts) {
  return gfx10_sfu(rj_internal_arith_v_log_f32_w64, flags, exec_mask, instruction_flags, d, a,
                   trapsts);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_log_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::Log>(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f32_w64(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Fract, FpArch::PreGfx12, false, true>(
      flags, exec_mask, instruction_flags, d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rocjitsu::arith::gfx12_fract_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a,
                                                 uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Fract, FpArch::Gfx12, false, true>(
      flags, exec_mask, instruction_flags, d, a, excp_flag_user);
}

int rj_internal_arith_v_fract_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rj_internal_arith_v_fract_f32_w64_gfx1201(flags, exec_mask, instruction_flags, d, a,
                                                   excp_flag_user);
}

int rj_internal_arith_v_fract_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, uint32_t *excp_flag_user) {
  return rocjitsu::arith::gfx12_fract_f32_w64_numeric(flags, exec_mask, instruction_flags, d, a,
                                                      excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return unary_wave64<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12>(flags, exec_mask, mode,
                                                                           d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *excp_flag_user) {
  if (int error =
          rocjitsu::arith::resolve_frexp_flags<false>(flags, exec_mask, mode, excp_flag_user)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::FrexpMant>(flags, exec_mask, mode, d, a,
                                                         excp_flag_user);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary<rocjitsu::arith::Unary::Trunc, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary_wave64<rocjitsu::arith::Unary::Trunc, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary<rocjitsu::arith::Unary::Ceil, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary_wave64<rocjitsu::arith::Unary::Ceil, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary<rocjitsu::arith::Unary::Floor, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary_wave64<rocjitsu::arith::Unary::Floor, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary<rocjitsu::arith::Unary::Rndne, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary_wave64<rocjitsu::arith::Unary::Rndne, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts) {
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary_wave64<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12, true>(
            rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), exec_mask, core_mode,
            d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary<rocjitsu::arith::Unary::Fract, FpArch::PreGfx12, true>(
            flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return unary_wave64<rocjitsu::arith::Unary::Fract, FpArch::PreGfx12, true>(
            flags, exec_mask, core_mode, d, a, trapsts);
      });
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary<rocjitsu::arith::Unary::Trunc, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary<rocjitsu::arith::Unary::Ceil, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary<rocjitsu::arith::Unary::Rndne, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary<rocjitsu::arith::Unary::Floor, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_trunc_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Trunc, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_ceil_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Ceil, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_rndne_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Rndne, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_floor_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Floor, FpArch::PreGfx12, true>(
      flags, exec_mask, instruction_flags, d, a, state);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12, true, false, true>(
      flags, exec_mask, mode, d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_frexp_mant_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary_wave64<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12, true, false, true>(
      flags, exec_mask, mode, d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary<rocjitsu::arith::Unary::Fract, FpArch::PreGfx12, true, false, true>(flags, exec_mask,
                                                                                   mode, d, a);
}

// Evaluate the instruction under its inherited architecture policy.
int rj_internal_arith_v_fract_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                             uint32_t *const *d, const uint32_t *const *a,
                                             [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return unary_wave64<rocjitsu::arith::Unary::Fract, FpArch::PreGfx12, true, false, true>(
      flags, exec_mask, mode, d, a);
}

int rj_internal_arith_v_trunc_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Trunc>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_trunc_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Trunc>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_ceil_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Ceil>(flags, exec_mask, instruction_flags, d, a,
                                                        trapsts);
}

int rj_internal_arith_v_ceil_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Ceil>(flags, exec_mask, instruction_flags, d, a,
                                                        trapsts);
}

int rj_internal_arith_v_floor_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Floor>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_floor_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Floor>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_rndne_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Rndne>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_rndne_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Rndne>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_frexp_mant_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::FrexpMant>(flags, exec_mask, instruction_flags, d,
                                                             a, trapsts);
}

int rj_internal_arith_v_frexp_mant_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::FrexpMant>(flags, exec_mask, instruction_flags, d,
                                                             a, trapsts);
}

int rj_internal_arith_v_fract_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Fract>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_fract_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, uint32_t *trapsts) {
  return gfx950_unary_f32<rocjitsu::arith::Unary::Fract>(flags, exec_mask, instruction_flags, d, a,
                                                         trapsts);
}

int rj_internal_arith_v_frexp_mant_f32_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status) {
  if (int error = rocjitsu::arith::resolve_frexp_flags<true>(flags, exec_mask, mode, status)) {
    return error;
  }
  return unary<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12, false, false, true>(
      flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_frexp_mant_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status) {
  // Bit-exact modes use the RDNA model; the inherited gfx908 one quiets sNaNs with IEEE clear.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    return rj_internal_arith_v_frexp_mant_f32_w32_gfx908(flags, exec_mask, mode, d, a, status);
  }
  return rj_internal_arith_v_frexp_mant_f32_w32_gfx11(flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_frexp_mant_f32_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status) {
  if (int error = rocjitsu::arith::resolve_frexp_flags<true>(flags, exec_mask, mode, status)) {
    return error;
  }
  return unary_wave64<rocjitsu::arith::Unary::FrexpMant, FpArch::PreGfx12, false, false, true>(
      flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_frexp_mant_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 uint32_t *status) {
  // Bit-exact modes use the RDNA model; the inherited gfx908 one quiets sNaNs with IEEE clear.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
    return rj_internal_arith_v_frexp_mant_f32_w64_gfx908(flags, exec_mask, mode, d, a, status);
  }
  return rj_internal_arith_v_frexp_mant_f32_w64_gfx11(flags, exec_mask, mode, d, a, status);
}

int rj_internal_arith_v_frexp_mant_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   [[maybe_unused]] uint32_t *status) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_frexp_mant_f32_w32_gfx12(flags, exec_mask, mode, d, a, nullptr);
}

int rj_internal_arith_v_frexp_mant_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t mode, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   [[maybe_unused]] uint32_t *status) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_frexp_mant_f32_w64_gfx12(flags, exec_mask, mode, d, a, nullptr);
}
