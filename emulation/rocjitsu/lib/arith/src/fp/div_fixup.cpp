// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Division-result fixup, special values, and optional guest exception causes.
// Owns public entry points and their validation/dispatch policy.

#include "common/validation.h"
#include "common/vgpr.h"
#include "fp/div_fixup_impl.h"
#include "fp/float_output.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

static int rj_arith_v_div_fixup_f16_w32_gfx12_numeric(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags, uint32_t *d,
                                                      const uint32_t *a, const uint32_t *b,
                                                      const uint32_t *c, uint32_t *excp_flag_user);
static int rj_arith_v_div_fixup_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *trapsts);
static int rj_arith_v_div_fixup_f64_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts);
static int rj_arith_v_div_fixup_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c,
                                                [[maybe_unused]] uint32_t *trapsts);

namespace {
// Fix up division results and special values for the selected lanes. Requires validated
// controls; preserve inactive destination lanes.
template <int Width, bool Rdna3 = false, bool Cdna = false, bool Gfx950 = false>
int run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
        uint32_t *excp_flag_user);

// Flush only denominator/numerator subnormals, retaining their signs and all
// provisional-quotient bits. All source reads precede the instruction's stores.
// rocjitsu's classify_div_fixup applies this same flush before classifying
// exceptional arithmetic, with input-denormal causes suppressed. Classifying
// these already-flushed operands implements that rule without a second model.
template <int Width, bool Rdna3, bool Cdna, bool Gfx950 = false>
[[gnu::noinline]] int run_flushed(uint64_t flags, uint32_t exec_mask, uint32_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, const uint32_t *const *c,
                                  uint32_t *excp_flag_user) {
  using F = rocjitsu::arith::IeeeFormat<Width>;
  using T = typename F::Bits;
  uint32_t words[2][(Width == 64 ? 2 : 1)][32];
  const uint32_t *sources[2][(Width == 64 ? 2 : 1)];
  for (int operand = 0; operand < 2; ++operand) {
    const uint32_t *const *input = operand ? c : b;
    for (int lane = 0; lane < 32; ++lane) {
      T value = input[0][lane];
      if constexpr (Width == 64) {
        value |= T(input[1][lane]) << 32;
      }
      unsigned shift = 0;
      if constexpr (Width == 16) {
        shift = mode & (RJ_INTERNAL_ARITH_ALU_HIGH_B << operand) ? 16 : 0;
        value = (value >> shift) & 65535;
      }
      if (!(value & F::infinity)) {
        value &= F::sign;
      }
      if constexpr (Width == 16) {
        value <<= shift;
      }
      for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
        words[operand][reg][lane] = uint32_t(value >> (reg * 32));
      }
    }
    for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
      sources[operand][reg] = words[operand][reg];
    }
  }
  return run<Width, Rdna3, Cdna, Gfx950>(flags & ~RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                                         exec_mask, mode, d, a, sources[0], sources[1],
                                         excp_flag_user);
}

// Validate controls independently of the requested numerical/reporting policy.
template <int Width, bool Rdna3> int validate_controls(uint64_t flags, uint32_t mode) {
  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                                (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  constexpr uint32_t instruction_controls =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
      RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP |
      (Width == 16 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
                         RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_HIGH_D
                   : 0);
  return rocjitsu::arith::validate(flags, mode & ~instruction_controls, fp_flags);
}

// Fix up division results and special values for the selected lanes. Reject invalid controls
// before changing outputs.
template <int Width, bool Rdna3, bool Cdna, bool Gfx950>
int run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
        uint32_t *excp_flag_user) {
  // gfx950 keeps its calibrated status routing, which may omit storage when TRAPSTS is suppressed.
  if (!Cdna && !Gfx950 && exec_mask && !excp_flag_user &&
      rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = validate_controls<Width, Rdna3>(flags, mode)) {
    return error;
  }
  if (Width == 16 && !Gfx950 && (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) &&
      rocjitsu::arith::reports_fp_status(flags) && rocjitsu::arith::is_exact(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  constexpr bool cdna_numeric = Cdna && !Gfx950;
  [[maybe_unused]] constexpr bool cdna_legacy = Cdna && !Gfx950;
  [[maybe_unused]] const bool simd_width =
      Width != 16 || cdna_numeric || !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK);
  bool simd_flushes = false;
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  simd_flushes = (cdna_legacy || (Gfx950 && simd_width)) &&
                 rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3);
#elif defined(RJ_ARITH_HAVE_X86_64_V4)
  simd_flushes = (cdna_legacy || (Gfx950 && simd_width)) &&
                 rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4);
#endif
  if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && !simd_flushes) {
    return run_flushed<Width, Rdna3, Cdna, Gfx950>(flags, exec_mask, mode, d, a, b, c,
                                                   excp_flag_user);
  }
  bool report = rocjitsu::arith::reports_fp_status(flags) &&
                (!Gfx950 || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF));
  if (Gfx950 && report && !excp_flag_user) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  uint32_t exceptions = 0;
  if constexpr (Rdna3 && Width != 16 && !Gfx950) {
    if (report && !simd_flushes) {
      for (int lane = 0; lane < 32; ++lane) {
        if (!((exec_mask >> lane) & 1)) {
          continue;
        }
        using T = typename rocjitsu::arith::IeeeFormat<Width>::Bits;
        T av = a[0][lane], bv = b[0][lane], cv = c[0][lane];
        if constexpr (Width == 64) {
          av |= T(a[1][lane]) << 32;
          bv |= T(b[1][lane]) << 32;
          cv |= T(c[1][lane]) << 32;
        }
        if constexpr (Cdna) {
          // Legacy CDNA classifies modified sources before CLAMP.
          T values[] = {av, bv, cv};
          using F = rocjitsu::arith::IeeeFormat<Width>;
          for (int i = 0; i < 3; ++i) {
            if (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A << i)) {
              values[i] &= F::sign - 1;
            }
            if (mode & (RJ_INTERNAL_ARITH_ALU_NEG_A << i)) {
              values[i] ^= F::sign;
            }
          }
          exceptions |= rocjitsu::arith::fixup_legacy_exceptions<Width>(
              values[0], values[1], values[2],
              mode & ~(RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                       RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_A |
                       RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C),
              flags);
        } else {
          exceptions |= rocjitsu::arith::fixup_rdna3_exceptions<Width>(av, bv, cv, mode, flags);
        }
      }
    }
  }
  bool saturate = flags & RJ_INTERNAL_ARITH_FP16_OVFL;
  // Older CDNA/gfx1250 always quiet selected NaNs; gfx950 honors MODE.IEEE like RDNA3.
  // FP16 SIMD final packing uses nearest rounding; directed modes use the scalar packer.
  [[maybe_unused]] const uint64_t numeric_flags =
      flags | (cdna_numeric ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (simd_width && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    // Read status operands before the numeric stores, which may alias sources.
    if (report && (!Rdna3 || cdna_legacy || Gfx950)) {
      exceptions = rocjitsu::arith::fixup_exceptions_x86_64_v4<Width>(exec_mask, mode, a, b, c,
                                                                      flags, cdna_legacy);
    }
    rocjitsu::arith::fixup_x86_64_v4<Width, Rdna3>(exec_mask, mode, numeric_flags, d, a, b, c,
                                                   cdna_numeric);
    if (report) {
      *excp_flag_user |= exceptions;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (simd_width && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    if (report && (!Rdna3 || cdna_legacy || Gfx950)) {
      exceptions = rocjitsu::arith::fixup_exceptions_x86_64_v3<Width>(exec_mask, mode, a, b, c,
                                                                      flags, cdna_legacy);
    }
    rocjitsu::arith::fixup_x86_64_v3<Width, Rdna3>(exec_mask, mode, numeric_flags, d, a, b, c,
                                                   cdna_numeric);
    if (report) {
      *excp_flag_user |= exceptions;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  using T = typename rocjitsu::arith::IeeeFormat<Width>::Bits;
  T result[32];
  for (int lane = 0; lane < 32; ++lane) {
    T av = a[0][lane], bv = b[0][lane], cv = c[0][lane];
    if constexpr (Width == 64) {
      av |= T(a[1][lane]) << 32;
      bv |= T(b[1][lane]) << 32;
      cv |= T(c[1][lane]) << 32;
    }
    if constexpr (Width == 16) {
      av = (av >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) & 65535;
      bv = (bv >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0)) & 65535;
      cv = (cv >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0)) & 65535;
    }
    result[lane] = rocjitsu::arith::fixup_value<Width, Rdna3>(
        av, bv, cv, mode, saturate, unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24),
        flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
        flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
        cdna_numeric || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE), cdna_numeric);
    if (report && (!Rdna3 || Gfx950) && ((exec_mask >> lane) & 1)) {
      exceptions |= rocjitsu::arith::fixup_exceptions<Width>(av, bv, cv, mode);
    }
  }
  for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        if constexpr (Width == 16) {
          unsigned shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
          d[0][lane] = (d[0][lane] & ~(65535u << shift)) | (result[lane] << shift);
        } else {
          d[reg][lane] = uint32_t(result[lane] >> (Width == 64 ? 32 * reg : 0));
        }
      }
    }
  }
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Fix up division results and special values for Wave64. Reject invalid controls before
// changing outputs.
template <int Width, bool Rdna3 = false, bool Cdna = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint32_t *excp_flag_user) {
  if (!Cdna && exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  constexpr auto instruction = [] {
    if constexpr (Width == 16) {
      return Cdna    ? rj_internal_arith_v_div_fixup_f16_w32_gfx942
             : Rdna3 ? rj_arith_v_div_fixup_f16_w32_numeric
                     : rj_arith_v_div_fixup_f16_w32_gfx12_numeric;
    } else if constexpr (Width == 32) {
      return Cdna    ? rj_internal_arith_v_div_fixup_f32_w32_gfx942
             : Rdna3 ? rj_arith_v_div_fixup_f32_w32_numeric
                     : rj_internal_arith_v_div_fixup_f32_w32_gfx12;
    } else {
      return Cdna    ? rj_internal_arith_v_div_fixup_f64_w32_gfx942
             : Rdna3 ? rj_arith_v_div_fixup_f64_w32_numeric
                     : rj_internal_arith_v_div_fixup_f64_w32_gfx12;
    }
  }();

  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = instruction(flags, 0, mode, nullptr, nullptr, nullptr, nullptr, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  bool report = !(Width == 16 && Rdna3) && rocjitsu::arith::reports_fp_status(flags);

  // Delay the global-register write until all potentially aliased inputs are read.
  uint32_t exceptions = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = mode;
    if (mode & RJ_INTERNAL_ARITH_DPP16) {
      // Each half-wave uses only its own two DPP16 rows.
      uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
      half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                               (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
    }
    uint32_t *dest[Width == 64 ? 2 : 1];
    const uint32_t *av[Width == 64 ? 2 : 1], *bv[Width == 64 ? 2 : 1], *cv[Width == 64 ? 2 : 1];
    for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
      dest[reg] = d[reg] + half * 32;
      av[reg] = a[reg] + half * 32;
      bv[reg] = b[reg] + half * 32;
      cv[reg] = c[reg] + half * 32;
    }
    if (int error = instruction(flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags,
                                rocjitsu::arith::vgpr_operand < Width == 64 ? 2 : 1 > (dest),
                                rocjitsu::arith::vgpr_operand < Width == 64 ? 2 : 1 > (av),
                                rocjitsu::arith::vgpr_operand < Width == 64 ? 2 : 1 > (bv),
                                rocjitsu::arith::vgpr_operand < Width == 64 ? 2 : 1 > (cv),
                                report ? &exceptions : nullptr)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Resolve inherited CDNA behavior without advertising a new hardware-qualified model. Older CDNA
// gates OMOD; all CDNA quiets NaNs.
template <int Width, bool Older>
int run_cdna(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
             const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
             uint32_t *status) {
  const auto semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = validate_controls<Width, Older>(flags, uint32_t(mode))) {
    return error;
  }
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (Older && (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
                (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE))) {
    mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
  }
  return run<Width, true, true>(flags, exec_mask, uint32_t(mode), d, a, b, c, status);
}

// Classify the original quotient, denominator and numerator before aliased
// destinations can overwrite any of the three. Input FTZ applies to B and C.
template <int Width, bool Legacy, typename Mask, typename Numeric>
int rdna_fixup(uint64_t flags, Mask exec, uint64_t mode,
               rocjitsu::arith::VgprOperand<Width, uint32_t> d,
               rocjitsu::arith::VgprSource<Width> a, rocjitsu::arith::VgprSource<Width> b,
               rocjitsu::arith::VgprSource<Width> c, uint32_t *status, Numeric numeric) {
  using namespace rocjitsu::arith;
  if constexpr (Width == 16) {
    if (mode >> 32) {
      return execute_routed_wave(flags, exec, mode, a, status,
                                 [&](Mask lanes, const uint32_t *source) {
                                   return rdna_fixup<Width, Legacy>(flags, lanes, uint32_t(mode), d,
                                                                    source, b, c, status, numeric);
                                 });
    }
  }
  if (mode >> 32) {
    return numeric(flags, exec, mode, d, a, b, c, status);
  }
  if (!reports_fp_status(flags)) {
    return numeric(flags, exec, mode, d, a, b, c, nullptr);
  }
  flags = without_fp_status(flags);
  if (int error = numeric(flags, Mask{0}, mode, nullptr, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (exec && !status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  using F = IeeeFormat<Width>;
  uint32_t causes = 0;
  if (!(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
      (!Legacy || ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                   !(mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK)))) {
    for (Mask active = exec; active; active &= active - 1) {
      const int lane = __builtin_ctzll(active);
      auto read = [&](rocjitsu::arith::VgprSource<Width> src, unsigned index) {
        typename F::Bits raw = vgpr_word(src, 0)[lane];
        if constexpr (Width == 64) {
          raw |= uint64_t(src[1][lane]) << 32;
        } else if constexpr (Width == 16) {
          raw = uint16_t(raw >> (mode & (RJ_INTERNAL_ARITH_ALU_HIGH_A << index) ? 16 : 0));
        }
        if (index && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && !(raw & F::infinity)) {
          raw &= F::sign;
        }
        return raw;
      };
      causes |= fixup_exceptions<Width>(read(a, 0), read(b, 1), read(c, 2), uint32_t(mode));
    }
  }
  const int error = numeric(flags, exec, mode, d, a, b, c, nullptr);
  if (!error && exec) {
    *status |= causes;
  }
  return error;
}

} // namespace

// Execute DIV_FIXUP_F16 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f16_w32_gfx12_numeric(uint64_t flags, uint32_t exec_mask,
                                                      uint64_t instruction_flags, uint32_t *d,
                                                      const uint32_t *a, const uint32_t *b,
                                                      const uint32_t *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, instruction_flags, a, [&](uint32_t exec_mask, const uint32_t *source) {
          return run<16>(flags, exec_mask, uint32_t(instruction_flags), &d, &source, &b, &c,
                         excp_flag_user);
        });
  }
  return run<16>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, excp_flag_user);
}

int rj_internal_arith_v_div_fixup_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_fixup<16, false>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user,
                               rj_arith_v_div_fixup_f16_w32_gfx12_numeric);
}

// Execute DIV_FIXUP_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fixup_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<32>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, excp_flag_user);
}

// Execute DIV_FIXUP_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fixup_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<64>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

// Execute DIV_FIXUP_F16 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f16_w64_gfx12_numeric(uint64_t flags, uint64_t exec_mask,
                                                      uint64_t instruction_flags, uint32_t *d,
                                                      const uint32_t *a, const uint32_t *b,
                                                      const uint32_t *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<16>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, excp_flag_user);
}

int rj_internal_arith_v_div_fixup_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *excp_flag_user) {
  return rdna_fixup<16, false>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user,
                               rj_arith_v_div_fixup_f16_w64_gfx12_numeric);
}

// Execute DIV_FIXUP_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fixup_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<32>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, excp_flag_user);
}

// Execute DIV_FIXUP_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_div_fixup_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c,
                                                uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<64>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

// Execute DIV_FIXUP_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *trapsts) {
  // The legacy classifier is not qualified for strict reporting with DX10 clear.
  // Validate all controls first, without reading operands or writing outputs.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
      (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    if (instruction_flags >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (int error = run<32, true>(flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr,
                                  nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
      (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    instruction_flags &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
  }
  return run<32, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                          uint32_t *trapsts) {
  return rdna_fixup<32, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                              rj_arith_v_div_fixup_f32_w32_numeric);
}

// Execute DIV_FIXUP_F32 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *trapsts) {
  return run_wave64<32, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                          uint32_t *trapsts) {
  return rdna_fixup<32, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                              rj_arith_v_div_fixup_f32_w64_numeric);
}

// Execute DIV_FIXUP_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f64_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts) {
  // The legacy classifier is not qualified for strict reporting with DX10 clear.
  // Validate all controls first, without reading operands or writing outputs.
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
      (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    if (instruction_flags >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (int error = run<64, true>(flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr,
                                  nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }

  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
      (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    instruction_flags &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
  }
  return run<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_div_fixup_f64_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  return rdna_fixup<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                              rj_arith_v_div_fixup_f64_w32_numeric);
}

// Execute DIV_FIXUP_F64 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f64_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *trapsts) {
  return run_wave64<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_div_fixup_f64_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  return rdna_fixup<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                              rj_arith_v_div_fixup_f64_w64_numeric);
}

// Execute DIV_FIXUP_F16 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f16_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c,
                                                [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (int error = validate_controls<16, true>(flags, uint32_t(instruction_flags))) {
    return error;
  }
  if (!rocjitsu::arith::valid_dpp(instruction_flags)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  // RDNA3 applies OMOD only with outputs flushed and IEEE clear; W7900 captures match the shared
  // model there (round, then scale, FP16_OVFL saturating the recovered overflow first).
  if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
      (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    instruction_flags &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
  }
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, instruction_flags, a, [&](uint32_t exec_mask, const uint32_t *source) {
          return run<16, true>(flags, exec_mask, uint32_t(instruction_flags), &d, &source, &b, &c,
                               nullptr);
        });
  }
  return run<16, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, nullptr);
}

int rj_internal_arith_v_div_fixup_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                          [[maybe_unused]] uint32_t *trapsts) {
  return rdna_fixup<16, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                              rj_arith_v_div_fixup_f16_w32_numeric);
}

// Execute DIV_FIXUP_F16 for the selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_div_fixup_f16_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *trapsts) {
  // Wave32 masks OMOD from the guest MODE before running each half.
  return run_wave64<16, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                          uint32_t *trapsts) {
  return rdna_fixup<16, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                              rj_arith_v_div_fixup_f16_w64_numeric);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *fp_status) {
  return run_cdna<16, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *fp_status) {
  return run_wave64<16, true, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c, uint32_t *fp_status) {
  return run_cdna<16, false>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *fp_status) {
  return run_cdna<32, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *fp_status) {
  return run_wave64<32, true, true>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c, uint32_t *fp_status) {
  return run_cdna<32, false>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status) {
  return run_cdna<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *fp_status) {
  return run_wave64<64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

// Repair provisional quotients using the inherited CDNA policy.
int rj_internal_arith_v_div_fixup_f64_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *fp_status) {
  return run_cdna<64, false>(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

// The inherited legacy and ordinary CDNA half FIXUP paths use identical arithmetic.
int rj_internal_arith_v_div_fixup_legacy_f16_w32(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *trapsts) {
  return rj_internal_arith_v_div_fixup_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                      c, trapsts);
}

// The inherited legacy and ordinary CDNA half FIXUP paths use identical arithmetic.
int rj_internal_arith_v_div_fixup_legacy_f16_w64(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *trapsts) {
  return rj_internal_arith_v_div_fixup_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                      c, trapsts);
}

namespace {

template <int Width, bool AllowOmod2 = true>
int run_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
               uint32_t *trapsts) {
  const uint64_t semantics = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  const uint64_t omod = mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
  const bool suppress_trapsts =
      !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ||
      (mode & (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK)) != 0;
  uint64_t resolved = flags;
  if (int error = rocjitsu::arith::validate_semantics(resolved)) {
    return error;
  }
  if constexpr (Width == 16) {
    if (int error = validate_controls<16, true>(resolved, uint32_t(mode))) {
      return error;
    }
    if (!rocjitsu::arith::valid_dpp(mode)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  } else {
    if (mode >> 32) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (int error = validate_controls<Width, true>(resolved, uint32_t(mode))) {
      return error;
    }
  }
  const uint64_t round = flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  const bool active_omod = omod && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
                           !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  const bool captured_omod2 = AllowOmod2 && omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 && !(mode >> 32) &&
                              !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP);
  const bool captured_active_omod =
      captured_omod2 && !(Width == 16 && (flags & RJ_INTERNAL_ARITH_FP16_OVFL)) &&
      (!round || (round == RJ_INTERNAL_ARITH_FP_ROUND_ZERO &&
                  (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)));
  if (active_omod) {
    if (captured_active_omod) {
      // MI350X flushes a subnormal quotient to +0.0 before doubling under active mul:2
      // (div_cvt_micro F16 lane 269, F32 lane 128, and F64 lane 94 at m050_noieee_d1_rne).
      return run<Width, true, false, true>(rocjitsu::arith::without_fp_status(resolved), exec_mask,
                                           uint32_t(mode), d, a, b, c, nullptr);
    }
    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
    uint64_t omod_flags = flags;
    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
      omod_flags = (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
      resolved = omod_flags;
    }
    if constexpr (Width == 16) {
      if (mode >> 32) {
        // Use the plain numeric RDNA3 path; its public wrapper adds RDNA mode-3 status.
        return rj_arith_v_div_fixup_f16_w32_numeric(
            omod_flags, exec_mask, mode, rocjitsu::arith::vgpr_operand<1>(d),
            rocjitsu::arith::vgpr_operand<1>(a), rocjitsu::arith::vgpr_operand<1>(b),
            rocjitsu::arith::vgpr_operand<1>(c), trapsts);
      }
      return rj_internal_arith_v_div_fixup_f16_w32_gfx942(
          omod_flags, exec_mask, mode, rocjitsu::arith::vgpr_operand<1>(d),
          rocjitsu::arith::vgpr_operand<1>(a), rocjitsu::arith::vgpr_operand<1>(b),
          rocjitsu::arith::vgpr_operand<1>(c), trapsts);
    }
    return run<Width, true, false, true>(resolved, exec_mask, uint32_t(mode), d, a, b, c, nullptr);
  }
  // Reject DPP and uncaptured OMOD combinations in explicit mode 3; encoded CLAMP and qualified
  // OMOD_2 suppress TRAPSTS on MI350X.
  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
    if ((mode >> 32) || (omod && !captured_omod2)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    if (suppress_trapsts) {
      resolved = rocjitsu::arith::without_fp_status(resolved);
    }
  }
  mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
  if constexpr (Width == 16) {
    if (mode >> 32) {
      return rocjitsu::arith::execute_dpp(
          resolved, exec_mask, mode, a && exec_mask ? a[0] : nullptr,
          [&](uint32_t selected, const uint32_t *source) {
            return run<16, true, false, true>(resolved, selected, uint32_t(mode), d, &source, b, c,
                                              nullptr);
          });
    }
  }
  return run<Width, true, false, true>(resolved, exec_mask, uint32_t(mode), d, a, b, c,
                                       suppress_trapsts ? nullptr : trapsts);
}

template <int Width, bool AllowOmod2 = true>
int run_gfx950_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                      const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                      uint32_t *trapsts) {
  if (int error = run_gfx950<Width, AllowOmod2>(flags, 0, mode, nullptr, nullptr, nullptr, nullptr,
                                                trapsts)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags) &&
                      (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                      !(mode & (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK));
  if (report && !trapsts) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  uint32_t exceptions = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_mode = mode;
    if constexpr (Width == 16) {
      if (mode & RJ_INTERNAL_ARITH_DPP16) {
        uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
        half_mode = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                    (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
      }
    }
    uint32_t *dest[Width == 64 ? 2 : 1];
    const uint32_t *av[Width == 64 ? 2 : 1], *bv[Width == 64 ? 2 : 1], *cv[Width == 64 ? 2 : 1];
    for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
      dest[reg] = d[reg] + half * 32;
      av[reg] = a[reg] + half * 32;
      bv[reg] = b[reg] + half * 32;
      cv[reg] = c[reg] + half * 32;
    }
    if (int error =
            run_gfx950<Width, AllowOmod2>(flags, uint32_t(exec_mask >> (half * 32)), half_mode,
                                          dest, av, bv, cv, report ? &exceptions : nullptr)) {
      return error;
    }
  }
  if (report) {
    *trapsts |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

int rj_internal_arith_v_div_fixup_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *trapsts) {
  return run_gfx950<16>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *trapsts) {
  return run_gfx950_wave64<16>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_legacy_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        const uint32_t *c, uint32_t *trapsts) {
  return run_gfx950<16, false>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_legacy_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        const uint32_t *c, uint32_t *trapsts) {
  return run_gfx950_wave64<16, false>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *trapsts) {
  return run_gfx950<32>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c, uint32_t *trapsts) {
  return run_gfx950_wave64<32>(flags, exec_mask, instruction_flags, &d, &a, &b, &c, trapsts);
}

int rj_internal_arith_v_div_fixup_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts) {
  return run_gfx950<64>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_div_fixup_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c, uint32_t *trapsts) {
  return run_gfx950_wave64<64>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_div_fixup_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *fp_status) {
  if (instruction_flags >> 32 && !rocjitsu::arith::uses_inherited_gfx10_numeric(flags)) {
    return rj_arith_v_div_fixup_f16_w32_numeric(flags, exec_mask, instruction_flags, d, a, b, c,
                                                fp_status);
  }
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fixup_f16_w32_gfx942
                           : rj_internal_arith_v_div_fixup_f16_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

int rj_internal_arith_v_div_fixup_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *fp_status) {
  if (instruction_flags >> 32 && !rocjitsu::arith::uses_inherited_gfx10_numeric(flags)) {
    return rj_arith_v_div_fixup_f16_w64_numeric(flags, exec_mask, instruction_flags, d, a, b, c,
                                                fp_status);
  }
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fixup_f16_w64_gfx942
                           : rj_internal_arith_v_div_fixup_f16_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

int rj_internal_arith_v_div_fixup_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fixup_f32_w32_gfx942
                           : rj_internal_arith_v_div_fixup_f32_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

int rj_internal_arith_v_div_fixup_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c, uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fixup_f32_w64_gfx942
                           : rj_internal_arith_v_div_fixup_f32_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

int rj_internal_arith_v_div_fixup_f64_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fixup_f64_w32_gfx942
                           : rj_internal_arith_v_div_fixup_f64_w32;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}

int rj_internal_arith_v_div_fixup_f64_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c, uint32_t *fp_status) {
  const auto execute = rocjitsu::arith::uses_inherited_gfx10_numeric(flags)
                           ? rj_internal_arith_v_div_fixup_f64_w64_gfx942
                           : rj_internal_arith_v_div_fixup_f64_w64;
  return execute(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
}
