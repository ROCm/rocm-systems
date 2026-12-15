// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Saturating INT16-to-U8 packing and selection of two FP16 source halfwords.
// Owns public entry points and their validation/dispatch policy.

#include "conversion/pack.h"
#include "common/validation.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

// Classify one V_PACK_B32_F16 lane (sNaN -> INVALID, unflushed denormal -> INPUT_DENORM).
inline uint32_t pack_f16_causes(uint32_t a, uint32_t b, uint64_t flags, uint32_t mode) {
  const uint32_t x = (a >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) & 0x7fffU;
  const uint32_t y = (b >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0)) & 0x7fffU;
  if (x >= 0x7c00U || y >= 0x7c00U) {
    // An infinity or NaN on either input suppresses this lane's INPUT_DENORM.
    const auto snan = [](uint32_t mag) { return mag > 0x7c00U && mag < 0x7e00U; };
    return snan(x) || snan(y) ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0U;
  }
  const bool denorm = (x != 0 && x < 0x400U) || (y != 0 && y < 0x400U);
  return denorm && !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)
             ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM
             : 0U;
}

// Clamp an FP16 encoding to [0,1]. Negative values, including -0, become +0.
inline uint32_t clamp_half(uint32_t value, bool preserve_nan) {
  if ((value & 0x7fffU) > 0x7c00U) {
    return preserve_nan ? value : 0;
  }
  return (value & 0x8000U) ? 0 : value > 0x3c00U ? 0x3c00U : value;
}

// Pack saturated bytes or selected FP16 halves for the selected lanes. Reject invalid controls
// before changing outputs. Only the RDNA half pack (ReportStatus) accepts CLAMP.
template <bool Saturate, bool ReportStatus = false>
int run(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, bool quiet_nan = true,
        bool preserve_half = true, uint32_t *excp_flag_user = nullptr,
        bool clamp_preserves_nan = false) {
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return run<Saturate, ReportStatus>(flags, exec_mask, uint32_t(mode), d, source, b,
                                             quiet_nan, preserve_half, excp_flag_user,
                                             clamp_preserves_nan);
        });
  }
  const uint32_t known = Saturate ? RJ_INTERNAL_ARITH_ALU_HIGH_D | RJ_INTERNAL_ARITH_ALU_CLAMP
                                  : RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
                                        RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                        RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                        (ReportStatus ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0);
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~known,
          Saturate ? 0
                   : RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const uint32_t *bp = nullptr;
  if constexpr (!Saturate) {
    bp = b[0];
  }
  const bool report = ReportStatus && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  if constexpr (ReportStatus && !Saturate) {
    if (report) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          causes |= pack_f16_causes(a[0][lane], bp[lane], flags, uint32_t(mode));
        }
      }
    }
  }
  // The SIMD kernels implement the unclamped half pack.
  [[maybe_unused]] const bool simd = Saturate || !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (simd && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::pack_x86_64_v4<Saturate>(flags, exec_mask, mode, d[0], a[0], bp, quiet_nan,
                                              preserve_half);
    if (report) {
      *excp_flag_user |= causes;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (simd && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::pack_x86_64_v3<Saturate>(flags, exec_mask, mode, d[0], a[0], bp, quiet_nan,
                                              preserve_half);
    if (report) {
      *excp_flag_user |= causes;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t x = a[0][lane];
    if constexpr (Saturate) {
      // Clamp a signed low halfword to the unsigned byte range.
      auto convert = [](uint32_t raw) {
        int32_t value = int32_t(raw) - ((raw & 32768) ? 65536 : 0);
        return uint32_t(rocjitsu::arith::clamp(value, 0, 255));
      };

      // RDNA selects a destination half; older CDNA zero-extends the packed result.
      uint32_t packed = convert(x & 65535) | (convert(x >> 16) << 8);
      unsigned shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
      result[lane] = (preserve_half || (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D))
                         ? (d[0][lane] & ~(65535u << shift)) | (packed << shift)
                         : packed;
    } else {
      x = (x >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) & 65535;
      uint32_t y = (bp[lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0)) & 65535;
      if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        if ((x & 0x7fff) < 0x400) {
          x &= 0x8000;
        }
        if ((y & 0x7fff) < 0x400) {
          y &= 0x8000;
        }
      }
      if (quiet_nan && (x & 32767) > 0x7c00) {
        x |= 0x200;
      }
      if (quiet_nan && (y & 32767) > 0x7c00) {
        y |= 0x200;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
        x &= 32767;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
        y &= 32767;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
        x ^= 32768;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
        y ^= 32768;
      }
      if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        x = clamp_half(x, clamp_preserves_nan);
        y = clamp_half(y, clamp_preserves_nan);
      }
      result[lane] = x | (y << 16);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Pack saturated bytes or selected FP16 halves for Wave64. Reject invalid controls before
// changing outputs.
template <bool Saturate, bool ReportStatus = false>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, bool quiet_nan = true,
               bool preserve_half = true, uint32_t *excp_flag_user = nullptr,
               bool clamp_preserves_nan = false) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = run<Saturate, ReportStatus>(flags, 0, mode, nullptr, nullptr, nullptr, quiet_nan,
                                              preserve_half, excp_flag_user, clamp_preserves_nan)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool report = ReportStatus && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source_a = a[0] + half * 32, *source_b = nullptr;
    if constexpr (!Saturate) {
      source_b = b[0] + half * 32;
    }
    if (int error = run<Saturate, ReportStatus>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &source_a,
            &source_b, quiet_nan, preserve_half, report ? &causes : nullptr, clamp_preserves_nan)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Resolve the reporting policy before DPP filters the original EXEC. The
// pre-GFX12 DX10 control mutes delivery without changing the packed word.
template <bool Gfx12, typename Mask>
int rdna_pack_f16(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a, const uint32_t *const *b, uint32_t *status) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (exec && rocjitsu::arith::reports_fp_status(flags) && !status) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // MODE 0xf0 gfx1100/gfx1201 captures: CLAMP turns halves 0xb800/0x0001 into 0x00010000
  // without INPUT_DENORM. NaNs follow the RDNA FP16 arithmetic CLAMP rule.
  bool clamp_preserves_nan = false;
  if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
    flags = rocjitsu::arith::without_fp_status(flags);
  }
  if constexpr (!Gfx12) {
    clamp_preserves_nan = flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    if (!(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
      flags = rocjitsu::arith::without_fp_status(flags);
    }
    flags &= ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  }
  const bool quiet_nan = Gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  if constexpr (sizeof(Mask) == 4) {
    return run<false, true>(flags, exec, mode, d, a, b, quiet_nan, true, status,
                            clamp_preserves_nan);
  } else {
    return run_wave64<false, true>(flags, exec, mode, d, a, b, quiet_nan, true, status,
                                   clamp_preserves_nan);
  }
}

} // namespace

// Saturate packed INT16 values to unsigned bytes with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_sat_pk_u8_i16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run<true>(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// Pack the selected source halfwords for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pack_b32_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return rdna_pack_f16<true>(flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Saturate packed INT16 values to unsigned bytes with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_sat_pk_u8_i16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<true>(flags, exec_mask, instruction_flags, d, a, nullptr);
}

// Pack the selected source halfwords for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pack_b32_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return rdna_pack_f16<true>(flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Pack the selected source halfwords for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pack_b32_f16_w32(uint64_t flags, uint32_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         uint32_t *trapsts) {
  return rdna_pack_f16<false>(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Pack the selected source halfwords for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_pack_b32_f16_w64(uint64_t flags, uint64_t exec_mask,
                                         uint64_t instruction_flags, uint32_t *const *d,
                                         const uint32_t *const *a, const uint32_t *const *b,
                                         uint32_t *trapsts) {
  return rdna_pack_f16<false>(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Saturate two signed halfwords to bytes. Low-half writes zero-extend; HIGH_D preserves the low
// half.
int rj_internal_arith_v_sat_pk_u8_i16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run<true>(flags, exec_mask, instruction_flags, d, a, nullptr, true, false);
}

// Saturate two signed halfwords to bytes. Low-half writes zero-extend; HIGH_D preserves the low
// half.
int rj_internal_arith_v_sat_pk_u8_i16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<true>(flags, exec_mask, instruction_flags, d, a, nullptr, true, false);
}

namespace {

template <int Lanes, typename Mask>
int run_cdna_pack_b32_f16(uint64_t flags, Mask exec_mask, uint64_t instruction_flags,
                          uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                          uint32_t *trapsts) {
  const bool dx10_clamp_off = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) != 0;
  flags &= ~uint64_t(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto numeric = [](uint64_t f, Mask exec, uint64_t mode, uint32_t *const *dst,
                    const uint32_t *const *x, const uint32_t *const *y) {
    if (int error = rocjitsu::arith::validate(f, 0,
                                              RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                                  RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                  RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      return error;
    }
    if constexpr (Lanes == 32) {
      return run<false>(f, exec, mode, dst, x, y, bool(f & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
    } else {
      return run_wave64<false>(f, exec, mode, dst, x, y, bool(f & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
    }
  };
  if (!rocjitsu::arith::reports_fp_status(flags)) {
    return numeric(flags, exec_mask, instruction_flags, d, a, b);
  }
  const uint64_t numeric_flags = rocjitsu::arith::without_fp_status(flags);
  if (int error = numeric(numeric_flags, 0, instruction_flags, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  uint32_t exceptions = 0;
  if (dx10_clamp_off && exec_mask) {
    for (int lane = 0; lane < Lanes; ++lane) {
      if ((exec_mask >> lane) & 1U) {
        exceptions |= pack_f16_causes(a[0][lane], b[0][lane], flags, uint32_t(instruction_flags));
      }
    }
  }
  if (int error = numeric(numeric_flags, exec_mask, instruction_flags, d, a, b)) {
    return error;
  }
  if (exceptions) {
    *trapsts |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

} // namespace

// gfx942 and gfx950 share the MI300X/MI350X packing and DX10_CLAMP-gated TRAPSTS model.
int rj_internal_arith_v_pack_b32_f16_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return run_cdna_pack_b32_f16<32>(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_internal_arith_v_pack_b32_f16_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return run_cdna_pack_b32_f16<64>(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// gfx950 shares the gfx942 numeric and TRAPSTS model; empirically exact on MI350X.
int rj_internal_arith_v_pack_b32_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return rj_internal_arith_v_pack_b32_f16_w32_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                     trapsts);
}

int rj_internal_arith_v_pack_b32_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return rj_internal_arith_v_pack_b32_f16_w64_gfx942(flags, exec_mask, instruction_flags, d, a, b,
                                                     trapsts);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 packing and status model.
int rj_internal_arith_v_pack_b32_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return rj_internal_arith_v_pack_b32_f16_w32(flags, exec_mask, instruction_flags, d, a, b,
                                              trapsts);
}

int rj_internal_arith_v_pack_b32_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return rj_internal_arith_v_pack_b32_f16_w64(flags, exec_mask, instruction_flags, d, a, b,
                                              trapsts);
}

// gfx1250 shares the gfx12 packing model, including its input flushing and NaN quieting;
// strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_pack_b32_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = rj_internal_arith_v_pack_b32_f16_w32_gfx12(
            rocjitsu::arith::without_fp_status(flags), 0, instruction_flags, nullptr, nullptr,
            nullptr, nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_pack_b32_f16_w32_gfx12(flags, exec_mask, instruction_flags, d, a, b,
                                                    nullptr);
}

// gfx1250 shares the gfx12 packing model, including its input flushing and NaN quieting;
// strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_pack_b32_f16_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    if (int error = rj_internal_arith_v_pack_b32_f16_w64_gfx12(
            rocjitsu::arith::without_fp_status(flags), 0, instruction_flags, nullptr, nullptr,
            nullptr, nullptr)) {
      return error;
    }
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_pack_b32_f16_w64_gfx12(flags, exec_mask, instruction_flags, d, a, b,
                                                    nullptr);
}
