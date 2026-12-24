// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx950 single/pair scaled widening from FP4/FP8/BF8. Shares scale decoding,
// destination packing, validation, and MI350X mode-3 TRAPSTS reporting.

#include "conversion/scaled_widen.h"
#include "common/exec_mask.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "conversion/scaled_widen_impl.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
using namespace rocjitsu::arith;
using Source = ScaledSource;
using Destination = ScaledDestination;

// Decode one OCP narrow value, canonicalizing FP8/BF8 NaNs to -qNaN on gfx950.
template <Source Format> float decode(uint32_t code) {
  if constexpr (Format == Source::Fp4) {
    constexpr float magnitude[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return as_float(as_bits(magnitude[code & 7]) | ((code & 8) << 28));
  } else {
    constexpr bool bf8 = Format == Source::Bf8;
    uint32_t mag = code & 0x7fU;
    if (bf8 ? mag > 0x7cU : mag == 0x7fU) {
      return as_float(0xffc00000U);
    }
    return fp8_to_float<bf8>(uint8_t(code));
  }
}

// Widen the active lanes, retaining unselected destination bits. Validate all
// controls before touching operands, including for an empty EXEC mask.
template <int Lanes, Source Src, Destination Dst, bool Packed>
int convert(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *a, const uint32_t *b, uint32_t *trapsts) {
  constexpr uint64_t selectors =
      Packed && Src != Source::Fp4 ? RJ_INTERNAL_ARITH_ALU_HIGH_A : RJ_INTERNAL_ARITH_CVT_BYTE_3;
  constexpr uint64_t modifiers =
      selectors | (!Packed && Dst == Destination::F16 ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0);
  if (int error = validate(flags, mode & ~modifiers, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
    return error;
  }
  if constexpr (Dst != Destination::Bf16) {
    if (missing_fp_status(flags, exec_mask, trapsts)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool flush_output = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) != 0;
  int shift = Packed && Src != Source::Fp4 ? (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)
                                           : 8 * int((mode >> 16) & 3);
  uint32_t causes = 0;
  if constexpr (Dst != Destination::Bf16) {
    if (reports_fp_status(flags)) {
      // Accumulate MI350X TRAPSTS causes before any direct destination stores so
      // operands that overlap D are inspected intact across SIMD and scalar paths.
      for (uint64_t active = exec_mask; active; active &= active - 1) {
        int lane = __builtin_ctzll(active);
        uint32_t exponent = (b[lane] >> 23) & 255;
        if (exponent == 255) {
          continue;
        }
        float scale = as_float(exponent ? exponent << 23 : 0x00400000U);
        uint32_t raw = a[lane] >> shift;
        for (int element = 0; element < (Packed ? 2 : 1); ++element) {
          float decoded = decode<Src>(raw >> (element * (Src == Source::Fp4 ? 4 : 8)));
          uint32_t dec_mag = as_bits(decoded) & 0x7fffffffU;
          if (dec_mag == 0U || dec_mag >= 0x7f800000U) {
            continue;
          }
          float prod = decoded * scale;
          uint32_t encoded = encode_scaled_widen<Dst>(prod, false, flush_output);
          if constexpr (Dst == Destination::F32) {
            if ((encoded & 0x7fffffffU) == 0x7f800000U) {
              causes |= RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
            } else if ((encoded & 0x7fffffffU) == 0U) {
              causes |= RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
            }
          } else {
            if ((encoded & 0x7fffU) == 0x7c00U) {
              causes |= RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
            } else if ((encoded & 0x7c00U) == 0U && f16_to_float(uint16_t(encoded)) != prod) {
              causes |= RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
            }
          }
        }
      }
    }
  }
  [[maybe_unused]] const int destination_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  [[maybe_unused]] const bool use_simd = Dst == Destination::F16
                                             ? (exec_mask & (exec_mask - 1)) != 0
                                             : rocjitsu::arith::has_more_than_four_lanes(exec_mask);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (use_simd && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    scaled_widen_x86_64_v4(Lanes, exec_mask, Src, Dst, Packed, false, flush_output, shift,
                           destination_shift, d, a, b);
    if constexpr (Dst != Destination::Bf16) {
      if (reports_fp_status(flags)) {
        *trapsts |= causes;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (use_simd && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    scaled_widen_x86_64_v3(Lanes, exec_mask, Src, Dst, Packed, false, flush_output, shift,
                           destination_shift, d, a, b);
    if constexpr (Dst != Destination::Bf16) {
      if (reports_fp_status(flags)) {
        *trapsts |= causes;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  constexpr int words = Packed && Dst == Destination::F32 ? 2 : 1;
  uint32_t result[words][Lanes];
  // Stage the entire result before stores so either input may overlap either
  // destination word, including when both destination pointers are identical.
  for (uint64_t active = exec_mask; active; active &= active - 1) {
    int lane = __builtin_ctzll(active);
    uint32_t raw = a[lane] >> shift;
    uint32_t exponent = (b[lane] >> 23) & 255;
    // Exponent zero denotes 2^-127, not FP32 zero. Multiplication by the
    // exact power of two has the inherited double-then-FP32 model's one rounding.
    float scale = as_float(exponent ? exponent << 23 : 0x00400000U);
    uint32_t values[Packed ? 2 : 1];
    for (int element = 0; element < (Packed ? 2 : 1); ++element) {
      if (exponent == 255) {
        values[element] = Dst == Destination::F32   ? 0xffc00000U
                          : Dst == Destination::F16 ? 0xfe00U
                                                    : 0xffc0U;
      } else {
        values[element] = encode_scaled_widen<Dst>(
            decode<Src>(raw >> (element * (Src == Source::Fp4 ? 4 : 8))) * scale, false,
            flush_output);
      }
    }
    result[0][lane] = values[0];
    if constexpr (Packed) {
      if constexpr (Dst == Destination::F32) {
        result[1][lane] = values[1];
      } else {
        result[0][lane] |= values[1] << 16;
      }
    } else if constexpr (Dst == Destination::F16) {
      result[0][lane] =
          (d[0][lane] & ~(0xffffU << destination_shift)) | (values[0] << destination_shift);
    }
  }
  for (int word = 0; word < words; ++word) {
    for (uint64_t active = exec_mask; active; active &= active - 1) {
      int lane = __builtin_ctzll(active);
      d[word][lane] = result[word][lane];
    }
  }
  if constexpr (Dst != Destination::Bf16) {
    if (reports_fp_status(flags)) {
      *trapsts |= causes;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Scale and widen FP8 to F32, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b, uint32_t *trapsts) {
  return convert<32, Source::Fp8, Destination::F32, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, trapsts);
}

// Scale and widen FP8 to F32, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b, uint32_t *trapsts) {
  return convert<64, Source::Fp8, Destination::F32, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, trapsts);
}

// Scale and widen FP8 to F32, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f32_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<32, Source::Fp8, Destination::F32, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen FP8 to F32, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<64, Source::Fp8, Destination::F32, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen BF8 to F32, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f32_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b, uint32_t *trapsts) {
  return convert<32, Source::Bf8, Destination::F32, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, trapsts);
}

// Scale and widen BF8 to F32, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f32_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b, uint32_t *trapsts) {
  return convert<64, Source::Bf8, Destination::F32, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, trapsts);
}

// Scale and widen BF8 to F32, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f32_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<32, Source::Bf8, Destination::F32, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen BF8 to F32, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f32_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<64, Source::Bf8, Destination::F32, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen FP4 to F32, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp4_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b, uint32_t *trapsts) {
  return convert<32, Source::Fp4, Destination::F32, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, trapsts);
}

// Scale and widen FP4 to F32, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f32_fp4_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags,
                                                           uint32_t *const *d, const uint32_t *a,
                                                           const uint32_t *b, uint32_t *trapsts) {
  return convert<64, Source::Fp4, Destination::F32, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, trapsts);
}

// Scale and widen FP8 to F16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<32, Source::Fp8, Destination::F16, true>(flags, exec_mask, instruction_flags, &d,
                                                          a, b, trapsts);
}

// Scale and widen FP8 to F16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<64, Source::Fp8, Destination::F16, true>(flags, exec_mask, instruction_flags, &d,
                                                          a, b, trapsts);
}

// Scale and widen FP8 to F16, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f16_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<32, Source::Fp8, Destination::F16, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen FP8 to F16, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f16_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<64, Source::Fp8, Destination::F16, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen BF8 to F16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<32, Source::Bf8, Destination::F16, true>(flags, exec_mask, instruction_flags, &d,
                                                          a, b, trapsts);
}

// Scale and widen BF8 to F16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<64, Source::Bf8, Destination::F16, true>(flags, exec_mask, instruction_flags, &d,
                                                          a, b, trapsts);
}

// Scale and widen BF8 to F16, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f16_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<32, Source::Bf8, Destination::F16, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen BF8 to F16, one element per active lane.
int rj_internal_arith_v_cvt_scalef32_f16_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                        uint64_t instruction_flags, uint32_t *d,
                                                        const uint32_t *a, const uint32_t *b,
                                                        uint32_t *trapsts) {
  return convert<64, Source::Bf8, Destination::F16, false>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, trapsts);
}

// Scale and widen FP4 to F16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<32, Source::Fp4, Destination::F16, true>(flags, exec_mask, instruction_flags, &d,
                                                          a, b, trapsts);
}

// Scale and widen FP4 to F16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<64, Source::Fp4, Destination::F16, true>(flags, exec_mask, instruction_flags, &d,
                                                          a, b, trapsts);
}

// Scale and widen FP8 to BF16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<32, Source::Fp8, Destination::Bf16, true>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, nullptr);
}

// Scale and widen FP8 to BF16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<64, Source::Fp8, Destination::Bf16, true>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, nullptr);
}

// Scale and widen BF8 to BF16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_bf16_bf8_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<32, Source::Bf8, Destination::Bf16, true>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, nullptr);
}

// Scale and widen BF8 to BF16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_bf16_bf8_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<64, Source::Bf8, Destination::Bf16, true>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, nullptr);
}

// Scale and widen FP4 to BF16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp4_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<32, Source::Fp4, Destination::Bf16, true>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, nullptr);
}

// Scale and widen FP4 to BF16, two elements per active lane.
int rj_internal_arith_v_cvt_scalef32_pk_bf16_fp4_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<64, Source::Fp4, Destination::Bf16, true>(flags, exec_mask, instruction_flags, &d,
                                                           a, b, nullptr);
}
