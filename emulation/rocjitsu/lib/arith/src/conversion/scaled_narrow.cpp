// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx950 scaled FP4/FP8/BF8 narrowing. Shares inherited OCP rounding with unscaled
// conversions while retaining SCALEF32 scale, partial-destination, and TRAPSTS rules.

#include "conversion/scaled_narrow.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "common/vgpr.h"
#include "common/wave_alignment.h"
#include "conversion/scaled_narrow_impl.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"
#include <stdint.h>

namespace {
using namespace rocjitsu::arith;
using Source = ScaledNarrowSource;
using Destination = ScaledNarrowDestination;

// Decode one input element before scaling. Single stochastic conversions read
// only the low half of FP16/BF16 sources.
template <Source Format> float decode(uint32_t raw, bool flush_input) {
  if constexpr (Format == Source::F16) {
    uint16_t h = uint16_t(raw);
    return f16_to_float(flush_input && (h & 0x7c00U) == 0 ? uint16_t(h & 0x8000U) : h);
  } else if constexpr (Format == Source::Bf16) {
    uint32_t b = uint32_t(uint16_t(raw)) << 16;
    return as_float(flush_input && (b & 0x7f800000U) == 0 ? (b & 0x80000000U) : b);
  } else {
    return as_float(flush_input && (raw & 0x7f800000U) == 0 ? (raw & 0x80000000U) : raw);
  }
}

template <Source Format> uint32_t input_cause(uint32_t raw, bool flush_input) {
  if constexpr (Format == Source::F32) {
    uint32_t exp = (raw >> 23) & 0xffU, frac = raw & 0x7fffffU;
    if (exp == 0xffU && frac != 0U && !(frac & 0x400000U)) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
    if (!flush_input && exp == 0U && frac != 0U) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
    }
    return 0;
  } else if constexpr (Format == Source::F16) {
    uint16_t h = uint16_t(raw);
    uint32_t exp = (h >> 10) & 0x1fU, frac = h & 0x3ffU;
    if (exp == 0x1fU && frac != 0U && !(frac & 0x200U)) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
    if (!flush_input && exp == 0U && frac != 0U) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
    }
    return 0;
  } else {
    uint16_t h = uint16_t(raw);
    uint32_t exp = (h >> 7) & 0xffU, frac = h & 0x7fU;
    if (exp == 0xffU && frac != 0U && !(frac & 0x40U)) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
    if (!flush_input && exp == 0U && frac != 0U) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
    }
    return 0;
  }
}

// Scale then narrow active lanes. Scale exponent 255 emits NaN (FP8/BF8) or
// signed max finite (FP4); every other exponent divides by 2^(exponent-127).
template <int Lanes, Source Src, Destination Dst, bool Stochastic>
int convert(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *d,
            VgprSource<(Dst == Destination::Fp4 && Stochastic && Src == Source::F32) ? 64 : 32> a,
            const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  constexpr bool fp4 = Dst == Destination::Fp4;
  constexpr bool status_raising = Src != Source::Bf16 || (fp4 && Stochastic);
  constexpr uint64_t known =
      Stochastic || fp4 ? RJ_INTERNAL_ARITH_CVT_BYTE_3 : RJ_INTERNAL_ARITH_ALU_HIGH_D;
  constexpr uint64_t guest_flags =
      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
      (!fp4 && Src != Source::Bf16 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  if (int error = validate(flags, mode & ~known, guest_flags)) {
    return error;
  }
  if constexpr (status_raising) {
    if (missing_fp_status(flags, exec_mask, trapsts)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  // Packed FP32 uses A/B data and C scale; packed FP16/BF16 uses both A halves
  // and B scale. Stochastic forms always use A data, B seed and C scale.
  const uint32_t *scale = Stochastic || Src == Source::F32 ? c : b;
  int shift = Stochastic || fp4                     ? 8 * int((mode >> 16) & 3)
              : mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16
                                                    : 0;
  const uint32_t *low_a = vgpr_word(a, 0);
  [[maybe_unused]] const uint32_t *upper_a = nullptr;
  if constexpr (fp4 && Stochastic && Src == Source::F32) {
    upper_a = a[1];
  }
  const bool flush_input = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
  uint32_t causes = 0;
  if constexpr (status_raising) {
    // MI350X Wave 4A & Wave 5: FP8/BF8 narrowing latches INVALID (0x01) and
    // INPUT_DENORM (0x02) when DX10_CLAMP is clear, whereas FP4 narrowing
    // latches them unconditionally across DX10_CLAMP, including on lanes whose
    // scale exponent is 255. Accumulate before direct SIMD stores.
    if (reports_fp_status(flags) && (fp4 || (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
      for (uint64_t active = exec_mask; active; active &= active - 1) {
        int lane = __builtin_ctzll(active);
        causes |= input_cause<Src>(low_a[lane], flush_input);
        if constexpr (!Stochastic || fp4) {
          uint32_t upper;
          if constexpr (Src == Source::F32) {
            if constexpr (Stochastic) {
              upper = a[1][lane];
            } else {
              upper = b[lane];
            }
          } else {
            upper = low_a[lane] >> 16;
          }
          causes |= input_cause<Src>(upper, flush_input);
        }
      }
    }
  }
  [[maybe_unused]] const auto level =
      wave_cpu_level(flags, !Stochastic || Src != Source::Bf16 || Dst != Destination::Fp8 ||
                                (exec_mask & (exec_mask - 1)));
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    scaled_narrow_x86_64_v4<Dst, Stochastic>(
        Lanes, exec_mask, Src, flags & RJ_INTERNAL_ARITH_FP16_OVFL,
        flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, shift, d, low_a, b, scale, upper_a);
    if constexpr (status_raising) {
      if (reports_fp_status(flags)) {
        *trapsts |= causes;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    scaled_narrow_x86_64_v3<Dst, Stochastic>(
        Lanes, exec_mask, Src, flags & RJ_INTERNAL_ARITH_FP16_OVFL,
        flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, shift, d, low_a, b, scale, upper_a);
    if constexpr (status_raising) {
      if (reports_fp_status(flags)) {
        *trapsts |= causes;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  constexpr uint32_t sig_mask = scaled_sig_mask(Src);
  uint32_t selected = (Stochastic || fp4 ? 0xffU : 0xffffU) << shift;
  uint32_t result[Lanes];
  for (int lane = 0; lane < Lanes; ++lane) {
    if (!((exec_mask >> lane) & 1)) {
      continue;
    }
    result[lane] = d[lane];
    uint32_t exponent = (scale[lane] >> 23) & 255;
    // The reciprocal power of two is exactly representable, including 2^-127
    // at exponent 254. Exponent 255 substitutes a signed NaN into the encoder.
    float inverse_scale = as_float(exponent == 255   ? 0x3f800000U
                                   : exponent == 254 ? 0x00400000U
                                                     : (254 - exponent) << 23);
    auto scale_elem = [&](uint32_t raw_elem) {
      float decoded = decode<Src>(raw_elem, flush_input);
      if (exponent == 255) {
        return (as_bits(decoded) & 0x80000000U) | 0x7fc00000U;
      }
      return as_bits(decoded * inverse_scale);
    };
    uint32_t seed = Stochastic ? b[lane] : 0;
    uint32_t value = scaled_narrow_encode<Dst, Stochastic, true>(
        scale_elem(low_a[lane]), seed, flags & RJ_INTERNAL_ARITH_FP16_OVFL, sig_mask);
    if constexpr (!Stochastic || fp4) {
      uint32_t upper;
      if constexpr (Src == Source::F32) {
        if constexpr (Stochastic) {
          upper = a[1][lane];
        } else {
          upper = b[lane];
        }
      } else {
        upper = low_a[lane] >> 16;
      }
      uint32_t next_seed = Stochastic ? narrow_next_seed(seed) : 0;
      value |= scaled_narrow_encode<Dst, Stochastic, true>(
                   scale_elem(upper), next_seed, flags & RJ_INTERNAL_ARITH_FP16_OVFL, sig_mask)
               << (fp4 ? 4 : 8);
    }
    result[lane] = (result[lane] & ~selected) | (value << shift);
  }
  // Delay writes until all source and scale values are consumed, permitting
  // aliases with any operand and retaining inactive lanes.
  for (int lane = 0; lane < Lanes; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[lane] = result[lane];
    }
  }
  if constexpr (status_raising) {
    if (reports_fp_status(flags)) {
      *trapsts |= causes;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Scale F32 and narrow to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Fp8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale F32 and narrow to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Fp8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale F32 and narrow to FP8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Fp8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F32 and narrow to FP8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Fp8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F32 and narrow to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Bf8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale F32 and narrow to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Bf8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale F32 and narrow to BF8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Bf8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F32 and narrow to BF8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Bf8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F16 and narrow to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Fp8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, nullptr, trapsts);
}

// Scale F16 and narrow to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp8_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Fp8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, nullptr, trapsts);
}

// Scale F16 and narrow to FP8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Fp8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F16 and narrow to FP8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_fp8_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Fp8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F16 and narrow to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Bf8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, nullptr, trapsts);
}

// Scale F16 and narrow to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_bf8_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Bf8, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, nullptr, trapsts);
}

// Scale F16 and narrow to BF8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Bf8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale F16 and narrow to BF8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_bf8_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Bf8, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale BF16 and narrow to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp8_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Fp8, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr, nullptr);
}

// Scale BF16 and narrow to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp8_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<64, Source::Bf16, Destination::Fp8, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr, nullptr);
}

// Scale BF16 and narrow to FP8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_fp8_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b,
                                                            const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Fp8, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, nullptr);
}

// Scale BF16 and narrow to FP8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_fp8_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b,
                                                            const uint32_t *c) {
  return convert<64, Source::Bf16, Destination::Fp8, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, nullptr);
}

// Scale BF16 and narrow to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_bf8_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Bf8, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr, nullptr);
}

// Scale BF16 and narrow to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_bf8_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<64, Source::Bf16, Destination::Bf8, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr, nullptr);
}

// Scale BF16 and narrow to BF8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_bf8_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b,
                                                            const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Bf8, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, nullptr);
}

// Scale BF16 and narrow to BF8 with seeded stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_bf8_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b,
                                                            const uint32_t *c) {
  return convert<64, Source::Bf16, Destination::Bf8, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, nullptr);
}

// Scale and pack two F32 inputs into E2M1 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Fp4, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and pack two F32 inputs into E2M1 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Fp4, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and pack two F32 inputs into E2M1 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *d, const uint32_t *const *a,
                                                              const uint32_t *b, const uint32_t *c,
                                                              uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Fp4, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale and pack two F32 inputs into E2M1 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *d, const uint32_t *const *a,
                                                              const uint32_t *b, const uint32_t *c,
                                                              uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Fp4, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale and pack two F16 inputs into E2M1 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Fp4, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, nullptr, trapsts);
}

// Scale and pack two F16 inputs into E2M1 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp4_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                           uint64_t instruction_flags, uint32_t *d,
                                                           const uint32_t *a, const uint32_t *b,
                                                           uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Fp4, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, nullptr, trapsts);
}

// Scale and pack two F16 inputs into E2M1 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *d, const uint32_t *a,
                                                              const uint32_t *b, const uint32_t *c,
                                                              uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Fp4, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale and pack two F16 inputs into E2M1 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *d, const uint32_t *a,
                                                              const uint32_t *b, const uint32_t *c,
                                                              uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Fp4, true>(flags, exec_mask, instruction_flags, d, a,
                                                          b, c, trapsts);
}

// Scale and pack two BF16 inputs into E2M1 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp4_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Fp4, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr, nullptr);
}

// Scale and pack two BF16 inputs into E2M1 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk_fp4_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                            uint64_t instruction_flags, uint32_t *d,
                                                            const uint32_t *a, const uint32_t *b) {
  return convert<64, Source::Bf16, Destination::Fp4, false>(flags, exec_mask, instruction_flags, d,
                                                            a, b, nullptr, nullptr);
}

// Scale and pack two BF16 inputs into E2M1 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                               uint64_t instruction_flags,
                                                               uint32_t *d, const uint32_t *a,
                                                               const uint32_t *b, const uint32_t *c,
                                                               uint32_t *trapsts) {
  return convert<32, Source::Bf16, Destination::Fp4, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and pack two BF16 inputs into E2M1 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk_fp4_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                               uint64_t instruction_flags,
                                                               uint32_t *d, const uint32_t *a,
                                                               const uint32_t *b, const uint32_t *c,
                                                               uint32_t *trapsts) {
  return convert<64, Source::Bf16, Destination::Fp4, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}
