// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Wide scaled narrowing: gfx950 packs 32 FP6/BF6 values; gfx1250 packs 8/16
// FP4/FP8/BF8/FP6/BF6 values, sharing format rounding and register staging. Shares finite
// rounding with FP4 while retaining source interleaving and per-element seeds.

#include "common/exec_mask.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "conversion/scaled_narrow.h"
#include "conversion/scaled_narrow_impl.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"
#include <stdint.h>

namespace {
using namespace rocjitsu::arith;
using Source = ScaledNarrowSource;
using Destination = ScaledNarrowDestination;

// Decode a FP32 value or the low FP16/BF16 half without modifying FP controls.
template <Source Src> float decode(uint32_t raw, bool flush_input) {
  if constexpr (Src == Source::F16) {
    uint16_t h = uint16_t(raw);
    return f16_to_float(flush_input && (h & 0x7c00U) == 0 ? uint16_t(h & 0x8000U) : h);
  } else if constexpr (Src == Source::Bf16) {
    uint32_t b = uint32_t(uint16_t(raw)) << 16;
    return as_float(flush_input && (b & 0x7f800000U) == 0 ? (b & 0x80000000U) : b);
  } else {
    return as_float(flush_input && (raw & 0x7f800000U) == 0 ? (raw & 0x80000000U) : raw);
  }
}

template <Source Src> uint32_t input_cause(uint32_t raw, bool flush_input) {
  if constexpr (Src == Source::F32) {
    uint32_t exp = (raw >> 23) & 0xffU, frac = raw & 0x7fffffU;
    if (exp == 0xffU && frac != 0U && !(frac & 0x400000U)) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    }
    if (!flush_input && exp == 0U && frac != 0U) {
      return RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
    }
    return 0;
  } else if constexpr (Src == Source::F16) {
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
    return 0;
  }
}

// Scale and pack each active lane. gfx950 FP32 RNE interleaves two 16-register
// inputs; stochastic FP32 uses one 32-register input. FP16/BF16 occupy 16 A
// registers. gfx1250 consumes one contiguous source and uses only the scale's
// exponent field. Staging results before stores permits source/destination overlap.
template <int Lanes, Source Src, Destination Dst, bool Stochastic, bool Gfx1250 = false>
int convert(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b, const uint32_t *c,
            uint32_t *trapsts = nullptr) {
  constexpr uint64_t allowed_flags =
      (!Gfx1250 || Src == Source::F32) ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0;
  if (int error = validate(flags, mode, allowed_flags)) {
    return error;
  }
  if (Gfx1250 &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  // MI350X Wave 7 (raw HW_REG_TRAPSTS[8:0]): F32/F16-source wide scaled narrowing latches INVALID
  // (0x01) and INPUT_DENORM (0x02) in TRAPSTS across all 32 elements on active lanes (including
  // scale exponent 255 and unconditionally across DX10_CLAMP), whereas BF16-source PK32/SR_PK32
  // forms never modify TRAPSTS.
  if constexpr (!Gfx1250 && Src != Source::Bf16) {
    if (missing_fp_status(flags, exec_mask, trapsts)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  constexpr int bits = Dst == Destination::Fp4                                ? 4
                       : (Dst == Destination::Fp6 || Dst == Destination::Bf6) ? 6
                                                                              : 8;
  constexpr int elements = Gfx1250 ? (bits == 6 ? 16 : 8) : 32;
  constexpr int words = elements * bits / 32;
  const uint32_t *scale = Stochastic || (!Gfx1250 && Src == Source::F32) ? c : b[0];
  const bool flush_input = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
  uint32_t causes = 0;
  if constexpr (!Gfx1250 && Src != Source::Bf16) {
    if (reports_fp_status(flags)) {
      // Accumulate MI350X TRAPSTS causes before any SIMD/scalar destination stores so
      // aliased A/B/D ranges are inspected intact, including on scale-255 active lanes.
      for (uint64_t active = exec_mask; active; active &= active - 1) {
        int lane = __builtin_ctzll(active);
        for (int element = 0; element < elements; ++element) {
          uint32_t raw;
          if constexpr (Src == Source::F32) {
            if constexpr (Stochastic) {
              raw = a[element][lane];
            } else {
              // Index each array before selecting (GCC 13.3 UBSan workaround).
              raw = element % 2 ? b[element / 2][lane] : a[element / 2][lane];
            }
          } else {
            raw = a[element / 2][lane] >> ((element % 2) * 16);
          }
          causes |= input_cause<Src>(raw, flush_input);
        }
      }
    }
  }
  [[maybe_unused]] auto level = flags & RJ_INTERNAL_CPU_LEVEL_MASK;
#if defined(RJ_ARITH_HAVE_X86_64_V3) || defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!has_more_than_four_lanes(exec_mask)) {
    // AVX2 setup needs more active lanes. AVX-512 can amortize its FP6 encoder
    // on two lanes. Shorter packs benefit when both lanes share a 16-lane chunk.
    bool use_wide = bits == 6;
    if constexpr (Lanes == 32 && Gfx1250 && (bits == 4 || !Stochastic || Src == Source::F16)) {
      use_wide |= !(exec_mask >> 16) || !(exec_mask & 0xffff);
    }
    if (!(exec_mask & (exec_mask - 1)) || !use_wide || level < RJ_INTERNAL_CPU_X86_64_V4) {
      level = RJ_INTERNAL_CPU_BASELINE;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (level >= RJ_INTERNAL_CPU_X86_64_V4) {
    wide_scaled_narrow_x86_64_v4<Dst, Stochastic, Gfx1250>(
        Lanes, exec_mask, Src, d, a, b, scale, flags & RJ_INTERNAL_ARITH_FP16_OVFL,
        flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    if constexpr (!Gfx1250 && Src != Source::Bf16) {
      if (reports_fp_status(flags)) {
        *trapsts |= causes;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (level >= RJ_INTERNAL_CPU_X86_64_V3) {
    wide_scaled_narrow_x86_64_v3<Dst, Stochastic, Gfx1250>(
        Lanes, exec_mask, Src, d, a, b, scale, flags & RJ_INTERNAL_ARITH_FP16_OVFL,
        flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    if constexpr (!Gfx1250 && Src != Source::Bf16) {
      if (reports_fp_status(flags)) {
        *trapsts |= causes;
      }
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  constexpr uint32_t sig_mask = scaled_sig_mask(Src);
  uint32_t result[words][Lanes];
  for (uint64_t active = exec_mask; active; active &= active - 1) {
    int lane = __builtin_ctzll(active);
    uint32_t exponent = (scale[lane] >> 23) & 255;
    float inverse_scale = as_float(exponent == 255   ? 0x3f800000U
                                   : exponent == 254 ? 0x00400000U
                                                     : (254 - exponent) << 23);
    uint32_t seed = Stochastic ? b[0][lane] : 0;
    for (int word = 0; word < words; ++word) {
      result[word][lane] = 0;
    }
    for (int element = 0; element < elements; ++element) {
      uint32_t raw;
      if constexpr (Src == Source::F32) {
        if constexpr (Stochastic || Gfx1250) {
          raw = a[element][lane];
        } else {
          // Index each array before selecting: GCC 13.3 miscompiles indexing
          // a conditional array base here, including under UBSan.
          raw = element % 2 ? b[element / 2][lane] : a[element / 2][lane];
        }
      } else {
        raw = a[element / 2][lane] >> ((element % 2) * 16);
      }
      float decoded = decode<Src>(raw, flush_input);
      uint32_t scaled =
          exponent == 255
              ? (Gfx1250 ? kE8M0ScaleNaNBits : ((as_bits(decoded) & 0x80000000U) | 0x7fc00000U))
              : as_bits(decoded * inverse_scale);
      uint32_t value = scaled_narrow_encode<Dst, Stochastic, !Gfx1250>(
          scaled, seed, flags & RJ_INTERNAL_ARITH_FP16_OVFL, sig_mask);
      int bit = element * bits, word = bit / 32, shift = bit % 32;
      result[word][lane] |= value << shift;
      if (shift > 32 - bits) {
        result[word + 1][lane] |= value >> (32 - shift);
      }
      if constexpr (Stochastic) {
        seed = narrow_next_seed(seed);
      }
    }
  }
  for (int word = 0; word < words; ++word) {
    for (uint64_t active = exec_mask; active; active &= active - 1) {
      int lane = __builtin_ctzll(active);
      d[word][lane] = result[word][lane];
    }
  }
  if constexpr (!Gfx1250 && Src != Source::Bf16) {
    if (reports_fp_status(flags)) {
      *trapsts |= causes;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Scale and narrow 32 F32 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_2xpk16_fp6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Fp6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and narrow 32 F32 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_2xpk16_fp6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Fp6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and narrow 32 F32 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Fp6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 F32 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Fp6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 F16 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b, uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Fp6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, nullptr, trapsts);
}

// Scale and narrow 32 F16 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b, uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Fp6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, nullptr, trapsts);
}

// Scale and narrow 32 F16 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Fp6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 F16 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Fp6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 BF16 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Fp6, false>(flags, exec_mask, instruction_flags, d,
                                                            a, &b, nullptr);
}

// Scale and narrow 32 BF16 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_fp6_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<64, Source::Bf16, Destination::Fp6, false>(flags, exec_mask, instruction_flags, d,
                                                            a, &b, nullptr);
}

// Scale and narrow 32 BF16 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Fp6, true>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, c);
}

// Scale and narrow 32 BF16 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_fp6_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<64, Source::Bf16, Destination::Fp6, true>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, c);
}

// Scale and narrow 32 F32 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_2xpk16_bf6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Bf6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and narrow 32 F32 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_2xpk16_bf6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Bf6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, b, c, trapsts);
}

// Scale and narrow 32 F32 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f32_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F32, Destination::Bf6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 F32 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f32_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F32, Destination::Bf6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 F16 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b, uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Bf6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, nullptr, trapsts);
}

// Scale and narrow 32 F16 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b, uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Bf6, false>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, nullptr, trapsts);
}

// Scale and narrow 32 F16 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<32, Source::F16, Destination::Bf6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 F16 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_f16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c, uint32_t *trapsts) {
  return convert<64, Source::F16, Destination::Bf6, true>(flags, exec_mask, instruction_flags, d, a,
                                                          &b, c, trapsts);
}

// Scale and narrow 32 BF16 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_bf16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Bf6, false>(flags, exec_mask, instruction_flags, d,
                                                            a, &b, nullptr);
}

// Scale and narrow 32 BF16 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk32_bf6_bf16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<64, Source::Bf16, Destination::Bf6, false>(flags, exec_mask, instruction_flags, d,
                                                            a, &b, nullptr);
}

// Scale and narrow 32 BF16 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_bf16_w32_gfx950(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Bf6, true>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, c);
}

// Scale and narrow 32 BF16 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk32_bf6_bf16_w64_gfx950(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<64, Source::Bf16, Destination::Bf6, true>(flags, exec_mask, instruction_flags, d,
                                                           a, &b, c);
}

// Divide and narrow 16 F32 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk16_fp6_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::F32, Destination::Fp6, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow 16 F32 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk16_fp6_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F32, Destination::Fp6, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow 16 F16 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk16_fp6_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::F16, Destination::Fp6, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow 16 F16 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk16_fp6_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F16, Destination::Fp6, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow 16 BF16 values to FP6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk16_fp6_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                               uint64_t instruction_flags,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Fp6, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow 16 BF16 values to FP6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk16_fp6_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Fp6, true, true>(flags, exec_mask,
                                                                 instruction_flags, d, a, &b, c);
}

// Divide and narrow 16 F32 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk16_bf6_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::F32, Destination::Bf6, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow 16 F32 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk16_bf6_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F32, Destination::Bf6, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow 16 F16 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk16_bf6_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::F16, Destination::Bf6, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow 16 F16 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk16_bf6_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F16, Destination::Bf6, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow 16 BF16 values to BF6 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk16_bf6_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                               uint64_t instruction_flags,
                                                               uint32_t *const *d,
                                                               const uint32_t *const *a,
                                                               const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Bf6, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow 16 BF16 values to BF6 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk16_bf6_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Bf6, true, true>(flags, exec_mask,
                                                                 instruction_flags, d, a, &b, c);
}

// Divide and narrow eight F32 values to FP4 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_fp4_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *d, const uint32_t *const *a,
                                                             const uint32_t *b) {
  return convert<32, Source::F32, Destination::Fp4, false, true>(
      flags, exec_mask, instruction_flags, &d, a, &b, nullptr);
}

// Divide and narrow eight F32 values to FP4 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp4_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F32, Destination::Fp4, true, true>(flags, exec_mask, instruction_flags,
                                                                &d, a, &b, c);
}

// Divide and narrow eight F16 values to FP4 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_fp4_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *d, const uint32_t *const *a,
                                                             const uint32_t *b) {
  return convert<32, Source::F16, Destination::Fp4, false, true>(
      flags, exec_mask, instruction_flags, &d, a, &b, nullptr);
}

// Divide and narrow eight F16 values to FP4 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp4_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F16, Destination::Fp4, true, true>(flags, exec_mask, instruction_flags,
                                                                &d, a, &b, c);
}

// Divide and narrow eight BF16 values to FP4 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_fp4_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *d, const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Fp4, false, true>(
      flags, exec_mask, instruction_flags, &d, a, &b, nullptr);
}

// Divide and narrow eight BF16 values to FP4 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp4_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Fp4, true, true>(flags, exec_mask,
                                                                 instruction_flags, &d, a, &b, c);
}

// Divide and narrow eight F32 values to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_fp8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b) {
  return convert<32, Source::F32, Destination::Fp8, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow eight F32 values to FP8 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp8_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F32, Destination::Fp8, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow eight F16 values to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_fp8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b) {
  return convert<32, Source::F16, Destination::Fp8, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow eight F16 values to FP8 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp8_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F16, Destination::Fp8, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow eight BF16 values to FP8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_fp8_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Fp8, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow eight BF16 values to FP8 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_fp8_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Fp8, true, true>(flags, exec_mask,
                                                                 instruction_flags, d, a, &b, c);
}

// Divide and narrow eight F32 values to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_bf8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b) {
  return convert<32, Source::F32, Destination::Bf8, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow eight F32 values to BF8 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_bf8_f32_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F32, Destination::Bf8, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow eight F16 values to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_bf8_f16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                             uint64_t instruction_flags,
                                                             uint32_t *const *d,
                                                             const uint32_t *const *a,
                                                             const uint32_t *b) {
  return convert<32, Source::F16, Destination::Bf8, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow eight F16 values to BF8 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_bf8_f16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::F16, Destination::Bf8, true, true>(flags, exec_mask, instruction_flags,
                                                                d, a, &b, c);
}

// Divide and narrow eight BF16 values to BF8 with nearest-even rounding.
int rj_internal_arith_v_cvt_scalef32_pk8_bf8_bf16_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                              uint64_t instruction_flags,
                                                              uint32_t *const *d,
                                                              const uint32_t *const *a,
                                                              const uint32_t *b) {
  return convert<32, Source::Bf16, Destination::Bf8, false, true>(
      flags, exec_mask, instruction_flags, d, a, &b, nullptr);
}

// Divide and narrow eight BF16 values to BF8 with stochastic rounding.
int rj_internal_arith_v_cvt_scalef32_sr_pk8_bf8_bf16_w32_gfx1250(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const uint32_t *const *a, const uint32_t *b, const uint32_t *c) {
  return convert<32, Source::Bf16, Destination::Bf8, true, true>(flags, exec_mask,
                                                                 instruction_flags, d, a, &b, c);
}
