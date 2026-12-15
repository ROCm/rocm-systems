// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx10 LDS-coefficient interpolation. Memory access belongs to the caller;
// numeric preparation, guest rounding and output modifiers belong here.
#include "graphics/interp_gfx10.h"
#include "common/alu.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "fp/fma_exceptions.h"
#include "fp/mixed_fma.h"
#include "graphics/rounding.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#include "rj_cpu/rj_cpu.h"

namespace {
using namespace rocjitsu::arith;
enum class Stage { Mov, P1, P2, P1LL, P1LV, P2Half };

inline uint32_t flush_f32_bits(uint32_t bits) {
  return (bits & 0x7f800000u) == 0 ? (bits & 0x80000000u) : bits;
}

// RDNA1 (gfx1010) V_INTERP_P1_F32 / V_INTERP_P2_F32 exact scalar model:
// unconditionally flush subnormal inputs, rounded product, and rounded sum
// regardless of MODE.FP_DENORM, honoring MODE.FP_ROUND and MODE.IEEE.
inline uint32_t unfused_mad_f32_gfx1010(uint32_t a, uint32_t b, uint32_t c, unsigned rounding,
                                        bool ieee_mode) {
  a = flush_f32_bits(a);
  b = flush_f32_bits(b);
  c = flush_f32_bits(c);
  const uint32_t a_abs = a & 0x7fffffffu, b_abs = b & 0x7fffffffu, c_abs = c & 0x7fffffffu;
  if ((a_abs == 0 && b_abs == 0x7f800000u) || (b_abs == 0 && a_abs == 0x7f800000u)) {
    return 0xffc00000u;
  }
  const uint32_t inputs[] = {a, b, c};
  for (const uint32_t bits : inputs) {
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
      return bits | (ieee_mode ? 0x00400000u : 0u);
    }
  }
  uint32_t product;
  const uint32_t psign = (a ^ b) & 0x80000000u;
  if (a_abs == 0x7f800000u || b_abs == 0x7f800000u) {
    product = psign | 0x7f800000u;
  } else if (a_abs == 0 || b_abs == 0) {
    product = psign;
  } else {
    // RX 5700 XT judges product tininess after 24-bit rounding with an
    // unbounded exponent, before an IEEE subnormal result could round up.
    const double exact_product = double(as_float(a)) * double(as_float(b));
    product = flush_f32_bits(
        graphics_rounding::narrow_f32_bits(double_bits(exact_product), true, rounding));
  }
  const uint32_t p_abs = product & 0x7fffffffu;
  if (p_abs == 0x7f800000u || c_abs == 0x7f800000u) {
    if (p_abs == 0x7f800000u && c_abs == 0x7f800000u && ((product ^ c) & 0x80000000u)) {
      return 0xffc00000u;
    }
    return p_abs == 0x7f800000u ? product : c;
  }
  if (p_abs == 0 && c_abs == 0) {
    if ((product & 0x80000000u) && (c & 0x80000000u)) {
      return 0x80000000u;
    }
    return ((product ^ c) & 0x80000000u) && rounding == 2u ? 0x80000000u : 0u;
  }
  const graphics_rounding::ExactF64Sum sum =
      graphics_rounding::add_exact(double(as_float(product)), double(as_float(c)));
  if (sum.value == 0.0 && sum.error == 0.0) {
    return rounding == 2u ? 0x80000000u : 0u;
  }
  return flush_f32_bits(graphics_rounding::narrow_f32_bits(
      double_bits(graphics_rounding::round_to_odd(sum)), false, rounding));
}

// Merge the scalar FMA causes of the active lanes.
template <int Lanes>
uint32_t fused_interp_causes(uint64_t flags, ExecMask<Lanes> exec, uint32_t mode, const uint32_t *a,
                             const uint32_t *b, const uint32_t *c) {
  uint32_t causes = 0;
  while (exec) {
    const unsigned lane = unsigned(__builtin_ctzll(uint64_t(exec)));
    exec &= exec - 1;
    causes |= fma_exceptions_f32(a[lane], b[lane], c[lane], flags, mode);
  }
  return causes;
}

// Evaluate a staged wave, preserving inactive lanes and arbitrary operand overlap.
// Gfx1010 FP32 P1/P2 accept mode 3 with unchanged status. Gfx1030 FP32 P1/P2 classify the
// fused arithmetic before output scaling and merge causes across active lanes. Other qualified
// entries reject mode 3; unqualified entries remain loose-only.
template <Stage Op, int Lanes, bool Qualified, bool Unfused = false>
int interpolate(uint64_t flags, ExecMask<Lanes> exec_mask, uint64_t mode, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                uint32_t *status = nullptr) {
  constexpr bool fused_fp32 = Qualified && !Unfused && (Op == Stage::P1 || Op == Stage::P2);
  bool loose = false;
  if constexpr (Qualified) {
    if (int error = validate_semantics(flags)) {
      return error;
    }
    loose = !is_exact(flags);
  } else {
    loose = true;
    if (int error = loose_only(flags, false)) {
      return error;
    }
  }
  constexpr bool half = Op == Stage::P1LL || Op == Stage::P1LV || Op == Stage::P2Half;
  constexpr bool half_c = Op == Stage::P1LL || Op == Stage::P1LV;
  constexpr bool half_out = Op == Stage::P2Half;
  constexpr uint64_t fp = kFmaGuestFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                          RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK;
  constexpr uint64_t known =
      RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_B |
      RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK |
      (half ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0) | (half_out ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0);
  if (int error = validate(flags, mode & ~known, fp)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK) ==
      RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  // Only P1LV and P2_F16 have an explicit source-2 arithmetic operand.
  // Other stages accept but ignore its otherwise unused modifier fields.
  if constexpr (Op != Stage::P1LV && Op != Stage::P2Half) {
    mode &= ~(RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_ABS_C);
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  unsigned causes = 0;
  if constexpr (fused_fp32) {
    if (reports_fp_status(flags)) {
      if (!status) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      if ((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
          !(mode & (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK))) {
        causes = fused_interp_causes<Lanes>(flags, exec_mask, uint32_t(mode), a[0], b[0], c[0]);
      }
    }
  }
  const uint32_t mixed_mode =
      (uint32_t(mode) & ~(RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_HIGH_D)) |
      (half ? RJ_INTERNAL_ARITH_MIX_F16_A : 0) | (half_c ? RJ_INTERNAL_ARITH_MIX_F16_C : 0) |
      (half_c && (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0);
  // Qualified P2_F16 shares mixed FMA's exact NaN priority (A > B > C) and
  // FP16 output denormal flush threshold verified on gfx1010 and gfx1030.
  if constexpr (half_out && Qualified) {
    if (!loose) {
      if constexpr (Lanes == 32) {
        auto call = (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? rj_internal_arith_v_fma_mixhi_f16_w32
                                                          : rj_internal_arith_v_fma_mixlo_f16_w32;
        return call(flags, exec_mask, mixed_mode, d, a, b, c, nullptr);
      } else {
        auto call = (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? rj_internal_arith_v_fma_mixhi_f16_w64
                                                          : rj_internal_arith_v_fma_mixlo_f16_w64;
        return call(flags, exec_mask, mixed_mode, d, a, b, c, nullptr);
      }
    }
  }
  alignas(64) uint32_t result[Lanes]{};
  const auto half_input = [&](uint32_t bits, bool high) {
    auto value = uint16_t(bits >> (high ? 16 : 0));
    const auto policy = flags & RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK;
    const bool flush = policy ? policy == RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16
                              : bool(flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    if (flush && !(value & 0x7c00)) {
      value &= 0x8000;
    }
    return as_bits(f16_to_float(value));
  };
  const unsigned rounding = unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24);
  // Loose P2_F16 retains the inherited post-narrowing output flush.
  uint64_t arithmetic_flags = without_fp_status(flags);
  if constexpr (half_out) {
    arithmetic_flags &= ~RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  bool prepared = false;
  ExecMask<Lanes> repair = 0;
  if constexpr (Op != Stage::Mov) {
    // Share native nearest-even FMA; directed guest rounding retains the imported model.
    const bool native = loose && !(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (!prepared && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      for (int base = 0; base < Lanes; base += 32) {
        if (native) {
          mixed_fma_loose_x86_64_v4(half_out ? MixedFma::Low : MixedFma::Float, true,
                                    arithmetic_flags, uint32_t(exec_mask >> base),
                                    half_out ? mixed_mode
                                             : mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP,
                                    result + base, a[0] + base, b[0] + base, c[0] + base);
        } else if constexpr (Unfused) {
          if (!loose) {
            repair |= ExecMask<Lanes>(interp_gfx1010_unfused_x86_64_v4(
                          arithmetic_flags, uint32_t(exec_mask >> base), uint32_t(mode),
                          result + base, a[0] + base, b[0] + base, c[0] + base))
                      << base;
          } else {
            mixed_fma_exact_x86_64_v4(MixedFma::Float, true, arithmetic_flags,
                                      uint32_t(exec_mask >> base),
                                      mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP, result + base,
                                      a[0] + base, b[0] + base, c[0] + base);
          }
        } else {
          mixed_fma_exact_x86_64_v4(half_out ? MixedFma::Low : MixedFma::Float, true,
                                    arithmetic_flags, uint32_t(exec_mask >> base),
                                    half_out ? mixed_mode
                                             : mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP,
                                    result + base, a[0] + base, b[0] + base, c[0] + base);
        }
      }
      prepared = true;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (!prepared && cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      for (int base = 0; base < Lanes; base += 32) {
        if (native) {
          if constexpr (half_out) {
            mixed_fma_half_x86_64_v3(false, arithmetic_flags, uint32_t(exec_mask >> base),
                                     mixed_mode, result + base, a[0] + base, b[0] + base,
                                     c[0] + base);
          } else {
            mixed_fma_float_guest_x86_64_v3(arithmetic_flags, uint32_t(exec_mask >> base),
                                            mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP,
                                            result + base, a[0] + base, b[0] + base, c[0] + base);
          }
        } else if constexpr (Unfused) {
          if (!loose) {
            repair |= ExecMask<Lanes>(interp_gfx1010_unfused_x86_64_v3(
                          arithmetic_flags, uint32_t(exec_mask >> base), uint32_t(mode),
                          result + base, a[0] + base, b[0] + base, c[0] + base))
                      << base;
          } else if (rounding) {
            repair |= ExecMask<Lanes>(interp_gfx10_directed_x86_64_v3(
                          arithmetic_flags, uint32_t(exec_mask >> base), mixed_mode, result + base,
                          a[0] + base, b[0] + base, c[0] + base))
                      << base;
          } else {
            mixed_fma_float_exact_x86_64_v3(true, arithmetic_flags, uint32_t(exec_mask >> base),
                                            mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP,
                                            result + base, a[0] + base, b[0] + base, c[0] + base);
          }
        } else if constexpr (half_out) {
          mixed_fma_half_guest_x86_64_v3(false, arithmetic_flags, uint32_t(exec_mask >> base),
                                         mixed_mode, result + base, a[0] + base, b[0] + base,
                                         c[0] + base);
        } else if (rounding) {
          repair |= ExecMask<Lanes>(interp_gfx10_directed_x86_64_v3(
                        arithmetic_flags, uint32_t(exec_mask >> base), mixed_mode, result + base,
                        a[0] + base, b[0] + base, c[0] + base))
                    << base;
        } else {
          mixed_fma_float_exact_x86_64_v3(true, arithmetic_flags, uint32_t(exec_mask >> base),
                                          mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP, result + base,
                                          a[0] + base, b[0] + base, c[0] + base);
        }
      }
      prepared = true;
    }
#endif
    if (!prepared && native) {
      auto call =
          half_out ? rj_internal_arith_v_fma_mixlo_f16_w32 : rj_internal_arith_v_fma_mix_f32_w32;
      for (int base = 0; base < Lanes; base += 32) {
        uint32_t *output = result + base;
        const uint32_t *x = a[0] + base, *y = b[0] + base, *z = c[0] + base;
        if (int error = call(arithmetic_flags, uint32_t(exec_mask >> base),
                             half_out ? mixed_mode : mixed_mode & ~RJ_INTERNAL_ARITH_ALU_CLAMP,
                             &output, &x, &y, &z, nullptr)) {
          return error;
        }
      }
      prepared = true;
    }
  }
  for (int lane = 0; lane < Lanes; ++lane) {
    if (!((exec_mask >> lane) & 1)) {
      continue;
    }
    bool computed = prepared && !((repair >> lane) & 1);
    if constexpr (half_out) {
      // The inherited nonfinite FP64 FMA may select NaN payloads differently
      // across compilers. Share that baseline policy, rather than the mixed-FMA
      // backend's separately qualified NaN ordering, for these lanes only.
      const uint32_t coefficient =
          (a[0][lane] >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) & 0x7fff;
      computed &= loose || (coefficient < 0x7c00 && (b[0][lane] & 0x7fffffff) < 0x7f800000 &&
                            (c[0][lane] & 0x7fffffff) < 0x7f800000);
    }
    const uint32_t x = !computed && half
                           ? half_input(a[0][lane], mode & RJ_INTERNAL_ARITH_ALU_HIGH_A)
                       : !computed ? a[0][lane]
                                   : 0;
    uint32_t value = x;
    if constexpr (Op != Stage::Mov) {
      const uint32_t y = !computed ? alu_input_bits(b[0][lane], mode >> 1) : 0;
      const uint32_t z =
          !computed
              ? alu_input_bits(half_c ? half_input(c[0][lane], mode & RJ_INTERNAL_ARITH_ALU_HIGH_A)
                                      : c[0][lane],
                               mode >> 2)
              : 0;
      if (computed) {
        value = result[lane];
      } else if constexpr (half_out) {
        const auto input = [&](uint32_t bits) { return as_float(alu_input_bits(bits, 0, flags)); };
        value = graphics_rounding::fma_f32_to_f16_nearest_environment(
            as_float(x), input(y), input(z), rounding, mode & RJ_INTERNAL_ARITH_ALU_CLAMP,
            flags & RJ_INTERNAL_ARITH_FP16_OVFL, !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF));
      } else if constexpr (Unfused) {
        if (!loose) {
          value =
              unfused_mad_f32_gfx1010(x, y, z, rounding, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
        } else {
          unsigned denorm = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS ? 0 : 1) |
                            (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS ? 0 : 2);
          value =
              as_bits(graphics_rounding::fma_f32(as_float(x), as_float(y), as_float(z), rounding,
                                                 denorm, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
        }
      } else {
        unsigned denorm = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS ? 0 : 1) |
                          (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS ? 0 : 2);
        value = as_bits(graphics_rounding::fma_f32(as_float(x), as_float(y), as_float(z), rounding,
                                                   denorm, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE));
      }
    }
    if constexpr (half_out) {
      if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && !(value & 0x7c00)) {
        value &= 0x8000;
      }
      unsigned shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
      value = (d[0][lane] & ~(0xffffU << shift)) | ((value & 0xffff) << shift);
    } else if constexpr (Op != Stage::Mov) {
      // gfx1010 interpolation always flushes its arithmetic stages. Hardware
      // enables OMOD with IEEE=0 even when MODE requests preserved output denormals.
      const uint64_t output_flags =
          Unfused ? flags | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : flags;
      value = scale_omod_f32_bits(
          value, unsigned((rdna3_output_modifiers(output_flags, mode) >> 6) & 3), rounding);
      if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        value = clamp_f32_bits(value, flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
      }
    }
    result[lane] = value;
  }
  for (int lane = 0; lane < Lanes; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  if constexpr (fused_fp32) {
    if (causes) {
      *status |= causes;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Evaluate gfx10 INTERP_MOV_F32 for the selected lanes.
int rj_internal_arith_v_interp_mov_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return interpolate<Stage::Mov, 32, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx10 INTERP_MOV_F32 for the selected lanes.
int rj_internal_arith_v_interp_mov_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *const *d,
                                                 const uint32_t *const *a, const uint32_t *const *b,
                                                 const uint32_t *const *c) {
  return interpolate<Stage::Mov, 64, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate unqualified gfx10 INTERP_P1_F32 for the selected lanes.
int rj_internal_arith_v_interp_p1_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c) {
  return interpolate<Stage::P1, 32, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate unqualified gfx10 INTERP_P1_F32 for the selected lanes.
int rj_internal_arith_v_interp_p1_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c) {
  return interpolate<Stage::P1, 64, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate unqualified gfx10 INTERP_P2_F32 for the selected lanes.
int rj_internal_arith_v_interp_p2_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c) {
  return interpolate<Stage::P2, 32, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate unqualified gfx10 INTERP_P2_F32 for the selected lanes.
int rj_internal_arith_v_interp_p2_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c) {
  return interpolate<Stage::P2, 64, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx1010 unfused flush-always INTERP_P1_F32 for the selected lanes.
int rj_internal_arith_v_interp_p1_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P1, 32, true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx1010 unfused flush-always INTERP_P1_F32 for the selected lanes.
int rj_internal_arith_v_interp_p1_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P1, 64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx1010 unfused flush-always INTERP_P2_F32 for the selected lanes.
int rj_internal_arith_v_interp_p2_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P2, 32, true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx1010 unfused flush-always INTERP_P2_F32 for the selected lanes.
int rj_internal_arith_v_interp_p2_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P2, 64, true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx1030 fused INTERP_P1_F32 for the selected lanes.
int rj_internal_arith_v_interp_p1_f32_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *status) {
  return interpolate<Stage::P1, 32, true>(flags, exec_mask, instruction_flags, d, a, b, c, status);
}

// Evaluate gfx1030 fused INTERP_P1_F32 for the selected lanes.
int rj_internal_arith_v_interp_p1_f32_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *status) {
  return interpolate<Stage::P1, 64, true>(flags, exec_mask, instruction_flags, d, a, b, c, status);
}

// Evaluate gfx1030 fused INTERP_P2_F32 for the selected lanes.
int rj_internal_arith_v_interp_p2_f32_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *status) {
  return interpolate<Stage::P2, 32, true>(flags, exec_mask, instruction_flags, d, a, b, c, status);
}

// Evaluate gfx1030 fused INTERP_P2_F32 for the selected lanes.
int rj_internal_arith_v_interp_p2_f32_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c, uint32_t *status) {
  return interpolate<Stage::P2, 64, true>(flags, exec_mask, instruction_flags, d, a, b, c, status);
}

// Evaluate gfx10 INTERP_P1LL_F16 for the selected lanes.
int rj_internal_arith_v_interp_p1ll_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P1LL, 32, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx10 INTERP_P1LL_F16 for the selected lanes.
int rj_internal_arith_v_interp_p1ll_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P1LL, 64, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx10 INTERP_P1LV_F16 for the selected lanes.
int rj_internal_arith_v_interp_p1lv_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P1LV, 32, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx10 INTERP_P1LV_F16 for the selected lanes.
int rj_internal_arith_v_interp_p1lv_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  return interpolate<Stage::P1LV, 64, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx10 INTERP_P2_F16 for the selected lanes.
int rj_internal_arith_v_interp_p2_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c) {
  return interpolate<Stage::P2Half, 32, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx10 INTERP_P2_F16 for the selected lanes.
int rj_internal_arith_v_interp_p2_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                const uint32_t *const *c) {
  return interpolate<Stage::P2Half, 64, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}
