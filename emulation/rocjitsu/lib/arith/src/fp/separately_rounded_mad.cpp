// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Older CDNA/RDNA FP32 MAD: round and flush the product before adding C.
// Reuses the existing scalar/AVX2/AVX-512 FMA arithmetic for both steps.

#include "common/alu.h"
#include "common/validation.h"
#include "fp/fma.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Evaluate scalar/default or directed fallback arithmetic. Inputs may alias D;
// both rounded stages finish before masked publication. Requires validated flags.
template <bool Legacy, typename Mask>
[[gnu::noinline]] int fallback(uint64_t flags, Mask exec_mask, uint32_t output_modifiers,
                               uint32_t *const *d, const uint32_t *const *a,
                               const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;
  constexpr int lanes = int(sizeof(Mask) * 8);
  uint32_t input[3][lanes], product[lanes], extra[lanes], result[lanes];
  const uint32_t *sources[] = {a[0], b[0], c[0]};
  for (int lane = 0; lane < lanes; ++lane) {
    for (int operand = 0; operand < 3; ++operand) {
      input[operand][lane] =
          alu_input_bits(sources[operand][lane], uint32_t(output_modifiers >> operand),
                         RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    }
    if constexpr (Legacy) {
      if (!(input[0][lane] & 0x7fffffffU) || !(input[1][lane] & 0x7fffffffU)) {
        input[0][lane] = 0;
        input[1][lane] = 0x3f800000U;
      }
    }
    // A zero addend with the product's sign makes FMA implement multiplication,
    // including negative zero, without fusing the subsequent addition of C.
    extra[lane] = (input[0][lane] ^ input[1][lane]) & 0x80000000U;
  }
  if ((flags & (RJ_INTERNAL_CPU_LEVEL_MASK | RJ_INTERNAL_ARITH_FP_ROUND_MASK)) ==
      RJ_INTERNAL_CPU_BASELINE) {
    // This is the original scalar MAD arithmetic, under the contracted default
    // host rounding. Volatile keeps the product separate from the following add.
    for (int lane = 0; lane < lanes; ++lane) {
      volatile float rounded_product = as_float(input[0][lane]) * as_float(input[1][lane]);
      const uint32_t p =
          alu_input_bits(as_bits(rounded_product), 0, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
      result[lane] = alu_input_bits(as_bits(as_float(p) + as_float(input[2][lane])), 0,
                                    RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    }
  } else {
    const uint64_t numeric_flags =
        (flags & ~(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_SEMANTICS_MASK |
                   RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) |
        (is_exact(flags) ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                         : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) |
        RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
    for (int offset = 0; offset < lanes; offset += 32) {
      uint32_t *p = product + offset;
      const uint32_t *x = input[0] + offset, *y = input[1] + offset, *z = extra + offset;
      const int error = rj_internal_arith_v_fma_f32_w32_gfx12(numeric_flags, 0xffffffffU, 0, &p, &x,
                                                              &y, &z, nullptr);
      if (error) {
        return error;
      }
    }
    // Flush only after FMA has packed the guest-rounded result: a tiny exact
    // product can round upward to minimum normal and must then survive.
    for (auto &value : product) {
      value = alu_input_bits(value, 0, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    }
    for (auto &one : extra) {
      one = 0x3f800000U;
    }
    for (int offset = 0; offset < lanes; offset += 32) {
      uint32_t *out = result + offset;
      const uint32_t *p = product + offset, *one = extra + offset, *z = input[2] + offset;
      const int error = rj_internal_arith_v_fma_f32_w32_gfx12(numeric_flags, 0xffffffffU, 0, &out,
                                                              &p, &one, &z, nullptr);
      if (error) {
        return error;
      }
    }
  }
  for (auto &value : result) {
    value = alu_input_bits(value, 0, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
  }
  // Both arithmetic steps are already rounded and flushed. Output scaling is
  // separate and follows the original MODE gate and DX10 NaN-clamping policy.
  if (output_modifiers & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP)) {
    for (auto &value : result) {
      value = scale_omod_f32_bits(value, (output_modifiers >> 6) & 3,
                                  unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24));
      if (output_modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP) {
        value = clamp_f32_bits(value, flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
      }
    }
  }
  const uint32_t *out = result;
  const uint64_t move_flags = flags & RJ_INTERNAL_CPU_LEVEL_MASK;
  if constexpr (sizeof(Mask) == 4) {
    return rj_internal_arith_v_mov_b32_w32(move_flags, exec_mask, 0, d, &out);
  } else {
    return rj_internal_arith_v_mov_b32_w64(move_flags, exec_mask, 0, d, &out);
  }
}

// Validate and dispatch MAD, keeping fallback scratch space off the SIMD path.
template <bool Legacy, typename Mask>
int run(uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;

  if (int error = validate(flags, instruction_flags & ~uint64_t(kFma32InstructionFlags),
                           kFmaGuestFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  if (reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  // OMOD eligibility uses guest MODE, before MAD's unconditional internal flushing.
  const uint32_t output_modifiers = uint32_t(rdna3_output_modifiers(flags, instruction_flags));
  [[maybe_unused]] constexpr int lanes = int(sizeof(Mask) * 8);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    for (int offset = 0; offset < lanes; offset += 32) {
      mad_f32_x86_64_v4(Legacy,
                        flags | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                        uint32_t(exec_mask >> offset), output_modifiers, d[0] + offset,
                        a[0] + offset, b[0] + offset, c[0] + offset);
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3) &&
      (!(flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) || !is_exact(flags))) {
    for (int offset = 0; offset < lanes; offset += 32) {
      mad_f32_x86_64_v3(Legacy,
                        flags | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                        uint32_t(exec_mask >> offset), output_modifiers, d[0] + offset,
                        a[0] + offset, b[0] + offset, c[0] + offset);
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  return fallback<Legacy>(flags, exec_mask, output_modifiers, d, a, b, c);
}

// Evaluate gfx1010 (RDNA1) two-step FP32 MAD calibrated against RX 5700 XT captures:
// unconditional input/intermediate/output denormal flush with unbounded-exponent
// tininess, IEEE-gated sNaN pass-through and OMOD, and DX10_CLAMP NaN handling.
// Loose retains the existing approximate path untouched.
template <bool Legacy, typename Mask>
int run_gfx1010(uint64_t flags, Mask exec_mask, uint64_t instruction_flags, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  using namespace rocjitsu::arith;
  if constexpr (!Legacy) {
    // The only routed separately rounded RDNA1 form is VOP2 MAC. DPP routes
    // the unmodified A word, then applies source signs. C is the old destination.
    if (instruction_flags >> 32) {
      const uint32_t allowed = (instruction_flags & RJ_INTERNAL_ARITH_DPP8)
                                   ? 0u
                                   : RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                                         RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B;
      if (uint32_t(instruction_flags) & ~allowed) {
        return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
      }
      // Neither the two rounded stages nor the route publishes a cause, even
      // for a signaling NaN. This instruction does not require status storage.
      flags = without_fp_status(flags);
      return execute_routed_wave(flags, exec_mask, instruction_flags, a, nullptr,
                                 [&](Mask writes, const uint32_t *const *routed) {
                                   return run_gfx1010<false>(
                                       flags, writes, uint32_t(instruction_flags), d, routed, b, c);
                                 });
    }
  }

  if (int error = validate(flags, instruction_flags & ~uint64_t(kFma32InstructionFlags),
                           kFmaGuestFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  // The separately rounded gfx1010 MAD and MAC instructions preserve TRAPSTS.
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!is_exact(flags)) {
    return run<Legacy>(flags, exec_mask, instruction_flags, d, a, b, c);
  }
  constexpr int lanes = int(sizeof(Mask) * 8);
  uint32_t input[3][lanes]{}, product[lanes]{}, extra[lanes]{}, one[lanes]{}, result[lanes]{};
  const uint32_t *sources[] = {a[0], b[0], c[0]};
  const uint32_t src_modifiers = uint32_t(instruction_flags);
  for (int lane = 0; lane < lanes; ++lane) {
    for (int operand = 0; operand < 3; ++operand) {
      input[operand][lane] = alu_input_bits(sources[operand][lane], src_modifiers >> operand,
                                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
    }
    if constexpr (Legacy) {
      if (!(input[0][lane] & 0x7fffffffU) || !(input[1][lane] & 0x7fffffffU)) {
        input[0][lane] = 0;
        input[1][lane] = 0x3f800000U;
      }
    }
    // A zero addend with the product's sign makes FMA implement multiplication,
    // including negative zero, without fusing the subsequent addition of C.
    extra[lane] = (input[0][lane] ^ input[1][lane]) & 0x80000000U;
    one[lane] = 0x3f800000U;
  }
  // Both stages force unbounded-exponent input/output flushing and use the RDNA
  // FMA entry (rdna3=true) so IEEE=0 preserves sNaNs and enables OMOD regardless
  // of the guest MODE FP32 denormal setting.
  const uint64_t step_flags =
      (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const uint64_t output_modifiers =
      instruction_flags & uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP);
  for (int offset = 0; offset < lanes; offset += 32) {
    const uint32_t half_mask = uint32_t(exec_mask >> offset);
    if (!half_mask) {
      continue;
    }
    uint32_t *p = product + offset;
    const uint32_t *x = input[0] + offset, *y = input[1] + offset, *z = extra + offset;
    if (int error =
            rj_internal_arith_v_fma_f32_w32(step_flags, half_mask, 0, &p, &x, &y, &z, nullptr)) {
      return error;
    }
    uint32_t *out = result + offset;
    const uint32_t *p_in = product + offset, *o = one + offset, *c_in = input[2] + offset;
    if (int error = rj_internal_arith_v_fma_f32_w32(step_flags, half_mask, output_modifiers, &out,
                                                    &p_in, &o, &c_in, nullptr)) {
      return error;
    }
  }
  const uint32_t *out = result;
  const uint64_t move_flags = flags & RJ_INTERNAL_CPU_LEVEL_MASK;
  if constexpr (sizeof(Mask) == 4) {
    return rj_internal_arith_v_mov_b32_w32(move_flags, exec_mask, 0, d, &out);
  } else {
    return rj_internal_arith_v_mov_b32_w64(move_flags, exec_mask, 0, d, &out);
  }
}
} // namespace

// Compute separately rounded A*B+C, preserving inactive lanes; FP status is unsupported.
int rj_internal_arith_v_mad_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *) {
  return run<false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Wave64 counterpart, with the same two-rounding and overlap contract.
int rj_internal_arith_v_mad_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    uint32_t *) {
  return run<false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Legacy MAD replaces a product with +0 when either flushed multiplier is zero.
int rj_internal_arith_v_mad_legacy_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *) {
  return run<true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Wave64 counterpart of the legacy zero-product form.
int rj_internal_arith_v_mad_legacy_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c, uint32_t *) {
  return run<true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// gfx1010 (RDNA1) separately rounded FP32 MAD, calibrated against RX 5700 XT captures.
int rj_internal_arith_v_mad_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *) {
  return run_gfx1010<false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Wave64 counterpart of gfx1010 separately rounded FP32 MAD.
int rj_internal_arith_v_mad_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *) {
  return run_gfx1010<false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// gfx1010 (RDNA1) legacy FP32 MAD with zero-product substitution.
int rj_internal_arith_v_mad_legacy_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c, uint32_t *) {
  return run_gfx1010<true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Wave64 counterpart of gfx1010 legacy FP32 MAD.
int rj_internal_arith_v_mad_legacy_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c, uint32_t *) {
  return run_gfx1010<true>(flags, exec_mask, instruction_flags, d, a, b, c);
}
