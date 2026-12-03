// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16/BF16 DOT2 with packed 16-bit accumulators and results.
// Owns public entry points and their validation/dispatch policy.
// Exact arithmetic follows rocjitsu gfx11_dot2.h/gfx12_dot.h (#13691).

#include "common/float_encoding.h"
#include "common/simd.h"
#include "common/validation.h"
#include "dot/dot.h"
#include "dot/gfx11_dot2.h"
#include "dot/x86_64/half_dot_exact.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_dot.h"

#include <stdint.h>

namespace {

// Widen one FP16/BF16 encoding and apply its ABS/NEG operand modifiers.
template <bool Bf16> float input(uint16_t bits, uint32_t instruction_flags) {
  if (instruction_flags & RJ_ARITH_ALU_ABS_A) {
    bits &= 0x7fff;
  }
  if (instruction_flags & RJ_ARITH_ALU_NEG_A) {
    bits ^= 0x8000;
  }
  if constexpr (Bf16) {
    if (!(bits & 0x7f80)) {
      bits &= 0x8000;
    }
    return rocjitsu::arith::bf16_to_float(bits);
  } else {
    return rocjitsu::arith::f16_to_float(bits);
  }
}

// Accumulate DOT2 into a 16-bit result for the selected lanes. Reject invalid controls before
// changing outputs.
template <bool Bf16, bool Gfx11>
int dot(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, instruction_flags, a,
        [&](uint32_t exec_mask, const uint32_t *const *source) {
          return dot<Bf16, Gfx11>(flags, exec_mask, uint32_t(instruction_flags), d, source, b, c);
        });
  }

  // Six ABS/NEG bits, plus C and D half selectors.
  if (int error = rocjitsu::arith::validate(
          flags, instruction_flags & ~(63U | RJ_ARITH_ALU_HIGH_C | RJ_ARITH_ALU_HIGH_D),
          RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
              RJ_ARITH_FP_IEEE_MODE)) {
    return error;
  }
  if (exec_mask == 0) {
    return RJ_ARITH_SUCCESS;
  }
  if (rocjitsu::arith::is_exact(flags)) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_V4)) {
      rocjitsu::arith::half_dot_exact_x86_64_v4(Bf16, Gfx11, bool(flags & RJ_ARITH_FP16_OVFL),
                                                exec_mask, uint32_t(instruction_flags), d[0], a[0],
                                                b[0], c[0]);
      return RJ_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_V3)) {
      rocjitsu::arith::half_dot_exact_x86_64_v3(Bf16, Gfx11, bool(flags & RJ_ARITH_FP16_OVFL),
                                                exec_mask, uint32_t(instruction_flags), d[0], a[0],
                                                b[0], c[0]);
      return RJ_ARITH_SUCCESS;
    }
#endif
    const int c_shift = instruction_flags & RJ_ARITH_ALU_HIGH_C ? 16 : 0;
    const int d_shift = instruction_flags & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
    const auto modify = [](uint16_t bits, uint32_t controls) {
      if (controls & RJ_ARITH_ALU_ABS_A) {
        bits &= 0x7fff;
      }
      if (controls & RJ_ARITH_ALU_NEG_A) {
        bits ^= 0x8000;
      }
      return bits;
    };
    uint16_t result[32];
    for (int lane = 0; lane < 32; ++lane) {
      uint16_t av[2], bv[2];
      for (int half = 0; half < 2; ++half) {
        av[half] = modify(uint16_t(a[0][lane] >> (16 * half)), instruction_flags);
        bv[half] = modify(uint16_t(b[0][lane] >> (16 * half)), instruction_flags >> 1);
      }
      auto acc = modify(uint16_t(c[0][lane] >> c_shift), instruction_flags >> 2);
      auto wide = rocjitsu::arith::packed16::widen<Bf16>(acc);
      if constexpr (Gfx11) {
        result[lane] = uint16_t(rocjitsu::arith::gfx11_dot2_bits<Bf16, true>(
            av[0], bv[0], av[1], bv[1], wide, flags & RJ_ARITH_FP16_OVFL));
      } else {
        result[lane] = uint16_t(rocjitsu::arith::gfx12_dot_bits<Bf16, 2, true>(
            av, bv, wide, flags & RJ_ARITH_FP16_OVFL));
      }
    }
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[0][lane] = (d[0][lane] & ~(0xffffU << d_shift)) | (uint32_t(result[lane]) << d_shift);
      }
    }
    return RJ_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16)
  if constexpr (Bf16) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_ZEN4)) {
      rocjitsu::arith::dot2_bf16_x86_64_v4_bf16<32, true>(exec_mask, uint32_t(instruction_flags),
                                                          d[0], a[0], b[0], c[0]);
      return RJ_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_V4)) {
    rocjitsu::arith::half_dot_x86_64_v4<32, Bf16>(bool(flags & RJ_ARITH_FP16_OVFL), exec_mask,
                                                  instruction_flags, d[0], a[0], b[0], c[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_V3)) {
    rocjitsu::arith::half_dot_x86_64_v3<32, Bf16>(bool(flags & RJ_ARITH_FP16_OVFL), exec_mask,
                                                  instruction_flags, d[0], a[0], b[0], c[0]);
    return RJ_ARITH_SUCCESS;
  }
#endif
  int c_shift = instruction_flags & RJ_ARITH_ALU_HIGH_C ? 16 : 0;
  int d_shift = instruction_flags & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
  uint16_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    float p0 = input<Bf16>(uint16_t(a[0][lane]), instruction_flags) *
               input<Bf16>(uint16_t(b[0][lane]), instruction_flags >> 1);
    float p1 = input<Bf16>(uint16_t(a[0][lane] >> 16), instruction_flags) *
               input<Bf16>(uint16_t(b[0][lane] >> 16), instruction_flags >> 1);
    float accumulator = input<Bf16>(uint16_t(c[0][lane] >> c_shift), instruction_flags >> 2);
    float value = (p0 + p1) + accumulator;
    if constexpr (Bf16) {
      result[lane] = rocjitsu::arith::float_to_bf16(value);
      if (!(result[lane] & 0x7f80)) {
        result[lane] &= 0x8000;
      }
    } else {
      result[lane] = rocjitsu::arith::float_to_f16(value, flags & RJ_ARITH_FP16_OVFL);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = (d[0][lane] & ~(0xffffU << d_shift)) | (uint32_t(result[lane]) << d_shift);
    }
  }
  return RJ_ARITH_SUCCESS;
}

// Accumulate DOT2 into a 16-bit result for Wave64. Reject invalid controls before changing
// outputs.
template <bool Bf16, bool Gfx11>
int dot_wave64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error =
          dot<Bf16, Gfx11>(flags, 0, instruction_flags, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  if (!rocjitsu::arith::is_exact(flags) && !(instruction_flags >> 32)) {
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16)
    if constexpr (Bf16) {
      if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_ZEN4)) {
        rocjitsu::arith::dot2_bf16_x86_64_v4_bf16<64, true>(exec_mask, uint32_t(instruction_flags),
                                                            d[0], a[0], b[0], c[0]);
        return RJ_ARITH_SUCCESS;
      }
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_V4)) {
      rocjitsu::arith::half_dot_x86_64_v4<64, Bf16>(bool(flags & RJ_ARITH_FP16_OVFL), exec_mask,
                                                    uint32_t(instruction_flags), d[0], a[0], b[0],
                                                    c[0]);
      return RJ_ARITH_SUCCESS;
    }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_ARITH_CPU_X86_64_V3)) {
      rocjitsu::arith::half_dot_x86_64_v3<64, Bf16>(bool(flags & RJ_ARITH_FP16_OVFL), exec_mask,
                                                    uint32_t(instruction_flags), d[0], a[0], b[0],
                                                    c[0]);
      return RJ_ARITH_SUCCESS;
    }
#endif
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags =
        rocjitsu::arith::dpp_half_wave_instruction_flags(instruction_flags, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *av = a[0] + half * 32, *bv = b[0] + half * 32, *cv = c[0] + half * 32;
    if (int error = dot<Bf16, Gfx11>(flags, uint32_t(exec_mask >> (half * 32)),
                                     half_instruction_flags, &dest, &av, &bv, &cv)) {
      return error;
    }
  }
  return RJ_ARITH_SUCCESS;
}

} // namespace

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_f16_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c,
                                [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_f16_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c,
                                      [[maybe_unused]] uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot<false, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_bf16_bf16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, const uint32_t *const *c,
                                  [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot<true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_bf16_bf16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c,
                                        [[maybe_unused]] uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot<true, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_f16_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                uint32_t *const *d, const uint32_t *const *a,
                                const uint32_t *const *b, const uint32_t *const *c,
                                [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot_wave64<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_f16_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      const uint32_t *const *c,
                                      [[maybe_unused]] uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot_wave64<false, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_bf16_bf16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, const uint32_t *const *c,
                                  [[maybe_unused]] uint32_t *trapsts) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot_wave64<true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Accumulate two packed products for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_dot2_bf16_bf16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        const uint32_t *const *c,
                                        [[maybe_unused]] uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, RJ_ARITH_SEMANTICS_BIT_EXACT_EMPIRICAL_NO_FP_STATUS);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return dot_wave64<true, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}
