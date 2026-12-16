// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Whole-word and selected-halfword moves with EXEC masking.
// Owns public entry points and their validation/dispatch policy.

#include "register/move.h"
#include "common/simd.h"
#include "common/validation.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rj_cpu/rj_cpu.h"

#include <cstring>
#include <stdint.h>

namespace {
// SIMD kernels consume 32 lanes. Skip empty halves without reading their operands.
template <unsigned Lanes, typename Kernel>
void move_chunks(uint64_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a, Kernel kernel) {
  for (unsigned lane = 0; lane < Lanes; lane += 32) {
    if (uint32_t mask = exec_mask >> lane) {
      kernel(mask, mode, d + lane, a + lane);
    }
  }
}

// Move words after DPP routing, validating and selecting a CPU path once per wave.
template <unsigned Lanes>
int move_words(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
               const uint32_t *const *a) {
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A;
  if (int error = rocjitsu::arith::validate(flags, instruction_flags & ~known)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!instruction_flags) {
    if (d[0] == a[0]) {
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
    if (exec_mask == (Lanes == 32 ? UINT32_MAX : UINT64_MAX)) {
      std::memcpy(d[0], a[0], Lanes * sizeof(*d[0]));
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
    // CDNA half-wave swaps lower to one contiguous move per half.
    if constexpr (Lanes == 64) {
      if (exec_mask == UINT32_MAX || exec_mask == (uint64_t{UINT32_MAX} << 32)) {
        const unsigned first = exec_mask == UINT32_MAX ? 0 : 32;
        std::memcpy(d[0] + first, a[0] + first, 32 * sizeof(*d[0]));
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    move_chunks<Lanes>(exec_mask, instruction_flags, d[0], a[0],
                       rocjitsu::arith::move_words_x86_64_v4);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    move_chunks<Lanes>(exec_mask, instruction_flags, d[0], a[0],
                       rocjitsu::arith::move_words_x86_64_v3);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  // ABS precedes NEG; all other bits, including NaN payloads, are preserved.
  uint32_t keep = instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0x7fffffffU : UINT32_MAX;
  uint32_t toggle = instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A ? 0x80000000U : 0;
  for (unsigned lane = 0; lane < Lanes; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = (a[0][lane] & keep) ^ toggle;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Copy the selected source value for selected lanes.
// Return errors before changing outputs.
int rj_internal_arith_v_mov_b32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                        [&](uint32_t exec_mask, const uint32_t *const *source) {
                                          return rj_internal_arith_v_mov_b32_w32(
                                              flags, exec_mask, uint32_t(instruction_flags), d,
                                              source);
                                        });
  }
  return move_words<32>(flags, exec_mask, instruction_flags, d, a);
}

// Copy the selected source value for selected lanes.
// Return errors before changing outputs.
int rj_internal_arith_v_mov_b16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                        [&](uint32_t exec_mask, const uint32_t *const *source) {
                                          return rj_internal_arith_v_mov_b16_w32(
                                              flags, exec_mask, uint32_t(instruction_flags), d,
                                              source);
                                        });
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D |
                         RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
  if (int error = rocjitsu::arith::validate(flags, instruction_flags & ~known)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::move_half_x86_64_v4(exec_mask, instruction_flags, d[0], a[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::move_half_x86_64_v3(exec_mask, instruction_flags, d[0], a[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  unsigned sa = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
  unsigned sd = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t value = (a[0][lane] >> sa) & 65535;
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      value &= 32767;
    }
    if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      value ^= 32768;
    }

    // MOV modifies the sign bit but does not perform FP arithmetic. Hardware
    // ignores OMOD and CLAMP, including for subnormals and signaling NaNs.
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = (d[0][lane] & ~(65535U << sd)) | (value << sd);
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

namespace {
// Accepted DPP controls never cross a 16-lane row, so each 32-lane half can
// reuse the existing implementation. Whole-VGPR aliasing cannot couple halves.
template <bool Half>
int move_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                const uint32_t *const *a) {
  constexpr auto move = Half ? rj_internal_arith_v_mov_b16_w32 : rj_internal_arith_v_mov_b32_w32;

  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = move(flags, 0, mode, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    const uint64_t half_instruction_flags =
        rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *destination = d[0] + half * 32;
    const uint32_t *source = a[0] + half * 32;

    // Validation above covers both calls: only valid row-enable bits differ.
    int error = move(flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags,
                     &destination, &source);
    if (error) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Copy the selected source value for selected lanes.
// Return errors before changing outputs.
int rj_internal_arith_v_mov_b32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a) {
  if (!(instruction_flags >> 32)) {
    return move_words<64>(flags, exec_mask, instruction_flags, d, a);
  }
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return move_wave64<false>(flags, exec_mask, instruction_flags, d, a);
}

// Copy the selected source value for selected lanes.
// Return errors before changing outputs.
int rj_internal_arith_v_mov_b16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return move_wave64<true>(flags, exec_mask, instruction_flags, d, a);
}
