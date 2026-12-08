// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Numerical results still use the shared guest scalar/SIMD arithmetic models.

#include "common/alu.h"
#include "common/validation.h"
#include "fp/fma_scalar.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
using namespace rocjitsu::arith;

// Call the existing ADD/MUL numerical model for the requested wave batch.
template <bool Multiply, int Width>
int numeric(uint64_t flags, uint64_t exec_mask, uint64_t modifiers, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b) {
  if constexpr (Width == 32) {
    return (Multiply ? rj_arith_v_mul_f32_w32 : rj_arith_v_add_f32_w32)(
        flags, uint32_t(exec_mask), modifiers, d, a, b, nullptr);
  } else {
    return (Multiply ? rj_arith_v_mul_f32_w64 : rj_arith_v_add_f32_w64)(flags, exec_mask, modifiers,
                                                                        d, a, b, nullptr);
  }
}

// Classify one inherited IEEE operation, then apply the guest output-flush rule.
template <bool Multiply>
int run32(uint64_t flags, uint32_t exec_mask, uint64_t modifiers, uint32_t *const *d,
          const uint32_t *const *a, const uint32_t *const *b, uint32_t *trapsts,
          uint32_t &write_mask) {
  write_mask = 0;
  if (modifiers >> 32) {
    return execute_dpp(flags, exec_mask, modifiers, a,
                       [&](uint32_t exec_mask, const uint32_t *const *source) {
                         return run32<Multiply>(flags, exec_mask, uint32_t(modifiers), d, source, b,
                                                trapsts, write_mask);
                       });
  }
  const int error = numeric<Multiply, 32>(flags, exec_mask, modifiers, d, a, b);
  if (!error) {
    write_mask = exec_mask;
  }
  return error;
}

// Stage both Wave64 halves before publishing aliased results and accumulated causes.
template <bool Multiply>
int run64(uint64_t flags, uint64_t exec_mask, uint64_t modifiers, uint32_t *const *d,
          const uint32_t *const *a, const uint32_t *const *b, uint32_t *) {
  return numeric<Multiply, 64>(flags, exec_mask, modifiers, d, a, b);
}
} // namespace

int rj_arith_v_add_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<false>(flags, exec_mask, instruction_flags, d, a, b, trapsts, write_mask);
}

int rj_arith_v_add_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *trapsts) {
  return run64<false>(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

int rj_arith_v_mul_f32_w32_gfx908(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<true>(flags, exec_mask, instruction_flags, d, a, b, trapsts, write_mask);
}

int rj_arith_v_mul_f32_w64_gfx908(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *trapsts) {
  return run64<true>(flags, exec_mask, instruction_flags, d, a, b, trapsts);
}
