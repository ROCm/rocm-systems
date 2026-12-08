// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Numeric work uses the existing scalar/SIMD APIs; status precedes CLAMP.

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

enum class Operation { Add, Sub, Subrev, Mul, Fma };

// Call the inherited numeric model with the requested wave width and controls.
template <Operation Op, int Width>
int numeric(uint64_t flags, uint64_t exec_mask, uint64_t modifiers, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  if constexpr (Width == 32) {
    if constexpr (Op == Operation::Add) {
      return rj_arith_v_add_f32_w32(flags, uint32_t(exec_mask), modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Sub) {
      return rj_arith_v_sub_f32_w32(flags, uint32_t(exec_mask), modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Subrev) {
      return rj_arith_v_subrev_f32_w32(flags, uint32_t(exec_mask), modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Mul) {
      return rj_arith_v_mul_f32_w32(flags, uint32_t(exec_mask), modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Fma) {
      return rj_arith_v_fma_f32_w32(flags, uint32_t(exec_mask), modifiers, d, a, b, c, nullptr);
    }
  } else {
    if constexpr (Op == Operation::Add) {
      return rj_arith_v_add_f32_w64(flags, exec_mask, modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Sub) {
      return rj_arith_v_sub_f32_w64(flags, exec_mask, modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Subrev) {
      return rj_arith_v_subrev_f32_w64(flags, exec_mask, modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Mul) {
      return rj_arith_v_mul_f32_w64(flags, exec_mask, modifiers, d, a, b, nullptr);
    }
    if constexpr (Op == Operation::Fma) {
      return rj_arith_v_fma_f32_w64(flags, exec_mask, modifiers, d, a, b, c, nullptr);
    }
  }
}

template <Operation Op>
int run32(uint64_t flags, uint32_t exec_mask, uint64_t modifiers, uint32_t *const *d,
          const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
          uint32_t *trapsts, uint32_t &write_mask) {
  write_mask = 0;
  if (modifiers >> 32) {
    return execute_dpp(flags, exec_mask, modifiers, a,
                       [&](uint32_t exec_mask, const uint32_t *const *source) {
                         return run32<Op>(flags, exec_mask, uint32_t(modifiers), d, source, b, c,
                                          trapsts, write_mask);
                       });
  }
  const int error = numeric<Op, 32>(flags, exec_mask, modifiers, d, a, b, c);
  if (!error) {
    write_mask = exec_mask;
  }
  return error;
}

// Stage both halves before publishing a Wave64 result or accumulated status.
template <Operation Op>
int run64(uint64_t flags, uint64_t exec_mask, uint64_t modifiers, uint32_t *const *d,
          const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
          uint32_t *) {
  return numeric<Op, 64>(flags, exec_mask, modifiers, d, a, b, c);
}
} // namespace

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_add_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<Operation::Add>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts,
                               write_mask);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_add_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run64<Operation::Add>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_sub_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<Operation::Sub>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts,
                               write_mask);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_sub_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run64<Operation::Sub>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_subrev_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<Operation::Subrev>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts,
                                  write_mask);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_subrev_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask,
                                      uint64_t instruction_flags, uint32_t *const *d,
                                      const uint32_t *const *a, const uint32_t *const *b,
                                      uint32_t *trapsts) {
  return run64<Operation::Subrev>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_mul_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts,
                               write_mask);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_mul_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *trapsts) {
  return run64<Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_fma_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, const uint32_t *const *c,
                                   uint32_t *trapsts) {
  uint32_t write_mask = 0;
  return run32<Operation::Fma>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts,
                               write_mask);
}

// Evaluate inherited gfx1150 arithmetic.
int rj_arith_v_fma_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, const uint32_t *const *c,
                                   uint32_t *trapsts) {
  return run64<Operation::Fma>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}
