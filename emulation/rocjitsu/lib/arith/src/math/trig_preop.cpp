// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Division of 2/pi into exponent-selected pieces for trigonometric range reduction.
// Owns public entry points and their validation/dispatch policy.

// RDNA1–4 captures select a 1184-bit table and flush its subnormal values before OMOD.

#include "math/trig_preop.h"
#include "common/validation.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
template <unsigned ValidBits>
constexpr rocjitsu::arith::TrigPreopTable<2 * (ValidBits + 1)> make_table() {
  constexpr uint32_t chunks[] = {
      0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C, 0x439041, 0xFE5163,
      0xABDEBB, 0xC561B7, 0x246E3A, 0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129,
      0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C, 0x7026B4, 0x5F7E41, 0x3991D6, 0x398353, 0x39F49C,
      0x845F8B, 0xBDF928, 0x3B1FF8, 0x97FFDE, 0x05980F, 0xEF2F11, 0x8B5A0A, 0x6D1F6D, 0x367ECF,
      0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5, 0xF17B3D, 0x0739F7, 0x8A5292,
      0xEA6BFB, 0x5FB11F, 0x8D5D08, 0x560330, 0x46FC7B, 0x6BABF0};
  rocjitsu::arith::TrigPreopTable<2 * (ValidBits + 1)> table{};
  for (int bank = 0; bank < 2; ++bank) {
    for (unsigned shift = 0; shift < ValidBits; ++shift) {
      uint64_t significand = 0;
      for (unsigned bit = shift; bit < shift + 53; ++bit) {
        significand =
            (significand << 1) | (bit < ValidBits ? (chunks[bit / 24] >> (23 - bit % 24)) & 1 : 0);
      }
      if (!significand) {
        continue;
      }
      int scale = -53 - int(shift) + 128 * int(bank);
      unsigned leading = 0;
      for (uint64_t v = significand; v > 1; v >>= 1) {
        ++leading;
      }
      int exponent = int(leading) + scale;
      uint64_t value = 0;
      if (exponent < -1022) {
        int adjustment = scale + 1074;
        value = adjustment >= 0    ? significand << adjustment
                : adjustment > -64 ? significand >> -adjustment
                                   : 0;
      } else {
        value = (uint64_t(exponent + 1023) << 52) |
                ((significand << (52 - leading)) & 0xfffffffffffffULL);
      }
      table.values[bank * (ValidBits + 1) + shift] = value;
    }
  }
  return table;
}
} // namespace

namespace rocjitsu::arith {
constexpr TrigPreopTable<2370> trig_preop_table = make_table<1184>();
constexpr TrigPreopTable<2370> trig_preop_table_rdna4 = make_table<1184>();
} // namespace rocjitsu::arith

namespace {
// Select an exponent-dependent piece of 2/pi for the selected lanes. Reject invalid controls
// before changing outputs.
template <bool Rdna3>
int run(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *b, [[maybe_unused]] uint32_t *excp_flag_user) {
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (mode >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                         RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_OMOD_4 |
                         RJ_INTERNAL_ARITH_ALU_CLAMP;
  if constexpr (Rdna3) {
    if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
        (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
      mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK);
    }
  }
  if (int error = rocjitsu::arith::validate(flags, mode & ~known,
                                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::trig_preop_x86_64_v4<Rdna3>(
        exec_mask, mode, flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, d, a[1], b);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::trig_preop_x86_64_v3<Rdna3>(
        exec_mask, mode, flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, d, a[1], b);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  constexpr int valid_bits = 1184;
  const uint64_t *table = Rdna3 ? rocjitsu::arith::trig_preop_table.values
                                : rocjitsu::arith::trig_preop_table_rdna4.values;
  uint64_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    int exponent = (a[1][lane] >> 20) & 2047;
    int shift = 53 * int(b[lane] & 31) + (exponent > 1077 ? exponent - 1077 : 0);
    uint64_t value = table[(exponent >= 1968 ? valid_bits + 1 : 0) +
                           rocjitsu::arith::minimum(shift, valid_bits)];
    unsigned omod = (mode >> 6) & 3;
    if (omod) {
      // gfx1100 and gfx1201 both flush a subnormal table value before scaling.
      if (!(value >> 52)) {
        value = 0;
      } else {
        value += uint64_t(int64_t(omod == 3 ? -1 : int(omod)) * (INT64_C(1) << 52));
        if (!(value >> 52)) {
          value = 0;
        }
      }
    }
    if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && !(value >> 52)) {
      value = 0;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
      value = rocjitsu::arith::minimum<uint64_t>(value, 0x3ff0000000000000ULL);
    }
    result[lane] = value;
  }
  for (int reg = 0; reg < 2; ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      if ((exec_mask >> lane) & 1) {
        d[reg][lane] = uint32_t(result[lane] >> (32 * reg));
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Select an exponent-dependent piece of 2/pi for Wave64. Reject invalid controls before
// changing outputs.
template <bool Rdna3>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *b,
               [[maybe_unused]] uint32_t *excp_flag_user) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = run<Rdna3>(flags, 0, mode, nullptr, nullptr, nullptr, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest[] = {d[0] + half * 32, d[1] + half * 32};

    // Only A's high word supplies the exponent; B is a single selector VGPR.
    const uint32_t *source[] = {nullptr, a[1] + half * 32}, *selector = b + half * 32;
    if (int error = run<Rdna3>(flags, uint32_t(exec_mask >> (half * 32)), mode, dest, source,
                               selector, excp_flag_user)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Extract the selected 2/pi component for argument reduction for selected lanes.
// RDNA table extraction preserves the incoming status word.
int rj_internal_arith_v_trig_preop_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *b, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run<true>(rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b, trapsts);
}

// Extract the selected 2/pi component for argument reduction for selected lanes.
// RDNA table extraction preserves the incoming status word.
int rj_internal_arith_v_trig_preop_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                           uint32_t *const *d, const uint32_t *const *a,
                                           const uint32_t *b, uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<true>(rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b,
                          trapsts);
}

// Extract the selected 2/pi component for argument reduction for selected lanes.
// RDNA table extraction preserves the incoming status word.
int rj_internal_arith_v_trig_preop_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run<false>(rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b,
                    excp_flag_user);
}

// Extract the selected 2/pi component for argument reduction for selected lanes.
// RDNA table extraction preserves the incoming status word.
int rj_internal_arith_v_trig_preop_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                 uint32_t *const *d, const uint32_t *const *a,
                                                 const uint32_t *b,
                                                 [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return run_wave64<false>(rocjitsu::arith::without_fp_status(flags), exec_mask, mode, d, a, b,
                           excp_flag_user);
}

int rj_internal_arith_v_trig_preop_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *b, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  // MI300X (Wave 6) and MI350X (Wave 3A) V_TRIG_PREOP_F64 never modify TRAPSTS across all MODEs.
  flags = rocjitsu::arith::without_fp_status(flags) &
          ~(RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  return run<true>(flags, exec_mask, mode, d, a, b, state);
}

int rj_internal_arith_v_trig_preop_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *b, uint32_t *state) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  flags = rocjitsu::arith::without_fp_status(flags) &
          ~(RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  return run_wave64<true>(flags, exec_mask, mode, d, a, b, state);
}

int rj_internal_arith_v_trig_preop_f64_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *b, uint32_t *state) {
  return rj_internal_arith_v_trig_preop_f64_w32_gfx950(flags, exec_mask, mode, d, a, b, state);
}

int rj_internal_arith_v_trig_preop_f64_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                  uint32_t *const *d, const uint32_t *const *a,
                                                  const uint32_t *b, uint32_t *state) {
  return rj_internal_arith_v_trig_preop_f64_w64_gfx950(flags, exec_mask, mode, d, a, b, state);
}
