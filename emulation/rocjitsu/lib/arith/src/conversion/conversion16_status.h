// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Scalar FP status classification for single FP16 conversion lanes.
// Shared by baseline execution and SIMD bad-lane repair; callers gate suppression first.

#pragma once

#include "common/bits.h"
#include "common/float_encoding.h"
#include "common/isa.h"
#include "conversion/conversion16.h"
#include "conversion/float_conversion.h"
#include "fp/rounding_status.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Classify one active lane after the caller has already verified status is unsuppressed.
template <Conversion16 Op>
inline uint32_t conversion16_lane_causes(uint32_t raw, uint64_t flags, uint32_t encoded_mode) {
  const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned omod = (encoded_mode >> RJ_ARITH_ALU_OMOD_SHIFT) & 3;
  if constexpr (Op == Conversion16::SignedToHalf || Op == Conversion16::UnsignedToHalf) {
    const uint16_t bits = uint16_t(raw >> (encoded_mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
    if (!bits) {
      return 0;
    }
    const double exact = Op == Conversion16::SignedToHalf ? double(int16_t(bits)) : double(bits);
    const uint64_t exact_bits = double_bits(exact);
    if (omod) {
      uint32_t status =
          rounding_causes<true>(exact_bits, 0, rounding) & RJ_ARITH_EXCEPTION_OVERFLOW;
      if (!status && omod != 3) {
        status = rounding_causes<true>(exact_bits + (uint64_t(omod) << 52), 0, rounding) &
                 RJ_ARITH_EXCEPTION_OVERFLOW;
      }
      return status;
    }
    const uint32_t rounded =
        conversion_detail::convert16<Op>(raw, flags, encoded_mode & RJ_ARITH_ALU_HIGH_A, true);
    return rounding_causes<true>(exact_bits, rounded, rounding);
  } else if constexpr (Op == Conversion16::FloatToHalf) {
    uint32_t x = raw;
    if (encoded_mode & RJ_ARITH_ALU_ABS_A) {
      x &= 0x7fffffffU;
    }
    if (encoded_mode & RJ_ARITH_ALU_NEG_A) {
      x ^= 0x80000000U;
    }
    const uint32_t mag = x & 0x7fffffffU;
    if (mag > 0x7f800000U) {
      return !(mag & 0x400000U) ? RJ_ARITH_EXCEPTION_INVALID : 0;
    }
    if (mag == 0x7f800000U || mag == 0) {
      return 0;
    }
    uint32_t causes = 0;
    if (mag < 0x800000U) {
      if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        return 0;
      }
      causes |= RJ_ARITH_EXCEPTION_INPUT_DENORM;
    }
    const uint64_t exact_bits = double_bits(double(as_float(x)));
    const uint32_t pre_omod = conversion_detail::convert16<Conversion16::FloatToHalf>(x, flags, 0);
    if (omod) {
      uint32_t ovf = rounding_causes<true>(exact_bits, 0, rounding) & RJ_ARITH_EXCEPTION_OVERFLOW;
      if (!ovf && omod != 3) {
        const unsigned exp = (pre_omod & 0x7c00U) >> 10;
        if (exp >= 1 && exp < 31 && exp + omod >= 31) {
          ovf = RJ_ARITH_EXCEPTION_OVERFLOW;
        }
      }
      return causes | ovf;
    }
    return causes | rounding_causes<true>(exact_bits, pre_omod, rounding);
  } else if constexpr (Op == Conversion16::HalfToFloat) {
    const uint16_t h = uint16_t(raw >> (encoded_mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
    const uint16_t mag = h & 0x7fffU;
    if (mag > 0x7c00U) {
      return !(mag & 0x200U) ? RJ_ARITH_EXCEPTION_INVALID : 0;
    }
    if (mag && mag < 0x400U) {
      return !(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0;
    }
    return 0;
  } else {
    uint16_t h = uint16_t(raw >> (encoded_mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
    if (encoded_mode & RJ_ARITH_ALU_ABS_A) {
      h &= 0x7fffU;
    }
    if (encoded_mode & RJ_ARITH_ALU_NEG_A) {
      h ^= 0x8000U;
    }
    const uint16_t mag = h & 0x7fffU;
    const bool neg = (h & 0x8000U) != 0;
    if (mag >= 0x7c00U) {
      return RJ_ARITH_EXCEPTION_INVALID;
    }
    if (!mag) {
      return 0;
    }
    if (mag < 0x400U) {
      if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
        return 0;
      }
      if constexpr (Op == Conversion16::HalfToUnsigned) {
        if (neg) {
          return RJ_ARITH_EXCEPTION_INVALID;
        }
      }
      return RJ_ARITH_EXCEPTION_INPUT_DENORM;
    }
    const double exact = double(f16_to_float(h));
    if constexpr (Op == Conversion16::HalfToUnsigned) {
      return neg || exact >= 65536.0 ? RJ_ARITH_EXCEPTION_INVALID : 0;
    } else {
      return exact < -32768.0 || exact >= 32768.0 ? RJ_ARITH_EXCEPTION_INVALID : 0;
    }
  }
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
