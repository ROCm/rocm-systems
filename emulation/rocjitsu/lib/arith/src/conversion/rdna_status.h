// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/validation.h"
#include "conversion/conversion16.h"
#include "conversion/float_conversion.h"
#include "conversion/model/fp_format.h"
#include "fp/rounding_status.h"
#include "register/dpp.h"

#include <limits>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Pre-gfx12 conversions suppress causes for encoded OMOD or MODE.DX10_CLAMP
// even when the numeric output multiplier is disabled. Test once per wave.
template <bool Gfx12> bool conversion_status_enabled(uint64_t flags, uint64_t mode) {
  return Gfx12 || ((flags & RJ_ARITH_FP_DX10_CLAMP_OFF) && !(mode & RJ_ARITH_ALU_OMOD_MASK));
}

// Conversion result kernels can write aliased inputs. Read causes from the incoming wave,
// then publish them after the numeric kernel succeeds. Compatibility without a status
// destination retains its numeric-only ABI. Nonreporting modes use the existing SIMD path.
// A whole-wave classifier may replace the per-lane loop. It receives the routed 32-lane source
// and the active mask and returns the same accumulated causes the per-lane classifier would.
// Supplying one keeps the read-before-write ordering above: it still runs before the numeric
// kernel, so an aliased destination cannot perturb what it reads.
struct NoWaveClassify {
  static constexpr bool kAvailable = false;
  bool usable(uint64_t, uint32_t) const { return false; }
  uint32_t operator()(uint32_t, const uint32_t *, uint64_t, uint32_t) const { return 0; }
};

template <bool PairSource, typename Mask, typename Numeric, typename Classify,
          typename WaveClassify = NoWaveClassify>
int report_rdna_conversion(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                           const uint32_t *const *a, uint32_t *status, bool enabled,
                           Numeric numeric, Classify classify,
                           WaveClassify wave_classify = NoWaveClassify{}) {
  flags = resolve_compatibility(flags, status ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                              : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (exec && reports_fp_status(flags) && !status) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  const uint64_t numbers = without_fp_status(flags);
  if (!reports_fp_status(flags) || !exec || !enabled) {
    return numeric(numbers, exec, mode, d, a);
  }
  if (int error = numeric(numbers, Mask{0}, mode, nullptr, nullptr)) {
    return error;
  }
  uint32_t causes = 0;
  for (unsigned half = 0; half < sizeof(Mask) / sizeof(uint32_t); ++half) {
    const uint32_t mask = uint64_t(exec) >> (32 * half);
    if (!mask) {
      continue;
    }
    const uint32_t *source = a[0] + 32 * half;
    auto collect = [&](uint32_t active, const uint32_t *const *routed) {
      // execute_dpp probes the callback once with an empty mask before routing.
      if (!active) {
        return RJ_ARITH_SUCCESS;
      }
      if constexpr (WaveClassify::kAvailable && !PairSource) {
        if (wave_classify.usable(flags, uint32_t(mode))) {
          causes |= wave_classify(active, routed[0], flags, uint32_t(mode));
          return RJ_ARITH_SUCCESS;
        }
      }
      while (active) {
        const unsigned lane = unsigned(__builtin_ctz(active));
        uint64_t raw = routed[0][lane];
        if constexpr (PairSource) {
          raw |= uint64_t(a[1][32 * half + lane]) << 32;
        }
        causes |= classify(raw, flags, uint32_t(mode));
        active &= active - 1;
      }
      return RJ_ARITH_SUCCESS;
    };
    if (mode >> 32) {
      if (int error = execute_dpp(numbers, mask, dpp_half_wave_instruction_flags(mode, half),
                                  &source, collect)) {
        return error;
      }
    } else {
      collect(mask, &source);
    }
  }
  if (int error = numeric(numbers, exec, mode, d, a)) {
    return error;
  }
  *status |= causes;
  return RJ_ARITH_SUCCESS;
}

// Classify a selected source before narrowing or widening it.
template <typename From, typename To>
uint32_t floating_conversion_causes(uint64_t input, uint64_t flags, uint32_t mode) {
  using Lane = typename From::Lane;
  const Lane raw =
      (From::kWidth == 16 && (mode & RJ_ARITH_ALU_HIGH_A) ? input >> 16 : input) & From::kBits;
  const Lane mag = raw & From::kMagnitude;
  if (mag >= From::kInfinity) {
    return mag > From::kInfinity && !(mag & From::kQuiet) ? RJ_ARITH_EXCEPTION_INVALID : 0;
  }
  const bool denormal = mag && mag < From::kMinNormal;
  if (!mag || (denormal && (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS))) {
    return 0;
  }
  uint32_t causes = denormal ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0;
  if constexpr (To::kWidth < From::kWidth) {
    Lane bits = raw;
    if (mode & RJ_ARITH_ALU_ABS_A) {
      bits &= From::kMagnitude;
    }
    if (mode & RJ_ARITH_ALU_NEG_A) {
      bits ^= From::kSign;
    }
    const uint64_t exact = From::kWidth == 64 ? uint64_t(bits) : widen_bits_f64<false>(bits);
    constexpr bool half = To::kWidth == 16;
    const unsigned rounding = (flags & RJ_ARITH_FP_ROUND_MASK) >> 24;
    const uint32_t rounded = conversion_detail::float_policy<From, To>(flags, 0)(bits);
    const uint32_t numeric_causes = rounding_causes<half>(exact, rounded, rounding);
    if (const unsigned omod = (mode & RJ_ARITH_ALU_OMOD_MASK) >> RJ_ARITH_ALU_OMOD_SHIFT) {
      // Gfx12 records overflow from the conversion or the separate multiply-by-2/4 stage.
      // OMOD suppresses inexact and underflow even when the delivered result is flushed.
      const unsigned exp = (rounded & To::kMagnitude) >> To::kMantissaBits;
      const bool scaled_overflow = omod != 3 && exp >= To::kExponentMax - omod;
      return causes | (numeric_causes & RJ_ARITH_EXCEPTION_OVERFLOW) |
             (scaled_overflow ? RJ_ARITH_EXCEPTION_OVERFLOW : 0);
    }
    causes |= numeric_causes;
  }
  return causes;
}

// Classify one selected I16/U16 source for FP16 conversion. CLAMP suppresses every cause;
// an encoded OMOD keeps only overflow of the unscaled or scaled result.
template <Conversion16 Op> uint32_t int_to_f16_causes(uint64_t raw, uint64_t flags, uint32_t mode) {
  if (mode & RJ_ARITH_ALU_CLAMP) {
    return 0;
  }
  const uint16_t bits = uint16_t(raw >> (mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0));
  if (!bits) {
    return 0;
  }
  const double exact = Op == Conversion16::SignedToHalf ? double(int16_t(bits)) : double(bits);
  const uint64_t exact_bits = double_bits(exact);
  const unsigned rounding = unsigned((flags & RJ_ARITH_FP_ROUND_MASK) >> 24);
  const unsigned omod = (mode & RJ_ARITH_ALU_OMOD_MASK) >> RJ_ARITH_ALU_OMOD_SHIFT;
  if (omod) {
    uint32_t status = rounding_causes<true>(exact_bits, 0, rounding) & RJ_ARITH_EXCEPTION_OVERFLOW;
    if (!status && omod != 3) {
      status = rounding_causes<true>(exact_bits + (uint64_t(omod) << 52), 0, rounding) &
               RJ_ARITH_EXCEPTION_OVERFLOW;
    }
    return status;
  }
  const uint32_t rounded =
      conversion_detail::convert16<Op>(uint32_t(raw), flags, mode & RJ_ARITH_ALU_HIGH_A, true);
  return rounding_causes<true>(exact_bits, rounded, rounding);
}

// Truncations raise INVALID outside [-2^n, 2^n) for signed results or [0, 2^n)
// for unsigned results. CLAMP enables INEXACT for discarded fractional bits.
template <typename Format, typename Int>
uint32_t truncation_causes(uint64_t raw, uint64_t flags, uint32_t mode) {
  if constexpr (Format::kWidth == 16) {
    raw >>= (mode & RJ_ARITH_ALU_HIGH_A) ? 16 : 0;
  }
  const uint64_t magnitude = raw & Format::kMagnitude;
  const bool denormal = magnitude && magnitude < Format::kMinNormal;
  if (!magnitude || (denormal && (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS))) {
    return 0;
  }
  const bool negative = (bool(raw & Format::kSign) && !(mode & RJ_ARITH_ALU_ABS_A)) !=
                        bool(mode & RJ_ARITH_ALU_NEG_A);
  constexpr uint64_t limit = (uint64_t(Format::kBias) + std::numeric_limits<Int>::digits)
                             << Format::kMantissaBits;
  if (magnitude >= Format::kInfinity ||
      (negative ? !std::numeric_limits<Int>::is_signed || magnitude > limit : magnitude >= limit)) {
    return RJ_ARITH_EXCEPTION_INVALID;
  }
  uint32_t causes = denormal ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0;
  if ((mode & RJ_ARITH_ALU_CLAMP) && !(mode & RJ_ARITH_ALU_OMOD_MASK)) {
    const unsigned field = magnitude >> Format::kMantissaBits;
    if (field < Format::kBias ||
        (field < Format::kBias + Format::kMantissaBits &&
         (magnitude & ((uint64_t{1} << (Format::kBias + Format::kMantissaBits - field)) - 1)))) {
      causes |= RJ_ARITH_EXCEPTION_INEXACT;
    }
  }
  return causes;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
