// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// MODE-aware arithmetic for memory atomics.
// Host FP controls remain unchanged; guest rounding is explicit.
// Migrated VALU arithmetic is implemented by rj-arith.
#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/shared/denormal.h"
#include "rocjitsu/isa/arch/amdgpu/shared/denormal_value.h"
#include "rocjitsu/isa/isa_family.h"
#include "util/data_types.h"
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

namespace rocjitsu::amdgpu::fp_mode {
enum class ScalarAtomicOp { FADD, FMIN, FMAX, FCMPSWAP };

/// @brief Execute scalar floating atomics with explicit ISA policy and bit-preserving selection.
/// @details FCMPSWAP flushes only comparison inputs and selects the original source or memory
/// bits. On gfx1010 and gfx1030, FP_DENORM modes 0 and 2 flush
/// comparison inputs in LDS, GLOBAL, FLAT, BUFFER and IMAGE. Image atomics
/// use FP_DENORM32 even at 64 bits. Other paths use the width-specific mode.
/// The same selection rule holds on gfx1100 LDS and global F32 and on
/// MI350X LDS. RDNA3/3.5 ISA 13.2 and CDNA2 ISA 9.5.2 / CDNA3/4 ISA 9.2.2
/// describe flushing the result. The remaining paths inherit this model
/// without equivalent captures.
template <typename Bits>
Bits atomic_scalar(ScalarAtomicOp operation, Bits old_bits, Bits source_bits, Bits compare_bits,
                   uint32_t denorm_mode, bool legacy_minmax, bool source_nan_first = false,
                   bool minmax_snan_wins = false) {
  static_assert(std::is_same_v<Bits, uint32_t> || std::is_same_v<Bits, uint64_t>);
  using Float = std::conditional_t<sizeof(Bits) == 4, float, double>;
  constexpr Bits kSign = Bits{1} << (sizeof(Bits) * 8 - 1);
  constexpr Bits kExponent =
      sizeof(Bits) == 4 ? Bits{0x7f800000u} : static_cast<Bits>(0x7ff0000000000000ULL);
  constexpr Bits kQuiet =
      sizeof(Bits) == 4 ? Bits{0x00400000u} : static_cast<Bits>(0x0008000000000000ULL);
  constexpr Bits kMantissa = ~(kSign | kExponent);
  auto flush = [](Bits bits) -> Bits { return (bits & kExponent) == 0 ? bits & kSign : bits; };
  auto is_nan = [](Bits bits) {
    return (bits & kExponent) == kExponent && (bits & kMantissa) != 0;
  };
  const Bits old_input = (denorm_mode & 1u) ? old_bits : flush(old_bits);
  const Bits source_input = (denorm_mode & 1u) ? source_bits : flush(source_bits);
  const Bits compare_input = (denorm_mode & 1u) ? compare_bits : flush(compare_bits);
  if (operation == ScalarAtomicOp::FCMPSWAP) {
    // Integer equality implements finite IEEE equality except for signed zero;
    // classify NaNs explicitly so equal payloads never cause a swap. Denormal
    // flushing applies only to the comparison; selection preserves the original
    // source bits on a match and original memory bits on a mismatch.
    const bool equal =
        old_input == compare_input || ((old_input & ~kSign) == 0 && (compare_input & ~kSign) == 0);
    return !is_nan(old_input) && !is_nan(compare_input) && equal ? source_bits : old_bits;
  }
  if (operation == ScalarAtomicOp::FADD) {
    // DS and cache ADD use fixed RNE, independent of both MODE.round and the host.
    // Select NaNs explicitly so host operand scheduling cannot change payload priority.
    if (source_nan_first && is_nan(source_input)) {
      return source_input | kQuiet;
    }
    if (is_nan(old_input)) {
      return old_input | kQuiet;
    }
    if (is_nan(source_input)) {
      return source_input | kQuiet;
    }
    if ((old_input & ~kSign) == kExponent && (source_input & ~kSign) == kExponent &&
        ((old_input ^ source_input) & kSign)) {
      return kSign | kExponent | kQuiet;
    }
    volatile Float old_value = std::bit_cast<Float>(old_input);
    volatile Float source_value = std::bit_cast<Float>(source_input);
    const Bits result = std::bit_cast<Bits>(static_cast<Float>(old_value + source_value));
    return (denorm_mode & 2u) ? result : flush(result);
  }

  assert((operation == ScalarAtomicOp::FMIN || operation == ScalarAtomicOp::FMAX) &&
         "unsupported scalar floating-point atomic operation");

  // Legacy profiles return the original selected bits. On GFX10, GFX11
  // and MI300A/MI350X, MIN/MAX select the input-flushed winner and
  // prioritize a signaling NaN from DATA over one from memory.
  const Bits old_result = legacy_minmax ? old_bits : old_input;
  const Bits source_result = legacy_minmax ? source_bits : source_input;
  auto is_snan = [&](Bits bits) { return is_nan(bits) && !(bits & kQuiet); };
  if (legacy_minmax) {
    if (is_snan(old_input)) {
      return old_input | kQuiet;
    }
    if (is_snan(source_input)) {
      return source_input | kQuiet;
    }
  } else if (minmax_snan_wins) {
    if (is_snan(source_input)) {
      return source_input | kQuiet;
    }
    if (is_snan(old_input)) {
      return old_input | kQuiet;
    }
  }
  if (is_nan(old_input)) {
    return is_nan(source_input) ? (legacy_minmax ? old_input : source_input) | kQuiet
                                : source_result;
  }
  if (is_nan(source_input)) {
    return old_result;
  }

  // Compare IEEE bit patterns directly. This also avoids host DAZ affecting a
  // preserved denormal comparison and orders -0 before +0 without host fmin/fmax.
  const Bits old_order = (old_input & kSign) ? ~old_input : old_input ^ kSign;
  const Bits source_order = (source_input & kSign) ? ~source_input : source_input ^ kSign;
  const bool select_source =
      operation == ScalarAtomicOp::FMIN ? source_order < old_order : source_order > old_order;
  return select_source ? source_result : old_result;
}

namespace detail {

// Fix the element format before processing either packed component.
template <bool Bf16>
[[gnu::always_inline]] inline uint32_t add_packed_16(uint32_t old_val, uint32_t src_val,
                                                     uint32_t denorm_mode, bool source_nan_first) {
  constexpr uint16_t exponent_mask = Bf16 ? 0x7f80u : 0x7c00u;
  auto flush_denorm = [&](uint16_t bits) -> uint16_t {
    return (bits & exponent_mask) == 0 ? bits & 0x8000u : bits;
  };
  uint32_t result = 0;
  for (uint32_t shift : {0u, 16u}) {
    uint16_t a = static_cast<uint16_t>(old_val >> shift);
    uint16_t b = static_cast<uint16_t>(src_val >> shift);
    if (!(denorm_mode & 1u)) {
      a = flush_denorm(a);
      b = flush_denorm(b);
    }
    constexpr uint16_t quiet_bit = Bf16 ? 0x0040u : 0x0200u;
    auto is_nan = [&](uint16_t bits) { return (bits & 0x7fffu) > exponent_mask; };
    uint16_t sum;
    // Float memory add propagates the first NaN, quieting it without changing
    // the sign or payload. Invalid infinity addition produces negative QNaN.
    if (source_nan_first && is_nan(b)) {
      sum = b | quiet_bit;
    } else if (is_nan(a)) {
      sum = a | quiet_bit;
    } else if (is_nan(b)) {
      sum = b | quiet_bit;
    } else if ((a & 0x7fffu) == exponent_mask && (b & 0x7fffu) == exponent_mask &&
               (a ^ b) == 0x8000u) {
      sum = 0x8000u | exponent_mask | quiet_bit;
    } else {
      if constexpr (Bf16) {
        // Sums near a BF16 midpoint fit exactly in FP32, so this cannot
        // double-round. Default host rounding also supplies the zero sign.
        sum = util::f32_to_bf16_rne(util::bf16_to_f32(a) + util::bf16_to_f32(b));
      } else {
#if defined(__FLT16_MANT_DIG__)
        // NaNs were selected above. Native half conversions let the compiler
        // use F16C where available, preserving subnormals under default controls.
        const float left = static_cast<float>(std::bit_cast<_Float16>(a));
        const float right = static_cast<float>(std::bit_cast<_Float16>(b));
        sum = std::bit_cast<uint16_t>(static_cast<_Float16>(left + right));
#else
        sum = util::f32_to_f16(util::f16_to_f32(a) + util::f16_to_f32(b));
#endif
      }
    }
    if (!(denorm_mode & 2u)) {
      sum = flush_denorm(sum);
    }
    result |= uint32_t{sum} << shift;
  }
  return result;
}

} // namespace detail

/// @brief Add packed F16/BF16 components using float-memory-atomic policy.
/// @details Rounding is fixed to nearest-even; VALU FP16_OVFL and CU TRAPSTS do
/// not apply (qualified on MI300X gfx942 and MI350X gfx950). The caller supplies
/// LDS input/output denormal controls (DS and pre-GFX12 FLAT-to-LDS), or 3 for
/// L2/global and GFX12 FLAT-to-LDS requests.
[[gnu::always_inline]] inline uint32_t atomic_add_packed_16(uint32_t old_val, uint32_t src_val,
                                                            bool bf16, uint32_t denorm_mode,
                                                            bool source_nan_first = false) {
  return bf16 ? detail::add_packed_16<true>(old_val, src_val, denorm_mode, source_nan_first)
              : detail::add_packed_16<false>(old_val, src_val, denorm_mode, source_nan_first);
}

} // namespace rocjitsu::amdgpu::fp_mode
