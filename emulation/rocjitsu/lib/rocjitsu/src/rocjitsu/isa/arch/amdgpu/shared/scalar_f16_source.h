// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file scalar_f16_source.h
/// @brief Format inline floating constants for numeric scalar F16 sources.

#include "rocjitsu/isa/arch/amdgpu/shared/scalar_static_resolve.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

namespace rocjitsu::amdgpu {

/// @brief Read a scalar F16 source, formatting floating inline constants numerically.
/// @details Floating inline selectors produce numeric F16 bits in [15:0], or
/// [31:16] when inline_high_half is true; the other carrier bits are zero.
/// The flag affects only floating inlines. Registers, integer inline constants
/// and literals retain their full raw carrier.
///
/// On gfx1151 and gfx1201, S_CVT_HI_F32_F16 widens the numeric inline
/// constant. For example, selector 242 produces FP32 1.0 in either half
/// conversion. CDNA5 uses the same rule without a native measurement.
[[nodiscard]] inline uint32_t read_scalar_f16_carrier(const Operand &source, const Wavefront &wf,
                                                      bool inline_high_half = false) {
  const Operand *effective = &source;
  while (effective->delegate()) {
    effective = effective->delegate();
  }
  if (effective->reads_value() && effective->has_register_selector()) {
    if (auto value = resolve_inline_float16_statically(effective->encoding_value())) {
      return uint32_t{*value} << (inline_high_half ? 16 : 0);
    }
  }
  return RegisterAccess(wf).read_scalar(source);
}

} // namespace rocjitsu::amdgpu
