// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/register_access.h"

#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <span>

namespace rocjitsu::amdgpu {

/// Capture an 8- or 16-bit DS store payload, leaving inactive lanes untouched.
/// The caller supplies the resolved physical source and wave-bounded memory EXEC.
template <uint8_t ByteMask>
inline void snapshot_ds_subword(const InstructionComputeUnitView &cu, uint32_t source,
                                uint64_t lanes, std::span<uint8_t> payload) {
  static_assert(ByteMask == 0x1 || ByteMask == 0x3 || ByteMask == 0x4 || ByteMask == 0xc);
  constexpr unsigned bytes = std::popcount(ByteMask);
  assert(payload.size() >= std::bit_width(lanes) * bytes);
  if (!lanes) {
    return;
  }

  const auto store = [&](unsigned lane, uint32_t word) {
    word >>= 8 * std::countr_zero(ByteMask);
    if constexpr (bytes == 1) {
      payload[lane] = static_cast<uint8_t>(word);
    } else {
      word &= 0xffffu;
      std::memcpy(payload.data() + lane * bytes, &word, bytes);
    }
  };

  const RegisterAccess regs(cu);
  const auto *data = regs.try_bulk_read_vgpr(source);
  if (data && (lanes == UINT32_MAX || lanes == UINT64_MAX)) {
    const unsigned count = lanes == UINT32_MAX ? 32 : 64;
    for (unsigned lane = 0; lane < count; ++lane) {
      store(lane, data[lane]);
    }
    return;
  }
  // With a register observer, preserve the selected-byte callback for each
  // active lane before reading it, in the original lane order.
  for (; lanes; lanes &= lanes - 1) {
    const unsigned lane = std::countr_zero(lanes);
    store(lane, data ? data[lane] : regs.read_vgpr(source, lane, ByteMask));
  }
}

} // namespace rocjitsu::amdgpu
