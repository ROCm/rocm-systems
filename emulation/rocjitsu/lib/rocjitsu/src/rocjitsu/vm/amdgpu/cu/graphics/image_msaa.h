// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace rocjitsu::amdgpu {

/// Byte offset within a GFX11 Z_X or R_X multisample block.
/// Element and sample counts are log2 values. ImageAddressing validates the topology.
uint32_t gfx11_msaa_offset(uint32_t x, uint32_t y, uint32_t layer, uint32_t sample,
                           uint32_t element, uint32_t sample_bits, uint32_t block_bits,
                           uint32_t gb_addr_config);

} // namespace rocjitsu::amdgpu
