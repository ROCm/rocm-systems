// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"
#include "rocjitsu/vm/graphics/image_address.h"

namespace rocjitsu::amdgpu {

/// Conservative byte bounds for a rectangle on a single-sample 2D layer.
/// Coordinates include the packed mip tail origin. Linear offsets increase
/// along both axes. For tiled surfaces the block index does too, but the
/// swizzle and pipe/bank XOR can permute any aligned texel within its block.
inline std::optional<VmRamRange> attachment_range(bool gfx12, uint64_t layer_base, uint32_t bytes,
                                                  uint32_t swizzle, uint32_t pitch, uint32_t xmin,
                                                  uint32_t xmax, uint32_t ymin, uint32_t ymax) {
  // Stay within image_mip_layout's limits so block and row offsets cannot wrap.
  if (xmin > xmax || ymin > ymax || pitch > 65536 || ymax >= 65536)
    return std::nullopt;
  const auto offset = gfx12 ? gfx12_image_offset : gfx11_image_offset;
  const auto first = offset(xmin, ymin, pitch, bytes, swizzle);
  const auto last = offset(xmax, ymax, pitch, bytes, swizzle);
  if (!first || !last || (swizzle && (layer_base & (bytes - 1))))
    return std::nullopt;
  const uint64_t mask = (uint64_t{1} << image_block_log2(gfx12, swizzle)) - 1;
  const uint64_t base = layer_base & ~mask;
  const uint64_t begin = *first & ~mask;
  const uint64_t end = swizzle ? (*last | mask) + 1 : *last + bytes;
  if (end > UINT64_MAX - base || end - begin > SIZE_MAX)
    return std::nullopt;
  return VmRamRange{base + begin, static_cast<std::size_t>(end - begin)};
}

} // namespace rocjitsu::amdgpu
