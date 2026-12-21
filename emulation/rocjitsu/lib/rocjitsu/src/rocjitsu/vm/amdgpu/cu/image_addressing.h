// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"

#include <cstdint>
#include <optional>

namespace rocjitsu::amdgpu {
/// @brief Tiling identity shared with the device configuration exposed to ROCr.
struct ImageAddressConfig {
  rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid; ///< Addressing generation.
  uint32_t gb_addr_config = 0; ///< GB_ADDR_CONFIG value shared with KFD and DRM.
};

/// @brief Maximum number of mip levels supported by thin image addressing.
inline constexpr uint32_t kMaxImageMipLevels = 17;

/// @brief Addressing shape of an image and its mip chain.
struct ImageLayout {
  uint32_t width = 1;         ///< Level-zero width in texels.
  uint32_t height = 1;        ///< Level-zero height; one for 1D images.
  uint32_t depth = 1;         ///< Level-zero depth or the number of array layers.
  uint32_t pitch = 0;         ///< Explicit texel pitch, or zero for native packing. GFX11/12 linear
                              ///< non-array 2D mips shrink from the level-zero storage width.
  uint32_t element_bytes = 0; ///< Storage bytes per texel or compressed block.
  uint32_t swizzle_mode = 0;  ///< Generation-specific descriptor swizzle encoding.
  uint32_t dimensions = 2;    ///< Spatial dimensions, excluding array layers.
  uint32_t mip_levels = 1;    ///< Number of levels in the backing allocation.
  uint32_t samples = 1;       ///< Physical fragments per texel (2D MSAA).
  bool block_compressed = false; ///< Storage uses blocks of 4 by 4 texels.
};

/// @brief Default tiling identity for a standalone CU without a device description.
ImageAddressConfig default_image_address_config(rocjitsu::IsaFamily arch);

/// @brief Check a linear row pitch, allowing hardware-qualified rounding on gfx1100 and gfx1201.
bool supports_linear_image_pitch(rocjitsu::IsaFamily arch, uint32_t width, uint32_t pitch,
                                 uint32_t element_bytes);

/// @brief Resolve a single-sample thin-image view once before processing its texels.
class ImageAddressing {
public:
  /// @brief Return no value when the allocation layout is unsupported.
  static std::optional<ImageAddressing> prepare(const ImageAddressConfig &config,
                                                ImageLayout layout, uint32_t mip = 0);
  /// @brief Check alignment and whether tiled base XOR bits are supported.
  bool has_supported_base(uint64_t base) const;
  /// @brief Check texel or compressed block coordinates against the selected mip view.
  bool contains(uint32_t x, uint32_t y, uint32_t z) const;
  /// @brief Address a texel whose coordinates satisfy contains().
  uint64_t byte_offset(uint32_t x, uint32_t y, uint32_t z, uint32_t sample = 0) const;
  /// @brief Address a texel using the encoded base, including any tiled base XOR bits.
  uint64_t byte_address(uint64_t base, uint32_t x, uint32_t y, uint32_t z,
                        uint32_t sample = 0) const;

private:
  ImageAddressing() = default;

  ImageAddressConfig config_{}; ///< Generation and exposed tiling register.
  ImageLayout layout_{};        ///< Level-zero allocation in storage elements.
  uint32_t width_ = 1;          ///< Selected mip width in storage elements.
  uint32_t height_ = 1;         ///< Selected mip height in storage elements.
  uint32_t depth_ = 1;          ///< Selected mip depth, or unchanged array layer count.
  uint32_t block_bits_ = 0;     ///< Log2 storage-block size in bytes.
  uint32_t base_xor_mask_ = 0;  ///< Address bits used as a within-block XOR in the image base.
  uint32_t block_width_ = 1;    ///< Storage-block width in texels.
  uint32_t block_height_ = 1;   ///< Storage-block height in texels.
  uint32_t pitch_ = 0;          ///< Resolved texel row pitch.
  uint32_t tail_x_ = 0;         ///< X origin within the packed mip tail.
  uint32_t tail_y_ = 0;         ///< Y origin within the packed mip tail.
  uint32_t tail_bits_ = 0;      ///< Byte-offset mask within the mip-tail microtile.
  uint64_t offset_ = 0;         ///< Selected mip storage-block offset in bytes.
  uint64_t slice_ = 0;          ///< Byte stride between thin slices or array layers.
};

} // namespace rocjitsu::amdgpu
