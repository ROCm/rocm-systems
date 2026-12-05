// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/graphics/image_access.h"
#include "rocjitsu/vm/graphics/image_address.h"
#include "util/result.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <optional>
#include <span>

namespace rocjitsu::amdgpu {

/// Single-sample texels represented by one GFX11 compression key.
struct Gfx11KeyExtent {
  uint32_t width, height;
};

inline constexpr Gfx11KeyExtent kGfx11HtileExtent{8, 8};

/// Each DCC key describes 256 bytes. Callers validate the texel size first.
inline constexpr Gfx11KeyExtent gfx11_dcc_key_extent(uint32_t bytes) {
  assert(std::has_single_bit(bytes) && bytes <= 16);
  const uint32_t bits = 8 - std::countr_zero(bytes);
  return {1u << ((bits + 1) / 2), 1u << (bits / 2)};
}

/// Single-sample GFX11 metadata addressing for GB_ADDR_CONFIG=0x545.
/// These XOR equations and block dimensions follow AddrLib's GFX11 metadata API.
class Gfx11MetadataAddressing {
public:
  Gfx11MetadataAddressing(uint32_t bytes, uint32_t swizzle, bool depth, bool pipe_aligned);

  uint32_t bytes() const { return bytes_; }
  uint32_t swizzle() const { return swizzle_; }
  bool pipe_aligned() const { return pipe_aligned_; }
  uint32_t block_mask() const { return (1u << block_log2_) - 1; }

  std::optional<uint64_t> address(uint64_t base, uint32_t x, uint32_t y, uint32_t width,
                                  uint32_t height, uint32_t layer = 0) const {
    if (!equation_ || x >= width || y >= height)
      return std::nullopt;
    uint32_t offset = equation_->offset(x, y);
    uint64_t row = y >> yb_;
    // Nonzero dimensions follow from the coordinate bounds. Count blocks
    // from the last pixel so partial edges and UINT32_MAX are safe.
    const uint32_t pitch_blocks = 1 + ((width - 1) >> xb_);
    if (layer) {
      row += uint64_t{layer} * (1 + ((height - 1) >> yb_));
      if (pipe_aligned_)
        offset ^= gfx11_image_slice_xor(layer, bytes_, swizzle_) & block_mask();
    }
    const uint64_t block = row * pitch_blocks + (x >> xb_);
    // Equation and slice XOR affect only bits below the block boundary.
    return (base ^ offset) + (block << block_log2_);
  }

private:
  const ImageAddressEquation *equation_ = nullptr;
  uint32_t bytes_, swizzle_;
  uint32_t xb_ = 0, yb_ = 0, block_log2_ = 0;
  bool pipe_aligned_;
};

inline Gfx11MetadataAddressing::Gfx11MetadataAddressing(uint32_t bytes, uint32_t swizzle,
                                                        bool depth, bool pipe_aligned)
    : bytes_(bytes), swizzle_(swizzle), pipe_aligned_(depth || pipe_aligned) {
  if (!std::has_single_bit(bytes) || bytes > (depth ? 4u : 16u) ||
      (depth ? (swizzle != 24 && swizzle != 28) : (swizzle != 27 && swizzle != 31)))
    return;
  const uint32_t element_log2 = std::countr_zero(bytes);
  static constexpr uint32_t dcc_masks[2][5][14] = {
      {
          {0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000200, 0x02000000, 0x00000400,
           0x04000000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000200, 0x02000000,
           0x00000400, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00000008, 0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000200,
           0x02000000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00000008, 0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00040000,
           0x00000200, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00440080, 0x00800040},
          {0x00000008, 0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000004,
           0x00040000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00440080, 0x00800040},
      },
      {
          {0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000200, 0x02000000, 0x00000400,
           0x04000000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000200, 0x02000000,
           0x00000400, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00000008, 0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000, 0x00000200,
           0x02000000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00040000, 0x00000008, 0x00080000, 0x00000080, 0x00800000, 0x00000100, 0x01000000,
           0x00000200, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
          {0x00000004, 0x00040000, 0x00000008, 0x00080000, 0x00000080, 0x00800000, 0x00000100,
           0x01000000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00800040},
      },
  };
  static constexpr uint32_t htile_masks[] = {
      0x00000000, 0x00000000, 0x00000008, 0x00080000, 0x00000080, 0x00800000,
      0x00000100, 0x01000000, 0x02100200, 0x00100010, 0x00200100, 0x01000020,
      0x00400080, 0x00000200, 0x02000000, 0x00000400, 0x00800040};
  block_log2_ = depth ? 17 : pipe_aligned ? 14 : 12;
  const uint32_t pixel_bits = depth ? 21 : block_log2_ + 8 - element_log2;
  xb_ = (pixel_bits + 1) / 2;
  yb_ = pixel_bits / 2;
  static constexpr auto htile_equation = make_image_equation(htile_masks, 17);
  static constexpr auto dcc_equations = []() consteval {
    std::array<std::array<ImageAddressEquation, 5>, 2> result{};
    for (uint32_t mode = 0; mode < 2; ++mode) {
      for (uint32_t element = 0; element < 5; ++element) {
        result[mode][element] = make_image_equation(dcc_masks[mode][element], 14);
      }
    }
    return result;
  }();
  static constexpr auto unaligned_equations = []() consteval {
    std::array<ImageAddressEquation, 5> result{};
    for (uint32_t element = 0; element < 5; ++element) {
      uint32_t masks[12]{};
      for (uint32_t bit = 0; bit < 12; ++bit) {
        const uint32_t dimension = (bit + element) & 1;
        const uint32_t coordinate = (bit + 8 - element) / 2;
        masks[bit] = 1u << (coordinate + (dimension ? 16 : 0));
      }
      result[element] = make_image_equation(masks, 12);
    }
    return result;
  }();
  equation_ = depth          ? &htile_equation
              : pipe_aligned ? &dcc_equations[swizzle == 31][element_log2]
                             : &unaligned_equations[element_log2];
}

inline std::optional<uint64_t> gfx11_metadata_address(uint64_t base, uint32_t x, uint32_t y,
                                                      uint32_t width, uint32_t height,
                                                      uint32_t bytes, uint32_t swizzle, bool depth,
                                                      bool pipe_aligned = true,
                                                      uint32_t layer = 0) {
  return Gfx11MetadataAddressing(bytes, swizzle, depth, pipe_aligned)
      .address(base, x, y, width, height, layer);
}

/// GFX11 DCC allocates a metadata block for the first packed mip and then
/// whole metadata blocks for each larger mip, in reverse level order. Later
/// tail levels cannot use DCC (PAL Image::CanMipSupportMetaData).
struct Gfx11DccMipLayout {
  ImageMipLayout pixels;
  uint64_t offset = 0, slice_size = 0;
  uint32_t width = 0, height = 0;
  bool enabled = false;
};

inline std::optional<Gfx11DccMipLayout> gfx11_dcc_mip_layout(uint32_t swizzle, uint32_t bytes,
                                                             uint32_t width, uint32_t height,
                                                             uint32_t levels, uint32_t level,
                                                             bool pipe_aligned) {
  if (swizzle != 27 && swizzle != 31) {
    return std::nullopt;
  }
  const auto pixels = image_mip_layout(false, swizzle, bytes, width, height, levels, level);
  if (!pixels) {
    return std::nullopt;
  }
  const uint32_t block_log2 = pipe_aligned ? 14 : 12;
  const uint32_t bits = block_log2 + 8 - std::countr_zero(bytes);
  const uint32_t bw = 1u << ((bits + 1) / 2), bh = 1u << (bits / 2);
  const auto extent = [](uint32_t size, uint32_t mip) { return (size + (1u << mip) - 1) >> mip; };
  Gfx11DccMipLayout result{.pixels = *pixels,
                           .width = extent(width, level),
                           .height = extent(height, level),
                           .enabled = level <= pixels->first_tail};
  result.slice_size = pixels->first_tail < levels ? uint64_t{1} << block_log2 : 0;
  for (uint32_t mip = pixels->first_tail; mip-- > 0;) {
    if (mip == level) {
      result.offset = result.slice_size;
    }
    result.slice_size +=
        uint64_t{(extent(width, mip) + bw - 1) / bw} * ((extent(height, mip) + bh - 1) / bh)
        << block_log2;
  }
  return result;
}

/// A failed result denotes an unsupported metadata layout or clear key.
/// VM outcomes retain their read/write retry and fault semantics.
using ImageMetadataResult = util::FailureOr<VmAccessOutcome>;

/// Resume at the first unfinished texel. Publish the uncompressed key only
/// after all in-bounds texels in the clear block have reached backing memory.
template <typename Memory>
ImageMetadataResult expand_gfx11_clear_block(Memory &memory, ImageMetadataProgress &progress,
                                             uint64_t base, uint32_t x, uint32_t y, uint32_t width,
                                             uint32_t height, uint32_t pitch, uint32_t bytes,
                                             uint32_t swizzle, uint32_t tail_x, uint32_t tail_y,
                                             std::span<const std::byte> value) {
  // Only an unobserved private RAM adapter can offer a fault-free whole
  // block. Retry prefixes and clipped or packed-tail blocks retain the
  // ordinary sequence of individually addressed writes.
  if constexpr (requires { memory.try_clear_gfx11_microtile(base, value.first<4>()); }) {
    if (!progress.next_pixel && width == 8 && height == 8 && bytes == 4 && value.size() == 4 &&
        !tail_x && !tail_y && !((x | y) & 7) && x < pitch && pitch - x >= width && !(base & 255) &&
        (swizzle == 24 || swizzle == 27 || swizzle == 28 || swizzle == 31)) {
      const auto address = gfx11_image_address(base, x, y, pitch, bytes, swizzle);
      if (address && memory.try_clear_gfx11_microtile(*address, value.first<4>())) {
        progress.next_pixel = width * height;
        return VmAccessOutcome::Complete;
      }
    }
  }
  for (; progress.next_pixel < width * height; ++progress.next_pixel) {
    const auto texel =
        gfx11_image_address(base, x + progress.next_pixel % width + tail_x,
                            y + progress.next_pixel / width + tail_y, pitch, bytes, swizzle);
    if (!texel) {
      return util::Result::failure();
    }
    if (const auto outcome = memory.write(*texel, value); outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
  }
  return VmAccessOutcome::Complete;
}

namespace image_metadata_detail {

/// Expand or resume a DCC block after checking the dimensions and reading a compressed key.
template <typename Memory>
ImageMetadataResult expand_gfx11_dcc_block(Memory &memory, ImageMetadataProgress &progress,
                                           uint64_t base, uint64_t address, uint32_t x, uint32_t y,
                                           uint32_t width, uint32_t height, uint32_t bytes,
                                           uint32_t swizzle, uint32_t layer, uint64_t slice_size,
                                           uint32_t pitch, uint32_t tail_x, uint32_t tail_y) {
  const auto key = std::to_integer<uint8_t>(std::as_bytes(std::span{&progress.key, 1}).front());
  if (!pitch) {
    pitch = width;
  }
  base = image_layer_base(false, base, slice_size, layer, bytes, swizzle);
  const auto [bw, bh] = gfx11_dcc_key_extent(bytes);
  x &= ~(bw - 1);
  y &= ~(bh - 1);
  auto &value = progress.clear_value;
  if (progress.stage == ImageMetadataProgress::Stage::ClearValue) {
    if (key == 1) {
      const auto clear = gfx11_image_address(base, x + tail_x, y + tail_y, pitch, bytes, swizzle);
      if (!clear) {
        return util::Result::failure();
      }
      if (const VmAccessOutcome outcome =
              memory.read(*clear, std::as_writable_bytes(std::span{value}.first(bytes)));
          outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    } else if (key == 2) {
      value.fill(0xff);
    } else if (key == 4 || key == 6) {
      const uint32_t step = key == 4 ? 2 : 4;
      const uint32_t one = key == 4 ? 0x3c00 : 0x3f800000;
      if (bytes % step) {
        return util::Result::failure();
      }
      for (uint32_t i = 0; i < bytes; ++i) {
        value[i] = one >> (8 * (i % step));
      }
    } else if (key == 8 || key == 10) {
      if (bytes != 2 && bytes != 4 && bytes != 8) {
        return util::Result::failure();
      }
      const uint32_t last_component = bytes == 2 ? 1 : 3 * bytes / 4;
      for (uint32_t i = 0; i < bytes; ++i) {
        value[i] = ((i >= last_component) == (key == 8)) ? 0xff : 0;
      }
    } else if (key != 0) {
      return util::Result::failure();
    }
    progress.stage = ImageMetadataProgress::Stage::Expand;
  }
  const auto expanded = expand_gfx11_clear_block(
      memory, progress, base, x, y, std::min(bw, width - x), std::min(bh, height - y), pitch, bytes,
      swizzle, tail_x, tail_y, std::as_bytes(std::span{value}.first(bytes)));
  if (expanded.failed() || expanded.value() != VmAccessOutcome::Complete) {
    return expanded;
  }
  const uint8_t uncompressed = 0xff;
  return memory.write(address, std::as_bytes(std::span{&uncompressed, 1}));
}

} // namespace image_metadata_detail

/// Materialize one DCC clear block, retaining the uncompressed metadata
/// encoding. General delta compression is never produced by the functional
/// renderer.
template <typename Memory>
ImageMetadataResult
materialize_gfx11_dcc_at_address(Memory &memory, ImageMetadataProgress &progress, uint64_t base,
                                 uint64_t address, uint32_t x, uint32_t y, uint32_t width,
                                 uint32_t height, uint32_t bytes, uint32_t swizzle,
                                 uint32_t layer = 0, uint64_t slice_size = 0, uint32_t pitch = 0,
                                 uint32_t tail_x = 0, uint32_t tail_y = 0) {
  if (x >= width || y >= height || !std::has_single_bit(bytes) || bytes > 16) {
    return util::Result::failure();
  }
  if (progress.stage == ImageMetadataProgress::Stage::Key) {
    if (const auto outcome =
            memory.read(address, std::as_writable_bytes(std::span{&progress.key, 1}).first(1));
        outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    progress.stage = ImageMetadataProgress::Stage::ClearValue;
  }
  const auto key = std::to_integer<uint8_t>(std::as_bytes(std::span{&progress.key, 1}).front());
  if (key == 0xff) {
    return VmAccessOutcome::Complete;
  }
  return image_metadata_detail::expand_gfx11_dcc_block(memory, progress, base, address, x, y, width,
                                                       height, bytes, swizzle, layer, slice_size,
                                                       pitch, tail_x, tail_y);
}

template <typename Memory>
ImageMetadataResult materialize_gfx11_dcc(Memory &memory, ImageMetadataProgress &progress,
                                          uint64_t base, uint64_t metadata, uint32_t x, uint32_t y,
                                          uint32_t width, uint32_t height, uint32_t bytes,
                                          uint32_t swizzle, bool pipe_aligned = true,
                                          uint32_t layer = 0, uint64_t slice_size = 0) {
  const auto address = gfx11_metadata_address(metadata, x, y, width, height, bytes, swizzle, false,
                                              pipe_aligned, layer);
  if (!address) {
    return util::Result::failure();
  }
  return materialize_gfx11_dcc_at_address(memory, progress, base, *address, x, y, width, height,
                                          bytes, swizzle, layer, slice_size);
}

/// Materialize a selected mip without touching adjacent levels or array slices.
template <typename Memory>
ImageMetadataResult materialize_gfx11_dcc_mip(Memory &memory, ImageMetadataProgress &progress,
                                              uint64_t base, uint64_t metadata, uint32_t x,
                                              uint32_t y, const Gfx11MetadataAddressing &addressing,
                                              uint32_t layer, const Gfx11DccMipLayout &mip) {
  if (!mip.enabled) {
    return VmAccessOutcome::Complete;
  }
  const uint32_t bytes = addressing.bytes(), swizzle = addressing.swizzle();
  metadata += mip.offset + layer * mip.slice_size;
  if (layer && addressing.pipe_aligned()) {
    metadata ^= gfx11_image_slice_xor(layer, bytes, swizzle) & addressing.block_mask();
  }
  const auto address = addressing.address(metadata, x, y, mip.width, mip.height);
  if (!address) {
    return util::Result::failure();
  }
  const auto &pixels = mip.pixels;
  return materialize_gfx11_dcc_at_address(
      memory, progress, base + pixels.offset, *address, x, y, pixels.width, pixels.height, bytes,
      swizzle, layer, pixels.slice_size, pixels.pitch, pixels.tail_x, pixels.tail_y);
}

namespace image_metadata_detail {

/// Expand or resume depth after checking the dimensions and reading a compressed ZMask.
template <typename Memory>
ImageMetadataResult expand_gfx11_htile_block(Memory &memory, ImageMetadataProgress &progress,
                                             uint64_t base, uint64_t address, uint32_t x,
                                             uint32_t y, uint32_t width, uint32_t height,
                                             uint32_t bytes, uint32_t swizzle,
                                             std::optional<uint32_t> clear_bits, bool has_stencil) {
  const auto key = progress.key;
  if (key & 15) {
    return util::Result::failure();
  }
  if (!clear_bits) {
    // Texture-compatible fast clears encode the endpoints exactly. Other
    // clears require DB_DEPTH_CLEAR, which an image descriptor cannot supply.
    if (key == 0) {
      clear_bits = 0;
    } else if (key == 0xfffffff0) {
      clear_bits = bytes == 2 ? 65535 : 0x3f800000;
    } else {
      return util::Result::failure();
    }
  }
  const auto [bw, bh] = kGfx11HtileExtent;
  x &= ~(bw - 1);
  y &= ~(bh - 1);
  const auto expanded = expand_gfx11_clear_block(
      memory, progress, base, x, y, std::min(bw, width - x), std::min(bh, height - y), width, bytes,
      swizzle, 0, 0, std::as_bytes(std::span{&*clear_bits, 1}).first(bytes));
  if (expanded.failed() || expanded.value() != VmAccessOutcome::Complete) {
    return expanded;
  }
  const uint32_t uncompressed = has_stencil ? (key & 0x3f0u) | 0xfffff00fu : 0xfffc000fu;
  return memory.write(address, std::as_bytes(std::span{&uncompressed, 1}));
}

} // namespace image_metadata_detail

/// HTILE ZMask zero references DB_DEPTH_CLEAR; ZMask fifteen is uncompressed.
template <typename Memory>
ImageMetadataResult materialize_gfx11_htile_at_address(
    Memory &memory, ImageMetadataProgress &progress, uint64_t base, uint64_t address, uint32_t x,
    uint32_t y, uint32_t width, uint32_t height, uint32_t bytes, uint32_t swizzle,
    std::optional<uint32_t> clear_bits = std::nullopt, bool has_stencil = false) {
  if (x >= width || y >= height || (bytes != 1 && bytes != 2 && bytes != 4)) {
    return util::Result::failure();
  }
  if (progress.stage == ImageMetadataProgress::Stage::Key) {
    if (const auto outcome =
            memory.read(address, std::as_writable_bytes(std::span{&progress.key, 1}));
        outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    progress.stage = ImageMetadataProgress::Stage::Expand;
  }
  const auto key = progress.key;
  if (bytes == 1) {
    if ((key & 0x300u) != 0x300u) {
      return util::Result::failure();
    }
    return VmAccessOutcome::Complete;
  }
  if ((key & 15) == 15) {
    return VmAccessOutcome::Complete;
  }
  return image_metadata_detail::expand_gfx11_htile_block(memory, progress, base, address, x, y,
                                                         width, height, bytes, swizzle, clear_bits,
                                                         has_stencil);
}

template <typename Memory>
ImageMetadataResult materialize_gfx11_htile(Memory &memory, ImageMetadataProgress &progress,
                                            uint64_t base, uint64_t metadata, uint32_t x,
                                            uint32_t y, uint32_t width, uint32_t height,
                                            uint32_t bytes, uint32_t swizzle,
                                            std::optional<uint32_t> clear_bits = std::nullopt,
                                            bool has_stencil = false) {
  const auto address = gfx11_metadata_address(metadata, x, y, width, height, bytes, swizzle, true);
  if (!address) {
    return util::Result::failure();
  }
  return materialize_gfx11_htile_at_address(memory, progress, base, *address, x, y, width, height,
                                            bytes, swizzle, clear_bits, has_stencil);
}

} // namespace rocjitsu::amdgpu
