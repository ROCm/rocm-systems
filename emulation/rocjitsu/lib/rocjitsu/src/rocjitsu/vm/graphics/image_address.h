// Copyright (c) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <optional>

namespace rocjitsu::amdgpu {

// Each address bit is the parity of a subset of coordinate bits. Two
// six-bit chunks per coordinate cover the full twelve-bit selector space.
class ImageAddressEquation {
public:
  std::array<std::array<std::array<uint32_t, 64>, 2>, 2> chunks{};
  uint32_t offset(uint32_t x, uint32_t y) const {
    return chunks[0][0][x & 63] ^ chunks[0][1][(x >> 6) & 63] ^ chunks[1][0][y & 63] ^
           chunks[1][1][(y >> 6) & 63];
  }
};

consteval ImageAddressEquation make_image_equation(const uint32_t *masks, uint32_t bits) {
  ImageAddressEquation result;
  for (uint32_t bit = 0; bit < bits; ++bit) {
    if (masks[bit] & 0xf000f000u) {
      std::abort(); // An invalid equation must fail constant evaluation.
    }
    // First tabulate the contribution of each individual coordinate bit.
    for (uint32_t inputs = masks[bit]; inputs; inputs &= inputs - 1) {
      const uint32_t input = std::countr_zero(inputs);
      const uint32_t axis = input / 16, source = input % 16;
      result.chunks[axis][source / 6][1u << (source % 6)] |= 1u << bit;
    }
  }
  // Every remaining entry is the XOR of two smaller, disjoint entries.
  for (auto &axis : result.chunks) {
    for (auto &chunk : axis) {
      for (uint32_t high = 2; high < chunk.size(); high *= 2) {
        for (uint32_t low = 1; low < high; ++low) {
          chunk[high | low] = chunk[high] ^ chunk[low];
        }
      }
    }
  }
  return result;
}

/// Block-size log2 for a validated swizzle mode; zero denotes linear storage.
inline uint32_t image_block_log2(bool gfx12, uint32_t swizzle) {
  if (!swizzle) {
    return 0;
  }
  if (gfx12) {
    return swizzle == 4 ? 18 : 4 * swizzle + 4;
  }
  if (swizzle == 2) {
    return 8;
  }
  if (swizzle == 6 || swizzle == 22) {
    return 12;
  }
  return swizzle >= 28 ? 18 : 16;
}

/// A validated 2D tiling equation and its block dimensions, shared by all
/// mips, lanes and taps of a texture instruction.
struct ImageTile {
  ImageAddressEquation equation;
  uint32_t block_bits, x_bits, y_bits;

  uint64_t address(uint64_t base, uint32_t x, uint32_t y, uint32_t pitch) const {
    const uint32_t pitch_blocks = (pitch + (1u << x_bits) - 1) >> x_bits;
    const uint64_t block = uint64_t{y >> y_bits} * pitch_blocks + (x >> x_bits);
    // The equation only produces low block-relative bits. XOR them into the
    // pipe/bank bits of base and add the aligned block offset separately.
    return (base ^ equation.offset(x, y)) + (block << block_bits);
  }
};

/// GFX12 1xAA patterns from AddrLib's gfx12SwizzlePattern.h. GFX11
/// display modes use these patterns too, with pipe XOR in 4 KiB D_X.
struct DisplayImageTiles {
  // Positive selectors address x, negative selectors address y; zero is a byte bit.
  static constexpr std::array<std::array<int8_t, 18>, 5> patterns{{
      {{1, 2, -1, 3, -2, -3, 4, -4, -5, 5, -6, 6, -7, 7, -8, 8, -9, 9}},
      {{0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9}},
      {{0, 0, 1, -1, 2, -2, 3, -3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8}},
      {{0, 0, 0, 1, -1, 2, 3, -2, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8}},
      {{0, 0, 0, 0, 1, -1, 2, -2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7}},
  }};
  static constexpr auto equations = []() consteval {
    std::array<std::array<ImageTile, 5>, 5> result{};
    constexpr uint32_t block_bits[] = {8, 12, 16, 18, 12};
    for (uint32_t mode = 0; mode < 5; ++mode) {
      const uint32_t bits = block_bits[mode];
      for (uint32_t element = 0; element < 5; ++element) {
        uint32_t masks[18]{};
        uint32_t xb = 0, yb = 0;
        for (uint32_t bit = 0; bit < bits; ++bit) {
          const int selector = patterns[element][bit];
          if (selector > 0) {
            masks[bit] = 1u << (selector - 1);
            xb = std::max(xb, uint32_t(selector));
          } else if (selector < 0) {
            masks[bit] = 1u << (16 - selector - 1);
            yb = std::max(yb, uint32_t(-selector));
          }
        }
        if (mode == 4) {
          // GFX11 4 KiB D_X selects two extra pipe bits from each axis.
          masks[8] ^= 1u << (xb + 1);
          masks[9] ^= 1u << (16 + yb + 1);
          masks[10] ^= 1u << xb;
          masks[11] ^= 1u << (16 + yb);
        }
        result[mode][element] = {make_image_equation(masks, bits), bits, xb, yb};
      }
    }
    return result;
  }();
};

/// Within-block XY equation for 64/256 KiB GFX11 display and render tiling on GB_ADDR_CONFIG=0x545.
struct Gfx11LargeImageTiles {
  // Low and high halves select XOR inputs from x and y respectively. Bits
  // above the block dimensions also participate in pipe/bank selection.
  static constexpr uint32_t masks[4][5][18] = {
      {
          // 64 KiB D_X
          {0x00000001, 0x00000002, 0x00010000, 0x00000004, 0x00020000, 0x00040000, 0x00000008,
           0x00080000, 0x00100100, 0x01000010, 0x00200080, 0x00800020, 0x00400040, 0x00000040,
           0x00800000, 0x00000080},
          {0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004, 0x00040000,
           0x00000008, 0x00080100, 0x00800010, 0x00100080, 0x00400020, 0x00200040, 0x00000040,
           0x00400000, 0x00000080},
          {0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004,
           0x00040000, 0x00080080, 0x00800008, 0x00100040, 0x00400010, 0x00200020, 0x00000020,
           0x00400000, 0x00000040},
          {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00000004,
           0x00020000, 0x00040080, 0x00400008, 0x00080040, 0x00200010, 0x00100020, 0x00000020,
           0x00200000, 0x00000040},
          {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002,
           0x00020000, 0x00040040, 0x00400004, 0x00080020, 0x00200008, 0x00100010, 0x00000010,
           0x00200000, 0x00000020},
      },
      {
          // 256 KiB D_X
          {0x00000001, 0x00000002, 0x00010000, 0x00000004, 0x00020000, 0x00040000, 0x00000008,
           0x00080000, 0x00100100, 0x01000010, 0x00200080, 0x00800020, 0x00400040, 0x00000040,
           0x00800000, 0x00000080, 0x01000000, 0x00000100},
          {0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004, 0x00040000,
           0x00000008, 0x00080100, 0x00800010, 0x00100080, 0x00400020, 0x00200040, 0x00000040,
           0x00400000, 0x00000080, 0x00800000, 0x00000100},
          {0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004,
           0x00040000, 0x00080080, 0x00800008, 0x00100040, 0x00400010, 0x00200020, 0x00000020,
           0x00400000, 0x00000040, 0x00800000, 0x00000080},
          {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00000004,
           0x00020000, 0x00040080, 0x00400008, 0x00080040, 0x00200010, 0x00100020, 0x00000020,
           0x00200000, 0x00000040, 0x00400000, 0x00000080},
          {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002,
           0x00020000, 0x00040040, 0x00400004, 0x00080020, 0x00200008, 0x00100010, 0x00000010,
           0x00200000, 0x00000020, 0x00400000, 0x00000040},
      },
      {
          // 64 KiB R_X/Z_X
          {0x00000001, 0x00000002, 0x00010000, 0x00000004, 0x00020000, 0x00040000, 0x00000008,
           0x00080000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00000080,
           0x00800000, 0x00800040},
          {0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004, 0x00040000,
           0x00000008, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00080000,
           0x00000080, 0x00800040},
          {0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004,
           0x00040000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00000008,
           0x00080000, 0x00800040},
          {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00000004,
           0x00020000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00440080, 0x00000008,
           0x00080000, 0x00800040},
          {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002,
           0x00020000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00440080, 0x00000008,
           0x00080000, 0x00800044},
      },
      {
          // 256 KiB R_X/Z_X
          {0x00000001, 0x00000002, 0x00010000, 0x00000004, 0x00020000, 0x00040000, 0x00000008,
           0x00080000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00000080,
           0x00800000, 0x02000100, 0x01000200, 0x00800040},
          {0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004, 0x00040000,
           0x00000008, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00080000,
           0x00000080, 0x01000100, 0x00800200, 0x00800040},
          {0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00020000, 0x00000004,
           0x00040000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00000008,
           0x00080000, 0x01000080, 0x00800100, 0x00800040},
          {0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002, 0x00000004,
           0x00020000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00040000,
           0x00000008, 0x00080100, 0x00800080, 0x00800040},
          {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00010000, 0x00000002,
           0x00020000, 0x02100200, 0x00100010, 0x00200100, 0x01000020, 0x00400080, 0x00000004,
           0x00040000, 0x00080080, 0x00800008, 0x00800040},
      },
  };
  static constexpr auto equations = []() consteval {
    std::array<std::array<ImageTile, 5>, 4> result{};
    for (uint32_t pattern = 0; pattern < 4; ++pattern) {
      for (uint32_t element = 0; element < 5; ++element) {
        const uint32_t bits = (pattern & 1) ? 18 : 16;
        result[pattern][element] = {make_image_equation(masks[pattern][element], bits), bits,
                                    (bits - element + 1) / 2, (bits - element) / 2};
      }
    }
    return result;
  }();
};

inline uint32_t gfx11_large_tile_offset(uint32_t x, uint32_t y, uint32_t bytes, uint32_t block_log2,
                                        bool render) {
  const uint32_t pattern = (render ? 2 : 0) + (block_log2 == 18);
  return Gfx11LargeImageTiles::equations[pattern][std::countr_zero(bytes)].equation.offset(x, y);
}

/// Resolve the static equation for a tiled surface.
inline const ImageTile *image_tile(bool gfx12, uint32_t bytes, uint32_t swizzle) {
  if (!std::has_single_bit(bytes) || bytes > 16) {
    return nullptr;
  }
  const uint32_t element = std::countr_zero(bytes);
  if (gfx12) {
    return swizzle && swizzle <= 4 ? &DisplayImageTiles::equations[swizzle - 1][element] : nullptr;
  }
  // Resolve the sparse GFX11 swizzle IDs in one lookup. Unsupported
  // combinations retain a null entry, including 128-bit Z_X.
  static constexpr auto gfx11 = []() consteval {
    std::array<std::array<const ImageTile *, 5>, 32> result{};
    for (uint32_t e = 0; e < 5; ++e) {
      result[2][e] = &DisplayImageTiles::equations[0][e];
      result[6][e] = &DisplayImageTiles::equations[1][e];
      result[10][e] = &DisplayImageTiles::equations[2][e];
      result[22][e] = &DisplayImageTiles::equations[4][e];
      result[26][e] = &Gfx11LargeImageTiles::equations[0][e];
      result[30][e] = &Gfx11LargeImageTiles::equations[1][e];
      result[27][e] = &Gfx11LargeImageTiles::equations[2][e];
      result[31][e] = &Gfx11LargeImageTiles::equations[3][e];
      if (e < 4) {
        result[24][e] = result[27][e];
        result[28][e] = result[31][e];
      }
    }
    return result;
  }();
  return swizzle < gfx11.size() ? gfx11[swizzle][element] : nullptr;
}

/// Single-sample 2D addressing for GFX12 and GFX11 GB_ADDR_CONFIG=0x545.
class ImageAddress2d {
public:
  ImageAddress2d(bool gfx12, uint32_t bytes, uint32_t swizzle)
      : tile_(swizzle ? image_tile(gfx12, bytes, swizzle) : nullptr),
        linear_bytes_(!swizzle && std::has_single_bit(bytes) && bytes <= 16 ? bytes : 0),
        row_mask_(gfx12 ? 127 : 255) {}
  bool valid() const { return tile_ || linear_bytes_; }

  std::optional<uint64_t> address(uint64_t base, uint32_t x, uint32_t y, uint32_t width) const {
    if (x >= width) {
      return std::nullopt;
    }
    if (tile_) {
      return tile_->address(base, x, y, width);
    }
    if (!linear_bytes_) {
      return std::nullopt;
    }
    const uint64_t pitch = (uint64_t{width} * linear_bytes_ + row_mask_) & ~uint64_t{row_mask_};
    return base + y * pitch + uint64_t{x} * linear_bytes_;
  }

  /// Resolve a rectangle together so the four addresses share the row and
  /// column terms of the tiling equation. Either axis can straddle a block.
  std::optional<std::array<uint64_t, 4>> tiled_rectangle(uint64_t base, std::array<uint32_t, 2> x,
                                                         std::array<uint32_t, 2> y,
                                                         uint32_t width) const {
    if (!tile_ || x[0] >= width || x[1] >= width) {
      return std::nullopt;
    }
    return std::array{
        tile_->address(base, x[0], y[0], width), tile_->address(base, x[1], y[0], width),
        tile_->address(base, x[0], y[1], width), tile_->address(base, x[1], y[1], width)};
  }

private:
  const ImageTile *tile_;
  uint32_t linear_bytes_;
  uint32_t row_mask_;
};

inline std::optional<uint64_t> gfx12_image_address(uint64_t base, uint32_t x, uint32_t y,
                                                   uint32_t width, uint32_t bytes,
                                                   uint32_t swizzle) {
  return ImageAddress2d(true, bytes, swizzle).address(base, x, y, width);
}

inline std::optional<uint64_t> gfx12_image_offset(uint32_t x, uint32_t y, uint32_t width,
                                                  uint32_t bytes, uint32_t swizzle) {
  return gfx12_image_address(0, x, y, width, bytes, swizzle);
}

inline std::optional<uint64_t> gfx11_image_address(uint64_t base, uint32_t x, uint32_t y,
                                                   uint32_t width, uint32_t bytes,
                                                   uint32_t swizzle) {
  return ImageAddress2d(false, bytes, swizzle).address(base, x, y, width);
}

inline std::optional<uint64_t> gfx11_image_offset(uint32_t x, uint32_t y, uint32_t width,
                                                  uint32_t bytes, uint32_t swizzle) {
  return gfx11_image_address(0, x, y, width, bytes, swizzle);
}

/// Layer contribution to the GFX11 2D pipe/bank XOR for GB_ADDR_CONFIG=0x545.
/// These are the Z inputs of the same AddrLib equations used for X/Y above.
inline uint32_t gfx11_image_slice_xor(uint32_t layer, uint32_t bytes, uint32_t swizzle) {
  if (swizzle == 22 || swizzle == 26 || swizzle == 30) {
    const uint32_t bits = swizzle == 22 ? 4 : 5;
    uint32_t value = 0;
    for (uint32_t bit = 0; bit < bits; ++bit) {
      value |= ((layer >> bit) & 1u) << (7 + bits - bit);
    }
    return value;
  }
  if (swizzle != 24 && swizzle != 27 && swizzle != 28 && swizzle != 31) {
    return 0;
  }
  if (bytes <= 4) {
    return ((layer & 1) << 10) | ((layer & 2) << 8);
  }
  if (swizzle >= 28) {
    return ((layer & 1) << 17) | ((layer & 2) << 11) | ((layer & 4) << 9) | ((layer & 8) << 7) |
           ((layer & 16) << 5);
  }
  if (bytes == 8) {
    return ((layer & 1) << 15) | ((layer & 2) << 10) | ((layer & 4) << 8) | ((layer & 8) << 6);
  }
  return ((layer & 1) << 11) | ((layer & 2) << 9) | ((layer & 4) << 7);
}

/// Apply the layer stride and XOR to a validated 2D mip base.
inline uint64_t image_layer_base(bool gfx12, uint64_t base, uint64_t slice_size, uint32_t layer,
                                 uint32_t bytes, uint32_t swizzle) {
  if (!layer) {
    return base;
  }
  return (base + uint64_t{layer} * slice_size) ^
         (gfx12 ? 0 : gfx11_image_slice_xor(layer, bytes, swizzle));
}

/// Accessible mip extents, allocation offset, array-slice stride and packed-tail origin.
struct ImageMipLayout {
  uint64_t offset = 0, slice_size = 0;
  uint32_t width = 0, height = 0, pitch = 0;
  uint32_t tail_x = 0, tail_y = 0;
  uint32_t first_tail = 1;
};

/// Single-sample 2D mip allocation for the layouts supported above. The offset
/// is block aligned; tail coordinates must pass through the swizzle equation.
inline std::optional<ImageMipLayout> image_mip_layout(bool gfx12, uint32_t swizzle, uint32_t bytes,
                                                      uint32_t width, uint32_t height,
                                                      uint32_t levels, uint32_t level) {
  if (!width || !height || width > 65536 || height > 65536 || !levels || level >= levels ||
      levels > 17 || !ImageAddress2d(gfx12, bytes, swizzle).valid()) {
    return std::nullopt;
  }
  const uint32_t element_log2 = std::countr_zero(bytes);
  const uint32_t block_log2 = image_block_log2(gfx12, swizzle);
  const uint32_t block_width = swizzle ? 1u << ((block_log2 - element_log2 + 1) / 2) : 256 / bytes;
  const uint32_t block_height = swizzle ? 1u << ((block_log2 - element_log2) / 2) : 1;
  const auto align = [](uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
  };
  // A block-compressed image viewed as uncompressed blocks can retain levels
  // beyond the block dimensions' full mip chain. Those levels still occupy
  // one block. Storage extents round up; accessible extents round down.
  const auto allocation_extent = [](uint32_t value, uint32_t mip) {
    return 1 + ((value - 1) >> mip);
  };
  ImageMipLayout out{.width = std::max(1u, width >> level),
                     .height = std::max(1u, height >> level),
                     .pitch = width};
  if (levels == 1) {
    out.slice_size = uint64_t{align(width, block_width)} * align(height, block_height) * bytes;
    return out;
  }
  out.pitch = align(allocation_extent(width, level), block_width);
  const uint32_t micro_width = 1u << ((8 - element_log2 + 1) / 2);
  const uint32_t micro_height = 1u << ((8 - element_log2) / 2);
  uint32_t tail_width = block_width / 2, tail_height = block_height;
  // GFX11 Z swizzles scale both 32-bit depth thresholds by the microtile width ratio.
  if (!gfx12 && (swizzle == 24 || swizzle == 28) && bytes < 4) {
    tail_width /= micro_width / 8;
    tail_height /= micro_width / 8;
  }
  const uint32_t max_tail_levels = block_log2 > 8 ? block_log2 - 4 : 0;
  // Smaller mips precede larger ones. Each allocation contributes to the
  // slice stride and, if it precedes the selected mip, to its offset.
  // All packed levels share the final allocation of one block.
  out.first_tail = levels;
  for (uint32_t mip = 0; mip < levels; ++mip) {
    const uint32_t w = allocation_extent(width, mip), h = allocation_extent(height, mip);
    const bool tail = w <= tail_width && h <= tail_height && levels - mip <= max_tail_levels;
    const uint64_t size = tail ? uint64_t{1} << block_log2
                               : uint64_t{align(w, block_width)} * align(h, block_height) * bytes;
    out.slice_size += size;
    if (mip > level) {
      out.offset += size;
    }
    if (tail) {
      out.first_tail = mip;
      break;
    }
  }
  if (level >= out.first_tail) {
    const uint32_t slot = max_tail_levels - 1 - (level - out.first_tail);
    const uint32_t tail = slot > 6 ? 16u << slot : slot << 8;
    // Tail slots describe a grid of 256-byte microtiles, before pipe/bank XOR.
    for (uint32_t bit = 0; bit < 6; ++bit) {
      out.tail_x |= ((tail >> (9 + 2 * bit)) & 1u) << bit;
      out.tail_y |= ((tail >> (8 + 2 * bit)) & 1u) << bit;
    }
    out.tail_x *= micro_width;
    out.tail_y *= micro_height;
    out.pitch = block_width;
  }
  // GFX12 linear storage still allocates 256-byte rows, but addresses pixels
  // with a 128-byte row pitch.
  if (gfx12 && !swizzle) {
    out.pitch = align(allocation_extent(width, level), 128 / bytes);
  }
  return out;
}

} // namespace rocjitsu::amdgpu
