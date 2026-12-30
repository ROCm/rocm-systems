// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/buffer_format_detail.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_completion.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"

#include <array>
#include <bit>
#include <cmath>
#include <span>

namespace rocjitsu::amdgpu {

// Cube gathers synthesize the missing texel from the faces at that corner.
// Narrow integers round the Q16 weighted sum to Q13 before dropping the
// fractional bits. D24/stencil and full-width integers return zero.
inline uint32_t integer_image_corner(const VectorMemState &state, uint32_t center, uint32_t x,
                                     uint32_t y) {
  const unsigned selector = state.buffer_selectors & 7u;
  if (selector < 4) {
    return selector == 1;
  }
  const auto &widths = state.decoded_buffer_format.widths;
  if (widths[selector - 4] == 32 || widths[0] == 24 || widths[1] == 24) {
    return 0;
  }
  const auto widen = [](uint32_t value) { return int64_t{std::bit_cast<int32_t>(value)}; };
  const int64_t weighted = widen(center) * 21846 + (widen(x) + widen(y)) * 21845;
  return static_cast<uint32_t>((weighted + 4) >> 16);
}

// The RDNA fixed-point filter works in integer texel units. D24 leaves
// five fractional bits in the 29-bit result, the other formats retain thirteen.
struct FixedImageFilter {
  uint32_t width;
  bool normalized;
  bool is_signed;
  bool depth_stencil;
  bool bc_scalar = false;

  uint32_t fraction_bits() const { return depth_stencil ? 5u : 13u; }
  uint32_t magnitude_bits() const { return width - is_signed; }

  double footprint(const std::array<double, 4> &values, const std::array<double, 4> &weights,
                   uint32_t normalization) const {
    const uint32_t scale = normalized ? (1u << magnitude_bits()) - 1 : 1;
    double units = 0;
    for (size_t i = 0; i < values.size(); ++i) {
      // BC4/5 retain fractional endpoint interpolation in a 16-bit field.
      const double raw = values[i] * scale * (bc_scalar ? 256 : 1);
      units += buffer_format_round_even(raw) * weights[i];
    }
    return buffer_format_round_even(std::ldexp(units * normalization, fraction_bits() + 6));
  }

  uint32_t encode(double sum, uint32_t normalization, bool d16) const {
    // Normalize after rounding. Negative fixed values lose the low
    // signed bits in the same way as a signed right shift.
    const double numerator = buffer_format_round_even(sum / 64);
    const double rounded_sum =
        normalization == 1 ? numerator : std::floor(numerator / normalization);
    const double units = bc_scalar ? std::floor(rounded_sum / 256) : rounded_sum;
    if (!normalized || width == 24) {
      const double texel = std::ldexp(units, -int(fraction_bits()));
      // Below the smallest normal D16 value the D24 repeat bits drop out.
      const double scaled = !normalized           ? texel
                            : d16 && texel < 1024 ? texel * 0x1p-24
                                                  : texel / 0xffffff;
      const float rounded = static_cast<float>(scaled);
      const uint32_t bits = std::bit_cast<uint32_t>(rounded);
      return d16 && !(bits & 1u) && std::abs(rounded) > std::abs(scaled) ? bits - 1 : bits;
    }
    // Small packed channels discard low bits before normalization.
    const uint32_t drop = width < 7 ? 13 - 2 * width : 0;
    const uint64_t rounded = (static_cast<uint64_t>(std::abs(units)) >> drop) << drop;
    const uint32_t sign = units < 0 ? 0x80000000u : 0;
    return sign | encode_filtered_unorm(rounded, magnitude_bits(), fraction_bits(), d16);
  }
};

inline FixedImageFilter fixed_image_filter(const VectorMemState &state, uint32_t component) {
  const uint32_t selector = (state.buffer_selectors >> (component * 3)) & 7u;
  const auto &format = state.decoded_buffer_format;
  if (state.image_bc && state.image_bc->format.scalar() && selector >= 4) {
    return {8, true, state.image_bc->format.signed_channels(), false, true};
  }
  if (state.image_bc_format && state.image_bc_format->scalar() && selector >= 4) {
    return {8, true, state.image_bc_format->signed_channels(), false, true};
  }
  if (!rdna_format(state.buffer_format_encoding) || format.number > BufferNumberFormat::Sscaled ||
      selector < 4 || (state.image_srgb && selector != 7)) {
    return {};
  }
  uint32_t width = format.widths[selector - 4];
  // The small alpha fields of 1:5:5:5 and 2:10:10:10 repeat to the
  // color width. Four-bit components repeat to a byte.
  if (gfx10_format(state.buffer_format_encoding) && state.image_srgb && selector == 7) {
    width = 16;
  } else if (width == 1) {
    width = 5;
  } else if (width == 2) {
    width = 10;
  } else if (width == 4) {
    width = 8;
  }
  return {width,
          format.number == BufferNumberFormat::Unorm || format.number == BufferNumberFormat::Snorm,
          format.number == BufferNumberFormat::Snorm ||
              format.number == BufferNumberFormat::Sscaled,
          format.widths[0] == 24 || format.widths[1] == 24};
}

// RDNA can emit two depth slices or three cube-corner contributions
// per mip. Keep the contributions separate until the texture accumulator.
class ImageFootprintFilter {
public:
  ImageFootprintFilter() = default;
  ImageFootprintFilter(const VectorMemState &state, unsigned component, uint32_t normalization = 1)
      : fixed_(fixed_image_filter(state, component)), normalization_(normalization),
        precision_(gfx10_format(state.buffer_format_encoding)
                       ? (state.decoded_buffer_format.widths[0] == 32 ? 43u : 21u)
                       : (state.decoded_buffer_format.widths[0] == 32 ? 25u : 12u)) {}

  void add(const std::array<double, 4> &values, const std::array<double, 4> &weights,
           unsigned corner) {
    if (corner == 4 || !weights[corner]) {
      footprint(values, weights);
      return;
    }
    const double mip = weights[0] + weights[1] + weights[2] + weights[3];
    const auto units = static_cast<uint32_t>(mip * 65536);
    // The current face receives the first Q16 remainder unit, the next
    // face around the corner receives the second.
    const unsigned adjacent = corner == 0 || corner == 3 ? 2u : 1u;
    const std::array neighbors{3u, adjacent, 3u - adjacent};
    // Accumulate the three single-texel corner contributions before the
    // ordinary XY footprint. Combining the weights can change the last bit.
    auto spatial = weights;
    spatial[corner] = 0;
    footprint(values, spatial);
    for (unsigned i = 0; i < 3; ++i) {
      const double share = ((units + 2 - i) / 3) * 0x1p-16;
      const unsigned source = corner ^ neighbors[i];
      std::array<double, 4> parts{};
      parts[source] = (weights[corner] / mip) * share;
      footprint(values, parts);
    }
  }

  uint32_t result(bool d16, bool blend_quad = false) const {
    if (fixed_.width && normalization_ == 1) {
      return fixed_.encode(units_, 1, d16);
    }
    if (!count_) {
      return 0;
    }
    const double blended =
        blend_image_footprints(std::span(terms_).first(count_), fixed_.width != 0);
    if (fixed_.width) {
      return fixed_.encode(blended, normalization_, d16);
    }
    // A fractional mip in an active gfx12 neighbor sends this lane
    // through the blender, which returns positive zero on an exact zero.
    if (blend_quad && blended == 0) {
      return 0;
    }
    const float result = static_cast<float>(blended);
    if (std::isnan(result)) {
      return 0xffc00000u;
    }
    const uint32_t bits = std::bit_cast<uint32_t>(result);
    return (bits & 0x7fffffffu) < 0x00800000u ? bits & 0x80000000u : bits;
  }

private:
  void footprint(const std::array<double, 4> &values, const std::array<double, 4> &weights) {
    if (fixed_.width) {
      const double units = fixed_.footprint(values, weights, normalization_);
      if (normalization_ == 1) {
        units_ += units;
      } else {
        terms_[count_++] = units;
      }
      return;
    }
    unsigned contributors = 0, single = 0;
    for (unsigned i = 0; i < 4; ++i) {
      if (weights[i]) {
        ++contributors;
        single = i;
      }
    }
    if (contributors) {
      terms_[count_++] = contributors == 1
                             ? values[single] * weights[single]
                             : filter_image_float_texels(values, weights, 0, precision_);
    }
  }

  FixedImageFilter fixed_{};
  uint32_t normalization_ = 1;
  unsigned precision_ = 0;
  double units_ = 0;
  // At most sixteen planar filters or four cube contributions per mip.
  std::array<double, 2 * GraphicsSampleAccess::kMaxFilters> terms_{};
  size_t count_ = 0;
};

} // namespace rocjitsu::amdgpu
