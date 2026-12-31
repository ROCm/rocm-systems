// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/graphics/image_completion.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/buffer_format_detail.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_bc.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_filter.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_footprint_filter.h"

#include <cstring>
#include <limits>

namespace rocjitsu::amdgpu {
uint32_t encode_filtered_unorm(uint64_t rounded_unorm, uint32_t unorm_width, uint32_t fraction_bits,
                               bool d16) {
  // Repeat the source field to form 34 fractional bits. D32 rounds
  // halfway values up. Keep a low bit when D16 approaches a midpoint from below.
  const uint64_t numerator = rounded_unorm << (34 - fraction_bits - unorm_width);
  uint64_t normalized = 0;
  for (uint32_t offset = 0; offset < 34; offset += unorm_width) {
    normalized += numerator >> offset;
  }
  const uint32_t bits = std::bit_width(normalized);
  const uint32_t shift = bits > 24 ? bits - 24 : 0;
  if (shift) {
    const uint64_t rounded = (normalized + (uint64_t{1} << (shift - 1))) >> shift;
    normalized = d16 && !(rounded & 1) && (rounded << shift) > normalized ? rounded - 1 : rounded;
  }
  if (!normalized) {
    return 0;
  }
  const uint32_t leading = std::bit_width(normalized) - 1;
  const uint32_t significand = static_cast<uint32_t>((normalized << (63 - leading)) >> 40);
  const uint32_t exponent = leading + shift + (127 - 34);
  return (exponent << 23) | (significand & 0x7fffffu);
}

namespace {
using Number = BufferNumberFormat;

// Inspect bits without converting a nonintegral value or touching host FP
// flags. Preparation emits fractions in [0,1] at exact multiples of 1/256;
// externally supplied or observer-modified fractions retain the general path.
bool sample_fraction_q8(float value, uint32_t &result) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  if (!(bits & 0x7fffffffu)) {
    result = 0;
    return true;
  }
  const uint32_t exponent = (bits >> 23) & 255;
  if ((bits >> 31) || exponent < 119 || exponent > 127) {
    return false;
  }
  const uint32_t shift = 142 - exponent;
  const uint32_t significand = (bits & 0x7fffffu) | 0x800000u;
  if (significand & ((1u << shift) - 1)) {
    return false;
  }
  result = significand >> shift;
  return result <= 256;
}

uint32_t round_even_shift(uint32_t value, uint32_t shift) {
  const uint32_t integer = value >> shift;
  const uint32_t remainder = value & ((uint32_t{1} << shift) - 1);
  const uint32_t half = uint32_t{1} << (shift - 1);
  return integer + (remainder > half || (remainder == half && (integer & 1)));
}

bool filter_unorm8_single(const GraphicsSampleAccess &access, uint32_t lane, uint32_t components,
                          bool d16, std::span<const std::array<uint32_t, 4>> texels,
                          std::array<uint32_t, 4> &values) {
  if (access.filter_counts[lane] != 1 || access.texels_per_tap != 1 ||
      (access.taps_per_filter != 4 && access.taps_per_filter != 8)) {
    return false;
  }
  const uint32_t levels = access.taps_per_filter / 4;
  std::array<std::array<uint32_t, 4>, 2> weights;
  uint32_t mip = 0;
  if (levels == 2 && !sample_fraction_q8(access.mip_fractions[lane], mip)) {
    return false;
  }
  for (uint32_t level = 0; level < levels; ++level) {
    uint32_t x, y;
    if (access.filters[0].cube_corners[lane][level] ||
        !sample_fraction_q8(access.filters[0].fractions[lane][level][0], x) ||
        !sample_fraction_q8(access.filters[0].fractions[lane][level][1], y)) {
      return false;
    }
    weights[level] = {(256 - x) * (256 - y), x * (256 - y), (256 - x) * y, x * y};
  }
  for (uint32_t c = 0; c < components; ++c) {
    std::array<uint32_t, 2> filtered{};
    for (uint32_t level = 0; level < levels; ++level) {
      for (uint32_t tap = 0; tap < 4; ++tap) {
        filtered[level] += texels[4 * level + tap][c] * weights[level][tap];
      }
    }
    // UNORM8 texels are at most 255; Q16 weights sum to 65536. Each
    // level is at most 255 * 2^16, and either mip product is below 2^32.
    // Round each mip contribution separately to Q19, exactly as the double
    // path does. A single level retains Q16 until the final Q13 rounding.
    const uint32_t rounded = levels == 2
                                 ? round_even_shift(round_even_shift(filtered[0] * (256 - mip), 5) +
                                                        round_even_shift(filtered[1] * mip, 5),
                                                    6)
                                 : round_even_shift(filtered[0], 3);
    values[c] = encode_filtered_unorm(rounded, 8, 13, d16);
  }
  return true;
}

// Align FP32 to 43 bits. Anisotropic trilinear weights use up to
// 16 spatial, 8 mip and 11 anisotropic fractional bits.
// The largest and smallest terms may cancel in any order. Summing them
// as doubles loses low bits even within a single XY footprint.
double gfx10_fp32_footprint(const std::array<double, 4> &channels,
                            const std::array<double, 4> &weights, int exponent) {
  __int128_t sum = 0;
  for (size_t i = 0; i < channels.size(); ++i) {
    const auto significand = static_cast<int64_t>(std::ldexp(channels[i], 42 - exponent));
    const auto weight = static_cast<int64_t>(weights[i] * 0x1p35);
    sum += static_cast<__int128_t>(significand) * weight;
  }
  // Round to odd on conversion to double. The texture accumulator will
  // round down to 35 bits and needs to distinguish either side of a tie.
  const __int128_t magnitude = sum < 0 ? -sum : sum;
  const int shift = std::bit_width(static_cast<uint64_t>(magnitude >> 53));
  const auto high = static_cast<uint64_t>(magnitude >> shift);
  const bool sticky = magnitude != (static_cast<__int128_t>(high) << shift);
  const double value = std::ldexp(double(high | sticky), exponent - 42 - 35 + shift);
  return sum < 0 ? -value : value;
}

constexpr float kFilterNan = std::bit_cast<float>(0xffc00000u);

} // namespace

double filter_image_float_texels(std::array<double, 4> channels,
                                 const std::array<double, 4> &weights, uint32_t unaligned,
                                 uint32_t precision) {
  double maximum = 0;
  uint32_t active = 0, selected = 0;
  bool positive_inf = false, negative_inf = false;
  for (uint32_t tap = 0; tap < channels.size(); ++tap) {
    // Zero-weight texels do not contribute even when their value is NaN or infinity.
    if (weights[tap] == 0) {
      channels[tap] = 0;
      continue;
    }
    ++active;
    selected = tap;
    const double value = channels[tap];
    if (std::isnan(value)) {
      return kFilterNan;
    }
    positive_inf |= value == std::numeric_limits<double>::infinity();
    negative_inf |= value == -std::numeric_limits<double>::infinity();
    maximum = std::max(maximum, std::abs(value));
  }
  if (positive_inf && negative_inf) {
    return kFilterNan;
  }
  if (positive_inf || negative_inf) {
    return negative_inf ? -std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::infinity();
  }
  if (active == 1) {
    return channels[selected]; // Preserve signed zero at an exact texel center.
  }

  // RDNA aligns contributing texels to a shared exponent, truncating
  // toward zero. GFX10 keeps 21/43 bits for sRGB or FP16/FP32 respectively.
  const int exponent = maximum > 0 ? std::ilogb(maximum) : 0;
  if (precision == 43) {
    return gfx10_fp32_footprint(channels, weights, exponent);
  }
  const double scale = std::ldexp(1.0, int(precision) - 1 - exponent);
  for (uint32_t i = 0; i < channels.size(); ++i) {
    if (!(unaligned & (1u << i))) {
      channels[i] = std::trunc(channels[i] * scale) / scale;
    }
  }
  // Weighted zero sums are positive, including sums of only negative zeros.
  return 0.0 + channels[0] * weights[0] + channels[1] * weights[1] + channels[2] * weights[2] +
         channels[3] * weights[3];
}

double round_image_filter_result(double filtered, int exponent, bool fp32) {
  if (fp32) {
    // FP32 filtering retains 35 signed significant bits before the
    // final rounding. Discarding signed low bits rounds downward.
    const double scale = std::ldexp(1.0, 35 - exponent);
    filtered = std::floor(filtered * scale) / scale;
  }
  // The floating-point filter rounds its result to 29 significant
  // bits before conversion to FP32. This intermediate rounding can
  // turn a value on either side of an FP32 midpoint into an exact tie.
  const double scale = std::ldexp(1.0, 29 - exponent);
  return buffer_format_round_even(filtered * scale) / scale;
}

namespace {
/// The floating-point footprint accumulator aligns signed operands to 35 bits
/// before each addition. A carry increases its exponent; cancellation does not
/// decrease it. Final rounding must retain that exponent as well.
class ImageFilterAccumulator {
public:
  explicit ImageFilterAccumulator(double first) : value(first) {
    if (std::isfinite(first) && first != 0) {
      std::frexp(first, &exponent);
      has_exponent_ = true;
    }
  }

  void add(double term, bool gfx10 = false) {
    if (!std::isfinite(value) || !std::isfinite(term)) {
      value += term;
      if (std::isnan(value)) {
        value = kFilterNan;
      }
      return;
    }
    if (term != 0) {
      int term_exponent;
      std::frexp(term, &term_exponent);
      // GFX10 drops the smaller signed contribution if its shift exceeds
      // the accumulator width, including a tiny negative term's sign bit.
      if (gfx10 && has_exponent_) {
        if (exponent - term_exponent > 35) {
          return;
        }
        if (term_exponent - exponent > 35) {
          value = 0;
        }
      }
      exponent = has_exponent_ ? std::max(exponent, term_exponent) : term_exponent;
      has_exponent_ = true;
    }
    if (!has_exponent_) {
      value = 0; // Weighted sums of zeros are positive, including only negative zeros.
      return;
    }
    double mantissa =
        std::floor(std::ldexp(value, 35 - exponent)) + std::floor(std::ldexp(term, 35 - exponent));
    if (std::abs(mantissa) >= 0x1p35) {
      mantissa = std::floor(mantissa / 2);
      ++exponent;
    }
    value = std::ldexp(mantissa, exponent - 35);
  }

  double value;
  int exponent = 0;

private:
  bool has_exponent_ = false;
};

} // namespace

double blend_image_footprints(std::span<const double> terms, bool fixed) {
  // GFX10 accumulates the coarser mip first and the higher slice first
  // within each level. Cancellation retains the accumulator exponent.
  ImageFilterAccumulator accumulator(terms.back());
  for (auto i = terms.size() - 1; i; --i) {
    accumulator.add(terms[i - 1], true);
  }
  // Each fixed contribution already occupies an integer 35-bit field.
  // Carry can raise the shared exponent above that starting precision.
  const int exponent = fixed ? std::max(35, accumulator.exponent) : accumulator.exponent;
  return std::isfinite(accumulator.value) && accumulator.value != 0
             ? round_image_filter_result(accumulator.value, exponent, true)
             : accumulator.value;
}

void complete_image_load(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &d) {
  const uint32_t registers = d.buffer_d16 ? (d.buffer_components + 1) / 2 : d.buffer_components;
  if (!d.lds_dst && !cu.owns_vgpr_range(wf, d.dst_reg_base, registers)) {
    return;
  }
  const auto &format = d.decoded_buffer_format;
  // Fixed UNORM8 filtering consumes integer texel units. Decode those units
  // directly instead of normalizing to FP32 and rounding back for each tap.
  const bool unorm8_texels =
      d.graphics_sample && d.graphics_sample->tap_count >= 4 && !d.image_srgb &&
      !d.graphics_sample->comparison && !d.graphics_sample->gather &&
      format.number == Number::Unorm && format.widths[0] == 8 &&
      std::ranges::all_of(format.widths, [](uint32_t width) { return width == 0 || width == 8; });
  // The first active lane touches every destination register with the original
  // arithmetic state, including any lazy-storage allocation. Later VGPR lanes
  // reuse those chunks. LDS can still grow at later lanes, so retain its filter.
  const bool integer_filter =
      unorm8_texels && !d.lds_dst && !cu.observes_register_access() && !cu.debug_active();
  bool destinations_materialized = false;
  std::array<uint32_t, 4> channel_offsets{};
  for (uint32_t c = 1; c < channel_offsets.size(); ++c) {
    channel_offsets[c] = channel_offsets[c - 1] + format.widths[c - 1] / 8;
  }
  uint64_t mip_blend_mask = 0;
  if (cu.arch() == IsaFamily::Rdna4 && d.graphics_sample) {
    for (uint64_t active = d.exec_mask; active; active &= active - 1) {
      const unsigned lane = std::countr_zero(active);
      const float fraction = d.graphics_sample->mip_fractions[lane];
      if (fraction > 0 && fraction < 1) {
        mip_blend_mask |= uint64_t{15} << (lane & ~3u);
      }
    }
  }
  for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
    if (!(d.exec_mask & (1ULL << lane))) {
      continue;
    }
    if (d.image_status && d.image_status->zero_sample_result(lane)) {
      write_format_load_lane(wf, cu, d, lane, {});
      destinations_materialized = true;
      continue;
    }
    if (rdna_non_depth_comparison(d)) {
      write_format_load_lane(wf, cu, d, lane,
                             non_depth_comparison_result(d, d.graphics_sample->gather));
      destinations_materialized = true;
      continue;
    }
    const bool integer_texels = integer_filter && destinations_materialized;
    const auto texel = [&](uint32_t tap) {
      const bool valid = d.lane_mask & (uint64_t{1} << lane);
      const bool border =
          d.graphics_sample && !(d.graphics_sample->taps[tap].lane_mask & (uint64_t{1} << lane));
      auto bytes = valid && !border
                       ? std::span(d.response_data)
                             .subspan((tap * d.wf_size + lane) * d.elem_size, d.elem_size)
                       : std::span<const uint8_t>{};
      std::array<uint8_t, 8> decoded_texel{};
      if (d.image_bc_format && !bytes.empty()) {
        const uint32_t coordinate =
            d.graphics_sample ? d.graphics_sample->taps[tap].coordinates[lane] : 0;
        const uint32_t index = d.graphics_sample ? (coordinate & 3) + ((coordinate >> 14) & 12)
                                                 : d.image_bc_texels[lane];
        if (!d.image_bc_format->scalar()) {
          const auto rgba = decode_image_bc(d.image_bc_format->kind, index, bytes);
          std::copy(rgba.begin(), rgba.end(), decoded_texel.begin());
        } else {
          const bool signed_format = d.image_bc_format->signed_channels();
          const uint32_t channels = d.image_bc_format->channels();
          for (uint32_t c = 0; c < channels; ++c) {
            const int32_t value =
                decode_image_bc_scalar(bytes.subspan(c * 8, 8), index, signed_format);
            const uint32_t bits =
                encode_filtered_unorm(uint32_t(std::abs(value)) << 7, signed_format ? 7 : 8) |
                (value < 0 ? 0x80000000u : 0);
            std::memcpy(decoded_texel.data() + c * 4, &bits, 4);
          }
        }
        bytes = std::span(decoded_texel).first(format.byte_size());
      }
      std::array<uint32_t, 4> values{};
      if (d.image_status && ((d.graphics_sample ? d.graphics_sample->taps[tap].missing_lanes
                                                : d.image_status->misses) &
                             (uint64_t{1} << lane))) {
        return values;
      }
      // An out-of-range MSAA load still applies the descriptor selectors to an empty texel.
      if (d.image_sampling && d.graphics_sample && d.graphics_sample->gather && !valid) {
        return values;
      }
      if (integer_texels) {
        for (uint32_t c = 0; c < d.buffer_components; ++c) {
          const uint32_t selector = (d.buffer_selectors >> (3 * c)) & 7;
          if (selector == 1) {
            values[c] = 255;
          } else if (selector >= 4) {
            if (border && valid) {
              const uint32_t color = d.graphics_sample->border_color;
              values[c] = image_border_component_is_one(color, selector) ? 255 : 0;
            } else if (!bytes.empty() && format.widths[selector - 4]) {
              values[c] = bytes[channel_offsets[selector - 4]];
            }
          }
        }
        return values;
      }
      values = unpack_format(format, d.buffer_selectors, bytes);
      for (uint32_t i = 0; i < d.buffer_components; ++i) {
        const uint32_t selector = (d.buffer_selectors >> (3 * i)) & 7;
        if (border && valid && selector >= 4) {
          const uint32_t color = d.graphics_sample->border_color;
          const bool one = image_border_component_is_one(color, selector);
          values[i] = one ? (buffer_format_is_integer(format.number) ? 1u : 0x3f800000u) : 0;
          if (one && (format.number == Number::Uscaled || format.number == Number::Sscaled)) {
            const unsigned width = format.widths[selector - 4];
            values[i] = std::bit_cast<uint32_t>(
                static_cast<float>((1u << (width - (format.number == Number::Sscaled))) - 1));
          }
        } else if (d.image_srgb && selector >= 4 && selector <= 6) {
          const float value = std::bit_cast<float>(values[i]);
          const float linear =
              value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
          // RDNA3/4 texture decoding rounds sRGB channels to BF16 precision.
          values[i] = std::bit_cast<uint32_t>(util::bf16_to_f32(util::f32_to_bf16_rne(linear)));
        }
        if (d.image_sampling && d.graphics_sample && d.graphics_sample->gather &&
            (d.buffer_format == 76 || d.buffer_format == 78) && selector >= 4 &&
            format.widths[selector - 4] == 8) {
          values[i] = 0;
        }
        if (d.image_sampling && format.number == Number::Float &&
            !(d.graphics_sample && d.graphics_sample->gather && !d.graphics_sample->comparison)) {
          // Before filtering, sampling canonicalizes decoded FP32 NaNs and
          // flushes subnormals to signed zero, independently of VALU MODE.
          // Image and buffer loads preserve the decoded texel bits.
          const uint32_t magnitude = values[i] & 0x7fffffffu;
          if (magnitude > 0x7f800000u) {
            values[i] = std::bit_cast<uint32_t>(kFilterNan);
          } else if (magnitude < 0x00800000u) {
            values[i] &= 0x80000000u;
          }
        }
      }
      if (d.graphics_sample && d.graphics_sample->comparison) {
        const auto &comparison = *d.graphics_sample->comparison;
        const float reference = rdna_depth_reference(d, comparison.references[lane]);
        for (uint32_t i = 0; i < d.buffer_components; ++i) {
          const uint32_t selector = (d.buffer_selectors >> (3 * i)) & 7;
          if (selector < 4) {
            continue;
          }
          if (format.widths[selector - 4] == 8) {
            values[i] = 0;
            continue;
          }
          const float value = std::bit_cast<float>(values[i]);
          values[i] =
              image_depth_comparison(comparison.function, reference, value) ? 0x3f800000u : 0;
        }
      }
      return values;
    };
    auto values = texel(0);
    if (d.graphics_sample && d.graphics_sample->gather) {
      // Ordinary gather starts at lower left and proceeds counterclockwise.
      // Horizontal gather returns left to right.
      constexpr uint32_t order[] = {2, 3, 1, 0};
      for (uint32_t i = 0; i < 4; ++i) {
        const auto &access = *d.graphics_sample;
        const uint32_t tap = access.horizontal ? i : order[i];
        const uint32_t first = tap * access.texels_per_tap;
        values[i] = texel(first)[0];
        if (access.filters[0].cube_corners[lane][0] & (1u << tap)) {
          if (buffer_format_is_integer(format.number)) {
            values[i] =
                integer_image_corner(d, values[i], texel(first + 1)[0], texel(first + 2)[0]);
            continue;
          }
          const double a = std::bit_cast<float>(values[i]);
          const double b = std::bit_cast<float>(texel(first + 1)[0]);
          const double c = std::bit_cast<float>(texel(first + 2)[0]);
          // The current face receives the remainder of the Q16 weight.
          ImageFootprintFilter filter(d, 0);
          filter.add({0, c, b, a}, {1, 0, 0, 0}, 0);
          values[i] = filter.result(d.buffer_d16);
        }
      }
    } else if (d.graphics_sample && d.graphics_sample->tap_count >= 4) {
      const uint32_t filter_count = d.graphics_sample->filter_counts[lane];
      const uint32_t tap_count = filter_count * d.graphics_sample->taps_per_filter;
      // Initialize only the texels consumed by this lane's filters, reusing
      // the first texel already decoded above.
      std::array<std::array<uint32_t, 4>, GraphicsSampleAccess::kMaxTaps> texels;
      texels[0] = values;
      for (uint32_t tap = 1; tap < tap_count; ++tap) {
        texels[tap] = texel(tap);
      }
      if (!(integer_texels &&
            filter_unorm8_single(*d.graphics_sample, lane, d.buffer_components, d.buffer_d16,
                                 std::span(texels).first(tap_count), values))) {
        const auto &access = *d.graphics_sample;
        const uint32_t levels = access.taps_per_filter == 8 * access.texels_per_tap ? 2 : 1;
        for (uint32_t c = 0; c < d.buffer_components; ++c) {
          ImageFootprintFilter filter(d, c, std::bit_floor(filter_count));
          for (unsigned mip = 0; mip < levels; ++mip) {
            // The accumulator consumes footprints in reverse submission order.
            const unsigned level = cu.arch() == IsaFamily::Rdna4 ? levels - 1 - mip : mip;
            const double fraction = access.mip_fractions[lane];
            const double mip_weight = level ? fraction : 1.0 - fraction;
            if (mip_weight == 0) {
              continue;
            }
            for (unsigned index = filter_count; index--;) {
              const auto &footprint = access.filters[index];
              const double x = footprint.fractions[lane][level][0];
              const double y = footprint.fractions[lane][level][1];
              const double weight =
                  mip_weight * image_anisotropic_filter_weight(filter_count, index);
              const std::array weights{(1 - x) * (1 - y) * weight, x * (1 - y) * weight,
                                       (1 - x) * y * weight, x * y * weight};
              std::array<double, 4> channels;
              for (unsigned tap = 0; tap < 4; ++tap) {
                const unsigned first =
                    index * access.taps_per_filter + (level * 4 + tap) * access.texels_per_tap;
                const uint32_t value = texels[first][c];
                channels[tap] = integer_texels ? value / 255.0 : std::bit_cast<float>(value);
              }
              const unsigned corners = footprint.cube_corners[lane][level];
              filter.add(channels, weights, corners ? std::countr_zero(corners) : 4);
            }
          }
          values[c] = filter.result(d.buffer_d16, (mip_blend_mask >> lane) & 1u);
        }
      }
    }
    write_format_load_lane(wf, cu, d, lane, values);
    destinations_materialized = true;
  }
}
} // namespace rocjitsu::amdgpu
