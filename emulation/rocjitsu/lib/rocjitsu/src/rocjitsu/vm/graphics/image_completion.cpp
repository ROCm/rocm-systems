// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/graphics/image_completion.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/buffer_format_detail.h"
#include "rocjitsu/vm/graphics/image_bc.h"
#include "rocjitsu/vm/graphics/image_filter.h"

#include <cstring>
#include <limits>

namespace rocjitsu::amdgpu {
namespace {
using Number = BufferNumberFormat;

uint32_t encode_filtered_unorm(uint64_t rounded_unorm, uint32_t unorm_width) {
  // Normalize by repeating seven-, eight- or ten-bit fields, then round the 34
  // fractional bits to FP32 with midpoints rounded up. This is the existing
  // texture normalization, not ordinary division by the UNORM maximum.
  const uint64_t numerator = rounded_unorm << (34 - 13 - unorm_width);
  uint64_t normalized = 0;
  for (uint32_t offset = 0; offset < 34; offset += unorm_width) {
    normalized += numerator >> offset;
  }

  // Extract the leading 24 bits and one rounding bit. Zero-padding on the
  // right handles exact significands. Adding the rounded significand (including
  // its leading one) to a biased exponent one below the target handles carries.
  // Preserve unsigned wrap from rounding an out-of-range 64-bit input.
  if (!normalized || normalized > UINT64_MAX - (uint64_t{1} << 39)) {
    return 0;
  }
  const uint32_t left = std::countl_zero(normalized);
  const auto leading = static_cast<uint32_t>((normalized << left) >> 39);
  return ((127 + 63 - 34 - 1 - left) << 23) + ((leading + 1) >> 1);
}

// Recovering UNORM8 or UNORM10 texel units after FP32 normalization is
// exact. Even a full ULP below one times 1023 is less than half a unit.
// Normalizing can set INEXACT. Preserve that flag before any VGPR allocation.
bool can_skip_unorm_conversion() {
#if defined(__clang__) && defined(__x86_64__)
  uint16_t control;
  uint32_t mxcsr;
  asm volatile("fnstcw %0\n\tstmxcsr %1" : "=m"(control), "=m"(mxcsr) : : "memory");
  // Require masked traps and an already sticky SSE INEXACT flag.
  return (control & 0x3f) == 0x3f && (mxcsr & 0x1fa0) == 0x1fa0;
#else
  return false;
#endif
}

// Inspect bits without converting a nonintegral value or touching host FP
// flags. Preparation emits fractions in [0,1] at exact multiples of 1/256;
// externally supplied or observer-modified fractions retain the general path.
bool sample_fraction_q8(float value, uint32_t &result) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  // A nonzero Q8 fraction has exponent in [-8, 0]. Move its
  // significand to Q31. An exact Q8 value has all 23 low bits clear.
  if (bits < (119u << 23) || bits > (127u << 23)) {
    result = 0;
    return !(bits & 0x7fffffffu);
  }
  const uint32_t significand = (bits & 0x7fffffu) | 0x800000u;
  const uint32_t q31 = significand << ((bits >> 23) - 119);
  result = q31 >> 23;
  return !(q31 & 0x7fffffu);
}

uint32_t round_even_shift(uint64_t value, uint32_t shift) {
  // The largest mip product fits in 34 bits. Add half a unit, biased
  // down for even integers so only odd integers round up on a tie.
  const uint32_t half = 1u << (shift - 1);
  return static_cast<uint32_t>((value + (half - 1) + ((value >> shift) & 1)) >> shift);
}

bool filter_unorm_single(const GraphicsSampleAccess &access, uint32_t lane, uint32_t components,
                         uint32_t width, std::span<const std::array<uint32_t, 4>> texels,
                         std::array<uint32_t, 4> &values) {
  if (access.filter_counts[lane] != 1 || access.texels_per_tap != 1 ||
      (access.taps_per_filter != 4 && access.taps_per_filter != 8)) {
    return false;
  }
  const uint32_t levels = access.taps_per_filter / 4;
  std::array<std::array<uint32_t, 4>, 2> filtered;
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
    // Keep both levels' validation, even at an endpoint. An unquantized
    // or nonfinite fraction still requires the general filter.
    if (mip == (level ? 0u : 256u))
      continue;
    const auto taps = texels.subspan(4 * level, 4);
    // All four channels are initialized, even when fewer are requested.
    // Adjacent channels share each weight and can accumulate together.
    const std::array weights{(256 - x) * (256 - y), x * (256 - y), (256 - x) * y, x * y};
    for (uint32_t c = 0; c < 4; ++c) {
      filtered[level][c] = taps[0][c] * weights[0] + taps[1][c] * weights[1] +
                           taps[2][c] * weights[2] + taps[3][c] * weights[3];
    }
  }
  for (uint32_t c = 0; c < components; ++c) {
    // Q16 weights sum to 65536. UNORM10 levels fit in 26 bits, but the
    // product with a Q8 mip weight needs up to 34 bits before rounding.
    // Round each mip contribution separately to Q19, exactly as the double
    // path does. A single level retains Q16 until the final Q13 rounding.
    // At a mip endpoint the Q19 conversion only multiplies the contributing
    // Q16 sum by eight, so round that sum directly to Q13.
    const uint32_t rounded =
        mip > 0 && mip < 256
            ? round_even_shift(round_even_shift(uint64_t{filtered[0][c]} * (256 - mip), 5) +
                                   round_even_shift(uint64_t{filtered[1][c]} * mip, 5),
                               6)
            : round_even_shift(filtered[mip >> 8][c], 3);
    values[c] =
        width == 10 ? encode_filtered_unorm(rounded, 10) : encode_filtered_unorm(rounded, 8);
  }
  return true;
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

  // RDNA3/4 filters align contributing texels to a shared exponent,
  // truncating toward zero: twelve bits for sRGB/FP16, twenty-five for FP32.
  const int exponent = maximum > 0 ? std::ilogb(maximum) : 0;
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

  void add(double term) {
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

void complete_image_load(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &d) {
  const uint32_t registers = d.buffer_d16 ? (d.buffer_components + 1) / 2 : d.buffer_components;
  if (!d.lds_dst && !cu.owns_vgpr_range(wf, d.dst_reg_base, registers)) {
    return;
  }
  const auto &format = d.decoded_buffer_format;
  // Integer units survive the FP32 normalization and rounding used by the
  // fixed UNORM filter. Keep floating-point evaluation for register observers,
  // debug mode and LDS, whose storage may grow at any lane.
  const bool unorm_filter = d.graphics_sample && d.graphics_sample->tap_count >= 4 &&
                            !d.image_srgb && !d.graphics_sample->comparison &&
                            !d.graphics_sample->gather && format.number == Number::Unorm &&
                            !d.lds_dst && !cu.observes_register_access() && !cu.debug_active();
  const bool unorm8 =
      unorm_filter && format.widths[0] == 8 &&
      std::ranges::all_of(format.widths, [](uint32_t width) { return width == 0 || width == 8; });
  const bool rgb10a2 = unorm_filter && format.widths == kUnorm32Widths<10>;
  bool destinations_materialized = false;
  std::array<uint32_t, 4> channel_offsets{};
  for (uint32_t c = 1; c < channel_offsets.size(); ++c) {
    channel_offsets[c] = channel_offsets[c - 1] + format.widths[c - 1] / 8;
  }
  // A prefix of RGBA channels can be expanded directly from four response
  // bytes. Feedback and compressed taps require the general decoder.
  uint64_t direct_lanes = 0;
  std::array<uint32_t, 4> border_units{};
  if ((rgb10a2 || (unorm8 && format.widths == kUnorm32Widths<8>)) && !d.image_bc_format &&
      !d.image_status && d.elem_size == 4) {
    direct_lanes = d.lane_mask;
    for (uint32_t c = 0; c < d.buffer_components; ++c) {
      if (((d.buffer_selectors >> (3 * c)) & 7) != 4 + c) {
        direct_lanes = 0;
        break;
      }
      if (image_border_component_is_one(d.graphics_sample->border_color, 4 + c))
        border_units[c] = rgb10a2 ? 1023 : 255;
    }
  }
  auto write_lane = format_load_writer(wf, cu, d);
  for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
    if (!(d.exec_mask & (1ULL << lane))) {
      continue;
    }
    if (d.image_status && d.image_status->zero_sample_result(lane)) {
      write_lane(lane, {});
      destinations_materialized = true;
      continue;
    }
    // The first lane can allocate VGPR storage. Preserve its FP state, and
    // retain the existing UNORM8 integer path for later lanes. For RGB10A2
    // only bypass normalization when it cannot change the host flags.
    const bool direct = direct_lanes & (uint64_t{1} << lane);
    const bool integer_texels = (unorm8 && destinations_materialized) ||
                                ((unorm8 || direct) && can_skip_unorm_conversion());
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
      if (d.graphics_sample && d.graphics_sample->gather && !valid) {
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
        } else if (d.image_srgb && selector >= 4 && selector <= 6) {
          const float value = std::bit_cast<float>(values[i]);
          const float linear =
              value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
          // RDNA3/4 texture decoding rounds sRGB channels to BF16 precision.
          values[i] = std::bit_cast<uint32_t>(util::bf16_to_f32(util::f32_to_bf16_rne(linear)));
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
        const float reference = comparison.references[lane];
        for (uint32_t i = 0; i < d.buffer_components; ++i) {
          const float value = std::bit_cast<float>(values[i]);
          values[i] =
              image_depth_comparison(comparison.function, reference, value) ? 0x3f800000u : 0;
        }
      }
      return values;
    };
    const bool packed = integer_texels && direct;
    auto values = packed ? std::array<uint32_t, 4>{} : texel(0);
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
          // Integer cube gathers return zero at the missing corner.
          if (buffer_format_is_integer(format.number)) {
            values[i] = 0;
            continue;
          }
          const double a = std::bit_cast<float>(values[i]);
          const double b = std::bit_cast<float>(texel(first + 1)[0]);
          const double c = std::bit_cast<float>(texel(first + 2)[0]);
          values[i] = std::bit_cast<uint32_t>(
              static_cast<float>((a * 21846 + b * 21845 + c * 21845) / 65536));
        }
      }
    } else if (d.graphics_sample && d.graphics_sample->tap_count >= 4) {
      const uint32_t filter_count = d.graphics_sample->filter_counts[lane];
      const uint32_t tap_count = filter_count * d.graphics_sample->taps_per_filter;
      // Only filtered samples qualify for the packed decoder. Keep its
      // loads separate so the compiler can inline the short per-tap loop.
      std::array<std::array<uint32_t, 4>, GraphicsSampleAccess::kMaxTaps> texels;
      if (packed) {
        for (uint32_t tap = 0; tap < tap_count; ++tap) {
          if (!(d.graphics_sample->taps[tap].lane_mask & (uint64_t{1} << lane))) {
            texels[tap] = border_units;
            continue;
          }
          const auto rgba = std::span(d.response_data).subspan((tap * d.wf_size + lane) * 4, 4);
          if (rgb10a2) {
            // Two-bit alpha expands to 10-bit units exactly because 1023 is
            // a multiple of three.
            const uint32_t bits = read_buffer_format_bits(rgba, 0, 32);
            texels[tap] = {bits & 1023u, (bits >> 10) & 1023u, (bits >> 20) & 1023u,
                           (bits >> 30) * 341u};
          } else {
            texels[tap] = {rgba[0], rgba[1], rgba[2], rgba[3]};
          }
        }
      } else {
        texels[0] = values;
        for (uint32_t tap = 1; tap < tap_count; ++tap) {
          texels[tap] = texel(tap);
        }
      }
      if (!(integer_texels &&
            filter_unorm_single(*d.graphics_sample, lane, d.buffer_components, format.widths[0],
                                std::span(texels).first(tap_count), values))) {
        std::array<std::array<std::array<double, 4>, 2>, GraphicsSampleAccess::kMaxFilters> weights;
        const uint32_t levels =
            d.graphics_sample->taps_per_filter == 8 * d.graphics_sample->texels_per_tap ? 2 : 1;
        for (uint32_t filter = 0; filter < filter_count; ++filter) {
          for (uint32_t level = 0; level < levels; ++level) {
            const double x = d.graphics_sample->filters[filter].fractions[lane][level][0];
            const double y = d.graphics_sample->filters[filter].fractions[lane][level][1];
            weights[filter][level] = {(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y};
          }
        }
        for (uint32_t c = 0; c < d.buffer_components; ++c) {
          const uint32_t selector = (d.buffer_selectors >> (3 * c)) & 7;
          const bool bc_scalar =
              !d.graphics_sample->comparison && d.image_bc_format && d.image_bc_format->scalar();
          const bool bc_signed = bc_scalar && d.image_bc_format->signed_channels();
          const bool fixed_unorm =
              !d.graphics_sample->comparison && format.number == Number::Unorm &&
              (format.widths[0] == 8 || format.widths[0] == 10) && (!d.image_srgb || selector == 7);
          const uint32_t unorm_width = bc_signed ? 7 : format.widths[0] == 10 ? 10 : 8;
          const uint32_t unorm_max = (1u << unorm_width) - 1;
          const auto filter_level = [&](uint32_t filter_index, uint32_t level) {
            std::array<double, 4> channels{};
            const auto &access = *d.graphics_sample;
            const uint32_t corners = access.filters[filter_index].cube_corners[lane][level];
            for (uint32_t tap = 0; tap < 4; ++tap) {
              const uint32_t first =
                  filter_index * access.taps_per_filter + (level * 4 + tap) * access.texels_per_tap;
              const auto channel = [&](uint32_t source) {
                if (integer_texels) {
                  return double(texels[first + source][c]);
                }
                const double value = std::bit_cast<float>(texels[first + source][c]);
                // BC4/5 retain six fractional bits in decoded texel units.
                if (bc_scalar) {
                  return buffer_format_round_even(value * unorm_max * 64) / 64;
                }
                return fixed_unorm ? buffer_format_round_even(value * unorm_max) : value;
              };
              channels[tap] = channel(0);
              if (corners & (1u << tap)) {
                channels[tap] =
                    (channels[tap] * 21846 + channel(1) * 21845 + channel(2) * 21845) / 65536;
              }
            }
            const auto &level_weights = weights[filter_index][level];
            if (!fixed_unorm && !bc_scalar) {
              return filter_image_float_texels(
                  channels, level_weights, corners,
                  format.number == Number::Float && format.widths[0] == 32 ? 25 : 12);
            }
            return channels[0] * level_weights[0] + channels[1] * level_weights[1] +
                   channels[2] * level_weights[2] + channels[3] * level_weights[3];
          };
          if (bc_scalar) {
            // BC4/5 accumulate weighted mips with 27 fractional texel bits.
            // Keep mip contributions separate: RDNA3 consumes the smaller mip
            // first, RDNA4 the larger one. Cancellation and exponent growth
            // make that order observable even after texture normalization.
            ImageFilterAccumulator accumulator(0);
            const uint32_t normalization = std::bit_floor(filter_count);
            for (uint32_t pass = 0; pass < levels; ++pass) {
              const uint32_t level =
                  cu.arch() == rocjitsu::IsaFamily::Rdna4 ? pass : levels - 1 - pass;
              const double mip_weight = levels == 1 ? 1.0
                                        : level     ? d.graphics_sample->mip_fractions[lane]
                                                    : 1.0 - d.graphics_sample->mip_fractions[lane];
              for (uint32_t filter = 0; filter < filter_count; ++filter) {
                const double value = filter_level(filter, level) * mip_weight *
                                     image_anisotropic_filter_weight(filter_count, filter) *
                                     normalization;
                accumulator.add(buffer_format_round_even(value * 0x1p27) * 0x1p-27);
              }
            }
            // Round to 29 significant bits, retaining at least eight integer
            // bits, then discard signed low bits before magnitude conversion.
            const double scale = std::ldexp(1.0, 29 - std::max(8, accumulator.exponent));
            const double filtered =
                buffer_format_round_even(accumulator.value * scale) / scale / normalization;
            const double units = std::floor(filtered * 0x1p13);
            values[c] = encode_filtered_unorm(static_cast<uint64_t>(std::abs(units)), unorm_width) |
                        (units < 0 ? 0x80000000u : 0);
            continue;
          }
          const auto filter_sample = [&](uint32_t filter_index) {
            double filtered = filter_level(filter_index, 0);
            if (d.graphics_sample->taps_per_filter == 8 * d.graphics_sample->texels_per_tap) {
              const double fraction = d.graphics_sample->mip_fractions[lane];
              if (fixed_unorm) {
                // Each weighted mip retains nineteen fractional texel-value bits
                // before the two contributions are added. Fixed texel values
                // and Q8 fractions keep these binary scales exact and normal.
                filtered =
                    (buffer_format_round_even(filtered * (1 - fraction) * 0x1p19) +
                     buffer_format_round_even(filter_level(filter_index, 1) * fraction * 0x1p19)) *
                    0x1p-19;
              } else {
                // Do not multiply an unused mip's NaN/infinity by zero, or lose
                // signed zero at an exact mip level.
                if (fraction == 1) {
                  filtered = filter_level(filter_index, 1);
                } else if (fraction != 0) {
                  filtered =
                      0.0 + filtered * (1 - fraction) + filter_level(filter_index, 1) * fraction;
                }
                if (std::isnan(filtered)) {
                  filtered = kFilterNan;
                }
              }
            }
            return filtered;
          };
          double filtered;
          int accumulation_exponent = 0;
          if (filter_count > 1) {
            const auto weighted_filter = [&](uint32_t index) {
              const double value =
                  filter_sample(index) * image_anisotropic_filter_weight(filter_count, index);
              // The UNORM accumulator normalizes after summation. Each weighted
              // contribution retains nineteen fractional texel-value bits.
              return fixed_unorm
                         ? buffer_format_round_even(value * std::bit_floor(filter_count) * 0x1p19) *
                               0x1p-19
                         : value;
            };
            filtered = weighted_filter(0);
            if (fixed_unorm) {
              for (uint32_t filter_index = 1; filter_index < filter_count; ++filter_index) {
                filtered += weighted_filter(filter_index);
              }
            } else {
              ImageFilterAccumulator accumulator(filtered);
              for (uint32_t filter_index = 1; filter_index < filter_count; ++filter_index) {
                accumulator.add(weighted_filter(filter_index));
              }
              filtered = accumulator.value;
              accumulation_exponent = accumulator.exponent;
            }
          } else {
            filtered = filter_sample(0);
          }
          if (fixed_unorm) {
            // Anisotropic accumulation rounds half up before normalization, then
            // discards the normalization remainder. A single filter rounds even.
            const uint64_t rounded_unorm =
                filter_count > 1
                    ? static_cast<uint64_t>(std::floor(filtered * 0x1p13 + 0.5)) /
                          std::bit_floor(filter_count)
                    : static_cast<uint64_t>(buffer_format_round_even(filtered * 0x1p13));
            values[c] = encode_filtered_unorm(rounded_unorm, unorm_width);
            continue;
          } else if (std::isfinite(filtered) && filtered != 0) {
            const int exponent =
                filter_count > 1 ? accumulation_exponent : 1 + std::ilogb(std::abs(filtered));
            filtered = round_image_filter_result(
                filtered, exponent, format.number == Number::Float && format.widths[0] == 32);
          }
          values[c] = std::bit_cast<uint32_t>(static_cast<float>(filtered));
          // Sampling flushes FP32 underflow at the output as well as the input.
          if (format.number == Number::Float && format.widths[0] == 32 &&
              (values[c] & 0x7fffffffu) < 0x00800000u) {
            values[c] &= 0x80000000u;
          }
        }
      }
    }
    write_lane(lane, values);
    destinations_materialized = true;
  }
}
} // namespace rocjitsu::amdgpu
