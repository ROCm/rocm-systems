// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/buffer_format.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "util/data_types.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace rocjitsu::amdgpu {

// Shared conversions for formatted buffer and image loads. The caller owns
// the fixed-function FP environment for the whole instruction, not each texel.
inline bool gfx10_format(BufferFormatEncoding encoding) {
  return encoding == BufferFormatEncoding::Rdna1 || encoding == BufferFormatEncoding::Rdna2;
}

inline bool rdna_format(BufferFormatEncoding encoding) {
  return gfx10_format(encoding) || encoding == BufferFormatEncoding::Gfx11;
}

inline uint32_t buffer_format_mask(uint32_t bits) { return bits == 32 ? ~0u : (1u << bits) - 1; }
inline bool buffer_format_is_integer(BufferNumberFormat n) {
  return n == BufferNumberFormat::Uint || n == BufferNumberFormat::Sint;
}

// Independent of the host floating-point rounding mode.
inline double buffer_format_round_even(double value) {
  const double lo = std::floor(value);
  const double fraction = value - lo;
  return lo + (fraction > 0.5 || (fraction == 0.5 && std::fmod(lo, 2.0) != 0));
}

inline uint32_t read_buffer_format_bits(std::span<const uint8_t> bytes, uint32_t offset,
                                        uint32_t width) {
  uint64_t value = 0;
  for (uint32_t i = offset / 8; i < (offset + width + 7) / 8; ++i) {
    value |= uint64_t{bytes[i]} << ((i - offset / 8) * 8);
  }
  return static_cast<uint32_t>(value >> (offset % 8)) & buffer_format_mask(width);
}

inline uint32_t unpack_buffer_component(uint32_t value, uint32_t width, BufferNumberFormat n) {
  const int32_t signed_value = static_cast<int32_t>(value << (32 - width)) >> (32 - width);
  if (n == BufferNumberFormat::Uint || (n == BufferNumberFormat::Float && width == 32)) {
    return value;
  }
  if (n == BufferNumberFormat::Sint) {
    return static_cast<uint32_t>(signed_value);
  }
  float result = 0;
  switch (n) {
  case BufferNumberFormat::Unorm:
    result = static_cast<float>(value) / buffer_format_mask(width);
    break;
  case BufferNumberFormat::Snorm:
    result = std::max(-1.0f, static_cast<float>(signed_value) / buffer_format_mask(width - 1));
    break;
  case BufferNumberFormat::Uscaled:
    result = static_cast<float>(value);
    break;
  case BufferNumberFormat::Sscaled:
    result = static_cast<float>(signed_value);
    break;
  case BufferNumberFormat::Float:
    if (width == 16) {
      return std::bit_cast<uint32_t>(util::f16_to_f32(static_cast<uint16_t>(value)));
    }
    // Unsigned 10/11-bit floats have five exponent bits and bias 15.
    {
      const uint32_t mantissa_bits = width - 5;
      const uint32_t exponent = value >> mantissa_bits;
      const uint32_t mantissa = value & buffer_format_mask(mantissa_bits);
      if (exponent == 31) {
        return 0x7f800000u | (mantissa << (23 - mantissa_bits));
      }
      result = std::ldexp(static_cast<float>(mantissa + (exponent ? 1u << mantissa_bits : 0)),
                          (exponent ? static_cast<int>(exponent) - 15 : -14) -
                              static_cast<int>(mantissa_bits));
    }
    break;
  default:
    break;
  }
  return std::bit_cast<uint32_t>(result);
}

inline std::array<uint32_t, 4> unpack_format(const BufferFormat &f, uint32_t selectors,
                                             std::span<const uint8_t> bytes) {
  std::array<uint32_t, 4> channels{}, result{};
  if (!bytes.empty() && f.packing == BufferFormat::Packing::Rgb9E5) {
    const uint32_t word = read_buffer_format_bits(bytes, 0, 32);
    const int exponent = int(word >> 27) - 24;
    for (unsigned i = 0; i < 3; ++i) {
      const float value = std::ldexp(float((word >> (9 * i)) & 511u), exponent);
      channels[i] = std::bit_cast<uint32_t>(value);
    }
  } else {
    uint32_t offset = f.packing == BufferFormat::Packing::Stencil32 ? 32 : 0;
    for (uint32_t i = 0; i < 4; ++i) {
      if (f.widths[i] && !bytes.empty()) {
        channels[i] = unpack_buffer_component(read_buffer_format_bits(bytes, offset, f.widths[i]),
                                              f.widths[i], f.number);
      }
      offset += f.widths[i];
    }
  }
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t sel = (selectors >> (3 * i)) & 7;
    result[i] = sel >= 4   ? channels[sel - 4]
                : sel == 1 ? (buffer_format_is_integer(f.number) ? 1u : 0x3f800000u)
                           : 0;
  }
  return result;
}

inline bool rdna_non_depth_comparison(const VectorMemState &d) {
  return rdna_format(d.buffer_format_encoding) &&
         ((d.image_sample && d.image_sample->depth_compare) ||
          (d.graphics_sample && d.graphics_sample->comparison)) &&
         !rdna_image_depth_format(d.buffer_format, d.buffer_format_encoding);
}

// A non-depth comparison routes a zero integer texel through DST_SEL.
inline std::array<uint32_t, 4> non_depth_comparison_result(const VectorMemState &d, bool gather) {
  std::array<uint32_t, 4> result{};
  for (unsigned i = 0; i < d.buffer_components; ++i) {
    result[i] = ((d.buffer_selectors >> (gather ? 0 : 3 * i)) & 7u) == 1;
  }
  return result;
}

// Match the quantized reference to the storage depth before filtering.
// NaN and negative UNORM references clamp to zero, positive infinity to one.
inline float rdna_depth_reference(const VectorMemState &d, float reference) {
  if (d.decoded_buffer_format.number == BufferNumberFormat::Unorm) {
    const uint32_t maximum = d.buffer_format == 7 ? 0xffffu : 0xffffffu;
    const double clamped = std::min(std::max(0.0, double(reference)), 1.0);
    return static_cast<float>(buffer_format_round_even(clamped * maximum)) / maximum;
  }
  return std::fpclassify(reference) == FP_SUBNORMAL ? 0.f : reference;
}

// UNORM16/24 and SNORM16 ratios just below a half midpoint can round
// up to that midpoint in FP32. Every such ratio has magnitude in [0.5, 1).
// Keep it below the midpoint for direct D16 conversion, e.g. 65519/65535.
inline uint32_t rdna_unfiltered_d16_bits(const BufferFormat &format, uint32_t bits) {
  if ((format.number == BufferNumberFormat::Unorm || format.number == BufferNumberFormat::Snorm) &&
      (bits & 0x7f801fffu) == 0x3f001000u) {
    return bits - 1;
  }
  return bits;
}

inline uint16_t d16_load_component(const VectorMemState &d, uint32_t bits) {
  const auto &format = d.decoded_buffer_format;
  if (rdna_non_depth_comparison(d)) {
    return static_cast<uint16_t>(bits);
  }
  if (buffer_format_is_integer(format.number)) {
    if (d.buffer_format_encoding == BufferFormatEncoding::Gfx9) {
      return static_cast<uint16_t>(bits);
    }
    return format.number == BufferNumberFormat::Uint
               ? static_cast<uint16_t>(std::min(bits, 0xffffu))
               : static_cast<uint16_t>(std::clamp(std::bit_cast<int32_t>(bits), -32768, 32767));
  }

  const float value = std::bit_cast<float>(bits);
  if (format.number == BufferNumberFormat::Float && format.widths[0] == 32 && !d.image_bc &&
      !d.image_bc_format) {
    return util::f32_to_f16_rtz(value);
  }

  // A 16-bit USCALED code can exceed the largest finite binary16 value.
  if (rdna_format(d.buffer_format_encoding) && format.number == BufferNumberFormat::Uscaled &&
      format.widths[0] == 16) {
    return util::f32_to_f16(std::min(value, 65504.0f));
  }
  if (rdna_format(d.buffer_format_encoding) && (!d.image_sample || d.image_sample->transfer) &&
      (!d.image_sampling || !d.graphics_sample || d.graphics_sample->gather ||
       d.graphics_sample->tap_count < 4)) {
    return util::f32_to_f16(std::bit_cast<float>(rdna_unfiltered_d16_bits(format, bits)));
  }
  return util::f32_to_f16(value);
}

inline void write_format_load_lane(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &d,
                                   uint32_t lane, const std::array<uint32_t, 4> &values) {
  const uint32_t registers = d.buffer_d16 ? (d.buffer_components + 1) / 2 : d.buffer_components;
  for (uint32_t reg = 0; reg < registers; ++reg) {
    if (!d.buffer_d16) {
      if (d.lds_dst) {
        wf.lds().write(
            (d.lds_per_lane_addr ? d.per_lane_lds_addr[lane] : d.lds_base + lane * registers * 4) +
                reg * 4,
            reinterpret_cast<const uint8_t *>(&values[reg]), 4);
      } else {
        cu.write_vgpr(d.dst_reg_base + reg, lane, values[reg]);
      }
      continue;
    }
    uint32_t packed = 0, write_mask = 0;
    for (uint32_t i = reg * 2; i < std::min(reg * 2 + 2, d.buffer_components); ++i) {
      const uint32_t shift = d.d16_hi ? 16 : (i % 2) * 16;
      packed |= uint32_t{d16_load_component(d, values[i])} << shift;
      write_mask |= 0xffffu << shift;
    }
    if (write_mask != ~0u && !cu.sram_ecc() && !d.lds_dst) {
      packed |= cu.read_vgpr_storage(d.dst_reg_base + reg, lane) & ~write_mask;
    }
    if (d.lds_dst) {
      wf.lds().write(
          (d.lds_per_lane_addr ? d.per_lane_lds_addr[lane] : d.lds_base + lane * registers * 4) +
              reg * 4,
          reinterpret_cast<const uint8_t *>(&packed), 4);
    } else {
      cu.write_vgpr(d.dst_reg_base + reg, lane, packed);
    }
  }
}

} // namespace rocjitsu::amdgpu
