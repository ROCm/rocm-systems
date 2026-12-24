// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/rj_arith.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_access.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_footprint.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_sampler.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_cube.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/image_filter.h"
#include "util/data_types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

namespace rocjitsu::amdgpu {

/// @brief Round texture coordinates to the sampler's eight fractional bits.
inline double image_sample_fixed8(double value) { return std::floor(value * 256.0 + 0.5) / 256.0; }

/// @brief Quantize sampler fractional inputs to nearest-even without host rounding-mode dependence.
inline double image_sample_round_even8(double value) {
  const double scaled = value * 256.0;
  const double lower = std::floor(scaled);
  const double rest = scaled - lower;
  return (lower + (rest > 0.5 || (rest == 0.5 && std::fmod(lower, 2.0) != 0))) / 256.0;
}

/// GFX10 and later apply the shader CL operand as a per-lane minimum in 8-bit fixed point.
inline std::optional<double> image_shader_min_lod(double lod, double minimum) {
  if (!std::isfinite(minimum)) {
    return std::nullopt;
  }
  return std::max(lod, image_sample_round_even8(minimum));
}

inline std::optional<uint32_t> image_sample_coordinate(double value, uint32_t size,
                                                       ImageClamp wrap) {
  if (wrap == ImageClamp::Repeat || wrap == ImageClamp::Mirror) {
    const double period = double(size) * (wrap == ImageClamp::Mirror ? 2 : 1);
    value = std::fmod(value, period);
    if (value < 0) {
      value += period;
    }
    if (value >= size) {
      value = period - 1 - value;
    }
  } else if (wrap >= ImageClamp::HalfBorder) {
    if ((wrap == ImageClamp::MirrorHalfBorder || wrap == ImageClamp::MirrorBorder) && value < 0) {
      value = -1 - value;
    }
    if (value < 0 || value >= size) {
      return std::nullopt;
    }
  } else {
    if (wrap == ImageClamp::MirrorOnce && value < 0) {
      value = -1 - value;
    }
    value = std::clamp(value, 0.0, double(size - 1));
  }
  return static_cast<uint32_t>(value);
}

inline double image_half_border_coordinate(double value, uint32_t size, ImageClamp wrap,
                                           bool linear) {
  if (wrap == ImageClamp::HalfBorder || wrap == ImageClamp::MirrorHalfBorder) {
    // Keep the sign until the individual taps reflect. Taking abs here
    // reverses the gather order on the negative side.
    const double extent = size;
    if (wrap == ImageClamp::MirrorHalfBorder && image_sample_round_even8(value) < -extent - 0.5) {
      value = extent;
    }
    value = std::clamp(value, wrap == ImageClamp::MirrorHalfBorder ? -extent : 0.0,
                       linear ? extent : extent - 1);
  }
  return value;
}

inline uint32_t image_selected_mip(double clamped_lod, ImageMipFilter filter) {
  return static_cast<uint32_t>(
      std::floor(clamped_lod + (filter == ImageMipFilter::Point ? 0.5 : 0.0)));
}

// HIP tex1D may view a 2D allocation as a 1D texture. DIM supplies X
// and the sampler supplies zero for the missing Y coordinate.
inline bool image_sample_view_matches(uint32_t dim, uint32_t resource_type) {
  return dim + kImage1d == resource_type || image_sample_has_implicit_y(dim, resource_type);
}

inline uint32_t image_sample_cube_token(double coordinate) {
  return static_cast<uint32_t>(
      std::clamp(std::isnan(coordinate) ? 0.0 : coordinate, 0.0, double(UINT32_MAX)));
}

/// Unfold an adjacent face about the common edge without perspective distortion.
inline std::array<double, 2> image_cube_unfold(uint32_t face, uint32_t source, double u, double v) {
  auto direction = image_cube_direction(source, u, v);
  const double sign = face & 1 ? -1 : 1;
  direction[source / 2] *= 2 - sign * direction[face / 2];
  direction[face / 2] = sign;
  return *image_cube_project(face, direction); // Projection divisor is always +/-1.
}

/// Coordinates for GFX10 sampling and level-zero LOD queries. Work in the
/// quad origin's face, including when a different lane receives the result.
inline std::array<double, 2> image_cube_lod_coordinate(uint32_t face, uint32_t source, double s,
                                                       double t) {
  // Bias is one. NaN selects the low edge.
  const double u = std::min(2.0, std::max(1.0, s)) - 1;
  const double v = std::min(2.0, std::max(1.0, t)) - 1;
  if (face == source) {
    return {u, v};
  }
  if (face / 2 == source / 2) {
    const double infinity = std::numeric_limits<double>::infinity();
    return {infinity, infinity}; // Opposite faces select the coarsest available mip.
  }
  const auto policy = image_cube_derivative_policy(face, source);
  auto projected = image_cube_unfold(face, source, u, v);
  // Complement the 23-bit fraction on reflected axes, preserving exact endpoints.
  for (uint32_t i = 0; i < 2; ++i) {
    const int orientation = policy.rounding_directions[i];
    if (orientation * projected[i] < 0 && projected[i] != std::floor(projected[i])) {
      projected[i] += orientation * 0x1p-23;
    }
  }
  return projected;
}

/// One RDNA footprint, shared by a quad for coarse derivatives.
struct RdnaSampleFootprint {
  double lod = 0;
  uint32_t count = 1;
  std::array<double, 2> step{};
};

inline RdnaSampleFootprint rdna_sample_footprint(const std::array<double, 3> &dx,
                                                 const std::array<double, 3> &dy,
                                                 const std::array<uint32_t, 3> &extent,
                                                 const ImageSampler &sampler, uint32_t perf_mod,
                                                 uint64_t arithmetic_flags) {
  const auto axes =
      image_footprint(dx[0], dx[1], dy[0], dy[1], extent[0], extent[1], {}, arithmetic_flags);
  const uint32_t ratio = 1u << sampler.max_aniso_ratio;
  RdnaSampleFootprint result;
  const bool zero = !axes.norms[0] && !axes.norms[1];
  result.lod = (zero ? kMinimumAnisotropicLodFixed
                     : image_anisotropic_lod(axes.lods[0], axes.lods[1], ratio)) /
               double(kImageLodFractionScale);
  result.count = image_anisotropic_filter_count(axes, ratio, sampler.aniso_threshold,
                                                sampler.aniso_bias, perf_mod);
  if (result.count > 1) {
    const uint32_t unbiased =
        sampler.aniso_bias
            ? image_anisotropic_filter_count(axes, ratio, sampler.aniso_threshold, 0, perf_mod)
            : result.count;
    const double spacing = image_anisotropic_filter_step(
        axes, ratio, result.count, unbiased, sampler.mip_filter == ImageMipFilter::Linear,
        sampler.mip_filter == ImageMipFilter::None);
    const auto [u, v] = axes.direction(extent[0], extent[1]);
    result.step = {image_filter_step_truncate(spacing * u),
                   image_filter_step_truncate(spacing * v)};
  }
  return result;
}

/// @brief Capture the texel footprint before any memory request or destination write.
inline util::Result prepare_image_sample(Wavefront &wf, VectorMemState &state,
                                         uint32_t resource_reg, uint32_t sampler_reg,
                                         ImageAddressRegisters vaddr, ImageFields fields,
                                         ImageSampleMode mode, bool result_in_range = true) {
  const auto fail = [&](InstructionExecutionError error) {
    wf.report_instruction_execution_error(error);
    return util::Result::failure();
  };
  if (fields.gather && !fields.packed_texels && std::popcount(fields.dmask & 15u) != 1) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  const util::FailureOr<ImageResource> decoded =
      prepare_image_resource(wf, state, resource_reg, fields, result_in_range, /*sampled=*/true);
  if (decoded.failed()) {
    return util::Result::failure();
  }
  if (fields.gather && !fields.packed_texels) {
    state.buffer_components = 4;
  }
  const ImageResource &resource = decoded.value();
  if (!resource.width) {
    return util::Result::success();
  }
  if (resource.has_unqualified_sample_controls(wf.cu().arch())) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  const bool gfx9 = arch_is_cdna_4_or_lower(wf.cu().arch());
  // GFX10 and later use _CL as a minimum LOD. GFX9 remains unqualified.
  if (fields.lod_clamp && gfx9) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  const bool gfx12 = wf.cu().arch() == rocjitsu::IsaFamily::Rdna4;
  const uint32_t type = gfx9 ? resource.type : fields.dim + kImage1d;
  if (!gfx9 && !image_sample_view_matches(fields.dim, resource.type)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  const bool one_dimensional_view = type != resource.type;
  const ImageCoordinateShape shape = image_coordinate_shape(type, !gfx9 || fields.da);
  const bool has_y = shape.has_y;
  const bool volume = shape.volume;
  const bool rdna = arch_is_rdna(wf.cu().arch());
  const bool layered = shape.layered;
  const bool has_slice = shape.has_slice;
  const uint32_t coordinates = shape.coordinates();
  const uint32_t spatial_dimensions = shape.spatial_dimensions();
  const uint32_t filter_dimensions = spatial_dimensions + one_dimensional_view;
  const bool gradients =
      mode == ImageSampleMode::Derivatives || mode == ImageSampleMode::Derivatives16;
  const bool implicit_gradients =
      mode == ImageSampleMode::Implicit || mode == ImageSampleMode::Bias;
  if (gfx9 && fields.a16 && gradients) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  const uint32_t gradient_base = fields.offset + fields.lod_bias + fields.compare;
  const uint32_t gradient_stride =
      image_gradient_vector_words(spatial_dimensions, fields.gradient16);
  const uint32_t prefix_words = gradient_base + (gradients ? 2 * gradient_stride : 0);
  const uint16_t prefix_low16_words =
      image_prefix_low16_words(gradient_base, fields.gradient16 ? spatial_dimensions : 0,
                               !gfx9 && fields.a16, fields.lod_bias, fields.offset);
  const uint32_t inputs = coordinates + (mode == ImageSampleMode::Explicit || fields.lod_clamp);
  const uint32_t registers = prefix_words + (fields.a16 ? (inputs + 1) / 2 : inputs);
  if (fields.packed_texels &&
      (fields.d16 || state.image_bc || state.elem_size * fields.packed_texels > 16u)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  if (fields.gather && (!has_y || volume)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  if (!resolve_image_coordinates(wf, vaddr, registers)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  const bool storage_has_y = has_y || one_dimensional_view;
  const uint32_t pitch = resource.layout_pitch(wf.cu().arch(), fields.dim == kImageDim2d);
  if (!fields.r128 && resource.uses_linear_transfer_pitch() && !state.image_bc &&
      has_gfx11_plus_image_operands(wf.cu().arch()) &&
      !resource.supports_linear_pitch(wf.cu().arch(), fields.dim == kImageDim2d, state.elem_size)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  const ImageLayout layout{.width = resource.width,
                           .height = storage_has_y ? resource.height : 1u,
                           .depth = layered || volume ? resource.depth : 1u,
                           .pitch = pitch,
                           .element_bytes = state.elem_size,
                           .swizzle_mode = resource.swizzle_mode,
                           .dimensions = volume          ? 3u
                                         : storage_has_y ? 2u
                                                         : 1u,
                           .mip_levels = resource.max_level + 1};
  ImageMipAddressCache addresses(wf.cu().image_address_config(), layout, resource.base,
                                 state.image_bc.get());
  if (!addresses.get(resource.base_level)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  if (!scalar_selector_range_is_backed(wf, sampler_reg, 4)) {
    return util::Result::success();
  }
  std::array<uint32_t, 4> sampler_words;
  for (uint32_t word = 0; word < sampler_words.size(); ++word) {
    sampler_words[word] = read_scalar_selector(wf, sampler_reg + word);
  }
  const ImageSampler sampler = decode_image_sampler(sampler_words, wf.cu().arch());
  const bool cube = type == kImageCube;
  if (cube && (resource.width != resource.height || resource.depth - resource.base_array < 6)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  const bool seamless_cube = cube && !sampler.disable_cube_wrap;
  const bool normalized = !fields.unorm && !sampler.force_unnormalized;
  const bool truncates_linear = !has_gfx11_plus_image_operands(wf.cu().arch());
  const bool truncate_coordinates =
      sampler.truncate_coordinates && (!fields.gather || truncates_linear);
  std::array<ImageClamp, 3> wrap = sampler.clamp;
  const bool horizontal = fields.horizontal;
  // Horizontal gathers center the row on the sample and clamp unless border is enabled.
  if (horizontal) {
    for (auto &axis : wrap) {
      if (axis != ImageClamp::Border) {
        axis = ImageClamp::Edge;
      }
    }
  }
  for (uint32_t axis = 0; axis < filter_dimensions; ++axis) {
    if (!rdna && wrap[axis] > ImageClamp::MirrorOnce && wrap[axis] != ImageClamp::Border) {
      return fail(InstructionExecutionError::UnimplementedInstruction);
    }
  }
  // GFX11/12 captures: unnormalized repeat clamps; mirror reflects once, then clamps.
  // CLR normally sanitizes this combination before constructing the sampler.
  if (!normalized) {
    for (ImageClamp &axis : wrap) {
      axis = static_cast<ImageClamp>(unnormalized_image_clamp(static_cast<uint32_t>(axis)));
    }
  }
  const auto xy_filter = [rdna](ImageXyFilter value) {
    return rdna ? static_cast<ImageXyFilter>(static_cast<uint32_t>(value) & 1u) : value;
  };
  ImageXyFilter mag_filter = xy_filter(sampler.mag_filter);
  ImageXyFilter min_filter = xy_filter(sampler.min_filter);
  ImageMipFilter mip_filter = fields.gather && sampler.mip_filter == ImageMipFilter::Linear
                                  ? ImageMipFilter::Point
                                  : sampler.mip_filter;
  if (mag_filter > ImageXyFilter::Linear || min_filter > ImageXyFilter::Linear ||
      (!rdna && mag_filter != min_filter) || mip_filter > ImageMipFilter::Linear ||
      sampler.border_color_type > (rdna ? 2u : 0u) || sampler.filter_mode > (rdna ? 2u : 0u) ||
      sampler.max_aniso_ratio > (rdna ? 4u : 0u) ||
      (!rdna && (sampler.force_degamma || sampler.skip_degamma || sampler.aniso_override)) ||
      sampler.mc_coord_trunc || sampler.z_filter || sampler.secondary_lod_bias ||
      (!rdna && sampler.mip_point_preclamp) || sampler.filter_precision_fix ||
      sampler.compat_mode ||
      (sampler.blend_prt && !has_gfx11_plus_image_operands(wf.cu().arch())) ||
      sampler.derivative_adjust ||
      (resource.perf_mod &&
       ((!rdna && !fields.gather && sampler.perf_mip) || (volume && sampler.perf_z)))) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  if (rdna && sampler.force_degamma != sampler.skip_degamma) {
    auto &format = state.decoded_buffer_format;
    if (sampler.skip_degamma) {
      state.image_srgb = false;
    } else if (format.widths[0] == 8 && format.widths[1] != 24 &&
               (format.widths[1] || ((resource.selectors >> 9) & 7u) != 4)) {
      // FORCE_DEGAMMA reinterprets byte colors as sRGB. An R8 texel
      // assigned to descriptor alpha keeps its original interpretation.
      format.number = BufferNumberFormat::Unorm;
      state.image_srgb = true;
    }
  }
  const auto number = state.decoded_buffer_format.number;
  const bool integer = !sampler.filter_mode &&
                       (number == BufferNumberFormat::Uint || number == BufferNumberFormat::Sint);
  const bool anisotropic =
      rdna && !integer &&
      rdna_image_anisotropic_taps(fields.dim, sampler_words[2], resource.base_level,
                                  resource.last_level, fields.gather);
  if ((arch_is_rdna(wf.cu().arch()) && integer) ||
      (arch_is_rdna(wf.cu().arch()) && fields.compare &&
       !rdna_image_depth_format(state.buffer_format, state.buffer_format_encoding))) {
    // Integer blending and non-depth comparisons force point filtering.
    // LWE reports the rounded mip even when linear filtering was requested.
    mag_filter = min_filter = ImageXyFilter::Point;
    if (mip_filter == ImageMipFilter::Linear) {
      mip_filter = ImageMipFilter::Point;
    }
  } else if (!fields.gather && integer &&
             (mag_filter == ImageXyFilter::Linear || min_filter == ImageXyFilter::Linear ||
              mip_filter == ImageMipFilter::Linear)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  if (state.image_status && !gfx12 && has_gfx11_plus_image_operands(wf.cu().arch())) {
    state.image_status->blend_prt = sampler.blend_prt;
  }
  auto access = std::make_unique<ImageSampleAccess>();
  access->gather = fields.gather;
  access->filter_mode = sampler.filter_mode;
  access->border_color = sampler.border_color_type;
  access->horizontal = fields.horizontal;
  access->packed_row = fields.packed_texels != 0;
  if (fields.compare) {
    access->depth_compare = std::make_unique<ImageSampleAccess::DepthCompare>();
    access->depth_compare->function = sampler.compare_function;
  }
  const bool multi_tap = fields.gather || mag_filter == ImageXyFilter::Linear ||
                         min_filter == ImageXyFilter::Linear ||
                         mip_filter == ImageMipFilter::Linear;
  const uint32_t spatial_taps = fields.packed_texels ? fields.packed_texels
                                : multi_tap          ? (1u << filter_dimensions)
                                                     : 1;
  const uint32_t mip_taps = mip_filter == ImageMipFilter::Linear && !fields.gather ? 2 : 1;
  const bool rdna_filter = arch_is_rdna(wf.cu().arch()) && !fields.packed_texels;
  if (rdna_filter && (multi_tap || anisotropic)) {
    access->filter_footprint_size = std::min(4u, spatial_taps);
  }
  const uint32_t primary_taps = spatial_taps * mip_taps;
  // At a cube corner, the missing bilinear texel is the average of the
  // three incident faces. Gather returns one unfiltered value per tap.
  const bool corner_blend =
      seamless_cube && !rdna_filter && !fields.gather &&
      (mag_filter == ImageXyFilter::Linear || min_filter == ImageXyFilter::Linear);
  access->taps.resize(primary_taps * (corner_blend ? 3 : 1));
  RegisterAccess regs(wf);
  const auto read = [&](uint32_t component, uint32_t lane) {
    const uint32_t bits = regs.read_vgpr(
        wf.vgpr_alloc().base + vaddr[prefix_words + (fields.a16 ? component / 2 : component)], lane,
        image_coordinate_component_bytes(component, !gfx9 && fields.a16));
    return double(fields.a16 ? util::f16_to_f32((bits >> (16 * (component % 2))) & 0xffffu)
                             : std::bit_cast<float>(bits));
  };
  const bool aniso_min = (static_cast<uint32_t>(sampler.min_filter) & 2) != 0;
  const bool aniso_mag = (static_cast<uint32_t>(sampler.mag_filter) & 2) != 0;
  const bool needs_implicit_lod =
      implicit_gradients &&
      (anisotropic || linear_image_needs_implicit_lod(
                          sampler_words[2], resource.base_level, resource.last_level, fields.gather,
                          rdna && (fields.lwe || (state.image_status && state.image_status->lwe))));
  const auto prefix_at = [&](unsigned word, uint32_t lane) {
    return regs.read_vgpr(wf.vgpr_alloc().base + vaddr[word], lane,
                          image_prefix_word_bytes(word, prefix_low16_words));
  };
  // Mixed anisotropic MIN/MAG filters share the first active lane's
  // decision when the quad supplies identical, unquantized gradients.
  const auto uniform_gradients = [&](uint32_t first) {
    for (uint32_t lane = first + 1; lane <= (first | 3u); ++lane) {
      if (!(state.exec_mask & (uint64_t{1} << lane))) {
        continue;
      }
      for (unsigned word = gradient_base; word < prefix_words; ++word) {
        if (prefix_at(word, first) != prefix_at(word, lane)) {
          return false;
        }
      }
    }
    return true;
  };
  RdnaSampleFootprint footprint;
  uint32_t prev_quad = UINT32_MAX;
  bool shared_choice = true, quad_minifying = false;
  for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
    if (!(state.exec_mask & (uint64_t{1} << lane))) {
      continue;
    }
    const auto read_prefix = [&](unsigned word) { return prefix_at(word, lane); };
    const uint32_t offset = fields.offset ? read_prefix(0) : 0;
    const uint32_t bias_bits = fields.lod_bias ? read_prefix(fields.offset) : 0;
    double instruction_bias = fields.a16 ? util::f16_to_f32(static_cast<uint16_t>(bias_bits))
                                         : std::bit_cast<float>(bias_bits);
    if (rdna && std::isnan(instruction_bias)) {
      instruction_bias = 0;
    }
    if (fields.compare) {
      access->depth_compare->reference[lane] =
          std::bit_cast<float>(read_prefix(fields.offset + fields.lod_bias));
    }
    double lod = mode == ImageSampleMode::Explicit ? read(coordinates, lane) : 0;
    const bool first_active = lane / 4 != prev_quad;
    prev_quad = lane / 4;
    if (fields.coarse_derivatives && !first_active) {
      lod = footprint.lod;
    } else if (gradients || needs_implicit_lod) {
      std::array<double, 3> dx{}, dy{};
      // GFX10 scales gradients by level-zero extents. Shifting the
      // width or height first loses odd texels in a nonzero-base view.
      const uint32_t shift = rdna ? 0 : resource.base_level;
      const std::array<uint32_t, 3> extents{std::max(1u, resource.width >> shift),
                                            std::max(1u, resource.height >> shift),
                                            std::max(1u, resource.depth >> shift)};
      if (implicit_gradients) {
        const ImageDerivativeQuad quad(lane);
        const uint64_t quad_mask = uint64_t{15} << quad.origin;
        if (gfx9 && (state.exec_mask & quad_mask) != quad_mask) {
          return fail(InstructionExecutionError::UnimplementedInstruction);
        }
        if (rdna && cube) {
          const auto face_at = [&](unsigned l) {
            return std::min(image_sample_cube_token(read(2, l)) & 7u, 5u);
          };
          const auto origin_face = face_at(quad.origin);
          const auto unfolded = [&](unsigned l) {
            return image_cube_lod_coordinate(origin_face, face_at(l), read(0, l), read(1, l));
          };
          const auto tl = unfolded(quad.origin), tr = unfolded(quad.right()),
                     bl = unfolded(quad.bottom());
          for (unsigned axis = 0; axis < 2; ++axis) {
            dx[axis] = tr[axis] - tl[axis];
            dy[axis] = bl[axis] - tl[axis];
          }
        } else {
          for (uint32_t axis = 0; axis < spatial_dimensions; ++axis) {
            dx[axis] = read(axis, quad.right()) - read(axis, quad.origin);
            dy[axis] = read(axis, quad.bottom()) - read(axis, quad.origin);
          }
        }
      } else {
        for (uint32_t axis = 0; axis < spatial_dimensions; ++axis) {
          const auto gradient = [&](uint32_t direction) -> double {
            const uint32_t word = read_prefix(gradient_base + direction * gradient_stride +
                                              (fields.gradient16 ? axis / 2 : axis));
            if (fields.gradient16) {
              return util::f16_to_f32(static_cast<uint16_t>(word >> (16 * (axis % 2))));
            }
            return std::bit_cast<float>(word);
          };
          dx[axis] = gradient(0);
          dy[axis] = gradient(1);
        }
      }
      const auto scale = normalized ? extents : std::array<uint32_t, 3>{1, 1, 1};
      if (anisotropic) {
        footprint = rdna_sample_footprint(dx, dy, scale, sampler, resource.perf_mod,
                                          wf.cu().arithmetic_flags());
      } else {
        footprint.lod =
            image_gradient_lod(dx, dy, scale, spatial_dimensions, 0, wf.cu().arithmetic_flags());
      }
      if (rdna) {
        footprint.lod -= resource.base_level;
      }
      lod = footprint.lod;
    }
    // Shader bias has its own fixed-point rounding before footprint addition on RDNA.
    lod += gfx9 ? instruction_bias : image_sample_round_even8(instruction_bias);
    if (std::isnan(lod)) {
      lod = 0;
    } else if (std::isinf(lod)) {
      lod = std::copysign(double(std::numeric_limits<float>::max()), lod);
    }
    double minimum_lod =
        double(std::max(sampler.min_lod_fixed8, resource.min_lod)) / kImageLodFractionScale;
    const double maximum_lod = double(sampler.max_lod_fixed8) / kImageLodFractionScale;
    const int32_t bias = sampler.lod_bias_fixed8;
    lod = image_sample_round_even8(lod) + double(bias) / kImageLodFractionScale;
    // RDNA1 can add the point-mip half step before the descriptor limits.
    const bool preclamp = wf.cu().arch() == IsaFamily::Rdna1 &&
                          mip_filter == ImageMipFilter::Point && sampler.mip_point_preclamp;
    if (preclamp) {
      lod += 0.5;
    }
    if (fields.lod_clamp) {
      // On RDNA the shader minimum takes precedence over the sampler maximum.
      double &lower = rdna ? minimum_lod : lod;
      double operand = read(coordinates, lane);
      if (rdna) {
        // Shader CL maps negative and NaN limits to zero and saturates +Inf.
        operand = std::min(double(std::numeric_limits<float>::max()), std::max(0.0, operand));
      }
      const auto clamped = image_shader_min_lod(lower, operand);
      if (!clamped) {
        return fail(InstructionExecutionError::UnsupportedOperandValue);
      }
      lower = *clamped;
    }
    lod = std::clamp(lod, minimum_lod, std::max(minimum_lod, maximum_lod));
    const bool minifying = lod > 0;
    uint32_t filters = footprint.count;
    if (anisotropic && aniso_min != aniso_mag) {
      if (first_active) {
        quad_minifying = minifying;
        shared_choice = !gradients || fields.coarse_derivatives || uniform_gradients(lane);
      }
      const bool use_min = shared_choice ? quad_minifying : minifying;
      if (!(use_min ? aniso_min : aniso_mag)) {
        filters = 1;
      }
    }
    access->filter_counts[lane] = filters;
    const double requested_lod = resource.base_level + lod;
    lod = mip_filter != ImageMipFilter::None
              ? std::clamp(lod, 0.0, double(resource.last_level - resource.base_level))
              : 0;
    const uint32_t first_level =
        rdna && fields.gather && mode == ImageSampleMode::Zero
            ? resource.base_level
            : resource.base_level +
                  image_selected_mip(lod, preclamp ? ImageMipFilter::None : mip_filter);
    double mip_fraction =
        mip_filter == ImageMipFilter::Linear ? image_sample_fixed8(lod - std::floor(lod)) : 0;
    if (rdna && sampler.perf_mip && resource.perf_mod && mip_fraction) {
      mip_fraction = image_mip_fraction(static_cast<uint32_t>(mip_fraction * 256), sampler.perf_mip,
                                        resource.perf_mod) /
                     256.0;
    }
    // A performance remap can give all the weight to the coarser mip.
    const uint32_t sampled_level = first_level + (rdna && mip_fraction == 1);
    if (state.texel_status) {
      // GFX10 compares the fractional LOD but reports the selected mip.
      const double absolute_lod = rdna ? requested_lod : lod + resource.base_level;
      state.texel_status->lod[lane] =
          static_cast<uint8_t>(rdna ? sampled_level : std::floor(absolute_lod));
      if (fields.lwe && (!rdna || mip_filter != ImageMipFilter::None) &&
          absolute_lod * kImageLodFractionScale < resource.min_lod_warn) {
        state.texel_status->lod_warnings |= uint64_t{1} << lane;
      }
    }
    if (state.image_status) {
      state.image_status->record_sample(lane, mip_filter != ImageMipFilter::None, requested_lod,
                                        sampled_level);
    }
    if (gfx12 && mip_fraction > 0 && mip_fraction < 1) {
      access->mip_blend_mask |= uint64_t{15} << (lane & ~3u);
    }
    const bool linear =
        fields.gather || (minifying ? min_filter : mag_filter) == ImageXyFilter::Linear;
    double layer = layered && has_slice ? read(has_y ? 2 : 1, lane) : 0;
    if (std::isnan(layer)) {
      layer = 0;
    }
    const double lower_layer = std::floor(layer);
    const double layer_fraction = layer - lower_layer;
    const double rounded_layer =
        lower_layer +
        (layer_fraction > 0.5 || (layer_fraction == 0.5 && std::fmod(lower_layer, 2.0) != 0));
    uint32_t array_layer =
        resource.base_array +
        static_cast<uint32_t>(
            std::clamp(rounded_layer, 0.0, double(resource.depth - resource.base_array - 1)));
    uint32_t face = 0, cube_base = 0;
    if (cube) {
      // Sampler cube-array tokens use three low bits for the face. Raw
      // IMAGE_LOAD/STORE instead take a linear face index.
      const uint32_t token = image_sample_cube_token(layer);
      face = std::min(token & 7u, 5u);
      cube_base = resource.base_array +
                  6 * std::min(token >> 3, (resource.depth - resource.base_array - 6) / 6);
      array_layer = cube_base + face;
    }
    if (access->taps.size() < filters * primary_taps) {
      access->taps.resize(filters * primary_taps);
    }
    // The accumulator traverses footprints in reverse. Within a mip it
    // consumes anisotropic samples in increasing order along the major axis.
    for (uint32_t group = 0; group < mip_taps * filters; ++group) {
      const bool second = group >= filters;
      const uint32_t index = filters - 1 - (second ? group - filters : group);
      // Footprints are consumed back to front. GFX12 starts at the finer
      // mip, preserving the high-to-low depth-slice order within each mip.
      const uint32_t mip_tap = second != (gfx12 && rdna_filter && mip_taps == 2);
      const double filter_weight =
          filters == 1 ? 1.0 : image_anisotropic_filter_weight(filters, index);
      const uint32_t level = std::min(resource.last_level, first_level + mip_tap);
      const ImageAddressing *addressing = addresses.get(level);
      if (!addressing) {
        return fail(InstructionExecutionError::UnimplementedInstruction);
      }
      std::array<uint32_t, 3> sizes{std::max(1u, resource.width >> level),
                                    std::max(1u, resource.height >> level),
                                    std::max(1u, resource.depth >> level)};
      std::array<double, 3> origins{}, fractions{};
      for (uint32_t axis = 0; axis < filter_dimensions; ++axis) {
        double value = axis < spatial_dimensions ? read(axis, lane) : 0;
        if (std::isnan(value)) {
          value = 0;
        } else if (std::isinf(value)) {
          value = std::copysign(double(std::numeric_limits<float>::max()), value);
        }
        if (filters > 1) {
          const double position = double(index) - 0.5 * (filters - 1);
          value = image_sample_coordinate(value, position * footprint.step[axis]);
        }
        if (!(rdna && cube) && wrap[axis] <= ImageClamp::Mirror && std::abs(value) >= 0x1p32) {
          value = std::fmod(value, double(normalized ? 1 : sizes[axis]) *
                                       (wrap[axis] == ImageClamp::Mirror ? 2 : 1));
        }
        if (cube) {
          value -= 1.0;
        }
        value *= normalized ? sizes[axis] : 1;
        // With TRUNC_COORD the GFX10 sampler drops fractional bits before
        // applying offsets or addressing, including on the negative side.
        if (rdna && truncates_linear && truncate_coordinates && linear) {
          value = std::floor(value * 256) / 256;
        }
        const uint32_t encoded_offset = (offset >> (axis * 8)) & 0x3fu;
        if (rdna && cube) {
          value = std::clamp(value, 0., double(linear ? sizes[axis] : sizes[axis] - 1));
        } else {
          value += static_cast<int32_t>(encoded_offset ^ 32u) - 32;
        }
        value = image_half_border_coordinate(value, sizes[axis], wrap[axis], linear);
        const double center =
            horizontal ? (axis == 0 ? (spatial_taps - 1) * 0.5 : 0.0) : (linear ? 0.5 : 0.0);
        const double position =
            arch_is_rdna(wf.cu().arch()) && fields.gather && !truncate_coordinates
                ? image_sample_round_even8(value - center)
                : value - center;
        origins[axis] =
            std::floor(!linear && !truncate_coordinates ? image_sample_fixed8(position) : position);
        fractions[axis] = linear ? image_sample_round_even8(position - origins[axis]) : 0;
        // GFX10 centers a short mip row inside a horizontal gather when
        // both endpoints are outside it. Odd padding goes on the right.
        if (rdna && horizontal && axis == 0 && sizes[0] < spatial_taps / 2 && origins[0] < 0 &&
            origins[0] + spatial_taps > sizes[0]) {
          origins[0] = -double((spatial_taps - sizes[0]) / 2);
        }
        // Duplicate texels collapse before interpolation. image_sample_values
        // returns a lone weight-1 tap's raw payload to preserve signed zero;
        // GFX12 fractional-mip quads explicitly disable that shortcut.
        const std::optional<uint32_t> lower =
            image_sample_coordinate(origins[axis], sizes[axis], wrap[axis]);
        if (!seamless_cube && lower &&
            lower == image_sample_coordinate(origins[axis] + 1, sizes[axis], wrap[axis])) {
          fractions[axis] = 0;
        }
      }
      const uint32_t corner = rdna_filter && seamless_cube && linear && !horizontal &&
                                      (origins[0] < 0 || origins[0] >= sizes[0] - 1) &&
                                      (origins[1] < 0 || origins[1] >= sizes[1] - 1)
                                  ? (origins[0] >= 0) + 2 * (origins[1] >= 0)
                                  : 4;
      for (uint32_t tap = 0; tap < spatial_taps; ++tap) {
        auto &destination = access->taps[group * spatial_taps + tap];
        double weight =
            mip_filter == ImageMipFilter::Linear ? (mip_tap ? mip_fraction : 1 - mip_fraction) : 1;
        std::array<uint32_t, 3> coordinate{};
        bool border = false;
        for (uint32_t axis = 0; axis < filter_dimensions; ++axis) {
          const bool upper = (tap >> axis) & 1;
          weight *= upper ? fractions[axis] : 1 - fractions[axis];
          const std::optional<uint32_t> selected = image_sample_coordinate(
              origins[axis] + (fields.horizontal ? (axis == 0 ? tap : 0) : upper), sizes[axis],
              wrap[axis]);
          border |= !selected;
          coordinate[axis] = selected.value_or(0);
        }
        if (fields.gather) {
          weight = 1;
        }
        destination.weights[lane] = weight * filter_weight;
        if (tap == corner && corner < 4) {
          destination.missing_corner_mask |= uint64_t{1} << lane;
          continue;
        }
        if (weight == 0) {
          continue;
        }
        uint32_t z = layered ? array_layer : volume ? coordinate[2] : 0;
        if (seamless_cube) {
          const double x = origins[0] + (fields.horizontal ? tap : (tap & 1u));
          const double y = origins[1] + (fields.horizontal ? 0 : ((tap >> 1) & 1u));
          const double edge = sizes[0] - 1;
          const double cx = std::clamp(x, 0.0, edge), cy = std::clamp(y, 0.0, edge);
          if (corner_blend && x != cx && y != cy) {
            destination.weights[lane] = weight / 3;
            for (uint32_t i = 1; i <= 2; ++i) {
              const auto texel = image_cube_texel(face, i == 1 ? x : cx, i == 1 ? cy : y, sizes[0]);
              auto &extra = access->taps[i * primary_taps + mip_tap * spatial_taps + tap];
              extra.weights[lane] = weight / 3;
              extra.addresses[lane] = addr_calc::buffer_virtual_address(
                  addresses.address(*addressing, texel.x, texel.y, cube_base + texel.face, lane,
                                    i * primary_taps + mip_tap * spatial_taps + tap));
              extra.lane_mask |= uint64_t{1} << lane;
            }
            coordinate = {static_cast<uint32_t>(cx), static_cast<uint32_t>(cy), 0};
          } else {
            const auto texel = image_cube_texel(face, x, y, sizes[0]);
            coordinate = {texel.x, texel.y, 0};
            z = cube_base + texel.face;
          }
        } else if (border) {
          // A packed GFX10 gather reads border bytes as zero, irrespective
          // of the normalized sampler's predefined border color.
          destination.border_mask |= uint64_t{1} << lane;
          continue;
        }
        if (!addresses.contains(*addressing, coordinate[0], storage_has_y ? coordinate[1] : 0, z)) {
          return fail(InstructionExecutionError::UnsupportedOperandValue);
        }
        const uint64_t address =
            addresses.address(*addressing, coordinate[0], storage_has_y ? coordinate[1] : 0, z,
                              lane, group * spatial_taps + tap);
        destination.addresses[lane] = addr_calc::buffer_virtual_address(address);
        destination.lane_mask |= uint64_t{1} << lane;
        state.lane_mask |= uint64_t{1} << lane;
      }
    }
  }

  access->mip_blend_mask &= state.exec_mask;
  state.per_lane_addr = access->taps.front().addresses;
  state.image_sample = std::move(access);
  return util::Result::success();
}

} // namespace rocjitsu::amdgpu
