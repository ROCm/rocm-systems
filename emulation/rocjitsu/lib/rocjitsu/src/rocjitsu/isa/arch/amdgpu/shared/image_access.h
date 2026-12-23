// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/buffer_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_resource.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/buffer_format.h"
#include "rocjitsu/vm/amdgpu/cu/image_addressing.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include "util/result.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>

namespace rocjitsu::amdgpu {

/// An ordinary T# can reference sparse storage with MIN_LOD_WARN set to zero.
inline bool image_may_have_sparse_pages(const Wavefront &wave) {
  if (!wave.address_space()) {
    return false;
  }
  const auto vm = wave.snapshot_vm_access();
  if (!vm || !vm->info().ready) {
    return true;
  }
  const auto ranges = vm->nonresident_prt_ranges();
  return ranges && !ranges->empty();
}

/// @brief Encoded image access controls and coordinate VGPR selectors.
struct ImageFields {
  uint32_t dmask = 0;
  uint32_t dim = 0;
  bool a16 = false;
  bool d16 = false;
  bool r128 = false;
  bool tfe = false;
  bool lwe = false;
  bool da = false;
  bool unorm = false;
  bool mip = false;    ///< The address tuple includes a view-relative mip level.
  bool gather = false; ///< Return four selected texel components.
  bool gradient16 = false;
  bool coarse_derivatives = false;
  bool offset = false;
  bool lod_bias = false;
  bool lod_clamp = false;
  bool compare = false;
  bool horizontal = false;
  uint8_t packed_texels = 0;
  uint32_t pixels = 0;    // Packed/raw and horizontal multi-texel load/store family.
  bool msaa_load = false; // GFX10.3 multi-fragment single-channel load.
  bool raw = false;
  bool sign_extend = false;
};

/// GET_LOD packs selected channels into consecutive registers. Z and W return
/// zero on GFX10/11/12, as does the single register of a dropped query.
inline void write_image_lod(RegisterAccess &regs, uint32_t dst, uint32_t lane, uint32_t mask,
                            float clamped, float raw) {
  if (!mask) {
    regs.write_vgpr(dst, lane, 0);
    return;
  }
  const std::array<float, 4> result{clamped, raw, 0, 0};
  for (uint32_t component = 0; component < result.size(); ++component) {
    if (mask & (1u << component)) {
      regs.write_vgpr(dst++, lane, std::bit_cast<uint32_t>(result[component]));
    }
  }
}

/// Resolve each coordinate word independently, including VGPR0 substitution on GFX10 LOD queries.
inline bool resolve_image_coordinates(const Wavefront &wf, ImageAddressRegisters &addresses,
                                      uint32_t count, bool gfx10_query = false) {
  if (count > addresses.size()) {
    return false;
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (addresses[i] < wf.num_vgprs()) {
      continue;
    }
    if (!gfx10_query && !has_gfx11_plus_image_operands(wf.cu().arch())) {
      return false;
    }
    addresses[i] = gfx115_source_vgpr(addresses[i], wf.num_vgprs());
  }
  return true;
}

/// @brief Prepare and base-check each mip once per image instruction.
class ImageMipAddressCache {
public:
  ImageMipAddressCache(ImageAddressConfig config, ImageLayout layout, uint64_t base,
                       VectorMemState::BlockCompressedImage *bc = nullptr)
      : config_(config), layout_(layout), base_(base), bc_(bc) {
    layout_.block_compressed = layout_.block_compressed || bc_ != nullptr;
  }

  bool contains(const ImageAddressing &addressing, unsigned x, unsigned y, unsigned z) const {
    return addressing.contains(bc_ ? x / 4 : x, bc_ ? y / 4 : y, z);
  }

  uint64_t address(const ImageAddressing &addressing, unsigned x, unsigned y, unsigned z,
                   unsigned lane, unsigned tap = 0, unsigned sample = 0) {
    if (!bc_) {
      return addressing.byte_address(base_, x, y, z, sample);
    }
    if (bc_->texels.size() <= tap) {
      bc_->texels.resize(tap + 1);
    }
    bc_->texels[tap][lane] = (x % 4) + (y % 4) * 4;
    return addressing.byte_address(base_, x / 4, y / 4, z);
  }

  const ImageAddressing *get(uint32_t level) {
    if (level >= levels_.size()) {
      return nullptr;
    }
    std::optional<ImageAddressing> &slot = levels_[level];
    if (!slot) {
      slot = ImageAddressing::prepare(config_, layout_, level);
      if (!slot || !slot->has_supported_base(base_)) {
        slot.reset();
        return nullptr;
      }
    }
    return &*slot;
  }

private:
  ImageAddressConfig config_;
  ImageLayout layout_;
  uint64_t base_;
  VectorMemState::BlockCompressedImage *bc_;
  std::array<std::optional<ImageAddressing>, kMaxImageMipLevels> levels_;
};

/// R128 omits the tail of the descriptor. Multisample surfaces support texel
/// transfers, but do not supply a mip chain for sampling or LOD queries.
inline bool image_supports_resource_type(uint32_t type, bool r128, bool sampled) {
  return (!r128 || type == kImage1d || type == kImage2d || type == kImage2dMsaa) &&
         (!sampled || type < kImage2dMsaa);
}

/// @brief Decode and qualify the descriptor and return its formatted-transfer state.
/// @returns A zero-width resource for an unbacked descriptor, null type, or INVALID
/// format. The instruction completes with an empty memory request in those cases.
inline util::FailureOr<ImageResource>
prepare_image_resource(Wavefront &wf, VectorMemState &state, uint32_t resource_reg,
                       ImageFields fields, bool result_in_range = true, bool sampled = false) {
  const auto fail = [&](InstructionExecutionError error) {
    wf.report_instruction_execution_error(error);
    return util::Result::failure();
  };
  state.wf_size = wf.wf_size();
  state.wg_id = wf.wg_id();
  state.wf_id = wf.wf_id();
  state.exec_mask = result_in_range ? wf.exec() : 0;
  state.lane_mask = 0;
  state.per_lane_addr.fill(0);
  state.num_elems = 1;
  state.elem_size = 1;
  state.buffer_d16 = fields.d16;
  state.buffer_components = static_cast<uint32_t>(std::popcount(fields.dmask & 15u));
  const rocjitsu::IsaFamily arch = wf.cu().arch();
  if (!arch_has_image_memory_instructions(arch)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  const bool gfx9 = arch_is_cdna_4_or_lower(arch);
  state.buffer_format_encoding = gfx9                                 ? BufferFormatEncoding::Gfx9
                                 : arch == rocjitsu::IsaFamily::Rdna1 ? BufferFormatEncoding::Rdna1
                                 : arch == rocjitsu::IsaFamily::Rdna2 ? BufferFormatEncoding::Rdna2
                                 : arch == IsaFamily::Cdna5 ? BufferFormatEncoding::Gfx1250
                                                            : BufferFormatEncoding::Gfx11;
  const bool gfx10 = arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  const bool vimage = arch == IsaFamily::Rdna4 && !sampled;
  const bool vimage_tfe = vimage && fields.tfe;
  if (!gfx10 && ((!vimage && (fields.r128 || fields.tfe)) || fields.lwe)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  if (state.buffer_components == 0 ||
      ((!state.is_load || state.atomic_op != AtomicOp::NONE) && !fields.unorm) ||
      (fields.raw && fields.d16)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  state.check_texel_residency = gfx10 || (has_gfx11_plus_image_operands(arch) && !state.is_load &&
                                          state.atomic_op == AtomicOp::NONE);
  // GFX12 returning atomics pass result_in_range separately. Even when
  // vector work is suppressed they still consume the scalar descriptor.
  const bool gfx12_load = arch == IsaFamily::Rdna4 && state.atomic_op == AtomicOp::NONE;
  if (state.is_load && (gfx10 || gfx12_load)) {
    const bool status = fields.tfe || (sampled && fields.lwe);
    uint32_t count = fields.gather && !fields.packed_texels ? 4u : state.buffer_components;
    if (fields.d16) {
      count = (count + 1) / 2;
    }
    if (atomic_uses_two_sources(state.atomic_op)) {
      count /= 2;
    }
    // VDATA and the optional trailing status are one architectural result.
    if (!wf.vgpr_alloc().contains(state.dst_reg_base, count + status)) {
      state.exec_mask = 0;
      // GFX10.3 still consumes the scalar descriptor of an issued memory instruction.
      if (arch != rocjitsu::IsaFamily::Rdna2) {
        return ImageResource{};
      }
    }
    // VIMAGE uses ImageFeedback below for sparse writeback.
    if (!vimage && status && state.exec_mask) {
      state.texel_status = std::make_unique<TexelStatus>();
      state.texel_status->report_failure = fields.tfe;
    }
  }

  const uint32_t descriptor_words = fields.r128 ? 4 : 8;
  if (!scalar_selector_range_is_backed(wf, resource_reg, descriptor_words)) {
    return ImageResource{};
  }

  std::array<uint32_t, 8> words{};
  for (uint32_t i = 0; i < descriptor_words; ++i) {
    words[i] = read_scalar_selector(wf, resource_reg + i);
  }
  const ImageResource resource = decode_image_resource(words, arch, fields.r128);
  if (!gfx9 && !gfx10 && (state.is_load || state.atomic_op != AtomicOp::NONE) && state.exec_mask &&
      !state.image_status &&
      (resource.min_lod_warn || image_may_have_sparse_pages(wf) || vimage_tfe)) {
    state.image_status = std::make_unique<ImageFeedback>();
    state.image_status->warning_threshold = resource.min_lod_warn;
    state.image_status->tfe = vimage_tfe && state.is_load;
  }
  const bool msaa = resource.type == kImage2dMsaa || resource.type == kImage2dMsaaArray;

  if (resource.type < kImage1d || resource.data_format == 0) {
    return ImageResource{};
  }

  const bool gfx12_msaa =
      arch == IsaFamily::Rdna4 && msaa && resource.last_level && state.atomic_op == AtomicOp::NONE;
  if (!gfx10 && !gfx12_msaa && (msaa || (!gfx9 && fields.dim >= kImageDim2dMsaa))) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  if (!image_supports_resource_type(resource.type, fields.r128, sampled) ||
      (msaa && (fields.mip || fields.pixels || resource.base_level || resource.last_level > 3 ||
                fields.dim + kImage1d != resource.type)) ||
      (!msaa && (fields.msaa_load || fields.dim >= kImageDim2dMsaa) && gfx10)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }

  if (resource.compressed || resource.base_level > resource.last_level ||
      (!msaa && resource.last_level > resource.max_level) ||
      resource.max_level >= kMaxImageMipLevels) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }

  // Descriptor-only RESINFO supports UAV3D views; memory accesses to
  // those views and scaled GFX11/12 resources remain unqualified.
  if (resource.uav3d || resource.depth_scale || resource.height_scale || resource.width_scale) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }

  // DMASK packs supplied shader components into consecutive registers (or
  // halves for D16). Loads compact their selectors to produce that tuple.
  // RDNA stores retain the descriptor's shader-component slots and scatter
  // their packed inputs back into those slots before applying the full
  // mapping. CDNA2 retains its compacted-selector store behavior.
  const uint32_t descriptor_selectors = resource.selectors;
  if (state.is_load || gfx9) {
    uint32_t selectors = 0;
    for (uint32_t component = 0, packed = 0; component < 4; ++component) {
      if (fields.dmask & (1u << component)) {
        selectors |= ((descriptor_selectors >> (3 * component)) & 7) << (3 * packed++);
      }
    }
    state.buffer_selectors = selectors;
  } else {
    state.buffer_selectors = descriptor_selectors;
    state.image_store_component_mask = fields.dmask & 15u;
  }

  // The six-bit image DFMT must fit the buffer decoder's four-bit packed key.
  if (gfx9 && resource.data_format > 15) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  state.buffer_format = resource.data_format | (resource.num_format << 4);
  state.image_srgb = false;
  constexpr uint32_t kGfx9SrgbNumberFormat = 9;
  if (gfx9 && fields.raw) {
    // PCK and integer image atomics use the descriptor's texel width but
    // bypass numeric conversion, including sRGB and signed interpretation.
    state.buffer_format = resource.data_format | (4u << 4);
  } else if (gfx9 && resource.num_format == kGfx9SrgbNumberFormat) {
    state.image_srgb = true;
    state.buffer_format = resource.data_format; // Decode channels as UNORM first.
  } else if (!gfx9) {
    state.buffer_format = image_srgb_storage_format(resource.data_format, gfx10);
    state.image_srgb = state.buffer_format != resource.data_format;
  }
  if (gfx10 && !state.is_load && !fields.raw && !fields.pixels &&
      state.atomic_op == AtomicOp::NONE &&
      (state.buffer_format == 137 || (state.buffer_format >= 141 && state.buffer_format <= 144))) {
    // Formatted stores to 4_4 and 8_24 / 24_8 leave memory untouched.
    return ImageResource{};
  }
  if (state.image_srgb && !state.is_load && !fields.raw) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  const util::FailureOr<bool> format = prepare_image_format(state);
  if (state.image_bc &&
      (!state.is_load || fields.raw || msaa || state.atomic_op != AtomicOp::NONE)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  // Buffer decoder failure does not imply an illegal image format: images
  // also support formats such as SRGB that the buffer table does not model.
  if (format.failed()) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  if (!format.value()) {
    return ImageResource{};
  }
  if (state.is_load && !gfx9 && !fields.raw) {
    state.buffer_selectors =
        state.decoded_buffer_format.wrap_load_selectors(state.buffer_selectors);
  }

  const bool layered_view = (gfx10 || gfx12_msaa || (sampled && !gfx9)) &&
                            (resource.type == kImage1dArray || resource.type == kImage2dArray ||
                             resource.type == kImage2dMsaaArray || resource.type == kImageCube);
  if (resource.linked_resource || (!layered_view && resource.type == kImageCube) ||
      (resource.type > kImage2dArray && !msaa) || resource.array_pitch ||
      (resource.base_array && !layered_view) ||
      (layered_view && resource.base_array >= resource.depth)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }

  if (!gfx10 && !gfx9 && fields.raw) {
    state.image_srgb = false;
    auto &raw = state.decoded_buffer_format;
    raw = {};
    raw.number = fields.sign_extend ? BufferNumberFormat::Sint : BufferNumberFormat::Uint;
    state.buffer_selectors = 0;
    for (unsigned channel = 0, packed = 0; channel < 4; ++channel) {
      raw.widths[channel] =
          state.elem_size > channel * 4 ? std::min(4u, state.elem_size - channel * 4) * 8 : 0;
      if (fields.dmask & (1u << channel)) {
        state.buffer_selectors |= (4u + channel) << (3 * packed++);
      }
    }
    state.image_store_component_mask = fields.dmask;
  }
  // CDNA2 preserves its legacy compacted-selector acceptance; only RDNA's
  // full-selector/scatter path requires a qualified inverse mapping.
  if (!gfx9 && !state.is_load && !fields.raw && state.atomic_op == AtomicOp::NONE &&
      !image_store_selectors_supported(state.decoded_buffer_format, descriptor_selectors,
                                       arch_is_rdna(arch))) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }

  return resource;
}

/// @brief Prepare IMAGE_LOAD/STORE with optional view-relative mip operands for the vector memory
/// pipeline.
/// @details The descriptor selects format, bounds, row pitch and tiling;
/// coordinates may come from a consecutive tuple or NSA VGPRs.
inline util::Result prepare_image_access(Wavefront &wf, VectorMemState &state,
                                         uint32_t resource_reg, ImageAddressRegisters vaddr,
                                         ImageFields fields, bool result_in_range = true) {
  const auto fail = [&](InstructionExecutionError error) {
    wf.report_instruction_execution_error(error);
    return util::Result::failure();
  };
  const util::FailureOr<ImageResource> prepared =
      prepare_image_resource(wf, state, resource_reg, fields, result_in_range);
  if (prepared.failed()) {
    return util::Result::failure();
  }
  const rocjitsu::IsaFamily arch = wf.cu().arch();
  const bool gfx9 = arch_is_cdna_4_or_lower(arch);
  const bool gfx10 = arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  const ImageResource &resource = prepared.value();
  if (fields.msaa_load && resource.width) {
    // GFX10.3 ignores DST_SEL. Depth/stencil formats deliver their 24-bit
    // depth or 8-bit stencil according to the numeric format. Other
    // multichannel formats return zeros.
    const auto format = state.buffer_format;
    if (state.decoded_buffer_format.widths[1] && !(format >= 141 && format <= 144)) {
      state.buffer_selectors = 0;
      return util::Result::success();
    }
    state.image_sample = std::make_unique<ImageSampleAccess>();
    state.image_sample->taps.resize(4);
    state.image_sample->transfer.emplace(fields.dmask, 1, false, false);
    state.buffer_selectors = format == 142 || format == 143 ? 5 : 4;
  }
  const bool horizontal_group = gfx10 && fields.pixels > 1;
  if (fields.pixels && resource.width) {
    const uint32_t slots = fields.raw ? (state.elem_size + 3) / 4
                                      : std::count_if(state.decoded_buffer_format.widths.begin(),
                                                      state.decoded_buffer_format.widths.end(),
                                                      [](auto width) { return width != 0; });
    if (slots == 0 || slots * fields.pixels > 4 || (fields.raw && fields.d16)) {
      return fail(InstructionExecutionError::UnsupportedOperandValue);
    }
    if (horizontal_group && state.elem_size * fields.pixels > 4) {
      // Only GFX10 groups that fit in one storage DWORD are qualified.
      return fail(InstructionExecutionError::UnimplementedInstruction);
    }
    // A multi-DWORD texel uses one request per word. A GFX10 raw store
    // writes the whole texel and zero-fills words omitted by DMASK.
    state.image_sample = std::make_unique<ImageSampleAccess>();
    state.image_sample->horizontal = true;
    state.image_sample->taps.resize(fields.pixels * (fields.raw ? slots : 1));
    state.image_sample->transfer.emplace(fields.dmask, fields.raw ? 1u : slots, fields.raw,
                                         fields.sign_extend);
    state.buffer_selectors = resource.selectors;
    if (horizontal_group && fields.raw && fields.dmask != 1) {
      // PCK2/PCK4 use X for the entire group. Other masks suppress the request.
      return util::Result::success();
    }
    if (gfx10 && !fields.raw) {
      // BY2/BY4 convert the full horizontal group in memory channel order.
      // An incomplete mask returns zero on load and drops the store.
      constexpr uint32_t identity = 4u | (5u << 3) | (6u << 6) | (7u << 9);
      state.buffer_selectors = identity & ((1u << (3 * slots)) - 1);
      if (fields.dmask != (1u << (slots * fields.pixels)) - 1) {
        return util::Result::success();
      }
    }
  }
  if (!resource.width) {
    return util::Result::success();
  }
  const uint64_t exec = state.exec_mask;
  const ImageCoordinateShape shape = image_coordinate_shape(resource.type, fields.da || !gfx9);
  const bool msaa = resource.type >= kImage2dMsaa;
  const bool layered = shape.layered || resource.type == kImage2dMsaaArray;
  // Execution consumes the spatial prefix selected by the resource type,
  // which can be shorter than the DIM-encoded coordinate list. The compatibility
  // checks below require DIM to supply enough coordinates, not an equal count;
  // for example, a 2D resource with 2D_ARRAY DIM uses X/Y and ignores layer.
  const bool has_y = shape.has_y;
  const bool has_slice = shape.has_slice || resource.type == kImage2dMsaaArray;
  const uint32_t slice_coordinate =
      image_transfer_slice_coordinate(resource.type, fields.dim, gfx9, has_y);
  const uint32_t coordinates =
      image_transfer_coordinate_count(resource.type, has_y, has_slice, slice_coordinate);
  if (!gfx9) {
    const uint32_t dim = fields.dim & 7u;
    if (!image_dim_has_resource_layer(dim, resource.type)) {
      return fail(InstructionExecutionError::UnimplementedInstruction);
    }
    uint32_t dim_spatial_coordinates = 0;
    switch (dim) {
    case kImageDim1d:
    case kImageDim1dArray:
      dim_spatial_coordinates = 1;
      break;
    case kImageDimCube:
    case kImageDim2dMsaa:
    case kImageDim2dMsaaArray:
    case kImageDim2d:
    case kImageDim2dArray:
      dim_spatial_coordinates = 2;
      break;
    case kImageDim3d:
      dim_spatial_coordinates = 3;
      break;
    default:
      return fail(InstructionExecutionError::UnimplementedInstruction);
    }
    // CLR accesses thin 3D copies with a 2D_ARRAY instruction. Both it and
    // 3D DIM supply X/Y plus the slice coordinate consumed by that resource.
    const uint32_t resource_spatial_coordinates = has_y ? 2 : 1;
    const uint32_t dim_coordinates = image_coordinate_count(dim);
    if (dim_spatial_coordinates < resource_spatial_coordinates || dim_coordinates < coordinates) {
      return fail(InstructionExecutionError::UnimplementedInstruction);
    }
  }
  const uint32_t mip_coordinate = gfx9 ? coordinates : image_coordinate_count(fields.dim);
  const uint32_t inputs = fields.mip ? mip_coordinate + 1 : coordinates;
  const uint32_t registers = fields.a16 ? (inputs + 1) / 2 : inputs;
  if (!resolve_image_coordinates(wf, vaddr, registers)) {
    return fail(InstructionExecutionError::UnsupportedOperandValue);
  }
  RegisterAccess regs(wf);
  const uint32_t depth = layered || resource.type == kImage3d ? resource.depth : 1;
  const ImageLayout layout{.width = resource.width,
                           .height = has_y ? resource.height : 1u,
                           .depth = depth,
                           .pitch = resource.layout_pitch(arch, /*sample_2d=*/false),
                           .element_bytes = state.elem_size,
                           .swizzle_mode = resource.swizzle_mode,
                           .dimensions = resource.type == kImage3d ? 3u
                                         : has_y                   ? 2u
                                                                   : 1u,
                           .mip_levels = msaa ? 1u : resource.max_level + 1,
                           .samples = msaa ? 1u << resource.last_level : 1u};
  ImageMipAddressCache addresses(wf.cu().image_address_config(), layout, resource.base,
                                 state.image_bc.get());
  if (!addresses.get(resource.base_level)) {
    return fail(InstructionExecutionError::UnimplementedInstruction);
  }
  for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
    if (!(exec & (uint64_t{1} << lane))) {
      continue;
    }
    std::array<uint32_t, 4> coords{};
    for (uint32_t i = 0; i < inputs; ++i) {
      const uint32_t reg = vaddr[fields.a16 ? i / 2 : i];
      const uint32_t bits =
          regs.read_vgpr(wf.vgpr_alloc().base + reg, lane,
                         image_coordinate_component_bytes(i, !gfx9 && fields.a16));
      coords[i] = fields.a16 ? static_cast<uint16_t>(bits >> (16 * (i % 2))) : bits;
    }
    const uint32_t x = coords[0];
    const uint32_t y = has_y ? coords[1] : 0;
    const uint32_t relative_slice = has_slice ? coords[slice_coordinate] : 0;
    if (layered && relative_slice >= depth - resource.base_array) {
      continue;
    }
    const uint32_t slice = relative_slice + (layered ? resource.base_array : 0);
    const uint64_t level64 =
        uint64_t{resource.base_level} + (fields.mip ? coords[mip_coordinate] : 0);
    if (level64 > resource.last_level) {
      continue;
    }
    const uint32_t level = level64;
    if (state.texel_status) {
      state.texel_status->lod[lane] = level;
    }
    if (state.image_status) {
      state.image_status->levels[lane] = level;
    }
    if (x >= std::max(1u, resource.width >> level) || y >= std::max(1u, resource.height >> level) ||
        slice >= (resource.type == kImage3d ? std::max(1u, depth >> level) : depth)) {
      continue;
    }
    const ImageAddressing *addressing = addresses.get(level);
    if (!addressing) {
      return fail(InstructionExecutionError::UnimplementedInstruction);
    }
    if (!addresses.contains(*addressing, x, y, slice)) {
      continue;
    }
    const uint32_t sample = msaa ? coords[coordinates - 1] : 0;
    if (sample >= layout.samples && !fields.msaa_load) {
      continue;
    }
    if (fields.msaa_load) {
      // DMASK selects fragments from an aligned group of four. Two-sample
      // surfaces repeat the pair. An oversized index selects the last group.
      const uint32_t first = std::min(sample, layout.samples - 1) & ~3u;
      for (uint32_t i = 0; i < 4; ++i) {
        if (!(fields.dmask & (1u << i))) {
          continue;
        }
        auto &tap = state.image_sample->taps[i];
        const uint32_t fragment = (first + i) & (layout.samples - 1);
        tap.addresses[lane] = addr_calc::buffer_virtual_address(
            addressing->byte_address(resource.base, x, y, slice, fragment));
        tap.lane_mask |= uint64_t{1} << lane;
        state.lane_mask |= uint64_t{1} << lane;
      }
    } else if (fields.pixels) {
      const auto &transfer = *state.image_sample->transfer;
      const uint32_t local_mask = (1u << transfer.slots_per_texel) - 1;
      const uint32_t taps_per_pixel = state.image_sample->taps.size() / fields.pixels;
      const bool issue_all_words = horizontal_group || (gfx10 && fields.raw && !state.is_load);
      const uint32_t width = std::max(1u, resource.width >> level);
      uint32_t first = x;
      uint32_t count = std::min<uint32_t>(fields.pixels, width - x);
      if (horizontal_group) {
        // Bounds apply to the original group, even when the load aligns X
        // down. Stores start at X and stop at the end of its storage DWORD.
        if (count != fields.pixels) {
          continue;
        }
        if (state.is_load) {
          first &= ~(count - 1);
        } else {
          const uint32_t per_word = 4 / state.elem_size;
          count = std::min(count, per_word - x % per_word);
        }
      }
      for (unsigned pixel = 0; pixel < count; ++pixel) {
        if (!addresses.contains(*addressing, first + pixel, y, slice)) {
          continue;
        }
        const uint64_t base = addresses.address(*addressing, first + pixel, y, slice, lane, pixel);
        for (unsigned word = 0; word < taps_per_pixel; ++word) {
          const unsigned index = pixel * taps_per_pixel + word;
          if (!issue_all_words &&
              !(fields.dmask & (local_mask << (index * transfer.slots_per_texel)))) {
            continue;
          }
          auto &tap = state.image_sample->taps[index];
          tap.addresses[lane] = addr_calc::buffer_virtual_address(base + word * 4u);
          tap.lane_mask |= uint64_t{1} << lane;
          state.lane_mask |= uint64_t{1} << lane;
        }
      }
    } else {
      const uint64_t address = addresses.address(*addressing, x, y, slice, lane, 0, sample);
      state.per_lane_addr[lane] = addr_calc::buffer_virtual_address(address);
      state.lane_mask |= uint64_t{1} << lane;
    }
  }
  if (gfx10 && fields.raw) {
    state.elem_size = std::min(4u, state.elem_size);
  }
  return util::Result::success();
}

enum class ImageAtomicRegisters {
  Allocated,    ///< The entire source tuple must fit the wave allocation.
  SubstituteV0, ///< Each source DWORD outside the allocation reads v0.
  Backed        ///< Read the physical backing without an allocation check.
};

/// The atomic opcode and DMASK encode the texel width independently of the descriptor.
constexpr unsigned image_atomic_texel_bytes(AtomicOp op, uint32_t dmask, bool require_32) {
  const bool compare = atomic_uses_two_sources(op);
  if (dmask == (compare ? 0x3u : 0x1u)) {
    return 4;
  }
  return !require_32 && dmask == (compare ? 0xfu : 0x3u) ? 8 : 0;
}

/// Capture lane-major raw operands for an image atomic. DMASK covers both
/// halves of a compare-swap tuple. Only an unbound descriptor omits its format.
inline util::Result capture_image_atomic_words(Wavefront &wave, VectorMemState &state,
                                               uint32_t data_base, uint32_t dmask, bool require_32,
                                               ImageAtomicRegisters policy) {
  const auto fail = [&] {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return util::Result::failure();
  };
  const unsigned words = std::popcount(dmask);
  const unsigned bytes = image_atomic_texel_bytes(state.atomic_op, dmask, require_32);
  if (!bytes || (state.buffer_format && state.elem_size != bytes)) {
    return fail();
  }
  state.elem_size = bytes;
  state.buffer_components = 0;
  if (!state.lane_mask) {
    return util::Result::success();
  }
  state.store_data.resize(wave.wf_size() * words * sizeof(uint32_t));
  RegisterAccess registers(wave);
  if (policy != ImageAtomicRegisters::SubstituteV0) {
    if (policy == ImageAtomicRegisters::Allocated &&
        !wave.vgpr_alloc().contains(data_base, words)) {
      return fail();
    }
    const auto source = registers.read_vgpr_region(data_base, words, state.lane_mask);
    if (!source.valid()) {
      return fail();
    }
    return source.copy_dwords_lane_major(state.store_data, state.lane_mask);
  }
  const unsigned first = data_base - wave.vgpr_alloc().base;
  for (uint64_t lanes = state.lane_mask; lanes; lanes &= lanes - 1) {
    const unsigned lane = std::countr_zero(lanes);
    for (unsigned word = 0; word < words; ++word) {
      const auto reg = gfx115_source_vgpr(first + word, wave.num_vgprs());
      const auto value = registers.read_vgpr(wave.vgpr_alloc().base + reg, lane);
      std::memcpy(state.store_data.data() + (lane * words + word) * sizeof(value), &value,
                  sizeof(value));
    }
  }
  return util::Result::success();
}

/// GFX10 image atomics use the FP32 denormal control for both texel widths.
inline util::Result capture_image_atomic(Wavefront &wave, VectorMemState &state, uint32_t vdata,
                                         uint32_t dmask, bool unorm, bool d16) {
  if (!unorm || d16) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return util::Result::failure();
  }
  const bool floating = atomic_is_floating_point(state.atomic_op);
  if (floating) {
    state.atomic_denorm_mode = wave.fp_denorm_mode_f32();
    state.atomic_legacy_minmax = false;
    state.atomic_minmax_snan_wins = true;
  }
  return capture_image_atomic_words(wave, state, wave.vgpr_alloc().base + vdata, dmask, false,
                                    ImageAtomicRegisters::Allocated);
}

/// Snapshot raw shader DWORDs without applying the normal typed-store saturation or swizzle.
inline void capture_packed_image_store(Wavefront &wf, VectorMemState &d, uint32_t base) {
  const unsigned texel_words = (d.elem_size + 3) / 4;
  d.buffer_components = std::popcount(d.image_store_component_mask & ((1u << texel_words) - 1));
  d.buffer_selectors = 0xfac; // Identity XYZW selectors for raw DWORDs.
  capture_buffer_format_store(wf, d, base, /*raw=*/true);
}

/// Image atomics share typed image coordinates but exchange raw words with VDATA.
/// RDNA4 ISA §10.4.2 requires a nonzero DMASK to supply the atomic payload.
inline util::Result prepare_gfx12_image_atomic(Wavefront &wf, VectorMemState &d, uint32_t resource,
                                               const ImageAddressRegisters &coords,
                                               ImageFields fields) {
  if (fields.d16 || fields.r128) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnimplementedInstruction);
    return util::Result::failure();
  }
  const bool compare = atomic_uses_two_sources(d.atomic_op);
  const unsigned result_words = std::popcount(fields.dmask) / (compare ? 2u : 1u);
  const bool result_in_range =
      !d.is_load || wf.vgpr_alloc().contains(d.dst_reg_base, result_words + fields.tfe);
  if (prepare_image_access(wf, d, resource, coords, fields, result_in_range).failed()) {
    return util::Result::failure();
  }
  const bool fp = atomic_is_floating_point(d.atomic_op);
  d.num_elems = 1;
  return capture_image_atomic_words(wf, d, d.dst_reg_base, fields.dmask, fp,
                                    ImageAtomicRegisters::SubstituteV0);
}

/// Prepare CDNA2's raw integer atomics and single-texel packed transfers
/// after address calculation has used the complete texel stride.
inline util::Result prepare_raw_image_payload(Wavefront &wave, VectorMemState &state,
                                              uint32_t data_base, uint32_t dmask,
                                              bool sign_extend) {
  if (state.atomic_op != AtomicOp::NONE) {
    return capture_image_atomic_words(wave, state, data_base, dmask, false,
                                      ImageAtomicRegisters::Backed);
  }

  const unsigned texel_bytes = state.elem_size;
  const unsigned raw_words = (texel_bytes + 3) / 4;
  const unsigned word_bytes = std::min(texel_bytes, 4u);
  state.decoded_buffer_format = {};
  state.decoded_buffer_format.number =
      sign_extend ? BufferNumberFormat::Sint : BufferNumberFormat::Uint;
  std::fill_n(state.decoded_buffer_format.widths.begin(), raw_words, 8 * word_bytes);
  if (state.is_load) {
    state.buffer_selectors = 0;
    unsigned packed = 0;
    for (unsigned word = 0; word < 4; ++word) {
      if (dmask & (1u << word)) {
        if (word < raw_words) {
          state.buffer_selectors |= (4u + word) << (3 * packed);
        }
        ++packed;
      }
    }
    return util::Result::success();
  }

  // MI200 image writes replace the complete texel. Consecutive source
  // registers supply the selected words; other texel components receive zero.
  state.buffer_selectors = 4u | (5u << 3) | (6u << 6) | (7u << 9);
  state.image_store_component_mask = dmask;
  capture_buffer_format_store(wave, state, data_base);
  return util::Result::success();
}

} // namespace rocjitsu::amdgpu
