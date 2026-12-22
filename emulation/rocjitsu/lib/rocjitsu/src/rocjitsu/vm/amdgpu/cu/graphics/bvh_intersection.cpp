// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/graphics/bvh_intersection.h"

#include "rocjitsu/isa/arch/amdgpu/shared/buffer_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "util/data_types.h"

#include <bit>

namespace rocjitsu::amdgpu {

util::Result prepare_mimg_bvh_intersection(Wavefront &wf, VectorMemState &state,
                                           uint32_t descriptor, uint32_t destination,
                                           uint32_t address, const uint32_t *words, unsigned nsa,
                                           bool wide, bool a16, bool valid_encoding) {
  const bool gfx1030 = wf.cu().arch() == IsaFamily::Rdna2;
  if (gfx1030 && nsa && 1 + 4 * nsa < bvh_address_words(wide, a16)) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                          "incomplete image_bvh NSA address tuple");
    return util::Result::failure();
  }
  const auto registers = gfx1030
                             ? mimg_image_address_registers(nsa, false, address, words)
                             : gfx11_bvh_registers(wide, a16, address, nsa ? words + 2 : nullptr);
  return prepare_bvh_intersection(wf, state, descriptor, destination, registers, wide, a16,
                                  valid_encoding);
}

namespace {
struct BvhResource {
  uint64_t base, last;
  uint32_t word3;
  rj_internal_arith_bvh_controls controls{};
};

util::Result read_bvh_resource(Wavefront &wf, uint32_t descriptor, bool valid_encoding,
                               BvhResource &resource) {
  const auto fail = [&](const char *detail) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                          detail);
    return util::Result::failure();
  };
  if (!valid_encoding || !scalar_selector_range_is_backed(wf, descriptor, 4)) {
    return fail("invalid image_bvh encoding or resource tuple");
  }
  const bool gfx1030 = wf.cu().arch() == IsaFamily::Rdna2;
  uint32_t word[4];
  for (unsigned i = 0; i < 4; ++i) {
    word[i] = read_scalar_selector(wf, descriptor + i);
  }
  const auto last_node = gfx11_bvh_last_node(word[2], word[3]);
  if (!last_node) {
    return fail("invalid BVH resource type");
  }
  resource.base = (word[0] | (uint64_t(word[1] & 255) << 32)) << 8;
  resource.last = *last_node;
  resource.word3 = word[3];
  resource.controls.gfx12 = wf.cu().arch() == IsaFamily::Rdna4;
  resource.controls.sort_triangles_first = resource.controls.gfx12 && (word[1] & (1u << 20));
  resource.controls.box_node_64b = resource.controls.gfx12 && (word[3] & (1u << 20));
  resource.controls.pointer_flags = !gfx1030 && gfx11_bvh_pointer_flags_enabled(word[3]);
  resource.controls.grow = uint8_t(word[1] >> 23);
  resource.controls.sort = gfx1030 ? 0 : (word[1] >> 21) & 3;
  resource.controls.sort_enabled = word[1] >> 31;
  resource.controls.barycentrics = bool(word[3] & (1u << 24));
  return util::Result::success();
}
} // namespace

util::Result prepare_bvh_intersection(Wavefront &wf, VectorMemState &state, uint32_t descriptor,
                                      uint32_t destination, const ImageAddressRegisters &registers,
                                      bool wide, bool a16, bool valid_encoding) {
  BvhResource resource;
  if (read_bvh_resource(wf, descriptor, valid_encoding, resource).failed()) {
    return util::Result::failure();
  }
  const bool gfx1030 = wf.cu().arch() == IsaFamily::Rdna2;
  auto access = std::make_unique<BvhIntersectionAccess>();
  access->controls = resource.controls;
  const unsigned extent = 1u + wide, origin = extent + 1, direction = origin + 3;
  state.wf_size = wf.wf_size();
  state.wg_id = wf.wg_id();
  state.wf_id = wf.wf_id();
  state.dst_reg_base = wf.vgpr_alloc().base + destination;
  state.exec_mask = RegisterAccess(wf).owns_vgpr_range(state.dst_reg_base, 4) ? wf.exec() : 0;
  // A box32 spans two 64-byte nodes; the other defined fetches span one.
  state.elem_size = 64;
  uint64_t box32 = 0;
  RegisterAccess regs(wf);
  for (uint64_t mask = state.exec_mask; mask; mask &= mask - 1) {
    const unsigned lane = std::countr_zero(mask);
    auto &ray = access->rays[lane];
    const auto read = [&](unsigned word_index) {
      const unsigned reg = gfx115_source_vgpr(registers[word_index], wf.num_vgprs());
      return regs.read_vgpr(wf.vgpr_alloc().base + reg, lane);
    };
    uint64_t pointer = read(0);
    if (wide) {
      pointer |= uint64_t(read(1)) << 32;
    }
    ray.node_type = uint32_t(gfx11_bvh_node_type(pointer));
    ray.flags = access->controls.pointer_flags ? uint16_t(pointer >> 54) : 0;
    if (!bvh_node_can_load(pointer, resource.last, access->controls.pointer_flags)) {
      continue;
    }
    const uint64_t index = gfx11_bvh_node_index(pointer);
    state.per_lane_addr[lane] = addr_calc::buffer_virtual_address(resource.base + index * 64);
    state.lane_mask |= uint64_t{1} << lane;
    if (ray.node_type == uint32_t(Gfx11BvhNodeType::Box32)) {
      box32 |= uint64_t{1} << lane;
    }
    ray.extent = std::bit_cast<float>(read(extent));
    for (unsigned ax = 0; ax < 3; ++ax) {
      ray.origin[ax] = std::bit_cast<float>(read(origin + ax));
    }
    if (a16) {
      const uint32_t packed[] = {read(direction), read(direction + 1), read(direction + 2)};
      const auto half = [&](unsigned index) {
        return util::f16_to_f32(uint16_t(packed[index / 2] >> (16 * (index & 1))));
      };
      // RDNA2 packs xyz followed by inverse xyz. GFX11 pairs each
      // direction with its inverse in the same VGPR.
      for (unsigned ax = 0; ax < 3; ++ax) {
        ray.direction[ax] = half(gfx1030 ? ax : 2 * ax);
        ray.inverse[ax] = half(gfx1030 ? ax + 3 : 2 * ax + 1);
      }
    } else {
      for (unsigned ax = 0; ax < 3; ++ax) {
        ray.direction[ax] = std::bit_cast<float>(read(direction + ax));
        ray.inverse[ax] = std::bit_cast<float>(read(direction + 3 + ax));
      }
    }
  }
  state.num_elems = box32 ? 2 : 1;
  if (box32 && box32 != state.lane_mask) {
    state.element_lane_masks.assign(2, state.lane_mask);
    state.element_lane_masks[1] = box32;
  }
  state.bvh = std::move(access);
  return util::Result::success();
}

util::Result prepare_bvh_pair(Wavefront &wf, VectorMemState &state, uint32_t descriptor,
                              uint32_t destination, const ImageAddressRegisters &registers,
                              bool eight, bool valid_encoding) {
  BvhResource resource;
  if (wf.cu().arch() != IsaFamily::Rdna4 ||
      read_bvh_resource(wf, descriptor, valid_encoding, resource).failed()) {
    return util::Result::failure();
  }
  auto access = std::make_unique<BvhIntersectionAccess>();
  access->controls = resource.controls;
  access->pair = std::make_unique<BvhPairAccess>();
  auto &pair = *access->pair;
  auto &inputs = pair.inputs;
  inputs.bvh8 = eight;
  inputs.wide_sort = (resource.word3 >> 21) & 1;
  pair.origin = registers[4];
  pair.direction = registers[7];
  const auto base = wf.vgpr_alloc().base;
  RegisterAccess regs(wf);
  state.wf_size = wf.wf_size();
  state.wg_id = wf.wg_id();
  state.wf_id = wf.wf_id();
  state.dst_reg_base = base + destination;
  state.exec_mask = regs.owns_vgpr_range(state.dst_reg_base, 10) ? wf.exec() : 0;
  state.elem_size = 64;
  state.num_elems = 4;
  for (uint64_t mask = state.exec_mask; mask; mask &= mask - 1) {
    const unsigned lane = std::countr_zero(mask);
    const uint64_t bit = uint64_t{1} << lane;
    const auto read = [&](unsigned i) {
      return regs.read_vgpr(base + gfx115_source_vgpr(registers[i], wf.num_vgprs()), lane);
    };
    const uint64_t pointer = read(0) | (uint64_t(read(1)) << 32);
    const auto nodes = gfx12_bvh_pair_nodes(pointer, read(10), eight ? 7u : read(11), resource.last,
                                            resource.word3, eight);
    auto &ray = access->rays[lane];
    ray.node_type = nodes[0].tag;
    inputs.second_type[lane] = nodes[1].tag;
    if (!nodes[0].fetch && !nodes[1].fetch) {
      continue;
    }
    ray.flags = access->controls.pointer_flags ? uint32_t(pointer >> 54) : 0;
    ray.extent = std::bit_cast<float>(read(2));
    inputs.instance_mask[lane] = uint8_t(read(3));
    for (unsigned i = 0; i < 3; ++i) {
      ray.origin[i] = std::bit_cast<float>(read(4 + i));
      ray.direction[i] = std::bit_cast<float>(read(7 + i));
    }
    for (unsigned i = 0; i < 2; ++i) {
      if (!nodes[i].fetch) {
        continue;
      }
      auto &addr = i ? pair.second_address[lane] : state.per_lane_addr[lane];
      addr = addr_calc::buffer_virtual_address(resource.base + nodes[i].index * 64);
      inputs.fetch[i] |= bit;
      if (nodes[i].tag == uint32_t(Gfx11BvhNodeType::Box32)) {
        pair.box32[i] |= bit;
      }
    }
  }
  state.lane_mask = inputs.fetch[0] | inputs.fetch[1];
  pair.instance_lanes =
      rj_internal_arith_gfx12_bvh_instance_lanes(inputs.fetch[0], access->rays.data());
  if (pair.instance_lanes && (!regs.owns_vgpr_range(base + pair.origin, 3) ||
                              !regs.owns_vgpr_range(base + pair.direction, 3))) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                          "unallocated BVH instance transform destination");
    return util::Result::failure();
  }
  state.bvh = std::move(access);
  return util::Result::success();
}

namespace {
void complete_bvh_pair(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &state) {
  if (!cu.owns_vgpr_range(wf, state.dst_reg_base, 10)) {
    return;
  }
  const auto &access = *state.bvh;
  const auto &pair = *access.pair;
  const auto flags = cu.arithmetic_flags();
  rj_internal_arith_bvh_pair_result result[64];
  const int status =
      state.wf_size == 32
          ? rj_internal_arith_image_bvh_pair_w32_gfx12(
                flags, uint32_t(state.exec_mask), 0, result, state.response_data.data(),
                access.rays.data(), &access.controls, &pair.inputs)
          : rj_internal_arith_image_bvh_pair_w64_gfx12(
                flags, state.exec_mask, 0, result, state.response_data.data(), access.rays.data(),
                &access.controls, &pair.inputs);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  const auto base = wf.vgpr_alloc().base;
  if (pair.instance_lanes && (!cu.owns_vgpr_range(wf, base + pair.origin, 3) ||
                              !cu.owns_vgpr_range(wf, base + pair.direction, 3))) {
    return;
  }
  for (uint64_t mask = state.exec_mask; mask; mask &= mask - 1) {
    const unsigned lane = std::countr_zero(mask);
    const auto &r = result[lane];
    if (r.transformed) {
      // Overlapping groups follow the hardware's write order. Each
      // result pair lands between the Y and Z components of a vector.
      const auto write_group = [&](uint32_t first, const uint32_t *vector, unsigned data) {
        cu.write_vgpr(base + first, lane, vector[0]);
        cu.write_vgpr(base + first + 1, lane, vector[1]);
        cu.write_vgpr(state.dst_reg_base + data, lane, r.words[data]);
        cu.write_vgpr(state.dst_reg_base + data + 1, lane, r.words[data + 1]);
        cu.write_vgpr(base + first + 2, lane, vector[2]);
      };
      write_group(pair.origin, r.origin, 2);
      write_group(pair.direction, r.direction, 6);
    } else {
      for (unsigned i = 0; i < 10; ++i) {
        cu.write_vgpr(state.dst_reg_base + i, lane, r.words[i]);
      }
    }
  }
}
} // namespace

void complete_bvh_intersection(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &state) {
  if (state.bvh->pair) {
    complete_bvh_pair(wf, cu, state);
    return;
  }
  if (!cu.owns_vgpr_range(wf, state.dst_reg_base, 4)) {
    return;
  }
  alignas(64) uint32_t result[4][64];
  uint32_t *d[] = {result[0], result[1], result[2], result[3]};
  const auto &access = *state.bvh;
  const uint32_t stride = state.elem_size * state.num_elems;
  const uint64_t flags = wf.cu().arithmetic_flags();
  const auto intersect32 =
      cu.arch() == IsaFamily::Rdna2     ? rj_internal_arith_image_bvh_intersect_ray_w32_gfx1030
      : cu.arch() == IsaFamily::Rdna3_5 ? rj_internal_arith_image_bvh_intersect_ray_w32_gfx1150
                                        : rj_internal_arith_image_bvh_intersect_ray_w32;
  const auto intersect64 =
      cu.arch() == IsaFamily::Rdna2     ? rj_internal_arith_image_bvh_intersect_ray_w64_gfx1030
      : cu.arch() == IsaFamily::Rdna3_5 ? rj_internal_arith_image_bvh_intersect_ray_w64_gfx1150
                                        : rj_internal_arith_image_bvh_intersect_ray_w64;
  const int status =
      state.wf_size == 32
          ? intersect32(flags, uint32_t(state.exec_mask), 0, d, state.response_data.data(), stride,
                        uint32_t(state.lane_mask), access.rays.data(), &access.controls)
          : intersect64(flags, state.exec_mask, 0, d, state.response_data.data(), stride,
                        state.lane_mask, access.rays.data(), &access.controls);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint64_t exec_mask = state.exec_mask; exec_mask; exec_mask &= exec_mask - 1) {
    const unsigned lane = std::countr_zero(exec_mask);
    for (unsigned i = 0; i < 4; ++i) {
      cu.write_vgpr(state.dst_reg_base + i, lane, result[i][lane]);
    }
  }
}

} // namespace rocjitsu::amdgpu
