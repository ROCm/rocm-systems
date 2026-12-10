// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/rdna4/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_buffer.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_flat.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_scalar.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_transpose.h"
#include "rocjitsu/isa/arch/amdgpu/shared/flat_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <optional>

namespace rocjitsu {
namespace rdna4 {

namespace {

bool has_saddr(uint32_t saddr) {
  // LLVM prints saddr=0x7c as "off" for GFX12 global/flat memory ops.
  // Keep 0x7f as a no-base sentinel for older generated configs/tests.
  return saddr != 0x7C && saddr != 0x7F;
}

std::optional<uint32_t> read_optional_sreg_m0(uint32_t reg, amdgpu::Wavefront &wf) {
  if (reg == OPR_SREG_M0_NULL) {
    return 0;
  }
  if (reg == OPR_SREG_M0_M0) {
    return wf.m0();
  }
  return amdgpu::try_read_scalar_selector(wf, reg);
}

std::optional<uint32_t> read_smem_offset(uint32_t soffset, amdgpu::Wavefront &wf) {
  if (soffset == OPR_SMEM_OFFSET_NULL || soffset == 0x7F) {
    return 0;
  }
  if (soffset == OPR_SMEM_OFFSET_M0) {
    return wf.m0();
  }
  return amdgpu::try_read_scalar_selector(wf, soffset);
}

void init_vector_mem_state(amdgpu::Wavefront &wf, amdgpu::VectorMemState &d) {
  uint64_t exec = wf.exec();
  d.lane_mask = exec;
  d.exec_mask = exec;
  d.wf_size = wf.wf_size();
  d.wg_id = wf.wg_id();
  d.wf_id = wf.wf_id();
}

} // namespace

std::optional<uint64_t> smem_calculate_address(const SmemMachineInst &inst, amdgpu::Wavefront &wf,
                                               amdgpu::ScalarMemState *state) {
  // GFX12 SMEM: sbase is an aligned SGPR pair, ioffset is a 24-bit signed immediate,
  // soffset is an SGPR/M0/null selector from rdna4/operand_types.h.
  const uint32_t sbase_sel = inst.sbase * 2;
  // Byte and halfword scalar loads retain their sub-dword address bits.
  const uint64_t align_mask = (state && state->elem_size < 4 ? state->elem_size : 4) - 1;
  auto base = amdgpu::try_read_scalar_selector64(wf, sbase_sel);
  if (!base) {
    return std::nullopt;
  }
  int64_t off = static_cast<int64_t>(static_cast<int32_t>(inst.ioffset << 8) >> 8);
  const int64_t immediate = off;
  auto soffset = read_smem_offset(inst.soffset, wf);
  if (!soffset) {
    return std::nullopt;
  }
  *base &= ~align_mask;
  off = (off & ~static_cast<int64_t>(align_mask)) + (*soffset & ~align_mask);
  // RDNA4 section 8.1.1 restricts the immediate for buffer loads, the sum otherwise.
  const bool buffer_load = amdgpu::addr_calc::gfx12_smem_is_buffer_load_op(inst.op);
  const bool ordinary_load = amdgpu::addr_calc::gfx12_smem_is_ordinary_load_op(inst.op);
  if ((buffer_load && immediate < 0) || (ordinary_load && immediate + *soffset < 0)) {
    wf.report_undefined_behavior(buffer_load ? "negative scalar-buffer load immediate"
                                             : "negative combined scalar-memory offset");
  }
  if (buffer_load) {
    // Physical gfx1201 rounds NUM_RECORDS down to whole DWORDs even for sub-dword loads,
    // while retaining byte/halfword address alignment.
    return amdgpu::addr_calc::scalar_buffer_address(wf, sbase_sel, *base, off, state, align_mask,
                                                    /*size_align_mask=*/3);
  }
  return (*base + off) & ~align_mask;
}

void flat_calculate_addresses(const VflatMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d) {
  // GFX12 VFLAT: 24-bit signed offset, optional SGPR base via saddr.
  auto &cu = wf.cu();
  init_vector_mem_state(wf, d);
  if (amdgpu::addr_calc::nullify_unallocated_load_before_address(wf, d)) {
    return;
  }
  uint64_t exec = d.exec_mask;
  d.flat_aperture_offset = static_cast<int32_t>(inst.ioffset << 8) >> 8;
  amdgpu::RegisterAccess regs(cu);
  uint64_t saddr_val = 0;
  if (has_saddr(inst.saddr)) {
    const uint32_t sb_sel = inst.saddr;
    auto saddr = amdgpu::try_read_scalar_selector64(wf, sb_sel);
    if (!saddr) {
      amdgpu::reject_vector_memory_access(d);
      return;
    }
    saddr_val = *saddr;
  }
  uint32_t vbase = wf.vgpr_alloc().base + inst.vaddr;
  auto vaddr_region = regs.read_vgpr_region(vbase, has_saddr(inst.saddr) ? 1 : 2, exec);
  amdgpu::addr_calc::capture_vector_addresses<true>(wf, d, vaddr_region, saddr_val,
                                                    d.flat_aperture_offset, exec);
}

void flat_calculate_addresses(const VglobalMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d) {
  // GFX12 VGLOBAL: 24-bit signed offset, optional SGPR base via saddr.
  auto &cu = wf.cu();
  init_vector_mem_state(wf, d);
  if (d.transpose && !d.exec_mask) {
    return;
  }
  if (amdgpu::addr_calc::nullify_unallocated_load_before_address(wf, d)) {
    return;
  }
  const uint64_t address_lanes = amdgpu::transpose_request_lane_mask(d, wf.wf_size());
  const int32_t offset = static_cast<int32_t>(inst.ioffset << 8) >> 8;
  amdgpu::RegisterAccess regs(cu);
  uint64_t saddr_val = 0;
  const bool scalar_base = has_saddr(inst.saddr);
  if (scalar_base) {
    const uint32_t sb_sel = inst.saddr;
    auto saddr = amdgpu::try_read_scalar_selector64(wf, sb_sel);
    if (!saddr) {
      amdgpu::reject_vector_memory_access(d);
      return;
    }
    saddr_val = *saddr;
  }
  const uint32_t vbase = wf.vgpr_alloc().base + inst.vaddr;
  const auto region = regs.read_vgpr_region(vbase, scalar_base ? 1 : 2, address_lanes);
  amdgpu::addr_calc::capture_vector_addresses<false>(wf, d, region, saddr_val, offset,
                                                     address_lanes);
}

void flat_calculate_addresses(const VscratchMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d) {
  // GFX12 VSCRATCH interleaves each lane's DWORDs after adding the optional VGPR
  // (signed 32-bit) + optional signed saddr + signed 24-bit offset.
  auto &cu = wf.cu();
  init_vector_mem_state(wf, d);
  if (amdgpu::addr_calc::nullify_unallocated_load_before_address(wf, d)) {
    return;
  }
  uint64_t exec = d.exec_mask;
  int64_t offset = static_cast<int64_t>(static_cast<int32_t>(inst.ioffset << 8) >> 8);
  uint64_t scratch_base = wf.scratch_base();
  amdgpu::addr_calc::add_private_scratch_lanes(d, wf.wf_size(), exec);
  int64_t saddr_val = 0;
  amdgpu::RegisterAccess regs(cu);
  if (has_saddr(inst.saddr)) {
    const uint32_t sb_sel = inst.saddr;
    auto saddr = amdgpu::try_read_scalar_selector(wf, sb_sel);
    if (!saddr) {
      amdgpu::reject_vector_memory_access(d);
      return;
    }
    saddr_val = static_cast<int32_t>(*saddr);
  }
  uint32_t vbase = wf.vgpr_alloc().base + inst.vaddr;
  std::optional<amdgpu::RegisterAccess::VgprReadRegion> vaddr_region;
  if (inst.sve) {
    vaddr_region.emplace(regs.read_vgpr_region(vbase, 1, exec));
  }
  for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
    if (!(exec & (1ULL << lane))) {
      continue;
    }
    const int64_t vaddr =
        inst.sve ? amdgpu::flat_vector_offset(vaddr_region->lane(0, lane), /*signed_offset=*/true)
                 : 0;
    const uint64_t private_offset = static_cast<uint64_t>(vaddr + saddr_val + offset);
    d.per_lane_addr[lane] =
        amdgpu::scratch_lane_address(scratch_base, private_offset, lane, wf.wf_size());
  }
}

bool nullify_formatted_buffer_load_before_format(amdgpu::Wavefront &wf, amdgpu::VectorMemState &d,
                                                 uint32_t components, bool tfe) {
  init_vector_mem_state(wf, d);
  d.buffer_components = components;
  if (amdgpu::addr_calc::nullify_unallocated_load_before_address(wf, d, tfe)) {
    return true;
  }
  // Address calculation initializes the lane mask for a valid format. Leave it
  // empty if format preparation rejects the descriptor before that step.
  d.lane_mask = 0;
  return false;
}

void mubuf_calculate_addresses(const VbufferMachineInst &inst, amdgpu::Wavefront &wf,
                               amdgpu::VectorMemState &d) {
  // GFX12 VBUFFER uses an unscaled SGPR selector and signed 24-bit IOFFSET.
  init_vector_mem_state(wf, d);
  if (amdgpu::addr_calc::nullify_unallocated_load_before_address(
          wf, d, d.atomic_op == amdgpu::AtomicOp::NONE && inst.tfe)) {
    return;
  }
  const uint32_t sb_sel = inst.rsrc;
  if (!amdgpu::addr_calc::buffer_resource_range_is_backed(wf, sb_sel)) {
    amdgpu::reject_vector_memory_access(d);
    return;
  }
  amdgpu::RegisterAccess regs(wf);
  // Group ordinary SGPR reads only when unobserved. Preserve the individual
  // selector reads for special registers and their order for observers.
  std::optional<amdgpu::RegisterAccess::SgprReadRegion> resource;
  if (sb_sel + 3 < amdgpu::kFlatScratchSelectorFirst && !wf.cu().observes_register_access()) {
    resource.emplace(regs.read_sgpr_region(wf.sgpr_alloc().base + sb_sel, 4));
  }
  const auto word = [&](uint32_t i) {
    return resource ? resource->dword(i) : amdgpu::read_scalar_selector(wf, sb_sel + i);
  };
  const uint32_t srd1 = word(1);
  const uint32_t records = word(2);
  const uint32_t srd3 = word(3);
  if (srd3 >> 30) {
    // A non-buffer descriptor suppresses the entire operation, including writeback.
    d.exec_mask = d.lane_mask = 0;
    return;
  }
  if (amdgpu::addr_calc::rdna_buffer_resource_format(wf.cu().arch(), srd3) == 0) {
    amdgpu::reject_vector_memory_access(d);
    return;
  }
  const uint64_t base_addr = (uint64_t{srd1 & 0xffff} << 32) | word(0);
  constexpr uint32_t scales[] = {1, 4, 8, 32};
  const uint32_t stride = ((srd1 >> 16) & 0x3fff) * scales[(srd3 >> 18) & 3];
  auto soffset = read_optional_sreg_m0(inst.soffset, wf);
  if (!soffset) {
    amdgpu::reject_vector_memory_access(d);
    return;
  }
  const int64_t ioff = static_cast<int32_t>(inst.ioffset << 8) >> 8;
  const auto vaddr = amdgpu::addr_calc::read_buffer_address_registers(
      regs, wf.vgpr_alloc().base + inst.vaddr, inst.idxen, inst.offen, d.exec_mask);
  amdgpu::addr_calc::rdna_buffer_apply_swizzle(d, srd1, srd3, inst.idxen != 0, d.exec_mask,
                                               base_addr, *soffset);
  const bool per_element =
      d.num_elems > 1 && !d.buffer_components && d.atomic_op == amdgpu::AtomicOp::NONE;
  d.element_lane_masks.clear();
  if (per_element) {
    d.element_lane_masks.assign(d.num_elems, d.exec_mask);
  }
  const amdgpu::addr_calc::RdnaBufferOobSelect mode =
      amdgpu::addr_calc::rdna_buffer_oob_select(srd3);
  // Without an index source every lane has index zero and swizzling is disabled.
  // For every RDNA4 bounds mode, a complete payload at the largest wrapped
  // offset proves that all payloads fit. Otherwise retain per-element clamping.
  const bool add_tid = (srd3 >> 23) & 1;
  const uint64_t full_exec = d.wf_size == 32 ? uint64_t{UINT32_MAX} : UINT64_MAX;
  if (inst.offen && !inst.idxen && !add_tid && d.exec_mask == full_exec &&
      uint64_t{d.elem_size} * d.num_elems <= UINT32_MAX) {
    uint32_t max_offset = 0;
    for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
      const uint32_t offset = amdgpu::addr_calc::buffer_offset_part(vaddr.offsets[lane], ioff);
      max_offset = std::max(max_offset, offset);
      d.per_lane_addr[lane] =
          amdgpu::addr_calc::buffer_virtual_address(base_addr + *soffset + offset);
    }
    if (amdgpu::addr_calc::rdna_buffer_range_check_lane(
            d, 0, mode, stride, records, /*index=*/0, max_offset, *soffset, /*swizzle=*/false,
            /*per_element=*/false, rocjitsu::IsaFamily::Rdna4)) {
      return;
    }

    // If even the smallest offset requests no elements, zero the lane and
    // element masks together. Keep EXEC for out-of-bounds load writeback.
    uint32_t min_offset = UINT32_MAX;
    for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
      const uint32_t offset = amdgpu::addr_calc::buffer_offset_part(vaddr.offsets[lane], ioff);
      min_offset = std::min(min_offset, offset);
    }
    // Any element this check clears in lane zero fails for every lane.
    if (!amdgpu::addr_calc::rdna_buffer_range_check_lane(d, 0, mode, stride, records, /*index=*/0,
                                                         min_offset, *soffset, /*swizzle=*/false,
                                                         per_element, rocjitsu::IsaFamily::Rdna4)) {
      d.lane_mask = 0;
      if (per_element) {
        d.element_lane_masks.assign(d.num_elems, 0);
      }
      std::fill_n(d.per_lane_addr.begin(), d.wf_size, 0);
      return;
    }
  }
  for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
    if (!(d.exec_mask & (1ULL << lane))) {
      continue;
    }
    const uint32_t index = inst.idxen ? vaddr.indices[lane] : 0;
    const uint32_t voffset = inst.offen ? vaddr.offsets[lane] : 0;
    const uint32_t offset = amdgpu::addr_calc::buffer_offset_part(voffset, ioff);
    const auto address = amdgpu::addr_calc::rdna_buffer_address(srd1, srd3, stride, inst.idxen != 0,
                                                                index, offset, *soffset, lane);
    if (!amdgpu::addr_calc::rdna_buffer_range_check_lane(
            d, lane, mode, stride, records, address.index, offset, *soffset, address.swizzled,
            per_element, rocjitsu::IsaFamily::Rdna4)) {
      d.lane_mask &= ~(uint64_t{1} << lane);
      d.per_lane_addr[lane] = 0;
    } else {
      d.per_lane_addr[lane] = amdgpu::addr_calc::buffer_virtual_address(base_addr + address.offset);
    }
  }
}

void ds_calculate_addresses(const VdsMachineInst &inst, amdgpu::Wavefront &wf,
                            amdgpu::VectorMemState &d) {
  amdgpu::addr_calc::ds_calculate_addresses(inst, wf, d);
}

} // namespace rdna4
} // namespace rocjitsu
