// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/rdna1/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_buffer.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_flat.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_scalar.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <cassert>
#include <cstdint>

namespace rocjitsu {
namespace rdna1 {
namespace {
constexpr bool has_saddr(uint32_t selector) { return selector != 0x7D && selector != 0x7F; }
} // namespace

namespace {

std::optional<uint32_t> read_smem_offset(uint32_t soffset, amdgpu::Wavefront &wf) {
  if (soffset == OPR_SMEM_OFFSET_NULL || soffset == 0x7F) {
    return 0;
  }
  if (soffset == OPR_SMEM_OFFSET_M0) {
    return wf.m0();
  }
  return amdgpu::try_read_scalar_selector(wf, soffset);
}

} // namespace

std::optional<uint64_t> smem_calculate_address(const SmemMachineInst &inst, amdgpu::Wavefront &wf,
                                               amdgpu::ScalarMemState *state) {
  const uint32_t sbase_sel = inst.sbase * 2;
  auto base = amdgpu::try_read_scalar_selector64(wf, sbase_sel);
  if (!base) {
    return std::nullopt;
  }
  int64_t off = static_cast<int64_t>(static_cast<int32_t>(inst.offset << 11) >> 11);
  auto soffset = read_smem_offset(inst.soffset, wf);
  if (!soffset) {
    return std::nullopt;
  }
  if (amdgpu::addr_calc::smem_is_buffer_load_op(inst.op) || inst.op == kSAtcProbeBuffer) {
    return amdgpu::addr_calc::scalar_buffer_address(wf, sbase_sel, *base, off + *soffset, state,
                                                    /*align_mask=*/3, /*size_align_mask=*/0);
  }
  // RDNA1 §7.2.1 aligns each input independently and scales the register
  // offset by a full wave for scalar scratch loads.
  const bool scratch = inst.op >= kSScratchLoadDword && inst.op <= kSScratchLoadDwordx4;
  const int64_t scale = scratch ? 64 : 1;
  if (off + *soffset * scale < 0) {
    wf.report_undefined_behavior("negative combined scalar-memory offset");
  }
  return (*base & ~uint64_t{3}) + (off & ~int64_t{3}) + (*soffset & ~uint32_t{3}) * scale;
}

void flat_calculate_addresses(const FlatMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d) {
  if (inst.seg == 1) {
    amdgpu::addr_calc::flat_calculate_addresses<amdgpu::addr_calc::ScratchAddressMode::Rdna1>(
        inst, wf, d);
    return;
  }
  auto &cu = wf.cu();
  uint64_t exec = wf.exec();
  d.lane_mask = exec;
  d.exec_mask = exec;
  d.wf_size = wf.wf_size();
  const int32_t offset = inst.seg == 0 ? static_cast<int32_t>(inst.offset & 0x7ffu)
                                       : static_cast<int32_t>(inst.offset << 20) >> 20;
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
  uint32_t vbase = wf.vgpr_alloc().base + inst.addr;
  const bool single_vgpr = has_saddr(inst.saddr) || wf.flat_pointer32();
  const auto [shared_base, shared_limit] = cu.shared_aperture();
  auto vaddr_region = regs.read_vgpr_region(vbase, single_vgpr ? 1 : 2, exec);
  for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
    const uint64_t bit = uint64_t{1} << lane;
    if (!(exec & bit)) {
      continue;
    }
    uint64_t vaddr;
    if (single_vgpr) {
      vaddr = vaddr_region.lane(0, lane);
    } else {
      vaddr = vaddr_region.lane64(0, lane);
    }
    uint64_t address = saddr_val + vaddr + offset;
    if (wf.flat_pointer32() && !has_saddr(inst.saddr)) {
      address = static_cast<uint32_t>(address);
    }
    if (inst.seg == 0) {
      address = amdgpu::addr_calc::capture_flat_private_address(wf, d, address, lane);
      // GFX10.1 drops the generic FLAT immediate only for lanes routed to
      // global memory. Keep the translated scratch address and LDS offset.
      if (offset != 0 && (bit & d.lane_mask & ~d.scratch_lane_mask) &&
          !amdgpu::flat_in_shared_aperture(address, shared_base, shared_limit)) {
        d.flat_global_lane_mask |= bit;
        address = saddr_val + vaddr;
      }
    }
    d.per_lane_addr[lane] = address;
  }
}

void mubuf_calculate_addresses(const MubufMachineInst &inst, amdgpu::Wavefront &wf,
                               amdgpu::VectorMemState &d) {
  amdgpu::addr_calc::mubuf_calculate_addresses(inst, wf, d);
}

void mtbuf_calculate_addresses(const MtbufMachineInst &inst, amdgpu::Wavefront &wf,
                               amdgpu::VectorMemState &d) {
  amdgpu::addr_calc::mtbuf_calculate_addresses(inst, wf, d);
}

void ds_calculate_addresses(const DsMachineInst &inst, amdgpu::Wavefront &wf,
                            amdgpu::VectorMemState &d) {
  amdgpu::addr_calc::ds_calculate_addresses(inst, wf, d);
}

} // namespace rdna1
} // namespace rocjitsu
