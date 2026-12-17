// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_FLAT_H_
#define ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_FLAT_H_

/// @file Shared FLAT/GLOBAL/SCRATCH address calculation.
///
/// Templated on the FlatMachineInst type to work across ISA generations that
/// share the same field names. CDNA3/4 FlatMachineInst fields (seg, saddr,
/// addr, offset, pad_12) are confirmed identical.
///
/// Segment encoding: seg==0 → FLAT, seg==1 → SCRATCH, seg==2 → GLOBAL.

#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_lanes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/flat_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <bit>
#include <cassert>
#include <cstdint>
#include <optional>
#include <span>

namespace rocjitsu {
namespace amdgpu {
namespace addr_calc {

// Before CDNA3, bit 13 redirects the destination to LDS. GFX10 uses NULL
// (125) for a vector address; GFX10.3 additionally uses 127 for no registers.
enum class ScratchAddressMode { VectorEnable, LegacyCdna, Rdna1, Rdna2 };

inline void add_private_scratch_lanes(VectorMemState &state, unsigned wave_size, uint64_t lanes) {
  state.scratch_swizzle = true;
  state.requires_scratch_backing = true;
  state.scratch_addr_stride = wave_size * sizeof(uint32_t);
  state.scratch_lane_mask |= lanes;
}

// Check the logical byte range before interleaving. CDNA2 and RDNA2 retain
// complete elements of a partially in-range tuple.
inline bool check_private_lane(const Wavefront &wf, VectorMemState &d, unsigned lane,
                               uint64_t offset, bool generic) {
  const auto arch = wf.cu().arch();
  const bool partial = arch == rocjitsu::IsaFamily::Cdna2 || arch == rocjitsu::IsaFamily::Rdna2;
  if ((!partial && arch != rocjitsu::IsaFamily::Cdna1 && arch != rocjitsu::IsaFamily::Rdna1) ||
      !d.elem_size || !d.num_elems) {
    return true;
  }
  const uint64_t size = wf.scratch_lane_size();
  const uint64_t count = offset < size ? (size - offset) / d.elem_size : 0;
  if (count >= d.num_elems) {
    return true;
  }
  const uint64_t bit = uint64_t{1} << lane;
  if (arch == rocjitsu::IsaFamily::Rdna2) {
    d.address_range_violation_lanes |= bit;
  }
  if (generic && arch == rocjitsu::IsaFamily::Cdna2) {
    d.flat_memory_violation = true;
  }
  if (!partial || !count) {
    d.lane_mask &= ~bit;
  }
  if (!partial) {
    return false;
  }
  // Keep the nominal address for observers even if no element transferred.
  // Any previously-created per-element masks must also drop this lane.
  if (count && d.element_lane_masks.empty()) {
    d.element_lane_masks.assign(d.num_elems, d.lane_mask);
  }
  for (uint32_t elem = static_cast<uint32_t>(count); elem < d.element_lane_masks.size(); ++elem) {
    d.element_lane_masks[elem] &= ~bit;
  }
  return true;
}

/// @brief Translate one generic private pointer and capture its memory layout.
inline uint64_t capture_flat_private_address(Wavefront &wf, VectorMemState &d, uint64_t address,
                                             uint32_t lane, int32_t segment_offset = 0) {
  const auto translated = translate_flat_address(
      wf, address, lane, flat_private_layout(wf.cu().arch()), segment_offset);
  if (translated.private_address && translated.swizzled) {
    if (!check_private_lane(wf, d, lane, translated.private_offset, true)) {
      return 0;
    }
    add_private_scratch_lanes(d, wf.wf_size(), uint64_t{1} << lane);
  }
  return translated.value;
}

/// GFX11/GFX12 use a VGPR pair or unsigned offsets from a scalar base.
/// Generic FLAT selects its segment before applying the instruction offset.
template <bool Generic>
inline void capture_vector_addresses(Wavefront &wf, VectorMemState &d,
                                     const RegisterAccess::VgprReadRegion &region,
                                     uint64_t scalar_base, int32_t offset, uint64_t lanes) {
  const auto lo = region.lanes(0).value();
  const auto hi = region.reg_count() == 1 ? std::span<const uint32_t>{} : region.lanes(1).value();
  const uint32_t wf_size = wf.wf_size();
  const uint64_t cpu_flags = wf.cu().host_cpu_flags();
  const auto immediate = static_cast<uint64_t>(int64_t{offset});
  const auto compute_lanes = [&](uint64_t bias) {
    if (hi.empty()) {
      lane_addresses_u32(cpu_flags, lo, lanes, wf_size, bias, d.per_lane_addr.data());
    } else {
      lane_addresses_u64(cpu_flags, lo, hi, lanes, wf_size, bias, d.per_lane_addr.data());
    }
  };
  if constexpr (!Generic) {
    compute_lanes((hi.empty() ? scalar_base : 0) + immediate);
    return;
  }
  const uint32_t private_hi = wf.private_aperture_base() >> 32;
  const bool interleaved_64 =
      !wf.flat_pointer32() && flat_private_layout(wf.cu().arch()) == FlatPrivateLayout::Interleaved;
  if (interleaved_64 && !private_hi) {
    compute_lanes((hi.empty() ? scalar_base : 0) + immediate);
    return;
  }
  // Generic FLAT selects the segment from the pointer before the immediate is
  // added, so compute the pointers first and offset non-private lanes after.
  compute_lanes(hi.empty() ? scalar_base : 0);
  const uint64_t active = lanes & detail::wave_lanes(wf_size);
  uint64_t private_lanes = active;
  if (interleaved_64) {
    private_lanes = lanes_in_window(cpu_flags, d.per_lane_addr.data(), active, wf_size,
                                    ~uint64_t{0}, uint64_t{private_hi} << 32);
  }
  if (immediate != 0) {
    for (uint64_t pending = active & ~private_lanes; pending; pending &= pending - 1) {
      d.per_lane_addr[std::countr_zero(pending)] += immediate;
    }
  }
  for (; private_lanes; private_lanes &= private_lanes - 1) {
    const uint32_t lane = std::countr_zero(private_lanes);
    d.per_lane_addr[lane] =
        capture_flat_private_address(wf, d, d.per_lane_addr[lane], lane, offset);
  }
}

/// @brief Compute per-lane addresses for FLAT/GLOBAL/SCRATCH encoding.
///
/// @details Populates d.per_lane_addr, d.lane_mask, and d.exec_mask.
/// Handles all three segments:
/// - FLAT (seg==0): 64-bit VGPR pair + unsigned 12-bit offset.
/// - SCRATCH (seg==1): scratch_base + 32-bit VGPR + saddr + signed 12-bit (RDNA) or 13-bit (CDNA)
/// offset.
/// - GLOBAL (seg==2): 64-bit saddr + unsigned 32-bit VGPR offset + signed 13-bit offset,
///   or 64-bit VGPR pair when saddr==0x7F.
///
/// Requires: inst.seg, inst.saddr, inst.addr, inst.offset, inst.pad_12.
template <ScratchAddressMode mode = ScratchAddressMode::VectorEnable, typename FlatInst>
void flat_calculate_addresses(const FlatInst &inst, amdgpu::Wavefront &wf, VectorMemState &d) {
  auto &cu = wf.cu();
  uint64_t exec = wf.exec();
  RegisterAccess regs(cu);
  d.lane_mask = exec;
  d.exec_mask = exec;
  d.wf_size = wf.wf_size();

  // GLOBAL/SCRATCH immediates are signed; CDNA FLAT uses an unsigned offset.
  int64_t offset;
  constexpr bool rdna = mode == ScratchAddressMode::Rdna1 || mode == ScratchAddressMode::Rdna2;
  if constexpr (rdna) {
    // RDNA wrappers use this helper only for SCRATCH. Their GLOBAL/FLAT
    // paths have different vector-offset and aperture rules.
    if (inst.seg != 1) {
      assert(false && "RDNA shared address calculation requires SCRATCH");
      reject_vector_memory_access(d);
      return;
    }
    offset = static_cast<int32_t>(inst.offset << 20) >> 20;
  } else if (inst.seg != 0) {
    uint32_t raw;
    if constexpr (requires { inst.pad_12; }) {
      raw = inst.offset | (inst.pad_12 << 12);
    } else {
      raw = inst.offset;
    }
    offset = static_cast<int64_t>(static_cast<int32_t>(raw << 19) >> 19);
  } else {
    offset = inst.offset & 0xFFF;
  }

  if (inst.seg == 1) {
    // SCRATCH: wave-private memory with a dword-interleaved backing layout.
    // The hardware stores scratch in a dword-interleaved ("swizzled") layout:
    // a lane's private byte offset `off` maps to
    //   scratch_base + (off/4)*lane_count*4 + lane*4 + off%4
    // so consecutive dwords of one lane are lane_count*4 bytes apart. We
    // reproduce that exact layout (rather than lane-major) so it matches how
    // rocm-dbgapi reads private_swizzled memory (rocdbgapi memory.cpp), letting
    // ROCgdb resolve scratch-resident variables. The interleave granule is a
    // dword (rocdbgapi architecture.cpp: private_lane interleave_size =
    // sizeof(uint32_t)). FLAT_SCRATCH is a dedicated register held in the
    // wavefront's scratch_base_ member.
    const uint32_t lane_count = wf.wf_size();
    uint64_t scratch_base = wf.scratch_base();
    int64_t saddr_val = 0;
    if (inst.saddr != 0x7F && (!rdna || inst.saddr != 0x7D)) {
      const uint32_t sb_sel = inst.saddr;
      auto saddr = amdgpu::try_read_scalar_selector(wf, sb_sel);
      if (!saddr) {
        reject_vector_memory_access(d);
        return;
      }
      if constexpr (rdna) {
        saddr_val = *saddr;
      } else {
        // Preserve CDNA's existing arithmetic for high-bit scalar offsets.
        // LLVM avoids these inputs before GFX12; changing their behavior
        // requires separate hardware qualification.
        saddr_val = static_cast<int32_t>(*saddr);
      }
    }
    bool has_vaddr = true;
    if constexpr (mode == ScratchAddressMode::LegacyCdna) {
      has_vaddr = inst.saddr == 0x7F;
    } else if constexpr (mode == ScratchAddressMode::Rdna1) {
      has_vaddr = inst.saddr == 0x7D || inst.saddr == 0x7F;
    } else if constexpr (mode == ScratchAddressMode::Rdna2) {
      has_vaddr = inst.saddr == 0x7D;
    } else if constexpr (requires { inst.sve; }) {
      has_vaddr = inst.sve == 1;
    } else {
      has_vaddr = inst.lds == 1;
    }
    uint32_t vbase = wf.vgpr_alloc().base + inst.addr;
    std::optional<RegisterAccess::VgprReadRegion> vaddr_region;
    if (has_vaddr) {
      vaddr_region.emplace(regs.read_vgpr_region(vbase, 1, exec));
    }
    add_private_scratch_lanes(d, lane_count, exec);
    for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
      if (!(exec & (1ULL << lane))) {
        continue;
      }
      uint32_t vaddr = 0;
      if (has_vaddr) {
        vaddr = vaddr_region->lane(0, lane);
      }
      uint64_t priv_off = static_cast<uint64_t>(static_cast<int64_t>(vaddr) + saddr_val + offset);
      if (!check_private_lane(wf, d, lane, priv_off, false)) {
        continue;
      }
      d.per_lane_addr[lane] = scratch_lane_address(scratch_base, priv_off, lane, lane_count);
    }
  } else if (inst.seg == 2) {
    // GLOBAL: saddr (64-bit SGPR pair) + unsigned VGPR offset (32-bit) + offset,
    //         or VGPR pair (64-bit) + offset when saddr==0x7F.
    uint64_t saddr_val = 0;
    if (inst.saddr != 0x7F) {
      const uint32_t sb_sel = inst.saddr;
      auto saddr = amdgpu::try_read_scalar_selector64(wf, sb_sel);
      if (!saddr) {
        reject_vector_memory_access(d);
        return;
      }
      saddr_val = *saddr;
    }
    uint32_t vbase = wf.vgpr_alloc().base + inst.addr;
    auto vaddr_region = regs.read_vgpr_region(vbase, inst.saddr != 0x7F ? 1 : 2, exec);
    const uint64_t bias = saddr_val + static_cast<uint64_t>(offset);
    if (inst.saddr != 0x7F) {
      lane_addresses_u32(wf.cu().host_cpu_flags(), vaddr_region.lanes(0).value(), exec,
                         wf.wf_size(), bias, d.per_lane_addr.data());
    } else {
      lane_addresses_u64(wf.cu().host_cpu_flags(), vaddr_region.lanes(0).value(),
                         vaddr_region.lanes(1).value(), exec, wf.wf_size(), bias,
                         d.per_lane_addr.data());
    }
  } else {
    // FLAT: 64-bit VGPR pair + unsigned 12-bit offset.
    // Real hardware checks the address against private/shared apertures and
    // routes accordingly. We perform the same conversion here so that private
    // (scratch) accesses reach the mapped scratch buffer instead of the
    // unmapped aperture VA range, using the same dword-interleaved swizzle as
    // dedicated SCRATCH ops so the private layout is uniform (and readable by
    // rocm-dbgapi).
    uint32_t vbase = wf.vgpr_alloc().base + inst.addr;
    auto vaddr_region = regs.read_vgpr_region(vbase, 2, exec);
    const FlatPrivateLayout layout = flat_private_layout(wf.cu().arch());
    if (layout == FlatPrivateLayout::Interleaved && !wf.flat_pointer32()) {
      lane_addresses_u64(wf.cu().host_cpu_flags(), vaddr_region.lanes(0).value(),
                         vaddr_region.lanes(1).value(), exec, wf.wf_size(),
                         static_cast<uint64_t>(offset), d.per_lane_addr.data());
      // Only lanes whose upper address word is the private aperture's
      // translate; without an aperture no lane does.
      const uint32_t private_hi = wf.private_aperture_base() >> 32;
      uint64_t private_lanes = 0;
      if (private_hi)
        private_lanes = lanes_in_window(wf.cu().host_cpu_flags(), d.per_lane_addr.data(), exec,
                                        wf.wf_size(), ~uint64_t{0}, uint64_t{private_hi} << 32);
      for (; private_lanes; private_lanes &= private_lanes - 1) {
        const uint32_t lane = std::countr_zero(private_lanes);
        d.per_lane_addr[lane] = capture_flat_private_address(wf, d, d.per_lane_addr[lane], lane);
      }
      return;
    }
    for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
      if (!(exec & (1ULL << lane))) {
        continue;
      }
      uint64_t vaddr = vaddr_region.lane64(0, lane);
      uint64_t addr = vaddr + offset;
      d.per_lane_addr[lane] = capture_flat_private_address(wf, d, addr, lane);
    }
  }
}

} // namespace addr_calc
} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_FLAT_H_
