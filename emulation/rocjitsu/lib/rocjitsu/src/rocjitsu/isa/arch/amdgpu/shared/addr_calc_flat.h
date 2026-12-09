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

#include "rocjitsu/isa/arch/amdgpu/shared/flat_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_result_preflight.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/mem_state.h"
#include "rocjitsu/vm/amdgpu/register_access.h"
#include "rocjitsu/vm/amdgpu/wavefront.h"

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

/// GFX11+ VMEM substitutes VGPR0 for each missing source word (ISA section
/// 3.3.2.2). Apply this to store addresses after bank selection. Load data is
/// undefined for such sources, so use the same deterministic address rule.
struct FlatAddressRegisters {
  std::span<const uint32_t> lo;
  std::span<const uint32_t> hi;
};

inline FlatAddressRegisters read_flat_address_registers(Wavefront &wf, const VectorMemState &d,
                                                        uint32_t first, uint32_t count,
                                                        uint64_t lanes) {
  assert(count == 1 || count == 2);
  const RegisterAccess regs(wf);
  if (d.atomic_op == AtomicOp::NONE && !wf.vgpr_alloc().contains(first, count)) {
    const auto word = [&](uint32_t physical) {
      const auto source = regs.flat_source_vgpr(physical);
      return regs.read_vgpr_region(source, 1, lanes).lanes().value();
    };
    return {word(first), count == 2 ? word(first + 1) : std::span<const uint32_t>{}};
  }
  const auto region = regs.read_vgpr_region(first, count, lanes);
  return {region.lanes().value(),
          count == 2 ? region.lanes(1).value() : std::span<const uint32_t>{}};
}

/// GFX11/GFX12 use a VGPR pair or unsigned offsets from a scalar base.
/// Generic FLAT selects its segment before applying the instruction offset.
template <bool Generic>
inline void capture_vector_addresses(Wavefront &wf, VectorMemState &d,
                                     const FlatAddressRegisters &address_regs, uint64_t scalar_base,
                                     int32_t offset, uint64_t lanes) {
  const auto &[lo, hi] = address_regs;
  const uint32_t private_hi = wf.private_aperture_base() >> 32;
  uint32_t may_be_private = 0;
  const auto store = [&](unsigned lane) {
    uint64_t address = lo[lane];
    if (hi.empty()) {
      address += scalar_base;
    } else {
      address |= uint64_t{hi[lane]} << 32;
    }
    if constexpr (Generic) {
      may_be_private |= (address >> 32) == private_hi;
    }
    d.per_lane_addr[lane] = address + offset;
  };
  // Transpose can request just the lower 32 addresses of a full wave64.
  if (lanes == UINT32_MAX || lanes == UINT64_MAX) {
    const unsigned count = lanes == UINT32_MAX ? 32 : 64;
    for (unsigned lane = 0; lane < count; ++lane) {
      store(lane);
    }
  } else {
    for (uint64_t pending = lanes; pending; pending &= pending - 1) {
      store(std::countr_zero(pending));
    }
  }
  if constexpr (Generic) {
    // An interleaved 64-bit pointer is private only when its high word
    // matches the nonzero aperture tag. Keep other layouts on the translator.
    if (!wf.flat_pointer32() &&
        flat_private_layout(wf.cu().arch()) == FlatPrivateLayout::Interleaved &&
        (!private_hi || !may_be_private)) {
      return;
    }
    for (uint64_t pending = lanes; pending; pending &= pending - 1) {
      const auto lane = std::countr_zero(pending);
      auto &address = d.per_lane_addr[lane];
      address = capture_flat_private_address(wf, d, address - offset, lane, offset);
    }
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
    for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
      if (!(exec & (1ULL << lane))) {
        continue;
      }
      uint64_t vaddr;
      if (inst.saddr != 0x7F) {
        vaddr = amdgpu::flat_vector_offset(vaddr_region.lane(0, lane), /*signed_offset=*/false);
      } else {
        vaddr = vaddr_region.lane64(0, lane); // 64-bit VGPR pair
      }
      d.per_lane_addr[lane] = saddr_val + vaddr + offset;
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
