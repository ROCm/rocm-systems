// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_SCALAR_H_
#define ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_SCALAR_H_

/// @file Shared address calculation for SMEM and DS instructions.
///
/// SMEM is scalar memory (constant cache / kernarg loads).
/// DS is local data share (LDS) operations.
///
/// These functions are templated on the machine instruction type so they work
/// with any ISA family whose encoding struct exposes the required field names.

#include "rocjitsu/isa/arch/amdgpu/shared/buffer_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_metadata.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "util/log.h"

#include <array>
#include <bit>
#include <cstdint>
#include <format>
#include <optional>

namespace rocjitsu {
namespace amdgpu {
namespace addr_calc {

/// Set the mask bit of each DWORD that starts below @p bound and clear the rest.
/// A load returns zero for a clear DWORD and a store skips it. Byte and halfword
/// loads use one destination DWORD.
inline void scalar_buffer_load_mask(ScalarMemState *state, int64_t offset, uint64_t bound) {
  if (!state) {
    return;
  }
  state->load_dword_mask = 0;
  for (uint32_t i = 0; i < state->num_dwords; ++i) {
    const int64_t part = offset + i * 4;
    if (part >= 0 && static_cast<uint64_t>(part) < bound) {
      state->load_dword_mask |= 1u << i;
    }
  }
}

/// Scalar buffer resource layout shared by GFX9 and RDNA: a 48-bit base,
/// 14-bit stride and 32-bit record count. Stride affects bounds, not the address.
///
/// @p align_mask clears low bits of the returned address. @p size_align_mask
/// clears low bits of the byte bound before the per-DWORD mask is built; zero
/// leaves the bound unrounded, so a DWORD counts as in range when its first byte
/// is. GFX9, RDNA3/3.5, and RDNA4 pass 3, so the byte bound rounds down to whole
/// DWORDs (verified on gfx90a, gfx1100, and gfx1201). RDNA1 and RDNA2 pass zero;
/// their hardware rule is unverified.
///
/// An atomic's mask is all set or all clear. An aligned atomic is accessed only
/// if every DWORD of its element is in range. A misaligned atomic keeps its full
/// mask so the access path faults, because alignment is checked before bounds.
/// The CDNA ISA manuals do not describe these rules; they are observed on gfx90a.
inline std::optional<uint64_t> scalar_buffer_address(Wavefront &wf, uint32_t selector,
                                                     uint64_t base, int64_t offset,
                                                     ScalarMemState *state, uint64_t align_mask,
                                                     uint64_t size_align_mask) {
  auto records = try_read_scalar_selector(wf, selector + 2);
  if (!records) {
    return std::nullopt;
  }
  const uint64_t stride = (base >> 48) & 0x3fff;
  scalar_buffer_load_mask(state, offset, (*records * (stride ? stride : 1)) & ~size_align_mask);
  const uint64_t address = buffer_virtual_address(base + offset) & ~align_mask;
  if (state && state->atomic_op != AtomicOp::NONE) {
    const uint16_t element_mask = (1u << state->num_dwords) - 1;
    const bool aligned = address % state->elem_size == 0;
    state->load_dword_mask =
        (state->load_dword_mask == element_mask || !aligned) ? element_mask : 0;
  }
  return address;
}

/// @brief Scalar-buffer load opcode families (GFX9/RDNA through GFX11, then GFX12).
constexpr bool smem_is_buffer_load_op(uint32_t op) { return op >= 8 && op <= 12; }
/// @brief GFX9 scalar-buffer loads, stores and atomics.
constexpr bool gfx9_smem_is_buffer_op(uint32_t op) {
  return smem_is_buffer_load_op(op) || (op >= 24 && op <= 26) || (op >= 64 && op <= 76) ||
         (op >= 96 && op <= 108);
}
/// @brief Ordinary GFX12 scalar loads; prefetches have defined drop behavior.
constexpr bool gfx12_smem_is_ordinary_load_op(uint32_t op) {
  return op <= 5 || (op >= 8 && op <= 11);
}
constexpr bool gfx12_smem_is_buffer_load_op(uint32_t op) {
  return (op >= 16 && op <= 21) || (op >= 24 && op <= 27);
}

/// @brief GFX9 SMEM s_scratch_{load,store}_dword{,x2,x4} opcodes.
constexpr bool smem_is_scratch_op(uint32_t op) {
  return (op >= 5 && op <= 7) || (op >= 21 && op <= 23);
}

/// @brief Compute scalar address for SMEM encoding.
///
/// @details GFX9 scalar memory addressing:
/// ADDR = SGPR[base] + inst_offset + {SGPR[offset] or M0 or 0}, with the register
/// component scaled by 64 for s_scratch_*. The two LSBs of each byte component are
/// ignored. SBASE, OFFSET[6:0] (IMM=0) and SOFFSET (SOE=1) are scalar-source selectors.
///
/// Requires: inst.op, inst.sbase, inst.soffset_en, inst.soffset, inst.imm, inst.offset.
template <typename SmemInst>
std::optional<uint64_t> smem_calculate_address(const SmemInst &inst, amdgpu::Wavefront &wf,
                                               ScalarMemState *state = nullptr,
                                               bool check_negative_offset = false) {
  constexpr uint64_t kDwordMask = ~0x3ULL;
  // SBASE names a pair. Scalar buffer bounds can reside in separate storage.
  uint32_t base_selector = inst.sbase * 2;
  if (base_selector <= kScalarSgprSelectorLast &&
      wf.exceeds_rounded_sgpr_allocation(base_selector, 2)) {
    base_selector = 0;
  }
  auto base = amdgpu::try_read_scalar_selector64(wf, base_selector);
  if (!base) {
    return std::nullopt;
  }
  *base &= kDwordMask;

  int64_t inst_offset = 0;
  if (inst.imm) {
    inst_offset = static_cast<int64_t>(static_cast<int32_t>(inst.offset << 11) >> 11);
  }

  uint64_t reg_offset = 0;
  if (inst.soffset_en || !inst.imm) {
    const uint32_t selector = inst.soffset_en ? inst.soffset : inst.offset & 0x7F;
    auto value = amdgpu::try_read_scalar_selector(wf, selector);
    if (!value) {
      return std::nullopt;
    }
    reg_offset = *value;
  }
  if (smem_is_scratch_op(inst.op)) {
    reg_offset *= 64;
  }
  // Qualify the non-buffer rule before alignment, so compensating low bits
  // cannot turn a nonnegative raw offset into a warning.
  if (check_negative_offset && !gfx9_smem_is_buffer_op(inst.op) &&
      inst_offset + static_cast<int64_t>(reg_offset) < 0) {
    wf.report_undefined_behavior("negative combined scalar-memory offset");
  }
  inst_offset &= ~0x3LL;
  reg_offset &= kDwordMask;
  // A DWORD is in range only if all four bytes are, so round the bound down.
  if (gfx9_smem_is_buffer_op(inst.op)) {
    return scalar_buffer_address(wf, base_selector, *base, inst_offset + reg_offset, state,
                                 /*align_mask=*/3, /*size_align_mask=*/3);
  }
  const uint64_t addr = *base + inst_offset + reg_offset;
  util::Logger::vm([&](auto &os) {
    static thread_local uint64_t smem_count = 0;
    if (++smem_count <= 12 || (smem_count % 240) == 0) {
      os << std::format("SMEM #{} op={} base={:#x} inst_off={:#x} reg_off={:#x} imm={} soff_en={} "
                        "addr={:#x} raw_off={}",
                        smem_count, inst.op, *base, inst_offset, reg_offset, inst.imm,
                        inst.soffset_en, addr, inst.offset);
    }
  });
  return addr;
}

namespace detail {

// Borrow one address VGPR. Observed reads report the original mask before
// returning the same wave-owned storage (or zero if it is out of range).
inline const uint32_t *ds_address_source(const InstructionComputeUnitView &cu, uint32_t addr,
                                         uint64_t mask) {
  RegisterAccess regs(cu);
  if (const auto *addresses = regs.try_bulk_read_vgpr(addr)) {
    return addresses;
  }
  auto lanes = regs.read_vgpr_region(addr, 1, mask).lanes();
  return lanes.failed() ? nullptr : lanes.value().data();
}

// The caller supplies a wave-bounded mask.
inline void for_each_ds_lane(uint64_t mask, auto visit) {
  if (mask == UINT32_MAX || mask == UINT64_MAX) {
    const uint32_t count = mask == UINT32_MAX ? 32 : 64;
    for (uint32_t lane = 0; lane < count; ++lane) {
      visit(lane);
    }
  } else {
    for (; mask; mask &= mask - 1) {
      visit(std::countr_zero(mask));
    }
  }
}

inline void ds_lane_addresses(VectorMemState &d, const uint32_t *addresses, uint64_t mask,
                              uint32_t base, uint32_t offset) {
  for_each_ds_lane(mask, [&](uint32_t lane) {
    d.per_lane_addr[lane] = ds_address(base, addresses[lane], offset);
  });
}

} // namespace detail

/// @brief Capture both addresses of a dual DS load from one address VGPR.
inline void ds_read2_addresses(Wavefront &wf, VectorMemState &d, uint32_t addr, uint32_t offset0,
                               uint32_t offset1) {
  if (!d.exec_mask) {
    return;
  }
  const RegisterAccess regs(wf.cu());
  const auto capture = [&](uint32_t lane, uint32_t address, uint32_t base) {
    d.per_lane_addr[lane] = ds_address(base, address, offset0);
    d.ds2_per_lane_addr[lane] = ds_address(base, address, offset1);
  };
  if (const auto *addresses = regs.try_bulk_read_vgpr(addr)) {
    const uint32_t base = d.ds_base(wf.lds_base());
    detail::for_each_ds_lane(d.exec_mask,
                             [&](uint32_t lane) { capture(lane, addresses[lane], base); });
    return;
  }
  // Dual DS loads report a separate read for each active lane in ascending order.
  for (uint64_t mask = d.exec_mask; mask; mask &= mask - 1) {
    const uint32_t lane = std::countr_zero(mask);
    const uint32_t address = regs.read_vgpr(addr, lane);
    capture(lane, address, d.ds_base(wf.lds_base()));
  }
}

/// @brief Compute per-lane addresses for DS encoding.
///
/// @details Populates d.per_lane_addr, d.lane_mask, and d.exec_mask.
/// The DS encoding splits the 16-bit offset into two 8-bit fields (offset0
/// and offset1). For non-dual operations (ds_write_b32, ds_read_b32, etc.),
/// these form a single 16-bit byte offset: (offset1 << 8) | offset0.
template <typename DsInst>
void ds_calculate_addresses(const DsInst &inst, amdgpu::Wavefront &wf, VectorMemState &d) {
  auto &cu = wf.cu();
  uint64_t exec = wf.exec();
  if (d.gds) {
    exec &= -exec;
  }
  d.lane_mask = exec;
  d.exec_mask = exec;
  d.wf_size = wf.wf_size();
  d.wg_id = wf.wg_id();
  d.wf_id = wf.wf_id();
  const uint32_t ds_base = d.ds_base(wf.lds_base());
  const uint32_t offset = ds_byte_offset(inst.offset0, inst.offset1);
  if (exec) {
    const uint32_t addr = wf.ds_source_vgpr(wf.vgpr_alloc().base + inst.addr);
    const auto *addresses = detail::ds_address_source(cu, addr, exec);
    if (!addresses) {
      return;
    }
    detail::ds_lane_addresses(d, addresses, exec, ds_base, offset);
  }
  util::Logger::vm([&](auto &os) {
    static uint64_t ds_addr_count = 0;
    if (++ds_addr_count > 100) {
      return;
    }
    os << std::format("DS addr: {} wg[{}] wf[{}] v{}+{:#x} lds_base={} is_load={}",
                      wf.cu().full_path(), wf.wg_id(), wf.wf_id(), inst.addr, offset, wf.lds_base(),
                      d.is_load);
    for (uint32_t ln = 0; ln < wf.wf_size(); ++ln) {
      if (!(d.lane_mask & (1ULL << ln))) {
        continue;
      }
      os << std::format(" L{}:{:#x}", ln, d.per_lane_addr[ln]);
    }
  });
}

} // namespace addr_calc
} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_SCALAR_H_
