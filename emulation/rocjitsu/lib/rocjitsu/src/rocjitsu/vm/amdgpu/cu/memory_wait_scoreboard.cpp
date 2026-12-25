// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/isa/arch/amdgpu/cdna1/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/cdna2/register_destinations.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/shared/accvgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_buffer.h"
#include "rocjitsu/isa/arch/amdgpu/shared/branch_stack.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/flat_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_resource.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mfma_lane_permutation.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mma_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rdna_compare_input.h"
#include "rocjitsu/isa/arch/amdgpu/shared/register_modifiers.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_resolve.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_static_resolve.h"
#include "rocjitsu/isa/arch/amdgpu/shared/valu_operand_bytes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/buffer_format.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/cu/ordered_count.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <typeinfo>
#include <vector>

namespace rocjitsu::amdgpu {
std::optional<uint32_t> RegisterAccess::scalar_control_value(uint32_t selector) const {
  const auto &wf = wavefront();
  const auto m0 = scalar_m0_selector(wf.cu().arch());
  if (!can_resolve_src_scalar(selector, wf.cu().arch())) {
    return std::nullopt;
  }
  // Preserve invalid-backing rejection for address planning. Constants and
  // computed aliases have no storage range and use the shared value decoder.
  if (selector < 128 && !resolve_scalar_register_range(wf, selector, 1)) {
    return std::nullopt;
  }
  return resolve_src_scalar_value<[](const Wavefront &wave, uint32_t reg) {
    return RegisterAccess(wave).cu_->read_sgpr_storage(wave.sgpr_alloc().base + reg);
  },
                                  [](const Wavefront &wave, uint32_t reg) {
                                    return RegisterAccess::shader_can_access_ttmp(wave)
                                               ? wave.ttmp(reg)
                                               : 0u;
                                  }>(wf, selector, m0);
}

namespace {

/// Borrow an unobserved address or control operand during wait planning.
/// Each VGPR has its own backing span. Neither span can outlive the plan.
struct VectorControl {
  const uint32_t *lo;
  const uint32_t *hi;

  uint64_t lane(unsigned index) const { return lo[index] | (hi ? uint64_t{hi[index]} << 32 : 0); }
};

std::optional<VectorControl> vector_control(const ComputeUnitCore &cu, const Wavefront &wf,
                                            RegisterRef reg) {
  if (reg.cls != RegClass::VGPR || !reg.width || reg.width > 2) {
    return std::nullopt;
  }
  const auto base = wf.vgpr_alloc().base + reg.index;
  if (!cu.owns_vgpr_range(wf, base, reg.width)) {
    return std::nullopt;
  }
  const auto word = [&](unsigned offset) {
    return reinterpret_cast<const uint32_t *>(cu.raw_vgpr_data(base + offset));
  };
  return VectorControl{word(0), reg.width == 2 ? word(1) : nullptr};
}

} // namespace

std::optional<uint64_t> RegisterAccess::vector_control_value(RegisterRef reg, unsigned lane) const {
  const auto &wf = wavefront();
  if (lane >= wf.wf_size()) {
    return std::nullopt;
  }
  if (const auto view = vector_control(*cu_, wf, reg)) {
    return view->lane(lane);
  }
  return std::nullopt;
}

std::optional<RegisterRef> RegisterAccess::source_register(const Operand &op, bool wordwise) const {
  if (!op.reads_value() || op.size_bits() == 0) {
    return std::nullopt;
  }
  const auto &wf = wavefront();
  auto width = static_cast<uint8_t>(std::max(1, op.size_bits() / 32));
  // Immediate encodings can overlap the numeric VGPR selector range.
  if (auto base = op.is_vgpr() ? op.vgpr_base(wf) : std::nullopt) {
    if (auto mapped = remapped_valu_source(op, *base, width)) {
      // GFX11.5 selects the base of the whole operand. CDNA1 can substitute
      // individual words of a pair, which the per-word scanner handles.
      if (cu_->arch() == rocjitsu::IsaFamily::Rdna3_5 ||
          (width == 2 && mapped->hi == mapped->lo + 1)) {
        return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(mapped->lo - wf.vgpr_alloc().base),
                           width};
      }
      if (width == 1 || mapped->lo == mapped->hi) {
        return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(mapped->lo - wf.vgpr_alloc().base),
                           1};
      }
    }
    // Qualified memory bodies acquire source dwords independently. Preserve a
    // backed prefix when a later word lies beyond this wave's ownership block.
    if (wordwise) {
      while (width && !cu_->owns_vgpr_range(wf, *base, width)) {
        --width;
      }
    }
    if (!width || !cu_->owns_vgpr_range(wf, *base, width)) {
      return std::nullopt;
    }
    return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(*base - wf.vgpr_alloc().base), width};
  }
  if (op.const_value()) {
    return std::nullopt;
  }
  if (auto reg = op.to_register_ref()) {
    if (reg->cls == RegClass::TTMP && !wf.shader_can_access_ttmp()) {
      return std::nullopt;
    }
    return reg;
  }
  if (auto special = op.to_special_reg_class()) {
    return RegisterRef{*special, 0, width};
  }
  if (op.has_register_selector()) {
    const auto selector = op.encoding_value();
    if (auto range = resolve_scalar_register_range(wf, selector, width)) {
      return range->register_ref();
    }
    if (selector == 251 || selector == 252) {
      return RegisterRef{selector == 251 ? RegClass::VCC : RegClass::EXEC, 0,
                         static_cast<uint8_t>(wf.wf_size() / 32)};
    }
    if (selector == 253) {
      return RegisterRef{RegClass::SCC, 0, 1};
    }
  }
  return std::nullopt;
}

std::optional<RegisterRef> RegisterAccess::gfx10_valu_source_vgpr(const Operand &op) const {
  const auto &wf = wavefront();
  const auto &allocation = wf.vgpr_alloc();
  if (!op.reads_value() || !op.size_bits() || !allocation.count) {
    return std::nullopt;
  }
  const auto base = op.vgpr_base(wf);
  if (!base) {
    return std::nullopt;
  }
  const uint32_t first = gfx10_source_word(*base);
  const uint32_t index = first - allocation.base;
  const uint32_t width =
      first == *base ? std::min<uint32_t>(op.vgpr_count(), allocation.count - index) : 1;
  return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(index), static_cast<uint8_t>(width)};
}

std::array<std::optional<RegisterRef>, 4>
RegisterAccess::buffer_resource_registers(const Operand &op, unsigned scalar_words) const {
  std::array<std::optional<RegisterRef>, 4> result{};
  const auto &wf = wavefront();
  const auto selector = op.encoding_value();
  if (scalar_words ? !resolve_scalar_register_range(wf, selector, 2)
                   : !addr_calc::buffer_resource_range_is_backed(wf, selector)) {
    return result;
  }
  const unsigned words = scalar_words ? scalar_words : 4;
  for (unsigned word = 0; word < words; ++word) {
    if (const auto range = resolve_scalar_register_range(wf, selector + word, 1)) {
      result[word] = range->register_ref();
    }
  }
  return result;
}

std::optional<RegisterRef> RegisterAccess::block_data_register(const Operand &op, uint32_t word,
                                                               bool write) const {
  assert(word < kBlockDwordCount);
  const auto &wf = wavefront();
  const auto base = write ? op.vgpr_base_mut(mutable_wavefront()) : op.vgpr_base(wf);
  if (!base) {
    return std::nullopt;
  }
  const uint32_t physical = write ? *base + word : block_store_source_vgpr(*base + word);
  if (!owns_vgpr_range(physical, 1)) {
    return std::nullopt;
  }
  return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(physical - wf.vgpr_alloc().base), 1};
}

bool MemoryWaitScoreboard::result_is_written(const Instruction &inst, Wavefront &wf) {
  const Operation operation = inst.amdgpu_operation();
  if (operation == Operation::LDS_DIRECT_LOAD || operation == Operation::DS_DIRECT_LOAD) {
    return valid_lds_direct_operand(wf.m0());
  }
  if (operation == Operation::S_BARRIER_SIGNAL_ISFIRST) {
    if (wf.cu().arch() == rocjitsu::IsaFamily::Rdna4) {
      return wf.cu().in_multiwave_workgroup();
    }
    const auto &source = *inst.src_operand(0);
    const auto constant = source.const_value();
    const auto value =
        constant ? *constant
                 : RegisterAccess(wf).scalar_control_value(source.encoding_value()).value_or(0);
    const bool m0 =
        static_cast<uint32_t>(source.encoding_value()) == scalar_m0_selector(wf.cu().arch());
    return (wf.barrier_state(barrier_operand_id(value, m0)) & 1u) != 0;
  }
  return true;
}

uint64_t MemoryWaitScoreboard::result_lanes(const Instruction &inst, Wavefront &wf) {
  return memory_lanes(inst, wf).result;
}

MemoryWaitScoreboard::MemoryLanes MemoryWaitScoreboard::memory_lanes(const Instruction &inst,
                                                                     Wavefront &wf) {
  if (wf.cu().arch() == rocjitsu::IsaFamily::Rdna2 &&
      !RegisterAccess(wf).vgpr_results_fit_allocation(inst)) {
    return {};
  }
  if (inst.is_memory_op() && wf.memory_destination_out_of_range(inst)) {
    if ((wf.cu().arch() == IsaFamily::Rdna3 || wf.cu().arch() == IsaFamily::Rdna3_5 ||
         wf.cu().arch() == IsaFamily::Rdna4 || wf.cu().arch() == IsaFamily::Cdna5) &&
        inst.amdgpu_memory_addressing() != MemoryAddressing::Flat) {
      return {wf.exec(), 0}; // Retain the counter slot without a register dependency.
    }
    return {};
  }
  const auto *issue = inst.amdgpu_memory_issue_info();
  if (const auto ordered = decoded_ordered_count_lanes(inst, wf)) {
    return {ordered->result, ordered->result};
  }
  uint64_t lanes = issue && !issue->exec_masked && !(inst.flags() & FIRST_ACTIVE_MEMORY_LANE)
                       ? (wf.wf_size() == 64 ? ~uint64_t{0} : uint64_t{0xffffffff})
                       : wf.memory_exec(inst);
  if (!(inst.flags() & CONDITIONAL_MEMORY_LANES)) {
    return {lanes, lanes};
  }
  RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  if (modifiers.exec_all_if_nonzero) {
    lanes = wave32_exec_all_if_nonzero(lanes);
  }
  if (modifiers.exec_whole_quads) {
    lanes = result_is_written(inst, wf) ? whole_active_quads(lanes) : 0;
  }
  if (lanes && modifiers.buffer_resource && !modifiers.scalar_buffer_words) {
    const auto selector = modifiers.buffer_resource->encoding_value();
    if (addr_calc::buffer_resource_range_is_backed(wf, selector)) {
      const auto word3 = RegisterAccess(wf).scalar_control_value(selector + 3);
      // A non-buffer descriptor consumes the counter position but writes no VGPR lanes.
      if (word3 && (*word3 >> 30)) {
        return {lanes, 0};
      }
    }
  }
  return {lanes, lanes};
}

MemoryWaitScoreboard::FlatLanes MemoryWaitScoreboard::flat_lanes(const Instruction &inst,
                                                                 Wavefront &wf,
                                                                 uint64_t shared_base,
                                                                 uint64_t shared_limit) {
  if (wf.memory_destination_out_of_range(inst)) {
    return {};
  }
  FlatLanes result{wf.memory_exec(inst), 0};
  RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  assert(modifiers.flat_address);
  const RegisterAccess registers(wf);
  uint64_t scalar = 0;
  if (const auto *operand = modifiers.flat_scalar_address) {
    const unsigned selector = operand->encoding_value();
    if (!resolve_scalar_register_range(wf, selector, 2)) {
      return {0, 0};
    }
    const auto lo = registers.scalar_control_value(selector);
    const auto hi = registers.scalar_control_value(selector + 1);
    if (!lo || !hi) {
      return {0, 0};
    }
    scalar = *lo | (uint64_t{*hi} << 32);
  }
  const auto arch = wf.cu().arch();
  const bool clips_private =
      arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  if (!result.requests || (!shared_base && !clips_private)) {
    return result;
  }
  const auto layout = flat_private_layout(arch);
  const int32_t segment_offset =
      flat_selects_segment_before_offset(arch) ? modifiers.flat_offset : 0;
  const bool vector_pointer32 = wf.flat_pointer32() && !modifiers.flat_scalar_address;
  const auto address = vector_pointer32
                           ? registers.block_data_register(*modifiers.flat_address, 0, false)
                           : registers.source_register(*modifiers.flat_address);
  const auto view = address ? vector_control(*registers.cu_, wf, *address) : std::nullopt;
  uint64_t remaining = result.requests;
  while (remaining) {
    const unsigned lane = std::countr_zero(remaining);
    remaining &= remaining - 1;
    const uint64_t vector = view && lane < wf.wf_size() ? view->lane(lane) : 0;
    uint64_t value =
        scalar +
        flat_vector_offset(vector,
                           modifiers.flat_scalar_address && arch == rocjitsu::IsaFamily::Cdna5,
                           modifiers.flat_scale) +
        modifiers.flat_offset;
    if (vector_pointer32) {
      value = static_cast<uint32_t>(value);
    }
    const uint64_t aperture_pointer = value - segment_offset;
    const bool shared = flat_in_shared_aperture(aperture_pointer, shared_base, shared_limit);
    // Private and global addresses use the same counter domain. Translation
    // matters only for GFX10 clipping or to disambiguate overlapping apertures.
    if (!shared && !clips_private) {
      continue;
    }
    const auto translated =
        translate_flat_address(wf, aperture_pointer, lane, layout, segment_offset);
    // GFX10.3 retains any complete element of a partial private tuple.
    // Its decoded width is the first element; GFX10.1 requires the complete transfer.
    if (clips_private && translated.private_address && translated.swizzled &&
        uint64_t{translated.private_offset} + modifiers.flat_access_bytes >
            wf.scratch_lane_size()) {
      result.requests &= ~(uint64_t{1} << lane);
      continue;
    }
    if (shared && !translated.swizzled) {
      result.shared |= uint64_t{1} << lane;
    }
  }
  return result;
}

static bool needs_buffer_payload_lanes(const Instruction &inst, rocjitsu::IsaFamily arch) {
  const auto name = inst.mnemonic();
  if (arch == rocjitsu::IsaFamily::Cdna5) {
    return name.starts_with("buffer_store_") || name.starts_with("buffer_atomic_");
  }
  return (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
          arch == rocjitsu::IsaFamily::Rdna4) &&
         (name.starts_with("buffer_store_") || name.starts_with("tbuffer_store_")) &&
         name.find("_format_") != std::string_view::npos;
}

bool MemoryWaitScoreboard::needs_prepared_payload_lanes(const Instruction &inst,
                                                        rocjitsu::IsaFamily arch) {
  if (arch == rocjitsu::IsaFamily::Rdna4 && inst.mnemonic().starts_with("image_atomic_")) {
    RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    return modifiers.image_atomic_data != nullptr;
  }
  return needs_buffer_payload_lanes(inst, arch);
}

void MemoryWaitScoreboard::check_image_atomic_payload(const Instruction &inst,
                                                      const Operand &payload, const Wavefront &wf,
                                                      uint64_t lanes) {
  // Bound GFX11 image atomics read VDATA for all EXEC lanes. GFX12 fetches the
  // payload only for in-bounds lanes selected during address preparation.
  if (wf.cu().arch() == rocjitsu::IsaFamily::Rdna4) {
    if (!inst.data()) {
      return;
    }
    lanes = inst.data_as<VectorMemState>()->lane_mask;
  }
  for (unsigned word = 0; word < static_cast<unsigned>(payload.size_bits()) / 32; ++word) {
    const auto reg = gfx115_source_vgpr(payload.encoding_value() + word, wf.num_vgprs());
    access({RegClass::VGPR, reg, 1}, lanes, 0xf, false);
  }
}

void MemoryWaitScoreboard::check_image_store_payload(const Instruction &inst, const Wavefront &wf) {
  const auto &data = *inst.data_as<VectorMemState>();
  RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  assert(modifiers.image_store_data);
  const uint32_t first = modifiers.image_store_data->encoding_value();
  const uint32_t words =
      data.buffer_d16 ? (data.buffer_components + 1) / 2 : data.buffer_components;
  for (uint32_t word = 0; word < words; ++word) {
    const auto reg = gfx115_source_vgpr(first + word, wf.num_vgprs());
    const bool half = data.buffer_d16 && 2 * word + 1 == data.buffer_components;
    access({RegClass::VGPR, reg, 1}, data.lane_mask, half ? 0x3 : 0xf, false);
  }
}

namespace {
// These encoded operations name all ordinary SGPRs in their operand lists.
bool direct_scalar_accesses(const Instruction &inst) {
  // A synthetic instruction can list every VGPR while hiding SGPRs.
  if (!inst.raw_encoding() || inst.amdgpu_operation() == Operation::Unknown) {
    return false;
  }
  if (inst.flags() & VALU) {
    // Sparse matrix operations can read a tied accumulator wider than
    // the listed VGPR result. Keep the detailed mixed-register check.
    if (inst.flags() & (MATRIX_OP | MATRIX_REGISTER_ACCESSES)) {
      return false;
    }
    // The remaining direct VALU families have no hidden SGPRs. READFIRSTLANE
    // names both registers and uses EXEC to select the source lane.
    return (inst.flags() & DIRECT_REGISTER_ACCESSES) ||
           inst.amdgpu_operation() == Operation::V_READFIRSTLANE_B32;
  }
  if (inst.flags() & SMEM) {
    return inst.flags() & SIMPLE_MEMORY_RESULT;
  }
  if (!(inst.flags() & SALU)) {
    return false;
  }
  // Ordinary SOP2 and SOPC instructions list all scalar operands except SCC.
  // A partial write may read the other half of its explicit destination.
  constexpr auto same_selectors = [](uint16_t sop2, uint16_t sopk, uint16_t sopc) {
    return sop2 == cdna5::encoding::kSop2 && sopk == cdna5::encoding::kSopk &&
           sopc == cdna5::encoding::kSopc;
  };
  static_assert(
      same_selectors(cdna4::encoding::kSop2, cdna4::encoding::kSopk, cdna4::encoding::kSopc));
  static_assert(
      same_selectors(rdna3::encoding::kSop2, rdna3::encoding::kSopk, rdna3::encoding::kSopc));
  static_assert(
      same_selectors(rdna3_5::encoding::kSop2, rdna3_5::encoding::kSopk, rdna3_5::encoding::kSopc));
  static_assert(
      same_selectors(rdna4::encoding::kSop2, rdna4::encoding::kSopk, rdna4::encoding::kSopc));
  const auto encoding = inst.encoding_id();
  if (encoding >= cdna5::encoding::kSop2 && encoding < cdna5::encoding::kSopk) {
    // CDNA4 also encodes a dynamic branch-stack push and exception return here.
    return !inst.writes_pc();
  }
  if (encoding == cdna5::encoding::kSopc) {
    // CDNA4 index-mode changes read and write a fieldless M0.
    return inst.amdgpu_operation() != Operation::S_SET_GPR_IDX_ON;
  }
  switch (inst.amdgpu_operation()) {
  case Operation::S_MOV_B32:
  case Operation::S_MOV_B64:
  case Operation::S_CMOV_B32:
  case Operation::S_CMOV_B64:
  case Operation::S_CBRANCH_SCC0:
  case Operation::S_CBRANCH_SCC1:
  case Operation::S_CBRANCH_VCCZ:
  case Operation::S_CBRANCH_VCCNZ:
  case Operation::S_CBRANCH_EXECZ:
  case Operation::S_CBRANCH_EXECNZ:
    return true;
  default:
    return false;
  }
}

// Cover implicit EXEC and fieldless condition registers before skipping
// fieldless operands. Both VCC halves share a shadow slot on the qualified targets.
bool implicit_scalar_pending(const Instruction &inst, const MemoryWaitShadow &shadow) {
  return shadow.pending({RegClass::SCC, 0, 1}, true) ||
         ((inst.flags() & (VALU | COND_BRANCH | EXPLICIT_REGISTER_ACCESSES)) &&
          (shadow.pending({RegClass::EXEC, 0, 2}, true) ||
           shadow.pending({RegClass::VCC, 0, 2}, true))) ||
         ((inst.flags() & EXPLICIT_REGISTER_ACCESSES) &&
          shadow.pending({RegClass::M0, 0, 1}, true));
}

bool scalar_operand_pending(const Operand &op, const MemoryWaitShadow &shadow,
                            const Wavefront &wf) {
  const auto first = static_cast<unsigned>(op.encoding_value());
  const unsigned width = std::max(1, (op.size_bits() + 31) / 32);
  // Require a complete ordinary SGPR range. CDNA4 redirects unallocated
  // sources to s0 and maps selectors 102 and 103 to FLAT_SCRATCH.
  if (!wf.has_direct_sgprs(first, width)) {
    // Avoid virtual register resolution for decoded immediates and numeric inlines.
    const auto encoding = op.decoded_scalar_encoding();
    if (encoding == Operand::ScalarEncoding::Immediate ||
        (encoding == Operand::ScalarEncoding::Selector &&
         resolve_src_scalar_statically(op.encoding_value()).has_value())) {
      return false;
    }
    // Both halves of each mask share a shadow byte. Probe the whole
    // register, including held source words, regardless of wave width.
    if (encoding == Operand::ScalarEncoding::Selector) {
      if (RegAllocation{kVccSelectorFirst, 2}.contains(first, width)) {
        return shadow.pending({RegClass::VCC, 0, 2}, true);
      }
      if (RegAllocation{kExecSelectorFirst, 2}.contains(first, width)) {
        return shadow.pending({RegClass::EXEC, 0, 2}, true);
      }
    }
    // Other special selectors and tuples crossing a register file need precise resolution.
    return !op.const_value().has_value();
  }
  // Ordinary SGPRs occupy consecutive shadow bytes. Resolve the file only
  // once, checking both pending results and held sources. An immediate in
  // this selector range may cause an extra overlap check.
  static_assert(kScalarSgprSelectorLast < MemoryWaitShadow::kSgprEncodingSlots);
  const size_t index = MemoryWaitShadow::index({RegClass::SGPR, static_cast<uint16_t>(first), 1});
  if (width == 1) {
    return shadow.test(index, true);
  }
  if (width == 2) {
    bool hit = shadow.test(index, true);
    hit |= shadow.test(index + 1, true);
    return hit;
  }
  for (unsigned i = 0; i < width; ++i) {
    if (shadow.test(index + i, true)) {
      return true;
    }
  }
  return false;
}

// Checking even unused sources is conservative. Only the detailed check reports hazards.
template <typename Probe> bool any_operand_matches(const Instruction &inst, const Probe &matches) {
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    if (matches(*inst.src_operand(i))) {
      return true;
    }
  }
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    if (matches(*inst.dst_operand(i))) {
      return true;
    }
  }
  return false;
}

// An operand supplied by a different backend can remap even a single lane.
bool has_known_provider(const Operand &op) {
  const auto *bound = op.delegate();
  return !bound ||
         (!bound->delegate() && typeid(*bound) == typeid(op) && op.execution_backend_available());
}

bool has_known_bindings(const Instruction &inst) {
  return !any_operand_matches(inst, [](const Operand &op) { return !has_known_provider(op); });
}

// Generated handlers reject a missing backend on any bound input or output.
// A provider can remap its own lanes without changing the factors or tied
// accumulator that a matrix handler reads directly from encoded indices.
bool bindings_allow_matrix_reads(const Instruction &inst) {
  return !any_operand_matches(inst, [](const Operand &op) {
    const auto *bound = op.delegate();
    if (!bound) {
      return false;
    }
    if (!op.execution_backend_available()) {
      return true;
    }
    // A matrix reads its inline accumulator as a scalar before acquiring
    // the factors. Substituting a vector here can fail the scalar read.
    return op.vgpr_msb_role() != VgprMsbRole::None && !op.decoded_vgpr() && bound->decoded_vgpr();
  });
}

// Native memory and matrix handlers can read encoded register indices even
// when an operand is bound. Restrict substituted inputs to whole, equally
// sized vector registers in ordinary arithmetic with a vector result.
bool redirected_vector_inputs(const Instruction &inst, const Wavefront &wf, bool remap) {
  if (!(inst.flags() & VALU) || (inst.flags() & (MATRIX_OP | MATRIX_REGISTER_ACCESSES)) ||
      !inst.has_builtin_operands(wf.cu().arch()) || !inst.num_dst_operands() ||
      !inst.dst_operand(0)->decoded_vgpr()) {
    return false;
  }
  // Keep subword selects and masks without a known input footprint on the
  // decoded path. A masked ternary handler declares which inputs participate.
  RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  // A valid dual pair reads both slots before masking either result.
  const bool dual = (inst.flags() & EXPLICIT_REGISTER_ACCESSES) &&
                    inst.amdgpu_secondary_operation() != Operation::Unknown;
  if (modifiers.sdwa || (!dual && (wf.exec() & ~wf.vgpr_write_mask()) &&
                         modifiers.masked_ternary == MaskedTernary::None)) {
    return false;
  }
  bool redirected = false;
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    const auto &src = *inst.src_operand(i);
    // An unallocated pair can alias s[0:1]. A pair spanning scalar regions
    // is invalid. Separate word lookups cannot determine either input mask.
    if (src.decoded_scalar_encoding() == Operand::ScalarEncoding::Selector) {
      const auto selector = src.encoding_value();
      const auto words = std::max(1, (src.size_bits() + 31) / 32);
      if ((static_cast<unsigned>(selector) <= kScalarSgprSelectorLast &&
           !wf.has_direct_sgprs(selector, words)) ||
          (words == 2 && (!src.is_wave_mask() || wf.wf_size() == 64) &&
           scalar_pair_crosses_register_region(wf, selector))) {
        return false;
      }
    }
    if (const auto *bound = src.delegate()) {
      // A bound condition can change which lanes read another operand.
      if (!src.decoded_vgpr() || src.size_bits() % 32 || src.size_bits() != bound->size_bits() ||
          (!bound->decoded_vgpr() &&
           (remap || bound->decoded_scalar_encoding() != Operand::ScalarEncoding::None))) {
        return false;
      }
      redirected = true;
    }
  }
  return redirected && has_known_bindings(inst);
}

} // namespace

void MemoryWaitScoreboard::check_instruction(const Instruction &inst, Wavefront &wf) {
  if (empty()) {
    return;
  }

  const auto arch = wf.cu().arch();
  const bool check_scalar = pending_scalar_;
  bool listed_vectors = inst.flags() & DIRECT_REGISTER_ACCESSES;
  // Decoding withdrew the listed-register shortcut for a wider accumulator.
  // A later binding may prevent that read. Keep the original pre-issue check.
  if (!listed_vectors && !check_scalar && (inst.flags() & MATRIX_REGISTER_ACCESSES) &&
      inst.has_builtin_operands(arch) && ScopedOperandDelegate::active()) [[unlikely]] {
    RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    listed_vectors =
        modifiers.matrix_inputs == MatrixInputs::WiderTied && !bindings_allow_matrix_reads(inst);
  }
  bool direct = listed_vectors;
  if ((inst.flags() & EXPLICIT_REGISTER_ACCESSES) && inst.has_builtin_operands(arch)) {
    direct = !check_scalar || !implicit_scalar_pending(inst, pending_);
  } else if (check_scalar) {
    const bool builtin = inst.has_builtin_operands(arch);
    // These SOPP waits, hints, bank selections and unconditional branches
    // have only an immediate operand.
    // SOPK waits have a separate threshold source that must still be checked
    // before the wait retires any producers.
    if ((inst.flags() & SALU) && inst.num_src_operands() == 1 && !inst.num_dst_operands()) {
      const auto op = inst.amdgpu_operation();
      if ((inst.is_waitcnt() && op != Operation::Unknown) || op == Operation::S_DELAY_ALU ||
          op == Operation::S_CLAUSE || op == Operation::S_NOP ||
          (builtin && (op == Operation::S_SET_VGPR_MSB || op == Operation::S_BRANCH))) {
        return;
      }
    }
    direct = builtin &&
             (arch == rocjitsu::IsaFamily::Cdna4 || arch == rocjitsu::IsaFamily::Rdna3 ||
              arch == rocjitsu::IsaFamily::Rdna3_5 || arch == rocjitsu::IsaFamily::Rdna4 ||
              arch == rocjitsu::IsaFamily::Cdna5) &&
             direct_scalar_accesses(inst) && !implicit_scalar_pending(inst, pending_);
  }
  if (inst.flags() & (SALU | SMEM)) {
    if (!check_scalar) {
      return;
    }
    const auto pending = [&](const Operand &op) {
      if (op.delegate()) [[unlikely]] {
        return true;
      }
      return !op.is_fieldless() && !op.decoded_vgpr() && scalar_operand_pending(op, pending_, wf);
    };
    if (direct && !any_operand_matches(inst, pending)) {
      return;
    }
    direct = false;
  }
  const bool cdna2_valu = arch == rocjitsu::IsaFamily::Cdna2 && (inst.flags() & VALU);
  // A clear register byte proves independence for every lane and byte mask.
  // Only a possible overlap needs the precise instruction-specific footprints.
  if (direct && !wf.gpr_idx_en()) {
    const bool remap = cdna2_valu || wf.vgpr_msb_mode() != 0;
    // A tuple that fits the allocation can still read v0 across a bank
    // boundary. A pending scalar result has no bearing on that alias.
    const bool check_bank = RegisterAccess::checks_valu_source_bank(arch);
    const auto limit = std::min<unsigned>(
        check_bank ? wf.vgpr_bank(false).count : wf.vgpr_alloc().count, REGISTER_SET_MAX_VGPRS);
    auto pending = [&](const Operand &op) __attribute__((always_inline)) {
      if (op.delegate()) [[unlikely]] {
        // A new explicit footprint must not bypass an existing detailed check.
        if (check_scalar || !listed_vectors || redirected_vector_inputs(inst, wf, remap)) {
          return true;
        }
      }
      const auto reg = op.decoded_vgpr();
      if (!reg) {
        return op.is_fieldless() ? op.is_vgpr()
                                 : check_scalar && scalar_operand_pending(op, pending_, wf);
      }
      unsigned index = reg->index;
      if (remap) [[unlikely]] {
        if (cdna2_valu) {
          index = apply_gpr_idx(wf, index, op.vgpr_msb_role());
        } else if (index < ACC_VGPR_OFFSET) {
          index += wf.vgpr_msb_for_role(op.vgpr_msb_role()) << 8;
        }
      }
      // A single register needs only the allocation bound and one shadow byte.
      if (reg->width == 1) [[likely]] {
        return index >= limit || pending_.pending_vgpr(static_cast<uint16_t>(index), 1);
      }
      if (index >= REGISTER_SET_MAX_VGPRS || index + reg->width > limit) {
        return true;
      }
      return pending_.pending_vgpr(static_cast<uint16_t>(index), reg->width);
    };
    if (!any_operand_matches(inst, pending)) {
      return;
    }
    // A CDNA4 matrix may name a0 at index 256 even when the wave owns fewer
    // than 256 registers in total. Check both banks before taking the precise
    // path. Require complete tuples so no ordinary source is redirected to v0.
    if (arch == IsaFamily::Cdna4 && (inst.flags() & MATRIX_REGISTER_ACCESSES) && !remap &&
        inst.has_builtin_operands(arch)) {
      static_assert(2 * ACC_VGPR_OFFSET <= REGISTER_SET_MAX_VGPRS);
      const auto matrix_pending = [&](const Operand &op) {
        const auto reg = op.decoded_vgpr();
        return op.delegate() || !reg ||
               !wf.unified_vgpr_range_is_allocated(reg->index, reg->width) ||
               pending_.pending_vgpr(reg->index, reg->width);
      };
      if (!any_operand_matches(inst, matrix_pending)) {
        return;
      }
    }
  }
  // Suppressed writes need no detailed checks even on a possible shadow hit.
  if (inst.is_empty_global_transpose(wf.exec()) ||
      (cdna2_valu && !cdna2::valu_destinations_in_range(inst, wf)) ||
      (inst.is_memory_op() && wf.memory_destination_out_of_range(inst))) {
    return;
  }
  check_instruction_pending(inst, wf);
}

namespace {
bool is_ds_src2(Operation operation) {
  switch (operation) {
  case Operation::DS_ADD_SRC2_F32:
  case Operation::DS_ADD_SRC2_U32:
  case Operation::DS_ADD_SRC2_U64:
  case Operation::DS_AND_SRC2_B32:
  case Operation::DS_AND_SRC2_B64:
  case Operation::DS_DEC_SRC2_U32:
  case Operation::DS_DEC_SRC2_U64:
  case Operation::DS_INC_SRC2_U32:
  case Operation::DS_INC_SRC2_U64:
  case Operation::DS_MAX_SRC2_F32:
  case Operation::DS_MAX_SRC2_F64:
  case Operation::DS_MAX_SRC2_I32:
  case Operation::DS_MAX_SRC2_I64:
  case Operation::DS_MAX_SRC2_U32:
  case Operation::DS_MAX_SRC2_U64:
  case Operation::DS_MIN_SRC2_F32:
  case Operation::DS_MIN_SRC2_F64:
  case Operation::DS_MIN_SRC2_I32:
  case Operation::DS_MIN_SRC2_I64:
  case Operation::DS_MIN_SRC2_U32:
  case Operation::DS_MIN_SRC2_U64:
  case Operation::DS_OR_SRC2_B32:
  case Operation::DS_OR_SRC2_B64:
  case Operation::DS_RSUB_SRC2_U32:
  case Operation::DS_RSUB_SRC2_U64:
  case Operation::DS_SUB_SRC2_U32:
  case Operation::DS_SUB_SRC2_U64:
  case Operation::DS_WRITE_SRC2_B32:
  case Operation::DS_WRITE_SRC2_B64:
  case Operation::DS_XOR_SRC2_B32:
  case Operation::DS_XOR_SRC2_B64:
    return true;
  default:
    return false;
  }
}

struct ImageSourceBytes {
  uint8_t active = 0;
  uint8_t quad = 0;
};

/// Return the byte masks for the active and helper lanes of each sampler input.
template <typename Read>
std::array<ImageSourceBytes, 12> image_sample_source_bytes(const RegisterModifiers &modifiers,
                                                           const Wavefront &wf, bool filter_taps,
                                                           Read read) {
  std::array<ImageSourceBytes, 12> result{};
  const auto &sample = *modifiers.image_sample_sources;
  const auto backed = [&](uint32_t reg, uint32_t words) {
    return scalar_selector_range_is_backed(wf, reg, words);
  };
  if (!backed(sample.sampler, 4)) {
    return result;
  }
  const uint32_t resource = modifiers.image_resource->encoding_value();
  const uint32_t word3 = read(resource + 3);
  const auto arch = wf.cu().arch();
  const bool gfx11 = arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
  if (has_gfx11_plus_image_operands(arch) &&
      has_unimplemented_image_sampler_controls(
          read_image_sampler_controls(arch, sample.sampler, read))) {
    return result;
  }
  const bool volume = (word3 >> 28) == kImage3d;
  if (gfx11 && volume && sample.gather) {
    return result;
  }
  const bool native_texture =
      !sample.query && uses_native_2d_sampler(arch, resource, sample.sampler, sample.dim,
                                              sample.unorm, read, backed);
  const bool native_filter = sample.linear_candidate && native_texture;
  const uint32_t filter = read(sample.sampler + 2);
  const uint32_t word1 = read(resource + 1);
  const bool compute_feedback =
      sample.filtered_feedback_candidate &&
      (sample.texel_fault || sample.lod_warning ||
       rdna_image_lod_warning_threshold(arch, read(resource + 5))) &&
      use_linear_image_path(arch, resource, sample.sampler, sample.dim, true, read, backed, true) &&
      compute_filtered_image_feedback(arch, sample.dim, word3, word1, filter, sample.mode,
                                      sample.offset, sample.compare);
  const bool linear =
      filter_taps ||
      (!native_filter &&
       (compute_feedback || (volume && !sample.query) ||
        ((!gfx11 && arch != rocjitsu::IsaFamily::Rdna4) ||
         (sample.linear_candidate &&
          use_linear_image_path(arch, resource, sample.sampler, sample.dim, true, read, backed)))));
  const bool gradients =
      sample.mode == ImageSampleMode::Derivatives || sample.mode == ImageSampleMode::Derivatives16;
  const auto mip = rdna_image_mip_range(arch, word1, word3);
  const bool rdna = arch_is_rdna(arch);
  const bool anisotropic =
      rdna && rdna_image_anisotropic_taps(sample.dim, filter, mip.first, mip.last, sample.gather);
  const bool needs_gradients =
      linear ? gradients || anisotropic ||
                   linear_image_needs_implicit_lod(filter, mip.first, mip.last, sample.gather,
                                                   rdna && sample.lod_warning)
             : (sample.lod_warning && ((filter >> 26) & 3u)) ||
                   graphics_image_needs_gradients(
                       sample.query,
                       graphics_sample_has_fixed_lod(sample.query, sample.lod_warning, filter,
                                                     native_texture)
                           ? 0u
                       : arch == rocjitsu::IsaFamily::Rdna4 ? (word1 >> 12) & 31u
                                                            : (word1 >> 16) & 15u,
                       sample.dim, sample.gather, filter);
  const bool quad = needs_gradients && (sample.mode == ImageSampleMode::Implicit ||
                                        sample.mode == ImageSampleMode::Bias);
  const bool a16 = modifiers.image_a16;
  const bool bias = sample.mode == ImageSampleMode::Bias;
  const unsigned gradient_start =
      unsigned(sample.offset) + unsigned(bias) + unsigned(sample.compare);
  const uint32_t gradient_components = sample.mode == ImageSampleMode::Derivatives16
                                           ? image_derivative_component_count(sample.dim)
                                           : 0;
  const uint16_t low16_words =
      image_prefix_low16_words(gradient_start, gradient_components, a16, bias, sample.offset);
  const unsigned prefix = modifiers.image_prefix_words;
  for (unsigned word = 0; word < prefix; ++word) {
    uint8_t bytes = image_prefix_word_bytes(word, low16_words);
    if (!linear && sample.offset && word == 0 && sample.dim == kImageDimCube) {
      bytes = 0;
    }
    if (bias && word == unsigned(sample.offset)) {
      bytes = linear || needs_gradients ? (a16 ? 0x3 : 0xf) : 0;
    }
    if (gradients && word >= gradient_start) {
      if (!needs_gradients) {
        bytes = 0;
      } else if (sample.mode == ImageSampleMode::Derivatives16 &&
                 image_derivative_component_count(sample.dim) == 1) {
        bytes = 0x3; // dx and dy each start in the low half of a separate word.
      }
    }
    result[word].active = bytes;
  }
  // Cube unfolding reads the derivative lanes' face selectors.
  const unsigned spatial = sample.dim == kImageDimCube && (!linear || rdna)
                               ? 3u
                               : image_derivative_component_count(sample.dim);
  const bool array = sample.dim == kImageDim1dArray || sample.dim == kImageDim2dArray;
  const unsigned count = sample.query && array ? spatial : modifiers.image_coordinate_count;
  for (unsigned component = 0; component < count; ++component) {
    auto &word = result[prefix + (a16 ? component / 2 : component)];
    const uint8_t bytes = a16 ? (component % 2 ? 0xc : 0x3) : 0xf;
    word.active |= bytes;
    if (quad && component < spatial) {
      word.quad |= bytes;
    }
  }
  return result;
}
} // namespace

void MemoryWaitScoreboard::check_instruction_pending(const Instruction &inst, Wavefront &wf) {
  // GFX10 checks synchronous EXEC destinations after successful execution. Static
  // liveness includes untaken conditional moves and control-flow paths.
  auto access = [&](RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write) {
    if (write && reg.cls == RegClass::EXEC && checks_gds_source_lifetime(wf.cu().arch())) {
      return;
    }
    // A load into the preserved bytes can also race the conversion. Only a producer
    // confined to those bytes adds a dependency beyond the ordinary write check.
    if (write && reg.cls == RegClass::VGPR && bytes != 0xf && lanes &&
        wf.cu().arch() == IsaFamily::Rdna4 && fp8_partial_destination(inst.amdgpu_operation()) &&
        pending_.pending(reg, false)) {
      check_pending(pending_.canonical(reg), lanes, uint8_t(0xf & ~bytes), false, kUnordered,
                    nullptr, bytes);
    }
    this->access(reg, lanes, bytes, write);
  };
  RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  // Routed image instructions validate their descriptors even with no result lanes.
  // Other RDNA2 memory returns, DS permutations and GET_RESINFO skip their sources
  // when the decoded destination tuple crosses the allocation.
  if (wf.cu().arch() == rocjitsu::IsaFamily::Rdna2 && inst.is_memory_wait_producer() &&
      (!inst.is_memory_op() || !modifiers.image_address) &&
      !RegisterAccess(wf).vgpr_results_fit_allocation(inst)) {
    return;
  }
  if (wf.discards_valu_result(inst)) {
    return;
  }
  // VOPD only executes its two operations in a wave32.
  if (wf.wf_size() != 32 && inst.amdgpu_secondary_operation() != Operation::Unknown) {
    return;
  }
  const bool gfx10 =
      wf.cu().arch() == rocjitsu::IsaFamily::Rdna1 || wf.cu().arch() == rocjitsu::IsaFamily::Rdna2;
  const bool gfx10_valu = gfx10 && (inst.flags() & VALU);
  const Operation operation = inst.amdgpu_operation();
  const MemoryAddressing addressing = inst.amdgpu_memory_addressing();
  const bool vector =
      (inst.flags() & (VALU | LDS)) || (inst.is_memory_op() && !(inst.flags() & (SALU | SMEM)));
  const bool scalar_lane_read = operation == Operation::V_READLANE_B32;
  const bool scalar_lane_write = operation == Operation::V_WRITELANE_B32;
  const bool first_lane = operation == Operation::V_READFIRSTLANE_B32;
  const bool selected_lane = scalar_lane_read || scalar_lane_write || first_lane;
  // Scaled WMMA reads full matrix tuples and selected scale lanes. Its
  // decoded destination width still requires the logical allocation check above.
  const auto *wmma_scale = modifiers.wmma_scale && inst.has_builtin_operands(wf.cu().arch())
                               ? &*modifiers.wmma_scale
                               : nullptr;
  const bool matrix = (inst.flags() & MATRIX_REGISTER_ACCESSES) || wmma_scale;
  const auto *memory_issue = inst.amdgpu_memory_issue_info();
  const bool ignores_exec = (inst.flags() & IGNORES_EXEC) || matrix || scalar_lane_read ||
                            scalar_lane_write || (memory_issue && !memory_issue->exec_masked);
  const uint64_t all_lanes = wf.wf_size() == 64 ? ~uint64_t{0} : uint64_t{0xffffffff};
  const auto ordered = decoded_ordered_count_lanes(inst, wf);
  uint64_t lanes = ordered ? ordered->contribution
                   : ignores_exec && !(inst.flags() & FIRST_ACTIVE_MEMORY_LANE)
                       ? all_lanes
                       : wf.memory_exec(inst);
  if ((wf.cu().arch() == rocjitsu::IsaFamily::Rdna1 ||
       wf.cu().arch() == rocjitsu::IsaFamily::Rdna2) &&
      (operation == Operation::DS_GWS_BARRIER || operation == Operation::DS_GWS_INIT ||
       operation == Operation::DS_GWS_SEMA_BR || operation == Operation::DS_GWS_SEMA_P ||
       operation == Operation::DS_GWS_SEMA_RELEASE_ALL || operation == Operation::DS_GWS_SEMA_V)) {
    lanes = RegisterAccess(wf).gds_source_lanes(inst);
  } else if (!ordered && wf.cu().arch() == rocjitsu::IsaFamily::Rdna2 && inst.is_memory_op()) {
    lanes = result_lanes(inst, wf);
  }
  if (const auto &output = modifiers.gfx10_export) {
    if ((wf.status_raw() & (1u << 18)) || !output->valid() || !wf.cu().shader_export_ready()) {
      return;
    }
    access({RegClass::EXEC, 0, static_cast<uint8_t>(wf.wf_size() / 32)}, ~uint64_t{0}, 0xf, false);
    output->for_each_source(wf.num_vgprs(), [&](unsigned, uint16_t reg) {
      access({RegClass::VGPR, reg, 1}, wf.exec(), 0xf, false);
    });
    return;
  }
  if (vector && (!ignores_exec || (ordered && ordered->result))) {
    access({RegClass::EXEC, 0, static_cast<uint8_t>(wf.wf_size() / 32)}, ~uint64_t{0}, 0xf, false);
  }
  const RegisterAccess registers(wf);
  if (const auto &output = modifiers.shader_export) {
    if (wf.shader_export_issue(*output) != ShaderExportIssue::Accept) {
      return;
    }
    access({RegClass::EXEC, 0, static_cast<uint8_t>(wf.wf_size() / 32)}, ~uint64_t{0}, 0xf, false);
    if (output->row_from_m0) {
      access({RegClass::M0, 0, 1}, ~uint64_t{0}, 0xf, false);
    }
    const uint64_t exported = output->source_lanes(wf.exec());
    output->for_each_source(wf.num_vgprs(), [&](unsigned, uint16_t reg) {
      access({RegClass::VGPR, reg, 1}, exported, 0xf, false);
    });
    return;
  }
  const bool gfx11 = wf.cu().arch() == rocjitsu::IsaFamily::Rdna3 ||
                     wf.cu().arch() == rocjitsu::IsaFamily::Rdna3_5;
  const bool gfx12_image_atomic =
      wf.cu().arch() == rocjitsu::IsaFamily::Rdna4 && modifiers.image_atomic_data;
  const bool gfx11_or_gfx12 = has_gfx11_plus_image_operands(wf.cu().arch());
  const bool gfx11_or_gfx12_sample = gfx11_or_gfx12 && modifiers.image_sample_sources;
  const bool check_image_result = modifiers.gfx10_lod_query_quad ||
                                  (gfx11_or_gfx12 && modifiers.image_address) ||
                                  gfx12_image_atomic || gfx11_or_gfx12_sample ||
                                  modifiers.image_resource_info || modifiers.bvh_resource;
  if (check_image_result) {
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto &dst = *inst.dst_operand(i);
      if (dst.decoded_vgpr() && !registers.destination_register(
                                    dst, true, bool(inst.flags() & RESERVES_UNWRITTEN_VGPR))) {
        if (!gfx12_image_atomic && !modifiers.bvh_resource) {
          return;
        }
        // BVH and GFX12 atomics read the scalar descriptor before suppressing vector work.
        lanes = 0;
        break;
      }
    }
  }
  // Dropped and unbound texture operations do not acquire coordinate or payload VGPRs.
  bool read_image_inputs = modifiers.image_reads_address;
  bool filter_taps = false;
  if (const auto *resource = modifiers.image_resource; resource && read_image_inputs) {
    const auto shape = registers.scalar_control_value(resource->encoding_value() + 3);
    const auto format = registers.scalar_control_value(resource->encoding_value() + 1);
    read_image_inputs =
        shape && format && !image_descriptor_is_unbound(wf.cu().arch(), *format, *shape);
    const auto arch = wf.cu().arch();
    const auto &sample = modifiers.image_sample_sources;
    if (read_image_inputs && has_gfx11_plus_image_operands(arch) &&
        !modifiers.image_resource_info && !(sample && sample->query)) {
      const uint32_t selector = resource->encoding_value();
      const uint32_t words = resource->size_bits() / 32;
      std::array<uint32_t, 8> descriptor{};
      if (!scalar_selector_range_is_backed(wf, selector, words)) {
        read_image_inputs = false;
      } else {
        for (uint32_t i = 0; i < words; ++i) {
          descriptor[i] = registers.scalar_control_value(selector + i).value_or(0);
        }
        const auto image = decode_image_resource(descriptor, arch, words == 4);
        const bool resident_mip =
            sample && image.min_lod && !sample->compare && !sample->offset && !sample->clamp &&
            scalar_selector_range_is_backed(wf, sample->sampler, 4) &&
            image.supports_resident_mip(
                sample->dim, sample->mode, sample->gather,
                registers.scalar_control_value(sample->sampler + 2).value_or(0));
        read_image_inputs =
            !image.uav3d &&
            !(sample && image.has_unqualified_sample_controls(arch, resident_mip)) &&
            !(resident_mip && image.min_lod > image.last_level * 256);
        // Match the sampler path at issue. Resident mips, compact and
        // compressed descriptors do not use the compute filter's quad lanes.
        filter_taps = read_image_inputs && words == 8 && !resident_mip && !image.compressed &&
                      sample && scalar_selector_range_is_backed(wf, sample->sampler, 4) &&
                      uses_rdna_filter_taps(
                          read_image_sampler_controls(arch, sample->sampler, [&](uint32_t reg) {
                            return registers.scalar_control_value(reg).value_or(0);
                          }));
        if (words == 8 && image.uses_linear_transfer_pitch() &&
            !native_block_filter(image.data_format)) {
          const auto bytes =
              buffer_format_bytes(image_srgb_storage_format(image.data_format, false));
          if (bytes.succeeded()) {
            read_image_inputs &= image.supports_linear_pitch(
                arch, sample && sample->dim == kImageDim2d, bytes.value());
          }
        }
      }
    }
  }
  if (modifiers.image_atomic_data && read_image_inputs) {
    check_image_atomic_payload(inst, *modifiers.image_atomic_data, wf, lanes);
  }
  if (modifiers.image_sample_sources && read_image_inputs) {
    const auto inputs =
        image_sample_source_bytes(modifiers, wf, filter_taps, [&](uint32_t selector) {
          return registers.scalar_control_value(selector).value_or(0);
        });
    const uint64_t helpers = ImageDerivativeQuad::source_lanes(lanes) & ~lanes;
    for (unsigned index = 0; index < inputs.size(); ++index) {
      const auto bytes = inputs[index];
      if (!bytes.active) {
        continue;
      }
      auto selector = modifiers.image_coordinates[index];
      if (has_gfx11_plus_image_operands(wf.cu().arch())) {
        selector = gfx115_source_vgpr(selector, wf.num_vgprs());
      } else if (selector >= wf.num_vgprs()) {
        continue;
      }
      const RegisterRef reg{RegClass::VGPR, static_cast<uint16_t>(selector), 1};
      if (bytes.quad == bytes.active) {
        access(reg, lanes | helpers, bytes.active, false);
      } else {
        access(reg, lanes, bytes.active, false);
        access(reg, helpers, bytes.quad, false);
      }
    }
  } else if (modifiers.image_address && read_image_inputs) {
    auto check_coordinate = [&](uint16_t reg, uint8_t bytes, uint64_t readers) {
      if (gfx11_or_gfx12 || modifiers.bvh_resource || modifiers.gfx10_lod_query_quad) {
        reg = gfx115_source_vgpr(reg, wf.num_vgprs());
      }
      if (reg < wf.num_vgprs()) {
        access({RegClass::VGPR, reg, 1}, readers, bytes, false);
      }
    };
    uint32_t components = modifiers.image_coordinate_count;
    uint32_t prefix = modifiers.image_prefix_words;
    if (const auto dim = modifiers.image_transfer_dim) {
      const uint32_t resource = modifiers.image_resource->encoding_value();
      const auto read = [&](uint32_t index) {
        return registers.scalar_control_value(index).value_or(0);
      };
      const auto backed = [&](uint32_t index, uint32_t count) {
        return scalar_selector_range_is_backed(wf, index, count);
      };
      if (!gfx11 || use_linear_image_path(wf.cu().arch(), resource, 0, *dim, false, read, backed)) {
        const uint32_t type = read(resource + 3) >> 28;
        const auto shape = image_coordinate_shape(type, true);
        const uint32_t slice = image_transfer_slice_coordinate(type, *dim, false, shape.has_y);
        components = image_transfer_coordinate_count(
            type, shape.has_y, shape.has_slice || type == kImage2dMsaaArray, slice);
      }
    }
    const RegisterModifiers::Gfx9ImageTuple &tuple = modifiers.gfx9_image_tuple;
    if (tuple.resource_selector != ~0u) {
      const std::optional<uint32_t> descriptor =
          registers.scalar_control_value(tuple.resource_selector + 3);
      const ImageCoordinateShape shape =
          image_coordinate_shape(descriptor.value_or(0) >> 28, tuple.image_array);
      components = shape.coordinates() + tuple.mip;
      const uint32_t dimensions = shape.spatial_dimensions();
      prefix =
          tuple.derivatives ? 2 * (modifiers.image_a16 ? (dimensions + 1) / 2 : dimensions) : 0;
    }
    for (uint32_t word = 0; word < prefix; ++word) {
      const uint16_t reg = modifiers.image_coordinates[word];
      check_coordinate(reg, image_prefix_word_bytes(word, modifiers.image_prefix_low16_words),
                       lanes);
    }
    const uint64_t coordinate_lanes =
        modifiers.gfx10_lod_query_quad ? ImageDerivativeQuad::source_lanes(lanes) : lanes;
    uint64_t ray_lanes = coordinate_lanes;
    if (const auto resource = modifiers.bvh_resource) {
      const auto word2 = registers.scalar_control_value(*resource + 2);
      const auto word3 = registers.scalar_control_value(*resource + 3);
      const auto last_node = word2 && word3 ? gfx11_bvh_last_node(*word2, *word3) : std::nullopt;
      if (!last_node) {
        ray_lanes = 0;
      } else {
        const bool pointer_flags =
            wf.cu().arch() != IsaFamily::Rdna2 && gfx11_bvh_pointer_flags_enabled(*word3);
        for (uint64_t pending = coordinate_lanes; pending; pending &= pending - 1) {
          const uint32_t lane = std::countr_zero(pending);
          const auto pointer_word = [&](unsigned i) {
            const auto index = gfx115_source_vgpr(modifiers.image_coordinates[i], wf.num_vgprs());
            return wf.debug_read_vgpr(index, lane);
          };
          uint64_t pointer = pointer_word(0);
          if (modifiers.bvh_pointer_words == 2) {
            pointer |= uint64_t{pointer_word(1)} << 32;
          }
          const bool fetch = [&] {
            if (modifiers.bvh_offset_words) {
              const bool eight = modifiers.bvh_offset_words == 1;
              const auto nodes =
                  gfx12_bvh_pair_nodes(pointer, pointer_word(10), eight ? 7 : pointer_word(11),
                                       *last_node, *word3, eight);
              return nodes[0].fetch || nodes[1].fetch;
            }
            return bvh_node_can_load(pointer, *last_node, pointer_flags);
          }();
          if (!fetch) {
            ray_lanes &= ~(uint64_t{1} << lane);
          }
        }
      }
    }
    for (uint32_t component = 0; component < components; ++component) {
      const uint32_t word = prefix + (modifiers.image_a16 ? component / 2 : component);
      check_coordinate(modifiers.image_coordinates[word],
                       modifiers.image_a16 ? (component % 2 ? 0xc : 0x3) : 0xf,
                       component < modifiers.bvh_pointer_words ||
                               (modifiers.bvh_offset_words && component >= 10)
                           ? coordinate_lanes
                           : ray_lanes);
    }
  }
  if (modifiers.exec_all_if_nonzero) {
    lanes = wave32_exec_all_if_nonzero(lanes);
  }
  if (modifiers.exec_whole_quads) {
    lanes = result_is_written(inst, wf) ? whole_active_quads(lanes) : 0;
  }
  bool read_buffer_address = true;
  bool read_buffer_offset = true;
  bool cdna5_type_mismatch = false;
  if (const auto *resource = modifiers.buffer_resource) {
    const auto arch = wf.cu().arch();
    const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
    unsigned first_resource_word = 0;
    if ((gfx11 || gfx12) && !modifiers.scalar_buffer_words) {
      const auto selector = resource->encoding_value();
      std::optional<uint32_t> control;
      if (addr_calc::buffer_resource_range_is_backed(wf, selector)) {
        control = registers.scalar_control_value(selector + 3);
      }
      const bool rdna4 = arch == rocjitsu::IsaFamily::Rdna4;
      const auto name = inst.mnemonic();
      const bool typed = addressing == MemoryAddressing::TypedBuffer;
      const bool formatted = typed || name.find("_format_") != std::string_view::npos;
      if (!control) {
        first_resource_word = 4;
        read_buffer_offset = read_buffer_address = false;
      } else {
        const bool non_buffer = (*control >> 30) != 0;
        cdna5_type_mismatch = arch == rocjitsu::IsaFamily::Cdna5 && non_buffer;
        const unsigned format = addr_calc::rdna_buffer_resource_format(arch, *control);
        if (formatted && (non_buffer || !format || (typed && !modifiers.encoded_buffer_format))) {
          // Format preparation reads only the descriptor's control word.
          first_resource_word = 3;
          read_buffer_offset = read_buffer_address = false;
        } else if (non_buffer || (rdna4 && !format)) {
          // RDNA4 reads the stride, bounds and control before fetching the base.
          first_resource_word = rdna4 ? 1 : 0;
          read_buffer_offset = read_buffer_address = false;
        } else if (gfx11 && !typed && !format) {
          // GFX11 raw address calculation has already consumed SOFFSET here.
          read_buffer_address = false;
        }
      }
      if (read_buffer_address && modifiers.buffer_offset) {
        const uint32_t offset = modifiers.buffer_offset->encoding_value();
        // MUBUF/MTBUF accept inline constants. VBUFFER uses a 7-bit register
        // selector, and CDNA5 stops before VADDR for encodings above M0.
        read_buffer_address =
            (gfx11 && resolve_src_scalar_statically(offset).has_value()) ||
            ((arch != rocjitsu::IsaFamily::Cdna5 || offset <= kModernM0Selector) &&
             resolve_scalar_register_range(wf, offset, 1).has_value());
      }
    }
    const auto words =
        registers.buffer_resource_registers(*resource, modifiers.scalar_buffer_words);
    for (unsigned word = first_resource_word; word < words.size(); ++word) {
      if (words[word]) {
        access(*words[word], ~uint64_t{0}, 0xf, false);
      }
    }
  }
  // FLAT's result ordering depends on its planned memory domains. The issuer
  // checks those results after checking address sources, still before execution.
  if (inst.is_memory_wait_producer() && addressing != MemoryAddressing::Flat) {
    const uint64_t results = ordered                                     ? ordered->result
                             : (inst.flags() & CONDITIONAL_MEMORY_LANES) ? result_lanes(inst, wf)
                                                                         : lanes;
    check_memory_result(inst, wf, results, modifiers);
  }
  // SUBREV permutes VSRC1, unlike other integer DPP instructions.
  const bool reverse_dpp =
      (operation == Operation::V_SUBREV_U32 || operation == Operation::V_SUBREV_CO_U32 ||
       operation == Operation::V_SUBREV_NC_U32 || operation == Operation::V_SUBREV_CO_CI_U32) &&
      (wf.cu().arch() == rocjitsu::IsaFamily::Rdna3 ||
       wf.cu().arch() == rocjitsu::IsaFamily::Rdna4);
  const bool split_packed_dpp = (modifiers.dpp || modifiers.dpp8) &&
                                operation == Operation::V_PK_FMAC_F16 &&
                                (wf.cu().arch() == rocjitsu::IsaFamily::Rdna3 ||
                                 wf.cu().arch() == rocjitsu::IsaFamily::Rdna3_5 ||
                                 wf.cu().arch() == rocjitsu::IsaFamily::Rdna4);
  const bool packed_accumulate_dpp =
      split_packed_dpp ||
      ((modifiers.dpp || modifiers.dpp8) && operation == Operation::V_PK_FMAC_F16 &&
       (wf.cu().arch() == rocjitsu::IsaFamily::Rdna1 ||
        wf.cu().arch() == rocjitsu::IsaFamily::Rdna2));
  // The compact packed accumulator is an implicit source before the encoded A and B.
  const Operand *routed_source =
      (reverse_dpp || packed_accumulate_dpp) ? inst.src_operand(1) : modifiers.src0;
  const bool native_ternary = modifiers.masked_ternary == MaskedTernary::DppDestinations;
  // A custom backend can read inputs excluded by the wave's VGPR write mask.
  const bool masked_ternary = modifiers.masked_ternary != MaskedTernary::None &&
                              inst.has_builtin_operands(wf.cu().arch()) && has_known_bindings(inst);
  const bool native_dpp_ldexp_or_fixup =
      arch_is_rdna(wf.cu().arch()) &&
      (operation == Operation::V_LDEXP_F16 || operation == Operation::V_LDEXP_F32 ||
       operation == Operation::V_DIV_FIXUP_F16);
  const bool destination_filtered_sources =
      masked_ternary || native_ternary || native_dpp_ldexp_or_fixup;
  uint64_t source_lanes = lanes;
  uint64_t src0_lanes = lanes;
  uint64_t destination_lanes = lanes;
  const bool routed = modifiers.dpp || modifiers.dpp8;
  if (routed) {
    const auto plan =
        modifiers.dpp
            ? dpp::make_dpp_plan(wf.wf_size(), modifiers.control, modifiers.row_mask,
                                 modifiers.bank_mask, modifiers.bound_ctrl, modifiers.fi, wf.exec(),
                                 modifiers.inactive_uses_bound_ctrl)
            : dpp::make_dpp8_plan(wf.wf_size(), modifiers.control, modifiers.fi, wf.exec());
    destination_lanes &= plan.row_bank_mask & plan.source_write_mask;
    if (destination_filtered_sources) {
      source_lanes = destination_lanes;
    }
    src0_lanes = dpp::dpp_physical_source_mask(plan, lanes, wf.wf_size());
  }
  if (masked_ternary) {
    destination_lanes &= wf.vgpr_write_mask();
    // Routed X is staged or fetched before the wave write mask is applied.
    if (!routed) {
      src0_lanes = source_lanes = destination_lanes;
    } else if (!native_ternary) {
      source_lanes = destination_lanes;
    }
  }
  if (modifiers.ds_permutation != DsPermutation::None) {
    std::optional<RegisterRef> address;
    if (modifiers.src1) {
      address = registers.source_register(*modifiers.src1);
      if (address) {
        access(*address, lanes, 0xf, false);
      }
    }
    const auto data = registers.source_register(*modifiers.src0);
    if (!data || !pending_.pending(*data)) {
      return;
    }
    uint64_t source_lanes = 0;
    if (modifiers.ds_permutation == DsPermutation::Permute) {
      source_lanes = lanes;
    } else {
      const auto group_width = ds_permute_group_width(wf.cu().arch(), wf.wf_size());
      uint64_t remaining = lanes;
      while (remaining) {
        const unsigned lane = std::countr_zero(remaining);
        remaining &= remaining - 1;
        const bool swizzle = modifiers.ds_permutation == DsPermutation::Swizzle;
        const unsigned source =
            swizzle ? ds_swizzle_lane(lane, modifiers.ds_offset)
                    : ds_permute_lane(
                          lane,
                          address ? registers.vector_control_value(*address, lane).value_or(0) : 0,
                          modifiers.ds_offset, group_width);
        if (modifiers.ds_permutation == DsPermutation::BpermuteFi ||
            (lanes & (uint64_t{1} << source))) {
          source_lanes |= uint64_t{1} << source;
        }
      }
    }
    access(*data, source_lanes, 0xf, false);
    return;
  }
  // SRC2 has one register input beyond EXEC (checked above). Its other
  // operand comes from the data share. Both pending-state paths use the
  // address register selected by execution, including its VGPR0 fallback.
  if (wf.cu().arch() == rocjitsu::IsaFamily::Cdna1 && is_ds_src2(operation)) {
    const auto reg = cdna1::ds_src2_address_register(inst.src_operand(0)->encoding_value(),
                                                     wf.vgpr_alloc().count);
    access({RegClass::VGPR, reg, 1}, lanes, 0xf, false);
    return;
  }
  const bool ds = inst.is_memory_op() &&
                  (addressing == MemoryAddressing::Lds || addressing == MemoryAddressing::Gds ||
                   addressing == MemoryAddressing::DirectLds);
  const bool ds_vgpr0 = ds && wf.cu().arch() == rocjitsu::IsaFamily::Rdna2 &&
                        RegisterAccess::ds_sources_use_vgpr0(inst);
  const auto check_ds_source = [&](const Operand &operand) {
    registers.for_each_ds_source_range(operand, true, [&](RegisterRef reg) {
      access(reg, lanes, operand.register_byte_mask(), false);
    });
  };
  if (!pending_scalar_ && ds) {
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      if (!inst.tracks_explicit_source(i)) {
        continue;
      }
      if (const auto *op = inst.src_operand(i); op && op->is_vgpr()) {
        if (ds_vgpr0) {
          check_ds_source(*op);
        } else if (auto reg = registers.source_register(
                       *op, op == modifiers.wordwise_source0 || op == modifiers.wordwise_source1)) {
          access(*reg, lanes, op->register_byte_mask(), false);
        }
      }
    }
    return;
  }
  const bool hwreg_read = operation == Operation::S_GETREG_B32;
  const bool hwreg_write =
      operation == Operation::S_SETREG_B32 || operation == Operation::S_SETREG_IMM32_B32;
  const Operand *hwreg = hwreg_read    ? inst.src_operand(0)
                         : hwreg_write ? inst.dst_operand(0)
                                       : nullptr;
  if (hwreg && hwreg_accesses_scc(wf, hwreg->encoding_value(), hwreg_write)) {
    access({RegClass::SCC, 0, 1}, ~uint64_t{0}, 0xf, hwreg_write);
  }
  auto scalar_register = [&](uint32_t selector, uint8_t width,
                             bool write) -> std::optional<RegisterRef> {
    if (width == 2 && scalar_pair_crosses_register_region(wf, selector)) {
      return std::nullopt;
    }
    const auto base = scalar_register_for_selector(wf, selector);
    if (base && base->storage == ScalarRegisterStorage::SGPR &&
        scalar_gpr_out_of_range(wf, selector, width)) {
      if (write) {
        return std::nullopt;
      }
      selector = 0;
    }
    const auto range = write ? resolve_scalar_destination_range(wf, selector, width)
                             : resolve_scalar_register_range(wf, selector, width);
    return range ? range->register_ref() : std::nullopt;
  };
  auto resolve = [&](const Operand &op, bool write) -> std::optional<RegisterRef> {
    if (write && (inst.flags() & COND_BRANCH) && &op == inst.dst_operand(0) &&
        (operation == Operation::S_SUBVECTOR_LOOP_BEGIN ||
         operation == Operation::S_SUBVECTOR_LOOP_END) &&
        gfx10) {
      // BEGIN skips its scratch write on empty raw EXEC. END reads scratch on
      // every path and overwrites it only to start the high pass.
      const auto selector = op.encoding_value();
      const bool writes_scratch =
          operation == Operation::S_SUBVECTOR_LOOP_BEGIN
              ? wf.exec_raw() != 0
              : (wf.exec_raw() >> 32) == 0 &&
                    registers.scalar_control_value(selector).value_or(0) != 0;
      if (!writes_scratch) {
        return std::nullopt;
      }
      const auto range = resolve_scalar_destination_range(wf, selector, 1);
      return range ? range->register_ref() : std::nullopt;
    }
    // CDNA5 binds the banked matrix inputs directly, including scaled
    // forms. Their scale words have no bank role and follow the delegate.
    // Keep the original pre-issue probe when the handler rejects the factors.
    if ((inst.flags() & MATRIX_OP) && !write && op.delegate() &&
        modifiers.matrix_inputs != MatrixInputs::Rejected &&
        (modifiers.matrix_inputs != MatrixInputs::FullWave32 ||
         is_gfx1251_wmma_execution_state_valid(wf.wf_size(), wf.exec())) &&
        op.vgpr_msb_role() != VgprMsbRole::None && op.decoded_vgpr() &&
        wf.cu().arch() == IsaFamily::Cdna5 && inst.has_builtin_operands(IsaFamily::Cdna5) &&
        bindings_allow_matrix_reads(inst)) {
      return registers.encoded_matrix_source(op);
    }
    // MMA execution applies GPR_IDX only to ordinary VGPRs, never its
    // separate accumulator bank. Keep that bank's decoded identity intact.
    if (matrix && wf.cu().arch() == rocjitsu::IsaFamily::Rdna3_5) {
      if (auto reg = registers.gfx115_wmma_register(op, write)) {
        return reg;
      }
    }
    if (matrix) {
      if (auto reg = op.to_register_ref(); reg && reg->cls == RegClass::ACC_VGPR) {
        reg->cls = RegClass::VGPR;
        reg->index += ACC_VGPR_OFFSET;
        return reg;
      }
    }
    // Explicit vector mask operands use the wave width before range validation:
    // a wave32 mask may occupy VCC_HI without also accessing the next selector.
    const bool wave_mask = vector && !op.is_vgpr() && op.size_bits() == 64 &&
                           (write || (modifiers.src2_is_wave_mask && &op == inst.src_operand(2)));
    if (wave_mask && op.has_register_selector() && !op.const_value()) {
      return scalar_register(op.encoding_value(), wf.wf_size() / 32, write);
    }
    if (gfx10_valu && !write && op.is_vgpr()) {
      return registers.gfx10_valu_source_vgpr(op);
    }
    if (!write && wf.flat_pointer32() && &op == modifiers.flat_address &&
        !modifiers.flat_scalar_address) {
      return registers.block_data_register(op, 0, false);
    }
    auto reg = write ? registers.destination_register(op)
                     : registers.source_register(op, &op == modifiers.wordwise_source0 ||
                                                         &op == modifiers.wordwise_source1);
    if (!reg) {
      if (auto special = op.to_special_reg_class()) {
        reg =
            RegisterRef{*special, 0, static_cast<uint8_t>(std::max(1, (op.size_bits() + 31) / 32))};
      }
    }
    if (op.has_register_selector() && op.size_bits() && !op.const_value() &&
        (!reg || is_special_reg_class(reg->cls))) {
      if (auto range = resolve_scalar_register_range(wf, op.encoding_value(),
                                                     std::max(1, (op.size_bits() + 31) / 32))) {
        reg = range->register_ref();
      } else if (!write && op.encoding_value() == 253) {
        reg = RegisterRef{RegClass::SCC, 0, 1};
      }
    }
    if (!reg) {
      return std::nullopt;
    }
    if (reg->cls == RegClass::SGPR) {
      return scalar_register(reg->index, reg->width, write);
    }
    if (reg->cls == RegClass::TTMP) {
      return scalar_register(kTtmpSelectorFirst + reg->index, reg->width, write);
    }
    if (wave_mask) {
      reg->width = static_cast<uint8_t>(wf.wf_size() / 32);
    }
    if (op.is_fieldless() && (vector || (inst.flags() & (COND_BRANCH | BRANCH_STACK))) &&
        (reg->cls == RegClass::EXEC || reg->cls == RegClass::VCC)) {
      reg->width = static_cast<uint8_t>(wf.wf_size() / 32);
    }
    return reg;
  };
  if (modifiers.valu_permutation != ValuPermutation::None) {
    const auto kind = modifiers.valu_permutation;
    if (kind == ValuPermutation::Swap16 || kind == ValuPermutation::Swap32) {
      const unsigned stride = kind == ValuPermutation::Swap16 ? 16 : 32;
      const auto lower = valu_swap_write_lanes(lanes, wf.wf_size(), stride, false);
      const auto upper = valu_swap_write_lanes(lanes, wf.wf_size(), stride, true);
      for (unsigned i = 0; i < 2; ++i) {
        const auto &operand = *inst.dst_operand(i);
        if (const auto reg = resolve(operand, false)) {
          access(*reg, i ? upper >> stride : lower << stride, 0xf, false);
        }
        if (const auto reg = resolve(operand, true)) {
          access(*reg, i ? lower : upper, 0xf, true);
        }
      }
      return;
    }
    const bool variable = kind == ValuPermutation::Perm16Var || kind == ValuPermutation::X16Var;
    const bool row16 = variable || kind == ValuPermutation::Perm16 || kind == ValuPermutation::X16;
    const auto *selector = kind == ValuPermutation::Perm64 ? nullptr : inst.src_operand(1);
    const auto *group = kind == ValuPermutation::Perm64 || variable ? nullptr : inst.src_operand(2);
    auto check_control = [&](const Operand *operand, uint64_t used_lanes, bool per_lane) {
      if (operand && used_lanes) {
        if (const auto reg = resolve(*operand, false)) {
          access(*reg, reg->cls == RegClass::VGPR ? (per_lane ? used_lanes : 1) : ~uint64_t{0}, 0xf,
                 false);
        }
      }
    };
    check_control(selector, row16 && !variable ? lanes & 0x00ff00ff00ff00ffull : lanes, variable);
    check_control(group, row16 ? lanes & 0xff00ff00ff00ff00ull : lanes, false);
    auto control = [&](const Operand *operand, unsigned lane) -> uint32_t {
      if (!operand) {
        return 0;
      }
      if (const auto value = operand->const_value()) {
        return *value;
      }
      if (const auto reg = resolve(*operand, false); reg && reg->cls == RegClass::VGPR) {
        return registers.vector_control_value(*reg, lane).value_or(0);
      }
      return registers.scalar_control_value(operand->encoding_value()).value_or(0);
    };
    const uint32_t low = variable ? 0 : control(selector, 0);
    const uint32_t high = control(group, 0);
    const auto permutation = valu_permutation_lanes(
        kind, lanes, wf.wf_size(), high, row16, modifiers.fi, modifiers.bound_ctrl,
        [&](unsigned lane) {
          return variable ? control(selector, lane)
                 : row16  ? (((lane & 15) < 8 ? low : high) >> ((lane & 7) * 4)) & 15
                          : low;
        });
    const auto [read_lanes, write_lanes] = permutation;
    if (read_lanes) {
      if (const auto reg = resolve(*inst.src_operand(0), false)) {
        access(*reg, reg->cls == RegClass::VGPR ? read_lanes : ~uint64_t{0}, 0xf, false);
      }
    }
    if (const auto reg = resolve(*inst.dst_operand(0), true)) {
      access(*reg, write_lanes, 0xf, true);
    }
    return;
  }
  if (inst.flags() & (RELATIVE_SGPR_SOURCE | RELATIVE_SGPR_DESTINATION)) {
    access({RegClass::M0, 0, 1}, ~uint64_t{0}, 0xf, false);
    const bool split = operation == Operation::S_MOVRELSD_2_B32;
    const bool source_relative = inst.flags() & RELATIVE_SGPR_SOURCE;
    const bool destination_relative = inst.flags() & RELATIVE_SGPR_DESTINATION;
    const auto &destination = *inst.dst_operand(0);
    if (destination_relative &&
        !relative_scalar_selector(wf, destination.encoding_value(), wf.m0(),
                                  std::max(1, destination.size_bits() / 32), true, split)) {
      return;
    }
    auto check_relative = [&](const Operand &operand, bool relative, bool write) {
      if (!relative) {
        if (auto reg = resolve(operand, write)) {
          access(*reg, ~uint64_t{0}, 0xf, write);
        }
        return;
      }
      const unsigned width = std::max(1, operand.size_bits() / 32);
      const auto selector =
          relative_scalar_selector(wf, operand.encoding_value(), wf.m0(), width, write, split)
              .value_or(0);
      if (const auto reg = scalar_register(selector, width, write)) {
        access(*reg, ~uint64_t{0}, 0xf, write);
      }
    };
    check_relative(*inst.src_operand(0), source_relative, false);
    check_relative(*inst.dst_operand(0), destination_relative, true);
    return;
  }
  if (inst.flags() & (RELATIVE_VGPR_SOURCE | RELATIVE_VGPR_DESTINATION)) {
    access({RegClass::M0, 0, 1}, ~uint64_t{0}, 0xf, false);
    const bool swap = operation == Operation::V_SWAPREL_B32;
    const bool source_relative = inst.flags() & RELATIVE_VGPR_SOURCE;
    const bool destination_relative = inst.flags() & RELATIVE_VGPR_DESTINATION;
    const bool split = swap || operation == Operation::V_MOVRELSD_2_B32;
    const auto *source = swap ? inst.dst_operand(1) : inst.src_operand(0);
    const auto *destination = inst.dst_operand(0);
    auto relative = [&](const Operand &operand, uint32_t offset) -> std::optional<RegisterRef> {
      const auto reg = operand.to_register_ref();
      std::optional<uint32_t> base;
      if (reg && reg->cls == RegClass::VGPR) {
        base = reg->index + (wf.vgpr_msb_for_role(operand.vgpr_msb_role()) << 8);
      }
      const auto index = relative_vgpr_index(base, offset, operand.vgpr_count(),
                                             wf.vgpr_alloc().count, wf.cu().arch());
      if (!index) {
        return std::nullopt;
      }
      return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(*index),
                         static_cast<uint8_t>(operand.vgpr_count())};
    };
    auto dst = destination_relative
                   ? relative(*destination, split ? (wf.m0() >> 16) & 0x3ffu : wf.m0())
                   : resolve(*destination, true);
    if (destination_relative && !dst) {
      return;
    }
    auto src = source_relative ? relative(*source, split ? wf.m0() & 0x3ffu : wf.m0())
                               : resolve(*source, false);
    if (source_relative && !src) {
      if (swap) {
        return;
      }
      // MOVREL's invalid relative source uses the executor's v0 fallback.
      src = RegisterRef{RegClass::VGPR, 0, static_cast<uint8_t>(source->vgpr_count())};
    }
    const auto source_bytes =
        modifiers.sdwa ? sdwa::sdwa_src_byte_mask(modifiers.src0_selection) : 0xf;
    const auto destination_bytes =
        modifiers.sdwa ? sdwa::sdwa_dst_byte_mask(modifiers.dst_selection, modifiers.dst_unused)
                       : 0xf;
    if (src && lanes) {
      access(*src, src->cls == RegClass::VGPR ? src0_lanes : ~uint64_t{0}, source_bytes, false);
    }
    if (dst) {
      access(*dst, destination_lanes, destination_bytes, true);
    }
    if (swap) {
      access(*dst, lanes, 0xf, false);
      access(*src, lanes, 0xf, true);
    }
    return;
  }
  if (selected_lane) {
    const auto *selector = first_lane ? nullptr : inst.src_operand(inst.num_src_operands() - 1);
    // WRITELANE's tied VDST precedes SRC0 on older targets and follows SRC1 on newer ones.
    if (scalar_lane_write && selector == inst.dst_operand(0)) {
      selector = inst.src_operand(inst.num_src_operands() - 2);
    }
    if (selector) {
      if (auto reg = resolve(*selector, false)) {
        access(*reg, ~uint64_t{0}, 0xf, false);
      }
    }
    const auto immediate_lane = selector ? selector->const_value() : std::nullopt;
    const unsigned lane =
        first_lane
            ? ((wf.exec_raw() & all_lanes) ? std::countr_zero(wf.exec_raw() & all_lanes) : 0)
            : (immediate_lane
                   ? *immediate_lane
                   : registers.scalar_control_value(selector->encoding_value()).value_or(0)) &
                  (wf.wf_size() - 1);
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      if (!inst.tracks_explicit_source(i)) {
        continue;
      }
      const auto *op = inst.src_operand(i);
      if (op == selector || (scalar_lane_write && op == inst.dst_operand(0))) {
        continue;
      }
      if (auto reg = resolve(*op, false)) {
        access(*reg, reg->cls == RegClass::VGPR ? uint64_t{1} << lane : ~uint64_t{0}, 0xf, false);
      }
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      if (auto reg = resolve(*inst.dst_operand(i), true)) {
        access(*reg, reg->cls == RegClass::VGPR ? uint64_t{1} << lane : ~uint64_t{0}, 0xf, true);
      }
    }
    return;
  }
  std::optional<uint64_t> selection;
  if ((operation == Operation::V_CNDMASK_B16 || operation == Operation::V_CNDMASK_B32) && lanes) {
    // Check the condition dependency before using its current value to select sources.
    const auto *condition = inst.num_src_operands() > 2 ? inst.src_operand(2) : nullptr;
    if (!condition || condition->is_fieldless()) {
      if (lanes & 0xffffffffu) {
        access({RegClass::VCC, 0, 1}, ~uint64_t{0}, 0xf, false);
      }
      if (lanes >> 32) {
        access({RegClass::VCC, 1, 1}, ~uint64_t{0}, 0xf, false);
      }
      selection = wf.vcc_mask();
    } else {
      if (auto reg = resolve(*condition, false)) {
        access(*reg, ~uint64_t{0}, 0xf, false);
      }
      if (condition->encoding_value() == 124) {
        // NULL denotes zero for the whole mask, not a NULL/M0 register pair.
        selection = 0;
      } else if (auto value = condition->const_value()) {
        selection = *value;
      } else if (auto lo = registers.scalar_control_value(condition->encoding_value())) {
        selection = *lo;
        if (wf.wf_size() == 64) {
          const auto selector = condition->encoding_value();
          if (selector == 251 || selector == 106) {
            selection = wf.vcc_mask();
          } else if (selector == 252 || selector == 126) {
            selection = wf.exec();
          } else if (auto hi = registers.scalar_control_value(selector + 1)) {
            *selection |= uint64_t{*hi} << 32;
          } else {
            selection.reset();
          }
        }
      }
    }
  }
  const Operand *buffer_payload =
      needs_buffer_payload_lanes(inst, wf.cu().arch()) ? inst.src_operand(0) : nullptr;
  const bool reads_buffer_payload =
      wf.cu().arch() == rocjitsu::IsaFamily::Cdna5 ? !cdna5_type_mismatch : read_buffer_address;
  auto check_operand = [&](const Operand *op, bool write) {
    const bool mix_preservation =
        !write && op == inst.dst_operand(0) &&
        (operation == Operation::V_MAD_MIXLO_F16 || operation == Operation::V_MAD_MIXHI_F16 ||
         operation == Operation::V_FMA_MIXLO_F16 || operation == Operation::V_FMA_MIXHI_F16 ||
         operation == Operation::V_FMA_MIXLO_BF16 || operation == Operation::V_FMA_MIXHI_BF16);
    if (mix_preservation || !op || op == hwreg || op == modifiers.buffer_resource ||
        (!write && op == modifiers.buffer_address && !read_buffer_address) ||
        (!write && op == buffer_payload && !reads_buffer_payload) ||
        (!write && op == modifiers.buffer_offset && !read_buffer_offset) ||
        (!write && gfx11_or_gfx12_sample && !modifiers.image_reads_address && !op->is_vgpr()) ||
        op == modifiers.image_address || op == modifiers.image_atomic_data ||
        op == modifiers.image_store_data || (!pending_scalar_ && !op->is_vgpr())) {
      return;
    }
    if (!write && ds_vgpr0 && op->decoded_vgpr()) {
      check_ds_source(*op);
      return;
    }
    if (op == modifiers.block_data) {
      for (uint32_t word = 0; word < kBlockDwordCount; ++word) {
        if (block_dword_enabled(wf.m0(), word)) {
          if (const auto reg = registers.block_data_register(*op, word, write)) {
            access(*reg, lanes, 0xf, write);
          }
        }
      }
      return;
    }
    auto reg = resolve(*op, write);
    if (!reg || reg->cls == RegClass::ACC_VGPR) {
      return;
    }
    if (!write && split_packed_dpp && op == routed_source) {
      access(*reg, destination_lanes, 0x3, false);
      access(*reg, src0_lanes, 0xc, false);
      return;
    }
    // gfx1201 DPP8/DPP16 SUBREV substitutes zero for a scalar/inline SRC1.
    if (!write && reverse_dpp && (modifiers.dpp || modifiers.dpp8) && op == routed_source &&
        reg->cls != RegClass::VGPR && wf.cu().arch() == rocjitsu::IsaFamily::Rdna4) {
      return;
    }
    uint64_t accessed_lanes = reg->cls != RegClass::VGPR ? ~uint64_t{0}
                              : write                    ? destination_lanes
                              : op == routed_source      ? src0_lanes
                                                         : source_lanes;
    if (!write && op == buffer_payload && inst.data() && inst.data()->tag() == GLOBAL_MEM) {
      const auto &data = *inst.data_as<VectorMemState>();
      accessed_lanes =
          wf.cu().arch() == rocjitsu::IsaFamily::Cdna5 ? data.exec_mask : data.lane_mask;
    }
    if (!write && !destination_lanes && modifiers.dpp && reg->cls != RegClass::VGPR &&
        wf.cu().arch() == rocjitsu::IsaFamily::Rdna3_5 && operation == Operation::V_ADD_F32 &&
        op == inst.src_operand(1)) {
      return;
    }
    // Uniform inputs are skipped when none of their consumers participate.
    if (!write && !source_lanes && reg->cls != RegClass::VGPR &&
        (routed ? destination_filtered_sources && op != routed_source : masked_ternary)) {
      return;
    }
    if (!write && op == modifiers.dpp_masked_compare_rhs) {
      if (!destination_lanes) {
        return;
      }
      if (reg->cls == RegClass::VGPR) {
        accessed_lanes &= destination_lanes;
      }
    }
    if (!write && reg->cls == RegClass::VGPR && (inst.flags() & COMPACT_WAVE64_MEMORY_RESULT)) {
      accessed_lanes &= UINT32_MAX;
    }
    if (!write && modifiers.cvt_scale && op == inst.src_operand(1) && reg->cls == RegClass::VGPR) {
      // Each data half-wave reads its selected byte, including from inactive lanes.
      const CvtScaleSelection &scale = *modifiers.cvt_scale;
      for (unsigned base = 0; base < wf.wf_size(); base += 16) {
        const uint64_t consumers = (accessed_lanes >> base) & 0xffff;
        if (consumers) {
          access(*reg, consumers << scale.lane(base), 1u << scale.byte(base), false);
        }
      }
      return;
    }
    if (matrix && !write && reg->cls == RegClass::VGPR) {
      if (op == inst.src_operand(0)) {
        accessed_lanes &= mfma_a_lane_mask(modifiers.mfma);
      } else if (op == inst.src_operand(1)) {
        accessed_lanes &= mfma_b_lane_mask(modifiers.mfma.blgp);
      } else if (wmma_scale && has_known_provider(*op)) {
        // An unknown provider can broadcast a physical lane outside the
        // requested half. Keep every lane in that provider's footprint.
        if (op == inst.src_operand(3)) {
          accessed_lanes &= wmma_scale->a_lanes();
        } else if (op == inst.src_operand(4)) {
          accessed_lanes &= wmma_scale->b_lanes();
        }
      }
    }
    // Interpolation coefficients are quad broadcasts, including inactive lanes.
    if (!write && reg->cls == RegClass::VGPR && inst.is_interpolation() &&
        (wf.cu().arch() == rocjitsu::IsaFamily::Rdna3 ||
         wf.cu().arch() == rocjitsu::IsaFamily::Rdna3_5 ||
         wf.cu().arch() == rocjitsu::IsaFamily::Rdna4)) {
      const uint64_t quads =
          (lanes | (lanes >> 1) | (lanes >> 2) | (lanes >> 3)) & 0x1111111111111111ULL;
      const bool p2 = operation == Operation::V_INTERP_P2_F32 ||
                      operation == Operation::V_INTERP_P2_F16_F32 ||
                      operation == Operation::V_INTERP_P2_RTZ_F16_F32;
      if (op == inst.src_operand(0)) {
        accessed_lanes = quads << (p2 ? 2 : 1);
      } else if (op == inst.src_operand(2) && !p2) {
        accessed_lanes = quads;
      }
    }
    if (selection && !write && reg->cls == RegClass::VGPR) {
      if (op == inst.src_operand(1)) {
        accessed_lanes &= *selection;
      } else if (op == inst.src_operand(0) && !modifiers.dpp && !modifiers.dpp8) {
        accessed_lanes &= ~*selection;
      }
    }
    if (vector && !lanes && !write && !inst.is_memory_op()) {
      return;
    }
    uint8_t bytes = op->register_byte_mask();
    if (!write && op == modifiers.packed_store_data && reg->width == (op->size_bits() + 31) / 32) {
      const RegisterRef tail{reg->cls, static_cast<uint16_t>(reg->index + reg->width - 1), 1};
      if (--reg->width) {
        access(*reg, accessed_lanes, bytes, false);
      }
      access(tail, accessed_lanes, 0x3, false);
      return;
    }
    if (modifiers.sdwa && reg->cls == RegClass::VGPR) {
      if (write) {
        bytes = sdwa::sdwa_dst_byte_mask(modifiers.dst_selection, modifiers.dst_unused);
      } else if (op == modifiers.src0) {
        bytes = sdwa::sdwa_src_byte_mask(modifiers.src0_selection);
      } else if (op == modifiers.src1) {
        bytes = sdwa::sdwa_src_byte_mask(modifiers.src1_selection);
      }
    }
    if (reg->cls == RegClass::VCC && vector && !write && op->is_fieldless()) {
      if (lanes & 0xffffffffu) {
        access({RegClass::VCC, 0, 1}, ~uint64_t{0}, bytes, false);
      }
      if (lanes >> 32) {
        access({RegClass::VCC, 1, 1}, ~uint64_t{0}, bytes, false);
      }
    } else {
      if (!write && reg->cls == RegClass::VGPR && reg->width == 2) {
        const auto base = wf.vgpr_alloc().base;
        if (auto mapped = registers.remapped_valu_source(*op, base + reg->index, 2)) {
          for (const auto source : {mapped->lo, mapped->hi}) {
            access({RegClass::VGPR, static_cast<uint16_t>(source - base), 1}, accessed_lanes, bytes,
                   false);
          }
          return;
        }
      }
      access(*reg, accessed_lanes, bytes, write);
      if (gfx10_valu && !write && reg->cls == RegClass::VGPR && reg->index != 0 &&
          reg->width < op->vgpr_count()) {
        access({RegClass::VGPR, 0, 1}, accessed_lanes, bytes, false);
      }
    }
  };
  if (!modifiers.constant_float_compare ||
      rdna_constant_compare_reads_inputs(wf.cu().arithmetic_flags(), wf.dx10_clamp())) {
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      if (!inst.tracks_explicit_source(i)) {
        continue;
      }
      check_operand(inst.src_operand(i), false);
    }
  }
  const bool partial_destination =
      inst.dst_operand(0) && inst.dst_operand(0)->register_byte_mask() != 0xf;
  // Liveness models preservation as a use; preserving an untouched byte or
  // lane does not consume its pending memory result.
  const bool preserves_destination = partial_destination || modifiers.sdwa || modifiers.dpp ||
                                     modifiers.memory_result_bytes != 0xf ||
                                     modifiers.memory_result_last_bytes != 0xf;
  std::vector<const Operand *> implicit_operands;
  if (!preserves_destination) {
    inst.implicit_use_operands(implicit_operands);
  }
  for (const Operand *op : implicit_operands) {
    check_operand(op, false);
  }
  // Legacy FLAT selects scratch backing from the active lanes' addresses.
  // Compute that predicate once and check the backing register outside the loop.
  const RegisterRef scratch{RegClass::FLAT_SCRATCH, 0, 2};
  if (lanes && pending_.pending(scratch) && inst.raw_encoding() &&
      (addressing == MemoryAddressing::Flat ||
       (addressing == MemoryAddressing::Scratch && (inst.flags() & VMEM)))) {
    const auto arch = wf.cu().arch();
    if (arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
        arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) {
      const unsigned segment = (inst.raw_encoding()[0] >> 14) & 3;
      bool uses_scratch = segment == 1;
      const uint32_t private_hi = wf.private_aperture_base() >> 32;
      if (segment == 0 && private_hi) {
        const auto address = registers.source_register(*inst.src_operand(0));
        const uint32_t offset = inst.raw_encoding()[0] & 0xfff;
        uint64_t remaining = lanes;
        while (remaining && !uses_scratch) {
          const unsigned lane = std::countr_zero(remaining);
          remaining &= remaining - 1;
          if (address) {
            uses_scratch =
                (registers.vector_control_value(*address, lane).value_or(0) + offset) >> 32 ==
                private_hi;
          }
        }
      }
      if (uses_scratch) {
        access(scratch, ~uint64_t{0}, 0xf, false);
      }
    }
  }
  // A fork or join touches at most one branch stack entry, chosen by MODE.CSP at
  // run time. Its implicit registers are the static superset of every entry, kept
  // for liveness; checking them all would report unrelated pending SGPRs.
  const bool branch_stack = inst.flags() & BRANCH_STACK;
  std::optional<BranchStackAccess> stack_access;
  if (branch_stack && inst.src_operand(0)) {
    const Operand &src0 = *inst.src_operand(0);
    stack_access = operation == Operation::S_CBRANCH_JOIN
                       ? join_stack_access(wf, registers.read_scalar(src0))
                       : fork_stack_access(wf, registers.read_scalar64(src0));
  }
  const auto stack_entry = [&]() {
    return RegisterRef{RegClass::SGPR, static_cast<uint16_t>(stack_access->first_wave_sgpr), 4};
  };
  RegisterSet implicit, preservation_uses;
  const bool distinguishes_preservation = inst.implicit_preservation_uses(preservation_uses);
  // Legacy partial-destination hooks do not distinguish preservation from
  // genuine hidden reads. Instructions that do provide the distinction retain
  // their real implicit dependencies while dropping only preservation uses.
  if (!branch_stack && (!preserves_destination || distinguishes_preservation)) {
    inst.implicit_uses(implicit);
    implicit -= preservation_uses;
  }
  // Image coordinates were checked above with their A16 byte masks. Their
  // register-level liveness uses must not turn a packed half into a full read.
  if (modifiers.image_address) {
    RegisterSet coordinate_uses;
    for (uint32_t selector : modifiers.image_coordinates) {
      coordinate_uses.expand(RegisterRef{RegClass::VGPR, static_cast<uint16_t>(selector), 1});
    }
    implicit -= coordinate_uses;
  }
  implicit.for_each([&](RegisterRef reg) {
    // Operand-derived reads preserve their bank roles above.
    if (reg.cls == RegClass::VGPR && !implicit_operands.empty()) {
      return;
    }
    if (vector && !lanes) {
      return;
    }
    access(reg, reg.cls == RegClass::VGPR ? lanes : ~uint64_t{0}, 0xf, false);
  });
  if (stack_access && !stack_access->write) {
    access(stack_entry(), ~uint64_t{0}, 0xf, false);
  }
  if (!inst.is_memory_wait_producer()) {
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      check_operand(inst.dst_operand(i), true);
    }
    implicit = RegisterSet{};
    if (!branch_stack) {
      inst.implicit_defs(implicit);
    }
    implicit.for_each([&](RegisterRef reg) {
      access(reg, reg.cls == RegClass::VGPR ? lanes : ~uint64_t{0}, 0xf, true);
    });
    if (stack_access && stack_access->write) {
      access(stack_entry(), ~uint64_t{0}, 0xf, true);
    }
  }
}

namespace {
// Whether loads producing this event write their results to registers in issue
// order within their order class, so overwriting a pending result of the same
// class does not require a wait.
bool has_ordered_writeback(const waitcheck_detail::ClassifiedEvent &event,
                           rocjitsu::IsaFamily arch) {
  using namespace waitcheck_detail;
  switch (event.counter) {
  case WaitCounterKind::Load:
    return has_ordered_vmem_writeback(arch);
  case WaitCounterKind::Ds:
    // LDS writeback is in-order on all targets.
    return event.kind == WaitEventKind::Ds ||
           (event.kind == WaitEventKind::Gds && has_ordered_gds_writeback(arch));
  case WaitCounterKind::Exp:
    // LDS direct and parameter loads use EXP independently of exports and
    // indexed LDS accesses.
    return event.kind == WaitEventKind::LdsDirect && has_ordered_lds_direct_writeback(arch);
  default:
    return false;
  }
}
} // namespace

void MemoryWaitScoreboard::check_memory_result(const Instruction &inst, Wavefront &wf,
                                               uint64_t vector_lanes,
                                               const RegisterModifiers &modifiers) {
  using namespace waitcheck_detail;
  const RegisterAccess registers(wf);
  if (!result_is_written(inst, wf)) {
    return;
  }
  std::array<RegisterRef, kBlockDwordCount> results{};
  unsigned count = 0;
  bool pending = false;
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    const auto &operand = *inst.dst_operand(i);
    if (&operand == modifiers.block_data) {
      for (uint32_t word = 0; word < kBlockDwordCount; ++word) {
        if (block_dword_enabled(wf.m0(), word)) {
          if (const auto reg = registers.block_data_register(operand, word, /*write=*/true)) {
            assert(count < results.size());
            results[count++] = *reg;
            pending |= pending_.pending(*reg, true);
          }
        }
      }
      continue;
    }
    auto reg = registers.memory_destination_register(inst, operand);
    if (!reg && operand.is_fieldless()) {
      if (auto special = operand.to_special_reg_class()) {
        reg = RegisterRef{*special, 0, 1};
      }
    }
    if (!operand.is_vgpr() && operand.has_register_selector()) {
      const auto range = resolve_scalar_register_range(wf, operand.encoding_value(),
                                                       std::max(1, operand.size_bits() / 32));
      reg = range ? range->register_ref() : std::nullopt;
    }
    // Completion validates every vector destination together, including the
    // independent pointer word returned by LDS stack operations.
    if (reg && reg->cls == RegClass::TTMP && !wf.shader_can_write_ttmp()) {
      continue;
    }
    if (operand.decoded_vgpr() && !reg) {
      return;
    }
    if (reg) {
      assert(count < results.size());
      results[count++] = *reg;
      pending |= pending_.pending(*reg, true);
    }
  }
  const auto *pair_state =
      modifiers.bvh_offset_words && inst.data() ? inst.data_as<VectorMemState>() : nullptr;
  if (!pending && !pair_state) {
    return;
  }
  auto &classified = classification_scratch_;
  if (WaitcheckTarget::classify_events_into(inst, wf.cu().arch(), classified).failed()) {
    return;
  }
  const auto xevent = std::ranges::find(classified, WaitCounterKind::X, &ClassifiedEvent::counter);
  const bool replay = outstanding(WaitCounterKind::X) != 0 && xevent != classified.end();
  if (replay) {
    xcnt_group(xevent->kind == WaitEventKind::Smem);
  }
  const auto defs =
      std::ranges::find(classified, TrackedRegisterSource::Defs, &ClassifiedEvent::registers);
  const bool has_defs = defs != classified.end();
  const auto order = has_defs && has_ordered_writeback(*defs, wf.cu().arch())
                         ? ordered_write_order(*defs, wf.cu().arch())
                         : kUnordered;
  if (has_defs && pair_state && pair_state->bvh && pair_state->bvh->pair) {
    pair_state->bvh->pair->visit_destinations(
        pair_state->dst_reg_base - wf.vgpr_alloc().base, pair_state->exec_mask,
        [&](uint16_t reg, uint8_t width, uint64_t lanes) {
          access({RegClass::VGPR, reg, width}, lanes, 0xf, true, order);
        });
    return;
  }
  const bool vector_replay =
      replay && xevent->kind != WaitEventKind::Smem && (wf.mode_raw() & (1u << 25));
  for (unsigned i = 0; i < count; ++i) {
    auto reg = results[i];
    if (reg.cls != RegClass::VGPR) {
      access(reg, ~uint64_t{0}, 0xf, true);
      continue;
    }
    if (!has_defs) {
      continue;
    }
    auto check = [&](RegisterRef range, uint8_t bytes) {
      if (inst.data() && inst.data()->tag() == GLOBAL_MEM) {
        const auto &d = *inst.data_as<VectorMemState>();
        if (d.is_load && (inst.flags() & CONDITIONAL_LAST_VGPR_DEF) &&
            uint32_t{range.index} + range.width - 1 ==
                d.dst_reg_base - wf.vgpr_alloc().base + d.destination_vgpr_count() &&
            !--range.width) {
          return;
        }
      }
      if (vector_replay) {
        xcnt_ordered_write(range, vector_lanes, bytes);
      }
      access(range, vector_lanes, bytes, true, order);
    };
    for_each_memory_result_range(reg, modifiers, wf.cu().sram_ecc(), check);
  }
}

void MemoryWaitScoreboard::clear() {
  observed_ = nullptr;
  observing_ = false;
  events_.clear();
  ordered_vgpr_events_ = 0;
  superseded_.clear();
  pending_scalar_ = false;
  may_overlap_ = false;
  pending_.reset();
  issued_.fill(0);
  retired_.fill(0);
  unordered_.fill(false);
  ordering_kinds_.fill(0);
  orders_.clear();
  general_wait_counters_ = kTranslationCounters;
  may_need_backpressure_ = false;
  last_order_.fill(kUnordered);
  xcnt_scalar_ = false;
  translations_.clear();
}

bool MemoryWaitScoreboard::cancel_last_issue(uint64_t pc, std::span<const WaitCounterType> counters,
                                             rocjitsu::IsaFamily arch, bool xcnt) {
  const auto model = waitcnt_model(arch);
  if (model.failed()) {
    return false;
  }
  std::array<uint32_t, kCounters> units{};
  for (const auto counter : counters) {
    ++units[static_cast<size_t>(canonical_wait_counter(counter, model.value()))];
  }
  if (xcnt) {
    units[static_cast<size_t>(WaitCounterKind::X)] = 1;
  }
  return cancel_issue_units(pc, units);
}

bool MemoryWaitScoreboard::cancel_last_issue(uint64_t pc, const IssueSnapshot &before) {
  std::array<uint32_t, kCounters> units{};
  for (size_t i = 0; i < kCounters; ++i) {
    if (before[i] > issued_[i] || issued_[i] - before[i] > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    units[i] = static_cast<uint32_t>(issued_[i] - before[i]);
  }
  return cancel_issue_units(pc, units);
}

bool MemoryWaitScoreboard::cancel_issue_units(uint64_t pc,
                                              const std::array<uint32_t, kCounters> &units) {
  const auto sequences = issued_;
  for (size_t i = 0; i < kCounters; ++i) {
    if (units[i] > issued_[i] - retired_[i]) {
      return false;
    }
  }

  std::erase_if(events_, [&](const Event &event) {
    const auto i = static_cast<size_t>(event.counter);
    return units[i] && event.pc == pc && event.sequence == sequences[i];
  });
  for (size_t i = 0; i < kCounters; ++i) {
    if (!units[i]) {
      continue;
    }
    issued_[i] -= units[i];
    if (last_order_[i] != kUnordered) {
      orders_[last_order_[i]].issued -= units[i];
    }
    if (issued_[i] == retired_[i]) {
      unordered_[i] = false;
      ordering_kinds_[i] = 0;
    }
  }
  std::erase_if(translations_, [&](const auto &entry) {
    const auto xcounter = static_cast<size_t>(WaitCounterKind::X);
    return units[xcounter] && entry.sequence == sequences[xcounter];
  });
  std::erase_if(superseded_, [&](const auto &old) {
    const auto i = static_cast<size_t>(old.replacement_counter);
    if (!units[i] || old.replacement_sequence != sequences[i] || old.replacement_pc != pc) {
      return false;
    }
    const auto &event = old.event;
    if (!completed(event.counter, event.sequence, event.order, event.order_sequence)) {
      events_.push_back(event);
    }
    return true;
  });
  ordered_vgpr_events_ = 0;
  // Rewound sequences resume with the exact capacity scan.
  may_need_backpressure_ = true;
  // Rebuild all shadow bytes so overlapping, unrelated producers survive.
  pending_.reset();
  pending_scalar_ = false;
  may_overlap_ = false;
  for (const auto &event : events_) {
    pending_scalar_ |= event.reg.cls != RegClass::VGPR;
    may_overlap_ |= pending_.mark(event.reg, event.shadow_kind());
  }
  return true;
}

uint64_t MemoryWaitScoreboard::issue(WaitCounterKind counter, bool unordered,
                                     uint32_t ordering_kind, uint32_t units,
                                     bool backpressure_ordered) {
  auto i = static_cast<size_t>(counter);
  std::erase_if(superseded_,
                [counter](const auto &event) { return event.replacement_counter == counter; });
  ordering_kinds_[i] |= ordering_kind;
  unordered_[i] |= unordered || std::popcount(ordering_kinds_[i]) > 1;
  issued_[i] += units;
  if (unordered || !backpressure_ordered) {
    general_wait_counters_ |= 1u << i;
    last_order_[i] = kUnordered;
    return issued_[i];
  }
  auto slot = last_order_[i];
  if (slot == kUnordered || orders_[slot].kind != ordering_kind) {
    if (slot != kUnordered || unordered_[i]) {
      general_wait_counters_ |= 1u << i;
    }
    const auto it = std::ranges::find_if(orders_, [&](const Order &order) {
      return order.counter == counter && order.kind == ordering_kind;
    });
    slot = static_cast<uint16_t>(it - orders_.begin());
    if (it == orders_.end()) {
      orders_.push_back({counter, VmemWriteback::Ordinary, ordering_kind});
    }
    last_order_[i] = slot;
  }
  auto &order = orders_[slot];
  order.last_writeback = VmemWriteback::Ordinary;
  order.issued += units;
  // Only issue grows a FIFO. Use the smallest capacity across wait models
  // since the model is supplied separately at admission.
  static constexpr auto minimum_capacity = [] {
    std::array<uint32_t, kCounters> capacities;
    for (size_t n = 0; n < kCounters; ++n) {
      const auto capacity = [n](WaitcntModel model) {
        return WaitCounterPolicy::maximum_dependency_wait(model, static_cast<WaitCounterKind>(n)) +
               1;
      };
      capacities[n] =
          std::min({capacity(WaitcntModel::LegacyNoVscnt), capacity(WaitcntModel::LegacyVscnt),
                    capacity(WaitcntModel::SplitGfx12)});
    }
    return capacities;
  }();
  if (order.issued - order.retired + MemoryCounterObligation::MAX_COUNTER_INCREMENT >
      minimum_capacity[i]) [[unlikely]] {
    may_need_backpressure_ = true;
  }
  return issued_[i];
}

namespace {
VmemWriteback vmem_writeback(const waitcheck_detail::ClassifiedEvent &event,
                             rocjitsu::IsaFamily arch) {
  using namespace waitcheck_detail;
  if (has_ordered_vmem_reads(arch) && event.counter == WaitCounterKind::Load) {
    if (event.kind == WaitEventKind::Sample) {
      return event.point_sample_accel ? VmemWriteback::PointSample : VmemWriteback::Sample;
    }
    if (event.kind == WaitEventKind::Bvh) {
      return VmemWriteback::Bvh;
    }
  }
  return VmemWriteback::Ordinary;
}

std::optional<uint32_t> completion_order_kind(const waitcheck_detail::ClassifiedEvent &event,
                                              rocjitsu::IsaFamily arch, const Wavefront *wave) {
  using namespace waitcheck_detail;
  const auto model = waitcnt_model(arch).value();
  if (event.counter == WaitCounterKind::Load && event.kind == WaitEventKind::Sample &&
      (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5)) {
    // The command processor copies MEM_ORDERED into IB_STS2.MEM_ORDER[9:8].
    const bool ordered = wave && (wave->ib_sts2_gfx11() & (3u << 8));
    return WaitcheckTarget::completion_order_kind(event.counter, event.kind, arch, ordered);
  }
  const bool legacy_flat =
      model == WaitcntModel::LegacyNoVscnt &&
      (event.kind == WaitEventKind::FlatLoad || event.kind == WaitEventKind::FlatStore);
  if (event.kind == WaitEventKind::Gds) {
    if (event.counter == WaitCounterKind::Ds && has_ordered_gds_writeback(arch)) {
      return uint32_t{1} << static_cast<unsigned>(WaitEventKind::Gds);
    }
    return std::nullopt;
  }
  if (legacy_flat || event.kind == WaitEventKind::Smem || event.kind == WaitEventKind::Export ||
      event.kind == WaitEventKind::SqMessage || event.kind == WaitEventKind::SccWrite ||
      event.kind == WaitEventKind::Unknown) {
    return std::nullopt;
  }
  uint32_t kind = 0;
  if (!(model == WaitcntModel::LegacyNoVscnt && event.counter == WaitCounterKind::Load)) {
    if (auto normalized =
            WaitcheckTarget::normalized_hardware_event_kind(event.counter, event.kind, model)) {
      kind = uint32_t{1} << static_cast<unsigned>(*normalized);
    }
  }
  // ASYNC loads and stores share a counter but return done out of order with
  // respect to each other (CDNA5 ISA 10.8). Barrier arrive orders with loads.
  if (event.counter == WaitCounterKind::Async) {
    kind = uint32_t{1} << static_cast<unsigned>(event.kind == WaitEventKind::AsyncLdsStore
                                                    ? WaitEventKind::AsyncLdsStore
                                                    : WaitEventKind::AsyncLdsLoad);
  }
  return kind;
}
} // namespace

uint64_t MemoryWaitScoreboard::issue(const waitcheck_detail::ClassifiedEvent &event,
                                     rocjitsu::IsaFamily arch, uint32_t units) {
  const auto kind = completion_order_kind(event, arch, wave_);
  const auto sequence = issue(event.counter, !kind, kind.value_or(0), units);
  const auto fifo = last_order_[static_cast<size_t>(event.counter)];
  if (fifo != kUnordered) {
    orders_[fifo].last_writeback = vmem_writeback(event, arch);
  }
  return sequence;
}

uint32_t MemoryWaitScoreboard::issue_units(const Instruction &inst,
                                           const waitcheck_detail::ClassifiedEvent &event,
                                           rocjitsu::IsaFamily arch) {
  using namespace waitcheck_detail;
  const auto model = waitcnt_model(arch).value();

  if (const auto *info = inst.amdgpu_memory_issue_info()) {
    for (const auto &obligation : info->counter_obligations()) {
      if (canonical_wait_counter(obligation.wait_counter_type(), model) == event.counter) {
        return obligation.counter_increment();
      }
    }
  }
  // Inline message returns are outside the memory-pipeline metadata: one
  // completion acknowledges the send, the other the returned register value.
  if (event.kind == WaitEventKind::SqMessage &&
      (inst.amdgpu_operation() == Operation::S_SENDMSG_RTN_B32 ||
       inst.amdgpu_operation() == Operation::S_SENDMSG_RTN_B64)) {
    return 2;
  }
  return 1;
}

MemoryWaitScoreboard::WriteOrder
MemoryWaitScoreboard::ordered_write_order(const waitcheck_detail::ClassifiedEvent &event,
                                          rocjitsu::IsaFamily arch) const {
  const auto kind = completion_order_kind(event, arch, wave_);
  if (!kind) {
    return kUnordered;
  }
  const auto it = std::ranges::find_if(orders_, [&](const Order &order) {
    return order.counter == event.counter && order.kind == *kind;
  });
  const auto fifo = it == orders_.end() ? kUnordered : static_cast<uint16_t>(it - orders_.begin());
  WriteOrder order{fifo, vmem_writeback(event, arch)};
  // GFX9 FLAT has no completion FIFO. Its VMEM lanes still write back
  // before a native VMEM load, even before that load has created a FIFO.
  order.native_vmem = event.kind == waitcheck_detail::WaitEventKind::VmemNoSamplerLoad &&
                      has_ordered_vmem_writeback(arch);
  return order;
}

bool MemoryWaitScoreboard::completed(WaitCounterKind counter, uint64_t sequence, uint16_t order,
                                     uint64_t order_sequence) const {
  return sequence <= retired_[static_cast<size_t>(counter)] ||
         (order != kUnordered && order_sequence <= orders_[order].retired);
}

void MemoryWaitScoreboard::backpressure(WaitCounterKind counter, uint32_t capacity,
                                        uint32_t incoming_units) {
  assert(incoming_units != 0 && incoming_units <= capacity);
  const auto remaining = capacity - incoming_units;
  bool changed = false;
  for (auto &order : orders_) {
    if (order.counter != counter || order.issued <= remaining) {
      continue;
    }
    // Even an unordered incoming operation must reserve all its counter units.
    // At most remaining units from any old ordered class can still be pending
    // when the incoming instruction is admitted to read its operands.
    // If this FIFO accounts for every outstanding unit, its progress also
    // proves a prefix of the whole counter sequence (including empty issues).
    const auto i = static_cast<size_t>(counter);
    if (!unordered_[i] && order.issued - order.retired == issued_[i] - retired_[i] &&
        issued_[i] - retired_[i] > remaining) {
      retired_[i] = issued_[i] - remaining;
    }
    const auto through = order.issued - remaining;
    changed |= through > order.retired;
    order.retired = std::max(order.retired, through);
  }
  if (changed) {
    retire_completed();
  }
}

bool MemoryWaitScoreboard::stamp_order(Event &event) const {
  const auto counter = static_cast<size_t>(event.counter);
  if (event.sequence == issued_[counter] && last_order_[counter] != kUnordered) {
    event.order = last_order_[counter];
    event.order_sequence = orders_[event.order].issued;
    event.writeback = orders_[event.order].last_writeback;
    return true;
  }
  return false;
}

uint32_t MemoryWaitScoreboard::required_wait(const Event &event) const {
  const auto i = static_cast<size_t>(event.counter);
  const auto required = !unordered_[i] ? issued_[i] - event.sequence
                        : event.order != kUnordered
                            ? orders_[event.order].issued - event.order_sequence
                            : 0;
  return static_cast<uint32_t>(std::min<uint64_t>(required, UINT32_MAX));
}

// GFX11 FLAT tracks each lane under both counters. A native, ordered overwrite
// replaces the result on its own pipeline and drops the other counter's register
// dependency on those bytes. Both counters retain their original issue positions.
void MemoryWaitScoreboard::supersede_flat_result(const Event &replacement) {
  const auto other_counter =
      replacement.counter == WaitCounterKind::Ds ? WaitCounterKind::Load : WaitCounterKind::Ds;
  for (size_t i = 0, count = events_.size(); i < count; ++i) {
    const auto &candidate = events_[i];
    const bool flat_vmem = replacement.counter == WaitCounterKind::Load &&
                           candidate.writeback == VmemWriteback::GenericFlat;
    if (candidate.reg.cls != RegClass::VGPR ||
        (!flat_vmem &&
         (candidate.counter != other_counter || candidate.writeback_lanes == ~uint64_t{0}))) {
      continue;
    }
    const auto old = candidate;
    const uint64_t lanes =
        replacement.lanes & old.lanes & (flat_vmem ? old.writeback_lanes : ~old.writeback_lanes);
    const uint8_t bytes = replacement.bytes & old.bytes;
    const unsigned first = std::max(old.reg.index, replacement.reg.index);
    const unsigned end =
        std::min(old.reg.index + old.reg.width, replacement.reg.index + replacement.reg.width);
    if (!lanes || !bytes || first >= end) {
      continue;
    }

    events_[i].lanes &= ~lanes;
    auto part = old;
    part.lanes = lanes;
    const auto retain = [&](unsigned start, unsigned stop, uint8_t mask) {
      if (start < stop && mask) {
        part.reg.index = static_cast<uint16_t>(start);
        part.reg.width = static_cast<uint8_t>(stop - start);
        part.bytes = mask;
        events_.push_back(part);
      }
    };
    retain(old.reg.index, first, old.bytes);
    retain(end, old.reg.index + old.reg.width, old.bytes);
    retain(first, end, old.bytes & ~bytes);
    part.reg.index = static_cast<uint16_t>(first);
    part.reg.width = static_cast<uint8_t>(end - first);
    part.bytes = bytes;
    superseded_.push_back({part, replacement.counter, replacement.sequence, replacement.pc});
  }
}

inline void MemoryWaitScoreboard::update_ordered_suffix(bool eligible) {
  const auto &event = events_.back();
  // Current issues of one FIFO have nondecreasing counter and class
  // positions. Delayed writebacks, shared shadow bytes and rewinds can
  // break that proof. Keep those entries in the general prefix.
  if (eligible) {
    if (ordered_vgpr_events_ && events_[events_.size() - 2].order != event.order) {
      ordered_vgpr_events_ = 0;
    }
    ++ordered_vgpr_events_;
  } else {
    ordered_vgpr_events_ = 0;
  }
}

void MemoryWaitScoreboard::add_result(uint64_t sequence, uint64_t pc, uint64_t lanes,
                                      const RegisterRef &dst, WaitCounterKind counter,
                                      bool ordered_native_result) {
  assert(counter == WaitCounterKind::Load || counter == WaitCounterKind::Ds);
  // The destination may belong to an event that this insertion replaces.
  const RegisterRef reg{dst.cls, dst.index, dst.width};
  if (!lanes || !reg.width) {
    return;
  }
  // A clear tuple has neither an earlier destination nor a held source.
  // Leave overlaps, instruction snapshots and shared registers to the general path.
  if (reg.cls != RegClass::VGPR || reg.index + reg.width > REGISTER_SET_MAX_VGPRS ||
      (wave_ && wave_->shared_vgprs().count) || observing_ ||
      pending_.pending_vgpr(reg.index, reg.width)) {
    add({sequence, pc, lanes, reg, counter, kFullDwordByteMask}, ordered_native_result);
    return;
  }
  add_independent_result(sequence, pc, lanes, reg, counter);
}

inline void MemoryWaitScoreboard::add_independent_result(uint64_t sequence, uint64_t pc,
                                                         uint64_t lanes, RegisterRef reg,
                                                         WaitCounterKind counter) {
  assert(!observing_ && (!wave_ || !wave_->shared_vgprs().count) && lanes);
  assert(reg.cls == RegClass::VGPR && reg.width && !pending_.pending_vgpr(reg.index, reg.width));
  pending_.fill_vgprs(reg.index, reg.width, MemoryWaitShadow::kResult);
  auto &event = events_.emplace_back(sequence, pc, lanes, reg, counter, kFullDwordByteMask);
  update_ordered_suffix(stamp_order(event));
}

bool MemoryWaitScoreboard::try_issue_disjoint_lds_load(const Instruction &inst,
                                                       const Wavefront &wf) {
  constexpr uint64_t exact = MEMORY_OP | MEMORY_WAIT_PRODUCER | SIMPLE_MEMORY_RESULT |
                             DIRECT_REGISTER_ACCESSES | EXPLICIT_REGISTER_ACCESSES | rocjitsu::LDS;
  const auto &cu = *RegisterAccess(wf).cu_;
  const auto arch = cu.arch();
  if (inst.flags() != exact || !inst.has_builtin_operands(arch) || arch != IsaFamily::Cdna5 ||
      inst.amdgpu_operation() == Operation::Unknown ||
      inst.amdgpu_memory_kind() != MemoryKind::Load ||
      inst.amdgpu_memory_addressing() != MemoryAddressing::Lds || inst.num_dst_operands() != 1 ||
      wf.instruction_execution_failed() || !wf.exec() || wf.vgpr_msb_mode() || wf.gpr_idx_en() ||
      wf.shared_vgprs().count || observing_ || wave_ != &wf) {
    return false;
  }
  // Keep the same implicit-input check as the direct dependency probe.
  // Encoded scalar operands below require the ordinary check.
  if (pending_scalar_ && implicit_scalar_pending(inst, pending_)) {
    return false;
  }
  const auto *info = inst.amdgpu_memory_issue_info();
  if (!info || !info->exec_masked || info->counter_obligations().size() != 1) {
    return false;
  }
  const auto obligation = info->counter_obligations().front();
  if (obligation.completion_class() != MemoryCompletionClass::LDS ||
      obligation.wait_counter_type() != WaitCounterType::DSCNT) {
    return false;
  }
  const auto limit = std::min<unsigned>(wf.vgpr_alloc().count, REGISTER_SET_MAX_VGPRS);
  const auto independent = [&](RegisterRef reg) {
    return unsigned(reg.index) + reg.width <= limit && !pending_.pending_vgpr(reg.index, reg.width);
  };
  const auto &dst = *inst.dst_operand(0);
  const auto reg = dst.decoded_vgpr();
  if (dst.delegate() || !reg ||
      !cu.owns_memory_result_range(wf, wf.vgpr_alloc().base + reg->index, reg->width) ||
      !independent(*reg)) {
    return false;
  }
  // All represented VGPRs are in the issuing wave's ordinary allocation.
  // A fieldless memory operand has no additional register footprint.
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    const auto &op = *inst.src_operand(i);
    if (op.delegate()) {
      return false;
    }
    if (const auto src = op.decoded_vgpr()) {
      if (!independent(*src)) {
        return false;
      }
    } else if (!op.is_fieldless() || op.is_vgpr()) {
      return false;
    }
  }
  const uint64_t lanes = wf.memory_exec(inst);
  if (!lanes) {
    return false;
  }
  const auto seq =
      issue_native(kLdsEvent, waitcnt_model(arch).value(), obligation.counter_increment());
  // Advancing the counter left this private tuple disjoint.
  add_independent_result(seq, wf.pc, lanes, *reg, kLdsEvent.counter);
  return true;
}

void MemoryWaitScoreboard::add(Event event, bool ordered_native_result) {
  add_event(event, ordered_native_result, /*capture_bound_instruction=*/true);
}

void MemoryWaitScoreboard::add_event(Event &event, bool ordered_native_result,
                                     bool capture_bound_instruction) {
  if (!event.lanes || !event.bytes || !event.reg.width) {
    return;
  }
  if (capture_bound_instruction && !event.instruction && observed_ && event.pc == pc_) {
    event.instruction = bound_instruction();
  }
  if (event.reg.cls == RegClass::VGPR && wave_ && wave_->shared_vgprs().count) {
    const auto shared = wave_->logical_shared_vgprs();
    const unsigned begin = event.reg.index, end = begin + event.reg.width;
    const unsigned first = std::max(begin, shared.base);
    const unsigned last = std::min(end, shared.base + shared.count);
    if (first < last) {
      // A multi-register result can cross the shared allocation boundary.
      const auto record_private = [&](unsigned start, unsigned stop) {
        if (start < stop) {
          auto part = event;
          part.reg.index = static_cast<uint16_t>(start);
          part.reg.width = static_cast<uint8_t>(stop - start);
          record_event(part, ordered_native_result);
        }
      };
      record_private(begin, first);
      record_private(last, end);
      event.reg.index = static_cast<uint16_t>(first);
      event.reg.width = static_cast<uint8_t>(last - first);
      event.lanes = shared_vgpr_lanes(event.lanes);
      event.writeback_lanes = shared_vgpr_lanes(event.writeback_lanes);
    }
  }
  record_event(event, ordered_native_result);
}

void MemoryWaitScoreboard::record_event(Event &event, bool ordered_native_result) {
  event.reg = pending_.canonical(event.reg);
  const bool current = stamp_order(event);
  // A newer result covering the entire old destination is the stronger
  // dependency within the same VGPR writeback class. Discard the superseded record rather
  // than growing with a loop that repeatedly loads an unused destination.
  const bool overlap = pending_.mark(event.reg, event.shadow_kind());
  may_overlap_ |= overlap;
  if (overlap && ordered_native_result && event.reg.cls == RegClass::VGPR &&
      event.order != kUnordered) {
    supersede_flat_result(event);
  }
  if (overlap) {
    std::erase_if(events_, [&](const Event &old) {
      if (!old.lanes) {
        return true;
      }
      const bool ordered = event.order != kUnordered && old.order == event.order &&
                           ordered_vmem_writebacks(old.writeback, event.writeback) &&
                           old.order_sequence <= event.order_sequence;
      // Scalar replay sources have a different proof: every sufficient wait
      // drains their entire X group, so its newest covering source is enough.
      const bool scalar_replay =
          xcnt_scalar_ && old.counter == WaitCounterKind::X && event.counter == WaitCounterKind::X;
      // Multiple enabled export channels may select the same physical source.
      const bool same_export =
          event.export_source && old.export_source && old.sequence == event.sequence;
      const bool superseded =
          (ordered || scalar_replay || same_export ||
           (event.gds_source_lock && old.gds_source_lock)) &&
          old.holds_source() == event.holds_source() && old.reg.cls == event.reg.cls &&
          event.reg.index <= old.reg.index &&
          event.reg.index + event.reg.width >= old.reg.index + old.reg.width &&
          (event.lanes & old.lanes) == old.lanes &&
          (event.writeback_lanes & old.writeback_lanes) == old.writeback_lanes &&
          (event.bytes & old.bytes) == old.bytes;
      if (superseded && old.sequence < event.sequence) {
        std::erase_if(superseded_, [&](const auto &saved) {
          return saved.replacement_counter == event.counter &&
                 saved.replacement_sequence != event.sequence;
        });
        superseded_.push_back({old, event.counter, event.sequence, event.pc});
      }
      return superseded;
    });
  }
  events_.push_back(event);
  update_ordered_suffix(current && !overlap && event.reg.cls == RegClass::VGPR &&
                        event.reg.index + event.reg.width <= REGISTER_SET_MAX_VGPRS);
  pending_scalar_ |= event.reg.cls != RegClass::VGPR;
}

void MemoryWaitScoreboard::clear_destination(const Event &event) { pending_.clear(event.reg); }

void MemoryWaitScoreboard::rebuild_mask() {
  if (pending_scalar_) {
    pending_scalar_ = std::ranges::any_of(
        events_, [](const Event &event) { return event.reg.cls != RegClass::VGPR; });
  }
  if (events_.empty()) {
    may_overlap_ = false;
  }
  if (!may_overlap_) {
    return;
  }
  // Erasing a record cleared its destinations. Restore any overlapping records
  // that remain; unrelated shadow bytes already have the right value.
  for (const auto &event : events_) {
    pending_.mark(event.reg, event.shadow_kind());
  }
}

inline bool MemoryWaitScoreboard::apply_wait(WaitCounterKind counter, uint32_t threshold) {
  const auto i = static_cast<size_t>(counter);
  if (general_wait_counters_ & (1u << i)) {
    return apply_general_wait(counter, threshold);
  }
  if (!threshold) {
    ordering_kinds_[i] = 0;
  }
  if (outstanding(counter) <= threshold) {
    return false;
  }
  // Counter and FIFO positions coincide throughout this history.
  const auto slot = last_order_[i];
  assert(slot != kUnordered);
  retired_[i] = issued_[i] - threshold;
  orders_[slot].retired = retired_[i];
  return true;
}

void MemoryWaitScoreboard::wait(WaitCounterKind counter, uint32_t threshold) {
  if (apply_wait(counter, threshold)) {
    retire_completed();
  }
}

bool MemoryWaitScoreboard::apply_general_wait(WaitCounterKind counter, uint32_t threshold) {
  // The caller normalizes split and legacy spellings into one sequence
  // domain for each architectural counter.
  const size_t i = static_cast<size_t>(counter);
  const uint64_t through = issued_[i] > threshold ? issued_[i] - threshold : 0;
  bool changed = false;
  if ((!threshold || !unordered_[i]) && through > retired_[i]) {
    retired_[i] = through;
    changed = true;
  }
  // A mixed counter still bounds every ordered class independently. It does
  // not prove readiness of an unordered result such as SMEM.
  for (auto &order : orders_) {
    if (order.counter != counter) {
      continue;
    }
    const uint64_t class_through = order.issued > threshold ? order.issued - threshold : 0;
    const bool advanced = class_through > order.retired;
    if (advanced || !threshold) {
      order.retired = class_through;
    }
    changed |= advanced;
  }
  if (!threshold) {
    unordered_[i] = false;
    ordering_kinds_[i] = 0;
  }
  if (counter == WaitCounterKind::X) {
    std::erase_if(translations_, [&](const auto &entry) { return entry.sequence <= through; });
  } else if (xcnt_scalar_ && counter == WaitCounterKind::Km && !threshold) {
    changed |= apply_general_wait(WaitCounterKind::X, 0);
  }
  return changed;
}

void MemoryWaitScoreboard::retire_completed() {
  assert(ordered_vgpr_events_ <= events_.size());
  const auto split = events_.end() - ordered_vgpr_events_;
  const auto removed = std::remove_if(events_.begin(), split, [&](const Event &event) {
    const bool retire = completed(event.counter, event.sequence, event.order, event.order_sequence);
    if (retire) {
      clear_destination(event);
    }
    return retire;
  });
  // Neither position decreases through the disjoint suffix. Its first pending
  // entry proves that every later one can stay. Compact the survivors once.
  auto live = split;
  if (live != events_.end()) {
    const auto counter = retired_[static_cast<size_t>(live->counter)];
    const auto order = orders_[live->order].retired;
    while (live != events_.end() && (live->sequence <= counter || live->order_sequence <= order)) {
      pending_.fill_vgprs(live->reg.index, live->reg.width, 0);
      ++live;
    }
    ordered_vgpr_events_ = static_cast<uint16_t>(events_.end() - live);
  }
  if (removed != live) {
    const bool removed_general = removed != split;
    events_.erase(removed, live);
    if (removed_general || events_.empty()) {
      rebuild_mask();
    }
  }
  if (!xcnt_scalar_ && outstanding(WaitCounterKind::X)) {
    // Completion proves translation. Map the waited counter position back
    // into the ordered X queue; counts from mixed families are not X ages.
    uint64_t translated = 0;
    for (const auto &entry : translations_) {
      if (completed(entry.completion, entry.completion_sequence, entry.order,
                    entry.order_sequence)) {
        translated = std::max(translated, entry.sequence);
      }
    }
    if (translated > retired_[static_cast<size_t>(WaitCounterKind::X)]) {
      wait(WaitCounterKind::X,
           static_cast<uint32_t>(issued_[static_cast<size_t>(WaitCounterKind::X)] - translated));
    }
  }
}

void MemoryWaitScoreboard::xcnt_group(bool scalar) {
  if (xcnt_scalar_ != scalar && outstanding(WaitCounterKind::X)) {
    wait(WaitCounterKind::X, 0);
  }
  xcnt_scalar_ = scalar;
}

uint64_t MemoryWaitScoreboard::issue_xcnt(std::optional<WaitCounterKind> completion, bool scalar) {
  const auto sequence = issue(WaitCounterKind::X, scalar);
  if (!scalar && completion) {
    const auto i = static_cast<size_t>(*completion);
    const auto order = last_order_[i];
    translations_.push_back({sequence, issued_[i], *completion, order,
                             order == kUnordered ? 0 : orders_[order].issued});
  }
  return sequence;
}

void MemoryWaitScoreboard::xcnt_ordered_write(RegisterRef reg, uint64_t lanes, uint8_t bytes) {
  if (xcnt_scalar_ || !pending_.pending(reg, true)) {
    return;
  }
  reg = pending_.canonical(reg);
  uint64_t through = 0;
  for (const auto &event : events_) {
    if (event.counter == WaitCounterKind::X && event.reg.cls == reg.cls && (event.lanes & lanes) &&
        (event.bytes & bytes) && reg.index < event.reg.index + event.reg.width &&
        event.reg.index < reg.index + reg.width) {
      through = std::max(through, event.sequence);
    }
  }
  if (through) {
    wait(WaitCounterKind::X,
         static_cast<uint32_t>(issued_[static_cast<size_t>(WaitCounterKind::X)] - through));
  }
}

bool MemoryWaitScoreboard::counts_with_zero_exec(const Instruction &inst, rocjitsu::IsaFamily arch,
                                                 WaitCounterKind counter) const {
  // Once VM work drains, GFX11 can skip FLAT even with LDS work pending.
  // A VM position can prove progress on its own counter. It cannot prove
  // progress for an older LDS result that may outlive the physical VM work.
  if ((arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna3_5) &&
      inst.amdgpu_memory_addressing() == MemoryAddressing::Flat) {
    if (counter == WaitCounterKind::Ds) {
      return false;
    }
    if (counter == WaitCounterKind::Load || counter == WaitCounterKind::Store) {
      return outstanding(WaitCounterKind::Load) || outstanding(WaitCounterKind::Store);
    }
  }
  // Replay-source lifetime is independent of completion-counter occupancy.
  if (arch != rocjitsu::IsaFamily::Cdna5 || counter == WaitCounterKind::X) {
    return true;
  }
  const MemoryIssueInfo *info = inst.amdgpu_memory_issue_info();
  if (!info || !info->exec_masked) {
    return true;
  }
  const MemoryIssueInfo counted = info->for_exec_zero(arch, inst.mnemonic());
  const WaitcntModel model = waitcnt_model(arch).value();
  return std::ranges::any_of(
      counted.counter_obligations(), [&](MemoryCounterObligation obligation) {
        return canonical_wait_counter(obligation.wait_counter_type(), model) == counter;
      });
}

void MemoryWaitScoreboard::before(const Instruction &inst, rocjitsu::IsaFamily arch,
                                  uint64_t exec) {
  using namespace waitcheck_detail;
  // Most kernels wait well before a queue is full. Avoid classifying the
  // incoming instruction twice unless some ordered class can force progress.
  const auto model = waitcnt_model(arch);
  const bool full =
      may_need_backpressure_ && inst.is_memory_wait_producer() && model.succeeded() &&
      std::ranges::any_of(orders_, [&](const Order &order) {
        const auto maximum =
            WaitCounterPolicy::maximum_dependency_wait(model.value(), order.counter);
        return order.issued - order.retired + MemoryCounterObligation::MAX_COUNTER_INCREMENT >
               maximum + 1;
      });
  if (full) {
    auto &events = classification_scratch_;
    if (WaitcheckTarget::classify_events_into(inst, arch, events).succeeded()) {
      const bool empty = !exec || (wave_ && wave_->memory_destination_out_of_range(inst));
      for (const auto &event : events) {
        if (empty && !counts_with_zero_exec(inst, arch, event.counter)) {
          continue;
        }
        // Fixed-domain FLAT reserves both counter slots before reading its address.
        // Targets with address-dependent counters apply capacity after routing.
        if (!flat_issues_both_counter_domains(arch, exec) &&
            inst.amdgpu_memory_addressing() == MemoryAddressing::Flat &&
            (event.counter == WaitCounterKind::Load || event.counter == WaitCounterKind::Store ||
             event.counter == WaitCounterKind::Ds)) {
          continue;
        }
        if (event.counter == WaitCounterKind::VmVsrc || event.counter == WaitCounterKind::VaVdst ||
            event.counter == WaitCounterKind::Depctr) {
          continue;
        }
        const auto maximum = WaitCounterPolicy::maximum_dependency_wait(arch, event.counter);
        if (maximum.succeeded()) {
          backpressure(event.counter, maximum.value() + 1, issue_units(inst, event, arch));
        }
      }
    }
  }
  if (arch == rocjitsu::IsaFamily::Cdna5 && outstanding(WaitCounterKind::X) &&
      WaitcheckTarget::is_xcnt_drain(inst)) {
    wait(WaitCounterKind::X, 0);
  }
  if (!inst.is_waitcnt() && !inst.has_embedded_memory_wait()) {
    return;
  }
  // ALU dependency waits select only VaVdst and VmVsrc. Neither counter
  // retires a memory event in wait(WaitFields).
  if (inst.is_waitcnt() && (inst.amdgpu_operation() == Operation::S_WAIT_ALU ||
                            inst.amdgpu_operation() == Operation::S_WAITCNT_DEPCTR)) {
    return;
  }
  const auto fields = inst.is_waitcnt() ? WaitCounterPolicy::explicit_wait_fields(inst, arch)
                                        : WaitcheckTarget::embedded_wait_fields(inst, arch);
  if (fields.succeeded() && fields.value()) {
    wait(*fields.value());
  }
}

void MemoryWaitScoreboard::wait(const WaitFields &fields) {
  bool changed = false;
  for (auto counter :
       {WaitCounterKind::Load, WaitCounterKind::Store, WaitCounterKind::Ds, WaitCounterKind::Km,
        WaitCounterKind::Exp, WaitCounterKind::Sample, WaitCounterKind::Bvh, WaitCounterKind::Async,
        WaitCounterKind::Tensor, WaitCounterKind::X}) {
    if (const auto value = fields[static_cast<size_t>(counter)]) {
      changed |= apply_wait(counter, *value);
    }
  }
  if (changed) {
    retire_completed();
  }
}

std::unique_ptr<MemoryWaitScoreboard::DeferredWrite>
MemoryWaitScoreboard::defer_write(RegisterRef reg) const {
  auto write = std::make_unique<DeferredWrite>();
  if (!pending_.pending(reg, true)) {
    return write;
  }
  reg = pending_.canonical(reg);
  for (const auto &event : events_) {
    if (reg.cls == event.reg.cls && reg.index < event.reg.index + event.reg.width &&
        event.reg.index < reg.index + reg.width) {
      write->producers.push_back({event.counter, event.sequence, required_wait(event)});
    }
  }
  return write;
}

void MemoryWaitScoreboard::complete_deferred_write(DeferredWrite &write, uint64_t lanes,
                                                   const Wavefront &wave) {
  auto &result = write.result;
  result.lanes &= lanes;
  if (result.lanes && !write.producers.empty()) {
    WriteOrder order{result.order, result.writeback};
    order.native_vmem = write.ordered_native_result && result.counter == WaitCounterKind::Load;
    check_pending(pending_.canonical(result.reg), result.lanes, result.bytes, true, order, &write);
    if (wave.instruction_execution_failed()) {
      return;
    }
  }
  Event completed = result;
  add_event(completed, write.ordered_native_result, /*capture_bound_instruction=*/false);
}

void MemoryWaitScoreboard::access_pending(RegisterRef reg, uint64_t lanes, uint8_t bytes,
                                          bool write, WriteOrder ordered_write_order) {
  check_pending(reg, lanes, bytes, write, ordered_write_order, nullptr);
}

void MemoryWaitScoreboard::check_pending(RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write,
                                         WriteOrder ordered_write_order,
                                         const DeferredWrite *deferred, uint8_t excluded_bytes) {
  const bool ordered_write = write && ordered_write_order.fifo != kUnordered;
  bool retire_reported = false;
  for (auto &event : events_) {
    const uint64_t overlap_lanes =
        event.lanes & lanes & (ordered_write ? event.writeback_lanes : ~uint64_t{0});
    // Sharing a counter does not prove ordered writeback. The old result and
    // incoming write must also share their VGPR writeback class.
    if (!observing_ && event.reported) {
      retire_reported = true;
      continue;
    }
    if ((event.bytes & excluded_bytes) || (!write && event.holds_source()) ||
        (write && ordered_write_order.native_vmem &&
         event.writeback == VmemWriteback::GenericFlat) ||
        (ordered_write && event.order == ordered_write_order.fifo &&
         ordered_vmem_writebacks(event.writeback, ordered_write_order.writeback) &&
         event.ordered_overwrite) ||
        event.reg.cls != reg.cls || !overlap_lanes || !(event.bytes & bytes) ||
        reg.index >= event.reg.index + event.reg.width ||
        event.reg.index >= reg.index + reg.width) {
      continue;
    }
    uint32_t threshold;
    if (deferred) {
      const auto it = std::ranges::find_if(deferred->producers, [&](const auto &producer) {
        return producer.counter == event.counter && producer.sequence == event.sequence;
      });
      if (it == deferred->producers.end()) {
        continue;
      }
      threshold = it->required;
    } else {
      threshold = required_wait(event);
    }
    if (reporter_) {
      const auto first = std::max(reg.index, event.reg.index);
      const auto end = std::min(reg.index + reg.width, event.reg.index + event.reg.width);
      const RegisterRef overlap{reg.cls, first, static_cast<uint8_t>(end - first)};
      reporter_(context_, {event, deferred ? deferred->result.pc : pc_, overlap, write, threshold,
                           overlap_lanes, static_cast<uint8_t>(event.bytes & bytes),
                           deferred ? deferred->result.instruction : bound_instruction()});
    }
    event.reported = true;
    retire_reported |= !observing_ || event.counter == WaitCounterKind::X;
  }
  if (!retire_reported) {
    return;
  }
  std::erase_if(events_, [&](const Event &event) {
    if (event.reported && (!observing_ || event.counter == WaitCounterKind::X)) {
      clear_destination(event);
      return true;
    }
    return false;
  });
  ordered_vgpr_events_ = 0;
  rebuild_mask();
}
} // namespace rocjitsu::amdgpu
