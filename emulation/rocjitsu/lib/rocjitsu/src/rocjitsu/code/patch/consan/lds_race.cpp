// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/consan/lds_race.h"
#include "rocjitsu/code/patch/consan/local_helper.h"
#include "rocjitsu/code/patch/consan/prepare.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/consan/transfer_wait.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds2_addressing.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <unordered_map>

namespace rocjitsu::consan {
namespace {
Result reject_instruction(InputError &error, InputErrorCode code, std::string message,
                          std::optional<uint64_t> offset = std::nullopt) {
  error = {.code = code, .text_offset = offset, .message = std::move(message)};
  return Result::failure();
}

bool admitted_dual_integer_operation(amdgpu::Operation operation) {
  switch (operation) {
  case amdgpu::Operation::V_DUAL_LSHRREV_B32:
  case amdgpu::Operation::V_DUAL_LSHLREV_B32:
  case amdgpu::Operation::V_DUAL_ADD_NC_U32:
  case amdgpu::Operation::V_DUAL_BITOP2_B32:
    return true;
  default:
    return false;
  }
}

bool admitted_cdna5_instruction(const Instruction &instruction) {
  if (instruction.raw_encoding() == nullptr || instruction.size() < 4) {
    return false;
  }
  switch (instruction.amdgpu_operation()) {
  case amdgpu::Operation::S_SETREG_IMM32_B32:
    // MODE.REPLAY_MODE only. In particular, this cannot change the VGPR-bank
    // fields used by the shared callable-state proof. Original mode writes are
    // retained; the callback's boundary drains still wait for every load.
    return instruction.size() == 8 && (instruction.raw_encoding()[0] & 0xffffu) == 0x0641u &&
           instruction.raw_encoding()[1] == 1;
  case amdgpu::Operation::S_GETREG_B32:
    // Read the original workgroup/cluster identity, never mutable exception or
    // instruction-execution status that a callback could change.
    return instruction.size() == 4 && (instruction.raw_encoding()[0] & 0xffffu) == 0x199cu;
  case amdgpu::Operation::V_DUAL_LSHRREV_B32:
  case amdgpu::Operation::V_DUAL_LSHLREV_B32:
  case amdgpu::Operation::V_DUAL_ADD_NC_U32:
  case amdgpu::Operation::V_DUAL_BITOP2_B32:
    return (instruction.flags() & INVALID_VOPD_OPERANDS) == 0 &&
           admitted_dual_integer_operation(instruction.amdgpu_secondary_operation());
  case amdgpu::Operation::S_LOAD_B128:
  case amdgpu::Operation::S_BFE_U32:
  case amdgpu::Operation::S_ADD_CO_I32:
  case amdgpu::Operation::S_LSHR_B32:
  case amdgpu::Operation::S_CSELECT_B32:
  case amdgpu::Operation::S_CMP_GE_U32:
  case amdgpu::Operation::S_CMP_LT_I32:
  case amdgpu::Operation::S_CLAUSE:
  case amdgpu::Operation::S_LSHL_B32:
  case amdgpu::Operation::S_LSHL_B64:
  case amdgpu::Operation::S_ADD_NC_U64:
  case amdgpu::Operation::V_OR_B32:
  case amdgpu::Operation::V_MUL_U32_U24:
  case amdgpu::Operation::V_BFE_U32:
  case amdgpu::Operation::V_AND_OR_B32:
  case amdgpu::Operation::V_LSHL_ADD_U32:
  case amdgpu::Operation::V_MAD_U32_U24:
  case amdgpu::Operation::V_LSHL_OR_B32:
  case amdgpu::Operation::V_OR3_B32:
  case amdgpu::Operation::V_CVT_F16_F32:
  case amdgpu::Operation::V_WMMA_F32_16X16X32_F16:
  case amdgpu::Operation::GLOBAL_PREFETCH_B8:
  case amdgpu::Operation::BUFFER_LOAD_B128:
  case amdgpu::Operation::BUFFER_STORE_B16:
  case amdgpu::Operation::V_AND_B32:
  case amdgpu::Operation::V_ADD_NC_U32:
    // Physical register bounds and complete preservation are checked separately.
    // Matrix callbacks additionally require the shared callable-spacing proof.
    return true;
  default:
    return false;
  }
}

bool admitted_instruction(const Instruction &instruction, rocjitsu::IsaFamily arch) {
  if (arch == rocjitsu::IsaFamily::Cdna5 && admitted_cdna5_instruction(instruction)) {
    return true;
  }
  switch (instruction.amdgpu_operation()) {
  case amdgpu::Operation::S_MUL_I32:
  case amdgpu::Operation::S_LOAD_DWORD:
  case amdgpu::Operation::S_LOAD_DWORDX2:
  case amdgpu::Operation::S_MOV_B64:
  case amdgpu::Operation::S_AND_SAVEEXEC_B64:
  case amdgpu::Operation::S_AND_B64:
  case amdgpu::Operation::S_OR_B64:
  case amdgpu::Operation::S_DELAY_ALU:
  case amdgpu::Operation::GLOBAL_STORE_DWORD:
  case amdgpu::Operation::DS_READ_B32:
  case amdgpu::Operation::DS_WRITE_B32:
  case amdgpu::Operation::S_WAIT_KMCNT:
  case amdgpu::Operation::S_WAIT_STORECNT:
  case amdgpu::Operation::S_WAIT_DSCNT:
  case amdgpu::Operation::S_WAIT_LOADCNT_DSCNT:
  case amdgpu::Operation::S_WAIT_STORECNT_DSCNT:
  case amdgpu::Operation::S_WAIT_LOADCNT:
  case amdgpu::Operation::S_WAIT_XCNT:
  case amdgpu::Operation::S_LOAD_B32:
  case amdgpu::Operation::S_LOAD_B64:
  case amdgpu::Operation::S_WAITCNT:
  case amdgpu::Operation::S_WAITCNT_VSCNT:
  case amdgpu::Operation::S_CSELECT_B32:
  case amdgpu::Operation::S_MOV_B32:
  case amdgpu::Operation::S_AND_SAVEEXEC_B32:
  case amdgpu::Operation::S_AND_B32:
  case amdgpu::Operation::S_OR_B32:
  case amdgpu::Operation::S_CMP_EQ_U32:
  case amdgpu::Operation::S_ADD_U32:
  case amdgpu::Operation::S_SUB_U32:
  case amdgpu::Operation::S_ADD_CO_U32:
  case amdgpu::Operation::S_SUB_CO_U32:
  case amdgpu::Operation::S_BRANCH:
  case amdgpu::Operation::S_CBRANCH_SCC0:
  case amdgpu::Operation::S_CBRANCH_SCC1:
  case amdgpu::Operation::S_CBRANCH_VCCZ:
  case amdgpu::Operation::S_CBRANCH_VCCNZ:
  case amdgpu::Operation::S_CBRANCH_EXECZ:
  case amdgpu::Operation::S_CBRANCH_EXECNZ:
  case amdgpu::Operation::S_NOP:
  case amdgpu::Operation::S_ENDPGM:
  case amdgpu::Operation::GLOBAL_STORE_B32:
  case amdgpu::Operation::DS_STORE_B32:
  case amdgpu::Operation::DS_LOAD_B32:
    return true;
  case amdgpu::Operation::V_CMPX_EQ_U32:
  case amdgpu::Operation::V_ADD_U32:
  case amdgpu::Operation::V_NOP:
  case amdgpu::Operation::V_MOV_B32:
  case amdgpu::Operation::V_LSHRREV_B32:
  case amdgpu::Operation::V_LSHLREV_B32:
  case amdgpu::Operation::V_ADD_NC_U32:
  case amdgpu::Operation::V_AND_B32:
  case amdgpu::Operation::V_CMP_EQ_U32:
  case amdgpu::Operation::V_CMP_GT_U32:
    break;
  default:
    return false;
  }

  // The qualified vector forms use VOP1/VOP2/VOPC rather than VOP3. Their
  // first word has bit 31 clear; literals and DPP extensions do not change it.
  // SDWA has the same base format but was never part of this admission set.
  if (instruction.raw_encoding() == nullptr || instruction.size() < 4 ||
      (instruction.raw_encoding()[0] & (uint32_t{1} << 31)) != 0) {
    return false;
  }
  amdgpu::RegisterModifiers modifiers;
  instruction.amdgpu_register_modifiers(modifiers);
  return !modifiers.sdwa;
}

Result reject(InputError &error, std::string message) {
  error = {.code = InputErrorCode::ResourceLimit, .text_offset = {}, .message = std::move(message)};
  return Result::failure();
}

struct NativeLdsForm {
  uint32_t width = 0;
  LdsRangeShape shape = LdsRangeShape::Single;
};

// MI300 ISA §9.1.9 admits BUFFER_LOAD_DWORD to LDS. DWORDX4 is a CDNA4 form.
uint32_t direct_lds_width(const Instruction &inst, IsaFamily arch) {
  if ((arch != IsaFamily::Cdna3 && arch != IsaFamily::Cdna4) || inst.size() != 8 ||
      !(inst.flags() & MEMORY_TO_LDS)) {
    return 0;
  }
  switch (inst.amdgpu_operation()) {
  case amdgpu::Operation::BUFFER_LOAD_DWORD:
    return 4;
  case amdgpu::Operation::BUFFER_LOAD_DWORDX4:
    return arch == IsaFamily::Cdna4 ? 16 : 0;
  default:
    return 0;
  }
}

uint32_t async_transfer_width(const Instruction &instruction) {
  switch (instruction.amdgpu_operation()) {
  case amdgpu::Operation::GLOBAL_LOAD_ASYNC_TO_LDS_B8:
  case amdgpu::Operation::GLOBAL_STORE_ASYNC_FROM_LDS_B8:
    return 1;
  case amdgpu::Operation::GLOBAL_LOAD_ASYNC_TO_LDS_B32:
  case amdgpu::Operation::GLOBAL_STORE_ASYNC_FROM_LDS_B32:
    return 4;
  case amdgpu::Operation::GLOBAL_LOAD_ASYNC_TO_LDS_B64:
  case amdgpu::Operation::GLOBAL_STORE_ASYNC_FROM_LDS_B64:
    return 8;
  case amdgpu::Operation::GLOBAL_LOAD_ASYNC_TO_LDS_B128:
  case amdgpu::Operation::GLOBAL_STORE_ASYNC_FROM_LDS_B128:
    return 16;
  default:
    return 0;
  }
}

template <typename Mubuf>
std::optional<uint16_t> direct_lds_vaddr(const Instruction &instruction, uint32_t allocated_vgprs,
                                         uint32_t allocated_sgprs) {
  Mubuf form{};
  std::memcpy(&form, instruction.raw_encoding(), sizeof(form));
  // The source descriptor occupies four SGPRs. Only the VGPR offset and
  // an inline zero scalar offset are admitted by this profile.
  if (!form.offen || form.idxen || form.offset || form.acc || form.vdata || form.sc0 || form.sc1 ||
      form.nt || form.pad_25 || form.pad_53_54 || form.soffset != 128 ||
      form.vaddr >= allocated_vgprs || form.srsrc * 4u + 4u > allocated_sgprs) {
    return std::nullopt;
  }
  return static_cast<uint16_t>(form.vaddr);
}

NativeLdsForm native_lds_form(const Instruction &instruction) {
  if (instruction.amdgpu_memory_kind() == amdgpu::MemoryKind::Atomic) {
    if (instruction.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Lds) {
      return {};
    }
    switch (instruction.amdgpu_operation()) {
    case amdgpu::Operation::DS_CMPST_RTN_B32:
    case amdgpu::Operation::DS_CMPSTORE_RTN_B32:
    case amdgpu::Operation::DS_ADD_U32:
    case amdgpu::Operation::DS_ADD_F32:
      return {.width = 4};
    case amdgpu::Operation::DS_ADD_U64:
    case amdgpu::Operation::DS_ADD_F64:
      return {.width = 8};
    default:
      return {};
    }
  }
  switch (instruction.amdgpu_operation()) {
  case amdgpu::Operation::DS_LOAD_B32:
  case amdgpu::Operation::DS_STORE_B32:
  case amdgpu::Operation::DS_READ_B32:
  case amdgpu::Operation::DS_WRITE_B32:
    return {.width = 4};
  case amdgpu::Operation::DS_LOAD_U8:
  case amdgpu::Operation::DS_LOAD_I8:
  case amdgpu::Operation::DS_STORE_B8:
  case amdgpu::Operation::DS_READ_U8:
  case amdgpu::Operation::DS_READ_I8:
  case amdgpu::Operation::DS_WRITE_B8:
  case amdgpu::Operation::DS_LOAD_U8_D16:
  case amdgpu::Operation::DS_LOAD_U8_D16_HI:
  case amdgpu::Operation::DS_LOAD_I8_D16:
  case amdgpu::Operation::DS_LOAD_I8_D16_HI:
  case amdgpu::Operation::DS_STORE_B8_D16_HI:
  case amdgpu::Operation::DS_READ_U8_D16:
  case amdgpu::Operation::DS_READ_U8_D16_HI:
  case amdgpu::Operation::DS_READ_I8_D16:
  case amdgpu::Operation::DS_READ_I8_D16_HI:
  case amdgpu::Operation::DS_WRITE_B8_D16_HI:
    return {.width = 1};
  case amdgpu::Operation::DS_LOAD_U16:
  case amdgpu::Operation::DS_LOAD_I16:
  case amdgpu::Operation::DS_STORE_B16:
  case amdgpu::Operation::DS_READ_U16:
  case amdgpu::Operation::DS_READ_I16:
  case amdgpu::Operation::DS_WRITE_B16:
  case amdgpu::Operation::DS_LOAD_U16_D16:
  case amdgpu::Operation::DS_LOAD_U16_D16_HI:
  case amdgpu::Operation::DS_STORE_B16_D16_HI:
  case amdgpu::Operation::DS_READ_U16_D16:
  case amdgpu::Operation::DS_READ_U16_D16_HI:
  case amdgpu::Operation::DS_WRITE_B16_D16_HI:
    return {.width = 2};
  case amdgpu::Operation::DS_LOAD_B64:
  case amdgpu::Operation::DS_STORE_B64:
  case amdgpu::Operation::DS_READ_B64:
  case amdgpu::Operation::DS_WRITE_B64:
    return {.width = 8};
  case amdgpu::Operation::DS_LOAD_B96:
  case amdgpu::Operation::DS_STORE_B96:
  case amdgpu::Operation::DS_READ_B96:
  case amdgpu::Operation::DS_WRITE_B96:
    return {.width = 12};
  case amdgpu::Operation::DS_LOAD_B128:
  case amdgpu::Operation::DS_STORE_B128:
  case amdgpu::Operation::DS_READ_B128:
  case amdgpu::Operation::DS_WRITE_B128:
    return {.width = 16};
  case amdgpu::Operation::DS_READ_B64_TR_B4:
  case amdgpu::Operation::DS_LOAD_TR4_B64:
    return {.width = 8, .shape = LdsRangeShape::Transpose4};
  case amdgpu::Operation::DS_READ_B96_TR_B6:
  case amdgpu::Operation::DS_LOAD_TR6_B96:
    return {.width = 12, .shape = LdsRangeShape::Transpose6};
  case amdgpu::Operation::DS_READ_B64_TR_B8:
  case amdgpu::Operation::DS_LOAD_TR8_B64:
    return {.width = 8, .shape = LdsRangeShape::Transpose8};
  case amdgpu::Operation::DS_READ_B64_TR_B16:
    return {.width = 8, .shape = LdsRangeShape::Transpose16};
  case amdgpu::Operation::DS_LOAD_TR16_B128:
    return {.width = 16, .shape = LdsRangeShape::Transpose16};
  default:
    break;
  }
  const amdgpu::MemoryKind kind = instruction.amdgpu_memory_kind();
  if (kind == amdgpu::MemoryKind::Load || kind == amdgpu::MemoryKind::Store) {
    const std::optional<amdgpu::Ds2Addressing> addressing =
        amdgpu::ds2_addressing(instruction.amdgpu_operation());
    if (addressing) {
      return {.width = addressing->element_bytes,
              .shape = addressing->stride64 ? LdsRangeShape::DualStride64 : LdsRangeShape::Dual};
    }
  }
  return {};
}

// A dual load writes a single tuple. A dual store can take two noncontiguous
// source tuples, so each encoded register must fit the original allocation.
std::optional<RegisterRef> allocated_vgpr_tuple(const Operand *operand, uint32_t words,
                                                uint32_t allocated_vgprs) {
  if (operand == nullptr) {
    return std::nullopt;
  }
  const std::optional<RegisterRef> reg = operand->decoded_vgpr();
  if (!reg || reg->width != words || uint32_t{reg->index} + words > allocated_vgprs) {
    return std::nullopt;
  }
  return reg;
}

uint32_t group_flat_width(const Instruction &instruction) {
  if (instruction.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Flat) {
    return 0;
  }
  using Op = amdgpu::Operation;
  switch (instruction.amdgpu_operation()) {
  case Op::FLAT_LOAD_USHORT:
  case Op::FLAT_LOAD_U16:
  case Op::FLAT_LOAD_SSHORT:
  case Op::FLAT_LOAD_I16:
  case Op::FLAT_LOAD_SHORT_D16:
  case Op::FLAT_LOAD_D16_B16:
  case Op::FLAT_LOAD_SHORT_D16_HI:
  case Op::FLAT_LOAD_D16_HI_B16:
  case Op::FLAT_STORE_SHORT:
  case Op::FLAT_STORE_B16:
  case Op::FLAT_STORE_SHORT_D16_HI:
  case Op::FLAT_STORE_D16_HI_B16:
    return 2;
  case Op::FLAT_LOAD_B32:
  case Op::FLAT_LOAD_DWORD:
  case Op::FLAT_STORE_B32:
  case Op::FLAT_STORE_DWORD:
    return 4;
  case Op::FLAT_LOAD_DWORDX2:
  case Op::FLAT_LOAD_B64:
  case Op::FLAT_STORE_DWORDX2:
  case Op::FLAT_STORE_B64:
    return 8;
  case Op::FLAT_LOAD_DWORDX4:
  case Op::FLAT_LOAD_B128:
  case Op::FLAT_STORE_DWORDX4:
  case Op::FLAT_STORE_B128:
    return 16;
  default:
    return 0;
  }
}

// Only original waits establish guest ordering. Probe envelopes are deliberately
// absent from this analysis: their stronger drains cannot repair a guest race.
bool original_zero_lds_wait(const Instruction &instruction, rocjitsu::IsaFamily arch) {
  if (!uses_split_workgroup_barrier(arch)) {
    return instruction.amdgpu_operation() == amdgpu::Operation::S_WAITCNT &&
           amdgpu::decode_legacy_waitcnt(instruction.raw_encoding()[0] & 0xffff, arch).lgkmcnt == 0;
  }
  const FailureOr<std::optional<amdgpu::WaitFields>> fields =
      amdgpu::WaitCounterPolicy::explicit_wait_fields(instruction, arch);
  return fields.succeeded() && fields.value() &&
         (*fields.value())[amdgpu::WaitCounterPolicy::counter_index(amdgpu::WaitCounterKind::Ds)] ==
             0;
}

// A may-pending lattice with OR joins converges even for the admitted self-loop.
// An outstanding access on any incoming path makes a barrier unsafe. In
// particular, a drain on just one side of a diamond cannot certify its join.
std::unordered_map<const Instruction *, bool>
original_pending_lds(std::span<BasicBlock *const> blocks, rocjitsu::IsaFamily arch,
                     const LocalHelper &call) {
  std::unordered_map<const BasicBlock *, bool> outgoing;
  std::unordered_map<const Instruction *, bool> before;
  for (const BasicBlock *block : blocks) {
    outgoing.emplace(block, false);
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (const BasicBlock *block : blocks) {
      bool pending = false;
      for (const BasicBlock *predecessor : call.predecessors(*block)) {
        pending |= outgoing.at(predecessor);
      }
      for (const Instruction &instruction : block->instructions()) {
        before[&instruction] = pending;
        // Even an unobserved FLAT access can issue to LDS.
        if (native_lds_form(instruction).width != 0 || group_flat_width(instruction) != 0) {
          pending = true;
        } else if (original_zero_lds_wait(instruction, arch)) {
          pending = false;
        }
      }
      bool &previous = outgoing.at(block);
      changed |= previous != pending;
      previous = pending;
    }
  }
  return before;
}

} // namespace

Result qualify_lds_race_entry(const InputProgram &program, InputError &error) {
  const uint32_t group_bytes = program.kernel.descriptor.group_segment_fixed_size;
  if (group_bytes < 4 || group_bytes > 65536) {
    return reject_instruction(error, InputErrorCode::UnsupportedEntry,
                              "native LDS requires an LDS extent in [4, 65536] bytes");
  }
  return Result::success();
}

Result qualify_lds_race_block(const BasicBlock &block, InputError &error) {
  // Defer the conditional self-loop to whole-program barrier qualification.
  for (const BasicBlock *successor : block.successors()) {
    if ((successor != &block && successor->start_offset() <= block.start_offset()) ||
        (successor == &block && block.successors().size() != 2)) {
      return reject_instruction(
          error, InputErrorCode::UnsupportedFlow,
          "only a conditional single-block backedge can enter barrier qualification",
          block.start_offset());
    }
  }
  return Result::success();
}

FailureOr<std::vector<const BasicBlock *>>
qualify_lds_race_cfg(std::span<const std::unique_ptr<BasicBlock>> blocks, const LocalHelper &call,
                     InputError &error) {
  // A trampoline return can point backward without revisiting any executed block.
  // Defer only conditional self-edges to the later whole-program barrier gate;
  // every other edge must form a DAG. This ordering alone does not admit a loop.
  std::unordered_map<const BasicBlock *, size_t> incoming;
  incoming.reserve(blocks.size());
  for (const std::unique_ptr<BasicBlock> &block : blocks) {
    incoming.emplace(block.get(), 0);
  }
  for (const std::unique_ptr<BasicBlock> &block : blocks) {
    for (const BasicBlock *successor : call.successors(*block)) {
      if (successor == block.get() && call.caller) {
        return reject_instruction(error, InputErrorCode::UnsupportedFlow,
                                  "LDS helper calls require an acyclic kernel",
                                  block->start_offset());
      }
      if (successor == block.get() && block->successors().size() == 2) {
        continue;
      }
      const std::unordered_map<const BasicBlock *, size_t>::iterator edge =
          incoming.find(successor);
      if (edge == incoming.end()) {
        return reject_instruction(error, InputErrorCode::UnsupportedFlow,
                                  "CFG successor leaves the selected entry", block->start_offset());
      }
      ++edge->second;
    }
  }
  std::vector<const BasicBlock *> ready;
  ready.reserve(blocks.size());
  for (const std::unique_ptr<BasicBlock> &block : blocks) {
    if (incoming.find(block.get())->second == 0) {
      ready.push_back(block.get());
    }
  }
  for (size_t index = 0; index < ready.size(); ++index) {
    for (const BasicBlock *successor : call.successors(*ready[index])) {
      if (successor == ready[index] && ready[index]->successors().size() == 2) {
        continue;
      }
      size_t &count = incoming.find(successor)->second;
      if (--count == 0) {
        ready.push_back(successor);
      }
    }
  }
  if (ready.size() != blocks.size()) {
    for (const std::unique_ptr<BasicBlock> &block : blocks) {
      if (incoming.find(block.get())->second != 0) {
        return reject_instruction(error, InputErrorCode::UnsupportedFlow,
                                  "MVP does not admit CFG cycles", block->start_offset());
      }
    }
  }
  return ready;
}

Result classify_lds_race_instruction(const Instruction &instruction, rocjitsu::IsaFamily arch,
                                     uint32_t allocated_vgprs,
                                     std::vector<NativeLdsAccess> &accesses, InputError &error,
                                     const FlatSitePolicy *flat_policy, uint32_t allocated_sgprs) {
  const std::string_view name = instruction.mnemonic();
  const amdgpu::Operation operation = instruction.amdgpu_operation();
  const amdgpu::MemoryAddressing addressing = instruction.amdgpu_memory_addressing();
  const uint64_t offset = instruction.src_loc();
  if ((uses_split_workgroup_barrier(arch) && (operation == amdgpu::Operation::S_BARRIER_SIGNAL ||
                                              operation == amdgpu::Operation::S_BARRIER_WAIT)) ||
      (!uses_split_workgroup_barrier(arch) && operation == amdgpu::Operation::S_BARRIER)) {
    return Result::success(); // The complete original group/CFG is qualified below.
  }
  if (const uint32_t width = direct_lds_width(instruction, arch)) {
    const auto address = arch == IsaFamily::Cdna3
                             ? direct_lds_vaddr<cdna3::MubufMachineInst>(
                                   instruction, allocated_vgprs, allocated_sgprs)
                             : direct_lds_vaddr<cdna4::MubufMachineInst>(
                                   instruction, allocated_vgprs, allocated_sgprs);
    if (!address) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "unsupported direct-to-LDS MUBUF operands", offset);
    }
    accesses.push_back({.site = static_cast<uint32_t>(accesses.size()),
                        .original_offset = offset,
                        .kind = AccessKind::Write,
                        .address_vgpr = *address,
                        .width = width,
                        .origin = AccessOrigin::DirectToLds});
    return Result::success();
  }
  const bool tensor_store = operation == amdgpu::Operation::TENSOR_STORE_FROM_LDS;
  if (arch == IsaFamily::Cdna5 &&
      (tensor_store || operation == amdgpu::Operation::TENSOR_LOAD_TO_LDS)) {
    if (instruction.size() != sizeof(cdna5::VimageMachineInst)) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "tensor transfer requires a three-dword VIMAGE", offset);
    }
    const uint32_t *words = instruction.raw_encoding();
    cdna5::VimageMachineInst issue{};
    std::memcpy(&issue, words, sizeof(issue));
    const uint8_t d0 = issue.vaddr0;
    const uint8_t d1 = issue.vaddr1;
    const uint8_t d2 = issue.vaddr2;
    const uint8_t d3 = issue.vaddr3;
    const AccessOrigin origin =
        tensor_store ? AccessOrigin::TensorFromLds : AccessOrigin::TensorToLds;
    const auto expected = tensor_issue(origin, d0, d1, d2, d3);
    if (std::memcmp(words, expected.data(), sizeof(issue)) != 0 ||
        !valid_tensor_groups(d0, d1, d2, d3, allocated_sgprs)) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "tensor transfer requires valid descriptor register groups",
                                offset);
    }
    accesses.push_back({.site = static_cast<uint32_t>(accesses.size()),
                        .original_offset = offset,
                        .kind = tensor_store ? AccessKind::Read : AccessKind::Write,
                        .guest_size = 12,
                        .tensor_d0 = d0,
                        .tensor_d1 = d1,
                        .tensor_d2 = d2,
                        .tensor_d3 = d3,
                        .origin = origin});
    return Result::success();
  }
  if (arch == IsaFamily::Cdna5 && (operation == amdgpu::Operation::S_WAIT_ASYNCCNT ||
                                   operation == amdgpu::Operation::S_WAIT_TENSORCNT)) {
    return Result::success();
  }
  if (const uint32_t width = async_transfer_width(instruction)) {
    cdna5::VglobalMachineInst form{};
    if (arch != IsaFamily::Cdna5 || instruction.size() != sizeof(form)) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "async LDS transfers require gfx1250 VGLOBAL", offset);
    }
    std::memcpy(&form, instruction.raw_encoding(), sizeof(form));
    // Both directions consume a 32-bit LDS address. A global load reads it
    // from VDST (first decoded source), a global store from VSRC (second).
    const bool to_lds = instruction.amdgpu_memory_kind() == amdgpu::MemoryKind::Load;
    const std::optional<RegisterRef> lds =
        allocated_vgpr_tuple(instruction.src_operand(to_lds ? 0 : 1), 1, allocated_vgprs);
    const bool scalar_base = form.saddr != amdgpu::kModernNullSelector;
    if (!lds || form.ioffset || form.nv || form.sve || (to_lds ? form.vsrc : form.vdst) ||
        form.pad_8_13 || form.pad_22_23 || form.pad_40_47 || form.pad_63 ||
        (scalar_base && ((form.saddr & 1u) || form.saddr + 2u > allocated_sgprs)) ||
        !allocated_vgpr_tuple(instruction.src_operand(to_lds ? 1 : 0), scalar_base ? 1 : 2,
                              allocated_vgprs)) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "unsupported async LDS transfer VGLOBAL operands or offset",
                                offset);
    }
    accesses.push_back({.site = static_cast<uint32_t>(accesses.size()),
                        .original_offset = offset,
                        .kind = to_lds ? AccessKind::Write : AccessKind::Read,
                        .address_vgpr = lds->index,
                        .guest_size = static_cast<uint32_t>(instruction.size()),
                        .width = width,
                        .origin = to_lds ? AccessOrigin::AsyncToLds : AccessOrigin::AsyncFromLds});
    return Result::success();
  }
  if (const uint32_t flat_width = group_flat_width(instruction)) {
    const bool rdna = arch == IsaFamily::Rdna3;
    const bool wide = arch == IsaFamily::Rdna4 || arch == IsaFamily::Cdna5;
    const bool read = instruction.amdgpu_memory_kind() == amdgpu::MemoryKind::Load;
    const uint32_t *words = instruction.raw_encoding();
    int32_t immediate;
    std::optional<uint16_t> scalar_base;
    bool scaled_vector_offset = false;
    if (wide) {
      // SADDR changes VADDR into a signed single-dword displacement on CDNA5.
      // The null selector keeps the VGPR-pair form on both architectures.
      const uint32_t value_mask = read ? 0xffu : (0xffu << 23);
      const uint16_t saddr = words[0] & 0x7fu;
      if (saddr != 0x7c && arch == IsaFamily::Cdna5) {
        const auto base =
            instruction.src_operand(instruction.num_src_operands() - 1)->to_register_ref();
        if (!base || base->cls != RegClass::SGPR || base->width != 2 || base->index != saddr ||
            (saddr & 1u) || saddr + 2u > allocated_sgprs) {
          return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                    "FLAT scalar base exceeds ordinary SGPR allocation", offset);
        }
        scalar_base = saddr;
        scaled_vector_offset = (words[1] & (1u << 16)) != 0;
      }
      const uint32_t operand_mask = value_mask | (scalar_base ? 1u << 16 : 0u);
      if (instruction.size() != 12 || (words[0] & 0x00c03f80u) || (saddr != 0x7c && !scalar_base) ||
          (words[1] & ~operand_mask) != 0) {
        return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                  "unsupported Group-FLAT encoding", offset);
      }
      immediate = static_cast<int32_t>(words[2]) >> 8;
    } else {
      const uint32_t saddr = rdna ? 0x7c : 0;
      const uint32_t unused_value = read ? 0x0000ff00u : 0xff000000u;
      if ((!rdna && arch != IsaFamily::Cdna3 && arch != IsaFamily::Cdna4) ||
          instruction.size() != 8 || (words[0] & 0x0203f000u) || (words[1] & unused_value) ||
          ((words[1] >> 16) & 0xff) != saddr) {
        return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                  "unsupported Group-FLAT encoding", offset);
      }
      immediate = words[0] & 0xfff;
    }
    const auto address =
        allocated_vgpr_tuple(instruction.src_operand(0), scalar_base ? 1 : 2, allocated_vgprs);
    const auto value =
        allocated_vgpr_tuple(read ? instruction.dst_operand(0) : instruction.src_operand(1),
                             (flat_width + 3) / 4, allocated_vgprs);
    if (!address || !value) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "FLAT operands exceed allocation", offset);
    }
    const RegisterRef high{scalar_base ? RegClass::SGPR : RegClass::VGPR,
                           static_cast<uint16_t>(scalar_base.value_or(address->index) + 1), 1};
    if (!flat_policy) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "FLAT access requires aperture classification", offset);
    }
    FlatAssumption assumption = FlatAssumption::None;
    if (!flat_policy->shared_high.contains(high)) {
      if (flat_policy->selected_shared_high.contains(high)) {
        assumption = FlatAssumption::SelectedSharedHigh;
      } else if (flat_policy->helper_api == (read ? AccessKind::Read : AccessKind::Write)) {
        assumption = read ? FlatAssumption::HelperLoadAt : FlatAssumption::HelperStoreAt;
      }
      if (flat_policy->non_group_high.contains(high) || assumption == FlatAssumption::None ||
          flat_policy->mode == FlatPolicy::Strict) {
        const auto reason = flat_policy->non_group_high.contains(high)
                                ? FlatExclusionReason::NonGroup
                            : assumption == FlatAssumption::None ? FlatExclusionReason::Unresolved
                                                                 : FlatExclusionReason::Strict;
        flat_policy->exclusions.push_back(
            {offset, static_cast<uint32_t>(instruction.size()), reason,
             reason == FlatExclusionReason::Strict ? assumption : FlatAssumption::None});
        return Result::success();
      }
    }
    // The shared aperture is 4-GiB aligned. Under the saved classification,
    // its low word and the anchor operands determine the offset for each lane.
    accesses.push_back({.site = static_cast<uint32_t>(accesses.size()),
                        .original_offset = offset,
                        .kind = read ? AccessKind::Read : AccessKind::Write,
                        .address_vgpr = address->index,
                        .scalar_base = scalar_base,
                        .scaled_vector_offset = scaled_vector_offset,
                        .immediate_bytes = immediate,
                        .guest_size = static_cast<uint32_t>(instruction.size()),
                        .width = flat_width,
                        .origin = AccessOrigin::GroupFlat,
                        .assumption = assumption});
    return Result::success();
  }
  const bool atomic = instruction.amdgpu_memory_kind() == amdgpu::MemoryKind::Atomic;
  const NativeLdsForm form = native_lds_form(instruction);
  if ((instruction.flags() & BARRIER) != 0 || (atomic && form.width == 0) ||
      name.starts_with("s_barrier") || name.starts_with("s_sendmsg")) {
    return reject_instruction(error, InputErrorCode::UnsupportedSynchronization,
                              "unmodeled synchronization: " + std::string(name), offset);
  }
  if (instruction.transfers_to_lds() || instruction.transfers_from_lds()) {
    return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                              "unmodeled memory/LDS transfer: " + std::string(name), offset);
  }
  const uint32_t width = form.width;
  if ((addressing == amdgpu::MemoryAddressing::Lds || addressing == amdgpu::MemoryAddressing::Gds ||
       addressing == amdgpu::MemoryAddressing::DirectLds) &&
      width == 0) {
    return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                              "unsupported LDS form: " + std::string(name), offset);
  }
  if (width == 0 && !admitted_instruction(instruction, arch)) {
    return reject_instruction(error, InputErrorCode::UnsupportedInstruction,
                              "instruction outside MVP: " + std::string(name), offset);
  }
  if (width != 0) {
    // CDNA3/4 place GDS at bit 16; RDNA and CDNA5 use bit 17.
    const uint32_t gds_bit =
        (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) ? 16 : 17;
    if (instruction.size() != 8 || (instruction.raw_encoding()[0] & (1u << gds_bit)) != 0) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess, "non-native LDS form",
                                offset);
    }
    const bool read = instruction.amdgpu_memory_kind() == amdgpu::MemoryKind::Load;
    const bool dual = is_dual(form.shape);
    const bool transpose = is_transpose(form.shape);
    if (transpose && (!read || (arch != IsaFamily::Cdna4 && arch != IsaFamily::Cdna5) ||
                      instruction.num_dst_operands() != 1 || instruction.num_src_operands() != 2)) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "unsupported LDS transpose operands or target", offset);
    }
    const bool dual_store = dual && !read;
    if (dual && (instruction.num_dst_operands() != 1 ||
                 instruction.num_src_operands() != (dual_store ? 3 : 2))) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "malformed two-address LDS operands", offset);
    }

    const std::optional<RegisterRef> address_reg =
        allocated_vgpr_tuple(instruction.src_operand(0), 1, allocated_vgprs);
    const uint32_t words_per_range = std::max(width / 4, 1u);
    const Operand *value = read ? instruction.dst_operand(0) : instruction.src_operand(1);
    const uint32_t value_words = read && dual ? 2 * words_per_range : words_per_range;
    const std::optional<RegisterRef> value_reg =
        allocated_vgpr_tuple(value, value_words, allocated_vgprs);
    const bool compare_store = operation == amdgpu::Operation::DS_CMPST_RTN_B32 ||
                               operation == amdgpu::Operation::DS_CMPSTORE_RTN_B32;
    if (compare_store && (!allocated_vgpr_tuple(instruction.src_operand(2), 1, allocated_vgprs) ||
                          !allocated_vgpr_tuple(instruction.dst_operand(0), 1, allocated_vgprs))) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "LDS compare-store operands exceed allocation", offset);
    }
    if (!address_reg || !value_reg ||
        (dual_store &&
         !allocated_vgpr_tuple(instruction.src_operand(2), words_per_range, allocated_vgprs))) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "LDS operands exceed allocation", offset);
    }

    if (transpose && arch == IsaFamily::Cdna4 && width == 8 && value_reg->index % 2 != 0) {
      return reject_instruction(error, InputErrorCode::UnsupportedAccess,
                                "CDNA4 B64 transpose requires an even destination VGPR", offset);
    }

    uint16_t immediate = static_cast<uint16_t>(instruction.raw_encoding()[0]);
    LdsRangeRecipe ranges{.shape = form.shape};
    if (dual) {
      ranges = {.shape = form.shape,
                .offset0 = static_cast<uint8_t>(immediate),
                .offset1 = static_cast<uint8_t>(immediate >> 8)};
      // Both ranges share a pre-instruction base and mask. Replay applies each
      // encoded element offset using this form's width and stride.
      immediate = 0;
    }
    accesses.push_back({.site = static_cast<uint32_t>(accesses.size()),
                        .original_offset = offset,
                        .kind = atomic ? AccessKind::Atomic
                                : read ? AccessKind::Read
                                       : AccessKind::Write,
                        .address_vgpr = address_reg->index,
                        .immediate_bytes = immediate,
                        .width = width,
                        .lds_ranges = ranges});
  }
  return Result::success();
}

Result qualify_lds_race_barrier(InputProgram &program, std::span<BasicBlock *const> blocks,
                                const LocalHelper &call, InputError &error) {
  std::vector<const BasicBlock *> barrier_blocks;
  uint32_t members = 0;
  const rocjitsu::IsaFamily arch = program.target->arch;
  const bool split = uses_split_workgroup_barrier(arch);
  const std::unordered_map<const Instruction *, bool> lds_pending_before =
      original_pending_lds(blocks, arch, call);
  for (BasicBlock *block : blocks) {
    std::vector<const Instruction *> instructions;
    for (const Instruction &instruction : block->instructions()) {
      instructions.push_back(&instruction);
      if (instruction.amdgpu_operation() == amdgpu::Operation::S_BARRIER ||
          instruction.amdgpu_operation() == amdgpu::Operation::S_BARRIER_SIGNAL ||
          instruction.amdgpu_operation() == amdgpu::Operation::S_BARRIER_WAIT) {
        ++members;
      }
    }
    for (size_t index = 0; index < instructions.size(); ++index) {
      if (instructions[index]->amdgpu_operation() !=
          (split ? amdgpu::Operation::S_BARRIER_SIGNAL : amdgpu::Operation::S_BARRIER)) {
        continue;
      }
      size_t wait_index = index;
      bool intervening_memory_or_barrier = false;
      if (split) {
        ++wait_index;
        while (wait_index < instructions.size() &&
               instructions[wait_index]->amdgpu_operation() != amdgpu::Operation::S_BARRIER_WAIT) {
          const Instruction &instruction = *instructions[wait_index];
          if (instruction.is_memory_op() || instruction.is_barrier()) {
            intervening_memory_or_barrier = true;
          }
          ++wait_index;
        }
      }
      // Prove readiness from original CFG state, including loop backedges.
      if (wait_index == instructions.size() || intervening_memory_or_barrier ||
          lds_pending_before.at(instructions[index]) || instructions[index]->size() != 4 ||
          instructions[wait_index]->size() != 4) {
        return reject_instruction(
            error, InputErrorCode::UnsupportedSynchronization,
            "requires no outstanding original LDS and barrier groups without intervening memory "
            "operations or barriers",
            instructions[index]->src_loc());
      }
      const bool adjacent = index != 0 && instructions[index - 1]->size() == 4 &&
                            original_zero_lds_wait(*instructions[index - 1], arch);
      bool valid_group = false;
      if (split) {
        const uint32_t signal = arch == rocjitsu::IsaFamily::Rdna4
                                    ? rdna4::build_sop1(rdna4::kSBarrierSignalSop1,
                                                        {.ssrc0 = rdna4::OPR_SSRC_NEG_INT_MIN})[0]
                                    : cdna5::build_sop1(cdna5::kSBarrierSignalSop1,
                                                        {.ssrc0 = cdna5::OPR_SSRC_NEG_INT_MIN})[0];
        const uint32_t wait_opcode = arch == rocjitsu::IsaFamily::Rdna4 ? rdna4::kSBarrierWaitSopp
                                                                        : cdna5::kSBarrierWaitSopp;
        valid_group = instructions[index]->raw_encoding()[0] == signal &&
                      instructions[wait_index]->raw_encoding()[0] ==
                          build_sopp_encoding(arch, wait_opcode, 0xffff).value();
      } else {
        const uint32_t opcode = arch == rocjitsu::IsaFamily::Rdna3
                                    ? rdna3::kSBarrierSopp
                                    : (arch == rocjitsu::IsaFamily::Cdna3 ? cdna3::kSBarrierSopp
                                                                          : cdna4::kSBarrierSopp);
        valid_group =
            instructions[index]->raw_encoding()[0] == build_sopp_encoding(arch, opcode, 0).value();
      }
      if (!valid_group) {
        return reject_instruction(error, InputErrorCode::UnsupportedSynchronization,
                                  "requires a canonical full-workgroup barrier identity",
                                  instructions[index]->src_loc());
      }
      barrier_blocks.push_back(block);
      program.barriers.push_back(
          BarrierFacts{.original_drain = adjacent ? instructions[index - 1]->src_loc() : 0,
                       .original_signal = instructions[index]->src_loc(),
                       .original_wait = instructions[wait_index]->src_loc(),
                       .drain_proof = adjacent ? BarrierDrainProof::AdjacentZeroWait
                                               : BarrierDrainProof::NoOutstandingLds});
    }
  }
  // One block containing every group gives each completed loop cycle the same
  // group order, allowing a retained phase ordinal to identify its occurrence.
  const BasicBlock *loop = nullptr;
  for (const BasicBlock *block : blocks) {
    for (const BasicBlock *successor : block->successors()) {
      if (successor == block) {
        if (loop || block->successors().size() != 2 || members == 0) {
          return reject_instruction(error, InputErrorCode::UnsupportedFlow,
                                    "requires one conditional single-block barrier loop");
        }
        loop = block;
      }
    }
  }
  if (loop) {
    if (std::ranges::any_of(barrier_blocks,
                            [&](const BasicBlock *block) { return block != loop; })) {
      return reject_instruction(error, InputErrorCode::UnsupportedFlow,
                                "all repeated barrier groups must belong to the single loop block");
    }
    program.repeated = true;
  }
  if (members == 0) {
    return Result::success();
  }
  if (program.maximum_workgroup_size <= program.wave_size) {
    return reject_instruction(
        error, InputErrorCode::UnsupportedEntry,
        "barrier profile requires a maximum workgroup size permitting two waves");
  }
  if (program.required_workgroup_size[0] != 0 &&
      program.required_workgroup_size[0] <= program.wave_size) {
    return reject_instruction(error, InputErrorCode::UnsupportedEntry,
                              "required workgroup size must permit two waves for barrier profile");
  }
  if (members != (split ? 2u : 1u) * program.barriers.size() || program.barriers.empty() ||
      program.barriers.size() > kSyncCapacity) {
    return reject_instruction(error, InputErrorCode::UnsupportedSynchronization,
                              "incomplete or repeated workgroup barrier group");
  }
  // For the acyclic profile, deleting the group block must leave no path
  // from the hardware entry to an exit. This also rejects divergent bypasses;
  // scalar barriers themselves execute independently of the current EXEC.
  const auto entry =
      std::ranges::find(blocks, program.kernel.entry_text_offset, &BasicBlock::start_offset);
  if (entry == blocks.end()) {
    return reject_instruction(error, InputErrorCode::UnsupportedSynchronization,
                              "missing barrier entry");
  }
  // A preheader may bypass the loop for zero iterations. Do not require loop
  // groups to dominate exits or infer uniform trip counts; classification needs
  // actual matching completion witnesses from every required wave.
  if (!program.repeated) {
    for (const BasicBlock *barrier_block : barrier_blocks) {
      std::vector<const BasicBlock *> pending{*entry};
      std::set<const BasicBlock *> visited;
      while (!pending.empty()) {
        const BasicBlock *block = pending.back();
        pending.pop_back();
        if (block == barrier_block || !visited.insert(block).second) {
          continue;
        }
        if (call.successors(*block).empty()) {
          return reject_instruction(error, InputErrorCode::UnsupportedSynchronization,
                                    "workgroup barrier does not converge on every exit",
                                    block->start_offset());
        }
        for (const BasicBlock *successor : call.successors(*block)) {
          pending.push_back(successor);
        }
      }
    }
  }
  std::ranges::sort(program.barriers, {}, &BarrierFacts::original_signal);
  return Result::success();
}

FailureOr<uint32_t> lds_race_row_stride(size_t sites, InputError &error, bool has_barriers,
                                        uint32_t quota, bool publication) {
  if (!supported_address_quota(quota, kMaxAddressGroupsPerSite)) {
    return reject(error, "address groups per site must be a power of two in 1..64");
  }
  if (sites > ContractLimits{}.sites) {
    return reject(error, "no bounded LDS report-row layout");
  }
  const uint64_t stride = report_row_bytes(sites, has_barriers, quota, publication);
  if (stride > ContractLimits{}.report_bytes - kReportHeaderBytes) {
    return reject(error, "no bounded LDS report-row layout");
  }
  return static_cast<uint32_t>(stride);
}

Result validate_lds_race_accesses(const InputProgram &program, const Manifest &manifest,
                                  std::span<BasicBlock *const> blocks,
                                  std::span<const uint8_t> prepared_text, InputError &error) {
  if (program.publication != manifest.publication) {
    return reject(error, "publication facts differ from original qualification");
  }
  size_t returning_adds = 0;
  std::unordered_map<uint64_t, uint32_t> transfer_drains;
  std::set<uint64_t> barrier_offsets;
  std::unordered_map<uint64_t, size_t> access_offsets;
  size_t terminal_bundles = 0;
  size_t exits = 0;
  for (BasicBlock *block : blocks) {
    for (const Instruction &instruction : block->instructions()) {
      const amdgpu::Operation operation = instruction.amdgpu_operation();
      if (operation == amdgpu::Operation::S_ENDPGM) {
        ++exits;
      }
      if (operation == amdgpu::Operation::S_SENDMSG) {
        if (program.terminal_exits.empty() || instruction.src_loc() > prepared_text.size() ||
            prepared_text.size() - instruction.src_loc() < 8 ||
            std::memcmp(prepared_text.data() + instruction.src_loc(),
                        program.image.data() + program.text_file_offset +
                            program.terminal_exits.front().deallocation,
                        8) != 0) {
          return reject(error,
                        "final terminal deallocation/endpgm bundle differs from original bytes");
        }
        ++terminal_bundles;
      }
      if (program.publication && (operation == amdgpu::Operation::GLOBAL_ATOMIC_ADD_U32 ||
                                  operation == amdgpu::Operation::GLOBAL_ATOMIC_ADD)) {
        ++returning_adds;
        if (instruction.src_loc() != program.publication->atomic_offset ||
            static_cast<uint64_t>(instruction.size()) !=
                program.publication_ready_offset - program.publication->atomic_offset ||
            std::memcmp(instruction.raw_encoding(),
                        program.image.data() + program.text_file_offset +
                            program.publication->atomic_offset,
                        instruction.size()) != 0) {
          return reject(error, "prepared returning atomic differs from original");
        }
      }
      if (operation == amdgpu::Operation::S_BARRIER ||
          operation == amdgpu::Operation::S_BARRIER_SIGNAL ||
          operation == amdgpu::Operation::S_BARRIER_WAIT) {
        barrier_offsets.insert(instruction.src_loc());
      }
      if (instruction.size() == 4 && (operation == amdgpu::Operation::S_WAITCNT ||
                                      operation == amdgpu::Operation::S_WAIT_TENSORCNT ||
                                      operation == amdgpu::Operation::S_WAIT_ASYNCCNT)) {
        transfer_drains.emplace(instruction.src_loc(), instruction.raw_encoding()[0]);
      }
      if (native_lds_form(instruction).width != 0 || group_flat_width(instruction) != 0 ||
          direct_lds_width(instruction, program.target->arch) != 0 ||
          async_transfer_width(instruction) != 0 ||
          operation == amdgpu::Operation::TENSOR_LOAD_TO_LDS ||
          operation == amdgpu::Operation::TENSOR_STORE_FROM_LDS) {
        access_offsets.emplace(instruction.src_loc(), instruction.size());
      }
    }
  }
  if (program.publication && returning_adds != 1) {
    return reject(error, "prepared returning atomic multiplicity differs from original");
  }
  std::set<uint64_t> expected_barriers;
  for (const BarrierFacts &barrier : manifest.barriers) {
    expected_barriers.insert(barrier.prepared_signal);
    expected_barriers.insert(barrier.prepared_wait);
    if (std::memcmp(program.image.data() + program.text_file_offset + barrier.original_signal,
                    prepared_text.data() + barrier.prepared_signal, 4) != 0 ||
        std::memcmp(program.image.data() + program.text_file_offset + barrier.original_wait,
                    prepared_text.data() + barrier.prepared_wait, 4) != 0) {
      return reject(error, "final reachable barrier operations differ from original group");
    }
  }
  if (terminal_bundles != program.terminal_exits.size() || exits != program.exit_offsets.size()) {
    return reject(error, "final terminal exit multiplicity differs from original");
  }
  if (barrier_offsets != expected_barriers) {
    return reject(error, "final reachable barrier multiplicity differs from original");
  }
  if (access_offsets.size() !=
      manifest.sites.size() + program.flat_exclusions.size() + program.excluded_sites.size()) {
    return reject(error, "final reachable guest access multiplicity differs from original");
  }
  for (const SiteFacts &site : manifest.sites) {
    // The transfer drain is never an insertion anchor. It must still be reachable at
    // the original PC, even though the issue itself moved into a trampoline.
    if (requires_transfer_wait(site.origin) &&
        (!transfer_drains.contains(site.original_completion_wait) ||
         !is_transfer_drain(program.target->arch, transfer_drains.at(site.original_completion_wait),
                            site.origin) ||
         std::memcmp(program.image.data() + program.text_file_offset +
                         site.original_completion_wait,
                     prepared_text.data() + site.original_completion_wait, 4) != 0)) {
      return reject(error, "original transfer completion wait missing from final text");
    }
    if (access_offsets.erase(site.prepared_guest_offset) != 1 ||
        std::memcmp(program.image.data() + program.text_file_offset + site.original_offset,
                    prepared_text.data() + site.prepared_guest_offset, site.original_size) != 0) {
      return reject(error, "final guest LDS operation/map differs from original bytes");
    }
  }
  // Multiplicity matters when several uninstrumented accesses have identical bytes.
  using EncodedAccess = std::array<uint8_t, 13>;
  const auto encoding = [](const uint8_t *start, size_t size) {
    EncodedAccess bytes{};
    std::memcpy(bytes.data(), start, size);
    bytes.back() = static_cast<uint8_t>(size);
    return bytes;
  };
  std::multiset<EncodedAccess> excluded_guests;
  const uint8_t *source = program.image.data() + program.text_file_offset;
  for (const FlatExclusion &site : program.flat_exclusions) {
    excluded_guests.insert(encoding(source + site.original_offset, site.original_size));
  }
  for (const ExcludedAccessSite &site : program.excluded_sites) {
    excluded_guests.insert(encoding(source + site.original_offset, site.original_size));
  }
  for (const auto &[pc, size] : access_offsets) {
    if (size != 8 && size != 12) {
      return reject(error, "unexpected unmapped access instruction size");
    }
    const EncodedAccess words = encoding(prepared_text.data() + pc, size);
    const auto found = excluded_guests.find(words);
    if (found == excluded_guests.end()) {
      return reject(error, "unmapped guest access differs from an excluded original");
    }
    excluded_guests.erase(found);
  }
  return Result::success();
}

} // namespace rocjitsu::consan
