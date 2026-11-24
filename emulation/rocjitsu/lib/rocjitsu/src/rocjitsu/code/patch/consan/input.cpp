// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/consan/input.h"
#include "rocjitsu/code/consan/encoding.h"
#include "rocjitsu/code/consan/image/metadata.h"
#include "rocjitsu/code/consan/transfer_wait.h"
#include "rocjitsu/code/patch/consan/local_helper.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/analysis/exec_state.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/kernel_scope.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/entry_prologue.h"
#include "rocjitsu/code/patch/kernel_text_layout.h"
#include "rocjitsu/code/patch/probe_callable.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"
#include "util/sha256.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <ranges>
#include <string>
#include <unordered_map>
#include <utility>

namespace rocjitsu::consan {
namespace {

namespace kd = rocjitsu::amdhsa;

Result reject(InputError &error, InputErrorCode code, std::string message,
              std::optional<uint64_t> offset = std::nullopt) {
  error = {.code = code, .text_offset = offset, .message = std::move(message)};
  return Result::failure();
}

Result validate_image_header(std::span<const uint8_t> image, const TargetProfile &profile,
                             InputError &error) {
  Elf64_Ehdr header{};
  if (image.size() < sizeof(header)) {
    return reject(error, InputErrorCode::InvalidImage, "truncated ELF header");
  }
  std::memcpy(&header, image.data(), sizeof(header));
  if (std::memcmp(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_ident[EI_OSABI] != ELFOSABI_AMDGPU_HSA || header.e_type != ET_DYN ||
      header.e_machine != EM_AMDGPU) {
    return reject(error, InputErrorCode::InvalidImage,
                  "expected little-endian AMDHSA ET_DYN ELF64");
  }
  const std::optional<kd::CodeObjectVersion> version =
      kd::code_object_version(header.e_ident[EI_ABIVERSION]);
  if (!version || !supports_code_object_version(version->number) ||
      (header.e_flags & EF_AMDGPU_MACH) != profile.elf_machine ||
      (header.e_flags & ~uint32_t{0xfff}) != 0) {
    return reject(error, InputErrorCode::UnsupportedTarget,
                  "concrete target requires matching code-object v3, v4, v5 or v6");
  }
  return Result::success();
}

Result validate_entry_abi(const kd::kernel_descriptor_t &descriptor, const TargetProfile &target,
                          ScopeKind scope, uint8_t code_object_abi, InputError &error) {
  constexpr uint32_t kProperties = kd::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR |
                                   kd::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32;
  if ((descriptor.kernel_code_properties & ~kProperties) != 0) {
    return reject(error, InputErrorCode::UnsupportedEntry, "unsupported kernel entry properties");
  }
  if ((descriptor.kernel_code_properties &
       kd::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR) == 0) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "entry requires the kernarg SGPR pointer");
  }

  const bool gfx1250_trace = scope == ScopeKind::ExecutionTrace && target.id == 1250;
  const uint32_t user_sgprs = kernel_descriptor_user_sgpr_count(target.arch, descriptor);
  if (user_sgprs < 2 ||
      (user_sgprs > 16 && (!gfx1250_trace || kernarg_preload_length(descriptor) == 0))) {
    return reject(error, InputErrorCode::UnsupportedEntry, "unsupported entry user SGPR count");
  }
  const uint32_t wave_size = kernel_wavefront_size(target.arch, descriptor);
  if (!supports_wave(target, wave_size)) {
    return reject(error, InputErrorCode::UnsupportedEntry, "unsupported kernel wave mode");
  }
  // The gfx1100 wave32 CP initialization workaround needs sixteen inputs even
  // when the program uses fewer; scratch must also start beyond those inputs.
  if (target.id == 1100 && wave_size == 32 &&
      kernel_descriptor_initial_sgpr_count(target.arch, descriptor) < 16) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "gfx1100 wave32 requires input SGPR padding");
  }

  if (descriptor.private_segment_fixed_size != 0) {
    return reject(error, InputErrorCode::UnsupportedEntry, "entry requires no private frame");
  }
  // Trace qualifies the restore window after metadata supplies the original argument extent.
  if (!gfx1250_trace && kernarg_preload_length(descriptor) != 0) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "kernarg preload requires gfx1250 execution tracing");
  }
  const uint32_t rsrc2 = descriptor.compute_pgm_rsrc2;
  const uint32_t workitem =
      RJ_AMDHSA_BITS_GET(rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID);
  constexpr uint32_t kWorkgroupYZ = kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                                    kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
  constexpr uint32_t kWorkgroupXYZ =
      kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X | kWorkgroupYZ;
  const bool workitem_x = workitem == 0 && (gfx1250_trace || !(rsrc2 & kWorkgroupYZ));
  // In a complete 1D dispatch packed v0 has zero Y/Z, so the existing
  // snapshot of lane zero gives the wave's first local X for either mode.
  // Enabling the other workgroup IDs does not move the workgroup X input.
  const bool lds_xyz = scope == ScopeKind::NativeLdsNoSynchronization &&
                       code_object_abi >= ELFABIVERSION_AMDGPU_HSA_V4 &&
                       code_object_abi <= ELFABIVERSION_AMDGPU_HSA_V6 &&
                       (workitem == 0 || workitem == 2) && (rsrc2 & kWorkgroupXYZ) == kWorkgroupXYZ;
  if ((rsrc2 & kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO) || (!workitem_x && !lds_xyz)) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "unsupported workitem or workgroup entry inputs");
  }
  return Result::success();
}

bool deallocates_vgprs(const Instruction &instruction, rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna5 && instruction.mnemonic() == "s_sendmsg" &&
         instruction.size() == 4 && (instruction.raw_encoding()[0] & 0xffff) == 3;
}

Result qualify_terminal_exit(const BasicBlock &block, InputProgram &program, InputError &error) {
  std::vector<const Instruction *> instructions;
  for (const Instruction &instruction : block.instructions())
    instructions.push_back(&instruction);
  for (size_t index = 0; index < instructions.size(); ++index) {
    const Instruction &deallocation = *instructions[index];
    if (!deallocates_vgprs(deallocation, program.target->arch))
      continue;
    if (index + 2 != instructions.size() || !block.successors().empty() ||
        instructions[index + 1]->amdgpu_operation() != amdgpu::Operation::S_ENDPGM ||
        instructions[index + 1]->size() != 4 ||
        deallocation.src_loc() + 4 != instructions[index + 1]->src_loc())
      return reject(error, InputErrorCode::UnsupportedFlow,
                    "VGPR deallocation requires an adjacent terminal s_endpgm",
                    deallocation.src_loc());
    program.terminal_exits.push_back({.original_exit = instructions[index + 1]->src_loc(),
                                      .deallocation = deallocation.src_loc()});
  }
  return Result::success();
}

// Track a shared or private aperture high word. A vector
// definition under unknown EXEC proves this only for lanes active at that
// point. A later EXEC change can expose older values in the other lanes.
enum class ApertureSelector { SharedBase = 235, PrivateBase = 237 };

struct ApertureWords {
  RegisterSet active;
  RegisterSet all_lanes;

  void transfer(const Instruction &inst, const InstDefUse &effects, ExecState exec,
                std::optional<ApertureSelector> base) {
    using Op = amdgpu::Operation;
    const Op op = inst.amdgpu_operation();
    const auto *source = inst.num_src_operands() ? inst.src_operand(0) : nullptr;
    const auto *destination = inst.num_dst_operands() ? inst.dst_operand(0) : nullptr;
    std::optional<RegisterRef> proven;
    bool all = false;
    bool writes_exec =
        (inst.flags() & WRITES_EXEC) || effects.defs.contains({RegClass::EXEC, 0, 1});
    if (source && destination) {
      const auto dst = destination->to_register_ref();
      const auto src = source->to_register_ref();
      writes_exec |= dst && dst->cls == RegClass::EXEC;
      if (dst && op == Op::S_MOV_B64 && dst->cls == RegClass::SGPR && dst->width == 2 && base &&
          source->has_register_selector() && source->encoding_value() == static_cast<int>(*base)) {
        proven = RegisterRef{RegClass::SGPR, static_cast<uint16_t>(dst->index + 1), 1};
        all = true;
      } else if (op == Op::S_MOV_B64 && dst && src && dst->cls == RegClass::SGPR &&
                 src->cls == RegClass::SGPR && dst->width == 2 && src->width == 2 &&
                 active.contains({RegClass::SGPR, static_cast<uint16_t>(src->index + 1), 1})) {
        proven = RegisterRef{RegClass::SGPR, static_cast<uint16_t>(dst->index + 1), 1};
        all = true;
      } else if (op == Op::S_CSELECT_B32 && dst && dst->cls == RegClass::SGPR && src &&
                 active.contains(*src) && inst.num_src_operands() >= 2) {
        // Both SGPR inputs retain their common aperture class whichever SCC selects.
        const auto rhs = inst.src_operand(1)->to_register_ref();
        if (rhs && active.contains(*rhs)) {
          proven = dst;
          all = true;
        }
      } else if (dst && src && dst->width == 1 && src->width == 1 && active.contains(*src) &&
                 ((op == Op::S_MOV_B32 && dst->cls == RegClass::SGPR &&
                   src->cls == RegClass::SGPR) ||
                  (op == Op::V_MOV_B32 && inst.size() == 4 && dst->cls == RegClass::VGPR))) {
        proven = dst;
        all = dst->cls == RegClass::SGPR || (exec == ExecState::Full && all_lanes.contains(*src));
      }
    }

    active -= effects.defs;
    all_lanes -= effects.defs;
    if (effects.conditional_vgpr_def) {
      active.erase(*effects.conditional_vgpr_def);
      all_lanes.erase(*effects.conditional_vgpr_def);
    }
    if (writes_exec && op != Op::S_AND_SAVEEXEC_B32 && op != Op::S_AND_SAVEEXEC_B64 &&
        op != Op::V_CMPX_EQ_U32)
      active = all_lanes;
    if (proven) {
      active.expand(*proven);
      if (all)
        all_lanes.expand(*proven);
    }
  }
};

// Track bytes that hold one value across the current EXEC lanes. The
// original-entry whitelist excludes VGPR bank and indexing mode changes.
class BlockUniformBytes {
public:
  UniformStoreProof store_proof(const Instruction &store, const NativeLdsAccess &site) const {
    if (site.origin != AccessOrigin::Native || site.kind != AccessKind::Write ||
        site.lds_ranges.shape != LdsRangeShape::Single)
      return UniformStoreProof::None;
    // The native classifier checked the ADDR and DATA0 allocation and tuple
    // widths. The decoder identifies the selected DATA0 bytes in each word.
    const Operand &payload = *store.src_operand(1);
    const RegisterRef address = *store.src_operand(0)->decoded_vgpr();
    const RegisterRef data = *payload.decoded_vgpr();
    const unsigned selected = payload.register_byte_mask();
    return uniform_bytes(address) == 0xf && selected && (uniform_bytes(data) & selected) == selected
               ? UniformStoreProof::BlockLocalBroadcast
               : UniformStoreProof::None;
  }

  void transfer(const Instruction &inst, const InstDefUse &effects) {
    if (writes_execution_mask(inst) && !intersects_execution_mask(inst))
      bytes_ = {};
    const std::optional<RegisterRef> dst =
        inst.num_dst_operands() ? inst.dst_operand(0)->decoded_vgpr() : std::nullopt;
    // Read the old destination or an aliased shift source before killing defs.
    const unsigned derived = dst ? defined_bytes(inst, *dst) : 0;
    for (unsigned byte = 0; byte < bytes_.size(); ++byte) {
      bytes_[byte] -= effects.defs;
      if (effects.conditional_vgpr_def)
        bytes_[byte].erase(*effects.conditional_vgpr_def);
      if (derived & (1u << byte))
        bytes_[byte].expand(*dst);
    }
  }

private:
  unsigned uniform_bytes(RegisterRef reg) const {
    unsigned mask = 0;
    for (unsigned byte = 0; byte < bytes_.size(); ++byte) {
      if (bytes_[byte].contains(reg))
        mask |= 1u << byte;
    }
    return mask;
  }

  unsigned defined_bytes(const Instruction &inst, RegisterRef dst) const {
    if (inst.has_d16_memory_data() &&
        inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Lds &&
        inst.amdgpu_memory_kind() == amdgpu::MemoryKind::Load && dst.width == 1) {
      amdgpu::RegisterModifiers modifiers;
      inst.amdgpu_register_modifiers(modifiers);
      // The other half is preserved or cleared uniformly on SRAM-ECC targets.
      // Neither case introduces variation into a previously uniform byte.
      return uniform_bytes(dst) & ~modifiers.memory_result_bytes;
    }
    // Only plain four-byte vector operations have these lane and operand
    // semantics; extended encodings can select other lanes or partial bytes.
    if (inst.size() != 4 || dst.width != 1)
      return 0;
    using Op = amdgpu::Operation;
    switch (inst.amdgpu_operation()) {
    case Op::V_MOV_B32: {
      const Operand &source = *inst.src_operand(0);
      const std::optional<RegisterRef> reg = source.to_register_ref();
      return source.const_value() || (reg && reg->cls == RegClass::SGPR) ? 0xf : 0;
    }
    case Op::V_LSHLREV_B32:
    case Op::V_LSHRREV_B32: {
      const std::optional<RegisterRef> source = inst.src_operand(1)->decoded_vgpr();
      if (!source || source->width != 1 || inst.src_operand(0)->const_value() != 8)
        return 0;
      const unsigned input = uniform_bytes(*source);
      return inst.amdgpu_operation() == Op::V_LSHLREV_B32 ? (input << 1) & 0xf : input >> 1;
    }
    default:
      return 0;
    }
  }

  static bool intersects_execution_mask(const Instruction &inst) {
    using Op = amdgpu::Operation;
    const std::optional<RegisterRef> dst =
        inst.num_dst_operands() ? inst.dst_operand(0)->to_register_ref() : std::nullopt;
    switch (inst.amdgpu_operation()) {
    case Op::S_AND_SAVEEXEC_B32:
    case Op::S_AND_SAVEEXEC_B64:
      // A separate SGPR destination receives the saved mask.
      return dst && dst->cls == RegClass::SGPR;
    case Op::S_AND_B32:
    case Op::S_AND_B64:
      // The intersection must read the same EXEC bits it writes. Copying
      // bits from exec_lo into exec_hi could activate different lanes.
      return dst && dst->cls == RegClass::EXEC &&
             (dst == inst.src_operand(0)->to_register_ref() ||
              dst == inst.src_operand(1)->to_register_ref());
    default:
      return false;
    }
  }

  std::array<RegisterSet, 4> bytes_;
};

struct FlatPointers {
  ApertureWords shared, non_group, selected;
  void transfer(const Instruction &inst, const InstDefUse &effects, ExecState exec) {
    // Qualify a shared high word paired with an unknown SGPR or inline zero
    // (the null arm of a generic LDS pointer select).
    std::optional<RegisterRef> selected_dst;
    if (inst.amdgpu_operation() == amdgpu::Operation::S_CSELECT_B32 &&
        inst.num_src_operands() >= 2 && inst.num_dst_operands() == 1) {
      const auto shared_with_alternative = [&](const Operand &source, const Operand &alternative) {
        const auto reg = source.to_register_ref();
        if (!reg || reg->cls != RegClass::SGPR || !shared.active.contains(*reg))
          return false;
        if (const auto other = alternative.to_register_ref())
          return other->cls == RegClass::SGPR && !shared.active.contains(*other) &&
                 !non_group.active.contains(*other);
        return alternative.has_register_selector() && alternative.const_value() == 0;
      };
      const Operand &lhs = *inst.src_operand(0);
      const Operand &rhs = *inst.src_operand(1);
      const auto dst = inst.dst_operand(0)->to_register_ref();
      if (dst && dst->cls == RegClass::SGPR &&
          (shared_with_alternative(lhs, rhs) || shared_with_alternative(rhs, lhs)))
        selected_dst = dst;
    }
    shared.transfer(inst, effects, exec, ApertureSelector::SharedBase);
    non_group.transfer(inst, effects, exec, ApertureSelector::PrivateBase);
    selected.transfer(inst, effects, exec, {});
    if (selected_dst) {
      selected.active.expand(*selected_dst);
      selected.all_lanes.expand(*selected_dst);
    }
  }

  void intersect(const FlatPointers &other) {
    shared.active &= other.shared.active;
    shared.all_lanes &= other.shared.all_lanes;
    non_group.active &= other.non_group.active;
    non_group.all_lanes &= other.non_group.all_lanes;
    selected.active &= other.selected.active;
    selected.all_lanes &= other.selected.all_lanes;
  }
};

Result collect_trace_code(const std::vector<std::unique_ptr<BasicBlock>> &blocks,
                          InputProgram &program, RegisterSet &used, const InputLimits &limits,
                          InputError &error, bool qualified_pc_flow) {
  size_t instruction_count = 0;
  for (const std::unique_ptr<BasicBlock> &block : blocks) {
    if (block->has_implicit_terminator() ||
        (!qualified_pc_flow && (block->successor_issue() != BasicBlock::SuccessorIssue::None ||
                                !block->call_edges().empty()))) {
      return reject(error, InputErrorCode::UnsupportedFlow, "original control flow is not closed",
                    block->start_offset());
    }
    for (const Instruction &instruction : block->instructions()) {
      if (instruction_count++ >= limits.instructions) {
        return reject(error, InputErrorCode::ResourceLimit, "instruction analysis budget exceeded");
      }
      const uint64_t offset = instruction.src_loc();
      if (!qualified_pc_flow && (instruction.flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) != 0) {
        return reject(error, InputErrorCode::UnsupportedFlow, "indirect transfer is outside MVP",
                      offset);
      }
      // KernelExit callbacks can read VGPRs whose MFMA/SMFMAC result is still
      // pending. No callable spacing proof exists for these producers, even
      // when every operand uses ordinary VGPRs rather than accumulators.
      if (instruction.is_mfma())
        return reject(error, InputErrorCode::UnsupportedInstruction,
                      "execution tracing requires proven MFMA/SMFMAC register spacing", offset);
      if (program.target->arch == IsaFamily::Cdna5 &&
          is_unsupported_cdna5_valu_producer(instruction))
        return reject(error, InputErrorCode::UnsupportedInstruction,
                      "execution tracing does not admit an unknown matrix producer", offset);
      if (program.target->arch == IsaFamily::Cdna5 && requires_cdna5_valu_follower(instruction))
        return reject(error, InputErrorCode::UnsupportedInstruction,
                      "execution tracing does not admit packed permute adjacency", offset);
      const std::string_view name = instruction.mnemonic();
      if (!qualified_pc_flow && (name == "s_getpc_b64" || name == "s_get_pc_i64")) {
        return reject(error, InputErrorCode::UnsupportedFlow,
                      "execution tracing does not admit guest code-address introspection", offset);
      }
      // VGPR deallocation releases the registers required by the exit callback.
      if ((name == "s_sendmsg" || name == "s_sendmsghalt") &&
          (instruction.raw_encoding()[0] & 0x7f) == 3) {
        return reject(error, InputErrorCode::UnsupportedFlow,
                      "execution tracing does not admit guest VGPR deallocation", offset);
      }
      const InstDefUse effects(instruction, program.wave_size);
      used |= effects.uses;
      used |= effects.defs;
      const std::optional<int64_t> branch = instruction.branch_offset_bytes();
      if (branch) {
        const int64_t destination = static_cast<int64_t>(offset) + instruction.size() + *branch;
        if (destination < 0 || static_cast<uint64_t>(destination) >= program.text_bytes) {
          return reject(error, InputErrorCode::UnsupportedFlow, "branch leaves original text",
                        offset);
        }
      }
      if ((instruction.flags() & PROGRAM_TERMINATOR) != 0) {
        if (name != "s_endpgm") {
          return reject(error, InputErrorCode::UnsupportedFlow,
                        "kernel exit requires a recognized s_endpgm", offset);
        }
        program.exit_offsets.push_back(offset);
      }
    }
  }
  if (program.exit_offsets.empty()) {
    return reject(error, InputErrorCode::UnsupportedFlow, "selected entry has no kernel exit");
  }
  std::ranges::sort(program.exit_offsets);
  return Result::success();
}

template <size_t N>
bool exact_encoding(const Instruction &inst, const std::array<uint32_t, N> &words) {
  return inst.size() == sizeof(words) &&
         !std::memcmp(inst.raw_encoding(), words.data(), sizeof(words));
}

// Follow just the kernarg pointer, completed scalar B64 loads, lane-zero EXEC
// and two nonnegative vector offset definitions. Joins discard all provenance.
class PublicationStoreState {
public:
  bool kernarg = false;
  bool lane_zero = false;
  bool initial_x = false;
  // Reusing a destination can race an earlier outstanding memory load. Only
  // first definitions establish pointer and vector bounds in this profile.
  RegisterSet defined;
  std::map<unsigned, uint32_t> pending, pointers, offsets;

  void advance(const Instruction &inst, uint32_t wave_size, const TargetProfile &target) {
    const bool cdna = publication_uses_cdna_recipe(target.id);
    const bool rdna = target.id == 1100;
    using namespace cdna5;
    using Op = amdgpu::Operation;
    const InstDefUse effects(inst, wave_size, nullptr, UnknownVgprDefPolicy::ExpandAll);
    const auto writes = [&](RegClass cls, unsigned reg) {
      const RegisterRef ref{cls, static_cast<uint16_t>(reg), 1};
      return effects.defs.contains(ref) ||
             (effects.conditional_vgpr_def && effects.conditional_vgpr_def->cls == cls &&
              reg >= effects.conditional_vgpr_def->index &&
              reg - effects.conditional_vgpr_def->index < effects.conditional_vgpr_def->width);
    };
    const auto kills_pointer = [&](const auto &entry) {
      return writes(RegClass::SGPR, entry.first) || writes(RegClass::SGPR, entry.first + 1);
    };
    std::erase_if(pointers, kills_pointer);
    std::erase_if(pending, kills_pointer);
    std::erase_if(offsets, [&](const auto &entry) { return writes(RegClass::VGPR, entry.first); });
    // Pointer kills track ordinary SGPRs. A named destination such as VCC
    // has a different register class even when SMEM accepts its encoding.
    const auto fresh_sgpr_pair = [&](uint16_t first, uint16_t last_sgpr) {
      return first % 2 == 0 && first < last_sgpr && !defined.intersects({RegClass::SGPR, first, 2});
    };
    if (!rdna && kernarg && inst.amdgpu_operation() == Op::S_LOAD_B64 &&
        inst.size() == sizeof(SmemMachineInst)) {
      SmemMachineInst load;
      std::memcpy(&load, inst.raw_encoding(), sizeof(load));
      // SMEM rounds its byte offset down to a dword. Restrict the proof to
      // natural B64 pointer slots so the saved argument names the same bytes.
      if (load.ioffset % 8 == 0 && fresh_sgpr_pair(load.sdata, OPR_SDST_SGPR_MAX) &&
          exact_encoding(inst, build_smem(kSLoadB64Smem, {.sdata = uint8_t(load.sdata),
                                                          .ioffset = load.ioffset,
                                                          .soffset = OPR_SMEM_OFFSET_NULL})))
        pending[load.sdata] = load.ioffset;
    }
    if (rdna && kernarg && inst.amdgpu_operation() == Op::S_LOAD_B64 &&
        inst.size() == sizeof(rdna3::SmemMachineInst)) {
      rdna3::SmemMachineInst load;
      std::memcpy(&load, inst.raw_encoding(), sizeof(load));
      if (load.offset < (1u << 20) && load.offset % 8 == 0 &&
          fresh_sgpr_pair(load.sdata, rdna3::OPR_SDST_SGPR_MAX) &&
          exact_encoding(inst, rdna3::build_smem(rdna3::kSLoadB64Smem,
                                                 {.sdata = uint8_t(load.sdata),
                                                  .offset = load.offset,
                                                  .soffset = rdna3::OPR_SMEM_OFFSET_NULL})))
        pending[load.sdata] = load.offset;
    }
    if (cdna && kernarg && inst.amdgpu_operation() == Op::S_LOAD_DWORDX2 &&
        inst.size() == sizeof(cdna4::SmemMachineInst)) {
      cdna4::SmemMachineInst load;
      std::memcpy(&load, inst.raw_encoding(), sizeof(load));
      if (load.offset % 8 == 0 && fresh_sgpr_pair(load.sdata, cdna4::OPR_SDST_SGPR_MAX) &&
          exact_encoding(
              inst,
              cdna4::build_smem(cdna4::kSLoadDwordx2Smem,
                                {.sdata = uint8_t(load.sdata), .imm = 1, .offset = load.offset})))
        pending[load.sdata] = load.offset;
    }
    if (!pending.empty()) {
      bool drains_kernarg = false;
      if (cdna || rdna) {
        drains_kernarg =
            inst.amdgpu_operation() == Op::S_WAITCNT &&
            amdgpu::decode_legacy_waitcnt(inst.raw_encoding()[0] & 0xffff, target.arch).lgkmcnt ==
                0;
      } else if (target.arch == IsaFamily::Rdna4) {
        using amdgpu::WaitCounterPolicy;
        const size_t km_index = WaitCounterPolicy::counter_index(amdgpu::WaitCounterKind::Km);
        const FailureOr<std::optional<amdgpu::WaitFields>> wait =
            WaitCounterPolicy::explicit_wait_fields(inst, target.arch);
        drains_kernarg = wait.succeeded() && wait.value() && (*wait.value())[km_index] == 0;
      } else {
        drains_kernarg = exact_encoding(inst, build_sopp(kSWaitKmcntSopp));
      }
      if (drains_kernarg) {
        pointers.insert(pending.begin(), pending.end());
        pending.clear();
      }
    }
    kernarg &= !writes(RegClass::SGPR, 0) && !writes(RegClass::SGPR, 1);
    if (inst.num_dst_operands()) {
      const auto dst = inst.dst_operand(0)->to_register_ref();
      if (dst && dst->cls == RegClass::VGPR && dst->index <= UINT8_MAX && lane_zero &&
          !defined.contains(*dst)) {
        const uint8_t reg = static_cast<uint8_t>(dst->index);
        // The e32 move, shift and SOP1 EXEC move use the same field layout;
        // CDNA3 and CDNA4 assign a different opcode to the logical shift.
        if (exact_encoding(inst,
                           build_vop1(kVMovB32Vop1, {.src0 = OPR_SSRC_POS_INT_MIN, .vdst = reg})))
          offsets[reg] = 0;
        const uint8_t shift = wave_size == 64 ? 4 : 3;
        const uint16_t shift_op = rdna   ? rdna3::kVLshrrevB32Vop2
                                  : cdna ? cdna4::kVLshrrevB32Vop2
                                         : kVLshrrevB32Vop2;
        if (initial_x &&
            exact_encoding(inst,
                           build_vop2(shift_op, {.src0 = uint16_t(OPR_SSRC_POS_INT_MIN + shift),
                                                 .vsrc1 = 0,
                                                 .vdst = reg})))
          offsets[reg] = (2 * wave_size - 1) >> shift;
      }
    }
    defined |= effects.defs;
    if (effects.conditional_vgpr_def)
      defined.expand(*effects.conditional_vgpr_def);
    initial_x &= !writes(RegClass::VGPR, 0);
    bool changes_exec = (inst.flags() & WRITES_EXEC) || writes(RegClass::EXEC, 0) ||
                        (wave_size == 64 && writes(RegClass::EXEC, 1));
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto dst = inst.dst_operand(i)->to_register_ref();
      changes_exec |= dst && dst->cls == RegClass::EXEC;
    }
    if (changes_exec) {
      offsets.clear();
      lane_zero = exact_encoding(
          inst, build_sop1(wave_size == 64 ? kSMovB64Sop1 : kSMovB32Sop1,
                           {.ssrc0 = OPR_SSRC_POS_INT_MIN + 1, .sdst = OPR_SDST_EXEC_LO}));
    }
  }

  bool bound(const Instruction &inst, uint32_t &argument, uint32_t &extent, uint32_t target) const {
    using namespace cdna5;
    if (!lane_zero)
      return false;
    unsigned saddr, vaddr, offset;
    if (inst.amdgpu_operation() == amdgpu::Operation::GLOBAL_STORE_DWORD) {
      cdna4::FlatMachineInst store;
      if (inst.size() != sizeof(store))
        return false;
      std::memcpy(&store, inst.raw_encoding(), sizeof(store));
      // Native GLOBAL has a signed 13-bit displacement. The FLAT builder
      // leaves bit 12 clear, so the exact match admits only nonnegative offsets.
      if (!exact_encoding(
              inst, cdna4::build_flat(cdna4::kFlatStoreDwordFlat, {.offset = uint16_t(store.offset),
                                                                   .seg = 2,
                                                                   .addr = uint8_t(store.addr),
                                                                   .data = uint8_t(store.data),
                                                                   .saddr = uint8_t(store.saddr)})))
        return false;
      saddr = store.saddr;
      vaddr = store.addr;
      offset = store.offset;
    } else if (target == 1100) {
      rdna3::FlatMachineInst store;
      if (inst.size() != sizeof(store))
        return false;
      std::memcpy(&store, inst.raw_encoding(), sizeof(store));
      if (store.offset >= (1u << 12) ||
          !exact_encoding(
              inst, rdna3::build_flat(rdna3::kFlatStoreB32Flat, {.offset = uint16_t(store.offset),
                                                                 .seg = 2,
                                                                 .addr = uint8_t(store.addr),
                                                                 .data = uint8_t(store.data),
                                                                 .saddr = uint8_t(store.saddr)})))
        return false;
      saddr = store.saddr;
      vaddr = store.addr;
      offset = store.offset;
    } else {
      VglobalMachineInst store;
      if (inst.size() != sizeof(store))
        return false;
      std::memcpy(&store, inst.raw_encoding(), sizeof(store));
      if (store.ioffset >= (1u << 23) ||
          !exact_encoding(inst,
                          build_vglobal(kGlobalStoreB32Vglobal, {.saddr = uint8_t(store.saddr),
                                                                 .vsrc = uint8_t(store.vsrc),
                                                                 .vaddr = uint8_t(store.vaddr),
                                                                 .ioffset = store.ioffset})))
        return false;
      saddr = store.saddr;
      vaddr = store.vaddr;
      offset = store.ioffset;
    }
    const auto base = pointers.find(saddr), index = offsets.find(vaddr);
    if (base == pointers.end() || index == offsets.end())
      return false;
    if (extent && argument != base->second)
      return false;
    argument = base->second;
    extent = std::max(extent, offset + index->second + 4);
    return true;
  }
};

bool may_have_drained_lds_writes(std::span<const Instruction *const> prefix, IsaFamily arch) {
  const size_t ds_index = amdgpu::WaitCounterPolicy::counter_index(amdgpu::WaitCounterKind::Ds);
  bool saw_write = false;
  for (const Instruction *instruction : prefix) {
    const amdgpu::MemoryKind kind = instruction->amdgpu_memory_kind();
    if (instruction->amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Lds &&
        (kind == amdgpu::MemoryKind::Store || kind == amdgpu::MemoryKind::Atomic)) {
      saw_write = true;
    }
    if (saw_write) {
      const FailureOr<std::optional<amdgpu::WaitFields>> wait =
          amdgpu::WaitCounterPolicy::explicit_wait_fields(*instruction, arch);
      // A nonzero threshold can also complete a write. This profile does not
      // track the outstanding LDS requests at the wait.
      if (wait.failed() || (wait.value() && (*wait.value())[ds_index]))
        return true;
    }
  }
  return false;
}

bool prove_publication_registers_ready(std::span<const Instruction *const> prefix,
                                       const RegisterSet &registers, IsaFamily arch,
                                       uint8_t wave_size) {
  using amdgpu::WaitCounterPolicy;
  std::array<bool, amdgpu::kWaitCounterCount> drained = {};
  // Only original waits between a producer and the end of the prefix can
  // establish that its result is ready at the next instruction.
  for (const Instruction *instruction : prefix | std::views::reverse) {
    const FailureOr<std::optional<amdgpu::WaitFields>> wait =
        WaitCounterPolicy::explicit_wait_fields(*instruction, arch);
    if (wait.failed())
      return false;
    if (wait.value()) {
      for (size_t counter = 0; counter < drained.size(); ++counter)
        drained[counter] |= (*wait.value())[counter] == 0;
    }
    const amdgpu::MemoryKind kind = instruction->amdgpu_memory_kind();
    if (kind != amdgpu::MemoryKind::Load && kind != amdgpu::MemoryKind::Atomic)
      continue;
    InstDefUse effects(*instruction, wave_size, nullptr, UnknownVgprDefPolicy::ExpandAll);
    if (effects.conditional_vgpr_def)
      effects.defs.expand(*effects.conditional_vgpr_def);
    if (!effects.defs.intersects(registers))
      continue;
    const amdgpu::MemoryIssueInfo *issue = instruction->amdgpu_memory_issue_info();
    if (!issue ||
        !std::ranges::all_of(
            issue->counter_obligations(), [&](amdgpu::MemoryCounterObligation obligation) {
              const amdgpu::WaitCounterKind counter = amdgpu::canonical_wait_counter(
                  obligation.wait_counter_type(), amdgpu::WaitcntModel::SplitGfx12);
              return counter != amdgpu::WaitCounterKind::Count &&
                     drained[WaitCounterPolicy::counter_index(counter)];
            }))
      return false;
  }
  return true;
}

bool prove_publication_wmma_spacing(std::span<const Instruction *const> prefix,
                                    const RegisterSet &addend) {
  using namespace cdna5;
  constexpr std::array<uint32_t, 1> v_nop = build_vop1(kVNopVop1);
  // The admitted dense F16 WMMA requires four intervening VALU issue slots
  // before an overlapping VALU write on gfx1250. Credit adjacent canonical
  // V_NOPs, which cannot change the WMMA's EXEC along the way.
  constexpr size_t kRequiredVnops = 4;
  size_t following_v_nops = 0;
  for (const Instruction *instruction : prefix | std::views::reverse) {
    if (exact_encoding(*instruction, v_nop)) {
      ++following_v_nops;
      continue;
    }
    if (instruction->flags() & MATRIX_OP) {
      const InstDefUse effects(*instruction, 32, nullptr, UnknownVgprDefPolicy::ExpandAll);
      if ((effects.defs.intersects(addend) || effects.uses.intersects(addend)) &&
          (instruction->amdgpu_operation() != amdgpu::Operation::V_WMMA_F32_16X16X32_F16 ||
           following_v_nops < kRequiredVnops))
        return false;
    }
    following_v_nops = 0;
  }
  return true;
}

// Match pristine instructions within the entry block. Branches cannot enter midway,
// and no instruction between the addend definition, issuing RMW and ready wait
// can overwrite the address, EXEC, or returning destination.
Result qualify_publication(const BasicBlock &block, InputProgram &program, InputError &error) {
  using namespace cdna5;
  using Op = amdgpu::Operation;
  const auto &code = block.instructions();
  for (const Instruction &inst : code) {
    const bool cdna = publication_uses_cdna_recipe(program.target->id);
    const bool rdna = program.target->id == 1100;
    if (inst.amdgpu_operation() != (cdna ? Op::GLOBAL_ATOMIC_ADD : Op::GLOBAL_ATOMIC_ADD_U32))
      continue;
    const auto fail = [&] {
      return reject(
          error, InputErrorCode::UnsupportedSynchronization,
          "requires a qualified original device-scope add-one, readiness waits and acquire",
          inst.src_loc());
    };
    if (program.publication || !supports_publication(program.target->id, program.wave_size) ||
        block.start_offset() != program.kernel.entry_text_offset ||
        inst.size() != (cdna || rdna ? 8 : 12))
      return fail();
    std::vector<const Instruction *> sequence;
    for (const Instruction &instruction : code)
      sequence.push_back(&instruction);
    const size_t index = std::ranges::find(sequence, &inst) - sequence.begin();
    if (index < 3 || index + 2 >= sequence.size())
      return fail();
    const auto matches = [&](int distance, const auto &encoding) {
      const Instruction &instruction = *sequence[index + distance];
      return exact_encoding(instruction, encoding);
    };
    const auto release_evidence = [&](bool device_release) {
      if (device_release)
        return PublicationRelease::Device;
      // A workgroup release can drain LDS earlier in the entry block and use
      // the retained waits before the device-scope atomic.
      return may_have_drained_lds_writes(std::span(sequence).first(index), program.target->arch)
                 ? PublicationRelease::Unknown
                 : PublicationRelease::Absent;
    };
    const auto record = [&](PublicationRelease release, uint8_t address, uint8_t result,
                            bool addend_proven, bool outcomes_usable) {
      program.publication.emplace().atomic_offset = inst.src_loc();
      program.publication->version = kPublicationOutcomeProofVersion;
      program.publication->addend_proven = addend_proven;
      program.publication->outcomes_usable = outcomes_usable;
      program.publication->release = release;
      program.publication_ready_offset = sequence[index + 1]->src_loc();
      program.publication_global_offsets.push_back(inst.src_loc());
      program.publication_global_offsets.push_back(sequence[index + 2]->src_loc());
      program.publication_address = address;
      program.publication_result = result;
    };
    const auto pending_operand = [&](size_t end, uint8_t base, uint8_t offset, uint8_t addend) {
      // Earlier asynchronous writes to the observed operands could complete
      // across the literal moves or between issue and the return-ready probe.
      RegisterSet observed;
      observed.expand({RegClass::SGPR, base, 2});
      observed.expand({RegClass::VGPR, offset, 1});
      observed.expand({RegClass::VGPR, addend, 1});
      for (size_t prior = 0; prior < end; ++prior) {
        const Instruction &instruction = *sequence[prior];
        const amdgpu::MemoryKind kind = instruction.amdgpu_memory_kind();
        if (kind != amdgpu::MemoryKind::Load && kind != amdgpu::MemoryKind::Atomic)
          continue;
        InstDefUse effects(instruction, program.wave_size, nullptr,
                           UnknownVgprDefPolicy::ExpandAll);
        if (effects.conditional_vgpr_def)
          effects.defs.expand(*effects.conditional_vgpr_def);
        if (effects.defs.intersects(observed))
          return true;
      }
      return false;
    };
    if (rdna) {
      if (index < 4 || index + 3 >= sequence.size())
        return fail();
      rdna3::FlatMachineInst atomic;
      std::memcpy(&atomic, inst.raw_encoding(), sizeof(atomic));
      const uint8_t base = atomic.saddr, offset = atomic.addr, addend = atomic.data;
      const bool release = matches(-1, rdna3::build_sopp(rdna3::kSWaitcntSopp, {.simm16 = 0xfc07}));
      const PublicationRelease evidence = release_evidence(release);
      if (base % 2 || base + 1u > rdna3::OPR_SDST_SGPR_MAX || base + 1u >= program.original_sgprs ||
          offset >= program.original_vgprs || addend >= program.original_vgprs ||
          offset == addend ||
          !matches(-4, rdna3::build_vop1(rdna3::kVMovB32Vop1,
                                         {.src0 = rdna3::OPR_SSRC_POS_INT_MIN, .vdst = offset})) ||
          !matches(-3,
                   rdna3::build_vop1(rdna3::kVMovB32Vop1,
                                     {.src0 = rdna3::OPR_SSRC_POS_INT_MIN + 1, .vdst = addend})) ||
          !matches(-2,
                   rdna3::build_sopk(rdna3::kSWaitcntVscntSopk, {.sdst = rdna3::OPR_SDST_NULL})) ||
          (!release && !matches(-1, rdna3::build_sopp(rdna3::kSNopSopp))) ||
          !matches(0, rdna3::build_flat(rdna3::kFlatAtomicAddU32Flat, {.glc = 1,
                                                                       .seg = 2,
                                                                       .addr = offset,
                                                                       .data = addend,
                                                                       .saddr = base,
                                                                       .vdst = offset})) ||
          !matches(1, rdna3::build_sopp(rdna3::kSWaitcntSopp, {.simm16 = 0x03f7})) ||
          !matches(2, rdna3::build_mubuf(rdna3::kBufferGl1InvMubuf)) ||
          !matches(3, rdna3::build_mubuf(rdna3::kBufferGl0InvMubuf)) ||
          pending_operand(index - 4, base, offset, addend) ||
          evidence == PublicationRelease::Unknown)
        return fail();
      program.publication_global_offsets.push_back(sequence[index + 3]->src_loc());
      program.publication_scalar_base = true;
      record(evidence, base, offset, true, true);
      continue;
    }
    if (cdna) {
      cdna4::FlatMachineInst atomic;
      std::memcpy(&atomic, inst.raw_encoding(), sizeof(atomic));
      const uint8_t base = atomic.saddr, offset = atomic.addr, addend = atomic.data;
      if (base % 2 || base + 1u > cdna4::OPR_SDST_SGPR_MAX || base + 1u >= program.original_sgprs ||
          offset >= program.original_vgprs || addend >= program.original_vgprs ||
          offset == addend ||
          !matches(0, cdna4::build_flat(cdna4::kFlatAtomicAddFlat, {.seg = 2,
                                                                    .sc0 = 1,
                                                                    .addr = offset,
                                                                    .data = addend,
                                                                    .saddr = base,
                                                                    .vdst = offset})))
        return fail();
      const auto wb = cdna4::build_mubuf(cdna4::kBufferWbl2Mubuf, {.sc1 = 1});
      const auto inv = cdna4::build_mubuf(cdna4::kBufferInvMubuf, {.sc1 = 1});
      const auto vm_ready = cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0x0f70});
      const auto vm_lds = cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0x0070});
      const auto nop = cdna4::build_sopp(cdna4::kSNopSopp);
      const bool release = matches(-2, wb) && matches(-1, vm_lds);
      const int prefix = release ? -5 : -6;
      // The RMW overwrites its zero vector offset. Its observed address is the
      // unchanged scalar base, including when the returned counter is nonzero.
      if (index < size_t(-prefix) ||
          (!release && !(matches(-3, nop) && matches(-2, nop) && matches(-1, nop))) ||
          !matches(prefix, cdna4::build_vop1(cdna4::kVMovB32Vop1,
                                             {.src0 = OPR_SSRC_POS_INT_MIN, .vdst = offset})) ||
          !matches(prefix + 1, vm_ready) ||
          !matches(prefix + 2,
                   cdna4::build_vop1(cdna4::kVMovB32Vop1,
                                     {.src0 = OPR_SSRC_POS_INT_MIN + 1, .vdst = addend})) ||
          !matches(1, vm_ready) || !matches(2, inv))
        return fail();
      if (pending_operand(index + prefix, base, offset, addend))
        return fail();
      if (release)
        program.publication_global_offsets.push_back(sequence[index - 2]->src_loc());
      program.publication_scalar_base = true;
      record(release_evidence(release), base, offset, true, true);
      continue;
    }
    VglobalMachineInst atomic;
    std::memcpy(&atomic, inst.raw_encoding(), sizeof(atomic));
    const uint8_t address = atomic.vaddr, addend = atomic.vsrc, result = atomic.vdst;
    if (address + 1u >= program.original_vgprs || result >= program.original_vgprs ||
        addend >= program.original_vgprs || address == addend || address + 1 == addend ||
        address == result || address + 1 == result)
      return fail();
    constexpr VglobalBuilderFields cache{.saddr = OPR_SREG_NULL, .scope = 2};
    constexpr auto load = build_sopp(kSWaitLoadcntSopp);
    constexpr auto store = build_sopp(kSWaitStorecntSopp);
    constexpr auto ds = build_sopp(kSWaitDscntSopp);
    constexpr auto nop = build_sopp(kSNopSopp);
    const bool gfx1201 = program.target->id == 1201;
    int start = -3;
    bool release = false;
    if (gfx1201) {
      release = matches(-1, build_sopp(rdna4::kSWaitLoadcntDscntSopp));
      if ((!release && !matches(-1, nop)) || !matches(-2, store))
        return fail();
    } else {
      if (index < 8 || index + 4 >= sequence.size())
        return fail();
      release = matches(-5, build_vglobal(kGlobalWbVglobal, cache)) && matches(-2, ds);
      // The control replaces the writeback and drain while retaining the readiness waits.
      const bool weakened = index >= 10 && matches(-7, nop) && matches(-6, nop) &&
                            matches(-5, nop) && matches(-2, nop);
      start = release ? -8 : -10;
      if ((!release && !weakened) || !matches(start + 1, load) || !matches(start + 2, store) ||
          !matches(-4, store) || !matches(-3, load) || !matches(-1, build_sopp(kSWaitXcntSopp)) ||
          !matches(3, load) || !matches(4, ds))
        return fail();
      if (release)
        program.publication_global_offsets.push_back(sequence[index - 5]->src_loc());
    }
    if (!matches(start,
                 build_vop1(kVMovB32Vop1, {.src0 = OPR_SSRC_POS_INT_MIN + 1, .vdst = addend})) ||
        !matches(0, build_vglobal(kGlobalAtomicAddU32Vglobal, {.saddr = OPR_SREG_NULL,
                                                               .vdst = result,
                                                               .scope = 2,
                                                               .th = amdgpu::GFX12_TH_ATOMIC_RETURN,
                                                               .vsrc = addend,
                                                               .vaddr = address})) ||
        !matches(1, load) || !matches(2, build_vglobal(kGlobalInvVglobal, cache)))
      return fail();
    const IsaFamily arch = program.target->arch;
    const std::span<const Instruction *const> addend_prefix =
        std::span(sequence).first(index - static_cast<size_t>(-start));
    RegisterSet addend_registers;
    addend_registers.expand({RegClass::VGPR, addend, 1});
    const bool addend_proven = prove_publication_registers_ready(addend_prefix, addend_registers,
                                                                 arch, program.wave_size) &&
                               (arch != IsaFamily::Cdna5 ||
                                prove_publication_wmma_spacing(addend_prefix, addend_registers));
    if (gfx1201 && !addend_proven)
      return reject(error, InputErrorCode::UnsupportedSynchronization,
                    "cannot prove publication addend is one before the atomic", inst.src_loc());
    // The probe can itself drain DS before copying the address and return.
    // Establish that earlier writers have completed by the original RMW.
    const std::span<const Instruction *const> atomic_prefix = std::span(sequence).first(index);
    RegisterSet outcome_registers;
    outcome_registers.expand({RegClass::VGPR, address, 2});
    outcome_registers.expand({RegClass::VGPR, result, 1});
    const bool outcomes_usable = prove_publication_registers_ready(atomic_prefix, outcome_registers,
                                                                   arch, program.wave_size);
    if (gfx1201 && !outcomes_usable)
      return reject(
          error, InputErrorCode::UnsupportedSynchronization,
          "cannot prove publication address and return registers are ready before the atomic",
          inst.src_loc());
    record(release_evidence(release), address, result, addend_proven, outcomes_usable);
  }
  return Result::success();
}

Result collect_original_code(const std::vector<std::unique_ptr<BasicBlock>> &blocks,
                             const AmdGpuCodeObject &object, InputProgram &program,
                             RegisterSet &used, LocalHelper &call, const InputLimits &limits,
                             InputError &error, bool qualified_pc_flow) {
  if (program.scope == ScopeKind::ExecutionTrace) {
    return collect_trace_code(blocks, program, used, limits, error, qualified_pc_flow);
  }
  std::vector<BasicBlock *> scope;
  for (const auto &block : blocks)
    scope.push_back(block.get());
  FailureOr<LocalHelper> helper = qualify_local_helper(object, scope, program.wave_size, error);
  if (helper.failed())
    return Result::failure();
  call = std::move(helper.value());
  program.has_local_helper = call.caller != nullptr;
  const auto ordered = qualify_lds_race_cfg(blocks, call, error);
  if (ordered.failed()) {
    return Result::failure();
  }
  std::unordered_map<const BasicBlock *, const Instruction *> latest_observation;
  latest_observation.reserve(ordered.value().size());
  for (const BasicBlock *block : ordered.value()) {
    latest_observation.emplace(block, nullptr);
  }
  const auto root =
      std::ranges::find(scope, program.kernel.entry_text_offset, &BasicBlock::start_offset);
  if (root == scope.end())
    return reject(error, InputErrorCode::UnsupportedFlow,
                  "selected entry is absent from original CFG");
  const std::array<const BasicBlock *, 1> entries{*root};
  const ExecMaskAnalysis exec(scope, program.wave_size, call.edges, entries);
  std::unordered_map<const BasicBlock *, FlatPointers> outgoing;
  size_t instruction_count = 0;
  for (const BasicBlock *block : ordered.value()) {
    if (block->has_implicit_terminator() ||
        (block->successor_issue() != BasicBlock::SuccessorIssue::None &&
         !(block == call.callee &&
           block->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow)) ||
        (!block->call_edges().empty() && block != call.caller)) {
      return reject(error, InputErrorCode::UnsupportedFlow, "original control flow is not closed",
                    block->start_offset());
    }
    if (qualify_terminal_exit(*block, program, error).failed() ||
        qualify_publication(*block, program, error).failed())
      return Result::failure();
    BlockUniformBytes uniform; // No definitions flow across a branch, call, or backedge.
    FlatPointers aperture;
    if (block->start_offset() == program.kernel.entry_text_offset &&
        block->predecessors().empty()) {
      // validate_entry_abi admits the kernarg pointer as the only enabled user pointer.
      // The high dword of its global address cannot be a shared aperture.
      const RegisterRef kernarg_high{RegClass::SGPR, 1, 1};
      aperture.non_group.active.expand(kernarg_high);
      aperture.non_group.all_lanes.expand(kernarg_high);
    }
    bool first = true;
    for (const BasicBlock *predecessor : call.predecessors(*block)) {
      // A deferred backedge cannot inherit first-iteration proofs.
      const auto it = outgoing.find(predecessor);
      if (it == outgoing.end()) {
        aperture = {};
        break;
      }
      if (first)
        aperture = it->second;
      else
        aperture.intersect(it->second);
      first = false;
    }
    const Instruction *latest = latest_observation.at(block);
    const Instruction *last_non_nop = nullptr;
    std::vector<size_t> pending_transfers;
    // Only same-block, single-dword definitions establish that the ordinary
    // TENSORcnt is the guest's completion mode. Every other definition kills proof.
    RegisterSet tensor_counter_completion;
    RegisterSet tensor_local_load;
    for (const Instruction &instruction : block->instructions()) {
      if (instruction_count++ >= limits.instructions) {
        return reject(error, InputErrorCode::ResourceLimit, "instruction analysis budget exceeded");
      }
      const uint64_t offset = instruction.src_loc();
      if ((instruction.flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) != 0 &&
          !call.is_transfer(instruction)) {
        return reject(error, InputErrorCode::UnsupportedFlow, "indirect transfer is outside MVP",
                      offset);
      }
      const size_t previous_accesses = program.accesses.size();
      const FlatSitePolicy flat{
          aperture.shared.active,   aperture.non_group.active,
          aperture.selected.active, program.flat_policy,
          program.flat_exclusions,  &instruction == call.terminal_access ? call.api : std::nullopt};
      const bool qualified_global = std::ranges::find(program.publication_global_offsets, offset) !=
                                    program.publication_global_offsets.end();
      if (!qualified_global && !call.is_transfer(instruction) &&
          !deallocates_vgprs(instruction, program.target->arch) &&
          classify_lds_race_instruction(instruction, program.target->arch, program.original_vgprs,
                                        program.accesses, error, &flat, program.original_sgprs)
              .failed()) {
        return Result::failure();
      }
      // Replay orders LDS sites by PC and counts preceding barrier completions
      // to derive each site's phase. Follow both across the call and return.
      const amdgpu::Operation operation = instruction.amdgpu_operation();
      const bool direct = program.accesses.size() != previous_accesses &&
                          program.accesses.back().origin == AccessOrigin::DirectToLds;
      if (direct) {
        // These CDNA targets require a wait state between the M0 write and LDS DMA.
        // A gap after the last non-NOP in this same block consists only of
        // scalar NOPs. A branch into the gap starts a new block and loses proof.
        static_assert(static_cast<unsigned>(cdna3::OPR_SDST_M0) ==
                      static_cast<unsigned>(cdna4::OPR_SDST_M0));
        NativeLdsAccess &site = program.accesses.back();
        if (!last_non_nop || last_non_nop->src_loc() + last_non_nop->size() == offset ||
            last_non_nop->amdgpu_operation() != amdgpu::Operation::S_MOV_B32 ||
            last_non_nop->num_dst_operands() != 1 ||
            last_non_nop->dst_operand(0)->encoding_value() != cdna4::OPR_SDST_M0 ||
            !last_non_nop->src_operand(0)->const_value())
          return reject(
              error, InputErrorCode::UnsupportedAccess,
              "direct-to-LDS requires a same-block constant M0 write followed by a scalar NOP",
              offset);
        const uint32_t m0_mask = program.target->arch == IsaFamily::Cdna3 ? 0xffffu : 0x3ffffu;
        const uint32_t base = *last_non_nop->src_operand(0)->const_value() & m0_mask;
        if (base % site.width || base + program.wave_size * site.width >
                                     program.kernel.descriptor.group_segment_fixed_size)
          return reject(error, InputErrorCode::UnsupportedAccess,
                        "direct-to-LDS wave range exceeds aligned fixed LDS allocation", offset);
        for (const size_t other : pending_transfers) {
          const NativeLdsAccess &pending = program.accesses[other];
          const uint32_t start = pending.immediate_bytes;
          if (base < start + program.wave_size * pending.width &&
              start < base + program.wave_size * site.width)
            return reject(error, InputErrorCode::UnsupportedSynchronization,
                          "overlapping direct-to-LDS issues require an intervening vmcnt(0)",
                          offset);
        }
        site.immediate_bytes = base;
      }
      const bool async = program.accesses.size() != previous_accesses &&
                         is_async_transfer(program.accesses.back().origin);
      const bool tensor = program.accesses.size() != previous_accesses &&
                          is_tensor_transfer(program.accesses.back().origin);
      if (tensor) {
        const NativeLdsAccess &access = program.accesses.back();
        const RegisterRef control{RegClass::SGPR, access.tensor_d1};
        if (!tensor_counter_completion.contains(control))
          return reject(error, InputErrorCode::UnsupportedSynchronization,
                        "tensor descriptor may request atomic-barrier completion", offset);
        if (access.origin == AccessOrigin::TensorToLds && !tensor_local_load.contains(control))
          return reject(error, InputErrorCode::UnsupportedSynchronization,
                        "tensor load descriptor may request workgroup multicast", offset);
      }
      if ((async || tensor) && !pending_transfers.empty())
        return reject(
            error, InputErrorCode::UnsupportedSynchronization,
            "LDS transfers require an intervening zero counter wait between dynamic endpoints",
            offset);
      if (direct || async || tensor)
        pending_transfers.push_back(previous_accesses);
      if (!pending_transfers.empty()) {
        if ((!direct && !async && !tensor && instruction.is_memory_op()) ||
            instruction.is_barrier() || call.is_transfer(instruction))
          return reject(error, InputErrorCode::UnsupportedSynchronization,
                        "LDS transfer requires its original zero counter wait before other memory "
                        "or synchronization",
                        offset);
        if (instruction.size() == 4 &&
            is_transfer_drain(program.target->arch, instruction.raw_encoding()[0],
                              program.accesses[pending_transfers.front()].origin)) {
          for (const size_t site : pending_transfers)
            program.accesses[site].original_completion_wait = offset;
          pending_transfers.clear();
        }
      }
      if (operation != amdgpu::Operation::S_NOP)
        last_non_nop = &instruction;
      const bool caller_barrier = call.caller && (operation == amdgpu::Operation::S_BARRIER ||
                                                  operation == amdgpu::Operation::S_BARRIER_WAIT);
      if (program.accesses.size() != previous_accesses || caller_barrier) {
        if (latest && offset <= latest->src_loc()) {
          if (caller_barrier || latest->is_barrier())
            return reject(
                error, InputErrorCode::UnsupportedFlow,
                "observed LDS accesses and barrier completions must follow source PC order",
                offset);
          return reject(error, InputErrorCode::UnsupportedFlow,
                        "MVP requires increasing LDS access order along every CFG path", offset);
        }
        latest = &instruction;
      }
      const InstDefUse effects(instruction, program.wave_size);
      tensor_counter_completion -= effects.defs;
      tensor_local_load -= effects.defs;
      if ((operation == amdgpu::Operation::S_MOV_B32 ||
           operation == amdgpu::Operation::S_AND_B32) &&
          instruction.num_dst_operands() > 0) {
        const std::optional<RegisterRef> dst = instruction.dst_operand(0)->to_register_ref();
        if (dst && dst->cls == RegClass::SGPR && dst->width == 1)
          for (int i = 0; i < instruction.num_src_operands(); ++i) {
            const std::optional<uint64_t> literal = instruction.src_operand(i)->const_value();
            // D1[0] bits 15:0 are the multicast workgroup mask; bit 18
            // redirects completion to an LDS atomic barrier.
            if (literal && (*literal & (1u << 18)) == 0)
              tensor_counter_completion.expand(*dst);
            if (literal && (*literal & 0xffffu) == 0)
              tensor_local_load.expand(*dst);
          }
      }
      if (program.accesses.size() != previous_accesses)
        program.accesses.back().uniform_store_proof =
            uniform.store_proof(instruction, program.accesses.back());
      uniform.transfer(instruction, effects);
      aperture.transfer(instruction, effects, exec.before(instruction));
      used |= effects.uses;
      used |= effects.defs;
      const std::optional<int64_t> branch = instruction.branch_offset_bytes();
      if (branch) {
        const int64_t destination = static_cast<int64_t>(offset) + instruction.size() + *branch;
        if (destination < 0 || static_cast<uint64_t>(destination) >= program.text_bytes) {
          return reject(error, InputErrorCode::UnsupportedFlow, "branch leaves original text",
                        offset);
        }
      }
      if ((instruction.flags() & PROGRAM_TERMINATOR) != 0) {
        program.exit_offsets.push_back(offset);
      }
    }
    if (!pending_transfers.empty())
      return reject(error, InputErrorCode::UnsupportedSynchronization,
                    "LDS transfer requires its original zero counter wait in the issuing block",
                    program.accesses[pending_transfers.front()].original_offset);
    outgoing.emplace(block, std::move(aperture));
    for (const BasicBlock *successor : call.successors(*block)) {
      // The deferred self-edge starts another repeated epoch if the later
      // barrier gate qualifies it; propagate this epoch's maximum only to exits.
      if (successor == block) {
        continue;
      }
      const Instruction *&incoming = latest_observation.at(successor);
      if (latest && (!incoming || latest->src_loc() > incoming->src_loc())) {
        incoming = latest;
      }
    }
  }
  std::ranges::sort(program.flat_exclusions, {}, &FlatExclusion::original_offset);
  if (program.accesses.empty()) {
    return reject(error, InputErrorCode::UnsupportedAccess,
                  program.flat_exclusions.empty()
                      ? "selected entry has no native LDS sites"
                      : "selected entry has no observed LDS sites after FLAT policy exclusions");
  }
  std::ranges::sort(program.exit_offsets);
  std::ranges::sort(program.accesses, {}, &NativeLdsAccess::original_offset);
  for (size_t index = 0; index < program.accesses.size(); ++index) {
    program.accesses[index].site = static_cast<uint32_t>(index);
  }
  return Result::success();
}

Result validate_original_registers(const RegisterSet &used, uint32_t declared_vgprs,
                                   const InputProgram &program, InputError &error) {
  bool invalid_register = false;
  used.for_each_ordinary([&](RegisterRef reg) {
    if ((reg.cls == RegClass::SGPR && reg.index >= program.original_sgprs) ||
        (reg.cls == RegClass::VGPR && reg.index >= declared_vgprs) ||
        reg.cls == RegClass::ACC_VGPR) {
      invalid_register = true;
    }
  });
  if (invalid_register) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "original operands exceed declared registers");
  }
  return Result::success();
}

} // namespace

FailureOr<InputImage> InputImage::parse(std::span<const uint8_t> image, const TargetProfile &target,
                                        InputError &error, const InputLimits &limits) {
  error = {};
  if (image.size() > limits.image_bytes) {
    return reject(error, InputErrorCode::ResourceLimit, "code object exceeds image budget");
  }

  // Validate concrete identity before interpreting target-dependent bytes.
  // A caller may supply a temporary aggregate or a non-static name view.
  // Validate all identity fields and retain the canonical table entry, never
  // the caller's storage. This is profile validation, not string resolution.
  const TargetProfile *profile = target_profile(target.name);
  if (profile == nullptr || *profile != target) {
    return reject(error, InputErrorCode::UnsupportedTarget,
                  "unsupported or inconsistent native LDS target profile");
  }
  if (validate_image_header(image, *profile, error).failed()) {
    return Result::failure();
  }

  // Establish the original binary/entry/metadata bounds before CFG decoding.
  AmdGpuCodeObject object(image.data(), image.size());
  if (!object.is_valid() || object.text_sections().size() != 1 ||
      object.allocated_executable_sections().size() != 1) {
    return reject(error, InputErrorCode::InvalidImage,
                  "expected one valid executable .text section");
  }
  const Section &text = *object.text_sections().front();
  if (text.size() > limits.text_bytes) {
    return reject(error, InputErrorCode::ResourceLimit, "text exceeds analysis budget");
  }
  std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
  const CodeObjectPatcher patcher(object);
  const bool unsupported_relocation = patcher.has_relocations_within_text() ||
                                      patcher.has_unsupported_relocation_to_text() ||
                                      patcher.has_malformed_rocr_relocation_section() ||
                                      patcher.has_rocr_rejected_none_relocation();
  return InputImage(std::move(object), *profile, limits, std::move(kernels),
                    unsupported_relocation);
}

std::span<const uint8_t> InputImage::bytes() const {
  return {reinterpret_cast<const uint8_t *>(object_.image_data()), object_.image_size()};
}

FailureOr<InputProgram> InputImage::analyze_entry(std::string_view entry, InputError &error,
                                                  FlatPolicy flat_policy, bool allow_siblings,
                                                  ScopeKind requested_scope) const {
  error = {};
  const IsaFamily arch = target_.arch;
  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetBinding *binding = registry.find_target_by_code_object_id(target_.name);
  const IsaTargetDescriptor *provider = registry.find(target_.public_id);
  if (!registry.ok() || binding == nullptr || provider == nullptr ||
      binding->elf_machine != target_.elf_machine || provider->family != arch) {
    return reject(error, InputErrorCode::UnsupportedTarget, "selected ISA provider is unavailable");
  }
  const Section &text = *object_.text_sections().front();
  const std::vector<KernelDescriptorInfo>::const_iterator selected =
      std::ranges::find(kernels_, entry, &KernelDescriptorInfo::kernel_name);
  if (selected == kernels_.end()) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "requested kernel entry '" + std::string(entry) + "' was not found");
  }
  if (!allow_siblings && kernels_.size() != 1) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "ConSan requires a single-kernel code object; found " +
                      std::to_string(kernels_.size()) + " kernels");
  }
  const KernelDescriptorInfo &kernel = *selected;
  if (requested_scope != ScopeKind::NativeLdsNoSynchronization &&
      requested_scope != ScopeKind::ExecutionTrace) {
    return reject(error, InputErrorCode::UnsupportedEntry, "unknown preparation profile");
  }
  if (requested_scope == ScopeKind::ExecutionTrace && flat_policy != FlatPolicy::Likely) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "FLAT policy applies only to LDS preparation");
  }
  if (requested_scope == ScopeKind::ExecutionTrace &&
      (!supports_execution_trace(target_, kernel_wavefront_size(arch, kernel.descriptor)) ||
       RJ_AMDHSA_BITS_GET(kernel.descriptor.compute_pgm_rsrc2,
                          kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X) == 0)) {
    return reject(
        error, InputErrorCode::UnsupportedEntry,
        "execution trace requires a qualified target/wave and original workgroup-X input");
  }
  if (validate_entry_abi(kernel.descriptor, target_, requested_scope, bytes()[EI_ABIVERSION], error)
          .failed()) {
    return Result::failure();
  }
  InputProgram program;
  program.flat_policy = flat_policy;
  program.kernel = kernel;
  program.target = &target_;
  program.scope = requested_scope;
  program.wave_size = kernel_wavefront_size(arch, kernel.descriptor);
  if (requested_scope == ScopeKind::NativeLdsNoSynchronization &&
      qualify_lds_race_entry(program, error).failed()) {
    return Result::failure();
  }
  if (text.vaddr() > std::numeric_limits<uint64_t>::max() - kernel.entry_text_offset ||
      ((text.vaddr() + kernel.entry_text_offset) % kKernelEntryAlignment) != 0) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "hardware entry is not 256-byte aligned");
  }
  if (unsupported_relocation_) {
    return reject(error, InputErrorCode::UnsupportedFlow, "unsupported code relocation");
  }
  std::string metadata_error;
  const FailureOr<MetadataResources> metadata = inspect_metadata(bytes(), kernel, &metadata_error);
  if (metadata.failed()) {
    return reject(error, InputErrorCode::UnsupportedEntry, metadata_error);
  }
  if (metadata.value().kernarg_bytes == 0) {
    return reject(error, InputErrorCode::UnsupportedEntry, "entry requires nonempty kernargs");
  }
  if (kernarg_preload_length(kernel.descriptor) != 0) {
    if (!plan_dbi_kernarg_preload(kernel.descriptor, arch, metadata.value().kernarg_bytes,
                                  &metadata_error))
      return reject(error, InputErrorCode::UnsupportedEntry, metadata_error);
  }
  if (metadata.value().uses_dynamic_stack) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "selected entry requires a statically bounded private frame");
  }
  if (metadata.value().required_workgroup_size[1] > 1 ||
      metadata.value().required_workgroup_size[2] > 1) {
    return reject(error, InputErrorCode::UnsupportedEntry,
                  "selected entry requires a 1D workgroup shape");
  }
  program.code_object_abi = metadata.value().code_object_abi;
  program.original_kernarg_bytes = metadata.value().kernarg_bytes;
  program.original_sgprs = metadata.value().sgprs;
  program.maximum_workgroup_size = metadata.value().maximum_workgroup_size;
  program.kernarg_alignment = metadata.value().kernarg_alignment;
  program.required_workgroup_size = metadata.value().required_workgroup_size;
  program.original_vgprs =
      (RJ_AMDHSA_BITS_GET(kernel.descriptor.compute_pgm_rsrc1,
                          kd::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT) +
       1) *
      descriptor_vgpr_granularity_for_wavefront(arch, program.wave_size);
  program.text_file_offset = text.sectionOffset();
  program.text_bytes = text.size();

  // Decoders/blocks stay alive through classification and register-use planning;
  // the returned entry analysis retains only offsets and operations.
  std::unique_ptr<Decoder> decoder = Decoder::create(registry, target_.public_id);
  if (decoder == nullptr) {
    return reject(error, InputErrorCode::DecodeFailure, "concrete target decoder is unavailable");
  }
  const std::array<uint64_t, 1> entries = {kernel.entry_text_offset};
  std::string decode_message;
  const auto sink = [&decode_message](std::string_view message) { decode_message = message; };
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks = BasicBlock::build_reachable(
      object_, *decoder, arch, entries, util::DiagnosticEmitter{util::DiagnosticSink{sink}}, {}, {},
      {}, target_.public_id);
  if (blocks.failed()) {
    return reject(error, InputErrorCode::DecodeFailure, "invalid original CFG: " + decode_message);
  }
  if (kernels_.size() > 1) {
    for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
      if (requested_scope != ScopeKind::ExecutionTrace && !block->call_edges().empty()) {
        return reject(error, InputErrorCode::UnsupportedFlow,
                      "LDS helper calls require a single-kernel code object",
                      block->start_offset());
      }
      for (const Instruction &instruction : block->instructions()) {
        for (const KernelDescriptorInfo &sibling : kernels_) {
          if (sibling.descriptor_file_offset != kernel.descriptor_file_offset &&
              instruction.src_loc() == sibling.entry_text_offset) {
            return reject(error, InputErrorCode::UnsupportedFlow,
                          "selected control flow enters another kernel", instruction.src_loc());
          }
        }
      }
    }
  }
  bool qualified_pc_flow = false;
  if (requested_scope == ScopeKind::ExecutionTrace &&
      std::ranges::any_of(blocks.value(), [](const std::unique_ptr<BasicBlock> &block) {
        return std::ranges::any_of(block->instructions(), [](const Instruction &inst) {
          return (inst.flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) != 0;
        });
      })) {
    std::vector<BasicBlock *> original_scope;
    for (const std::unique_ptr<BasicBlock> &block : blocks.value())
      original_scope.push_back(block.get());
    std::vector<uint64_t> hardware_entries;
    for (const KernelDescriptorInfo &descriptor : kernels_)
      hardware_entries.push_back(descriptor.entry_text_offset);
    const std::vector<BasicBlock *>::const_iterator original_entry =
        std::ranges::find(original_scope, kernel.entry_text_offset, &BasicBlock::start_offset);
    if (original_entry == original_scope.end())
      return reject(error, InputErrorCode::UnsupportedFlow, "original entry has no decoded block");
    util::StringDiagnostic flow_error;
    if (qualify_closed_kernel_pc_flow(original_scope, **original_entry, hardware_entries,
                                      target_.public_id, flow_error.emitter())
            .failed())
      return reject(error, InputErrorCode::UnsupportedFlow,
                    "execution tracing does not admit guest code-address introspection or "
                    "unclosed computed control flow: " +
                        flow_error.message());
    qualified_pc_flow = true;
  }
  RegisterSet used;
  LocalHelper call;
  if (collect_original_code(blocks.value(), object_, program, used, call, limits_, error,
                            qualified_pc_flow)
          .failed() ||
      validate_original_registers(used, metadata.value().vgprs, program, error).failed()) {
    return Result::failure();
  }
  if (requested_scope != ScopeKind::ExecutionTrace) {
    std::vector<BasicBlock *> scope;
    for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
      scope.push_back(block.get());
    }
    if (qualify_lds_race_barrier(program, scope, call, error).failed()) {
      return Result::failure();
    }
  }
  if (program.publication) {
    if (!admits_publication_workgroup(program.maximum_workgroup_size,
                                      program.required_workgroup_size, program.wave_size))
      return reject(error, InputErrorCode::UnsupportedEntry,
                    "device publication requires metadata permitting a " +
                        std::to_string(publication_workgroup_shape(program.wave_size)[0]) +
                        "x1x1 workgroup");
    if (kernels_.size() != 1 || program.has_local_helper || program.repeated ||
        !program.barriers.empty() || !program.flat_exclusions.empty() ||
        std::ranges::any_of(program.accesses,
                            [](const auto &site) { return site.origin != AccessOrigin::Native; }))
      return reject(error, InputErrorCode::UnsupportedSynchronization,
                    "device publication needs one acyclic entry");
    std::vector<const BasicBlock *> ordered;
    for (const auto &block : blocks.value())
      ordered.push_back(block.get());
    std::ranges::sort(ordered, {}, &BasicBlock::start_offset);
    std::map<const BasicBlock *, PublicationStoreState> outgoing;
    bool bounded = true;
    uint32_t argument = 0, extent = 0;
    for (const BasicBlock *block : ordered) {
      PublicationStoreState state;
      if (block->start_offset() == program.kernel.entry_text_offset) {
        state.kernarg = true;
        state.initial_x = true;
      } else if (block->predecessors().size() == 1) {
        const auto prior = outgoing.find(block->predecessors().front());
        if (prior != outgoing.end())
          state = prior->second;
      }
      for (const auto *successor : block->successors())
        if (successor->start_offset() <= block->start_offset())
          return reject(error, InputErrorCode::UnsupportedFlow,
                        "publication needs forward local order");
      for (const Instruction &instruction : block->instructions()) {
        const bool scalar_store =
            instruction.amdgpu_operation() == (publication_uses_cdna_recipe(program.target->id)
                                                   ? amdgpu::Operation::GLOBAL_STORE_DWORD
                                                   : amdgpu::Operation::GLOBAL_STORE_B32);
        if (scalar_store)
          bounded &= state.bound(instruction, argument, extent, program.target->id);
        state.advance(instruction, program.wave_size, *program.target);
        const auto kind = instruction.amdgpu_memory_kind();
        if (kind != amdgpu::MemoryKind::Store && kind != amdgpu::MemoryKind::Atomic)
          continue;
        if (instruction.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Lds ||
            instruction.src_loc() == program.publication->atomic_offset)
          continue;
        if (!scalar_store)
          return reject(error, InputErrorCode::UnsupportedSynchronization,
                        "unknown possible token modifier", instruction.src_loc());
        program.publication->possible_stores.push_back(instruction.src_loc());
      }
      outgoing.emplace(block, std::move(state));
    }
    if (bounded && extent &&
        util::is_range_in_bounds(argument, 8, program.original_kernarg_bytes)) {
      program.publication->store_base_argument = argument;
      program.publication->store_extent = extent;
    }
    std::ranges::sort(program.publication->possible_stores);
  }
  return program;
}

Result InputImage::qualify_entry(std::string_view entry, InputError &error, FlatPolicy flat_policy,
                                 ScopeKind scope) const {
  return analyze_entry(entry, error, flat_policy, /*allow_siblings=*/true, scope).failed()
             ? Result::failure()
             : Result::success();
}

FailureOr<InputProgram> InputImage::build_entry_program(std::string_view entry, InputError &error,
                                                        FlatPolicy flat_policy, bool allow_siblings,
                                                        ScopeKind scope) const {
  FailureOr<InputProgram> program = analyze_entry(entry, error, flat_policy, allow_siblings, scope);
  if (program.failed()) {
    return Result::failure();
  }
  const std::span<const uint8_t> image = bytes();
  program.value().identity = {.sha256 = digest(image), .bytes = image.size()};
  program.value().image.assign(image.begin(), image.end());
  return program;
}

FailureOr<std::optional<NoProbesNeededProof>>
InputImage::inspect_no_lds_memory(EntryKey entry, InputError &error) const {
  error = {};
  const Section &text = *object_.text_sections().front();
  const std::vector<KernelDescriptorInfo>::const_iterator selected =
      std::ranges::find(kernels_, entry, &KernelDescriptorInfo::descriptor_file_offset);
  if (selected == kernels_.end())
    return reject(error, InputErrorCode::InvalidImage, "LDS applicability entry is absent");
  if (unsupported_relocation_)
    return std::optional<NoProbesNeededProof>{};
  const IsaTargetRegistry &registry = default_isa_target_registry();
  std::unique_ptr<Decoder> decoder = Decoder::create(registry, target_.public_id);
  if (decoder == nullptr)
    return reject(error, InputErrorCode::DecodeFailure, "concrete target decoder is unavailable");
  const std::array<uint64_t, 1> entries = {selected->entry_text_offset};
  util::StringDiagnostic diagnostic;
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
      BasicBlock::build_reachable(object_, *decoder, target_.arch, entries, diagnostic.emitter());
  if (blocks.failed() || blocks.value().empty())
    return reject(error, InputErrorCode::DecodeFailure,
                  "invalid original CFG for LDS applicability: " + diagnostic.message());
  std::vector<const BasicBlock *> ordered;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value())
    ordered.push_back(block.get());
  std::ranges::sort(ordered, {}, &BasicBlock::start_offset);
  NoProbesNeededProof proof;
  util::Sha256 hash;
  hash.update("consan-no-lds-code-v1");
  uint64_t previous_end = 0;
  for (const BasicBlock *block : ordered) {
    if (block->has_implicit_terminator() ||
        block->successor_issue() != BasicBlock::SuccessorIssue::None ||
        !block->call_edges().empty())
      return std::optional<NoProbesNeededProof>{};
    if (block->start_offset() < previous_end || block->end_offset() > text.size())
      return reject(error, InputErrorCode::InvalidImage,
                    "overlapping or unbounded LDS applicability code ranges");
    previous_end = block->end_offset();
    for (const Instruction &instruction : block->instructions()) {
      if (++proof.instruction_count > limits_.instructions)
        return reject(error, InputErrorCode::ResourceLimit, "instruction analysis budget exceeded");
      for (const KernelDescriptorInfo &sibling : kernels_)
        if (sibling.descriptor_file_offset != entry &&
            instruction.src_loc() == sibling.entry_text_offset)
          return std::optional<NoProbesNeededProof>{};
      // Some system transfers carry only WRITES_PC and are not CFG edges.
      if ((instruction.flags() & WRITES_PC) != 0 && !is_program_path_terminator(instruction) &&
          !instruction.branch_offset_bytes())
        return std::optional<NoProbesNeededProof>{};
      if (instruction.amdgpu_operation() == amdgpu::Operation::Unknown ||
          (instruction.flags() & (INDIRECT_BRANCH | INDIRECT_CALL | INVALID_VOPD_OPERANDS |
                                  INVALID_IU_MODIFIERS | INVALID_MFMA_BROADCAST)) != 0 ||
          instruction.transfers_to_lds() || instruction.transfers_from_lds())
        return std::optional<NoProbesNeededProof>{};
      switch (instruction.amdgpu_memory_addressing()) {
      case amdgpu::MemoryAddressing::Flat:
      case amdgpu::MemoryAddressing::Lds:
      case amdgpu::MemoryAddressing::Gds:
      case amdgpu::MemoryAddressing::DirectLds:
      case amdgpu::MemoryAddressing::Tensor:
      case amdgpu::MemoryAddressing::Cluster:
        return std::optional<NoProbesNeededProof>{};
      case amdgpu::MemoryAddressing::None:
        if (instruction.is_memory_op() ||
            instruction.amdgpu_memory_kind() != amdgpu::MemoryKind::None)
          return std::optional<NoProbesNeededProof>{};
        break;
      case amdgpu::MemoryAddressing::Scalar:
      case amdgpu::MemoryAddressing::Global:
      case amdgpu::MemoryAddressing::Scratch:
      case amdgpu::MemoryAddressing::Buffer:
      case amdgpu::MemoryAddressing::TypedBuffer:
      case amdgpu::MemoryAddressing::Image:
        break;
      }
    }
    const uint64_t bytes = block->end_offset() - block->start_offset();
    std::array<uint8_t, 16> range{};
    wire::write_u64(range, 0, block->start_offset());
    wire::write_u64(range, 8, bytes);
    hash.update(range.data(), range.size());
    hash.update(text.data() + block->start_offset(), bytes);
    proof.code_bytes += bytes;
  }
  if (proof.instruction_count == 0 || proof.code_bytes == 0)
    return reject(error, InputErrorCode::DecodeFailure, "empty LDS applicability code");
  proof.code_sha256 = hash.finish();
  return std::optional<NoProbesNeededProof>{proof};
}

FailureOr<std::optional<NoProbesNeededProof>>
inspect_no_lds_memory(std::span<const uint8_t> image, const TargetProfile &target, EntryKey entry,
                      InputError &error, const InputLimits &limits) {
  const FailureOr<InputImage> input = InputImage::parse(image, target, error, limits);
  if (input.failed()) {
    return Result::failure();
  }
  return input.value().inspect_no_lds_memory(entry, error);
}

FailureOr<InputProgram> build_input_program(std::span<const uint8_t> image,
                                            const TargetProfile &target, std::string_view entry,
                                            InputError &error, const InputLimits &limits,
                                            FlatPolicy flat_policy) {
  const FailureOr<InputImage> input = InputImage::parse(image, target, error, limits);
  if (input.failed()) {
    return Result::failure();
  }
  return input.value().build_entry_program(entry, error, flat_policy, /*allow_siblings=*/false,
                                           ScopeKind::NativeLdsNoSynchronization);
}

FailureOr<InputProgram> build_image_entry_program(std::span<const uint8_t> image,
                                                  const TargetProfile &target,
                                                  std::string_view entry, InputError &error,
                                                  const InputLimits &limits, FlatPolicy flat_policy,
                                                  ScopeKind scope) {
  const FailureOr<InputImage> input = InputImage::parse(image, target, error, limits);
  if (input.failed()) {
    return Result::failure();
  }
  return input.value().build_entry_program(entry, error, flat_policy, /*allow_siblings=*/true,
                                           scope);
}

} // namespace rocjitsu::consan
