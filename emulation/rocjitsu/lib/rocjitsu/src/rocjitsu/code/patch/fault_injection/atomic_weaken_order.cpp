// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/atomic_weaken_order.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/analysis/instruction_boundaries.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/kernel_scope.h"
#include "rocjitsu/code/patch/fault_injection/atomic_source.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/code/relocation_function_table.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocjitsu {

struct AtomicOrderRecord {
  fault_mutation_detail::AtomicSourceRecord physical;
  std::vector<AtomicOrderSite> sites;
  std::map<uint64_t, std::vector<uint8_t>> member_bytes;
};

namespace {

constexpr uint64_t kMaximumAcquireBookkeepingBytes = 64;
constexpr uint64_t kMaximumPollingLoopPrefixBytes = 128;

enum class AtomicOrderProfileKind {
  Rdna4Gfx1201,
  Cdna5Gfx1250,
  Cdna34,
  Rdna3Gfx1100,
};

struct AtomicOrderProfile {
  rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID;
  IsaFamily arch = IsaFamily::Invalid;
  AtomicOrderProfileKind kind = AtomicOrderProfileKind::Rdna4Gfx1201;
  bool allow_wave32 = false;
  bool allow_wave64 = false;
  bool allow_buffer_atomic = false;
};

constexpr std::array<AtomicOrderProfile, 5> kAtomicOrderProfiles = {{
    {.target = ROCJITSU_CODE_TARGET_GFX1201,
     .arch = IsaFamily::Rdna4,
     .kind = AtomicOrderProfileKind::Rdna4Gfx1201,
     .allow_wave32 = true,
     .allow_wave64 = true,
     .allow_buffer_atomic = true},
    {.target = ROCJITSU_CODE_TARGET_GFX1250,
     .arch = IsaFamily::Cdna5,
     .kind = AtomicOrderProfileKind::Cdna5Gfx1250,
     .allow_wave32 = true,
     .allow_wave64 = false,
     .allow_buffer_atomic = true},
    {.target = ROCJITSU_CODE_TARGET_GFX950,
     .arch = IsaFamily::Cdna4,
     .kind = AtomicOrderProfileKind::Cdna34,
     .allow_wave32 = false,
     .allow_wave64 = true,
     .allow_buffer_atomic = false},
    {.target = ROCJITSU_CODE_TARGET_GFX942,
     .arch = IsaFamily::Cdna3,
     .kind = AtomicOrderProfileKind::Cdna34,
     .allow_wave32 = false,
     .allow_wave64 = true,
     .allow_buffer_atomic = false},
    {.target = ROCJITSU_CODE_TARGET_GFX1100,
     .arch = IsaFamily::Rdna3,
     .kind = AtomicOrderProfileKind::Rdna3Gfx1100,
     .allow_wave32 = true,
     .allow_wave64 = true,
     .allow_buffer_atomic = false},
}};

const AtomicOrderProfile *find_order_profile(rj_code_target_id_t target) {
  const std::array<AtomicOrderProfile, 5>::const_iterator found =
      std::ranges::find(kAtomicOrderProfiles, target, &AtomicOrderProfile::target);
  return found == kAtomicOrderProfiles.end() ? nullptr : &*found;
}

bool admitted_atomic_form(const AtomicOrderProfile &profile, std::string_view form) {
  if (form.starts_with("flat_atomic") || form.starts_with("global_atomic")) {
    return true;
  }
  return profile.allow_buffer_atomic && form.starts_with("buffer_atomic");
}

struct OrderContainer {
  uint64_t begin = 0;
  uint64_t size = 0;
  bool operator==(const OrderContainer &) const = default;
};

bool container_contains(const OrderContainer &container, uint64_t offset, uint64_t size) {
  return size > 0 && offset >= container.begin && offset - container.begin <= container.size &&
         size <= container.size - (offset - container.begin);
}

std::vector<OrderContainer> discover_containers(const AmdGpuCodeObject &source) {
  std::vector<OrderContainer> containers;
  for (const TextFunctionSymbolExtent &extent : discover_text_function_symbol_extents(source)) {
    containers.push_back({.begin = extent.range.start_offset, .size = extent.range.size});
  }
  return containers;
}

std::optional<OrderContainer> find_container(std::span<const OrderContainer> containers,
                                             uint64_t offset, uint64_t size) {
  std::optional<OrderContainer> result;
  for (const OrderContainer &candidate : containers) {
    const bool overlaps = offset >= candidate.begin ? offset - candidate.begin < candidate.size
                                                    : candidate.begin - offset < size;
    if (!overlaps) {
      continue;
    }
    if (!container_contains(candidate, offset, size)) {
      return std::nullopt;
    }
    if (result && *result != candidate) {
      return std::nullopt;
    }
    result = candidate;
  }
  return result;
}

struct InstructionPoint {
  const Instruction *instruction = nullptr;
  const BasicBlock *block = nullptr;
  std::optional<OrderContainer> container;
  std::vector<FaultMutationOwner> owners;
  std::vector<uint8_t> bytes;
  bool standalone = false;
  bool is_clause = false;
  bool is_clause_member = false;
};

bool valid_extent(const FaultMutationSection &section, std::span<const uint8_t> image,
                  uint64_t offset, uint64_t size) {
  return size > 0 && offset <= section.size && size <= section.size - offset &&
         section.file_offset <= image.size() && offset <= image.size() - section.file_offset &&
         size <= image.size() - section.file_offset - offset;
}

bool same_owners_and_container(const InstructionPoint &left, const InstructionPoint &right,
                               bool has_containers) {
  if (left.owners.empty() || left.owners != right.owners) {
    return false;
  }
  if (!has_containers) {
    return true;
  }
  return left.container.has_value() && left.container == right.container;
}

bool is_fence_like_mnemonic(std::string_view form) {
  constexpr std::array<std::string_view, 10> kFencePrefixes = {
      "s_dcache",  "s_icache",   "global_wb",    "global_inv",     "global_wbinv",
      "buffer_wb", "buffer_inv", "buffer_wbinv", "buffer_gl0_inv", "buffer_gl1_inv"};
  return std::ranges::any_of(kFencePrefixes,
                             [&](std::string_view prefix) { return form.starts_with(prefix); });
}

bool is_gfx12_native_global_cache(const InstructionPoint &point, uint32_t expected_word0,
                                  uint32_t minimum_scope) {
  if (point.bytes.size() != 12) {
    return false;
  }
  std::array<uint32_t, 3> words = {};
  std::memcpy(words.data(), point.bytes.data(), point.bytes.size());
  constexpr uint32_t kScopeMask = 3u << 18;
  if (words[0] != expected_word0 || (words[1] & ~kScopeMask) != 0 || words[2] != 0) {
    return false;
  }
  const uint32_t scope = (words[1] & kScopeMask) >> 18;
  return scope >= minimum_scope;
}

template <typename Raw>
bool is_cdna34_native_mubuf_cache(const InstructionPoint &point, std::string_view expected_form) {
  if (point.instruction->mnemonic() != expected_form || point.bytes.size() != sizeof(Raw) ||
      point.instruction->size() != static_cast<int>(sizeof(Raw))) {
    return false;
  }
  Raw raw = {};
  std::memcpy(&raw, point.bytes.data(), sizeof(raw));
  // Native CDNA3/CDNA4 buffer_wbl2/buffer_inv require SC1 for at least Agent/Device scope.
  return raw.encoding == 0x38u && raw.sc1 != 0;
}

bool is_release_cache(const AtomicOrderProfile &profile, const InstructionPoint &point) {
  if (!point.standalone) {
    return false;
  }
  switch (profile.kind) {
  case AtomicOrderProfileKind::Rdna4Gfx1201:
  case AtomicOrderProfileKind::Cdna5Gfx1250:
    return point.instruction->mnemonic() == "global_wb" &&
           is_gfx12_native_global_cache(point, 0xee0b007cu, 1u);
  case AtomicOrderProfileKind::Cdna34:
    return profile.arch == IsaFamily::Cdna3
               ? is_cdna34_native_mubuf_cache<cdna3::MubufMachineInst>(point, "buffer_wbl2")
               : is_cdna34_native_mubuf_cache<cdna4::MubufMachineInst>(point, "buffer_wbl2");
  case AtomicOrderProfileKind::Rdna3Gfx1100:
    return false;
  }
  return false;
}

bool is_acquire_cache(const AtomicOrderProfile &profile, const InstructionPoint &point) {
  if (!point.standalone) {
    return false;
  }
  switch (profile.kind) {
  case AtomicOrderProfileKind::Rdna4Gfx1201:
  case AtomicOrderProfileKind::Cdna5Gfx1250:
    return point.instruction->mnemonic() == "global_inv" &&
           is_gfx12_native_global_cache(point, 0xee0ac07cu, 1u);
  case AtomicOrderProfileKind::Cdna34:
    return profile.arch == IsaFamily::Cdna3
               ? is_cdna34_native_mubuf_cache<cdna3::MubufMachineInst>(point, "buffer_inv")
               : is_cdna34_native_mubuf_cache<cdna4::MubufMachineInst>(point, "buffer_inv");
  case AtomicOrderProfileKind::Rdna3Gfx1100:
    return false;
  }
  return false;
}

struct ClassifiedWait {
  bool is_wait = false;
  bool drains_store = false;
  bool drains_load = false;
  bool drains_lds = false;
  bool constrains_load = false;
  bool constrains_lds = false;
  bool is_idle_wait = false;
  bool bounded_release_counter_form = false;
};

ClassifiedWait classify_wait(const AtomicOrderProfile &profile, const Instruction &instruction) {
  const std::string_view form = instruction.mnemonic();
  if (!form.starts_with("s_wait")) {
    return {};
  }
  ClassifiedWait result = {.is_wait = true};
  const amdgpu::Operation op = instruction.amdgpu_operation();
  result.is_idle_wait = op == amdgpu::Operation::S_WAIT_IDLE ||
                        (profile.arch == IsaFamily::Rdna4 && op == amdgpu::Operation::S_WAITCNT);
  if (result.is_idle_wait) {
    result.drains_store = true;
    result.drains_load = true;
    result.drains_lds = true;
    result.constrains_load = true;
    result.constrains_lds = true;
    return result;
  }
  if (profile.arch == IsaFamily::Rdna4 || profile.arch == IsaFamily::Cdna5) {
    result.bounded_release_counter_form = op == amdgpu::Operation::S_WAIT_STORECNT ||
                                          op == amdgpu::Operation::S_WAIT_STORECNT_DSCNT ||
                                          op == amdgpu::Operation::S_WAIT_LOADCNT ||
                                          op == amdgpu::Operation::S_WAIT_LOADCNT_DSCNT;
    const Operand *imm = instruction.src_operand(0);
    if (!imm) {
      return result;
    }
    const uint32_t value = static_cast<uint32_t>(imm->encoding_value());
    if (op == amdgpu::Operation::S_WAIT_LOADCNT) {
      result.drains_load = (value & 0x3fu) == 0;
      result.constrains_load = (value & 0x3fu) < 0x3fu;
    } else if (op == amdgpu::Operation::S_WAIT_STORECNT) {
      result.drains_store = (value & 0x3fu) == 0;
    } else if (op == amdgpu::Operation::S_WAIT_DSCNT) {
      result.drains_lds = (value & 0x3fu) == 0;
      result.constrains_lds = (value & 0x3fu) < 0x3fu;
    } else if (op == amdgpu::Operation::S_WAIT_LOADCNT_DSCNT) {
      result.drains_load = ((value >> 8u) & 0x3fu) == 0;
      result.constrains_load = ((value >> 8u) & 0x3fu) < 0x3fu;
      result.drains_lds = (value & 0x3fu) == 0;
      result.constrains_lds = (value & 0x3fu) < 0x3fu;
    } else if (op == amdgpu::Operation::S_WAIT_STORECNT_DSCNT) {
      result.drains_store = ((value >> 8u) & 0x3fu) == 0;
      result.drains_lds = (value & 0x3fu) == 0;
      result.constrains_lds = (value & 0x3fu) < 0x3fu;
    }
    return result;
  }
  if (profile.arch == IsaFamily::Cdna3 || profile.arch == IsaFamily::Cdna4) {
    if (op == amdgpu::Operation::S_WAITCNT) {
      result.bounded_release_counter_form = true;
      const Operand *imm = instruction.src_operand(0);
      if (imm) {
        const amdgpu::LegacyWaitcnt fields = amdgpu::decode_legacy_waitcnt(
            static_cast<uint32_t>(imm->encoding_value()), profile.arch);
        result.drains_load = fields.vmcnt == 0;
        result.constrains_load = fields.vmcnt < 0x3fu;
        result.drains_lds = fields.lgkmcnt == 0;
        result.constrains_lds = fields.lgkmcnt < 0x0fu;
      }
    }
    return result;
  }
  if (profile.arch == IsaFamily::Rdna3) {
    if (op == amdgpu::Operation::S_WAITCNT) {
      result.bounded_release_counter_form = true;
      const Operand *imm = instruction.src_operand(0);
      if (imm) {
        const amdgpu::LegacyWaitcnt fields = amdgpu::decode_legacy_waitcnt(
            static_cast<uint32_t>(imm->encoding_value()), profile.arch);
        result.drains_load = fields.vmcnt == 0;
        result.constrains_load = fields.vmcnt < 0x3fu;
        result.drains_lds = fields.lgkmcnt == 0;
        result.constrains_lds = fields.lgkmcnt < 0x3fu;
      }
      return result;
    }
    if (op == amdgpu::Operation::S_WAITCNT_VSCNT || op == amdgpu::Operation::S_WAITCNT_VMCNT ||
        op == amdgpu::Operation::S_WAITCNT_LGKMCNT) {
      result.bounded_release_counter_form = true;
      const Operand *selector = instruction.src_operand(0);
      const Operand *imm = instruction.src_operand(1);
      if (selector && imm &&
          amdgpu::scalar_selector_is_null(profile.arch,
                                          static_cast<uint32_t>(selector->encoding_value()))) {
        const uint32_t count = static_cast<uint32_t>(imm->encoding_value()) & 0x3fu;
        if (op == amdgpu::Operation::S_WAITCNT_VSCNT) {
          result.drains_store = count == 0;
        } else if (op == amdgpu::Operation::S_WAITCNT_VMCNT) {
          result.drains_load = count == 0;
          result.constrains_load = count < 0x3fu;
        } else {
          result.drains_lds = count == 0;
          result.constrains_lds = count < 0x3fu;
        }
      }
    }
    return result;
  }
  return result;
}

struct AcquireCompletionState {
  bool requires_load = false;
  bool requires_store = false;
  bool requires_lds = false;
  bool has_unsupported_obligation = false;
  bool drained_load = false;
  bool drained_store = false;
  bool drained_lds = false;

  bool satisfied() const {
    return !has_unsupported_obligation && (!requires_load || drained_load) &&
           (!requires_store || drained_store) && (!requires_lds || drained_lds);
  }
};

AcquireCompletionState required_acquire_completion(const Instruction &atomic) {
  AcquireCompletionState state;
  if (const amdgpu::MemoryIssueInfo *issue = atomic.amdgpu_memory_issue_info()) {
    for (const amdgpu::MemoryCounterObligation obligation : issue->counter_obligations()) {
      const amdgpu::WaitCounterType counter = obligation.wait_counter_type();
      if (counter == amdgpu::WaitCounterType::LOADCNT ||
          counter == amdgpu::WaitCounterType::VMCNT) {
        state.requires_load = true;
      } else if (counter == amdgpu::WaitCounterType::STORECNT ||
                 counter == amdgpu::WaitCounterType::VSCNT) {
        state.requires_store = true;
      } else if (counter == amdgpu::WaitCounterType::DSCNT ||
                 counter == amdgpu::WaitCounterType::LGKMCNT) {
        state.requires_lds = true;
      } else {
        state.has_unsupported_obligation = true;
      }
    }
    if (state.requires_load || state.requires_store || state.requires_lds ||
        state.has_unsupported_obligation) {
      return state;
    }
  }
  state.requires_load = true;
  return state;
}

void observe_acquire_wait(const AtomicOrderProfile &profile, const Instruction &wait_inst,
                          AcquireCompletionState &state) {
  const ClassifiedWait wait = classify_wait(profile, wait_inst);
  if (!wait.is_wait) {
    return;
  }
  if (wait.is_idle_wait) {
    state.drained_load = true;
    state.drained_store = true;
    state.drained_lds = true;
    return;
  }
  state.drained_load |= wait.drains_load;
  state.drained_store |= wait.drains_store;
  state.drained_lds |= wait.drains_lds;
}

bool is_bounded_acquire_bookkeeping(const Instruction &instruction) {
  constexpr uint64_t kControlFlowFlags =
      BRANCH | COND_BRANCH | INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR;
  const std::string_view form = instruction.mnemonic();
  return instruction.size() > 0 && (!instruction.is_memory_op() || form.starts_with("s_wait")) &&
         !instruction.is_barrier() && form.find("barrier") == std::string_view::npos &&
         !is_fence_like_mnemonic(form) &&
         instruction.amdgpu_operation() != amdgpu::Operation::S_CLAUSE &&
         (instruction.flags() & kControlFlowFlags) == 0 && !instruction.branch_offset_bytes();
}

bool scan_bounded_acquire_bookkeeping(const AtomicOrderProfile &profile, const BasicBlock &block,
                                      uint64_t begin, uint64_t end,
                                      AcquireCompletionState &completion) {
  uint64_t expected_offset = begin;
  for (const Instruction &instruction : block.instructions()) {
    const uint64_t offset = instruction.src_loc();
    if (offset < begin) {
      continue;
    }
    if (offset >= end) {
      break;
    }
    if (offset != expected_offset || !is_bounded_acquire_bookkeeping(instruction)) {
      return false;
    }
    observe_acquire_wait(profile, instruction, completion);
    expected_offset += static_cast<uint64_t>(instruction.size());
  }
  return expected_offset == end;
}

bool prove_bounded_acquire_path(const AtomicOrderProfile &profile, const InstructionPoint &atomic,
                                const InstructionPoint &cache) {
  const uint64_t atomic_offset = atomic.instruction->src_loc();
  const uint64_t atomic_end = atomic_offset + static_cast<uint64_t>(atomic.instruction->size());
  const uint64_t cache_offset = cache.instruction->src_loc();
  if (atomic_end > cache_offset || cache_offset - atomic_end > kMaximumAcquireBookkeepingBytes) {
    return false;
  }
  const BasicBlock *source = atomic.block;
  const BasicBlock *boundary = cache.block;
  if (!source || !boundary || !source->call_edges().empty() || !boundary->call_edges().empty()) {
    return false;
  }

  AcquireCompletionState completion = required_acquire_completion(*atomic.instruction);
  if (source == boundary) {
    if (!scan_bounded_acquire_bookkeeping(profile, *source, atomic_end, cache_offset, completion)) {
      return false;
    }
    // Same-block atomic acquire permits either an immediately adjacent cache
    // operation or bounded bookkeeping draining all required counter obligations.
    return completion.satisfied() || atomic_end == cache_offset;
  }

  if (!source->has_terminator() && source->end_offset() == boundary->start_offset() &&
      source->successors().size() == 1 && source->successors().front() == boundary &&
      boundary->predecessors().size() == 1 && boundary->predecessors().front() == source) {
    return scan_bounded_acquire_bookkeeping(profile, *source, atomic_end, source->end_offset(),
                                            completion) &&
           scan_bounded_acquire_bookkeeping(profile, *boundary, boundary->start_offset(),
                                            cache_offset, completion) &&
           completion.satisfied();
  }

  const Instruction *terminator = source->terminator();
  if (!terminator || (terminator->flags() & COND_BRANCH) == 0 ||
      !terminator->branch_offset_bytes() || atomic_offset < source->start_offset() ||
      atomic_offset - source->start_offset() > kMaximumPollingLoopPrefixBytes ||
      source->end_offset() != boundary->start_offset() || source->successors().size() != 2 ||
      std::ranges::find(source->successors(), source) == source->successors().end() ||
      std::ranges::find(source->successors(), boundary) == source->successors().end() ||
      boundary->predecessors().size() != 1 || boundary->predecessors().front() != source) {
    return false;
  }
  const int64_t branch_target =
      static_cast<int64_t>(source->end_offset()) + *terminator->branch_offset_bytes();
  if (branch_target < 0 || static_cast<uint64_t>(branch_target) != source->start_offset() ||
      terminator->src_loc() < atomic_end ||
      terminator->src_loc() + static_cast<uint64_t>(terminator->size()) != source->end_offset()) {
    return false;
  }
  AcquireCompletionState prefix_completion;
  if (!scan_bounded_acquire_bookkeeping(profile, *source, source->start_offset(), atomic_offset,
                                        prefix_completion) ||
      !scan_bounded_acquire_bookkeeping(profile, *source, atomic_end, terminator->src_loc(),
                                        completion)) {
    return false;
  }
  return scan_bounded_acquire_bookkeeping(profile, *boundary, boundary->start_offset(),
                                          cache_offset, completion) &&
         completion.satisfied();
}

AtomicOrderMember member_of(const Instruction &instruction) {
  return {.offset = instruction.src_loc(),
          .instruction_size = static_cast<uint32_t>(instruction.size()),
          .form = std::string(instruction.mnemonic())};
}

bool writes_register_operand(const Instruction &instruction) {
  for (int index = 0; index < instruction.num_dst_operands(); ++index) {
    const Operand *dst = instruction.dst_operand(index);
    if (!dst) {
      continue;
    }
    // Use model-safe operand metadata: to_register_ref() and has_register_selector()
    // work without an execution backend while rejecting fieldless memory placeholders.
    if (dst->to_register_ref().has_value() || dst->has_register_selector() ||
        dst->decoded_vgpr().has_value()) {
      return true;
    }
  }
  return false;
}

enum class PendingWaitDomain { LdsOrLgkm, VmemLoad };

bool produces_pending_register_result(const AtomicOrderProfile &profile,
                                      const Instruction &instruction, PendingWaitDomain domain) {
  if (!writes_register_operand(instruction)) {
    return false;
  }
  if (const amdgpu::MemoryIssueInfo *issue = instruction.amdgpu_memory_issue_info()) {
    for (const amdgpu::MemoryCounterObligation obligation : issue->counter_obligations()) {
      const amdgpu::WaitCounterType counter = obligation.wait_counter_type();
      if (domain == PendingWaitDomain::LdsOrLgkm) {
        if (counter == amdgpu::WaitCounterType::DSCNT ||
            counter == amdgpu::WaitCounterType::LGKMCNT) {
          return true;
        }
      } else {
        if (counter == amdgpu::WaitCounterType::VMCNT ||
            counter == amdgpu::WaitCounterType::LOADCNT) {
          return true;
        }
      }
    }
    return false;
  }
  // Counter-producing operations without MemoryIssueInfo (such as s_memtime and
  // s_memrealtime) still carry MEMORY_WAIT_PRODUCER and addressing metadata.
  if (instruction.is_memory_wait_producer()) {
    if (instruction.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Scalar) {
      return domain == PendingWaitDomain::LdsOrLgkm &&
             (profile.arch == IsaFamily::Cdna3 || profile.arch == IsaFamily::Cdna4 ||
              profile.arch == IsaFamily::Rdna3);
    }
    return true;
  }
  return false;
}

bool is_owner_entry_block(const InstructionPoint &atomic, uint64_t block_start) {
  return std::ranges::any_of(atomic.owners, [&](const FaultMutationOwner &owner) {
    return owner.entry_offset == block_start;
  });
}

bool scan_block_for_pending_register_result(const AtomicOrderProfile &profile,
                                            const BasicBlock &block, uint64_t end_offset,
                                            const std::unordered_set<uint64_t> &removed_waits,
                                            PendingWaitDomain domain, bool &drained_by_wait) {
  drained_by_wait = false;
  std::vector<const Instruction *> instructions;
  for (const Instruction &instruction : block.instructions()) {
    if (instruction.src_loc() >= end_offset) {
      break;
    }
    instructions.push_back(&instruction);
  }
  for (std::vector<const Instruction *>::const_reverse_iterator it = instructions.rbegin();
       it != instructions.rend(); ++it) {
    const Instruction &inst = **it;
    if (inst.mnemonic().starts_with("s_wait") && !removed_waits.contains(inst.src_loc())) {
      const ClassifiedWait wait = classify_wait(profile, inst);
      const bool drains_domain =
          domain == PendingWaitDomain::LdsOrLgkm ? wait.drains_lds : wait.drains_load;
      if (drains_domain || wait.is_idle_wait) {
        drained_by_wait = true;
        return false;
      }
    }
    if (produces_pending_register_result(profile, inst, domain)) {
      return true;
    }
    if ((inst.flags() & INDIRECT_CALL) != 0 || inst.mnemonic().starts_with("s_call") ||
        inst.mnemonic().starts_with("s_swappc")) {
      return true;
    }
  }
  return false;
}

// Combined or LDS/LGKM release waits cannot be removed whole-instruction if any
// incoming CFG path can reach the wait with a pending register-writing load in
// the drained counter domain.
bool has_pending_register_result(const AtomicOrderProfile &profile, const InstructionPoint &atomic,
                                 uint64_t wait_offset,
                                 const std::unordered_set<uint64_t> &removed_waits,
                                 PendingWaitDomain domain) {
  if (!atomic.block) {
    return true;
  }
  bool drained = false;
  if (scan_block_for_pending_register_result(profile, *atomic.block, wait_offset, removed_waits,
                                             domain, drained)) {
    return true;
  }
  if (drained) {
    return false;
  }
  if (atomic.block->predecessors().empty()) {
    return !is_owner_entry_block(atomic, atomic.block->start_offset());
  }
  std::vector<const BasicBlock *> worklist(atomic.block->predecessors().begin(),
                                           atomic.block->predecessors().end());
  std::unordered_set<const BasicBlock *> visited;
  while (!worklist.empty()) {
    const BasicBlock *pred = worklist.back();
    worklist.pop_back();
    if (!pred || !visited.insert(pred).second) {
      continue;
    }
    bool pred_drained = false;
    if (scan_block_for_pending_register_result(profile, *pred, pred->end_offset(), removed_waits,
                                               domain, pred_drained)) {
      return true;
    }
    if (pred_drained) {
      continue;
    }
    if (pred->predecessors().empty()) {
      if (!is_owner_entry_block(atomic, pred->start_offset())) {
        return true;
      }
      continue;
    }
    for (const BasicBlock *next : pred->predecessors()) {
      worklist.push_back(next);
    }
  }
  return false;
}

std::vector<const InstructionPoint *>
qualify_release_members(const AtomicOrderProfile &profile, const InstructionPoint &atomic,
                        const std::map<uint64_t, InstructionPoint> &points,
                        const std::unordered_set<uint64_t> &claimed, bool has_containers) {
  std::vector<const InstructionPoint *> members;
  if (!atomic.block) {
    return members;
  }
  std::vector<const Instruction *> preceding;
  const uint64_t atomic_offset = atomic.instruction->src_loc();
  for (const Instruction &instruction : atomic.block->instructions()) {
    if (instruction.src_loc() >= atomic_offset) {
      break;
    }
    preceding.push_back(&instruction);
  }

  uint64_t expected_end = atomic_offset;
  std::vector<std::pair<const InstructionPoint *, ClassifiedWait>> release_waits;
  const InstructionPoint *release_cache = nullptr;
  bool rejected_wait_suffix = false;
  bool admitted_leading_clause = false;
  for (std::vector<const Instruction *>::const_reverse_iterator it = preceding.rbegin();
       it != preceding.rend(); ++it) {
    const Instruction &inst = **it;
    const uint64_t offset = inst.src_loc();
    const int size = inst.size();
    if (size <= 0 || offset + static_cast<uint64_t>(size) != expected_end) {
      break;
    }
    const std::map<uint64_t, InstructionPoint>::const_iterator found = points.find(offset);
    if (found == points.end()) {
      break;
    }
    const InstructionPoint &candidate = found->second;
    if (!same_owners_and_container(atomic, candidate, has_containers)) {
      break;
    }
    // On RDNA3, LLVM may group a release atomic with an immediately following
    // relaxed atomic under a single leading s_clause. Step over that one
    // clause header only for the first covered atomic; later atomics inside
    // the clause have an intervening memory operation and do not inherit the
    // preceding release wait.
    if (profile.kind == AtomicOrderProfileKind::Rdna3Gfx1100 && !admitted_leading_clause &&
        expected_end == atomic_offset && atomic.is_clause_member && candidate.is_clause &&
        size == static_cast<int>(sizeof(uint32_t))) {
      admitted_leading_clause = true;
      expected_end = offset;
      continue;
    }
    if (inst.mnemonic().starts_with("s_wait")) {
      expected_end = offset;
      if (!candidate.standalone || size != static_cast<int>(sizeof(uint32_t))) {
        rejected_wait_suffix = true;
        break;
      }
      const ClassifiedWait wait = classify_wait(profile, inst);
      // Full-idle waits (s_wait_idle, or RDNA4 compatibility s_waitcnt) drain
      // every counter including STORECNT; retaining them leaves the release
      // boundary intact, so reject the suffix.
      if (wait.is_idle_wait) {
        rejected_wait_suffix = true;
        break;
      }
      if (wait.bounded_release_counter_form && !wait.drains_load && !wait.drains_store &&
          !wait.drains_lds) {
        rejected_wait_suffix = true;
        break;
      }
      // CDNA3/CDNA4 release boundaries drop an LDS-draining s_waitcnt (including
      // a combined s_waitcnt vmcnt(0) lgkmcnt(0)) as a complete instruction,
      // while preserving vmcnt(0)-only waits. RDNA3/RDNA4/CDNA5 drop store waits.
      const bool removable_release_wait =
          profile.kind == AtomicOrderProfileKind::Cdna34 ? wait.drains_lds : wait.drains_store;
      if (removable_release_wait) {
        if (claimed.contains(offset)) {
          rejected_wait_suffix = true;
          break;
        }
        release_waits.emplace_back(&candidate, wait);
      }
      continue;
    }
    if (is_release_cache(profile, candidate)) {
      if (claimed.contains(offset)) {
        rejected_wait_suffix = true;
        break;
      }
      release_cache = &candidate;
      // Reject if a preceding contiguous release cache, full-idle wait, or
      // equivalent release wait remains intact before this writeback—even when
      // separated by housekeeping waits (e.g. s_wait_kmcnt / s_wait_alu).
      uint64_t prev_expected_end = offset;
      for (std::vector<const Instruction *>::const_reverse_iterator prev_it = std::next(it);
           prev_it != preceding.rend(); ++prev_it) {
        const Instruction &prev = **prev_it;
        const int prev_size = prev.size();
        if (prev_size <= 0 ||
            prev.src_loc() + static_cast<uint64_t>(prev_size) != prev_expected_end) {
          break;
        }
        const std::map<uint64_t, InstructionPoint>::const_iterator prev_found =
            points.find(prev.src_loc());
        if (prev_found == points.end() ||
            !same_owners_and_container(atomic, prev_found->second, has_containers)) {
          break;
        }
        if (is_release_cache(profile, prev_found->second)) {
          rejected_wait_suffix = true;
          break;
        }
        if (prev.mnemonic().starts_with("s_wait")) {
          const ClassifiedWait prev_wait = classify_wait(profile, prev);
          const bool prev_is_release_wait = profile.kind == AtomicOrderProfileKind::Cdna34
                                                ? prev_wait.drains_lds
                                                : prev_wait.drains_store;
          if (prev_wait.is_idle_wait || prev_is_release_wait) {
            rejected_wait_suffix = true;
            break;
          }
          prev_expected_end = prev.src_loc();
          continue;
        }
        break;
      }
    }
    break;
  }

  if (rejected_wait_suffix) {
    return {};
  }
  std::ranges::reverse(release_waits);
  std::unordered_set<uint64_t> removed_wait_offsets;
  for (const std::pair<const InstructionPoint *, ClassifiedWait> &entry : release_waits) {
    removed_wait_offsets.insert(entry.first->instruction->src_loc());
  }
  for (const std::pair<const InstructionPoint *, ClassifiedWait> &entry : release_waits) {
    if ((entry.second.drains_lds || entry.second.constrains_lds) &&
        has_pending_register_result(profile, atomic, entry.first->instruction->src_loc(),
                                    removed_wait_offsets, PendingWaitDomain::LdsOrLgkm)) {
      return {};
    }
    if ((entry.second.drains_load || entry.second.constrains_load) &&
        has_pending_register_result(profile, atomic, entry.first->instruction->src_loc(),
                                    removed_wait_offsets, PendingWaitDomain::VmemLoad)) {
      return {};
    }
  }
  if (release_cache != nullptr) {
    members.push_back(release_cache);
  }
  for (const std::pair<const InstructionPoint *, ClassifiedWait> &entry : release_waits) {
    members.push_back(entry.first);
  }
  return members;
}

std::vector<const InstructionPoint *>
qualify_acquire_members(const AtomicOrderProfile &profile, const InstructionPoint &atomic,
                        const std::map<uint64_t, InstructionPoint> &points,
                        const std::unordered_set<uint64_t> &claimed, bool has_containers) {
  if (!atomic.standalone) {
    return {};
  }
  const uint64_t atomic_end =
      atomic.instruction->src_loc() + static_cast<uint64_t>(atomic.instruction->size());
  if (profile.kind == AtomicOrderProfileKind::Rdna3Gfx1100) {
    std::vector<std::vector<const InstructionPoint *>> pair_matches;
    for (std::map<uint64_t, InstructionPoint>::const_iterator it = points.lower_bound(atomic_end);
         it != points.end() && it->first - atomic_end <= kMaximumAcquireBookkeepingBytes; ++it) {
      const InstructionPoint &first = it->second;
      if (!first.standalone || first.instruction->mnemonic() != "buffer_gl1_inv" ||
          first.bytes.size() != 8 || !first.block || claimed.contains(it->first) ||
          !same_owners_and_container(atomic, first, has_containers) ||
          !prove_bounded_acquire_path(profile, atomic, first)) {
        continue;
      }
      // RDNA3 acquire requires the complete ordered buffer_gl1_inv + buffer_gl0_inv
      // pair in the same block, separated only by optional wait instructions, with
      // both members within the same bounded acquire proof window.
      uint64_t next_offset = it->first + 8;
      while (next_offset - atomic_end <= kMaximumAcquireBookkeepingBytes) {
        const std::map<uint64_t, InstructionPoint>::const_iterator next_it =
            points.find(next_offset);
        if (next_it == points.end() || next_it->second.block != first.block ||
            !same_owners_and_container(atomic, next_it->second, has_containers)) {
          break;
        }
        const InstructionPoint &candidate = next_it->second;
        if (candidate.instruction->mnemonic().starts_with("s_wait")) {
          if (candidate.instruction->size() <= 0 ||
              !is_bounded_acquire_bookkeeping(*candidate.instruction)) {
            break;
          }
          next_offset += static_cast<uint64_t>(candidate.instruction->size());
          continue;
        }
        if (candidate.standalone && candidate.instruction->mnemonic() == "buffer_gl0_inv" &&
            candidate.bytes.size() == 8 && !claimed.contains(next_offset)) {
          pair_matches.push_back({&first, &candidate});
        }
        break;
      }
    }
    if (pair_matches.size() != 1) {
      return {};
    }
    return pair_matches.front();
  }
  std::vector<const InstructionPoint *> matches;
  for (std::map<uint64_t, InstructionPoint>::const_iterator it = points.lower_bound(atomic_end);
       it != points.end() && it->first - atomic_end <= kMaximumAcquireBookkeepingBytes; ++it) {
    const InstructionPoint &candidate = it->second;
    if (!is_acquire_cache(profile, candidate)) {
      continue;
    }
    if (claimed.contains(it->first) ||
        !same_owners_and_container(atomic, candidate, has_containers)) {
      continue;
    }
    if (prove_bounded_acquire_path(profile, atomic, candidate)) {
      matches.push_back(&candidate);
    }
  }
  if (matches.size() != 1) {
    return {};
  }
  return matches;
}

} // namespace

std::span<const AtomicOrderSite> AtomicOrderInventory::sites() const {
  return record_ ? std::span<const AtomicOrderSite>(record_->sites)
                 : std::span<const AtomicOrderSite>();
}

const FaultMutationOwner *AtomicOrderSelection::owner() const {
  return record_ ? &record_->physical.owner : nullptr;
}

std::vector<AtomicOrderCapability> atomic_weaken_order_capabilities() {
  std::vector<AtomicOrderCapability> capabilities;
  const IsaTargetRegistry &registry = default_isa_target_registry();
  for (const AtomicOrderProfile &profile : kAtomicOrderProfiles) {
    if (!registry.find_target(profile.target) || !Decoder::create(registry, profile.target)) {
      continue;
    }
    std::vector<uint32_t> waves;
    if (profile.allow_wave32) {
      waves.push_back(32);
    }
    if (profile.allow_wave64) {
      waves.push_back(64);
    }
    std::vector<std::string_view> families = {"flat_atomic", "global_atomic"};
    if (profile.allow_buffer_atomic) {
      families.push_back("buffer_atomic");
    }
    for (const uint32_t wave : waves) {
      for (const std::string_view family : families) {
        capabilities.push_back({.target = profile.target, .wave_size = wave, .family = family});
      }
    }
  }
  return capabilities;
}

FailureOr<AtomicOrderInventory> discover_atomic_weaken_order(const FaultMutationContext &context,
                                                             std::string_view entry,
                                                             FaultMutationError &error) {
  error = {};
  const rj_code_target_id_t target = context.source().target_id();
  const AtomicOrderProfile *profile = find_order_profile(target);
  if (!profile) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "target has no atomic ordering profile");
  }
  FailureOr<fault_mutation_detail::AtomicSourceRecord> physical =
      fault_mutation_detail::AtomicSourceRecord::discover(context, entry, error);
  if (physical.failed()) {
    return Result::failure();
  }

  // Gather the same owner CFG blocks, boundaries, and ownership view used by AtomicSourceRecord.
  FailureOr<const FaultSourceFacts *> found = context.source_facts(entry, error);
  const KernelOwnership *ownership = nullptr;
  std::optional<std::span<const KernelDescriptorInfo>> owner_kernels;
  std::optional<KernelOwnerFlow> selected_flow;
  size_t selected_owner = 0;
  std::vector<const BasicBlock *> blocks;
  const InstructionBoundaries *boundaries = nullptr;
  if (found.succeeded()) {
    blocks.assign(found.value()->blocks.begin(), found.value()->blocks.end());
    boundaries = found.value()->boundaries;
  } else {
    if (!context.state_->complete_ownership_needed) {
      return Result::failure();
    }
    FailureOr<const KernelOwnership *> owner_result = context.execution_ownership(error);
    if (owner_result.failed()) {
      return Result::failure();
    }
    ownership = owner_result.value();
    owner_kernels = ownership->kernels();
    if (!owner_kernels) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "expired atomic owner facts");
    }
    const std::span<const KernelDescriptorInfo>::iterator kernel =
        std::ranges::find_if(*owner_kernels, [&](const KernelDescriptorInfo &item) {
          return item.kernel_name == entry;
        });
    if (kernel == owner_kernels->end()) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "missing atomic owner descriptor");
    }
    selected_owner = static_cast<size_t>(kernel - owner_kernels->begin());
    selected_flow = ownership->owner_flow(selected_owner);
    if (!selected_flow) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "missing atomic owner flow");
    }
    TextEditError edit_error;
    boundaries = context.state_->instrumentor->instruction_boundaries(edit_error);
    if (!boundaries) {
      error = translate_fault_mutation_edit_error(edit_error);
      return Result::failure();
    }
    blocks.assign(selected_flow->blocks.begin(), selected_flow->blocks.end());
  }
  error = {};

  const FaultMutationSection &section = physical.value().section;
  const std::span<const uint8_t> image = context.image();
  const std::vector<OrderContainer> containers = discover_containers(context.source());
  const bool has_containers = !containers.empty();

  std::map<uint64_t, InstructionPoint> points;
  for (const BasicBlock *block : blocks) {
    for (const Instruction &instruction : block->instructions()) {
      const uint64_t offset = instruction.src_loc();
      const int size = instruction.size();
      if (size <= 0 || size % 4 != 0 ||
          !valid_extent(section, image, offset, static_cast<uint64_t>(size))) {
        return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                     "invalid atomic ordering source extent", offset);
      }
      std::vector<FaultMutationOwner> affected;
      if (ownership) {
        const std::optional<std::span<const KernelExecutionOwner>> owners =
            ownership->owners_at(offset);
        if (!owners || std::ranges::none_of(*owners, [&](const KernelExecutionOwner &owner) {
              return owner.kernel_index == selected_owner;
            })) {
          return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                       "incomplete atomic ordering owner set", offset);
        }
        for (const KernelExecutionOwner &owner : *owners) {
          if (owner.kernel_index >= owner_kernels->size()) {
            return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                         "atomic ordering owner index out of range", offset);
          }
          const KernelDescriptorInfo &kernel = (*owner_kernels)[owner.kernel_index];
          affected.push_back({.entry = kernel.kernel_name,
                              .entry_offset = kernel.entry_text_offset,
                              .descriptor_file_offset = kernel.descriptor_file_offset});
        }
      } else {
        affected.push_back(physical.value().owner);
      }
      std::ranges::sort(
          affected, [](const FaultMutationOwner &left, const FaultMutationOwner &right) {
            return std::tie(left.entry, left.entry_offset, left.descriptor_file_offset) <
                   std::tie(right.entry, right.entry_offset, right.descriptor_file_offset);
          });
      const InstructionBoundaries::Entry *boundary = boundaries->find(offset);
      InstructionPoint point = {
          .instruction = &instruction,
          .block = block,
          .container = has_containers ? find_container(containers, offset, size) : std::nullopt,
          .owners = std::move(affected),
          .bytes = {image.begin() + section.file_offset + offset,
                    image.begin() + section.file_offset + offset + size},
          .standalone = boundary != nullptr && boundary->size == static_cast<uint32_t>(size) &&
                        !boundary->clause && !boundary->clause_member,
          .is_clause = boundary != nullptr && boundary->size == static_cast<uint32_t>(size) &&
                       boundary->clause,
          .is_clause_member = boundary != nullptr &&
                              boundary->size == static_cast<uint32_t>(size) &&
                              boundary->clause_member};
      if (!points.emplace(offset, std::move(point)).second) {
        return reject_fault_mutation(error, FaultMutationErrorCode::AmbiguousSelection,
                                     "duplicate instruction offset in atomic ordering inventory",
                                     offset);
      }
    }
  }

  std::shared_ptr<AtomicOrderRecord> record = std::make_shared<AtomicOrderRecord>();
  record->physical = std::move(physical).value();
  record->sites.reserve(record->physical.sites.size());

  std::unordered_set<uint64_t> claimed_members;
  for (const fault_mutation_detail::AtomicSourceSite &source_site : record->physical.sites) {
    AtomicOrderSite site = {.offset = source_site.offset,
                            .instruction_size = source_site.size(),
                            .form = source_site.form,
                            .order_supported = false,
                            .release_members = {},
                            .acquire_members = {},
                            .affected_owners = source_site.affected_owners};
    if (admitted_atomic_form(*profile, source_site.form)) {
      const std::map<uint64_t, InstructionPoint>::const_iterator found_point =
          points.find(source_site.offset);
      if (found_point != points.end()) {
        const InstructionPoint &atomic_point = found_point->second;
        const std::vector<const InstructionPoint *> release = qualify_release_members(
            *profile, atomic_point, points, claimed_members, has_containers);
        for (const InstructionPoint *member : release) {
          site.release_members.push_back(member_of(*member->instruction));
          claimed_members.insert(member->instruction->src_loc());
          record->member_bytes.emplace(member->instruction->src_loc(), member->bytes);
        }
        const std::vector<const InstructionPoint *> acquire = qualify_acquire_members(
            *profile, atomic_point, points, claimed_members, has_containers);
        for (const InstructionPoint *member : acquire) {
          site.acquire_members.push_back(member_of(*member->instruction));
          claimed_members.insert(member->instruction->src_loc());
          record->member_bytes.emplace(member->instruction->src_loc(), member->bytes);
        }
        site.order_supported = !site.release_members.empty() || !site.acquire_members.empty();
      }
    }
    record->sites.push_back(std::move(site));
  }

  AtomicOrderInventory inventory;
  inventory.record_ = std::move(record);
  return inventory;
}

FailureOr<AtomicOrderSelection> select_atomic_weaken_order(const AtomicOrderInventory &inventory,
                                                           const AtomicOrderSelector &selector,
                                                           FaultMutationError &error) {
  std::optional<fault_mutation_detail::AtomicSourceExact> exact = std::nullopt;
  if (selector.exact) {
    exact = fault_mutation_detail::AtomicSourceExact{
        .record = selector.exact->record_ ? &selector.exact->record_->physical : nullptr,
        .offset = selector.exact->site_.offset};
  }
  const FailureOr<size_t> index = fault_mutation_detail::select_atomic_source(
      inventory.record_ ? &inventory.record_->physical : nullptr, exact, selector.ordinal, error);
  if (index.failed()) {
    return Result::failure();
  }
  AtomicOrderSelection selection;
  selection.record_ = inventory.record_;
  selection.site_ = inventory.record_->sites[index.value()];
  return selection;
}

FailureOr<AtomicOrderResult> apply_atomic_weaken_order(const FaultMutationContext &context,
                                                       const AtomicOrderSelection &selection,
                                                       AtomicOrderEdge edge,
                                                       FaultMutationError &error) {
  error = {};
  const FailureOr<size_t> index = fault_mutation_detail::identify_atomic_source(
      context,
      {.record = selection.record_ ? &selection.record_->physical : nullptr,
       .offset = selection.site_.offset},
      error);
  if (index.failed()) {
    return Result::failure();
  }
  const AtomicOrderRecord &record = *selection.record_;
  const fault_mutation_detail::AtomicSourceSite &physical_site =
      record.physical.sites[index.value()];
  const AtomicOrderSite &site = record.sites[index.value()];
  if (fault_mutation_detail::check_atomic_source(context, record.physical, physical_site, error)
          .failed()) {
    return Result::failure();
  }

  const rj_code_target_id_t target = context.source().target_id();
  const AtomicOrderProfile *profile = find_order_profile(target);
  if (!profile) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "target has no atomic ordering recipe", site.offset);
  }
  if (!admitted_atomic_form(*profile, site.form)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "atomic ordering fault is unsupported for the selected form",
                                 site.offset);
  }

  AtomicOrderEdge selected_edge = AtomicOrderEdge::Any;
  std::span<const AtomicOrderMember> selected_members;
  switch (edge) {
  case AtomicOrderEdge::Release:
    if (site.release_members.empty()) {
      return reject_fault_mutation(error, FaultMutationErrorCode::NoCandidates,
                                   "no qualified release ordering boundary for selected atomic",
                                   site.offset);
    }
    selected_edge = AtomicOrderEdge::Release;
    selected_members = site.release_members;
    break;
  case AtomicOrderEdge::Acquire:
    if (site.acquire_members.empty()) {
      return reject_fault_mutation(error, FaultMutationErrorCode::NoCandidates,
                                   "no qualified acquire ordering boundary for selected atomic",
                                   site.offset);
    }
    selected_edge = AtomicOrderEdge::Acquire;
    selected_members = site.acquire_members;
    break;
  case AtomicOrderEdge::Any:
    if (!site.release_members.empty()) {
      selected_edge = AtomicOrderEdge::Release;
      selected_members = site.release_members;
    } else if (!site.acquire_members.empty()) {
      selected_edge = AtomicOrderEdge::Acquire;
      selected_members = site.acquire_members;
    } else {
      return reject_fault_mutation(error, FaultMutationErrorCode::NoCandidates,
                                   "no qualified atomic ordering boundary for selected atomic",
                                   site.offset);
    }
    break;
  }

  const IsaTargetRegistry &registry = default_isa_target_registry();
  const FailureOr<uint32_t> encoded_nop = build_s_nop(0, profile->arch);
  if (encoded_nop.failed()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "target cannot encode atomic ordering replacement NOP",
                                 site.offset);
  }
  std::unique_ptr<Decoder> decoder = Decoder::create(registry, target);
  if (!decoder) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "missing atomic ordering decoder", site.offset);
  }

  const uint32_t nop = encoded_nop.value();
  std::vector<uint8_t> nop_bytes(sizeof(nop));
  std::memcpy(nop_bytes.data(), &nop, sizeof(nop));

  FailureOr<std::unique_ptr<Instrumentor>> fork = context.fork_instrumentor(error);
  if (fork.failed()) {
    return Result::failure();
  }
  std::unique_ptr<Instrumentor> instrumentor = std::move(fork).value();

  const std::span<const uint8_t> image = context.image();
  for (const AtomicOrderMember &member : selected_members) {
    const std::map<uint64_t, std::vector<uint8_t>>::const_iterator captured =
        record.member_bytes.find(member.offset);
    if (captured == record.member_bytes.end() ||
        captured->second.size() != member.instruction_size || member.instruction_size == 0 ||
        member.instruction_size % sizeof(uint32_t) != 0 ||
        !valid_extent(record.physical.section, image, member.offset, member.instruction_size)) {
      return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                   "invalid atomic ordering boundary extent", member.offset);
    }
    if (std::memcmp(image.data() + record.physical.section.file_offset + member.offset,
                    captured->second.data(), member.instruction_size) != 0) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "atomic ordering boundary bytes changed", member.offset);
    }
    std::vector<uint32_t> words(member.instruction_size / sizeof(uint32_t));
    std::memcpy(words.data(), captured->second.data(), member.instruction_size);
    const DecodeResult decoded = decoder->decode_window(words, member.offset);
    if (decoded.failed() ||
        static_cast<uint32_t>(decoded.value()->size()) != member.instruction_size ||
        decoded.value()->mnemonic() != member.form) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "stale atomic ordering boundary form or extent", member.offset);
    }
    InstructionReplacement replacement = {.expected_bytes = captured->second,
                                          .replacement_bytes = nop_bytes};
    InstrumentationPoint point = {.anchor_offset = member.offset,
                                  .kind = InstrumentationKind::ReplaceWithInst,
                                  .probe_symbol = {},
                                  .probe_args = {},
                                  .replacement = std::move(replacement)};
    instrumentor->add_point(std::move(point));
  }

  InstrumentedCodeObject applied = instrumentor->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 applied.errors.front(), site.offset);
  }
  if (applied.sites.size() != selected_members.size()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "replacement edit count mismatch for atomic ordering mutation",
                                 site.offset);
  }

  return AtomicOrderResult{.selection = selection,
                           .applied_edge = selected_edge,
                           .removed_members = {selected_members.begin(), selected_members.end()},
                           .image = std::move(applied.elf_bytes),
                           .logical_mutation_count = 1,
                           .physical_edit_count = selected_members.size()};
}

} // namespace rocjitsu
