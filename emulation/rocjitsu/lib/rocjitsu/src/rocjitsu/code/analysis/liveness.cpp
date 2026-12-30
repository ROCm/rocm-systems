// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/liveness.h"
#include "rj_array/rj_array.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/analysis/exec_state.h"
#include "rocjitsu/code/analysis/free_registers.h"
#include "rocjitsu/code/analysis/gfx1250_vgpr_msb.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace rocjitsu {

namespace {

// find_free_run() tests a candidate run as one RegisterRef, whose width is a
// uint8_t. These queries take the run width as a uint16_t, so a wider request is
// expressible; it is answered with nullopt rather than truncated, because a
// truncated width would test only the first lane of the run and hand back a base
// whose remaining lanes were never checked.
[[nodiscard]] bool run_width_is_nameable(uint16_t count) {
  return count <= std::numeric_limits<uint8_t>::max();
}

// Iterative DFS from start that appends blocks in post-order, never leaving
// the allowed set.
void dfs_reverse_post_order(const BasicBlock &start,
                            const std::unordered_set<const BasicBlock *> &allowed,
                            std::unordered_set<const BasicBlock *> &visited,
                            std::vector<const BasicBlock *> &postorder) {
  if (!allowed.contains(&start) || !visited.insert(&start).second) {
    return;
  }

  std::vector<std::pair<const BasicBlock *, size_t>> stack;
  stack.emplace_back(&start, 0);

  while (!stack.empty()) {
    auto &[block, next_successor] = stack.back();
    const auto &successors = block->successors();
    if (next_successor < successors.size()) {
      const BasicBlock *succ = successors[next_successor++];
      if (succ != nullptr && allowed.contains(succ) && visited.insert(succ).second) {
        stack.emplace_back(succ, 0);
      }
      continue;
    }

    postorder.push_back(block);
    stack.pop_back();
  }
}

// Ordinary registers that du overwrites on every path and in every lane.
[[nodiscard]] RegisterSet kill_defs(const InstDefUse &du, ExecState exec_before, bool may_skip) {
  // Ordinary registers only: special singletons (EXEC/VCC/...) live in du.defs
  // but are not part of scratch-allocation liveness and must not become kills.
  RegisterSet kills = du.defs.ordinary_only();
  // Suppressed instructions preserve every result, including SGPR destinations
  // of vector encodings. Predicated defs likewise cannot be unconditional kills.
  if (may_skip || du.has_predicated_def) {
    return {};
  }
  if (du.conditional_vgpr_def) {
    kills.erase(*du.conditional_vgpr_def);
  }
  // EXEC-masked vector defs preserve inactive lanes' old values, so they are
  // kills only where EXEC is provably full (every lane overwritten). Where the
  // EXEC state is unknown we stay conservative and do not kill.
  if (du.has_exec_masked_vector_def && exec_before != ExecState::Full) {
    kills.clear_class(RegClass::VGPR);
    kills.clear_class(RegClass::ACC_VGPR);
  }
  return kills;
}

// The 32-bit word at offset in text, or nullopt if it runs past the end.
[[nodiscard]] std::optional<uint32_t> text_word_at(std::span<const uint8_t> text, uint64_t offset) {
  if (offset > text.size() || text.size() - offset < sizeof(uint32_t)) {
    return std::nullopt;
  }
  uint32_t word = 0;
  std::memcpy(&word, text.data() + offset, sizeof(word));
  return word;
}

[[nodiscard]] bool is_sgpr_movrel(const Instruction &inst) {
  return (inst.flags() & (RELATIVE_SGPR_SOURCE | RELATIVE_SGPR_DESTINATION)) != 0;
}

// nullopt leaves the bit unchanged; true includes writes not provably clear.
std::optional<bool> mode_bit_write(const Instruction &inst, std::span<const uint8_t> text,
                                   uint16_t bit, uint64_t offset) {
  const amdgpu::Operation operation = inst.amdgpu_operation();
  if (operation != amdgpu::Operation::S_SETREG_B32 &&
      operation != amdgpu::Operation::S_SETREG_IMM32_B32) {
    return std::nullopt;
  }
  const Operand *hwreg_operand = inst.dst_operand(0);
  if (hwreg_operand == nullptr) {
    return true;
  }
  const uint16_t hwreg = static_cast<uint16_t>(hwreg_operand->encoding_value());
  if (!amdgpu::hwreg_slice_overlaps_mode_bit(hwreg, bit)) {
    return std::nullopt;
  }
  if (operation == amdgpu::Operation::S_SETREG_B32 || inst.size() < 8 || offset > text.size() ||
      text.size() - offset < 8) {
    return true;
  }
  const std::optional<uint32_t> literal = text_word_at(text, offset + sizeof(uint32_t));
  if (!literal) {
    return true;
  }
  const amdgpu::HwregSlice slice = amdgpu::decode_hwreg_slice(hwreg);
  return ((*literal >> (bit - slice.begin)) & 1u) != 0;
}

std::optional<bool> vskip_write(const Instruction &inst, std::span<const uint8_t> text,
                                uint64_t offset) {
  if (inst.amdgpu_operation() != amdgpu::Operation::S_SETVSKIP) {
    return mode_bit_write(inst, text, amdgpu::MODE_VSKIP_SHIFT, offset);
  }
  const Operand *source = inst.src_operand(0);
  const Operand *selector = inst.src_operand(1);
  if (source == nullptr || selector == nullptr) {
    return true;
  }
  const std::optional<uint64_t> value = source->const_value();
  if (!value) {
    return true;
  }
  if (*value == 0) {
    return false;
  }
  const std::optional<uint64_t> bit = selector->const_value();
  if (!bit) {
    return true;
  }
  return ((*value >> (*bit & 31u)) & 1u) != 0;
}

// True if inst may reach VGPRs through M0-relative or GPR-index addressing,
// which explicit operands do not show.
[[nodiscard]] bool may_access_vgprs_indirectly(const Instruction &inst,
                                               std::span<const uint8_t> text,
                                               rocjitsu::IsaFamily arch) {
  if ((inst.flags() & (RELATIVE_VGPR_SOURCE | RELATIVE_VGPR_DESTINATION)) != 0) {
    return true;
  }
  return may_enable_gpr_indexing(inst, text, arch);
}

} // namespace

bool may_enable_gpr_indexing(const Instruction &inst, std::span<const uint8_t> text,
                             rocjitsu::IsaFamily arch, std::optional<uint64_t> instruction_offset) {
  if (!isa_properties(arch).mode_has_gpr_idx_en) {
    return false;
  }
  if (inst.amdgpu_operation() == amdgpu::Operation::S_SET_GPR_IDX_ON) {
    return true;
  }
  return mode_bit_write(inst, text, 27, instruction_offset.value_or(inst.src_loc()))
      .value_or(false);
}

bool may_enable_vskip(const Instruction &inst, std::span<const uint8_t> text,
                      rocjitsu::IsaFamily arch, std::optional<uint64_t> instruction_offset) {
  return arch_is_cdna_4_or_lower(arch) &&
         vskip_write(inst, text, instruction_offset.value_or(inst.src_loc())).value_or(false);
}

LivenessAnalysis::LivenessAnalysis(UnavailableTag) : available_(false) {}

LivenessAnalysis LivenessAnalysis::unavailable() { return LivenessAnalysis(UnavailableTag{}); }

// Blocks are visited in scope order, so unreachable blocks still appear.
std::vector<const BasicBlock *> reverse_post_order(KernelBlockScope blocks) {
  std::vector<const BasicBlock *> postorder;
  std::unordered_set<const BasicBlock *> allowed;
  std::unordered_set<const BasicBlock *> visited;

  allowed.reserve(blocks.size());
  for (const BasicBlock *block : blocks) {
    if (block != nullptr) {
      allowed.insert(block);
    }
  }

  for (const BasicBlock *block : blocks) {
    if (block != nullptr) {
      dfs_reverse_post_order(*block, allowed, visited, postorder);
    }
  }

  std::ranges::reverse(postorder);
  return postorder;
}

namespace {

// Raises bound past operand if it names an allocatable ordinary SGPR.
void raise_sgpr_bound_for_operand(uint32_t &bound, const Operand *operand, uint8_t wave_size) {
  if (operand == nullptr) {
    return;
  }
  const auto ref = operand->to_register_ref();
  if (!ref || ref->cls != RegClass::SGPR) {
    return;
  }
  if (ref->index >= REGISTER_SET_ALLOCATABLE_SGPRS) {
    return;
  }
  const RegisterRef sized = wave_sized_register(*operand, *ref, wave_size);
  bound = std::max<uint32_t>(bound, static_cast<uint32_t>(sized.index) + sized.width);
}

} // namespace

// Syntactic scan over explicit operands; see liveness.h for what is excluded.
uint32_t explicit_ordinary_sgpr_bound(KernelBlockScope blocks, uint8_t wave_size) {
  uint32_t bound = 0;
  for (BasicBlock *block : blocks) {
    if (block == nullptr) {
      continue;
    }
    for (const Instruction &inst : block->instructions()) {
      for (int i = 0; i < inst.num_src_operands(); ++i) {
        raise_sgpr_bound_for_operand(bound, inst.src_operand(i), wave_size);
      }
      for (int i = 0; i < inst.num_dst_operands(); ++i) {
        raise_sgpr_bound_for_operand(bound, inst.dst_operand(i), wave_size);
      }
    }
  }
  return bound;
}

bool accesses_sgprs_indirectly_via_movrel(KernelBlockScope blocks) {
  for (BasicBlock *block : blocks) {
    if (block == nullptr) {
      continue;
    }
    for (const Instruction &inst : block->instructions()) {
      if (is_sgpr_movrel(inst)) {
        return true;
      }
    }
  }
  return false;
}

LivenessAnalysis::LivenessAnalysis(KernelBlockScope blocks, uint8_t wave_size,
                                   std::unique_ptr<ExecMaskAnalysis> exec,
                                   LivenessAnalysisOptions options,
                                   std::span<const ScopedCfgEdge> extra_edges, uint64_t cpu_flags)
    : cpu_flags_(cpu_flags) {
  assert(wave_size == 32 || wave_size == 64);
  assert((!exec || exec->wave_size() == wave_size) &&
         "the EXEC analysis must be computed for the same wave size");
  min_free_vgpr_ = options.min_free_vgpr;
  max_free_vgpr_ =
      static_cast<uint16_t>(std::min<size_t>(options.max_free_vgpr, REGISTER_SET_MAX_VGPRS));
  // The flag is inert when an ExecMaskAnalysis is supplied, which would silently
  // give a caller that set it the conservative answer instead.
  assert(!(exec && options.exec_masked_defs_kill) &&
         "exec_masked_defs_kill has no effect alongside an ExecMaskAnalysis");
  exec_masked_defs_kill_ = options.exec_masked_defs_kill;
  tracks_vskip_ =
      options.arch == rocjitsu::IsaFamily::Invalid || arch_is_cdna_4_or_lower(options.arch);
  wave_size_ = wave_size;
  // Own the EXEC-state analysis; the backward dataflow is deferred to the first
  // query (ensure_analyzed), which consults it for kills. May be null: kills then
  // treat every EXEC-masked vector def as `Unknown` (conservative, never a kill)
  // unless exec_masked_defs_kill declared the scope runs under one mask.
  exec_ = std::move(exec);
  deferred_blocks_.assign(blocks.begin(), blocks.end());
  scoped_blocks_.reserve(blocks.size());
  for (const BasicBlock *block : blocks) {
    if (block != nullptr) {
      scoped_blocks_.insert(block);
    }
  }
  deferred_extra_edges_.assign(extra_edges.begin(), extra_edges.end());
  vskip_clear_entry_blocks_.insert(options.vskip_clear_entry_blocks.begin(),
                                   options.vskip_clear_entry_blocks.end());
  vskip_entry_blocks_ = vskip_clear_entry_blocks_;
  if (options.entry_block != nullptr) {
    vskip_entry_blocks_.insert(options.entry_block);
  }
  vskip_entry_blocks_.insert(options.additional_entry_blocks.begin(),
                             options.additional_entry_blocks.end());
  deferred_live_before_instructions_.assign(options.live_before_instructions.begin(),
                                            options.live_before_instructions.end());
  deferred_restrict_live_before_to_instructions_ = options.restrict_live_before_to_instructions;

  const KernelBlockScope deferred_scope(deferred_blocks_);
  if (options.arch == rocjitsu::IsaFamily::Cdna5 && options.entry_block != nullptr) {
    const IsaTargetRegistry &registry = default_isa_target_registry();
    const IsaTargetDescriptor *architecture = registry.find(options.arch);
    const IsaTargetDescriptor *target_architecture = registry.find(options.target);
    const IsaTargetBinding *target =
        target_architecture != nullptr && target_architecture->family == options.arch
            ? registry.find_target(options.target)
            : nullptr;
    if (target == nullptr && architecture != nullptr) {
      target = registry.find_default_target(*architecture);
    }
    gfx1250_vgpr_msb_ = std::make_unique<Gfx1250VgprMsbAnalysis>(
        deferred_scope, options.entry_block, deferred_extra_edges_, options.text,
        options.additional_entry_blocks,
        target != nullptr && target->capabilities.setreg_vgpr_msb_fixup);
  }
  collect_global_register_usage(deferred_scope, options.text, options.arch,
                                options.additional_uses);
}

LivenessAnalysis::~LivenessAnalysis() = default;
LivenessAnalysis::LivenessAnalysis(LivenessAnalysis &&) noexcept = default;
LivenessAnalysis &LivenessAnalysis::operator=(LivenessAnalysis &&) noexcept = default;

Result LivenessAnalysis::require_available() const {
  return available_ ? Result::success() : Result::failure();
}

Result LivenessAnalysis::ensure_analyzed() const {
  if (require_available().failed()) {
    return Result::failure();
  }
  if (analyzed_) {
    return Result::success();
  }

  analyze(KernelBlockScope(deferred_blocks_), deferred_restrict_live_before_to_instructions_,
          deferred_live_before_instructions_, deferred_extra_edges_);
  analyzed_ = true;
  return Result::success();
}

void LivenessAnalysis::collect_global_register_usage(
    KernelBlockScope blocks, std::span<const uint8_t> text, rocjitsu::IsaFamily arch,
    std::span<const AdditionalRegisterUse> additional_uses) {
  std::unordered_map<const Instruction *, RegisterSet> requested_before_uses;
  std::unordered_map<const Instruction *, RegisterSet> requested_after_uses;
  for (const AdditionalRegisterUse &use : additional_uses) {
    const RegisterSet ordinary = use.registers.ordinary_only();
    if (use.instruction == nullptr || ordinary.none()) {
      continue;
    }
    std::unordered_map<const Instruction *, RegisterSet> &requested =
        use.after_instruction ? requested_after_uses : requested_before_uses;
    requested[use.instruction] |= ordinary;
  }
  for (BasicBlock *block : blocks) {
    if (block == nullptr) {
      continue;
    }
    for (const Instruction &inst : block->instructions()) {
      tracks_vskip_ |= inst.is_vskip_affected();
      const std::optional<bool> write = (inst.flags() & INDIRECT_CALL)
                                            ? std::optional<bool>(true)
                                            : vskip_write(inst, text, inst.src_loc());
      if (write) {
        vskip_writes_.emplace(&inst, *write);
      }
      if (is_sgpr_movrel(inst)) {
        global_sgpr_usage_is_complete_ = false;
      }
      if (may_access_vgprs_indirectly(inst, text, arch)) {
        global_vgpr_usage_is_complete_ = false;
      }

      const InstDefUse accesses(inst, wave_size_, gfx1250_vgpr_msb_.get(),
                                UnknownVgprDefPolicy::ExpandAll);
      globally_used_registers_ |= accesses.defs.ordinary_only();
      globally_used_registers_ |= accesses.uses.ordinary_only();
      const std::unordered_map<const Instruction *, RegisterSet>::const_iterator before =
          requested_before_uses.find(&inst);
      if (before != requested_before_uses.end()) {
        additional_uses_before_.emplace(&inst, before->second);
        globally_used_registers_ |= before->second;
      }
      const std::unordered_map<const Instruction *, RegisterSet>::const_iterator after =
          requested_after_uses.find(&inst);
      if (after != requested_after_uses.end()) {
        additional_uses_after_.emplace(&inst, after->second);
        globally_used_registers_ |= after->second;
      }
    }
  }
}

void LivenessAnalysis::analyze(KernelBlockScope blocks, bool restrict_live_before_to_instructions,
                               std::span<const Instruction *const> live_before_instructions,
                               std::span<const ScopedCfgEdge> extra_edges) const {
  liveness_.resize(blocks.size());
  block_index_.reserve(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i] != nullptr) {
      block_index_.emplace(blocks[i], i);
    }
  }

  // Without an EXEC-state analysis, treat every program point as `Unknown` so
  // kill_defs never promotes an EXEC-masked vector def to a kill, unless the
  // caller declared the whole scope runs under one mask (exec_masked_defs_kill).
  const auto exec_before = [this](const Instruction &inst) {
    if (exec_) {
      return exec_->before(inst);
    }
    return exec_masked_defs_kill_ ? ExecState::Full : ExecState::Unknown;
  };

  const bool filter_live_before = restrict_live_before_to_instructions;
  std::unordered_set<const Instruction *> requested_live_before;
  if (filter_live_before) {
    requested_live_before.reserve(live_before_instructions.size());
    for (const Instruction *inst : live_before_instructions) {
      if (inst != nullptr) {
        requested_live_before.insert(inst);
      }
    }
    live_before_.reserve(requested_live_before.size());
  }
  std::vector<size_t> requested_live_before_by_block;
  if (filter_live_before) {
    requested_live_before_by_block.resize(blocks.size());
  }

  std::vector<std::vector<size_t>> successors(blocks.size());
  std::vector<std::vector<size_t>> predecessors(blocks.size());
  auto add_edge = [&](const BasicBlock *from, const BasicBlock *to) {
    auto from_it = block_index_.find(from);
    auto to_it = block_index_.find(to);
    if (from_it == block_index_.end() || to_it == block_index_.end()) {
      return;
    }
    auto &succs = successors[from_it->second];
    if (std::ranges::find(succs, to_it->second) != succs.end()) {
      return;
    }
    succs.push_back(to_it->second);
    predecessors[to_it->second].push_back(from_it->second);
  };

  for (const BasicBlock *block : blocks) {
    if (block == nullptr) {
      continue;
    }
    for (const BasicBlock *succ : block->successors()) {
      add_edge(block, succ);
    }
  }
  for (const ScopedCfgEdge &edge : extra_edges) {
    add_edge(edge.from, edge.to);
  }

  if (tracks_vskip_) {
    // This forward may-be-set proof uses exactly the graph of the backward
    // analysis. Arbitrary/external entries are unknown; dispatch-clear seeds
    // contribute a clear incoming path without overriding loop backedges.
    std::vector<bool> unknown_entry(blocks.size(), false);
    std::vector<bool> reached(blocks.size(), false);
    std::vector<std::optional<bool>> effects(blocks.size());
    std::deque<size_t> pending;
    for (const ScopedCfgEdge &edge : extra_edges) {
      const std::unordered_map<const BasicBlock *, size_t>::const_iterator target =
          block_index_.find(edge.to);
      if (target != block_index_.end() && !block_index_.contains(edge.from)) {
        unknown_entry[target->second] = true;
      }
    }
    for (size_t i = 0; i < blocks.size(); ++i) {
      const BasicBlock *block = blocks[i];
      if (block == nullptr) {
        continue;
      }
      // The scope projects away original predecessors, such as padding before
      // a copied probe body. Only explicitly supplied outside edges introduce
      // unknown incoming state in addition to this scope's entry contract.
      bool outside_predecessor = unknown_entry[i];
      const bool entry = predecessors[i].empty() || vskip_entry_blocks_.contains(block);
      unknown_entry[i] =
          outside_predecessor || (entry && !vskip_clear_entry_blocks_.contains(block));
      if (entry || outside_predecessor) {
        reached[i] = true;
        pending.push_back(i);
      }
      for (const Instruction &inst : block->instructions()) {
        const std::unordered_map<const Instruction *, bool>::const_iterator write =
            vskip_writes_.find(&inst);
        if (write != vskip_writes_.end()) {
          effects[i] = write->second;
        }
      }
    }
    while (!pending.empty()) {
      const size_t i = pending.front();
      pending.pop_front();
      for (size_t succ : successors[i]) {
        if (!reached[succ]) {
          reached[succ] = true;
          pending.push_back(succ);
        }
      }
    }
    // Disconnected cycles have no proven entry state. Do not invent a clear
    // state merely because their fixed point has no incoming edge.
    std::vector<bool> before(blocks.size(), false);
    std::vector<bool> after(blocks.size(), false);
    std::vector<bool> queued(blocks.size(), true);
    for (size_t i = 0; i < blocks.size(); ++i) {
      unknown_entry[i] = unknown_entry[i] || !reached[i];
      pending.push_back(i);
    }
    while (!pending.empty()) {
      const size_t i = pending.front();
      pending.pop_front();
      queued[i] = false;
      bool may_skip = unknown_entry[i];
      for (size_t pred : predecessors[i]) {
        may_skip = may_skip || after[pred];
      }
      before[i] = may_skip;
      const bool out = effects[i].value_or(may_skip);
      if (out == after[i]) {
        continue;
      }
      after[i] = out;
      for (size_t succ : successors[i]) {
        if (!queued[succ]) {
          queued[succ] = true;
          pending.push_back(succ);
        }
      }
    }
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i] == nullptr) {
        continue;
      }
      bool may_skip = before[i];
      for (const Instruction &inst : blocks[i]->instructions()) {
        if (!may_skip) {
          vskip_clear_before_.insert(&inst);
        }
        const std::unordered_map<const Instruction *, bool>::const_iterator write =
            vskip_writes_.find(&inst);
        if (write != vskip_writes_.end()) {
          may_skip = write->second;
        }
      }
    }
  }

  const auto may_skip = [this](const Instruction &inst) {
    return inst.is_vskip_affected() && !vskip_clear_before_.contains(&inst);
  };

  // Compute each block's local transfer function before iterating across CFG
  // edges. `gen` keeps only uses that occur before a local definition, because
  // later uses are satisfied inside the block. `kill` is every local def.
  size_t instruction_count = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto *block = blocks[i];
    if (block == nullptr) {
      continue;
    }
    auto &state = liveness_[i];
    for (const auto &inst : block->instructions()) {
      ++instruction_count;
      if (filter_live_before && requested_live_before.contains(&inst)) {
        ++requested_live_before_by_block[i];
      }
      InstDefUse du(inst, wave_size_, gfx1250_vgpr_msb_.get());
      RegisterSet kills = kill_defs(du, exec_before(inst), may_skip(inst));
      state.gen.add_difference<RegisterSet::Portion::Ordinary>(du.uses, state.kill);
      const std::unordered_map<const Instruction *, RegisterSet>::const_iterator before =
          additional_uses_before_.find(&inst);
      if (before != additional_uses_before_.end()) {
        state.gen.add_difference(before->second, state.kill);
      }
      state.kill |= kills;
      const std::unordered_map<const Instruction *, RegisterSet>::const_iterator after =
          additional_uses_after_.find(&inst);
      if (after != additional_uses_after_.end()) {
        state.gen.add_difference(after->second, state.kill);
      }
    }
  }
  if (!filter_live_before) {
    live_before_.reserve(instruction_count);
  }

  std::deque<size_t> worklist;
  std::vector<bool> in_worklist(blocks.size(), false);
  auto enqueue = [&](size_t idx) {
    if (idx >= in_worklist.size() || in_worklist[idx]) {
      return;
    }
    in_worklist[idx] = true;
    worklist.push_back(idx);
  };

  for (size_t idx = 0; idx < blocks.size(); ++idx) {
    enqueue(idx);
  }

  // liveness_ no longer grows: cache source pointers once, not on each worklist visit.
  auto *const states = liveness_.data();
  size_t edge_count = 0;
  for (const auto &edges : successors) {
    edge_count += edges.size();
  }
  std::vector<const uint64_t *> successor_words;
  successor_words.reserve(edge_count);
  std::vector<size_t> successor_offsets(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    successor_offsets[i] = successor_words.size();
    for (size_t succ : successors[i]) {
      successor_words.push_back(states[succ].live_in.bit_words().data());
    }
  }
  const uint64_t cpu_flags = cpu_flags_;

  while (!worklist.empty()) {
    const size_t idx = worklist.front();
    worklist.pop_front();
    in_worklist[idx] = false;

    const BasicBlock *block = blocks[idx];
    if (block == nullptr) {
      continue;
    }

    auto &state = states[idx];
    const int successor_count = static_cast<int>(successors[idx].size());
    const uint64_t *const *sources =
        successor_count == 0 ? nullptr : successor_words.data() + successor_offsets[idx];
    if (rj_internal_array_update_liveness_u64(
            cpu_flags, state.live_in.bit_words().data(), state.live_out.bit_words().data(),
            state.kill.bit_words().data(), state.gen.bit_words().data(), sources, successor_count,
            static_cast<int>(state.live_in.bit_words().size()))) {
      for (size_t pred_idx : predecessors[idx]) {
        enqueue(pred_idx);
      }
    }
  }

  // Materialize live-before for instruction-level queries. The transfer
  // function is intentionally applied per instruction, so read-modify-write
  // instructions keep their source register live before the instruction even
  // when the same register is also defined by the instruction.
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto *block = blocks[i];
    if (block == nullptr) {
      continue;
    }
    if (filter_live_before && requested_live_before_by_block[i] == 0) {
      continue;
    }
    RegisterSet live = liveness_[i].live_out;
    size_t remaining_requested = filter_live_before ? requested_live_before_by_block[i] : 0;
    auto &insts = block->instructions();
    for (auto it = insts.end(); it != insts.begin();) {
      --it;
      const Instruction *inst = &*it;
      InstDefUse du(*inst, wave_size_, gfx1250_vgpr_msb_.get());
      RegisterSet kills = kill_defs(du, exec_before(*inst), may_skip(*inst));
      const std::unordered_map<const Instruction *, RegisterSet>::const_iterator after =
          additional_uses_after_.find(inst);
      if (after != additional_uses_after_.end()) {
        live |= after->second;
      }
      live.apply_ordinary_transfer(kills, du.uses);
      const std::unordered_map<const Instruction *, RegisterSet>::const_iterator before =
          additional_uses_before_.find(inst);
      if (before != additional_uses_before_.end()) {
        live |= before->second;
      }
      if (!filter_live_before || requested_live_before.contains(inst)) {
        live_before_.emplace(inst, live);
        if (filter_live_before && --remaining_requested == 0) {
          break;
        }
      }
    }
  }
}

FailureOr<const BlockLiveness *> LivenessAnalysis::block_liveness(const BasicBlock &block) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  auto it = block_index_.find(&block);
  assert(it != block_index_.end() && "block_liveness: block was not part of this analysis");
  // analyze() indexes the constructor's blocks into the equally sized liveness_ vector.
  return &liveness_[it->second];
}

FailureOr<bool> LivenessAnalysis::has_live_before(const Instruction &inst) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  return live_before_.contains(&inst);
}

FailureOr<const RegisterSet *> LivenessAnalysis::live_before(const Instruction &inst) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  auto it = live_before_.find(&inst);
  return it != live_before_.end() ? &it->second : &empty_;
}

FailureOr<bool> LivenessAnalysis::is_live_before(const Instruction &inst, RegisterRef ref) const {
  auto maybe_live = live_before(inst);
  if (maybe_live.failed()) {
    return Result::failure();
  }
  return maybe_live.value()->contains(ref);
}

FailureOr<std::optional<uint8_t>>
LivenessAnalysis::vgpr_msb_bank_before(const Instruction &inst, amdgpu::VgprMsbRole role) const {
  if (require_available().failed()) {
    return Result::failure();
  }
  if (gfx1250_vgpr_msb_ == nullptr) {
    return std::optional<uint8_t>{};
  }
  return gfx1250_vgpr_msb_->bank_before(inst, role);
}

FailureOr<bool> LivenessAnalysis::global_vgpr_usage_is_complete() const {
  if (require_available().failed()) {
    return Result::failure();
  }
  return global_vgpr_usage_is_complete_;
}

FailureOr<bool> LivenessAnalysis::global_sgpr_usage_is_complete() const {
  if (require_available().failed()) {
    return Result::failure();
  }
  return global_sgpr_usage_is_complete_;
}

FailureOr<bool> LivenessAnalysis::vskip_clear_before(const Instruction &inst) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  return scoped_blocks_.contains(inst.parent()) &&
         (!tracks_vskip_ || vskip_clear_before_.contains(&inst));
}

FailureOr<std::optional<uint16_t>>
LivenessAnalysis::find_globally_unused_sgpr_pair(const Instruction *inst) const {
  if (require_available().failed()) {
    return Result::failure();
  }
  if (!global_sgpr_usage_is_complete_ || !inst || !scoped_blocks_.contains(inst->parent())) {
    return std::optional<uint16_t>{};
  }
  return rocjitsu::find_free_sgpr_pair(globally_used_registers_, REGISTER_SET_ALLOCATABLE_SGPRS, 0,
                                       cpu_flags_);
}

FailureOr<std::optional<uint16_t>>
LivenessAnalysis::find_globally_unused_vgpr_run(const Instruction *inst, uint16_t count,
                                                uint16_t search_start, uint16_t base_alignment,
                                                uint16_t available_count) const {
  if (require_available().failed()) {
    return Result::failure();
  }
  if (inst == nullptr || !global_vgpr_usage_is_complete_ ||
      !scoped_blocks_.contains(inst->parent()) || !run_width_is_nameable(count)) {
    return std::optional<uint16_t>{};
  }
  // min_free_vgpr_ is an allocation floor, not a dataflow fact; max_free_vgpr_
  // is the destination-encoding ceiling. The caller's available_count narrows
  // the latter to what the current descriptor allocation actually owns.
  const auto first_candidate =
      static_cast<uint16_t>(std::max<size_t>(search_start, min_free_vgpr_));
  const auto limit = static_cast<uint32_t>(std::min<size_t>(available_count, max_free_vgpr_));
  return rocjitsu::find_free_run(globally_used_registers_, RegClass::VGPR,
                                 static_cast<uint8_t>(count), first_candidate, base_alignment,
                                 limit, cpu_flags_);
}

FailureOr<std::optional<uint16_t>> LivenessAnalysis::find_free_run(const Instruction *inst,
                                                                   uint16_t count,
                                                                   uint16_t search_start,
                                                                   uint16_t base_alignment) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  auto live_it = live_before_.find(inst);
  if (live_it == live_before_.end() || !run_width_is_nameable(count)) {
    return std::optional<uint16_t>{};
  }

  const auto first_candidate =
      static_cast<uint16_t>(std::max<size_t>(search_start, min_free_vgpr_));
  return rocjitsu::find_free_run(live_it->second, RegClass::VGPR, static_cast<uint8_t>(count),
                                 first_candidate, base_alignment, max_free_vgpr_, cpu_flags_);
}

FailureOr<std::optional<uint16_t>>
LivenessAnalysis::find_free_sgpr_pair(const Instruction *inst, uint16_t search_start) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  auto live_it = live_before_.find(inst);
  if (live_it == live_before_.end()) {
    return std::optional<uint16_t>{};
  }

  return rocjitsu::find_free_sgpr_pair(live_it->second, REGISTER_SET_ALLOCATABLE_SGPRS,
                                       search_start, cpu_flags_);
}

FailureOr<std::optional<uint16_t>> LivenessAnalysis::find_free_sgpr(const Instruction *inst,
                                                                    uint16_t search_start) const {
  if (ensure_analyzed().failed()) {
    return Result::failure();
  }
  auto live_it = live_before_.find(inst);
  if (live_it == live_before_.end()) {
    return std::optional<uint16_t>{};
  }

  // Only normal SGPRs that are valid across supported families are candidates
  // for temporary allocation, which is what REGISTER_SET_ALLOCATABLE_SGPRS
  // bounds here and in find_free_sgpr_pair().
  return rocjitsu::find_free_sgpr(live_it->second, REGISTER_SET_ALLOCATABLE_SGPRS, search_start,
                                  cpu_flags_);
}

} // namespace rocjitsu
