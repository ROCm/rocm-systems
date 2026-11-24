// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/kernel_scope.h"

#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/isa/instruction.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string_view>

namespace rocjitsu {

BlockOffsetIndex build_block_offset_index(const std::vector<std::unique_ptr<BasicBlock>> &blocks) {
  BlockOffsetIndex index;
  index.reserve(blocks.size());
  for (const auto &block : blocks) {
    if (block != nullptr)
      index.emplace_back(block->start_offset(), block.get());
  }
  std::ranges::sort(index, {}, &std::pair<uint64_t, BasicBlock *>::first);
  return index;
}

BlockPositionIndex
build_block_position_index(const std::vector<std::unique_ptr<BasicBlock>> &blocks) {
  BlockPositionIndex index;
  index.reserve(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i] != nullptr)
      index.emplace(blocks[i].get(), i);
  }
  return index;
}

BasicBlock *block_for_offset(const BlockOffsetIndex &index, uint64_t offset) {
  auto it = std::ranges::upper_bound(index, offset, std::less<>{},
                                     &std::pair<uint64_t, BasicBlock *>::first);
  if (it == index.begin())
    return nullptr;
  --it;

  BasicBlock *block = it->second;
  if (block == nullptr || offset >= block->end_offset())
    return nullptr;
  return block;
}

std::vector<BasicBlock *> reachable_kernel_blocks(
    const std::vector<std::unique_ptr<BasicBlock>> &blocks, const BlockOffsetIndex &block_index,
    const BlockPositionIndex &block_positions, BasicBlock &entry, const KernelScopeSpec &spec) {
  std::vector<uint8_t> reachable(blocks.size(), 0);
  std::vector<size_t> reached_indices;
  std::vector<size_t> stack;
  auto push_block = [&](BasicBlock *block) {
    auto it = block_positions.find(block);
    if (it != block_positions.end())
      stack.push_back(it->second);
  };
  push_block(&entry);
  for (const uint64_t own_entry : spec.own_entries) {
    if (own_entry == entry.start_offset())
      continue;
    if (BasicBlock *extra_entry = block_for_offset(block_index, own_entry);
        extra_entry != nullptr && extra_entry != &entry) {
      push_block(extra_entry);
    }
  }

  while (!stack.empty()) {
    const size_t block_idx = stack.back();
    stack.pop_back();
    if (block_idx >= blocks.size() || reachable[block_idx])
      continue;
    reachable[block_idx] = 1;
    reached_indices.push_back(block_idx);
    BasicBlock *block = blocks[block_idx].get();
    assert(block != nullptr && "reachable walk stack should contain only decoded blocks");

    for (BasicBlock *succ : block->successors()) {
      assert(succ != nullptr && "BasicBlock successors should never be null");
      if (!spec.own_entries.contains(succ->start_offset()) &&
          spec.kernel_entries.contains(succ->start_offset()))
        continue;
      push_block(succ);
    }
    // Ordinary CFG successors describe control that always follows from the
    // current program counter: fallthroughs, conditional targets, direct branch
    // targets, and recovered non-returning setpc targets. Call edges are tracked
    // separately because a shared callee block can return to different
    // continuations depending on which call site entered it. Reachability for
    // translation still has to include the callee body, but later liveness gets
    // explicit call/return edges rather than treating every possible return as a
    // global CFG successor.
    for (const BasicBlock::CallEdge &call : block->call_edges()) {
      BasicBlock *callee = call.callee;
      assert(callee != nullptr && "BasicBlock call edges should always have a callee");
      // A body whose address is taken is emitted exactly once, as an adopted root, and every
      // pointer to it names that one copy. Cloning it into each caller's scope would put the same
      // source offset at several placements and leave relocate_relative_text_addends() choosing
      // between them -- which is the reasoning kernel_translation_scopes() already documents for
      // adopted roots, applied here to the callees a relocation-table dispatch reaches.
      //
      // Not doing so is a divergence, not merely waste: the addend is rewritten to the canonical
      // clone, so a later translation gives every dispatch site a call edge to a clone owned by
      // some other scope, which that scope then clones again. Each pass adds another copy.
      //
      // Only the indirect edges may be dropped. A direct s_call_b64 to the same body leaves a
      // BranchFixup naming that source offset in this scope, and patch_direct_branch_fixups()
      // resolves it against the kernel-local layout, so dropping the body makes that call
      // unresolvable. Nothing rewrites a direct call through the addend, so a local clone cannot
      // create the placement ambiguity the indirect case has.
      const bool address_taken_indirect_callee =
          call.kind == BasicBlock::CallEdgeKind::IndirectSwapPc &&
          spec.address_taken_entries.contains(callee->start_offset());
      if (!spec.own_entries.contains(callee->start_offset()) &&
          (spec.kernel_entries.contains(callee->start_offset()) || address_taken_indirect_callee))
        continue;
      push_block(callee);
    }
  }

  std::ranges::sort(reached_indices);
  std::vector<BasicBlock *> ordered;
  ordered.reserve(reached_indices.size());
  for (size_t block_idx : reached_indices) {
    if (blocks[block_idx])
      ordered.push_back(blocks[block_idx].get());
  }
  return ordered;
}

namespace {

std::optional<uint16_t> pc_flow_sgpr(const Operand *operand, uint8_t width) {
  if (operand == nullptr)
    return std::nullopt;
  const std::optional<RegisterRef> ref = operand->to_register_ref();
  if (!ref || ref->cls != RegClass::SGPR || ref->width != width ||
      uint32_t{ref->index} + width > REGISTER_SET_ALLOCATABLE_SGPRS)
    return std::nullopt;
  return ref->index;
}

bool pc_flow_constant(const Operand *operand, uint64_t expected) {
  return operand != nullptr && operand->const_value() == expected;
}

std::optional<uint16_t> pc_flow_return_pair(const Instruction *inst) {
  if (inst == nullptr || inst->amdgpu_operation() != amdgpu::Operation::S_SET_PC_I64 ||
      inst->size() != sizeof(uint32_t))
    return std::nullopt;
  return pc_flow_sgpr(inst->src_operand(0), 2);
}

struct PcFlowLeaf {
  std::unordered_set<const BasicBlock *> blocks;
  std::vector<const BasicBlock *> returns;
};

} // namespace

Result qualify_closed_kernel_pc_flow(std::span<BasicBlock *const> scope, const BasicBlock &entry,
                                     std::span<const uint64_t> hardware_entries,
                                     rj_code_target_id_t target,
                                     const util::DiagnosticEmitter &emit_error) {
  const auto reject = [&](std::string_view message, uint64_t offset) -> Result {
    return emit_error.emit() << "closed kernel PC flow at .text+" << offset << ": " << message;
  };
  if (target != ROCJITSU_CODE_TARGET_GFX1250)
    return reject("computed control flow is qualified only for gfx1250", entry.start_offset());
  std::unordered_set<const BasicBlock *> allowed;
  std::map<uint64_t, const BasicBlock *> block_starts;
  std::map<uint64_t, const Instruction *> instructions;
  std::unordered_map<const Instruction *, const BasicBlock *> instruction_blocks;
  std::map<uint64_t, const PcAddressBuilder *> builders;
  std::unordered_map<const BasicBlock *, std::vector<const BasicBlock *>> edges;
  for (const BasicBlock *block : scope) {
    if (block == nullptr || !allowed.insert(block).second ||
        !block_starts.emplace(block->start_offset(), block).second)
      return reject("scope contains a null or duplicate block", entry.start_offset());
    if (block != &entry &&
        std::ranges::find(hardware_entries, block->start_offset()) != hardware_entries.end())
      return reject("scope enters another hardware entry", block->start_offset());
    if (block->has_implicit_terminator())
      return reject("scope has an implicit terminator", block->start_offset());
    for (const Instruction &inst : block->instructions()) {
      if (!instructions.emplace(inst.src_loc(), &inst).second)
        return reject("scope repeats an instruction", inst.src_loc());
      instruction_blocks.emplace(&inst, block);
      if ((inst.flags() & (RELATIVE_SGPR_SOURCE | RELATIVE_SGPR_DESTINATION | SOFTWARE_TRAP)) != 0)
        return reject("relative scalar access or trap is not qualified", inst.src_loc());
    }
    for (const PcAddressBuilder &builder : block->static_pc_address_builders())
      if (!builders.emplace(builder.source_getpc_offset, &builder).second)
        return reject("scope repeats a PC materialization", builder.source_getpc_offset);
  }
  if (!allowed.contains(&entry) ||
      std::ranges::find(hardware_entries, entry.start_offset()) == hardware_entries.end())
    return reject("scope does not contain its declared hardware entry", entry.start_offset());
  for (const BasicBlock *block : scope)
    for (const BasicBlock *successor : block->successors()) {
      if (!allowed.contains(successor))
        return reject("ordinary successor leaves the scope", block->start_offset());
      edges[block].push_back(successor);
    }

  std::unordered_map<const Instruction *, RegisterSet> arithmetic_reads;
  std::unordered_map<const Instruction *, RegisterSet> address_seeds;
  std::unordered_map<const Instruction *, RegisterSet> control_reads;
  std::unordered_map<const Instruction *, RegisterSet> link_seeds;
  size_t materializations = 0;
  for (const auto &[offset, inst] : instructions) {
    if (inst->amdgpu_operation() != amdgpu::Operation::S_GET_PC_I64)
      continue;
    ++materializations;
    const std::optional<uint16_t> pair = pc_flow_sgpr(inst->dst_operand(0), 2);
    const std::map<uint64_t, const PcAddressBuilder *>::const_iterator builder_it =
        builders.find(offset);
    if (!pair || (*pair & 1u) != 0 || builder_it == builders.end())
      return reject("get-PC has no qualified pair or builder", offset);
    const PcAddressBuilder &builder = *builder_it->second;
    if (!builder.resolved || builder.poisoned || !builder.contiguous ||
        builder.source_sreg != *pair || builder.source_target_offset < 0 ||
        !block_starts.contains(static_cast<uint64_t>(builder.source_target_offset)) ||
        builder.source_recovery_begin_offset != offset + inst->size())
      return reject("get-PC builder is unresolved, noncontiguous or has a nonlocal target", offset);
    // Initial qualified arithmetic is the actual compiler's literal+4 idiom.
    // Check operand roles as well as the discovery range; arbitrary reads within
    // a known builder interval must not become a permission to expose addresses.
    std::map<uint64_t, const Instruction *>::const_iterator step =
        instructions.find(builder.source_recovery_begin_offset);
    std::array<const Instruction *, 3> chain = {};
    uint64_t next_offset = builder.source_recovery_begin_offset;
    for (const Instruction *&part : chain) {
      if (step == instructions.end() || step->first != next_offset)
        return reject("get-PC builder arithmetic is truncated", offset);
      part = step->second;
      if (instruction_blocks.at(part) != instruction_blocks.at(inst))
        return reject("control can enter a PC arithmetic chain after its get-PC", offset);
      next_offset += part->size();
      ++step;
    }
    const std::optional<uint16_t> temporary = pc_flow_sgpr(chain[0]->dst_operand(0), 1);
    if (!temporary || *temporary == *pair || *temporary == *pair + 1 ||
        chain[0]->amdgpu_operation() != amdgpu::Operation::S_ADD_CO_I32 ||
        chain[0]->src_operand(0) == nullptr || !chain[0]->src_operand(0)->const_value() ||
        !pc_flow_constant(chain[0]->src_operand(1), 4) ||
        chain[1]->amdgpu_operation() != amdgpu::Operation::S_ADD_CO_U32 ||
        pc_flow_sgpr(chain[1]->dst_operand(0), 1) != *pair ||
        pc_flow_sgpr(chain[1]->src_operand(0), 1) != *pair ||
        pc_flow_sgpr(chain[1]->src_operand(1), 1) != *temporary ||
        chain[2]->amdgpu_operation() != amdgpu::Operation::S_ADD_CO_CI_U32 ||
        pc_flow_sgpr(chain[2]->dst_operand(0), 1) != *pair + 1 ||
        pc_flow_sgpr(chain[2]->src_operand(0), 1) != *pair + 1 ||
        !pc_flow_constant(chain[2]->src_operand(1), 0) ||
        next_offset != builder.source_recovery_end_offset)
      return reject("get-PC arithmetic is outside the qualified literal chain", offset);
    const uint64_t literal = *chain[0]->src_operand(0)->const_value();
    if (literal > std::numeric_limits<uint32_t>::max())
      return reject("PC arithmetic literal is not a 32-bit addend", offset);
    const uint32_t delta = static_cast<uint32_t>(literal) + uint32_t{4};
    if (offset > std::numeric_limits<uint64_t>::max() - inst->size() - delta ||
        offset + inst->size() + delta != static_cast<uint64_t>(builder.source_target_offset))
      return reject("PC target disagrees with the actual unsigned low-add/carry arithmetic",
                    offset);
    RegisterSet pair_set;
    pair_set.expand({RegClass::SGPR, *pair, 2});
    address_seeds.emplace(inst, pair_set);
    for (const Instruction *part : chain)
      if (!arithmetic_reads.emplace(part, pair_set).second)
        return reject("PC arithmetic ranges overlap", part->src_loc());
  }
  if (builders.size() != materializations)
    return reject("PC builder inventory disagrees with decoded get-PC instructions",
                  entry.start_offset());

  std::map<std::pair<uint64_t, uint16_t>, PcFlowLeaf> leaves;
  std::unordered_set<const BasicBlock *> leaf_blocks;
  std::unordered_set<uint64_t> consumed_builders;
  for (const BasicBlock *block : scope) {
    const Instruction *term = block->terminator();
    const bool swap =
        term != nullptr && term->amdgpu_operation() == amdgpu::Operation::S_SWAP_PC_I64;
    const std::optional<uint16_t> destination =
        swap ? pc_flow_sgpr(term->dst_operand(0), 2) : std::nullopt;
    const std::optional<uint16_t> source =
        term == nullptr ? std::nullopt : pc_flow_sgpr(term->src_operand(0), 2);
    // Presence remains an admission condition below. Concrete fallback values
    // keep optional storage from crossing the guarded target/call branches.
    const uint16_t source_pair = source.value_or(0);
    const uint16_t destination_pair = destination.value_or(0);
    std::set<uint64_t> targets;
    for (const IndirectCallFixup &fixup : block->static_indirect_call_fixups()) {
      const std::map<uint64_t, const PcAddressBuilder *>::const_iterator producer =
          builders.find(fixup.source_getpc_offset);
      if (term == nullptr || !source || fixup.source_call_offset != term->src_loc() ||
          producer == builders.end() || fixup.source_incomplete ||
          !fixup.source_recovery_contiguous || !block_starts.contains(fixup.source_target_offset) ||
          fixup.source_call_sreg != source_pair ||
          fixup.source_builder_sreg != producer->second->source_sreg ||
          fixup.source_target_offset !=
              static_cast<uint64_t>(producer->second->source_target_offset) ||
          fixup.source_recovery_begin_offset != producer->second->source_recovery_begin_offset ||
          fixup.source_recovery_end_offset != producer->second->source_recovery_end_offset ||
          fixup.source_is_call != swap ||
          (swap && (!destination || fixup.source_return_sreg != destination_pair)))
        return reject("computed target set is incomplete or disagrees with its materialization",
                      block->start_offset());
      consumed_builders.insert(fixup.source_getpc_offset);
      targets.insert(fixup.source_target_offset);
    }
    if (!targets.empty()) {
      if (!swap && !pc_flow_return_pair(term))
        return reject("computed target consumer is not set-PC or swap-PC", block->start_offset());
      RegisterSet pair_set;
      pair_set.expand({RegClass::SGPR, source_pair, 2});
      control_reads.emplace(term, pair_set);
    }
    if (!swap) {
      if (!block->call_edges().empty())
        return reject("call edge has an unsupported instruction", block->start_offset());
      continue;
    }
    if (!destination || (destination_pair & 1u) != 0 || targets.empty() ||
        block->call_edges().size() != targets.size())
      return reject("swap-PC has no complete call/continuation set", block->start_offset());
    RegisterSet link_set;
    link_set.expand({RegClass::SGPR, destination_pair, 2});
    link_seeds.emplace(term, link_set);
    const BasicBlock *continuation = nullptr;
    std::set<uint64_t> call_targets;
    for (const BasicBlock::CallEdge &call : block->call_edges()) {
      if (call.kind != BasicBlock::CallEdgeKind::IndirectSwapPc || call.callee == nullptr ||
          call.continuation == nullptr || !allowed.contains(call.callee) ||
          !allowed.contains(call.continuation) || call.return_sreg != destination_pair ||
          call.source_call_offset != term->src_loc() ||
          (continuation != nullptr && continuation != call.continuation))
        return reject("swap-PC call edge leaves its scope or has an inconsistent link",
                      term->src_loc());
      continuation = call.continuation;
      call_targets.insert(call.callee->start_offset());
      const std::pair<uint64_t, uint16_t> key{call.callee->start_offset(), call.return_sreg};
      if (!leaves.contains(key)) {
        PcFlowLeaf leaf;
        std::unordered_map<const BasicBlock *, uint8_t> colors;
        std::unordered_map<const BasicBlock *, bool> finished;
        std::function<bool(const BasicBlock *, size_t)> inspect = [&](const BasicBlock *part,
                                                                      size_t depth) {
          if (depth > 256 || !allowed.contains(part) || colors[part] == 1 ||
              std::ranges::find(hardware_entries, part->start_offset()) != hardware_entries.end())
            return false;
          if (colors[part] == 2)
            return finished.at(part);
          colors[part] = 1;
          leaf.blocks.insert(part);
          bool closed = !part->has_implicit_terminator() && part->call_edges().empty();
          for (const Instruction &inst : part->instructions()) {
            const InstDefUse effects(inst, 32);
            if (effects.defs.intersects({RegClass::SGPR, call.return_sreg, 2}) ||
                (inst.flags() & (INDIRECT_CALL | RELATIVE_SGPR_SOURCE | RELATIVE_SGPR_DESTINATION)))
              closed = false;
          }
          const Instruction *last = part->terminator();
          if (pc_flow_return_pair(last) == call.return_sreg) {
            leaf.returns.push_back(part);
            closed &= part->successors().empty() &&
                      (part->successor_issue() == BasicBlock::SuccessorIssue::None ||
                       part->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow);
          } else {
            closed &=
                !part->successors().empty() &&
                part->successor_issue() == BasicBlock::SuccessorIssue::None &&
                (last == nullptr ||
                 (last->flags() & (INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR)) == 0);
            for (const BasicBlock *successor : part->successors()) {
              const bool child = inspect(successor, depth + 1);
              closed = child && closed;
            }
          }
          colors[part] = 2;
          finished[part] = closed;
          return closed;
        };
        if (!inspect(call.callee, 0))
          return reject("callee is nested, cyclic, deeper than 256 blocks, clobbers its link or "
                        "has a path without a matching return",
                        call.callee->start_offset());
        leaf_blocks.insert(leaf.blocks.begin(), leaf.blocks.end());
        leaves.emplace(key, std::move(leaf));
      }
      PcFlowLeaf &leaf = leaves.at(key);
      for (const BasicBlock *returned : leaf.returns) {
        control_reads[returned->terminator()] = link_set;
        edges[returned].push_back(call.continuation);
      }
      edges[block].push_back(call.callee);
    }
    if (call_targets != targets || continuation == nullptr ||
        continuation->start_offset() != block->end_offset())
      return reject("finite swap-PC targets disagree with its decoded call edges", term->src_loc());
    std::erase(edges[block], continuation);
  }
  if (consumed_builders.size() != builders.size())
    return reject("get-PC materialization has no qualified control consumer", entry.start_offset());

  // A callee cannot also be reached as ordinary main-kernel code: that path
  // would enter its return instruction without the call's hardware link seed.
  std::unordered_set<const BasicBlock *> ordinary_reachable;
  std::vector<const BasicBlock *> pending{&entry};
  while (!pending.empty()) {
    const BasicBlock *block = pending.back();
    pending.pop_back();
    if (!ordinary_reachable.insert(block).second)
      continue;
    if (leaf_blocks.contains(block))
      return reject("callee is reachable without its call link", block->start_offset());
    for (const BasicBlock *successor : block->successors())
      pending.push_back(successor);
  }
  for (const BasicBlock *block : scope) {
    const Instruction *term = block->terminator();
    const BasicBlock::SuccessorIssue issue = block->successor_issue();
    if (issue != BasicBlock::SuccessorIssue::None &&
        (issue != BasicBlock::SuccessorIssue::IndirectControlFlow || !control_reads.contains(term)))
      return reject("scope contains an unresolved control-flow issue", block->start_offset());
    for (const Instruction &inst : block->instructions()) {
      if ((inst.flags() & (INDIRECT_CALL | INDIRECT_BRANCH)) && !control_reads.contains(&inst))
        return reject("indirect transfer has no qualified target or return", inst.src_loc());
      if ((inst.flags() & WRITES_PC) && !is_program_path_terminator(inst) &&
          !inst.branch_offset_bytes() && !control_reads.contains(&inst))
        return reject("scope has an unknown PC writer", inst.src_loc());
    }
  }

  // Forward may-contain-code-address analysis, per SGPR word. A union join is
  // conservative across leaf return contexts. Copies and stores are rejected,
  // so no code-derived value can move to an untracked register or memory slot.
  std::unordered_map<const BasicBlock *, RegisterSet> incoming;
  incoming.emplace(&entry, RegisterSet{});
  pending = {&entry};
  while (!pending.empty()) {
    const BasicBlock *block = pending.back();
    pending.pop_back();
    RegisterSet tainted = incoming.at(block);
    for (const Instruction &inst : block->instructions()) {
      const InstDefUse effects(inst, 32);
      RegisterSet permitted;
      if (const std::unordered_map<const Instruction *, RegisterSet>::const_iterator found =
              arithmetic_reads.find(&inst);
          found != arithmetic_reads.end())
        permitted |= found->second;
      if (const std::unordered_map<const Instruction *, RegisterSet>::const_iterator found =
              control_reads.find(&inst);
          found != control_reads.end())
        permitted |= found->second;
      if (!((tainted & effects.uses) - permitted).none())
        return reject("code address or saved call link is observed as data", inst.src_loc());
      if (!effects.has_predicated_def)
        tainted -= effects.defs;
      if (const std::unordered_map<const Instruction *, RegisterSet>::const_iterator found =
              address_seeds.find(&inst);
          found != address_seeds.end())
        tainted |= found->second;
      if (const std::unordered_map<const Instruction *, RegisterSet>::const_iterator found =
              link_seeds.find(&inst);
          found != link_seeds.end())
        tainted |= found->second;
      if (const std::unordered_map<const Instruction *, RegisterSet>::const_iterator found =
              arithmetic_reads.find(&inst);
          found != arithmetic_reads.end())
        tainted |= effects.defs & found->second;
    }
    for (const BasicBlock *successor : edges[block]) {
      auto [found, inserted] = incoming.try_emplace(successor, tainted);
      const RegisterSet merged = found->second | tainted;
      if (inserted || merged != found->second) {
        found->second = merged;
        pending.push_back(successor);
      }
    }
  }
  if (incoming.size() != allowed.size())
    return reject("scope contains code outside the proven call/return graph", entry.start_offset());
  return Result::success();
}

} // namespace rocjitsu
