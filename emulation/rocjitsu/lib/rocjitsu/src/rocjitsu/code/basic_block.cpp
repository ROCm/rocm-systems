// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/indirect_branch_discovery.h"
#include "rocjitsu/code/code_object.h"
#include "rocjitsu/code/text_padding.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <cassert>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rocjitsu {

namespace {

// Exception returns write PC without an INDIRECT_BRANCH flag. Their
// successor is unknown. Trap entry retains its separate handler policy.
bool is_indirect_branch(const Instruction &inst) {
  constexpr uint64_t other_transfers =
      BRANCH | COND_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR | SOFTWARE_TRAP;
  return (inst.flags() & INDIRECT_BRANCH) ||
         ((inst.flags() & WRITES_PC) && !(inst.flags() & other_transfers));
}

bool is_block_terminator(const Instruction &inst, rocjitsu::IsaFamily arch,
                         bool trap_two_may_resume) {
  return is_program_path_terminator(inst, arch, !trap_two_may_resume) ||
         (trap_two_may_resume && is_software_trap_two(inst, arch)) ||
         (inst.flags() & (BRANCH | COND_BRANCH | INDIRECT_CALL)) || is_indirect_branch(inst);
}

bool has_no_static_successor(const Instruction &inst, rocjitsu::IsaFamily arch,
                             bool trap_two_may_resume) {
  // Indirect calls return to the fallthrough block; indirect branches do not
  // expose a statically-known successor in this local CFG, except for the
  // fallthrough of a fork or join.
  return is_program_path_terminator(inst, arch, !trap_two_may_resume) ||
         (is_indirect_branch(inst) && !indirect_branch_falls_through(inst));
}

bool is_unconditional_branch(const Instruction &inst) {
  return (inst.flags() & BRANCH) && !(inst.flags() & COND_BRANCH);
}

rj_code_target_id_t concrete_target(const CodeObject &co, rj_code_target_id_t selected_target) {
  if (selected_target != ROCJITSU_CODE_TARGET_INVALID) {
    return selected_target;
  }
  const auto *amdgpu_object = dynamic_cast<const AmdGpuCodeObject *>(&co);
  return amdgpu_object != nullptr ? amdgpu_object->target_id() : ROCJITSU_CODE_TARGET_INVALID;
}

uint32_t first_word(const Instruction &inst) {
  const uint32_t *raw = inst.raw_encoding();
  return raw == nullptr ? 0 : raw[0];
}

bool s_setpc_from_sreg(const Instruction &inst, uint32_t word, uint16_t ssrc0) {
  // gfx1250 renamed the scalar PC transfer without changing its role in the
  // call/return CFG. Accept both spellings; the raw source operand remains in
  // the low byte for the canonical one-word form.
  const amdgpu::Operation operation = inst.amdgpu_operation();
  if (inst.size() != sizeof(uint32_t) || (operation != amdgpu::Operation::S_SETPC_B64 &&
                                          operation != amdgpu::Operation::S_SET_PC_I64)) {
    return false;
  }
  return static_cast<uint16_t>(word & 0xffu) == ssrc0;
}

std::optional<uint16_t> s_call_sdst(const Instruction &inst, uint32_t word) {
  if (inst.size() != sizeof(uint32_t)) {
    return std::nullopt;
  }
  if ((inst.flags() & INDIRECT_CALL) == 0 || !inst.branch_offset_bytes()) {
    return std::nullopt;
  }
  return static_cast<uint16_t>((word >> 16) & 0x7fu);
}

enum class CallReturnClassification {
  Unknown,
  Returning,
  NonReturning,
};

struct DeferredCallTarget {
  BasicBlock::CallEdgeKind kind = BasicBlock::CallEdgeKind::IndirectSwapPc;
  BasicBlock *target = nullptr;
  uint64_t source_call_offset = 0;
};

struct DeferredCallSite {
  BasicBlock *source = nullptr;
  BasicBlock *continuation = nullptr;
  uint16_t return_sreg = 0;
  bool target_set_incomplete = false;
  std::vector<DeferredCallTarget> targets;
};

} // namespace

struct BasicBlock::DecodedSection {
  std::vector<std::unique_ptr<Instruction>> instructions;
  std::vector<IndirectCallFixup> indirect_targets;
  std::vector<PcAddressBuilder> pc_address_builders;
  std::unordered_set<uint64_t> trap_padding_exits;
};

BasicBlock::BasicBlock(uint64_t start_offset) : start_offset_(start_offset) {}

void BasicBlock::add_instruction(std::unique_ptr<Instruction> inst, bool terminates) {
  size_ += static_cast<uint32_t>(inst->size());
  has_terminator_ = terminates;
  ++num_instructions_;
  inst->parent_ = this;
  instructions_.push_back(*inst);
  storage_.push_back(std::move(inst));
}

const Instruction *BasicBlock::terminator() const {
  if (storage_.empty()) {
    return nullptr;
  }
  return storage_.back().get();
}

void BasicBlock::add_successor(BasicBlock &successor) {
  if (std::ranges::find(successors_, &successor) != successors_.end()) {
    return;
  }
  successors_.push_back(&successor);
  successor.predecessors_.push_back(this);
}

bool BasicBlock::remove_successor(BasicBlock &successor) {
  const auto successor_it = std::ranges::find(successors_, &successor);
  if (successor_it == successors_.end()) {
    return false;
  }
  successors_.erase(successor_it);

  const auto predecessor_it = std::ranges::find(successor.predecessors_, this);
  assert(predecessor_it != successor.predecessors_.end() &&
         "successor/predecessor edges must remain inverse");
  successor.predecessors_.erase(predecessor_it);
  return true;
}

void BasicBlock::add_call_edge(CallEdge edge) {
  if (edge.callee == nullptr || edge.continuation == nullptr) {
    return;
  }
  const auto duplicate = std::ranges::find_if(call_edges_, [&](const CallEdge &existing) {
    return existing.kind == edge.kind && existing.callee == edge.callee &&
           existing.continuation == edge.continuation &&
           existing.source_call_offset == edge.source_call_offset &&
           existing.return_sreg == edge.return_sreg;
  });
  if (duplicate != call_edges_.end()) {
    return;
  }
  call_edges_.push_back(edge);
}

void BasicBlock::add_static_indirect_call_fixup(IndirectCallFixup fixup) {
  static_indirect_call_fixups_.push_back(fixup);
}

void BasicBlock::add_static_pc_address_builder(PcAddressBuilder builder) {
  static_pc_address_builders_.push_back(builder);
}

FailureOr<std::vector<std::unique_ptr<BasicBlock>>>
BasicBlock::build(const CodeObject &co, Decoder &decoder, rocjitsu::IsaFamily arch,
                  DecodeErrorEmitter emit_error, std::span<const uint64_t> extra_leaders,
                  ExternalEntryPolicy entry_policy, std::span<const uint64_t> extra_split_points,
                  rj_code_target_id_t target) {
  return build_cfg(co, decoder, arch,
                   {.decode_policy = DecodePolicy::FullSection,
                    .target = target,
                    .entries = extra_leaders,
                    .split_points = extra_split_points,
                    .entry_policy = entry_policy},
                   std::move(emit_error));
}

FailureOr<std::vector<std::unique_ptr<BasicBlock>>> BasicBlock::build_impl(
    const CodeObject &co, Decoder &decoder, rocjitsu::IsaFamily arch, DecodeErrorEmitter emit_error,
    std::span<const uint64_t> extra_leaders, ExternalEntryPolicy entry_policy,
    std::span<const uint64_t> extra_split_points, DecodedSection *prepared,
    std::span<const CodeRange> permitted_ranges, rj_code_target_id_t target_id, uint8_t wave_size,
    bool trap_two_may_resume, std::optional<IndirectRegisterBounds> register_bounds) {
  std::vector<std::unique_ptr<BasicBlock>> blocks;

  for (const auto *sec : co.text_sections()) {
    const auto *inst_data = reinterpret_cast<const uint32_t *>(sec->data());
    std::vector<std::unique_ptr<Instruction>> decoded;
    std::vector<IndirectCallFixup> recovered_indirect_targets;
    std::vector<PcAddressBuilder> pc_address_builders;
    std::unordered_set<uint64_t> trap_padding_exits;
    if (prepared) {
      decoded = std::move(prepared->instructions);
      recovered_indirect_targets = std::move(prepared->indirect_targets);
      pc_address_builders = std::move(prepared->pc_address_builders);
      trap_padding_exits = std::move(prepared->trap_padding_exits);
    }
    const uint64_t section_end = sec->size();
    std::unordered_set<uint64_t> calls_before_alignment;
    if (!prepared) {
      const TextAlignmentGaps alignment_gaps(co, arch);
      for (uint64_t entry : extra_leaders) {
        if (alignment_gaps.contains(entry)) {
          return emit_error.emit() << "CFG entry points into alignment at byte " << entry;
        }
      }
      uint64_t byte_offset = 0;
      const uint64_t range_end = section_end;
      // Full-section construction historically ignores a non-word trailing byte.
      while (range_end - byte_offset >= sizeof(uint32_t)) {
        const size_t pc = static_cast<size_t>(byte_offset / sizeof(uint32_t));
        // gfx1250 zero-filled alignment is not an instruction. The finalizer
        // preserves the existing implicit-termination policy for these gaps.
        if (is_text_padding_word(arch, inst_data[pc])) {
          byte_offset += sizeof(uint32_t);
          continue;
        }
        if (inst_data[pc] == 0 && alignment_gaps.contains(byte_offset)) {
          if (decoded.empty()) {
            return emit_error.emit() << "unexpected alignment at byte " << byte_offset;
          }
          const Instruction &previous = *decoded.back();
          if (previous.flags() & INDIRECT_CALL) {
            // A noreturn call can end a function. Check its targets after
            // indirect discovery and call/return classification.
            calls_before_alignment.insert(previous.src_loc());
          } else if (!has_no_static_successor(previous, arch, trap_two_may_resume) &&
                     !is_unconditional_branch(previous)) {
            return emit_error.emit() << "fallthrough into alignment at byte " << byte_offset;
          }
          byte_offset += sizeof(uint32_t);
          continue;
        }
        auto emit_at_offset = [&](std::string_view message) {
          emit_error.emit() << message << " at .text byte offset " << byte_offset;
        };
        const DecodeErrorEmitter decode_error = emit_error.ignores_messages()
                                                    ? DecodeErrorEmitter{}
                                                    : DecodeErrorEmitter(emit_at_offset);
        DecodeResult decode_result = decoder.decode_window(
            std::span<const uint32_t>(inst_data + pc, (range_end - byte_offset) / sizeof(uint32_t)),
            byte_offset, decode_error);
        if (decode_result.failed()) {
          return Result::failure();
        }
        const Instruction &inst = *decode_result.value();
        byte_offset += static_cast<uint64_t>(inst.size());
        if (const auto delta = inst.branch_offset_bytes();
            delta && alignment_gaps.contains(byte_offset + *delta)) {
          return emit_error.emit() << "branch targets alignment at byte " << byte_offset + *delta;
        }
        decoded.push_back(std::move(decode_result).value());
      }
    }

    if (decoded.empty()) {
      continue;
    }

    if (!prepared) {
      std::vector<const Instruction *> decoded_insts;
      decoded_insts.reserve(decoded.size());
      for (const auto &inst : decoded) {
        decoded_insts.push_back(inst.get());
      }

      // Indirect target discovery belongs with block construction because
      // recovered branch targets must become leaders before instructions are
      // moved into final BasicBlock storage. The discovery pass first walks the
      // direct CFG and only records an indirect edge when the s_getpc-built SGPR
      // pair still has a concrete value at the setpc/swappc consumer.
      const auto text =
          std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(sec->data()), sec->size());
      const auto decoded_span =
          std::span<const Instruction *const>(decoded_insts.data(), decoded_insts.size());
      // The full-section API retains its implicit first entry. Reachable construction
      // supplies the exact external entries; a lower-address callee is not a new root.
      std::vector<uint64_t> discovery_entries(extra_leaders.begin(), extra_leaders.end());
      discovery_entries.push_back(decoded.front()->src_loc());
      recovered_indirect_targets =
          discover_indirect_branch_edges(decoded_span, text, arch, discovery_entries, entry_policy,
                                         &pc_address_builders, extra_split_points, {}, target_id,
                                         wave_size, false, trap_two_may_resume, register_bounds);
    }

    std::set<uint64_t> leaders;
    leaders.insert(decoded.front()->src_loc());
    for (uint64_t leader : extra_leaders) {
      if (leader < section_end) {
        leaders.insert(leader);
      }
    }
    // Split points shape the block graph only. They are deliberately absent from the external-entry
    // set built below, so a helper named by a function symbol keeps the caller facts it is entered
    // with.
    for (uint64_t split : extra_split_points) {
      if (split < section_end) {
        leaders.insert(split);
      }
    }
    for (const IndirectCallFixup &fixup : recovered_indirect_targets) {
      if (fixup.source_call_offset < section_end) {
        leaders.insert(fixup.source_call_offset);
      }
      if (fixup.source_target_offset < section_end) {
        leaders.insert(fixup.source_target_offset);
      }
    }

    // A block has one entry. In addition to splitting after terminators, split
    // at every direct branch target so backwards loop edges and if/else joins
    // point to real BasicBlock objects instead of the middle of a larger block.
    for (size_t i = 0; i < decoded.size(); ++i) {
      const auto &inst = *decoded[i];
      const uint64_t next_offset = inst.src_loc() + static_cast<uint64_t>(inst.size());

      // An undecodable run is a real CFG boundary. Without this leader the
      // block size would collapse the gap and corrupt every following source
      // offset during relocation.
      if (i + 1 < decoded.size() && decoded[i + 1]->src_loc() != next_offset) {
        leaders.insert(decoded[i + 1]->src_loc());
      }

      if (is_block_terminator(inst, arch, trap_two_may_resume) && next_offset < section_end) {
        leaders.insert(next_offset);
      }

      auto branch_delta = inst.branch_offset_bytes();
      assert((!(inst.flags() & (BRANCH | COND_BRANCH)) || branch_delta.has_value()) &&
             "direct branch is missing branch_offset_bytes()");

      if (branch_delta) {
        // AMDGPU direct branch immediates are PC-relative to the next
        // instruction. The generator exposes that delta in bytes.
        const int64_t target =
            static_cast<int64_t>(next_offset) + static_cast<int64_t>(*branch_delta);
        if (target >= 0 && static_cast<uint64_t>(target) < section_end) {
          leaders.insert(static_cast<uint64_t>(target));
        }
      }
    }

    std::vector<std::unique_ptr<BasicBlock>> section_blocks;
    for (size_t i = 0; i < decoded.size();) {
      auto current = std::make_unique<BasicBlock>(decoded[i]->src_loc());
      while (i < decoded.size()) {
        const uint64_t inst_offset = decoded[i]->src_loc();
        const uint64_t next_offset = inst_offset + static_cast<uint64_t>(decoded[i]->size());
        const bool terminates = is_block_terminator(*decoded[i], arch, trap_two_may_resume);
        current->add_instruction(std::move(decoded[i]), terminates);
        ++i;

        const bool decode_gap =
            i >= decoded.size() ? next_offset < section_end : decoded[i]->src_loc() != next_offset;
        const Instruction &last = *current->terminator();
        const bool can_fall_through = !has_no_static_successor(last, arch, trap_two_may_resume) &&
                                      !is_unconditional_branch(last);
        // Range bounds are not evidence that a callee ends here. Apply this
        // distinction before call/return classification can prune continuations.
        const bool padding_permitted =
            permitted_ranges.empty() ||
            std::ranges::any_of(permitted_ranges, [&](const CodeRange &range) {
              return next_offset >= range.start_offset &&
                     next_offset < range.start_offset + range.size &&
                     range.start_offset + range.size - next_offset >= sizeof(uint32_t);
            });
        const bool reaches_gfx1250_zero =
            decode_gap && next_offset < section_end &&
            section_end - next_offset >= sizeof(uint32_t) && padding_permitted &&
            is_text_padding_word(arch, inst_data[next_offset / sizeof(uint32_t)]);
        // Running off the end of `.text` is the same boundary as running into padding: there is no
        // next instruction either way. Requiring padding to be present would make the result
        // depend on whether the linker happened to align the section, so an unterminated tail
        // would be translated verbatim in one build and given a terminator in the next.
        const bool reaches_section_end =
            arch == rocjitsu::IsaFamily::Cdna5 && i >= decoded.size() && next_offset >= section_end;
        if (can_fall_through && (reaches_gfx1250_zero || reaches_section_end ||
                                 trap_padding_exits.contains(last.src_loc()))) {
          current->has_terminator_ = true;
          current->has_implicit_terminator_ = true;
        }
        if (terminates || decode_gap || (i < decoded.size() && leaders.contains(next_offset))) {
          break;
        }
      }
      section_blocks.push_back(std::move(current));
    }

    std::unordered_map<uint64_t, BasicBlock *> block_by_offset;
    block_by_offset.reserve(section_blocks.size());
    for (auto &block : section_blocks) {
      block_by_offset.emplace(block->start_offset(), block.get());
    }

    // Attach every discovered PC-relative address producer to the block that
    // contains its s_getpc_b64. Blocks are in ascending source order and cover
    // the decoded stream without overlap, so the owning block is the last one
    // starting at or before the producer.
    for (const PcAddressBuilder &builder : pc_address_builders) {
      const auto it = std::ranges::upper_bound(
          section_blocks, builder.source_getpc_offset, {},
          [](const std::unique_ptr<BasicBlock> &block) { return block->start_offset(); });
      if (it == section_blocks.begin()) {
        continue;
      }
      BasicBlock &owner = **(it - 1);
      if (builder.source_getpc_offset >= owner.end_offset()) {
        continue;
      }
      owner.add_static_pc_address_builder(builder);
    }

    std::vector<DeferredCallSite> deferred_calls;
    std::unordered_map<const BasicBlock *, size_t> call_site_by_source;
    auto defer_call = [&](BasicBlock &source, BasicBlock &target, BasicBlock *continuation,
                          CallEdgeKind kind, uint64_t source_call_offset, uint16_t return_sreg,
                          bool target_set_incomplete) {
      const auto [map_it, inserted] =
          call_site_by_source.try_emplace(&source, deferred_calls.size());
      if (inserted) {
        deferred_calls.push_back({.source = &source,
                                  .continuation = continuation,
                                  .return_sreg = return_sreg,
                                  .target_set_incomplete = target_set_incomplete,
                                  .targets = {}});
      } else {
        DeferredCallSite &site = deferred_calls[map_it->second];
        // A source has one continuation, and discovery derives every target's
        // return SGPR from the same decoded call instruction.
        assert(site.continuation == continuation && site.return_sreg == return_sreg &&
               "inconsistent deferred call metadata for one terminator");
        site.target_set_incomplete |= target_set_incomplete;
      }

      DeferredCallSite &site = deferred_calls[map_it->second];
      const auto duplicate =
          std::ranges::find_if(site.targets, [&](const DeferredCallTarget &existing) {
            return existing.kind == kind && existing.target == &target &&
                   existing.source_call_offset == source_call_offset;
          });
      if (duplicate == site.targets.end()) {
        site.targets.push_back(
            {.kind = kind, .target = &target, .source_call_offset = source_call_offset});
      }
    };

    std::unordered_set<const BasicBlock *> missing_indirect_target_sources;
    for (const IndirectCallFixup &fixup : recovered_indirect_targets) {
      auto source_it = block_by_offset.find(fixup.source_call_offset);
      if (source_it == block_by_offset.end()) {
        continue;
      }

      BasicBlock *source = source_it->second;
      source->add_static_indirect_call_fixup(fixup);
      if (auto target_it = block_by_offset.find(fixup.source_target_offset);
          target_it != block_by_offset.end()) {
        BasicBlock *target = target_it->second;
        BasicBlock *continuation = nullptr;
        if (auto continuation_it = block_by_offset.find(source->end_offset());
            continuation_it != block_by_offset.end()) {
          continuation = continuation_it->second;
        }

        if (fixup.source_is_call && (continuation != nullptr ||
                                     calls_before_alignment.contains(fixup.source_call_offset))) {
          // Whether this swappc is a function call depends on the callee body
          // reaching a matching setpc return. Defer that question until after
          // ordinary direct CFG edges have been added for every block; otherwise
          // helpers that branch or fall through internally to their return block
          // look falsely non-returning.
          defer_call(*source, *target, continuation, CallEdgeKind::IndirectSwapPc,
                     fixup.source_call_offset, fixup.source_return_sreg, fixup.source_incomplete);
        } else {
          // Non-call recovered setpc targets are ordinary local CFG edges. If a
          // swappc has no statically-known continuation, keep the old
          // conservative reachability edge instead of pretending it has
          // call/return semantics.
          source->add_successor(*target);
        }
      } else {
        missing_indirect_target_sources.insert(source);
        source->note_successor_issue(fixup.source_is_call ? SuccessorIssue::MissingCallTarget
                                                          : SuccessorIssue::MissingBranchTarget);
      }
      if (fixup.source_is_call && !block_by_offset.contains(source->end_offset()) &&
          !calls_before_alignment.contains(fixup.source_call_offset)) {
        source->note_successor_issue(SuccessorIssue::MissingCallContinuation);
      }
    }

    for (size_t i = 0; i < section_blocks.size(); ++i) {
      auto &block = *section_blocks[i];
      const Instruction *term = block.terminator();
      if (term == nullptr) {
        continue;
      }
      if ((is_indirect_branch(*term) || (term->flags() & INDIRECT_CALL)) &&
          !term->branch_offset_bytes()) {
        block.note_successor_issue(SuccessorIssue::IndirectControlFlow);
      }
      if (has_no_static_successor(*term, arch, trap_two_may_resume)) {
        continue;
      }

      auto branch_delta = term->branch_offset_bytes();
      assert((!(term->flags() & (BRANCH | COND_BRANCH)) || branch_delta.has_value()) &&
             "direct branch is missing branch_offset_bytes()");

      if (branch_delta) {
        // BasicBlock::end_offset() is the next instruction address for the
        // terminator, which is the base used by AMDGPU direct branch labels.
        const int64_t target =
            static_cast<int64_t>(block.end_offset()) + static_cast<int64_t>(*branch_delta);
        if (target >= 0) {
          auto target_it = block_by_offset.find(static_cast<uint64_t>(target));
          const auto fallthrough_it = block_by_offset.find(block.end_offset());
          const auto call_sdst = s_call_sdst(*term, first_word(*term));
          if (call_sdst && target_it != block_by_offset.end() &&
              (fallthrough_it != block_by_offset.end() ||
               calls_before_alignment.contains(term->src_loc()))) {
            // Like recovered swappc, direct s_call validation needs the callee's
            // internal CFG to be complete before we decide whether the target is
            // a returning helper or an ordinary reachable branch target.
            BasicBlock *continuation =
                fallthrough_it == block_by_offset.end() ? nullptr : fallthrough_it->second;
            defer_call(block, *target_it->second, continuation, CallEdgeKind::DirectCall,
                       term->src_loc(), *call_sdst, false);
          } else if (target_it != block_by_offset.end()) {
            block.add_successor(*target_it->second);
          } else {
            block.note_successor_issue(call_sdst ? SuccessorIssue::MissingCallTarget
                                                 : SuccessorIssue::MissingBranchTarget);
          }
        } else {
          block.note_successor_issue((term->flags() & INDIRECT_CALL)
                                         ? SuccessorIssue::MissingCallTarget
                                         : SuccessorIssue::MissingBranchTarget);
        }
      }

      const auto fallthrough_it = block_by_offset.find(block.end_offset());
      // Conditional branches and ordinary instructions may fall through; direct
      // unconditional branches do not.
      if (!is_unconditional_branch(*term) && fallthrough_it != block_by_offset.end()) {
        block.add_successor(*fallthrough_it->second);
      } else if (!is_unconditional_branch(*term) && !block.has_implicit_terminator() &&
                 !calls_before_alignment.contains(term->src_loc())) {
        block.note_successor_issue((term->flags() & INDIRECT_CALL)
                                       ? SuccessorIssue::MissingCallContinuation
                                       : SuccessorIssue::MissingFallthrough);
      }
    }

    // Discovery can recover a target outside the decoded ranges. Such a target
    // cannot prove non-returning, even when all decoded targets terminate.
    // Apply this after collecting every fixup so target order cannot matter.
    for (DeferredCallSite &site : deferred_calls) {
      site.target_set_incomplete |= missing_indirect_target_sources.contains(site.source);
    }

    std::unordered_set<uint64_t> kernel_entry_offsets(extra_leaders.begin(), extra_leaders.end());
    std::vector<std::vector<CallReturnClassification>> classifications;
    classifications.reserve(deferred_calls.size());
    for (const DeferredCallSite &site : deferred_calls) {
      classifications.emplace_back(site.targets.size(), CallReturnClassification::Unknown);
    }

    auto classify_function = [&](BasicBlock &callee, uint16_t return_sreg,
                                 const std::vector<std::vector<CallReturnClassification>> &known) {
      struct WalkPoint {
        BasicBlock *block = nullptr;
        std::optional<uint16_t> terminal_return_sreg;
      };
      std::vector<WalkPoint> stack{{.block = &callee, .terminal_return_sreg = std::nullopt}};
      std::set<std::pair<BasicBlock *, std::optional<uint16_t>>> visited;
      bool has_unknown_exit = false;

      auto push_within_function = [&](BasicBlock *successor,
                                      std::optional<uint16_t> terminal_return_sreg) {
        if (successor == nullptr) {
          return;
        }
        if (kernel_entry_offsets.contains(successor->start_offset()) && successor != &callee) {
          has_unknown_exit = true;
          return;
        }
        stack.push_back({.block = successor, .terminal_return_sreg = terminal_return_sreg});
      };

      while (!stack.empty()) {
        const WalkPoint point = stack.back();
        stack.pop_back();
        BasicBlock *block = point.block;
        if (block == nullptr || !visited.insert({block, point.terminal_return_sreg}).second) {
          continue;
        }

        const Instruction *term = block->terminator();
        if (term == nullptr) {
          has_unknown_exit = true;
          continue;
        }
        if (point.terminal_return_sreg &&
            s_setpc_from_sreg(*term, first_word(*term), *point.terminal_return_sreg)) {
          // This path is the normal return from a nested callee whose body is
          // also being scanned for a direct return through the enclosing pair.
          continue;
        }
        if (s_setpc_from_sreg(*term, first_word(*term), return_sreg)) {
          return CallReturnClassification::Returning;
        }

        // An omitted indirect edge also prevents a non-return proof for an
        // enclosing caller, including tail transfers without deferred call metadata.
        has_unknown_exit |= missing_indirect_target_sources.contains(block);

        if (auto site_it = call_site_by_source.find(block); site_it != call_site_by_source.end()) {
          const size_t site_index = site_it->second;
          const DeferredCallSite &site = deferred_calls[site_index];
          has_unknown_exit |= site.target_set_incomplete;
          bool reaches_continuation = false;
          for (size_t target_index = 0; target_index < site.targets.size(); ++target_index) {
            switch (known[site_index][target_index]) {
            case CallReturnClassification::Returning:
              reaches_continuation = true;
              push_within_function(site.targets[target_index].target, site.return_sreg);
              break;
            case CallReturnClassification::NonReturning:
              push_within_function(site.targets[target_index].target, point.terminal_return_sreg);
              break;
            case CallReturnClassification::Unknown:
              has_unknown_exit = true;
              break;
            }
          }
          if (reaches_continuation) {
            has_unknown_exit |= site.continuation == nullptr;
            push_within_function(site.continuation, point.terminal_return_sreg);
          }
          for (BasicBlock *successor : block->successors()) {
            if (successor != site.continuation) {
              push_within_function(successor, point.terminal_return_sreg);
            }
          }
          continue;
        }

        const uint64_t flags = term->flags();
        // An implicit terminator cuts the FALLTHROUGH edge only: the padding after this block is
        // not code, so control cannot continue past it. A branch terminator still has its taken
        // edge, and that edge's target must still be proven present. Treating the whole block as a
        // program exit would skip both missing-target checks below, and an unresolved taken target
        // would then leave has_unknown_exit false -- classifying the callee NonReturning and
        // deleting the caller's continuation.
        const bool indirect = is_indirect_branch(*term) || (flags & INDIRECT_CALL);
        const bool has_branch_exit = term->branch_offset_bytes().has_value() || indirect;
        const bool is_program_exit = (block->has_implicit_terminator() && !has_branch_exit) ||
                                     is_program_path_terminator(*term, arch, !trap_two_may_resume);
        if (indirect) {
          const auto &fixups = block->static_indirect_call_fixups();
          if (fixups.empty() ||
              std::ranges::any_of(fixups, &IndirectCallFixup::source_incomplete)) {
            has_unknown_exit = true;
          }
        } else if (!is_program_exit) {
          if (auto branch_delta = term->branch_offset_bytes()) {
            const int64_t target = static_cast<int64_t>(block->end_offset()) + *branch_delta;
            if (target < 0 ||
                block_by_offset.find(static_cast<uint64_t>(target)) == block_by_offset.end()) {
              has_unknown_exit = true;
            }
          }
          if (!is_unconditional_branch(*term) &&
              block_by_offset.find(block->end_offset()) == block_by_offset.end()) {
            has_unknown_exit = true;
          }
        }

        if (block->successors().empty() && !is_program_exit) {
          has_unknown_exit = true;
        }
        for (BasicBlock *successor : block->successors()) {
          push_within_function(successor, point.terminal_return_sreg);
        }
      }

      return has_unknown_exit ? CallReturnClassification::Unknown
                              : CallReturnClassification::NonReturning;
    };

    // Call sites form a small interprocedural graph. Resolve leaf callees first,
    // then repeat against a stable snapshot so nested tail transfers cannot make
    // classification depend on source or fixup order. Cycles without a positive
    // return or non-return proof remain conservative Unknown sites.
    size_t num_targets = 0;
    for (const DeferredCallSite &site : deferred_calls) {
      num_targets += site.targets.size();
    }
    const size_t max_rounds = num_targets + 2;
    bool converged = false;
    for (size_t round = 0; round < max_rounds; ++round) {
      std::vector<std::vector<CallReturnClassification>> next = classifications;
      bool changed = false;
      for (size_t site_index = 0; site_index < deferred_calls.size(); ++site_index) {
        const DeferredCallSite &site = deferred_calls[site_index];
        for (size_t target_index = 0; target_index < site.targets.size(); ++target_index) {
          BasicBlock *target = site.targets[target_index].target;
          if (target == nullptr) {
            continue;
          }
          const CallReturnClassification classification =
              classify_function(*target, site.return_sreg, classifications);
          if (classification != next[site_index][target_index]) {
            next[site_index][target_index] = classification;
            changed = true;
          }
        }
      }
      classifications = std::move(next);
      if (!changed) {
        converged = true;
        break;
      }
    }
    if (!converged) {
      // A pathological non-monotone call graph must lose precision, not hang
      // or retain a potentially stale NonReturning classification.
      for (auto &site_classifications : classifications) {
        std::ranges::fill(site_classifications, CallReturnClassification::Unknown);
      }
    }

    for (size_t site_index = 0; site_index < deferred_calls.size(); ++site_index) {
      const DeferredCallSite &site = deferred_calls[site_index];

      bool all_targets_nonreturning = !site.target_set_incomplete;
      bool continuation_is_target = false;
      for (size_t target_index = 0; target_index < site.targets.size(); ++target_index) {
        const DeferredCallTarget &target = site.targets[target_index];
        const CallReturnClassification classification = classifications[site_index][target_index];
        all_targets_nonreturning &= classification == CallReturnClassification::NonReturning;
        continuation_is_target |= target.target == site.continuation;

        if (classification == CallReturnClassification::Returning) {
          site.source->add_call_edge(CallEdge{.kind = target.kind,
                                              .callee = target.target,
                                              .continuation = site.continuation,
                                              .source_call_offset = target.source_call_offset,
                                              .return_sreg = site.return_sreg});
        } else {
          // Proven tail targets and unknown callees both remain reachable.
          // Unknown callees also conservatively keep the syntactic continuation.
          site.source->add_successor(*target.target);
        }
      }

      if (!site.continuation && all_targets_nonreturning) {
        calls_before_alignment.erase(site.source->terminator()->src_loc());
      }
      if (site.continuation && all_targets_nonreturning && !continuation_is_target) {
        // Every finite target is proven to end without returning through this
        // call site's destination pair. Drop only this dead fallthrough; mixed
        // and unknown target sets retain the continuation conservatively.
        (void)site.source->remove_successor(*site.continuation);
      }
    }

    if (!calls_before_alignment.empty()) {
      return emit_error.emit() << "call may return into alignment at byte "
                               << *calls_before_alignment.begin();
    }

    for (auto &block : section_blocks) {
      blocks.push_back(std::move(block));
    }
  }

  return blocks;
}

FailureOr<std::vector<std::unique_ptr<BasicBlock>>> BasicBlock::build_reachable(
    const CodeObject &co, Decoder &decoder, rocjitsu::IsaFamily arch,
    std::span<const uint64_t> entry_offsets, DecodeErrorEmitter emit_error,
    std::span<const CodeRange> permitted_ranges, std::span<const uint64_t> decode_seeds,
    std::span<const uint64_t> extra_split_points, rj_code_target_id_t target) {
  return build_cfg(co, decoder, arch,
                   {.target = target,
                    .entries = entry_offsets,
                    .permitted_ranges = permitted_ranges,
                    .decode_seeds = decode_seeds,
                    .split_points = extra_split_points},
                   std::move(emit_error));
}

FailureOr<std::vector<std::unique_ptr<BasicBlock>>>
BasicBlock::build_cfg(const CodeObject &co, Decoder &decoder, rocjitsu::IsaFamily arch,
                      const BuildOptions &options, DecodeErrorEmitter emit_error) {
  const rj_code_target_id_t target_id = concrete_target(co, options.target);
  if (options.decode_policy == DecodePolicy::FullSection) {
    if (!options.permitted_ranges.empty() || !options.decode_seeds.empty()) {
      return emit_error.emit() << "full-section CFG does not accept ranges or decode seeds";
    }
    return build_impl(co, decoder, arch, std::move(emit_error), options.entries,
                      options.entry_policy, options.split_points, nullptr, {}, target_id,
                      options.wave_size, options.trap_two_may_resume, options.register_bounds);
  }
  if (options.entry_policy != ExternalEntryPolicy::ExplicitOnly) {
    return emit_error.emit() << "reachable CFG requires explicit external entries";
  }
  const auto entry_offsets = options.entries;
  const auto permitted_ranges = options.permitted_ranges;
  const auto decode_seeds = options.decode_seeds;
  const auto extra_split_points = options.split_points;
  if (entry_offsets.empty() && decode_seeds.empty()) {
    return std::vector<std::unique_ptr<BasicBlock>>{};
  }
  if (co.text_sections().size() != 1) {
    return emit_error.emit() << "reachable CFG requires exactly one text section";
  }
  const Section &section = *co.text_sections().front();
  const uint64_t section_end = section.size();
  if (section_end == 0 || !section.data() ||
      section_end > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return emit_error.emit() << "invalid text section for reachable CFG";
  }

  for (const CodeRange &range : permitted_ranges) {
    if (range.start_offset % sizeof(uint32_t) || range.size % sizeof(uint32_t) || range.size == 0 ||
        range.start_offset >= section_end || range.size > section_end - range.start_offset) {
      return emit_error.emit() << "invalid reachable CFG code range at byte " << range.start_offset;
    }
  }
  // Built in one step: a push_back onto a range-constructed vector trips a GCC 15
  // -Wfree-nonheap-object false positive.
  std::vector<CodeRange> ranges =
      permitted_ranges.empty()
          ? std::vector<CodeRange>{{0, section_end}}
          : std::vector<CodeRange>(permitted_ranges.begin(), permitted_ranges.end());
  std::ranges::sort(ranges, {}, &CodeRange::start_offset);
  std::vector<CodeRange> merged_ranges;
  for (const CodeRange &range : ranges) {
    if (merged_ranges.empty() ||
        range.start_offset > merged_ranges.back().start_offset + merged_ranges.back().size) {
      merged_ranges.push_back(range);
    } else {
      CodeRange &previous = merged_ranges.back();
      previous.size =
          std::max(previous.start_offset + previous.size, range.start_offset + range.size) -
          previous.start_offset;
    }
  }
  const auto permitted_end = [&](uint64_t offset) -> std::optional<uint64_t> {
    const auto after =
        std::ranges::upper_bound(merged_ranges, offset, {}, &CodeRange::start_offset);
    if (after == merged_ranges.begin()) {
      return std::nullopt;
    }
    const CodeRange &range = *std::prev(after);
    const uint64_t end = range.start_offset + range.size;
    return offset < end ? std::optional<uint64_t>(end) : std::nullopt;
  };

  // One byte per instruction word avoids a tree allocation for every instruction.
  // Mark interior words too, so overlapping targets remain constant-time checks.
  enum : uint8_t { NotDecoded, InstructionStart, InstructionInterior };
  std::vector<uint8_t> word_boundaries(section_end / sizeof(uint32_t), NotDecoded);
  const auto is_decoded_start = [&](uint64_t offset) {
    return offset % sizeof(uint32_t) == 0 && offset / sizeof(uint32_t) < word_boundaries.size() &&
           word_boundaries[offset / sizeof(uint32_t)] == InstructionStart;
  };
  std::unordered_set<uint64_t> enqueued;
  std::unordered_set<uint64_t> required_targets;
  std::unordered_set<uint64_t> seed_only;
  std::vector<uint64_t> worklist;
  const auto enqueue = [&](uint64_t offset, bool required, bool optional_seed = false) {
    if (!permitted_end(offset)) {
      return;
    }
    if (required) {
      required_targets.insert(offset);
    }
    if (!optional_seed) {
      seed_only.erase(offset);
    }
    if (enqueued.insert(offset).second) {
      if (optional_seed) {
        seed_only.insert(offset);
      }
      worklist.push_back(offset);
    }
  };
  for (uint64_t entry : entry_offsets) {
    if (entry % sizeof(uint32_t) || !permitted_end(entry)) {
      return emit_error.emit() << "invalid reachable CFG entry at byte " << entry;
    }
    enqueue(entry, true);
  }

  std::vector<uint64_t> split_points(extra_split_points.begin(), extra_split_points.end());
  for (uint64_t seed : decode_seeds) {
    if (seed % sizeof(uint32_t) || !permitted_end(seed)) {
      return emit_error.emit() << "invalid reachable CFG decode seed at byte " << seed;
    }
    split_points.push_back(seed);
  }
  std::ranges::sort(split_points);
  split_points.erase(std::ranges::unique(split_points).begin(), split_points.end());

  const auto *words = reinterpret_cast<const uint32_t *>(section.data());
  const auto text =
      std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(section.data()), section.size());
  DecodedSection prepared;
  auto &decoded = prepared.instructions;
  std::optional<TextAlignmentGaps> trap_alignment_gaps;
  size_t analyzed_size = 0;
  size_t work_index = 0;
  std::vector<uint64_t> ordered_seeds(decode_seeds.begin(), decode_seeds.end());
  std::ranges::sort(ordered_seeds);
  size_t seed_index = 0;
  size_t round = 0;
  constexpr size_t kMaxDiscoveryRounds = 64;
  for (;;) {
    if (round == kMaxDiscoveryRounds) {
      return emit_error.emit() << "reachable CFG indirect discovery exceeded its round limit";
    }
    for (; work_index < worklist.size(); ++work_index) {
      uint64_t offset = worklist[work_index];
      if (offset % sizeof(uint32_t)) {
        return emit_error.emit() << "unaligned CFG target at byte " << offset;
      }
      const uint64_t decode_end = *permitted_end(offset);
      while (offset < decode_end) {
        if (is_decoded_start(offset)) {
          break;
        }
        if (offset / sizeof(uint32_t) < word_boundaries.size() &&
            word_boundaries[offset / sizeof(uint32_t)] == InstructionInterior) {
          // An unreferenced symbol can name an instruction's literal word. A
          // decode seed does not assert an executable boundary; real targets do.
          if (offset == worklist[work_index] && seed_only.contains(offset)) {
            break;
          }
          return emit_error.emit() << "CFG target overlaps an instruction at byte " << offset;
        }
        // Fallthrough into gfx1250 alignment terminates the path. An explicit
        // entry or branch into the same padding is malformed, not an empty graph.
        if (decode_end - offset >= sizeof(uint32_t) &&
            is_text_padding_word(arch, words[offset / sizeof(uint32_t)])) {
          if (required_targets.contains(offset)) {
            return emit_error.emit() << "CFG target points into padding at byte " << offset;
          }
          break;
        }
        auto emit_at_offset = [&](std::string_view message) {
          emit_error.emit() << message << " at .text byte offset " << offset;
        };
        const DecodeErrorEmitter decode_error = emit_error.ignores_messages()
                                                    ? DecodeErrorEmitter{}
                                                    : DecodeErrorEmitter(emit_at_offset);
        DecodeResult decode_result = decoder.decode_window(
            std::span<const uint32_t>(words + offset / sizeof(uint32_t),
                                      (decode_end - offset) / sizeof(uint32_t)),
            offset, decode_error);
        if (decode_result.failed()) {
          return Result::failure();
        }
        const Instruction &inst = *decode_result.value();
        const uint64_t next_offset = offset + static_cast<uint64_t>(inst.size());
        const size_t first_word = offset / sizeof(uint32_t);
        const size_t end_word = next_offset / sizeof(uint32_t);
        for (size_t word = first_word; word < end_word; ++word) {
          if (word_boundaries[word] != NotDecoded) {
            return emit_error.emit() << "overlapping CFG instruction at byte " << offset;
          }
          word_boundaries[word] = word == first_word ? InstructionStart : InstructionInterior;
        }
        decoded.push_back(std::move(decode_result).value());
        if (auto delta = inst.branch_offset_bytes()) {
          const int64_t target = static_cast<int64_t>(next_offset) + static_cast<int64_t>(*delta);
          if (target >= 0) {
            enqueue(static_cast<uint64_t>(target), true);
          }
        }
        if (is_block_terminator(inst, arch, options.trap_two_may_resume)) {
          if (!has_no_static_successor(inst, arch, options.trap_two_may_resume) &&
              !is_unconditional_branch(inst)) {
            bool gap_after_trap = false;
            if (options.trap_two_may_resume && is_software_trap_two(inst, arch) &&
                next_offset < section_end && section_end - next_offset >= sizeof(uint32_t) &&
                words[next_offset / sizeof(uint32_t)] == 0) {
              // A sized function and verified zero alignment gap can end this
              // path only if the first zero word cannot execute. On GFX9 it
              // encodes V_CNDMASK_B32, which can read and overwrite v0.
              if (!trap_alignment_gaps) {
                trap_alignment_gaps.emplace(co, arch, /*for_resumable_trap=*/true);
              }
              gap_after_trap = trap_alignment_gaps->contains(next_offset) &&
                               !trap_alignment_gaps->contains(next_offset - 1);
              if (gap_after_trap) {
                auto successor = decoder.decode_window(
                    std::span<const uint32_t>(words + next_offset / sizeof(uint32_t),
                                              (section_end - next_offset) / sizeof(uint32_t)),
                    next_offset, DecodeErrorEmitter{});
                gap_after_trap = successor.failed();
              }
            }
            if (gap_after_trap) {
              prepared.trap_padding_exits.insert(inst.src_loc());
            } else {
              enqueue(next_offset, false);
            }
          }
          break;
        }
        offset = next_offset;
      }
    }
    if (decoded.size() != analyzed_size) {
      std::ranges::sort(decoded, {}, [](const auto &inst) { return inst->src_loc(); });
      std::vector<const Instruction *> decoded_insts;
      decoded_insts.reserve(decoded.size());
      for (const auto &inst : decoded) {
        decoded_insts.push_back(inst.get());
      }
      prepared.pc_address_builders.clear();
      prepared.indirect_targets = discover_indirect_branch_edges(
          decoded_insts, text, arch, entry_offsets, ExternalEntryPolicy::ExplicitOnly,
          &prepared.pc_address_builders, split_points, decode_seeds, target_id, options.wave_size,
          options.verify_closed_zero_bank_calls, options.trap_two_may_resume,
          options.register_bounds);
      analyzed_size = decoded.size();
      for (const IndirectCallFixup &fixup : prepared.indirect_targets) {
        if (!is_decoded_start(fixup.source_target_offset)) {
          enqueue(fixup.source_target_offset, true);
        }
      }
    }
    if (work_index != worklist.size()) {
      ++round;
      continue;
    }
    // Stabilize each seed's indirect closure before considering the next seed.
    // Otherwise an interior alias can claim a literal that the preceding seed
    // has not reached yet. Established instruction boundaries are never replaced.
    while (seed_index < ordered_seeds.size() && work_index == worklist.size()) {
      enqueue(ordered_seeds[seed_index++], false, true);
    }
    if (work_index != worklist.size()) {
      round = 0;
      continue;
    }
    break;
  }

  for (uint64_t target : required_targets) {
    if (!is_decoded_start(target)) {
      return emit_error.emit() << "CFG target was not decoded at byte " << target;
    }
  }

  if (decoded.empty()) {
    return std::vector<std::unique_ptr<BasicBlock>>{};
  }

  // Finalize the stabilized instruction stream and discovery facts directly.
  // This shares block/call construction without decoding or analyzing twice.
  return build_impl(co, decoder, arch, std::move(emit_error), entry_offsets,
                    ExternalEntryPolicy::ExplicitOnly, split_points, &prepared, merged_ranges,
                    target_id, options.wave_size, options.trap_two_may_resume,
                    options.register_bounds);
}

} // namespace rocjitsu
