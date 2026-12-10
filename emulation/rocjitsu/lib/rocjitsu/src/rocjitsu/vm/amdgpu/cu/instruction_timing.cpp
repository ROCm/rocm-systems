// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/instruction_timing.h"

#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"

#include <cassert>
#include <utility>

namespace rocjitsu::amdgpu {
namespace {

/// @brief Append @p count increments of counter @p type to @p tokens.
/// @details WaitCounterTokens holds MAX_WAIT_COUNTER_TOKENS entries, the
/// maximum obligations times the maximum increment of each, so neither a
/// MemoryIssueInfo nor the events of an instruction without one can overflow it.
/// @param tokens The counter increments collected so far.
/// @param type The counter incremented.
/// @param count How many units of @p type to append.
void add_counter(MemoryPipeline::WaitCounterTokens &tokens, WaitCounterType type,
                 uint8_t count = 1) {
  for (uint8_t i = 0; i < count; ++i) {
    assert(tokens.size < tokens.types.size() && "more counter increments than tokens can hold");
    tokens.types[tokens.size++] = type;
  }
}

} // namespace

MemoryPipeline::WaitCounterTokens InstructionTiming::issue_counters(const Instruction &inst,
                                                                    rocjitsu::IsaFamily arch) {
  MemoryPipeline::WaitCounterTokens counters;
  if (const auto *issue = inst.amdgpu_memory_issue_info()) {
    for (const auto obligation : issue->counter_obligations()) {
      add_counter(counters, obligation.wait_counter_type(), obligation.counter_increment());
    }
    return counters;
  }
  // Without decoded obligations, apply the wait checker's per-operation rules.
  // An event with no memory counter, such as XCNT or an expert-scheduling
  // dependency, and an operation they do not count, such as s_prefetch_data,
  // add nothing.
  const auto model = waitcnt_model(arch);
  const auto events = waitcheck_detail::WaitcheckTarget::classify_events(inst, arch);
  if (model.succeeded() && events.succeeded()) {
    for (const waitcheck_detail::ClassifiedEvent &event : events.value()) {
      if (const auto type = memory_wait_counter_type(event.counter, model.value())) {
        add_counter(counters, *type,
                    static_cast<uint8_t>(MemoryWaitScoreboard::issue_units(inst, event, arch)));
      }
    }
    return counters;
  }
  // An architecture the wait checker does not model counts by block.
  const ExecutionBlock block = inst.amdgpu_execution_block();
  if (block == ExecutionBlock::SMEM) {
    add_counter(counters, WaitCounterType::KMCNT);
  } else if (block == ExecutionBlock::LDS) {
    add_counter(counters, WaitCounterType::DSCNT);
  } else if (block == ExecutionBlock::VMEM) {
    if (inst.amdgpu_memory_addressing() == MemoryAddressing::Tensor) {
      // A tensor transfer counts TENSORCNT whether it loads or stores.
      add_counter(counters, WaitCounterType::TENSORCNT);
    } else {
      add_counter(counters, inst.amdgpu_memory_kind() == MemoryKind::Store
                                ? WaitCounterType::STORECNT
                                : WaitCounterType::LOADCNT);
    }
  }
  return counters;
}

std::optional<InstructionTiming>
InstructionTiming::classify(std::unique_ptr<const Instruction> inst, rocjitsu::IsaFamily arch,
                            uint64_t pc, uint8_t wave_size, const VgprMsbBanks *vgpr_msb) {
  assert(inst != nullptr);
  assert((wave_size == 32 || wave_size == 64) && "a wave runs 32 or 64 lanes");
  const ExecutionBlock block = inst->amdgpu_execution_block();
  if (block == ExecutionBlock::UNKNOWN) {
    return std::nullopt;
  }

  InstructionTiming timing;
  timing.pc = pc;

  // A hazard must cover every register the instruction may touch, so a
  // definition of unknown bank is recorded in all four.
  const InstDefUse def_use =
      vgpr_msb ? InstDefUse(*inst, wave_size, *vgpr_msb, UnknownVgprDefPolicy::ExpandAll)
               : InstDefUse(*inst, wave_size);
  timing.writes = def_use.defs;
  timing.hazards = def_use.uses | def_use.defs;

  timing.counters = issue_counters(*inst, arch);
  timing.inst = std::move(inst);
  return timing;
}

} // namespace rocjitsu::amdgpu
