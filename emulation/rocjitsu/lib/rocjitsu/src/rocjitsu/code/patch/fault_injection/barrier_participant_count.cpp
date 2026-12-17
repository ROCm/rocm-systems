// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/barrier_participant_count.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/target_registry.h"

#include <utility>

namespace rocjitsu {

FailureOr<BarrierCountInventory>
discover_barrier_participant_count(const FaultMutationContext &context, std::string_view entry,
                                   FaultMutationError &error) {
  error = {};
  const FailureOr<const FaultSourceFacts *> source = barrier_source_facts(context, entry, error);
  if (source.failed()) {
    return Result::failure();
  }
  const FaultSourceFacts &facts = *source.value();
  const IsaFamily family = default_isa_target_registry().find(context.source().target_id())->family;
  if (family != IsaFamily::Cdna5 ||
      kernel_wavefront_size(family, facts.descriptor.descriptor) != 32 ||
      facts.owner.entry.starts_with("__amd_rocclr_")) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "participant count requires a CDNA5 wave32 user kernel");
  }
  BarrierCountInventory inventory = {
      .owner = facts.owner, .section = facts.section, .lifecycles = {}};
  error = qualify_named_lifecycles(facts, NamedInit::LiteralM0, inventory.lifecycles);
  if (error.code != FaultMutationErrorCode::None) {
    return Result::failure();
  }
  return inventory;
}

FailureOr<BarrierCountPlan>
plan_barrier_participant_count(const FaultMutationContext &context, std::string_view entry,
                               std::optional<uint64_t> exact, std::optional<uint32_t> count,
                               FaultMutationError &error, std::optional<uint32_t> mask) {
  if (mask) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "participant masks are unsupported");
  }
  if (!exact || !count || *count < 1 || *count > 63) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "require exact signal offset and participant count in 1..63");
  }
  FailureOr<BarrierCountInventory> inventory =
      discover_barrier_participant_count(context, entry, error);
  if (inventory.failed()) {
    return Result::failure();
  }
  for (NamedBarrierLifecycle &run : inventory.value().lifecycles) {
    if (run.pair.members.front().offset != *exact) {
      continue;
    }
    if (*count == run.count_setup->count) {
      return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                   "require a different participant count", *exact);
    }
    BarrierCountPlan plan;
    plan.source_ = context.source_;
    plan.owner_ = inventory.value().owner;
    plan.count_ = *count;
    plan.replacement_ = run.count_setup->mov.bytes;
    // Bits 21:16 of the little-endian literal occupy the low six bits of byte 6.
    plan.replacement_[6] = static_cast<uint8_t>((plan.replacement_[6] & 0xc0u) | *count);
    plan.lifecycle_ = std::move(run);
    return plan;
  }
  return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                               "no counted lifecycle at this signal offset", *exact);
}

FailureOr<BarrierCountResult> apply_barrier_participant_count(const FaultMutationContext &context,
                                                              const BarrierCountPlan &plan,
                                                              FaultMutationError &error) {
  if (plan.source_.lock().get() != &context.source()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "plan belongs to another or expired source");
  }
  FailureOr<std::unique_ptr<Instrumentor>> fork = context.fork_instrumentor(error);
  if (fork.failed()) {
    return Result::failure();
  }
  const StaticBarrierMember &mov = plan.lifecycle().count_setup->mov;
  fork.value()->add_point(
      {.anchor_offset = mov.offset,
       .kind = InstrumentationKind::ReplaceWithInst,
       .probe_symbol = {},
       .probe_args = {},
       .replacement = InstructionReplacement{.expected_bytes = mov.bytes,
                                             .replacement_bytes = plan.replacement()}});
  InstrumentedCodeObject applied = fork.value()->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 applied.errors.front());
  }
  if (applied.sites.size() != 1 ||
      applied.sites.front().kind != InstrumentationKind::ReplaceWithInst ||
      applied.sites.front().original_offset != mov.offset ||
      applied.sites.front().original_size != 8 || applied.sites.front().guest_size != 8) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "expected one complete literal MOV replacement", mov.offset);
  }
  return BarrierCountResult{.plan = plan, .image = std::move(applied.elf_bytes)};
}

} // namespace rocjitsu
