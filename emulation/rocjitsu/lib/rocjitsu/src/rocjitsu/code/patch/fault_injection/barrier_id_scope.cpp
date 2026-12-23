// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/barrier_id_scope.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace rocjitsu {
namespace {

constexpr int32_t kMaxNamedBarrierId = 16;

// Both split families encode negative inline constants as 192 + magnitude.
// Wait instead carries a signed immediate. Rebuild the complete canonical
// source as well as the guest so ignored SDST bits cannot hide aliases.
std::optional<std::array<uint32_t, 2>> encode_pair(IsaFamily family, int32_t id,
                                                   BarrierIdProfile profile) {
  if (family != IsaFamily::Rdna4 && family != IsaFamily::Cdna5) {
    return std::nullopt;
  }
  const bool cluster_capable = family == IsaFamily::Cdna5;
  const bool named = profile == BarrierIdProfile::Named;
  if (named ? (!cluster_capable || id < 1 || id > kMaxNamedBarrierId)
            : (id > -1 || id < (cluster_capable ? -4 : -2))) {
    return std::nullopt;
  }
  const uint16_t signal_op =
      cluster_capable ? cdna5::kSBarrierSignalSop1 : rdna4::kSBarrierSignalSop1;
  const uint16_t wait_op = cluster_capable ? cdna5::kSBarrierWaitSopp : rdna4::kSBarrierWaitSopp;
  const FailureOr<uint32_t> signal =
      build_sop1_encoding(family, signal_op, 0, static_cast<uint16_t>(named ? 128 + id : 192 - id));
  // A nonnegative CDNA5 wait uses the wave's last join. Rewriting its immediate
  // keeps the named profile's matching operands even though the join selects the barrier.
  const FailureOr<uint32_t> wait = build_sopp_encoding(family, wait_op, static_cast<uint16_t>(id));
  if (signal.failed() || wait.failed()) {
    return std::nullopt;
  }
  return std::array<uint32_t, 2>{signal.value(), wait.value()};
}

bool matches_word(const StaticBarrierMember &member, uint32_t word) {
  return member.bytes.size() == sizeof(word) &&
         std::memcmp(member.bytes.data(), &word, sizeof(word)) == 0;
}

} // namespace

std::vector<std::string_view> BarrierIdPlan::warnings() const {
  std::vector<std::string_view> messages;
  if (lifecycle()) {
    // GFX125 NAMED_BAR_CNT requests groups of four IDs starting at 1.
    const int32_t limit = static_cast<int32_t>(named_barrier_blocks_ * 4);
    const bool source_exceeds = barrier().barrier_id > limit;
    const bool destination_exceeds = destination_.id > limit;
    if (limit > kMaxNamedBarrierId) {
      messages.push_back("NAMED_BAR_CNT is outside 0..4. The descriptor allocation is unknown.");
    } else if (source_exceeds || destination_exceeds) {
      if (source_exceeds && destination_exceeds) {
        messages.push_back("For this kernel, both source and destination IDs exceed the descriptor "
                           "allocation (NAMED_BAR_CNT).");
      } else {
        messages.push_back(
            source_exceeds
                ? "The source ID exceeds the descriptor allocation (NAMED_BAR_CNT)."
                : "The destination ID exceeds the descriptor allocation (NAMED_BAR_CNT).");
      }
      messages.push_back("CDNA5 ignores init, join and signal for unallocated IDs. A wave with "
                         "no prior join skips the wait.");
    }
    messages.push_back(
        "Named retarget does not verify multi-wave workgroups or a valid participant count in M0.");
  }
  if (trap_only()) {
    messages.push_back(kTrapBarrierWarning);
  }
  if (barrier().barrier_id == -3 || destination_.id == -3) {
    messages.push_back(kClusterBarrierAssumption);
  }
  return messages;
}

FailureOr<FaultBarrierInventory> discover_barrier_id_scope(const FaultMutationContext &context,
                                                           std::string_view entry,
                                                           FaultMutationError &error,
                                                           BarrierIdProfile profile) {
  if (profile == BarrierIdProfile::Named) {
    return discover_drop_barriers(context, entry, error, DropProfile::Named);
  }
  if (profile != BarrierIdProfile::Builtin) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "unknown barrier ID profile");
  }
  FailureOr<FaultBarrierInventory> inventory = discover_drop_barriers(context, entry, error);
  if (inventory.failed()) {
    return Result::failure();
  }
  const std::optional<StaticBarrierPolicy> policy =
      static_barrier_policy(context.source().target_id());
  if (!policy || policy->form != StaticBarrierForm::BuiltinSplitPair ||
      entry.starts_with("__amd_rocclr_")) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "BarrierIdScope requires a user kernel on a split barrier target");
  }
  const IsaFamily family = default_isa_target_registry().find(context.source().target_id())->family;
  for (const StaticBarrier &pair : inventory.value().barriers()) {
    const std::optional<std::array<uint32_t, 2>> words =
        encode_pair(family, pair.barrier_id, profile);
    if (!words || pair.members.size() != words->size()) {
      return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                   "expected an encodable split pair", pair.block_offset);
    }
    for (size_t index = 0; index < words->size(); ++index) {
      const StaticBarrierMember &member = pair.members[index];
      if (!matches_word(member, (*words)[index])) {
        return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                     "expected canonical inline signal and wait", member.offset);
      }
    }
  }
  return inventory;
}

FailureOr<BarrierIdPlan>
plan_barrier_id_scope(const FaultMutationContext &context, std::string_view entry,
                      std::optional<uint64_t> exact, std::optional<int32_t> destination,
                      FaultMutationError &error, BarrierIdProfile profile) {
  if (!exact || !destination) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "require exact signal offset and destination ID");
  }
  const FailureOr<FaultBarrierInventory> inventory =
      discover_barrier_id_scope(context, entry, error, profile);
  if (inventory.failed()) {
    return Result::failure();
  }
  const bool named = profile == BarrierIdProfile::Named;
  const std::span<const StaticBarrier> pairs = inventory.value().barriers();
  const std::span<const NamedBarrierLifecycle> runs = inventory.value().named_lifecycles();
  const size_t count = named ? runs.size() : pairs.size();
  size_t ordinal = 0;
  for (; ordinal < count; ++ordinal) {
    const StaticBarrier &pair = named ? runs[ordinal].pair : pairs[ordinal];
    if (pair.members.front().offset == *exact) {
      break;
    }
  }
  if (ordinal == count) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "no complete pair at this signal offset", *exact);
  }
  FailureOr<DropBarrierSelection> selection =
      select_drop_barrier(inventory.value(), {.exact = std::nullopt, .ordinal = ordinal}, error);
  if (selection.failed()) {
    return Result::failure();
  }
  const int32_t id = *destination;
  const IsaFamily family = default_isa_target_registry().find(context.source().target_id())->family;
  const std::optional<std::array<uint32_t, 2>> words = encode_pair(family, id, profile);
  if (id == selection.value().barrier().barrier_id || !words) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 named ? "require a different named workgroup ID in 1..16"
                                       : "require a different builtin ID supported by this target",
                                 *exact);
  }
  BarrierIdPlan plan;
  if (selection.value().lifecycle()) {
    const FailureOr<const FaultSourceFacts *> facts = context.source_facts(entry, error);
    if (facts.failed()) {
      return Result::failure();
    }
    plan.named_barrier_blocks_ =
        RJ_AMDHSA_BITS_GET(facts.value()->descriptor.descriptor.compute_pgm_rsrc3,
                           amdhsa::COMPUTE_PGM_RSRC3_GFX125_NAMED_BAR_CNT);
    const NamedBarrierLifecycle &run = *selection.value().lifecycle();
    const uint16_t selector = static_cast<uint16_t>(128 + id);
    const FailureOr<uint32_t> init =
        build_sop1_encoding(family, cdna5::kSBarrierInitSop1, 0, selector);
    const FailureOr<uint32_t> join =
        build_sop1_encoding(family, cdna5::kSBarrierJoinSop1, 0, selector);
    if (init.failed() || join.failed()) {
      return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                   "cannot encode named init and join", run.init.offset);
    }
    plan.edits_.push_back({.source = run.init, .replacement = init.value()});
    for (const StaticBarrierMember &member : run.joins) {
      plan.edits_.push_back({.source = member, .replacement = join.value()});
    }
  }
  for (size_t index = 0; index < words->size(); ++index) {
    plan.edits_.push_back(
        {.source = selection.value().barrier().members[index], .replacement = (*words)[index]});
  }
  plan.words_ = *words;
  plan.source_ = std::move(selection).value();
  plan.destination_ = {
      .id = id, .scope = id <= -3 ? StaticBarrierScope::Cluster : StaticBarrierScope::Workgroup};
  return plan;
}

FailureOr<BarrierIdResult> apply_barrier_id_scope(const FaultMutationContext &context,
                                                  const BarrierIdPlan &plan,
                                                  FaultMutationError &error) {
  if (!plan.source_.belongs_to(context)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "plan belongs to another or expired source");
  }
  FailureOr<std::unique_ptr<Instrumentor>> fork = context.fork_instrumentor(error);
  if (fork.failed()) {
    return Result::failure();
  }
  for (const BarrierIdEdit &edit : plan.edits()) {
    const StaticBarrierMember &member = edit.source;
    const uint32_t word = edit.replacement;
    std::vector<uint8_t> bytes(sizeof(word));
    std::memcpy(bytes.data(), &word, sizeof(word));
    fork.value()->add_point(
        {.anchor_offset = member.offset,
         .kind = InstrumentationKind::ReplaceWithInst,
         .probe_symbol = {},
         .probe_args = {},
         .replacement = InstructionReplacement{.expected_bytes = member.bytes,
                                               .replacement_bytes = std::move(bytes)}});
  }
  InstrumentedCodeObject applied = fork.value()->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 applied.errors.front());
  }
  if (!std::ranges::equal(applied.sites, plan.edits(),
                          [](const InstrumentedSite &site, const BarrierIdEdit &edit) {
                            const StaticBarrierMember &member = edit.source;
                            return site.kind == InstrumentationKind::ReplaceWithInst &&
                                   site.original_offset == member.offset &&
                                   site.original_size == member.bytes.size() &&
                                   site.guest_size == member.bytes.size();
                          })) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "emitted sites do not match the selected edits");
  }
  return BarrierIdResult{.plan = plan,
                         .image = std::move(applied.elf_bytes),
                         .physical_edit_count = applied.sites.size()};
}

} // namespace rocjitsu
