// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/barrier_id_scope.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace rocjitsu {
namespace {

// Both split families encode negative inline constants as 192 + magnitude.
// Wait instead carries a signed immediate. Rebuild the complete canonical
// source as well as the guest so ignored SDST bits cannot hide aliases.
std::optional<std::array<uint32_t, 2>> encode_pair(IsaFamily family, int32_t id) {
  if (family != IsaFamily::Rdna4 && family != IsaFamily::Cdna5) {
    return std::nullopt;
  }
  const bool cluster_capable = family == IsaFamily::Cdna5;
  if (id > -1 || id < (cluster_capable ? -4 : -2)) {
    return std::nullopt;
  }
  const uint16_t signal_op =
      cluster_capable ? cdna5::kSBarrierSignalSop1 : rdna4::kSBarrierSignalSop1;
  const uint16_t wait_op = cluster_capable ? cdna5::kSBarrierWaitSopp : rdna4::kSBarrierWaitSopp;
  const FailureOr<uint32_t> signal =
      build_sop1_encoding(family, signal_op, 0, static_cast<uint16_t>(192 - id));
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
                                                           FaultMutationError &error) {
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
    const std::optional<std::array<uint32_t, 2>> words = encode_pair(family, pair.barrier_id);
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

FailureOr<BarrierIdPlan> plan_barrier_id_scope(const FaultMutationContext &context,
                                               std::string_view entry,
                                               std::optional<uint64_t> exact,
                                               std::optional<int32_t> destination,
                                               FaultMutationError &error) {
  if (!exact || !destination) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "require exact signal offset and destination ID");
  }
  const FailureOr<FaultBarrierInventory> inventory =
      discover_barrier_id_scope(context, entry, error);
  if (inventory.failed()) {
    return Result::failure();
  }
  const std::span<const StaticBarrier> pairs = inventory.value().barriers();
  const std::span<const StaticBarrier>::iterator pair =
      std::ranges::find(pairs, *exact, [](const StaticBarrier &candidate) {
        return candidate.members.front().offset;
      });
  if (pair == pairs.end()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "no complete pair at this signal offset", *exact);
  }
  const int32_t id = *destination;
  const IsaFamily family = default_isa_target_registry().find(context.source().target_id())->family;
  const std::optional<std::array<uint32_t, 2>> words = encode_pair(family, id);
  if (id == pair->barrier_id || !words) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "require a different builtin ID supported by this target", *exact);
  }
  FailureOr<DropBarrierSelection> selection = select_drop_barrier(
      inventory.value(),
      {.exact = std::nullopt, .ordinal = static_cast<size_t>(pair - pairs.begin())}, error);
  if (selection.failed()) {
    return Result::failure();
  }
  BarrierIdPlan plan;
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
  const std::vector<StaticBarrierMember> &members = plan.barrier().members;
  auto queue = [&](const StaticBarrierMember &member, uint32_t word) {
    std::vector<uint8_t> bytes(sizeof(word));
    std::memcpy(bytes.data(), &word, sizeof(word));
    fork.value()->add_point(
        {.anchor_offset = member.offset,
         .kind = InstrumentationKind::ReplaceWithInst,
         .probe_symbol = {},
         .probe_args = {},
         .replacement = InstructionReplacement{.expected_bytes = member.bytes,
                                               .replacement_bytes = std::move(bytes)}});
  };
  queue(members.front(), plan.words_.front());
  queue(members.back(), plan.words_.back());
  InstrumentedCodeObject applied = fork.value()->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 applied.errors.front());
  }
  if (!std::ranges::equal(applied.sites, members,
                          [](const InstrumentedSite &site, const StaticBarrierMember &member) {
                            return site.kind == InstrumentationKind::ReplaceWithInst &&
                                   site.original_offset == member.offset &&
                                   site.original_size == member.bytes.size() &&
                                   site.guest_size == member.bytes.size();
                          })) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "emitted sites do not match the selected pair");
  }
  return BarrierIdResult{.plan = plan,
                         .image = std::move(applied.elf_bytes),
                         .physical_edit_count = applied.sites.size()};
}

} // namespace rocjitsu
