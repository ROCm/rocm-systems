// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace rocjitsu {

struct BarrierCountInventory {
  FaultMutationOwner owner;
  FaultMutationSection section;
  std::vector<NamedBarrierLifecycle> lifecycles;
};

/// @brief An exact lifecycle and a single complete MOV replacement tied to its pristine snapshot.
struct BarrierCountPlan {
  FaultMutationKind kind() const { return FaultMutationKind::BarrierParticipantCount; }
  const FaultMutationOwner &owner() const { return owner_; }
  const NamedBarrierLifecycle &lifecycle() const { return lifecycle_; }
  /// @brief Runtime assumptions for preview and emission. The view has static storage.
  std::string_view warning() const {
    return "Assumes descriptor allocation of the named ID, multi-wave workgroups and matching "
           "wave participation. All participating waves must initialize the ID before the first "
           "signal. A late s_barrier_init clears earlier signals. Check that the original kernel "
           "completes under the same conditions. Later M0 readers can observe the changed count. "
           "The mutant may hang.";
  }
  uint32_t target_count() const { return count_; }
  const std::vector<uint8_t> &replacement() const { return replacement_; }

private:
  BarrierCountPlan() = default;
  std::weak_ptr<const AmdGpuCodeObject> source_;
  FaultMutationOwner owner_;
  NamedBarrierLifecycle lifecycle_;
  uint32_t count_ = 0;
  std::vector<uint8_t> replacement_;
  friend FailureOr<BarrierCountPlan>
  plan_barrier_participant_count(const FaultMutationContext &, std::string_view,
                                 std::optional<uint64_t>, std::optional<uint32_t>,
                                 FaultMutationError &, std::optional<uint32_t>);
  friend FailureOr<struct BarrierCountResult>
  apply_barrier_participant_count(const FaultMutationContext &, const BarrierCountPlan &,
                                  FaultMutationError &);
};

struct BarrierCountResult {
  BarrierCountPlan plan;
  std::vector<uint8_t> image;
  uint32_t logical_mutation_count = 1;
  uint32_t physical_edit_count = 1;
  FaultQualification execution_validation = FaultQualification::Unverified;
  FaultQualification detector_qualification = FaultQualification::Unverified;
};

/// @brief List CDNA5 wave32 named runs with immediate literal M0 setup in signal order.
[[nodiscard]] FailureOr<BarrierCountInventory>
discover_barrier_participant_count(const FaultMutationContext &context, std::string_view entry,
                                   FaultMutationError &error);

/// @brief Require the exact completing signal and a different count in 1..63.
/// @details Mask requests are unsupported. Planning does not verify branch reachability.
[[nodiscard]] FailureOr<BarrierCountPlan>
plan_barrier_participant_count(const FaultMutationContext &context, std::string_view entry,
                               std::optional<uint64_t> exact, std::optional<uint32_t> count,
                               FaultMutationError &error,
                               std::optional<uint32_t> mask = std::nullopt);

/// @brief Emit one independent mutant using the full eight-byte setup as the expected source.
[[nodiscard]] FailureOr<BarrierCountResult>
apply_barrier_participant_count(const FaultMutationContext &context, const BarrierCountPlan &plan,
                                FaultMutationError &error);

} // namespace rocjitsu
