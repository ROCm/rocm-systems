// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace rocjitsu {

inline constexpr std::string_view kTrapBarrierWarning =
    "Trap-only destination ID is an intentional fault. Executing this kernel may hang.";

/// @brief One exact signal/wait pair and its projected destination.
class BarrierIdPlan {
public:
  FaultMutationKind kind() const { return FaultMutationKind::BarrierIdScope; }
  const FaultMutationOwner &owner() const { return source_.owner(); }
  const StaticBarrier &barrier() const { return source_.barrier(); }
  StaticBarrierBuiltin destination() const { return destination_; }
  const std::array<uint32_t, 2> &replacement_words() const { return words_; }
  /// @brief Runtime warnings for preview and emission. Views refer to static strings.
  std::vector<std::string_view> warnings() const;
  bool trap_only() const { return destination_.id == -2 || destination_.id == -4; }

private:
  DropBarrierSelection source_;
  std::array<uint32_t, 2> words_ = {};
  StaticBarrierBuiltin destination_ = {};
  friend FailureOr<BarrierIdPlan> plan_barrier_id_scope(const FaultMutationContext &,
                                                        std::string_view, std::optional<uint64_t>,
                                                        std::optional<int32_t>,
                                                        FaultMutationError &);
  friend FailureOr<struct BarrierIdResult>
  apply_barrier_id_scope(const FaultMutationContext &, const BarrierIdPlan &, FaultMutationError &);
};

struct BarrierIdResult {
  BarrierIdPlan plan;
  std::vector<uint8_t> image;
  uint32_t logical_mutation_count = 1;
  size_t physical_edit_count = 0;
  FaultQualification execution_validation = FaultQualification::Unverified;
  FaultQualification detector_qualification = FaultQualification::Unverified;
};

/// @brief Restrict the complete builtin inventory to canonical split encodings.
[[nodiscard]] FailureOr<FaultBarrierInventory>
discover_barrier_id_scope(const FaultMutationContext &context, std::string_view entry,
                          FaultMutationError &error);

/// @brief Require an explicit signal offset in the exact kernel and a different builtin ID.
/// @details A dry run does not check branch range or establish runtime synchronization.
[[nodiscard]] FailureOr<BarrierIdPlan> plan_barrier_id_scope(const FaultMutationContext &context,
                                                             std::string_view entry,
                                                             std::optional<uint64_t> exact,
                                                             std::optional<int32_t> destination,
                                                             FaultMutationError &error);

/// @brief Emit both members in one independent checked replacement batch.
[[nodiscard]] FailureOr<BarrierIdResult> apply_barrier_id_scope(const FaultMutationContext &context,
                                                                const BarrierIdPlan &plan,
                                                                FaultMutationError &error);

} // namespace rocjitsu
