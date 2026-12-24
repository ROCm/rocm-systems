// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace rocjitsu {

inline constexpr std::string_view kTrapBarrierWarning =
    "Trap-only destination ID is an intentional fault. Executing this kernel may hang.";

enum class BarrierIdProfile { Builtin, Named };

struct BarrierIdEdit {
  StaticBarrierMember source;
  uint32_t replacement;
};

/// @brief One exact completing pair, its optional lifecycle and projected edits.
class BarrierIdPlan {
public:
  FaultMutationKind kind() const { return FaultMutationKind::BarrierIdScope; }
  const FaultMutationOwner &owner() const { return source_.owner(); }
  const StaticBarrier &barrier() const { return source_.barrier(); }
  StaticBarrierBuiltin destination() const { return destination_; }
  const std::optional<NamedBarrierLifecycle> &lifecycle() const { return source_.lifecycle(); }
  /// @brief Count the source pair and, for a named run, init, every join and leave.
  size_t member_count() const {
    return barrier().members.size() + (lifecycle() ? lifecycle()->joins.size() + 2 : 0);
  }
  /// @brief All replacements in source order. The fixed-zero leave is proof only.
  std::span<const BarrierIdEdit> edits() const { return edits_; }
  /// @brief Completing signal and wait words for either profile.
  const std::array<uint32_t, 2> &replacement_words() const { return words_; }
  /// @brief Descriptor and runtime warnings for preview and emission. Views refer to static
  /// strings.
  std::vector<std::string_view> warnings() const;
  bool trap_only() const { return destination_.id == -2 || destination_.id == -4; }

private:
  DropBarrierSelection source_;
  std::vector<BarrierIdEdit> edits_;
  std::array<uint32_t, 2> words_ = {};
  StaticBarrierBuiltin destination_ = {};
  uint32_t named_barrier_blocks_ = 0;
  friend FailureOr<BarrierIdPlan> plan_barrier_id_scope(const FaultMutationContext &,
                                                        std::string_view, std::optional<uint64_t>,
                                                        std::optional<int32_t>,
                                                        FaultMutationError &, BarrierIdProfile);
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

/// @brief Discover canonical builtin pairs or immediate CDNA5 named lifecycles.
[[nodiscard]] FailureOr<FaultBarrierInventory>
discover_barrier_id_scope(const FaultMutationContext &context, std::string_view entry,
                          FaultMutationError &error,
                          BarrierIdProfile profile = BarrierIdProfile::Builtin);

/// @brief Require an explicit signal offset in the exact kernel and a different ID in the selected
/// profile.
/// @details A dry run does not check branch range or establish runtime synchronization.
[[nodiscard]] FailureOr<BarrierIdPlan>
plan_barrier_id_scope(const FaultMutationContext &context, std::string_view entry,
                      std::optional<uint64_t> exact, std::optional<int32_t> destination,
                      FaultMutationError &error,
                      BarrierIdProfile profile = BarrierIdProfile::Builtin);

/// @brief Emit all edits in one independent checked replacement batch.
[[nodiscard]] FailureOr<BarrierIdResult> apply_barrier_id_scope(const FaultMutationContext &context,
                                                                const BarrierIdPlan &plan,
                                                                FaultMutationError &error);

} // namespace rocjitsu
