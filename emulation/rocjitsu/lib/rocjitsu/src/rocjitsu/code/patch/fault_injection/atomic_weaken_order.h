// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/fault_mutation_context.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu {

/// @brief Which ordering edge of a qualified atomic sequence to weaken.
enum class AtomicOrderEdge { Any, Release, Acquire };

/// @brief One exact pristine wait or cache instruction belonging to an atomic ordering boundary.
struct AtomicOrderMember {
  uint64_t offset = 0;
  uint32_t instruction_size = 0;
  std::string form;
  bool operator==(const AtomicOrderMember &) const = default;
};

/// @brief One owned atomic instruction and its bounded ordering boundary members.
/// @details Inventories include all owned atomic sites in pristine source order
/// so ordinals agree with AtomicWrongAddress even when a form (such as DS) or
/// an unordered atomic has no admitted ordering boundary.
struct AtomicOrderSite {
  uint64_t offset = 0;
  uint32_t instruction_size = 0;
  std::string form;
  bool order_supported = false;
  std::vector<AtomicOrderMember> release_members;
  std::vector<AtomicOrderMember> acquire_members;
  std::vector<FaultMutationOwner> affected_owners;
  bool operator==(const AtomicOrderSite &) const = default;
};

/// @brief One concrete target/wave/family row admitted by AtomicWeakenOrder.
struct AtomicOrderCapability {
  rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID;
  uint32_t wave_size = 0;
  std::string_view family;
};

struct AtomicOrderRecord;
class AtomicOrderSelection;

/// @brief An atomic-order inventory that does not extend its source context's lifetime.
class AtomicOrderInventory {
public:
  std::span<const AtomicOrderSite> sites() const;

private:
  std::shared_ptr<const AtomicOrderRecord> record_;
  friend FailureOr<AtomicOrderInventory> discover_atomic_weaken_order(const FaultMutationContext &,
                                                                      std::string_view,
                                                                      FaultMutationError &);
  friend FailureOr<AtomicOrderSelection>
  select_atomic_weaken_order(const AtomicOrderInventory &, const struct AtomicOrderSelector &,
                             FaultMutationError &);
};

/// @brief An exact atomic handle bound to one immutable source and selected owner.
class AtomicOrderSelection {
public:
  const AtomicOrderSite &site() const { return site_; }
  const FaultMutationOwner *owner() const;

private:
  AtomicOrderSite site_;
  std::shared_ptr<const AtomicOrderRecord> record_;
  friend FailureOr<AtomicOrderSelection>
  select_atomic_weaken_order(const AtomicOrderInventory &, const struct AtomicOrderSelector &,
                             FaultMutationError &);
  friend FailureOr<struct AtomicOrderResult> apply_atomic_weaken_order(const FaultMutationContext &,
                                                                       const AtomicOrderSelection &,
                                                                       AtomicOrderEdge,
                                                                       FaultMutationError &);
};

struct AtomicOrderSelector {
  // Exact takes precedence; invalid exact never falls back to ordinal.
  std::optional<AtomicOrderSelection> exact;
  size_t ordinal = 0;
};

struct AtomicOrderResult {
  AtomicOrderSelection selection;
  AtomicOrderEdge applied_edge = AtomicOrderEdge::Any;
  std::vector<AtomicOrderMember> removed_members;
  std::vector<uint8_t> image;
  uint64_t logical_mutation_count = 1;
  uint64_t physical_edit_count = 0;
};

/// @brief Enumerate linked target/wave/family rows admitted for atomic ordering faults.
[[nodiscard]] std::vector<AtomicOrderCapability> atomic_weaken_order_capabilities();

/// @brief Discover all owned atomic sites and qualify bounded release/acquire boundaries.
/// @details Unsupported forms (such as DS atomics) remain listed at their source
/// ordinal with order_supported=false and fail closed on apply.
[[nodiscard]] FailureOr<AtomicOrderInventory>
discover_atomic_weaken_order(const FaultMutationContext &context, std::string_view entry,
                             FaultMutationError &error);

/// @brief Select an exact handle or a zero-based source-order atomic ordinal.
[[nodiscard]] FailureOr<AtomicOrderSelection>
select_atomic_weaken_order(const AtomicOrderInventory &inventory,
                           const AtomicOrderSelector &selector, FaultMutationError &error);

/// @brief Replace the selected atomic's proven release or acquire boundary
///        member(s) with `s_nop 0` through `Instrumentor` (`ReplaceWithInst`)
///        on a fresh fork.
/// @details Preserves the atomic data instruction (including return behavior,
/// TH, scope, and address offset), the opposite boundary, unrelated waits and
/// cache operations, resolved kernel entry addresses, and all non-entry kernel
/// descriptor fields. `ReplaceWithInst` emits trampoline caves and may grow
/// `.text`, adjust ELF layout, and update descriptor relative entry offsets
/// (`kernel_code_entry_byte_offset`) accordingly. `AtomicOrderEdge::Any`
/// selects the release boundary when present and otherwise the acquire boundary.
[[nodiscard]] FailureOr<AtomicOrderResult>
apply_atomic_weaken_order(const FaultMutationContext &context,
                          const AtomicOrderSelection &selection, AtomicOrderEdge edge,
                          FaultMutationError &error);

} // namespace rocjitsu
