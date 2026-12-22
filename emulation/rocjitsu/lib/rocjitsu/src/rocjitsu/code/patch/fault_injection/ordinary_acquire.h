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

/// @brief A family-specific acquire shape proving at least Agent scope.
enum class OrdinaryAcquireProfile {
  Cdna5GlobalB32,
  Rdna4GlobalB32,
  Cdna34GlobalDword,
  Rdna3GlobalB32Pair
};
enum class OrdinaryAcquirePath { SameBlock, ExactFallthroughJoin, ExactSelfLoopExit };

/// @brief One exact pristine instruction used by a bounded acquire proof.
struct OrdinaryAcquireMember {
  uint64_t offset = 0;
  uint32_t instruction_size = 0;
  std::string form;
  bool operator==(const OrdinaryAcquireMember &) const = default;
};

/// @brief One acquire-qualified load and its exact cache/wait association.
/// @details `offset` and member offsets locate instructions in pristine `.text`.
/// `byte_offset` is the signed displacement encoded in the load; an instruction
/// at `offset = 0` can encode `byte_offset = -4`. Cache and wait members are
/// ordered by source offset. CDNA5 includes the wait that completes the invalidate
/// and allows SE-scope invalidation on gfx1250/gfx1251, which do not use MTYPE NC.
/// On RDNA4 the invalidate must cover the load's scope. `raw_scope` describes the
/// encoded GFX12 load scope when present. Legacy profiles prove at least Agent
/// scope with native load controls and leave `raw_scope` absent. The `container_*`
/// fields describe the load's function extent. This query does not advertise any
/// particular mutation or execution support.
struct OrdinaryAcquireSite {
  uint64_t offset = 0;
  uint32_t instruction_size = 0;
  std::string form;
  OrdinaryAcquireProfile profile = OrdinaryAcquireProfile::Cdna5GlobalB32;
  int32_t byte_offset = 0;
  std::optional<uint32_t> raw_scope;
  OrdinaryAcquirePath path = OrdinaryAcquirePath::SameBlock;
  uint64_t container_entry = 0;
  uint64_t container_size = 0;
  std::string container_name;
  // Order weakening requires a single load and a single covering boundary.
  // Check for bypass entries, earlier scoped loads sharing the boundary and
  // another covering invalidate before the next read on the straight-line path.
  bool cache_boundary_exclusive = false;
  std::vector<OrdinaryAcquireMember> cache_members;
  std::vector<OrdinaryAcquireMember> wait_members;
  std::vector<FaultMutationOwner> affected_owners;
  bool operator==(const OrdinaryAcquireSite &) const = default;
};

struct OrdinaryAcquireRecord;
class OrdinaryAcquireSelection;

/// @brief Value records that do not prolong the pristine context's lifetime.
class OrdinaryAcquireInventory {
public:
  std::span<const OrdinaryAcquireSite> sites() const;

private:
  std::shared_ptr<const OrdinaryAcquireRecord> record_;
  friend FailureOr<OrdinaryAcquireInventory>
  discover_ordinary_acquires(const FaultMutationContext &, std::string_view, FaultMutationError &);
  friend FailureOr<OrdinaryAcquireInventory>
  discover_ordinary_weaken_order(const FaultMutationContext &, std::string_view,
                                 FaultMutationError &);
  friend FailureOr<OrdinaryAcquireSelection>
  select_ordinary_acquire(const OrdinaryAcquireInventory &, const struct OrdinaryAcquireSelector &,
                          FaultMutationError &);
};

/// @brief An exact source-bound acquire operation shared by FI recipes.
class OrdinaryAcquireSelection {
public:
  const OrdinaryAcquireSite &site() const { return site_; }
  const FaultMutationOwner *owner() const;

private:
  OrdinaryAcquireSite site_;
  std::shared_ptr<const OrdinaryAcquireRecord> record_;
  friend FailureOr<OrdinaryAcquireSelection>
  select_ordinary_acquire(const OrdinaryAcquireInventory &, const struct OrdinaryAcquireSelector &,
                          FaultMutationError &);
  friend FailureOr<struct OrdinaryWrongAddressResult>
  apply_ordinary_wrong_address(const FaultMutationContext &, const OrdinaryAcquireSelection &,
                               std::optional<uint32_t>, FaultMutationError &);
  friend FailureOr<struct OrdinaryWeakenOrderResult>
  apply_ordinary_weaken_order(const FaultMutationContext &, const OrdinaryAcquireSelection &,
                              FaultMutationError &);
};

struct OrdinaryAcquireSelector {
  // Exact takes precedence; invalid exact never falls back to ordinal.
  std::optional<OrdinaryAcquireSelection> exact;
  size_t ordinal = 0;
};

/// @brief Discover supported family-specific acquire-qualified GLOBAL loads.
/// @details Inventories contain qualified sites only, in pristine source order.
/// Endpoint owners must be complete and equal; the kernel name only selects a
/// real affected owner. Shared helper container identity is preserved separately.
/// An exact load-to-invalidate fallthrough may cross an ELF function boundary,
/// with each side's instructions contained in its endpoint's function extent.
/// CDNA5 requires a completion wait within 64 bytes of the invalidate's end,
/// along an exact straight-line path in the invalidate's container with the same owners.
/// Facts and source handles expire with the context. Successful discovery proves
/// neither that a future rewrite can be emitted nor runtime/detector behavior.
[[nodiscard]] FailureOr<OrdinaryAcquireInventory>
discover_ordinary_acquires(const FaultMutationContext &, std::string_view, FaultMutationError &);

/// @brief Select an exact handle or a zero-based qualified-load ordinal.
[[nodiscard]] FailureOr<OrdinaryAcquireSelection>
select_ordinary_acquire(const OrdinaryAcquireInventory &, const OrdinaryAcquireSelector &,
                        FaultMutationError &);

} // namespace rocjitsu
