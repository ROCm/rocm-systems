// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/ordinary_acquire.h"

#include <cstdint>
#include <vector>

namespace rocjitsu {

/// @brief An acquire profile with an enabled ordinary ordering-fault recipe.
struct OrdinaryWeakenOrderCapability {
  rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID;
  uint32_t wave_size = 0;
  OrdinaryAcquireProfile profile = OrdinaryAcquireProfile::Rdna4GlobalB32;
};

struct OrdinaryWeakenOrderResult {
  OrdinaryAcquireSelection selection;
  std::vector<uint8_t> image;
  uint64_t logical_mutation_count = 1;
  uint64_t physical_edit_count = 0;
};

/// @brief Report concrete target/wave/profile rows with an enabled ordering recipe.
/// @details Acquire query support alone does not imply mutation support.
[[nodiscard]] std::vector<OrdinaryWeakenOrderCapability> ordinary_weaken_order_capabilities();

/// @brief Discover GLOBAL loads eligible for OrdinaryWeakenOrder in pristine source order.
/// @details Filters `discover_ordinary_acquires` by profile and cache boundary
/// exclusivity before assigning zero-based ordinals. A shared or redundant
/// invalidate disqualifies the load even when its address can be mutated.
/// `apply_ordinary_weaken_order()` performs replacement preflight for the whole batch.
[[nodiscard]] FailureOr<OrdinaryAcquireInventory>
discover_ordinary_weaken_order(const FaultMutationContext &context, std::string_view entry,
                               FaultMutationError &error);

/// @brief Replace the selected acquire load's proven cache-invalidation member(s)
///        with `s_nop 0` through `Instrumentor` (`ReplaceWithInst`) on a fresh
///        source fork.
/// @details Preserves the acquire load, its wait member(s), unrelated cache or
/// wait instructions, resolved kernel entry addresses, and all non-entry
/// kernel descriptor fields. `ReplaceWithInst` emits trampoline caves and may
/// grow `.text`, adjust ELF layout, and update descriptor relative entry
/// offsets (`kernel_code_entry_byte_offset`) accordingly. Each call makes an
/// independent mutant from the pristine source context.
[[nodiscard]] FailureOr<OrdinaryWeakenOrderResult>
apply_ordinary_weaken_order(const FaultMutationContext &context,
                            const OrdinaryAcquireSelection &selection, FaultMutationError &error);

} // namespace rocjitsu
