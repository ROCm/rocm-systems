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

/// @brief Discover acquire-qualified GLOBAL loads admitted by the ordinary
///        ordering-weakening recipe (`011`), in pristine source order.
/// @details Reuses shared acquire discovery (`discover_ordinary_acquires`) and
/// filters to sites admitted by `011`'s target/wave/profile and exclusive
/// cache-boundary checks before forming zero-based qualified ordinals, so
/// rejected acquire sites do not consume `011` ordinals or mask subsequent
/// qualified candidates. Admission reflects FI-level `011` qualification only
/// and does not run BI replacement preflight (such as interior-reference,
/// branch-range, or transaction checks), which runs atomically during
/// `apply_ordinary_weaken_order()`.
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
