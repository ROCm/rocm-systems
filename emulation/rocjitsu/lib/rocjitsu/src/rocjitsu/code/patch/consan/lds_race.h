// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"

#include <memory>
#include <span>
#include <vector>

namespace rocjitsu {
class BasicBlock;
class Instruction;
} // namespace rocjitsu

namespace rocjitsu::consan {
struct LocalHelper;
struct InputError;
struct InputProgram;

/// @brief A decoder-qualified physical access; addresses remain runtime operands.
struct NativeLdsAccess {
  uint32_t site = 0;
  uint64_t original_offset = 0;
  AccessKind kind = AccessKind::Read;
  uint16_t address_vgpr = 0;
  std::optional<uint16_t> scalar_base = std::nullopt;
  bool scaled_vector_offset = false;
  int32_t immediate_bytes = 0;
  uint32_t guest_size = 8;
  uint16_t tensor_d0 = 0;
  uint16_t tensor_d1 = 0;
  uint16_t tensor_d2 = 0;
  uint16_t tensor_d3 = 0;
  // Decoded width in bytes. Tensor DMA uses zero for descriptor-derived record widths.
  uint32_t width = 0;
  LdsRangeRecipe lds_ranges{};
  AccessOrigin origin = AccessOrigin::Native;
  FlatAssumption assumption = FlatAssumption::None;
  UniformStoreProof uniform_store_proof = UniformStoreProof::None;
  // Original same-block VM or ASYNC drain for an LDS transfer, zero otherwise.
  uint64_t original_completion_wait = 0;
};

struct FlatSitePolicy {
  const RegisterSet &shared_high;
  const RegisterSet &non_group_high;
  const RegisterSet &selected_shared_high;
  FlatPolicy mode;
  std::vector<FlatExclusion> &exclusions;
  std::optional<AccessKind> helper_api = {};
};

/// @brief Qualify LDS scope and select sites without owning binary/CFG machinery.
[[nodiscard]] Result qualify_lds_race_entry(const InputProgram &program, InputError &error);
[[nodiscard]] Result qualify_lds_race_block(const BasicBlock &block, InputError &error);

/// @brief Qualify original workgroup barrier groups and populate program.barriers.
/// @details Require no outstanding original LDS at the signal and a matching
/// wait in the same block, with no intervening memory or synchronization. Acyclic
/// groups must dominate exits; the qualified single-block loop uses repeated epochs.
[[nodiscard]] Result qualify_lds_race_barrier(InputProgram &program,
                                              std::span<BasicBlock *const> blocks,
                                              const LocalHelper &call, InputError &error);

/// @brief Order the reachable CFG, deferring conditional self-edges to barrier qualification.
/// @details Reject all other cycles. The input collector uses this order to preserve
/// increasing native LDS access PCs along paths with backward trampoline edges.
/// A deferred self-edge is admitted only if qualify_lds_race_barrier() later succeeds.
[[nodiscard]] FailureOr<std::vector<const BasicBlock *>>
qualify_lds_race_cfg(std::span<const std::unique_ptr<BasicBlock>> blocks, const LocalHelper &call,
                     InputError &error);
[[nodiscard]] Result
classify_lds_race_instruction(const Instruction &instruction, rocjitsu::IsaFamily arch,
                              uint32_t allocated_vgprs, std::vector<NativeLdsAccess> &accesses,
                              InputError &error, const FlatSitePolicy *flat_policy = nullptr,
                              uint32_t allocated_sgprs = 0);
[[nodiscard]] FailureOr<uint32_t> lds_race_row_stride(size_t sites, InputError &error,
                                                      bool has_barriers,
                                                      uint32_t quota = kAddressGroupsPerSite,
                                                      bool publication = false);

/// @brief Check decoded LDS multiplicity and original bytes independently of emission.
[[nodiscard]] Result validate_lds_race_accesses(const InputProgram &program,
                                                const Manifest &manifest,
                                                std::span<BasicBlock *const> blocks,
                                                std::span<const uint8_t> prepared_text,
                                                InputError &error);

} // namespace rocjitsu::consan
