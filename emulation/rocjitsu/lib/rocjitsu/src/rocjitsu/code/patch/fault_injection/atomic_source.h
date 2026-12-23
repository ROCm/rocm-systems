// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/fault_mutation_context.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu::fault_mutation_detail {

inline constexpr std::array<rj_code_target_id_t, 7> kAtomicTargets = {
    ROCJITSU_CODE_TARGET_GFX1100, ROCJITSU_CODE_TARGET_GFX1200, ROCJITSU_CODE_TARGET_GFX1201,
    ROCJITSU_CODE_TARGET_GFX942,  ROCJITSU_CODE_TARGET_GFX950,  ROCJITSU_CODE_TARGET_GFX1250,
    ROCJITSU_CODE_TARGET_GFX1251};

bool atomic_mnemonic(std::string_view form);

struct AtomicSourceSite {
  uint64_t offset;
  std::string form;
  amdgpu::Operation operation;
  std::vector<uint32_t> words;
  bool standalone_instruction;
  std::vector<FaultMutationOwner> affected_owners;
  uint32_t size() const { return static_cast<uint32_t>(words.size() * sizeof(uint32_t)); }
  bool operator==(const AtomicSourceSite &) const = default;
};

class AtomicSourceRecord {
public:
  std::weak_ptr<const AmdGpuCodeObject> source;
  FaultMutationSection section;
  FaultMutationOwner owner;
  std::vector<AtomicSourceSite> sites;

  static FailureOr<AtomicSourceRecord> discover(const FaultMutationContext &, std::string_view,
                                                FaultMutationError &);
  std::optional<size_t> index_at(uint64_t offset) const;
};

// An engaged exact request has precedence even if its record is missing or expired.
struct AtomicSourceExact {
  const AtomicSourceRecord *record;
  uint64_t offset;
};
FailureOr<size_t> select_atomic_source(const AtomicSourceRecord *inventory,
                                       std::optional<AtomicSourceExact> exact, size_t ordinal,
                                       FaultMutationError &error);
FailureOr<size_t> identify_atomic_source(const FaultMutationContext &context,
                                         AtomicSourceExact exact, FaultMutationError &error);
// Recheck the selected extent, source bytes, and decoded identity before deriving a replacement.
Result check_atomic_source(const FaultMutationContext &context, const AtomicSourceRecord &record,
                           const AtomicSourceSite &site, FaultMutationError &error);
FailureOr<std::vector<uint8_t>> emit_atomic_replacement(const FaultMutationContext &context,
                                                        const AtomicSourceSite &site,
                                                        std::span<const uint32_t> replacement,
                                                        FaultMutationError &error);

} // namespace rocjitsu::fault_mutation_detail
