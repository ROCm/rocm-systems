// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/fault_injection/ordinary_acquire.h"

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace rocjitsu {

// Shared with later FI recipes. Only the context keeps the strong source owner;
// snapshots include load/cache/wait and the exact bookkeeping/branch proof.
struct OrdinaryAcquireRecord {
  std::weak_ptr<const AmdGpuCodeObject> source;
  FaultMutationSection section;
  FaultMutationOwner owner;
  std::vector<OrdinaryAcquireSite> sites;
  std::map<uint64_t, std::vector<uint8_t>> source_bytes;
};

[[nodiscard]] bool valid_ordinary_acquire_extent(const FaultMutationSection &section,
                                                 std::span<const uint8_t> image, uint64_t offset,
                                                 uint64_t size);

[[nodiscard]] Result validate_ordinary_acquire_identity(
    const OrdinaryAcquireRecord *record, const OrdinaryAcquireSite &site,
    const std::shared_ptr<const AmdGpuCodeObject> &source, FaultMutationError &error);

[[nodiscard]] Result validate_ordinary_acquire_proof(const OrdinaryAcquireRecord &record,
                                                     std::span<const uint8_t> image,
                                                     FaultMutationError &error);

} // namespace rocjitsu
