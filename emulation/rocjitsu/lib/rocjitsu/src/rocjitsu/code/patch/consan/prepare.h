// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/image/facts.h"
#include "rocjitsu/code/patch/consan/input.h"

namespace rocjitsu::consan {

struct PreparedArtifact {
  Manifest manifest;
  std::vector<uint8_t> image;
};

/// @brief Prepare one exact original image without runtime allocations or handles.
[[nodiscard]] FailureOr<PreparedArtifact>
prepare(std::span<const uint8_t> original, const TargetProfile &target, std::string_view entry,
        InputError &error, FlatPolicy flat_policy = FlatPolicy::Likely,
        SiteSelection site_selection = {}, WorkgroupSelection workgroups = {},
        CellSelection cells = {}, uint32_t address_groups_per_site = kAddressGroupsPerSite);

struct PreparedImageArtifact {
  ImageFacts facts;
  std::vector<uint8_t> image;
};

/// @brief Prepare one coherent image with explicit selected entry names.
/// @details Execution tracing records no LDS sites and requires the default flat policy and
/// selectors and quota.
[[nodiscard]] FailureOr<PreparedImageArtifact>
prepare_image(std::span<const uint8_t> original, const TargetProfile &target,
              std::span<const std::string_view> entries, InputError &error,
              FlatPolicy flat_policy = FlatPolicy::Likely,
              ScopeKind scope = ScopeKind::NativeLdsNoSynchronization,
              SiteSelection site_selection = {}, WorkgroupSelection workgroups = {},
              CellSelection cells = {}, uint32_t address_groups_per_site = kAddressGroupsPerSite);

/// @brief Validate shared images/CFG/maps and analysis-specific preservation.
/// @details Verify image identity, descriptor/note resources, branch boundaries,
/// original operation multiplicity, probe placement and owning static mappings.
/// Canonical re-lowering checks consistency, not the correctness of its own
/// algorithm; independent state/publication tests exercise that behavior.
[[nodiscard]] Result validate_prepared(std::span<const uint8_t> original,
                                       const PreparedArtifact &artifact, InputError &error);

} // namespace rocjitsu::consan
