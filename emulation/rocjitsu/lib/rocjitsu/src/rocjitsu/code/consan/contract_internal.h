// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/code/consan/encoding.h"

namespace rocjitsu::consan::wire {

constexpr uint64_t kFlatExclusionWireBytes = 20;
constexpr uint64_t flat_exclusion_table_bytes(uint64_t count) {
  return count == 0 ? 0 : 4 + count * kFlatExclusionWireBytes;
}

inline uint64_t selection_bytes(const Manifest &manifest) {
  return (manifest.cell_selection == CellSelection{} ? 0 : 12) +
         (manifest.workgroup_selection == WorkgroupSelection{} ? 0 : 12) +
         (manifest.site_selection == SiteSelection{}
              ? 0
              : 16 + 12 * uint64_t{manifest.excluded_sites.size()});
}

// Includes the manifest envelope. Call after validating the variable record counts.
uint64_t manifest_bytes(const Manifest &manifest);

void encode_identity(Encoder &encoder, const ImageIdentity &identity);
bool decode_identity(Decoder &decoder, ImageIdentity &identity);
void encode_entry(Encoder &encoder, const EntryFacts &entry);
bool decode_entry(Decoder &decoder, EntryFacts &entry, uint32_t string_limit);

} // namespace rocjitsu::consan::wire
