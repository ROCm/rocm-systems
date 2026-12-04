// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/pc_links.h"

#include <algorithm>
#include <tuple>
#include <utility>

namespace rocjitsu {

PcLinkTable::PcLinkTable(std::vector<PcLink> links) : links_(std::move(links)) {
  const auto key = [](const PcLink &link) {
    return std::tuple(link.getpc_offset, link.target_text_offset, link.resolved, link.literals.form,
                      link.literals.low_offset, link.literals.high_offset);
  };
  std::ranges::sort(links_, {}, key);
  const auto duplicates = std::ranges::unique(links_);
  links_.erase(duplicates.begin(), duplicates.end());
}

std::span<const PcLink> PcLinkTable::links_for(uint64_t getpc_offset) const {
  const auto [first, last] =
      std::ranges::equal_range(links_, getpc_offset, {}, &PcLink::getpc_offset);
  return {first, last};
}

PcLinkTarget classify_pc_link_target(const PcLink &link, std::span<const Elf64_Shdr> sections,
                                     size_t text_section_index) {
  if (!link.resolved || text_section_index >= sections.size()) {
    return {};
  }
  const Elf64_Shdr &text = sections[text_section_index];
  if (link.target_text_offset >= 0 &&
      static_cast<uint64_t>(link.target_text_offset) < text.sh_size) {
    return {.kind = PcLinkTargetKind::Code,
            .section_index = text_section_index,
            .section_offset = static_cast<uint64_t>(link.target_text_offset)};
  }
  const std::optional<uint64_t> vaddr = add_signed_offset(text.sh_addr, link.target_text_offset);
  if (!vaddr) {
    return {};
  }
  const std::optional<AllocatedDataSectionAddress> data =
      resolve_pc_relative_data_section_address(sections, *vaddr, text.sh_addr, text.sh_size);
  if (!data) {
    return {};
  }
  return {.kind = PcLinkTargetKind::Data,
          .section_index = data->section_index,
          .section_offset = data->section_offset};
}

PcLinkTarget classify_pc_getpc(std::span<const PcLink> links, std::span<const Elf64_Shdr> sections,
                               size_t text_section_index) {
  if (links.empty()) {
    return {};
  }
  if (links.size() == 1) {
    return classify_pc_link_target(links.front(), sections, text_section_index);
  }
  for (const PcLink &link : links) {
    if (classify_pc_link_target(link, sections, text_section_index).kind !=
        PcLinkTargetKind::Code) {
      return {};
    }
  }
  return {.kind = PcLinkTargetKind::Code, .section_index = text_section_index};
}

} // namespace rocjitsu
