// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/text_padding.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/relocation_function_table.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <iterator>
#include <span>

namespace rocjitsu {

TextAlignmentGaps::TextAlignmentGaps(const CodeObject &object, rocjitsu::IsaFamily arch) {
  if ((arch != IsaFamily::Rdna3 && arch != IsaFamily::Rdna4) ||
      object.text_sections().size() != 1) {
    return;
  }
  const auto *elf = dynamic_cast<const AmdGpuCodeObject *>(&object);
  if (!elf) {
    return;
  }
  const Section &text = *object.text_sections().front();
  const std::span bytes(text.data(), text.size());
  uint64_t end = 0;
  const auto visit = [&](const TextFunctionSymbolRange &range, bool sized) {
    if (sized && end != 0 && end < range.start_offset &&
        std::ranges::all_of(bytes.subspan(end, range.start_offset - end),
                            [](auto byte) { return byte == 0; })) {
      gaps_.push_back({end, range.start_offset});
    }
    end = std::max(end, range.start_offset + range.size);
  };
  if (arch == IsaFamily::Rdna3) {
    const IsaTargetDescriptor *target = default_isa_target_registry().find(elf->target_id());
    if (target == nullptr || target->family != arch) {
      return;
    }
    // An inferred extent runs to the next entry. It blocks padding on both
    // sides of an unsized function, while a unique sized alias remains usable.
    for (const TextFunctionSymbolExtent &extent :
         discover_text_function_symbol_extents(*elf, /*reject_invalid=*/true)) {
      visit(extent.range, !extent.inferred_from_zero);
    }
  } else {
    for (const TextFunctionSymbolRange &range : discover_text_function_symbol_ranges(*elf)) {
      visit(range, true);
    }
  }
}

bool TextAlignmentGaps::contains(uint64_t byte_offset) const {
  const auto next = std::ranges::upper_bound(gaps_, byte_offset, {}, &Gap::begin);
  return next != gaps_.begin() && byte_offset < std::prev(next)->end;
}

} // namespace rocjitsu
