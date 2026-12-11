// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file pc_links.h
/// @brief What `s_getpc` chains compute, recorded by indirect-branch discovery.

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu {

/// @brief How a getpc chain encodes the delta it adds to the PC.
enum class PcLiteralForm : uint8_t {
  None,         ///< No delta step: the pair holds the PC itself.
  SplitAdd,     ///< `s_add_u32` of a low literal, then `s_addc_u32` of the high half.
  SplitSub,     ///< `s_sub_u32` of a low literal, then `s_subb_u32` of the high half.
  Lit64,        ///< One `s_add_nc_u64` with a 64-bit literal.
  TempRegister, ///< A delta built in other SGPRs, then added to the pair.
  Unrecorded,   ///< More than one delta step, or an operand this record cannot place.
};

/// @brief Where a chain's delta literals sit in `.text`.
struct PcLiteralOperands {
  PcLiteralForm form = PcLiteralForm::None;
  /// Text offset of the low, or only, literal. Meaningful for SplitAdd, SplitSub and Lit64.
  uint64_t low_offset = 0;
  /// Text offset of the high-half literal. Empty when the high half is an inline constant or the
  /// form has no separate high half.
  std::optional<uint64_t> high_offset;

  friend bool operator==(const PcLiteralOperands &, const PcLiteralOperands &) = default;
};

/// @brief One value the pair a getpc chain wrote was observed to hold.
///
/// @details Discovery observes the pair, in the getpc's own block, wherever an instruction reads or
/// overwrites it, at a direct call, and at the end of the block; and wherever an `s_setpc_b64` or
/// `s_swappc_b64` it resolves consumes it, in any block. A value that leaves the block is not
/// followed further.
struct PcLink {
  uint64_t getpc_offset = 0;
  int64_t target_text_offset = 0; ///< The value, relative to `.text`.
  /// False when the value is only partly built (a low half whose high half has not been
  /// added yet).
  bool resolved = false;
  PcLiteralOperands literals;

  friend bool operator==(const PcLink &, const PcLink &) = default;
};

/// @brief The links one discovery run recorded, ordered by getpc offset, without duplicates.
class PcLinkTable {
public:
  PcLinkTable() = default;
  explicit PcLinkTable(std::vector<PcLink> links);

  [[nodiscard]] std::span<const PcLink> links() const { return links_; }
  /// @brief The links of the getpc at @p getpc_offset; empty when discovery never observed it.
  [[nodiscard]] std::span<const PcLink> links_for(uint64_t getpc_offset) const;

private:
  std::vector<PcLink> links_;
};

/// @brief What a link's value addresses.
enum class PcLinkTargetKind : uint8_t {
  Code,    ///< Inside `.text`.
  Data,    ///< Inside, or one past the end of, an allocated non-executable section.
  Unknown, ///< Unresolved, or outside both.
};

/// @brief Section-relative location of a link's value.
struct PcLinkTarget {
  PcLinkTargetKind kind = PcLinkTargetKind::Unknown;
  size_t section_index = 0;
  uint64_t section_offset = 0;
};

/// @brief Locate the value of @p link in the code object whose section headers are @p sections.
///
/// @param text_section_index Index of the `.text` section that discovery analyzed.
[[nodiscard]] PcLinkTarget classify_pc_link_target(const PcLink &link,
                                                   std::span<const Elf64_Shdr> sections,
                                                   size_t text_section_index);

/// @brief What one getpc refers to, given all of its links.
///
/// @details Code when every link is resolved and inside `.text`. Data when the getpc has exactly
/// one link, resolved, in allocated data; that link's literals are the ones to rebase. Unknown
/// otherwise, including a getpc with no links.
[[nodiscard]] PcLinkTarget classify_pc_getpc(std::span<const PcLink> links,
                                             std::span<const Elf64_Shdr> sections,
                                             size_t text_section_index);

} // namespace rocjitsu
