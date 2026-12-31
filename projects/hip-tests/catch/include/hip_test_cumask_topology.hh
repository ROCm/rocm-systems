/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>
#include <vector>

namespace HipTest::CuMask {

enum class Mode { Cu, ClrWgp, NativeWgp };
enum class Target { Gfx94x, Gfx11, Gfx12, Gfx125x };

struct Configuration {
  Target target;
  Mode mode;
};

/// One HIP bit selects a CU on CDNA or a whole WGP on the supported WGP targets.
inline std::optional<Configuration> configuration(std::string_view target, bool clr_wgp) {
  if (target == "gfx942" || target == "gfx950") {
    return Configuration{Target::Gfx94x, Mode::Cu};
  }
  if (target == "gfx1250" || target == "gfx1251") {
    return Configuration{Target::Gfx125x, Mode::NativeWgp};
  }
  // ROCr requires even-aligned CU pairs here even if CLR expansion is disabled.
  if (clr_wgp && (target == "gfx1100" || target == "gfx1101")) {
    return Configuration{Target::Gfx11, Mode::ClrWgp};
  }
  if (clr_wgp && (target == "gfx1200" || target == "gfx1201")) {
    return Configuration{Target::Gfx12, Mode::ClrWgp};
  }
  return std::nullopt;
}

// =================================================================================================
inline const char* mode_name(Mode mode) {
  switch (mode) {
    case Mode::Cu: return "CU";
    case Mode::ClrWgp: return "CLR WGP";
    case Mode::NativeWgp: return "native WGP";
  }
  return "unknown";
}

/// Physical coordinates before KFD skips harvested slots and interleaves XCCs.
struct Slot {
  uint32_t xcc, se, sa, unit;

  auto kfd_order() const { return std::tie(unit, sa, se, xcc); }
  bool operator<(const Slot& other) const { return kfd_order() < other.kfd_order(); }
};

// =================================================================================================
// Field positions follow assemble_smid() in CLR's amd_device_functions.h.
// gfx94x packs the XCC above a two-bit shader engine and four-bit CU index.
inline std::optional<Slot> unwrap_gfx94x(uint32_t raw) {
  if (raw >= (1u << 10)) {
    return std::nullopt;
  }
  return Slot{raw >> 6, (raw >> 4) & 3, 0, raw & 15};
}

// =================================================================================================
// Drop the optional low CU selector so either constituent of a WGP maps to the same HIP bit.
inline std::optional<Slot> unwrap_gfx11(uint32_t raw, bool has_cu_selector) {
  raw >>= has_cu_selector;
  if (raw >= (1u << 8)) {
    return std::nullopt;
  }
  return Slot{0, raw >> 5, (raw >> 4) & 1, raw & 15};
}

// =================================================================================================
// gfx1200 and gfx1201 report a WGP within a shader array on a single XCC.
inline std::optional<Slot> unwrap_gfx12(uint32_t raw) {
  if (raw >= (1u << 9)) {
    return std::nullopt;
  }
  return Slot{0, raw >> 5, (raw >> 4) & 1, raw & 15};
}

// =================================================================================================
// Native WGP targets also encode the XCC in bits 12 through 9.
inline std::optional<Slot> unwrap_gfx125x(uint32_t raw) {
  if (raw >= (1u << 13)) {
    return std::nullopt;
  }
  return Slot{raw >> 9, (raw >> 5) & 15, (raw >> 4) & 1, raw & 15};
}

// =================================================================================================
inline std::optional<Slot> DecodeSmid(Target target, uint32_t raw, bool has_cu_selector) {
  switch (target) {
    case Target::Gfx94x: return unwrap_gfx94x(raw);
    case Target::Gfx11: return unwrap_gfx11(raw, has_cu_selector);
    case Target::Gfx12: return unwrap_gfx12(raw);
    case Target::Gfx125x: return unwrap_gfx125x(raw);
  }
  return std::nullopt;
}

using LogicalBits = std::map<Slot, uint32_t>;

// =================================================================================================
/// Reconstruct KFD mask order from the complete set of active physical slots.
inline std::optional<LogicalBits> BuildLogicalBitMap(const std::set<Slot>& active,
                                                    uint32_t logical_count) {
  if (active.empty() || active.size() != logical_count) {
    return std::nullopt;
  }

  // Rank active slots within each shader array so harvested slots leave no gaps.
  // KFD orders slots by rank, then by shader array and shader engine.
  std::map<uint32_t, uint32_t> xcc_counts;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> next_rank;
  std::vector<std::pair<Slot, Slot>> ranked;
  for (const auto& slot : active) {
    ++xcc_counts[slot.xcc];
    const auto rank = next_rank[{slot.xcc, slot.se, slot.sa}]++;
    ranked.emplace_back(Slot{slot.xcc, slot.se, slot.sa, rank}, slot);
  }
  // Interleaving every Nth bit across N XCCs requires contiguous IDs and equal capacity.
  const auto first_xcc = xcc_counts.begin()->first;
  uint32_t xcc_index = 0;
  for (const auto& [xcc, count] : xcc_counts) {
    if (xcc != first_xcc + xcc_index++ || count != xcc_counts.begin()->second) {
      return std::nullopt;
    }
  }

  // Compact each XCC independently. XCCs may have different harvest patterns,
  // so a global sort by local rank would interleave the wrong SEs after a hole.
  std::sort(ranked.begin(), ranked.end());
  LogicalBits logical_bits;
  std::map<uint32_t, uint32_t> next_bit;
  for (const auto& [ranked_slot, physical_slot] : ranked) {
    const auto xcc = ranked_slot.xcc;
    logical_bits.emplace(physical_slot, next_bit[xcc]++ * xcc_counts.size() + xcc - first_xcc);
  }
  return logical_bits;
}

// =================================================================================================
/// Return the HIP bit for an observed SMID. A missing slot invalidates the observation.
inline std::optional<uint32_t> unwrap_smid(Target target, const LogicalBits& logical_bits,
                                          uint32_t raw, bool has_cu_selector = false) {
  const auto slot = DecodeSmid(target, raw, has_cu_selector);
  if (!slot) {
    return std::nullopt;
  }
  const auto it = logical_bits.find(*slot);
  if (it == logical_bits.end()) {
    return std::nullopt;
  }
  return it->second;
}

/// HIP bit zero is the low bit of the first 32-bit word.
using Mask = std::vector<uint32_t>;

// =================================================================================================
inline void set_bit(Mask& mask, uint32_t bit) { mask[bit / 32] |= 1u << (bit % 32); }

}  // namespace HipTest::CuMask
