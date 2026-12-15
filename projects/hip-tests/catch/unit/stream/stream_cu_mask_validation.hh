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

namespace StreamCuMask {

enum class Mode { Cu, ClrWgp, NativeWgp };
enum class Target { Gfx94x, Gfx11, Gfx12, Gfx125x };

struct Configuration {
  Target target;
  Mode mode;
};

inline std::optional<Configuration> configuration(std::string_view target, bool clr_wgp) {
  if (target == "gfx942" || target == "gfx950") return Configuration{Target::Gfx94x, Mode::Cu};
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

inline const char* mode_name(Mode mode) {
  switch (mode) {
    case Mode::Cu: return "CU";
    case Mode::ClrWgp: return "CLR WGP";
    case Mode::NativeWgp: return "native WGP";
  }
  return "unknown";
}

struct Slot {
  uint32_t xcc, se, sa, unit;

  auto kfd_order() const { return std::tie(unit, sa, se, xcc); }
  bool operator<(const Slot& other) const { return kfd_order() < other.kfd_order(); }
};

// Layouts from CLR's amd_device_functions.h (assemble_smid). The optional
// gfx11 CU selector identifies a constituent of the WGP and is dropped here.
inline std::optional<Slot> unwrap_gfx94x(uint32_t raw) {
  if (raw >= (1u << 10)) return std::nullopt;
  return Slot{raw >> 6, (raw >> 4) & 3, 0, raw & 15};
}

inline std::optional<Slot> unwrap_gfx11(uint32_t raw, bool has_cu_selector) {
  raw >>= has_cu_selector;
  if (raw >= (1u << 8)) return std::nullopt;
  return Slot{0, raw >> 5, (raw >> 4) & 1, raw & 15};
}

inline std::optional<Slot> unwrap_gfx12(uint32_t raw) {
  if (raw >= (1u << 9)) return std::nullopt;
  return Slot{0, raw >> 5, (raw >> 4) & 1, raw & 15};
}

inline std::optional<Slot> unwrap_gfx125x(uint32_t raw) {
  if (raw >= (1u << 13)) return std::nullopt;
  return Slot{raw >> 9, (raw >> 5) & 15, (raw >> 4) & 1, raw & 15};
}

inline std::optional<Slot> decode_smid(Target target, uint32_t raw, bool has_cu_selector) {
  switch (target) {
    case Target::Gfx94x: return unwrap_gfx94x(raw);
    case Target::Gfx11: return unwrap_gfx11(raw, has_cu_selector);
    case Target::Gfx12: return unwrap_gfx12(raw);
    case Target::Gfx125x: return unwrap_gfx125x(raw);
  }
  return std::nullopt;
}

using LogicalBits = std::map<Slot, uint32_t>;

inline std::optional<LogicalBits> build_logical_bits(const std::set<Slot>& active,
                                                     uint32_t logical_count) {
  if (active.empty() || active.size() != logical_count) return std::nullopt;

  // KFD ranks the enabled physical slots within each SH, then walks local
  // rank, SH and SE. Each XCC supplies every Nth bit, with N XCCs in the node.
  // Only contiguous XCC partitions with equal capacity have a dense mapping.
  std::map<uint32_t, uint32_t> xcc_counts;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> next_rank;
  std::vector<std::pair<Slot, Slot>> ranked;
  for (const auto& slot : active) {
    ++xcc_counts[slot.xcc];
    const auto rank = next_rank[{slot.xcc, slot.se, slot.sa}]++;
    ranked.emplace_back(Slot{slot.xcc, slot.se, slot.sa, rank}, slot);
  }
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

inline std::optional<uint32_t> unwrap_smid(Target target, const LogicalBits& logical_bits,
                                          uint32_t raw, bool has_cu_selector = false) {
  const auto slot = decode_smid(target, raw, has_cu_selector);
  if (!slot) return std::nullopt;
  const auto it = logical_bits.find(*slot);
  if (it == logical_bits.end()) return std::nullopt;
  return it->second;
}

using Mask = std::vector<uint32_t>;

inline void set_bit(Mask& mask, uint32_t bit) { mask[bit / 32] |= 1u << (bit % 32); }

inline uint32_t unexpected_bits(uint32_t encountered, uint32_t expected) {
  return encountered & ~expected;
}

enum class Match { Exact, Subset, WrongBits, Empty };

inline Match compare(const Mask& encountered, const Mask& expected) {
  if (encountered.size() != expected.size()) return Match::WrongBits;
  bool nonempty = false;
  for (size_t i = 0; i < encountered.size(); ++i) {
    if (unexpected_bits(encountered[i], expected[i])) return Match::WrongBits;
    nonempty |= encountered[i] != 0;
  }
  if (!nonempty) return Match::Empty;
  return encountered == expected ? Match::Exact : Match::Subset;
}

}  // namespace StreamCuMask
