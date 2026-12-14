// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/lds_banks/bank_model.h"

#include <algorithm>
#include <array>
#include <bit>

namespace rocjitsu::plugins::lds_banks {
namespace {

constexpr uint32_t kBanks = 64;

/// @brief gfx950 phase of a lane of the wave64, as a function of its index.
///
/// @details Bit5, Bit54 and Bit543 take the lane bits their digits name;
/// Read96 and Read128 also XOR lower lane bits into them (docs/plugins.md,
/// "LDS Banks Plugin").
enum class PhaseFn : uint8_t { Bit5, Bit54, Bit543, Read96, Read128 };

struct Gfx950Row {
  std::string_view mnemonic;
  uint32_t period;
  PhaseFn phase;
};

constexpr Gfx950Row kGfx950[] = {
    {"ds_read_b32", 32, PhaseFn::Bit5},        {"ds_read_b64", 64, PhaseFn::Bit5},
    {"ds_read_b64_tr_b16", 64, PhaseFn::Bit5}, {"ds_read_b96", 32, PhaseFn::Read96},
    {"ds_read_b128", 64, PhaseFn::Read128},    {"ds_write_b32", 32, PhaseFn::Bit5},
    {"ds_write_b64", 32, PhaseFn::Bit54},      {"ds_write_b96", 32, PhaseFn::Bit543},
    {"ds_write_b128", 32, PhaseFn::Bit543},    {"ds_read_u8", 32, PhaseFn::Bit5},
    {"ds_read_i8", 32, PhaseFn::Bit5},         {"ds_read_u16", 32, PhaseFn::Bit5},
    {"ds_read_i16", 32, PhaseFn::Bit5},        {"ds_write_b8", 32, PhaseFn::Bit5},
    {"ds_write_b16", 32, PhaseFn::Bit5},       {"ds_read2_b32", 32, PhaseFn::Bit5},
    {"ds_read2_b64", 32, PhaseFn::Bit54},      {"ds_read2st64_b32", 32, PhaseFn::Bit5},
    {"ds_read2st64_b64", 32, PhaseFn::Bit54},  {"ds_write2_b32", 32, PhaseFn::Bit5},
    {"ds_write2_b64", 32, PhaseFn::Bit54},     {"ds_write2st64_b32", 32, PhaseFn::Bit5},
    {"ds_write2st64_b64", 32, PhaseFn::Bit54},
};

/// @brief Row for an opcode missing from kGfx950: that of the opcode with the
///        same direction and request size.
Gfx950Row gfx950_fallback(const DsIssue &issue) {
  const bool dual = !issue.secondary_addresses.empty();
  const uint32_t bytes = issue.bytes_per_lane;
  if (dual)
    return {{}, 32, bytes <= 4 ? PhaseFn::Bit5 : PhaseFn::Bit54};
  if (issue.is_load) {
    if (bytes <= 4)
      return {{}, 32, PhaseFn::Bit5};
    if (bytes <= 8)
      return {{}, 64, PhaseFn::Bit5};
    if (bytes <= 12)
      return {{}, 32, PhaseFn::Read96};
    return {{}, 64, PhaseFn::Read128};
  }
  if (bytes <= 4)
    return {{}, 32, PhaseFn::Bit5};
  if (bytes <= 8)
    return {{}, 32, PhaseFn::Bit54};
  return {{}, 32, PhaseFn::Bit543};
}

uint32_t gfx950_phase(PhaseFn function, uint32_t lane) {
  const uint32_t bit2 = (lane >> 2) & 1;
  const uint32_t bit3 = (lane >> 3) & 1;
  const uint32_t bit4 = (lane >> 4) & 1;
  const uint32_t bit5 = (lane >> 5) & 1;
  switch (function) {
  case PhaseFn::Bit5:
    return bit5;
  case PhaseFn::Bit54:
    return (lane >> 4) & 3;
  case PhaseFn::Bit543:
    return (lane >> 3) & 7;
  case PhaseFn::Read96:
    return (bit5 << 2) | ((bit4 ^ bit2) << 1) | bit3;
  case PhaseFn::Read128:
    return (bit5 << 1) | (bit4 ^ bit3 ^ bit2);
  }
  return 0;
}

uint32_t phase_count(PhaseFn function) {
  switch (function) {
  case PhaseFn::Bit5:
    return 2;
  case PhaseFn::Bit54:
  case PhaseFn::Read128:
    return 4;
  case PhaseFn::Bit543:
  case PhaseFn::Read96:
    return 8;
  }
  return 1;
}

/// @brief One phase's dword requests: at most 64 lanes of 16 bytes, which
///        span 5 dwords when misaligned.
class Phase {
public:
  void add_bytes(uint32_t lane, uint64_t address, uint32_t bytes) {
    add_bytes(lane, address, bytes, address);
  }

  /// @brief lane_address is the lane's request address, which the conflict
  ///        example reports.
  void add_bytes(uint32_t lane, uint64_t address, uint32_t bytes, uint64_t lane_address) {
    for (uint64_t dword = address / 4; dword <= (address + bytes - 1) / 4 && count_ < kCapacity;
         ++dword)
      entries_[count_++] = {dword, lane_address, static_cast<uint8_t>(lane)};
  }

  bool empty() const { return count_ == 0; }

  /// @brief Adds the phase's cycles: the largest number of distinct dwords
  ///        that fall in one bank.
  void cost(uint32_t period, uint32_t phase_id, IssueCost &out) {
    std::sort(entries_.begin(), entries_.begin() + count_,
              [](const Entry &lhs, const Entry &rhs) { return lhs.dword < rhs.dword; });
    std::array<uint32_t, kBanks> per_residue{};
    uint32_t distinct = 0;
    for (uint32_t index = 0; index < count_; ++index) {
      if (index > 0 && entries_[index].dword == entries_[index - 1].dword)
        continue;
      ++distinct;
      ++per_residue[entries_[index].dword % period];
    }
    const auto worst = std::max_element(per_residue.begin(), per_residue.begin() + period);
    const uint32_t cycles = *worst;
    const uint32_t ideal = (distinct + period - 1) / period;
    out.cycles += cycles;
    out.ideal_cycles += ideal;
    ++out.phases;
    if (cycles - ideal <= out.example.extra_cycles)
      return;
    ConflictExample example;
    example.extra_cycles = cycles - ideal;
    example.phase = phase_id;
    example.residue = static_cast<uint32_t>(worst - per_residue.begin());
    for (uint32_t index = 0; index < count_ && example.lane_count < ConflictExample::kMaxLanes;
         ++index) {
      if (entries_[index].dword % period != example.residue ||
          (index > 0 && entries_[index].dword == entries_[index - 1].dword))
        continue;
      example.lanes[example.lane_count] = entries_[index].lane;
      example.addresses[example.lane_count] = entries_[index].address;
      ++example.lane_count;
    }
    out.example = example;
  }

private:
  struct Entry {
    uint64_t dword;
    uint64_t address;
    uint8_t lane;
  };
  static constexpr uint32_t kCapacity = 64 * 5;
  std::array<Entry, kCapacity> entries_;
  uint32_t count_ = 0;
};

bool lane_active(uint64_t mask, uint32_t lane) { return (mask >> lane) & 1; }

IssueCost gfx950_cost(const DsIssue &issue) {
  IssueCost out;
  Gfx950Row row{};
  const auto *match =
      std::find_if(std::begin(kGfx950), std::end(kGfx950), [&](const Gfx950Row &candidate) {
        return candidate.mnemonic == issue.mnemonic;
      });
  if (match != std::end(kGfx950)) {
    row = *match;
  } else {
    row = gfx950_fallback(issue);
    out.inferred = true;
  }
  const uint32_t align = std::has_single_bit(issue.bytes_per_lane) ? issue.bytes_per_lane : 4;
  // The SQ_LDS_BANK_CONFLICT counter is zero for a ds_read2_b32 whose lanes
  // collide only across the two address sets.
  const std::span<const uint64_t> sets[2] = {issue.addresses, issue.secondary_addresses};
  const int set_count = issue.secondary_addresses.empty() ? 1 : 2;
  for (int set = 0; set < set_count; ++set) {
    for (uint32_t phase_id = 0; phase_id < phase_count(row.phase); ++phase_id) {
      Phase phase;
      for (uint32_t lane = 0; lane < issue.wave_size; ++lane) {
        if (!lane_active(issue.lane_mask, lane) || gfx950_phase(row.phase, lane) != phase_id)
          continue;
        phase.add_bytes(lane, sets[set][lane], issue.bytes_per_lane);
        out.misaligned |= sets[set][lane] % align != 0;
      }
      if (!phase.empty())
        phase.cost(row.period, set * phase_count(row.phase) + phase_id, out);
    }
  }
  return out;
}

/// @brief Largest power of two, up to 16, dividing every active lane's address.
uint32_t common_alignment(const DsIssue &issue, std::span<const uint64_t> addresses) {
  uint64_t bits = 16;
  for (uint32_t lane = 0; lane < issue.wave_size; ++lane)
    if (lane_active(issue.lane_mask, lane))
      bits |= addresses[lane];
  return static_cast<uint32_t>(bits & ~(bits - 1));
}

/// @brief Consecutive lanes of one address set that the gfx1250 LDS accesses
///        in one cycle; zero means one dword of every lane per cycle.
struct Gfx1250Phases {
  uint32_t lanes;
  bool measured;
};

constexpr std::string_view kGfx1250Atomics32[] = {"ds_add_u32", "ds_add_rtn_u32", "ds_max_u32"};
constexpr std::string_view kGfx1250Atomics16[] = {"ds_add_f32", "ds_cmpstore_b32", "ds_add_u64",
                                                  "ds_add_rtn_u64"};

bool listed(std::span<const std::string_view> list, std::string_view mnemonic) {
  return std::find(list.begin(), list.end(), mnemonic) != list.end();
}

Gfx1250Phases gfx1250_atomic_phases(const DsIssue &issue) {
  if (listed(kGfx1250Atomics32, issue.mnemonic))
    return {32, true};
  if (listed(kGfx1250Atomics16, issue.mnemonic))
    return {16, true};
  const bool narrow_integer = issue.bytes_per_lane <= 4 &&
                              issue.mnemonic.find("_f") == std::string_view::npos &&
                              issue.mnemonic.find("cmp") == std::string_view::npos;
  return {narrow_integer ? 32u : 16u, false};
}

/// @brief Non-atomic loads and stores, by request size and the common
///        alignment of the address set.
Gfx1250Phases gfx1250_access_phases(uint32_t bytes, uint32_t align, bool is_load) {
  switch (bytes) {
  case 16:
    if (align >= 8)
      return {16, is_load || align >= 16};
    if (align == 4)
      return {8, true};
    return {2, is_load};
  case 12:
    if (align >= 16)
      return {16, true};
    if (align >= 4) {
      if (is_load)
        return {0, true};
      return {8, align != 8};
    }
    return {2, is_load && align == 1};
  case 8:
    if (align >= 8)
      return {32, true};
    if (align == 4)
      return {16, true};
    return {4, is_load};
  case 4:
    if (align >= 4)
      return {32, true};
    return {8, is_load};
  default:
    if (align >= bytes)
      return {32, true};
    return {8, is_load && bytes == 2 && align == 1};
  }
}

/// @brief Non-atomic opcodes whose phases were measured on gfx1250 at some
///        request sizes and alignments.
bool gfx1250_plain(std::string_view mnemonic) {
  if (mnemonic.starts_with("ds_load_tr"))
    return mnemonic == "ds_load_tr16_b128" || mnemonic == "ds_load_tr8_b64";
  return mnemonic.starts_with("ds_load_b") || mnemonic.starts_with("ds_load_u") ||
         mnemonic.starts_with("ds_load_i") || mnemonic.starts_with("ds_store_b") ||
         mnemonic.starts_with("ds_load_2addr_b") ||
         mnemonic.starts_with("ds_load_2addr_stride64_b") ||
         mnemonic.starts_with("ds_store_2addr_b") ||
         mnemonic.starts_with("ds_store_2addr_stride64_b");
}

IssueCost gfx1250_cost(const DsIssue &issue) {
  IssueCost out;
  const bool plain = !issue.is_atomic && gfx1250_plain(issue.mnemonic);
  if (!issue.is_atomic && !plain)
    out.inferred = true;
  // Each address set of a dual-address opcode is a separate pass.
  const std::span<const uint64_t> sets[2] = {issue.addresses, issue.secondary_addresses};
  const int set_count = issue.secondary_addresses.empty() ? 1 : 2;
  uint32_t phase_id = 0;
  for (int set = 0; set < set_count; ++set) {
    const auto addresses = sets[set];
    const uint32_t bytes = issue.bytes_per_lane;
    const uint32_t align = common_alignment(issue, addresses);
    const Gfx1250Phases phases = issue.is_atomic
                                     ? gfx1250_atomic_phases(issue)
                                     : gfx1250_access_phases(bytes, align, issue.is_load);
    // Dual-address opcodes were measured at natural alignment only.
    out.inferred |= !phases.measured || (set_count == 2 && align < std::min(bytes, 8u));
    if (phases.lanes == 0) {
      for (uint32_t dword = 0; dword < 3; ++dword, ++phase_id) {
        Phase phase;
        for (uint32_t lane = 0; lane < issue.wave_size; ++lane)
          if (lane_active(issue.lane_mask, lane))
            phase.add_bytes(lane, addresses[lane] + 4 * dword, 4, addresses[lane]);
        if (!phase.empty())
          phase.cost(kBanks, phase_id, out);
      }
      continue;
    }
    for (uint32_t first = 0; first < issue.wave_size; first += phases.lanes, ++phase_id) {
      Phase phase;
      for (uint32_t lane = first; lane < first + phases.lanes && lane < issue.wave_size; ++lane)
        if (lane_active(issue.lane_mask, lane))
          phase.add_bytes(lane, addresses[lane], bytes);
      if (!phase.empty())
        phase.cost(kBanks, phase_id, out);
    }
  }
  return out;
}

} // namespace

IssueCost issue_cost(Target target, const DsIssue &issue) {
  if (issue.lane_mask == 0 || issue.bytes_per_lane == 0)
    return {};
  return target == Target::Gfx950 ? gfx950_cost(issue) : gfx1250_cost(issue);
}

} // namespace rocjitsu::plugins::lds_banks
