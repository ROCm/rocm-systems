// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// The bytes one LDS write stores, at the addresses where they are known when
/// it issues: a store's payload, or the zeros a tensor load writes outside the
/// tensor. Other bytes of the write are unknown.
class LdsStoredBytes {
public:
  /// Add `bytes` stored at `address`. Bytes added later replace bytes added
  /// earlier at the same address, as a later lane's store does.
  void add(int address, std::span<const uint8_t> bytes) {
    if (bytes.empty()) {
      return;
    }
    // Lanes usually store ascending, disjoint bytes, which extend the runs
    // directly. Otherwise, collect every byte and order them in finalize().
    if (pending_.empty() && (runs_.empty() || address >= runs_.back().end())) {
      if (runs_.empty() || runs_.back().end() != address) {
        runs_.push_back({address, {}});
      }
      runs_.back().bytes.insert(runs_.back().bytes.end(), bytes.begin(), bytes.end());
      return;
    }
    if (pending_.empty()) {
      for (const Run &run : runs_) {
        for (size_t index = 0; index < run.bytes.size(); ++index) {
          pending_.push_back({run.start + static_cast<int>(index), run.bytes[index]});
        }
      }
      runs_.clear();
    }
    for (size_t index = 0; index < bytes.size(); ++index) {
      pending_.push_back({address + static_cast<int>(index), bytes[index]});
    }
  }

  /// Finish adding bytes.
  void finalize() {
    if (pending_.empty()) {
      return;
    }
    // Keep the last byte added at each address.
    std::ranges::stable_sort(pending_, {}, &Byte::address);
    for (size_t index = 0; index < pending_.size(); ++index) {
      const Byte byte = pending_[index];
      if (index + 1 < pending_.size() && pending_[index + 1].address == byte.address) {
        continue;
      }
      if (runs_.empty() || runs_.back().end() != byte.address) {
        runs_.push_back({byte.address, {}});
      }
      runs_.back().bytes.push_back(byte.value);
    }
    pending_.clear();
    pending_.shrink_to_fit();
  }

  /// The byte stored at `address`, if known.
  std::optional<uint8_t> at(int address) const {
    const auto run = std::ranges::upper_bound(runs_, address, {}, &Run::start);
    if (run == runs_.begin()) {
      return std::nullopt;
    }
    const Run &containing = *std::prev(run);
    if (address >= containing.end()) {
      return std::nullopt;
    }
    return containing.bytes[address - containing.start];
  }

private:
  struct Byte {
    int address;
    uint8_t value;
  };
  struct Run {
    int start;
    std::vector<uint8_t> bytes;
    int end() const { return start + static_cast<int>(bytes.size()); }
  };
  std::vector<Byte> pending_;
  std::vector<Run> runs_;
};

} // namespace rocjitsu::plugins::race_detector
