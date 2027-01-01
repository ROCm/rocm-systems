// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// Identity is relative to one dispatch. Only waves in the same cluster
/// interpret clockIndex in the same clock.
struct GlobalSite {
  InstructionSnapshot instruction;
  uint32_t workgroup;
  uint32_t clusterBase;
  int clockIndex;
  WaveId wave;
  bool write;
  bool reachesSe;
};

struct GlobalConflict {
  GlobalSite earlier;
  GlobalSite later;
  uint64_t address;
  int earlierLane;
  int laterLane;
  bool completed;
  bool missingVisibility;
};

struct GlobalCheck {
  std::optional<GlobalConflict> conflict;
  bool firstOverflow = false;
};

/// One vector issue can occupy several address buckets. All its records
/// observe the same completion, even after its local event has retired.
struct GlobalAccess {
  explicit GlobalAccess(GlobalSite site) : site(site) {}
  GlobalSite site;
  std::atomic<uint32_t> epoch{0};
};

/// A consecutive run of lanes accessing consecutive bytes.
struct GlobalRange {
  uint64_t first;
  uint64_t last; // inclusive
  int firstLane;
  uint32_t laneBytes;

  int laneAt(uint64_t address) const {
    return firstLane + static_cast<int>((address - first) / laneBytes);
  }
};

/// @brief Dispatch-wide history for ordinary gfx1250 vector global accesses.
/// @details A shard lock makes each overlap check and insertion indivisible.
/// Only the simulated waves' acquired epochs establish guest ordering.
class GlobalHistory {
public:
  explicit GlobalHistory(uint32_t maxRecords) : maxRecords_(maxRecords) {}

  GlobalCheck record(const std::shared_ptr<GlobalAccess> &access,
                     std::span<const GlobalRange> ranges, std::span<const uint32_t> acquired,
                     std::span<const uint32_t> invalidated);

private:
  struct Record {
    GlobalRange range;
    uint64_t bytes; // One bit per byte still witnessed in this bucket.
    std::shared_ptr<GlobalAccess> access;
  };
  struct Shard {
    std::mutex mutex;
    std::unordered_map<uint64_t, std::vector<Record>> lines;
  };

  bool reserveRecord(GlobalCheck &result);

  std::array<Shard, 32> shards_;
  const uint32_t maxRecords_;
  std::atomic<uint32_t> records_{0};
  std::atomic<bool> overflow_{false};
};

/// @brief The part of a wave's global checking state that lives until halt.
/// @details The last routed issue is tentative until the wave can advance.
/// A retry can cancel it without leaving a witness or a diagnostic.
class GlobalWaveState {
public:
  explicit GlobalWaveState(std::shared_ptr<GlobalHistory> history) : history_(std::move(history)) {}

  void stage(EventId event, GlobalSite site, uint64_t lanes, std::span<const uint64_t> addresses,
             uint32_t laneBytes);
  void cancel();
  void complete(EventId event, uint32_t epoch);
  void invalidate(std::span<const uint32_t> acquired);
  bool hasIssue() const { return issue_ != nullptr; }
  GlobalCheck commit(std::span<const uint32_t> acquired);

private:
  std::shared_ptr<GlobalHistory> history_;
  std::vector<uint32_t> invalidated_;
  std::unordered_map<int, std::shared_ptr<GlobalAccess>> pending_;
  EventId staged_;
  std::shared_ptr<GlobalAccess> issue_;
  std::vector<GlobalRange> ranges_;
};

} // namespace rocjitsu::plugins::race_detector
