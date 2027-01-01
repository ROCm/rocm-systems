// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/global_history.h"
#include "rocjitsu/vm/amdgpu/coalesced_lane_runs.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>

namespace rocjitsu::plugins::race_detector {

namespace {

// An indexing granularity only. One word tracks the exact bytes still
// covered by a witness, even after a later store overwrites just some lanes.
constexpr uint64_t kBucketBytes = std::numeric_limits<uint64_t>::digits;

uint64_t byteMask(const GlobalRange &range, uint64_t base) {
  const auto first = std::max(range.first, base) - base;
  const auto last = std::min(range.last - base, kBucketBytes - 1);
  return (UINT64_MAX << first) & (UINT64_MAX >> (kBucketBytes - 1 - last));
}

// WGP vector caches are write-through. A consumer in another workgroup
// must bypass its cache or have invalidated it after the handoff.
bool visible(const GlobalSite &owner, uint32_t epoch, const GlobalSite &site,
             std::span<const uint32_t> invalidated) {
  return site.write || site.workgroup == owner.workgroup || site.reachesSe ||
         (!invalidated.empty() && invalidated[owner.clockIndex] >= epoch);
}

} // namespace

bool GlobalHistory::reserveRecord(GlobalCheck &result) {
  uint32_t count = records_.load(std::memory_order_relaxed);
  while (count < maxRecords_) {
    if (records_.compare_exchange_weak(count, count + 1, std::memory_order_relaxed)) {
      return true;
    }
  }
  if (!overflow_.exchange(true, std::memory_order_relaxed)) {
    result.firstOverflow = true;
  }
  return false;
}

GlobalCheck GlobalHistory::record(const std::shared_ptr<GlobalAccess> &access,
                                  std::span<const GlobalRange> ranges,
                                  std::span<const uint32_t> acquired,
                                  std::span<const uint32_t> invalidated) {
  GlobalCheck result;
  const GlobalSite &site = access->site;
  std::vector<Record *> superseded;
  for (const GlobalRange &range : ranges) {
    for (uint64_t line = range.first / kBucketBytes; line <= range.last / kBucketBytes; ++line) {
      const uint64_t base = line * kBucketBytes;
      const uint64_t bytes = byteMask(range, base);
      Shard &shard = shards_[line % shards_.size()];
      std::lock_guard lock(shard.mutex);
      auto it = shard.lines.find(line);
      if (it == shard.lines.end()) {
        // Do not grow the directory on misses once coverage is capped.
        if (reserveRecord(result)) {
          shard.lines[line].push_back({range, bytes, access});
        }
        continue;
      }
      auto &records = it->second;
      superseded.clear();
      Record *replace = nullptr;
      for (Record &prior : records) {
        const uint64_t overlap = prior.bytes & bytes;
        if (!overlap) {
          continue;
        }
        const auto &owner = prior.access->site;
        const uint32_t epoch = prior.access->epoch.load(std::memory_order_relaxed);
        // gfx1250 processes one wave's same-address accesses in program order.
        const bool sameWave = owner.workgroup == site.workgroup && owner.wave == site.wave;
        const bool ordered = sameWave || (epoch != 0 && owner.clusterBase == site.clusterBase &&
                                          acquired[owner.clockIndex] >= epoch);
        if (ordered && owner.write == site.write) {
          // A later ordered store supersedes the old value for these bytes.
          // Likewise a future writer must acquire the later of two ordered reads.
          if (!replace && overlap == prior.bytes) {
            replace = &prior;
          } else {
            superseded.push_back(&prior);
          }
          continue;
        }
        if ((!owner.write && !site.write) ||
            (ordered && visible(owner, epoch, site, invalidated))) {
          continue;
        }
        // Prefer a missing ordering edge to a missing visibility operation.
        if (!result.conflict || (result.conflict->missingVisibility && !ordered)) {
          const uint64_t address = base + std::countr_zero(overlap);
          result.conflict = GlobalConflict{
              owner,      site,   address, prior.range.laneAt(address), range.laneAt(address),
              epoch != 0, ordered};
        }
      }
      // Keep every old witness intact if we cannot retain the new one.
      if (!replace && !reserveRecord(result)) {
        continue;
      }
      for (auto *prior : superseded) {
        prior->bytes &= ~bytes;
      }
      if (replace) {
        *replace = {range, bytes, access};
        if (!superseded.empty()) {
          const auto removed = std::erase_if(records, [](const auto &r) { return !r.bytes; });
          records_.fetch_sub(removed, std::memory_order_relaxed);
        }
      } else {
        records.push_back({range, bytes, access});
      }
    }
  }
  return result;
}

void GlobalWaveState::stage(EventId event, GlobalSite site, uint64_t lanes,
                            std::span<const uint64_t> addresses, uint32_t laneBytes) {
  assert(!hasIssue() && event.isValid() && lanes && laneBytes);
  staged_ = event;
  issue_ = std::make_shared<GlobalAccess>(site);
  pending_.emplace(event.value, issue_);
  ranges_.clear();
  // Retain physical lane order so a conflicting byte identifies its lane.
  amdgpu::for_each_lane_ordered_run(
      addresses.data(), lanes, addresses.size(), laneBytes,
      [&](const amdgpu::CoalescedLaneRun &run) {
        const auto available = std::numeric_limits<uint64_t>::max() - run.address;
        const auto last = run.address + std::min<uint64_t>(run.size - 1, available);
        ranges_.push_back({run.address, last, static_cast<int>(run.first_lane), laneBytes});
        return true;
      });
}

void GlobalWaveState::cancel() {
  pending_.erase(staged_.value);
  issue_.reset();
  staged_ = {};
}

void GlobalWaveState::complete(EventId event, uint32_t epoch) {
  if (auto it = pending_.find(event.value); it != pending_.end()) {
    it->second->epoch.store(epoch, std::memory_order_relaxed);
    pending_.erase(it);
  }
}

void GlobalWaveState::invalidate(std::span<const uint32_t> acquired) {
  invalidated_.assign(acquired.begin(), acquired.end());
}

GlobalCheck GlobalWaveState::commit(std::span<const uint32_t> acquired) {
  assert(hasIssue());
  staged_ = {};
  return history_->record(std::exchange(issue_, nullptr), ranges_, acquired, invalidated_);
}

} // namespace rocjitsu::plugins::race_detector
