// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter.h"
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

namespace detail {
inline constexpr size_t kWaitCounterTypes =
    static_cast<size_t>(amdgpu::WaitCounterType::BVHCNT) + 1;
/// For each obligation counter, one bit per wait counter that covers it.
inline constexpr std::array<uint16_t, kWaitCounterTypes> kCoveringWaits = [] {
  std::array<uint16_t, kWaitCounterTypes> table{};
  for (size_t obligation = 0; obligation < kWaitCounterTypes; ++obligation) {
    for (size_t wait = 0; wait < kWaitCounterTypes; ++wait) {
      if (amdgpu::wait_counter_covers(static_cast<amdgpu::WaitCounterType>(wait),
                                      static_cast<amdgpu::WaitCounterType>(obligation))) {
        table[obligation] |= static_cast<uint16_t>(1u << wait);
      }
    }
  }
  return table;
}();
} // namespace detail

/// Append-only event store with amortized prefix trimming.
///
/// Events are allocated with monotonically increasing IDs. Callers access
/// event data through typed accessors indexed by EventId. The registry
/// periodically trims completed entries from the front. Completed LDS events
/// that still participate in cross-wave checks move to a sparse side table,
/// preserving their IDs and captured instructions until barrier retirement.
///
/// Completed operations retire when their final counter obligation is
/// satisfied unless they leave LDS bytes or attached LDS source reads, such as
/// a barrier-cell arrival, for peer waves to check. Those stay WAVE_COMPLETE
/// until every other live wave acquires them. Only RETIRED entries are
/// discarded when compacting the dense prefix.
///
/// Trimming is attempted every kTrimAttemptInterval allocations. The
/// trimmable prefix is scanned and erased only if it covers at least half
/// the dense entries, amortizing the O(n) vector shift.
class EventRegistry {
  struct EventInfo {
    WaveId waveId;
    InstructionSnapshot instruction;
    MemoryEventType type;
    std::array<amdgpu::MemoryCounterObligation, amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS>
        counterObligations;
    uint8_t numCounterObligations;
    uint8_t satisfiedCounterMask;
    MemoryOrderClass memoryOrder;
    LdsAccess ldsAccess;
    bool ldsPublished;
    EventStatus status;
    IntervalSet ldsIntervals;
    // Younger counter-only units in this FIFO, before its next tracked event.
    std::array<uint8_t, amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS> followingUnits{};
    bool hasLdsSourceReads = false;
    /// The owning wave's barrier epoch when the event's LDS access completed,
    /// or 0 until it has. The wave's next barrier signal or barrier-cell
    /// arrival releases the event to other waves.
    uint32_t releaseEpoch = 0;
    /// Set when an LDS barrier arrival that the event's LDS access is ordered
    /// before handed it off while the access was in flight (see RaceDetector,
    /// LDS barrier cells): the kind of that arrival and the owning wave's
    /// handoff epoch of that kind. Only arrivals of that kind carry the
    /// handoff, so it is kept apart from `releaseEpoch`, which every release
    /// of the wave carries.
    std::optional<BarrierCellArrival> handoffKind = std::nullopt;
    uint32_t handoffEpoch = 0;
  };

public:
  // Cancellation restores the counter distances extended by this routed issue.
  struct Distance {
    EventId id;
    uint8_t slot;
    uint8_t previous;
  };
  using RoutedChanges = std::vector<Distance>;

  template <typename OnRestored>
  void restoreRoutedChanges(const RoutedChanges &changes, OnRestored &&onRestored) {
    for (const auto &change : changes | std::views::reverse) {
      if (contains(change.id) && status(change.id) == EventStatus::ACTIVE) {
        auto &event = get(change.id);
        const int delta =
            static_cast<int>(event.followingUnits[change.slot]) - static_cast<int>(change.previous);
        if ((event.satisfiedCounterMask & (uint8_t{1} << change.slot)) == 0 && delta != 0) {
          onRestored(event.counterObligations[change.slot], delta);
        }
        event.followingUnits[change.slot] = change.previous;
      }
    }
  }

  template <typename Fn> void forEachUnsatisfiedObligation(EventId id, Fn &&fn) const {
    const auto &event = get(id);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0) {
        fn(event.counterObligations[i], event.followingUnits[i]);
      }
    }
  }

  /// Allocate an event with its producing instruction and every counter obligation.
  EventId add(WaveId waveId, InstructionSnapshot instruction, MemoryEventType type,
              IntervalSet ldsIntervals,
              std::span<const amdgpu::MemoryCounterObligation> counterObligations,
              MemoryOrderClass memoryOrder, LdsAccess ldsAccess = {}) {
    int id = base_offset_ + static_cast<int>(entries_.size());
    assert(!counterObligations.empty() || (isFromLds(type) && !ldsIntervals.empty()));
    assert(counterObligations.size() <= amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS);
    EventInfo event{waveId,
                    instruction,
                    type,
                    {},
                    static_cast<uint8_t>(counterObligations.size()),
                    0,
                    memoryOrder,
                    ldsAccess,
                    false,
                    counterObligations.empty() ? EventStatus::WAVE_COMPLETE : EventStatus::ACTIVE,
                    std::move(ldsIntervals)};
    std::ranges::copy(counterObligations, event.counterObligations.begin());
    entries_.push_back(std::move(event));

    // To prevent the number of events recorded growing indefinitely, we try to
    // remove retired events from time to time.
    if (id % kTrimAttemptInterval == kTrimAttemptInterval - 1) {
      tryTrimEvents();
    }
    return EventId{id};
  }

  /// Retain completed evidence only while peer waves can still access it.
  void markComplete(EventId id) {
    assert(get(id).status == EventStatus::ACTIVE);
    assert(allWaitCountersSatisfied(id));
    auto &e = get(id);
    const bool retain_lds = !e.ldsPublished && isLdsInvolved(e.type) &&
                            (!e.ldsIntervals.empty() || e.hasLdsSourceReads);
    e.status = retain_lds ? EventStatus::WAVE_COMPLETE : EventStatus::RETIRED;
  }

  /// Hand an event whose LDS access is in flight off to other waves, at an LDS
  /// barrier arrival of `kind` in the owning wave's handoff epoch `epoch` of
  /// that kind.
  void markHandedOff(EventId id, BarrierCellArrival kind, uint32_t epoch) {
    auto &e = get(id);
    assert(e.status == EventStatus::ACTIVE && e.releaseEpoch == 0);
    assert(!e.handoffKind);
    e.handoffKind = kind;
    e.handoffEpoch = epoch;
  }

  /// Transition → RETIRED (no wave can still race with this event).
  void markRetired(EventId id) {
    if (id.value < base_offset_) {
      completed_lds_.erase(id.value);
      return;
    }
    get(id).status = EventStatus::RETIRED;
  }

  // -- Typed accessors (all inline) --

  MemoryEventType type(EventId id) const { return get(id).type; }
  /// Completion obligations recorded at issue, including those already satisfied.
  std::span<const amdgpu::MemoryCounterObligation> counterObligations(EventId id) const {
    const auto &event = get(id);
    return {event.counterObligations.data(), event.numCounterObligations};
  }
  bool hasPendingWaitCounter(EventId id, amdgpu::WaitCounterType waitType) const {
    const auto &event = get(id);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0 &&
          amdgpu::wait_counter_covers(waitType, event.counterObligations[i].wait_counter_type())) {
        return true;
      }
    }
    return false;
  }
  /// Bit for `waitType` in a pendingWaitMask() result.
  static constexpr uint16_t waitMaskBit(amdgpu::WaitCounterType waitType) {
    return static_cast<uint16_t>(1u << static_cast<unsigned>(waitType));
  }
  /// The wait counters, as waitMaskBit() bits, for which
  /// hasPendingWaitCounter() is true.
  uint16_t pendingWaitMask(EventId id) const {
    const auto &event = get(id);
    uint16_t mask = 0;
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0) {
        mask |= detail::kCoveringWaits[static_cast<size_t>(
            event.counterObligations[i].wait_counter_type())];
      }
    }
    return mask;
  }
  std::optional<MemoryOrderClass> pendingCompletionClass(EventId id,
                                                         amdgpu::WaitCounterType waitType) const {
    const auto &event = get(id);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0 &&
          amdgpu::wait_counter_covers(waitType, event.counterObligations[i].wait_counter_type())) {
        return event.counterObligations[i].completion_class();
      }
    }
    return std::nullopt;
  }
  /// Fold a younger issue that has no LDS bytes into its older FIFO event.
  /// Return the increase in the stored distance (zero at saturation), or
  /// nullopt when this event has no matching pending obligation.
  std::optional<uint8_t> appendCounterOnly(EventId id, amdgpu::MemoryCounterObligation issue,
                                           RoutedChanges *changes = nullptr) {
    auto &event = get(id);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      const auto prior = event.counterObligations[i];
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0 &&
          prior.wait_counter_type() == issue.wait_counter_type() &&
          prior.completion_class() == issue.completion_class()) {
        auto &distance = event.followingUnits[i];
        const uint8_t previous = distance;
        distance = static_cast<uint8_t>(std::min<int>(std::numeric_limits<uint8_t>::max(),
                                                      previous + issue.counter_increment()));
        if (changes && distance != previous) {
          changes->push_back({id, i, previous});
        }
        return static_cast<uint8_t>(distance - previous);
      }
    }
    return std::nullopt;
  }
  int pendingCounterIncrement(EventId id, amdgpu::WaitCounterType waitType) const {
    const auto &event = get(id);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0 &&
          amdgpu::wait_counter_covers(waitType, event.counterObligations[i].wait_counter_type())) {
        return event.counterObligations[i].counter_increment() + event.followingUnits[i];
      }
    }
    return 0;
  }
  bool satisfyWaitCounter(EventId id, amdgpu::WaitCounterType waitType) {
    return satisfyWaitCounter(id, waitType, [](amdgpu::MemoryCounterObligation, uint8_t) {});
  }
  template <typename OnSatisfied>
  bool satisfyWaitCounter(EventId id, amdgpu::WaitCounterType waitType, OnSatisfied &&onSatisfied) {
    auto &event = get(id);
    assert(event.status == EventStatus::ACTIVE);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0 &&
          amdgpu::wait_counter_covers(waitType, event.counterObligations[i].wait_counter_type())) {
        onSatisfied(event.counterObligations[i], event.followingUnits[i]);
        event.satisfiedCounterMask |= uint8_t{1} << i;
      }
    }
    return allWaitCountersSatisfied(id);
  }
  bool allWaitCountersSatisfied(EventId id) const {
    const auto &event = get(id);
    return event.satisfiedCounterMask ==
           static_cast<uint8_t>((uint8_t{1} << event.numCounterObligations) - 1);
  }
  MemoryOrderClass memoryOrder(EventId id) const { return get(id).memoryOrder; }
  bool readsLds(EventId id) const {
    const auto &e = get(id);
    return e.ldsAccess.read_modify_write || isFromLds(e.type);
  }
  bool atomicLdsElementMatches(EventId id, uint8_t bytes) const {
    return bytes != 0 && get(id).ldsAccess.aligned_atomic_bytes == bytes;
  }
  /// A barrier arrival updates its cell atomically, so no read can race with
  /// it and it is not kept as a write. It is kept as a read, which a
  /// non-atomic write of the cell races with.
  bool writesLds(EventId id) const {
    const auto &e = get(id);
    return !e.ldsAccess.barrier_arrive && (e.ldsAccess.read_modify_write || isToLds(e.type));
  }
  /// Whether the event is an arrival at an LDS barrier cell.
  bool barrierArrive(EventId id) const { return get(id).ldsAccess.barrier_arrive; }
  MemoryOrderClass ldsOrder(EventId id) const {
    const auto &e = get(id);
    return e.ldsAccess.order(e.memoryOrder);
  }
  bool usesFlatLds(EventId id) const { return get(id).ldsAccess.uses_flat_lds; }
  bool ldsAccessComplete(EventId id) const {
    const auto &e = get(id);
    return e.status != EventStatus::ACTIVE ||
           (e.ldsAccess.uses_flat_lds &&
            !hasPendingWaitCounter(id, amdgpu::WaitCounterType::LGKMCNT) &&
            !hasPendingWaitCounter(id, amdgpu::WaitCounterType::DSCNT));
  }
  bool hasLiveLdsIntervals(EventId id) const {
    const auto &e = get(id);
    return !e.ldsPublished && !e.ldsIntervals.empty();
  }
  void markLdsPublished(EventId id) { get(id).ldsPublished = true; }
  EventStatus status(EventId id) const { return get(id).status; }
  uint64_t pc(EventId id) const { return instruction(id).pc(); }
  const InstructionSnapshot &instruction(EventId id) const { return get(id).instruction; }
  void setReleaseEpoch(EventId id, uint32_t epoch) { get(id).releaseEpoch = epoch; }
  uint32_t releaseEpoch(EventId id) const { return get(id).releaseEpoch; }
  /// The kind of barrier arrival that handed the event off while its LDS
  /// access was in flight, if one did, and the owning wave's handoff epoch of
  /// that kind.
  std::optional<BarrierCellArrival> handoffKind(EventId id) const { return get(id).handoffKind; }
  uint32_t handoffEpoch(EventId id) const { return get(id).handoffEpoch; }

  WaveId waveId(EventId id) const { return get(id).waveId; }

  const IntervalSet &ldsIntervals(EventId id) const { return get(id).ldsIntervals; }
  void attachLdsIntervals(EventId id, IntervalSet intervals) {
    auto &event = get(id);
    assert(event.status == EventStatus::ACTIVE && event.ldsIntervals.empty());
    event.ldsIntervals = std::move(intervals);
  }

  void markLdsSourceReads(EventId id) { get(id).hasLdsSourceReads = true; }
  bool hasLdsSourceReads(EventId id) const { return get(id).hasLdsSourceReads; }

  // -- Test helpers --

  /// Number of events currently stored (live + not-yet-trimmed dead).
  int size() const { return static_cast<int>(entries_.size() + completed_lds_.size()); }

  /// Total events ever allocated (including trimmed).
  int totalAllocated() const { return base_offset_ + static_cast<int>(entries_.size()); }

  /// Whether @p id names an event still present in this registry.
  bool contains(EventId id) const {
    return id.value >= base_offset_ ? id.value < totalAllocated()
                                    : completed_lds_.contains(id.value);
  }

  /// Number of events trimmed so far.
  int trimmedCount() const { return totalAllocated() - size(); }

  static constexpr int kTrimAttemptInterval = 1000;

private:
  const EventInfo &get(EventId id) const {
    if (id.value < base_offset_) {
      return completed_lds_.at(id.value);
    }
    return entries_[id.value - base_offset_];
  }
  EventInfo &get(EventId id) { return const_cast<EventInfo &>(std::as_const(*this).get(id)); }

  void tryTrimEvents() {
    int trimCount = 0;
    int size = static_cast<int>(entries_.size());
    while (trimCount < size && entries_[trimCount].status != EventStatus::ACTIVE) {
      trimCount++;
    }

    if (trimCount < size / 2) {
      return;
    }

    for (int i = 0; i < trimCount; ++i) {
      if (entries_[i].status == EventStatus::WAVE_COMPLETE) {
        completed_lds_.emplace(base_offset_ + i, std::move(entries_[i]));
      }
    }
    entries_.erase(entries_.begin(), entries_.begin() + trimCount);
    base_offset_ += trimCount;
  }

  std::vector<EventInfo> entries_;
  std::unordered_map<int, EventInfo> completed_lds_;
  int base_offset_ = 0;
};

} // namespace rocjitsu::plugins::race_detector
