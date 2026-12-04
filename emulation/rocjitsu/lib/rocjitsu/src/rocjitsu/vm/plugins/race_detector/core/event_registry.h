// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// Append-only event store with amortized prefix trimming.
///
/// Events are allocated with monotonically increasing IDs. Callers access
/// event data through typed accessors indexed by EventId. The registry
/// periodically trims completed entries from the front. Completed LDS events
/// that still participate in cross-wave checks move to a sparse side table,
/// preserving their IDs and captured instructions until barrier retirement.
///
/// An event is trimmable when it can never be accessed again:
///   - RETIRED events (retired via retireEvent once every other wave has
///     acquired them through a barrier).
///   - WAVE_COMPLETE events without LDS intervals: non-LDS events, and LDS
///     events that touch no LDS bytes, such as a tensor transfer that moves no
///     data. These have left all per-wave and per-register lists and were never
///     indexed for LDS checks; retireEvent is a no-op for them,
///     so they don't need to wait for a barrier.
///   - WAVE_COMPLETE LDS events with intervals are NOT trimmable until
///     retired, because other waves still check them and retireEvent must still
///     adjust byte counts.
///
/// Trimming is attempted every kTrimAttemptInterval allocations. The
/// trimmable prefix is scanned and erased only if it covers at least half
/// the dense entries, amortizing the O(n) vector shift.
class EventRegistry {
  struct SupersededRegister {
    uint32_t reg;
    std::array<uint64_t, 4> lanes;
  };
  std::unordered_map<int, std::vector<SupersededRegister>> supersededFlatBytes_;
  struct EventInfo {
    WaveId waveId;
    InstructionSnapshot instruction;
    MemoryEventType type;
    std::array<amdgpu::MemoryCounterObligation, amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS>
        counterObligations;
    uint8_t numCounterObligations;
    uint8_t satisfiedCounterMask;
    VgprWriteOrder writeOrder;
    LdsAccess ldsAccess;
    bool ldsPublished;
    EventStatus status;
    uint8_t byteMask;
    uint8_t lastRegisterByteMask;
    uint64_t execMask;
    std::vector<uint32_t> registers;
    IntervalSet ldsIntervals;
    ConditionalVgprWrite feedback{};
    /// Set when an LDS barrier arrival that the event's LDS access is ordered
    /// before handed it off while the access was in flight (see RaceDetector,
    /// LDS barrier cells): the kind of that arrival and the owning wave's
    /// handoff epoch of that kind. Only arrivals of that kind carry the
    /// handoff, so it is kept apart from `releaseEpoch`, which every release
    /// of the wave carries.
    std::optional<BarrierCellArrival> handoffKind = std::nullopt;
    uint32_t handoffEpoch = 0;
    /// The owning wave's barrier epoch when the event's LDS access completed,
    /// or 0 until it has. The wave's next barrier signal or barrier-cell
    /// arrival releases the event to other waves.
    uint32_t releaseEpoch = 0;
    /// The first and the most recent barrier signal of the owning wave that
    /// the event's LDS access was in flight at (see markBarrierCrossedInFlight):
    /// the wave's epoch at that signal and one more than the index of the
    /// barrier instruction in `barriers_`, or 0 for none.
    uint32_t firstBarrierEpoch = 0;
    uint32_t lastBarrierEpoch = 0;
    uint16_t firstBarrierCrossed = 0;
    uint16_t lastBarrierCrossed = 0;
    // Younger counter-only units in this FIFO, before its next tracked event.
    std::array<uint8_t, amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS> followingUnits{};
    bool hasLdsSourceReads = false;
  };

public:
  // A younger routed issue can extend an older event's counter distance or
  // supersede its FLAT result bytes. Save only entries the issue changes.
  class RoutedChanges {
  public:
    struct Distance {
      EventId id;
      uint8_t slot;
      uint8_t previous;
    };
    struct Register {
      EventId id;
      uint32_t reg;
      std::array<uint64_t, 4> previous;
    };
    std::vector<Distance> distances;
    std::vector<Register> registers;
    void clear() {
      distances.clear();
      registers.clear();
    }
  };

  void restoreRoutedChanges(const RoutedChanges &changes) {
    for (const auto &change : changes.distances | std::views::reverse) {
      if (contains(change.id) && status(change.id) == EventStatus::ACTIVE) {
        get(change.id).followingUnits[change.slot] = change.previous;
      }
    }
    for (const auto &change : changes.registers | std::views::reverse) {
      const auto found = supersededFlatBytes_.find(change.id.value);
      if (found == supersededFlatBytes_.end()) {
        continue;
      }
      auto &masks = found->second;
      auto reg = std::ranges::find(masks, change.reg, &SupersededRegister::reg);
      if (reg == masks.end()) {
        continue;
      }
      reg->lanes = change.previous;
      if (reg->lanes == std::array<uint64_t, 4>{}) {
        masks.erase(reg);
      }
      if (masks.empty()) {
        supersededFlatBytes_.erase(found);
      }
    }
  }

  /// Allocate an event with its producing instruction and every counter obligation.
  EventId add(WaveId waveId, InstructionSnapshot instruction, MemoryEventType type,
              std::vector<uint32_t> registers, uint64_t execMask, uint8_t byteMask,
              IntervalSet ldsIntervals,
              std::span<const amdgpu::MemoryCounterObligation> counterObligations,
              VgprWriteOrder writeOrder, uint8_t lastRegisterByteMask = 0,
              LdsAccess ldsAccess = {}) {
    int id = base_offset_ + static_cast<int>(entries_.size());
    assert(!counterObligations.empty() ||
           (isFromLds(type) && registers.empty() && !ldsIntervals.empty()));
    assert(counterObligations.size() <= amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS);
    EventInfo event{waveId,
                    instruction,
                    type,
                    {},
                    static_cast<uint8_t>(counterObligations.size()),
                    0,
                    writeOrder,
                    ldsAccess,
                    false,
                    counterObligations.empty() ? EventStatus::WAVE_COMPLETE : EventStatus::ACTIVE,
                    byteMask,
                    lastRegisterByteMask ? lastRegisterByteMask : byteMask,
                    execMask,
                    std::move(registers),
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

  /// Transition ACTIVE → WAVE_COMPLETE after every counter obligation is satisfied.
  void markComplete(EventId id) {
    assert(get(id).status == EventStatus::ACTIVE);
    assert(allWaitCountersSatisfied(id));
    auto &e = get(id);
    if (e.writeOrder.flat_lds_lanes) {
      supersededFlatBytes_.erase(id.value);
    }
    e.status = e.ldsPublished ? EventStatus::RETIRED : EventStatus::WAVE_COMPLETE;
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
  // No identity is needed for a younger issue that owns no registers or LDS
  // bytes. Its distance still establishes when a partial wait covers this event.
  bool appendCounterOnly(EventId id, amdgpu::MemoryCounterObligation issue,
                         RoutedChanges *changes = nullptr) {
    auto &event = get(id);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      const auto prior = event.counterObligations[i];
      if ((event.satisfiedCounterMask & (uint8_t{1} << i)) == 0 &&
          prior.wait_counter_type() == issue.wait_counter_type() &&
          prior.completion_class() == issue.completion_class()) {
        auto &distance = event.followingUnits[i];
        if (changes) {
          changes->distances.push_back({id, i, distance});
        }
        distance = static_cast<uint8_t>(std::min<int>(std::numeric_limits<uint8_t>::max(),
                                                      distance + issue.counter_increment()));
        return true;
      }
    }
    return false;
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
    auto &event = get(id);
    assert(event.status == EventStatus::ACTIVE);
    for (uint8_t i = 0; i < event.numCounterObligations; ++i) {
      if (amdgpu::wait_counter_covers(waitType, event.counterObligations[i].wait_counter_type())) {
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
  VgprWriteOrder writeOrder(EventId id) const {
    const auto order = get(id).writeOrder;
    // A generic GFX10 FLAT cannot overwrite in order. As a producer, once
    // its LGKM position completes, only an ordinary VMEM writeback remains.
    if (order.type == amdgpu::VmemWriteback::GenericFlat &&
        !hasPendingWaitCounter(id, amdgpu::WaitCounterType::LGKMCNT)) {
      return MemoryOrderClass::VMEM;
    }
    return order;
  }
  /// Return the lanes whose outstanding write can be overtaken by this write.
  uint64_t conflictingWriteLanes(EventId id, VgprWriteOrder incoming, uint64_t lanes) const {
    const auto prior = writeOrder(id);
    const auto conflicts = [&](VgprWriteOrder fifo, uint64_t active) -> uint64_t {
      if (fifo.completion == MemoryOrderClass::UNORDERED ||
          fifo.type == amdgpu::VmemWriteback::PointSample) {
        return active;
      }
      if (!prior.flat_lds_lanes) {
        return prior == fifo ? 0 : active;
      }
      uint64_t pending = 0;
      if (fifo != MemoryOrderClass::LDS &&
          hasPendingWaitCounter(id, amdgpu::WaitCounterType::LGKMCNT)) {
        pending |= active & *prior.flat_lds_lanes;
      }
      if (fifo != MemoryOrderClass::VMEM &&
          hasPendingWaitCounter(id, amdgpu::WaitCounterType::VMCNT)) {
        pending |= active & ~*prior.flat_lds_lanes;
      }
      return pending;
    };
    if (!incoming.flat_lds_lanes) {
      return conflicts(incoming, lanes);
    }
    return conflicts(MemoryOrderClass::LDS, lanes & *incoming.flat_lds_lanes) |
           conflicts(MemoryOrderClass::VMEM, lanes & ~*incoming.flat_lds_lanes);
  }
  MemoryOrderClass memoryOrder(EventId id) const { return get(id).writeOrder.completion; }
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
    return e.ldsAccess.order(e.writeOrder.completion);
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
  bool isTrimmable(EventId id) const { return isEntryTrimmable(get(id)); }
  uint64_t pc(EventId id) const { return instruction(id).pc(); }
  const InstructionSnapshot &instruction(EventId id) const { return get(id).instruction; }
  /// Packed loads can write fewer bytes in the last destination without
  /// creating a second event or consuming another wait-counter increment.
  uint8_t registerByteMask(EventId id, uint32_t reg) const {
    if (const auto feedback = get(id).feedback; feedback.lanes && reg == feedback.reg) {
      return 0xf;
    }
    const auto &event = get(id);
    return !event.registers.empty() && reg == event.registers.back() ? event.lastRegisterByteMask
                                                                     : event.byteMask;
  }
  void setConditionalVgprWrite(EventId id, ConditionalVgprWrite feedback) {
    get(id).feedback = feedback;
  }
  // Native LDS and ordinary VMEM can replace earlier FLAT bytes delivered by
  // the same pipeline. The old event still owns its original counter positions.
  void supersedeFlatResult(EventId id, VgprWriteOrder replacement, uint32_t reg, uint64_t lanes,
                           uint8_t bytes, RoutedChanges *changes = nullptr) {
    const auto &event = get(id);
    const auto lds_lanes = event.writeOrder.flat_lds_lanes;
    if (!lds_lanes) {
      return;
    }
    lanes &= event.execMask & (replacement == MemoryOrderClass::LDS ? *lds_lanes : ~*lds_lanes);
    bytes &= registerByteMask(id, reg);
    if (!lanes || !bytes) {
      return;
    }
    auto &masks = supersededFlatBytes_[id.value];
    auto it = std::ranges::find(masks, reg, &SupersededRegister::reg);
    if (it == masks.end()) {
      it = masks.insert(it, {reg, {}});
    }
    if (changes) {
      changes->registers.push_back({id, reg, it->lanes});
    }
    for (unsigned byte = 0; byte < it->lanes.size(); ++byte) {
      if (bytes & (1u << byte)) {
        it->lanes[byte] |= lanes;
      }
    }
  }
  /// Record the owning wave's barrier epoch at which the event's LDS access
  /// completed.
  void setReleaseEpoch(EventId id, uint32_t epoch) { get(id).releaseEpoch = epoch; }
  uint32_t releaseEpoch(EventId id) const { return get(id).releaseEpoch; }
  /// The kind of barrier arrival that handed the event off while its LDS
  /// access was in flight, if one did, and the owning wave's handoff epoch of
  /// that kind.
  std::optional<BarrierCellArrival> handoffKind(EventId id) const { return get(id).handoffKind; }
  uint32_t handoffEpoch(EventId id) const { return get(id).handoffEpoch; }

  /// The most distinct barrier instructions the registry can refer to. A
  /// kernel signals barriers from a handful of instructions.
  static constexpr size_t kMaxBarriers = std::numeric_limits<uint16_t>::max();

  /// The index events use to refer to the barrier instruction `barrier`, or 0
  /// if the registry already refers to kMaxBarriers others.
  uint16_t barrierIndex(const InstructionSnapshot &barrier) {
    // The event keeps an index into the distinct barriers seen, not a copy.
    auto known = std::ranges::find(barriers_, barrier);
    if (known == barriers_.end()) {
      if (barriers_.size() == kMaxBarriers) {
        return 0;
      }
      known = barriers_.insert(barriers_.end(), barrier);
    }
    return static_cast<uint16_t>(known - barriers_.begin() + 1);
  }

  /// Record that the event's LDS access was in flight when its wave signalled
  /// the barrier `barrier`, an index from barrierIndex(), in the wave's
  /// barrier epoch `epoch`. The CDNA5 ISA specifies no wait for a memory
  /// counter at a barrier signal (5.6 and 15.3, S_BARRIER_SIGNAL), so that
  /// barrier does not order the access for the other waves. The first such
  /// signal and the most recent one are kept. Index 0 records nothing.
  void markBarrierCrossedInFlight(EventId id, uint16_t barrier, uint32_t epoch) {
    if (barrier == 0) {
      return;
    }
    EventInfo &event = get(id);
    if (event.firstBarrierCrossed == 0) {
      event.firstBarrierCrossed = barrier;
      event.firstBarrierEpoch = epoch;
    }
    event.lastBarrierCrossed = barrier;
    event.lastBarrierEpoch = epoch;
  }

  /// A barrier the event's wave signalled with the event's LDS access in
  /// flight, for a wave that has acquired epoch `acquiredEpoch` of the event's
  /// wave: the most recent such signal if the wave has acquired its epoch,
  /// else the first if it has acquired that one, else nullptr. A wave that
  /// has acquired a signal's epoch is ordered after that signal: it was
  /// released by the round the signal was counted toward, or it synchronized
  /// with a wave that was. A wait before that signal would have ordered the
  /// access for it. The pointer may be invalidated by the next barrierIndex().
  const InstructionSnapshot *barrierCrossedInFlight(EventId id, uint32_t acquiredEpoch) const {
    const EventInfo &event = get(id);
    if (event.lastBarrierCrossed != 0 && acquiredEpoch >= event.lastBarrierEpoch) {
      return &barriers_[event.lastBarrierCrossed - 1];
    }
    if (event.firstBarrierCrossed != 0 && acquiredEpoch >= event.firstBarrierEpoch) {
      return &barriers_[event.firstBarrierCrossed - 1];
    }
    return nullptr;
  }

  uint64_t registerLanes(EventId id, uint32_t reg, uint8_t bytes = 0xf) const {
    const auto &event = get(id);
    const uint64_t lanes =
        event.feedback.lanes && reg == event.feedback.reg ? event.feedback.lanes : event.execMask;
    if (!event.writeOrder.flat_lds_lanes) {
      return lanes;
    }
    const auto found = supersededFlatBytes_.find(id.value);
    if (found == supersededFlatBytes_.end()) {
      return lanes;
    }
    const auto it = std::ranges::find(found->second, reg, &SupersededRegister::reg);
    if (it == found->second.end()) {
      return lanes;
    }
    bytes &= registerByteMask(id, reg);
    uint64_t pending = 0;
    for (unsigned byte = 0; byte < it->lanes.size(); ++byte) {
      if (bytes & (1u << byte)) {
        pending |= lanes & ~it->lanes[byte];
      }
    }
    return pending;
  }
  uint64_t execMask(EventId id) const { return get(id).execMask; }
  WaveId waveId(EventId id) const { return get(id).waveId; }

  std::span<const uint32_t> registers(EventId id) const { return get(id).registers; }

  const IntervalSet &ldsIntervals(EventId id) const { return get(id).ldsIntervals; }
  void attachLdsIntervals(EventId id, IntervalSet intervals) {
    auto &event = get(id);
    assert(event.status == EventStatus::ACTIVE && event.ldsIntervals.empty());
    event.ldsIntervals = std::move(intervals);
  }

  void markLdsSourceReads(EventId id) { get(id).hasLdsSourceReads = true; }
  bool hasLdsSourceReads(EventId id) const { return get(id).hasLdsSourceReads; }

  // -- Test helpers --

  /// Fill the empty barrier table with `barriers`, which the caller keeps
  /// distinct, without the lookup barrierIndex() does for each insertion.
  void prefillBarriersForTest(std::span<const InstructionSnapshot> barriers) {
    assert(barriers_.empty() && barriers.size() <= kMaxBarriers);
    barriers_.assign(barriers.begin(), barriers.end());
  }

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

  static bool isEntryTrimmable(const EventInfo &e) {
    if (e.status == EventStatus::RETIRED) {
      return true;
    }
    return e.status == EventStatus::WAVE_COMPLETE &&
           (isWaveLocal(e.type) || (e.ldsIntervals.empty() && !e.hasLdsSourceReads));
  }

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
      if (!isEntryTrimmable(entries_[i])) {
        completed_lds_.emplace(base_offset_ + i, std::move(entries_[i]));
      }
    }
    entries_.erase(entries_.begin(), entries_.begin() + trimCount);
    base_offset_ += trimCount;
  }

  std::vector<EventInfo> entries_;
  /// The distinct barrier instructions some event crossed in flight. Kept for
  /// the life of the workgroup: a kernel has a handful.
  std::vector<InstructionSnapshot> barriers_;
  std::unordered_map<int, EventInfo> completed_lds_;
  int base_offset_ = 0;
};

} // namespace rocjitsu::plugins::race_detector
