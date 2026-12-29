// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "rocjitsu/vm/amdgpu/cu/lds_allocation.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/event_registry.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/lds_flush.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"
#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"
#include "util/diagnostic.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// Workgroup-level race detection state. Owns the event registry, live LDS
/// event lists, per-chunk byte counts, and per-wave WaveRaceStates.
///
/// Event lifecycle:
///   1. allocateEventId() — registers a new event (ACTIVE).
///   2. markEventWaveComplete() — retains completed LDS evidence in WAVE_COMPLETE
///      and retires events without peer evidence once a wait or
///      ordered counter-capacity backpressure satisfies all of the event's
///      wait-counter obligations.
///   3. retireEvent() — removes from live lists, decrements byte counts,
///      marks RETIRED. A completed LDS event is retired once every other live
///      wave has acquired it, through a barrier or an LDS barrier cell (see
///      Barrier ordering). When no other wave of the workgroup is live, an LDS
///      event is retired as soon as it completes.
///
/// Barrier ordering: for a direct handoff, the detector requires the issuing
/// wave to complete its LDS access before signalling or leaving, and the
/// accessing wave to pass its wait before accessing those bytes. Each round of a
/// barrier is a release/acquire channel, tracked with a vector clock over the
/// workgroup's waves:
///   - Each wave advances its epoch when it signals, leaves a named barrier
///     or arrives at an LDS barrier cell. An event records that epoch when its
///     LDS access completes (EventRegistry::releaseEpoch), even if its
///     register result remains pending.
///   - A signal releases into the round everything the wave has completed or
///     acquired; passing the wait of a round acquires everything released into
///     it. A wave that ends releases into every later workgroup round it had
///     not signalled, which cannot complete until it ends (CDNA5 ISA 5.6). A
///     round it had signalled can complete without its end, and orders only
///     what that signal released.
///   - A named barrier's threshold carries the releases of waves that
///     lowered it. A completed round snapshots those releases when it
///     notifies its members, before any of their waits pass.
///   - A wave that reads the signal count of a round in progress (with
///     S_GET_BARRIER_STATE) acquires what the signals counted so far released
///     into it, as passing the wait acquires a completed round.
///   - Another wave's completed event is ordered for a wave that has acquired
///     its epoch; it is retired once every live wave has.
/// A single s_barrier is reported as a round whose signals and waits coincide.
///
/// LDS barrier cells (CDNA5 ISA 11.2.2) feed the same clock. A cell is a 64-bit
/// LDS word that waves arrive at and poll instead of blocking at a barrier:
///   - An arrival releases into the cell's phase in progress, as a signal
///     releases into a round.
///   - An arrival also hands off the wave's in-flight LDS accesses that the
///     arrive is ordered after (WaveRaceState::handOffPending): they have
///     executed in LDS by the time the arrival does, although their wave has
///     not waited for them. A barrier signal, and an arrival of another kind,
///     is not ordered after them, so a handoff is not released on the wave's
///     epoch. Each wave has a handoff epoch per kind of arrival, advanced by
///     its arrivals of that kind; a handed-off event records the kind and that
///     epoch, and only the wave's arrivals of that kind release it. A wave
///     that acquired a handoff passes it on in everything it releases, since
///     it read the cell after the arrival. A handed-off event is ordered for
///     the waves that acquire its handoff, while its access is in flight and
///     after it completes; for its own wave nothing changes. It is retired
///     like any other event, once every other live wave has acquired the epoch
///     in which its LDS access completed.
///   - The arrival that rolls the cell's pending count under completes the
///     phase. A wave that reads the cell acquires every completed phase of
///     it, whether or not it then tests the phase.
///   - An arrival updates the cell atomically, so it conflicts only with
///     non-atomic writes of the cell, never with reads of it.
///
/// LDS race validation uses a two-level approach:
///   - Fast path: per-chunk byte counts (byteWriteCounts / byteReadCounts)
///     skip empty chunks and chunks owned by the accessing wave's
///     ordered LDS events.
///   - Slow path: when a chunk may contain a conflict, scans the intervals
///     of the events whose LDS access is in flight, and of each other wave's
///     completed events that the accessing wave has not acquired through a
///     barrier or an LDS barrier cell.
class RaceDetector {
public:
  /// @brief Reject wave counts that exceed the barrier-round bit capacity.
  static util::Result validate_wave_count(size_t waves, util::DiagnosticEmitter diagnostic = {});

  /// @pre nWaves is nonnegative and passes validate_wave_count().
  /// ldsSizeBytes is the CU backing capacity, independent of workgroup
  /// allocation metadata and the lazily materialized byte count.
  /// checkLdsWaw controls only LDS write-after-write reporting, and with it
  /// the tracking of each byte's possible last writers (recordLdsWrite).
  RaceDetector(int nWaves, Dim3d workgroupId, std::function<void(RaceViolation)> raceHandler,
               CounterCapacities, size_t ldsSizeBytes, bool checkLdsWaw = false);

  /// Allocate an event using the counter and ordering implied by its type.
  EventId allocateEventId(WaveId wave, InstructionSnapshot instruction, MemoryEventType type) {
    return allocateEventId(wave, instruction, type, {}, CounterObligations(type),
                           defaultMemoryOrder(type));
  }

  /// Allocate a workgroup-global event ID and record its metadata.
  EventId allocateEventId(WaveId, InstructionSnapshot instruction, MemoryEventType,
                          IntervalSet ldsIntervals,
                          std::span<const amdgpu::MemoryCounterObligation> counterObligations,
                          MemoryOrderClass memoryOrder, LdsAccess ldsAccess = {});

  /// Attach the LDS footprint after a mixed FLAT issue successfully translates its global lanes.
  void attachLdsIntervals(EventId event, IntervalSet intervals);

  /// Finish an event whose counter obligations have all been satisfied.
  void markEventWaveComplete(EventId);

  /// Record that an event's LDS access has completed, in its wave's current
  /// barrier epoch. The next signal, named barrier departure or barrier-cell
  /// arrival releases it to other waves.
  void stampReleaseEpoch(EventId);

  /// Hand an event whose LDS access is in flight off to other waves, at an LDS
  /// barrier arrival of `kind` in its wave's handoff epoch `epoch` of that
  /// kind.
  void markEventHandedOff(EventId eventId, BarrierCellArrival kind, uint32_t epoch) {
    events_.markHandedOff(eventId, kind, epoch);
  }

  /// Satisfy the event's obligations covered by one wait-counter update.
  /// Returns true once every obligation for the event has been satisfied.
  bool satisfyEventWaitCounter(EventId, amdgpu::WaitCounterType);
  template <typename OnSatisfied>
  bool satisfyEventWaitCounter(EventId eventId, amdgpu::WaitCounterType waitCounter,
                               OnSatisfied &&onSatisfied) {
    return events_.satisfyWaitCounter(eventId, waitCounter, std::forward<OnSatisfied>(onSatisfied));
  }
  std::optional<uint8_t> appendCounterOnly(EventId id, amdgpu::MemoryCounterObligation issue,
                                           EventRegistry::RoutedChanges *changes) {
    return events_.appendCounterOnly(id, issue, changes);
  }

  /// Retire an event. For LDS-touching events, removes from live lists
  /// and decrements per-byte counts. All events are marked RETIRED in the
  /// registry, enabling prefix trimming.
  void retireEvent(EventId);
  /// Publish a completed LDS portion at a workgroup barrier. Its VGPR result
  /// and other counter obligations may still be active.
  void retireLdsIntervals(EventId);

  /// @brief Check for RAW hazards against outstanding LDS writes.
  /// @details Same-wave accesses are ordered when the earlier LDS access has
  /// completed or both accesses share a non-UNORDERED LDS access class.
  /// Pass UNORDERED when only counter completion is ordered, not the LDS access.
  /// An arrival at an LDS barrier cell reads the cell it updates, and is
  /// checked here like any other atomic.
  void validateRead(int addr, WaveId, int lane, int nBytes,
                    MemoryOrderClass currentMemoryOrder = MemoryOrderClass::LDS,
                    uint8_t atomicBytes = 0) const;

  /// @brief Check one LDS range for WAR hazards.
  /// @details Uses the same LDS access ordering as validateRead.
  /// An arrival at an LDS barrier cell updates the cell atomically, so it
  /// races with no read and is not checked here.
  void validateWrite(int addr, WaveId, int lane, int nBytes,
                     MemoryOrderClass currentMemoryOrder = MemoryOrderClass::LDS,
                     uint8_t atomicBytes = 0) const;

  /// Whether the event has an LDS write to record for write-after-write tracking.
  bool tracksLdsWrite(EventId event) const;

  /// @brief Record that `event` wrote its LDS intervals, when checkLdsWaw is
  /// enabled. Call once per writing instruction, after validateWrite.
  /// @details Each LDS byte keeps its possible last writers: the writes that
  /// can still supply its value. The write replaces those ordered before it,
  /// by the rules validateWrite applies for `writeOrder`, and joins those that
  /// are not. A read ordered after two or more possible writers is reported
  /// as a write-after-write by validateRead, unless every one of them stores
  /// the same known bytes there. Writes that no read observes are not
  /// reported. `storedBytes` holds the bytes the write stores where they are
  /// known; null means none are.
  void recordLdsWrite(EventId event, MemoryOrderClass writeOrder,
                      std::shared_ptr<const LdsStoredBytes> storedBytes = nullptr);

  /// Byte ranges whose value two or more unordered writes can supply.
  size_t contestedLdsRanges() const { return contestedRanges_; }

  /// @brief Check an instruction's LDS intervals for conflicts, once for all
  /// its lanes.
  /// @details The intervals must describe valid LDS byte ranges. False proves
  /// that validateRead (or validateWrite, when isWrite) would report nothing
  /// for any access by `wave` within `accessed`, so per-lane validation can be
  /// skipped. First visits the 16-byte chunks of each interval, without
  /// scanning gaps between intervals; when a chunk has live bytes, scans the
  /// events the per-lane checks would scan, by the same rules, against the
  /// whole of `accessed`.
  /// `atomicBytes` is nonzero only when every lane of the access is a naturally
  /// aligned atomic of that width, as validateRead and validateWrite take it
  /// for one lane. With zero no event is exempted as an atomic of matching
  /// width, so true can be returned for an access whose lanes all pass.
  bool mayConflict(const IntervalSet &accessed, WaveId wave, bool isWrite,
                   MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes = 0) const;

  /// SRC2 reads a second LDS operand and updates its first address atomically.
  /// Both ranges share the issuing instruction's wait and barrier lifetime.
  void attachSrc2Source(EventId id, IntervalSet sourceReads);

  /// A tensor transfer whose descriptor requests it arrives at the barrier
  /// cell at `cell` when the transfer completes (CDNA5 ISA 11.2.2), updating
  /// the cell's 64 bits atomically. The cell shares the transfer's wait and
  /// barrier lifetime, so the arrival takes no TENSORcnt slot of its own. A
  /// write of the cell that is not an atomic of the cell's width races with
  /// it until the transfer is ordered before the write.
  void attachBarrierArrive(EventId transfer, uint32_t cell);

  /// True only when the complete access lies in the CU's logical LDS backing.
  bool validLdsRange(uint64_t address, uint64_t bytes) const {
    return bytes != 0 && address < ldsSizeBytes_ && bytes <= ldsSizeBytes_ - address;
  }

  /// Bytes in complete elements that fit the LDS backing. Vector transfers
  /// can retain a valid prefix when later elements are dropped as out of bounds.
  uint64_t ldsBytesInRange(uint64_t address, uint64_t bytes, uint64_t elementBytes) const {
    return amdgpu::whole_element_bytes_in_range(address, bytes, elementBytes, ldsSizeBytes_);
  }

  template <typename OnRestored>
  void restoreRoutedChanges(const EventRegistry::RoutedChanges &changes, OnRestored &&onRestored) {
    events_.restoreRoutedChanges(changes, std::forward<OnRestored>(onRestored));
  }
  const EventRegistry &events() const { return events_; }

  /// LDS events whose bytes another wave's access can still race with.
  size_t liveLdsWriteEvents() const { return liveLdsWriteEvents_; }
  size_t liveLdsReadEvents() const { return liveLdsReadEvents_; }

  Dim3d getWorkgroupId() const { return workgroupId; }
  const std::function<void(RaceViolation)> &getRaceHandler() const { return raceHandler; }

  WaveRaceState &getWaveRaceState(int waveIndex);

  /// Whether every other wave of the workgroup has ended, or there is none,
  /// so that no other wave can race with an event `wave` completes.
  bool isOnlyLiveWave(WaveId wave) const { return liveWaves_ == 1 && !ended_[wave.value]; }

  // -- Barrier ordering --

  /// `wave`'s signal was counted toward `round`: release into the round
  /// everything the wave has completed or acquired.
  void barrierSignaled(WaveId wave, BarrierRoundId round);

  /// Release the wave's completed and acquired accesses through its departure
  /// from named barrier `id`. A departure at zero can notify on its own.
  void namedBarrierLeft(WaveId wave, uint32_t id, bool alreadyZero);

  /// Discard earlier threshold reductions when INIT or SIGNAL assigns a count.
  /// Completed rounds keep the releases they already captured.
  void replaceNamedThreshold(uint32_t id);

  /// `round` completed. `armed` lists the waves whose completion bit the
  /// round set, whose next wait on this barrier it releases; not every wave
  /// it notified. A notified wave whose bit an earlier round left set is not
  /// armed: its wait passes for that round, and acquires that round.
  /// `wholeWorkgroup` is true for the workgroup barriers, which cannot
  /// complete until every wave has signalled or ended, so they also release
  /// the events of waves that ended.
  void barrierRoundCompleted(BarrierRoundId round, std::span<const WaveId> armed,
                             bool wholeWorkgroup);

  /// `wave` passed its wait for `round`: acquire everything released into it.
  void barrierWaitPassed(WaveId wave, BarrierRoundId round);

  /// `wave` read the signal count of `round`, which has not completed: acquire
  /// what the signals counted so far released into it.
  void barrierStateRead(WaveId wave, BarrierRoundId round);

  /// `wave` ended. Its implicit end-of-program wait has already been applied.
  void waveEnded(WaveId wave);

  // -- LDS barrier cells (CDNA5 ISA 11.2.2) --

  /// `wave` arrived at the barrier cell at LDS byte `address`; `completed` if
  /// the arrival changed the cell's phase. The arrival releases into the
  /// cell's phase in progress everything the wave has completed or acquired,
  /// and hands off the in-flight accesses `kind` is ordered after. A Ds
  /// arrival returns the cell, so it also reads it.
  void barrierCellArrived(WaveId wave, uint32_t address, BarrierCellArrival kind, bool completed);

  /// `wave` read the LDS bytes `accessed`: acquire every completed phase of
  /// each barrier cell with a byte of its state dword among them. Does nothing
  /// while no wave has arrived at a cell.
  void acquireBarrierCells(WaveId wave, const IntervalSet &accessed);

  /// Cells some wave has arrived at. A cell is kept for the life of the
  /// workgroup.
  size_t barrierCellCount() const { return cells_.size(); }

  /// Rounds that have not completed, or that a member has yet to wait for.
  size_t openBarrierRounds() const { return openRounds_; }

  // -- LDS flush (gfx1250) --

  /// Track the LDS writes that need a flush before a copy (LdsFlushTracker).
  void enableLdsFlush() {
    ldsFlush_.emplace(waveCount(), [this](WaveId accessor, EventId event) {
      return ldsAccessOrderedBefore(accessor, event);
    });
  }
  /// The flush tracker, or null when enableLdsFlush() was not called.
  LdsFlushTracker *ldsFlush() { return ldsFlush_ ? &*ldsFlush_ : nullptr; }

  /// Whether the LDS access of `event` is ordered before an access by `accessor`.
  ///
  /// For the wave that issued the access, it is ordered once a wait completes it; for another
  /// wave, once a barrier or an LDS barrier cell orders it. A retired event is ordered for every
  /// wave.
  bool ldsAccessOrderedBefore(WaveId accessor, EventId event) const;

  /// The most waves a workgroup can have; barrier rounds keep a bit per wave.
  static constexpr int kMaxWaves = 64;

private:
  friend class RaceDetectorPlugin;

  void indexLdsIntervals(EventId event);

  /// A slot for one round. Closed slots keep their storage for reuse, since a
  /// workgroup typically has one or two rounds open at a time.
  struct BarrierRoundState {
    BarrierRoundId id;
    bool open = false;
    bool completed = false;
    /// Bit per member that has not yet passed the round's wait.
    uint64_t awaiting = 0;
    /// Bit per wave whose signal was counted toward the round.
    uint64_t signalled = 0;
    /// The clock released into the round.
    std::vector<uint32_t> clock;
  };

  int waveCount() const { return static_cast<int>(waveRaceStates.size()); }

  /// Highest epoch of `owner` that `accessor` has acquired. A wave's own
  /// entry is its current epoch.
  uint32_t &acquired(WaveId accessor, WaveId owner) {
    return acquired_[static_cast<size_t>(accessor.value) * clockSize() + owner.value];
  }
  uint32_t acquired(WaveId accessor, WaveId owner) const {
    return acquired_[static_cast<size_t>(accessor.value) * clockSize() + owner.value];
  }

  /// Whether `matches` holds for any event an LDS access by `accessor` in
  /// `currentMemoryOrder` has to be checked against, as unorderedWith decides:
  /// the events whose LDS access is in flight, and each event of another wave
  /// whose LDS access completed in an epoch `accessor` has not acquired. A
  /// wave's history is in epoch order, so those are a suffix of it, and the
  /// events a barrier has ordered before the access are never visited, nor is
  /// a history whose bounds are disjoint from [start, end), which must cover
  /// the access. Checks earlier writes or reads as selected by pendingWrites.
  /// Stops at the first event for which `matches` returns true.
  template <typename Matches>
  bool anyCheckedLdsEvent(WaveId accessor, bool pendingWrites, MemoryOrderClass currentMemoryOrder,
                          int start, int end, uint8_t atomicBytes, Matches matches) const;

  /// Whether `matches` holds for any attached LDS read that a write by
  /// `accessor` has to be checked against: all but the accessor's own that are
  /// ordered with the write, and another wave's that a barrier has ordered
  /// before it or that was handed off to the accessor. Stops at the first read
  /// for which `matches` returns true.
  void attachLdsRead(EventId id, IntervalSet bytes, bool barrierArrive);

  template <typename Matches>
  bool anyCheckedAttachedRead(WaveId accessor, MemoryOrderClass currentMemoryOrder,
                              Matches matches) const;

  /// Whether a barrier has ordered another wave's completed event before
  /// `accessor`'s access.
  bool ordered(WaveId accessor, EventId) const;

  /// Whether `accessor` has acquired the handoff of another wave's event at an
  /// LDS barrier arrival, which orders the event's LDS access before
  /// `accessor`'s whether or not that access has completed.
  bool handedOffTo(WaveId accessor, EventId) const;

  /// Whether an LDS access by `accessor` in `currentMemoryOrder` must be
  /// checked against the live LDS bytes of an event: the event is not an
  /// atomic matching an access whose lanes are all atomics of `atomicBytes`,
  /// and is not ordered before the access. The accessor's own event is ordered
  /// once its LDS access has completed or when both share a non-UNORDERED
  /// class. Another wave's is ordered once the accessor has acquired the epoch
  /// in which its LDS access completed, or its handoff at an LDS barrier
  /// arrival.
  bool unorderedWith(EventId, WaveId accessor, MemoryOrderClass currentMemoryOrder,
                     uint8_t atomicBytes) const;

  BarrierRoundState *findRound(BarrierRoundId round);
  /// The open slot for `round`, opening one if needed.
  BarrierRoundState &roundState(BarrierRoundId round);
  void closeRound(BarrierRoundState &state);

  /// `wave` will not wait for any completed round of `barrier`, or of any
  /// barrier when `barrier` is empty. Rounds no member waits for are dropped.
  void stopAwaiting(WaveId wave, std::optional<uint8_t> barrier);

  /// Raise `accessor`'s acquired epoch and handoff epochs of each owner to at
  /// least `clock`'s, retiring the events that every other live wave has now
  /// acquired.
  void acquire(WaveId accessor, std::span<const uint32_t> clock);

  /// Join into `clock` what `wave` releases: the epoch and handoff epochs it
  /// has acquired of every wave, and its own epoch. Of its own handoff epochs
  /// it releases only that of `arrival`, the kind of LDS barrier arrival
  /// making the release, if any: a barrier signal, the wave's end and an
  /// arrival of another kind are not ordered after the accesses handed off.
  void joinReleased(std::span<uint32_t> clock, WaveId wave,
                    std::optional<BarrierCellArrival> arrival = std::nullopt) const;

  /// Publish through a signal or departure and start a fresh epoch for later accesses.
  void releaseToBarrier(WaveId wave, std::span<uint32_t> clock);

  /// One LDS barrier cell some wave has arrived at.
  struct BarrierCell {
    uint32_t address = 0;
    /// The clock released into the phase in progress.
    std::vector<uint32_t> open;
    /// The clock released into the completed phases. Phases complete in order,
    /// so a reader of one has every earlier one behind it.
    std::vector<uint32_t> done;
  };

  /// The phase is in the cell's low dword: bits [31:WIDTH] (CDNA5 ISA 11.2.2,
  /// Table 70). A read of any byte of that dword is taken to observe it.
  static constexpr int kBarrierCellStateBytes = 4;

  BarrierCell &barrierCell(uint32_t address);

  // A clock has one section of waveCount() entries for the waves' epochs,
  // then one for their handoff epochs of each kind of LDS barrier arrival.
  static constexpr int kArrivalKinds = 3;
  static_assert(static_cast<int>(BarrierCellArrival::Tensor) == kArrivalKinds - 1,
                "a clock has one handoff section per BarrierCellArrival");
  int clockSize() const { return (1 + kArrivalKinds) * waveCount(); }
  /// Index in a clock of `owner`'s handoff epoch of `kind`.
  int handoffIndex(BarrierCellArrival kind, WaveId owner) const {
    return (1 + static_cast<int>(kind)) * waveCount() + owner.value;
  }

  std::span<uint32_t> acquiredRow(WaveId wave) {
    return std::span(acquired_).subspan(static_cast<size_t>(wave.value) * clockSize(), clockSize());
  }
  std::span<const uint32_t> acquiredRow(WaveId wave) const {
    return std::span(acquired_).subspan(static_cast<size_t>(wave.value) * clockSize(), clockSize());
  }

  /// A wave at `owner`'s coverage minimum raised its entry, so `owner`'s
  /// events it was holding back may now be retirable.
  void leaveCoverageMinimum(WaveId owner);

  /// Recompute `owner`'s coverage from the live waves and retire what it
  /// covers.
  void recomputeCoverage(WaveId owner);

  /// Recompute the coverage that waves ending left stale.
  void refreshStaleCoverage();

  struct LdsChunkCounts {
    int64_t bytes = 0;
    /// When bytes > 0, a nonnegative owner proves that every counted event
    /// is an ordinary LDS access from this wave. -1 makes no ownership claim.
    /// Removing events preserves a known owner; a mixed chunk stays
    /// conservative until its count drains, even if only one wave remains.
    WaveId orderedWave{-1};
  };

  void adjustByteCounts(const IntervalSet &ivs, std::vector<LdsChunkCounts> &counts, int delta,
                        WaveId orderedWave = WaveId{-1});
  static bool hasPotentialLdsConflict(int addr, int nBytes,
                                      const std::vector<LdsChunkCounts> &counts, WaveId wave,
                                      MemoryOrderClass currentMemoryOrder);
  bool mayConflictWith(const IntervalSet &accessed, WaveId wave, bool pendingWrites,
                       MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const;
  /// Report every unordered event overlapping the access: pending writes for a
  /// read-after-write hazard, pending reads for a write-after-read hazard.
  void reportUnorderedOverlaps(LdsHazard hazard, int addr, WaveId wave, int lane, int nBytes,
                               MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const;

  /// LDS bytes an event reads besides its own intervals: the source operand of
  /// an SRC2 instruction, or the barrier cell a tensor transfer arrives at.
  /// They share the event's wait and barrier lifetime. Scanned whole during
  /// write validation: they are few, and stay here until the event retires.
  struct AttachedLdsRead {
    EventId id;
    IntervalSet bytes;
    /// The bytes are a barrier cell, which the event updates atomically.
    bool barrierArrive = false;
  };
  std::vector<AttachedLdsRead> attachedLdsReads;

  /// LDS write events whose LDS access is in flight (for scanning during read and write
  /// validation). Once the access completes the event is in its wave's
  /// history instead, in the order of the barrier epochs that release it.
  std::vector<EventId> ldsWriteEvents;

  /// LDS read events whose LDS access is in flight (for scanning during write
  /// validation).
  std::vector<EventId> ldsReadEvents;

  /// LDS events with live bytes, in flight or in a wave's history.
  size_t liveLdsWriteEvents_ = 0;
  size_t liveLdsReadEvents_ = 0;

  /// Outstanding write/read counts at chunk granularity for fast-path
  /// validation. Indexed by byte address / kCountGranularity. Conservative:
  /// may over-report conflicts for sub-chunk accesses. Vectors start empty
  /// and grow only within the CU backing capacity as LDS events arrive.
  static constexpr int kCountGranularity = 16;
  /// Sole-owner tracking avoids rescanning a long loop's own ordered LDS
  /// history, using one wave ID per chunk rather than per-wave counters.
  /// Events remain live for other waves until a barrier retires them.
  std::vector<LdsChunkCounts> byteWriteCounts;
  std::vector<LdsChunkCounts> byteReadCounts;

  size_t ldsSizeBytes_;
  bool checkLdsWaw_;
  EventRegistry events_;

  /// The possible last writers of LDS bytes, newest first, in disjoint ranges
  /// keyed by their first byte. Adjacent ranges with the same writers merge.
  /// Bytes never written while checkLdsWaw is enabled have no range.
  struct PossibleWriters {
    int end;
    std::vector<LdsWriteRecord> writers;
  };
  std::map<int, PossibleWriters> possibleWriters_;
  /// Ranges with two or more possible writers.
  size_t contestedRanges_ = 0;

  /// Whether `writer` is ordered before an access by `accessor`: its LDS bytes
  /// have been published to every wave, or unorderedWith does not hold.
  bool writerOrderedBefore(const LdsWriteRecord &writer, WaveId accessor,
                           MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const;
  /// Split the range containing `at`, if any, so that a range starts there.
  void splitPossibleWritersAt(int at);
  /// Insert a range, merging it with an adjacent range of the same writers.
  void insertPossibleWriters(int start, PossibleWriters range);
  /// The first possible-writer range that ends after `start`.
  std::map<int, PossibleWriters>::const_iterator firstPossibleWritersAfter(int start) const;
  bool overlapsContested(int start, int end) const;
  /// Report a read of [addr, addr + nBytes) ordered after two or more possible
  /// writers of a byte that do not all store the same known value there. A
  /// read unordered with a possible writer is left to the read-after-write
  /// check.
  void reportObservedWrites(int addr, WaveId wave, int lane, int nBytes,
                            MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const;

  Dim3d workgroupId;
  std::function<void(RaceViolation)> raceHandler;

  /// One WaveRaceState per wave, indexed by wave ID.
  std::vector<WaveRaceState> waveRaceStates;

  /// One clock of clockSize() entries per acquiring wave, row-major: what the
  /// wave has acquired of each wave. A wave's own entries are its current
  /// epoch and handoff epochs.
  std::vector<uint32_t> acquired_;
  /// Per owner, the lowest epoch of it that every other live wave has
  /// acquired; its completed events up to that epoch are retired.
  std::vector<uint32_t> covered_;
  /// Per owner, how many other live waves have acquired exactly covered_.
  std::vector<int> atCoverage_;
  /// Owners whose last wave at covered_ ended. Their coverage is recomputed,
  /// and what it covers retired, at the next barrier wait or read of an LDS
  /// barrier cell rather than when the wave ends: the wave's halt is reported under the plugin
  /// group's lock, and at the end of a workgroup nothing remains to benefit. Until then the covered
  /// events are still checked, and skipped as ordered.
  std::vector<bool> staleCoverage_;
  bool hasStaleCoverage_ = false;
  int liveWaves_ = 0;
  /// The join of the clocks of the waves that ended.
  std::vector<uint32_t> exitClock_;
  /// Allocated on the first LEAVE. Slot id - 1 holds the releases for the
  /// current threshold, which can outlive several rounds of counted signals.
  std::vector<std::vector<uint32_t>> departureClocks_;
  /// Bit per wave that ended.
  uint64_t endedWaves_ = 0;
  std::vector<bool> ended_;
  std::vector<BarrierRoundState> rounds_;
  size_t openRounds_ = 0;
  /// Kept for the life of the workgroup and searched linearly, by each arrival
  /// and by each LDS load once a cell exists: a kernel has a handful.
  std::vector<BarrierCell> cells_;
  std::optional<LdsFlushTracker> ldsFlush_;
};

} // namespace rocjitsu::plugins::race_detector
