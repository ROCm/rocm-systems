// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

util::Result RaceDetector::validate_wave_count(size_t waves, util::DiagnosticEmitter diagnostic) {
  if (waves > kMaxWaves) {
    return diagnostic.emit() << "race detector supports at most " << kMaxWaves
                             << " waves in a workgroup, got " << waves;
  }
  return util::Result::success();
}

RaceDetector::RaceDetector(int nWaves, Dim3d workgroupId,
                           std::function<void(RaceViolation)> raceHandler,
                           CounterCapacities counterCapacities, size_t ldsSizeBytes,
                           bool checkLdsWaw)
    : ldsSizeBytes_(ldsSizeBytes), checkLdsWaw_(checkLdsWaw), workgroupId(workgroupId),
      raceHandler(std::move(raceHandler)) {
  assert(nWaves >= 0 && validate_wave_count(static_cast<size_t>(nWaves)).succeeded());
  waveRaceStates.reserve(nWaves);
  for (int i = 0; i < nWaves; ++i) {
    waveRaceStates.emplace_back(WaveId{i}, this, counterCapacities);
  }
  acquired_.assign(static_cast<size_t>(nWaves) * clockSize(), 0);
  // Each wave starts in epoch 1, and in handoff epoch 1 of each kind, so 0
  // means nothing acquired.
  for (int i = 0; i < nWaves; ++i) {
    const WaveId wave{i};
    acquired(wave, wave) = 1;
    for (int kind = 0; kind < kArrivalKinds; ++kind) {
      acquiredRow(wave)[handoffIndex(static_cast<BarrierCellArrival>(kind), wave)] = 1;
    }
  }
  exitClock_.assign(clockSize(), 0);
  ended_.assign(nWaves, false);
  // With no other wave, nothing holds back retirement.
  covered_.assign(nWaves, nWaves == 1 ? std::numeric_limits<uint32_t>::max() : 0);
  atCoverage_.assign(nWaves, nWaves - 1);
  staleCoverage_.assign(nWaves, false);
  liveWaves_ = nWaves;
}

WaveRaceState &RaceDetector::getWaveRaceState(int waveIndex) {
  assert(waveIndex >= 0 && waveIndex < static_cast<int>(waveRaceStates.size()));
  return waveRaceStates[waveIndex];
}

EventId
RaceDetector::allocateEventId(WaveId waveId, InstructionSnapshot instruction, MemoryEventType type,
                              IntervalSet ldsIntervals,
                              std::span<const amdgpu::MemoryCounterObligation> counterObligations,
                              MemoryOrderClass memoryOrder, LdsAccess ldsAccess) {
  bool hasLds = !ldsIntervals.empty();
  // An event with no counter obligation is complete now, in its wave's
  // current barrier epoch.
  EventId eid = events_.add(waveId, instruction, type, std::move(ldsIntervals), counterObligations,
                            memoryOrder, ldsAccess);
  if (hasLds) {
    indexLdsIntervals(eid);
  }
  return eid;
}

void RaceDetector::attachLdsIntervals(EventId eid, IntervalSet intervals) {
  events_.attachLdsIntervals(eid, std::move(intervals));
  indexLdsIntervals(eid);
}

void RaceDetector::indexLdsIntervals(EventId eid) {
  const auto &ivs = events_.ldsIntervals(eid);
  const WaveId orderedWave =
      events_.ldsOrder(eid) == MemoryOrderClass::LDS ? events_.waveId(eid) : WaveId{-1};
  // The LDS access is in flight until stampReleaseEpoch.
  assert(events_.releaseEpoch(eid) == 0);
  if (events_.writesLds(eid)) {
    ldsWriteEvents.push_back(eid);
    ++liveLdsWriteEvents_;
    adjustByteCounts(ivs, byteWriteCounts, +1, orderedWave);
  }
  if (events_.readsLds(eid)) {
    ldsReadEvents.push_back(eid);
    ++liveLdsReadEvents_;
    adjustByteCounts(ivs, byteReadCounts, +1, orderedWave);
  }
}

void RaceDetector::attachSrc2Source(EventId id, IntervalSet sourceReads) {
  attachLdsRead(id, std::move(sourceReads), /*barrierArrive=*/false);
}

void RaceDetector::attachBarrierArrive(EventId transfer, uint32_t cell) {
  IntervalSet bytes;
  bytes.append(static_cast<int>(cell), static_cast<int>(cell) + kBarrierCellBytes);
  bytes.finalize();
  attachLdsRead(transfer, std::move(bytes), /*barrierArrive=*/true);
}

void RaceDetector::attachLdsRead(EventId id, IntervalSet bytes, bool barrierArrive) {
  if (bytes.empty()) {
    return;
  }
  events_.markLdsSourceReads(id);
  const auto owner =
      events_.ldsOrder(id) == MemoryOrderClass::LDS ? events_.waveId(id) : WaveId{-1};
  adjustByteCounts(bytes, byteReadCounts, +1, owner);
  attachedLdsReads.push_back({id, std::move(bytes), barrierArrive});
}

void RaceDetector::markEventWaveComplete(EventId eventId) { events_.markComplete(eventId); }

void RaceDetector::stampReleaseEpoch(EventId eventId) {
  const WaveId owner = events_.waveId(eventId);
  events_.setReleaseEpoch(eventId, acquired(owner, owner));
  // The caller appends the event to its wave's history, where the other waves
  // find it until they acquire this epoch.
  if (!events_.hasLiveLdsIntervals(eventId)) {
    return;
  }
  if (events_.writesLds(eventId)) {
    removeFromUnorderedList(ldsWriteEvents, eventId);
  }
  if (events_.readsLds(eventId)) {
    removeFromUnorderedList(ldsReadEvents, eventId);
  }
}

namespace {

/// Join `from` into `into`, element-wise maximum.
void joinClock(std::span<uint32_t> into, std::span<const uint32_t> from) {
  assert(into.size() == from.size());
  for (size_t index = 0; index < into.size(); ++index) {
    into[index] = std::max(into[index], from[index]);
  }
}

} // namespace

void RaceDetector::joinReleased(std::span<uint32_t> clock, WaveId wave,
                                std::optional<BarrierCellArrival> arrival) const {
  // Hold back the wave's own handoff epochs, except that of `arrival`.
  std::array<uint32_t, kArrivalKinds> held;
  for (int kind = 0; kind < kArrivalKinds; ++kind) {
    held[kind] = clock[handoffIndex(static_cast<BarrierCellArrival>(kind), wave)];
  }
  joinClock(clock, acquiredRow(wave));
  for (int kind = 0; kind < kArrivalKinds; ++kind) {
    if (static_cast<BarrierCellArrival>(kind) != arrival) {
      clock[handoffIndex(static_cast<BarrierCellArrival>(kind), wave)] = held[kind];
    }
  }
}

RaceDetector::BarrierRoundState *RaceDetector::findRound(BarrierRoundId round) {
  for (BarrierRoundState &state : rounds_) {
    if (state.open && state.id == round) {
      return &state;
    }
  }
  return nullptr;
}

RaceDetector::BarrierRoundState &RaceDetector::roundState(BarrierRoundId round) {
  if (BarrierRoundState *state = findRound(round)) {
    return *state;
  }
  // Reuse a closed slot, and its clock's storage, before adding one.
  auto slot = std::ranges::find_if(rounds_, [](const BarrierRoundState &s) { return !s.open; });
  if (slot == rounds_.end()) {
    slot = rounds_.insert(rounds_.end(), BarrierRoundState{});
  }
  slot->id = round;
  slot->open = true;
  slot->completed = false;
  slot->awaiting = 0;
  slot->signalled = 0;
  slot->clock.assign(clockSize(), 0);
  ++openRounds_;
  // A named barrier's counted signals can be discarded by S_BARRIER_INIT, and
  // its round can complete while no live wave has joined it; neither is
  // reported. A newer generation shows that an older round which has not
  // completed never will.
  if (round.namedId != 0) {
    for (BarrierRoundState &older : rounds_) {
      if (older.open && !older.completed && older.id.barrier == round.barrier &&
          older.id.namedId == round.namedId && older.id.generation < round.generation) {
        closeRound(older);
      }
    }
  }
  return *slot;
}

void RaceDetector::closeRound(BarrierRoundState &state) {
  state.open = false;
  --openRounds_;
}

void RaceDetector::releaseToBarrier(WaveId wave, std::span<uint32_t> clock) {
  joinReleased(clock, wave);
  // Later completions and operand reads need a new release.
  ++acquired(wave, wave);
  waveRaceStates[wave.value].forgetLdsOperandReads();
}

void RaceDetector::barrierSignaled(WaveId wave, BarrierRoundId round) {
  BarrierRoundState &state = roundState(round);
  releaseToBarrier(wave, state.clock);
  state.signalled |= uint64_t{1} << wave.value;
}

void RaceDetector::replaceNamedThreshold(uint32_t id) {
  assert(id != 0);
  if (id <= departureClocks_.size()) {
    departureClocks_[id - 1].clear();
  }
}

void RaceDetector::namedBarrierLeft(WaveId wave, uint32_t id, bool alreadyZero) {
  assert(id != 0);
  if (id > departureClocks_.size()) {
    departureClocks_.resize(id);
  }
  auto &clock = departureClocks_[id - 1];
  // At zero each further LEAVE can notify on its own. It carries only
  // that wave's release, even if nobody consumed the previous notification.
  if (alreadyZero) {
    clock.clear();
  }
  clock.resize(clockSize(), 0);
  releaseToBarrier(wave, clock);
}

void RaceDetector::barrierRoundCompleted(BarrierRoundId round, std::span<const WaveId> armed,
                                         bool wholeWorkgroup) {
  BarrierRoundState &state = roundState(round);
  if (wholeWorkgroup) {
    // The round could not complete until each wave had signalled or ended, so
    // it follows everything an ended wave completed, unless that wave had
    // signalled the round: then the round could complete without its end, and
    // orders only what the signal released.
    if ((state.signalled & endedWaves_) == 0) {
      joinClock(state.clock, exitClock_);
    } else {
      for (int wave = 0; wave < waveCount(); ++wave) {
        const uint64_t bit = uint64_t{1} << wave;
        if ((endedWaves_ & bit) == 0 || (state.signalled & bit) != 0) {
          continue;
        }
        joinReleased(state.clock, WaveId{wave});
      }
    }
  } else if (round.namedId != 0 && round.namedId <= departureClocks_.size()) {
    // Snapshot at completion. Earlier count reads see signals alone and a
    // later replacement cannot change an unread notification.
    const auto &clock = departureClocks_[round.namedId - 1];
    if (!clock.empty()) {
      joinClock(state.clock, clock);
    }
  }
  state.completed = true;
  state.awaiting = 0;
  for (WaveId wave : armed) {
    if (!ended_[wave.value]) {
      state.awaiting |= uint64_t{1} << wave.value;
    }
  }
  // The round set these waves' completion bit, so the bit was clear: a wave it
  // arms no longer waits for an older round of this barrier's bit. It passed
  // that wait, or S_BARRIER_JOIN or S_BARRIER_LEAVE cleared the bit
  // without a wait. Its next wait acquires this round's clock. Waves this
  // round did not arm keep their older waits.
  if (state.awaiting != 0) {
    for (BarrierRoundState &older : rounds_) {
      if (&older == &state || !older.open || !older.completed ||
          older.id.barrier != round.barrier || (older.awaiting & state.awaiting) == 0) {
        continue;
      }
      older.awaiting &= ~state.awaiting;
      if (older.awaiting == 0) {
        closeRound(older);
      }
    }
  }
  if (state.awaiting == 0) {
    closeRound(state);
  }
}

void RaceDetector::barrierWaitPassed(WaveId wave, BarrierRoundId round) {
  refreshStaleCoverage();
  if (BarrierRoundState *state = findRound(round); state && state->completed) {
    acquire(wave, state->clock);
  }
  // The wave's completion bit is now clear. It never waits for another round
  // of this barrier that has already completed: one that completed while the
  // bit was set left the bit unchanged (CDNA5 ISA 5.6.1).
  stopAwaiting(wave, round.barrier);
}

void RaceDetector::barrierStateRead(WaveId wave, BarrierRoundId round) {
  BarrierRoundState *state = findRound(round);
  if (!state || state->completed) {
    return;
  }
  refreshStaleCoverage();
  acquire(wave, state->clock);
}

void RaceDetector::waveEnded(WaveId wave) {
  assert(!ended_[wave.value]);
  ended_[wave.value] = true;
  endedWaves_ |= uint64_t{1} << wave.value;
  joinReleased(exitClock_, wave);
  stopAwaiting(wave, std::nullopt);
  --liveWaves_;
  // The ended wave no longer holds back any other wave's retirement. Where it
  // was the last wave at an owner's coverage, the coverage is recomputed at
  // the next barrier wait or read of an LDS barrier cell (see staleCoverage_).
  for (int owner = 0; owner < waveCount(); ++owner) {
    if (owner == wave.value || staleCoverage_[owner] ||
        acquired(wave, WaveId{owner}) != covered_[owner]) {
      continue;
    }
    if (--atCoverage_[owner] == 0) {
      staleCoverage_[owner] = true;
      hasStaleCoverage_ = true;
    }
  }
}

void RaceDetector::refreshStaleCoverage() {
  if (!hasStaleCoverage_) {
    return;
  }
  hasStaleCoverage_ = false;
  for (int owner = 0; owner < waveCount(); ++owner) {
    if (!staleCoverage_[owner]) {
      continue;
    }
    staleCoverage_[owner] = false;
    recomputeCoverage(WaveId{owner});
  }
}

void RaceDetector::stopAwaiting(WaveId wave, std::optional<uint8_t> barrier) {
  const uint64_t bit = uint64_t{1} << wave.value;
  for (BarrierRoundState &state : rounds_) {
    if (!state.open || !state.completed || (barrier && state.id.barrier != *barrier) ||
        (state.awaiting & bit) == 0) {
      continue;
    }
    state.awaiting &= ~bit;
    if (state.awaiting == 0) {
      closeRound(state);
    }
  }
}

void RaceDetector::acquire(WaveId accessor, std::span<const uint32_t> clock) {
  for (int owner = 0; owner < waveCount(); ++owner) {
    uint32_t &entry = acquired(accessor, WaveId{owner});
    if (clock[owner] <= entry) {
      continue;
    }
    const bool wasAtCoverage = owner != accessor.value && entry == covered_[owner];
    entry = clock[owner];
    if (wasAtCoverage) {
      leaveCoverageMinimum(WaveId{owner});
    }
  }
  // Handoff epochs order events but retire none, so they have no coverage.
  const auto row = acquiredRow(accessor);
  for (int index = waveCount(); index < clockSize(); ++index) {
    row[index] = std::max(row[index], clock[index]);
  }
}

void RaceDetector::leaveCoverageMinimum(WaveId owner) {
  // Coverage can rise only when the last wave at the minimum leaves it.
  if (--atCoverage_[owner.value] == 0) {
    recomputeCoverage(owner);
  }
}

void RaceDetector::recomputeCoverage(WaveId owner) {
  uint32_t covered = std::numeric_limits<uint32_t>::max();
  int atCoverage = 0;
  for (int accessor = 0; accessor < waveCount(); ++accessor) {
    if (accessor == owner.value || ended_[accessor]) {
      continue;
    }
    const uint32_t entry = acquired(WaveId{accessor}, owner);
    if (entry < covered) {
      covered = entry;
      atCoverage = 1;
    } else if (entry == covered) {
      ++atCoverage;
    }
  }
  covered_[owner.value] = covered;
  atCoverage_[owner.value] = atCoverage;
  waveRaceStates[owner.value].retireReleasedThrough(covered);
}

bool RaceDetector::ordered(WaveId accessor, EventId eventId) const {
  // An event has a release epoch once its LDS access has completed.
  const uint32_t releaseEpoch = events_.releaseEpoch(eventId);
  return releaseEpoch != 0 && acquired(accessor, events_.waveId(eventId)) >= releaseEpoch;
}

bool RaceDetector::ldsAccessOrderedBefore(WaveId accessor, EventId eventId) const {
  if (!events_.contains(eventId) || events_.status(eventId) == EventStatus::RETIRED) {
    return true;
  }
  if (events_.waveId(eventId) == accessor) {
    return events_.ldsAccessComplete(eventId);
  }
  return ordered(accessor, eventId) || handedOffTo(accessor, eventId);
}

bool RaceDetector::handedOffTo(WaveId accessor, EventId eventId) const {
  const WaveId owner = events_.waveId(eventId);
  const std::optional<BarrierCellArrival> kind = events_.handoffKind(eventId);
  return kind && owner != accessor &&
         acquiredRow(accessor)[handoffIndex(*kind, owner)] >= events_.handoffEpoch(eventId);
}

bool RaceDetector::unorderedWith(EventId eventId, WaveId accessor,
                                 MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const {
  if (events_.atomicLdsElementMatches(eventId, atomicBytes)) {
    return false;
  }
  if (accessor == events_.waveId(eventId)) {
    // The LDS bytes are safe only when the two operations share a proven FIFO
    // completion class: operations in the same non-UNORDERED class complete in
    // issue order. An explicit wait that completed the older access also makes
    // them safe. A read's destination VGPR remains independently protected by
    // its wait-counter obligations.
    return !events_.ldsAccessComplete(eventId) &&
           (currentMemoryOrder == MemoryOrderClass::UNORDERED ||
            events_.ldsOrder(eventId) != currentMemoryOrder);
  }
  return !ordered(accessor, eventId) && !handedOffTo(accessor, eventId);
}

RaceDetector::BarrierCell &RaceDetector::barrierCell(uint32_t address) {
  const auto cell = std::ranges::find(cells_, address, &BarrierCell::address);
  if (cell != cells_.end()) {
    return *cell;
  }
  return cells_.emplace_back(BarrierCell{.address = address,
                                         .open = std::vector<uint32_t>(clockSize(), 0),
                                         .done = std::vector<uint32_t>(clockSize(), 0)});
}

void RaceDetector::barrierCellArrived(WaveId wave, uint32_t address, BarrierCellArrival kind,
                                      bool completed) {
  // With no other wave there is nothing to order, and events retire when
  // they complete.
  if (waveCount() == 1) {
    return;
  }
  uint32_t &handoffEpoch = acquiredRow(wave)[handoffIndex(kind, wave)];
  waveRaceStates[wave.value].handOffPending(kind, handoffEpoch);
  BarrierCell &cell = barrierCell(address);
  joinReleased(cell.open, wave, kind);
  // Events the wave completes from now on wait for its next release, and so
  // do the LDS operands it reads from now on. Accesses it issues from now on
  // wait for its next arrival of this kind.
  ++acquired(wave, wave);
  ++handoffEpoch;
  waveRaceStates[wave.value].forgetLdsOperandReads();
  if (completed) {
    joinClock(cell.done, cell.open);
    std::ranges::fill(cell.open, 0);
  }
  if (kind == BarrierCellArrival::Ds) {
    refreshStaleCoverage();
    acquire(wave, cell.done);
  }
}

// A cell's address fits an int: the plugin reports only cells inside the LDS
// backing, whose byte addresses the interval sets index as int.
void RaceDetector::acquireBarrierCells(WaveId wave, const IntervalSet &accessed) {
  // Indexed: acquiring retires events, which never adds a cell.
  for (size_t index = 0; index < cells_.size(); ++index) {
    const int address = static_cast<int>(cells_[index].address);
    if (!accessed.overlapsRange(address, address + kBarrierCellStateBytes)) {
      continue;
    }
    refreshStaleCoverage();
    acquire(wave, cells_[index].done);
  }
}

bool RaceDetector::satisfyEventWaitCounter(EventId eventId, amdgpu::WaitCounterType waitCounter) {
  return events_.satisfyWaitCounter(eventId, waitCounter);
}

void RaceDetector::retireLdsIntervals(EventId eventId) {
  // An event can have both a source operand and a barrier cell attached.
  for (size_t index = 0; index < attachedLdsReads.size();) {
    if (attachedLdsReads[index].id != eventId) {
      ++index;
      continue;
    }
    adjustByteCounts(attachedLdsReads[index].bytes, byteReadCounts, -1);
    std::swap(attachedLdsReads[index], attachedLdsReads.back());
    attachedLdsReads.pop_back();
  }
  const auto &bytes = events_.ldsIntervals(eventId);
  if (!events_.hasLiveLdsIntervals(eventId)) {
    return;
  }
  // An event whose LDS access completed is in its wave's history, which the
  // wave trims as it retires events.
  const bool inFlight = events_.releaseEpoch(eventId) == 0;
  if (events_.writesLds(eventId)) {
    if (inFlight) {
      removeFromUnorderedList(ldsWriteEvents, eventId);
    }
    --liveLdsWriteEvents_;
    adjustByteCounts(bytes, byteWriteCounts, -1);
  }
  if (events_.readsLds(eventId)) {
    if (inFlight) {
      removeFromUnorderedList(ldsReadEvents, eventId);
    }
    --liveLdsReadEvents_;
    adjustByteCounts(bytes, byteReadCounts, -1);
  }
  events_.markLdsPublished(eventId);
}

void RaceDetector::retireEvent(EventId eventId) {
  retireLdsIntervals(eventId);
  events_.markRetired(eventId);
}

template <typename Matches>
bool RaceDetector::anyCheckedLdsEvent(WaveId accessor, bool pendingWrites,
                                      MemoryOrderClass currentMemoryOrder, int start, int end,
                                      uint8_t atomicBytes, Matches matches) const {
  const auto conflicts = [&](EventId id) {
    return unorderedWith(id, accessor, currentMemoryOrder, atomicBytes) && matches(id);
  };
  for (EventId eventId : pendingWrites ? ldsWriteEvents : ldsReadEvents) {
    if (conflicts(eventId)) {
      return true;
    }
  }
  for (const WaveRaceState &owner : waveRaceStates) {
    if (owner.getWaveId() == accessor || !owner.barrierPendingMayOverlap(start, end)) {
      continue;
    }
    const uint32_t acquiredEpoch = acquired(accessor, owner.getWaveId());
    const std::vector<EventId> &history = owner.getBarrierPendingEvents();
    for (auto event = history.rbegin();
         event != history.rend() && events_.releaseEpoch(*event) > acquiredEpoch; ++event) {
      if ((pendingWrites ? events_.writesLds(*event) : events_.readsLds(*event)) &&
          conflicts(*event)) {
        return true;
      }
    }
  }
  return false;
}

template <typename Matches>
bool RaceDetector::anyCheckedAttachedRead(WaveId accessor, MemoryOrderClass currentMemoryOrder,
                                          Matches matches) const {
  for (const AttachedLdsRead &source : attachedLdsReads) {
    // Callers apply their own atomic rule to attached reads, such as the
    // exemption for an atomic of a barrier cell's width.
    if (unorderedWith(source.id, accessor, currentMemoryOrder, /*atomicBytes=*/0) &&
        matches(source)) {
      return true;
    }
  }
  return false;
}

void RaceDetector::validateRead(int addr, WaveId wave, int lane, int nBytes,
                                MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const {
  if (addr < 0 || nBytes <= 0 || !validLdsRange(addr, nBytes)) {
    return;
  }
  if (hasPotentialLdsConflict(addr, nBytes, byteWriteCounts, wave, currentMemoryOrder)) {
    reportUnorderedOverlaps(LdsHazard::ReadAfterWrite, addr, wave, lane, nBytes, currentMemoryOrder,
                            atomicBytes);
  }
  if (overlapsContested(addr, addr + nBytes)) {
    reportObservedWrites(addr, wave, lane, nBytes, currentMemoryOrder, atomicBytes);
  }
}

void RaceDetector::validateWrite(int addr, WaveId wave, int lane, int nBytes,
                                 MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const {
  if (addr < 0 || nBytes <= 0 || !validLdsRange(addr, nBytes)) {
    return;
  }
  if (hasPotentialLdsConflict(addr, nBytes, byteReadCounts, wave, currentMemoryOrder)) {
    anyCheckedAttachedRead(wave, currentMemoryOrder, [&](const AttachedLdsRead &source) {
      // An atomic of the cell's width cannot interleave with an arrival.
      if (source.barrierArrive && atomicBytes == kBarrierCellBytes) {
        return false;
      }
      if (const auto byte = source.bytes.firstOverlap(addr, addr + nBytes)) {
        RaceViolation violation(*byte, wave.value, lane, true, LdsHazard::WriteAfterRead,
                                workgroupId, source.id);
        (source.barrierArrive ? violation.conflictsWithBarrierArrive
                              : violation.conflictsWithSrc2Read) = true;
        raceHandler(violation);
      }
      // Report every conflicting event.
      return false;
    });
    reportUnorderedOverlaps(LdsHazard::WriteAfterRead, addr, wave, lane, nBytes, currentMemoryOrder,
                            atomicBytes);
  }
}

void RaceDetector::reportUnorderedOverlaps(LdsHazard hazard, int addr, WaveId wave, int lane,
                                           int nBytes, MemoryOrderClass currentMemoryOrder,
                                           uint8_t atomicBytes) const {
  assert(hazard != LdsHazard::WriteAfterWrite);
  const bool isWrite = hazard == LdsHazard::WriteAfterRead;
  anyCheckedLdsEvent(
      wave, /*pendingWrites=*/!isWrite, currentMemoryOrder, addr, addr + nBytes, atomicBytes,
      [&](EventId eventId) {
        if (const auto byte = events_.ldsIntervals(eventId).firstOverlap(addr, addr + nBytes)) {
          raceHandler({*byte, wave.value, lane, isWrite, hazard, workgroupId, eventId});
        }
        // Report every conflicting event.
        return false;
      });
}

bool RaceDetector::mayConflict(const IntervalSet &accessed, WaveId wave, bool isWrite,
                               MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const {
  if (isWrite) {
    return mayConflictWith(accessed, wave, /*pendingWrites=*/false, currentMemoryOrder,
                           atomicBytes);
  }
  return mayConflictWith(accessed, wave, /*pendingWrites=*/true, currentMemoryOrder, atomicBytes) ||
         std::ranges::any_of(accessed, [&](const Interval &interval) {
           return overlapsContested(interval.start, interval.end);
         });
}

bool RaceDetector::mayConflictWith(const IntervalSet &accessed, WaveId wave, bool pendingWrites,
                                   MemoryOrderClass currentMemoryOrder, uint8_t atomicBytes) const {
  if (pendingWrites ? liveLdsWriteEvents_ == 0
                    : (liveLdsReadEvents_ == 0 && attachedLdsReads.empty())) {
    return false;
  }
  // Fast path: no live event has bytes in any chunk the access touches.
  const std::vector<LdsChunkCounts> &counts = pendingWrites ? byteWriteCounts : byteReadCounts;
  if (!std::ranges::any_of(accessed, [&](const Interval &interval) {
        return hasPotentialLdsConflict(interval.start, interval.end - interval.start, counts, wave,
                                       currentMemoryOrder);
      })) {
    return false;
  }
  // Scan the events once for the whole instruction, by the rules the per-lane
  // checks apply, so a clean access does not repeat the scan for each lane.
  if (!pendingWrites &&
      anyCheckedAttachedRead(wave, currentMemoryOrder, [&](const AttachedLdsRead &source) {
        return !(source.barrierArrive && atomicBytes == kBarrierCellBytes) &&
               std::ranges::any_of(accessed, [&](const Interval &interval) {
                 return source.bytes.overlapsRange(interval.start, interval.end);
               });
      })) {
    return true;
  }
  // The fast path found a chunk with live bytes, so `accessed` is not empty.
  const int start = accessed.begin()->start;
  const int end = (accessed.end() - 1)->end;
  return anyCheckedLdsEvent(wave, pendingWrites, currentMemoryOrder, start, end, atomicBytes,
                            [&](EventId eventId) {
                              const IntervalSet &bytes = events_.ldsIntervals(eventId);
                              return std::ranges::any_of(accessed, [&](const Interval &interval) {
                                return bytes.overlapsRange(interval.start, interval.end);
                              });
                            });
}

bool RaceDetector::hasPotentialLdsConflict(int addr, int nBytes,
                                           const std::vector<LdsChunkCounts> &counts, WaveId wave,
                                           MemoryOrderClass currentMemoryOrder) {
  if (addr < 0 || nBytes <= 0 || nBytes > std::numeric_limits<int>::max() - addr) {
    return false;
  }
  const int limit = static_cast<int>(counts.size());
  const int cStart = addr / kCountGranularity;
  const int cEnd = (addr + nBytes - 1) / kCountGranularity + 1;
  // Every overlapping event contributes to a touched chunk. A matching owner
  // proves that the full scan would skip it by the same-wave LDS ordering rule.
  for (int c = cStart; c < cEnd && c < limit; ++c) {
    if (counts[c].bytes > 0 &&
        (currentMemoryOrder != MemoryOrderClass::LDS || counts[c].orderedWave != wave)) {
      return true;
    }
  }
  return false;
}

void RaceDetector::adjustByteCounts(const IntervalSet &ivs, std::vector<LdsChunkCounts> &counts,
                                    int delta, WaveId orderedWave) {
  const auto adjust = [&](LdsChunkCounts &chunk, int nBytes) {
    if (delta > 0) {
      if (chunk.bytes == 0) {
        chunk.orderedWave = orderedWave;
      } else if (chunk.orderedWave != orderedWave) {
        chunk.orderedWave = WaveId{-1};
      }
    }
    chunk.bytes += static_cast<int64_t>(delta) * nBytes;
  };
  const auto adjustPartial = [&](int c, const Interval &iv) {
    int byteStart = std::max(iv.start, c * kCountGranularity);
    int nBytes = std::min(iv.end - byteStart, kCountGranularity - byteStart % kCountGranularity);
    adjust(counts[c], nBytes);
  };
  for (const auto &iv : ivs) {
    if (iv.start < 0 || iv.end <= iv.start ||
        !validLdsRange(iv.start, static_cast<uint64_t>(iv.end) - iv.start)) {
      continue;
    }
    int cStart = iv.start / kCountGranularity;
    int cEnd = (iv.end - 1) / kCountGranularity + 1;
    if (cEnd > static_cast<int>(counts.size())) {
      counts.resize(cEnd);
    }
    // Chunks wholly inside the interval count all of their bytes; only the
    // first and last chunk can be partial.
    const int fullStart = cStart + (iv.start % kCountGranularity != 0);
    const int fullEnd = std::max(fullStart, iv.end / kCountGranularity);
    for (int c = cStart; c < fullStart; ++c) {
      adjustPartial(c, iv);
    }
    for (int c = fullStart; c < fullEnd; ++c) {
      adjust(counts[c], kCountGranularity);
    }
    for (int c = fullEnd; c < cEnd; ++c) {
      adjustPartial(c, iv);
    }
  }
}

bool RaceDetector::writerOrderedBefore(const LdsWriteRecord &writer, WaveId accessor,
                                       MemoryOrderClass currentMemoryOrder,
                                       uint8_t atomicBytes) const {
  // An event's LDS bytes are published, and the event can be trimmed, only
  // once every live wave has acquired it.
  if (!events_.contains(writer.event) || !events_.hasLiveLdsIntervals(writer.event)) {
    return true;
  }
  return !unorderedWith(writer.event, accessor, currentMemoryOrder, atomicBytes);
}

bool RaceDetector::tracksLdsWrite(EventId event) const {
  return checkLdsWaw_ && events_.contains(event) && events_.writesLds(event) &&
         !events_.ldsIntervals(event).empty();
}

void RaceDetector::recordLdsWrite(EventId event, MemoryOrderClass writeOrder,
                                  std::shared_ptr<const LdsStoredBytes> storedBytes) {
  if (!tracksLdsWrite(event)) {
    return;
  }
  const LdsAccess &access = events_.ldsAccess(event);
  const LdsWriteRecord writer{.event = event,
                              .wave = events_.waveId(event),
                              .instruction = events_.instruction(event),
                              .type = events_.type(event),
                              .readModifyWrite = access.read_modify_write,
                              .alignedAtomicBytes = access.aligned_atomic_bytes,
                              .storedBytes = std::move(storedBytes)};
  for (const Interval &interval : events_.ldsIntervals(event)) {
    splitPossibleWritersAt(interval.start);
    splitPossibleWritersAt(interval.end);
    // Replace the ranges in the interval, then insert them again so that
    // equal neighbors merge.
    std::vector<std::pair<int, PossibleWriters>> updated;
    int at = interval.start;
    auto range = possibleWriters_.lower_bound(interval.start);
    while (range != possibleWriters_.end() && range->first < interval.end) {
      if (at < range->first) {
        updated.emplace_back(at, PossibleWriters{range->first, {writer}});
      }
      PossibleWriters replaced{range->second.end, {writer}};
      for (LdsWriteRecord &earlier : range->second.writers) {
        if (!writerOrderedBefore(earlier, writer.wave, writeOrder, writer.alignedAtomicBytes)) {
          replaced.writers.push_back(std::move(earlier));
        }
      }
      if (range->second.writers.size() >= 2) {
        --contestedRanges_;
      }
      at = replaced.end;
      updated.emplace_back(range->first, std::move(replaced));
      range = possibleWriters_.erase(range);
    }
    if (at < interval.end) {
      updated.emplace_back(at, PossibleWriters{interval.end, {writer}});
    }
    for (auto &[start, replaced] : updated) {
      insertPossibleWriters(start, std::move(replaced));
    }
  }
}

void RaceDetector::splitPossibleWritersAt(int at) {
  auto range = possibleWriters_.upper_bound(at);
  if (range == possibleWriters_.begin()) {
    return;
  }
  --range;
  if (range->first == at || range->second.end <= at) {
    return;
  }
  PossibleWriters right = range->second;
  range->second.end = at;
  if (right.writers.size() >= 2) {
    ++contestedRanges_;
  }
  possibleWriters_.emplace_hint(std::next(range), at, std::move(right));
}

void RaceDetector::insertPossibleWriters(int start, PossibleWriters range) {
  auto next = possibleWriters_.lower_bound(start);
  if (next != possibleWriters_.end() && next->first == range.end &&
      next->second.writers == range.writers) {
    range.end = next->second.end;
    if (next->second.writers.size() >= 2) {
      --contestedRanges_;
    }
    next = possibleWriters_.erase(next);
  }
  if (next != possibleWriters_.begin()) {
    const auto previous = std::prev(next);
    if (previous->second.end == start && previous->second.writers == range.writers) {
      previous->second.end = range.end;
      return;
    }
  }
  if (range.writers.size() >= 2) {
    ++contestedRanges_;
  }
  possibleWriters_.emplace_hint(next, start, std::move(range));
}

std::map<int, RaceDetector::PossibleWriters>::const_iterator
RaceDetector::firstPossibleWritersAfter(int start) const {
  auto range = possibleWriters_.upper_bound(start);
  if (range != possibleWriters_.begin() && std::prev(range)->second.end > start) {
    --range;
  }
  return range;
}

bool RaceDetector::overlapsContested(int start, int end) const {
  if (contestedRanges_ == 0) {
    return false;
  }
  for (auto range = firstPossibleWritersAfter(start);
       range != possibleWriters_.end() && range->first < end; ++range) {
    if (range->second.writers.size() >= 2) {
      return true;
    }
  }
  return false;
}

void RaceDetector::reportObservedWrites(int addr, WaveId wave, int lane, int nBytes,
                                        MemoryOrderClass currentMemoryOrder,
                                        uint8_t atomicBytes) const {
  // Whether every writer stores the same known value at `address`, so that
  // their order cannot change what the read returns there.
  const auto sameStoredByte = [](const std::vector<LdsWriteRecord> &writers, int address) {
    std::optional<uint8_t> value;
    for (const LdsWriteRecord &writer : writers) {
      const std::optional<uint8_t> stored =
          writer.storedBytes ? writer.storedBytes->at(address) : std::nullopt;
      if (!stored || (value && *value != *stored)) {
        return false;
      }
      value = stored;
    }
    return true;
  };
  for (auto range = firstPossibleWritersAfter(addr);
       range != possibleWriters_.end() && range->first < addr + nBytes; ++range) {
    const std::vector<LdsWriteRecord> &writers = range->second.writers;
    if (writers.size() < 2 || !std::ranges::all_of(writers, [&](const LdsWriteRecord &writer) {
          return writerOrderedBefore(writer, wave, currentMemoryOrder, atomicBytes);
        })) {
      continue;
    }
    const int start = std::max(range->first, addr);
    const int end = std::min(range->second.end, addr + nBytes);
    for (int byte = start; byte < end; ++byte) {
      if (sameStoredByte(writers, byte)) {
        continue;
      }
      RaceViolation violation(byte, wave.value, lane, /*isWrite=*/false, LdsHazard::WriteAfterWrite,
                              workgroupId, writers.front().event);
      violation.possibleWriters = writers;
      violation.readAddress = start;
      violation.readBytes = end - start;
      raceHandler(violation);
      // One report per access, at its first byte whose value can differ.
      return;
    }
  }
}

} // namespace rocjitsu::plugins::race_detector
