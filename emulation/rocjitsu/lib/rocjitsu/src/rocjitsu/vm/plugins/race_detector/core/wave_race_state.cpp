// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"
#include "rocjitsu/vm/amdgpu/cu/wait_counters.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/lds_flush.h"
#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {
namespace {
void appendLdsInterval(IntervalSet &intervals, uint32_t address, int bytes,
                       const RaceDetector &detector, int elementBytes = 0) {
  if (bytes <= 0 || elementBytes < 0) {
    return;
  }
  bytes = static_cast<int>(
      detector.ldsBytesInRange(address, bytes, elementBytes ? elementBytes : bytes));
  // Intervals must fit the CU's logical LDS backing and the signed index type.
  // Rejected addresses retain their counter positions.
  if (bytes <= 0 || !detector.validLdsRange(address, bytes) ||
      address > static_cast<uint32_t>(std::numeric_limits<int>::max() - bytes)) {
    return;
  }
  const int start = static_cast<int>(address);
  intervals.append(start, start + bytes);
}
} // namespace

WaveRaceState::WaveRaceState(WaveId waveId, RaceDetector *detector, CounterCapacities capacities)
    : counterCapacities(capacities), waveId(waveId), detector(detector) {}

void WaveRaceState::adjustPendingTokens(amdgpu::MemoryCounterObligation obligation, int delta) {
  const auto c = static_cast<size_t>(obligation.wait_counter_type());
  const auto cls = static_cast<size_t>(obligation.completion_class());
  pendingTokens_[c][cls] += delta;
  assert(pendingTokens_[c][cls] >= 0);
}

int WaveRaceState::pendingTotalForCounter(amdgpu::WaitCounterType waitType) const {
  int total = 0;
  for (size_t c = 0; c < kNumWaitCounters; ++c) {
    if (amdgpu::wait_counter_covers(waitType, static_cast<amdgpu::WaitCounterType>(c))) {
      for (size_t cls = 0; cls < kNumOrderClasses; ++cls) {
        total += pendingTokens_[c][cls];
      }
    }
  }
  return total;
}

int WaveRaceState::pendingClassForCounter(amdgpu::WaitCounterType waitType,
                                          MemoryOrderClass order) const {
  int total = 0;
  const auto cls = static_cast<size_t>(order);
  for (size_t c = 0; c < kNumWaitCounters; ++c) {
    if (amdgpu::wait_counter_covers(waitType, static_cast<amdgpu::WaitCounterType>(c))) {
      total += pendingTokens_[c][cls];
    }
  }
  return total;
}

void WaveRaceState::beginRoutedIssue(const Instruction &inst) {
  routedInstruction = &inst;
  firstRoutedEvent = detector->events().totalAllocated();
  routedChanges.clear();
}

void WaveRaceState::finishRoutedIssue() {
  routedInstruction = nullptr;
  routedChanges.clear();
  for (RoutedLdsWrite &write : routedLdsWrites) {
    detector->recordLdsWrite(write.event, write.writeOrder, std::move(write.storedBytes));
  }
  routedLdsWrites.clear();
}

void WaveRaceState::cancelRoutedIssue(const Instruction &inst) {
  if (routedInstruction != &inst) {
    return;
  }
  routedLdsWrites.clear();
  detector->restoreRoutedChanges(routedChanges,
                                 [&](amdgpu::MemoryCounterObligation obligation, int delta) {
                                   adjustPendingTokens(obligation, -delta);
                                 });
  if (LdsFlushTracker *tracker = detector->ldsFlush()) {
    tracker->cancel(waveId, EventId{firstRoutedEvent});
  }
  while (!waveMemoryEvents.empty() && waveMemoryEvents.back().value >= firstRoutedEvent) {
    const EventId event = waveMemoryEvents.back();
    detector->events().forEachUnsatisfiedObligation(
        event, [&](amdgpu::MemoryCounterObligation obligation, uint8_t following) {
          adjustPendingTokens(obligation, -(obligation.counter_increment() + following));
        });
    detector->retireEvent(event);
    waveMemoryEvents.pop_back();
  }
  std::erase_if(barrierPendingEvents, [&](EventId event) {
    if (event.value < firstRoutedEvent) {
      return false;
    }
    detector->retireEvent(event);
    return true;
  });
  finishRoutedIssue();
}

void WaveRaceState::recordLdsWrite(EventId event, MemoryOrderClass writeOrder,
                                   std::shared_ptr<const LdsStoredBytes> storedBytes) {
  if (!routedInstruction) {
    detector->recordLdsWrite(event, writeOrder, std::move(storedBytes));
  } else if (detector->tracksLdsWrite(event)) {
    routedLdsWrites.push_back({event, writeOrder, std::move(storedBytes)});
  }
}

void WaveRaceState::dispatch(const PendingWaitCount &wait_count) {
  for (const auto &update : wait_count.updates) {
    applyWaitCounter(update.type, update.threshold);
  }
}

void WaveRaceState::registerEvent(InstructionSnapshot instruction, MemoryEventType type) {
  registerEvent(instruction, type, CounterObligations(type), defaultMemoryOrder(type));
}

void WaveRaceState::registerEvent(
    InstructionSnapshot instruction, MemoryEventType type,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder) {
  registerEventWithIntervals(instruction, type, {}, counterObligations, memoryOrder, {});
}

EventId WaveRaceState::registerEventWithIntervals(
    InstructionSnapshot instruction, MemoryEventType type, IntervalSet ldsIntervals,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder, LdsAccess ldsAccess, bool pendingLdsAccess) {
  if (counterCapacities.compact_counter_only_issues && ldsIntervals.empty() && !pendingLdsAccess) {
    // Unordered positions cannot prove any earlier data ready at a partial
    // wait. For an ordered position only an older event in its own FIFO matters.
    for (const auto obligation : counterObligations) {
      if (obligation.completion_class() == MemoryOrderClass::UNORDERED) {
        continue;
      }
      for (auto eventId : waveMemoryEvents | std::views::reverse) {
        if (const auto added = detector->appendCounterOnly(
                eventId, obligation, routedInstruction ? &routedChanges : nullptr)) {
          adjustPendingTokens(obligation, *added);
          break;
        }
      }
    }
    return {};
  }
  auto eventId = detector->allocateEventId(waveId, instruction, type, std::move(ldsIntervals),
                                           counterObligations, memoryOrder, ldsAccess);
  for (const auto obligation : counterObligations) {
    adjustPendingTokens(obligation, obligation.counter_increment());
  }
  waveMemoryEvents.push_back(eventId);
  return eventId;
}

amdgpu::WaitCounterType WaveRaceState::architecturalCounter(amdgpu::WaitCounterType type) const {
  if (!counterCapacities.split_wait_counters) {
    if (amdgpu::wait_counter_covers(amdgpu::WaitCounterType::VMCNT, type)) {
      return amdgpu::WaitCounterType::VMCNT;
    }
    if (amdgpu::wait_counter_covers(amdgpu::WaitCounterType::LGKMCNT, type)) {
      return amdgpu::WaitCounterType::LGKMCNT;
    }
    if (amdgpu::wait_counter_covers(amdgpu::WaitCounterType::VSCNT, type)) {
      return amdgpu::WaitCounterType::VSCNT;
    }
  }
  return type;
}

bool WaveRaceState::hasPendingCounter(amdgpu::WaitCounterType counter) const {
  counter = architecturalCounter(counter);
  return pendingTotalForCounter(counter) > 0;
}

util::Result WaveRaceState::prepareForCounterIncrement(amdgpu::WaitCounterType type,
                                                       uint8_t increment) {
  type = architecturalCounter(type);

  int capacity = counterCapacities.split(type);
  if (capacity == 0) {
    switch (type) {
    case amdgpu::WaitCounterType::VMCNT:
      capacity = counterCapacities.vmcnt;
      break;
    case amdgpu::WaitCounterType::LGKMCNT:
      capacity = counterCapacities.lgkmcnt;
      break;
    case amdgpu::WaitCounterType::EXPCNT:
    case amdgpu::WaitCounterType::VSCNT:
    case amdgpu::WaitCounterType::LOADCNT:
    case amdgpu::WaitCounterType::STORECNT:
    case amdgpu::WaitCounterType::DSCNT:
    case amdgpu::WaitCounterType::KMCNT:
    case amdgpu::WaitCounterType::TENSORCNT:
    case amdgpu::WaitCounterType::BVHCNT:
    case amdgpu::WaitCounterType::SAMPLECNT:
    case amdgpu::WaitCounterType::ASYNCCNT:
      // No capacity is modeled for this counter on this target.
      return util::Result::success();
    default:
      assert(false && "invalid wait counter type");
      return util::Result::success();
    }
  }
  // Decoded metadata names only the counters its target has: the combined
  // VMCNT and LGKMCNT before GFX12, and the split counters on gfx1250. A
  // combined counter without a capacity therefore means the metadata does not
  // match the target, which is reported rather than silently left unmodeled.
  if (capacity <= 0 || increment == 0 || increment > capacity) {
    return util::Result::failure();
  }

  // With one event per issue, each event holds at most MAX_COUNTER_INCREMENT tokens.
  // GFX10 can fold additional counter-only issues into a preceding event.
  if (!counterCapacities.compact_counter_only_issues &&
      waveMemoryEvents.size() * amdgpu::MemoryCounterObligation::MAX_COUNTER_INCREMENT +
              increment <=
          static_cast<size_t>(capacity)) {
    return util::Result::success();
  }

  const int pending_tokens = pendingTotalForCounter(type);
  if (pending_tokens + increment <= capacity) {
    return util::Result::success();
  }

  // An instruction cannot issue if adding its counter token would overflow the
  // finite counter. Once participation is known, admission establishes the
  // same upper bound as an implicit partial wait.
  applyCounterConstraint(type, capacity - increment, /*includeUnordered=*/false);
  return util::Result::success();
}

util::Result WaveRaceState::prepareForMemoryIssue(const amdgpu::MemoryIssueInfo &info) {
  // Counters without a modeled capacity, such as STORECNT before GFX12, apply
  // no backpressure; prepareForCounterIncrement() returns early for them.
  for (const auto obligation : info.counter_obligations()) {
    if (prepareForCounterIncrement(obligation.wait_counter_type(), obligation.counter_increment())
            .failed()) {
      return util::Result::failure();
    }
  }
  return util::Result::success();
}

void WaveRaceState::registerLdsEvent(InstructionSnapshot instruction, MemoryEventType type,
                                     uint64_t execMask, int waveSize,
                                     std::span<const uint32_t> laneBaseAddresses,
                                     int bytesPerLane) {
  registerLdsEvent(instruction, type, execMask, waveSize, laneBaseAddresses, bytesPerLane,
                   CounterObligations(type), defaultMemoryOrder(type));
}

EventId WaveRaceState::registerLdsEvent(
    InstructionSnapshot instruction, MemoryEventType type, uint64_t execMask, int waveSize,
    std::span<const uint32_t> laneBaseAddresses, int bytesPerLane,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder, uint64_t ldsLaneMask, int elementBytes, LdsAccess ldsAccess) {
  IntervalSet intervals;
  forEachActiveLane(execMask & ldsLaneMask, waveSize, [&](int lane) {
    appendLdsInterval(intervals, laneBaseAddresses[lane], bytesPerLane, *detector, elementBytes);
  });
  intervals.finalize();
  return registerEventWithIntervals(instruction, type, std::move(intervals), counterObligations,
                                    memoryOrder, ldsAccess);
}

EventId WaveRaceState::registerLdsEvent(
    InstructionSnapshot instruction, MemoryEventType type, uint64_t execMask, int waveSize,
    std::span<const uint32_t> firstLaneBaseAddresses,
    std::span<const uint32_t> secondLaneBaseAddresses, int bytesPerLane,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder, int elementBytes, LdsAccess ldsAccess) {
  IntervalSet intervals;
  forEachActiveLane(execMask, waveSize, [&](int lane) {
    for (const auto addresses : {firstLaneBaseAddresses, secondLaneBaseAddresses}) {
      appendLdsInterval(intervals, addresses[lane], bytesPerLane, *detector, elementBytes);
    }
  });
  intervals.finalize();
  return registerEventWithIntervals(instruction, type, std::move(intervals), counterObligations,
                                    memoryOrder, ldsAccess);
}

EventId WaveRaceState::registerLdsRangeEvent(
    InstructionSnapshot instruction, MemoryEventType type, std::span<const LdsByteRange> ranges,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder) {
  IntervalSet intervals;
  for (const auto &range : ranges) {
    appendLdsInterval(intervals, range.address, static_cast<int>(range.bytes), *detector,
                      /*elementBytes=*/1);
  }
  intervals.finalize();
  return registerEventWithIntervals(instruction, type, std::move(intervals), counterObligations,
                                    memoryOrder);
}

template <typename Pred>
void WaveRaceState::satisfyOldestCounterObligations(int count, amdgpu::WaitCounterType waitCounter,
                                                    Pred matches) {
  if (count <= 0) {
    return;
  }

  int satisfied = 0;
  size_t write = 0;
  for (size_t read = 0; read < waveMemoryEvents.size(); ++read) {
    const EventId eventId = waveMemoryEvents[read];
    bool eventComplete = false;
    if (matches(eventId) && satisfied < count) {
      const auto &events = detector->events();
      const bool ldsWasComplete = events.ldsAccessComplete(eventId);
      satisfied += events.pendingCounterIncrement(eventId, waitCounter);
      eventComplete = detector->satisfyEventWaitCounter(
          eventId, waitCounter, [&](amdgpu::MemoryCounterObligation obligation, uint8_t following) {
            adjustPendingTokens(obligation, -(obligation.counter_increment() + following));
          });
      if (eventComplete) {
        detector->markEventWaveComplete(eventId);
        if (events.status(eventId) == EventStatus::WAVE_COMPLETE) {
          // An event whose LDS access completed earlier is already queued for a
          // barrier while its LDS bytes are live, and leaves that queue only
          // when a barrier retires it.
          if (ldsWasComplete ? !events.hasLiveLdsIntervals(eventId)
                             : detector->isOnlyLiveWave(waveId)) {
            detector->retireEvent(eventId);
          } else if (!ldsWasComplete) {
            queueForBarrier(eventId);
          }
        }
      } else if (!ldsWasComplete && events.ldsAccessComplete(eventId) &&
                 events.hasLiveLdsIntervals(eventId)) {
        // The LDS acknowledgment can precede the destination VGPR writeback.
        if (detector->isOnlyLiveWave(waveId)) {
          detector->retireLdsIntervals(eventId);
        } else {
          queueForBarrier(eventId);
        }
      }
    }
    if (!eventComplete) {
      waveMemoryEvents[write++] = eventId;
    }
  }
  waveMemoryEvents.resize(write);
}

void WaveRaceState::applyCounterConstraint(amdgpu::WaitCounterType type, int maximumRemaining,
                                           bool includeUnordered) {
  if (includeUnordered) {
    const int total = pendingTotalForCounter(type);
    if (total > 0) {
      auto targetsCounter = [&](EventId eventId) {
        return detector->events().hasPendingWaitCounter(eventId, type);
      };
      satisfyOldestCounterObligations(total, type, targetsCounter);
    }
    return;
  }

  // A nonzero bound cannot select an unordered event. For each independently
  // ordered class, however, at most `maximumRemaining` members of that class
  // can still be pending after the counter constraint is satisfied.
  constexpr std::array orders{MemoryOrderClass::VMEM,        MemoryOrderClass::LDS,
                              MemoryOrderClass::GDS,         MemoryOrderClass::ASYNC_LOAD,
                              MemoryOrderClass::ASYNC_STORE, MemoryOrderClass::TENSOR};
  for (const MemoryOrderClass order : orders) {
    const int need = pendingClassForCounter(type, order) - maximumRemaining;
    if (need <= 0) {
      continue;
    }
    auto belongsToOrder = [&](EventId eventId) {
      return detector->events().pendingCompletionClass(eventId, type) == order;
    };
    satisfyOldestCounterObligations(need, type, belongsToOrder);
  }
}

int WaveRaceState::doNotWaitValue(amdgpu::WaitCounterType type) const {
  switch (type) {
  case amdgpu::WaitCounterType::VMCNT:
    return counterCapacities.vmcnt;
  case amdgpu::WaitCounterType::LGKMCNT:
    return counterCapacities.lgkmcnt;
  case amdgpu::WaitCounterType::EXPCNT:
    return amdgpu::WaitCounters::EXPCNT_MAX;
  case amdgpu::WaitCounterType::VSCNT:
    return amdgpu::WaitCounters::VSCNT_MAX;
  case amdgpu::WaitCounterType::LOADCNT:
    return amdgpu::WaitCounters::VMCNT_MAX;
  case amdgpu::WaitCounterType::STORECNT:
    return amdgpu::WaitCounters::VSCNT_MAX;
  case amdgpu::WaitCounterType::DSCNT:
    return amdgpu::WaitCounters::DSCNT_MAX;
  case amdgpu::WaitCounterType::KMCNT:
    return amdgpu::WaitCounters::KMCNT_MAX;
  case amdgpu::WaitCounterType::TENSORCNT:
    return amdgpu::WaitCounters::TENSORCNT_MAX;
  case amdgpu::WaitCounterType::ASYNCCNT:
    return amdgpu::WaitCounters::ASYNCCNT_MAX;
  case amdgpu::WaitCounterType::BVHCNT:
    return amdgpu::WaitCounters::BVHCNT_MAX;
  case amdgpu::WaitCounterType::SAMPLECNT:
    return amdgpu::WaitCounters::SAMPLECNT_MAX;
  }
  assert(false && "invalid wait counter type");
  return -1;
}

void WaveRaceState::applyWaitCounter(amdgpu::WaitCounterType type, int threshold) {
  if (threshold < 0 || threshold == doNotWaitValue(type)) {
    return;
  }

  if (threshold == 0) {
    applyCounterConstraint(type, 0, /*includeUnordered=*/true);
    return;
  }

  applyCounterConstraint(type, threshold, /*includeUnordered=*/false);
}

void WaveRaceState::recordLdsOperandRead(InstructionSnapshot instruction, uint32_t address,
                                         uint32_t bytes, uint32_t lane) {
  if (!detector->validLdsRange(address, bytes)) {
    return;
  }
  // Each actual read can conflict with a newer write, even when these bytes
  // are already represented in the wave's completed read history.
  detector->validateRead(address, waveId, lane, bytes, MemoryOrderClass::UNORDERED);
  // The read is recorded only so that other waves can race with it.
  if (detector->isOnlyLiveWave(waveId)) {
    return;
  }
  auto &covered = directLdsReadWidths[address];
  if (bytes <= covered) {
    return;
  }
  // Preserve the first instruction to consume each byte. Only a wider read
  // adds to this DWORD's barrier history, without creating a counter token.
  IntervalSet intervals;
  intervals.append(address + covered, address + bytes);
  auto event = detector->allocateEventId(
      waveId, instruction, MemoryEventType::LDS_OPERAND_READ, std::move(intervals),
      std::span<const amdgpu::MemoryCounterObligation>{}, MemoryOrderClass::UNORDERED);
  queueForBarrier(event);
  covered = bytes;
}

void WaveRaceState::handOffPending(BarrierCellArrival kind, uint32_t epoch) {
  const EventRegistry &events = detector->events();
  for (const EventId eventId : waveMemoryEvents) {
    // An access that has completed is released on the wave's epoch instead. A
    // transfer that touches no LDS bytes still carries its arrival's cell.
    if (events.handoffKind(eventId) ||
        (!events.hasLiveLdsIntervals(eventId) && !events.hasLdsSourceReads(eventId)) ||
        events.ldsAccessComplete(eventId)) {
      continue;
    }
    const MemoryOrderClass order = events.ldsOrder(eventId);
    bool ordered = false;
    switch (kind) {
    case BarrierCellArrival::Ds:
      ordered = order == MemoryOrderClass::LDS;
      break;
    case BarrierCellArrival::Async:
      ordered =
          order == MemoryOrderClass::ASYNC_LOAD &&
          (events.type(eventId) == MemoryEventType::GLOBAL_TO_LDS || events.barrierArrive(eventId));
      break;
    case BarrierCellArrival::Tensor:
      ordered = order == MemoryOrderClass::TENSOR;
      break;
    }
    if (ordered) {
      detector->markEventHandedOff(eventId, kind, epoch);
    }
  }
}

void WaveRaceState::queueForBarrier(EventId eventId) {
  detector->stampReleaseEpoch(eventId);
  if (barrierPendingEvents.empty()) {
    barrierPendingBounds = {std::numeric_limits<int>::max(), 0};
  }
  const IntervalSet &intervals = detector->events().ldsIntervals(eventId);
  if (!intervals.empty()) {
    barrierPendingBounds.start = std::min(barrierPendingBounds.start, intervals.begin()->start);
    barrierPendingBounds.end = std::max(barrierPendingBounds.end, (intervals.end() - 1)->end);
  }
  barrierPendingEvents.push_back(eventId);
}

void WaveRaceState::retireReleasedThrough(uint32_t epoch) {
  size_t retired = 0;
  bool retiredOperandRead = false;
  while (retired < barrierPendingEvents.size() &&
         detector->events().releaseEpoch(barrierPendingEvents[retired]) <= epoch) {
    const EventId eventId = barrierPendingEvents[retired++];
    retiredOperandRead |= detector->events().type(eventId) == MemoryEventType::LDS_OPERAND_READ;
    // An event whose LDS access completed before the event did only has its
    // LDS bytes published; it retires when it completes.
    if (detector->events().status(eventId) == EventStatus::WAVE_COMPLETE) {
      detector->retireEvent(eventId);
    } else {
      detector->retireLdsIntervals(eventId);
    }
  }
  barrierPendingEvents.erase(barrierPendingEvents.begin(),
                             barrierPendingEvents.begin() + static_cast<std::ptrdiff_t>(retired));
  // A DWORD recorded as read must have a live operand-read event, or a later
  // read of it would go unrecorded. Forget every recorded width once any of
  // those events retires; a still-live DWORD only gains a redundant event.
  if (retiredOperandRead) {
    directLdsReadWidths.clear();
  }
}

} // namespace rocjitsu::plugins::race_detector
