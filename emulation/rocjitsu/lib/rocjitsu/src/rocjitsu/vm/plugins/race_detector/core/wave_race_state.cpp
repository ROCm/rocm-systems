// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"
#include "rocjitsu/vm/amdgpu/wait_counters.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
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
  // Rejected addresses retain their event's register/counter dependencies.
  if (bytes <= 0 || !detector.validLdsRange(address, bytes) ||
      address > static_cast<uint32_t>(std::numeric_limits<int>::max() - bytes)) {
    return;
  }
  const int start = static_cast<int>(address);
  intervals.append(start, start + bytes);
}
} // namespace

WaveRaceState::WaveRaceState(int vgprCount, int sgprCount, WaveId waveId, RaceDetector *detector,
                             CounterCapacities counterCapacities)
    : counterCapacities(counterCapacities), waveId(waveId), detector(detector) {
  vgprMemoryEvents.resize(vgprCount);
  sgprMemoryEvents.resize(sgprCount);
  ttmpMemoryEvents.resize(REGISTER_SET_MAX_TTMPS);
}

void WaveRaceState::beginRoutedIssue(const Instruction &inst) {
  routedInstruction = &inst;
  priorGdsLocks.reset();
  firstRoutedEvent = detector->events().totalAllocated();
  routedChanges.clear();
}

void WaveRaceState::finishRoutedIssue() {
  routedInstruction = nullptr;
  routedChanges.clear();
}

void WaveRaceState::cancelRoutedIssue(const Instruction &inst) {
  if (routedInstruction != &inst) {
    return;
  }
  detector->restoreRoutedChanges(routedChanges);
  while (!waveMemoryEvents.empty() && waveMemoryEvents.back().value >= firstRoutedEvent) {
    const EventId event = waveMemoryEvents.back();
    retireEventRegisters(event);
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
  if (priorGdsLocks && gdsVgprLocks.size() > *priorGdsLocks) {
    gdsVgprLocks.erase(gdsVgprLocks.begin() + *priorGdsLocks, gdsVgprLocks.end());
  }
  if (priorGdsLocks && !hadGdsExecLock) {
    gdsExecLock.reset();
  }
  finishRoutedIssue();
}

void WaveRaceState::lockGdsVgpr(InstructionSnapshot instruction, int reg, uint64_t lanes) {
  lanes = vgprLanes(reg, lanes);
  for (const auto &lock : gdsVgprLocks) {
    if (lock.reg == reg) {
      lanes &= ~lock.lanes;
    }
  }
  if (lanes) {
    gdsVgprLocks.push_back({reg, lanes, instruction});
  }
}

void WaveRaceState::lockGdsExec(InstructionSnapshot instruction) {
  if (routedInstruction) {
    priorGdsLocks = gdsVgprLocks.size();
    hadGdsExecLock = gdsExecLock.has_value();
  }
  if (!gdsExecLock) {
    gdsExecLock = instruction;
  }
}

void WaveRaceState::reportGdsSourceWrite(RaceViolation::Space space, int reg, int lane,
                                         const InstructionSnapshot &source) const {
  RaceViolation violation(space, reg, waveId.value, lane, true, detector->getWorkgroupId(), {});
  violation.sourceInstruction = source;
  detector->getRaceHandler()(std::move(violation));
}

void WaveRaceState::checkGdsExecWrite() const {
  if (gdsExecLock) {
    reportGdsSourceWrite(RaceViolation::Space::EXEC, 0, -1, *gdsExecLock);
  }
}

void WaveRaceState::checkGdsVgprWrite(int reg, uint64_t lanes) const {
  for (const auto &lock : gdsVgprLocks) {
    if (lock.reg == reg && (lock.lanes & lanes)) {
      reportGdsSourceWrite(RaceViolation::Space::VGPR, reg, std::countr_zero(lock.lanes & lanes),
                           lock.instruction);
      return;
    }
  }
}

void WaveRaceState::dispatch(const PendingWaitCount &wait_count) {
  for (const auto &update : wait_count.updates) {
    applyWaitCounter(update.type, update.threshold);
  }
}

void WaveRaceState::registerEvent(InstructionSnapshot instruction, MemoryEventType type,
                                  std::vector<uint32_t> regIds, uint64_t execMask,
                                  uint8_t byteMask) {
  registerEvent(instruction, type, std::move(regIds), execMask, byteMask, CounterObligations(type),
                defaultMemoryOrder(type));
}

void WaveRaceState::registerEvent(
    InstructionSnapshot instruction, MemoryEventType type, std::vector<uint32_t> regIds,
    uint64_t execMask, uint8_t byteMask,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations, VgprWriteOrder writeOrder,
    uint8_t lastRegisterByteMask, ConditionalVgprWrite feedback) {
  registerEventWithIntervals(instruction, type, std::move(regIds), execMask, byteMask, {},
                             counterObligations, writeOrder, lastRegisterByteMask, {}, feedback);
}

void WaveRaceState::registerScalarLoad(
    InstructionSnapshot instruction, RegisterRef destination, uint64_t execMask,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder) {
  const size_t limit = destination.cls == RegClass::SGPR   ? sgprMemoryEvents.size()
                       : destination.cls == RegClass::TTMP ? ttmpMemoryEvents.size()
                                                           : 0;
  if (destination.width == 0) {
    return;
  }
  if (limit == 0) {
    registerEvent(instruction, MemoryEventType::GLOBAL_TO_SGPR, {}, execMask, 0xF,
                  counterObligations, memoryOrder);
    return;
  }
  if (destination.index >= limit || destination.width > limit - destination.index) {
    return;
  }

  checkScalarWrite(destination);

  std::vector<uint32_t> registers(destination.width);
  for (uint32_t i = 0; i < destination.width; ++i) {
    registers[i] = destination.index + i;
  }
  registerEvent(instruction,
                destination.cls == RegClass::SGPR ? MemoryEventType::GLOBAL_TO_SGPR
                                                  : MemoryEventType::GLOBAL_TO_TTMP,
                std::move(registers), execMask, 0xF, counterObligations, memoryOrder);
}

EventId WaveRaceState::registerEventWithIntervals(
    InstructionSnapshot instruction, MemoryEventType type, std::vector<uint32_t> regIds,
    uint64_t execMask, uint8_t byteMask, IntervalSet ldsIntervals,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations, VgprWriteOrder writeOrder,
    uint8_t lastRegisterByteMask, LdsAccess ldsAccess, ConditionalVgprWrite feedback,
    bool pendingLdsAccess) {
  bool toSgpr = isToSgpr(type);
  bool toTtmp = isToTtmp(type);
  if (counterCapacities.compact_counter_only_issues && regIds.empty() && ldsIntervals.empty() &&
      !pendingLdsAccess) {
    // Unordered positions cannot prove any earlier data ready at a partial
    // wait. For an ordered position only an older event in its own FIFO matters.
    for (const auto obligation : counterObligations) {
      if (obligation.completion_class() == MemoryOrderClass::UNORDERED) {
        continue;
      }
      for (auto eventId : waveMemoryEvents | std::views::reverse) {
        if (detector->appendCounterOnly(eventId, obligation,
                                        routedInstruction ? &routedChanges : nullptr)) {
          break;
        }
      }
    }
    return {};
  }
  const size_t register_limit = toSgpr   ? sgprMemoryEvents.size()
                                : toTtmp ? ttmpMemoryEvents.size()
                                         : vgprMemoryEvents.size();
  if (std::ranges::any_of(regIds,
                          [register_limit](uint32_t reg) { return reg >= register_limit; })) {
    return {};
  }
  auto eventId = detector->allocateEventId(waveId, instruction, type, std::move(regIds), execMask,
                                           byteMask, std::move(ldsIntervals), counterObligations,
                                           writeOrder, lastRegisterByteMask, ldsAccess);
  if (feedback.lanes) {
    detector->setConditionalVgprWrite(eventId, feedback);
  }
  for (uint32_t reg : detector->events().registers(eventId)) {
    if (toSgpr) {
      sgprMemoryEvents[reg].push_back(eventId);
    } else if (toTtmp) {
      ttmpMemoryEvents[reg].push_back(eventId);
    } else {
      if (isToVgpr(type) &&
          (writeOrder == MemoryOrderClass::LDS || writeOrder == MemoryOrderClass::VMEM)) {
        const auto &events = detector->events();
        for (const auto prior : vgprMemoryEvents[reg]) {
          detector->supersedeFlatResult(prior, writeOrder, reg, events.registerLanes(eventId, reg),
                                        events.registerByteMask(eventId, reg),
                                        routedInstruction ? &routedChanges : nullptr);
        }
      }
      vgprMemoryEvents[reg].push_back(eventId);
    }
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
  return std::ranges::any_of(waveMemoryEvents, [&](EventId event) {
    return detector->events().hasPendingWaitCounter(event, counter);
  });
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

  int pending_tokens = 0;
  for (const EventId event_id : waveMemoryEvents) {
    pending_tokens += detector->events().pendingCounterIncrement(event_id, type);
  }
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
                                     std::vector<uint32_t> registers, uint64_t execMask,
                                     int waveSize, std::span<const uint32_t> laneBaseAddresses,
                                     int bytesPerLane, uint8_t byteMask) {
  registerLdsEvent(instruction, type, std::move(registers), execMask, waveSize, laneBaseAddresses,
                   bytesPerLane, byteMask, CounterObligations(type), defaultMemoryOrder(type));
}

EventId WaveRaceState::registerLdsEvent(
    InstructionSnapshot instruction, MemoryEventType type, std::vector<uint32_t> registers,
    uint64_t execMask, int waveSize, std::span<const uint32_t> laneBaseAddresses, int bytesPerLane,
    uint8_t byteMask, std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    VgprWriteOrder writeOrder, uint64_t ldsLaneMask, int elementBytes, LdsAccess ldsAccess) {
  IntervalSet intervals;
  forEachActiveLane(execMask & ldsLaneMask, waveSize, [&](int lane) {
    appendLdsInterval(intervals, laneBaseAddresses[lane], bytesPerLane, *detector, elementBytes);
  });
  intervals.finalize();
  return registerEventWithIntervals(instruction, type, std::move(registers), execMask, byteMask,
                                    std::move(intervals), counterObligations, writeOrder, 0,
                                    ldsAccess);
}

EventId WaveRaceState::registerLdsEvent(
    InstructionSnapshot instruction, MemoryEventType type, std::vector<uint32_t> registers,
    uint64_t execMask, int waveSize, std::span<const uint32_t> firstLaneBaseAddresses,
    std::span<const uint32_t> secondLaneBaseAddresses, int bytesPerLane, uint8_t byteMask,
    std::span<const amdgpu::MemoryCounterObligation> counterObligations,
    MemoryOrderClass memoryOrder, int elementBytes, LdsAccess ldsAccess) {
  IntervalSet intervals;
  forEachActiveLane(execMask, waveSize, [&](int lane) {
    for (const auto addresses : {firstLaneBaseAddresses, secondLaneBaseAddresses}) {
      appendLdsInterval(intervals, addresses[lane], bytesPerLane, *detector, elementBytes);
    }
  });
  intervals.finalize();
  return registerEventWithIntervals(instruction, type, std::move(registers), execMask, byteMask,
                                    std::move(intervals), counterObligations, memoryOrder, 0,
                                    ldsAccess);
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
  return registerEventWithIntervals(instruction, type, {}, 0, 0xF, std::move(intervals),
                                    counterObligations, memoryOrder);
}

void WaveRaceState::retireEventRegisters(EventId eventId) {
  auto eventType = detector->events().type(eventId);
  bool toSgpr = isToSgpr(eventType);
  bool toTtmp = isToTtmp(eventType);
  for (uint32_t regId : detector->events().registers(eventId)) {
    if (toSgpr) {
      removeFromUnorderedList(sgprMemoryEvents[regId], eventId);
    } else if (toTtmp) {
      removeFromUnorderedList(ttmpMemoryEvents[regId], eventId);
    } else {
      removeFromUnorderedList(getVgprMemoryEvents(regId), eventId);
    }
  }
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
      eventComplete = detector->satisfyEventWaitCounter(eventId, waitCounter);
      if (eventComplete) {
        retireEventRegisters(eventId);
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
  auto targetsCounter = [&](EventId eventId) {
    return detector->events().hasPendingWaitCounter(eventId, type);
  };
  auto pending_tokens = [&](auto matches) {
    int total = 0;
    for (const EventId event_id : waveMemoryEvents) {
      if (matches(event_id)) {
        total += detector->events().pendingCounterIncrement(event_id, type);
      }
    }
    return total;
  };
  if (includeUnordered) {
    satisfyOldestCounterObligations(pending_tokens(targetsCounter), type, targetsCounter);
    return;
  }

  // A nonzero bound cannot select an unordered event. For each independently
  // ordered class, however, at most `maximumRemaining` members of that class
  // can still be pending after the counter constraint is satisfied.
  for (MemoryOrderClass order :
       {MemoryOrderClass::VMEM, MemoryOrderClass::LDS, MemoryOrderClass::GDS,
        MemoryOrderClass::ASYNC_LOAD, MemoryOrderClass::ASYNC_STORE, MemoryOrderClass::TENSOR}) {
    auto belongsToOrder = [&](EventId eventId) {
      return detector->events().pendingCompletionClass(eventId, type) == order;
    };
    const int pending = pending_tokens(belongsToOrder);
    satisfyOldestCounterObligations(pending - maximumRemaining, type, belongsToOrder);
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
    if (type == amdgpu::WaitCounterType::EXPCNT) {
      gdsVgprLocks.clear();
      gdsExecLock.reset();
    }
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
      waveId, instruction, MemoryEventType::LDS_OPERAND_READ, {}, 0, 0, std::move(intervals),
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

void WaveRaceState::noteLdsAccessesInFlight(const InstructionSnapshot &barrier, uint32_t epoch) {
  const EventRegistry &events = detector->events();
  // Resolved at the first access in flight, once for the signal.
  std::optional<uint16_t> index;
  for (const EventId eventId : waveMemoryEvents) {
    // An event with no LDS bytes has nothing a barrier could order, and one
    // whose LDS access has completed is released by this signal.
    if ((!events.hasLiveLdsIntervals(eventId) && !events.hasLdsSourceReads(eventId)) ||
        events.ldsAccessComplete(eventId)) {
      continue;
    }
    if (!index) {
      index = detector->barrierIndex(barrier);
    }
    detector->markBarrierCrossedInFlight(eventId, *index, epoch);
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

void WaveRaceState::checkVgprReadLanes(int reg, uint64_t laneMask, uint8_t byteMask) const {
  if (laneMask == 0) {
    return;
  }
  for (EventId eid : vgprMemoryEvents[reg]) {
    uint64_t conflictMask =
        laneMask & vgprLanes(reg, detector->events().registerLanes(eid, reg, byteMask));
    if (isToVgpr(detector->events().type(eid)) &&
        (detector->events().registerByteMask(eid, reg) & byteMask) != 0 && conflictMask != 0) {
      int lane = std::countr_zero(conflictMask);
      detector->getRaceHandler()({RaceViolation::Space::VGPR, reg, waveId.value, lane, false,
                                  detector->getWorkgroupId(), eid});
    }
  }
}

void WaveRaceState::checkVgprWriteLanes(int reg, uint64_t laneMask, uint8_t byteMask) const {
  checkVgprWrite(reg, laneMask, byteMask, MemoryOrderClass::UNORDERED);
}

void WaveRaceState::checkVgprWrite(int reg, uint64_t execMask, uint8_t byteMask,
                                   VgprWriteOrder writeOrder) const {
  if (!execMask) {
    return;
  }
  if (byteMask) {
    checkGdsVgprWrite(reg, execMask);
  }
  for (EventId eventId : vgprMemoryEvents[reg]) {
    const MemoryEventType pendingType = detector->events().type(eventId);
    // Same-class writeback can resolve a pending destination WAW. An export
    // still owns its source bytes until its independent EXPCNT event retires.
    const bool lockedSource = pendingType == MemoryEventType::GDS_ORDERED_COUNT_SOURCE;
    if ((!lockedSource && !isToVgpr(pendingType)) ||
        (detector->events().registerByteMask(eventId, reg) & byteMask) == 0) {
      continue;
    }

    uint64_t overlappingLanes =
        vgprLanes(reg, detector->events().registerLanes(eventId, reg, byteMask)) & execMask;
    if (!lockedSource) {
      overlappingLanes =
          detector->events().conflictingWriteLanes(eventId, writeOrder, overlappingLanes);
    }
    if (overlappingLanes == 0) {
      continue;
    }

    const int lane = static_cast<int>(std::countr_zero(overlappingLanes));
    detector->getRaceHandler()({RaceViolation::Space::VGPR, reg, waveId.value, lane, true,
                                detector->getWorkgroupId(), eventId});
  }
}

void WaveRaceState::checkScalarAccess(RegisterRef ref, bool isWrite) const {
  const std::vector<std::vector<EventId>> *events = nullptr;
  RaceViolation::Space space;
  MemoryEventType type;
  if (ref.cls == RegClass::SGPR) {
    events = &sgprMemoryEvents;
    space = RaceViolation::Space::SGPR;
    type = MemoryEventType::GLOBAL_TO_SGPR;
  } else if (ref.cls == RegClass::TTMP) {
    events = &ttmpMemoryEvents;
    space = RaceViolation::Space::TTMP;
    type = MemoryEventType::GLOBAL_TO_TTMP;
  } else {
    return;
  }

  if (ref.width == 0 || ref.index >= events->size() || ref.width > events->size() - ref.index) {
    return;
  }
  std::vector<EventId> reportedEvents;
  for (uint32_t offset = 0; offset < ref.width; ++offset) {
    const uint32_t index = ref.index + offset;
    for (EventId eid : (*events)[index]) {
      if (detector->events().type(eid) != type ||
          std::ranges::find(reportedEvents, eid) != reportedEvents.end()) {
        continue;
      }
      reportedEvents.push_back(eid);
      detector->getRaceHandler()({space, static_cast<int>(index), waveId.value, -1, isWrite,
                                  detector->getWorkgroupId(), eid});
    }
  }
}

void WaveRaceState::checkScalarRead(RegisterRef ref) const {
  checkScalarAccess(ref, /*isWrite=*/false);
}

void WaveRaceState::checkScalarWrite(RegisterRef ref) const {
  checkScalarAccess(ref, /*isWrite=*/true);
}

} // namespace rocjitsu::plugins::race_detector
