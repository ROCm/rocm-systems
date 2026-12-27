// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "race_test_instruction.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <span>
#include <vector>

using namespace rocjitsu::plugins::race_detector;

TEST(RaceDetector, EventRegistry_TrimmedWaveLocalEventsAreNotBarrierQueued) {
  // This test protects the boundary between two event lifetimes:
  //
  //   * Wave-local events, such as GLOBAL_TO_VGPR, only matter to the wave
  //     that issued them. After s_waitcnt says the load is complete, the race
  //     detector no longer needs to keep the event for a later workgroup
  //     barrier. EventRegistry can discard these RETIRED events.
  //
  //   * LDS events can matter to other waves in the same workgroup. After
  //     s_waitcnt, they must remain live until s_barrier proves every wave has
  //     reached the same synchronization point.
  //
  // The bug this test catches was that all WAVE_COMPLETE events were queued
  // for later barrier retirement, including wave-local GLOBAL_TO_VGPR events.
  // Once EventRegistry trimmed those wave-local events, the barrier queue still
  // held stale EventIds. A later barrier flush could then try to retire an
  // already-trimmed id, causing heap corruption and potentially corrupting LDS
  // race bookkeeping.
  int N = EventRegistry::kTrimAttemptInterval;
  RaceDetector detector(/*nWaves=*/
                        1, Dim3d(0), [](RaceViolation) {},
                        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4),
                        /*ldsSizeBytes=*/64 * 1024);
  auto &wave = detector.getWaveRaceState(0);

  // Allocate enough wave-local loads to trigger EventRegistry trimming. Each
  // load is immediately completed with vmcnt(0), so none should be waiting for
  // a workgroup barrier.
  for (int i = 0; i < N; ++i) {
    wave.registerEvent(testInstruction(/*pc=*/static_cast<uint64_t>(i)),
                       MemoryEventType::GLOBAL_TO_VGPR);
    PendingWaitCount wait;
    wait.add(rocjitsu::amdgpu::WaitCounterType::VMCNT, 0);
    wave.dispatch(wait);
  }

  EXPECT_GT(detector.events().trimmedCount(), 0);
  // If wave-local events were incorrectly queued for barrier retirement, this
  // would be non-empty. Flushing it after trimming would then touch stale ids.
  EXPECT_TRUE(wave.getBarrierPendingEvents().empty());
  wave.retireReleasedThrough(std::numeric_limits<uint32_t>::max());
}

TEST(RaceDetector, EventRegistry_LdsEventsWithoutBytesAreTrimmedOnceComplete) {
  // An LDS event can touch no LDS bytes: an async copy with no active lanes, or
  // a tensor transfer that moves no data. It still holds a counter slot, but no
  // other wave can race with it, so it retires when its wait completes, like a
  // wave-local event, and must not be queued for barrier retirement. The
  // workgroup has two waves, so the single-wave rule that retires completed LDS
  // events at once does not apply.
  int N = EventRegistry::kTrimAttemptInterval;
  RaceDetector detector(/*nWaves=*/
                        2, Dim3d(0), [](RaceViolation) {},
                        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5),
                        /*ldsSizeBytes=*/64 * 1024);
  auto &wave = detector.getWaveRaceState(0);
  const std::array obligations{rocjitsu::amdgpu::MemoryCounterObligation{
      rocjitsu::amdgpu::WaitCounterType::ASYNCCNT, MemoryOrderClass::ASYNC_STORE}};

  for (int i = 0; i < N; ++i) {
    wave.registerLdsRangeEvent(testInstruction(/*pc=*/static_cast<uint64_t>(i)),
                               MemoryEventType::LDS_TO_GLOBAL, /*ranges=*/{}, obligations,
                               MemoryOrderClass::ASYNC_STORE);
    PendingWaitCount wait;
    wait.add(rocjitsu::amdgpu::WaitCounterType::ASYNCCNT, 0);
    wave.dispatch(wait);
  }

  // The trim attempt runs after event N - 1 is added, when every earlier event
  // is complete and empty.
  EXPECT_EQ(detector.events().trimmedCount(), N - 1);
  EXPECT_TRUE(wave.getBarrierPendingEvents().empty());
  EXPECT_EQ(detector.liveLdsReadEvents(), 0u);
}

namespace {
using namespace rocjitsu;
using amdgpu::MemoryCounterObligation;
using amdgpu::WaitCounterType;

constexpr std::array<uint32_t, 1> kWords{0xbf800007};
constexpr InstructionSnapshot kInstruction{0x1234, kWords};
constexpr std::array kObligations{
    MemoryCounterObligation{WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED}};

TEST(InstructionSnapshotTest, CopiesEveryEncodingWidth) {
  constexpr std::array<uint32_t, 5> expected{1, 2, 3, 4, 5};
  static_assert(expected.size() == InstructionSnapshot::kMaxWords);
  for (size_t count = 1; count <= InstructionSnapshot::kMaxWords; ++count) {
    auto source = expected;
    const InstructionSnapshot instruction(0x10, std::span(source).first(count));
    source.fill(0);
    EXPECT_EQ(instruction.pc(), 0x10u);
    EXPECT_TRUE(std::ranges::equal(instruction.encoding(), std::span(expected).first(count)));
  }
}

TEST(InstructionSnapshotTest, EqualityComparesPcAndEncoding) {
  const std::array<uint32_t, 2> words{0xbf800000, 0};
  const InstructionSnapshot one_word(0x10, std::span(words).first(1));
  EXPECT_EQ(one_word, InstructionSnapshot(0x10, std::span(words).first(1)));
  EXPECT_NE(one_word, InstructionSnapshot(0x14, std::span(words).first(1)));
  EXPECT_NE(one_word, InstructionSnapshot(0x10, std::array{0xbf800007u}));
  // A trailing zero word is part of the encoding, not unused storage.
  EXPECT_NE(one_word, InstructionSnapshot(0x10, words));
  for (const bool preserve_in_trace : {false, true}) {
    for (const bool is_nop : {false, true}) {
      const InstructionSnapshot with_metadata(0x10, std::span(words).first(1), preserve_in_trace,
                                              is_nop);
      EXPECT_EQ(one_word, with_metadata);
      EXPECT_EQ(with_metadata, one_word);
    }
  }
}

class RaceEventRegistrationTest : public ::testing::Test {
protected:
  RaceDetector detector{1, Dim3d(0), [this](RaceViolation v) { violations.push_back(v); },
                        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4), 1024};
  std::vector<RaceViolation> violations;
};

TEST(EventRegistry, CompletedLdsHistoryKeepsItsProducerWhileWaitedLoadsAreTrimmed) {
  for (bool direct_read : {false, true}) {
    SCOPED_TRACE(direct_read);
    std::vector<RaceViolation> violations;
    RaceDetector detector{2, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
                          counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4), 1024};
    auto &reader = detector.getWaveRaceState(0);
    if (direct_read) {
      reader.recordLdsOperandRead(kInstruction, 64, 4, 0);
    }

    PendingWaitCount wait;
    wait.add(WaitCounterType::VMCNT, 0);
    constexpr int loads = 4 * EventRegistry::kTrimAttemptInterval;
    for (int i = 0; i != loads; ++i) {
      reader.registerEvent(kInstruction, MemoryEventType::GLOBAL_TO_VGPR);
      reader.dispatch(wait);
    }
    auto &events = detector.events();
    EXPECT_LE(events.size(), 3);
    EXPECT_EQ(events.totalAllocated(), loads + int(direct_read));
    EXPECT_EQ(events.trimmedCount() + events.size(), events.totalAllocated());
    detector.validateWrite(65, WaveId{1}, 0, 1);
    ASSERT_EQ(violations.size(), direct_read ? 1u : 0u);
    if (direct_read) {
      const auto id = violations.front().conflictingEvent;
      ASSERT_TRUE(events.contains(id));
      EXPECT_EQ(events.waveId(id), WaveId{0});
      EXPECT_EQ(events.instruction(id), kInstruction);
      EXPECT_EQ(events.status(id), EventStatus::WAVE_COMPLETE);
      EXPECT_TRUE(events.ldsIntervals(id).contains(65));
    }
    // A workgroup barrier both waves pass retires the history; a second one
    // finds nothing left.
    for (uint64_t generation : {0, 1}) {
      const BarrierRoundId round{.barrier = 1, .namedId = 0, .generation = generation};
      const std::array members{WaveId{0}, WaveId{1}};
      for (WaveId wave : members) {
        detector.barrierSignaled(wave, round);
      }
      detector.barrierRoundCompleted(round, members, /*wholeWorkgroup=*/true);
      for (WaveId wave : members) {
        detector.barrierWaitPassed(wave, round);
      }
    }
    detector.validateWrite(65, WaveId{1}, 0, 1);
    EXPECT_EQ(violations.size(), direct_read ? 1u : 0u);
    if (direct_read) {
      EXPECT_FALSE(events.contains(violations.front().conflictingEvent));
    }
  }
}

TEST(EventRegistry, RetainsCapturedInstruction) {
  EventRegistry events;
  const auto id = events.add(WaveId{0}, kInstruction, MemoryEventType::GLOBAL_TO_VGPR, {},
                             kObligations, MemoryOrderClass::UNORDERED);
  EXPECT_EQ(events.instruction(id), kInstruction);
}

TEST(EventRegistry, PendingWaitMaskMatchesHasPendingWaitCounter) {
  // A wave's wait skips the events whose mask lacks the wait's bit, so the mask
  // must name every wait counter that covers an unsatisfied obligation,
  // including one that covers only the obligation's subtype counter.
  EventRegistry events;
  const std::array obligations{
      rocjitsu::amdgpu::MemoryCounterObligation{WaitCounterType::LOADCNT, MemoryOrderClass::VMEM},
      rocjitsu::amdgpu::MemoryCounterObligation{WaitCounterType::DSCNT, MemoryOrderClass::LDS}};
  const auto id = events.add(WaveId{0}, kInstruction, MemoryEventType::GLOBAL_TO_VGPR, {},
                             obligations, MemoryOrderClass::UNORDERED);
  const auto expectMaskMatches = [&] {
    for (size_t index = 0; index <= static_cast<size_t>(WaitCounterType::BVHCNT); ++index) {
      const auto wait = static_cast<WaitCounterType>(index);
      SCOPED_TRACE(index);
      EXPECT_EQ((events.pendingWaitMask(id) & EventRegistry::waitMaskBit(wait)) != 0,
                events.hasPendingWaitCounter(id, wait));
    }
  };
  expectMaskMatches();
  EXPECT_TRUE(events.hasPendingWaitCounter(id, WaitCounterType::VMCNT));
  EXPECT_TRUE(events.hasPendingWaitCounter(id, WaitCounterType::LGKMCNT));

  EXPECT_FALSE(events.satisfyWaitCounter(id, WaitCounterType::DSCNT));
  expectMaskMatches();
  EXPECT_FALSE(events.hasPendingWaitCounter(id, WaitCounterType::LGKMCNT));
  EXPECT_TRUE(events.hasPendingWaitCounter(id, WaitCounterType::VMCNT));
}

TEST_F(RaceEventRegistrationTest, WaitAfterCancelledIssueCompletesTheNextEvent) {
  // Cancelling an issue must drop its event's wait mask too. A mask left
  // behind would be read for the next event, and this vmcnt wait would skip it.
  auto &wave = detector.getWaveRaceState(0);
  const Instruction cancelled("s_load_dword", nullptr);
  wave.beginRoutedIssue(cancelled);
  wave.registerEvent(kInstruction, MemoryEventType::GLOBAL_TO_SGPR, kObligations,
                     MemoryOrderClass::UNORDERED);
  wave.cancelRoutedIssue(cancelled);
  ASSERT_TRUE(wave.getWaveMemoryEvents().empty());

  const std::array load{MemoryCounterObligation{WaitCounterType::VMCNT, MemoryOrderClass::VMEM}};
  wave.registerEvent(kInstruction, MemoryEventType::GLOBAL_TO_VGPR, load, MemoryOrderClass::VMEM);
  PendingWaitCount wait;
  wait.add(WaitCounterType::VMCNT, 0);
  wave.dispatch(wait);
  EXPECT_TRUE(wave.getWaveMemoryEvents().empty());
}

TEST_F(RaceEventRegistrationTest, WaveApisRetainCapturedPcAndEncoding) {
  auto &wave = detector.getWaveRaceState(0);
  const std::array<uint32_t, 1> addresses{8};
  const std::array<uint32_t, 1> secondAddresses{16};
  auto at = [](int offset) { return InstructionSnapshot(kInstruction.pc() + offset, kWords); };
  wave.registerEvent(at(0), MemoryEventType::GLOBAL_TO_VGPR, kObligations,
                     MemoryOrderClass::UNORDERED);
  wave.registerEvent(at(1), MemoryEventType::GLOBAL_TO_SGPR, kObligations,
                     MemoryOrderClass::UNORDERED);
  wave.registerLdsEvent(at(2), MemoryEventType::LDS_TO_VGPR, 1, 1, addresses, 4, kObligations,
                        MemoryOrderClass::UNORDERED);
  wave.registerLdsEvent(at(3), MemoryEventType::LDS_TO_VGPR, 1, 1, addresses, secondAddresses, 4,
                        kObligations, MemoryOrderClass::UNORDERED);

  ASSERT_EQ(detector.events().totalAllocated(), 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(detector.events().instruction(EventId{i}), at(i));
  }
  const auto &intervals = detector.events().ldsIntervals(EventId{3});
  EXPECT_TRUE(intervals.overlapsRange(8, 12));
  EXPECT_TRUE(intervals.overlapsRange(16, 20));
  EXPECT_FALSE(intervals.overlapsRange(12, 16));
}
} // namespace

// ---- Retirement of completed LDS events ----
//
// A completed LDS event stays live until a barrier only so that other waves of
// the workgroup can still race with it. A single-wave workgroup has no other
// wave, so its waits retire LDS events immediately.

namespace {
constexpr uint32_t kTileBytes = 128;
constexpr std::array kAsyncStoreObligations{
    MemoryCounterObligation{WaitCounterType::ASYNCCNT, MemoryOrderClass::ASYNC_STORE}};
constexpr std::array kAsyncLoadObligations{
    MemoryCounterObligation{WaitCounterType::ASYNCCNT, MemoryOrderClass::ASYNC_LOAD}};

std::unique_ptr<RaceDetector> makeDetector(int nWaves, std::vector<RaceViolation> &violations) {
  return std::make_unique<RaceDetector>(
      nWaves, Dim3d(0), [&violations](RaceViolation v) { violations.push_back(v); },
      counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), /*ldsSizeBytes=*/64 * 1024);
}

/// An async store reading one tile: an LDS read on ASYNCcnt.
void asyncStoreTile(WaveRaceState &wave, uint64_t pc, uint32_t address) {
  const LdsByteRange range{.address = address, .bytes = kTileBytes};
  wave.registerLdsRangeEvent(testInstruction(pc), MemoryEventType::LDS_TO_GLOBAL,
                             std::span(&range, 1), kAsyncStoreObligations,
                             MemoryOrderClass::ASYNC_STORE);
}

/// An async load writing one tile: an LDS write on ASYNCcnt.
void asyncLoadTile(WaveRaceState &wave, uint64_t pc, uint32_t address) {
  const LdsByteRange range{.address = address, .bytes = kTileBytes};
  wave.registerLdsRangeEvent(testInstruction(pc), MemoryEventType::GLOBAL_TO_LDS,
                             std::span(&range, 1), kAsyncLoadObligations,
                             MemoryOrderClass::ASYNC_LOAD);
}

void waitAsynccnt(WaveRaceState &wave, int count) {
  PendingWaitCount wait;
  wait.add(WaitCounterType::ASYNCCNT, count);
  wave.dispatch(wait);
}

TEST(RaceDetector, SingleWave_CompletedLdsEventsAreRetiredWithoutABarrier) {
  std::vector<RaceViolation> violations;
  auto detector = makeDetector(/*nWaves=*/1, violations);
  auto &wave = detector->getWaveRaceState(0);
  asyncStoreTile(wave, /*pc=*/0, /*address=*/0);
  asyncLoadTile(wave, /*pc=*/1, /*address=*/kTileBytes);
  ASSERT_EQ(detector->liveLdsReadEvents(), 1u);
  ASSERT_EQ(detector->liveLdsWriteEvents(), 1u);

  waitAsynccnt(wave, 0);

  EXPECT_EQ(detector->liveLdsReadEvents(), 0u);
  EXPECT_EQ(detector->liveLdsWriteEvents(), 0u);
  EXPECT_TRUE(wave.getBarrierPendingEvents().empty());
  EXPECT_EQ(detector->events().status(EventId{0}), EventStatus::RETIRED);
  EXPECT_EQ(detector->events().status(EventId{1}), EventStatus::RETIRED);
  EXPECT_TRUE(violations.empty());
}

TEST(RaceDetector, MultiWave_CompletedLdsEventsStayLiveUntilABarrier) {
  std::vector<RaceViolation> violations;
  auto detector = makeDetector(/*nWaves=*/2, violations);
  auto &wave = detector->getWaveRaceState(0);
  asyncStoreTile(wave, /*pc=*/0, /*address=*/0);
  asyncLoadTile(wave, /*pc=*/1, /*address=*/kTileBytes);

  waitAsynccnt(wave, 0);

  // Another wave can still race with the completed events.
  EXPECT_EQ(detector->events().status(EventId{0}), EventStatus::WAVE_COMPLETE);
  EXPECT_EQ(detector->events().status(EventId{1}), EventStatus::WAVE_COMPLETE);
  EXPECT_EQ(detector->liveLdsReadEvents(), 1u);
  EXPECT_EQ(detector->liveLdsWriteEvents(), 1u);
  EXPECT_EQ(wave.getBarrierPendingEvents().size(), 2u);
  detector->validateWrite(/*addr=*/0, WaveId{1}, /*lane=*/0, /*nBytes=*/4, MemoryOrderClass::LDS);
  EXPECT_EQ(violations.size(), 1u);

  wave.retireReleasedThrough(std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(detector->events().status(EventId{0}), EventStatus::RETIRED);
  EXPECT_EQ(detector->events().status(EventId{1}), EventStatus::RETIRED);
  EXPECT_EQ(detector->liveLdsReadEvents(), 0u);
  EXPECT_EQ(detector->liveLdsWriteEvents(), 0u);
}

TEST(RaceDetector, SingleWave_DoubleBufferedStoreLoopKeepsOnlyPendingStores) {
  // Each iteration checks a refill of one of two tiles as a DS write would be
  // checked, stores the tile with an async store, and waits until at most one
  // store is outstanding. The wait completes the store of the tile the next
  // iteration refills, so only one store is ever pending, and the read list
  // must not grow with the loop.
  constexpr int kIterations = 8192;
  std::vector<RaceViolation> violations;
  auto detector = makeDetector(/*nWaves=*/1, violations);
  auto &wave = detector->getWaveRaceState(0);
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const uint32_t tile = (iteration % 2) * kTileBytes;
    detector->validateWrite(static_cast<int>(tile), WaveId{0}, /*lane=*/0,
                            static_cast<int>(kTileBytes), MemoryOrderClass::LDS);
    asyncStoreTile(wave, static_cast<uint64_t>(iteration), tile);
    waitAsynccnt(wave, 1);
    ASSERT_EQ(detector->liveLdsReadEvents(), 1u) << "iteration " << iteration;
  }
  EXPECT_TRUE(violations.empty());
  ASSERT_EQ(detector->events().totalAllocated(), kIterations);
  // Every completed store is retired and can be trimmed; the pending one cannot.
  // The registry has not trimmed the last completed store yet: a trim attempt
  // runs while a store is being allocated, when the previous store is still
  // pending, so trimming stops before it.
  EXPECT_EQ(detector->events().status(EventId{kIterations - 2}), EventStatus::RETIRED);
  EXPECT_EQ(detector->events().status(EventId{kIterations - 1}), EventStatus::ACTIVE);
}

TEST(RaceDetector, SingleWave_RetiredLdsEventsAreTrimmed) {
  // Each store completes before the next is issued. The registry attempts a
  // trim when it allocates event kTrimAttemptInterval - 1, after adding it:
  // every earlier event is then retired and can be trimmed in a single-wave
  // workgroup, while in a two-wave workgroup each one waits for a barrier.
  for (const int nWaves : {1, 2}) {
    SCOPED_TRACE(nWaves);
    std::vector<RaceViolation> violations;
    auto detector = makeDetector(nWaves, violations);
    auto &wave = detector->getWaveRaceState(0);
    for (int index = 0; index < EventRegistry::kTrimAttemptInterval; ++index) {
      asyncStoreTile(wave, static_cast<uint64_t>(index), /*address=*/0);
      if (index + 1 < EventRegistry::kTrimAttemptInterval) {
        waitAsynccnt(wave, 0);
      }
    }
    EXPECT_EQ(detector->events().trimmedCount(),
              nWaves == 1 ? EventRegistry::kTrimAttemptInterval - 1 : 0);
    EXPECT_EQ(detector->liveLdsReadEvents(),
              nWaves == 1 ? 1u : static_cast<size_t>(EventRegistry::kTrimAttemptInterval));
    EXPECT_TRUE(violations.empty());
  }
}
} // namespace
