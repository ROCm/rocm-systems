// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Unit tests for the race detection core (RaceDetector + WaveRaceState).
//
// These tests drive the detection API directly via RaceTestBuilder — no
// assembly parser, no instruction emulator, no GPU.
//
// Test categories:
//   Vgpr_*          — VGPR races from global loads (vmcnt)
//   Sgpr_*          — SGPR races from scalar loads (lgkmcnt)
//   SgprWaw_*       — writes overlapping pending SGPR destinations
//   TtmpWaw_*       — writes overlapping pending TTMP destinations
//   LdsCrossWave_*  — cross-wave LDS races (missing barrier)
//   LdsSameWave_*   — same-wave LDS instruction ordering
//   SameWave_*      — same-wave VGPR races via LDS loads
//   DeepStack_*     — multiple outstanding loads with partial waitcnt
//   D16_*           — byte-level VGPR tracking (half-register loads)
//   Dtl_*           — Direct-to-LDS global loads
//   Exec_*          — exec mask effects on race detection
//   MultiWorkgroup_* — workgroup ID in violation reports
//   GlobalStore_*   — global stores and vmcnt interaction
//   MultiReg_*      — multi-register loads
//   Mixed_*         — simultaneous vmcnt and lgkmcnt events
//   DualAddress_*   — LDS events with two address sets per lane
//   TensorDma_*     — tensor load/store LDS races and tensorcnt waits
//   SplitBarrier_*  — ordering at each wave's barrier signal and wait
//   BarrierCell_*   — ordering through LDS barrier cells

#include "race_test_builder.h"
#include "race_test_instruction.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace rocjitsu::plugins::race_detector;
namespace amdgpu = rocjitsu::amdgpu;

namespace {

constexpr std::array kUnorderedVmAndLgkmObligations{
    amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::UNORDERED},
    amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED}};

constexpr std::array kMixedOrderGenericFlatLoadObligations{
    amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::LOADCNT, MemoryOrderClass::VMEM},
    amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::DSCNT, MemoryOrderClass::LDS}};

} // namespace

TEST(RaceDetectorDefaults, CoversEveryMemoryEventType) {
  struct TestCase {
    MemoryEventType type;
    amdgpu::WaitCounterType counter;
    MemoryOrderClass order;
  };
  constexpr TestCase cases[] = {
      {MemoryEventType::GLOBAL_TO_VGPR, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM},
      {MemoryEventType::VGPR_TO_GLOBAL, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM},
      {MemoryEventType::GLOBAL_TO_LDS, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM},
      {MemoryEventType::LDS_TO_VGPR, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::LDS},
      {MemoryEventType::VGPR_TO_LDS, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::LDS},
      {MemoryEventType::GLOBAL_TO_SGPR, amdgpu::WaitCounterType::LGKMCNT,
       MemoryOrderClass::UNORDERED},
      {MemoryEventType::GLOBAL_TO_TTMP, amdgpu::WaitCounterType::LGKMCNT,
       MemoryOrderClass::UNORDERED},
      {MemoryEventType::SCALAR_TO_GLOBAL, amdgpu::WaitCounterType::LGKMCNT,
       MemoryOrderClass::UNORDERED},
      {MemoryEventType::LDS_TO_GLOBAL, amdgpu::WaitCounterType::TENSORCNT,
       MemoryOrderClass::TENSOR},
  };
  RaceDetector detector(
      1, Dim3d(0), [](RaceViolation) {}, counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4),
      /*ldsSizeBytes=*/1024);
  for (const TestCase &test : cases) {
    SCOPED_TRACE(static_cast<int>(test.type));
    const EventId event = detector.allocateEventId(WaveId{0}, testInstruction(0), test.type);
    const auto &events = detector.events();
    EXPECT_TRUE(events.hasPendingWaitCounter(event, test.counter));
    EXPECT_EQ(events.pendingCompletionClass(event, test.counter), test.order);
    EXPECT_EQ(events.pendingCounterIncrement(event, test.counter), 1);
    EXPECT_EQ(events.memoryOrder(event), test.order);
    EXPECT_FALSE(events.allWaitCountersSatisfied(event));
    EXPECT_TRUE(detector.satisfyEventWaitCounter(event, test.counter));
    EXPECT_FALSE(events.hasPendingWaitCounter(event, test.counter));
  }
}

// ---- VGPR races (vmcnt) ----

TEST(RaceDetector, UnorderedGlobalLoadRequiresBothCounterWaits) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalLoadWithObligations(/*wave=*/0, kUnorderedVmAndLgkmObligations);

  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  EXPECT_EQ(b.events().status(EventId{0}), EventStatus::ACTIVE);

  b.clearViolations();
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  EXPECT_NE(b.events().status(EventId{0}), EventStatus::ACTIVE);
}

TEST(RaceDetector, UnorderedLdsReadRequiresBothCounterWaits) {
  for (bool vmcnt_first : {false, true}) {
    SCOPED_TRACE(vmcnt_first ? "vmcnt first" : "lgkmcnt first");
    RaceTestBuilder b(/*numWaves=*/1);
    b.unorderedLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

    b.waitcnt(/*wave=*/0, /*vmcnt=*/vmcnt_first ? 0 : -1, /*lgkmcnt=*/vmcnt_first ? -1 : 0);
    EXPECT_EQ(b.events().status(EventId{0}), EventStatus::ACTIVE);

    b.clearViolations();
    b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
    EXPECT_TRUE(b.hasLdsRace(0));

    b.clearViolations();
    b.waitcnt(/*wave=*/0, /*vmcnt=*/vmcnt_first ? -1 : 0, /*lgkmcnt=*/vmcnt_first ? 0 : -1);
    b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
    EXPECT_FALSE(b.hasRace());
  }
}

TEST(RaceDetector, UnorderedLdsWriteRequiresBothCounterWaits) {
  for (bool vmcnt_first : {false, true}) {
    SCOPED_TRACE(vmcnt_first ? "vmcnt first" : "lgkmcnt first");
    RaceTestBuilder b(/*numWaves=*/1);
    b.unorderedLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

    b.waitcnt(/*wave=*/0, /*vmcnt=*/vmcnt_first ? 0 : -1, /*lgkmcnt=*/vmcnt_first ? -1 : 0);
    b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
    EXPECT_TRUE(b.hasLdsRace(0));

    b.clearViolations();
    b.waitcnt(/*wave=*/0, /*vmcnt=*/vmcnt_first ? -1 : 0, /*lgkmcnt=*/vmcnt_first ? 0 : -1);
    b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
    EXPECT_FALSE(b.hasRace());
  }
}

TEST(RaceDetector, MixedFlatKeepsOneCounterEntryAndOnlyTheAccessedLdsIntervals) {
  for (uint64_t lds_mask : {0u, 1u, 2u, 5u}) {
    SCOPED_TRACE(lds_mask);
    std::vector<RaceViolation> violations;
    RaceDetector detector(
        1, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
        counterCapacitiesForArch(rocjitsu::IsaFamily::Rdna4), /*ldsSizeBytes=*/64 * 1024);
    auto &wave = detector.getWaveRaceState(0);
    const std::array<uint32_t, 32> addresses{64, 128, 256};
    for (uint32_t reg : {1u, 2u}) {
      wave.registerLdsEvent(testInstruction(reg), MemoryEventType::LDS_TO_VGPR, /*execMask=*/3,
                            /*waveSize=*/32, addresses, /*bytesPerLane=*/4,
                            kMixedOrderGenericFlatLoadObligations, MemoryOrderClass::UNORDERED,
                            lds_mask);
    }
    const auto &events = detector.events();
    ASSERT_EQ(events.totalAllocated(), 2);
    for (const EventId event : {EventId{0}, EventId{1}}) {
      EXPECT_EQ(events.ldsIntervals(event).contains(64), (lds_mask & 1) != 0);
      EXPECT_EQ(events.ldsIntervals(event).contains(128), (lds_mask & 2) != 0);
      EXPECT_FALSE(events.ldsIntervals(event).contains(256)); // Outside EXEC.
      EXPECT_EQ(events.pendingCounterIncrement(event, amdgpu::WaitCounterType::LOADCNT), 1);
      EXPECT_EQ(events.pendingCounterIncrement(event, amdgpu::WaitCounterType::DSCNT), 1);
    }
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::LOADCNT, 1);
    wait.add(amdgpu::WaitCounterType::DSCNT, 1);
    wave.dispatch(wait);
    EXPECT_EQ(events.status(EventId{0}), EventStatus::RETIRED);
    EXPECT_EQ(events.status(EventId{1}), EventStatus::ACTIVE);
    wait.updates.clear();
    wait.add(amdgpu::WaitCounterType::LOADCNT, 0);
    wait.add(amdgpu::WaitCounterType::DSCNT, 0);
    wave.dispatch(wait);
    EXPECT_NE(events.status(EventId{1}), EventStatus::ACTIVE);
  }
}

TEST(RaceDetector, LdsValidationRejectsNegativeAndOverflowingRanges) {
  std::vector<RaceViolation> violations;
  RaceDetector detector(
      2, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
      counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), /*ldsSizeBytes=*/64 * 1024,
      /*checkLdsWaw=*/true);
  for (const auto type : {MemoryEventType::LDS_TO_VGPR, MemoryEventType::VGPR_TO_LDS}) {
    IntervalSet intervals;
    intervals.append(64, 68);
    detector.allocateEventId(
        WaveId{0}, testInstruction(0), type, std::move(intervals),
        CounterObligations{amdgpu::WaitCounterType::DSCNT, MemoryOrderClass::LDS},
        MemoryOrderClass::LDS);
  }
  struct Range {
    int address;
    int bytes;
  };
  for (const auto range :
       {Range{std::numeric_limits<int>::min() + 64, 4}, Range{-1, 4},
        Range{std::numeric_limits<int>::max() - 1, 4}, Range{64, 0}, Range{64, -1}}) {
    SCOPED_TRACE(testing::Message() << "address=" << range.address << " bytes=" << range.bytes);
    detector.validateRead(range.address, WaveId{1}, 0, range.bytes);
    detector.validateWrite(range.address, WaveId{1}, 0, range.bytes);
    EXPECT_TRUE(violations.empty());
  }
  detector.validateRead(64, WaveId{1}, 0, 4);
  detector.validateWrite(64, WaveId{1}, 0, 4);
  // The read conflicts with the pending write; the write with both events.
  EXPECT_EQ(violations.size(), 3u);
}

TEST(RaceDetector, InvalidLdsAddressesKeepCounterPositions) {
  for (bool dual_access : {false, true}) {
    SCOPED_TRACE(dual_access);
    std::vector<RaceViolation> violations;
    RaceDetector detector(
        1, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), /*ldsSizeBytes=*/64 * 1024);
    auto &wave = detector.getWaveRaceState(0);
    const std::array<uint32_t, 4> addresses{0x80000040u, UINT32_MAX, 0x7ffffffeu, 64};
    const std::array<uint32_t, 4> second_addresses{0x80000080u, UINT32_MAX, 0x7fffffffu, 96};
    if (dual_access) {
      wave.registerLdsEvent(testInstruction(0), MemoryEventType::LDS_TO_VGPR, 0xf, 4, addresses,
                            second_addresses, 4, kMixedOrderGenericFlatLoadObligations,
                            MemoryOrderClass::UNORDERED);
    } else {
      wave.registerLdsEvent(testInstruction(0), MemoryEventType::LDS_TO_VGPR, 0xf, 4, addresses, 4,
                            kMixedOrderGenericFlatLoadObligations, MemoryOrderClass::UNORDERED);
    }
    const auto &events = detector.events();
    const EventId event{0};
    ASSERT_EQ(events.totalAllocated(), 1);
    EXPECT_EQ(events.ldsIntervals(event).getTotalBytes(), dual_access ? 8 : 4);
    EXPECT_TRUE(events.ldsIntervals(event).contains(64));
    EXPECT_EQ(events.ldsIntervals(event).contains(96), dual_access);
    EXPECT_EQ(events.pendingCounterIncrement(event, amdgpu::WaitCounterType::LOADCNT), 1);
    EXPECT_EQ(events.pendingCounterIncrement(event, amdgpu::WaitCounterType::DSCNT), 1);
    EXPECT_TRUE(violations.empty());
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::LOADCNT, 0);
    wave.dispatch(wait);
    EXPECT_EQ(events.status(event), EventStatus::ACTIVE);
    wait.updates.clear();
    wait.add(amdgpu::WaitCounterType::DSCNT, 0);
    wave.dispatch(wait);
    // The event has LDS bytes, so the single-wave workgroup retires it at once.
    EXPECT_EQ(events.status(event), EventStatus::RETIRED);
    EXPECT_TRUE(violations.empty());
  }
}

TEST(RaceDetector, PositiveOutOfBoundsLdsKeepsDependencies) {
  for (uint32_t capacity : {32u * 1024, 64u * 1024}) {
    std::vector<RaceViolation> violations;
    RaceDetector detector(
        2, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), capacity);
    auto &wave = detector.getWaveRaceState(0);
    const std::array<uint32_t, 5> addresses{capacity - 4, capacity - 2, capacity, 0x100000,
                                            0x70000000};
    wave.registerLdsEvent(testInstruction(0), MemoryEventType::LDS_TO_VGPR, 0x1f, 5, addresses, 4,
                          kMixedOrderGenericFlatLoadObligations, MemoryOrderClass::UNORDERED);
    const EventId event{0};
    const auto &events = detector.events();
    EXPECT_EQ(events.ldsIntervals(event).getTotalBytes(), 4);
    EXPECT_TRUE(events.ldsIntervals(event).contains(capacity - 4));
    // An invalid access crossing the end must not race with the valid tail.
    for (uint32_t address : addresses) {
      if (address != capacity - 4) {
        detector.validateWrite(address, WaveId{1}, 0, 4);
      }
    }
    EXPECT_TRUE(violations.empty());
    detector.validateWrite(capacity - 4, WaveId{1}, 0, 4);
    EXPECT_EQ(violations.size(), 1u);
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::LOADCNT, 0);
    wave.dispatch(wait);
    EXPECT_EQ(events.status(event), EventStatus::ACTIVE);
    wait.updates.clear();
    wait.add(amdgpu::WaitCounterType::DSCNT, 0);
    wave.dispatch(wait);
    EXPECT_EQ(events.status(event), EventStatus::WAVE_COMPLETE);
  }
}

TEST(RaceDetector, LdsVectorIntervalsRetainOnlyCompleteElementsAtBackingEnd) {
  constexpr uint32_t capacity = 64 * 1024;
  RaceDetector detector(
      1, Dim3d(0), [](RaceViolation) {}, counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5),
      capacity);
  auto &wave = detector.getWaveRaceState(0);
  const std::array<uint32_t, 3> addresses{capacity - 8, capacity - 2, capacity};
  wave.registerLdsEvent(testInstruction(0), MemoryEventType::LDS_TO_VGPR, 7, 3, addresses,
                        /*bytesPerLane=*/16, kMixedOrderGenericFlatLoadObligations,
                        MemoryOrderClass::UNORDERED, /*ldsLaneMask=*/7, /*elementBytes=*/4);
  const auto &events = detector.events();
  EXPECT_EQ(events.ldsIntervals(EventId{0}).getTotalBytes(), 8);
  EXPECT_TRUE(events.ldsIntervals(EventId{0}).contains(capacity - 1));
  EXPECT_FALSE(events.ldsIntervals(EventId{0}).contains(capacity));
  EXPECT_EQ(events.pendingCounterIncrement(EventId{0}, amdgpu::WaitCounterType::LOADCNT), 1);
  EXPECT_EQ(events.pendingCounterIncrement(EventId{0}, amdgpu::WaitCounterType::DSCNT), 1);
}

TEST(RaceDetector, LdsCounterAccountingIgnoresNegativeIntervals) {
  for (const auto type : {MemoryEventType::LDS_TO_VGPR, MemoryEventType::VGPR_TO_LDS}) {
    SCOPED_TRACE(static_cast<int>(type));
    std::vector<RaceViolation> violations;
    RaceDetector detector(
        2, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), /*ldsSizeBytes=*/64 * 1024,
        /*checkLdsWaw=*/true);
    IntervalSet intervals;
    intervals.append(std::numeric_limits<int>::min() + 64, std::numeric_limits<int>::min() + 68);
    intervals.append(64, 68);
    const auto event = detector.allocateEventId(
        WaveId{0}, testInstruction(0), type, std::move(intervals),
        CounterObligations{amdgpu::WaitCounterType::DSCNT, MemoryOrderClass::LDS},
        MemoryOrderClass::LDS);
    detector.validateRead(64, WaveId{1}, 0, 4);
    detector.validateWrite(64, WaveId{1}, 0, 4);
    // A pending write conflicts with both the read and the write.
    EXPECT_EQ(violations.size(), type == MemoryEventType::VGPR_TO_LDS ? 2u : 1u);
    detector.retireEvent(event);
    violations.clear();
    detector.validateRead(64, WaveId{1}, 0, 4);
    detector.validateWrite(64, WaveId{1}, 0, 4);
    EXPECT_TRUE(violations.empty());
  }
}

TEST(RaceDetector, UnorderedLdsReadRacesWithSameWaveWrite) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.unorderedLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, LdsReadRacesWithSameWaveUnorderedWrite) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  b.unorderedLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, UnorderedLdsWriteRacesWithSameWaveRead) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.unorderedLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, LdsWriteRacesWithSameWaveUnorderedRead) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  b.unorderedLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, CompletedUnorderedLdsWriteIsSafeForSameWaveRead) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.unorderedLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0, /*lgkmcnt=*/0);

  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);

  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, UnorderedGlobalLoadCombinedZeroWaitClearsBothCounters) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalLoadWithObligations(/*wave=*/0, kUnorderedVmAndLgkmObligations);

  b.waitcnt(/*wave=*/0, /*vmcnt=*/0, /*lgkmcnt=*/0);
  EXPECT_NE(b.events().status(EventId{0}), EventStatus::ACTIVE);
}

// ---- SGPR races (lgkmcnt) ----

TEST(RaceDetector, SgprAndLds_PartialCombinedWaitRetiresOnlyProvablyCompletedDs) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.counterIssue(0, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/1);

  b.checkLdsWrite(0, 0, 0, 4, MemoryOrderClass::UNORDERED);
  EXPECT_FALSE(b.hasLdsRace(0));
  b.clearViolations();
  b.checkLdsWrite(0, 0, 4, 4, MemoryOrderClass::UNORDERED);
  EXPECT_TRUE(b.hasLdsRace(4));
  b.clearViolations();
}

TEST(RaceDetector, SgprAndLds_PartialCombinedWaitDoesNotOverRetireDsAtBoundary) {
  // lgkmcnt(2) permits both DS reads to remain after the scalar load completes,
  // so neither ordered DS destination is provably safe yet.
  RaceTestBuilder b(/*numWaves=*/1);
  b.counterIssue(0, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/2);

  b.checkLdsWrite(0, 0, 0, 4, MemoryOrderClass::UNORDERED);
  EXPECT_TRUE(b.hasLdsRace(0));
  b.clearViolations();
  b.checkLdsWrite(0, 0, 4, 4, MemoryOrderClass::UNORDERED);
  EXPECT_TRUE(b.hasLdsRace(4));
  b.clearViolations();
}

TEST(RaceDetector, SgprAndLds_PartialCombinedWaitUsesDsOrderAcrossInterleaving) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.counterIssue(0, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/1);

  b.checkLdsWrite(0, 0, 0, 4, MemoryOrderClass::UNORDERED);
  EXPECT_FALSE(b.hasLdsRace(0));
  b.clearViolations();
  b.checkLdsWrite(0, 0, 4, 4, MemoryOrderClass::UNORDERED);
  EXPECT_TRUE(b.hasLdsRace(4));
  b.clearViolations();
}

TEST(RaceDetector, SgprAndLds_PartialCombinedWaitOrdersNativeDsOperations) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.counterIssue(0, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/1);

  // Native LDS reads and writes share one FIFO completion class. Even with an
  // unordered scalar-memory event on the counter, at most one outstanding
  // event means that the older DS read has completed.
  b.checkLdsWrite(0, 0, 0, 4, MemoryOrderClass::UNORDERED);
  EXPECT_FALSE(b.hasLdsRace(0));
  b.clearViolations();
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, SgprAndLds_PartialCombinedWaitMakesOldestDsWriteBarrierEligible) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.counterIssue(0, amdgpu::WaitCounterType::LGKMCNT, MemoryOrderClass::UNORDERED);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/1);
  b.barrier();

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasLdsRace(0));
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
  b.clearViolations();
}

// ---- LDS cross-wave races ----

TEST(RaceDetector, LdsCrossWave_ZeroLdsSize) {
  // LDS size hint is 0 (e.g. compiler metadata says no LDS) but LDS events
  // arrive anyway (e.g. via inline asm buffer_load_dword lds).
  // Byte counters must grow dynamically to accommodate.
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/100, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  // Missing barrier → cross-wave race.
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/100, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(100));
}

TEST(RaceDetector, LdsCrossWave_MissingBarrier) {
  // Wave 0 writes 1 byte to LDS[1] (covering [1,2)), wave 1 reads without
  // barrier. Byte-level precision: [0,1) should NOT race, [1,2) should.
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/1, /*bytes=*/1);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  // Missing barrier!
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0,
                 /*bytes=*/1); // [0,1) → safe
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/1,
                 /*bytes=*/1); // [1,2) → RACE
  EXPECT_TRUE(b.hasLdsRace(1));
}

TEST(RaceDetector, LdsCrossWave_WithBarrier) {
  // Wave 0 writes, waitcnt, barrier, then wave 1 reads → safe.
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsCrossWave_WarMissingBarrier) {
  // WAR: wave 0 reads LDS[0], waitcnt, then wave 1 writes to LDS[0]
  // without barrier → RACE on the write.
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  // Missing barrier!
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, LdsCrossWave_WarWithBarrier) {
  // WAR: wave 0 reads LDS[0], waitcnt, barrier, then wave 1 writes → safe.
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.barrier();
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsCrossWave_WarNoOverlap) {
  // WAR: wave 0 reads LDS[0..4), wave 1 writes LDS[4..8) → safe (no overlap).
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsCrossWave_WawMissingBarrier) {
  // WAW: wave 0 writes LDS[0], waitcnt, then wave 1 writes LDS[0] without a
  // barrier. Either write can land last, so the write races.
  RaceTestBuilder builder(/*numWaves=*/2);
  builder.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  builder.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  builder.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(builder.hasLdsRace(0));
}

TEST(RaceDetector, LdsCrossWave_WawWithBarrier) {
  // WAW: wave 0 writes LDS[0], waitcnt, barrier, then wave 1 writes → safe.
  RaceTestBuilder builder(/*numWaves=*/2);
  builder.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  builder.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  builder.barrier();
  builder.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(builder.hasRace());
}

TEST(RaceDetector, LdsCrossWave_WawBarrierWithoutWait) {
  // WAW: a barrier does not order wave 0's write before wave 1's until wave 0
  // has waited for it.
  RaceTestBuilder builder(/*numWaves=*/2);
  builder.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  builder.barrier();
  builder.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(builder.hasLdsRace(0));
}

TEST(RaceDetector, LdsCrossWave_WawNoOverlap) {
  // WAW: wave 0 writes LDS[0..4), wave 1 writes LDS[4..8) → safe (no overlap).
  RaceTestBuilder builder(/*numWaves=*/2);
  builder.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  builder.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(builder.hasRace());
}

TEST(RaceDetector, LdsWawDisabledPreservesReadWriteChecks) {
  RaceTestBuilder builder(2, 64, Dim3d(0), counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4),
                          /*checkLdsWaw=*/false);
  builder.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  builder.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(builder.hasRace());

  IntervalSet accessed;
  accessed.append(0, 4);
  const auto &detector = builder.detector();
  EXPECT_FALSE(detector.mayConflict(accessed, WaveId{1}, true, MemoryOrderClass::LDS));
  EXPECT_TRUE(detector.mayConflict(accessed, WaveId{1}, false, MemoryOrderClass::LDS));
  builder.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(builder.hasLdsRace(0));

  builder.clearViolations();
  builder.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/8, /*bytes=*/4);
  builder.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/8, /*bytes=*/4);
  EXPECT_TRUE(builder.hasLdsRace(8));

  builder.clearViolations();
  builder.tensorLoadToLds(/*wave=*/0, {{.address = 16, .bytes = 4}});
  builder.tensorLoadToLds(/*wave=*/0, {{.address = 16, .bytes = 4}});
  EXPECT_FALSE(builder.hasRace());
}

TEST(RaceDetector, LdsCrossWave_WawGlobalToLdsMissingBarrier) {
  // WAW: two waves' Direct-to-LDS loads write the same bytes with no barrier
  // between them; the second load races. A barrier after wave 0's vmcnt wait
  // orders them.
  for (bool barrier : {false, true}) {
    SCOPED_TRACE(barrier);
    RaceTestBuilder builder(/*numWaves=*/2, /*waveSize=*/4);
    builder.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 4, 8, 12}, /*bytesPerLane=*/4);
    builder.waitcnt(/*wave=*/0, /*vmcnt=*/0, /*lgkmcnt=*/-1);
    if (barrier)
      builder.barrier();
    builder.globalToLds(/*wave=*/1, /*ldsAddrs=*/{0, 4, 8, 12}, /*bytesPerLane=*/4);
    EXPECT_EQ(builder.hasLdsRace(0), !barrier);
  }
}

// ---- LDS same-wave ordering ----

TEST(RaceDetector, LdsSameWave_WriteWriteOk) {
  // Two writes to same address, same wave → not a race.
  // Same-wave LDS writes are ordered (same LDS unit, program order).
  // Cross-wave WAW without barrier would be a race, but same-wave is safe.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_ReadReadOk) {
  // Two reads from same address → not a race.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.barrier();
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_WriteReadSameLaneOk) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_WriteReadCrossLaneOk) {
  // DS instructions are wave-wide, so a later lane 1 read cannot overtake
  // lane 0's write from the earlier instruction.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/1, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_ReadWriteSameLaneOk) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_ReadWriteCrossLaneOk) {
  // A later lane 1 write cannot overtake lane 0's read from the earlier
  // wave-wide DS instruction.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/1, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_LongHistoryRemainsVisibleToOtherWaves) {
  RaceTestBuilder b(/*numWaves=*/2);
  constexpr int iterations = 600;
  for (int i = 0; i < iterations; ++i) {
    for (int wave = 0; wave < 2; ++wave) {
      // Each wave reuses its own region, crossing a 16-byte count boundary.
      // Waits release the destination register; a barrier is still needed
      // before another wave can reuse either region.
      const int addr = wave * 64 + 12;
      b.ldsWrite(wave, /*lane=*/0, addr, /*bytes=*/8);
      b.ldsRead(wave, /*lane=*/0, addr, /*bytes=*/8);
      b.waitcnt(wave, /*vmcnt=*/-1, /*lgkmcnt=*/0);
    }
  }
  ASSERT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/76, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/76, /*bytes=*/4);
  // The read conflicts with wave 1's writes; the write with its reads and writes.
  EXPECT_EQ(b.raceCount(), 3 * iterations);

  b.clearViolations();
  b.barrier();
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/76, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/76, /*bytes=*/4);
  ASSERT_FALSE(b.hasRace());

  // After retirement, the old owner's counts must not hide new accesses
  // from the other wave at the same addresses.
  b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/12, /*bytes=*/8);
  b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/12, /*bytes=*/8);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 3);
}

TEST(RaceDetector, LdsSameWave_SharedChunksKeepOtherWaveHazards) {
  for (bool writes : {false, true}) {
    SCOPED_TRACE(writes ? "RAW" : "WAR");
    RaceTestBuilder b(/*numWaves=*/2);
    auto issue = [&](int wave, int addr, int bytes) {
      if (writes) {
        b.ldsWrite(wave, /*lane=*/0, addr, bytes);
      } else {
        b.ldsRead(wave, /*lane=*/0, addr, bytes);
      }
    };
    auto check = [&](int addr, int bytes) {
      if (writes) {
        b.checkLdsRead(/*wave=*/0, /*lane=*/0, addr, bytes);
      } else {
        b.checkLdsWrite(/*wave=*/0, /*lane=*/0, addr, bytes);
      }
    };
    issue(/*wave=*/0, /*addr=*/0, /*bytes=*/4);
    issue(/*wave=*/0, /*addr=*/12, /*bytes=*/8);
    issue(/*wave=*/1, /*addr=*/4, /*bytes=*/2);
    issue(/*wave=*/1, /*addr=*/16, /*bytes=*/2);
    // Wave 1's write at byte 16 overlaps wave 0's pending write at bytes 12 to 19.
    ASSERT_EQ(b.raceCount(), writes ? 1 : 0);
    b.clearViolations();
    check(/*addr=*/6, /*bytes=*/6); // Same chunk, no overlapping bytes.
    ASSERT_FALSE(b.hasRace());
    check(/*addr=*/4, /*bytes=*/4);
    EXPECT_EQ(b.raceCount(), 1);
    check(/*addr=*/12, /*bytes=*/6); // Spans two count chunks.
    EXPECT_EQ(b.raceCount(), 2);
  }
}

TEST(RaceDetector, LdsSameWave_SpanningAccessChecksLaterChunks) {
  for (bool writes : {false, true}) {
    SCOPED_TRACE(writes ? "RAW" : "WAR");
    RaceTestBuilder b(/*numWaves=*/2);
    if (writes) {
      b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/8, /*bytes=*/4);
      b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
    } else {
      b.ldsRead(/*wave=*/0, /*lane=*/0, /*addr=*/8, /*bytes=*/4);
      b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
    }
    ASSERT_FALSE(b.hasRace());
    // The first chunk belongs only to wave 0; the query must reach the second
    // chunk to find wave 1's event.
    if (writes) {
      b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/8);
    } else {
      b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/8);
    }
    EXPECT_EQ(b.raceCount(), 1);
  }
}

TEST(RaceDetector, LdsMayConflictChecksOnlyTheAccessedChunks) {
  for (bool writes : {false, true}) {
    SCOPED_TRACE(writes ? "RAW" : "WAR");
    RaceTestBuilder builder(/*numWaves=*/2);
    // Wave 1's pending access lies in the gap between wave 0's two ranges.
    if (writes) {
      builder.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/1024, /*bytes=*/4);
    } else {
      builder.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/1024, /*bytes=*/4);
    }
    auto intervals = [](std::initializer_list<Interval> ranges) {
      IntervalSet set;
      for (const Interval &range : ranges) {
        set.append(range.start, range.end);
      }
      set.finalize();
      return set;
    };
    const IntervalSet around = intervals({{0, 256}, {4096, 4352}});
    const IntervalSet over = intervals({{0, 256}, {1020, 1028}});
    const RaceDetector &detector = builder.detector();
    const bool checkWrite = !writes;
    const MemoryOrderClass order = MemoryOrderClass::LDS;
    EXPECT_FALSE(detector.mayConflict(around, WaveId{0}, checkWrite, order));
    EXPECT_TRUE(detector.mayConflict(over, WaveId{0}, checkWrite, order));
    // Same-wave LDS accesses are ordered. A read never conflicts with a read,
    // and a write may conflict with another wave's pending write.
    EXPECT_FALSE(detector.mayConflict(over, WaveId{1}, checkWrite, order));
    EXPECT_EQ(detector.mayConflict(over, WaveId{0}, !checkWrite, order), writes);
    EXPECT_TRUE(detector.mayConflict(over, WaveId{1}, checkWrite, MemoryOrderClass::UNORDERED));
    EXPECT_FALSE(detector.mayConflict(IntervalSet{}, WaveId{0}, checkWrite, order));
  }
}

// Bytes of the accessed chunk are live, but no event overlaps the access.
TEST(RaceDetector, LdsMayConflictScansTheEventsOfALiveChunk) {
  for (bool writes : {false, true}) {
    SCOPED_TRACE(writes ? "RAW" : "WAR");
    RaceTestBuilder builder(/*numWaves=*/2);
    if (writes) {
      builder.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/1024, /*bytes=*/4);
    } else {
      builder.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/1024, /*bytes=*/4);
    }
    auto range = [](int start, int end) {
      IntervalSet set;
      set.append(start, end);
      set.finalize();
      return set;
    };
    const RaceDetector &detector = builder.detector();
    const bool checkWrite = !writes;
    const MemoryOrderClass order = MemoryOrderClass::LDS;
    // [1028, 1032) shares the event's 16-byte chunk and none of its bytes.
    EXPECT_FALSE(detector.mayConflict(range(1028, 1032), WaveId{0}, checkWrite, order));
    EXPECT_FALSE(detector.mayConflict(range(1020, 1024), WaveId{0}, checkWrite, order));
    EXPECT_TRUE(detector.mayConflict(range(1027, 1032), WaveId{0}, checkWrite, order));
    EXPECT_TRUE(detector.mayConflict(range(1020, 1025), WaveId{0}, checkWrite, order));
  }
}

TEST(RaceDetector, LdsSameWave_MixedOrderingSurvivesPartialRetirement) {
  for (bool writes : {false, true}) {
    SCOPED_TRACE(writes ? "RAW" : "WAR");
    RaceTestBuilder b(/*numWaves=*/2);
    auto ordinary = [&](int wave) {
      if (writes) {
        b.ldsWrite(wave, /*lane=*/0, /*addr=*/12, /*bytes=*/8);
      } else {
        b.ldsRead(wave, /*lane=*/0, /*addr=*/12, /*bytes=*/8);
      }
    };
    auto check = [&](int wave) {
      if (writes) {
        b.checkLdsRead(wave, /*lane=*/0, /*addr=*/14, /*bytes=*/4);
      } else {
        b.checkLdsWrite(wave, /*lane=*/0, /*addr=*/14, /*bytes=*/4);
      }
    };

    ordinary(/*wave=*/0);
    // An unordered access from the same wave must invalidate the owner of
    // both chunks. Keep its destination distinct from the ordinary read's.
    if (writes) {
      b.unorderedLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/14, /*bytes=*/4);
    } else {
      b.unorderedLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/14, /*bytes=*/4);
    }
    // The unordered store overlaps the wave's own pending DS write.
    ASSERT_EQ(b.raceCount(), writes ? 1 : 0);
    b.clearViolations();
    check(/*wave=*/0);
    EXPECT_EQ(b.raceCount(), 1);

    // Only the ordinary event completes and retires; the unordered access
    // still needs VMCNT. The new DS write overlaps the pending unordered store.
    b.clearViolations();
    b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
    b.barrier();
    ordinary(/*wave=*/0);
    check(/*wave=*/0);
    EXPECT_EQ(b.raceCount(), writes ? 2 : 1);

    // Completion makes the history safe for this wave, but other waves
    // must still see both events until a barrier retires them.
    b.clearViolations();
    b.waitcnt(/*wave=*/0, /*vmcnt=*/0, /*lgkmcnt=*/0);
    check(/*wave=*/0);
    ASSERT_FALSE(b.hasRace());
    check(/*wave=*/1);
    EXPECT_EQ(b.raceCount(), 2);

    b.clearViolations();
    b.barrier();
    check(/*wave=*/1);
    ASSERT_FALSE(b.hasRace());
    ordinary(/*wave=*/1);
    check(/*wave=*/0);
    EXPECT_EQ(b.raceCount(), 1);
  }
}

// ---- Direct-to-LDS (GlobalToLds) ----

TEST(RaceDetector, Dtl_CrossWaveRace) {
  // Wave 0 does DTL load to LDS, waitcnt, but no barrier.
  // Wave 1 reads LDS → RACE (WAVE_COMPLETE but not RETIRED).
  RaceTestBuilder b(/*numWaves=*/2);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0}, /*bytesPerLane=*/64);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4); // RACE
  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, Dtl_CrossWaveSafe) {
  // Same as above but with barrier → safe.
  RaceTestBuilder b(/*numWaves=*/2);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0}, /*bytesPerLane=*/64);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, Dtl_SameWaveMissingVmcntRace) {
  // Direct-to-LDS arrives through VMEM, so unlike an ordinary DS write the
  // owning wave must wait for vmcnt before reading the LDS bytes.
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0}, /*bytesPerLane=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, Dtl_SameWaveWithVmcntSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0}, /*bytesPerLane=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, Dtl_SameWavePartialVmcntRetiresOldest) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{16}, /*bytesPerLane=*/4, /*exec=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{64}, /*bytesPerLane=*/4, /*exec=*/1);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/1);

  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(64));
}

// ---- Tensor DMA (tensor_load_to_lds / tensor_store_from_lds) ----

TEST(RaceDetector, TensorDma_CrossWaveLoadRace) {
  // Wave 1 reads the destination of wave 0's tensor load with no wait or barrier.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_CrossWaveLoadWaitWithoutBarrierRace) {
  // tensorcnt completes the load for wave 0 only; other waves need a barrier.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_CrossWaveLoadSafe) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_SameWaveMissingTensorcntRace) {
  // Tensor DMA completes independently of DS, so the issuing wave must wait
  // for tensorcnt before reading the destination.
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(12));
}

TEST(RaceDetector, TensorDma_SameWaveWithTensorcntSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_OnlyTransferredRangesAreTracked) {
  // A padded tile leaves the padding bytes between its rows untouched.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 8}, {.address = 12, .bytes = 8}});
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/8, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/20, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/12, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(12));
}

// Partial waits retire by the completion class of each counter obligation; the
// event's own memory order is only compared with later accesses. Two tensor
// events with a TENSOR obligation complete in issue order whatever their memory
// order, and with an UNORDERED obligation they do not.
TEST(RaceDetector, TensorDma_PartialWaitsUseTheObligationClassNotTheEventOrder) {
  struct Case {
    MemoryOrderClass obligationClass;
    MemoryOrderClass eventOrder;
    EventStatus olderAfterWait;
  };
  // A completed event has LDS bytes, so the single-wave workgroup retires it.
  for (const Case c :
       {Case{MemoryOrderClass::TENSOR, MemoryOrderClass::UNORDERED, EventStatus::RETIRED},
        Case{MemoryOrderClass::UNORDERED, MemoryOrderClass::TENSOR, EventStatus::ACTIVE}}) {
    SCOPED_TRACE(c.olderAfterWait == EventStatus::RETIRED ? "TENSOR obligation"
                                                          : "UNORDERED obligation");
    std::vector<RaceViolation> violations;
    RaceDetector detector(
        1, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), /*ldsSizeBytes=*/64 * 1024);
    auto &wave = detector.getWaveRaceState(0);
    const std::array obligations{
        amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::TENSORCNT, c.obligationClass}};
    for (uint32_t address : {0u, 64u}) {
      const std::array ranges{LdsByteRange{.address = address, .bytes = 16}};
      wave.registerLdsRangeEvent(testInstruction(address), MemoryEventType::GLOBAL_TO_LDS, ranges,
                                 obligations, c.eventOrder);
    }
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::TENSORCNT, 1);
    wave.dispatch(wait);
    const auto &events = detector.events();
    EXPECT_EQ(events.status(EventId{0}), c.olderAfterWait);
    EXPECT_EQ(events.status(EventId{1}), EventStatus::ACTIVE);
  }
}

// A transfer without LDS bytes has nothing for another wave to conflict with,
// so once its wait completes it is trimmed without waiting for a barrier.
// Waited transfers in a loop without barriers must not accumulate.
TEST(RaceDetector, TensorDma_WaitedTransfersWithoutRangesDoNotAccumulate) {
  std::vector<RaceViolation> violations;
  RaceDetector detector(
      1, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
      counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), /*ldsSizeBytes=*/64 * 1024);
  auto &wave = detector.getWaveRaceState(0);
  const std::array obligations{amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::TENSORCNT,
                                                               MemoryOrderClass::TENSOR}};
  constexpr int kTransfers = 4096;
  for (int i = 0; i < kTransfers; ++i) {
    wave.registerLdsRangeEvent(testInstruction(i), MemoryEventType::LDS_TO_GLOBAL, {}, obligations,
                               MemoryOrderClass::TENSOR);
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::TENSORCNT, 0);
    wave.dispatch(wait);
  }
  EXPECT_EQ(detector.events().totalAllocated(), kTransfers);
  EXPECT_TRUE(wave.getBarrierPendingEvents().empty());
  // The registry trims in batches, so it holds at most two batches' worth.
  EXPECT_LT(detector.events().size(), 2000);
  EXPECT_TRUE(violations.empty());
}

// A waited transfer with LDS bytes is still visible to other waves until a
// barrier retires it.
TEST(RaceDetector, TensorDma_WaitedTransferWithRangesWaitsForABarrier) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  EXPECT_EQ(b.events().status(EventId{0}), EventStatus::WAVE_COMPLETE);
  b.barrier();
  EXPECT_EQ(b.events().status(EventId{0}), EventStatus::RETIRED);
}

TEST(RaceDetector, TensorDma_SameWavePartialTensorcntRetiresOldest) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 64, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(64));
}

TEST(RaceDetector, TensorDma_SameWavePartialTensorcntRetiresStoreAheadOfLoad) {
  // Loads and stores share one tensorcnt FIFO.
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/40, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
}

// Tensor DMA from one wave completes in issue order, but the ISA does not
// specify the relative timing of overlapping LDS reads and writes, so the
// detector conservatively reports a tensor load and a tensor store from the same
// wave that touch the same bytes, in either order, until s_wait_tensorcnt.
TEST(RaceDetector, TensorDma_SameWaveLoadOverwritingAPendingStoreSourceRaces) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 4, .bytes = 8}});
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_SameWaveStoreReadingAPendingLoadDestinationRaces) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 4, .bytes = 8}});
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_SameWaveOverlappingTransfersAfterTensorcntAreSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_SameWaveStoresOfTheSameTileAreSafe) {
  // Both only read the tile.
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_SameWaveLoadsOverTheSameTileRace) {
  // The detector treats tensor LDS accesses as unordered until a tensor wait.
  RaceTestBuilder builder(/*numWaves=*/1);
  builder.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  builder.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  EXPECT_TRUE(builder.hasRace());
  builder.clearViolations();
  builder.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  builder.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(builder.hasRace());
}

TEST(RaceDetector, TensorDma_SameWaveLoadsAfterTensorcntAreSafe) {
  RaceTestBuilder builder(/*numWaves=*/1);
  builder.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  builder.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  builder.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  EXPECT_FALSE(builder.hasRace());
  builder.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  builder.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(builder.hasRace());
}

TEST(RaceDetector, TensorDma_SameWaveDisjointTransfersAreSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 16, .bytes = 16}});
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_CrossWaveLoadThenStoreRace) {
  // Wave 1's store reads bytes wave 0's load may still be writing.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorStoreFromLds(/*wave=*/1, {{.address = 4, .bytes = 8}});
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_CrossWaveStoreThenLoadRace) {
  // Wave 1's load overwrites bytes wave 0's store may still be reading.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/1, {{.address = 4, .bytes = 8}});
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_CrossWaveStoreSourceOverwriteRace) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/40, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(40));
}

TEST(RaceDetector, TensorDma_CrossWaveStoreSourceOverwriteSafe) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.barrier();
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/40, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_StoreReadsPendingCrossWaveWriteRace) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/36, /*bytes=*/4);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  EXPECT_TRUE(b.hasLdsRace(36));
}

TEST(RaceDetector, TensorDma_LoadOverwritesPendingCrossWaveReadRace) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_LoadAfterCrossWaveReadRetiredSafe) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.waitcnt(/*wave=*/1, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.barrier();
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_StoreReadsSameWavePendingDsWriteRace) {
  // DS and tensor DMA complete independently, so the store needs a DS wait.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/36, /*bytes=*/4);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  EXPECT_TRUE(b.hasLdsRace(36));
}

TEST(RaceDetector, TensorDma_RaceIsReportedAtAByteBothAccessesTouch) {
  // The store reads bytes 0-127 but shares only bytes 120-123 with the DS
  // write, so the report names byte 120, not the start of the store.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/120, /*bytes=*/4);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 0, .bytes = 128}});
  EXPECT_TRUE(b.hasLdsRace(120));
  EXPECT_FALSE(b.hasLdsRace(0));
}

TEST(RaceDetector, TensorDma_StoreReadsSameWaveCompletedDsWriteSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/36, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_OtherCountersDoNotRetireTransfer) {
  // Only tensorcnt tracks tensor DMA.
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0, /*lgkmcnt=*/0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(12));
}

TEST(RaceDetector, TensorDma_TensorcntDoesNotRetireDsWrite) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/36, /*bytes=*/4);
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  EXPECT_TRUE(b.hasLdsRace(36));
}

TEST(RaceDetector, TensorDma_CrossWaveLoadBarrierWithoutTensorcntRace) {
  // A barrier retires only transfers that their wave has already waited for.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_CrossWaveStoreWaitWithoutBarrierRace) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/40, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(40));
}

TEST(RaceDetector, TensorDma_DoubleBufferedPartialWaitAndBarrier) {
  // Pipelined kernels wait for all but the newest transfer, then synchronize.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 64, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(64));
}

TEST(RaceDetector, TensorDma_LaterWaitNeedsAnotherBarrier) {
  // A barrier retires only transfers that were complete when it executed.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 64, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.barrier();
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(64));
  b.clearViolations();
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_DtlOverwritingPendingStoreSourceRace) {
  // Direct-to-LDS completes independently of tensor DMA, so overwriting a
  // pending store's source races until tensorcnt retires the store.
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{36}, /*bytesPerLane=*/4, /*exec=*/1);
  EXPECT_TRUE(b.hasLdsRace(36));
}

TEST(RaceDetector, TensorDma_DtlAfterStoreRetiredSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{36}, /*bytesPerLane=*/4, /*exec=*/1);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_StoreReadsSameWavePendingDtlRace) {
  // Direct-to-LDS completes on vmcnt, independently of tensor DMA.
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{32}, /*bytesPerLane=*/4, /*exec=*/1);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  EXPECT_TRUE(b.hasLdsRace(32));
}

TEST(RaceDetector, TensorDma_StoreReadsSameWaveCompletedDtlSafe) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{32}, /*bytesPerLane=*/4, /*exec=*/1);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  b.tensorStoreFromLds(/*wave=*/0, {{.address = 32, .bytes = 16}});
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_TransferWithoutRangesTakesATensorcntSlot) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_EachTransferWithoutRangesTakesOneTensorcntSlot) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {});
  b.tensorLoadToLds(/*wave=*/0, {});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/2);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_PartialWaitRetiresAnOlderTransferWithoutRanges) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(4));
}

TEST(RaceDetector, TensorDma_StoreWithoutRangesTakesATensorcntSlot) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorStoreFromLds(/*wave=*/0, {});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_TransferWithoutRangesConflictsWithNothing) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {});
  b.tensorStoreFromLds(/*wave=*/0, {});
  for (int wave : {0, 1}) {
    b.checkLdsRead(wave, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
    b.checkLdsWrite(wave, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  }
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, EmptyTransfersRetireOnTheirOwnWaitWithPeerWaves) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(0, {});
  b.tensorStoreFromLds(0, {});
  b.waitTensorcnt(0, 1);
  EXPECT_EQ(b.events().status(EventId{0}), EventStatus::RETIRED);
  EXPECT_EQ(b.events().status(EventId{1}), EventStatus::ACTIVE);
  b.waitTensorcnt(0, 0);
  EXPECT_EQ(b.events().status(EventId{1}), EventStatus::RETIRED);
}

TEST(RaceDetector, TensorDma_RetiredTransferWithoutRangesNoLongerCounts) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/0);
  // Without LDS bytes, the wait alone finishes the transfer; it needs no
  // barrier. Later loads alone could not show that, since they are newer.
  const EventId empty{0};
  ASSERT_EQ(b.events().totalAllocated(), 1);
  EXPECT_EQ(b.events().status(empty), EventStatus::RETIRED);
  b.barrier();
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {{.address = 64, .bytes = 16}});
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(64));
}

TEST(RaceDetector, TensorDma_UnwaitedTransferWithoutRangesKeepsItsSlotAcrossBarrier) {
  // A barrier retires only transfers that their wave has waited for, so the
  // unwaited transfer without ranges still holds the newest slot afterwards:
  // waiting for all but one completes the load before it. Had it lost its
  // slot, the load would still be pending and the read would race.
  RaceTestBuilder b(/*numWaves=*/1);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.tensorLoadToLds(/*wave=*/0, {});
  b.barrier();
  b.waitTensorcnt(/*wave=*/0, /*tensorcnt=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, TensorDma_RangeEdgesAreBytePrecise) {
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 16}});
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/15, /*bytes=*/1);
  EXPECT_TRUE(b.hasLdsRace(15));
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/14, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(14));
}

TEST(RaceDetector, TensorDma_RangeEndingMidElementTracksItsTailBytes) {
  // A range can end mid-element, as when an element straddles the end of the
  // wave's LDS allocation. Its trailing bytes are tracked, not rounded away.
  RaceTestBuilder b(/*numWaves=*/2);
  b.tensorLoadToLds(/*wave=*/0, {{.address = 0, .bytes = 6}});
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/2);
  EXPECT_TRUE(b.hasLdsRace(4));
}

// ---- Exec mask ----

TEST(RaceDetector, Exec_DirectToLdsTracksOnlyActiveLaneIntervals) {
  RaceTestBuilder b(/*numWaves=*/1);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{16}, /*bytesPerLane=*/4, /*exec=*/1);

  // globalToLds pads inactive lane addresses with zero. The explicit one-lane
  // exec mask must keep that padding out of the tracked LDS intervals.
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(16));
}

// ---- LDS additional patterns ----

TEST(RaceDetector, GlobalToLdsHonorsLaneMask) {
  RaceTestBuilder b(/*numWaves=*/2, /*waveSize=*/4);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 4, 8, 12}, /*bytesPerLane=*/4,
                /*exec=*/0x1);

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, LdsSameWave_MultiLaneReadOk) {
  // All lanes read same LDS byte after write+waitcnt → safe.
  // Multiple lanes reading same address is not a race.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/1, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/2, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_ScatterBroadcastOk) {
  // Each lane writes unique addr, waitcnt, then all read addr 0 → safe.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/1, /*addr=*/4, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/2, /*addr=*/8, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  // All lanes read from addr 0 (lane 0's write)
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/1, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/0, /*lane=*/2, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsSameWave_SeparateWritesToSameAddrAreOrdered) {
  // Each call issues a separate DS instruction, so these writes are ordered
  // even though the active lane differs between instructions.
  RaceTestBuilder b(/*numWaves=*/1);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/1, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/2, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

TEST(RaceDetector, LdsCrossWave_IrregularSizesAndOffsets) {
  // Exercises byte-count tracking with non-aligned, varying-size accesses
  // that may share or straddle count granularity boundaries.
  RaceTestBuilder b(/*numWaves=*/2);

  // Wave 0: irregular writes at odd offsets and sizes.
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/3, /*bytes=*/1);   // [3,4)
  b.ldsWrite(/*wave=*/0, /*lane=*/1, /*addr=*/7, /*bytes=*/3);   // [7,10)
  b.ldsWrite(/*wave=*/0, /*lane=*/2, /*addr=*/15, /*bytes=*/6);  // [15,21)
  b.ldsWrite(/*wave=*/0, /*lane=*/3, /*addr=*/100, /*bytes=*/2); // [100,102)
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  // No barrier: cross-wave reads should detect races.

  // Wave 1 reads that overlap written ranges — should race.
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/3,
                 /*bytes=*/1); // [3,4) ∩ [3,4)
  EXPECT_TRUE(b.hasLdsRace(3));
  b.clearViolations();

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/8,
                 /*bytes=*/1); // [8,9) ∩ [7,10)
  EXPECT_TRUE(b.hasLdsRace(8));
  b.clearViolations();

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/17,
                 /*bytes=*/2); // [17,19) ∩ [15,21)
  EXPECT_TRUE(b.hasLdsRace(17));
  b.clearViolations();

  // Reads that are adjacent but don't overlap — should be safe.
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/2,
                 /*bytes=*/1); // [2,3) ∩ [3,4) = ∅
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/10,
                 /*bytes=*/5); // [10,15) ∩ [15,21) = ∅
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/21,
                 /*bytes=*/4); // [21,25) ∩ [15,21) = ∅
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/102,
                 /*bytes=*/8); // [102,110) ∩ [100,102) = ∅
  EXPECT_FALSE(b.hasRace());

  // After barrier, everything should be safe.
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/3, /*bytes=*/1); // [3,4)
  EXPECT_FALSE(b.hasRace());

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/15, /*bytes=*/6); // [15,21)
  EXPECT_FALSE(b.hasRace());
}

// ---- Cross-wave exec mask tests ----
//
// Two waves, each doing 4 partial-exec LDS writes to different regions,
// then cross-wave reads. The lgkmcnt values control how many writes are
// drained before each barrier.
//
// Wave 0 writes: [0,64), [64,128), [128,192), [192,256)  (4 writes, lanes 0-15
// each) Wave 1 writes: [256,320), [320,384), [384,448), [448,512) After
// barrier, each wave reads the other's region.
//
// Ported from: ExecMask_CrossWave_Correct_2_0 and variants.

// Helper: set up 2-wave cross-wave exec mask test.
// Each wave does 4 LDS writes with partial exec, then waitcnt(lgkmcnt1),
// barrier, cross-wave read, optionally waitcnt(lgkmcnt2) + barrier2, then
// second cross-wave read.
// Each wave does 4 LDS writes to distinct addresses. lgkmcnt controls how
// many are drained before the barrier. Cross-wave reads then check whether
// the barrier retired enough events.
static void crossWaveExecTest(int lgkmcnt1, int lgkmcnt2, bool barrier1, bool barrier2,
                              bool expectFirstReadRace, bool expectSecondReadRace) {
  RaceTestBuilder b(/*numWaves=*/2);

  // Wave 0: 4 writes to addrs 0, 4, 8, 12
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/4, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/8, /*bytes=*/4);
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/12, /*bytes=*/4);

  // Wave 1: 4 writes to addrs 256, 260, 264, 268
  b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/256, /*bytes=*/4);
  b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/260, /*bytes=*/4);
  b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/264, /*bytes=*/4);
  b.ldsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/268, /*bytes=*/4);

  // Both waves: waitcnt lgkmcnt1
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/lgkmcnt1);
  b.waitcnt(/*wave=*/1, /*vmcnt=*/-1, /*lgkmcnt=*/lgkmcnt1);

  if (barrier1) {
    b.barrier();
  }

  // Cross-wave read: wave 0 reads wave 1's addr 260 (2nd write).
  // With lgkmcnt(N), the (4-N) oldest writes are drained. Addr 260 (2nd)
  // is safe only if lgkmcnt <= 2 (drain at least 2 oldest) + barrier.
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/260, /*bytes=*/4);
  EXPECT_EQ(b.hasRace(), expectFirstReadRace);
  b.clearViolations();

  if (lgkmcnt2 >= 0) {
    b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/lgkmcnt2);
    b.waitcnt(/*wave=*/1, /*vmcnt=*/-1, /*lgkmcnt=*/lgkmcnt2);
  }

  if (barrier2) {
    b.barrier();
  }

  // Cross-wave read: wave 0 reads wave 1's addr 264
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/264, /*bytes=*/4);
  EXPECT_EQ(b.hasRace(), expectSecondReadRace);
}

TEST(RaceDetector, Exec_CrossWaveCorrect) {
  // lgkmcnt(2): drain 2 oldest writes, barrier flushes them.
  // lgkmcnt(0): drain remaining, barrier flushes. All safe.
  crossWaveExecTest(/*lgkmcnt1=*/2, /*lgkmcnt2=*/0,
                    /*barrier1=*/true, /*barrier2=*/true,
                    /*expectFirstReadRace=*/false,
                    /*expectSecondReadRace=*/false);
}

TEST(RaceDetector, Exec_CrossWaveOverRetire00) {
  // lgkmcnt(0): all 4 writes drained before barrier 1. Conservative but safe.
  crossWaveExecTest(/*lgkmcnt1=*/0, /*lgkmcnt2=*/0,
                    /*barrier1=*/true, /*barrier2=*/true,
                    /*expectFirstReadRace=*/false,
                    /*expectSecondReadRace=*/false);
}

TEST(RaceDetector, Exec_CrossWaveOverRetire11) {
  // lgkmcnt(1): drain 3 of 4 writes each time. Safe.
  crossWaveExecTest(/*lgkmcnt1=*/1, /*lgkmcnt2=*/1,
                    /*barrier1=*/true, /*barrier2=*/true,
                    /*expectFirstReadRace=*/false,
                    /*expectSecondReadRace=*/false);
}

TEST(RaceDetector, Exec_CrossWaveUnderRetire30) {
  // lgkmcnt(3): only drain 1 of 4, barrier flushes only that 1.
  // First cross-wave read hits unflushed writes → RACE.
  // Second read after lgkmcnt(0)+barrier → safe.
  crossWaveExecTest(/*lgkmcnt1=*/3, /*lgkmcnt2=*/0,
                    /*barrier1=*/true, /*barrier2=*/true,
                    /*expectFirstReadRace=*/true,
                    /*expectSecondReadRace=*/false);
}

TEST(RaceDetector, Exec_CrossWaveUnderRetire22) {
  // lgkmcnt(2): drain 2 oldest (256,260), barrier flushes those 2.
  // First read at 260 → safe (was drained+flushed).
  // 2 remain (264,268). Second lgkmcnt(2) is noop (already ≤2).
  // Barrier2 flushes nothing new. Second read at 264 → RACE.
  crossWaveExecTest(/*lgkmcnt1=*/2, /*lgkmcnt2=*/2,
                    /*barrier1=*/true, /*barrier2=*/true,
                    /*expectFirstReadRace=*/false,
                    /*expectSecondReadRace=*/true);
}

TEST(RaceDetector, Exec_CrossWaveMissingBarrier1) {
  // No first barrier → cross-wave read hits WAVE_COMPLETE events → RACE.
  crossWaveExecTest(/*lgkmcnt1=*/2, /*lgkmcnt2=*/0,
                    /*barrier1=*/false, /*barrier2=*/true,
                    /*expectFirstReadRace=*/true,
                    /*expectSecondReadRace=*/false);
}

TEST(RaceDetector, Exec_CrossWaveMissingBarrier2) {
  // lgkmcnt(2) + barrier1 flushes 2 oldest (256,260).
  // First read at 260 → safe. lgkmcnt(0) drains remaining 2 (264,268)
  // but no barrier2 → WAVE_COMPLETE not RETIRED → second read RACE.
  crossWaveExecTest(/*lgkmcnt1=*/2, /*lgkmcnt2=*/0,
                    /*barrier1=*/true, /*barrier2=*/false,
                    /*expectFirstReadRace=*/false,
                    /*expectSecondReadRace=*/true);
}

// ---- DTL multi-lane ----

TEST(RaceDetector, Dtl_MultiLane_CrossWaveRace) {
  // DTL with 4 active lanes, each writing 16 bytes to different LDS offsets.
  // Cross-wave read to lane 2's region should detect the race.
  RaceTestBuilder b(/*numWaves=*/2);
  // Wave 0: DTL load, lanes 0-3 active, each gets 16 bytes.
  // Lane 0 → LDS[0..16), lane 1 → LDS[16..32), lane 2 → LDS[32..48), lane 3 →
  // LDS[48..64)
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 16, 32, 48},
                /*bytesPerLane=*/16, /*exec=*/0xF);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  // No barrier — cross-wave read should race.
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/32,
                 /*bytes=*/4); // lane 2's region
  EXPECT_TRUE(b.hasLdsRace(32));
}

TEST(RaceDetector, Dtl_MultiLane_CrossWaveSafeWithBarrier) {
  // Same as above but with barrier → all lanes' regions safe.
  RaceTestBuilder b(/*numWaves=*/2);
  b.globalToLds(/*wave=*/0, {0, 16, 32, 48}, /*bytesPerLane=*/16, /*exec=*/0xF);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/32, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/48, /*bytes=*/4);
  EXPECT_FALSE(b.hasRace());
}

// ---- Direct-to-LDS: lane addresses, write/write, async loads ----
//
// A direct-to-LDS load writes one range per active lane, at that lane's own
// LDS address, and is one event for the instruction. The gfx1250 forms are the
// async loads and the cluster loads, both on ASYNCcnt (CDNA5 ISA 10.7, 10.8).

namespace {

constexpr auto kAsynccnt = amdgpu::WaitCounterType::ASYNCCNT;
constexpr auto kDscnt = amdgpu::WaitCounterType::DSCNT;

/// Two wave32 waves on the gfx1250 counters.
RaceTestBuilder makeAsyncDtlTest(int numWaves = 2, bool checkLdsWaw = true) {
  return RaceTestBuilder(numWaves, /*vgprs=*/8, /*sgprs=*/8, /*waveSize=*/32, Dim3d(0),
                         counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5), checkLdsWaw);
}

enum class LdsRaceKind { Raw, War, Waw };

/// The kind of an LDS violation: a read against a pending write (RAW), or a
/// write against a pending read (WAR) or a pending write (WAW).
LdsRaceKind ldsRaceKind(const RaceTestBuilder &b, const RaceViolation &violation) {
  if (!violation.isWrite) {
    return LdsRaceKind::Raw;
  }
  return b.events().writesLds(violation.conflictingEvent) ? LdsRaceKind::Waw : LdsRaceKind::War;
}

/// Expect exactly one violation: an LDS race of `kind` at byte `addr`,
/// reported by `wave` at `lane`.
void expectOneLdsRace(const RaceTestBuilder &b, LdsRaceKind kind, int addr, int wave, int lane) {
  ASSERT_EQ(b.raceCount(), 1);
  const RaceViolation &violation = b.violations().front();
  EXPECT_EQ(violation.space, RaceViolation::Space::LDS);
  EXPECT_EQ(violation.index, addr);
  EXPECT_EQ(violation.wave, wave);
  EXPECT_EQ(violation.lane, lane);
  EXPECT_EQ(ldsRaceKind(b, violation), kind);
}

/// The intervals of `event`, as {start, end} pairs.
std::vector<std::pair<int, int>> ldsIntervalsOf(const RaceTestBuilder &b, EventId event) {
  std::vector<std::pair<int, int>> intervals;
  for (const Interval &interval : b.events().ldsIntervals(event)) {
    intervals.emplace_back(interval.start, interval.end);
  }
  return intervals;
}

} // namespace

TEST(RaceDetector, Dtl_ScatteredLanesLeaveGapsUntouched) {
  // Lanes write every other dword. The dwords between them are not written,
  // so another wave may read them with no barrier.
  RaceTestBuilder b = makeAsyncDtlTest();
  b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 8, 16, 24}, /*bytesPerLane=*/4, /*exec=*/0xF);
  for (int gap : {4, 12, 20, 28}) {
    b.checkLdsRead(/*wave=*/1, /*lane=*/0, gap, /*bytes=*/4);
  }
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, Dtl_ScatteredLanesEachLaneIsTracked) {
  for (int written : {0, 8, 16, 24}) {
    SCOPED_TRACE(written);
    RaceTestBuilder b = makeAsyncDtlTest();
    b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 8, 16, 24}, /*bytesPerLane=*/4, /*exec=*/0xF);
    b.checkLdsRead(/*wave=*/1, /*lane=*/7, written, /*bytes=*/4);
    expectOneLdsRace(b, LdsRaceKind::Raw, written, /*wave=*/1, /*lane=*/7);
  }
}

TEST(RaceDetector, Dtl_UnsortedLaneAddresses) {
  // Lane order does not have to follow address order.
  RaceTestBuilder b = makeAsyncDtlTest();
  const EventId load = b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{24, 0, 16, 8},
                                          /*bytesPerLane=*/4, /*exec=*/0xF);
  const std::vector<std::pair<int, int>> expected{{0, 4}, {8, 12}, {16, 20}, {24, 28}};
  EXPECT_EQ(ldsIntervalsOf(b, load), expected);
  for (int gap : {4, 12, 20, 28}) {
    b.checkLdsRead(/*wave=*/1, /*lane=*/0, gap, /*bytes=*/4);
  }
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/24, /*bytes=*/4);
  expectOneLdsRace(b, LdsRaceKind::Raw, /*addr=*/24, /*wave=*/1, /*lane=*/0);
}

TEST(RaceDetector, Dtl_OverlappingLanesAreOneInterval) {
  // Two lanes at addresses 0 and 2 write bytes [0, 6) between them.
  RaceTestBuilder b = makeAsyncDtlTest();
  const EventId load =
      b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 2}, /*bytesPerLane=*/4, /*exec=*/0x3);
  const std::vector<std::pair<int, int>> expected{{0, 6}};
  EXPECT_EQ(ldsIntervalsOf(b, load), expected);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/6, /*bytes=*/1);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/5, /*bytes=*/1);
  expectOneLdsRace(b, LdsRaceKind::Raw, /*addr=*/5, /*wave=*/1, /*lane=*/0);
}

TEST(RaceDetector, Dtl_OneEventPerInstruction) {
  // A load is one event however many lanes it writes, and holds one ASYNCcnt
  // slot. Adjacent lanes merge into one interval.
  RaceTestBuilder b = makeAsyncDtlTest();
  std::vector<uint32_t> addresses(32);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    addresses[lane] = 256 + 4 * lane;
  }
  const EventId load = b.asyncGlobalToLds(/*wave=*/0, addresses, /*bytesPerLane=*/4, b.allLanes());
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  const std::vector<std::pair<int, int>> expected{{256, 384}};
  EXPECT_EQ(ldsIntervalsOf(b, load), expected);
  EXPECT_EQ(b.events().pendingCounterIncrement(load, kAsynccnt), 1);

  b.waitCounter(/*wave=*/0, kAsynccnt, /*threshold=*/0);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.barrierPendingEventCount(/*wave=*/0), 1u);
  b.barrier();
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(/*wave=*/0), 0u);
}

TEST(RaceDetector, Dtl_LaneOutOfRangeIsNotTracked) {
  // The builder's LDS is 64 KiB. Lane 0 is past its end, lane 1 straddles the
  // end, and lane 2 is the last dword inside. A lane that does not fit writes
  // nothing.
  constexpr uint32_t kLdsBytes = 64 * 1024;
  RaceTestBuilder b = makeAsyncDtlTest();
  const EventId load =
      b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{kLdsBytes, kLdsBytes - 2, kLdsBytes - 8},
                         /*bytesPerLane=*/4, /*exec=*/0x7);
  const std::vector<std::pair<int, int>> expected{{kLdsBytes - 8, kLdsBytes - 4}};
  EXPECT_EQ(ldsIntervalsOf(b, load), expected);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/kLdsBytes - 4, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/kLdsBytes - 8, /*bytes=*/4);
  expectOneLdsRace(b, LdsRaceKind::Raw, /*addr=*/kLdsBytes - 8, /*wave=*/1, /*lane=*/0);
}

TEST(RaceDetector, Dtl_NoLaneWritten) {
  // A load with EXEC zero writes no LDS byte and still takes its ASYNCcnt
  // slot, in issue order with the wave's other async loads (CDNA5 ISA 10.8):
  // s_wait_asynccnt 1 completes the older load and not the empty one.
  RaceTestBuilder b = makeAsyncDtlTest();
  const EventId older =
      b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{64}, /*bytesPerLane=*/4, /*exec=*/0x1);
  const EventId empty =
      b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{128}, /*bytesPerLane=*/4, /*exec=*/0);
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(ldsIntervalsOf(b, empty), (std::vector<std::pair<int, int>>{}));
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.events().pendingCounterIncrement(empty, kAsynccnt), 1);

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/128, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);

  b.waitCounter(/*wave=*/0, kAsynccnt, /*threshold=*/1);
  EXPECT_TRUE(b.events().ldsAccessComplete(older));
  EXPECT_EQ(b.events().pendingCounterIncrement(empty, kAsynccnt), 1);
}

TEST(RaceDetector, Dtl_SameWaveVmcntLoadsToTheSameBytes) {
  // Two direct-to-LDS loads on VMcnt from one wave are in one completion
  // class, so the second is ordered after the first and is not a WAW.
  RaceTestBuilder b(/*numWaves=*/2, /*vgprs=*/4, /*sgprs=*/4, /*waveSize=*/4);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 4, 8, 12}, /*bytesPerLane=*/4);
  b.globalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 4, 8, 12}, /*bytesPerLane=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, Dtl_AsyncSameWaveWaw) {
  // A pair of async loads may write LDS out of order (CDNA5 ISA 10.8), so a
  // wave's second load to the same bytes is a WAW until s_wait_asynccnt
  // completes the first.
  for (bool wait : {false, true}) {
    SCOPED_TRACE(wait);
    RaceTestBuilder b = makeAsyncDtlTest();
    b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 4}, /*bytesPerLane=*/4, /*exec=*/0x3);
    if (wait) {
      b.waitCounter(/*wave=*/0, kAsynccnt, /*threshold=*/0);
    }
    // Only lane 1 of the second load overlaps the first.
    b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{32, 4}, /*bytesPerLane=*/4, /*exec=*/0x3);
    if (wait) {
      EXPECT_EQ(b.raceCount(), 0);
    } else {
      expectOneLdsRace(b, LdsRaceKind::Waw, /*addr=*/4, /*wave=*/0, /*lane=*/1);
    }
  }
}

TEST(RaceDetector, Dtl_AsyncCrossWaveWaw) {
  // Two waves' async loads to the same bytes are a WAW until the first wave
  // has waited and a barrier orders its load for the second.
  enum class Sync { None, WaitOnly, WaitAndBarrier };
  for (Sync sync : {Sync::None, Sync::WaitOnly, Sync::WaitAndBarrier}) {
    SCOPED_TRACE(static_cast<int>(sync));
    RaceTestBuilder b = makeAsyncDtlTest();
    b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0, 4}, /*bytesPerLane=*/4, /*exec=*/0x3);
    if (sync != Sync::None) {
      b.waitCounter(/*wave=*/0, kAsynccnt, /*threshold=*/0);
    }
    if (sync == Sync::WaitAndBarrier) {
      b.barrier();
    }
    b.asyncGlobalToLds(/*wave=*/1, /*ldsAddrs=*/{32, 36, 4}, /*bytesPerLane=*/4, /*exec=*/0x7);
    if (sync == Sync::WaitAndBarrier) {
      EXPECT_EQ(b.raceCount(), 0);
    } else {
      expectOneLdsRace(b, LdsRaceKind::Waw, /*addr=*/4, /*wave=*/1, /*lane=*/2);
    }
  }
}

TEST(RaceDetector, Dtl_AsyncWawIsNotReportedWithoutLdsWaw) {
  RaceTestBuilder b = makeAsyncDtlTest(/*numWaves=*/2, /*checkLdsWaw=*/false);
  b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0}, /*bytesPerLane=*/4, /*exec=*/0x1);
  b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{0}, /*bytesPerLane=*/4, /*exec=*/0x1);
  b.asyncGlobalToLds(/*wave=*/1, /*ldsAddrs=*/{0}, /*bytesPerLane=*/4, /*exec=*/0x1);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, Dtl_AsyncOverPendingReadOfAnotherWave) {
  // Wave 1's DS read of lane 2's bytes is pending when wave 0's load writes
  // them: a WAR at lane 2. Once wave 1 has waited and a barrier orders the
  // read, the load is safe.
  for (bool ordered : {false, true}) {
    SCOPED_TRACE(ordered);
    RaceTestBuilder b = makeAsyncDtlTest();
    b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/72, /*bytes=*/4, /*vgprDst=*/0, /*byteMask=*/0xF,
              kDscnt);
    if (ordered) {
      b.waitDscnt(/*wave=*/1, /*dscnt=*/0);
      b.barrier();
    }
    b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{64, 68, 72, 76}, /*bytesPerLane=*/4,
                       /*exec=*/0xF);
    if (ordered) {
      EXPECT_EQ(b.raceCount(), 0);
    } else {
      expectOneLdsRace(b, LdsRaceKind::War, /*addr=*/72, /*wave=*/0, /*lane=*/2);
    }
  }
}

TEST(RaceDetector, Dtl_AsyncReadOfTheDestination) {
  // The shader checks that an async load has completed with s_wait_asynccnt
  // (CDNA5 ISA 10.8), which only the issuing wave can do. The detector
  // requires that wait of the issuing wave before it reads the destination,
  // and of another wave the issuing wave's wait and then a barrier.
  struct Case {
    bool wait;
    bool barrier;
    int reader;
    bool races;
  };
  for (const Case &c :
       {Case{false, false, 0, true}, Case{true, false, 0, false}, Case{false, false, 1, true},
        Case{true, false, 1, true}, Case{false, true, 1, true}, Case{true, true, 1, false}}) {
    SCOPED_TRACE(testing::Message()
                 << "wait=" << c.wait << " barrier=" << c.barrier << " reader=" << c.reader);
    RaceTestBuilder b = makeAsyncDtlTest();
    b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{64, 68}, /*bytesPerLane=*/4, /*exec=*/0x3);
    if (c.wait) {
      b.waitCounter(/*wave=*/0, kAsynccnt, /*threshold=*/0);
    }
    if (c.barrier) {
      b.barrier();
    }
    b.checkLdsRead(c.reader, /*lane=*/5, /*addr=*/68, /*bytes=*/4);
    if (c.races) {
      expectOneLdsRace(b, LdsRaceKind::Raw, /*addr=*/68, c.reader, /*lane=*/5);
    } else {
      EXPECT_EQ(b.raceCount(), 0);
    }
  }
}

TEST(RaceDetector, Dtl_AsyncPartialWaitCompletesTheOlder) {
  // Async loads return done in order (CDNA5 ISA 10.8), so s_wait_asynccnt 1
  // completes the older of two loads.
  RaceTestBuilder b = makeAsyncDtlTest(/*numWaves=*/1);
  b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{16}, /*bytesPerLane=*/4, /*exec=*/0x1);
  b.asyncGlobalToLds(/*wave=*/0, /*ldsAddrs=*/{64}, /*bytesPerLane=*/4, /*exec=*/0x1);
  b.waitCounter(/*wave=*/0, kAsynccnt, /*threshold=*/1);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/16, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, /*addr=*/64, /*bytes=*/4);
  expectOneLdsRace(b, LdsRaceKind::Raw, /*addr=*/64, /*wave=*/0, /*lane=*/0);
}

namespace {

/// A pending LDS access for a four-lane load to race with. The load's lanes
/// write [64, 68), [72, 76), [80, 84) and [96, 100).
struct LaneWriteCase {
  enum class Pending {
    None,
    DsRead, ///< A DS read of `bytes` bytes at `addr`.
    /// The same read, completed by its wave's s_wait_dscnt. No barrier has
    /// released it, so it is still pending for the other waves.
    WaitedDsRead,
    AsyncLoad, ///< Another async load, writing `bytes` bytes at `addr`.
    /// A tensor load elsewhere whose completion arrives at the barrier cell
    /// at `addr`: the cell is a read attached to the transfer's event.
    TensorArriveCell,
  };
  const char *name;
  Pending pending;
  int owner; ///< The wave whose access is pending.
  int addr;
  int bytes;
  /// The {lane, byte} of each race the load reports, in order.
  std::vector<std::pair<int, int>> races;
};

const std::vector<uint32_t> kLaneWriteAddresses{64, 72, 80, 96};
constexpr uint64_t kLaneWriteExec = 0xF;

const std::vector<LaneWriteCase> kLaneWriteCases{
    {"nothing pending", LaneWriteCase::Pending::None, 1, 0, 0, {}},
    {"read under lane 2", LaneWriteCase::Pending::DsRead, 1, 80, 4, {{2, 80}}},
    {"write under lane 3", LaneWriteCase::Pending::AsyncLoad, 1, 96, 4, {{3, 96}}},
    {"own async write under lane 1", LaneWriteCase::Pending::AsyncLoad, 0, 72, 4, {{1, 72}}},
    {"read of one byte of lane 0", LaneWriteCase::Pending::DsRead, 1, 67, 1, {{0, 67}}},
    {"read spanning lanes 0 and 1", LaneWriteCase::Pending::DsRead, 1, 66, 8, {{0, 66}, {1, 72}}},
    {"read in the gap after lane 0, same 16-byte chunk",
     LaneWriteCase::Pending::DsRead,
     1,
     68,
     4,
     {}},
    {"write in the gap after lane 2, same 16-byte chunk",
     LaneWriteCase::Pending::AsyncLoad,
     1,
     84,
     12,
     {}},
    {"read in another chunk", LaneWriteCase::Pending::DsRead, 1, 128, 4, {}},
    {"waited read under lane 2, no barrier",
     LaneWriteCase::Pending::WaitedDsRead,
     1,
     80,
     4,
     {{2, 80}}},
    {"waited read in the gap after lane 0", LaneWriteCase::Pending::WaitedDsRead, 1, 68, 4, {}},
    // A barrier cell is 8 bytes (CDNA5 ISA 11.2.2): [80, 88) holds lane 2's
    // dword, and [104, 112) is beside lane 3's, in its 16-byte chunk.
    {"tensor arrival's cell under lane 2",
     LaneWriteCase::Pending::TensorArriveCell,
     1,
     80,
     8,
     {{2, 80}}},
    {"tensor arrival's cell beside lane 3, same 16-byte chunk",
     LaneWriteCase::Pending::TensorArriveCell,
     1,
     104,
     8,
     {}},
};

/// Issue the case's pending access.
void issuePendingAccess(RaceTestBuilder &b, const LaneWriteCase &c) {
  switch (c.pending) {
  case LaneWriteCase::Pending::None:
    break;
  case LaneWriteCase::Pending::DsRead:
    b.ldsRead(c.owner, /*lane=*/0, c.addr, c.bytes, /*vgprDst=*/0, /*byteMask=*/0xF, kDscnt);
    break;
  case LaneWriteCase::Pending::WaitedDsRead:
    b.ldsRead(c.owner, /*lane=*/0, c.addr, c.bytes, /*vgprDst=*/0, /*byteMask=*/0xF, kDscnt);
    b.waitCounter(c.owner, kDscnt, /*threshold=*/0);
    break;
  case LaneWriteCase::Pending::AsyncLoad:
    b.asyncGlobalToLds(c.owner, {static_cast<uint32_t>(c.addr)}, c.bytes, /*exec=*/0x1);
    break;
  case LaneWriteCase::Pending::TensorArriveCell:
    // The transfer's own bytes are away from every lane of the load.
    b.tensorLoadToLds(c.owner, {{.address = 200, .bytes = 4}});
    b.cellArrive(c.owner, c.addr, BarrierCellArrival::Tensor, /*completes=*/true);
    break;
  }
}

} // namespace

TEST(RaceDetector, Dtl_InstructionWideCheckAgreesWithTheLaneChecks) {
  // RaceDetector::mayWriteConflict() over a load's merged lane ranges, asked
  // with an async load's two order classes, must say a direction can conflict
  // exactly when a lane's own check in that direction reports a race, so that
  // a false answer can stand in for every lane's check.
  for (const LaneWriteCase &c : kLaneWriteCases) {
    SCOPED_TRACE(c.name);
    RaceTestBuilder b = makeAsyncDtlTest();
    issuePendingAccess(b, c);
    ASSERT_EQ(b.raceCount(), 0);

    const IntervalSet intervals =
        b.directToLdsIntervals(kLaneWriteAddresses, /*bytesPerLane=*/4, kLaneWriteExec);
    const RaceDetector::WriteConflicts conflicts = b.detector().mayWriteConflict(
        intervals, WaveId{0}, MemoryOrderClass::ASYNC_LOAD, MemoryOrderClass::UNORDERED);
    const bool pendingWrite = c.pending == LaneWriteCase::Pending::AsyncLoad;
    const bool attachedRead = c.pending == LaneWriteCase::Pending::TensorArriveCell;
    EXPECT_EQ(conflicts.withReads, !c.races.empty() && !pendingWrite);
    EXPECT_EQ(conflicts.withWrites, !c.races.empty() && pendingWrite);

    b.asyncGlobalToLds(/*wave=*/0, kLaneWriteAddresses, /*bytesPerLane=*/4, kLaneWriteExec);
    std::vector<std::pair<int, int>> races;
    for (const RaceViolation &violation : b.violations()) {
      races.emplace_back(violation.lane, violation.index);
      EXPECT_EQ(violation.space, RaceViolation::Space::LDS);
      EXPECT_EQ(violation.wave, 0);
      // A race with the arrival's cell names the transfer's event and says
      // which of its bytes conflict; the others are told apart by their event.
      EXPECT_EQ(violation.conflictsWithBarrierArrive, attachedRead);
      if (!attachedRead) {
        EXPECT_EQ(ldsRaceKind(b, violation), pendingWrite ? LdsRaceKind::Waw : LdsRaceKind::War);
      }
    }
    EXPECT_EQ(races, c.races);
  }
}

TEST(RaceDetector, Dtl_LaneWritesReportWhatTheUnconditionalLaneChecksReport) {
  // The instruction-wide check only skips work: validateLaneWrites() raises
  // the violations that validateWrite(), which checks a lane unconditionally,
  // raises for each lane in turn. Both are asked in one order class, VMEM,
  // as a VMcnt direct-to-LDS load is checked; the two differ only in the
  // order of the violations, since validateWrite() checks one lane's reads
  // and writes before the next lane's.
  // Byte, lane, kind, and whether the conflict is with an arrival's cell.
  using Violation = std::tuple<int, int, LdsRaceKind, bool>;
  const auto violationsOf = [](const RaceTestBuilder &b) {
    std::vector<Violation> violations;
    for (const RaceViolation &violation : b.violations()) {
      violations.emplace_back(violation.index, violation.lane, ldsRaceKind(b, violation),
                              violation.conflictsWithBarrierArrive);
    }
    std::ranges::sort(violations);
    return violations;
  };
  for (const LaneWriteCase &c : kLaneWriteCases) {
    SCOPED_TRACE(c.name);
    RaceTestBuilder perLane = makeAsyncDtlTest();
    issuePendingAccess(perLane, c);
    for (size_t lane = 0; lane < kLaneWriteAddresses.size(); ++lane) {
      perLane.checkLdsWrite(/*wave=*/0, static_cast<int>(lane),
                            static_cast<int>(kLaneWriteAddresses[lane]), /*bytes=*/4,
                            MemoryOrderClass::VMEM);
    }

    RaceTestBuilder instructionWide = makeAsyncDtlTest();
    issuePendingAccess(instructionWide, c);
    // Only the violations are compared; the intervals are not registered.
    (void)instructionWide.detector().validateLaneWrites(
        instructionWide.directToLdsLaneWrites(kLaneWriteAddresses, /*bytesPerLane=*/4,
                                              kLaneWriteExec),
        WaveId{0}, MemoryOrderClass::VMEM, MemoryOrderClass::VMEM);

    EXPECT_EQ(violationsOf(instructionWide).size(), c.races.size());
    EXPECT_EQ(violationsOf(instructionWide), violationsOf(perLane));
  }
}

TEST(RaceDetector, Dtl_WriteConflictsInOneClassAreWhatMayConflictReports) {
  // With one order class for both directions, the two members of
  // mayWriteConflict() are what mayConflict() ORs together for a write.
  for (const LaneWriteCase &c : kLaneWriteCases) {
    SCOPED_TRACE(c.name);
    RaceTestBuilder b = makeAsyncDtlTest();
    issuePendingAccess(b, c);
    const IntervalSet intervals =
        b.directToLdsIntervals(kLaneWriteAddresses, /*bytesPerLane=*/4, kLaneWriteExec);
    for (MemoryOrderClass order :
         {MemoryOrderClass::VMEM, MemoryOrderClass::ASYNC_LOAD, MemoryOrderClass::UNORDERED}) {
      SCOPED_TRACE(static_cast<int>(order));
      const RaceDetector::WriteConflicts conflicts =
          b.detector().mayWriteConflict(intervals, WaveId{0}, order, order);
      EXPECT_EQ(b.detector().mayConflict(intervals, WaveId{0}, /*isWrite=*/true, order),
                conflicts.withReads || conflicts.withWrites);
    }
  }
}

TEST(RaceDetector, Dtl_LaneWritesCheckEveryLanesReadsBeforeAnyLanesWrites) {
  // A pending write under lane 1 and a pending read under lane 3. The read
  // conflict is raised first although its lane is the later one, so the one
  // conflict the plugin reports for the instruction is the write-after-read.
  RaceTestBuilder b = makeAsyncDtlTest();
  b.asyncGlobalToLds(/*wave=*/1, /*ldsAddrs=*/{72}, /*bytesPerLane=*/4, /*exec=*/0x1);
  b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/96, /*bytes=*/4, /*vgprDst=*/0, /*byteMask=*/0xF,
            kDscnt);
  ASSERT_EQ(b.raceCount(), 0);

  const RaceDetector::WriteConflicts conflicts = b.detector().mayWriteConflict(
      b.directToLdsIntervals(kLaneWriteAddresses, /*bytesPerLane=*/4, kLaneWriteExec), WaveId{0},
      MemoryOrderClass::ASYNC_LOAD, MemoryOrderClass::UNORDERED);
  EXPECT_TRUE(conflicts.withReads);
  EXPECT_TRUE(conflicts.withWrites);

  b.asyncGlobalToLds(/*wave=*/0, kLaneWriteAddresses, /*bytesPerLane=*/4, kLaneWriteExec);
  ASSERT_EQ(b.raceCount(), 2);
  EXPECT_EQ(b.violations()[0].lane, 3);
  EXPECT_EQ(b.violations()[0].index, 96);
  EXPECT_EQ(ldsRaceKind(b, b.violations()[0]), LdsRaceKind::War);
  EXPECT_EQ(b.violations()[1].lane, 1);
  EXPECT_EQ(b.violations()[1].index, 72);
  EXPECT_EQ(ldsRaceKind(b, b.violations()[1]), LdsRaceKind::Waw);
}

TEST(RaceDetector, Dtl_InstructionWideCheckFollowsLdsWaw) {
  // Without LDS WAW checking a pending write cannot conflict with a load, and
  // the instruction-wide check says so; a pending read still does.
  RaceTestBuilder b = makeAsyncDtlTest(/*numWaves=*/2, /*checkLdsWaw=*/false);
  b.asyncGlobalToLds(/*wave=*/1, /*ldsAddrs=*/{64}, /*bytesPerLane=*/4, /*exec=*/0x1);
  const IntervalSet intervals = b.directToLdsIntervals({64, 72}, /*bytesPerLane=*/4, /*exec=*/0x3);
  RaceDetector::WriteConflicts conflicts = b.detector().mayWriteConflict(
      intervals, WaveId{0}, MemoryOrderClass::ASYNC_LOAD, MemoryOrderClass::UNORDERED);
  EXPECT_FALSE(conflicts.withReads);
  EXPECT_FALSE(conflicts.withWrites);
  b.ldsRead(/*wave=*/1, /*lane=*/0, /*addr=*/72, /*bytes=*/4, /*vgprDst=*/0, /*byteMask=*/0xF,
            kDscnt);
  conflicts = b.detector().mayWriteConflict(intervals, WaveId{0}, MemoryOrderClass::ASYNC_LOAD,
                                            MemoryOrderClass::UNORDERED);
  EXPECT_TRUE(conflicts.withReads);
  EXPECT_FALSE(conflicts.withWrites);
}

TEST(RaceDetector, TrackedLdsBytes) {
  // The bytes of a lane's access that LDS tracking keeps: its complete
  // elements inside the LDS backing.
  constexpr uint32_t kLdsBytes = 64 * 1024;
  RaceTestBuilder b = makeAsyncDtlTest();
  const RaceDetector &detector = b.detector();
  EXPECT_EQ(detector.trackedLdsBytes(0, 4), 4);
  EXPECT_EQ(detector.trackedLdsBytes(kLdsBytes - 4, 4), 4);
  // One element that straddles the end is dropped whole.
  EXPECT_EQ(detector.trackedLdsBytes(kLdsBytes - 2, 4), 0);
  // As four one-byte elements, the two that fit are kept.
  EXPECT_EQ(detector.trackedLdsBytes(kLdsBytes - 2, 4, /*elementBytes=*/1), 2);
  EXPECT_EQ(detector.trackedLdsBytes(kLdsBytes, 4), 0);
  EXPECT_EQ(detector.trackedLdsBytes(0, 0), 0);
  EXPECT_EQ(detector.trackedLdsBytes(0, -1), 0);
  EXPECT_EQ(detector.trackedLdsBytes(0, 4, /*elementBytes=*/-1), 0);
}

TEST(RaceDetector, TrackedLdsBytesFitTheSignedByteIndex) {
  // Intervals index LDS bytes with int, so in a backing larger than INT_MAX
  // bytes a range is kept only when its end fits: [0x7ffffffb, 0x7fffffff) is
  // the last four-byte range that does.
  RaceDetector detector(/*nWaves=*/
                        1, /*vgprCount=*/4, /*sgprCount=*/4, Dim3d(0), [](RaceViolation) {},
                        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5),
                        /*ldsSizeBytes=*/size_t{1} << 32);
  EXPECT_EQ(detector.trackedLdsBytes(0x7ffffffbu, 4), 4);
  EXPECT_EQ(detector.trackedLdsBytes(0x7ffffffcu, 4), 0);
  EXPECT_EQ(detector.trackedLdsBytes(0x80000000u, 4), 0);
}

// ---- Two LDS address sets per lane ----

TEST(RaceDetector, DualAddress_CrossWaveRace) {
  // Like ds_write2_b64, lane 0 writes [100, 108) and [116, 124). Another wave
  // reading either interval without a barrier races.
  std::vector<RaceViolation> violations;
  RaceDetector detector(/*nWaves=*/
                        2, Dim3d(0), [&](RaceViolation v) { violations.push_back(v); },
                        counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4),
                        /*ldsSizeBytes=*/64 * 1024);
  auto &rs = detector.getWaveRaceState(0);
  std::vector<uint32_t> firstAddrs(64, 0);
  std::vector<uint32_t> secondAddrs(64, 0);
  firstAddrs[0] = 100;
  secondAddrs[0] = 116;
  const std::array obligations{
      amdgpu::MemoryCounterObligation{defaultWaitCounterType(MemoryEventType::VGPR_TO_LDS),
                                      defaultMemoryOrder(MemoryEventType::VGPR_TO_LDS)}};
  rs.registerLdsEvent(testInstruction(/*pc=*/0), MemoryEventType::VGPR_TO_LDS, /*execMask=*/1,
                      /*waveSize=*/64, firstAddrs, secondAddrs, /*bytesPerLane=*/8, obligations,
                      defaultMemoryOrder(MemoryEventType::VGPR_TO_LDS));
  detector.validateRead(/*addr=*/100, WaveId{1}, /*lane=*/0, /*nBytes=*/4);
  EXPECT_EQ(violations.size(), 1u); // first interval
  detector.validateRead(/*addr=*/116, WaveId{1}, /*lane=*/0, /*nBytes=*/4);
  EXPECT_EQ(violations.size(), 2u); // second interval
  // Outside both intervals: no race
  detector.validateRead(/*addr=*/108, WaveId{1}, /*lane=*/0, /*nBytes=*/4);
  EXPECT_EQ(violations.size(), 2u); // still 2
}

// ---- Mixed counter types ----

TEST(RaceDetector, EventRegistry_NarrowWindow) {
  constexpr int window = 10;
  RaceTestBuilder b(1);
  for (int i = 0; i < window; ++i)
    b.counterIssue(0, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM);

  for (int i = 0; i < 1000; ++i) {
    SCOPED_TRACE(i);
    b.waitcnt(0, window - 1);
    EXPECT_EQ(b.events().status(EventId{i}), EventStatus::RETIRED);
    EXPECT_EQ(b.events().status(EventId{i + 1}), EventStatus::ACTIVE);
    EXPECT_EQ(b.events().status(EventId{i + window - 1}), EventStatus::ACTIVE);
    b.counterIssue(0, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM);
  }
  EXPECT_GT(b.events().trimmedCount(), 0);
}

// ---- EventRegistry trimming ----

TEST(RaceDetector, EventRegistry_TrimWithoutBarrier) {
  // Single wave, no LDS, no barrier. Completed wave-local events retire. Trimming is triggered
  // automatically inside add() every kTrimAttemptInterval allocations.
  int N = EventRegistry::kTrimAttemptInterval - 1;
  RaceTestBuilder b(/*numWaves=*/1);

  // Allocate N events (one short of the trim interval) — no trim yet.
  for (int i = 0; i < N; ++i) {
    b.counterIssue(/*wave=*/0, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM);
    b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  }
  EXPECT_EQ(b.events().totalAllocated(), N);
  EXPECT_EQ(b.events().trimmedCount(), 0);

  // One more allocation triggers trimming.
  b.counterIssue(/*wave=*/0, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/0);

  EXPECT_EQ(b.events().totalAllocated(), N + 1);
  EXPECT_GT(b.events().trimmedCount(), 0);
  EXPECT_LT(b.events().size(), N);

  // LDS detection still works after trimming counter-only events.
  b.globalToLds(0, {0}, 4, 1);
  b.checkLdsRead(0, 0, 0, 4);
  EXPECT_TRUE(b.hasLdsRace(0));
}

TEST(RaceDetector, EventRegistry_TrimWithBarrier) {
  // Two waves, LDS events require s_barrier to reach RETIRED.
  // Trimming is triggered inside add() after enough allocations.
  int N = EventRegistry::kTrimAttemptInterval - 1;
  RaceTestBuilder b(/*numWaves=*/2);

  // Allocate N events (one short of the trim interval) — no trim yet.
  for (int i = 0; i < N; ++i) {
    b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/(i % 16) * 4, /*bytes=*/4);
    b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
    b.barrier();
  }
  EXPECT_EQ(b.events().totalAllocated(), N);
  EXPECT_EQ(b.events().trimmedCount(), 0);

  // One more allocation triggers trimming.
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.waitcnt(/*wave=*/0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  b.barrier();

  EXPECT_EQ(b.events().totalAllocated(), N + 1);
  EXPECT_GT(b.events().trimmedCount(), 0);
  EXPECT_LT(b.events().size(), N);

  // LDS detection still works after trimming.
  b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_TRUE(b.hasLdsRace(0));
}

// ---- Handler invocation count ----
//
// The race handler fires for every (register, lane) combination where a race
// exists. When the plugin wraps this with deduplication (by PC), it must
// handle millions of handler calls efficiently. These tests verify the raw
// handler invocation count at the core level.

// ---- Split barriers (s_barrier_signal / s_barrier_wait) ----
//
// In the detector's direct signal/wait handoff, the issuing wave completes its
// LDS access before signalling and the accessing wave waits before touching
// those bytes. The signal carries no memory
// wait (CDNA5 ISA 15.3, S_BARRIER_SIGNAL), and a wave waits only for the round
// that set its completion bit (CDNA5 ISA 5.6.1).

namespace {

/// The LDS bytes the split-barrier tests race on.
constexpr int kX = 64;
constexpr int kY = 128;
constexpr int kWave32 = 32;

void dsWrite(RaceTestBuilder &b, int wave, int addr = kX) {
  b.ldsWrite(wave, /*lane=*/0, addr, /*bytes=*/4, MemoryOrderClass::LDS,
             amdgpu::WaitCounterType::DSCNT);
}

void dsRead(RaceTestBuilder &b, int wave, int addr = kX) {
  b.ldsRead(wave, /*lane=*/0, addr, /*bytes=*/4, amdgpu::WaitCounterType::DSCNT);
}

/// Exactly one LDS race, by `wave`'s access of the byte at `addr`.
void expectOneLdsRace(const RaceTestBuilder &b, int wave, int addr, bool isWrite) {
  ASSERT_EQ(b.raceCount(), 1);
  const RaceViolation &violation = b.violations().front();
  EXPECT_EQ(violation.index, addr);
  EXPECT_EQ(violation.wave, wave);
  EXPECT_EQ(violation.isWrite, isWrite);
}

/// Every listed wave signals `round`, then the round completes.
void signalAndComplete(RaceTestBuilder &b, BarrierRoundId round, const std::vector<int> &members) {
  for (int wave : members) {
    b.signal(wave, round);
  }
  b.completeRound(round, members);
}

} // namespace

TEST(RaceDetector, SplitBarrier_WaitedBeforeSignalOrdersReaderAfterWait) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round, {0, 1});
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, SplitBarrier_ThresholdSelectsWhichProducerIsAcquired) {
  for (int threshold : {1, 2}) {
    for (int first : {0, 1}) {
      SCOPED_TRACE(threshold);
      SCOPED_TRACE(first);
      RaceTestBuilder b(/*numWaves=*/3, kWave32);
      dsWrite(b, 0, kX);
      dsWrite(b, 1, kY);
      b.waitDscnt(0, 0);
      b.waitDscnt(1, 0);
      const auto ready = RaceTestBuilder::namedRound(1, 0);
      b.signal(first, ready);
      if (threshold == 2) {
        b.signal(1 - first, ready);
      }
      b.completeRound(ready, {2});
      b.waitPassed(2, ready);

      // Both writes completed, but threshold one releases only the first
      // producer. Reversing signal order changes which read races.
      b.checkLdsRead(2, 0, kX, 4);
      EXPECT_EQ(b.raceCount(), threshold == 1 && first == 1 ? 1 : 0);
      b.clearViolations();
      b.checkLdsRead(2, 0, kY, 4);
      EXPECT_EQ(b.raceCount(), threshold == 1 && first == 0 ? 1 : 0);
    }
  }
}

// The write completes after the round, so nothing released it.
TEST(RaceDetector, SplitBarrier_CompletedAfterRoundCompletesRaces) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  signalAndComplete(b, round, {0, 1});
  b.waitDscnt(0, 0);
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// The write completes after its wave's signal but before the round completes.
// The signal released only what had completed when it executed.
TEST(RaceDetector, SplitBarrier_CompletedAfterSignalBeforeRoundCompletesRaces) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.signal(0, round);
  b.waitDscnt(0, 0);
  b.signal(1, round);
  b.completeRound(round, {0, 1});
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// The reader's access precedes its own wait, so it acquired nothing.
TEST(RaceDetector, SplitBarrier_ReadBeforeOwnWaitRaces) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round, {0, 1});
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.waitPassed(1, round);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

TEST(RaceDetector, SplitBarrier_ReaderAfterWaitIsSafeWhileWriterInWindow) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round, {0, 1});
  b.waitPassed(1, round); // Wave 0 has not passed its wait.
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// Acquisition is per wave: wave 1 has passed its wait and wave 2 has not.
TEST(RaceDetector, SplitBarrier_MemberStillInWindowRaces) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round, {0, 1, 2});
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/false);
}

// An event leaves the LDS history only once no member can still race with it.
TEST(RaceDetector, SplitBarrier_RetiresOnlyAfterLastMemberWaits) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round, {0, 1, 2});
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.openBarrierRounds(), 1u);
  b.waitPassed(0, round);
  b.waitPassed(1, round);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.openBarrierRounds(), 1u);
  b.waitPassed(2, round);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.openBarrierRounds(), 0u);
}

// A write completed in round 0's window is released by its wave's next signal.
TEST(RaceDetector, SplitBarrier_WindowCompletionReleasedByNextRound) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round0 = RaceTestBuilder::workgroupRound(0);
  const BarrierRoundId round1 = RaceTestBuilder::workgroupRound(1);
  dsWrite(b, 0);
  b.signal(0, round0);
  b.waitDscnt(0, 0);
  b.signal(1, round0);
  b.completeRound(round0, {0, 1});
  b.waitPassed(0, round0);
  b.waitPassed(1, round0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);

  b.clearViolations();
  signalAndComplete(b, round1, {0, 1});
  b.waitPassed(0, round1);
  b.waitPassed(1, round1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, SplitBarrier_WarCompletedBeforeSignalIsSafe) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsRead(b, 1);
  b.waitDscnt(1, 0);
  signalAndComplete(b, round, {1, 0});
  b.waitPassed(0, round);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, SplitBarrier_WarCompletedAfterSignalRaces) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsRead(b, 1);
  b.signal(1, round);
  b.waitDscnt(1, 0);
  b.signal(0, round);
  b.completeRound(round, {1, 0});
  b.waitPassed(0, round);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// A write its wave never waited for is not released by any signal.
TEST(RaceDetector, SplitBarrier_ActiveAtSignalNeverReleased) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  signalAndComplete(b, round, {0, 1});
  b.waitPassed(0, round);
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// Wave 1's completion bit was set by round 0, and a flag does not count, so
// its wait acquires round 0 and not round 1 (CDNA5 ISA 5.6.1).
TEST(RaceDetector, SplitBarrier_WaitPassedForOlderRoundAcquiresOnlyIt) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round0 = RaceTestBuilder::workgroupRound(0);
  const BarrierRoundId round1 = RaceTestBuilder::workgroupRound(1);
  dsWrite(b, 0, kX);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round0, {0, 1});
  b.waitPassed(0, round0);
  dsWrite(b, 0, kY);
  b.waitDscnt(0, 0);
  b.signal(0, round1);
  b.signal(1, round1);
  // Wave 1's bit is still set by round 0, so round 1 arms only wave 0.
  b.completeRound(round1, {0});
  b.waitPassed(1, round0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kY, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kY, /*isWrite=*/false);
}

enum class SplitBarrierTransfer { DsWrite, TensorLoad, TensorStore };

/// Issue `transfer` at kX from wave 0. Returns whether wave 1's conflicting
/// access is a write (a tensor store reads LDS).
bool issueTransfer(RaceTestBuilder &b, SplitBarrierTransfer transfer) {
  switch (transfer) {
  case SplitBarrierTransfer::DsWrite:
    dsWrite(b, 0);
    return false;
  case SplitBarrierTransfer::TensorLoad:
    b.tensorLoadToLds(0, {{.address = kX, .bytes = 16}});
    return false;
  case SplitBarrierTransfer::TensorStore:
    b.tensorStoreFromLds(0, {{.address = kX, .bytes = 16}});
    return true;
  }
  return false;
}

void completeTransfer(RaceTestBuilder &b, SplitBarrierTransfer transfer) {
  if (transfer == SplitBarrierTransfer::DsWrite) {
    b.waitDscnt(0, 0);
  } else {
    b.waitTensorcnt(0, 0);
  }
}

constexpr std::array kSplitBarrierTransfers{SplitBarrierTransfer::DsWrite,
                                            SplitBarrierTransfer::TensorLoad,
                                            SplitBarrierTransfer::TensorStore};

TEST(RaceDetector, SplitBarrier_TransfersCompletedBeforeSignalAreOrdered) {
  for (SplitBarrierTransfer transfer : kSplitBarrierTransfers) {
    SCOPED_TRACE(static_cast<int>(transfer));
    RaceTestBuilder b(/*numWaves=*/2, kWave32);
    const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
    const bool consumerWrites = issueTransfer(b, transfer);
    completeTransfer(b, transfer);
    signalAndComplete(b, round, {0, 1});
    b.waitPassed(1, round);
    if (consumerWrites) {
      b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    } else {
      b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    }
    EXPECT_EQ(b.raceCount(), 0);
  }
}

TEST(RaceDetector, SplitBarrier_TransfersCompletedAfterSignalRace) {
  for (SplitBarrierTransfer transfer : kSplitBarrierTransfers) {
    SCOPED_TRACE(static_cast<int>(transfer));
    RaceTestBuilder b(/*numWaves=*/2, kWave32);
    const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
    const bool consumerWrites = issueTransfer(b, transfer);
    b.signal(0, round);
    completeTransfer(b, transfer);
    b.signal(1, round);
    b.completeRound(round, {0, 1});
    b.waitPassed(1, round);
    if (consumerWrites) {
      b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    } else {
      b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    }
    expectOneLdsRace(b, /*wave=*/1, kX, consumerWrites);
  }
}

// Counter-capacity backpressure completes the oldest write before the signal,
// so the signal releases it; the newest write is still in flight.
TEST(RaceDetector, SplitBarrier_CapacityCompletionBeforeSignalIsReleased) {
  // RaceTestBuilder gives its detector the CDNA4 counter capacities, and its
  // default ldsWrite() counts on LGKMCNT. Which counter fills does not matter
  // here: the test is that a completion by backpressure is released like one
  // by an explicit wait.
  constexpr int kLgkmcntCapacity = counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4).lgkmcnt;
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  // One more write than the counter holds: issuing the last one completes
  // the first.
  for (int index = 0; index <= kLgkmcntCapacity; ++index) {
    b.ldsWrite(/*wave=*/0, /*lane=*/0, /*addr=*/index * 4, /*bytes=*/4);
  }
  signalAndComplete(b, round, {0, 1});
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, /*addr=*/kLgkmcntCapacity * 4, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kLgkmcntCapacity * 4, /*isWrite=*/false);
}

// Wave 1 acquires wave 0's write on named barrier 1 and releases it to wave 2
// on named barrier 2.
TEST(RaceDetector, SplitBarrier_TransitiveThroughNamedRounds) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId first = RaceTestBuilder::namedRound(1, 0);
  const BarrierRoundId second = RaceTestBuilder::namedRound(2, 0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, first, {0, 1});
  b.waitPassed(0, first);
  b.waitPassed(1, first);
  signalAndComplete(b, second, {1, 2});
  b.waitPassed(1, second);
  b.waitPassed(2, second);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// Wave 2 is not a member of the named round, so only a later workgroup round
// orders wave 0's write for it.
TEST(RaceDetector, SplitBarrier_NamedRoundNonMemberRaces) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId named = RaceTestBuilder::namedRound(1, 0);
  const BarrierRoundId workgroup = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, named, {0, 1});
  b.waitPassed(0, named);
  b.waitPassed(1, named);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/false);

  b.clearViolations();
  signalAndComplete(b, workgroup, {0, 1, 2});
  for (int wave : {0, 1, 2}) {
    b.waitPassed(wave, workgroup);
  }
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A routed FLAT read is queued for a barrier when its LDS access completes.
// When the read itself completes with no other wave live, it stays queued
// with its LDS bytes live until a barrier retires it.
TEST(RaceDetector, SplitBarrier_QueuedEventCompletingAsOnlyLiveWaveStaysQueued) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  b.flatLdsRead(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  b.waitcnt(0, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  EXPECT_EQ(b.barrierPendingEventCount(0), 1u);
  EXPECT_EQ(b.ldsReadEventCount(), 1u);

  b.endWave(1);
  b.waitcnt(0, /*vmcnt=*/0);
  EXPECT_EQ(b.barrierPendingEventCount(0), 1u);
  EXPECT_EQ(b.ldsReadEventCount(), 1u);

  signalAndComplete(b, round, {0});
  b.waitPassed(0, round);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.ldsReadEventCount(), 0u);
  EXPECT_EQ(b.raceCount(), 0);
}

// A workgroup round cannot complete until every wave has signalled or ended
// (CDNA5 ISA 5.6), so it orders an ended wave's completed write.
TEST(RaceDetector, SplitBarrier_EndedWaveReleasedToNextWorkgroupRound) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.endWave(0);
  signalAndComplete(b, round, {1});
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// The ended wave's write is released into the round, which wave 1 acquires
// only at its wait.
TEST(RaceDetector, SplitBarrier_EndedWaveReleasedOnlyAtWait) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.endWave(0);
  signalAndComplete(b, round, {1});
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.waitPassed(1, round);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// A named round can complete without the ended wave, so it orders nothing the
// ended wave did.
TEST(RaceDetector, SplitBarrier_EndedWaveNotReleasedToNamedRound) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::namedRound(1, 0);
  dsWrite(b, 0);
  b.endWave(0);
  signalAndComplete(b, round, {1});
  b.waitPassed(1, round);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// Wave 2 ends without signalling; the round completes for waves 0 and 1, and
// the write retires once both have passed their waits.
TEST(RaceDetector, SplitBarrier_EndedWithoutSignalDoesNotBlockRetirement) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.signal(0, round);
  b.signal(1, round);
  b.endWave(2);
  b.completeRound(round, {0, 1});
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  b.waitPassed(0, round);
  b.waitPassed(1, round);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.openBarrierRounds(), 0u);
}

// A loop of split rounds leaves no LDS history, no open rounds and no
// untrimmed events behind.
TEST(RaceDetector, SplitBarrier_LoopDoesNotAccumulate) {
  constexpr int kIterations = 3 * EventRegistry::kTrimAttemptInterval;
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const BarrierRoundId round = RaceTestBuilder::workgroupRound(iteration);
    dsWrite(b, 0);
    b.waitDscnt(0, 0);
    signalAndComplete(b, round, {0, 1});
    b.waitPassed(0, round);
    b.waitPassed(1, round);
  }
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.openBarrierRounds(), 0u);
  // Each write retires before the next is issued. The last trim attempt runs
  // when the final write is allocated, while it is still in flight, so every
  // earlier event is trimmed and only that write remains.
  EXPECT_EQ(b.events().totalAllocated(), kIterations);
  EXPECT_EQ(b.events().trimmedCount(), kIterations - 1);
  EXPECT_EQ(b.events().size(), 1);
}

// An LDS operand read completes when its instruction executes, so its wave's
// next signal releases it; a read between the signal and the wait is not
// released by that round.
TEST(RaceDetector, SplitBarrier_OperandReadBeforeSignalIsOrdered) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  signalAndComplete(b, round, {1, 0});
  b.waitPassed(0, round);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, SplitBarrier_OperandReadAfterSignalRaces) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  b.signal(1, round);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.signal(0, round);
  b.completeRound(round, {1, 0});
  b.waitPassed(0, round);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// Once a wave's operand read of a DWORD retires, a later read of the same
// DWORD is recorded again, so a write racing with it is reported.
TEST(RaceDetector, SplitBarrier_OperandReadAfterRetirementIsRecordedAgain) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round0 = RaceTestBuilder::workgroupRound(0);
  const BarrierRoundId round1 = RaceTestBuilder::workgroupRound(1);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  signalAndComplete(b, round0, {1, 0});
  b.waitPassed(0, round0);
  b.waitPassed(1, round0);
  EXPECT_EQ(b.ldsReadEventCount(), 0u);
  // Wave 1 reads the DWORD again in round 1's window.
  b.signal(1, round1);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.ldsReadEventCount(), 1u);
  b.signal(0, round1);
  b.completeRound(round1, {1, 0});
  b.waitPassed(0, round1);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// Retirement waits for every other live wave, whatever order they pass their
// waits in: each wave's write retires when the last of the others has waited.
TEST(RaceDetector, SplitBarrier_EachWavesEventsRetireAfterTheOthersWait) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  for (int wave : {0, 1, 2}) {
    dsWrite(b, wave, /*addr=*/wave * 4);
    b.waitDscnt(wave, 0);
  }
  signalAndComplete(b, round, {0, 1, 2});
  // Wave 2 passes first, then wave 0: wave 1's write has been acquired by
  // both other waves; waves 0 and 2 still wait for wave 1.
  b.waitPassed(2, round);
  b.waitPassed(0, round);
  EXPECT_EQ(b.barrierPendingEventCount(0), 1u);
  EXPECT_EQ(b.barrierPendingEventCount(1), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(2), 1u);
  EXPECT_EQ(b.ldsWriteEventCount(), 2u);
  b.waitPassed(1, round);
  for (int wave : {0, 1, 2}) {
    EXPECT_EQ(b.barrierPendingEventCount(wave), 0u);
  }
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
}

// Once every other wave has ended, no wave can race with the survivor's
// events, so they retire as soon as they complete, as in a single-wave
// workgroup. The write it completed before then stays until the next wait.
TEST(RaceDetector, SplitBarrier_OnlyLiveWaveRetiresEventsOnCompletion) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  b.endWave(1);
  dsWrite(b, 0, kY);
  b.waitDscnt(0, 0);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 1u);
}

// A wave ending does no retirement work: an owner whose coverage the ended
// wave was holding back is recomputed at the next barrier wait. Until then the
// covered event is still in the history but ordered for every live wave.
TEST(RaceDetector, SplitBarrier_WaveEndDefersRetirementToNextWait) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round0 = RaceTestBuilder::workgroupRound(0);
  const BarrierRoundId round1 = RaceTestBuilder::workgroupRound(1);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round0, {0, 1, 2});
  b.waitPassed(0, round0);
  b.waitPassed(1, round0);
  // Wave 2 ends without passing its wait; only it held the write back.
  b.endWave(2);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  signalAndComplete(b, round1, {0, 1});
  b.waitPassed(0, round1);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
}

// A wave that signals a workgroup round and then ends: the round can complete
// without its end, so it orders only what the signal released. The write the
// wave's end completes afterwards is released by the next round, which it did
// not signal and which therefore cannot complete until it has ended.
TEST(RaceDetector, SplitBarrier_SignalThenEndReleasesOnlyWhatTheSignalDid) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round0 = RaceTestBuilder::workgroupRound(0);
  const BarrierRoundId round1 = RaceTestBuilder::workgroupRound(1);
  dsWrite(b, 0);
  b.signal(0, round0);
  b.endWave(0); // Completes the write, after the signal.
  b.completeRound(round0, {1});
  b.waitPassed(1, round0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);

  b.clearViolations();
  signalAndComplete(b, round1, {1});
  b.waitPassed(1, round1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A round is waited for only by the waves whose completion bit it set. Wave 0
// signals every round and never waits, so only round 0 set its bit; the later
// rounds close once wave 1 has waited.
TEST(RaceDetector, SplitBarrier_MemberThatNeverWaitsLeavesOneOpenRound) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  for (uint64_t generation = 0; generation < 4; ++generation) {
    const BarrierRoundId round = RaceTestBuilder::workgroupRound(generation);
    b.signal(0, round);
    b.signal(1, round);
    // Wave 0's bit is still set by round 0, so later rounds arm only wave 1.
    b.completeRound(round, generation == 0 ? std::vector<int>{0, 1} : std::vector<int>{1});
    b.waitPassed(1, round);
    EXPECT_EQ(b.openBarrierRounds(), 1u);
  }
  // Wave 0's wait passes for round 0 and closes it.
  b.waitPassed(0, RaceTestBuilder::workgroupRound(0));
  EXPECT_EQ(b.openBarrierRounds(), 0u);
}

// S_BARRIER_INIT discards a named barrier's counted signals without a report,
// and a named round can complete while no live wave has joined it. The next
// generation's first signal closes the round that will never complete.
TEST(RaceDetector, SplitBarrier_NewerNamedGenerationClosesAnUncompletedRound) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  b.signal(0, RaceTestBuilder::namedRound(1, 0));
  EXPECT_EQ(b.openBarrierRounds(), 1u);
  // Another named barrier's round is unaffected.
  b.signal(1, RaceTestBuilder::namedRound(2, 0));
  EXPECT_EQ(b.openBarrierRounds(), 2u);
  const BarrierRoundId next = RaceTestBuilder::namedRound(1, 1);
  b.signal(0, next);
  EXPECT_EQ(b.openBarrierRounds(), 2u);
  b.signal(1, next);
  b.completeRound(next, {0, 1});
  b.waitPassed(0, next);
  b.waitPassed(1, next);
  EXPECT_EQ(b.openBarrierRounds(), 1u);
}

// An LDS operand read after its wave's signal is recorded even when the wave
// read the same DWORD before the signal and that read is still in the
// history, because wave 2 has not waited yet. The earlier read is released by
// the round; the later one is not.
TEST(RaceDetector, SplitBarrier_OperandReadAfterSignalIsRecordedBesideAnEarlierRead) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  signalAndComplete(b, round, {0, 1, 2});
  b.waitPassed(0, round);
  EXPECT_EQ(b.ldsReadEventCount(), 1u);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.ldsReadEventCount(), 2u);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// No other wave can race with the only live wave's operand reads, so they are
// checked but not recorded.
TEST(RaceDetector, SplitBarrier_OnlyLiveWaveDoesNotRecordOperandReads) {
  RaceTestBuilder single(/*numWaves=*/1, kWave32);
  single.ldsOperandRead(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(single.ldsReadEventCount(), 0u);
  EXPECT_EQ(single.barrierPendingEventCount(0), 0u);

  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  b.endWave(1);
  b.ldsOperandRead(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.ldsReadEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
}

// Barrier rounds keep a bit per wave, so a detector refuses a workgroup with
// more waves than RaceDetector::kMaxWaves.
TEST(RaceDetector, SplitBarrier_RejectsMoreWavesThanARoundCanTrack) {
  const auto make = [](int waves) {
    RaceDetector detector(
        waves, Dim3d(0), [](RaceViolation) {}, counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna5),
        /*ldsSizeBytes=*/64 * 1024);
  };
  EXPECT_TRUE(RaceDetector::validate_wave_count(RaceDetector::kMaxWaves).succeeded());
  make(RaceDetector::kMaxWaves);
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(RaceDetector::validate_wave_count(RaceDetector::kMaxWaves + 1, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(diagnostic.message(), "race detector supports at most 64 waves in a workgroup, got 65");
}

// A round that sets no wave's completion bit, because every member's bit is
// still set by an earlier round, has no wave to wait for it and closes when it
// completes.
TEST(RaceDetector, SplitBarrier_RoundThatArmsNoWaveCloses) {
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  const BarrierRoundId round = RaceTestBuilder::workgroupRound(0);
  b.signal(0, round);
  b.signal(1, round);
  EXPECT_EQ(b.openBarrierRounds(), 1u);
  b.completeRound(round, {});
  EXPECT_EQ(b.openBarrierRounds(), 0u);
}

// S_BARRIER_JOIN clears the joining wave's completion bit without a report
// (CDNA5 ISA 5.6.3, Table 22), so a wave that rejoins a named barrier never
// waits for the round that had set it. When a later round arms the wave again,
// the detector drops that abandoned wait, so repeating the sequence keeps one
// round open, however many workgroup barriers pass in between.
TEST(RaceDetector, SplitBarrier_RejoiningANamedBarrierDoesNotRetainItsRounds) {
  constexpr uint64_t kIterations = 16;
  RaceTestBuilder b(/*numWaves=*/2, kWave32);
  for (uint64_t generation = 0; generation < kIterations; ++generation) {
    const BarrierRoundId round = RaceTestBuilder::namedRound(1, generation);
    signalAndComplete(b, round, {0, 1});
    b.waitPassed(1, round);
    // Wave 0 rejoins the barrier here, clearing its bit, and does not wait.
    b.barrier();
    // Only this round is open, still awaited by wave 0.
    EXPECT_EQ(b.openBarrierRounds(), 1u);
  }
}

// Arming a wave again drops only that wave's abandoned wait. Wave 2's bit is
// still set by the first round, so the second round does not arm it; it still
// waits for the first round and acquires what that round released.
TEST(RaceDetector, SplitBarrier_RearmedWaveKeepsItsPeersWaitsForTheOlderRound) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  const BarrierRoundId round0 = RaceTestBuilder::namedRound(1, 0);
  const BarrierRoundId round1 = RaceTestBuilder::namedRound(1, 1);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round0, {0, 1, 2});
  b.waitPassed(1, round0);
  // Wave 0 rejoins the barrier, clearing its bit; round 1 arms waves 0 and 1.
  b.signal(0, round1);
  b.signal(1, round1);
  b.completeRound(round1, {0, 1});
  EXPECT_EQ(b.openBarrierRounds(), 2u);
  b.waitPassed(2, round0);
  EXPECT_EQ(b.openBarrierRounds(), 1u);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.waitPassed(0, round1);
  b.waitPassed(1, round1);
  EXPECT_EQ(b.openBarrierRounds(), 0u);
}

namespace {

/// Waves 0 and 1 signal and pass the wait of generation `generation` of named
/// barrier 1.
void exchangeThroughNamedBarrier(RaceTestBuilder &b, uint64_t generation) {
  const BarrierRoundId round = RaceTestBuilder::namedRound(1, generation);
  signalAndComplete(b, round, {0, 1});
  b.waitPassed(0, round);
  b.waitPassed(1, round);
}

constexpr int kExchanges = 4;

/// Wave 0 writes X and wave 1 reads it `kExchanges` times, each access
/// ordered by named-barrier rounds that wave 2 takes no part in.
void exchangeOneDword(RaceTestBuilder &b) {
  for (int exchange = 0; exchange < kExchanges; ++exchange) {
    dsWrite(b, 0);
    b.waitDscnt(0, 0);
    exchangeThroughNamedBarrier(b, 2 * exchange);
    dsRead(b, 1);
    b.waitDscnt(1, 0);
    exchangeThroughNamedBarrier(b, 2 * exchange + 1);
  }
}

} // namespace

// Members of a named barrier have acquired each other's accesses, which stay
// in the history only for the wave outside the barrier: every one of them
// still races with that wave's access.
TEST(RaceDetector, SplitBarrier_AcquiredHistoryStillRacesWithANonMember) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  exchangeOneDword(b);
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(b.ldsWriteEventCount(), size_t{kExchanges});
  EXPECT_EQ(b.ldsReadEventCount(), size_t{kExchanges});

  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  ASSERT_EQ(b.raceCount(), kExchanges);
  for (const RaceViolation &violation : b.violations()) {
    EXPECT_EQ(violation.wave, 2);
    EXPECT_EQ(violation.index, kX);
    EXPECT_FALSE(violation.isWrite);
    EXPECT_EQ(b.events().waveId(violation.conflictingEvent), WaveId{0});
  }

  b.clearViolations();
  b.checkLdsWrite(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  // The non-member's write conflicts with both reads and writes in the history.
  ASSERT_EQ(b.raceCount(), 2 * kExchanges);
  for (const RaceViolation &violation : b.violations()) {
    EXPECT_EQ(violation.wave, 2);
    EXPECT_EQ(violation.index, kX);
    EXPECT_TRUE(violation.isWrite);
    const bool pendingWrite = b.events().writesLds(violation.conflictingEvent);
    EXPECT_EQ(b.events().waveId(violation.conflictingEvent), WaveId{pendingWrite ? 0 : 1});
  }

  b.clearViolations();
  const BarrierRoundId workgroup = RaceTestBuilder::workgroupRound(0);
  signalAndComplete(b, workgroup, {0, 1, 2});
  for (int wave : {0, 1, 2}) {
    b.waitPassed(wave, workgroup);
  }
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.ldsReadEventCount(), 0u);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A member skips the history it has acquired, and is still checked against
// what its peer completed since: only the write no barrier has released.
TEST(RaceDetector, SplitBarrier_MemberRacesOnlyWithHistoryItHasNotAcquired) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  exchangeOneDword(b);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  const EventId unreleasedWrite{b.events().totalAllocated() - 1};
  EXPECT_EQ(b.raceCount(), 0);

  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
  EXPECT_EQ(b.violations().front().conflictingEvent, unreleasedWrite);

  // The same write, released by wave 0's next signal, is acquired with it.
  b.clearViolations();
  exchangeThroughNamedBarrier(b, 2 * kExchanges);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// Both members read and write the same DWORD, so its history mixes both
// waves' reads and writes. Each access is checked only against the peer's
// unacquired accesses, and wave 2 against all of them.
TEST(RaceDetector, SplitBarrier_MembersAlternatingOnOneDwordSkipAcquiredHistory) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  uint64_t generation = 0;
  for (int exchange = 0; exchange < kExchanges; ++exchange) {
    for (int writer : {0, 1}) {
      const int reader = 1 - writer;
      dsWrite(b, writer);
      b.waitDscnt(writer, 0);
      exchangeThroughNamedBarrier(b, generation++);
      dsRead(b, reader);
      b.waitDscnt(reader, 0);
      exchangeThroughNamedBarrier(b, generation++);
    }
  }
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(b.ldsWriteEventCount(), size_t{2 * kExchanges});
  EXPECT_EQ(b.ldsReadEventCount(), size_t{2 * kExchanges});

  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 2 * kExchanges);
  b.clearViolations();
  b.checkLdsWrite(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 4 * kExchanges);
}

// Two pairs use disjoint tiles. Each pair's history remains necessary for
// detecting a later access by the other pair, even though their loop is safe.
TEST(RaceDetector, SplitBarrier_IndependentPairsKeepHistoryForEachOther) {
  RaceTestBuilder b(/*numWaves=*/4, kWave32);
  for (int exchange = 0; exchange < kExchanges; ++exchange) {
    for (int pair = 0; pair < 2; ++pair) {
      const int writer = 2 * pair;
      const int reader = writer + 1;
      const int address = pair == 0 ? kX : kY;
      const auto synchronize = [&](int phase) {
        const BarrierRoundId round = RaceTestBuilder::namedRound(pair + 1, 2 * exchange + phase);
        signalAndComplete(b, round, {writer, reader});
        b.waitPassed(writer, round);
        b.waitPassed(reader, round);
      };
      dsWrite(b, writer, address);
      b.waitDscnt(writer, 0);
      synchronize(0);
      dsRead(b, reader, address);
      b.waitDscnt(reader, 0);
      synchronize(1);
    }
  }
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, kY, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), kExchanges);
  b.clearViolations();
  b.checkLdsWrite(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 2 * kExchanges);
  b.clearViolations();
  b.barrier();
  EXPECT_EQ(b.ldsReadEventCount(), 0u);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
}

// Bounds must expand in both directions and cover every interval of a
// transfer. After retirement, a new history can occupy a different tile.
TEST(RaceDetector, SplitBarrier_HistoryBoundsKeepNewRangesAndBoundaryBytes) {
  RaceTestBuilder b(/*numWaves=*/3, kWave32);
  dsWrite(b, 0, kY);
  b.waitDscnt(0, 0);
  exchangeThroughNamedBarrier(b, 0);
  b.tensorLoadToLds(0, {{.address = kX, .bytes = 4}, {.address = kY + 64, .bytes = 4}});
  b.waitTensorcnt(0, 0);
  for (int byte : {kX, kX + 3, kY + 64, kY + 67}) {
    b.clearViolations();
    b.checkLdsRead(/*wave=*/1, /*lane=*/0, byte, /*bytes=*/1);
    expectOneLdsRace(b, /*wave=*/1, byte, /*isWrite=*/false);
  }
  b.clearViolations();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX - 1, /*bytes=*/1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kY + 68, /*bytes=*/1);
  EXPECT_EQ(b.raceCount(), 0);
  b.barrier();
  b.ldsOperandRead(/*wave=*/0, /*lane=*/0, /*addr=*/0, /*bytes=*/4);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, /*addr=*/3, /*bytes=*/1);
  expectOneLdsRace(b, /*wave=*/1, /*addr=*/3, /*isWrite=*/true);
}

// ===== LDS barrier cells =====
//
// An LDS barrier cell is a 64-bit LDS word holding a pending count and a phase
// (CDNA5 ISA 11.2.2, Table 70). Waves arrive at it with
// ds_atomic_barrier_arrive_rtn_b64 or ds_atomic_async_barrier_arrive_b64, and a
// tensor DMA transfer can arrive when it completes (CDNA5 ISA 10.11.3). When
// the pending count rolls under, the phase changes, and waves that read the
// cell and see the new phase proceed. An arrival releases what its wave
// completed, and hands off the pending operations the arrive is ordered after;
// a read of the cell acquires every phase that has completed.

namespace {

/// The barrier cells, away from the data bytes kX and kY.
constexpr int kCell = 256;
constexpr int kOtherCell = 272;

using Arrival = BarrierCellArrival;

void asyncLoad(RaceTestBuilder &b, int wave, int addr = kX) {
  b.counterLdsTransfer(wave, amdgpu::WaitCounterType::ASYNCCNT, MemoryOrderClass::ASYNC_LOAD,
                       MemoryEventType::GLOBAL_TO_LDS, {{.address = uint32_t(addr), .bytes = 4}});
}

void asyncStore(RaceTestBuilder &b, int wave, int addr = kX) {
  b.counterLdsTransfer(wave, amdgpu::WaitCounterType::ASYNCCNT, MemoryOrderClass::ASYNC_STORE,
                       MemoryEventType::LDS_TO_GLOBAL, {{.address = uint32_t(addr), .bytes = 4}});
}

void waitAsynccnt(RaceTestBuilder &b, int wave) {
  b.waitCounter(wave, amdgpu::WaitCounterType::ASYNCCNT, 0);
}

void tensorLoad(RaceTestBuilder &b, int wave, int addr = kX) {
  b.tensorLoadToLds(wave, {{.address = uint32_t(addr), .bytes = 4}});
}

/// Wave `wave` polls the cell and waits for the loaded value.
void pollCell(RaceTestBuilder &b, int wave, int cell = kCell) {
  b.cellRead(wave, cell);
  b.waitDscnt(wave, 0);
}

RaceTestBuilder cellBuilder(int numWaves = 2) { return RaceTestBuilder(numWaves, kWave32); }

} // namespace

// ----- Instruction-wide check -----

namespace {

IntervalSet dataBytes() {
  IntervalSet set;
  set.append(kX, kX + 4);
  set.finalize();
  return set;
}

bool readMayConflict(RaceTestBuilder &b, int wave) {
  return b.detector().mayConflict(dataBytes(), WaveId{wave}, /*isWrite=*/false,
                                  MemoryOrderClass::LDS);
}

} // namespace

// Wave 2 has not read the cell, so the write is still live. The instruction-wide
// check skips it for wave 1, which acquired it, and not for wave 2.
TEST(RaceDetector, BarrierCell_MayConflictSkipsAnAcquiredWrite) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  EXPECT_TRUE(readMayConflict(b, 1));
  pollCell(b, 1);
  EXPECT_FALSE(readMayConflict(b, 1));
  EXPECT_TRUE(readMayConflict(b, 2));
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/false);
}

// The write is in flight when wave 0 arrives, so it is handed off, not released.
TEST(RaceDetector, BarrierCell_MayConflictSkipsAHandedOffWrite) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  EXPECT_TRUE(readMayConflict(b, 1));
  pollCell(b, 1);
  EXPECT_FALSE(readMayConflict(b, 1));
  EXPECT_TRUE(readMayConflict(b, 2));
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/false);
}

TEST(RaceDetector, BarrierCell_OnlyTheAcquiringWaveCanOverwriteTheData) {
  for (bool waitBeforeArrival : {false, true}) {
    SCOPED_TRACE(waitBeforeArrival);
    RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
    dsWrite(b, 0);
    if (waitBeforeArrival) {
      b.waitDscnt(0, 0);
    }
    b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
    pollCell(b, 1);

    const auto bytes = dataBytes();
    EXPECT_FALSE(
        b.detector().mayConflict(bytes, WaveId{1}, /*isWrite=*/true, MemoryOrderClass::LDS));
    b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    ASSERT_FALSE(b.hasRace());

    EXPECT_TRUE(
        b.detector().mayConflict(bytes, WaveId{2}, /*isWrite=*/true, MemoryOrderClass::LDS));
    b.checkLdsWrite(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
    expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/true);
  }
}

// A pending arrive is an aligned 64-bit atomic on the cell. An access whose
// lanes are all atomics of that width does not conflict with it; any other
// write of the cell does.
TEST(RaceDetector, BarrierCell_MayConflictExemptsAnAtomicOfTheSameWidth) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/false);
  IntervalSet cell;
  cell.append(kCell, kCell + kBarrierCellBytes);
  cell.finalize();
  const RaceDetector &detector = b.detector();
  const MemoryOrderClass order = MemoryOrderClass::LDS;
  EXPECT_FALSE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/true, order, kBarrierCellBytes));
  EXPECT_TRUE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/true, order, /*atomicBytes=*/4));
  EXPECT_TRUE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/true, order));
}

// ----- Handoff -----

TEST(RaceDetector, BarrierCell_CompletedWriteReleased) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// The reader never reads the cell, so it acquired nothing.
TEST(RaceDetector, BarrierCell_ReaderThatDoesNotReadTheCellRaces) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// The cell needs two arrivals. A wave that reads it after the first acquires
// nothing, not even from the wave that has arrived.
TEST(RaceDetector, BarrierCell_ReadBeforePhaseCompletesAcquiresNothing) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/false);
  pollCell(b, 2);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/false);
}

// The second arrival completes the phase, which releases both arrivals.
TEST(RaceDetector, BarrierCell_PhaseCompletesWhenLastArrives) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0, kX);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/false);
  dsWrite(b, 1, kY);
  b.waitDscnt(1, 0);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 2);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kY, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A write issued after the arrival is released by the wave's next arrival, not
// by the one before it.
TEST(RaceDetector, BarrierCell_WriteAfterArriveIsReleasedByTheNextArrival) {
  RaceTestBuilder b = cellBuilder();
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  dsWrite(b, 0, kY);
  b.waitDscnt(0, 0);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kY, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kY, /*isWrite=*/false);

  b.clearViolations();
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kY, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A consumer hands a buffer back: it arrives after its read, and the producer
// reads the cell before it overwrites.
TEST(RaceDetector, BarrierCell_WarHandedBack) {
  RaceTestBuilder b = cellBuilder();
  dsRead(b, 1);
  b.waitDscnt(1, 0);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 0);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, BarrierCell_WarWithoutReadOfCellRaces) {
  RaceTestBuilder b = cellBuilder();
  dsRead(b, 1);
  b.waitDscnt(1, 0);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// ds_atomic_barrier_arrive_rtn_b64 returns the cell, so the wave whose arrival
// completes the phase has read it and acquires the phase.
TEST(RaceDetector, BarrierCell_RtnArriveThatCompletesAcquires) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/false);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// ds_atomic_async_barrier_arrive_b64 returns nothing, so it acquires nothing.
TEST(RaceDetector, BarrierCell_AsyncArriveDoesNotAcquire) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/false);
  b.cellArrive(1, kCell, Arrival::Async, /*completes=*/true);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// Each cell carries its own releases: reading one acquires nothing released
// through another.
TEST(RaceDetector, BarrierCell_CellsAreIndependent) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0, kX);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  dsWrite(b, 0, kY);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kOtherCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1, kCell);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kY, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kY, /*isWrite=*/false);
}

// The phase is in the low dword of the cell (CDNA5 ISA 11.2.2, Table 70: phase
// in bits [31:WIDTH]). A read of any byte of that dword acquires; a read of
// the high dword, which holds only the initial count, or of the bytes before
// or after the cell, does not.
TEST(RaceDetector, BarrierCell_OnlyAReadOfTheStateDwordAcquires) {
  struct Case {
    int offset;
    int bytes;
    bool acquires;
  };
  constexpr Case kCases[] = {
      {.offset = 0, .bytes = 8, .acquires = true},   {.offset = 0, .bytes = 4, .acquires = true},
      {.offset = -2, .bytes = 4, .acquires = true},  {.offset = 3, .bytes = 1, .acquires = true},
      {.offset = -4, .bytes = 4, .acquires = false}, {.offset = 4, .bytes = 4, .acquires = false},
      {.offset = 8, .bytes = 8, .acquires = false},
  };
  for (const Case &c : kCases) {
    SCOPED_TRACE(testing::Message() << "offset " << c.offset << ", " << c.bytes << " bytes");
    RaceTestBuilder b = cellBuilder();
    dsWrite(b, 0);
    b.waitDscnt(0, 0);
    b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
    b.cellRead(1, kCell + c.offset, c.bytes);
    b.waitDscnt(1, 0);
    b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    if (c.acquires) {
      EXPECT_EQ(b.raceCount(), 0);
    } else {
      expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
    }
  }
}

// ----- What an arrival hands off -----

// ds_atomic_barrier_arrive_rtn_b64 "is ordered with other LDS operations"
// (CDNA5 ISA 11.2.2), and "LDS instructions are kept in order" (CDNA5 ISA
// 5.7.1.4), so the wave's earlier DS write has executed when the arrival does,
// without a wait.
TEST(RaceDetector, BarrierCell_RtnArriveHandsOffPendingDsWrite) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// Tensor instructions "are unordered with respect to other types of memory
// instructions" (CDNA5 ISA 10.11.1), so a DS arrival does not follow a pending
// tensor load.
TEST(RaceDetector, BarrierCell_RtnArriveDoesNotHandOffPendingTensorLoad) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// ds_atomic_async_barrier_arrive_b64 executes "only when all previously issued
// asynchronous loads have completed" (CDNA5 ISA 15.15), so it releases the
// wave's pending async load with no ASYNCcnt wait.
TEST(RaceDetector, BarrierCell_AsyncArriveHandsOffPendingAsyncLoad) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, BarrierCell_AsyncArriveDoesNotHandOffLaterAsyncLoad) {
  RaceTestBuilder b = cellBuilder();
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  asyncLoad(b, 0);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// Async loads and stores return done out of order with each other (CDNA5 ISA
// 10.8), and the arrive stays in order with async loads only, so a pending
// async store's LDS source is not released.
TEST(RaceDetector, BarrierCell_AsyncArriveDoesNotHandOffPendingAsyncStore) {
  RaceTestBuilder b = cellBuilder();
  asyncStore(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/true);
}

// The async arrive is not ordered with DS instructions.
TEST(RaceDetector, BarrierCell_AsyncArriveDoesNotHandOffPendingDsWrite) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// A transfer's arrival follows it, and tensor instructions "complete in-order
// with other Tensor instructions from the same wave" (CDNA5 ISA 10.11.1), so
// it also follows the wave's earlier transfers.
TEST(RaceDetector, BarrierCell_TensorArriveHandsOffItsTransferAndEarlierOnes) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0, kX);
  tensorLoad(b, 0, kY);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kY, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A tensor arrival's update of its cell lasts as long as the transfer, so an
// unordered write of the cell after the arrival races with it.
TEST(RaceDetector, BarrierCell_TensorArrivalRacesWithALaterWriteOfTheCell) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  expectOneLdsRace(b, /*wave=*/1, kCell, /*isWrite=*/true);
  EXPECT_TRUE(b.violations().front().conflictsWithBarrierArrive);
  EXPECT_FALSE(b.violations().front().conflictsWithSrc2Read);
}

// The write is of the cell's high dword only.
TEST(RaceDetector, BarrierCell_TensorArrivalCoversTheWholeCell) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell + 4, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kCell + 4, /*isWrite=*/true);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell + kBarrierCellBytes, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 1);
}

// The transfer is handed off to a wave that reads the cell once the phase
// completes, and its arrival with it.
TEST(RaceDetector, BarrierCell_TensorArrivalIsHandedOffWithItsTransfer) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  b.checkLdsWrite(/*wave=*/2, /*lane=*/0, kCell, kBarrierCellBytes);
  expectOneLdsRace(b, /*wave=*/2, kCell, /*isWrite=*/true);
  pollCell(b, 1);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  EXPECT_EQ(b.raceCount(), 1);
}

// A transfer that touches no LDS bytes is handed off for its arrival's cell.
TEST(RaceDetector, BarrierCell_TensorArrivalOfATransferWithNoLdsBytesIsHandedOff) {
  RaceTestBuilder b = cellBuilder();
  b.tensorLoadToLds(0, {});
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  expectOneLdsRace(b, /*wave=*/1, kCell, /*isWrite=*/true);
  pollCell(b, 1);
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  EXPECT_EQ(b.raceCount(), 1);
}

// The arrival's cell update is the only LDS evidence of a transfer that touches
// no LDS bytes. The issuing wave's wait does not order it for other waves, so
// it outlives registry compaction until a barrier does.
TEST(RaceDetector, BarrierCell_WaitedTransferWithNoLdsBytesKeepsItsArrivalForPeers) {
  RaceTestBuilder b = cellBuilder();
  const EventId transfer{0};
  b.tensorLoadToLds(0, {});
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  b.waitTensorcnt(0, 0);
  EXPECT_EQ(b.events().status(transfer), EventStatus::WAVE_COMPLETE);

  for (int i = 0; i < EventRegistry::kTrimAttemptInterval; ++i) {
    b.counterIssue(/*wave=*/0, amdgpu::WaitCounterType::VMCNT, MemoryOrderClass::VMEM);
    b.waitcnt(/*wave=*/0, /*vmcnt=*/0);
  }
  ASSERT_GT(b.events().trimmedCount(), 0);
  ASSERT_TRUE(b.events().contains(transfer));

  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  expectOneLdsRace(b, /*wave=*/1, kCell, /*isWrite=*/true);
  EXPECT_EQ(b.violations().front().conflictingEvent, transfer);
  EXPECT_TRUE(b.violations().front().conflictsWithBarrierArrive);

  b.barrier();
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  EXPECT_EQ(b.raceCount(), 1);
}

// An atomic of the cell's width cannot interleave with the arrival; any other
// write of the cell can.
TEST(RaceDetector, BarrierCell_TensorArrivalExemptsAnAtomicOfTheCellsWidth) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  IntervalSet cell;
  cell.append(kCell, kCell + kBarrierCellBytes);
  cell.finalize();
  const RaceDetector &detector = b.detector();
  const MemoryOrderClass order = MemoryOrderClass::LDS;
  EXPECT_FALSE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/true, order, kBarrierCellBytes));
  EXPECT_TRUE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/true, order, /*atomicBytes=*/4));
  EXPECT_TRUE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/true, order));
  EXPECT_FALSE(detector.mayConflict(cell, WaveId{1}, /*isWrite=*/false, order));
  detector.validateWrite(kCell, WaveId{1}, /*lane=*/0, kBarrierCellBytes, order, kBarrierCellBytes);
  EXPECT_EQ(b.raceCount(), 0);
}

// The cell leaves the checks when the transfer retires: the wave waits for the
// transfer and a barrier orders it for the other wave.
TEST(RaceDetector, BarrierCell_TensorArrivalRetiresWithItsTransfer) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  IntervalSet cell;
  cell.append(kCell, kCell + kBarrierCellBytes);
  cell.finalize();
  const MemoryOrderClass order = MemoryOrderClass::LDS;
  b.waitTensorcnt(0, 0);
  EXPECT_FALSE(b.detector().mayConflict(cell, WaveId{0}, /*isWrite=*/true, order));
  EXPECT_TRUE(b.detector().mayConflict(cell, WaveId{1}, /*isWrite=*/true, order));
  b.barrier();
  EXPECT_FALSE(b.detector().mayConflict(cell, WaveId{1}, /*isWrite=*/true, order));
  b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, BarrierCell_TensorArriveDoesNotHandOffPendingAsyncLoad) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0, kX);
  tensorLoad(b, 0, kY);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// Handing a pending operation off orders it for other waves. Its own wave
// still has to wait for it.
TEST(RaceDetector, BarrierCell_HandedOffOperationStillNeedsItsOwnWait) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  b.checkLdsRead(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/false);
}

// An operation that its wave waits for after the arrival stays handed off: the
// waves that acquired the handoff still skip it once it is in its wave's
// history.
TEST(RaceDetector, BarrierCell_HandoffSurvivesLaterCompletion) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  waitAsynccnt(b, 0);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A pending operation that an arrival hands off is carried only by arrivals
// that are ordered after it. A barrier signal waits for no memory
// counter (CDNA5 ISA 15.3, S_BARRIER_SIGNAL), so a barrier after the arrival
// does not order the pending operation for a wave that never read the cell.
TEST(RaceDetector, BarrierCell_HandoffIsNotCarriedByALaterBarrier) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// The same for a tensor load whose descriptor requests the arrival: the wave
// reaches the barrier while the transfer may still be moving data.
TEST(RaceDetector, BarrierCell_TensorHandoffIsNotCarriedByALaterBarrier) {
  RaceTestBuilder b = cellBuilder();
  tensorLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Tensor, /*completes=*/true);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// A DS arrive is not ordered after the wave's async loads, so it does not
// carry a pending async load that an earlier async arrive handed off.
TEST(RaceDetector, BarrierCell_AsyncHandoffIsNotCarriedByALaterDsArrive) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  b.cellArrive(0, kOtherCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1, kOtherCell);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// Nor does an async arrive carry a pending DS write that an earlier DS arrive
// handed off.
TEST(RaceDetector, BarrierCell_DsHandoffIsNotCarriedByALaterAsyncArrive) {
  RaceTestBuilder b = cellBuilder();
  dsWrite(b, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  b.cellArrive(0, kOtherCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1, kOtherCell);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/1, kX, /*isWrite=*/false);
}

// A later arrival of the same kind is ordered after the pending operation
// too, so a wave that reads only the later cell still acquires it.
TEST(RaceDetector, BarrierCell_HandoffIsCarriedByALaterArrivalOfItsKind) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  b.cellArrive(0, kOtherCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1, kOtherCell);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// Once its wave waits for it, a handed-off operation is completed like any
// other, and the wave's next barrier signal orders it.
TEST(RaceDetector, BarrierCell_HandoffCompletedBeforeABarrierIsOrderedByIt) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  waitAsynccnt(b, 0);
  b.barrier();
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A wave that acquired a pending operation through the cell carries it on: it
// read the cell after the arrival, so its own later signal follows the
// operation.
TEST(RaceDetector, BarrierCell_AcquiredHandoffIsCarriedByTheAcquirersBarrier) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  const BarrierRoundId round = RaceTestBuilder::namedRound(1, 0);
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1);
  signalAndComplete(b, round, {1, 2});
  b.waitPassed(2, round);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// An arrival releases the LDS operand reads its wave recorded before it. A
// read of the same DWORD after the arrival is recorded again, so a write that
// only the arrival orders still races with it.
TEST(RaceDetector, BarrierCell_OperandReadAfterArrivalIsRecordedAgain) {
  RaceTestBuilder b = cellBuilder();
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  b.ldsOperandRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  pollCell(b, 0);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// Two arrivals of different kinds into one phase of one cell: the second does
// not drop the handoff the first released into the phase.
TEST(RaceDetector, BarrierCell_HandoffSurvivesAnArrivalOfAnotherKindInTheSamePhase) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/false);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A handoff into a phase that has not completed is acquired once the phase
// does: the reader races before the last arrival and is ordered after it.
TEST(RaceDetector, BarrierCell_HandoffIsAcquiredOnceItsPhaseCompletes) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/false);
  pollCell(b, 2);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/2, kX, /*isWrite=*/false);

  b.clearViolations();
  b.cellArrive(1, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 2);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A pending DS read is handed off like a pending DS write: the returning
// arrive stays in order with it, so the wave that reads the cell may overwrite
// what it read.
TEST(RaceDetector, BarrierCell_RtnArriveHandsOffPendingDsRead) {
  RaceTestBuilder b = cellBuilder();
  dsRead(b, 1);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 0);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// The LDS lanes of a FLAT operation stay in order with DS instructions: "FLAT
// and LDS instructions issued from a single wave stay in order as they move
// through LDS" (CDNA5 ISA 5.7.1.3). A returning arrive therefore hands off a
// pending FLAT read of LDS; an async arrive, which is not ordered with LDS
// operations, does not.
TEST(RaceDetector, BarrierCell_RtnArriveHandsOffPendingFlatLdsRead) {
  RaceTestBuilder b = cellBuilder();
  b.flatLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.cellArrive(1, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 0);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, BarrierCell_AsyncArriveDoesNotHandOffPendingFlatLdsRead) {
  RaceTestBuilder b = cellBuilder();
  b.flatLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.cellArrive(1, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 0);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  expectOneLdsRace(b, /*wave=*/0, kX, /*isWrite=*/true);
}

// A FLAT read whose LDS access has completed, while its register result is
// still pending, is released on the wave's epoch like any completed access,
// not handed off.
TEST(RaceDetector, BarrierCell_FlatLdsReadWithACompletedLdsAccessIsReleased) {
  RaceTestBuilder b = cellBuilder();
  b.flatLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  b.waitcnt(1, /*vmcnt=*/-1, /*lgkmcnt=*/0);
  // An async arrive hands off no LDS operation, so only the release orders it.
  b.cellArrive(1, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 0);
  b.checkLdsWrite(/*wave=*/0, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// ----- The cell's own bytes -----

constexpr std::array kDsArrivals{Arrival::Ds, Arrival::Async};

// An arrival updates the cell atomically, so a read of the cell sees the old or
// the new state and does not race with it.
TEST(RaceDetector, BarrierCell_ReadOfCellDoesNotRaceWithPendingArrive) {
  for (Arrival kind : kDsArrivals) {
    SCOPED_TRACE(static_cast<int>(kind));
    RaceTestBuilder b = cellBuilder();
    b.cellArrive(0, kCell, kind, /*completes=*/true);
    pollCell(b, 1);
    EXPECT_EQ(b.raceCount(), 0);
  }
}

// A wave can poll a cell before any wave has arrived at it.
TEST(RaceDetector, BarrierCell_ArriveDoesNotRaceWithPendingRead) {
  for (Arrival kind : {Arrival::Ds, Arrival::Async, Arrival::Tensor}) {
    SCOPED_TRACE(static_cast<int>(kind));
    RaceTestBuilder b = cellBuilder();
    b.cellRead(1, kCell);
    b.cellArrive(0, kCell, kind, /*completes=*/true);
    EXPECT_EQ(b.raceCount(), 0);
  }
}

// A wave may poll a cell after its own async arrive. The arrive is in the
// async-load class and the poll in the LDS class, so the same-wave ordering
// rule does not cover them; the arrive's atomic update of the cell does.
TEST(RaceDetector, BarrierCell_OwnWaveReadAfterAsyncArriveIsNotARace) {
  RaceTestBuilder b = cellBuilder();
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 0);
  EXPECT_EQ(b.raceCount(), 0);
}

TEST(RaceDetector, BarrierCell_ArrivalsDoNotRaceWithEachOther) {
  for (Arrival first : kDsArrivals) {
    for (Arrival second : {Arrival::Ds, Arrival::Async, Arrival::Tensor}) {
      SCOPED_TRACE(testing::Message()
                   << static_cast<int>(first) << " then " << static_cast<int>(second));
      RaceTestBuilder b = cellBuilder();
      b.cellArrive(0, kCell, first, /*completes=*/false);
      b.cellArrive(1, kCell, second, /*completes=*/true);
      EXPECT_EQ(b.raceCount(), 0);
    }
  }
}

// A plain store that initializes the cell is ordinary LDS data: an arrival from
// another wave that nothing orders after it races with it.
TEST(RaceDetector, BarrierCell_UnorderedPlainWriteOfCellRaces) {
  for (Arrival kind : {Arrival::Ds, Arrival::Async, Arrival::Tensor}) {
    SCOPED_TRACE(static_cast<int>(kind));
    RaceTestBuilder b = cellBuilder();
    b.ldsWrite(/*wave=*/0, /*lane=*/0, kCell, kBarrierCellBytes, MemoryOrderClass::LDS,
               amdgpu::WaitCounterType::DSCNT);
    b.waitDscnt(0, 0);
    b.cellArrive(1, kCell, kind, /*completes=*/true);
    // The arrival reads the cell it updates.
    expectOneLdsRace(b, /*wave=*/1, kCell, /*isWrite=*/false);
  }
}

TEST(RaceDetector, BarrierCell_InitOrderedByBarrierIsSafe) {
  for (Arrival kind : {Arrival::Ds, Arrival::Async, Arrival::Tensor}) {
    SCOPED_TRACE(static_cast<int>(kind));
    RaceTestBuilder b = cellBuilder();
    b.ldsWrite(/*wave=*/0, /*lane=*/0, kCell, kBarrierCellBytes, MemoryOrderClass::LDS,
               amdgpu::WaitCounterType::DSCNT);
    b.waitDscnt(0, 0);
    b.barrier();
    b.cellArrive(1, kCell, kind, /*completes=*/true);
    EXPECT_EQ(b.raceCount(), 0);
  }
}

// A plain store over a cell another wave has arrived at.
TEST(RaceDetector, BarrierCell_PlainWriteOverPendingArriveRaces) {
  for (Arrival kind : kDsArrivals) {
    SCOPED_TRACE(static_cast<int>(kind));
    RaceTestBuilder b = cellBuilder();
    b.cellArrive(0, kCell, kind, /*completes=*/true);
    b.checkLdsWrite(/*wave=*/1, /*lane=*/0, kCell, kBarrierCellBytes);
    expectOneLdsRace(b, /*wave=*/1, kCell, /*isWrite=*/true);
  }
}

// ----- With barriers, retirement -----

// Wave 1 acquires wave 0's write through the cell and releases it to wave 2
// on a named barrier.
TEST(RaceDetector, BarrierCell_TransitiveThroughABarrier) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  const BarrierRoundId round = RaceTestBuilder::namedRound(1, 0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 1);
  signalAndComplete(b, round, {1, 2});
  b.waitPassed(2, round);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// Wave 1 acquires wave 0's write on a named barrier and releases it to wave 2
// through the cell.
TEST(RaceDetector, BarrierCell_BarrierReleaseCarriedThroughACell) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  const BarrierRoundId round = RaceTestBuilder::namedRound(1, 0);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  signalAndComplete(b, round, {0, 1});
  b.waitPassed(1, round);
  b.cellArrive(1, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 2);
  b.checkLdsRead(/*wave=*/2, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
}

// A released write leaves the LDS history once every other live wave has read
// the cell.
TEST(RaceDetector, BarrierCell_RetiresOnceEveryLiveWaveHasRead) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  pollCell(b, 1);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  pollCell(b, 2);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.raceCount(), 0);
}

// An operation handed off while pending stays in the history, ordered for the
// waves that acquired the handoff, until it retires like any other event:
// once its wave has completed it and every other live wave has acquired the
// epoch of that completion, which the wave's next release carries.
TEST(RaceDetector, BarrierCell_HandedOffOperationRetiresByItsCompletionEpoch) {
  RaceTestBuilder b = cellBuilder();
  asyncLoad(b, 0);
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1);
  b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  // The load and the arrival's update of the cell complete after the arrival.
  waitAsynccnt(b, 0);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 2u);
  // The wave's next arrival releases them, and the next read acquires them.
  b.cellArrive(0, kCell, Arrival::Async, /*completes=*/true);
  pollCell(b, 1);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.raceCount(), 0);
}

// A wave that ended without reading the cell does not hold the write back.
TEST(RaceDetector, BarrierCell_EndedWaveDoesNotBlockRetirement) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  b.endWave(1);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  pollCell(b, 2);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.raceCount(), 0);
}

// A wave that ends while it alone holds the write back does no retirement
// work; the next read of a cell by another wave retires the write.
TEST(RaceDetector, BarrierCell_WaveEndDefersRetirementToTheNextCellRead) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 2);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  b.endWave(1);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  pollCell(b, 2);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 0u);
  EXPECT_EQ(b.raceCount(), 0);
}

// The same for a returning arrive, which reads the cell.
TEST(RaceDetector, BarrierCell_WaveEndDefersRetirementToTheNextRtnArrive) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/3);
  dsWrite(b, 0);
  b.waitDscnt(0, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 2);
  b.endWave(1);
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  b.cellArrive(2, kOtherCell, Arrival::Ds, /*completes=*/true);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.raceCount(), 0);
}

// A pipeline that synchronizes only through cells, with no barrier, leaves no
// LDS history and no untrimmed events behind. Wave 0 fills a buffer and
// arrives at a "ready" cell; wave 1 waits for it, reads the buffer and arrives
// at a "free" cell; wave 0 waits for that before it refills.
TEST(RaceDetector, BarrierCell_LoopDoesNotAccumulate) {
  constexpr int kIterations = 3 * EventRegistry::kTrimAttemptInterval;
  constexpr int kEventsPerIteration = 5;
  constexpr int kReady = kCell;
  constexpr int kFree = kOtherCell;
  RaceTestBuilder b = cellBuilder();
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    dsWrite(b, 0);
    b.cellArrive(0, kReady, Arrival::Ds, /*completes=*/true);
    b.waitDscnt(0, 0);
    pollCell(b, 1, kReady);
    b.checkLdsRead(/*wave=*/1, /*lane=*/0, kX, /*bytes=*/4);
    b.cellArrive(1, kFree, Arrival::Ds, /*completes=*/true);
    b.waitDscnt(1, 0);
    pollCell(b, 0, kFree);
  }
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(b.detector().barrierCellCount(), 2u);
  // What a wave completes after an arrival is released by its next one, so the
  // last iteration leaves behind what each wave completed after its arrival:
  // wave 0's write, the update of the ready cell by its arrival and its poll
  // of the free cell, and the update of the free cell by wave 1's arrival.
  EXPECT_EQ(b.ldsWriteEventCount(), 1u);
  EXPECT_EQ(b.ldsReadEventCount(), 3u);
  EXPECT_EQ(b.barrierPendingEventCount(0), 3u);
  EXPECT_EQ(b.barrierPendingEventCount(1), 1u);
  // Every retired event has left the registry: what remains is the four
  // events above, whose completion nothing has released yet.
  EXPECT_EQ(b.events().totalAllocated(), kIterations * kEventsPerIteration);
  EXPECT_EQ(b.events().trimmedCount(), kIterations * kEventsPerIteration - 4);
  EXPECT_EQ(b.events().size(), 4);
}

// With no other wave, nothing holds an event back: it retires when it
// completes.
TEST(RaceDetector, BarrierCell_SingleWaveWorkgroup) {
  RaceTestBuilder b = cellBuilder(/*numWaves=*/1);
  dsWrite(b, 0);
  b.cellArrive(0, kCell, Arrival::Ds, /*completes=*/true);
  pollCell(b, 0);
  EXPECT_EQ(b.raceCount(), 0);
  EXPECT_EQ(b.ldsWriteEventCount(), 0u);
  EXPECT_EQ(b.ldsReadEventCount(), 0u);
}
