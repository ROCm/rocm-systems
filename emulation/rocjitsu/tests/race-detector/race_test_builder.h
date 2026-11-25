// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RaceTestBuilder: test helper for race detection logic.
//
// Drives RaceDetector + WaveRaceState directly — no instruction parser,
// no assembly, no emulator.

#pragma once

#include "race_test_instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"

#include <gtest/gtest.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

class RaceTestBuilder {
public:
  // Enable LDS WAW by default here so core tests exercise all race checks.
  RaceTestBuilder(
      int numWaves, int vgprs, int sgprs, int waveSize = 64, Dim3d wgId = Dim3d(0),
      CounterCapacities counterCapacities = counterCapacitiesForArch(rocjitsu::IsaFamily::Cdna4),
      bool checkLdsWaw = true)
      : waveSize_(waveSize), defaultExec_(waveSize == 64 ? ~0ULL : (1ULL << waveSize) - 1) {
    detector_ = std::make_unique<RaceDetector>(
        numWaves, vgprs, sgprs, wgId, [this](RaceViolation v) { violations_.push_back(v); },
        counterCapacities, /*ldsSizeBytes=*/64 * 1024, checkLdsWaw);
    for (int w = 0; w < numWaves; ++w) {
      waves_.push_back(&detector_->getWaveRaceState(w));
    }
    ended_.assign(numWaves, false);
    tensorTransfers_.assign(numWaves, EventId{});
  }

  // -- Memory events --

  /// Register a global load into VGPRs (tracked by vmcnt).
  void
  globalLoad(int wave, int vgprBase, int numRegs, uint64_t exec = 0, uint8_t byteMask = 0xF,
             MemoryOrderClass memoryOrder = defaultMemoryOrder(MemoryEventType::GLOBAL_TO_VGPR),
             std::optional<amdgpu::WaitCounterType> additionalWaitCounterType = std::nullopt) {
    if (!exec) {
      exec = defaultExec_;
    }
    ASSERT_TRUE(
        waves_[wave]->prepareForCounterIncrement(amdgpu::WaitCounterType::VMCNT).succeeded());
    if (additionalWaitCounterType) {
      ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(*additionalWaitCounterType).succeeded());
    }
    std::vector<uint32_t> regs(numRegs);
    for (int i = 0; i < numRegs; ++i) {
      regs[i] = vgprBase + i;
      waves_[wave]->checkVgprWrite(vgprBase + i, exec, byteMask, memoryOrder);
    }
    waves_[wave]->registerEvent(
        testInstruction(pc_++), MemoryEventType::GLOBAL_TO_VGPR, std::move(regs), exec, byteMask,
        CounterObligations{amdgpu::WaitCounterType::VMCNT, memoryOrder, additionalWaitCounterType},
        memoryOrder);
  }

  /// Register a global load with caller-supplied counter obligations.
  void
  globalLoadWithObligations(int wave, int vgprBase, int numRegs,
                            std::span<const amdgpu::MemoryCounterObligation> counterObligations,
                            uint64_t exec = 0) {
    if (!exec) {
      exec = defaultExec_;
    }
    const MemoryOrderClass memoryOrder = memoryOrderForObligations(counterObligations);
    std::vector<uint32_t> registers(numRegs);
    for (int i = 0; i < numRegs; ++i) {
      registers[i] = vgprBase + i;
      waves_[wave]->checkVgprWrite(vgprBase + i, exec, /*byteMask=*/0xF, memoryOrder);
    }
    waves_[wave]->registerEvent(testInstruction(pc_++), MemoryEventType::GLOBAL_TO_VGPR,
                                std::move(registers), exec,
                                /*byteMask=*/0xF, counterObligations, memoryOrder);
  }

  /// Register a Direct-to-LDS global load (tracked by vmcnt).
  /// ldsAddrs is per-active-lane; padded to waveSize internally.
  void globalToLds(int wave, std::vector<uint32_t> ldsAddrs, int bytesPerLane, uint64_t exec = 0) {
    if (!exec) {
      exec = defaultExec_;
    }
    constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::VMEM;
    ASSERT_TRUE(
        waves_[wave]->prepareForCounterIncrement(amdgpu::WaitCounterType::VMCNT).succeeded());
    ldsAddrs.resize(waveSize_, 0);
    // Validate each active lane's write against outstanding LDS accesses, as the plugin does.
    for (int lane = 0; lane < waveSize_; ++lane) {
      if (exec & (1ULL << lane)) {
        detector_->validateWrite(static_cast<int>(ldsAddrs[lane]), WaveId{wave}, lane, bytesPerLane,
                                 memoryOrder);
      }
    }
    waves_[wave]->registerLdsEvent(testInstruction(pc_++), MemoryEventType::GLOBAL_TO_LDS,
                                   /*registers=*/{}, exec, waveSize_, ldsAddrs, bytesPerLane,
                                   /*byteMask=*/0xF,
                                   CounterObligations{amdgpu::WaitCounterType::VMCNT, memoryOrder},
                                   memoryOrder);
  }

  /// Register a tensor DMA load into LDS (tracked by tensorcnt). The load
  /// writes every range; it is validated against outstanding LDS reads and writes.
  void tensorLoadToLds(int wave, std::vector<LdsByteRange> ranges) {
    tensorTransfer(wave, MemoryEventType::GLOBAL_TO_LDS, ranges);
  }

  /// Register a tensor DMA store from LDS (tracked by tensorcnt). The store
  /// reads every range; it is validated against outstanding LDS writes.
  void tensorStoreFromLds(int wave, std::vector<LdsByteRange> ranges) {
    tensorTransfer(wave, MemoryEventType::LDS_TO_GLOBAL, ranges);
  }

  /// Register a global store from VGPRs (tracked by vmcnt).
  /// Stores read VGPRs at issue time — no destination registers.
  void globalStore(int wave, uint64_t exec = 0) {
    if (!exec) {
      exec = defaultExec_;
    }
    constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::VMEM;
    ASSERT_TRUE(
        waves_[wave]->prepareForCounterIncrement(amdgpu::WaitCounterType::VMCNT).succeeded());
    waves_[wave]->registerEvent(testInstruction(pc_++), MemoryEventType::VGPR_TO_GLOBAL,
                                /*registers=*/{}, exec, /*byteMask=*/0xF,
                                CounterObligations{amdgpu::WaitCounterType::VMCNT, memoryOrder},
                                memoryOrder);
  }

  /// Register a scalar load into SGPRs with its architecture-specific counter.
  void scalarLoad(int wave, int sgprBase, int numRegs,
                  amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::LGKMCNT) {
    const uint8_t increment = numRegs > 1 ? 2 : 1;
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType, increment).succeeded());
    const std::array obligations{
        amdgpu::MemoryCounterObligation{waitCounterType, MemoryOrderClass::UNORDERED, increment}};
    waves_[wave]->registerScalarLoad(
        testInstruction(pc_++),
        RegisterRef{RegClass::SGPR, static_cast<uint16_t>(sgprBase), static_cast<uint8_t>(numRegs)},
        defaultExec_, obligations, MemoryOrderClass::UNORDERED);
  }

  /// Register a scalar load into TTMPs with its architecture-specific counter.
  void ttmpLoad(int wave, int ttmpBase, int numRegs,
                amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::LGKMCNT) {
    const uint8_t increment = numRegs > 1 ? 2 : 1;
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType, increment).succeeded());
    const std::array obligations{
        amdgpu::MemoryCounterObligation{waitCounterType, MemoryOrderClass::UNORDERED, increment}};
    waves_[wave]->registerScalarLoad(
        testInstruction(pc_++),
        RegisterRef{RegClass::TTMP, static_cast<uint16_t>(ttmpBase), static_cast<uint8_t>(numRegs)},
        defaultExec_, obligations, MemoryOrderClass::UNORDERED);
  }

  /// Register a scalar store so partial waits retain counter ordering.
  void scalarStore(int wave,
                   amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::LGKMCNT) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType).succeeded());
    waves_[wave]->registerEvent(testInstruction(pc_++), MemoryEventType::SCALAR_TO_GLOBAL, {},
                                defaultExec_, 0xF,
                                CounterObligations{waitCounterType, MemoryOrderClass::UNORDERED},
                                MemoryOrderClass::UNORDERED);
  }

  /// Apply issue-time backpressure before checking an operation's accesses.
  void prepareCounterIncrement(int wave, amdgpu::WaitCounterType counter) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(counter).succeeded());
  }

  void prepareMemoryIssue(int wave, const amdgpu::MemoryIssueInfo &info) {
    ASSERT_TRUE(waves_[wave]->prepareForMemoryIssue(info).succeeded());
  }

  // -- Operations on one explicit counter and completion class --
  //
  // Each applies issue-time backpressure for `increment` tokens on `counter`,
  // as the plugin does before an instruction's accesses, then registers one
  // event. They name the counter exactly, so they can exercise split counters
  // (LOADCNT, STORECNT, DSCNT, KMCNT, ASYNCCNT, TENSORCNT) directly.

  /// An operation with no destination register and no LDS bytes, such as a
  /// store to global memory.
  void counterOp(int wave, amdgpu::WaitCounterType counter, MemoryOrderClass order,
                 uint8_t increment = 1) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(counter, increment).succeeded());
    const std::array obligations{amdgpu::MemoryCounterObligation{counter, order, increment}};
    waves_[wave]->registerEvent(testInstruction(pc_++), MemoryEventType::VGPR_TO_GLOBAL,
                                /*registers=*/{}, defaultExec_, /*byteMask=*/0xF, obligations,
                                order);
  }

  /// A transfer that writes (GLOBAL_TO_LDS) or reads (LDS_TO_GLOBAL) LDS byte
  /// ranges, such as an async or tensor transfer. Its LDS accesses are checked
  /// as unordered, as the plugin checks async and tensor transfers.
  void counterLdsTransfer(int wave, amdgpu::WaitCounterType counter, MemoryOrderClass order,
                          MemoryEventType type, std::vector<LdsByteRange> ranges) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(counter).succeeded());
    for (const auto &range : ranges) {
      const auto bytes = static_cast<int>(
          detector_->ldsBytesInRange(range.address, range.bytes, /*elementBytes=*/1));
      if (bytes == 0) {
        continue;
      }
      const int addr = static_cast<int>(range.address);
      if (type == MemoryEventType::GLOBAL_TO_LDS) {
        detector_->validateWrite(addr, WaveId{wave}, /*lane=*/-1, bytes,
                                 MemoryOrderClass::UNORDERED);
      } else {
        detector_->validateRead(addr, WaveId{wave}, /*lane=*/-1, bytes,
                                MemoryOrderClass::UNORDERED);
      }
    }
    const std::array obligations{amdgpu::MemoryCounterObligation{counter, order}};
    waves_[wave]->registerLdsRangeEvent(testInstruction(pc_++), type, ranges, obligations, order);
  }

  /// Dispatch a wait on one counter, such as s_wait_loadcnt.
  void waitCounter(int wave, amdgpu::WaitCounterType counter, int threshold) {
    PendingWaitCount wait;
    wait.add(counter, threshold);
    waves_[wave]->dispatch(wait);
  }

  /// Register an LDS write and validate against outstanding reads and writes.
  void ldsWrite(int wave, int lane, int addr, int bytes,
                MemoryOrderClass memoryOrder = MemoryOrderClass::LDS,
                amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::LGKMCNT,
                std::optional<amdgpu::WaitCounterType> additionalWaitCounterType = std::nullopt) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType).succeeded());
    if (additionalWaitCounterType) {
      ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(*additionalWaitCounterType).succeeded());
    }
    detector_->validateWrite(addr, WaveId{wave}, lane, bytes, memoryOrder);
    std::vector<uint32_t> ldsAddrs(waveSize_, 0);
    ldsAddrs[lane] = addr;
    uint64_t laneMask = 1ULL << lane;
    waves_[wave]->registerLdsEvent(
        testInstruction(pc_++), MemoryEventType::VGPR_TO_LDS,
        /*registers=*/{}, laneMask, waveSize_, ldsAddrs, bytes,
        /*byteMask=*/0xF,
        CounterObligations{waitCounterType, memoryOrder, additionalWaitCounterType}, memoryOrder);
  }

  /// Register an LDS read and validate against outstanding writes.
  /// byteMask: which bytes of the destination VGPR are written by this load
  /// (0xF=full, 0x3=lo D16, 0xC=hi D16). Used for byte-level race tracking.
  void ldsRead(int wave, int lane, int addr, int bytes, int vgprDst, uint8_t byteMask = 0xF,
               amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::LGKMCNT,
               MemoryOrderClass memoryOrder = MemoryOrderClass::LDS,
               std::optional<amdgpu::WaitCounterType> additionalWaitCounterType = std::nullopt) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType).succeeded());
    if (additionalWaitCounterType) {
      ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(*additionalWaitCounterType).succeeded());
    }
    detector_->validateRead(addr, WaveId{wave}, lane, bytes, memoryOrder);
    std::vector<uint32_t> ldsAddrs(waveSize_, 0);
    ldsAddrs[lane] = addr;
    uint64_t laneMask = 1ULL << lane;
    std::vector<uint32_t> regs = {static_cast<uint32_t>(vgprDst)};
    waves_[wave]->registerLdsEvent(
        testInstruction(pc_++), MemoryEventType::LDS_TO_VGPR, std::move(regs), laneMask, waveSize_,
        ldsAddrs, bytes, byteMask,
        CounterObligations{waitCounterType, memoryOrder, additionalWaitCounterType}, memoryOrder);
  }

  /// Inject an unordered LDS read with independent VMCNT and LGKMCNT obligations.
  void unorderedLdsRead(int wave, int lane, int addr, int bytes, int vgprDst) {
    ldsRead(wave, lane, addr, bytes, vgprDst, /*byteMask=*/0xF, amdgpu::WaitCounterType::VMCNT,
            MemoryOrderClass::UNORDERED, amdgpu::WaitCounterType::LGKMCNT);
  }

  /// Inject an unordered LDS write with independent VMCNT and LGKMCNT obligations.
  void unorderedLdsWrite(int wave, int lane, int addr, int bytes) {
    ldsWrite(wave, lane, addr, bytes, MemoryOrderClass::UNORDERED, amdgpu::WaitCounterType::VMCNT,
             amdgpu::WaitCounterType::LGKMCNT);
  }

  /// Register a routed FLAT read of LDS. Its LDS access completes with
  /// lgkmcnt, before the destination VGPR's writeback completes with vmcnt.
  void flatLdsRead(int wave, int lane, int addr, int bytes, int vgprDst) {
    constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::UNORDERED;
    ASSERT_TRUE(
        waves_[wave]->prepareForCounterIncrement(amdgpu::WaitCounterType::VMCNT).succeeded());
    ASSERT_TRUE(
        waves_[wave]->prepareForCounterIncrement(amdgpu::WaitCounterType::LGKMCNT).succeeded());
    detector_->validateRead(addr, WaveId{wave}, lane, bytes, MemoryOrderClass::LDS);
    std::vector<uint32_t> ldsAddrs(waveSize_, 0);
    ldsAddrs[lane] = addr;
    waves_[wave]->registerLdsEvent(testInstruction(pc_++), MemoryEventType::LDS_TO_VGPR,
                                   {static_cast<uint32_t>(vgprDst)}, uint64_t{1} << lane, waveSize_,
                                   ldsAddrs, bytes, /*byteMask=*/0xF,
                                   CounterObligations{amdgpu::WaitCounterType::VMCNT, memoryOrder,
                                                      amdgpu::WaitCounterType::LGKMCNT},
                                   memoryOrder, /*ldsLaneMask=*/~uint64_t{0}, /*elementBytes=*/0,
                                   LdsAccess{.uses_flat_lds = true});
  }

  /// Register a DS atomic that updates `bytes` bytes at `addr` in place, on
  /// `waitCounterType` in the LDS class.
  void ldsAtomic(int wave, int lane, int addr, int bytes,
                 amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::DSCNT) {
    registerDsAtomic(wave, lane, addr, bytes, waitCounterType);
  }

  /// Register a DS atomic that also reads a second LDS operand at
  /// `sourceAddr`, attached to the event as the plugin attaches an SRC2 source.
  void ldsSrc2Atomic(int wave, int lane, int addr, int sourceAddr, int bytes,
                     amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::DSCNT) {
    const EventId event = registerDsAtomic(wave, lane, addr, bytes, waitCounterType);
    ASSERT_TRUE(event.isValid());
    IntervalSet source;
    source.append(sourceAddr, sourceAddr + bytes);
    source.finalize();
    detector_->attachSrc2Source(event, std::move(source));
  }

  /// Register a DS write issued with no active lane: it counts on
  /// `waitCounterType` and touches no LDS bytes.
  void ldsWriteNoLanes(int wave,
                       amdgpu::WaitCounterType waitCounterType = amdgpu::WaitCounterType::DSCNT) {
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType).succeeded());
    const std::vector<uint32_t> ldsAddrs(waveSize_, 0);
    waves_[wave]->registerLdsEvent(
        testInstruction(pc_++), MemoryEventType::VGPR_TO_LDS, /*registers=*/{}, /*execMask=*/0,
        waveSize_, ldsAddrs, /*bytesPerLane=*/4, /*byteMask=*/0xF,
        CounterObligations{waitCounterType, MemoryOrderClass::LDS}, MemoryOrderClass::LDS);
  }

  /// Register a routed FLAT store to LDS. Its LDS access completes with
  /// `ldsCounter`, independently of the store's `storeCounter`.
  void flatLdsWrite(int wave, int lane, int addr, int bytes,
                    amdgpu::WaitCounterType storeCounter = amdgpu::WaitCounterType::STORECNT,
                    amdgpu::WaitCounterType ldsCounter = amdgpu::WaitCounterType::DSCNT) {
    constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::UNORDERED;
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(storeCounter).succeeded());
    ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(ldsCounter).succeeded());
    detector_->validateWrite(addr, WaveId{wave}, lane, bytes, MemoryOrderClass::LDS);
    std::vector<uint32_t> ldsAddrs(waveSize_, 0);
    ldsAddrs[lane] = addr;
    waves_[wave]->registerLdsEvent(
        testInstruction(pc_++), MemoryEventType::VGPR_TO_LDS,
        /*registers=*/{}, uint64_t{1} << lane, waveSize_, ldsAddrs, bytes, /*byteMask=*/0xF,
        CounterObligations{storeCounter, memoryOrder, ldsCounter}, memoryOrder,
        /*ldsLaneMask=*/~uint64_t{0}, /*elementBytes=*/0, LdsAccess{.uses_flat_lds = true});
  }

  // -- Sync --

  /// Dispatch s_waitcnt. -1 means "don't change this counter".
  void waitcnt(int wave, int vmcnt = -1, int lgkmcnt = -1) {
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::VMCNT, vmcnt);
    wait.add(amdgpu::WaitCounterType::LGKMCNT, lgkmcnt);
    waves_[wave]->dispatch(wait);
  }

  void waitKmcnt(int wave, int kmcnt) {
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::KMCNT, kmcnt);
    waves_[wave]->dispatch(wait);
  }

  void waitTensorcnt(int wave, int tensorcnt) {
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::TENSORCNT, tensorcnt);
    waves_[wave]->dispatch(wait);
  }

  void waitDscnt(int wave, int dscnt) {
    PendingWaitCount wait;
    wait.add(amdgpu::WaitCounterType::DSCNT, dscnt);
    waves_[wave]->dispatch(wait);
  }

  /// A single-instruction workgroup barrier (s_barrier): every live wave
  /// signals, the round completes, and every live wave passes its wait, as the
  /// simulator reports it.
  void barrier() { barrier(std::nullopt); }

  /// The same, with every wave signalling from the barrier instruction at
  /// `barrierPc`.
  void barrierAt(uint64_t barrierPc) { barrier(barrierPc); }

  void barrier(std::optional<uint64_t> barrierPc) {
    const BarrierRoundId round = workgroupRound(nextWorkgroupGeneration_++);
    const std::vector<int> members = liveWaves();
    for (int wave : members) {
      if (barrierPc) {
        signalAt(wave, round, *barrierPc);
      } else {
        signal(wave, round);
      }
    }
    completeRound(round, members);
    for (int wave : members) {
      waitPassed(wave, round);
    }
  }

  // -- Split barriers (s_barrier_signal / s_barrier_wait) --

  /// The simulator's completion bits for the workgroup and named barriers.
  static constexpr uint8_t kWorkgroupBarrier = 1;
  static constexpr uint8_t kNamedBarrier = 0;

  static BarrierRoundId workgroupRound(uint64_t generation) {
    return {.barrier = kWorkgroupBarrier, .namedId = 0, .generation = generation};
  }

  static BarrierRoundId namedRound(uint32_t namedId, uint64_t generation) {
    return {.barrier = kNamedBarrier, .namedId = namedId, .generation = generation};
  }

  void signal(int wave, BarrierRoundId round) { detector_->barrierSignaled(WaveId{wave}, round); }

  /// Signal `round` from the barrier instruction at `barrierPc`, as the plugin
  /// reports a signal the wave's newest instruction issued.
  void signalAt(int wave, BarrierRoundId round, uint64_t barrierPc) {
    const InstructionSnapshot barrier = testInstruction(barrierPc);
    detector_->barrierSignaled(WaveId{wave}, round, &barrier);
  }

  /// Complete `round`, arming the wait of each wave in `armed`: the waves
  /// whose completion bit the round sets. A wave whose bit an earlier round
  /// left set is not armed, and acquires that round when it waits. Workgroup
  /// rounds also order the events of waves that ended before the round
  /// completed.
  void completeRound(BarrierRoundId round, const std::vector<int> &armed) {
    std::vector<WaveId> ids;
    for (int wave : armed) {
      ids.push_back(WaveId{wave});
    }
    detector_->barrierRoundCompleted(round, ids, round.barrier == kWorkgroupBarrier);
  }

  void waitPassed(int wave, BarrierRoundId round) {
    detector_->barrierWaitPassed(WaveId{wave}, round);
  }

  /// End a wave: apply s_endpgm's implicit wait for every counter, as the
  /// plugin does when a wave halts, then report the end.
  void endWave(int wave) {
    PendingWaitCount wait;
    for (auto counter : {amdgpu::WaitCounterType::VMCNT, amdgpu::WaitCounterType::LGKMCNT,
                         amdgpu::WaitCounterType::EXPCNT, amdgpu::WaitCounterType::VSCNT,
                         amdgpu::WaitCounterType::LOADCNT, amdgpu::WaitCounterType::STORECNT,
                         amdgpu::WaitCounterType::DSCNT, amdgpu::WaitCounterType::KMCNT,
                         amdgpu::WaitCounterType::TENSORCNT, amdgpu::WaitCounterType::ASYNCCNT,
                         amdgpu::WaitCounterType::SAMPLECNT}) {
      wait.add(counter, 0);
    }
    waves_[wave]->dispatch(wait);
    detector_->waveEnded(WaveId{wave});
    ended_[wave] = true;
  }

  size_t openBarrierRounds() const { return detector_->openBarrierRounds(); }

  /// The most recent barrier each LDS access of `wave` crossed in flight, as
  /// the PC of the access to the PC of the barrier, over the wave's accesses
  /// the detector still checks: those in flight and those completed but not
  /// yet retired. An access that crossed no barrier in flight is absent.
  std::map<uint64_t, uint64_t> barriersCrossedInFlight(int wave) const {
    const EventRegistry &events = detector_->events();
    // A wave that has acquired every epoch has passed every barrier.
    constexpr uint32_t kEveryEpoch = std::numeric_limits<uint32_t>::max();
    std::map<uint64_t, uint64_t> crossed;
    const auto collect = [&](const std::vector<EventId> &list) {
      for (const EventId event : list) {
        if (const InstructionSnapshot *barrier =
                events.barrierCrossedInFlight(event, kEveryEpoch)) {
          crossed[events.pc(event)] = barrier->pc();
        }
      }
    };
    collect(waves_[wave]->getWaveMemoryEvents());
    collect(waves_[wave]->getBarrierPendingEvents());
    return crossed;
  }

  /// The PC the next registered event gets. Each event has its own.
  uint64_t nextPc() const { return static_cast<uint64_t>(pc_); }

  // -- LDS barrier cells (ds_atomic_*barrier_arrive, tensor DMA arrival) --

  /// Arrive at the barrier cell at `cell`, as the plugin does: the DS arrive
  /// instructions validate and register an aligned 64-bit atomic on the cell,
  /// on DSCNT in the LDS class or on ASYNCCNT in the async-load class; a tensor
  /// transfer's arrival is validated and attaches the cell to the wave's
  /// latest tensor transfer, if it has issued one since its last tensor
  /// arrival. `completes` says whether the arrival changes the cell's phase.
  void cellArrive(int wave, int cell, BarrierCellArrival kind, bool completes) {
    const bool tensor = kind == BarrierCellArrival::Tensor;
    const bool ds = kind == BarrierCellArrival::Ds;
    const MemoryOrderClass order = tensor ? MemoryOrderClass::UNORDERED
                                   : ds   ? MemoryOrderClass::LDS
                                          : MemoryOrderClass::ASYNC_LOAD;
    const auto counter = ds ? amdgpu::WaitCounterType::DSCNT : amdgpu::WaitCounterType::ASYNCCNT;
    const int lane = tensor ? -1 : 0;
    if (!tensor) {
      ASSERT_TRUE(waves_[wave]->prepareForCounterIncrement(counter).succeeded());
    }
    // An arrival updates the cell atomically: it is checked as a read, against
    // writes of the cell, and never against reads of it.
    detector_->validateRead(cell, WaveId{wave}, lane, kBarrierCellBytes, order, kBarrierCellBytes);
    if (tensor) {
      if (const EventId transfer = std::exchange(tensorTransfers_[wave], {}); transfer.isValid()) {
        detector_->attachBarrierArrive(transfer, static_cast<uint32_t>(cell));
      }
    } else {
      IntervalSet intervals;
      intervals.append(cell, cell + kBarrierCellBytes);
      intervals.finalize();
      const std::array obligations{amdgpu::MemoryCounterObligation{counter, order}};
      waves_[wave]->registerEventWithIntervals(
          testInstruction(pc_++), ds ? MemoryEventType::LDS_TO_VGPR : MemoryEventType::VGPR_TO_LDS,
          /*registers=*/{}, /*execMask=*/1, /*byteMask=*/0xF, std::move(intervals), obligations,
          order, /*lastRegisterByteMask=*/0,
          LdsAccess{.read_modify_write = true,
                    .aligned_atomic_bytes = kBarrierCellBytes,
                    .barrier_arrive = true});
    }
    detector_->barrierCellArrived(WaveId{wave}, static_cast<uint32_t>(cell), kind, completes);
  }

  /// A DS load of `bytes` bytes at `addr` on DSCNT, such as a poll of a barrier
  /// cell: validated and registered like any LDS read, then offered to the
  /// detector as a read of whichever barrier cells it overlaps.
  void cellRead(int wave, int addr, int vgprDst, int bytes = kBarrierCellBytes) {
    ldsRead(wave, /*lane=*/0, addr, bytes, vgprDst, /*byteMask=*/0xF,
            amdgpu::WaitCounterType::DSCNT);
    IntervalSet intervals;
    intervals.append(addr, addr + bytes);
    intervals.finalize();
    detector_->acquireBarrierCells(WaveId{wave}, intervals);
  }

  // -- Trigger race checks --

  /// Check a VGPR read for races against pending loads.
  /// byteMask selects which bytes of the 4-byte register are read:
  ///   0xF = all 4 bytes (default, full 32-bit read)
  ///   0x3 = lo 2 bytes (D16 lo half)
  ///   0xC = hi 2 bytes (D16 hi half)
  /// A race fires only when the pending load's bytes overlap the read's bytes.
  void checkVgprRead(int wave, int reg, int lane, uint8_t byteMask = 0xF) {
    waves_[wave]->checkVgprReadLanes(reg, uint64_t{1} << lane, byteMask);
  }

  void checkVgprReadLanes(int wave, int reg, uint64_t laneMask, uint8_t byteMask = 0xF) {
    waves_[wave]->checkVgprReadLanes(reg, laneMask, byteMask);
  }

  void checkVgprWrite(int wave, int reg, int lane, uint8_t byteMask = 0xF) {
    waves_[wave]->checkVgprWriteLanes(reg, uint64_t{1} << lane, byteMask);
  }

  void checkVgprWriteLanes(int wave, int reg, uint64_t laneMask, uint8_t byteMask = 0xF) {
    waves_[wave]->checkVgprWriteLanes(reg, laneMask, byteMask);
  }

  void checkSgprRead(int wave, int reg, int width = 1) {
    waves_[wave]->checkScalarRead(
        RegisterRef{RegClass::SGPR, static_cast<uint16_t>(reg), static_cast<uint8_t>(width)});
  }

  void checkSgprWrite(int wave, int reg, int width = 1) {
    waves_[wave]->checkScalarWrite(
        RegisterRef{RegClass::SGPR, static_cast<uint16_t>(reg), static_cast<uint8_t>(width)});
  }

  void checkTtmpRead(int wave, int reg) {
    waves_[wave]->checkScalarRead(RegisterRef{RegClass::TTMP, static_cast<uint16_t>(reg), 1});
  }

  void checkTtmpWrite(int wave, int reg, int width = 1) {
    waves_[wave]->checkScalarWrite(
        RegisterRef{RegClass::TTMP, static_cast<uint16_t>(reg), static_cast<uint8_t>(width)});
  }

  void checkLdsRead(int wave, int lane, int addr, int bytes,
                    MemoryOrderClass memoryOrder = MemoryOrderClass::LDS) {
    detector_->validateRead(addr, WaveId{wave}, lane, bytes, memoryOrder);
  }

  /// A synchronous instruction reads `bytes` of LDS at `addr` as an operand.
  /// The read completes at once; other waves still need a barrier to order it.
  void ldsOperandRead(int wave, int lane, int addr, int bytes) {
    waves_[wave]->recordLdsOperandRead(testInstruction(pc_++), static_cast<uint32_t>(addr),
                                       static_cast<uint32_t>(bytes), static_cast<uint32_t>(lane));
  }

  void checkLdsWrite(int wave, int lane, int addr, int bytes,
                     MemoryOrderClass memoryOrder = MemoryOrderClass::LDS) {
    detector_->validateWrite(addr, WaveId{wave}, lane, bytes, memoryOrder);
  }

  // -- Results --

  bool hasRace() const { return !violations_.empty(); }
  int raceCount() const { return static_cast<int>(violations_.size()); }
  const std::vector<RaceViolation> &violations() const { return violations_; }

  bool hasVgprRace(int reg) const {
    for (const auto &v : violations_) {
      if (v.space == RaceViolation::Space::VGPR && v.index == reg) {
        return true;
      }
    }
    return false;
  }

  bool hasSgprRace(int reg) const {
    for (const auto &v : violations_) {
      if (v.space == RaceViolation::Space::SGPR && v.index == reg) {
        return true;
      }
    }
    return false;
  }

  bool hasTtmpRace(int reg) const {
    for (const auto &v : violations_) {
      if (v.space == RaceViolation::Space::TTMP && v.index == reg) {
        return true;
      }
    }
    return false;
  }

  bool hasLdsRace(int addr) const {
    for (const auto &v : violations_) {
      if (v.space == RaceViolation::Space::LDS && v.index == addr) {
        return true;
      }
    }
    return false;
  }

  void clearViolations() { violations_.clear(); }

  const EventRegistry &events() const { return detector_->events(); }
  const RaceDetector &detector() const { return *detector_; }

  /// LDS events still checked against other waves' accesses.
  size_t ldsWriteEventCount() const { return detector_->liveLdsWriteEvents(); }
  size_t ldsReadEventCount() const { return detector_->liveLdsReadEvents(); }

  /// Completed LDS events of `wave` that a barrier has not yet retired.
  size_t barrierPendingEventCount(int wave) const {
    return waves_[wave]->getBarrierPendingEvents().size();
  }

private:
  std::vector<int> liveWaves() const {
    std::vector<int> live;
    for (int wave = 0; wave < static_cast<int>(waves_.size()); ++wave) {
      if (!ended_[wave]) {
        live.push_back(wave);
      }
    }
    return live;
  }

  /// A one-lane DS atomic on `waitCounterType` in the LDS class, validated as a
  /// read and a write of its bytes.
  EventId registerDsAtomic(int wave, int lane, int addr, int bytes,
                           amdgpu::WaitCounterType waitCounterType) {
    constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::LDS;
    EXPECT_TRUE(waves_[wave]->prepareForCounterIncrement(waitCounterType).succeeded());
    const auto atomicBytes = static_cast<uint8_t>(bytes);
    detector_->validateRead(addr, WaveId{wave}, lane, bytes, memoryOrder, atomicBytes);
    detector_->validateWrite(addr, WaveId{wave}, lane, bytes, memoryOrder, atomicBytes);
    std::vector<uint32_t> ldsAddrs(waveSize_, 0);
    ldsAddrs[lane] = addr;
    return waves_[wave]->registerLdsEvent(
        testInstruction(pc_++), MemoryEventType::VGPR_TO_LDS, /*registers=*/{}, uint64_t{1} << lane,
        waveSize_, ldsAddrs, bytes, /*byteMask=*/0xF,
        CounterObligations{waitCounterType, memoryOrder}, memoryOrder,
        /*ldsLaneMask=*/~uint64_t{0}, /*elementBytes=*/0,
        LdsAccess{.read_modify_write = true, .aligned_atomic_bytes = atomicBytes});
  }

  /// A transfer has no lanes; its violations report lane -1. Validates and
  /// registers the same bytes as the plugin's tensor DMA hook.
  void tensorTransfer(int wave, MemoryEventType type, std::span<const LdsByteRange> ranges) {
    // Completion is in issue order (TENSOR); LDS accesses are checked as
    // unordered, a conservative rule, as in the plugin.
    constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::TENSOR;
    constexpr MemoryOrderClass ldsAccessOrder = MemoryOrderClass::UNORDERED;
    for (const auto &range : ranges) {
      const auto bytes = static_cast<int>(
          detector_->ldsBytesInRange(range.address, range.bytes, /*elementBytes=*/1));
      if (bytes == 0) {
        continue;
      }
      const int addr = static_cast<int>(range.address);
      if (type == MemoryEventType::GLOBAL_TO_LDS) {
        detector_->validateWrite(addr, WaveId{wave}, /*lane=*/-1, bytes, ldsAccessOrder);
      } else {
        detector_->validateRead(addr, WaveId{wave}, /*lane=*/-1, bytes, ldsAccessOrder);
      }
    }
    const std::array obligations{
        amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::TENSORCNT, memoryOrder}};
    tensorTransfers_[wave] = waves_[wave]->registerLdsRangeEvent(testInstruction(pc_++), type,
                                                                 ranges, obligations, memoryOrder);
  }

  std::unique_ptr<RaceDetector> detector_;
  std::vector<WaveRaceState *> waves_;
  std::vector<RaceViolation> violations_;
  int waveSize_;
  uint64_t defaultExec_;
  int pc_ = 0; // Auto-incrementing fake PC for event registration.
  std::vector<bool> ended_;
  /// Each wave's latest tensor transfer that no tensor arrival has taken.
  std::vector<EventId> tensorTransfers_;
  uint64_t nextWorkgroupGeneration_ = 0;
};

} // namespace rocjitsu::plugins::race_detector
