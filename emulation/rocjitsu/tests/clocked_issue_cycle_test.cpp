// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file clocked_issue_cycle_test.cpp
/// @brief ComputeUnitCore::run_issue_cycle(): the per-cycle entry point for a
/// clocked driver that chooses which waves issue.

#include "compute_unit_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

constexpr uint64_t kProgram = 0x1000;
constexpr uint64_t kVectorProgram = 0x2000;
constexpr uint32_t kMovS5 = 0xBE850087u;      // s_mov_b32 s5, 7
constexpr uint32_t kNop = 0xBF800000u;        // s_nop 0
constexpr uint32_t kEndpgm = 0xBFB00000u;     // s_endpgm
constexpr uint32_t kMoveVector = 0x7E000281u; // v_mov_b32 v0, 1

constexpr uint32_t kSlots = 2;
constexpr uint32_t kSgprs = 104;
constexpr uint32_t kVgprs = 256;

/// Initialize the two-slot CU in @p cu over @p memory.
void make_cu(std::unique_ptr<ComputeUnitCore> &cu, GpuMemory &memory, L2Cache &l2,
             rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna4) {
  l2.set_backing_memory(&memory);
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.num_wf_slots = kSlots;
  config.sgprs_per_wf = kSgprs;
  config.vgprs_per_wf = kVgprs;
  config.lds_size_kb = 64;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "clocked_cu", config, &memory, &l2));
}

/// Identity translation whose instruction fetches can be made to retry.
class RetryingFetchTranslator final : public AddressSpaceTranslator {
public:
  VmTranslationResult translate(uint64_t address, std::size_t size,
                                VmAccessKind access) const override {
    if (access == VmAccessKind::Execute && fetch_unavailable) {
      return {.outcome = VmAccessOutcome::Unavailable, .translation = {}};
    }
    return identity_.translate(address, size, access);
  }

  bool fetch_unavailable = true;

private:
  IdentityAddressSpaceTranslator identity_;
};

class ClockedIssueCycleTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
    const std::array words{kMovS5, kNop, kEndpgm};
    for (size_t i = 0; i < words.size(); ++i) {
      memory.write32(kProgram + i * 4, words[i]);
    }
    for (size_t i = 0; i < 4; ++i) {
      memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
    }
    // Each wave is its own workgroup; slots fill in order.
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      waves[slot] = cu->dispatch_wf(/*wg_id=*/slot, kProgram, kSgprs, kVgprs);
      ASSERT_NE(waves[slot], nullptr);
      ASSERT_EQ(waves[slot]->wf_id(), slot);
    }
  }

  void TearDown() override {
    for (auto *wave : waves) {
      if (wave && !wave->is_halted()) {
        wave->halt();
      }
    }
  }

  GpuMemory memory{"clocked_memory"};
  L2Cache l2{"clocked_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  std::array<Wavefront *, kSlots> waves{};
};

TEST_F(ClockedIssueCycleTest, IssuesOnlySelectedSlots) {
  EXPECT_EQ(cu->run_issue_cycle(0b10), 0b10u);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_EQ(waves[1]->pc, kProgram + 4);
  EXPECT_EQ(cu->read_sgpr(waves[1]->sgpr_alloc().base + 5), 7u);

  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_EQ(waves[1]->pc, kProgram + 4);

  EXPECT_EQ(cu->run_issue_cycle(0b11), 0b11u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
  EXPECT_EQ(waves[1]->pc, kProgram + 8);
}

TEST_F(ClockedIssueCycleTest, HaltedWaveDoesNotIssueAndLeavesItsSlot) {
  for (int cycle = 0; cycle < 3; ++cycle) {
    (void)cu->run_issue_cycle(0b01);
  }
  EXPECT_TRUE(waves[0]->is_halted());
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_FALSE(waves[1]->is_halted());
  EXPECT_EQ(waves[1]->pc, kProgram);
}

TEST_F(ClockedIssueCycleTest, SleepCountsDownWhetherOrNotSelected) {
  waves[0]->set_sleep_cycles(2);
  // Unselected: the sleep still burns one count per cycle.
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->sleep_cycles(), 1u);
  // Selected while sleeping: the cycle is spent sleeping, not issuing.
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_EQ(waves[0]->sleep_cycles(), 0u);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
}

TEST_F(ClockedIssueCycleTest, WaitingWavesProgressWithNothingSelected) {
  // No counters are outstanding, so the wait is satisfied and the drain is done.
  waves[0]->set_state(WfState::WAITCNT);
  waves[1]->set_state(WfState::ENDING);
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  EXPECT_EQ(waves[0]->pc, kProgram);
  EXPECT_TRUE(waves[1]->is_halted());
}

TEST_F(ClockedIssueCycleTest, WaitsProgressAfterChangingWaitKindAndReusingSlot) {
  waves[0]->set_state(WfState::WAITCNT);
  waves[1]->set_state(WfState::WAITCNT);
  waves[0]->set_state(WfState::ENDING);
  waves[0]->halt();
  ASSERT_EQ(cu->dispatch_wf(/*wg_id=*/2, kProgram, kSgprs, kVgprs), waves[0]);
  EXPECT_EQ(cu->run_issue_cycle(0), 0u);
  EXPECT_EQ(waves[1]->state(), WfState::RUNNING);

  waves[0]->set_state(WfState::WAITCNT);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
}

TEST_F(ClockedIssueCycleTest, RetriedFetchDoesNotIssue) {
  GpuVm vm;
  auto translator = std::make_shared<RetryingFetchTranslator>();
  const AddressSpaceHandle address_space =
      vm.register_address_space(0, translator, std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  waves[0]->set_address_space(address_space);

  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_EQ(waves[0]->state(), WfState::RUNNING);
  EXPECT_EQ(waves[0]->pc, kProgram);

  translator->fetch_unavailable = false;
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(waves[0]->pc, kProgram + 4);
  EXPECT_EQ(cu->read_sgpr(waves[0]->sgpr_alloc().base + 5), 7u);
}

TEST(ClockedIssueCycleVskipTest, SkippedInstructionDoesNotIssue) {
  GpuMemory memory{"vskip_memory"};
  L2Cache l2{"vskip_l2"};
  // VSKIP is a CDNA mode bit.
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, rocjitsu::IsaFamily::Cdna3));
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kVectorProgram + i * 4, i == 0 ? kMoveVector : kNop);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kVectorProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_mode_raw(wave->mode_raw() | Wavefront::VSKIP_BIT);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0u);
  EXPECT_EQ(wave->pc, kVectorProgram + 4);
  wave->set_mode_raw(wave->mode_raw() & ~Wavefront::VSKIP_BIT);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(wave->pc, kVectorProgram + 8);
  wave->halt();
}

TEST(ClockedIssueCycleReservationTest, ReservationHandlerSeesEachReservedSlot) {
  GpuMemory memory{"reservation_memory"};
  L2Cache l2{"reservation_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  std::vector<std::pair<uint32_t, uint64_t>> reserved;
  cu->set_wave_reservation_handler([&](Wavefront &wf) {
    reserved.emplace_back(wf.wf_id(), wf.dispatch_generation());
    EXPECT_EQ(wf.state(), WfState::RUNNING);
    EXPECT_EQ(wf.pc, kProgram);
  });
  Wavefront *first = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  Wavefront *second = cu->dispatch_wf(/*wg_id=*/1, kProgram, kSgprs, kVgprs);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_EQ(reserved.size(), 2u);
  EXPECT_EQ(reserved[0].first, 0u);
  EXPECT_EQ(reserved[1].first, 1u);
  // A slot reused after its wave halts is reserved again, with a new generation.
  const uint64_t generation = first->dispatch_generation();
  first->halt();
  // A third workgroup takes the slot the first wave freed.
  ASSERT_EQ(cu->dispatch_wf(/*wg_id=*/2, kProgram, kSgprs, kVgprs), first);
  ASSERT_EQ(reserved.size(), 3u);
  EXPECT_EQ(reserved[2].first, 0u);
  EXPECT_NE(reserved[2].second, generation);
  first->halt();
  second->halt();
}

/// flat_load_b32 v2, v[0:1] (gfx1201).
constexpr std::array<uint32_t, 3> kFlatLoadV2 = {0xEC05007Cu, 0x00000002u, 0x00000000u};
constexpr uint64_t kSharedAperture = uint64_t{1} << 40;
constexpr uint64_t kGlobalData = 0x20000;

/// Identity translation whose data accesses at or above kGlobalData end in
/// @c data_outcome.
class DataOutcomeTranslator final : public AddressSpaceTranslator {
public:
  explicit DataOutcomeTranslator(VmAccessOutcome outcome) : data_outcome(outcome) {}

  VmTranslationResult translate(uint64_t address, std::size_t size,
                                VmAccessKind access) const override {
    if (access != VmAccessKind::Execute && address >= kGlobalData &&
        data_outcome != VmAccessOutcome::Complete) {
      return {.outcome = data_outcome, .translation = {}};
    }
    return identity_.translate(address, size, access);
  }

  VmAccessOutcome data_outcome;

private:
  IdentityAddressSpaceTranslator identity_;
};

/// Load the FLAT load program into @p memory and dispatch it on @p cu, every
/// lane loading @p address + 4 * lane.
void dispatch_flat_load(ComputeUnitCore &cu, GpuMemory &memory, uint64_t address,
                        Wavefront *&wave) {
  cu.set_apertures(kSharedAperture, kSharedAperture + 0xffffffff, 0, 0);
  for (size_t i = 0; i < kFlatLoadV2.size(); ++i) {
    memory.write32(kProgram + i * 4, kFlatLoadV2[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (kFlatLoadV2.size() + i) * 4, kEndpgm);
  }
  wave = cu.dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(0xffffffffu);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu.write_vgpr(wave->vgpr_alloc().base + 0, lane, static_cast<uint32_t>(address + lane * 4));
    cu.write_vgpr(wave->vgpr_alloc().base + 1, lane, static_cast<uint32_t>(address >> 32));
  }
}

/// Issue a FLAT load of @p address from every lane; @p charges receives what
/// it charged. Data accesses end in @p outcome.
void flat_load_charges(uint64_t address, MemoryPipeline::WaitCounterTokens &charges,
                       VmAccessOutcome outcome = VmAccessOutcome::Complete) {
  GpuMemory memory{"flat_memory"};
  L2Cache l2{"flat_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  GpuVm vm;
  const AddressSpaceHandle address_space =
      vm.register_address_space(0, std::make_shared<DataOutcomeTranslator>(outcome),
                                std::make_shared<GpuMemoryPhysicalAccess>(memory));
  ASSERT_TRUE(address_space);
  cu->set_gpu_vm(&vm);
  Wavefront *wave = nullptr;
  ASSERT_NO_FATAL_FAILURE(dispatch_flat_load(*cu, memory, address, wave));
  wave->set_address_space(address_space);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  charges = cu->issue_charges(0);
  if (!wave->is_halted()) {
    wave->halt();
  }
}

/// The counters in @p tokens, sorted.
std::vector<WaitCounterType> sorted_counters(const MemoryPipeline::WaitCounterTokens &tokens) {
  std::vector<WaitCounterType> types(tokens.types.begin(), tokens.types.begin() + tokens.size);
  std::ranges::sort(types);
  return types;
}

/// The counters an RDNA FLAT load charges wherever its addresses route: its
/// route issues both counter domains.
std::vector<WaitCounterType> flat_load_counters() {
  return sorted_counters({.types = {WaitCounterType::LOADCNT, WaitCounterType::DSCNT}, .size = 2});
}

TEST(ClockedIssueChargesTest, FlatReportsTheCountersItsRouteCharged) {
  for (const uint64_t address : {kGlobalData, kSharedAperture}) {
    MemoryPipeline::WaitCounterTokens charges;
    ASSERT_NO_FATAL_FAILURE(flat_load_charges(address, charges));
    EXPECT_EQ(sorted_counters(charges), flat_load_counters()) << "address " << address;
  }
}

TEST(ClockedIssueChargesTest, ARetriedAccessKeepsItsCharge) {
  // The pipeline retains an access that cannot proceed yet, with its counters.
  MemoryPipeline::WaitCounterTokens charges;
  ASSERT_NO_FATAL_FAILURE(flat_load_charges(kGlobalData, charges, VmAccessOutcome::Unavailable));
  EXPECT_EQ(sorted_counters(charges), flat_load_counters());
}

TEST(ClockedIssueChargesTest, AFaultedAccessChargesNothing) {
  // A faulted access releases the counters it took, so it charged none.
  MemoryPipeline::WaitCounterTokens charges;
  ASSERT_NO_FATAL_FAILURE(flat_load_charges(kGlobalData, charges, VmAccessOutcome::Faulted));
  EXPECT_EQ(charges.size, 0u);
}

TEST(ClockedIssueChargesTest, EachInstructionStartsAFreshRecord) {
  // The clocked driver issues instruction after instruction from a slot; the
  // record holds only the latest one's charges.
  GpuMemory memory{"fresh_memory"};
  L2Cache l2{"fresh_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  std::vector<uint32_t> words;
  for (int i = 0; i < 12; ++i) {
    words.insert(words.end(), kFlatLoadV2.begin(), kFlatLoadV2.end());
  }
  for (size_t i = 0; i < words.size(); ++i) {
    memory.write32(kProgram + i * 4, words[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(0xffffffffu);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(wave->vgpr_alloc().base + 0, lane, kGlobalData + lane * 4);
    cu->write_vgpr(wave->vgpr_alloc().base + 1, lane, 0);
  }
  for (int i = 0; i < 12; ++i) {
    EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  }
  EXPECT_EQ(sorted_counters(cu->issue_charges(0)), flat_load_counters());
  wave->halt();
}

TEST(ClockedIssueChargesTest, FunctionalExecutionRecordsNothing) {
  // Only run_issue_cycle() records; step() issues the same load and leaves
  // the record empty.
  GpuMemory memory{"functional_memory"};
  L2Cache l2{"functional_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  Wavefront *wave = nullptr;
  ASSERT_NO_FATAL_FAILURE(dispatch_flat_load(*cu, memory, kGlobalData, wave));
  static_cast<void>(cu->step());
  EXPECT_EQ(wave->pc, kProgram + kFlatLoadV2.size() * 4);
  EXPECT_EQ(cu->issue_charges(0).size, 0u);
  EXPECT_TRUE(cu->issued_instruction(0).encoding.empty());
  if (!wave->is_halted()) {
    wave->halt();
  }
}

TEST_F(ClockedIssueCycleTest, ScalarInstructionChargesNothing) {
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(cu->issue_charges(0).size, 0u);
  EXPECT_EQ(cu->issue_charges(kSlots).size, 0u) << "a slot the CU lacks";
}

TEST(ClockedIssueChargesTest, TensorTransferReportsTheCounterItCharged) {
  // A tensor transfer counts TENSORCNT itself, outside the memory pipeline
  // that records charges; issue reports the charge all the same. The
  // descriptor in s[0:3] is disabled, so the transfer moves nothing.
  GpuMemory memory{"tensor_memory"};
  L2Cache l2{"tensor_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2, rocjitsu::IsaFamily::Cdna5));
  // tensor_load_to_lds s[0:3], s[12:19], s[20:23], s[24:27].
  const std::array words{0xD0710001u, 0x7C000000u, 0x18140C00u};
  for (size_t i = 0; i < words.size(); ++i) {
    memory.write32(kProgram + i * 4, words[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (words.size() + i) * 4, kEndpgm);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  for (uint32_t reg = 0; reg < 28; ++reg) {
    cu->write_sgpr(wave->sgpr_alloc().base + reg, 0);
  }
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  EXPECT_EQ(wave->pc, kProgram + words.size() * 4);
  const MemoryPipeline::WaitCounterTokens charges = cu->issue_charges(0);
  ASSERT_EQ(charges.size, 1u);
  EXPECT_EQ(charges.types[0], WaitCounterType::TENSORCNT);
  wave->halt();
}

TEST_F(ClockedIssueCycleTest, ReportsTheCopyOfTheCodeItIssued) {
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  ComputeUnitCore::IssuedInstruction issued = cu->issued_instruction(0);
  EXPECT_EQ(issued.pc, kProgram);
  EXPECT_EQ(std::vector<uint32_t>(issued.encoding.begin(), issued.encoding.end()),
            std::vector<uint32_t>{kMovS5});
  // Rewritten in memory without an invalidation, the s_nop the instruction
  // cache holds is still what the CU issues, and what it reports.
  memory.write32(kProgram + 4, kEndpgm);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  issued = cu->issued_instruction(0);
  EXPECT_EQ(issued.pc, kProgram + 4);
  EXPECT_EQ(std::vector<uint32_t>(issued.encoding.begin(), issued.encoding.end()),
            std::vector<uint32_t>{kNop});
  EXPECT_FALSE(waves[0]->is_halted());
  // Another slot's record is its own; a slot the CU lacks has none.
  EXPECT_TRUE(cu->issued_instruction(1).encoding.empty());
  EXPECT_TRUE(cu->issued_instruction(kSlots).encoding.empty());
}

TEST(ClockedIssueRecordTest, ReportsALiteralWithItsInstruction) {
  // s_mov_b32 s5, 400 carries its immediate in a second word.
  constexpr std::array kMovS5Literal{0xBE8500FFu, 400u};
  GpuMemory memory{"literal_memory"};
  L2Cache l2{"literal_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(cu, memory, l2));
  for (size_t i = 0; i < kMovS5Literal.size(); ++i) {
    memory.write32(kProgram + i * 4, kMovS5Literal[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    memory.write32(kProgram + (kMovS5Literal.size() + i) * 4, kEndpgm);
  }
  Wavefront *wave = cu->dispatch_wf(/*wg_id=*/0, kProgram, kSgprs, kVgprs);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(cu->run_issue_cycle(0b01), 0b01u);
  const ComputeUnitCore::IssuedInstruction issued = cu->issued_instruction(0);
  EXPECT_EQ(std::vector<uint32_t>(issued.encoding.begin(), issued.encoding.end()),
            std::vector<uint32_t>(kMovS5Literal.begin(), kMovS5Literal.end()));
  wave->halt();
}

TEST(ClockedFetchGeometryTest, ReadsAFifthWordOnlyForAnRdna2MimgThatNeedsIt) {
  constexpr uint32_t kMimgNsa3 = 0xf0000006u;
  constexpr uint32_t kMimgNsa1 = 0xf0000002u;
  using rocjitsu::IsaFamily;
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna2, kMimgNsa3), 20u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna1, kMimgNsa3), 20u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna2, kMimgNsa1), 16u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna4, kMimgNsa3), 16u);
  EXPECT_EQ(ComputeUnitCore::instruction_fetch_bytes(IsaFamily::Rdna2, kNop), 16u);
}

TEST_F(ClockedIssueCycleTest, TranslatesASpeculativeHighHalfPc) {
  // DRM maps the high half sign-extended; a PM4 branch leaves the raw PC.
  constexpr uint64_t kRaw = 0x0000800012345000ull;
  waves[0]->set_drm_shader_addresses(true);
  EXPECT_EQ(waves[0]->vm_instruction_pc(kRaw), 0xffff800012345000ull);
  EXPECT_EQ(waves[0]->vm_instruction_pc(kProgram), kProgram);
  EXPECT_EQ(waves[0]->vm_instruction_pc(), waves[0]->vm_instruction_pc(waves[0]->pc));
  waves[0]->set_drm_shader_addresses(false);
  EXPECT_EQ(waves[0]->vm_instruction_pc(kRaw), kRaw);
}

} // namespace
