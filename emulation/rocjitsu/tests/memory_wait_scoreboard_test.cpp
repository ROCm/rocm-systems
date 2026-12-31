// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cdna5_sim_test_common.h"
#include "compute_unit_test_util.h"
#include "mma_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vbuffer.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3p.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_flat.h"
#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decode_result.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include "gfx11_mimg_test_common.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t kRdnaFormat32 = 20u << 12; // V# word3 FORMAT = BUF_FMT_32_UINT
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;
using namespace rocjitsu::test::cdna5;

// Diagnostic tests select warn explicitly; empty settings exercise production defaults.
std::string memory_wait_test_config(std::string_view setting = "warn",
                                    std::string_view xcnt_setting = "") {
  std::ifstream file(kGfx1250ConfigPath);
  std::string config((std::istreambuf_iterator<char>(file)), {});
  const auto cu = config.find("\"type\": \"compute_unit\"");
  const auto array = config.find('[', config.find("\"config\"", cu));
  if (!setting.empty()) {
    config.insert(
        array + 1,
        std::format("{{\"key\":\"memory_wait_diagnostics\",\"value\":\"{}\"}},", setting));
  }
  if (!xcnt_setting.empty()) {
    config.insert(array + 1,
                  std::format("{{\"key\":\"xcnt_diagnostics\",\"value\":\"{}\"}},", xcnt_setting));
  }
  return config;
}

struct MemoryWaitScoreboardTest : ::testing::Test {
  MemoryWaitShadow shadow;
  MemoryWaitScoreboard state{shadow};
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  MemoryWaitScoreboardTest() {
    state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
      static_cast<decltype(hazards) *>(p)->push_back(hazard);
    });
  }
  void load(unsigned reg, WaitCounterKind counter = WaitCounterKind::Load,
            uint64_t lanes = ~uint64_t{0}, uint8_t bytes = 0xf, bool unordered = false) {
    state.add({state.issue(counter, unordered),
               0x100,
               lanes,
               {RegClass::VGPR, static_cast<uint16_t>(reg), 1},
               counter,
               bytes});
  }
  void read(unsigned reg, uint64_t lanes = ~uint64_t{0}, uint8_t bytes = 0xf) {
    state.access({RegClass::VGPR, static_cast<uint16_t>(reg), 1}, lanes, bytes, false);
  }
};

TEST_F(MemoryWaitScoreboardTest, UnobservedBindClearsInstructionSnapshot) {
  auto decoder = Decoder::create(IsaFamily::Cdna4);
  const auto words = cdna4::build_sopp(cdna4::kSNopSopp);
  const auto decoded = decoder->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());

  state.bind(0x100, nullptr, nullptr, decoded.value().get());
  ASSERT_TRUE(state.bound_instruction());
  EXPECT_EQ(state.bound_instruction()->pc(), 0x100u);

  state.bind(0x104, nullptr, nullptr);
  EXPECT_FALSE(state.bound_instruction());

  state.bind(0x108, nullptr, nullptr, decoded.value().get());
  ASSERT_TRUE(state.bound_instruction());
  EXPECT_EQ(state.bound_instruction()->pc(), 0x108u);
}

TEST_F(MemoryWaitScoreboardTest, DeferredRegisterHazardUsesIssueEvidenceAndWritebackLanes) {
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 32;
  GpuMemory memory("deferred_mem");
  L2Cache l2("deferred_l2");
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "deferred_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 32, 8);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  const auto words = cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = 0, .vdst = 4});
  const auto decoded = decoder->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  auto bind = [&](uint64_t pc) {
    state.bind(
        pc, &hazards,
        [](void *p, const auto &h) { static_cast<decltype(hazards) *>(p)->push_back(h); },
        decoded.value().get());
  };
  const RegisterRef reg{RegClass::VGPR, 4, 1};
  bind(0x100);
  MemoryWaitScoreboard::Event old{
      state.issue(WaitCounterKind::Ds), 0x100, 7, reg, WaitCounterKind::Ds, 0xf};
  old.ordered_overwrite = false;
  old.writeback_lanes = 5;
  state.add(old);
  bind(0x200);
  auto deferred = state.defer_write(reg);
  ASSERT_EQ(deferred->producers.size(), 1u);
  deferred->result = {
      state.issue(WaitCounterKind::Load), 0x200, 7, reg, WaitCounterKind::Load, 0x3};
  deferred->result.order = 0;
  deferred->result.instruction = state.bound_instruction();
  bind(0x300);
  state.complete_deferred_write(*deferred, 3, *wf);
  ASSERT_EQ(hazards.size(), 1u);
  const auto &h = hazards.front();
  EXPECT_TRUE(h.write);
  EXPECT_EQ(h.lanes, 1u);
  EXPECT_EQ(h.bytes, 3u);
  EXPECT_EQ(h.consumer_pc, 0x200u);
  ASSERT_TRUE(h.consumer_instruction);
  EXPECT_EQ(h.consumer_instruction->pc(), 0x200u);
  ASSERT_TRUE(h.producer.instruction);
  EXPECT_EQ(h.producer.instruction->pc(), 0x100u);

  // An unobserved issue has no snapshot, even if the next issue is at the same PC.
  state.bind(0x300, nullptr, nullptr);
  const RegisterRef next_reg{RegClass::VGPR, 5, 1};
  auto unobserved = state.defer_write(next_reg);
  unobserved->result = {
      state.issue(WaitCounterKind::Load), 0x300, 1, next_reg, WaitCounterKind::Load, 0xf};
  bind(0x300);
  state.complete_deferred_write(*unobserved, 1, *wf);
  ASSERT_FALSE(state.events().empty());
  ASSERT_EQ(state.events().back().reg, next_reg);
  EXPECT_FALSE(state.events().back().instruction);
}

TEST_F(MemoryWaitScoreboardTest, CdnaLegacyTrapReturnOnlyConsumesTheSavedPc) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                    rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    GpuMemory memory("rfe_mem");
    L2Cache l2("rfe_l2");
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "rfe_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x200, 32, 8);
    ASSERT_NE(wf, nullptr);
    wf->set_in_trap_handler(true);
    auto decoder = Decoder::create(arch);
    // s_rfe_restore_b64 s[0:1], s2
    const std::array<uint32_t, 2> words{0x95800200u, 0u};
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_EQ(decoded.value()->mnemonic(), std::string_view("s_rfe_restore_b64"));
    ASSERT_EQ(decoded.value()->num_src_operands(), 2u);
    EXPECT_EQ(decoded.value()->src_operand(1)->to_register_ref(),
              (RegisterRef{RegClass::SGPR, 2, 1}));
    for (uint16_t pending : {0u, 1u, 2u}) {
      SCOPED_TRACE(pending);
      state.clear();
      hazards.clear();
      state.add({state.issue(WaitCounterKind::Km),
                 0x100,
                 ~uint64_t{0},
                 {RegClass::SGPR, pending, 1},
                 WaitCounterKind::Km,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazards.size(), pending < 2 ? 1u : 0u);
    }
    wf->halt();
  }
}

TEST_F(MemoryWaitScoreboardTest, NamedAndOrdinaryCdna3SgprAliasesShareWaitDependencies) {
  shadow.set_sgpr_alias_end(16);
  const auto sequence = state.issue(WaitCounterKind::Km, false);
  state.add({sequence, 0x10, ~uint64_t{0}, {RegClass::SGPR, 14, 1}, WaitCounterKind::Km, 0xf});
  state.access({RegClass::VCC, 1, 1}, ~uint64_t{0}, 0xf, false);
  EXPECT_TRUE(hazards.empty());
  state.access({RegClass::VCC, 0, 1}, ~uint64_t{0}, 0xf, false);
  EXPECT_EQ(hazards.size(), 1u);
  state.wait(WaitCounterKind::Km, 0);
  const auto second = state.issue(WaitCounterKind::Km, false);
  state.add({second, 0x18, ~uint64_t{0}, {RegClass::FLAT_SCRATCH, 0, 2}, WaitCounterKind::Km, 0xf});
  state.access({RegClass::SGPR, 11, 1}, ~uint64_t{0}, 0xf, false);
  EXPECT_EQ(hazards.size(), 2u);
}

TEST_F(MemoryWaitScoreboardTest, CancellingTheLatestIssuePreservesOlderCounterPositions) {
  load(5);
  const auto sequence = state.issue(WaitCounterKind::Load, false, 0, 2);
  state.add({sequence, 0x104, ~uint64_t{0}, {RegClass::VGPR, 6, 1}, WaitCounterKind::Load, 0xf});
  const std::array counters{WaitCounterType::VMCNT, WaitCounterType::VMCNT};
  ASSERT_TRUE(state.cancel_last_issue(0x104, counters, rocjitsu::IsaFamily::Cdna4, false));
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
  read(6);
  EXPECT_TRUE(hazards.empty());
  load(6);
  state.wait(WaitCounterKind::Load, 1);
  read(5);
  EXPECT_TRUE(hazards.empty());
  read(6);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].reg.index, 6u);
}

TEST_F(MemoryWaitScoreboardTest, NativeResultsRetireAcrossCounterAndObservationChanges) {
  constexpr auto load = WaitCounterKind::Load;
  constexpr auto ds = WaitCounterKind::Ds;
  state.add_result(state.issue(load), 0x200, 1, {RegClass::VGPR, 1}, load, true);
  state.add_result(state.issue(ds), 0x200, 1, {RegClass::VGPR, 3}, ds, true);
  state.add_result(state.issue(ds), 0x200, 1, {RegClass::VGPR, 5}, ds, true);
  state.wait(ds, 1);
  EXPECT_TRUE(shadow.test(1));
  EXPECT_FALSE(shadow.test(3));
  EXPECT_TRUE(shadow.test(5));

  auto decoder = Decoder::create(IsaFamily::Cdna4);
  auto inst = decoder->decode_window(cdna4::build_ds(cdna4::kDsReadB32Ds));
  ASSERT_TRUE(inst.succeeded());
  state.bind(0x204, nullptr, nullptr, inst.value().get());
  state.add_result(state.issue(ds), 0x204, 2, {RegClass::VGPR, 7}, ds, true);
  state.wait(load, 0);
  state.wait(ds, 1);
  ASSERT_EQ(state.events().size(), 1u);
  const auto &live = state.events().front();
  EXPECT_EQ(live.reg.index, 7u);
  ASSERT_TRUE(live.instruction);
  EXPECT_EQ(live.instruction->pc(), 0x204u);

  state.add_result(state.issue(ds), 0x208, 4, {RegClass::VGPR, 9}, ds, true);
  state.wait(ds, 1);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events().front().pc, 0x208u);
  EXPECT_FALSE(state.events().front().instruction);
}

TEST_F(MemoryWaitScoreboardTest, NativeResultPreservesAnOverlappingHeldSource) {
  constexpr auto load = WaitCounterKind::Load;
  constexpr auto exp = WaitCounterKind::Exp;
  constexpr uint16_t last = REGISTER_SET_MAX_VGPRS - 1;
  const RegisterRef tail{RegClass::VGPR, last - 5, 6};
  MemoryWaitScoreboard::Event held{state.issue(exp, true), 0x200, 2,
                                   {RegClass::VGPR, last}, exp,   15};
  held.export_source = true;
  state.add(held);
  state.add_result(state.issue(load), 0x200, 1, tail, load, true);
  state.wait(load, 0);
  EXPECT_FALSE(shadow.pending(tail));
  EXPECT_TRUE(shadow.test(last, true));
  state.wait(exp, 0);
  EXPECT_FALSE(shadow.pending(tail, true));

  state.add_result(state.issue(load), 0x200, 4, tail, load, true);
  EXPECT_TRUE(shadow.test(last));
  state.wait(load, 0);
  EXPECT_FALSE(shadow.pending(tail, true));
}

TEST_F(MemoryWaitScoreboardTest, NativeResultOverlapAndCancellationPreservePartialLanes) {
  constexpr auto counter = WaitCounterKind::Ds;
  const RegisterRef dst{RegClass::VGPR, 9, 4};
  const auto older = state.issue(counter);
  state.add_result(older, 0x200, 2, dst, counter, true);
  const auto before = state.issue_snapshot();
  const auto newer = state.issue(counter);
  ASSERT_EQ(state.events().size(), 1u);
  state.add_result(newer, 0x200, 3, state.events().front().reg, counter, true);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events()[0].lanes, 3u);

  ASSERT_TRUE(state.cancel_last_issue(0x200, before));
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events()[0].sequence, older);
  read(12, 1);
  EXPECT_TRUE(hazards.empty());
  read(12, 2);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.pc, 0x200u);
  EXPECT_EQ(hazards[0].producer.reg, dst);
  EXPECT_EQ(hazards[0].lanes, 2u);
  state.wait(counter, 0);
  EXPECT_FALSE(shadow.pending(dst, true));
}

TEST_F(MemoryWaitScoreboardTest, CancellationRestoresACoalescedProducerAtTheSamePc) {
  load(5);
  const auto older = state.events().front();
  load(5);
  ASSERT_EQ(state.events().size(), 1u);
  const std::array counters{WaitCounterType::VMCNT};
  ASSERT_TRUE(state.cancel_last_issue(0x100, counters, rocjitsu::IsaFamily::Cdna4, false));
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events()[0].sequence, older.sequence);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
  read(5);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.sequence, older.sequence);
}

TEST_F(MemoryWaitScoreboardTest, RejectedCancellationPreservesTheOutstandingIssue) {
  load(5);
  const auto producer = state.events().front();
  const std::array too_many{WaitCounterType::VMCNT, WaitCounterType::VMCNT};
  EXPECT_FALSE(state.cancel_last_issue(0x100, too_many, rocjitsu::IsaFamily::Cdna4, false));
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events().front().sequence, producer.sequence);
  read(5);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards.front().producer.sequence, producer.sequence);

  const std::array matching{WaitCounterType::VMCNT};
  ASSERT_TRUE(state.cancel_last_issue(0x100, matching, rocjitsu::IsaFamily::Cdna4, false));
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 0u);
  EXPECT_TRUE(state.empty());
  hazards.clear();
  read(5);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitScoreboardTest, CancellationPreservesOlderScalarReplaySources) {
  state.xcnt_group(true);
  for (uint32_t i = 0; i < 2; ++i) {
    const uint64_t pc = 0x100 + 4 * i;
    const auto completion = state.issue(WaitCounterKind::Km, true);
    state.add({completion,
               pc,
               ~uint64_t{0},
               {RegClass::SGPR, static_cast<uint16_t>(i), 1},
               WaitCounterKind::Km,
               0xf});
    const auto translation = state.issue_xcnt(WaitCounterKind::Km, true);
    state.add({translation, pc, ~uint64_t{0}, {RegClass::SGPR, 2, 1}, WaitCounterKind::X, 0xf});
  }
  const std::array counters{WaitCounterType::KMCNT};
  ASSERT_TRUE(state.cancel_last_issue(0x104, counters, rocjitsu::IsaFamily::Cdna5, true));
  EXPECT_EQ(state.outstanding(WaitCounterKind::Km), 1u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 1u);
  state.access({RegClass::SGPR, 1, 1}, ~uint64_t{0}, 0xf, false);
  EXPECT_TRUE(hazards.empty());
  state.access({RegClass::SGPR, 2, 1}, ~uint64_t{0}, 0xf, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.pc, 0x100u);
  EXPECT_EQ(hazards[0].producer.counter, WaitCounterKind::X);
}

TEST_F(MemoryWaitScoreboardTest, IssueSnapshotPreservesOlderCompletionAndReplayPositions) {
  load(5);
  const auto older_x = state.issue_xcnt(WaitCounterKind::Load, false);
  state.add({older_x, 0x100, 1, {RegClass::VGPR, 7, 1}, WaitCounterKind::X, 0xf});
  const auto before = state.issue_snapshot();
  const auto completion = state.issue(WaitCounterKind::Ds);
  state.add({completion, 0x104, 1, {RegClass::VGPR, 6, 1}, WaitCounterKind::Ds, 0xf});
  const auto replay = state.issue_xcnt(WaitCounterKind::Ds, false);
  state.add({replay, 0x104, 1, {RegClass::VGPR, 8, 1}, WaitCounterKind::X, 0xf});
  ASSERT_TRUE(state.cancel_last_issue(0x104, before));
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 0u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 1u);
  read(6);
  state.access({RegClass::VGPR, 8, 1}, 1, 0xf, true);
  EXPECT_TRUE(hazards.empty());
  read(5);
  state.access({RegClass::VGPR, 7, 1}, 1, 0xf, true);
  ASSERT_EQ(hazards.size(), 2u);
  EXPECT_EQ(hazards[0].producer.pc, 0x100u);
  EXPECT_EQ(hazards[1].producer.pc, 0x100u);
  EXPECT_EQ(hazards[1].producer.counter, WaitCounterKind::X);
}

TEST_F(MemoryWaitScoreboardTest, Rdna4Fp8PartialWritesWaitForPreservedBytes) {
  for (unsigned lanes : {32u, 64u}) {
    ComputeUnitCore::Config config{};
    config.arch = IsaFamily::Rdna4;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    GpuMemory mem("fp8_mem");
    L2Cache cache("fp8_cache");
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "fp8_cu", config, &mem, &cache));
    auto decoder = Decoder::create(config.arch);
    auto *wf = cu->dispatch_wf(0, 0x200, 32, 16, lanes);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    for (auto op : {rdna4::kVCvtPkBf8F32Vop3, rdna4::kVCvtSrFp8F32Vop3}) {
      auto words = rdna4::build_vop3(op, {.vdst = 8, .opsel = 8, .src0 = 256, .src1 = 257});
      auto inst = decoder->decode_window(words);
      ASSERT_TRUE(inst.succeeded());
      for (unsigned load_dst : {8u, 9u}) {
        for (bool wait : {false, true}) {
          state.clear();
          hazards.clear();
          load(load_dst, WaitCounterKind::Load, 1, 0x3);
          if (wait) {
            state.wait(WaitCounterKind::Load, 0);
          }
          state.check_instruction(*inst.value(), *wf);
          EXPECT_EQ(hazards.size(), !wait && load_dst == 8 ? 1u : 0u);
        }
      }
    }
    wf->halt();
  }
}

TEST_F(MemoryWaitScoreboardTest, Gfx11IndexedGdsChecksOnlyTheFirstActiveDataSource) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    GpuMemory memory("gds_mem");
    L2Cache l2("gds_l2");
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "gds_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x200, 32, 16, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0x14);
    auto decoder = Decoder::create(arch);
    for (bool gds : {false, true}) {
      auto inst =
          decoder->decode_window(std::array{0xd8800000u | (uint32_t{gds} << 17), 0x08000302u});
      ASSERT_TRUE(inst.succeeded());
      for (uint64_t lane : {4u, 16u}) {
        state.clear();
        hazards.clear();
        state.add({state.issue(WaitCounterKind::Load),
                   0x100,
                   lane,
                   {RegClass::VGPR, 3, 1},
                   WaitCounterKind::Load,
                   0xf});
        state.check_instruction(*inst.value(), *wf);
        EXPECT_EQ(hazards.size(), gds && lane == 16 ? 0u : 1u);
      }
    }
    if (arch == rocjitsu::IsaFamily::Rdna3_5) {
      const auto base = wf->vgpr_alloc().base;
      cu->write_vgpr(base + 3, 1, 7);
      cu->write_vgpr(base + 3, 3, 11);
      for (uint64_t exec : {0u, 8u, 10u}) {
        wf->set_exec(exec);
        const uint64_t first = exec & -exec;
        for (uint32_t opcode : {0xd9ea0020u, 0xd9ee0020u}) { // DS_{ADD,SUB}_GS_REG_RTN
          const std::array words{opcode, 0x08000300u};
          auto inst = decoder->decode_window(words);
          ASSERT_TRUE(inst.succeeded());
          EXPECT_EQ(MemoryWaitScoreboard::result_lanes(*inst.value(), *wf), first);
          for (uint64_t lane : {2u, 8u}) {
            state.clear();
            hazards.clear();
            state.add({state.issue(WaitCounterKind::Load),
                       0x100,
                       lane,
                       {RegClass::VGPR, 3, 1},
                       WaitCounterKind::Load,
                       0xf});
            state.check_instruction(*inst.value(), *wf);
            EXPECT_EQ(!hazards.empty(), lane == first);
            for (uint16_t reg : {8u, 9u}) {
              state.clear();
              hazards.clear();
              cu->track_memory_wait(*inst.value(), *wf);
              auto &wave_state = wf->ensure_memory_wait_scoreboard();
              wave_state.bind(0x200, &hazards, [](void *ctx, const auto &hazard) {
                static_cast<std::vector<MemoryWaitScoreboard::Hazard> *>(ctx)->push_back(hazard);
              });
              wave_state.access({RegClass::VGPR, reg, 1}, lane, 0xf, false);
              EXPECT_EQ(!hazards.empty(), lane == first);
              wave_state.clear();
            }
          }
          ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
          const auto *data = inst.value()->data_as<VectorMemState>();
          ASSERT_NE(data, nullptr);
          ASSERT_TRUE(data->gds_register);
          EXPECT_EQ(data->lane_mask, first);
          EXPECT_EQ(data->gds_register->operand, first == 2 ? 7u : first == 8 ? 11u : 0u);
        }
      }
    }
    wf->halt();
  }
}

TEST_F(MemoryWaitScoreboardTest, IssueSnapshotCannotCancelRetiredPositions) {
  const auto before = state.issue_snapshot();
  load(5);
  state.wait(WaitCounterKind::Load, 0);
  EXPECT_FALSE(state.cancel_last_issue(0x100, before));
  EXPECT_TRUE(state.empty());
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 0u);
  read(5);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitScoreboardTest, MissingWaitIdentifiesProducerAndConsumer) {
  load(5);
  read(6);
  EXPECT_TRUE(hazards.empty());
  read(5);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.pc, 0x100u);
  EXPECT_EQ(hazards[0].consumer_pc, 0x200u);
  EXPECT_EQ(hazards[0].reg.index, 5u);
}

TEST_F(MemoryWaitScoreboardTest, PartialWaitReleasesOnlyTheOlderLoad) {
  load(5);
  load(6);
  state.wait(WaitCounterKind::Load, 1);
  read(5);
  EXPECT_TRUE(hazards.empty());
  read(6);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].reg.index, 6u);
}

TEST_F(MemoryWaitScoreboardTest, WideAccessReportsThePendingRegisterIntersection) {
  for (auto cls : {RegClass::VGPR, RegClass::SGPR}) {
    for (bool write : {false, true}) {
      for (const auto &[producer, consumer, overlap] :
           {std::tuple{RegisterRef{cls, 51, 1}, RegisterRef{cls, 50, 4}, RegisterRef{cls, 51, 1}},
            std::tuple{RegisterRef{cls, 48, 4}, RegisterRef{cls, 50, 4}, RegisterRef{cls, 50, 2}},
            std::tuple{RegisterRef{cls, 50, 4}, RegisterRef{cls, 51, 1},
                       RegisterRef{cls, 51, 1}}}) {
        SCOPED_TRACE(static_cast<unsigned>(cls));
        SCOPED_TRACE(write);
        SCOPED_TRACE(producer.index);
        state.clear();
        hazards.clear();
        state.add(
            {state.issue(WaitCounterKind::Load), 0x100, 1, producer, WaitCounterKind::Load, 0xf});
        state.access(consumer, 1, 0xf, write);
        ASSERT_EQ(hazards.size(), 1u);
        EXPECT_EQ(hazards[0].reg, overlap);
        EXPECT_EQ(hazards[0].producer.reg, producer);
        EXPECT_EQ(hazards[0].write, write);
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, PartialWaitKeepsClassPositionsAcrossDrains) {
  constexpr auto ds = WaitCounterKind::Ds;
  // A zero wait drains each class without restarting its sequence. Switching
  // classes and returning to the first changes its offset from the counter.
  for (unsigned kind : {1u, 2u, 1u}) {
    for (uint16_t reg : {4, 5}) {
      state.add({state.issue(ds, false, kind), 0x100, 1, {RegClass::VGPR, reg, 1}, ds, 0xf});
    }
    state.wait(ds, 1);
    EXPECT_FALSE(shadow.test(4));
    EXPECT_TRUE(shadow.test(5));
    EXPECT_EQ(state.outstanding(ds), 1u);
    state.wait(ds, 0);
    EXPECT_FALSE(shadow.test(5));
  }
}

TEST_F(MemoryWaitScoreboardTest, MultiCounterWaitTranslatesAnEmptyKmAndKeepsYoungerLdsResults) {
  // Preserve the KM and X translation rules even after resetting all positions.
  state.clear();
  state.xcnt_group(true);
  load(3, WaitCounterKind::X, 1, 0xf, true);
  constexpr auto ds = WaitCounterKind::Ds;
  for (uint16_t reg : {4, 6}) {
    state.add({state.issue(ds, false, 1), 0x100, 1, {RegClass::VGPR, reg, 2}, ds, 0xf});
  }
  ASSERT_EQ(state.outstanding(WaitCounterKind::Km), 0u);
  ASSERT_TRUE(shadow.test(3, true));

  WaitFields fields{};
  fields[static_cast<size_t>(WaitCounterKind::Load)] = 0;
  fields[static_cast<size_t>(WaitCounterKind::Ds)] = 1;
  fields[static_cast<size_t>(WaitCounterKind::Km)] = 0;
  state.wait(fields);
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
  EXPECT_FALSE(shadow.test(3, true));
  EXPECT_FALSE(shadow.pending_vgpr(4, 2));
  EXPECT_TRUE(shadow.test(6));
  EXPECT_TRUE(shadow.test(7));
}

TEST_F(MemoryWaitScoreboardTest, MixedWaitCompactsDisjointTuplesAcrossSeveralFifos) {
  constexpr auto ds = WaitCounterKind::Ds;
  constexpr auto vm = WaitCounterKind::Load;
  load(1);
  load(4, ds);
  load(2);
  // One issue can own several destinations. Count the FIFO position once.
  const auto first = state.issue(ds);
  state.add({first, 0x100, 1, {RegClass::VGPR, 5, 1}, ds, 1});
  state.add({first, 0x100, 2, {RegClass::VGPR, 6, 2}, ds, 2});
  load(8, ds, 3, 4);

  WaitFields fields{};
  fields[static_cast<size_t>(ds)] = 1;
  fields[static_cast<size_t>(vm)] = 1;
  state.wait(fields);
  ASSERT_EQ(state.events().size(), 2u);
  EXPECT_EQ(state.events()[0].reg.index, 2u);
  EXPECT_EQ(state.events()[1].reg.index, 8u);
  EXPECT_TRUE(shadow.test(2));
  EXPECT_TRUE(shadow.test(8));
  EXPECT_FALSE(shadow.test(1));
  EXPECT_FALSE(shadow.pending_vgpr(4, 4));

  load(4, ds, 1, 1);
  state.wait(ds, 1);
  EXPECT_TRUE(shadow.test(2));
  EXPECT_TRUE(shadow.test(4));
  EXPECT_FALSE(shadow.test(8));
}

TEST_F(MemoryWaitScoreboardTest, DelayedAndOverlappingResultsKeepIndependentYoungerTuples) {
  constexpr auto ds = WaitCounterKind::Ds;
  const auto old = state.issue(ds);
  load(4, ds);
  load(5, ds);
  state.add({old, 0x100, 1, {RegClass::VGPR, 6, 1}, ds, 0xf});
  state.wait(ds, 2);
  EXPECT_FALSE(shadow.test(6));
  EXPECT_TRUE(shadow.test(4));
  EXPECT_TRUE(shadow.test(5));

  load(5, ds, 1, 1);
  load(7, ds);
  state.wait(ds, 2);
  EXPECT_FALSE(shadow.test(4));
  EXPECT_TRUE(shadow.test(5));
  EXPECT_TRUE(shadow.test(7));
  read(5, 1, 1);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_FALSE(shadow.test(5));
  EXPECT_TRUE(shadow.test(7));
  load(8, ds);
  state.wait(ds, 1);
  EXPECT_FALSE(shadow.test(7));
  EXPECT_TRUE(shadow.test(8));
}

TEST_F(MemoryWaitScoreboardTest, ClassOnlyRetirementSurvivesRewindAtTheRegisterBoundary) {
  constexpr auto ds = WaitCounterKind::Ds;
  constexpr uint16_t end = REGISTER_SET_MAX_VGPRS - 4;
  load(end - 1, ds);
  // Unordered traffic with no destination blocks aggregate partial progress.
  state.issue(ds, true);
  state.add({state.issue(ds), 0x100, 2, {RegClass::VGPR, end, 4}, ds, 0xf});
  state.wait(ds, 1);
  EXPECT_EQ(state.outstanding(ds), 3u);
  EXPECT_FALSE(shadow.test(end - 1));
  EXPECT_TRUE(shadow.pending_vgpr(end, 4));
  const auto before = state.issue_snapshot();
  load(0, ds);
  ASSERT_TRUE(state.cancel_last_issue(0x100, before));
  EXPECT_FALSE(shadow.test(0));
  load(1, ds);
  state.wait(ds, 1);
  EXPECT_FALSE(shadow.pending_vgpr(end, 4));
  EXPECT_TRUE(shadow.test(1));
  state.wait(ds, 0);
  EXPECT_FALSE(shadow.test(1));
  EXPECT_TRUE(state.empty());
}

TEST_F(MemoryWaitScoreboardTest, OrderedSuffixCanSpanTheEntireVectorRegisterFile) {
  // Exercise the logical scoreboard independently of pipeline backpressure.
  for (unsigned reg = 0; reg < REGISTER_SET_MAX_VGPRS; ++reg) {
    load(reg);
  }
  state.wait(WaitCounterKind::Load, 1);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_FALSE(shadow.test(0));
  EXPECT_TRUE(shadow.test(REGISTER_SET_MAX_VGPRS - 1));
  load(0);
  state.wait(WaitCounterKind::Load, 1);
  EXPECT_TRUE(shadow.test(0));
  EXPECT_FALSE(shadow.test(REGISTER_SET_MAX_VGPRS - 1));
}

TEST_F(MemoryWaitScoreboardTest, MixedCounterPartialWaitUsesOnlyOrderedYoungerOperations) {
  state.add({state.issue(WaitCounterKind::Ds, false, 1),
             0x100,
             1,
             {RegClass::VGPR, 5, 1},
             WaitCounterKind::Ds,
             0xf});
  state.issue(WaitCounterKind::Ds, true); // Unordered SMEM-like traffic.
  state.issue(WaitCounterKind::Ds, false, 1);
  state.wait(WaitCounterKind::Ds, 1);
  read(5);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitScoreboardTest, WrongCounterAndUnorderedPartialWaitDoNotProveReadiness) {
  load(5, WaitCounterKind::Km, ~uint64_t{0}, 0xf, true);
  load(6, WaitCounterKind::Km, ~uint64_t{0}, 0xf, true);
  state.wait(WaitCounterKind::Load, 0);
  state.wait(WaitCounterKind::Km, 1);
  read(5);
  EXPECT_EQ(hazards.size(), 1u);
  state.wait(WaitCounterKind::Km, 0);
  read(6);
  EXPECT_EQ(hazards.size(), 1u);
}

TEST_F(MemoryWaitScoreboardTest, CounterOnlyOperationsContributeToPartialWaits) {
  load(5);
  state.issue(WaitCounterKind::Load);
  state.wait(WaitCounterKind::Load, 1);
  read(5);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitScoreboardTest, InvalidationAdvancesTheOlderLoad) {
  using namespace waitcheck_detail;
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    for (unsigned threshold : {1u, 2u}) {
      state.clear();
      hazards.clear();
      const auto sequence =
          state.issue({WaitCounterKind::Load, WaitEventKind::VmemNoSamplerLoad}, arch);
      state.add({sequence, 0x100, 1, {RegClass::VGPR, 5, 1}, WaitCounterKind::Load, 0xf});
      state.issue({WaitCounterKind::Load, WaitEventKind::GlobalInv}, arch);
      state.wait(WaitCounterKind::Load, threshold);
      read(5);
      if (threshold == 1) {
        EXPECT_TRUE(hazards.empty());
      } else {
        ASSERT_EQ(hazards.size(), 1u);
        EXPECT_EQ(hazards.front().required_wait, 1u);
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, UnorderedProducerResultsRequireZeroWait) {
  using namespace waitcheck_detail;
  // Synthetic destinations isolate retirement policy for each unordered class.
  for (const auto &[counter, kind] : {std::pair{WaitCounterKind::Ds, WaitEventKind::Gds},
                                      {WaitCounterKind::Km, WaitEventKind::SqMessage},
                                      {WaitCounterKind::Km, WaitEventKind::SccWrite},
                                      {WaitCounterKind::Exp, WaitEventKind::Export},
                                      {WaitCounterKind::Ds, WaitEventKind::Unknown}}) {
    SCOPED_TRACE(static_cast<unsigned>(kind));
    state.clear();
    hazards.clear();
    const ClassifiedEvent event{counter, kind};
    for (uint16_t reg : {5, 6}) {
      state.add({state.issue(event, rocjitsu::IsaFamily::Cdna4),
                 0x100,
                 1,
                 {RegClass::VGPR, reg, 1},
                 counter,
                 0xf});
    }
    state.wait(counter, 1);
    read(5);
    ASSERT_EQ(hazards.size(), 1u);
    EXPECT_EQ(hazards.front().required_wait, 0u);
    EXPECT_TRUE(shadow.test(6));
    state.wait(counter, 0);
    read(6);
    EXPECT_EQ(hazards.size(), 1u);
  }
}

TEST_F(MemoryWaitScoreboardTest, AdmissionAtCapacityReleasesOnlyTheOldestOrderedResult) {
  for (uint32_t capacity : {7u, 15u, 31u, 63u}) {
    state.clear();
    load(5, WaitCounterKind::Ds);
    load(6, WaitCounterKind::Ds);
    for (uint32_t i = 2; i < capacity - 1; ++i) {
      state.issue(WaitCounterKind::Ds);
    }
    state.backpressure(WaitCounterKind::Ds, capacity);
    EXPECT_TRUE(shadow.test(5));
    state.issue(WaitCounterKind::Ds);
    // The queue can hold exactly capacity requests. Only admission of another
    // request forces the original result ready, before that request reads it.
    EXPECT_TRUE(shadow.test(5));
    state.backpressure(WaitCounterKind::Ds, capacity);
    EXPECT_FALSE(shadow.test(5));
    EXPECT_TRUE(shadow.test(6));
    read(5);
    EXPECT_TRUE(hazards.empty());
  }
}

TEST_F(MemoryWaitScoreboardTest, AdmissionCountsEachOrderedClassAcrossIssueKindChanges) {
  const auto counter = WaitCounterKind::Ds;
  auto decoder = Decoder::create(IsaFamily::Cdna4);
  const auto words = cdna4::build_smem(cdna4::kSLoadDwordx2Smem, {.sdata = 4, .imm = 1});
  const auto decoded = decoder->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());

  for (int dispatch = 0; dispatch < 2; ++dispatch) {
    for (uint16_t reg : {5, 6}) {
      state.add({state.issue(counter, false, 1u << reg),
                 0x100,
                 1,
                 {RegClass::VGPR, reg, 1},
                 counter,
                 0xf});
    }
    for (unsigned i = 0; i < 12; ++i) {
      state.issue(counter, false, 1u << 5);
      state.issue(counter, false, 1u << 6);
    }
    // Two independent FIFOs each have room for the two-unit SMEM request.
    state.before(*decoded.value(), IsaFamily::Cdna4);
    EXPECT_TRUE(shadow.test(5));
    EXPECT_TRUE(shadow.test(6));
    state.issue(counter, true);
    state.issue(counter, false, 1u << 5);
    EXPECT_TRUE(state.may_need_backpressure());
    state.before(*decoded.value(), IsaFamily::Cdna4);
    EXPECT_FALSE(shadow.test(5));
    EXPECT_TRUE(shadow.test(6));
    state.clear();
  }
}

TEST_F(MemoryWaitScoreboardTest, AdmissionReservesEveryIncomingCounterUnit) {
  for (bool message : {false, true}) {
    const auto arch = message ? rocjitsu::IsaFamily::Rdna3 : rocjitsu::IsaFamily::Cdna4;
    const uint32_t capacity = message ? 63 : 15;
    auto decoder = Decoder::create(arch);
    for (bool wide : {false, true}) {
      std::vector<uint32_t> words;
      if (message && wide) {
        append_instruction(
            words, rdna3::build_sop1(rdna3::kSSendmsgRtnB32Sop1, {.ssrc0 = 128, .sdst = 4}));
      } else if (message) {
        append_instruction(words, rdna3::build_sopp(rdna3::kSSendmsgSopp, {.simm16 = 1}));
      } else {
        append_instruction(
            words, cdna4::build_smem(wide ? cdna4::kSLoadDwordx2Smem : cdna4::kSLoadDwordSmem,
                                     {.sbase = 0, .sdata = 4, .imm = 1}));
      }
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      const auto &inst = *decoded.value();
      for (uint32_t outstanding : {capacity - 2, capacity - 1, capacity}) {
        SCOPED_TRACE(inst.mnemonic());
        SCOPED_TRACE(outstanding);
        state.clear();
        load(5, WaitCounterKind::Ds);
        load(6, WaitCounterKind::Ds);
        load(7, WaitCounterKind::Ds, 1, 0xf, true);
        for (uint32_t i = 2; i < outstanding; ++i) {
          state.issue(WaitCounterKind::Ds);
        }
        state.before(inst, arch);
        const uint32_t retired =
            outstanding + (wide ? 2 : 1) > capacity ? outstanding + (wide ? 2 : 1) - capacity : 0;
        EXPECT_EQ(shadow.test(5), retired < 1);
        EXPECT_EQ(shadow.test(6), retired < 2);
        // Admission cannot establish the unordered result's readiness.
        EXPECT_TRUE(shadow.test(7));
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, BackpressureMatchesPossibleCompletionOrders) {
  // Enumerate every legal FIFO completion prefix, plus an independent unordered
  // completion. An admission may release a result only if every possible state
  // that leaves room for the incoming units has completed that result.
  for (uint32_t capacity : {3u, 5u, 7u}) {
    for (uint32_t incoming : {1u, 2u}) {
      for (uint32_t a_units : {1u, 2u}) {
        for (uint32_t a_count = 0; a_count <= 4; ++a_count) {
          for (uint32_t b_count = 0; b_count <= 4; ++b_count) {
            for (int prior_wait : {-1, 0, 2}) {
              SCOPED_TRACE(std::format("capacity={} incoming={} a_units={} a_count={} b_count={} "
                                       "prior_wait={}",
                                       capacity, incoming, a_units, a_count, b_count, prior_wait));
              state.clear();
              struct Result {
                uint16_t reg;
                unsigned kind;
                unsigned end;
              };
              std::vector<Result> results;
              auto add = [&](unsigned kind, unsigned end, unsigned units = 1) {
                const auto reg = static_cast<uint16_t>(results.size());
                results.push_back({reg, kind, end});
                const auto sequence = state.issue(WaitCounterKind::Ds, kind == 0, kind, units);
                state.add({sequence, 0x100, 1, {RegClass::VGPR, reg, 1}, WaitCounterKind::Ds, 0xf});
              };
              for (unsigned i = 0; i < std::max(a_count, b_count); ++i) {
                if (i < a_count) {
                  add(1, (i + 1) * a_units, a_units);
                }
                if (i < b_count) {
                  add(2, i + 1);
                }
              }
              add(0, 1); // One unordered operation cannot borrow a FIFO guarantee.
              const unsigned old_a = a_count * a_units;
              if (prior_wait >= 0) {
                state.wait(WaitCounterKind::Ds, prior_wait);
              }
              add(1, old_a + 1); // New work after the wait must remain distinguishable.
              state.backpressure(WaitCounterKind::Ds, capacity, incoming);
              std::vector<bool> can_be_pending(results.size(), false);
              unsigned possibilities = 0;
              for (unsigned done_a = 0; done_a <= old_a + 1; ++done_a) {
                for (unsigned done_b = 0; done_b <= b_count; ++done_b) {
                  for (unsigned done_unordered : {0u, 1u}) {
                    const unsigned old_pending =
                        old_a - std::min(done_a, old_a) + b_count - done_b + 1 - done_unordered;
                    if (prior_wait >= 0 && old_pending > static_cast<unsigned>(prior_wait)) {
                      continue;
                    }
                    const unsigned pending =
                        old_a + 1 - done_a + b_count - done_b + 1 - done_unordered;
                    if (pending + incoming > capacity) {
                      continue;
                    }
                    ++possibilities;
                    for (const auto &result : results) {
                      const unsigned done = result.kind == 1   ? done_a
                                            : result.kind == 2 ? done_b
                                                               : done_unordered;
                      can_be_pending[result.reg] = can_be_pending[result.reg] || result.end > done;
                    }
                  }
                }
              }
              ASSERT_GT(possibilities, 0u);
              for (const auto &result : results) {
                EXPECT_EQ(shadow.test(result.reg), can_be_pending[result.reg]) << result.reg;
              }
            }
          }
        }
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, BackpressureKeepsCounterMembershipSeparateFromOrder) {
  load(5, WaitCounterKind::Ds);
  for (uint32_t i = 0; i < 30; ++i) {
    state.backpressure(WaitCounterKind::Ds, 15);
    state.issue(WaitCounterKind::Ds, true);
  }
  EXPECT_TRUE(shadow.test(5)); // Unordered younger operations prove no progress.
  for (uint32_t i = 1; i < 15; ++i) {
    state.issue(WaitCounterKind::Ds);
  }
  load(6, WaitCounterKind::Ds, 1, 0xf, true);
  state.backpressure(WaitCounterKind::Ds, 15);
  EXPECT_FALSE(shadow.test(5)); // A full ordered class must progress despite the mix.
  EXPECT_TRUE(shadow.test(6));
  state.wait(WaitCounterKind::Ds, 0);
  EXPECT_FALSE(shadow.test(6));
}

TEST_F(MemoryWaitScoreboardTest, BackpressureDoesNotAssumeFifoForScalarGdsOrLegacyFlat) {
  using namespace waitcheck_detail;
  for (auto kind : {WaitEventKind::Smem, WaitEventKind::Gds, WaitEventKind::FlatLoad}) {
    state.clear();
    const ClassifiedEvent event{WaitCounterKind::Ds, kind};
    const auto first = state.issue(event, rocjitsu::IsaFamily::Cdna4);
    state.add({first, 0x100, 1, {RegClass::VGPR, 5, 1}, WaitCounterKind::Ds, 0xf});
    for (uint32_t i = 0; i < 32; ++i) {
      state.backpressure(WaitCounterKind::Ds, 15);
      state.issue(event, rocjitsu::IsaFamily::Cdna4);
    }
    EXPECT_TRUE(shadow.test(5));
  }
}

TEST_F(MemoryWaitScoreboardTest, IndependentEventsDoNotForceFifoProgress) {
  using namespace waitcheck_detail;
  for (const auto &[arch, counter, first_kind, other_kind] :
       {std::tuple{rocjitsu::IsaFamily::Cdna5, WaitCounterKind::Async, WaitEventKind::AsyncLdsLoad,
                   WaitEventKind::AsyncLdsStore},
        {rocjitsu::IsaFamily::Rdna1, WaitCounterKind::Load, WaitEventKind::Sample,
         WaitEventKind::Unknown}}) {
    state.clear();
    const ClassifiedEvent first{counter, first_kind}, other{counter, other_kind};
    state.add({state.issue(first, arch), 0x100, 1, {RegClass::VGPR, 5, 1}, counter, 0xf});
    for (unsigned i = 0; i < 64; ++i) {
      state.backpressure(counter, 63);
      state.issue(other, arch);
    }
    state.wait(counter, 1);
    EXPECT_TRUE(shadow.test(5)); // Neither admission nor the mixed wait proves this result.
    for (unsigned i = 1; i < 63; ++i) {
      state.issue(first, arch);
    }
    state.backpressure(counter, 63);
    EXPECT_FALSE(shadow.test(5));
  }
}

TEST_F(MemoryWaitScoreboardTest, Gfx1030BvhAndSamplerRetireTogetherAcrossUnorderedTraffic) {
  using namespace waitcheck_detail;
  constexpr auto arch = rocjitsu::IsaFamily::Rdna2;
  constexpr auto counter = WaitCounterKind::Load;
  const ClassifiedEvent sample{counter, WaitEventKind::Sample}, bvh{counter, WaitEventKind::Bvh};
  state.add({state.issue(sample, arch), 0x100, 1, {RegClass::VGPR, 5, 1}, counter, 0xf});
  state.issue({counter, WaitEventKind::Unknown}, arch);
  state.wait(counter, 1);
  EXPECT_TRUE(shadow.test(5));
  state.issue(bvh, arch);
  state.backpressure(counter, 2);
  EXPECT_FALSE(shadow.test(5));
}

TEST_F(MemoryWaitScoreboardTest, CompletionBackpressureAlsoProvesReplayTranslation) {
  state.issue(WaitCounterKind::Load);
  state.add({state.issue_xcnt(WaitCounterKind::Load, false),
             0x100,
             1,
             {RegClass::VGPR, 5, 1},
             WaitCounterKind::X,
             0xf});
  for (unsigned i = 1; i < 63; ++i) {
    state.issue(WaitCounterKind::Load);
  }
  EXPECT_TRUE(shadow.test(5, true));
  state.backpressure(WaitCounterKind::Load, 63);
  EXPECT_FALSE(shadow.test(5, true));
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
}

TEST_F(MemoryWaitScoreboardTest, WaitThresholdLeavesExactlyTheRequestedQueueSuffix) {
  load(5);                            // A
  state.issue(WaitCounterKind::Load); // B, no register result
  load(6);                            // C
  state.issue(WaitCounterKind::Load); // D, no register result
  load(8, WaitCounterKind::Ds);
  state.wait(WaitCounterKind::Load, 2); // Retire A and B; leave C and D.
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 2u);
  EXPECT_FALSE(shadow.test(5));
  EXPECT_TRUE(shadow.test(6));
  EXPECT_TRUE(shadow.test(8));
  load(7);                              // E
  state.wait(WaitCounterKind::Load, 2); // Retire C; leave D and E.
  EXPECT_FALSE(shadow.test(6));
  EXPECT_TRUE(shadow.test(7));
  state.wait(WaitCounterKind::Load, 3); // A weaker wait cannot undo completion.
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 2u);
  EXPECT_FALSE(shadow.test(6));
  state.wait(WaitCounterKind::Ds, 0); // A different queue cannot retire E.
  EXPECT_TRUE(shadow.test(7));
  state.wait(WaitCounterKind::Load, 0);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 0u);
  read(5);
  read(6);
  read(7);
  read(8);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitScoreboardTest, DiagnosticReportsTheRequiredPartialWaitThreshold) {
  load(5);
  state.issue(WaitCounterKind::Load);
  state.issue(WaitCounterKind::Load);
  state.wait(WaitCounterKind::Load, 3); // Nothing retired; A needs count <= 2.
  read(5);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].required_wait, 2u);
  load(6, WaitCounterKind::Km, ~uint64_t{0}, 0xf, true);
  state.issue(WaitCounterKind::Km, true);
  read(6);
  ASSERT_EQ(hazards.size(), 2u);
  EXPECT_EQ(hazards[1].required_wait, 0u);
}

TEST_F(MemoryWaitScoreboardTest, OrderedMemoryWritesStillCheckOtherCounters) {
  load(5);
  const auto order = state.events().front().order;
  state.access({RegClass::VGPR, 5, 1}, ~uint64_t{0}, 0xf, true, order);
  EXPECT_TRUE(hazards.empty());
  load(6, WaitCounterKind::Ds);
  state.access({RegClass::VGPR, 6, 1}, ~uint64_t{0}, 0xf, true, order);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.counter, WaitCounterKind::Ds);
}

TEST_F(MemoryWaitScoreboardTest, UnorderedQueueStillChecksOverwritesOnTheSameCounter) {
  load(5, WaitCounterKind::Load, 1, 0xf, true);
  state.access({RegClass::VGPR, 5, 1}, 1, 0xf, true, state.events().front().order);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_TRUE(hazards.front().write);
  EXPECT_EQ(hazards.front().required_wait, 0u);

  state.wait(WaitCounterKind::Load, 0);
  hazards.clear();
  load(5, WaitCounterKind::Load, 1);
  state.access({RegClass::VGPR, 5, 1}, 1, 0xf, true, state.events().front().order);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitScoreboardTest, DisjointLanesAndRegisterHalvesAreIndependent) {
  load(300, WaitCounterKind::Load, 2, 0xc);
  read(300, 1, 0xf);
  read(300, 2, 0x3);
  EXPECT_TRUE(hazards.empty());
  state.access({RegClass::VGPR, 300, 1}, 2, 0xc, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_TRUE(hazards[0].write);
}

TEST_F(MemoryWaitScoreboardTest, Gfx1030SupersedesOnlyWritesOfTheSameVmemType) {
  using namespace waitcheck_detail;
  for (auto kind : {WaitEventKind::VmemNoSamplerLoad, WaitEventKind::Sample, WaitEventKind::Bvh,
                    WaitEventKind::Unknown}) {
    SCOPED_TRACE(static_cast<unsigned>(kind));
    state.clear();
    const ClassifiedEvent first{WaitCounterKind::Load, kind == WaitEventKind::Unknown
                                                           ? kind
                                                           : WaitEventKind::VmemNoSamplerLoad};
    const ClassifiedEvent second{WaitCounterKind::Load, kind};
    for (const auto &event : {first, second}) {
      state.add({state.issue(event, rocjitsu::IsaFamily::Rdna2),
                 0x100,
                 1,
                 {RegClass::VGPR, 5, 1},
                 WaitCounterKind::Load,
                 0xf});
    }
    const bool same_ordered_class = kind == WaitEventKind::VmemNoSamplerLoad;
    EXPECT_EQ(state.events().size(), same_ordered_class ? 1u : 2u);
    // One younger fetch retires both older fetches, even when their writeback types differ.
    state.issue(second, rocjitsu::IsaFamily::Rdna2);
    state.wait(WaitCounterKind::Load, 1);
    EXPECT_EQ(shadow.test(5), kind == WaitEventKind::Unknown);
    state.wait(WaitCounterKind::Load, 0);
    EXPECT_FALSE(shadow.test(5));
  }
}

TEST_F(MemoryWaitScoreboardTest, ShadowPreservesOverlappingDestinationsAfterRetirement) {
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             1,
             {RegClass::VGPR, 63, 2},
             WaitCounterKind::Load,
             0xf});
  load(64, WaitCounterKind::Ds, 2);
  state.wait(WaitCounterKind::Load, 0);
  EXPECT_FALSE(shadow.test(63));
  EXPECT_TRUE(shadow.test(64));
  read(64, 1);
  EXPECT_TRUE(hazards.empty());
  read(64, 2);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.counter, WaitCounterKind::Ds);
  EXPECT_FALSE(shadow.test(64));
  load(1023);
  state.clear();
  EXPECT_FALSE(shadow.test(1023));
}

TEST_F(MemoryWaitScoreboardTest, ConcurrentWavesKeepIndependentPendingRegisters) {
  load(5);
  std::thread other_wave([] {
    MemoryWaitShadow other_shadow;
    MemoryWaitScoreboard other_state(other_shadow);
    for (unsigned i = 0; i < 1000; ++i) {
      other_state.add({other_state.issue(WaitCounterKind::Load),
                       0x100,
                       1,
                       {RegClass::VGPR, 5, 1},
                       WaitCounterKind::Load,
                       0xf});
      other_state.wait(WaitCounterKind::Load, 0);
    }
    EXPECT_FALSE(other_shadow.test(5));
  });
  for (unsigned i = 0; i < 1000; ++i) {
    EXPECT_TRUE(shadow.test(5));
  }
  other_wave.join();
  EXPECT_TRUE(hazards.empty());
  read(5);
  ASSERT_EQ(hazards.size(), 1u);
}

TEST(MemoryWaitExecutionTest, CheckedLdsLoadPreservesPartialWaitsAndDeclinesOverlaps) {
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  GpuMemory memory("checked_lds_mem");
  L2Cache l2("checked_lds_l2");
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "checked_lds", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x200, 32, 16, 32);
  ASSERT_NE(wf, nullptr);
  auto &state = wf->ensure_memory_wait_scoreboard();
  auto decoder = Decoder::create(config.arch);
  const auto load = [&](uint8_t addr, uint8_t dst) {
    return decoder->decode_window(
        cdna5::build_vds(cdna5::kDsLoadB128Vds, {.addr = addr, .vdst = dst}));
  };
  const auto a = load(1, 4);
  const auto b = load(2, 8);
  ASSERT_TRUE(a.succeeded() && b.succeeded());
  const auto issue = [&](const auto &item) {
    return state.try_issue_disjoint_lds_load(*item.value(), *wf);
  };
  constexpr auto ds = WaitCounterKind::Ds;
  constexpr uint64_t lanes = 1ull << 31;
  state.bind(wf->pc, nullptr, nullptr, a.value().get());
  EXPECT_FALSE(issue(a));
  state.bind(wf->pc, nullptr, nullptr);
  wf->set_exec_raw(0);
  EXPECT_FALSE(issue(a));
  wf->set_exec_raw(lanes);
  wf->set_vgpr_msb_mode(1);
  EXPECT_FALSE(issue(a));
  wf->set_vgpr_msb_mode(0);
  wf->report_instruction_execution_error(InstructionExecutionError::PluginFailure);
  EXPECT_FALSE(issue(a));
  wf->clear_instruction_execution_error();
  EXPECT_TRUE(state.empty());
  EXPECT_EQ(state.outstanding(ds), 0u);
  ASSERT_TRUE(issue(a));
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events()[0].pc, 0x200u);
  EXPECT_EQ(state.events()[0].reg, (RegisterRef{RegClass::VGPR, 4, 4}));
  EXPECT_EQ(state.events()[0].lanes, lanes);
  EXPECT_NE(state.events()[0].order, MemoryWaitScoreboard::kUnordered);

  wf->pc += 8;
  state.bind(wf->pc, nullptr, nullptr);
  const auto before = state.issue_snapshot();
  for (auto [src, dst] : {std::pair{7, 8}, {2, 5}, {16, 8}, {2, 13}}) {
    auto conflict = load(src, dst);
    ASSERT_TRUE(conflict.succeeded());
    EXPECT_FALSE(issue(conflict));
  }
  {
    ScopedOperandDelegate binding(*const_cast<Operand *>(b.value()->src_operand(0)),
                                  const_cast<Operand *>(a.value()->dst_operand(0)));
    EXPECT_FALSE(issue(b));
  }
  EXPECT_EQ(state.issue_snapshot(), before);
  ASSERT_TRUE(issue(b));
  ASSERT_TRUE(state.cancel_last_issue(wf->pc, before));
  EXPECT_EQ(state.outstanding(ds), 1u);
  EXPECT_FALSE(issue(a));
  ASSERT_TRUE(issue(b));
  state.wait(ds, 1);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events()[0].reg, (RegisterRef{RegClass::VGPR, 8, 4}));
  EXPECT_EQ(state.events()[0].pc, 0x208u);
  ASSERT_TRUE(issue(a));
  state.wait(ds, 0);
  EXPECT_TRUE(state.empty());

  constexpr auto km = WaitCounterKind::Km;
  state.add({state.issue(km, true), wf->pc, lanes, {RegClass::SGPR, 1, 1}, km, 0xf});
  ASSERT_TRUE(issue(a));
  state.wait(ds, 0);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events().front().reg.cls, RegClass::SGPR);
  state.wait(km, 0);
  for (auto cls : {RegClass::EXEC, RegClass::VCC, RegClass::SCC, RegClass::M0}) {
    state.add({state.issue(km, true), wf->pc, lanes, {cls, 0, 1}, km, 0xf});
    const auto prior = state.issue_snapshot();
    EXPECT_FALSE(issue(a));
    EXPECT_EQ(state.issue_snapshot(), prior);
    state.wait(km, 0);
  }
  EXPECT_TRUE(state.empty());
  for (const auto opcode : {cdna5::kDsLoad2addrB32Vds, cdna5::kDsLoad2addrStride64B32Vds,
                            cdna5::kDsLoad2addrB64Vds, cdna5::kDsLoad2addrStride64B64Vds}) {
    SCOPED_TRACE(opcode);
    const uint8_t width =
        opcode == cdna5::kDsLoad2addrB32Vds || opcode == cdna5::kDsLoad2addrStride64B32Vds ? 2 : 4;
    auto dual =
        decoder->decode_window(cdna5::build_vds(opcode, {.offset1 = 1, .addr = 2, .vdst = 8}));
    ASSERT_TRUE(dual.succeeded());
    ASSERT_TRUE(issue(a));
    ASSERT_TRUE(issue(dual));
    EXPECT_EQ(state.outstanding(ds), 2u);
    state.wait(ds, 1);
    ASSERT_EQ(state.events().size(), 1u);
    EXPECT_EQ(state.events().front().reg, (RegisterRef{RegClass::VGPR, 8, width}));
    EXPECT_EQ(state.events().front().lanes, lanes);
    auto conflict = load(8 + width - 1, 4);
    ASSERT_TRUE(conflict.succeeded());
    EXPECT_FALSE(issue(conflict));
    state.wait(ds, 0);
    EXPECT_TRUE(state.empty());

    auto outside = decoder->decode_window(
        cdna5::build_vds(opcode, {.addr = 2, .vdst = static_cast<uint8_t>(17 - width)}));
    ASSERT_TRUE(outside.succeeded());
    EXPECT_FALSE(issue(outside));
    cu->track_memory_wait(*outside.value(), *wf);
    EXPECT_EQ(state.outstanding(ds), 1u);
    EXPECT_TRUE(state.events().empty());
    state.wait(ds, 0);
  }
  ASSERT_TRUE(issue(a));
  wf->halt();
}

TEST(MemoryWaitExecutionTest, NsaImageChecksOnlyItsDecodedCoordinateRegisters) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("nsa_image_wait_memory");
    L2Cache l2("nsa_image_wait_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "nsa_image_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    // Use a bound 2D texture so the instruction consumes both address registers.
    cu->write_sgpr(wf->sgpr_alloc().base + 1, 20u << 20);
    cu->write_sgpr(wf->sgpr_alloc().base + 3, 9u << 28);
    cu->write_sgpr(wf->sgpr_alloc().base + 4, 63); // 64 R32 texels per 256-byte row.

    auto decoder = Decoder::create(arch);
    util::StringDiagnostic error;
    const test::Gfx11MimgEncoding mimg{.nsa = true,
                                       .dim = amdgpu::kImageDim2d,
                                       .unorm = true,
                                       .dmask = 1,
                                       .vaddr = 2,
                                       .vdata = 8,
                                       .nsa_word = 6};
    auto decoded = [&]() -> DecodeResult {
      if (arch == rocjitsu::IsaFamily::Rdna3) {
        return test::decode_gfx11_mimg<rdna3::MimgBuilderFields>(
            *decoder, rdna3::build_mimg, rdna3::kImageLoadMimg, mimg, error.emitter());
      }
      return test::decode_gfx11_mimg<rdna3_5::MimgBuilderFields>(
          *decoder, rdna3_5::build_mimg, rdna3_5::kImageLoadMimg, mimg, error.emitter());
    }();
    ASSERT_TRUE(decoded.succeeded()) << error.message();

    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    state.bind(0x200, &hazards, [](void *context, const auto &hazard) {
      static_cast<decltype(hazards) *>(context)->push_back(hazard);
    });
    for (const uint16_t pending : {0, 2, 3, 6}) {
      SCOPED_TRACE(pending);
      state.clear();
      hazards.clear();
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 1,
                 {RegClass::VGPR, pending, 1},
                 WaitCounterKind::Load,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazards.size(), pending == 2 || pending == 6 ? 1u : 0u);
      if (pending == 3) {
        state.access({RegClass::VGPR, 3, 1}, 1, 0xf, false);
        ASSERT_EQ(hazards.size(), 1u);
        EXPECT_EQ(hazards.front().reg.index, 3u);
      }
    }
  }
}

void bind_sample_resource(amdgpu::ComputeUnitCore &cu, const amdgpu::Wavefront &wf,
                          const amdgpu::RegisterModifiers &modifiers) {
  const auto &sample = *modifiers.image_sample_sources;
  const bool gfx12 = cu.arch() == rocjitsu::IsaFamily::Rdna4;
  const unsigned base = wf.sgpr_alloc().base;
  const auto resource = base + modifiers.image_resource->encoding_value();
  cu.write_sgpr(resource + 1, 22u << (gfx12 ? 17 : 20)); // R32_FLOAT
  cu.write_sgpr(resource + 3, uint32_t(sample.dim + amdgpu::kImage1d) << 28);
  // Distinct minification and magnification filters require the gradient inputs.
  cu.write_sgpr(base + sample.sampler + 2, 1u << 22);
}

TEST(MemoryWaitExecutionTest, CompareSampleChecksItsEncodedAddressRegisters) {
  GpuMemory memory("sample_wait_memory");
  L2Cache l2("sample_wait_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Rdna3;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "sample_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  auto decoder = Decoder::create(config.arch);
  auto &state = wf->ensure_memory_wait_scoreboard();
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  state.bind(0x108, &hazards, [](void *context, const auto &hazard) {
    static_cast<decltype(hazards) *>(context)->push_back(hazard);
  });

  // The captured 2D compare sample writes v29 and reads [v23, v29, v30].
  // Switching off NSA makes the same opcode read v[23:25]. With A16 on
  // a 1D texture, v23 is still a full-width compare reference.
  struct Case {
    uint32_t word0;
    std::array<uint8_t, 8> read_bytes; // v23 through v30
  };
  for (const auto &test : {Case{0xf0800105, {15, 0, 0, 0, 0, 0, 15, 15}},
                           Case{0xf0800104, {15, 15, 15, 0, 0, 0, 0, 0}},
                           Case{0xf0810101, {15, 0, 0, 0, 0, 0, 3, 0}}}) {
    const std::array<uint32_t, 3> words{test.word0, 0x08081d17, 0x00001e1d};
    auto decoded = decoder->decode(words.data());
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_EQ(decoded.value()->mnemonic(), "image_sample_c");
    RegisterModifiers modifiers;
    decoded.value()->amdgpu_register_modifiers(modifiers);
    ASSERT_TRUE(modifiers.image_resource && modifiers.image_sample_sources);
    bind_sample_resource(*cu, *wf, modifiers);
    RegisterSet uses;
    decoded.value()->implicit_uses(uses);
    EXPECT_FALSE(decoded.value()->tracks_explicit_source(0));
    for (uint16_t reg = 23; reg <= 30; ++reg) {
      EXPECT_EQ(uses.contains({RegClass::VGPR, reg, 1}), test.read_bytes[reg - 23] != 0);
      for (uint8_t bytes : {0x3, 0xc}) {
        SCOPED_TRACE(testing::Message() << std::hex << test.word0 << " v" << std::dec << reg
                                        << " bytes=" << unsigned(bytes));
        state.clear();
        hazards.clear();
        state.add({state.issue(WaitCounterKind::Load),
                   0x100,
                   1,
                   {RegClass::VGPR, reg, 1},
                   WaitCounterKind::Load,
                   bytes});
        state.check_instruction(*decoded.value(), *wf);
        const bool read = std::ranges::any_of(hazards, [](const auto &h) { return !h.write; });
        EXPECT_EQ(read, (test.read_bytes[reg - 23] & bytes) != 0);
      }
    }
  }

  // TFE appends a full status VGPR after the packed D16 texel in v29.
  const std::array<uint32_t, 3> status_sample{0xf0820105, 0x20281d17, 0x00001c1b};
  auto decoded = decoder->decode(status_sample.data());
  ASSERT_TRUE(decoded.succeeded());
  state.clear();
  hazards.clear();
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             1,
             {RegClass::VGPR, 30, 1},
             WaitCounterKind::Load,
             0xc});
  state.check_instruction(*decoded.value(), *wf);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_TRUE(hazards.front().write);
  EXPECT_EQ(hazards.front().reg.index, 30u);
}

TEST(MemoryWaitExecutionTest, ImageAndFormattedBufferOperandFootprints) {
  using Words = std::array<uint32_t, 5>;
  struct Probe {
    RegClass bank;
    uint16_t index;
    uint8_t read, write;
  };
  constexpr auto v = RegClass::VGPR;
  constexpr auto s = RegClass::SGPR;
  const auto check = [&](rocjitsu::IsaFamily arch, auto run) {
    GpuMemory memory("image_operands");
    L2Cache l2("image_operands_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 96;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "image_operands_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 96);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    auto decoder = Decoder::create(arch);
    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    state.bind(0x108, &hazards,
               [](void *p, const auto &h) { static_cast<decltype(hazards) *>(p)->push_back(h); });
    run([&](Words words, std::initializer_list<Probe> probes, std::string_view mnemonic = {},
            uint16_t opcode = 0) {
      auto inst = decoder->decode(words.data());
      ASSERT_TRUE(inst.succeeded());
      if (!mnemonic.empty()) {
        EXPECT_EQ(inst.value()->mnemonic(), mnemonic);
        EXPECT_EQ(inst.value()->opcode(), opcode);
      }
      RegisterModifiers modifiers;
      inst.value()->amdgpu_register_modifiers(modifiers);
      if (modifiers.image_sample_sources) {
        bind_sample_resource(*cu, *wf, modifiers);
      }
      if (modifiers.bvh_resource) {
        // A triangle at node zero fits in the first slot of this BVH.
        cu->write_sgpr(wf->sgpr_alloc().base + *modifiers.bvh_resource + 3,
                       kGfx11BvhResourceType << 28);
      } else if (inst.value()->mnemonic() == "image_msaa_load") {
        const auto resource = wf->sgpr_alloc().base + modifiers.image_resource->encoding_value();
        cu->write_sgpr(resource + 1, 20u << 20); // R32_UINT
        cu->write_sgpr(resource + 3, uint32_t(amdgpu::kImage2dMsaaArray) << 28);
      }
      if (modifiers.image_store_data) {
        // A bound 2D RGBA32_UINT image accepts all four components at coordinate zero.
        const auto resource = wf->sgpr_alloc().base + modifiers.image_resource->encoding_value();
        cu->write_sgpr(resource + 1, 61u << 20);
        cu->write_sgpr(resource + 3, (9u << 28) | 0xfacu);
        ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
        ASSERT_TRUE(inst.value()->data());
      } else if (modifiers.buffer_resource) {
        // Format zero suppresses VDATA reads. Bind the decoded formatted memory operand.
        const auto resource = wf->sgpr_alloc().base + modifiers.buffer_resource->encoding_value();
        cu->write_sgpr(resource + 2, 256);
        cu->write_sgpr(resource + 3, 20u << 12);
      }
      for (const auto &probe : probes) {
        SCOPED_TRACE(testing::Message() << inst.value()->mnemonic() << " register " << probe.index);
        uint8_t read = 0, write = 0;
        for (uint8_t byte : {1, 2, 4, 8}) {
          state.clear();
          hazards.clear();
          state.add({state.issue(WaitCounterKind::Ds),
                     0x100,
                     1,
                     {probe.bank, probe.index, 1},
                     WaitCounterKind::Ds,
                     byte});
          state.check_instruction(*inst.value(), *wf);
          if (modifiers.image_store_data) {
            state.check_image_store_payload(*inst.value(), *wf);
          }
          for (const auto &h : hazards) {
            (h.write ? write : read) |= byte;
          }
        }
        EXPECT_EQ(read, probe.read);
        EXPECT_EQ(write, probe.write);
      }
    });
  };

  check(rocjitsu::IsaFamily::Rdna2, [&](auto probe) {
    // OPM distinguishes packed G16 gradients from 32-bit gradients and selects BVH.
    probe({0xf0880103, 0x40020501, 0x00000907},
          {{v, 1, 3, 0}, {v, 7, 3, 0}, {v, 9, 3, 0}, {v, 2, 0, 0}}, "image_sample_d_g16", 162);
    probe({0xf1989f07, 0x00002001, 0x05040302, 0x09080706, 0x00000b0a},
          {{v, 1, 15, 0}, {v, 11, 15, 0}, {v, 12, 0, 0}}, "image_bvh_intersect_ray", 230);
  });
  check(rocjitsu::IsaFamily::Rdna3, [&](auto probe) {
    // Compare LZ, explicit LOD, then gather-compare LZ with scattered addresses.
    probe({0xf0900105, 0x10020501, 0x00000907}, {{v, 2, 0, 0}, {v, 7, 15, 0}, {v, 9, 15, 0}});
    probe({0xf0880105, 0x00020501, 0x000b0907}, {{v, 3, 0, 0}, {v, 9, 15, 0}, {v, 11, 15, 0}});
    probe({0xf0d00105, 0x00020501, 0x00000907}, {{v, 2, 0, 0}, {v, 9, 15, 0}});
    // BVH group bases v50,v46,v20,v40,v47; MSAA selectors v3,v11,v14,v19.
    probe({0xf0648f81, 0x00032732, 0x2f28142e},
          {{v, 21, 15, 0}, {v, 39, 0, 15}, {v, 48, 15, 0}, {v, 53, 0, 0}});
    probe({0xf060011d, 0x000a0a03, 0x00130e0b}, {{v, 4, 0, 0}, {v, 14, 15, 0}, {v, 19, 15, 0}});
    // Odd D16 image and typed/untyped format stores leave the last high half unused.
    probe({0xf01a0785, 0x00081d17, 7}, {{v, 29, 15, 0}, {v, 30, 3, 0}});
    probe({0xf01a0385, 0x00081d17, 7}, {{v, 29, 15, 0}});
    probe({0xe80e0000, 0x80081d00}, {{v, 29, 3, 0}});
    probe({0xe09c0000, 0x80081d00}, {{v, 29, 12, 0}});
    // Offset and comparison precede two low-half 1D gradients. X and clamp follow.
    probe({0xf1580101, 0x00020501, 0x0d0b0907},
          {{v, 7, 15, 0}, {v, 9, 3, 0}, {v, 11, 3, 0}, {v, 14, 15, 0}});
    probe({0xe0380000, 0x80081d00}, {{v, 29, 15, 0}, {v, 30, 3, 0}});
    // The packed texel in v29 and the TFE status in v30 have different write masks.
    probe({0xf0020105, 0x00281d17, 0x1b}, {{v, 29, 0, 3}, {v, 30, 0, 15}});
    probe({0xf06e0105, 0x08281d17, 0x1b}, {{v, 29, 0, 3}, {v, 30, 0, 15}});
    // With three selected components and LWE, the middle register is partial.
    probe({0xf06e0705, 0x08481d17, 0x1b}, {{v, 29, 0, 15}, {v, 30, 0, 3}, {v, 31, 0, 15}});
    probe({0xf05d0104, 0x00081d17}, {{v, 23, 3, 0}});
  });
  check(rocjitsu::IsaFamily::Rdna4, [&](auto probe) {
    // Gather4H uses the same scattered coordinate layout as Gather4.
    probe({0xe4640001, 0x04004028, 0x00000717}, {{v, 23, 15, 0}, {v, 7, 15, 0}, {v, 24, 0, 0}});
    // Bias sample, LOD query and the short/full resource-info descriptor.
    probe({0xe4478001, 0x0400401d, 0x00090701},
          {{v, 1, 15, 0}, {v, 7, 15, 0}, {v, 9, 15, 0}, {v, 2, 0, 0}});
    probe({0xe44e0001, 0x0400401d, 0x00000701}, {{v, 1, 15, 0}, {v, 7, 15, 0}});
    probe({0xd045c011, 0x0000401d, 0x00000017}, {{v, 23, 15, 0}, {s, 35, 15, 0}, {s, 36, 0, 0}});
    probe({0xd045c001, 0x0000401d, 0x00000017}, {{v, 23, 15, 0}, {s, 39, 15, 0}});
  });
}

TEST(MemoryWaitExecutionTest, Gfx10GetLodWaitsOnQuadGradientInputsOnly) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    GpuMemory memory("get_lod_wait");
    L2Cache l2("get_lod_wait_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 32;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "get_lod_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0, 32, 16, 64);
    ASSERT_NE(wf, nullptr);
    // Lane 39 issues a query but supplies no derivative. Its quad's inputs are lanes 36..38.
    const uint64_t exec = 1ull | (1ull << 39);
    wf->set_exec(exec);
    auto decoder = Decoder::create(arch);
    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    state.bind(0x200, &hazards, [](void *context, const auto &hazard) {
      static_cast<decltype(hazards) *>(context)->push_back(hazard);
    });
    for (bool a16 : {false, true}) {
      // 2D_ARRAY supplies three coordinates but only X/Y have derivatives.
      // For A16 3D, X/Y share v2 and Z uses only the low half of NSA v9.
      const uint8_t dim = a16 ? amdgpu::kImageDim3d : amdgpu::kImageDim2dArray;
      cu->write_sgpr(wf->sgpr_alloc().base + 1, 20u << 20); // R32_UINT
      cu->write_sgpr(wf->sgpr_alloc().base + 3, uint32_t(dim + amdgpu::kImage1d) << 28);
      auto words = arch == rocjitsu::IsaFamily::Rdna1
                       ? rdna1::build_mimg(rdna1::kImageGetLodMimg, {.nsa = 1,
                                                                     .dim = dim,
                                                                     .dmask = 1,
                                                                     .vaddr = 2,
                                                                     .vdata = 8,
                                                                     .ssamp = 2,
                                                                     .a16 = uint8_t(a16)})
                       : rdna2::build_mimg(rdna2::kImageGetLodMimg, {.nsa = 1,
                                                                     .dim = dim,
                                                                     .dmask = 1,
                                                                     .vaddr = 2,
                                                                     .vdata = 8,
                                                                     .ssamp = 2,
                                                                     .a16 = uint8_t(a16)});
      for (uint32_t second : {9u, 23u}) {
        // v23 is physically backed but outside the allocation, so the query reads v0.
        const std::array<uint32_t, 3> encoded{words[0], words[1], second | (12u << 8)};
        auto decoded = decoder->decode_window(encoded);
        ASSERT_TRUE(decoded.succeeded());
        const auto &inst = *decoded.value();
        EXPECT_EQ(MemoryWaitScoreboard::result_lanes(inst, *wf), exec);
        const auto check = [&](uint16_t reg, unsigned lane, uint8_t bytes, bool expected) {
          SCOPED_TRACE(testing::Message() << "a16=" << a16 << " second=" << second << " reg=" << reg
                                          << " lane=" << lane << " bytes=" << unsigned(bytes));
          state.clear();
          hazards.clear();
          state.add({state.issue(WaitCounterKind::Load),
                     0x100,
                     uint64_t{1} << lane,
                     {RegClass::VGPR, reg, 1},
                     WaitCounterKind::Load,
                     bytes});
          state.check_instruction(inst, *wf);
          EXPECT_EQ(hazards.size(), expected ? 1u : 0u);
          if (!hazards.empty()) {
            EXPECT_FALSE(hazards.front().write);
          }
        };
        const uint16_t other = second == 23 ? 0 : 9;
        for (unsigned lane : {0u, 1u, 2u, 3u, 4u, 36u, 37u, 38u, 39u}) {
          const bool gradient_lane = lane < 3 || (lane >= 36 && lane < 39);
          check(2, lane, 0xc, gradient_lane);
          check(other, lane, 0x3, gradient_lane);
          check(other, lane, 0xc, gradient_lane && !a16);
        }
        check(3, 1, 0xf, false);  // gap in the NSA tuple
        check(12, 1, 0xf, false); // array index or unused extension byte
        check(8, 1, 0xf, false);  // inactive result lane
      }
    }
    wf->halt();
  }
}

TEST(MemoryWaitExecutionTest, Gfx11SampleAndLoadVmcntFollowsTheLaunchMode) {
  using namespace waitcheck_detail;
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    GpuMemory memory("vmcnt_memory");
    L2Cache l2("vmcnt_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "vmcnt_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wf, nullptr);
    auto &state = wf->ensure_memory_wait_scoreboard();
    const ClassifiedEvent sample{WaitCounterKind::Load, WaitEventKind::Sample};
    const ClassifiedEvent load{WaitCounterKind::Load, WaitEventKind::VmemNoSamplerLoad};
    const RegisterRef reg{RegClass::VGPR, 16, 1};
    for (bool ordered : {false, true}) {
      wf->set_ib_sts2_gfx11(ordered ? (arch == rocjitsu::IsaFamily::Rdna3 ? 2u : 1u) << 8 : 0u);
      for (bool sample_first : {false, true}) {
        state.clear();
        unsigned reports = 0;
        state.bind(0x200, &reports, [](void *context, const auto &hazard) {
          ++*static_cast<unsigned *>(context);
          EXPECT_EQ(hazard.required_wait, 0u);
        });
        const auto seq = state.issue(sample_first ? sample : load, arch);
        state.add({seq, 0x100, 1, reg, WaitCounterKind::Load, 0xf});
        state.issue(sample_first ? load : sample, arch);
        state.wait(WaitCounterKind::Load, 1);
        state.access(reg, 1, 0xf, false);
        EXPECT_EQ(reports, ordered ? 0u : 1u);
        state.wait(WaitCounterKind::Load, 0);
        state.access(reg, 1, 0xf, false);
        EXPECT_EQ(reports, ordered ? 0u : 1u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, D16ImageWaitsTrackPartialResultsAndRealImplicitReads) {
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("d16_image_wait_memory");
    L2Cache l2("d16_image_wait_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "d16_image_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    // Bind a 2D R32_UINT resource so the instruction reads its coordinates.
    const unsigned format_shift = arch == rocjitsu::IsaFamily::Rdna4 ? 17 : 20;
    cu->write_sgpr(wf->sgpr_alloc().base + 1, 20u << format_shift);
    cu->write_sgpr(wf->sgpr_alloc().base + 3, 9u << 28);
    cu->write_sgpr(wf->sgpr_alloc().base + 4, 63); // 64 R32 texels per 256-byte row.
    auto decoder = Decoder::create(arch);
    auto decode = [&](uint8_t dmask, uint8_t first_address = 2) -> DecodeResult {
      util::StringDiagnostic error;
      const test::Gfx11MimgEncoding mimg{.nsa = true,
                                         .dim = amdgpu::kImageDim2d,
                                         .unorm = true,
                                         .dmask = dmask,
                                         .d16 = true,
                                         .vaddr = first_address,
                                         .vdata = 8,
                                         .nsa_word = 6};
      if (arch == rocjitsu::IsaFamily::Rdna3) {
        return test::decode_gfx11_mimg<rdna3::MimgBuilderFields>(
            *decoder, rdna3::build_mimg, rdna3::kImageLoadMimg, mimg, error.emitter());
      }
      if (arch == rocjitsu::IsaFamily::Rdna3_5) {
        return test::decode_gfx11_mimg<rdna3_5::MimgBuilderFields>(
            *decoder, rdna3_5::build_mimg, rdna3_5::kImageLoadMimg, mimg, error.emitter());
      }
      const auto words = rdna4::build_vimage(rdna4::kImageLoadVimage, {.dim = amdgpu::kImageDim2d,
                                                                       .d16 = 1,
                                                                       .dmask = dmask,
                                                                       .vdata = 8,
                                                                       .vaddr0 = first_address,
                                                                       .vaddr1 = 6});
      return decoder->decode_window(words, 0, error.emitter());
    };

    auto &state = wf->ensure_memory_wait_scoreboard();
    unsigned reports = 0;
    auto bind_reports = [&] {
      state.bind(0x200, &reports,
                 [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
    };
    enum class ImageOp { Load, Sample, Gather };
    for (const auto op : {ImageOp::Load, ImageOp::Sample, ImageOp::Gather}) {
      const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4;
      const bool sample = op != ImageOp::Load;
      const bool gather = op == ImageOp::Gather;
      if (gather && !gfx12) {
        continue;
      }
      for (const uint8_t mask : {0, 1, 3, 5, 7, 8, 11, 15}) {
        if (gather && std::popcount(mask) != 1) {
          continue;
        }
        for (unsigned flags = 0; flags < 4; ++flags) {
          if (gfx12 && ((!sample && (flags || !mask)) || (!mask && !flags))) {
            continue; // These native paths reject the corresponding dropped fetch or feedback.
          }
          SCOPED_TRACE(testing::Message() << "op=" << static_cast<unsigned>(op)
                                          << " mask=" << unsigned{mask} << " feedback=" << flags);
          const test::Gfx11MimgEncoding fields{.dim = amdgpu::kImageDim2d,
                                               .dmask = mask,
                                               .d16 = true,
                                               .vaddr = 2,
                                               .vdata = 8,
                                               .tfe = (flags & 1) != 0,
                                               .lwe = (flags & 2) != 0};
          const auto decode_result = [&]() -> DecodeResult {
            if (gfx12 && !sample) {
              const auto words = rdna4::build_vimage(rdna4::kImageLoadVimage, {.dim = fields.dim,
                                                                               .d16 = true,
                                                                               .dmask = mask,
                                                                               .vdata = 8,
                                                                               .tfe = fields.tfe,
                                                                               .vaddr0 = 2,
                                                                               .vaddr1 = 6});
              return decoder->decode_window(words);
            }
            if (gfx12) {
              const auto words = rdna4::build_vsample(gather ? rdna4::kImageGather4LzVsample
                                                             : rdna4::kImageSampleLVsample,
                                                      {.dim = fields.dim,
                                                       .tfe = fields.tfe,
                                                       .d16 = true,
                                                       .dmask = mask,
                                                       .vdata = 8,
                                                       .lwe = fields.lwe,
                                                       .samp = 8,
                                                       .vaddr0 = 2,
                                                       .vaddr1 = 6,
                                                       .vaddr2 = 3});
              return decoder->decode_window(words);
            }
            return arch == rocjitsu::IsaFamily::Rdna3
                       ? test::decode_gfx11_mimg<rdna3::MimgBuilderFields>(
                             *decoder, rdna3::build_mimg,
                             sample ? rdna3::kImageSampleOMimg : rdna3::kImageLoadMimg, fields)
                       : test::decode_gfx11_mimg<rdna3_5::MimgBuilderFields>(
                             *decoder, rdna3_5::build_mimg,
                             sample ? rdna3_5::kImageSampleOMimg : rdna3_5::kImageLoadMimg, fields);
          };
          auto decoded = decode_result();
          ASSERT_TRUE(decoded.succeeded());
          auto &inst = *decoded.value();
          const uint16_t components = gather ? 4 : std::max(1, std::popcount(mask));
          const bool has_status = (fields.tfe && mask) || (sample && fields.lwe);
          const uint16_t payload_words = (components + 1) / 2;
          for (uint16_t word = 0; word <= payload_words; ++word) {
            const RegisterRef reg{RegClass::VGPR, static_cast<uint16_t>(8 + word), 1};
            const bool half_texel = (components & 1u) && (word + 1 == payload_words);
            for (const uint8_t half : {0x3, 0xc}) {
              SCOPED_TRACE(testing::Message() << "v" << reg.index << " mask=" << unsigned{half});
              const unsigned expected =
                  (word < payload_words || has_status) && !(half_texel && half == 0xc);
              // Future reads see writes to the payload and to the full feedback DWORD.
              state.clear();
              reports = 0;
              cu->track_memory_wait(inst, *wf);
              bind_reports();
              state.access(reg, 1, half, false);
              EXPECT_EQ(reports, expected);
              // Overwriting an older result follows the same byte mask.
              state.clear();
              reports = 0;
              state.add(
                  {state.issue(WaitCounterKind::Ds), 0x100, 1, reg, WaitCounterKind::Ds, half});
              bind_reports();
              state.check_instruction(inst, *wf);
              EXPECT_EQ(reports, expected);
            }
          }
        }
      }
    }
    for (const uint8_t dmask : {uint8_t{1}, uint8_t{7}}) {
      SCOPED_TRACE(unsigned{dmask});
      auto decoded = decode(dmask);
      ASSERT_TRUE(decoded.succeeded());
      auto &inst = *decoded.value();
      RegisterModifiers modifiers;
      inst.amdgpu_register_modifiers(modifiers);
      EXPECT_EQ(modifiers.memory_result_last_bytes, 0x3);
      const uint16_t last = static_cast<uint16_t>(8 + std::popcount(dmask) / 2);

      // The image result owns only the low half of its final VGPR.
      for (const bool write : {false, true}) {
        state.clear();
        reports = 0;
        cu->track_memory_wait(inst, *wf);
        bind_reports();
        state.access({RegClass::VGPR, last, 1}, 1, 0xc, write);
        EXPECT_EQ(reports, 0u);
        state.access({RegClass::VGPR, last, 1}, 1, 0x3, write);
        EXPECT_EQ(reports, 1u);
      }

      // Destination preservation is not a real read, but an address register is.
      for (const uint16_t pending : {last, uint16_t{2}}) {
        state.clear();
        reports = 0;
        state.add({state.issue(WaitCounterKind::Ds),
                   0x100,
                   1,
                   {RegClass::VGPR, pending, 1},
                   WaitCounterKind::Ds,
                   pending == last ? uint8_t{0xc} : uint8_t{0xf}});
        bind_reports();
        state.check_instruction(inst, *wf);
        EXPECT_EQ(reports, pending == 2 ? 1u : 0u);
      }

      // A register can be both the preserved destination and a real coordinate
      // source. Preservation must not erase the coordinate dependency.
      auto aliased = decode(dmask, static_cast<uint8_t>(last));
      ASSERT_TRUE(aliased.succeeded());
      state.clear();
      reports = 0;
      state.add({state.issue(WaitCounterKind::Ds),
                 0x100,
                 1,
                 {RegClass::VGPR, last, 1},
                 WaitCounterKind::Ds,
                 0xc});
      bind_reports();
      state.check_instruction(*aliased.value(), *wf);
      EXPECT_EQ(reports, 1u);

      // GFX11 image loads have ordered writeback within their completion class.
      // A second partial load can supersede the first low-half result without
      // treating its preservation of the high half as a read of the low half.
      if (arch != rocjitsu::IsaFamily::Rdna4) {
        state.clear();
        reports = 0;
        cu->track_memory_wait(inst, *wf);
        bind_reports();
        state.check_instruction(inst, *wf);
        EXPECT_EQ(reports, 0u);
        const auto diagnostics = cu->memory_wait_diagnostic_count();
        cu->track_memory_wait(inst, *wf);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), diagnostics);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx10D16TexelStatusAndPayloadHaveIndependentByteMasks) {
  using namespace waitcheck_detail;
  const auto sample = [](uint8_t mask, bool tfe, bool lwe) {
    return rdna1::build_mimg(rdna1::kImageSampleLz, {.dim = 1,
                                                     .dmask = mask,
                                                     .tfe = uint8_t(tfe),
                                                     .lwe = uint8_t(lwe),
                                                     .vdata = 8,
                                                     .ssamp = 2,
                                                     .d16 = 1});
  };
  struct Case {
    std::array<uint32_t, 2> words;
    std::array<uint8_t, 3> masks; // Written bytes in v8, v9 and v10.
    bool sampler;
    rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna1;
  };
  const Case cases[] = {
      {sample(1, true, false), {0x3, 0xf, 0}, true},
      {sample(7, false, true), {0xf, 0x3, 0xf}, true},
      {sample(3, true, true), {0xf, 0xf, 0}, true},
      {sample(7, false, false), {0xf, 0x3, 0}, true},
      {rdna1::build_mubuf(rdna1::kBufferLoadShortD16Hi, {.vdata = 8, .tfe = 1, .soffset = 128}),
       {0xc, 0xf, 0},
       false},
      {rdna1::build_mubuf(rdna1::kBufferLoadFormatD16Xyz,
                          {.opm = 1, .vdata = 8, .tfe = 1, .soffset = 128}),
       {0xf, 0x3, 0xf},
       false},
      {rdna1::build_mtbuf(rdna1::kTbufferLoadFormatD16X,
                          {.format = 20, .vdata = 8, .opm = 1, .tfe = 1, .soffset = 128}),
       {0x3, 0xf, 0},
       false},
      {rdna2::build_mimg(rdna2::kImageSampleLz,
                         {.dim = 1, .dmask = 7, .vdata = 8, .ssamp = 2, .d16 = 1}),
       {0xf, 0x3, 0},
       true,
       rocjitsu::IsaFamily::Rdna2},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.arch);
    GpuMemory memory("texel_status_wait_memory");
    L2Cache l2("texel_status_wait_l2");
    ComputeUnitCore::Config config{};
    config.arch = test.arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 32;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "texel_status_wait", config, &memory, &l2));
    auto *wave = cu->dispatch_wf(0, 0x100, 32, 16, 32);
    ASSERT_NE(wave, nullptr);
    ASSERT_FALSE(cu->sram_ecc());
    auto decoder = Decoder::create(config.arch);
    auto &state = wave->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    const auto bind = [&] {
      hazards.clear();
      state.bind(0x200, &hazards, [](void *context, const auto &hazard) {
        static_cast<decltype(hazards) *>(context)->push_back(hazard);
      });
    };
    auto decoded = decoder->decode_window(test.words);
    ASSERT_TRUE(decoded.succeeded());
    const auto &inst = *decoded.value();
    SCOPED_TRACE(inst.mnemonic());
    const ClassifiedEvent prior{WaitCounterKind::Load, test.sampler
                                                           ? WaitEventKind::VmemNoSamplerLoad
                                                           : WaitEventKind::Sample};
    for (uint16_t offset = 0; offset < test.masks.size(); ++offset) {
      const RegisterRef reg{RegClass::VGPR, uint16_t(8 + offset), 1};
      for (const bool high : {false, true}) {
        const uint8_t bytes = high ? 0xc : 0x3;
        // v_mov_b32_sdwa v3, vN src0_sel:WORD_0/WORD_1.
        const std::array<uint32_t, 2> mov{0x7e0602f9u,
                                          (high ? 0x00051600u : 0x00041600u) | reg.index};
        auto read = decoder->decode_window(mov);
        ASSERT_TRUE(read.succeeded());
        for (const bool waited : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << "reg=" << reg.index << " high=" << high << " waited=" << waited);
          const bool hazard = !waited && (test.masks[offset] & bytes);
          const auto check = [&](const Instruction &consumer, bool write) {
            SCOPED_TRACE(write ? "incoming WAW" : "pending RAW");
            wave->set_exec(2); // The producer issued on lanes 0 and 2.
            state.check_instruction(consumer, *wave);
            EXPECT_TRUE(hazards.empty());
            wave->set_exec(4);
            state.check_instruction(consumer, *wave);
            EXPECT_EQ(hazards.size(), unsigned(hazard));
            if (!hazards.empty()) {
              EXPECT_EQ(hazards.front().write, write);
              EXPECT_EQ(hazards.front().reg.index, reg.index);
            }
          };
          state.clear();
          wave->set_exec(5);
          cu->track_memory_wait(*decoded.value(), *wave);
          bind();
          if (waited) {
            state.wait(WaitCounterKind::Load, 0);
          }
          check(*read.value(), false);

          // The incoming write can race an older result from the other VMEM return order.
          state.clear();
          state.add({state.issue(prior, config.arch), 0x80, 5, reg, WaitCounterKind::Load, bytes});
          bind();
          if (waited) {
            state.wait(WaitCounterKind::Load, 0);
          }
          check(inst, true);
        }
      }
    }
    wave->halt();
  }
}

TEST(MemoryWaitExecutionTest, Cdna1DiscardedValuDoesNotAcquirePendingSources) {
  for (bool wait : {false, true}) {
    for (uint32_t dst : {3u, 40u}) {
      SCOPED_TRACE(testing::Message() << "dst=" << dst << " wait=" << wait);
      GpuMemory memory("discarded_valu_memory");
      L2Cache l2("discarded_valu_l2");
      ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Cdna1;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 96;
      config.vgprs_per_wf = 64;
      config.lds_size_kb = 64;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("discarded_valu_cu", config, &memory, &l2);
      constexpr uint64_t pc = 0x4000;
      auto *wave = cu->dispatch_wf(0, pc, 96, 16, 64);
      ASSERT_NE(wave, nullptr);
      wave->set_exec(1);
      wave->set_lds_size(256);
      const auto base = wave->vgpr_alloc().base;
      cu->write_vgpr(base + 1, 0, 4);
      cu->write_vgpr(base + dst, 0, 0xcafe0000);
      cu->lds().write32(4, 0x12345678);
      memory.write32(pc, 0xd86c0000); // ds_read_b32 v0, v1
      memory.write32(pc + 4, 1);
      const uint64_t consumer = pc + (wait ? 12 : 8);
      if (wait) {
        memory.write32(pc + 8, 0xbf8cc07f); // s_waitcnt lgkmcnt(0)
      }
      memory.write32(consumer, 0x7e000300 | (dst << 17)); // v_mov_b32 vdst, v0
      for (unsigned tick = 0; wave->pc <= consumer && tick < 32; ++tick) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wave->pc, consumer + 4);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(!wait && dst == 3));
      EXPECT_EQ(cu->read_vgpr(base + dst, 0), dst == 3 ? 0x12345678u : 0xcafe0000u);
    }
  }
}

TEST(MemoryWaitExecutionTest, SampleAndLoadWaitsAreIndependent) {
  GpuMemory memory("sample_wait_memory");
  L2Cache l2("sample_wait_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 32;
  config.vgprs_per_wf = 32;
  auto cu = ComputeUnitCore::create("sample_wait_cu", config, &memory, &l2);
  auto *wf = cu->dispatch_wf(0, 0, 32, 32);
  ASSERT_NE(wf, nullptr);
  wf->wait_counters().increment(WaitCounterType::LOADCNT);
  wf->wait_for({.samplecnt = 0});
  EXPECT_TRUE(wf->wait_satisfied());
  wf->wait_counters().increment(WaitCounterType::SAMPLECNT);
  EXPECT_FALSE(wf->wait_satisfied());
  wf->wait_counters().decrement(WaitCounterType::SAMPLECNT);
  EXPECT_TRUE(wf->wait_satisfied());
  wf->wait_for({.vmcnt = 0});
  EXPECT_FALSE(wf->wait_satisfied());
  wf->wait_counters().decrement(WaitCounterType::LOADCNT);
  EXPECT_TRUE(wf->wait_satisfied());
  wf->halt();
}

TEST(MemoryWaitExecutionTest, SampleWaitMasksUpperImmediateBits) {
  GpuMemory memory("sample_wait_memory");
  L2Cache l2("sample_wait_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 32;
  config.vgprs_per_wf = 32;
  auto cu = ComputeUnitCore::create("sample_wait_cu", config, &memory, &l2);
  Wavefront *wf = cu->dispatch_wf(0, 0, 32, 32);
  ASSERT_NE(wf, nullptr);
  std::unique_ptr<Decoder> decoder = Decoder::create(config.arch);
  ASSERT_NE(decoder, nullptr);
  for (uint16_t threshold : std::array<uint16_t, 3>{0x3f, 0x40, 0x80}) {
    SCOPED_TRACE(threshold);
    wf->wait_counters().increment(WaitCounterType::SAMPLECNT);
    const auto words = rdna4::build_sopp(rdna4::kSWaitSamplecnt, {.simm16 = threshold});
    DecodeResult decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    decoded.value()->execute(*decoded.value(), wf);
    EXPECT_EQ(wf->wait_satisfied(), threshold == 0x3f);
    wf->wait_counters().decrement(WaitCounterType::SAMPLECNT);
    EXPECT_TRUE(wf->wait_satisfied());
  }
  wf->halt();
}

TEST(MemoryWaitExecutionTest, WaitIdleAndRdna4CompatibilityWaitDrainEveryFunctionalCounter) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (uint32_t word : {0xbf890000u, 0xbf89fc07u, 0xbf89ffffu, 0xbf8a0000u}) {
      if (arch == rocjitsu::IsaFamily::Cdna5 && word != 0xbf8a0000u) {
        continue;
      }
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(word);
      GpuMemory memory("wait_memory");
      L2Cache l2("wait_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "wait_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf);
      ASSERT_NE(wf, nullptr);
      const auto counters = {WaitCounterType::LOADCNT,  WaitCounterType::STORECNT,
                             WaitCounterType::DSCNT,    WaitCounterType::KMCNT,
                             WaitCounterType::EXPCNT,   WaitCounterType::TENSORCNT,
                             WaitCounterType::ASYNCCNT, WaitCounterType::SAMPLECNT};
      for (auto counter : counters) {
        wf->wait_counters().increment(counter);
      }
      auto decoder = Decoder::create(arch);
      util::StringDiagnostic error;
      auto decoded =
          decoder->decode_window(std::span<const uint32_t>(&word, 1), 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      auto &inst = *decoded.value();
      inst.execute(inst, wf);
      EXPECT_EQ(wf->state(), WfState::WAITCNT);
      for (auto counter : counters) {
        EXPECT_FALSE(wf->wait_satisfied());
        wf->wait_counters().decrement(counter);
      }
      EXPECT_TRUE(wf->wait_satisfied());
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, EveryCompletionCounterKeepsItsOwnOrderedSuffix) {
  for (auto counter : {WaitCounterKind::Load, WaitCounterKind::Store, WaitCounterKind::Ds,
                       WaitCounterKind::Km, WaitCounterKind::Exp, WaitCounterKind::Sample,
                       WaitCounterKind::Bvh, WaitCounterKind::Async, WaitCounterKind::Tensor}) {
    SCOPED_TRACE(wait_counter_name(counter));
    state.clear();
    hazards.clear();
    load(5, counter);
    state.issue(counter); // A producer without a register result still counts.
    load(6, counter);
    state.wait(counter, 1);
    EXPECT_EQ(state.outstanding(counter), 1u);
    read(5);
    EXPECT_TRUE(hazards.empty());
    read(6);
    ASSERT_EQ(hazards.size(), 1u);
    EXPECT_EQ(hazards.front().required_wait, 0u);
  }
}

TEST_F(MemoryWaitScoreboardTest, MixedHardwareEventKindsRequireAZeroWait) {
  state.add({state.issue(WaitCounterKind::Exp, false, 1),
             0x100,
             1,
             {RegClass::VGPR, 5, 1},
             WaitCounterKind::Exp,
             0xf});
  state.issue(WaitCounterKind::Exp, false, 2);
  state.wait(WaitCounterKind::Exp, 1);
  read(5);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards.front().required_wait, 0u);
  state.wait(WaitCounterKind::Exp, 0);
  state.add({state.issue(WaitCounterKind::Exp, false, 1),
             0x100,
             1,
             {RegClass::VGPR, 6, 1},
             WaitCounterKind::Exp,
             0xf});
  state.issue(WaitCounterKind::Exp, false, 1);
  state.wait(WaitCounterKind::Exp, 1);
  read(6);
  EXPECT_EQ(hazards.size(), 1u); // Zero wait reset the mixed-kind state.
}

TEST(MemoryWaitExecutionTest, FormattedLoadsTrackRegisterLayoutInsteadOfMemoryFootprint) {
  GpuMemory memory("format_wait_memory");
  L2Cache l2("format_wait_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "format_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  auto decoder = Decoder::create(config.arch);
  struct Case {
    uint16_t opcode;
    std::array<uint8_t, 4> bytes;
  };
  const Case cases[] = {
      {rdna4::kBufferLoadFormatXVbuffer, {0xf, 0, 0, 0}},
      {rdna4::kBufferLoadFormatXyzwVbuffer, {0xf, 0xf, 0xf, 0xf}},
      {rdna4::kTbufferLoadFormatXyzwVbuffer, {0xf, 0xf, 0xf, 0xf}},
      {rdna4::kBufferLoadD16FormatXVbuffer, {0x3, 0, 0, 0}},
      {rdna4::kBufferLoadD16HiFormatXVbuffer, {0xc, 0, 0, 0}},
      {rdna4::kBufferLoadD16FormatXyVbuffer, {0xf, 0, 0, 0}},
      {rdna4::kBufferLoadD16FormatXyzVbuffer, {0xf, 0x3, 0, 0}},
      {rdna4::kBufferLoadD16FormatXyzwVbuffer, {0xf, 0xf, 0, 0}},
  };
  for (const auto &test : cases) {
    // The two formats read four and sixteen bytes, independently of the VGPR count.
    for (uint32_t format : {46u, 62u}) {
      for (uint8_t destination : {8, 31}) {
        SCOPED_TRACE(test.opcode);
        SCOPED_TRACE(format);
        SCOPED_TRACE(destination);
        const uint32_t scalar = wf->sgpr_alloc().base;
        cu->write_sgpr(scalar + 4, 0x1000);
        cu->write_sgpr(scalar + 5, 0);
        cu->write_sgpr(scalar + 6, 64);
        cu->write_sgpr(scalar + 7,
                       4 | (5 << 3) | (6 << 6) | (7 << 9) | (format << 12) | (1u << 28));
        const auto words =
            rdna4::build_vbuffer(test.opcode, {.soffset = rdna4::OPR_SREG_M0_NULL,
                                               .vdata = destination,
                                               .rsrc = 4,
                                               .format = static_cast<uint8_t>(format)});
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        auto &inst = *decoded.value();
        const bool valid = destination == 8 || test.bytes[1] == 0;
        auto &state = wf->ensure_memory_wait_scoreboard();
        // Probe overwrite footprints before execute_impl has created a payload.
        for (unsigned offset = 0; offset < test.bytes.size(); ++offset) {
          for (uint8_t bytes : {0x3, 0xc}) {
            for (uint64_t lanes : {1, 2}) {
              state.clear();
              unsigned reports = 0;
              state.bind(0x200, &reports,
                         [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
              state.add({state.issue(WaitCounterKind::Ds),
                         0x100,
                         lanes,
                         {RegClass::VGPR, static_cast<uint16_t>(destination + offset), 1},
                         WaitCounterKind::Ds,
                         bytes});
              state.check_instruction(inst, *wf);
              EXPECT_EQ(reports, valid && lanes == 1 && (test.bytes[offset] & bytes) ? 1u : 0u)
                  << "offset=" << offset << " bytes=" << unsigned(bytes);
            }
          }
        }
        state.clear();
        inst.execute(inst, wf);
        ASSERT_NE(inst.data(), nullptr);
        for (unsigned offset = 0; offset < test.bytes.size(); ++offset) {
          for (uint8_t bytes : {0x3, 0xc}) {
            for (bool waited : {false, true}) {
              for (bool write : {false, true}) {
                SCOPED_TRACE(offset);
                SCOPED_TRACE(bytes);
                SCOPED_TRACE(waited);
                SCOPED_TRACE(write);
                state.clear();
                cu->track_memory_wait(inst, *wf);
                unsigned reports = 0;
                state.bind(0x200, &reports,
                           [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
                if (waited) {
                  state.wait(WaitCounterKind::Load, 0);
                }
                const RegisterRef reg{RegClass::VGPR, static_cast<uint16_t>(destination + offset),
                                      1};
                state.access(reg, 2, bytes, write); // Inactive lane never needs a wait.
                EXPECT_EQ(reports, 0u);
                state.access(reg, 1, bytes, write);
                EXPECT_EQ(reports, valid && !waited && (test.bytes[offset] & bytes) ? 1u : 0u);
              }
            }
          }
        }
      }
    }
  }
}

// With SRAM ECC, a D16 load writes its whole destination dword, so the
// unselected half is also pending until the wait. Without it, only the
// selected half is.
TEST(MemoryWaitExecutionTest, SramEccD16ResultsCoverTheWholeDword) {
  struct Case {
    rocjitsu::IsaFamily arch;
    bool sram_ecc;
    std::vector<uint32_t> words;
    std::array<uint8_t, 2> bytes; // Pending bytes of v8 and v9 without SRAM ECC.
  };
  const auto vector = [](auto words) { return std::vector<uint32_t>(words.begin(), words.end()); };
  const Case cases[] = {
      {rocjitsu::IsaFamily::Cdna4,
       true,
       vector(cdna4::build_mubuf(cdna4::kBufferLoadShortD16Mubuf, {.vdata = 8, .soffset = 128})),
       {0x3, 0}},
      {rocjitsu::IsaFamily::Cdna4,
       true,
       vector(
           cdna4::build_mubuf(cdna4::kBufferLoadFormatD16XyzMubuf, {.vdata = 8, .soffset = 128})),
       {0xf, 0x3}},
      {rocjitsu::IsaFamily::Cdna5,
       true,
       vector(cdna5::build_vbuffer(cdna5::kBufferLoadD16B16Vbuffer,
                                   {.soffset = kModernNullSelector, .vdata = 8, .rsrc = 4})),
       {0x3, 0}},
      {rocjitsu::IsaFamily::Cdna5,
       true,
       vector(cdna5::build_vbuffer(cdna5::kBufferLoadD16HiB16Vbuffer,
                                   {.soffset = kModernNullSelector, .vdata = 8, .rsrc = 4})),
       {0xc, 0}},
      {rocjitsu::IsaFamily::Cdna5,
       true,
       vector(cdna5::build_vglobal(cdna5::kGlobalLoadD16B16Vglobal,
                                   {.saddr = 124, .vdst = 8, .vaddr = 0})),
       {0x3, 0}},
      {rocjitsu::IsaFamily::Rdna4,
       false,
       vector(rdna4::build_vglobal(rdna4::kGlobalLoadD16B16Vglobal,
                                   {.saddr = 124, .vdst = 8, .vaddr = 0})),
       {0x3, 0}},
      {rocjitsu::IsaFamily::Rdna4,
       false,
       vector(rdna4::build_vbuffer(rdna4::kBufferLoadD16FormatXyzVbuffer,
                                   {.soffset = rdna4::OPR_SREG_M0_NULL, .vdata = 8, .rsrc = 4})),
       {0xf, 0x3}},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.arch);
    GpuMemory memory("sram_ecc_d16_memory");
    L2Cache l2("sram_ecc_d16_l2");
    ComputeUnitCore::Config config{};
    config.arch = test.arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "sram_ecc_d16_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wf, nullptr);
    ASSERT_EQ(cu->sram_ecc(), test.sram_ecc);
    wf->set_exec(1);
    auto decoder = Decoder::create(config.arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(test.words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &inst = *decoded.value();
    SCOPED_TRACE(inst.mnemonic());
    auto &state = wf->ensure_memory_wait_scoreboard();
    for (unsigned offset = 0; offset < test.bytes.size(); ++offset) {
      const uint8_t pending = test.bytes[offset] && test.sram_ecc ? 0xf : test.bytes[offset];
      for (uint8_t half : {0x3, 0xc}) {
        for (bool waited : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << "v" << 8 + offset << " bytes=" << unsigned(half) << " waited=" << waited);
          state.clear();
          cu->track_memory_wait(inst, *wf);
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          if (waited) {
            state.wait(WaitCounterKind::Load, 0);
          }
          state.access({RegClass::VGPR, static_cast<uint16_t>(8 + offset), 1}, 1, half, false);
          EXPECT_EQ(reports, !waited && (pending & half) ? 1u : 0u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Cdna5UnallocatedAtomicResultSuppressesTheLdsUpdate) {
  for (uint8_t dst : {31, 32}) {
    SCOPED_TRACE(dst);
    GpuMemory memory("cdna5_atomic_memory");
    L2Cache l2("cdna5_atomic_l2");
    ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna5;
    cfg.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 96;
    cfg.vgprs_per_wf = 512;
    cfg.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "cdna5_atomic", cfg, &memory, &l2));
    constexpr uint64_t pc = 0x1000;
    auto *wf = cu->dispatch_wf(0, pc, 96, 288);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    wf->set_lds_size(1024);
    wf->lds().write32(0, 1);
    wf->lds().write32(8, 41);
    const auto vb = wf->vgpr_alloc().base;
    cu->write_vgpr(vb + 1, 0, 0);
    cu->write_vgpr(vb + 2, 0, 8);
    cu->write_vgpr(vb + 256 + dst, 0, 0xfeed);
    const auto load = cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 1, .vdst = 3});
    const auto add = cdna5::build_vds(cdna5::kDsAddRtnU32Vds, {.addr = 2, .data0 = 3, .vdst = dst});
    memory.write32(pc, load[0]);
    memory.write32(pc + 4, load[1]);
    memory.write32(pc + 8, add[0]);
    memory.write32(pc + 12, add[1]);
    cu->step();
    class Observer final : public ExecutionPlugin {
    public:
      Observer() : ExecutionPlugin("atomic_reads") {}
      uint64_t lanes = 0;
      void onAmdgpuReadVgprLanes(const Wavefront *, uint32_t, uint64_t mask, uint8_t) override {
        lanes |= mask;
      }
    };
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto observer = std::make_unique<Observer>();
    auto *observed = observer.get();
    ASSERT_TRUE(group->add(std::move(observer)));
    cu->set_plugin_group(group);
    group->onInit();
    wf->set_vgpr_msb_mode(0x40); // Only the return destination is in bank 1.
    cu->step();
    EXPECT_EQ(wf->pc, pc + 16);
    const bool fits = dst == 31;
    EXPECT_EQ(observed->lanes, fits ? 1u : 0u);
    EXPECT_EQ(wf->exec(), 1u);
    EXPECT_EQ(wf->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Ds), 2u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), fits ? 1u : 0u);
    EXPECT_EQ(wf->lds().read32(8), fits ? 42u : 41u);
    EXPECT_EQ(cu->read_vgpr(vb + 256 + dst, 0), fits ? 41u : 0xfeedu);
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xSuppressedMemoryTuplesHaveNoRegisterDependency) {
  enum class Load { DwordPair, TwoAddresses, BufferTfe, PackedBufferTfe, DroppedImageTfe, Stack };
  for (Load op : {Load::DwordPair, Load::TwoAddresses, Load::BufferTfe, Load::PackedBufferTfe,
                  Load::DroppedImageTfe, Load::Stack}) {
    for (bool valid : {true, false}) {
      SCOPED_TRACE(testing::Message() << "op=" << static_cast<unsigned>(op) << " valid=" << valid);
      GpuMemory memory("gfx115x_guest_vgpr_extent");
      L2Cache l2("l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config cfg{};
      cfg.arch = rocjitsu::IsaFamily::Rdna3_5;
      cfg.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      cfg.num_wf_slots = 1;
      cfg.sgprs_per_wf = 106;
      cfg.vgprs_per_wf = 64;
      cfg.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "gfx115x", cfg, &memory, &l2));

      constexpr uint64_t pc = 0x1000;
      auto *wf = cu->dispatch_wf(0, pc, 106, /*guest VGPRs=*/32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      wf->set_lds_size(1024);
      const uint8_t width = op == Load::PackedBufferTfe ? 3 : 2;
      const uint8_t dst = static_cast<uint8_t>(32 - width + !valid);
      const uint8_t read = op == Load::Stack ? 12 : op == Load::DroppedImageTfe ? dst : 31;
      const uint32_t vb = wf->vgpr_alloc().base;
      cu->write_vgpr(vb + read, 0, 0xfeed);
      wf->lds().write32(0, 101);
      wf->lds().write32(4, 102);
      const uint32_t sb = wf->sgpr_alloc().base;
      cu->write_sgpr(sb, 0x8000);
      cu->write_sgpr(sb + 2, 4);
      cu->write_sgpr(sb + 3, (2u << 28) | (20u << 12));
      memory.write32(0x8000, 103);
      std::array<uint32_t, 2> load;
      switch (op) {
      case Load::DwordPair:
        load = rdna3_5::build_ds(rdna3_5::kDsLoadB64Ds, {.addr = 2, .vdst = dst});
        break;
      case Load::TwoAddresses:
        load =
            rdna3_5::build_ds(rdna3_5::kDsLoad2addrB32Ds, {.offset1 = 1, .addr = 2, .vdst = dst});
        break;
      case Load::BufferTfe:
      case Load::PackedBufferTfe:
        load = rdna3_5::build_mubuf(op == Load::BufferTfe ? rdna3_5::kBufferLoadB32Mubuf
                                                          : rdna3_5::kBufferLoadD16FormatXyzMubuf,
                                    {.vdata = dst, .tfe = 1, .soffset = 128});
        break;
      case Load::DroppedImageTfe:
        load = rdna3_5::build_mimg(rdna3_5::kImageLoadMimg,
                                   {.dim = 1, .dmask = 0, .vdata = dst, .tfe = 1});
        break;
      case Load::Stack:
        load = rdna3_5::build_ds(
            rdna3_5::kDsBvhStackRtnB32Ds,
            {.addr = static_cast<uint8_t>(valid ? 31 : 32), .data0 = 4, .data1 = 8, .vdst = read});
        break;
      }
      const auto move = rdna3_5::build_vop1(rdna3_5::kVMovB32Vop1,
                                            {.src0 = static_cast<uint16_t>(256 + read), .vdst = 3});
      memory.write32(pc, load[0]);
      memory.write32(pc + 4, load[1]);
      memory.write32(pc + 8, move[0]);

      // Seed a producer from a different ordering class. A suppressed load
      // must neither overwrite that result nor create a new register producer.
      auto &state = wf->ensure_memory_wait_scoreboard();
      const bool vmem =
          op == Load::BufferTfe || op == Load::PackedBufferTfe || op == Load::DroppedImageTfe;
      const auto counter = vmem ? WaitCounterKind::Load : WaitCounterKind::Ds;
      const auto prior = vmem ? WaitCounterKind::Ds : WaitCounterKind::Load;
      state.add({state.issue(prior), pc - 4, 1, {RegClass::VGPR, read, 1}, prior, 0xf});
      cu->step();
      EXPECT_EQ(wf->pc, pc + 8);
      // A resident buffer leaves its TFE status register and the older result intact.
      const bool writes_read_register =
          valid && op != Load::BufferTfe && op != Load::PackedBufferTfe;
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), writes_read_register ? 1u : 0u);
      EXPECT_EQ(state.outstanding(counter), 1u);
      state.wait(prior, 0);
      cu->step();
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), writes_read_register ? 2u : 0u);
      if (!writes_read_register) {
        EXPECT_EQ(cu->read_vgpr(vb + 3, 0), 0xfeedu);
      }
      if (valid && (op == Load::DwordPair || op == Load::TwoAddresses)) {
        EXPECT_EQ(cu->read_vgpr(vb + 3, 0), 102u);
      } else if (valid && op == Load::BufferTfe) {
        EXPECT_EQ(cu->read_vgpr(vb + dst, 0), 103u);
      }
      wf->halt();
    }
  }
}

class Gfx115xSourceWaitProgram {
public:
  GpuMemory memory{"gfx115x_source_wait_memory"};
  L2Cache l2{"l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  Wavefront *wf = nullptr;
  uint64_t consumer_pc = 0;

  void initialize(uint8_t producer, uint8_t consumer_exec, bool wait,
                  const std::array<uint32_t, 2> &consumer) {
    l2.set_backing_memory(&memory);
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Rdna3_5;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 64;
    config.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "gfx115x", config, &memory, &l2));
    constexpr uint64_t pc = 0x1000;
    wf = cu->dispatch_wf(0, pc, 106, /*guest VGPRs=*/32, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_lds_size(256);
    wf->lds().write32(0, 107);
    const auto load = rdna3_5::build_ds(rdna3_5::kDsLoadB32Ds, {.addr = 4, .vdst = producer});
    memory.write32(pc, load[0]);
    memory.write32(pc + 4, load[1]);
    uint64_t next = pc + 8;
    if (wait) {
      memory.write32(next, rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp)[0]);
      next += 4;
    }
    const auto exec = rdna3_5::build_sop1(
        rdna3_5::kSMovB32Sop1, {.ssrc0 = static_cast<uint8_t>(128 + consumer_exec), .sdst = 126});
    memory.write32(next, exec[0]);
    consumer_pc = next + 4;
    memory.write32(consumer_pc, consumer[0]);
    memory.write32(consumer_pc + 4, consumer[1]);
  }

  void issue_load(uint64_t lanes) {
    wf->set_exec(lanes);
    for (unsigned step = 0; step < 8 && wf->pc != consumer_pc; ++step) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, consumer_pc);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  }
};

TEST(MemoryWaitExecutionTest, Gfx115xImageStoreWaitsForFallbackDataRegister) {
  for (const uint8_t producer : {0, 3}) {
    for (const bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << "producer=" << +producer << " waited=" << waited);
      const auto store = rdna3_5::build_mimg(
          rdna3_5::kImageStoreMimg, {.dim = 1, .unorm = 1, .dmask = 3, .vaddr = 8, .vdata = 32});
      Gfx115xSourceWaitProgram runner;
      ASSERT_NO_FATAL_FAILURE(runner.initialize(producer, 1, waited, store));
      // v32 is outside this wave's allocation, so the store consumes v0.
      constexpr uint64_t texel = 0x4000;
      const auto sb = runner.wf->sgpr_alloc().base, vb = runner.wf->vgpr_alloc().base;
      runner.cu->write_sgpr(sb, texel >> 8);
      runner.cu->write_sgpr(sb + 1, (61u << 20) | (2u << 30)); // RGBA32_UINT, width 3
      runner.cu->write_sgpr(sb + 2, 1u << 14);                 // Height 2
      runner.cu->write_sgpr(sb + 3, (9u << 28) | 4u | (5u << 3) | (6u << 6) | (7u << 9));
      runner.cu->write_sgpr(sb + 4, 63); // 64-texel row pitch
      runner.cu->write_vgpr(vb, 0, 17);
      ASSERT_NO_FATAL_FAILURE(runner.issue_load(1));
      runner.cu->step();
      EXPECT_EQ(runner.wf->pc, runner.consumer_pc + 8);
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), producer == 0 && !waited ? 1u : 0u);
      runner.cu->l1_vector().flush_all();
      runner.l2.flush_all();
      EXPECT_EQ(runner.memory.read32(texel), producer == 0 ? 107u : 17u);
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xExportsCheckOnlyEnabledSourcesAndPartnerLanes) {
  enum class State { Ready, Skip, Retry };
  struct Case {
    uint8_t target, source, producer, producer_lane, exec, result_lanes, enable;
    bool depends;
    State state = State::Ready;
    uint8_t disabled_source = 7;
  };
  const Case cases[]{
      {0, 255, 0, 0, 1, 1, 1, true}, // v255 selects v0
      {0, 0, 0, 0, 1, 1, 1, true},
      {0, 2, 0, 0, 1, 1, 1, false, State::Ready, 0}, // v0 occurs only in disabled channels
      {0, 0, 0, 0, 1, 1, 0, false},
      {0, 2, 2, 1, 1, 1, 1, false},   // ordinary exports honor raw EXEC
      {21, 2, 2, 1, 1, 3, 1, true},   // even active lane includes odd partner
      {22, 255, 0, 0, 2, 3, 1, true}, // odd active lane includes even partner
      {21, 2, 2, 1, 2, 0, 1, false},  // wrong active parity
      {0, 0, 0, 0, 1, 0, 1, false, State::Skip},
      {0, 0, 0, 0, 1, 1, 1, true, State::Retry},
      {21, 255, 0, 1, 1, 3, 1, true, State::Retry},
  };
  for (const auto &test : cases) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "target=" << +test.target << " src=" << +test.source << " EXEC=" << +test.exec
                   << " enable=" << +test.enable << " state=" << static_cast<int>(test.state)
                   << " waited=" << waited);
      Gfx115xSourceWaitProgram runner;
      const auto export_inst = rdna3_5::build_exp({.en = test.enable,
                                                   .tgt = test.target,
                                                   .done = 1,
                                                   .vsrc0 = test.source,
                                                   .vsrc1 = test.disabled_source,
                                                   .vsrc2 = test.disabled_source,
                                                   .vsrc3 = test.disabled_source});
      ASSERT_NO_FATAL_FAILURE(runner.initialize(test.producer, test.exec, waited, export_inst));
      const uint8_t source = test.source < 32 ? test.source : 0;
      for (unsigned lane : {0u, 1u}) {
        runner.cu->write_vgpr(runner.wf->vgpr_alloc().base + source, lane, 42 + lane);
      }
      ASSERT_NO_FATAL_FAILURE(runner.issue_load(1u << test.producer_lane));
      auto &wf = *runner.wf;
      auto &scoreboard = wf.ensure_memory_wait_scoreboard();
      if (test.state == State::Retry) {
        wf.set_status_raw(wf.status_raw() & ~(1u << 8));
        runner.cu->step();
        ASSERT_EQ(wf.state(), WfState::EXPORT_WAIT);
        EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Exp), 0u);
        EXPECT_TRUE(wf.shader_exports().empty());
        EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), 0u);
        wf.set_status_raw(wf.status_raw() | (1u << 8));
      } else if (test.state == State::Skip) {
        wf.set_status_raw((wf.status_raw() | (1u << 18)) & ~(1u << 8));
      }
      runner.cu->step();
      EXPECT_EQ(wf.pc, runner.consumer_pc + 8);
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), !waited && test.depends ? 1u : 0u);
      if (test.state == State::Skip) {
        EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Exp), 0u);
        EXPECT_TRUE(wf.shader_exports().empty());
        continue;
      }
      if (test.state == State::Retry) {
        EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Exp), 1u);
      }
      ASSERT_EQ(wf.shader_exports().size(), 1u);
      const auto &value = wf.shader_exports().front();
      EXPECT_EQ(value.valid_lanes, test.result_lanes);
      for (unsigned lane : {0u, 1u}) {
        if (test.enable && (test.result_lanes & (1u << lane))) {
          EXPECT_EQ(value.values[lane][0],
                    source == test.producer && lane == test.producer_lane ? 107u : 42u + lane);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xBackToBackDualSourceExportsCheckBothPartnerLanes) {
  // The left export consumes lane 1 (partner of lane 0), the right consumes
  // lane 2 (partner of lane 3). One LDS producer can cover either or both.
  for (uint64_t produced : {0b0010u, 0b0100u, 0b0110u}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << "producer EXEC=" << produced << " waited=" << waited);
      Gfx115xSourceWaitProgram runner;
      const auto left = rdna3_5::build_exp({.en = 1, .tgt = 21, .vsrc0 = 0});
      const auto right = rdna3_5::build_exp({.en = 1, .tgt = 22, .done = 1, .vsrc0 = 255});
      ASSERT_NO_FATAL_FAILURE(runner.initialize(0, /*consumer EXEC=*/0b1001, waited, left));
      runner.memory.write32(runner.consumer_pc + 8, right[0]);
      runner.memory.write32(runner.consumer_pc + 12, right[1]);
      ASSERT_NO_FATAL_FAILURE(runner.issue_load(produced));
      runner.cu->step();
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), !waited && (produced & 2) ? 1u : 0u);
      runner.cu->step();
      // A pending producer reports its first overlapping access once.
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), waited ? 0u : 1u);
      const auto exports = runner.wf->shader_exports();
      ASSERT_EQ(exports.size(), 2u);
      EXPECT_EQ(exports[0].target, 21);
      EXPECT_EQ(exports[0].valid_lanes, 0b0011u);
      EXPECT_EQ(exports[0].values[1][0], produced & 2 ? 107u : 0u);
      EXPECT_EQ(exports[1].target, 22);
      EXPECT_EQ(exports[1].valid_lanes, 0b1100u);
      EXPECT_EQ(exports[1].values[2][0], produced & 4 ? 107u : 0u);
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xExportSourcesAndExecRemainProtectedUntilExpcnt) {
  struct Case {
    uint8_t target, source, exec, overwritten, lane;
    bool dependency, overwrite_exec = false;
  };
  const Case cases[]{
      {0, 2, 1, 2, 0, true},    {0, 2, 1, 0, 0, false}, // v0 appears only in disabled channels.
      {0, 255, 1, 0, 0, true},  {0, 2, 1, 2, 1, false},
      {21, 2, 1, 2, 1, true}, // The opposite-parity partner supplies this lane.
      {22, 255, 2, 0, 0, true}, {0, 2, 1, 0, 0, true, true},
  };
  for (const auto &test : cases) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "target=" << +test.target << " src=" << +test.source
                   << " dst=" << +test.overwritten << "." << +test.lane
                   << " write_exec=" << test.overwrite_exec << " waited=" << waited);
      Gfx115xSourceWaitProgram runner;
      const auto exp =
          rdna3_5::build_exp({.en = 1, .tgt = test.target, .done = 1, .vsrc0 = test.source});
      ASSERT_NO_FATAL_FAILURE(runner.initialize(10, test.exec, false, exp));
      uint64_t pc = runner.consumer_pc + 8;
      // Reading an exported register or EXEC does not race another reader.
      const uint8_t source = test.source == 255 ? 0 : test.source;
      runner.memory.write32(
          pc, rdna3_5::build_vop1(rdna3_5::kVMovB32Vop1,
                                  {.src0 = static_cast<uint16_t>(256 + source), .vdst = 20})[0]);
      pc += 4;
      if (waited) {
        runner.memory.write32(pc,
                              rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp, {.simm16 = 0xfff0})[0]);
        pc += 4;
      }
      if (test.overwrite_exec) {
        runner.memory.write32(
            pc, rdna3_5::build_sop1(rdna3_5::kSMovB32Sop1, {.ssrc0 = 129, .sdst = 126})[0]);
      } else {
        runner.memory.write32(pc, rdna3_5::build_vop1(rdna3_5::kVMovB32Vop1,
                                                      {.src0 = 137, .vdst = test.overwritten})[0]);
      }
      ASSERT_NO_FATAL_FAILURE(runner.issue_load(1));
      runner.cu->step(); // EXP
      ASSERT_EQ(runner.wf->shader_exports().size(), 1u);
      runner.cu->step(); // v_mov reads the source
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), 0u);
      if (waited) {
        runner.cu->step();
      }
      ASSERT_EQ(runner.wf->pc, pc);
      // Select the overwriting lane independently of the lane mask captured by EXP.
      if (!test.overwrite_exec) {
        runner.wf->set_exec(uint64_t{1} << test.lane);
      }
      runner.cu->step();
      if (!test.overwrite_exec) {
        EXPECT_EQ(runner.cu->read_vgpr_storage(runner.wf->vgpr_alloc().base + test.overwritten,
                                               test.lane),
                  9u);
      }
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), test.dependency && !waited ? 1u : 0u);
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xZeroExecExportsRespectDonePos0AndSkip) {
  struct Case {
    uint8_t exec, target;
    bool done, older, issues;
  };
  const Case cases[]{
      {0, 0, true, false, true},    {0, 12, false, false, true}, {0, 0, false, false, false},
      {0, 13, false, false, false}, {0, 0, false, true, false},  {0, 12, false, true, true},
      {1, 0, false, false, true},
  };
  for (const auto &test : cases) {
    for (bool skip : {false, true}) {
      for (bool ready : {false, true}) {
        for (bool wait : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << "exec=" << +test.exec << " target=" << +test.target
                       << " done=" << test.done << " prior=" << test.older << " skip=" << skip
                       << " ready=" << ready << " wait=" << wait);
          Gfx115xSourceWaitProgram runner;
          const auto tested = rdna3_5::build_exp({.en = 1, .tgt = test.target, .done = test.done});
          const auto prior = rdna3_5::build_exp({.tgt = 16, .done = 1});
          ASSERT_NO_FATAL_FAILURE(
              runner.initialize(10, test.exec, false, test.older ? prior : tested));
          uint64_t pc = runner.consumer_pc;
          if (test.older) {
            pc += 8;
            runner.memory.write32(pc, tested[0]);
            runner.memory.write32(pc + 4, tested[1]);
          }
          pc += 8;
          if (wait) {
            runner.memory.write32(
                pc, rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp, {.simm16 = 0xfff0})[0]);
            pc += 4;
          }
          runner.memory.write32(
              pc, rdna3_5::build_sop1(rdna3_5::kSMovB32Sop1, {.ssrc0 = 131, .sdst = 126})[0]);
          ASSERT_NO_FATAL_FAILURE(runner.issue_load(1));
          auto &wf = *runner.wf;
          auto &state = wf.ensure_memory_wait_scoreboard();
          if (test.older) {
            runner.cu->step();
          }
          EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), unsigned(test.older));
          constexpr uint32_t skip_bit = 1u << 18, ready_bit = 1u << 8;
          wf.set_status_raw((wf.status_raw() & ~(skip_bit | ready_bit)) | (skip ? skip_bit : 0) |
                            (ready ? ready_bit : 0));
          const bool accepted = test.issues && !skip;
          runner.cu->step();
          if (!ready && accepted) {
            EXPECT_EQ(wf.state(), WfState::EXPORT_WAIT);
            EXPECT_EQ(wf.shader_exports().size(), unsigned(test.older));
            EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), unsigned(test.older));
            wf.set_status_raw(wf.status_raw() | ready_bit);
            runner.cu->step();
          }
          EXPECT_EQ(wf.state(), WfState::RUNNING);
          const unsigned issued = unsigned(test.older) + unsigned(accepted);
          EXPECT_EQ(wf.shader_exports().size(), issued);
          EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), issued);
          if (accepted && !wf.shader_exports().empty()) {
            EXPECT_EQ(wf.shader_exports().back().valid_lanes, test.exec);
          }
          uint64_t held_lanes = 0;
          for (const auto &event : state.events()) {
            if (event.counter == WaitCounterKind::Exp && event.reg.cls == RegClass::VGPR) {
              held_lanes |= event.lanes;
            }
          }
          EXPECT_EQ(held_lanes, accepted ? test.exec : 0u);
          if (wait) {
            runner.cu->step();
          }
          if (wf.pc != pc) {
            ADD_FAILURE() << "Export did not retire before the EXEC write";
            continue;
          }
          runner.cu->step();
          EXPECT_EQ(runner.cu->memory_wait_diagnostic_count() != 0, issued != 0 && !wait);
          EXPECT_EQ(wf.exec(), 3u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xExpcntOrdersExportsOfTheSameType) {
  struct Export {
    uint8_t target, source;
    bool done;
  };
  struct Case {
    std::vector<Export> exports;
    uint8_t overwrite, sufficient_wait;
  };
  const Case cases[]{
      {{{12, 2, false}, {16, 3, true}}, 2, 1}, // POS0 is older than POS4.
      {{{12, 2, false}, {16, 3, true}}, 3, 0},
      {{{0, 2, false}, {7, 3, true}}, 2, 1},   // MRT0 and MRT7 share one FIFO.
      {{{21, 2, false}, {22, 3, true}}, 2, 1}, // Dual-source blend exports both write MRTs.
      {{{8, 2, false}, {0, 3, true}}, 2, 0},   // Z and MRT can complete in either order.
      {{{12, 2, true}, {20, 3, true}}, 2, 0},  // POS and primitive data can also reorder.
      {{{12, 2, false}, {20, 3, true}, {16, 4, true}}, 2, 1},
      {{{12, 2, false}, {20, 3, true}, {16, 4, true}}, 3, 0},
      // The newer POS0 hold on v2 must not supersede a primitive's hold on v2:
      // expcnt(1) proves POS0 complete but the primitive can still be pending.
      {{{20, 2, true}, {12, 2, false}, {16, 4, true}}, 2, 0},
  };
  const auto encode = [](const Export &exp) {
    return rdna3_5::build_exp({.en = 1, .tgt = exp.target, .done = exp.done, .vsrc0 = exp.source});
  };
  for (const auto &test : cases) {
    for (uint8_t wait : {0u, 1u, 2u}) {
      SCOPED_TRACE(testing::Message() << "first=" << +test.exports.front().target
                                      << " last=" << +test.exports.back().target
                                      << " dst=" << +test.overwrite << " expcnt=" << +wait);
      Gfx115xSourceWaitProgram runner;
      ASSERT_NO_FATAL_FAILURE(runner.initialize(10, 3, false, encode(test.exports.front())));
      uint64_t pc = runner.consumer_pc + 8;
      for (size_t i = 1; i < test.exports.size(); ++i) {
        const auto words = encode(test.exports[i]);
        runner.memory.write32(pc, words[0]);
        runner.memory.write32(pc + 4, words[1]);
        pc += 8;
      }
      runner.memory.write32(
          pc, rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp,
                                  {.simm16 = static_cast<uint16_t>(0xfff0u | wait)})[0]);
      runner.memory.write32(pc + 4, rdna3_5::build_vop1(rdna3_5::kVMovB32Vop1,
                                                        {.src0 = 129, .vdst = test.overwrite})[0]);
      ASSERT_NO_FATAL_FAILURE(runner.issue_load(1));
      for (size_t i = 0; i < test.exports.size() + 1; ++i) {
        runner.cu->step();
      }
      ASSERT_EQ(runner.wf->pc, pc + 4);
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), 0u);
      runner.cu->step();
      // Independent live source holds can report separately on the same overwrite.
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count() != 0, wait > test.sufficient_wait);
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx115xAtomicUsesPendingVgprZeroForUnallocatedCompare) {
  // In a 32-VGPR wave, v[31:32] supplies its comparison through v0.
  // Returning TFE also needs v32 for the result, which nullifies that transaction.
  struct Case {
    uint8_t first, comparison;
    bool glc, tfe, suppressed;
  };
  for (const Case test : {Case{30, 31, true, false, false}, Case{31, 0, true, false, false},
                          Case{31, 0, true, true, true}, Case{31, 0, false, true, false}}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << "vdata=" << +test.first << " glc=" << test.glc
                                      << " tfe=" << test.tfe << " waited=" << waited);
      const auto atomic =
          rdna3_5::build_mimg(rdna3_5::kImageAtomicCmpswapMimg, {.dim = 1,
                                                                 .unorm = 1,
                                                                 .dmask = 3,
                                                                 .glc = test.glc,
                                                                 .vaddr = 2,
                                                                 .vdata = test.first,
                                                                 .tfe = test.tfe});
      Gfx115xSourceWaitProgram runner;
      ASSERT_NO_FATAL_FAILURE(runner.initialize(test.comparison, 1, waited, atomic));
      constexpr uint64_t texel = 0x8000;
      const auto sb = runner.wf->sgpr_alloc().base, vb = runner.wf->vgpr_alloc().base;
      runner.cu->write_sgpr(sb, texel >> 8);
      runner.cu->write_sgpr(sb + 1, 20u << 20);                   // 32_UINT, 1x1 texel
      runner.cu->write_sgpr(sb + 3, (9u << 28) | (1u << 9) | 4u); // 2D, X001
      runner.cu->write_sgpr(sb + 4, 63); // 64 R32 texels give a 256-byte row.
      runner.memory.write32(texel, 107);
      runner.cu->write_vgpr(vb + test.first, 0, 7);
      ASSERT_NO_FATAL_FAILURE(runner.issue_load(1));
      ASSERT_EQ(runner.cu->read_vgpr(vb + test.comparison, 0), 107u);
      runner.cu->step();
      EXPECT_EQ(runner.wf->pc, runner.consumer_pc + 8);
      EXPECT_EQ(runner.cu->memory_wait_diagnostic_count(), !test.suppressed && !waited ? 1u : 0u);
      EXPECT_EQ(runner.memory.read32(texel), test.suppressed ? 107u : 7u);
      EXPECT_EQ(runner.cu->read_vgpr(vb + test.first, 0), test.glc && !test.suppressed ? 107u : 7u);
    }
  }
}

TEST(MemoryWaitExecutionTest, LdsStackTracksOnePointerWordAlongsideTwoPoppedNodes) {
  GpuMemory memory("stack_wait_memory");
  L2Cache l2("stack_wait_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "stack_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  auto decoder = Decoder::create(config.arch);
  for (uint8_t pointer : {16, 31}) {
    const auto words =
        rdna4::build_vds(rdna4::kDsBvhStackPush8Pop2RtnB64Vds,
                         {.offset0 = 16, .addr = pointer, .data0 = 0, .data1 = 4, .vdst = 12});
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &inst = *decoded.value();
    inst.execute(inst, wf);
    ASSERT_NE(inst.data(), nullptr);
    for (uint16_t reg : {12, 13, 14, 16, 17, 31, 32}) {
      for (bool waited : {false, true}) {
        auto &state = wf->ensure_memory_wait_scoreboard();
        state.clear();
        cu->track_memory_wait(inst, *wf);
        unsigned reports = 0;
        state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        if (waited) {
          state.wait(WaitCounterKind::Ds, 0);
        }
        state.access({RegClass::VGPR, reg, 1}, 1, 0xf, false);
        EXPECT_EQ(reports, !waited && (reg == 12 || reg == 13 || reg == pointer) ? 1u : 0u)
            << "pointer=" << unsigned(pointer) << " register=" << reg;
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ZeroExecTransposeResultsRequireDsWait) {
  GpuMemory memory("transpose_wait_memory");
  L2Cache l2("transpose_wait_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "transpose_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0);
  auto decoder = Decoder::create(config.arch);
  for (auto opcode : {cdna5::kDsLoadTr4B64Vds, cdna5::kDsLoadTr6B96Vds, cdna5::kDsLoadTr16B128Vds,
                      cdna5::kDsLoadTr8B64Vds}) {
    for (bool waited : {false, true}) {
      for (bool write : {false, true}) {
        SCOPED_TRACE(opcode);
        SCOPED_TRACE(waited);
        SCOPED_TRACE(write);
        wf->ensure_memory_wait_scoreboard().clear();
        const auto before = cu->memory_wait_diagnostic_count();
        const auto words = cdna5::build_vds(opcode, {.addr = 0, .vdst = 2});
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        auto &inst = *decoded.value();
        auto &precheck = wf->ensure_memory_wait_scoreboard();
        unsigned reports = 0;
        precheck.bind(0x200, &reports,
                      [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        precheck.add({precheck.issue(WaitCounterKind::Load),
                      0x100,
                      uint64_t{1} << 7,
                      {RegClass::VGPR, 2, 1},
                      WaitCounterKind::Load,
                      0xf});
        precheck.check_instruction(inst, *wf);
        EXPECT_EQ(reports, 1u);
        precheck.clear();
        inst.execute(inst, wf);
        ASSERT_NE(inst.data(), nullptr);
        ASSERT_NE(inst.data_as<VectorMemState>()->exec_mask, 0u);
        cu->track_memory_wait(inst, *wf);
        auto &state = *wf->memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
        if (waited) {
          state.wait(WaitCounterKind::Ds, 0);
        }
        state.access({RegClass::VGPR, 2, 1}, 1, 0xf, write);
        EXPECT_EQ(cu->memory_wait_diagnostic_count() - before, waited ? 0u : 1u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, InlineDsResultAndCounterOnlyNopUseOrderedQueue) {
  for (unsigned threshold : {0u, 1u, 2u}) {
    SCOPED_TRACE(threshold);
    std::vector<uint32_t> code;
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 129, .vdst = 1}));
    append_instruction(code, cdna5::build_vds(cdna5::kDsSwizzleB32Vds, {.addr = 1, .vdst = 2}));
    append_instruction(code, cdna5::build_vds(cdna5::kDsNopVds));
    append_instruction(code, cdna5::build_sopp(cdna5::kSWaitDscntSopp,
                                               {.simm16 = static_cast<uint16_t>(threshold)}));
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 3}));
    append_instruction(code, S_ENDPGM_GFX12);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32);
    step_until_halted(*sim.engine, *sim.cu());
    ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
    EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(3, 0), 1u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), threshold == 2 ? 1u : 0u);
  }
}

TEST(MemoryWaitExecutionTest, CounterAdmissionPrecedesTheIncomingInstructionsRegisterReads) {
  for (unsigned younger : {61u, 62u}) {
    std::vector<uint32_t> code;
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 129, .vdst = 1}));
    append_instruction(code, cdna5::build_vds(cdna5::kDsSwizzleB32Vds, {.addr = 1, .vdst = 2}));
    for (unsigned i = 0; i < younger; ++i) {
      append_instruction(code, cdna5::build_vds(cdna5::kDsNopVds));
    }
    append_instruction(code, cdna5::build_vds(cdna5::kDsSwizzleB32Vds, {.addr = 2, .vdst = 3}));
    append_instruction(code, S_ENDPGM_GFX12);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32);
    step_until_halted(*sim.engine, *sim.cu());
    ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
    EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(3, 0), 1u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), younger == 61 ? 1u : 0u);
  }
}

TEST(MemoryWaitExecutionTest, ReturnMessageResultsRequireZeroWait) {
  for (unsigned threshold : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(threshold);
    std::vector<uint32_t> code;
    append_instruction(code,
                       cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1, {.ssrc0 = 0x80, .sdst = 4}));
    append_instruction(code,
                       cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1, {.ssrc0 = 0x80, .sdst = 5}));
    append_instruction(code, cdna5::build_sopp(cdna5::kSWaitKmcntSopp,
                                               {.simm16 = static_cast<uint16_t>(threshold)}));
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 6}));
    append_instruction(code, S_ENDPGM_GFX12);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32);
    step_until_halted(*sim.engine, *sim.cu());
    // Each message has send and return units, but neither a younger send nor a
    // younger return proves that the first message's result has completed.
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), threshold != 0 ? 1u : 0u);
  }
}

TEST(MemoryWaitExecutionTest, MessageResultsCheckM0AndOnlyConsumedExecWords) {
  for (uint8_t destination : {125, 126, 127}) {
    // Explicit read/write, implicit EXEC use, unrelated scalar operation, and
    // full-pair scalar use. The producer returns zero, so implicit reads must
    // still observe pending EXEC_LO even though eager execution deactivates it.
    for (unsigned consumer : {0u, 1u, 2u, 3u, 4u, 5u, 6u}) {
      for (unsigned wait : {0u, 1u, 2u}) {
        SCOPED_TRACE(destination);
        SCOPED_TRACE(consumer);
        SCOPED_TRACE(wait);
        std::vector<uint32_t> code;
        append_instruction(code, cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1,
                                                   {.ssrc0 = 0x80, .sdst = destination}));
        if (wait) {
          append_instruction(
              code, cdna5::build_sopp(wait == 1 ? cdna5::kSWaitKmcntSopp : cdna5::kSWaitDscntSopp,
                                      {.simm16 = 0}));
        }
        if (consumer == 0) {
          append_instruction(
              code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = destination, .sdst = 4}));
        } else if (consumer == 1) {
          append_instruction(
              code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = destination}));
        } else if (consumer == 2) {
          append_instruction(code, cdna5::build_sopp(cdna5::kSCbranchExeczSopp, {.simm16 = 0}));
        } else if (consumer == 3) {
          append_instruction(code, cdna5::build_sopp(cdna5::kSNopSopp, {.simm16 = 0}));
        } else if (consumer == 4) {
          append_instruction(
              code, cdna5::build_sop1(cdna5::kSAndSaveExecB64Sop1, {.ssrc0 = 193, .sdst = 4}));
        } else if (consumer == 5) {
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 126}));
        } else {
          append_instruction(code,
                             cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 2}));
        }
        append_instruction(code, S_ENDPGM_GFX12);
        Gfx1250Sim sim;
        ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
        auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32);
        test::AqlQueue queue(sim.memory, sim.cp());
        queue.dispatch(kernel, 32, 32);
        step_until_halted(*sim.engine, *sim.cu());
        const bool dependent = consumer <= 1 ||
                               ((consumer == 2 || consumer >= 5) && destination == 126) ||
                               (consumer == 4 && destination >= 126);
        EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), wait != 1 && dependent ? 1u : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, CounterOnlyCacheOperationSharesLoadCompletionOrder) {
  using namespace rocjitsu::amdhsa;
  for (bool zero_exec : {false, true}) {
    for (unsigned threshold : {0u, 1u, 2u}) {
      SCOPED_TRACE(zero_exec);
      SCOPED_TRACE(threshold);
      std::vector<uint32_t> code;
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
      append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                    {.saddr = 0, .vdst = 2, .vaddr = 0}));
      if (zero_exec) {
        append_instruction(code,
                           cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 128, .sdst = 126}));
      }
      append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalInvVglobal));
      if (zero_exec) {
        append_instruction(code,
                           cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 193, .sdst = 126}));
      }
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp,
                                                 {.simm16 = static_cast<uint16_t>(threshold)}));
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 3}));
      append_instruction(code, S_ENDPGM_GFX12);
      uint32_t properties = 0;
      RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
      Gfx1250Sim sim;
      ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
      write_global_u32(*sim.memory, 0x400000, 0x12345678);
      auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                     false, properties, 16);
      test::AqlQueue queue(sim.memory, sim.cp());
      queue.dispatch(kernel, 32, 32, 0x400000);
      step_until_halted(*sim.engine, *sim.cu());
      ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
      EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(3, 0), 0x12345678u);
      // Invalidation takes an ordered LOADcnt slot even with zero EXEC.
      EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), threshold > 1 ? 1u : 0u);
    }
  }
}

TEST(MemoryWaitExecutionTest, BufferTypeMismatchRetainsLoadcntWithoutWritingData) {
  using namespace rocjitsu::amdhsa;
  const util::FailureOr<uint32_t> maximum =
      WaitCounterPolicy::maximum_dependency_wait(rocjitsu::IsaFamily::Cdna5, WaitCounterKind::Load);
  ASSERT_TRUE(maximum.succeeded());
  const unsigned capacity = maximum.value() + 1;
  // Exercise admission at capacity, occupancy before a later admission, and
  // occupancy used by a partial wait. A wait allowing both loads keeps the
  // first result pending, even when the second load produces no data.
  for (std::string_view scenario :
       {"admission", "retention", "partial wait", "insufficient wait"}) {
    for (uint32_t type : {0u, 2u}) {
      for (bool zero_exec : {false, true}) {
        for (bool xcnt : {false, true}) {
          SCOPED_TRACE(std::format("scenario={} type={} zero_exec={} xcnt={}", scenario, type,
                                   zero_exec, xcnt));
          std::vector<uint32_t> code;
          constexpr uint32_t sentinel = 0xfeedabcd;
          append_instruction(code,
                             cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 255, .vdst = 64}));
          code.push_back(sentinel);
          append_instruction(code,
                             cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 100}));
          append_instruction(code, cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 0, .sdst = 8}));
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 192, .sdst = 10}));
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 255, .sdst = 11}));
          code.push_back(type << 30);
          auto load = [&](uint8_t dest) {
            append_instruction(code,
                               cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                    {.saddr = 0, .vdst = dest, .vaddr = 100}));
          };
          const unsigned initial_loads = scenario == "admission"   ? capacity
                                         : scenario == "retention" ? capacity - 1
                                                                   : 1;
          for (unsigned i = 0; i < initial_loads; ++i) {
            load(i);
          }
          if (zero_exec) {
            append_instruction(code,
                               cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 128, .sdst = 126}));
          }
          append_instruction(
              code, cdna5::build_vbuffer(cdna5::kBufferLoadB32Vbuffer,
                                         {.soffset = kModernNullSelector, .vdata = 64, .rsrc = 8}));
          if (zero_exec) {
            append_instruction(code,
                               cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 193, .sdst = 126}));
          }
          if (type != 0 || zero_exec) {
            append_instruction(code,
                               cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 320, .vdst = 67}));
          }
          if (scenario == "retention") {
            load(65);
          } else if (scenario == "partial wait") {
            append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 1}));
          } else if (scenario == "insufficient wait") {
            append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 2}));
          }
          append_instruction(code,
                             cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 256, .vdst = 66}));
          append_instruction(code, S_ENDPGM_GFX12);
          uint32_t properties = 0;
          RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
          Gfx1250Sim sim;
          // XCNT selects the general issue path; off selects the simple-result path.
          ASSERT_NO_FATAL_FAILURE(
              sim.initialize(memory_wait_test_config("warn", xcnt ? "warn" : "off")));
          write_global_u32(*sim.memory, 0x400000, 0x12345678);
          const uint64_t kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 128, 2,
                                                   false, false, false, properties, 16);
          test::AqlQueue queue(sim.memory, sim.cp());
          queue.dispatch(kernel, 32, 32, 0x400000);
          step_until_halted(*sim.engine, *sim.cu());
          ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
          EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(66, 0), 0x12345678u);
          EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(64, 0),
                    type == 0 && !zero_exec ? 0x12345678u : sentinel);
          if (type != 0 || zero_exec) {
            EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(67, 0), sentinel);
          }
          EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(),
                    scenario == "insufficient wait" ? 1u : 0u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ExecZeroAsyncBarrierDoesNotAdmitOrOccupyAsynccnt) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  constexpr WaitCounterKind counter = WaitCounterKind::Async;
  const util::FailureOr<uint32_t> maximum =
      WaitCounterPolicy::maximum_dependency_wait(arch, counter);
  ASSERT_TRUE(maximum.succeeded());
  const uint32_t capacity = maximum.value() + 1;
  for (uint32_t pending : {1u, capacity}) {
    for (uint64_t exec : {0u, 1u}) {
      SCOPED_TRACE(std::format("pending={} exec={}", pending, exec));
      GpuMemory memory("async_barrier_memory");
      L2Cache l2("async_barrier_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "async_barrier_cu", config, &memory, &l2));
      Wavefront *wave = cu->dispatch_wf(0, 0x100, 128, 32);
      ASSERT_NE(wave, nullptr);
      wave->set_exec(exec);
      std::unique_ptr<Decoder> decoder = Decoder::create(arch);
      const auto words = cdna5::build_vds(cdna5::kDsAtomicAsyncBarrierArriveB64Vds, {});
      util::StringDiagnostic error;
      DecodeResult inst = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(inst.succeeded()) << error.message();
      MemoryWaitScoreboard &state = wave->ensure_memory_wait_scoreboard();
      for (uint32_t index = 0; index < pending; ++index) {
        state.issue(counter);
      }
      // CDNA5 ISA 3.2.2.1 permits skipping this LDS instruction when EXEC and
      // DScnt are zero, even with ASYNCcnt nonzero. Check admission separately
      // from issue so dropping only one of them cannot hide the other's effect.
      state.before(*inst.value(), arch, wave->exec());
      EXPECT_EQ(state.outstanding(counter), exec == 0 ? pending : std::min(pending, capacity - 1));
      cu->track_memory_wait(*inst.value(), *wave);
      EXPECT_EQ(state.outstanding(counter), exec == 0 ? pending : std::min(pending + 1, capacity));
    }
  }
}

TEST(MemoryWaitExecutionTest, StorePositionsContributeToPartialWaitsInTheirOwnFifo) {
  for (auto arch : {IsaFamily::Cdna4, IsaFamily::Rdna4}) {
    GpuMemory memory("store_wait_memory");
    L2Cache l2("store_wait_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "store_wait_cu", config, &memory, &l2));
    auto *wave = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wave, nullptr);
    auto decoder = Decoder::create(arch);
    auto &state = wave->ensure_memory_wait_scoreboard();
    auto check = [&](const auto &load_words, const auto &store_words, WaitCounterKind counter) {
      state.clear();
      auto load = decoder->decode_window(load_words);
      auto store = decoder->decode_window(store_words);
      ASSERT_TRUE(load.succeeded());
      ASSERT_TRUE(store.succeeded());
      wave->set_exec(0);
      cu->track_memory_wait(*store.value(), *wave);
      EXPECT_EQ(state.outstanding(counter), 0u);
      wave->set_exec(1);
      cu->track_memory_wait(*load.value(), *wave);
      cu->track_memory_wait(*store.value(), *wave);
      wave->set_exec(0);
      cu->track_memory_wait(*store.value(), *wave);
      EXPECT_EQ(state.outstanding(counter), counter == WaitCounterKind::Store ? 2u : 3u);
      ASSERT_EQ(state.events().size(), 1u);
      // Only a dedicated store counter leaves the older load pending.
      state.wait(counter, 2);
      EXPECT_EQ(state.empty(), counter != WaitCounterKind::Store);
    };
    if (arch == IsaFamily::Cdna4) {
      check(cdna4::build_ds(cdna4::kDsReadB32Ds), cdna4::build_ds(cdna4::kDsWriteB32Ds),
            WaitCounterKind::Ds);
      check(cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.seg = 2}),
            cdna4::build_mubuf(cdna4::kBufferStoreDwordMubuf), WaitCounterKind::Load);
    } else {
      check(rdna4::build_vds(rdna4::kDsLoadB32Vds), rdna4::build_vds(rdna4::kDsStoreB32Vds),
            WaitCounterKind::Ds);
      check(rdna4::build_vglobal(rdna4::kGlobalLoadB32Vglobal),
            rdna4::build_vglobal(rdna4::kGlobalStoreB32Vglobal), WaitCounterKind::Store);
    }
  }
}

TEST(MemoryWaitExecutionTest, ExecZeroIssueCountsForPartialWaitsAndCapacity) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna4}) {
    for (bool lds : {false, true}) {
      for (std::string_view scenario : {"admission", "retention", "partial wait"}) {
        for (bool issue_masked : {false, true}) {
          SCOPED_TRACE(std::format("arch={} lds={} scenario={} issue_masked={}", unsigned(arch),
                                   lds, scenario, issue_masked));
          GpuMemory memory("exec_zero_memory");
          L2Cache l2("exec_zero_l2");
          ComputeUnitCore::Config config{};
          config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
          config.arch = arch;
          config.num_wf_slots = 1;
          config.sgprs_per_wf = 128;
          config.vgprs_per_wf = 32;
          std::unique_ptr<ComputeUnitCore> cu;
          ASSERT_NO_FATAL_FAILURE(
              rocjitsu::test::initialize_compute_unit(cu, "exec_zero_cu", config, &memory, &l2));
          Wavefront *wave = cu->dispatch_wf(0, 0x100, 128, 32);
          ASSERT_NE(wave, nullptr);
          std::unique_ptr<Decoder> decoder = Decoder::create(arch);
          auto issue = [&](uint8_t dest) {
            std::vector<uint32_t> words;
            if (arch == rocjitsu::IsaFamily::Cdna1) {
              append_instruction(words, lds ? cdna1::build_ds(cdna1::kDsReadB32Ds, {.vdst = dest})
                                            : cdna1::build_flat(cdna1::kFlatLoadDwordFlat,
                                                                {.seg = 2, .vdst = dest}));
            } else if (arch == rocjitsu::IsaFamily::Cdna2) {
              append_instruction(words, lds ? cdna2::build_ds(cdna2::kDsReadB32Ds, {.vdst = dest})
                                            : cdna2::build_flat(cdna2::kFlatLoadDwordFlat,
                                                                {.seg = 2, .vdst = dest}));
            } else if (arch == rocjitsu::IsaFamily::Cdna3) {
              append_instruction(words, lds ? cdna3::build_ds(cdna3::kDsReadB32Ds, {.vdst = dest})
                                            : cdna3::build_flat(cdna3::kFlatLoadDwordFlat,
                                                                {.seg = 2, .vdst = dest}));
            } else if (arch == rocjitsu::IsaFamily::Cdna4) {
              append_instruction(words, lds ? cdna4::build_ds(cdna4::kDsReadB32Ds, {.vdst = dest})
                                            : cdna4::build_flat(cdna4::kFlatLoadDwordFlat,
                                                                {.seg = 2, .vdst = dest}));
            } else if (arch == rocjitsu::IsaFamily::Rdna3) {
              append_instruction(words, lds ? rdna3::build_ds(rdna3::kDsLoadB32Ds, {.vdst = dest})
                                            : rdna3::build_flat(rdna3::kFlatLoadB32Flat,
                                                                {.seg = 2, .vdst = dest}));
            } else if (arch == rocjitsu::IsaFamily::Cdna5) {
              if (lds) {
                append_instruction(words, cdna5::build_vds(cdna5::kDsLoadB32Vds, {.vdst = dest}));
              } else {
                append_instruction(
                    words, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.vdst = dest}));
              }
            } else {
              if (lds) {
                append_instruction(words, rdna4::build_vds(rdna4::kDsLoadB32Vds, {.vdst = dest}));
              } else {
                append_instruction(
                    words, rdna4::build_vglobal(rdna4::kGlobalLoadB32Vglobal, {.vdst = dest}));
              }
            }
            util::StringDiagnostic error;
            DecodeResult inst = decoder->decode_window(words, 0, error.emitter());
            ASSERT_TRUE(inst.succeeded()) << error.message();
            MemoryWaitScoreboard &state = wave->ensure_memory_wait_scoreboard();
            state.before(*inst.value(), arch, wave->exec());
            cu->track_memory_wait(*inst.value(), *wave);
            wave->pc += words.size() * sizeof(uint32_t);
          };
          const WaitCounterKind counter = lds ? WaitCounterKind::Ds : WaitCounterKind::Load;
          const util::FailureOr<uint32_t> maximum =
              WaitCounterPolicy::maximum_dependency_wait(arch, counter);
          ASSERT_TRUE(maximum.succeeded());
          const unsigned capacity = maximum.value() + 1;
          const unsigned initial_issues = scenario == "admission"   ? capacity
                                          : scenario == "retention" ? capacity - 1
                                                                    : 1;
          wave->set_exec(1);
          ASSERT_NO_FATAL_FAILURE(issue(2));
          for (unsigned i = 1; i < initial_issues; ++i) {
            ASSERT_NO_FATAL_FAILURE(issue(3));
          }
          wave->set_exec(0);
          if (issue_masked) {
            ASSERT_NO_FATAL_FAILURE(issue(4));
          }
          // A full-counter issue can admit without retaining its own slot.
          // The following active issue distinguishes those two behaviors.
          wave->set_exec(1);
          if (scenario == "retention") {
            ASSERT_NO_FATAL_FAILURE(issue(5));
          }
          MemoryWaitScoreboard &state = wave->ensure_memory_wait_scoreboard();
          if (scenario == "partial wait") {
            state.wait(counter, 1);
          }
          unsigned reports = 0;
          state.bind(0x1000, &reports,
                     [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          state.access({RegClass::VGPR, 2, 1}, 1, 0xf, false);
          EXPECT_EQ(reports, issue_masked ? 0u : 1u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ReusedInstructionResolvesCurrentSourceAndDestinationBanks) {
  GpuMemory memory("bank_wait_memory");
  L2Cache l2("bank_wait_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 1024;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "bank_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 1024, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  auto decoder = Decoder::create(config.arch);
  const auto words = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 257, .vdst = 2});
  util::StringDiagnostic error;
  auto decoded = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  auto &state = wf->ensure_memory_wait_scoreboard();
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
    static_cast<decltype(hazards) *>(p)->push_back(hazard);
  });
  // Reuse the same decoded object across masks and bank changes, as the
  // instruction cache does. Full EXEC exercises the cached access plan.
  for (uint64_t exec : {uint64_t{1}, uint64_t{0xffffffff}, uint64_t{1}}) {
    wf->set_exec(exec);
    SCOPED_TRACE(exec);
    for (uint16_t mode : {0u, 0x81u, 0x43u, 0u}) {
      const auto set_words = cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = mode});
      auto set = decoder->decode_window(set_words, 0, error.emitter());
      ASSERT_TRUE(set.succeeded()) << error.message();
      ASSERT_TRUE(cu->execute_instruction(set.value().get(), *wf).succeeded());
      ASSERT_EQ(wf->vgpr_msb_mode(), mode);
      for (bool destination : {false, true}) {
        const unsigned bank = destination ? (mode >> 6) & 3 : mode & 3;
        for (unsigned pending_bank = 0; pending_bank < 4; ++pending_bank) {
          SCOPED_TRACE(mode);
          SCOPED_TRACE(destination);
          SCOPED_TRACE(pending_bank);
          state.clear();
          hazards.clear();
          const uint16_t reg = pending_bank * 256 + (destination ? 2 : 1);
          state.add({state.issue(WaitCounterKind::Load),
                     0x100,
                     1,
                     {RegClass::VGPR, reg, 1},
                     WaitCounterKind::Load,
                     0xf});
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(hazards.size(), pending_bank == bank ? 1u : 0u);
          if (!hazards.empty()) {
            EXPECT_EQ(hazards.front().write, destination);
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ScalarMissingWaitWarnsWithoutChangingTheResult) {
  using namespace rocjitsu::amdhsa;
  for (bool wait : {false, true}) {
    SCOPED_TRACE(wait);
    std::vector<uint32_t> code;
    append_instruction(code, make_s_load_b32_scaled_imm(4, 0, 0));
    if (wait) {
      append_instruction(code, S_WAIT_KMCNT_0_GFX12);
    }
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 5}));
    append_instruction(code, S_ENDPGM_GFX12);
    uint32_t properties = 0;
    RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    write_global_u32(*sim.memory, 0x400000, 0x12345678);
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                   false, properties, 16);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32, 0x400000);
    step_until_halted(*sim.engine, *sim.cu());
    ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
    EXPECT_EQ(sim.snapshot->snapshots().front().sgpr(5), 0x12345678u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), wait ? 0u : 1u);
  }
}

// A wave32 v_dual_cndmask_b32 lane mask is one SGPR: a scalar load pending into
// the SGPR above the selector needs no wait, and one pending into a VCC_HI
// selector does.
TEST(MemoryWaitExecutionTest, Vopd3CndmaskSelectorWaitsOnlyForItsOwnSgpr) {
  using namespace rocjitsu::amdhsa;
  constexpr uint8_t kVccHi = 107;
  struct Case {
    uint8_t loaded;
    uint8_t selector;
    uint32_t diagnostics;
  };
  for (const Case &test_case : {Case{4, 4, 1}, Case{5, 4, 0}, Case{kVccHi, kVccHi, 1}}) {
    SCOPED_TRACE(testing::Message() << "load " << unsigned{test_case.loaded} << ", selector "
                                    << unsigned{test_case.selector});
    std::vector<uint32_t> code;
    append_instruction(code, make_s_load_b32_scaled_imm(test_case.loaded, 0, 0));
    append_instruction(
        code,
        make_vopd3_pair(
            {.op = VopdOp::CndmaskB32,
             .src0 = vopd_src0_vgpr(2),
             .src1 = 3,
             .src2 = test_case.selector,
             .dst = 1},
            {.op = VopdOp::MovB32, .src0 = vopd_src0_vgpr(5), .src1 = 0, .src2 = 0, .dst = 4}));
    append_instruction(code, S_ENDPGM_GFX12);
    uint32_t properties = 0;
    RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                   false, properties, 16);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32, 0x400000);
    step_until_halted(*sim.engine, *sim.cu());
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), test_case.diagnostics);
  }
}

// Counter-class tests need decoded register identities, without an executable
// image implementation or a memory payload. Use the same pre-execution API as
// decoded instructions in the core issuer.
class TestMemoryLoad final : public Instruction {
public:
  TestMemoryLoad(Operation operation, MemoryAddressing addressing,
                 MemoryKind kind = MemoryKind::Load)
      : Instruction("test_memory_load", nullptr) {
    set_amdgpu_operation(operation);
    set_amdgpu_memory(addressing, kind);
    flags_ = VMEM | MEMORY_WAIT_PRODUCER;
  }

  void initialize(uint16_t reg) {
    auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
    const auto words = rdna3::build_flat(
        rdna3::kFlatLoadB32Flat, {.addr = 0, .saddr = 124, .vdst = static_cast<uint8_t>(reg)});
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    backing_ = std::move(decoded.value());
    flags_ |= MEMORY_WAIT_PRODUCER;
    dst_operands_[0] = const_cast<Operand *>(backing_->dst_operand(0));
    num_dst_ = 1;
    src_operands_[0] = const_cast<Operand *>(backing_->src_operand(0));
    num_src_ = 1;
  }
  void amdgpu_register_modifiers(RegisterModifiers &modifiers) const override {
    modifiers.flat_address = src_operand(0);
  }

private:
  std::unique_ptr<Instruction> backing_;
};

void set_test_flat_domains(ComputeUnitCore &cu, Wavefront &wf, uint64_t shared_lanes) {
  constexpr uint64_t shared = uint64_t{2} << 32;
  cu.set_apertures(shared, shared + UINT32_MAX, 0, 0);
  wf.set_apertures(shared, shared + UINT32_MAX, 0, 0, /*override_launch=*/true);
  for (unsigned lane = 0; lane < wf.wf_size(); ++lane) {
    cu.write_vgpr(wf.vgpr_alloc().base, lane, 0);
    cu.write_vgpr(wf.vgpr_alloc().base + 1, lane, shared_lanes & (uint64_t{1} << lane) ? 2 : 8);
  }
}

TEST(MemoryWaitExecutionTest, FlatLanesHaveSeparateDependenciesAndCounterParticipation) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2}) {
    for (uint64_t shared_lanes : {0u, 0b0101u, 0b1111u}) {
      for (auto waited : {WaitCounterKind::Load, WaitCounterKind::Ds}) {
        SCOPED_TRACE(static_cast<unsigned>(waited));
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(shared_lanes);
        GpuMemory memory("flat_memory");
        L2Cache l2("flat_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "flat_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x100, config.sgprs_per_wf, config.vgprs_per_wf);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(0b1111);
        set_test_flat_domains(*cu, *wf, shared_lanes);
        TestMemoryLoad inst(Operation::FLAT_LOAD_B32, MemoryAddressing::Flat);
        ASSERT_NO_FATAL_FAILURE(inst.initialize(2));
        cu->track_memory_wait(inst, *wf);
        auto &state = *wf->memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
        std::vector<MemoryWaitScoreboard::Hazard> hazards;
        state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
          static_cast<decltype(hazards) *>(p)->push_back(hazard);
        });
        const RegisterRef result{RegClass::VGPR, 2, 1};
        const auto pending =
            waited == WaitCounterKind::Load ? WaitCounterKind::Ds : WaitCounterKind::Load;
        const uint64_t ready_lanes =
            waited == WaitCounterKind::Ds ? shared_lanes : 0b1111 & ~shared_lanes;
        const uint64_t pending_lanes = 0b1111 & ~ready_lanes;
        state.wait(waited, 0);
        state.access(result, ready_lanes, 0xf, false);
        EXPECT_TRUE(hazards.empty());
        EXPECT_EQ(state.outstanding(pending), 1u);
        state.access(result, pending_lanes, 0xf, false);
        ASSERT_EQ(hazards.size(), pending_lanes ? 1u : 0u);
        if (pending_lanes) {
          EXPECT_EQ(hazards.front().producer.counter, pending);
          EXPECT_EQ(hazards.front().producer.lanes, pending_lanes);
        }
        state.wait(pending, 0);
        EXPECT_EQ(state.outstanding(pending), 0u);
        EXPECT_TRUE(state.empty());
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DecodedFlatPlansMatchExecutedAddressesBeforeAnyRegisterAccess) {
  class Observer final : public ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("flat_planning_observer") {}
    unsigned reads = 0;
    void onAmdgpuReadVgprLanes(const Wavefront *, uint32_t, uint64_t, uint8_t) override { ++reads; }
    void onAmdgpuReadSgpr(const Wavefront *, uint32_t) override { ++reads; }
  };
  constexpr uint64_t shared = uint64_t{2} << 32;
  constexpr uint64_t private_base = uint64_t{3} << 32;
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("flat_plan_memory");
    L2Cache l2("flat_plan_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 32;
    config.vgprs_per_wf = arch == rocjitsu::IsaFamily::Cdna5 ? 1024 : 256;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "flat_plan_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 32, config.vgprs_per_wf, 32);
    ASSERT_NE(wf, nullptr);
    cu->set_apertures(shared, shared + UINT32_MAX, private_base, private_base + UINT32_MAX);
    wf->set_apertures(shared, shared + UINT32_MAX, private_base, private_base + UINT32_MAX,
                      /*override_launch=*/true);
    wf->set_scratch_base(0x400000);
    wf->set_scratch_lane_size(256);
    const bool cdna5 = arch == rocjitsu::IsaFamily::Cdna5;
    const bool legacy_cdna =
        arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
    const bool null127 =
        legacy_cdna || arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
    wf->set_vgpr_msb_mode(cdna5 ? 0x81 : 0); // src0 bank 1, destination bank 2.
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto observer = std::make_unique<Observer>();
    auto *observed = observer.get();
    group->add(std::move(observer));
    cu->set_plugin_group(group);
    group->onInit();
    auto decoder = Decoder::create(arch);
    for (unsigned scalar_mode : {0u, 1u, 2u, 3u}) {
      for (int offset : {0, 4, -4}) {
        for (uint64_t exec : {uint64_t{0}, uint64_t{1}, uint64_t{0b1010}, uint64_t{0xf}}) {
          SCOPED_TRACE(scalar_mode);
          SCOPED_TRACE(offset);
          SCOPED_TRACE(exec);
          wf->set_exec(exec);
          const uint8_t saddr = scalar_mode == 0   ? (null127 ? 127 : 124)
                                : scalar_mode == 1 ? 0
                                : scalar_mode == 2 ? 96
                                                   : 127;
          // 127 is a second NULL selector on RDNA; CDNA5 rejects it during decode.
          const bool has_scalar = scalar_mode == 1 || scalar_mode == 2;
          ASSERT_TRUE(RegisterAccess(*wf).write_sgpr64(wf->sgpr_alloc().base, shared).succeeded());
          const uint64_t addresses[] = {
              shared + 0x100, shared + (uint64_t{1} << 31) + 0x100, uint64_t{8} << 32,
              cdna5 ? 0x400080 | (uint64_t{3} << 52) : private_base + 0x80};
          for (unsigned lane = 0; lane < std::size(addresses); ++lane) {
            const uint64_t value = addresses[lane] - (has_scalar && !legacy_cdna ? shared : 0);
            const unsigned base = wf->vgpr_alloc().base + (cdna5 ? 256 : 0);
            cu->write_vgpr(base, lane, static_cast<uint32_t>(value));
            cu->write_vgpr(base + 1, lane, value >> 32);
          }
          std::vector<uint32_t> words;
          if (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) {
            append_instruction(words,
                               cdna3::build_flat(cdna3::kFlatLoadDwordFlat,
                                                 {.offset = static_cast<uint16_t>(offset & 0xfff),
                                                  .addr = 0,
                                                  .saddr = saddr,
                                                  .vdst = 2}));
          } else if (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) {
            append_instruction(words,
                               rdna1::build_flat(rdna1::kFlatLoadDwordFlat,
                                                 {.offset = static_cast<uint16_t>(offset & 0xfff),
                                                  .addr = 0,
                                                  .saddr = saddr,
                                                  .vdst = 2}));
          } else if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
            append_instruction(words,
                               rdna3::build_flat(rdna3::kFlatLoadB32Flat,
                                                 {.offset = static_cast<uint16_t>(offset & 0x1fff),
                                                  .addr = 0,
                                                  .saddr = saddr,
                                                  .vdst = 2}));
          } else if (arch == rocjitsu::IsaFamily::Rdna4) {
            append_instruction(
                words, rdna4::build_vflat(rdna4::kFlatLoadB32Vflat,
                                          {.saddr = saddr,
                                           .vdst = 2,
                                           .vaddr = 0,
                                           .ioffset = static_cast<uint32_t>(offset) & 0xffffff}));
          } else {
            append_instruction(
                words, cdna5::build_vflat(cdna5::kFlatLoadB32Vflat,
                                          {.saddr = saddr,
                                           .vdst = 2,
                                           .vaddr = 0,
                                           .ioffset = static_cast<uint32_t>(offset) & 0xffffff}));
          }
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          if (cdna5 && scalar_mode == 3) {
            EXPECT_FALSE(decoded.succeeded()) << "CDNA5 does not accept the RDNA NULL alias";
            continue;
          }
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          auto &inst = *decoded.value();
          ASSERT_TRUE(inst.is_memory_wait_producer());
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          observed->reads = 0;
          const auto planned =
              MemoryWaitScoreboard::flat_lanes(inst, *wf, shared, shared + UINT32_MAX);
          state.check_instruction(inst, *wf);
          cu->track_memory_wait(inst, *wf);
          EXPECT_EQ(observed->reads, 0u);
          const bool skips_idle = rocjitsu::arch_is_cdna_4_or_lower(arch) ||
                                  arch == rocjitsu::IsaFamily::Rdna3 ||
                                  arch == rocjitsu::IsaFamily::Rdna3_5;
          const unsigned slots = !skips_idle || exec != 0 ? 1u : 0u;
          EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), slots);
          EXPECT_EQ(state.outstanding(WaitCounterKind::Load), slots);
          inst.execute(inst, wf);
          ASSERT_NE(inst.data(), nullptr);
          const auto &data = *inst.data_as<VectorMemState>();
          EXPECT_EQ(planned.requests, data.lane_mask);
          ASSERT_EQ(data.lane_mask & ~exec, 0u);
          uint64_t shared_lanes = 0;
          for (unsigned lane = 0; lane < std::size(addresses); ++lane) {
            const uint64_t bit = uint64_t{1} << lane;
            uint64_t aperture_pointer = data.per_lane_addr[lane];
            if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
                arch == rocjitsu::IsaFamily::Rdna4) {
              // These apertures test the input pointer. With SADDR, VADDR is a single DWORD.
              aperture_pointer = has_scalar
                                     ? shared + static_cast<uint32_t>(addresses[lane] - shared)
                                     : addresses[lane];
            }
            if ((data.lane_mask & bit) &&
                !(data.scratch_swizzle && (data.scratch_lane_mask & bit)) &&
                aperture_pointer >= shared && aperture_pointer <= shared + UINT32_MAX) {
              shared_lanes |= bit;
            }
          }
          EXPECT_EQ(planned.shared, shared_lanes);
          std::vector<MemoryWaitScoreboard::Hazard> hazards;
          state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
            static_cast<decltype(hazards) *>(p)->push_back(hazard);
          });
          const RegisterRef destination{RegClass::VGPR, static_cast<uint16_t>(cdna5 ? 514 : 2), 1};
          state.wait(WaitCounterKind::Ds, 0);
          state.access(destination, shared_lanes, 0xf, false);
          EXPECT_TRUE(hazards.empty());
          state.access(destination, planned.requests & ~shared_lanes, 0xf, false);
          EXPECT_EQ(hazards.size(), (planned.requests & ~shared_lanes) ? 1u : 0u);
        }
      }
    }
    group->onShutdown();
  }
}

TEST(MemoryWaitExecutionTest, FlatLdsWaitUsesTheWavesAperture) {
  constexpr uint64_t kSharedBase = 0x10000000;
  for (uint64_t cu_base : {uint64_t{0}, uint64_t{0x20000000}}) {
    SCOPED_TRACE(cu_base);
    GpuMemory memory("wave_aperture_wait_memory");
    L2Cache l2("wave_aperture_wait_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    auto cu = ComputeUnitCore::create("wave_aperture_wait_cu", config, &memory, &l2);
    cu->set_apertures(cu_base, cu_base ? cu_base + 0xffff : 0, 0, 0);
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_apertures(kSharedBase, kSharedBase + 0xffff, 0, 0, /*override_launch=*/true);
    wf->set_exec(1);
    cu->write_vgpr(wf->vgpr_alloc().base, 0, kSharedBase + 4);
    cu->write_vgpr(wf->vgpr_alloc().base + 1, 0, 0);

    auto decoder = Decoder::create(config.arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(
        cdna5::build_vflat(cdna5::kFlatLoadB32Vflat,
                           {.saddr = kModernNullSelector, .vdst = 8, .vaddr = 0}),
        0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &state = wf->ensure_memory_wait_scoreboard();
    cu->track_memory_wait(*decoded.value(), *wf);
    // CDNA5 issues both counters even when the wave routes every lane to LDS.
    EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
    EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
      static_cast<decltype(hazards) *>(p)->push_back(hazard);
    });
    state.wait(WaitCounterKind::Load, 0);
    state.access({RegClass::VGPR, 8, 1}, 1, 0xf, true);
    ASSERT_EQ(hazards.size(), 1u);
    EXPECT_EQ(hazards.front().producer.counter, WaitCounterKind::Ds);
    hazards.clear();
    state.wait(WaitCounterKind::Ds, 0);
    state.access({RegClass::VGPR, 8, 1}, 1, 0xf, true);
    EXPECT_TRUE(hazards.empty());
  }
}

struct MemoryWaitOrderingTest : ::testing::Test {
  GpuMemory memory;
  L2Cache l2;
  std::unique_ptr<ComputeUnitCore> cu;
  Wavefront *wf = nullptr;

  MemoryWaitOrderingTest() : memory("memory_wait_ordering_memory"), l2("memory_wait_ordering_l2") {}

  void check_gfx12_scalar_registers();
  void check_implicit_scalar_source(const Instruction &consumer);

  void setup(rocjitsu::IsaFamily arch, bool replay = false, uint32_t allocated_vgprs = 32,
             uint32_t allocated_sgprs = 128,
             ArithmeticSemantics semantics = ArithmeticSemantics::Loose) {
    ComputeUnitCore::Config config{};
    config.arithmetic.semantics = semantics;
    config.arch = arch;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.xcnt_diagnostics = replay ? MemoryWaitDiagnostics::Warn : MemoryWaitDiagnostics::Off;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = std::max(32u, allocated_vgprs);
    config.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu, "memory_wait_ordering_cu",
                                                                    config, &memory, &l2));
    wf = cu->dispatch_wf(0, 0x100, allocated_sgprs, allocated_vgprs);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0b1111);
    wf->set_m0(0);
  }
  void track(Instruction &inst) {
    auto &state = wf->ensure_memory_wait_scoreboard();
    state.before(inst, cu->arch());
    state.check_instruction(inst, *wf);
    if (inst.is_memory_wait_producer()) {
      cu->track_memory_wait(inst, *wf);
    }
    wf->pc += 8;
  }
  template <size_t N> void track(const std::array<uint32_t, N> &words) {
    util::StringDiagnostic error;
    auto decoded = Decoder::create(cu->arch())->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    track(*decoded.value());
  }
  void lds_load(uint8_t vdst = 2) {
    switch (cu->arch()) {
    case rocjitsu::IsaFamily::Cdna1:
      return track(cdna1::build_ds(cdna1::kDsReadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna2:
      return track(cdna2::build_ds(cdna2::kDsReadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna3:
      return track(cdna3::build_ds(cdna3::kDsReadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna4:
      return track(cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna1:
      return track(rdna1::build_ds(rdna1::kDsReadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna2:
      return track(rdna2::build_ds(rdna2::kDsReadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna3:
      return track(rdna3::build_ds(rdna3::kDsLoadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna3_5:
      return track(rdna3_5::build_ds(rdna3_5::kDsLoadB32Ds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna4:
      return track(rdna4::build_vds(rdna4::kDsLoadB32Vds, {.addr = 0, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna5:
      return track(cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 0, .vdst = vdst}));
    default:
      FAIL() << "unsupported test architecture";
    }
  }
  void direct_load(bool parameter) {
    switch (cu->arch()) {
    case rocjitsu::IsaFamily::Rdna3:
      return track(rdna3::build_ldsdir(
          parameter ? rdna3::kLdsParamLoadLdsdir : rdna3::kLdsDirectLoadLdsdir, {.vdst = 2}));
    case rocjitsu::IsaFamily::Rdna3_5:
      return track(rdna3_5::build_ldsdir(
          parameter ? rdna3_5::kLdsParamLoadLdsdir : rdna3_5::kLdsDirectLoadLdsdir, {.vdst = 2}));
    case rocjitsu::IsaFamily::Rdna4:
      return track(rdna4::build_vdsdir(
          parameter ? rdna4::kDsParamLoadVdsdir : rdna4::kDsDirectLoadVdsdir, {.vdst = 2}));
    default:
      FAIL() << "unsupported direct LDS architecture";
    }
  }
  void flat_load_high() {
    switch (cu->arch()) {
    case rocjitsu::IsaFamily::Rdna3:
      return track(
          rdna3::build_flat(rdna3::kFlatLoadD16HiB16Flat, {.addr = 0, .saddr = 124, .vdst = 2}));
    case rocjitsu::IsaFamily::Rdna3_5:
      return track(rdna3_5::build_flat(rdna3_5::kFlatLoadD16HiB16Flat,
                                       {.addr = 0, .saddr = 124, .vdst = 2}));
    case rocjitsu::IsaFamily::Rdna4:
      return track(
          rdna4::build_vflat(rdna4::kFlatLoadD16HiB16Vflat, {.saddr = 124, .vdst = 2, .vaddr = 0}));
    case rocjitsu::IsaFamily::Cdna5:
      return track(
          cdna5::build_vflat(cdna5::kFlatLoadD16HiB16Vflat, {.saddr = 124, .vdst = 2, .vaddr = 0}));
    default:
      FAIL() << "unsupported partial FLAT architecture";
    }
  }
  void flat_source_alias(bool atomic) {
    const uint8_t address = atomic ? 0 : 2;
    const uint8_t data = atomic ? 2 : 0;
    const uint8_t th = atomic ? GFX12_TH_ATOMIC_RETURN : 0;
    switch (cu->arch()) {
    case rocjitsu::IsaFamily::Rdna3:
      return track(
          rdna3::build_flat(atomic ? rdna3::kFlatAtomicAddU32Flat : rdna3::kFlatLoadB32Flat,
                            {.glc = static_cast<uint8_t>(atomic),
                             .addr = address,
                             .data = data,
                             .saddr = 124,
                             .vdst = 2}));
    case rocjitsu::IsaFamily::Rdna3_5:
      return track(
          rdna3_5::build_flat(atomic ? rdna3_5::kFlatAtomicAddU32Flat : rdna3_5::kFlatLoadB32Flat,
                              {.glc = static_cast<uint8_t>(atomic),
                               .addr = address,
                               .data = data,
                               .saddr = 124,
                               .vdst = 2}));
    case rocjitsu::IsaFamily::Rdna4:
      return track(
          rdna4::build_vflat(atomic ? rdna4::kFlatAtomicAddU32Vflat : rdna4::kFlatLoadB32Vflat,
                             {.saddr = 124, .vdst = 2, .th = th, .vsrc = data, .vaddr = address}));
    case rocjitsu::IsaFamily::Cdna5:
      return track(
          cdna5::build_vflat(atomic ? cdna5::kFlatAtomicAddU32Vflat : cdna5::kFlatLoadB32Vflat,
                             {.saddr = 124, .vdst = 2, .th = th, .vsrc = data, .vaddr = address}));
    default:
      FAIL() << "unsupported FLAT alias architecture";
    }
  }
  void flat_load(uint8_t vdst = 2) {
    switch (cu->arch()) {
    case rocjitsu::IsaFamily::Cdna1:
      return track(
          cdna1::build_flat(cdna1::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna2:
      return track(
          cdna2::build_flat(cdna2::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna3:
      return track(
          cdna3::build_flat(cdna3::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = vdst}));
    case rocjitsu::IsaFamily::Cdna4:
      return track(
          cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna1:
      return track(
          rdna1::build_flat(rdna1::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna2:
      return track(
          rdna2::build_flat(rdna2::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna3:
      return track(
          rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.addr = 0, .saddr = 124, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna3_5:
      return track(
          rdna3_5::build_flat(rdna3_5::kFlatLoadB32Flat, {.addr = 0, .saddr = 124, .vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna4:
      return track(
          rdna4::build_vflat(rdna4::kFlatLoadB32Vflat, {.saddr = 124, .vdst = vdst, .vaddr = 0}));
    case rocjitsu::IsaFamily::Cdna5:
      return track(
          cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = vdst, .vaddr = 0}));
    default:
      FAIL() << "unsupported test architecture";
    }
  }
};

TEST_F(MemoryWaitOrderingTest, ConditionalMoveIgnoresItsBoundPreservationOperand) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  const auto decoder = Decoder::create(cu->arch());
  auto conditional =
      decoder->decode_window(cdna5::build_sop1(cdna5::kSCmovB32Sop1, {.ssrc0 = 2, .sdst = 8}));
  auto next =
      decoder->decode_window(cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 12, .sdst = 8}));
  ASSERT_TRUE(conditional.succeeded() && next.succeeded());
  auto &inst = *conditional.value();
  ASSERT_EQ(inst.src_operand(0), inst.dst_operand(0));
  const auto base = wf->sgpr_alloc().base;
  cu->write_sgpr(base + 2, 17);
  cu->write_sgpr(base + 12, 42);
  wf->write_scc(true);

  auto &state = wf->ensure_memory_wait_scoreboard();
  constexpr auto km = WaitCounterKind::Km;
  state.add({state.issue(km, true), 0x100, 1, {RegClass::SGPR, 12, 1}, km, 0xf});
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  {
    // Liveness lists the destination as a source. Execution reads s2 only.
    ScopedOperandDelegate binding(*const_cast<Operand *>(inst.src_operand(0)),
                                  const_cast<Operand *>(next.value()->src_operand(0)));
    state.check_instruction(inst, *wf);
    ASSERT_TRUE(cu->execute_instruction(&inst, *wf).succeeded());
    EXPECT_EQ(cu->read_sgpr(base + 8), 17u);
    EXPECT_EQ(reports, 0u);
  }
  state.check_instruction(*next.value(), *wf);
  EXPECT_EQ(reports, 1u);
}

TEST_F(MemoryWaitOrderingTest, D16BufferDescriptorAndExecMaskControlResultAndCounter) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  const auto words = cdna5::build_vbuffer(cdna5::kBufferLoadD16HiB16Vbuffer,
                                          {.soffset = kModernNullSelector, .vdata = 8, .rsrc = 4});
  auto decoded = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  auto &load = *decoded.value();
  ASSERT_TRUE(load.has_builtin_operands(cu->arch()));
  ASSERT_TRUE(load.dst_operand(0)->decoded_whole_vgpr());
  auto &state = wf->ensure_memory_wait_scoreboard();
  wf->set_exec(0);
  track(load);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 0u);

  wf->set_exec(0b0101);
  cu->write_sgpr(wf->sgpr_alloc().base + 7, 0);
  track(load);
  ASSERT_EQ(state.events().size(), 1u);
  EXPECT_EQ(state.events().front().lanes, 0b0101u);
  EXPECT_EQ(state.events().front().bytes, 0xf);

  // A non-buffer descriptor consumes a FIFO position without writing any lanes.
  cu->write_sgpr(wf->sgpr_alloc().base + 7, 1u << 30);
  track(load);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 2u);
  state.wait(WaitCounterKind::Load, 1);
  EXPECT_TRUE(state.empty());
}

TEST_F(MemoryWaitOrderingTest, D16BufferLoadRespectsCustomCounterObligations) {
  struct Load : cdna5::BufferLoadD16B16Vbuffer {
    Load(const uint32_t *words, WaitCounterType type, bool count_empty)
        : BufferLoadD16B16Vbuffer(words) {
      set_memory_issue_info({{type, MemoryCompletionClass::VMEM, 2}}, true, count_empty);
    }
  };
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  const auto words = cdna5::build_vbuffer(cdna5::kBufferLoadD16B16Vbuffer,
                                          {.soffset = kModernNullSelector, .vdata = 8, .rsrc = 4});
  auto &state = wf->ensure_memory_wait_scoreboard();
  // A model-only binding cannot resolve the VGPR for a memory write.
  IsaDecoder<cdna5::Isa, IsaFamily::Cdna5> model;
  auto model_only = model.decode_window(words);
  ASSERT_TRUE(model_only.succeeded());
  ASSERT_FALSE(model_only.value()->has_builtin_operands(cu->arch()));
  cu->write_sgpr(wf->sgpr_alloc().base + 7, 0);
  track(*model_only.value());
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
  EXPECT_TRUE(state.empty());

  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  state.clear();
  wf->set_exec(0);
  Load counted(words.data(), WaitCounterType::LOADCNT, true);
  ASSERT_TRUE(counted.dst_operand(0)->decoded_whole_vgpr());
  ASSERT_FALSE(counted.has_builtin_operands(cu->arch()));
  track(counted);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 2u);
  EXPECT_TRUE(state.empty());

  // An increment on another counter does not widen the classified LOAD event.
  state.clear();
  wf->set_exec(1);
  Load other_counter(words.data(), WaitCounterType::DSCNT, false);
  track(other_counter);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 0u);
}

auto scalar_hazard_checker(Wavefront &wf, bool mixed = true) {
  return [&wf, mixed, decoder = Decoder::create(wf.cu().arch())](
             std::span<const uint32_t> words, RegisterRef pending, bool hazard,
             WaitCounterKind counter = WaitCounterKind::Km, uint64_t lanes = ~0ull) {
    auto &state = wf.ensure_memory_wait_scoreboard();
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_TRUE(decoded.value()->has_builtin_operands(wf.cu().arch()));
    SCOPED_TRACE(decoded.value()->mnemonic());
    SCOPED_TRACE(pending.index);
    state.clear();
    bool reported = false;
    state.bind(0x200, &reported, [](void *p, const auto &) { *static_cast<bool *>(p) = true; });
    state.add({state.issue(counter, true), 0x100, lanes, pending, counter, 0xf});
    if (mixed && pending.cls == RegClass::VGPR) {
      state.add({state.issue(WaitCounterKind::Km, true),
                 0x104,
                 ~0ull,
                 {RegClass::SGPR, 7, 1},
                 WaitCounterKind::Km,
                 0xf});
    }
    state.check_instruction(*decoded.value(), wf);
    EXPECT_EQ(reported, hazard);
  };
}

// RDNA4 and CDNA5 share these GFX12 instruction encodings.
void MemoryWaitOrderingTest::check_gfx12_scalar_registers() {
  const auto check = scalar_hazard_checker(*wf);
  const auto add = rdna4::build_sop2(rdna4::kSAddNcU64, {.ssrc0 = 0, .ssrc1 = 2, .sdst = 8});
  check(add, {RegClass::SGPR, 3, 1}, true);
  check(add, {RegClass::SGPR, 9, 1}, true);
  check(add, {RegClass::SGPR, 4, 1}, false);
  for (const auto opcode : {rdna4::kSCmpEqU64, rdna4::kSCmpLgU64}) {
    const auto cmp = rdna4::build_sopc(opcode, {.ssrc0 = 2, .ssrc1 = 6});
    check(cmp, {RegClass::SGPR, 3, 1}, true);
    check(cmp, {RegClass::SGPR, 7, 1}, true);
    check(cmp, {RegClass::SGPR, 4, 1}, false);
    check(cmp, {RegClass::SCC, 0, 1}, true);
  }
  // GFX12 SOP2 can preserve half a destination or mix dword and pair sources.
  const auto half = rdna4::build_sop2(rdna4::kSAddF16, {.ssrc0 = 2, .ssrc1 = 6, .sdst = 8});
  check(half, {RegClass::SGPR, 6, 1}, true);
  check(half, {RegClass::SGPR, 8, 1}, true);
  check(half, {RegClass::SGPR, 9, 1}, false);
  const auto extract = rdna4::build_sop2(rdna4::kSBfeU64, {.ssrc0 = 2, .ssrc1 = 6, .sdst = 8});
  check(extract, {RegClass::SGPR, 3, 1}, true);
  check(extract, {RegClass::SGPR, 7, 1}, false);
  check(extract, {RegClass::SGPR, 9, 1}, true, WaitCounterKind::X);
  const auto ordered = rdna4::build_sopc(rdna4::kSCmpOF32, {.ssrc0 = 2, .ssrc1 = 6});
  check(ordered, {RegClass::SGPR, 2, 1}, true);
  check(ordered, {RegClass::SCC, 0, 1}, true);
  check(ordered, {RegClass::SGPR, 8, 1}, false);
  const auto shift = rdna4::build_sop2(rdna4::kSLshrB64, {.ssrc0 = 2, .ssrc1 = 4, .sdst = 8});
  check(shift, {RegClass::SGPR, 3, 1}, true);
  check(shift, {RegClass::SGPR, 4, 1}, true);
  check(shift, {RegClass::SGPR, 5, 1}, false);
  check(shift, {RegClass::SGPR, 9, 1}, true);
  check(shift, {RegClass::SCC, 0, 1}, true);
  check(rdna4::build_sopp(rdna4::kSCbranchScc1, {.simm16 = 3}), {RegClass::SCC, 0, 1}, true);
  // The offset is an immediate. These branches also read a fieldless wave mask.
  for (const auto op : {rdna4::kSCbranchVccz, rdna4::kSCbranchVccnz, rdna4::kSCbranchExecz,
                        rdna4::kSCbranchExecnz}) {
    const auto condition =
        op == rdna4::kSCbranchVccz || op == rdna4::kSCbranchVccnz ? RegClass::VCC : RegClass::EXEC;
    const auto branch = rdna4::build_sopp(op, {.simm16 = 3});
    check(branch, {condition, 0, 1}, true);
    check(branch, {RegClass::SGPR, 3, 1}, false);
    check(branch, {RegClass::SGPR, 4, 1}, false);
  }
  check(rdna4::build_sopp(rdna4::kSBranch, {.simm16 = 3}), {RegClass::SGPR, 3, 1}, false);
  if (cu->arch() == IsaFamily::Cdna5) {
    check(cdna5::build_sopp(cdna5::kSSetVgprMsb, {.simm16 = 3}), {RegClass::SGPR, 3, 1}, false);
  }
  const auto load = rdna4::build_smem(rdna4::kSLoadB96, {.sbase = 2, .sdata = 8, .soffset = 6});
  check(load, {RegClass::SGPR, 5, 1}, true);
  check(load, {RegClass::SGPR, 6, 1}, true);
  check(load, {RegClass::SGPR, 10, 1}, true);
  check(load, {RegClass::SGPR, 11, 1}, false);
  const auto last_pair = rdna4::build_sop1(rdna4::kSMovB64, {.ssrc0 = 104, .sdst = 8});
  check(last_pair, {RegClass::SGPR, 105, 1}, true);
  check(last_pair, {RegClass::SGPR, 103, 1}, false);
  // A held source permits a read, but still blocks a write to either dword.
  check(last_pair, {RegClass::SGPR, 105, 1}, false, WaitCounterKind::X);
  check(last_pair, {RegClass::SGPR, 9, 1}, true, WaitCounterKind::X);
  check(rdna4::build_sop2(rdna4::kSCselectB32), {RegClass::SCC, 0, 1}, true);
  check(rdna4::build_sop1(rdna4::kSMovB32, {.ssrc0 = 107}), {RegClass::VCC, 1, 1}, true);
  // A scalar miss must still check the vector operands and implicit EXEC read.
  const auto vadd = rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = 1, .vsrc1 = 2, .vdst = 4});
  check(vadd, {RegClass::SGPR, 1, 1}, true);
  check(vadd, {RegClass::EXEC, 0, 1}, true);
  check(vadd, {RegClass::VGPR, 2, 1}, true);
  check(vadd, {RegClass::VGPR, 4, 1}, true);
  check(vadd, {RegClass::VGPR, 3, 1}, false);
  const auto vadd_inline =
      rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = 129, .vsrc1 = 2, .vdst = 4});
  check(vadd_inline, {RegClass::SGPR, 1, 1}, false);
  check(vadd_inline, {RegClass::VGPR, 2, 1}, true);
  const auto cvt = rdna4::build_vop1(rdna4::kVCvtU32F64Vop1, {.src0 = 2, .vdst = 4});
  check(cvt, {RegClass::SGPR, 3, 1}, true);
  check(cvt, {RegClass::SGPR, 4, 1}, false);
  const auto masks = rdna4::build_sop2(rdna4::kSAndB64, {.ssrc0 = 106, .ssrc1 = 126, .sdst = 8});
  check(masks, {RegClass::VCC, 1, 1}, true);
  check(masks, {RegClass::EXEC, 1, 1}, true);
  check(masks, {RegClass::SGPR, 7, 1}, false);
  check(rdna4::build_sop1(rdna4::kSMovB32, {.ssrc0 = 8, .sdst = 127}), {RegClass::EXEC, 1, 1}, true,
        WaitCounterKind::X);
  const auto carry =
      rdna4::build_vop3_sdst_enc(rdna4::kVAddCoCiU32Vop3SdstEnc,
                                 {.vdst = 4, .sdst = 106, .src0 = 258, .src1 = 128, .src2 = 106});
  check(carry, {RegClass::VCC, 0, 1}, true);
  check(carry, {RegClass::VCC, 1, 1}, wf->wf_size() == 64);
  check(carry, {RegClass::VGPR, 2, 1}, true);
  check(carry, {RegClass::VGPR, 3, 1}, false);
  // The fieldless VCC can be either a condition input or a comparison result.
  check(rdna4::build_vop2(rdna4::kVCndmaskB32Vop2), {RegClass::VCC, 0, 1}, true);
  check(rdna4::build_vopc(rdna4::kVCmpLeU32Vopc), {RegClass::VCC, 0, 1}, true);
  const auto first = rdna4::build_vop1(rdna4::kVReadfirstlaneB32Vop1, {.src0 = 258, .vdst = 5});
  check(first, {RegClass::EXEC, 0, 1}, true);
  check(first, {RegClass::SGPR, 5, 1}, true);
  check(first, {RegClass::SGPR, 6, 1}, false);
  check(first, {RegClass::VGPR, 2, 1}, true);
  check(first, {RegClass::VGPR, 5, 1}, false);
  if (cu->arch() == IsaFamily::Cdna5) {
    // The result is v[0:3], but the tied accumulator reads v[0:7].
    // All listed vector operands fit and none of them covers v6.
    const auto sparse = cdna5::build_vop3p(cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p,
                                           {.vdst = 0, .src0 = 264, .src1 = 272, .src2 = 271});
    check(sparse, {RegClass::VGPR, 6, 1}, true, WaitCounterKind::Load);
    check(sparse, {RegClass::SGPR, 7, 1}, false);
  }
}

TEST_F(MemoryWaitOrderingTest, CompactAluRangesKeepImplicitAndSparseDependencies) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  const auto decoder = Decoder::create(cu->arch());
  const auto compare = rdna4::build_sopc(rdna4::kSCmpLgU64, {.ssrc0 = 2, .ssrc1 = 8});
  const auto move = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 9});
  const auto check = scalar_hazard_checker(*wf);
  const auto check_span = [&](std::span<const uint32_t> words, RegClass file) {
    const auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    const auto span = decoded.value()->alu_operand_span();
    ASSERT_TRUE(span.known());
    EXPECT_EQ(span.first, 2);
    EXPECT_EQ(span.width, 8);
    const auto counter = file == RegClass::SGPR ? WaitCounterKind::Km : WaitCounterKind::Load;
    check(words, {file, 2, 1}, true, counter);
    check(words, {file, 6, 1}, false, counter);
    check(words, {file, 9, 1}, true, counter);
    check(words, {file, 10, 1}, false, counter);
  };
  check_span(compare, RegClass::SGPR);
  check_span(move, RegClass::VGPR);
  // A clear word starting at register 2 cannot rule out the ninth register.
  check(rdna4::build_sop1(rdna4::kSMovB32, {.ssrc0 = 2, .sdst = 10}), {RegClass::SGPR, 10, 1},
        true);
  check(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 10}), {RegClass::VGPR, 10, 1},
        true, WaitCounterKind::Load);
  check(compare, {RegClass::SCC, 0, 1}, true);
  // A pending condition outside the precise footprint is harmless.
  check(compare, {RegClass::M0, 0, 1}, false);
  check(move, {RegClass::EXEC, 0, 1}, true);
  const auto branch = rdna4::build_sopp(rdna4::kSCbranchScc1, {.simm16 = 3});
  const auto decoded = decoder->decode_window(branch);
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value()->alu_operand_span().width, 0);
  check(branch, {RegClass::SGPR, 3, 1}, false);
  check(branch, {RegClass::SCC, 0, 1}, true);
}

TEST_F(MemoryWaitOrderingTest, Cdna5ScalarLoadsKeepExplicitLdsDependencies) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  // The checker leaves an unrelated scalar load pending during each vector probe.
  const auto check = scalar_hazard_checker(*wf);
  const auto lds = cdna5::build_vds(cdna5::kDsLoadB128Vds, {.addr = 1, .vdst = 8});
  check(lds, {RegClass::EXEC, 0, 1}, true);
  check(lds, {RegClass::VGPR, 1, 1}, true, WaitCounterKind::Load);
  check(lds, {RegClass::VGPR, 11, 1}, true, WaitCounterKind::Load);
  check(lds, {RegClass::VGPR, 12, 1}, false, WaitCounterKind::Load);

  const auto store = cdna5::build_vds(cdna5::kDsStoreB64Vds, {.addr = 1, .data0 = 2});
  check(store, {RegClass::EXEC, 0, 1}, true);
  check(store, {RegClass::VGPR, 3, 1}, true, WaitCounterKind::Load);
  check(store, {RegClass::VGPR, 4, 1}, false, WaitCounterKind::Load);
  check(cdna5::build_vds(cdna5::kDsStoreAddtidB32Vds, {.data0 = 2}), {RegClass::M0, 0, 1}, true);
  check(cdna5::build_vds(cdna5::kDsLoadAddtidB32Vds, {.vdst = 2}), {RegClass::M0, 0, 1}, true);

  const auto perm = cdna5::build_vds(cdna5::kDsBpermuteB32Vds, {.addr = 1, .data0 = 2, .vdst = 8});
  check(perm, {RegClass::EXEC, 0, 1}, true);
  check(perm, {RegClass::VGPR, 1, 1}, true, WaitCounterKind::Load);
  check(perm, {RegClass::VGPR, 2, 1}, true, WaitCounterKind::Load);
  check(perm, {RegClass::VGPR, 3, 1}, false, WaitCounterKind::Load);

  auto decoder = Decoder::create(cu->arch());
  for (const auto &words : {lds, store, perm}) {
    const auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_TRUE(decoded.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
  }
  const auto hidden =
      decoder->decode_window(cdna5::build_vds(cdna5::kDsLoadAddtidB32Vds, {.vdst = 8}));
  ASSERT_TRUE(hidden.succeeded());
  EXPECT_FALSE(hidden.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
}

TEST_F(MemoryWaitOrderingTest, Rdna4ScalarChecksIncludeWholeTuplesAndSpecialRegisters) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Rdna4));
  check_gfx12_scalar_registers();
}

TEST_F(MemoryWaitOrderingTest, Cdna5ScalarChecksIncludeWholeTuplesAndSpecialRegisters) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  check_gfx12_scalar_registers();
}

TEST_F(MemoryWaitOrderingTest, Cdna5DenseAndTiedMatrixDependencies) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  auto decoder = Decoder::create(cu->arch());
  const auto check = scalar_hazard_checker(*wf);
  const auto matrix = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p,
                                         {.vdst = 0, .src0 = 264, .src1 = 272, .src2 = 256});
  auto dense = decoder->decode_window(matrix);
  ASSERT_TRUE(dense.succeeded());
  EXPECT_TRUE(dense.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
  check(matrix, {RegClass::VGPR, 7, 1}, true, WaitCounterKind::Load);
  check(matrix, {RegClass::VGPR, 23, 1}, true, WaitCounterKind::Load);
  check(matrix, {RegClass::VGPR, 24, 1}, false, WaitCounterKind::Load);

  const auto sparse = cdna5::build_vop3p(cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p,
                                         {.vdst = 0, .src0 = 264, .src1 = 272, .src2 = 288});
  auto tied = decoder->decode_window(sparse);
  ASSERT_TRUE(tied.succeeded());
  EXPECT_FALSE(tied.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
  EXPECT_FALSE(tied.value()->flags() & DIRECT_REGISTER_ACCESSES);
  // The four-dword result has an eight-dword implicit accumulator input.
  for (bool mixed : {false, true}) {
    const auto probe = scalar_hazard_checker(*wf, mixed);
    probe(sparse, {RegClass::VGPR, 7, 1}, true, WaitCounterKind::Load);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5RejectedSparseFactorKeepsOriginalFailure) {
  for (bool high : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
    wf->set_exec(UINT32_MAX);
    ASSERT_NO_FATAL_FAILURE(lds_load(7));
    ASSERT_FALSE(wf->ensure_memory_wait_scoreboard().empty());
    // A pending word above the result is not read before this encoding rejects.
    const auto sparse =
        cdna5::build_vop3p(cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p, {.vdst = 0,
                                                                     .neg_hi = uint8_t(high),
                                                                     .src0 = 264,
                                                                     .src1 = 272,
                                                                     .src2 = 288,
                                                                     .neg = uint8_t(!high)});
    const auto pc = wf->pc;
    memory.write32(pc, sparse[0]);
    memory.write32(pc + 4, sparse[1]);
    unsigned failures = 0;
    cu->set_execution_failure_handler([&](Wavefront &wave) {
      ++failures;
      EXPECT_EQ(wave.pc, pc);
      EXPECT_EQ(wave.instruction_execution_error(),
                InstructionExecutionError::UnsupportedOperandValue);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      return true;
    });
    cu->step();
    EXPECT_EQ(failures, 1u);
    EXPECT_TRUE(wf->is_halted());
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5ScaledMatrixDependenciesIncludeBothScaleOperands) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 320));
  wf->set_vgpr_msb_mode(0x55); // Bank 1 for all four matrix operands.
  const auto scales = cdna5::build_vop3p(0x3a, {.src0 = 256 + 56, .src1 = 2, .src2 = 256});
  const auto matrix = cdna5::build_vop3p(
      cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
      {.vdst = 40, .opsel = 2, .src0 = 256, .src1 = 272, .src2 = 288, .opsel_hi = 3});
  const std::array words{scales[0], scales[1], matrix[0], matrix[1]};
  auto decoder = Decoder::create(cu->arch());
  auto inst = decoder->decode_window(words);
  ASSERT_TRUE(inst.succeeded());
  EXPECT_TRUE(inst.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
  for (bool mixed : {false, true}) {
    const auto check = scalar_hazard_checker(*wf, mixed);
    // FP6 and BF6 occupy twelve dwords. The vector scale stays in bank 0.
    for (uint16_t last : {11, 27, 39, 47, 57}) {
      const bool scale = last == 57;
      check(words, {RegClass::VGPR, last, 1}, scale, WaitCounterKind::Load);
      check(words, {RegClass::VGPR, static_cast<uint16_t>(256 + last), 1}, !scale,
            WaitCounterKind::Load);
    }
    check(words, {RegClass::VGPR, 256 + 12, 1}, false, WaitCounterKind::Load);
    check(words, {RegClass::SGPR, 2, 1}, true);
    check(words, {RegClass::EXEC, 0, 1}, false);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5ScaledMatrixDiscardsCrossingDestinationBeforeReading) {
  for (bool wide : {false, true}) {
    SCOPED_TRACE(wide);
    // The slot backs 32 VGPRs. Only the first 24 belong to this wave.
    ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 24));
    ASSERT_NO_FATAL_FAILURE(lds_load(0));
    const auto scales = cdna5::build_vop3p(0x35, {.src0 = 128, .src1 = 128, .src2 = 256});
    const auto vb = wf->vgpr_alloc().base;
    cu->write_vgpr(vb + 21, 0, 0xfeed);
    auto pc = wf->pc;
    const uint8_t last = wide ? 8 : 16;
    for (uint8_t dst : {uint8_t(last + 4), last}) {
      const auto matrix = cdna5::build_vop3p(wide ? cdna5::kVWmmaF3232x16x128F4Vop3p
                                                  : cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                                             {.vdst = dst, .src0 = 256, .src1 = 260, .src2 = 128});
      for (uint32_t word : {scales[0], scales[1], matrix[0], matrix[1]}) {
        memory.write32(pc, word);
        pc += 4;
      }
    }
    // The first result ends at v27. The second ends at v23 and reads the pending v0.
    cu->step();
    EXPECT_EQ(wf->pc, pc - 16);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    EXPECT_EQ(cu->read_vgpr_storage(vb + 21, 0), 0xfeedu);
    cu->step();
    EXPECT_EQ(wf->pc, pc);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
    EXPECT_EQ(cu->read_vgpr_storage(vb + 21, 0), 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5ScaledMatrixChecksOnlyConsumedScaleLanes) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 320));
  wf->set_vgpr_msb_mode(0x55);
  for (bool mixed : {false, true}) {
    const auto check = scalar_hazard_checker(*wf, mixed);
    for (bool wide : {false, true}) {
      SCOPED_TRACE(wide);
      const auto matrix = cdna5::build_vop3p(wide ? cdna5::kVWmmaF3232x16x128F4Vop3p
                                                  : cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                                             {.vdst = 40, .src0 = 256, .src1 = 272, .src2 = 288});
      for (uint8_t upper : {0, 1}) {
        const auto scales = cdna5::build_vop3p(0x3a, {.opsel = upper,
                                                      .src0 = 312,
                                                      .src1 = 314,
                                                      .src2 = 256,
                                                      .opsel_hi = static_cast<uint8_t>(1 - upper)});
        const std::array words{scales[0], scales[1], matrix[0], matrix[1]};
        for (uint32_t exec : {0xfu, UINT32_MAX}) {
          wf->set_exec(exec);
          for (unsigned lane : {15u, 16u}) {
            SCOPED_TRACE(lane);
            const auto pending = [&](uint16_t reg, bool expected) {
              check(words, {RegClass::VGPR, reg, 1}, expected, WaitCounterKind::Load,
                    uint64_t{1} << lane);
            };
            // Both factors, the accumulator and the result ignore EXEC.
            for (uint16_t reg : {267, 272, 288, 296}) {
              pending(reg, true);
            }
            // Scale16 reads the second dword too, always in bank 0.
            pending(57, wide || lane / 16 == upper);
            pending(59, lane / 16 != upper);
          }
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11ScalarChecksCoverCarryAndMixedRegisterDependencies) {
  for (const auto arch : {IsaFamily::Rdna3, IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    const auto check = scalar_hazard_checker(*wf);
    const auto carry = rdna3::build_sop2(rdna3::kSAddcU32, {.ssrc0 = 1, .ssrc1 = 2, .sdst = 4});
    check(carry, {RegClass::SCC, 0, 1}, true);
    check(carry, {RegClass::SGPR, 3, 1}, false);
    check(carry, {RegClass::SGPR, 4, 1}, true);
    check(rdna3::build_sopc(rdna3::kSCmpEqU64, {.ssrc0 = 2, .ssrc1 = 6}), {RegClass::SGPR, 7, 1},
          true);
    check(rdna3::build_sopp(rdna3::kSCbranchExecnz), {RegClass::EXEC, 0, 1}, true);
    check(rdna3::build_sop1(rdna3::kSMovB32, {.ssrc0 = 107}), {RegClass::VCC, 1, 1}, true);
    const auto add = rdna3::build_vop2(rdna3::kVAddNcU32Vop2, {.src0 = 1, .vsrc1 = 2, .vdst = 4});
    check(add, {RegClass::SGPR, 1, 1}, true);
    check(add, {RegClass::VGPR, 2, 1}, true);
    check(add, {RegClass::VGPR, 3, 1}, false);
    check(add, {RegClass::EXEC, 0, 1}, true);
    check(rdna3::build_vop2(rdna3::kVCndmaskB32Vop2), {RegClass::VCC, 0, 1}, true);
    if (arch == IsaFamily::Rdna3_5) {
      // The unallocated vector source selects v0 on GFX11.5.
      const auto outside =
          rdna3_5::build_vop2(rdna3_5::kVAddNcU32Vop2, {.src0 = 1, .vsrc1 = 32, .vdst = 4});
      check(outside, {RegClass::VGPR, 0, 1}, true);
      const auto fmac =
          rdna3_5::build_sop2(rdna3_5::kSFmacF16, {.ssrc0 = 2, .ssrc1 = 6, .sdst = 8});
      check(fmac, {RegClass::SGPR, 8, 1}, true);
      check(fmac, {RegClass::SGPR, 9, 1}, false);
    }
    const auto load =
        rdna3::build_smem(rdna3::kSLoadB128, {.sbase = 2, .sdata = 8, .soffset = 125});
    check(load, {RegClass::M0, 0, 1}, true);
    check(load, {RegClass::SGPR, 11, 1}, true);
    check(load, {RegClass::SGPR, 12, 1}, false);
    wf->halt();
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5TensorLoadAndStoreShareOneOrderedCounterWithoutReplay) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, true));
  wf->set_mode_raw(wf->mode_raw() | (1u << 25));
  const auto transfer = [&](auto opcode) {
    track(cdna5::build_vimage(
        opcode, {.dim = 1, .vaddr4 = 124, .vaddr0 = 0, .vaddr1 = 8, .vaddr2 = 124, .vaddr3 = 124}));
  };
  auto &state = wf->ensure_memory_wait_scoreboard();
  transfer(cdna5::kTensorLoadToLds);
  transfer(cdna5::kTensorStoreFromLds);
  // The ordinary zero-EXEC path must use the same FIFO as both transfers.
  wf->set_exec(0);
  transfer(cdna5::kTensorLoadToLds);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Tensor), 3u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
  EXPECT_TRUE(state.events().empty());
  state.wait(WaitCounterKind::Tensor, 1);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Tensor), 1u);

  // An empty mask does not open an otherwise idle completion FIFO.
  state.wait(WaitCounterKind::Tensor, 0);
  transfer(cdna5::kTensorStoreFromLds);
  EXPECT_EQ(state.outstanding(WaitCounterKind::Tensor), 0u);
}

TEST_F(MemoryWaitOrderingTest, Cdna5TensorChecksAllDescriptorWordsAndNullGroups) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  const auto check = scalar_hazard_checker(*wf, false);
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  for (const auto op : {cdna5::kTensorLoadToLds, cdna5::kTensorStoreFromLds}) {
    const auto inst = cdna5::build_vimage(
        op, {.dim = 1, .vaddr4 = 124, .vaddr0 = 0, .vaddr1 = 8, .vaddr2 = 16, .vaddr3 = 20});
    auto decoded = decoder->decode_window(inst);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_TRUE(decoded.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
    for (const uint16_t word : {3, 15, 19, 23}) {
      check(inst, {RegClass::SGPR, word, 1}, true);
    }
    check(inst, {RegClass::SGPR, 7, 1}, false);
    check(inst, {RegClass::VGPR, 0, 1}, false, WaitCounterKind::Load);
    const auto null = cdna5::build_vimage(
        op, {.dim = 1, .vaddr4 = 124, .vaddr0 = 0, .vaddr1 = 8, .vaddr2 = 124, .vaddr3 = 124});
    check(null, {RegClass::M0, 0, 1}, false);
    // Tensor DMA uses descriptor masks, independent of EXEC.
    check(null, {RegClass::EXEC, 0, 1}, false);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna4ScalarChecksRespectRoundedAllocationAndScratchAliases) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna4, false, 32, 10));
  const auto check = scalar_hazard_checker(*wf);
  const auto move = [](uint8_t source) {
    return cdna4::build_sop1(cdna4::kSMovB64, {.ssrc0 = source, .sdst = 8});
  };
  // The rounded block holds s[14:15]. The next pair reads s[0:1].
  check(move(14), {RegClass::SGPR, 15, 1}, true);
  check(move(14), {RegClass::SGPR, 1, 1}, false);
  check(move(16), {RegClass::SGPR, 1, 1}, true);
  // Even a short decoded span can cross the allocation and read s[0:1].
  check(cdna4::build_sop1(cdna4::kSMovB64, {.ssrc0 = 16, .sdst = 14}), {RegClass::SGPR, 1, 1},
        true);
  check(move(102), {RegClass::FLAT_SCRATCH, 1, 1}, true);
  check(move(126), {RegClass::EXEC, 1, 1}, true);
  check(cdna4::build_sopp(cdna4::kSCbranchVccz), {RegClass::VCC, 1, 1}, true);
  check(cdna4::build_sopc(cdna4::kSCmpLgU64, {.ssrc0 = 16, .ssrc1 = 2}), {RegClass::SGPR, 1, 1},
        true);
  const auto add = cdna4::build_vop2(cdna4::kVAddU32Vop2, {.src0 = 16, .vsrc1 = 2, .vdst = 4});
  check(add, {RegClass::SGPR, 0, 1}, true);
  check(add, {RegClass::SGPR, 1, 1}, false);
  check(add, {RegClass::VGPR, 2, 1}, true);
  // The allocation holds 32 registers but the ordinary bank ends at v23.
  // An unrelated scalar producer must not change how the vector source is resolved.
  wf->set_accum_offset(24);
  const auto split = cdna4::build_vop2(cdna4::kVAddU32Vop2, {.src0 = 1, .vsrc1 = 24, .vdst = 4});
  for (bool mixed : {false, true}) {
    const auto check_split = scalar_hazard_checker(*wf, mixed);
    check_split(split, {RegClass::VGPR, 0, 1}, true);
    check_split(split, {RegClass::VGPR, 24, 1}, false);
    const auto move_vgpr = cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 256 + 24, .vdst = 4});
    check_split(move_vgpr, {RegClass::VGPR, 0, 1}, true);
    check_split(move_vgpr, {RegClass::VGPR, 24, 1}, false);
    // Both listed registers fit in a clear word, but v24 reads pending v0.
    const auto edge = cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 256 + 24, .vdst = 23});
    check_split(edge, {RegClass::VGPR, 0, 1}, true);
    check_split(edge, {RegClass::VGPR, 24, 1}, false);
  }
  const auto load = cdna4::build_smem(cdna4::kSLoadDword, {.sbase = 2, .sdata = 8, .offset = 124});
  check(load, {RegClass::M0, 0, 1}, true);
  check(load, {RegClass::SGPR, 5, 1}, true);
}

TEST_F(MemoryWaitOrderingTest, SplitValuSourceReadsPendingVgprZeroAfterLdsLoad) {
  // ACCUM_OFFSET leaves v0-v23 and a0-a7. A VALU source selecting v24
  // reads v0, even when the only outstanding result is the LDS load.
  const auto check = [&](IsaFamily arch, const auto &add) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    wf->set_accum_offset(24);
    lds_load(0);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    track(add);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  };
  check(IsaFamily::Cdna2,
        cdna2::build_vop2(cdna2::kVAddU32Vop2, {.src0 = 1, .vsrc1 = 24, .vdst = 4}));
  check(IsaFamily::Cdna3,
        cdna3::build_vop2(cdna3::kVAddU32Vop2, {.src0 = 1, .vsrc1 = 24, .vdst = 4}));
  check(IsaFamily::Cdna4,
        cdna4::build_vop2(cdna4::kVAddU32Vop2, {.src0 = 1, .vsrc1 = 24, .vdst = 4}));
}

TEST_F(MemoryWaitOrderingTest, Cdna4MatrixChecksBothBanksInASplitAllocation) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna4));
  wf->set_accum_offset(24); // v0-v23 and a0-a7.
  const auto matrix = [](uint16_t a) {
    return cdna4::build_vop3p_mfma(
        cdna4::kVMfmaF3216x16x16Bf16Vop3pMfma,
        {.vdst = 4, .acc_cd = 1, .src0 = a, .src1 = 256 + 2, .src2 = 256});
  };
  for (bool mixed : {false, true}) {
    const auto check = scalar_hazard_checker(*wf, mixed);
    const auto words = matrix(256 + 22);
    check(words, {RegClass::VGPR, 23, 1}, true);
    check(words, {RegClass::VGPR, 256 + 3, 1}, true);
    check(words, {RegClass::VGPR, 256 + 7, 1}, true);
    check(words, {RegClass::VGPR, 7, 1}, false);
    check(words, {RegClass::VGPR, 256 + 8, 1}, false);
    // Missing ordinary inputs can fall back to v0 despite valid accumulators.
    check(matrix(256 + 24), {RegClass::VGPR, 0, 1}, true);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna4ScalarControlChecksDynamicBranchStackAndM0) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna4));
  const auto check = scalar_hazard_checker(*wf);
  // A divergent fork with immediate sources pushes to s[4:7] at CSP=1.
  wf->set_cond_stack_ptr(1);
  const auto fork = cdna4::build_sop2(cdna4::kSCbranchGFork, {.ssrc0 = 129, .ssrc1 = 128});
  check(fork, {RegClass::SGPR, 7, 1}, true);
  check(fork, {RegClass::SGPR, 8, 1}, false);
  check(cdna4::build_sop2(cdna4::kSRfeRestoreB64), {RegClass::PC, 0, 1}, true);
  check(cdna4::build_sopc(cdna4::kSSetGprIdxOn), {RegClass::M0, 0, 1}, true);
}

TEST_F(MemoryWaitOrderingTest, Gfx10FetchesShareVmcntButOrderWritesByType) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    auto decoder = Decoder::create(arch);
    auto &state = wf->ensure_memory_wait_scoreboard();
    const bool status = arch == rocjitsu::IsaFamily::Rdna1;
    const uint8_t result = status ? 9 : 8;
    // Both decoders use these GFX10 encodings. Read RDNA1's appended status and RDNA2's payload.
    const auto fetch = [](bool sample, uint8_t vdata, bool report_status) {
      return sample
                 ? rdna1::build_mimg(rdna1::kImageSampleLz, {.dim = 1,
                                                             .dmask = 1,
                                                             .lwe = uint8_t(report_status),
                                                             .vdata = vdata,
                                                             .ssamp = 2})
                 : rdna1::build_mubuf(
                       rdna1::kBufferLoadDword,
                       {.vdata = vdata, .srsrc = 3, .tfe = uint8_t(report_status), .soffset = 128});
    };
    const auto read = [&](uint16_t reg) {
      return decoder->decode_window(
          rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = uint16_t(256 + reg), .vdst = 3}));
    };
    auto older_read = read(result);
    auto younger_read = read(12);
    ASSERT_TRUE(older_read.succeeded() && younger_read.succeeded());
    for (bool first_sample : {false, true}) {
      for (bool second_sample : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << "first_sample=" << first_sample << " second_sample=" << second_sample);
        const auto older = fetch(first_sample, 8, status);
        for (uint64_t younger_exec : {0u, 1u}) {
          for (int threshold : {-1, 0, 1}) {
            SCOPED_TRACE(testing::Message()
                         << "younger_exec=" << younger_exec << " vmcnt=" << threshold);
            state.clear();
            wf->set_exec(1);
            track(older);
            wf->set_exec(younger_exec);
            track(fetch(second_sample, 12, false));
            wf->set_exec(1);
            if (threshold >= 0) {
              auto wait = decoder->decode_window(
                  rdna1::build_sopp(rdna1::kSWaitcnt, {.simm16 = uint16_t(0x3f70 | threshold)}));
              ASSERT_TRUE(wait.succeeded());
              state.before(*wait.value(), arch);
            }
            auto reports = cu->memory_wait_diagnostic_count();
            state.check_instruction(*older_read.value(), *wf);
            EXPECT_EQ(cu->memory_wait_diagnostic_count(), reports + (threshold < 0));
            reports = cu->memory_wait_diagnostic_count();
            state.check_instruction(*younger_read.value(), *wf);
            EXPECT_EQ(cu->memory_wait_diagnostic_count(),
                      reports + (younger_exec && threshold != 0));
          }
        }
        state.clear();
        wf->set_exec(1);
        track(older);
        const auto reports = cu->memory_wait_diagnostic_count();
        track(fetch(second_sample, result, false));
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), reports + (first_sample != second_sample));
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx10ValuWaitChecksFollowLogicalVgprAllocation) {
  using Words = std::array<uint32_t, 2>;
  constexpr Words move0{0x7e060300, 0}, move5{0x7e060305, 0}, move23{0x7e060317, 0},
      move255{0x7e0603ff, 0};
  constexpr Words pair15{0xd6ff0002, 0x02021e80}, pair22{0xd6ff0002, 0x02022c80}; // LSHLREV_B64
  constexpr Words dpp{0x7e0602fa, 0xff005517};     // MOV v3, v23 quad_perm:[1,1,1,1]
  constexpr Words sdwa{0x7e0602f9, 0x00020617};    // MOV v3, v23 src0_sel:BYTE_2
  constexpr Words readfirst{0x7e040517, 0};        // READFIRSTLANE s2, v23
  constexpr Words dropped{0xd70f6a17, 0x02020501}; // ADD_CO_U32 v23, vcc_lo, v1, v2
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch, false, 16));
    auto decoder = Decoder::create(arch);
    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    auto consume = [&](Words words, uint64_t exec, bool expect_read) {
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      wf->set_exec(exec);
      hazards.clear();
      state.bind(0x200, &hazards, [](void *ctx, const auto &hazard) {
        static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
      });
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazards.size(), expect_read ? 1u : 0u);
      if (!hazards.empty()) {
        EXPECT_FALSE(hazards.front().write);
      }
    };
    auto after_ds = [&](unsigned prior_reg, unsigned lane, Words words, uint64_t exec,
                        bool hazard) {
      SCOPED_TRACE(testing::Message()
                   << "producer v" << prior_reg << " lane=" << lane << " op=" << words[0]);
      state.clear();
      wf->set_exec(uint64_t{1} << lane);
      ASSERT_NO_FATAL_FAILURE(lds_load(prior_reg));
      ASSERT_NO_FATAL_FAILURE(consume(words, exec, hazard));
    };
    after_ds(0, 0, move0, 1, true);
    after_ds(0, 0, move23, 1, true);
    after_ds(0, 1, move255, 1, false);
    after_ds(0, 0, move255, 1, true);
    after_ds(0, 0, move5, 1, false);
    after_ds(5, 0, move5, 1, true);
    after_ds(15, 0, pair15, 1, true);
    after_ds(0, 0, pair15, 1, true);
    after_ds(1, 0, pair15, 1, false);
    after_ds(0, 0, pair22, 1, true);
    after_ds(1, 0, pair22, 1, false);
    after_ds(0, 1, dpp, 3, true);
    after_ds(0, 0, dpp, 3, false);
    after_ds(0, 1, readfirst, 6, true);
    after_ds(0, 2, readfirst, 6, false);
    after_ds(1, 0, dropped, 1, false);
    for (unsigned byte : {0u, 2u}) {
      state.clear();
      state.add({state.issue(WaitCounterKind::Ds),
                 0x100,
                 1,
                 {RegClass::VGPR, 0, 1},
                 WaitCounterKind::Ds,
                 uint8_t(1u << byte)});
      ASSERT_NO_FATAL_FAILURE(consume(sdwa, 1, byte == 2));
    }
    state.clear();
    state.add({state.issue(WaitCounterKind::Load),
               0x100,
               ~uint64_t{0},
               {RegClass::VCC, 0, 1},
               WaitCounterKind::Load,
               0xf});
    ASSERT_NO_FATAL_FAILURE(consume(dropped, 1, false));
    wf->halt();
  }
}

void MemoryWaitOrderingTest::check_implicit_scalar_source(const Instruction &consumer) {
  auto &state = wf->ensure_memory_wait_scoreboard();
  state.clear();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.add({state.issue(WaitCounterKind::Km, true),
             0x100,
             ~0ull,
             {RegClass::SGPR, 4, 1},
             WaitCounterKind::Km,
             0xf});
  state.check_instruction(consumer, *wf);
  EXPECT_EQ(reports, 1u);
}

TEST_F(MemoryWaitOrderingTest, EncodedCustomValuChecksImplicitScalarUse) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  // A custom decoder can describe an encoded scalar source as an implicit
  // register read. The inherited executor still consumes src0 and vdst.
  class ImplicitSource final : public cdna5::VCvtF32I32Vop1 {
  public:
    explicit ImplicitSource(const uint32_t *words) : VCvtF32I32Vop1(words) { num_src_ = 0; }

    void implicit_uses(RegisterSet &uses) const override {
      uses.expand(RegisterRef{RegClass::SGPR, static_cast<uint16_t>(src0.encoding_value()), 1});
    }
  };
  const auto words = cdna5::build_vop1(cdna5::kVCvtF32I32Vop1, {.src0 = 4, .vdst = 1});
  auto decoded = Decoder::create(IsaFamily::Cdna5)->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_TRUE(decoded.value()->has_builtin_operands(IsaFamily::Cdna5));
  EXPECT_FALSE(decoded.value()->has_builtin_operands(IsaFamily::Rdna4));
  // A built-in provider may also serve a model-only binding.
  IsaDecoder<cdna5::Isa, IsaFamily::Cdna5> model;
  auto model_only = model.decode_window(words);
  ASSERT_TRUE(model_only.succeeded());
  EXPECT_FALSE(model_only.value()->has_builtin_operands(IsaFamily::Cdna5));
  const auto custom_backend = cdna5::execution_backend();
  IsaDecoder<cdna5::Isa> custom(&custom_backend);
  auto custom_decode = custom.decode_window(words);
  ASSERT_TRUE(custom_decode.succeeded());
  EXPECT_FALSE(custom_decode.value()->has_builtin_operands(IsaFamily::Cdna5));

  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  const ImplicitSource consumer(words.data());
  ASSERT_NE(consumer.execute, nullptr);
  EXPECT_FALSE(consumer.has_builtin_operands(IsaFamily::Cdna5));
  ASSERT_NE(consumer.raw_encoding(), nullptr);
  ASSERT_EQ(consumer.amdgpu_operation(), Operation::V_CVT_F32_I32);
  ASSERT_TRUE(consumer.flags() & DIRECT_REGISTER_ACCESSES);

  check_implicit_scalar_source(consumer);
}

TEST_F(MemoryWaitOrderingTest, CustomValuChecksImplicitScalarUses) {
  class CustomValu final : public Instruction {
  public:
    CustomValu(Operation op, const uint32_t *bytes) : Instruction("custom_valu", nullptr) {
      flags_ = VALU | DIRECT_REGISTER_ACCESSES;
      set_amdgpu_operation(op);
      raw_encoding_ = bytes;
      size_ = bytes ? 4 : 0;
    }

    void implicit_uses(RegisterSet &uses) const override {
      uses.expand(RegisterRef{RegClass::SGPR, 4, 1});
    }
  };

  // Neither an unknown encoding nor a synthetic operation without instruction
  // bytes promises a complete list of scalar operands.
  const uint32_t word = 0;
  const CustomValu unknown(Operation::Unknown, &word);
  const CustomValu synthetic(Operation::V_ADD_NC_U32, nullptr);
  for (const auto arch : {IsaFamily::Cdna4, IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4,
                          IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    check_implicit_scalar_source(unknown);
    check_implicit_scalar_source(synthetic);
    wf->halt();
  }
}

TEST_F(MemoryWaitOrderingTest, ShortVectorSpanCannotHideADelegatedSource) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint8_t src) {
    return decoder->decode_window(
        cdna5::build_vop2(cdna5::kVAddNcU32Vop2, {.src0 = 128, .vsrc1 = src, .vdst = 4}));
  };
  auto consumer = decode(2);
  auto replacement = decode(12);
  ASSERT_TRUE(consumer.succeeded());
  ASSERT_TRUE(replacement.succeeded());
  ASSERT_EQ(consumer.value()->alu_operand_span().first, 2);
  ASSERT_EQ(consumer.value()->alu_operand_span().width, 3);
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  // Exercise the mixed hazard path with a pending scalar outside the probes.
  state.add({state.issue(WaitCounterKind::Km, true),
             0xf8,
             ~0ull,
             {RegClass::SGPR, 7, 1},
             WaitCounterKind::Km,
             0xf});
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             1,
             {RegClass::VGPR, 12, 1},
             WaitCounterKind::Load,
             0xf});
  state.check_instruction(*consumer.value(), *wf);
  EXPECT_EQ(reports, 0u);
  ScopedOperandDelegate binding(*const_cast<Operand *>(consumer.value()->src_operand(1)),
                                const_cast<Operand *>(replacement.value()->src_operand(1)));
  state.check_instruction(*consumer.value(), *wf);
  EXPECT_EQ(reports, 1u);
}

TEST_F(MemoryWaitOrderingTest, Cdna5PackedPairChecksDelegatedSourceWithoutPendingScalars) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  auto decoder = Decoder::create(cu->arch());
  const auto pair =
      cdna5::build_vop3p(cdna5::kVPkAddF32Vop3p, {.vdst = 0, .src0 = 258, .src1 = 128});
  auto decoded = decoder->decode_window(pair);
  ASSERT_TRUE(decoded.succeeded());
  ASSERT_TRUE(decoded.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             1,
             {RegClass::VGPR, 11, 1},
             WaitCounterKind::Load,
             0xf});
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reports, 0u);
  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  cdna5::Operand replacement(64, cdna5::OperandType::OPR_SRC, 256 + 10);
  ScopedOperandDelegate binding(*const_cast<Operand *>(decoded.value()->src_operand(0)),
                                &replacement);
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reports, 1u);
}

TEST_F(MemoryWaitOrderingTest, Cdna5MixedWaitChecksUseDelegatedVectorSource) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint8_t vsrc1) {
    return decoder->decode_window(
        cdna5::build_vop2(cdna5::kVAddNcU32Vop2, {.src0 = 1, .vsrc1 = vsrc1, .vdst = 4}));
  };
  auto consumer = decode(2);
  auto replacement = decode(5);
  ASSERT_TRUE(consumer.succeeded());
  ASSERT_TRUE(consumer.value()->has_builtin_operands(cu->arch()));
  ASSERT_TRUE(replacement.succeeded());
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.add({state.issue(WaitCounterKind::Km, true),
             0x100,
             ~0ull,
             {RegClass::SGPR, 7, 1},
             WaitCounterKind::Km,
             0xf});
  state.add({state.issue(WaitCounterKind::Load),
             0x108,
             ~0ull,
             {RegClass::VGPR, 5, 1},
             WaitCounterKind::Load,
             0xf});
  state.check_instruction(*consumer.value(), *wf);
  EXPECT_EQ(reports, 0u);

  ScopedOperandDelegate binding(*const_cast<Operand *>(consumer.value()->src_operand(1)),
                                const_cast<Operand *>(replacement.value()->src_operand(1)));
  state.check_instruction(*consumer.value(), *wf);
  EXPECT_EQ(reports, 1u);

  state.wait(WaitCounterKind::Km, 0);
  state.add({state.issue(WaitCounterKind::Load),
             0x110,
             ~0ull,
             {RegClass::VGPR, 5, 1},
             WaitCounterKind::Load,
             0xf});
  state.check_instruction(*consumer.value(), *wf);
  EXPECT_EQ(reports, 2u);
}

TEST_F(MemoryWaitOrderingTest, DualArithmeticChecksDelegatedVectorSource) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  const auto pair = make_vopd3_pair({VopdOp::AddF32, vopd_src0_vgpr(0), 2, 0, 4},
                                    {VopdOp::MulF32, vopd_src0_vgpr(1), 3, 0, 5});
  auto decoded = Decoder::create(cu->arch())->decode_window(pair);
  ASSERT_TRUE(decoded.succeeded());
  ASSERT_TRUE(decoded.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             1,
             {RegClass::VGPR, 7, 1},
             WaitCounterKind::Load,
             0xf});
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reports, 0u);
  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  cdna5::Operand reg(32, cdna5::OperandType::OPR_VGPR, 7);
  ScopedOperandDelegate binding(*const_cast<Operand *>(decoded.value()->src_operand(1)), &reg);
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reports, 1u);
}

TEST_F(MemoryWaitOrderingTest, MaskedDualMovesCheckARedirectedInput) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  // The compact pair exchanges v2 and v3.
  const std::array<uint32_t, 2> pair = {0xca100103, 0x02020102};
  auto decoded = Decoder::create(cu->arch())->decode_window(pair);
  ASSERT_TRUE(decoded.succeeded());
  ASSERT_TRUE(decoded.value()->flags() & DIRECT_REGISTER_ACCESSES);
  wf->set_exec(1);
  ASSERT_NO_FATAL_FAILURE(lds_load(7));
  wf->set_vgpr_write_mask(0);
  auto &state = wf->ensure_memory_wait_scoreboard();
  uint64_t reported = 0;
  state.bind(0x200, &reported,
             [](void *p, const auto &hazard) { *static_cast<uint64_t *>(p) |= hazard.lanes; });
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reported, 0u);
  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  cdna5::Operand input(32, cdna5::OperandType::OPR_VGPR, 7);
  ScopedOperandDelegate binding(*const_cast<Operand *>(decoded.value()->src_operand(0)), &input);
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reported, 1u);
}

TEST_F(MemoryWaitOrderingTest, DualConditionKeepsImplicitMaskAndBothDestinations) {
  // Compact CNDMASK reads VCC, while MOV has just one source.
  const std::array<uint32_t, 2> pair = {(0x32u << 26) | (9u << 22) | (8u << 17) | (2u << 9) | 256u,
                                        (4u << 24) | (2u << 17) | 257u};
  for (auto arch : {IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    auto decoded = Decoder::create(arch)->decode_window(pair);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_TRUE(decoded.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
    const auto check = scalar_hazard_checker(*wf);
    check(pair, {RegClass::VCC, 0, 1}, true);
    check(pair, {RegClass::EXEC, 0, 1}, true);
    check(pair, {RegClass::SGPR, 6, 1}, false);
    check(pair, {RegClass::VGPR, 4, 1}, true, WaitCounterKind::Ds);
    check(pair, {RegClass::VGPR, 5, 1}, true, WaitCounterKind::Ds);
    wf->halt();
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna2ValuReadsTheFallbackRegisterAndSkipsInvalidDestinations) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna2));
  wf->set_accum_offset(24); // v0-v23 and a0-a7.
  auto &state = wf->ensure_memory_wait_scoreboard();
  auto decoder = Decoder::create(cu->arch());
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  auto check_move = [&](uint8_t dst, uint8_t src, bool reads_v0) {
    SCOPED_TRACE(std::format("dst={} src={} m0={:#x}", dst, src, wf->m0()));
    state.clear();
    ASSERT_NO_FATAL_FAILURE(track(cdna2::build_ds(cdna2::kDsReadB32Ds, {.addr = 2, .vdst = 0})));
    hazards.clear();
    state.bind(wf->pc, &hazards, [](void *p, const auto &hazard) {
      static_cast<decltype(hazards) *>(p)->push_back(hazard);
    });
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(
        cdna2::build_vop1(cdna2::kVMovB32Vop1,
                          {.src0 = static_cast<uint16_t>(256 + src), .vdst = dst}),
        0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    state.check_instruction(*decoded.value(), *wf);
    ASSERT_EQ(hazards.size(), reads_v0 ? 1u : 0u);
    if (reads_v0) {
      EXPECT_FALSE(hazards.front().write);
      EXPECT_EQ(hazards.front().producer.reg.index, 0u);
    }
  };
  check_move(1, 24, true);
  check_move(1, 0, true);
  check_move(1, 23, false);
  check_move(24, 0, false);
  wf->set_mode_raw(Wavefront::GPR_IDX_EN_BIT);
  wf->set_m0((1u << 12) | 1u); // SRC0 index of one forces the detailed checker.
  check_move(1, 23, true);
  check_move(24, 23, false);
}

TEST_F(MemoryWaitOrderingTest, IncomingLdsRoutedFlatPreservesLdsWriteOrder) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (uint64_t shared_lanes : {0u, 0b0101u, 0b1111u}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(std::format("arch={} shared={} wait={}", static_cast<unsigned>(arch),
                                 shared_lanes, wait));
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, shared_lanes);
        lds_load();
        if (wait) {
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
        }
        flat_load();
        const bool ordered = arch != rocjitsu::IsaFamily::Rdna1 &&
                             arch != rocjitsu::IsaFamily::Rdna2 && shared_lanes == 0b1111;
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait || ordered ? 0u : 1u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, SuccessiveFlatLdsResultsPreserveWriteOrder) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    set_test_flat_domains(*cu, *wf, 0b1111);
    flat_load();
    flat_load();
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, NativeLdsDoesNotExemptUnqualifiedFlatWriteback) {
  // Native LDS writeback is in order, but RDNA1/2 FLAT LDS writebacks are not
  // in order with them.
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    set_test_flat_domains(*cu, *wf, 0b1111);
    flat_load();
    lds_load();
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, NativeLdsOverwritesOnlyOrderedFlatLdsLanes) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4}) {
    for (uint64_t shared_lanes : {0u, 0b0101u, 0b1111u}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(std::format("arch={} shared={} wait={}", static_cast<unsigned>(arch),
                                 shared_lanes, wait));
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, shared_lanes);
        constexpr uint8_t dst = 2;
        flat_load(dst);
        if (wait) {
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Load, 0);
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
        }
        lds_load(dst);
        // Only the RDNA3+ and CDNA5 guides order FLAT's LDS lanes with native
        // LDS writeback.
        const bool ordered_flat =
            arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
            arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
        const unsigned global_hazard = shared_lanes != 0b1111;
        const unsigned lds_hazard = !ordered_flat && shared_lanes != 0;
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait ? 0u : global_hazard + lds_hazard);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, NullifiedDestinationDoesNotReadAPendingSource) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const bool banked = arch == rocjitsu::IsaFamily::Cdna5;
    for (bool fits : {true, false}) {
      const uint32_t dst = (banked ? 255u : 31u) - fits;
      for (bool ds : {false, true}) {
        SCOPED_TRACE(std::format("arch={} dst={} ds={}", static_cast<unsigned>(arch), dst, ds));
        ASSERT_NO_FATAL_FAILURE(setup(arch, false, banked ? 1024u : 32u));
        lds_load(0);
        if (banked) {
          wf->set_vgpr_msb_mode(0xc0); // Destination in bank 3, source in bank 0.
        }
        if (ds) {
          track(std::array{0xd9d80000u, dst << 24}); // ds_load_b64 v[dst:dst+1], v0.
        } else {
          track(std::array{0x7e000900u | (dst << 17)}); // v_cvt_f64_i32 v[dst:dst+1], v0.
        }
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), fits ? 1u : 0u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11NullifiedFlatCannotRetireAnOlderLdsRead) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool fits : {false, true}) {
      for (uint32_t count : {1u, 63u}) {
        SCOPED_TRACE(
            std::format("arch={} fits={} count={}", static_cast<unsigned>(arch), fits, count));
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        lds_load(2);
        for (uint32_t i = 1; i < count; ++i) {
          lds_load(4);
        }
        // flat_load_b64 v[30:31] or v[31:32], v[0:1].
        track(std::array{0xdc540000u, fits ? 0x1e7c0000u : 0x1f7c0000u});
        auto &state = *wf->memory_wait_scoreboard();
        state.wait(WaitCounterKind::Load, 0);
        if (count == 1) {
          state.wait(WaitCounterKind::Ds, 1);
        }
        // At capacity the incoming position itself forces progress.
        state.access({RegClass::VGPR, 2, 1}, 1, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), fits ? 0u : 1u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5NullifiedClusterLoadDoesNotProtectTheAddress) {
  for (uint8_t dst : {30, 31}) {
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
    wf->set_mode_raw(1u << 25);
    track(cdna5::build_vglobal(cdna5::kClusterLoadB64Vglobal,
                               {.saddr = kModernNullSelector, .vdst = dst, .vaddr = 4}));
    track(std::array{0x7e080280u}); // v_mov_b32 v4, 0
    EXPECT_EQ(cu->xcnt_diagnostic_count(), dst == 30 ? 1u : 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5NullifiedClusterLoadDoesNotProtectExecAfterAStore) {
  for (uint8_t dst : {30, 31}) {
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
    wf->set_mode_raw(1u << 25);
    track(cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                               {.saddr = kModernNullSelector, .vsrc = 8, .vaddr = 0}));
    track(cdna5::build_vglobal(cdna5::kClusterLoadB64Vglobal,
                               {.saddr = kModernNullSelector, .vdst = dst, .vaddr = 4}));
    // The pending store forces an X position even if the load cannot return.
    EXPECT_EQ(wf->memory_wait_scoreboard()->outstanding(WaitCounterKind::X), 2u);
    track(cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
    track(std::array{0xbefe0080u}); // s_mov_b32 exec_lo, 0
    EXPECT_EQ(cu->xcnt_diagnostic_count(), dst == 30 ? 1u : 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx9NativeVmemOverwriteOrdersOnlyFlatVmemLanes) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint64_t shared : {0u, 0b0101u, 0b1111u}) {
      for (bool wait_lds : {false, true}) {
        SCOPED_TRACE(std::format("arch={} shared={} wait={}", static_cast<unsigned>(arch), shared,
                                 wait_lds));
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, shared);
        flat_load(2);
        if (wait_lds) {
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
        }
        TestMemoryLoad global(Operation::GLOBAL_LOAD_DWORD, MemoryAddressing::Global);
        ASSERT_NO_FATAL_FAILURE(global.initialize(2));
        track(global);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), shared && !wait_lds ? 1u : 0u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx9PartialOverwriteRetainsOtherFlatLanes) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna3));
  set_test_flat_domains(*cu, *wf, 0);
  flat_load(2);
  wf->set_exec(1);
  for (unsigned dst : {2u, 4u}) {
    TestMemoryLoad global(Operation::GLOBAL_LOAD_DWORD, MemoryAddressing::Global);
    ASSERT_NO_FATAL_FAILURE(global.initialize(dst));
    track(global);
  }
  auto &state = *wf->memory_wait_scoreboard();
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 3u);
  state.wait(WaitCounterKind::Load, 1);
  // The first native load is ready. The other lanes still hold the
  // original FLAT result, whose completion requires a full drain.
  state.access({RegClass::VGPR, 2, 1}, 1, 0xf, false);
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  state.access({RegClass::VGPR, 2, 1}, 2, 0xf, false);
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
}

TEST_F(MemoryWaitOrderingTest, PartialWaitRetiresFlatResultFromGfx10) {
  // A FLAT load, a younger load on the counter its lanes use, a wait that leaves
  // only the younger load outstanding, then a read of the FLAT result. LLVM
  // emits such waits from GFX10 on (hasFlatLgkmVMemCountInOrder), e.g. for
  // gfx1030:
  //   flat_load_dword v0, v[0:1]
  //   global_load_dword v1, v2, s[4:5]
  //   s_waitcnt vmcnt(1) lgkmcnt(0)
  //   v_add_nc_u32_e32 v0, 7, v0
  // CDNA1-4 are GFX9, where LLVM waits for zero after FLAT.
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4}) {
    for (bool lds_route : {false, true}) {
      SCOPED_TRACE(std::format("arch={} lds_route={}", static_cast<unsigned>(arch), lds_route));
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      set_test_flat_domains(*cu, *wf, lds_route ? 0b1111 : 0);
      constexpr uint8_t flat_dst = 2;
      constexpr uint8_t younger_dst = 3;
      flat_load(flat_dst);
      if (lds_route) {
        lds_load(younger_dst);
      } else {
        TestMemoryLoad global(Operation::GLOBAL_LOAD_DWORD, MemoryAddressing::Global);
        ASSERT_NO_FATAL_FAILURE(global.initialize(younger_dst));
        track(global);
      }
      auto &state = *wf->memory_wait_scoreboard();
      state.wait(lds_route ? WaitCounterKind::Ds : WaitCounterKind::Load, 1);
      state.wait(lds_route ? WaitCounterKind::Load : WaitCounterKind::Ds, 0);
      std::vector<MemoryWaitScoreboard::Hazard> hazards;
      state.bind(wf->pc, &hazards, [](void *p, const auto &hazard) {
        static_cast<decltype(hazards) *>(p)->push_back(hazard);
      });
      state.access({RegClass::VGPR, flat_dst, 1}, 0b1111, 0xf, false);
      const bool gfx9 = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
                        arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
      EXPECT_EQ(hazards.size(), gfx9 ? 1u : 0u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, ParameterLoadWritesZeroToTheFourthLaneOfActiveQuads) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    wf->set_exec(1);
    direct_load(/*parameter=*/true);
    auto &state = *wf->memory_wait_scoreboard();
    state.access({RegClass::VGPR, 2, 1}, 1u << 7, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    state.access({RegClass::VGPR, 2, 1}, 1u << 3, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, LdsDirectAndParameterResultsUseQualifiedWritebackOrder) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool first_parameter : {false, true}) {
      for (bool second_parameter : {false, true}) {
        for (bool wait : {false, true}) {
          SCOPED_TRACE(std::format("arch={} params={},{} wait={}", static_cast<unsigned>(arch),
                                   first_parameter, second_parameter, wait));
          ASSERT_NO_FATAL_FAILURE(setup(arch));
          direct_load(first_parameter);
          if (wait) {
            wf->memory_wait_scoreboard()->wait(WaitCounterKind::Exp, 0);
          }
          direct_load(second_parameter);
          EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, OrderedLdsOverwriteStillChecksAliasedAddressAndAtomicData) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool atomic : {false, true}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(
            std::format("arch={} atomic={} wait={}", static_cast<unsigned>(arch), atomic, wait));
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        lds_load();
        if (wait) {
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
        }
        set_test_flat_domains(*cu, *wf, 0b1111);
        for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
          cu->write_vgpr(wf->vgpr_alloc().base + 3, lane, 2);
        }
        flat_source_alias(atomic);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait ? 0u : 1u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, PartialOverwriteRetainsUncoveredLanesAndBytes) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool disjoint_lanes : {false, true}) {
      for (bool read_high : {false, true}) {
        SCOPED_TRACE(std::format("arch={} disjoint={} high={}", static_cast<unsigned>(arch),
                                 disjoint_lanes, read_high));
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, 0b1111);
        wf->set_exec(0b0011);
        lds_load();
        wf->set_exec(disjoint_lanes ? 0b0100 : 0b0001);
        flat_load_high();
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        auto &state = *wf->memory_wait_scoreboard();
        state.wait(WaitCounterKind::Ds, 1);
        if (read_high) {
          state.access({RegClass::VGPR, 2, 1}, disjoint_lanes ? 0b0100 : 0b0001, 0xc, false);
        } else {
          state.access({RegClass::VGPR, 2, 1}, 0b0011, 0x3, false);
        }
        // CDNA5 SRAM ECC makes the new result cover the entire DWORD.
        const bool pending = read_high || (arch == rocjitsu::IsaFamily::Cdna5 && !disjoint_lanes);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), pending ? 1u : 0u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, SameLanePartialOverwritePreservesLowBytesBeforeWait) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    set_test_flat_domains(*cu, *wf, 0b1111);
    wf->set_exec(0b0001);
    lds_load();
    flat_load_high();
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    // On RDNA the old low half must survive even though the new lanes cover it.
    // On CDNA5 the full-DWORD result itself keeps the low half pending.
    wf->memory_wait_scoreboard()->access({RegClass::VGPR, 2, 1}, 0b0001, 0x3, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx10SubvectorChecksOnlyActualScratchWrites) {
  for (const auto &[arch, opcode] :
       {std::pair{rocjitsu::IsaFamily::Rdna1, rdna1::kSSubvectorLoopBegin},
        std::pair{rocjitsu::IsaFamily::Rdna1, rdna1::kSSubvectorLoopEnd},
        std::pair{rocjitsu::IsaFamily::Rdna2, rdna2::kSSubvectorLoopBegin},
        std::pair{rocjitsu::IsaFamily::Rdna2, rdna2::kSSubvectorLoopEnd}}) {
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    auto decoder = Decoder::create(cu->arch());
    auto &state = wf->ensure_memory_wait_scoreboard();
    for (const uint8_t selector : {8, 106, 108, 124, 125}) {
      const auto words = arch == rocjitsu::IsaFamily::Rdna1
                             ? rdna1::build_sopk(opcode, {.sdst = selector})
                             : rdna2::build_sopk(opcode, {.sdst = selector});
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      for (const uint64_t raw_exec : {0ull, 1ull, 1ull << 32}) {
        for (const unsigned saved : {0u, 1u}) {
          for (const bool privileged : {false, true}) {
            wf->set_exec_raw(raw_exec);
            wf->debug_write_sgpr(8, saved);
            wf->set_ttmp(0, saved);
            wf->set_vcc_raw(saved);
            wf->set_m0(saved);
            wf->set_status_raw(privileged ? Wavefront::kStatusPrivMask : 0);
            // A read leaves this sentinel pending. Only a scratch overwrite can
            // trigger it here. For NULL, verify the unrelated M0 remains pending.
            const RegisterRef reg = selector == 8     ? RegisterRef{RegClass::SGPR, 8, 1}
                                    : selector == 106 ? RegisterRef{RegClass::VCC, 0, 1}
                                    : selector == 108 ? RegisterRef{RegClass::TTMP, 0, 1}
                                                      : RegisterRef{RegClass::M0, 0, 1};
            state.clear();
            state.add({state.issue(WaitCounterKind::X), 0x80, ~uint64_t{0}, reg, WaitCounterKind::X,
                       0xf});
            unsigned writes = 0;
            state.bind(0x100, &writes,
                       [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
            state.check_instruction(*decoded.value(), *wf);
            const bool writable = selector != 125 && (selector != 108 || privileged);
            const bool writes_scratch = opcode == rdna2::kSSubvectorLoopBegin
                                            ? raw_exec != 0
                                            : (raw_exec >> 32) == 0 && saved;
            EXPECT_EQ(writes, unsigned(writes_scratch && writable))
                << "selector=" << unsigned(selector) << " EXEC=" << raw_exec << " saved=" << saved
                << " privileged=" << privileged << " arch=" << static_cast<unsigned>(arch)
                << " opcode=" << opcode;
            state.access(reg, ~uint64_t{0}, 0xf, true);
            EXPECT_EQ(writes, 1u);
          }
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, DirectSourcesCoverCompleteTuplesAtTheAllocationBoundary) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  auto decoder = Decoder::create(cu->arch());
  auto &state = wf->ensure_memory_wait_scoreboard();
  auto check = [&](const auto &words, uint16_t first) {
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_TRUE(decoded.value()->flags() & DIRECT_REGISTER_ACCESSES);
    for (uint16_t reg = first - 1; reg < 32; ++reg) {
      state.clear();
      bool hazard = false;
      state.bind(0x200, &hazard, [](void *p, const auto &) { *static_cast<bool *>(p) = true; });
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 1,
                 {RegClass::VGPR, reg, 1},
                 WaitCounterKind::Load,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazard, reg >= first) << decoded.value()->mnemonic() << " v" << reg;
    }
  };
  check(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 256 + 31, .vdst = 0}), 31);
  check(cdna5::build_vop1(cdna5::kVCvtU32F64Vop1, {.src0 = 256 + 30, .vdst = 0}), 30);
  check(cdna5::build_vds(cdna5::kDsStoreB128Vds, {.addr = 0, .data0 = 28}), 28);
  check(cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p,
                           {.vdst = 0, .src0 = 256 + 24, .src1 = 256 + 8, .src2 = 256}),
        24);
}

TEST_F(MemoryWaitOrderingTest, GlobalMemoryChecksMixedAddressAndDataDependencies) {
  for (const auto arch : {IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    const auto check = scalar_hazard_checker(*wf);
    const auto load = rdna4::build_vglobal(rdna4::kGlobalLoadB128Vglobal, {.saddr = 4, .vdst = 8});
    const auto store = rdna4::build_vglobal(rdna4::kGlobalStoreB96Vglobal,
                                            {.saddr = kModernNullSelector, .vsrc = 8});
    auto decoder = Decoder::create(arch);
    for (const auto &words : {load, store}) {
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_TRUE(decoded.value()->flags() & EXPLICIT_REGISTER_ACCESSES);
    }
    check(load, {RegClass::SGPR, 5, 1}, true);
    check(load, {RegClass::SGPR, 7, 1}, false);
    check(load, {RegClass::VGPR, 1, 1}, false, WaitCounterKind::Load);
    check(load, {RegClass::VGPR, 11, 1}, true, WaitCounterKind::Ds);
    check(store, {RegClass::EXEC, 0, 1}, true);
    check(store, {RegClass::VGPR, 1, 1}, true, WaitCounterKind::Load);
    check(store, {RegClass::VGPR, 10, 1}, true, WaitCounterKind::Load);
    check(store, {RegClass::VGPR, 6, 1}, false, WaitCounterKind::Load);
    wf->halt();
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5BoundSourceChecksTheCurrentRegisterBank) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 1024));
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint16_t src) {
    return decoder->decode_window(
        cdna5::build_vop2(cdna5::kVAddNcU32Vop2, {.src0 = src, .vsrc1 = 2, .vdst = 0}));
  };
  wf->set_vgpr_msb_mode(1); // Source zero now names v260.
  auto add = decode(260);
  ASSERT_TRUE(add.succeeded());
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  for (uint16_t index : {4, 264}) {
    state.add({state.issue(WaitCounterKind::Load),
               0x100,
               1,
               {RegClass::VGPR, index, 1},
               WaitCounterKind::Load,
               0xf});
  }
  for (uint16_t src : {3, 208, 264}) {
    auto replacement = decode(src);
    ASSERT_TRUE(replacement.succeeded());
    ScopedOperandDelegate binding(*const_cast<Operand *>(add.value()->src_operand(0)),
                                  const_cast<Operand *>(replacement.value()->src_operand(0)));
    state.check_instruction(*add.value(), *wf);
    EXPECT_EQ(reports, src == 264 ? 1u : 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, BoundCubeIgnoresInactiveDppInputs) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  // No DPP destination lane participates, so Y and Z are unread.
  const std::array<uint32_t, 3> words = {0xd60c0004, 0x040a02fa, 0x00051100};
  auto decoded = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  wf->set_exec(1);
  auto &state = wf->ensure_memory_wait_scoreboard();
  uint64_t reported = 0;
  state.bind(0x200, &reported,
             [](void *p, const auto &hazard) { *static_cast<uint64_t *>(p) |= hazard.lanes; });
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             3,
             {RegClass::VGPR, 7, 1},
             WaitCounterKind::Load,
             0xf});
  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  cdna5::Operand input(32, cdna5::OperandType::OPR_VGPR, 7);
  ScopedOperandDelegate binding(*const_cast<Operand *>(decoded.value()->src_operand(1)), &input);
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reported, 0u);

  // In the first row, restrict writes to lane zero while both lanes are active.
  const std::array<uint32_t, 3> row = {0xd60c0004, 0x040a02fa, 0x1f040000};
  auto routed = Decoder::create(cu->arch())->decode_window(row);
  ASSERT_TRUE(routed.succeeded());
  ScopedOperandDelegate redirected(*const_cast<Operand *>(routed.value()->src_operand(1)), &input);
  wf->set_exec(3);
  wf->set_vgpr_write_mask(1);
  state.check_instruction(*routed.value(), *wf);
  EXPECT_EQ(reported, 1u);
}

TEST_F(MemoryWaitOrderingTest, CustomCubeBackendKeepsPendingInputs) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  wf->set_exec(3);
  wf->set_vgpr_write_mask(1);
  const auto backend = cdna5::execution_backend();
  IsaDecoder<cdna5::Isa> decoder(&backend);
  const auto plain =
      cdna5::build_vop3(cdna5::kVCubeidF32Vop3, {.vdst = 4, .src0 = 256, .src1 = 257, .src2 = 258});
  const std::array<uint32_t, 3> inactive = {0xd60c0004, 0x040a02fa, 0x00051100};
  const std::array<std::span<const uint32_t>, 2> encodings{plain, inactive};
  auto &state = wf->ensure_memory_wait_scoreboard();
  uint64_t reported = 0;
  for (const auto words : encodings) {
    auto decoded = decoder.decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_FALSE(decoded.value()->has_builtin_operands(cu->arch()));
    // A custom backend can read Y in both active lanes even with no DPP destination.
    reported = 0;
    state.clear();
    state.bind(0x200, &reported,
               [](void *p, const auto &h) { *static_cast<uint64_t *>(p) |= h.lanes; });
    state.add({state.issue(WaitCounterKind::Load),
               0x100,
               3,
               {RegClass::VGPR, 1, 1},
               WaitCounterKind::Load,
               0xf});
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(reported, 3u);
  }
}

class BroadcastInput final : public Operand {
public:
  BroadcastInput() : Operand(32, 1) {
    is_vgpr_ = true;
    initialize_vgpr_reference(1);
  }
  bool execution_backend_available() const override { return !delegate(); }
  bool supports_bulk_access() const override { return true; }
  mutable unsigned reads = 0;

private:
  std::optional<uint32_t> vgpr_base_impl(const Wavefront &wave) const override {
    return wave.vgpr_alloc().base + 1;
  }
  uint32_t read_lane(const Wavefront &wave, uint32_t) const override {
    ++reads;
    return RegisterAccess(wave).read_vgpr(*vgpr_base_impl(wave), 0);
  }
};

TEST_F(MemoryWaitOrderingTest, CubeAndFmacRespectBroadcastInputs) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  auto &state = wf->ensure_memory_wait_scoreboard();
  uint64_t reported = 0;
  struct Case {
    uint16_t opcode;
    uint16_t y;
    uint16_t z;
    uint64_t exec;
    uint64_t pending;
  };
  // Lane one consumes lane zero of v1. Preserve the pending lane-zero check
  // and do not infer a lane-one read from the delegate's VGPR selector.
  constexpr Case cases[] = {
      {cdna5::kVCubeidF32Vop3, 257, 258, 3, 1},
      {cdna5::kVCubeidF32Vop3, 259, 258, 3, 2},
      {cdna5::kVFmacF32Vop3, 259, 0, 2, 2},
  };
  for (const auto &c : cases) {
    const auto words =
        cdna5::build_vop3(c.opcode, {.vdst = 4, .src0 = 256, .src1 = c.y, .src2 = c.z});
    auto decoded = Decoder::create(cu->arch())->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    wf->set_exec(c.exec);
    wf->set_vgpr_write_mask(2);
    BroadcastInput input;
    auto &source = *const_cast<Operand *>(decoded.value()->src_operand(1));
    ScopedOperandDelegate binding(source, &input);
    reported = 0;
    state.clear();
    state.bind(0x200, &reported,
               [](void *p, const auto &h) { *static_cast<uint64_t *>(p) |= h.lanes; });
    state.add({state.issue(WaitCounterKind::Load),
               0x100,
               c.pending,
               {RegClass::VGPR, 1, 1},
               WaitCounterKind::Load,
               0xf});
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(reported, c.pending & 1);
    EXPECT_EQ(input.reads, 0u);
    ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
    EXPECT_GT(input.reads, 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, BankedCustomHintKeepsTheDecodedRegisterCheck) {
  class HintedSource final : public Operand {
  public:
    HintedSource() : Operand(32, 259) {
      is_vgpr_ = true;
      initialize_vgpr_reference(3);
    }
    bool execution_backend_available() const override { return true; }
    uint32_t read_lane(const Wavefront &wave, uint32_t lane) const override {
      return RegisterAccess(wave).read_vgpr(wave.vgpr_alloc().base + 3, lane);
    }
  } source;
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 320));
  wf->set_exec(1);
  ASSERT_NO_FATAL_FAILURE(lds_load(0));
  wf->set_vgpr_msb_mode(1); // SRC0 selects v256. The provider reads v3.
  const auto words = cdna5::build_vop2(cdna5::kVMulF32Vop2, {.src0 = 256, .vsrc1 = 4, .vdst = 1});
  auto decoded = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  ScopedOperandDelegate binding(*const_cast<Operand *>(decoded.value()->src_operand(0)), &source);
  const auto base = wf->vgpr_alloc().base;
  cu->write_vgpr(base + 3, 0, 0x40000000);
  cu->write_vgpr(base + 4, 0, 0x3f800000);
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reports, 0u);
  ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
  EXPECT_EQ(cu->read_vgpr(base + 1, 0), 0x40000000u);
}

TEST_F(MemoryWaitOrderingTest, MissingBackendKeepsTheOriginalVectorCheck) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5));
  wf->set_exec(1);
  ASSERT_NO_FATAL_FAILURE(lds_load(3));
  const auto words =
      cdna5::build_vop3(cdna5::kVCndmaskB32Vop3, {.vdst = 8, .src0 = 256, .src1 = 260, .src2 = 6});
  auto decoded = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  auto &inst = *decoded.value();
  ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
  cdna5::Operand input(32, cdna5::OperandType::OPR_VGPR, 3);
  ScopedOperandDelegate redirect(*const_cast<Operand *>(inst.src_operand(0)), &input);
  auto missing = [] {
    ScopedIsaExecutionBackend model_only(nullptr);
    return cdna5::Operand(32, cdna5::OperandType::OPR_VGPR, 6);
  }();
  cu->write_sgpr(wf->sgpr_alloc().base + 6, 0);
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  // Either the unselected source or the destination can reject the entire operation.
  for (const Operand *op : {inst.src_operand(1), inst.dst_operand(0)}) {
    ScopedOperandDelegate binding(*const_cast<Operand *>(op), &missing);
    state.check_instruction(inst, *wf);
    ASSERT_EQ(reports, 0u);
    ASSERT_TRUE(cu->execute_instruction(&inst, *wf).failed());
    EXPECT_EQ(wf->instruction_execution_error(),
              InstructionExecutionError::MissingExecutionBackend);
  }
  state.check_instruction(inst, *wf);
  EXPECT_EQ(reports, 1u);
  EXPECT_TRUE(cu->execute_instruction(&inst, *wf).succeeded());
}

TEST_F(MemoryWaitOrderingTest, SparseModelOnlyInputKeepsTheOriginalVectorCheck) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  ASSERT_NO_FATAL_FAILURE(lds_load(7));
  const auto words = cdna5::build_vop3p(cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p,
                                        {.vdst = 0, .src0 = 264, .src1 = 272, .src2 = 288});
  auto decoded = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  auto &inst = *decoded.value();
  IsaDecoder<cdna5::Isa> model;
  auto unavailable = model.decode_window(words);
  ASSERT_TRUE(unavailable.succeeded());
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  {
    ScopedOperandDelegate binding(*const_cast<Operand *>(inst.src_operand(0)),
                                  const_cast<Operand *>(unavailable.value()->src_operand(0)));
    state.check_instruction(inst, *wf);
    EXPECT_EQ(reports, 0u);
    ASSERT_TRUE(cu->execute_instruction(&inst, *wf).failed());
    EXPECT_EQ(wf->instruction_execution_error(),
              InstructionExecutionError::MissingExecutionBackend);
  }
  // Only the executable binding consumes the upper word of the accumulator.
  state.check_instruction(inst, *wf);
  EXPECT_GT(reports, 0u);
}

TEST_F(MemoryWaitOrderingTest, RedirectedStrictInputMatchesTheEncodedSource) {
  for (auto semantics :
       {ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    for (bool redirected : {false, true}) {
      ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 32, 128, semantics));
      wf->set_exec(1);
      ASSERT_NO_FATAL_FAILURE(lds_load(3));
      const auto words = cdna5::build_vop2(
          cdna5::kVMulF32Vop2, {.src0 = uint16_t(redirected ? 256 : 259), .vsrc1 = 2, .vdst = 1});
      auto decoded = Decoder::create(cu->arch())->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      auto &inst = *decoded.value();
      ScopedIsaExecutionBackend backend(&cdna5::execution_backend());
      cdna5::Operand input(32, cdna5::OperandType::OPR_VGPR, 3);
      ScopedOperandDelegate binding(*const_cast<Operand *>(inst.src_operand(0)),
                                    redirected ? &input : nullptr);
      auto &state = wf->ensure_memory_wait_scoreboard();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      // Both forms name v3. The wait check precedes arithmetic policy rejection.
      state.check_instruction(inst, *wf);
      EXPECT_EQ(reports, 1u);
      ASSERT_TRUE(cu->execute_instruction(&inst, *wf).failed());
      EXPECT_EQ(wf->instruction_execution_error(),
                InstructionExecutionError::UnsupportedOperandValue);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, UnallocatedScalarConditionKeepsTheOriginalVectorCheck) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna4, false, 32, 32));
  ASSERT_EQ(wf->wf_size(), 64u);
  wf->set_exec(1ull << 32);
  ASSERT_NO_FATAL_FAILURE(lds_load(3));
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint16_t src, uint16_t mask) {
    return decoder->decode_window(cdna4::build_vop3(
        cdna4::kVCndmaskB32Vop3, {.vdst = 8, .src0 = src, .src1 = 260, .src2 = mask}));
  };
  auto input = decode(259, 0);
  ASSERT_TRUE(input.succeeded());
  const auto vb = wf->vgpr_alloc().base;
  cu->write_vgpr(vb + 3, 32, 11);
  cu->write_vgpr(vb + 4, 32, 22);
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  for (bool allocated : {false, true}) {
    auto decoded = decode(256, allocated ? 0 : 96);
    ASSERT_TRUE(decoded.succeeded());
    const auto &inst = *decoded.value();
    ScopedOperandDelegate binding(*const_cast<Operand *>(inst.src_operand(0)),
                                  const_cast<Operand *>(input.value()->src_operand(0)));
    // The unallocated condition aliases s[0:1]. Lane 32 selects v4, leaving v3 unread.
    cu->write_sgpr(wf->sgpr_alloc().base, 0);
    cu->write_sgpr(wf->sgpr_alloc().base + 1, allocated ? 0u : 1u);
    state.check_instruction(inst, *wf);
    EXPECT_EQ(reports, allocated ? 1u : 0u);
    ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
    EXPECT_EQ(cu->read_vgpr(vb + 8, 32), allocated ? 11u : 22u);
  }
}

TEST_F(MemoryWaitOrderingTest, CrossingScalarPairKeepsTheOriginalVectorCheck) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna4));
  wf->set_exec((1ull << 40) | (1ull << 8));
  ASSERT_NO_FATAL_FAILURE(lds_load(6));
  wf->set_m0(1u << 8);
  wf->set_vcc(1ull << 40);
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint16_t src, uint16_t mask) {
    return decoder->decode_window(cdna4::build_vop3(
        cdna4::kVCndmaskB32Vop3, {.vdst = 8, .src0 = 256, .src1 = src, .src2 = mask}));
  };
  auto input = decode(262, 0);
  ASSERT_TRUE(input.succeeded());
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  // VCC_HI and TTMP15 cannot start a pair. VCC_LO selects v6 on lane 40.
  for (uint16_t selector : {107, 123, 106}) {
    SCOPED_TRACE(selector);
    auto decoded = decode(260, selector);
    ASSERT_TRUE(decoded.succeeded());
    const auto &inst = *decoded.value();
    ScopedOperandDelegate binding(*const_cast<Operand *>(inst.src_operand(1)),
                                  const_cast<Operand *>(input.value()->src_operand(1)));
    state.check_instruction(inst, *wf);
    EXPECT_EQ(reports, selector == 106 ? 1u : 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, Wave32VccHighConditionSelectsTheRedirectedSource) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Rdna4));
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec(1u << 8);
  ASSERT_NO_FATAL_FAILURE(lds_load(6));
  wf->set_vcc_raw(1ull << 40);
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint16_t src) {
    return decoder->decode_window(rdna4::build_vop3(
        rdna4::kVCndmaskB32Vop3, {.vdst = 8, .src0 = 256, .src1 = src, .src2 = 107}));
  };
  auto decoded = decode(260);
  auto input = decode(262);
  ASSERT_TRUE(decoded.succeeded() && input.succeeded());
  ScopedOperandDelegate binding(*const_cast<Operand *>(decoded.value()->src_operand(1)),
                                const_cast<Operand *>(input.value()->src_operand(1)));
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.check_instruction(*decoded.value(), *wf);
  EXPECT_EQ(reports, 1u);
  const auto vb = wf->vgpr_alloc().base;
  cu->write_vgpr(vb + 6, 8, 42);
  ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
  EXPECT_EQ(cu->read_vgpr(vb + 8, 8), 42u);
}

TEST_F(MemoryWaitOrderingTest, Rdna4GlobalStoreIgnoresAnUnreadBoundAddress) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Rdna4));
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint8_t addr) {
    return decoder->decode_window(rdna4::build_vglobal(
        rdna4::kGlobalStoreB32Vglobal, {.saddr = kModernNullSelector, .vsrc = 8, .vaddr = addr}));
  };
  auto store = decode(2);
  auto replacement = decode(4);
  ASSERT_TRUE(store.succeeded() && replacement.succeeded());
  auto &state = wf->ensure_memory_wait_scoreboard();
  unsigned reports = 0;
  state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
  state.add({state.issue(WaitCounterKind::Load),
             0x100,
             1,
             {RegClass::VGPR, 4, 1},
             WaitCounterKind::Load,
             0xf});
  ScopedOperandDelegate binding(*const_cast<Operand *>(store.value()->src_operand(0)),
                                const_cast<Operand *>(replacement.value()->src_operand(0)));
  state.check_instruction(*store.value(), *wf);
  EXPECT_EQ(reports, 0u);
  state.check_instruction(*replacement.value(), *wf);
  EXPECT_EQ(reports, 1u);
}

TEST_F(MemoryWaitOrderingTest, Cdna5GlobalOperandsUseIndependentRegisterBanks) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 1024));
  wf->set_vgpr_msb_mode(0xc9); // SRC0 bank 1, SRC1 bank 2, DST bank 3.
  const auto check = scalar_hazard_checker(*wf, false);
  const auto load = cdna5::build_vglobal(cdna5::kGlobalLoadB128Vglobal,
                                         {.saddr = kModernNullSelector, .vdst = 0, .vaddr = 0});
  check(load, {RegClass::VGPR, 257, 1}, true, WaitCounterKind::Ds);
  check(load, {RegClass::VGPR, 771, 1}, true, WaitCounterKind::Ds);
  check(load, {RegClass::VGPR, 0, 1}, false, WaitCounterKind::Ds);
  const auto store =
      cdna5::build_vglobal(cdna5::kGlobalStoreB96Vglobal, {.saddr = 2, .vsrc = 0, .vaddr = 0});
  check(store, {RegClass::SGPR, 3, 1}, true);
  check(store, {RegClass::VGPR, 256, 1}, true, WaitCounterKind::Load);
  check(store, {RegClass::VGPR, 257, 1}, false, WaitCounterKind::Load);
  check(store, {RegClass::VGPR, 514, 1}, true, WaitCounterKind::Load);
}

TEST_F(MemoryWaitOrderingTest, PairedDsWriteIgnoresSecondSourceOnlyForEqualOffsets) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Rdna2));
  auto decoder = Decoder::create(cu->arch());
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (uint8_t offset : {0, 1}) {
    const auto words = rdna2::build_ds(rdna2::kDsWrite2B32,
                                       {.offset1 = offset, .addr = 1, .data0 = 2, .data1 = 3});
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_TRUE(decoded.value()->flags() & DIRECT_REGISTER_ACCESSES);
    for (uint16_t reg : {1, 2, 3, 4}) {
      state.clear();
      bool hazard = false;
      state.bind(0x200, &hazard, [](void *p, const auto &) { *static_cast<bool *>(p) = true; });
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 1,
                 {RegClass::VGPR, reg, 1},
                 WaitCounterKind::Load,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazard, reg < 3 || (reg == 3 && offset)) << "v" << reg;
    }
  }
}

TEST_F(MemoryWaitOrderingTest, GdsSourceLocksSurvivePartialWaitsAndDebuggerReplay) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna2));
  auto &state = wf->ensure_memory_wait_scoreboard();
  auto words = rdna2::build_ds(rdna2::kDsWrite2B32,
                               {.offset1 = 1, .gds = 1, .addr = 1, .data0 = 2, .data1 = 3});
  for (unsigned i = 0; i < 1100; ++i) {
    track(words);
    state.wait(WaitCounterKind::Ds, 0);
  }
  // The same three source VGPRs and EXEC remain locked, regardless of loop length.
  ASSERT_EQ(state.events().size(), 4u);
  const auto previous = state.issue_snapshot();
  const uint64_t pc = wf->pc;
  track(words);
  ASSERT_TRUE(state.cancel_last_issue(pc, previous));
  ASSERT_EQ(state.events().size(), 4u);
  EXPECT_EQ(state.issue_snapshot(), previous);
  state.wait(WaitCounterKind::Exp, 1);
  const auto restored = state.events();
  for (const auto &source : restored) {
    EXPECT_EQ(source.pc, pc - 8);
    state.access(source.reg, source.lanes, 0xf, /*write=*/false);
  }
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  state.access({RegClass::VGPR, 2, 1}, 0b10000, 0xf, /*write=*/true);
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  state.access({RegClass::VGPR, 2, 1}, 0b0001, 0xf, /*write=*/true);
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  state.wait(WaitCounterKind::Exp, 0);
  EXPECT_TRUE(state.empty());
}

TEST_F(MemoryWaitOrderingTest, GdsAliasedSourceAndResultKeepIndependentLifetimes) {
  for (bool wait_result : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna2));
    track(rdna2::build_ds(rdna2::kDsReadB32, {.gds = 1, .addr = 2, .vdst = 2}));
    auto &state = *wf->memory_wait_scoreboard();
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    state.wait(wait_result ? WaitCounterKind::Ds : WaitCounterKind::Exp, 0);
    state.access({RegClass::VGPR, 2, 1}, 1, 0xf, /*write=*/false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait_result ? 0u : 1u);
    state.access({RegClass::VGPR, 2, 1}, 1, 0xf, /*write=*/true);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, GwsReadsAndLocksOnlyTheFirstActiveSourceLane) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    for (unsigned producer_lane : {1u, 3u}) {
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      wf->set_exec(uint64_t{1} << producer_lane);
      track(rdna2::build_ds(rdna2::kDsReadB32, {.addr = 0, .vdst = 2}));
      wf->set_exec(0b1010);
      track(rdna2::build_ds(rdna2::kDsGwsInitDs, {.gds = 1, .addr = 2}));
      const auto elected_hazards = producer_lane == 1 ? 1u : 0u;
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), elected_hazards);
      auto &state = *wf->memory_wait_scoreboard();
      state.wait(WaitCounterKind::Ds, 0);
      state.access({RegClass::VGPR, 2, 1}, 0b1000, 0xf, /*write=*/true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), elected_hazards);
      state.access({RegClass::VGPR, 2, 1}, 0b0010, 0xf, /*write=*/true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), elected_hazards + 1);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, GdsResultDoesNotShareFlatLdsWriteOrder) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool wait : {false, true}) {
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(wait);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      if (arch == rocjitsu::IsaFamily::Rdna3) {
        track(rdna3::build_ds(rdna3::kDsLoadB32Ds, {.gds = 1, .addr = 0, .vdst = 2}));
      } else {
        track(rdna3_5::build_ds(rdna3_5::kDsLoadB32Ds, {.gds = 1, .addr = 0, .vdst = 2}));
      }
      if (wait) {
        wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
      }
      set_test_flat_domains(*cu, *wf, 0b1111);
      flat_load();
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait ? 0u : 1u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, OnlyIssuedShaderExportsHoldSourcesUntilTheExportWait) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4;
    const auto export_words = gfx12
                                  ? rdna4::build_vexport({.en = 1, .tgt = 0, .done = 1, .vsrc0 = 2})
                                  : rdna3_5::build_exp({.en = 1, .tgt = 0, .done = 1, .vsrc0 = 2});
    const auto wait = gfx12 ? rdna4::build_sopp(rdna4::kSWaitExpcntSopp)
                            : rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp, {.simm16 = 0xfff0});
    for (bool skip : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << " skip=" << skip << " waited=" << waited);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        wf->set_exec(1);
        wf->set_status_raw(wf->status_raw() | (1u << 8) | (skip ? 1u << 18 : 0));
        const auto pc = wf->pc;
        memory.write32(pc, export_words[0]);
        memory.write32(pc + 4, export_words[1]);
        if (waited) {
          memory.write32(pc + 8, wait[0]);
        }
        const auto overwrite = pc + 8 + (waited ? 4 : 0);
        const auto move =
            gfx12 ? rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = 128, .vdst = 2})
                  : rdna3_5::build_vop1(rdna3_5::kVMovB32Vop1, {.src0 = 128, .vdst = 2});
        memory.write32(overwrite, move[0]);
        cu->step();
        ASSERT_EQ(wf->pc, pc + 8);
        EXPECT_EQ(wf->shader_exports().size(), skip ? 0u : 1u);
        EXPECT_EQ(wf->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Exp),
                  skip ? 0u : 1u);
        if (waited) {
          cu->step();
        }
        cu->step();
        ASSERT_EQ(wf->pc, overwrite + 4);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), !skip && !waited ? 1u : 0u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Rdna4PartialExportWaitObservesTheTargetCompletionFamily) {
  struct Case {
    std::array<uint8_t, 3> targets;
    bool first_can_remain_pending;
  };
  constexpr Case cases[]{
      {{2, 3, 4}, false},    // Ordinary colors
      {{8, 2, 4}, false},    // Depth shares the MRT family
      {{2, 21, 22}, true},   // Dual-source blend has its own family
      {{12, 13, 14}, false}, // Position exports
  };
  for (const uint16_t threshold : {0u, 2u}) {
    for (const auto &[targets, first_can_remain_pending] : cases) {
      SCOPED_TRACE(testing::Message() << "threshold=" << threshold << " first target="
                                      << +targets[0] << " next=" << +targets[1]);
      ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna4));
      wf->set_status_raw(wf->status_raw() | (1u << 8));
      auto pc = wf->pc;
      for (uint8_t i = 0; i < targets.size(); ++i) {
        const auto words = rdna4::build_vexport(
            {.en = 1, .tgt = targets[i], .done = i == 2, .vsrc0 = static_cast<uint8_t>(2 + i)});
        memory.write32(pc, words[0]);
        memory.write32(pc + 4, words[1]);
        pc += 8;
      }
      memory.write32(pc, rdna4::build_sopp(rdna4::kSWaitExpcntSopp, {.simm16 = threshold})[0]);
      memory.write32(pc + 4, rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = 128, .vdst = 2})[0]);
      for (unsigned i = 0; i < 5; ++i) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, pc + 8);
      ASSERT_EQ(wf->shader_exports().size(), 3u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(),
                first_can_remain_pending && threshold ? 1u : 0u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, InterleavedExportsDoNotBreakDirectLdsWriteOrder) {
  using namespace waitcheck_detail;
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    direct_load(/*parameter=*/false);
    auto &state = *wf->memory_wait_scoreboard();
    state.issue(ClassifiedEvent{WaitCounterKind::Exp, WaitEventKind::Export}, cu->arch());
    direct_load(/*parameter=*/true);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    state.wait(WaitCounterKind::Exp, 1);
    state.access({RegClass::VGPR, 2, 1}, 0b1111, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, FlatAndGlobalStoresShareCompletionOrderForReplay) {
  for (bool flat_first : {false, true}) {
    for (uint64_t shared_lanes : {0u, 0b0101u, 0b1111u}) {
      for (unsigned threshold : {0u, 1u, 2u}) {
        SCOPED_TRACE(std::format("flat_first={} shared={} threshold={}", flat_first, shared_lanes,
                                 threshold));
        ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, /*replay=*/true));
        wf->set_mode_raw(wf->mode_raw() | (1u << 25));
        set_test_flat_domains(*cu, *wf, flat_first ? shared_lanes : 0);
        for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
          cu->write_vgpr(wf->vgpr_alloc().base + 4, lane, 0);
          cu->write_vgpr(wf->vgpr_alloc().base + 5, lane,
                         !flat_first && (shared_lanes & (uint64_t{1} << lane)) ? 2 : 8);
        }
        for (unsigned i = 0; i < 2; ++i) {
          const uint8_t address = i ? 4 : 0;
          if (flat_first != static_cast<bool>(i)) {
            track(cdna5::build_vflat(cdna5::kFlatStoreB32Vflat,
                                     {.saddr = kModernNullSelector, .vsrc = 8, .vaddr = address}));
          } else {
            track(
                cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                     {.saddr = kModernNullSelector, .vsrc = 8, .vaddr = address}));
          }
        }
        auto &state = *wf->memory_wait_scoreboard();
        ASSERT_EQ(state.outstanding(WaitCounterKind::X), 2u);
        state.wait(WaitCounterKind::Store, threshold);
        state.access({RegClass::VGPR, 0, 2}, 1, 0xf, true);
        // An LDS-only FLAT allocates a STORE position. When it follows the
        // global store, that position proves the older global translation
        // complete at STORE=1. Its own replay sources follow the DS return.
        const bool translated =
            threshold == 0 || (threshold == 1 && (!flat_first || shared_lanes != 0b1111));
        EXPECT_EQ(cu->xcnt_diagnostic_count(), translated ? 0u : 1u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, DirectAndIndexedLdsKeepIndependentWritebackOrder) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool direct_first : {false, true}) {
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(direct_first);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      for (unsigned i = 0; i < 2; ++i) {
        if (direct_first != static_cast<bool>(i)) {
          direct_load(/*parameter=*/false);
        } else {
          lds_load();
        }
      }
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
    }
  }
}

TEST(MemoryWaitExecutionTest, IncomingFlatOverwriteUsesItsOwnOrderingAndRoutedLanes) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3}) {
    for (uint64_t shared_lanes : {0u, 0b0101u, 0b1111u}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(shared_lanes);
        SCOPED_TRACE(wait);
        GpuMemory memory("flat_overwrite_memory");
        L2Cache l2("flat_overwrite_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "flat_overwrite_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(0b1111);
        set_test_flat_domains(*cu, *wf, shared_lanes);
        for (bool flat : {false, true}) {
          TestMemoryLoad inst(flat ? Operation::FLAT_LOAD_DWORD : Operation::GLOBAL_LOAD_DWORD,
                              flat ? MemoryAddressing::Flat : MemoryAddressing::Global);
          ASSERT_NO_FATAL_FAILURE(inst.initialize(2));
          if (flat && wait) {
            wf->memory_wait_scoreboard()->wait(WaitCounterKind::Load, 0);
          }
          wf->ensure_memory_wait_scoreboard().check_instruction(inst, *wf);
          cu->track_memory_wait(inst, *wf);
          wf->pc += 8;
        }
        const bool ordered_global = arch == rocjitsu::IsaFamily::Rdna3 && !shared_lanes;
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait || ordered_global ? 0u : 1u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx12LoadDestinationsUseTheirActualWidth) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool overlap : {false, true}) {
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(overlap);
      GpuMemory memory("load_width_memory");
      L2Cache l2("load_width_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "load_width_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      auto decoder = Decoder::create(arch);
      auto &state = wf->ensure_memory_wait_scoreboard();
      for (bool second : {false, true}) {
        // RADV's vkQuake shader loads RGBA into v[4:7], then R into v3.
        // gfx1250 has tensor VIMAGE operations rather than image_load; use
        // its corresponding four-word and one/two-word buffer loads.
        const uint8_t data = second ? 3 : 4;
        const uint8_t mask = second ? (overlap ? 3 : 1) : 15;
        const auto words =
            arch == rocjitsu::IsaFamily::Rdna4
                ? rdna4::build_vimage(rdna4::kImageLoadVimage,
                                      {.dim = 5,
                                       .dmask = mask,
                                       .vdata = data,
                                       .rsrc = static_cast<uint16_t>(second ? 8 : 0),
                                       .vaddr0 = 3,
                                       .vaddr1 = 0,
                                       .vaddr2 = 2})
                : cdna5::build_vbuffer(second ? (overlap ? cdna5::kBufferLoadB64Vbuffer
                                                         : cdna5::kBufferLoadB32Vbuffer)
                                              : cdna5::kBufferLoadB128Vbuffer,
                                       {.vdata = data});
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        EXPECT_EQ(decoded.value()->dst_operand(0)->size_bits(), second ? (overlap ? 64 : 32) : 128);
        state.check_instruction(*decoded.value(), *wf);
        cu->track_memory_wait(*decoded.value(), *wf);
        wf->pc += 12;
      }
      // A genuine overlapping destination still needs a wait on both gfx12
      // targets: counter order does not imply ordered VGPR writeback.
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), overlap ? 1u : 0u);
      if (!overlap) {
        state.wait(WaitCounterKind::Load, 1);
        state.access({RegClass::VGPR, 4, 4}, 1, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        state.access({RegClass::VGPR, 3, 1}, 1, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, LegacyImageOverwritesCheckTheIncomingCompletionClass) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                    rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (const auto &[first, second] :
         {std::pair{Operation::GLOBAL_LOAD_DWORD, Operation::IMAGE_SAMPLE},
          {Operation::GLOBAL_LOAD_DWORD, Operation::IMAGE_BVH_INTERSECT_RAY},
          {Operation::IMAGE_SAMPLE, Operation::GLOBAL_LOAD_DWORD},
          {Operation::IMAGE_SAMPLE, Operation::IMAGE_BVH_INTERSECT_RAY},
          {Operation::IMAGE_SAMPLE, Operation::IMAGE_SAMPLE},
          {Operation::IMAGE_SAMPLE_L, Operation::IMAGE_SAMPLE_LZ},
          {Operation::IMAGE_SAMPLE_B, Operation::IMAGE_SAMPLE_L},
          {Operation::IMAGE_SAMPLE_LZ, Operation::IMAGE_SAMPLE_B},
          {Operation::IMAGE_SAMPLE_B, Operation::IMAGE_SAMPLE_B},
          {Operation::GLOBAL_LOAD_DWORD, Operation::GLOBAL_LOAD_DWORD}}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(static_cast<unsigned>(first));
        SCOPED_TRACE(static_cast<unsigned>(second));
        SCOPED_TRACE(wait);
        GpuMemory memory("image_overwrite_memory");
        L2Cache l2("image_overwrite_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu, "image_overwrite_cu",
                                                                        config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(1);
        // Exercise the runtime tracking path with decoded destinations; this
        // does not depend on functional support for image sampling or BVH.
        auto track = [&](Operation operation, unsigned reg) {
          const bool global = operation == Operation::GLOBAL_LOAD_DWORD;
          const MemoryKind kind = global ? MemoryKind::Load
                                  : operation != Operation::IMAGE_BVH_INTERSECT_RAY
                                      ? MemoryKind::Sample
                                      : MemoryKind::Bvh;
          TestMemoryLoad inst(operation,
                              global ? MemoryAddressing::Global : MemoryAddressing::Image, kind);
          ASSERT_NO_FATAL_FAILURE(inst.initialize(reg));
          wf->ensure_memory_wait_scoreboard().check_instruction(inst, *wf);
          cu->track_memory_wait(inst, *wf);
          wf->pc += 8;
        };
        // An unrelated load makes the image/image control a mixed counter.
        ASSERT_NO_FATAL_FAILURE(track(Operation::GLOBAL_LOAD_DWORD, 3));
        ASSERT_NO_FATAL_FAILURE(track(first, 2));
        if (wait) {
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Load, 0);
        }
        ASSERT_NO_FATAL_FAILURE(track(second, 2));
        const auto sampled = [](Operation op) {
          return op == Operation::IMAGE_SAMPLE || op == Operation::IMAGE_SAMPLE_L ||
                 op == Operation::IMAGE_SAMPLE_LZ || op == Operation::IMAGE_SAMPLE_B;
        };
        const auto eligible = [&](Operation op) {
          return arch == rocjitsu::IsaFamily::Rdna3_5 &&
                 (op == Operation::IMAGE_SAMPLE || op == Operation::IMAGE_SAMPLE_L ||
                  op == Operation::IMAGE_SAMPLE_LZ);
        };
        const bool same_class = (first == second || (sampled(first) && sampled(second))) &&
                                !eligible(first) && !eligible(second);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait || same_class ? 0u : 1u);
      }
    }
  }
}

// ds_load_u16 v2, v0, or the D16_HI form that writes only the high half of v2.
std::array<uint32_t, 2> ds_load_u16_words(rocjitsu::IsaFamily arch, bool high, bool gds) {
  const uint8_t gds_bit = gds ? 1 : 0;
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::build_ds(high ? cdna1::kDsReadU16D16HiDs : cdna1::kDsReadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::build_ds(high ? cdna2::kDsReadU16D16HiDs : cdna2::kDsReadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::build_ds(high ? cdna3::kDsReadU16D16HiDs : cdna3::kDsReadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::build_ds(high ? cdna4::kDsReadU16D16HiDs : cdna4::kDsReadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::build_ds(high ? rdna1::kDsReadU16D16HiDs : rdna1::kDsReadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::build_ds(high ? rdna2::kDsReadU16D16HiDs : rdna2::kDsReadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::build_ds(high ? rdna3::kDsLoadU16D16HiDs : rdna3::kDsLoadU16Ds,
                           {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::build_ds(high ? rdna3_5::kDsLoadU16D16HiDs : rdna3_5::kDsLoadU16Ds,
                             {.gds = gds_bit, .vdst = 2});
  case rocjitsu::IsaFamily::Rdna4:
    EXPECT_FALSE(gds) << "GFX12 has no GDS";
    return rdna4::build_vds(high ? rdna4::kDsLoadU16D16HiVds : rdna4::kDsLoadU16Vds, {.vdst = 2});
  case rocjitsu::IsaFamily::Cdna5:
    EXPECT_FALSE(gds) << "GFX12 has no GDS";
    return cdna5::build_vds(high ? cdna5::kDsLoadU16D16HiVds : cdna5::kDsLoadU16Vds, {.vdst = 2});
  default:
    ADD_FAILURE() << "no DS encoding for arch " << arch;
    return {};
  }
}

TEST(MemoryWaitExecutionTest, LdsLoadsOverwriteInIssueOrder) {
  // Packing two 16-bit LDS values into one register needs no wait between the
  // loads. GDS and VMEM results are not ordered with LDS.
  enum class Sequence { LdsThenLds, LdsThenGlobal, GdsThenLds, LdsThenGds };
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4}) {
    for (auto sequence : {Sequence::LdsThenLds, Sequence::LdsThenGlobal, Sequence::GdsThenLds,
                          Sequence::LdsThenGds}) {
      for (bool wait : {false, true}) {
        const bool gds_first = sequence == Sequence::GdsThenLds;
        const bool gds_second = sequence == Sequence::LdsThenGds;
        const bool has_gds = arch != rocjitsu::IsaFamily::Cdna4 &&
                             arch != rocjitsu::IsaFamily::Cdna5 &&
                             arch != rocjitsu::IsaFamily::Rdna4;
        if ((gds_first || gds_second) && !has_gds) {
          continue;
        }
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(static_cast<int>(sequence));
        SCOPED_TRACE(wait);
        GpuMemory memory("lds_overwrite_memory");
        L2Cache l2("lds_overwrite_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "lds_overwrite_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(1);
        auto decoder = Decoder::create(arch);
        auto &state = wf->ensure_memory_wait_scoreboard();
        auto track = [&](Instruction &inst) {
          state.check_instruction(inst, *wf);
          cu->track_memory_wait(inst, *wf);
          wf->pc += 8;
        };
        auto ds_load = [&](bool high, bool gds) -> std::unique_ptr<Instruction> {
          util::StringDiagnostic error;
          auto decoded =
              decoder->decode_window(ds_load_u16_words(arch, high, gds), 0, error.emitter());
          EXPECT_TRUE(decoded.succeeded()) << error.message();
          return decoded.succeeded() ? std::move(decoded.value()) : nullptr;
        };
        auto first = ds_load(/*high=*/false, gds_first);
        ASSERT_NE(first, nullptr);
        track(*first);
        if (wait) {
          state.wait(WaitCounterKind::Ds, 0);
        }
        if (sequence == Sequence::LdsThenGlobal) {
          TestMemoryLoad global(Operation::GLOBAL_LOAD_DWORD, MemoryAddressing::Global);
          ASSERT_NO_FATAL_FAILURE(global.initialize(2));
          track(global);
        } else {
          auto second = ds_load(/*high=*/true, gds_second);
          ASSERT_NE(second, nullptr);
          track(*second);
        }
        const bool ordered = sequence == Sequence::LdsThenLds;
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), wait || ordered ? 0u : 1u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, BarrierObserversPreservePendingResults) {
  using namespace rocjitsu::amdhsa;
  class BarrierSnapshot final : public ExecutionPlugin {
  public:
    BarrierSnapshot() : ExecutionPlugin("barrier_snapshot") {}
    void onAmdgpuBarrierResolved(std::span<Wavefront *> members, BarrierKind) override {
      for (auto *wf : members) {
        EXPECT_EQ(RegisterAccess(*wf).read_sgpr(wf->sgpr_alloc().base + 4), 0x12345678u);
        ++snapshots;
      }
    }
    unsigned snapshots = 0;
  };
  for (bool wait : {false, true}) {
    SCOPED_TRACE(wait);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    auto observer = std::make_unique<BarrierSnapshot>();
    auto *snapshot = observer.get();
    ASSERT_TRUE(sim.plugin_group->add(std::move(observer)));
    sim.soc->set_plugin_group(sim.plugin_group);
    std::vector<uint32_t> code;
    append_instruction(code, make_s_load_b32_scaled_imm(4, 0, 0));
    append_instruction(code, cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 193}));
    append_instruction(code, cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = 0xffff}));
    if (wait) {
      append_instruction(code, S_WAIT_KMCNT_0_GFX12);
    }
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 5}));
    append_instruction(code, S_ENDPGM_GFX12);
    uint32_t properties = 0;
    RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    write_global_u32(*sim.memory, 0x400000, 0x12345678);
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                   false, properties, 16);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 64, 64, 0x400000);
    step_until_halted(*sim.engine, *sim.cu());
    EXPECT_EQ(snapshot->snapshots, 2u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), wait ? 0u : 2u);
  }
}

TEST(MemoryWaitExecutionTest, BarrierSccReadAndOverwriteNeedTheKmWait) {
  for (unsigned group_size : {32u, 64u}) {
    SCOPED_TRACE(group_size);
    for (unsigned consumer : {0u, 1u, 2u, 3u, 4u}) {
      for (unsigned wait : {0u, 1u, 2u}) {
        SCOPED_TRACE(consumer);
        SCOPED_TRACE(wait);
        std::vector<uint32_t> code;
        append_instruction(code,
                           cdna5::build_sop1(cdna5::kSBarrierSignalIsfirstSop1, {.ssrc0 = 193}));
        if (wait) {
          append_instruction(
              code, cdna5::build_sopp(wait == 1 ? cdna5::kSWaitKmcntSopp : cdna5::kSWaitDscntSopp,
                                      {.simm16 = 0}));
        }
        if (consumer == 0) {
          append_instruction(code, cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 0}));
        } else if (consumer == 1) {
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 253, .sdst = 4}));
        } else if (consumer == 2) {
          append_instruction(
              code, cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 128, .ssrc1 = 129}));
        } else {
          append_instruction(code, cdna5::build_sopk(cdna5::kSGetregB32Sopk,
                                                     {.simm16 = static_cast<uint16_t>(
                                                          4 | ((consumer == 3 ? 9 : 10) << 6)),
                                                      .sdst = 4}));
        }
        append_instruction(code, S_ENDPGM_GFX12);
        Gfx1250Sim sim;
        ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
        auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32);
        test::AqlQueue queue(sim.memory, sim.cp());
        queue.dispatch(kernel, group_size, group_size);
        step_until_halted(*sim.engine, *sim.cu());
        EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(),
                  wait == 1 || consumer == 4 || group_size == 32 ? 0u : 2u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, SccHwregWritesCheckOnlyPermittedOverlappingFields) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Rdna3,
                    rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Cdna5}) {
    for (bool write : {false, true}) {
      for (bool privileged : {false, true}) {
        for (bool scc_field : {false, true}) {
          SCOPED_TRACE(static_cast<unsigned>(arch));
          SCOPED_TRACE(write);
          SCOPED_TRACE(privileged);
          SCOPED_TRACE(scc_field);
          GpuMemory memory("hwreg_wait_memory");
          L2Cache l2("hwreg_wait_l2");
          ComputeUnitCore::Config config{};
          config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
          config.arch = arch;
          config.num_wf_slots = 1;
          config.sgprs_per_wf = 128;
          config.vgprs_per_wf = 32;
          config.lds_size_kb = 64;
          std::unique_ptr<ComputeUnitCore> cu;
          ASSERT_NO_FATAL_FAILURE(
              rocjitsu::test::initialize_compute_unit(cu, "hwreg_wait_cu", config, &memory, &l2));
          auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
          ASSERT_NE(wf, nullptr);
          wf->write_scc(true);
          wf->set_in_trap_handler(privileged);
          auto &state = wf->ensure_memory_wait_scoreboard();
          std::vector<MemoryWaitScoreboard::Hazard> hazards;
          state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
            static_cast<decltype(hazards) *>(p)->push_back(hazard);
          });
          state.add({state.issue(WaitCounterKind::Km),
                     0x100,
                     ~uint64_t{0},
                     {RegClass::SCC, 0, 1},
                     WaitCounterKind::Km,
                     0xf});
          const bool modern = arch == rocjitsu::IsaFamily::Cdna5;
          const uint16_t field = (modern ? 4 : 2) | (((modern ? 9 : 0) + (scc_field ? 0 : 1)) << 6);
          const bool permitted = !write || privileged;
          uint32_t value = 0;
          HwregAccessResult result;
          {
            const auto words =
                modern ? cdna5::build_sopk(write ? cdna5::kSSetregB32Sopk : cdna5::kSGetregB32Sopk,
                                           {.simm16 = field, .sdst = 4})
                       : cdna3::build_sopk(write ? cdna3::kSSetregB32Sopk : cdna3::kSGetregB32Sopk,
                                           {.simm16 = field, .sdst = 4});
            auto decoder = Decoder::create(arch);
            util::StringDiagnostic error;
            auto decoded = decoder->decode_window(words, 0, error.emitter());
            ASSERT_TRUE(decoded.succeeded()) << error.message();
            state.check_instruction(*decoded.value(), *wf);
            result = write ? write_hwreg_field(*wf, field, 0) : read_hwreg_field(*wf, field, value);
          }
          EXPECT_EQ(result == HwregAccessResult::Success, permitted);
          EXPECT_EQ(hazards.size(), permitted && scc_field ? 1u : 0u);
          if (!hazards.empty()) {
            EXPECT_EQ(hazards.front().write, write);
          }
          if (!write && scc_field) {
            EXPECT_EQ(value, 1u);
          }
          EXPECT_EQ(wf->read_scc(), !(write && permitted && scc_field));
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Wave64MaskReadChecksPendingVccHighWord) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    for (uint64_t lanes : {uint64_t{0}, uint64_t{1}, uint64_t{1} << 32, ~uint64_t{0}}) {
      SCOPED_TRACE(lanes);
      GpuMemory memory("vcc_high_memory");
      L2Cache l2("vcc_high_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "vcc_high_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 128, 32, 64);
      ASSERT_NE(wf, nullptr);
      ASSERT_EQ(wf->wf_size(), 64u);
      auto &state = wf->ensure_memory_wait_scoreboard();
      std::vector<MemoryWaitScoreboard::Hazard> hazards;
      state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
        static_cast<decltype(hazards) *>(p)->push_back(hazard);
      });
      state.add({state.issue(WaitCounterKind::Ds, true),
                 0x100,
                 ~uint64_t{0},
                 {RegClass::VCC, 1, 1},
                 WaitCounterKind::Ds,
                 0xf});
      {
        wf->set_exec(lanes);
        const auto words =
            arch == rocjitsu::IsaFamily::Cdna3
                ? cdna3::build_vop2(cdna3::kVCndmaskB32Vop2, {.src0 = 128, .vsrc1 = 0, .vdst = 2})
                : rdna4::build_vop2(rdna4::kVCndmaskB32Vop2, {.src0 = 128, .vsrc1 = 0, .vdst = 2});
        auto decoder = Decoder::create(config.arch);
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        state.check_instruction(*decoded.value(), *wf);
      }
      EXPECT_EQ(hazards.size(), lanes >> 32 ? 1u : 0u);
    }
  }
}

TEST(MemoryWaitExecutionTest, ScalarVccLoadChecksOnlyTheConsumedOrWrittenWords) {
  using namespace rocjitsu::amdhsa;
  for (unsigned destination : {106u, 107u}) {
    for (unsigned consumer : {0u, 1u, 2u, 3u, 4u}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(destination);
        SCOPED_TRACE(consumer);
        SCOPED_TRACE(wait);
        std::vector<uint32_t> code;
        append_instruction(code, make_s_load_b32_scaled_imm(destination, 0, 0));
        if (wait) {
          append_instruction(code, S_WAIT_KMCNT_0_GFX12);
        }
        if (consumer == 0) {
          append_instruction(code, cdna5::build_sopp(cdna5::kSCbranchVccnzSopp, {.simm16 = 0}));
        } else if (consumer == 1) {
          append_instruction(code, cdna5::build_vop2(cdna5::kVCndmaskB32Vop2,
                                                     {.src0 = 128, .vsrc1 = 0, .vdst = 2}));
        } else if (consumer == 2) {
          append_instruction(code,
                             cdna5::build_vopc(cdna5::kVCmpEqU32Vopc, {.src0 = 128, .vsrc1 = 0}));
        } else if (consumer == 3) {
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 106}));
        } else {
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 106, .sdst = 4}));
        }
        append_instruction(code, S_ENDPGM_GFX12);
        uint32_t properties = 0;
        RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
        Gfx1250Sim sim;
        ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
        write_global_u32(*sim.memory, 0x400000, 1);
        auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                       false, properties, 16);
        test::AqlQueue queue(sim.memory, sim.cp());
        queue.dispatch(kernel, 32, 32, 0x400000);
        step_until_halted(*sim.engine, *sim.cu());
        EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), !wait && destination == 106 ? 1u : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, SdwaExplicitCompareDoesNotOverwriteItsTemporaryVcc) {
  for (bool explicit_destination : {false, true}) {
    for (RegClass pending_class : {RegClass::VCC, RegClass::SGPR}) {
      SCOPED_TRACE(explicit_destination);
      SCOPED_TRACE(static_cast<unsigned>(pending_class));
      GpuMemory memory("sdwa_wait_memory");
      L2Cache l2("sdwa_wait_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = rocjitsu::IsaFamily::Cdna4;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "sdwa_wait_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      wf->set_vcc_raw(0x123456789abcdef0);
      auto &state = wf->ensure_memory_wait_scoreboard();
      std::vector<MemoryWaitScoreboard::Hazard> hazards;
      state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
        static_cast<decltype(hazards) *>(p)->push_back(hazard);
      });
      state.add({state.issue(WaitCounterKind::Ds, true),
                 0x100,
                 ~uint64_t{0},
                 {pending_class, static_cast<uint16_t>(pending_class == RegClass::SGPR ? 4 : 0), 2},
                 WaitCounterKind::Ds,
                 0xf});
      cdna4::VopcVopSdwaSdstEncMachineInst raw{};
      raw.src0 = amdgpu::SRC_SDWA;
      raw.vsrc1 = 1;
      raw.op = cdna4::kVCmpEqF32Vopc;
      raw.encoding = 0x7c000000u >> 25;
      raw.sdst = 4;
      raw.sd = explicit_destination;
      raw.src0_sel = raw.src1_sel = 6; // DWORD
      const auto words = std::bit_cast<std::array<uint32_t, 2>>(raw);
      auto decoder = Decoder::create(config.arch);
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      {
        auto &inst = *decoded.value();
        state.check_instruction(inst, *wf);
        inst.execute(inst, wf);
      }
      EXPECT_EQ(hazards.size(),
                explicit_destination == (pending_class == RegClass::SGPR) ? 1u : 0u);
      if (explicit_destination) {
        EXPECT_EQ(wf->vcc(), 0x123456789abcdef0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ScratchAddressChecksDoNotObserveGlobalOrInactiveLanes) {
  class AddressObserver final : public ExecutionPlugin {
  public:
    AddressObserver() : ExecutionPlugin("scratch_planning_observer") {}
    unsigned reads = 0;
    void onAmdgpuReadVgprLanes(const Wavefront *, uint32_t, uint64_t, uint8_t) override { ++reads; }
  };
  for (unsigned segment : {0u, 1u, 2u}) {
    for (bool private_address : {false, true}) {
      for (bool active : {false, true}) {
        SCOPED_TRACE(segment);
        SCOPED_TRACE(private_address);
        SCOPED_TRACE(active);
        GpuMemory memory("scratch_memory");
        L2Cache l2("scratch_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = rocjitsu::IsaFamily::Cdna3;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "scratch_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(active ? 1 : 0);
        wf->set_scratch_base(0x400000);
        wf->set_apertures(0, 0, uint64_t{2} << 32, uint64_t{3} << 32, /*override_launch=*/true);
        cu->write_vgpr(wf->vgpr_alloc().base, 0, 0);
        cu->write_vgpr(wf->vgpr_alloc().base + 1, 0, private_address ? 2 : 0);
        auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
        auto observer = std::make_unique<AddressObserver>();
        auto *observed = observer.get();
        group->add(std::move(observer));
        cu->set_plugin_group(group);
        group->onInit();
        auto &state = wf->ensure_memory_wait_scoreboard();
        std::vector<MemoryWaitScoreboard::Hazard> hazards;
        state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
          static_cast<decltype(hazards) *>(p)->push_back(hazard);
        });
        state.add({state.issue(WaitCounterKind::Ds, true),
                   0x100,
                   ~uint64_t{0},
                   {RegClass::FLAT_SCRATCH, 0, 2},
                   WaitCounterKind::Ds,
                   0xf});
        struct FlatFields {
          unsigned seg, saddr = 0x7f, addr = 0, offset = 0, pad_12 = 0, lds = 1;
        } fields{segment};
        VectorMemState data(GLOBAL_MEM);
        {
          const auto words =
              cdna3::build_flat(cdna3::kFlatLoadDwordFlat, {.lds = 1,
                                                            .seg = static_cast<uint8_t>(segment),
                                                            .addr = 0,
                                                            .saddr = 0x7f,
                                                            .vdst = 2});
          auto decoder = Decoder::create(config.arch);
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(observed->reads, 0u);
          addr_calc::flat_calculate_addresses(fields, *wf, data);
          EXPECT_EQ(observed->reads != 0, active);
        }
        group->onShutdown();
        EXPECT_EQ(hazards.size(),
                  active && (segment == 1 || (segment == 0 && private_address)) ? 1u : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, VopdMoveChecksOnlyItsConsumedSources) {
  // v_dual_mov_b32 v3, s3 :: v_dual_add_nc_u32 v2, s1, v6
  const uint32_t words[] = {0xca200003u, 0x03020c01u};
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (uint16_t pending_reg : {0, 6}) {
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(pending_reg);
      GpuMemory memory("vopd_memory");
      L2Cache l2("vopd_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "vopd_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x200, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      cu->write_vgpr(wf->vgpr_alloc().base + 6, 0, 17);
      auto &state = wf->ensure_memory_wait_scoreboard();
      std::vector<MemoryWaitScoreboard::Hazard> hazards;
      state.bind(wf->pc, &hazards, [](void *p, const auto &hazard) {
        static_cast<decltype(hazards) *>(p)->push_back(hazard);
      });
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 1,
                 {RegClass::VGPR, pending_reg, 1},
                 WaitCounterKind::Load,
                 0xf});
      auto decoder = Decoder::create(arch);
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      {
        auto &inst = *decoded.value();
        state.check_instruction(inst, *wf);
        inst.execute(inst, wf);
      }
      EXPECT_EQ(hazards.size(), pending_reg == 6 ? 1u : 0u);
      EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 2, 0), 17u);
    }
  }
}

TEST(MemoryWaitExecutionTest, VopdCndmaskChecksPendingVccOnlyForActiveLanes) {
  // v_dual_cndmask_b32 v0, v4, v6 :: v_dual_mov_b32 v1, v5
  const uint32_t words[] = {0xca500d04u, 0x00000105u};
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool active : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(active);
        SCOPED_TRACE(waited);
        GpuMemory memory("vopd_vcc_memory");
        L2Cache l2("vopd_vcc_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "vopd_vcc_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x200, 128, 32, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(active ? 1 : 0);
        wf->set_vcc(1);
        cu->write_vgpr(wf->vgpr_alloc().base + 6, 0, 17);
        auto &state = wf->ensure_memory_wait_scoreboard();
        std::vector<MemoryWaitScoreboard::Hazard> hazards;
        state.bind(wf->pc, &hazards, [](void *p, const auto &hazard) {
          static_cast<decltype(hazards) *>(p)->push_back(hazard);
        });
        state.add({state.issue(WaitCounterKind::Ds, true),
                   0x100,
                   ~uint64_t{0},
                   {RegClass::VCC, 0, 1},
                   WaitCounterKind::Ds,
                   0xf});
        if (waited) {
          state.wait(WaitCounterKind::Ds, 0);
        }
        auto decoder = Decoder::create(arch);
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        {
          auto &inst = *decoded.value();
          state.check_instruction(inst, *wf);
          inst.execute(inst, wf);
        }
        EXPECT_EQ(hazards.size(), active && !waited ? 1u : 0u);
        if (active) {
          EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base, 0), 17u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, NarrowStoresCheckOnlyConsumedBytes) {
  for (unsigned opcode : {24u, 25u, 36u, 37u}) {
    const bool high = opcode >= 36;
    const unsigned bytes = (opcode & 1) ? 2 : 1;
    const uint8_t read_mask = ((1u << bytes) - 1) << (high ? 2 : 0);
    for (unsigned pending_byte = 0; pending_byte < 4; ++pending_byte) {
      SCOPED_TRACE(opcode);
      SCOPED_TRACE(pending_byte);
      GpuMemory memory("store_memory");
      L2Cache l2("store_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = rocjitsu::IsaFamily::Rdna3;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "store_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x200, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      cu->write_vgpr(wf->vgpr_alloc().base + 17, 0, 0x44332211);
      auto &state = wf->ensure_memory_wait_scoreboard();
      std::vector<MemoryWaitScoreboard::Hazard> hazards;
      state.bind(wf->pc, &hazards, [](void *p, const auto &hazard) {
        static_cast<decltype(hazards) *>(p)->push_back(hazard);
      });
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 1,
                 {RegClass::VGPR, 17, 1},
                 WaitCounterKind::Load,
                 static_cast<uint8_t>(1u << pending_byte)});
      // FLAT store from v17 to v[2:3], low/high byte or halfword.
      const uint32_t words[] = {0xdc000000u | (opcode << 18), 0x007c1102u};
      auto decoder = Decoder::create(config.arch);
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      auto &inst = *decoded.value();
      {
        state.check_instruction(inst, *wf);
        inst.execute(inst, wf);
      }
      EXPECT_EQ(hazards.size(), (read_mask & (1u << pending_byte)) ? 1u : 0u);
      const auto &data = *inst.data_as<VectorMemState>();
      EXPECT_EQ(data.elem_size, bytes);
      ASSERT_GE(data.store_data.size(), bytes);
      EXPECT_EQ(data.store_data[0], high ? 0x33 : 0x11);
      if (bytes == 2) {
        EXPECT_EQ(data.store_data[1], high ? 0x44 : 0x22);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, GlobalFlatResultNeedsOnlyItsLoadCounter) {
  using namespace rocjitsu::amdhsa;
  for (unsigned waits : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(waits);
    std::vector<uint32_t> code;
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 0, .vdst = 0}));
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 1, .vdst = 1}));
    append_instruction(
        code, cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 2, .vaddr = 0}));
    if (waits & 1) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
    }
    if (waits & 2) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = 0}));
    }
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 3}));
    append_instruction(code, S_ENDPGM_GFX12);
    uint32_t properties = 0;
    RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    write_global_u32(*sim.memory, 0x400000, 0x12345678);
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                   false, properties, 16);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32, 0x400000);
    step_until_halted(*sim.engine, *sim.cu());
    ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
    EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(3, 0), 0x12345678u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), (waits & 1) ? 0u : 1u);
  }
}

TEST(MemoryWaitExecutionTest, VectorWaitDiagnosticsCanBeSilenced) {
  using namespace rocjitsu::amdhsa;
  for (unsigned mode = 0; mode < 5; ++mode) {
    SCOPED_TRACE(mode);
    std::vector<uint32_t> code;
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
    append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                  {.saddr = 0, .vdst = 2, .vaddr = 0}));
    if (mode == 1) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
    }
    if (mode == 2) {
      append_instruction(code, S_WAIT_KMCNT_0_GFX12); // Wrong counter.
    }
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 3}));
    // A wait after the consumer must not hide the premature read (the corpus
    // inline-assembly failure pattern).
    if (mode == 4) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
    }
    append_instruction(code, S_ENDPGM_GFX12);
    uint32_t properties = 0;
    RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config(mode == 3 ? "off" : "warn")));
    write_global_u32(*sim.memory, 0x400000, 0x12345678);
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false, false,
                                   false, properties, 16);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32, 0x400000);
    step_until_halted(*sim.engine, *sim.cu());
    ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
    EXPECT_EQ(sim.snapshot->snapshots().front().vgpr(3, 0), 0x12345678u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(),
              mode == 0 || mode == 2 || mode == 4 ? 1u : 0u);
  }
}

TEST_F(MemoryWaitScoreboardTest, ReplaySourcesOnlySlowDownAndDiagnoseWrites) {
  load(5, WaitCounterKind::X);
  EXPECT_FALSE(shadow.test(5));
  EXPECT_TRUE(shadow.test(5, true));
  read(5);
  EXPECT_TRUE(hazards.empty());
  state.access({RegClass::VGPR, 5, 1}, 1, 0xf, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].producer.counter, WaitCounterKind::X);
  EXPECT_FALSE(shadow.test(5, true));
}

TEST_F(MemoryWaitScoreboardTest, ReplayAndResultShadowBitsSurviveIndependentRetirement) {
  for (bool replay_first : {false, true}) {
    state.clear();
    load(5, WaitCounterKind::X);
    load(5, WaitCounterKind::Ds);
    EXPECT_TRUE(shadow.test(5));
    state.wait(replay_first ? WaitCounterKind::X : WaitCounterKind::Ds, 0);
    EXPECT_EQ(shadow.test(5), replay_first);
    EXPECT_TRUE(shadow.test(5, true));
    state.wait(replay_first ? WaitCounterKind::Ds : WaitCounterKind::X, 0);
    EXPECT_FALSE(shadow.test(5, true));
  }
}

TEST_F(MemoryWaitScoreboardTest, ReplayPartialWaitRetainsTheRequestedSuffix) {
  state.xcnt_group(false);
  load(5, WaitCounterKind::X);
  state.issue(WaitCounterKind::X); // Counter-only instruction.
  load(6, WaitCounterKind::X);
  state.wait(WaitCounterKind::X, 2);
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 2u);
  EXPECT_FALSE(shadow.test(5, true));
  EXPECT_TRUE(shadow.test(6, true));
  state.access({RegClass::VGPR, 6, 1}, 1, 0xf, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].required_wait, 0u);
}

TEST_F(MemoryWaitScoreboardTest, ReplayImplicitVmemWriteRetiresOnlyTheRequiredPrefix) {
  state.xcnt_group(false);
  load(5, WaitCounterKind::X, 2, 0xc);
  load(6, WaitCounterKind::X);
  state.xcnt_ordered_write({RegClass::VGPR, 5, 1}, 1, 0xf);
  EXPECT_TRUE(shadow.test(5, true));
  state.xcnt_ordered_write({RegClass::VGPR, 5, 1}, 2, 0x3);
  EXPECT_TRUE(shadow.test(5, true));
  state.xcnt_ordered_write({RegClass::VGPR, 5, 1}, 2, 0xc);
  EXPECT_FALSE(shadow.test(5, true));
  EXPECT_TRUE(shadow.test(6, true));
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 1u);
}

TEST_F(MemoryWaitScoreboardTest, ReplayGroupSwitchesDrainAndSmemRequiresZero) {
  state.xcnt_group(false);
  load(5, WaitCounterKind::X);
  state.xcnt_group(true);
  EXPECT_FALSE(shadow.test(5, true));
  load(6, WaitCounterKind::X, ~uint64_t{0}, 0xf, true);
  load(7, WaitCounterKind::X, ~uint64_t{0}, 0xf, true);
  state.wait(WaitCounterKind::X, 1);
  EXPECT_TRUE(shadow.test(6, true));
  state.xcnt_ordered_write({RegClass::VGPR, 6, 1}, ~uint64_t{0}, 0xf);
  EXPECT_TRUE(shadow.test(6, true));
  state.xcnt_group(false);
  EXPECT_FALSE(shadow.test(6, true));
  EXPECT_FALSE(shadow.test(7, true));
}

TEST_F(MemoryWaitScoreboardTest, ReplayCompletionWaitsMapMixedCountersToTranslationPositions) {
  state.xcnt_group(true);
  load(5, WaitCounterKind::X, ~uint64_t{0}, 0xf, true);
  state.wait(WaitCounterKind::Km, 1);
  EXPECT_TRUE(shadow.test(5, true));
  state.wait(WaitCounterKind::Km, 0);
  EXPECT_FALSE(shadow.test(5, true));
  state.xcnt_group(false);
  auto issue = [&](WaitCounterKind counter, uint16_t reg) {
    state.issue(counter);
    state.add({state.issue_xcnt(counter, false),
               0x100,
               1,
               {RegClass::VGPR, reg, 1},
               WaitCounterKind::X,
               0xf});
  };
  issue(WaitCounterKind::Load, 5);      // X1, Load1
  issue(WaitCounterKind::Store, 6);     // X2, Store1
  state.issue(WaitCounterKind::Load);   // Counter-only invalidate, no X event.
  issue(WaitCounterKind::Load, 7);      // X3, Load3
  issue(WaitCounterKind::Store, 8);     // X4, Store2
  state.wait(WaitCounterKind::Load, 2); // Only Load1 completed.
  EXPECT_FALSE(shadow.test(5, true));
  EXPECT_TRUE(shadow.test(6, true));
  EXPECT_TRUE(shadow.test(7, true));
  state.wait(WaitCounterKind::Store, 1); // Store1 proves X2 translated.
  EXPECT_FALSE(shadow.test(6, true));
  EXPECT_TRUE(shadow.test(7, true));
  state.wait(WaitCounterKind::Store, 0); // Store2 proves the entire older X prefix.
  EXPECT_FALSE(shadow.test(7, true));
  EXPECT_FALSE(shadow.test(8, true));
  EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 2u);
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
}

TEST_F(MemoryWaitScoreboardTest, UnmappedReplayEntriesRetainTheirPlaceInTheTranslationQueue) {
  for (bool wait_for_completion : {false, true}) {
    state.clear();
    state.issue(WaitCounterKind::Load);
    state.add({state.issue_xcnt(WaitCounterKind::Load, false),
               0x100,
               1,
               {RegClass::VGPR, 5, 1},
               WaitCounterKind::X,
               0xf});
    state.add({state.issue_xcnt(std::nullopt, false),
               0x104,
               1,
               {RegClass::EXEC, 0, 1},
               WaitCounterKind::X,
               0xf});
    state.wait(WaitCounterKind::Store, 0);
    EXPECT_TRUE(shadow.test(5, true));
    EXPECT_TRUE(shadow.pending({RegClass::EXEC, 0, 1}, true));
    state.wait(wait_for_completion ? WaitCounterKind::Load : WaitCounterKind::X,
               wait_for_completion ? 0 : 1);
    EXPECT_FALSE(shadow.test(5, true));
    EXPECT_TRUE(shadow.pending({RegClass::EXEC, 0, 1}, true));
    EXPECT_EQ(state.outstanding(WaitCounterKind::X), 1u);
    // A later mapped instruction's completion proves the remaining X prefix.
    state.issue(WaitCounterKind::Store);
    state.issue_xcnt(WaitCounterKind::Store, false);
    state.wait(WaitCounterKind::Store, 0);
    EXPECT_FALSE(shadow.pending({RegClass::EXEC, 0, 1}, true));
    EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
  }
}

TEST_F(MemoryWaitScoreboardTest, ArchitecturalDrainsRetireReplayButNotResults) {
  std::vector<std::vector<uint32_t>> encodings;
  auto add = [&](auto words) { encodings.emplace_back(words.begin(), words.end()); };
  for (auto opcode : {cdna5::kSBranchSopp, cdna5::kSSetVgprMsbSopp, cdna5::kSSendmsgSopp,
                      cdna5::kSBarrierWaitSopp, cdna5::kSEndpgmSopp, cdna5::kSTrapSopp}) {
    add(cdna5::build_sopp(opcode, {.simm16 = 0}));
  }
  add(cdna5::build_sopk(cdna5::kSGetregB32Sopk, {.simm16 = 1, .sdst = 0}));
  add(cdna5::build_sopk(cdna5::kSSetregB32Sopk, {.simm16 = 1, .sdst = 0}));
  add(cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 128, .sdst = 0}));
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  for (const auto &words : encodings) {
    state.clear();
    util::StringDiagnostic error;
    auto inst = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(inst.succeeded()) << error.message();
    SCOPED_TRACE(inst.value()->mnemonic());
    load(5, WaitCounterKind::X);
    load(6);
    state.before(*inst.value(), rocjitsu::IsaFamily::Cdna5);
    EXPECT_FALSE(shadow.test(5, true));
    EXPECT_TRUE(shadow.test(6));
  }
}

void enable_multi_group_replay(std::vector<uint32_t> &code) {
  append_instruction(code,
                     cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = 1u | (25u << 6)}));
  code.push_back(1);
}

util::FailureOr<std::array<uint64_t, 2>> run_xcnt_kernel(std::vector<uint32_t> code,
                                                         std::string_view xcnt_setting = "warn",
                                                         unsigned vgprs = 32,
                                                         std::string_view memory_setting = "warn",
                                                         std::string_view wait_checking = "") {
  using namespace rocjitsu::amdhsa;
  append_instruction(code, S_WAIT_KMCNT_0_GFX12);
  append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
  append_instruction(code, cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
  append_instruction(code, S_ENDPGM_GFX12);
  std::string config = memory_wait_test_config(memory_setting, xcnt_setting);
  if (!wait_checking.empty()) {
    config.insert(config.find('{') + 1, std::format("\"wait_checking\":\"{}\",", wait_checking));
  }
  Gfx1250Sim sim;
  sim.initialize(config);
  if (testing::Test::HasFatalFailure()) {
    return util::Result::failure();
  }
  write_global_u32(*sim.memory, 0x400000, 0x12345678);
  uint32_t properties = 0;
  RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
  auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, vgprs, 2, false, false,
                                 false, properties, 16);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch(kernel, 32, 32, 0x400000);
  step_until_halted(*sim.engine, *sim.cu());
  EXPECT_EQ(sim.snapshot->snapshots().size(), 1u);
  if (wait_checking == "off" ||
      (wait_checking.empty() && memory_setting == "off" && xcnt_setting != "warn")) {
    EXPECT_FALSE(sim.cu()->wf(0)->memory_wait_checks_enabled());
    EXPECT_EQ(sim.cu()->wf(0)->memory_wait_scoreboard(), nullptr);
  }
  return std::array<uint64_t, 2>{sim.cu()->xcnt_diagnostic_count(),
                                 sim.cu()->memory_wait_diagnostic_count()};
}

TEST(XcntExecutionTest, ScalarAddressOverwriteNeedsZeroXOrKmWait) {
  for (unsigned wait = 0; wait < 7; ++wait) {
    SCOPED_TRACE(wait);
    std::vector<uint32_t> code;
    append_instruction(code, make_s_load_b32_scaled_imm(4, 0, 0));
    append_instruction(code, make_s_load_b32_scaled_imm(5, 0, 0));
    if (wait == 1 || wait == 2) {
      append_instruction(code,
                         cdna5::build_sopp(cdna5::kSWaitXcntSopp,
                                           {.simm16 = static_cast<uint16_t>(wait == 1 ? 0 : 1)}));
    }
    if (wait == 3 || wait == 4) {
      append_instruction(code,
                         cdna5::build_sopp(cdna5::kSWaitKmcntSopp,
                                           {.simm16 = static_cast<uint16_t>(wait == 3 ? 0 : 1)}));
    }
    if (wait == 5) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = 0}));
    }
    if (wait == 6) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSBranchSopp, {.simm16 = 0}));
    }
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 0}));
    auto counts_result = run_xcnt_kernel(code);
    ASSERT_TRUE(counts_result.succeeded());
    const auto counts = std::move(counts_result).value();
    EXPECT_EQ(counts[0], wait == 1 || wait == 3 || wait == 6 ? 0u : 1u);
    EXPECT_EQ(counts[1], 0u);
  }
}

TEST(XcntExecutionTest, ScalarRegisterOffsetOverwriteNeedsTranslationOrCompletionWait) {
  // SGPR, both VCC halves, TTMP, M0, and the null-offset control.
  for (uint8_t selector : {4, 106, 107, 108, 125, 124}) {
    for (unsigned wait = 0; wait < 3; ++wait) {
      SCOPED_TRACE(selector);
      SCOPED_TRACE(wait);
      const uint8_t overwritten = selector == 124 ? 4 : selector;
      std::vector<uint32_t> code;
      append_instruction(
          code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = overwritten}));
      append_instruction(
          code, cdna5::build_smem(cdna5::kSLoadB32Smem, {.sdata = 8, .soffset = selector}));
      if (wait) {
        append_instruction(
            code, cdna5::build_sopp(wait == 1 ? cdna5::kSWaitXcntSopp : cdna5::kSWaitKmcntSopp,
                                    {.simm16 = 0}));
      }
      append_instruction(
          code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = overwritten}));
      auto counts_result = run_xcnt_kernel(code);
      ASSERT_TRUE(counts_result.succeeded());
      const auto counts = std::move(counts_result).value();
      // User writes to TTMP0 are discarded, so they cannot race a replay.
      EXPECT_EQ(counts[0], selector != 124 && selector != 108 && !wait ? 1u : 0u);
      EXPECT_EQ(counts[1], 0u);
    }
  }
}

TEST(XcntExecutionTest, VectorAddressAndExecRespectPartialTranslationAndLoadWaits) {
  for (unsigned consumer = 0; consumer < 3; ++consumer) {
    for (unsigned wait = 0; wait < 5; ++wait) {
      SCOPED_TRACE(consumer);
      SCOPED_TRACE(wait);
      std::vector<uint32_t> code;
      enable_multi_group_replay(code);
      for (unsigned v : {0u, 1u}) {
        append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1,
                                                   {.src0 = 128, .vdst = static_cast<uint8_t>(v)}));
      }
      for (unsigned v : {0u, 1u}) {
        append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                      {.saddr = 0,
                                                       .vdst = static_cast<uint8_t>(2 + v),
                                                       .vaddr = static_cast<uint8_t>(v)}));
      }
      if (wait) {
        append_instruction(
            code, cdna5::build_sopp(wait < 3 ? cdna5::kSWaitXcntSopp : cdna5::kSWaitLoadcntSopp,
                                    {.simm16 = static_cast<uint16_t>(wait % 2 == 0 ? 0 : 1)}));
      }
      if (consumer == 0) {
        append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
      } else {
        append_instruction(
            code, cdna5::build_sop1(
                      cdna5::kSMovB32Sop1,
                      {.ssrc0 = 128, .sdst = static_cast<uint8_t>(consumer == 1 ? 0 : 126)}));
      }
      auto counts_result = run_xcnt_kernel(code);
      ASSERT_TRUE(counts_result.succeeded());
      const auto counts = std::move(counts_result).value();
      EXPECT_EQ(counts[0], wait && (consumer == 0 || wait % 2 == 0) ? 0u : 1u);
      EXPECT_EQ(counts[1], 0u);
    }
  }
}

TEST(MemoryWaitExecutionTest, BlockDependenciesUseCapturedDwordMask) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool scratch : {false, true}) {
      for (bool load : {false, true}) {
        if (!load && arch != rocjitsu::IsaFamily::Cdna5) {
          continue; // XCNT replay is currently qualified only for CDNA5.
        }
        for (uint16_t data_base : {32, 240}) {
          for (uint32_t mask : {0u, 1u, 0x80000001u, 0x55555555u, 0xffffffffu}) {
            SCOPED_TRACE(testing::Message()
                         << "arch=" << arch << " scratch=" << scratch << " load=" << load
                         << " mask=" << mask << " data_base=" << data_base);
            GpuMemory memory("block_wait_memory");
            L2Cache l2("block_wait_l2");
            ComputeUnitCore::Config config{};
            config.arch = arch;
            config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
            config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
            config.num_wf_slots = 1;
            config.sgprs_per_wf = 128;
            config.vgprs_per_wf = 256;
            config.lds_size_kb = 64;
            std::unique_ptr<ComputeUnitCore> cu;
            ASSERT_NO_FATAL_FAILURE(
                rocjitsu::test::initialize_compute_unit(cu, "block_wait_cu", config, &memory, &l2));
            auto *wf = cu->dispatch_wf(0, 0x100, 128, 256, 32);
            ASSERT_NE(wf, nullptr);
            wf->set_exec(1);
            wf->set_mode_raw(1u << 25);
            wf->set_m0(mask);
            for (uint32_t reg = 0; reg < 256; ++reg) {
              cu->write_vgpr(wf->vgpr_alloc().base + reg, 0, 0);
            }
            const auto build_words =
                [&]<typename Fields>(std::array<uint32_t, 3> (*builder)(uint16_t, Fields),
                                     uint16_t opcode) {
                  Fields fields{.saddr = 124,
                                .vdst = uint8_t(load ? data_base : 0),
                                .vsrc = uint8_t(load ? 0 : data_base),
                                .vaddr = 0};
                  if constexpr (requires { fields.sve; }) {
                    fields.sve = 1;
                  }
                  return builder(opcode, fields);
                };
            std::array<uint32_t, 3> words;
            if (arch == rocjitsu::IsaFamily::Cdna5) {
              words = scratch ? build_words(cdna5::build_vscratch, load ? cdna5::kScratchLoadBlock
                                                                        : cdna5::kScratchStoreBlock)
                              : build_words(cdna5::build_vglobal, load ? cdna5::kGlobalLoadBlock
                                                                       : cdna5::kGlobalStoreBlock);
            } else {
              words = scratch ? build_words(rdna4::build_vscratch, load ? rdna4::kScratchLoadBlock
                                                                        : rdna4::kScratchStoreBlock)
                              : build_words(rdna4::build_vglobal, load ? rdna4::kGlobalLoadBlock
                                                                       : rdna4::kGlobalStoreBlock);
            }
            auto decoder = Decoder::create(arch);
            util::StringDiagnostic error;
            auto decoded = decoder->decode_window(words, 0, error.emitter());
            ASSERT_TRUE(decoded.succeeded()) << error.message();
            cu->track_memory_wait(*decoded.value(), *wf);
            ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
            wf->set_m0(~mask); // Dependencies retain the mask captured before execution.
            auto &scoreboard = *wf->memory_wait_scoreboard();
            const auto counter = load ? WaitCounterKind::Load : WaitCounterKind::Store;
            EXPECT_EQ(scoreboard.outstanding(counter), 1u); // Even M0=0 occupies a slot.
            if (arch == rocjitsu::IsaFamily::Cdna5) {
              EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::X), 1u);
            }
            for (uint16_t word = 0; word < 32; ++word) {
              if (data_base + word >= 256) {
                continue;
              }
              // A diagnostic retires its dependency to suppress repeats. Reissue
              // before each probe so every word is checked independently.
              if (word != 0) {
                scoreboard.wait(counter, 0);
                scoreboard.wait(WaitCounterKind::X, 0);
                wf->set_m0(mask);
                cu->track_memory_wait(*decoded.value(), *wf);
                wf->set_m0(~mask);
              }
              const auto before =
                  load ? cu->memory_wait_diagnostic_count() : cu->xcnt_diagnostic_count();
              scoreboard.access({RegClass::VGPR, static_cast<uint16_t>(data_base + word), 1}, 1,
                                0xf,
                                /*write=*/!load);
              const auto after =
                  load ? cu->memory_wait_diagnostic_count() : cu->xcnt_diagnostic_count();
              EXPECT_EQ(after - before, (mask >> word) & 1u) << "word=" << word;
            }
            scoreboard.wait(counter, 0);
            scoreboard.wait(WaitCounterKind::X, 0);
            EXPECT_TRUE(scoreboard.empty());
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, BlockPrechecksRespectMaskAndPerDwordOwnership) {
  struct Case {
    uint8_t data_base;
    uint32_t mask;
    uint16_t pending_register;
    bool owned_word;
    bool fallback;
  };
  constexpr Case cases[] = {{32, 1, 32, true, false},          {32, 1, 33, false, false},
                            {240, 1, 240, true, false},        {240, 1, 241, false, false},
                            {240, 1, 0, false, false},         {240, 0x10000, 0, false, true},
                            {240, 0x10000, 240, false, false}, {240, 0xffffffff, 255, true, false},
                            {240, 0xffffffff, 0, false, true}, {240, 0, 240, false, false},
                            {240, 0, 0, false, false}};
  for (auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    GpuMemory memory("block_precheck_memory");
    L2Cache l2("block_precheck_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 256;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "block_precheck_cu", config, &memory, &l2));
    auto *wave = cu->dispatch_wf(0, 0x100, 128, 256, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_exec(1);
    auto decoder = Decoder::create(arch);
    auto &state = wave->ensure_memory_wait_scoreboard();
    for (bool scratch : {false, true}) {
      for (bool load : {false, true}) {
        for (const auto &c : cases) {
          const auto build_words =
              [&]<typename Fields>(std::array<uint32_t, 3> (*builder)(uint16_t, Fields),
                                   uint16_t opcode) {
                Fields fields{.saddr = 124,
                              .vdst = uint8_t(load ? c.data_base : 0),
                              .vsrc = uint8_t(load ? 0 : c.data_base),
                              .vaddr = 2}; // Keep address registers separate from VGPR0 fallback.
                if constexpr (requires { fields.sve; }) {
                  fields.sve = 1;
                }
                return builder(opcode, fields);
              };
          const auto words = [&] {
            if (arch == rocjitsu::IsaFamily::Cdna5) {
              return scratch ? build_words(cdna5::build_vscratch, load ? cdna5::kScratchLoadBlock
                                                                       : cdna5::kScratchStoreBlock)
                             : build_words(cdna5::build_vglobal, load ? cdna5::kGlobalLoadBlock
                                                                      : cdna5::kGlobalStoreBlock);
            }
            return scratch ? build_words(rdna4::build_vscratch, load ? rdna4::kScratchLoadBlock
                                                                     : rdna4::kScratchStoreBlock)
                           : build_words(rdna4::build_vglobal,
                                         load ? rdna4::kGlobalLoadBlock : rdna4::kGlobalStoreBlock);
          }();
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          for (bool waited : {false, true}) {
            for (uint64_t pending_lanes : {1u, 2u}) {
              SCOPED_TRACE(testing::Message()
                           << "arch=" << arch << " scratch=" << scratch << " load=" << load
                           << " base=" << unsigned(c.data_base) << " mask=" << c.mask
                           << " pending=" << c.pending_register << " lanes=" << pending_lanes
                           << " waited=" << waited);
              state.clear();
              state.bind(wave->pc, wave, &ComputeUnitCore::report_memory_wait);
              // DS and global loads have no WAW ordering; stores consume a
              // pending global load. Both checks must happen before execution.
              const auto counter = load ? WaitCounterKind::Ds : WaitCounterKind::Load;
              state.add({state.issue(counter),
                         0x80,
                         pending_lanes,
                         {RegClass::VGPR, c.pending_register, 1},
                         counter,
                         0xf});
              if (waited) {
                state.wait(counter, 0);
              }
              wave->set_m0(c.mask);
              const auto before = cu->memory_wait_diagnostic_count();
              state.check_instruction(*decoded.value(), *wave);
              EXPECT_EQ(cu->memory_wait_diagnostic_count() - before,
                        !waited && pending_lanes == 1 && (c.owned_word || (!load && c.fallback)));
              EXPECT_EQ(decoded.value()->data(), nullptr);
            }
          }
        }
      }
    }
  }
}

TEST(XcntExecutionTest, BlockStoreProtectsOwnedWordsAndVgpr0Fallback) {
  struct Case {
    uint8_t source;
    uint32_t mask;
    uint8_t overwritten;
    bool hazard;
  };
  constexpr Case cases[] = {
      {32, 1, 32, true},          {32, 1, 33, false},         {240, 1, 240, true},
      {240, 1, 241, false},       {240, 1, 0, false},         {240, 0x10000, 0, true},
      {240, 0x10000, 240, false}, {240, 0xffffffff, 0, true}, {240, 0xffffffff, 255, true},
      {240, 0, 0, false}};
  for (bool scratch : {false, true}) {
    for (const auto &c : cases) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << "scratch=" << scratch << " source=" << unsigned(c.source)
                                        << " mask=" << c.mask << " overwritten="
                                        << unsigned(c.overwritten) << " waited=" << waited);
        GpuMemory memory("block_source_memory");
        L2Cache l2("block_source_l2");
        ComputeUnitCore::Config config{};
        config.arch = rocjitsu::IsaFamily::Cdna5;
        config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
        config.num_wf_slots = 2;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 256;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "block_source_cu", config, &memory, &l2));
        ASSERT_NE(cu->dispatch_wf(0, 0x100, 128, 256, 32), nullptr);
        auto *wave = cu->dispatch_wf(1, 0x100, 128, 256, 32);
        ASSERT_NE(wave, nullptr);
        ASSERT_GT(wave->vgpr_alloc().base, 0u);
        wave->set_exec(1);
        wave->set_mode_raw(1u << 25);
        wave->set_m0(c.mask);
        for (uint32_t reg = 0; reg < 256; ++reg) {
          cu->write_vgpr(wave->vgpr_alloc().base + reg, 0, 0x12340000u + reg);
        }
        cu->write_vgpr(wave->vgpr_alloc().base + 2, 0, 0);
        cu->write_vgpr(wave->vgpr_alloc().base + 3, 0, 0);
        const auto words =
            scratch ? cdna5::build_vscratch(cdna5::kScratchStoreBlock,
                                            {.saddr = 124, .sve = 1, .vsrc = c.source, .vaddr = 2})
                    : cdna5::build_vglobal(cdna5::kGlobalStoreBlock,
                                           {.saddr = 124, .vsrc = c.source, .vaddr = 2});
        auto decoder = Decoder::create(config.arch);
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        cu->track_memory_wait(*decoded.value(), *wave);
        ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded());
        const auto &data = *decoded.value()->data_as<VectorMemState>();
        for (uint32_t word = 0; word < 32; ++word) {
          if (!(c.mask & (uint32_t{1} << word))) {
            continue;
          }
          uint32_t captured = 0;
          std::memcpy(&captured, &data.store_data[word * sizeof(uint32_t)], sizeof(captured));
          EXPECT_EQ(captured, 0x12340000u + (c.source + word < 256 ? c.source + word : 0));
        }
        wave->set_m0(~c.mask);
        auto &state = *wave->memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Store), 1u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::X), 1u);
        if (waited) {
          state.wait(WaitCounterKind::X, 0);
        }
        const auto overwrite_words =
            cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = c.overwritten});
        auto overwrite = decoder->decode_window(overwrite_words, 0, error.emitter());
        ASSERT_TRUE(overwrite.succeeded()) << error.message();
        state.check_instruction(*overwrite.value(), *wave);
        EXPECT_EQ(cu->xcnt_diagnostic_count(), !waited && c.hazard);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      }
    }
  }
}

TEST(XcntExecutionTest, BlockStoreMaskedDataStillProtectsOverlappingAddress) {
  for (bool scratch : {false, true}) {
    SCOPED_TRACE(scratch);
    GpuMemory memory("block_address_memory");
    L2Cache l2("block_address_l2");
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 128;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "block_address_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 128, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    wf->set_mode_raw(1u << 25);
    wf->set_m0(1); // Disabled data words still supply the address: v33, or v[33:34].
    for (uint32_t reg = 32; reg < 64; ++reg) {
      cu->write_vgpr(wf->vgpr_alloc().base + reg, 0, 0);
    }
    const auto words =
        scratch ? cdna5::build_vscratch(cdna5::kScratchStoreBlock,
                                        {.saddr = 124, .sve = 1, .vsrc = 32, .vaddr = 33})
                : cdna5::build_vglobal(cdna5::kGlobalStoreBlock,
                                       {.saddr = 124, .vsrc = 32, .vaddr = 33});
    auto decoder = Decoder::create(config.arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    cu->track_memory_wait(*decoded.value(), *wf);
    ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
    auto &scoreboard = *wf->memory_wait_scoreboard();
    scoreboard.access({RegClass::VGPR, 35, 1}, 1, 0xf, true);
    EXPECT_EQ(cu->xcnt_diagnostic_count(), 0u);
    scoreboard.access({RegClass::VGPR, 33, 2}, 1, 0xf, true);
    EXPECT_EQ(cu->xcnt_diagnostic_count(), 1u);
  }
}

TEST(XcntExecutionTest, StoreDataIsProtectedAndSourceReadsAreAllowed) {
  for (unsigned wait = 0; wait < 4; ++wait) {
    SCOPED_TRACE(wait);
    std::vector<uint32_t> code;
    enable_multi_group_replay(code);
    for (unsigned v : {0u, 1u}) {
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1,
                                                 {.src0 = 128, .vdst = static_cast<uint8_t>(v)}));
    }
    append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                                  {.saddr = 0, .vsrc = 1, .vaddr = 0}));
    // A read of the replay source is legal and must not consume its protection.
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 257, .vdst = 2}));
    if (wait) {
      append_instruction(code, cdna5::build_sopp(wait == 1   ? cdna5::kSWaitXcntSopp
                                                 : wait == 2 ? cdna5::kSWaitLoadcntSopp
                                                             : cdna5::kSWaitStorecntSopp,
                                                 {.simm16 = 0}));
    }
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 129, .vdst = 1}));
    auto counts_result = run_xcnt_kernel(code);
    ASSERT_TRUE(counts_result.succeeded());
    const auto counts = std::move(counts_result).value();
    EXPECT_EQ(counts[0], wait == 1 || wait == 3 ? 0u : 1u);
    EXPECT_EQ(counts[1], 0u);
  }
}

TEST(XcntExecutionTest, CompletionAndReplaySettingsAreIndependent) {
  for (std::string_view memory : {"", "warn", "off"}) {
    for (std::string_view xcnt : {"", "warn", "off"}) {
      SCOPED_TRACE(std::format("memory={} xcnt={}", memory, xcnt));
      std::vector<uint32_t> code;
      append_instruction(code, make_s_load_b32_scaled_imm(4, 0, 0));
      append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 5}));
      append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 0}));
      auto counts_result = run_xcnt_kernel(code, xcnt, 32, memory);
      ASSERT_TRUE(counts_result.succeeded());
      const auto counts = std::move(counts_result).value();
      EXPECT_EQ(counts[0], xcnt == "warn" ? 1u : 0u);
      EXPECT_EQ(counts[1], memory != "off" ? 1u : 0u);
    }
  }
}

TEST(XcntExecutionTest, LaunchModesOverridePerCuSettings) {
  for (std::string_view mode : {"", "on", "off", "all"}) {
    SCOPED_TRACE(mode);
    std::vector<uint32_t> code;
    append_instruction(code, make_s_load_b32_scaled_imm(4, 0, 0));
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 5}));
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 0}));
    auto counts_result = run_xcnt_kernel(code, "warn", 32, "off", mode);
    ASSERT_TRUE(counts_result.succeeded());
    const auto counts = std::move(counts_result).value();
    EXPECT_EQ(counts[0], mode.empty() || mode == "all" ? 1u : 0u);
    EXPECT_EQ(counts[1], mode == "on" || mode == "all" ? 1u : 0u);
  }
}

TEST(XcntExecutionTest, ReplayOnlyCheckingRetainsCompletionOrdering) {
  for (unsigned wait = 0; wait < 4; ++wait) {
    SCOPED_TRACE(wait);
    std::vector<uint32_t> code;
    enable_multi_group_replay(code);
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
    append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                  {.saddr = 0, .vdst = 2, .vaddr = 0}));
    if (wait) {
      append_instruction(code, cdna5::build_sopp(wait == 1   ? cdna5::kSWaitXcntSopp
                                                 : wait == 2 ? cdna5::kSWaitLoadcntSopp
                                                             : cdna5::kSWaitStorecntSopp,
                                                 {.simm16 = 0}));
    }
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 129, .vdst = 0}));
    auto counts_result = run_xcnt_kernel(code, "warn", 32, "off");
    ASSERT_TRUE(counts_result.succeeded());
    EXPECT_EQ(counts_result.value(),
              (std::array<uint64_t, 2>{wait == 1 || wait == 2 ? 0u : 1u, 0}));
  }
}

TEST(XcntExecutionTest, InvalidDiagnosticSettingsAreRejected) {
  for (const auto &[json, message] :
       {std::pair{memory_wait_test_config("no"), "memory_wait_diagnostics must be warn or off"},
        std::pair{memory_wait_test_config("", "no"), "xcnt_diagnostics must be warn or off"}}) {
    SCOPED_TRACE(message);
    util::StringDiagnostic diagnostic;
    util::FailureOr<config::LoadedConfig> result =
        config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter());
    EXPECT_TRUE(result.failed());
    EXPECT_EQ(diagnostic.message(), message);
  }
}

TEST(XcntExecutionTest, SingleGroupVmemIsOutsideQualifiedCoverage) {
  std::vector<uint32_t> code;
  append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
  append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                {.saddr = 0, .vdst = 2, .vaddr = 0}));
  append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
  auto counts_result = run_xcnt_kernel(code);
  ASSERT_TRUE(counts_result.succeeded());
  EXPECT_EQ(counts_result.value(), (std::array<uint64_t, 2>{0, 0}));
}

TEST(XcntExecutionTest, GroupTransitionsAndVmemDestinationsProvideImplicitOrdering) {
  for (unsigned mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    std::vector<uint32_t> code;
    enable_multi_group_replay(code);
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 0, .sdst = 6}));
    for (uint8_t v : {0, 1}) {
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = v}));
    }
    if (mode == 0) {
      append_instruction(code, make_s_load_b32_scaled_imm(4, 3, 0));
    }
    append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                  {.saddr = 0, .vdst = 2, .vaddr = 0}));
    if (mode == 1) {
      append_instruction(code, make_s_load_b32_scaled_imm(4, 3, 0));
    }
    if (mode == 2) {
      append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                    {.saddr = 0, .vdst = 0, .vaddr = 1}));
    }
    if (mode == 0) {
      append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 6}));
    } else if (mode == 1) {
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
    } else {
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 1}));
    }
    auto counts_result = run_xcnt_kernel(code);
    ASSERT_TRUE(counts_result.succeeded());
    const auto counts = std::move(counts_result).value();
    EXPECT_EQ(counts[0], mode == 2 ? 1u : 0u);
    EXPECT_EQ(counts[1], 0u);
  }
}

TEST(XcntExecutionTest, ReplaySourcesUseTheExecutedHighVgprBank) {
  std::vector<uint32_t> code;
  enable_multi_group_replay(code);
  append_instruction(code, cdna5::build_sopp(cdna5::kSNopSopp, {.simm16 = 0}));
  append_instruction(code, cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 0x41}));
  append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
  append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                {.saddr = 0, .vdst = 2, .vaddr = 0}));
  append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 129, .vdst = 0}));
  auto counts_result = run_xcnt_kernel(code, "warn", 320);
  ASSERT_TRUE(counts_result.succeeded());
  EXPECT_EQ(counts_result.value(), (std::array<uint64_t, 2>{1, 0}));
}

TEST(XcntExecutionTest, ReplayAddressFootprintsHonorScratchAndBufferEnableBits) {
  GpuMemory memory("replay_memory");
  L2Cache l2("replay_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "replay_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  const RegisterAccess regs(*wf);
  auto decoder = Decoder::create(config.arch);
  auto check = [&](auto words, unsigned width, unsigned address_operand = 0) {
    util::StringDiagnostic error;
    auto inst = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(inst.succeeded()) << error.message();
    const auto address = regs.source_register(*inst.value()->src_operand(address_operand));
    ASSERT_EQ(address.has_value(), width != 0);
    if (address) {
      EXPECT_EQ(address->cls, RegClass::VGPR);
      EXPECT_EQ(address->index, 4u);
      EXPECT_EQ(address->width, width);
    }
    const auto data = regs.source_register(*inst.value()->src_operand(1 - address_operand));
    ASSERT_TRUE(data.has_value());
    EXPECT_EQ(data->index, 8u);
    EXPECT_EQ(data->width, 2u);
  };
  for (uint8_t enabled : {0, 1}) {
    check(cdna5::build_vscratch(cdna5::kScratchStoreB64Vscratch,
                                {.saddr = 0, .sve = enabled, .vsrc = 8, .vaddr = 4}),
          enabled);
  }
  for (uint8_t offen : {0, 1}) {
    for (uint8_t idxen : {0, 1}) {
      check(cdna5::build_vbuffer(
                cdna5::kBufferStoreB64Vbuffer,
                {.soffset = 124, .vdata = 8, .offen = offen, .idxen = idxen, .vaddr = 4}),
            offen + idxen, 1);
    }
  }
}

TEST(XcntExecutionTest, FlatReplayCompletionFollowsTheWholeRequestRoute) {
  GpuMemory memory("flat_replay_memory");
  L2Cache l2("flat_replay_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "flat_replay_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(3);
  wf->set_mode_raw(wf->mode_raw() | (1u << 25));
  auto decoder = Decoder::create(config.arch);
  for (bool load : {false, true}) {
    SCOPED_TRACE(load);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(
        cdna5::build_vflat(load ? cdna5::kFlatLoadB32Vflat : cdna5::kFlatStoreB32Vflat,
                           {.saddr = kModernNullSelector, .vdst = 8, .vsrc = 8, .vaddr = 0}),
        0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    const auto vmem_counter = load ? WaitCounterKind::Load : WaitCounterKind::Store;
    for (uint64_t shared_lanes : {0u, 1u, 2u, 3u}) {
      SCOPED_TRACE(shared_lanes);
      set_test_flat_domains(*cu, *wf, shared_lanes);
      for (auto waited : {vmem_counter, WaitCounterKind::Ds, WaitCounterKind::X}) {
        SCOPED_TRACE(static_cast<unsigned>(waited));
        auto &state = wf->ensure_memory_wait_scoreboard();
        state.clear();
        cu->track_memory_wait(*decoded.value(), *wf);
        ASSERT_EQ(state.outstanding(WaitCounterKind::X), 1u);
        unsigned reports = 0;
        state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        state.wait(waited, 0);
        state.access({RegClass::VGPR, 0, 2}, 3, 0xf, true);
        // Any global lane keeps replay sources protected until VMEM completes,
        // even when the first lane is LDS. Uniform shared requests use DS.
        const bool reusable = waited == WaitCounterKind::X ||
                              waited == (shared_lanes == 3 ? WaitCounterKind::Ds : vmem_counter);
        EXPECT_EQ(reports, reusable ? 0u : 1u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::X), reusable ? 0u : 1u);
      }
    }
  }
}

TEST(XcntExecutionTest, EmptyExecWithoutPendingTranslationsHasNoReplayDependency) {
  std::vector<uint32_t> code;
  enable_multi_group_replay(code);
  append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 126}));
  append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                {.saddr = 0, .vdst = 2, .vaddr = 0}));
  append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 129, .sdst = 126}));
  auto counts_result = run_xcnt_kernel(code);
  ASSERT_TRUE(counts_result.succeeded());
  EXPECT_EQ(counts_result.value(), (std::array<uint64_t, 2>{0, 0}));
}

TEST(XcntExecutionTest, EmptyExecStoreCannotUseAnOlderCompletionToDrainReplaySources) {
  for (bool previous_store : {false, true}) {
    for (unsigned wait = 0; wait < 3; ++wait) {
      SCOPED_TRACE(previous_store);
      SCOPED_TRACE(wait);
      std::vector<uint32_t> code;
      enable_multi_group_replay(code);
      append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
      if (previous_store) {
        append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                                      {.saddr = 0, .vsrc = 0, .vaddr = 0}));
        append_instruction(code, cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
      }
      append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                    {.saddr = 0, .vdst = 2, .vaddr = 0}));
      // This first overwrite diagnoses EXEC, leaving the address sources pending.
      append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 126}));
      append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                                    {.saddr = 0, .vsrc = 0, .vaddr = 0}));
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
      if (wait) {
        append_instruction(
            code, cdna5::build_sopp(wait == 1 ? cdna5::kSWaitXcntSopp : cdna5::kSWaitLoadcntSopp,
                                    {.simm16 = 0}));
      }
      // Scalar sources can be overwritten even with EXEC zero. Only a real load
      // completion or an X wait proves that this older address is safe to change.
      append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 0}));
      auto counts_result = run_xcnt_kernel(code);
      ASSERT_TRUE(counts_result.succeeded());
      EXPECT_EQ(counts_result.value(), (std::array<uint64_t, 2>{wait ? 1u : 2u, 0}));
    }
  }
}

// Compare the core's predicted footprint with execution's register accesses.
// Fixed-lane tests independently check the MFMA broadcast groups.
class MemoryWaitFootprintObserver final : public ExecutionPlugin {
public:
  MemoryWaitFootprintObserver() : ExecutionPlugin("wait_footprint_test") {}
  struct Access {
    std::array<uint64_t, 4> read{};
    std::array<uint64_t, 4> write{};
  };
  std::array<Access, 1024> accesses{};
  unsigned callbacks = 0;
  void onAmdgpuReadVgprLanes(const Wavefront *wf, uint32_t reg, uint64_t lanes,
                             uint8_t bytes) override {
    record(wf, reg, lanes, bytes, false);
  }
  void onAmdgpuWriteVgprLanes(const Wavefront *wf, uint32_t reg, uint64_t lanes,
                              uint8_t bytes) override {
    record(wf, reg, lanes, bytes, true);
  }
  void record(const Wavefront *wf, uint32_t reg, uint64_t lanes, uint8_t bytes, bool write) {
    if (!wf || reg < wf->vgpr_alloc().base) {
      return;
    }
    reg -= wf->vgpr_alloc().base;
    ASSERT_LT(reg, accesses.size());
    ++callbacks;
    auto &masks = write ? accesses[reg].write : accesses[reg].read;
    for (unsigned byte = 0; byte < 4; ++byte) {
      if (bytes & (1u << byte)) {
        masks[byte] |= lanes;
      }
    }
  }
};

// CDNA5 ISA 3.3.2.2. A VALU source outside the wave allocation starts
// at v0. A dual source keeps its two low bits. Waiting must protect
// the substituted word too, including the high word of a pair.
TEST_F(MemoryWaitOrderingTest, Cdna5OutOfRangeValuReadsTheFallbackRegisters) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 16));
  ASSERT_EQ(wf->vgpr_alloc().count, 16u);
  wf->set_exec_raw(1);
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  const auto base = wf->vgpr_alloc().base;
  const auto check = scalar_hazard_checker(*wf, false);
  const auto execute = [&](std::array<uint32_t, 2> words, uint16_t pending) {
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    SCOPED_TRACE(inst.value()->disassemble());
    check(words, {RegClass::VGPR, pending, 1}, true, WaitCounterKind::Load, 1);
    wf->ensure_memory_wait_scoreboard().clear();
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
  };

  for (bool outside : {false, true}) {
    SCOPED_TRACE(outside);
    for (uint32_t reg = 0; reg < 16; ++reg) {
      cu->write_vgpr(base + reg, 0, std::bit_cast<uint32_t>(100.0f + reg));
    }
    // v_dual_add_f32 v4, v22, v5 :: v_dual_mov_b32 v7, v23
    const std::array dual{0xc9100b00u | (outside ? 22u : 2u), 0x04060100u | (outside ? 23u : 3u)};
    for (uint16_t pending : {2, 3}) {
      ASSERT_NO_FATAL_FAILURE(execute(dual, pending));
      EXPECT_EQ(std::bit_cast<float>(cu->read_vgpr(base + 4, 0)), 207.0f);
      EXPECT_EQ(std::bit_cast<float>(cu->read_vgpr(base + 7, 0)), 103.0f);
    }
    // v_add_f32_e32 v2, v22, v1
    const uint32_t source = outside ? 22u : 0u;
    ASSERT_NO_FATAL_FAILURE(execute({0x06040300u | source, 0}, 0));
    EXPECT_EQ(std::bit_cast<float>(cu->read_vgpr(base + 2, 0)), 201.0f);

    for (uint32_t reg : {0u, 6u}) {
      const auto bits = std::bit_cast<uint64_t>(100.25 + reg);
      cu->write_vgpr(base + reg, 0, static_cast<uint32_t>(bits));
      cu->write_vgpr(base + reg + 1, 0, static_cast<uint32_t>(bits >> 32));
    }
    // v_add_f64_e32 v[4:5], v[22:23], v[6:7]
    ASSERT_NO_FATAL_FAILURE(execute({0x04080d00u | source, 0}, 1));
    const uint64_t bits = (uint64_t{cu->read_vgpr(base + 5, 0)} << 32) | cu->read_vgpr(base + 4, 0);
    EXPECT_EQ(std::bit_cast<double>(bits), 206.5);
  }
}
// Bank selection precedes the bounds check. Both source indices fit in
// eight bits, but selecting SRC0 bank 1 puts v22 outside this allocation.
TEST_F(MemoryWaitOrderingTest, Cdna5WideConversionUsesFallbackBeforeCheckingTheTuple) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 16));
  wf->set_exec_raw(1);
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  const auto base = wf->vgpr_alloc().base;
  cu->write_vgpr(base, 0, 0x22222222u); // Eight FP4 ones.
  cu->write_vgpr(base + 2, 0, 0x7f7f7f7fu);
  const auto check = scalar_hazard_checker(*wf, false);
  // v_cvt_scale_pk8_f16_fp4 v[8:11], v40, v2
  const std::array words{0xd69f0008u, 0x02020528u};
  auto inst = decoder->decode_window(words);
  ASSERT_TRUE(inst.succeeded());
  check(words, {RegClass::VGPR, 0, 1}, true, WaitCounterKind::Load, 1);
  wf->ensure_memory_wait_scoreboard().clear();
  ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
  for (unsigned i = 0; i < 4; ++i) {
    EXPECT_EQ(cu->read_vgpr(base + 8 + i, 0), 0x3c003c00u);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5OutOfRangeMatrixReadsTheFallbackTuple) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  wf->set_exec_raw(UINT32_MAX);
  const auto base = wf->vgpr_alloc().base;
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  const auto execute = [&](std::span<const uint32_t> words, float expected, uint16_t pending = 7) {
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    for (bool mixed : {false, true}) {
      const auto check = scalar_hazard_checker(*wf, mixed);
      check(words, {RegClass::VGPR, pending, 1}, true, WaitCounterKind::Load);
      check(words, {RegClass::VGPR, 60, 1}, false, WaitCounterKind::Load);
    }
    wf->ensure_memory_wait_scoreboard().clear();
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
    EXPECT_EQ(std::bit_cast<float>(cu->read_vgpr(base + 48, 0)), expected);
  };

  // A starts in range but crosses the boundary. All eight words come from v0:v7.
  for (uint32_t lane = 0; lane < 32; ++lane) {
    for (uint32_t i = 0; i < 8; ++i) {
      cu->write_vgpr(base + i, lane, 0x3c003c00u);
      cu->write_vgpr(base + 16 + i, lane, 0x3c003c00u);
    }
  }
  const auto dense =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p,
                         {.vdst = 48, .src0 = 256 + 60, .src1 = 256 + 16, .src2 = 128});
  ASSERT_NO_FATAL_FAILURE(execute(dense, 32.0f));

  // The scaled binding is constructed separately. Zero A and B leave C unchanged.
  for (uint32_t lane = 0; lane < 32; ++lane) {
    for (uint32_t i = 0; i < 48; ++i) {
      cu->write_vgpr(base + i, lane, i < 8 ? std::bit_cast<uint32_t>(1.0f) : 0u);
    }
  }
  const auto scales = cdna5::build_vop3p(0x35, {.src0 = 128, .src1 = 128, .src2 = 256});
  const auto body =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                         {.vdst = 48, .src0 = 256 + 16, .src1 = 256 + 32, .src2 = 256 + 64});
  const std::array scaled{scales[0], scales[1], body[0], body[1]};
  ASSERT_NO_FATAL_FAILURE(execute(scaled, 1.0f));

  // Sparse BF16F32 reads eight registers but writes four. C falls back
  // to v0:v7 even though D still fits at v60:v63. The index tuple is zero.
  const auto sparse =
      cdna5::build_vop3p(cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p,
                         {.vdst = 60, .src0 = 256 + 16, .src1 = 256 + 32, .src2 = 256 + 8});
  auto tied = decoder->decode_window(sparse);
  ASSERT_TRUE(tied.succeeded());
  for (bool mixed : {false, true}) {
    scalar_hazard_checker(*wf, mixed)(sparse, {RegClass::VGPR, 7, 1}, true, WaitCounterKind::Load);
  }
  wf->ensure_memory_wait_scoreboard().clear();
  ASSERT_TRUE(cu->execute_instruction(tied.value().get(), *wf).succeeded());
  EXPECT_EQ(cu->read_vgpr(base + 63, 0), 0x3f803f80u);
  EXPECT_EQ(cu->read_vgpr(base, 0), std::bit_cast<uint32_t>(1.0f));

  // Packed scales can borrow storage. An invalid selector must still use
  // the neutral E8M0 bytes here at v0, including without an observer.
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(base, lane, 0x7f7f7f7fu);
    for (uint32_t i = 16; i < 48; ++i) {
      cu->write_vgpr(base + i, lane, 0x38383838u);
    }
  }
  const auto packed = cdna5::build_vop3p(0x35, {.src0 = 256 + 64, .src1 = 128, .src2 = 256});
  const auto factors =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                         {.vdst = 48, .src0 = 256 + 16, .src1 = 256 + 32, .src2 = 128});
  const std::array product{packed[0], packed[1], factors[0], factors[1]};
  ASSERT_NO_FATAL_FAILURE(execute(product, 128.0f, 0));
}

TEST_F(MemoryWaitOrderingTest, Cdna5BankedHalfSourceChecksAndObservesFallbackBytes) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 272));
  wf->set_exec_raw(1);
  wf->set_vgpr_msb_mode(1);
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto observer = std::make_unique<MemoryWaitFootprintObserver>();
  auto *observed = observer.get();
  ASSERT_TRUE(group->add(std::move(observer)));
  cu->set_plugin_group(group);
  group->onInit();
  const auto base = wf->vgpr_alloc().base;
  cu->write_vgpr(base, 0, 0x40003c00u);       // high 2.0, low 1.0
  cu->write_vgpr(base + 1, 0, 0x3c00u);       // low 1.0
  cu->write_vgpr(base + 256, 0, 0x44003c00u); // high 4.0
  const auto check = scalar_hazard_checker(*wf, false);
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  for (bool outside : {false, true}) {
    SCOPED_TRACE(outside);
    // v_add_f16_e32 v4.l, v0.h (or v22.h), v1.l
    const std::array words{outside ? 0x64080396u : 0x64080380u};
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    check(words, {RegClass::VGPR, 0, 1}, outside, WaitCounterKind::Load, 1);
    check(words, {RegClass::VGPR, 256, 1}, !outside, WaitCounterKind::Load, 1);
    wf->ensure_memory_wait_scoreboard().clear();
    observed->accesses = {};
    ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
    EXPECT_EQ(cu->read_vgpr(base + 4, 0) & 0xffffu, outside ? 0x4200u : 0x4500u);
    const auto &read = observed->accesses[outside ? 0 : 256].read;
    EXPECT_EQ(read, (std::array<uint64_t, 4>{0, 0, 1, 1}));

    // e32 conversions rebuild a full-word operand for the selected half.
    const auto convert =
        cdna5::build_vop1(cdna5::kVCvtF32F16Vop1,
                          {.src0 = static_cast<uint16_t>(384 + (outside ? 22 : 0)), .vdst = 4});
    auto conversion = decoder->decode_window(convert);
    ASSERT_TRUE(conversion.succeeded());
    observed->accesses = {};
    ASSERT_TRUE(cu->execute_instruction(conversion.value().get(), *wf).succeeded());
    EXPECT_EQ(std::bit_cast<float>(cu->read_vgpr(base + 4, 0)), outside ? 2.0f : 4.0f);
    EXPECT_EQ(observed->accesses[outside ? 0 : 256].read, (std::array<uint64_t, 4>{0, 0, 1, 1}));
  }
}

void check_vector_footprints(rocjitsu::IsaFamily arch, unsigned wave_size, unsigned num_vgprs,
                             const std::vector<std::vector<uint32_t>> &cases, uint32_t m0 = 0,
                             uint8_t msb = 0, const std::function<void(Wavefront &)> &prepare = {},
                             bool load_interferes_with_preserved_bytes = false) {
  GpuMemory memory("footprint_memory");
  L2Cache l2("footprint_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = arch;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = num_vgprs;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "footprint_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, num_vgprs, wave_size);
  ASSERT_NE(wf, nullptr);
  wf->set_m0(m0);
  wf->set_vgpr_msb_mode(msb);
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto observer = std::make_unique<MemoryWaitFootprintObserver>();
  auto *observed = observer.get();
  group->add(std::move(observer));
  cu->set_plugin_group(group);
  group->onInit();
  auto decoder = Decoder::create(config.arch);
  for (const auto &words : cases) {
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &inst = *decoded.value();
    SCOPED_TRACE(inst.mnemonic());
    const uint64_t all = wave_size == 64 ? ~uint64_t{0} : uint64_t{0xffffffff};
    for (uint64_t exec : {all, uint64_t{1}, uint64_t{0xa5a5f0f012348001} & all, uint64_t{0}}) {
      SCOPED_TRACE(exec);
      wf->set_exec_raw(exec);
      if (prepare) {
        prepare(*wf);
      }
      observed->accesses = {};
      ASSERT_TRUE(cu->execute_instruction(&inst, *wf).succeeded());
      const auto expected = observed->accesses;
      if (prepare) {
        prepare(*wf);
      }
      const auto callbacks_before = observed->callbacks;
      // These operations do not change EXEC or their lane-select operand.
      ASSERT_EQ(wf->exec_raw(), exec);
      auto &state = wf->ensure_memory_wait_scoreboard();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      unsigned mismatches = 0;
      for (unsigned reg = 0; reg < num_vgprs; ++reg) {
        for (unsigned lane = 0; lane < wave_size; ++lane) {
          for (unsigned byte = 0; byte < 4; ++byte) {
            for (bool replay : {false, true}) {
              state.clear();
              reports = 0;
              const auto counter = replay ? WaitCounterKind::X : WaitCounterKind::Load;
              state.add({state.issue(counter),
                         0x100,
                         uint64_t{1} << lane,
                         {RegClass::VGPR, static_cast<uint16_t>(reg), 1},
                         counter,
                         static_cast<uint8_t>(1u << byte)});
              state.check_instruction(inst, *wf);
              auto lanes = expected[reg].write[byte] | (replay ? 0 : expected[reg].read[byte]);
              if (!replay && load_interferes_with_preserved_bytes) {
                // A pending load can clobber the preserved bytes of a partial write.
                // Replay sources still depend only on bytes actually written.
                for (auto written_lanes : expected[reg].write) {
                  lanes |= written_lanes;
                }
              }
              const bool hazard = lanes & (uint64_t{1} << lane);
              if ((reports != 0) != hazard) {
                ADD_FAILURE() << "v" << reg << " lane=" << lane << " byte=" << byte
                              << " replay=" << replay << " expected=" << hazard
                              << " reported=" << reports;
                if (++mismatches == 8) {
                  goto next_mask;
                }
              }
            }
          }
        }
      }
    next_mask:
      state.clear();
      EXPECT_EQ(observed->callbacks, callbacks_before);
    }
  }
  group->onShutdown();
}

TEST(MemoryWaitFootprintTest, Gfx10ValuAllocationMatchesExecutionRegisterCallbacks) {
  const std::vector<std::vector<uint32_t>> instructions{
      {0x7e060317},             // MOV v3, v23
      {0xd6ff0002, 0x02021e80}, // LSHLREV_B64 v[2:3], 0, v[15:16]
      {0x7e0602fa, 0xff005517}, // MOV_DPP v3, v23 quad_perm:[1,1,1,1]
      {0x7e0602f9, 0x00020617}, // MOV_SDWA v3, v23 src0_sel:BYTE_2
      {0x7e040517},             // READFIRSTLANE s2, v23
      {0xd70f6a17, 0x02020501}, // ADD_CO_U32 v23, vcc_lo, v1, v2
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    check_vector_footprints(arch, 32, 16, instructions);
  }
}

// Prediction must match execution for the RDNA1/2 native DPP conversions: they read only the
// converted SRC0 bytes, and with FI=0 and BOUND_CTRL=0 an inactive source lane suppresses the
// destination write (gfx1010/gfx1036 silicon). The non-DPP forms read the same bytes.
TEST(MemoryWaitFootprintTest, Gfx10NativeDppConversionsMatchExecutionFootprint) {
  const std::vector<std::vector<uint32_t>> cases{
      {0x5e0602fa, 0xff011100}, // CVT_PKRTZ_F16_F32_DPP v3, v0, v1 row_shr:1
      {0x7e0616fa, 0xff011100}, // CVT_F32_F16_DPP v3, v0 row_shr:1
      {0x7e061700},             // CVT_F32_F16 v3, v0
      {0x7e06a0fa, 0xff011100}, // CVT_F16_U16_DPP v3, v0 row_shr:1
      {0x7e06a100},             // CVT_F16_U16 v3, v0
      {0x7e0624fa, 0xff011100}, // CVT_F32_UBYTE1_DPP v3, v0 row_shr:1
      {0x7e0624fa, 0xff091100}, // CVT_F32_UBYTE1_DPP v3, v0 row_shr:1 bound_ctrl:1
      {0x7e062500},             // CVT_F32_UBYTE1 v3, v0
      {0xd5920003, 0x00000100}, // CVT_F32_UBYTE1_E64 v3, v0
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (const unsigned wave_size : {32u, 64u}) {
      check_vector_footprints(arch, wave_size, 8, cases);
    }
  }
}

// v_cvt_pkrtz_f16_f32_dpp v3, v0, v1 row_shr:1 with EXEC=2, FI=0, BOUND_CTRL=0: source lane 0
// is inactive, so lane 1 of v3 keeps its old value (gfx1010/gfx1036 silicon). A pending load
// into that lane is not overwritten, and a later read of v3 must still wait for it.
TEST(MemoryWaitFootprintTest, Gfx10PkrtzDppSuppressedLaneKeepsPendingLoad) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (const unsigned wave_size : {32u, 64u}) {
      SCOPED_TRACE(::testing::Message() << int(arch) << '/' << wave_size);
      GpuMemory memory("pkrtz_memory");
      L2Cache l2("pkrtz_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 8;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "pkrtz_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 104, 8, wave_size);
      ASSERT_NE(wf, nullptr);
      auto decoder = Decoder::create(arch);
      auto pkrtz = decoder->decode_window(std::vector<uint32_t>{0x5e0602fa, 0xff011100});
      auto move = decoder->decode_window(std::vector<uint32_t>{0x7e0a0303}); // V_MOV_B32 v5, v3
      ASSERT_TRUE(pkrtz.succeeded());
      ASSERT_TRUE(move.succeeded());
      wf->set_exec_raw(2);
      auto &state = wf->ensure_memory_wait_scoreboard();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      state.clear();
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 uint64_t{2},
                 {RegClass::VGPR, 3, 1},
                 WaitCounterKind::Load,
                 0xf});
      state.check_instruction(*pkrtz.value(), *wf);
      EXPECT_EQ(reports, 0u);
      state.check_instruction(*move.value(), *wf);
      EXPECT_EQ(reports, 1u);
      state.clear();
    }
  }
}

TEST(MemoryWaitFootprintTest, UbyteConversionsCheckOnlyTheSelectedSourceByte) {
  const std::vector<std::vector<uint32_t>> dpp{
      {0x7e0624fa, 0xff011100}, // CVT_F32_UBYTE1_DPP v3, v0 row_shr:1
      {0x7e0624fa, 0xff091100}, // bound_ctrl:1
      {0x7e062500},             // CVT_F32_UBYTE1 v3, v0
  };
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    auto cases = dpp;
    cases.push_back({0xd5920003, 0x00000100}); // CVT_F32_UBYTE1_E64 v3, v0
    for (const unsigned wave_size : {32u, 64u}) {
      check_vector_footprints(arch, wave_size, 8, cases);
    }
  }
  for (const auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    auto cases = dpp;
    cases.push_back({0xd1520003, 0x00000100});
    check_vector_footprints(arch, 64, 8, cases);
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 8, {{0x7e062500}});
}

TEST(MemoryWaitFootprintTest, NarrowDsAndBufferStoresCheckOnlyConsumedBytes) {
  std::vector<std::vector<uint32_t>> cases;
  for (auto opcode : {rdna3::kDsStoreB8Ds, rdna3::kDsStoreB16Ds, rdna3::kDsStoreB8D16HiDs,
                      rdna3::kDsStoreB16D16HiDs}) {
    const auto words = rdna3::build_ds(opcode, {.addr = 0, .data0 = 4});
    cases.emplace_back(words.begin(), words.end());
  }
  check_vector_footprints(rocjitsu::IsaFamily::Rdna3, 32, 16, cases);
  cases.clear();
  for (auto opcode : {rdna3::kBufferStoreB8Mubuf, rdna3::kBufferStoreB16Mubuf,
                      rdna3::kBufferStoreD16HiB8Mubuf, rdna3::kBufferStoreD16HiB16Mubuf}) {
    const auto words = rdna3::build_mubuf(opcode, {.vaddr = 0, .vdata = 4, .srsrc = 0, .offen = 1});
    cases.emplace_back(words.begin(), words.end());
  }
  // An unbound MUBUF skips VADDR, while an ordinary store reads each
  // addressed word. Both issue paths retain their VDATA byte footprints.
  for (const uint32_t format : {kRdnaFormat32, 0u}) {
    SCOPED_TRACE(format);
    check_vector_footprints(
        rocjitsu::IsaFamily::Rdna3, 32, 16, cases, 0, 0, [format](Wavefront &wf) {
          ASSERT_TRUE(RegisterAccess(wf).write_sgpr(wf.sgpr_alloc().base + 2, 64).succeeded());
          ASSERT_TRUE(RegisterAccess(wf)
                          .write_sgpr(wf.sgpr_alloc().base + 3, (2u << 28) | format)
                          .succeeded());
        });
  }
}

TEST(MemoryWaitFootprintTest, PackedConversionTracksSelectedScaleLanesAndBytes) {
  std::vector<std::vector<uint32_t>> cases;
  for (uint16_t opcode : {cdna5::kVCvtScalePk8F32Fp4Vop3, cdna5::kVCvtScalePk16F32Fp6Vop3,
                          cdna5::kVCvtScalePk8F32Fp8Vop3, cdna5::kVCvtScalePk8F32Bf8Vop3}) {
    const bool table37 =
        opcode == cdna5::kVCvtScalePk8F32Fp8Vop3 || opcode == cdna5::kVCvtScalePk8F32Bf8Vop3;
    for (uint8_t opsel = 0; opsel < (table37 ? 12 : 16); ++opsel) {
      const auto words =
          cdna5::build_vop3(opcode, {.vdst = 8, .opsel = opsel, .src0 = 256, .src1 = 260});
      cases.emplace_back(words.begin(), words.end());
    }
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 24, cases);
}

TEST(MemoryWaitFootprintTest, WriteLaneChecksOnlyTheSelectedDestinationLane) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    // All four targets encode v_writelane_b32 v3, s2, 7 identically. Also exercise
    // a dynamic selector in s5. The common fixture includes sparse and empty EXEC.
    check_vector_footprints(arch, 32, 16, {{0xd7610003, 0x02010e02}, {0xd7610003, 0x02000a02}}, 0,
                            0, [](Wavefront &wave) { wave.debug_write_sgpr(5, 19); });
  }
}

TEST(MemoryWaitFootprintTest, Cdna4HazardsMatchObservedVectorAccesses) {
  std::vector<std::vector<uint32_t>> cases;
  auto add = [&](auto words) { cases.emplace_back(words.begin(), words.end()); };
  add(cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 256, .vdst = 16}));
  add(cdna4::build_vop2(cdna4::kVFmacF32Vop2, {.src0 = 256, .vsrc1 = 4, .vdst = 16}));
  add(cdna4::build_vop3(cdna4::kVAddU32Vop3, {.vdst = 16, .src0 = 256, .src1 = 260}));
  add(cdna4::build_vop3p_mfma(cdna4::kVMfmaF3216x16x32F16Vop3pMfma,
                              {.vdst = 16, .src0 = 256, .src1 = 260, .src2 = 264}));
  add(cdna4::build_vop3p_mfma(
      cdna4::kVMfmaF3216x16x32F16Vop3pMfma,
      {.vdst = 16, .acc_cd = 1, .src0 = 256, .src1 = 260, .src2 = 264, .acc = 3}));
  add(cdna4::build_vop3(cdna4::kVReadlaneB32Vop3, {.vdst = 16, .src0 = 256, .src1 = 135}));
  add(cdna4::build_vop3(cdna4::kVWritelaneB32Vop3, {.vdst = 16, .src0 = 128, .src1 = 135}));
  add(cdna4::build_vop1(cdna4::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 16}));
  add(cdna4::build_vop3p(cdna4::kVMadMixF32Vop3p,
                         {.vdst = 16, .src0 = 256, .src1 = 260, .src2 = 264}));
  check_vector_footprints(rocjitsu::IsaFamily::Cdna4, 64, 512, cases);
}

TEST(MemoryWaitFootprintTest, MfmaShapesCheckEveryOperandAndSkipConstantAccumulators) {
  std::vector<std::vector<uint32_t>> cases;
  for (uint16_t accumulator : {uint16_t{288}, uint16_t{128}}) {
    for (uint16_t opcode :
         {cdna4::kVMfmaF6416x16x4F64Vop3pMfma, cdna4::kVMfmaI3216x16x64I8Vop3pMfma,
          cdna4::kVMfmaF324x4x116bF32Vop3pMfma}) {
      const auto words = cdna4::build_vop3p_mfma(
          opcode, {.vdst = 64, .src0 = 256, .src1 = 272, .src2 = accumulator});
      cases.emplace_back(words.begin(), words.end());
    }
    // Mixed FP8/FP4 inputs occupy different numbers of source registers.
    const auto words = cdna4::build_vop3p_mfma(
        cdna4::kVMfmaF3216x16x128F8f6f4Vop3pMfma,
        {.vdst = 64, .cbsz = 0, .src0 = 256, .src1 = 272, .src2 = accumulator, .blgp = 4});
    cases.emplace_back(words.begin(), words.end());
    // F64 ignores CBSZ/ABID and uses BLGP for negation, not lane selection.
    const auto f64 =
        cdna4::build_vop3p_mfma(cdna4::kVMfmaF6416x16x4F64Vop3pMfma, {.vdst = 64,
                                                                      .cbsz = 2,
                                                                      .abid = 1,
                                                                      .src0 = 256,
                                                                      .src1 = 272,
                                                                      .src2 = accumulator,
                                                                      .blgp = 7});
    cases.emplace_back(f64.begin(), f64.end());
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna4, 64, 80, cases);
}

TEST(MemoryWaitFootprintTest, MfmaBroadcastChecksOnlySelectedSourceLanes) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                          rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(static_cast<int>(arch));
    std::vector<std::vector<uint32_t>> cases;
    for (const auto [cbsz, abid, blgp] : {std::array<uint8_t, 3>{2, 1, 4},
                                          {0, 0, 1},
                                          {1, 1, 2},
                                          {4, 15, 3},
                                          {3, 6, 7},
                                          {2, 1, 5},
                                          {2, 1, 6}}) {
      for (uint16_t opcode :
           {cdna4::kVMfmaI324x4x416bI8Vop3pMfma, cdna4::kVMfmaF324x4x116bF32Vop3pMfma}) {
        // These GFX9 encodings share their opcodes and broadcast fields across
        // CDNA1-4. Compare checks against the reads made by each target's executor.
        const auto words = cdna4::build_vop3p_mfma(opcode, {.vdst = 64,
                                                            .cbsz = cbsz,
                                                            .abid = abid,
                                                            .src0 = 256,
                                                            .src1 = 272,
                                                            .src2 = 288,
                                                            .blgp = blgp});
        cases.emplace_back(words.begin(), words.end());
      }
    }
    check_vector_footprints(arch, 64, 512, cases);
  }
}

void check_mfma_broadcast_loads(rocjitsu::IsaFamily arch, uint8_t cbsz, uint8_t abid, uint8_t blgp,
                                const std::array<uint64_t, 2> &checked_lanes,
                                uint16_t opcode = cdna4::kVMfmaF324x4x116bF32Vop3pMfma,
                                uint8_t a_load_register = 0) {
  GpuMemory memory("mfma_wait_memory");
  L2Cache l2("mfma_wait_l2");
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 512;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "mfma_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 512, 64);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(arch);
  util::StringDiagnostic error;
  const auto words = cdna4::build_vop3p_mfma(opcode, {.vdst = 64,
                                                      .cbsz = cbsz,
                                                      .abid = abid,
                                                      .src0 = 256,
                                                      .src1 = 272,
                                                      .src2 = 288,
                                                      .blgp = blgp});
  auto mfma = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(mfma.succeeded()) << error.message();
  const auto wait_words = cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0});
  auto wait = decoder->decode_window(wait_words, 0, error.emitter());
  ASSERT_TRUE(wait.succeeded()) << error.message();
  auto &state = wf->ensure_memory_wait_scoreboard();
  std::vector<MemoryWaitScoreboard::Hazard> hazards;

  for (unsigned source = 0; source < 2; ++source) {
    const uint8_t reg = source == 0 ? a_load_register : 16;
    SCOPED_TRACE(static_cast<unsigned>(reg));
    const auto load_words = cdna4::build_flat(cdna4::kFlatLoadDwordFlat,
                                              {.seg = 2, .addr = 4, .saddr = 127, .vdst = reg});
    auto load = decoder->decode_window(load_words, 0, error.emitter());
    ASSERT_TRUE(load.succeeded()) << error.message();
    for (unsigned lane = 0; lane < 64; ++lane) {
      SCOPED_TRACE(lane);
      for (uint64_t exec : {~uint64_t{0}, uint64_t{1}, uint64_t{0}}) {
        SCOPED_TRACE(exec);
        for (bool waited : {false, true}) {
          SCOPED_TRACE(waited);
          state.clear();
          hazards.clear();
          wf->pc = 0x100;
          wf->set_exec_raw(uint64_t{1} << lane);
          // Track the decoded load without completing its memory pipeline.
          cu->track_memory_wait(*load.value(), *wf);
          ASSERT_EQ(state.events().size(), 1u);
          EXPECT_EQ(state.events()[0].reg, (RegisterRef{RegClass::VGPR, reg, 1}));
          EXPECT_EQ(state.events()[0].lanes, uint64_t{1} << lane);
          wf->set_exec_raw(exec);
          if (waited) {
            state.before(*wait.value(), arch);
          }
          state.bind(0x108, &hazards, [](void *context, const auto &hazard) {
            static_cast<decltype(hazards) *>(context)->push_back(hazard);
          });
          state.check_instruction(*mfma.value(), *wf);
          const bool expected = !waited && (checked_lanes[source] & (uint64_t{1} << lane));
          ASSERT_EQ(hazards.size(), expected ? 1u : 0u);
          if (expected) {
            EXPECT_EQ(hazards[0].reg, (RegisterRef{RegClass::VGPR, reg, 1}));
            EXPECT_EQ(hazards[0].producer.pc, 0x100u);
            EXPECT_EQ(hazards[0].consumer_pc, 0x108u);
            EXPECT_EQ(hazards[0].producer.counter, WaitCounterKind::Load);
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx908MfmaChecksFullWaveAGrouping) {
  // gfx908 retains full-wave grouping for A. AMD's matrix calculator selects
  // adjacent blocks instead; docs/memory-wait-diagnostics.md describes the difference.
  check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna1, 2, 1, 4, {0xffff0000, 0xffff});
  check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna1, 1, 0, 0, {0xffffffff, ~uint64_t{0}},
                             cdna1::kVMfmaF3216x16x1f32Vop3pMfma);
}

TEST(MemoryWaitExecutionTest, Gfx908PackedF16MfmaChecksSecondARegister) {
  constexpr auto opcode = cdna1::kVMfmaF324x4x4f16Vop3pMfma;
  check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna1, 2, 1, 0, {0xffff0000, ~uint64_t{0}},
                             opcode, 1);
  check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna1, 0, 0, 0, {~uint64_t{0}, ~uint64_t{0}},
                             opcode, 1);
}

TEST(MemoryWaitExecutionTest, BatchedMfmaUsesAdjacentABlocksOnCdna2ThroughCdna4) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    check_mfma_broadcast_loads(arch, 2, 1, 4, {0x00f000f000f000f0, 0xffff});
  }
}

TEST(MemoryWaitExecutionTest, Gfx950MfmaOversizedF32GroupsReadFirstSixteenALanes) {
  check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna4, 3, 1, 4, {0xffff, 0xffff},
                             cdna4::kVMfmaF3216x16x14bF32Vop3pMfma);
}

TEST(MemoryWaitExecutionTest, Gfx950SingleBatchI8MfmaReadsBothFullOperands) {
  check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna4, 2, 1, 4, {~uint64_t{0}, ~uint64_t{0}},
                             cdna4::kVMfmaI3216x16x64I8Vop3pMfma);
}

TEST(MemoryWaitExecutionTest, MfmaBBroadcastChecksFixedLaneGroups) {
  // CDNA4 ISA (5-August-2025), section 7.1.6.3, Table 29, and the AMD matrix
  // calculator's BLGP table (including selector 7). Fixed expectations keep
  // these checks independent of the permutation shared with execution.
  constexpr std::array<uint64_t, 8> lanes{
      0xffffffffffffffff, 0x00000000ffffffff, 0xffffffff00000000, 0xffffffffffffffff,
      0x000000000000ffff, 0x00000000ffff0000, 0x0000ffff00000000, 0xffff000000000000};
  for (uint8_t blgp = 0; blgp < lanes.size(); ++blgp) {
    SCOPED_TRACE(static_cast<unsigned>(blgp));
    check_mfma_broadcast_loads(rocjitsu::IsaFamily::Cdna4, 0, 0, blgp, {~uint64_t{0}, lanes[blgp]});
  }
}

TEST(MemoryWaitFootprintTest, DualFmacHazardsMatchObservedVectorAccesses) {
  std::vector<std::vector<uint32_t>> cases;
  // VOPD X is FMAC. Exercise Y's FMAC, MOV, integer ADD and shift slots,
  // including the destination reads tied to the FMAC slots.
  for (unsigned opy : {0u, 8u, 16u, 17u}) {
    cases.push_back({(0x32u << 26) | (opy << 17) | (4u << 9) | 256u,
                     (16u << 24) | (8u << 17) | (12u << 9) | 264u});
  }
  check_vector_footprints(rocjitsu::IsaFamily::Rdna3, 32, 256, cases);
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 512, cases);
}

TEST(MemoryWaitFootprintTest, DualArithmeticHazardsMatchObservedVectorAccesses) {
  // DOT2ACC reads its tied destination. The other slot uses two ordinary sources.
  const std::vector<uint32_t> dot_add = {(0x32u << 26) | (12u << 22) | (4u << 17) | (4u << 9) |
                                             256u,
                                         (12u << 24) | (6u << 17) | (5u << 9) | 257u};
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    check_vector_footprints(arch, 32, 16, {dot_add});
  }

  // VOPD3 can consume three independent sources per slot, with different widths.
  const auto pair = make_vopd3_pair({VopdOp::FmaF64, vopd_src0_vgpr(0), 4, 8, 12},
                                    {VopdOp::FmaF32, vopd_src0_vgpr(2), 6, 10, 14});
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 16, {{pair.begin(), pair.end()}});
}

TEST(MemoryWaitFootprintTest, ValuPermutationsCheckConsumedLanesBeforeExecution) {
  struct Case {
    std::vector<uint32_t> words;
    uint64_t exec;
    std::array<uint64_t, 3> reads; // v1, v2, v4
    std::array<uint64_t, 3> writes;
    rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna5;
  };
  std::vector<Case> cases;
  auto add = [&](auto words, uint64_t exec, std::array<uint64_t, 3> reads,
                 std::array<uint64_t, 3> writes) {
    cases.push_back({{words.begin(), words.end()}, exec, reads, writes});
  };
  add(rdna3::build_vop1(rdna3::kVPermlane64B32Vop1, {.src0 = 258, .vdst = 1}), 1,
      {0, uint64_t{1} << 32, 0}, {1, 0, 0});
  cases.back().arch = rocjitsu::IsaFamily::Rdna3;
  for (unsigned control : {0u, 1u, 2u, 3u}) {
    for (bool cross : {false, true}) {
      const auto source = uint64_t{1} << (cross ? 21 : 5);
      const auto reads = control & 1 ? source : 0;
      const auto writes = control ? 1u : 0u;
      add(cdna5::build_vop3(cross ? cdna5::kVPermlanex16B32Vop3 : cdna5::kVPermlane16B32Vop3,
                            {.vdst = 1,
                             .opsel = static_cast<uint8_t>(control),
                             .src0 = 258,
                             .src1 = 4,
                             .src2 = 5}),
          1, {0, reads, 0}, {writes, 0, 0});
      add(cdna5::build_vop3(
              cross ? cdna5::kVPermlanex16VarB32Vop3 : cdna5::kVPermlane16VarB32Vop3,
              {.vdst = 1, .opsel = static_cast<uint8_t>(control), .src0 = 258, .src1 = 260}),
          1, {0, reads, 1}, {writes, 0, 0});
    }
  }
  for (auto opcode :
       {cdna5::kVPermlaneBcastB32Vop3, cdna5::kVPermlaneDownB32Vop3, cdna5::kVPermlaneXorB32Vop3}) {
    add(cdna5::build_vop3(opcode, {.vdst = 1, .src0 = 258, .src1 = 133, .src2 = 136}), 1,
        {0, 1u << 5, 0}, {1, 0, 0});
  }
  add(cdna5::build_vop3(cdna5::kVPermlaneUpB32Vop3,
                        {.vdst = 1, .src0 = 258, .src1 = 133, .src2 = 136}),
      1u << 7, {0, 1u << 2, 0}, {1u << 7, 0, 0});
  add(cdna5::build_vop3(cdna5::kVPermlaneDownB32Vop3,
                        {.vdst = 1, .src0 = 258, .src1 = 133, .src2 = 136}),
      1u << 7, {0, 1u << 7, 0}, {1u << 7, 0, 0});
  add(cdna5::build_vop1(cdna5::kVPermlane16SwapB32Vop1, {.src0 = 258, .vdst = 1}), 1,
      {1u << 16, 0, 0}, {0, 1, 0});
  add(cdna5::build_vop1(cdna5::kVPermlane16SwapB32Vop1, {.src0 = 258, .vdst = 1}), 1u << 16,
      {0, 1, 0}, {1u << 16, 0, 0});

  for (const auto &test : cases) {
    GpuMemory memory("permlane_memory");
    L2Cache l2("permlane_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = test.arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "permlane_cu", config, &memory, &l2));
    auto *wf =
        cu->dispatch_wf(0, 0x100, 104, 32, test.arch == rocjitsu::IsaFamily::Rdna3 ? 64 : 32);
    ASSERT_NE(wf, nullptr);
    ASSERT_TRUE(RegisterAccess(*wf).write_sgpr(wf->sgpr_alloc().base + 4, 0x55555555).succeeded());
    ASSERT_TRUE(RegisterAccess(*wf).write_sgpr(wf->sgpr_alloc().base + 5, 0x55555555).succeeded());
    for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(wf->vgpr_alloc().base + 4, lane, 5);
    }
    auto decoder = Decoder::create(config.arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(test.words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &inst = *decoded.value();
    SCOPED_TRACE(inst.mnemonic());
    SCOPED_TRACE(test.exec);
    wf->set_exec(test.exec);
    for (bool replay : {false, true}) {
      for (unsigned operand = 0; operand < 3; ++operand) {
        for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
          const unsigned reg = operand == 0 ? 1 : operand == 1 ? 2 : 4;
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          const auto counter = replay ? WaitCounterKind::X : WaitCounterKind::Ds;
          state.add({state.issue(counter),
                     0x100,
                     uint64_t{1} << lane,
                     {RegClass::VGPR, static_cast<uint16_t>(reg), 1},
                     counter,
                     0xf});
          state.check_instruction(inst, *wf);
          const uint64_t expected = test.writes[operand] | (replay ? 0 : test.reads[operand]);
          EXPECT_EQ(reports != 0, bool(expected & (uint64_t{1} << lane)))
              << "reg=" << reg << " lane=" << lane << " replay=" << replay;
        }
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, MixedPrecisionChecksOnlyConsumedAndWrittenHalves) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    std::vector<std::vector<uint32_t>> cases;
    auto add = [&](auto words) { cases.emplace_back(words.begin(), words.end()); };
    for (uint8_t selection : {0, 1, 7}) {
      for (uint8_t half_sources : {0, 3}) {
        for (unsigned output : {0u, 1u, 2u}) {
          if (arch == rocjitsu::IsaFamily::Cdna4) {
            const uint16_t opcodes[] = {cdna4::kVMadMixF32Vop3p, cdna4::kVMadMixloF16Vop3p,
                                        cdna4::kVMadMixhiF16Vop3p};
            add(cdna4::build_vop3p(opcodes[output],
                                   {.vdst = 8,
                                    .op_sel = selection,
                                    .op_sel_hi_2 = static_cast<uint8_t>(half_sources != 0),
                                    .src0 = 256,
                                    .src1 = 258,
                                    .src2 = 260,
                                    .op_sel_hi = half_sources}));
          } else if (arch == rocjitsu::IsaFamily::Rdna3) {
            const uint16_t opcodes[] = {rdna3::kVFmaMixF32Vop3p, rdna3::kVFmaMixloF16Vop3p,
                                        rdna3::kVFmaMixhiF16Vop3p};
            add(rdna3::build_vop3p(opcodes[output],
                                   {.vdst = 8,
                                    .op_sel = selection,
                                    .op_sel_hi_2 = static_cast<uint8_t>(half_sources != 0),
                                    .src0 = 256,
                                    .src1 = 258,
                                    .src2 = 260,
                                    .op_sel_hi = half_sources}));
          } else {
            const uint16_t opcodes[] = {cdna5::kVFmaMixF32Vop3p, cdna5::kVFmaMixloF16Vop3p,
                                        cdna5::kVFmaMixhiF16Vop3p};
            add(cdna5::build_vop3p(opcodes[output],
                                   {.vdst = 8,
                                    .opsel = selection,
                                    .opsel_hi_2 = static_cast<uint8_t>(half_sources != 0),
                                    .src0 = 256,
                                    .src1 = 258,
                                    .src2 = 260,
                                    .opsel_hi = half_sources}));
          }
        }
      }
    }
    check_vector_footprints(arch, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32, 16, cases);
  }
}

TEST(MemoryWaitFootprintTest, PackedArithmeticUsesSelectedHalvesIncludingFmacDestination) {
  std::vector<std::vector<uint32_t>> cases;
  for (unsigned source_half : {0u, 128u}) {
    for (unsigned destination_half : {0u, 128u}) {
      for (auto opcode : {rdna3::kVAddF16Vop2, rdna3::kVMulF16Vop2, rdna3::kVFmacF16Vop2}) {
        const auto words =
            rdna3::build_vop2(opcode, {.src0 = static_cast<uint16_t>(258 + source_half),
                                       .vsrc1 = static_cast<uint8_t>(4 + source_half),
                                       .vdst = static_cast<uint8_t>(8 + destination_half)});
        cases.emplace_back(words.begin(), words.end());
      }
    }
  }
  check_vector_footprints(rocjitsu::IsaFamily::Rdna3, 32, 16, cases);
}

TEST(MemoryWaitFootprintTest, Cdna1ValuTracksTheAllocatedSourceWords) {
  check_vector_footprints(
      rocjitsu::IsaFamily::Cdna1, 64, 16,
      {{0x7e0203ff},   // v_mov_b32 v1,v255 reads v0.
       {0x7e0a05ff},   // v_readfirstlane_b32 s5,v255 reads the selected lane of v0.
       {0x7dd4050f},   // v_cmp_eq_u64 vcc,v[15:16],v[2:3] reads v15 and v0.
       {0x33fe0501}}); // Unallocated ADD_CO destination suppresses both results.
}

TEST(MemoryWaitFootprintTest, MatrixIndexingLeavesAccumulatorBankUnchanged) {
  std::vector<std::vector<uint32_t>> cases;
  for (bool accumulators : {false, true}) {
    const auto words = cdna3::build_vop3p_mfma(cdna3::kVMfmaF3216x16x8Xf32Vop3pMfma,
                                               {.vdst = 16,
                                                .acc_cd = accumulators,
                                                .src0 = 256,
                                                .src1 = 260,
                                                .src2 = 264,
                                                .acc = static_cast<uint8_t>(accumulators ? 3 : 0)});
    cases.emplace_back(words.begin(), words.end());
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna3, 64, 512, cases, 0xf004, 0,
                          [](Wavefront &wf) { wf.set_mode_raw(wf.mode_raw() | (1u << 27)); });
}

TEST(MemoryWaitFootprintTest, True16MovesMatchObservedBytes) {
  std::vector<std::vector<uint32_t>> cases;
  auto add = [&](auto words) { cases.emplace_back(words.begin(), words.end()); };
  for (unsigned src_hi : {0u, 1u}) {
    for (unsigned dst_hi : {0u, 1u}) {
      add(cdna5::build_vop1(cdna5::kVMovB16Vop1,
                            {.src0 = static_cast<uint16_t>(256 + src_hi * 128),
                             .vdst = static_cast<uint8_t>(16 + dst_hi * 128)}));
      add(cdna5::build_vop3(
          cdna5::kVMovB16Vop3,
          {.vdst = 16, .opsel = static_cast<uint8_t>(src_hi | (dst_hi << 3)), .src0 = 256}));
    }
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 512, cases);
}

TEST(MemoryWaitFootprintTest, ScalarAndInlineSourcesAreNotVectorRegisterNumbers) {
  std::vector<std::vector<uint32_t>> cases;
  for (uint16_t selector : {1, 128, 129, 160, 193, 240, 241, 242, 243}) {
    const auto words =
        cdna5::build_vop2(cdna5::kVAndB32Vop2, {.src0 = selector, .vsrc1 = 4, .vdst = 8});
    cases.emplace_back(words.begin(), words.end());
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 512, cases);
}

template <typename Raw, typename Words>
void add_vop3_dpp16_footprint_case(std::vector<std::vector<uint32_t>> &cases, const Words &base) {
  static_assert(sizeof(Raw) == 3 * sizeof(uint32_t));
  auto raw = std::bit_cast<Raw>(std::array<uint32_t, 3>{base[0], base[1], 0});
  raw.vsrc0 = 2;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.bank_mask = 0xf;
  raw.row_mask = 0x1;
  const auto words = std::bit_cast<std::array<uint32_t, 3>>(raw);
  cases.emplace_back(words.begin(), words.end());
}

TEST(MemoryWaitFootprintTest, Gfx10HalfArithmeticReadsOnlySelectedBytes) {
  std::vector<std::vector<uint32_t>> cases;
  for (unsigned opcode : {50u, 51u, 52u, 53u}) {
    const uint32_t compact = (opcode << 25) | (2u << 17) | (4u << 9);
    cases.push_back({0xd5000002u | (opcode << 16), 0x02020903u});
    cases.push_back({compact | 259u});
    cases.push_back({compact | 250u, 0xff00e403u}); // DPP16
    cases.push_back({compact | 249u, 0x06050603u}); // SDWA SRC0 WORD_1
  }
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (unsigned wave_size : {32u, 64u}) {
      check_vector_footprints(arch, wave_size, 16, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, Fp16ComparisonsTrackOnlyTheSelectedGfx10Bytes) {
  // VOPC and VOP3 share the low halves. CLAMP and the VOP3 OP_SEL bits
  // do not select a different source half on GFX10 compares.
  const std::vector<std::vector<uint32_t>> cases{{0x7d940903u},
                                                 {0xd4ca000au, 0x02020903u},
                                                 {0xd4ca800au, 0x02020903u},
                                                 {0xd4ca980au, 0x02020903u}};
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (const unsigned wave : {32u, 64u}) {
      check_vector_footprints(arch, wave, 16, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, RdnaDppPackF16WaitsOnRhsUnderIncomingExec) {
  const std::vector<std::vector<uint32_t>> cases{
      {0xd7120804, 0x000202fa, 0x0f051100}, // Packed normalized conversion, selected high A.
      {0xd7110814, 0x00022afa, 0x0f051114}, // Row mask excludes all destinations.
      {0xd7110814, 0x00022afa, 0xff011114}, // FI=0, BC=0 excludes inactive shifted sources.
  };
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(arch, width, 32, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, MixedFmaDppReadsRoutedAAndSelectedBCBytes) {
  const std::vector<std::vector<uint32_t>> cases{
      {0xcc207716, 0xbbca2afa, 0xff051114}, // Three FP16 inputs, high inline C.
      {0xcc212314, 0x6c5a2aea, 0xde54c114}, // DPP8 FI reads an inactive low-half A, D=A.
  };
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(arch, width, 32, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, Rdna4DppFp8ConversionsObserveByteWritesAndRoutedWordReads) {
  const std::vector<std::vector<uint32_t>> widen{
      {0x7e28d8ea, 0xde54c114},             // Compact FP8 DPP8, D=A.
      {0xd5ed1814, 0x000000fa, 0xff011114}, // BF8 byte 3, row shift and aliased D=A.
  };
  const std::vector<std::vector<uint32_t>> narrow{
      {0xd76a021e, 0x20003cfa, 0x7f0d1114}, // Packed BF8 low half, masked row, SGPR B.
      {0xd769401e, 0x00003cea, 0xde54c114}, // Packed FP8 high half, DPP8.
      {0xd76b011e, 0x00003cea, 0xde54c114}, // Stochastic destination byte 0.
      {0xd76b201e, 0x00003cea, 0xde54c114}, // Byte 1, DPP8 with scalar seed.
      {0xd76c4015, 0x00003cfa, 0xff051114}, // Byte 2, DPP16.
      {0xd76c601e, 0x20003cfa, 0xff051114}, // Byte 3, negative input.
  };
  for (unsigned size : {32u, 64u}) {
    check_vector_footprints(rocjitsu::IsaFamily::Rdna4, size, 32, widen);
    check_vector_footprints(rocjitsu::IsaFamily::Rdna4, size, 32, narrow, 0, 0, {},
                            /*load_interferes_with_preserved_bytes=*/true);
  }
}

// Compact F16 DWORD consumes its low half unless the SDWA sign modifier
// opens the full word. Byte and word selectors keep their physical position.
TEST(MemoryWaitFootprintTest, Gfx10SdwaFloatCompareWaitsMatchSelectedBytes) {
  const std::vector<std::vector<uint32_t>> cases{
      {0x7d942af9, 0x06060014}, // F16 CMP EQ, DWORD/DWORD
      {0x7d942af9, 0x06160014}, // DWORD/DWORD, NEG A
      {0x7d942af9, 0x26060014}, // DWORD/DWORD, ABS B
      {0x7db42af9, 0x04050014}, // F16 CMPX EQ, high A, low B
      {0x7c042af9, 0x01000014}, // F32 CMP EQ, BYTE_0/BYTE_1
      {0x7d902af9, 0x24150014}, // F16 CMP F, NEG high A, ABS low B
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (unsigned wave : {32u, 64u}) {
      for (const auto &encoding : cases) {
        SCOPED_TRACE(testing::Message()
                     << arch << " W" << wave << " extension=" << std::hex << encoding[1]);
        check_vector_footprints(arch, wave, 32, {encoding});
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, MullitDppReadsOriginalBCAndRoutedA) {
  const std::vector<std::vector<uint32_t>> cases{
      {0xd618841e, 0x845a2aea, 0xde54c114}, // DPP8 CLAMP with B/C VGPRs.
      {0xd6180414, 0xe87e2afa, 0xff051114}, // Row shift, D=A and SGPR C.
  };
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(arch, width, 32, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, DppCompareWaitsMatchUnpermutedReadsAndModifierStaging) {
  // Keep SRC0's modifier staging and compare SRC1's acquisition against
  // the applied row and bank masks, including each selected FP16 half.
  const std::vector<std::vector<uint32_t>> cases{
      {0xd402000au, 0x000202fau, 0x1f00e400u},
      {0xd402100au, 0x000202fau, 0x1f00e400u},
      {0xd402000au, 0x000202fau, 0xf100e400u},
      {0x7c0402fau, 0x1f00e400u},  // Compact DPP.
      {0x7c0402fau, 0x1f40e400u}}; // Compact SRC1 NEG stages its operand under the original EXEC.
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (const unsigned wave : {32u, 64u}) {
      check_vector_footprints(arch, wave, 16, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, InterpolationReadsQuadCoefficients) {
  // These six VINTERP encodings share opcode, VGPR and modifier fields on GFX11 and GFX12.
  std::vector<std::vector<uint32_t>> cases;
  for (const auto opcode :
       {rdna3::kVInterpP10F32Vinterp, rdna3::kVInterpP2F32Vinterp, rdna3::kVInterpP10F16F32Vinterp,
        rdna3::kVInterpP2F16F32Vinterp, rdna3::kVInterpP10RtzF16F32Vinterp,
        rdna3::kVInterpP2RtzF16F32Vinterp}) {
    const bool half = opcode >= rdna3::kVInterpP10F16F32Vinterp;
    const bool p2 =
        opcode == rdna3::kVInterpP2F16F32Vinterp || opcode == rdna3::kVInterpP2RtzF16F32Vinterp;
    for (uint8_t selection : {uint8_t{0}, uint8_t(p2 ? 9 : 5)}) {
      if (!half && selection) {
        continue;
      }
      const auto words = rdna3::build_vinterp(
          opcode, {.vdst = 3, .op_sel = selection, .src0 = 256, .src1 = 257, .src2 = 258});
      cases.emplace_back(words.begin(), words.end());
    }
  }
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (const unsigned wave_size : {32u, 64u}) {
      check_vector_footprints(arch, wave_size, 16, cases);
    }
  }
}

// NULL is a whole-wave zero condition even when the adjacent M0 register is nonzero.
TEST(MemoryWaitFootprintTest, Wave64CndmaskNullIgnoresM0) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    const auto words = rdna4::build_vop3(rdna4::kVCndmaskB32Vop3,
                                         {.vdst = 5, .src0 = 257, .src1 = 258, .src2 = 124});
    check_vector_footprints(arch, 64, 256, {{words.begin(), words.end()}}, /*m0=*/1);
  }
}

TEST(MemoryWaitFootprintTest, DppUsesPhysicalSourceLanesAndMaskedDestinations) {
  for (const auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    std::vector<std::vector<uint32_t>> cases;
    for (uint32_t control : {0u, 0xb1u, 0x111u, 0x142u}) {
      for (bool bound : {false, true}) {
        for (uint32_t destination : {2u, 5u}) {
          const uint32_t extension =
              2u | (control << 8) | (uint32_t{bound} << 19) | (5u << 24) | (1u << 28);
          cases.push_back({(0x3fu << 25) | (destination << 17) | (1u << 9) | 250u, extension});
        }
      }
    }
    // gfx9 row-broadcast encodings are not accepted on newer targets.
    if (arch != rocjitsu::IsaFamily::Cdna4) {
      cases.resize(12);
    }
    check_vector_footprints(arch, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32, 256, cases);
  }

  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    std::vector<std::vector<uint32_t>> cases;
    for (auto opcode : {rdna4::kVSubrevNcU32Vop2, rdna4::kVSubrevCoCiU32Vop2}) {
      const uint32_t first = (uint32_t(opcode) << 25) | (5u << 17) | (1u << 9);
      cases.push_back({first | 250u, 2u | (0x55u << 8) | (0xffu << 24)});
      cases.push_back({first | 233u, 2u | (0x249249u << 8)});
    }
    check_vector_footprints(arch, 32, 256, cases);
  }

  for (const auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    std::vector<std::vector<uint32_t>> cases;
    if (arch == rocjitsu::IsaFamily::Rdna3) {
      add_vop3_dpp16_footprint_case<rdna3::Vop3VopDpp16MachineInst>(
          cases,
          rdna3::build_vop3(rdna3::kVCndmaskB32Vop3,
                            {.vdst = 5, .src0 = amdgpu::SRC_DPP, .src1 = 256 + 3, .src2 = 0}));
      for (const auto opcode : {rdna3::kVAddCoCiU32Vop3SdstEnc, rdna3::kVSubCoCiU32Vop3SdstEnc,
                                rdna3::kVSubrevCoCiU32Vop3SdstEnc}) {
        add_vop3_dpp16_footprint_case<rdna3::Vop3SdstEncVopDpp16MachineInst>(
            cases,
            rdna3::build_vop3_sdst_enc(
                opcode,
                {.vdst = 5, .sdst = 4, .src0 = amdgpu::SRC_DPP, .src1 = 256 + 3, .src2 = 0}));
      }
    } else {
      add_vop3_dpp16_footprint_case<cdna5::Vop3VopDpp16MachineInst>(
          cases,
          cdna5::build_vop3(cdna5::kVCndmaskB32Vop3,
                            {.vdst = 5, .src0 = amdgpu::SRC_DPP, .src1 = 256 + 3, .src2 = 0}));
      for (const auto opcode : {cdna5::kVAddCoCiU32Vop3SdstEnc, cdna5::kVSubCoCiU32Vop3SdstEnc,
                                cdna5::kVSubrevCoCiU32Vop3SdstEnc}) {
        add_vop3_dpp16_footprint_case<cdna5::Vop3SdstEncVopDpp16MachineInst>(
            cases,
            cdna5::build_vop3_sdst_enc(
                opcode,
                {.vdst = 5, .sdst = 4, .src0 = amdgpu::SRC_DPP, .src1 = 256 + 3, .src2 = 0}));
      }
    }
    check_vector_footprints(arch, 32, 256, cases);
  }
}

// GFX10 DPP16 VALUs leave the destination lane unwritten for FI=0, BOUND_CTRL=0 and an
// inactive in-range source, so a pending load into that lane must survive for the next
// reader. This holds for native SFU/SQRT routes and ordinary DPP VALUs alike.
TEST_F(MemoryWaitScoreboardTest, Gfx10DppDropsSuppressedDestinationHazard) {
  struct Case {
    uint16_t rdna1_op;
    uint16_t rdna2_op;
  };
  constexpr Case cases[] = {
      {rdna1::kVRcpIflagF32Vop1, rdna2::kVRcpIflagF32Vop1},
      {rdna1::kVRcpF32Vop1, rdna2::kVRcpF32Vop1},
      {rdna1::kVRcpF16Vop1, rdna2::kVRcpF16Vop1},
      {rdna1::kVSqrtF32Vop1, rdna2::kVSqrtF32Vop1},
      {rdna1::kVFractF32Vop1, rdna2::kVFractF32Vop1},
  };
  for (auto arch : {IsaFamily::Rdna1, IsaFamily::Rdna2}) {
    SCOPED_TRACE(int(arch));
    GpuMemory memory("iflag_dpp_memory");
    L2Cache l2("iflag_dpp_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 16;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "iflag_dpp_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 16, 32);
    ASSERT_NE(wf, nullptr);
    constexpr uint64_t lane4 = 1ULL << 4;
    wf->set_exec(lane4); // ROW_SHR1 selects inactive but in-range source lane 3.
    auto decoder = Decoder::create(arch);
    const auto mov = arch == IsaFamily::Rdna1
                         ? rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 257, .vdst = 5})
                         : rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 257, .vdst = 5});
    auto read = decoder->decode_window(mov);
    ASSERT_TRUE(read.succeeded());
    for (const auto &test : cases) {
      const auto first =
          arch == IsaFamily::Rdna1
              ? rdna1::build_vop1(test.rdna1_op, {.src0 = amdgpu::SRC_DPP, .vdst = 1})
              : rdna2::build_vop1(test.rdna2_op, {.src0 = amdgpu::SRC_DPP, .vdst = 1});
      for (bool bound : {false, true}) {
        const uint32_t ext =
            2u | (amdgpu::dpp::ROW_SHR1 << 8) | (uint32_t(bound) << 19) | (0xffu << 24);
        const std::array words{first[0], ext};
        auto decoded = decoder->decode_window(words);
        ASSERT_TRUE(decoded.succeeded());
        SCOPED_TRACE(std::string(decoded.value()->mnemonic()) + " BC=" + std::to_string(bound));
        state.clear();
        hazards.clear();
        load(1, WaitCounterKind::Load, lane4);
        state.check_instruction(*decoded.value(), *wf);
        const bool suppressed = !bound;
        EXPECT_EQ(hazards.empty(), suppressed);
        hazards.clear();
        state.check_instruction(*read.value(), *wf);
        if (suppressed) {
          ASSERT_EQ(hazards.size(), 1u);
          EXPECT_FALSE(hazards[0].write);
          EXPECT_EQ(hazards[0].reg.index, 1u);
          EXPECT_EQ(hazards[0].lanes, 0x10u);
        } else {
          EXPECT_TRUE(hazards.empty());
        }
      }
    }
  }
}

// Hardware-encoded DPP8/16 witnesses. The observer and the pending-byte
// scoreboard must agree on routed A, lane-local B/C and preserved destination bytes.
TEST(MemoryWaitFootprintTest, RoutedFREXPSelectionAndRounding) {
  for (unsigned width : {32u, 64u}) {
    for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
      check_vector_footprints(arch, width, 52,
                              {
                                  {0x7e64b8fa, 0xff011128}, // CEIL_F16 ROW_SHR:1, FI=0, BC=0
                                  {0x1e6452fa, 0xff051128}, // MIN_F32 ROW_SHR:1, FI=1
                              });
    }
    check_vector_footprints(
        rocjitsu::IsaFamily::Rdna3, width, 52,
        {
            {0xd5db4832, 0x000000e9, 0xde54c128}, // FLOOR_F16 high halves, DPP8
            {0xd5c00132, 0x200000fa, 0xff051128}, // FREXP_MANT_F32 -abs(A), FI
            {0xd64c5832, 0x04aa52fa, 0x2f051128}, // MAX3_F16, high A/B/D, row mask 2
        });
    check_vector_footprints(
        rocjitsu::IsaFamily::Rdna4, width, 52,
        {
            {0xd7660132, 0x600252fa, 0xff051128}, // MAXIMUM_F32 signed operands
            {0xd62f5832, 0x04aa52e9, 0xde54c128}, // MINIMUM3_F16 high halves, DPP8
        });
  }
}

TEST(MemoryWaitFootprintTest, CubeDppReadsRoutedXAndParticipatingYZ) {
  // v_cubeid_f32_e64_dpp v4, v0, v1, v2 row_shr:1 fi:1
  const std::vector<std::vector<uint32_t>> words{
      {0xd60c0004, 0x040a02fa, 0xf1051100},
      {0xd60c0004, 0x040a02fa, 0x00051100},
  };
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(arch, width, 6, words);
    }
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 6, words);
  auto masked = words;
  masked.push_back({0xd60c0004, 0x040a0300});             // Ordinary CUBEID.
  masked.push_back({0xd60c0004, 0x040a02ea, 0x00000000}); // DPP8 FI, select lane zero.
  for (auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    check_vector_footprints(arch, 32, 6, masked, 0, 0,
                            [](Wavefront &wf) { wf.set_vgpr_write_mask(0x0f0f0f0f); });
  }
  const auto ordinary =
      cdna4::build_vop3(cdna4::kVCubeidF32Vop3, {.vdst = 4, .src0 = 256, .src1 = 257, .src2 = 258});
  check_vector_footprints(rocjitsu::IsaFamily::Cdna4, 64, 6, {{ordinary[0], ordinary[1]}}, 0, 0,
                          [](Wavefront &wf) { wf.set_vgpr_write_mask(0x0f0f0f0f0f0f0f0fULL); });
}

// Keep DOT4 source observations and memory-wait preflight consistent under DPP masks.
TEST(MemoryWaitFootprintTest, Dot4DppFiltersSourceHazards) {
  rdna4::Vop3pVopDpp16MachineInst raw{};
  raw.encoding = 0xcc;
  raw.op = rdna4::kVDot4F32Fp8Fp8Vop3p;
  raw.vdst = 2;
  raw.src0 = amdgpu::SRC_DPP;
  raw.src1 = 257;
  raw.src2 = 258;
  raw.opsel_hi = 3;
  raw.vsrc0 = 0;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.fi = 1;
  raw.row_mask = 1;
  raw.bank_mask = 0xe;
  std::vector<uint32_t> words(sizeof(raw) / sizeof(uint32_t));
  std::memcpy(words.data(), &raw, sizeof(raw));
  const auto ordinary = rdna4::build_vop3p(rdna4::kVDot4F32Fp8Fp8Vop3p,
                                           {.vdst = 2, .src0 = 256, .src1 = 257, .src2 = 258});
  for (unsigned lanes : {32u, 64u}) {
    check_vector_footprints(rocjitsu::IsaFamily::Rdna4, lanes, 16, {words});
    check_vector_footprints(rocjitsu::IsaFamily::Rdna4, lanes, 16,
                            {words, {ordinary[0], ordinary[1]}}, 0, 0,
                            [](Wavefront &wf) { wf.set_vgpr_write_mask(0x0f0f0f0f0f0f0f0fULL); });
  }
}

TEST(MemoryWaitFootprintTest, Gfx10SdwaClassReportsSelectedSourceBytes) {
  const std::vector<std::vector<uint32_t>> cases{
      {0x7d1e02f9, 0x06068400}, // FP16, DWORD/DWORD reads both low halves.
      {0x7d1e02f9, 0x06168400}, // FP16, NEG_A requests the full selected DWORD.
      {0x7d1e02f9, 0x16068400}, // FP16, raw NEG_B preserves the class mask.
      {0x7d1e02f9, 0x02058400}, // FP16, WORD_1/BYTE_2
      {0x7d1002f9, 0x05008400}, // FP32, BYTE_0/WORD_1
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(arch, width, 3, cases);
    }
  }
}

// Native-DPP LDEXP and DIV_FIXUP read B and C only in lanes that write. With
// row_shr:1 and BOUND_CTRL clear, lanes 0 and 16 of each row source nothing.
TEST(MemoryWaitFootprintTest, NativeDppLdexpFiltersUnroutedSources) {
  const std::vector<std::vector<uint32_t>> cases{
      {0xd71c001e, 0x00022afa, 0xff011114}, // v_ldexp_f32_e64_dpp v30, v20, v21 row_shr:1
      {0xd71c001e, 0x00022afa, 0xff00e414}, // same, quad_perm:[0,1,2,3]
      {0xd71c001e, 0x00022ae9, 0xd6344714}, // same, dpp8:[7,0,1,2,3,4,5,6]
      {0x763c2afa, 0xff011114},             // v_ldexp_f16_dpp v30, v20, v21 row_shr:1
  };
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned wave_size : {32u, 64u}) {
      SCOPED_TRACE(wave_size);
      check_vector_footprints(arch, wave_size, 32, cases);
    }
  }
  // RDNA1/2 route only VOP2 LDEXP_F16 natively.
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (unsigned wave_size : {32u, 64u}) {
      SCOPED_TRACE(wave_size);
      check_vector_footprints(arch, wave_size, 32, {cases[3]});
    }
  }
}

TEST(MemoryWaitFootprintTest, DotAndClassDppUsePhysicalSourcesAndSelectedBytes) {
  {
    const std::vector<std::vector<uint32_t>> cases{
        {0x40402fau, 0x13051100u}, // v_dot2c_f32_f16, FI=1
        {0x40402fau, 0x13011100u}, // FI=0, BC=0 suppresses an inactive source
    };
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(rocjitsu::IsaFamily::Rdna2, width, 6, cases);
    }
  }
  {
    const std::vector<std::vector<uint32_t>> cases{
        {0xd47d1804u, 0x202fau, 0x13051100u},    // v_cmp_class_f16_e64
        {0x7cfc02fau, 0x13051100u},              // v_cmp_class_f32
        {0xd6660003u, 0x40a02fau, 0x13051100u},  // v_dot2_f16_f16_e64
        {0xcc134003u, 0x1c0a02fau, 0x13051100u}, // v_dot2_f32_f16_e64
        {0x40602fau, 0x13051100u},               // v_dot2acc_f32_f16
    };
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(rocjitsu::IsaFamily::Rdna3, width, 6, cases);
    }
  }
  {
    const std::vector<std::vector<uint32_t>> cases{
        {0xd47d1804u, 0x202fau, 0x13051100u},    // v_cmp_class_f16_e64
        {0x7cfc02fau, 0x13051100u},              // v_cmp_class_f32
        {0xd6660003u, 0x40a02fau, 0x13051100u},  // v_dot2_f16_f16_e64
        {0xcc134003u, 0x1c0a02fau, 0x13051100u}, // v_dot2_f32_f16_e64
        {0xcc244003u, 0x1c0a02fau, 0x13051100u}, // v_dot4_f32_fp8_bf8_e64
    };
    for (unsigned width : {32u, 64u}) {
      check_vector_footprints(rocjitsu::IsaFamily::Rdna4, width, 6, cases);
    }
  }
}

// RDNA1/2 native-DPP LDEXP_F16 with FI=0 and BOUND_CTRL clear leaves a lane whose
// source lane is inactive unwritten. A load pending on that lane of D must stay
// pending: no overwrite warning, and the later unwaited read still warns.
TEST(MemoryWaitFootprintTest, Gfx10NativeDppLdexpKeepsSuppressedDestinationPending) {
  const std::vector<uint32_t> ldexp{0x760602fa, 0xff011100}; // v_ldexp_f16_dpp v3, v0, v1 row_shr:1
  const std::vector<uint32_t> move{0x7e0a0303};              // v_mov_b32 v5, v3
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (const unsigned wave_size : {32u, 64u}) {
      // EXEC=2: lane 1's source (lane 0) is inactive. EXEC=3 is the written control.
      for (const uint64_t exec : {uint64_t{2}, uint64_t{3}}) {
        SCOPED_TRACE(::testing::Message()
                     << "arch=" << int(arch) << " wave=" << wave_size << " exec=" << exec);
        GpuMemory memory("gfx10_dpp_memory");
        L2Cache l2("gfx10_dpp_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 16;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "gfx10_dpp_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x100, 104, 16, wave_size);
        ASSERT_NE(wf, nullptr);
        wf->set_exec_raw(exec);
        auto decoder = Decoder::create(config.arch);
        util::StringDiagnostic error;
        auto first = decoder->decode_window(ldexp, 0, error.emitter());
        ASSERT_TRUE(first.succeeded()) << error.message();
        auto second = decoder->decode_window(move, 0, error.emitter());
        ASSERT_TRUE(second.succeeded()) << error.message();
        auto &state = wf->ensure_memory_wait_scoreboard();
        unsigned reports = 0;
        state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        state.add({state.issue(WaitCounterKind::Load),
                   0x100,
                   uint64_t{2},
                   {RegClass::VGPR, 3, 1},
                   WaitCounterKind::Load,
                   0xf});
        state.check_instruction(*first.value(), *wf);
        EXPECT_EQ(reports, exec == 2 ? 0u : 1u);
        reports = 0;
        state.check_instruction(*second.value(), *wf);
        EXPECT_EQ(reports, exec == 2 ? 1u : 0u);
        state.clear();
      }
    }
  }
}

// gfx1201 Wave32, full EXEC: a load pending in lane 0 or 16 of B or C must not
// warn under row_shr:1 with BOUND_CTRL clear; identity routing reads every lane.
TEST(MemoryWaitFootprintTest, Gfx1201NativeDppSkipsBAndCInLanesWithoutSource) {
  GpuMemory memory("native_dpp_memory");
  L2Cache l2("native_dpp_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "native_dpp_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec_raw(0xffffffff);
  auto decoder = Decoder::create(config.arch);
  struct Case {
    uint32_t word0, word1;
    std::vector<uint16_t> sources;
  };
  const Case cases[]{
      {0xd71c001e, 0x00022afa, {21}},     // v_ldexp_f32_e64_dpp v30, v20, v21
      {0xd53b001e, 0x00022afa, {21}},     // v_ldexp_f16_e64_dpp v30, v20, v21
      {0xd654001e, 0x045a2afa, {21, 22}}, // v_div_fixup_f16_e64_dpp v30, v20, v21, v22
  };
  for (const auto &c : cases) {
    for (const bool identity : {false, true}) {
      // row_shr:1 or quad_perm:[0,1,2,3], row_mask:0xf bank_mask:0xf, BOUND_CTRL clear.
      const std::vector<uint32_t> words{c.word0, c.word1, identity ? 0xff00e414 : 0xff011114};
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      for (const uint16_t reg : c.sources) {
        for (const unsigned lane : {0u, 16u}) {
          SCOPED_TRACE(::testing::Message() << decoded.value()->mnemonic() << " identity="
                                            << identity << " v" << reg << " lane=" << lane);
          auto &state = wf->ensure_memory_wait_scoreboard();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          state.clear();
          state.add({state.issue(WaitCounterKind::Load),
                     0x100,
                     uint64_t{1} << lane,
                     {RegClass::VGPR, reg, 1},
                     WaitCounterKind::Load,
                     0x1});
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(reports, identity ? 1u : 0u);
          state.clear();
        }
      }
    }
  }
}

// gfx1201 Wave32, row_shr:1 with BOUND_CTRL clear: EXEC=1 writes no lane, so a
// scalar B or C is not read and a pending scalar load stays tracked. EXEC=3
// writes lane 1, so repeating the instruction must warn.
TEST(MemoryWaitFootprintTest, Gfx1201NativeDppSkipsScalarSourcesWithoutWrittenLanes) {
  GpuMemory memory("native_dpp_scalar_memory");
  L2Cache l2("native_dpp_scalar_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 16;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "native_dpp_scalar_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 16, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  const std::vector<uint32_t> cases[]{
      {0xd71c0005, 0x000006fa, 0xff011102}, // v_ldexp_f32_e64_dpp v5, v2, s3 row_shr:1
      {0xd6540005, 0x040406fa, 0xff011102}, // v_div_fixup_f16_e64_dpp v5, v2, s3, v1 row_shr:1
      {0xd6540005, 0x000e02fa, 0xff011102}, // v_div_fixup_f16_e64_dpp v5, v2, v1, s3 row_shr:1
  };
  for (const auto &words : cases) {
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    SCOPED_TRACE(decoded.value()->mnemonic());
    auto &state = wf->ensure_memory_wait_scoreboard();
    unsigned reports = 0;
    state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
    state.clear();
    state.add({state.issue(WaitCounterKind::Km),
               0x100,
               ~uint64_t{0},
               {RegClass::SGPR, 3, 1},
               WaitCounterKind::Km,
               0xf});
    wf->set_exec_raw(1);
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(reports, 0u);
    reports = 0;
    wf->set_exec_raw(3);
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(reports, 1u);
    state.clear();
  }
}

TEST(MemoryWaitFootprintTest, ReverseSubtractDpp8IgnoresScalarSource) {
  rdna4::Vop3SdstEncVopDpp8MachineInst raw{};
  raw.encoding = 0x35;
  raw.op = rdna4::kVSubrevCoU32Vop3SdstEnc;
  raw.vdst = 4;
  raw.src0 = SRC_DPP8_FI_0;
  raw.src1 = 1;
  raw.lane_sel_0 = raw.lane_sel_1 = raw.lane_sel_2 = raw.lane_sel_3 = 1;
  raw.lane_sel_4 = raw.lane_sel_5 = raw.lane_sel_6 = raw.lane_sel_7 = 1;
  const auto words = std::bit_cast<std::array<uint32_t, 3>>(raw);
  check_vector_footprints(rocjitsu::IsaFamily::Rdna4, 32, 16, {{words.begin(), words.end()}});
}

TEST(MemoryWaitFootprintTest, Dpp8InactiveFetchDoesNotUseDestinationExecAsSourceMask) {
  std::vector<std::vector<uint32_t>> cases;
  constexpr uint32_t selection =
      (2u << 6) | (3u << 9) | (4u << 12) | (5u << 15) | (6u << 18) | (7u << 21);
  for (uint32_t marker : {233u, 234u}) {
    for (uint32_t destination : {2u, 5u}) {
      cases.push_back(
          {(0x3fu << 25) | (destination << 17) | (1u << 9) | marker, 2u | (selection << 8)});
    }
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 256, cases);
}

TEST_F(MemoryWaitScoreboardTest, ReverseSubtractDpp8FetchesTheMinuendFromTheSelectedLane) {
  GpuMemory memory("subrev_memory");
  L2Cache l2("subrev_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "subrev_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u << 1);
  auto decoder = Decoder::create(config.arch);
  // v_subrev_co_ci_u32_e64_dpp v6, s12, v4, v5, vcc_lo dpp8:[1,2,3,4,5,6,7,0] fi:1
  std::array<uint32_t, 3> words{0xd5220c06, 0x01aa0aea, 0x1f58d104};
  auto vector = decoder->decode_window(words);
  ASSERT_TRUE(vector.succeeded());
  for (unsigned reg : {4u, 5u}) {
    for (unsigned lane : {1u, 2u}) {
      state.clear();
      hazards.clear();
      load(reg, WaitCounterKind::Ds, 1u << lane);
      state.check_instruction(*vector.value(), *wf);
      EXPECT_EQ(!hazards.empty(), (reg == 4 && lane == 1) || (reg == 5 && lane == 2))
          << "v" << reg << "[" << lane << "]";
    }
  }

  // Changing v5 to s5 produces a zero minuend and consumes no pending s5 value.
  words[1] = 0x01a80aea;
  auto scalar = decoder->decode_window(words);
  ASSERT_TRUE(scalar.succeeded());
  state.clear();
  hazards.clear();
  state.add({state.issue(WaitCounterKind::Km),
             0x100,
             ~uint64_t{0},
             {RegClass::SGPR, 5, 1},
             WaitCounterKind::Km,
             0xf});
  state.check_instruction(*scalar.value(), *wf);
  EXPECT_TRUE(hazards.empty());
}

// DPP CUBE and floating DOT4 fetch scalar B/C only when some destination lane writes.
TEST_F(MemoryWaitScoreboardTest, CubeAndDot4DppSkipScalarSourcesWithoutWrites) {
  // v_cubeid_f32_e64_dpp v4, v0, s1, s2 row_shr:1 fi:1 bank_mask:0x1
  const auto cube = [](uint32_t row_mask) {
    return std::vector<uint32_t>{0xd60c0004u, 0x000802fau, (row_mask << 28) | 0x01051100u};
  };
  // v_dot4_f32_fp8_fp8_e64_dpp v2, v0, s1, s2 row_shr:1 fi:1 bank_mask:0xe
  const auto dot4 = [](uint32_t row_mask) {
    rdna4::Vop3pVopDpp16MachineInst raw{};
    raw.encoding = 0xcc;
    raw.op = rdna4::kVDot4F32Fp8Fp8Vop3p;
    raw.vdst = 2;
    raw.src0 = amdgpu::SRC_DPP;
    raw.src1 = 1;
    raw.src2 = 2;
    raw.opsel_hi = 3;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = 1;
    raw.row_mask = row_mask;
    raw.bank_mask = 0xe;
    std::vector<uint32_t> words(sizeof(raw) / sizeof(uint32_t));
    std::memcpy(words.data(), &raw, sizeof(raw));
    return words;
  };
  // RDNA3 DPP requires VGPR B/C; RDNA4 VOP3 DPP accepts SGPRs.
  for (bool dot : {false, true}) {
    for (unsigned wave_size : {32u, 64u}) {
      GpuMemory memory("cube_scalar_memory");
      L2Cache l2("cube_scalar_l2");
      ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Rdna4;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 16;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "cube_scalar_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 104, 16, wave_size);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(wave_size == 64 ? ~uint64_t{0} : uint64_t{0xffffffff});
      auto decoder = Decoder::create(config.arch);
      for (uint32_t row_mask : {0u, 0xfu}) {
        const auto words = dot ? dot4(row_mask) : cube(row_mask);
        util::StringDiagnostic error;
        auto inst = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(inst.succeeded()) << "dot " << dot << ": " << error.message();
        for (uint16_t pending : {uint16_t{1}, uint16_t{2}}) {
          SCOPED_TRACE(::testing::Message() << "dot " << dot << " wave " << wave_size
                                            << " row_mask " << row_mask << " s" << pending);
          state.clear();
          hazards.clear();
          state.add({state.issue(WaitCounterKind::Km),
                     0x100,
                     ~uint64_t{0},
                     {RegClass::SGPR, pending, 1},
                     WaitCounterKind::Km,
                     0xf});
          state.check_instruction(*inst.value(), *wf);
          EXPECT_EQ(hazards.size(), row_mask ? 1u : 0u);
        }
      }
    }
  }
}

// RDNA2 native DPP: FI=0 and BOUND_CTRL=0 with an inactive source lane leave the
// destination lane unwritten (gfx1010/gfx1036 silicon keeps the old value). DOT2C still
// reads old D as C there, but must not report an overwrite, and the pending result stays
// live for a later writer. FI=1 fetches the inactive source and writes the lane.
TEST_F(MemoryWaitScoreboardTest, Gfx1030Dot2cDppSuppressedLaneKeepsPendingDestination) {
  for (unsigned wave_size : {32u, 64u}) {
    GpuMemory memory("dot2c_bc_memory");
    L2Cache l2("dot2c_bc_l2");
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Rdna2;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 16;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "dot2c_bc_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 16, wave_size);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(2);
    auto decoder = Decoder::create(config.arch);
    const auto move_words = rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 256, .vdst = 2});
    auto move = decoder->decode_window(move_words);
    ASSERT_TRUE(move.succeeded());
    for (bool fetch_inactive : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "wave " << wave_size << " fi " << fetch_inactive);
      // v_dot2c_f32_f16_dpp v2, v0, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0
      const std::array<uint32_t, 2> dot_words{
          rdna2::build_vop2(rdna2::kVDot2cF32F16Vop2, {.src0 = 250, .vsrc1 = 1, .vdst = 2})[0],
          0xff011100u | (fetch_inactive ? 1u << 18 : 0u)};
      auto dot = decoder->decode_window(dot_words);
      ASSERT_TRUE(dot.succeeded());
      // A replayed producer reports only overwrites.
      state.clear();
      hazards.clear();
      load(2, WaitCounterKind::X, 1u << 1);
      state.check_instruction(*dot.value(), *wf);
      EXPECT_EQ(hazards.size(), fetch_inactive ? 1u : 0u);
      if (!fetch_inactive) {
        state.check_instruction(*move.value(), *wf);
        ASSERT_EQ(hazards.size(), 1u);
        EXPECT_TRUE(hazards[0].write);
        state.clear();
        hazards.clear();
        load(2, WaitCounterKind::Load, 1u << 1);
        state.check_instruction(*dot.value(), *wf);
        ASSERT_EQ(hazards.size(), 1u);
        EXPECT_FALSE(hazards[0].write);
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, SdwaChecksSelectedBytesWithoutPreservationReads) {
  std::vector<std::vector<uint32_t>> cases;
  for (uint32_t source_selection = 0; source_selection < 7; ++source_selection) {
    for (uint32_t destination_selection = 0; destination_selection < 7; ++destination_selection) {
      const uint32_t extension =
          2u | (destination_selection << 8) | (2u << 11) | (source_selection << 16);
      cases.push_back({(0x3fu << 25) | (5u << 17) | (1u << 9) | 249u, extension});
    }
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna4, 64, 256, cases);
}

TEST(MemoryWaitFootprintTest, RelativeMovesAndSwapsUseM0AfterBankSelection) {
  std::vector<std::vector<uint32_t>> cases;
  for (uint16_t opcode :
       {cdna5::kVMovrelsB32Vop1, cdna5::kVMovreldB32Vop1, cdna5::kVMovrelsdB32Vop1,
        cdna5::kVMovrelsd2B32Vop1, cdna5::kVSwaprelB32Vop1}) {
    const auto words = cdna5::build_vop1(opcode, {.src0 = 257, .vdst = 10});
    cases.emplace_back(words.begin(), words.end());
  }
  for (uint32_t m0 : {3u, (4u << 16) | 2u, 1023u, 1024u}) {
    check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 1024, cases, m0);
    check_vector_footprints(rocjitsu::IsaFamily::Cdna5, 32, 1024, cases, m0, 0x81);
  }
}

} // namespace

TEST(MemoryWaitFootprintTest, WaveMaskDestinationUsesWaveWidth) {
  for (unsigned wave_size : {32u, 64u}) {
    GpuMemory memory("mask_wait_memory");
    L2Cache l2("mask_wait_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = rocjitsu::IsaFamily::Rdna3;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "mask_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 256, wave_size);
    ASSERT_NE(wf, nullptr);
    const auto words =
        rdna3::build_vop3(rdna3::kVCmpGtI32Vop3, {.vdst = 1, .src0 = 266, .src1 = 292});
    auto decoder = Decoder::create(config.arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
      static_cast<decltype(hazards) *>(p)->push_back(hazard);
    });
    for (unsigned pending : {0u, 1u, 2u, 3u}) {
      state.clear();
      hazards.clear();
      state.add({state.issue(WaitCounterKind::Km),
                 0x100,
                 ~uint64_t{0},
                 {RegClass::SGPR, static_cast<uint16_t>(pending), 1},
                 WaitCounterKind::Km,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazards.size(), pending >= 1 && pending < 1 + wave_size / 32 ? 1u : 0u)
          << wave_size << " " << pending;
    }
  }
}

TEST(MemoryWaitExecutionTest, ExplicitVccMaskDestinationUsesWaveWidth) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned wave_size : {32u, 64u}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(wave_size);
      GpuMemory memory("vcc_mask_wait_memory");
      L2Cache l2("vcc_mask_wait_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 106;
      config.vgprs_per_wf = 32;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "vcc_mask_wait_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, wave_size);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(~uint64_t{0});
      auto decoder = Decoder::create(arch);
      const auto words =
          arch == rocjitsu::IsaFamily::Rdna3
              ? rdna3::build_vop3(rdna3::kVCmpGtI32Vop3, {.vdst = 106, .src0 = 129, .src1 = 128})
              : rdna4::build_vop3(rdna4::kVCmpGtI32Vop3, {.vdst = 106, .src0 = 129, .src1 = 128});
      util::StringDiagnostic error;
      auto consumer = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(consumer.succeeded()) << error.message();
      auto &state = wf->ensure_memory_wait_scoreboard();
      for (uint8_t half : {0, 1}) {
        for (bool waited : {false, true}) {
          SCOPED_TRACE(half);
          SCOPED_TRACE(waited);
          const auto producer_words =
              arch == rocjitsu::IsaFamily::Rdna3
                  ? rdna3::build_smem(rdna3::kSLoadB32Smem,
                                      {.sdata = static_cast<uint8_t>(106 + half), .soffset = 124})
                  : rdna4::build_smem(rdna4::kSLoadB32Smem,
                                      {.sdata = static_cast<uint8_t>(106 + half), .soffset = 124});
          auto producer = decoder->decode_window(producer_words, 0, error.emitter());
          ASSERT_TRUE(producer.succeeded()) << error.message();
          state.clear();
          cu->track_memory_wait(*producer.value(), *wf);
          ASSERT_EQ(state.events().size(), 1u);
          if (waited) {
            state.wait(state.events().front().counter, 0);
          }
          unsigned reports = 0;
          state.bind(0x200, &reports,
                     [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
          wf->set_vcc_raw(0x5a5aa5a500000000ull);
          state.check_instruction(*consumer.value(), *wf);
          EXPECT_EQ(reports, !waited && (half == 0 || wave_size == 64) ? 1u : 0u);
          ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
          EXPECT_EQ(wf->vcc(), wave_size == 32 ? 0x5a5aa5a5ffffffffull : ~uint64_t{0});
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Wave32MaskDestinationsAtScalarRegisterBoundaries) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    for (uint8_t destination : {105, 107, 123}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(unsigned(destination));
      GpuMemory memory("mask_boundary_memory");
      L2Cache l2("mask_boundary_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 106;
      config.vgprs_per_wf = 32;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "mask_boundary_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, 32);
      ASSERT_NE(wf, nullptr);
      // Exercise a writable TTMP so the mask boundary is observable.
      if (destination == 123) {
        wf->set_in_trap_handler(true);
      }
      auto decoder = Decoder::create(arch);
      const auto words = arch == rocjitsu::IsaFamily::Rdna3
                             ? rdna3::build_vop3(rdna3::kVCmpGtI32Vop3,
                                                 {.vdst = destination, .src0 = 129, .src1 = 128})
                             : rdna4::build_vop3(rdna4::kVCmpGtI32Vop3,
                                                 {.vdst = destination, .src0 = 129, .src1 = 128});
      util::StringDiagnostic error;
      auto consumer = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(consumer.succeeded()) << error.message();
      auto &state = wf->ensure_memory_wait_scoreboard();
      if (arch == rocjitsu::IsaFamily::Rdna4 && destination == 123) {
        const auto load_words =
            rdna4::build_smem(rdna4::kSLoadB32Smem, {.sdata = destination, .soffset = 124});
        auto load = decoder->decode_window(load_words, 0, error.emitter());
        ASSERT_TRUE(load.succeeded()) << error.message();
        cu->track_memory_wait(*load.value(), *wf);
        ASSERT_EQ(state.events().size(), 1u);
        wf->set_in_trap_handler(false);
        unsigned reports = 0;
        state.bind(0x200, &reports,
                   [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
        state.check_instruction(*consumer.value(), *wf);
        EXPECT_EQ(reports, 0u); // A protected mask write cannot clobber the pending result.
        state.clear();
        cu->track_memory_wait(*load.value(), *wf);
        EXPECT_TRUE(state.events().empty()); // No TTMP writeback, but the memory issue is counted.
        EXPECT_EQ(state.outstanding(WaitCounterKind::Km), 1u);
        wf->set_in_trap_handler(true);
      }
      const uint8_t other = destination - 1;
      for (uint8_t pending : {destination, other}) {
        for (bool waited : {false, true}) {
          SCOPED_TRACE(unsigned(pending));
          SCOPED_TRACE(waited);
          wf->set_exec(~uint64_t{0});
          const auto producer_words =
              arch == rocjitsu::IsaFamily::Rdna3
                  ? rdna3::build_smem(rdna3::kSLoadB32Smem, {.sdata = pending, .soffset = 124})
                  : rdna4::build_smem(rdna4::kSLoadB32Smem, {.sdata = pending, .soffset = 124});
          auto producer = decoder->decode_window(producer_words, 0, error.emitter());
          ASSERT_TRUE(producer.succeeded()) << error.message();
          state.clear();
          cu->track_memory_wait(*producer.value(), *wf);
          ASSERT_EQ(state.events().size(), 1u);
          if (waited) {
            state.wait(state.events().front().counter, 0);
          }
          unsigned reports = 0;
          state.bind(0x200, &reports,
                     [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
          const auto preserved = try_read_scalar_selector(*wf, other);
          state.check_instruction(*consumer.value(), *wf);
          EXPECT_EQ(reports, !waited && pending == destination ? 1u : 0u);
          ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
          EXPECT_EQ(try_read_scalar_selector(*wf, destination), 0xffffffffu);
          EXPECT_EQ(try_read_scalar_selector(*wf, other), preserved);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ExplicitConditionAndCarryMasksUseWaveWidth) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    for (unsigned wave_size : {32u, 64u}) {
      for (uint8_t selector : {4, 106}) {
        for (unsigned kind : {0u, 1u, 2u}) {
          SCOPED_TRACE(arch);
          SCOPED_TRACE(wave_size);
          SCOPED_TRACE(unsigned(selector));
          SCOPED_TRACE(kind);
          GpuMemory memory("mask_source_memory");
          L2Cache l2("mask_source_l2");
          ComputeUnitCore::Config config{};
          config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
          config.arch = arch;
          config.num_wf_slots = 1;
          config.sgprs_per_wf = 106;
          config.vgprs_per_wf = 32;
          std::unique_ptr<ComputeUnitCore> cu;
          ASSERT_NO_FATAL_FAILURE(
              rocjitsu::test::initialize_compute_unit(cu, "mask_source_cu", config, &memory, &l2));
          auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, wave_size);
          ASSERT_NE(wf, nullptr);
          wf->set_exec(1);
          wf->set_vcc_raw(~uint64_t{0});
          cu->write_sgpr(wf->sgpr_alloc().base + 4, 1);
          cu->write_sgpr(wf->sgpr_alloc().base + 5, 0);
          auto decoder = Decoder::create(arch);
          const auto words =
              arch == rocjitsu::IsaFamily::Rdna3
                  ? (kind == 2 ? rdna3::build_vop3(rdna3::kVAddF64Vop3,
                                                   {.vdst = 8, .src0 = selector, .src1 = 128})
                     : kind == 1
                         ? rdna3::build_vop3_sdst_enc(
                               rdna3::kVAddCoCiU32Vop3SdstEnc,
                               {.vdst = 8, .sdst = 12, .src0 = 128, .src1 = 128, .src2 = selector})
                         : rdna3::build_vop3(
                               rdna3::kVCndmaskB32Vop3,
                               {.vdst = 8, .src0 = 128, .src1 = 129, .src2 = selector}))
                  : (kind == 2 ? rdna4::build_vop3(rdna4::kVAddF64Vop3,
                                                   {.vdst = 8, .src0 = selector, .src1 = 128})
                     : kind == 1
                         ? rdna4::build_vop3_sdst_enc(
                               rdna4::kVAddCoCiU32Vop3SdstEnc,
                               {.vdst = 8, .sdst = 12, .src0 = 128, .src1 = 128, .src2 = selector})
                         : rdna4::build_vop3(
                               rdna4::kVCndmaskB32Vop3,
                               {.vdst = 8, .src0 = 128, .src1 = 129, .src2 = selector}));
          util::StringDiagnostic error;
          auto consumer = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(consumer.succeeded()) << error.message();
          auto &state = wf->ensure_memory_wait_scoreboard();
          for (uint8_t word : {0, 1}) {
            for (bool waited : {false, true}) {
              SCOPED_TRACE(unsigned(word));
              SCOPED_TRACE(waited);
              const uint8_t pending = selector + word;
              const auto producer_words =
                  arch == rocjitsu::IsaFamily::Rdna3
                      ? rdna3::build_smem(rdna3::kSLoadB32Smem, {.sdata = pending, .soffset = 124})
                      : rdna4::build_smem(rdna4::kSLoadB32Smem, {.sdata = pending, .soffset = 124});
              auto producer = decoder->decode_window(producer_words, 0, error.emitter());
              ASSERT_TRUE(producer.succeeded()) << error.message();
              state.clear();
              cu->track_memory_wait(*producer.value(), *wf);
              ASSERT_EQ(state.events().size(), 1u);
              if (waited) {
                state.wait(state.events().front().counter, 0);
              }
              unsigned reports = 0;
              state.bind(0x200, &reports,
                         [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
              state.check_instruction(*consumer.value(), *wf);
              EXPECT_EQ(reports, !waited && (word == 0 || wave_size == 64 || kind == 2) ? 1u : 0u);
              ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
              if (kind != 2) {
                EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 8, 0), 1u);
              }
            }
          }
        }
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, WaitImmediateIsNotAScalarRegister) {
  GpuMemory memory("immediate_wait_memory");
  L2Cache l2("immediate_wait_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "immediate_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 256, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  util::StringDiagnostic error;
  for (uint16_t value : {0u, 1u, 31u, 63u}) {
    const auto words = cdna5::build_sopp(cdna5::kSWaitXcntSopp, {.simm16 = value});
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &state = wf->ensure_memory_wait_scoreboard();
    unsigned hazards = 0;
    state.bind(0x200, &hazards, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
    state.clear();
    state.add({state.issue(WaitCounterKind::Km),
               0x100,
               ~uint64_t{0},
               {RegClass::SGPR, value, 1},
               WaitCounterKind::Km,
               0xf});
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(hazards, 0u) << value;
  }
}

TEST(MemoryWaitShadowTest, ClearConditionsExcludeHeldSourcesResultsAndMappedVcc) {
  MemoryWaitShadow shadow;
  shadow.set(MemoryWaitShadow::index({RegClass::SGPR, 15, 1}));
  for (auto cls : {RegClass::EXEC, RegClass::VCC, RegClass::SCC, RegClass::M0}) {
    for (uint8_t kind : {MemoryWaitShadow::kResult, MemoryWaitShadow::kSource}) {
      const RegisterRef reg{cls, 0, 1};
      EXPECT_TRUE(shadow.conditions_are_clear());
      shadow.mark(reg, kind);
      EXPECT_FALSE(shadow.conditions_are_clear());
      shadow.clear(reg);
    }
  }
  shadow.set_sgpr_alias_end(16);
  EXPECT_TRUE(shadow.pending({RegClass::VCC, 1, 1}));
  EXPECT_FALSE(shadow.conditions_are_clear());
}

TEST(MemoryWaitShadowTest, VgprTupleExcludesAdjacentScalarSlots) {
  MemoryWaitShadow shadow;
  shadow.set(REGISTER_SET_MAX_VGPRS);
  for (uint8_t width = 1; width <= 16; ++width) {
    const uint16_t first = REGISTER_SET_MAX_VGPRS - width;
    EXPECT_FALSE(shadow.pending_vgpr(first, width));
    for (unsigned offset = 0; offset < width; ++offset) {
      shadow.set(first + offset, MemoryWaitShadow::kSource);
      EXPECT_TRUE(shadow.pending_vgpr(first, width));
      shadow.clear(first + offset);
    }
  }
}

TEST(MemoryWaitShadowTest, RangeQueriesMatchIndividualBitsAtWordAndBankBoundaries) {
  MemoryWaitShadow shadow;
  for (auto cls : {RegClass::VGPR, RegClass::SGPR, RegClass::TTMP, RegClass::EXEC}) {
    for (unsigned pending : {0u, 31u, 63u, 64u, 127u, 255u, 256u, 511u, 512u, 1023u}) {
      const auto bit = MemoryWaitShadow::index({cls, static_cast<uint16_t>(pending), 1});
      if (bit == MemoryWaitShadow::kRegisters) {
        continue;
      }
      for (uint8_t kind : {MemoryWaitShadow::kResult, MemoryWaitShadow::kSource}) {
        shadow.reset();
        shadow.set(bit, kind);
        for (unsigned start :
             {0u,   1u,   31u,  32u,  62u,  63u,  64u,  65u,  126u,  127u,  128u,
              254u, 255u, 256u, 257u, 510u, 511u, 512u, 513u, 1022u, 1023u, 1024u}) {
          for (uint8_t width : {0, 1, 2, 3, 4, 16, 32, 63, 64, 65, 127, 128, 255}) {
            for (bool write : {false, true}) {
              bool expected = false;
              for (unsigned i = 0; i < width; ++i) {
                expected |= shadow.test(
                    MemoryWaitShadow::index({cls, static_cast<uint16_t>(start + i), 1}), write);
              }
              EXPECT_EQ(shadow.pending({cls, static_cast<uint16_t>(start), width}, write), expected)
                  << static_cast<unsigned>(cls) << " pending=" << pending << " start=" << start
                  << " width=" << unsigned(width) << " write=" << write;
              if (write && cls == RegClass::VGPR && start + width <= REGISTER_SET_MAX_VGPRS) {
                EXPECT_EQ(shadow.pending_vgpr(static_cast<uint16_t>(start), width), expected);
              }
            }
          }
        }
        shadow.clear(bit);
        EXPECT_FALSE(shadow.test(bit, true));
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, WaterfallKeepsPendingResultsInTheirIssuingLanesAndBank) {
  using namespace rocjitsu::amdhsa;
  for (bool rmw : {false, true}) {
    for (unsigned bank : {0u, 1u, 3u}) {
      for (int wait : {-1, 0, 1}) {
        for (uint32_t consume_mask : {0x55555555u, 0xaaaaaaaau, 0xffffffffu}) {
          SCOPED_TRACE(rmw);
          SCOPED_TRACE(bank);
          SCOPED_TRACE(wait);
          SCOPED_TRACE(consume_mask);
          std::vector<uint32_t> code;
          auto emit = [&](auto words) { append_instruction(code, words); };
          auto bank_mode = [&](unsigned mode) {
            emit(cdna5::build_sopp(cdna5::kSSetVgprMsbSopp,
                                   {.simm16 = static_cast<uint16_t>(mode)}));
          };
          // Two divergent resource IDs, one for even lanes and one for odd lanes.
          emit(
              cdna5::build_vop3(cdna5::kVMbcntLoU32B32Vop3, {.vdst = 1, .src0 = 193, .src1 = 128}));
          emit(cdna5::build_vop2(cdna5::kVAndB32Vop2, {.src0 = 129, .vsrc1 = 1, .vdst = 1}));
          emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
          emit(cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 193, .sdst = 8}));
          const size_t loop = code.size();
          bank_mode(0);
          emit(cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 257, .vdst = 4}));
          emit(cdna5::build_vop3(cdna5::kVCmpEqU32Vop3, {.vdst = 6, .src0 = 4, .src1 = 257}));
          emit(cdna5::build_sop1(cdna5::kSAndSaveExecB32Sop1, {.ssrc0 = 6, .sdst = 10}));
          bank_mode(bank << 6);
          emit(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                    {.saddr = 0, .vdst = 2, .vaddr = 0}));
          emit(cdna5::build_sop2(cdna5::kSAndNot1B32Sop2, {.ssrc0 = 8, .ssrc1 = 126, .sdst = 8}));
          emit(cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 8, .sdst = 126}));
          bank_mode(rmw ? bank << 6 : bank);
          // The remaining lanes have not issued this load yet. Reading the same
          // physical VGPR there must not diagnose either waterfall iteration.
          if (rmw) {
            emit(cdna5::build_vop2(cdna5::kVFmacF32Vop2, {.src0 = 128, .vsrc1 = 0, .vdst = 2}));
          } else {
            emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 3}));
          }
          const auto displacement = static_cast<int16_t>(static_cast<int64_t>(loop) -
                                                         static_cast<int64_t>(code.size()) - 1);
          emit(cdna5::build_sopp(cdna5::kSCbranchExecnzSopp,
                                 {.simm16 = static_cast<uint16_t>(displacement)}));
          if (wait >= 0) {
            emit(cdna5::build_sopp(cdna5::kSWaitLoadcntSopp,
                                   {.simm16 = static_cast<uint16_t>(wait)}));
          }
          emit(cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 255, .sdst = 126}));
          code.push_back(consume_mask);
          if (rmw) {
            emit(cdna5::build_vop2(cdna5::kVFmacF32Vop2, {.src0 = 128, .vsrc1 = 0, .vdst = 2}));
          } else {
            emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 258, .vdst = 3}));
          }
          emit(S_ENDPGM_GFX12);
          uint32_t properties = 0;
          RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
          Gfx1250Sim sim;
          ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
          write_global_u32(*sim.memory, 0x400000, 0x12345678);
          const auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 1024, 2,
                                               false, false, false, properties, 16);
          test::AqlQueue queue(sim.memory, sim.cp());
          queue.dispatch(kernel, 32, 32, 0x400000);
          step_until_halted(*sim.engine, *sim.cu());
          ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
          const auto &snapshot = sim.snapshot->snapshots().front();
          for (unsigned lane = 0; lane < 32; ++lane) {
            EXPECT_EQ(snapshot.vgpr(bank * 256 + 2, lane), 0x12345678u);
            if (!rmw && (consume_mask & (uint32_t{1} << lane))) {
              EXPECT_EQ(snapshot.vgpr(3, lane), 0x12345678u);
            }
          }
          const unsigned expected = wait == 0
                                        ? 0
                                        : unsigned(wait == -1 && (consume_mask & 0x55555555u)) +
                                              unsigned(consume_mask & 0xaaaaaaaau ? 1 : 0);
          EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), expected);
        }
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, PendingBitsMatchLiveEventsThroughMixedRetirement) {
  uint32_t random_state = 0x1250;
  auto random = [&] {
    random_state = random_state * 1664525u + 1013904223u;
    return random_state;
  };
  auto validate = [&] {
    std::array<uint8_t, MemoryWaitShadow::kRegisters> expected{};
    for (const auto &event : state.events()) {
      for (unsigned offset = 0; offset < event.reg.width; ++offset) {
        auto reg = event.reg;
        reg.index += offset;
        const auto slot = MemoryWaitShadow::index(reg);
        if (slot < expected.size()) {
          expected[slot] |= event.counter == WaitCounterKind::X ? 2 : 1;
        }
      }
    }
    for (unsigned slot = 0; slot < expected.size(); ++slot) {
      ASSERT_EQ(shadow.test(slot), bool(expected[slot] & 1)) << slot;
      ASSERT_EQ(shadow.test(slot, true), bool(expected[slot])) << slot;
    }
  };
  constexpr WaitCounterKind counters[] = {WaitCounterKind::Load, WaitCounterKind::Ds,
                                          WaitCounterKind::Km, WaitCounterKind::X};
  for (unsigned step = 0; step < 4096; ++step) {
    SCOPED_TRACE(step);
    const unsigned choice = random() >> 24;
    const auto counter = counters[(random() >> 24) & 3];
    const bool scalar = ((random() >> 24) & 3) == 0;
    const RegisterRef reg{scalar ? RegClass::SGPR : RegClass::VGPR,
                          static_cast<uint16_t>((random() >> 24) & 15),
                          static_cast<uint8_t>(1 + ((random() >> 24) & 3))};
    const uint64_t lanes = uint64_t{1} << ((random() >> 24) & 3);
    const uint8_t bytes = 1u << ((random() >> 24) & 3);
    if (step % 64 == 0) {
      // Exercise reuse after both full retirement and explicit wave reset.
      if (step & 64) {
        state.clear();
      } else {
        for (auto kind : counters) {
          state.wait(kind, 0);
        }
      }
    } else if (choice < 160) {
      state.add({state.issue(counter, scalar), step, lanes, reg, counter, bytes});
    } else if (choice < 208) {
      state.wait(counter, (random() >> 24) & 3);
    } else {
      state.access(reg, lanes, bytes, choice & 1);
    }
    validate();
  }
}

TEST(MemoryWaitExecutionTest, MemoryProducerOverwriteIsCheckedBeforeExecution) {
  using namespace rocjitsu::amdhsa;
  class BeforeObserver final : public ExecutionPlugin {
  public:
    BeforeObserver(uint64_t pc, ComputeUnitCore *cu)
        : ExecutionPlugin("wait_before_test"), target(pc), cu(cu) {}
    void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &,
                                          Wavefront &wf) override {
      if (pc == target) {
        ++visits;
        diagnostics = cu->memory_wait_diagnostic_count();
        if (const auto *state = wf.memory_wait_scoreboard()) {
          planned_result = std::ranges::any_of(state->events(),
                                               [pc](const auto &event) { return event.pc == pc; });
        }
      }
    }
    uint64_t target;
    ComputeUnitCore *cu;
    unsigned visits = 0;
    uint64_t diagnostics = 0;
    bool planned_result = false;
  };
  for (bool scalar : {false, true}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(scalar);
      SCOPED_TRACE(waited);
      std::vector<uint32_t> code;
      auto emit = [&](auto words) { append_instruction(code, words); };
      emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
      if (scalar) {
        emit(make_s_load_b32_scaled_imm(4, 0, 0));
      } else {
        emit(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                  {.saddr = 0, .vdst = 2, .vaddr = 0}));
      }
      if (waited) {
        emit(cdna5::build_sopp(scalar ? cdna5::kSWaitKmcntSopp : cdna5::kSWaitLoadcntSopp,
                               {.simm16 = 0}));
      }
      const uint64_t consumer = 0x10000 + sizeof(kernel_descriptor_t) + code.size() * 4;
      if (scalar) {
        emit(make_s_load_b32_scaled_imm(4, 0, 0));
      } else {
        emit(cdna5::build_vds(cdna5::kDsLoadU16Vds, {.addr = 0, .vdst = 2}));
      }
      emit(S_ENDPGM_GFX12);
      Gfx1250Sim sim;
      ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
      auto observer = std::make_unique<BeforeObserver>(consumer, sim.cu());
      auto *observed = observer.get();
      sim.plugin_group->add(std::move(observer));
      sim.soc->set_plugin_group(sim.plugin_group);
      uint32_t properties = 0;
      RJ_AMDHSA_BITS_SET(properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
      write_global_u32(*sim.memory, 0x400000, 0x12345678);
      const auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false,
                                           false, false, properties, 16);
      test::AqlQueue queue(sim.memory, sim.cp());
      queue.dispatch(kernel, 32, 32, 0x400000);
      step_until_halted(*sim.engine, *sim.cu());
      EXPECT_EQ(observed->visits, 1u);
      EXPECT_TRUE(observed->planned_result);
      EXPECT_EQ(observed->diagnostics, waited ? 0u : 1u);
      EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), waited ? 0u : 1u);
    }
  }
}

TEST(MemoryWaitExecutionTest, TransposePrecheckUsesExpandedExecutionLanes) {
  GpuMemory memory("transpose_precheck_memory");
  L2Cache l2("transpose_precheck_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "transpose_precheck_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 106, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  for (uint64_t exec : {0ull, 1ull, 0x80000000ull}) {
    wf->set_exec(exec);
    for (unsigned pending : {0, 8}) {
      SCOPED_TRACE(exec);
      SCOPED_TRACE(pending);
      const auto words = cdna5::build_vglobal(cdna5::kGlobalLoadTr4B64Vglobal,
                                              {.saddr = 0, .vdst = 8, .vaddr = 0});
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.clear();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      state.add({state.issue(WaitCounterKind::Ds),
                 0x100,
                 uint64_t{1} << 7,
                 {RegClass::VGPR, static_cast<uint16_t>(pending), 1},
                 WaitCounterKind::Ds,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(reports, exec ? 1u : 0u);
    }
  }
}

TEST(MemoryWaitExecutionTest, ModernVectorBufferTypeSuppressesWritebackButStillIssues) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    GpuMemory memory("buffer_result_memory");
    L2Cache l2("buffer_result_l2");
    l2.set_backing_memory(&memory);
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.functional_quantum = 1;
    config.sgprs_per_wf = 96;
    config.vgprs_per_wf = 32;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "buffer_result_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x4000, 96, 32, 32);
    ASSERT_NE(wf, nullptr);
    auto decoder = Decoder::create(arch);
    auto &scoreboard = wf->ensure_memory_wait_scoreboard();
    const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4;
    const auto sb = wf->sgpr_alloc().base, vb = wf->vgpr_alloc().base;
    constexpr uint32_t address = 0x8000, initial = 0x55555555, value = 0x44444444;
    cu->write_sgpr(sb, address);
    cu->write_sgpr(sb + 1, 4u << 16);
    cu->write_sgpr(sb + 2, 4);
    wf->set_exec(1);
    uint64_t pc = 0x10000;
    for (unsigned form : {0u, 1u, 2u}) {
      const bool typed = form == 1, atomic = form == 2;
      std::vector<uint32_t> words;
      const auto set_words = [&](const auto &encoded) {
        words.assign(encoded.begin(), encoded.end());
      };
      if (gfx12) {
        const uint16_t opcode = typed    ? rdna4::kTbufferLoadFormatXVbuffer
                                : atomic ? rdna4::kBufferAtomicAddU32Vbuffer
                                         : rdna4::kBufferLoadB32Vbuffer;
        set_words(rdna4::build_vbuffer(opcode, {.soffset = 124,
                                                .vdata = 0,
                                                .rsrc = 0,
                                                .th = uint8_t(atomic),
                                                .format = uint8_t(typed ? 20 : 0)}));
      } else if (typed) {
        set_words(
            rdna3::build_mtbuf(rdna3::kTbufferLoadFormatXMtbuf, {.format = 20, .soffset = 124}));
      } else {
        set_words(rdna3::build_mubuf(atomic ? rdna3::kBufferAtomicAddU32Mubuf
                                            : rdna3::kBufferLoadB32Mubuf,
                                     {.glc = uint8_t(atomic), .soffset = 124}));
      }
      const auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      SCOPED_TRACE(testing::Message() << arch << ' ' << decoded.value()->mnemonic());
      for (const uint32_t control :
           {0x20014000u, 0x20000000u, 0x40014000u, 0x80014000u, 0x80000000u, 0xc0014000u}) {
        if (atomic && control == 0x20000000) {
          continue;
        }
        const bool writes = (control >> 30) == 0;
        cu->write_sgpr(sb + 3, control);
        // Pending descriptor reads survive a TYPE mismatch. A result-register
        // conflict is checked only for operations that write it.
        for (const auto &pending :
             {RegisterRef{RegClass::SGPR, 3, 1}, RegisterRef{RegClass::VGPR, 0, 1}}) {
          if (atomic && pending.cls == RegClass::VGPR) {
            continue; // Returning atomics use VDATA as a source as well.
          }
          scoreboard.clear();
          unsigned warnings = 0;
          const auto counter = WaitCounterKind::Ds;
          scoreboard.add({scoreboard.issue(counter), pc - 4, 1, pending, counter, 0xf});
          scoreboard.bind(pc, &warnings,
                          [](void *ctx, const auto &) { ++*static_cast<unsigned *>(ctx); });
          scoreboard.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(warnings != 0, pending.cls == RegClass::SGPR || writes) << control;
        }
        for (bool wait : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << "control=" << std::hex << control << " waited=" << wait);
          scoreboard.clear();
          cu->write_vgpr(vb, 0, initial);
          cu->write_vgpr(vb + 1, 0, 0);
          memory.write32(address, value);
          cu->l1_vector().invalidate_all();
          l2.invalidate_all();
          memory.load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, pc);
          auto next = pc + words.size() * 4;
          if (wait) {
            const auto wait_word = gfx12
                                       ? rdna4::build_sopp(rdna4::kSWaitLoadcntSopp)[0]
                                       : rdna3::build_sopp(rdna3::kSWaitcntSopp, {.simm16 = 0})[0];
            memory.write32(next, wait_word);
            next += 4;
          }
          const auto consume =
              gfx12 ? rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = 256, .vdst = 1})
                    : rdna3::build_vop1(rdna3::kVMovB32Vop1, {.src0 = 256, .vdst = 1});
          memory.write32(next, consume[0]);
          wf->pc = pc;
          cu->run_issue_cycle(1);
          ASSERT_EQ(wf->pc, pc + words.size() * 4) << unsigned(wf->instruction_execution_error());
          EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Load), 1u);
          const auto before = cu->memory_wait_diagnostic_count();
          for (unsigned tick = 0; wf->pc < next + 4 && tick < 32; ++tick) {
            cu->run_issue_cycle(1);
          }
          ASSERT_EQ(wf->pc, next + 4);
          EXPECT_EQ(cu->memory_wait_diagnostic_count() - before, unsigned(writes && !wait));
          const uint32_t result = !writes ? initial : control == 0x20000000 ? 0 : value;
          EXPECT_EQ(cu->read_vgpr(vb, 0), result);
          EXPECT_EQ(cu->read_vgpr(vb + 1, 0), result);
          pc += 64;
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx11BufferAddressReadsRequireAnAvailableScalarOffset) {
  GpuMemory memory("buffer_offsets");
  L2Cache l2("buffer_offsets_l2");
  ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.sgprs_per_wf = 16;
  cfg.vgprs_per_wf = 16;
  cfg.num_wf_slots = 1;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "buffer_offsets", cfg, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0, 16, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  cu->write_sgpr(wf->sgpr_alloc().base + 3, 0x20014000);
  auto decoder = Decoder::create(cfg.arch);
  for (uint8_t offset : {8, 40, 124, 128}) {
    const auto words =
        rdna3::build_mubuf(rdna3::kBufferLoadB32Mubuf, {.vaddr = 4, .offen = 1, .soffset = offset});
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    auto &state = wf->ensure_memory_wait_scoreboard();
    unsigned reports = 0;
    state.clear();
    state.bind(0x200, &reports, [](void *p, const MemoryWaitScoreboard::Hazard &) {
      ++*static_cast<unsigned *>(p);
    });
    state.add({state.issue(WaitCounterKind::Load),
               0x100,
               1,
               {RegClass::VGPR, 4, 1},
               WaitCounterKind::Load,
               0xf});
    state.check_instruction(*inst.value(), *wf);
    EXPECT_EQ(reports, offset == 40 ? 0u : 1u) << unsigned(offset);
  }
  wf->halt();
}

TEST(MemoryWaitExecutionTest, ModernRejectedBufferReadsOnlyItsRequiredDescriptorWords) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    GpuMemory memory("buffer_vaddr_memory");
    L2Cache l2("buffer_vaddr_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 96;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "buffer_vaddr", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 96, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4;
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    if (!gfx12) {
      cu->write_sgpr(wf->sgpr_alloc().base + 3, 0x20014000u);
      for (bool typed : {false, true}) {
        for (bool tfe : {false, true}) {
          for (uint8_t vdata : {30, 31}) {
            // Both forms write two VGPRs, either two data words or one data word plus TFE.
            const auto words = typed ? rdna3::build_mtbuf(tfe ? rdna3::kTbufferLoadFormatXMtbuf
                                                              : rdna3::kTbufferLoadFormatXyMtbuf,
                                                          {.format = 20,
                                                           .vaddr = 4,
                                                           .vdata = vdata,
                                                           .tfe = uint8_t(tfe),
                                                           .offen = 1,
                                                           .soffset = 12})
                                     : rdna3::build_mubuf(tfe ? rdna3::kBufferLoadB32Mubuf
                                                              : rdna3::kBufferLoadB64Mubuf,
                                                          {.vaddr = 4,
                                                           .vdata = vdata,
                                                           .tfe = uint8_t(tfe),
                                                           .offen = 1,
                                                           .soffset = 12});
            auto load = decoder->decode_window(words);
            ASSERT_TRUE(load.succeeded());
            for (RegisterRef source : {RegisterRef{RegClass::VGPR, 4, 1},
                                       {RegClass::SGPR, 0, 1},
                                       {RegClass::SGPR, 1, 1},
                                       {RegClass::SGPR, 2, 1},
                                       {RegClass::SGPR, 3, 1},
                                       {RegClass::SGPR, 12, 1}}) {
              SCOPED_TRACE(testing::Message()
                           << arch << " typed=" << typed << " tfe=" << tfe
                           << " vdata=" << unsigned(vdata) << " source=" << source.index);
              unsigned reports = 0;
              auto &state = wf->ensure_memory_wait_scoreboard();
              state.clear();
              state.bind(0x200, &reports,
                         [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
              state.add({state.issue(WaitCounterKind::Load), 0x100, 1, source,
                         WaitCounterKind::Load, 0xf});
              state.check_instruction(*load.value(), *wf);
              EXPECT_EQ(reports, unsigned(vdata == 30));
              const auto lanes = MemoryWaitScoreboard::memory_lanes(*load.value(), *wf);
              EXPECT_EQ(lanes.issue, 1u);
              EXPECT_EQ(lanes.result, unsigned(vdata == 30));
              state.access(source, 1, 0xf, false);
              EXPECT_EQ(reports, 1u);
            }
          }
        }
      }
    }
    struct Form {
      uint16_t gfx11_opcode, gfx12_opcode;
      bool formatted;
      bool typed = false;
      uint8_t encoded_format = 0;
    };
    const Form forms[] = {
        {rdna3::kBufferLoadB32Mubuf, rdna4::kBufferLoadB32Vbuffer, false},
        {rdna3::kBufferLoadD16HiB16Mubuf, rdna4::kBufferLoadD16HiB16Vbuffer, false},
        {rdna3::kBufferLoadD16FormatXMubuf, rdna4::kBufferLoadD16FormatXVbuffer, true},
        {rdna3::kBufferStoreD16FormatXMubuf, rdna4::kBufferStoreD16FormatXVbuffer, true},
        {rdna3::kTbufferLoadFormatXMtbuf, rdna4::kTbufferLoadFormatXVbuffer, true, true, 0},
        {rdna3::kTbufferLoadFormatXMtbuf, rdna4::kTbufferLoadFormatXVbuffer, true, true, 20},
        {rdna3::kTbufferStoreD16FormatXMtbuf, rdna4::kTbufferStoreD16FormatXVbuffer, true, true, 0},
        {rdna3::kTbufferStoreD16FormatXMtbuf, rdna4::kTbufferStoreD16FormatXVbuffer, true, true,
         20},
    };
    for (const auto form : forms) {
      std::array<uint32_t, 3> words{};
      if (gfx12) {
        std::ranges::copy(
            rdna4::build_vbuffer(
                form.gfx12_opcode,
                {.soffset = 12, .vdata = 8, .format = form.encoded_format, .offen = 1, .vaddr = 4}),
            words.begin());
      } else if (form.typed) {
        std::ranges::copy(
            rdna3::build_mtbuf(
                form.gfx11_opcode,
                {.format = form.encoded_format, .vaddr = 4, .vdata = 8, .offen = 1, .soffset = 12}),
            words.begin());
      } else {
        std::ranges::copy(rdna3::build_mubuf(form.gfx11_opcode,
                                             {.vaddr = 4, .vdata = 8, .offen = 1, .soffset = 12}),
                          words.begin());
      }
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      for (uint32_t control : {0x20014000u, 0x20000000u, 0x80014000u}) {
        cu->write_sgpr(wf->sgpr_alloc().base + 3, control);
        for (RegisterRef pending : {RegisterRef{RegClass::VGPR, 4, 1},
                                    {RegClass::VGPR, 8, 1},
                                    {RegClass::SGPR, 0, 1},
                                    {RegClass::SGPR, 1, 1},
                                    {RegClass::SGPR, 2, 1},
                                    {RegClass::SGPR, 3, 1},
                                    {RegClass::SGPR, 12, 1}}) {
          if (pending.cls == RegClass::VGPR && pending.index == 8 &&
              !decoded.value()->mnemonic().starts_with("buffer_store_") &&
              !decoded.value()->mnemonic().starts_with("tbuffer_store_")) {
            continue;
          }
          SCOPED_TRACE(testing::Message()
                       << arch << " " << decoded.value()->mnemonic() << " descriptor=" << std::hex
                       << control << " reg=" << pending.index);
          unsigned reports = 0;
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          state.bind(0x200, &reports, [](void *p, const MemoryWaitScoreboard::Hazard &) {
            ++*static_cast<unsigned *>(p);
          });
          state.add(
              {state.issue(WaitCounterKind::Load), 0x100, 1, pending, WaitCounterKind::Load, 0xf});
          state.check_instruction(*decoded.value(), *wf);
          bool reads = control == 0x20014000u && (!form.typed || form.encoded_format != 0);
          if (pending.cls == RegClass::VGPR && pending.index == 8) {
            reads = reads && (decoded.value()->mnemonic().starts_with("buffer_store_") ||
                              decoded.value()->mnemonic().starts_with("tbuffer_store_"));
          }
          if (!reads && pending.cls == RegClass::SGPR) {
            if (form.formatted) {
              reads = pending.index == 3;
            } else if (gfx12) {
              reads = pending.index >= 1 && pending.index <= 3;
            } else {
              reads = pending.index <= 3 || (pending.index == 12 && control == 0x20000000u);
            }
          }
          EXPECT_EQ(reports, unsigned(reads));
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, BufferTypeSuppressesResultsButKeepsEncodedSourceDependencies) {
  class Observer final : public ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("planning_observer") {}
    void onAmdgpuReadScalarRegister(const Wavefront *, RegisterRef) override { ++reads; }
    unsigned reads = 0;
  };
  GpuMemory memory("buffer_type_precheck_memory");
  L2Cache l2("buffer_type_precheck_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "buffer_type_precheck_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 106, 32);
  ASSERT_NE(wf, nullptr);
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto *observed = observer.get();
  group->add(std::move(observer));
  cu->set_plugin_group(group);
  group->onInit();
  auto decoder = Decoder::create(config.arch);
  for (uint8_t selector : {4, 104, 108}) {
    const RegisterRef descriptor = selector == 4     ? RegisterRef{RegClass::SGPR, 7, 1}
                                   : selector == 104 ? RegisterRef{RegClass::VCC, 1, 1}
                                                     : RegisterRef{RegClass::TTMP, 3, 1};
    for (uint32_t type : {0, 1, 2, 3}) {
      cu->write_sgpr(wf->sgpr_alloc().base + 7, type << 30);
      wf->set_vcc_raw(uint64_t{type} << 62);
      wf->set_ttmp(3, type << 30);
      for (uint64_t exec : {0ull, 1ull}) {
        wf->set_exec(exec);
        for (RegisterRef pending :
             {RegisterRef{RegClass::VGPR, 8, 1}, RegisterRef{RegClass::VGPR, 0, 1}, descriptor}) {
          SCOPED_TRACE(selector);
          SCOPED_TRACE(type);
          SCOPED_TRACE(exec);
          SCOPED_TRACE(static_cast<unsigned>(pending.cls));
          SCOPED_TRACE(pending.index);
          const auto words = cdna5::build_vbuffer(
              cdna5::kBufferLoadB32Vbuffer,
              {.soffset = 124, .vdata = 8, .rsrc = selector, .offen = 1, .vaddr = 0});
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          state.add(
              {state.issue(WaitCounterKind::Ds), 0x100, 1, pending, WaitCounterKind::Ds, 0xf});
          const auto reads_before = observed->reads;
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(reports, pending.cls != RegClass::VGPR || (exec && !type) ? 1u : 0u);
          EXPECT_EQ(observed->reads, reads_before);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DelayImmediatesDoNotAliasPendingRegisters) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned pending_kind : {0u, 1u, 2u}) {
      // Exercise the VGPR-only shortcut, a pending SMEM result, and XCNT's
      // scalar/EXEC replay sources, using decoded memory producers.
      if (pending_kind == 2 && arch != rocjitsu::IsaFamily::Cdna5) {
        continue;
      }
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(pending_kind);
      GpuMemory memory("immediate_wait_memory");
      L2Cache l2("immediate_wait_l2");
      ComputeUnitCore::Config config{};
      config.arch = arch;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.xcnt_diagnostics =
          pending_kind == 2 ? MemoryWaitDiagnostics::Warn : MemoryWaitDiagnostics::Off;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 106;
      config.vgprs_per_wf = 256;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "immediate_wait_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 106, 256, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32);
      ASSERT_NE(wf, nullptr);
      wf->set_mode_raw(wf->mode_raw() | (1u << 25));
      auto decoder = Decoder::create(arch);
      for (bool delay : {false, true}) {
        if (delay && arch == rocjitsu::IsaFamily::Cdna4) {
          continue;
        }
        for (uint16_t immediate : {0x33, 0x133, 0x1ff}) {
          SCOPED_TRACE(delay);
          SCOPED_TRACE(immediate);
          const auto destination = static_cast<uint8_t>(immediate >= 256 ? immediate - 256 : 51);
          std::vector<uint32_t> load, scalar, control;
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            append_instruction(load, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                          {.saddr = 0, .vdst = destination}));
            append_instruction(scalar, make_s_load_b32_scaled_imm(4, 0, 0));
            append_instruction(
                control,
                cdna5::build_vop1(cdna5::kVMovB32Vop1,
                                  {.src0 = static_cast<uint16_t>(256 + destination), .vdst = 8}));
          } else if (arch == rocjitsu::IsaFamily::Cdna4) {
            append_instruction(load,
                               cdna4::build_flat(cdna4::kFlatLoadDwordFlat,
                                                 {.seg = 2, .saddr = 0, .vdst = destination}));
            append_instruction(scalar, cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sdata = 4}));
            append_instruction(
                control,
                cdna4::build_vop1(cdna4::kVMovB32Vop1,
                                  {.src0 = static_cast<uint16_t>(256 + destination), .vdst = 8}));
          } else {
            append_instruction(load,
                               rdna3::build_flat(rdna3::kFlatLoadB32Flat,
                                                 {.seg = 2, .saddr = 0, .vdst = destination}));
            append_instruction(scalar, rdna3::build_smem(rdna3::kSLoadB32Smem, {.sdata = 4}));
            append_instruction(
                control,
                rdna3::build_vop1(rdna3::kVMovB32Vop1,
                                  {.src0 = static_cast<uint16_t>(256 + destination), .vdst = 8}));
          }
          const auto words =
              arch == rocjitsu::IsaFamily::Cdna4
                  ? cdna4::build_sopp(cdna4::kSSleepSopp, {.simm16 = immediate})
                  : rdna3::build_sopp(delay ? rdna3::kSDelayAluSopp : rdna3::kSSleepSopp,
                                      {.simm16 = immediate});
          util::StringDiagnostic error;
          auto producer = decoder->decode_window(load, 0, error.emitter());
          auto smem = decoder->decode_window(scalar, 0, error.emitter());
          auto consumer = decoder->decode_window(words, 0, error.emitter());
          auto actual_read = decoder->decode_window(control, 0, error.emitter());
          ASSERT_TRUE(producer.succeeded()) << error.message();
          ASSERT_TRUE(smem.succeeded()) << error.message();
          ASSERT_TRUE(consumer.succeeded()) << error.message();
          ASSERT_TRUE(actual_read.succeeded()) << error.message();
          for (uint64_t exec : {0ull, 1ull}) {
            SCOPED_TRACE(exec);
            auto &state = wf->ensure_memory_wait_scoreboard();
            state.clear();
            wf->set_exec(1);
            cu->track_memory_wait(*producer.value(), *wf);
            if (pending_kind == 1) {
              cu->track_memory_wait(*smem.value(), *wf);
            }
            if (pending_kind == 2) {
              EXPECT_GT(state.outstanding(WaitCounterKind::X), 0u);
            }
            std::vector<MemoryWaitScoreboard::Hazard> hazards;
            state.bind(0x200, &hazards, [](void *p, const auto &hazard) {
              static_cast<decltype(hazards) *>(p)->push_back(hazard);
            });
            wf->set_exec(exec);
            state.check_instruction(*consumer.value(), *wf);
            EXPECT_TRUE(hazards.empty());
            wf->set_exec(1);
            state.check_instruction(*actual_read.value(), *wf);
            ASSERT_EQ(hazards.size(), 1u);
            EXPECT_EQ(hazards[0].reg, (RegisterRef{RegClass::VGPR, destination, 1}));
            EXPECT_EQ(hazards[0].consumer_pc, 0x200u);
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DecodedScalarIssueUsesArchitecturalWaitDomain) {
  using namespace waitcheck_detail;
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("scalar_issue_memory");
    L2Cache l2("scalar_issue_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "scalar_issue_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32);
    ASSERT_NE(wf, nullptr);
    const auto words = arch == rocjitsu::IsaFamily::Cdna5 ? make_s_load_b32_scaled_imm(4, 0, 0)
                       : arch == rocjitsu::IsaFamily::Cdna4
                           ? cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sdata = 4})
                           : rdna3::build_smem(rdna3::kSLoadB32Smem, {.sdata = 4});
    auto decoder = Decoder::create(arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    auto &inst = *decoded.value();
    inst.execute(inst, wf);
    ASSERT_NE(inst.data(), nullptr);
    const auto expected = WaitcheckTarget::classify_events(inst, arch);
    ASSERT_TRUE(expected.succeeded());
    ASSERT_FALSE(expected.value().empty());
    const auto &event = expected.value().front();
    cu->track_memory_wait(inst, *wf);
    auto &state = wf->ensure_memory_wait_scoreboard();
    ASSERT_FALSE(state.events().empty());
    EXPECT_EQ(state.events().front().counter, event.counter);
    EXPECT_EQ(state.outstanding(event.counter),
              MemoryWaitScoreboard::issue_units(inst, event, arch));
    state.wait(event.counter, 0);
    EXPECT_TRUE(state.empty());
  }
}

TEST(MemoryWaitFootprintTest, ScalarRelativeAccessesMatchExecution) {
  class ScalarObserver final : public ExecutionPlugin {
  public:
    ScalarObserver() : ExecutionPlugin("scalar_relative_footprint") {}
    std::vector<RegisterRef> reads, writes;
    void onAmdgpuReadScalarRegister(const Wavefront *, RegisterRef reg) override {
      reads.push_back(reg);
    }
    void onAmdgpuWriteScalarRegister(const Wavefront *, RegisterRef reg) override {
      writes.push_back(reg);
    }
  };
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("scalar_relative_memory");
    L2Cache l2("scalar_relative_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "scalar_relative_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, arch == rocjitsu::IsaFamily::Cdna5 ? 32 : 64);
    ASSERT_NE(wf, nullptr);
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto observer = std::make_unique<ScalarObserver>();
    auto *observed = observer.get();
    group->add(std::move(observer));
    cu->set_plugin_group(group);
    group->onInit();
    auto decoder = Decoder::create(arch);
    for (unsigned op = 0; op < (arch == rocjitsu::IsaFamily::Cdna4 ? 4u : 5u); ++op) {
      SCOPED_TRACE(op);
      const auto words =
          arch == rocjitsu::IsaFamily::Cdna4
              ? cdna4::build_sop1(cdna4::kSMovrelsB32Sop1 + op, {.ssrc0 = 4, .sdst = 32})
          : arch == rocjitsu::IsaFamily::Rdna3
              ? rdna3::build_sop1(rdna3::kSMovrelsB32Sop1 + op, {.ssrc0 = 4, .sdst = 32})
              : cdna5::build_sop1(cdna5::kSMovrelsB32Sop1 + op, {.ssrc0 = 4, .sdst = 32});
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      for (uint32_t m0 :
           {0u, 3u, 35u, 37u, 74u, 92u, 102u, 104u, 0x230003u, 0x100u, 0x80000002u, 0xffffffffu}) {
        SCOPED_TRACE(m0);
        wf->set_exec_raw(~uint64_t{0});
        wf->set_m0(m0);
        observed->reads.clear();
        observed->writes.clear();
        ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
        auto reads = observed->reads;
        auto writes = observed->writes;
        // Named-register getters/setters do not issue scalar-observer callbacks.
        // Supplement those aliases from the documented scalar selector map.
        const unsigned width = op == 1 || op == 3 ? 2 : 1;
        const uint64_t offset = width == 2 ? m0 & ~1u : m0;
        uint64_t src = 4 + (op == 4 ? m0 & 0x3ffu : op < 2 ? offset : 0);
        const uint64_t dst = 32 + (op == 4 ? (m0 >> 16) & 0x3ffu : op >= 2 ? offset : 0);
        const auto valid = [&](uint64_t selector) {
          return selector + width <= 108 &&
                 !(arch == rocjitsu::IsaFamily::Cdna4 && selector >= 102 && selector < 104);
        };
        if (!valid(src)) {
          src = 0;
        }
        auto named = [&](uint64_t selector, auto &accesses) {
          for (unsigned word = 0; word < width; ++word) {
            if (selector + word == 106 || selector + word == 107) {
              accesses.push_back({RegClass::VCC, static_cast<uint16_t>(selector + word - 106), 1});
            }
          }
        };
        if (valid(dst)) {
          named(src, reads);
          named(dst, writes);
        }
        wf->set_exec_raw(~uint64_t{0});
        wf->set_m0(m0);
        auto &state = wf->ensure_memory_wait_scoreboard();
        unsigned reports = 0;
        state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        for (auto cls : {RegClass::SGPR, RegClass::TTMP, RegClass::VCC, RegClass::EXEC,
                         RegClass::M0, RegClass::FLAT_SCRATCH, RegClass::SCC}) {
          const unsigned count =
              cls == RegClass::SGPR                                                            ? 106
              : cls == RegClass::TTMP                                                          ? 16
              : cls == RegClass::VCC || cls == RegClass::EXEC || cls == RegClass::FLAT_SCRATCH ? 2
                                                                                               : 1;
          for (unsigned index = 0; index < count; ++index) {
            for (bool replay : {false, true}) {
              const RegisterRef reg{cls, static_cast<uint16_t>(index), 1};
              auto overlaps = [&](const auto &accesses) {
                return std::ranges::any_of(accesses, [&](RegisterRef access) {
                  return access.cls == cls && index >= access.index &&
                         index < unsigned(access.index + access.width);
                });
              };
              const bool expected =
                  overlaps(writes) || (!replay && (overlaps(reads) || cls == RegClass::M0));
              state.clear();
              reports = 0;
              const auto counter = replay ? WaitCounterKind::X : WaitCounterKind::Km;
              state.add({state.issue(counter), 0x80, ~uint64_t{0}, reg, counter, 0xf});
              const auto read_count = observed->reads.size();
              const auto write_count = observed->writes.size();
              state.check_instruction(*decoded.value(), *wf);
              EXPECT_EQ(reports != 0, expected) << "class=" << static_cast<unsigned>(cls)
                                                << " index=" << index << " replay=" << replay;
              EXPECT_EQ(observed->reads.size(), read_count);
              EXPECT_EQ(observed->writes.size(), write_count);
            }
          }
        }
        state.clear();
      }
    }
    group->onShutdown();
  }
}

TEST(MemoryWaitExecutionTest, ScalarStoresReadTheirDataAndHaveNoRegisterResult) {
  GpuMemory memory("scalar_store_plan_memory");
  L2Cache l2("scalar_store_plan_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "scalar_store_plan_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  const auto words = cdna4::build_smem(cdna4::kSStoreDwordSmem, {.sdata = 4});
  util::StringDiagnostic error;
  auto decoded = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  auto &inst = *decoded.value();
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (bool waited : {false, true}) {
    state.clear();
    unsigned reads = 0, writes = 0;
    std::pair<unsigned *, unsigned *> counts{&reads, &writes};
    state.bind(0x100, &counts, [](void *p, const auto &hazard) {
      auto &[reads, writes] = *static_cast<decltype(counts) *>(p);
      ++*(hazard.write ? writes : reads);
    });
    state.add({state.issue(WaitCounterKind::Ds, true),
               0x80,
               ~uint64_t{0},
               {RegClass::SGPR, 4, 1},
               WaitCounterKind::Ds,
               0xf});
    if (waited) {
      state.wait(WaitCounterKind::Ds, 0);
    }
    state.check_instruction(inst, *wf);
    EXPECT_EQ(reads, waited ? 0u : 1u);
    EXPECT_EQ(writes, 0u);
  }
  state.clear();
  cu->track_memory_wait(inst, *wf);
  EXPECT_TRUE(state.events().empty());
  EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
}

TEST(MemoryWaitExecutionTest, ScalarMemoryRegisterOffsetIsCheckedBeforeAddressCalculation) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    GpuMemory memory("smem_offset_wait_memory");
    L2Cache l2("smem_offset_wait_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "smem_offset_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32);
    ASSERT_NE(wf, nullptr);
    auto decoder = Decoder::create(arch);
    const auto load = [&](uint8_t destination, bool register_offset, uint32_t immediate) {
      const uint8_t selector = register_offset ? 4 : arch == rocjitsu::IsaFamily::Rdna1 ? 125 : 124;
      switch (arch) {
      case rocjitsu::IsaFamily::Cdna4:
        return cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sdata = destination,
                                                          .soffset_en = register_offset,
                                                          .imm = 1,
                                                          .offset = immediate,
                                                          .soffset = selector});
      case rocjitsu::IsaFamily::Rdna1:
        return rdna1::build_smem(rdna1::kSLoadDwordSmem,
                                 {.sdata = destination, .offset = immediate, .soffset = selector});
      case rocjitsu::IsaFamily::Rdna3:
        return rdna3::build_smem(rdna3::kSLoadB32Smem,
                                 {.sdata = destination, .offset = immediate, .soffset = selector});
      case rocjitsu::IsaFamily::Rdna4:
        return rdna4::build_smem(rdna4::kSLoadB32Smem,
                                 {.sdata = destination, .ioffset = immediate, .soffset = selector});
      default:
        return cdna5::build_smem(cdna5::kSLoadB32Smem,
                                 {.sdata = destination, .ioffset = immediate, .soffset = selector});
      }
    };
    util::StringDiagnostic error;
    auto producer = decoder->decode_window(load(4, false, 0), 0, error.emitter());
    ASSERT_TRUE(producer.succeeded()) << error.message();
    cu->write_sgpr(wf->sgpr_alloc().base, 0x400000);
    cu->write_sgpr(wf->sgpr_alloc().base + 1, 0);
    cu->write_sgpr(wf->sgpr_alloc().base + 4, 16);
    auto &state = wf->ensure_memory_wait_scoreboard();
    for (bool register_offset : {false, true}) {
      for (uint32_t immediate : {0u, 4u}) {
        for (bool waited : {false, true}) {
          SCOPED_TRACE(register_offset);
          SCOPED_TRACE(immediate);
          SCOPED_TRACE(waited);
          auto consumer =
              decoder->decode_window(load(8, register_offset, immediate), 0, error.emitter());
          ASSERT_TRUE(consumer.succeeded()) << error.message();
          state.clear();
          cu->track_memory_wait(*producer.value(), *wf);
          ASSERT_EQ(state.events().size(), 1u);
          if (waited) {
            state.wait(state.events().front().counter, 0);
          }
          unsigned reports = 0;
          state.bind(0x200, &reports,
                     [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
          state.check_instruction(*consumer.value(), *wf);
          EXPECT_EQ(reports, register_offset && !waited ? 1u : 0u);
          ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
          ASSERT_NE(consumer.value()->data(), nullptr);
          EXPECT_EQ(consumer.value()->data_as<ScalarMemState>()->addr,
                    0x400000u + (register_offset ? 16 : 0) + immediate);
          if (register_offset) {
            EXPECT_EQ(consumer.value()->src_operand(1)->to_register_ref(),
                      (RegisterRef{RegClass::SGPR, 4, 1}));
            EXPECT_NE(consumer.value()->disassemble().find(", s4"), std::string::npos);
            if (immediate) {
              EXPECT_NE(consumer.value()->disassemble().find(" offset:4"), std::string::npos);
            }
          } else {
            EXPECT_EQ(consumer.value()->src_operand(1)->const_value(), immediate);
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ScalarBufferDescriptorChecksItsConsumedVccWords) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna3,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    GpuMemory memory("smem_buffer_wait_memory");
    L2Cache l2("smem_buffer_wait_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "smem_buffer_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, 32);
    ASSERT_NE(wf, nullptr);
    auto decoder = Decoder::create(arch);
    const auto load = [&](uint8_t destination, bool buffer) {
      const uint8_t base = buffer ? 52 : 0;
      switch (arch) {
      case rocjitsu::IsaFamily::Rdna1:
        return rdna1::build_smem(buffer ? rdna1::kSBufferLoadDwordSmem : rdna1::kSLoadDwordSmem,
                                 {.sbase = base, .sdata = destination, .soffset = 125});
      case rocjitsu::IsaFamily::Rdna3:
        return rdna3::build_smem(buffer ? rdna3::kSBufferLoadB32Smem : rdna3::kSLoadB32Smem,
                                 {.sbase = base, .sdata = destination, .soffset = 124});
      case rocjitsu::IsaFamily::Rdna4:
        return rdna4::build_smem(buffer ? rdna4::kSBufferLoadB32Smem : rdna4::kSLoadB32Smem,
                                 {.sbase = base, .sdata = destination, .soffset = 124});
      default:
        return cdna5::build_smem(buffer ? cdna5::kSBufferLoadB32Smem : cdna5::kSLoadB32Smem,
                                 {.sbase = base, .sdata = destination, .soffset = 124});
      }
    };
    util::StringDiagnostic error;
    auto consumer = decoder->decode_window(load(8, true), 0, error.emitter());
    ASSERT_TRUE(consumer.succeeded()) << error.message();
    cu->write_sgpr(wf->sgpr_alloc().base + 104, 0x400000);
    cu->write_sgpr(wf->sgpr_alloc().base + 105, 0);
    wf->set_vcc_raw(4);
    auto &state = wf->ensure_memory_wait_scoreboard();
    for (uint8_t word : {0, 1}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(word);
        SCOPED_TRACE(waited);
        auto producer = decoder->decode_window(load(106 + word, false), 0, error.emitter());
        ASSERT_TRUE(producer.succeeded()) << error.message();
        state.clear();
        cu->track_memory_wait(*producer.value(), *wf);
        ASSERT_EQ(state.events().size(), 1u);
        ASSERT_EQ(state.events().front().reg, (RegisterRef{RegClass::VCC, word, 1}));
        if (waited) {
          state.wait(state.events().front().counter, 0);
        }
        unsigned reports = 0;
        state.bind(0x200, &reports,
                   [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
        state.check_instruction(*consumer.value(), *wf);
        const bool consumed = word == 0 || arch == rocjitsu::IsaFamily::Cdna5;
        EXPECT_EQ(reports, consumed && !waited ? 1u : 0u);
        ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
        ASSERT_NE(consumer.value()->data(), nullptr);
        const auto *payload = consumer.value()->data_as<ScalarMemState>();
        EXPECT_EQ(payload->addr, 0x400000u);
        EXPECT_EQ(payload->load_dword_mask, 1u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, ScalarBufferStoreChecksItsConsumedBaseWords) {
  GpuMemory memory("smem_store_wait_memory");
  L2Cache l2("smem_store_wait_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "smem_store_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, 64);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  const auto words =
      cdna4::build_smem(cdna4::kSBufferStoreDwordSmem, {.sbase = 52, .sdata = 8, .imm = 1});
  util::StringDiagnostic error;
  auto consumer = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(consumer.succeeded()) << error.message();
  cu->write_sgpr(wf->sgpr_alloc().base + 104, 0x400000);
  cu->write_sgpr(wf->sgpr_alloc().base + 105, 0);
  cu->write_sgpr(wf->sgpr_alloc().base + 8, 42);
  wf->set_vcc_raw(4);
  auto &state = wf->ensure_memory_wait_scoreboard();
  // The current store emitter consumes the base pair, unlike buffer loads
  // which also consume descriptor bounds. Include both VCC words as controls.
  for (uint8_t pending : {104, 105, 106, 107}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(unsigned(pending));
      SCOPED_TRACE(waited);
      const auto producer_words =
          cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sdata = pending, .imm = 1});
      auto producer = decoder->decode_window(producer_words, 0, error.emitter());
      ASSERT_TRUE(producer.succeeded()) << error.message();
      state.clear();
      cu->track_memory_wait(*producer.value(), *wf);
      ASSERT_EQ(state.events().size(), 1u);
      if (waited) {
        state.wait(state.events().front().counter, 0);
      }
      unsigned reports = 0;
      state.bind(0x200, &reports,
                 [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
      state.check_instruction(*consumer.value(), *wf);
      EXPECT_EQ(reports, pending < 106 && !waited ? 1u : 0u);
      ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
      ASSERT_NE(consumer.value()->data(), nullptr);
      EXPECT_EQ(consumer.value()->data_as<ScalarMemState>()->addr, 0x400000u);
    }
  }
}

TEST(MemoryWaitExecutionTest, ScalarBufferAtomicChecksItsConsumedDescriptorWords) {
  GpuMemory memory("smem_atomic_wait_memory");
  L2Cache l2("smem_atomic_wait_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "smem_atomic_wait_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, 64);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  // s_buffer_atomic_inc s4, s[8:11], 0 glc
  const auto words =
      cdna4::build_smem(cdna4::kSBufferAtomicIncSmem, {.sbase = 4, .sdata = 4, .glc = 1, .imm = 1});
  util::StringDiagnostic error;
  auto consumer = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(consumer.succeeded()) << error.message();
  auto &state = wf->ensure_memory_wait_scoreboard();
  // The base and NUM_RECORDS are consumed; descriptor word 3 is unused.
  for (uint8_t pending : {8, 9, 10, 11}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(unsigned(pending));
      SCOPED_TRACE(waited);
      const auto producer_words =
          cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sdata = pending, .imm = 1});
      auto producer = decoder->decode_window(producer_words, 0, error.emitter());
      ASSERT_TRUE(producer.succeeded()) << error.message();
      state.clear();
      cu->track_memory_wait(*producer.value(), *wf);
      ASSERT_EQ(state.events().size(), 1u);
      if (waited) {
        state.wait(state.events().front().counter, 0);
      }
      unsigned reports = 0;
      state.bind(0x200, &reports,
                 [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
      state.check_instruction(*consumer.value(), *wf);
      EXPECT_EQ(reports, pending < 11 && !waited ? 1u : 0u);
    }
  }
}

TEST(MemoryWaitFootprintTest, ScalarBufferDescriptorsRetainOnlyBackedAndConsumedWords) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned sgprs : {62u, 63u, 64u, 65u, 66u}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(sgprs);
      GpuMemory memory("smem_prefix_memory");
      L2Cache l2("smem_prefix_l2");
      ComputeUnitCore::Config config{};
      config.arch = arch;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.xcnt_diagnostics = arch == rocjitsu::IsaFamily::Cdna5 ? MemoryWaitDiagnostics::Warn
                                                                   : MemoryWaitDiagnostics::Off;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = sgprs;
      config.vgprs_per_wf = 32;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "smem_prefix_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, sgprs, 32, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32);
      ASSERT_NE(wf, nullptr);
      const auto words = arch == rocjitsu::IsaFamily::Cdna5
                             ? cdna5::build_smem(cdna5::kSBufferLoadB32Smem,
                                                 {.sbase = 31, .sdata = 8, .soffset = 124})
                         : arch == rocjitsu::IsaFamily::Rdna3
                             ? rdna3::build_smem(rdna3::kSBufferLoadB32Smem,
                                                 {.sbase = 31, .sdata = 8, .soffset = 124})
                             : cdna4::build_smem(cdna4::kSBufferLoadDwordSmem,
                                                 {.sbase = 31, .sdata = 8, .imm = 1});
      auto decoder = Decoder::create(arch);
      util::StringDiagnostic error;
      auto inst = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(inst.succeeded()) << error.message();
      auto &state = wf->ensure_memory_wait_scoreboard();
      for (uint16_t pending : {62, 63, 64, 65}) {
        SCOPED_TRACE(pending);
        state.clear();
        state.add({state.issue(WaitCounterKind::Km),
                   0x100,
                   ~uint64_t{0},
                   {RegClass::SGPR, pending, 1},
                   WaitCounterKind::Km,
                   0xf});
        unsigned reports = 0;
        state.bind(0x200, &reports,
                   [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
        state.check_instruction(*inst.value(), *wf);
        const bool consumed =
            sgprs >= 64 && pending < sgprs && (pending < 65 || arch == rocjitsu::IsaFamily::Cdna5);
        EXPECT_EQ(reports, consumed ? 1u : 0u);
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          state.clear();
          reports = 0;
          cu->track_memory_wait(*inst.value(), *wf);
          state.bind(0x200, &reports,
                     [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
          state.access({RegClass::SGPR, pending, 1}, ~uint64_t{0}, 0xf, true);
          EXPECT_EQ(reports, consumed ? 1u : 0u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DirectLdsResultsUseWholeQuadsAndValidateM0BeforeExecution) {
  GpuMemory memory("lds_direct_plan_memory");
  L2Cache l2("lds_direct_plan_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna3;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 32;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "lds_direct_plan_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 32, 32, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  const auto words = rdna3::build_ldsdir(rdna3::kLdsDirectLoadLdsdir, {.vdst = 4});
  util::StringDiagnostic error;
  auto decoded = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  auto &inst = *decoded.value();
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (unsigned type = 0; type < 8; ++type) {
    for (unsigned address : {0u, 1u}) {
      for (uint64_t exec : {uint64_t{0}, uint64_t{1}, uint64_t{0x10}}) {
        SCOPED_TRACE(type);
        SCOPED_TRACE(address);
        SCOPED_TRACE(exec);
        const bool valid = address == 0 && type != 3 && type < 6;
        wf->set_m0((type << 16) | address);
        wf->set_exec(exec);
        state.clear();
        unsigned reports = 0;
        state.bind(0x100, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        state.add({state.issue(WaitCounterKind::Load),
                   0x80,
                   4,
                   {RegClass::VGPR, 4, 1},
                   WaitCounterKind::Load,
                   0xf});
        state.check_instruction(inst, *wf);
        EXPECT_EQ(reports, valid && exec == 1 ? 1u : 0u);
        state.clear();
        cu->track_memory_wait(inst, *wf);
        const uint64_t expected = !valid || !exec ? 0 : exec == 1 ? 0xf : 0xf0;
        uint64_t recorded = 0;
        for (const auto &event : state.events()) {
          EXPECT_EQ(event.counter, WaitCounterKind::Exp);
          EXPECT_EQ(event.reg.index, 4u);
          recorded |= event.lanes;
        }
        EXPECT_EQ(recorded, expected);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DecodedProducerResultsMatchResolvedPipelineDestinations) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    std::vector<std::vector<uint32_t>> cases;
    auto add = [&](auto words) { cases.emplace_back(words.begin(), words.end()); };
    if (arch == rocjitsu::IsaFamily::Cdna5) {
      for (unsigned th : {0u, 4u}) {
        add(cdna5::build_vbuffer(
            cdna5::kBufferAtomicCmpswapB32Vbuffer,
            {.soffset = 124, .vdata = 4, .rsrc = 0, .th = static_cast<uint8_t>(th)}));
        add(cdna5::build_vbuffer(
            cdna5::kBufferAtomicCmpswapB64Vbuffer,
            {.soffset = 124, .vdata = 4, .rsrc = 0, .th = static_cast<uint8_t>(th)}));
        add(cdna5::build_vglobal(
            cdna5::kGlobalAtomicCmpswapB64Vglobal,
            {.saddr = 124, .vdst = 16, .th = static_cast<uint8_t>(th), .vsrc = 4, .vaddr = 0}));
      }
      for (auto op :
           {cdna5::kDsAddRtnU32Vds, cdna5::kDsCmpstoreRtnB64Vds, cdna5::kDsStorexchg2addrRtnB64Vds,
            cdna5::kDsConsumeVds, cdna5::kDsAppendVds, cdna5::kDsAtomicBarrierArriveRtnB64Vds}) {
        add(cdna5::build_vds(op, {.addr = 0, .data0 = 4, .data1 = 8, .vdst = 16}));
      }
      for (uint8_t dst : {16, 30}) {
        add(cdna5::build_vds(cdna5::kDsLoad2addrB64Vds, {.addr = 0, .vdst = dst}));
      }
    } else if (arch == rocjitsu::IsaFamily::Cdna4) {
      for (uint8_t lds : {0, 1}) {
        add(cdna4::build_mubuf(cdna4::kBufferLoadDwordMubuf,
                               {.lds = lds, .vdata = 16, .srsrc = 0, .soffset = 128}));
      }
      for (uint8_t glc : {0, 1}) {
        add(cdna4::build_mubuf(cdna4::kBufferAtomicCmpswapMubuf,
                               {.sc0 = glc, .vdata = 4, .srsrc = 0, .soffset = 128}));
        add(cdna4::build_mubuf(cdna4::kBufferAtomicCmpswapX2Mubuf,
                               {.sc0 = glc, .vdata = 4, .srsrc = 0, .soffset = 128}));
      }
      for (auto op : {cdna4::kDsAddRtnU32Ds, cdna4::kDsCmpstRtnB64Ds, cdna4::kDsWrxchg2RtnB64Ds,
                      cdna4::kDsConsumeDs, cdna4::kDsAppendDs}) {
        add(cdna4::build_ds(op, {.addr = 0, .data0 = 4, .data1 = 8, .vdst = 16}));
      }
      for (uint8_t dst : {16, 30}) {
        add(cdna4::build_ds(cdna4::kDsRead2B64Ds, {.addr = 0, .vdst = dst}));
      }
    } else {
      for (uint8_t glc : {0, 1}) {
        add(rdna3::build_mubuf(rdna3::kBufferAtomicCmpswapB32Mubuf,
                               {.glc = glc, .vdata = 4, .srsrc = 0, .soffset = 128}));
        add(rdna3::build_mubuf(rdna3::kBufferAtomicCmpswapB64Mubuf,
                               {.glc = glc, .vdata = 4, .srsrc = 0, .soffset = 128}));
      }
      for (auto op : {rdna3::kDsAddRtnU32Ds, rdna3::kDsCmpstoreRtnB64Ds,
                      rdna3::kDsStorexchg2addrRtnB64Ds, rdna3::kDsConsumeDs, rdna3::kDsAppendDs}) {
        add(rdna3::build_ds(op, {.addr = 0, .data0 = 4, .data1 = 8, .vdst = 16}));
      }
      for (uint8_t dst : {16, 30}) {
        add(rdna3::build_ds(rdna3::kDsLoad2addrB64Ds, {.addr = 0, .vdst = dst}));
        add(rdna3::build_ds(rdna3::kDsBvhStackRtnB32Ds,
                            {.offset0 = 2, .addr = 0, .data0 = 4, .data1 = 8, .vdst = dst}));
      }
    }
    GpuMemory memory("producer_shape_memory");
    L2Cache l2("producer_shape_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "producer_shape_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32);
    ASSERT_NE(wf, nullptr);
    auto decoder = Decoder::create(arch);
    for (const auto &words : cases) {
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      auto &inst = *decoded.value();
      SCOPED_TRACE(inst.mnemonic());
      ASSERT_TRUE(inst.is_memory_wait_producer());
      for (uint64_t exec : {0ull, 1ull, 2ull, 0xffffffffull}) {
        SCOPED_TRACE(exec);
        wf->set_exec(exec);
        auto &state = wf->ensure_memory_wait_scoreboard();
        state.clear();
        cu->track_memory_wait(inst, *wf);
        const auto planned = state.events();
        state.clear();
        ASSERT_TRUE(cu->execute_instruction(&inst, *wf).succeeded());
        ASSERT_NE(inst.data(), nullptr);
        const auto &payload = *inst.data_as<VectorMemState>();
        std::vector<MemoryWaitScoreboard::Event> expected;
        const unsigned width = payload.destination_vgpr_count();
        const unsigned second_width = payload.ds2_active ? payload.ds2_destination_vgpr_count() : 0;
        if (payload.is_load && !payload.lds_dst &&
            cu->owns_vgpr_range(*wf, payload.dst_reg_base, width) &&
            (!payload.ds2_active ||
             cu->owns_vgpr_range(*wf, payload.ds2_dst_reg_base, second_width))) {
          auto append = [&](unsigned base, unsigned width) {
            expected.push_back(
                {0,
                 0,
                 payload.exec_mask,
                 {RegClass::VGPR, static_cast<uint16_t>(base - wf->vgpr_alloc().base),
                  static_cast<uint8_t>(width)},
                 WaitCounterKind::Ds,
                 0xf});
          };
          append(payload.dst_reg_base, width);
          if (payload.ds2_active) {
            append(payload.ds2_dst_reg_base, second_width);
          }
        }
        for (unsigned reg = 0; reg < 32; ++reg) {
          for (uint64_t lane : {1ull, 2ull, 0x80000000ull}) {
            for (unsigned byte = 0; byte < 4; ++byte) {
              state.clear();
              unsigned reports = 0;
              state.bind(0x200, &reports, [](void *p, const auto &hazard) {
                if (hazard.write) {
                  ++*static_cast<unsigned *>(p);
                }
              });
              state.add({state.issue(WaitCounterKind::Ds),
                         0x80,
                         lane,
                         {RegClass::VGPR, static_cast<uint16_t>(reg), 1},
                         WaitCounterKind::Ds,
                         static_cast<uint8_t>(1u << byte)});
              state.check_instruction(inst, *wf);
              const auto overlaps = [&](const auto &event) {
                return event.reg.cls == RegClass::VGPR && reg >= event.reg.index &&
                       reg < unsigned(event.reg.index + event.reg.width) && (lane & event.lanes) &&
                       (event.bytes & (1u << byte));
              };
              const bool written = std::ranges::any_of(expected, overlaps);
              EXPECT_EQ(std::ranges::any_of(planned, overlaps), written)
                  << "planned v" << reg << " lane=" << lane << " byte=" << byte;
              EXPECT_EQ(reports != 0, written)
                  << "v" << reg << " lane=" << lane << " byte=" << byte;
            }
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DualDsStoresSnapshotActiveLanesAndAliasedSources) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("dual_store_memory");
    L2Cache l2("dual_store_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "dual_store_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32);
    ASSERT_NE(wf, nullptr);
    const auto value = [](unsigned reg, unsigned lane) { return reg * 0x10000u + lane * 32u; };
    for (unsigned reg = 0; reg < 4; ++reg) {
      for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
        cu->write_vgpr(wf->vgpr_alloc().base + reg, lane, value(reg, lane));
      }
    }
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto observer = std::make_unique<MemoryWaitFootprintObserver>();
    auto *observed = observer.get();
    group->add(std::move(observer));
    cu->set_plugin_group(group);
    group->onInit();
    auto decoder = Decoder::create(arch);
    for (unsigned width : {1u, 2u}) {
      for (bool stride64 : {false, true}) {
        for (uint64_t exec : {0ull, 0x80000005ull, ~0ull}) {
          SCOPED_TRACE(width);
          SCOPED_TRACE(stride64);
          SCOPED_TRACE(exec);
          wf->set_exec(exec);
          const uint16_t opcode = (width == 1 ? 14 : 78) + stride64;
          // Address and first data operand deliberately alias.
          const auto words =
              arch == rocjitsu::IsaFamily::Cdna5
                  ? cdna5::build_vds(
                        opcode, {.offset0 = 1, .offset1 = 3, .addr = 0, .data0 = 0, .data1 = 2})
              : arch == rocjitsu::IsaFamily::Cdna4
                  ? cdna4::build_ds(opcode,
                                    {.offset0 = 1, .offset1 = 3, .addr = 0, .data0 = 0, .data1 = 2})
                  : rdna3::build_ds(
                        opcode, {.offset0 = 1, .offset1 = 3, .addr = 0, .data0 = 0, .data1 = 2});
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          observed->callbacks = 0;
          observed->accesses = {};
          ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
          const auto *data = decoded.value()->data_as<VectorMemState>();
          ASSERT_NE(data, nullptr);
          ASSERT_TRUE(data->ds2_active);
          EXPECT_EQ(observed->callbacks, exec ? 1 + 2 * width : 0);
          const unsigned step = width * 4 * (stride64 ? 64 : 1);
          const auto active = exec & (wf->wf_size() == 64 ? ~0ull : 0xffffffffull);
          for (unsigned reg : {0u, 2u}) {
            EXPECT_EQ(observed->accesses[reg].read[0], active);
          }
          for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
            const bool enabled = active & (1ull << lane);
            if (enabled) {
              EXPECT_EQ(data->per_lane_addr[lane], value(0, lane) + step + wf->lds_base());
              EXPECT_EQ(data->ds2_per_lane_addr[lane], value(0, lane) + step * 3 + wf->lds_base());
            }
            for (unsigned word = 0; word < width; ++word) {
              uint32_t first, second;
              std::memcpy(&first, data->store_data.data() + (lane * width + word) * 4, 4);
              std::memcpy(&second, data->ds2_store_data.data() + (lane * width + word) * 4, 4);
              EXPECT_EQ(first, enabled ? value(word, lane) : 0u);
              EXPECT_EQ(second, enabled ? value(2 + word, lane) : 0u);
            }
          }
        }
      }
    }
    group->onShutdown();
  }
}

TEST(MemoryWaitExecutionTest, DualDsExchangeExecutesBothDecodedResultsAcrossArchitectures) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("dual_ds_memory");
    L2Cache l2("dual_ds_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "dual_ds_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 106, 32, arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    wf->set_lds_base(cu->allocate_lds(4096));
    wf->set_lds_size(4096);
    auto decoder = Decoder::create(arch);
    for (unsigned width : {1u, 2u}) {
      for (bool stride64 : {false, true}) {
        SCOPED_TRACE(width);
        SCOPED_TRACE(stride64);
        const uint16_t opcode = (width == 1 ? 46 : 110) + stride64;
        const auto words =
            arch == rocjitsu::IsaFamily::Cdna5
                ? cdna5::build_vds(
                      opcode,
                      {.offset0 = 1, .offset1 = 3, .addr = 0, .data0 = 4, .data1 = 8, .vdst = 16})
            : arch == rocjitsu::IsaFamily::Cdna4
                ? cdna4::build_ds(
                      opcode,
                      {.offset0 = 1, .offset1 = 3, .addr = 0, .data0 = 4, .data1 = 8, .vdst = 16})
                : rdna3::build_ds(
                      opcode,
                      {.offset0 = 1, .offset1 = 3, .addr = 0, .data0 = 4, .data1 = 8, .vdst = 16});
        const unsigned step = width * 4 * (stride64 ? 64 : 1);
        const auto first_address = wf->lds_base() + 32 + step;
        const auto second_address = wf->lds_base() + 32 + step * 3;
        const auto vb = wf->vgpr_alloc().base;
        cu->write_vgpr(vb, 0, 32);
        for (unsigned word = 0; word < width; ++word) {
          cu->write_vgpr(vb + 4 + word, 0, 0x11111111u + word);
          cu->write_vgpr(vb + 8 + word, 0, 0x22222222u + word);
          cu->lds().write32(first_address + word * 4, 0x33333333u + word);
          cu->lds().write32(second_address + word * 4, 0x44444444u + word);
        }
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
        auto *data = decoded.value()->data_as<VectorMemState>();
        ASSERT_NE(data, nullptr);
        ASSERT_TRUE(data->ds2_active);
        EXPECT_EQ(data->per_lane_addr[0], first_address);
        EXPECT_EQ(data->ds2_per_lane_addr[0], second_address);
        LocalMemPipeline pipeline;
        pipeline.issue(decoded.value().release(), *wf);
        for (unsigned word = 0; word < width; ++word) {
          EXPECT_EQ(cu->lds().read32(first_address + word * 4), 0x11111111u + word);
          EXPECT_EQ(cu->lds().read32(second_address + word * 4), 0x22222222u + word);
          EXPECT_EQ(cu->read_vgpr(vb + 16 + word, 0), 0x33333333u + word);
          EXPECT_EQ(cu->read_vgpr(vb + 16 + width + word, 0), 0x44444444u + word);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest,
     BufferResourceAliasesAndEncodedAddressInputsArePlannedBeforeExecution) {
  class Observer final : public ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("buffer_alias_observer") {}
    unsigned reads = 0;
    void onAmdgpuReadScalarRegister(const Wavefront *, RegisterRef) override { ++reads; }
    void onAmdgpuReadVgprLanes(const Wavefront *, uint32_t, uint64_t, uint8_t) override { ++reads; }
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned sgprs : {16u, 106u}) {
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(sgprs);
      GpuMemory memory("buffer_alias_memory");
      L2Cache l2("buffer_alias_l2");
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = sgprs;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "buffer_alias_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, sgprs, 32);
      ASSERT_NE(wf, nullptr);
      // s[104:107] uses VCC_LO for the byte count and VCC_HI for FORMAT.
      wf->set_vcc_raw((uint64_t{20u << 12} << 32) | 64u);
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      auto observer = std::make_unique<Observer>();
      auto *observed = observer.get();
      group->add(std::move(observer));
      cu->set_plugin_group(group);
      group->onInit();
      auto decoder = Decoder::create(arch);
      std::vector<uint32_t> words;
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        append_instruction(
            words,
            cdna5::build_vbuffer(cdna5::kBufferLoadB32Vbuffer,
                                 {.soffset = 4, .vdata = 8, .rsrc = 104, .offen = 1, .vaddr = 0}));
      } else {
        append_instruction(
            words,
            rdna3::build_mubuf(rdna3::kBufferLoadB32Mubuf,
                               {.vaddr = 0, .vdata = 8, .srsrc = 26, .offen = 1, .soffset = 4}));
      }
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      for (uint64_t exec : {0ull, 1ull}) {
        for (RegisterRef pending :
             {RegisterRef{RegClass::VGPR, 8, 1}, RegisterRef{RegClass::VGPR, 0, 1},
              RegisterRef{RegClass::SGPR, 4, 1}, RegisterRef{RegClass::SGPR, 104, 1},
              RegisterRef{RegClass::VCC, 1, 1}}) {
          SCOPED_TRACE(exec);
          SCOPED_TRACE(static_cast<unsigned>(pending.cls));
          SCOPED_TRACE(pending.index);
          wf->set_exec(exec);
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          state.add({state.issue(WaitCounterKind::Ds), 0x80, 1, pending, WaitCounterKind::Ds, 0xf});
          const auto reads_before = observed->reads;
          state.check_instruction(*decoded.value(), *wf);
          // Neither the vector address nor the scalar offset is read without a backed descriptor.
          // A load still writes its destination on the active lanes.
          const bool reads_address = sgprs == 106;
          const bool expected = pending.cls == RegClass::VGPR
                                    ? exec && (pending.index == 8 || reads_address)
                                    : sgprs == 106;
          EXPECT_EQ(reports != 0, expected);
          EXPECT_EQ(observed->reads, reads_before);
        }
      }
      group->onShutdown();
    }
  }
}

TEST(XcntExecutionTest, BufferResourceCrossingVccProtectsBothAliasWords) {
  GpuMemory memory("xcnt_resource_memory");
  L2Cache l2("xcnt_resource_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "xcnt_resource_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 106, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  wf->set_mode_raw(wf->mode_raw() | (1u << 25));
  auto decoder = Decoder::create(config.arch);
  for (bool scalar : {false, true}) {
    SCOPED_TRACE(scalar);
    util::StringDiagnostic error;
    auto decoded =
        scalar
            ? decoder->decode_window(cdna5::build_smem(cdna5::kSBufferLoadB32Smem,
                                                       {.sbase = 52, .sdata = 8, .soffset = 124}),
                                     0, error.emitter())
            : decoder->decode_window(
                  cdna5::build_vbuffer(
                      cdna5::kBufferLoadB32Vbuffer,
                      {.soffset = 128, .vdata = 8, .rsrc = 104, .offen = 1, .vaddr = 0}),
                  0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    for (unsigned wait = 0; wait < 3; ++wait) {
      for (uint16_t half : {0, 1}) {
        SCOPED_TRACE(wait);
        SCOPED_TRACE(half);
        auto &state = wf->ensure_memory_wait_scoreboard();
        state.clear();
        cu->track_memory_wait(*decoded.value(), *wf);
        unsigned reports = 0;
        state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
        if (wait) {
          state.wait(wait == 1 ? WaitCounterKind::X
                     : scalar  ? WaitCounterKind::Km
                               : WaitCounterKind::Load,
                     0);
        }
        state.access({RegClass::VCC, half, 1}, ~uint64_t{0}, 0xf, true);
        EXPECT_EQ(reports, wait ? 0u : 1u);
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, DsLanePermutationsUseConsumedSourceLanes) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    const auto prepare = [](Wavefront &wf) {
      for (unsigned lane = 0; lane < wf.wf_size(); ++lane) {
        RegisterAccess(wf).write_vgpr(wf.vgpr_alloc().base, lane, 4 * ((lane * 3 + 17) % 64));
        RegisterAccess(wf).write_vgpr(wf.vgpr_alloc().base + 4, lane, 0x1000 + lane);
      }
    };
    std::vector<std::vector<uint32_t>> cases;
    for (unsigned operation = 0; operation < 4; ++operation) {
      if (operation == 3 && arch != rocjitsu::IsaFamily::Cdna5) {
        continue;
      }
      for (unsigned offset : {0u, 4u, 0x801bu, 0x401fu}) {
        for (unsigned destination : {0u, 8u}) {
          auto add = [&](const auto &words) { cases.emplace_back(words.begin(), words.end()); };
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            const uint16_t ops[] = {cdna5::kDsPermuteB32Vds, cdna5::kDsBpermuteB32Vds,
                                    cdna5::kDsSwizzleB32Vds, cdna5::kDsBpermuteFiB32Vds};
            add(cdna5::build_vds(ops[operation], {.offset0 = static_cast<uint8_t>(offset),
                                                  .offset1 = static_cast<uint8_t>(offset >> 8),
                                                  .addr = 0,
                                                  .data0 = 4,
                                                  .vdst = static_cast<uint8_t>(destination)}));
          } else if (arch == rocjitsu::IsaFamily::Rdna3) {
            const uint16_t ops[] = {rdna3::kDsPermuteB32Ds, rdna3::kDsBpermuteB32Ds,
                                    rdna3::kDsSwizzleB32Ds};
            add(rdna3::build_ds(ops[operation], {.offset0 = static_cast<uint8_t>(offset),
                                                 .offset1 = static_cast<uint8_t>(offset >> 8),
                                                 .addr = 0,
                                                 .data0 = 4,
                                                 .vdst = static_cast<uint8_t>(destination)}));
          } else {
            const uint16_t ops[] = {cdna4::kDsPermuteB32Ds, cdna4::kDsBpermuteB32Ds,
                                    cdna4::kDsSwizzleB32Ds};
            add(cdna4::build_ds(ops[operation], {.offset0 = static_cast<uint8_t>(offset),
                                                 .offset1 = static_cast<uint8_t>(offset >> 8),
                                                 .addr = 0,
                                                 .data0 = 4,
                                                 .vdst = static_cast<uint8_t>(destination)}));
          }
        }
      }
    }
    check_vector_footprints(arch, arch == rocjitsu::IsaFamily::Cdna5 ? 32 : 64, 16, cases, 0, 0,
                            prepare);
    if (arch == rocjitsu::IsaFamily::Rdna3) {
      check_vector_footprints(arch, 32, 16, cases, 0, 0, prepare);
    }
  }
}

TEST(MemoryWaitFootprintTest, RdnaExtendedSwizzlesMatchObservedSourceFootprints) {
  for (bool rdna3 : {false, true}) {
    std::vector<std::vector<uint32_t>> cases;
    for (uint16_t offset : {0xc020, 0xc420, 0xc02f, 0xe000, 0xe00f}) {
      const auto words =
          rdna3 ? rdna3::build_ds(rdna3::kDsSwizzleB32Ds, {.offset0 = uint8_t(offset),
                                                           .offset1 = uint8_t(offset >> 8),
                                                           .addr = 0,
                                                           .vdst = 1})
                : rdna4::build_vds(rdna4::kDsSwizzleB32Vds, {.offset0 = uint8_t(offset),
                                                             .offset1 = uint8_t(offset >> 8),
                                                             .addr = 0,
                                                             .vdst = 1});
      cases.emplace_back(words.begin(), words.end());
    }
    for (unsigned lanes : {32U, 64U}) {
      check_vector_footprints(rdna3 ? rocjitsu::IsaFamily::Rdna3 : rocjitsu::IsaFamily::Rdna4,
                              lanes, 4, cases);
    }
  }
}

TEST(MemoryWaitFootprintTest, BasicSwizzleModesMatchPublishedLaneExamples) {
  for (unsigned lane = 0; lane < 64; ++lane) {
    EXPECT_EQ(ds_swizzle_lane(lane, 0x801b), (lane & ~3u) + 3 - (lane & 3u));
    EXPECT_EQ(ds_swizzle_lane(lane, 0x401f), lane ^ 16u);
    EXPECT_EQ(ds_swizzle_lane(lane, 7u << 5), (lane & ~31u) + 7);
  }
}

TEST(MemoryWaitFootprintTest, RestrictedScalarSelectorsAndZeroAliasesKeepDependencies) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3}) {
    GpuMemory memory("selector_wait_memory");
    L2Cache l2("selector_wait_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "selector_wait_cu", config, &memory, &l2));
    const unsigned wave_size = arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32;
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, wave_size);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    auto decoder = Decoder::create(arch);
    for (unsigned selector : {106u, 107u, 251u, 252u, 253u}) {
      for (bool vector : {false, true}) {
        // GFX11 removed these computed source selectors.
        if (arch == rocjitsu::IsaFamily::Rdna3 && (selector == 251 || selector == 252)) {
          continue;
        }
        SCOPED_TRACE(selector);
        SCOPED_TRACE(vector);
        std::vector<uint32_t> words;
        if (vector) {
          if (arch == rocjitsu::IsaFamily::Cdna4) {
            append_instruction(
                words, cdna4::build_vop3(cdna4::kVMovB32Vop3,
                                         {.vdst = 4, .src0 = static_cast<uint16_t>(selector)}));
          } else {
            append_instruction(
                words, rdna3::build_vop3(rdna3::kVMovB32Vop3,
                                         {.vdst = 4, .src0 = static_cast<uint16_t>(selector)}));
          }
        } else if (arch == rocjitsu::IsaFamily::Cdna4) {
          append_instruction(
              words, cdna4::build_sop1(cdna4::kSMovB32Sop1,
                                       {.ssrc0 = static_cast<uint8_t>(selector), .sdst = 4}));
        } else {
          append_instruction(
              words, rdna3::build_sop1(rdna3::kSMovB32Sop1,
                                       {.ssrc0 = static_cast<uint8_t>(selector), .sdst = 4}));
        }
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        SCOPED_TRACE(decoded.value()->mnemonic());
        SCOPED_TRACE(selector);
        for (auto kind : {RegClass::VCC, RegClass::EXEC, RegClass::SCC}) {
          for (uint16_t word : {0, 1}) {
            for (bool waited : {false, true}) {
              if (kind == RegClass::SCC && word) {
                continue;
              }
              auto &state = wf->ensure_memory_wait_scoreboard();
              state.clear();
              unsigned reports = 0;
              state.bind(0x200, &reports,
                         [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
              state.add({state.issue(WaitCounterKind::Ds, true),
                         0x100,
                         ~0ull,
                         {kind, word, 1},
                         WaitCounterKind::Ds,
                         0xf});
              if (waited) {
                state.wait(WaitCounterKind::Ds, 0);
              }
              state.check_instruction(*decoded.value(), *wf);
              bool consumes = selector == 106   ? kind == RegClass::VCC && word == 0
                              : selector == 107 ? kind == RegClass::VCC && word == 1
                              : selector == 251 ? kind == RegClass::VCC && word < wave_size / 32
                              : selector == 252 ? kind == RegClass::EXEC && word < wave_size / 32
                                                : kind == RegClass::SCC;
              consumes |= vector && kind == RegClass::EXEC && word < wave_size / 32;
              EXPECT_EQ(reports != 0, consumes && !waited)
                  << static_cast<unsigned>(kind) << ":" << word;
            }
          }
        }
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, BarrierIdSelectorsReadPendingMessageResultsInM0) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    GpuMemory memory("barrier_selector_memory");
    L2Cache l2("barrier_selector_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 104;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "barrier_selector_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
    ASSERT_NE(wf, nullptr);
    auto decoder = Decoder::create(arch);
    auto encode = [&](uint16_t opcode, uint8_t source, uint8_t destination) {
      return arch == rocjitsu::IsaFamily::Cdna5
                 ? cdna5::build_sop1(opcode, {.ssrc0 = source, .sdst = destination})
                 : rdna4::build_sop1(opcode, {.ssrc0 = source, .sdst = destination});
    };
    util::StringDiagnostic error;
    const auto producer_words = encode(cdna5::kSSendmsgRtnB32Sop1, 128, 125);
    auto producer = decoder->decode_window(producer_words, 0, error.emitter());
    ASSERT_TRUE(producer.succeeded()) << error.message();
    for (uint16_t opcode : {cdna5::kSBarrierSignalSop1, cdna5::kSBarrierSignalIsfirstSop1,
                            cdna5::kSGetBarrierStateSop1, cdna5::kSBarrierInitSop1,
                            cdna5::kSBarrierJoinSop1, cdna5::kSWakeupBarrierSop1}) {
      // RDNA4 implements the two signal forms; the other named-barrier
      // instructions belong to CDNA5.
      if (arch == rocjitsu::IsaFamily::Rdna4 && opcode > rdna4::kSBarrierSignalIsfirstSop1) {
        continue;
      }
      for (uint8_t source : {125, 128, 193}) {
        const auto words = encode(opcode, source, 4);
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        for (bool waited : {false, true}) {
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          cu->track_memory_wait(*producer.value(), *wf);
          ASSERT_EQ(state.events().size(), 1u);
          ASSERT_EQ(state.events()[0].reg.cls, RegClass::M0);
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          if (waited) {
            state.wait(WaitCounterKind::Km, 0);
          }
          state.check_instruction(*decoded.value(), *wf);
          // INIT always reads the member count from M0, even for a constant ID.
          const bool reads_m0 = source == 125 || opcode == cdna5::kSBarrierInitSop1;
          EXPECT_EQ(reports != 0, reads_m0 && !waited)
              << decoded.value()->mnemonic() << " source=" << unsigned(source);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, BarrierM0ReadChecksMessageReturnBeforeExecution) {
  for (bool waited : {false, true}) {
    std::vector<uint32_t> code;
    append_instruction(code,
                       cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1, {.ssrc0 = 128, .sdst = 125}));
    if (waited) {
      append_instruction(code, cdna5::build_sopp(cdna5::kSWaitKmcntSopp, {.simm16 = 0}));
    }
    append_instruction(code, cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 125}));
    append_instruction(code, S_ENDPGM_GFX12);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 32, 32);
    step_until_halted(*sim.engine, *sim.cu());
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), waited ? 0u : 1u);
  }
}

TEST(MemoryWaitFootprintTest, PermutationControlsShareExecutionSelectorValues) {
  GpuMemory memory("lane_control_memory");
  L2Cache l2("lane_control_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna3;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "lane_control_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec_raw(1ull << 32);
  wf->set_vcc_raw(1ull << 32);
  // GFX11 selects the low word for a 32-bit permutation control.
  wf->set_apertures(0x700000003ull, 0x800000004ull, 0x900000005ull, 0xa00000006ull,
                    /*override_launch=*/true);
  wf->set_exec(1);
  for (unsigned lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(wf->vgpr_alloc().base + 8, lane, lane);
  }
  auto decoder = Decoder::create(config.arch);
  for (const auto &[selector, expected] :
       {std::pair{131u, 3u}, {193u, 15u}, {235u, 3u}, {236u, 4u}, {237u, 5u}, {238u, 6u}}) {
    const auto words =
        rdna3::build_vop3(rdna3::kVPermlane16B32Vop3, {.vdst = 4,
                                                       .op_sel = 1,
                                                       .src0 = 264,
                                                       .src1 = static_cast<uint16_t>(selector),
                                                       .src2 = 128});
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message() << " selector=" << selector;
    ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
    EXPECT_EQ(RegisterAccess(*wf).read_vgpr(wf->vgpr_alloc().base + 4, 0), expected);
    for (unsigned lane = 0; lane < 32; ++lane) {
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.clear();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      state.add({state.issue(WaitCounterKind::Load),
                 0x100,
                 1ull << lane,
                 {RegClass::VGPR, 8, 1},
                 WaitCounterKind::Load,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(reports != 0, lane == expected) << "selector=" << selector << " lane=" << lane;
    }
  }
}

TEST(MemoryWaitFootprintTest, WordwiseMemorySourcesKeepTheBackedPrefix) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Cdna5}) {
    GpuMemory memory("wordwise_memory");
    L2Cache l2("wordwise_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "wordwise_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
    ASSERT_NE(wf, nullptr);
    ASSERT_EQ(cu->vgpr_allocation_block_size(), 32u);
    cu->write_vgpr(wf->vgpr_alloc().base + 31, 0, 0x12345678);
    auto decoder = Decoder::create(arch);
    for (bool second : {false, true}) {
      const auto words =
          arch == rocjitsu::IsaFamily::Rdna3
              ? rdna3::build_ds(78, {.offset1 = 1,
                                     .addr = 0,
                                     .data0 = static_cast<uint8_t>(second ? 8 : 31),
                                     .data1 = static_cast<uint8_t>(second ? 31 : 8)})
              : cdna5::build_vds(78, {.offset1 = 1,
                                      .addr = 0,
                                      .data0 = static_cast<uint8_t>(second ? 8 : 31),
                                      .data1 = static_cast<uint8_t>(second ? 31 : 8)});
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      wf->set_exec(1);
      ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
      const auto *data = decoded.value()->data_as<VectorMemState>();
      ASSERT_NE(data, nullptr);
      const auto &bytes = second ? data->ds2_store_data : data->store_data;
      uint64_t value = 0;
      std::memcpy(&value, bytes.data(), 8);
      EXPECT_EQ(value, 0x12345678ull);
      for (uint64_t exec : {0ull, 1ull, 2ull}) {
        for (bool waited : {false, true}) {
          wf->set_exec(exec);
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          state.add({state.issue(WaitCounterKind::Load),
                     0x100,
                     1,
                     {RegClass::VGPR, 31, 1},
                     WaitCounterKind::Load,
                     0xf});
          if (waited) {
            state.wait(WaitCounterKind::Load, 0);
          }
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(reports != 0, bool(exec & 1) && !waited);
        }
      }
    }
  }
}

auto matrix_hazard_checker(Wavefront &wf) {
  return [&wf](const Instruction &ins, uint16_t index, uint64_t mask = ~uint64_t{0}) {
    auto &state = wf.ensure_memory_wait_scoreboard();
    state.clear();
    bool seen = false;
    state.bind(0x200, &seen, [](void *p, const auto &) { *static_cast<bool *>(p) = true; });
    state.add({state.issue(WaitCounterKind::Load),
               0x100,
               mask,
               {RegClass::VGPR, index, 1},
               WaitCounterKind::Load,
               0xf});
    state.check_instruction(ins, wf);
    return seen;
  };
}

TEST_F(MemoryWaitOrderingTest, Cdna5WideConversionBindsScaleButReadsEncodedData) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 16));
  wf->set_exec_raw(1);
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  // v_cvt_scale_pk8_f16_fp4 v[8:11], v40, v2. Only the scale follows
  // its binding. The encoded data is out of range, so execution reads v0.
  auto consumer = decoder->decode_window(std::array{0xd69f0008u, 0x02020528u});
  auto other = decoder->decode_window(cdna5::build_vop3(
      cdna5::kVCvtScalePk8F16Fp4Vop3, {.vdst = 8, .src0 = 256 + 4, .src1 = 256 + 5}));
  ASSERT_TRUE(consumer.succeeded());
  ASSERT_TRUE(other.succeeded());
  auto &ins = *consumer.value();
  ScopedOperandDelegate data(*const_cast<Operand *>(ins.src_operand(0)),
                             const_cast<Operand *>(other.value()->src_operand(0)));
  ScopedOperandDelegate scale(*const_cast<Operand *>(ins.src_operand(1)),
                              const_cast<Operand *>(other.value()->src_operand(1)));
  const auto hazard = matrix_hazard_checker(*wf);
  EXPECT_TRUE(hazard(ins, 0));
  EXPECT_FALSE(hazard(ins, 4));
  EXPECT_FALSE(hazard(ins, 2));
  EXPECT_TRUE(hazard(ins, 5));
  wf->ensure_memory_wait_scoreboard().clear();
  const auto base = wf->vgpr_alloc().base;
  cu->write_vgpr(base, 0, 0x22222222u);
  cu->write_vgpr(base + 5, 0, 0x7f7f7f7fu);
  ASSERT_TRUE(cu->execute_instruction(&ins, *wf).succeeded());
  EXPECT_EQ(cu->read_vgpr(base + 8, 0), 0x3c003c00u);
}

TEST_F(MemoryWaitOrderingTest, Cdna5WideConversionOverlapUsesEncodedData) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 16));
  wf->set_exec_raw(1);
  auto decoder = Decoder::create(IsaFamily::Cdna5);
  const auto decode = [&](uint8_t dst, uint16_t src) {
    return decoder->decode_window(cdna5::build_vop3(cdna5::kVCvtScalePk8F16Fp4Vop3,
                                                    {.vdst = dst, .src0 = src, .src1 = 256 + 6}));
  };
  auto other = decode(12, 256 + 8);
  ASSERT_TRUE(other.succeeded());
  for (uint8_t dst : {8, 0}) {
    // The data actually reads v0. Only the second destination overlaps.
    auto consumer = decode(dst, 256 + 40);
    ASSERT_TRUE(consumer.succeeded());
    ScopedOperandDelegate data(*const_cast<Operand *>(consumer.value()->src_operand(0)),
                               const_cast<Operand *>(other.value()->src_operand(0)));
    const auto count = cu->isa_diagnostic_count();
    ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
    EXPECT_EQ(cu->isa_diagnostic_count() - count, dst == 0 ? 1u : 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5BoundMatrixFactorKeepsRejectedFormatOrdering) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  wf->set_exec(UINT32_MAX);
  auto decoder = Decoder::create(cu->arch());
  const auto hazard = matrix_hazard_checker(*wf);
  const auto decode = [&](uint16_t factor, uint8_t a, uint8_t b) {
    return decoder->decode_window(
        cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, {.vdst = 40,
                                                                  .opsel = a,
                                                                  .opsel_hi_2 = uint8_t(b >> 2),
                                                                  .src0 = factor,
                                                                  .src1 = 272,
                                                                  .src2 = 288,
                                                                  .opsel_hi = uint8_t(b & 3)}));
  };
  auto replacement = decode(304, 0, 0);
  ASSERT_TRUE(replacement.succeeded());
  for (const auto &[a, b] : {std::pair{0, 0}, std::pair{5, 0}, std::pair{0, 5}}) {
    auto consumer = decode(256, uint8_t(a), uint8_t(b));
    ASSERT_TRUE(consumer.succeeded());
    const auto &ins = *consumer.value();
    ScopedOperandDelegate factor(*const_cast<Operand *>(ins.src_operand(0)),
                                 const_cast<Operand *>(replacement.value()->src_operand(0)));
    // Reserved formats reject before reading the encoded factor at v0.
    EXPECT_EQ(hazard(ins, 0), a == 0 && b == 0);
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5BoundMatrixRechecksInlineAccumulator) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  wf->set_exec(UINT32_MAX);
  auto decoder = Decoder::create(cu->arch());
  const auto decode = [&](uint16_t factor, uint16_t accumulator) {
    return decoder->decode_window(
        cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                           {.vdst = 40, .src0 = factor, .src1 = 272, .src2 = accumulator}));
  };
  auto consumer = decode(256, 128);
  auto replacement = decode(304, 288);
  ASSERT_TRUE(consumer.succeeded());
  ASSERT_TRUE(replacement.succeeded());
  auto &ins = *consumer.value();
  const auto hazard = matrix_hazard_checker(*wf);
  ScopedOperandDelegate factor(*const_cast<Operand *>(ins.src_operand(0)),
                               const_cast<Operand *>(replacement.value()->src_operand(0)));
  EXPECT_TRUE(hazard(ins, 0));
  {
    ScopedOperandDelegate c(*const_cast<Operand *>(ins.src_operand(2)),
                            const_cast<Operand *>(replacement.value()->src_operand(2)));
    EXPECT_FALSE(hazard(ins, 0));
    ASSERT_TRUE(cu->execute_instruction(&ins, *wf).failed());
    EXPECT_EQ(wf->instruction_execution_error(),
              InstructionExecutionError::InvalidInstructionEncoding);
  }
  EXPECT_TRUE(hazard(ins, 0));
}

TEST_F(MemoryWaitOrderingTest, Gfx1251BoundMatrixRechecksWaveState) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  auto decoder = Decoder::create(default_isa_target_registry(), "gfx1251");
  ASSERT_NE(decoder, nullptr);
  const auto words =
      cdna5::build_vop3p(cdna5::kVWmmaF6416x16x4F64Vop3p,
                         {.vdst = 32, .src0 = 256, .src1 = 260, .src2 = 264, .opsel_hi = 3});
  auto ins = decoder->decode_window(words);
  ASSERT_TRUE(ins.succeeded());
  auto &matrix = *ins.value();
  ScopedOperandDelegate bind(*const_cast<Operand *>(matrix.src_operand(0)),
                             const_cast<Operand *>(matrix.src_operand(1)));
  const auto hazard = matrix_hazard_checker(*wf);
  // Only a full wave reads the encoded factor. A partial wave rejects
  // before register access and retains the original delegated check.
  wf->set_exec(UINT32_MAX);
  EXPECT_TRUE(hazard(matrix, 0));
  wf->set_exec(1);
  EXPECT_FALSE(hazard(matrix, 0));
  wf->set_exec(UINT32_MAX);
  EXPECT_TRUE(hazard(matrix, 0));
}

TEST_F(MemoryWaitOrderingTest, Cdna5ScaledMatrixKeepsBroadcastLaneOutsideSelectedHalf) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 320));
  wf->set_exec(UINT32_MAX);
  wf->set_vgpr_msb_mode(0x55);
  const auto hazard = matrix_hazard_checker(*wf);
  const auto scales =
      cdna5::build_vop3p(0x35, {.opsel = 1, .src0 = 296, .src1 = 298, .src2 = 256, .opsel_hi = 1});
  const auto matrix = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                                         {.vdst = 48, .src0 = 256, .src1 = 272, .src2 = 288});
  const std::array words{scales[0], scales[1], matrix[0], matrix[1]};
  auto decoded = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  auto other = Decoder::create(cu->arch())->decode_window(words);
  ASSERT_TRUE(other.succeeded());
  auto &inst = *decoded.value();
  for (int source : {3, 4}) {
    BroadcastInput input;
    ScopedOperandDelegate scale(*const_cast<Operand *>(inst.src_operand(source)), &input);
    const int partner = source == 3 ? 4 : 3;
    ScopedOperandDelegate native(*const_cast<Operand *>(inst.src_operand(partner)),
                                 const_cast<Operand *>(other.value()->src_operand(partner)));
    EXPECT_TRUE(hazard(inst, 1, 1));
    // The other scale still uses its selected upper half.
    EXPECT_FALSE(hazard(inst, source == 3 ? 42 : 40, 1));
    EXPECT_EQ(input.reads, 0u);
    ASSERT_TRUE(cu->execute_instruction(&inst, *wf).succeeded());
    EXPECT_EQ(input.reads, 16u);
  }
  // A custom decoder does not promise to use the native lane mapping.
  const auto backend = cdna5::execution_backend();
  IsaDecoder<cdna5::Isa> custom(&backend);
  auto unknown = custom.decode_window(words);
  ASSERT_TRUE(unknown.succeeded());
  EXPECT_TRUE(hazard(*unknown.value(), 40, 1));
  EXPECT_FALSE(hazard(inst, 40, 1));
  wf->set_exec(1);
  EXPECT_TRUE(hazard(*unknown.value(), 40, 1u << 16));
  EXPECT_TRUE(hazard(*unknown.value(), 256, 1u << 16));
}

TEST_F(MemoryWaitOrderingTest, Cdna5BoundMatrixFactorsAndScalesReadDifferentBanks) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 320));
  wf->set_exec(UINT32_MAX);
  wf->set_vgpr_msb_mode(0x55);
  auto decoder = Decoder::create(cu->arch());
  const auto hazard = matrix_hazard_checker(*wf);
  const auto decode = [&](uint16_t a, uint16_t scale) {
    auto low = cdna5::build_vop3p(0x35, {.src0 = scale, .src1 = 298, .src2 = 256});
    auto high = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                                   {.vdst = 48, .opsel = 4, .src0 = a, .src1 = 272, .src2 = 288});
    return decoder->decode_window(std::array{low[0], low[1], high[0], high[1]});
  };
  auto consumer = decode(256, 296);
  auto replacement = decode(296, 300);
  ASSERT_TRUE(consumer.succeeded());
  ASSERT_TRUE(replacement.succeeded());
  const auto &ins = *consumer.value();
  ScopedOperandDelegate factor(*const_cast<Operand *>(ins.src_operand(0)),
                               const_cast<Operand *>(replacement.value()->src_operand(0)));
  ScopedOperandDelegate scale(*const_cast<Operand *>(ins.src_operand(3)),
                              const_cast<Operand *>(replacement.value()->src_operand(3)));
  EXPECT_TRUE(hazard(ins, 256)); // Encoded factor in bank 1.
  EXPECT_FALSE(hazard(ins, 296));
  EXPECT_FALSE(hazard(ins, 40));
  EXPECT_TRUE(hazard(ins, 44)); // Bound scale in bank 0.
  BroadcastInput input;
  ScopedOperandDelegate broadcast(*const_cast<Operand *>(ins.src_operand(3)), &input);
  EXPECT_TRUE(hazard(ins, 1, 1));
  EXPECT_TRUE(hazard(ins, 256));
  EXPECT_FALSE(hazard(ins, 296));
  EXPECT_FALSE(hazard(ins, 44));
  EXPECT_EQ(input.reads, 0u);
  ASSERT_TRUE(cu->execute_instruction(consumer.value().get(), *wf).succeeded());
  EXPECT_EQ(input.reads, 16u);
}

TEST_F(MemoryWaitOrderingTest, Cdna5SparseFactorProbeFollowsModifierValidity) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  wf->set_exec(UINT32_MAX);
  auto decoder = Decoder::create(cu->arch());
  const auto hazard = matrix_hazard_checker(*wf);
  for (auto op : {cdna5::kVSwmmacF3216x16x64F16Vop3p, cdna5::kVSwmmacF3216x16x64Bf16Vop3p,
                  cdna5::kVSwmmacF1616x16x64F16Vop3p, cdna5::kVSwmmacBf1616x16x64Bf16Vop3p,
                  cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p}) {
    auto routed = decoder->decode_window(
        cdna5::build_vop3p(op, {.vdst = 0, .src0 = 304, .src1 = 272, .src2 = 288}));
    ASSERT_TRUE(routed.succeeded());
    for (uint8_t neg : {0, 1}) {
      auto decoded = decoder->decode_window(
          cdna5::build_vop3p(op, {.vdst = 0, .src0 = 264, .src1 = 272, .src2 = 288, .neg = neg}));
      ASSERT_TRUE(decoded.succeeded());
      auto &inst = *decoded.value();
      ScopedOperandDelegate input(*const_cast<Operand *>(inst.src_operand(0)),
                                  const_cast<Operand *>(routed.value()->src_operand(0)));
      // Accepted factors read the encoded input. Reserved bits reject before
      // reading it and must not introduce a hazard on that input.
      EXPECT_EQ(hazard(inst, 8), neg == 0);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Cdna5CustomSparseMatrixKeepsListedVectorProbe) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Cdna5, false, 64));
  wf->set_exec(UINT32_MAX);
  const auto backend = cdna5::execution_backend();
  IsaDecoder<cdna5::Isa> custom(&backend);
  auto native = Decoder::create(cu->arch());
  const auto words = [](uint16_t factor) {
    return cdna5::build_vop3p(cdna5::kVSwmmacBf16f3216x16x64Bf16Vop3p,
                              {.vdst = 0, .src0 = factor, .src1 = 272, .src2 = 288});
  };
  auto consumer = custom.decode_window(words(264));
  auto qualified = native->decode_window(words(264));
  auto replacement = native->decode_window(words(304));
  ASSERT_TRUE(consumer.succeeded());
  ASSERT_TRUE(qualified.succeeded());
  ASSERT_TRUE(replacement.succeeded());
  ASSERT_FALSE(consumer.value()->has_builtin_operands(cu->arch()));
  ASSERT_EQ(consumer.value()->execute, qualified.value()->execute);
  EXPECT_TRUE(consumer.value()->flags() & DIRECT_REGISTER_ACCESSES);
  EXPECT_FALSE(qualified.value()->flags() & DIRECT_REGISTER_ACCESSES);
  IsaDecoder<cdna5::Isa, IsaFamily::Cdna5> model;
  auto model_only = model.decode_window(words(264));
  ASSERT_TRUE(model_only.succeeded());
  EXPECT_FALSE(model_only.value()->has_builtin_operands(cu->arch()));
  EXPECT_TRUE(model_only.value()->flags() & DIRECT_REGISTER_ACCESSES);
  const auto hazard = matrix_hazard_checker(*wf);
  auto *bound = const_cast<Operand *>(replacement.value()->src_operand(0));
  for (const auto *ins : {consumer.value().get(), qualified.value().get()}) {
    ScopedOperandDelegate factor(*const_cast<Operand *>(ins->src_operand(0)), bound);
    // The copied callback still reads the encoded factor, never v48.
    EXPECT_FALSE(hazard(*ins, 48));
    EXPECT_TRUE(hazard(*ins, 16));
    if (ins->has_builtin_operands(cu->arch())) {
      EXPECT_TRUE(hazard(*ins, 8));
      EXPECT_TRUE(hazard(*ins, 7)); // Above the four-word result.
    }
  }

  {
    auto &ins = *qualified.value();
    BroadcastInput input;
    ScopedOperandDelegate index(*const_cast<Operand *>(ins.src_operand(2)), &input);
    EXPECT_TRUE(hazard(ins, 7));
    EXPECT_TRUE(hazard(ins, 32));
    // The index and the eight-word tied input use the encoded registers.
    // Changing only v7 changes the upper BF16 value in v3.
    const auto base = wf->vgpr_alloc().base;
    for (uint32_t bits : {0u, 0x3f800000u}) {
      cu->write_vgpr(base + 7, 0, bits);
      ASSERT_TRUE(cu->execute_instruction(&ins, *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr_storage(base + 3, 0) >> 16, bits >> 16);
    }
    EXPECT_EQ(input.reads, 0u);
  }

  // A custom handler reading a bound factor can decline the listed probe.
  class DelegatedSparse final : public cdna5::VSwmmacBf16f3216x16x64Bf16Vop3p {
  public:
    explicit DelegatedSparse(const uint32_t *encoding) : VSwmmacBf16f3216x16x64Bf16Vop3p(encoding) {
      flags_ &= ~DIRECT_REGISTER_ACCESSES;
    }
  };
  ScopedIsaExecutionBackend scope(&backend);
  const auto encoding = words(264);
  DelegatedSparse delegated(encoding.data());
  ScopedOperandDelegate factor(delegated.src0, bound);
  EXPECT_TRUE(hazard(delegated, 48));
  EXPECT_TRUE(hazard(delegated, 7));
}

TEST(MemoryWaitFootprintTest, SparseWmmaChecksAllLanesIncludingZeroExec) {
  GpuMemory memory("swmma_memory");
  L2Cache l2("swmma_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 40;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "swmma_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 40, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  const auto words = rdna4::build_vop3p(rdna4::kVSwmmacF3216x16x32F16Vop3p,
                                        {.vdst = 0, .src0 = 272, .src1 = 280, .src2 = 288});
  util::StringDiagnostic error;
  auto decoded = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  // The ISA consumes complete encoded matrix operands, independently of EXEC
  // and the subset of dense B elements chosen by a particular sparsity pattern.
  for (uint64_t exec : {0ull, 1ull, 0xffffffffull}) {
    wf->set_exec(exec);
    for (uint16_t reg = 0; reg < 40; ++reg) {
      for (unsigned lane = 0; lane < 32; ++lane) {
        for (bool replay : {false, true}) {
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          const auto counter = replay ? WaitCounterKind::X : WaitCounterKind::Load;
          state.add(
              {state.issue(counter), 0x100, 1ull << lane, {RegClass::VGPR, reg, 1}, counter, 0xf});
          state.check_instruction(*decoded.value(), *wf);
          const bool output = reg < 8;
          const bool input = (reg >= 16 && reg < 20) || (reg >= 24 && reg < 33);
          EXPECT_EQ(reports != 0, output || (!replay && input))
              << "reg=" << reg << " lane=" << lane << " EXEC=" << exec;
        }
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, ScaledMfmaChecksAllSourcesAndLanesRegardlessOfExec) {
  GpuMemory memory("scaled_mfma_memory");
  L2Cache l2("scaled_mfma_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 104;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "scaled_mfma_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 104, 64);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  for (unsigned opcode : {45u, 46u}) {
    const auto words = mma_test::make_cdna4_mfma_scale_words(opcode, 1, 256 + 96, 256 + 97);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    ASSERT_TRUE(decoded.value()->is_mfma());
    // FP4 A and B each occupy four VGPRs in both shapes. C/D have
    // M*N/64 dwords per lane; the two scales are independent sources.
    const unsigned result_width = opcode == 45 ? 4 : 16;
    for (uint64_t exec : {0ull, 1ull, ~0ull}) {
      wf->set_exec(exec);
      for (uint16_t reg = 0; reg < 104; ++reg) {
        for (unsigned lane : {0u, 31u, 63u}) {
          for (bool waited : {false, true}) {
            auto &state = wf->ensure_memory_wait_scoreboard();
            state.clear();
            unsigned reports = 0;
            state.bind(0x200, &reports,
                       [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
            state.add({state.issue(WaitCounterKind::Load),
                       0x100,
                       1ull << lane,
                       {RegClass::VGPR, reg, 1},
                       WaitCounterKind::Load,
                       0xf});
            if (waited) {
              state.wait(WaitCounterKind::Load, 0);
            }
            state.check_instruction(*decoded.value(), *wf);
            const bool accessed = reg < 4 || (reg >= 16 && reg < 20) ||
                                  (reg >= 32 && reg < 32 + result_width) ||
                                  (reg >= 64 && reg < 64 + result_width) || reg == 96 || reg == 97;
            EXPECT_EQ(reports != 0, accessed && !waited)
                << "opcode=" << opcode << " reg=" << reg << " lane=" << lane << " EXEC=" << exec;
          }
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, DiagnosticBudgetsAndCountersAreIndependentAcrossCUs) {
  GpuMemory memory("budget_memory");
  L2Cache l2("budget_l2");
  std::vector<std::unique_ptr<ComputeUnitCore>> units;
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna3;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  for (unsigned i = 0; i < 3; ++i) {
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(
        cu, std::format("budget_cu{}", i), config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
    ASSERT_NE(wf, nullptr);
    MemoryWaitScoreboard::Hazard hazard{
        {1, 0x100, 1, {RegClass::VGPR, 0, 1}, WaitCounterKind::Load, 0xf},
        0x200,
        {RegClass::VGPR, 0, 1},
        false,
        0,
        1,
        0xf,
        std::nullopt};
    testing::internal::CaptureStderr();
    for (unsigned report = 0; report < 20; ++report) {
      ComputeUnitCore::report_memory_wait(wf, hazard);
    }
    const auto output = testing::internal::GetCapturedStderr();
    unsigned lines = 0;
    for (size_t pos = 0; (pos = output.find("memory-wait:", pos)) != std::string::npos; ++pos) {
      ++lines;
    }
    EXPECT_EQ(lines, 17u);
    EXPECT_NE(output.find("further diagnostics on this CU are suppressed"), std::string::npos);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 20u);
    EXPECT_EQ(cu->xcnt_diagnostic_count(), 0u);
    units.push_back(std::move(cu));
  }
  for (const auto &cu : units) {
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 20u);
  }
}

TEST(MemoryWaitFootprintTest, DirectAluFamiliesMatchObservedAccesses) {
  std::vector<std::vector<uint32_t>> cases;
  auto add = [&](auto words) { cases.emplace_back(words.begin(), words.end()); };
  add(cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 256, .vdst = 12}));
  add(cdna4::build_vop1(cdna4::kVCvtF32U32Vop1, {.src0 = 256, .vdst = 12}));
  for (auto opcode : {cdna4::kVMinF32Vop2, cdna4::kVMaxF32Vop2, cdna4::kVCndmaskB32Vop2,
                      cdna4::kVAddCoU32Vop2, cdna4::kVFmacF32Vop2}) {
    add(cdna4::build_vop2(opcode, {.src0 = 256, .vsrc1 = 4, .vdst = 12}));
  }
  add(cdna4::build_vop3(cdna4::kVFmaF32Vop3, {.vdst = 12, .src0 = 256, .src1 = 260, .src2 = 264}));
  add(cdna4::build_vopc(cdna4::kVCmpLtF32Vopc, {.src0 = 256, .vsrc1 = 4}));
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  for (const auto &words : cases) {
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    EXPECT_TRUE(decoded.value()->flags() & DIRECT_REGISTER_ACCESSES) << decoded.value()->mnemonic();
  }
  check_vector_footprints(rocjitsu::IsaFamily::Cdna4, 64, 16, cases);
}

// Plain conditional moves observe only the selected input in each active lane.
TEST(MemoryWaitFootprintTest, OlderConditionalMoveReadsSelectedLanes) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3_5}) {
    const uint32_t word = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2
                              ? 0x00040300U
                              : 0x02040300U;
    check_vector_footprints(arch, 64, 4, {{word}}, 0, 0,
                            [](Wavefront &wf) { wf.set_vcc(0xaaaaaaaaaaaaaaaaULL); });
  }
}

// Selected SDWA bytes must have exactly the same lane dependencies as execution.
TEST(MemoryWaitFootprintTest, CdnaConditionalSdwaMatchesWaitFootprints) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna4}) {
    for (uint64_t condition : {0ULL, 1ULL, ~0ULL}) {
      // v_cndmask_b32 v2, v0, v1; BYTE_1 sources and destination, preserve other bytes.
      check_vector_footprints(arch, 64, 4, {{0x000402f9U, 0x01011100U}}, 0, 0,
                              [condition](Wavefront &wf) { wf.set_vcc(condition); });
    }
  }
}

TEST(MemoryWaitFootprintTest, RestrictedPackedAndScalarBranchSourcesKeepVccWords) {
  GpuMemory memory("restricted_memory");
  L2Cache l2("restricted_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna4;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "restricted_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 64);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  auto decoder = Decoder::create(config.arch);
  for (bool scalar : {false, true}) {
    std::vector<uint32_t> words;
    if (scalar) {
      append_instruction(
          words, cdna4::build_sop2(cdna4::kSCbranchGForkSop2, {.ssrc0 = 106, .ssrc1 = 128}));
    } else {
      append_instruction(words,
                         cdna4::build_vop3p(cdna4::kVPkMadI16Vop3p,
                                            {.vdst = 4, .src0 = 128, .src1 = 106, .src2 = 107}));
    }
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    for (uint16_t word : {0, 1}) {
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.clear();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      state.add({state.issue(WaitCounterKind::Ds, true),
                 0x100,
                 ~0ull,
                 {RegClass::VCC, word, 1},
                 WaitCounterKind::Ds,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_NE(reports, 0u) << decoded.value()->mnemonic() << " word=" << word;
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, Cdna1Src2ChecksTheAllocatedAddressOrVgpr0) {
  GpuMemory memory("src2_address_memory");
  L2Cache l2("src2_address_l2");
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna1;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 32;
  config.vgprs_per_wf = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "src2_address_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0, 32, 32, 64);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  ASSERT_NE(decoder, nullptr);
  for (const bool scalar_pending : {false, true}) {
    for (const uint8_t addr : {31, 40}) {
      for (const uint64_t exec : {uint64_t{1}, uint64_t{2}}) {
        state.clear();
        hazards.clear();
        wf->set_exec(exec);
        load(0, WaitCounterKind::Load, 1);
        load(31, WaitCounterKind::Load, 1);
        if (scalar_pending) {
          state.add({state.issue(WaitCounterKind::Ds),
                     0x100,
                     ~uint64_t{0},
                     {RegClass::SGPR, 4, 1},
                     WaitCounterKind::Ds,
                     0xf});
        }
        const auto words = cdna1::build_ds(cdna1::kDsAddSrc2U32, {.addr = addr});
        auto inst = decoder->decode(words.data());
        ASSERT_TRUE(inst.succeeded());
        state.check_instruction(*inst.value(), *wf);
        ASSERT_EQ(hazards.size(), exec == 1 ? 1u : 0u) << scalar_pending << " " << unsigned(addr);
        if (!hazards.empty()) {
          EXPECT_EQ(hazards.front().reg,
                    (RegisterRef{RegClass::VGPR, uint16_t(addr == 31 ? 31 : 0), 1}));
        }
      }
    }
  }
}

TEST(MemoryWaitFootprintTest, DirectLdsChecksItsExecDependency) {
  GpuMemory memory("lds_exec_memory");
  L2Cache l2("lds_exec_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Rdna3;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 32;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "lds_exec_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 32, 32, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(config.arch);
  for (auto opcode : {rdna3::kLdsDirectLoadLdsdir, rdna3::kLdsParamLoadLdsdir}) {
    const auto words = rdna3::build_ldsdir(opcode, {.vdst = 4});
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    for (uint64_t exec : {0ull, 1ull}) {
      wf->set_exec(exec);
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.clear();
      unsigned reports = 0;
      state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
      // Synthetic readiness checks the implicit dependency; SMEM cannot target EXEC.
      state.add({state.issue(WaitCounterKind::Ds, true),
                 0x100,
                 ~0ull,
                 {RegClass::EXEC, 0, 1},
                 WaitCounterKind::Ds,
                 0xf});
      state.check_instruction(*decoded.value(), *wf);
      EXPECT_NE(reports, 0u) << decoded.value()->mnemonic();
    }
  }
}

TEST(XcntExecutionTest, WordwiseBufferDataRetainsItsBackedReplaySource) {
  GpuMemory memory("buffer_prefix_memory");
  L2Cache l2("buffer_prefix_l2");
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "buffer_prefix_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 104, 32, 32);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(cu->vgpr_allocation_block_size(), 32u);
  wf->set_mode_raw(1u << 25);
  auto decoder = Decoder::create(config.arch);
  const auto words =
      cdna5::build_vbuffer(cdna5::kBufferStoreB64Vbuffer, {.soffset = 124, .vdata = 31});
  util::StringDiagnostic error;
  auto decoded = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  for (uint64_t exec : {0ull, 1ull, 2ull}) {
    wf->set_exec(exec);
    auto &state = wf->ensure_memory_wait_scoreboard();
    state.clear();
    unsigned reports = 0;
    state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
    state.add({state.issue(WaitCounterKind::Load),
               0x80,
               1,
               {RegClass::VGPR, 31, 1},
               WaitCounterKind::Load,
               0xf});
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(reports != 0, bool(exec & 1));
    state.clear();
    cu->track_memory_wait(*decoded.value(), *wf);
    uint64_t recorded = 0;
    for (const auto &event : state.events()) {
      if (event.counter == WaitCounterKind::X && event.reg.cls == RegClass::VGPR) {
        EXPECT_EQ(event.reg.index, 31u);
        EXPECT_EQ(event.reg.width, 1u);
        recorded |= event.lanes;
      }
    }
    EXPECT_EQ(recorded, exec);
  }
}
