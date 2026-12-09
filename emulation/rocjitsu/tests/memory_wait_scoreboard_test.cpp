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
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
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
#include "rocjitsu/isa/arch/amdgpu/shared/gfx1250_apertures.h"
#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decode_result.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/hwreg.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/runtime_wait_target.h"
#include "rocjitsu/vm/amdgpu/wavefront.h"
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

class NamedRuntimeWaitInstruction : public Instruction {
public:
  explicit NamedRuntimeWaitInstruction(std::string_view name, bool valu = false)
      : Instruction(name, nullptr) {
    for (const auto &[mnemonic, operation] :
         {std::pair{"buffer_inv", Operation::BUFFER_INV},
          std::pair{"buffer_wbl2", Operation::BUFFER_WBL2},
          std::pair{"global_load_async_to_lds_b32", Operation::GLOBAL_LOAD_ASYNC_TO_LDS_B32},
          std::pair{"global_store_async_from_lds_b32", Operation::GLOBAL_STORE_ASYNC_FROM_LDS_B32},
          std::pair{"s_prefetch_inst", Operation::S_PREFETCH_INST}}) {
      if (name == mnemonic) {
        set_amdgpu_operation(operation);
        break;
      }
    }
    if (valu) {
      flags_ |= VALU;
    }
  }
};

TEST(RuntimeWaitTargetTest, OrdinaryEventsMatchTheDevelopClassifier) {
  for (auto arch : {IsaFamily::Cdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    auto decoder = Decoder::create(arch);
    const auto check = [&](std::span<const uint32_t> words) {
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      const auto &inst = *decoded.value();
      SCOPED_TRACE(inst.mnemonic());
      const auto base = waitcheck_detail::WaitcheckTarget::classify_events(inst, arch);
      const auto runtime = waitcheck_detail::RuntimeWaitTarget::classify_events(inst, arch);
      ASSERT_TRUE(base.succeeded());
      ASSERT_TRUE(runtime.succeeded());
      ASSERT_FALSE(base.value().empty());
      ASSERT_EQ(base.value().size(), runtime.value().size());
      for (size_t i = 0; i < base.value().size(); ++i) {
        EXPECT_EQ(base.value()[i].counter, runtime.value()[i].counter);
        EXPECT_EQ(base.value()[i].kind, runtime.value()[i].kind);
        EXPECT_EQ(base.value()[i].registers, runtime.value()[i].registers);
        EXPECT_EQ(base.value()[i].check_uses, runtime.value()[i].check_uses);
        EXPECT_EQ(base.value()[i].check_defs, runtime.value()[i].check_defs);
        EXPECT_EQ(base.value()[i].check_exec_defs, runtime.value()[i].check_exec_defs);
      }
    };
    if (arch == IsaFamily::Cdna4) {
      check(cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.seg = 2, .vdst = 4}));
      check(cdna4::build_ds(cdna4::kDsReadB32Ds, {.vdst = 4}));
      check(cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sdata = 4, .imm = 1}));
      check(cdna4::build_sopp(cdna4::kSSendmsgSopp, {.simm16 = 1}));
    } else {
      check(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.vdst = 4}));
      check(cdna5::build_vds(cdna5::kDsLoadB32Vds, {.vdst = 4}));
      check(cdna5::build_smem(cdna5::kSLoadB32Smem, {.sdata = 4, .soffset = kModernNullSelector}));
      check(cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1, {.ssrc0 = 128, .sdst = 4}));
    }
  }
}

TEST(RuntimeWaitTargetTest, CacheAsyncAndExpertPoliciesKeepTheirRuntimePositions) {
  for (std::string_view name : {"buffer_inv", "buffer_wbl2"}) {
    NamedRuntimeWaitInstruction inst(name);
    const auto events =
        waitcheck_detail::RuntimeWaitTarget::classify_events(inst, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(events.succeeded());
    ASSERT_EQ(events.value().size(), 1u);
    EXPECT_EQ(events.value()[0].counter, WaitCounterKind::Load);
    EXPECT_EQ(events.value()[0].kind, name == "buffer_inv"
                                          ? waitcheck_detail::WaitEventKind::GlobalInv
                                          : waitcheck_detail::WaitEventKind::GlobalWb);
    EXPECT_EQ(waitcheck_detail::RuntimeWaitTarget::completion_order_kind(
                  events.value()[0].counter, events.value()[0].kind, rocjitsu::IsaFamily::Cdna4),
              0u);
  }
  NamedRuntimeWaitInstruction async("global_load_async_to_lds_b32");
  const auto events =
      waitcheck_detail::RuntimeWaitTarget::classify_events(async, rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(events.succeeded());
  ASSERT_EQ(events.value().size(), 2u);
  EXPECT_EQ(events.value()[0].counter, WaitCounterKind::Async);
  EXPECT_EQ(events.value()[1].counter, WaitCounterKind::X);
  EXPECT_EQ(waitcheck_detail::RuntimeWaitTarget::completion_order_kind(
                events.value()[0].counter, events.value()[0].kind, rocjitsu::IsaFamily::Cdna5),
            1u << static_cast<unsigned>(waitcheck_detail::WaitEventKind::AsyncLdsLoad));

  NamedRuntimeWaitInstruction matrix("v_wmma_scale_f16_16x16x32_f16");
  const waitcheck_detail::ClassifiedEvent valu{WaitCounterKind::VaVdst,
                                               waitcheck_detail::kValuMatrix};
  EXPECT_EQ(
      waitcheck_detail::RuntimeWaitTarget::issue_units(matrix, valu, rocjitsu::IsaFamily::Cdna5),
      2u);
  EXPECT_EQ(waitcheck_detail::RuntimeWaitTarget::wmma_valu_wait_states(
                matrix, rocjitsu::IsaFamily::Cdna5, ROCJITSU_CODE_TARGET_GFX1250),
            4u);
}

TEST(RuntimeWaitTargetTest, CheckerAndRuntimeSpecialWaitPoliciesAgree) {
  using waitcheck_detail::RuntimeWaitTarget;
  using waitcheck_detail::WaitcheckTarget;
  static_assert(waitcheck_detail::kGfx10ScalarSource ==
                waitcheck_detail::WaitEventKind::Gfx10ScalarSource);
  static_assert(waitcheck_detail::kValuCore == waitcheck_detail::WaitEventKind::ValuCore);
  static_assert(waitcheck_detail::kValuDp == waitcheck_detail::WaitEventKind::ValuDp);
  static_assert(waitcheck_detail::kValuMatrix == waitcheck_detail::WaitEventKind::ValuMatrix);
  static_assert(waitcheck_detail::kValuTrans == waitcheck_detail::WaitEventKind::ValuTrans);
  for (const auto [arch, name] :
       {std::pair{rocjitsu::IsaFamily::Cdna2, "buffer_wbl2"},
        std::pair{rocjitsu::IsaFamily::Cdna3, "buffer_inv"},
        std::pair{rocjitsu::IsaFamily::Cdna4, "buffer_wbl2"},
        std::pair{rocjitsu::IsaFamily::Cdna5, "global_load_async_to_lds_b32"},
        std::pair{rocjitsu::IsaFamily::Cdna5, "global_store_async_from_lds_b32"},
        std::pair{rocjitsu::IsaFamily::Cdna5, "s_prefetch_inst"}}) {
    SCOPED_TRACE(testing::Message() << "arch=" << arch << " mnemonic=" << name);
    NamedRuntimeWaitInstruction inst(name);
    const auto checker = WaitcheckTarget::classify_events(inst, arch);
    const auto runtime = RuntimeWaitTarget::classify_events(inst, arch);
    ASSERT_TRUE(checker.succeeded());
    ASSERT_TRUE(runtime.succeeded());
    ASSERT_EQ(checker.value().size(), runtime.value().size());
    for (size_t i = 0; i < checker.value().size(); ++i) {
      const auto &lhs = checker.value()[i];
      const auto &rhs = runtime.value()[i];
      EXPECT_EQ(lhs.counter, rhs.counter);
      EXPECT_EQ(lhs.kind, rhs.kind);
      EXPECT_EQ(lhs.registers, rhs.registers);
      EXPECT_EQ(lhs.check_uses, rhs.check_uses);
      EXPECT_EQ(lhs.check_defs, rhs.check_defs);
      EXPECT_EQ(lhs.check_exec_defs, rhs.check_exec_defs);
      EXPECT_EQ(lhs.check_memory_order, rhs.check_memory_order);
      EXPECT_EQ(lhs.check_program_end, rhs.check_program_end);
      EXPECT_EQ(WaitcheckTarget::completion_order_kind(lhs.counter, lhs.kind, arch),
                RuntimeWaitTarget::completion_order_kind(rhs.counter, rhs.kind, arch));
      EXPECT_EQ(WaitcheckTarget::issue_units(inst, lhs, arch),
                RuntimeWaitTarget::issue_units(inst, rhs, arch));
    }
  }
  NamedRuntimeWaitInstruction matrix("v_wmma_scale_f16_16x16x32_f16", true);
  const auto checker_kind = WaitcheckTarget::expert_valu_kind(matrix, rocjitsu::IsaFamily::Cdna5);
  const auto runtime_kind = RuntimeWaitTarget::expert_valu_kind(matrix, rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(checker_kind);
  EXPECT_EQ(checker_kind, runtime_kind);
  EXPECT_EQ(WaitcheckTarget::wmma_valu_wait_states(matrix, rocjitsu::IsaFamily::Cdna5,
                                                   ROCJITSU_CODE_TARGET_GFX1250),
            RuntimeWaitTarget::wmma_valu_wait_states(matrix, rocjitsu::IsaFamily::Cdna5,
                                                     ROCJITSU_CODE_TARGET_GFX1250));
  const waitcheck_detail::ClassifiedEvent event{WaitCounterKind::VaVdst, *checker_kind};
  EXPECT_EQ(WaitcheckTarget::issue_units(matrix, event, rocjitsu::IsaFamily::Cdna5),
            RuntimeWaitTarget::issue_units(matrix, event, rocjitsu::IsaFamily::Cdna5));
}

TEST_F(MemoryWaitScoreboardTest, Gfx1250OrderedXdlCountsOnceAfterEarlierValu) {
  constexpr auto counter = WaitCounterKind::VaVdst;
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna5;
  config.target = ROCJITSU_CODE_TARGET_GFX1250;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 128;
  GpuMemory memory("ordered_xdl_memory");
  L2Cache l2("ordered_xdl_l2");
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      test::initialize_compute_unit(cu, "ordered_xdl_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xffffffff);
  auto decoder = Decoder::create(config.arch);
  const auto move = decoder->decode_window(std::array{0x7e900349u}); // v_mov_b32 v72, v73.
  const auto dense = decoder->decode_window(std::array{0xcc600000u, 0x1c022108u});
  const auto narrow = decoder->decode_window(std::array{0xcc610000u, 0x1c022108u});
  const auto scaled =
      decoder->decode_window(std::array{0xcc3a0200u, 0x42020d04u, 0xcc336008u, 0x04223110u});
  ASSERT_TRUE(move.succeeded() && dense.succeeded() && narrow.succeeded() && scaled.succeeded());
  for (const auto *matrix : {dense.value().get(), narrow.value().get(), scaled.value().get()}) {
    // One later core instruction and, for either wide form, one later XDL.
    const unsigned safe = matrix == narrow.value().get() ? 1u : 2u;
    for (const unsigned count : {safe, safe + 1}) {
      SCOPED_TRACE(testing::Message() << matrix->mnemonic() << "/" << count);
      state.clear();
      hazards.clear();
      state.track_expert_valu(*move.value(), *wf, waitcheck_detail::kValuCore, config.target);
      state.issue({counter, waitcheck_detail::kValuCore}, config.arch);
      const auto before = state.issue_snapshot();
      state.track_expert_valu(*matrix, *wf, waitcheck_detail::kValuMatrix, config.target);
      ASSERT_TRUE(state.cancel_last_issue(wf->pc, before));
      state.track_expert_valu(*matrix, *wf, waitcheck_detail::kValuMatrix, config.target);
      state.wait(counter, count);
      state.access({RegClass::VGPR, 72, 1}, 1, 0xf, false);
      state.access({RegClass::VGPR, 73, 1}, 1, 0xf, true);
      ASSERT_EQ(hazards.size(), count > safe ? 2u : 0u);
      for (const auto &hazard : hazards) {
        EXPECT_EQ(hazard.required_wait, safe);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250ScalarCompareUseReleasesOlderCoreSourceOnly) {
  for (const bool reads_mask : {false, true}) {
    for (const unsigned dest : {2u, 12u}) {
      SCOPED_TRACE(testing::Message() << reads_mask << "/" << dest);
      GpuMemory memory("compare_mask_memory");
      L2Cache l2("compare_mask_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = IsaFamily::Cdna5;
      config.target = ROCJITSU_CODE_TARGET_GFX1250;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 128;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("compare_mask_cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      constexpr uint64_t pc = 0x4000;
      auto *wf = cu->dispatch_wf(0, pc, 128, 128, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      const auto base = wf->vgpr_alloc().base;
      cu->write_sgpr(wf->sgpr_alloc().base + 2, 1);
      cu->write_sgpr(wf->sgpr_alloc().base + 42, 2);
      cu->write_sgpr(wf->sgpr_alloc().base + 100, 4);
      cu->write_vgpr(base + 2, 0, 1);
      cu->write_vgpr(base + 8, 0, 0x8000);
      memory.write32(0x8000, 0x12345678);
      const std::array program{0xb980081au,
                               2u,          // Expert scheduling.
                               0x3818042au, // v_or_b32 v12, s42, v2.
                               0xbf870001u, // s_delay_alu VALU_DEP_1.
                               0xd4440006u,
                               0x02021864u,              // v_cmp_gt_i32 s6, s100, v12.
                               reads_mask ? 0x8b060602u  // s_and_b32 s6, s2, s6.
                                          : 0xbf800000u, // s_nop 0.
                               0xee05007cu,
                               dest,
                               8u, // global_load_b32.
                               0xbfc00000u,
                               0xbfb00000u}; // Wait for the load and end.
      for (size_t i = 0; i < program.size(); ++i) {
        memory.write32(pc + i * 4, program[i]);
      }
      const uint64_t end = pc + sizeof(program) - 4;
      for (unsigned tick = 0; wf->pc != end && tick < 128; ++tick) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, end);
      EXPECT_EQ(cu->read_sgpr(wf->sgpr_alloc().base + 6), 1u);
      EXPECT_EQ(cu->read_vgpr(base + dest, 0), 0x12345678u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() > 0, !reads_mask || dest == 12);
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, ScalarConsumerAfterMatrixWindowReleasesOnlyEarlierSources) {
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna5;
  config.target = ROCJITSU_CODE_TARGET_GFX1250;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 128;
  GpuMemory memory("matrix_scalar_memory");
  L2Cache l2("matrix_scalar_l2");
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      test::initialize_compute_unit(cu, "matrix_scalar_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xffffffff);
  auto decoder = Decoder::create(config.arch);
  const auto matrix = decoder->decode_window(std::array{0xcc600000u, 0x1c022108u});
  const auto read = decoder->decode_window(std::array{0xd7600006u, 0x02010728u});
  const auto consume = decoder->decode_window(std::array{0x8b0c7e06u});
  const auto high = decoder->decode_window(std::array{0xd7600007u, 0x02010728u});
  const auto mul = decoder->decode_window(std::array{0xaa800806u});
  ASSERT_TRUE(matrix.succeeded() && read.succeeded() && consume.succeeded() && high.succeeded() &&
              mul.succeeded());
  for (bool pair : {false, true}) {
    for (unsigned slots : {3u, 4u}) {
      state.clear();
      hazards.clear();
      state.track_expert_valu(*matrix.value(), *wf, waitcheck_detail::kValuMatrix, config.target);
      for (unsigned i = 0; i < slots; ++i) {
        state.issue({WaitCounterKind::VaVdst, waitcheck_detail::kValuCore}, config.arch);
      }
      state.track_expert_valu(pair ? *high.value() : *read.value(), *wf,
                              waitcheck_detail::kValuCore, config.target);
      // s_and_b32 reads s6. The multiply reads the upper word s7.
      state.check_instruction(pair ? *mul.value() : *consume.value(), *wf);
      // The lane read itself has already captured v40 regardless of the matrix window.
      state.access({RegClass::VGPR, 40, 1}, 1u << 3, 0xf, true);
      EXPECT_TRUE(hazards.empty());
      hazards.clear();
      state.access({RegClass::VGPR, 8, 1}, 1, 0xf, true);
      EXPECT_EQ(hazards.empty(), slots == 4);
      hazards.clear();
      state.access({RegClass::VGPR, 0, 1}, 1, 0xf, true);
      EXPECT_FALSE(hazards.empty());
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, TransInheritsOnlyIssuedOrderedWmmaWindows) {
  constexpr auto counter = WaitCounterKind::VaVdst;
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna5;
  config.target = ROCJITSU_CODE_TARGET_GFX1250;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 128;
  GpuMemory memory("trans_wmma_memory");
  L2Cache l2("trans_wmma_l2");
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "trans_wmma_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xffffffff);
  auto decoder = Decoder::create(config.arch);
  const auto trans = decoder->decode_window(std::array{0x7e904b49u}); // v_exp_f32 v72, v73.
  const auto matrix = decoder->decode_window(std::array{0xcc600000u, 0x1c022108u});
  const auto dp = decoder->decode_window(std::array{0x04909d4cu}); // v_add_f64 to v[72:73].
  ASSERT_TRUE(trans.succeeded() && matrix.succeeded() && dp.succeeded());
  enum class Path { Normal, DoublePrecision, CancelFirst, CancelSecond };
  for (auto path : {Path::Normal, Path::DoublePrecision, Path::CancelFirst, Path::CancelSecond}) {
    const unsigned safe = path == Path::CancelFirst ? 0 : 5;
    for (const unsigned count : {safe, safe + 1}) {
      SCOPED_TRACE(testing::Message() << static_cast<unsigned>(path) << "/" << count);
      state.clear();
      hazards.clear();
      if (path == Path::DoublePrecision) {
        state.track_expert_valu(*dp.value(), *wf, waitcheck_detail::kValuDp, config.target);
      } else {
        state.track_expert_valu(*trans.value(), *wf, waitcheck_detail::kValuTrans, config.target);
      }
      if (path == Path::CancelSecond) {
        state.track_expert_valu(*matrix.value(), *wf, waitcheck_detail::kValuMatrix, config.target);
      }
      const auto before = state.issue_snapshot();
      state.track_expert_valu(*matrix.value(), *wf, waitcheck_detail::kValuMatrix, config.target);
      if (path == Path::CancelFirst || path == Path::CancelSecond) {
        ASSERT_TRUE(state.cancel_last_issue(wf->pc, before));
      }
      for (unsigned i = 0; i < 8; ++i) {
        state.issue({counter, waitcheck_detail::kValuCore}, config.arch);
      }
      state.wait(counter, count);
      state.access({RegClass::VGPR, 72, 1}, 1, 0xf, true);
      ASSERT_EQ(hazards.size(), count > safe ? 1u : 0u);
      if (!hazards.empty()) {
        EXPECT_EQ(hazards.front().required_wait, safe);
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, Gfx1250IndependentWmmaFillsOnlyEarlySlots) {
  constexpr auto counter = WaitCounterKind::VaVdst;
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna5;
  config.target = ROCJITSU_CODE_TARGET_GFX1250;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 128;
  GpuMemory memory("wmma_slot_memory");
  L2Cache l2("wmma_slot_l2");
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "wmma_slot_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 128, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xffffffff);
  auto decoder = Decoder::create(config.arch);
  const auto first = decoder->decode_window(std::array{0xcc600000u, 0x1c022108u});
  const auto independent = decoder->decode_window(std::array{0xcc620028u, 0x1ca22130u});
  const auto overlapping = decoder->decode_window(std::array{0xcc620000u, 0x1ca22130u});
  ASSERT_TRUE(first.succeeded() && independent.succeeded() && overlapping.succeeded());
  const auto operands = [&](const Instruction &inst, uint8_t banks, uint32_t allocated) {
    return waitcheck_detail::RuntimeWaitTarget::dense_wmma_operands(inst, banks, allocated);
  };
  const auto older = operands(*first.value(), 0, 24);
  EXPECT_TRUE(older.independent(operands(*independent.value(), 0, 56)));
  EXPECT_FALSE(older.independent(operands(*independent.value(), 0, 55)));
  EXPECT_FALSE(older.independent(operands(*independent.value(), 64, 303)));
  EXPECT_TRUE(older.independent(operands(*independent.value(), 64, 304)));
  EXPECT_FALSE(operands(*first.value(), 0, 23).independent(operands(*independent.value(), 0, 56)));
  // The independent matrix shares the read of v[16:23]. Only the first
  // matrix reads v8. The overlapping variant also writes its destination.
  struct Case {
    unsigned before;
    unsigned matrices;
    unsigned after;
    bool overlap;
    bool cancel;
    unsigned safe;
  };
  constexpr Case cases[] = {
      {0, 1, 7, false, false, 5},  // Early independent slot.
      {4, 1, 3, false, false, 4},  // The window already filled.
      {0, 1, 7, true, false, 4},   // Same destination.
      {0, 1, 7, false, true, 3},   // Cancel the only younger matrix.
      {0, 2, 7, false, true, 5},   // Keep the first independent slot.
      {0, 4, 7, false, false, 11}, // Four matrices leave no core slots.
      {0, 4, 0, false, false, 4},  // No core positions to add.
  };
  for (const auto [before, matrices, after, overlap, cancel, safe] : cases) {
    for (const unsigned count : {safe, safe + 1}) {
      SCOPED_TRACE(testing::Message() << before << "/" << matrices << "/" << after << "/" << overlap
                                      << "/" << cancel << "/" << count);
      state.clear();
      hazards.clear();
      const auto matrix = [&](const Instruction &inst) {
        state.track_expert_valu(inst, *wf, waitcheck_detail::kValuMatrix, config.target);
      };
      const auto core = [&](unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
          state.issue({counter, waitcheck_detail::kValuCore}, config.arch);
        }
      };
      matrix(*first.value());
      core(before);
      for (unsigned i = 1; i < matrices; ++i) {
        matrix(*independent.value());
      }
      const auto snapshot = state.issue_snapshot();
      matrix(overlap ? *overlapping.value() : *independent.value());
      if (cancel) {
        ASSERT_TRUE(state.cancel_last_issue(wf->pc, snapshot));
      }
      core(after);
      state.wait(counter, count);
      state.access({RegClass::VGPR, 8, 1}, 1, 0xf, true);
      ASSERT_EQ(hazards.size(), unsigned(count > safe));
      if (!hazards.empty()) {
        EXPECT_EQ(hazards.front().required_wait, safe);
      }
    }
  }
}

TEST_F(MemoryWaitScoreboardTest, MatrixOperandDiagnosticIncludesCompletedCorePositions) {
  using waitcheck_detail::ClassifiedEvent;
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  constexpr auto counter = WaitCounterKind::VaVdst;
  const ClassifiedEvent matrix{counter, waitcheck_detail::kValuMatrix};
  const ClassifiedEvent core{counter, waitcheck_detail::kValuCore};
  const RegisterRef operand{RegClass::VGPR, 8, 1};
  for (const uint32_t younger_matrix : {0u, 1u, 7u}) {
    // Include a mixed wait that advances neither individual pipeline.
    const uint32_t safe = younger_matrix + 3;
    for (const uint32_t count : {0u, 2u, safe, safe + 1}) {
      SCOPED_TRACE(count);
      state.clear();
      hazards.clear();
      const auto preceding_core = state.issue(core, arch, 2);
      const auto producer = state.issue(matrix, arch);
      MemoryWaitScoreboard::Event event{producer, 0x100, 1, operand, counter, 0xf};
      event.valu_source = true;
      event.wmma_wait_states = 4;
      event.preceding_core_valu = preceding_core;
      state.add(event);
      if (younger_matrix) {
        state.issue(matrix, arch, younger_matrix);
      }
      state.issue(core, arch, 7);
      state.wait(counter, count);
      state.access(operand, 1, 0xf, true);
      ASSERT_EQ(hazards.size(), unsigned(count > safe));
      if (!hazards.empty()) {
        EXPECT_EQ(hazards.front().required_wait, safe);
      }
    }
  }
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

TEST_F(MemoryWaitScoreboardTest, LegacyBufferWritebackOrdersOlderLoads) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (unsigned threshold : {1u, 2u}) {
      SCOPED_TRACE(testing::Message() << arch << " threshold=" << threshold);
      state.clear();
      hazards.clear();
      load(5);
      state.issue({WaitCounterKind::Load, waitcheck_detail::WaitEventKind::GlobalWb}, arch);
      state.wait(WaitCounterKind::Load, threshold);
      read(5);
      EXPECT_EQ(hazards.size(), threshold > 1 ? 1u : 0u);
    }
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

TEST_F(MemoryWaitScoreboardTest, FullDrainRestoresSharedCapacityProgress) {
  constexpr auto counter = WaitCounterKind::Ds;
  for (uint32_t kind : {1u, 2u}) {
    state.clear();
    state.issue(counter, false, 1, 1, /*capacity_eligible=*/false);
    state.wait(counter, 0);
    // Reuse the same FIFO or start a new one. Repeated admissions must
    // advance the shared counter when every position since the drain counts.
    for (unsigned i = 0; i < 9; ++i) {
      state.backpressure(counter, 7);
      state.issue(counter, false, kind);
      EXPECT_EQ(state.outstanding(counter), std::min(i + 1, 7u));
    }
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

TEST(MemoryWaitExecutionTest, ScratchAddressesUseVgprZeroOnlyWithVectorAddressEnabled) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("scratch_vaddr_wait_memory");
    L2Cache l2("scratch_vaddr_wait_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "scratch_vaddr_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);

    auto decoder = Decoder::create(arch);
    auto &scoreboard = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    scoreboard.bind(0x200, &hazards, [](void *context, const auto &hazard) {
      static_cast<decltype(hazards) *>(context)->push_back(hazard);
    });
    for (bool enabled : {false, true}) {
      SCOPED_TRACE(enabled);
      // scratch_load_b64 v[16:17], off/v0, off offset:16
      const std::array<uint32_t, 2> words{0xdc550010u, enabled ? 0x10fc0000u : 0x107c0000u};
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0x200, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      scoreboard.clear();
      hazards.clear();
      scoreboard.add({scoreboard.issue(WaitCounterKind::Load),
                      0x100,
                      1,
                      {RegClass::VGPR, 0, 1},
                      WaitCounterKind::Load,
                      0xf});
      scoreboard.check_instruction(*decoded.value(), *wf);
      EXPECT_EQ(hazards.size(), enabled ? 1u : 0u);
    }
  }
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

TEST(MemoryWaitExecutionTest, Rdna1LoadDrainNeedsAPreparedGlobalRequest) {
  constexpr uint32_t vm_zero = 0xbf8c3f70u;
  for (bool replay : {false, true}) {
    for (const auto [mask, wait, older, hazards] :
         {std::tuple{3u, vm_zero, false, 0u}, std::tuple{3u, vm_zero | 1u, false, 2u},
          std::tuple{3u, 0xbbfd0000u, false, 2u}, std::tuple{0u, vm_zero, false, 2u},
          std::tuple{3u, vm_zero, true, 2u}}) {
      SCOPED_TRACE(testing::Message() << replay << ' ' << mask << ' ' << wait << ' ' << older);
      GpuMemory memory("rdna1_load_source_memory");
      L2Cache l2("rdna1_load_source_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Rdna1;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.xcnt_diagnostics = replay ? MemoryWaitDiagnostics::Warn : MemoryWaitDiagnostics::Off;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("rdna1_load_source_cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      constexpr uint32_t pc = 0x4000, data = 0x8000;
      auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(mask);
      cu->write_sgpr(wf->sgpr_alloc().base + 24, data);
      const auto base = wf->vgpr_alloc().base;
      for (unsigned lane = 0; lane < 2; ++lane) {
        cu->write_vgpr(base, lane, lane * 4);
        memory.write32(data + lane * 4, lane + 1);
      }
      if (older) {
        // A previous decoded issue at this PC has no confirmed request.
        // A newer, prepared issue cannot give the older source a VMCNT slot.
        util::StringDiagnostic error;
        const std::array words{0xdc308000u, 0x03180000u};
        auto decoded = Decoder::create(config.arch)->decode_window(words, pc, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        cu->track_memory_wait(*decoded.value(), *wf);
      }
      const std::array words{0xdc308000u, 0x02180000u, // global_load_dword v2, v0, s[24:25]
                             wait,
                             0xbe980387u, // s_mov_b32 s24, 7
                             0xbefe0381u, // s_mov_b32 exec_lo, 1
                             vm_zero};
      for (unsigned i = 0; i < words.size(); ++i) {
        memory.write32(pc + 4 * i, words[i]);
      }
      const uint64_t end = pc + 4 * words.size();
      for (unsigned step = 0; step < 64 && wf->pc != end; ++step) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wf->pc, end);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), hazards);
      for (unsigned lane = 0; lane < 2; ++lane) {
        EXPECT_EQ(cu->read_vgpr(base + 2, lane), mask ? lane + 1 : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Rdna1FlatLoadSourceNeedsBothCompletionCounters) {
  constexpr uint32_t both = 0xbf8c0070u; // s_waitcnt vmcnt(0) lgkmcnt(0)
  constexpr uint32_t vm = 0xbf8c3f70u;
  constexpr uint32_t lgkm = 0xbf8cc07fu;
  struct Case {
    uint32_t wait, second = 0, shared = 0, exec = 3;
    bool global = false, younger_flat = false, clipped = false, warn = true;
  };
  for (bool replay : {false, true}) {
    for (const auto c :
         {Case{.wait = both, .warn = false}, Case{.wait = both, .shared = 1, .warn = false},
          Case{.wait = both, .shared = 3, .warn = false}, Case{.wait = vm},
          Case{.wait = both | 0x100, .shared = 1}, Case{.wait = both | 1, .shared = 1},
          Case{.wait = vm, .second = lgkm, .shared = 1, .warn = false},
          Case{.wait = lgkm, .second = vm, .shared = 1, .warn = false},
          Case{.wait = vm, .second = lgkm, .younger_flat = true},
          Case{.wait = lgkm, .second = vm, .younger_flat = true}, Case{.wait = lgkm, .shared = 3},
          Case{.wait = vm, .shared = 1, .global = true}, Case{.wait = both, .exec = 0},
          Case{.wait = both, .clipped = true}}) {
      SCOPED_TRACE(testing::Message()
                   << replay << ' ' << c.shared << ' ' << c.wait << ' ' << c.exec << ' ' << c.global
                   << ' ' << c.clipped << ' ' << c.second << ' ' << c.younger_flat);
      GpuMemory memory("rdna1_flat_load_memory");
      L2Cache l2("rdna1_flat_load_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Rdna1;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.xcnt_diagnostics = replay ? MemoryWaitDiagnostics::Warn : MemoryWaitDiagnostics::Off;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("rdna1_flat_load_cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      constexpr uint32_t pc = 0x4000, addr = 0x8000;
      auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(c.exec);
      constexpr uint64_t shared = uint64_t{2} << 32, scratch = uint64_t{4} << 32;
      wf->set_apertures(shared, shared + UINT32_MAX, scratch, scratch + UINT32_MAX, true);
      wf->set_lds_size(256);
      wf->set_scratch_lane_size(256);
      wf->set_scratch_base(0x400000);
      const auto base = wf->vgpr_alloc().base;
      for (unsigned lane = 0; lane < 2; ++lane) {
        const bool lds = c.shared & (1u << lane);
        cu->write_vgpr(base, lane, lds ? 0 : addr);
        cu->write_vgpr(base + 1, lane, lds ? 2 : (c.clipped && lane == 0 ? 4 : 0));
        cu->write_vgpr(base + 4, lane, addr);
      }
      memory.write32(addr, 1);
      memory.write32(addr + 4, 2);
      cu->lds().write32(0, 3);
      cu->lds().write32(4, 4);
      std::vector<uint32_t> words{0xdc340000u, 0x027d0000u}; // flat_load_dwordx2 v[2:3], v[0:1]
      if (c.global) {
        // The younger single-domain source must not replace the FLAT source.
        words.insert(words.end(), {0xdc308000u, 0x067d0004u}); // global_load_dword v6, v[4:5], off
      }
      words.push_back(c.wait);
      if (c.younger_flat) {
        // This issue still requires the domain that drained before it.
        words.insert(words.end(), {0xdc340000u, 0x087d0000u}); // flat_load_dwordx2 v[8:9], v[0:1]
      }
      if (c.second) {
        words.push_back(c.second);
      }
      words.insert(words.end(), {0xbefe0381u, both}); // s_mov_b32 exec_lo, 1
      for (unsigned i = 0; i < words.size(); ++i) {
        memory.write32(pc + 4 * i, words[i]);
      }
      const auto end = pc + 4 * words.size();
      for (unsigned step = 0; step < 64 && wf->pc != end; ++step) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wf->pc, end);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(c.warn));
      for (unsigned lane = 0; lane < 2; ++lane) {
        const bool enabled = c.exec && !(c.clipped && lane == 0);
        const unsigned first = (c.shared & (1u << lane)) ? 3 : 1;
        EXPECT_EQ(cu->read_vgpr(base + 2, lane), enabled ? first : 0u);
        EXPECT_EQ(cu->read_vgpr(base + 3, lane), enabled ? first + 1 : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Rdna1StoreDrainNeedsAnIssuedBufferPayload) {
  struct Case {
    uint32_t wait;
    uint32_t bytes;
    uint32_t exec;
    unsigned warnings;
  };
  constexpr uint32_t store_zero = 0xbbfd0000u; // s_waitcnt_vscnt null, 0
  constexpr Case cases[] = {
      {store_zero, 16, 3, 0},  {store_zero | 1, 16, 3, 1},
      {0xbf8c3f70u, 16, 3, 1}, // VMCNT(0) does not wait for these stores.
      {store_zero, 12, 3, 1},  // The final element of lane 1 is clipped.
      {store_zero, 8, 3, 1},   // Lane 1 is entirely clipped.
      {store_zero, 0, 3, 1},   // Neither lane issues.
      {store_zero, 16, 0, 1},  // Empty EXEC.
  };
  for (const bool replay : {false, true}) {
    for (const auto &control : cases) {
      SCOPED_TRACE(testing::Message()
                   << replay << ' ' << control.wait << ' ' << control.bytes << ' ' << control.exec);
      GpuMemory memory("rdna1_buffer_source_memory");
      L2Cache l2("rdna1_buffer_source_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Rdna1;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.xcnt_diagnostics = replay ? MemoryWaitDiagnostics::Warn : MemoryWaitDiagnostics::Off;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("rdna1_buffer_source_cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      constexpr uint32_t pc = 0x4000, data = 0x8000;
      auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(control.exec);
      const auto sgpr = wf->sgpr_alloc().base;
      cu->write_sgpr(sgpr, data);
      cu->write_sgpr(sgpr + 2, control.bytes);
      cu->write_sgpr(sgpr + 3, (3u << 28) | (20u << 12)); // OOB_SELECT=Complete
      const auto vgpr = wf->vgpr_alloc().base;
      for (unsigned lane = 0; lane < 2; ++lane) {
        cu->write_vgpr(vgpr, lane, lane * 8);
        cu->write_vgpr(vgpr + 2, lane, lane * 2 + 1);
        cu->write_vgpr(vgpr + 3, lane, lane * 2 + 2);
      }
      const auto store =
          rdna1::build_mubuf(rdna1::kBufferStoreDwordx2, {.offen = 1, .vdata = 2, .soffset = 128});
      memory.write32(pc, store[0]);
      memory.write32(pc + 4, store[1]);
      memory.write32(pc + 8, control.wait);
      memory.write32(pc + 12, 0xbefe0381u); // s_mov_b32 exec_lo, 1
      for (unsigned step = 0; step < 32 && wf->pc <= pc + 12; ++step) {
        ASSERT_TRUE(cu->step());
      }
      ASSERT_EQ(wf->pc, pc + 16);
      EXPECT_EQ(wf->exec(), 1u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), control.warnings);
      cu->flush_all();
      for (unsigned i = 0; i < 4; ++i) {
        EXPECT_EQ(memory.read32(data + 4 * i), control.exec && 4 * i < control.bytes ? i + 1 : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Rdna1NativeDsDrainReleasesIssuedScalarSources) {
  struct Case {
    uint32_t separator;
    bool active;
    unsigned warnings;
  };
  for (const Case control : {Case{0xbf800000u, true, 1}, // No wait.
                             Case{0xbf8c3f70u, true, 1}, // VMCNT(0) does not drain LDS.
                             Case{0xbf8cc07fu, true, 0}, // LGKMCNT(0) drains the issued DS request.
                             Case{0xbf8c0000u, true, 0}, // Full packed wait also drains VM_VSRC.
                             Case{0xbf8cc07fu, false, 1}}) { // Empty EXEC cannot prove a DS issue.
    SCOPED_TRACE(testing::Message()
                 << "separator=" << std::hex << control.separator << " active=" << control.active);
    GpuMemory memory("rdna1_ds_source_memory");
    L2Cache l2("rdna1_ds_source_l2");
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Rdna1;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    config.functional_quantum = 1;
    auto cu = ComputeUnitCore::create("rdna1_ds_source_cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    constexpr uint64_t pc = 0x4000;
    auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(control.active ? 3 : 0);
    wf->set_lds_size(256);
    const auto base = wf->vgpr_alloc().base;
    cu->write_vgpr(base, 0, 4);
    cu->write_vgpr(base, 1, 4);
    cu->lds().write32(4, 0x12345678);
    memory.write32(pc, 0xd8d80000u); // ds_read_b32 v2, v0.
    memory.write32(pc + 4, 0x02000000u);
    memory.write32(pc + 8, control.separator);
    memory.write32(pc + 12, 0xbefe0381u); // s_mov_b32 exec_lo, 1.
    for (unsigned step = 0; step < 32 && wf->pc <= pc + 12; ++step) {
      ASSERT_TRUE(cu->step());
    }
    ASSERT_EQ(wf->pc, pc + 16);
    EXPECT_EQ(wf->exec(), 1u);
    EXPECT_EQ(cu->read_vgpr(base + 2, 0), control.active ? 0x12345678u : 0u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), control.warnings);
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250FlatLoadUsesOtherWaveScratchWithoutReaderAllocation) {
  GpuMemory memory("gfx1250_cross_wave_scratch_memory");
  L2Cache l2("gfx1250_cross_wave_scratch_l2");
  l2.set_backing_memory(&memory);
  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(
      cu, "gfx1250_cross_wave_scratch_cu", config, &memory, &l2));
  constexpr uint64_t pc = 0x4000;
  const auto words =
      cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 8, .vaddr = 0});
  memory.load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, pc);
  auto *wf = cu->dispatch_wf(0, pc, 106, 32, 32);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->scratch_base(), 0u);
  constexpr uint64_t private_base = uint64_t{1} << 60;
  constexpr uint64_t backing = 0x8000;
  constexpr uint64_t target_lane = 17;
  constexpr uint64_t pointer = private_base + (target_lane << 52) + (backing >> 5);
  constexpr uint64_t ordinary = 0x9000;
  wf->set_apertures(0, 0, private_base, private_base + (uint64_t{1} << 57) - 1, true);
  wf->set_exec(3);
  memory.write32(backing + target_lane * 4, 0x12345678u);
  memory.write32(ordinary, 0xbeefcafeu);
  const auto base = wf->vgpr_alloc().base;
  cu->write_vgpr(base, 0, static_cast<uint32_t>(pointer));
  cu->write_vgpr(base + 1, 0, pointer >> 32);
  cu->write_vgpr(base, 1, ordinary);
  cu->write_vgpr(base + 1, 1, 0);
  for (unsigned step = 0; step < 16 && wf->pc == pc; ++step) {
    cu->step();
  }
  ASSERT_EQ(wf->pc, pc + words.size() * 4);
  EXPECT_EQ(cu->read_vgpr(base + 8, 0), 0x12345678u);
  EXPECT_EQ(cu->read_vgpr(base + 8, 1), 0xbeefcafeu);
}

TEST(MemoryWaitExecutionTest, Gfx1250StandaloneAqlScratchSelectorLoadsPrivateBacking) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
  // This VM has no KFD. Its CU still needs the device's private aperture before
  // the CP allocates scratch and dispatches a wave.
  constexpr uint64_t kScratch = 0x1'0000'0000ULL;
  constexpr uint32_t kPrivateValue = 0xcafe1234u;
  constexpr uint32_t kGlobalValue = 0xdeadbeefu;
  const std::array<uint8_t, 2048> empty{};
  sim.memory->load_image(empty.data(), empty.size(), kScratch);
  sim.memory->write32(kScratch, kPrivateValue);
  sim.memory->write32(kScratch >> 5, kGlobalValue);

  std::vector<uint32_t> code;
  // The 64-bit read of FLAT_SCRATCH_BASE_LO returns the complete pointer.
  append_instruction(code, cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 230, .sdst = 4}));
  append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 4, .vdst = 0}));
  append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 5, .vdst = 1}));
  append_instruction(
      code, cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 8, .vaddr = 0}));
  append_instruction(code, cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
  append_instruction(code, S_ENDPGM_GFX12);

  constexpr uint64_t kKernel = 0x10000;
  amdhsa::kernel_descriptor_t descriptor{};
  descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
  descriptor.private_segment_fixed_size = 16;
  descriptor.compute_pgm_rsrc1 = 1;
  sim.memory->load_image(reinterpret_cast<const uint8_t *>(&descriptor), sizeof(descriptor),
                         kKernel);
  sim.memory->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size() * 4,
                         kKernel + sizeof(descriptor));
  test::AqlQueue queue(sim.memory, sim.cp());
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  packet.setup = 1;
  packet.grid_size_x = packet.workgroup_size_x = 32;
  packet.grid_size_y = packet.grid_size_z = packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.kernel_object = kKernel;
  packet.private_segment_size = 16;
  queue.submit(packet);
  step_until_halted(*sim.engine, *sim.cu());

  ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
  const auto &wave = sim.snapshot->snapshots().front();
  constexpr uint64_t kPointer = kGfx1250PrivateApertureBase + (kScratch >> 5);
  EXPECT_EQ(wave.vgpr(0, 0), static_cast<uint32_t>(kPointer));
  EXPECT_EQ(wave.vgpr(1, 0), static_cast<uint32_t>(kPointer >> 32));
  EXPECT_EQ(wave.vgpr(8, 0), kPrivateValue);
  EXPECT_NE(wave.vgpr(8, 0), kGlobalValue);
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

TEST(MemoryWaitExecutionTest, GlobalInvalidateAdvancesTheOlderLoadWithFullOrEmptyExec) {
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
        if (arch == rocjitsu::IsaFamily::Rdna1) {
          state.wait(WaitCounterKind::VmVsrc, 0);
        }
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
          // SGPR 96 is outside the allocation. A nonempty wave with
          // an invalid scalar address issues no request on these targets.
          const bool invalid = exec && !legacy_cdna && scalar_mode == 2;
          const unsigned slots =
              invalid ? 0u
              : exec || arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
                      arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2
                  ? 1u
                  : 0u;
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

  void setup(rocjitsu::IsaFamily arch, bool replay = false, uint32_t allocated_vgprs = 32,
             bool scalar_invalidations = false) {
    ComputeUnitCore::Config config{};
    config.assume_gfx101x_scalar_invalidations = scalar_invalidations;
    config.arch = arch;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.xcnt_diagnostics = replay ? MemoryWaitDiagnostics::Warn : MemoryWaitDiagnostics::Off;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu, "memory_wait_ordering_cu",
                                                                    config, &memory, &l2));
    wf = cu->dispatch_wf(0, 0x100, 128, allocated_vgprs);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0b1111);
    wf->set_m0(0);
  }
  void track(Instruction &inst) {
    auto &state = wf->ensure_memory_wait_scoreboard();
    state.before(inst, cu->arch(), wf->exec(), wf);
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
  void direct_load(bool parameter, uint8_t vdst = 2) {
    switch (cu->arch()) {
    case rocjitsu::IsaFamily::Rdna3:
      return track(rdna3::build_ldsdir(
          parameter ? rdna3::kLdsParamLoadLdsdir : rdna3::kLdsDirectLoadLdsdir, {.vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna3_5:
      return track(rdna3_5::build_ldsdir(parameter ? rdna3_5::kLdsParamLoadLdsdir
                                                   : rdna3_5::kLdsDirectLoadLdsdir,
                                         {.vdst = vdst}));
    case rocjitsu::IsaFamily::Rdna4:
      return track(rdna4::build_vdsdir(
          parameter ? rdna4::kDsParamLoadVdsdir : rdna4::kDsDirectLoadVdsdir, {.vdst = vdst}));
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

TEST_F(MemoryWaitOrderingTest, Rdna4ScalarChecksIncludeWholeTuplesAndSpecialRegisters) {
  ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Rdna4));
  auto decoder = Decoder::create(cu->arch());
  auto &state = wf->ensure_memory_wait_scoreboard();
  const auto check = [&](const auto &words, RegisterRef pending, bool hazard) {
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    SCOPED_TRACE(decoded.value()->mnemonic());
    SCOPED_TRACE(pending.index);
    state.clear();
    bool reported = false;
    state.bind(0x200, &reported, [](void *p, const auto &) { *static_cast<bool *>(p) = true; });
    state.add(
        {state.issue(WaitCounterKind::Km, true), 0x100, ~0ull, pending, WaitCounterKind::Km, 0xf});
    if (pending.cls == RegClass::VGPR) {
      state.add({state.issue(WaitCounterKind::Km, true),
                 0x104,
                 ~0ull,
                 {RegClass::SGPR, 7, 1},
                 WaitCounterKind::Km,
                 0xf});
    }
    state.check_instruction(*decoded.value(), *wf);
    EXPECT_EQ(reported, hazard);
  };

  const auto add = rdna4::build_sop2(rdna4::kSAddNcU64, {.ssrc0 = 0, .ssrc1 = 2, .sdst = 8});
  check(add, {RegClass::SGPR, 3, 1}, true);
  check(add, {RegClass::SGPR, 9, 1}, true);
  check(add, {RegClass::SGPR, 4, 1}, false);
  const auto load = rdna4::build_smem(rdna4::kSLoadB96, {.sbase = 2, .sdata = 8, .soffset = 6});
  check(load, {RegClass::SGPR, 5, 1}, true);
  check(load, {RegClass::SGPR, 6, 1}, true);
  check(load, {RegClass::SGPR, 10, 1}, true);
  check(load, {RegClass::SGPR, 11, 1}, false);
  check(rdna4::build_sop2(rdna4::kSCselectB32), {RegClass::SCC, 0, 1}, true);
  check(rdna4::build_sop1(rdna4::kSMovB32, {.ssrc0 = 107}), {RegClass::VCC, 1, 1}, true);
  // A scalar miss must still check the vector operands and implicit EXEC read.
  const auto vadd = rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = 1, .vsrc1 = 2, .vdst = 4});
  check(vadd, {RegClass::SGPR, 1, 1}, true);
  check(vadd, {RegClass::EXEC, 0, 1}, true);
  check(vadd, {RegClass::VGPR, 2, 1}, true);
  check(vadd, {RegClass::VGPR, 4, 1}, true);
  check(vadd, {RegClass::VGPR, 3, 1}, false);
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

TEST_F(MemoryWaitOrderingTest, OrdinaryVgprFallbackUsesTheAccumulatorBoundary) {
  for (auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    for (uint32_t ordinary : {24u, 32u}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << int(arch) << '/' << ordinary << '/' << waited);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        wf->set_accum_offset(ordinary);
        lds_load(0);
        if (waited) {
          wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
        }
        // v23 is allocated in both layouts. v24 selects v0 only with the split.
        track(cdna3::build_vop1(cdna3::kVMovB32Vop1, {.src0 = 256 + 23, .vdst = 1}));
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        track(cdna3::build_vop1(cdna3::kVMovB32Vop1, {.src0 = 256 + 24, .vdst = 1}));
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), ordinary == 24 && !waited);
        wf->halt();
      }
    }
  }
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

TEST_F(MemoryWaitOrderingTest, DualCounterFlatRetiresTheOlderOppositeRoute) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool older_shared : {false, true}) {
      for (unsigned threshold : {3u, 4u}) {
        SCOPED_TRACE(testing::Message()
                     << arch << " older_shared=" << older_shared << " threshold=" << threshold);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, older_shared ? 0xf : 0);
        flat_load(2);
        set_test_flat_domains(*cu, *wf, older_shared ? 0 : 0xf);
        for (uint8_t reg = 3; reg < 6; ++reg) {
          flat_load(reg);
        }
        auto &state = *wf->memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 4u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 4u);
        state.wait(WaitCounterKind::Load, threshold);
        state.wait(WaitCounterKind::Ds, threshold);
        state.access({RegClass::VGPR, 2, 1}, 0xf, 0xf, false);
        // The explicit partial wait counts both positions even though an
        // unused route cannot supply a counter-capacity proof.
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), threshold == 4 ? 1u : 0u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx10FlatIssuesBothQueuePositionsWithEmptyExec) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    wf->set_exec(0);
    flat_load();
    auto &state = wf->ensure_memory_wait_scoreboard();
    EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
    EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
    state.access({RegClass::VGPR, 2, 1}, 0xf, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11FlatWithOnlyDsPendingMaySkipWhenExecIsEmpty) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool vm_busy : {false, true}) {
      for (bool active : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << " vm=" << vm_busy << " active=" << active);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, 0);
        lds_load(2);
        if (vm_busy) {
          track(std::array<uint32_t, 2>{0xdc520000, 0x080a0009}); // global_load_b32 v8,v9,s[10:11]
        }
        wf->set_exec(active);
        track(std::array<uint32_t, 2>{0xdc680000, 0x007c0503}); // flat_store_b32 v[3:4],v5
        auto &state = wf->ensure_memory_wait_scoreboard();
        const bool issued = active || vm_busy;
        EXPECT_EQ(state.outstanding(WaitCounterKind::Store), issued);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u + active);
        state.wait(WaitCounterKind::Ds, 1);
        state.access({RegClass::VGPR, 2, 1}, 1, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), !active);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11UnallocatedFlatResultCannotRetireNativeLdsLoad) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool full : {false, true}) {
      for (bool allocated : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << " full=" << full << " allocated=" << allocated);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        wf->set_exec(1);
        set_test_flat_domains(*cu, *wf, 0);
        lds_load(2);
        if (full) {
          for (unsigned younger = 0; younger < 62; ++younger) {
            lds_load(7);
          }
        }
        flat_load(allocated ? 8 : 32);
        auto &state = wf->ensure_memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), allocated);
        if (!full) {
          EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u + allocated);
          state.wait(WaitCounterKind::Load, 0);
          state.wait(WaitCounterKind::Ds, 1);
        }
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
        state.access({RegClass::VGPR, 2, 1}, 1, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), !allocated);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11GlobalFlatDoesNotProveLdsAdmission) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool active : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << " active=" << active);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      lds_load(2);
      for (unsigned younger = 0; younger < 62; ++younger) {
        lds_load(7);
      }
      wf->set_exec(active);
      track(std::array<uint32_t, 2>{0xdc680000, 0x007c0503}); // flat_store_b32 v[3:4],v5
      auto &state = wf->ensure_memory_wait_scoreboard();
      EXPECT_EQ(state.outstanding(WaitCounterKind::Store), active);
      state.access({RegClass::VGPR, 2, 1}, 1, 0xf, false);
      // An issued FLAT reserves the DS position before reading its address;
      // admission at a full counter retires the oldest native LDS result.
      // With empty EXEC and no VM work, the FLAT may skip its DS position.
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), active ? 0u : 1u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11UnusedFlatCreditDoesNotRetireLaterDsResult) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    lds_load(20);
    lds_load(21);
    for (unsigned younger = 0; younger < 61; ++younger) {
      lds_load(7);
    }
    set_test_flat_domains(*cu, *wf, 0);
    track(std::array<uint32_t, 2>{0xdc680000, 0x007c0503}); // global-route flat_store_b32
    lds_load(9); // Admission can complete the oldest of 63 actual LDS requests.
    auto &state = wf->ensure_memory_wait_scoreboard();
    state.access({RegClass::VGPR, 20, 1}, 1, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    state.access({RegClass::VGPR, 21, 1}, 1, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11ExplicitWaitCannotMaskUnusedFlatCredit) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool partial : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(partial);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      auto &state = wf->ensure_memory_wait_scoreboard();
      lds_load(9);
      if (!partial) {
        state.wait(WaitCounterKind::Ds, 0);
      }
      lds_load(20);
      set_test_flat_domains(*cu, *wf, 0);
      track(std::array<uint32_t, 2>{0xdc680000, 0x007c0500}); // flat_store_b32 v[0:1], v5
      if (partial) {
        state.wait(WaitCounterKind::Ds, 2); // Only v9 is complete.
      }
      for (unsigned younger = 0; younger < 62; ++younger) {
        lds_load(7);
      }
      // Exactly 63 eligible DS positions remain. The completed load cannot
      // supply the missing credit for the unused LDS route of the FLAT store.
      const auto pending_v20 = [&] {
        return std::ranges::any_of(state.events(), [](const auto &event) {
          return event.counter == WaitCounterKind::Ds && event.reg.cls == RegClass::VGPR &&
                 event.reg.index == 20;
        });
      };
      ASSERT_TRUE(pending_v20());
      lds_load(7);
      EXPECT_FALSE(pending_v20());
      state.access({RegClass::VGPR, 20, 1}, 1, 0xf, false);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, EmptyExecGfx11FlatStoreCannotCreditDsBehindAPendingLoad) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool pending : {false, true}) {
      for (uint32_t ds : {1u, 2u}) {
        SCOPED_TRACE(testing::Message() << arch << " pending=" << pending << " lgkm=" << ds);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, 0xf);
        if (pending) {
          flat_load(2);
        }
        wf->set_exec(0);
        const std::array<uint32_t, 2> store{0xdc680000, 0x007c0300}; // flat_store_b32 v[0:1],v3
        track(store);
        auto &state = wf->ensure_memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), pending);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Store), pending);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), pending ? 1u : 0u);
        state.wait(WaitCounterKind::Load, 0);
        state.wait(WaitCounterKind::Ds, ds);
        state.access({RegClass::VGPR, 2, 1}, 0xf, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), pending);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, ModeledBvhAloneCannotForceAnEmptyExecGfx12FlatIssue) {
  for (auto extra : {WaitCounterKind::Bvh, WaitCounterKind::Sample}) {
    SCOPED_TRACE(static_cast<unsigned>(extra));
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna4));
    auto &state = wf->ensure_memory_wait_scoreboard();
    state.issue(extra);
    wf->set_exec(0);
    track(rdna4::build_vflat(rdna4::kFlatStoreB32Vflat, {.saddr = 124, .vsrc = 3, .vaddr = 0}));
    EXPECT_EQ(state.outstanding(extra), 1u);
    EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 0u);
    EXPECT_EQ(state.outstanding(WaitCounterKind::Store), extra == WaitCounterKind::Sample);
    EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), extra == WaitCounterKind::Sample);
  }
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
  EXPECT_EQ(state.issue_snapshot().issued, previous.issued);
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

TEST_F(MemoryWaitOrderingTest, Gfx11ValuNeedsPendingResultsEvenInOtherLanes) {
  for (auto arch : {IsaFamily::Rdna2, IsaFamily::Rdna3, IsaFamily::Rdna3_5}) {
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    for (bool write : {false, true}) {
      // V_MOV_B32 v3, v2 or V_MOV_B32 v2, 0 uses the same VOP1 encoding.
      const auto words =
          rdna3::build_vop1(rdna3::kVMovB32Vop1,
                            {.src0 = uint16_t(write ? 128 : 258), .vdst = uint8_t(write ? 2 : 3)});
      auto move = Decoder::create(arch)->decode_window(words);
      ASSERT_TRUE(move.succeeded());
      for (auto counter : {WaitCounterKind::Ds, WaitCounterKind::Load}) {
        SCOPED_TRACE(static_cast<unsigned>(counter));
        for (bool drained : {false, true}) {
          for (unsigned exec : {0u, 1u, 2u}) {
            SCOPED_TRACE(std::format("arch={} write={} drained={} exec={}",
                                     static_cast<unsigned>(arch), write, drained, exec));
            state.clear();
            wf->set_exec(1);
            if (counter == WaitCounterKind::Ds) {
              lds_load();
            } else if (arch == IsaFamily::Rdna2) {
              track(rdna2::build_flat(rdna2::kFlatLoadDwordFlat,
                                      {.seg = 2, .saddr = 125, .vdst = 2}));
            } else {
              track(
                  rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.seg = 2, .saddr = 124, .vdst = 2}));
            }
            if (drained) {
              state.wait(counter, 0);
            }
            hazards.clear();
            state.bind(wf->pc, &hazards, [](void *ctx, const auto &hazard) {
              static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
            });
            wf->set_exec(exec);
            state.check_instruction(*move.value(), *wf);
            const bool expected = !drained && exec && (exec == 1 || arch != IsaFamily::Rdna2);
            ASSERT_EQ(hazards.size(), expected ? 1u : 0u);
            if (expected) {
              EXPECT_EQ(hazards[0].producer.counter, counter);
              EXPECT_EQ(hazards[0].producer.lanes, 1u);
              EXPECT_EQ(hazards[0].lanes, exec);
              EXPECT_EQ(hazards[0].write, write);
            }
          }
        }
      }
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

TEST_F(MemoryWaitOrderingTest, Gfx10SkippedExportDoesNotLockPackedSourceOrExec) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    wf->set_exec(1);
    wf->set_status_raw(wf->status_raw() | Wavefront::kStatusSkipExportMask);
    cu->set_shader_export_handler([](const Wavefront &, const ShaderExport &) {
      ADD_FAILURE() << "SKIP_EXPORT must suppress the packet";
    });
    const auto pc = wf->pc;
    const auto words = rdna1::build_exp({.en = 0xc, .compr = 1, .vsrc1 = 5});
    memory.write32(pc, words[0]);
    memory.write32(pc + 4, words[1]);
    memory.write32(pc + 8, rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 129, .vdst = 5})[0]);
    memory.write32(pc + 12, rdna1::build_sop1(rdna1::kSMovB32Sop1, {.ssrc0 = 131, .sdst = 126})[0]);
    cu->step();
    ASSERT_EQ(wf->pc, pc + 8);
    EXPECT_EQ(wf->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Exp), 0u);
    cu->step();
    cu->step();
    ASSERT_EQ(wf->pc, pc + 16);
    EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 5, 0), 1u);
    EXPECT_EQ(wf->exec(), 3u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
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
        // Both instructions take a STORE position, including an LDS-only FLAT.
        // If the older FLAT used only LDS, an outstanding younger GLOBAL at
        // threshold one does not prove the older translation completed. A
        // completed younger GLOBAL at threshold zero proves the full X prefix.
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

TEST(MemoryWaitExecutionTest, True16ValuWritesCheckPendingOtherHalfOnWideDependencyTargets) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("true16_valu_wait_memory");
    L2Cache l2("true16_valu_wait_l2");
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "true16_valu_wait_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32);
    ASSERT_NE(wf, nullptr);
    auto decoder = Decoder::create(arch);
    auto &state = wf->ensure_memory_wait_scoreboard();
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    auto report = [](void *context, const MemoryWaitScoreboard::Hazard &hazard) {
      static_cast<decltype(hazards) *>(context)->push_back(hazard);
    };
    for (uint8_t pending_bytes : {uint8_t{0x3}, uint8_t{0xc}, uint8_t{0xf}}) {
      for (bool destination_high : {false, true}) {
        for (bool waited : {false, true}) {
          for (bool active : {false, true}) {
            SCOPED_TRACE(pending_bytes);
            SCOPED_TRACE(destination_high);
            SCOPED_TRACE(waited);
            SCOPED_TRACE(active);
            const uint8_t destination = static_cast<uint8_t>(2 + (destination_high ? 128 : 0));
            const auto words = [&]() -> std::array<uint32_t, 1> {
              switch (arch) {
              case rocjitsu::IsaFamily::Rdna3:
                return rdna3::build_vop1(rdna3::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
              case rocjitsu::IsaFamily::Rdna3_5:
                return rdna3_5::build_vop1(rdna3_5::kVMovB16Vop1,
                                           {.src0 = 170, .vdst = destination});
              case rocjitsu::IsaFamily::Rdna4:
                return rdna4::build_vop1(rdna4::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
              case rocjitsu::IsaFamily::Cdna5:
                return cdna5::build_vop1(cdna5::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
              default:
                ADD_FAILURE() << "unexpected architecture";
                return {};
              }
            }();
            util::StringDiagnostic error;
            auto decoded = decoder->decode_window(words, 0, error.emitter());
            ASSERT_TRUE(decoded.succeeded()) << error.message();
            const auto *dst = decoded.value()->dst_operand(0);
            ASSERT_NE(dst, nullptr);
            ASSERT_EQ(dst->register_byte_mask(), destination_high ? 0xc : 0x3);
            state.clear();
            hazards.clear();
            wf->set_exec(active ? 1 : 0);
            state.add({state.issue(WaitCounterKind::Ds),
                       0x100,
                       1,
                       {RegClass::VGPR, 2, 1},
                       WaitCounterKind::Ds,
                       pending_bytes});
            if (waited) {
              state.wait(WaitCounterKind::Ds, 0);
            }
            // Observe full-width producers past their first report so a
            // duplicate diagnostic for the preserved half is visible too.
            state.bind(0x200, &hazards, report, pending_bytes == 0xf ? &*decoded.value() : nullptr);
            state.check_instruction(*decoded.value(), *wf);
            EXPECT_EQ(hazards.size(), active && !waited ? 1u : 0u);
            if (!hazards.empty()) {
              EXPECT_EQ(hazards.front().producer.reg, (RegisterRef{RegClass::VGPR, 2, 1}));
              EXPECT_EQ(hazards.front().producer.counter, WaitCounterKind::Ds);
              EXPECT_EQ(hazards.front().required_wait, 0u);
              EXPECT_EQ(hazards.front().write, (pending_bytes & dst->register_byte_mask()) != 0);
            }
          }
        }
      }
    }
    for (bool alias : {false, true}) {
      // V_CNDMASK_B16 {v5,v7}.h, 0, v7.h, vcc_lo. Only lane 0 reads
      // the source. Both active lanes preserve the low destination half.
      const std::array<uint32_t, 2> words{alias ? 0xd65d5007u : 0xd65d5005u, 0x01aa0e80u};
      util::StringDiagnostic error;
      auto decoded = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      for (bool high : {false, true}) {
        SCOPED_TRACE(alias);
        SCOPED_TRACE(high);
        state.clear();
        hazards.clear();
        wf->set_exec(3);
        wf->set_vcc_raw(1);
        state.add({state.issue(WaitCounterKind::Load),
                   0x100,
                   3,
                   {RegClass::VGPR, 7, 1},
                   WaitCounterKind::Load,
                   static_cast<uint8_t>(high ? 0xc : 0x3)});
        state.bind(0x200, &hazards, report);
        state.check_instruction(*decoded.value(), *wf);
        ASSERT_EQ(hazards.size(), high || alias ? 1u : 0u);
        if (!hazards.empty()) {
          EXPECT_FALSE(hazards.front().write);
          EXPECT_EQ(hazards.front().lanes, high ? 1u : 3u);
        }
      }
    }
    // The other-half probe must not turn a pending asynchronous source read
    // into a result dependency. The decoded write still protects a matching
    // half from the real source-read hazard.
    for (bool destination_high : {false, true}) {
      for (bool source_high : {false, true}) {
        for (bool expert_source : {false, true}) {
          SCOPED_TRACE(destination_high);
          SCOPED_TRACE(source_high);
          SCOPED_TRACE(expert_source);
          const uint8_t destination = static_cast<uint8_t>(2 + (destination_high ? 128 : 0));
          const auto words = [&]() -> std::array<uint32_t, 1> {
            switch (arch) {
            case rocjitsu::IsaFamily::Rdna3:
              return rdna3::build_vop1(rdna3::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
            case rocjitsu::IsaFamily::Rdna3_5:
              return rdna3_5::build_vop1(rdna3_5::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
            case rocjitsu::IsaFamily::Rdna4:
              return rdna4::build_vop1(rdna4::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
            case rocjitsu::IsaFamily::Cdna5:
              return cdna5::build_vop1(cdna5::kVMovB16Vop1, {.src0 = 170, .vdst = destination});
            default:
              ADD_FAILURE() << "unexpected architecture";
              return {};
            }
          }();
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          state.clear();
          hazards.clear();
          wf->set_exec(1);
          const auto counter = expert_source ? WaitCounterKind::VmVsrc : WaitCounterKind::X;
          MemoryWaitScoreboard::Event pending{
              state.issue(counter),   0x100,   1,
              {RegClass::VGPR, 2, 1}, counter, source_high ? uint8_t{0xc} : uint8_t{0x3}};
          if (!expert_source) {
            pending.async_replay_source = true;
          }
          state.add(pending);
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(hazards.size(), source_high == destination_high ? 1u : 0u);
          if (!hazards.empty()) {
            EXPECT_TRUE(hazards.front().write);
          }
        }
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

TEST(MemoryWaitExecutionTest, NamedBarrierLeaveReturnsSccThroughKmcnt) {
  for (bool wait : {false, true}) {
    SCOPED_TRACE(wait);
    const std::array code{
        0xbefd00ffu,                      // s_mov_b32 m0, literal
        0x00020001u,                      // two members of named barrier 1
        0xbe80517du,                      // s_barrier_init m0
        0xbe805281u,                      // s_barrier_join 1
        0xbe804ec1u,                      // s_barrier_signal -1
        0xbf94ffffu,                      // s_barrier_wait -1
        0xbf950000u,                      // s_barrier_leave
        wait ? 0xbfc70000u : 0xbfc60000u, // s_wait_kmcnt 0 or s_wait_dscnt 0
        0x98048081u,                      // s_cselect_b32 s4, 1, 0
        0xbfb00000u,                      // s_endpgm
    };
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(memory_wait_test_config()));
    const auto kernel = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false,
                                         false, false, 0, 0, 0, 0, 0, /*named_barrier_blocks=*/1);
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel, 64, 64);
    step_until_halted(*sim.engine, *sim.cu());
    const auto &waves = sim.snapshot->snapshots();
    ASSERT_EQ(waves.size(), 2u);
    EXPECT_EQ(waves[0].sgpr(4) + waves[1].sgpr(4), 1u);
    EXPECT_EQ(sim.cu()->memory_wait_diagnostic_count(), wait ? 0u : 2u);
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

TEST(MemoryWaitExecutionTest, OutOfRangeVopdSourceUsesModuloFourRegister) {
  // Y reads encoded v10 with only v0-v7 allocated. VOPD selects v2, not v0.
  // v_dual_mov_b32 v3, s3 :: v_dual_add_nc_u32 v4, s1, v10
  const uint32_t words[] = {0xca200003u, 0x03041401u};
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned source_bank : {0u, 2u}) {
      for (uint16_t pending_reg : {0u, 2u}) {
        if (source_bank && arch != rocjitsu::IsaFamily::Cdna5) {
          continue;
        }
        SCOPED_TRACE(std::format("arch={} source_bank={} pending=v{}", static_cast<unsigned>(arch),
                                 source_bank, pending_reg));
        GpuMemory memory("vopd_modulo_memory");
        L2Cache l2("vopd_modulo_l2");
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 32;
        config.lds_size_kb = 64;
        std::unique_ptr<ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            rocjitsu::test::initialize_compute_unit(cu, "vopd_modulo_cu", config, &memory, &l2));
        auto *wf = cu->dispatch_wf(0, 0x200, 128, 8, 32);
        ASSERT_NE(wf, nullptr);
        ASSERT_EQ(wf->num_vgprs(), 8u);
        wf->set_exec(1);
        wf->set_vgpr_msb_mode(static_cast<uint8_t>(source_bank << 2));
        cu->write_vgpr(wf->vgpr_alloc().base, 0, 29);
        cu->write_vgpr(wf->vgpr_alloc().base + 2, 0, 17);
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
        auto &inst = *decoded.value();
        state.check_instruction(inst, *wf);
        inst.execute(inst, wf);
        EXPECT_EQ(hazards.size(), pending_reg == 2 ? 1u : 0u);
        EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 4, 0), 17u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, VopdMoveChecksOnlyItsConsumedSources) {
  // v_dual_mov_b32 v3, s3 :: v_dual_add_nc_u32 v2, s1, v6
  const uint32_t words[] = {0xca200003u, 0x03020c01u};
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (uint16_t pending_reg : {0, 2, 3, 6}) {
      for (uint8_t pending_bytes : {uint8_t{0x3}, uint8_t{0xc}}) {
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(pending_reg);
        SCOPED_TRACE(pending_bytes);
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
                   pending_bytes});
        auto decoder = Decoder::create(arch);
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        {
          auto &inst = *decoded.value();
          state.check_instruction(inst, *wf);
          inst.execute(inst, wf);
        }
        EXPECT_EQ(hazards.size(), pending_reg == 0 ? 0u : 1u);
        if (!hazards.empty()) {
          EXPECT_EQ(hazards.front().write, pending_reg != 6);
        }
        EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 2, 0), 17u);
      }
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

TEST(MemoryWaitExecutionTest, Gfx1150FlatStoreCreditsLdsBeforeUsingAFlatLoad) {
  constexpr uint64_t pc = 0x4000;
  constexpr uint64_t shared = uint64_t{2} << 32;
  constexpr uint32_t global = 0x8000;
  for (uint32_t ds : {1u, 2u}) {
    SCOPED_TRACE(ds);
    GpuMemory memory("flat_pair_memory");
    L2Cache l2("flat_pair_l2");
    l2.set_backing_memory(&memory);
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Rdna3_5;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 96;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    config.functional_quantum = 1;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "flat_pair_cu", config, &memory, &l2));
    cu->set_apertures(shared, shared + UINT32_MAX, 0, 0);
    auto *wf = cu->dispatch_wf(0, pc, 96, 32, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    wf->set_lds_size(256);
    cu->lds().write32(4, 0x12345678);
    const auto base = wf->vgpr_alloc().base;
    cu->write_vgpr(base, 0, 4);
    cu->write_vgpr(base + 1, 0, 2);
    cu->write_vgpr(base + 3, 0, 0x1234);
    cu->write_vgpr(base + 4, 0, global);
    const uint32_t words[] = {0xdc500000,
                              0x027c0000, // flat_load_b32 v2,v[0:1] (LDS)
                              0xdc680000,
                              0x007c0304,             // flat_store_b32 v[4:5],v3 (global)
                              0xbf890007 | (ds << 4), // s_waitcnt vmcnt(0) lgkmcnt(ds)
                              0xdc680000,
                              0x007c0204,  // flat_store_b32 v[4:5],v2 (consume LDS result)
                              0xbfb00000}; // s_endpgm
    for (unsigned i = 0; i < std::size(words); ++i) {
      memory.write32(pc + i * 4, words[i]);
    }
    const uint64_t end = pc + sizeof(words) - 4;
    for (unsigned tick = 0; wf->pc < end && tick < 128; ++tick) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, end);
    EXPECT_EQ(cu->read_vgpr(base + 2, 0), 0x12345678u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), ds == 2);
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
        for (auto [data_base, allocated] :
             {std::pair{32u, 256u}, std::pair{240u, 256u}, std::pair{16u, 32u}}) {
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
            auto *wf = cu->dispatch_wf(0, 0x100, 128, allocated, 32);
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
              const bool selected = ((mask >> word) & 1u) && data_base + word < allocated;
              EXPECT_EQ(after - before, selected) << "word=" << word;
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
    uint32_t allocated = 256;
  };
  constexpr Case cases[] = {{32, 1, 32, true},
                            {32, 1, 33, false},
                            {240, 1, 240, true},
                            {240, 1, 241, false},
                            {240, 1, 0, false},
                            {240, 0x10000, 0, true},
                            {240, 0x10000, 240, false},
                            {240, 0xffffffff, 0, true},
                            {240, 0xffffffff, 255, true},
                            {240, 0, 0, false},
                            // v32 has physical backing but is outside the wave's allocation.
                            {16, 1, 0, false, 32},
                            {16, 1, 16, true, 32},
                            {16, 0x10000, 0, true, 32},
                            {16, 0x10000, 16, false, 32},
                            {16, 0x10001, 0, true, 32},
                            {16, 0x10001, 16, true, 32}};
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
        auto *wave = cu->dispatch_wf(1, 0x100, 128, c.allocated, 32);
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
          EXPECT_EQ(captured, 0x12340000u + (c.source + word < c.allocated ? c.source + word : 0));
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

TEST(XcntExecutionTest, PartialStoreProtectsItsAllocatedWordsAndVgprZero) {
  GpuMemory memory("partial_store_memory");
  L2Cache l2("partial_store_l2");
  ComputeUnitCore::Config config{};
  config.arch = IsaFamily::Cdna5;
  config.xcnt_diagnostics = MemoryWaitDiagnostics::Warn;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 96;
  config.vgprs_per_wf = 128;
  std::unique_ptr<ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "partial_store_cu", config, &memory, &l2));
  auto *wf = cu->dispatch_wf(0, 0x100, 96, 32, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  wf->set_mode_raw(1u << 25);
  auto &state = wf->ensure_memory_wait_scoreboard();
  auto decoder = Decoder::create(config.arch);
  util::StringDiagnostic error;
  // global_store_b96 v2, v[30:32], s[4:5] reads v30, v31 and v0.
  constexpr std::array store_words{0xee070004u, 0x0f000000u, 2u};
  auto store = decoder->decode_window(store_words, 0, error.emitter());
  ASSERT_TRUE(store.succeeded()) << error.message();
  for (uint8_t dest : {0, 1, 30, 31}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << int(dest) << '/' << waited);
      state.clear();
      cu->track_memory_wait(*store.value(), *wf);
      ASSERT_EQ(state.outstanding(WaitCounterKind::X), 1u);
      if (waited) {
        state.wait(WaitCounterKind::X, 0);
      }
      const auto words = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = dest});
      auto overwrite = decoder->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(overwrite.succeeded()) << error.message();
      const auto previous = cu->xcnt_diagnostic_count();
      state.check_instruction(*overwrite.value(), *wf);
      EXPECT_EQ(cu->xcnt_diagnostic_count() - previous, !waited && dest != 1);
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

TEST(XcntExecutionTest, RejectedResultKeepsItsPositionWithoutReadingExec) {
  for (bool empty : {false, true}) {
    for (bool rejected : {false, true}) {
      for (uint16_t wait : {0, 1, 2}) {
        SCOPED_TRACE(empty);
        SCOPED_TRACE(rejected);
        SCOPED_TRACE(wait);
        std::vector<uint32_t> code;
        enable_multi_group_replay(code);
        append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
        append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                                      {.saddr = 0, .vsrc = 0, .vaddr = 0}));
        if (empty) {
          // This diagnoses the store's EXEC dependency and clears its mask.
          append_instruction(code,
                             cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 126}));
        }
        const uint8_t result = rejected ? 32 : 2;
        append_instruction(code, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                      {.saddr = 0, .vdst = result, .vaddr = 0}));
        append_instruction(code, cdna5::build_sopp(cdna5::kSWaitXcntSopp, {.simm16 = wait}));
        append_instruction(code,
                           cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 129, .sdst = 126}));
        const auto counts = run_xcnt_kernel(code);
        ASSERT_TRUE(counts.succeeded());
        // The store's first EXEC overwrite is reported only once.
        const bool pending = wait && (!rejected || (!empty && wait == 2));
        EXPECT_EQ(counts.value(), (std::array<uint64_t, 2>{uint64_t{empty} + pending, 0}));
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

void check_vector_footprints(rocjitsu::IsaFamily arch, unsigned wave_size, unsigned num_vgprs,
                             const std::vector<std::vector<uint32_t>> &cases, uint32_t m0 = 0,
                             uint8_t msb = 0,
                             const std::function<void(Wavefront &)> &prepare = {}) {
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
      // The observer records logical execution bytes. On these targets a
      // true16 VALU write also depends on a pending memory result in the
      // preserved half of its physical VGPR. Model that extra result check
      // separately; a pending asynchronous source still uses only the
      // observed write footprint below.
      std::array<std::array<uint64_t, 4>, 1024> preserved_result{};
      const bool wide_d16_dependency =
          arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
          arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
      if (wide_d16_dependency && (inst.flags() & VALU)) {
        const RegisterAccess registers(*wf);
        for (int i = 0; i < inst.num_dst_operands(); ++i) {
          const Operand *dst = inst.dst_operand(i);
          if (!dst || dst->size_bits() != 16) {
            continue;
          }
          const uint8_t selected = dst->register_byte_mask();
          if (selected != 0x3 && selected != 0xc) {
            continue;
          }
          const auto reg = registers.destination_register(*dst);
          if (!reg || reg->cls != RegClass::VGPR || reg->width != 1 || reg->index >= num_vgprs) {
            continue;
          }
          uint64_t written_lanes = 0;
          for (unsigned byte = 0; byte < 4; ++byte) {
            if (selected & (1u << byte)) {
              written_lanes |= expected[reg->index].write[byte];
            }
          }
          for (unsigned byte = 0; byte < 4; ++byte) {
            if (!(selected & (1u << byte))) {
              preserved_result[reg->index][byte] |= written_lanes;
            }
          }
        }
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
              const auto logical_lanes =
                  expected[reg].write[byte] | (replay ? 0 : expected[reg].read[byte]);
              const auto lanes = logical_lanes | (replay ? 0 : preserved_result[reg][byte]);
              const bool hazard = lanes & (uint64_t{1} << lane);
              if ((reports != 0) != hazard) {
                ADD_FAILURE() << "v" << reg << " lane=" << lane << " byte=" << byte
                              << " replay=" << replay << " expected=" << hazard
                              << " logical=" << bool(logical_lanes & (uint64_t{1} << lane))
                              << " preserved="
                              << bool(preserved_result[reg][byte] & (uint64_t{1} << lane))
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

enum class AllocatedRead {
  Lane,
  FirstLane,
  Move,
  Add,
  DoubleAdd,
  StorePair,
  StoreTriple,
  StoreAddtid,
  LoadAddress,
  StoreAddress
};

void check_allocation_fallback(std::initializer_list<AllocatedRead> operations) {
  for (auto arch : {IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    const bool gfx11 = arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna3_5;
    for (uint32_t count : {32u, 128u}) {
      for (const auto op : operations) {
        for (bool waited : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << int(arch) << '/' << count << '/' << int(op) << '/' << waited);
          GpuMemory memory("memory");
          L2Cache l2("l2");
          l2.set_backing_memory(&memory);
          ComputeUnitCore::Config config{};
          config.arch = arch;
          config.num_wf_slots = 1;
          config.sgprs_per_wf = 106;
          config.vgprs_per_wf = 128;
          config.lds_size_kb = 64;
          config.functional_quantum = 1;
          config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
          auto cu = ComputeUnitCore::create("valu_read", config, &memory, &l2);
          ASSERT_NE(cu, nullptr);
          constexpr uint64_t pc = 0x4000;
          auto *wf = cu->dispatch_wf(0, pc, 106, count, 32);
          ASSERT_NE(wf, nullptr);
          wf->set_exec(2); // Lane 1 is the first active lane.
          const auto sgprs = wf->sgpr_alloc().base;
          const auto vgprs = wf->vgpr_alloc().base;
          cu->write_sgpr(sgprs, 0x2000);
          cu->write_sgpr(sgprs + 1, 0);
          cu->write_sgpr(sgprs + 4, 0x3000);
          cu->write_sgpr(sgprs + 5, 0);
          cu->write_vgpr(vgprs + 30, 1, 0xffu);
          cu->write_vgpr(vgprs + 31, 1, 0xabcdu);
          cu->write_vgpr(vgprs + 2, 1, 0);
          cu->write_vgpr(vgprs + 1, 1, 0x40000000u); // High word of a finite double.
          const bool address =
              op == AllocatedRead::LoadAddress || op == AllocatedRead::StoreAddress;
          if (count == 128) {
            cu->write_vgpr(vgprs + 32, 1, 0xd00du);
            cu->write_vgpr(vgprs + 124, 1, address ? 0x90 : 0xd00d);
            cu->write_vgpr(vgprs + 125, 1, 0x40100000u);
          }
          memory.write32(0x2000, address ? 0x80 : 0xcafe);
          // global_load_b32 v0, v2, s[0:1]
          auto program = gfx11 ? std::vector<uint32_t>{0xdc520000u, 2u}
                               : std::vector<uint32_t>{0xee050000u, 0u, 2u};
          if (waited) {
            program.push_back(gfx11 ? 0xbf890000u : 0xbfc00000u); // s_waitcnt 0 / s_wait_loadcnt 0
          }
          switch (op) {
          case AllocatedRead::Lane:
            program.insert(program.end(),
                           {0xd760000du, 0x0201037cu}); // v_readlane_b32 s13, v124, 1
            break;
          case AllocatedRead::FirstLane:
            program.push_back(0x7e1a057cu); // v_readfirstlane_b32 s13, v124
            break;
          case AllocatedRead::Move:
            program.push_back(0x7e06037cu); // v_mov_b32 v3, v124
            break;
          case AllocatedRead::Add:
            program.push_back(0x4a06f881u); // v_add_nc_u32 v3, 1, v124
            break;
          case AllocatedRead::StorePair:
            // global_store_b64 v2, v[124:125], s[4:5]
            if (gfx11) {
              program.insert(program.end(), {0xdc6e0000u, 0x00047c02u});
            } else {
              program.insert(program.end(), {0xee06c004u, 0x3e000000u, 2u});
            }
            break;
          case AllocatedRead::StoreTriple:
            // global_store_b96 v2, v[30:32], s[4:5]
            if (gfx11) {
              program.insert(program.end(), {0xdc720000u, 0x00041e02u});
            } else {
              program.insert(program.end(), {0xee070004u, 0x0f000000u, 2u});
            }
            break;
          case AllocatedRead::StoreAddtid:
            // global_store_addtid_b32 v124, s[4:5] has data in source 0.
            if (gfx11) {
              program.insert(program.end(), {0xdca60000u, 0x00047c00u});
            } else {
              program.insert(program.end(), {0xee0a4004u, 0x3e000000u, 0u});
            }
            break;
          case AllocatedRead::LoadAddress:
            // global_load_b32 v3, v124, s[4:5] has a vector offset in source 0.
            memory.write32(0x3080, 0xcafe);
            memory.write32(0x3090, 0xd00d);
            if (gfx11) {
              program.insert(program.end(), {0xdc520000u, 0x0304007cu});
            } else {
              program.insert(program.end(), {0xee050004u, 3u, 124u});
            }
            program.push_back(gfx11 ? 0xbf890000u : 0xbfc00000u);
            break;
          case AllocatedRead::StoreAddress:
            // global_store_b32 v124, v124, s[4:5] uses the same VGPR for offset and data.
            if (gfx11) {
              program.insert(program.end(), {0xdc6a0000u, 0x00047c7cu});
            } else {
              program.insert(program.end(), {0xee068004u, 0x3e000000u, 124u});
            }
            break;
          case AllocatedRead::DoubleAdd:
            // v_add_f64 v[4:5], 0, v[124:125]
            program.insert(program.end(), {gfx11 ? 0xd7270004u : 0xd5020004u, 0x0202f880u});
            break;
          }
          const auto end = pc + program.size() * sizeof(uint32_t);
          program.push_back(0xbfb00000u); // s_endpgm
          memory.load_image(reinterpret_cast<const uint8_t *>(program.data()),
                            program.size() * sizeof(uint32_t), pc);
          for (unsigned i = 0; i < 64 && wf->pc != end; ++i) {
            cu->step();
          }
          ASSERT_EQ(wf->pc, end);
          const uint32_t low = count == 32 ? 0xcafeu : 0xd00du;
          if (op == AllocatedRead::Lane || op == AllocatedRead::FirstLane) {
            EXPECT_EQ(cu->read_sgpr(sgprs + 13), low);
          } else if (op == AllocatedRead::StorePair) {
            EXPECT_EQ(memory.read32(0x3000), low);
            EXPECT_EQ(memory.read32(0x3004), count == 32 ? low : 0x40100000u);
          } else if (op == AllocatedRead::StoreTriple) {
            EXPECT_EQ(memory.read32(0x3000), 0xffu);
            EXPECT_EQ(memory.read32(0x3004), 0xabcdu);
            EXPECT_EQ(memory.read32(0x3008), low);
          } else if (op == AllocatedRead::StoreAddtid) {
            EXPECT_EQ(memory.read32(0x3004), low); // Lane 1.
          } else if (op == AllocatedRead::StoreAddress) {
            const uint32_t offset = count == 32 ? 0x80u : 0x90u;
            EXPECT_EQ(memory.read32(0x3000 + offset), offset);
          } else if (op == AllocatedRead::DoubleAdd) {
            EXPECT_EQ(cu->read_vgpr(vgprs + 4, 1), low);
            EXPECT_EQ(cu->read_vgpr(vgprs + 5, 1), count == 32 ? 0x40000000u : 0x40100000u);
          } else {
            EXPECT_EQ(cu->read_vgpr(vgprs + 3, 1), low + unsigned(op == AllocatedRead::Add));
          }
          EXPECT_EQ(cu->memory_wait_diagnostic_count(), count == 32 && !waited);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, LaneReadsOutsideTheAllocationConsumeVgprZero) {
  check_allocation_fallback({AllocatedRead::Lane, AllocatedRead::FirstLane});
}

TEST(MemoryWaitExecutionTest, ValuReadsOutsideTheAllocationSelectATupleAtVgprZero) {
  check_allocation_fallback({AllocatedRead::Move, AllocatedRead::Add, AllocatedRead::DoubleAdd});
}

TEST(MemoryWaitExecutionTest, StoresOutsideTheAllocationSelectVgprZeroPerWord) {
  check_allocation_fallback(
      {AllocatedRead::StorePair, AllocatedRead::StoreTriple, AllocatedRead::StoreAddtid});
}

TEST(MemoryWaitExecutionTest, GlobalOffsetOutsideTheAllocationConsumesVgprZero) {
  check_allocation_fallback({AllocatedRead::LoadAddress, AllocatedRead::StoreAddress});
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

// A discarded VALU must preserve the load for the later independent read.
void check_valu_allocation(IsaFamily arch, uint32_t op, uint32_t loaded, uint32_t bank = 0,
                           std::optional<uint32_t> copy_dst = std::nullopt) {
  const bool gfx11 = arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna3_5;
  const uint32_t capacity = bank ? 512u : 128u;
  for (uint32_t allocated : {32u, capacity}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << int(arch) << '/' << op << '/' << bank << '/' << allocated << '/' << waited);
      GpuMemory memory("swap_load");
      L2Cache l2("swap_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.arch = arch;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 96;
      config.vgprs_per_wf = capacity;
      config.functional_quantum = 1;
      std::unique_ptr<ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "swap_cu", config, &memory, &l2));
      auto *wf = cu->dispatch_wf(0, 0x100, 96, allocated, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(0x10001);
      cu->write_sgpr(wf->sgpr_alloc().base, 0x2000);
      memory.write32(0x2000, 42);
      uint64_t pc = 0x100;
      auto emit = [&](uint32_t word) {
        memory.write32(pc, word);
        pc += 4;
      };
      // global_load_b32 v{loaded}, v2, s[0:1]
      if (gfx11) {
        emit(0xdc520000);
        emit((loaded << 24) | 2);
      } else {
        emit(0xee050000);
        emit(loaded);
        emit(2);
      }
      if (waited) {
        emit(gfx11 ? 0xbf890000u : 0xbfc00000u); // s_waitcnt 0 or s_wait_loadcnt 0
      }
      if (bank) {
        emit(0xbf860000 | bank); // s_set_vgpr_msb
      }
      emit(op);
      const uint64_t after_valu = pc;
      if (bank) {
        emit(0xbf860000); // s_set_vgpr_msb 0
      }
      emit(0x7e060300 | loaded); // v_mov_b32 v3, v{loaded}
      memory.write32(pc, 0xbfb00000);
      for (int i = 0; i < 32 && wf->pc != after_valu; ++i) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, after_valu);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), !waited && allocated == capacity);
      for (int i = 0; i < 32 && wf->pc != pc; ++i) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, pc);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), !waited);
      EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 3, loaded ? 0 : 16),
                copy_dst || allocated == 32 ? 42u : 0u);
      if (copy_dst) {
        EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + *copy_dst, 0),
                  allocated == capacity ? 42u : 0u);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, UnallocatedPermlaneSwapPreservesPendingLoad) {
  // v_permlane16_swap_b32 v0, v1. Bank the first or second destination.
  check_valu_allocation(IsaFamily::Cdna5, 0x7e009301, 1, 0x40);
  check_valu_allocation(IsaFamily::Cdna5, 0x7e009301, 0, 0x01);
}

TEST(MemoryWaitExecutionTest, UnallocatedSwapPreservesPendingLoad) {
  for (auto arch : {IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    for (uint32_t swap : {0x7e02cb7cu, 0x7ef8cb01u,    // v_swap_b32 v1, v124 and reverse
                          0x7e02cdfcu, 0x7ff8cd01u}) { // v_swap_b16 v1.l, v124.h and reverse
      check_valu_allocation(arch, swap, 1);
    }
  }
}

TEST(MemoryWaitExecutionTest, UnallocatedValuDestinationPreservesPendingLoad) {
  for (auto arch : {IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    check_valu_allocation(arch, 0x7ef80301, 1, 0, 124); // v_mov_b32 v124, v1
    check_valu_allocation(arch, 0x4af80280, 1, 0, 124); // v_add_nc_u32 v124, 0, v1
  }
  // A valid first word does not make a partially allocated tuple writable.
  check_valu_allocation(IsaFamily::Rdna4, 0x3e3e0280, 1, 0,
                        31); // v_lshlrev_b64 v[31:32], 0, v[1:2]
  check_valu_allocation(IsaFamily::Cdna5, 0x7e000301, 1, 0x40, 256); // v_mov_b32 v256, v1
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
  for (unsigned lanes : {32u, 64u}) {
    check_vector_footprints(rocjitsu::IsaFamily::Rdna4, lanes, 16, {words});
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

TEST(MemoryWaitExecutionTest, ModernVectorBufferTypeSuppressesWritebackAndCompletionProof) {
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
          // The functional pipeline may acquire and retire a counter, but
          // descriptor mismatch is not a proven younger completion position.
          EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Load), unsigned(writes));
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
  wf->set_apertures(3ull << 32, 4ull << 32, 5ull << 32, 6ull << 32, /*override_launch=*/true);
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

TEST(MemoryWaitFootprintTest, PackedFmaDirectPairMatchesExecutionAndIndexedFallback) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                          rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5}) {
    std::vector<uint32_t> words;
    auto append = [&](const auto &encoding) { words.assign(encoding.begin(), encoding.end()); };
    switch (arch) {
    case rocjitsu::IsaFamily::Cdna2:
      append(cdna2::build_vop3p(cdna2::kVPkFmaF32Vop3p,
                                {.vdst = 8, .src0 = 258, .src1 = 260, .src2 = 262}));
      break;
    case rocjitsu::IsaFamily::Cdna3:
      append(cdna3::build_vop3p(cdna3::kVPkFmaF32Vop3p,
                                {.vdst = 8, .src0 = 258, .src1 = 260, .src2 = 262}));
      break;
    case rocjitsu::IsaFamily::Cdna4:
      append(cdna4::build_vop3p(cdna4::kVPkFmaF32Vop3p,
                                {.vdst = 8, .src0 = 258, .src1 = 260, .src2 = 262}));
      break;
    case rocjitsu::IsaFamily::Cdna5:
      append(cdna5::build_vop3p(cdna5::kVPkFmaF32Vop3p,
                                {.vdst = 8, .src0 = 258, .src1 = 260, .src2 = 262}));
      break;
    default:
      FAIL() << "unexpected architecture";
    }
    auto decoder = Decoder::create(arch);
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    const auto &inst = *decoded.value();
    ASSERT_TRUE(inst.flags() & DIRECT_REGISTER_ACCESSES);
    ASSERT_EQ(inst.num_dst_operands(), 1);
    ASSERT_EQ(inst.num_src_operands(), 3);
    EXPECT_EQ(inst.dst_operand(0)->size_bits(), 64);
    EXPECT_EQ(inst.dst_operand(0)->register_byte_mask(), 0xf);
    EXPECT_FALSE(inst.dst_operand(0)->preserve_unwritten_bytes());
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      EXPECT_EQ(inst.src_operand(i)->size_bits(), 64);
    }
    const unsigned wave_size = arch == rocjitsu::IsaFamily::Cdna5 ? 32 : 64;
    check_vector_footprints(arch, wave_size, 32, {words});
    if (arch == rocjitsu::IsaFamily::Cdna5) {
      // The direct prefilter must resolve the destination's high VGPR bank.
      check_vector_footprints(arch, 32, 320, {words}, 0, 0x40);
    } else {
      // The direct prefilter must defer to the indexed register checker.
      check_vector_footprints(
          arch, wave_size, 32, {words}, (1u << 12) | 8u, 0,
          [](Wavefront &wave) { wave.set_mode_raw(wave.mode_raw() | Wavefront::GPR_IDX_EN_BIT); });
    }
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

TEST(MemoryWaitExecutionTest, UnallocatedGlobalAndScratchD16LoadsSkipAddressReads) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    GpuMemory memory("nullified_d16_memory");
    L2Cache l2("nullified_d16_l2");
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "nullified_d16_cu", config, &memory, &l2));
    auto *wf = cu->dispatch_wf(0, 0x100, 128, 32, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    wf->set_scratch_base(0x400000);
    wf->set_scratch_lane_size(256);
    ASSERT_EQ(wf->vgpr_alloc().count, 32u);
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto observer = std::make_unique<MemoryWaitFootprintObserver>();
    auto *observed = observer.get();
    group->add(std::move(observer));
    cu->set_plugin_group(group);
    group->onInit();
    auto decoder = Decoder::create(arch);
    for (bool scratch : {false, true}) {
      for (unsigned encoding : {0u, 1u, 2u}) {
        for (uint8_t destination : {uint8_t{16}, uint8_t{63}}) {
          SCOPED_TRACE(testing::Message() << "scratch=" << scratch << " encoding=" << encoding
                                          << " dst=" << unsigned(destination));
          std::vector<uint32_t> words;
          const auto encode = [&](const auto &encoded) {
            words.assign(encoded.begin(), encoded.end());
          };
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            if (scratch) {
              encode(cdna5::build_vscratch(
                  encoding == 1   ? cdna5::kScratchLoadD16U8Vscratch
                  : encoding == 2 ? cdna5::kScratchLoadD16HiU8Vscratch
                                  : cdna5::kScratchLoadB32Vscratch,
                  {.saddr = kModernNullSelector, .vdst = destination, .sve = 1, .vaddr = 8}));
            } else {
              encode(cdna5::build_vglobal(
                  encoding == 1   ? cdna5::kGlobalLoadD16U8Vglobal
                  : encoding == 2 ? cdna5::kGlobalLoadD16HiU8Vglobal
                                  : cdna5::kGlobalLoadB32Vglobal,
                  {.saddr = kModernNullSelector, .vdst = destination, .vaddr = 8}));
            }
          } else {
            if (scratch) {
              encode(rdna4::build_vscratch(
                  encoding == 1   ? rdna4::kScratchLoadD16U8Vscratch
                  : encoding == 2 ? rdna4::kScratchLoadD16HiU8Vscratch
                                  : rdna4::kScratchLoadB32Vscratch,
                  {.saddr = kModernNullSelector, .vdst = destination, .sve = 1, .vaddr = 8}));
            } else {
              encode(rdna4::build_vglobal(
                  encoding == 1   ? rdna4::kGlobalLoadD16U8Vglobal
                  : encoding == 2 ? rdna4::kGlobalLoadD16HiU8Vglobal
                                  : rdna4::kGlobalLoadB32Vglobal,
                  {.saddr = kModernNullSelector, .vdst = destination, .vaddr = 8}));
            }
          }
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          ASSERT_TRUE(decoded.value()->is_memory_op());
          EXPECT_EQ(wf->memory_destination_out_of_range(*decoded.value()), destination == 63);
          auto &state = wf->ensure_memory_wait_scoreboard();
          state.clear();
          unsigned reports = 0;
          state.bind(0x200, &reports, [](void *p, const auto &) { ++*static_cast<unsigned *>(p); });
          state.add({state.issue(WaitCounterKind::Load),
                     0x100,
                     1,
                     {RegClass::VGPR, 8, 1},
                     WaitCounterKind::Load,
                     0xf});
          state.check_instruction(*decoded.value(), *wf);
          EXPECT_EQ(reports, destination == 63 ? 0u : 1u);
          if (scratch && encoding) {
            // Exercise the generated SCRATCH address helper as well as the
            // scoreboarding preflight. Nullified D16 loads must not read v8.
            observed->accesses = {};
            ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
            uint64_t address_reads = 0;
            for (const auto lanes : observed->accesses[8].read) {
              address_reads |= lanes;
            }
            EXPECT_EQ(address_reads & 1u, destination == 63 ? 0u : 1u);
          }
        }
      }
    }
  }
}

TEST(RuntimeWaitTargetTest, ExpertVopcF64AndI64ComparesUseDpCompletionClass) {
  const auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  for (const auto [opcode, dp] :
       {std::pair{cdna5::kVCmpLtF64Vopc, true}, std::pair{cdna5::kVCmpxLtF64Vopc, true},
        std::pair{cdna5::kVCmpLtI64Vopc, true}, std::pair{cdna5::kVCmpxLtI64Vopc, true},
        std::pair{cdna5::kVCmpLtU64Vopc, true}, std::pair{cdna5::kVCmpxLtU64Vopc, true},
        std::pair{cdna5::kVCmpClassF64Vopc, false}, std::pair{cdna5::kVCmpxClassF64Vopc, false}}) {
    SCOPED_TRACE(opcode);
    const auto words = cdna5::build_vopc(opcode, {.src0 = 256, .vsrc1 = 2});
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    EXPECT_EQ(waitcheck_detail::RuntimeWaitTarget::expert_valu_kind(*decoded.value(),
                                                                    rocjitsu::IsaFamily::Cdna5),
              dp ? waitcheck_detail::kValuDp : waitcheck_detail::kValuCore);
  }
}

TEST(RuntimeWaitTargetTest, Cdna5F64TranscendentalRetainsExpertTransClass) {
  const auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  for (const auto opcode : {cdna5::kVExpF32Vop1, cdna5::kVRcpF64Vop1, cdna5::kVSqrtF64Vop1}) {
    SCOPED_TRACE(opcode);
    const auto words = cdna5::build_vop1(opcode, {.src0 = 256, .vdst = 2});
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    ASSERT_TRUE(decoded.value()->is_transcendental());
    EXPECT_EQ(waitcheck_detail::RuntimeWaitTarget::expert_valu_kind(*decoded.value(),
                                                                    rocjitsu::IsaFamily::Cdna5),
              waitcheck_detail::kValuTrans);
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250ExpertVopcDpSourceNeedsPartialVaVdstWait) {
  for (const auto opcode : {cdna5::kVCmpLtF64Vopc, cdna5::kVCmpLtI64Vopc, cdna5::kVCmpLtU64Vopc}) {
    SCOPED_TRACE(opcode);
    GpuMemory memory("expert_vopc_memory");
    L2Cache l2("expert_vopc_l2");
    l2.set_backing_memory(&memory);
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.target = ROCJITSU_CODE_TARGET_GFX1250;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 64;
    config.lds_size_kb = 64;
    config.functional_quantum = 1;
    auto cu = ComputeUnitCore::create("expert_vopc_cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    constexpr uint64_t pc = 0x4000;
    auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    const auto base = wf->vgpr_alloc().base;
    cu->write_vgpr(base + 8, 0, 0x8000);
    memory.write32(0x8000, 0x12345678);
    std::vector<uint32_t> program{0xb980081au, 2u}; // WAVE_SCHED_MODE = expert.
    const auto compare = cdna5::build_vopc(opcode, {.src0 = 256, .vsrc1 = 2});
    program.insert(program.end(), compare.begin(), compare.end());
    program.push_back(0x7e1c030bu); // Younger core v_mov_b32 v14, v11.
    program.push_back(0xbf881f9fu); // s_wait_alu depctr_va_vdst(1).
    const auto load =
        cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 124, .vdst = 0, .vaddr = 8});
    program.insert(program.end(), load.begin(), load.end());
    program.push_back(0xbfc00000u); // s_wait_loadcnt 0.
    program.push_back(0xbfb00000u); // s_endpgm.
    for (size_t i = 0; i < program.size(); ++i) {
      memory.write32(pc + i * 4, program[i]);
    }
    const uint64_t end = pc + (program.size() - 1) * 4;
    for (unsigned step = 0; step < 64 && wf->pc != end; ++step) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, end);
    EXPECT_EQ(cu->read_vgpr(base, 0), 0x12345678u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  }
}

static void run_trans_probe(rocjitsu::IsaFamily arch, unsigned wave,
                            const std::vector<uint32_t> &words, bool missing) {
  GpuMemory memory("trans_use_memory");
  L2Cache l2("trans_use_cache");
  l2.set_backing_memory(&memory);
  ComputeUnitCore::Config config{};
  config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
  config.arch = arch;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 96;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  config.functional_quantum = 1;
  auto cu = ComputeUnitCore::create("trans_use_cu", config, &memory, &l2);
  ASSERT_NE(cu, nullptr);
  constexpr uint64_t pc = 0x4000;
  auto *wf = cu->dispatch_wf(0, pc, 96, 32, wave);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  cu->write_vgpr(wf->vgpr_alloc().base, 0, pc); // Mapped address for FLAT loads.
  cu->write_vgpr(wf->vgpr_alloc().base + 4, 0, std::bit_cast<uint32_t>(2.0f));
  for (size_t i = 0; i < words.size(); ++i) {
    memory.write32(pc + i * 4, words[i]);
  }
  const auto end = pc + words.size() * 4;
  memory.write32(end, 0xbfb00000); // s_endpgm
  for (unsigned step = 0; step < 32 && wf->pc != end; ++step) {
    cu->step();
  }
  ASSERT_EQ(wf->pc, end);
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(missing));
}

TEST(MemoryWaitExecutionTest, Gfx1250PartialTransDestinationNeedsFourValusOrVaVdstZero) {
  constexpr uint32_t trans = 0x7f06a904;    // v_rcp_f16 v3.h, v4.l
  constexpr uint32_t opposite = 0x7e063905; // v_mov_b16 v3.l, v5.l
  constexpr uint32_t other = 0x7e14030b;    // v_mov_b32 v10, v11
  constexpr uint32_t zero = 0xbf880f9f;     // s_wait_alu depctr_va_vdst(0)
  constexpr uint32_t one = 0xbf881f9f;      // s_wait_alu depctr_va_vdst(1)
  struct Probe {
    std::vector<uint32_t> words;
    bool missing;
  };
  const Probe probes[] = {
      {{trans, opposite}, true},
      {{trans, zero, opposite}, false},
      {{trans, one, opposite}, true},
      {{trans, zero, other, opposite}, false},
      {{trans, other, other, other, opposite}, true},
      {{trans, other, other, other, other, opposite}, false},
      {{trans, 0x7e08a985, 0x7e08a985, opposite}, true},        // Two intervening TRANS.
      {{trans, 0x7f063905}, false},                             // Same half.
      {{trans, 0x7e060305}, false},                             // Full dword.
      {{trans, 0x7e143983}, false},                             // Read the result.
      {{0x7e065504, opposite}, false},                          // Full-width TRANS.
      {{0x7f06f304, opposite}, true},                           // v_rcp_bf16 v3.h, v4.l
      {{0xd5d40803, 0x02010104, 0xd59c4003, 0x02010105}, true}, // e64 low then high.
      {{0xd5d40803, 0x02010104, opposite}, false},
      {{trans, 0xbf800000, 0xbfa00001, zero, opposite}, true}, // Branch skips wait.
      {{trans, 0xd8500000, 0, opposite}, true},                // DS_NOP is not a VALU slot.
      {{trans, 0xbefe0080, other, other, other, other, 0xbefe0081, opposite}, true},
      {{0xb980081a, 2, trans, opposite}, true},        // Only the opposite-half write.
      {{0xb980081a, 2, trans, other, opposite}, true}, // Expert co-execution gap.
      {{0xb980081a, 2, trans, other, zero, opposite}, false},
      {{0xbefe0081, trans, 0xbefe0082, opposite}, false}, // Disjoint EXEC masks.
      {{trans, 0xbefe0080, opposite}, false},             // No active lane.
  };
  for (const auto &probe : probes) {
    SCOPED_TRACE(&probe - probes);
    run_trans_probe(rocjitsu::IsaFamily::Cdna5, 32, probe.words, probe.missing);
  }
  run_trans_probe(rocjitsu::IsaFamily::Rdna4, 32, {trans, opposite}, false);
}

TEST(MemoryWaitExecutionTest, Rdna3TransUseNeedsZeroVaVdstWithinBothIssueWindows) {
  constexpr uint32_t rcp = 0x7e065504;   // v_rcp_f32 v3, v4
  constexpr uint32_t read = 0x7e140303;  // v_mov_b32 v10, v3
  constexpr uint32_t other = 0x7e14030b; // v_mov_b32 v10, v11
  constexpr uint32_t trans = 0x7e0a5506; // v_rcp_f32 v5, v6
  constexpr uint32_t zero = 0xbf880f9f;  // s_waitcnt_depctr depctr_va_vdst(0)
  constexpr uint32_t one = 0xbf881f9f;   // s_waitcnt_depctr depctr_va_vdst(1)
  struct Probe {
    std::vector<uint32_t> words;
    bool missing;
  };
  const Probe cases[] = {
      {{rcp, read}, true},
      {{rcp, zero, read}, false},
      {{rcp, trans, one, read}, true},
      {{rcp, other, other, other, other, other, read}, true},
      {{rcp, other, other, other, other, other, other, read}, false},
      {{rcp, trans, trans, read}, false},
      {{rcp, trans, trans, 0x7e140305}, true},           // Newer result in v5 survives.
      {{rcp, 0xbf800000, 0xbfa00001, zero, read}, true}, // S_NOP and branch around the wait.
      {{rcp, 0xd8500000, 0, read}, false},               // DS_NOP drains VA_VDST.
      {{rcp, 0xf8000001, 0, read}, false},               // exp mrt0 v0, off, off, off
      {{rcp, 0x7e06030b}, false},                        // Independent overwrite of v3.
      {{rcp, 0xbefe0082, read}, false},                  // Disjoint lanes.
      {{rcp, 0xbefe0080, 0xf8000001, 0, 0xbefe0081, read}, true}, // Empty EXEC skips the export.
      {{rcp, 0xdc500000, 0x087c0000, read}, false}, // flat_load_b32 v8, v[0:1] issues.
      {{rcp, 0xbefe0080, 0xdc500000, 0x087c0000, 0xbefe0081, read}, true}, // Empty EXEC skips it.
      {{rcp, 0xdc500000, 0x207c0000, read}, true}, // Unallocated v32 skips it with EXEC=1.
      {{rcp, 0xbefe0080, other, other, other, other, other, other, 0xbefe0081, read}, true},
      {{0x7e085f04, 0x7e020305}, true},              // Read high dword of v_rcp_f64 v[4:5].
      {{0x7e06a904, 0x6c060b04}, true},              // FMAC reads its v3.lo accumulator.
      {{0x7e06a904, 0x6d060b04}, false},             // FMAC uses v3.hi.
      {{0x7e06a904, 0xd5364003, 0x02020b04}, false}, // e64 FMAC also reads v3.hi.
      {{0x7f06a904, 0xd5364003, 0x02020b04}, true},
      {{0xd5d74003, 0x02010104, 0x7e143903}, false}, // e64 LOG writes v3.hi, MOV reads v3.lo.
      {{0xd5d74003, 0x02010104, 0x7f143983}, true},
      {{0xbefd0081, rcp, 0x7e148703}, false}, // M0=1, MOVRELS v3 reads v4.
      {{0xbefd0081, rcp, 0x7e148702}, true},
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (unsigned wave : {32u, 64u}) {
      for (const auto &probe : cases) {
        SCOPED_TRACE(testing::Message() << arch << "/" << wave << "/" << (&probe - cases));
        run_trans_probe(arch, wave, probe.words,
                        arch == rocjitsu::IsaFamily::Rdna3 && probe.missing);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx12ExpertValuEmptyExecSkipsCompletionCredit) {
  enum class Younger { Active, Masked, Absent, MustIssue };
  for (const auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    for (const auto younger :
         {Younger::Active, Younger::Masked, Younger::Absent, Younger::MustIssue}) {
      SCOPED_TRACE(testing::Message()
                   << "arch=" << arch << " younger=" << static_cast<int>(younger));
      GpuMemory memory("expert_valu_memory");
      L2Cache l2("expert_valu_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 64;
      config.lds_size_kb = 64;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("expert_valu_cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      constexpr uint64_t pc = 0x4000;
      auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      const auto base = wf->vgpr_alloc().base;
      cu->write_vgpr(base + 3, 0, 0x8000);
      memory.write32(0x8000, 0x12345678);
      const std::array program{
          0xb980081au,
          2u,          // s_setreg WAVE_SCHED_MODE[1:0] = expert.
          0x7e100303u, // v_mov_b32 v8, v3.
          0xbefe0080u | (younger == Younger::Active ||
                         younger == Younger::Absent), // s_mov_b32 exec_lo, 0 or 1.
          younger == Younger::Absent      ? 0xbf800000u
          : younger == Younger::MustIssue ? 0x7e000000u
                                          : 0x7e1c030bu, // s_nop or v_mov_b32 v14, v11.
          0xbefe0081u,                                   // s_mov_b32 exec_lo, 1.
          0xbf881f9fu,                                   // s_wait_alu depctr_va_vdst(1).
          0xee05007cu,
          4u,
          8u,           // global_load_b32 v4, v[8:9].
          0xbfc00000u,  // s_wait_loadcnt 0.
          0xbfb00000u}; // s_endpgm.
      for (size_t i = 0; i < program.size(); ++i) {
        memory.write32(pc + i * 4, program[i]);
      }
      for (size_t i = 0; i < program.size() - 1; ++i) {
        const uint64_t end = pc + sizeof(program) - 4;
        if (wf->pc == end) {
          break;
        }
        cu->step();
      }
      ASSERT_EQ(wf->pc, pc + sizeof(program) - 4);
      ASSERT_EQ(wf->wave_sched_mode_raw() & 3u, 2u);
      ASSERT_EQ(cu->read_vgpr(base + 4, 0), 0x12345678u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(),
                unsigned(younger == Younger::Masked || younger == Younger::Absent));
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx1201Wave64EmptyExecCmpxStillAdvancesValuOrder) {
  constexpr uint32_t kScalarNop = 0xbf800000u;
  constexpr uint32_t kVectorNop = 0x7e000000u;
  constexpr uint32_t kCmpxEq = 0x7d94170bu; // v_cmpx_eq_u32 v11, v11.
  for (unsigned wave_size : {32u, 64u}) {
    for (uint32_t younger : {kScalarNop, kVectorNop, kCmpxEq}) {
      SCOPED_TRACE(testing::Message() << "wave_size=" << wave_size << " younger=" << younger);
      GpuMemory memory("expert_cmpx_memory");
      L2Cache l2("expert_cmpx_l2");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      config.arch = rocjitsu::IsaFamily::Rdna4;
      config.target = ROCJITSU_CODE_TARGET_GFX1201;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 64;
      config.lds_size_kb = 64;
      config.functional_quantum = 1;
      auto cu = ComputeUnitCore::create("expert_cmpx_cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      constexpr uint64_t pc = 0x4000;
      auto *wf = cu->dispatch_wf(0, pc, 128, 32, wave_size);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      const auto base = wf->vgpr_alloc().base;
      cu->write_vgpr(base + 3, 0, 0x8000);
      memory.write32(0x8000, 0x12345678);
      const std::array program{0xb980081au, 2u,     // WAVE_SCHED_MODE[1:0] = expert.
                               0x7e100303u,         // v_mov_b32 v8, v3.
                               0xbefe0080u,         // s_mov_b32 exec_lo, 0.
                               younger,             // Optional younger VALU issue.
                               0xbefe0081u,         // s_mov_b32 exec_lo, 1.
                               0xbf881f9fu,         // s_wait_alu depctr_va_vdst(1).
                               0xee05007cu, 4u, 8u, // global_load_b32 v4, v[8:9].
                               0xbfc00000u,         // s_wait_loadcnt 0.
                               0xbfb00000u};        // s_endpgm.
      for (size_t i = 0; i < program.size(); ++i) {
        memory.write32(pc + i * 4, program[i]);
      }
      const uint64_t end = pc + sizeof(program) - 4;
      for (unsigned step = 0; step < 64 && wf->pc != end; ++step) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, end);
      EXPECT_EQ(cu->read_vgpr(base + 4, 0), 0x12345678u);
      const bool counted = younger == kVectorNop || (younger == kCmpxEq && wave_size == 64);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), counted ? 0u : 1u);
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx12ExpertValuReadinessMatchesIssuedOperandAndMode) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned mode : {0u, 2u}) {
      for (unsigned count : {0u, 1u, 2u, 15u}) {
        SCOPED_TRACE(testing::Message() << arch << "/" << mode << "/" << count);
        GpuMemory memory("expert_valu_memory");
        L2Cache l2("expert_valu_l2");
        l2.set_backing_memory(&memory);
        ComputeUnitCore::Config config{};
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 128;
        config.vgprs_per_wf = 64;
        config.lds_size_kb = 64;
        config.functional_quantum = 1;
        auto cu = ComputeUnitCore::create("expert_valu_cu", config, &memory, &l2);
        constexpr uint64_t pc = 0x4000;
        auto *wf = cu->dispatch_wf(0, pc, 128, 32, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(1);
        cu->write_vgpr(wf->vgpr_alloc().base + 3, 0, 0x8000);
        memory.write32(0x8000, 0x12345678);
        const std::array program{0xb980081au,
                                 mode,                        // s_setreg WAVE_SCHED_MODE[1:0].
                                 0x7e100303u,                 // v_mov_b32 v8, v3 (address low).
                                 0x7e1c030bu,                 // v_mov_b32 v14, v11.
                                 0xbf880f9fu | (count << 12), // s_wait_alu depctr_va_vdst.
                                 0xee05007cu,
                                 0x00000004u,
                                 8u,           // global_load_b32 v4, v[8:9].
                                 0xbfc00000u,  // s_wait_loadcnt 0.
                                 0xbfb00000u}; // s_endpgm
        for (size_t i = 0; i < program.size(); ++i) {
          memory.write32(pc + i * 4, program[i]);
        }
        const uint64_t end = pc + sizeof(program) - 4;
        for (unsigned tick = 0; wf->pc != end && tick < 128; ++tick) {
          cu->step();
        }
        ASSERT_EQ(wf->pc, end);
        EXPECT_EQ(wf->wave_sched_mode_raw() & 3u, mode);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(mode == 2 && count > 1));
        EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 4, 0), 0x12345678u);
        cu->step();
        EXPECT_TRUE(wf->is_halted());
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250DisabledXdlStallKeepsWmmaOperandPending) {
  for (uint32_t mode : {2u, 6u}) {
    SCOPED_TRACE(mode);
    GpuMemory memory("wmma_wait_memory");
    L2Cache l2("wmma_wait_l2");
    l2.set_backing_memory(&memory);
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.target = ROCJITSU_CODE_TARGET_GFX1250;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 128;
    config.lds_size_kb = 64;
    config.functional_quantum = 1;
    auto cu = ComputeUnitCore::create("wmma_wait_cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    constexpr uint64_t pc = 0x4000;
    auto *wf = cu->dispatch_wf(0, pc, 128, 128, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    const auto base = wf->vgpr_alloc().base;
    cu->write_vgpr(base + 8, 0, 0x8000);
    memory.write32(0x8000, 0x12345678);
    // WMMA reads v42. Six independent core VALU issues cover its normal
    // arbiter window, but cannot do so with DISABLE_XDL_ARB_STALL set.
    const std::array program{0xb980101au, mode,        // s_setreg WAVE_SCHED_MODE[2:0].
                             0xcc600000u, 0x1c02e528u, // v_wmma_f32_16x16x32_f16.
                             0x7e18030bu, 0x7e18030bu, 0x7e18030bu, // v_mov_b32 v12, v11.
                             0x7e18030bu, 0x7e18030bu, 0x7e18030bu,
                             0xbf881f9fu,                  // s_wait_alu depctr_va_vdst(1).
                             0xee05007cu, 42u,         8u, // global_load_b32 v42, v[8:9].
                             0xbfc00000u,                  // s_wait_loadcnt 0.
                             0xbfb00000u};                 // s_endpgm.
    for (size_t i = 0; i < program.size(); ++i) {
      memory.write32(pc + i * 4, program[i]);
    }
    const uint64_t end = pc + sizeof(program) - 4;
    for (unsigned tick = 0; wf->pc != end && tick < 128; ++tick) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, end);
    EXPECT_EQ(wf->wave_sched_mode_raw() & 7u, mode);
    EXPECT_EQ(cu->read_vgpr(base + 42, 0), 0x12345678u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(mode == 6));
  }
}

TEST(MemoryWaitExecutionTest, Gfx12DelayAluDoesNotReleaseVaVdstForMemoryConsumer) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool initial_load : {false, true}) {
      for (bool delay : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << "/" << initial_load << "/" << delay);
        GpuMemory memory("expert_initial_delay_memory");
        L2Cache l2("expert_initial_delay_cache");
        l2.set_backing_memory(&memory);
        ComputeUnitCore::Config config{};
        config.arch = arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 96;
        config.vgprs_per_wf = 32;
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        auto cu = ComputeUnitCore::create("expert_initial_delay_cu", config, &memory, &l2);
        constexpr uint64_t pc = 0x4000;
        auto *wave = cu->dispatch_wf(0, pc, 96, 32, 32);
        ASSERT_NE(wave, nullptr);
        wave->set_exec(1);
        const auto base = wave->vgpr_alloc().base;
        cu->write_vgpr(base + 3, 0, 0x8000u);
        cu->write_sgpr(wave->sgpr_alloc().base, 0x8000u);
        memory.write32(0x8000, 0xbeeff00d);
        std::vector<uint32_t> words{0xb980081au, 2u}; // WAVE_SCHED_MODE = expert.
        if (initial_load) {
          words.insert(words.end(),
                       {0xf4002280u, 0xf8000000u, 0xbfc70000u}); // s_load_b64; KMCNT(0).
        }
        words.insert(
            words.end(),
            {delay ? 0xbf8700a0u : 0xbf800000u,     // S_DELAY_ALU skip_1 and VALU_DEP_1, or S_NOP.
             0x7e100303u, 0xbf800000u, 0x7e18030bu, // v8=v3; s_nop; v12=v11.
             0xee05007cu, 4u, 8u,                   // global_load_b32 v4,v[8:9],off.
             0xbfc00000u, 0xbfb00000u});            // LOADCNT(0); end.
        for (unsigned i = 0; i < words.size(); ++i) {
          memory.write32(pc + i * 4, words[i]);
        }
        const auto end = pc + words.size() * 4 - 4;
        for (unsigned step = 0; step < 128 && wave->pc != end; ++step) {
          cu->step();
        }
        ASSERT_EQ(wave->pc, end);
        // S_DELAY_ALU only schedules VALU execution; it cannot prove a
        // completed VGPR write before the memory instruction reads v8.
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
        EXPECT_EQ(cu->read_vgpr(base + 4, 0), 0xbeeff00du);
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250ExpertTransSlotUsesAccessLanesAndBytes) {
  constexpr uint32_t sched = 0xb980081a;   // s_setreg_imm32_b32 WAVE_SCHED_MODE, 2 (expert)
  constexpr uint32_t trans16 = 0x7f06a904; // v_rcp_f16 v3.h, v4.l
  constexpr uint32_t read16 = 0x7e0e3983;  // v_mov_b16 v7.l, v3.h
  for (uint32_t gap : {0x7e0c3903u,        // v_mov_b16 v6.l, v3.l
                       0x7f083905u}) {     // v_mov_b16 v4.h, v5.l
    SCOPED_TRACE(gap);
    run_trans_probe(IsaFamily::Cdna5, 32, {sched, 2, trans16, gap, read16}, false);
  }
  run_trans_probe(IsaFamily::Cdna5, 32, {sched, 2, trans16, read16}, true);
  // Writing v3.l still requires four intervening VALUs or VA_VDST zero.
  run_trans_probe(IsaFamily::Cdna5, 32, {sched, 2, trans16, 0x7e063905u, read16}, true);

  constexpr uint32_t trans32 = 0x7e065504; // v_rcp_f32 v3, v4
  constexpr uint32_t read32 = 0x7e0e0303;  // v_mov_b32 v7, v3
  for (uint32_t gap : {0x7e0c0303u,        // v_mov_b32 v6, v3
                       0x7e080305u,        // v_mov_b32 v4, v5
                       0x7e060305u}) {     // v_mov_b32 v3, v5
    SCOPED_TRACE(gap);
    // The TRANS issues on lane 0. A slot on lane 1 permits a later use on lane 0.
    run_trans_probe(IsaFamily::Cdna5, 32,
                    {sched, 2, trans32, 0xbefe0082u, gap, 0xbefe0081u, read32}, false);
    // Including lane 0 in the slot creates an immediate dependency.
    run_trans_probe(IsaFamily::Cdna5, 32, {sched, 2, trans32, 0xbefe0083u, gap}, true);
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250TransNeedsOneIssuedIndependentValuSlot) {
  enum class Gap {
    NoGap,
    ScalarNop,
    Independent,
    IndependentThenValuRead,
    IndependentThenOverwrittenMemoryRead,
    IndependentThenOverwrittenMemoryWrite,
    IndependentTrans,
    IndependentWmma,
    SharedRead,
    VectorNop,
    DependentRead,
    DependentTransRead,
    DependentF64TransRead,
    DependentTransWrite,
    DependentTransOverwrite,
    DependentWrite,
    DependentOverwrite,
    MaskedIndependent,
    MaskedVccCompare,
    MaskedVectorNop,
    CoreProducer,
    F64Producer
  };
  for (const auto gap : {Gap::NoGap,
                         Gap::ScalarNop,
                         Gap::Independent,
                         Gap::IndependentThenValuRead,
                         Gap::IndependentThenOverwrittenMemoryRead,
                         Gap::IndependentThenOverwrittenMemoryWrite,
                         Gap::VectorNop,
                         Gap::IndependentTrans,
                         Gap::IndependentWmma,
                         Gap::SharedRead,
                         Gap::DependentRead,
                         Gap::DependentTransRead,
                         Gap::DependentF64TransRead,
                         Gap::DependentTransWrite,
                         Gap::DependentTransOverwrite,
                         Gap::DependentWrite,
                         Gap::DependentOverwrite,
                         Gap::MaskedIndependent,
                         Gap::MaskedVccCompare,
                         Gap::MaskedVectorNop,
                         Gap::CoreProducer,
                         Gap::F64Producer}) {
    SCOPED_TRACE(static_cast<int>(gap));
    GpuMemory memory("trans_gap_memory");
    L2Cache l2("trans_gap_l2");
    l2.set_backing_memory(&memory);
    ComputeUnitCore::Config config{};
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.target = ROCJITSU_CODE_TARGET_GFX1250;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 128;
    config.lds_size_kb = 64;
    config.functional_quantum = 1;
    auto cu = ComputeUnitCore::create("trans_gap_cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    constexpr uint64_t pc = 0x4000;
    auto *wf = cu->dispatch_wf(0, pc, 128, 128, 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    const auto base = wf->vgpr_alloc().base;
    cu->write_vgpr(base + 7, 0, 0); // EXP(0) writes 1.0 to v6.
    cu->write_vgpr(base + 8, 0, 0x8000);
    memory.write32(0x8000, 0x12345678);

    const uint32_t producer = gap == Gap::CoreProducer  ? 0x7e0c0307u  // v_mov_b32 v6, v7.
                              : gap == Gap::F64Producer ? 0x7e0c5f08u  // v_rcp_f64 v[6:7], v[8:9].
                                                        : 0x7e0c4b07u; // v_exp_f32 v6, v7.
    std::vector<uint32_t> words{0xb980081au, 2u, producer};            // WAVE_SCHED_MODE = expert.
    if (gap == Gap::MaskedIndependent || gap == Gap::MaskedVccCompare ||
        gap == Gap::MaskedVectorNop) {
      words.push_back(0xbefe0080u); // EXEC_LO = 0.
    }
    switch (gap) {
    case Gap::NoGap:
      break;
    case Gap::ScalarNop:
      words.push_back(0xbf800000u); // s_nop 0 does not cover a VALU cycle.
      break;
    case Gap::Independent:
    case Gap::IndependentThenValuRead:
    case Gap::IndependentThenOverwrittenMemoryRead:
    case Gap::IndependentThenOverwrittenMemoryWrite:
    case Gap::MaskedIndependent:
    case Gap::CoreProducer:
    case Gap::F64Producer:
      words.push_back(0x7e18030bu); // v_mov_b32 v12, v11.
      break;
    case Gap::IndependentTrans:
      words.push_back(0x7e184b0bu); // v_exp_f32 v12, v11.
      break;
    case Gap::IndependentWmma:
      words.push_back(0xcc600010u); // v_wmma_f32_16x16x32_f16 v[16:23],
      words.push_back(0x1c42e528u); // v[40:47], v[114:121], v[16:23].
      break;
    case Gap::SharedRead:
      words.push_back(0x7e180307u); // v_mov_b32 v12, v7: TRANS source read/read.
      break;
    case Gap::VectorNop:
    case Gap::MaskedVectorNop:
      words.push_back(0x7e000000u); // v_nop issues even when EXEC is zero.
      break;
    case Gap::MaskedVccCompare:
      words.push_back(cdna5::build_vopc(cdna5::kVCmpEqU32Vopc, {.src0 = 128, .vsrc1 = 0})[0]);
      break;
    case Gap::DependentRead:
      words.push_back(0x7e180306u); // v_mov_b32 v12, v6: immediate TRANS RAW.
      break;
    case Gap::DependentTransRead:
      words.push_back(0x7e184b06u); // v_exp_f32 v12, v6: immediate TRANS RAW.
      break;
    case Gap::DependentF64TransRead:
      words.push_back(0x7e185f06u); // v_rcp_f64 v[12:13], v[6:7]: serialized TRANS RAW.
      break;
    case Gap::DependentTransWrite:
      words.push_back(0x7e0e4b0bu); // v_exp_f32 v7, v11: serialized TRANS WAR.
      break;
    case Gap::DependentTransOverwrite:
      words.push_back(0x7e0c4b0bu); // v_exp_f32 v6, v11: serialized TRANS WAW.
      break;
    case Gap::DependentWrite:
      words.push_back(0x7e0e030bu); // v_mov_b32 v7, v11: immediate TRANS WAR.
      break;
    case Gap::DependentOverwrite:
      words.push_back(0x7e0c030bu); // v_mov_b32 v6, v11: immediate TRANS WAW.
      break;
    }
    if (gap == Gap::MaskedIndependent || gap == Gap::MaskedVccCompare ||
        gap == Gap::MaskedVectorNop) {
      words.push_back(0xbefe0081u); // EXEC_LO = 1.
    }
    if (gap == Gap::IndependentThenOverwrittenMemoryRead ||
        gap == Gap::IndependentThenOverwrittenMemoryWrite) {
      words.push_back(0x7e0c030bu); // v_mov_b32 v6, v11: full replacement.
    }
    if (gap == Gap::IndependentThenValuRead) {
      words.push_back(0x7e180306u); // An ordinary VALU can consume the TRANS output.
    } else if (gap == Gap::IndependentThenOverwrittenMemoryRead) {
      append_instruction(words, cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                                     {.saddr = 0, .vsrc = 6, .vaddr = 8}));
    } else if (gap != Gap::DependentRead && gap != Gap::DependentTransRead &&
               gap != Gap::DependentF64TransRead && gap != Gap::DependentTransWrite &&
               gap != Gap::DependentTransOverwrite && gap != Gap::DependentWrite &&
               gap != Gap::DependentOverwrite) {
      words.insert(words.end(), {0xee05007cu, 6u, 8u}); // global_load_b32 v6, v[8:9].
      words.push_back(0xbfc00000u);                     // s_wait_loadcnt 0.
    } else {
      words.push_back(0xbf880f9fu); // s_wait_alu depctr_va_vdst(0).
    }
    words.push_back(0xbfb00000u); // s_endpgm.
    for (size_t i = 0; i < words.size(); ++i) {
      memory.write32(pc + i * 4, words[i]);
    }
    const uint64_t end = pc + (words.size() - 1) * 4;
    for (unsigned step = 0; step < 64 && wf->pc != end; ++step) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, end);
    const bool missing = gap != Gap::IndependentThenValuRead && gap != Gap::DependentTransRead &&
                         gap != Gap::DependentF64TransRead && gap != Gap::DependentTransWrite &&
                         gap != Gap::DependentTransOverwrite;
    const unsigned expected = gap == Gap::IndependentThenOverwrittenMemoryWrite ? 2u
                              : gap == Gap::IndependentThenOverwrittenMemoryRead
                                  ? 1u
                                  : unsigned(missing);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), expected);
  }
}

TEST(MemoryWaitExecutionTest, ExpertFlatSourceWaitsRespectEachCompletionRoute) {
  for (bool wait_ds : {false, true}) {
    for (bool wait_store : {false, true}) {
      SCOPED_TRACE(testing::Message() << "ds=" << wait_ds << " store=" << wait_store);
      GpuMemory memory("expert_flat_source_memory");
      L2Cache l2("expert_flat_source_cache");
      l2.set_backing_memory(&memory);
      ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Cdna5;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 96;
      config.vgprs_per_wf = 64;
      config.lds_size_kb = 64;
      config.functional_quantum = 1;
      config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
      auto cu = ComputeUnitCore::create("expert_flat_source_cu", config, &memory, &l2);
      constexpr uint64_t pc = 0x4000;
      auto *wf = cu->dispatch_wf(0, pc, 96, 32, 32);
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      wf->set_lds_size(256);
      constexpr uint64_t shared_base = uint64_t{2} << 60;
      wf->set_apertures(shared_base, shared_base + UINT32_MAX, 0, 0, true);
      const uint32_t base = wf->vgpr_alloc().base;
      cu->write_vgpr(base + 0, 0, 0x2000);
      cu->write_vgpr(base + 1, 0, 0);
      cu->write_vgpr(base + 2, 0, 4);
      cu->write_vgpr(base + 3, 0, shared_base >> 32);
      cu->write_vgpr(base + 8, 0, 0xcaffe);
      const auto global = cdna5::build_vflat(cdna5::kFlatStoreB32Vflat,
                                             {.saddr = kModernNullSelector, .vsrc = 8, .vaddr = 0});
      const auto lds = cdna5::build_vflat(cdna5::kFlatStoreB32Vflat,
                                          {.saddr = kModernNullSelector, .vsrc = 8, .vaddr = 2});
      const std::array program{0xb980081au,
                               2u, // WAVE_SCHED_MODE = expert.
                               global[0],
                               global[1],
                               global[2],
                               lds[0],
                               lds[1],
                               lds[2],
                               wait_ds ? 0xbfc60000u : 0xbf800000u,    // DSCNT(0) or NOP.
                               wait_store ? 0xbfc10000u : 0xbf800000u, // STORECNT(0) or NOP.
                               0x7e100280u,                            // v_mov_b32 v8, 0.
                               0xbfb00000u};                           // ENDPGM.
      for (unsigned i = 0; i < program.size(); ++i) {
        memory.write32(pc + i * 4, program[i]);
      }
      const uint64_t end = pc + sizeof(program) - 4;
      for (unsigned step = 0; step < 128 && wf->pc != end; ++step) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, end);
      EXPECT_EQ(cu->read_vgpr(base + 8, 0), 0u);
      EXPECT_EQ(cu->lds().read32(4), 0xcaffeu);
      // A DS wait cannot release the older global source, and a STORE
      // wait cannot release the younger LDS source.
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(!wait_ds) + unsigned(!wait_store));
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx12ExpertMemorySourcesRespectFifoAndCompletion) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned mode : {0u, 2u}) {
      for (bool complete : {false, true}) {
        for (unsigned count : {0u, 1u, 2u, 7u}) {
          SCOPED_TRACE(testing::Message()
                       << arch << "/" << mode << "/" << complete << "/" << count);
          GpuMemory memory("expert_source_memory");
          L2Cache l2("expert_source_cache");
          l2.set_backing_memory(&memory);
          ComputeUnitCore::Config config{};
          config.arch = arch;
          config.num_wf_slots = 1;
          config.sgprs_per_wf = 96;
          config.vgprs_per_wf = 64;
          config.lds_size_kb = 64;
          config.functional_quantum = 1;
          config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
          auto cu = ComputeUnitCore::create("expert_source_cu", config, &memory, &l2);
          constexpr uint64_t pc = 0x4000;
          auto *wf = cu->dispatch_wf(0, pc, 96, 32, 32);
          ASSERT_NE(wf, nullptr);
          wf->set_exec(1);
          wf->set_lds_size(256);
          cu->lds().write32(0, 0xabcdef01);
          const std::array program{0xb980081au,
                                   mode,
                                   0xee05007cu,
                                   22u,
                                   16u, // global_load_b32 v22, v[16:17].
                                   0xd8d80000u,
                                   0x02000006u, // ds_load_b32 v2, v6.
                                   0xd8d80000u,
                                   0x03000007u,                          // ds_load_b32 v3, v7.
                                   complete ? 0xbfc60000u : 0xbf800000u, // s_wait_dscnt 0 or s_nop.
                                   0xbf88ff83u | (count << 2), // s_wait_alu depctr_vm_vsrc.
                                   0xd8d80000u,
                                   0x06000007u, // ds_load_b32 v6, v7.
                                   0xbfc60000u,
                                   0xbfb00000u};
          for (unsigned i = 0; i < program.size(); ++i) {
            memory.write32(pc + 4 * i, program[i]);
          }
          const uint64_t end = pc + sizeof(program) - 4;
          for (unsigned step = 0; step < 128 && wf->pc != end; ++step) {
            cu->step();
          }
          ASSERT_EQ(wf->pc, end);
          EXPECT_EQ(cu->memory_wait_diagnostic_count(),
                    unsigned(mode == 2 && !complete && count > 1));
          EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 6, 0), 0xabcdef01u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx1250ExpertSourceUsesEffectiveExecForBankedLoads) {
  for (const unsigned allocated : {48u, 320u}) {
    for (const unsigned bank : {0u, 64u}) {
      for (const unsigned wait : {0u, 1u, 2u}) {
        SCOPED_TRACE(testing::Message() << allocated << '/' << bank << '/' << wait);
        GpuMemory memory("banked_source_memory");
        L2Cache l2("banked_source_cache");
        l2.set_backing_memory(&memory);
        ComputeUnitCore::Config config{};
        config.arch = rocjitsu::IsaFamily::Cdna5;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 96;
        config.vgprs_per_wf = 320;
        config.functional_quantum = 1;
        config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
        auto cu = ComputeUnitCore::create("banked_source_cu", config, &memory, &l2);
        constexpr uint64_t pc = 0x4000;
        auto *wf = cu->dispatch_wf(0, pc, 96, allocated, 32);
        ASSERT_NE(wf, nullptr);
        wf->set_exec(1);
        cu->write_vgpr(wf->vgpr_alloc().base, 0, 0x9000);
        cu->write_vgpr(wf->vgpr_alloc().base + 20, 0, 0xa000);
        memory.write32(0xa000, 0x12345678);
        const std::array program{0xb980081au,
                                 2u, // WAVE_SCHED_MODE = expert
                                 0xee06807cu,
                                 0x05800000u,
                                 0u, // global_store_b32 v[0:1],v11,off
                                 0xbfc50000u,
                                 0xbf860000u | bank, // XCNT(0), S_SET_VGPR_MSB
                                 0xee05007cu,
                                 4u,
                                 20u, // global_load_b32 v4,v[20:21],off
                                 0xbf860000u,
                                 0xbfc50000u, // back to bank zero, XCNT(0)
                                 0xbf88ff83u | (wait << 2),
                                 0x7e16030du, // VM_VSRC(wait), v_mov_b32 v11,v13
                                 0xbfc00000u,
                                 0xbfc10000u,
                                 0xbfb00000u};
        for (unsigned i = 0; i < program.size(); ++i) {
          memory.write32(pc + i * 4, program[i]);
        }
        const auto end = pc + sizeof(program) - 4;
        for (unsigned i = 0; i < 100 && wf->pc != end; ++i) {
          cu->step();
        }
        ASSERT_EQ(wf->pc, end);
        const bool fits = bank == 0 || allocated == 320;
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), unsigned(wait > unsigned(fits)));
        if (fits) {
          EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + (bank ? 260 : 4), 0), 0x12345678u);
        }
      }
    }
  }
}

TEST(MemoryWaitExecutionTest, Gfx12ExpertLdsPermutationsRetainTheDataLanesReadAtIssue) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool fi : {false, true}) {
      for (uint32_t address : {0u, 4u}) {
        for (bool complete : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << arch << "/" << fi << "/" << address << "/" << complete);
          GpuMemory memory("expert_permute_memory");
          L2Cache l2("expert_permute_cache");
          l2.set_backing_memory(&memory);
          ComputeUnitCore::Config config{};
          config.arch = arch;
          config.num_wf_slots = 1;
          config.sgprs_per_wf = 96;
          config.vgprs_per_wf = 32;
          config.lds_size_kb = 64;
          config.functional_quantum = 1;
          config.memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
          auto cu = ComputeUnitCore::create("expert_permute_cu", config, &memory, &l2);
          constexpr uint64_t pc = 0x4000;
          auto *wf = cu->dispatch_wf(0, pc, 96, 32, 32);
          ASSERT_NE(wf, nullptr);
          wf->set_exec(1);
          wf->set_lds_size(256);
          const auto base = wf->vgpr_alloc().base;
          cu->write_vgpr(base + 6, 0, address);
          cu->write_vgpr(base + 7, 0, 0x1234);
          cu->write_vgpr(base + 7, 1, 0x5678);
          const std::array words{0xb980081au,
                                 2u, // WAVE_SCHED_MODE = expert.
                                 fi ? 0xdb340000u : 0xdacc0000u,
                                 0x02000706u, // ds_bpermute[_fi]_b32 v2,v6,v7.
                                 complete ? 0xbfc60000u : 0xbf800000u, // s_wait_dscnt 0 or s_nop.
                                 0xbfb00000u};
          for (unsigned i = 0; i < words.size(); ++i) {
            memory.write32(pc + 4 * i, words[i]);
          }
          const uint64_t end = pc + sizeof(words) - 4;
          for (unsigned step = 0; step < 128 && wf->pc != end; ++step) {
            cu->step();
          }
          ASSERT_EQ(wf->pc, end);
          EXPECT_EQ(cu->read_vgpr(base + 2, 0), address == 0 ? 0x1234u : fi ? 0x5678u : 0u);
          auto &score = wf->ensure_memory_wait_scoreboard();
          for (unsigned lane : {0u, 1u}) {
            unsigned warnings = 0;
            score.bind(end, &warnings, [](void *ctx, const auto &hazard) {
              if (hazard.producer.counter == WaitCounterKind::VmVsrc) {
                ++*static_cast<unsigned *>(ctx);
              }
            });
            score.access({RegClass::VGPR, 7, 1}, uint64_t{1} << lane, 0xf, true);
            EXPECT_EQ(warnings, unsigned(!complete && lane == address / 4 && (!address || fi)));
          }
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, ScalarInvalidationsKeepOlderRdna1Sources) {
  for (bool scalar : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1, false, 32, scalar));
    auto &state = wf->ensure_memory_wait_scoreboard();
    for (uint32_t inv : {0xe1c40000u, 0xe1c80000u}) { // BUFFER_GL0_INV, BUFFER_GL1_INV
      for (const auto [older, exec] :
           {std::pair{false, 15}, std::pair{true, 15}, std::pair{true, 0}}) {
        wf->set_exec(exec);
        SCOPED_TRACE(exec);
        for (bool wait : {false, true}) {
          SCOPED_TRACE(testing::Message() << scalar << ' ' << inv << ' ' << older << ' ' << wait);
          state.clear();
          const auto load_pc = wf->pc;
          if (older) {
            track(std::array{0xdc308000u, 0x02180000u}); // GLOBAL_LOAD_DWORD v2, v0, s[24:25]
          }
          const auto before = state.issue_snapshot();
          const auto cache_pc = wf->pc;
          track(std::array{inv, 0u});
          auto expected = before.issued;
          ++expected[static_cast<size_t>(WaitCounterKind::VmVsrc)];
          EXPECT_EQ(state.issue_snapshot().issued, expected);
          if (wait) {
            track(std::array{0xbfa3ff03u}); // DEPCTR_VM_VSRC(0)
          }
          std::vector<MemoryWaitScoreboard::Hazard> hazards;
          state.bind(wf->pc, &hazards, [](void *ctx, const auto &hazard) {
            static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
          });
          state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
          const auto contains_source = [&](uint64_t pc) {
            return std::ranges::any_of(hazards, [pc](const auto &hazard) {
              return hazard.producer.pc == pc && hazard.producer.counter == WaitCounterKind::VmVsrc;
            });
          };
          EXPECT_EQ(contains_source(cache_pc), !wait && !scalar);
          if (older && scalar) {
            EXPECT_EQ(contains_source(load_pc), !wait);
          }
          hazards.clear();
          state.access({RegClass::SGPR, 24, 1}, ~uint64_t{0}, 0xf, true);
          EXPECT_EQ(contains_source(load_pc), !wait && older);
          state.clear();
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Rdna1VectorMemoryRetainsItsScalarSourcesUntilASeparator) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    const auto check = [&](uint32_t word) {
      auto &state = wf->ensure_memory_wait_scoreboard();
      util::StringDiagnostic error;
      const std::array words{word};
      auto inst = Decoder::create(arch)->decode_window(words, wf->pc, error.emitter());
      ASSERT_TRUE(inst.succeeded()) << error.message();
      state.before(*inst.value(), arch, wf->exec(), wf);
      state.check_instruction(*inst.value(), *wf);
      wf->pc += 4;
    };
    for (auto [separator, protects] :
         {std::pair{0xbf800000u, false},   // S_NOP 0
          std::pair{0xbfa3ff03u, true},    // DEPCTR_VM_VSRC(0)
          std::pair{0xbfa3ff07u, false},   // DEPCTR_VM_VSRC(1)
          std::pair{0xbf8c3f70u, false},   // VMCNT(0) alone
          std::pair{0xbf8c0000u, true},    // fully drained packed S_WAITCNT
          std::pair{0x7e080280u, true}}) { // V_MOV_B32 v4, 0
      SCOPED_TRACE(arch);
      SCOPED_TRACE(separator);
      wf->ensure_memory_wait_scoreboard().clear();
      const auto before = cu->memory_wait_diagnostic_count();
      track(std::array{0xdc308000u, 0x02180000u}); // GLOBAL_LOAD_DWORD v2, v0, s[24:25]
      check(separator);
      check(0xbe9a0387u); // S_MOV_B32 s26, 7
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), before);
      check(0xbe980387u); // S_MOV_B32 s24, 7
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - before,
                unsigned(arch == rocjitsu::IsaFamily::Rdna1 && !protects));
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Rdna1StoreDrainReleasesOnlyIssuedGlobalStoreSources) {
  // Exercise both the single-counter fast path and full classification.
  for (bool replay : {false, true}) {
    SCOPED_TRACE(replay);
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1, replay));
    constexpr std::array store{0xdc708000u, 0x007d0200u}; // global_store_dword v[0:1], v2, off
    auto &state = wf->ensure_memory_wait_scoreboard();
    auto has_source = [&](uint64_t pc) {
      return std::ranges::any_of(state.events(), [pc](const auto &event) {
        return event.pc == pc && event.counter == WaitCounterKind::VmVsrc &&
               event.reg.cls == RegClass::EXEC;
      });
    };
    const auto load_pc = wf->pc;
    track(std::array{0xdc308000u, 0x03180000u}); // global_load_dword v3, v0, s[24:25]
    const auto store_pc = wf->pc;
    track(store);
    state.wait(WaitCounterKind::Store, 1);
    EXPECT_TRUE(has_source(store_pc));
    state.wait(WaitCounterKind::Store, 0);
    EXPECT_FALSE(has_source(store_pc));
    EXPECT_TRUE(has_source(load_pc));

    state.clear();
    wf->pc = store_pc;
    wf->set_exec(0);
    track(store);
    wf->pc = store_pc;
    wf->set_exec(1);
    track(store);
    state.wait(WaitCounterKind::Store, 0);
    EXPECT_TRUE(has_source(store_pc)); // The earlier iteration has no proven store.
  }
}

TEST_F(MemoryWaitOrderingTest, Rdna1StoreDrainKeepsUnpreparedBufferSources) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
  const auto pc = wf->pc;
  track(rdna1::build_mubuf(rdna1::kBufferStoreDword, {.vdata = 2, .soffset = 128}));
  // A later issued store must not hide the unconfirmed buffer operation.
  track(std::array{0xdc708000u, 0x007d0200u}); // global_store_dword v[0:1], v2, off
  auto &state = wf->ensure_memory_wait_scoreboard();
  state.wait(WaitCounterKind::Store, 0);
  EXPECT_TRUE(std::ranges::any_of(state.events(), [pc](const auto &event) {
    return event.pc == pc && event.counter == WaitCounterKind::VmVsrc &&
           event.reg.cls == RegClass::EXEC;
  }));
}

TEST_F(MemoryWaitOrderingTest, Rdna1StoreDrainNeedsTheWholeFlatStoreOnVmem) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
  constexpr std::array store{0xdc700000u, 0x007d0200u}; // flat_store_dword v[0:1], v2
  auto &state = wf->ensure_memory_wait_scoreboard();
  const auto has_source = [&](uint64_t pc) {
    return std::ranges::any_of(state.events(), [pc](const auto &event) {
      return event.pc == pc && event.counter == WaitCounterKind::VmVsrc &&
             event.reg.cls == RegClass::EXEC;
    });
  };
  for (uint64_t shared : {0u, 0b0101u, 0b1111u}) {
    SCOPED_TRACE(shared);
    state.clear();
    set_test_flat_domains(*cu, *wf, shared);
    const auto pc = wf->pc;
    track(store);
    state.wait(WaitCounterKind::Store, 1);
    EXPECT_TRUE(has_source(pc));
    state.wait(WaitCounterKind::Store, 0);
    EXPECT_EQ(has_source(pc), shared != 0);
  }

  state.clear();
  constexpr uint64_t private_base = uint64_t{8} << 32;
  set_test_flat_domains(*cu, *wf, 0);
  wf->set_apertures(uint64_t{2} << 32, (uint64_t{3} << 32) - 1, private_base,
                    private_base + UINT32_MAX, true);
  wf->set_scratch_base(0x400000);
  wf->set_scratch_lane_size(256);
  cu->write_vgpr(wf->vgpr_alloc().base, 0, 256);
  const auto clipped = wf->pc;
  track(store);
  cu->write_vgpr(wf->vgpr_alloc().base, 0, 252);
  const auto issued = wf->pc;
  track(store);
  state.wait(WaitCounterKind::Store, 0);
  EXPECT_FALSE(has_source(issued));
  EXPECT_TRUE(has_source(clipped));

  state.clear();
  wf->set_exec(0);
  const auto skipped = wf->pc;
  track(store);
  state.wait(WaitCounterKind::Store, 0);
  EXPECT_TRUE(has_source(skipped));
}

TEST_F(MemoryWaitOrderingTest, Rdna1PartialDsWaitUsesOnlyIssuedLdsPositionsForScalarSources) {
  enum class Younger {
    GlobalFlat,
    MixedFlat,
    LocalFlat,
    Global,
    Empty,
    ClippedLoad,
    ClippedStore,
    Cancelled
  };
  for (const auto younger :
       {Younger::GlobalFlat, Younger::MixedFlat, Younger::LocalFlat, Younger::Global,
        Younger::Empty, Younger::ClippedLoad, Younger::ClippedStore, Younger::Cancelled}) {
    SCOPED_TRACE(static_cast<int>(younger));
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
    const auto producer = wf->pc;
    lds_load(3);
    auto &state = wf->ensure_memory_wait_scoreboard();
    const auto source = [&](uint64_t pc) {
      return std::ranges::any_of(state.events(), [pc](const auto &event) {
        return event.pc == pc && event.counter == WaitCounterKind::VmVsrc &&
               event.reg.cls == RegClass::EXEC;
      });
    };
    ASSERT_TRUE(source(producer));
    const uint64_t shared = younger == Younger::LocalFlat   ? 0xf
                            : younger == Younger::MixedFlat ? 0x5
                                                            : 0;
    set_test_flat_domains(*cu, *wf, shared);
    if (younger == Younger::Empty) {
      wf->set_exec(0);
    } else if (younger == Younger::ClippedLoad || younger == Younger::ClippedStore) {
      constexpr uint64_t base = uint64_t{8} << 32;
      wf->set_apertures(0, 0, base, base + UINT32_MAX, true);
      wf->set_scratch_base(0x400000);
      wf->set_scratch_lane_size(256);
      wf->set_exec(1);
      cu->write_vgpr(wf->vgpr_alloc().base, 0, 256);
    }
    const auto before = state.issue_snapshot();
    const auto next = wf->pc;
    if (younger == Younger::ClippedLoad) {
      track(rdna1::build_flat(rdna1::kFlatLoadDwordFlat, {.addr = 0, .saddr = 125, .vdst = 2}));
    } else {
      // global_store_dword or flat_store_dword v[0:1], v2.
      track(std::array{younger == Younger::Global ? 0xdc708000u : 0xdc700000u, 0x007d0200u});
    }
    if (younger == Younger::Cancelled) {
      ASSERT_TRUE(state.cancel_last_issue(next, before));
    }
    if (younger == Younger::ClippedLoad || younger == Younger::ClippedStore) {
      EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 2u);
    }
    state.wait(WaitCounterKind::Ds, 2);
    EXPECT_TRUE(source(producer));
    state.wait(WaitCounterKind::Ds, 1);
    const bool ordered = younger == Younger::GlobalFlat || younger == Younger::MixedFlat ||
                         younger == Younger::LocalFlat || younger == Younger::ClippedLoad;
    EXPECT_EQ(source(producer), !ordered);
    EXPECT_EQ(source(next), younger != Younger::Cancelled);
    const bool result = std::ranges::any_of(state.events(), [producer](const auto &event) {
      return event.pc == producer && event.counter == WaitCounterKind::Ds &&
             event.reg.cls == RegClass::VGPR;
    });
    EXPECT_EQ(result, !ordered);
  }
}

TEST_F(MemoryWaitOrderingTest, Rdna1LdsCapacityReleasesM0WithTheAddtidResult) {
  for (unsigned younger : {62u, 63u}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << "younger=" << younger << " waited=" << waited);
      ASSERT_NO_FATAL_FAILURE(setup(IsaFamily::Rdna1));
      wf->set_exec(1);
      wf->set_lds_size(256);
      cu->lds().write32(wf->lds_base(), 17);
      std::vector<uint32_t> words;
      append_instruction(words, rdna1::build_ds(rdna1::kDsReadAddtidB32Ds, {.vdst = 2}));
      // Only the first load reads M0. Every younger load still locks EXEC.
      for (unsigned i = 0; i < younger; ++i) {
        append_instruction(words, rdna1::build_ds(rdna1::kDsReadB32Ds, {.addr = 0, .vdst = 3}));
      }
      if (waited) {
        words.push_back(0xbf8cfe7fu); // s_waitcnt lgkmcnt(62)
      }
      const auto probe_pc = wf->pc + words.size() * sizeof(uint32_t);
      // Probe M0 first because a VALU releases the RDNA1 scalar sources.
      words.push_back(0xbefc0381u); // s_mov_b32 m0, 1
      words.push_back(0x7e080302u); // v_mov_b32 v4, v2
      memory.load_image(reinterpret_cast<const uint8_t *>(words.data()),
                        words.size() * sizeof(uint32_t), wf->pc);
      for (unsigned i = 0; i < 128 && wf->pc < probe_pc; ++i) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, probe_pc);
      ASSERT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      const unsigned pending = !waited && younger == 62;
      cu->step();
      ASSERT_EQ(wf->pc, probe_pc + 4);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), pending);
      cu->step();
      ASSERT_EQ(wf->pc, probe_pc + 8);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 2u * pending);
      EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 4, 0), 17u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Rdna1DsDrainKeepsOlderGlobalScalarSource) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
  track(std::array{0xdc308000u, 0x02180000u}); // GLOBAL_LOAD_DWORD v2, v0, s[24:25].
  lds_load(3);
  auto &state = wf->ensure_memory_wait_scoreboard();
  state.wait(WaitCounterKind::Ds, 0);
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  state.bind(wf->pc, &hazards, [](void *ctx, const auto &hazard) {
    static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
  });
  state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards.front().producer.pc, 0x100u);
  EXPECT_EQ(hazards.front().producer.counter, WaitCounterKind::VmVsrc);
}

TEST_F(MemoryWaitOrderingTest, Rdna1DsDrainKeepsEarlierSkippedSourceAtSamePc) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
  wf->set_exec(0);
  lds_load(2); // No DS request is proven to issue.
  auto &state = wf->ensure_memory_wait_scoreboard();
  ASSERT_EQ(state.outstanding(WaitCounterKind::Ds), 0u);
  wf->pc = 0x100; // A later loop iteration executes the same instruction.
  wf->set_exec(1);
  lds_load(3);
  ASSERT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
  state.wait(WaitCounterKind::Ds, 0);
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  state.bind(wf->pc, &hazards, [](void *ctx, const auto &hazard) {
    static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
  });
  state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards.front().producer.sequence, 1u);
}

TEST_F(MemoryWaitOrderingTest, Rdna1RepeatedIssuedDsSourcesStayBoundedUntilDrain) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (unsigned i = 0; i < 512; ++i) {
    lds_load(2);
  }
  const auto native_sources = [&] {
    return std::ranges::count_if(state.events(), [](const auto &event) {
      return event.counter == WaitCounterKind::VmVsrc && event.gfx10_pending_drains &&
             event.gfx10_source_primary == WaitCounterKind::Ds;
    });
  };
  EXPECT_GT(native_sources(), 0);
  EXPECT_LE(native_sources(), 4);
  const auto before = state.issue_snapshot();
  const auto latest_pc = wf->pc;
  lds_load(2);
  ASSERT_TRUE(state.cancel_last_issue(latest_pc, before));
  EXPECT_GT(native_sources(), 0);
  EXPECT_LE(native_sources(), 4);
  std::vector<MemoryWaitScoreboard::Hazard> hazards;
  state.bind(wf->pc, &hazards, [](void *ctx, const auto &hazard) {
    static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
  });
  state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards.front().producer.counter, WaitCounterKind::VmVsrc);
  hazards.clear();
  state.wait(WaitCounterKind::Ds, 0);
  EXPECT_EQ(native_sources(), 0);
  state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
  EXPECT_TRUE(hazards.empty());
}

TEST_F(MemoryWaitOrderingTest, Rdna1DsDrainDoesNotReleaseGdsOrFlatScalarSources) {
  for (bool flat : {false, true}) {
    SCOPED_TRACE(flat);
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Rdna1));
    if (flat) {
      track(rdna1::build_flat(rdna1::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2}));
    } else {
      track(rdna1::build_ds(rdna1::kDsReadB32Ds, {.gds = 1, .addr = 0, .vdst = 2}));
    }
    auto &state = wf->ensure_memory_wait_scoreboard();
    ASSERT_NE(state.outstanding(WaitCounterKind::Ds), 0u);
    state.wait(WaitCounterKind::Ds, 0);
    std::vector<MemoryWaitScoreboard::Hazard> hazards;
    state.bind(wf->pc, &hazards, [](void *ctx, const auto &hazard) {
      static_cast<decltype(hazards) *>(ctx)->push_back(hazard);
    });
    state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
    EXPECT_TRUE(std::ranges::any_of(hazards, [](const auto &hazard) {
      return hazard.producer.counter == WaitCounterKind::VmVsrc;
    }));
  }
}

TEST_F(MemoryWaitOrderingTest, EmptyExecAsyncArriveUsesPhysicalDsForItsIssueGate) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5));
  for (bool ds_pending : {false, true}) {
    for (bool physical_ds_pending : {false, true}) {
      for (bool active : {false, true}) {
        SCOPED_TRACE(testing::Message() << "ds=" << ds_pending << " physical="
                                        << physical_ds_pending << " active=" << active);
        auto &state = wf->ensure_memory_wait_scoreboard();
        state.clear();
        wf->set_exec(1);
        if (ds_pending) {
          lds_load();
        }
        track(std::array{0xee180000u, 0u, 0x800u}); // global_load_async_to_lds_b32
        ASSERT_EQ(state.outstanding(WaitCounterKind::Async), 1u);
        // Attach a witness to the oldest position, then fill the 63-entry FIFO.
        // A skipped instruction cannot force that position through backpressure.
        state.add({1,
                   wf->pc - 8,
                   1,
                   {RegClass::VGPR, 31, 1},
                   WaitCounterKind::Async,
                   MemoryWaitScoreboard::kFullDwordByteMask});
        for (unsigned i = 1; i < 63; ++i) {
          track(std::array{0xee180000u, 0u, 0x800u});
        }
        ASSERT_EQ(wf->wait_counters().dscnt, 0u);
        if (physical_ds_pending) {
          wf->wait_counters().increment(WaitCounterType::DSCNT);
        }
        wf->set_exec(active);
        track(std::array{0xd9580000u, 0u}); // ds_atomic_async_barrier_arrive_b64
        // An issued arrival at capacity retires the oldest ASYNC position
        // before taking its new position, so the queue remains at 63.
        EXPECT_EQ(state.outstanding(WaitCounterKind::Async), 63u);
        EXPECT_EQ(std::ranges::any_of(state.events(),
                                      [](const auto &e) {
                                        return e.counter == WaitCounterKind::Async &&
                                               e.reg.index == 31;
                                      }),
                  !active && !physical_ds_pending);
        if (physical_ds_pending) {
          wf->wait_counters().decrement(WaitCounterType::DSCNT);
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, AsyncReplayProtectsAddressesAndExecUntilTranslationOrCompletion) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (const auto opcode :
       {cdna5::kGlobalLoadAsyncToLdsB32Vglobal, cdna5::kGlobalStoreAsyncFromLdsB32Vglobal,
        cdna5::kClusterLoadAsyncToLdsB32Vglobal}) {
    for (bool multigroup : {false, true}) {
      for (const auto wait : {WaitCounterKind::X, WaitCounterKind::Async, WaitCounterKind::Load}) {
        for (unsigned threshold : {0u, 1u}) {
          SCOPED_TRACE(testing::Message() << opcode << ", multi=" << multigroup << ", wait="
                                          << static_cast<unsigned>(wait) << ", n=" << threshold);
          state.clear();
          wf->set_mode_raw(unsigned(multigroup) << 25);
          track(cdna5::build_vglobal(opcode, {.saddr = 2, .vdst = 6, .vsrc = 6, .vaddr = 8}));
          ASSERT_EQ(state.outstanding(WaitCounterKind::Async), 1u);
          EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
          state.wait(wait, threshold);
          EXPECT_EQ(state.outstanding(WaitCounterKind::Async),
                    wait == WaitCounterKind::Async && threshold == 0 ? 0u : 1u);
          const bool hazard = multigroup && (threshold || wait == WaitCounterKind::Load);
          for (const auto reg :
               {RegisterRef{RegClass::VGPR, 6, 1}, RegisterRef{RegClass::VGPR, 8, 1},
                RegisterRef{RegClass::SGPR, 2, 1}, RegisterRef{RegClass::EXEC, 0, 1}}) {
            const auto before = cu->xcnt_diagnostic_count();
            state.access(reg, 1, 0xf, true);
            EXPECT_EQ(cu->xcnt_diagnostic_count() - before, hazard ? 1u : 0u) << reg.index;
          }
        }
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, AsyncReplaySuppliesNoOrdinaryTranslationCreditOrGroupSwitch) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  wf->set_mode_raw(1u << 25);
  auto &state = wf->ensure_memory_wait_scoreboard();
  const auto async_load = cdna5::build_vglobal(cdna5::kGlobalLoadAsyncToLdsB32Vglobal,
                                               {.saddr = 0, .vdst = 6, .vaddr = 8});
  for (bool scalar : {false, true}) {
    state.clear();
    if (scalar) {
      track(make_s_load_b32_scaled_imm(16, 0, 0));
    } else {
      track(
          cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal, {.saddr = 0, .vsrc = 3, .vaddr = 2}));
    }
    track(async_load);
    state.wait(WaitCounterKind::X, 1);
    const auto before = cu->xcnt_diagnostic_count();
    state.access(scalar ? RegisterRef{RegClass::SGPR, 0, 1} : RegisterRef{RegClass::VGPR, 3, 1}, 1,
                 0xf, true);
    EXPECT_GT(cu->xcnt_diagnostic_count(), before);
  }

  state.clear();
  track(async_load);
  track(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = 10, .vaddr = 12}));
  state.wait(WaitCounterKind::Load, 0);
  track(make_s_load_b32_scaled_imm(16, 0, 0));
  state.wait(WaitCounterKind::Km, 0);
  const auto before = cu->xcnt_diagnostic_count();
  state.access({RegClass::VGPR, 6, 1}, 1, 0xf, true);
  EXPECT_EQ(cu->xcnt_diagnostic_count(), before + 1);
}

TEST_F(MemoryWaitOrderingTest, PartialAsyncCompletionReleasesOnlyMatchingReplaySources) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  wf->set_mode_raw(1u << 25);
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (bool mixed : {false, true}) {
    state.clear();
    track(cdna5::build_vglobal(cdna5::kGlobalLoadAsyncToLdsB32Vglobal,
                               {.saddr = 0, .vdst = 6, .vaddr = 8}));
    track(cdna5::build_vglobal(mixed ? cdna5::kGlobalStoreAsyncFromLdsB32Vglobal
                                     : cdna5::kGlobalLoadAsyncToLdsB32Vglobal,
                               {.saddr = 0, .vdst = 7, .vsrc = 7, .vaddr = 8}));
    state.wait(WaitCounterKind::Async, 1);
    auto before = cu->xcnt_diagnostic_count();
    state.access({RegClass::VGPR, 6, 1}, 1, 0xf, true);
    EXPECT_EQ(cu->xcnt_diagnostic_count() - before, mixed ? 1u : 0u);
    before = cu->xcnt_diagnostic_count();
    state.access({RegClass::VGPR, 7, 1}, 1, 0xf, true);
    EXPECT_EQ(cu->xcnt_diagnostic_count() - before, 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, AtomicSingleAccessChecksOnlyLiveOrdinaryTranslations) {
  setup(rocjitsu::IsaFamily::Cdna5, true);
  for (bool multi_group : {false, true}) {
    for (int wait : {-1, 0, 1, 2}) {
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.clear();
      wf->set_exec(1);
      wf->set_mode_raw(unsigned(multi_group) << 25);
      const auto before = cu->xcnt_diagnostic_count();
      track(std::array{0xee050000u, 4u, 8u}); // global_load_b32 v4, v8, s[0:1]
      if (wait == 2) {
        state.wait(WaitCounterKind::Load, 0);
      } else if (wait >= 0) {
        state.wait(WaitCounterKind::X, wait);
      }
      const std::array no_return{0xee0d4000u, 0x03080000u, 8u};
      track(no_return);
      EXPECT_EQ(cu->xcnt_diagnostic_count() - before, multi_group && (wait == -1 || wait == 1));
      state.wait(WaitCounterKind::X, 0);
      track(no_return);
      track(no_return);
      EXPECT_EQ(cu->xcnt_diagnostic_count() - before, multi_group && (wait == -1 || wait == 1));
    }
  }
}

TEST_F(MemoryWaitOrderingTest, ReturningAtomicOrdersOnlyTheCoveredVmemTranslations) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  wf->set_exec(1);
  wf->set_mode_raw(1u << 25);
  auto &state = wf->ensure_memory_wait_scoreboard();
  const auto load = [&](uint8_t destination, uint8_t address) {
    track(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                               {.saddr = 0, .vdst = destination, .vaddr = address}));
  };
  for (uint8_t destination : {0, 10, 11}) {
    for (int wait : {-1, 0, 1, 2}) {
      SCOPED_TRACE(testing::Message() << unsigned(destination) << ' ' << wait);
      state.clear();
      load(4, 10);
      load(2, 0);
      if (wait >= 0) {
        state.wait(WaitCounterKind::X, wait);
      }
      const auto before = cu->xcnt_diagnostic_count();
      // LLVM's GLOBAL_LOAD v2, v0 followed by a returning atomic writing v0.
      track(
          cdna5::build_vglobal(cdna5::kGlobalAtomicAddU32Vglobal,
                               {.saddr = 0, .vdst = destination, .th = 1, .vsrc = 1, .vaddr = 0}));
      EXPECT_EQ(cu->xcnt_diagnostic_count() - before, wait != 0 && destination != 0);
      // Translation progress does not retire either outstanding LOAD result.
      EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 3u);
    }
  }
  for (bool drain_async : {false, true}) {
    state.clear();
    track(cdna5::build_vglobal(cdna5::kGlobalLoadAsyncToLdsB32Vglobal,
                               {.saddr = 2, .vdst = 6, .vaddr = 8}));
    load(2, 0);
    if (drain_async) {
      state.wait(WaitCounterKind::Async, 0);
    }
    const auto before = cu->xcnt_diagnostic_count();
    track(cdna5::build_vglobal(cdna5::kGlobalAtomicAddU32Vglobal,
                               {.saddr = 0, .vdst = 0, .th = 1, .vsrc = 1, .vaddr = 0}));
    EXPECT_EQ(cu->xcnt_diagnostic_count() - before, drain_async ? 0u : 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, FlatReturningAtomicOrdersOnlyActiveVmemRoutedWrites) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  wf->set_mode_raw(1u << 25);
  auto &state = wf->ensure_memory_wait_scoreboard();
  constexpr uint64_t shared = uint64_t{2} << 32;
  constexpr uint64_t scratch = uint64_t{4} << 32;
  wf->set_apertures(shared, shared + UINT32_MAX, scratch, scratch + UINT32_MAX, true);
  for (uint64_t route : {uint64_t{0}, scratch, shared}) {
    for (uint64_t active : {0u, 1u, 2u, 3u}) {
      for (bool drain : {false, true}) {
        SCOPED_TRACE(testing::Message() << route << ' ' << active << ' ' << drain);
        state.clear();
        // Lane 0 is the only active source of the prior VMEM translation.
        wf->set_exec(1);
        track(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                   {.saddr = 0, .vdst = 4, .vaddr = 8}));
        if (drain) {
          state.wait(WaitCounterKind::X, 0);
        }
        const auto base = wf->vgpr_alloc().base;
        cu->write_vgpr(base + 10, 0, 0);
        cu->write_vgpr(base + 11, 0, route >> 32);
        cu->write_vgpr(base + 10, 1, 0);
        cu->write_vgpr(base + 11, 1, 0);
        wf->set_exec(active);
        const auto before = cu->xcnt_diagnostic_count();
        track(cdna5::build_vflat(cdna5::kFlatAtomicAddU32Vflat,
                                 {.saddr = 124, .vdst = 8, .th = 1, .vsrc = 3, .vaddr = 10}));
        const bool ordered = (active & 1) && route != shared;
        EXPECT_EQ(cu->xcnt_diagnostic_count() > before, active && !ordered && !drain);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, FlatLoadOrdersWrittenReplaySourcesOnlyOnVmemLanes) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  wf->set_mode_raw(1u << 25);
  auto &scoreboard = wf->ensure_memory_wait_scoreboard();
  constexpr uint64_t shared = uint64_t{2} << 32;
  constexpr uint64_t scratch = uint64_t{4} << 32;
  wf->set_apertures(shared, shared + UINT32_MAX, scratch, scratch + UINT32_MAX, true);
  for (uint64_t route : {uint64_t{0}, shared, scratch}) {
    for (bool drained : {false, true}) {
      scoreboard.clear();
      wf->set_exec(1);
      track(
          cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = 4, .vaddr = 8}));
      if (drained) {
        scoreboard.wait(WaitCounterKind::X, 0);
      }
      const auto base = wf->vgpr_alloc().base;
      cu->write_vgpr(base + 10, 0, 0);
      cu->write_vgpr(base + 11, 0, route >> 32);
      const auto before = cu->xcnt_diagnostic_count();
      track(cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 8, .vaddr = 10}));
      EXPECT_EQ(cu->xcnt_diagnostic_count() - before, unsigned(route == shared && !drained));
    }
  }
}

TEST_F(MemoryWaitOrderingTest, MixedFlatWriteChecksSharedReplaySourcesBeforeVmemOrdering) {
  ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna5, true));
  wf->set_mode_raw(1u << 25);
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (bool atomic : {false, true}) {
    for (uint64_t shared : {1u, 2u}) {
      for (bool drained : {false, true}) {
        SCOPED_TRACE(testing::Message() << atomic << ' ' << shared << ' ' << drained);
        state.clear();
        wf->set_exec(3);
        set_test_flat_domains(*cu, *wf, shared);
        track(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                   {.saddr = 0, .vdst = 4, .vaddr = 8}));
        if (drained) {
          state.wait(WaitCounterKind::X, 0);
        }
        const auto before = cu->xcnt_diagnostic_count();
        const auto op = atomic ? cdna5::kFlatAtomicAddU32Vflat : cdna5::kFlatLoadB32Vflat;
        track(cdna5::build_vflat(
            op, {.saddr = 124, .vdst = 8, .th = uint8_t(atomic), .vsrc = 3, .vaddr = 0}));
        EXPECT_EQ(cu->xcnt_diagnostic_count() - before, unsigned(!drained));
        // The VMEM lane orders the previous translation, but the shared
        // lane can overwrite its source independently of that ordering.
        EXPECT_EQ(state.outstanding(WaitCounterKind::X), 1u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, DisabledScalarPrefetchDoesNotEvictOldestTranslation) {
  setup(rocjitsu::IsaFamily::Cdna5, true);
  wf->set_mode_raw(1u << 25);             // Replay on, prefetch off.
  track(std::array{0xee050000u, 4u, 8u}); // global_load_b32 v4, v8, s[0:1]
  for (unsigned i = 0; i < 31; ++i) {
    track(std::array{0xee050000u, 16u, 10u});
    track(std::array{0xee068000u, 0x01800000u, 10u});
  }
  auto &state = wf->ensure_memory_wait_scoreboard();
  ASSERT_EQ(state.outstanding(WaitCounterKind::X), 63u);
  track(std::array{0xf404c000u, 0u});
  EXPECT_EQ(state.outstanding(WaitCounterKind::X), 63u);
  const auto prior = cu->xcnt_diagnostic_count();
  track(std::array{0x7e10020au}); // v_mov_b32 v8, s10
  EXPECT_EQ(cu->xcnt_diagnostic_count(), prior + 1);
}

TEST_F(MemoryWaitOrderingTest, RelativeWaitReadsItsSelectorBeforeRetiringTheScalarLoad) {
  l2.set_backing_memory(&memory);
  memory.write32(0x2004, 63);
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (bool drained : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << " drained=" << drained);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      const auto sgprs = wf->sgpr_alloc().base;
      cu->write_sgpr(sgprs, 0x2000);
      cu->write_sgpr(sgprs + 1, 0);
      const auto pc = wf->pc;
      memory.write32(pc, 0xf4000100u); // s_load_dword s4, s[0:1], 4
      memory.write32(pc + 4, 0xfa000004u);
      if (drained) {
        memory.write32(pc + 8, 0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
      }
      const auto wait_pc = pc + (drained ? 12 : 8);
      memory.write32(wait_pc, 0xbd040001u); // s_waitcnt_lgkmcnt s4, 1
      cu->step();
      if (drained) {
        cu->step();
      }
      ASSERT_EQ(wf->pc, wait_pc);
      ASSERT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      cu->step();
      ASSERT_EQ(wf->pc, wait_pc + 4);
      EXPECT_EQ(cu->read_sgpr(sgprs + 4), 63u);
      EXPECT_EQ(wf->wait_target().lgkmcnt, 0u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), drained ? 0u : 1u);
      EXPECT_EQ(wf->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Ds), 0u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, ScalarPrefetchRequiresDrainOnlyWhenEnabled) {
  setup(rocjitsu::IsaFamily::Cdna5, true);
  for (bool enabled : {false, true}) {
    for (bool drained : {false, true}) {
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.clear();
      wf->set_mode_raw((1u << 25) | (unsigned(enabled) << 24));
      const auto before = cu->xcnt_diagnostic_count();
      track(std::array{0xee05007cu, 5u, 0u}); // global_load_b32 v5, v[0:1], off
      if (drained) {
        state.wait(WaitCounterKind::X, 0);
      }
      track(std::array{0xf404c000u, 0u}); // s_prefetch_data
      EXPECT_EQ(cu->xcnt_diagnostic_count() - before, enabled && !drained ? 1u : 0u);
      if (!enabled && !drained) {
        EXPECT_TRUE(std::ranges::any_of(state.events(), [](const auto &e) {
          return e.counter == WaitCounterKind::X && e.reg.cls == RegClass::VGPR;
        }));
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx9FlatResultFollowsRouteWithBothCredits) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2}) {
    for (bool shared : {false, true}) {
      for (uint32_t lanes : {0u, 0xfu}) {
        SCOPED_TRACE(testing::Message() << arch << " shared=" << shared << " exec=" << lanes);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, shared ? 0xf : 0);
        wf->set_exec(lanes);
        flat_load(2);
        flat_load(3);
        auto &state = wf->ensure_memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 2u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 2u);
        state.wait(WaitCounterKind::Load, 1);
        state.wait(WaitCounterKind::Ds, 1);
        state.access({RegClass::VGPR, 2, 1}, lanes, 0xf, false);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), lanes != 0 ? 1u : 0u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx950FlatResultFollowsRouteWhileBothCountersIssue) {
  for (bool lds : {false, true}) {
    SCOPED_TRACE(lds);
    ASSERT_NO_FATAL_FAILURE(setup(rocjitsu::IsaFamily::Cdna4));
    set_test_flat_domains(*cu, *wf, lds ? 0xf : 0);
    flat_load(2);
    auto &state = wf->ensure_memory_wait_scoreboard();
    EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
    EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
    state.wait(lds ? WaitCounterKind::Ds : WaitCounterKind::Load, 0);
    const auto before = cu->memory_wait_diagnostic_count();
    state.access({RegClass::VGPR, 2, 1}, 0xf, 0xf, false);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), before);
    EXPECT_EQ(state.outstanding(lds ? WaitCounterKind::Load : WaitCounterKind::Ds), 1u);
  }
}

TEST_F(MemoryWaitOrderingTest, LegacyFlatChargesBothIssueDomainsAcrossAddressRoutes) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    std::array<uint32_t, 2> words{};
    switch (arch) {
    case rocjitsu::IsaFamily::Cdna1:
      words = cdna1::build_flat(cdna1::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2});
      break;
    case rocjitsu::IsaFamily::Cdna2:
      words = cdna2::build_flat(cdna2::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2});
      break;
    case rocjitsu::IsaFamily::Cdna3:
      words = cdna3::build_flat(cdna3::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2});
      break;
    case rocjitsu::IsaFamily::Cdna4:
      words = cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2});
      break;
    case rocjitsu::IsaFamily::Rdna1:
      words = rdna1::build_flat(rdna1::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2});
      break;
    case rocjitsu::IsaFamily::Rdna2:
      words = rdna2::build_flat(rdna2::kFlatLoadDwordFlat, {.addr = 0, .saddr = 127, .vdst = 2});
      break;
    default:
      FAIL() << "unsupported legacy FLAT target";
    }
    util::StringDiagnostic error;
    auto decoded = Decoder::create(arch)->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    const auto *info = decoded.value()->amdgpu_memory_issue_info();
    ASSERT_NE(info, nullptr);
    for (uint64_t shared : {0u, 1u, 3u}) {
      EXPECT_EQ(info->for_flat_issue(arch, 3, shared, false).counter_obligations().size(), 2u);
    }
    const bool counted_empty =
        arch != rocjitsu::IsaFamily::Cdna3 && arch != rocjitsu::IsaFamily::Cdna4;
    EXPECT_EQ(info->for_flat_issue(arch, 0, 0, true).counter_obligations().size(),
              counted_empty ? 2u : 0u);
    EXPECT_TRUE(info->for_flat_issue(arch, 0, 0, false).empty());
    if (arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
        arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) {
      EXPECT_EQ(info->for_flat_issue(arch, 0, 0, false, false, true).counter_obligations().size(),
                2u);
    }
    for (bool shared : {false, true}) {
      for (auto waited : {WaitCounterKind::Load, WaitCounterKind::Ds}) {
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        set_test_flat_domains(*cu, *wf, shared ? 0xf : 0);
        flat_load(2);
        auto &score = wf->ensure_memory_wait_scoreboard();
        score.wait(waited, 0);
        score.access({RegClass::VGPR, 2, 1}, 0xf, 0xf, false);
        // The unused counter position has no returned lanes.
        const bool routed_result_ready =
            waited == (shared ? WaitCounterKind::Ds : WaitCounterKind::Load);
        EXPECT_EQ(cu->memory_wait_diagnostic_count(), routed_result_ready ? 0u : 1u);
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx10SopkWaitAddsMaskedScalarAndImmediate) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (const uint32_t scalar : {0u, 1u, 63u}) {
      for (uint16_t immediate : {0u, 1u}) {
        SCOPED_TRACE(testing::Message()
                     << arch << " scalar=" << scalar << " immediate=" << immediate);
        ASSERT_NO_FATAL_FAILURE(setup(arch));
        cu->write_sgpr(wf->sgpr_alloc().base + 10, scalar);
        auto &state = wf->ensure_memory_wait_scoreboard();
        // Two ordered loads, one still physically outstanding.
        state.issue(WaitCounterKind::Load);
        state.issue(WaitCounterKind::Load);
        wf->wait_counters().increment(WaitCounterType::VMCNT);
        const auto words =
            rdna1::build_sopk(rdna1::kSWaitcntVmcntSopk, {.simm16 = immediate, .sdst = 10});
        const auto pc = wf->pc;
        memory.write32(pc, words[0]);
        cu->step();
        ASSERT_EQ(wf->pc, pc + 4);
        const uint32_t threshold = (scalar + immediate) & 63u;
        EXPECT_EQ(wf->wait_target().vmcnt, threshold);
        EXPECT_EQ(wf->state() == WfState::WAITCNT, threshold == 0);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), std::min(2u, threshold));
      }
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx11SopkNullSelectorUsesLiteralThreshold) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint16_t opcode : {24u, 25u, 26u, 27u}) {
      SCOPED_TRACE(testing::Message() << arch << " op=" << opcode);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      constexpr uint16_t immediate = 0xc1d1;
      constexpr uint8_t null_selector = 124;
      const auto words =
          arch == rocjitsu::IsaFamily::Rdna3
              ? rdna3::build_sopk(opcode, {.simm16 = immediate, .sdst = null_selector})
              : rdna3_5::build_sopk(opcode, {.simm16 = immediate, .sdst = null_selector});
      util::StringDiagnostic error;
      auto decoded = Decoder::create(arch)->decode_window(words, 0, error.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error.message();
      EXPECT_EQ(WaitCounterPolicy::relative_wait_operand(*decoded.value(), arch), nullptr);
      auto fields = WaitCounterPolicy::explicit_wait_fields(*decoded.value(), arch);
      ASSERT_TRUE(fields.succeeded() && fields.value());
      const auto counter = opcode == 24   ? WaitCounterKind::Store
                           : opcode == 25 ? WaitCounterKind::Load
                           : opcode == 26 ? WaitCounterKind::Exp
                                          : WaitCounterKind::Ds;
      EXPECT_EQ((*fields.value())[static_cast<size_t>(counter)], opcode == 26 ? 1u : 17u);
      // A prior split wait must not leave its other thresholds active.
      wf->wait_for({.vmcnt = 0, .lgkmcnt = 0, .expcnt = 0, .vscnt = 0});
      if (opcode == 27) {
        wf->wait_counters().vmcnt = 1; // A younger VM request must not delay the LGKM wait.
      }
      ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
      const auto &target = wf->wait_target();
      const auto actual = opcode == 24   ? target.vscnt
                          : opcode == 25 ? target.vmcnt
                          : opcode == 26 ? target.expcnt
                                         : target.lgkmcnt;
      EXPECT_EQ(actual, opcode == 26 ? 1u : 17u);
      EXPECT_EQ(target.vscnt, opcode == 24 ? 17u : WaitCounters::VSCNT_MAX);
      EXPECT_EQ(target.vmcnt, opcode == 25 ? 17u : WaitCounters::VMCNT_MAX);
      EXPECT_EQ(target.expcnt, opcode == 26 ? 1u : WaitCounters::EXPCNT_MAX);
      EXPECT_EQ(target.lgkmcnt, opcode == 27 ? 17u : WaitCounters::LGKMCNT_MAX);
      if (opcode == 27) {
        EXPECT_EQ(wf->state(), WfState::RUNNING);
      }

      // GFX11's ISA XML and LLVM allow only null in this SOPK operand.
      const auto sgpr_words = arch == rocjitsu::IsaFamily::Rdna3
                                  ? rdna3::build_sopk(opcode, {.simm16 = immediate, .sdst = 10})
                                  : rdna3_5::build_sopk(opcode, {.simm16 = immediate, .sdst = 10});
      util::StringDiagnostic invalid_error;
      auto invalid = Decoder::create(arch)->decode_window(sgpr_words, 0, invalid_error.emitter());
      EXPECT_TRUE(invalid.failed());
    }
  }
}

TEST_F(MemoryWaitOrderingTest, PackedWaitDoesNotInheritPriorSplitStoreTarget) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                    rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool vm_pending : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << " vm_pending=" << vm_pending);
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      const auto split_word =
          arch == rocjitsu::IsaFamily::Rdna1
              ? rdna1::build_sopk(rdna1::kSWaitcntVscntSopk, {.simm16 = 0, .sdst = 10})[0]
          : arch == rocjitsu::IsaFamily::Rdna2
              ? rdna2::build_sopk(rdna2::kSWaitcntVscntSopk, {.simm16 = 0, .sdst = 10})[0]
          : arch == rocjitsu::IsaFamily::Rdna3
              ? rdna3::build_sopk(rdna3::kSWaitcntVscntSopk, {.simm16 = 0, .sdst = 124})[0]
              : rdna3_5::build_sopk(rdna3_5::kSWaitcntVscntSopk, {.simm16 = 0, .sdst = 124})[0];
      const auto packed_word =
          arch == rocjitsu::IsaFamily::Rdna1
              ? rdna1::build_sopp(rdna1::kSWaitcntSopp, {.simm16 = 0x3f70})[0]
          : arch == rocjitsu::IsaFamily::Rdna2
              ? rdna2::build_sopp(rdna2::kSWaitcntSopp, {.simm16 = 0x3f70})[0]
          : arch == rocjitsu::IsaFamily::Rdna3
              ? rdna3::build_sopp(rdna3::kSWaitcntSopp, {.simm16 = 0x3f7})[0]
              : rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp, {.simm16 = 0x3f7})[0];
      auto decoder = Decoder::create(arch);
      auto execute_wait = [&](uint32_t word) {
        const std::array<uint32_t, 1> words{word};
        util::StringDiagnostic error;
        auto decoded = decoder->decode_window(words, 0, error.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error.message();
        ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wf).succeeded());
      };
      cu->write_sgpr(wf->sgpr_alloc().base + 10, 0);
      execute_wait(split_word);
      ASSERT_EQ(wf->state(), WfState::RUNNING);
      ASSERT_EQ(wf->wait_target().vscnt, 0);

      // The first wait completed. A younger store may still be pending when
      // a packed VM wait executes; only its encoded counters may stall it.
      wf->wait_counters().increment(WaitCounterType::VSCNT);
      if (vm_pending) {
        wf->wait_counters().increment(WaitCounterType::VMCNT);
      }
      execute_wait(packed_word);
      EXPECT_EQ(wf->wait_target().vscnt, WaitCounters::VSCNT_MAX);
      EXPECT_EQ(wf->wait_target().vmcnt, 0);
      EXPECT_EQ(wf->state(), vm_pending ? WfState::WAITCNT : WfState::RUNNING);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, Gfx10CompressedExportReadsOnlyEnabledPackedSources) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (uint32_t lanes : {0u, 1u}) {
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      wf->set_exec(lanes);
      auto &state = wf->ensure_memory_wait_scoreboard();
      // With COMPR and EN=0xc, VSRC1 supplies BA. VSRC0 and VSRC2 are unused.
      track(rdna1::build_exp({.en = 0xc, .compr = 1, .vsrc0 = 4, .vsrc1 = 5, .vsrc2 = 6}));
      EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), 1u);
      state.access({RegClass::VGPR, 4, 1}, 1, 0xf, true);
      state.access({RegClass::VGPR, 6, 1}, 1, 0xf, true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      state.access({RegClass::VGPR, 5, 1}, 1, 0xf, true);
      state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u + (lanes != 0));
    }
  }
}

TEST_F(MemoryWaitOrderingTest, ExportGrantLocksEnabledSourcesAndExec) {
  setup(rocjitsu::IsaFamily::Rdna4);
  auto &state = wf->ensure_memory_wait_scoreboard();
  for (uint64_t lanes : {0u, 1u}) {
    for (bool drained : {false, true}) {
      state.clear();
      wf->set_exec(lanes);
      const auto before = cu->memory_wait_diagnostic_count();
      // DONE keeps this MRT export live even when EXEC is zero.
      track(rdna4::build_vexport({.en = 1, .done = 1, .vsrc0 = 4}));
      if (drained) {
        state.wait(WaitCounterKind::Exp, 0);
      }
      state.access({RegClass::VGPR, 4, 1}, 1, 0xf, false);
      state.access({RegClass::VGPR, 5, 1}, 1, 0xf, true);
      state.access({RegClass::VGPR, 4, 1}, 2, 0xf, true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), before);
      state.access({RegClass::VGPR, 4, 1}, 1, 0xf, true);
      state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - before, drained ? 0u : 1u + lanes);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, EmptyExecExportSkipsUnlessDoneOrPositionZero) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    ASSERT_NO_FATAL_FAILURE(setup(arch));
    wf->set_exec(0);
    auto &state = wf->ensure_memory_wait_scoreboard();
    for (const auto &[target, done, issues] :
         {std::tuple{uint8_t{0}, false, false}, std::tuple{uint8_t{0}, true, true},
          std::tuple{ShaderExportOperands::kFirstPosition, false, true}}) {
      SCOPED_TRACE(testing::Message() << "target=" << unsigned(target) << " done=" << done);
      state.clear();
      const auto before = cu->memory_wait_diagnostic_count();
      if (arch == rocjitsu::IsaFamily::Rdna3) {
        track(rdna3::build_exp(
            {.en = 1, .tgt = target, .done = static_cast<uint8_t>(done), .vsrc0 = 4}));
      } else if (arch == rocjitsu::IsaFamily::Rdna3_5) {
        track(rdna3_5::build_exp(
            {.en = 1, .tgt = target, .done = static_cast<uint8_t>(done), .vsrc0 = 4}));
      } else {
        track(rdna4::build_vexport(
            {.en = 1, .tgt = target, .done = static_cast<uint8_t>(done), .vsrc0 = 4}));
      }
      EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), issues ? 1u : 0u);
      state.access({RegClass::EXEC, 0, 1}, ~uint64_t{0}, 0xf, true);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - before, issues ? 1u : 0u);
    }
  }
}

TEST_F(MemoryWaitOrderingTest, SkippedExportCannotReleaseFullExpQueue) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool exp_wait : {false, true}) {
      SCOPED_TRACE(std::format("arch={} exp_wait={}", static_cast<unsigned>(arch), exp_wait));
      ASSERT_NO_FATAL_FAILURE(setup(arch));
      for (uint8_t vdst = 8; vdst != 15; ++vdst) {
        direct_load(false, vdst);
      }
      auto &state = *wf->memory_wait_scoreboard();
      ASSERT_EQ(state.outstanding(WaitCounterKind::Exp), 7u);
      const auto words = arch == rocjitsu::IsaFamily::Rdna4
                             ? rdna4::build_vexport({.en = 1, .tgt = 0, .vsrc0 = 8})
                             : rdna3::build_exp({.en = 1, .tgt = 0, .vsrc0 = 8});
      wf->set_exec(0);
      track(words);
      EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), 7u);
      wf->set_exec(0b1111);
      wf->set_status_raw(wf->status_raw() | Wavefront::kStatusSkipExportMask);
      track(words);
      EXPECT_EQ(state.outstanding(WaitCounterKind::Exp), 7u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
      if (exp_wait) {
        state.wait(WaitCounterKind::Exp, 0);
      }
      const auto before = cu->memory_wait_diagnostic_count();
      state.access({RegClass::VGPR, 8, 1}, 0b1111, 0xf, false);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - before, exp_wait ? 0u : 1u);
    }
  }
}
