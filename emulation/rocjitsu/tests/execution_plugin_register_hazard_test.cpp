// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "execution_plugin_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;
using namespace rocjitsu::test::execution_plugin;

class Program {
public:
  static constexpr uint64_t kEntry = 0x1000 + sizeof(amdhsa::kernel_descriptor_t);
  std::vector<uint32_t> words;

  uint64_t emit(std::span<const uint32_t> instruction) {
    const uint64_t pc = kEntry + words.size() * sizeof(uint32_t);
    words.insert(words.end(), instruction.begin(), instruction.end());
    return pc;
  }
};

class HazardProbe final : public ExecutionPlugin, public AmdgpuRegisterHazardObserver {
public:
  HazardProbe() : ExecutionPlugin("probe") {}
  void onAmdgpuRegisterHazard(const RegisterHazardObservation &finding,
                              const Wavefront &) override {
    findings.push_back(finding);
  }
  std::vector<RegisterHazardObservation> findings;
};

TEST(RegisterHazardPluginTest, RetainsEvidenceForEachConsumerUntilWait) {
  for (bool waited : {false, true}) {
    SCOPED_TRACE(waited);
    PluginFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(1));
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<HazardProbe>();
    auto *probe = plugin.get();
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(plugin)));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    Program program;
    // Two active lanes and a known in-range LDS address.
    program.emit(cdna4::build_sop1(cdna4::kSMovB64Sop1, {.ssrc0 = 131, .sdst = 126}));
    program.emit(cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
    const auto load = cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = 0, .vdst = 4});
    const auto producer_pc = program.emit(load);
    const auto wait = cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0xc07f});
    if (waited) {
      program.emit(wait);
    }
    const auto use = cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 260, .vdst = 8});
    const std::array consumers{program.emit(use), program.emit(use)};
    program.emit(wait);
    program.emit(use);
    program.emit(cdna4::build_sopp(cdna4::kSEndpgmSopp));
    const auto kernel =
        fixture.write_kernel(0x1000, program.words.data(), program.words.size(), 12, 4);
    test::AqlQueue queue(fixture.mem, fixture.cp());
    queue.dispatch(kernel, 64, 64);
    fixture.run_until_idle();
    EXPECT_EQ(fixture.cu()->memory_wait_diagnostic_count(), waited ? 0u : 1u);
    ASSERT_EQ(probe->findings.size(), waited ? 0u : consumers.size());
    for (size_t i = 0; i != probe->findings.size(); ++i) {
      const auto &hazard = probe->findings[i];
      EXPECT_EQ(hazard.dependency, RegisterHazardObservation::Dependency::MemoryResult);
      EXPECT_EQ(hazard.producer_pc, producer_pc);
      EXPECT_EQ(hazard.consumer_pc, consumers[i]);
      EXPECT_EQ(hazard.counter, WaitCounterKind::Ds);
      EXPECT_EQ(hazard.required_wait, 0u);
      EXPECT_EQ(hazard.reg.cls, RegClass::VGPR);
      EXPECT_EQ(hazard.reg.index, 4u);
      EXPECT_EQ(hazard.reg.width, 1u);
      EXPECT_FALSE(hazard.write);
      EXPECT_EQ(hazard.byte_mask, 0xfu);
      EXPECT_EQ(hazard.lane_mask, 3u);
      ASSERT_TRUE(hazard.producer_instruction);
      ASSERT_TRUE(hazard.consumer_instruction);
      EXPECT_EQ(hazard.producer_instruction->pc(), producer_pc);
      EXPECT_EQ(hazard.consumer_instruction->pc(), consumers[i]);
      EXPECT_TRUE(std::ranges::equal(hazard.producer_instruction->encoding(), load));
      EXPECT_TRUE(std::ranges::equal(hazard.consumer_instruction->encoding(), use));
    }
  }
}

TEST(RegisterHazardPluginTest, IdentifiesGfx942Acc4AndGfx1250V260) {
  for (auto expected_class : {RegClass::ACC_VGPR, RegClass::VGPR}) {
    const bool gfx942 = expected_class == RegClass::ACC_VGPR;
    const char *arch = gfx942 ? "cdna3" : "cdna5";
    SCOPED_TRACE(arch);
    const unsigned wave_size = gfx942 ? 64 : 32;
    const unsigned vgprs = gfx942 ? 32 : 512;
    PluginFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, arch, wave_size, 104, vgprs));
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<HazardProbe>();
    auto *probe = plugin.get();
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(plugin)));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    auto *wave = fixture.cu()->dispatch_wf(0, Program::kEntry, 104, vgprs, wave_size);
    ASSERT_NE(wave, nullptr);
    wave->set_lds_size(256);
    wave->set_exec(1);

    Program program;
    uint64_t producer_pc, consumer_pc;
    if (gfx942) {
      producer_pc = program.emit(cdna3::build_ds(cdna3::kDsReadB32Ds, {.acc = 1, .vdst = 4}));
      consumer_pc = program.emit(
          cdna3::build_vop3p(cdna3::kVAccvgprReadVop3p, {.vdst = 2, .src0 = vgpr_src(4)}));
      program.emit(cdna3::build_sopp(cdna3::kSEndpgmSopp));
    } else {
      // Bank 1 for both the load destination and the move's first source.
      program.emit(cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 0x41}));
      producer_pc = program.emit(cdna5::build_vds(cdna5::kDsLoadB32Vds, {.vdst = 4}));
      consumer_pc =
          program.emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = vgpr_src(4), .vdst = 2}));
      program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
    }
    fixture.mem->load_image(reinterpret_cast<const uint8_t *>(program.words.data()),
                            program.words.size() * sizeof(uint32_t), wave->pc);
    fixture.run_until_idle();
    ASSERT_EQ(probe->findings.size(), 1u);
    const auto &hazard = probe->findings.front();
    EXPECT_EQ(hazard.producer_pc, producer_pc);
    EXPECT_EQ(hazard.consumer_pc, consumer_pc);
    EXPECT_EQ(hazard.reg.cls, expected_class);
    EXPECT_EQ(hazard.reg.index, gfx942 ? 4u : 260u);
    EXPECT_EQ(hazard.reg.width, 1u);
  }
}

TEST(RegisterHazardPluginTest, FirstRdna1ScalarSourceRetainsProducerEncoding) {
  PluginFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, "rdna1", 32, 106, 32));
  fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<HazardProbe>();
  auto *probe = plugin.get();
  ASSERT_TRUE(fixture.plugin_group_->add(std::move(plugin)));
  fixture.soc->set_plugin_group(fixture.plugin_group_);
  auto *wave = fixture.cu()->dispatch_wf(0, Program::kEntry, 106, 32, 32);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(1);
  wave->debug_write_sgpr(24, 0x8000);
  wave->debug_write_sgpr(25, 0);
  wave->debug_write_vgpr(0, 0, 0);
  fixture.mem->write32(0x8000, 42);
  const std::array load{0xdc308000u, 0x02180000u}; // global_load_dword v2, v0, s[24:25]
  const std::array overwrite{0xbe980387u};         // s_mov_b32 s24, 7
  Program program;
  const auto producer = program.emit(load);
  const auto consumer = program.emit(overwrite);
  program.emit(std::array{S_ENDPGM});
  fixture.mem->load_image(reinterpret_cast<const uint8_t *>(program.words.data()),
                          program.words.size() * sizeof(uint32_t), wave->pc);
  fixture.run_until_idle();
  ASSERT_EQ(probe->findings.size(), 1u);
  const auto &hazard = probe->findings.front();
  EXPECT_EQ(hazard.dependency, RegisterHazardObservation::Dependency::VmSource);
  EXPECT_EQ(hazard.reg.cls, RegClass::SGPR);
  EXPECT_EQ(hazard.reg.index, 24u);
  EXPECT_TRUE(hazard.write);
  ASSERT_TRUE(hazard.producer_instruction);
  ASSERT_TRUE(hazard.consumer_instruction);
  EXPECT_EQ(hazard.producer_instruction->pc(), producer);
  EXPECT_EQ(hazard.consumer_instruction->pc(), consumer);
  EXPECT_TRUE(std::ranges::equal(hazard.producer_instruction->encoding(), load));
  EXPECT_TRUE(std::ranges::equal(hazard.consumer_instruction->encoding(), overwrite));
}

TEST(RegisterHazardPluginTest, Gfx10SplitLoadKeepsProducerForPrivateAndSharedVgprs) {
  PluginFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, "rdna2", 64, 106, 32));
  fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<HazardProbe>();
  auto *probe = plugin.get();
  ASSERT_TRUE(fixture.plugin_group_->add(std::move(plugin)));
  fixture.soc->set_plugin_group(fixture.plugin_group_);
  auto *cu = fixture.cu();
  cu->set_functional_quantum(1);
  auto *wave = cu->dispatch_wf(0, Program::kEntry, 106, 32, 64);
  ASSERT_NE(wave, nullptr);
  wave->set_shared_vgpr_count(16);
  wave->set_lds_size(256);

  // v15 is private. In v16 the upper and lower halves of the wave share storage.
  Program program;
  const auto load = rdna2::build_ds(rdna2::kDsReadB64Ds, {.addr = 6, .vdst = 15});
  const auto producer_pc = program.emit(load);
  const std::array consumers{
      program.emit(rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 256 + 15, .vdst = 3})),
      program.emit(rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 256 + 16, .vdst = 3}))};
  program.emit(rdna2::build_sopp(rdna2::kSEndpgmSopp));
  fixture.mem->load_image(reinterpret_cast<const uint8_t *>(program.words.data()),
                          program.words.size() * sizeof(uint32_t), wave->pc);
  constexpr uint64_t issuer = uint64_t{1} << 2;
  constexpr uint64_t readers = issuer | (issuer << 32);
  wave->set_exec(issuer);
  ASSERT_TRUE(cu->step());
  wave->set_exec(readers);
  fixture.run_until_idle();

  ASSERT_EQ(probe->findings.size(), consumers.size());
  for (size_t i = 0; i < consumers.size(); ++i) {
    const auto &hazard = probe->findings[i];
    EXPECT_EQ(hazard.consumer_pc, consumers[i]);
    EXPECT_EQ(hazard.reg.index, 15u + i);
    EXPECT_EQ(hazard.reg.width, 1u);
    EXPECT_EQ(hazard.lane_mask, i == 0 ? issuer : readers);
    ASSERT_TRUE(hazard.producer_instruction);
    EXPECT_EQ(hazard.producer_instruction->pc(), producer_pc);
    EXPECT_TRUE(std::ranges::equal(hazard.producer_instruction->encoding(), load));
  }
}

TEST(RegisterHazardPluginTest, ReportedHazardFailureStopsBeforeDependentEffects) {
  class FailingHazardPlugin final : public ExecutionPlugin, public AmdgpuRegisterHazardObserver {
  public:
    FailingHazardPlugin(bool reject, uint64_t consumer_pc)
        : ExecutionPlugin(reject ? "reject-hazard" : "observe-hazard"), reject_(reject),
          consumer_pc_(consumer_pc) {}
    bool observes_before_execute_instruction() const override { return true; }
    bool observes_after_execute_instruction() const override { return true; }
    bool supports_async_instructions() const override { return true; }
    bool observes_async_instruction_issued() const override { return true; }
    bool observes_memory_routing() const override { return true; }
    void onAmdgpuRegisterHazard(const RegisterHazardObservation &, const Wavefront &wave) override {
      ++hazards;
      if (reject_)
        wave.report_instruction_execution_error(InstructionExecutionError::PluginFailure,
                                                "register hazard reporting failed");
      else
        EXPECT_EQ(wave.instruction_execution_error(), InstructionExecutionError::PluginFailure);
    }
    void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &, Wavefront &,
                                          std::span<const uint32_t>) override {
      if (pc == consumer_pc_)
        ++before;
    }
    void onAmdgpuAfterExecuteInstruction(uint64_t pc, const Instruction &, Wavefront &) override {
      if (pc == consumer_pc_)
        ++after;
    }
    void onAmdgpuAsyncInstructionIssued(uint64_t pc, const Instruction &, Wavefront &) override {
      if (pc == consumer_pc_)
        ++async;
    }
    void onAmdgpuMemoryAccessRouted(const MemoryAccessObservation &, const Instruction &,
                                    Wavefront &wave) override {
      if (wave.pc == consumer_pc_)
        ++routed;
    }
    void onAmdgpuWavefrontCancelled(Wavefront &) override { ++cancelled; }
    unsigned hazards = 0, before = 0, after = 0, async = 0, routed = 0, cancelled = 0;

  private:
    bool reject_;
    uint64_t consumer_pc_;
  };

  enum class Consumer { Move, BufferStore, Mma };
  for (auto consumer : {Consumer::Move, Consumer::BufferStore, Consumer::Mma})
    for (uint32_t helpers : {0, 4}) {
      SCOPED_TRACE(std::format("consumer={} helpers={}", static_cast<int>(consumer), helpers));
      PluginFixture fixture;
      ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, "cdna5", 32, 128, 256, 1, helpers));
      fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      auto rejecting = std::make_unique<FailingHazardPlugin>(true, 0x1000);
      auto observing = std::make_unique<FailingHazardPlugin>(false, 0x1000);
      const std::array observers{rejecting.get(), observing.get()};
      ASSERT_TRUE(fixture.plugin_group_->add(std::move(rejecting)));
      ASSERT_TRUE(fixture.plugin_group_->add(std::move(observing)));
      fixture.soc->set_plugin_group(fixture.plugin_group_);
      auto *cu = fixture.cu();
      auto *wave = cu->dispatch_wf(0, 0x1000, 128, 256, 32);
      ASSERT_NE(wave, nullptr);
      wave->set_exec(consumer == Consumer::Mma ? 0xffffffffULL : 1);
      const RegisterAccess registers(*wave);
      ASSERT_TRUE(registers.write_sgpr(wave->sgpr_alloc().base, 0x2000).succeeded());
      ASSERT_TRUE(registers.write_sgpr(wave->sgpr_alloc().base + 2, 4).succeeded());
      registers.write_vgpr(wave->vgpr_alloc().base + 4, 0, 0x12345678);
      registers.write_vgpr(wave->vgpr_alloc().base + 64, 0, 0xfeed);
      fixture.mem->write32(0x2000, 0xabcd);
      Program program;
      if (consumer == Consumer::Move)
        program.emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 260, .vdst = 64}));
      else if (consumer == Consumer::BufferStore)
        program.emit(
            cdna5::build_vbuffer(cdna5::kBufferStoreB32Vbuffer, {.soffset = 124, .vdata = 4}));
      else
        program.emit(
            cdna5::build_vop3p(cdna5::kVWmmaF3232x16x128F4Vop3p,
                               {.vdst = 64, .src0 = 256, .src1 = 288, .src2 = 320, .opsel_hi = 3}));
      program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
      fixture.mem->load_image(reinterpret_cast<const uint8_t *>(program.words.data()),
                              program.words.size() * sizeof(uint32_t), 0x1000);
      auto &scoreboard = wave->ensure_memory_wait_scoreboard();
      scoreboard.add({scoreboard.issue(WaitCounterKind::Load),
                      0x80,
                      1,
                      {RegClass::VGPR, 4, 1},
                      WaitCounterKind::Load,
                      0xf});
      unsigned failures = 0;
      cu->set_execution_failure_handler([&](Wavefront &failed) {
        ++failures;
        EXPECT_EQ(failed.pc, 0x1000u);
        EXPECT_EQ(failed.instruction_execution_error(), InstructionExecutionError::PluginFailure);
        EXPECT_STREQ(failed.instruction_execution_error_detail(),
                     "register hazard reporting failed");
        EXPECT_EQ(registers.read_vgpr(failed.vgpr_alloc().base + 64, 0), 0xfeedu);
        EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Store), 0u);
        return false;
      });
      static_cast<void>(cu->step());
      EXPECT_EQ(failures, 1u);
      EXPECT_EQ(fixture.mem->read32(0x2000), 0xabcdu);
      for (const auto *observer : observers) {
        EXPECT_EQ(observer->hazards, 1u);
        // Buffer payload lanes are known only after the address-preparation handler.
        EXPECT_EQ(observer->before, consumer == Consumer::BufferStore ? 1u : 0u);
        EXPECT_EQ(observer->after, 0u);
        EXPECT_EQ(observer->async, 0u);
        EXPECT_EQ(observer->routed, 0u);
        EXPECT_EQ(observer->cancelled, 1u);
      }
    }

  for (uint32_t helpers : {0, 4}) {
    SCOPED_TRACE(std::format("FLAT overwrite helpers={}", helpers));
    PluginFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, "cdna5", 32, 128, 256, 1, helpers));
    Program program;
    program.emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 0}));
    program.emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 255, .vdst = 2}));
    program.emit(std::array{0x2000u});
    program.emit(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 3}));
    program.emit(cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 0, .vdst = 4}));
    const uint64_t consumer_pc = program.emit(cdna5::build_vflat(
        cdna5::kFlatLoadB32Vflat, {.saddr = kModernNullSelector, .vdst = 4, .vaddr = 2}));
    program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
    fixture.mem->write32(0x2000, 0xabcd);
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto rejecting = std::make_unique<FailingHazardPlugin>(true, consumer_pc);
    auto observing = std::make_unique<FailingHazardPlugin>(false, consumer_pc);
    const std::array observers{rejecting.get(), observing.get()};
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(rejecting)));
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(observing)));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    unsigned failures = 0;
    fixture.cu()->set_execution_failure_handler([&](Wavefront &failed) {
      ++failures;
      EXPECT_EQ(failed.pc, consumer_pc);
      EXPECT_EQ(failed.instruction_execution_error(), InstructionExecutionError::PluginFailure);
      EXPECT_STREQ(failed.instruction_execution_error_detail(), "register hazard reporting failed");
      const MemoryWaitScoreboard &scoreboard = failed.ensure_memory_wait_scoreboard();
      EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Ds), 1u);
      EXPECT_EQ(scoreboard.outstanding(WaitCounterKind::Load), 0u);
      return false;
    });
    const uint64_t kernel =
        fixture.write_kernel(0x1000, program.words.data(), program.words.size(), 12, 4);
    test::AqlQueue queue(fixture.mem, fixture.cp());
    queue.dispatch(kernel, 32, 32);
    fixture.run_until_idle();
    EXPECT_EQ(failures, 1u);
    for (const FailingHazardPlugin *observer : observers) {
      EXPECT_EQ(observer->hazards, 1u);
      EXPECT_EQ(observer->before, 0u);
      EXPECT_EQ(observer->after, 0u);
      EXPECT_EQ(observer->async, 0u);
      EXPECT_EQ(observer->routed, 0u);
      EXPECT_EQ(observer->cancelled, 1u);
    }
  }
}

} // namespace
