// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wait_hazard_test.cpp
/// @brief Shared wait-retirement and register-readiness tests for the core
/// scoreboard and race plugin.

#include "compute_unit_test_util.h"
#include "race-detector/race_test_instruction.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <optional>
#include <span>

namespace rocjitsu::test {
namespace {
using namespace amdgpu;
using namespace plugins::race_detector;

// Keep expected mappings independent of the production conversion.
struct CounterDomain {
  WaitCounterKind core;
  // Absent when the race plugin has no corresponding counter.
  std::optional<WaitCounterType> race;
};

constexpr CounterDomain kLoad{WaitCounterKind::Load, WaitCounterType::LOADCNT};
constexpr CounterDomain kDs{WaitCounterKind::Ds, WaitCounterType::DSCNT};

template <typename Consume>
void with_wait(rocjitsu::IsaFamily arch, std::span<const uint32_t> words, Consume consume) {
  auto decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);
  util::StringDiagnostic error;
  auto decoded = decoder->decode_window(words, 0, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  ASSERT_TRUE(decoded.value()->is_waitcnt() || decoded.value()->has_embedded_memory_wait());
  consume(*decoded.value());
}

TEST(WaitDecodeTest, OnlyOneStaticMemoryLimitCanUseTheDecodedThreshold) {
  const auto check = [](IsaFamily family, uint32_t word, std::optional<WaitCounterKind> counter,
                        uint32_t threshold = 0) {
    SCOPED_TRACE(word);
    with_wait(family, {&word, 1}, [&](const Instruction &inst) {
      const auto wait = inst.immediate_wait();
      ASSERT_EQ(wait.known(), counter.has_value());
      if (counter) {
        EXPECT_EQ(wait.counter, *counter);
        EXPECT_EQ(wait.threshold, threshold);
      }
    });
  };
  check(IsaFamily::Cdna4, 0xbf8c0f70u, WaitCounterKind::Load);
  check(IsaFamily::Rdna3, 0xbf89fc07u, WaitCounterKind::Ds);
  check(IsaFamily::Rdna4, 0xbfc6ff81u, WaitCounterKind::Ds, 1);
  check(IsaFamily::Cdna5, 0xbfc8003fu, WaitCounterKind::Load);
  check(IsaFamily::Cdna5, 0xbfc80000u, std::nullopt); // Load and DS.
  check(IsaFamily::Cdna5, 0xbfc0003fu, std::nullopt); // No wait.
  check(IsaFamily::Cdna5, 0xbf880000u, std::nullopt); // ALU dependencies.
  check(IsaFamily::Rdna2, 0xbb800000u, std::nullopt); // Relative to s0.
}

class CoreWaitBackend {
public:
  explicit CoreWaitBackend(rocjitsu::IsaFamily arch) : arch_(arch) {
    state_.bind(0x1000, &reports_,
                [](void *context, const auto &) { ++*static_cast<unsigned *>(context); });
  }
  bool ready() const { return true; }
  static bool supports(CounterDomain) { return true; }
  void load(CounterDomain domain, unsigned reg, bool unordered = false, uint64_t lanes = 1,
            uint8_t bytes = 0xf) {
    state_.add({state_.issue(domain.core, unordered),
                0x100 + reg * 4,
                lanes,
                {RegClass::VGPR, static_cast<uint16_t>(reg), 1},
                domain.core,
                bytes});
  }
  void counter_only(CounterDomain domain) { state_.issue(domain.core); }
  void wait(uint32_t word) { wait(std::span<const uint32_t>(&word, 1)); }
  void wait(std::span<const uint32_t> words) {
    with_wait(arch_, words, [&](const Instruction &inst) { state_.before(inst, arch_); });
  }
  void expect_drained() const {
    EXPECT_TRUE(state_.empty());
    for (size_t i = 0; i < kWaitCounterCount; ++i) {
      EXPECT_EQ(state_.outstanding(static_cast<WaitCounterKind>(i)), 0u);
    }
    for (size_t i = 0; i < MemoryWaitShadow::kRegisters; ++i) {
      EXPECT_FALSE(shadow_.test(i, true));
    }
  }
  bool reports(unsigned reg, uint64_t lanes = 1, uint8_t bytes = 0xf, bool write = false) {
    const auto before = reports_;
    state_.access({RegClass::VGPR, static_cast<uint16_t>(reg), 1}, lanes, bytes, write);
    return reports_ != before;
  }

private:
  rocjitsu::IsaFamily arch_;
  MemoryWaitShadow shadow_;
  MemoryWaitScoreboard state_{shadow_};
  unsigned reports_ = 0;
};

class RaceWaitBackend {
public:
  explicit RaceWaitBackend(rocjitsu::IsaFamily arch) {
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 104;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    config.memory_wait_diagnostics = MemoryWaitDiagnostics::Off;
    rocjitsu::test::initialize_compute_unit(cu_, "shared_wait_cu", config, &memory_, &l2_);
    if (!cu_) {
      return;
    }
    PluginSinkConfig sinks;
    sink_ = &sinks.emplace<StringSink>();
    plugins_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    auto plugin = std::make_unique<RaceDetectorPlugin>();
    auto *observer = plugin.get();
    EXPECT_TRUE(plugins_->add(std::move(plugin)));
    cu_->set_plugin_group(plugins_);
    plugins_->onInit();
    wave_ = cu_->dispatch_wf(0, 0x100, 104, 256);
    if (!wave_) {
      return;
    }
    wave_->set_exec(1);
    std::array<Wavefront *, 1> waves{wave_};
    plugins_->onAmdgpuWorkgroupDispatched(1, 0, 256, 104, waves);
    state_ = static_cast<RaceWavefrontState *>(wave_->plugin_state(observer->slot_index()))
                 ->race_state.get();
  }
  bool ready() const { return state_ != nullptr; }
  static bool supports(CounterDomain domain) { return domain.race.has_value(); }
  void load(CounterDomain domain, unsigned key, bool unordered = false) {
    const auto order = unordered ? MemoryOrderClass::UNORDERED : MemoryOrderClass::VMEM;
    const std::array obligations{MemoryCounterObligation{*domain.race, order}};
    const std::array ranges{LdsByteRange{key * 4, 4}};
    state_->registerLdsRangeEvent(testInstruction(0x100 + key * 4, kProbeWord),
                                  MemoryEventType::GLOBAL_TO_LDS, ranges, obligations, order);
  }
  void counter_only(CounterDomain domain) {
    const std::array obligations{MemoryCounterObligation{*domain.race, MemoryOrderClass::VMEM}};
    state_->registerEvent(testInstruction(0x800, kProbeWord), MemoryEventType::VGPR_TO_GLOBAL,
                          obligations, MemoryOrderClass::VMEM);
  }
  void wait(uint32_t word) { wait(std::span<const uint32_t>(&word, 1)); }
  void wait(std::span<const uint32_t> words) {
    with_wait(cu_->arch(), words, [&](Instruction &inst) {
      plugins_->onAmdgpuBeforeExecuteInstruction(wave_->pc, inst, *wave_);
      ASSERT_TRUE(cu_->execute_instruction(&inst, *wave_).succeeded());
      plugins_->onAmdgpuAfterExecuteInstruction(wave_->pc, inst, *wave_);
    });
  }
  void expect_drained() const { EXPECT_TRUE(state_->getWaveMemoryEvents().empty()); }
  bool reports(unsigned reg) {
    const auto before = sink_->str().size();
    wave_->pc = 0x1000 + reg * 4;
    auto decoder = Decoder::create(cu_->arch());
    auto probe = decoder->decode_window(std::span<const uint32_t>(&kProbeWord, 1), wave_->pc);
    EXPECT_TRUE(probe.succeeded());
    if (probe.failed()) {
      return false;
    }
    plugins_->onAmdgpuBeforeExecuteInstruction(wave_->pc, *probe.value(), *wave_);
    state_->getDetector()->validateRead(reg * 4, WaveId{0}, 0, 4, MemoryOrderClass::UNORDERED);
    return sink_->str().size() != before;
  }

private:
  static constexpr uint32_t kProbeWord = 0xbf800000u; // s_nop 0
  GpuMemory memory_{"shared_wait_memory"};
  L2Cache l2_{"shared_wait_l2"};
  std::shared_ptr<ExecutionPluginGroup> plugins_;
  std::unique_ptr<ComputeUnitCore> cu_;
  Wavefront *wave_ = nullptr;
  WaveRaceState *state_ = nullptr;
  StringSink *sink_ = nullptr;
};

// Seed pending events directly to test wait retirement independently of
// producer classification.
template <typename Backend> class WaitHazardTest : public ::testing::Test {};
using WaitBackends = ::testing::Types<CoreWaitBackend, RaceWaitBackend>;
TYPED_TEST_SUITE(WaitHazardTest, WaitBackends);

TYPED_TEST(WaitHazardTest, TargetWaitEncodingsRetireTheirCounter) {
  struct Case {
    rocjitsu::IsaFamily arch;
    uint32_t word;
    CounterDomain counter;
  };
  const Case cases[] = {
      {rocjitsu::IsaFamily::Cdna1, 0xbf8c0f70u, {WaitCounterKind::Load, WaitCounterType::VMCNT}},
      {rocjitsu::IsaFamily::Cdna1, 0xbf8cc07fu, {WaitCounterKind::Ds, WaitCounterType::LGKMCNT}},
      {rocjitsu::IsaFamily::Cdna2, 0xbf8c0f70u, {WaitCounterKind::Load, WaitCounterType::VMCNT}},
      {rocjitsu::IsaFamily::Cdna2, 0xbf8cc07fu, {WaitCounterKind::Ds, WaitCounterType::LGKMCNT}},
      {rocjitsu::IsaFamily::Rdna1, 0xbf8c3f70u, {WaitCounterKind::Load, WaitCounterType::VMCNT}},
      {rocjitsu::IsaFamily::Rdna1, 0xbf8cc07fu, {WaitCounterKind::Ds, WaitCounterType::LGKMCNT}},
      {rocjitsu::IsaFamily::Rdna1, 0xbbfd0000u, {WaitCounterKind::Store, WaitCounterType::VSCNT}},
      {rocjitsu::IsaFamily::Rdna2, 0xbf8c3f70u, {WaitCounterKind::Load, WaitCounterType::VMCNT}},
      {rocjitsu::IsaFamily::Rdna2, 0xbf8cc07fu, {WaitCounterKind::Ds, WaitCounterType::LGKMCNT}},
      {rocjitsu::IsaFamily::Rdna2, 0xbbfd0000u, {WaitCounterKind::Store, WaitCounterType::VSCNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc20000u, {WaitCounterKind::Sample, std::nullopt}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc30000u, {WaitCounterKind::Bvh, std::nullopt}},
      {rocjitsu::IsaFamily::Cdna3, 0xbf8c0f70u, {WaitCounterKind::Load, WaitCounterType::VMCNT}},
      {rocjitsu::IsaFamily::Cdna3, 0xbf8cc07fu, {WaitCounterKind::Ds, WaitCounterType::LGKMCNT}},
      {rocjitsu::IsaFamily::Cdna4, 0xbf8c0f70u, {WaitCounterKind::Load, WaitCounterType::VMCNT}},
      {rocjitsu::IsaFamily::Cdna4, 0xbf8cc07fu, {WaitCounterKind::Ds, WaitCounterType::LGKMCNT}},
      {rocjitsu::IsaFamily::Rdna3, 0xbf8903f7u, {WaitCounterKind::Load, WaitCounterType::LOADCNT}},
      {rocjitsu::IsaFamily::Rdna3, 0xbf89fc07u, {WaitCounterKind::Ds, WaitCounterType::DSCNT}},
      {rocjitsu::IsaFamily::Rdna3,
       0xbc7c0000u,
       {WaitCounterKind::Store, WaitCounterType::STORECNT}},
      {rocjitsu::IsaFamily::Rdna3_5,
       0xbf8903f7u,
       {WaitCounterKind::Load, WaitCounterType::LOADCNT}},
      {rocjitsu::IsaFamily::Rdna3_5, 0xbf89fc07u, {WaitCounterKind::Ds, WaitCounterType::DSCNT}},
      {rocjitsu::IsaFamily::Rdna3_5,
       0xbc7c0000u,
       {WaitCounterKind::Store, WaitCounterType::STORECNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc00000u, {WaitCounterKind::Load, WaitCounterType::LOADCNT}},
      {rocjitsu::IsaFamily::Rdna4,
       0xbfc10000u,
       {WaitCounterKind::Store, WaitCounterType::STORECNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc60000u, {WaitCounterKind::Ds, WaitCounterType::DSCNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc70000u, {WaitCounterKind::Km, WaitCounterType::KMCNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc40000u, {WaitCounterKind::Exp, WaitCounterType::EXPCNT}},
      {rocjitsu::IsaFamily::Cdna5, 0xbfc00000u, {WaitCounterKind::Load, WaitCounterType::LOADCNT}},
      {rocjitsu::IsaFamily::Cdna5,
       0xbfc10000u,
       {WaitCounterKind::Store, WaitCounterType::STORECNT}},
      {rocjitsu::IsaFamily::Cdna5, 0xbfc60000u, {WaitCounterKind::Ds, WaitCounterType::DSCNT}},
      {rocjitsu::IsaFamily::Cdna5, 0xbfc70000u, {WaitCounterKind::Km, WaitCounterType::KMCNT}},
      {rocjitsu::IsaFamily::Cdna5,
       0xbfca0000u,
       {WaitCounterKind::Async, WaitCounterType::ASYNCCNT}},
      {rocjitsu::IsaFamily::Cdna5,
       0xbfcb0000u,
       {WaitCounterKind::Tensor, WaitCounterType::TENSORCNT}},
  };
  for (const auto &c : cases) {
    if (!TypeParam::supports(c.counter)) {
      continue;
    }
    SCOPED_TRACE(static_cast<unsigned>(c.arch));
    SCOPED_TRACE(c.word);
    TypeParam backend(c.arch);
    ASSERT_TRUE(backend.ready());
    backend.load(c.counter, 5);
    backend.wait(c.word);
    backend.expect_drained();
    EXPECT_FALSE(backend.reports(5));
  }
}

TYPED_TEST(WaitHazardTest, FullDrainWaitsRetireEverySupportedCounter) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (uint32_t word : {0xbf890000u, 0xbf89fc07u, 0xbf89ffffu, 0xbf8a0000u}) {
      if (arch != rocjitsu::IsaFamily::Rdna4 && word != 0xbf8a0000u) {
        continue;
      }
      SCOPED_TRACE(static_cast<unsigned>(arch));
      SCOPED_TRACE(word);
      TypeParam backend(arch);
      ASSERT_TRUE(backend.ready());
      const CounterDomain counters[] = {kLoad,
                                        {WaitCounterKind::Store, WaitCounterType::STORECNT},
                                        kDs,
                                        {WaitCounterKind::Km, WaitCounterType::KMCNT},
                                        {WaitCounterKind::Exp, WaitCounterType::EXPCNT},
                                        {WaitCounterKind::Sample, std::nullopt},
                                        {WaitCounterKind::Bvh, std::nullopt},
                                        {WaitCounterKind::Async, WaitCounterType::ASYNCCNT},
                                        {WaitCounterKind::Tensor, WaitCounterType::TENSORCNT}};
      unsigned reg = 0;
      for (const auto counter : counters) {
        if (!TypeParam::supports(counter)) {
          continue;
        }
        if (arch != rocjitsu::IsaFamily::Cdna5 &&
            (counter.core == WaitCounterKind::Async || counter.core == WaitCounterKind::Tensor)) {
          continue;
        }
        if (arch != rocjitsu::IsaFamily::Rdna4 &&
            (counter.core == WaitCounterKind::Sample || counter.core == WaitCounterKind::Bvh)) {
          continue;
        }
        // GFX11 scalar-memory results belong to the combined LGKM domain.
        auto domain = counter;
        if ((arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
            domain.core == WaitCounterKind::Km) {
          domain.core = WaitCounterKind::Ds;
        }
        backend.load(domain, reg++, true);
      }
      backend.wait(word);
      backend.expect_drained();
      for (unsigned i = 0; i < reg; ++i) {
        EXPECT_FALSE(backend.reports(i)) << "register " << i;
      }
    }
  }
}

TYPED_TEST(WaitHazardTest, Rdna1WaitIdleRetiresAggregateCounters) {
  TypeParam backend(rocjitsu::IsaFamily::Rdna1);
  ASSERT_TRUE(backend.ready());
  const CounterDomain counters[] = {
      {WaitCounterKind::Load, WaitCounterType::VMCNT},
      {WaitCounterKind::Store, WaitCounterType::VSCNT},
      {WaitCounterKind::Ds, WaitCounterType::LGKMCNT},
      {WaitCounterKind::Exp, WaitCounterType::EXPCNT},
  };
  unsigned reg = 0;
  for (const auto counter : counters) {
    backend.load(counter, reg++, true);
  }
  backend.wait(0xbfa20000u); // RDNA1 s_wait_idle has a different opcode from GFX11/12.
  backend.expect_drained();
  for (unsigned i = 0; i < reg; ++i) {
    EXPECT_FALSE(backend.reports(i)) << "register " << i;
  }
}

TYPED_TEST(WaitHazardTest, UnmappedWaitPreservesPendingOrdinaryLoads) {
  for (const uint32_t word : {0xbfc20000u, 0xbfc30000u}) { // Sample/Bvh waits.
    SCOPED_TRACE(word);
    TypeParam backend(rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(backend.ready());
    backend.load(kLoad, 5);
    backend.load(kDs, 6);
    backend.wait(word);
    EXPECT_TRUE(backend.reports(5));
    EXPECT_TRUE(backend.reports(6));
  }
}

TYPED_TEST(WaitHazardTest, EmbeddedExpcntWaitRetiresOnlyTheSpecifiedExports) {
  for (const auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (const uint32_t threshold : {0u, 1u, 7u}) {
      for (const bool explicit_wait : {false, true}) {
        SCOPED_TRACE(static_cast<unsigned>(arch));
        SCOPED_TRACE(threshold);
        SCOPED_TRACE(explicit_wait);
        TypeParam backend(arch);
        ASSERT_TRUE(backend.ready());
        const CounterDomain exp{WaitCounterKind::Exp, WaitCounterType::EXPCNT};
        backend.load(exp, 5);
        backend.load(exp, 6);
        backend.load(kLoad, 7);
        backend.load(kDs, 8);
        // v_interp_p10_f32 v9, v1, v2, v3 wait_exp:<threshold>.
        // Use registers independent of the pending results to isolate retirement.
        backend.wait(std::array{0xcd000009u | (threshold << 8u), 0x040e0501u});
        // The control uses a fresh backend: probing a hazard before this wait
        // could suppress a repeated report and hide a failure to retire it.
        if (explicit_wait) {
          backend.wait(arch == rocjitsu::IsaFamily::Rdna4
                           ? 0xbfc40000u   // s_wait_expcnt 0.
                           : 0xbd7c0000u); // s_waitcnt_expcnt null, 0.
        }
        EXPECT_EQ(backend.reports(5), !explicit_wait && threshold == 7);
        EXPECT_EQ(backend.reports(6), !explicit_wait && threshold != 0);
        EXPECT_TRUE(backend.reports(7));
        EXPECT_TRUE(backend.reports(8));
      }
    }
  }
}

TYPED_TEST(WaitHazardTest, UpperImmediateBitsAreIgnoredBeforeCheckingTheSentinel) {
  struct Case {
    rocjitsu::IsaFamily arch;
    uint32_t opcode;
    uint32_t mask;
    CounterDomain counter;
  };
  const Case cases[] = {
      // SOPK waits select null so the thresholds depend only on SIMM16.
      {rocjitsu::IsaFamily::Rdna1,
       0xbcfd0000u,
       0x7u,
       {WaitCounterKind::Exp, WaitCounterType::EXPCNT}},
      {rocjitsu::IsaFamily::Rdna2,
       0xbcfd0000u,
       0x7u,
       {WaitCounterKind::Exp, WaitCounterType::EXPCNT}},
      {rocjitsu::IsaFamily::Rdna3,
       0xbd7c0000u,
       0x7u,
       {WaitCounterKind::Exp, WaitCounterType::EXPCNT}},
      {rocjitsu::IsaFamily::Rdna3_5,
       0xbd7c0000u,
       0x7u,
       {WaitCounterKind::Exp, WaitCounterType::EXPCNT}},
      {rocjitsu::IsaFamily::Rdna4,
       0xbfc40000u,
       0x7u,
       {WaitCounterKind::Exp, WaitCounterType::EXPCNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc00000u, 0x3fu, kLoad},
      {rocjitsu::IsaFamily::Rdna4,
       0xbfc10000u,
       0x3fu,
       {WaitCounterKind::Store, WaitCounterType::STORECNT}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc60000u, 0x3fu, kDs},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc20000u, 0x3fu, {WaitCounterKind::Sample, std::nullopt}},
      {rocjitsu::IsaFamily::Rdna4, 0xbfc30000u, 0x7u, {WaitCounterKind::Bvh, std::nullopt}},
      {rocjitsu::IsaFamily::Rdna4,
       0xbfc70000u,
       0x1fu,
       {WaitCounterKind::Km, WaitCounterType::KMCNT}},
      {rocjitsu::IsaFamily::Cdna5,
       0xbfca0000u,
       0x3fu,
       {WaitCounterKind::Async, WaitCounterType::ASYNCCNT}},
      {rocjitsu::IsaFamily::Cdna5,
       0xbfcb0000u,
       0x3fu,
       {WaitCounterKind::Tensor, WaitCounterType::TENSORCNT}},
  };
  for (const auto &c : cases) {
    if (!TypeParam::supports(c.counter)) {
      continue;
    }
    for (uint32_t count : {0u, 1u, c.mask}) {
      // Check both the bit just above the counter field and a higher SIMM16 bit.
      for (uint32_t upper : {c.mask + 1u, 0x100u}) {
        SCOPED_TRACE(static_cast<unsigned>(c.arch));
        SCOPED_TRACE(c.opcode | upper | count);
        TypeParam backend(c.arch);
        ASSERT_TRUE(backend.ready());
        backend.load(c.counter, 5);
        backend.load(c.counter, 6);
        backend.wait(c.opcode | upper | count);
        EXPECT_EQ(backend.reports(5), count == c.mask);
        EXPECT_EQ(backend.reports(6), count != 0);
      }
    }
  }
}

TYPED_TEST(WaitHazardTest, AluDependencyWaitLeavesMemoryLoadPending) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    const bool legacy = arch == rocjitsu::IsaFamily::Rdna3;
    TypeParam backend(arch);
    ASSERT_TRUE(backend.ready());
    backend.load(kLoad, 5);
    backend.wait(0xbf880000u); // s_waitcnt_depctr 0 or s_wait_alu 0
    EXPECT_TRUE(backend.reports(5));
    backend.wait(legacy ? 0xbf890000u : 0xbfc00000u);
    backend.expect_drained();
  }
}

TYPED_TEST(WaitHazardTest, PartialWaitCountsOperationsWithoutRegisterResults) {
  TypeParam backend(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(backend.ready());
  backend.load(kLoad, 5);
  backend.counter_only(kLoad);
  backend.load(kLoad, 6);
  backend.wait(0xbfc00002u); // s_wait_loadcnt 2 releases the first of three operations.
  EXPECT_FALSE(backend.reports(5));
  EXPECT_TRUE(backend.reports(6));
}

TYPED_TEST(WaitHazardTest, CombinedWaitKeepsCounterThresholdsIndependent) {
  struct Case {
    uint32_t opcode;
    CounterDomain load_or_store;
  };
  const Case cases[] = {
      {0xbfc80000u, kLoad},                                               // s_wait_loadcnt_dscnt
      {0xbfc90000u, {WaitCounterKind::Store, WaitCounterType::STORECNT}}, // s_wait_storecnt_dscnt
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (const auto &c : cases) {
      for (const uint32_t load_or_store_count : {0u, 1u, 63u}) {
        for (const uint32_t ds_count : {0u, 1u, 63u}) {
          // Bits outside either six-bit field must not affect its threshold.
          const uint32_t word = c.opcode | 0xc0c0u | (load_or_store_count << 8u) | ds_count;
          SCOPED_TRACE(static_cast<unsigned>(arch));
          SCOPED_TRACE(word);
          TypeParam backend(arch);
          ASSERT_TRUE(backend.ready());
          backend.load(c.load_or_store, 5);
          backend.load(c.load_or_store, 6);
          backend.load(kDs, 7);
          backend.load(kDs, 8);
          backend.wait(word);
          EXPECT_EQ(backend.reports(5), load_or_store_count == 63);
          EXPECT_EQ(backend.reports(6), load_or_store_count != 0);
          EXPECT_EQ(backend.reports(7), ds_count == 63);
          EXPECT_EQ(backend.reports(8), ds_count != 0);
        }
      }
    }
  }
}

TYPED_TEST(WaitHazardTest, UnrelatedWaitDoesNotReuseAnEarlierThreshold) {
  TypeParam backend(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(backend.ready());
  backend.wait(0xbfc00000u); // s_wait_loadcnt 0.
  backend.load(kLoad, 5);
  backend.load(kDs, 6);
  backend.wait(0xbfc60000u); // s_wait_dscnt 0.
  EXPECT_TRUE(backend.reports(5));
  EXPECT_FALSE(backend.reports(6));
}

TYPED_TEST(WaitHazardTest, NoWaitSentinelPreservesPendingResults) {
  for (const uint32_t word : {0xbfc0003fu, 0xbfc83f3fu}) {
    SCOPED_TRACE(word);
    TypeParam backend(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(backend.ready());
    backend.load(kLoad, 5);
    backend.wait(word);
    EXPECT_TRUE(backend.reports(5));
  }
}

TYPED_TEST(WaitHazardTest, UnorderedResultRequiresAZeroWait) {
  for (const uint32_t threshold : {0u, 1u}) {
    SCOPED_TRACE(threshold);
    TypeParam backend(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(backend.ready());
    const CounterDomain scalar{WaitCounterKind::Km, WaitCounterType::KMCNT};
    backend.load(scalar, 5, true);
    backend.counter_only(scalar);
    backend.wait(0xbfc70000u | threshold);
    EXPECT_EQ(backend.reports(5), threshold != 0);
  }
}

TEST(WaitHazardCoreTest, RegisterLanesAndBytesKeepIndependentReadiness) {
  CoreWaitBackend backend(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(backend.ready());
  backend.load(kLoad, 5, false, 1, 0x3);
  EXPECT_FALSE(backend.reports(5, 2, 0xf));
  EXPECT_FALSE(backend.reports(5, 1, 0xc, true));
  EXPECT_TRUE(backend.reports(5, 1, 0x3));
}

} // namespace
} // namespace rocjitsu::test
