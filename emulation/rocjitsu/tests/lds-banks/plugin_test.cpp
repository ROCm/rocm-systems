// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "execution_plugin_test_util.h"
#include "rocjitsu/vm/plugins/lds_banks/plugin.h"
#include "rocjitsu/vm/plugins/tensor_dma_issue_observation.h"
#include "util/log.h"

#include <gtest/gtest.h>

#include <array>
#include <span>
#include <string>
#include <vector>

namespace rocjitsu::plugins::lds_banks {
namespace {

using amdgpu::AtomicOp;
using amdgpu::DecodedMemorySpace;
using amdgpu::MemoryAccessObservation;
using amdgpu::MemoryRoute;
using test::execution_plugin::PluginFixture;

class LdsBanksPluginTest : public ::testing::Test {
protected:
  static constexpr uint32_t kDispatch = 1;
  static constexpr uint64_t kPc = 0x1000;
  static constexpr uint64_t kEntry = 0x800;

  /// @brief Builds a CU of `arch` and announces one dispatch of `code_target`.
  void announce(rj_code_target_id_t code_target, const char *arch = "cdna4",
                uint32_t wave_size = 64, std::string symbol = {}) {
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, arch, wave_size));
    PluginSinkConfig sink_config;
    sink = &sink_config.emplace<StringSink>();
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sink_config));
    auto owned = std::make_unique<LdsBanksPlugin>();
    plugin = owned.get();
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(owned)));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    fixture.plugin_group_->onInit();
    KernelDispatchInfo info;
    info.dispatch_id = kDispatch;
    info.code_target = code_target;
    info.isa_family = fixture.cu()->arch();
    info.entry_pc = kEntry;
    info.code_entry_pc = code_entry_pc;
    info.kernel_symbol = std::move(symbol);
    info.workgroup_count = 1;
    fixture.plugin_group_->onAmdgpuDispatchPacketProcessed(info);
  }

  /// @brief As announce(), then starts one wave of the dispatch.
  void start(rj_code_target_id_t code_target, const char *arch = "cdna4", uint32_t wave_size = 64,
             std::string symbol = {}) {
    ASSERT_NO_FATAL_FAILURE(announce(code_target, arch, wave_size, std::move(symbol)));
    wave = fixture.cu()->dispatch_wf(0, kEntry, 104, 256, wave_size);
    ASSERT_NE(wave, nullptr);
    wave->set_dispatch_id(kDispatch);
    fixture.plugin_group_->onAmdgpuWavefrontDispatched(*wave);
  }

  /// @brief A ds_read_b32 of lanes 0 and 1, 32 dwords apart: one conflict on
  ///        gfx950.
  MemoryAccessObservation read_b32(uint64_t lanes = 0x3) {
    for (uint32_t lane = 0; lane < 64; ++lane) {
      addresses[lane] = lane == 1 ? 128 : 4 * lane;
    }
    MemoryAccessObservation access;
    access.mnemonic = "ds_read_b32";
    access.pc = kPc;
    access.route = MemoryRoute::LOCAL;
    access.decoded_space = DecodedMemorySpace::LOCAL;
    access.wavefront_size = 64;
    access.element_size_bytes = 4;
    access.elements_per_lane = 1;
    access.request_lane_mask = lanes;
    access.addresses = addresses;
    return access;
  }

  /// @brief A gfx1250 load of `bytes` per lane in a 2 KiB allocation, every
  ///        lane at its own bank.
  MemoryAccessObservation access1250(std::string_view mnemonic, uint32_t bytes, uint64_t lanes) {
    auto access = read_b32(lanes);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      addresses[lane] = 16 * lane;
    }
    access.mnemonic = mnemonic;
    access.wavefront_size = 32;
    access.element_size_bytes = bytes;
    access.is_load = true;
    access.addresses = std::span<const uint64_t>(addresses).first(32);
    access.lds_allocation = amdgpu::LdsAllocationRange::from_size(0, 2048);
    return access;
  }

  void route(const MemoryAccessObservation &access) {
    class DsInstruction final : public Instruction {
    public:
      explicit DsInstruction(std::string_view mnemonic) : Instruction(mnemonic, nullptr) {}
    } instruction(access.mnemonic);
    fixture.plugin_group_->onAmdgpuMemoryAccessRouted(access, instruction, *wave);
  }

  void finish() {
    fixture.plugin_group_->onAmdgpuWavefrontHalted(*wave);
    fixture.plugin_group_->onAmdgpuDispatchExecutionEnd(kDispatch);
  }

  bool reported(std::string_view text) const { return sink->str().find(text) != std::string::npos; }

  PluginFixture fixture;
  LdsBanksPlugin *plugin = nullptr;
  /// Code entry announced with the dispatch; zero leaves it unset.
  uint64_t code_entry_pc = 0;
  StringSink *sink = nullptr;
  amdgpu::Wavefront *wave = nullptr;
  std::array<uint64_t, 64> addresses{};
  std::array<uint64_t, 64> secondary{};
  std::array<uint32_t, 64> lds_sources{};
};

TEST_F(LdsBanksPluginTest, Gfx950DispatchReportsConflict) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  route(read_b32());
  finish();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",\"complete\":true")) << sink->str();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_read_b32\",\"issues\":1")) << sink->str();
  EXPECT_TRUE(reported("\"extra_cycles\":1,")) << sink->str();
  EXPECT_TRUE(reported("\"unmodelled\":false,\"ds\":true,")) << sink->str();
}

// lds_offsets are relative to the workgroup's LDS allocation.
TEST_F(LdsBanksPluginTest, WorstLanesAndOffsets) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  wave->set_lds_base(256);
  auto access = read_b32(0x3ull << 32);
  addresses[32] = 260;
  addresses[33] = 388;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"worst\":{\"extra_cycles\":1,\"phase\":1,\"residue\":1,"
                       "\"lanes\":[32,33],\"lds_offsets\":[4,132]}"))
      << sink->str();
}

TEST_F(LdsBanksPluginTest, Gfx950WaveObservesHotHooks) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  EXPECT_TRUE(plugin->observes_hot_hooks_for_wavefront(wave));
  EXPECT_FALSE(plugin->observes_hot_hooks_for_wavefront(nullptr));
  finish();
  EXPECT_FALSE(plugin->observes_hot_hooks_for_wavefront(wave));
}

TEST_F(LdsBanksPluginTest, Gfx942WaveObservesNoHotHooks) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX942));
  EXPECT_FALSE(plugin->observes_hot_hooks_for_wavefront(wave));
}

TEST_F(LdsBanksPluginTest, KernelSymbolIsValidJson) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950, "cdna4", 64, "k\xc3\xa9\x01"));
  finish();
  EXPECT_TRUE(reported("\"kernel_symbol\":\"k\\u00E9\\u0001\"")) << sink->str();
}

TEST_F(LdsBanksPluginTest, InvalidUtf8KernelSymbolIsReplaced) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950, "cdna4", 64, "k\xff"));
  finish();
  EXPECT_TRUE(reported("\"kernel_symbol\":\"?\"")) << sink->str();
}

TEST_F(LdsBanksPluginTest, Gfx942IsNotObserved) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX942));
  route(read_b32());
  finish();
  fixture.plugin_group_->onShutdown();
  EXPECT_EQ(sink->str(), "");
}

TEST_F(LdsBanksPluginTest, UnsupportedTargetWarnsOnce) {
  const auto level = util::Logger::runtime_level();
  util::Logger::set_runtime_level(util::Logger::Level::WARN);
  testing::internal::CaptureStderr();
  ASSERT_NO_FATAL_FAILURE(announce(ROCJITSU_CODE_TARGET_GFX942));
  KernelDispatchInfo info;
  info.dispatch_id = kDispatch + 1;
  info.code_target = ROCJITSU_CODE_TARGET_GFX942;
  fixture.plugin_group_->onAmdgpuDispatchPacketProcessed(info);
  const std::string err = testing::internal::GetCapturedStderr();
  util::Logger::set_runtime_level(level);
  const std::string_view warning = "is for neither gfx950 nor gfx1250";
  const auto first = err.find(warning);
  ASSERT_NE(first, std::string::npos) << err;
  EXPECT_EQ(err.find(warning, first + 1), std::string::npos) << err;
}

TEST_F(LdsBanksPluginTest, KernelIdentityIsOnlyInDispatchRecord) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950, "cdna4", 64, "k"));
  route(read_b32());
  finish();
  EXPECT_TRUE(reported("\"kernel_name\":\"?\",\"kernel_symbol\":\"k\"}")) << sink->str();
  const std::string out = sink->str();
  const auto pc_record = out.find("\"record\":\"pc\"");
  ASSERT_NE(pc_record, std::string::npos) << out;
  EXPECT_EQ(out.find("kernel_", pc_record), std::string::npos) << out;
}

TEST_F(LdsBanksPluginTest, TensorDmaIsUnmodelled) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1250, "cdna5", 32));
  wave->pc = kPc;
  const std::array<amdgpu::TensorDmaLdsRange, 1> ranges{{{.address = 0, .bytes = 256}}};
  fixture.plugin_group_->onAmdgpuTensorDmaIssued({.is_load = true, .lds_ranges = ranges}, *wave);
  fixture.plugin_group_->onAmdgpuTensorDmaIssued({.is_load = false, .lds_ranges = ranges}, *wave);
  finish();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",") && reported("\"issues\":0,")) << sink->str();
  EXPECT_TRUE(reported("\"pc\":\"0x1000\",\"offset\":\"0x800\",\"mnemonic\":\"tensor_load_to_lds\","
                       "\"issues\":2,\"cycles\":0,"))
      << sink->str();
  EXPECT_TRUE(reported("\"unmodelled\":true,\"ds\":false")) << sink->str();
}

// A configuration without a vm target leaves code_target unset.
TEST_F(LdsBanksPluginTest, Cdna4WithoutCodeTargetIsGfx950) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_INVALID));
  route(read_b32());
  finish();
  EXPECT_TRUE(reported("\"extra_cycles\":1,")) << sink->str();
}

// A dispatch whose AQL packet has the barrier bit set is processed before any of
// its waves start, and can wait for its predecessor until shutdown.
TEST_F(LdsBanksPluginTest, Cdna4WithoutCodeTargetReportedBeforeFirstWave) {
  ASSERT_NO_FATAL_FAILURE(announce(ROCJITSU_CODE_TARGET_INVALID));
  fixture.plugin_group_->onShutdown();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",\"complete\":false")) << sink->str();
}

TEST_F(LdsBanksPluginTest, Cdna5WithoutCodeTargetIsNotObserved) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_INVALID, "cdna5", 32));
  finish();
  fixture.plugin_group_->onShutdown();
  EXPECT_EQ(sink->str(), "");
}

// gfx1251 shares gfx1250's ISA family but has no measured model.
TEST_F(LdsBanksPluginTest, Gfx1251IsNotObserved) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1251));
  route(read_b32());
  finish();
  fixture.plugin_group_->onShutdown();
  EXPECT_EQ(sink->str(), "");
}

TEST_F(LdsBanksPluginTest, FlatAccessToLdsIsNotCounted) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.mnemonic = "flat_load_dword";
  access.decoded_space = DecodedMemorySpace::FLAT;
  access.flat_local_lane_mask = access.request_lane_mask;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"issues\":0,")) << sink->str();
  EXPECT_FALSE(reported("\"record\":\"pc\"")) << sink->str();
}

TEST_F(LdsBanksPluginTest, ShutdownBeforeExecutionEndIsIncomplete) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  route(read_b32());
  fixture.plugin_group_->onShutdown();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",\"complete\":false")) << sink->str();
  EXPECT_FALSE(reported("\"complete\":true")) << sink->str();
}

TEST_F(LdsBanksPluginTest, AppendAndConsumeAreUnmodelledIssues) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.mnemonic = "ds_append";
  access.atomic_op = AtomicOp::APPEND;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",\"complete\":true,\"workgroups\":1,\"issues\":1,"))
      << sink->str();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_append\",\"issues\":1,\"cycles\":0")) << sink->str();
  EXPECT_TRUE(reported("\"unmodelled\":true")) << sink->str();
}

TEST_F(LdsBanksPluginTest, SuppressedLaneIsNotCosted) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.ds_suppressed_lanes = 0x2;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_read_b32\",\"issues\":1")) << sink->str();
  EXPECT_TRUE(reported("\"extra_cycles\":0,")) << sink->str();
  EXPECT_FALSE(reported("\"extra_cycles\":1,")) << sink->str();
}

// ds_read2_b32 with lanes 0 and 1 colliding in both address sets; suppressing
// lane 1's second access leaves the conflict of the first address set.
TEST_F(LdsBanksPluginTest, SuppressedSecondAccessIsNotCosted) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.mnemonic = "ds_read2_b32";
  for (uint32_t lane = 0; lane < 64; ++lane) {
    secondary[lane] = addresses[lane] + 1024;
  }
  access.secondary_addresses = secondary;
  route(access);
  access.ds2_suppressed_lanes = 0x2;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_read2_b32\",\"issues\":2,\"cycles\":7,"
                       "\"ideal_cycles\":4,\"extra_cycles\":3,"))
      << sink->str();
}

// gfx950 transfers a lane's whole request or nothing.
TEST_F(LdsBanksPluginTest, Gfx950RequestPastAllocationIsNotCosted) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.mnemonic = "ds_read_b64";
  access.element_size_bytes = 8;
  addresses[1] = 252;
  access.lds_allocation = amdgpu::LdsAllocationRange::from_size(0, 256);
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_read_b64\",\"issues\":1,\"cycles\":1,"
                       "\"ideal_cycles\":1,\"extra_cycles\":0,"))
      << sink->str();
  EXPECT_TRUE(reported("\"inferred\":false")) << sink->str();
}

// A gfx1250 store transfers the bytes of a lane's request inside the allocation.
TEST_F(LdsBanksPluginTest, Gfx1250StorePastAllocationIsInferred) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1250, "cdna5", 32));
  auto access = access1250("ds_store_b64", 8, 0x1);
  access.is_load = false;
  addresses[0] = 2044;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"cycles\":1,") && reported("\"inferred\":true")) << sink->str();
}

// A gfx1250 load transfers whole elements of up to 4 bytes: lane 1's request
// at byte 2046 of 2 KiB transfers nothing and does not conflict with lane 0.
TEST_F(LdsBanksPluginTest, Gfx1250LoadOfNoWholeElementIsNotCosted) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1250, "cdna5", 32));
  auto access = access1250("ds_load_b32", 4, 0x3);
  addresses[0] = 252;
  addresses[1] = 2044;
  route(access);
  addresses[1] = 2046;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_load_b32\",\"issues\":2,\"cycles\":3,"
                       "\"ideal_cycles\":2,\"extra_cycles\":1,"))
      << sink->str();
  EXPECT_TRUE(reported("\"inferred\":false")) << sink->str();
}

// Lane 1's ds_load_b64 at byte 2044 of a 2 KiB LDS allocation transfers one dword,
// in lane 0's bank.
TEST_F(LdsBanksPluginTest, Gfx1250LoadOfOneWholeElementIsInferred) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1250, "cdna5", 32));
  auto access = access1250("ds_load_b64", 8, 0x3);
  addresses[0] = 252;
  addresses[1] = 2044;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_load_b64\",\"issues\":1,"));
  EXPECT_TRUE(reported("\"extra_cycles\":1,\"conflicted_issues\":1,\"inferred\":true"))
      << sink->str();
}

// A lane that transfers nothing does not lower the common alignment: lanes 0
// and 16 at 0 and 256 share a phase of 32 lanes whatever lane 1's address.
TEST_F(LdsBanksPluginTest, Gfx1250LaneOutsideAllocationKeepsAlignment) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1250, "cdna5", 32));
  auto access = access1250("ds_load_b32", 4, (1ull << 0) | (1ull << 1) | (1ull << 16));
  addresses[0] = 0;
  addresses[1] = 4097;
  addresses[16] = 256;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"extra_cycles\":1,")) << sink->str();
}

// Atomics transfer a lane's whole request or nothing.
TEST_F(LdsBanksPluginTest, Gfx1250AtomicOutsideAllocationIsNotCosted) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX1250, "cdna5", 32));
  auto access = access1250("ds_pk_add_bf16", 4, 0xffffffff);
  access.is_load = false;
  access.atomic_op = AtomicOp::PK_ADD_BF16;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    addresses[lane] = 4096 + 8 * lane;
  }
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_pk_add_bf16\",\"issues\":1,\"cycles\":0,"))
      << sink->str();
}

// A wave slot that held plugin state for a gfx950 dispatch holds none for a
// later gfx942 dispatch.
TEST_F(LdsBanksPluginTest, SlotOfUnobservedDispatchHasNoState) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  ASSERT_TRUE(wave->has_plugin_state(0));
  finish();
  KernelDispatchInfo info;
  info.dispatch_id = kDispatch + 1;
  info.code_target = ROCJITSU_CODE_TARGET_GFX942;
  fixture.plugin_group_->onAmdgpuDispatchPacketProcessed(info);
  wave->set_dispatch_id(kDispatch + 1);
  fixture.plugin_group_->onAmdgpuWavefrontDispatched(*wave);
  EXPECT_FALSE(wave->has_plugin_state(0));
}

TEST_F(LdsBanksPluginTest, LdsToGlobalStoreIsUnmodelled) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.mnemonic = "global_store_lds_dword";
  access.route = MemoryRoute::GLOBAL;
  access.decoded_space = DecodedMemorySpace::GLOBAL;
  access.is_load = false;
  access.lds_source_addresses = std::span<const uint32_t>(lds_sources);
  route(access);
  finish();
  EXPECT_TRUE(reported("\"mnemonic\":\"global_store_lds_dword\",\"issues\":1")) << sink->str();
  EXPECT_TRUE(reported("\"unmodelled\":true")) << sink->str();
}

TEST_F(LdsBanksPluginTest, ShortAddressSpanIsUnmodelledIssue) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.addresses = {};
  route(access);
  finish();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",\"complete\":true,\"workgroups\":1,\"issues\":1,"))
      << sink->str();
  EXPECT_TRUE(reported("\"unmodelled\":true")) << sink->str();
}

TEST_F(LdsBanksPluginTest, PcBeforeEntryHasNegativeOffset) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32();
  access.pc = kEntry - 0x40;
  route(access);
  finish();
  EXPECT_TRUE(reported("\"offset\":\"-0x40\"")) << sink->str();
}

TEST_F(LdsBanksPluginTest, OffsetIsFromCodeEntryWhenPreloadSkipsPrologue) {
  // Kernarg preload enters 256 bytes past the code entry; the offset must match
  // the disassembly, which counts from the kernel symbol at the code entry.
  code_entry_pc = kEntry - 0x100;
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  route(read_b32());
  finish();
  EXPECT_TRUE(reported("\"offset\":\"0x900\"")) << sink->str();
}

} // namespace
} // namespace rocjitsu::plugins::lds_banks
