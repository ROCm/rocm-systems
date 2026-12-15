// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "execution_plugin_test_util.h"
#include "rocjitsu/vm/plugins/lds_banks/plugin.h"

#include <gtest/gtest.h>

#include <array>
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

  /// @brief Builds a CU of `arch` and announces one dispatch of `code_target`
  ///        with one wave.
  void start(rj_code_target_id_t code_target, const char *arch = "cdna4", uint32_t wave_size = 64) {
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, arch, wave_size));
    PluginSinkConfig sink_config;
    sink = &sink_config.emplace<StringSink>();
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sink_config));
    ASSERT_TRUE(fixture.plugin_group_->add(std::make_unique<LdsBanksPlugin>()));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    fixture.plugin_group_->onInit();
    KernelDispatchInfo info;
    info.dispatch_id = kDispatch;
    info.code_target = code_target;
    info.entry_pc = 0x800;
    info.workgroup_count = 1;
    fixture.plugin_group_->onAmdgpuDispatchPacketProcessed(info);
    wave = fixture.cu()->dispatch_wf(0, 0x800, 104, 256, wave_size);
    ASSERT_NE(wave, nullptr);
    wave->set_dispatch_id(kDispatch);
    fixture.plugin_group_->onAmdgpuWavefrontDispatched(*wave);
  }

  /// @brief A ds_read_b32 of lanes 0 and 1, 32 dwords apart: one conflict on
  ///        gfx950.
  MemoryAccessObservation read_b32(uint64_t lanes = 0x3) {
    for (uint32_t lane = 0; lane < 64; ++lane)
      addresses[lane] = lane == 1 ? 128 : 4 * lane;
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
  StringSink *sink = nullptr;
  amdgpu::Wavefront *wave = nullptr;
  std::array<uint64_t, 64> addresses{};
};

TEST_F(LdsBanksPluginTest, Gfx950DispatchReportsConflict) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  route(read_b32());
  finish();
  EXPECT_TRUE(reported("\"record\":\"dispatch\",\"complete\":true")) << sink->str();
  EXPECT_TRUE(reported("\"mnemonic\":\"ds_read_b32\",\"issues\":1")) << sink->str();
  EXPECT_TRUE(reported("\"extra_cycles\":1,")) << sink->str();
}

// Only dispatches of gfx950 and gfx1250 code objects are observed; gfx1251
// shares gfx1250's ISA family but has no measured model.
TEST_F(LdsBanksPluginTest, Gfx942IsNotObserved) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX942));
  route(read_b32());
  finish();
  fixture.plugin_group_->onShutdown();
  EXPECT_EQ(sink->str(), "");
}

// A configuration without a vm target leaves code_target unset.
TEST_F(LdsBanksPluginTest, Cdna4WithoutCodeTargetIsGfx950) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_INVALID));
  route(read_b32());
  finish();
  EXPECT_TRUE(reported("\"extra_cycles\":1,")) << sink->str();
}

TEST_F(LdsBanksPluginTest, Cdna5WithoutCodeTargetIsNotObserved) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_INVALID, "cdna5", 32));
  finish();
  fixture.plugin_group_->onShutdown();
  EXPECT_EQ(sink->str(), "");
}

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

TEST_F(LdsBanksPluginTest, RequestPastAllocationIsInferred) {
  ASSERT_NO_FATAL_FAILURE(start(ROCJITSU_CODE_TARGET_GFX950));
  auto access = read_b32(0x1);
  access.mnemonic = "ds_read_b64";
  access.element_size_bytes = 8;
  addresses[0] = 252;
  access.lds_allocation = amdgpu::LdsAllocationRange::from_size(0, 256);
  route(access);
  finish();
  EXPECT_TRUE(reported("\"inferred\":true")) << sink->str();
}

} // namespace
} // namespace rocjitsu::plugins::lds_banks
