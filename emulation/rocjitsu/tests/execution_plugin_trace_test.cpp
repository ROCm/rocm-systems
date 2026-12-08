// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "execution_plugin_test_util.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "rocjitsu/vm/plugins/trace/plugin.h"

#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <span>
#include <string_view>

namespace {

using namespace rocjitsu;
using namespace rocjitsu::amdgpu;
using namespace rocjitsu::test::execution_plugin;
using rocjitsu::plugins::TracePlugin;

TEST(TracePluginTest, WorkgroupTracePreservesGapsAndFiltersDispatch) {
  PluginFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(2, "cdna4"));
  PluginSinkConfig config;
  auto &sink = config.emplace<StringSink>();
  fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(config));
  auto plugin = std::make_unique<TracePlugin>();
  ASSERT_TRUE(plugin->initialize(R"({"dispatch":1,"workgroup":0})").succeeded());
  auto &group = *fixture.plugin_group_;
  ASSERT_TRUE(group.add(std::move(plugin)));
  fixture.soc->set_plugin_group(fixture.plugin_group_);
  group.onInit();
  auto &cu = *fixture.cu();
  auto decoder = Decoder::create(cu.arch());
  ASSERT_NE(decoder, nullptr);

  for (uint32_t dispatch : {1u, 2u}) {
    auto *first = cu.dispatch_wf(0, 0x1000, 104, 256);
    auto *second = cu.dispatch_wf(0, 0x2000, 104, 256);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    std::array waves{first, second};
    for (auto *wave : waves) {
      wave->set_dispatch_id(dispatch);
      wave->set_exec(1);
      wave->set_lds_size(256);
      cu.write_vgpr(wave->vgpr_alloc().base, 0, 0);
    }
    group.onAmdgpuWorkgroupDispatched(dispatch, 0, 512, 208, waves);
    const auto issue = [&](Wavefront &wave, std::span<const uint32_t> words, bool memory) {
      auto decoded = decoder->decode_window(words, wave.pc);
      ASSERT_TRUE(decoded.succeeded());
      group.onAmdgpuBeforeExecuteInstruction(wave.pc, *decoded.value(), wave);
      if (memory) {
        ASSERT_TRUE(cu.execute_instruction(decoded.value().get(), wave).succeeded());
        ASSERT_EQ(
            test::ComputeUnitTestAccess::route_memory_inst(cu, std::move(decoded.value()), wave),
            VmAccessOutcome::Complete);
      }
      wave.pc += words.size_bytes();
    };
    ASSERT_NO_FATAL_FAILURE(issue(
        *first, cdna4::build_ds(cdna4::kDsWrite2B32Ds, {.offset0 = 4, .data0 = 1, .data1 = 2}),
        true));
    ASSERT_NO_FATAL_FAILURE(
        issue(*second, cdna4::build_ds(cdna4::kDsWriteB32, {.data0 = 1}), true));
    for (auto *wave : waves) {
      ASSERT_NO_FATAL_FAILURE(issue(*wave, cdna4::build_sopp(cdna4::kSWaitcntSopp), false));
    }
    for (auto *wave : waves) {
      ASSERT_NO_FATAL_FAILURE(issue(*wave, cdna4::build_sopp(cdna4::kSBarrierSopp), false));
    }
    group.onAmdgpuBarrierSignaled(*first, {.generation = 3});
    group.onAmdgpuBarrierWaitPassed(*first, {.generation = 3});
    for (auto *wave : waves) {
      wave->halt();
    }
  }
  const std::string &report = sink.str();
  EXPECT_EQ(report.find("TRACE dispatch=2"), std::string::npos) << report;
  size_t next = 0;
  for (const auto *record :
       {"wave=0 pc=0x1000 exec=0x0000000000000001 event=lds access=write "
        "ranges=[0,4),[16,20) inst=ds_write2_b32",
        "wave=1 pc=0x2000 exec=0x0000000000000001 event=lds access=write "
        "ranges=[0,4) inst=ds_write_b32",
        "event=wait inst=s_waitcnt", "event=wait inst=s_waitcnt", "event=barrier inst=s_barrier",
        "event=barrier inst=s_barrier", "event=barrier_signal bit=0 id=0 generation=3",
        "event=barrier_pass bit=0 id=0 generation=3"}) {
    const size_t found = report.find(record, next);
    ASSERT_NE(found, std::string::npos) << record << '\n' << report;
    next = found + std::string_view(record).size();
  }
}

TEST(TracePluginTest, CanSelectInstructionAndRoutedMemoryEvents) {
  PluginFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize(1, "cdna4"));
  PluginSinkConfig config;
  auto &sink = config.emplace<StringSink>();
  fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(config));
  auto plugin = std::make_unique<TracePlugin>();
  ASSERT_TRUE(
      plugin->initialize(R"({"dispatch":2,"workgroup":0,"events":["instruction","memory"]})")
          .succeeded());
  auto &group = *fixture.plugin_group_;
  ASSERT_TRUE(group.add(std::move(plugin)));
  fixture.soc->set_plugin_group(fixture.plugin_group_);
  group.onInit();
  auto *wave = fixture.cu()->dispatch_wf(0, 0x1000, 104, 256);
  ASSERT_NE(wave, nullptr);
  wave->set_dispatch_id(2);
  wave->set_exec(1);
  std::array waves{wave};
  group.onAmdgpuWorkgroupDispatched(2, 0, 256, 104, waves);
  auto decoder = Decoder::create(fixture.cu()->arch());
  ASSERT_NE(decoder, nullptr);
  auto instruction = decoder->decode_window(cdna4::build_sopp(cdna4::kSWaitcntSopp), wave->pc);
  ASSERT_TRUE(instruction.succeeded());
  group.onAmdgpuBeforeExecuteInstruction(wave->pc, *instruction.value(), *wave);
  wave->pc += 4;
  auto load = decoder->decode_window(
      cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.seg = 2, .saddr = 127}), wave->pc);
  ASSERT_TRUE(load.succeeded());
  const std::array<uint64_t, 2> addresses{0x1234, 0x5678};
  MemoryAccessObservation access;
  access.pc = wave->pc;
  access.route = MemoryRoute::GLOBAL;
  access.decoded_space = DecodedMemorySpace::GLOBAL;
  access.request_lane_mask = 1;
  access.addresses = addresses;
  group.onAmdgpuMemoryAccessRouted(access, *load.value(), *wave);
  const std::string &report = sink.str();
  EXPECT_NE(report.find("event=instruction inst=s_waitcnt"), std::string::npos) << report;
  EXPECT_NE(report.find("event=memory route=global space=global access=read "
                        "request_lanes=0x0000000000000001 addr=[0:0x1234]"),
            std::string::npos)
      << report;
  EXPECT_EQ(report.find("0x5678"), std::string::npos) << report;
  EXPECT_EQ(report.find("event=wait"), std::string::npos) << report;
  EXPECT_EQ(report.find("event=lds"), std::string::npos) << report;
}

TEST(TracePluginTest, RejectsMissingSelectorsAndInvalidEvents) {
  for (const char *config :
       {R"({})", R"({"dispatch":-1,"workgroup":0})", R"({"dispatch":1,"workgroup":4294967296})",
        R"({"dispatch":1,"workgroup":0,"events":[]})",
        R"({"dispatch":1,"workgroup":0,"events":["everything"]})",
        R"({"dispatch":1,"workgroup":0,"events":[2]})"}) {
    TracePlugin plugin;
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(plugin.initialize(config, diagnostic.emitter()).failed()) << config;
  }
}

} // namespace
