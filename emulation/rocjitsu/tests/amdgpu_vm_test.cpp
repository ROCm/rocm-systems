// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amdgpu_vm_test_util.h"
#include "rocjitsu/code/builders/instruction_builder.h"

#include "command_processor_placement_test_access.h"
#include "compute_unit_test_util.h"
#include "gws_test_encoding.h"
#include "legacy_gpu_memory_fixture.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/vm/amdgpu/cu/wf_scheduler.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/virtual_machine.h"
#include <gtest/gtest-spi.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

namespace {

using namespace rocjitsu;
using namespace rocjitsu::vm_test;

TEST(SoCLifecycleTest, MissingMaintenanceBackingRejectsEngineCreation) {
  util::StringDiagnostic diagnostic;
  simdojo::SimulationEngine engine({.num_threads = 1});
  auto soc = std::make_unique<SoC>("soc", nullptr);
  auto xcd = std::make_unique<amdgpu::Xcd>("xcd");
  auto l2 = std::make_unique<amdgpu::L2Cache>("l2");
  xcd->set_l2_cache(l2.get());
  xcd->add_child(std::move(l2));
  ASSERT_TRUE(soc->add_xcd(xcd.get(), diagnostic.emitter()).succeeded());
  soc->add_child(std::move(xcd));
  engine.topology().set_root(std::move(soc));

  EXPECT_TRUE(engine.create(diagnostic.emitter()).failed());
  EXPECT_NE(diagnostic.message().find("lacks legacy maintenance backing"), std::string::npos);
  EXPECT_FALSE(engine.is_created());
  EXPECT_FALSE(engine.wait_until_started());
  EXPECT_EQ(engine.last_exit().code, 1);
  engine.shutdown();
}

TEST(AmdgpuVmTest, Cdna3AqlDescriptorControlsVccAlias) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 4, 64, 112));
  auto *snapshots = f.capture_halts();
  const uint32_t code[] = {
      0xbe8e0181u, // s_mov_b64 s[14:15], 1
      0xbe82016au, // s_mov_b64 s[2:3], vcc
      0xbf810000u, // s_endpgm
  };
  const uint64_t kernel =
      f.write_kernel(0x1000, code, sizeof(code), 16, 64, 0, 0, false, 0, 0, false);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, 64, 64);
  f.engine->run();
  ASSERT_EQ(snapshots->snapshots().size(), 1u);
  const auto &wave = snapshots->snapshots().front();
  EXPECT_EQ(wave.num_sgprs, 16u);
  EXPECT_EQ(wave.sgpr64(14), 1u);
  EXPECT_EQ(wave.sgpr64(2), 1u);
}

TEST(VmFixtureSetupTest, ReportsMalformedConfigAndLeavesFixtureEmpty) {
  EXPECT_FATAL_FAILURE(
      {
        VmFixture fixture;
        fixture.initialize("\"");
        EXPECT_EQ(fixture.engine, nullptr);
        EXPECT_EQ(fixture.soc_ptr, nullptr);
        EXPECT_EQ(fixture.gpu_mem, nullptr);
      },
      "Failed to parse JSON config");
}

TEST(CommandProcessorTest, LocalDispatchObserverAndClockSurvivePluginGroupReplacement) {
  class DispatchLog final : public ExecutionPlugin {
  public:
    DispatchLog() : ExecutionPlugin("dispatch_log") {}
    void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) override {
      starts.push_back(info.dispatch_id);
    }
    void onAmdgpuDispatchExecutionEnd(uint32_t id) override { ends.push_back(id); }
    std::vector<uint32_t> starts;
    std::vector<uint32_t> ends;
  };
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize());
  auto local = std::make_shared<DispatchLog>();
  f.cp()->add_local_plugin(local);
  f.cp()->set_profiling_clock([tick = uint64_t{800}]() mutable { return tick += 100; });
  EXPECT_EQ(f.cp()->profiling_timestamp(), 900u);
  auto plugins = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto observer = std::make_unique<DispatchLog>();
  auto *group_log = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));
  f.soc_ptr->set_plugin_group(plugins);

  const auto kernel = f.write_kernel(0x1000, &SOPP_S_ENDPGM, sizeof(SOPP_S_ENDPGM));
  constexpr uint64_t signal = 0x3000;
  init_completion_signal(f.mem(), signal);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(make_dispatch_packet(kernel, signal));
  for (unsigned i = 0; i < 100 && completion_signal_value(f.mem(), signal) != 0; ++i) {
    (void)f.engine->step();
  }
  ASSERT_EQ(completion_signal_value(f.mem(), signal), 0);
  ASSERT_EQ(local->starts.size(), 1u);
  EXPECT_EQ(local->ends, local->starts);
  EXPECT_EQ(group_log->starts, local->starts);
  EXPECT_EQ(group_log->ends, local->ends);
  EXPECT_EQ(f.mem()->read64(signal + 32), 1000u);
  EXPECT_EQ(f.mem()->read64(signal + 40), 1100u);
}

TEST(CommandProcessorTest, ClockedPlacementRotatesShaderEnginesAtWholeClusterBoundaries) {
  for (uint32_t cluster_size : {1u, 2u}) {
    SCOPED_TRACE(cluster_size);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 4, 64, 104, 256, 2, 10000, true, "clocked"));
    amdgpu::DispatchEntry entry;
    entry.kind = amdgpu::DispatchPacketKind::Kernel;
    entry.dispatch_id = 1;
    entry.kernel_entry_pc = 0x1000;
    entry.grid_yz_valid = true;
    entry.cluster_size_x = cluster_size;
    entry.cluster_count_x = 4 / cluster_size;
    entry.cluster_count_y = entry.cluster_count_z = 1;
    entry.total_wgs = entry.grid_wgs_x = 4;
    entry.workgroup_size_x = entry.kernel_wave_size = 32;
    entry.vgprs_per_wf = 24;
    entry.grid_size_x = 128;
    ASSERT_EQ(amdgpu::CommandProcessorPlacementTestAccess::place(*f.cp(), entry),
              (std::pair{4u, amdgpu::VmAccessOutcome::Complete}));
    for (uint32_t se = 0; se < 2; ++se) {
      auto *cu = f.se(se)->compute_unit(0);
      ASSERT_EQ(cu->num_wfs(), 2u);
      for (uint32_t slot = 0; slot < 2; ++slot) {
        EXPECT_EQ((cu->wf(slot)->wg_id() / cluster_size) % 2, se);
      }
    }
  }
}

TEST(CommandProcessorTest, FanoutAndShaderEngineRotationSkipNarrowRegisterBlocks) {
  const std::string narrow = R"({"name":"se0","type":"shader_engine","children":[
    {"name":"cu","type":"compute_unit","config":[{"key":"sgprs_per_wf","value":"64"}]}]})";
  const std::string wide = R"({"name":"se1","type":"shader_engine","children":[
    {"name":"cu","type":"compute_unit","config":[{"key":"sgprs_per_wf","value":"104"}]}]})";
  const std::string json =
      R"({"config_version":1,"exec_mode":"clocked","num_threads":1,"vm":{"arch":"cdna3"},
    "topology":{"root":{"type":"soc","children":[{"name":"vram","type":"gpu_memory"},
    {"name":"xcd0","type":"xcd","children":[{"name":"cp","type":"command_processor"},
    {"name":"l2","type":"l2_cache"},)" +
      narrow + R"(]},
    {"name":"xcd1","type":"xcd","children":[{"name":"cp","type":"command_processor"},
    {"name":"l2","type":"l2_cache"},)" +
      narrow + "," + wide + R"(]}]}}})";
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize_topology(json));
  const auto kernel = f.write_kernel(0x1000, &SOPP_S_ENDPGM, sizeof(SOPP_S_ENDPGM), 104);
  constexpr uint64_t signal = 0x3000;
  init_completion_signal(f.mem(), signal);
  using test::AqlQueue;
  AqlQueue queue(f.mem(), f.cp(), AqlQueue::DEFAULT_RING_ADDR, AqlQueue::DEFAULT_RING_SIZE,
                 AqlQueue::DEFAULT_READ_PTR_ADDR, AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                 AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/true);
  queue.submit(make_dispatch_packet(kernel, signal, 4 * 64, 64));
  for (unsigned i = 0; i < 100 && completion_signal_value(f.mem(), signal) != 0; ++i) {
    (void)f.engine->step();
  }
  EXPECT_EQ(completion_signal_value(f.mem(), signal), 0);
  EXPECT_EQ(f.cp(0)->dispatched_workgroups(), 0u);
  EXPECT_EQ(f.cp(1)->dispatched_workgroups(), 4u);
  EXPECT_EQ(f.xcd(1)->shader_engine(0)->compute_unit(0)->cycle_count(), 0u);
  EXPECT_GT(f.xcd(1)->shader_engine(1)->compute_unit(0)->cycle_count(), 0u);
}

TEST(CommandProcessorTest, ScratchExhaustionReturnsFailureAndReclaimsPartialWaveSetup) {
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna3", 1, 4));
  KfdProcess process(7);
  std::array<uint8_t, 4096> scratch_backing{};
  process.map_pages(0x10000, scratch_backing.data(), scratch_backing.size());
  amdgpu::LegacyGpuVmAdapter adapter(fixture.soc_ptr->gpu_vm(), fixture.mem());
  const amdgpu::AddressSpaceHandle address_space =
      adapter.register_address_space(7, {.page_table = &process.page_table_,
                                         .page_table_mutex = &process.page_table_mutex_,
                                         .page_table_generation = process.page_table_generation(),
                                         .request_mutex = process.page_table_request_mutex(),
                                         .mutation_epoch = process.page_table_mutation_epoch()});
  ASSERT_TRUE(address_space);
  amdgpu::DispatchEntry entry;
  entry.address_space = address_space;
  entry.process_id = 7;
  entry.kind = amdgpu::DispatchPacketKind::Kernel;
  entry.dispatch_id = 1;
  entry.kernel_entry_pc = 0x8000;
  entry.total_wgs = entry.grid_wgs_x = 1;
  entry.grid_yz_valid = true;
  entry.group_segment_fixed_size = 2048;
  entry.vgprs_per_wf = 24;
  entry.sgprs_per_wf = 104;
  entry.kernel_wave_size = 32;
  entry.wfs_per_workgroup = 2;
  entry.workgroup_size_x = entry.grid_size_x = 64;
  entry.pm4_abi = true;
  entry.private_segment_fixed_size = 8;
  entry.scratch_backing_addr = 0x10000;
  entry.pm4_scratch_pool = std::make_shared<amdgpu::Pm4ScratchPool>(2);
  auto plugin = std::make_unique<ScratchLeaseRace>([&] { return entry.pm4_scratch_pool; });
  ScratchLeaseRace *observed = plugin.get();
  auto plugins = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(plugins->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(plugins);

  // This calls below the PM4 launch catch. Reintroducing the exhaustion throw
  // must fail this test even though the public queue would contain it.
  EXPECT_EQ(amdgpu::CommandProcessorPlacementTestAccess::place(*fixture.cp(), entry),
            (std::pair{0u, amdgpu::VmAccessOutcome::Malformed}));
  ASSERT_NE(observed->lease, nullptr);
  EXPECT_EQ(entry.dispatched_wgs, 0u);
  EXPECT_EQ(observed->waves, 0u);
  EXPECT_EQ(observed->halts, 0u);
  EXPECT_TRUE(fixture.cu()->is_idle());
  EXPECT_TRUE(fixture.cu()->can_accept_workgroup(2, 64 * 1024));
  EXPECT_TRUE(entry.pm4_scratch_pool->available(1));
  EXPECT_FALSE(entry.pm4_scratch_pool->available(2));
  observed->lease.reset();
  ASSERT_TRUE(entry.pm4_scratch_pool->available(2));
  ASSERT_EQ(amdgpu::CommandProcessorPlacementTestAccess::place(*fixture.cp(), entry),
            (std::pair{1u, amdgpu::VmAccessOutcome::Complete}));
  EXPECT_EQ(observed->waves, 2u);
  amdgpu::CommandProcessorPlacementTestAccess::retire(*fixture.cp(), entry, 0);
  EXPECT_TRUE(entry.pm4_scratch_pool->available(2));
}

TEST(Pm4ScratchPoolTest, ExhaustionPreservesLeasesAndSlotsCanBeReused) {
  auto pool = std::make_shared<amdgpu::Pm4ScratchPool>(2);
  util::FailureOr<std::shared_ptr<uint32_t>> maybe_first = pool->acquire();
  ASSERT_TRUE(maybe_first.succeeded());
  std::shared_ptr<uint32_t> first = std::move(maybe_first.value());
  util::FailureOr<std::shared_ptr<uint32_t>> maybe_second = pool->acquire();
  ASSERT_TRUE(maybe_second.succeeded());
  std::shared_ptr<uint32_t> second = std::move(maybe_second.value());
  EXPECT_NE(*first, *second);
  const uint32_t released_slot = *first;
  const uint32_t retained_slot = *second;
  util::StringDiagnostic diagnostic;
  auto report = [&](std::string_view message) {
    EXPECT_FALSE(pool->available(1));
    diagnostic(message);
  };
  util::FailureOr<std::shared_ptr<uint32_t>> exhausted =
      pool->acquire(util::DiagnosticEmitter(report));
  EXPECT_TRUE(exhausted.failed());
  EXPECT_EQ(diagnostic.message(), "PM4 scratch pool exhausted");
  EXPECT_EQ(*first, released_slot);
  EXPECT_EQ(*second, retained_slot);
  std::shared_ptr<uint32_t> retained_owner = first;
  first.reset();
  EXPECT_FALSE(pool->available(1));
  retained_owner.reset();
  ASSERT_TRUE(pool->available(1));
  util::FailureOr<std::shared_ptr<uint32_t>> reused = pool->acquire();
  ASSERT_TRUE(reused.succeeded());
  EXPECT_EQ(*reused.value(), released_slot);
  EXPECT_EQ(*second, retained_slot);
}

TEST(CommandProcessorTest, LargeInternalWorkgroupsKeepCallbackOrderAndReclaimFailedSetup) {
  class WorkgroupWavesPlugin final : public ExecutionPlugin {
  public:
    WorkgroupWavesPlugin() : ExecutionPlugin("workgroup-waves") {}

    std::vector<amdgpu::Wavefront *> group_waves;
    std::vector<amdgpu::Wavefront *> wave_callbacks;
    uint32_t workgroups = 0;

    void onAmdgpuWorkgroupDispatched(uint32_t dispatch, uint32_t group, uint32_t, uint32_t,
                                     std::span<amdgpu::Wavefront *> waves) override {
      ++workgroups;
      group_waves.assign(waves.begin(), waves.end());
      wave_callbacks.clear();
      for (uint32_t index = 0; index < waves.size(); ++index) {
        EXPECT_EQ(waves[index]->dispatch_id(), dispatch);
        EXPECT_EQ(waves[index]->wg_id(), group);
        EXPECT_EQ(waves[index]->wave_in_group(), index);
      }
    }

    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wave) override {
      wave_callbacks.push_back(&wave);
    }
  };

  // CDNA5 permits 64 resident Wave32 contexts. Internal entries can therefore
  // exercise larger groups even though PM4 admission limits groups to 1024 threads.
  for (uint32_t waves : {32u, 33u}) {
    SCOPED_TRACE(waves);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 64));
    auto plugin = std::make_unique<WorkgroupWavesPlugin>();
    auto *observed = plugin.get();
    auto plugins = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(plugins->add(std::move(plugin)));
    f.soc_ptr->set_plugin_group(plugins);
    amdgpu::DispatchEntry entry;
    entry.kind = amdgpu::DispatchPacketKind::Kernel;
    entry.dispatch_id = 1;
    entry.kernel_entry_pc = 0x8000;
    entry.total_wgs = entry.grid_wgs_x = 1;
    entry.grid_yz_valid = true;
    entry.group_segment_fixed_size = 2048;
    entry.vgprs_per_wf = 24;
    entry.kernel_wave_size = 32;
    entry.wfs_per_workgroup = waves;
    entry.workgroup_size_x = entry.grid_size_x = waves * 32;

    ASSERT_EQ(amdgpu::CommandProcessorPlacementTestAccess::place(*f.cp(), entry),
              (std::pair{1u, amdgpu::VmAccessOutcome::Complete}));
    ASSERT_EQ(observed->group_waves.size(), waves);
    EXPECT_EQ(observed->wave_callbacks, observed->group_waves);
    EXPECT_EQ(observed->workgroups, 1u);
    amdgpu::CommandProcessorPlacementTestAccess::retire(*f.cp(), entry, 0);
    EXPECT_EQ(f.cu()->num_wfs(), 0u);

    // Missing launch metadata fails after all waves have been reserved. None
    // may escape to observers or keep resources needed by the following group.
    entry.dispatch_id = 2;
    entry.dispatched_wgs = 0;
    entry.kernel_code_properties = 1;
    entry.queue_ptr = 0x1000;
    EXPECT_EQ(amdgpu::CommandProcessorPlacementTestAccess::place(*f.cp(), entry),
              (std::pair{0u, amdgpu::VmAccessOutcome::Malformed}));
    EXPECT_EQ(observed->workgroups, 1u);
    EXPECT_EQ(f.cu()->num_wfs(), 0u);
    EXPECT_TRUE(f.cu()->can_accept_workgroup(waves, 64 * 1024));

    entry.dispatch_id = 3;
    entry.kernel_code_properties = 0;
    entry.queue_ptr = 0;
    ASSERT_EQ(amdgpu::CommandProcessorPlacementTestAccess::place(*f.cp(), entry),
              (std::pair{1u, amdgpu::VmAccessOutcome::Complete}));
    EXPECT_EQ(observed->workgroups, 2u);
    EXPECT_EQ(observed->wave_callbacks, observed->group_waves);
    amdgpu::CommandProcessorPlacementTestAccess::retire(*f.cp(), entry, 0);
    EXPECT_EQ(f.cu()->num_wfs(), 0u);
  }
}

TEST(ComputeUnitConfigTest, DirectFactoryDiagnosesRejectedConfiguration) {
  using Config = amdgpu::ComputeUnitCore::Config;
  const Config valid{
      .arch = rocjitsu::IsaFamily::Cdna3,
      .num_wf_slots = 8,
      .sgprs_per_wf = 104,
      .vgprs_per_wf = 256,
      .lds_size_kb = 64,
  };
  struct InvalidConfig {
    Config config;
    const char *message;
  };
  std::vector<InvalidConfig> cases;
  Config invalid = valid;
  invalid.num_wf_slots = 33;
  cases.push_back({invalid, "num_wf_slots exceeds the ISA maximum of 32"});
  invalid = valid;
  invalid.vgprs_per_wf = 513;
  cases.push_back({invalid, "effective VGPRs per wavefront exceeds the ISA maximum of 512"});
  invalid = valid;
  invalid.arch = rocjitsu::IsaFamily::Invalid;
  cases.push_back({invalid, "Unsupported architecture for ComputeUnit"});
  invalid.arch = rocjitsu::IsaFamily::Rv64i;
  cases.push_back({invalid, "Unsupported architecture for ComputeUnit"});
  invalid = valid;
  invalid.target = static_cast<rj_code_target_id_t>(UINT32_MAX);
  cases.push_back({invalid, "unsupported concrete GPU target"});

  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.message);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(amdgpu::ComputeUnitCore::validate(test_case.config, diagnostic.emitter()).failed());
    EXPECT_EQ(diagnostic.message(), test_case.message);
    for (auto mode : {simdojo::ExecMode::FUNCTIONAL, simdojo::ExecMode::CLOCKED}) {
      diagnostic("");
      std::unique_ptr<amdgpu::ComputeUnitCore> compute_unit;
      compute_unit = amdgpu::ComputeUnitCore::create("rejected", test_case.config, nullptr, nullptr,
                                                     mode, diagnostic.emitter());
      EXPECT_EQ(compute_unit, nullptr);
      EXPECT_EQ(diagnostic.message(), test_case.message);
    }
  }
}

TEST(ComputeUnitConfigTest, FixtureSetupStopsWithRejectedConfigurationDiagnostic) {
  ::testing::TestPartResultArray failures;
  bool continued_setup = false;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &failures);
    [&] {
      std::unique_ptr<amdgpu::ComputeUnitCore> compute_unit;
      const amdgpu::ComputeUnitCore::Config config{
          .arch = rocjitsu::IsaFamily::Cdna3,
          .num_wf_slots = 33,
          .sgprs_per_wf = 104,
          .vgprs_per_wf = 256,
          .lds_size_kb = 64,
      };
      ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(
          compute_unit, "rejected_fixture", config, nullptr, nullptr));
      continued_setup = true;
    }();
  }
  EXPECT_FALSE(continued_setup);
  ASSERT_GE(failures.size(), 1);
  EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
  EXPECT_NE(std::string(failures.GetTestPartResult(0).message())
                .find("num_wf_slots exceeds the ISA maximum of 32"),
            std::string::npos);
}

TEST(ComputeUnitConfigTest, DirectFactoryDiagnosesUnsupportedExecutionMode) {
  const amdgpu::ComputeUnitCore::Config config{
      .arch = rocjitsu::IsaFamily::Cdna3,
      .num_wf_slots = 8,
      .sgprs_per_wf = 104,
      .vgprs_per_wf = 256,
      .lds_size_kb = 64,
  };
  util::StringDiagnostic diagnostic;
  std::unique_ptr<amdgpu::ComputeUnitCore> compute_unit;
  compute_unit =
      amdgpu::ComputeUnitCore::create("rejected", config, nullptr, nullptr,
                                      static_cast<simdojo::ExecMode>(255), diagnostic.emitter());
  EXPECT_EQ(compute_unit, nullptr);
  EXPECT_EQ(diagnostic.message(), "Unsupported execution mode for ComputeUnit");
}

TEST(ComputeUnitConfigTest, ShaderEngineRejectsInvalidConfiguration) {
  const amdgpu::ShaderEngine::Config config{
      .num_compute_units = 1,
      .compute_unit =
          {
              .arch = rocjitsu::IsaFamily::Cdna3,
              .num_wf_slots = 33,
              .sgprs_per_wf = 104,
              .vgprs_per_wf = 256,
              .lds_size_kb = 64,
          },
  };
  util::StringDiagnostic diagnostic;
  auto shader_engine =
      amdgpu::ShaderEngine::create("rejected", config, rocjitsu::IsaFamily::Cdna3, nullptr, nullptr,
                                   simdojo::ExecMode::FUNCTIONAL, diagnostic.emitter());
  EXPECT_EQ(shader_engine, nullptr);
  EXPECT_EQ(diagnostic.message(), "num_wf_slots exceeds the ISA maximum of 32");
}

TEST(ComputeUnitConfigTest, ConfiguredTopologyRejectsInvalidChildren) {
  VirtualMachine::Config config{};
  config.soc.arch = rocjitsu::IsaFamily::Cdna3;
  config.soc.num_xcds = 2;
  config.soc.xcd.num_shader_engines = 2;
  config.soc.xcd.shader_engine.num_compute_units = 2;
  config.soc.xcd.shader_engine.compute_unit = {
      .arch = rocjitsu::IsaFamily::Cdna3,
      .num_wf_slots = 33,
      .sgprs_per_wf = 104,
      .vgprs_per_wf = 256,
      .lds_size_kb = 64,
  };
  util::StringDiagnostic diagnostic;
  auto xcd = amdgpu::Xcd::create(
      "rejected", config.soc.xcd, config.soc.arch, nullptr, simdojo::ExecMode::FUNCTIONAL,
      std::make_shared<amdgpu::DeviceCacheCoherence>(), diagnostic.emitter());
  EXPECT_EQ(xcd, nullptr);
  EXPECT_EQ(diagnostic.message(), "num_wf_slots exceeds the ISA maximum of 32");
  for (uint32_t num_iods : {0u, 1u}) {
    SCOPED_TRACE(num_iods);
    config.soc.num_iods = num_iods;
    util::StringDiagnostic topology_diagnostic;
    auto vm = VirtualMachine::create(config, topology_diagnostic.emitter());
    EXPECT_EQ(vm, nullptr);
    EXPECT_EQ(topology_diagnostic.message(), "num_wf_slots exceeds the ISA maximum of 32");
  }
}

TEST(ComputeUnitConfigTest, DirectFactoryAcceptsExecutionEnabledConcreteTarget) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  amdgpu::L2Cache l2("l2");
  const amdgpu::ComputeUnitCore::Config config{
      .arch = rocjitsu::IsaFamily::Cdna5,
      .target = ROCJITSU_CODE_TARGET_GFX1251,
      .num_wf_slots = 8,
      .sgprs_per_wf = 104,
      .vgprs_per_wf = 256,
      .lds_size_kb = 64,
  };

  auto compute_unit = amdgpu::ComputeUnitCore::create("cu", config, &memory, &l2);
  ASSERT_NE(compute_unit, nullptr);
  EXPECT_EQ(compute_unit->arch(), rocjitsu::IsaFamily::Cdna5);
}

TEST(ComputeUnitConfigTest, VectorCacheInheritsBackingTransactionPolicy) {
  for (auto policy :
       {amdgpu::MemoryTransactionPolicy{}, amdgpu::MemoryTransactionPolicy::unqualified_64()}) {
    amdgpu::GpuMemory memory("memory", policy);
    amdgpu::L2Cache l2("l2");
    const amdgpu::ComputeUnitCore::Config config{
        .arch = rocjitsu::IsaFamily::Cdna5,
        .target = ROCJITSU_CODE_TARGET_GFX1250,
        .num_wf_slots = 8,
        .sgprs_per_wf = 104,
        .vgprs_per_wf = 256,
        .lds_size_kb = 64,
    };
    auto cu = amdgpu::ComputeUnitCore::create("cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    EXPECT_EQ(cu->l1_vector().transaction_policy().bytes(), policy.bytes());
  }
}

TEST(ComputeUnitConfigTest, DirectFactoryRejectsTargetFromAnotherArchitecture) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  amdgpu::L2Cache l2("l2");
  const amdgpu::ComputeUnitCore::Config config{
      .arch = rocjitsu::IsaFamily::Cdna5,
      .target = ROCJITSU_CODE_TARGET_GFX950,
      .num_wf_slots = 8,
      .sgprs_per_wf = 104,
      .vgprs_per_wf = 256,
      .lds_size_kb = 64,
  };

  util::StringDiagnostic diagnostic;
  std::unique_ptr<amdgpu::ComputeUnitCore> compute_unit;
  compute_unit = amdgpu::ComputeUnitCore::create(
      "cu", config, &memory, &l2, simdojo::ExecMode::FUNCTIONAL, diagnostic.emitter());
  EXPECT_EQ(compute_unit, nullptr);
  EXPECT_EQ(diagnostic.message(),
            "concrete GPU target does not belong to the configured architecture");
}

TEST(LdsAllocationTest, ZeroLdsDispatchKeepsCuBackingUnmaterialized) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 8, /*lds_size_kb=*/64));
  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  const uint64_t kernel_object = f.write_kernel(0x1000, &kCdna5Endpgm, sizeof(kCdna5Endpgm));
  test::AqlQueue queue(f.mem(), f.cp());

  ASSERT_EQ(f.cu()->lds().materialized_size_bytes(), 0u);
  queue.dispatch(kernel_object, /*grid_size_x=*/32, /*workgroup_size_x=*/32);
  f.engine->run();
  EXPECT_EQ(f.cu()->lds().materialized_size_bytes(), 0u);
}

TEST(LdsAllocationTest, DescriptorFixedSizeMaterializesWorkgroupBacking) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 8, /*lds_size_kb=*/64));
  constexpr uint32_t kStaticLdsBytes = 1537;
  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  const uint32_t code[] = {kCdna5Endpgm};
  const uint64_t kernel_object =
      f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                     /*user_sgprs=*/2, kStaticLdsBytes);
  test::AqlQueue queue(f.mem(), f.cp());

  ASSERT_EQ(f.cu()->lds().materialized_size_bytes(), 0u);
  queue.dispatch(kernel_object, /*grid_size_x=*/32, /*workgroup_size_x=*/32);
  f.engine->run();

  constexpr uint32_t kAlignedStaticLdsBytes = 1792;
  EXPECT_GE(f.cu()->lds().materialized_size_bytes(), kAlignedStaticLdsBytes);
  EXPECT_LT(f.cu()->lds().materialized_size_bytes(), f.cu()->lds().size_bytes());
}

TEST(LdsAllocationTest, DispatchUsesTheTargetsAddressableLdsWindow) {
  for (const auto *arch : {"rdna2", "rdna3", "rdna3_5", "rdna4"}) {
    for (const uint32_t requested : {4u, 260u, 512u, 513u, 1024u, 1025u}) {
      SCOPED_TRACE(testing::Message() << arch << " requested=" << requested);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 8, /*lds_size_kb=*/64));
      const auto end = build_s_endpgm(f.cu()->arch());
      ASSERT_TRUE(end.succeeded());
      const uint32_t code[] = {end.value()};
      const auto kernel = f.write_kernel(0x1000, code, sizeof(code));
      auto packet = make_dispatch_packet(kernel, 0, 32, 32);
      packet.group_segment_size = requested;
      auto *capture = f.capture_halts();
      test::AqlQueue queue(f.mem(), f.cp());
      queue.submit(packet);
      f.engine->run();
      ASSERT_EQ(capture->snapshots().size(), 1u);
      const uint32_t granule = f.cu()->arch() == rocjitsu::IsaFamily::Rdna2 ? 1024 : 512;
      EXPECT_EQ(capture->snapshots().front().lds_window_bytes,
                ((requested + granule - 1) / granule) * granule);
    }
  }
}

TEST(LdsAllocationTest, PacketGroupSizeMaterializesDynamicWorkgroupBacking) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 8, /*lds_size_kb=*/64));
  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  const uint32_t code[] = {kCdna5Endpgm};
  const uint64_t kernel_object = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint32_t kDynamicLdsBytes = 6145;
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  packet.setup = 1;
  packet.workgroup_size_x = 32;
  packet.workgroup_size_y = 1;
  packet.workgroup_size_z = 1;
  packet.grid_size_x = 32;
  packet.grid_size_y = 1;
  packet.grid_size_z = 1;
  packet.group_segment_size = kDynamicLdsBytes;
  packet.kernel_object = kernel_object;
  test::AqlQueue queue(f.mem(), f.cp());

  ASSERT_EQ(f.cu()->lds().materialized_size_bytes(), 0u);
  queue.submit(packet);
  f.engine->run();

  constexpr uint32_t kAlignedDynamicLdsBytes = 6400;
  EXPECT_GE(f.cu()->lds().materialized_size_bytes(), kAlignedDynamicLdsBytes);
  EXPECT_LT(f.cu()->lds().materialized_size_bytes(), f.cu()->lds().size_bytes());
}

TEST(VmLifecycleTest, CreateAndDestroy) {
  std::string json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
    "vm":{"arch":"cdna3"},
    "topology":{
      "root":{
        "name":"soc","type":"soc",
        "children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"xcd0","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},
            {"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu[0:3]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"10"},
                {"key":"sgprs_per_wf","value":"104"},
                {"key":"vgprs_per_wf","value":"256"},
                {"key":"lds_size_kb","value":"64"}
              ]}
            ]},
            {"name":"se1","type":"shader_engine","children":[
              {"name":"cu[0:3]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"10"},
                {"key":"sgprs_per_wf","value":"104"},
                {"key":"vgprs_per_wf","value":"256"},
                {"key":"lds_size_kb","value":"64"}
              ]}
            ]}
          ]}
        ]
      },
      "links":[
        {"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},
        {"src":"xcd0.cp.req_1","dst":"xcd0.se0.cu1.cpl","latency":1,"weight":2},
        {"src":"xcd0.cp.req_2","dst":"xcd0.se0.cu2.cpl","latency":1,"weight":2},
        {"src":"xcd0.cp.req_3","dst":"xcd0.se1.cu0.cpl","latency":1,"weight":2},
        {"src":"xcd0.cp.req_4","dst":"xcd0.se1.cu1.cpl","latency":1,"weight":2},
        {"src":"xcd0.cp.req_5","dst":"xcd0.se1.cu2.cpl","latency":1,"weight":2},
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10},
        {"src":"xcd0.se0.cu1.req","dst":"xcd0.l2.cpl_1","latency":1,"weight":10},
        {"src":"xcd0.se0.cu2.req","dst":"xcd0.l2.cpl_2","latency":1,"weight":10},
        {"src":"xcd0.se1.cu0.req","dst":"xcd0.l2.cpl_3","latency":1,"weight":10},
        {"src":"xcd0.se1.cu1.req","dst":"xcd0.l2.cpl_4","latency":1,"weight":10},
        {"src":"xcd0.se1.cu2.req","dst":"xcd0.l2.cpl_5","latency":1,"weight":10}
      ]
    }
  })";
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *soc = loaded.soc();

  auto *xcd = soc->xcd(0);
  EXPECT_EQ(xcd->num_shader_engines(), 2u);
  EXPECT_EQ(xcd->shader_engine(0)->num_compute_units(), 3u);
  EXPECT_EQ(xcd->shader_engine(1)->num_compute_units(), 3u);
}

TEST(VmLifecycleTest, MissingArchFails) {
  const char *json = R"({"config_version":1,"vm":{"gpu":{"num_shader_engines":1}}})";
  rj_vm_t *handle = nullptr;
  EXPECT_NE(rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &handle), ROCJITSU_STATUS_SUCCESS);
}

TEST(VmLifecycleTest, InvalidArchFails) {
  const char *json = R"({"config_version":1,"vm":{"arch":"bogus"}})";
  rj_vm_t *handle = nullptr;
  EXPECT_NE(rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &handle), ROCJITSU_STATUS_SUCCESS);
}

TEST(DispatchEntryTest, InitialExecMaskSupportsWave64GridTail) {
  amdgpu::DispatchEntry entry{};
  entry.grid_size_x = 65;
  entry.grid_wgs_x = 2;
  entry.workgroup_size_x = 64;

  EXPECT_EQ(amdgpu::initial_exec_mask_for_wave(entry, 0, 0, 64), ~0ULL);
  EXPECT_EQ(amdgpu::initial_exec_mask_for_wave(entry, 1, 0, 64), 1ULL);
}

TEST(DispatchEntryTest, InitialExecMaskHandles3DTailWithWorkgroupOffset) {
  amdgpu::DispatchEntry entry{};
  entry.workgroup_id_offset = 100;
  entry.grid_size_x = 4;
  entry.grid_size_y = 3;
  entry.grid_size_z = 3;
  entry.grid_wgs_x = 1;
  entry.grid_wgs_y = 2;
  entry.grid_wgs_z = 2;
  entry.workgroup_size_x = 4;
  entry.workgroup_size_y = 2;
  entry.workgroup_size_z = 2;

  EXPECT_EQ(amdgpu::initial_exec_mask_for_wave(entry, 103, 0, 64), 0xFULL);
}

TEST(CommandProcessorTest, KfdQueueRequestsResizesAndReclaimsDynamicScratchBeforeConsumingPacket) {
  using namespace rocjitsu::amdhsa;

  constexpr uint32_t kProcessId = 7;
  constexpr uint32_t kQueueId = 19;
  constexpr uint32_t kFirstPrivateBytes = 288;
  constexpr uint32_t kSecondPrivateBytes = 1056;
  constexpr uint32_t kThirdPrivateBytes = 10272;
  constexpr uint64_t kRing = 0xF0000000;
  constexpr uint64_t kQueueDescriptor = 0xF0010000;
  constexpr uint64_t kDoorbell = 0xF0020000;
  constexpr uint64_t kQueueSignal = 0xE0000000;
  constexpr uint64_t kMailbox = 0xE0001000;
  constexpr uint64_t kScratchBacking = 0x00800000;
  constexpr uint32_t kEventId = 41;
  constexpr uint64_t kInsufficientScratchWave32 = 0x401;
  constexpr uint64_t kLargeScratchReclaim = 0x200;
  constexpr uint32_t kSignalValueOffset = 8;
  constexpr uint32_t kMailboxPointerOffset = 16;
  constexpr uint32_t kEventIdOffset = 24;
  constexpr uint32_t kWaveSizeFieldShift = 12;

  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5", /*num_cus=*/1, /*num_wf_slots=*/2));
  util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(maybe_endpgm.succeeded());
  const uint32_t code[] = {maybe_endpgm.value()};
  const uint64_t first_kernel = fixture.write_kernel(0x1000, code, sizeof(code));
  fixture.mem()->write32(first_kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                         kFirstPrivateBytes);
  const uint64_t second_kernel = fixture.write_kernel(0x2000, code, sizeof(code));
  fixture.mem()->write32(second_kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                         kSecondPrivateBytes);
  const uint64_t third_kernel = fixture.write_kernel(0x3000, code, sizeof(code));
  fixture.mem()->write32(third_kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                         kThirdPrivateBytes);

  const uint64_t read_pointer = kQueueDescriptor + offsetof(amd_queue_t, read_dispatch_id);
  const uint64_t write_pointer = kQueueDescriptor + offsetof(amd_queue_t, write_dispatch_id);
  fixture.mem()->write64(read_pointer, 0);
  fixture.mem()->write64(write_pointer, 0);
  fixture.mem()->write64(kDoorbell, 0);
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_t, queue_inactive_signal),
                         kQueueSignal);
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_t, scratch_backing_memory_location),
                         0);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_t, queue_properties), 0);
  fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
  fixture.mem()->write64(kQueueSignal + kMailboxPointerOffset, kMailbox);
  fixture.mem()->write32(kQueueSignal + kEventIdOffset, kEventId);

  uint32_t scratch_requests = 0;
  uint32_t scratch_reclaims = 0;
  std::vector<uint64_t> read_pointers_at_request;
  std::vector<uint64_t> read_pointers_at_reclaim;
  amdgpu::InterruptSubscription subscription([&](uint32_t process_id, uint32_t event_id) {
    const uint64_t status = fixture.mem()->read64(kQueueSignal + kSignalValueOffset);
    if (status == 0x10) {
      fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
      return;
    }
    if (status == kLargeScratchReclaim) {
      EXPECT_EQ(process_id, kProcessId);
      EXPECT_EQ(event_id, kEventId);
      EXPECT_EQ(fixture.mem()->read64(kMailbox), kEventId);
      read_pointers_at_reclaim.push_back(fixture.mem()->read64(read_pointer));
      ++scratch_reclaims;

      // Model ROCr's use-once handler. It releases and clears the scratch
      // metadata before dropping the property bit that resumes queue fetch.
      fixture.mem()->write64(
          kQueueDescriptor + offsetof(amd_queue_t, scratch_backing_memory_location), 0);
      fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_t, compute_tmpring_size), 0);
      fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
      fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_t, queue_properties), 0);
      return;
    }
    if (status != kInsufficientScratchWave32) {
      return;
    }
    EXPECT_EQ(process_id, kProcessId);
    EXPECT_EQ(event_id, kEventId);
    EXPECT_EQ(fixture.mem()->read64(kMailbox), kEventId);
    read_pointers_at_request.push_back(fixture.mem()->read64(read_pointer));
    ++scratch_requests;
    if (scratch_requests > 1) {
      const uint64_t previous = scratch_requests - 2;
      EXPECT_EQ(fixture.mem()->read32(kRing + previous * amdgpu::kAqlPacketBytes) & 0xffu,
                HSA_PACKET_TYPE_INVALID)
          << "scratch resize must wait until the previous dispatch releases its packet";
      EXPECT_EQ(fixture.mem()->read64(read_pointer), previous + 1);
    }

    // Model ROCr's dynamic queue handler: install scratch before clearing the
    // retry signal so the next CP pass may safely consume the same packet.
    fixture.mem()->write64(
        kQueueDescriptor + offsetof(amd_queue_t, scratch_backing_memory_location), kScratchBacking);
    const uint32_t private_bytes = scratch_requests == 1   ? kFirstPrivateBytes
                                   : scratch_requests == 2 ? kSecondPrivateBytes
                                                           : kThirdPrivateBytes;
    const uint64_t raw_per_wave = static_cast<uint64_t>(private_bytes) * 32;
    const uint64_t per_wave_stride = ((raw_per_wave + 1023) / 1024) * 1024;
    const uint32_t wavesize_granule =
        isa_properties(rocjitsu::IsaFamily::Cdna5).compute_tmpring_wavesize_granule;
    const uint32_t provisioned_wavesize = static_cast<uint32_t>(per_wave_stride / wavesize_granule);
    fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_t, compute_tmpring_size),
                           1u | (provisioned_wavesize << kWaveSizeFieldShift));
    if (scratch_requests >= 2) {
      fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_t, queue_properties),
                             AMD_QUEUE_PROPERTIES_USE_SCRATCH_ONCE);
    }
    fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
  });

  amdgpu::ComputeQueueConfig queue{};
  queue.interrupt_sink = subscription.sink();
  queue.process_id = kProcessId;
  queue.queue_id = kQueueId;
  queue.ring_base_va = kRing;
  queue.ring_size = 4 * amdgpu::kAqlPacketBytes;
  queue.read_ptr_va = read_pointer;
  queue.write_ptr_va = write_pointer;
  queue.doorbell_va = kDoorbell;
  queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
  queue.uses_kfd_queue_abi = true;
  queue.queue_desc_va = kQueueDescriptor;
  ASSERT_NE(fixture.cp()->register_queue(std::move(queue)), 0u);

  auto *snapshots = fixture.capture_halts();
  hsa_kernel_dispatch_packet_t first_packet =
      make_dispatch_packet(first_kernel, 0, /*grid_size_x=*/64, /*workgroup_size_x=*/32);
  first_packet.private_segment_size = kFirstPrivateBytes;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&first_packet), sizeof(first_packet),
                            kRing);
  hsa_kernel_dispatch_packet_t second_packet =
      make_dispatch_packet(second_kernel, 0, /*grid_size_x=*/32, /*workgroup_size_x=*/32);
  second_packet.private_segment_size = kSecondPrivateBytes;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&second_packet),
                            sizeof(second_packet), kRing + amdgpu::kAqlPacketBytes);
  hsa_kernel_dispatch_packet_t third_packet =
      make_dispatch_packet(third_kernel, 0, /*grid_size_x=*/32, /*workgroup_size_x=*/32);
  third_packet.private_segment_size = kThirdPrivateBytes;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&third_packet), sizeof(third_packet),
                            kRing + 2 * amdgpu::kAqlPacketBytes);
  fixture.mem()->write64(write_pointer, 3);
  fixture.mem()->write64(kDoorbell, 3);
  fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());
  fixture.engine->run();

  EXPECT_EQ(scratch_requests, 3u);
  EXPECT_EQ(scratch_reclaims, 2u);
  EXPECT_EQ(read_pointers_at_request, (std::vector<uint64_t>{0, 1, 2}))
      << "a scratch dispatch was consumed before ROCr installed sufficient backing";
  EXPECT_EQ(read_pointers_at_reclaim, (std::vector<uint64_t>{2, 3}))
      << "a packet following use-once scratch was consumed before ROCr reclaimed it";
  EXPECT_EQ(fixture.cp()->accepted_entry_count_for_test(kQueueId, kProcessId), 3u);
  EXPECT_EQ(fixture.mem()->read64(read_pointer), 3u);
  EXPECT_EQ(fixture.mem()->read64(kQueueDescriptor +
                                  offsetof(amd_queue_t, scratch_backing_memory_location)),
            0u);
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(kQueueId, kProcessId));
  EXPECT_TRUE(fixture.cu()->is_idle());
  ASSERT_EQ(snapshots->snapshots().size(), 4u);
  EXPECT_TRUE(std::ranges::all_of(snapshots->snapshots(), [](const auto &wave) {
    return wave.wf_id == 0;
  })) << "the CP used a physical wave slot beyond COMPUTE_TMPRING_SIZE.WAVES";
}

// Faults the next atomic load of one physical address, as a VFIO backing can
// after translation, and passes every other access to GPU memory.
class FaultNextAtomicLoadAccess final : public amdgpu::PhysicalMemoryAccess {
public:
  explicit FaultNextAtomicLoadAccess(amdgpu::GpuMemory &memory) : memory_(memory) {}

  void fault_next_atomic_load(uint64_t address) { fault_address_ = address; }
  [[nodiscard]] bool fault_pending() const { return fault_address_.has_value(); }

  [[nodiscard]] amdgpu::VmAccessOutcome read(amdgpu::VmMemoryDomain domain, uint64_t address,
                                             std::span<std::byte> bytes) override {
    return memory_.read(domain, address, bytes);
  }
  [[nodiscard]] amdgpu::VmAccessOutcome write(amdgpu::VmMemoryDomain domain, uint64_t address,
                                              std::span<const std::byte> bytes) override {
    return memory_.write(domain, address, bytes);
  }
  [[nodiscard]] amdgpu::AtomicLoadResult atomic_load(amdgpu::VmMemoryDomain domain,
                                                     uint64_t address, uint32_t width) override {
    if (fault_address_ == address) {
      fault_address_.reset();
      return {.outcome = amdgpu::VmAccessOutcome::Faulted};
    }
    return memory_.atomic_load(domain, address, width);
  }
  [[nodiscard]] amdgpu::VmAccessOutcome atomic_store(amdgpu::VmMemoryDomain domain,
                                                     uint64_t address, uint32_t width,
                                                     uint64_t value) override {
    return memory_.atomic_store(domain, address, width, value);
  }
  [[nodiscard]] amdgpu::AtomicCompareExchangeResult
  compare_exchange(amdgpu::VmMemoryDomain domain, uint64_t address, uint32_t width,
                   uint64_t expected, uint64_t desired) override {
    return memory_.compare_exchange(domain, address, width, expected, desired);
  }
  [[nodiscard]] amdgpu::VmAccessOutcome atomic_modify(amdgpu::VmMemoryDomain domain,
                                                      uint64_t address, uint32_t width,
                                                      const AtomicMutation &mutation) override {
    return memory_.atomic_modify(domain, address, width, mutation);
  }

private:
  amdgpu::GpuMemoryPhysicalAccess memory_;
  std::optional<uint64_t> fault_address_;
};

TEST(CommandProcessorTest, DynamicScratchWaitsForRuntimeReleaseBeforeReadingBacking) {
  using namespace rocjitsu::amdhsa;
  constexpr uint32_t kProcessId = 7;
  constexpr uint32_t kQueueId = 19;
  constexpr uint32_t kPrivateBytes = 288;
  constexpr uint64_t kRing = 0xF0000000;
  constexpr uint64_t kQueueDescriptor = 0xF0010000;
  constexpr uint64_t kQueueSignal = 0xE0000000;
  constexpr uint64_t kCompletion = 0xE0001000;
  constexpr uint64_t kOldScratchBacking = 0x00400000;
  constexpr uint64_t kScratchBacking = 0x00800000;
  constexpr uint32_t kEventId = 41;
  constexpr uint64_t kScratchRetryNotification = 0x8000000000000000ull;
  enum class Eviction {
    None,
    ReaddedBeforeRuntimeRelease,
    ReaddedWithRetryNotification,
    ReaddedWithFaultedSignalLoad,
    ReaddedAfterRuntimeRelease,
  };

  for (const auto *arch : {"cdna1", "cdna2", "cdna3", "cdna4", "cdna5", "rdna1", "rdna2", "rdna3",
                           "rdna3_5", "rdna4"}) {
    for (const auto &variant :
         {std::pair{Eviction::None, "None"},
          std::pair{Eviction::ReaddedBeforeRuntimeRelease, "ReaddedBeforeRuntimeRelease"},
          std::pair{Eviction::ReaddedWithRetryNotification, "ReaddedWithRetryNotification"},
          std::pair{Eviction::ReaddedWithFaultedSignalLoad, "ReaddedWithFaultedSignalLoad"},
          std::pair{Eviction::ReaddedAfterRuntimeRelease, "ReaddedAfterRuntimeRelease"}}) {
      const Eviction eviction = variant.first;
      SCOPED_TRACE(arch);
      SCOPED_TRACE(variant.second);
      VmFixture fixture;
      ASSERT_NO_FATAL_FAILURE(fixture.initialize(arch, /*num_cus=*/1, /*num_wf_slots=*/2));
      fixture.engine->register_as_primary();
      const auto physical = std::make_shared<FaultNextAtomicLoadAccess>(*fixture.mem());
      const auto address_space = fixture.soc_ptr->gpu_vm().register_translated(
          kProcessId, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
      ASSERT_TRUE(address_space);
      const auto target = fixture.cu()->arch();
      const auto endpgm = build_s_endpgm(target);
      ASSERT_TRUE(endpgm.succeeded());
      const uint32_t code[] = {endpgm.value()};
      const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code));
      fixture.mem()->write32(kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                             kPrivateBytes);
      kernel_descriptor_t descriptor{};
      RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                         KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
      const uint32_t wave_size = kernel_wavefront_size(target, descriptor);
      const uint64_t expected_request = wave_size == 32 ? 0x401 : 1;
      const uint32_t granule = isa_properties(target).compute_tmpring_wavesize_granule;
      const uint32_t wave_units = (kPrivateBytes * wave_size + granule - 1) / granule;
      const uint64_t read_pointer = kQueueDescriptor + offsetof(amd_queue_t, read_dispatch_id);
      const uint64_t write_pointer = kQueueDescriptor + offsetof(amd_queue_t, write_dispatch_id);
      const uint64_t scratch_backing =
          kQueueDescriptor + offsetof(amd_queue_t, scratch_backing_memory_location);
      const uint64_t tmpring_size = kQueueDescriptor + offsetof(amd_queue_t, compute_tmpring_size);
      fixture.mem()->write64(read_pointer, 0);
      fixture.mem()->write64(write_pointer, 1);
      fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_t, queue_inactive_signal),
                             kQueueSignal);
      // The queue's current allocation is one granule too small for the kernel.
      fixture.mem()->write64(scratch_backing, kOldScratchBacking);
      fixture.mem()->write32(tmpring_size, 1u | ((wave_units - 1) << 12));
      fixture.mem()->write64(kQueueSignal + 8, 0);
      fixture.mem()->write32(kQueueSignal + 24, kEventId);
      fixture.mem()->write64(kCompletion + 8, 1);
      uint32_t requests = 0;
      amdgpu::InterruptSubscription subscription([&](uint32_t process_id, uint32_t event_id) {
        if (fixture.mem()->read64(kQueueSignal + 8) != expected_request) {
          return;
        }
        EXPECT_EQ(process_id, kProcessId);
        EXPECT_EQ(event_id, kEventId);
        ++requests;
      });
      uint64_t registration = 0;
      const auto add_queue = [&] {
        amdgpu::ComputeQueueConfig queue{};
        queue.interrupt_sink = subscription.sink();
        queue.address_space = address_space;
        queue.process_id = kProcessId;
        queue.queue_id = kQueueId;
        queue.ring_base_va = kRing;
        queue.ring_size = amdgpu::kAqlPacketBytes;
        queue.read_ptr_va = read_pointer;
        queue.write_ptr_va = write_pointer;
        queue.doorbell_mode = amdgpu::QueueDoorbellMode::Explicit;
        queue.uses_kfd_queue_abi = true;
        queue.queue_desc_va = kQueueDescriptor;
        registration = fixture.cp()->register_queue(std::move(queue));
        ASSERT_NE(registration, 0u);
        // ADD_QUEUE submits the last reserved packet, write index - 1.
        fixture.cp()->notify_queue_doorbell(registration, 0);
      };
      const auto service_doorbell = [&] {
        const uint64_t passes = fixture.cp()->doorbell_handle_count_for_test();
        fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());
        while (fixture.cp()->doorbell_handle_count_for_test() == passes) {
          ASSERT_TRUE(fixture.engine->step());
        }
      };
      const auto expect_packet_not_admitted = [&] {
        EXPECT_EQ(fixture.cp()->accepted_entry_count_for_test(kQueueId, kProcessId), 0u);
        EXPECT_EQ(fixture.mem()->read64(read_pointer), 0u);
        EXPECT_EQ(fixture.mem()->read64(kCompletion + 8), 1u);
        EXPECT_EQ(fixture.mem()->read64(kQueueSignal + 8) & ~kScratchRetryNotification,
                  expected_request);
      };
      auto *snapshots = fixture.capture_halts();
      auto packet = make_dispatch_packet(kernel, 0, wave_size, wave_size);
      packet.private_segment_size = kPrivateBytes;
      packet.completion_signal.handle = kCompletion;
      fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), kRing);
      ASSERT_NO_FATAL_FAILURE(add_queue());
      while (requests == 0) {
        ASSERT_TRUE(fixture.engine->step());
      }

      if (eviction != Eviction::None) {
        amdgpu::QueuePreemptionState preemption;
        ASSERT_EQ(fixture.cp()->prepare_close_queue_registration(
                      registration, amdgpu::QueueCloseMode::Preempt, &preemption),
                  amdgpu::QueuePrepareCloseStatus::Ready);
        ASSERT_FALSE(preemption.terminal);
      }
      const bool registered_during_resize = eviction != Eviction::ReaddedAfterRuntimeRelease;
      if (eviction == Eviction::ReaddedWithRetryNotification) {
        fixture.mem()->write64(kQueueSignal + 8, expected_request | kScratchRetryNotification);
      }
      if (eviction == Eviction::ReaddedWithFaultedSignalLoad) {
        physical->fault_next_atomic_load(kQueueSignal + 8);
      }
      if (registered_during_resize && eviction != Eviction::None) {
        ASSERT_NO_FATAL_FAILURE(add_queue());
      }

      // ROCr releases the old allocation, then writes the per-wave size before
      // the base address. The inactive signal is the publication boundary.
      fixture.mem()->write32(tmpring_size, 1u | (wave_units << 12));
      if (eviction == Eviction::ReaddedWithFaultedSignalLoad) {
        // Without the signal, the CP cannot tell whether ROCr is resizing.
        fixture.engine->primary_release();
        fixture.engine->run();
        EXPECT_FALSE(physical->fault_pending());
        EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(kQueueId, kProcessId));
        expect_packet_not_admitted();
        EXPECT_TRUE(snapshots->snapshots().empty());
        continue;
      }
      if (registered_during_resize) {
        ASSERT_NO_FATAL_FAILURE(service_doorbell());
        expect_packet_not_admitted();
      }
      fixture.mem()->write64(scratch_backing, kScratchBacking);
      if (registered_during_resize) {
        ASSERT_NO_FATAL_FAILURE(service_doorbell());
        expect_packet_not_admitted();
      }

      // Replacing scratch may invalidate the request's old VM snapshot. The
      // runtime's acknowledgement must be observed through a current snapshot.
      ASSERT_TRUE(fixture.soc_ptr->gpu_vm().invalidate(address_space));
      fixture.mem()->write64(kQueueSignal + 8, 0);
      if (!registered_during_resize) {
        ASSERT_NO_FATAL_FAILURE(add_queue());
      }
      while (fixture.mem()->read64(read_pointer) == 0) {
        ASSERT_TRUE(fixture.engine->step());
      }
      fixture.engine->primary_release();
      fixture.engine->run();
      EXPECT_EQ(requests, 1u);
      EXPECT_EQ(fixture.cp()->accepted_entry_count_for_test(kQueueId, kProcessId), 1u);
      EXPECT_EQ(fixture.mem()->read64(read_pointer), 1u);
      EXPECT_EQ(fixture.mem()->read64(kCompletion + 8), 0u);
      EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(kQueueId, kProcessId));
      ASSERT_EQ(snapshots->snapshots().size(), 1u);
      EXPECT_EQ(snapshots->snapshots()[0].scratch_base, kScratchBacking);
    }
  }
}

TEST(CommandProcessorTest, RuntimeScratchStrideSurvivesLargeThenSmallPrivateSegments) {
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kRing = 0xF0000000;
  constexpr uint64_t kQueue = 0xF0010000;
  constexpr uint64_t kDoorbell = 0xF0020000;
  constexpr uint64_t kMainScratch = 0x00800000;
  constexpr uint64_t kAltScratch = 0x01000000;
  constexpr uint32_t kProcessId = 7, kQueueId = 19, kXcc = 2;
  for (const auto &arch : {"cdna1", "cdna2", "cdna3", "cdna4", "cdna5", "rdna1", "rdna2", "rdna3",
                           "rdna3_5", "rdna4"}) {
    for (bool alternate : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(alternate);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 2));
      f.cp()->set_scratch_xcc_layout_for_test(kXcc, 4);
      f.cp()->set_scratch_wave_divisor(1);
      const auto target = f.cu()->arch();
      const auto properties = isa_properties(target);
      const uint32_t width = kernel_wavefront_size(target, [&] {
        kernel_descriptor_t descriptor{};
        RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                           KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
        return descriptor;
      }());
      util::FailureOr<uint32_t> maybe_s_endpgm = build_s_endpgm(f.cu()->arch());
      ASSERT_TRUE(maybe_s_endpgm.succeeded());
      const uint32_t code[] = {maybe_s_endpgm.value()};
      const uint64_t large = f.write_kernel(0x1000, code, sizeof(code));
      const uint64_t small = f.write_kernel(0x2000, code, sizeof(code));
      f.mem()->write32(large + offsetof(kernel_descriptor_t, private_segment_fixed_size), 1024);
      f.mem()->write32(small + offsetof(kernel_descriptor_t, private_segment_fixed_size), 16);
      const uint64_t stride = alternate ? 128 * 1024 : 64 * 1024;
      const uint32_t tmpring =
          2u | (static_cast<uint32_t>(stride / properties.compute_tmpring_wavesize_granule) << 12);
      f.mem()->write64(kQueue + offsetof(amd_queue_t, read_dispatch_id), 1);
      f.mem()->write64(kQueue + offsetof(amd_queue_t, write_dispatch_id), 3);
      f.mem()->write64(kDoorbell, 3);
      f.mem()->write64(kQueue + offsetof(amd_queue_t, scratch_backing_memory_location),
                       kMainScratch);
      f.mem()->write32(kQueue + offsetof(amd_queue_t, compute_tmpring_size), tmpring);
      if (alternate) {
        f.mem()->write32(kQueue + offsetof(amd_queue_v2_t, caps),
                         AMD_QUEUE_CAPS_CP_ASYNC_RECLAIM | AMD_QUEUE_CAPS_SW_ASYNC_RECLAIM);
        f.mem()->write64(kQueue + offsetof(amd_queue_v2_t, scratch_max_use_index), 0);
        f.mem()->write64(kQueue + offsetof(amd_queue_v2_t, alt_scratch_max_use_index), 3);
        f.mem()->write64(kQueue + offsetof(amd_queue_v2_t, alt_scratch_backing_memory_location),
                         kAltScratch);
        f.mem()->write32(kQueue + offsetof(amd_queue_v2_t, alt_compute_tmpring_size), tmpring);
        f.mem()->write32(kQueue + offsetof(amd_queue_v2_t, alt_scratch_wave64_lane_byte_size),
                         stride / 64);
        f.mem()->write32(kQueue + offsetof(amd_queue_v2_t, alt_scratch_dispatch_limit_x),
                         2 * width);
        f.mem()->write32(kQueue + offsetof(amd_queue_v2_t, alt_scratch_dispatch_limit_y), 1);
        f.mem()->write32(kQueue + offsetof(amd_queue_v2_t, alt_scratch_dispatch_limit_z), 1);
      }
      for (uint32_t index = 1; index <= 2; ++index) {
        auto packet = make_dispatch_packet(index == 1 ? large : small, 0, 2 * width, 2 * width);
        f.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                            kRing + index * amdgpu::kAqlPacketBytes);
      }
      amdgpu::ComputeQueueConfig queue{};
      queue.process_id = kProcessId;
      queue.queue_id = kQueueId;
      queue.ring_base_va = kRing;
      queue.ring_size = 4 * amdgpu::kAqlPacketBytes;
      queue.read_ptr_va = kQueue + offsetof(amd_queue_t, read_dispatch_id);
      queue.write_ptr_va = kQueue + offsetof(amd_queue_t, write_dispatch_id);
      queue.doorbell_va = kDoorbell;
      queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
      queue.uses_kfd_queue_abi = true;
      queue.queue_desc_va = kQueue;
      ASSERT_NE(f.cp()->register_queue(std::move(queue)), 0u);
      auto *snapshots = f.capture_halts();
      f.engine->schedule_event_now(f.cp()->doorbell_event());
      f.engine->run();
      ASSERT_EQ(snapshots->snapshots().size(), 4u);
      for (const auto &wave : snapshots->snapshots()) {
        const uint64_t slot = kXcc * 2 + wave.scratch_scoreboard_id;
        EXPECT_EQ(wave.scratch_base, (alternate ? kAltScratch : kMainScratch) + slot * stride);
      }
      EXPECT_EQ(f.mem()->read64(kQueue + offsetof(amd_queue_t, read_dispatch_id)), 3u);
      EXPECT_FALSE(f.cp()->queue_faulted_for_test(kQueueId, kProcessId));
    }
  }
}

TEST(CommandProcessorTest, Cdna5RuntimeScratchAcceptsTargetGranules) {
  using namespace rocjitsu::amdhsa;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 2));
  constexpr uint64_t kRing = 0xF0000000, kQueue = 0xF0010000, kDoorbell = 0xF0020000;
  constexpr uint64_t kBacking = 0x800000, kStride = 1536;
  util::FailureOr<uint32_t> maybe_s_endpgm_2 = build_s_endpgm(f.cu()->arch());
  ASSERT_TRUE(maybe_s_endpgm_2.succeeded());
  const uint32_t code[] = {maybe_s_endpgm_2.value()};
  const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
  f.mem()->write32(kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size), 48);
  f.mem()->write64(kQueue + offsetof(amd_queue_t, scratch_backing_memory_location), kBacking);
  f.mem()->write32(kQueue + offsetof(amd_queue_t, compute_tmpring_size), 2u | (6u << 12));
  f.mem()->write64(kQueue + offsetof(amd_queue_t, read_dispatch_id), 0);
  f.mem()->write64(kQueue + offsetof(amd_queue_t, write_dispatch_id), 1);
  f.mem()->write64(kDoorbell, 1);
  auto packet = make_dispatch_packet(kernel, 0, 64, 64);
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), kRing);
  amdgpu::ComputeQueueConfig queue{};
  queue.process_id = 7;
  queue.queue_id = 19;
  queue.ring_base_va = kRing;
  queue.ring_size = amdgpu::kAqlPacketBytes;
  queue.read_ptr_va = kQueue + offsetof(amd_queue_t, read_dispatch_id);
  queue.write_ptr_va = kQueue + offsetof(amd_queue_t, write_dispatch_id);
  queue.doorbell_va = kDoorbell;
  queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
  queue.uses_kfd_queue_abi = true;
  queue.queue_desc_va = kQueue;
  ASSERT_NE(f.cp()->register_queue(std::move(queue)), 0u);
  auto *snapshots = f.capture_halts();
  f.engine->schedule_event_now(f.cp()->doorbell_event());
  f.engine->run();
  ASSERT_EQ(snapshots->snapshots().size(), 2u);
  for (const auto &wave : snapshots->snapshots()) {
    EXPECT_EQ(wave.scratch_base, kBacking + wave.scratch_scoreboard_id * kStride);
  }
  EXPECT_EQ(f.mem()->read64(kQueue + offsetof(amd_queue_t, read_dispatch_id)), 1u);
  EXPECT_FALSE(f.cp()->queue_faulted_for_test(19, 7));
}

TEST(CommandProcessorTest, AqlPublicationAcceptsOutOfOrderDoorbells) {
  constexpr uint32_t kQueueId = 20;
  constexpr uint64_t kRing = 0xF0100000;
  constexpr uint64_t kReadPointer = kRing + 256;
  constexpr uint64_t kWritePointer = kReadPointer + 8;
  constexpr uint64_t kFirstSignal = kRing + 512;
  constexpr uint64_t kSecondSignal = kFirstSignal + 64;

  for (const uint64_t index : {uint64_t{0}, uint64_t{3}, (uint64_t{1} << 32) + 3}) {
    SCOPED_TRACE(index);
    for (const bool observe_later_first : {false, true}) {
      SCOPED_TRACE(observe_later_first);
      uint64_t doorbell = UINT64_MAX;
      VmFixture fixture;
      ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", /*num_cus=*/1));
      const uint64_t first_slot = kRing + (index % 4) * amdgpu::kAqlPacketBytes;
      const uint64_t second_slot = kRing + ((index + 1) % 4) * amdgpu::kAqlPacketBytes;
      fixture.mem()->write32(first_slot, HSA_PACKET_TYPE_INVALID);
      fixture.mem()->write32(second_slot, HSA_PACKET_TYPE_INVALID);
      fixture.mem()->write64(kReadPointer, index);
      fixture.mem()->write64(kWritePointer, index + 2);
      fixture.mem()->write64(kFirstSignal + 8, 1);
      fixture.mem()->write64(kSecondSignal + 8, 1);
      amdgpu::ComputeQueueConfig queue{};
      queue.queue_id = kQueueId;
      queue.ring_base_va = kRing;
      queue.ring_size = 4 * amdgpu::kAqlPacketBytes;
      queue.read_ptr_va = kReadPointer;
      queue.write_ptr_va = kWritePointer;
      queue.doorbell_mode = amdgpu::QueueDoorbellMode::HostPolled;
      queue.doorbell_base = &doorbell;
      queue.last_doorbell = UINT64_MAX;
      const uint64_t registration = fixture.cp()->register_queue(std::move(queue));
      ASSERT_NE(registration, 0u);

      hsa_barrier_and_packet_t packet{};
      packet.header = HSA_PACKET_TYPE_BARRIER_AND;
      packet.completion_signal.handle = kSecondSignal;
      fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                                second_slot);
      std::atomic_ref(doorbell).store(index + 1, std::memory_order_release);
      fixture.cp()->notify_queue_doorbell(registration, index + 1);
      if (observe_later_first) {
        ASSERT_TRUE(fixture.engine->step());
        EXPECT_EQ(fixture.cp()->queue_last_doorbell_for_test(registration), index + 1);
        EXPECT_EQ(fixture.mem()->read64(kReadPointer), index);
        EXPECT_EQ(fixture.mem()->read64(kSecondSignal + 8), 1u);
      }

      // The lower-index publisher can overwrite the doorbell before the CP sees
      // the higher index. Reservation and valid headers still expose both slots.
      packet.completion_signal.handle = kFirstSignal;
      fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                                first_slot);
      std::atomic_ref(doorbell).store(index, std::memory_order_release);
      fixture.cp()->notify_queue_doorbell(registration, index);
      fixture.engine->run();
      EXPECT_EQ(fixture.mem()->read64(kReadPointer), index + 2);
      EXPECT_EQ(fixture.mem()->read64(kFirstSignal + 8), 0u);
      EXPECT_EQ(fixture.mem()->read64(kSecondSignal + 8), 0u);
      EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(kQueueId, 0));
      EXPECT_EQ(fixture.mem()->read32(first_slot) & 0xFFu, HSA_PACKET_TYPE_INVALID);
      EXPECT_EQ(fixture.mem()->read32(second_slot) & 0xFFu, HSA_PACKET_TYPE_INVALID);
    }
  }
}

TEST(CommandProcessorTest, AqlReservationsWaitForRingSlotRetirement) {
  constexpr uint32_t kQueueId = 20;
  constexpr uint32_t kCapacity = 4;
  constexpr uint64_t kRing = 0xF0100000;
  constexpr uint64_t kReadPointer = kRing + kCapacity * amdgpu::kAqlPacketBytes;
  constexpr uint64_t kWritePointer = kReadPointer + 8;
  constexpr uint64_t kDoorbell = kWritePointer + 8;
  constexpr uint64_t kSignals = kRing + 512;

  for (const uint64_t index : {uint64_t{0}, uint64_t{3}, (uint64_t{1} << 32) + 3}) {
    SCOPED_TRACE(index);
    for (const auto mode :
         {amdgpu::QueueDoorbellMode::HostPolled, amdgpu::QueueDoorbellMode::VmPolled,
          amdgpu::QueueDoorbellMode::Explicit}) {
      SCOPED_TRACE(static_cast<int>(mode));
      uint64_t doorbell = index + kCapacity - 1;
      VmFixture fixture;
      ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", /*num_cus=*/1));
      // The host still owns a producer waiting to publish after retirement.
      fixture.engine->register_as_primary();
      std::vector<uint32_t> code(amdgpu::ComputeUnitCore::kFunctionalQuantum * 2, SOPP_S_NOP);
      code.push_back(SOPP_S_ENDPGM);
      const uint64_t kernel =
          fixture.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
      fixture.mem()->write64(kReadPointer, index);
      fixture.mem()->write64(kWritePointer, index + kCapacity);
      fixture.mem()->write64(kDoorbell, doorbell);
      for (uint32_t offset = 0; offset < kCapacity; ++offset) {
        const uint64_t signal = kSignals + offset * 64;
        auto packet = make_dispatch_packet(kernel, 0, 64, 64);
        packet.completion_signal.handle = signal;
        fixture.mem()->write64(signal + 8, 1);
        const uint64_t slot = kRing + ((index + offset) % kCapacity) * amdgpu::kAqlPacketBytes;
        fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), slot);
      }
      amdgpu::ComputeQueueConfig queue{};
      queue.queue_id = kQueueId;
      queue.ring_base_va = kRing;
      queue.ring_size = kCapacity * amdgpu::kAqlPacketBytes;
      queue.read_ptr_va = kReadPointer;
      queue.write_ptr_va = kWritePointer;
      queue.doorbell_mode = mode;
      queue.doorbell_base = &doorbell;
      queue.doorbell_va = kDoorbell;
      queue.last_doorbell = UINT64_MAX;
      const uint64_t registration = fixture.cp()->register_queue(std::move(queue));
      ASSERT_NE(registration, 0u);
      fixture.cp()->notify_queue_doorbell(registration, doorbell);
      ASSERT_TRUE(fixture.engine->step());
      ASSERT_EQ(fixture.cp()->dispatched_count(), kCapacity);
      ASSERT_EQ(fixture.mem()->read64(kReadPointer), index);
      const uint64_t wrapped_slot = kRing + (index % kCapacity) * amdgpu::kAqlPacketBytes;
      ASSERT_EQ(fixture.mem()->read32(wrapped_slot) & 0xFFu, HSA_PACKET_TYPE_KERNEL_DISPATCH);

      // Reserve the next index while every ring slot still belongs to live
      // work. Its producer cannot overwrite the old header or ring yet.
      fixture.mem()->write64(kWritePointer, index + kCapacity + 1);
      const uint64_t passes = fixture.cp()->doorbell_handle_count_for_test();
      fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());
      while (fixture.cp()->doorbell_handle_count_for_test() == passes) {
        ASSERT_TRUE(fixture.engine->step());
      }
      EXPECT_EQ(fixture.cp()->dispatched_count(), kCapacity);
      EXPECT_EQ(fixture.mem()->read64(kReadPointer), index);
      while (fixture.mem()->read64(kReadPointer) < index + kCapacity) {
        ASSERT_TRUE(fixture.engine->step());
      }
      EXPECT_EQ(fixture.cp()->dispatched_count(), kCapacity);
      EXPECT_EQ(fixture.mem()->read64(kReadPointer), index + kCapacity);
      for (uint32_t offset = 0; offset < kCapacity; ++offset) {
        EXPECT_EQ(fixture.mem()->read64(kSignals + offset * 64 + 8), 0u);
      }

      // Only retirement releases the wrapped slot. Publish the genuine next
      // packet and verify it still executes exactly once.
      const uint64_t signal = kSignals + kCapacity * 64;
      auto packet = make_dispatch_packet(kernel, 0, 64, 64);
      packet.completion_signal.handle = signal;
      fixture.mem()->write64(signal + 8, 1);
      fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                                wrapped_slot);
      std::atomic_ref(doorbell).store(index + kCapacity, std::memory_order_release);
      fixture.mem()->write64(kDoorbell, index + kCapacity);
      fixture.cp()->notify_queue_doorbell(registration, index + kCapacity);
      while (fixture.mem()->read64(kReadPointer) < index + kCapacity + 1) {
        ASSERT_TRUE(fixture.engine->step());
      }
      fixture.engine->primary_release();
      fixture.engine->run();
      EXPECT_EQ(fixture.cp()->dispatched_count(), kCapacity + 1);
      EXPECT_EQ(fixture.mem()->read64(kReadPointer), index + kCapacity + 1);
      EXPECT_EQ(fixture.mem()->read64(signal + 8), 0u);
      EXPECT_EQ(fixture.mem()->read32(wrapped_slot) & 0xFFu, HSA_PACKET_TYPE_INVALID);
      EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(kQueueId, 0));
    }
  }
}

TEST(CommandProcessorTest, AqlPublicationWaitsForFirstDoorbell) {
  constexpr uint64_t kRing = 0xF0100000;
  constexpr uint64_t kReadPointer = kRing + 256;
  constexpr uint64_t kWritePointer = kReadPointer + 8;
  constexpr uint64_t kSignal = kRing + 512;
  uint64_t doorbell = UINT64_MAX;
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna4", /*num_cus=*/1));
  fixture.mem()->write64(kReadPointer, 0);
  fixture.mem()->write64(kWritePointer, 1);
  fixture.mem()->write64(kSignal + 8, 1);
  hsa_barrier_and_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_BARRIER_AND;
  packet.completion_signal.handle = kSignal;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), kRing);
  amdgpu::ComputeQueueConfig queue{};
  queue.queue_id = 20;
  queue.ring_base_va = kRing;
  queue.ring_size = 4 * amdgpu::kAqlPacketBytes;
  queue.read_ptr_va = kReadPointer;
  queue.write_ptr_va = kWritePointer;
  queue.doorbell_mode = amdgpu::QueueDoorbellMode::HostPolled;
  queue.doorbell_base = &doorbell;
  queue.last_doorbell = UINT64_MAX;
  const uint64_t registration = fixture.cp()->register_queue(std::move(queue));
  ASSERT_NE(registration, 0u);

  fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());
  ASSERT_TRUE(fixture.engine->step());
  EXPECT_EQ(fixture.cp()->queue_last_doorbell_for_test(registration), UINT64_MAX);
  EXPECT_EQ(fixture.mem()->read64(kReadPointer), 0u);
  EXPECT_EQ(fixture.mem()->read64(kSignal + 8), 1u);
  std::atomic_ref(doorbell).store(0, std::memory_order_release);
  fixture.cp()->notify_queue_doorbell(registration, 0);
  fixture.engine->run();
  EXPECT_EQ(fixture.mem()->read64(kReadPointer), 1u);
  EXPECT_EQ(fixture.mem()->read64(kSignal + 8), 0u);
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(20, 0));
}

class ScratchRequestCloseTest : public ::testing::TestWithParam<bool> {};

TEST_P(ScratchRequestCloseTest, HandlesBusyInactiveSignal) {
  using namespace rocjitsu::amdhsa;

  constexpr uint32_t kProcessId = 7;
  constexpr uint32_t kQueueId = 20;
  constexpr uint32_t kPrivateBytes = 10272;
  constexpr uint64_t kRing = 0xF0100000;
  constexpr uint64_t kQueueDescriptor = 0xF0110000;
  constexpr uint64_t kQueueSignal = 0xE0100000;
  constexpr uint64_t kMailbox = 0xE0101000;
  constexpr uint32_t kEventId = 42;
  constexpr uint64_t kInsufficientScratchWave32 = 0x401;
  constexpr uint32_t kSignalValueOffset = 8;
  constexpr uint32_t kMailboxPointerOffset = 16;
  constexpr uint32_t kEventIdOffset = 24;

  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5", /*num_cus=*/1, /*num_wf_slots=*/2));
  const uint32_t code[] = {SOPP_S_ENDPGM};
  const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code));
  fixture.mem()->write32(kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                         kPrivateBytes);

  const uint64_t read_pointer = kQueueDescriptor + offsetof(amd_queue_t, read_dispatch_id);
  const uint64_t write_pointer = kQueueDescriptor + offsetof(amd_queue_t, write_dispatch_id);
  fixture.mem()->write64(read_pointer, 0);
  fixture.mem()->write64(write_pointer, 0);
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_t, queue_inactive_signal),
                         kQueueSignal);
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_t, scratch_backing_memory_location),
                         0);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_t, queue_properties), 0);
  // A nonzero value different from the requested status holds publication at
  // StoreStatus until ROCr makes the inactive signal available.
  fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 1);
  fixture.mem()->write64(kQueueSignal + kMailboxPointerOffset, kMailbox);
  fixture.mem()->write32(kQueueSignal + kEventIdOffset, kEventId);

  uint32_t scratch_requests = 0;
  amdgpu::InterruptSubscription subscription([&](uint32_t process_id, uint32_t event_id) {
    if (fixture.mem()->read64(kQueueSignal + kSignalValueOffset) != kInsufficientScratchWave32) {
      return;
    }
    EXPECT_EQ(process_id, kProcessId);
    EXPECT_EQ(event_id, kEventId);
    EXPECT_EQ(fixture.mem()->read64(kMailbox), kEventId);
    ++scratch_requests;
    // Model ROCr exhausting both scratch allocators: leave the status and queue
    // metadata untouched, then suspend and destroy the queue below.
  });

  amdgpu::ComputeQueueConfig queue{};
  queue.interrupt_sink = subscription.sink();
  queue.process_id = kProcessId;
  queue.queue_id = kQueueId;
  queue.ring_base_va = kRing;
  queue.ring_size = amdgpu::kAqlPacketBytes;
  queue.read_ptr_va = read_pointer;
  queue.write_ptr_va = write_pointer;
  queue.doorbell_mode = amdgpu::QueueDoorbellMode::Explicit;
  queue.uses_kfd_queue_abi = true;
  queue.queue_desc_va = kQueueDescriptor;
  const uint64_t registration = fixture.cp()->register_queue(std::move(queue));
  ASSERT_NE(registration, 0u);

  hsa_kernel_dispatch_packet_t packet =
      make_dispatch_packet(kernel, 0, /*grid_size_x=*/32, /*workgroup_size_x=*/32);
  packet.private_segment_size = kPrivateBytes;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), kRing);
  fixture.mem()->write64(write_pointer, 1);
  fixture.cp()->notify_queue_doorbell(registration, 1);
  ASSERT_TRUE(fixture.engine->step());
  EXPECT_EQ(scratch_requests, 0u);
  EXPECT_EQ(fixture.mem()->read64(kQueueSignal + kSignalValueOffset), 1u);
  EXPECT_EQ(fixture.cp()->accepted_entry_count_for_test(kQueueId, kProcessId), 0u);
  EXPECT_EQ(fixture.cp()->prepare_unregister_queue_registration(registration),
            amdgpu::QueuePrepareCloseStatus::Busy)
      << "queue removal must wait for the scratch notification to be published";
  EXPECT_EQ(fixture.cp()->registered_queue_count_for_test(), 1u);

  if (GetParam()) {
    EXPECT_EQ(fixture.cp()->prepare_close_queue_registration(registration,
                                                             amdgpu::QueueCloseMode::Destroy),
              amdgpu::QueuePrepareCloseStatus::Ready);
    EXPECT_EQ(fixture.cp()->registered_queue_count_for_test(), 0u);
    EXPECT_EQ(fixture.mem()->read64(kQueueSignal + kSignalValueOffset), 1u);
    EXPECT_EQ(scratch_requests, 0u);
    return;
  }

  fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
  fixture.cp()->notify_queue_doorbell(registration, 1);
  for (uint32_t step = 0; step < 32 && scratch_requests == 0; ++step) {
    ASSERT_TRUE(fixture.engine->step());
  }

  ASSERT_EQ(scratch_requests, 1u);
  EXPECT_EQ(fixture.mem()->read64(read_pointer), 0u)
      << "the scratch-needing packet must remain available to ROCr";
  EXPECT_EQ(fixture.cp()->reconfigure_queue_registration(
                registration, {.ring_base_address = kRing + 0x1000,
                               .ring_size_bytes = amdgpu::kAqlPacketBytes,
                               .scheduling_percentage = 100}),
            amdgpu::QueueReconfigureStatus::Busy);
  // Restore the original geometry so each change is checked independently,
  // even if a regression incorrectly accepts the preceding update.
  ASSERT_TRUE(
      fixture.cp()->update_queue_registration(registration, kRing, amdgpu::kAqlPacketBytes, 100));
  EXPECT_EQ(fixture.cp()->reconfigure_queue_registration(
                registration, {.ring_base_address = kRing,
                               .ring_size_bytes = 2 * amdgpu::kAqlPacketBytes,
                               .scheduling_percentage = 100}),
            amdgpu::QueueReconfigureStatus::Busy);
  EXPECT_EQ(fixture.mem()->read64(read_pointer), 0u);
  ASSERT_TRUE(fixture.cp()->update_queue_registration(registration, kRing, amdgpu::kAqlPacketBytes,
                                                      /*queue_percentage=*/0));
  EXPECT_EQ(fixture.cp()->prepare_unregister_queue_registration(registration),
            amdgpu::QueuePrepareCloseStatus::Ready)
      << "a delivered scratch request is runtime-owned and must not pin queue teardown";
  EXPECT_EQ(fixture.cp()->registered_queue_count_for_test(), 0u);
}

INSTANTIATE_TEST_SUITE_P(ScratchRequest, ScratchRequestCloseTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool> &test) {
                           return test.param ? "Destroy" : "Graceful";
                         });

TEST(CommandProcessorTest, KfdQueueHonorsAsyncScratchCutoffsAndTracksPerXccUse) {
  using namespace rocjitsu::amdhsa;

  constexpr uint32_t kProcessId = 7;
  constexpr uint32_t kQueueId = 23;
  constexpr uint32_t kPrivateBytes = 288;
  constexpr uint64_t kRing = 0xF1000000;
  constexpr uint64_t kQueueDescriptor = 0xF1010000;
  constexpr uint64_t kDoorbell = 0xF1020000;
  constexpr uint64_t kQueueSignal = 0xE1000000;
  constexpr uint64_t kMailbox = 0xE1001000;
  constexpr uint64_t kMainScratch = 0x00900000;
  constexpr uint64_t kAlternateScratch = 0x00A00000;
  constexpr uint32_t kEventId = 43;
  constexpr uint32_t kPreservedCapability = 1u << 7;
  constexpr uint64_t kInsufficientScratchWave32 = 0x401;
  constexpr uint32_t kSignalValueOffset = 8;
  constexpr uint32_t kMailboxPointerOffset = 16;
  constexpr uint32_t kEventIdOffset = 24;
  constexpr uint32_t kWaveSizeFieldShift = 12;
  constexpr uint32_t kXccId = 2;
  constexpr uint32_t kXccCount = 4;

  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5", /*num_cus=*/1, /*num_wf_slots=*/2,
                                             /*lds_size_kb=*/64,
                                             /*sgprs_per_wf=*/104, /*vgprs_per_wf=*/256,
                                             /*num_shader_engines=*/2));
  fixture.cp()->set_scratch_wave_divisor(2);
  fixture.cp()->set_scratch_xcc_layout_for_test(kXccId, kXccCount);
  util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(maybe_endpgm.succeeded());
  const uint32_t code[] = {maybe_endpgm.value()};
  const uint64_t kernel = fixture.write_kernel(0x4000, code, sizeof(code));
  fixture.mem()->write32(kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                         kPrivateBytes);

  const uint64_t read_pointer = kQueueDescriptor + offsetof(amd_queue_t, read_dispatch_id);
  const uint64_t write_pointer = kQueueDescriptor + offsetof(amd_queue_t, write_dispatch_id);
  const uint64_t caps_address = kQueueDescriptor + offsetof(amd_queue_v2_t, caps);
  const uint64_t main_last_used = kQueueDescriptor +
                                  offsetof(amd_queue_v2_t, scratch_last_used_index) +
                                  kXccId * sizeof(scratch_last_used_index_xcc_t) +
                                  offsetof(scratch_last_used_index_xcc_t, main);
  const uint64_t alternate_last_used =
      kQueueDescriptor + offsetof(amd_queue_v2_t, scratch_last_used_index) +
      kXccId * sizeof(scratch_last_used_index_xcc_t) + offsetof(scratch_last_used_index_xcc_t, alt);
  const auto properties = isa_properties(rocjitsu::IsaFamily::Cdna5);
  const uint64_t raw_per_wave = static_cast<uint64_t>(kPrivateBytes) * 32;
  const uint64_t per_wave_stride = ((raw_per_wave + 1023) / 1024) * 1024;
  const uint32_t provisioned_wavesize =
      static_cast<uint32_t>(per_wave_stride / properties.compute_tmpring_wavesize_granule);
  const uint32_t runtime_tmpring = 7u | (provisioned_wavesize << kWaveSizeFieldShift);

  fixture.mem()->write64(read_pointer, 1);
  fixture.mem()->write64(write_pointer, 1);
  fixture.mem()->write64(kDoorbell, 1);
  fixture.mem()->write32(caps_address, AMD_QUEUE_CAPS_SW_ASYNC_RECLAIM | kPreservedCapability);
  fixture.mem()->write64(
      kQueueDescriptor + offsetof(amd_queue_v2_t, scratch_backing_memory_location), kMainScratch);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, compute_tmpring_size),
                         runtime_tmpring);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, scratch_wave64_lane_byte_size),
                         kPrivateBytes / 2);
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_v2_t, scratch_max_use_index), 0);
  fixture.mem()->write64(kQueueDescriptor +
                             offsetof(amd_queue_v2_t, alt_scratch_backing_memory_location),
                         kAlternateScratch);
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_v2_t, alt_scratch_max_use_index), 1);
  fixture.mem()->write32(kQueueDescriptor +
                             offsetof(amd_queue_v2_t, alt_scratch_wave64_lane_byte_size),
                         kPrivateBytes / 2);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, alt_scratch_dispatch_limit_x),
                         64);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, alt_scratch_dispatch_limit_y),
                         1);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, alt_scratch_dispatch_limit_z),
                         1);
  fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, alt_compute_tmpring_size),
                         1u | (provisioned_wavesize << kWaveSizeFieldShift));
  fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_t, queue_inactive_signal),
                         kQueueSignal);
  fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
  fixture.mem()->write64(kQueueSignal + kMailboxPointerOffset, kMailbox);
  fixture.mem()->write32(kQueueSignal + kEventIdOffset, kEventId);

  uint32_t scratch_requests = 0;
  amdgpu::InterruptSubscription subscription([&](uint32_t process_id, uint32_t event_id) {
    const uint64_t status = fixture.mem()->read64(kQueueSignal + kSignalValueOffset);
    if (status == 0x10) {
      fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
      return;
    }
    if (status != kInsufficientScratchWave32) {
      return;
    }
    EXPECT_EQ(process_id, kProcessId);
    EXPECT_EQ(event_id, kEventId);
    EXPECT_EQ(fixture.mem()->read64(kMailbox), kEventId);
    EXPECT_EQ(fixture.mem()->read64(read_pointer), 2u);
    ++scratch_requests;

    fixture.mem()->write64(
        kQueueDescriptor + offsetof(amd_queue_v2_t, scratch_backing_memory_location), kMainScratch);
    fixture.mem()->write32(kQueueDescriptor + offsetof(amd_queue_v2_t, compute_tmpring_size),
                           runtime_tmpring);
    fixture.mem()->write64(kQueueDescriptor + offsetof(amd_queue_v2_t, scratch_max_use_index), 2);
    fixture.mem()->write64(kQueueSignal + kSignalValueOffset, 0);
  });

  amdgpu::ComputeQueueConfig queue{};
  queue.interrupt_sink = subscription.sink();
  queue.process_id = kProcessId;
  queue.queue_id = kQueueId;
  queue.ring_base_va = kRing;
  queue.ring_size = 4 * amdgpu::kAqlPacketBytes;
  queue.read_ptr_va = read_pointer;
  queue.write_ptr_va = write_pointer;
  queue.doorbell_va = kDoorbell;
  queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
  queue.uses_kfd_queue_abi = true;
  queue.queue_desc_va = kQueueDescriptor;
  ASSERT_NE(fixture.cp()->register_queue(std::move(queue)), 0u);
  EXPECT_EQ(fixture.mem()->read32(caps_address), AMD_QUEUE_CAPS_CP_ASYNC_RECLAIM |
                                                     AMD_QUEUE_CAPS_SW_ASYNC_RECLAIM |
                                                     kPreservedCapability);

  auto *snapshots = fixture.capture_halts();
  hsa_kernel_dispatch_packet_t first_packet =
      make_dispatch_packet(kernel, 0, /*grid_size_x=*/64, /*workgroup_size_x=*/32);
  first_packet.private_segment_size = kPrivateBytes;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&first_packet), sizeof(first_packet),
                            kRing + amdgpu::kAqlPacketBytes);
  hsa_kernel_dispatch_packet_t second_packet = make_dispatch_packet(kernel, 0);
  second_packet.private_segment_size = kPrivateBytes;
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&second_packet),
                            sizeof(second_packet), kRing + 2 * amdgpu::kAqlPacketBytes);
  fixture.mem()->write64(write_pointer, 3);
  fixture.mem()->write64(kDoorbell, 3);
  fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());
  fixture.engine->run();

  EXPECT_EQ(scratch_requests, 1u)
      << "the second dispatch used alternate scratch past its maximum-use index";
  EXPECT_EQ(fixture.cp()->accepted_entry_count_for_test(kQueueId, kProcessId), 2u);
  EXPECT_EQ(fixture.mem()->read64(read_pointer), 3u);
  EXPECT_EQ(fixture.mem()->read64(alternate_last_used), 1u);
  EXPECT_EQ(fixture.mem()->read64(main_last_used), 2u);
  EXPECT_EQ(fixture.mem()->read64(kQueueDescriptor +
                                  offsetof(amd_queue_v2_t, scratch_last_used_index) +
                                  sizeof(scratch_last_used_index_xcc_t) +
                                  offsetof(scratch_last_used_index_xcc_t, alt)),
            0u);
  EXPECT_EQ(
      fixture.mem()->read32(kQueueDescriptor + offsetof(amd_queue_v2_t, compute_tmpring_size)),
      runtime_tmpring)
      << "the CP overwrote ROCr's scratch occupancy limit";
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(kQueueId, kProcessId));
  EXPECT_TRUE(fixture.cu()->is_idle());
  ASSERT_FALSE(snapshots->snapshots().empty());
  const uint32_t alternate_dispatch_id = snapshots->snapshots().front().dispatch_id;
  uint32_t alternate_waves = 0;
  const uint64_t alternate_scratch_end = kAlternateScratch + kXccCount * 2 * per_wave_stride;
  std::array<bool, 2> used_shader_engine{};
  for (const auto &wave : snapshots->snapshots()) {
    if (wave.dispatch_id != alternate_dispatch_id) {
      continue;
    }
    ++alternate_waves;
    EXPECT_EQ(wave.wf_id, 0u) << "alternate scratch exceeded ALT_COMPUTE_TMPRING_SIZE.WAVES";
    ASSERT_LT(wave.shader_engine_id, used_shader_engine.size());
    used_shader_engine[wave.shader_engine_id] = true;
    EXPECT_EQ(wave.scratch_scoreboard_id, 0u);
    EXPECT_GE(wave.scratch_base, kAlternateScratch);
    EXPECT_LT(wave.scratch_base, alternate_scratch_end)
        << "alternate scratch addressed beyond ROCr's compact per-SE backing";
  }
  EXPECT_EQ(alternate_waves, 2u);
  EXPECT_TRUE(std::ranges::all_of(used_shader_engine, [](bool used) { return used; }));
}

TEST(CommandProcessorTest, DebugSuspendedEmptyQueueDefersNewDispatchUntilResume) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 2));
  const uint32_t code[] = {SOPP_S_ENDPGM};
  uint64_t kernel_object = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(f.mem(), f.cp());

  // Queue suspension is persistent HQD state. It must block packets submitted
  // after an empty queue was suspended, not just pause waves already resident.
  f.cp()->set_queue_debug_suspended(/*queue_id=*/1, /*process_id=*/0, true);
  queue.dispatch(kernel_object, 64);
  (void)f.engine->step();
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);

  f.cp()->set_queue_debug_suspended(/*queue_id=*/1, /*process_id=*/0, false);
  f.engine->run();
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 1u);
}

TEST(CommandProcessorTest, DebugResumeWithOnlyResidentWorkDoesNotRescanQueue) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 2));
  std::vector<uint32_t> code(amdgpu::ComputeUnitCore::kFunctionalQuantum * 2, SOPP_S_NOP);
  code.push_back(SOPP_S_ENDPGM);
  uint64_t kernel_object = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());

  queue.dispatch(kernel_object, 64);
  ASSERT_TRUE(f.engine->step());
  ASSERT_EQ(f.cp()->dispatched_count(), 1u);
  ASSERT_TRUE(f.cu()->has_active_wfs());
  auto *wave = f.cu()->wf(0);
  ASSERT_NE(wave, nullptr);

  // Model a command-processor event that was already queued when KFD froze the
  // resident wave. Consuming that event while no packet is unread must not
  // manufacture deferred work and create a resume/event chain.
  f.cp()->set_queue_debug_suspended(/*queue_id=*/1, /*process_id=*/0, true);
  wave->set_debug_suspended(true);
  f.engine->schedule_event_now(f.cp()->doorbell_event());
  ASSERT_TRUE(f.engine->step());
  const uint64_t passes_before_resume = f.cp()->doorbell_handle_count_for_test();

  wave->set_debug_suspended(false);
  f.cu()->schedule_work_async();
  f.cp()->set_queue_debug_suspended(/*queue_id=*/1, /*process_id=*/0, false);
  ASSERT_TRUE(f.engine->step());

  EXPECT_EQ(f.cp()->doorbell_handle_count_for_test(), passes_before_resume);
  f.engine->run();
  EXPECT_FALSE(f.cu()->has_active_wfs());
}

TEST(CommandProcessorTest, RetryNotificationsCoalesceWithoutSuppressingDoorbells) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 2));
  auto *cp = f.cp();
  const uint64_t passes_before = cp->doorbell_handle_count_for_test();

  EXPECT_TRUE(cp->schedule_retry_event_for_test());
  for (uint32_t request = 1; request < 32; ++request) {
    EXPECT_FALSE(cp->schedule_retry_event_for_test());
  }
  f.engine->schedule_event_now(cp->doorbell_event());
  f.engine->schedule_event_now(cp->doorbell_event());

  f.engine->run();

  EXPECT_EQ(cp->doorbell_handle_count_for_test() - passes_before, 3u);
}

TEST(CommandProcessorTest, FreshStallPullsPendingRecheckEarlier) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 2, 64, 104, 256, 1, 100000));
  constexpr uint64_t kPersistentSignal = 0x7000;
  constexpr uint64_t kFreshSignal = 0x7100;
  constexpr uint64_t kFreshReadPointer = 0xf0110000;
  constexpr uint32_t kSignalValueOffset = 8;
  f.mem()->write64(kPersistentSignal + kSignalValueOffset, 1);
  f.mem()->write64(kFreshSignal + kSignalValueOffset, 1);
  auto tick = [&] { return f.engine->context(f.cp()->partition_id()).current_tick(); };
  test::AqlQueue blocked(f.mem(), f.cp());
  test::AqlQueue fresh(f.mem(), f.cp(), 0xf0100000, 4096, kFreshReadPointer, 0xf0110008, 0xf0110010,
                       false, 2);
  blocked.barrier_and(kPersistentSignal);
  while (tick() < 20000) {
    ASSERT_TRUE(f.engine->step());
  }

  const auto start = tick();
  fresh.barrier_and();
  fresh.barrier_and(kFreshSignal);
  ASSERT_TRUE(f.engine->step());
  ASSERT_EQ(f.mem()->read64(kFreshReadPointer), 1u);
  f.mem()->write64(kFreshSignal + kSignalValueOffset, 0);
  for (uint32_t step = 0; step < 16 && f.mem()->read64(kFreshReadPointer) < 2; ++step) {
    ASSERT_TRUE(f.engine->step());
  }
  EXPECT_EQ(f.mem()->read64(kFreshReadPointer), 2u);
  EXPECT_LE(tick() - start, 2u);
}

TEST(CommandProcessorTest, PendingRetryDoesNotSurviveEngineShutdown) {
  util::StringDiagnostic admission_diagnostic;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 2));
  auto *cp = f.cp();
  ASSERT_TRUE(cp->schedule_retry_event_for_test());

  f.engine->shutdown();
  ASSERT_TRUE(f.engine->create(admission_diagnostic.emitter()).succeeded())
      << admission_diagnostic.message();
  const uint64_t passes_before = cp->doorbell_handle_count_for_test();
  ASSERT_TRUE(cp->schedule_retry_event_for_test());

  f.engine->run();

  EXPECT_EQ(cp->doorbell_handle_count_for_test() - passes_before, 1u);
}

TEST(FunctionalSchedulingTest, ReadyComputeUnitsEachRunOneFunctionalQuantum) {
  constexpr uint64_t kCodeAddress = 0x1000;

  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 2, 1));
  std::vector<uint32_t> code(amdgpu::ComputeUnitCore::kFunctionalQuantum + 1, SOPP_S_NOP);
  code.push_back(SOPP_S_ENDPGM);
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(code.data()),
                      code.size() * sizeof(uint32_t), kCodeAddress);

  for (uint32_t cu_idx = 0; cu_idx < 2; ++cu_idx) {
    ASSERT_NE(f.cu(cu_idx)->dispatch_wf(cu_idx, kCodeAddress, 104, 256), nullptr);
    f.cu(cu_idx)->schedule_work();
  }

  ASSERT_TRUE(f.engine->step());

  for (uint32_t cu_idx = 0; cu_idx < 2; ++cu_idx) {
    ASSERT_NE(f.cu(cu_idx)->wf(0), nullptr);
    EXPECT_EQ(f.cu(cu_idx)->wf(0)->pc,
              kCodeAddress + amdgpu::ComputeUnitCore::kFunctionalQuantum * sizeof(uint32_t));
  }
}

TEST(FunctionalSchedulingTest, UncontendedComputeUnitKeepsFullFunctionalQuantum) {
  constexpr uint64_t kCodeAddress = 0x1000;

  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 1));
  std::vector<uint32_t> code(amdgpu::ComputeUnitCore::kFunctionalQuantum + 1, SOPP_S_NOP);
  code.push_back(SOPP_S_ENDPGM);
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(code.data()),
                      code.size() * sizeof(uint32_t), kCodeAddress);

  ASSERT_NE(f.cu()->dispatch_wf(0, kCodeAddress, 104, 256), nullptr);
  f.cu()->schedule_work();

  ASSERT_TRUE(f.engine->step());
  ASSERT_NE(f.cu()->wf(0), nullptr);
  EXPECT_EQ(f.cu()->wf(0)->pc,
            kCodeAddress + amdgpu::ComputeUnitCore::kFunctionalQuantum * sizeof(uint32_t));
}

struct WavefrontSlotTestParam {
  std::string arch;
  uint32_t wave_size;
};

class WavefrontSlotTest : public ::testing::TestWithParam<WavefrontSlotTestParam> {};

TEST_P(WavefrontSlotTest, WavefrontSlotsMaterializeOnDispatchAndRemainReusable) {
  const auto &[arch, wave_size] = GetParam();
  constexpr uint32_t kSlots = 4;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, kSlots));
  auto *cu = f.cu();
  const rocjitsu::amdgpu::ComputeUnitCore &idle_cu = *cu;
  EXPECT_EQ(cu->num_wfs(), 0u);
  EXPECT_FALSE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
  EXPECT_TRUE(cu->can_accept_workgroup(kSlots, 0));
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    EXPECT_EQ(idle_cu.wf(slot), nullptr);
  }

  // Checkpoint restoration can first populate a nonzero slot, leaving holes.
  auto *last = cu->dispatch_wf_at(kSlots - 1, 7, 0x1040, 104, 256, wave_size);
  ASSERT_NE(last, nullptr);
  EXPECT_EQ(last->wf_id(), kSlots - 1);
  EXPECT_EQ(last->wf_size(), wave_size);
  EXPECT_EQ(cu->num_wfs(), 1u);
  for (uint32_t slot = 0; slot < kSlots - 1; ++slot) {
    EXPECT_EQ(cu->wf(slot), nullptr);
  }
  EXPECT_EQ(cu->dispatch_wf_at(kSlots - 1, 8, 0x1080, 104, 256, wave_size), nullptr);
  EXPECT_EQ(cu->dispatch_wf_at(kSlots, 8, 0x1080, 104, 256, wave_size), nullptr);

  cu->free_wavefront_resources(*last);
  EXPECT_TRUE(last->is_halted());
  EXPECT_EQ(cu->wf(kSlots - 1), last);
  EXPECT_FALSE(cu->has_active_wfs());
  auto *reused = cu->dispatch_wf_at(kSlots - 1, 9, 0x1080, 104, 256, wave_size);
  ASSERT_EQ(reused, last);
  EXPECT_EQ(reused->wg_id(), 9u);
  EXPECT_EQ(reused->pc, 0x1080u);
  EXPECT_EQ(reused->wf_size(), wave_size);

  auto *first = cu->dispatch_wf(10, 0x10c0, 104, 256, wave_size);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->wf_id(), 0u);
  EXPECT_EQ(first->wf_size(), wave_size);
  EXPECT_EQ(cu->wf(1), nullptr);
  EXPECT_EQ(cu->wf(2), nullptr);

  // A rejected first dispatch retains an idle object for the next attempt.
  EXPECT_EQ(cu->dispatch_wf_at(1, 11, 0x1100, 104, 256, /*wave_size=*/1), nullptr);
  auto *rejected = cu->wf(1);
  ASSERT_NE(rejected, nullptr);
  EXPECT_TRUE(rejected->is_halted());
  EXPECT_EQ(cu->num_wfs(), 2u);
  EXPECT_EQ(cu->dispatch_wf_at(1, 11, 0x1100, 104, 256, wave_size), rejected);
  EXPECT_EQ(rejected->wf_size(), wave_size);
}

TEST_P(WavefrontSlotTest, SparseSlotsExecuteAcrossRetirementWaitPauseAndReuse) {
  const auto &[arch, wave_size] = GetParam();
  constexpr uint32_t kSlots = 4;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, kSlots));
  auto *cu = f.cu();
  constexpr uint64_t kCode = 0x1000;
  util::FailureOr<uint32_t> maybe_s_endpgm_3 = build_s_endpgm(cu->arch());
  ASSERT_TRUE(maybe_s_endpgm_3.succeeded());
  util::FailureOr<uint32_t> maybe_s_mov_b32_4 =
      build_s_mov_b32(0, scalar_positive_inline_u32(2), cu->arch());
  ASSERT_TRUE(maybe_s_mov_b32_4.succeeded());
  util::FailureOr<uint32_t> maybe_s_mov_b32_5 =
      build_s_mov_b32(0, scalar_positive_inline_u32(1), cu->arch());
  ASSERT_TRUE(maybe_s_mov_b32_5.succeeded());
  const std::array code = {
      maybe_s_mov_b32_5.value(),
      maybe_s_mov_b32_4.value(),
      maybe_s_endpgm_3.value(),
  };
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(code.data()), sizeof(code), kCode);

  auto *high = cu->dispatch_wf_at(kSlots - 1, 7, kCode, 104, 256, wave_size);
  auto *low = cu->dispatch_wf_at(0, 8, kCode, 104, 256, wave_size);
  ASSERT_NE(high, nullptr);
  ASSERT_NE(low, nullptr);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(high->pc, kCode + 4);
  EXPECT_EQ(low->pc, kCode + 4);

  // An active debugger stop must stay in the execution range. Retiring a
  // higher slot must still leave the lower, paused slot available on resume.
  low->set_debug_halted(true);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(low->pc, kCode + 4);
  static_cast<void>(cu->step());
  EXPECT_TRUE(high->is_halted());
  EXPECT_FALSE(low->is_halted());
  low->set_debug_halted(false);
  low->set_state(amdgpu::WfState::WAITCNT);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(low->pc, kCode + 8);
  EXPECT_EQ(low->debug_read_sgpr(0), 2u);
  static_cast<void>(cu->step());
  EXPECT_FALSE(cu->has_active_wfs());

  // Both retained slot objects and an untouched hole must become executable
  // after the CU has drained, including sparse placement above the old range.
  high = cu->dispatch_wf_at(kSlots - 1, 9, kCode, 104, 256, wave_size);
  auto *middle = cu->dispatch_wf_at(1, 10, kCode, 104, 256, wave_size);
  ASSERT_NE(high, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(high->debug_read_sgpr(0), 1u);
  EXPECT_EQ(middle->debug_read_sgpr(0), 1u);
}

TEST_P(WavefrontSlotTest, LowerBarrierWaiterResumesAfterSparseHigherSlotRetires) {
  const auto &[arch, wave_size] = GetParam();
  constexpr uint32_t kSlots = 4;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, kSlots));
  auto *cu = f.cu();
  constexpr uint64_t kCode = 0x1000;
  util::FailureOr<uint32_t> maybe_s_endpgm_1 = build_s_endpgm(cu->arch());
  ASSERT_TRUE(maybe_s_endpgm_1.succeeded());
  util::FailureOr<uint32_t> maybe_s_mov_b32_2 =
      build_s_mov_b32(0, scalar_positive_inline_u32(7), cu->arch());
  ASSERT_TRUE(maybe_s_mov_b32_2.succeeded());
  const std::array code = {
      maybe_s_mov_b32_2.value(),
      maybe_s_endpgm_1.value(),
  };
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(code.data()), sizeof(code), kCode);
  auto *low = cu->dispatch_wf_at(0, 7, kCode, 104, 256, wave_size);
  auto *high = cu->dispatch_wf_at(kSlots - 1, 7, kCode + 4, 104, 256, wave_size);
  ASSERT_NE(low, nullptr);
  ASSERT_NE(high, nullptr);
  low->set_state(amdgpu::WfState::BARRIER);
  ASSERT_TRUE(cu->step());
  EXPECT_TRUE(high->is_halted());
  EXPECT_EQ(low->state(), amdgpu::WfState::BARRIER);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(low->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(low->debug_read_sgpr(0), 7u);
  static_cast<void>(cu->step());
  EXPECT_FALSE(cu->has_active_wfs());
}

TEST_P(WavefrontSlotTest, BarrierResolvedCallbackGetsTheWavesSBarrierReleases) {
  const auto &[arch, wave_size] = GetParam();
  constexpr uint32_t kSlots = 4;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, kSlots));
  auto *cu = f.cu();
  constexpr uint64_t kCode = 0x1000;
  util::FailureOr<uint32_t> s_endpgm = build_s_endpgm(cu->arch());
  ASSERT_TRUE(s_endpgm.succeeded());
  const std::array code = {s_endpgm.value()};
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(code.data()), sizeof(code), kCode);
  auto *first = cu->dispatch_wf_at(0, 7, kCode, 104, 256, wave_size);
  auto *second = cu->dispatch_wf_at(1, 7, kCode, 104, 256, wave_size);
  auto *other = cu->dispatch_wf_at(2, 8, kCode, 104, 256, wave_size);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(other, nullptr);
  std::vector<std::vector<amdgpu::Wavefront *>> released;
  cu->set_on_barrier_resolved([&](std::span<amdgpu::Wavefront *> waves) {
    for (const amdgpu::Wavefront *wave : waves) {
      EXPECT_EQ(wave->state(), amdgpu::WfState::RUNNING);
    }
    released.emplace_back(waves.begin(), waves.end());
  });
  // Both waves of workgroup 7 wait in a single-instruction s_barrier; the
  // next step releases them together. Workgroup 8 never waits.
  first->set_state(amdgpu::WfState::BARRIER);
  second->set_state(amdgpu::WfState::BARRIER);
  static_cast<void>(cu->step());
  EXPECT_EQ(released, (std::vector<std::vector<amdgpu::Wavefront *>>{{first, second}}));
  while (cu->step()) {
  }
  EXPECT_EQ(released.size(), 1u);
}

INSTANTIATE_TEST_SUITE_P(Cdna, WavefrontSlotTest,
                         ::testing::Values(WavefrontSlotTestParam{"cdna3", 64},
                                           WavefrontSlotTestParam{"cdna4", 64},
                                           WavefrontSlotTestParam{"cdna5", 32}),
                         [](const auto &info) { return info.param.arch; });

TEST(WavefrontSchedulerTest, UnmaterializedSlotsAreIdle) {
  std::vector<std::unique_ptr<amdgpu::Wavefront>> slots(4);
  amdgpu::OldestFirstScheduler scheduler;
  EXPECT_EQ(scheduler.schedule(slots), nullptr);
}

TEST(TrapRegisterPcTest, SetpcPrecheckReadsDecodedTtmpPair) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("cdna4_setpc_ttmp_mem");
  amdgpu::L2Cache l2("cdna4_setpc_ttmp_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 2;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("cdna4_setpc_ttmp_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  test::HaltSnapshotPlugin *snapshot = nullptr;
  cu->set_plugin_group(test::make_halt_snapshot_group(&snapshot));
  ASSERT_NE(snapshot, nullptr);

  constexpr uint64_t kStartPc = 0x1000;
  constexpr uint64_t kTargetPc = kStartPc + 2 * sizeof(uint32_t);
  constexpr uint32_t kTtmp0Selector = 108;
  util::FailureOr<uint32_t> maybe_s_endpgm_3 = build_s_endpgm(rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_endpgm_3.succeeded());
  util::FailureOr<uint32_t> maybe_s_endpgm_4 = build_s_endpgm(rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_endpgm_4.succeeded());
  util::FailureOr<uint32_t> maybe_s_setpc_b64 =
      build_s_setpc_b64(kTtmp0Selector, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_setpc_b64.succeeded());
  util::FailureOr<uint32_t> maybe_s_mov_b32 =
      build_s_mov_b32(/*sdst=*/0, scalar_positive_inline_u32(1), rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_mov_b32.succeeded());
  const std::array<uint32_t, 4> code = {
      maybe_s_setpc_b64.value(),
      maybe_s_endpgm_3.value(),
      maybe_s_mov_b32.value(),
      maybe_s_endpgm_4.value(),
  };
  mem.load_image(reinterpret_cast<const uint8_t *>(code.data()), sizeof(code), kStartPc);

  auto *wavefront = cu->dispatch_wf(/*wg_id=*/0, kStartPc, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wavefront, nullptr);
  wavefront->set_in_trap_handler(true);
  wavefront->set_ttmp(/*TTMP0=*/0, static_cast<uint32_t>(kTargetPc));
  wavefront->set_ttmp(/*TTMP1=*/1, static_cast<uint32_t>(kTargetPc >> 32));

  for (uint32_t step = 0; step < code.size() && cu->has_active_wfs(); ++step) {
    static_cast<void>(cu->step());
  }

  ASSERT_FALSE(cu->has_active_wfs());
  ASSERT_EQ(snapshot->snapshots().size(), 1u);
  EXPECT_EQ(snapshot->snapshots()[0].sgpr(0), 1u);
}

TEST(CommandProcessorTest, DispatchToQuiescedDebugHaltedCuReactivatesEventLoop) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 2, 2));
  test::AqlQueue queue(f.mem(), f.cp());

  const uint32_t warmup[] = {SOPP_S_ENDPGM};
  uint64_t warmup_ko = f.write_kernel(0x1000, warmup, sizeof(warmup));
  queue.dispatch(warmup_ko, 64);
  for (uint32_t i = 0; i < 100 && f.cp()->dispatched_count() != 1; ++i) {
    ASSERT_TRUE(f.engine->step());
  }
  ASSERT_EQ(f.cp()->dispatched_count(), 1u);

  constexpr uint64_t kTrapPc = 0x8000;
  constexpr uint64_t kTrapHandlerPc = 0x9000;
  f.mem()->write32(kTrapPc, SOPP_S_TRAP_1);
  const uint32_t trap_handler[] = {
      0x806C846Cu,              // s_add_u32 ttmp0, ttmp0, 4
      0x826D806Du,              // s_addc_u32 ttmp1, ttmp1, 0
      0xBEF800FFu, 0x00002000u, // s_mov_b32 ttmp12, STATUS.HALT
      0xBF900001u,              // s_sendmsg sendmsg(MSG_INTERRUPT)
      0xB978F802u,              // s_setreg_b32 hwreg(HW_REG_STATUS), ttmp12
      0xBE801F6Cu,              // s_rfe_b64 ttmp[0:1]
  };
  for (uint32_t i = 0; i < std::size(trap_handler); ++i) {
    f.mem()->write32(kTrapHandlerPc + i * 4, trap_handler[i]);
  }
  f.cu(0)->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
    return amdgpu::ComputeUnitCore::TrapHandlerConfig{kTrapHandlerPc, 0, true};
  });
  f.cu(0)->set_sendmsg_handler([](amdgpu::Wavefront &, uint32_t message) { return message == 1; });
  auto *stopped = f.cu(0)->dispatch_wf(0, kTrapPc, 104, 256);
  ASSERT_NE(stopped, nullptr);
  f.cu(0)->schedule_work();
  for (uint32_t i = 0; i < 100 && !stopped->debug_halted(); ++i) {
    ASSERT_TRUE(f.engine->step());
  }
  ASSERT_TRUE(stopped->debug_halted());
  ASSERT_TRUE(f.cu(0)->is_idle());

  std::vector<uint32_t> long_running(amdgpu::ComputeUnitCore::kFunctionalQuantum + 1, SOPP_S_NOP);
  long_running.push_back(SOPP_S_ENDPGM);
  uint64_t long_ko =
      f.write_kernel(0x10000, long_running.data(), long_running.size() * sizeof(uint32_t));
  uint64_t followup_ko = f.write_kernel(0x20000, warmup, sizeof(warmup));

  hsa_kernel_dispatch_packet_t first{};
  first.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  first.setup = 1;
  first.workgroup_size_x = 64;
  first.workgroup_size_y = 1;
  first.workgroup_size_z = 1;
  first.grid_size_x = 64;
  first.grid_size_y = 1;
  first.grid_size_z = 1;
  first.kernel_object = long_ko;
  queue.submit(first);

  hsa_kernel_dispatch_packet_t followup = first;
  followup.header |= 1 << HSA_PACKET_HEADER_BARRIER;
  followup.kernel_object = followup_ko;
  queue.submit(followup);

  amdgpu::Wavefront *followup_wf = nullptr;
  for (uint32_t i = 0; i < 100 && f.engine->step(); ++i) {
    for (uint32_t slot = 0; slot < f.cu(0)->num_wf_slots(); ++slot) {
      auto *wf = f.cu(0)->wf(slot);
      if (wf && wf != stopped && wf->dispatch_id() == 3) {
        followup_wf = wf;
        break;
      }
    }
    if (followup_wf && followup_wf->is_halted()) {
      break;
    }
  }

  ASSERT_NE(followup_wf, nullptr);
  EXPECT_TRUE(followup_wf->is_halted());
  EXPECT_TRUE(stopped->debug_halted());
  EXPECT_EQ(f.cp()->dispatched_count(), 3u);
}

TEST(CommandProcessorAqlTest, BlockingBarriersRetireBeforeUnsupportedSuccessorFaultsQueue) {
  struct BarrierCase {
    uint16_t packet_type;
    uint16_t format;
  };
  constexpr std::array barrier_cases{
      BarrierCase{HSA_PACKET_TYPE_BARRIER_AND, 0},
      BarrierCase{HSA_PACKET_TYPE_BARRIER_OR, 0},
      BarrierCase{HSA_PACKET_TYPE_VENDOR_SPECIFIC, amdgpu::kHsaAmdPacketTypeBarrierValue},
  };

  for (const auto [packet_type, format] : barrier_cases) {
    SCOPED_TRACE(packet_type);
    SCOPED_TRACE(format);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 8));
    util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(maybe_endpgm.succeeded());
    const uint32_t code[] = {maybe_endpgm.value()};
    const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
    constexpr uint64_t kPriorCompletionSignal = 0x7000;
    constexpr uint64_t kBarrierCompletionSignal = 0x7100;
    init_completion_signal(f.mem(), kPriorCompletionSignal);
    init_completion_signal(f.mem(), kBarrierCompletionSignal);

    hsa_kernel_dispatch_packet_t barrier{};
    barrier.header = packet_type | (1 << HSA_PACKET_HEADER_BARRIER);
    barrier.setup = format;
    barrier.completion_signal.handle = kBarrierCompletionSignal;

    hsa_kernel_dispatch_packet_t unsupported{};
    unsupported.header = HSA_PACKET_TYPE_AGENT_DISPATCH;

    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(make_dispatch_packet(kernel, kPriorCompletionSignal));
    queue.submit(barrier);
    queue.submit(unsupported);

    for (uint32_t i = 0; i < 100 && !f.cp()->queue_faulted_for_test(1, 0); ++i) {
      (void)f.engine->step();
    }

    EXPECT_EQ(completion_signal_value(f.mem(), kPriorCompletionSignal), 0);
    EXPECT_EQ(completion_signal_value(f.mem(), kBarrierCompletionSignal), 0)
        << "the following unsupported packet faulted the queue before the barrier retired";
    EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 2u);
    EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  }
}

TEST(CommandProcessorAqlTest, UnsupportedSuccessorDoesNotStrandResidentDispatch) {
  // Without a blocking barrier, the CP fetches the unsupported packet and faults
  // the queue before the resident wave runs. That fetch fault cancels no work, so
  // the kernel must still retire and publish its completion.
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1));
  auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
  auto *observed = lifecycle.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(lifecycle)));
  f.soc_ptr->set_plugin_group(group);
  util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_endpgm.succeeded());
  const uint32_t code[] = {maybe_endpgm.value()};
  const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint64_t kCompletionSignal = 0x7000;
  init_completion_signal(f.mem(), kCompletionSignal);

  hsa_kernel_dispatch_packet_t unsupported{};
  unsupported.header = HSA_PACKET_TYPE_AGENT_DISPATCH;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(make_dispatch_packet(kernel, kCompletionSignal));
  ASSERT_TRUE(f.engine->step());
  ASSERT_TRUE(f.cu()->has_active_wfs());
  ASSERT_EQ(observed->halts, 0u);
  queue.submit(unsupported);
  f.engine->run();

  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(observed->halts, 1u);
  EXPECT_EQ(observed->cancellations, 0u);
  EXPECT_EQ(observed->completed_workgroups, 1u);
  EXPECT_EQ(observed->completed_dispatches, 1u);
  EXPECT_EQ(completion_signal_value(f.mem(), kCompletionSignal), 0)
      << "a queue fault that cancelled no work suppressed the dispatch's completion";
}

TEST(CommandProcessorAqlTest, Pm4IbRetiresBeforeUnsupportedSuccessorFaultsQueue) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 8));
  util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(maybe_endpgm.succeeded());
  const uint32_t code[] = {maybe_endpgm.value()};
  const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint64_t kPriorCompletionSignal = 0x7000;
  constexpr uint64_t kPm4CompletionSignal = 0x7100;
  init_completion_signal(f.mem(), kPriorCompletionSignal);
  init_completion_signal(f.mem(), kPm4CompletionSignal);

  f.mem()->write32(0x9000, 0x80000000);
  auto pm4_ib = test::make_pm4_ib_packet(0x9000, 1, kPm4CompletionSignal);
  pm4_ib.header |= 1 << HSA_PACKET_HEADER_BARRIER;

  hsa_kernel_dispatch_packet_t unsupported{};
  unsupported.header = HSA_PACKET_TYPE_AGENT_DISPATCH;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(make_dispatch_packet(kernel, kPriorCompletionSignal));
  queue.submit(pm4_ib);
  queue.submit(unsupported);

  (void)f.engine->step();
  EXPECT_FALSE(f.cp()->queue_faulted_for_test(1, 0));
  for (uint32_t i = 0; i < 100 && !f.cp()->queue_faulted_for_test(1, 0); ++i) {
    (void)f.engine->step();
  }
  EXPECT_EQ(completion_signal_value(f.mem(), kPriorCompletionSignal), 0);
  EXPECT_EQ(completion_signal_value(f.mem(), kPm4CompletionSignal), 0);
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 2u);
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
}

TEST(CommandProcessorAqlTest, CuIdleExecutesPm4IbBeforeCompletionAndSuccessor) {
  for (const auto *arch : {"cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    for (bool blocked : {false, true}) {
      SCOPED_TRACE(blocked);
      // Retry backoff can exceed the default tick limit while the gate is closed.
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 8, 64, 104, 256, 1, /*max_ticks=*/0));
      const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
      const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
      constexpr uint64_t kKernelSignal = 0x7000;
      constexpr uint64_t kPm4Signal = 0x7100;
      constexpr uint64_t kSuccessorSignal = 0x7200;
      constexpr uint32_t kCounter = 0xb000;
      constexpr uint32_t kGate = 0xb008;
      constexpr uint32_t kValue = 0xb010;
      constexpr uint32_t kObserved = 0xb018;
      init_completion_signal(f.mem(), kKernelSignal);
      init_completion_signal(f.mem(), kPm4Signal);
      init_completion_signal(f.mem(), kSuccessorSignal);
      f.mem()->write32(kGate, blocked ? 0 : 1);
      // The atomic catches replay when the wait needs another CP turn.
      const uint32_t commands[] = {
          0xc0071e00, 15,         kCounter,      0,     1,  0, 0,          0,
          0,          0xc0053c00, (1u << 4) | 3, kGate, 0,  1, UINT32_MAX, 4,
          0xc0033700, 5u << 8,    kValue,        0,     99,
      };
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(commands), sizeof(commands), 0x9000);
      // COPY_DATA makes the successor observe the preceding buffer's write.
      const uint32_t successor[] = {0xc0044000, (5u << 8) | 1, kValue, 0, kObserved, 0};
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(successor), sizeof(successor), 0xa000);
      auto pm4 = test::make_pm4_ib_packet(0x9000, std::size(commands), kPm4Signal);
      pm4.header |= 1 << HSA_PACKET_HEADER_BARRIER;
      test::AqlQueue queue(f.mem(), f.cp());
      queue.submit(make_dispatch_packet(kernel, kKernelSignal));
      queue.submit(pm4);
      queue.submit(test::make_pm4_ib_packet(0xa000, std::size(successor), kSuccessorSignal));
      (void)f.engine->step();
      ASSERT_EQ(f.cu()->num_wfs(), 1u);
      ASSERT_EQ(completion_signal_value(f.mem(), kPm4Signal), 1);
      for (unsigned i = 0; i < 100 && completion_signal_value(f.mem(), kKernelSignal); ++i) {
        (void)f.engine->step();
      }
      ASSERT_EQ(completion_signal_value(f.mem(), kKernelSignal), 0);
      for (unsigned i = 0; i < 20; ++i) {
        (void)f.engine->step();
      }
      EXPECT_EQ(f.mem()->read32(kCounter), 1u);
      if (blocked) {
        EXPECT_EQ(f.mem()->read32(kValue), 0u);
        EXPECT_EQ(f.mem()->read32(kObserved), 0u);
        EXPECT_EQ(completion_signal_value(f.mem(), kPm4Signal), 1);
        EXPECT_EQ(completion_signal_value(f.mem(), kSuccessorSignal), 1);
        f.mem()->write32(kGate, 1);
      }
      for (unsigned i = 0; i < 100 && completion_signal_value(f.mem(), kSuccessorSignal); ++i) {
        (void)f.engine->step();
      }
      EXPECT_EQ(f.mem()->read32(kCounter), 1u);
      EXPECT_EQ(f.mem()->read32(kValue), 99u);
      EXPECT_EQ(f.mem()->read32(kObserved), 99u);
      EXPECT_EQ(completion_signal_value(f.mem(), kPm4Signal), 0);
      EXPECT_EQ(completion_signal_value(f.mem(), kSuccessorSignal), 0);
      EXPECT_FALSE(f.cp()->queue_faulted_for_test(1, 0));
    }
  }
}

TEST(CommandProcessorAqlTest, CuIdleDoesNotExecutePm4AfterPeerGridFault) {
  for (const auto *arch : {"cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    for (bool blocked_before_fault : {false, true}) {
      SCOPED_TRACE(blocked_before_fault);
      VmFixture owner;
      ASSERT_NO_FATAL_FAILURE(owner.initialize(arch));
      VmFixture peer;
      ASSERT_NO_FATAL_FAILURE(peer.initialize(arch));
      const std::vector<amdgpu::CommandProcessor *> peers{owner.cp(), peer.cp()};
      owner.cp()->set_xcd_topology(0, peers);
      peer.cp()->set_xcd_topology(1, peers);
      amdgpu::ComputeQueueConfig queue{};
      queue.queue_id = 1;
      queue.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
      queue.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
      queue.read_ptr_va = test::AqlQueue::DEFAULT_READ_PTR_ADDR;
      queue.write_ptr_va = test::AqlQueue::DEFAULT_WRITE_PTR_ADDR;
      queue.doorbell_mode = amdgpu::QueueDoorbellMode::Explicit;
      const uint64_t owner_registration = owner.cp()->register_queue(std::move(queue));
      ASSERT_NE(owner_registration, 0u);
      test::AqlQueue peer_queue(peer.mem(), peer.cp());
      constexpr uint64_t kSignal = 0x7100;
      constexpr uint32_t kOutput = 0xb000;
      constexpr uint32_t kCounter = 0xb008, kGate = 0xb010;
      owner.mem()->write32(kGate, blocked_before_fault ? 0 : 1);
      init_completion_signal(owner.mem(), kSignal);
      const uint32_t words[] = {
          0xc0053c00, (1u << 4) | 3,
          kGate,      0,
          1,          UINT32_MAX,
          4, // WAIT_REG_MEM
          0xc0033700, 5u << 8,
          kOutput,    0,
          99, // WRITE_DATA
          0xc0071e00, 15,
          kCounter,   0,
          1,          0,
          0,          0,
          0, // ATOMIC_MEM add
      };
      owner.mem()->load_image(reinterpret_cast<const uint8_t *>(words), sizeof(words), 0x9000);
      peer.mem()->write32(0x9000, 0xc000ff00); // Unsupported opcode faults the peer.
      peer.mem()->write32(0x9004, 0);
      auto grid = std::make_shared<amdgpu::GridCompletion>();
      grid->grid_wgs = 2;
      amdgpu::DispatchEntry entry{};
      entry.dispatch_id = 99;
      entry.queue_id = 1;
      entry.kind = amdgpu::DispatchPacketKind::NonKernel;
      entry.total_wgs = entry.dispatched_wgs = 1;
      entry.grid_completion = grid;
      entry.blocks_following = true;
      entry.aql_pm4_ib_address = 0x9000;
      entry.aql_pm4_ib_dwords = std::size(words);
      entry.completion_signal = kSignal;
      entry.address_space = owner.cp()->queue_address_space_for_test(1, 0);
      owner.cp()->accept_fanout_shard(entry);
      entry.aql_pm4_ib_dwords = 2;
      entry.completion_signal = 0;
      entry.address_space = peer.cp()->queue_address_space_for_test(1, 0);
      peer.cp()->accept_fanout_shard(entry);
      owner.cp()->drain_fanout_inbox_for_test();
      peer.cp()->drain_fanout_inbox_for_test();

      if (blocked_before_fault) {
        (void)owner.cu()->execute_quantum();
        EXPECT_EQ(owner.mem()->read32(kOutput), 0u);
        EXPECT_EQ(owner.mem()->read32(kCounter), 0u);
        EXPECT_EQ(owner.cp()->prepare_unregister_queue_registration(owner_registration),
                  amdgpu::QueuePrepareCloseStatus::Busy);
      }

      // Drive the idle callbacks directly so the owner's queued fault notification
      // cannot run before its CU-idle path observes the shared grid-fault latch.
      (void)peer.cu()->execute_quantum();
      ASSERT_TRUE(grid->faulted());
      ASSERT_TRUE(peer.cp()->queue_faulted_for_test(1, 0));
      ASSERT_FALSE(owner.cp()->queue_faulted_for_test(1, 0));
      owner.mem()->write32(kGate, 1);
      (void)owner.cu()->execute_quantum();
      EXPECT_EQ(owner.mem()->read32(kOutput), 0u);
      EXPECT_EQ(owner.mem()->read32(kCounter), 0u);
      EXPECT_EQ(completion_signal_value(owner.mem(), kSignal), 1);
      EXPECT_TRUE(owner.cp()->has_dispatch_for_test(1, 0, 99));
      owner.cp()->drain_fanout_inbox_for_test();
      EXPECT_TRUE(owner.cp()->queue_faulted_for_test(1, 0));
      EXPECT_FALSE(owner.cp()->has_dispatch_for_test(1, 0, 99));
      EXPECT_EQ(owner.cp()->prepare_unregister_queue_registration(owner_registration),
                amdgpu::QueuePrepareCloseStatus::Ready)
          << "the canceled vendor stream must not pin a drained queue";
    }
  }
}

TEST(CommandProcessorGwsPlacementTest, RetirementAdmitsPendingProducer) {
  using namespace rocjitsu::amdhsa;
  for (const uint32_t threads : {1u, 2u}) {
    SCOPED_TRACE(threads);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 3, 64, 104, 256, 1, 100000));
    f.cp()->set_dispatch_threads(threads);
    const auto p = cdna3::build_ds(
        test::gws_opcode(rocjitsu::IsaFamily::Cdna3, test::GwsOp::kSemaP), {.gds = 1});
    const auto v = cdna3::build_ds(
        test::gws_opcode(rocjitsu::IsaFamily::Cdna3, test::GwsOp::kSemaV), {.gds = 1});
    // WG0 retires; WG1/2 wait; WG3 must enter the freed slot and signal both.
    const uint32_t code[] = {
        cdna3::build_sopc(cdna3::kSCmpEqU32Sopc, {.ssrc0 = 2, .ssrc1 = 128})[0],
        cdna3::build_sopp(cdna3::kSCbranchScc1Sopp, {.simm16 = 9})[0],
        cdna3::build_sopc(cdna3::kSCmpEqU32Sopc, {.ssrc0 = 2, .ssrc1 = 131})[0],
        cdna3::build_sopp(cdna3::kSCbranchScc1Sopp, {.simm16 = 3})[0],
        p[0],
        p[1],
        cdna3::build_sopp(cdna3::kSEndpgmSopp)[0],
        v[0],
        v[1],
        v[0],
        v[1],
        cdna3::build_sopp(cdna3::kSEndpgmSopp)[0]};
    const auto ko = f.write_kernel(0x1000, code, sizeof(code), 104, 256, 2, 0, false, 0, 0, false);
    auto rs2 = f.mem()->read32(ko + offsetof(kernel_descriptor_t, compute_pgm_rsrc2));
    RJ_AMDHSA_BITS_SET(rs2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
    f.mem()->write32(ko + offsetof(kernel_descriptor_t, compute_pgm_rsrc2), rs2);
    init_completion_signal(f.mem(), 0x7000);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(make_dispatch_packet(ko, 0x7000, 256, 64));
    const auto exit = f.engine->run();
    EXPECT_EQ(exit.code, 0);
    EXPECT_FALSE(f.cu()->has_active_wfs());
    EXPECT_EQ(completion_signal_value(f.mem(), 0x7000), 0);
    EXPECT_EQ(f.cp()->dispatched_workgroups(), 4u);
  }
}

TEST(CommandProcessorGwsPlacementTest, UnsatisfiedGwsGridFailsWithoutCompletion) {
  for (const uint32_t dispatch_threads : {1u, 2u}) {
    SCOPED_TRACE(dispatch_threads == 1 ? "serial" : "pooled");
    // Two wave slots, three single-wave workgroups: the third cannot be placed
    // while the first two hold parked GWS waiters.
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize("cdna3", /*num_cus=*/1, /*num_wf_slots=*/2, /*lds_size_kb=*/64,
                     /*sgprs_per_wf=*/104, /*vgprs_per_wf=*/256, /*num_shader_engines=*/1,
                     /*max_ticks=*/2'000'000));
    f.cu()->set_gws_wait_limit(32);
    std::atomic<uint64_t> exception_status = 0;
    std::atomic<uint64_t> failure_pc = 0;
    f.cu()->set_queue_exception_handler([&](uint32_t, uint32_t, uint64_t status, bool,
                                            amdgpu::QueueExceptionDeliveryPolicy) {
      exception_status.store(status);
      for (uint32_t slot = 0; slot != 2; ++slot) {
        const amdgpu::Wavefront *wave = f.cu()->wf(slot);
        if (wave &&
            wave->instruction_execution_error() == amdgpu::InstructionExecutionError::GwsFailure) {
          failure_pc.store(wave->pc);
        }
      }
      return true;
    });
    if (dispatch_threads > 1) {
      f.cp()->set_dispatch_threads(dispatch_threads);
    }

    const std::array<uint32_t, 2> gws_p = cdna3::build_ds(
        test::gws_opcode(rocjitsu::IsaFamily::Cdna3, test::GwsOp::kSemaP), {.gds = 1});
    const uint32_t code[] = {gws_p[0], gws_p[1], cdna3::build_sopp(cdna3::kSEndpgmSopp)[0]};
    const uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104,
                                       /*vgprs=*/256, /*user_sgprs=*/2,
                                       /*group_segment_fixed_size=*/0, /*wgp_mode=*/false,
                                       /*enable_vgpr_workitem_id=*/0,
                                       /*extra_compute_pgm_rsrc1=*/0, /*wave32=*/false);

    constexpr uint64_t kSignal = 0x7000;
    init_completion_signal(f.mem(), kSignal);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(make_dispatch_packet(ko, kSignal, /*grid_size_x=*/192,
                                      /*workgroup_size_x=*/64));

    f.engine->run();
    EXPECT_FALSE(f.cu()->has_active_wfs());
    EXPECT_EQ(failure_pc.load(), 0x1040u);
    EXPECT_EQ(completion_signal_value(f.mem(), kSignal), 1);
    EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
    EXPECT_NE(f.engine->last_exit().code, 0);
    EXPECT_EQ(exception_status.load(), amdgpu::kAqlQueueWaveAbort);
  }
}

// A VMID 0 dispatch that uses private memory without a scratch allocation
// fails on an address no VM fault reporter covers. Cancelling the dispatch
// alone left its completion waiter with nothing to act on, so the queue now
// receives a wave abort, and no memory changes. A queue without an exception
// status address cannot be told, so the engine exits with an error instead of
// leaving the completion signal pending.
TEST(CommandProcessorAqlTest, PhysicalScratchWithoutBackingAbortsTheQueue) {
  for (const auto &[owner, load] : {std::pair{true, false}, std::pair{true, true},
                                    std::pair{false, false}, std::pair{false, true}}) {
    SCOPED_TRACE(testing::Message() << "owner=" << owner << " load=" << load);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 4));
    std::vector<uint64_t> exceptions;
    if (owner) {
      f.cu()->set_queue_exception_handler(
          [&](uint32_t, uint32_t, uint64_t status, bool, amdgpu::QueueExceptionDeliveryPolicy) {
            exceptions.push_back(status);
            return true;
          });
    }
    const auto scratch = cdna5::build_vscratch(load ? cdna5::kScratchLoadB32Vscratch
                                                    : cdna5::kScratchStoreB32Vscratch,
                                               {.saddr = 124, .vdst = 4, .vsrc = 8});
    const uint32_t code[] = {
        scratch[0], scratch[1], scratch[2],
        cdna5::build_sopp(load ? cdna5::kSWaitLoadcntSopp : cdna5::kSWaitStorecntSopp,
                          {.simm16 = 0})[0],
        cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]};
    // CDNA5 supports wave32 only.
    const uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 32, 2, 0, false, 0, 0,
                                       /*wave32=*/true);
    constexpr uint64_t kSignal = 0x7000;
    init_completion_signal(f.mem(), kSignal);
    f.mem()->write64(0, 0x1111111111111111ULL);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(make_dispatch_packet(ko, kSignal, 32, 32));
    testing::internal::CaptureStderr();
    f.engine->run();
    const std::string warnings = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(f.cu()->has_active_wfs());
    EXPECT_EQ(completion_signal_value(f.mem(), kSignal), 1);
    if (owner) {
      EXPECT_EQ(exceptions, std::vector<uint64_t>{amdgpu::kAqlQueueWaveAbort});
      EXPECT_EQ(f.engine->last_exit().code, 0);
    } else {
      EXPECT_NE(f.engine->last_exit().code, 0);
      EXPECT_EQ(f.engine->last_exit().message.find("Failed to deliver queue exception"), 0u)
          << f.engine->last_exit().message;
    }
    EXPECT_NE(warnings.find("private access without scratch backing"), std::string::npos)
        << warnings;
    // Code follows the 64-byte kernel descriptor.
    EXPECT_NE(warnings.find("pc=0x1040"), std::string::npos) << warnings;
    EXPECT_EQ(f.mem()->read64(0), 0x1111111111111111ULL);
  }
}

TEST(CommandProcessorAqlTest, InvalidPm4IbFaultsWithoutCompletionOrSuccessorExecution) {
  for (const auto *arch : {"cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    // An unknown opcode, a truncated WRITE_DATA, and a forbidden shader dispatch.
    for (const std::vector<uint32_t> &words : {
             std::vector<uint32_t>{0xc000ff00, 0},
             std::vector<uint32_t>{0xc0033700, 5u << 8},
             std::vector<uint32_t>{0xc0031500, 1, 1, 1, 1},
         }) {
      SCOPED_TRACE(words[0]);
      for (bool preceding_kernel : {false, true}) {
        SCOPED_TRACE(preceding_kernel);
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 8));
        constexpr uint64_t signal = 0x7100;
        init_completion_signal(f.mem(), signal);
        f.mem()->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4,
                            0x9000);
        // A later IB would write 99 if the fault incorrectly allowed it to execute.
        const uint32_t successor[] = {0xc0033700, 5u << 8, 0xb000, 0, 99};
        f.mem()->load_image(reinterpret_cast<const uint8_t *>(successor), sizeof(successor),
                            0xa000);
        test::AqlQueue queue(f.mem(), f.cp());
        auto invalid = test::make_pm4_ib_packet(0x9000, words.size(), signal);
        if (preceding_kernel) {
          const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
          const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
          queue.dispatch(kernel, 64);
          invalid.header |= 1 << HSA_PACKET_HEADER_BARRIER;
        }
        queue.submit(invalid);
        queue.submit(test::make_pm4_ib_packet(0xa000, 5));
        for (unsigned i = 0; i < 100 && !f.cp()->queue_faulted_for_test(1, 0); ++i) {
          (void)f.engine->step();
        }
        EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
        EXPECT_EQ(completion_signal_value(f.mem(), signal), 1);
        EXPECT_EQ(f.mem()->read32(0xb000), 0u);
      }
    }
  }
}

/// The kernel adds one per lane to kCounter.
class PreemptedKernelQueue {
public:
  static constexpr uint32_t kQueueId = 20;
  static constexpr uint32_t kProcessId = 17;
  static constexpr uint32_t kLanes = 256;
  static constexpr uint64_t kKernel = 0x1000;
  static constexpr uint64_t kCounter = 0x8000;
  static constexpr uint64_t kRing = 0xF0100000;
  static constexpr uint64_t kReadPointer = kRing + 4 * amdgpu::kAqlPacketBytes;
  static constexpr uint64_t kWritePointer = kReadPointer + 8;
  static constexpr uint64_t kKernelSignal = kRing + 512;
  static constexpr uint64_t kBarrierSignal = kKernelSignal + 64;
  static constexpr uint64_t kMailbox = kRing + 0x2000;

  class MailboxTranslator final : public amdgpu::AddressSpaceTranslator {
  public:
    amdgpu::VmTranslationResult translate(uint64_t address, size_t size,
                                          amdgpu::VmAccessKind kind) const override {
      if (blocked && address <= kMailbox && kMailbox < address + size) {
        ++attempts;
        return {.outcome = amdgpu::VmAccessOutcome::Unavailable, .translation = {}};
      }
      return identity_.translate(address, size, kind);
    }

    bool blocked = true;
    mutable uint32_t attempts = 0;

  private:
    amdgpu::IdentityAddressSpaceTranslator identity_;
  };

  VmFixture fixture;
  uint64_t registration = 0;
  std::shared_ptr<MailboxTranslator> translator;
  amdgpu::AddressSpaceHandle address_space;

  void submit_kernel(bool loop_after_add) {
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5"));
    if (translator) {
      address_space = fixture.soc_ptr->gpu_vm().register_address_space(
          kProcessId, translator,
          std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fixture.mem()));
      ASSERT_TRUE(address_space);
    }
    const auto add = cdna5::build_vglobal(cdna5::kGlobalAtomicAddU32Vglobal,
                                          {.saddr = 124, .vdst = 4, .vsrc = 3, .vaddr = 1});
    const uint32_t code[] = {
        cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 255, .vdst = 1})[0],
        uint32_t{kCounter},
        cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 2})[0],
        cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 129, .vdst = 3})[0],
        add[0],
        add[1],
        add[2],
        loop_after_add ? cdna5::build_sopp(cdna5::kSBranchSopp, {.simm16 = 0xffff})[0]
                       : cdna5::build_sopp(cdna5::kSEndpgmSopp)[0],
    };
    fixture.write_kernel(kKernel, code, sizeof(code));
    init_completion_signal(fixture.mem(), kKernelSignal);
    init_completion_signal(fixture.mem(), kBarrierSignal);
    fixture.mem()->write64(kReadPointer, 0);
    ASSERT_NO_FATAL_FAILURE(register_queue(/*faulted=*/false));
    const hsa_kernel_dispatch_packet_t packet =
        make_dispatch_packet(kKernel, kKernelSignal, kLanes, 32);
    fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), kRing);
    fixture.mem()->write64(kWritePointer, 1);
    fixture.cp()->notify_queue_doorbell(registration, 0);
  }

  void register_queue(bool faulted) {
    amdgpu::ComputeQueueConfig queue{};
    queue.address_space = address_space;
    queue.process_id = process_id();
    queue.queue_id = kQueueId;
    queue.ring_base_va = kRing;
    queue.ring_size = 4 * amdgpu::kAqlPacketBytes;
    queue.read_ptr_va = kReadPointer;
    queue.write_ptr_va = kWritePointer;
    queue.doorbell_mode = amdgpu::QueueDoorbellMode::Explicit;
    queue.initially_faulted = faulted;
    registration = fixture.cp()->register_queue(std::move(queue));
    ASSERT_NE(registration, 0u);
  }

  uint32_t process_id() const { return address_space ? kProcessId : 0; }

  void submit_barrier(bool wait_for_kernel, uint64_t completion_signal = kBarrierSignal) {
    hsa_barrier_and_packet_t barrier{};
    barrier.header =
        HSA_PACKET_TYPE_BARRIER_AND | (wait_for_kernel ? 1 << HSA_PACKET_HEADER_BARRIER : 0);
    barrier.completion_signal.handle = completion_signal;
    fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&barrier), sizeof(barrier),
                              kRing + amdgpu::kAqlPacketBytes);
    fixture.mem()->write64(kWritePointer, 2);
    fixture.cp()->notify_queue_doorbell(registration, 1);
  }

  void place_kernel_waves() {
    ASSERT_TRUE(fixture.engine->step());
    ASSERT_EQ(fixture.cu()->num_wfs(), kLanes / 32);
    for (uint32_t slot = 0; slot < fixture.cu()->num_wf_slots(); ++slot) {
      if (const amdgpu::Wavefront *wave = fixture.cu()->wf(slot); wave && !wave->is_halted()) {
        ASSERT_EQ(wave->pc, kKernel + sizeof(amdhsa::kernel_descriptor_t));
      }
    }
  }

  bool preempt_and_restore() {
    amdgpu::QueuePreemptionState preemption;
    EXPECT_EQ(fixture.cp()->prepare_close_queue_registration(
                  registration, amdgpu::QueueCloseMode::Preempt, &preemption),
              amdgpu::QueuePrepareCloseStatus::Ready);
    EXPECT_FALSE(fixture.cu()->has_active_wfs());
    register_queue(preemption.terminal);
    return preemption.terminal;
  }

  bool preempt_restore_and_submit_barrier() {
    const bool terminal = preempt_and_restore();
    submit_barrier(/*wait_for_kernel=*/true);
    fixture.engine->run();
    return terminal;
  }
};

TEST(CommandProcessorAqlTest, KernelPreemptedBeforeAnyWaveExecutesRunsOnceAfterRestore) {
  PreemptedKernelQueue queue;
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
  VmFixture &fixture = queue.fixture;
  ASSERT_NO_FATAL_FAILURE(queue.place_kernel_waves());

  EXPECT_FALSE(queue.preempt_restore_and_submit_barrier());
  EXPECT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 2u);
  EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), PreemptedKernelQueue::kLanes);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kKernelSignal), 0);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal), 0);
}

TEST(CommandProcessorAqlTest, KernelPreemptedAfterAWaveWroteMemoryIsNotRerunAfterRestore) {
  PreemptedKernelQueue queue;
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/true));
  VmFixture &fixture = queue.fixture;
  for (unsigned step = 0; step < 1000 && fixture.mem()->read32(PreemptedKernelQueue::kCounter) == 0;
       ++step) {
    ASSERT_TRUE(fixture.engine->step());
  }
  const uint32_t written = fixture.mem()->read32(PreemptedKernelQueue::kCounter);
  ASSERT_NE(written, 0u);

  EXPECT_TRUE(queue.preempt_restore_and_submit_barrier());
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
  EXPECT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 0u);
  EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), written);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kKernelSignal), 1);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal), 1);
}

TEST(CommandProcessorAqlTest, PacketCompletedBehindAnUnstartedKernelIsNotRerunAfterRestore) {
  for (const bool signal_reused : {false, true}) {
    SCOPED_TRACE(signal_reused);
    PreemptedKernelQueue queue;
    ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
    VmFixture &fixture = queue.fixture;
    queue.submit_barrier(/*wait_for_kernel=*/false);
    ASSERT_NO_FATAL_FAILURE(queue.place_kernel_waves());
    ASSERT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal), 0);
    ASSERT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 0u);
    if (signal_reused) {
      init_completion_signal(fixture.mem(), PreemptedKernelQueue::kBarrierSignal);
    }

    EXPECT_TRUE(queue.preempt_and_restore());
    fixture.cp()->notify_queue_doorbell(queue.registration, 1);
    fixture.engine->run();
    EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
    EXPECT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 0u);
    EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), 0u);
    EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal),
              signal_reused ? 1 : 0);
  }
}

TEST(CommandProcessorAqlTest, PacketWithoutASignalCompletedBehindAnUnstartedKernelIsRerun) {
  PreemptedKernelQueue queue;
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
  VmFixture &fixture = queue.fixture;
  queue.submit_barrier(/*wait_for_kernel=*/false, /*completion_signal=*/0);
  ASSERT_NO_FATAL_FAILURE(queue.place_kernel_waves());
  ASSERT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 0u);

  EXPECT_FALSE(queue.preempt_and_restore());
  fixture.cp()->notify_queue_doorbell(queue.registration, 1);
  fixture.engine->run();
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
  EXPECT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 2u);
  EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), PreemptedKernelQueue::kLanes);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kKernelSignal), 0);
}

TEST(CommandProcessorAqlTest, QueueRestoredAsFaultedStaysFaultedAfterASecondRestore) {
  PreemptedKernelQueue queue;
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
  VmFixture &fixture = queue.fixture;
  ASSERT_EQ(fixture.cp()->prepare_close_queue_registration(queue.registration,
                                                           amdgpu::QueueCloseMode::Preempt),
            amdgpu::QueuePrepareCloseStatus::Ready);
  ASSERT_NO_FATAL_FAILURE(queue.register_queue(/*faulted=*/true));

  EXPECT_TRUE(queue.preempt_and_restore());
  fixture.cp()->notify_queue_doorbell(queue.registration, 0);
  fixture.engine->run();
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
  EXPECT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 0u);
  EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), 0u);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kKernelSignal), 1);
}

TEST(CommandProcessorAqlTest, Pm4IbThatFaultedTheQueueIsNotRerunAfterRestore) {
  constexpr uint64_t kCommands = 0x9000;
  constexpr uint64_t kDestination = 0xb000;
  PreemptedKernelQueue queue;
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
  VmFixture &fixture = queue.fixture;
  for (unsigned step = 0;
       step < 1000 && fixture.mem()->read64(PreemptedKernelQueue::kReadPointer) == 0; ++step) {
    ASSERT_TRUE(fixture.engine->step());
  }
  ASSERT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 1u);

  // WRITE_DATA stores one to kDestination, then an unknown opcode faults the queue.
  std::array<uint32_t, 7> commands = {0xc0033700, 5u << 8, kDestination, 0, 1, 0xc000ff00, 0};
  const auto load_commands = [&] {
    fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(commands.data()), sizeof(commands),
                              kCommands);
  };
  load_commands();
  const hsa_kernel_dispatch_packet_t packet =
      test::make_pm4_ib_packet(kCommands, commands.size(), PreemptedKernelQueue::kBarrierSignal);
  fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                            PreemptedKernelQueue::kRing + amdgpu::kAqlPacketBytes);
  fixture.mem()->write64(PreemptedKernelQueue::kWritePointer, 2);
  fixture.cp()->notify_queue_doorbell(queue.registration, 1);
  for (unsigned attempt = 0;
       attempt < 100 && !fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0);
       ++attempt) {
    (void)fixture.engine->step();
  }
  ASSERT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
  ASSERT_EQ(fixture.mem()->read32(kDestination), 1u);

  // The guest changes the data and replaces the unknown opcode with NOP.
  commands[4] = 99;
  commands[5] = 0xc0001000;
  load_commands();
  EXPECT_TRUE(queue.preempt_and_restore());
  fixture.cp()->notify_queue_doorbell(queue.registration, 1);
  fixture.engine->run();
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
  EXPECT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kReadPointer), 1u);
  EXPECT_EQ(fixture.mem()->read32(kDestination), 1u);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal), 1);
}

TEST(CommandProcessorAqlTest, PacketWithAStalledMailboxStoreIsNotRerunAfterRestore) {
  PreemptedKernelQueue queue;
  queue.translator = std::make_shared<PreemptedKernelQueue::MailboxTranslator>();
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
  VmFixture &fixture = queue.fixture;
  fixture.mem()->write64(PreemptedKernelQueue::kBarrierSignal + 16, PreemptedKernelQueue::kMailbox);
  fixture.mem()->write32(PreemptedKernelQueue::kBarrierSignal + 24, 5);
  queue.submit_barrier(/*wait_for_kernel=*/false);
  ASSERT_NO_FATAL_FAILURE(queue.place_kernel_waves());
  ASSERT_NE(queue.translator->attempts, 0u);
  ASSERT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal), 0);
  ASSERT_EQ(fixture.mem()->read64(PreemptedKernelQueue::kMailbox), 0u);

  EXPECT_TRUE(queue.preempt_and_restore());
  queue.translator->blocked = false;
  fixture.cp()->notify_queue_doorbell(queue.registration, 1);
  fixture.engine->run();
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId,
                                                   PreemptedKernelQueue::kProcessId));
  EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), 0u);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kBarrierSignal), 0);
}

TEST(CommandProcessorAqlTest, KernelWaveThatMarksAnEffectDuringTheCloseIsNotRerunAfterRestore) {
  PreemptedKernelQueue queue;
  ASSERT_NO_FATAL_FAILURE(queue.submit_kernel(/*loop_after_add=*/false));
  VmFixture &fixture = queue.fixture;
  ASSERT_NO_FATAL_FAILURE(queue.place_kernel_waves());
  // The hook runs during the close, before the close aborts the waves.
  unsigned marked = 0;
  fixture.cu()->set_notification_flush_hook_for_testing([&] {
    for (uint32_t slot = 0; slot < fixture.cu()->num_wf_slots(); ++slot) {
      if (amdgpu::Wavefront *wave = fixture.cu()->wf(slot); wave && !wave->is_halted()) {
        wave->note_potential_execution_effect();
        ++marked;
      }
    }
  });

  EXPECT_TRUE(queue.preempt_restore_and_submit_barrier());
  EXPECT_EQ(marked, PreemptedKernelQueue::kLanes / 32);
  EXPECT_TRUE(fixture.cp()->queue_faulted_for_test(PreemptedKernelQueue::kQueueId, 0));
  EXPECT_EQ(fixture.mem()->read32(PreemptedKernelQueue::kCounter), 0u);
  EXPECT_EQ(completion_signal_value(fixture.mem(), PreemptedKernelQueue::kKernelSignal), 1);
}

} // namespace

TEST(AmdgpuVmTest, NativePm4ReportsFailureBeforeVmExit) {
  for (uint32_t threads : {1u, 2u}) {
    for (int variant : {0, 1, 2}) {
      bool initialized = variant != 1;
      SCOPED_TRACE(::testing::Message() << "threads=" << threads << " variant=" << variant);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 8, 64, 104, 256, 1, 10000));
      f.cp()->set_dispatch_threads(threads);
      f.cu()->set_gws_wait_limit(8);
      std::atomic<uint64_t> exception_status = 0;
      f.cu()->set_queue_exception_handler(
          [&](uint32_t, uint32_t, uint64_t s, bool, amdgpu::QueueExceptionDeliveryPolicy) {
            exception_status = s;
            return true;
          });
      amdgpu::ComputeQueueConfig q;
      q.queue_id = 71;
      ASSERT_TRUE(f.cp()->register_drm_queue(std::move(q)));
      constexpr uint64_t code = 0x8000, ib = 0x4000;
      const auto op = cdna3::build_ds(
          test::gws_opcode(rocjitsu::IsaFamily::Cdna3,
                           initialized ? test::GwsOp::kSemaP : test::GwsOp::kBarrier),
          {.gds = 1});
      size_t offset = 0;
      if (variant == 2) {
        auto v = cdna3::build_ds(test::gws_opcode(rocjitsu::IsaFamily::Cdna3, test::GwsOp::kSemaV),
                                 {.gds = 1});
        f.mem()->write32(code, v[0]);
        f.mem()->write32(code + 4, v[1]);
        offset = 8;
      }
      f.mem()->write32(code + offset, op[0]);
      f.mem()->write32(code + offset + 4, op[1]);
      f.mem()->write32(code + offset + 8, SOPP_S_ENDPGM);
      std::vector<uint32_t> words;
      auto packet = [&](amdgpu::Pm4Opcode op, std::initializer_list<uint32_t> data) {
        words.push_back(0xc0000000 | ((data.size() - 1) << 16) | (uint32_t(op) << 8));
        words.insert(words.end(), data.begin(), data.end());
      };
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 64, 1, 1});
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmLo, uint32_t(code >> 8), 0});
      packet(amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc2, 0});
      packet(amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1});
      packet(amdgpu::Pm4Opcode::Nop, {0});
      for (size_t i = 0; i < words.size(); ++i) {
        f.mem()->write32(ib + i * 4, words[i]);
      }
      bool completed = false, succeeded = true;
      amdgpu::Pm4Submission sub;
      sub.buffers.push_back({ib, uint32_t(words.size())});
      f.engine->register_as_primary();
      sub.complete = [&](bool ok) {
        completed = true;
        succeeded = ok;
        f.engine->primary_release();
      };
      ASSERT_TRUE(f.cp()->submit_pm4(71, 0, std::move(sub)));
      auto exit = f.engine->run();
      EXPECT_EQ(exit.code, variant == 2 ? 0 : 1);
      EXPECT_TRUE(completed);
      if (completed) {
        EXPECT_EQ(succeeded, variant == 2);
      }
      EXPECT_EQ(f.cp()->queue_faulted_for_test(71, 0), variant != 2);
      f.engine->shutdown();
    }
  }
}

TEST(AmdgpuVmTest, LaterHostProducerCompletesParkedAqlConsumer) {
  for (uint32_t threads : {1u, 2u}) {
    SCOPED_TRACE(threads);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 2, 2, 64, 104, 256, 1, 10000));
    f.cp()->set_dispatch_threads(threads);
    for (auto *cu : f.cp()->compute_units()) {
      cu->set_functional_quantum(1);
      cu->set_gws_wait_limit(0);
    }
    const auto p = cdna3::build_ds(
        test::gws_opcode(rocjitsu::IsaFamily::Cdna3, test::GwsOp::kSemaP), {.gds = 1});
    const auto v = cdna3::build_ds(
        test::gws_opcode(rocjitsu::IsaFamily::Cdna3, test::GwsOp::kSemaV), {.gds = 1});
    const uint32_t pc[] = {p[0], p[1], SOPP_S_ENDPGM}, vc[] = {v[0], v[1], SOPP_S_ENDPGM};
    auto pk = f.write_kernel(0x1000, pc, sizeof(pc)), vk = f.write_kernel(0x2000, vc, sizeof(vc));
    init_completion_signal(f.mem(), 0x7000);
    init_completion_signal(f.mem(), 0x7100);
    test::AqlQueue consumer(f.mem(), f.cp());
    consumer.submit(make_dispatch_packet(pk, 0x7000, 64, 64));
    for (int i = 0; i < 100; ++i) {
      (void)f.engine->step();
    }
    EXPECT_EQ(completion_signal_value(f.mem(), 0x7000), 1);
    EXPECT_TRUE(f.soc_ptr->gws_device()->any_parked());
    test::AqlQueue producer(f.mem(), f.cp(), 0xf1000000, 4096, 0xf1010000, 0xf1010008, 0xf1010010,
                            false, 2);
    producer.submit(make_dispatch_packet(vk, 0x7100, 64, 64));
    for (int i = 0; i < 1000 && (completion_signal_value(f.mem(), 0x7000) ||
                                 completion_signal_value(f.mem(), 0x7100));
         ++i) {
      (void)f.engine->step();
    }
    EXPECT_EQ(completion_signal_value(f.mem(), 0x7000), 0);
    EXPECT_EQ(completion_signal_value(f.mem(), 0x7100), 0);
    EXPECT_EQ(f.engine->last_exit().code, 0);
  }
}

TEST(AmdgpuVmTest, FanoutWaitTimeoutAbortsEveryShard) {
  class CancellationCounts final : public ExecutionPlugin {
  public:
    CancellationCounts() : ExecutionPlugin("gws_cancellation_counts") {}
    std::atomic<uint32_t> launched = 0;
    std::atomic<uint32_t> cancelled = 0;
    std::atomic<uint32_t> halted = 0;
    std::atomic<uint32_t> completed_workgroups = 0;
    std::atomic<uint32_t> completed_dispatches = 0;
    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &) override { ++launched; }
    void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &) override { ++cancelled; }
    void onAmdgpuWavefrontHalted(amdgpu::Wavefront &) override { ++halted; }
    void onAmdgpuWorkgroupCompleted(uint32_t, uint32_t) override { ++completed_workgroups; }
    void onAmdgpuDispatchExecutionEnd(uint32_t) override { ++completed_dispatches; }
  };
  for (uint32_t partitions : {1u, 2u, 8u}) {
    for (bool uninitialized : {false, true}) {
      for (uint32_t threads : {1u, 2u}) {
        util::StringDiagnostic admission_diagnostic;
        SCOPED_TRACE(partitions);
        SCOPED_TRACE(uninitialized);
        SCOPED_TRACE(threads);
        config::LoadedConfig loaded;
        ASSERT_TRUE(
            test::load_valid_config(std::string(CONFIG_DIR) + "/gfx942_cdna3.json", loaded));
        auto *soc = loaded.soc();
        auto *mem = loaded.memory();
        auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
        auto counts = std::make_unique<CancellationCounts>();
        auto *observed = counts.get();
        ASSERT_TRUE(group->add(std::move(counts)));
        soc->set_plugin_group(group);
        soc->set_dispatch_threads(threads);
        loaded.engine_config.num_threads = partitions;
        loaded.engine_config.max_ticks = 10000;
        auto engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);
        engine->topology().set_root(loaded.take_root());
        ASSERT_TRUE(
            loaded.wire_links(engine->topology(), admission_diagnostic.emitter()).succeeded())
            << admission_diagnostic.message();
        ASSERT_TRUE(amdgpu::partition_topology_by_xcds(engine->topology(), soc, partitions));
        ASSERT_TRUE(engine->create(admission_diagnostic.emitter()).succeeded())
            << admission_diagnostic.message();
        for (uint32_t x = 0; x < soc->num_xcds(); ++x) {
          for (auto *cu : soc->xcd(x)->command_processor()->compute_units()) {
            cu->set_functional_quantum(1);
            cu->set_gws_wait_limit(32);
          }
        }
        using namespace rocjitsu::amdhsa;
        kernel_descriptor_t kd{};
        kd.kernel_code_entry_byte_offset = sizeof(kd);
        RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                           31);
        RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                           12);
        mem->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), 0x1000);
        auto p = cdna3::build_ds(
            test::gws_opcode(rocjitsu::IsaFamily::Cdna3,
                             uninitialized ? test::GwsOp::kBarrier : test::GwsOp::kSemaP),
            {.gds = 1});
        mem->write32(0x1000 + sizeof(kd), p[0]);
        mem->write32(0x1004 + sizeof(kd), p[1]);
        mem->write32(0x1008 + sizeof(kd), SOPP_S_ENDPGM);
        init_completion_signal(mem, 0x7000);
        auto queue = test::make_fanout_queue(mem, soc->xcd(0)->command_processor());
        queue->submit(make_dispatch_packet(0x1000, 0x7000, 64 * soc->num_xcds(), 64));
        auto exit = engine->run();
        uint32_t active = 0, faulted = 0;
        for (uint32_t x = 0; x < soc->num_xcds(); ++x) {
          auto *cp = soc->xcd(x)->command_processor();
          faulted += cp->queue_faulted_for_test(1, 0);
          for (auto *cu : cp->compute_units()) {
            active += cu->num_wfs();
          }
        }
        EXPECT_EQ(exit.code, 1);
        EXPECT_EQ(completion_signal_value(mem, 0x7000), 1);
        EXPECT_EQ(active, 0);
        EXPECT_FALSE(soc->gws_device()->any_parked());
        EXPECT_EQ(faulted, soc->num_xcds());
        EXPECT_GT(observed->launched.load(), 0u);
        EXPECT_EQ(observed->cancelled.load(), observed->launched.load());
        EXPECT_EQ(observed->halted.load(), 0u);
        EXPECT_EQ(observed->completed_workgroups.load(), 0u);
        EXPECT_EQ(observed->completed_dispatches.load(), 0u);
      }
    }
  }
}

TEST(AmdgpuVmTest, AqlFailureDoesNotCompleteBarrierSuccessor) {
  for (uint32_t threads : {1u, 2u}) {
    for (bool uninitialized : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "threads=" << threads << " uninitialized=" << uninitialized);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 2, 64, 104, 256, 1, 10000));
      f.cp()->set_dispatch_threads(threads);
      f.cu()->set_gws_wait_limit(8);
      std::atomic<uint64_t> exceptions = 0;
      f.cu()->set_queue_exception_handler(
          [&](uint32_t, uint32_t, uint64_t st, bool, amdgpu::QueueExceptionDeliveryPolicy) {
            exceptions = st;
            return true;
          });
      auto op = cdna3::build_ds(
          test::gws_opcode(rocjitsu::IsaFamily::Cdna3,
                           uninitialized ? test::GwsOp::kBarrier : test::GwsOp::kSemaP),
          {.gds = 1});
      uint32_t code[] = {op[0], op[1], SOPP_S_ENDPGM};
      uint32_t successor[] = {SOPP_S_ENDPGM};
      auto k = f.write_kernel(0x1000, code, sizeof(code)),
           next = f.write_kernel(0x2000, successor, sizeof(successor));
      init_completion_signal(f.mem(), 0x7000);
      init_completion_signal(f.mem(), 0x7100);
      test::AqlQueue q(f.mem(), f.cp());
      q.submit(make_dispatch_packet(k, 0x7000, 64, 64));
      auto packet = make_dispatch_packet(next, 0x7100, 64, 64);
      packet.header |= 1u << HSA_PACKET_HEADER_BARRIER;
      q.submit(packet);
      auto exit = f.engine->run();
      EXPECT_EQ(exit.code, 1);
      EXPECT_EQ(completion_signal_value(f.mem(), 0x7000), 1);
      EXPECT_EQ(completion_signal_value(f.mem(), 0x7100), 1);
      EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
      EXPECT_EQ(exceptions.load(), amdgpu::kAqlQueueWaveAbort);
      EXPECT_FALSE(f.cu()->has_active_wfs());
    }
  }
}

TEST(AmdgpuVmTest, DestroyQueueDoesNotPlaceRemainingWorkgroups) {
  for (const uint32_t threads : {1u, 2u}) {
    SCOPED_TRACE(threads == 1 ? "serial" : "pooled");
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 2, 64, 104, 256, 1, 2000));
    if (threads > 1) {
      f.cp()->set_dispatch_threads(threads);
    }
    const uint32_t code[] = {cdna3::build_sopp(cdna3::kSBranchSopp, {.simm16 = 0xffff})[0],
                             cdna3::build_sopp(cdna3::kSEndpgmSopp)[0]};
    const auto ko = f.write_kernel(0x1000, code, sizeof(code), 104, 256, 2, 0, false, 0, 0, false);
    init_completion_signal(f.mem(), 0x7000);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(make_dispatch_packet(ko, 0x7000, 256, 64));
    (void)f.engine->run();
    ASSERT_EQ(f.cp()->dispatched_workgroups(), 2u);
    ASSERT_TRUE(f.cu()->has_active_wfs());
    f.cp()->unregister_queue(1, 0);
    EXPECT_EQ(f.cp()->dispatched_workgroups(), 2u)
        << "destroying the queue placed more of its own workgroups";
    EXPECT_FALSE(f.cu()->has_active_wfs()) << "waves of a destroyed queue remain resident";
  }
}
