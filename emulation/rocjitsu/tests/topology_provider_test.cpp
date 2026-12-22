// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "aql_queue.h"
#include "embedded_schema.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/config/checkpoint.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/config/effective_config.h"
#include "rocjitsu/config/topology_provider.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit_isa.h"
#include "rocjitsu/vm/amdgpu/cu/workgroup_processor.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/soc.h"
#include "scoped_temp.h"
#include "simdojo/sim/clocked.h"
#include "simdojo/sim/simulation.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

namespace rocjitsu::config {
namespace {

class TestGroup final : public amdgpu::WorkgroupProcessor {
public:
  TestGroup(std::string name, uint32_t max_wave_slots)
      : WorkgroupProcessor(std::move(name)), max_wave_slots_(max_wave_slots) {}

  util::Result validate_compute_unit(const std::string &, uint32_t,
                                     const amdgpu::ComputeUnitCore::Config &config,
                                     util::DiagnosticEmitter diagnostic) const override {
    if (config.num_wf_slots > max_wave_slots_) {
      return diagnostic.emit() << "test group allows at most " << max_wave_slots_ << " wave slots";
    }
    return util::Result::success();
  }

  bool wired = false;
  unsigned drains = 0;

private:
  const uint32_t max_wave_slots_;
};

ComponentResult make_group(const ComponentRequest &request, util::DiagnosticEmitter diagnostic) {
  const auto it = request.settings.find("max_wave_slots");
  if (it == request.settings.end() || request.settings.size() != 1) {
    return diagnostic.emit() << "test group accepts only max_wave_slots";
  }
  const auto limit = parse_uint32(it->second);
  if (!limit || !*limit) {
    return diagnostic.emit() << "max_wave_slots must be a positive integer";
  }
  return std::make_unique<TestGroup>(request.name, *limit);
}

class EdgeCu : public amdgpu::ExecComputeUnit<simdojo::ExecMode::CLOCKED> {
public:
  using ExecComputeUnit::ExecComputeUnit;
  bool holds_placed_waves() const override { return true; }
  void workgroup_placed(const PlacedWorkgroup &group) override {
    ASSERT_EQ(group.waves.size(), 1u);
    generation = group.waves[0]->dispatch_generation();
    ++placements;
  }
  void workgroup_completed(uint32_t, uint32_t) override { ++retirements; }
  uint64_t generation = 0;
  unsigned placements = 0, retirements = 0;
};

// A single-slot test driver. Placement wakes its clock, and the next edge
// grants one instruction using the CU's ordinary decode and retirement paths.
class EdgeGroup final : public simdojo::Clocked<amdgpu::WorkgroupProcessor> {
public:
  using Clocked::Clocked;
  std::unique_ptr<amdgpu::ComputeUnitCore>
  make_compute_unit(std::string name, const amdgpu::ComputeUnitCore::Config &config,
                    amdgpu::GpuMemory *memory, amdgpu::L2Cache *l2, simdojo::ExecMode,
                    util::DiagnosticEmitter diagnostic) override {
    auto child =
        amdgpu::create_compute_unit<EdgeCu>(std::move(name), config, memory, l2, diagnostic);
    if (!child) {
      return nullptr;
    }
    cu = child.get();
    auto wake = [this]() { resume_clock(engine()->context(partition_id()).current_tick() + 1); };
    if (cu->bind_issue_driver(wake, diagnostic).failed()) {
      return nullptr;
    }
    return child;
  }
  void startup() override {} // Remain idle until placement.
  bool advance(simdojo::Tick now) override {
    EXPECT_EQ(now, clock_domain().edge(1));
    EXPECT_EQ(cu->cycle_count(), 0u);
    EXPECT_TRUE(cu->launch_wave(*cu->wf(0), cu->generation));
    EXPECT_EQ(cu->run_issue_cycle(1, records), 1u);
    ++edges;
    return false;
  }
  EdgeCu *cu = nullptr;
  unsigned edges = 0;
  std::array<amdgpu::ComputeUnitCore::IssueRecord, 1> records;
};

ComponentResult make_edge_group(const ComponentRequest &request, util::DiagnosticEmitter) {
  static const auto domain = simdojo::ClockDomain::create("test", simdojo::TICKS_PER_SECOND / 10);
  return std::make_unique<EdgeGroup>(request.name, domain.value());
}

class CacheClient final : public simdojo::Component {
public:
  using Component::Component;
};

ComponentResult make_cache_client(const ComponentRequest &request, util::DiagnosticEmitter) {
  return std::make_unique<CacheClient>(request.name);
}

util::Result configure(const TopologyContext &context, simdojo::ExecMode,
                       util::DiagnosticEmitter diagnostic) {
  bool found = false;
  for (auto *xcd : context.build.xcds) {
    for (const auto &child : xcd->children()) {
      if (dynamic_cast<CacheClient *>(child.get())) {
        found = true;
        if (!context.has_l2_cache(*xcd)) {
          return diagnostic.emit() << "cache client requires an L2";
        }
      }
    }
    for (auto *se : xcd->shader_engines()) {
      for (const auto &child : se->children()) {
        if (dynamic_cast<EdgeGroup *>(child.get())) {
          found = true;
          continue;
        }
        if (auto *group = dynamic_cast<TestGroup *>(child.get())) {
          found = true;
          const auto it = context.component_configs.find(group);
          if (it == context.component_configs.end() || !it->second.contains("max_wave_slots")) {
            return diagnostic.emit() << "missing max_wave_slots";
          }
          for (const auto &cu : group->children()) {
            if (!context.is_compute_unit(*cu)) {
              return diagnostic.emit() << "test group expects a CU";
            }
          }
          if (!context.validation_only) {
            group->wired = xcd->command_processor() && se->num_compute_units() == 4;
          }
        }
      }
    }
  }
  if (!found) {
    return diagnostic.emit() << "test provider invoked without a group";
  }
  return util::Result::success();
}

std::string config_for(const std::string &type, const std::string &key = "max_wave_slots",
                       uint32_t slots = 4) {
  return R"({"config_version":1,"num_threads":1,"vm":{"arch":"cdna3"},"topology":{"root":{
    "type":"soc","children":[{"name":"vram","type":"gpu_memory"},
    {"name":"xcd","type":"xcd","children":[{"name":"cp","type":"command_processor"},
    {"name":"l2","type":"l2_cache"},
    {"name":"se","type":"shader_engine","children":[
    {"name":"group[0:2]","type":")" +
         type + R"(","config":[{"key":")" + key +
         R"(","value":"4"}],"children":[
    {"name":"cu[0:2]","type":"compute_unit","config":[{"key":"num_wf_slots","value":")" +
         std::to_string(slots) + R"("}]}]}]}]}]}}})";
}

TEST(TopologyProvider, SelectsOnlyExplicitModelAndCountsGroupedCus) {
  const auto json = config_for("test_group");
  util::StringDiagnostic diagnostic;
  auto settings =
      load_execution_thread_settings_from_string(json, kEmbeddedSchema, diagnostic.emitter());
  ASSERT_TRUE(settings.succeeded()) << diagnostic.message();
  ASSERT_EQ(settings.value().dispatch_capacities.size(), 1u);
  EXPECT_EQ(settings.value().dispatch_capacities.front(), 4u);

  auto loaded = load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter());
  ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
  auto *se = loaded.value().build_result.xcds.front()->shader_engine(0);
  ASSERT_EQ(se->children().size(), 2u);
  for (const auto &child : se->children()) {
    auto *group = dynamic_cast<TestGroup *>(child.get());
    ASSERT_NE(group, nullptr);
    EXPECT_TRUE(group->wired);
  }
  // A second, built-in topology remains independent of the first.
  auto plain = load_config_from_string(config_for("wgp"), kEmbeddedSchema, diagnostic.emitter());
  ASSERT_TRUE(plain.succeeded()) << diagnostic.message();
}

TEST(TopologyProvider, OnlyOrderlyShutdownDrainsTheTopology) {
  enum class Stop { Orderly, VmInterrupt, EngineInterrupt, EngineFailure };
  for (const Stop stop :
       {Stop::Orderly, Stop::VmInterrupt, Stop::EngineInterrupt, Stop::EngineFailure}) {
    SCOPED_TRACE(static_cast<int>(stop));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(config_for("test_group").c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, rj_vm_destroy);
    if (stop == Stop::Orderly) {
      request_vm_shutdown(vm.get(), "orderly stop");
    } else if (stop == Stop::VmInterrupt) {
      rj_vm_request_exit(vm.get(), "interruption");
    } else {
      vm->engine->request_exit("direct exit", stop == Stop::EngineFailure ? 1 : 0);
    }
    EXPECT_EQ(vm->engine->last_exit().reason, simdojo::ExitReason::EXIT_REQUEST);
    request_vm_shutdown(vm.get(), "cleanup");
    EXPECT_EQ(vm->engine->exit_code(), stop == Stop::EngineFailure ? 1 : 0);
    EXPECT_EQ(vm->statistics_orderly_stop.load(), stop == Stop::Orderly);
    auto *se = vm->soc->xcd(0)->shader_engine(0);
    for (const auto &child : se->children()) {
      const auto *group = dynamic_cast<TestGroup *>(child.get());
      ASSERT_NE(group, nullptr);
      EXPECT_EQ(group->drains, stop == Stop::Orderly ? 1u : 0u);
    }
  }
}

TEST(TopologyProvider, ValidationAndConstructionReportTheSameErrors) {
  for (const auto &[json, error] : {
           std::pair{config_for("test_group", "max_wave_slots", 8),
                     "test group allows at most 4 wave slots"},
           std::pair{config_for("test_group", "other"), "test group accepts only max_wave_slots"},
       }) {
    util::StringDiagnostic validation;
    EXPECT_TRUE(validate_config_from_string(json, kEmbeddedSchema, validation.emitter()).failed());
    EXPECT_EQ(validation.message(), error);
    util::StringDiagnostic construction;
    EXPECT_TRUE(load_config_from_string(json, kEmbeddedSchema, construction.emitter()).failed());
    EXPECT_EQ(construction.message(), error);
  }
}

TEST(TopologyProvider, ExploreDifferentResourceLimitsWithoutRebuilding) {
  const auto json = config_for("test_group");
  util::StringDiagnostic diagnostic;
  LaunchOverrides overrides;
  overrides.component_config = {{"compute_unit", "num_wf_slots", "8"}};
  EXPECT_TRUE(json_with_launch_overrides(json, overrides, diagnostic.emitter()).failed());
  overrides.component_config.push_back({"test_group", "max_wave_slots", "8"});
  auto effective = json_with_launch_overrides(json, overrides, diagnostic.emitter());
  ASSERT_TRUE(effective.succeeded()) << diagnostic.message();
  for (const auto &[input, expected] : {std::pair{effective.value(), 8u}, std::pair{json, 4u}}) {
    auto loaded = load_config_from_string(input, kEmbeddedSchema, diagnostic.emitter());
    ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
    for (const auto *cu :
         loaded.value().build_result.xcds.front()->shader_engine(0)->compute_units()) {
      EXPECT_EQ(cu->config().num_wf_slots, expected);
    }
  }
}

std::string flat_topology(bool with_client, bool with_l2) {
  const std::string prefix = R"({"config_version":1,"num_threads":1,"vm":{"arch":"cdna3"},
    "topology":{"root":{"type":"soc","children":[{"name":"vram","type":"gpu_memory"},
    {"name":"xcd","type":"xcd","children":[{"name":"cp","type":"command_processor"},)";
  return prefix + (with_client ? R"({"name":"client","type":"cache_client"},)" : "") +
         (with_l2 ? R"({"name":"l2","type":"l2_cache"},)" : "") +
         R"({"name":"se","type":"shader_engine","children":[
         {"name":"cu","type":"compute_unit"}]}]}]}}})";
}

TEST(TopologyProvider, CacheDeclarationSurvivesOverrideValidation) {
  for (bool with_l2 : {false, true}) {
    SCOPED_TRACE(with_l2);
    const auto json = flat_topology(true, with_l2);
    util::StringDiagnostic diagnostic;
    LaunchOverrides overrides;
    overrides.component_config = {{"compute_unit", "gws_wait_limit", "1000"}};
    EXPECT_EQ(json_with_launch_overrides(json, overrides, diagnostic.emitter()).succeeded(),
              with_l2)
        << diagnostic.message();
    EXPECT_EQ(load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter()).succeeded(),
              with_l2)
        << diagnostic.message();
    if (!with_l2) {
      EXPECT_EQ(diagnostic.message(), "cache client requires an L2");
    }
  }
}

TEST(TopologyProvider, CheckpointRejectsOnlyTopologiesThatSelectedTheProvider) {
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rj_provider_"));
  ASSERT_TRUE(file.write("untouched"));
  for (bool with_client : {true, false}) {
    SCOPED_TRACE(with_client);
    util::StringDiagnostic diagnostic;
    auto loaded = load_config_from_string(flat_topology(with_client, true), kEmbeddedSchema,
                                          diagnostic.emitter());
    ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
    auto &cfg = loaded.value();
    auto saved =
        save_checkpoint(file.path(), *cfg.soc(), 0, cfg.engine_config, 1, diagnostic.emitter());
    EXPECT_EQ(saved.failed(), with_client) << diagnostic.message();
    if (with_client) {
      EXPECT_EQ(diagnostic.message(), "Cannot checkpoint a topology using a linked provider");
      EXPECT_EQ(std::filesystem::file_size(file.path()), 9u);
    }
  }
}

TEST(TopologyProvider, OneClockEdgeLaunchesIssuesAndRetiresAnAqlWave) {
  constexpr auto json =
      R"({"config_version":1,"exec_mode":"clocked","num_threads":1,"vm":{"arch":"cdna3"},
    "topology":{"root":{"type":"soc","children":[{"name":"vram","type":"gpu_memory"},
    {"name":"xcd","type":"xcd","children":[{"name":"cp","type":"command_processor"},
    {"name":"l2","type":"l2_cache"},{"name":"se","type":"shader_engine","children":[
    {"name":"group","type":"edge_group","children":[{"name":"cu","type":"compute_unit",
    "config":[{"key":"num_wf_slots","value":"1"}]}]}]}]}]}}})";
  util::StringDiagnostic diagnostic;
  auto result = load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto &config = result.value();
  auto *xcd = config.build_result.xcds.front();
  auto *mem = config.memory();
  auto *group = dynamic_cast<EdgeGroup *>(xcd->shader_engine(0)->children().front().get());
  ASSERT_NE(group, nullptr);
  simdojo::SimulationEngine engine(config.engine_config);
  engine.topology().set_root(config.take_root());
  ASSERT_TRUE(config.wire_links(engine.topology(), diagnostic.emitter()).succeeded());
  ASSERT_TRUE(engine.create(diagnostic.emitter()).succeeded()) << diagnostic.message();
  constexpr uint64_t kernel = 0x1000;
  amdhsa::kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  mem->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
  auto end = build_s_endpgm(group->cu->arch());
  ASSERT_TRUE(end.succeeded());
  mem->write32(kernel + sizeof(kd), end.value());
  test::AqlQueue queue(mem, xcd->command_processor());
  queue.dispatch(kernel, 64);
  for (unsigned i = 0; i < 20 && engine.step(); ++i) {
  }
  EXPECT_EQ(group->cu->placements, 1u);
  EXPECT_EQ(group->edges, 1u);
  EXPECT_EQ(group->records[0].generation, group->cu->generation);
  EXPECT_EQ(group->records[0].pc, kernel + sizeof(kd));
  EXPECT_EQ(group->records[0].words[0], end.value());
  EXPECT_EQ(group->cu->retirements, 1u);
  EXPECT_FALSE(group->cu->has_active_wfs());
}

} // namespace

TopologyProvider linked_topology_provider() {
  static constexpr ComponentFactory factories[] = {{"test_group", make_group, true},
                                                   {"edge_group", make_edge_group, true},
                                                   {"cache_client", make_cache_client}};
  return {factories, configure, [](const simdojo::Topology &topology) {
            for (auto *component : topology.collect_all_components()) {
              if (auto *group = dynamic_cast<TestGroup *>(component)) {
                // This fixture has no runner, so last_exit() is stable here.
                EXPECT_NE(group->engine()->last_exit().reason, simdojo::ExitReason::EXIT_REQUEST);
                ++group->drains;
              }
            }
          }};
}

} // namespace rocjitsu::config
