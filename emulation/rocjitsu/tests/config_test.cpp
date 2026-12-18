// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "aql_queue.h"
#include "config_test_util.h"
#include "decode_test_util.h"
#include "halt_snapshot_plugin.h"
#include "long_path_handoff.h"
#include "rocjitsu/isa/isa_family.h"
#include "scoped_temp.h"
#include "test_paths.h"

#include "checkpoint_generated.h"
#include "embedded_schema.h"
#include "rj_cpu/rj_cpu.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/config/checkpoint.h"
#include "rocjitsu/config/config_common.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/config/dbt_guest_config.h"
#include "rocjitsu/config/effective_config.h"
#include "rocjitsu/config/json_fields.h"
#include "rocjitsu/config/pci_device_config.h"
#include "rocjitsu/config/system_graph.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/isa.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/accvgpr_layout.h"
#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/cu/matrix_coexecution.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device_spec.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/soc.h"
#include "util/diagnostic.h"

#include "simdojo/sim/simulation.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
RJ_DIAGNOSTIC_POP

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace rocjitsu::test {
class SoCTestAccess {
public:
  static uint32_t dispatch_pool_threads(const SoC &soc) {
    return soc.dispatch_pool_ ? soc.dispatch_pool_->thread_count() : 0;
  }

  static const amdgpu::CpuDispatchPool *dispatch_pool(const SoC &soc) {
    return soc.dispatch_pool_.get();
  }
};
} // namespace rocjitsu::test

namespace {
const std::string CONFIG_DIR_PATH = CONFIG_DIR;

class SerializedHotHookPlugin final : public rocjitsu::ExecutionPlugin {
public:
  SerializedHotHookPlugin() : rocjitsu::ExecutionPlugin("serialized_hot_hook") {}
  bool requires_serial_hot_hooks() const override { return true; }
};

// \NPI new GPU: add a config-load test for its configs/<gpu>.json here.
using namespace rocjitsu;

[[nodiscard]] testing::AssertionResult write_temp_config(test::ScopedTempFile &file,
                                                         std::string_view json) {
  if (testing::AssertionResult result = file.initialize("rocjitsu-config-"); !result) {
    return result;
  }
  return file.write(json);
}

template <typename T>
[[nodiscard]] testing::AssertionResult
require_config_value(T &output, util::FailureOr<T> result,
                     const util::StringDiagnostic &diagnostic) {
  if (result.failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  output = std::move(result).value();
  return testing::AssertionSuccess();
}

// Call with ASSERT_TRUE so failed setup stops the consuming test.
[[nodiscard]] testing::AssertionResult read_config_file_valid(std::string &output,
                                                              const std::string &path) {
  util::StringDiagnostic diagnostic;
  return require_config_value(output, config::read_config_file(path, diagnostic.emitter()),
                              diagnostic);
}

// Call with ASSERT_TRUE so failed setup stops the consuming test.
[[nodiscard]] testing::AssertionResult load_system_graph_valid(config::SystemGraph &output,
                                                               const std::string &path,
                                                               const std::string &schema) {
  util::StringDiagnostic diagnostic;
  return require_config_value(output, config::load_system_graph(path, schema, diagnostic.emitter()),
                              diagnostic);
}

// Call with ASSERT_TRUE so failed setup stops the consuming test.
[[nodiscard]] testing::AssertionResult
load_system_graph_from_string_valid(config::SystemGraph &output, const std::string &json,
                                    const std::string &schema) {
  util::StringDiagnostic diagnostic;
  return require_config_value(
      output, config::load_system_graph_from_string(json, schema, diagnostic.emitter()),
      diagnostic);
}

// Call with ASSERT_TRUE so failed setup stops the consuming test.
[[nodiscard]] testing::AssertionResult
load_config_from_string_for_node_valid(config::LoadedConfig &output, const std::string &json,
                                       const std::string &schema, std::string_view node_id,
                                       std::optional<uint32_t> host_threads = std::nullopt) {
  util::StringDiagnostic diagnostic;
  auto result =
      host_threads
          ? config::load_config_from_string_for_node(json, schema, node_id, diagnostic.emitter(),
                                                     *host_threads)
          : config::load_config_from_string_for_node(json, schema, node_id, diagnostic.emitter());
  return require_config_value(output, std::move(result), diagnostic);
}

// Call with ASSERT_TRUE so failed setup stops the consuming test.
[[nodiscard]] testing::AssertionResult load_execution_thread_settings_from_string_for_node_valid(
    config::ExecutionThreadSettings &output, const std::string &json, const std::string &schema,
    std::string_view node_id) {
  util::StringDiagnostic diagnostic;
  return require_config_value(output,
                              config::load_execution_thread_settings_from_string_for_node(
                                  json, schema, node_id, diagnostic.emitter()),
                              diagnostic);
}

// Call with ASSERT_TRUE so failed setup stops the consuming test.
[[nodiscard]] testing::AssertionResult validate_config_valid(const std::string &path,
                                                             const std::string &schema) {
  util::StringDiagnostic diagnostic;
  if (config::validate_config(path, schema, diagnostic.emitter()).failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  return testing::AssertionSuccess();
}

std::string config_load_error(const std::string &path, bool validate_only) {
  util::StringDiagnostic diagnostic;
  if (validate_only) {
    if (config::validate_config(path, kEmbeddedSchema, diagnostic.emitter()).failed()) {
      return diagnostic.message();
    }
  } else {
    if (config::load_config(path, kEmbeddedSchema, diagnostic.emitter()).failed()) {
      return diagnostic.message();
    }
  }
  return {};
}

std::vector<uint8_t> read_binary_file(const std::string &path) {
  std::ifstream stream(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

bool replace_exactly_once(std::string &text, std::string_view from, std::string_view to) {
  const size_t offset = text.find(from);
  if (offset == std::string::npos || text.find(from, offset + from.size()) != std::string::npos) {
    return false;
  }
  text.replace(offset, from.size(), to);
  return true;
}

std::string system_graph_test_config(std::string_view manifest) {
  return std::string(R"({"config_version":1,"vm":{"arch":"cdna5","gpu":{"device":{
    "gpu_id":1250,"unique_id":1250,"num_sdma_engines":0}}},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"}]}},"system":)") +
         std::string(manifest) + "}";
}

std::string link_expression_config(std::string_view definition) {
  return std::string(R"json({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
    "root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"}]},"links":[)json") +
         std::string(definition) + "]}}";
}

TEST(ConfigExpressionTest, MalformedLinksReturnDiagnostics) {
  const struct {
    const char *definition;
    const char *message;
  } cases[] = {
      {R"json({"pattern":"src -> dst","where_expr":"@"})json", "Bad char in expr: '@'"},
      {R"json({"pattern":"src -> dst","where_expr":"missing"})json",
       "Unknown var 'missing' in: missing"},
      {R"json({"pattern":"src -> dst","where_expr":"(1"})json", "Missing ')' in: (1"},
      {R"json({"pattern":"src -> dst","where_expr":"1 +"})json", "Unexpected token in: 1 +"},
      {R"json({"pattern":"src -> dst","where_expr":"1 2"})json", "Extra tokens in: 1 2"},
      {R"json({"pattern":"src -> dst","where_expr":"1 || missing"})json",
       "Unknown var 'missing' in: 1 || missing"},
      {R"json({"pattern":"src -> dst","where_expr":"0 && missing"})json",
       "Unknown var 'missing' in: 0 && missing"},
      {R"json({"pattern":"src -> dst","where_expr":"2147483648"})json",
       "Integer literal out of range in: 2147483648"},
      {R"json({"pattern":"src -> dst","where_expr":"999999999999999999999999999999"})json",
       "Integer literal out of range"},
      {R"json({"pattern":"src -> dst","where_expr":"2147483647 + 1"})json",
       "Arithmetic result out of range in: 2147483647 + 1"},
      {R"json({"pattern":"src -> dst","where_expr":"0 - 2147483647 - 2"})json",
       "Arithmetic result out of range"},
      {R"json({"pattern":"src -> dst","where_expr":"65536 * 65536"})json",
       "Arithmetic result out of range"},
      {R"json({"pattern":"src -> dst","where_expr":"(0 - 2147483647 - 1) / (0 - 1)"})json",
       "Arithmetic result out of range"},
      {R"json({"pattern":"src -> dst","where_expr":"(0 - 2147483647 - 1) % (0 - 1)"})json",
       "Arithmetic result out of range"},
      {R"json({"pattern":"src -> dst","where_expr":"-(0 - 2147483647 - 1)"})json",
       "Arithmetic result out of range"},
      {R"json({"pattern":"src -> dst","where_expr":"0 && ((0 - 2147483647 - 1) / (0 - 1))"})json",
       "Arithmetic result out of range"},
      {R"json({"pattern":"src[i -> dst"})json", "Unmatched '[' in: src[i"},
      {R"json({"pattern":"src[missing] -> dst"})json", "Unknown var 'missing'"},
      {R"json({"pattern":"src -> dst[1 +]"})json", "Unexpected token in: 1 +"},
      {R"json({"pattern":"src=>dst"})json", "Link pattern missing ' -> ': src=>dst"},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.definition);
    const std::string json = link_expression_config(test.definition);
    util::StringDiagnostic diagnostic;
    auto loaded = config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(), 1);
    ASSERT_TRUE(loaded.failed());
    EXPECT_THAT(diagnostic.message(), testing::HasSubstr(test.message));
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, json));
    util::StringDiagnostic validation_diagnostic;
    EXPECT_TRUE(
        config::validate_config(file.path(), kEmbeddedSchema, validation_diagnostic.emitter())
            .failed());
    EXPECT_EQ(validation_diagnostic.message(), diagnostic.message());
  }
}

TEST(ConfigExpressionTest, ValidExpressionsExpandLinks) {
  const auto json = link_expression_config(R"json({
    "pattern":"src[i*2+1] -> dst[(i+3)/2]",
    "for_ranges":[{"var_name":"i","start":0,"end":4}],
    "where_expr":"(i >= 0 && i < 4) && (0 || i % 2 == 0)",
    "latency":7,"weight":3})json");
  util::StringDiagnostic diagnostic;
  auto loaded = config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(), 1);
  ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
  const auto &links = loaded.value().build_result.link_specs;
  ASSERT_EQ(links.size(), 2u);
  EXPECT_EQ(links[0].src, "src1");
  EXPECT_EQ(links[0].dst, "dst1");
  EXPECT_EQ(links[1].src, "src5");
  EXPECT_EQ(links[1].dst, "dst2");
  EXPECT_EQ(links[0].latency, 7u);
  EXPECT_EQ(links[0].weight, 3u);

  const struct {
    const char *expression;
    size_t link_count;
  } cases[] = {
      {"1 || 0", 4u},
      {"0 && 1", 0u},
      {"i == 0 || i == 3", 2u},
      {"2147483647 + 0 == 2147483647", 4u},
      {"0 - 2147483647 - 1 < 0", 4u},
      {"(0 - 2147483647 - 1) * 1 < 0", 4u},
      {"(0 - 2147483647 - 1) / 1 < 0", 4u},
      {"(0 - 2147483647 - 1) % 1 == 0", 4u},
      {"-2147483647 < 0", 4u},
      {"1 / 0 == 0 && 1 % 0 == 0", 4u},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.expression);
    const auto filtered_json =
        link_expression_config(std::string(R"json({"pattern":"src[i] -> dst[i]",
          "for_ranges":[{"var_name":"i","start":0,"end":4}],"where_expr":")json") +
                               test.expression + R"json("})json");
    util::StringDiagnostic filtered_diagnostic;
    auto filtered = config::load_config_from_string(filtered_json, kEmbeddedSchema,
                                                    filtered_diagnostic.emitter(), 1);
    ASSERT_TRUE(filtered.succeeded()) << filtered_diagnostic.message();
    EXPECT_EQ(filtered.value().build_result.link_specs.size(), test.link_count);
  }
}

TEST(ConfigExpressionTest, ExpandedLinksOwnNamesAfterParsing) {
  const auto json = link_expression_config(R"json({
    "pattern":"src[long_identifier_123][i] -> dst[0:1].port[long_identifier_123+i]",
    "for_ranges":[{"var_name":"long_identifier_123","start":1,"end":3},
                  {"var_name":"i","start":0,"end":3}],
    "where_expr":"i == long_identifier_123"},
    {"src":"src.literal","dst":"dst.literal"})json");
  util::StringDiagnostic diagnostic;
  auto loaded = config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(), 1);
  ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
  const auto &links = loaded.value().build_result.link_specs;
  ASSERT_EQ(links.size(), 3u);
  EXPECT_EQ(links[0].src, "src11");
  EXPECT_EQ(links[0].dst, "dst[0:1].port2");
  EXPECT_EQ(links[1].src, "src22");
  EXPECT_EQ(links[1].dst, "dst[0:1].port4");
  EXPECT_EQ(links[2].src, "src.literal");
  EXPECT_EQ(links[2].dst, "dst.literal");
}

TEST(ConfigExpressionTest, ComponentRangeOverflowReturnsThroughBothLoaders) {
  for (const char *range : {"part[18446744073709551616:1]", "part[0:18446744073709551616]"}) {
    SCOPED_TRACE(range);
    const auto json = std::string(R"json({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
      "root":{"name":"soc","type":"soc","children":[
        {"name":"vram","type":"gpu_memory"},{"name":")json") +
                      range + R"json(","type":"composite"}]}}})json";
    util::StringDiagnostic diagnostic;
    auto loaded = config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(), 1);
    EXPECT_TRUE(loaded.failed());
    EXPECT_THAT(diagnostic.message(), testing::HasSubstr("Range bound out of unsigned long range"));
    util::StringDiagnostic settings_diagnostic;
    auto settings = config::load_execution_thread_settings_from_string(
        json, kEmbeddedSchema, settings_diagnostic.emitter());
    EXPECT_TRUE(settings.failed());
    EXPECT_EQ(settings_diagnostic.message(), diagnostic.message());
  }
}

TEST(ConfigLoaderTest, RelatedReadsPreserveIndependentSettingsAndStorage) {
  config::ConfigParseScope scope;
  util::StringDiagnostic diagnostic;
  auto budget = [](const fb::SimulationConfig *cfg) -> util::FailureOr<uint32_t> {
    return cfg->cpu_thread_budget();
  };
  auto check = [&](const fb::SimulationConfig *cfg) {
    const std::string nested = "\xef\xbb\xbf"
                               R"(/* config */ {
      "config_version":1,"cpu_thread_budget":8,"unknown":0
    } // end)";
    auto parsed = config::with_parsed_simulation_config_json(nested, kEmbeddedSchema,
                                                             diagnostic.emitter(), budget);
    EXPECT_FALSE(parsed.failed());
    if (parsed.succeeded()) {
      EXPECT_EQ(parsed.value(), 8u);
    }
    EXPECT_TRUE(config::with_parsed_simulation_config_json(nested, kEmbeddedSchema,
                                                           diagnostic.emitter(), budget, false)
                    .failed());
    EXPECT_EQ(cfg->cpu_thread_budget(), 4u);
    return util::Result::success();
  };
  EXPECT_TRUE(
      config::with_parsed_simulation_config_json(R"({"config_version":1,"cpu_thread_budget":4})",
                                                 kEmbeddedSchema, diagnostic.emitter(), check)
          .succeeded());
  auto recovered =
      config::with_parsed_simulation_config_json(R"({"config_version":1,"cpu_thread_budget":16})",
                                                 kEmbeddedSchema, diagnostic.emitter(), budget);
  ASSERT_FALSE(recovered.failed());
  EXPECT_EQ(recovered.value(), 16u);
  EXPECT_TRUE(config::with_parsed_simulation_config_json("{}", "invalid schema",
                                                         diagnostic.emitter(), budget)
                  .failed());
}

TEST(ConfigHelperTest, ScopedParserRejectsTrailingObjectsAndSchemaDirectives) {
  config::ConfigParseScope scope;
  util::StringDiagnostic diagnostic;
  const std::string json = R"({"config_version":1,"cpu_thread_budget":4})";
  auto parse = [&](const std::string &input) {
    return config::with_parsed_simulation_config_json(
        input, kEmbeddedSchema, diagnostic.emitter(),
        [](const fb::SimulationConfig *cfg) -> util::FailureOr<uint32_t> {
          return cfg->cpu_thread_budget();
        });
  };
  for (const char *suffix : {" {}", " root_type rocjitsu.fb.StatisticsConfig;"}) {
    SCOPED_TRACE(suffix);
    EXPECT_TRUE(parse(json + suffix).failed());
    auto recovered = parse(json);
    ASSERT_TRUE(recovered.succeeded()) << diagnostic.message();
    EXPECT_EQ(recovered.value(), 4u);
  }
}

TEST(ConfigHelperTest, StrictSectionValidationRestoresSimulationRoot) {
  config::ConfigParseScope scope;
  util::StringDiagnostic diagnostic;
  const std::string valid = R"({"config_version":1,"cpu_thread_budget":8,"unknown":0,
    "arithmetic":{"semantics":"loose"},"statistics":{"enabled":true}})";
  const std::string invalid = R"({"config_version":1,
    "arithmetic":{"semantics":"loose","typo":0},"statistics":{"enabled":true,"typo":0}})";
  for (auto validate :
       {config::validate_arithmetic_config_json, config::validate_statistics_config_json}) {
    for (bool success : {true, false}) {
      EXPECT_EQ(
          validate(success ? valid : invalid, kEmbeddedSchema, diagnostic.emitter()).succeeded(),
          success);
      auto parsed = config::with_parsed_simulation_config_json(
          valid, kEmbeddedSchema, diagnostic.emitter(),
          [](const fb::SimulationConfig *cfg) -> util::FailureOr<uint32_t> {
            return cfg->cpu_thread_budget();
          });
      ASSERT_TRUE(parsed.succeeded()) << diagnostic.message();
      EXPECT_EQ(parsed.value(), 8u);
    }
  }
}

TEST(ConfigLoaderTest, ThreadSettingsRejectInvalidMetadata) {
  const struct {
    const char *json;
    const char *message;
  } cases[] = {
      {R"({"config_version":1,"topology":{}})", "Thread allocation requires vm.arch and topology"},
      {R"({"config_version":1,"vm":{},"topology":{}})",
       "Thread allocation requires vm.arch and topology"},
      {R"({"config_version":1,"vm":{"arch":"cdna3"}})",
       "Thread allocation requires vm.arch and topology"},
      {R"({"config_version":1,"vm":{"arch":"invalid"},"topology":{}})",
       "Invalid vm.arch for thread allocation"},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.json);
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    EXPECT_TRUE(
        config::load_execution_thread_settings_from_string(test.json, kEmbeddedSchema, emit_error)
            .failed());
    EXPECT_EQ(messages, (std::vector<std::string>{test.message}));
    messages.clear();
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, test.json));
    EXPECT_TRUE(
        config::load_execution_thread_settings(file.path(), kEmbeddedSchema, emit_error).failed());
    EXPECT_EQ(messages, (std::vector<std::string>{test.message}));
  }
}

TEST(ConfigLoaderTest, ThreadSettingsRejectTopologyCapacityOverflowBeforeConstruction) {
  const char *children[] = {
      // Multiplied component copies exceed uint32 before entering the child.
      R"([{"name":"part[0:65536]","children":[{"name":"cu[0:65536]","type":"compute_unit"}]}])",
      // Each subtree fits, but their accumulated XCD count overflows.
      R"([{"name":"part[0:65535]","children":[{"name":"xcd[0:65535]","type":"xcd"}]},
          {"name":"xcd[0:131071]","type":"xcd"}])",
      // Shader-engine CU demand must be checked before accumulating it.
      R"([{"name":"cp","type":"command_processor"},
          {"name":"se[0:65535]","type":"shader_engine","children":[
            {"name":"cu[0:65535]","type":"compute_unit"}]},
          {"name":"se","type":"shader_engine","children":[
            {"name":"cu[0:131071]","type":"compute_unit"}]}])",
      // Individual dispatch demands fit, but the shared pool demand overflows.
      R"([{"name":"a[0:65536]","children":[{"name":"cp","type":"command_processor"},
            {"name":"cu[0:32769]","type":"compute_unit"}]},
          {"name":"b[0:65536]","children":[{"name":"cp","type":"command_processor"},
            {"name":"cu[0:32769]","type":"compute_unit"}]}])",
  };
  for (const char *components : children) {
    SCOPED_TRACE(components);
    const auto json = std::string(R"({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
      "root":{"name":"soc","type":"soc","children":)") +
                      components + "}}}";
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    EXPECT_TRUE(
        config::load_execution_thread_settings_from_string(json, kEmbeddedSchema, emit_error)
            .failed());
    const std::vector<std::string> expected{"Topology execution capacity exceeds uint32 range"};
    EXPECT_EQ(messages, expected);
    messages.clear();
    // No resources or simulator components may be built for these dimensions.
    EXPECT_TRUE(config::load_config_from_string(json, kEmbeddedSchema, emit_error, 1).failed());
    EXPECT_EQ(messages, expected);
    messages.clear();
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, json));
    EXPECT_TRUE(config::validate_config(file.path(), kEmbeddedSchema, emit_error).failed());
    EXPECT_EQ(messages, expected);
  }
}

TEST(ConfigLoaderTest, ThreadSettingsRejectTotalXcdOverflow) {
  const char *json = R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{"num_gpus":2,"device":{
    "gpu_id":1250,"unique_id":1250,"num_sdma_engines":0}}},"topology":{
    "root":{"name":"soc","type":"soc","children":[
      {"name":"part[0:65536]","children":[{"name":"xcd[0:32768]","type":"xcd"}]}]}}})";
  std::vector<std::string> messages;
  auto sink = [&](std::string_view message) { messages.emplace_back(message); };
  util::DiagnosticEmitter emit_error(sink);
  EXPECT_TRUE(config::load_execution_thread_settings_from_string(json, kEmbeddedSchema, emit_error)
                  .failed());
  const std::vector<std::string> expected{"Total XCD count exceeds uint32 range"};
  EXPECT_EQ(messages, expected);
  messages.clear();
  EXPECT_TRUE(config::load_config_from_string(json, kEmbeddedSchema, emit_error, 1).failed());
  EXPECT_EQ(messages, expected);
}

TEST(ConfigExpressionTest, ComponentRangesPreserveHalfOpenAndEmptySemantics) {
  const std::string json = R"json({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
    "root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"part[4294967294:4294967295]","type":"composite"},
      {"name":"empty[2:1]","type":"composite"},
      {"name":"wrapped[4294967296:4294967297]","type":"composite"}]}}})json";
  util::StringDiagnostic diagnostic;
  auto loaded = config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(), 1);
  ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
  const auto &children = loaded.value().build_result.root->children();
  ASSERT_EQ(children.size(), 3u);
  EXPECT_EQ(children[1]->name(), "part4294967294");
  // Preserve the old stoul-to-uint32_t narrowing: 4294967296 becomes component 0.
  EXPECT_EQ(children.back()->name(), "wrapped0");
}

TEST(ConfigExpressionTest, ComponentRangesExpandOnlyMatchingNames) {
  const std::string json = R"json({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
    "root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"[1:3]x"},{"name":"_s1[01:02][2:4]"},
      {"name":"a-b[0:2]"},{"name":"x[:2]"},{"name":"x[1:]"},
      {"name":"x[18446744073709551616:y]"},{"name":"x[0:2]\n"}]}}})json";
  util::StringDiagnostic diagnostic;
  auto loaded = config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(), 1);
  ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
  std::vector<std::string> names;
  for (const auto &child : loaded.value().build_result.root->children()) {
    names.push_back(child->name());
  }
  EXPECT_THAT(names, testing::ElementsAre("vram", "1x", "2x", "_s11[2:4]", "a-b[0:2]", "x[:2]",
                                          "x[1:]", "x[18446744073709551616:y]", "x[0:2]\n"));
}

constexpr std::string_view kSystemGraphManifest = R"({
  "nodes":[
    {"id":"tray0","gpus":[
      {"id":"g2","gpu_id":202,"unique_id":3002,"location_id":768,"drm_render_minor":128}
    ]},
    {"id":"tray7","gpus":[
      {"id":"g5","gpu_id":505,"unique_id":3005,"location_id":1024,"drm_render_minor":129},
      {"id":"g9","gpu_id":909,"unique_id":3009,"location_id":1280,"drm_render_minor":130}
    ]}
  ],
  "endpoints":[
    {"id":"e2","kind":"gpu","gpu":"g2"},
    {"id":"e5","kind":"gpu","gpu":"g5"},
    {"id":"e9","kind":"gpu","gpu":"g9"},
    {"id":"sw","kind":"switch"},
    {"id":"n0","kind":"network","node":"tray0"},
    {"id":"n7","kind":"network","node":"tray7"}
  ],
  "links":[
    {"src":"e2","dst":"sw","link_class":"scale_up"},
    {"src":"e5","dst":"sw","link_class":"scale_up"},
    {"src":"e9","dst":"sw","link_class":"scale_up"},
    {"src":"n0","dst":"n7","link_class":"net"}
  ],
  "coherence_domains":[{"id":"local7","gpus":["g5","g9"]}]
})";

[[nodiscard]] testing::AssertionResult local_switch_manifest(std::string &manifest) {
  manifest.assign(kSystemGraphManifest);
  if (!replace_exactly_once(manifest, R"({"src":"e2","dst":"sw","link_class":"scale_up"},)", "")) {
    return testing::AssertionFailure() << "local switch test route was not isolated";
  }
  return testing::AssertionSuccess();
}

[[nodiscard]] testing::AssertionResult system_graph_thread_test_config(std::string &json) {
  json = system_graph_test_config(kSystemGraphManifest);
  const bool topology_replaced =
      replace_exactly_once(json, R"("topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"}]}})",
                           R"("topology":{"root":{"name":"soc","type":"soc","children":[
        {"name":"vram","type":"gpu_memory"},
        {"name":"xcd0","type":"xcd","children":[
          {"name":"l2","type":"l2_cache"},
          {"name":"cp","type":"command_processor"},
          {"name":"se0","type":"shader_engine","children":[
            {"name":"cu[0:4]","type":"compute_unit"}]}]}]}})");
  if (!topology_replaced) {
    return testing::AssertionFailure() << "system graph test topology was not replaced";
  }
  const bool budget_replaced = replace_exactly_once(json, R"("system":)",
                                                    R"("cpu_thread_budget":3,"thread_allocations":[
        {"num_threads":1,"cpu_dispatch_threads":2,"async_helper_threads":0},
        {"num_threads":1,"cpu_dispatch_threads":3,"async_helper_threads":0}],"system":)");
  if (!budget_replaced) {
    return testing::AssertionFailure() << "system graph test budget was not added";
  }
  return testing::AssertionSuccess();
}

TEST(SystemGraphTest, ValidatesAndSelectsUnevenNodesWithoutBuilding) {
  util::StringDiagnostic diagnostic;
  config::SystemGraph graph;
  ASSERT_TRUE(load_system_graph_from_string_valid(
      graph, system_graph_test_config(kSystemGraphManifest), rocjitsu::kEmbeddedSchema));
  ASSERT_TRUE(graph.explicit_manifest);
  ASSERT_EQ(graph.nodes.size(), 2u);
  EXPECT_EQ(graph.links.size(), 4u);
  EXPECT_EQ(graph.coherence_domains.size(), 1u);
  auto maybe_projection1 = graph.local_gpus(diagnostic.emitter(), "tray0");
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  const auto tray0 = maybe_projection1.value();
  ASSERT_EQ(tray0.size(), 1u);
  EXPECT_EQ(tray0[0].id, "g2");
  EXPECT_EQ(tray0[0].device.gpu_id, 202u);
  auto maybe_projection2 = graph.local_gpus(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection2.succeeded()) << diagnostic.message();
  const auto tray7 = maybe_projection2.value();
  ASSERT_EQ(tray7.size(), 2u);
  EXPECT_EQ(tray7[0].id, "g5");
  EXPECT_EQ(tray7[1].id, "g9");
  EXPECT_EQ(tray7[1].device.location_id, 1280u);
}

TEST(SystemGraphTest, SelectionAndProjectionsReportOneFailure) {
  config::SystemGraph graph;
  graph.nodes.push_back({"tray0", {}});
  graph.nodes.push_back({"tray7", {}});
  for (std::string_view node_id : {std::string_view{}, std::string_view{"missing"}}) {
    const std::string expected =
        node_id.empty() ? "requires a local node ID" : "unknown local node ID";
    for (int operation = 0; operation != 3; ++operation) {
      SCOPED_TRACE(operation);
      SCOPED_TRACE(node_id);
      std::vector<std::string> messages;
      auto sink = [&](std::string_view message) { messages.emplace_back(message); };
      util::DiagnosticEmitter emit_error(sink);
      if (operation == 0) {
        EXPECT_TRUE(graph.select_node(emit_error, node_id).failed());
      } else if (operation == 1) {
        EXPECT_TRUE(graph.local_gpus(emit_error, node_id).failed());
      } else {
        EXPECT_TRUE(graph.local_peer_routes(emit_error, node_id).failed());
      }
      ASSERT_EQ(messages.size(), 1u);
      EXPECT_THAT(messages.front(), testing::HasSubstr(expected));
    }
  }
  util::StringDiagnostic diagnostic;
  const auto selected = graph.select_node(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(selected.succeeded()) << diagnostic.message();
  EXPECT_EQ(selected.value(), &graph.nodes[1]);
  EXPECT_TRUE(diagnostic.message().empty());

  config::SystemGraph empty;
  EXPECT_TRUE(empty.select_node(diagnostic.emitter()).failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("requires a local node ID"));
}

TEST(SystemGraphTest, MissingSimulationConfigReportsOneFailure) {
  std::vector<std::string> messages;
  auto sink = [&](std::string_view message) { messages.emplace_back(message); };
  const auto graph = config::system_graph_from_fb(nullptr, util::DiagnosticEmitter(sink));
  EXPECT_TRUE(graph.failed());
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_THAT(messages.front(), testing::HasSubstr("missing simulation config"));
}

TEST(SystemGraphTest, DeviceIdentityRequiresSelectedManifestNode) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, system_graph_test_config(kSystemGraphManifest)));
  std::vector<std::string> messages;
  auto sink = [&](std::string_view message) { messages.emplace_back(message); };
  const auto identity = config::load_device_identity(file.path(), rocjitsu::kEmbeddedSchema,
                                                     util::DiagnosticEmitter(sink));
  EXPECT_TRUE(identity.failed());
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_THAT(messages.front(),
              testing::HasSubstr("system device identity requires a selected local node"));
}

TEST(SystemGraphTest, InfinityFabricProjectsOnlyLocalGpuRoutes) {
  util::StringDiagnostic diagnostic;
  std::string manifest;
  ASSERT_TRUE(local_switch_manifest(manifest));
  for (const char *endpoint : {"e5", "e9"}) {
    const std::string scale_up =
        std::string("\"src\":\"") + endpoint + "\",\"dst\":\"sw\",\"link_class\":\"scale_up\"";
    const std::string infinity_fabric = std::string("\"src\":\"") + endpoint +
                                        "\",\"dst\":\"sw\",\"link_class\":\"infinity_fabric\"";
    ASSERT_TRUE(replace_exactly_once(manifest, scale_up, infinity_fabric));
  }
  config::SystemGraph graph;
  ASSERT_TRUE(load_system_graph_from_string_valid(graph, system_graph_test_config(manifest),
                                                  rocjitsu::kEmbeddedSchema));
  EXPECT_EQ(graph.links.size(), 3u);
  auto maybe_projection1 = graph.local_peer_routes(diagnostic.emitter(), "tray0");
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection1.value().routes().empty());
  auto maybe_projection2 = graph.local_peer_routes(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection2.succeeded()) << diagnostic.message();
  const auto projection = maybe_projection2.value();
  ASSERT_EQ(projection.routes().size(), 1u);
  EXPECT_EQ(projection.routes()[0].hop_classes,
            (std::vector<config::SystemLinkClass>{config::SystemLinkClass::InfinityFabric,
                                                  config::SystemLinkClass::InfinityFabric}));
  EXPECT_EQ(projection.routes()[0].endpoints, (std::vector<std::string>{"e5", "sw", "e9"}));

  std::string mixed_manifest;
  ASSERT_TRUE(local_switch_manifest(mixed_manifest));
  ASSERT_TRUE(replace_exactly_once(mixed_manifest,
                                   R"({"src":"e5","dst":"sw","link_class":"scale_up"})",
                                   R"({"src":"e5","dst":"sw","link_class":"infinity_fabric"})"));
  config::SystemGraph mixed;
  ASSERT_TRUE(load_system_graph_from_string_valid(mixed, system_graph_test_config(mixed_manifest),
                                                  rocjitsu::kEmbeddedSchema));
  auto maybe_projection3 = mixed.local_peer_routes(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection3.succeeded()) << diagnostic.message();
  const auto mixed_routes = maybe_projection3.value();
  ASSERT_EQ(mixed_routes.routes().size(), 1u);
  EXPECT_EQ(mixed_routes.routes()[0].endpoints, (std::vector<std::string>{"e5", "sw", "e9"}));
  EXPECT_EQ(mixed_routes.routes()[0].hop_classes,
            (std::vector<config::SystemLinkClass>{config::SystemLinkClass::InfinityFabric,
                                                  config::SystemLinkClass::ScaleUp}));

  std::string network_as_fabric = manifest;
  ASSERT_TRUE(replace_exactly_once(network_as_fabric,
                                   R"({"src":"n0","dst":"n7","link_class":"net"})",
                                   R"({"src":"n0","dst":"n7","link_class":"infinity_fabric"})"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_system_graph_from_string(system_graph_test_config(network_as_fabric),
                                                        rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(),
                testing::HasSubstr("Infinity Fabric link has a network endpoint"));
  }
}

TEST(SystemGraphTest, PeerRouteProjectionRequiresExplicitLocalSwitchPath) {
  util::StringDiagnostic diagnostic;
  config::SystemGraph shared;
  ASSERT_TRUE(load_system_graph_from_string_valid(
      shared, system_graph_test_config(kSystemGraphManifest), rocjitsu::kEmbeddedSchema));
  auto maybe_projection1 = shared.local_peer_routes(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection1.value().routes().empty());

  std::string remote_branch;
  ASSERT_TRUE(local_switch_manifest(remote_branch));
  ASSERT_TRUE(replace_exactly_once(remote_branch, R"({"id":"sw","kind":"switch"},)",
                                   R"({"id":"sw","kind":"switch"},
    {"id":"sw2","kind":"switch"},)"));
  ASSERT_TRUE(replace_exactly_once(remote_branch,
                                   R"({"src":"e9","dst":"sw","link_class":"scale_up"},)",
                                   R"({"src":"e9","dst":"sw","link_class":"scale_up"},
    {"src":"sw","dst":"sw2","link_class":"scale_up"},
    {"src":"e2","dst":"sw2","link_class":"scale_up"},)"));
  config::SystemGraph tainted;
  ASSERT_TRUE(load_system_graph_from_string_valid(tainted, system_graph_test_config(remote_branch),
                                                  rocjitsu::kEmbeddedSchema));
  auto maybe_projection2 = tainted.local_peer_routes(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection2.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection2.value().routes().empty());

  config::SystemGraph legacy;

  ASSERT_TRUE(load_system_graph_valid(legacy, CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_4gpu.json",
                                      rocjitsu::kEmbeddedSchema));
  ASSERT_EQ(legacy.links.size(), 6u);
  auto maybe_projection3 = legacy.local_peer_routes(diagnostic.emitter());
  ASSERT_TRUE(maybe_projection3.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection3.value().routes().empty());

  config::SystemPeerRouteProjection projection;
  {
    config::SystemGraph graph;
    std::string fixture_json;
    ASSERT_TRUE(local_switch_manifest(fixture_json));
    ASSERT_TRUE(load_system_graph_from_string_valid(graph, system_graph_test_config(fixture_json),
                                                    rocjitsu::kEmbeddedSchema));
    auto maybe_projection4 = graph.local_peer_routes(diagnostic.emitter(), "tray7");
    ASSERT_TRUE(maybe_projection4.succeeded()) << diagnostic.message();
    projection = maybe_projection4.value();
    auto maybe_projection5 = graph.local_peer_routes(diagnostic.emitter(), "tray0");
    ASSERT_TRUE(maybe_projection5.succeeded()) << diagnostic.message();
    EXPECT_TRUE(maybe_projection5.value().routes().empty());
  }
  EXPECT_EQ(projection.node_id(), "tray7");
  ASSERT_EQ(projection.routes().size(), 1u);
  const auto &route = projection.routes().front();
  EXPECT_EQ(route.source_gpu, "g5");
  EXPECT_EQ(route.target_gpu, "g9");
  EXPECT_EQ(route.source_gpu_id, 505u);
  EXPECT_EQ(route.target_gpu_id, 909u);
  EXPECT_EQ(route.endpoints, (std::vector<std::string>{"e5", "sw", "e9"}));
}

TEST(SystemGraphTest, PeerRouteProjectionOmitsAbsentAndAmbiguousPaths) {
  util::StringDiagnostic diagnostic;
  std::string absent;
  ASSERT_TRUE(local_switch_manifest(absent));
  ASSERT_TRUE(
      replace_exactly_once(absent, R"({"src":"e9","dst":"sw","link_class":"scale_up"},)", ""));
  config::SystemGraph no_path;
  ASSERT_TRUE(load_system_graph_from_string_valid(no_path, system_graph_test_config(absent),
                                                  rocjitsu::kEmbeddedSchema));
  auto maybe_projection1 = no_path.local_peer_routes(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection1.value().routes().empty());

  std::string alternate;
  ASSERT_TRUE(local_switch_manifest(alternate));
  ASSERT_TRUE(replace_exactly_once(alternate, R"({"id":"sw","kind":"switch"},)",
                                   R"({"id":"sw","kind":"switch"},
    {"id":"sw2","kind":"switch"},
    {"id":"sw3","kind":"switch"},)"));
  ASSERT_TRUE(replace_exactly_once(alternate, R"({"src":"e9","dst":"sw","link_class":"scale_up"},)",
                                   R"({"src":"e9","dst":"sw","link_class":"scale_up"},
    {"src":"e5","dst":"sw2","link_class":"scale_up"},
    {"src":"sw2","dst":"sw3","link_class":"scale_up"},
    {"src":"sw3","dst":"e9","link_class":"scale_up"},)"));
  config::SystemGraph two_paths;
  ASSERT_TRUE(load_system_graph_from_string_valid(two_paths, system_graph_test_config(alternate),
                                                  rocjitsu::kEmbeddedSchema));
  auto maybe_projection2 = two_paths.local_peer_routes(diagnostic.emitter(), "tray7");
  ASSERT_TRUE(maybe_projection2.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection2.value().routes().empty());
}

TEST(SystemGraphTest, PeerRouteProjectionNeverUsesGpuTransit) {
  util::StringDiagnostic diagnostic;
  constexpr std::string_view manifest = R"({
    "nodes":[{"id":"local","gpus":[
      {"id":"a","gpu_id":101,"unique_id":1001,"location_id":768,"drm_render_minor":128},
      {"id":"b","gpu_id":102,"unique_id":1002,"location_id":1024,"drm_render_minor":129},
      {"id":"c","gpu_id":103,"unique_id":1003,"location_id":1280,"drm_render_minor":130}
    ]}],
    "endpoints":[
      {"id":"ea","kind":"gpu","gpu":"a"},
      {"id":"eb","kind":"gpu","gpu":"b"},
      {"id":"ec","kind":"gpu","gpu":"c"}
    ],
    "links":[
      {"src":"ea","dst":"eb","link_class":"scale_up"},
      {"src":"eb","dst":"ec","link_class":"scale_up"}
    ]
  })";
  config::SystemGraph graph;
  ASSERT_TRUE(load_system_graph_from_string_valid(graph, system_graph_test_config(manifest),
                                                  rocjitsu::kEmbeddedSchema));
  auto maybe_projection1 = graph.local_peer_routes(diagnostic.emitter());
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  const auto routes = maybe_projection1.value();
  ASSERT_EQ(routes.routes().size(), 2u);
  EXPECT_EQ(routes.routes()[0].endpoints, (std::vector<std::string>{"ea", "eb"}));
  EXPECT_EQ(routes.routes()[1].endpoints, (std::vector<std::string>{"eb", "ec"}));
  EXPECT_EQ(routes.routes()[0].source_gpu, "a");
  EXPECT_EQ(routes.routes()[1].target_gpu, "c");
}

TEST(SystemGraphTest, PeerRouteProjectionBoundsSynchronousHopDepth) {
  util::StringDiagnostic diagnostic;
  const auto switch_chain = [](size_t endpoint_count) {
    std::string manifest = R"({
      "nodes":[{"id":"local","gpus":[
        {"id":"a","gpu_id":101,"unique_id":1001,"location_id":768,"drm_render_minor":128},
        {"id":"b","gpu_id":102,"unique_id":1002,"location_id":1024,"drm_render_minor":129}
      ]}],
      "endpoints":[
        {"id":"ea","kind":"gpu","gpu":"a"},
        {"id":"eb","kind":"gpu","gpu":"b"})";
    std::vector<std::string> path{"ea"};
    for (size_t i = 0; i < endpoint_count - 2; ++i) {
      const std::string switch_id = "sw" + std::to_string(i);
      manifest += R"(,{"id":")" + switch_id + R"(","kind":"switch"})";
      path.push_back(switch_id);
    }
    path.push_back("eb");
    manifest += R"(],"links":[)";
    for (size_t i = 1; i < path.size(); ++i) {
      if (i != 1) {
        manifest += ',';
      }
      manifest +=
          R"({"src":")" + path[i - 1] + R"(","dst":")" + path[i] + R"(","link_class":"scale_up"})";
    }
    return manifest + "]}";
  };

  config::SystemGraph at_limit;

  ASSERT_TRUE(load_system_graph_from_string_valid(
      at_limit, system_graph_test_config(switch_chain(config::kMaxPeerRouteEndpoints)),
      rocjitsu::kEmbeddedSchema));
  auto maybe_projection1 = at_limit.local_peer_routes(diagnostic.emitter());
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  const auto allowed = maybe_projection1.value();
  ASSERT_EQ(allowed.routes().size(), 1u);
  ASSERT_EQ(allowed.routes()[0].endpoints.size(), config::kMaxPeerRouteEndpoints);
  EXPECT_EQ(allowed.routes()[0].endpoints.front(), "ea");
  EXPECT_EQ(allowed.routes()[0].endpoints.back(), "eb");

  config::SystemGraph over_limit;

  ASSERT_TRUE(load_system_graph_from_string_valid(
      over_limit, system_graph_test_config(switch_chain(config::kMaxPeerRouteEndpoints + 1)),
      rocjitsu::kEmbeddedSchema));
  auto maybe_projection2 = over_limit.local_peer_routes(diagnostic.emitter());
  ASSERT_TRUE(maybe_projection2.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection2.value().routes().empty());
}

TEST(SystemGraphTest, RejectsInvalidIdentityAndReferences) {
  struct InvalidCase {
    std::string_view from;
    std::string_view to;
    std::string_view diagnostic;
  };
  const std::array cases = {
      InvalidCase{R"({"id":"tray7","gpus":)", R"({"id":"tray0","gpus":)",
                  "duplicate system node id"},
      InvalidCase{R"({"id":"tray7","gpus":)", R"({"id":"","gpus":)",
                  "system.nodes[].id must be nonempty"},
      InvalidCase{R"({"id":"g9","gpu_id":)", R"({"id":"g5","gpu_id":)",
                  "duplicate system GPU instance id"},
      InvalidCase{R"("gpu_id":909)", R"("gpu_id":505)", "missing or duplicate KFD GPU ID"},
      InvalidCase{R"("gpu_id":909)", R"("gpu_id":0)", "missing or duplicate KFD GPU ID"},
      InvalidCase{R"("unique_id":3009)", R"("unique_id":3005)", "duplicate system GPU unique ID"},
      InvalidCase{R"("unique_id":3002)", R"("unique_id":3005)", "duplicate system GPU unique ID"},
      InvalidCase{R"("unique_id":3009)", R"("unique_id":0)",
                  "system GPU instance has no unique ID"},
      InvalidCase{R"("location_id":1280)", R"("location_id":1024)",
                  "missing or duplicate PCI location"},
      InvalidCase{R"("location_id":1280)", R"("location_id":0)",
                  "missing or duplicate PCI location"},
      InvalidCase{R"("drm_render_minor":130)", R"("drm_render_minor":129)",
                  "invalid or duplicate DRM render minor"},
      InvalidCase{R"("drm_render_minor":130)", R"("drm_render_minor":127)",
                  "invalid or duplicate DRM render minor"},
      InvalidCase{R"({"src":"e9","dst":"sw")", R"({"src":"missing","dst":"sw")",
                  "invalid system link"},
      InvalidCase{R"({"src":"e9","dst":"sw")", R"({"src":"e9","dst":"e9")", "invalid system link"},
      InvalidCase{R"({"src":"e9","dst":"sw")", R"({"src":"e5","dst":"sw")",
                  "duplicate system link"},
      InvalidCase{R"({"src":"e9","dst":"sw")", R"({"src":"","dst":"sw")",
                  "system.links[].src must be nonempty"},
      InvalidCase{R"("gpus":["g5","g9"])", R"("gpus":["g5","missing"])",
                  "unknown or repeated coherence-domain GPU"},
      InvalidCase{R"("gpus":["g5","g9"])", R"("gpus":["g5","g5"])",
                  "unknown or repeated coherence-domain GPU"},
      InvalidCase{R"("gpus":["g5","g9"])", R"("gpus":["g5","g2"])",
                  "coherence domain spans system nodes"},
      InvalidCase{R"("gpus":["g5","g9"])", R"("gpus":[])", "coherence domain has no GPUs"},
      InvalidCase{R"("gpus":["g5","g9"])", R"("gpus":["g5",""])",
                  "coherence domain GPU must be nonempty"},
      InvalidCase{R"({"id":"g2","gpu_id":)", R"({"gpu_id":)",
                  "system.nodes[].gpus[].id must be nonempty"},
      InvalidCase{R"({"id":"g2","gpu_id":)", R"({"id":"g2","profile":"other","gpu_id":)",
                  "unsupported GPU profile"},
      InvalidCase{R"({"id":"sw","kind":"switch"})", R"({"id":"e2","kind":"switch"})",
                  "duplicate system endpoint id"},
      InvalidCase{R"({"id":"sw","kind":"switch"})", R"({"id":"","kind":"switch"})",
                  "system.endpoints[].id must be nonempty"},
      InvalidCase{R"({"id":"sw","kind":"switch"})", R"({"id":"sw","kind":"switch","node":"tray0"})",
                  "switch endpoint cannot name a GPU or node"},
      InvalidCase{R"("kind":"gpu","gpu":"g2")", R"("kind":"gpu","gpu":"missing")",
                  "invalid GPU endpoint"},
      InvalidCase{R"("kind":"gpu","gpu":"g2")", R"("kind":"gpu","gpu":"")",
                  "GPU endpoint gpu must be nonempty"},
      InvalidCase{R"("kind":"network","node":"tray0")", R"("kind":"network","node":"missing")",
                  "invalid network endpoint"},
      InvalidCase{R"("kind":"network","node":"tray0")", R"("kind":"network","node":"")",
                  "network endpoint node must be nonempty"},
      InvalidCase{R"("src":"n0","dst":"n7","link_class":"net")",
                  R"("src":"n0","dst":"n7","link_class":"scale_up")",
                  "scale-up link has a network endpoint"},
      InvalidCase{R"("src":"n0","dst":"n7","link_class":"net")",
                  R"("src":"n0","dst":"sw","link_class":"net")",
                  "NET link must join different system nodes"},
      InvalidCase{R"("id":"local7","gpus")", R"("id":"","gpus")",
                  "system.coherence_domains[].id must be nonempty"},
  };
  for (const auto &[from, to, expected] : cases) {
    SCOPED_TRACE(from);
    SCOPED_TRACE(to);
    std::string manifest(kSystemGraphManifest);
    ASSERT_TRUE(replace_exactly_once(manifest, from, to));
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    const auto result = config::load_system_graph_from_string(system_graph_test_config(manifest),
                                                              rocjitsu::kEmbeddedSchema,
                                                              util::DiagnosticEmitter(sink));
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr(expected));
  }
}

TEST(SystemGraphTest, RejectsAmbiguousLegacyReplicationAndUnselectedConstruction) {
  std::string json = system_graph_test_config(kSystemGraphManifest);
  EXPECT_TRUE(
      replace_exactly_once(json, R"("gpu":{"device":)", R"("gpu":{"num_gpus":2,"device":)"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result =
        config::load_system_graph_from_string(json, rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(),
                testing::HasSubstr("system cannot be combined with vm.gpu.num_gpus replication"));
  }

  json = system_graph_test_config(kSystemGraphManifest);
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_config_from_string(json, rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr("multi-node system requires a local node ID"));
  }
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_execution_thread_settings_from_string(
        json, rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr("multi-node system requires a local node ID"));
  }

  json = system_graph_test_config(kSystemGraphManifest);
  EXPECT_TRUE(
      replace_exactly_once(json, R"("system":)", R"("dbt_guest":{"enabled":true},"system":)"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result =
        config::load_system_graph_from_string(json, rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(),
                testing::HasSubstr("system cannot be combined with dbt_guest mode"));
  }
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, json));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(config::load_dbt_guest_config_from_file(file.path(), diagnostic.emitter()).failed());
  EXPECT_EQ(diagnostic.message(), "system cannot be combined with dbt_guest mode");
}

TEST(SystemGraphTest, RejectsManifestWithNonGpuTopologyRoot) {
  std::string json = system_graph_test_config(kSystemGraphManifest);
  ASSERT_TRUE(replace_exactly_once(json, R"("type":"soc")", R"("type":"composite")"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_config_from_string_for_node(json, rocjitsu::kEmbeddedSchema, "tray7",
                                                           emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr("system topology root must be an SoC"));
  }
}

TEST(SystemGraphTest, KeepsLegacyUnknownFieldsButRejectsManifestTypos) {
  config::SystemGraph legacy;
  ASSERT_TRUE(load_system_graph_from_string_valid(
      legacy, R"({"config_version":1,"future_field":1,"vm":{"arch":"cdna5"}})",
      rocjitsu::kEmbeddedSchema));
  EXPECT_FALSE(legacy.explicit_manifest);

  std::string manifest(kSystemGraphManifest);
  ASSERT_TRUE(replace_exactly_once(manifest, R"({"id":"sw","kind":"switch"})",
                                   R"({"id":"sw","kind":"switch","typo":1})"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_system_graph_from_string(system_graph_test_config(manifest),
                                                        rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr("unknown field: typo"));
  }
}

TEST(SystemGraphTest, ExpandsLegacyFourGpuIdentity) {
  util::StringDiagnostic diagnostic;
  config::SystemGraph graph;
  ASSERT_TRUE(load_system_graph_valid(graph, CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_4gpu.json",
                                      rocjitsu::kEmbeddedSchema));
  EXPECT_FALSE(graph.explicit_manifest);
  ASSERT_EQ(graph.nodes.size(), 1u);
  auto maybe_projection1 = graph.local_gpus(diagnostic.emitter());
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  const auto gpus = maybe_projection1.value();
  ASSERT_EQ(gpus.size(), 4u);
  EXPECT_EQ(gpus.front().device.gpu_id, 1250u);
  EXPECT_EQ(gpus.back().device.gpu_id, 1253u);
  EXPECT_EQ(gpus.back().device.location_id, 0x0600u);
  EXPECT_EQ(gpus.back().device.drm_render_minor, 131u);
  EXPECT_EQ(graph.links.size(), 6u);
}

TEST(SystemGraphTest, ProjectsFourGpuScaleUpSchematic) {
  const std::string path = CONFIG_DIR_PATH + "/gfx1250_mi455x_4gpu_scaleup.json";
  config::SystemGraph graph;
  ASSERT_TRUE(load_system_graph_valid(graph, path, rocjitsu::kEmbeddedSchema));
  ASSERT_TRUE(graph.explicit_manifest);
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].id, "node0");
  ASSERT_EQ(graph.endpoints.size(), 5u);
  ASSERT_EQ(graph.links.size(), 4u);
  ASSERT_EQ(graph.coherence_domains.size(), 1u);
  EXPECT_EQ(graph.coherence_domains[0].id, "node0_candidate");
  EXPECT_EQ(graph.coherence_domains[0].gpus, (std::vector<std::string>{"g0", "g1", "g2", "g3"}));

  util::StringDiagnostic graph_diagnostic;
  const auto gpus_result = graph.local_gpus(graph_diagnostic.emitter());
  ASSERT_TRUE(gpus_result.succeeded()) << graph_diagnostic.message();
  const auto gpus = gpus_result.value();
  ASSERT_EQ(gpus.size(), 4u);
  for (size_t i = 0; i < gpus.size(); ++i) {
    SCOPED_TRACE(i);
    const auto index = std::to_string(i);
    EXPECT_EQ(gpus[i].id, "g" + index);
    EXPECT_EQ(gpus[i].profile, "vm");
    EXPECT_EQ(gpus[i].device.gpu_id, 1250u + i);
    EXPECT_EQ(gpus[i].device.unique_id, 1250u + i);
    EXPECT_EQ(gpus[i].device.location_id, 0x0300u + (i << 8));
    EXPECT_EQ(gpus[i].device.drm_render_minor, 128u + i);
    EXPECT_EQ(graph.endpoints[i].id, "e" + index);
    EXPECT_EQ(graph.endpoints[i].kind, config::SystemEndpointKind::Gpu);
    EXPECT_EQ(graph.endpoints[i].gpu, gpus[i].id);
    EXPECT_EQ(graph.links[i].src, graph.endpoints[i].id);
    EXPECT_EQ(graph.links[i].dst, "switch");
    EXPECT_EQ(graph.links[i].link_class, config::SystemLinkClass::ScaleUp);
  }
  EXPECT_EQ(graph.endpoints[4].id, "switch");
  EXPECT_EQ(graph.endpoints[4].kind, config::SystemEndpointKind::Switch);

  const auto projection_result = graph.local_peer_routes(graph_diagnostic.emitter());
  ASSERT_TRUE(projection_result.succeeded()) << graph_diagnostic.message();
  const auto &projection = projection_result.value();
  EXPECT_EQ(projection.node_id(), "node0");
  ASSERT_EQ(projection.routes().size(), 6u);
  size_t directed_checks = 0;
  for (size_t source = 0; source < gpus.size(); ++source) {
    for (size_t target = 0; target < gpus.size(); ++target) {
      if (source == target) {
        continue;
      }
      SCOPED_TRACE(std::to_string(source) + " -> " + std::to_string(target));
      const auto &source_name = gpus[source].id;
      const auto &target_name = gpus[target].id;
      const auto route = std::find_if(
          projection.routes().begin(), projection.routes().end(),
          [&](const config::SystemPeerRoute &candidate) {
            return (candidate.source_gpu == source_name && candidate.target_gpu == target_name) ||
                   (candidate.source_gpu == target_name && candidate.target_gpu == source_name);
          });
      ASSERT_NE(route, projection.routes().end());
      const bool route_starts_at_source = route->source_gpu == source_name;
      EXPECT_EQ(route->source_gpu_id, gpus[route_starts_at_source ? source : target].device.gpu_id);
      EXPECT_EQ(route->target_gpu_id, gpus[route_starts_at_source ? target : source].device.gpu_id);
      auto directed_path = route->endpoints;
      if (!route_starts_at_source) {
        std::reverse(directed_path.begin(), directed_path.end());
      }
      EXPECT_EQ(directed_path, (std::vector<std::string>{"e" + std::to_string(source), "switch",
                                                         "e" + std::to_string(target)}));
      for (size_t hop = 1; hop < directed_path.size(); ++hop) {
        EXPECT_TRUE(std::any_of(
            graph.links.begin(), graph.links.end(), [&](const config::SystemLink &link) {
              return link.link_class == config::SystemLinkClass::ScaleUp &&
                     ((link.src == directed_path[hop - 1] && link.dst == directed_path[hop]) ||
                      (link.dst == directed_path[hop - 1] && link.src == directed_path[hop]));
            }));
      }
      ++directed_checks;
    }
  }
  EXPECT_EQ(directed_checks, 12u);

  util::StringDiagnostic load_diagnostic;
  auto loaded_result =
      config::load_config(path, rocjitsu::kEmbeddedSchema, load_diagnostic.emitter());
  ASSERT_TRUE(loaded_result.succeeded()) << load_diagnostic.message();
  const auto &loaded = loaded_result.value();
  EXPECT_EQ(loaded.local_node_id, "node0");
  EXPECT_EQ(loaded.num_gpus, 4u);
  constexpr uint64_t kGuestVramApertureBytes = 1ULL << 30;
  EXPECT_EQ(loaded.pci.vram_aperture_bytes, kGuestVramApertureBytes);
  ASSERT_EQ(loaded.devices.size(), 4u);
  for (size_t i = 0; i < loaded.devices.size(); ++i) {
    EXPECT_EQ(loaded.devices[i].gpu_id, gpus[i].device.gpu_id);
    EXPECT_EQ(loaded.devices[i].unique_id, gpus[i].device.unique_id);
    EXPECT_EQ(loaded.devices[i].drm_render_minor, gpus[i].device.drm_render_minor);
    EXPECT_EQ(loaded.global_to_local_ordinals.at(gpus[i].id), i);
    const auto pci_spec = rocjitsu::gpu_pci_spec_from_config(loaded.devices[i], loaded.pci);
    EXPECT_EQ(pci_spec.vram_aperture_bytes, kGuestVramApertureBytes);
  }
  std::string source;
  ASSERT_TRUE(read_config_file_valid(source, path));
  EXPECT_THAT(source, testing::Not(testing::HasSubstr("\"num_gpus\"")));
}

TEST(SystemGraphTest, LegacyAndNetFixturesDoNotProjectLocalPeerRoutes) {
  util::StringDiagnostic diagnostic;
  config::SystemGraph legacy;
  ASSERT_TRUE(load_system_graph_valid(legacy, CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_4gpu.json",
                                      rocjitsu::kEmbeddedSchema));
  EXPECT_FALSE(legacy.explicit_manifest);
  auto maybe_projection1 = legacy.local_peer_routes(diagnostic.emitter());
  ASSERT_TRUE(maybe_projection1.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection1.value().routes().empty());

  config::SystemGraph two_node;

  ASSERT_TRUE(load_system_graph_valid(
      two_node, CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_2node_net.json", rocjitsu::kEmbeddedSchema));
  ASSERT_TRUE(two_node.explicit_manifest);
  ASSERT_EQ(two_node.nodes.size(), 2u);
  ASSERT_EQ(two_node.links.size(), 1u);
  EXPECT_EQ(two_node.links[0].link_class, config::SystemLinkClass::Net);
  auto maybe_projection2 = two_node.local_peer_routes(diagnostic.emitter(), "node0");
  ASSERT_TRUE(maybe_projection2.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection2.value().routes().empty());
  auto maybe_projection3 = two_node.local_peer_routes(diagnostic.emitter(), "node1");
  ASSERT_TRUE(maybe_projection3.succeeded()) << diagnostic.message();
  EXPECT_TRUE(maybe_projection3.value().routes().empty());
}

TEST(SystemGraphTest, ScaleUpSchematicDoesNotAdvertisePeerDiscovery) {
  const std::string path = CONFIG_DIR_PATH + "/gfx1250_mi455x_4gpu_scaleup.json";
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-scaleup-sysfs-"));
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create(path.c_str(), RJ_VM_MODE_LOCAL, &raw), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  ASSERT_NE(vm->vm->driver(), nullptr);
  ASSERT_EQ(vm->vm->driver()->num_gpus(), 4u);
  const std::filesystem::path nodes =
      std::filesystem::path(vm->vm->driver()->topology_path()) / "nodes";
  for (uint32_t ordinal = 0; ordinal < 4; ++ordinal) {
    SCOPED_TRACE(ordinal);
    const auto *info = vm->vm->driver()->gpu_info_at(ordinal);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->gpu_id, 1250u + ordinal);
    EXPECT_EQ(info->hive_id, 0u);
    EXPECT_EQ(info->num_sdma_xgmi_engines, 0u);
    const auto node_path = nodes / std::to_string(ordinal + 1);
    std::string gpu_id;
    ASSERT_TRUE(read_config_file_valid(gpu_id, (node_path / "gpu_id").string()));
    EXPECT_EQ(gpu_id, std::to_string(1250u + ordinal) + "\n");
    std::string properties;
    ASSERT_TRUE(read_config_file_valid(properties, (node_path / "properties").string()));
    EXPECT_THAT(properties, testing::HasSubstr("p2p_links_count 0\n"));
    EXPECT_THAT(properties, testing::HasSubstr("hive_id 0\n"));
    EXPECT_THAT(properties, testing::HasSubstr("num_sdma_xgmi_engines 0\n"));
    EXPECT_FALSE(std::filesystem::exists(node_path / "p2p_links"));
  }
}

// With no peer links, libhsakmt targets only the owner for local VRAM.
// When opted in, its default queue MAP includes all discovered peers.
void check_sdma_vram_mapping(SimulatedKfd &driver, bool discoverable) {
  const uint32_t ids[] = {driver.gpu_id_at(0), driver.gpu_id_at(1)};
  const auto process = driver.find_process(driver.local_process_id());
  ASSERT_TRUE(process);
  constexpr uint32_t kWritable = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  constexpr uint32_t kUncached = KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
  constexpr uint32_t kPublic = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  struct Request {
    uint32_t policy;
    uint32_t bytes;
    uint32_t devices;
  };
  constexpr Request requests[] = {
      {kWritable, 4096, 1},
      {kWritable, 16 * 1024 * 1024, 1},
      {kPublic | kWritable, 4096, 2},
      {kPublic | kUncached, 4096, 2},
      {kPublic | kWritable | kUncached, 4096, 2},
  };
  for (const auto [policy, bytes, devices] : requests) {
    SCOPED_TRACE(policy);
    SCOPED_TRACE(bytes);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.gpu_id = ids[0];
    alloc.size = bytes;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | policy;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = alloc.handle;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids);
    map.n_devices = devices;
    const bool shared = discoverable && policy == (kPublic | kWritable | kUncached);
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map),
              devices == 1 || shared ? 0 : -EINVAL);
    EXPECT_EQ(map.n_success, shared ? 2u : 1u);
    const auto peer = process->gpu_peer_backing_grant(ids[1], alloc.va_addr, alloc.size);
    EXPECT_EQ(peer.admission.allowed, shared);
    if (shared) {
      const auto owner = process->gpu_peer_backing_grant(ids[0], alloc.va_addr, alloc.size);
      ASSERT_TRUE(peer.backing);
      EXPECT_TRUE(peer.backing.same_backing(owner.backing));
      EXPECT_FALSE(peer.admission.cacheable);
      EXPECT_FALSE(owner.admission.cacheable);
    }
    kfd_ioctl_free_memory_of_gpu_args release{};
    release.handle = alloc.handle;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &release), 0);
    EXPECT_FALSE(process->gpu_peer_backing_grant(ids[1], alloc.va_addr, alloc.size).backing);
  }
}

TEST(SystemGraphTest, DaemonRecommendsOrdinarySdmaOnlyOnOptedInDirectFabricMesh) {
  struct Case {
    bool advertise;
    bool direct;
    unsigned engines;
    unsigned expected_mask;
  };
  constexpr Case cases[] = {{false, true, 2, 0},
                            {true, false, 2, 0},
                            {true, true, 0, 0},
                            {true, true, 1, 1},
                            {true, true, 2, 2}};
  for (const auto [advertise, direct, engines, mask] : cases) {
    SCOPED_TRACE(advertise);
    SCOPED_TRACE(direct);
    SCOPED_TRACE(engines);
    std::string json;
    ASSERT_TRUE(system_graph_thread_test_config(json));
    if (advertise) {
      ASSERT_TRUE(replace_exactly_once(json, R"("nodes":[)",
                                       R"("advertise_sdma_peer_links":true,"nodes":[)"));
    }
    ASSERT_TRUE(replace_exactly_once(json, R"("num_sdma_engines":0)",
                                     R"("num_sdma_engines":)" + std::to_string(engines) +
                                         R"(,"num_sdma_queues_per_engine":8,
                                        "num_sdma_xgmi_engines":14,"hive_id":7)"));
    ASSERT_TRUE(
        replace_exactly_once(json, R"({"src":"e2","dst":"sw","link_class":"scale_up"},)", ""));
    ASSERT_TRUE(
        replace_exactly_once(json, R"({"src":"e5","dst":"sw","link_class":"scale_up"})",
                             direct ? R"({"src":"e5","dst":"e9","link_class":"infinity_fabric"})"
                                    : R"({"src":"e5","dst":"sw","link_class":"infinity_fabric"})"));
    ASSERT_TRUE(replace_exactly_once(
        json, R"({"src":"e9","dst":"sw","link_class":"scale_up"},)",
        direct ? "" : R"({"src":"e9","dst":"sw","link_class":"infinity_fabric"},)"));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string_for_node(json.c_str(), "tray7", RJ_VM_MODE_DAEMON, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    ASSERT_EQ(vm->vm->peer_routes().routes().size(), 1u);
    ASSERT_NO_FATAL_FAILURE(check_sdma_vram_mapping(*vm->vm->driver(), mask != 0));
    const auto nodes = std::filesystem::path(vm->vm->driver()->topology_path()) / "nodes";
    for (uint32_t id : {1u, 2u}) {
      SCOPED_TRACE(id);
      const auto node = nodes / std::to_string(id);
      std::string properties;
      ASSERT_TRUE(read_config_file_valid(properties, (node / "properties").string()));
      EXPECT_THAT(properties, testing::HasSubstr("hive_id 0\n"));
      EXPECT_THAT(properties, testing::HasSubstr("num_sdma_xgmi_engines 0\n"));
      EXPECT_THAT(properties, testing::HasSubstr("io_links_count 1\n"));
      if (!mask) {
        EXPECT_THAT(properties, testing::HasSubstr("p2p_links_count 0\n"));
        EXPECT_FALSE(std::filesystem::exists(node / "p2p_links"));
        continue;
      }
      EXPECT_THAT(properties, testing::HasSubstr("p2p_links_count 1\n"));
      std::string link;
      ASSERT_TRUE(read_config_file_valid(link, (node / "p2p_links/0/properties").string()));
      EXPECT_THAT(link, testing::HasSubstr("node_from " + std::to_string(id) + "\n"));
      EXPECT_THAT(link, testing::HasSubstr("node_to " + std::to_string(3 - id) + "\n"));
      EXPECT_THAT(link, testing::HasSubstr("type 2\n"));
      EXPECT_THAT(link, testing::HasSubstr("flags 31\n"));
      EXPECT_THAT(link, testing::HasSubstr("recommended_sdma_engine_id_mask " +
                                           std::to_string(mask) + "\n"));
    }
  }
}

TEST(SystemGraphTest, ProjectsGfx1250TwoNodeNetFixture) {
  const std::string path = CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_2node_net.json";
  config::SystemGraph graph;
  ASSERT_TRUE(load_system_graph_valid(graph, path, rocjitsu::kEmbeddedSchema));
  ASSERT_TRUE(graph.explicit_manifest);
  ASSERT_EQ(graph.nodes.size(), 2u);
  ASSERT_EQ(graph.links.size(), 1u);
  EXPECT_EQ(graph.links[0].link_class, config::SystemLinkClass::Net);

  config::LoadedConfig first;

  ASSERT_TRUE(test::load_valid_config_for_node(path, first, "node0", 8));
  config::LoadedConfig second;
  ASSERT_TRUE(test::load_valid_config_for_node(path, second, "node1", 8));
  EXPECT_EQ(first.local_node_id, "node0");
  EXPECT_EQ(second.local_node_id, "node1");
  ASSERT_EQ(first.devices.size(), 1u);
  ASSERT_EQ(second.devices.size(), 1u);
  EXPECT_EQ(first.devices[0].gpu_id, 1250u);
  EXPECT_EQ(second.devices[0].gpu_id, 1251u);
  EXPECT_EQ(first.global_to_local_ordinals.at("g0"), 0u);
  EXPECT_EQ(second.global_to_local_ordinals.at("g1"), 0u);
  EXPECT_FALSE(first.global_to_local_ordinals.contains("g1"));
  EXPECT_FALSE(second.global_to_local_ordinals.contains("g0"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_config(path, rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr("multi-node system requires a local node ID"));
  }
}

TEST(SystemGraphTest, ProjectsOnlySelectedNodeBeforeThreadAllocation) {
  std::string json;
  ASSERT_TRUE(system_graph_thread_test_config(json));
  config::LoadedConfig first;
  ASSERT_TRUE(
      load_config_from_string_for_node_valid(first, json, rocjitsu::kEmbeddedSchema, "tray0", 8));
  EXPECT_EQ(first.local_node_id, "tray0");
  EXPECT_EQ(first.num_gpus, 1u);
  EXPECT_TRUE(first.extra_gpu_builds.empty());
  ASSERT_EQ(first.devices.size(), 1u);
  EXPECT_EQ(first.devices[0].gpu_id, 202u);
  EXPECT_EQ(first.global_to_local_ordinals.at("g2"), 0u);
  EXPECT_FALSE(first.global_to_local_ordinals.contains("g5"));
  EXPECT_EQ(first.execution_threads.dispatch, (std::vector<uint32_t>{3}));

  config::LoadedConfig second;

  ASSERT_TRUE(
      load_config_from_string_for_node_valid(second, json, rocjitsu::kEmbeddedSchema, "tray7", 8));
  EXPECT_EQ(second.local_node_id, "tray7");
  EXPECT_EQ(second.num_gpus, 2u);
  ASSERT_EQ(second.extra_gpu_builds.size(), 1u);
  ASSERT_EQ(second.devices.size(), 2u);
  EXPECT_EQ(second.devices[0].gpu_id, 505u);
  EXPECT_EQ(second.devices[1].gpu_id, 909u);
  EXPECT_EQ(second.global_to_local_ordinals.at("g5"), 0u);
  EXPECT_EQ(second.global_to_local_ordinals.at("g9"), 1u);
  EXPECT_FALSE(second.global_to_local_ordinals.contains("g2"));
  EXPECT_EQ(second.execution_threads.dispatch, (std::vector<uint32_t>{2, 2}));

  config::ExecutionThreadSettings settings;

  ASSERT_TRUE(load_execution_thread_settings_from_string_for_node_valid(
      settings, json, rocjitsu::kEmbeddedSchema, "tray7"));
  config::ExecutionThreadAllocation allocation;
  ASSERT_TRUE(test::resolve_valid_execution_threads(allocation, settings, 8));
  EXPECT_EQ(allocation.dispatch, (std::vector<uint32_t>{2, 2}));
  std::vector<std::string> messages;
  auto sink = [&](std::string_view message) { messages.emplace_back(message); };
  const auto missing = config::load_config_from_string_for_node(
      json, rocjitsu::kEmbeddedSchema, "missing", util::DiagnosticEmitter(sink), 8);
  EXPECT_TRUE(missing.failed());
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_THAT(messages.front(), testing::HasSubstr("unknown local node ID"));
}

TEST(SystemGraphTest, ValidationUsesSelectedManifestNode) {
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  const auto selected = config::json_with_local_node(fixture_json, "tray7");
  ASSERT_TRUE(selected.succeeded());
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, selected.value()));
  EXPECT_EQ(config_load_error(file.path(), /*validate_only=*/true),
            config_load_error(file.path(), /*validate_only=*/false));
  ASSERT_TRUE(validate_config_valid(file.path(), rocjitsu::kEmbeddedSchema));
}

TEST(SystemGraphTest, RequiresArgumentAndConfigSelectorsToAgree) {
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  const auto selected = config::json_with_local_node(fixture_json, "tray0");
  ASSERT_TRUE(selected.succeeded());
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(selected.value(), loaded));
  EXPECT_EQ(loaded.local_node_id, "tray0");
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_config_from_string_for_node(
        selected.value(), rocjitsu::kEmbeddedSchema, "tray7", emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(),
                testing::HasSubstr("local node argument disagrees with config.local_node"));
  }

  std::string typo = selected.value();
  ASSERT_TRUE(replace_exactly_once(typo, R"({"id":"e2","kind":"gpu","gpu":"g2"})",
                                   R"({"id":"e2","kind":"gpu","gpu":"g2","typo":1})"));
  {
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    util::DiagnosticEmitter emit_error(sink);
    auto result = config::load_config_from_string(typo, rocjitsu::kEmbeddedSchema, emit_error);
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr("unknown field: typo"));
  }
}

TEST(SystemGraphTest, PublishesOnlySelectedLocalKfdNodes) {
  std::string json;
  ASSERT_TRUE(system_graph_thread_test_config(json));
  ASSERT_TRUE(replace_exactly_once(json, R"("gpu_id":1250,"unique_id":1250,"num_sdma_engines":0)",
                                   R"("gpu_id":1250,"unique_id":1250,"gfx_target_version":120500,
      "num_sdma_engines":0,"num_sdma_xgmi_engines":2,"hive_id":7)"));
  rj_vm_t *raw = nullptr;
  EXPECT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_LOCAL, &raw),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(raw, nullptr);
  ASSERT_EQ(rj_vm_create_from_string_for_node(json.c_str(), "tray7", RJ_VM_MODE_LOCAL, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  ASSERT_NE(vm->vm, nullptr);
  ASSERT_EQ(vm->vm->num_socs(), 2u);
  ASSERT_NE(vm->vm->driver(), nullptr);
  EXPECT_EQ(vm->vm->driver()->num_gpus(), 2u);
  EXPECT_EQ(vm->vm->driver()->gpu_id_at(0), 505u);
  EXPECT_EQ(vm->vm->driver()->gpu_id_at(1), 909u);
  EXPECT_FALSE(vm->vm->driver()->handles_drm_render_minor(128));
  EXPECT_TRUE(vm->vm->driver()->handles_drm_render_minor(129));
  EXPECT_TRUE(vm->vm->driver()->handles_drm_render_minor(130));
  const auto *first_render = vm->vm->driver()->gpu_info_for_render_minor(129);
  const auto *second_render = vm->vm->driver()->gpu_info_for_render_minor(130);
  ASSERT_NE(first_render, nullptr);
  ASSERT_NE(second_render, nullptr);
  EXPECT_EQ(first_render->gpu_id, 505u);
  EXPECT_EQ(second_render->gpu_id, 909u);
  for (uint32_t ordinal = 0; ordinal < 2; ++ordinal) {
    const auto *info = vm->vm->driver()->gpu_info_at(ordinal);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->num_shader_engines, 2u);
    EXPECT_EQ(info->num_shader_arrays_per_engine, 2u);
    EXPECT_EQ(info->num_cu_per_sh, 8u);
    EXPECT_EQ(info->wave_front_size, 32u);
    EXPECT_EQ(info->hive_id, 0u);
    EXPECT_EQ(info->num_sdma_xgmi_engines, 0u);
  }
  const std::filesystem::path nodes =
      std::filesystem::path(vm->vm->driver()->topology_path()) / "nodes";
  EXPECT_TRUE(std::filesystem::exists(nodes / "0"));
  EXPECT_TRUE(std::filesystem::exists(nodes / "1"));
  EXPECT_TRUE(std::filesystem::exists(nodes / "2"));
  EXPECT_FALSE(std::filesystem::exists(nodes / "3"));
  std::string gpu_id;
  ASSERT_TRUE(read_config_file_valid(gpu_id, (nodes / "1" / "gpu_id").string()));
  EXPECT_EQ(gpu_id, "505\n");
  ASSERT_TRUE(read_config_file_valid(gpu_id, (nodes / "2" / "gpu_id").string()));
  EXPECT_EQ(gpu_id, "909\n");
  for (const auto gpu_node : {"1", "2"}) {
    const auto node_path = nodes / gpu_node;
    std::string properties;
    ASSERT_TRUE(read_config_file_valid(properties, (node_path / "properties").string()));
    EXPECT_THAT(properties, testing::HasSubstr("io_links_count 1\n"));
    EXPECT_THAT(properties, testing::HasSubstr("p2p_links_count 0\n"));
    EXPECT_THAT(properties, testing::HasSubstr("array_count 4\n"));
    EXPECT_THAT(properties, testing::HasSubstr("cu_per_simd_array 8\n"));
    EXPECT_THAT(properties, testing::HasSubstr("hive_id 0\n"));
    EXPECT_THAT(properties, testing::HasSubstr("num_sdma_xgmi_engines 0\n"));
    EXPECT_TRUE(std::filesystem::exists(node_path / "io_links" / "0" / "properties"));
    EXPECT_FALSE(std::filesystem::exists(node_path / "io_links" / "1"));
    EXPECT_FALSE(std::filesystem::exists(node_path / "p2p_links"));
  }
}

TEST(SystemGraphTest, OneGpuProjectionClaimsOnlyItsConfiguredRenderMinor) {
  std::string json;
  ASSERT_TRUE(system_graph_thread_test_config(json));
  ASSERT_TRUE(replace_exactly_once(json, R"("location_id":768,"drm_render_minor":128)",
                                   R"("location_id":768,"drm_render_minor":200)"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string_for_node(json.c_str(), "tray0", RJ_VM_MODE_LOCAL, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  ASSERT_NE(vm->vm->driver(), nullptr);
  EXPECT_TRUE(vm->vm->driver()->handles_drm_render_minor(200));
  EXPECT_FALSE(vm->vm->driver()->handles_drm_render_minor(128));
  EXPECT_EQ(vm->vm->driver()->gpu_info_for_render_minor(128), nullptr);
  ASSERT_NE(vm->vm->driver()->gpu_info_for_render_minor(200), nullptr);
  EXPECT_EQ(vm->vm->driver()->gpu_info_for_render_minor(200)->gpu_id, 202u);
}

TEST(SystemGraphTest, LegacyOneGpuKeepsRenderMinorCompatibility) {
  rj_vm_t *raw = nullptr;
  const std::string path = CONFIG_DIR_PATH + "/gfx1100_w7900.json";
  ASSERT_EQ(rj_vm_create(path.c_str(), RJ_VM_MODE_LOCAL, &raw), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  ASSERT_NE(vm->vm->driver(), nullptr);
  EXPECT_TRUE(vm->vm->driver()->handles_drm_render_minor(128));
  EXPECT_TRUE(vm->vm->driver()->handles_drm_render_minor(129));
  const auto *by_legacy_minor = vm->vm->driver()->gpu_info_for_render_minor(128);
  const auto *by_configured_minor = vm->vm->driver()->gpu_info_for_render_minor(129);
  ASSERT_NE(by_legacy_minor, nullptr);
  ASSERT_NE(by_configured_minor, nullptr);
  EXPECT_EQ(by_legacy_minor->gpu_id, by_configured_minor->gpu_id);
}

TEST(SystemGraphTest, RejectsMultiGpuCheckpointWithoutWritingFile) {
  std::string json;
  ASSERT_TRUE(system_graph_thread_test_config(json));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string_for_node(json.c_str(), "tray7", RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  ASSERT_EQ(vm->vm->num_socs(), 2u);

  test::ScopedTempDirectory output;
  ASSERT_TRUE(output.initialize("rocjitsu-multi-gpu-checkpoint-"));
  const auto path = std::filesystem::path(output.path()) / "checkpoint.bin";
  EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), path.c_str(), 0), ROCJITSU_STATUS_UNSUPPORTED);
  EXPECT_FALSE(std::filesystem::exists(path));
}

TEST(SoCTest, SelectsSdmaPacketDialect) {
  const std::array cases = {
      std::pair{rocjitsu::IsaFamily::Cdna1, amdgpu::SdmaPacketDialect::Legacy},
      std::pair{rocjitsu::IsaFamily::Cdna2, amdgpu::SdmaPacketDialect::LegacyExtendedCount},
      std::pair{rocjitsu::IsaFamily::Cdna3, amdgpu::SdmaPacketDialect::LegacyExtendedCount},
      std::pair{rocjitsu::IsaFamily::Cdna4, amdgpu::SdmaPacketDialect::LegacyExtendedCount},
      std::pair{rocjitsu::IsaFamily::Cdna5, amdgpu::SdmaPacketDialect::Gfx1250},
      std::pair{rocjitsu::IsaFamily::Rdna1, amdgpu::SdmaPacketDialect::Legacy},
      std::pair{rocjitsu::IsaFamily::Rdna2, amdgpu::SdmaPacketDialect::LegacyExtendedCount},
      std::pair{rocjitsu::IsaFamily::Rdna3, amdgpu::SdmaPacketDialect::Gfx11Plus},
      std::pair{rocjitsu::IsaFamily::Rdna3_5, amdgpu::SdmaPacketDialect::Gfx11Plus},
      std::pair{rocjitsu::IsaFamily::Rdna4, amdgpu::SdmaPacketDialect::Rdna4},
  };
  for (const auto &[arch, expected] : cases) {
    SCOPED_TRACE(static_cast<int>(arch));
    SoC soc("soc", nullptr, arch);
    EXPECT_EQ(soc.sdma_queue_scheduler().packet_dialect(), expected);
  }
}

TEST(ConfigLoaderTest, MatchesFullConstructionForRepositoryConfigurations) {
  for (const auto &entry : std::filesystem::directory_iterator(CONFIG_DIR_PATH)) {
    if (entry.path().extension() != ".json") {
      continue;
    }
    SCOPED_TRACE(entry.path().string());
    EXPECT_EQ(config_load_error(entry.path().string(), /*validate_only=*/true),
              config_load_error(entry.path().string(), /*validate_only=*/false));
  }
}

TEST(ConfigLoaderTest, MatchesConstructorResourceAndTypeErrors) {
  const std::string prefix = R"({ "config_version": 1, "vm": { "arch": "cdna3" }, "topology": {
    "root": { "name": "soc", "type": "soc", "children": [
      { "name": "mem", "type": "gpu_memory" },
      { "name": "cu", "type": "compute_unit", "config": [)";
  for (const auto &setting : {R"({"key":"num_wf_slots","value":"1000000"})",
                              R"({"key":"vgprs_per_wf","value":"1000000"})",
                              R"({"key":"memory_wait_diagnostics","value":"invalid"})",
                              R"({"key":"xcnt_diagnostics","value":"invalid"})",
                              R"({"key":"functional_quantum","value":"nonnumeric"})",
                              R"({"key":"num_wf_slots","value":"0"})"}) {
    SCOPED_TRACE(setting);
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, prefix + setting + "]} ]} }}"));
    EXPECT_EQ(config_load_error(file.path(), /*validate_only=*/true),
              config_load_error(file.path(), /*validate_only=*/false));
  }
}

TEST(ConfigLoaderTest, ValidationReportsParseAndDeviceFailures) {
  struct Case {
    const char *json;
    const char *message;
  };
  for (const auto &test_case :
       {Case{"{", "Failed to parse JSON config:"},
        Case{
            R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{"device":{"num_sdma_engines":1}}}})",
            "vm.gpu.device.num_sdma_queues_per_engine"}}) {
    SCOPED_TRACE(test_case.message);
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, test_case.json));
    util::StringDiagnostic diagnostic;
    const util::Result result =
        config::validate_config(file.path(), kEmbeddedSchema, diagnostic.emitter());
    EXPECT_TRUE(result.failed());
    EXPECT_THAT(diagnostic.message(), testing::HasSubstr(test_case.message));
  }
}

TEST(ConfigLoaderTest, LoadCdna2Config) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx90a_mi210_kmd.json", loaded));
  auto *soc = loaded.soc();

  EXPECT_EQ(soc->arch(), rocjitsu::IsaFamily::Cdna2);
  EXPECT_EQ(loaded.device.gpu_id, 50149u);
  EXPECT_EQ(loaded.device.device_id, 0x740fu);
  EXPECT_EQ(loaded.device.family_id, 0x8du);
  EXPECT_EQ(loaded.device.gfx_target_version, 90010u);
  EXPECT_EQ(loaded.device.revision_id, 1u);
  EXPECT_EQ(loaded.device.pci_revision_id, 2u);
  EXPECT_EQ(loaded.device.wave_front_size, 64u);
  EXPECT_EQ(loaded.device.max_waves_per_simd, 8u);
  EXPECT_EQ(loaded.device.lds_size_kb, 64u);

  // Aldebaran is a single-die part: one XCD of 8 SEs, 14 CUs per SE. MI210
  // exposes 104 active CUs through simd_count but has capacity of 112
  EXPECT_EQ(soc->num_xcds(), 1u);
  EXPECT_EQ(loaded.device.num_shader_engines, 8u);
  EXPECT_EQ(loaded.device.num_shader_arrays_per_engine, 1u);
  EXPECT_EQ(loaded.device.num_cu_per_sh, 14u);
  EXPECT_EQ(loaded.device.simd_per_cu, 4u);
  EXPECT_EQ(loaded.device.simd_count, 416u);
  EXPECT_EQ(soc->xcd(0)->num_shader_engines(), 8u);
  EXPECT_EQ(soc->xcd(0)->shader_engine(0)->num_compute_units(), 14u);
  EXPECT_EQ(kmd::drm_cu_active_number(loaded.device.simd_count, loaded.device.simd_per_cu), 104u);
  EXPECT_LE(loaded.device.simd_count, loaded.device.num_shader_engines *
                                          loaded.device.num_shader_arrays_per_engine *
                                          loaded.device.num_cu_per_sh * loaded.device.simd_per_cu);
}

/// Shapes of the two-CU topology that build_two_cu_soc() loads.
enum class TwoCuLayout {
  ShaderEngines, ///< One XCD whose two shader engines each hold one CU.
  Wgp,           ///< One shader engine whose two CUs form a WGP.
  Xcds,          ///< Two XCDs that each hold one CU, fed by a fan-out queue.
  /// Two XCDs that each hold two shader engines of one CU, fed by a fan-out
  /// queue. CU i is on XCD i / 2 and its shader engine i % 2, and takes the
  /// register blocks, LDS and wave slots of index i / 2.
  XcdShaderEngines,
  /// Two XCDs fed by a fan-out queue: XCD 0 holds two shader engines of one CU
  /// with the resources of index 0, and XCD 1 one shader engine of one CU with
  /// those of index 1. CU i is on XCD i / 2 and its shader engine i % 2.
  XcdUnevenShaderEngines,
  /// One XCD whose two shader engines each hold two CUs in one shader array.
  /// CU i is CU i % 2 of shader engine i / 2, and takes the register blocks,
  /// LDS and wave slots of index i / 2.
  ShaderEnginePairs,
  /// One XCD whose one shader engine holds four CUs, two WGPs, in one shader
  /// array. Every CU takes the register blocks, LDS and wave slots of index 0.
  ShaderEngineQuad,
  /// One XCD whose two shader engines each hold four CUs in one shader array.
  /// CU i is CU i % 4 of shader engine i / 4, and takes the register blocks,
  /// LDS and wave slots of index i / 4.
  ShaderEngineQuads,
};

/// Whether the topology @p layout names spreads its CUs over two XCDs.
bool spans_xcds(TwoCuLayout layout) {
  return layout == TwoCuLayout::Xcds || layout == TwoCuLayout::XcdShaderEngines ||
         layout == TwoCuLayout::XcdUnevenShaderEngines;
}

/// Register blocks of each CU, and the kernel to run, for run_two_spi_dispatch().
struct TwoSpiDispatch {
  std::string arch = "cdna3";
  TwoCuLayout layout = TwoCuLayout::ShaderEngines;
  std::array<uint32_t, 2> sgprs_per_wf{104, 104}; ///< SGPR block of each CU.
  std::array<uint32_t, 2> vgprs_per_wf{256, 256}; ///< VGPR block of each CU.
  std::array<uint32_t, 2> lds_size_kb{64, 64};    ///< LDS of each CU, in KiB.
  std::array<uint32_t, 2> num_wf_slots{10, 10};   ///< Wave slots of each CU.
  uint32_t kernel_sgprs = 104;      ///< SGPRs the kernel descriptor requests; 0 leaves the field 0.
  uint32_t kernel_vgprs = 256;      ///< VGPRs the kernel descriptor requests.
  uint32_t shared_vgprs = 0;        ///< Shared VGPRs it requests on RDNA1/RDNA2, a multiple of 8.
  uint32_t vgpr_granule = 8;        ///< Descriptor VGPR count granule.
  uint32_t group_segment_bytes = 0; ///< LDS each workgroup requests.
  uint16_t wavefront_size = 64;
  bool wgp_mode = false;
  uint32_t num_workgroups = 2; ///< Single-wave workgroups to dispatch.
  uint32_t dispatch_threads = 1;
  uint32_t owner_xcd = 0; ///< XCD whose command processor owns the queue.
  bool pm4 = false;       ///< Launch with PM4 DISPATCH_DIRECT instead of AQL.
  std::vector<uint32_t> code;
};

/// Which CU a workgroup ran on, and the s5 it halted with.
struct TwoSpiWorkgroup {
  uint32_t cu = UINT32_MAX; ///< 0 or 1 in topology order; UINT32_MAX if it never halted.
  uint32_t s5 = 0;

  bool operator==(const TwoSpiWorkgroup &) const = default;
};

/// Per-workgroup results of run_two_spi_dispatch(), indexed by workgroup id.
using TwoSpiDispatchResult = util::FailureOr<std::vector<TwoSpiWorkgroup>>;

/// A loaded two-CU topology, its engine, and a recorder of halted waves.
struct TwoCuSoc {
  config::LoadedConfig loaded;
  std::unique_ptr<simdojo::SimulationEngine> engine;
  SoC *soc = nullptr;
  rocjitsu::test::HaltSnapshotPlugin *halts = nullptr;
  std::vector<amdgpu::ComputeUnitCore *> cus;

  /// Index of @p cu in topology order, or UINT32_MAX if it is none of the CUs.
  uint32_t cu_index(simdojo::ComponentID cu) const {
    for (uint32_t i = 0; i < cus.size(); ++i) {
      if (cus[i]->id() == cu) {
        return i;
      }
    }
    return UINT32_MAX;
  }
};

util::Result attach_two_cu_soc(const TwoSpiDispatch &params, config::LoadedConfig loaded,
                               TwoCuSoc &out, util::DiagnosticEmitter emit_error);

/// Load the topology @p params.layout names. Each CU has the wave slots,
/// register blocks and LDS @p params gives it.
util::Result build_two_cu_soc(const TwoSpiDispatch &params, TwoCuSoc &out,
                              util::DiagnosticEmitter emit_error) {
  // CU @p name of its shader engine, with the resources of index @p blocks.
  auto named_cu_config = [&](size_t name, size_t blocks) {
    return R"({"name":"cu)" + std::to_string(name) + R"(","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":")" +
           std::to_string(params.num_wf_slots[blocks]) + R"("},
                {"key":"sgprs_per_wf","value":")" +
           std::to_string(params.sgprs_per_wf[blocks]) + R"("},
                {"key":"vgprs_per_wf","value":")" +
           std::to_string(params.vgprs_per_wf[blocks]) + R"("},
                {"key":"lds_size_kb","value":")" +
           std::to_string(params.lds_size_kb[blocks]) + R"("}
              ]})";
  };
  auto cu_config = [&](size_t cu) {
    return named_cu_config(params.layout == TwoCuLayout::Wgp ? cu : 0, cu % 2);
  };
  auto shader_engine = [](uint32_t se, const std::string &cus) {
    return R"({"name":"se)" + std::to_string(se) + R"(","type":"shader_engine","children":[)" +
           cus + "]}";
  };
  auto xcd = [](uint32_t index, const std::string &engines) {
    return R"({"name":"xcd)" + std::to_string(index) + R"(","type":"xcd","children":[
      {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},)" +
           engines + "]}";
  };
  // XCD of each CU, and its path below the SoC.
  std::vector<uint32_t> cu_xcds{0, 0};
  std::vector<std::string> paths;
  std::string xcds;
  switch (params.layout) {
  case TwoCuLayout::Wgp:
    paths = {"xcd0.se0.cu0", "xcd0.se0.cu1"};
    xcds = xcd(0, shader_engine(0, cu_config(0) + "," + cu_config(1)));
    break;
  case TwoCuLayout::ShaderEngines:
    paths = {"xcd0.se0.cu0", "xcd0.se1.cu0"};
    xcds = xcd(0, shader_engine(0, cu_config(0)) + "," + shader_engine(1, cu_config(1)));
    break;
  case TwoCuLayout::Xcds:
    cu_xcds = {0, 1};
    paths = {"xcd0.se0.cu0", "xcd1.se0.cu0"};
    xcds = xcd(0, shader_engine(0, cu_config(0))) + "," + xcd(1, shader_engine(0, cu_config(1)));
    break;
  case TwoCuLayout::XcdShaderEngines:
    cu_xcds = {0, 0, 1, 1};
    paths = {"xcd0.se0.cu0", "xcd0.se1.cu0", "xcd1.se0.cu0", "xcd1.se1.cu0"};
    for (uint32_t index : {0u, 1u}) {
      xcds += (index ? "," : "") + xcd(index, shader_engine(0, named_cu_config(0, index)) + "," +
                                                  shader_engine(1, named_cu_config(0, index)));
    }
    break;
  case TwoCuLayout::XcdUnevenShaderEngines:
    cu_xcds = {0, 0, 1};
    paths = {"xcd0.se0.cu0", "xcd0.se1.cu0", "xcd1.se0.cu0"};
    xcds = xcd(0, shader_engine(0, named_cu_config(0, 0)) + "," +
                      shader_engine(1, named_cu_config(0, 0))) +
           "," + xcd(1, shader_engine(0, named_cu_config(0, 1)));
    break;
  case TwoCuLayout::ShaderEnginePairs:
    cu_xcds = {0, 0, 0, 0};
    paths = {"xcd0.se0.cu0", "xcd0.se0.cu1", "xcd0.se1.cu0", "xcd0.se1.cu1"};
    xcds = xcd(0, shader_engine(0, named_cu_config(0, 0) + "," + named_cu_config(1, 0)) + "," +
                      shader_engine(1, named_cu_config(0, 1) + "," + named_cu_config(1, 1)));
    break;
  case TwoCuLayout::ShaderEngineQuad:
  case TwoCuLayout::ShaderEngineQuads: {
    const uint32_t engines = params.layout == TwoCuLayout::ShaderEngineQuad ? 1 : 2;
    std::string engine_list;
    for (uint32_t se = 0; se < engines; ++se) {
      std::string cus;
      for (uint32_t cu = 0; cu < 4; ++cu) {
        paths.push_back("xcd0.se" + std::to_string(se) + ".cu" + std::to_string(cu));
        cus += (cu ? "," : "") + named_cu_config(cu, se);
      }
      engine_list += (se ? "," : "") + shader_engine(se, cus);
    }
    cu_xcds.assign(paths.size(), 0);
    xcds = xcd(0, engine_list);
    break;
  }
  }
  std::string links;
  for (size_t cu = 0; cu < paths.size(); ++cu) {
    const std::string xcd_path = "xcd" + std::to_string(cu_xcds[cu]);
    // The CP's dispatch ports, like the L2's, are numbered within the XCD.
    const auto port =
        std::to_string(std::count(cu_xcds.begin(), cu_xcds.begin() + cu, cu_xcds[cu]));
    links += (cu ? "," : "") + std::string(R"({"src":")") + xcd_path + ".cp.req_" + port +
             R"(","dst":")" + paths[cu] + R"(.cpl","latency":1,"weight":2},{"src":")" + paths[cu] +
             R"(.req","dst":")" + xcd_path + ".l2.cpl_" + port + R"(","latency":1,"weight":10})";
  }
  // Shader-array geometry backs the HW_ID CU_ID and WAVE_HW_ID1 WGP_ID reads.
  // Every shader engine must match it, so only the two- and four-CU engines
  // declare it.
  uint32_t cus_per_array = 0;
  if (params.layout == TwoCuLayout::ShaderEnginePairs) {
    cus_per_array = 2;
  } else if (params.layout == TwoCuLayout::ShaderEngineQuad ||
             params.layout == TwoCuLayout::ShaderEngineQuads) {
    cus_per_array = 4;
  }
  const std::string geometry =
      cus_per_array ? R"(,"gpu":{"device":{"num_sdma_engines":0,"num_cu_per_sh":)" +
                          std::to_string(cus_per_array) + R"(,"num_shader_arrays_per_engine":1}})"
                    : "";
  const std::string json =
      R"({"config_version":1,"max_ticks":100000,"num_threads":1,"vm":{"arch":")" + params.arch +
      R"(")" + geometry + R"(},"topology":{"root":{"name":"soc","type":"soc",
    "children":[{"name":"vram","type":"gpu_memory"},)" +
      xcds + R"(]},"links":[)" + links + "]}}";

  auto loaded_result = config::load_config_from_string(json, rocjitsu::kEmbeddedSchema, emit_error);
  if (loaded_result.failed()) {
    return util::Result::failure();
  }
  return attach_two_cu_soc(params, std::move(loaded_result).value(), out, emit_error);
}

/// Run @p loaded, the topology @p params.layout names, on a new engine in
/// @p out, and record its halted waves.
util::Result attach_two_cu_soc(const TwoSpiDispatch &params, config::LoadedConfig loaded,
                               TwoCuSoc &out, util::DiagnosticEmitter emit_error) {
  out.loaded = std::move(loaded);
  out.soc = out.loaded.soc();
  out.engine = std::make_unique<simdojo::SimulationEngine>(out.loaded.engine_config);
  out.engine->topology().set_root(out.loaded.take_root());
  if (out.loaded.wire_links(out.engine->topology(), emit_error).failed()) {
    return util::Result::failure();
  }
  if (out.engine->create(emit_error).failed()) {
    return util::Result::failure();
  }
  out.soc->set_plugin_group(rocjitsu::test::make_halt_snapshot_group(&out.halts));
  out.soc->set_dispatch_threads(params.dispatch_threads);
  auto *xcd0 = out.soc->xcd(0);
  switch (params.layout) {
  case TwoCuLayout::Wgp:
    out.cus = {xcd0->shader_engine(0)->compute_unit(0), xcd0->shader_engine(0)->compute_unit(1)};
    break;
  case TwoCuLayout::ShaderEngines:
    out.cus = {xcd0->shader_engine(0)->compute_unit(0), xcd0->shader_engine(1)->compute_unit(0)};
    break;
  case TwoCuLayout::Xcds:
    out.cus = {xcd0->shader_engine(0)->compute_unit(0),
               out.soc->xcd(1)->shader_engine(0)->compute_unit(0)};
    break;
  case TwoCuLayout::XcdShaderEngines:
    for (uint32_t index : {0u, 1u}) {
      auto *xcd = out.soc->xcd(index);
      out.cus.push_back(xcd->shader_engine(0)->compute_unit(0));
      out.cus.push_back(xcd->shader_engine(1)->compute_unit(0));
    }
    break;
  case TwoCuLayout::XcdUnevenShaderEngines:
    out.cus = {xcd0->shader_engine(0)->compute_unit(0), xcd0->shader_engine(1)->compute_unit(0),
               out.soc->xcd(1)->shader_engine(0)->compute_unit(0)};
    break;
  case TwoCuLayout::ShaderEnginePairs:
    for (uint32_t se : {0u, 1u}) {
      out.cus.push_back(xcd0->shader_engine(se)->compute_unit(0));
      out.cus.push_back(xcd0->shader_engine(se)->compute_unit(1));
    }
    break;
  case TwoCuLayout::ShaderEngineQuad:
  case TwoCuLayout::ShaderEngineQuads:
    for (uint32_t se = 0; se < (params.layout == TwoCuLayout::ShaderEngineQuad ? 1u : 2u); ++se) {
      for (uint32_t cu = 0; cu < 4; ++cu) {
        out.cus.push_back(xcd0->shader_engine(se)->compute_unit(cu));
      }
    }
    break;
  }
  return util::Result::success();
}

/// COMPUTE_PGM_RSRC1 for @p params' kernel.
uint32_t two_cu_rsrc1(const TwoSpiDispatch &params) {
  using namespace rocjitsu::amdhsa;
  uint32_t rsrc1 = 0;
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     ((params.kernel_vgprs / params.vgpr_granule) - 1));
  if (params.kernel_sgprs != 0) {
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                       ((params.kernel_sgprs / 8) - 1));
  }
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, params.wgp_mode);
  return rsrc1;
}

/// Write @p params' kernel descriptor at @p kd_addr, with @p code just after it.
void write_two_cu_kernel(const TwoSpiDispatch &params, const std::vector<uint32_t> &code,
                         amdgpu::GpuMemory *memory, uint64_t kd_addr) {
  rocjitsu::amdhsa::kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  kd.compute_pgm_rsrc1 = two_cu_rsrc1(params);
  kd.group_segment_fixed_size = params.group_segment_bytes;
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc3,
                     rocjitsu::amdhsa::COMPUTE_PGM_RSRC3_GFX10_PLUS_SHARED_VGPR_COUNT,
                     params.shared_vgprs / 8);
  memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kd_addr);
  memory->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size() * sizeof(uint32_t),
                     kd_addr + sizeof(kd));
}

/// Launch @p params' kernel with a PM4 DISPATCH_DIRECT of
/// @p params.num_workgroups single-wave workgroups on a DRM queue of @p cp.
util::Result submit_two_cu_pm4(const TwoSpiDispatch &params, amdgpu::GpuMemory *memory,
                               amdgpu::CommandProcessor *cp, util::DiagnosticEmitter emit_error) {
  // COMPUTE_PGM_LO holds the code address in 256-byte units.
  constexpr uint32_t kCode = 0x8000, kIb = 0x4000, kQueue = 71;
  memory->load_image(reinterpret_cast<const uint8_t *>(params.code.data()),
                     params.code.size() * sizeof(uint32_t), kCode);
  amdgpu::ComputeQueueConfig queue{};
  queue.queue_id = kQueue;
  if (!cp->register_drm_queue(std::move(queue))) {
    return emit_error.emit() << "cannot register the PM4 queue";
  }
  const uint32_t words[] = {
      0xc0037600,
      amdgpu::kPm4ComputeNumThreadX,
      params.wavefront_size,
      1,
      1,
      0xc0027600,
      amdgpu::kPm4ComputePgmLo,
      kCode >> 8,
      0,
      0xc0017600,
      amdgpu::kPm4ComputePgmRsrc1,
      two_cu_rsrc1(params),
      // DISPATCH_DIRECT of num_workgroups x 1 x 1, with COMPUTE_SHADER_EN.
      0xc0031500,
      params.num_workgroups,
      1,
      1,
      1,
  };
  memory->load_image(reinterpret_cast<const uint8_t *>(words), sizeof(words), kIb);
  amdgpu::Pm4Submission submission;
  submission.buffers.push_back({kIb, static_cast<uint32_t>(std::size(words))});
  if (!cp->submit_pm4(kQueue, 0, std::move(submission))) {
    return emit_error.emit() << "cannot submit the PM4 dispatch";
  }
  return util::Result::success();
}

/// Run @p params.num_workgroups single-wave workgroups to completion on the
/// topology build_two_cu_soc() loads. The queue fans out when the CUs are on
/// different XCDs.
TwoSpiDispatchResult run_two_spi_dispatch(const TwoSpiDispatch &params,
                                          util::DiagnosticEmitter emit_error) {
  TwoCuSoc two;
  if (build_two_cu_soc(params, two, emit_error).failed()) {
    return util::Result::failure();
  }
  constexpr uint64_t KD_ADDR = 0x1000;
  auto *cp = two.soc->xcd(params.owner_xcd)->command_processor();
  std::optional<test::AqlQueue> queue;
  if (params.pm4) {
    if (submit_two_cu_pm4(params, two.soc->memory(), cp, emit_error).failed()) {
      return util::Result::failure();
    }
  } else {
    write_two_cu_kernel(params, params.code, two.soc->memory(), KD_ADDR);
    queue.emplace(two.soc->memory(), cp, test::AqlQueue::DEFAULT_RING_ADDR,
                  test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                  test::AqlQueue::DEFAULT_WRITE_PTR_ADDR, test::AqlQueue::DEFAULT_DOORBELL_ADDR,
                  /*xcd_fanout=*/spans_xcds(params.layout));
    queue->dispatch(KD_ADDR, params.num_workgroups * params.wavefront_size, params.wavefront_size);
  }

  two.engine->run();

  std::vector<TwoSpiWorkgroup> workgroups(params.num_workgroups);
  for (const auto &snapshot : two.halts->snapshots()) {
    if (snapshot.wg_id < workgroups.size()) {
      workgroups[snapshot.wg_id] = {two.cu_index(snapshot.cu_id), snapshot.sgpr(5)};
    }
  }
  return workgroups;
}

/// The CDNA3 kernel `s_mov_b32 s96, 1; s_mov_b32 s5, s96; s_endpgm`, which
/// needs an SGPR block of at least 97 registers to leave s5 equal to 1.
std::vector<uint32_t> cdna3_copy_s96_kernel() { return {0xBEE00081, 0xBE850060, 0xBF810000}; }

TEST(ConfigLoaderTest, ImageAddressingUsesEachDeviceIdentity) {
  // These devices share one ISA but KMD reports different tiling registers.
  for (uint32_t version : {100300u, 100301u}) {
    SCOPED_TRACE(version);
    const std::string json = std::string(R"({
      "config_version": 1,
      "num_threads": 1,
      "vm": {"arch": "rdna2", "gpu": {"device": {
        "gfx_target_version": )") +
                             std::to_string(version) + R"(,
        "family_id": 143, "num_sdma_engines": 0
      }}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "cp", "type": "command_processor"},
        {"name": "cu", "type": "compute_unit"}
      ]}}
    })";
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded, 1));
    std::vector<simdojo::Component *> components;
    loaded.build_result.root->collect_components(components);
    size_t checked = 0;
    for (auto *component : components) {
      auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(component);
      if (!cu) {
        continue;
      }
      const amdgpu::ImageAddressConfig identity = cu->image_address_config();
      EXPECT_EQ(identity.arch, rocjitsu::IsaFamily::Rdna2);
      EXPECT_EQ(identity.gb_addr_config,
                kmd::gb_addr_config_for_gfx_target_version(loaded.device.gfx_target_version));
      EXPECT_EQ(identity.gb_addr_config, version == 100300 ? 0x444u : 0u);
      ++checked;
    }
    EXPECT_EQ(checked, 1u);
  }
}

TEST(ConfigLoaderTest, PartialDeviceIdentityRetainsWorkingImageDefaults) {
  for (std::string_view architecture : {"cdna2", "rdna2", "rdna3"}) {
    SCOPED_TRACE(architecture);
    std::string json = R"({
      "config_version": 1,
      "num_threads": 1,
      "vm": {"arch": "cdna2", "gpu": {"device": {"num_sdma_engines": 0}}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "cp", "type": "command_processor"},
        {"name": "cu", "type": "compute_unit"}
      ]}}
    })";
    json.replace(json.find("cdna2"), 5, architecture);
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded, 1));
    ASSERT_TRUE(loaded.device.present);
    ASSERT_EQ(loaded.device.family_id, 0u);
    std::vector<simdojo::Component *> components;
    loaded.build_result.root->collect_components(components);
    size_t checked = 0;
    for (auto *component : components) {
      auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(component);
      if (!cu) {
        continue;
      }
      const amdgpu::ImageAddressConfig identity = cu->image_address_config();
      EXPECT_EQ(identity.gb_addr_config, 0u)
          << "GET_TILE_CONFIG reports zero for an omitted target";
      const amdgpu::ImageLayout linear{.width = 64, .height = 32, .pitch = 64, .element_bytes = 4};
      const std::optional<amdgpu::ImageAddressing> linear_addressing =
          amdgpu::ImageAddressing::prepare(identity, linear);
      ASSERT_TRUE(linear_addressing);
      EXPECT_EQ(linear_addressing->byte_offset(5, 3, 0), 788u);
      if (architecture != "cdna2") {
        // KFD reports a zero tiling register for an omitted device version;
        // the native evaluator must use the same zero-register equations.
        const amdgpu::ImageLayout tiled{
            .width = 256, .height = 128, .pitch = 256, .element_bytes = 4, .swizzle_mode = 27};
        const std::optional<amdgpu::ImageAddressing> tiled_addressing =
            amdgpu::ImageAddressing::prepare(identity, tiled);
        ASSERT_TRUE(tiled_addressing);
        EXPECT_EQ(tiled_addressing->byte_offset(200, 100, 0),
                  architecture == "rdna2" ? 90496u : 121216u);
      }
      ++checked;
    }
    EXPECT_EQ(checked, 1u);
  }
}

TEST(ConfigLoaderTest, LoadCdna4Config) {
  std::string json = CONFIG_DIR_PATH + "/gfx950_mi350x.json";
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(json, loaded));
  auto *soc = loaded.soc();

  // MI350X physical geometry: 8 XCDs, 4 SEs per XCD, 9 CUs per SE, 2 IODs.
  // The part exposes 256 active CUs through simd_count but has capacity for 288.
  EXPECT_EQ(soc->num_xcds(), 8u);
  EXPECT_EQ(soc->num_iods(), 2u);
  EXPECT_EQ(loaded.device.num_sdma_queues_per_engine, 8u);
  auto *xcd = soc->xcd(0);
  EXPECT_EQ(xcd->num_shader_engines(), 4u);
  EXPECT_EQ(xcd->shader_engine(0)->num_compute_units(), 9u);
  EXPECT_EQ(kmd::drm_cu_active_number(loaded.device.simd_count, loaded.device.simd_per_cu), 256u);
  EXPECT_EQ(soc->assign_queue_owner_cp(0), soc->xcd(0)->command_processor());
  EXPECT_EQ(soc->assign_queue_owner_cp(1), soc->xcd(1)->command_processor());
  EXPECT_EQ(soc->assign_queue_owner_cp(soc->num_xcds()), soc->xcd(0)->command_processor());
}

// The VMM reads the bus shape through these two entry points, and nothing else
// in the suite does: the device tests build a PciDeviceConfig by hand, so a
// field dropped in the loader, or a wrong default for an omitted section, would
// leave every test green while a guest saw the wrong device.
TEST(ConfigLoaderTest, LoadsThePciSectionThroughBothEntryPoints) {
  const std::string shipped_path = CONFIG_DIR_PATH + "/gfx1250_mi455x.json";
  std::string partial_json;
  ASSERT_TRUE(read_config_file_valid(partial_json, shipped_path));
  const std::string gpu_marker = "\"gpu\": {";
  const auto gpu_position = partial_json.find(gpu_marker);
  ASSERT_NE(gpu_position, std::string::npos);
  partial_json.insert(gpu_position + gpu_marker.size(),
                      "\n      \"pci\": {\"vram_aperture_bytes\": 268435456},");
  test::ScopedTempFile partial_file;
  ASSERT_TRUE(write_temp_config(partial_file, partial_json));
  const std::string &partial_path = partial_file.path();
  util::StringDiagnostic identity_diagnostic;
  auto identity_result = config::load_device_identity(partial_path, rocjitsu::kEmbeddedSchema,
                                                      identity_diagnostic.emitter());
  ASSERT_TRUE(identity_result.succeeded()) << identity_diagnostic.message();
  const auto identity = std::move(identity_result).value();
  EXPECT_EQ(identity.pci.vram_aperture_bytes, 268435456u);
  EXPECT_EQ(identity.device.vendor_id, 0x1002u)
      << "the identity must come from the same file as the bus shape";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(partial_path, loaded));
  EXPECT_EQ(loaded.pci.vram_aperture_bytes, identity.pci.vram_aperture_bytes)
      << "the two entry points disagree about the same file";

  auto shipped_result = config::load_device_identity(shipped_path, rocjitsu::kEmbeddedSchema,
                                                     identity_diagnostic.emitter());
  ASSERT_TRUE(shipped_result.succeeded()) << identity_diagnostic.message();
  const auto &shipped = shipped_result.value();
  EXPECT_EQ(shipped.pci.vram_aperture_bytes, 0u);
  EXPECT_EQ(gpu_pci_spec_from_config(shipped.device, shipped.pci).vram_aperture_bytes, 268435456u);
}

TEST(ConfigLoaderTest, ResolvesGenerationTopologyThroughBothFileEntryPoints) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
    "config_version": 1,
    "max_ticks": 1,
    "num_threads": 1,
    "vm": {
      "arch": "cdna5",
      "target": "gfx1250",
      "gpu": {"device": {"gfx_target_version": 120500, "num_sdma_engines": 0}}
    },
    "topology": {
      "root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "xcd0", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"},
          {"name": "cp", "type": "command_processor"},
          {"name": "se0", "type": "shader_engine", "children": [
            {"name": "cu0", "type": "compute_unit"}
          ]}
        ]}
      ]},
      "links": []
    }
  })"));

  util::StringDiagnostic identity_diagnostic;
  auto identity_result = config::load_device_identity(file.path(), rocjitsu::kEmbeddedSchema,
                                                      identity_diagnostic.emitter());
  ASSERT_TRUE(identity_result.succeeded()) << identity_diagnostic.message();
  const auto identity = std::move(identity_result).value();
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(file.path(), loaded));
  const auto identity_spec = gpu_pci_spec_from_config(identity.device, identity.pci);
  const auto loaded_spec = gpu_pci_spec_from_config(loaded.device, loaded.pci);

  for (const auto *device :
       std::array<const config::KfdDeviceConfig *, 2>{&identity.device, &loaded.device}) {
    EXPECT_EQ(device->num_shader_engines, 2u);
    EXPECT_EQ(device->num_shader_arrays_per_engine, 2u);
    EXPECT_EQ(device->num_cu_per_sh, 8u);
    EXPECT_EQ(device->wave_front_size, 32u);
    EXPECT_EQ(device->max_waves_per_simd, 16u);
    EXPECT_EQ(device->max_slots_scratch_cu, 32u);
    EXPECT_EQ(device->lds_size_kb, 320u);
  }
  EXPECT_EQ(identity_spec.discovery.graphics.shader_engines, identity.device.num_shader_engines);
  EXPECT_EQ(identity_spec.discovery.graphics.wavefront_size, identity.device.wave_front_size);
  EXPECT_EQ(identity_spec.discovery.graphics.lds_size_kb, identity.device.lds_size_kb);
  EXPECT_EQ(loaded_spec.discovery.graphics.shader_engines, loaded.device.num_shader_engines);
  EXPECT_EQ(loaded_spec.discovery.graphics.wavefront_size, loaded.device.wave_front_size);
  EXPECT_EQ(loaded_spec.discovery.graphics.lds_size_kb, loaded.device.lds_size_kb);
}

TEST(ConfigLoaderTest, ResolvesGenerationTopologyThroughDbtGuestFileEntryPoint) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
    "config_version": 1,
    "dbt_guest": {
      "guest_device": {"gfx_target_version": 120500, "num_sdma_engines": 0}
    }
  })"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  const auto dbt = std::move(dbt_result).value();

  ASSERT_TRUE(dbt.guest_device.present);
  EXPECT_EQ(dbt.guest_device.num_shader_engines, 2u);
  EXPECT_EQ(dbt.guest_device.num_shader_arrays_per_engine, 2u);
  EXPECT_EQ(dbt.guest_device.num_cu_per_sh, 8u);
  EXPECT_EQ(dbt.guest_device.wave_front_size, 32u);
  EXPECT_EQ(dbt.guest_device.max_waves_per_simd, 16u);
  EXPECT_EQ(dbt.guest_device.max_slots_scratch_cu, 32u);
  EXPECT_EQ(dbt.guest_device.lds_size_kb, 320u);
}

// A config with no bus section still has to yield a usable one, because most
// parts do not describe a bus at all.
TEST(ConfigLoaderTest, DefaultsThePciSectionWhenTheFileOmitsIt) {
  util::StringDiagnostic identity_diagnostic;
  auto identity_result =
      config::load_device_identity(CONFIG_DIR_PATH + "/gfx1151_8060s.json",
                                   rocjitsu::kEmbeddedSchema, identity_diagnostic.emitter());
  ASSERT_TRUE(identity_result.succeeded()) << identity_diagnostic.message();
  const auto identity = std::move(identity_result).value();
  const config::PciDeviceConfig fallback;
  EXPECT_EQ(identity.pci.class_code, fallback.class_code);
  EXPECT_EQ(identity.pci.doorbell_aperture_bytes, fallback.doorbell_aperture_bytes);
  EXPECT_EQ(identity.pci.register_aperture_bytes, fallback.register_aperture_bytes);
  EXPECT_EQ(identity.pci.vram_aperture_bytes, fallback.vram_aperture_bytes);
}

TEST(ConfigLoaderTest, LoadFourGpuMi455xKmdConfig) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_4gpu.json", loaded));
  config::LoadedConfig standalone;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1250_mi455x.json", standalone));

  EXPECT_EQ(loaded.num_gpus, 4u);
  ASSERT_EQ(loaded.devices.size(), 4u);
  ASSERT_EQ(loaded.extra_gpu_builds.size(), 3u);

  EXPECT_EQ(loaded.device.revision_id, standalone.device.revision_id);
  EXPECT_EQ(loaded.device.vendor_id, standalone.device.vendor_id);
  EXPECT_EQ(loaded.device.device_id, standalone.device.device_id);
  EXPECT_EQ(loaded.device.simd_count, standalone.device.simd_count);
  EXPECT_EQ(loaded.device.num_shader_engines, standalone.device.num_shader_engines);
  EXPECT_EQ(loaded.device.num_shader_arrays_per_engine,
            standalone.device.num_shader_arrays_per_engine);
  EXPECT_EQ(loaded.device.num_cu_per_sh, standalone.device.num_cu_per_sh);
  EXPECT_EQ(loaded.device.simd_per_cu, standalone.device.simd_per_cu);
  EXPECT_EQ(loaded.device.l1_size_kb, standalone.device.l1_size_kb);
  EXPECT_EQ(loaded.device.l1_line_size, standalone.device.l1_line_size);
  EXPECT_EQ(loaded.device.l1_assoc, standalone.device.l1_assoc);
  EXPECT_EQ(loaded.device.l2_size_kb, standalone.device.l2_size_kb);
  EXPECT_EQ(loaded.device.l2_line_size, standalone.device.l2_line_size);
  EXPECT_EQ(loaded.device.l2_assoc, standalone.device.l2_assoc);

  for (uint32_t i = 0; i < loaded.num_gpus; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(loaded.devices[i].gpu_id, 1250u + i);
    EXPECT_EQ(loaded.devices[i].location_id, 0x0300u + (i << 8));
    EXPECT_EQ(loaded.devices[i].drm_render_minor, 128u + i);
    EXPECT_EQ(loaded.devices[i].unique_id, 1250u + i);
    EXPECT_EQ(loaded.devices[i].vendor_id, standalone.device.vendor_id);
    EXPECT_EQ(loaded.devices[i].device_id, standalone.device.device_id);
    EXPECT_EQ(loaded.devices[i].revision_id, 1u);
  }

  for (const auto &build : loaded.extra_gpu_builds) {
    EXPECT_NE(dynamic_cast<SoC *>(build.root.get()), nullptr);
  }
}

TEST(ConfigLoaderTest, Gfx1250WgpIdsAreLocalToShaderArray) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_4gpu.json", loaded));
  ASSERT_EQ(loaded.device.num_cu_per_sh, 8u);
  ASSERT_EQ(loaded.extra_gpu_builds.size(), 3u);
  auto check_build = [](const config::TopologyBuildResult &build) {
    ASSERT_FALSE(build.xcds.empty());
    for (auto *xcd : build.xcds) {
      ASSERT_GT(xcd->num_shader_engines(), 0u);
      for (uint32_t se_id = 0; se_id < xcd->num_shader_engines(); ++se_id) {
        auto *se = xcd->shader_engine(se_id);
        ASSERT_EQ(se->num_compute_units(), 16u);
        for (uint32_t cu_id : {0u, 5u, 7u, 8u, 13u, 15u}) {
          auto *cu = se->compute_unit(cu_id);
          auto *wf = cu->dispatch_wf(0, 0, 32, 8);
          ASSERT_NE(wf, nullptr);
          uint32_t value = 0;
          constexpr uint16_t kWgpId = 23 | (10 << 6) | (3 << 11);
          EXPECT_EQ(amdgpu::read_hwreg_field(*wf, kWgpId, value),
                    amdgpu::HwregAccessResult::Success);
          EXPECT_EQ(value, cu_id % 8);
          EXPECT_EQ(cu->shader_engine_id(), se_id);
          EXPECT_EQ(cu->scratch_scoreboard_base(), cu_id * cu->scratch_slots_per_cu());
          wf->halt();
        }
      }
    }
  };
  check_build(loaded.build_result);
  for (const auto &build : loaded.extra_gpu_builds) {
    check_build(build);
  }
}

TEST(ConfigLoaderTest, CdnaLocationsSurviveTopologyInitializationAndCheckpoint) {
  for (const char *arch : {"cdna3", "cdna4"}) {
    util::StringDiagnostic admission_diagnostic;
    SCOPED_TRACE(arch);
    std::string json = R"({
      "config_version": 1,
      "num_threads": 1,
      "vm": {"arch": "cdna3", "gpu": {"device": {
        "num_sdma_engines": 0, "num_cu_per_sh": 2, "num_shader_arrays_per_engine": 1
      }}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "xcd[0:2]", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"},
          {"name": "cp", "type": "command_processor"},
          {"name": "se[0:2]", "type": "shader_engine", "children": [
            {"name": "cu[0:2]", "type": "compute_unit"}
          ]}
        ]}
      ]}, "links": []}
    })";
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *soc = source.soc();
    ASSERT_NE(soc, nullptr);
    soc->set_dispatch_threads(1);
    simdojo::SimulationEngine engine(source.engine_config);
    engine.topology().set_root(source.take_root());
    ASSERT_TRUE(source.wire_links(engine.topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    ASSERT_TRUE(engine.create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    constexpr uint32_t kSlot = 7;
    for (auto *xcd : soc->xcds()) {
      for (auto *se : xcd->shader_engines()) {
        for (auto *cu : se->compute_units()) {
          ASSERT_NE(cu->dispatch_wf_at(kSlot, 0, 0, 32, 8), nullptr);
        }
      }
    }

    auto check_locations = [](SoC *machine) {
      ASSERT_EQ(machine->num_xcds(), 2u);
      for (uint32_t xcc_id = 0; xcc_id < 2; ++xcc_id) {
        auto *xcd = machine->xcd(xcc_id);
        ASSERT_EQ(xcd->num_shader_engines(), 2u);
        for (uint32_t se_id = 0; se_id < 2; ++se_id) {
          auto *se = xcd->shader_engine(se_id);
          ASSERT_EQ(se->num_compute_units(), 2u);
          for (uint32_t cu_id = 0; cu_id < 2; ++cu_id) {
            auto *wf = se->compute_unit(cu_id)->wf(kSlot);
            ASSERT_NE(wf, nullptr);
            ASSERT_FALSE(wf->is_halted());
            // Slot 7 means WAVE_ID 1 and SIMD_ID 3. SH_ID is always zero.
            for (const auto &[field, expected] : std::array<std::pair<uint16_t, uint32_t>, 3>{
                     {{4u | (5u << 11), 0x31u},
                      {4u | (8u << 6) | (7u << 11), cu_id | (se_id << 5)},
                      {20u | (31u << 11), xcc_id}}}) {
              uint32_t value = UINT32_MAX;
              EXPECT_EQ(amdgpu::read_hwreg_field(*wf, field, value),
                        amdgpu::HwregAccessResult::Success);
              EXPECT_EQ(value, expected);
            }
          }
        }
      }
    };
    check_locations(soc);
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("rocjitsu-cdna-location-"));
    ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 0, source.engine_config, 1, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
    auto *restored_soc = restored.soc();
    restored_soc->set_dispatch_threads(1);
    simdojo::SimulationEngine restored_engine(restored.engine_config);
    restored_engine.topology().set_root(restored.take_root());
    ASSERT_TRUE(
        restored.wire_links(restored_engine.topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    ASSERT_TRUE(restored_engine.create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    check_locations(restored_soc);
  }
}

TEST(ConfigLoaderTest, CdnaMultiArrayGeometryKeepsCuIdUnsupported) {
  for (const char *arch : {"cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    std::string json = R"({
      "config_version": 1,
      "num_threads": 1,
      "vm": {"arch": "cdna3", "gpu": {"device": {
        "num_sdma_engines": 0, "num_cu_per_sh": 2, "num_shader_arrays_per_engine": 2
      }}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "xcd0", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"},
          {"name": "cp", "type": "command_processor"},
          {"name": "se0", "type": "shader_engine", "children": [
            {"name": "cu[0:4]", "type": "compute_unit"}
          ]}
        ]}
      ]}, "links": []}
    })";
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    for (auto *xcd : loaded.build_result.xcds) {
      for (auto *se : xcd->shader_engines()) {
        ASSERT_EQ(se->num_compute_units(), 4u);
        for (auto *cu : se->compute_units()) {
          auto *wf = cu->dispatch_wf(0, 0, 32, 8);
          ASSERT_NE(wf, nullptr);
          uint32_t value = UINT32_MAX;
          constexpr uint16_t kCuId = 4 | (8 << 6) | (3 << 11);
          EXPECT_EQ(amdgpu::read_hwreg_field(*wf, kCuId, value),
                    amdgpu::HwregAccessResult::Unsupported);
          EXPECT_EQ(value, 0u);
          wf->halt();
        }
      }
    }
  }
}

TEST(ConfigLoaderTest, MismatchedShaderArrayGeometryKeepsWgpIdUnsupported) {
  for (const char *filename : {"gfx1250_mi455x.json", "gfx1250_mi455x_kmd_4gpu.json"}) {
    SCOPED_TRACE(filename);
    std::ifstream input(CONFIG_DIR_PATH + "/" + filename);
    ASSERT_TRUE(input.is_open());
    const std::string original((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
    for (const auto &[from, to] : {std::pair{R"("num_cu_per_sh": 8)", R"("num_cu_per_sh": 4)"},
                                   std::pair{R"("num_shader_arrays_per_engine": 2)",
                                             R"("num_shader_arrays_per_engine": 1)"}}) {
      SCOPED_TRACE(to);
      std::string json = original;
      ASSERT_TRUE(replace_exactly_once(json, from, to));
      config::LoadedConfig loaded;
      ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
      auto check_build = [](const config::TopologyBuildResult &build) {
        for (auto *xcd : build.xcds) {
          for (auto *se : xcd->shader_engines()) {
            ASSERT_EQ(se->num_compute_units(), 16u);
            for (auto *cu : se->compute_units()) {
              auto *wf = cu->dispatch_wf(0, 0, 32, 8);
              ASSERT_NE(wf, nullptr);
              uint32_t value = 0xFFFFFFFFu;
              constexpr uint16_t kWgpId = 23 | (10 << 6) | (3 << 11);
              EXPECT_EQ(amdgpu::read_hwreg_field(*wf, kWgpId, value),
                        amdgpu::HwregAccessResult::Unsupported);
              EXPECT_EQ(value, 0u);
              wf->halt();
            }
          }
        }
      };
      check_build(loaded.build_result);
      for (const auto &build : loaded.extra_gpu_builds) {
        check_build(build);
      }
    }
  }
}

TEST(ConfigLoaderTest, LaterShaderEngineMismatchInvalidatesAllShaderArrayWidths) {
  for (uint32_t second_engine_cus : {2u, 0u}) {
    SCOPED_TRACE(second_engine_cus);
    std::string json = R"({
      "config_version": 1,
      "num_threads": 1,
      "vm": {"arch": "cdna5", "gpu": {"device": {
        "gfx_target_version": 120500, "num_sdma_engines": 0,
        "num_cu_per_sh": 2, "num_shader_arrays_per_engine": 2
      }}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "xcd0", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"},
          {"name": "cp", "type": "command_processor"},
          {"name": "se0", "type": "shader_engine", "children": [
            {"name": "cu[0:4]", "type": "compute_unit"}
          ]},
          {"name": "se1", "type": "shader_engine", "children": []}
        ]}
      ]}, "links": []}
    })";
    if (second_engine_cus) {
      ASSERT_TRUE(
          replace_exactly_once(json, R"("children": [])",
                               R"("children": [{"name": "cu[0:2]", "type": "compute_unit"}])"));
    }

    testing::internal::CaptureStderr();
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    const std::string warning = testing::internal::GetCapturedStderr();
    EXPECT_THAT(warning,
                testing::HasSubstr("soc.xcd0.se1 has " + std::to_string(second_engine_cus) +
                                   " compute units; expected 4"));
    EXPECT_EQ(std::count(warning.begin(), warning.end(), '\n'), 1);
    ASSERT_EQ(loaded.build_result.xcds.size(), 1u);
    auto *xcd = loaded.build_result.xcds[0];
    ASSERT_EQ(xcd->num_shader_engines(), 2u);
    ASSERT_EQ(xcd->shader_engine(0)->num_compute_units(), 4u);
    ASSERT_EQ(xcd->shader_engine(1)->num_compute_units(), second_engine_cus);
    for (auto *se : xcd->shader_engines()) {
      for (auto *cu : se->compute_units()) {
        EXPECT_EQ(cu->cus_per_shader_array(), 0u);
      }
    }
  }
}

TEST(ConfigLoaderTest, ShaderEngineRootAssignsDistinctCuLocations) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(R"({
    "config_version": 1,
    "num_threads": 1,
    "vm": {"arch": "cdna3", "gpu": {"device": {
      "gfx_target_version": 90402, "num_sdma_engines": 0,
      "num_cu_per_sh": 2, "num_shader_arrays_per_engine": 1
    }}},
    "topology": {"root": {"name": "se", "type": "shader_engine", "children": [
      {"name": "vram", "type": "gpu_memory"},
      {"name": "cp", "type": "command_processor"},
      {"name": "cu[0:2]", "type": "compute_unit"}
    ]}, "links": []}
  })",
                                                  loaded));
  auto *cp = dynamic_cast<amdgpu::CommandProcessor *>(loaded.build_result.root->find_child("cp"));
  ASSERT_NE(cp, nullptr);
  ASSERT_EQ(cp->compute_units().size(), 2u);
  for (uint32_t i = 0; i < 2; ++i) {
    auto *cu = cp->compute_units()[i];
    EXPECT_EQ(cu->shader_engine_id(), 0u);
    EXPECT_EQ(cu->shader_array_cu_id(), i);
    EXPECT_EQ(cu->scratch_scoreboard_base(), i * cu->scratch_slots_per_cu());
  }
}

TEST(ConfigLoaderTest, DirectCuShaderArrayGeometryRequiresMatchingCount) {
  for (uint32_t num_cus : {4u, 3u}) {
    SCOPED_TRACE(num_cus);
    std::string json = R"({
      "config_version": 1,
      "num_threads": 1,
      "vm": {"arch": "cdna5", "gpu": {"device": {
        "gfx_target_version": 120500, "num_sdma_engines": 0,
        "num_cu_per_sh": 2, "num_shader_arrays_per_engine": 2
      }}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"},
        {"name": "xcd0", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"},
          {"name": "cp", "type": "command_processor"},
          {"name": "cu[0:CU_COUNT]", "type": "compute_unit"}
        ]}
      ]}, "links": []}
    })";
    ASSERT_TRUE(replace_exactly_once(json, "CU_COUNT", std::to_string(num_cus)));
    testing::internal::CaptureStderr();
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    const std::string warning = testing::internal::GetCapturedStderr();
    if (num_cus == 4) {
      EXPECT_TRUE(warning.empty());
    } else {
      EXPECT_THAT(warning, testing::HasSubstr("soc.xcd0 has 3 compute units; expected 4"));
    }
    ASSERT_EQ(loaded.build_result.xcds.size(), 1u);
    auto *cp = loaded.build_result.xcds[0]->command_processor();
    ASSERT_NE(cp, nullptr);
    const auto &cus = cp->compute_units();
    ASSERT_EQ(cus.size(), num_cus);
    for (uint32_t cu_index = 0; cu_index < num_cus; ++cu_index) {
      EXPECT_EQ(cus[cu_index]->cus_per_shader_array(), num_cus == 4 ? 2u : 0u);
      if (num_cus == 4) {
        EXPECT_EQ(cus[cu_index]->shader_array_cu_id(), cu_index % 2);
      }
    }
  }
}

TEST(ConfigLoaderTest, ShippedConfigsUseDeclaredSchemaFields) {
  for (const auto &entry : std::filesystem::directory_iterator(CONFIG_DIR_PATH)) {
    if (entry.path().extension() != ".json") {
      continue;
    }
    SCOPED_TRACE(entry.path().filename().string());
    std::string json;
    ASSERT_TRUE(read_config_file_valid(json, entry.path().string()));
    util::StringDiagnostic diagnostic;
    auto parsed = config::with_parsed_simulation_config_json(
        json, rocjitsu::kEmbeddedSchema, diagnostic.emitter(),
        [](const fb::SimulationConfig *) { return util::Result::success(); }, false);
    EXPECT_TRUE(parsed.succeeded()) << diagnostic.message();
  }
}

TEST(ConfigLoaderTest, DispatchPoolBudgetIsSharedAcrossProductionTopology) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx950_mi350x.json", loaded));
  auto *soc = loaded.soc();

  soc->set_dispatch_threads(8);
  EXPECT_EQ(soc->dispatch_threads(), 8u);
  EXPECT_EQ(test::SoCTestAccess::dispatch_pool_threads(*soc), 8u);
  soc->for_each_cp([](auto *cp) { EXPECT_EQ(cp->dispatch_threads(), 8u); });

  soc->set_dispatch_threads(1);
  EXPECT_EQ(test::SoCTestAccess::dispatch_pool_threads(*soc), 0u);
}

TEST(ConfigLoaderTest, SerializedHotHookPluginKeepsSharedPoolAcrossProductionTopology) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx950_mi350x.json", loaded));
  auto *soc = loaded.soc();
  soc->set_dispatch_threads(8);
  const auto *pool = test::SoCTestAccess::dispatch_pool(*soc);
  ASSERT_NE(pool, nullptr);

  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::make_unique<SerializedHotHookPlugin>()));
  soc->set_plugin_group(group);

  EXPECT_EQ(soc->dispatch_threads(), 8u);
  EXPECT_EQ(test::SoCTestAccess::dispatch_pool_threads(*soc), 8u);
  EXPECT_EQ(test::SoCTestAccess::dispatch_pool(*soc), pool);
  soc->for_each_cp([](auto *cp) { EXPECT_EQ(cp->dispatch_threads(), 8u); });
}

TEST(ConfigLoaderTest, LoadGfx10RadeonConfigs) {
  struct RadeonConfig {
    const char *file;
    const char *name;
    rocjitsu::IsaFamily arch;
    uint32_t device_id;
    uint64_t unique_id;
    uint32_t shader_engines;
    uint32_t active_cus_per_engine;
  };
  for (const auto &gpu : {
           RadeonConfig{"gfx1010_rx5700xt.json", "AMD Radeon RX 5700 XT",
                        rocjitsu::IsaFamily::Rdna1, 0x731f, 0, 2, 20},
           RadeonConfig{"gfx1030_rx6800xt.json", "AMD Radeon RX 6800 XT",
                        rocjitsu::IsaFamily::Rdna2, 0x73bf, 9855699088316979383ULL, 4, 18},
       }) {
    SCOPED_TRACE(gpu.file);
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config(test::config_path(gpu.file), loaded));
    const auto &device = loaded.device;
    EXPECT_EQ(device.device_id, gpu.device_id);
    EXPECT_EQ(device.unique_id, gpu.unique_id);
    EXPECT_EQ(device.marketing_name, gpu.name);
    EXPECT_EQ(device.num_shader_engines, gpu.shader_engines);
    EXPECT_EQ(device.num_shader_arrays_per_engine, 2u);
    EXPECT_EQ(device.num_cu_per_sh, 10u);
    EXPECT_EQ(device.simd_per_cu, 2u);
    EXPECT_EQ(device.simd_count, 2u * gpu.shader_engines * gpu.active_cus_per_engine);

    ASSERT_NE(loaded.soc(), nullptr);
    EXPECT_EQ(loaded.soc()->arch(), gpu.arch);
    ASSERT_EQ(loaded.soc()->num_xcds(), 1u);
    const auto *xcd = loaded.soc()->xcd(0);
    ASSERT_EQ(xcd->num_shader_engines(), gpu.shader_engines);
    for (uint32_t se = 0; se < gpu.shader_engines; ++se) {
      const auto *engine = xcd->shader_engine(se);
      ASSERT_EQ(engine->num_compute_units(), gpu.active_cus_per_engine);
      // The RX 6800 XT capture does not identify the fused CU positions.
      for (const auto *cu : engine->compute_units()) {
        EXPECT_EQ(cu->cus_per_shader_array(), gpu.active_cus_per_engine == 20u ? 10u : 0u);
      }
    }
  }
}

TEST(ConfigLoaderTest, LoadRdnaKmdConfigs) {
  config::LoadedConfig rdna4;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1201_r9700.json", rdna4));
  EXPECT_EQ(rdna4.soc()->arch(), rocjitsu::IsaFamily::Rdna4);
  EXPECT_EQ(rdna4.device.gpu_id, 8716u);
  EXPECT_EQ(rdna4.device.device_id, 0x7551u);
  EXPECT_EQ(rdna4.device.family_id, 0x98u);
  EXPECT_EQ(rdna4.device.gfx_target_version, 120001u);
  EXPECT_EQ(rdna4.device.revision_id, 1u);
  EXPECT_EQ(rdna4.device.pci_revision_id, 192u);
  EXPECT_EQ(rdna4.device.simd_count, 128u);
  EXPECT_EQ(rdna4.device.num_shader_engines, 4u); // R9700: 4 SEs of 2 arrays
  EXPECT_EQ(rdna4.device.num_shader_arrays_per_engine, 2u);
  EXPECT_EQ(rdna4.device.num_cu_per_sh, 8u);
  EXPECT_EQ(rdna4.device.simd_per_cu, 2u);
  EXPECT_EQ(rdna4.device.num_sdma_queues_per_engine, 6u);
  EXPECT_EQ(rdna4.device.vram_type, kmd::kAmdgpuVramTypeGddr6);
  EXPECT_EQ(rdna4.device.simd_count, rdna4.device.num_shader_engines *
                                         rdna4.device.num_shader_arrays_per_engine *
                                         rdna4.device.num_cu_per_sh * rdna4.device.simd_per_cu);
  EXPECT_EQ(kmd::drm_shader_engine_count(rdna4.device.num_shader_engines *
                                             rdna4.device.num_shader_arrays_per_engine,
                                         rdna4.device.num_shader_arrays_per_engine),
            4u);
  EXPECT_EQ(kmd::drm_cu_active_number(rdna4.device.simd_count, rdna4.device.simd_per_cu), 64u);
  EXPECT_EQ(kmd::external_rev_id_for_gfx_target_version(rdna4.device.gfx_target_version,
                                                        rdna4.device.revision_id),
            0x51u);
  EXPECT_EQ(kmd::gfx_target_name(rdna4.device.gfx_target_version), "gfx1201");
  EXPECT_EQ(kmd::gfx_target_version_from_name("gfx1201"), rdna4.device.gfx_target_version);
  EXPECT_EQ(kmd::gfx_target_name(90010), "gfx90a");
  EXPECT_EQ(kmd::gfx_target_version_from_name("gfx90a"), 90010u);
  EXPECT_EQ(kmd::gfx_target_name(120501u), "gfx1251");
  EXPECT_EQ(kmd::gfx_target_version_from_name("gfx1251"), 120501u);
  EXPECT_FALSE(kmd::gfx_target_version_from_name("cdna4"));
  EXPECT_EQ(kmd::gb_addr_config_for_arch(rocjitsu::IsaFamily::Rdna3_5), 0u);
  EXPECT_EQ(kmd::gb_addr_config_for_gfx_target_version(110500), 0u);
  EXPECT_EQ(kmd::gb_addr_config_for_gfx_target_version(120500), 0u);
  EXPECT_EQ(kmd::drm_shader_engine_count(0, 2), 0u);
  EXPECT_EQ(kmd::drm_shader_engine_count(1, 2), 1u);
  EXPECT_EQ(kmd::drm_shader_engine_count(3, 2), 2u);
  EXPECT_EQ(kmd::drm_shader_engine_count(3, 0), 3u);
  EXPECT_EQ(kmd::num_hw_gfx_contexts_for_gfx_target_version(rdna4.device.gfx_target_version), 8u);
  EXPECT_EQ(rdna4.soc()->num_xcds(), 1u);
  EXPECT_EQ(rdna4.soc()->xcd(0)->num_shader_engines(), 4u);
  EXPECT_EQ(rdna4.soc()->xcd(0)->shader_engine(0)->num_compute_units(), 16u);
  EXPECT_TRUE(rdna4.soc()->xcd(0)->command_processor()->packed_tid());
  EXPECT_EQ(rdna4.soc()->sdma_queue_scheduler().packet_dialect(), amdgpu::SdmaPacketDialect::Rdna4);

  config::LoadedConfig rdna3;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1100_w7900.json", rdna3));
  EXPECT_EQ(rdna3.soc()->arch(), rocjitsu::IsaFamily::Rdna3);
  EXPECT_EQ(rdna3.device.gpu_id, 7019u);
  EXPECT_EQ(rdna3.device.device_id, 0x7448u);
  EXPECT_EQ(rdna3.device.family_id, 0x91u);
  EXPECT_EQ(rdna3.device.gfx_target_version, 110000u);
  EXPECT_EQ(rdna3.device.revision_id, 0u);
  EXPECT_EQ(rdna3.device.pci_revision_id, 0u);
  EXPECT_EQ(rdna3.device.simd_count, 192u);
  EXPECT_EQ(rdna3.device.num_shader_engines, 6u); // W7900: 6 SEs of 2 arrays
  EXPECT_EQ(rdna3.device.num_shader_arrays_per_engine, 2u);
  EXPECT_EQ(rdna3.device.num_cu_per_sh, 8u);
  EXPECT_EQ(rdna3.device.simd_per_cu, 2u);
  EXPECT_EQ(rdna3.device.num_sdma_queues_per_engine, 6u);
  EXPECT_EQ(rdna3.device.vram_type, kmd::kAmdgpuVramTypeGddr6);
  EXPECT_EQ(rdna3.device.simd_count, rdna3.device.num_shader_engines *
                                         rdna3.device.num_shader_arrays_per_engine *
                                         rdna3.device.num_cu_per_sh * rdna3.device.simd_per_cu);
  EXPECT_EQ(kmd::drm_shader_engine_count(rdna3.device.num_shader_engines *
                                             rdna3.device.num_shader_arrays_per_engine,
                                         rdna3.device.num_shader_arrays_per_engine),
            6u);
  EXPECT_EQ(kmd::drm_cu_active_number(rdna3.device.simd_count, rdna3.device.simd_per_cu), 96u);
  EXPECT_EQ(kmd::external_rev_id_for_gfx_target_version(rdna3.device.gfx_target_version,
                                                        rdna3.device.revision_id),
            0x1u);
  EXPECT_EQ(kmd::gfx_target_name(rdna3.device.gfx_target_version), "gfx1100");
  EXPECT_EQ(kmd::num_hw_gfx_contexts_for_gfx_target_version(rdna3.device.gfx_target_version), 8u);
  EXPECT_EQ(rdna3.soc()->num_xcds(), 1u);
  EXPECT_EQ(rdna3.soc()->xcd(0)->num_shader_engines(), 6u);
  EXPECT_EQ(rdna3.soc()->xcd(0)->shader_engine(0)->num_compute_units(), 16u);
  EXPECT_TRUE(rdna3.soc()->xcd(0)->command_processor()->packed_tid());
  EXPECT_EQ(rdna3.soc()->sdma_queue_scheduler().packet_dialect(),
            amdgpu::SdmaPacketDialect::Gfx11Plus);

  config::LoadedConfig rdna35;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1151_8060s.json", rdna35));
  EXPECT_EQ(rdna35.soc()->arch(), rocjitsu::IsaFamily::Rdna3_5);
  EXPECT_EQ(rdna35.device.gpu_id, 36524u);
  EXPECT_EQ(rdna35.device.device_id, 0x1586u);
  EXPECT_EQ(rdna35.device.family_id, 0x96u);
  EXPECT_EQ(rdna35.device.gfx_target_version, 110501u);
  EXPECT_EQ(rdna35.device.revision_id, 0u);
  EXPECT_EQ(rdna35.device.pci_revision_id, 0xd1u);
  EXPECT_EQ(rdna35.device.simd_count, 80u);
  EXPECT_EQ(rdna35.device.num_shader_engines, 2u); // 2 SEs of 2 arrays
  EXPECT_EQ(rdna35.device.num_shader_arrays_per_engine, 2u);
  EXPECT_EQ(rdna35.device.num_cu_per_sh, 10u);
  EXPECT_EQ(rdna35.device.simd_per_cu, 2u);
  EXPECT_EQ(rdna35.device.num_sdma_queues_per_engine, 6u);
  EXPECT_EQ(rdna35.device.vram_type, 12u); // AMDGPU_VRAM_TYPE_LPDDR5
  EXPECT_EQ(rdna35.device.simd_count, rdna35.device.num_shader_engines *
                                          rdna35.device.num_shader_arrays_per_engine *
                                          rdna35.device.num_cu_per_sh * rdna35.device.simd_per_cu);
  EXPECT_EQ(kmd::drm_shader_engine_count(rdna35.device.num_shader_engines *
                                             rdna35.device.num_shader_arrays_per_engine,
                                         rdna35.device.num_shader_arrays_per_engine),
            2u);
  EXPECT_EQ(kmd::drm_cu_active_number(rdna35.device.simd_count, rdna35.device.simd_per_cu), 40u);
  EXPECT_EQ(kmd::external_rev_id_for_gfx_target_version(rdna35.device.gfx_target_version,
                                                        rdna35.device.revision_id),
            0xc1u);
  EXPECT_EQ(kmd::gfx_target_name(rdna35.device.gfx_target_version), "gfx1151");
  EXPECT_EQ(kmd::num_hw_gfx_contexts_for_gfx_target_version(rdna35.device.gfx_target_version), 8u);
  EXPECT_EQ(rdna35.soc()->num_xcds(), 1u);
  EXPECT_EQ(rdna35.soc()->xcd(0)->num_shader_engines(), 2u);
  EXPECT_EQ(rdna35.soc()->xcd(0)->shader_engine(0)->num_compute_units(), 20u);
  EXPECT_TRUE(rdna35.soc()->xcd(0)->command_processor()->packed_tid());
  EXPECT_EQ(rdna35.soc()->sdma_queue_scheduler().packet_dialect(),
            amdgpu::SdmaPacketDialect::Gfx11Plus);
}

TEST(ConfigLoaderTest, EachComputeUnitUsesItsOwnXcdL2RegardlessOfDeclarationOrder) {
  const char *json = R"({
    "config_version":1,
    "vm":{"arch":"cdna3"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"cp","type":"command_processor"},
        {"name":"l2","type":"l2_cache"},
        {"name":"se0","type":"shader_engine","children":[{"name":"cu0","type":"compute_unit"}]}
      ]},
      {"name":"xcd1","type":"xcd","children":[
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[{"name":"cu0","type":"compute_unit"}]},
        {"name":"l2","type":"l2_cache"}
      ]}
    ]}}
  })";
  config::LoadedConfig loaded;
  ASSERT_TRUE(load_config_from_string_for_node_valid(loaded, json, kEmbeddedSchema, {}));
  auto *soc = loaded.soc();
  ASSERT_NE(soc, nullptr);
  ASSERT_EQ(soc->num_xcds(), 2u);
  EXPECT_NE(soc->xcd(0)->l2_cache(), soc->xcd(1)->l2_cache());
  for (auto *xcd : soc->xcds()) {
    SCOPED_TRACE(xcd->name());
    ASSERT_NE(xcd->l2_cache(), nullptr);
    ASSERT_EQ(xcd->num_shader_engines(), 1u);
    ASSERT_EQ(xcd->shader_engine(0)->num_compute_units(), 1u);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    EXPECT_EQ(cu->l2(), xcd->l2_cache());
    EXPECT_EQ(cu->instruction_cache().coherence_domain(), soc->cache_coherence());
  }
}

TEST(ConfigLoaderTest, Gfx1151Radeon8060SLoadsAndWiresAllComputeUnits) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1151_8060s.json", loaded));
  auto *soc = loaded.soc();
  ASSERT_NE(soc, nullptr);
  EXPECT_EQ(soc->arch(), rocjitsu::IsaFamily::Rdna3_5);
  EXPECT_EQ(loaded.device.marketing_name, "AMD Radeon 8060S Graphics");
  EXPECT_EQ(loaded.device.gpu_id, 36524u);
  EXPECT_EQ(loaded.device.family_id, 150u);
  EXPECT_EQ(loaded.device.gfx_target_version, 110501u);
  EXPECT_EQ(loaded.device.simd_count, 80u);
  EXPECT_EQ(loaded.device.wave_front_size, 32u);
  EXPECT_EQ(loaded.device.num_sdma_queues_per_engine, 6u);
  EXPECT_EQ(loaded.exec_mode, simdojo::ExecMode::FUNCTIONAL);

  simdojo::Topology topology;
  topology.set_root(loaded.take_root());
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(loaded.wire_links(topology, diagnostic.emitter()).succeeded())
      << diagnostic.message();

  ASSERT_EQ(soc->num_xcds(), 1u);
  auto *xcd = soc->xcd(0);
  ASSERT_EQ(xcd->num_shader_engines(), 2u);
  constexpr uint32_t kCusPerEngine = 20;
  for (uint32_t se = 0; se < xcd->num_shader_engines(); ++se) {
    SCOPED_TRACE(se);
    auto *shader_engine = xcd->shader_engine(se);
    ASSERT_EQ(shader_engine->num_compute_units(), kCusPerEngine);
    for (uint32_t cu = 0; cu < kCusPerEngine; ++cu) {
      SCOPED_TRACE(cu);
      auto *compute_unit = shader_engine->compute_unit(cu);
      const auto index = std::to_string(se * kCusPerEngine + cu);
      const auto *cp_port = compute_unit->cpl_port()->peer();
      const auto *l2_port = compute_unit->req_port()->peer();
      ASSERT_NE(cp_port, nullptr);
      ASSERT_NE(l2_port, nullptr);
      EXPECT_EQ(cp_port->owner(), xcd->command_processor());
      EXPECT_EQ(cp_port->name(), "req_" + index);
      EXPECT_EQ(l2_port->owner(), xcd->l2_cache());
      EXPECT_EQ(l2_port->name(), "cpl_" + index);
    }
  }
}

TEST(ConfigLoaderTest, Gfx1151HighSgprsAndVccStayWithinTheirWave) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1151_8060s.json", loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  // RDNA3.5 ISA section 3.3.1: s0-s105 are general-purpose registers;
  // selectors 106/107 name VCC, which has separate simulator storage.
  ASSERT_EQ(cu->config().sgprs_per_wf, 106u);
  auto *wf = cu->dispatch_wf(0, 0, 106, 8, 32);
  auto *neighbor = cu->dispatch_wf(1, 0, 106, 8, 32);
  ASSERT_NE(wf, nullptr);
  ASSERT_NE(neighbor, nullptr);
  const uint32_t base = wf->sgpr_alloc().base;
  const uint32_t neighbor_base = neighbor->sgpr_alloc().base;
  ASSERT_EQ(neighbor_base, base + 106u);
  constexpr uint32_t sentinel = 0x12345678u;
  cu->write_sgpr(neighbor_base, sentinel);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);
  // LLVM MC gfx1151 encodings exercise both the destination and source
  // selectors that the undersized 104-register profile could not back.
  constexpr std::array<uint32_t, 6> words{
      0xBEE80081u, // s_mov_b32 s104, 1
      0xBEE90082u, // s_mov_b32 s105, 2
      0xBE840068u, // s_mov_b32 s4, s104
      0xBE850069u, // s_mov_b32 s5, s105
      0xBEEA0083u, // s_mov_b32 vcc_lo, 3
      0xBE86006Au, // s_mov_b32 s6, vcc_lo
  };
  for (uint32_t word : words) {
    const std::array<uint32_t, 2> encoding{word, 0};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, encoding.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  }
  EXPECT_EQ(cu->read_sgpr(base + 104), 1u);
  EXPECT_EQ(cu->read_sgpr(base + 105), 2u);
  EXPECT_EQ(cu->read_sgpr(base + 4), 1u);
  EXPECT_EQ(cu->read_sgpr(base + 5), 2u);
  EXPECT_EQ(cu->read_sgpr(base + 6), 3u);
  EXPECT_EQ(wf->vcc(), 3u);
  EXPECT_EQ(cu->read_sgpr(neighbor_base), sentinel);
  EXPECT_EQ(neighbor->vcc(), 0u);

  EXPECT_TRUE(cu->owns_sgpr_range(*wf, base + 105, 1));
  EXPECT_FALSE(cu->owns_sgpr_range(*wf, base + 106, 1));
  amdgpu::RegisterAccess registers(*wf);
  EXPECT_EQ(registers.read_sgpr(neighbor_base), 0u);
  EXPECT_TRUE(registers.write_sgpr(neighbor_base, 0xDEADBEEFu).succeeded());
  EXPECT_FALSE(wf->instruction_execution_failed());
  EXPECT_EQ(cu->read_sgpr(neighbor_base), sentinel);
  wf->halt();
  neighbor->halt();
}

TEST(ConfigLoaderTest, BuildFromJsonString) {
  const char *json = R"({
    "config_version": 1,
    "max_ticks": 5000,
    "num_threads": 1,
    "vm": { "arch": "cdna3" },
    "topology": {
      "root": {
        "name": "soc", "type": "soc",
        "children": [
          { "name": "vram", "type": "gpu_memory" },
          {
            "name": "xcd0", "type": "xcd",
            "children": [
              { "name": "l2", "type": "l2_cache" },
              { "name": "cp", "type": "command_processor" },
              {
                "name": "se0", "type": "shader_engine",
                "children": [{
                  "name": "cu[0:3]", "type": "compute_unit",
                  "config": [
                    { "key": "num_wf_slots", "value": "20" },
                    { "key": "sgprs_per_wf", "value": "104" },
                    { "key": "vgprs_per_wf", "value": "256" },
                    { "key": "lds_size_kb", "value": "64" },
                    { "key": "functional_quantum", "value": "7" }
                  ]
                }]
              },
              {
                "name": "se1", "type": "shader_engine",
                "children": [{
                  "name": "cu[0:3]", "type": "compute_unit",
                  "config": [
                    { "key": "num_wf_slots", "value": "20" },
                    { "key": "sgprs_per_wf", "value": "104" },
                    { "key": "vgprs_per_wf", "value": "256" },
                    { "key": "lds_size_kb", "value": "64" }
                  ]
                }]
              }
            ]
          }
        ]
      },
      "links": [
        { "src": "xcd0.cp.req_0", "dst": "xcd0.se0.cu0.cpl", "latency": 1, "weight": 2 },
        { "src": "xcd0.cp.req_1", "dst": "xcd0.se0.cu1.cpl", "latency": 1, "weight": 2 },
        { "src": "xcd0.cp.req_2", "dst": "xcd0.se0.cu2.cpl", "latency": 1, "weight": 2 },
        { "src": "xcd0.cp.req_3", "dst": "xcd0.se1.cu0.cpl", "latency": 1, "weight": 2 },
        { "src": "xcd0.cp.req_4", "dst": "xcd0.se1.cu1.cpl", "latency": 1, "weight": 2 },
        { "src": "xcd0.cp.req_5", "dst": "xcd0.se1.cu2.cpl", "latency": 1, "weight": 2 },
        { "src": "xcd0.se0.cu0.req", "dst": "xcd0.l2.cpl_0", "latency": 1, "weight": 10 },
        { "src": "xcd0.se0.cu1.req", "dst": "xcd0.l2.cpl_1", "latency": 1, "weight": 10 },
        { "src": "xcd0.se0.cu2.req", "dst": "xcd0.l2.cpl_2", "latency": 1, "weight": 10 },
        { "src": "xcd0.se1.cu0.req", "dst": "xcd0.l2.cpl_3", "latency": 1, "weight": 10 },
        { "src": "xcd0.se1.cu1.req", "dst": "xcd0.l2.cpl_4", "latency": 1, "weight": 10 },
        { "src": "xcd0.se1.cu2.req", "dst": "xcd0.l2.cpl_5", "latency": 1, "weight": 10 }
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *soc = loaded.soc();

  // 1 XCD, 2 SEs, each with 3 CUs.
  auto *xcd = soc->xcd(0);
  EXPECT_EQ(xcd->num_shader_engines(), 2u);
  EXPECT_EQ(xcd->shader_engine(0)->num_compute_units(), 3u);
  EXPECT_EQ(xcd->shader_engine(1)->num_compute_units(), 3u);
  EXPECT_EQ(xcd->shader_engine(0)->compute_unit(0)->config().functional_quantum, 7u);
}

TEST(ConfigLoaderTest, ExecModeClockedStringSelectsClockedMode) {
  const char *json = R"({
    "config_version": 1,
    "max_ticks": 1000,
    "num_threads": 1,
    "exec_mode": "clocked",
    "vm": { "arch": "cdna3" },
    "topology": {
      "root": {
        "name": "soc", "type": "soc",
        "children": [
          { "name": "vram", "type": "gpu_memory" }
        ]
      }
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));

  EXPECT_EQ(loaded.exec_mode, simdojo::ExecMode::CLOCKED);
}

TEST(ConfigLoaderTest, ComputeUnitFunctionalQuantumUsesDeclarativeValue) {
  const char *json = R"({
    "config_version": 1,
    "max_ticks": 1000,
    "num_threads": 1,
    "vm": { "arch": "cdna3" },
    "topology": {
      "root": {
        "name": "soc", "type": "soc",
        "children": [
          { "name": "vram", "type": "gpu_memory" },
          {
            "name": "xcd0", "type": "xcd",
            "children": [
              { "name": "l2", "type": "l2_cache" },
              { "name": "cp", "type": "command_processor" },
              {
                "name": "se0", "type": "shader_engine",
                "children": [{
                  "name": "cu0", "type": "compute_unit",
                  "config": [{ "key": "functional_quantum", "value": "37" }]
                }]
              }
            ]
          }
        ]
      }
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  EXPECT_EQ(cu->functional_quantum(), 37u);
}

TEST(ConfigLoaderTest, DeviceCapabilityFieldsDefaultToAutoCompute) {
  const char *json = R"({
    "config_version": 1,
    "max_ticks": 5000,
    "num_threads": 1,
    "vm": {
      "arch": "cdna3",
      "gpu": { "device": {
        "gfx_target_version": 90500,
        "num_sdma_queues_per_engine": 8
      } }
    },
    "topology": {
      "root": {
        "name": "soc", "type": "soc",
        "children": [
          { "name": "vram", "type": "gpu_memory" },
          {
            "name": "xcd0", "type": "xcd",
            "children": [
              { "name": "l2", "type": "l2_cache" },
              { "name": "cp", "type": "command_processor" },
              { "name": "se0", "type": "shader_engine",
                "children": [{ "name": "cu0", "type": "compute_unit" }] }
            ]
          }
        ]
      },
      "links": []
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));

  // Not specified in JSON: 0 means "auto-compute" (see
  // rocjitsu::default_non_debug_capability()/debug_topology_for()).
  EXPECT_EQ(loaded.device.capability, 0u);
  EXPECT_EQ(loaded.device.capability2, 0u);
  EXPECT_EQ(loaded.device.debug_prop, 0u);
}

TEST(ConfigLoaderTest, DeviceCapabilityFieldsRoundTripFromJson) {
  const char *json = R"({
    "config_version": 1,
    "max_ticks": 5000,
    "num_threads": 1,
    "vm": {
      "arch": "cdna3",
      "gpu": { "device": {
        "gfx_target_version": 90500,
        "num_sdma_queues_per_engine": 8,
        "capability": 268468354,
        "capability2": 3,
        "debug_prop": 3119
      } }
    },
    "topology": {
      "root": {
        "name": "soc", "type": "soc",
        "children": [
          { "name": "vram", "type": "gpu_memory" },
          {
            "name": "xcd0", "type": "xcd",
            "children": [
              { "name": "l2", "type": "l2_cache" },
              { "name": "cp", "type": "command_processor" },
              { "name": "se0", "type": "shader_engine",
                "children": [{ "name": "cu0", "type": "compute_unit" }] }
            ]
          }
        ]
      },
      "links": []
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));

  EXPECT_EQ(loaded.device.capability, 268468354u);
  EXPECT_EQ(loaded.device.capability2, 3u);
  EXPECT_EQ(loaded.device.debug_prop, 3119u);
}

TEST(ConfigLoaderTest, LoadsDbtOnlyConfigWithoutVmOrTopology) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
      "config_version": 1,
      "dbt_guest": {
        "enabled": true,
        "guest_isa": "gfx950",
        "host_isa": "gfx1201",
        "host_gpu_id": 8716,
        "log_level": 2,
        "signal_backtrace": true,
        "guest_device": {
          "gpu_id": 38144,
          "gfx_target_version": 90500,
          "vendor_id": 4098,
          "device_id": 30112,
          "family_id": 160,
          "unique_id": 5929628898254127105,
          "marketing_name": "AMD Instinct MI350X",
          "drm_render_minor": 191,
          "simd_count": 64,
          "num_shader_engines": 2,
          "num_shader_arrays_per_engine": 2,
          "num_cu_per_sh": 4,
          "local_mem_size": 309237645312,
          "num_sdma_queues_per_engine": 8
        }
      }
    })"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  auto dbt = std::move(dbt_result).value();

  EXPECT_TRUE(dbt.enabled);
  EXPECT_EQ(dbt.guest_isa, "gfx950");
  EXPECT_EQ(dbt.host.isa, "gfx1201");
  EXPECT_EQ(dbt.host.gpu_id, 8716u);
  EXPECT_EQ(dbt.host.backend, config::DbtExecutionBackend::Hardware);
  EXPECT_EQ(dbt.log_level, 2);
  EXPECT_TRUE(dbt.signal_backtrace);
  ASSERT_TRUE(dbt.guest_device.present);
  EXPECT_EQ(dbt.guest_device.gpu_id, 38144u);
  EXPECT_EQ(dbt.guest_device.gfx_target_version, 90500u);
  EXPECT_EQ(dbt.guest_device.marketing_name, "AMD Instinct MI350X");
  EXPECT_EQ(dbt.guest_device.drm_render_minor, 191u);
  EXPECT_EQ(dbt.guest_device.simd_count,
            dbt.guest_device.num_shader_engines * dbt.guest_device.num_shader_arrays_per_engine *
                dbt.guest_device.num_cu_per_sh * dbt.guest_device.simd_per_cu);
  EXPECT_EQ(dbt.guest_device.num_shader_arrays_per_engine, 2u);
  EXPECT_EQ(dbt.guest_device.local_mem_size, 309237645312ULL);
  EXPECT_EQ(dbt.guest_device.num_sdma_queues_per_engine, 8u);
  // Revisions default to Unspecified when the config omits them.
  EXPECT_EQ(dbt.guest_revision, config::DbtSiliconRevision::Unspecified);
  EXPECT_EQ(dbt.host_revision, config::DbtSiliconRevision::Unspecified);
}

TEST(ConfigLoaderTest, RejectsMissingOrZeroSdmaQueuesWhenRegularEnginesArePresent) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile missing;
  ASSERT_TRUE(write_temp_config(missing, R"({
      "config_version": 1,
      "dbt_guest": {
        "guest_device": {
          "num_sdma_engines": 1
        }
      }
    })"));
  test::ScopedTempFile zero;
  ASSERT_TRUE(write_temp_config(zero, R"({
      "config_version": 1,
      "dbt_guest": {
        "guest_device": {
          "num_sdma_engines": 1,
          "num_sdma_queues_per_engine": 0
        }
      }
    })"));

  for (const auto &path : {missing.path(), zero.path()}) {
    auto result = config::load_dbt_guest_config_from_file(path, config_diagnostic.emitter());
    EXPECT_TRUE(result.failed());
    EXPECT_THAT(config_diagnostic.message(),
                testing::AllOf(testing::HasSubstr("dbt_guest.guest_device."),
                               testing::HasSubstr("num_sdma_queues_per_engine")));
  }
}

TEST(ConfigLoaderTest, SdmaQueueValidationIdentifiesVmDevicePath) {
  util::StringDiagnostic config_diagnostic;
  const char *json = R"({
    "config_version": 1,
    "max_ticks": 1,
    "num_threads": 1,
    "vm": {
      "arch": "cdna3",
      "gpu": { "device": { "num_sdma_engines": 1 } }
    },
    "topology": {
      "root": {
        "name": "soc", "type": "soc",
        "children": [
          { "name": "vram", "type": "gpu_memory" },
          {
            "name": "xcd0", "type": "xcd",
            "children": [
              { "name": "l2", "type": "l2_cache" },
              { "name": "cp", "type": "command_processor" },
              { "name": "se0", "type": "shader_engine",
                "children": [{ "name": "cu0", "type": "compute_unit" }] }
            ]
          }
        ]
      },
      "links": []
    }
  })";

  auto result =
      config::load_config_from_string(json, rocjitsu::kEmbeddedSchema, config_diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(config_diagnostic.message(),
              testing::AllOf(testing::HasSubstr("vm.gpu.device."),
                             testing::HasSubstr("num_sdma_queues_per_engine")));
}

TEST(ConfigLoaderTest, AllowsZeroSdmaQueuesWithoutRegularEngines) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
      "config_version": 1,
      "dbt_guest": {
        "guest_device": {
          "num_sdma_engines": 0,
          "num_sdma_queues_per_engine": 0
        }
      }
    })"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  auto dbt = std::move(dbt_result).value();

  ASSERT_TRUE(dbt.guest_device.present);
  EXPECT_EQ(dbt.guest_device.num_sdma_engines, 0u);
  EXPECT_EQ(dbt.guest_device.num_sdma_queues_per_engine, 0u);
}

TEST(ConfigLoaderTest, DefaultKfdDeviceHasNoRegularSdmaQueueSchedulers) {
  const config::KfdDeviceConfig device;

  EXPECT_EQ(device.num_sdma_engines, 0u);
  EXPECT_EQ(device.num_sdma_queues_per_engine, 0u);
}

TEST(ConfigLoaderTest, ShippedDevicesDeclareSdmaQueues) {
  unsigned checked = 0;
  for (const auto &entry : std::filesystem::directory_iterator(CONFIG_DIR_PATH)) {
    if (entry.path().extension() != ".json") {
      continue;
    }

    const std::string name = entry.path().filename().string();
    SCOPED_TRACE(name);
    if (name.rfind("guest_", 0) == 0) {
      util::StringDiagnostic dbt_diagnostic;
      auto dbt_result =
          config::load_dbt_guest_config_from_file(entry.path().string(), dbt_diagnostic.emitter());
      ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
      auto dbt = std::move(dbt_result).value();
      ASSERT_TRUE(dbt.guest_device.present);
      ASSERT_NE(dbt.guest_device.num_sdma_engines, 0u);
      EXPECT_NE(dbt.guest_device.num_sdma_queues_per_engine, 0u);
    } else {
      config::LoadedConfig loaded;
      if (name == "gfx1250_mi455x_kmd_2node_net.json" ||
          name == "gfx1250_mi455x_kmd_4node_2gpu_if.json") {
        ASSERT_TRUE(test::load_valid_config_for_node(entry.path().string(), loaded, "node0"));
      } else {
        ASSERT_TRUE(test::load_valid_config(entry.path().string(), loaded));
      }
      ASSERT_TRUE(loaded.device.present);
      ASSERT_NE(loaded.device.num_sdma_engines, 0u);
      EXPECT_NE(loaded.device.num_sdma_queues_per_engine, 0u);
    }
    ++checked;
  }

  EXPECT_GE(checked, 12u) << "expected every shipped device config to be discovered";
}

#if defined(RJ_DAEMON_LOGGING_CONFIG_PATH) && defined(RJ_LOGGING_CONFIG_PATH) &&                   \
    defined(RJ_INSTALLED_LOGGING_CONFIG_PATH)
TEST(ConfigLoaderTest, GeneratedDeviceConfigsDeclareSdmaQueues) {
  const std::string paths[] = {
      RJ_DAEMON_LOGGING_CONFIG_PATH,
      RJ_LOGGING_CONFIG_PATH,
      RJ_INSTALLED_LOGGING_CONFIG_PATH,
  };

  for (const std::string &path : paths) {
    SCOPED_TRACE(path);
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config(path, loaded));
    ASSERT_TRUE(loaded.device.present);
    ASSERT_NE(loaded.device.num_sdma_engines, 0u);
    EXPECT_NE(loaded.device.num_sdma_queues_per_engine, 0u);
  }
}

#endif

TEST(ConfigLoaderTest, ShippedGfx950GuestsUseCapturedSdmaQueueCount) {
  unsigned checked = 0;
  for (const auto &entry : std::filesystem::directory_iterator(CONFIG_DIR_PATH)) {
    if (entry.path().extension() != ".json" ||
        entry.path().filename().string().rfind("guest_", 0) != 0) {
      continue;
    }

    util::StringDiagnostic dbt_diagnostic;
    auto dbt_result =
        config::load_dbt_guest_config_from_file(entry.path().string(), dbt_diagnostic.emitter());
    ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
    auto dbt = std::move(dbt_result).value();
    if (dbt.guest_isa != "gfx950") {
      continue;
    }

    SCOPED_TRACE(entry.path().filename().string());
    ASSERT_TRUE(dbt.guest_device.present);
    EXPECT_EQ(dbt.guest_device.device_id, 30112u);
    EXPECT_EQ(dbt.guest_device.num_sdma_queues_per_engine, 8u);
    ++checked;
  }

  EXPECT_GE(checked, 3u) << "expected every shipped gfx950 guest config to be discovered";
}

TEST(ConfigLoaderTest, LoadsDbtGuestSiliconRevisions) {
  // gfx1250 A0 and B0 share an ELF machine ID, so the configured revisions
  // select the B0-to-A0 translation profile.
  //
  // This also pins guest_isa == host_isa as a legal configuration. The hook
  // layer resolves the resulting agent-role overlap by matching the host first
  // (only the host carries the node-id constraint) rather than by rejecting the
  // config here, which would foreclose this profile.
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
      "config_version": 1,
      "dbt_guest": {
        "enabled": true,
        "guest_isa": "gfx1250",
        "host_isa": "gfx1250",
        "guest_revision": "gfx1250_b0",
        "host_revision": "gfx1250_a0"
      }
    })"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  auto dbt = std::move(dbt_result).value();

  EXPECT_EQ(dbt.guest_revision, config::DbtSiliconRevision::Gfx1250B0);
  EXPECT_EQ(dbt.host_revision, config::DbtSiliconRevision::Gfx1250A0);
}

TEST(ConfigLoaderTest, RejectsInvalidDbtGuestFlatBufferEnums) {
  // JSON parsing rejects unknown enum names before conversion. Build the
  // tables directly to cover each conversion failure independently.
  for (unsigned field = 0; field < 3; ++field) {
    SCOPED_TRACE(field);
    flatbuffers::FlatBufferBuilder builder;
    fb::DbtGuestConfigBuilder guest_builder(builder);
    if (field == 0) {
      guest_builder.add_execution_backend(static_cast<fb::DbtExecutionBackend>(127));
    } else if (field == 1) {
      guest_builder.add_guest_revision(static_cast<fb::DbtSiliconRevision>(127));
    } else {
      guest_builder.add_host_revision(static_cast<fb::DbtSiliconRevision>(127));
    }
    builder.Finish(guest_builder.Finish());

    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(config::dbt_guest_from_fb(
                    flatbuffers::GetRoot<fb::DbtGuestConfig>(builder.GetBufferPointer()),
                    diagnostic.emitter())
                    .failed());
    EXPECT_EQ(diagnostic.message(), field == 0 ? "dbt_guest.execution_backend is invalid"
                                               : "dbt_guest silicon revision is invalid");
  }
}

TEST(ConfigLoaderTest, RejectsDbtGuestDeviceWithInconsistentSimdCount) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
      "config_version": 1,
      "dbt_guest": {
        "enabled": true,
        "guest_isa": "gfx950",
        "host_isa": "gfx1201",
        "guest_device": {
          "gpu_id": 38144,
          "gfx_target_version": 90500,
          "simd_count": 1024,
          "num_shader_engines": 4,
          "num_cu_per_sh": 4,
          "simd_per_cu": 4,
          "num_sdma_queues_per_engine": 8
        }
      }
    })"));

  EXPECT_TRUE(
      config::load_dbt_guest_config_from_file(file.path(), config_diagnostic.emitter()).failed());
  EXPECT_THAT(config_diagnostic.message(),
              testing::HasSubstr("dbt_guest.guest_device simd_count (1024) must equal"));
}

TEST(ConfigLoaderTest, LoadsDbtGuestThroughFullConfigLoader) {
  std::ifstream base(CONFIG_DIR_PATH + "/gfx1201_r9700.json");
  ASSERT_TRUE(base.is_open());
  std::string json((std::istreambuf_iterator<char>(base)), std::istreambuf_iterator<char>());
  const size_t insert_pos = json.find('{');
  ASSERT_NE(insert_pos, std::string::npos);
  json.insert(insert_pos + 1, R"(
    "dbt_guest": {
      "enabled": true,
      "guest_isa": "gfx950",
      "host_isa": "gfx1201",
      "host_gpu_id": 8716,
      "log_level": 2,
      "signal_backtrace": true,
      "guest_device": {
        "gpu_id": 38144,
        "gfx_target_version": 90500,
        "vendor_id": 4098,
        "device_id": 30112,
        "family_id": 160,
        "unique_id": 5929628898254127105,
        "marketing_name": "AMD Instinct MI350X",
        "drm_render_minor": 191,
        "simd_count": 64,
        "num_shader_engines": 2,
        "num_shader_arrays_per_engine": 2,
        "num_cu_per_sh": 4,
        "local_mem_size": 309237645312,
        "num_sdma_queues_per_engine": 8
      }
    },
  )");

  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, json));
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(file.path(), loaded));

  EXPECT_TRUE(loaded.dbt_guest.enabled);
  EXPECT_EQ(loaded.dbt_guest.guest_isa, "gfx950");
  EXPECT_EQ(loaded.dbt_guest.host.isa, "gfx1201");
  EXPECT_EQ(loaded.dbt_guest.host.gpu_id, 8716u);
  EXPECT_EQ(loaded.dbt_guest.host.backend, config::DbtExecutionBackend::Hardware);
  EXPECT_EQ(loaded.dbt_guest.log_level, 2);
  EXPECT_TRUE(loaded.dbt_guest.signal_backtrace);
  ASSERT_TRUE(loaded.dbt_guest.guest_device.present);
  EXPECT_EQ(loaded.dbt_guest.guest_device.gpu_id, 38144u);
  EXPECT_EQ(loaded.dbt_guest.guest_device.gfx_target_version, 90500u);
  EXPECT_EQ(loaded.dbt_guest.guest_device.marketing_name, "AMD Instinct MI350X");
}

TEST(ConfigLoaderTest, DbtGuestRequiresConfigVersion) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({"dbt_guest":{"enabled":false}})"));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(config::load_dbt_guest_config_from_file(file.path(), diagnostic.emitter()).failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("missing required config_version"));
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("only integer 1 is supported"));
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr(std::string(config::kConfigVersionGuide)));
}

TEST(ConfigLoaderTest, MissingDbtGuestConfigReturnsDefaults) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({"config_version":1})"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  auto dbt = std::move(dbt_result).value();

  EXPECT_FALSE(dbt.enabled);
  EXPECT_TRUE(dbt.guest_isa.empty());
  EXPECT_TRUE(dbt.host.isa.empty());
  EXPECT_EQ(dbt.host.gpu_id, 0u);
  EXPECT_EQ(dbt.host.backend, config::DbtExecutionBackend::Hardware);
  EXPECT_EQ(dbt.log_level, 0);
  EXPECT_FALSE(dbt.signal_backtrace);
  EXPECT_FALSE(dbt.guest_device.present);
}

TEST(ConfigLoaderTest, MissingDbtGuestDeviceLeavesDeviceAbsent) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "host_cpu_level": "scalar",
        "dbt_guest": {
          "enabled": true,
          "guest_isa": "gfx950",
          "host_isa": "gfx1201"
        }
      })"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  auto dbt = std::move(dbt_result).value();

  EXPECT_TRUE(dbt.enabled);
  EXPECT_EQ(dbt.host_cpu_flags, RJ_INTERNAL_CPU_BASELINE);
  EXPECT_EQ(dbt.guest_isa, "gfx950");
  EXPECT_EQ(dbt.host.isa, "gfx1201");
  EXPECT_FALSE(dbt.guest_device.present);
}

TEST(ConfigHelperTest, MissingFileDiagnosticIncludesPath) {
  test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rocjitsu-config-missing-"));
  const std::string path = directory.path() + "/missing.json";
  util::StringDiagnostic diagnostic;
  auto result = config::read_config_file(path, diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_EQ(diagnostic.message(), "Cannot open file: " + path);
}

TEST(ConfigHelperTest, DirectoryReadFailureDiagnosticIncludesPath) {
  test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rocjitsu-config-read-error-"));
  util::StringDiagnostic diagnostic;
  util::FailureOr<std::string> result =
      config::read_config_file(directory.path(), diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_EQ(diagnostic.message(), "Cannot read file: " + directory.path());
}

TEST(ConfigHelperTest, EmptyFileReadSucceedsWithoutDiagnostic) {
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-config-empty-"));
  util::StringDiagnostic diagnostic;
  util::FailureOr<std::string> result = config::read_config_file(file.path(), diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  EXPECT_TRUE(result.value().empty());
  EXPECT_TRUE(diagnostic.message().empty());
}

TEST(ConfigHelperTest, ParserFailuresDoNotInvokeCallback) {
  struct Case {
    const char *json;
    const char *schema;
    const char *message;
  };
  for (const auto &test_case :
       {Case{"{}", "invalid schema", "Failed to parse schema:"},
        Case{"{", kEmbeddedSchema, "Failed to parse JSON config:"},
        Case{"{}", kEmbeddedSchema, "missing required config_version"},
        Case{R"({"vm":{"config_version":1}})", kEmbeddedSchema, "missing required config_version"},
        Case{R"({"config_version":0})", kEmbeddedSchema, "config_version 0"},
        Case{R"({"config_version":2})", kEmbeddedSchema,
             "config_version 2 (only integer 1 is supported). See "
             "https://rocm.github.io/rocm-systems/rocjitsu/configuration/#config-version"},
        Case{R"({"config_version":"1"})", kEmbeddedSchema, "only integer 1 is supported"},
        Case{R"({"config_version":true})", kEmbeddedSchema, "only integer 1 is supported"},
        Case{R"({"config_version":1.0})", kEmbeddedSchema, "only integer 1 is supported"},
        Case{R"({"config_version":null})", kEmbeddedSchema, "only integer 1 is supported"},
        Case{R"({"config_version":1,"config_version":2})", kEmbeddedSchema, "config_version"}}) {
    SCOPED_TRACE(test_case.message);
    util::StringDiagnostic diagnostic;
    unsigned calls = 0;
    auto result = config::with_parsed_simulation_config_json(
        test_case.json, test_case.schema, diagnostic.emitter(),
        [&](const fb::SimulationConfig *) -> util::FailureOr<uint32_t> {
          ++calls;
          return 7u;
        });
    EXPECT_TRUE(result.failed());
    EXPECT_EQ(calls, 0u);
    EXPECT_THAT(diagnostic.message(), testing::HasSubstr(test_case.message));
  }
}

TEST(ConfigHelperTest, UnversionedSchemaMismatchIncludesMigrationGuide) {
  util::StringDiagnostic diagnostic;
  auto result = config::with_parsed_simulation_config_json(
      R"({"num_threads":"auto"})", kEmbeddedSchema, diagnostic.emitter(),
      [](const fb::SimulationConfig *) { return util::Result::success(); });
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("Failed to parse JSON config:"));
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("missing required config_version"));
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("only integer 1 is supported"));
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("configuration/#config-version"));
}

TEST(ConfigHelperTest, ParserReturnsCallbackValue) {
  util::StringDiagnostic diagnostic;
  unsigned calls = 0;
  auto result = config::with_parsed_simulation_config_json(
      R"({"config_version":1})", kEmbeddedSchema, diagnostic.emitter(),
      [&](const fb::SimulationConfig *parsed) -> util::FailureOr<uint32_t> {
        ++calls;
        return parsed->cpu_dispatch_threads();
      });
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  EXPECT_EQ(result.value(), 1u);
  EXPECT_EQ(calls, 1u);
  EXPECT_TRUE(diagnostic.message().empty());
}

TEST(ConfigHelperTest, ParserPropagatesCallbackFailureWithoutRepeatingDiagnostic) {
  std::vector<std::string> messages;
  auto sink = [&](std::string_view message) { messages.emplace_back(message); };
  util::DiagnosticEmitter emit_error(sink);
  auto result = config::with_parsed_simulation_config_json(
      R"({"config_version":1})", kEmbeddedSchema, emit_error,
      [&](const fb::SimulationConfig *) -> util::FailureOr<uint32_t> {
        return emit_error.emit() << "callback failed";
      });
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(messages, testing::ElementsAre("callback failed"));
}

TEST(ConfigHelperTest, NullKfdDeviceSuccessfullyReturnsDefaults) {
  util::StringDiagnostic diagnostic;
  auto result = config::kfd_device_from_fb(nullptr, "vm.gpu.device", diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  const config::KfdDeviceConfig defaults;
  EXPECT_EQ(result.value().present, defaults.present);
  EXPECT_EQ(result.value().num_sdma_engines, defaults.num_sdma_engines);
  EXPECT_EQ(result.value().num_sdma_queues_per_engine, defaults.num_sdma_queues_per_engine);
  EXPECT_TRUE(diagnostic.message().empty());
}

TEST(ConfigLoaderTest, RuntimeConfigDistinguishesAbsentHandoffFromMissingConfig) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-missing-config-"));
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
  test::ScopedEnvironmentVariable invocation_dir(kRpcInvocationDirEnv, runtime.path());
  util::StringDiagnostic diagnostic;
  auto absent = config::load_dbt_guest_config_from_runtime_config(diagnostic.emitter());
  ASSERT_TRUE(absent.succeeded()) << diagnostic.message();
  EXPECT_FALSE(absent.value().has_value());
  const std::string missing_path = runtime.path() + "/missing.json";
  {
    std::ofstream handoff(std::filesystem::path(runtime.path()) / "config_path");
    handoff << missing_path << '\n';
  }
  auto missing = config::load_dbt_guest_config_from_runtime_config(diagnostic.emitter());
  EXPECT_TRUE(missing.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr(missing_path));
}

TEST(ConfigLoaderTest, MalformedDbtGuestConfigReturnsFailure) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({ "config_version": 1, "dbt_guest": )"));

  auto result = config::load_dbt_guest_config_from_file(file.path(), config_diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(config_diagnostic.message(), testing::HasSubstr("Failed to parse JSON config"));
}

TEST(ConfigLoaderTest, LoadsSimulatorDbtBackendConfig) {
  test::ScopedTempFile external_file;
  ASSERT_TRUE(write_temp_config(external_file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "guest_isa": "gfx950",
          "host_isa": "gfx942",
          "execution_backend": "simulator",
          "simulator_config": "gfx942_cdna3_kmd.json"
        }
      })"));
  test::ScopedTempFile self_contained_file;
  ASSERT_TRUE(write_temp_config(self_contained_file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "guest_isa": "gfx950",
          "host_isa": "gfx942",
          "execution_backend": "simulator"
        }
      })"));

  util::StringDiagnostic external_diagnostic;
  auto external_result =
      config::load_dbt_guest_config_from_file(external_file.path(), external_diagnostic.emitter());
  ASSERT_TRUE(external_result.succeeded()) << external_diagnostic.message();
  auto external = std::move(external_result).value();
  util::StringDiagnostic self_contained_diagnostic;
  auto self_contained_result = config::load_dbt_guest_config_from_file(
      self_contained_file.path(), self_contained_diagnostic.emitter());
  ASSERT_TRUE(self_contained_result.succeeded()) << self_contained_diagnostic.message();
  auto self_contained = std::move(self_contained_result).value();

  EXPECT_EQ(external.host.isa, "gfx942");
  EXPECT_EQ(external.host.backend, config::DbtExecutionBackend::Simulator);
  EXPECT_EQ(external.host.simulator_config_path, "gfx942_cdna3_kmd.json");
  EXPECT_EQ(self_contained.host.backend, config::DbtExecutionBackend::Simulator);
  EXPECT_TRUE(self_contained.host.simulator_config_path.empty());
}

TEST(ConfigLoaderTest, LoadsExplicitHardwareDbtBackendConfig) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "execution_backend": "hardware"
        }
      })"));

  util::StringDiagnostic dbt_diagnostic;
  auto dbt_result = config::load_dbt_guest_config_from_file(file.path(), dbt_diagnostic.emitter());
  ASSERT_TRUE(dbt_result.succeeded()) << dbt_diagnostic.message();
  auto dbt = std::move(dbt_result).value();

  EXPECT_EQ(dbt.host.backend, config::DbtExecutionBackend::Hardware);
}

TEST(ConfigLoaderTest, AppliesResolvedDbtHostGpuId) {
  config::DbtGuestConfig automatic;
  automatic.enabled = true;
  automatic.host.backend = config::DbtExecutionBackend::Hardware;
  config::DbtGuestConfig explicit_id = automatic;
  explicit_id.host.gpu_id = 8716;
  config::DbtGuestConfig simulator = automatic;
  simulator.host.backend = config::DbtExecutionBackend::Simulator;

  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(
      config::apply_resolved_dbt_host_gpu_id(automatic, "28851", diagnostic.emitter()).succeeded())
      << diagnostic.message();
  ASSERT_TRUE(config::apply_resolved_dbt_host_gpu_id(explicit_id, "28851", diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  ASSERT_TRUE(
      config::apply_resolved_dbt_host_gpu_id(simulator, "28851", diagnostic.emitter()).succeeded())
      << diagnostic.message();

  EXPECT_EQ(automatic.host.gpu_id, 28851u);
  EXPECT_EQ(explicit_id.host.gpu_id, 8716u);
  EXPECT_EQ(simulator.host.gpu_id, 28851u);
}

TEST(ConfigLoaderTest, RejectsInvalidResolvedDbtHostGpuId) {
  const std::array<std::string_view, 5> invalid_values = {"", "0", "not-a-number", "28851 trailing",
                                                          "4294967296"};
  for (std::string_view value : invalid_values) {
    config::DbtGuestConfig dbt;
    dbt.enabled = true;
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(config::apply_resolved_dbt_host_gpu_id(dbt, value, diagnostic.emitter()).failed())
        << value;
    EXPECT_EQ(diagnostic.message(), "runtime config handoff must contain a nonzero KFD gpu_id");
    EXPECT_EQ(dbt.host.gpu_id, 0u);
  }
}

TEST(ConfigLoaderTest, ExplicitDbtHostGpuIdOverridesResolvedHandoff) {
  config::DbtGuestConfig dbt;
  dbt.enabled = true;
  dbt.host.gpu_id = 8716;

  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(
      config::apply_resolved_dbt_host_gpu_id(dbt, "invalid-but-ignored", diagnostic.emitter())
          .succeeded());
  EXPECT_EQ(dbt.host.gpu_id, 8716u);
}

TEST(ConfigLoaderTest, ParsesRuntimeConfigHandoff) {
  const auto dbt = config::parse_dbt_runtime_config_handoff("/tmp/config.json\r\n28851\r\n");
  ASSERT_TRUE(dbt);
  EXPECT_EQ(dbt->config_path, "/tmp/config.json");
  ASSERT_TRUE(dbt->resolved_gpu_id);
  EXPECT_EQ(*dbt->resolved_gpu_id, "28851");

  const auto non_dbt = config::parse_dbt_runtime_config_handoff("/tmp/config.json");
  ASSERT_TRUE(non_dbt);
  EXPECT_EQ(non_dbt->config_path, "/tmp/config.json");
  EXPECT_FALSE(non_dbt->resolved_gpu_id);

  const auto newline_terminated = config::parse_dbt_runtime_config_handoff("/tmp/config.json\n");
  ASSERT_TRUE(newline_terminated);
  EXPECT_FALSE(newline_terminated->resolved_gpu_id);
  EXPECT_FALSE(config::parse_dbt_runtime_config_handoff("\n28851\n"));
}

TEST(ConfigLoaderTest, RoundTripsRuntimeConfigHandoff) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-round-trip-"));
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
  config::DbtGuestConfig dbt;
  dbt.enabled = true;
  dbt.host.gpu_id = 28851;

  const std::filesystem::path invocation_dir = rocjitsu::rpc_invocation_runtime_dir(getpid());
  ASSERT_TRUE(config::write_dbt_runtime_config_handoff("/tmp/config.json", dbt, invocation_dir));
  std::ifstream handoff(rocjitsu::rpc_invocation_config_file_path(getpid()));
  const std::string contents((std::istreambuf_iterator<char>(handoff)),
                             std::istreambuf_iterator<char>());
  const auto parsed = config::parse_dbt_runtime_config_handoff(contents);

  ASSERT_TRUE(parsed);
  EXPECT_EQ(parsed->config_path, "/tmp/config.json");
  ASSERT_TRUE(parsed->resolved_gpu_id);
  EXPECT_EQ(*parsed->resolved_gpu_id, "28851");
}

TEST(EffectiveConfigTest, TopLevelFieldRemovalAcceptsEmptyObject) {
  util::StringDiagnostic diagnostic;
  auto stripped = config::json_without_top_level_fields("{}", config::kPluginOwnedTopLevelFields,
                                                        diagnostic.emitter());

  ASSERT_TRUE(stripped.succeeded()) << diagnostic.message();
  EXPECT_EQ(stripped.value(), "{}");
}

TEST(EffectiveConfigTest, ReplacesTheBudgetAndLeavesEveryOtherFieldAsWritten) {
  const std::string json = R"({
  "config_version": 1,
  "max_ticks": 4,
  "cpu_thread_budget": 32,
  "num_threads": 2
})";

  FailureOr<std::string> rewritten = config::json_with_cpu_thread_budget(json, 4);
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_EQ(rewritten.value(), R"({
  "config_version": 1,
  "max_ticks": 4,
  "cpu_thread_budget": 4,
  "num_threads": 2
})");
}

TEST(EffectiveConfigTest, AddsTheBudgetToConfigsThatDoNotAskForOne) {
  FailureOr<std::string> inserted =
      config::json_with_cpu_thread_budget(R"({"config_version":1})", 8);
  ASSERT_TRUE(inserted.succeeded());
  EXPECT_EQ(inserted.value(), R"({"cpu_thread_budget": 8,"config_version":1})");

  FailureOr<std::string> prefixed =
      config::json_with_cpu_thread_budget(R"({"config_version":1,"num_threads": 2})", 8);
  ASSERT_TRUE(prefixed.succeeded());
  EXPECT_EQ(prefixed.value(), R"({"cpu_thread_budget": 8,"config_version":1,"num_threads": 2})");
}

// The nested name is an unknown field the config parser discards, so only the scanner
// can tell the two apart -- and picking the wrong one would silently launch under the
// config's own budget instead of the requested one.
TEST(EffectiveConfigTest, SetsTheTopLevelBudgetAndNotANestedFieldOfTheSameName) {
  FailureOr<std::string> rewritten = config::json_with_cpu_thread_budget(
      R"({"config_version":1,"vm": {"cpu_thread_budget": 1}})", 6);
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_EQ(rewritten.value(),
            R"({"cpu_thread_budget": 6,"config_version":1,"vm": {"cpu_thread_budget": 1}})");
}

TEST(EffectiveConfigTest, AcceptsTheCommentsAndBareKeysTheConfigParserAccepts) {
  FailureOr<std::string> rewritten = config::json_with_cpu_thread_budget(
      "{\n  config_version: 1,\n  // ceiling\n  cpu_thread_budget: 32\n}", 2);
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_EQ(rewritten.value(), "{\n  config_version: 1,\n  // ceiling\n  cpu_thread_budget: 2\n}");
}

TEST(EffectiveConfigTest, PreservesCommentsAdjacentToScalarValues) {
  FailureOr<std::string> block_comment = config::json_with_cpu_thread_budget(
      R"({"config_version":1,"cpu_thread_budget":32/*,}*/})", 4);
  ASSERT_TRUE(block_comment.succeeded());
  EXPECT_EQ(block_comment.value(), R"({"config_version":1,"cpu_thread_budget":4/*,}*/})");

  FailureOr<std::string> line_comment = config::json_with_cpu_thread_budget(
      "{\"config_version\":1,\"cpu_thread_budget\":32// ceiling\n}", 4);
  ASSERT_TRUE(line_comment.succeeded());
  EXPECT_EQ(line_comment.value(), "{\"config_version\":1,\"cpu_thread_budget\":4// ceiling\n}");
}

TEST(EffectiveConfigTest, MatchesSingleQuotedAndEscapedQuotedFieldNames) {
  FailureOr<std::string> single_quoted =
      config::json_with_cpu_thread_budget(R"({"config_version":1,'cpu_thread_budget':32})", 4);
  ASSERT_TRUE(single_quoted.succeeded());
  EXPECT_EQ(single_quoted.value(), R"({"config_version":1,'cpu_thread_budget':4})");

  FailureOr<std::string> escaped =
      config::json_with_cpu_thread_budget(R"({"config_version":1,"cpu_thread_budge\u0074":32})", 4);
  ASSERT_TRUE(escaped.succeeded());
  EXPECT_EQ(escaped.value(), R"({"config_version":1,"cpu_thread_budge\u0074":4})");
}

TEST(EffectiveConfigTest, ReportsAnUnknownFieldNameEscape) {
  util::StringDiagnostic diagnostic;
  FailureOr<std::string> rewritten =
      config::json_with_cpu_thread_budget(R"({"cpu_thread_budget\q": 1})", 4, diagnostic.emitter());
  EXPECT_TRUE(rewritten.failed());
  EXPECT_EQ(diagnostic.message(), "unknown escape code in string constant");
}

TEST(EffectiveConfigTest, CombinesWaitCheckingAndBudgetWithoutChangingOtherFields) {
  const std::string json = R"({
  // Keep omitted automatic settings and unknown fields intact.
  config_version: 1,
  wait_checking: 'off',
  cpu_thread_budget: 32,
  future: {wait_checking: 'off'}
})";
  auto rewritten = config::json_with_launch_overrides(
      json, {.cpu_thread_budget = 4, .wait_checking = config::WaitChecking::All});
  ASSERT_TRUE(rewritten.succeeded());
  std::string expected = json;
  ASSERT_TRUE(replace_exactly_once(expected, "wait_checking: 'off',", "wait_checking: \"all\","));
  ASSERT_TRUE(replace_exactly_once(expected, "cpu_thread_budget: 32", "cpu_thread_budget: 4"));
  EXPECT_EQ(rewritten.value(), expected);

  auto unchanged = config::json_with_launch_overrides(json, {});
  ASSERT_TRUE(unchanged.succeeded());
  EXPECT_EQ(unchanged.value(), json);
  EXPECT_TRUE(
      config::json_with_launch_overrides("[1]", {.wait_checking = config::WaitChecking::Off})
          .failed());
}

TEST(EffectiveConfigTest, DetectsRequiredExecutionPlugins) {
  util::StringDiagnostic diagnostic;
  auto none = config::json_requires_execution_plugins("{}", diagnostic.emitter());
  ASSERT_TRUE(none.succeeded()) << diagnostic.message();
  EXPECT_FALSE(none.value());

  auto required = config::json_requires_execution_plugins(R"({"required_plugins":["race"]})",
                                                          diagnostic.emitter());
  ASSERT_TRUE(required.succeeded()) << diagnostic.message();
  EXPECT_TRUE(required.value());

  auto require_all = config::json_requires_execution_plugins(
      R"({"require_all_plugins":true,"plugins":{"race":{}}})", diagnostic.emitter());
  ASSERT_TRUE(require_all.succeeded()) << diagnostic.message();
  EXPECT_TRUE(require_all.value());
}

TEST(EffectiveConfigTest, AppliesThreadLaunchOptionsWithoutChangingNestedNames) {
  const std::string json =
      R"({"config_version":1,"num_threads":8,"cpu_dispatch_threads":17,"async_helper_threads":8,"vm":{"num_threads":4}})";

  auto rewritten = config::json_with_launch_overrides(
      json, {.num_threads = 2, .cpu_dispatch_threads = 3, .async_helper_threads = 0});
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_EQ(
      rewritten.value(),
      R"({"config_version":1,"num_threads":2,"cpu_dispatch_threads":3,"async_helper_threads":0,"vm":{"num_threads":4}})");

  auto automatic_helpers = config::json_with_launch_overrides(
      R"({"config_version":1,"async_helper_threads":0})", {.async_helper_threads = -1});
  ASSERT_TRUE(automatic_helpers.succeeded());
  EXPECT_EQ(automatic_helpers.value(), R"({"config_version":1,"async_helper_threads":-1})");
}

TEST(EffectiveConfigTest, AddsLaunchPluginsAndPreservesExistingRequirements) {
  const std::string json =
      R"({"require_all_plugins": false, "required_plugins": ["site-tracer"], "plugins": {"site-tracer": {"mode": "best_effort"}}})";
  auto rewritten =
      config::json_with_launch_overrides(json, {.plugins = {"race", "instruction-mix"}});
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_NE(rewritten.value().find(R"("site-tracer": {"mode": "best_effort"})"), std::string::npos);
  EXPECT_NE(rewritten.value().find(R"("race": {})"), std::string::npos);
  EXPECT_NE(rewritten.value().find(R"("instruction-mix": {})"), std::string::npos);
  EXPECT_NE(
      rewritten.value().find(R"("required_plugins": ["site-tracer", "race", "instruction-mix"])"),
      std::string::npos);
  EXPECT_NE(rewritten.value().find(R"("require_all_plugins": false)"), std::string::npos);
  EXPECT_EQ(rewritten.value().find(R"("require_all_plugins": true)"), std::string::npos);
}

TEST(EffectiveConfigTest, KeepsExistingPluginConfigWhenLaunchPluginRepeatsIt) {
  const std::string json = R"({"plugins":{"logging":{"interval":7}}})";
  auto rewritten = config::json_with_launch_overrides(json, {.plugins = {"race", "logging"}});
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_NE(rewritten.value().find(R"("race": {})"), std::string::npos);
  EXPECT_NE(rewritten.value().find(R"("logging":{"interval":7})"), std::string::npos);
  EXPECT_EQ(rewritten.value().find(R"("logging": {})"), std::string::npos);
  EXPECT_NE(rewritten.value().find(R"("required_plugins": ["race", "logging"])"),
            std::string::npos);
}

TEST(EffectiveConfigTest, RejectsObjectRequiredPluginsForLaunchPlugins) {
  util::StringDiagnostic diagnostic;
  const std::string json = R"({"required_plugins":{"site-tracer":"race"},"plugins":{"race":{}}})";
  auto rewritten = config::json_with_launch_overrides(json, {.plugins = {"instruction-mix"}},
                                                      diagnostic.emitter());

  EXPECT_TRUE(rewritten.failed());
  EXPECT_THAT(diagnostic.message(),
              testing::HasSubstr("top-level 'required_plugins' must be an array"));
}

TEST(EffectiveConfigTest, RejectsInvalidLaunchPluginName) {
  util::StringDiagnostic diagnostic;
  auto rewritten = config::json_with_launch_overrides(R"({"plugins":{}})", {.plugins = {"../race"}},
                                                      diagnostic.emitter());
  EXPECT_TRUE(rewritten.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("invalid plugin name '../race'"));
}

TEST(EffectiveConfigTest, LaunchPluginsPreserveSystemManifestValidation) {
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  auto selected = config::json_with_local_node(fixture_json, "tray0");
  ASSERT_TRUE(selected.succeeded());

  config::LaunchOverrides overrides;
  overrides.plugins = {"race"};
  auto rewritten = config::json_with_launch_overrides(selected.value(), overrides);
  ASSERT_TRUE(rewritten.succeeded());
  rewritten.value().insert(rewritten.value().find('{') + 1, R"("sinks": {"types": ["stderr"]},)");

  util::StringDiagnostic diagnostic;
  auto graph = config::load_system_graph_from_string(rewritten.value(), rocjitsu::kEmbeddedSchema,
                                                     diagnostic.emitter());
  EXPECT_TRUE(graph.succeeded()) << diagnostic.message();
}

TEST(EffectiveConfigTest, SystemManifestRejectsTopLevelTypos) {
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  fixture_json.insert(fixture_json.find('{') + 1, R"("wait_cheking": "off",)");

  util::StringDiagnostic diagnostic;
  auto graph = config::load_system_graph_from_string(fixture_json, rocjitsu::kEmbeddedSchema,
                                                     diagnostic.emitter());
  EXPECT_TRUE(graph.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("Failed to parse JSON config"));
}

TEST(EffectiveConfigTest, GpusPerNodeUsesConfiguredLocalNode) {
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  auto selected = config::json_with_local_node(fixture_json, "tray7");
  ASSERT_TRUE(selected.succeeded());

  config::LaunchOverrides overrides;
  overrides.gpus_per_node = 2;
  auto rewritten = config::json_with_launch_overrides(selected.value(), overrides);
  ASSERT_TRUE(rewritten.succeeded());

  util::StringDiagnostic diagnostic;
  overrides.gpus_per_node = 1;
  auto mismatch =
      config::json_with_launch_overrides(selected.value(), overrides, diagnostic.emitter());
  EXPECT_TRUE(mismatch.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("selected system node has 2 GPUs"));
}

TEST(EffectiveConfigTest, GpusPerNodeRewritesLegacyConfigBeforeGraphValidation) {
  config::LaunchOverrides overrides;
  overrides.gpus_per_node = 1;

  auto oversized = config::json_with_launch_overrides(
      R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{"num_gpus":129,"device":{"gpu_id":1,"unique_id":1}}}})",
      overrides);
  ASSERT_TRUE(oversized.succeeded());
  EXPECT_THAT(oversized.value(), testing::HasSubstr(R"("num_gpus":1)"));

  auto missing_device = config::json_with_launch_overrides(
      R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{"num_gpus":2}}})", overrides);
  ASSERT_TRUE(missing_device.succeeded());
  EXPECT_THAT(missing_device.value(), testing::HasSubstr(R"("num_gpus":1)"));
}

TEST(EffectiveConfigTest, GpusPerNodeRejectsLegacyConfigWithoutDeviceIdentity) {
  config::LaunchOverrides overrides;
  overrides.gpus_per_node = 2;
  util::StringDiagnostic diagnostic;
  auto rewritten = config::json_with_launch_overrides(
      R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{}}})", overrides, diagnostic.emitter());
  EXPECT_TRUE(rewritten.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("simulation config vm.gpu has no device"));
}

TEST(SystemGraphTest, RejectsUnsupportedLegacyGpuReplication) {
  util::StringDiagnostic missing_device_diagnostic;
  auto missing_device = config::load_system_graph_from_string(
      R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{"num_gpus":2}}})",
      rocjitsu::kEmbeddedSchema, missing_device_diagnostic.emitter());
  EXPECT_TRUE(missing_device.failed());
  EXPECT_THAT(missing_device_diagnostic.message(),
              testing::HasSubstr("replication requires vm.gpu.device identity"));

  util::StringDiagnostic too_many_diagnostic;
  auto too_many = config::load_system_graph_from_string(
      R"({"config_version":1,"vm":{"arch":"cdna3","gpu":{"num_gpus":129,"device":{"gpu_id":1,"unique_id":1}}}})",
      rocjitsu::kEmbeddedSchema, too_many_diagnostic.emitter());
  EXPECT_TRUE(too_many.failed());
  EXPECT_THAT(too_many_diagnostic.message(),
              testing::HasSubstr("supports at most 128 GPU replicas"));
}

TEST(ConfigLoaderTest, WaitCheckingOverridesEveryCuAndGpu) {
  using amdgpu::MemoryWaitDiagnostics;
  using config::WaitChecking;
  for (const auto *name : {"gfx1250_mi455x_kmd_4gpu.json", "gfx1201_r9700.json"}) {
    util::StringDiagnostic source_diagnostic;
    auto source_result =
        config::read_config_file(test::config_path(name), source_diagnostic.emitter());
    ASSERT_TRUE(source_result.succeeded()) << source_diagnostic.message();
    auto source = std::move(source_result).value();
    const auto cu_pos = source.find("\"type\": \"compute_unit\"");
    ASSERT_NE(cu_pos, std::string::npos);
    const auto entries = source.find('[', source.find("\"config\"", cu_pos));
    ASSERT_NE(entries, std::string::npos);
    source.insert(entries + 1, R"(
      {"key": "memory_wait_diagnostics", "value": "off"},
      {"key": "xcnt_diagnostics", "value": "warn"},)");
    for (auto mode : {std::optional<WaitChecking>{}, std::optional{WaitChecking::Off},
                      std::optional{WaitChecking::On}, std::optional{WaitChecking::All}}) {
      SCOPED_TRACE(name);
      SCOPED_TRACE(mode ? static_cast<int>(*mode) : -1);
      auto json = config::json_with_launch_overrides(source, {.wait_checking = mode});
      ASSERT_TRUE(json.succeeded());
      config::LoadedConfig loaded;
      ASSERT_TRUE(test::load_valid_config_from_string(json.value(), loaded));
      std::vector<simdojo::Component *> components;
      loaded.build_result.root->collect_components(components);
      for (auto &build : loaded.extra_gpu_builds) {
        build.root->collect_components(components);
      }
      unsigned count = 0;
      for (auto *component : components) {
        auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(component);
        if (!cu) {
          continue;
        }
        ++count;
        const auto &config = cu->config();
        EXPECT_EQ(config.memory_wait_diagnostics, mode && *mode != WaitChecking::Off
                                                      ? MemoryWaitDiagnostics::Warn
                                                      : MemoryWaitDiagnostics::Off);
        EXPECT_EQ(config.xcnt_diagnostics, !mode || *mode == WaitChecking::All
                                               ? MemoryWaitDiagnostics::Warn
                                               : MemoryWaitDiagnostics::Off);
        EXPECT_EQ(config.xcnt_checks_enabled(), config.arch == rocjitsu::IsaFamily::Cdna5 &&
                                                    (!mode || *mode == WaitChecking::All));
      }
      EXPECT_GT(count, loaded.num_gpus);
    }
  }
}

TEST(ConfigLoaderTest, RejectsInvalidWaitChecking) {
  util::StringDiagnostic json_diagnostic;
  auto json_result =
      config::read_config_file(test::config_path("gfx942_cdna3.json"), json_diagnostic.emitter());
  ASSERT_TRUE(json_result.succeeded()) << json_diagnostic.message();
  auto json = std::move(json_result).value();
  json.insert(json.find('{') + 1, R"("wait_checking": "invalid",)");
  EXPECT_TRUE(
      config::load_config_from_string(json, kEmbeddedSchema, json_diagnostic.emitter()).failed());
  EXPECT_EQ(json_diagnostic.message(), "wait_checking must be on, off, or all");
}

TEST(ConfigLoaderTest, WaitCheckingStillRejectsInvalidPerCuSettings) {
  for (const char *key : {"memory_wait_diagnostics", "xcnt_diagnostics"}) {
    for (const char *mode : {"on", "off", "all"}) {
      SCOPED_TRACE(key);
      SCOPED_TRACE(mode);
      util::StringDiagnostic json_diagnostic;
      auto json_result = config::read_config_file(test::config_path("gfx942_cdna3.json"),
                                                  json_diagnostic.emitter());
      ASSERT_TRUE(json_result.succeeded()) << json_diagnostic.message();
      auto json = std::move(json_result).value();
      const auto cu_pos = json.find("\"type\": \"compute_unit\"");
      ASSERT_NE(cu_pos, std::string::npos);
      const auto entries = json.find('[', json.find("\"config\"", cu_pos));
      ASSERT_NE(entries, std::string::npos);
      json.insert(entries + 1, std::format(R"({{"key":"{}","value":"invalid"}},)", key));
      json.insert(json.find('{') + 1, std::format(R"("wait_checking":"{}",)", mode));
      EXPECT_TRUE(config::load_config_from_string(json, kEmbeddedSchema, json_diagnostic.emitter())
                      .failed());
      EXPECT_EQ(json_diagnostic.message(), std::string(key) + " must be warn or off");
    }
  }
}

TEST(EffectiveConfigTest, RejectsInputThatIsNotASimulationConfigObject) {
  util::StringDiagnostic diagnostic;
  FailureOr<std::string> rewritten =
      config::json_with_cpu_thread_budget("[1]", 1, diagnostic.emitter());
  EXPECT_TRUE(rewritten.failed());
  EXPECT_EQ(diagnostic.message(), "simulation config must be a JSON object");
}

TEST(EffectiveConfigTest, WritesTheLaunchCopyBesideTheInvocationHandoff) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-effective-config-"));
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
  const std::string source = test::config_path("gfx942_cdna3.json");
  util::StringDiagnostic source_before_diagnostic;
  auto source_before_result = config::read_config_file(source, source_before_diagnostic.emitter());
  ASSERT_TRUE(source_before_result.succeeded()) << source_before_diagnostic.message();
  const auto source_before = std::move(source_before_result).value();

  const std::filesystem::path invocation_dir = rocjitsu::rpc_invocation_runtime_dir(getpid());
  FailureOr<std::string> copy = config::write_effective_config(
      source, {.cpu_thread_budget = 12}, invocation_dir, config_diagnostic.emitter());
  ASSERT_TRUE(copy.succeeded());

  EXPECT_EQ(copy.value(),
            rocjitsu::rpc_invocation_runtime_dir(getpid()) + "/effective_config.json");
  auto source_after = config::read_config_file(source, config_diagnostic.emitter());
  ASSERT_TRUE(source_after.succeeded()) << config_diagnostic.message();
  EXPECT_EQ(source_after.value(), source_before);
  auto settings = config::load_execution_thread_settings(copy.value(), rocjitsu::kEmbeddedSchema,
                                                         config_diagnostic.emitter());
  ASSERT_TRUE(settings.succeeded()) << config_diagnostic.message();
  EXPECT_EQ(settings.value().request.budget, 12u);
}

TEST(EffectiveConfigTest, WritesOneNodeAndBudgetCopyWithoutChangingSource) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-node-config-"));
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
  test::ScopedTempFile source;
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  ASSERT_TRUE(write_temp_config(source, fixture_json));
  std::string before;
  ASSERT_TRUE(read_config_file_valid(before, source.path()));

  auto copy =
      config::write_effective_config(source.path(), std::optional<uint32_t>{4}, "tray7", getpid());
  ASSERT_TRUE(copy.succeeded());
  std::string after;
  ASSERT_TRUE(read_config_file_valid(after, source.path()));
  EXPECT_EQ(after, before);
  config::LoadedConfig projected;
  ASSERT_TRUE(test::load_valid_config(copy.value(), projected, 8));
  EXPECT_EQ(projected.local_node_id, "tray7");
  EXPECT_EQ(projected.num_gpus, 2u);
  EXPECT_EQ(projected.cpu_thread_budget, 4u);
}

TEST(EffectiveConfigTest, EscapesLocalNodeIdAndRejectsUnknownNode) {
  const std::string json = system_graph_test_config(R"({"nodes":[{"id":"tray\"7",
    "gpus":[{"id":"g9","gpu_id":909,"unique_id":3009,
    "location_id":1280,"drm_render_minor":130}]}]})");
  auto rewritten = config::json_with_local_node(json, "tray\"7");
  ASSERT_TRUE(rewritten.succeeded());
  EXPECT_THAT(rewritten.value(), testing::HasSubstr(R"("local_node": "tray\"7")"));
  config::LoadedConfig original;
  ASSERT_TRUE(test::load_valid_config_from_string(json, original));
  EXPECT_EQ(original.local_node_id, "tray\"7");
  config::LoadedConfig projected;
  ASSERT_TRUE(test::load_valid_config_from_string(rewritten.value(), projected));
  EXPECT_EQ(projected.local_node_id, "tray\"7");

  util::StringDiagnostic diagnostic;
  auto missing = config::json_with_local_node(json, "missing", diagnostic.emitter());
  EXPECT_TRUE(missing.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("unknown local node ID"));
}

TEST(EffectiveConfigTest, GraphFailureDoesNotPublishLaunchCopy) {
  for (bool invalid_graph : {false, true}) {
    SCOPED_TRACE(invalid_graph);
    std::string json = system_graph_test_config(kSystemGraphManifest);
    if (invalid_graph) {
      ASSERT_TRUE(
          replace_exactly_once(json, R"({"id":"tray7","gpus":)", R"({"id":"tray0","gpus":)"));
    }
    test::ScopedTempFile source;
    ASSERT_TRUE(write_temp_config(source, json));
    test::ScopedTempDirectory runtime;
    ASSERT_TRUE(runtime.initialize("rocjitsu-graph-launch-failure-"));
    test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
    std::vector<std::string> messages;
    auto sink = [&](std::string_view message) { messages.emplace_back(message); };
    const std::filesystem::path invocation_dir = rocjitsu::rpc_invocation_runtime_dir(getpid());
    const auto result = config::write_effective_config(
        source.path(), {.local_node = "missing"}, invocation_dir, util::DiagnosticEmitter(sink));
    EXPECT_TRUE(result.failed());
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_THAT(messages.front(), testing::HasSubstr(invalid_graph ? "duplicate system node id"
                                                                   : "unknown local node ID"));
    EXPECT_TRUE(std::filesystem::is_empty(runtime.path()));
    util::StringDiagnostic diagnostic;
    const auto original = config::read_config_file(source.path(), diagnostic.emitter());
    ASSERT_TRUE(original.succeeded()) << diagnostic.message();
    EXPECT_EQ(original.value(), json);
  }
}

TEST(EffectiveConfigTest, RejectsConflictingNodeSelectorInLaunchCopy) {
  std::string fixture_json;
  ASSERT_TRUE(system_graph_thread_test_config(fixture_json));
  auto source = config::json_with_local_node(fixture_json, "tray0");
  ASSERT_TRUE(source.succeeded());
  util::StringDiagnostic diagnostic;
  const auto rewritten =
      config::json_with_local_node(source.value(), "tray7", diagnostic.emitter());
  EXPECT_TRUE(rewritten.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("disagrees with config.local_node"));
}

TEST(EffectiveConfigTest, ReportsAnUnwritableRuntimeDirectory) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-effective-config-write-failure-"));
  const std::filesystem::path blocked_root = std::filesystem::path(runtime.path()) / "blocked";
  std::ofstream(blocked_root) << "not a directory";
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", blocked_root.string());

  util::StringDiagnostic diagnostic;
  const std::filesystem::path invocation_dir = rocjitsu::rpc_invocation_runtime_dir(getpid());
  FailureOr<std::string> written = config::write_effective_config(
      test::config_path("gfx942_cdna3.json"), {.cpu_thread_budget = 12}, invocation_dir,
      diagnostic.emitter());
  EXPECT_TRUE(written.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("cannot create runtime directory"));
}

// This case is registered as a native CLI test because it expects the launcher
// to have created the invocation handoff before this child process starts.
TEST(EffectiveConfigTest, ReadsNativeLaunchConfigHandoff) {
  util::StringDiagnostic config_diagnostic;
  const char *invocation_dir = std::getenv(rocjitsu::kRpcInvocationDirEnv);
  ASSERT_NE(invocation_dir, nullptr);
  ASSERT_NE(*invocation_dir, '\0');

  const std::filesystem::path invocation_path(invocation_dir);
  std::ifstream handoff(invocation_path / "config_path");
  ASSERT_TRUE(handoff.is_open());

  std::string effective_path;
  ASSERT_TRUE(std::getline(handoff, effective_path));
  ASSERT_FALSE(effective_path.empty());

  EXPECT_EQ(
      std::filesystem::absolute(effective_path).lexically_normal(),
      std::filesystem::absolute(invocation_path / config::kEffectiveConfigName).lexically_normal());
  ASSERT_TRUE(std::filesystem::exists(effective_path));

  const std::string source_path = test::config_path("gfx942_cdna3.json");
  util::StringDiagnostic source_before_diagnostic;
  auto source_before_result =
      config::read_config_file(source_path, source_before_diagnostic.emitter());
  ASSERT_TRUE(source_before_result.succeeded()) << source_before_diagnostic.message();
  const auto source_before = std::move(source_before_result).value();
  util::StringDiagnostic source_settings_diagnostic;
  auto source_settings_result = config::load_execution_thread_settings(
      source_path, rocjitsu::kEmbeddedSchema, source_settings_diagnostic.emitter());
  ASSERT_TRUE(source_settings_result.succeeded()) << source_settings_diagnostic.message();
  const auto source_settings = std::move(source_settings_result).value();
  // Default config json does not specify a budget, so 0 is the pre-launch value.
  EXPECT_EQ(source_settings.request.budget, 0u);

  util::StringDiagnostic effective_settings_diagnostic;
  auto effective_settings_result = config::load_execution_thread_settings(
      effective_path, rocjitsu::kEmbeddedSchema, effective_settings_diagnostic.emitter());
  ASSERT_TRUE(effective_settings_result.succeeded()) << effective_settings_diagnostic.message();
  const auto effective_settings = std::move(effective_settings_result).value();

  EXPECT_EQ(effective_settings.request.budget, 4u);
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config(effective_path, loaded));
  std::vector<simdojo::Component *> components;
  loaded.build_result.root->collect_components(components);
  unsigned cus = 0;
  for (auto *component : components) {
    if (auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(component)) {
      ++cus;
      EXPECT_FALSE(cu->config().memory_wait_checks_enabled());
    }
  }
  EXPECT_GT(cus, 0u);
  auto source_after = config::read_config_file(source_path, config_diagnostic.emitter());
  ASSERT_TRUE(source_after.succeeded()) << config_diagnostic.message();
  EXPECT_EQ(source_after.value(), source_before);
}

TEST(EffectiveConfigTest, ReadsSelectedNodeLaunchConfigHandoff) {
  const char *invocation_dir = std::getenv(rocjitsu::kRpcInvocationDirEnv);
  ASSERT_NE(invocation_dir, nullptr);
  ASSERT_NE(*invocation_dir, '\0');

  const std::filesystem::path invocation_path(invocation_dir);
  std::ifstream handoff(invocation_path / "config_path");
  ASSERT_TRUE(handoff.is_open());
  std::string effective_path;
  ASSERT_TRUE(std::getline(handoff, effective_path));
  EXPECT_EQ(std::filesystem::path(effective_path), invocation_path / config::kEffectiveConfigName);

  config::LoadedConfig projected;

  ASSERT_TRUE(test::load_valid_config(effective_path, projected, 8));
  EXPECT_EQ(projected.local_node_id, "tray7");
  EXPECT_EQ(projected.cpu_thread_budget, 4u);
  ASSERT_EQ(projected.devices.size(), 2u);
  EXPECT_EQ(projected.devices[0].gpu_id, 505u);
  EXPECT_EQ(projected.devices[1].gpu_id, 909u);
}

TEST(ConfigLoaderTest, RejectsUnresolvedAutomaticDbtHandoffWrite) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-unresolved-"));
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", runtime.path());
  config::DbtGuestConfig dbt;
  dbt.enabled = true;

  const std::filesystem::path invocation_dir = rocjitsu::rpc_invocation_runtime_dir(getpid());
  EXPECT_FALSE(config::write_dbt_runtime_config_handoff("/tmp/config.json", dbt, invocation_dir));
  EXPECT_FALSE(std::filesystem::exists(rocjitsu::rpc_invocation_config_file_path(getpid())));
}

TEST(ConfigLoaderTest, RuntimeConfigHandoffReportsDirectoryCreationFailure) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-write-failure-"));
  const std::filesystem::path blocked_root = std::filesystem::path(runtime.path()) / "blocked";
  std::ofstream(blocked_root) << "not a directory";
  test::ScopedEnvironmentVariable runtime_dir("ROCJITSU_RUNTIME_DIR", blocked_root.string());
  config::DbtGuestConfig dbt;
  dbt.enabled = true;
  dbt.host.gpu_id = 28851;

  const std::filesystem::path invocation_dir = rocjitsu::rpc_invocation_runtime_dir(getpid());
  EXPECT_FALSE(config::write_dbt_runtime_config_handoff("/tmp/config.json", dbt, invocation_dir));
}

TEST(ConfigLoaderTest, RejectsEmptyResolvedGpuIdLineForEnabledDbt) {
  const auto handoff = config::parse_dbt_runtime_config_handoff("/tmp/config.json\n\n");
  ASSERT_TRUE(handoff);
  ASSERT_TRUE(handoff->resolved_gpu_id);

  config::DbtGuestConfig dbt;
  dbt.enabled = true;
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(
      config::apply_resolved_dbt_host_gpu_id(dbt, *handoff->resolved_gpu_id, diagnostic.emitter())
          .failed());
  EXPECT_EQ(diagnostic.message(), "runtime config handoff must contain a nonzero KFD gpu_id");
  EXPECT_EQ(dbt.host.gpu_id, 0u);
}

TEST(ConfigLoaderTest, LoadsDbtRuntimeConfigHandoffFromInvocationDirectory) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-handoff-"));
  test::ScopedTempFile config_file;
  ASSERT_TRUE(write_temp_config(config_file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "guest_isa": "gfx950",
          "host_isa": "gfx942"
        }
      })"));
  {
    std::ofstream handoff(std::filesystem::path(runtime.path()) / "config_path");
    handoff << config_file.path() << "\n28851\n";
  }
  test::ScopedEnvironmentVariable invocation_dir(rocjitsu::kRpcInvocationDirEnv, runtime.path());

  auto loaded_result =
      config::load_dbt_guest_config_from_runtime_config(config_diagnostic.emitter());
  ASSERT_TRUE(loaded_result.succeeded()) << config_diagnostic.message();
  const auto loaded = std::move(loaded_result).value();

  ASSERT_TRUE(loaded);
  EXPECT_TRUE(loaded->enabled);
  EXPECT_EQ(loaded->host.gpu_id, 28851u);
}

// The HSA-hook half of a pair. GuestKfdConfigTest.ReadsRuntimeHandoffLargerThan4095Bytes drives
// the same oversized handoff through the other consumer -- the KFD interposer's raw read loop,
// which is where a fixed 4096-byte read once truncated it. This reader has always been an
// unbounded std::ifstream, so the case is coverage rather than a fix; what it locks down is that
// the two independent readers agree. Both are built by install_oversized_handoff() and both
// assert test::kOversizedHandoffHostGpuId, so a reader that starts resolving a different host
// GPU from identical bytes fails here or there instead of silently splitting the two layers
// onto different GPUs on a multi-GPU host.
TEST(ConfigLoaderTest, ReadsRuntimeHandoffLargerThan4095Bytes) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-oversized-"));

  // Same treatment as the KFD-side test: a temp directory already deeper than the path being
  // built is a limit of where the test runs, not a defect in the reader, so it must skip.
  const test::LongPathHandoff handoff = test::install_oversized_handoff(runtime.path(), R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "guest_isa": "gfx950",
          "host_isa": "gfx942"
        }
      })");
  if (handoff.status() == test::LongPathHandoff::Status::kSkip) {
    GTEST_SKIP() << "cannot build the oversized handoff here: " << handoff.reason();
  }
  ASSERT_TRUE(handoff.status() == test::LongPathHandoff::Status::kOk) << handoff.reason();

  const test::ScopedEnvironmentVariable invocation_dir(rocjitsu::kRpcInvocationDirEnv,
                                                       runtime.path());
  auto loaded_result =
      config::load_dbt_guest_config_from_runtime_config(config_diagnostic.emitter());
  ASSERT_TRUE(loaded_result.succeeded()) << config_diagnostic.message();
  const auto loaded = std::move(loaded_result).value();

  ASSERT_TRUE(loaded);
  EXPECT_TRUE(loaded->enabled);
  EXPECT_EQ(loaded->host.gpu_id, test::kOversizedHandoffHostGpuId);
}

TEST(ConfigLoaderTest, RejectsPathOnlyHandoffForAutomaticDbtHost) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-automatic-"));
  test::ScopedTempFile config_file;
  ASSERT_TRUE(write_temp_config(config_file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "guest_isa": "gfx950",
          "host_isa": "gfx942"
        }
      })"));
  {
    std::ofstream handoff(std::filesystem::path(runtime.path()) / "config_path");
    handoff << config_file.path() << '\n';
  }
  test::ScopedEnvironmentVariable invocation_dir(rocjitsu::kRpcInvocationDirEnv, runtime.path());

  EXPECT_TRUE(
      config::load_dbt_guest_config_from_runtime_config(config_diagnostic.emitter()).failed());
  EXPECT_EQ(config_diagnostic.message(),
            "runtime config handoff must contain a resolved KFD gpu_id for "
            "automatic DBT host selection");
}

TEST(ConfigLoaderTest, AllowsPathOnlyHandoffWithoutAutomaticDbtHost) {
  test::ScopedTempDirectory runtime;
  ASSERT_TRUE(runtime.initialize("rocjitsu-runtime-config-path-only-"));
  test::ScopedEnvironmentVariable invocation_dir(rocjitsu::kRpcInvocationDirEnv, runtime.path());

  for (const std::string_view dbt_guest : {
           R"("dbt_guest": {"enabled": true, "host_gpu_id": 28851})",
           R"("dbt_guest": {"enabled": false})",
       }) {
    test::ScopedTempFile config_file;
    ASSERT_TRUE(
        write_temp_config(config_file, R"({"config_version":1,)" + std::string(dbt_guest) + "}"));
    {
      std::ofstream handoff(std::filesystem::path(runtime.path()) / "config_path");
      handoff << config_file.path() << '\n';
    }

    util::StringDiagnostic loaded_diagnostic;
    auto loaded_result =
        config::load_dbt_guest_config_from_runtime_config(loaded_diagnostic.emitter());
    ASSERT_TRUE(loaded_result.succeeded()) << loaded_diagnostic.message();
    const auto loaded = std::move(loaded_result).value();
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->host.gpu_id, dbt_guest.find("28851") == std::string_view::npos ? 0u : 28851u);
  }
}

TEST(ConfigLoaderTest, RejectsEmptyDbtExecutionBackend) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "execution_backend": ""
        }
      })"));

  auto result = config::load_dbt_guest_config_from_file(file.path(), config_diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(config_diagnostic.message(), testing::HasSubstr("Failed to parse JSON config"));
}

TEST(ConfigLoaderTest, RejectsMisspelledDbtExecutionBackend) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "execution_backed": "simulator"
        }
      })"));

  auto result = config::load_dbt_guest_config_from_file(file.path(), config_diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(config_diagnostic.message(), testing::HasSubstr("Failed to parse JSON config"));
}

TEST(ConfigLoaderTest, AllowsPluginFieldsDuringStrictDbtValidation) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "plugins": {"race": {}},
        "require_all_plugins": true,
        "required_plugins": ["race"],
        "sinks": {"types": ["stderr"]},
        "dbt_guest": {
          "enabled": false,
          "execution_backend": "hardware"
        }
      })"));

  util::StringDiagnostic diagnostic;
  auto loaded = config::load_dbt_guest_config_from_file(file.path(), diagnostic.emitter());
  EXPECT_TRUE(loaded.succeeded()) << diagnostic.message();
}

TEST(ConfigLoaderTest, RejectsMalformedJsonWhileIgnoringPluginFields) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "plugins": {"race": {}
      )"));

  util::StringDiagnostic diagnostic;
  auto loaded = config::load_dbt_guest_config_from_file(file.path(), diagnostic.emitter());
  EXPECT_TRUE(loaded.failed());
}

TEST(ConfigLoaderTest, AllowsEscapedPluginFieldsDuringStrictDbtValidation) {
  const std::array<std::string, 2> configs{
      R"({
        "config_version": 1,
        "plugin\u0073": {"race": {}},
        "require_all_plugin\u0073": true,
        "required_plugin\u0073": ["race"],
        "dbt_guest": {
          "enabled": false,
          "execution_backend": "hardware"
        }
      })",
      std::string("\xef\xbb\xbf") + R"({
        "config_version": 1,
        "plugin\x73": {"race": {}},
        "require_all_plugin\x73": true,
        "required_plugin\x73": ["race"],
        "dbt_guest": {
          "enabled": false,
          "execution_backend": "hardware"
        }
      })"};
  for (const std::string &config_json : configs) {
    SCOPED_TRACE(config_json);
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, config_json));

    util::StringDiagnostic diagnostic;
    auto loaded = config::load_dbt_guest_config_from_file(file.path(), diagnostic.emitter());
    EXPECT_TRUE(loaded.succeeded()) << diagnostic.message();
  }
}

TEST(ConfigLoaderTest, StillRejectsMisspelledDbtFieldsWithPluginFieldsPresent) {
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "plugins": {"race": {}},
        "require_all_plugins": true,
        "required_plugins": ["race"],
        "dbt_guest": {
          "enabled": false,
          "execution_backed": "hardware"
        }
      })"));

  util::StringDiagnostic diagnostic;
  auto loaded = config::load_dbt_guest_config_from_file(file.path(), diagnostic.emitter());
  EXPECT_TRUE(loaded.failed());
  EXPECT_THAT(diagnostic.message(), testing::HasSubstr("Failed to parse JSON config"));
}

TEST(ConfigLoaderTest, ValidatesSimulatorDbtGuestDeviceLimits) {
  config::DbtGuestConfig guest;
  guest.enabled = true;
  guest.host.backend = config::DbtExecutionBackend::Simulator;
  guest.guest_device.present = true;
  guest.guest_device.lds_size_kb = 64;
  guest.guest_device.max_slots_scratch_cu = 32;
  guest.guest_device.max_waves_per_simd = 8;
  guest.guest_device.wave_front_size = 64;

  config::KfdDeviceConfig simulator;
  simulator.present = true;
  simulator.lds_size_kb = 64;
  simulator.max_slots_scratch_cu = 32;
  simulator.max_waves_per_simd = 8;
  simulator.wave_front_size = 64;

  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  guest.guest_device.lds_size_kb = 65;
  diagnostic("");
  EXPECT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(diagnostic.message(),
            "dbt_guest.guest_device.lds_size_kb (65) exceeds simulator device capacity (64)");
  guest.guest_device.lds_size_kb = 64;
  guest.guest_device.max_slots_scratch_cu = 33;
  diagnostic("");
  EXPECT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(
      diagnostic.message(),
      "dbt_guest.guest_device.max_slots_scratch_cu (33) exceeds simulator device capacity (32)");
  guest.guest_device.max_slots_scratch_cu = 32;
  guest.guest_device.max_waves_per_simd = 9;
  diagnostic("");
  EXPECT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(diagnostic.message(),
            "dbt_guest.guest_device.max_waves_per_simd (9) exceeds simulator device capacity (8)");
  guest.guest_device.max_waves_per_simd = 8;
  guest.guest_device.wave_front_size = 32;
  diagnostic("");
  EXPECT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(diagnostic.message(), "dbt_guest.guest_device.wave_front_size (32) must match "
                                  "simulator device wave_front_size (64)");
  guest.guest_device.wave_front_size = 64;
  guest.guest_device.present = false;
  diagnostic("");
  EXPECT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(diagnostic.message(),
            "simulator-backed dbt_guest requires guest and simulator devices");
  guest.guest_device.present = true;
  simulator.present = false;
  diagnostic("");
  EXPECT_TRUE(config::validate_dbt_simulator_device_limits(guest, simulator, diagnostic.emitter())
                  .failed());
  EXPECT_EQ(diagnostic.message(),
            "simulator-backed dbt_guest requires guest and simulator devices");
}

TEST(ConfigLoaderTest, DisabledDbtBackendSkipsBackendSpecificValidation) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile simulator_file;
  ASSERT_TRUE(write_temp_config(simulator_file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": false,
          "execution_backend": "simulator"
        }
      })"));
  test::ScopedTempFile hardware_file;
  ASSERT_TRUE(write_temp_config(hardware_file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": false,
          "execution_backend": "hardware",
          "simulator_config": "ignored.json"
        }
      })"));

  EXPECT_TRUE(
      config::load_dbt_guest_config_from_file(simulator_file.path(), config_diagnostic.emitter())
          .succeeded())
      << config_diagnostic.message();
  EXPECT_TRUE(
      config::load_dbt_guest_config_from_file(hardware_file.path(), config_diagnostic.emitter())
          .succeeded())
      << config_diagnostic.message();
}

TEST(ConfigLoaderTest, ResolvesDbtHostConfigPath) {
  EXPECT_EQ(config::resolve_dbt_host_config_path("/a/b/dbt.json", ""), "/a/b/dbt.json");
  EXPECT_EQ(config::resolve_dbt_host_config_path("/a/b/dbt.json", "sim.json"), "/a/b/sim.json");
  EXPECT_EQ(config::resolve_dbt_host_config_path("/a/b/dbt.json", "/abs/sim.json"),
            "/abs/sim.json");
  EXPECT_EQ(config::resolve_dbt_host_config_path("/a/b/dbt.json", "../c/./sim.json"),
            "/a/c/sim.json");
}

TEST(ConfigLoaderTest, RejectsUnknownDbtExecutionBackend) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "execution_backend": "magic"
        }
      })"));

  auto result = config::load_dbt_guest_config_from_file(file.path(), config_diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_THAT(config_diagnostic.message(), testing::HasSubstr("Failed to parse JSON config"));
}

TEST(ConfigLoaderTest, RejectsSimulatorConfigForHardwareDbtBackend) {
  util::StringDiagnostic config_diagnostic;
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, R"({
        "config_version": 1,
        "dbt_guest": {
          "enabled": true,
          "execution_backend": "hardware",
          "simulator_config": "gfx942_cdna3_kmd.json"
        }
      })"));

  EXPECT_TRUE(
      config::load_dbt_guest_config_from_file(file.path(), config_diagnostic.emitter()).failed());
  EXPECT_EQ(config_diagnostic.message(),
            "dbt_guest.simulator_config requires execution_backend=\"simulator\"");
}

TEST(ConfigLoaderTest, Gfx1250ComputeUnitDefaultsCoverTtmpAndHighVgprs) {
  const char *json = R"({"config_version":1,"max_ticks":1000,"num_threads":1,
    "vm":{"arch":"cdna5"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:1]","type":"compute_unit","config":[
            {"key":"num_wf_slots","value":"1"},
            {"key":"lds_size_kb","value":"64"}
          ]}
        ]}
      ]}
    ]},"links":[
      {"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},
      {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
    ]}})";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  EXPECT_EQ(loaded.target, ROCJITSU_CODE_TARGET_GFX1250);
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  ASSERT_EQ(cu->vgpr_storage_lane_count(), 32u);
  EXPECT_EQ(cu->config().sgprs_per_wf, 128u);
  EXPECT_EQ(cu->config().vgprs_per_wf, 1024u);
}

void expect_config_target_failure(const std::string &json, const char *message) {
  SCOPED_TRACE(json);
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(
      config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter()).failed());
  EXPECT_EQ(diagnostic.message(), message);

  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, json));
  util::StringDiagnostic validation_diagnostic;
  EXPECT_TRUE(config::validate_config(file.path(), kEmbeddedSchema, validation_diagnostic.emitter())
                  .failed());
  EXPECT_EQ(validation_diagnostic.message(), message);
}

TEST(ConfigLoaderTest, RejectsInvalidComponentIntegersWithoutThrowing) {
  const struct {
    const char *type;
    const char *key;
  } fields[] = {{"compute_unit", "num_wf_slots"},   {"compute_unit", "sgprs_per_wf"},
                {"compute_unit", "vgprs_per_wf"},   {"compute_unit", "lds_size_kb"},
                {"compute_unit", "gws_wait_limit"}, {"compute_unit", "functional_quantum"},
                {"iod", "num_hbm_stacks"}};
  for (const auto &field : fields) {
    for (const char *value : {"", "nonnumeric", "+", "18446744073709551616"}) {
      SCOPED_TRACE(field.key);
      SCOPED_TRACE(value);
      const std::string json =
          std::string(R"({"config_version":1,"num_threads":1,"vm":{"arch":"cdna3"},
        "topology":{"root":{"name":"soc","type":"soc","children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"rejected","type":")") +
          field.type + R"(","config":[{"key":")" + field.key + R"(","value":")" + value +
          R"("}]}]}}})";
      const std::string message =
          std::string(field.key) + " must start with a decimal integer in unsigned long range";
      expect_config_target_failure(json, message.c_str());
      rj_vm_t sentinel;
      rj_vm_t *output = &sentinel;
      EXPECT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &output),
                ROCJITSU_STATUS_INVALID_ARGUMENT);
      EXPECT_EQ(output, &sentinel);
    }
  }
}

TEST(ConfigLoaderTest, PreservesComponentIntegerPrefixesSignsAndNarrowing) {
  const struct {
    const char *text;
    uint32_t expected;
  } cases[] = {{"0", 0},           {"4294967295", UINT32_MAX}, {"4294967296", 0},
               {"-1", UINT32_MAX}, {" +7suffix", 7},           {"0x10", 0}};
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.text);
    const std::string json =
        std::string(R"({"config_version":1,"num_threads":1,"vm":{"arch":"cdna3"},
      "topology":{"root":{"name":"soc","type":"soc","children":[
        {"name":"vram","type":"gpu_memory"},
        {"name":"cu","type":"compute_unit","config":[
          {"key":"gws_wait_limit","value":")") +
        test_case.text + R"("}]}]}}})";
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    auto *cu = dynamic_cast<amdgpu::ComputeUnitCore *>(loaded.soc()->find_child("cu"));
    ASSERT_NE(cu, nullptr);
    EXPECT_EQ(cu->config().gws_wait_limit, test_case.expected);
  }
}

TEST(ConfigLoaderTest, PropagatesRootComputeUnitFailure) {
  const std::string json = R"({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
    "root":{"name":"rejected","type":"compute_unit","config":[
      {"key":"num_wf_slots","value":"33"}]}}})";
  expect_config_target_failure(json, "num_wf_slots exceeds the ISA maximum of 32");
}

TEST(ConfigLoaderTest, RejectsInvalidCuAfterConstructingSibling) {
  const struct {
    const char *key;
    const char *value;
    const char *message;
  } cases[] = {
      {"num_wf_slots", "33", "num_wf_slots exceeds the ISA maximum of 32"},
      {"vgprs_per_wf", "513", "effective VGPRs per wavefront exceeds the ISA maximum of 512"},
  };
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.key);
    const std::string json =
        std::string(R"({"config_version":1,"num_threads":1,"vm":{"arch":"cdna3"},
      "topology":{"root":{"name":"soc","type":"soc","children":[
        {"name":"vram","type":"gpu_memory"},
        {"name":"accepted","type":"compute_unit"},
        {"name":"rejected","type":"compute_unit","config":[{"key":")") +
        test_case.key + R"(","value":")" + test_case.value + R"("}]}]}}})";
    expect_config_target_failure(json, test_case.message);

    rj_vm_t sentinel;
    rj_vm_t *output = &sentinel;
    EXPECT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &output),
              ROCJITSU_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(output, &sentinel);
    test::ScopedTempFile file;
    ASSERT_TRUE(write_temp_config(file, json));
    EXPECT_EQ(rj_vm_create(file.path().c_str(), RJ_VM_MODE_DEFAULT, &output),
              ROCJITSU_STATUS_INVALID_FILE);
    EXPECT_EQ(output, &sentinel);
  }
}

TEST(ConfigLoaderTest, RejectsMissingOrInvalidArchitecture) {
  const std::array<const char *, 3> configs{R"({"config_version":1})",
                                            R"({"config_version":1,"vm":{}})",
                                            R"({"config_version":1,"vm":{"arch":"invalid"}})"};
  for (const char *json : configs) {
    expect_config_target_failure(json, "Missing or invalid 'arch' in vm configuration");
  }
}

TEST(ConfigLoaderTest, RejectsInvalidTarget) {
  expect_config_target_failure(R"({"config_version":1,"vm":{"arch":"cdna4","target":"invalid"}})",
                               "Missing or invalid 'target' in vm configuration: invalid");
}

TEST(ConfigLoaderTest, RejectsTargetFromDifferentArchitecture) {
  expect_config_target_failure(R"({"config_version":1,"vm":{"arch":"cdna4","target":"gfx1250"}})",
                               "vm target does not belong to the selected architecture");
}

TEST(ConfigLoaderTest, RejectsTargetVersionMismatch) {
  util::StringDiagnostic config_diagnostic;
  std::ifstream base(test::config_path("gfx1251_synthetic.json"));
  ASSERT_TRUE(base.is_open());
  const std::string gfx1251_config((std::istreambuf_iterator<char>(base)),
                                   std::istreambuf_iterator<char>());
  ASSERT_TRUE(config::load_config_from_string(gfx1251_config, rocjitsu::kEmbeddedSchema,
                                              config_diagnostic.emitter())
                  .succeeded())
      << config_diagnostic.message();

  std::string gfx1250_config = gfx1251_config;
  ASSERT_TRUE(
      replace_exactly_once(gfx1250_config, R"("target": "gfx1251")", R"("target": "gfx1250")"));
  ASSERT_TRUE(replace_exactly_once(gfx1250_config, "120501", "120500"));
  ASSERT_TRUE(config::load_config_from_string(gfx1250_config, rocjitsu::kEmbeddedSchema,
                                              config_diagnostic.emitter())
                  .succeeded())
      << config_diagnostic.message();

  std::array<std::string, 2> mismatches{gfx1251_config, gfx1251_config};
  ASSERT_TRUE(
      replace_exactly_once(mismatches[0], R"("target": "gfx1251")", R"("target": "gfx1250")"));
  ASSERT_TRUE(replace_exactly_once(mismatches[1], "120501", "120500"));
  for (const std::string &json : mismatches) {
    expect_config_target_failure(json, "vm target does not match device.gfx_target_version");
  }

  std::ifstream rdna3_base(test::config_path("gfx1100_w7900.json"));
  ASSERT_TRUE(rdna3_base.is_open());
  std::string gfx1100_config((std::istreambuf_iterator<char>(rdna3_base)),
                             std::istreambuf_iterator<char>());
  ASSERT_TRUE(replace_exactly_once(gfx1100_config, R"("arch": "rdna3",)",
                                   R"("arch": "rdna3", "target": "gfx1100",)"));
  const util::FailureOr<config::LoadedConfig> loaded_gfx1100 = config::load_config_from_string(
      gfx1100_config, rocjitsu::kEmbeddedSchema, config_diagnostic.emitter());
  ASSERT_TRUE(loaded_gfx1100.succeeded()) << config_diagnostic.message();
  EXPECT_EQ(loaded_gfx1100.value().target, ROCJITSU_CODE_TARGET_GFX1100);
  EXPECT_EQ(loaded_gfx1100.value().device.gfx_target_version, 110000u);

  std::string gfx1100_mismatch = gfx1100_config;
  ASSERT_TRUE(replace_exactly_once(gfx1100_mismatch, "110000", "120001"));
  expect_config_target_failure(gfx1100_mismatch,
                               "vm target does not match device.gfx_target_version");
}

TEST(ConfigLoaderTest, DispatchDistributesAcrossCUs) {
  util::StringDiagnostic admission_diagnostic;
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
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
              {"name":"cu[0:2]","type":"compute_unit","config":[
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10},
        {"src":"xcd0.se0.cu1.req","dst":"xcd0.l2.cpl_1","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *soc = loaded.soc();

  simdojo::SimulationEngine engine(loaded.engine_config);
  engine.topology().set_root(loaded.take_root());
  ASSERT_TRUE(loaded.wire_links(engine.topology(), admission_diagnostic.emitter()).succeeded())
      << admission_diagnostic.message();
  ASSERT_TRUE(engine.create(admission_diagnostic.emitter()).succeeded())
      << admission_diagnostic.message();

  rocjitsu::test::DispatchCountPlugin *dispatch_count = nullptr;
  auto plugin_group = rocjitsu::test::make_dispatch_count_group(&dispatch_count);
  soc->set_plugin_group(plugin_group);

  // Write a kernel descriptor + invalid instruction so wavefronts halt immediately.
  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  // CDNA3 (GFX940+) uses VGPR granularity 8 (not 4).
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     ((256 / 8) - 1));
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                     ((104 / 8) - 1));
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);

  constexpr uint64_t KD_ADDR = 0x1000;
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), KD_ADDR);
  soc->memory()->write32(KD_ADDR + sizeof(kernel_descriptor_t), 0xFFFFFFFF); // invalid instruction

  auto *xcd = soc->xcd(0);
  test::AqlQueue queue(soc->memory(), xcd->command_processor());
  queue.dispatch(KD_ADDR, 128, 64); // grid_size=128 = 2 workgroups of 64

  engine.step();

  // After one step, the doorbell event dispatched wavefronts to CUs. Count them
  // via the dispatch hook (fired at placement) so the check is independent of when
  // waves execute and free themselves. Verify round-robin distribution.
  EXPECT_EQ(xcd->command_processor()->dispatched_count(), 1u);
  auto *se = soc->xcd(0)->shader_engine(0);
  EXPECT_EQ(dispatch_count->for_cu(se->compute_unit(0)), 1u);
  EXPECT_EQ(dispatch_count->for_cu(se->compute_unit(1)), 1u);
}

TEST(ConfigLoaderTest, DispatchPlacementDoesNotFollowHostThreadCount) {
  // 22 single-wave workgroups fill both ten-slot engines, so the last two are
  // placed only after earlier workgroups retire.
  TwoSpiDispatch params;
  params.num_workgroups = 22;
  params.code = cdna3_copy_s96_kernel();

  util::StringDiagnostic diagnostic;
  params.dispatch_threads = 1;
  TwoSpiDispatchResult serial = run_two_spi_dispatch(params, diagnostic.emitter());
  ASSERT_TRUE(serial.succeeded()) << diagnostic.message();
  params.dispatch_threads = 2;
  TwoSpiDispatchResult threaded = run_two_spi_dispatch(params, diagnostic.emitter());
  ASSERT_TRUE(threaded.succeeded()) << diagnostic.message();

  // Workgroups are dealt to the shader engines in turn, however many host
  // threads dispatch them.
  std::vector<TwoSpiWorkgroup> expected(params.num_workgroups);
  for (uint32_t wg = 0; wg < params.num_workgroups; ++wg) {
    expected[wg] = {wg % 2, 1};
  }
  EXPECT_EQ(serial.value(), expected);
  EXPECT_EQ(threaded.value(), serial.value());
}

/// Shader engine that each workgroup read from HW_ID, keyed by (kernel tag,
/// workgroup id).
using TaggedShaderEngines = std::map<std::pair<uint32_t, uint32_t>, uint32_t>;

/// Write @p count kernels for @p params at @p kd_addr, 0x100 bytes apart.
/// Kernel t stores HW_ID.SE_ID in s5 and its tag t in s6.
void write_tagged_shader_engine_kernels(const TwoSpiDispatch &params, amdgpu::GpuMemory *memory,
                                        uint64_t kd_addr, uint32_t count) {
  for (uint32_t tag = 0; tag < count; ++tag) {
    // s_getreg_b32 s5, hwreg(HW_ID, 13, 3); s_mov_b32 s6, tag; s_endpgm
    write_two_cu_kernel(params, {0xB8851344, 0xBE860080 + tag, 0xBF810000}, memory,
                        kd_addr + tag * 0x100);
  }
}

/// Shader engine of every workgroup that halted on @p two, by (tag, workgroup id).
TaggedShaderEngines tagged_shader_engines(const TwoCuSoc &two) {
  TaggedShaderEngines engines;
  for (const auto &snapshot : two.halts->snapshots()) {
    engines[{snapshot.sgpr(6), snapshot.wg_id}] = snapshot.sgpr(5);
  }
  return engines;
}

/// On the two-engine CDNA3 topology, queue A dispatches @p first_workgroups
/// single-wave workgroups and then one more, and queue B dispatches one. The
/// kernels are tagged 0, 1 and 2, in that order.
util::FailureOr<TaggedShaderEngines> run_two_queue_dispatch(uint32_t first_workgroups,
                                                            uint32_t dispatch_threads,
                                                            util::DiagnosticEmitter emit_error) {
  TwoSpiDispatch params;
  params.dispatch_threads = dispatch_threads;
  TwoCuSoc two;
  if (build_two_cu_soc(params, two, emit_error).failed()) {
    return util::Result::failure();
  }
  constexpr uint64_t KD_ADDR = 0x1000;
  write_tagged_shader_engine_kernels(params, two.soc->memory(), KD_ADDR, 3);

  auto *cp = two.soc->xcd(0)->command_processor();
  test::AqlQueue queue_a(two.soc->memory(), cp);
  constexpr uint64_t kRingB = 0xF0200000;
  test::AqlQueue queue_b(two.soc->memory(), cp, kRingB, test::AqlQueue::DEFAULT_RING_SIZE,
                         kRingB + 0x10000, kRingB + 0x10008, kRingB + 0x10010,
                         /*xcd_fanout=*/false, /*queue_id=*/2);
  queue_a.dispatch(KD_ADDR, first_workgroups * 64, 64);
  queue_a.dispatch(KD_ADDR + 0x100, 64, 64);
  queue_b.dispatch(KD_ADDR + 0x200, 64, 64);

  two.engine->run();
  return tagged_shader_engines(two);
}

/// On the two-engine CDNA3 topology, one queue dispatches @p workgroups
/// single-wave workgroups, one BarrierAND packet per entry of
/// @p barrier_dependencies, and @p workgroups more. Barrier b waits on
/// barrier_dependencies[b] signals that are already satisfied. The two kernels
/// are tagged 0 and 1.
util::FailureOr<TaggedShaderEngines>
run_dispatch_around_barriers(uint32_t workgroups, std::span<const uint32_t> barrier_dependencies,
                             uint32_t dispatch_threads, util::DiagnosticEmitter emit_error) {
  TwoSpiDispatch params;
  params.dispatch_threads = dispatch_threads;
  TwoCuSoc two;
  if (build_two_cu_soc(params, two, emit_error).failed()) {
    return util::Result::failure();
  }
  constexpr uint64_t KD_ADDR = 0x1000;
  write_tagged_shader_engine_kernels(params, two.soc->memory(), KD_ADDR, 2);

  test::AqlQueue queue(two.soc->memory(), two.soc->xcd(0)->command_processor());
  queue.dispatch(KD_ADDR, workgroups * 64, 64);
  constexpr uint64_t SIGNAL_ADDR = 0x60000;
  uint64_t next_signal = SIGNAL_ADDR;
  for (const uint32_t dependencies : barrier_dependencies) {
    std::vector<uint64_t> signals;
    for (uint32_t i = 0; i < dependencies; ++i) {
      // The signal value, 0, sits at byte 8 of the signal object.
      two.soc->memory()->write64(next_signal + 8, 0);
      signals.push_back(next_signal);
      next_signal += 0x40;
    }
    queue.barrier_and(signals);
  }
  queue.dispatch(KD_ADDR + 0x100, workgroups * 64, 64);

  two.engine->run();
  return tagged_shader_engines(two);
}

TEST(ConfigLoaderTest, TwoQueueDispatchOrderDoesNotFollowHostThreadCount) {
  // Queue A's first dispatch fills both ten-slot engines, so its second
  // dispatch and queue B's are placed only as workgroups retire. Which engine
  // each lands on must not depend on how many host threads run the CUs.
  for (uint32_t first_workgroups = 18; first_workgroups <= 27; ++first_workgroups) {
    SCOPED_TRACE(testing::Message() << first_workgroups << " workgroups first");
    util::StringDiagnostic diagnostic;
    auto serial = run_two_queue_dispatch(first_workgroups, 1, diagnostic.emitter());
    ASSERT_TRUE(serial.succeeded()) << diagnostic.message();
    auto threaded = run_two_queue_dispatch(first_workgroups, 2, diagnostic.emitter());
    ASSERT_TRUE(threaded.succeeded()) << diagnostic.message();
    EXPECT_EQ(serial.value().size(), first_workgroups + 2);
    EXPECT_EQ(threaded.value(), serial.value());
  }
}

TEST(ConfigLoaderTest, DispatchAfterBarrierDoesNotFollowHostThreadCount) {
  // The first grid fills both ten-slot engines. The barriers keep the second
  // grid in the ring until they complete, which they do once the rest of the
  // first grid is placed as workgroups retire. Which engine each workgroup of
  // either grid lands on must not depend on how many host threads run the CUs,
  // with one barrier, two in a row, or a wait on six signals split over two
  // barriers of five and one.
  const std::vector<std::vector<uint32_t>> barrier_cases = {{0}, {0, 0}, {5, 1}};
  for (const std::vector<uint32_t> &barriers : barrier_cases) {
    for (uint32_t workgroups = 18; workgroups <= 27; ++workgroups) {
      SCOPED_TRACE(testing::Message() << barriers.size() << " barriers, first with " << barriers[0]
                                      << " dependencies, " << workgroups << " workgroups per grid");
      util::StringDiagnostic diagnostic;
      auto serial = run_dispatch_around_barriers(workgroups, barriers, 1, diagnostic.emitter());
      ASSERT_TRUE(serial.succeeded()) << diagnostic.message();
      auto threaded = run_dispatch_around_barriers(workgroups, barriers, 2, diagnostic.emitter());
      ASSERT_TRUE(threaded.succeeded()) << diagnostic.message();
      EXPECT_EQ(serial.value().size(), 2 * workgroups);
      EXPECT_EQ(threaded.value(), serial.value());
    }
  }
}

/// On the two-engine CDNA3 topology, queue A dispatches one single-wave
/// workgroup, and queue B an empty BarrierAND and then eleven two-wave
/// workgroups. The kernels are tagged 0 and 1.
util::FailureOr<TaggedShaderEngines>
run_two_queue_dispatch_after_barrier(uint32_t dispatch_threads,
                                     util::DiagnosticEmitter emit_error) {
  TwoSpiDispatch params;
  params.dispatch_threads = dispatch_threads;
  TwoCuSoc two;
  if (build_two_cu_soc(params, two, emit_error).failed()) {
    return util::Result::failure();
  }
  constexpr uint64_t KD_ADDR = 0x1000;
  write_tagged_shader_engine_kernels(params, two.soc->memory(), KD_ADDR, 2);

  auto *cp = two.soc->xcd(0)->command_processor();
  test::AqlQueue queue_a(two.soc->memory(), cp);
  constexpr uint64_t kRingB = 0xF0200000;
  test::AqlQueue queue_b(two.soc->memory(), cp, kRingB, test::AqlQueue::DEFAULT_RING_SIZE,
                         kRingB + 0x10000, kRingB + 0x10008, kRingB + 0x10010,
                         /*xcd_fanout=*/false, /*queue_id=*/2);
  queue_a.dispatch(KD_ADDR, 64, 64);
  queue_b.barrier_and(std::span<const uint64_t>{});
  queue_b.dispatch(KD_ADDR + 0x100, 11 * 128, 128);

  two.engine->run();
  return tagged_shader_engines(two);
}

TEST(ConfigLoaderTest, TwoQueueDispatchAfterEmptyBarrierDoesNotFollowHostThreadCount) {
  // Queue B's barrier holds its grid back until a stall re-check, which can
  // fire at the tick a serially run CU still has a quantum due. Queue A's wave
  // and B's two-wave workgroups overfill both ten-slot engines, so B's last
  // workgroup is placed only as others retire, and which engine it lands on
  // must not depend on how many host threads run the CUs.
  util::StringDiagnostic diagnostic;
  auto serial = run_two_queue_dispatch_after_barrier(1, diagnostic.emitter());
  ASSERT_TRUE(serial.succeeded()) << diagnostic.message();
  ASSERT_EQ(serial.value().size(), 12u);
  for (uint32_t run = 0; run < 5; ++run) {
    SCOPED_TRACE(testing::Message() << "run " << run);
    auto threaded = run_two_queue_dispatch_after_barrier(2, diagnostic.emitter());
    ASSERT_TRUE(threaded.succeeded()) << diagnostic.message();
    EXPECT_EQ(threaded.value(), serial.value());
  }
}

/// One packet of the sequence run_packet_sequence() submits: a dispatch of
/// @c workgroups workgroups of @c waves Wave64 waves each, or an empty
/// BarrierAND when @c workgroups is 0.
struct SequencePacket {
  uint32_t workgroups = 0;
  uint32_t waves = 1;
};

std::ostream &operator<<(std::ostream &os, const SequencePacket &packet) {
  if (packet.workgroups == 0) {
    return os << "barrier";
  }
  return os << packet.workgroups << "x" << packet.waves;
}

/// The CU, in topology order, and the HW_ID.SE_ID of each workgroup, by
/// (kernel tag, workgroup id).
using TaggedPlacements = std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, uint32_t>>;

/// Submit @p packets, without barrier bits, to one queue of XCD 0 on the
/// topology @p layout names, which fans out when the layout spans two XCDs,
/// and run them to completion on one engine thread and @p dispatch_threads
/// host dispatch threads. The n-th dispatch runs the kernel tagged n. The
/// queue's doorbell rings once more, with the same write index, at each tick
/// of @p repeated_doorbells.
util::FailureOr<TaggedPlacements>
run_packet_sequence(TwoCuLayout layout, std::span<const SequencePacket> packets,
                    uint32_t dispatch_threads, util::DiagnosticEmitter emit_error,
                    std::span<const simdojo::Tick> repeated_doorbells = {}) {
  TwoSpiDispatch params;
  params.layout = layout;
  params.dispatch_threads = dispatch_threads;
  TwoCuSoc two;
  if (build_two_cu_soc(params, two, emit_error).failed()) {
    return util::Result::failure();
  }
  constexpr uint64_t KD_ADDR = 0x1000;
  const auto dispatches = static_cast<uint32_t>(
      std::ranges::count_if(packets, [](const SequencePacket &p) { return p.workgroups != 0; }));
  write_tagged_shader_engine_kernels(params, two.soc->memory(), KD_ADDR, dispatches);

  test::AqlQueue queue(two.soc->memory(), two.soc->xcd(0)->command_processor(),
                       test::AqlQueue::DEFAULT_RING_ADDR, test::AqlQueue::DEFAULT_RING_SIZE,
                       test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, spans_xcds(layout));
  uint32_t tag = 0;
  for (const SequencePacket &packet : packets) {
    if (packet.workgroups == 0) {
      queue.barrier_and(std::span<const uint64_t>{});
      continue;
    }
    const auto group_size = static_cast<uint16_t>(packet.waves * 64);
    queue.dispatch(KD_ADDR + tag * 0x100, packet.workgroups * group_size, group_size);
    ++tag;
  }
  for (const simdojo::Tick tick : repeated_doorbells) {
    two.engine->schedule_event_async(two.soc->xcd(0)->command_processor()->doorbell_event(), tick);
  }

  two.engine->run();
  TaggedPlacements placements;
  for (const auto &snapshot : two.halts->snapshots()) {
    placements[{snapshot.sgpr(6), snapshot.wg_id}] = {two.cu_index(snapshot.cu_id),
                                                      snapshot.sgpr(5)};
  }
  return placements;
}

/// Run @p packets on @p layout with one and with two host dispatch threads,
/// @p repeats times each, and expect every workgroup to run on the same CU and
/// read the same HW_ID.SE_ID every time.
void expect_sequence_placement_ignores_host_threads(TwoCuLayout layout,
                                                    std::span<const SequencePacket> packets,
                                                    uint32_t repeats = 1) {
  uint32_t workgroups = 0;
  for (const SequencePacket &packet : packets) {
    workgroups += packet.workgroups;
  }
  util::StringDiagnostic diagnostic;
  auto reference = run_packet_sequence(layout, packets, 1, diagnostic.emitter());
  ASSERT_TRUE(reference.succeeded()) << diagnostic.message();
  ASSERT_EQ(reference.value().size(), workgroups);
  for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
    for (const uint32_t threads : {1u, 2u}) {
      if (repeat == 0 && threads == 1) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << threads << " dispatch threads, run " << repeat);
      auto placements = run_packet_sequence(layout, packets, threads, diagnostic.emitter());
      ASSERT_TRUE(placements.succeeded()) << diagnostic.message();
      ASSERT_EQ(placements.value().size(), workgroups);
      for (const auto &[group, expected] : reference.value()) {
        EXPECT_EQ(placements.value().at(group), expected)
            << "dispatch " << group.first << " workgroup " << group.second
            << " (CU, SE_ID) with one dispatch thread vs this run";
      }
    }
  }
}

TEST(ConfigLoaderTest, RepeatedDoorbellDoesNotMakePlacementFollowHostThreadCount) {
  // 22 single-wave workgroups fill both ten-slot engines, so the last two are
  // placed only after earlier workgroups retire. A doorbell that rings again
  // without new packets must not refill between the quanta of two serially run
  // CUs due at the same tick. The engine runs at most eight host-injected
  // events at a tick before a local one, so the ninth and later rings there
  // follow the first CU's quantum.
  const std::array<SequencePacket, 1> packets = {{{22, 1}}};
  for (const simdojo::Tick tick : {1u, 2u, 3u, 4u}) {
    for (const uint32_t rings : {0u, 1u, 9u, 10u, 17u}) {
      const std::vector<simdojo::Tick> ticks(rings, tick);
      for (const uint32_t threads : {1u, 2u, 4u}) {
        SCOPED_TRACE(testing::Message() << threads << " dispatch threads, " << rings
                                        << " repeated doorbells at tick " << tick);
        util::StringDiagnostic diagnostic;
        auto placements = run_packet_sequence(TwoCuLayout::ShaderEngines, packets, threads,
                                              diagnostic.emitter(), ticks);
        ASSERT_TRUE(placements.succeeded()) << diagnostic.message();
        ASSERT_EQ(placements.value().size(), 22u);
        // Workgroups are dealt to the shader engines in turn.
        for (const auto &[group, placement] : placements.value()) {
          EXPECT_EQ(placement, std::make_pair(group.second % 2, group.second % 2))
              << "workgroup " << group.second << " (CU, SE_ID)";
        }
      }
    }
  }
}

TEST(ConfigLoaderTest, FanoutRefillDoesNotFollowHostThreadCount) {
  // Two XCDs of two ten-slot shader engines take a fan-out queue's grids.
  // When one XCD retires the last workgroup of a grid it wakes the other,
  // whose refill must see the same retirements at its current tick however
  // many host threads run its CUs.
  const std::vector<std::vector<SequencePacket>> sequences = {
      // A one-workgroup grid, then 41 single-wave workgroups.
      {{1, 1}, {41, 1}},
      // Three-wave, four-wave and single-wave workgroups around empty
      // barriers.
      {{25, 3}, {}, {}, {7, 4}, {}, {12, 1}},
  };
  for (const std::vector<SequencePacket> &packets : sequences) {
    SCOPED_TRACE(testing::Message() << testing::PrintToString(packets));
    expect_sequence_placement_ignores_host_threads(TwoCuLayout::XcdShaderEngines, packets, 5);
  }
}

TEST(ConfigLoaderTest, MixedPacketSequencesDoNotFollowHostThreadCount) {
  // Mixed sequences of dispatches of 1 to 45 workgroups of one to four waves,
  // and runs of one or two empty barriers, on a fan-out queue across two XCDs.
  // The sequences come from a fixed seed, so every run checks the same ones.
  std::mt19937 random(17751);
  const auto below = [&](uint32_t bound) { return static_cast<uint32_t>(random() % bound); };
  for (uint32_t sequence = 0; sequence < 32; ++sequence) {
    std::vector<SequencePacket> packets;
    const uint32_t length = 2 + below(4);
    for (uint32_t i = 0; i < length; ++i) {
      if (i != 0 && below(3) == 0) {
        packets.resize(packets.size() + 1 + below(2));
        continue;
      }
      packets.push_back({1 + below(45), 1 + below(4)});
    }
    SCOPED_TRACE(testing::Message()
                 << "sequence " << sequence << ": " << testing::PrintToString(packets));
    expect_sequence_placement_ignores_host_threads(TwoCuLayout::XcdShaderEngines, packets);
  }
}

/// The CU, in topology order, and the WAVE_HW_ID1.WGP_ID of each workgroup,
/// by workgroup id.
using WgpPlacements = std::map<uint32_t, std::pair<uint32_t, uint32_t>>;

/// On one gfx1250 XCD of two shader engines with two two-slot CUs each, one
/// queue dispatches a cluster of four single-wave workgroups that wait on
/// their cluster barrier, then @p workgroups single-wave workgroups. Runs on
/// @p dispatch_threads host dispatch threads and returns where each of the
/// later workgroups ran.
util::FailureOr<WgpPlacements> run_after_cluster_barrier(uint32_t workgroups,
                                                         uint32_t dispatch_threads,
                                                         util::DiagnosticEmitter emit_error) {
  TwoSpiDispatch params;
  params.arch = "cdna5";
  params.layout = TwoCuLayout::ShaderEnginePairs;
  params.sgprs_per_wf = {128, 128};
  params.vgprs_per_wf = {512, 512};
  params.num_wf_slots = {2, 2};
  params.kernel_vgprs = 512;
  params.vgpr_granule = 16;
  params.wavefront_size = 32;
  params.dispatch_threads = dispatch_threads;
  TwoCuSoc two;
  if (build_two_cu_soc(params, two, emit_error).failed()) {
    return util::Result::failure();
  }
  auto *memory = two.soc->memory();
  constexpr uint64_t kCluster = 0x1000, kGroups = 0x1100;
  // s_mov_b32 s6, 0; s_barrier_signal -3; s_barrier_wait -3; s_endpgm
  write_two_cu_kernel(params, {0xBE860080, 0xBE804EC3, 0xBF94FFFD, 0xBFB00000}, memory, kCluster);
  // s_getreg_b32 s5, hwreg(WAVE_HW_ID1, 10, 4); s_mov_b32 s6, 1; s_endpgm
  write_two_cu_kernel(params, {0xB8851A97, 0xBE860081, 0xBFB00000}, memory, kGroups);

  test::AqlQueue queue(memory, two.soc->xcd(0)->command_processor());
  queue.dispatch_clustered(kCluster, /*cluster_count_x=*/1, /*cluster_size_x=*/4,
                           params.wavefront_size);
  queue.dispatch(kGroups, workgroups * params.wavefront_size, params.wavefront_size);
  two.engine->run();

  WgpPlacements placements;
  for (const auto &snapshot : two.halts->snapshots()) {
    if (snapshot.sgpr(6) == 1) {
      placements[snapshot.wg_id] = {two.cu_index(snapshot.cu_id), snapshot.sgpr(5)};
    }
  }
  return placements;
}

TEST(ConfigLoaderTest, DispatchAfterClusterBarrierDoesNotFollowHostThreadCount) {
  // The cluster fills one shader engine and the next four workgroups the
  // other, so the fifth is placed only once a workgroup retires. The cluster
  // retires when its barrier releases, which must take as long on one host
  // dispatch thread as on two, so the fifth workgroup lands on the same WGP.
  util::StringDiagnostic diagnostic;
  auto serial = run_after_cluster_barrier(5, 1, diagnostic.emitter());
  ASSERT_TRUE(serial.succeeded()) << diagnostic.message();
  auto threaded = run_after_cluster_barrier(5, 2, diagnostic.emitter());
  ASSERT_TRUE(threaded.succeeded()) << diagnostic.message();
  ASSERT_EQ(serial.value().size(), 5u);
  for (const auto &[group, expected] : serial.value()) {
    EXPECT_EQ(threaded.value().at(group), expected)
        << "workgroup " << group << " (CU, WGP_ID) with one dispatch thread vs two";
  }
}

TEST(ConfigLoaderTest, PoolReadyWakeupRunsOutsideTheWaveStateLock) {
  // A fan-out XCD's CUs wake its command processor through their pool-ready
  // callback, which takes the command processor's queue lock. Queue teardown
  // takes that lock and then a CU's wave-state lock, so a dispatch must not
  // wake the CU while its thread still holds the wave-state lock, even when
  // the dispatch runs under with_wave_state_locked(). The callback here reads
  // the CU's wave count from another thread, which blocks for as long as the
  // dispatching thread holds that lock.
  TwoSpiDispatch params;
  params.layout = TwoCuLayout::XcdShaderEngines;
  TwoCuSoc two;
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(build_two_cu_soc(params, two, diagnostic.emitter()).succeeded())
      << diagnostic.message();
  amdgpu::ComputeUnitCore *cu = two.cus.at(0);
  ASSERT_TRUE(cu->pool_driven());
  uint32_t wakeups = 0;
  uint32_t locked_wakeups = 0;
  // A probe that finds the lock held finishes only once the dispatch releases
  // it, so keep every probe here rather than wait for it in the callback.
  std::vector<std::future<size_t>> probes;
  cu->set_on_pool_ready([&] {
    ++wakeups;
    probes.push_back(std::async(std::launch::async, [cu] { return cu->num_wfs(); }));
    if (probes.back().wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
      ++locked_wakeups;
    }
  });
  const uint32_t sgprs = params.sgprs_per_wf[0];
  const uint32_t vgprs = params.vgprs_per_wf[0];
  ASSERT_NE(cu->dispatch_wf(0, 0x2000, sgprs, vgprs), nullptr);
  EXPECT_EQ(wakeups, 1u);
  ASSERT_NE(cu->dispatch_wf_at(5, 1, 0x2000, sgprs, vgprs), nullptr);
  EXPECT_EQ(wakeups, 2u);
  cu->with_wave_state_locked([&] {
    ASSERT_NE(cu->dispatch_wf(2, 0x2000, sgprs, vgprs), nullptr);
    ASSERT_NE(cu->dispatch_wf_at(7, 3, 0x2000, sgprs, vgprs), nullptr);
    EXPECT_EQ(wakeups, 2u) << "a dispatch woke the CU inside with_wave_state_locked()";
  });
  EXPECT_EQ(wakeups, 3u);
  EXPECT_EQ(locked_wakeups, 0u) << "a dispatch woke the CU under its wave-state lock";
}

TEST(ConfigLoaderTest, DeferredDispatchWakeupStaysWithItsThread) {
  // A dispatch under with_wave_state_locked() leaves the CU's wakeup to that
  // call's flush. Another thread that takes and releases the wave-state lock
  // before that flush must leave the wakeup to the dispatching thread, as it
  // leaves that thread's notifications: a serially driven CU schedules its
  // driver only from its engine thread.
  TwoSpiDispatch params;
  params.layout = TwoCuLayout::XcdShaderEngines;
  TwoCuSoc two;
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(build_two_cu_soc(params, two, diagnostic.emitter()).succeeded())
      << diagnostic.message();
  amdgpu::ComputeUnitCore *cu = two.cus.at(0);
  ASSERT_TRUE(cu->pool_driven());
  std::vector<std::thread::id> wakeup_threads;
  cu->set_on_pool_ready([&] { wakeup_threads.push_back(std::this_thread::get_id()); });
  std::optional<size_t> wakeups_before_flush;
  std::thread::id other_thread;
  cu->set_notification_flush_hook_for_testing([&] {
    std::thread other([&] { cu->with_wave_state_locked([] {}); });
    other_thread = other.get_id();
    other.join();
    wakeups_before_flush = wakeup_threads.size();
  });
  cu->with_wave_state_locked([&] {
    ASSERT_NE(cu->dispatch_wf(0, 0x2000, params.sgprs_per_wf[0], params.vgprs_per_wf[0]), nullptr);
  });
  ASSERT_TRUE(wakeups_before_flush.has_value()) << "the dispatching thread did not flush";
  EXPECT_EQ(*wakeups_before_flush, 0u) << "another thread woke the CU first";
  ASSERT_EQ(wakeup_threads.size(), 1u);
  EXPECT_EQ(wakeup_threads[0], std::this_thread::get_id())
      << (wakeup_threads[0] == other_thread ? "the other thread woke the CU"
                                            : "an unknown thread woke the CU");
}

/// From a new queue, run one single-wave workgroup of the kernel tagged 1 that
/// write_tagged_shader_engine_kernels() wrote at @p kd_addr on @p two, whose
/// engine has not run yet. Returns the shader engine the workgroup read from
/// HW_ID, or UINT32_MAX if it never ran.
uint32_t shader_engine_of_next_workgroup(TwoCuSoc &two, uint64_t kd_addr) {
  constexpr uint64_t kRing = 0xF0200000;
  test::AqlQueue queue(two.soc->memory(), two.soc->xcd(0)->command_processor(), kRing,
                       test::AqlQueue::DEFAULT_RING_SIZE, kRing + 0x10000, kRing + 0x10008,
                       kRing + 0x10010, /*xcd_fanout=*/false, /*queue_id=*/2);
  queue.dispatch(kd_addr + 0x100, 64, 64);
  two.engine->run();
  const TaggedShaderEngines engines = tagged_shader_engines(two);
  const auto workgroup = engines.find({1, 0});
  return workgroup == engines.end() ? UINT32_MAX : workgroup->second;
}

TEST(CheckpointTest, RestoredVmPlacesWorkgroupsOnTheOriginalShaderEngines) {
  // Workgroups are dealt to the two shader engines in turn, so after an odd
  // number of them the next one goes to shader engine 1. A VM restored from a
  // checkpoint saved then must deal its next workgroup to the same engine. The
  // source's engine has shut down once it ran, so its next engine is read from
  // its command processor.
  for (uint32_t retired = 1; retired <= 4; ++retired) {
    SCOPED_TRACE(testing::Message() << retired << " workgroups before the checkpoint");
    const TwoSpiDispatch params;
    util::StringDiagnostic diagnostic;
    TwoCuSoc source;
    ASSERT_TRUE(build_two_cu_soc(params, source, diagnostic.emitter()).succeeded())
        << diagnostic.message();
    constexpr uint64_t KD_ADDR = 0x1000;
    write_tagged_shader_engine_kernels(params, source.soc->memory(), KD_ADDR, 2);
    test::AqlQueue queue(source.soc->memory(), source.soc->xcd(0)->command_processor());
    queue.dispatch(KD_ADDR, retired * 64, 64);
    source.engine->run();
    ASSERT_EQ(tagged_shader_engines(source).size(), retired);

    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-shader-engine-placement-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc, 0, source.loaded.engine_config, 1,
                                        diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
    config::LoadedConfig restored_config;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored_config));
    TwoCuSoc restored;
    ASSERT_TRUE(
        attach_two_cu_soc(params, std::move(restored_config), restored, diagnostic.emitter())
            .succeeded())
        << diagnostic.message();

    const auto *source_cp = source.soc->xcd(0)->command_processor();
    EXPECT_EQ(source_cp->shader_engine_placement().next_spi, retired % 2);
    EXPECT_EQ(restored.soc->xcd(0)->command_processor()->shader_engine_placement(),
              source_cp->shader_engine_placement());
    EXPECT_EQ(shader_engine_of_next_workgroup(restored, KD_ADDR), retired % 2);
  }
}

/// Where a workgroup ran: its CU in topology order and the HW_ID.SE_ID and
/// HW_ID.CU_ID it read.
struct HwIdPlacement {
  uint32_t cu = UINT32_MAX;
  uint32_t se_id = 0;
  uint32_t cu_id = 0;

  bool operator==(const HwIdPlacement &) const = default;
};

std::ostream &operator<<(std::ostream &os, const HwIdPlacement &placement) {
  return os << "CU " << placement.cu << " (SE_ID " << placement.se_id << ", CU_ID "
            << placement.cu_id << ")";
}

/// On @p two, whose engine has not run yet, dispatch two workgroups of the
/// kernel tagged 1 at @p kd_addr from one queue, then one of the kernel tagged
/// 2 from a queue that may use every CU but shader engine 0's CU 1. Returns
/// where each ran, by (tag, workgroup id).
std::map<std::pair<uint32_t, uint32_t>, HwIdPlacement> place_after_restore(TwoCuSoc &two,
                                                                           uint64_t kd_addr) {
  auto *cp = two.soc->xcd(0)->command_processor();
  constexpr uint64_t kRingA = 0xF0200000, kRingB = 0xF0400000;
  test::AqlQueue queue_a(two.soc->memory(), cp, kRingA, test::AqlQueue::DEFAULT_RING_SIZE,
                         kRingA + 0x10000, kRingA + 0x10008, kRingA + 0x10010,
                         /*xcd_fanout=*/false, /*queue_id=*/2);
  test::AqlQueue queue_b(two.soc->memory(), cp, kRingB, test::AqlQueue::DEFAULT_RING_SIZE,
                         kRingB + 0x10000, kRingB + 0x10008, kRingB + 0x10010,
                         /*xcd_fanout=*/false, /*queue_id=*/3);
  cp->set_queue_cu_selection(
      /*queue_id=*/3, /*process_id=*/0,
      amdgpu::QueueCuSelection(std::in_place, {two.cus[0], two.cus[2], two.cus[3]}));
  queue_a.dispatch(kd_addr + 0x100, 2 * 64, 64);
  queue_b.dispatch(kd_addr + 0x200, 64, 64);
  two.engine->run();
  std::map<std::pair<uint32_t, uint32_t>, HwIdPlacement> placements;
  for (const auto &snapshot : two.halts->snapshots()) {
    placements[{snapshot.sgpr(6), snapshot.wg_id}] = {two.cu_index(snapshot.cu_id),
                                                      snapshot.sgpr(5), snapshot.sgpr(7)};
  }
  return placements;
}

TEST(CheckpointTest, RestoredVmResumesEachShaderEnginesCuCursor) {
  // Two 48 KiB workgroups on CUs of 64 KiB take CU 0 of each shader engine,
  // so each engine's next workgroup goes to its CU 1. After a checkpoint saved
  // then, two more take CU 1 of each engine, and a third, which may not use
  // shader engine 0's CU 1, goes to shader engine 0's CU 0, its next CU. A VM
  // restored from that checkpoint must place all three the same way.
  TwoSpiDispatch params;
  params.layout = TwoCuLayout::ShaderEnginePairs;
  params.group_segment_bytes = 48 * 1024;
  util::StringDiagnostic diagnostic;
  TwoCuSoc source;
  ASSERT_TRUE(build_two_cu_soc(params, source, diagnostic.emitter()).succeeded())
      << diagnostic.message();
  constexpr uint64_t KD_ADDR = 0x1000;
  for (uint32_t tag = 0; tag < 3; ++tag) {
    // s_getreg_b32 s5, hwreg(HW_ID, 13, 3); s_getreg_b32 s7, hwreg(HW_ID, 8, 4);
    // s_mov_b32 s6, tag; s_endpgm
    write_two_cu_kernel(params, {0xB8851344, 0xB8871A04, 0xBE860080 + tag, 0xBF810000},
                        source.soc->memory(), KD_ADDR + tag * 0x100);
  }
  {
    test::AqlQueue queue(source.soc->memory(), source.soc->xcd(0)->command_processor());
    queue.dispatch(KD_ADDR, 2 * 64, 64);
    source.engine->run();
  }
  ASSERT_EQ(source.halts->snapshots().size(), 2u);

  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-cu-cursor-"));
  ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc, 0, source.loaded.engine_config, 1,
                                      diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  config::LoadedConfig restored_config;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored_config));
  TwoCuSoc restored;
  ASSERT_TRUE(attach_two_cu_soc(params, std::move(restored_config), restored, diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();

  const auto *source_cp = source.soc->xcd(0)->command_processor();
  EXPECT_EQ(source_cp->shader_engine_placement().cu_cursors, (std::vector<size_t>{1, 1}));
  EXPECT_EQ(restored.soc->xcd(0)->command_processor()->shader_engine_placement(),
            source_cp->shader_engine_placement());
  const std::map<std::pair<uint32_t, uint32_t>, HwIdPlacement> expected{
      {{1, 0}, {1, 0, 1}}, {{1, 1}, {3, 1, 1}}, {{2, 0}, {0, 0, 0}}};
  EXPECT_EQ(place_after_restore(restored, KD_ADDR), expected);
}

/// Where a workgroup ran on gfx1100: its CU in topology order and the
/// WAVE_HW_ID1 WGP_ID, SIMD_ID[0] and SE_ID it read.
struct WgpHwIdPlacement {
  uint32_t cu = UINT32_MAX;
  uint32_t wgp_id = 0;
  uint32_t simd_id0 = 0;
  uint32_t se_id = 0;

  bool operator==(const WgpHwIdPlacement &) const = default;
};

std::ostream &operator<<(std::ostream &os, const WgpHwIdPlacement &placement) {
  return os << "CU " << placement.cu << " (WGP_ID " << placement.wgp_id << ", SIMD_ID[0] "
            << placement.simd_id0 << ", SE_ID " << placement.se_id << ")";
}

/// Parameters of a gfx1100 topology @p layout names, for Wave64 workgroups of
/// one wave in WGP mode, or CU mode when @p wgp_mode is false.
TwoSpiDispatch gfx1100_quad_params(TwoCuLayout layout, bool wgp_mode = true) {
  TwoSpiDispatch params;
  params.arch = "rdna3";
  params.layout = layout;
  params.kernel_vgprs = 32;
  params.vgpr_granule = 4; // Wave64
  params.wgp_mode = wgp_mode;
  return params;
}

/// Write gfx1100 kernels tagged 0, 1 and 2 at @p kd_addr, 0x100 bytes apart,
/// in WGP mode but for the last, which runs in CU mode.
void write_gfx1100_wgp_kernels(TwoCuLayout layout, amdgpu::GpuMemory *memory, uint64_t kd_addr) {
  for (uint32_t tag = 0; tag < 3; ++tag) {
    // s_getreg_b32 s5, hwreg(HW_REG_HW_ID1, 8, 1); s_getreg_b32 s7, hwreg(HW_REG_HW_ID1, 10, 4);
    // s_getreg_b32 s8, hwreg(HW_REG_HW_ID1, 18, 3); s_mov_b32 s6, tag; s_endpgm
    write_two_cu_kernel(gfx1100_quad_params(layout, tag != 2),
                        {0xB8850217, 0xB8871A97, 0xB8881497, 0xBE860080 + tag, 0xBFB00000}, memory,
                        kd_addr + tag * 0x100);
  }
}

/// Where each workgroup that halted on @p two ran, by (tag, workgroup id).
std::map<std::pair<uint32_t, uint32_t>, WgpHwIdPlacement> wgp_placements(const TwoCuSoc &two) {
  std::map<std::pair<uint32_t, uint32_t>, WgpHwIdPlacement> placements;
  for (const auto &snapshot : two.halts->snapshots()) {
    placements[{snapshot.sgpr(6), snapshot.wg_id}] = {
        two.cu_index(snapshot.cu_id), snapshot.sgpr(7), snapshot.sgpr(5), snapshot.sgpr(8)};
  }
  return placements;
}

/// On gfx1100 @p layout, run @p retired WGP-mode workgroups of the kernel
/// tagged 0 that write_gfx1100_wgp_kernels() wrote at @p kd_addr, save a
/// checkpoint, and restore it into @p restored. @p source keeps the VM that
/// saved it.
void checkpoint_after_wgp_workgroups(TwoCuLayout layout, uint32_t retired, uint64_t kd_addr,
                                     TwoCuSoc &source, TwoCuSoc &restored) {
  const TwoSpiDispatch params = gfx1100_quad_params(layout);
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(build_two_cu_soc(params, source, diagnostic.emitter()).succeeded())
      << diagnostic.message();
  write_gfx1100_wgp_kernels(layout, source.soc->memory(), kd_addr);
  {
    test::AqlQueue queue(source.soc->memory(), source.soc->xcd(0)->command_processor());
    queue.dispatch(kd_addr, retired * 64, 64);
    source.engine->run();
  }
  ASSERT_EQ(source.halts->snapshots().size(), retired);

  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-wgp-cursor-"));
  ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc, 0, source.loaded.engine_config, 1,
                                      diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  config::LoadedConfig restored_config;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored_config));
  ASSERT_TRUE(attach_two_cu_soc(params, std::move(restored_config), restored, diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  EXPECT_EQ(restored.soc->xcd(0)->command_processor()->shader_engine_placement(),
            source.soc->xcd(0)->command_processor()->shader_engine_placement());
}

TEST(CheckpointTest, RestoredVmResumesEachShaderEnginesWgpCursor) {
  // WGP-mode workgroups take the WGPs of a shader engine in turn, and the CUs
  // of a WGP in turn across them. One Wave64 workgroup takes CU 0 of WGP 0, so
  // the next takes CU 1 of WGP 1, which reads WGP_ID 1 and SIMD_ID[0] 1. After
  // two, the next takes CU 0 of WGP 0 again, and after three CU 1 of WGP 1.
  // A VM restored from a checkpoint saved after each count must place its next
  // workgroup the same way.
  for (uint32_t retired = 1; retired <= 3; ++retired) {
    SCOPED_TRACE(testing::Message() << retired << " workgroups before the checkpoint");
    constexpr uint64_t KD_ADDR = 0x1000;
    TwoCuSoc source, restored;
    ASSERT_NO_FATAL_FAILURE(checkpoint_after_wgp_workgroups(TwoCuLayout::ShaderEngineQuad, retired,
                                                            KD_ADDR, source, restored));
    const auto placement = source.soc->xcd(0)->command_processor()->shader_engine_placement();
    EXPECT_EQ(placement.wgp_cursors, (std::vector<size_t>{retired % 2}));
    EXPECT_EQ(placement.wgp_half_cursors, (std::vector<uint32_t>{retired % 2}));

    constexpr uint64_t kRing = 0xF0200000;
    test::AqlQueue queue(restored.soc->memory(), restored.soc->xcd(0)->command_processor(), kRing,
                         test::AqlQueue::DEFAULT_RING_SIZE, kRing + 0x10000, kRing + 0x10008,
                         kRing + 0x10010, /*xcd_fanout=*/false, /*queue_id=*/2);
    queue.dispatch(KD_ADDR + 0x100, 64, 64);
    restored.engine->run();
    const uint32_t odd = retired % 2;
    const std::map<std::pair<uint32_t, uint32_t>, WgpHwIdPlacement> expected{
        {{1, 0}, {3 * odd, odd, odd, 0}}};
    EXPECT_EQ(wgp_placements(restored), expected);
  }
}

TEST(CheckpointTest, RestoredWgpCursorsKeepEachQueuesShaderEngine) {
  // Two WGP-mode workgroups take CU 0 of the first WGP of each shader engine,
  // so each engine's next WGP-mode workgroup goes to CU 1 of its second WGP.
  // After a checkpoint saved then, two more do so, and a CU-mode workgroup
  // from a queue that may not use shader engine 0's second WGP goes to shader
  // engine 0's first, which is idle. A VM restored from that checkpoint must
  // place all three the same way, rather than fill both first WGPs and so
  // send the CU-mode workgroup to shader engine 1.
  constexpr uint64_t KD_ADDR = 0x1000;
  TwoCuSoc source, restored;
  ASSERT_NO_FATAL_FAILURE(checkpoint_after_wgp_workgroups(TwoCuLayout::ShaderEngineQuads, 2,
                                                          KD_ADDR, source, restored));
  const auto placement = source.soc->xcd(0)->command_processor()->shader_engine_placement();
  EXPECT_EQ(placement.wgp_cursors, (std::vector<size_t>{1, 1}));
  EXPECT_EQ(placement.wgp_half_cursors, (std::vector<uint32_t>{1, 1}));

  auto *cp = restored.soc->xcd(0)->command_processor();
  constexpr uint64_t kRingA = 0xF0200000, kRingB = 0xF0400000;
  test::AqlQueue queue_a(restored.soc->memory(), cp, kRingA, test::AqlQueue::DEFAULT_RING_SIZE,
                         kRingA + 0x10000, kRingA + 0x10008, kRingA + 0x10010,
                         /*xcd_fanout=*/false, /*queue_id=*/2);
  test::AqlQueue queue_b(restored.soc->memory(), cp, kRingB, test::AqlQueue::DEFAULT_RING_SIZE,
                         kRingB + 0x10000, kRingB + 0x10008, kRingB + 0x10010,
                         /*xcd_fanout=*/false, /*queue_id=*/3);
  std::vector<amdgpu::ComputeUnitCore *> allowed = restored.cus;
  allowed.erase(allowed.begin() + 2, allowed.begin() + 4);
  cp->set_queue_cu_selection(/*queue_id=*/3, /*process_id=*/0,
                             amdgpu::QueueCuSelection(std::in_place, std::move(allowed)));
  queue_a.dispatch(KD_ADDR + 0x100, 2 * 64, 64);
  queue_b.dispatch(KD_ADDR + 0x200, 64, 64);
  restored.engine->run();
  const std::map<std::pair<uint32_t, uint32_t>, WgpHwIdPlacement> expected{
      {{1, 0}, {3, 1, 1, 0}}, {{1, 1}, {7, 1, 1, 1}}, {{2, 0}, {0, 0, 0, 0}}};
  EXPECT_EQ(wgp_placements(restored), expected);
}

TEST(CheckpointTest, SaveRejectsComputeUnitsWithDifferentRegisterBlocks) {
  // A checkpoint stores one CU configuration, which restore gives every CU, so
  // CUs whose SGPR or VGPR blocks differ cannot be saved. Matching blocks save
  // and restore unchanged.
  struct Blocks {
    std::array<uint32_t, 2> sgprs;
    std::array<uint32_t, 2> vgprs;
    bool saves;
  };
  for (const Blocks &blocks :
       {Blocks{{96, 104}, {256, 256}, false}, Blocks{{104, 96}, {256, 256}, false},
        Blocks{{104, 104}, {256, 128}, false}, Blocks{{104, 104}, {256, 256}, true},
        Blocks{{96, 96}, {128, 128}, true}}) {
    SCOPED_TRACE(testing::Message()
                 << "SGPR blocks " << blocks.sgprs[0] << "," << blocks.sgprs[1] << ", VGPR blocks "
                 << blocks.vgprs[0] << "," << blocks.vgprs[1]);
    TwoSpiDispatch params;
    params.sgprs_per_wf = blocks.sgprs;
    params.vgprs_per_wf = blocks.vgprs;
    util::StringDiagnostic diagnostic;
    TwoCuSoc source;
    ASSERT_TRUE(build_two_cu_soc(params, source, diagnostic.emitter()).succeeded())
        << diagnostic.message();

    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-register-blocks-"));
    const util::Result saved = config::save_checkpoint(
        file.path(), *source.soc, 0, source.loaded.engine_config, 1, diagnostic.emitter());
    if (!blocks.saves) {
      EXPECT_TRUE(saved.failed());
      EXPECT_THAT(diagnostic.message(),
                  testing::HasSubstr("Cannot checkpoint compute units with different register "
                                     "blocks"));
      EXPECT_THAT(diagnostic.message(), testing::HasSubstr(source.cus[1]->full_path() + " has "));
      continue;
    }
    ASSERT_TRUE(saved.succeeded()) << diagnostic.message();
    config::LoadedConfig restored_config;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored_config));
    TwoCuSoc restored;
    ASSERT_TRUE(
        attach_two_cu_soc(params, std::move(restored_config), restored, diagnostic.emitter())
            .succeeded())
        << diagnostic.message();
    for (const amdgpu::ComputeUnitCore *cu : restored.cus) {
      EXPECT_EQ(cu->config().sgprs_per_wf, blocks.sgprs[0]);
      EXPECT_EQ(cu->config().vgprs_per_wf, blocks.vgprs[0]);
    }
  }
}

TEST(CheckpointTest, SaveRejectsComputeUnitsWithDifferentLdsOrWaveSlots) {
  // Restore gives every CU the stored CU's LDS and wave slots too, so CUs whose
  // LDS or wave slots differ cannot be saved, whether they sit on different
  // XCDs or on different shader engines of one. Matching CUs save and restore.
  struct Case {
    TwoCuLayout layout;
    std::array<uint32_t, 2> lds_size_kb;
    std::array<uint32_t, 2> num_wf_slots;
    const char *rejection; ///< Start of the save error, or null if it saves.
  };
  constexpr const char *kLds = "Cannot checkpoint compute units with different LDS sizes: ";
  constexpr const char *kSlots =
      "Cannot checkpoint compute units with different wave slot counts: ";
  for (const Case &c : {Case{TwoCuLayout::Xcds, {32, 64}, {10, 10}, kLds},
                        Case{TwoCuLayout::ShaderEngines, {64, 32}, {10, 10}, kLds},
                        Case{TwoCuLayout::ShaderEngines, {64, 64}, {10, 1}, kSlots},
                        Case{TwoCuLayout::Xcds, {32, 32}, {10, 10}, nullptr},
                        Case{TwoCuLayout::ShaderEngines, {32, 32}, {1, 1}, nullptr}}) {
    SCOPED_TRACE(testing::Message()
                 << (c.layout == TwoCuLayout::Xcds ? "two XCDs" : "two shader engines") << ", LDS "
                 << c.lds_size_kb[0] << "," << c.lds_size_kb[1] << " KiB, wave slots "
                 << c.num_wf_slots[0] << "," << c.num_wf_slots[1]);
    TwoSpiDispatch params;
    params.layout = c.layout;
    params.lds_size_kb = c.lds_size_kb;
    params.num_wf_slots = c.num_wf_slots;
    util::StringDiagnostic diagnostic;
    TwoCuSoc source;
    ASSERT_TRUE(build_two_cu_soc(params, source, diagnostic.emitter()).succeeded())
        << diagnostic.message();

    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-cu-resources-"));
    const util::Result saved = config::save_checkpoint(
        file.path(), *source.soc, 0, source.loaded.engine_config, 1, diagnostic.emitter());
    if (c.rejection) {
      EXPECT_TRUE(saved.failed());
      EXPECT_THAT(diagnostic.message(),
                  testing::HasSubstr(c.rejection + source.cus[1]->full_path() + " has "));
      continue;
    }
    ASSERT_TRUE(saved.succeeded()) << diagnostic.message();
    config::LoadedConfig restored_config;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored_config));
    TwoCuSoc restored;
    ASSERT_TRUE(
        attach_two_cu_soc(params, std::move(restored_config), restored, diagnostic.emitter())
            .succeeded())
        << diagnostic.message();
    for (const amdgpu::ComputeUnitCore *cu : restored.cus) {
      EXPECT_EQ(cu->config().lds_size_kb, c.lds_size_kb[0]);
      EXPECT_EQ(cu->num_wf_slots(), c.num_wf_slots[0]);
    }
  }
}

TEST(ConfigLoaderTest, DispatchSkipsShaderEnginesWithNarrowSgprBlocks) {
  // The kernel requests 104 SGPRs and uses s96, so it cannot run on the engine
  // whose CU has 96-register SGPR blocks, whichever engine that is.
  for (const std::array<uint32_t, 2> sgprs :
       {std::array<uint32_t, 2>{104, 96}, std::array<uint32_t, 2>{96, 104}}) {
    SCOPED_TRACE(testing::Message() << "SGPR blocks " << sgprs[0] << "," << sgprs[1]);
    TwoSpiDispatch params;
    params.sgprs_per_wf = sgprs;
    params.code = cdna3_copy_s96_kernel();

    util::StringDiagnostic diagnostic;
    TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    const uint32_t wide = sgprs[0] == 104 ? 0 : 1;
    EXPECT_EQ(result.value(), (std::vector<TwoSpiWorkgroup>{{wide, 1}, {wide, 1}}));
  }
}

TEST(ConfigLoaderTest, FanoutDispatchUsesTheLdsOfEveryXcd) {
  // Workgroups that each request 48 KiB of LDS fit only on XCD 1, whose CU
  // has 64 KiB where XCD 0's has 32 KiB. A fanned-out dispatch may run on any
  // XCD, so it runs there whichever XCD owns the queue.
  for (const uint32_t owner : {0u, 1u}) {
    SCOPED_TRACE(testing::Message() << "owner XCD " << owner);
    TwoSpiDispatch params;
    params.layout = TwoCuLayout::Xcds;
    params.owner_xcd = owner;
    params.lds_size_kb = {32, 64};
    params.group_segment_bytes = 48 * 1024;
    params.code = {0xBF810000}; // s_endpgm

    util::StringDiagnostic diagnostic;
    TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    ASSERT_EQ(result.value().size(), 2u);
    for (const TwoSpiWorkgroup &workgroup : result.value()) {
      EXPECT_EQ(workgroup.cu, 1u);
    }
  }
}

/// Addresses of the amd_queue_t and doorbell run_gfx1250_kfd_scratch_cluster() uses.
constexpr uint64_t kGfx1250KfdQueue = 0xF0010000, kGfx1250KfdDoorbell = 0xF0020000;

/// Load @p params' topology into @p two and run a cluster of two single-Wave32
/// workgroups with 64 private bytes per lane on a gfx1250 KFD queue owned by
/// XCD @p owner and fanned out to every XCD. The queue's scratch ring provides
/// ten waves per shader engine, so it sets the per-engine scratch stride.
void run_gfx1250_kfd_scratch_cluster(const TwoSpiDispatch &params, uint32_t owner, TwoCuSoc &two) {
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(build_two_cu_soc(params, two, diagnostic.emitter()).succeeded())
      << diagnostic.message();
  auto *memory = two.soc->memory();
  constexpr uint64_t kKernel = 0x1000, kScratch = 0x200000;
  constexpr uint32_t kPrivateBytes = 64;
  write_two_cu_kernel(params, {0xBFB00000}, memory, kKernel); // s_endpgm
  memory->write32(kKernel +
                      offsetof(rocjitsu::amdhsa::kernel_descriptor_t, private_segment_fixed_size),
                  kPrivateBytes);

  amd_queue_v2_t queue_desc{};
  queue_desc.scratch_backing_memory_location = kScratch;
  // Ten waves per shader engine of 64 bytes per lane, in 256-byte units.
  queue_desc.compute_tmpring_size = 10u | ((kPrivateBytes * 32 / 256) << 12);
  queue_desc.write_dispatch_id = 1;
  memory->load_image(reinterpret_cast<const uint8_t *>(&queue_desc), sizeof(queue_desc),
                     kGfx1250KfdQueue);
  memory->write64(kGfx1250KfdDoorbell, 1);
  amdgpu::AmdExtKernelDispatchPacket packet{};
  packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  packet.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  packet.setup = 1;
  packet.workgroup_size_x = params.wavefront_size;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.cluster_count_x = packet.cluster_count_y = packet.cluster_count_z = 1;
  packet.cluster_size_x = 2;
  packet.cluster_size_y = packet.cluster_size_z = 1;
  packet.kernel_object = kKernel;
  memory->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                     test::AqlQueue::DEFAULT_RING_ADDR);

  amdgpu::ComputeQueueConfig queue{};
  queue.queue_id = 1;
  queue.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
  queue.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
  queue.read_ptr_va = kGfx1250KfdQueue + offsetof(amd_queue_t, read_dispatch_id);
  queue.write_ptr_va = kGfx1250KfdQueue + offsetof(amd_queue_t, write_dispatch_id);
  queue.doorbell_va = kGfx1250KfdDoorbell;
  queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
  queue.uses_kfd_queue_abi = true;
  queue.xcd_fanout = true;
  auto *cp = two.soc->xcd(owner)->command_processor();
  ASSERT_NE(cp->register_queue(std::move(queue)), 0u);
  two.engine->schedule_event_now(cp->doorbell_event());
  two.engine->run();
}

TEST(ConfigLoaderTest, Gfx1250FanoutScratchAdmissionUsesTheWidestXcd) {
  // A gfx1250 KFD queue provisions ten scratch waves per shader engine. XCD
  // 0's CUs have one wave slot each, so each of its engines has one scratch
  // ID; XCD 1's have ten. A cluster of two single-wave workgroups with private
  // memory fits only on an engine of XCD 1. Both XCDs have two engines and the
  // queue sets the stride, so they share one scratch layout, and a fanned-out
  // dispatch runs there whichever XCD owns the queue.
  for (const uint32_t owner : {0u, 1u}) {
    SCOPED_TRACE(testing::Message() << "owner XCD " << owner);
    TwoSpiDispatch params;
    params.arch = "cdna5";
    params.layout = TwoCuLayout::XcdShaderEngines;
    params.sgprs_per_wf = {128, 128};
    params.vgprs_per_wf = {512, 512};
    params.num_wf_slots = {1, 10};
    params.kernel_vgprs = 512;
    params.vgpr_granule = 16;
    params.wavefront_size = 32;
    TwoCuSoc two;
    ASSERT_NO_FATAL_FAILURE(run_gfx1250_kfd_scratch_cluster(params, owner, two));

    ASSERT_EQ(two.halts->snapshots().size(), 2u);
    const uint32_t first_cu = two.cu_index(two.halts->snapshots().front().cu_id);
    EXPECT_GE(first_cu, 2u) << "the cluster ran on XCD 0";
    for (const auto &snapshot : two.halts->snapshots()) {
      EXPECT_EQ(two.cu_index(snapshot.cu_id), first_cu) << "workgroup " << snapshot.wg_id;
    }
    EXPECT_EQ(two.soc->memory()->read64(kGfx1250KfdQueue + offsetof(amd_queue_t, read_dispatch_id)),
              1u);
    for (uint32_t xcd = 0; xcd < 2; ++xcd) {
      EXPECT_FALSE(two.soc->xcd(xcd)->command_processor()->queue_faulted_for_test(1, 0))
          << "xcd" << xcd;
    }
  }
}

TEST(ConfigLoaderTest, Gfx1250FanoutScratchOnUnevenEnginesKeepsTheOwnersBound) {
  // XCD 0 has two shader engines of one CU with one wave slot, XCD 1 one engine
  // of one CU with ten. Each XCD multiplies its XCC index by its own engine
  // count, so the XCDs do not share one scratch layout even with the queue's
  // stride. A queue owned by XCD 0 keeps its bound of one scratch ID per engine
  // and rejects the two-workgroup cluster; one owned by XCD 1 runs it there.
  for (const uint32_t owner : {0u, 1u}) {
    SCOPED_TRACE(testing::Message() << "owner XCD " << owner);
    TwoSpiDispatch params;
    params.arch = "cdna5";
    params.layout = TwoCuLayout::XcdUnevenShaderEngines;
    params.sgprs_per_wf = {128, 128};
    params.vgprs_per_wf = {512, 512};
    params.num_wf_slots = {1, 10};
    params.kernel_vgprs = 512;
    params.vgpr_granule = 16;
    params.wavefront_size = 32;
    TwoCuSoc two;
    ASSERT_NO_FATAL_FAILURE(run_gfx1250_kfd_scratch_cluster(params, owner, two));

    if (owner == 0) {
      EXPECT_TRUE(two.halts->snapshots().empty());
      EXPECT_TRUE(two.soc->xcd(0)->command_processor()->queue_faulted_for_test(1, 0));
    } else {
      ASSERT_EQ(two.halts->snapshots().size(), 2u);
      for (const auto &snapshot : two.halts->snapshots()) {
        EXPECT_EQ(two.cu_index(snapshot.cu_id), 2u) << "workgroup " << snapshot.wg_id;
      }
      EXPECT_FALSE(two.soc->xcd(1)->command_processor()->queue_faulted_for_test(1, 0));
    }
  }
}

TEST(ConfigLoaderTest, Gfx1250FanoutScratchWithoutAQueueStrideKeepsTheOwnersBound) {
  // Without a queue-provided stride each XCD lays out its scratch slots with
  // its own scratch IDs per engine: ten on XCD 0, one on XCD 1. XCD 0's second
  // ID would then share XCD 1's first slot, so a queue owned by XCD 1 keeps
  // its bound of one ID per engine, and every workgroup reloads what it stored.
  TwoSpiDispatch params;
  params.arch = "cdna5";
  params.layout = TwoCuLayout::Xcds;
  params.sgprs_per_wf = {128, 128};
  params.vgprs_per_wf = {512, 512};
  params.num_wf_slots = {10, 1};
  params.kernel_vgprs = 512;
  params.vgpr_granule = 16;
  params.wavefront_size = 32;
  util::StringDiagnostic diagnostic;
  TwoCuSoc two;
  ASSERT_TRUE(build_two_cu_soc(params, two, diagnostic.emitter()).succeeded())
      << diagnostic.message();
  auto *memory = two.soc->memory();
  constexpr uint64_t kKernel = 0x1000;
  constexpr uint32_t kPrivateBytes = 64, kWorkgroups = 3;
  write_two_cu_kernel(params,
                      {
                          0x7e000275,                         // v_mov_b32 v0, ttmp9
                          0xed06807c, 0x00000000, 0x00000000, // scratch_store_b32 off, v0, off
                          0xbfc10000,                         // s_wait_storecnt 0
                          0xee0b007c, 0x000c0000, 0x00000000, // global_wb scope:SCOPE_SYS
                          0xbfc10000,                         // s_wait_storecnt 0
                          0xee0ac07c, 0x000c0000, 0x00000000, // global_inv scope:SCOPE_SYS
                          0xbfc00000,                         // s_wait_loadcnt 0
                          0xbf830001,                         // s_sleep 1
                          0xed05007c, 0x00000001, 0x00000000, // scratch_load_b32 v1, off, off
                          0xbfc00000,                         // s_wait_loadcnt 0
                          0x7e0a0501,                         // v_readfirstlane_b32 s5, v1
                          0xbfb00000,                         // s_endpgm
                      },
                      memory, kKernel);
  memory->write32(kKernel +
                      offsetof(rocjitsu::amdhsa::kernel_descriptor_t, private_segment_fixed_size),
                  kPrivateBytes);
  auto *cp = two.soc->xcd(1)->command_processor();
  test::AqlQueue queue(memory, cp, test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/true);
  queue.dispatch(kKernel, kWorkgroups * params.wavefront_size, params.wavefront_size);
  two.engine->run();

  ASSERT_EQ(two.halts->snapshots().size(), kWorkgroups);
  std::array<uint32_t, 2> workgroups_per_cu{};
  for (const auto &snapshot : two.halts->snapshots()) {
    const uint32_t cu = two.cu_index(snapshot.cu_id);
    ASSERT_LT(cu, workgroups_per_cu.size());
    ++workgroups_per_cu[cu];
    EXPECT_EQ(snapshot.sgpr(5), snapshot.wg_id) << "workgroup " << snapshot.wg_id;
  }
  EXPECT_EQ(workgroups_per_cu, (std::array<uint32_t, 2>{2, 1}));
  for (uint32_t xcd = 0; xcd < 2; ++xcd) {
    EXPECT_FALSE(two.soc->xcd(xcd)->command_processor()->queue_faulted_for_test(1, 0))
        << "xcd" << xcd;
  }
}

TEST(ConfigLoaderTest, FanoutDispatchSkipsXcdsWithNarrowRegisterBlocks) {
  // A fanned-out dispatch keeps the registers its descriptor requests on every
  // XCD, whichever XCD owns the queue, so it runs only on the XCD wide enough.
  for (const uint32_t owner : {0u, 1u}) {
    SCOPED_TRACE(testing::Message() << "owner XCD " << owner);
    {
      TwoSpiDispatch params;
      params.layout = TwoCuLayout::Xcds;
      params.owner_xcd = owner;
      params.sgprs_per_wf = {96, 104};
      params.code = cdna3_copy_s96_kernel();

      util::StringDiagnostic diagnostic;
      TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
      ASSERT_TRUE(result.succeeded()) << diagnostic.message();
      EXPECT_EQ(result.value(), (std::vector<TwoSpiWorkgroup>{{1, 1}, {1, 1}}));
    }
    {
      TwoSpiDispatch params;
      params.arch = "cdna5";
      params.layout = TwoCuLayout::Xcds;
      params.owner_xcd = owner;
      params.sgprs_per_wf = {128, 128};
      params.vgprs_per_wf = {256, 512};
      params.kernel_vgprs = 512;
      params.vgpr_granule = 16;
      params.wavefront_size = 32;
      params.code = {0xBFB00000}; // s_endpgm

      util::StringDiagnostic diagnostic;
      TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
      ASSERT_TRUE(result.succeeded()) << diagnostic.message();
      ASSERT_EQ(result.value().size(), 2u);
      EXPECT_EQ(result.value()[0].cu, 1u);
      EXPECT_EQ(result.value()[1].cu, 1u);
    }
  }
}

TEST(ConfigLoaderTest, Gfx1250DispatchWithoutSgprCountNeedsImplicitAllocation) {
  // A gfx1250 descriptor whose SGPR field is zero gets the fixed 106-SGPR
  // allocation, so its kernel can use s96 and runs only on the CU wide enough.
  for (const std::array<uint32_t, 2> sgprs :
       {std::array<uint32_t, 2>{128, 96}, std::array<uint32_t, 2>{96, 128}}) {
    SCOPED_TRACE(testing::Message() << "SGPR blocks " << sgprs[0] << "," << sgprs[1]);
    TwoSpiDispatch params;
    params.arch = "cdna5";
    params.sgprs_per_wf = sgprs;
    params.vgprs_per_wf = {512, 512};
    params.kernel_sgprs = 0;
    params.kernel_vgprs = 512;
    params.vgpr_granule = 16;
    params.wavefront_size = 32;
    // s_mov_b32 s96, 1; s_mov_b32 s5, s96; s_endpgm
    params.code = {0xBEE00081, 0xBE850060, 0xBFB00000};

    util::StringDiagnostic diagnostic;
    TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    const uint32_t wide = sgprs[0] == 128 ? 0 : 1;
    EXPECT_EQ(result.value(), (std::vector<TwoSpiWorkgroup>{{wide, 1}, {wide, 1}}));
  }
}

TEST(ConfigLoaderTest, Pm4DispatchSkipsShaderEnginesWithNarrowSgprBlocks) {
  // COMPUTE_PGM_RSRC1 requests 104 SGPRs and the kernel uses s96, so on CDNA3
  // each wave needs a 104-SGPR allocation, which only one engine's CU has.
  for (const std::array<uint32_t, 2> sgprs :
       {std::array<uint32_t, 2>{104, 96}, std::array<uint32_t, 2>{96, 104}}) {
    for (const uint32_t workgroups : {1u, 2u}) {
      SCOPED_TRACE(testing::Message() << "SGPR blocks " << sgprs[0] << "," << sgprs[1] << ", "
                                      << workgroups << " workgroups");
      TwoSpiDispatch params;
      params.pm4 = true;
      params.sgprs_per_wf = sgprs;
      params.num_workgroups = workgroups;
      params.code = cdna3_copy_s96_kernel();

      util::StringDiagnostic diagnostic;
      TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
      ASSERT_TRUE(result.succeeded()) << diagnostic.message();
      const uint32_t wide = sgprs[0] == 104 ? 0 : 1;
      EXPECT_EQ(result.value(), std::vector<TwoSpiWorkgroup>(workgroups, {wide, 1}));
    }
  }
}

TEST(ConfigLoaderTest, DispatchSkipsShaderEnginesWithNarrowVgprBlocks) {
  // gfx1250 has no AccVGPR bank, so the configured VGPR block is the physical one.
  for (const std::array<uint32_t, 2> vgprs :
       {std::array<uint32_t, 2>{512, 256}, std::array<uint32_t, 2>{256, 512}}) {
    SCOPED_TRACE(testing::Message() << "VGPR blocks " << vgprs[0] << "," << vgprs[1]);
    TwoSpiDispatch params;
    params.arch = "cdna5";
    params.sgprs_per_wf = {128, 128};
    params.vgprs_per_wf = vgprs;
    params.kernel_vgprs = 512;
    params.vgpr_granule = 16;
    params.wavefront_size = 32;
    params.code = {0xBFB00000}; // s_endpgm

    util::StringDiagnostic diagnostic;
    TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    const uint32_t wide = vgprs[0] == 512 ? 0 : 1;
    ASSERT_EQ(result.value().size(), 2u);
    EXPECT_EQ(result.value()[0].cu, wide);
    EXPECT_EQ(result.value()[1].cu, wide);
  }
}

TEST(ConfigLoaderTest, WgpDispatchRunsOnTheHalfWithWideEnoughBlocks) {
  // A WGP-mode workgroup's waves all run on one CU of the pair, so only that CU
  // needs blocks wide enough for the 256 VGPRs the kernel requests.
  for (const std::array<uint32_t, 2> vgprs :
       {std::array<uint32_t, 2>{256, 128}, std::array<uint32_t, 2>{128, 256}}) {
    SCOPED_TRACE(testing::Message() << "VGPR blocks " << vgprs[0] << "," << vgprs[1]);
    TwoSpiDispatch params;
    params.arch = "rdna2";
    params.layout = TwoCuLayout::Wgp;
    params.vgprs_per_wf = vgprs;
    params.vgpr_granule = 4; // Wave64
    params.wgp_mode = true;
    params.code = {0xBF810000}; // s_endpgm

    util::StringDiagnostic diagnostic;
    TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    const uint32_t wide = vgprs[0] == 256 ? 0 : 1;
    ASSERT_EQ(result.value().size(), 2u);
    EXPECT_EQ(result.value()[0].cu, wide);
    EXPECT_EQ(result.value()[1].cu, wide);
  }
}

TEST(ConfigLoaderTest, FanoutSharedVgprsAreCheckedAgainstEveryXcd) {
  // Only XCD1's CU has blocks wide enough for 128 private and 8 shared VGPRs,
  // or for 136 private ones. Either request runs there, whichever XCD owns
  // the queue.
  for (const uint32_t owner : {0u, 1u}) {
    for (const uint32_t shared : {0u, 8u}) {
      SCOPED_TRACE(testing::Message()
                   << "owner XCD " << owner << ", " << shared << " shared VGPRs");
      TwoSpiDispatch params;
      params.arch = "rdna2";
      params.layout = TwoCuLayout::Xcds;
      params.owner_xcd = owner;
      params.vgprs_per_wf = {128, 256};
      params.kernel_vgprs = 136 - shared;
      params.shared_vgprs = shared;
      params.vgpr_granule = 4;    // Wave64
      params.code = {0xBF810000}; // s_endpgm

      util::StringDiagnostic diagnostic;
      TwoSpiDispatchResult result = run_two_spi_dispatch(params, diagnostic.emitter());
      ASSERT_TRUE(result.succeeded()) << diagnostic.message();
      ASSERT_EQ(result.value().size(), 2u);
      EXPECT_EQ(result.value()[0].cu, 1u);
      EXPECT_EQ(result.value()[1].cu, 1u);
    }
  }
}

std::string functional_quantum_checkpoint_config(uint32_t first, uint32_t second,
                                                 uint32_t lds_size_kib = 0) {
  const std::string lds =
      lds_size_kib ? R"({"key":"lds_size_kb","value":")" + std::to_string(lds_size_kib) + R"("},)"
                   : "";
  return R"({"config_version":1,"max_ticks":10000,"num_threads":1,"exec_mode":"functional",
    "vm":{"arch":"cdna3"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu0","type":"compute_unit","config":[
            )" +
         lds + R"({"key":"functional_quantum","value":")" + std::to_string(first) + R"("}]},
          {"name":"cu1","type":"compute_unit","config":[
            )" +
         lds + R"({"key":"functional_quantum","value":")" + std::to_string(second) + R"("}]}
        ]}
      ]}
    ]}}})";
}

TEST(ConfigLoaderTest, ComponentFailuresReturnDiagnosticsWithoutThrowing) {
  struct Case {
    std::string_view before, after, diagnostic;
  };
  const Case cases[] = {
      {R"("name":"soc","type":"soc")", R"("name":"soc","type":"unknown")",
       "Unknown component type for root: unknown"},
      {R"("name":"cu0","type":"compute_unit")", R"("name":"cu0","type":"unknown")",
       "Unknown type: unknown"},
      {R"("name":"vram","type":"gpu_memory")", R"("name":"vram","type":"iod")",
       "IOD requires gpu_memory"},
      {R"("name":"vram","type":"gpu_memory")", R"("name":"vram","type":"composite")",
       "Topology must contain a 'gpu_memory' component"},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(c.diagnostic);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, c.before, c.after));
    util::StringDiagnostic diagnostic;
    const auto result =
        config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter());
    EXPECT_TRUE(result.failed());
    EXPECT_EQ(diagnostic.message(), c.diagnostic);
  }
}

[[nodiscard]] testing::AssertionResult
write_legacy_quantum_checkpoint(test::ScopedTempFile &file, uint32_t dispatch_threads = 1,
                                uint32_t num_cus = 1, bool include_allocations = false,
                                bool active_wave = false) {
  flatbuffers::FlatBufferBuilder builder;
  auto arch = builder.CreateString("cdna3");
  // The legacy writer supplied only the first four values. With the original
  // wire default of zero, functional_quantum was absent from the table.
  auto cu_config = fb::CreateComputeUnitConfig(builder, 1, 104, 256, 64);
  auto se_config = fb::CreateShaderEngineConfig(builder, num_cus, cu_config);
  auto xcd_config = fb::CreateXcdConfig(builder, 1, se_config);
  auto gpu_config = fb::CreateAmdgpuConfig(builder, 1, 0, xcd_config);
  auto vm_config = fb::CreateVirtualMachineConfig(builder, arch, gpu_config);
  auto exec_mode = builder.CreateString("functional");
  flatbuffers::Offset<flatbuffers::Vector<flatbuffers::Offset<fb::ExecutionThreadChoice>>> choices;
  if (include_allocations) {
    // Use only the fields present in the first allocation-table schema.
    std::vector<flatbuffers::Offset<fb::ExecutionThreadChoice>> entries{
        fb::CreateExecutionThreadChoice(builder, 1, 2)};
    choices = builder.CreateVector(entries);
  }
  auto simulation_config =
      fb::CreateSimulationConfig(builder, 10000, 1, exec_mode, vm_config, 0, 0, dispatch_threads,
                                 include_allocations ? 2 : 0, choices);

  auto cu_name = builder.CreateString("gpu_soc.xcd0.se0.cu0");
  std::vector<flatbuffers::Offset<fb::WavefrontState>> legacy_waves;
  if (active_wave) {
    legacy_waves.push_back(fb::CreateWavefrontState(builder, 0, 0, 0x1000));
  }
  auto wavefronts = builder.CreateVector(legacy_waves);
  // Supply only legacy fields so the appended per-CU quantum marker is absent.
  auto cu_state = fb::CreateComputeUnitState(builder, cu_name, wavefronts, 0);
  std::vector<flatbuffers::Offset<fb::ComputeUnitState>> cu_state_offsets{cu_state};
  auto cu_states = builder.CreateVector(cu_state_offsets);
  auto checkpoint = fb::CreateSimulationCheckpoint(builder, 0, simulation_config, cu_states);
  builder.Finish(checkpoint);

  if (testing::AssertionResult result = file.initialize("rocjitsu-legacy-quantum-checkpoint-");
      !result) {
    return result;
  }
  return file.write(std::string_view(reinterpret_cast<const char *>(builder.GetBufferPointer()),
                                     builder.GetSize()));
}

TEST(CheckpointTest, InvalidExecutionThreadAllocationsReturnFailure) {
  struct InvalidAllocation {
    int32_t helpers;
    std::vector<config::ExecutionThreadChoice> choices;
    const char *message;
  };
  constexpr const char *helper_message = "async_helper_threads must be -1 or between 0 and 128";
  constexpr const char *choice_message =
      "thread_allocations require num_threads >= 1, "
      "cpu_dispatch_threads >= 1 and async_helper_threads <= 128";
  const InvalidAllocation cases[] = {
      {-2, {}, helper_message},           {129, {}, helper_message},
      {0, {{0, 1, 0}}, choice_message},   {0, {{1, 0, 0}}, choice_message},
      {0, {{1, 1, 129}}, choice_message},
  };

  const std::string json = functional_quantum_checkpoint_config(7, 37);
  rj_vm_t *raw_source = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw_source),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_source, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw_source, &rj_vm_destroy);

  for (const auto &invalid : cases) {
    SCOPED_TRACE(invalid.helpers);
    SCOPED_TRACE(invalid.message);
    flatbuffers::FlatBufferBuilder builder;
    auto arch = builder.CreateString("cdna3");
    auto cu_config = fb::CreateComputeUnitConfig(builder, 1, 104, 256, 64);
    auto se_config = fb::CreateShaderEngineConfig(builder, 1, cu_config);
    auto xcd_config = fb::CreateXcdConfig(builder, 1, se_config);
    auto gpu_config = fb::CreateAmdgpuConfig(builder, 1, 0, xcd_config);
    auto vm_config = fb::CreateVirtualMachineConfig(builder, arch, gpu_config);
    auto exec_mode = builder.CreateString("functional");
    std::vector<flatbuffers::Offset<fb::ExecutionThreadChoice>> entries;
    for (const auto &choice : invalid.choices) {
      entries.push_back(fb::CreateExecutionThreadChoice(builder, choice.engines, choice.dispatch,
                                                        choice.helpers));
    }
    auto choices = builder.CreateVector(entries);
    auto simulation_config = fb::CreateSimulationConfig(builder, 0, 1, exec_mode, vm_config, 0, 0,
                                                        1, 0, choices, invalid.helpers);
    auto checkpoint = fb::CreateSimulationCheckpoint(builder, 0, simulation_config);
    builder.Finish(checkpoint);

    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-invalid-allocation-checkpoint-"));
    ASSERT_TRUE(file.write(std::string_view(
        reinterpret_cast<const char *>(builder.GetBufferPointer()), builder.GetSize())));
    util::StringDiagnostic diagnostic;
    util::FailureOr<config::LoadedConfig> result =
        config::restore_checkpoint(file.path(), diagnostic.emitter());
    ASSERT_TRUE(result.failed());
    EXPECT_EQ(diagnostic.message(), invalid.message);

    rj_vm_t *restored = source.get();
    testing::internal::CaptureStderr();
    const auto status = rj_vm_restore_checkpoint(file.path().c_str(), &restored);
    const std::string warning = testing::internal::GetCapturedStderr();
    EXPECT_EQ(status, ROCJITSU_STATUS_INVALID_FILE);
    EXPECT_THAT(warning, testing::HasSubstr(invalid.message));
    EXPECT_EQ(restored, source.get());
  }
}

TEST(CheckpointTest, LegacyAbsentFunctionalQuantumUsesNativeDefault) {
  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(write_legacy_quantum_checkpoint(checkpoint_file));
  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *checkpoint = fb::GetSimulationCheckpoint(bytes.data());
  ASSERT_NE(checkpoint, nullptr);
  ASSERT_NE(checkpoint->config(), nullptr);
  ASSERT_NE(checkpoint->config()->vm(), nullptr);
  ASSERT_NE(checkpoint->config()->vm()->gpu(), nullptr);
  ASSERT_NE(checkpoint->config()->vm()->gpu()->xcd(), nullptr);
  ASSERT_NE(checkpoint->config()->vm()->gpu()->xcd()->shader_engine(), nullptr);
  const auto *legacy_config =
      checkpoint->config()->vm()->gpu()->xcd()->shader_engine()->compute_unit();
  ASSERT_NE(legacy_config, nullptr);
  EXPECT_FALSE(
      flatbuffers::IsFieldPresent(legacy_config, fb::ComputeUnitConfig::VT_FUNCTIONAL_QUANTUM));
  EXPECT_FALSE(
      flatbuffers::IsFieldPresent(legacy_config, fb::ComputeUnitConfig::VT_SCRATCH_SLOTS_PER_CU));
  ASSERT_NE(checkpoint->compute_units(), nullptr);
  ASSERT_EQ(checkpoint->compute_units()->size(), 1u);
  EXPECT_FALSE(checkpoint->compute_units()->Get(0)->functional_quantum_present());

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  auto *cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  EXPECT_EQ(cu->config().functional_quantum, amdgpu::ComputeUnitCore::kFunctionalQuantum);
  EXPECT_EQ(cu->scratch_slots_per_cu(), cu->num_wf_slots());
  EXPECT_EQ(cu->config().memory_wait_diagnostics, amdgpu::MemoryWaitDiagnostics::Warn);
  EXPECT_EQ(cu->config().xcnt_diagnostics, amdgpu::MemoryWaitDiagnostics::Off);
  EXPECT_FALSE(checkpoint->compute_units()->Get(0)->memory_wait_checks().has_value());
  EXPECT_FALSE(checkpoint->compute_units()->Get(0)->xcnt_checks().has_value());
}

TEST(CheckpointTest, RoundTripsCdna5ScratchAndDispatchCapacity) {
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1250_mi455x.json", source, 48));
  ASSERT_EQ(source.execution_threads.dispatch, (std::vector<uint32_t>{41}));
  auto *source_cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(15);
  ASSERT_EQ(source_cu->num_wf_slots(), 64u);
  ASSERT_EQ(source_cu->scratch_slots_per_cu(), 32u);
  ASSERT_EQ(source_cu->scratch_scoreboard_base(), 480u);

  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-cdna5-scratch-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *source.soc(), 0,
                                      source.engine_config, source.cpu_dispatch_threads, {},
                                      /*cpu_thread_budget=*/48, source.thread_allocations,
                                      source.legacy_auto_dispatch, source.async_helper_threads)
                  .succeeded());
  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *stored_cu = fb::GetSimulationCheckpoint(bytes.data())
                              ->config()
                              ->vm()
                              ->gpu()
                              ->xcd()
                              ->shader_engine()
                              ->compute_unit();
  ASSERT_NE(stored_cu, nullptr);
  EXPECT_EQ(stored_cu->scratch_slots_per_cu(), 32u);

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  EXPECT_EQ(restored.execution_threads.dispatch, source.execution_threads.dispatch);
  EXPECT_EQ(restored.execution_threads.helpers, source.execution_threads.helpers);
  restored.apply_cpu_dispatch_threads();
  EXPECT_EQ(restored.soc()->dispatch_threads(), source.execution_threads.dispatch.front());
  ASSERT_EQ(restored.soc()->num_xcds(), 8u);
  for (auto *xcd : restored.soc()->xcds()) {
    auto *cp = xcd->command_processor();
    ASSERT_NE(cp, nullptr);
    const auto &cus = cp->compute_units();
    ASSERT_EQ(cus.size(), 32u);
    for (const auto *cu : cus) {
      EXPECT_EQ(cu->num_wf_slots(), 64u);
      EXPECT_EQ(cu->scratch_slots_per_cu(), 32u);
    }
    EXPECT_EQ(cus[15]->scratch_scoreboard_base(), 480u);
    EXPECT_EQ(cus[16]->scratch_scoreboard_base(), 0u);
  }
}

TEST(CheckpointTest, RoundTripsCdna5WgpIds) {
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config(CONFIG_DIR_PATH + "/gfx1250_mi455x.json", source));
  ASSERT_EQ(source.device.num_cu_per_sh, 8u);
  constexpr uint16_t kWgpId = 23 | (10 << 6) | ((4 - 1) << 11);
  constexpr std::array<uint32_t, 6> kCuIndices{0, 5, 7, 8, 13, 15};
  ASSERT_GT(source.soc()->num_xcds(), 0u);
  auto *source_xcd = source.soc()->xcd(0);
  ASSERT_GT(source_xcd->num_shader_engines(), 0u);
  for (auto *se : source_xcd->shader_engines()) {
    ASSERT_EQ(se->num_compute_units(), 16u);
    for (uint32_t cu_index : kCuIndices) {
      auto *cu = se->compute_unit(cu_index);
      auto *wf = cu->dispatch_wf(0, 0, 32, 8);
      ASSERT_NE(wf, nullptr);
      uint32_t value = 0;
      ASSERT_EQ(amdgpu::read_hwreg_field(*wf, kWgpId, value), amdgpu::HwregAccessResult::Success);
      ASSERT_EQ(value, cu_index % 8);
    }
  }

  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-cdna5-wgp-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *source.soc(), 0,
                                      source.engine_config, source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  ASSERT_EQ(restored.soc()->num_xcds(), source.soc()->num_xcds());
  auto *restored_xcd = restored.soc()->xcd(0);
  ASSERT_EQ(restored_xcd->num_shader_engines(), source_xcd->num_shader_engines());
  for (auto *se : restored_xcd->shader_engines()) {
    ASSERT_EQ(se->num_compute_units(), 16u);
    for (uint32_t cu_index : kCuIndices) {
      SCOPED_TRACE(se->full_path() + ".cu" + std::to_string(cu_index));
      auto *cu = se->compute_unit(cu_index);
      auto *wf = cu->wf(0);
      ASSERT_NE(wf, nullptr);
      ASSERT_FALSE(wf->is_halted());
      uint32_t value = 0;
      EXPECT_EQ(amdgpu::read_hwreg_field(*wf, kWgpId, value), amdgpu::HwregAccessResult::Success);
      EXPECT_EQ(value, cu_index % 8);
      wf->halt();
    }
  }
}

TEST(CheckpointTest, LegacyAbsentShaderArrayWidthKeepsWgpIdUnsupportedAcrossResaves) {
  flatbuffers::FlatBufferBuilder builder;
  auto arch = builder.CreateString("cdna5");
  auto cu_config = fb::CreateComputeUnitConfig(builder, 1, 128, 256, 64);
  // Use only the fields in the legacy schema, which cannot distinguish two
  // arrays of eight WGPs from one array of sixteen.
  auto se_config = fb::CreateShaderEngineConfig(builder, 16, cu_config);
  auto xcd_config = fb::CreateXcdConfig(builder, 1, se_config);
  auto gpu_config = fb::CreateAmdgpuConfig(builder, 1, 0, xcd_config);
  auto vm_config = fb::CreateVirtualMachineConfig(builder, arch, gpu_config);
  auto simulation_config = fb::CreateSimulationConfig(builder, 0, 1, 0, vm_config);
  auto checkpoint = fb::CreateSimulationCheckpoint(builder, 0, simulation_config);
  builder.Finish(checkpoint);
  const auto *stored_se = fb::GetSimulationCheckpoint(builder.GetBufferPointer())
                              ->config()
                              ->vm()
                              ->gpu()
                              ->xcd()
                              ->shader_engine();
  EXPECT_FALSE(
      flatbuffers::IsFieldPresent(stored_se, fb::ShaderEngineConfig::VT_CUS_PER_SHADER_ARRAY));

  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-legacy-wgp-checkpoint-"));
  ASSERT_TRUE(checkpoint_file.write(std::string_view(
      reinterpret_cast<const char *>(builder.GetBufferPointer()), builder.GetSize())));
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  auto *cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(13);
  auto *wf = cu->dispatch_wf(0, 0, 32, 8);
  ASSERT_NE(wf, nullptr);
  constexpr uint16_t kWgpId = 23 | (10 << 6) | ((4 - 1) << 11);
  uint32_t value = 0xFFFFFFFFu;
  EXPECT_EQ(amdgpu::read_hwreg_field(*wf, kWgpId, value), amdgpu::HwregAccessResult::Unsupported);
  EXPECT_EQ(value, 0u);
  ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *restored.soc(), 0,
                                      restored.engine_config, restored.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig resaved;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), resaved));
  auto *resaved_wf = resaved.soc()->xcd(0)->shader_engine(0)->compute_unit(13)->wf(0);
  ASSERT_NE(resaved_wf, nullptr);
  ASSERT_FALSE(resaved_wf->is_halted());
  value = 0xFFFFFFFFu;
  EXPECT_EQ(amdgpu::read_hwreg_field(*resaved_wf, kWgpId, value),
            amdgpu::HwregAccessResult::Unsupported);
  EXPECT_EQ(value, 0u);
}

TEST(CheckpointTest, LegacyAbsentCpuDispatchThreadsStaysSerial) {
  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(write_legacy_quantum_checkpoint(checkpoint_file));
  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *checkpoint = fb::GetSimulationCheckpoint(bytes.data());
  ASSERT_NE(checkpoint, nullptr);
  ASSERT_NE(checkpoint->config(), nullptr);
  EXPECT_FALSE(flatbuffers::IsFieldPresent(checkpoint->config(),
                                           fb::SimulationConfig::VT_CPU_DISPATCH_THREADS));

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  EXPECT_EQ(restored.cpu_dispatch_threads, 1u);
  EXPECT_EQ(restored.async_helper_threads, 0);
  EXPECT_EQ(restored.execution_threads.helpers, 0u);
}

TEST(CheckpointTest, LegacyAllocationTableRestoresWithoutHelpers) {
  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(write_legacy_quantum_checkpoint(checkpoint_file, 0, 2, /*include_allocations=*/true));
  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *stored = fb::GetSimulationCheckpoint(bytes.data())->config();
  ASSERT_NE(stored->thread_allocations(), nullptr);
  ASSERT_EQ(stored->thread_allocations()->size(), 1u);
  EXPECT_FALSE(flatbuffers::IsFieldPresent(stored, fb::SimulationConfig::VT_ASYNC_HELPER_THREADS));
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  EXPECT_FALSE(restored.legacy_auto_dispatch);
  EXPECT_EQ(restored.async_helper_threads, 0);
  EXPECT_EQ(restored.thread_allocations, (std::vector<config::ExecutionThreadChoice>{{1, 2, 0}}));
  EXPECT_EQ(restored.execution_threads.helpers, 0u);
  EXPECT_EQ(restored.execution_threads.dispatch, (std::vector<uint32_t>{2}));
}

TEST(CheckpointTest, LegacyAutomaticDispatchKeepsHostSizingAcrossResaves) {
  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(
      write_legacy_quantum_checkpoint(checkpoint_file, /*dispatch_threads=*/0, /*num_cus=*/8));
  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *stored = fb::GetSimulationCheckpoint(bytes.data())->config();
  ASSERT_TRUE(flatbuffers::IsFieldPresent(stored, fb::SimulationConfig::VT_CPU_DISPATCH_THREADS));
  ASSERT_EQ(stored->cpu_dispatch_threads(), 0u);
  ASSERT_EQ(stored->thread_allocations(), nullptr);

  const uint32_t expected = std::min(std::max(amdgpu::available_host_threads(), 1u), 8u);
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  EXPECT_EQ(restored.cpu_dispatch_threads, 0u);
  restored.apply_cpu_dispatch_threads();
  EXPECT_EQ(restored.soc()->dispatch_threads(), expected);
  EXPECT_EQ(restored.execution_threads.dispatch, (std::vector<uint32_t>{expected}));

  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(checkpoint_file.path().c_str(), &raw_vm),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  test::ScopedTempFile resaved_file;
  ASSERT_TRUE(resaved_file.initialize("rocjitsu-legacy-auto-resaved-"));
  ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), resaved_file.path().c_str(), 0),
            ROCJITSU_STATUS_SUCCESS);
  config::LoadedConfig resaved;
  ASSERT_TRUE(test::restore_valid_checkpoint(resaved_file.path(), resaved));
  resaved.apply_cpu_dispatch_threads();
  EXPECT_EQ(resaved.cpu_dispatch_threads, 0u);
  EXPECT_EQ(resaved.soc()->dispatch_threads(), expected);
}

TEST(CApiTest, InvalidTopologyLinkPreservesHandleAndEntryPointStatus) {
  // Parsing succeeds; rejection occurs while assembling the engine topology.
  for (uint32_t num_gpus : {1u, 2u}) {
    SCOPED_TRACE(::testing::Message() << "num_gpus=" << num_gpus);
    const std::string json =
        std::string(R"({"config_version":1,"num_threads":1,"vm":{"arch":"cdna3",
      "gpu":{"device":{"gpu_id":1,"unique_id":1,"num_sdma_engines":0},"num_gpus":)") +
        std::to_string(num_gpus) +
        R"(}},
      "topology":{"root":{"name":"soc","type":"soc","children":[
        {"name":"vram","type":"gpu_memory"}]},
        "links":[{"src":"missing.out","dst":"vram.in","latency":1}]}})";
    util::StringDiagnostic diagnostic;
    auto loaded =
        config::load_config_from_string(json, rocjitsu::kEmbeddedSchema, diagnostic.emitter());
    ASSERT_TRUE(loaded.succeeded()) << diagnostic.message();
    const config::LoadedConfig &loaded_config = loaded.value();
    ASSERT_EQ(loaded_config.num_gpus, num_gpus);
    ASSERT_EQ(loaded_config.extra_gpu_builds.size(), num_gpus - 1);
    test::ScopedTempFile config_file;
    ASSERT_TRUE(config_file.initialize("rocjitsu-invalid-topology-link-"));
    ASSERT_TRUE(config_file.write(json));
    for (auto mode : {RJ_VM_MODE_DEFAULT, RJ_VM_MODE_DAEMON}) {
      SCOPED_TRACE(::testing::Message() << "mode=" << mode);
      rj_vm_t sentinel;
      rj_vm_t *output = &sentinel;
      EXPECT_EQ(rj_vm_create_from_string(json.c_str(), mode, &output),
                ROCJITSU_STATUS_INVALID_ARGUMENT);
      EXPECT_EQ(output, &sentinel);
      EXPECT_EQ(rj_vm_create(config_file.path().c_str(), mode, &output),
                ROCJITSU_STATUS_INVALID_FILE);
      EXPECT_EQ(output, &sentinel);
    }
  }
}

TEST(CApiTest, CheckpointRoundTripPreservesAsyncHelperPolicy) {
  // These field IDs were shipped before helper policy existed. Keep the old
  // allocation vector readable when appending the new helper request.
  static_assert(fb::SimulationConfig::VT_THREAD_ALLOCATIONS == 20);
  std::string json = functional_quantum_checkpoint_config(0, 0);
  json.replace(json.find("cdna3"), 5, "cdna4");
  json.insert(json.find('{') + 1, R"("cpu_thread_budget":3,"thread_allocations":[
    {"num_threads":1,"cpu_dispatch_threads":1,"async_helper_threads":2}],)");
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw, &rj_vm_destroy);
  ASSERT_EQ(source->loaded.execution_threads.helpers, 0u);
  ASSERT_EQ(source->loaded.async_helper_threads, -1);
  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-helper-policy-"));
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint_file.path().c_str(), 0),
            ROCJITSU_STATUS_SUCCESS);
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  EXPECT_EQ(restored.async_helper_threads, -1);
  EXPECT_EQ(restored.execution_threads.helpers, 0u);
  EXPECT_EQ(restored.thread_allocations, source->loaded.thread_allocations);
  ASSERT_NE(restored.async_resources, nullptr);
  EXPECT_EQ(restored.async_resources->helpers(), 0u);
}

TEST(CheckpointTest, PresentEmptyAllocationTableKeepsSerialFallback) {
  config::LoadedConfig source;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(0, 0), source));
  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-empty-allocations-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *source.soc(), 0,
                                      source.engine_config,
                                      /*cpu_dispatch_threads=*/0, {})
                  .succeeded());
  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *stored = fb::GetSimulationCheckpoint(bytes.data())->config();
  ASSERT_NE(stored->thread_allocations(), nullptr);
  EXPECT_EQ(stored->thread_allocations()->size(), 0u);
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  restored.apply_cpu_dispatch_threads();
  EXPECT_EQ(restored.soc()->dispatch_threads(), 1u);
}

TEST(CApiTest, GwsWaitFailureIsReportedByStep) {
  const auto json = functional_quantum_checkpoint_config(1, 1);
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> handle(raw, &rj_vm_destroy);
  auto *cu = handle->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(wave, nullptr);
  cu->begin_workgroup(0, 0, 1);
  cu->set_gws_wait_limit(2);
  cu->gws_sema_p(*wave, 0);
  rj_status_t status = ROCJITSU_STATUS_SUCCESS;
  int active = 123;
  for (int i = 0; i < 100 && status == ROCJITSU_STATUS_SUCCESS; ++i) {
    status = rj_vm_step(handle.get(), &active);
  }
  EXPECT_EQ(status, ROCJITSU_STATUS_ERROR);
  EXPECT_NE(handle->engine->last_exit().code, 0);
  EXPECT_FALSE(cu->has_active_wfs());
}

TEST(CheckpointTest, PreservesGfx1030ShaderCyclesOnEachHaltedWave) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *se = loaded.soc()->xcd(0)->shader_engine(0);
  constexpr uint16_t kCycles = 29 | (19 << 11);
  std::array<uint32_t, 2> before{};
  for (uint32_t i = 0; i < before.size(); ++i) {
    auto *cu = se->compute_unit(i);
    auto *wf = cu->dispatch_wf(0, 0x1000, 16, 16, 64);
    ASSERT_NE(wf, nullptr);
    wf->set_shader_halt(i ? 5 : 1);
    for (uint32_t step = 0; step <= i; ++step) {
      cu->step();
    }
    ASSERT_EQ(amdgpu::read_hwreg_field(*wf, kCycles, before[i]),
              amdgpu::HwregAccessResult::Success);
    ASSERT_EQ(before[i], i + 1);
  }

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-gfx1030-cycles-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_se = restored.soc()->xcd(0)->shader_engine(0);
  for (uint32_t i = 0; i < before.size(); ++i) {
    auto *cu = restored_se->compute_unit(i);
    auto *wf = cu->wf(0);
    ASSERT_NE(wf, nullptr);
    EXPECT_TRUE(wf->debug_paused());
    EXPECT_EQ(wf->pc, 0x1000u);
    cu->step();
    uint32_t after = 0;
    ASSERT_EQ(amdgpu::read_hwreg_field(*wf, kCycles, after), amdgpu::HwregAccessResult::Success);
    EXPECT_EQ(after, before[i] + 1);
    EXPECT_EQ(wf->pc, 0x1000u);
  }
}

TEST(CheckpointTest, RestoredGfx1030WakeupUsesTheOriginalDispatchAndInTgBit) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  // Two dispatches have been launched, both with workgroup zero on this CU.
  ASSERT_TRUE(loaded.soc()->xcd(0)->command_processor()->restore_dispatch_id_sequence(0, 1, 3));
  for (uint32_t slot = 0; slot < 3; ++slot) {
    auto *wave = cu->dispatch_wf(0, 0x1000, 16, 16, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_workgroup_dispatch(slot == 2 ? 2 : 1, slot == 2 ? 1 : 2);
    EXPECT_EQ((wave->status_raw() >> 11) & 1u, slot == 2 ? 0u : 1u);
  }
  cu->wf(1)->set_sleep_cycles(17);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-gfx1030-wakeup-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  const uint32_t wake_word = 0xbf830000u, sleep_word = 0xbf8e0001u;
  std::unique_ptr<Instruction> wake(decode_valid(*decoder, &wake_word));
  std::unique_ptr<Instruction> sleep(decode_valid(*decoder, &sleep_word));
  ASSERT_TRUE(wake && sleep);
  auto *cp = restored.soc()->xcd(0)->command_processor();
  cp->set_xcd_topology(0, {cp});
  EXPECT_EQ(cp->next_dispatch_id_for_topology(0, 1), 3u);
  EXPECT_EQ(cu->wf(1)->sleep_cycles(), 17u);
  // A fresh sleep in each dispatch exercises wake grouping independently of the
  // saved timer.
  ASSERT_TRUE(cu->execute_instruction(sleep.get(), *cu->wf(1)).succeeded());
  ASSERT_TRUE(cu->execute_instruction(sleep.get(), *cu->wf(2)).succeeded());
  ASSERT_TRUE(cu->execute_instruction(wake.get(), *cu->wf(0)).succeeded());
  EXPECT_EQ(cu->wf(1)->sleep_cycles(), 0u);
  EXPECT_EQ(cu->wf(2)->sleep_cycles(), 64u);
  // An issuer with IN_TG clear cannot wake peers even when the IDs match.
  cu->wf(0)->set_status_raw(cu->wf(0)->status_raw() & ~amdgpu::Wavefront::kStatusInTgMask);
  ASSERT_TRUE(cu->execute_instruction(sleep.get(), *cu->wf(1)).succeeded());
  ASSERT_TRUE(cu->execute_instruction(wake.get(), *cu->wf(0)).succeeded());
  EXPECT_EQ(cu->wf(1)->sleep_cycles(), 64u);
}

TEST(CheckpointTest, CdnaRealtimeFrequencySurvivesPublicRestore) {
  using Vm = std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)>;
  for (const auto &[arch, period] : std::array<std::pair<const char *, uint64_t>, 4>{
           {{"cdna1", 40000}, {"cdna2", 40000}, {"cdna3", 10000}, {"cdna4", 10000}}}) {
    SCOPED_TRACE(arch);
    auto config = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(config, "cdna3", arch));
    ASSERT_TRUE(replace_exactly_once(config, "10000", "150000"));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(config.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    Vm source(raw, &rj_vm_destroy);
    constexpr uint64_t base = 0x1000;
    amdhsa::kernel_descriptor_t descriptor{};
    descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
    descriptor.compute_pgm_rsrc1 = 3;
    const uint64_t entry = base + sizeof(descriptor);
    std::vector<uint32_t> kernel(6, 0xbf8e007fu); // s_sleep 127
    const uint64_t first = entry + sizeof(uint32_t) * kernel.size();
    kernel.insert(kernel.end(),
                  {0xc0940000u, 0u, 0xbf8c0000u, 0xc0940080u, 0u, 0xbf8c0000u, 0xbf82ffffu});
    auto *soc = source->soc;
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&descriptor), sizeof(descriptor),
                              base);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(kernel.data()),
                              kernel.size() * sizeof(uint32_t), entry);
    test::AqlQueue queue(soc->memory(), soc->xcd(0)->command_processor());
    queue.dispatch(base, 64, 64);
    const auto advance = [](const Vm &vm, uint64_t pc) -> amdgpu::Wavefront * {
      auto *cu = vm->soc->xcd(0)->shader_engine(0)->compute_unit(0);
      for (unsigned step = 0; step < 100000; ++step) {
        auto *wave = cu->wf(0);
        if (wave && wave->pc == pc) {
          return wave;
        }
        if (rj_vm_step(vm.get(), nullptr) != ROCJITSU_STATUS_SUCCESS) {
          return nullptr;
        }
      }
      return nullptr;
    };
    const auto read = [](const Vm &vm, const amdgpu::Wavefront &wave, unsigned reg) {
      const auto base = wave.sgpr_alloc().base + reg;
      const auto *cu = vm->soc->xcd(0)->shader_engine(0)->compute_unit(0);
      return uint64_t(cu->read_sgpr(base)) | (uint64_t(cu->read_sgpr(base + 1)) << 32);
    };
    ASSERT_NE(advance(source, first), nullptr);
    const uint64_t ticks = source->engine->global_time();
    ASSERT_GE(ticks, period);
    auto *wave = advance(source, first + 12);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(read(source, *wave, 0), ticks / period);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-cdna-rtc-"));
    ASSERT_EQ(rj_vm_save_checkpoint(source.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
    ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &raw), ROCJITSU_STATUS_SUCCESS);
    Vm restored(raw, &rj_vm_destroy);
    auto *continued = advance(source, first + 24);
    auto *resumed = advance(restored, first + 24);
    ASSERT_NE(continued, nullptr);
    ASSERT_NE(resumed, nullptr);
    EXPECT_EQ(read(restored, *resumed, 2), read(source, *continued, 2));
    EXPECT_GE(read(restored, *resumed, 2), ticks / period);
  }
}

TEST(CheckpointTest, PublicRestoreKeepsNewAqlDispatchesDistinctFromResidentWaves) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  using Vm = std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)>;
  Vm source(raw, &rj_vm_destroy);
  constexpr uint64_t first = 0x1000, second = 0x2000;
  constexpr uint32_t loop = 0xbf82ffff; // s_branch -1
  amdhsa::kernel_descriptor_t descriptor{};
  descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
  for (uint64_t address : {first, second}) {
    source->soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&descriptor),
                                      sizeof(descriptor), address);
    source->soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&loop), sizeof(loop),
                                      address + sizeof(descriptor));
  }
  const auto wave_at_entry = [](const Vm &vm, uint64_t address) -> amdgpu::Wavefront * {
    const auto *engine = vm->soc->xcd(0)->shader_engine(0);
    for (auto *cu : engine->compute_units()) {
      for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
        if (auto *wave = cu->wf(slot); wave && wave->pc == address + sizeof(descriptor)) {
          return wave;
        }
      }
    }
    return nullptr;
  };
  const auto launch = [&](const Vm &vm, uint64_t address) {
    test::AqlQueue queue(vm->soc->memory(), vm->soc->xcd(0)->command_processor());
    queue.dispatch(address, 64);
    for (unsigned step = 0; step < 32 && !wave_at_entry(vm, address); ++step) {
      int active = 0;
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_NE(wave_at_entry(vm, address), nullptr);
  };
  ASSERT_NO_FATAL_FAILURE(launch(source, first));
  const auto original_id = wave_at_entry(source, first)->dispatch_id();
  const auto next_id =
      source->soc->xcd(0)->command_processor()->next_dispatch_id_for_topology(0, 1);
  ASSERT_NE(original_id, next_id);

  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-next-dispatch-"));
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
  raw = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &raw), ROCJITSU_STATUS_SUCCESS);
  Vm restored(raw, &rj_vm_destroy);
  ASSERT_NO_FATAL_FAILURE(launch(restored, second));
  ASSERT_NE(wave_at_entry(restored, first), nullptr);
  EXPECT_EQ(wave_at_entry(restored, first)->dispatch_id(), original_id);
  EXPECT_EQ(wave_at_entry(restored, second)->dispatch_id(), next_id);
}

TEST(CheckpointTest, RestoresDistinctDispatchIdsForLegacyWorkgroupBarriers) {
  for (const std::string_view profile :
       {"cdna1", "cdna2", "cdna3", "cdna4", "rdna1", "rdna2", "rdna3", "rdna3_5"}) {
    SCOPED_TRACE(profile);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", profile));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    for (uint32_t dispatch : {12u, 13u}) {
      auto *wave = cu->dispatch_wf(7, 0x1000, 16, 16);
      ASSERT_NE(wave, nullptr);
      wave->set_dispatch_id(dispatch);
    }
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-dispatch-barriers-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config, 1, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
    const uint32_t word = profile.starts_with("rdna3") ? 0xbfbd0000 : 0xbf8a0000; // s_barrier
    const auto decoder = Decoder::create(cu->arch());
    const auto barrier = decoder->decode_window(std::span(&word, 1));
    ASSERT_TRUE(barrier.succeeded());
    for (auto *unit : {cu, restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)}) {
      auto *first = unit->wf(0);
      ASSERT_NE(first, nullptr);
      ASSERT_NE(unit->wf(1), nullptr);
      EXPECT_EQ(first->dispatch_id(), 12u);
      EXPECT_EQ(unit->wf(1)->dispatch_id(), 13u);
      ASSERT_TRUE(unit->execute_instruction(barrier.value().get(), *first).succeeded());
      unit->run_issue_cycle(0);
      EXPECT_EQ(first->state(), amdgpu::WfState::RUNNING);
    }
  }
}

TEST(CheckpointTest, RestoresUnallocatedScratchBaseRegister) {
  for (std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4", "cdna5", "rdna1", "rdna2",
                                "rdna3", "rdna3_5", "rdna4"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    auto *wave = cu->dispatch_wf(0, 0x1000, 16, 16);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(wave->scratch_lane_size(), 0u);
    constexpr uint64_t base = 0x12345678000;
    wave->set_scratch_base(base);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-unallocated-scratch-base-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config, 1, {})
                    .succeeded());
    config::LoadedConfig copy;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), copy));
    const auto *restored = copy.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->scratch_base(), base);
    EXPECT_EQ(restored->scratch_lane_size(), 0u);
  }
}

TEST(CheckpointTest, LivePrivateScratchMustRetireBeforeSavingAqlDispatch) {
  // SCRATCH_STORE_B32 v2, v1, off; wait for stores; S_ENDPGM.
  const std::vector<uint32_t> gfx9{0xdc704000, 0x007f0102, 0xbf8c0f70, 0xbf810000};
  const std::vector<uint32_t> gfx94{0xdc706000, 0x007f0102, 0xbf8c0f70, 0xbf810000};
  const std::vector<uint32_t> gfx10{0xdc704000, 0x007d0102, 0xbbfd0000, 0xbf810000};
  const std::vector<uint32_t> gfx11{0xdc690000, 0x00fc0102, 0xbc7c0000, 0xbfb00000};
  const std::vector<uint32_t> gfx12{0xed06807c, 0x00820000, 2, 0xbfc10000, 0xbfb00000};
  struct Case {
    std::string_view arch;
    const std::vector<uint32_t> &tail;
  };
  for (const auto &[arch, tail] :
       {Case{"cdna1", gfx9}, Case{"cdna2", gfx9}, Case{"cdna3", gfx94}, Case{"cdna4", gfx94},
        Case{"rdna1", gfx10}, Case{"rdna2", gfx10}, Case{"rdna3", gfx11}, Case{"rdna3_5", gfx11},
        Case{"rdna4", gfx12}, Case{"cdna5", gfx12}}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    using Vm = std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)>;
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    Vm vm(raw, &rj_vm_destroy);
    auto *xcd = vm->soc->xcd(0);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    auto *memory = vm->soc->memory();
    constexpr uint64_t kernel = 0x1000, scratch_base = 0x1'0000'0000ULL;
    constexpr uint32_t value = 0x12345678u;
    amdhsa::kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.private_segment_fixed_size = 16;
    // S_NOP; V_MOV_B32 v2, 0; V_MOV_B32 v1, value.
    std::vector<uint32_t> code{0xbf800000u, 0x7e040280u, 0x7e0202ffu, value};
    code.insert(code.end(), tail.begin(), tail.end());
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
    memory->load_image(reinterpret_cast<const uint8_t *>(code.data()),
                       code.size() * sizeof(uint32_t), kernel + sizeof(kd));
    const std::array<uint8_t, 1024> scratch_bytes{};
    memory->load_image(scratch_bytes.data(), scratch_bytes.size(), scratch_base);
    memory->load_image(scratch_bytes.data(), scratch_bytes.size(), 0);
    memory->write32(0, 0xfeedfaceu);
    test::AqlQueue queue(memory, xcd->command_processor());
    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    packet.setup = 1;
    packet.grid_size_x = packet.workgroup_size_x = 64;
    packet.grid_size_y = packet.grid_size_z = packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.kernel_object = kernel;
    packet.private_segment_size = 16;
    queue.submit(packet);
    for (unsigned step = 0; step < 128 && !cu->has_active_wfs(); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_NE(cu->wf(0), nullptr);
    ASSERT_EQ(cu->wf(0)->scratch_base(), scratch_base);
    ASSERT_EQ(cu->wf(0)->scratch_lane_size(), 16u);
    ASSERT_EQ(memory->read32(scratch_base), 0u);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-private-scratch-"));
    ASSERT_TRUE(file.write("prior checkpoint"));
    const auto previous = read_binary_file(file.path());
    EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_ERROR);
    EXPECT_EQ(read_binary_file(file.path()), previous);
    for (unsigned step = 0; step < 256 && cu->has_active_wfs(); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_FALSE(cu->has_active_wfs());
    ASSERT_EQ(memory->read32(scratch_base), value);
    ASSERT_EQ(memory->read32(0), 0xfeedfaceu);

    ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
    raw = nullptr;
    ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &raw), ROCJITSU_STATUS_SUCCESS);
    Vm restored(raw, &rj_vm_destroy);
    EXPECT_EQ(restored->soc->memory()->read32(scratch_base), value);
    EXPECT_EQ(restored->soc->memory()->read32(0), 0xfeedfaceu);
  }
}

TEST(CheckpointTest, RefusesPendingAqlCompletionUntilTheWaveRetires) {
  constexpr uint64_t kernel = 0x1000;
  constexpr uint64_t signal = 0x2000;
  constexpr uint64_t signal_value = signal + 8;
  for (const std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4", "cdna5", "rdna1", "rdna2",
                                      "rdna3", "rdna3_5", "rdna4"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    auto *memory = vm->soc->memory();
    auto *owner = vm->soc->xcd(0);
    auto *cu = owner->shader_engine(0)->compute_unit(0);
    test::AqlQueue queue(memory, owner->command_processor());
    amdhsa::kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    const bool gfx11_or_gfx12 = arch.starts_with("rdna3") || arch == "rdna4" || arch == "cdna5";
    const uint32_t code[] = {0xbf800000u, 0xbf800000u, gfx11_or_gfx12 ? 0xbfb00000u : 0xbf810000u};
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
    memory->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), kernel + sizeof(kd));
    memory->write64(signal_value, 1);

    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-aql-owner-"));
    const auto save = [&] { return rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0); };
    ASSERT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
    const auto previous = read_binary_file(file.path());

    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    packet.setup = 1;
    packet.grid_size_x = packet.workgroup_size_x = 64;
    packet.grid_size_y = packet.grid_size_z = packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.kernel_object = kernel;
    packet.completion_signal.handle = signal;
    queue.submit(packet);
    for (unsigned step = 0; step < 128 && !cu->has_active_wfs(); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_TRUE(cu->has_active_wfs());
    ASSERT_EQ(memory->read64(signal_value), 1u);
    EXPECT_EQ(save(), ROCJITSU_STATUS_ERROR);
    EXPECT_EQ(read_binary_file(file.path()), previous);
    for (unsigned step = 0;
         step < 512 && (cu->has_active_wfs() || memory->read64(signal_value) != 0); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_FALSE(cu->has_active_wfs());
    ASSERT_EQ(memory->read64(signal_value), 0u);
    EXPECT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
  }
}

TEST(CheckpointTest, RestoresCuOwnedLdsWindowsForDecodedReads) {
  for (const std::string_view arch : {"cdna1", "cdna3"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    const std::array<uint32_t, 2> values{0x1234abcd, 0xcafe8042};
    std::array<uint32_t, 2> bases{};
    for (unsigned i = 0; i < values.size(); ++i) {
      bases[i] = cu->allocate_lds(256);
      auto *wave = cu->dispatch_wf(i, 0x1000, 16, 8);
      ASSERT_NE(wave, nullptr);
      wave->set_lds_base(bases[i]);
      wave->set_lds_size(256);
      wave->set_m0(0x20040);
      wave->set_exec(1);
      wave->lds().write32(bases[i] + 64, values[i]);
      cu->write_vgpr(wave->vgpr_alloc().base, 0, 64);
    }
    ASSERT_GT(bases[1], bases[0]);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-cu-lds-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config, 1, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
    auto *other = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    const auto decoder = Decoder::create(other->arch());
    for (unsigned i = 0; i < values.size(); ++i) {
      auto *wave = other->wf(i);
      ASSERT_NE(wave, nullptr);
      EXPECT_EQ(wave->lds_base(), bases[i]);
      EXPECT_EQ(wave->lds_size(), 256u);
      auto ds = decoder->decode_window(
          std::array<uint32_t, 2>{0xd86c0000, 0x04000000}); // ds_read_b32 v4, v0
      ASSERT_TRUE(ds.succeeded());
      ASSERT_TRUE(other->execute_instruction(ds.value().get(), *wave).succeeded());
      amdgpu::LocalMemPipeline pipeline;
      ASSERT_EQ(pipeline.issue(ds.value().release(), *wave), amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(other->read_vgpr(wave->vgpr_alloc().base + 4, 0), values[i]);
      if (arch == "cdna1") {
        const uint32_t word = 0x7e0202fe; // v_mov_b32 v1, src_lds_direct
        auto mov = decoder->decode_window(std::span(&word, 1));
        ASSERT_TRUE(mov.succeeded());
        ASSERT_TRUE(other->execute_instruction(mov.value().get(), *wave).succeeded());
        EXPECT_EQ(other->read_vgpr(wave->vgpr_alloc().base + 1, 0), values[i]);
      }
    }
  }
}

TEST(CheckpointTest, RestoresAnExhaustedLegacyLdsCursorUntilTheWavesRetire) {
  for (const auto &[arch, kib] : {std::pair{"cdna4", 64u}, std::pair{"cdna5", 63u}}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 2, kib);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    const uint32_t capacity = kib * 1024, window_size = capacity / 2;
    const uint32_t granule = amdgpu::lds_allocation_granule(cu->arch());
    ASSERT_EQ(cu->allocate_lds(capacity / granule * granule), 0u);
    for (uint32_t slot = 0; slot < 2; ++slot) {
      auto *wave = cu->dispatch_wf(slot, 0x1000, 16, 4);
      ASSERT_NE(wave, nullptr);
      wave->set_lds_base(slot * window_size);
      wave->set_lds_size(window_size);
      wave->lds().write32(wave->lds_base() + 64, 0xcafe1000 + slot);
    }
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-exhausted-cursor-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config, 1, {})
                    .succeeded());
    auto bytes = read_binary_file(file.path());
    const auto *units = fb::GetSimulationCheckpoint(bytes.data())->compute_units();
    ASSERT_NE(units, nullptr);
    auto *unit = reinterpret_cast<flatbuffers::Table *>(units->GetMutableObject(0));
    auto write_cursor = [&](uint32_t cursor) {
      ASSERT_TRUE(unit->SetField<uint32_t>(fb::ComputeUnitState::VT_LDS_CURSOR, cursor));
      ASSERT_TRUE(
          file.write(std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size())));
    };
    for (uint32_t malformed : {capacity + 256, capacity - 1}) {
      ASSERT_NO_FATAL_FAILURE(write_cursor(malformed));
      EXPECT_TRUE(config::restore_checkpoint(file.path(), {}).failed());
    }
    // A 256-byte placement writer can fit two equal windows exactly into this CU.
    ASSERT_NO_FATAL_FAILURE(write_cursor(capacity));
    for (unsigned round = 0; round < 2; ++round) {
      SCOPED_TRACE(round);
      config::LoadedConfig restored;
      ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
      auto *out = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
      EXPECT_EQ(out->reserved_lds_bytes(), capacity);
      EXPECT_TRUE(out->can_accept_workgroup(1, 0));
      EXPECT_FALSE(out->can_accept_workgroup(1, 256));
      for (uint32_t slot = 0; slot < 2; ++slot) {
        auto *wave = out->wf(slot);
        ASSERT_NE(wave, nullptr);
        EXPECT_EQ(wave->lds_base(), slot * window_size);
        EXPECT_EQ(wave->lds_size(), window_size);
        EXPECT_EQ(wave->lds().read32(wave->lds_base() + 64), 0xcafe1000 + slot);
      }
      if (round == 0) {
        ASSERT_TRUE(
            config::save_checkpoint(file.path(), *restored.soc(), 0, restored.engine_config, 1, {})
                .succeeded());
      } else {
        out->wf(0)->halt();
        out->wf(1)->halt();
        EXPECT_TRUE(out->can_accept_workgroup(1, 256));
        EXPECT_EQ(out->allocate_lds(256), 0u);
      }
    }
  }
}

TEST(CheckpointTest, PreservesLdsBackingPastTheLastNativeAllocation) {
  struct Case {
    const char *arch;
    uint32_t capacity_kib;
    uint32_t group_size;
    uint32_t endpgm;
  };
  for (const auto &[arch, capacity_kib, group_size, endpgm] :
       {Case{"cdna4", 64, 64000, 0xbf810000}, Case{"cdna5", 63, 63488, 0xbfb00000}}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 2, capacity_kib);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    auto *soc = vm->soc;
    auto *xcd = soc->xcd(0);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    amdhsa::kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.group_segment_fixed_size = group_size;
    constexpr uint64_t kernel = 0x1000;
    const uint32_t code[] = {0xbf800000, 0xbf800000, endpgm};
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                              kernel + sizeof(kd));
    test::AqlQueue queue(soc->memory(), xcd->command_processor());
    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    packet.setup = 1;
    packet.workgroup_size_x = packet.grid_size_x = 32;
    packet.workgroup_size_y = packet.grid_size_y = 1;
    packet.workgroup_size_z = packet.grid_size_z = 1;
    packet.kernel_object = kernel;
    packet.group_segment_size = group_size;
    queue.submit(packet);
    int active = 0;
    for (unsigned step = 0; !cu->has_active_wfs() && step < 100; ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_TRUE(cu->has_active_wfs());
    ASSERT_EQ(cu->reserved_lds_bytes(), group_size);
    for (unsigned step = 0; cu->has_active_wfs() && step < 100; ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_FALSE(cu->has_active_wfs());
    ASSERT_EQ(cu->reserved_lds_bytes(), 0u);
    const uint32_t capacity = capacity_kib * 1024u;
    ASSERT_EQ(cu->lds().materialized_size_bytes(), capacity);
    cu->lds().write32(capacity - 4, 0xcafebabe);
    cu->lds().write32(group_size - 4, 0x1234abcd);
    for (const bool resident : {false, true}) {
      SCOPED_TRACE(resident);
      if (resident) {
        ASSERT_EQ(cu->allocate_lds(group_size), 0u);
        auto *wave = cu->dispatch_wf(0, kernel, 16, 4);
        ASSERT_NE(wave, nullptr);
        wave->set_lds_size(group_size);
      }
      test::ScopedTempFile file;
      ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-lds-backing-"));
      ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
      rj_vm_t *loaded = nullptr;
      ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &loaded), ROCJITSU_STATUS_SUCCESS);
      std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(loaded, &rj_vm_destroy);
      auto *other = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
      EXPECT_EQ(other->reserved_lds_bytes(), resident ? group_size : 0u);
      EXPECT_EQ(other->lds().read32(capacity - 4), 0xcafebabeu);
      EXPECT_EQ(other->lds().read32(group_size - 4), 0x1234abcdu);
      if (resident) {
        ASSERT_NE(other->wf(0), nullptr);
        EXPECT_EQ(other->wf(0)->lds_size(), group_size);
      }
    }
  }
}

TEST(CheckpointTest, RestoresScalarFloatingPointExceptionsReadByTheShader) {
  for (const std::string_view profile : {"rdna3_5", "rdna4"}) {
    SCOPED_TRACE(profile);
    auto json = functional_quantum_checkpoint_config(1, 1);
    json.insert(json.find('{') + 1, R"("arithmetic":{"semantics":"bit_exact_best_effort"},)");
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", profile));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    auto *wave = cu->dispatch_wf(0, 0x1000, 16, 4, 32);
    ASSERT_NE(wave, nullptr);
    auto decoder = Decoder::create(cu->arch());
    const auto execute = [&](uint32_t word) {
      auto inst = decoder->decode_window(std::array<uint32_t, 1>{word});
      ASSERT_TRUE(inst.succeeded());
      ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wave).succeeded());
    };
    const bool gfx12 = profile == "rdna4";
    wave->set_mode_raw(0xf0);
    if (gfx12) {
      wave->set_gfx12_excp_flag_user_extra_raw(1u << 30);
      wave->set_trapsts(1u << 8); // EXCP_FLAG_PRIV.MEM_VIOL
      wave->set_gfx12_trap_ctrl_raw(1u << 4);
    }
    // Seed sticky status independently of the arithmetic instruction set.
    wave->set_trapsts(wave->trapsts() | 1U);
    const auto check_register = [&](unsigned id, uint32_t expected) {
      cu->write_sgpr(wave->sgpr_alloc().base + 3, ~0u);
      ASSERT_NO_FATAL_FAILURE(execute(0xb883f800u | id)); // s_getreg_b32 s3,hwreg(id,0,32)
      EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 3), expected) << id;
    };
    const auto check_flags = [&] {
      ASSERT_NO_FATAL_FAILURE(check_register(gfx12 ? 18 : 3, gfx12 ? 0x40000001u : 1u));
      if (gfx12) {
        ASSERT_NO_FATAL_FAILURE(check_register(17, 1u << 4));
        ASSERT_NO_FATAL_FAILURE(check_register(19, 1u << 4));
      }
    };
    ASSERT_NO_FATAL_FAILURE(check_flags());
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-scalar-exceptions-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config,
                                        source.cpu_dispatch_threads, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
    cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    ASSERT_NO_FATAL_FAILURE(check_flags());
  }
}

TEST(CheckpointTest, AlignsNewGfx10ReservationsAfterRestoringAnOlderLdsCursor) {
  for (const std::string_view profile : {"rdna1", "rdna2"}) {
    SCOPED_TRACE(profile);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", profile));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    auto *wave = cu->dispatch_wf(0, 0x1000, 16, 4);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(cu->allocate_lds(256), 0u);
    wave->set_lds_base(0);
    wave->set_lds_size(256);
    wave->lds().write32(252, 0x1234abcd);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-gfx10-lds-cursor-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config,
                                        source.cpu_dispatch_threads, {})
                    .succeeded());

    // Older GFX10 writers advanced the allocator by 256 bytes for this live window.
    auto bytes = read_binary_file(file.path());
    const auto *units = fb::GetSimulationCheckpoint(bytes.data())->compute_units();
    ASSERT_NE(units, nullptr);
    ASSERT_GT(units->size(), 0u);
    auto *unit = reinterpret_cast<flatbuffers::Table *>(units->GetMutableObject(0));
    auto *resources =
        unit->GetPointer<flatbuffers::Table *>(fb::ComputeUnitState::VT_GFX10_RESOURCES);
    ASSERT_NE(resources, nullptr);
    ASSERT_TRUE(resources->SetField<uint32_t>(fb::Gfx10CuResources::VT_NEXT_LDS_ALLOC, 256));
    ASSERT_TRUE(
        file.write(std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size())));

    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
    auto *out = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    auto *resident = out->wf(0);
    ASSERT_NE(resident, nullptr);
    EXPECT_EQ(resident->lds_base(), 0u);
    EXPECT_EQ(resident->lds_size(), 256u);
    EXPECT_EQ(resident->lds().read32(252), 0x1234abcdu);
    const auto fresh_base = cu->allocate_lds(256);
    ASSERT_EQ(fresh_base, profile == "rdna1" ? 512u : 1024u);
    EXPECT_EQ(out->reserved_lds_bytes(), fresh_base);
    auto *next = out->dispatch_wf(1, 0x2000, 16, 4);
    ASSERT_NE(next, nullptr);
    next->set_lds_base(out->allocate_lds(256));
    next->set_lds_size(fresh_base);
    EXPECT_EQ(next->lds_base(), fresh_base);
    const auto decoder = Decoder::create(out->arch());
    auto read = decoder->decode_window(
        rdna2::build_sopk(rdna2::kSGetregB32, {.simm16 = 0xf806, .sdst = 3}));
    ASSERT_TRUE(read.succeeded());
    ASSERT_TRUE(out->execute_instruction(read.value().get(), *next).succeeded());
    EXPECT_EQ(out->read_sgpr(next->sgpr_alloc().base + 3), profile == "rdna1" ? 0x2002u : 0x4004u);
  }
}

TEST(CheckpointTest, Gfx10RestoresLaneReadAllocationAndOwnedLds) {
  struct Case {
    const char *profile;
    bool from_aql;
    bool reject;
  };
  for (const auto &[profile, from_aql, reject] :
       {Case{"rdna1", false, false}, Case{"rdna2", false, false}, Case{"rdna2", true, false},
        Case{"rdna1", true, true}}) {
    SCOPED_TRACE(testing::Message() << profile << " from_aql=" << from_aql);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", profile));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    auto *soc = vm->soc;
    auto *xcd = soc->xcd(0);
    amdhsa::kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.group_segment_fixed_size = 256;
    constexpr uint64_t address = 0x1000;
    constexpr uint32_t code[] = {0xbf8e0007, 0xbf810000}; // S_SLEEP; S_ENDPGM.
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), address);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                              address + sizeof(kd));
    test::AqlQueue queue(soc->memory(), xcd->command_processor());
    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    packet.setup = 1;
    packet.workgroup_size_x = packet.grid_size_x = 64;
    packet.workgroup_size_y = packet.grid_size_y = 1;
    packet.workgroup_size_z = packet.grid_size_z = 1;
    packet.kernel_object = address;
    packet.group_segment_size = kd.group_segment_fixed_size;
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    if (from_aql) {
      queue.submit(packet);
      int active = 0;
      for (unsigned step = 0; step < 100 && !cu->has_active_wfs(); ++step) {
        ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
      }
    } else {
      auto *standalone = cu->dispatch_wf(0, 0x1000, 16, 4, 64);
      ASSERT_NE(standalone, nullptr);
      standalone->set_lds_base(cu->allocate_lds(256));
      standalone->set_lds_size(256);
    }
    auto *wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(wave->num_vgprs(), 4u);
    ASSERT_GE(wave->lds_size(), 256u);
    constexpr uint32_t fallback = 0x12345678u, direct = 0x1234abcdu;
    const auto decoder = Decoder::create(cu->arch());
    ASSERT_NE(decoder, nullptr);
    auto vgpr = decoder->decode_window(std::array<uint32_t, 2>{0xd7600004, 0x02010b28}); // s4,v40,5
    auto lds =
        decoder->decode_window(std::array<uint32_t, 2>{0xd7600006, 0x020100fe}); // s6,LDS_DIRECT,0
    ASSERT_TRUE(vgpr.succeeded() && lds.succeeded());
    auto check_operands = [&] {
      cu->write_sgpr(wave->sgpr_alloc().base + 4, 0);
      cu->write_sgpr(wave->sgpr_alloc().base + 6, 0);
      ASSERT_TRUE(cu->execute_instruction(vgpr.value().get(), *wave).succeeded());
      ASSERT_TRUE(cu->execute_instruction(lds.value().get(), *wave).succeeded());
      EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 4), fallback);
      EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 6), direct);
    };
    cu->write_vgpr(wave->vgpr_alloc().base, 5, fallback);
    cu->write_vgpr(wave->vgpr_alloc().base + 40, 5, 0xbeef);
    wave->lds().write32(wave->lds_base() + 0x40, direct);
    wave->set_m0(0x20040);
    ASSERT_NO_FATAL_FAILURE(check_operands());
    const auto saved_lds_size = wave->lds_size();
    const auto saved_lds_base = wave->lds_base();
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("gfx10-lane-operands-"));
    const auto saved = rj_vm_save_checkpoint(vm.get(), checkpoint.path().c_str(), 0);
    if (reject) {
      EXPECT_NE(saved, ROCJITSU_STATUS_SUCCESS);
      continue;
    }
    ASSERT_EQ(saved, ROCJITSU_STATUS_SUCCESS);
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
    cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->num_vgprs(), 4u);
    EXPECT_EQ(wave->lds_base(), saved_lds_base);
    EXPECT_EQ(wave->lds_size(), saved_lds_size);
    EXPECT_EQ(wave->lds().read32(wave->lds_base() + 0x40), direct);
    ASSERT_NO_FATAL_FAILURE(check_operands());
  }
}

TEST(CheckpointTest, PreservesRequestedVgprsAcrossWaveArchitectures) {
  for (const std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4", "cdna5", "rdna1", "rdna2",
                                      "rdna3", "rdna3_5", "rdna4"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    for (const uint32_t requested : {4u, cu->config().vgprs_per_wf}) {
      SCOPED_TRACE(requested);
      auto *wave = cu->dispatch_wf(0, 0x1000, 16, requested);
      ASSERT_NE(wave, nullptr);
      test::ScopedTempFile file;
      ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-logical-vgprs-"));
      ASSERT_TRUE(
          config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config, 1, {})
              .succeeded());
      config::LoadedConfig restored;
      ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
      auto *other = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
      ASSERT_NE(other, nullptr);
      EXPECT_EQ(other->num_vgprs(), requested);
      wave->halt();
    }
  }
}

TEST(CheckpointTest, PreservesRdna4ImageStoreVgprZeroSubstitution) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna4"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  using Vm = std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)>;
  Vm original(raw, &rj_vm_destroy);
  auto cu = [](const Vm &vm) { return vm->soc->xcd(0)->shader_engine(0)->compute_unit(0); };
  constexpr uint64_t kernel = 0x1000, texel = 0x10000;
  const auto store = rdna4::build_vimage(
      rdna4::kImageStoreVimage, {.dim = 1, .dmask = 7, .vdata = 31, .vaddr0 = 4, .vaddr1 = 5});
  auto *memory = original->soc->memory();
  memory->load_image(reinterpret_cast<const uint8_t *>(store.data()), sizeof(store), kernel);
  const std::array<uint32_t, 2> finish{0xbfc10000, 0xbfb00000}; // s_wait_storecnt 0; s_endpgm
  memory->load_image(reinterpret_cast<const uint8_t *>(finish.data()), sizeof(finish),
                     kernel + sizeof(store));
  auto *wave = cu(original)->dispatch_wf(0, kernel, 16, 32, 32);
  ASSERT_NE(wave, nullptr);
  const std::array<uint32_t, 8> descriptor{uint32_t(texel >> 8),
                                           (61u << 17) | (2u << 30),
                                           1u << 14,
                                           (9u << 28) | (4 | (5 << 3) | (6 << 6) | (7 << 9)),
                                           63,
                                           0,
                                           0,
                                           0};
  for (unsigned i = 0; i < descriptor.size(); ++i) {
    cu(original)->write_sgpr(wave->sgpr_alloc().base + i, descriptor[i]);
  }
  wave->set_exec(1);
  const auto base = wave->vgpr_alloc().base;
  cu(original)->write_vgpr(base + 4, 0, 0);
  cu(original)->write_vgpr(base + 5, 0, 0);
  cu(original)->write_vgpr(base + 31, 0, 0x11112222);
  cu(original)->write_vgpr(base, 0, 0x33334444);
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna4-image-store-vgprs-"));
  ASSERT_EQ(rj_vm_save_checkpoint(original.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
  rj_vm_t *loaded = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &loaded), ROCJITSU_STATUS_SUCCESS);
  Vm restored(loaded, &rj_vm_destroy);
  for (const auto *machine : {&original, &restored}) {
    auto *unit = cu(*machine);
    auto *resident = unit->wf(0);
    ASSERT_NE(resident, nullptr);
    EXPECT_EQ(resident->num_vgprs(), 32u);
    for (unsigned i = 0; i < 64 && !resident->is_halted(); ++i) {
      ASSERT_EQ(rj_vm_step(machine->get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_TRUE(resident->is_halted());
    unit->l1_vector().flush_all();
    unit->l2()->flush_all();
    const auto *output = (*machine)->soc->memory();
    EXPECT_EQ(output->read32(texel), 0x11112222u);
    EXPECT_EQ(output->read32(texel + 4), 0x33334444u);
    EXPECT_EQ(output->read32(texel + 8), 0x33334444u);
  }
}

TEST(CheckpointTest, PreservesReturningDsAtomicBehaviorAtTheVgprBoundary) {
  for (const std::string_view arch : {"cdna3", "cdna5", "rdna4"}) {
    SCOPED_TRACE(arch);
    for (const uint32_t destination : {1u, 32u}) {
      SCOPED_TRACE(destination);
      auto json = functional_quantum_checkpoint_config(1, 1);
      ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
      rj_vm_t *raw = nullptr;
      ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
                ROCJITSU_STATUS_SUCCESS);
      using Vm = std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)>;
      Vm original(raw, &rj_vm_destroy);
      const auto cu = [](const Vm &vm) {
        return vm->soc->xcd(0)->shader_engine(0)->compute_unit(0);
      };
      // Keep the wave resident after DS_ADD_RTN_U32 so its returned register can be read at
      // completion.
      std::array<uint32_t, 16> code;
      code.fill(0xbf800000); // s_nop 0
      code[0] = arch == "cdna3" ? 0xd8400000u : 0xd8800000u;
      code[1] = destination << 24 | 0x302u;
      code.back() = arch == "cdna3" ? 0xbf810000u : 0xbfb00000u;
      original->soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code.data()),
                                          sizeof(code), 0x1000);
      auto *wave = cu(original)->dispatch_wf(0, 0x1000, 16, 4, arch == "cdna3" ? 64 : 32);
      ASSERT_NE(wave, nullptr);
      wave->set_exec(1);
      wave->set_m0(UINT32_MAX);
      wave->set_lds_base(cu(original)->allocate_lds(256));
      wave->set_lds_size(256);
      wave->lds().write32(8, 41);
      cu(original)->write_vgpr(wave->vgpr_alloc().base + 2, 0, 8);
      cu(original)->write_vgpr(wave->vgpr_alloc().base + 3, 0, 1);
      cu(original)->write_vgpr(wave->vgpr_alloc().base + destination, 0, 0xfeed);
      test::ScopedTempFile file;
      ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-ds-atomic-boundary-"));
      ASSERT_EQ(rj_vm_save_checkpoint(original.get(), file.path().c_str(), 0),
                ROCJITSU_STATUS_SUCCESS);
      rj_vm_t *other = nullptr;
      ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &other), ROCJITSU_STATUS_SUCCESS);
      Vm restored(other, &rj_vm_destroy);
      std::array<uint32_t, 2> results{};
      unsigned machine_index = 0;
      for (const auto *machine : {&original, &restored}) {
        auto *resident = cu(*machine)->wf(0);
        ASSERT_NE(resident, nullptr);
        EXPECT_EQ(resident->num_vgprs(), 4u);
        const uint32_t physical_result = resident->vgpr_alloc().base + destination;
        for (unsigned i = 0;
             i < 32 && (resident->pc == 0x1000 || !resident->wait_counters().empty()); ++i) {
          ASSERT_EQ(rj_vm_step(machine->get(), nullptr), ROCJITSU_STATUS_SUCCESS);
        }
        ASSERT_FALSE(resident->is_halted());
        ASSERT_NE(resident->pc, 0x1000u);
        ASSERT_TRUE(resident->wait_counters().empty());
        results[machine_index++] = cu(*machine)->read_vgpr(physical_result, 0);
        for (unsigned i = 0; i < 32 && !resident->is_halted(); ++i) {
          ASSERT_EQ(rj_vm_step(machine->get(), nullptr), ROCJITSU_STATUS_SUCCESS);
        }
        ASSERT_TRUE(resident->is_halted());
      }
      EXPECT_EQ(results[0], results[1]);
      if (destination == 1) {
        EXPECT_EQ(results[0], 41u);
      }
      const uint32_t original_word = cu(original)->lds().read32(8);
      EXPECT_EQ(cu(restored)->lds().read32(8), original_word);
      if (destination == 1 || arch == "rdna4") {
        EXPECT_EQ(original_word, destination == 1 ? 42u : 41u);
      }
    }
  }
}

TEST(CheckpointTest, RestoresLogicalVgprBoundsUsedByDecodedInstructions) {
  for (const char *profile : {"cdna1", "cdna2", "rdna3", "rdna3_5"}) {
    SCOPED_TRACE(profile);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", profile));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    const bool cdna =
        cu->arch() == rocjitsu::IsaFamily::Cdna1 || cu->arch() == rocjitsu::IsaFamily::Cdna2;
    auto *wave = cu->dispatch_wf(0, 0x1000, 8, 16, cdna ? 64 : 32);
    ASSERT_NE(wave, nullptr);
    if (cu->arch() == rocjitsu::IsaFamily::Cdna2) {
      wave->set_accum_vgpr_base(8);
    }
    auto decoder = Decoder::create(cu->arch());
    ASSERT_NE(decoder, nullptr);
    auto check_range = [&] {
      EXPECT_EQ(wave->num_vgprs(), 16u);
      const auto base = wave->vgpr_alloc().base;
      wave->set_exec(1);
      cu->write_vgpr(base + 40, 0, 0xbeef);
      if (cdna) {
        if (cu->arch() == rocjitsu::IsaFamily::Cdna2) {
          EXPECT_EQ(wave->accum_vgpr_base(), 8u);
        }
        cu->write_vgpr(base, 0, 0x12345678);
        auto read = decoder->decode_window(std::array<uint32_t, 1>{0x7e020328}); // v_mov_b32 v1,v40
        auto write =
            decoder->decode_window(std::array<uint32_t, 1>{0x7e500300}); // v_mov_b32 v40,v0
        ASSERT_TRUE(read.succeeded() && write.succeeded());
        ASSERT_TRUE(cu->execute_instruction(read.value().get(), *wave).succeeded());
        EXPECT_EQ(cu->read_vgpr(base + 1, 0), 0x12345678u);
        ASSERT_TRUE(cu->execute_instruction(write.value().get(), *wave).succeeded());
      } else {
        // Hold LDS contents constant to isolate the destination ownership check.
        wave->set_lds_size(256);
        wave->lds().write32(wave->lds_base(), 0x12345678);
        cu->write_vgpr(base, 0, 0);
        auto load = decoder->decode_window(
            std::array<uint32_t, 2>{0xd8d80000u, 0x28000000u}); // ds_load_b32 v40,v0
        ASSERT_TRUE(load.succeeded());
        ASSERT_TRUE(cu->execute_instruction(load.value().get(), *wave).succeeded());
        amdgpu::LocalMemPipeline pipeline;
        ASSERT_EQ(pipeline.issue(load.value().release(), *wave), amdgpu::VmAccessOutcome::Complete);
      }
      EXPECT_EQ(cu->read_vgpr(base + 40, 0), 0xbeefu);
    };
    ASSERT_NO_FATAL_FAILURE(check_range());
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("checkpoint-vgpr-bounds-"));
    ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *source.soc(), 0, source.engine_config,
                                        source.cpu_dispatch_threads, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
    cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    ASSERT_NO_FATAL_FAILURE(check_range());
  }
}

TEST(CheckpointTest, RoundTripsCdna3SgprTailAliasesAndRoundedStorage) {
  config::LoadedConfig source;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(1, 1), source));
  auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0x1000, 8, 16);
  ASSERT_NE(wave, nullptr);
  wave->debug_write_sgpr(8, 0x13579bdf); // Above the request, inside the 16-dword allocation.
  wave->set_vcc_raw(0x0123456789abcdefull);
  wave->set_scratch_base(0x1111222233334444ull);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-sgpr-tail-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *source.soc(), 0, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_wave = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
  ASSERT_NE(restored_wave, nullptr);
  EXPECT_EQ(restored_wave->num_sgprs(), 8u);
  EXPECT_EQ(restored_wave->debug_read_sgpr(8), 0x13579bdfu);
  EXPECT_EQ(restored_wave->debug_read_sgpr(14), 0x89abcdefu);
  EXPECT_EQ(restored_wave->vcc(), 0x0123456789abcdefull);
  EXPECT_EQ(restored_wave->debug_read_sgpr(10), 0x33334444u);
  EXPECT_EQ(restored_wave->scratch_base(), 0x1111222233334444ull);
}

TEST(CheckpointTest, RoundTripsCdna3LdsWindowDataAndReservation) {
  config::LoadedConfig source;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(1, 1), source));
  auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0x1000, 8, 16);
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(cu->allocate_lds(512), 0u);
  const uint32_t base = cu->allocate_lds(512);
  ASSERT_EQ(base, 512u);
  wave->set_lds_base(base);
  wave->set_lds_size(512);
  wave->set_m0(UINT32_MAX);
  wave->set_exec(1);
  cu->lds().write32(base + 4, 0x01234567);
  // Space allocated beyond the live window must remain reserved after restore.
  ASSERT_EQ(cu->allocate_lds(512), 1024u);
  cu->lds().write32(base + 512, 0x55555555);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-cdna3-lds-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *source.soc(), 0, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *out = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *w = out->wf(0);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(w->lds_base(), base);
  EXPECT_EQ(w->lds_size(), 512u);
  EXPECT_EQ(w->lds().read32(base + 4), 0x01234567u);
  EXPECT_EQ(out->allocate_lds(512), 1536u);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  // ds_write_b32 v0,v1, with lane 0 active.
  const std::array<uint32_t, 2> encoding{0xd81a0000u, 0x00000100u};
  auto store = [&](uint32_t offset) {
    out->write_vgpr(w->vgpr_alloc().base, 0, offset);
    out->write_vgpr(w->vgpr_alloc().base + 1, 0, 0x89abcdefu);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, encoding.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(std::string_view(inst->mnemonic()), "ds_write_b32");
    ASSERT_TRUE(out->execute_instruction(inst.get(), *w).succeeded());
    amdgpu::LocalMemPipeline pipeline;
    ASSERT_EQ(pipeline.issue(inst.release(), *w), amdgpu::VmAccessOutcome::Complete);
  };
  store(508);
  EXPECT_EQ(w->lds().read32(base + 508), 0x89abcdefu);
  store(512);
  EXPECT_EQ(w->lds().read32(base + 512), 0x55555555u);
}

TEST(CheckpointTest, RejectsActiveLegacyCdna3WaveWithUnknownLdsWindow) {
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(write_legacy_quantum_checkpoint(checkpoint, 1, 1, false, true));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(config::restore_checkpoint(checkpoint.path(), diagnostic.emitter()).failed());
  EXPECT_THAT(diagnostic.message(), ::testing::HasSubstr("without saved LDS state"));
}

TEST(CheckpointTest, RoundTripsGwsWaitLimits) {
  config::LoadedConfig source;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(1, 1), source));
  auto *se = source.soc()->xcd(0)->shader_engine(0);
  se->compute_unit(0)->set_gws_wait_limit(0);
  se->compute_unit(1)->set_gws_wait_limit(17);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-gws-limit-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *source.soc(), 0, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_se = restored.soc()->xcd(0)->shader_engine(0);
  EXPECT_EQ(restored_se->compute_unit(0)->config().gws_wait_limit, 0u);
  EXPECT_EQ(restored_se->compute_unit(1)->config().gws_wait_limit, 17u);
}

TEST(CheckpointTest, RoundTripsExplicitUnboundedFunctionalQuantum) {
  const std::string json = functional_quantum_checkpoint_config(0, 0);
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *source_se = source.soc()->xcd(0)->shader_engine(0);
  ASSERT_EQ(source_se->compute_unit(0)->config().functional_quantum, 0u);

  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-zero-quantum-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *source.soc(), 0,
                                      source.engine_config, source.cpu_dispatch_threads, {})
                  .succeeded());

  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *checkpoint = fb::GetSimulationCheckpoint(bytes.data());
  ASSERT_NE(checkpoint, nullptr);
  const auto *serialized_config =
      checkpoint->config()->vm()->gpu()->xcd()->shader_engine()->compute_unit();
  ASSERT_NE(serialized_config, nullptr);
  EXPECT_TRUE(
      flatbuffers::IsFieldPresent(serialized_config, fb::ComputeUnitConfig::VT_FUNCTIONAL_QUANTUM));
  EXPECT_EQ(serialized_config->functional_quantum(), 0u);
  ASSERT_NE(checkpoint->compute_units(), nullptr);
  ASSERT_EQ(checkpoint->compute_units()->size(), 2u);
  const auto *first_state = checkpoint->compute_units()->Get(0);
  ASSERT_NE(first_state, nullptr);
  EXPECT_TRUE(first_state->functional_quantum_present());
  EXPECT_EQ(first_state->functional_quantum(), 0u);

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  auto *restored_se = restored.soc()->xcd(0)->shader_engine(0);
  EXPECT_EQ(restored_se->compute_unit(0)->config().functional_quantum, 0u);
  EXPECT_EQ(restored_se->compute_unit(1)->config().functional_quantum, 0u);
}

TEST(CheckpointTest, RoundTripsHeterogeneousFunctionalQuantum) {
  const std::string json = functional_quantum_checkpoint_config(7, 37);
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *source_se = source.soc()->xcd(0)->shader_engine(0);
  ASSERT_EQ(source_se->compute_unit(0)->config().functional_quantum, 7u);
  ASSERT_EQ(source_se->compute_unit(1)->config().functional_quantum, 37u);

  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-heterogeneous-quantum-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *source.soc(), 0,
                                      source.engine_config, source.cpu_dispatch_threads, {})
                  .succeeded());

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
  auto *restored_se = restored.soc()->xcd(0)->shader_engine(0);
  EXPECT_EQ(restored_se->compute_unit(0)->config().functional_quantum, 7u);
  EXPECT_EQ(restored_se->compute_unit(1)->config().functional_quantum, 37u);
}

TEST(CheckpointTest, RoundTripsWaitCheckingModes) {
  using amdgpu::MemoryWaitDiagnostics;
  for (const auto mode :
       {config::WaitChecking::Off, config::WaitChecking::On, config::WaitChecking::All}) {
    SCOPED_TRACE(static_cast<int>(mode));
    util::StringDiagnostic config_diagnostic;
    auto source_json = config::read_config_file(test::config_path("gfx1250_mi455x.json"),
                                                config_diagnostic.emitter());
    ASSERT_TRUE(source_json.succeeded()) << config_diagnostic.message();
    auto json = config::json_with_launch_overrides(source_json.value(), {.wait_checking = mode});
    ASSERT_TRUE(json.succeeded());
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json.value(), source));
    auto *source_cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    ASSERT_NE(source_cu->dispatch_wf(0, 0, 32, 32), nullptr);
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("rocjitsu-wait-mode-checkpoint-"));
    ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *source.soc(), 0, source.engine_config,
                                        source.cpu_dispatch_threads, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
    for (auto *xcd : restored.soc()->xcds()) {
      for (auto *se : xcd->shader_engines()) {
        for (auto *cu : se->compute_units()) {
          EXPECT_EQ(cu->config().memory_wait_diagnostics, mode == config::WaitChecking::Off
                                                              ? MemoryWaitDiagnostics::Off
                                                              : MemoryWaitDiagnostics::Warn);
          EXPECT_EQ(cu->config().xcnt_diagnostics, mode == config::WaitChecking::All
                                                       ? MemoryWaitDiagnostics::Warn
                                                       : MemoryWaitDiagnostics::Off);
        }
      }
    }
    auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    ASSERT_NE(restored_cu->wf(0), nullptr);
    EXPECT_EQ(restored_cu->wf(0)->memory_wait_checks_enabled(), mode != config::WaitChecking::Off);
  }
}

TEST(CheckpointTest, RoundTripsIndependentPerCuWaitSettings) {
  std::string json = functional_quantum_checkpoint_config(7, 37);
  ASSERT_TRUE(replace_exactly_once(json, "\"arch\":\"cdna3\"", "\"arch\":\"cdna5\""));
  ASSERT_TRUE(replace_exactly_once(json, R"({"key":"functional_quantum","value":"7"})",
                                   R"({"key":"memory_wait_diagnostics","value":"off"},
         {"key":"xcnt_diagnostics","value":"warn"})"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-per-cu-wait-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *source.soc(), 0, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *se = restored.soc()->xcd(0)->shader_engine(0);
  EXPECT_EQ(se->compute_unit(0)->config().memory_wait_diagnostics,
            amdgpu::MemoryWaitDiagnostics::Off);
  EXPECT_EQ(se->compute_unit(0)->config().xcnt_diagnostics, amdgpu::MemoryWaitDiagnostics::Warn);
  EXPECT_EQ(se->compute_unit(1)->config().memory_wait_diagnostics,
            amdgpu::MemoryWaitDiagnostics::Warn);
  EXPECT_EQ(se->compute_unit(1)->config().xcnt_diagnostics, amdgpu::MemoryWaitDiagnostics::Off);
}

TEST(CheckpointTest, PreservesCdnaSimdIdsWithSparseWaveSlots) {
  for (const char *arch : {"cdna2", "cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    std::string json = functional_quantum_checkpoint_config(7, 37);
    json.replace(json.find("cdna3"), 5, arch);
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *source_se = source.soc()->xcd(0)->shader_engine(0);
    struct Resident {
      uint32_t cu, slot, simd;
    };
    constexpr std::array<Resident, 5> residents{
        {{0, 1, 1}, {0, 4, 0}, {0, 7, 3}, {1, 2, 2}, {1, 5, 1}}};
    constexpr uint16_t hw_id_simd = 4u | (4u << 6) | (1u << 11); // HW_ID[5:4].
    for (const auto &[cu_id, slot, simd] : residents) {
      auto *cu = source_se->compute_unit(cu_id);
      auto *wf = cu->dispatch_wf_at(slot, cu_id * 10 + slot, 0x1000, cu->config().sgprs_per_wf,
                                    cu->config().vgprs_per_wf);
      ASSERT_NE(wf, nullptr);
      uint32_t value = UINT32_MAX;
      ASSERT_EQ(amdgpu::read_hwreg_field(*wf, hw_id_simd, value),
                amdgpu::HwregAccessResult::Success);
      EXPECT_EQ(value, simd);
    }

    test::ScopedTempFile checkpoint_file;
    ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-simd-identity-"));
    ASSERT_TRUE(config::save_checkpoint(checkpoint_file.path(), *source.soc(), 0,
                                        source.engine_config, source.cpu_dispatch_threads, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored));
    auto *restored_se = restored.soc()->xcd(0)->shader_engine(0);
    for (const auto &[cu_id, slot, simd] : residents) {
      SCOPED_TRACE(cu_id);
      SCOPED_TRACE(slot);
      auto *wf = restored_se->compute_unit(cu_id)->wf(slot);
      ASSERT_NE(wf, nullptr);
      ASSERT_FALSE(wf->is_halted());
      EXPECT_EQ(wf->wf_id(), slot);
      uint32_t value = UINT32_MAX;
      EXPECT_EQ(amdgpu::read_hwreg_field(*wf, hw_id_simd, value),
                amdgpu::HwregAccessResult::Success);
      EXPECT_EQ(value, simd);
    }
    // Restoration must not compact the resident waves into different slots.
    EXPECT_EQ(restored_se->compute_unit(0)->wf(0), nullptr);
    EXPECT_EQ(restored_se->compute_unit(1)->wf(0), nullptr);
  }
}

TEST(CheckpointTest, SaveAndRestoreMemory) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,"exec_mode":"clocked",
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
              {"name":"cu[0:1]","type":"compute_unit","config":[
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *soc = loaded.soc();
  auto *source_cp = soc->xcd(0)->command_processor();
  ASSERT_NE(source_cp, nullptr);
  EXPECT_TRUE(source_cp->packed_tid());
  EXPECT_EQ(soc->exec_mode(), simdojo::ExecMode::CLOCKED);

  soc->memory()->write32(0x1000, 0xDEADBEEF);
  soc->memory()->write64(0x2000, 0x0123456789ABCDEFULL);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  ASSERT_TRUE(std::filesystem::exists(checkpoint.path()));

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  EXPECT_EQ(restored.memory()->read32(0x1000), 0xDEADBEEFu);
  EXPECT_EQ(restored.memory()->read64(0x2000), 0x0123456789ABCDEFULL);
  EXPECT_EQ(restored.exec_mode, simdojo::ExecMode::CLOCKED);
  EXPECT_EQ(restored.soc()->exec_mode(), simdojo::ExecMode::CLOCKED);
  EXPECT_TRUE(restored.soc()->xcd(0)->command_processor()->packed_tid());
}

TEST(CheckpointTest, Gfx115xGdsBytesStreamoutAndOrderedPositionRequireProcessRelease) {
  config::LoadedConfig loaded;
  auto config = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(config, R"("arch":"cdna3")", R"("arch":"rdna3_5")"));
  ASSERT_TRUE(test::load_valid_config_from_string(config, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-gfx115x-gds-"));
  const auto save = [&] {
    return config::save_checkpoint(checkpoint.path(), *loaded.soc(), 0, loaded.engine_config,
                                   loaded.cpu_dispatch_threads, {});
  };
  struct Access {
    const char *name;
    uint32_t opcode;
    uint32_t offsets;
    uint32_t operands;
    uint32_t m0;
    bool modifies_state;
  };
  constexpr uint32_t window = (64u << 16) | 8;
  for (const auto &access :
       {Access{"read", 54, 0, 2, window, false}, Access{"store", 13, 0, 0x302, window, true},
        Access{"streamout add", 122, 32, 0x300, window, true},
        Access{"advance walker", 63, 0x310, 2, 0, true}}) {
    SCOPED_TRACE(access.name);
    ASSERT_TRUE(save().succeeded());
    const auto original = read_binary_file(checkpoint.path());
    auto *wf = cu->dispatch_wf(0, 0, 64, 16, 32);
    ASSERT_NE(wf, nullptr);
    constexpr uint32_t owner = 7;
    wf->set_process_id(owner);
    wf->set_exec(1);
    wf->set_m0(access.m0);
    const auto vgpr = wf->vgpr_alloc().base;
    cu->write_vgpr(vgpr + 2, 0, 0);
    cu->write_vgpr(vgpr + 3, 0, 0x12345678);
    // The ordered-count request advances its cursor while adding zero to streamout.
    const uint32_t words[] = {0xd8020000u | (access.opcode << 18) | access.offsets,
                              access.operands};
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
    amdgpu::LocalMemPipeline local;
    ASSERT_EQ(local.issue(inst.value().release(), *wf), amdgpu::VmAccessOutcome::Complete);
    wf->halt();
    if (access.modifies_state) {
      EXPECT_TRUE(save().failed());
      EXPECT_EQ(read_binary_file(checkpoint.path()), original);
    } else {
      EXPECT_TRUE(save().succeeded());
    }
    cu->gws_device().release_process(owner);
    EXPECT_TRUE(save().succeeded());
  }
}

TEST(CheckpointTest, SaveAndRestoreLazySgprs) {
  constexpr uint32_t regs_per_wave = 112;
  config::LoadedConfig loaded;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(0, 0), loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_EQ(cu->config().sgprs_per_wf, regs_per_wave);
  ASSERT_EQ(cu->num_wf_slots(), 10u);
  for (uint32_t slot = 0; slot < 10; ++slot) {
    ASSERT_NE(cu->dispatch_wf(slot, 0x1000, regs_per_wave, cu->config().vgprs_per_wf), nullptr);
  }
  EXPECT_EQ(cu->sgpr_file().materialized_chunk_count(), 0u);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  EXPECT_EQ(cu->sgpr_file().materialized_chunk_count(), 0u);
  config::LoadedConfig zero_restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), zero_restored));
  auto *zero_cu = zero_restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  EXPECT_EQ(zero_cu->sgpr_file().materialized_chunk_count(), 0u);
  for (uint32_t slot = 0; slot < 10; ++slot) {
    ASSERT_FALSE(zero_cu->wf(slot)->is_halted());
    for (uint32_t reg = 0; reg < regs_per_wave; ++reg) {
      EXPECT_EQ(zero_cu->read_sgpr(zero_cu->wf(slot)->sgpr_alloc().base + reg), 0u);
    }
  }

  // Slot 9 spans physical SGPRs 1008..1119, crossing the 4 KiB boundary.
  const uint32_t base = cu->wf(9)->sgpr_alloc().base;
  ASSERT_EQ(base, 1008u);
  for (uint32_t reg = 0; reg < regs_per_wave; ++reg) {
    cu->write_sgpr(base + reg, 0xA5000000u + reg);
  }
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 43, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  for (uint32_t slot = 0; slot < 10; ++slot) {
    ASSERT_FALSE(restored_cu->wf(slot)->is_halted());
    for (uint32_t reg = 0; reg < regs_per_wave; ++reg) {
      EXPECT_EQ(restored_cu->read_sgpr(restored_cu->wf(slot)->sgpr_alloc().base + reg),
                slot == 9 ? 0xA5000000u + reg : 0u);
    }
  }
}

TEST(CheckpointTest, Cdna3AndCdna4RestorePerWaveVgprAllocationAndDescriptorBoundary) {
  for (const char *arch : {"cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(7, 37);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    constexpr std::array<std::pair<uint32_t, uint32_t>, 3> allocations{
        {{48, 16}, {8, 32}, {24, 0}}};
    for (uint32_t slot = 0; slot < allocations.size(); ++slot) {
      const auto [total, base] = allocations[slot];
      auto *wave = cu->dispatch_wf_at(slot, 0, 0x1000, 40, total);
      ASSERT_NE(wave, nullptr);
      wave->set_accum_vgpr_base(base);
      cu->write_sgpr(wave->sgpr_alloc().base + 47, 0xa500u + slot);
      cu->write_sgpr(wave->sgpr_alloc().base + 48, 0xb600u + slot);
    }
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-cdna-register-bounds-"));
    ASSERT_TRUE(config::save_checkpoint(file.path(), *source.soc(), 0, source.engine_config,
                                        source.cpu_dispatch_threads, {})
                    .succeeded());
    auto restored = config::restore_checkpoint(file.path(), {});
    ASSERT_TRUE(restored.succeeded());
    auto *restored_cu = restored.value().soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    for (uint32_t slot = 0; slot < allocations.size(); ++slot) {
      const auto *wave = restored_cu->wf(slot);
      ASSERT_NE(wave, nullptr);
      EXPECT_EQ(wave->num_vgprs(), allocations[slot].first);
      EXPECT_EQ(wave->accum_vgpr_base(), allocations[slot].second);
      EXPECT_EQ(wave->num_sgprs(), 40u);
      EXPECT_EQ(restored_cu->read_sgpr_storage(wave->sgpr_alloc().base + 47), 0xa500u + slot);
      EXPECT_EQ(restored_cu->read_sgpr_storage(wave->sgpr_alloc().base + 48), 0u);
    }
  }
}

TEST(CheckpointTest, SaveAndRestoreAccVgprs) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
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
              {"name":"cu[0:1]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"4"},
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);

  auto *lower_wf = cu->dispatch_wf(0, 0x1000, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(lower_wf, nullptr);
  auto *wf = cu->dispatch_wf(1, 0x2000, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_id(), 1u);
  lower_wf->halt();
  const uint32_t acc0 = wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET;
  const uint32_t acc_last = acc0 + cdna3::Isa::MAX_ACC_VGPRS_PER_WF - 1;
  const uint32_t acc_quarter = acc0 + cdna3::Isa::MAX_ACC_VGPRS_PER_WF / 4;
  const uint32_t acc_midpoint = acc0 + cdna3::Isa::MAX_ACC_VGPRS_PER_WF / 2;
  cu->write_vgpr(acc0, 0, 0xA55A0001u);
  cu->write_vgpr(acc_quarter, 63, 0xA55A003Fu);
  cu->write_vgpr(acc_midpoint, 63, 0xA55A103Fu);
  cu->write_vgpr(acc_last, 0, 0xDEADBEEFu);
  cu->write_vgpr(acc_last, 63, 0xFEEDFACEu);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  ASSERT_TRUE(std::filesystem::exists(checkpoint.path()));

  const auto checkpoint_bytes = read_binary_file(checkpoint.path());
  flatbuffers::Verifier verifier(checkpoint_bytes.data(), checkpoint_bytes.size());
  ASSERT_TRUE(fb::VerifySimulationCheckpointBuffer(verifier));
  const auto *saved_checkpoint = fb::GetSimulationCheckpoint(checkpoint_bytes.data());
  ASSERT_NE(saved_checkpoint->compute_units(), nullptr);
  ASSERT_EQ(saved_checkpoint->compute_units()->size(), 1u);
  const auto *saved_wavefronts = saved_checkpoint->compute_units()->Get(0)->wavefronts();
  ASSERT_NE(saved_wavefronts, nullptr);
  ASSERT_EQ(saved_wavefronts->size(), 1u);
  const auto *saved_wavefront = saved_wavefronts->Get(0);
  ASSERT_NE(saved_wavefront->vgprs(), nullptr);
  EXPECT_EQ(saved_wavefront->kernel_wave_size(), 64u);
  EXPECT_EQ(saved_wavefront->vgpr_lane_count(), 64u);
  EXPECT_EQ(saved_wavefront->vgprs()->size(),
            cu->vgpr_allocation_block_size() * 64u * sizeof(uint32_t));

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_soc = restored.soc();
  ASSERT_NE(restored_soc, nullptr);
  auto *restored_cu = restored_soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(restored_cu, nullptr);
  EXPECT_EQ(restored_cu->wf(0), nullptr);
  auto *restored_wf = restored_cu->wf(1);
  ASSERT_NE(restored_wf, nullptr);
  EXPECT_FALSE(restored_wf->is_halted());
  EXPECT_EQ(restored_wf->wf_id(), 1u);
  EXPECT_EQ(restored_wf->wg_id(), 1u);
  EXPECT_EQ(restored_wf->pc, 0x2000u);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET, 0),
            0xA55A0001u);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET +
                                       cdna3::Isa::MAX_ACC_VGPRS_PER_WF / 4,
                                   63),
            0xA55A003Fu);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET +
                                       cdna3::Isa::MAX_ACC_VGPRS_PER_WF / 2,
                                   63),
            0xA55A103Fu);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET +
                                       cdna3::Isa::MAX_ACC_VGPRS_PER_WF - 1,
                                   0),
            0xDEADBEEFu);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET +
                                       cdna3::Isa::MAX_ACC_VGPRS_PER_WF - 1,
                                   63),
            0xFEEDFACEu);
}

TEST(CheckpointTest, SaveAndRestoreRdnaWave64State) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
    "vm":{"arch":"rdna4"},
    "topology":{
      "root":{
        "name":"soc","type":"soc",
        "children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"xcd0","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},
            {"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu[0:1]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"1"},
                {"key":"sgprs_per_wf","value":"128"},
                {"key":"vgprs_per_wf","value":"256"},
                {"key":"lds_size_kb","value":"64"}
              ]}
            ]}
          ]}
        ]
      },
      "links":[
        {"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf, 64);
  ASSERT_NE(wf, nullptr);
  wf->set_sleep_wakeup(true);
  ASSERT_EQ(wf->wf_size(), 64u);
  wf->set_exec_raw(0xDEADBEEF0000000FULL);
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  const uint32_t vgpr_last = vgpr_base + cu->vgpr_allocation_block_size() - 1;
  cu->write_vgpr(vgpr_base + 1, 31, 0x1234001Fu);
  cu->write_vgpr(vgpr_base + 1, 43, 0x1234002Bu);
  cu->write_vgpr(vgpr_base + cu->vgpr_allocation_block_size() / 2, 31, 0x5678001Fu);
  cu->write_vgpr(vgpr_last, 31, 0x9ABC001Fu);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  ASSERT_TRUE(std::filesystem::exists(checkpoint.path()));

  const auto checkpoint_bytes = read_binary_file(checkpoint.path());
  flatbuffers::Verifier verifier(checkpoint_bytes.data(), checkpoint_bytes.size());
  ASSERT_TRUE(fb::VerifySimulationCheckpointBuffer(verifier));
  const auto *saved_checkpoint = fb::GetSimulationCheckpoint(checkpoint_bytes.data());
  ASSERT_NE(saved_checkpoint->compute_units(), nullptr);
  ASSERT_EQ(saved_checkpoint->compute_units()->size(), 1u);
  const auto *saved_wavefronts = saved_checkpoint->compute_units()->Get(0)->wavefronts();
  ASSERT_NE(saved_wavefronts, nullptr);
  ASSERT_EQ(saved_wavefronts->size(), 1u);
  const auto *saved_wavefront = saved_wavefronts->Get(0);
  ASSERT_NE(saved_wavefront->vgprs(), nullptr);
  EXPECT_EQ(saved_wavefront->kernel_wave_size(), 64u);
  EXPECT_EQ(saved_wavefront->vgpr_lane_count(), 64u);
  EXPECT_EQ(saved_wavefront->vgprs()->size(),
            cu->vgpr_allocation_block_size() * 64u * sizeof(uint32_t));

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_soc = restored.soc();
  ASSERT_NE(restored_soc, nullptr);
  auto *restored_cp = restored_soc->xcd(0)->command_processor();
  ASSERT_NE(restored_cp, nullptr);
  EXPECT_EQ(restored_soc->sdma_queue_scheduler().packet_dialect(),
            amdgpu::SdmaPacketDialect::Rdna4);
  auto *restored_cu = restored_soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(restored_cu, nullptr);
  auto *restored_wf = restored_cu->wf(0);
  ASSERT_NE(restored_wf, nullptr);
  EXPECT_TRUE(restored_wf->sleep_wakeup());
  restored_wf->issue_sleep_with_credit(64);
  EXPECT_EQ(restored_wf->sleep_cycles(), 0u);
  EXPECT_FALSE(restored_wf->sleep_wakeup());
  EXPECT_EQ(restored_wf->exec(), 0xDEADBEEF0000000FULL);
  EXPECT_EQ(restored_wf->exec_raw(), 0xDEADBEEF0000000FULL);
  EXPECT_EQ(restored_wf->kernel_wave_size(), 64u);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + 1, 31), 0x1234001Fu);
  EXPECT_EQ(restored_cu->read_vgpr(restored_wf->vgpr_alloc().base + 1, 43), 0x1234002Bu);
  EXPECT_EQ(restored_cu->read_vgpr(
                restored_wf->vgpr_alloc().base + restored_cu->vgpr_allocation_block_size() / 2, 31),
            0x5678001Fu);
  EXPECT_EQ(restored_cu->read_vgpr(
                restored_wf->vgpr_alloc().base + restored_cu->vgpr_allocation_block_size() - 1, 31),
            0x9ABC001Fu);
}

TEST(CheckpointTest, RestoresGfx10WaveAndLaunchAperturesIndependently) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna1);
  ASSERT_NE(decoder, nullptr);
  constexpr uint16_t bases = 15u | (31u << 11); // Full SH_MEM_BASES register.
  const auto set = rdna1::build_sopk(rdna1::kSSetregB32, {.simm16 = bases, .sdst = 0});
  const auto get = rdna1::build_sopk(rdna1::kSGetregB32, {.simm16 = bases, .sdst = 1});
  std::unique_ptr<Instruction> setreg(decode_valid(*decoder, set.data()));
  std::unique_ptr<Instruction> getreg(decode_valid(*decoder, get.data()));
  ASSERT_NE(setreg, nullptr);
  ASSERT_NE(getreg, nullptr);

  for (bool ptr32 : {false, true}) {
    SCOPED_TRACE(ptr32);
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    const unsigned shift = ptr32 ? 16 : 48;
    cu->set_apertures(1ull << shift, (1ull << shift) + 0xffff, 2ull << shift,
                      (2ull << shift) + 0xffff, ptr32);
    auto *wf = cu->dispatch_wf(0, 0, 32, 16);
    ASSERT_NE(wf, nullptr);
    cu->write_sgpr(wf->sgpr_alloc().base, 0x00060005);
    ASSERT_TRUE(cu->execute_instruction(setreg.get(), *wf).succeeded());
    ASSERT_TRUE(cu->execute_instruction(getreg.get(), *wf).succeeded());
    ASSERT_EQ(cu->read_sgpr(wf->sgpr_alloc().base + 1), 0x00060005u);

    // A later launch uses different apertures and the opposite pointer width.
    const unsigned next_shift = ptr32 ? 48 : 16;
    cu->set_apertures(8ull << next_shift, (8ull << next_shift) + 0xffff, 9ull << next_shift,
                      (9ull << next_shift) + 0xffff, !ptr32);
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx10-apertures-"));
    ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                        loaded.cpu_dispatch_threads, {})
                    .succeeded());
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
    auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    auto *wave = restored_cu->wf(wf->wf_id());
    ASSERT_NE(wave, nullptr);
    restored_cu->write_sgpr(wave->sgpr_alloc().base + 1, 0);
    ASSERT_TRUE(restored_cu->execute_instruction(getreg.get(), *wave).succeeded());
    EXPECT_EQ(restored_cu->read_sgpr(wave->sgpr_alloc().base + 1), 0x00060005u);
    EXPECT_EQ(wave->flat_pointer32(), ptr32);
    EXPECT_TRUE(wave->use_wave_apertures());
    EXPECT_EQ(wave->shared_aperture_limit(), (6ull << shift) + 0xffff);
    EXPECT_EQ(wave->private_aperture_limit(), (5ull << shift) + 0xffff);

    auto *next = restored_cu->dispatch_wf(1, 0, 32, 16);
    ASSERT_NE(next, nullptr);
    ASSERT_TRUE(restored_cu->execute_instruction(getreg.get(), *next).succeeded());
    EXPECT_EQ(restored_cu->read_sgpr(next->sgpr_alloc().base + 1), 0x00080009u);
    EXPECT_EQ(next->flat_pointer32(), !ptr32);
    EXPECT_EQ(next->use_wave_apertures(), !ptr32);
  }
}

TEST(CheckpointTest, RejectsPendingCdna2MemoryTrapWithWaitCheckingOff) {
  auto json = functional_quantum_checkpoint_config(1, 1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"cdna2")"));
  json.insert(1, R"("wait_checking":"off",)");
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0x1000, 32, 16);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(1);
  wave->set_mode_raw(1u << 20);
  ASSERT_EQ(cu->config().memory_wait_diagnostics, amdgpu::MemoryWaitDiagnostics::Off);
  wave->complete_flat_memory_violation();
  ASSERT_TRUE(wave->memory_trap_pending());
  ASSERT_TRUE(wave->wait_counters().empty());
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-cdna2-pending-"));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(config::save_checkpoint(file.path(), *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, diagnostic.emitter())
                  .failed());
  EXPECT_NE(diagnostic.message().find("awaiting a memory trap"), std::string::npos);
}

TEST(CheckpointTest, RestoresGfx1151ShaderPerformanceCounters) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna3_5")"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *soc = source.soc();
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  constexpr uint64_t pc = 0x4000;
  soc->memory()->write32(pc, rdna3_5::build_sopp(rdna3_5::kSIncperflevelSopp, {.simm16 = 7})[0]);
  auto *wave = cu->dispatch_wf(0, pc, 32, 16);
  ASSERT_NE(wave, nullptr);
  wave->set_status_raw(wave->status_raw() | amdgpu::Wavefront::kStatusPerfEnableMask);
  cu->step();
  ASSERT_EQ(cu->shader_perf_level(7), 1u);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx1151-counters-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 0, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  EXPECT_EQ(restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->performance_levels(),
            cu->performance_levels());
}

TEST(CheckpointTest, RestoresGfx10IssueDelaysAndShaderCounters) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *soc = source.soc();
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  constexpr uint64_t first_pc = 0x4000, second_pc = 0x8000;
  soc->memory()->write32(first_pc, rdna1::build_sopp(rdna1::kSIncperflevel, {.simm16 = 3})[0]);
  soc->memory()->write32(first_pc + 4, rdna1::build_sopp(rdna1::kSNop, {.simm16 = 4})[0]);
  const auto time = rdna1::build_smem(rdna1::kSMemtime, {.sdata = 4});
  soc->memory()->write32(first_pc + 8, time[0]);
  soc->memory()->write32(first_pc + 12, time[1]);
  soc->memory()->write32(second_pc, rdna1::build_sopp(rdna1::kSSleep, {.simm16 = 1})[0]);
  auto *first = cu->dispatch_wf(0, first_pc, 32, 16);
  auto *second = cu->dispatch_wf(1, second_pc, 32, 16);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  first->set_status_raw(1u << 19); // STATUS.PERF_EN
  for (unsigned i = 0; i < 3; ++i) {
    cu->step();
  }
  ASSERT_EQ(first->pc, first_pc + 8);
  ASSERT_GT(second->sleep_cycles(), 0u);
  ASSERT_EQ(cu->shader_perf_level(3), 1u);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx10-timing-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 30, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *restored_first = restored_cu->wf(first->wf_id());
  auto *restored_second = restored_cu->wf(second->wf_id());
  ASSERT_NE(restored_first, nullptr);
  ASSERT_NE(restored_second, nullptr);
  EXPECT_EQ(restored_cu->shader_perf_level(3), 1u);
  EXPECT_EQ(restored_first->shader_cycles(), first->shader_cycles());
  EXPECT_EQ(restored_second->sleep_cycles(), second->sleep_cycles());

  // Follow both schedulers through the remaining NOP delay and MEMTIME writeback.
  for (unsigned i = 0; i < 4; ++i) {
    cu->step();
    restored_cu->step();
    EXPECT_EQ(restored_first->pc, first->pc);
    EXPECT_EQ(restored_second->sleep_cycles(), second->sleep_cycles());
  }
  ASSERT_EQ(first->pc, first_pc + 16);
  EXPECT_EQ(cu->read_sgpr(first->sgpr_alloc().base + 4), first->shader_cycles());
  EXPECT_EQ(restored_cu->read_sgpr(restored_first->sgpr_alloc().base + 4),
            cu->read_sgpr(first->sgpr_alloc().base + 4));
}

TEST(CheckpointTest, RestoresGfx10ClauseOwnershipAcrossWaveSlots) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *soc = source.soc();
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  constexpr uint64_t peer_pc = 0x6000, owner_pc = 0x7000;
  const uint32_t move = rdna1::build_vop1(rdna1::kVMovB32Vop1, {.src0 = 129, .vdst = 1})[0];
  const uint32_t nop = rdna1::build_sopp(rdna1::kSNop)[0];
  soc->memory()->write32(peer_pc, nop);
  soc->memory()->write32(peer_pc + 4, nop);
  soc->memory()->write32(peer_pc + 8, move);
  soc->memory()->write32(owner_pc, rdna1::build_sopp(rdna1::kSClause, {.simm16 = 2})[0]);
  for (unsigned i = 1; i <= 3; ++i) {
    soc->memory()->write32(owner_pc + 4 * i, move);
  }
  soc->memory()->write32(owner_pc + 16, nop);
  auto *peer = cu->dispatch_wf(0, peer_pc, 32, 16);
  auto *owner = cu->dispatch_wf(1, owner_pc, 32, 16);
  ASSERT_NE(peer, nullptr);
  ASSERT_NE(owner, nullptr);
  cu->step();
  cu->step();
  ASSERT_EQ(owner->pc, owner_pc + 8);
  ASSERT_EQ(peer->pc, peer_pc + 8);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx10-clause-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 2, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *restored_peer = restored_cu->wf(peer->wf_id());
  ASSERT_NE(restored_peer, nullptr);
  // Slot zero attempts VALU first in each cycle. It must wait for the
  // remaining two members of the other wave's acquired VALU clause.
  for (unsigned i = 0; i < 2; ++i) {
    restored_cu->step();
    EXPECT_EQ(restored_peer->pc, peer_pc + 8);
  }
  restored_cu->step();
  EXPECT_EQ(restored_peer->pc, peer_pc + 12);
  EXPECT_EQ(restored_cu->read_vgpr(restored_peer->vgpr_alloc().base + 1, 0), 1u);
}

TEST(CheckpointTest, RestoresShaderOwnedGfx10Halt) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *soc = source.soc();
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  constexpr uint64_t pc = 0x5000;
  soc->memory()->write32(pc, rdna1::build_sopp(rdna1::kSSethalt, {.simm16 = 1})[0]);
  soc->memory()->write32(pc + 4, rdna1::build_sopk(rdna1::kSMovkI32, {.simm16 = 99, .sdst = 3})[0]);
  auto *wf = cu->dispatch_wf(0, pc, 32, 16);
  ASSERT_NE(wf, nullptr);
  cu->step();
  ASSERT_TRUE(wf->self_halted());
  ASSERT_EQ(wf->pc, pc + 4);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx10-halt-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 1, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = restored_cu->wf(wf->wf_id());
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->self_halted());
  EXPECT_TRUE(wave->debug_halted());
  restored_cu->step();
  EXPECT_EQ(wave->pc, pc + 4);
  EXPECT_EQ(restored_cu->read_sgpr(wave->sgpr_alloc().base + 3), 0u);
  constexpr uint16_t halt = 2u | (13u << 6); // STATUS.HALT.
  const auto get = rdna1::build_sopk(rdna1::kSGetregB32, {.simm16 = halt, .sdst = 1});
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna1);
  std::unique_ptr<Instruction> getreg(decode_valid(*decoder, get.data()));
  ASSERT_NE(getreg, nullptr);
  ASSERT_TRUE(restored_cu->execute_instruction(getreg.get(), *wave).succeeded());
  EXPECT_EQ(restored_cu->read_sgpr(wave->sgpr_alloc().base + 1), 1u);
}

TEST(CheckpointTest, RejectsPendingGfx10WaitBeforeReplacingCheckpoint) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *cu = source.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wf = cu->dispatch_wf(0, 0, 32, 16);
  ASSERT_NE(wf, nullptr);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx10-wait-"));
  const auto save = [&](uint64_t tick) {
    return config::save_checkpoint(checkpoint.path(), *source.soc(), tick, source.engine_config,
                                   source.cpu_dispatch_threads, {});
  };
  ASSERT_TRUE(save(0).succeeded());
  const auto original = read_binary_file(checkpoint.path());
  wf->wait_counters().increment(amdgpu::WaitCounterType::VMCNT);
  EXPECT_TRUE(save(1).failed());
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna1);
  const auto wait = rdna1::build_sopk(rdna1::kSWaitcntVmcnt, {.simm16 = 0, .sdst = 125});
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, wait.data()));
  ASSERT_NE(inst, nullptr);
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  ASSERT_EQ(wf->state(), amdgpu::WfState::WAITCNT);
  EXPECT_TRUE(save(2).failed());
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
}

TEST(CheckpointTest, RestoresGfx10WorkgroupBarrierWithOneSurvivingWave) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  config::LoadedConfig source;
  ASSERT_TRUE(test::load_valid_config_from_string(json, source));
  auto *soc = source.soc();
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  constexpr uint64_t pc = 0x4000, peer_pc = 0x5000;
  constexpr uint32_t dispatch = 17, group = 3;
  constexpr uint16_t in_workgroup = 2u | (11u << 6); // STATUS.IN_WG
  soc->memory()->write32(pc, rdna1::build_sopp(rdna1::kSBarrier)[0]);
  soc->memory()->write32(
      pc + 4, rdna1::build_sopk(rdna1::kSGetregB32, {.simm16 = in_workgroup, .sdst = 3})[0]);
  soc->memory()->write32(peer_pc, rdna1::build_sopp(rdna1::kSEndpgm)[0]);
  cu->begin_workgroup(dispatch, group, 2);
  auto *wave = cu->dispatch_wf(group, pc, 32, 16);
  auto *peer = cu->dispatch_wf(group, peer_pc, 32, 16);
  ASSERT_NE(wave, nullptr);
  ASSERT_NE(peer, nullptr);
  wave->set_dispatch_id(dispatch);
  peer->set_dispatch_id(dispatch);
  const auto slot = wave->wf_id();
  cu->step();
  ASSERT_TRUE(peer->is_halted());
  ASSERT_EQ(wave->state(), amdgpu::WfState::BARRIER);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gfx10-barrier-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *soc, 1, source.engine_config,
                                      source.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *survivor = restored_cu->wf(slot);
  ASSERT_NE(survivor, nullptr);
  EXPECT_EQ(survivor->state(), amdgpu::WfState::BARRIER);
  restored_cu->step();
  ASSERT_EQ(survivor->pc, pc + 8);
  EXPECT_EQ(survivor->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(restored_cu->read_sgpr(survivor->sgpr_alloc().base + 3), 1u);
}

void check_restored_wakeup_group(std::string_view arch) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
  config::LoadedConfig original;
  ASSERT_TRUE(test::load_valid_config_from_string(json, original));
  auto *cu = original.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *memory = original.soc()->memory();
  constexpr uint32_t sleep_pc = 0x1000, wake_pc = 0x2000;
  memory->write32(sleep_pc, 0xbf838000u);     // s_sleep forever
  memory->write32(sleep_pc + 4, 0xbfb00000u); // s_endpgm
  memory->write32(wake_pc, 0xbf800000u);      // s_nop
  memory->write32(wake_pc + 4, 0xbfb40000u);  // s_wakeup
  memory->write32(wake_pc + 8, 0xbfb00000u);
  // Dispatch 1 is supplied directly, without advancing the CP.
  for (const uint32_t dispatch : {1u, 12u}) {
    cu->begin_workgroup(dispatch, 7, 2);
    for (uint32_t ordinal = 0; ordinal < 2; ++ordinal) {
      auto *w = cu->dispatch_wf(7, dispatch == 1 && ordinal == 1 ? wake_pc : sleep_pc, 106, 16);
      ASSERT_NE(w, nullptr);
      w->set_dispatch_id(dispatch);
      w->set_queue_id(9);
      w->set_wave_in_group(ordinal);
    }
  }
  cu->step();
  ASSERT_EQ(cu->wf(0)->sleep_cycles(), amdgpu::Wavefront::kSleepForever);
  ASSERT_EQ(cu->wf(1)->pc, wake_pc + 4);
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-wake-"));
  ASSERT_TRUE(
      config::save_checkpoint(file.path(), *original.soc(), 0, original.engine_config, 1, {})
          .succeeded());
  config::LoadedConfig copy;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), copy));
  auto *restored = copy.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_EQ(restored->wf(1)->dispatch_id(), 1u);
  EXPECT_EQ(restored->wf(1)->queue_id(), 9u);
  EXPECT_EQ(restored->wf(1)->wave_in_group(), 1u);
  EXPECT_EQ(copy.soc()->xcd(0)->command_processor()->next_dispatch_id_for_topology(0, 1), 2u);
  for (int i = 0; i < 4; ++i) {
    restored->step();
  }
  EXPECT_TRUE(restored->wf(0)->is_halted());
  EXPECT_TRUE(restored->wf(1)->is_halted());
  EXPECT_EQ(restored->wf(2)->sleep_cycles(), amdgpu::Wavefront::kSleepForever);
  EXPECT_EQ(restored->wf(3)->sleep_cycles(), amdgpu::Wavefront::kSleepForever);
}

TEST(CheckpointTest, Rdna4RestoreWakeDoesNotCrossIdenticalWorkgroupIds) {
  check_restored_wakeup_group("rdna4");
}

TEST(CheckpointTest, Cdna5RestoreWakeDoesNotCrossIdenticalWorkgroupIds) {
  check_restored_wakeup_group("cdna5");
}

TEST(CheckpointTest, RestoresGfx12SleepCreditAndRemainingDelay) {
  for (const char *arch : {"rdna4", "cdna5"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw, &rj_vm_destroy);
    auto *soc = source->soc;
    auto *xcd = soc->xcd(0);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    constexpr uint64_t code = 0x4000;
    using namespace amdhsa;
    kernel_descriptor_t descriptor{};
    descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
    RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                       KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&descriptor), sizeof(descriptor),
                              code);
    soc->memory()->write32(code + sizeof(descriptor), 0xbfa0ffffu); // s_branch to itself.
    test::AqlQueue queue(soc->memory(), xcd->command_processor());
    queue.dispatch(code, 64, 64);
    int active = 0;
    for (unsigned step = 0; step < 100 && !cu->has_active_wfs(); ++step) {
      ASSERT_EQ(rj_vm_step(source.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    auto *issuer = cu->wf(0);
    auto *peer = cu->wf(1);
    ASSERT_NE(issuer, nullptr);
    ASSERT_NE(peer, nullptr);
    ASSERT_FALSE(issuer->is_halted());
    ASSERT_FALSE(peer->is_halted());
    ASSERT_EQ(peer->barrier_state(1), 0u);
    const uint32_t wake = 0xbfb40000u, sleep = 0xbf83007fu;
    auto decoder = Decoder::create(cu->arch());
    std::unique_ptr<Instruction> wakeup(decode_valid(*decoder, &wake));
    std::unique_ptr<Instruction> sleep127(decode_valid(*decoder, &sleep));
    ASSERT_NE(wakeup, nullptr);
    ASSERT_NE(sleep127, nullptr);
    ASSERT_TRUE(cu->execute_instruction(wakeup.get(), *issuer).succeeded());
    ASSERT_TRUE(peer->sleep_wakeup());
    ASSERT_TRUE(cu->execute_instruction(sleep127.get(), *issuer).succeeded());
    ASSERT_TRUE(cu->execute_instruction(sleep127.get(), *issuer).succeeded());
    ASSERT_EQ(issuer->sleep_cycles(), 8128u);
    issuer->tick_sleep();
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-sleep-credit-"));
    ASSERT_EQ(rj_vm_save_checkpoint(source.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
    rj_vm_t *restored_raw = nullptr;
    ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &restored_raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> copy(restored_raw, &rj_vm_destroy);
    auto *restored = copy->soc->xcd(0)->shader_engine(0)->compute_unit(0);
    auto *credited = restored->wf(peer->wf_id());
    ASSERT_NE(credited, nullptr);
    EXPECT_EQ(restored->wf(issuer->wf_id())->sleep_cycles(), 8127u);
    EXPECT_FALSE(restored->wf(issuer->wf_id())->sleep_wakeup());
    EXPECT_TRUE(credited->sleep_wakeup());
    ASSERT_TRUE(restored->execute_instruction(sleep127.get(), *credited).succeeded());
    EXPECT_EQ(credited->sleep_cycles(), 0u);
    EXPECT_FALSE(credited->sleep_wakeup());
    ASSERT_TRUE(restored->execute_instruction(sleep127.get(), *credited).succeeded());
    EXPECT_EQ(credited->sleep_cycles(), 8128u);
  }
}

TEST(CheckpointTest, RejectsGfx12NamedBarrierAllocationBeforeReplacingFile) {
  for (const char *arch : {"rdna4", "cdna5"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig source;
    ASSERT_TRUE(test::load_valid_config_from_string(json, source));
    auto *soc = source.soc();
    auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-named-barrier-"));
    const auto save = [&] {
      return config::save_checkpoint(file.path(), *soc, 0, source.engine_config, 1, {});
    };
    cu->begin_workgroup(12, 7, 2);
    auto *first = cu->dispatch_wf(7, 0x1000, 106, 16);
    auto *second = cu->dispatch_wf(7, 0x2000, 106, 16);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    first->set_dispatch_id(12);
    second->set_dispatch_id(12);
    ASSERT_TRUE(save().succeeded());
    auto original = read_binary_file(file.path());
    cu->begin_workgroup(12, 7, 2, 1);
    EXPECT_TRUE(save().failed());
    first->barrier_join(1);
    EXPECT_TRUE(save().failed());
    first->barrier_wait(1);
    EXPECT_TRUE(save().failed());
    EXPECT_EQ(read_binary_file(file.path()), original);
  }
}

TEST(CheckpointTest, Rdna4RestoreBarrierPhaseWaitersAndSingleSurvivor) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna4"));
  config::LoadedConfig original;
  ASSERT_TRUE(test::load_valid_config_from_string(json, original));
  auto *cu = original.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto spawn = [&](uint32_t group) {
    auto *wave = cu->dispatch_wf(group, 0x1000, 106, 16);
    if (wave) {
      wave->set_dispatch_id(8);
      wave->set_process_id(3);
      wave->set_queue_id(9);
    }
    return wave;
  };
  cu->begin_workgroup(8, 7, 2);
  auto *first = spawn(7);
  auto *second = spawn(7);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_TRUE(first->barrier_signal(-1, 0));
  EXPECT_FALSE(second->barrier_signal(-1, 0));
  first->barrier_wait(-1); // Consume the first generation's completion on one wave.
  EXPECT_TRUE(first->barrier_signal(-1, 0)); // One signal in the next generation.
  first->barrier_wait(-1);
  ASSERT_EQ(first->state(), amdgpu::WfState::BARRIER);
  ASSERT_TRUE(second->workgroup_barrier_complete());
  cu->begin_workgroup(8, 9, 2);
  auto *survivor = spawn(9);
  auto *retired = spawn(9);
  ASSERT_NE(survivor, nullptr);
  ASSERT_NE(retired, nullptr);
  retired->halt();
  cu->begin_workgroup(8, 10, 1);
  auto *single = spawn(10);
  ASSERT_NE(single, nullptr);
  const uint32_t single_slot = single->wf_id();
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-barrier-"));
  ASSERT_TRUE(
      config::save_checkpoint(file.path(), *original.soc(), 0, original.engine_config, 1, {})
          .succeeded());
  config::LoadedConfig copy;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), copy));
  auto *restored = copy.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *a = restored->wf(first->wf_id());
  auto *b = restored->wf(second->wf_id());
  EXPECT_EQ(a->process_id(), 3u);
  EXPECT_EQ(a->queue_id(), 9u);
  EXPECT_EQ(a->state(), amdgpu::WfState::BARRIER);
  EXPECT_EQ(b->barrier_state(-1), 0x10021u);
  EXPECT_TRUE(b->workgroup_barrier_complete());
  b->barrier_wait(-1);
  EXPECT_FALSE(b->workgroup_barrier_complete());
  EXPECT_FALSE(b->barrier_signal(-1, 0));
  EXPECT_EQ(a->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(b->workgroup_barrier_complete());
  EXPECT_EQ(a->barrier_state(-1), 0x21u);
  EXPECT_TRUE(restored->wf(survivor->wf_id())->cu().in_multiwave_workgroup());
  EXPECT_EQ(restored->wf(survivor->wf_id())->barrier_state(-1), 0x11u);
  EXPECT_FALSE(restored->wf(single_slot)->cu().in_multiwave_workgroup());
}

TEST(CheckpointTest, SaveAndRestoreHwregState) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
    "vm":{"arch":"cdna5"},
    "topology":{
      "root":{
        "name":"soc","type":"soc",
        "children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"xcd0","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},
            {"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu[0:1]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"1"},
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  constexpr uint32_t kStatus = 0xA5A55A5Au;
  constexpr uint32_t kWaveSchedMode = 0x5A5AA5A5u;
  wf->set_status_raw(kStatus);
  wf->set_mode_raw(amdgpu::Wavefront::FP16_OVFL_BIT);
  wf->set_wave_sched_mode_raw(kWaveSchedMode);
  wf->arm_setreg_vgpr_msb_hazard();
  wf->set_sleep_cycles(amdgpu::Wavefront::kSleepForever);
  ASSERT_TRUE(wf->fp16_ovfl());

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  ASSERT_TRUE(std::filesystem::exists(checkpoint.path()));

  const auto checkpoint_bytes = read_binary_file(checkpoint.path());
  flatbuffers::Verifier verifier(checkpoint_bytes.data(), checkpoint_bytes.size());
  ASSERT_TRUE(fb::VerifySimulationCheckpointBuffer(verifier));
  const auto *saved_checkpoint = fb::GetSimulationCheckpoint(checkpoint_bytes.data());
  ASSERT_NE(saved_checkpoint->compute_units(), nullptr);
  ASSERT_EQ(saved_checkpoint->compute_units()->size(), 1u);
  const auto *saved_wavefronts = saved_checkpoint->compute_units()->Get(0)->wavefronts();
  ASSERT_NE(saved_wavefronts, nullptr);
  ASSERT_EQ(saved_wavefronts->size(), 1u);
  const auto *saved_wavefront = saved_wavefronts->Get(0);
  ASSERT_NE(saved_wavefront->vgprs(), nullptr);
  EXPECT_EQ(saved_wavefront->kernel_wave_size(), 32u);
  EXPECT_EQ(saved_wavefront->vgpr_lane_count(), 32u);
  EXPECT_EQ(saved_wavefront->vgprs()->size(),
            cu->vgpr_allocation_block_size() * 32u * sizeof(uint32_t));

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_soc = restored.soc();
  ASSERT_NE(restored_soc, nullptr);
  auto *restored_wf = restored_soc->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
  ASSERT_NE(restored_wf, nullptr);
  EXPECT_EQ(restored_wf->status_raw(), kStatus);
  EXPECT_EQ(restored_wf->mode_raw(), amdgpu::Wavefront::FP16_OVFL_BIT);
  EXPECT_EQ(restored_wf->wave_sched_mode_raw(), kWaveSchedMode);
  EXPECT_EQ(restored_wf->sleep_cycles(), amdgpu::Wavefront::kSleepForever);
  EXPECT_TRUE(restored_wf->setreg_vgpr_msb_hazard());
  EXPECT_TRUE(restored_wf->consume_setreg_vgpr_msb_hazard());
  EXPECT_FALSE(restored_wf->consume_setreg_vgpr_msb_hazard());
  EXPECT_TRUE(restored_wf->fp16_ovfl());
}

TEST(CheckpointTest, SaveAndRestoreCdnaBranchStack) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
    "vm":{"arch":"cdna4"},
    "topology":{
      "root":{
        "name":"soc","type":"soc",
        "children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"xcd0","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},
            {"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu[0:1]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"1"},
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(wf, nullptr);

  // A wave stopped inside a fork block: two pending entries, the newest in s[4:7].
  wf->set_cond_stack_ptr(2);
  for (uint32_t i = 0; i < 4; ++i) {
    cu->write_sgpr(wf->sgpr_alloc().base + 4 + i, 0xC0DE0000u + i);
  }

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 42, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  ASSERT_NE(restored.soc(), nullptr);
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *restored_wf = restored_cu->wf(0);
  ASSERT_NE(restored_wf, nullptr);
  EXPECT_EQ(restored_wf->cond_stack_ptr(), 2u);
  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(restored_cu->read_sgpr(restored_wf->sgpr_alloc().base + 4 + i), 0xC0DE0000u + i);
  }
}

TEST(CheckpointTest, RejectsPausedAqlQueueUntilItsWavesResume) {
  for (const char *arch : {"rdna2", "rdna3", "rdna3_5", "rdna4", "cdna5"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    json.replace(json.find("cdna3"), 5, arch);
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-runtime-queue-pause-"));
    ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
    const auto previous = read_binary_file(file.path());
    auto *soc = vm->soc;
    auto *xcd = soc->xcd(0);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    auto *cp = xcd->command_processor();
    amdhsa::kernel_descriptor_t descriptor{};
    descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
    descriptor.kernel_code_properties = amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32;
    constexpr uint64_t kernel = 0x1000;
    constexpr uint64_t start = kernel + sizeof(descriptor);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&descriptor), sizeof(descriptor),
                              kernel);
    soc->memory()->write32(start, 0xbf800000u);
    soc->memory()->write32(start + 4,
                           std::string_view(arch) == "rdna2" ? 0xbf810000u : 0xbfb00000u);
    test::AqlQueue queue(soc->memory(), cp);
    queue.dispatch(kernel, 32, 32);
    auto step = [&]() {
      int active = 0;
      return rj_vm_step(vm.get(), &active);
    };
    for (unsigned i = 0; i < 80 && (!cu->wf(0) || cu->wf(0)->pc != start + 4); ++i) {
      ASSERT_EQ(step(), ROCJITSU_STATUS_SUCCESS);
    }
    auto *wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(wave->pc, start + 4);
    const auto update = [&](uint32_t percentage) {
      return cp->update_queue(1, 0, test::AqlQueue::DEFAULT_RING_ADDR,
                              test::AqlQueue::DEFAULT_RING_SIZE, percentage);
    };
    ASSERT_TRUE(update(0));
    ASSERT_TRUE(wave->runtime_suspended());
    EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_ERROR);
    EXPECT_EQ(read_binary_file(file.path()), previous);
    for (unsigned i = 0; i < 8; ++i) {
      ASSERT_EQ(step(), ROCJITSU_STATUS_SUCCESS);
    }
    EXPECT_EQ(wave->pc, start + 4);
    ASSERT_TRUE(update(100));
    ASSERT_FALSE(wave->runtime_suspended());
    EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
  }
}

// Re-entering a handler requires its saved STATUS.PRIV, the interrupted EXEC
// exposed through CWSR, and any pending debugger edit to that mask. Checkpoint
// records omit this state and the debugger state needed to resume a stopped wave.
TEST(CheckpointTest, RefusesToSaveTrappedOrDebuggerStoppedWaves) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
    "vm":{"arch":"cdna5"},
    "topology":{
      "root":{
        "name":"soc","type":"soc",
        "children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"xcd0","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},
            {"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu[0:1]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"1"},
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(wf, nullptr);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-"));
  std::vector<std::string> diagnostics;
  auto sink = [&](std::string_view message) { diagnostics.emplace_back(message); };
  util::DiagnosticEmitter emit_error(sink);
  // A plain running wave still checkpoints.
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 1, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());

  const auto original_checkpoint = read_binary_file(checkpoint.path());
  wf->set_in_trap_handler(true);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 2, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 1u);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original_checkpoint);
  EXPECT_NE(diagnostics.back().find("trap handler or stopped for a debugger"), std::string::npos);
  wf->set_in_trap_handler(false);

  wf->set_debug_halted(true);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 3, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 2u);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original_checkpoint);
  wf->set_debug_halted(false);

  wf->set_debug_suspended(true);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 4, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 3u);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original_checkpoint);
  wf->set_debug_suspended(false);

  wf->set_runtime_suspended(true);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 5, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_FALSE(diagnostics.empty());
  EXPECT_EQ(diagnostics.back(), "Cannot checkpoint a wave suspended by its runtime queue");
  EXPECT_EQ(read_binary_file(checkpoint.path()), original_checkpoint);
  wf->set_runtime_suspended(false);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 6, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
}

TEST(CheckpointTest, Rdna2RestoresAResidentWorkgroupBarrierAfterMemoryDrains) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  auto *soc = vm->soc;
  auto *xcd = soc->xcd(0);
  auto *cu = xcd->shader_engine(0)->compute_unit(0);
  using namespace amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  constexpr uint64_t address = 0x1000;
  constexpr uint32_t code[] = {
      0x7e000500, // v_readfirstlane_b32 s0, v0
      0xbf068000, // s_cmp_eq_u32 s0, 0
      0xbf850001, // s_cbranch_scc1 barrier
      0xbf8e0002, // s_sleep 2 (only the second wave)
      0xbf8a0000, // barrier: s_barrier
      0xbe8a0381, // s_mov_b32 s10, 1
      0xbf8e0008, // s_sleep 8 (keep the waves resident after the barrier)
      0xbf810000, // s_endpgm
  };
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), address);
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                            address + sizeof(kd));
  test::AqlQueue queue(soc->memory(), xcd->command_processor());
  queue.dispatch(address, 64, 64);
  int active = 0;
  for (unsigned step = 0; step < 100 && !cu->has_active_wfs(); ++step) {
    ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
  }
  auto *first = cu->wf(0);
  auto *second = cu->wf(1);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna2-barrier-"));
  const auto save = [&] { return rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0); };
  ASSERT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
  const auto before_barrier = read_binary_file(file.path());
  first->wait_counters().increment(amdgpu::WaitCounterType::VMCNT);
  ASSERT_EQ(first->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(save(), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(read_binary_file(file.path()), before_barrier);
  first->wait_counters().decrement(amdgpu::WaitCounterType::VMCNT);

  for (unsigned step = 0; step < 32 && first->state() != amdgpu::WfState::BARRIER; ++step) {
    ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
  }
  ASSERT_EQ(first->state(), amdgpu::WfState::BARRIER);
  ASSERT_GT(second->sleep_cycles(), 0u);
  ASSERT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
  rj_vm_t *raw_restored = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &raw_restored), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(raw_restored, &rj_vm_destroy);
  auto *restored_cu = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *restored_first = restored_cu->wf(first->wf_id());
  ASSERT_NE(restored_first, nullptr);
  ASSERT_EQ(restored_first->state(), amdgpu::WfState::BARRIER);
  for (unsigned step = 0; step < 256 && !restored_first->sleep_cycles(); ++step) {
    ASSERT_EQ(rj_vm_step(restored.get(), &active), ROCJITSU_STATUS_SUCCESS);
  }
  EXPECT_EQ(restored_cu->read_sgpr(restored_first->sgpr_alloc().base + 10), 1u);

  for (unsigned step = 0; step < 256 && !first->sleep_cycles(); ++step) {
    ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
  }
  ASSERT_GT(first->sleep_cycles(), 0u);
  ASSERT_EQ(cu->read_sgpr(first->sgpr_alloc().base + 10), 1u);
  EXPECT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
}

TEST(CheckpointTest, Rdna2WaitsForAqlCompletionSignalsOnEveryXcd) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  ASSERT_TRUE(replace_exactly_once(json, "xcd0", "xcd[0:2]"));
  constexpr uint64_t kernel = 0x1000;
  constexpr uint64_t signal = 0x2000;
  constexpr uint64_t signal_value = signal + 8;
  for (bool signal_requested : {false, true}) {
    SCOPED_TRACE(signal_requested);
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    ASSERT_EQ(vm->soc->num_xcds(), 2u);
    auto *memory = vm->soc->memory();
    // Only the second XCD owns this queue and its pending completion.
    auto *owner = vm->soc->xcd(1);
    auto *cu = owner->shader_engine(0)->compute_unit(0);
    test::AqlQueue queue(memory, owner->command_processor());
    amdhsa::kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    constexpr uint32_t code[] = {0xbf8e0001, 0xbf810000}; // s_sleep 1; s_endpgm
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
    memory->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), kernel + sizeof(kd));
    memory->write64(signal_value, 1);

    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-rdna2-aql-completion-"));
    const auto save = [&] { return rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0); };
    ASSERT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
    const auto previous = read_binary_file(file.path());

    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    packet.setup = 1;
    packet.grid_size_x = packet.workgroup_size_x = 64;
    packet.grid_size_y = packet.grid_size_z = packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.kernel_object = kernel;
    packet.completion_signal.handle = signal_requested ? signal : 0;
    queue.submit(packet);
    for (unsigned step = 0; step < 128 && (!cu->wf(0) || !cu->wf(0)->sleep_cycles()); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_NE(cu->wf(0), nullptr);
    ASSERT_GT(cu->wf(0)->sleep_cycles(), 0u);
    ASSERT_EQ(memory->read64(signal_value), 1u);
    if (signal_requested) {
      EXPECT_EQ(save(), ROCJITSU_STATUS_ERROR);
      EXPECT_EQ(read_binary_file(file.path()), previous);
    } else {
      EXPECT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
    }

    const uint64_t expected = signal_requested ? 0 : 1;
    for (unsigned step = 0;
         step < 512 && (cu->has_active_wfs() || memory->read64(signal_value) != expected); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_FALSE(cu->has_active_wfs());
    ASSERT_EQ(memory->read64(signal_value), expected);
    EXPECT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
  }
}

TEST(CheckpointTest, Rdna2WaitsForUnlaunchedAqlWorkgroupsBeforeSaving) {
  const char *json =
      R"({"config_version":1,"max_ticks":100000,"num_threads":1,"exec_mode":"functional",
    "vm":{"arch":"rdna2"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu0","type":"compute_unit","config":[
            {"key":"num_wf_slots","value":"1"},{"key":"functional_quantum","value":"1"}]}
        ]}
      ]}
    ]}}})";
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &raw), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  auto *xcd = vm->soc->xcd(0);
  auto *cu = xcd->shader_engine(0)->compute_unit(0);
  ASSERT_EQ(cu->num_wf_slots(), 1u);
  auto *memory = vm->soc->memory();
  using namespace amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
  constexpr uint64_t kernel = 0x1000;
  constexpr uint32_t code[] = {
      0x800aa900, // s_add_u32 s10, s0, 41 (marker 41 or 42 from workgroup X)
      0xbf8e0001, // s_sleep 1
      0xbf810000, // s_endpgm
  };
  memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
  memory->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), kernel + sizeof(kd));
  test::AqlQueue queue(memory, xcd->command_processor());
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna2-pending-workgroups-"));
  const auto save = [&] { return rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0); };
  ASSERT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
  const auto previous = read_binary_file(file.path());
  queue.dispatch(kernel, 128, 64); // Two one-wave workgroups, no completion signal.

  const auto reached_marker = [&](uint32_t expected) {
    const auto *wave = cu->wf(0);
    return wave && wave->sleep_cycles() && cu->read_sgpr(wave->sgpr_alloc().base + 10) == expected;
  };
  for (uint32_t marker : {41u, 42u}) {
    for (unsigned step = 0; step < 256 && !reached_marker(marker); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_TRUE(reached_marker(marker)) << marker;
    if (marker == 41) {
      EXPECT_EQ(save(), ROCJITSU_STATUS_ERROR);
      EXPECT_EQ(read_binary_file(file.path()), previous);
    } else {
      EXPECT_EQ(save(), ROCJITSU_STATUS_SUCCESS);
    }
  }
}

TEST(CheckpointTest, Rdna2ChecksWorkgroupsInPeerAqlInboxBeforeSaving) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  ASSERT_TRUE(replace_exactly_once(json, "xcd0", "xcd[0:2]"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  ASSERT_EQ(vm->soc->num_xcds(), 2u);
  using Q = test::AqlQueue;
  Q owner(vm->soc->memory(), vm->soc->xcd(0)->command_processor(), Q::DEFAULT_RING_ADDR,
          Q::DEFAULT_RING_SIZE, Q::DEFAULT_READ_PTR_ADDR, Q::DEFAULT_WRITE_PTR_ADDR,
          Q::DEFAULT_DOORBELL_ADDR, true);
  auto *peer = vm->soc->xcd(1)->command_processor();
  // Stop between fanout and the peer's next doorbell. Only its inbox holds the share.
  const auto enqueue = [&](uint32_t grid_wgs) {
    amdgpu::DispatchEntry shard{};
    shard.dispatch_id = grid_wgs;
    shard.queue_id = 1;
    shard.kind = amdgpu::DispatchPacketKind::Kernel;
    shard.fanout_peer = true;
    shard.total_wgs = grid_wgs;
    shard.apply_shard(amdgpu::XcdShard(1, 2));
    peer->accept_fanout_shard(std::move(shard));
  };
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna2-aql-peer-inbox-"));
  const auto save = [&](uint64_t tick) {
    return rj_vm_save_checkpoint(vm.get(), file.path().c_str(), tick);
  };
  enqueue(1); // All work belongs to XCD0.
  ASSERT_EQ(save(1), ROCJITSU_STATUS_SUCCESS);
  const auto original = read_binary_file(file.path());
  enqueue(2); // XCD1 must still launch one workgroup.
  EXPECT_EQ(save(2), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(read_binary_file(file.path()), original);
}

TEST(CheckpointTest, SparseRdna2WavesPreserveVgprBaseThroughAqlRestore) {
  const char *json =
      R"({"config_version":1,"max_ticks":100000,"num_threads":1,"exec_mode":"functional",
    "vm":{"arch":"rdna2"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu0","type":"compute_unit","config":[
            {"key":"functional_quantum","value":"1"},{"key":"vgprs_per_wf","value":"128"}]}
        ]}
      ]}
    ]}}})";
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &raw), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> original(raw, &rj_vm_destroy);
  auto *xcd = raw->soc->xcd(0);
  auto *cu = xcd->shader_engine(0)->compute_unit(0);
  auto *memory = raw->soc->memory();
  using namespace amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  constexpr uint32_t code[] = {
      0x7e000500, // v_readfirstlane_b32 s0, v0
      0xbf068000, // s_cmp_eq_u32 s0, 0
      0xbf850005, // s_cbranch_scc1 to s_endpgm (only wave 0 retires)
      0xbe8a03c1, // s_mov_b32 s10, -1
      0xbf8e0002, // s_sleep 2
      0xb90a2805, // s_getreg_b32 s10, hwreg(HW_REG_GPR_ALLOC, 0, 6)
      0xbf800000, // s_nop 0
      0xbf8e0008, // s_sleep 8 (keep the results available to read)
      0xbf810000, // s_endpgm
  };
  constexpr uint64_t kernel = 0x1000;
  memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kernel);
  memory->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), kernel + sizeof(kd));
  test::AqlQueue queue(memory, xcd->command_processor());
  queue.dispatch(kernel, 96, 96); // One workgroup of three wave32s.
  constexpr std::array slots{1u, 2u};
  const auto ready = [&] {
    return cu->wf(0) && cu->wf(0)->is_halted() && std::ranges::all_of(slots, [&](uint32_t slot) {
             auto *w = cu->wf(slot);
             return w && w->sleep_cycles() &&
                    cu->read_sgpr(w->sgpr_alloc().base + 10) == UINT32_MAX;
           });
  };
  for (unsigned step = 0; step < 128 && !ready(); ++step) {
    ASSERT_EQ(rj_vm_step(raw, nullptr), ROCJITSU_STATUS_SUCCESS);
  }
  ASSERT_TRUE(ready());
  ASSERT_EQ(cu->wf(1)->vgpr_alloc().base, 128u);
  ASSERT_EQ(cu->wf(2)->vgpr_alloc().base, 256u);

  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna2-sparse-vgpr-base-"));
  ASSERT_EQ(rj_vm_save_checkpoint(raw, file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
  rj_vm_t *reloaded = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &reloaded), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(reloaded, &rj_vm_destroy);
  for (auto *vm : {original.get(), restored.get()}) {
    SCOPED_TRACE(vm == original.get() ? "uninterrupted" : "restored");
    auto *here = vm->soc->xcd(0)->shader_engine(0)->compute_unit(0);
    for (uint32_t slot : slots) {
      ASSERT_NE(here->wf(slot), nullptr);
      EXPECT_EQ(here->read_sgpr(here->wf(slot)->sgpr_alloc().base + 10), UINT32_MAX);
    }
    for (uint32_t slot : slots) {
      SCOPED_TRACE(slot);
      auto *wave = here->wf(slot);
      const auto value = [&] { return here->read_sgpr(wave->sgpr_alloc().base + 10); };
      for (unsigned step = 0; step < 1000 && !wave->is_halted() && value() == UINT32_MAX; ++step) {
        ASSERT_EQ(rj_vm_step(vm, nullptr), ROCJITSU_STATUS_SUCCESS);
      }
      ASSERT_FALSE(wave->is_halted());
      // The six-bit field encodes the base in groups of four VGPRs.
      EXPECT_EQ(value(), slot == 1 ? 0x20u : 0x00u);
      EXPECT_EQ(wave->vgpr_alloc().base, slot * 128u);
      EXPECT_EQ(wave->sgpr_alloc().base, slot * here->sgpr_allocation_block_size());
    }
    // The free register block can be reused by a different wave slot.
    auto *new_wave = here->dispatch_wf_at(3, 0, kernel + sizeof(kd), 16, 16, 32);
    ASSERT_NE(new_wave, nullptr);
    EXPECT_EQ(new_wave->sgpr_alloc().base, 0u);
    EXPECT_EQ(new_wave->vgpr_alloc().base, 0u);
  }
}

TEST(CheckpointTest, ReportsOpenAndWriteFailures) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(1, 1), loaded));
  std::vector<std::string> diagnostics;
  auto sink = [&](std::string_view message) { diagnostics.emplace_back(message); };
  util::DiagnosticEmitter emit_error(sink);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-io-"));
  // A regular file cannot be the parent directory of the output path.
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path() + "/checkpoint", *loaded.soc(), 0,
                                      loaded.engine_config, loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 1u);
  EXPECT_NE(diagnostics.back().find("Cannot open checkpoint file for writing"), std::string::npos);
  diagnostics.clear();
  // Linux's full device opens successfully and rejects buffered writes on flush.
  EXPECT_TRUE(config::save_checkpoint("/dev/full", *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 1u);
  EXPECT_NE(diagnostics.back().find("Failed to write checkpoint file"), std::string::npos);

  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(nullptr, rj_vm_destroy);
  rj_vm_t *handle = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(functional_quantum_checkpoint_config(1, 1).c_str(),
                                     RJ_VM_MODE_DEFAULT, &handle),
            ROCJITSU_STATUS_SUCCESS);
  vm.reset(handle);
  EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), "/dev/full", 0), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), (checkpoint.path() + "/checkpoint").c_str(), 0),
            ROCJITSU_STATUS_ERROR);
}

TEST(CheckpointTest, RejectsGdsContentsAndOrderedStateBeforeReplacingCheckpoint) {
  config::LoadedConfig loaded;
  auto config = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(config, R"("arch":"cdna3")", R"("arch":"rdna1")"));
  ASSERT_TRUE(test::load_valid_config_from_string(config, loaded));
  auto &device = *loaded.soc()->gws_device();
  constexpr uint32_t process = 7;
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gds-"));
  util::StringDiagnostic diagnostic;
  const auto save = [&] {
    return config::save_checkpoint(checkpoint.path(), *loaded.soc(), 0, loaded.engine_config,
                                   loaded.cpu_dispatch_threads, diagnostic.emitter());
  };

  // Reading the implicit zero backing creates no state that needs persistence.
  device.access_gds(rocjitsu::IsaFamily::Rdna1, process,
                    [](amdgpu::Lds &gds) { EXPECT_EQ(gds.read32(8), 0u); });
  ASSERT_TRUE(save().succeeded());
  const auto original = read_binary_file(checkpoint.path());
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wf = cu->dispatch_wf(0, 0, 32, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  wf->set_process_id(process);
  wf->set_m0(32);
  cu->write_vgpr(wf->vgpr_alloc().base, 0, 8);
  cu->write_vgpr(wf->vgpr_alloc().base + 1, 0, 0xcafe1234);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna1);
  const auto words = rdna1::build_ds(rdna1::kDsWriteB32, {.gds = 1, .addr = 0, .data0 = 1});
  std::unique_ptr<Instruction> store(decode_valid(*decoder, words.data()));
  ASSERT_TRUE(store);
  ASSERT_TRUE(cu->execute_instruction(store.get(), *wf).succeeded());
  amdgpu::LocalMemPipeline local;
  ASSERT_EQ(local.issue(store.release(), *wf), amdgpu::VmAccessOutcome::Complete);
  wf->halt();
  device.access_gds(rocjitsu::IsaFamily::Rdna1, process,
                    [](amdgpu::Lds &gds) { EXPECT_EQ(gds.read32(8), 0xcafe1234u); });
  EXPECT_TRUE(save().failed());
  EXPECT_NE(diagnostic.message().find("GDS memory or ordered-count state"), std::string::npos);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
  device.release_process(process);
  EXPECT_TRUE(save().succeeded());

  // A younger wave can queue on a walker before any GDS bytes are written.
  EXPECT_FALSE(device.ordered_count(process, 1, 1, 0, 5, false, true).has_value());
  EXPECT_TRUE(save().failed());
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
  device.reset_ordered_ids(process, 1);
  EXPECT_TRUE(save().succeeded());

  // A PM4 group can be placed before its first GDS access. Its next SGPR
  // launch term also belongs to the ring and must survive any successful save.
  EXPECT_EQ(device.reserve_ordered_ids(process, 2, 2), 0u);
  EXPECT_TRUE(save().failed());
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
  device.reset_ordered_ids(process, 2);
  EXPECT_TRUE(save().succeeded());
}

TEST(CheckpointTest, Rdna2RestoresOwnedLdsAndWaitsForSharedOrProcessScratchAllocations) {
  using namespace rocjitsu::amdhsa;
  for (const auto &[group_bytes, private_bytes, wgp] :
       {std::tuple{1u, 0u, false}, std::tuple{1u, 0u, true}, std::tuple{0u, 16u, false},
        std::tuple{0u, 0u, false}}) {
    SCOPED_TRACE(testing::Message() << group_bytes << "/" << private_bytes << " WGP=" << wgp);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    auto *soc = vm->soc;
    auto *xcd = soc->xcd(0);
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.group_segment_fixed_size = group_bytes;
    kd.private_segment_fixed_size = private_bytes;
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp);
    constexpr uint64_t address = 0x1000;
    constexpr uint32_t code[] = {0xbf8e0007, 0xbf810000}; // s_sleep 7; s_endpgm
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), address);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                              address + sizeof(kd));
    test::AqlQueue queue(soc->memory(), xcd->command_processor());
    hsa_kernel_dispatch_packet_t pkt{};
    pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    pkt.setup = 1;
    pkt.workgroup_size_x = pkt.grid_size_x = 64;
    pkt.workgroup_size_y = pkt.grid_size_y = 1;
    pkt.workgroup_size_z = pkt.grid_size_z = 1;
    pkt.kernel_object = address;
    pkt.group_segment_size = group_bytes;
    pkt.private_segment_size = private_bytes;
    queue.submit(pkt);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    int active = 0;
    for (unsigned i = 0; i < 100 && !cu->has_active_wfs(); ++i) {
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_TRUE(cu->has_active_wfs());
    auto *wf = cu->wf(0);
    ASSERT_NE(wf, nullptr);
    EXPECT_EQ(wf->lds_size(), group_bytes ? 1024u : 0u);
    EXPECT_EQ(wf->scratch_lane_size(), private_bytes);
    EXPECT_EQ(&wf->lds() != &cu->lds(), wgp);
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("rocjitsu-rdna2-resident-"));
    ASSERT_TRUE(checkpoint.write("previous checkpoint"));
    const auto original = read_binary_file(checkpoint.path());
    if (group_bytes && !wgp) {
      wf->lds().write32(wf->lds_base(), 0x51a7cafe);
    }
    if ((wgp && group_bytes) || private_bytes) {
      EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), checkpoint.path().c_str(), 0),
                ROCJITSU_STATUS_ERROR);
      EXPECT_EQ(read_binary_file(checkpoint.path()), original);
    } else {
      ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), checkpoint.path().c_str(), 0),
                ROCJITSU_STATUS_SUCCESS);
      config::LoadedConfig restored;
      ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
      auto *wave = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
      ASSERT_NE(wave, nullptr);
      ASSERT_EQ(wave->lds_size(), wf->lds_size());
      if (group_bytes) {
        EXPECT_EQ(wave->lds().read32(wave->lds_base()), 0x51a7cafeu);
      }
      EXPECT_EQ(wave->scratch_lane_size(), 0u);
    }
    for (unsigned i = 0; i < 2048 && cu->has_active_wfs(); ++i) {
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_FALSE(cu->has_active_wfs());
    EXPECT_EQ(rj_vm_save_checkpoint(vm.get(), checkpoint.path().c_str(), 0),
              ROCJITSU_STATUS_SUCCESS);
  }
}

TEST(CheckpointTest, Rdna2ZeroSizeWorkgroupPreservesLdsAndScratchBaseRegisters) {
  using namespace rocjitsu::amdhsa;
  constexpr uint32_t scratch_lo = 0x89abcdef;
  constexpr uint32_t scratch_hi = 0x12345678;
  constexpr uint16_t full_field = 31u << 11;
  constexpr uint64_t owner = 0x1000, follower = 0x2000;
  for (const bool wgp : {false, true}) {
    SCOPED_TRACE(wgp);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    auto *soc = vm->soc;
    auto *se = soc->xcd(0)->shader_engine(0);
    test::AqlQueue queue(soc->memory(), soc->xcd(0)->command_processor());
    const auto submit = [&](uint64_t addr, uint32_t group_bytes, uint32_t grid,
                            std::span<const uint32_t> code) {
      kernel_descriptor_t kd{};
      kd.kernel_code_entry_byte_offset = sizeof(kd);
      kd.group_segment_fixed_size = group_bytes;
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp);
      soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), addr);
      soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size_bytes(),
                                addr + sizeof(kd));
      queue.dispatch(addr, grid, 64);
    };
    constexpr uint32_t owner_code[] = {0xbf8e0001, 0xbf810000}; // s_sleep 1; s_endpgm
    constexpr uint32_t follower_code[] = {
        rdna2::build_sopk(rdna2::kSSetregImm32B32, {.simm16 = full_field | 20})[0],
        scratch_lo,
        rdna2::build_sopk(rdna2::kSSetregImm32B32, {.simm16 = full_field | 21})[0],
        scratch_hi,
        0xbf8e000f,
        0xbf810000};
    // Cover both CUs, so the follower starts with a nonzero allocation cursor in both modes.
    submit(owner, 1024, 128, owner_code);
    submit(follower, 0, 64, follower_code);
    amdgpu::Wavefront *remaining = nullptr;
    unsigned cu_index = 0;
    int active = 0;
    for (unsigned tick = 0; tick < 2048 && !remaining; ++tick) {
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
      if (se->compute_unit(0)->num_wfs() + se->compute_unit(1)->num_wfs() != 1) {
        continue;
      }
      for (unsigned index = 0; index < 2 && !remaining; ++index) {
        auto *cu = se->compute_unit(index);
        for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
          auto *wf = cu->wf(slot);
          if (wf && !wf->is_halted() && !wf->lds_size() && wf->scratch_base() >> 32 == scratch_hi) {
            remaining = wf;
            cu_index = index;
            break;
          }
        }
      }
    }
    ASSERT_NE(remaining, nullptr);
    ASSERT_EQ(&remaining->lds() != &se->compute_unit(cu_index)->lds(), wgp);
    ASSERT_GT(remaining->lds_base(), 0u);
    ASSERT_EQ(remaining->scratch_lane_size(), 0u);
    const uint32_t lds_base = remaining->lds_base();
    const auto read_bases = [&](amdgpu::Wavefront &wf) {
      for (const auto &[id, expected] : {std::pair{6u, (lds_base / 256u) & 0xffu},
                                         std::pair{20u, scratch_lo}, std::pair{21u, scratch_hi}}) {
        uint32_t value = 0;
        ASSERT_EQ(amdgpu::read_hwreg_field(wf, static_cast<uint16_t>(full_field | id), value),
                  amdgpu::HwregAccessResult::Success);
        EXPECT_EQ(value, expected);
      }
    };
    ASSERT_NO_FATAL_FAILURE(read_bases(*remaining));
    test::ScopedTempFile checkpoint;
    ASSERT_TRUE(checkpoint.initialize("rocjitsu-rdna2-empty-allocation-"));
    ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), checkpoint.path().c_str(), 0),
              ROCJITSU_STATUS_SUCCESS);
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
    auto *post =
        restored.soc()->xcd(0)->shader_engine(0)->compute_unit(cu_index)->wf(remaining->wf_id());
    ASSERT_NE(post, nullptr);
    EXPECT_EQ(post->lds_size(), 0u);
    EXPECT_EQ(post->scratch_lane_size(), 0u);
    EXPECT_EQ(post->lds_base(), lds_base);
    EXPECT_EQ(post->scratch_base(), remaining->scratch_base());
    ASSERT_NO_FATAL_FAILURE(read_bases(*post));
  }
}

TEST(CheckpointTest, RefusesToSaveIndexedGdsUntilProcessRelease) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wf = cu->dispatch_wf(0, 0, 64, 16, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_m0((128u << 16) | 4u);
  cu->write_vgpr(wf->vgpr_alloc().base + 1, 0, 0x12345678u);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(decoder, nullptr);
  amdgpu::LocalMemPipeline local;
  const auto issue = [&](uint16_t opcode, uint64_t exec, uint32_t offset) {
    wf->set_exec(exec);
    cu->write_vgpr(wf->vgpr_alloc().base, 0, offset);
    auto inst = decoder->decode_window(
        rdna2::build_ds(opcode, {.gds = 1, .addr = 0, .data0 = 1, .vdst = 2}));
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
    ASSERT_EQ(local.issue(inst.value().release(), *wf), amdgpu::VmAccessOutcome::Complete);
  };
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-indexed-gds-"));
  util::StringDiagnostic diagnostic;
  const auto save = [&] {
    return config::save_checkpoint(checkpoint.path(), *loaded.soc(), 0, loaded.engine_config,
                                   loaded.cpu_dispatch_threads, diagnostic.emitter());
  };
  // Process zero keeps an untouched backing when the writer below releases its own.
  ASSERT_NO_FATAL_FAILURE(issue(rdna2::kDsWriteB32, 0, 0)); // All lanes masked.
  EXPECT_TRUE(save().succeeded()) << diagnostic.message();
  ASSERT_NO_FATAL_FAILURE(issue(rdna2::kDsWriteB32, 1, 4)); // Beyond the four-byte window.
  EXPECT_TRUE(save().succeeded()) << diagnostic.message();
  cu->write_vgpr(wf->vgpr_alloc().base + 2, 0, 0xcccc);
  ASSERT_NO_FATAL_FAILURE(issue(rdna2::kDsReadB32, 1, 0));
  EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 2, 0), 0u);
  EXPECT_TRUE(save().succeeded()) << diagnostic.message();
  const auto original = read_binary_file(checkpoint.path());

  wf->set_process_id(7);
  ASSERT_NO_FATAL_FAILURE(issue(rdna2::kDsWriteB32, 1, 0));
  wf->halt();
  EXPECT_TRUE(save().failed());
  EXPECT_NE(diagnostic.message().find("indexed GDS data"), std::string::npos);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
  cu->gws_device().release_process(7);
  EXPECT_TRUE(save().succeeded()) << diagnostic.message();
}

TEST(CheckpointTest, PreservesGfx1030GdsOwnersAcrossAqlCheckpoint) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  auto *soc = vm->soc;
  auto *cp = soc->xcd(0)->command_processor();
  amdhsa::kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  constexpr uint32_t code[] = {0xbf8e007fu, 0xbe8a0381u, 0xbf810000u}; // sleep; mov s10, 1; endpgm
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), 0x1000);
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                            0x1000 + sizeof(kd));
  using Q = test::AqlQueue;
  Q first(soc->memory(), cp, Q::DEFAULT_RING_ADDR, Q::DEFAULT_RING_SIZE, Q::DEFAULT_READ_PTR_ADDR,
          Q::DEFAULT_WRITE_PTR_ADDR, Q::DEFAULT_DOORBELL_ADDR, false, 1,
          soc->internal_address_space(), 7);
  constexpr uint64_t offset = 0x20000;
  Q second(soc->memory(), cp, Q::DEFAULT_RING_ADDR + offset, Q::DEFAULT_RING_SIZE,
           Q::DEFAULT_READ_PTR_ADDR + offset, Q::DEFAULT_WRITE_PTR_ADDR + offset,
           Q::DEFAULT_DOORBELL_ADDR + offset, false, 2, soc->internal_address_space(), 8);
  first.dispatch(0x1000, 64, 64);
  second.dispatch(0x1000, 64, 64);
  // Preserve the slot locations, rather than using the value under test to locate a restored wave.
  std::array<std::pair<uint32_t, uint32_t>, 2> slots{};
  auto *se = soc->xcd(0)->shader_engine(0);
  unsigned found = 0;
  for (unsigned step = 0; step < 100 && found != 2; ++step) {
    int active = 0;
    ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    found = 0;
    for (uint32_t c = 0; c < se->num_compute_units(); ++c) {
      for (uint32_t i = 0; i < se->compute_unit(c)->num_wf_slots(); ++i) {
        const auto *w = se->compute_unit(c)->wf(i);
        if (w && !w->is_halted() && (w->process_id() == 7 || w->process_id() == 8)) {
          slots[w->process_id() - 7] = {c, i};
          ++found;
        }
      }
    }
  }
  ASSERT_EQ(found, 2u);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-gds-owner-"));
  ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), checkpoint.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
  rj_vm_t *reloaded = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(checkpoint.path().c_str(), &reloaded),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(reloaded, &rj_vm_destroy);
  auto *restored_se = restored->soc->xcd(0)->shader_engine(0);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(decoder, nullptr);
  // Fetch the next scalar instruction through the restored queue owner's VM binding.
  for (const auto &[c, i] : slots) {
    auto *w = restored_se->compute_unit(c)->wf(i);
    ASSERT_NE(w, nullptr);
    w->set_sleep_cycles(0);
    w->pc = 0x1000 + sizeof(kd) + 4;
  }
  for (uint32_t c = 0; c < restored_se->num_compute_units(); ++c) {
    restored_se->compute_unit(c)->step();
  }
  const auto issue = [&](unsigned owner, bool write, uint32_t value) {
    const auto [c, i] = slots[owner];
    auto *cu = restored_se->compute_unit(c);
    auto *w = cu->wf(i);
    ASSERT_NE(w, nullptr);
    EXPECT_EQ(w->process_id(), 7u + owner);
    ASSERT_FALSE(w->is_halted());
    EXPECT_EQ(cu->read_sgpr(w->sgpr_alloc().base + 10), 1u);
    w->set_exec(1);
    w->set_m0(4);
    cu->write_vgpr(w->vgpr_alloc().base, 0, 0);
    cu->write_vgpr(w->vgpr_alloc().base + 1, 0, write ? value : 0xfacefeedu);
    const auto words = write ? rdna2::build_ds(rdna2::kDsWriteB32, {.gds = 1, .data0 = 1})
                             : rdna2::build_ds(rdna2::kDsReadB32, {.gds = 1, .vdst = 1});
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *w).succeeded());
    amdgpu::LocalMemPipeline pipeline;
    ASSERT_EQ(pipeline.issue(inst.value().release(), *w), amdgpu::VmAccessOutcome::Complete);
    if (!write) {
      EXPECT_EQ(cu->read_vgpr(w->vgpr_alloc().base + 1, 0), value);
    }
  };
  issue(0, true, 0x12345678);
  issue(1, false, 0);
  issue(1, true, 0x87654321);
  issue(0, false, 0x12345678);
  restored_se->compute_unit(slots[0].first)->wf(slots[0].second)->halt();
  restored->soc->gws_device()->release_process(7);
  issue(1, false, 0x87654321);
  restored_se->compute_unit(slots[1].first)->wf(slots[1].second)->halt();
  restored->soc->gws_device()->release_process(8);
  EXPECT_FALSE(restored->soc->gws_device()->has_gds_data());
}

TEST(CheckpointTest, PreservesGfx11AndCdnaWorkgroupMembership) {
  for (const auto &[name, arch] : {std::pair{"rdna3", rocjitsu::IsaFamily::Rdna3},
                                   std::pair{"rdna3_5", rocjitsu::IsaFamily::Rdna3_5},
                                   std::pair{"cdna1", rocjitsu::IsaFamily::Cdna1},
                                   std::pair{"cdna2", rocjitsu::IsaFamily::Cdna2},
                                   std::pair{"cdna3", rocjitsu::IsaFamily::Cdna3},
                                   std::pair{"cdna4", rocjitsu::IsaFamily::Cdna4}}) {
    for (uint32_t size : {64u, 128u}) {
      SCOPED_TRACE(testing::Message() << name << " work-items=" << size);
      auto json = functional_quantum_checkpoint_config(1, 1);
      ASSERT_TRUE(replace_exactly_once(json, "cdna3", name));
      rj_vm_t *raw = nullptr;
      ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
                ROCJITSU_STATUS_SUCCESS);
      std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
      auto *soc = vm->soc;
      auto *xcd = soc->xcd(0);
      auto *cu = xcd->shader_engine(0)->compute_unit(0);
      amdhsa::kernel_descriptor_t kd{};
      kd.kernel_code_entry_byte_offset = sizeof(kd);
      constexpr uint64_t address = 0x1000;
      // s_sleep 64; s_branch -1 keeps one or two waves resident.
      const bool gfx9 = arch_is_cdna_4_or_lower(arch);
      const uint32_t kernel[] = {gfx9 ? 0xbf8e0040u : 0xbf830040u,
                                 gfx9 ? 0xbf82ffffu : 0xbfa0ffffu};
      soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), address);
      soc->memory()->load_image(reinterpret_cast<const uint8_t *>(kernel), sizeof(kernel),
                                address + sizeof(kd));
      test::AqlQueue queue(soc->memory(), xcd->command_processor());
      queue.dispatch(address, size, size);
      int active = 0;
      for (unsigned step = 0; step < 100 && !cu->has_active_wfs(); ++step) {
        ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
      }
      const auto decoder = Decoder::create(arch);
      const uint32_t getreg = 0xb88202c2u; // s_getreg_b32 s2, hwreg(STATUS, 11, 1)
      auto check = [&] {
        for (unsigned slot = 0; slot < size / 64; ++slot) {
          auto *wave = cu->wf(slot);
          ASSERT_NE(wave, nullptr);
          ASSERT_EQ(wave->wf_size(), 64u);
          auto inst = decoder->decode(&getreg);
          ASSERT_TRUE(inst.succeeded());
          ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wave).succeeded());
          EXPECT_EQ(wave->debug_read_sgpr(2), size > 64);
        }
      };
      ASSERT_NO_FATAL_FAILURE(check());
      test::ScopedTempFile file;
      ASSERT_TRUE(file.initialize("rocjitsu-gfx11-workgroup-"));
      ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
      config::LoadedConfig restored;
      ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
      cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
      ASSERT_NO_FATAL_FAILURE(check());
    }
  }
}

TEST(CheckpointTest, Gfx11PreservesAqlFlagsAndPrefetchDistanceInIbSts2) {
  for (const auto &[name, arch] : {std::pair{"rdna3", rocjitsu::IsaFamily::Rdna3},
                                   std::pair{"rdna3_5", rocjitsu::IsaFamily::Rdna3_5}}) {
    SCOPED_TRACE(name);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", name));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
    auto *soc = vm->soc;
    auto *xcd = soc->xcd(0);
    auto *cu = xcd->shader_engine(0)->compute_unit(0);
    amdhsa::kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.compute_pgm_rsrc1 = (1u << amdhsa::COMPUTE_PGM_RSRC1_MEM_ORDERED_SHIFT) |
                           (1u << amdhsa::COMPUTE_PGM_RSRC1_FWD_PROGRESS_SHIFT);
    constexpr uint64_t address = 0x1000;
    constexpr uint32_t code[] = {0x80148114u, 0xbfa0fffeu}; // increment s20, loop
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), address);
    soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                              address + sizeof(kd));
    test::AqlQueue queue(soc->memory(), xcd->command_processor());
    queue.dispatch(address, 64, 64);
    int active = 0;
    for (unsigned step = 0; step < 100 && !cu->has_active_wfs(); ++step) {
      ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
    }
    auto *wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    const uint32_t expected = (arch == rocjitsu::IsaFamily::Rdna3 ? 0x602u : 0x502u) |
                              (uint32_t{wave->wf_size() == 64} << 11);
    const uint32_t prefetch = 0xbf840006u; // s_set_inst_prefetch_distance 2
    auto set_distance = decoder->decode(&prefetch);
    ASSERT_TRUE(set_distance.succeeded());
    ASSERT_TRUE(cu->execute_instruction(set_distance.value().get(), *wave).succeeded());
    const uint32_t getreg = 0xb884f81cu; // s_getreg_b32 s4, hwreg(IB_STS2)
    auto check = [&] {
      auto read = decoder->decode(&getreg);
      ASSERT_TRUE(read.succeeded());
      ASSERT_TRUE(cu->execute_instruction(read.value().get(), *wave).succeeded());
      EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 4), expected);
    };
    ASSERT_NO_FATAL_FAILURE(check());
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-gfx11-ib-sts2-"));
    ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
    rj_vm_t *copy = nullptr;
    ASSERT_EQ(rj_vm_restore_checkpoint(file.path().c_str(), &copy), ROCJITSU_STATUS_SUCCESS);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(copy, &rj_vm_destroy);
    cu = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
    wave = cu->wf(0);
    ASSERT_NE(wave, nullptr);
    ASSERT_NO_FATAL_FAILURE(check());
    const auto line = wave->pc & ~uint64_t{63};
    uint32_t word;
    auto &cache = cu->instruction_cache();
    cache.invalidate_all();
    const uint32_t reg = wave->sgpr_alloc().base + 20;
    const auto initial = cu->read_sgpr(reg);
    for (unsigned step = 0; step < 128 && cu->read_sgpr(reg) == initial; ++step) {
      ASSERT_EQ(rj_vm_step(restored.get(), nullptr), ROCJITSU_STATUS_SUCCESS);
    }
    ASSERT_NE(cu->read_sgpr(reg), initial);
    const auto access = wave->snapshot_vm_access();
    const auto cached = [&](uint64_t addr) {
      return cache.peek_word(addr, wave->process_id(), word) ||
             (access && cache.peek_word(*access, addr, word));
    };
    ASSERT_TRUE(cached(line));
    for (uint32_t i = 1; i <= 3; ++i) {
      EXPECT_EQ(cached(line + 64u * i), i <= 2);
    }
  }
}

TEST(CheckpointTest, Rdna2AqlRegisterAllocationAndStickyExceptionsSurviveRestore) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  json.insert(json.find('{') + 1, R"("arithmetic":{"semantics":"bit_exact_best_effort"},)");
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw, &rj_vm_destroy);
  auto *soc = vm->soc;
  auto *xcd = soc->xcd(0);
  auto *cu = xcd->shader_engine(0)->compute_unit(0);
  amdhsa::kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  constexpr uint64_t address = 0x1000;
  constexpr uint32_t code[] = {0xbf8e007fu, 0xbf810000u}; // sleep; endpgm
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), address);
  soc->memory()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                            address + sizeof(kd));
  test::AqlQueue queue(soc->memory(), xcd->command_processor());
  queue.dispatch(address, 64, 64);
  int active = 0;
  for (unsigned step = 0; step < 100 && !cu->has_active_wfs(); ++step) {
    ASSERT_EQ(rj_vm_step(vm.get(), &active), ROCJITSU_STATUS_SUCCESS);
  }
  auto *wave = cu->wf(0);
  ASSERT_NE(wave, nullptr);
  const uint32_t descriptor_vgprs = wave->num_vgprs();
  ASSERT_LT(descriptor_vgprs, 40u);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  auto readlane =
      decoder->decode_window(std::array<uint32_t, 2>{0xd7600004, 0x02010b28}); // s4,v40,5
  ASSERT_TRUE(readlane.succeeded());
  cu->write_vgpr(wave->vgpr_alloc().base, 5, 0x12345678);
  cu->write_vgpr(wave->vgpr_alloc().base + 40, 5, 0xbeef);
  ASSERT_TRUE(cu->execute_instruction(readlane.value().get(), *wave).succeeded());
  ASSERT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 4), 0x12345678u);
  wave->set_trapsts(0x28u);
  // A small direct dispatch still has the CU's fixed SGPR storage, including s80.
  auto *second = cu->dispatch_wf(1, address, 16, 16, 32);
  ASSERT_NE(second, nullptr);
  cu->write_sgpr(second->sgpr_alloc().base + 80, 0x56781234);
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna2-registers-"));
  ASSERT_EQ(rj_vm_save_checkpoint(vm.get(), file.path().c_str(), 0), ROCJITSU_STATUS_SUCCESS);
  const auto bytes = read_binary_file(file.path());
  const auto *checkpoint = fb::GetSimulationCheckpoint(bytes.data());
  ASSERT_NE(checkpoint->command_processor()->next_dispatch_ids(), nullptr);
  for (const auto *saved : *checkpoint->compute_units()->Get(0)->wavefronts()) {
    EXPECT_NE(saved->gfx10_resources(), nullptr);
    EXPECT_TRUE(saved->num_sgprs().has_value());
    EXPECT_EQ(saved->exceptions(), nullptr);
  }
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
  cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  wave = cu->wf(0);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->num_vgprs(), descriptor_vgprs);
  EXPECT_EQ(wave->trapsts(), 0x28u);
  cu->write_sgpr(wave->sgpr_alloc().base + 4, 0);
  ASSERT_TRUE(cu->execute_instruction(readlane.value().get(), *wave).succeeded());
  EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 4), 0x12345678u);
  second = cu->wf(1);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->num_sgprs(), 16u);
  EXPECT_EQ(cu->read_sgpr(second->sgpr_alloc().base + 80), 0x56781234u);
}

TEST(CheckpointTest, Rdna2RestoresStandaloneAperturesAndRejectsExternalTrapResolvers) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0, 16, 16, 32);
  ASSERT_NE(wave, nullptr);
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rdna2-frontend-"));
  util::StringDiagnostic error;
  const auto save = [&] {
    return config::save_checkpoint(file.path(), *loaded.soc(), 0, loaded.engine_config,
                                   loaded.cpu_dispatch_threads, error.emitter());
  };
  ASSERT_TRUE(save().succeeded());
  wave->set_apertures(0x1234000000000000ULL, 0x12340000ffffffffULL, 0, 0, /*override_launch=*/true);
  ASSERT_TRUE(save().succeeded()) << error.message();
  const auto saved = read_binary_file(file.path());
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
  auto *restored_wave = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
  ASSERT_NE(restored_wave, nullptr);
  EXPECT_EQ(restored_wave->shared_aperture_base(), wave->shared_aperture_base());
  EXPECT_EQ(restored_wave->shared_aperture_limit(), wave->shared_aperture_limit());
  uint32_t value = 0;
  ASSERT_EQ(amdgpu::read_hwreg_field(*restored_wave, 15u | (31u << 11), value),
            amdgpu::HwregAccessResult::Success);
  EXPECT_EQ(value, 0x12340000u);

  cu->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
    return amdgpu::ComputeUnitCore::TrapHandlerConfig{.tba = 0x87654300, .tma = 0x4000};
  });
  ASSERT_EQ(amdgpu::read_hwreg_field(*wave, 16u | (31u << 11), value),
            amdgpu::HwregAccessResult::Success);
  EXPECT_EQ(value << 8, 0x87654300u);
  EXPECT_TRUE(save().failed());
  EXPECT_NE(error.message().find("frontend callbacks"), std::string::npos);
  EXPECT_EQ(read_binary_file(file.path()), saved);
  cu->set_trap_handler_resolver({});
  EXPECT_TRUE(save().succeeded());
}

TEST(CheckpointTest, ResidentWavesRequireAStandaloneAddressSpace) {
  for (const char *arch : {"cdna1", "cdna2", "cdna3", "cdna4", "cdna5", "rdna1", "rdna2", "rdna3",
                           "rdna3_5", "rdna4"}) {
    SCOPED_TRACE(arch);
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", arch));
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    auto *soc = loaded.soc();
    auto *wave = soc->xcd(0)->shader_engine(0)->compute_unit(0)->dispatch_wf(0, 0, 16, 16, 32);
    ASSERT_NE(wave, nullptr);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-checkpoint-process-mapping-"));
    util::StringDiagnostic diagnostic;
    const auto save = [&]() {
      return config::save_checkpoint(file.path(), *soc, 0, loaded.engine_config,
                                     loaded.cpu_dispatch_threads, diagnostic.emitter());
    };
    ASSERT_TRUE(save().succeeded());
    const auto previous = read_binary_file(file.path());
    wave->set_address_space(soc->gpu_vm().initialize_gart_address_space());
    ASSERT_TRUE(wave->address_space());
    wave->set_process_id(7);
    EXPECT_TRUE(save().failed());
    EXPECT_EQ(read_binary_file(file.path()), previous);
    ASSERT_TRUE(soc->internal_address_space());
    wave->set_address_space(soc->internal_address_space());
    if (std::string_view(arch) == "rdna1") {
      // RDNA1 resource records cannot preserve this wave's process ownership.
      EXPECT_TRUE(save().failed());
      EXPECT_EQ(read_binary_file(file.path()), previous);
      continue;
    }
    ASSERT_TRUE(save().succeeded());
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), loaded));
    soc = loaded.soc();
    wave = soc->xcd(0)->shader_engine(0)->compute_unit(0)->wf(0);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->address_space(), soc->internal_address_space());
  }
}

TEST(CheckpointTest, RejectsExternalRdna2BindingsAndRestoresStandaloneProcessZero) {
  auto json = functional_quantum_checkpoint_config(1, 1);
  ASSERT_TRUE(replace_exactly_once(json, "cdna3", "rdna2"));
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0, 16, 16, 32);
  ASSERT_NE(wave, nullptr);
  const auto external = loaded.soc()->gpu_vm().initialize_gart_address_space();
  ASSERT_TRUE(external);
  wave->set_address_space(external);
  wave->set_process_id(7);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-rdna2-process-zero-"));
  ASSERT_TRUE(checkpoint.write("keep"));
  const auto original = read_binary_file(checkpoint.path());
  util::StringDiagnostic diagnostic;
  const auto save = [&] {
    return config::save_checkpoint(checkpoint.path(), *loaded.soc(), 0, loaded.engine_config,
                                   loaded.cpu_dispatch_threads, diagnostic.emitter());
  };
  EXPECT_TRUE(save().failed());
  EXPECT_NE(diagnostic.message().find("external or stale address space"), std::string::npos);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
  wave->halt();
  wave = cu->dispatch_wf_at(0, 0, 0, 16, 16, 32);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->process_id(), 0u);
  EXPECT_FALSE(wave->address_space());
  ASSERT_TRUE(save().succeeded());
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), loaded));
  cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  wave = cu->wf(0);
  ASSERT_NE(wave, nullptr);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(decoder, nullptr);
  EXPECT_EQ(wave->process_id(), 0u);
  wave->set_exec(1);
  auto inst = decoder->decode_window(rdna2::build_ds(rdna2::kDsReadB32, {.gds = 1, .vdst = 1}));
  ASSERT_TRUE(inst.succeeded());
  ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wave).succeeded());
  amdgpu::LocalMemPipeline pipeline;
  EXPECT_EQ(pipeline.issue(inst.value().release(), *wave), amdgpu::VmAccessOutcome::Complete);
  auto init = decoder->decode_window(rdna2::build_ds(rdna2::kDsGwsInit, {.gds = 1}));
  ASSERT_TRUE(init.succeeded());
  ASSERT_TRUE(cu->execute_instruction(init.value().get(), *wave).succeeded());
  EXPECT_EQ(cu->gws_device().tracked_process_count(), 1u);
}

TEST(CheckpointTest, RefusesToSaveParkedGwsWave) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(
      test::load_valid_config_from_string(functional_quantum_checkpoint_config(1, 1), loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cu->config().sgprs_per_wf, cu->config().vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  cu->begin_workgroup(0, 0, 1);
  wf->set_exec(1);
  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-checkpoint-gws-"));
  std::vector<std::string> diagnostics;
  auto sink = [&](std::string_view message) { diagnostics.emplace_back(message); };
  util::DiagnosticEmitter emit_error(sink);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());
  const auto original_checkpoint = read_binary_file(checkpoint.path());
  cu->gws_init(*wf, 0, 1);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 1u);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original_checkpoint);
  wf->gws_sema_p(0);
  wf->gws_sema_p(0);
  ASSERT_EQ(wf->state(), amdgpu::WfState::GWS_WAIT);
  EXPECT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 1, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, emit_error)
                  .failed());
  ASSERT_EQ(diagnostics.size(), 2u);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original_checkpoint);
  EXPECT_NE(diagnostics.back().find("GWS resource state"), std::string::npos);
  wf->halt();
}

// wg_coord is dispatch identity, and the flat wg_id cannot stand in for it: the
// grid dimensions needed to unflatten one into the other live in the dispatch
// packet, which is not part of a checkpoint. A restored wave that lost the
// coordinate publishes the wrong workgroup in TTMP8/9/10 at trap entry and can
// no longer be matched to its own CWSR record.
TEST(CheckpointTest, RoundTripsWorkgroupCoordinates) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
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
              {"name":"cu[0:1]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"1"},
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";

  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);
  // A flat id that is not any of the coordinates, so restoring wg_id into them
  // would not pass either.
  auto *wf = cu->dispatch_wf(/*wg_id=*/9, /*pc=*/0x1000, cu->config().sgprs_per_wf,
                             cu->config().vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_wg_coord(3, 5, 7);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-wg-coord-checkpoint-"));
  ASSERT_TRUE(config::save_checkpoint(checkpoint.path(), *loaded.soc(), 1, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, {})
                  .succeeded());

  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint.path(), restored));
  auto *restored_cu = restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(restored_cu, nullptr);
  ASSERT_EQ(restored_cu->num_wfs(), 1u);
  const auto *restored_wf = restored_cu->wf(0);
  ASSERT_NE(restored_wf, nullptr);
  EXPECT_EQ(restored_wf->wg_id(), 9u);
  EXPECT_EQ(restored_wf->wg_coord(), (std::array<uint32_t, 3>{3, 5, 7}));
}

std::string functional_dispatch_threads_config(uint32_t threads, uint32_t num_cus = 7) {
  return R"({"config_version":1,"max_ticks":1000,"num_threads":1,"exec_mode":"functional",
    "cpu_dispatch_threads":)" +
         std::to_string(threads) + R"(,
    "vm":{"arch":"cdna3"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd[0:2]","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:)" +
         std::to_string(num_cus) + R"(]","type":"compute_unit"}
        ]}
      ]}
    ]}}})";
}

TEST(CApiTest, FunctionalDispatchThreadsPropagateExplicitAndAutoValues) {
  auto run_case = [](uint32_t configured, std::optional<uint32_t> expected) {
    const std::string json = functional_dispatch_threads_config(configured);
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
              ROCJITSU_STATUS_SUCCESS);
    ASSERT_NE(raw, nullptr);
    std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> handle(raw, &rj_vm_destroy);

    uint32_t cp_count = 0;
    handle->soc->for_each_cp([&](auto *cp) {
      ++cp_count;
      if (expected) {
        EXPECT_EQ(cp->dispatch_threads(), *expected);
      } else {
        EXPECT_GE(cp->dispatch_threads(), 1u);
        EXPECT_LE(cp->dispatch_threads(), 32u);
      }
    });
    EXPECT_EQ(cp_count, 2u);
    if (expected) {
      EXPECT_EQ(handle->soc->dispatch_threads(), *expected);
    } else {
      EXPECT_GE(handle->soc->dispatch_threads(), 1u);
      EXPECT_LE(handle->soc->dispatch_threads(), 32u);
    }
  };

  run_case(/*configured=*/7, /*expected=*/7);
  // Two seven-CU XCDs give inclusive shared width 1 + 2 * (7 - 1) = 13.
  // The shared pool must be wider than either individual XCD when requested.
  run_case(/*configured=*/11, /*expected=*/11);
  run_case(/*configured=*/99, /*expected=*/13);
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(functional_dispatch_threads_config(0), loaded));
  run_case(/*configured=*/0, /*expected=*/loaded.execution_threads.dispatch.front());
}

TEST(CApiTest, ExplicitFunctionalDispatchThreadsClampToSingleCuCapacity) {
  const std::string json = functional_dispatch_threads_config(/*threads=*/7, /*num_cus=*/1);
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> handle(raw, &rj_vm_destroy);

  EXPECT_EQ(handle->soc->dispatch_threads(), 1u);
  EXPECT_EQ(test::SoCTestAccess::dispatch_pool_threads(*handle->soc), 0u);
  handle->soc->for_each_cp([](auto *cp) {
    ASSERT_EQ(cp->compute_units().size(), 1u);
    EXPECT_EQ(cp->dispatch_threads(), 1u);
  });
}

TEST(CApiTest, AutoFunctionalDispatchThreadsClampToSingleCuCapacity) {
  const std::string json = functional_dispatch_threads_config(/*threads=*/0, /*num_cus=*/1);
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> handle(raw, &rj_vm_destroy);

  EXPECT_EQ(handle->soc->dispatch_threads(), 1u);
  EXPECT_EQ(test::SoCTestAccess::dispatch_pool_threads(*handle->soc), 0u);
  handle->soc->for_each_cp([](auto *cp) {
    ASSERT_EQ(cp->compute_units().size(), 1u);
    EXPECT_EQ(cp->dispatch_threads(), 1u);
  });
}

TEST(CApiTest, AutoFunctionalDispatchBudgetAppliesToEveryGpu) {
  std::ifstream base(CONFIG_DIR_PATH + "/gfx1250_mi455x_kmd_4gpu.json");
  ASSERT_TRUE(base.is_open());
  std::string json((std::istreambuf_iterator<char>(base)), std::istreambuf_iterator<char>());
  const std::string serial = "\n  \"cpu_dispatch_threads\": 1";
  const size_t dispatch_pos = json.find(serial);
  ASSERT_NE(dispatch_pos, std::string::npos);
  json.replace(dispatch_pos, serial.size(), "\n  \"cpu_dispatch_threads\": 0");

  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> handle(raw, &rj_vm_destroy);

  ASSERT_NE(handle->vm, nullptr);
  ASSERT_EQ(handle->vm->num_socs(), 4u);
  config::LoadedConfig expected_config;
  ASSERT_TRUE(test::load_valid_config_from_string(json, expected_config));
  const auto expected = expected_config.execution_threads.dispatch;
  ASSERT_EQ(expected.size(), handle->vm->num_socs());
  for (uint32_t i = 0; i < handle->vm->num_socs(); ++i) {
    EXPECT_EQ(handle->vm->soc(i)->dispatch_threads(), expected[i]) << "SoC " << i;
  }
}

TEST(CApiTest, CreateAndDestroyFromString) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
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
              {"name":"cu[0:1]","type":"compute_unit","config":[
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";
  rj_vm_t *handle = nullptr;
  EXPECT_EQ(rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &handle), ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(handle, nullptr);
  rj_vm_destroy(handle);
}

TEST(CApiTest, ClockedDispatchStaysEventDriven) {
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,
    "exec_mode":"clocked","cpu_dispatch_threads":8,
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
              {"name":"cu[0:1]","type":"compute_unit","config":[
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
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]
    }
  })";
  rj_vm_t *raw = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json, RJ_VM_MODE_DEFAULT, &raw), ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> handle(raw, &rj_vm_destroy);
  auto *cp = handle->soc->xcd(0)->command_processor();
  EXPECT_EQ(handle->soc->dispatch_threads(), 1u);
  EXPECT_EQ(cp->dispatch_threads(), 1u);

  for (const auto &link : handle->engine->topology().links()) {
    EXPECT_EQ(link->exec_mode(), simdojo::ExecMode::CLOCKED) << link->src()->name();
  }

  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     ((256 / 8) - 1));
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                     ((104 / 8) - 1));
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);

  constexpr uint64_t kKernelAddress = 0x1000;
  constexpr uint32_t kCode[] = {0xBF800000u, 0xBF810000u}; // s_nop; s_endpgm
  handle->soc->memory()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd),
                                    kKernelAddress);
  handle->soc->memory()->load_image(reinterpret_cast<const uint8_t *>(kCode), sizeof(kCode),
                                    kKernelAddress + sizeof(kd));

  test::AqlQueue queue(handle->soc->memory(), cp);
  queue.dispatch(kKernelAddress, /*grid_size=*/64, /*workgroup_size=*/64);

  int active = 0;
  const auto tick_before_doorbell = handle->engine->global_time();
  EXPECT_EQ(rj_vm_step(handle.get(), &active), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(handle->engine->global_time(), tick_before_doorbell);
  auto *cu = handle->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu->wf(0), nullptr);
  EXPECT_EQ(cu->wf(0)->trace_inst_count_, 0u);
}

class LocalGfx10CheckpointTest : public testing::TestWithParam<const char *> {
protected:
  using Vm = std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)>;
  Vm source{nullptr, &rj_vm_destroy};
  Vm restored{nullptr, &rj_vm_destroy};
  test::ScopedTempFile checkpoint;

  void SetUp() override {
    ASSERT_TRUE(checkpoint.initialize("rocjitsu-local-gfx10-checkpoint-"));
    auto json = functional_quantum_checkpoint_config(1, 1);
    ASSERT_TRUE(replace_exactly_once(json, "cdna3", GetParam()));
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_LOCAL, &raw),
              ROCJITSU_STATUS_SUCCESS);
    source.reset(raw);
  }

  void restore() {
    source.reset();
    rj_vm_t *raw = nullptr;
    ASSERT_EQ(rj_vm_restore_checkpoint(checkpoint.path().c_str(), &raw), ROCJITSU_STATUS_SUCCESS);
    restored.reset(raw);
  }
};

TEST_P(LocalGfx10CheckpointTest, IdleVmRestoresStandaloneAndCanReopenDevice) {
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 0),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(restore());
  auto *driver = restored->vm->driver();
  ASSERT_NE(driver, nullptr);
  EXPECT_EQ(driver->local_process_id(), 0u);
  ASSERT_EQ(rj_vm_save_checkpoint(restored.get(), checkpoint.path().c_str(), 1),
            ROCJITSU_STATUS_SUCCESS);
  uint32_t process = 0;
  ASSERT_EQ(rj_vm_device_open(restored.get(), 0, &process), ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(process, 0u);
  auto *cu = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_EQ(cu->num_wfs(), 0u);
  auto *wf = cu->dispatch_wf(0, 0, 32, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(process);
  // A fresh device open reinstalls the KFD trap writer and resolver.
  EXPECT_EQ(wf->cu().trap_addresses().second, 0u);
  ASSERT_TRUE(wf->cu().update_trap_address(/*memory=*/true, UINT64_MAX, 0xabcd00));
  EXPECT_EQ(wf->cu().trap_addresses().second, 0xabcd00u);
  wf->halt();
  EXPECT_EQ(rj_vm_device_close(restored.get(), process), ROCJITSU_STATUS_SUCCESS);
}

TEST_P(LocalGfx10CheckpointTest, OrdinaryWaveResumesWithItsShaderState) {
  constexpr uint64_t pc = 0x4000;
  constexpr uint32_t m0 = 0x10203040;
  source->soc->memory()->write32(pc, 0xbe83037c); // s_mov_b32 s3, m0
  auto *cu = source->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wf = cu->dispatch_wf(0, pc, 32, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_m0(m0);
  const auto slot = wf->wf_id();
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 1),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(restore());
  auto *restored_cu = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = restored_cu->wf(slot);
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(wave->pc, pc);
  restored_cu->step();
  EXPECT_EQ(wave->pc, pc + 4);
  EXPECT_EQ(restored_cu->read_sgpr(wave->sgpr_alloc().base + 3), m0);
}

TEST_P(LocalGfx10CheckpointTest, RestoresWave64SharedVgprsInTheSecondRegisterBlock) {
  auto *cu = source->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  // Keep the first block occupied through restore.
  ASSERT_NE(cu->dispatch_wf(0, 0x1000, 16, 16, 64), nullptr);
  constexpr uint32_t private_count = 16, shared_count = 120;
  auto *wave = cu->dispatch_wf(0, 0x1000, 16, private_count + shared_count, 64);
  ASSERT_NE(wave, nullptr);
  wave->set_shared_vgpr_count(shared_count);
  const auto slot = wave->wf_id();
  const auto base = wave->vgpr_alloc().base;
  ASSERT_EQ(base, cu->vgpr_allocation_block_size());
  const auto last_private = base + private_count - 1;
  const auto first_shared = last_private + 1;
  const auto last_shared = first_shared + shared_count - 1;
  cu->write_vgpr(last_private, 5, 11);
  cu->write_vgpr(last_private, 37, 22);
  cu->write_vgpr(first_shared, 5, 33);
  cu->write_vgpr(last_shared, 37, 44);

  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 0),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(restore());
  cu = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  wave = cu->wf(slot);
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(wave->vgpr_alloc().base, base);
  EXPECT_EQ(wave->shared_vgprs().count, shared_count);
  EXPECT_EQ(cu->read_vgpr(last_private, 5), 11u);
  EXPECT_EQ(cu->read_vgpr(last_private, 37), 22u);
  EXPECT_EQ(cu->read_vgpr(first_shared, 37), 33u);
  EXPECT_EQ(cu->read_vgpr(last_shared, 5), 44u);
  cu->write_vgpr(first_shared, 37, 55);
  EXPECT_EQ(cu->read_vgpr(first_shared, 5), 55u);
  cu->write_vgpr(last_shared, 5, 66);
  EXPECT_EQ(cu->read_vgpr(last_shared, 37), 66u);
}

TEST_P(LocalGfx10CheckpointTest, ProcessOwnedWavePreservesLastCheckpoint) {
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 0),
            ROCJITSU_STATUS_SUCCESS);
  const auto original = read_binary_file(checkpoint.path());
  auto *cu = source->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf(0, 0, 32, 16);
  ASSERT_NE(wave, nullptr);
  const uint32_t process = source->vm->driver()->local_process_id();
  ASSERT_NE(process, 0u);
  wave->set_process_id(process);
  ASSERT_TRUE(wave->cu().update_trap_address(/*memory=*/true, UINT64_MAX, 0x123400));
  ASSERT_EQ(wave->cu().trap_addresses().second, 0x123400u);
  EXPECT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 1),
            ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(read_binary_file(checkpoint.path()), original);
}

TEST_P(LocalGfx10CheckpointTest, OverridingAndClearingLocalCallbacksPreservesLastCheckpoint) {
  auto save = [&](uint64_t tick) {
    return rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), tick);
  };
  ASSERT_EQ(save(0), ROCJITSU_STATUS_SUCCESS);
  auto *cu = source->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto check_override = [&](auto setter, auto handler) {
    const auto original = read_binary_file(checkpoint.path());
    setter(handler);
    EXPECT_EQ(save(1), ROCJITSU_STATUS_ERROR);
    EXPECT_EQ(read_binary_file(checkpoint.path()), original);
    setter(nullptr);
    EXPECT_EQ(save(2), ROCJITSU_STATUS_SUCCESS);
  };
  using Cu = amdgpu::ComputeUnitCore;
  check_override([&](Cu::TrapHandlerResolver cb) { cu->set_trap_handler_resolver(std::move(cb)); },
                 [](const amdgpu::Wavefront &) { return Cu::TrapHandlerConfig{}; });
  check_override([&](Cu::TrapAddressUpdater cb) { cu->set_trap_address_updater(std::move(cb)); },
                 [](const amdgpu::Wavefront &, bool, uint64_t, uint64_t) { return true; });
  check_override([&](Cu::SendmsgHandler cb) { cu->set_sendmsg_handler(std::move(cb)); },
                 [](amdgpu::Wavefront &, uint32_t) { return true; });
}

INSTANTIATE_TEST_SUITE_P(Gfx10, LocalGfx10CheckpointTest, testing::Values("rdna1", "rdna2"));

TEST(CApiTest, CheckpointRoundTrip) {
  // functional_dispatch_threads_config() pins "num_threads":1, which
  // rj_vm_step() requires; the restored VM inherits the saved count.
  const std::string json = functional_dispatch_threads_config(/*threads=*/2);
  rj_vm_t *raw_source = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw_source),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_source, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw_source, &rj_vm_destroy);
  ASSERT_EQ(source->soc->dispatch_threads(), 2u);

  constexpr uint64_t kCodeAddress = 0x1000;
  constexpr uint32_t kSEndpgm = 0xBF810000u;
  source->soc->memory()->write32(kCodeAddress, kSEndpgm);
  auto *source_cu = source->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(source_cu, nullptr);
  auto *source_wf = source_cu->dispatch_wf(0, kCodeAddress, source_cu->config().sgprs_per_wf,
                                           source_cu->config().vgprs_per_wf);
  ASSERT_NE(source_wf, nullptr);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-c-api-checkpoint-"));
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 42),
            ROCJITSU_STATUS_SUCCESS);

  rj_vm_t *raw_restored = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(checkpoint.path().c_str(), &raw_restored),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_restored, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(raw_restored, &rj_vm_destroy);

  auto *restored_cu = restored->soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(restored_cu, nullptr);
  ASSERT_EQ(restored_cu->num_wfs(), 1u);
  EXPECT_EQ(restored->soc->dispatch_threads(), 2u);
  EXPECT_TRUE(restored_cu->pool_driven());

  int active = 1;
  EXPECT_EQ(rj_vm_step(restored.get(), &active), ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(restored_cu->num_wfs(), 0u);
}

TEST(CApiTest, CheckpointRoundTripPreservesAutomaticFunctionalDispatch) {
  std::string json = functional_dispatch_threads_config(/*threads=*/0);
  json.replace(json.find("\"num_threads\":1"), std::string("\"num_threads\":1").size(),
               "\"num_threads\":0");
  // Two seven-CU XCDs can share a pool wider than either XCD alone.
  json.insert(json.find('{') + 1, R"("cpu_thread_budget":12,"thread_allocations":[
    {"num_threads":1,"cpu_dispatch_threads":1},
    {"num_threads":2,"cpu_dispatch_threads":11}],)");
  rj_vm_t *raw_source = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &raw_source),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_source, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw_source, &rj_vm_destroy);
  ASSERT_EQ(source->loaded.cpu_dispatch_threads, 0u);
  const uint32_t effective_threads = source->soc->dispatch_threads();
  ASSERT_EQ(effective_threads, 11u);
  ASSERT_EQ(source->engine_config.num_threads, 2u);

  test::ScopedTempFile checkpoint_file;
  ASSERT_TRUE(checkpoint_file.initialize("rocjitsu-auto-dispatch-checkpoint-"));
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint_file.path().c_str(), 42),
            ROCJITSU_STATUS_SUCCESS);

  auto bytes = read_binary_file(checkpoint_file.path());
  const auto *checkpoint = fb::GetSimulationCheckpoint(bytes.data());
  ASSERT_NE(checkpoint, nullptr);
  ASSERT_NE(checkpoint->config(), nullptr);
  EXPECT_TRUE(flatbuffers::IsFieldPresent(checkpoint->config(),
                                          fb::SimulationConfig::VT_CPU_DISPATCH_THREADS));
  EXPECT_EQ(checkpoint->config()->cpu_dispatch_threads(), 0u);
  EXPECT_EQ(checkpoint->config()->cpu_thread_budget(), 12u);
  EXPECT_EQ(checkpoint->config()->num_threads(), 0u);
  ASSERT_NE(checkpoint->config()->thread_allocations(), nullptr);
  EXPECT_EQ(checkpoint->config()->thread_allocations()->size(), 2u);

  // The checkpoint retains the automatic request rather than freezing the
  // source host's effective width. The legacy dispatch-only override must
  // still honor a smaller host or cap independently of the restored table.
  {
    config::LoadedConfig restored_for_host;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored_for_host));
    ASSERT_EQ(restored_for_host.cpu_dispatch_threads, 0u);
    restored_for_host.override_cpu_dispatch_threads(/*hardware_threads=*/2);
    ASSERT_NE(restored_for_host.soc(), nullptr);
    EXPECT_EQ(restored_for_host.soc()->dispatch_threads(), 2u);
  }
  {
    config::LoadedConfig restored_for_cap;
    ASSERT_TRUE(test::restore_valid_checkpoint(checkpoint_file.path(), restored_for_cap));
    ASSERT_EQ(restored_for_cap.cpu_dispatch_threads, 0u);
    restored_for_cap.override_cpu_dispatch_threads(/*hardware_threads=*/128,
                                                   /*automatic_thread_cap=*/5);
    ASSERT_NE(restored_for_cap.soc(), nullptr);
    EXPECT_EQ(restored_for_cap.soc()->dispatch_threads(), 5u);
  }

  rj_vm_t *raw_restored = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(checkpoint_file.path().c_str(), &raw_restored),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_restored, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(raw_restored, &rj_vm_destroy);
  EXPECT_EQ(restored->loaded.cpu_dispatch_threads, 0u);
  EXPECT_EQ(restored->engine_config.num_threads, 2u);
  EXPECT_EQ(restored->soc->dispatch_threads(), effective_threads);
}

TEST(CApiTest, CheckpointRoundTripPreservesFunctionalDispatchControls) {
  const char *json = R"({
    "config_version": 1,
    "max_ticks":10000,"num_threads":1,"exec_mode":"functional",
    "cpu_dispatch_threads":5,
    "vm":{"arch":"cdna3"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd[0:2]","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:3]","type":"compute_unit","config":[
            {"key":"num_wf_slots","value":"10"},
            {"key":"sgprs_per_wf","value":"104"},
            {"key":"vgprs_per_wf","value":"256"},
            {"key":"lds_size_kb","value":"64"},
            {"key":"functional_quantum","value":"37"}
          ]}
        ]}
      ]}
    ]}}})";

  test::ScopedTempFile source_config;
  ASSERT_TRUE(write_temp_config(source_config, json));
  rj_vm_t *raw_source = nullptr;
  ASSERT_EQ(rj_vm_create(source_config.path().c_str(), RJ_VM_MODE_DEFAULT, &raw_source),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_source, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw_source, &rj_vm_destroy);

  EXPECT_EQ(source->soc->dispatch_threads(), 5u);
  EXPECT_EQ(source->soc->xcd(0)->shader_engine(0)->compute_unit(0)->config().functional_quantum,
            37u);

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-c-api-checkpoint-controls-"));
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), checkpoint.path().c_str(), 42),
            ROCJITSU_STATUS_SUCCESS);

  rj_vm_t *raw_restored = nullptr;
  ASSERT_EQ(rj_vm_restore_checkpoint(checkpoint.path().c_str(), &raw_restored),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_restored, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> restored(raw_restored, &rj_vm_destroy);

  EXPECT_EQ(restored->soc->dispatch_threads(), 5u);
  EXPECT_EQ(restored->soc->xcd(0)->shader_engine(0)->compute_unit(0)->config().functional_quantum,
            37u);
}

TEST(CApiTest, RejectsMalformedCheckpoints) {
  test::ScopedTempFile junk;
  ASSERT_TRUE(junk.initialize("rocjitsu-junk-checkpoint-"));
  ASSERT_TRUE(junk.write(std::string(512, static_cast<char>(0xA5))));

  rj_vm_t *restored = nullptr;
  testing::internal::CaptureStderr();
  const auto status = rj_vm_restore_checkpoint(junk.path().c_str(), &restored);
  const std::string warning = testing::internal::GetCapturedStderr();
  EXPECT_EQ(status, ROCJITSU_STATUS_INVALID_FILE);
  EXPECT_THAT(warning, testing::HasSubstr("Invalid checkpoint format: " + junk.path()));
  EXPECT_EQ(restored, nullptr);

  rj_vm_t *raw_source = nullptr;
  ASSERT_EQ(rj_vm_create((CONFIG_DIR_PATH + "/gfx942_cdna3.json").c_str(), RJ_VM_MODE_DEFAULT,
                         &raw_source),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(raw_source, nullptr);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> source(raw_source, &rj_vm_destroy);

  test::ScopedTempFile valid;
  ASSERT_TRUE(valid.initialize("rocjitsu-valid-checkpoint-"));
  ASSERT_EQ(rj_vm_save_checkpoint(source.get(), valid.path().c_str(), 42), ROCJITSU_STATUS_SUCCESS);
  std::ifstream input(valid.path(), std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  ASSERT_GT(bytes.size(), 8u);
  bytes.resize(bytes.size() / 2);

  test::ScopedTempFile truncated;
  ASSERT_TRUE(truncated.initialize("rocjitsu-truncated-checkpoint-"));
  ASSERT_TRUE(truncated.write(bytes));
  EXPECT_EQ(rj_vm_restore_checkpoint(truncated.path().c_str(), &restored),
            ROCJITSU_STATUS_INVALID_FILE);
  EXPECT_EQ(restored, nullptr);
}

TEST(CApiTest, MissingConfigFileReturnsInvalidFile) {
  test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rocjitsu-c-api-missing-config-"));
  const std::string path = directory.path() + "/missing.json";
  rj_vm_t *handle = nullptr;
  EXPECT_EQ(rj_vm_create(path.c_str(), RJ_VM_MODE_DEFAULT, &handle), ROCJITSU_STATUS_INVALID_FILE);
  EXPECT_EQ(handle, nullptr);
}

TEST(CApiTest, InvalidConfigsReturnEntryPointSpecificStatus) {
  for (const std::string &json :
       {std::string("{"), std::string("{}"),
        link_expression_config(R"json({"pattern":"src -> dst","where_expr":"missing"})json"),
        std::string(R"json({"config_version":1,"vm":{"arch":"cdna3"},"topology":{
             "root":{"name":"soc","type":"soc","children":[
               {"name":"part[0:18446744073709551616]","type":"composite"}]}}})json")}) {
    SCOPED_TRACE(json);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-c-api-invalid-config-"));
    ASSERT_TRUE(file.write(json));
    rj_vm_t *file_handle = nullptr;
    EXPECT_EQ(rj_vm_create(file.path().c_str(), RJ_VM_MODE_DEFAULT, &file_handle),
              ROCJITSU_STATUS_INVALID_FILE);
    EXPECT_EQ(file_handle, nullptr);

    rj_vm_t *string_handle = nullptr;
    EXPECT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &string_handle),
              ROCJITSU_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(string_handle, nullptr);
  }
}

TEST(CApiTest, InvalidArguments) {
  rj_vm_t *handle = nullptr;
  EXPECT_EQ(rj_vm_create_from_string(nullptr, RJ_VM_MODE_DEFAULT, &handle),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(rj_vm_step(nullptr, nullptr), ROCJITSU_STATUS_INVALID_ARGUMENT);
}

TEST(ConfigTestUtilTest, FileAndStringHelpersPreserveHostWidthSelection) {
  std::string json = functional_dispatch_threads_config(0);
  json.insert(json.find('{') + 1, R"(
    "thread_allocations":[
      {"num_threads":1,"cpu_dispatch_threads":1},
      {"num_threads":1,"cpu_dispatch_threads":4}
    ],)");
  test::ScopedTempFile file;
  ASSERT_TRUE(write_temp_config(file, json));
  util::StringDiagnostic diagnostic;
  const auto settings = config::load_execution_thread_settings_from_string(json, kEmbeddedSchema,
                                                                           diagnostic.emitter());
  ASSERT_TRUE(settings.succeeded()) << diagnostic.message();

  for (const auto width :
       {std::optional<uint32_t>{}, std::optional<uint32_t>{0}, std::optional<uint32_t>{4}}) {
    SCOPED_TRACE(width ? std::to_string(*width) : "automatic");
    config::ExecutionThreadAllocation expected;
    ASSERT_TRUE(test::resolve_valid_execution_threads(
        expected, settings.value(), width.value_or(amdgpu::available_host_threads())));
    config::LoadedConfig from_file;
    config::LoadedConfig from_string;
    ASSERT_TRUE(test::load_valid_config(file.path(), from_file, width));
    ASSERT_TRUE(test::load_valid_config_from_string(json, from_string, width));
    for (const auto *loaded : {&from_file, &from_string}) {
      ASSERT_NE(loaded->build_result.root, nullptr);
      EXPECT_EQ(loaded->execution_threads.engines, expected.engines);
      EXPECT_EQ(loaded->execution_threads.dispatch, expected.dispatch);
      EXPECT_EQ(loaded->execution_threads.helpers, expected.helpers);
    }
    if (width) {
      EXPECT_EQ(from_file.execution_threads.dispatch, std::vector<uint32_t>{*width ? 4u : 1u});
    }
  }
}

TEST(ConfigTestUtilTest, FailurePreservesLoadedOutputAndDiagnostic) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(functional_dispatch_threads_config(7), loaded));
  const auto *root = loaded.build_result.root.get();
  const auto threads = loaded.execution_threads.dispatch;
  const auto engine_threads = loaded.engine_config.num_threads;
  const auto target = loaded.target;
  test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rocjitsu-test-config-missing-"));
  const std::string missing_path = directory.path() + "/missing.json";
  test::ScopedTempFile malformed_file;
  ASSERT_TRUE(write_temp_config(malformed_file, "{"));

  const auto missing = test::load_valid_config(missing_path, loaded);
  EXPECT_FALSE(missing);
  EXPECT_EQ(std::string(missing.message()), "Cannot open file: " + missing_path);
  EXPECT_EQ(loaded.build_result.root.get(), root);

  const auto malformed_string = test::load_valid_config_from_string("{", loaded);
  EXPECT_FALSE(malformed_string);
  EXPECT_THAT(malformed_string.message(), testing::HasSubstr("Failed to parse JSON config:"));
  EXPECT_EQ(loaded.build_result.root.get(), root);

  const auto malformed_path = test::load_valid_config(malformed_file.path(), loaded);
  EXPECT_FALSE(malformed_path);
  EXPECT_EQ(std::string(malformed_path.message()), malformed_string.message());
  EXPECT_EQ(loaded.build_result.root.get(), root);
  EXPECT_EQ(loaded.execution_threads.dispatch, threads);
  EXPECT_EQ(loaded.engine_config.num_threads, engine_threads);
  EXPECT_EQ(loaded.target, target);
}
} // namespace
