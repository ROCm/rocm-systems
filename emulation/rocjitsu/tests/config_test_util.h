// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "embedded_schema.h"
#include "rocjitsu/config/checkpoint.h"
#include "rocjitsu/config/config_loader.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace rocjitsu::test {

struct TwoCuLimits {
  std::array<uint32_t, 2> sgprs = {104, 104};
  std::array<uint32_t, 2> vgprs = {256, 256};
  std::array<uint32_t, 2> lds_kib = {64, 64};
  std::array<uint32_t, 2> slots = {10, 10};
};

/// A shader engine with two independently configured CUs.
inline std::string two_cu_config(const TwoCuLimits &limits, std::string_view mode = "functional",
                                 std::string_view arch = "cdna3") {
  const auto cu = [&](size_t i) {
    return std::format(R"({{"name":"cu{}","type":"compute_unit","config":[
      {{"key":"sgprs_per_wf","value":"{}"}},{{"key":"vgprs_per_wf","value":"{}"}},
      {{"key":"lds_size_kb","value":"{}"}},{{"key":"num_wf_slots","value":"{}"}}]}})",
                       i, limits.sgprs[i], limits.vgprs[i], limits.lds_kib[i], limits.slots[i]);
  };
  return R"({"config_version":3,"max_ticks":100000,"num_threads":1,"exec_mode":")" +
         std::string(mode) + R"(","vm":{"arch":")" + std::string(arch) + R"("},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},{"name":"xcd0","type":"xcd","children":[
      {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
      {"name":"se0","type":"shader_engine","children":[)" +
         cu(0) + "," + cu(1) + R"(]}]}]},
    "links":[{"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},
             {"src":"xcd0.cp.req_1","dst":"xcd0.se0.cu1.cpl","latency":1,"weight":2},
             {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10},
             {"src":"xcd0.se0.cu1.req","dst":"xcd0.l2.cpl_1","latency":1,"weight":10}]}})";
}

/// Resolve expected-valid settings, preserving output on failure.
/// Call with ASSERT_TRUE before consuming output.
[[nodiscard]] inline testing::AssertionResult
resolve_valid_execution_threads(config::ExecutionThreadAllocation &output,
                                const config::ExecutionThreadSettings &settings,
                                uint32_t host_threads) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<config::ExecutionThreadAllocation> result =
      settings.resolve(host_threads, diagnostic.emitter());
  if (result.failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  output = std::move(result).value();
  return testing::AssertionSuccess();
}

/// Restore an expected-valid checkpoint, preserving the caller's output on failure.
/// Call with ASSERT_TRUE so a failure stops the consuming test or fixture.
[[nodiscard]] inline testing::AssertionResult
restore_valid_checkpoint(const std::string &path, config::LoadedConfig &output) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<config::LoadedConfig> result =
      config::restore_checkpoint(path, diagnostic.emitter());
  if (result.failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  output = std::move(result).value();
  return testing::AssertionSuccess();
}

/// Load an expected-valid config, preserving the caller's output on failure.
/// Call with ASSERT_TRUE so a failure stops the consuming test or fixture.
/// Omitting host_threads selects the loader's automatic host-affinity policy.
[[nodiscard]] inline testing::AssertionResult
load_valid_config(const std::string &path, config::LoadedConfig &output,
                  std::optional<uint32_t> host_threads = std::nullopt) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<config::LoadedConfig> result =
      host_threads ? config::load_config(path, kEmbeddedSchema, diagnostic.emitter(), *host_threads)
                   : config::load_config(path, kEmbeddedSchema, diagnostic.emitter());
  if (result.failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  output = std::move(result).value();
  return testing::AssertionSuccess();
}

/// Select a node when a shipped system config describes more than one host.
[[nodiscard]] inline testing::AssertionResult
load_valid_config_for_node(const std::string &path, config::LoadedConfig &output,
                           std::string_view node_id,
                           std::optional<uint32_t> host_threads = std::nullopt) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<config::LoadedConfig> result =
      host_threads
          ? config::load_config_for_node(path, kEmbeddedSchema, node_id, diagnostic.emitter(),
                                         *host_threads)
          : config::load_config_for_node(path, kEmbeddedSchema, node_id, diagnostic.emitter());
  if (result.failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  output = std::move(result).value();
  return testing::AssertionSuccess();
}

/// String variant with the same output and host-width semantics as the file helper.
[[nodiscard]] inline testing::AssertionResult
load_valid_config_from_string(const std::string &json, config::LoadedConfig &output,
                              std::optional<uint32_t> host_threads = std::nullopt) {
  util::StringDiagnostic diagnostic;
  util::FailureOr<config::LoadedConfig> result =
      host_threads ? config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter(),
                                                     *host_threads)
                   : config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter());
  if (result.failed()) {
    return testing::AssertionFailure() << diagnostic.message();
  }
  output = std::move(result).value();
  return testing::AssertionSuccess();
}

} // namespace rocjitsu::test
