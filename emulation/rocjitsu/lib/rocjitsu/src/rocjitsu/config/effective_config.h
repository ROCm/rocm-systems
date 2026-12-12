// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file effective_config.h
/// @brief Per-launch simulation-config overrides that leave the source file untouched.

#ifndef ROCJITSU_CONFIG_EFFECTIVE_CONFIG_H_
#define ROCJITSU_CONFIG_EFFECTIVE_CONFIG_H_

#include "rocjitsu/config/config_common.h"
#include "rocjitsu/result.h"
#include "util/diagnostic.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu {
namespace config {

/// @brief Name of the effective config written inside an invocation runtime directory.
inline constexpr char kEffectiveConfigName[] = "effective_config.json";

/// @brief Per-launch setting for all components of one topology type.
struct ComponentConfigOverride {
  std::string type;
  std::string key;
  std::string value;
};

/// @brief Parse TYPE:KEY=VALUE[,KEY=VALUE...]. Values can be empty.
FailureOr<std::vector<ComponentConfigOverride>>
parse_component_config(std::string_view text, util::DiagnosticEmitter emit_error);

/// @brief Per-launch config overrides; unset fields preserve the source settings.
struct LaunchOverrides {
  std::optional<std::string> exec_mode = std::nullopt;
  std::optional<uint32_t> gpus_per_node = std::nullopt;
  std::vector<std::string> plugins = {};
  std::optional<uint32_t> cpu_thread_budget = std::nullopt;
  std::optional<WaitChecking> wait_checking = std::nullopt;
  std::optional<amdgpu::ArithmeticSemantics> arithmetic_semantics = std::nullopt;
  std::optional<uint32_t> num_threads = std::nullopt;
  std::optional<uint32_t> cpu_dispatch_threads = std::nullopt;
  std::optional<int32_t> async_helper_threads = std::nullopt;
  std::string local_node = {};
  std::vector<ComponentConfigOverride> component_config = {};

  bool empty() const {
    return !exec_mode && !gpus_per_node && plugins.empty() && !cpu_thread_budget &&
           !wait_checking && !arithmetic_semantics && !num_threads && !cpu_dispatch_threads &&
           !async_helper_threads && local_node.empty() && component_config.empty();
  }
};

/// @brief Return @p json with its top-level `cpu_thread_budget` set to @p budget.
///
/// @details Gives one launch its own ceiling without rewriting the input file or
/// setting process-wide state, so simulations built from other configs in the same
/// process keep the budgets their own configs ask for. The field is replaced where
/// it already appears and inserted otherwise; all other text is preserved verbatim.
/// Failure means @p json is not a simulation-config object, or the rewritten document
/// does not parse back with @p budget. The reason is emitted through @p emit_error.
[[nodiscard]] FailureOr<std::string>
json_with_cpu_thread_budget(std::string_view json, uint32_t budget,
                            const util::DiagnosticEmitter &emit_error = {});

/// @brief Apply launch overrides while preserving unrelated config text.
[[nodiscard]] FailureOr<std::string>
json_with_launch_overrides(std::string_view json, const LaunchOverrides &overrides,
                           const util::DiagnosticEmitter &emit_error = {});

/// @brief Return whether @p json requires any execution plugin to load.
///
/// @details This is true when required_plugins is nonempty, or when
/// require_all_plugins is true and the config has at least one configured
/// plugin. Failure means the plugin policy fields are malformed.
[[nodiscard]] FailureOr<bool>
json_requires_execution_plugins(std::string_view json,
                                const util::DiagnosticEmitter &emit_error = {});

/// @brief Return @p json with a validated per-launch local node selector.
/// @details Escapes arbitrary node IDs as JSON strings and rejects an unknown
/// node or a selector that disagrees with the source config before launch.
/// Invalid graphs and selectors return failure with one diagnostic through
/// @p emit_error. No rewritten document is returned on failure.
[[nodiscard]] FailureOr<std::string>
json_with_local_node(std::string_view json, std::string_view node_id,
                     const util::DiagnosticEmitter &emit_error = {});

/// @brief Write the effective config for one invocation and return its path.
///
/// @details The copy is placed in the invocation runtime directory next to the
/// config-path handoff an exec'd workload already reads, so it is reclaimed by the
/// same cleanup and never lands beside a config file the launcher does not own.
/// Failure means the source cannot be read, the overrides cannot be applied, or the
/// copy cannot be written. The reason is emitted through @p emit_error.
[[nodiscard]] FailureOr<std::string>
write_effective_config(const std::string &source_path, const LaunchOverrides &overrides,
                       const std::filesystem::path &invocation_runtime_dir,
                       const util::DiagnosticEmitter &emit_error = {});

/// @brief Publish one launch copy containing both optional overrides.
[[nodiscard]] FailureOr<std::string>
write_effective_config(const std::string &source_path, std::optional<uint32_t> budget,
                       std::string_view node_id, pid_t pid,
                       const util::DiagnosticEmitter &emit_error = {});

} // namespace config
} // namespace rocjitsu

#endif // ROCJITSU_CONFIG_EFFECTIVE_CONFIG_H_
