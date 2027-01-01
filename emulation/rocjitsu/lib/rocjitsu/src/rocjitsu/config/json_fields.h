// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file json_fields.h
/// @brief Text-preserving field access shared by configuration parsing and launch overrides.
#pragma once

#include "rocjitsu/result.h"
#include "util/diagnostic.h"

#include <array>
#include <span>
#include <string>
#include <string_view>

namespace rocjitsu::config {

inline constexpr std::array<std::string_view, 4> kPluginOwnedTopLevelFields{
    "plugins", "require_all_plugins", "required_plugins", "sinks"};

/// Diagnose a reserved arithmetic key in a component declaration or override.
[[nodiscard]] Result validate_component_key(std::string_view key,
                                            const util::DiagnosticEmitter &emit_error);

/// Reject arithmetic settings outside the global policy in a parsed simulator document.
[[nodiscard]] Result validate_arithmetic_scope(std::string_view json,
                                               const util::DiagnosticEmitter &emit_error);

/// @brief Return a top-level field's original JSON value, or an empty string when absent.
[[nodiscard]] FailureOr<std::string>
json_top_level_field(std::string_view json, std::string_view field,
                     const util::DiagnosticEmitter &emit_error = {});

/// @brief Replace or insert a top-level field, preserving unrelated config text.
[[nodiscard]] FailureOr<std::string> set_top_level_field(std::string_view json,
                                                         std::string_view field,
                                                         std::string_view value,
                                                         const util::DiagnosticEmitter &emit_error);

/// @brief Return a copy of the root object without selected top-level fields.
[[nodiscard]] FailureOr<std::string>
json_without_top_level_fields(std::string_view json, std::span<const std::string_view> fields,
                              const util::DiagnosticEmitter &emit_error = {});

} // namespace rocjitsu::config
