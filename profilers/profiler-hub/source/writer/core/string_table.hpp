// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/core/writer_state.hpp"
#include "writer/interfaces/rows.hpp"

#include <optional>
#include <string_view>

namespace profiler_hub::writer
{

/** Throws std::invalid_argument when `text` is empty. `name` is used in the message. */
void
require_not_empty(std::string_view text, std::string_view name);

/** Like above for a text that may be left out. */
void
require_not_empty(const std::optional<std::string_view>& text, std::string_view name);

/** Row id of a string. Stores the string on first use. It must not be empty. */
[[nodiscard]] row_id_t
intern(writer_state_t& state, std::string_view text);

/** Like above for a text that may be left out. */
[[nodiscard]] std::optional<row_id_t>
intern(writer_state_t& state, const std::optional<std::string_view>& text);

/** Stores a string the client registers. Doing so again is a warning. */
void
record_string(writer_state_t& state, std::string_view text);

}  // namespace profiler_hub::writer
