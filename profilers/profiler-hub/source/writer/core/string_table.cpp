// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/string_table.hpp"

#include "debug.hpp"

#include <fmt/format.h>

#include <stdexcept>

namespace profiler_hub::writer
{

void
require_not_empty(std::string_view text, std::string_view name)
{
    if(text.empty())
    {
        throw std::invalid_argument(fmt::format("The {} must not be empty", name));
    }
}

void
require_not_empty(const std::optional<std::string_view>& text, std::string_view name)
{
    if(text.has_value()) require_not_empty(*text, name);
}

row_id_t
intern(writer_state_t& state, std::string_view text)
{
    require_not_empty(text, "string");
    if(const auto known = state.strings().find(text)) return *known;

    const auto id = state.next_id<string_row_t>();
    state.storage().insert(string_row_t{ .id = id, .string = text });
    state.strings().add(text, id);
    return id;
}

std::optional<row_id_t>
intern(writer_state_t& state, const std::optional<std::string_view>& text)
{
    if(!text.has_value()) return std::nullopt;
    return intern(state, *text);
}

void
record_string(writer_state_t& state, std::string_view text)
{
    if(state.strings().find(text).has_value())
    {
        LOG_WARNING("String already registered: {}", text);
        return;
    }
    static_cast<void>(intern(state, text));
}

}  // namespace profiler_hub::writer
