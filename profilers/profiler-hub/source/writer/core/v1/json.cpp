// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/v1/json.hpp"

#include <profiler-hub/cpp/writer/v1/writer_types.hpp>

#include <nlohmann/json.hpp>

#include <optional>
#include <string_view>

namespace profiler_hub::writer::v1
{

namespace
{

using json_t = nlohmann::json;

bool
has_text(std::string_view text) noexcept
{
    return !text.empty();
}

bool
has_text(const std::optional<std::string_view>& text) noexcept
{
    return text.has_value() && !text->empty();
}

/** Invalid UTF-8 is replaced: one odd byte in a name must not cost the whole record. */
std::string
dump(const json_t& json)
{
    constexpr int one_line = -1;
    return json.dump(one_line, ' ', false, json_t::error_handler_t::replace);
}

json_t
to_json(const writer_types::v1::address_range_info_t& addr_range)
{
    json_t j;
    j["address_base"] = addr_range.address_base;
    j["address_low"]  = addr_range.address_low;
    j["address_high"] = addr_range.address_high;
    if(has_text(addr_range.extdata))
    {
        j["extdata"] = std::string(addr_range.extdata);
    }
    return j;
}

json_t
to_json(const writer_types::v1::program_counter_info_t& pc_info)
{
    json_t j;
    if(has_text(pc_info.function))
    {
        j["function"] = std::string(pc_info.function.value());
    }
    if(has_text(pc_info.filename))
    {
        j["filename"] = std::string(pc_info.filename.value());
    }
    if(pc_info.line_number.has_value())
    {
        j["line_number"] = pc_info.line_number.value();
    }
    if(has_text(pc_info.extdata))
    {
        j["extdata"] = std::string(pc_info.extdata);
    }
    return j;
}

json_t
to_json(const writer_types::v1::stack_frame_t& frame)
{
    json_t j;
    if(frame.program_counter.has_value())
    {
        j["program_counter"] = to_json(frame.program_counter.value());
    }
    if(frame.address_range.has_value())
    {
        j["address_range"] = to_json(frame.address_range.value());
    }
    if(has_text(frame.extdata))
    {
        j["extdata"] = std::string(frame.extdata);
    }
    return j;
}

json_t
to_json(const writer_types::v1::source_code_info_t& source_code)
{
    json_t j;
    if(has_text(source_code.filename))
    {
        j["filename"] = std::string(source_code.filename.value());
    }
    if(source_code.starting_line_number.has_value())
    {
        j["starting_line_number"] = source_code.starting_line_number.value();
    }
    if(!source_code.source_code_lines.empty())
    {
        json_t lines = json_t::array();
        for(const auto& line : source_code.source_code_lines)
        {
            if(!line.empty())
            {
                lines.push_back(std::string(line));
            }
        }
        if(!lines.empty())
        {
            j["source_code_lines"] = lines;
        }
    }
    if(!source_code.assembly_instruction_lines.empty())
    {
        json_t asm_lines = json_t::array();
        for(const auto& line : source_code.assembly_instruction_lines)
        {
            if(!line.empty())
            {
                asm_lines.push_back(std::string(line));
            }
        }
        if(!asm_lines.empty())
        {
            j["assembly_instruction_lines"] = asm_lines;
        }
    }
    if(has_text(source_code.extdata))
    {
        j["extdata"] = std::string(source_code.extdata);
    }
    return j;
}

json_t
to_json(const writer_types::v1::line_info_entry_t& line_info)
{
    json_t j;
    if(line_info.source_code.has_value())
    {
        j["source_code"] = to_json(line_info.source_code.value());
    }
    if(line_info.program_counter.has_value())
    {
        j["program_counter"] = to_json(line_info.program_counter.value());
    }
    if(line_info.address_range.has_value())
    {
        j["address_range"] = to_json(line_info.address_range.value());
    }
    return j;
}

}  // namespace

std::string_view
json_or_empty(std::string_view text) noexcept
{
    return text.empty() ? writer_types::v1::empty_json : text;
}

std::string
serialize_call_stack(const writer_types::v1::call_stack_t& call_stack)
{
    if(call_stack.empty())
    {
        return "{}";
    }

    json_t j;
    json_t frames = json_t::array();

    for(const auto& frame : call_stack)
    {
        frames.push_back(to_json(frame));
    }

    j["frames"] = frames;
    return dump(j);
}

std::string
serialize_source_context(const writer_types::v1::source_context_list_t& line_info_list)
{
    if(line_info_list.empty())
    {
        return "{}";
    }

    json_t j;
    json_t entries = json_t::array();

    for(const auto& entry : line_info_list)
    {
        entries.push_back(to_json(entry));
    }

    j["entries"] = entries;
    return dump(j);
}

}  // namespace profiler_hub::writer::v1
