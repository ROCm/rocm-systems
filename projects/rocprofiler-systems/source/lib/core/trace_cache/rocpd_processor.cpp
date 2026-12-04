// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/profiler_hub_types.hpp"
#include "core/trace_cache/rocpd_processor_impl.hpp"
#include "logger/debug.hpp"

#include <profiler-hub/cpp/writer.hpp>

#include <filesystem>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rocprofsys::trace_cache
{
namespace rocpd_detail
{

const agent&
get_pmc_agent(const agent_manager& agents, const info::pmc& pmc_info)
{
    switch(pmc_info.type)
    {
        case agent_type::cpu:
        case agent_type::gpu:
            return agents.get_agent_by_type_index(pmc_info.agent_type_index,
                                                  pmc_info.type);
        case agent_type::nic:
            return agents.get_agent_by_id(pmc_info.agent_type_index, pmc_info.type);
        default:
            throw std::logic_error(fmt::format("agent_type {} not handled",
                                               static_cast<int>(pmc_info.type)));
    }
}

std::string
add_output_info_to_extdata(std::string_view extdata, const std::string& output_path)
{
    auto json = nlohmann::json::parse(extdata, nullptr, /*allow_exceptions=*/false);
    if(json.is_discarded() || !json.is_object())
    {
        if(!extdata.empty())
        {
            LOG_WARNING("Process extdata is not a valid JSON object; it will be "
                        "replaced with an empty JSON object. Original extdata: {}",
                        extdata);
        }
        json = nlohmann::json::object();
    }
    const auto path     = std::filesystem::path{ output_path };
    json["output_path"] = path.parent_path().string();
    json["output_file"] = path.filename().string();
    return json.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

}  // namespace rocpd_detail

template class rocpd_processor_t<::profiler_hub::writer_t, profiler_hub_types>;

}  // namespace rocprofsys::trace_cache
