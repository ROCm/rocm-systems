// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "packet_golden_att_json.hpp"

#include "packet_golden_json.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace aqlprofile
{
namespace packet_dump
{
namespace
{
using ordered_json = nlohmann::ordered_json;

std::string_view
parameter_name(uint32_t name)
{
    switch(name)
    {
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_COMPUTE_UNIT_TARGET";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_VM_ID_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_MASK:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_TOKEN_MASK:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_TOKEN_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_TOKEN_MASK2:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_TOKEN_MASK2";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SE_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SAMPLE_RATE:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SAMPLE_RATE";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_K_CONCURRENT:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_K_CONCURRENT";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_SIMD_SELECTION";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_OCCUPANCY_MODE";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_ATT_BUFFER_SIZE";
        case AQLPROFILE_ATT_PARAMETER_NAME_BUFFER_SIZE_HIGH:
            return "AQLPROFILE_ATT_PARAMETER_NAME_BUFFER_SIZE_HIGH";
        case AQLPROFILE_ATT_PARAMETER_NAME_RT_TIMESTAMP:
            return "AQLPROFILE_ATT_PARAMETER_NAME_RT_TIMESTAMP";
        case AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS:
            return "AQLPROFILE_ATT_PARAMETER_NAME_NUM_BUFFERS";
        case AQLPROFILE_ATT_PARAMETER_NAME_EXEC_MASK_TRACE:
            return "AQLPROFILE_ATT_PARAMETER_NAME_EXEC_MASK_TRACE";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_MASK:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_MASK";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_CTRL:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_CTRL";
        case HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_NAME:
            return "HSA_VEN_AMD_AQLPROFILE_PARAMETER_NAME_PERFCOUNTER_NAME";
        default: break;
    }
    throw std::runtime_error{"unknown ATT parameter name " + std::to_string(name)};
}

ordered_json
att_request_json(const std::vector<aqlprofile_att_parameter_t>& parameters)
{
    auto request_parameters = ordered_json::array();
    for(const auto& parameter : parameters)
    {
        const auto name = static_cast<uint32_t>(parameter.parameter_name);
        request_parameters.push_back({
            {"name", {{"name", parameter_name(name)}, {"value", name}}},
            {"value", hex_dword(parameter.value)},
        });
    }
    return {{"parameters", std::move(request_parameters)}};
}

ordered_json
att_response_json(const att_packet_streams& streams)
{
    return {
        {"allocations", allocations_json(streams.allocations)},
        {"memory_copies", memory_copies_json(streams.memory_copies, streams.allocations)},
        {"start", phase_json(streams.start, streams.aql.start_packet, streams.command_base)},
        {"stop", phase_json(streams.stop, streams.aql.stop_packet, streams.command_base)},
    };
}
}  // namespace

ordered_json
make_att_json_document(const std::string& gfx)
{
    return {
        {"format_version", 1},
        {"gfx", gfx},
        {"topology", "../" + gfx + "_ip_discovery.json"},
        {"byte_order", "little-endian"},
        {"att", ordered_json::array()},
    };
}

void
append_att_json(ordered_json&                                  document,
                const std::string&                             case_name,
                const std::vector<aqlprofile_att_parameter_t>& parameters,
                const att_packet_streams&                      streams)
{
    for(const auto& existing : document.at("att"))
        if(existing.at("name") == case_name)
            throw std::runtime_error{"duplicate ATT case name " + case_name};

    document["att"].push_back({
        {"name", case_name},
        {"request", att_request_json(parameters)},
        {"response", att_response_json(streams)},
    });
}

void
write_att_json(const std::filesystem::path& path, const ordered_json& document)
{
    if(document.at("att").empty()) throw std::runtime_error{"ATT dump contains no cases"};
    write_json(path, document);
}

}  // namespace packet_dump
}  // namespace aqlprofile
