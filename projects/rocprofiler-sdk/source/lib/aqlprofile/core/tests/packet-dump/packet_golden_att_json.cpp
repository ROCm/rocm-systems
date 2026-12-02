// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "packet_golden_att_json.hpp"

#include "packet_golden_json.hpp"

#include <stdexcept>

namespace aqlprofile
{
namespace packet_dump
{
namespace
{
using ordered_json = nlohmann::ordered_json;

ordered_json
att_request_json(const std::vector<aqlprofile_att_parameter_t>& parameters)
{
    if(!parameters.empty())
        throw std::runtime_error{"ATT parameter serialization is not implemented"};
    return {{"parameters", ordered_json::array()}};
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
        {"command_base", nullptr},
        {"att", ordered_json::array()},
    };
}

void
append_att_json(ordered_json&                                  document,
                const std::vector<aqlprofile_att_parameter_t>& parameters,
                const att_packet_streams&                      streams)
{
    const auto command_base = hex_address(streams.command_base);
    if(document.at("command_base").is_null())
        document["command_base"] = command_base;
    else if(document.at("command_base") != command_base)
        throw std::runtime_error{"ATT command allocation base changed within one dump document"};

    document["att"].push_back({
        {"request", att_request_json(parameters)},
        {"response", att_response_json(streams)},
    });
}

void
write_att_json(const std::filesystem::path& path, const ordered_json& document)
{
    if(!document.at("att").empty() && document.at("command_base").is_null())
        throw std::runtime_error{"ATT dump command base was not recorded"};
    write_json(path, document);
}

}  // namespace packet_dump
}  // namespace aqlprofile
