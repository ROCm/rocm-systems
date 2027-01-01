// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "packet_golden_att_json.hpp"

#include "packet_golden_json.hpp"

#include <stdexcept>
#include <string>
#include <optional>
#include <string_view>
#include <utility>

namespace aqlprofile
{
namespace packet_dump
{
namespace
{
using ordered_json = nlohmann::ordered_json;

std::optional<std::string_view>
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
    return std::nullopt;
}

ordered_json
att_request_json(const std::vector<aqlprofile_att_parameter_t>& parameters)
{
    auto request_parameters = ordered_json::array();
    for(const auto& parameter : parameters)
    {
        const auto   name    = static_cast<uint32_t>(parameter.parameter_name);
        const auto   known   = parameter_name(name);
        ordered_json name_id = {{"name", nullptr}, {"value", name}};
        if(known) name_id["name"] = *known;
        request_parameters.push_back({
            {"name", std::move(name_id)},
            {"value", hex_dword(parameter.value)},
        });
    }
    return {{"parameters", std::move(request_parameters)}};
}

ordered_json
status_json(hsa_status_t status)
{
    std::string_view name{};
    switch(status)
    {
        case HSA_STATUS_SUCCESS: name = "HSA_STATUS_SUCCESS"; break;
        case HSA_STATUS_ERROR: name = "HSA_STATUS_ERROR"; break;
        case HSA_STATUS_ERROR_INVALID_ARGUMENT: name = "HSA_STATUS_ERROR_INVALID_ARGUMENT"; break;
        case HSA_STATUS_ERROR_OUT_OF_RESOURCES: name = "HSA_STATUS_ERROR_OUT_OF_RESOURCES"; break;
        default:
            throw std::runtime_error{"unexpected HSA status " +
                                     std::to_string(static_cast<int>(status))};
    }
    return {{"name", name}, {"value", static_cast<int>(status)}};
}

// IB targets name their allocation. Only START/STOP keep align_bytes: aqlprofile aligns those
// sections inside the command allocation, while every other IB starts its own allocation.
ordered_json
att_phase_json(const std::vector<uint8_t>&         stream,
               const hsa_ext_amd_aql_pm4_packet_t& aql,
               uintptr_t                           allocation_base,
               const std::string&                  allocation,
               bool                                section_aligned)
{
    auto  json     = phase_json(stream, aql, allocation_base);
    auto& target   = json["aql_packet"]["ib_target"];
    target["base"] = allocation;
    if(!section_aligned) target.erase("align_bytes");
    return json;
}

// The allocations are named after the returned packet whose IB each one holds.
ordered_json
buffer_packets_json(const att_buffer_packets& record)
{
    ordered_json result{
        {"shader_engine", record.shader_engine},
        {"capacity", record.capacity},
        {"status", status_json(record.status)},
    };
    if(record.status != HSA_STATUS_SUCCESS)
    {
        result["num_buffer_packets_written"] = record.num_buffer_packets_written;
        result["header_written"]             = record.header_written;
        return result;
    }

    std::vector<std::string> ids(record.allocations.size());
    const auto               name = [&ids](size_t index, std::string id) {
        if(!ids.at(index).empty()) throw std::runtime_error{"two buffer packets share an IB"};
        ids.at(index) = std::move(id);
    };
    for(size_t index = 0; index < record.swap_packets.size(); ++index)
        name(record.swap_packets.at(index).allocation_index, "swap_" + std::to_string(index));
    name(record.status_packet.allocation_index, "status");

    auto allocations = allocations_json(record.allocations);
    for(size_t index = 0; index < ids.size(); ++index)
    {
        if(ids.at(index).empty())
            throw std::runtime_error{"get_buffer_packets allocation holds no returned IB"};
        allocations.at(index)["id"] = ids.at(index);
    }

    const auto packet_json = [&](const att_buffer_packet& packet) {
        return att_phase_json(packet.stream,
                              packet.aql,
                              record.allocations.at(packet.allocation_index).base,
                              ids.at(packet.allocation_index),
                              false);
    };
    auto swap_packets = ordered_json::array();
    for(const auto& packet : record.swap_packets)
        swap_packets.push_back(packet_json(packet));

    result["header"]        = hex_address(record.header);
    result["allocations"]   = std::move(allocations);
    result["status_packet"] = packet_json(record.status_packet);
    result["swap_packets"]  = std::move(swap_packets);
    return result;
}

ordered_json
att_response_json(const att_packet_streams& streams)
{
    ordered_json response{
        {"allocations", allocations_json(streams.allocations)},
        {"memory_copies", memory_copies_json(streams.memory_copies, streams.allocations)},
        {"start",
         att_phase_json(
             streams.start, streams.aql.start_packet, streams.command_base, "command", true)},
        {"stop",
         att_phase_json(
             streams.stop, streams.aql.stop_packet, streams.command_base, "command", true)},
    };
    if(!streams.buffer_packets.empty())
    {
        auto records = ordered_json::array();
        for(const auto& record : streams.buffer_packets)
            records.push_back(buffer_packets_json(record));
        response["buffer_packets"] = std::move(records);
    }
    return response;
}
ordered_json
codeobj_marker_request_json(const aqlprofile_att_codeobj_data_t& data)
{
    return {
        {"id", hex_address(data.id)},
        {"addr", hex_address(data.addr)},
        {"size", hex_address(data.size)},
        {"isUnload", data.isUnload != 0},
        {"fromStart", data.fromStart != 0},
    };
}

ordered_json
codeobj_marker_response_json(const att_codeobj_marker_packet& marker)
{
    const auto& packet = marker.packet;
    return {
        {"allocations", allocations_json(marker.allocations)},
        {"packet",
         att_phase_json(packet.stream,
                        packet.aql,
                        marker.allocations.at(packet.allocation_index).base,
                        "command",
                        false)},
    };
}

std::string_view
callback_name(packet_callback callback)
{
    switch(callback)
    {
        case packet_callback::allocate: return "allocate";
        case packet_callback::copy: return "copy";
        case packet_callback::free: return "free";
    }
    throw std::runtime_error{"unknown packet callback"};
}

ordered_json
create_failure_request_json(const std::vector<aqlprofile_att_parameter_t>& parameters,
                            const std::optional<att_injected_failure>&     injected_failure)
{
    auto request = att_request_json(parameters);
    if(injected_failure)
        request["injected_failure"] = {
            {"callback", callback_name(injected_failure->callback)},
            {"call_index", injected_failure->call_index},
            {"status", status_json(injected_failure->status)},
        };
    return request;
}

// Allocations are named by call order because a failed create leaves no copies to infer roles.
ordered_json
callbacks_json(const std::vector<att_callback_event>& events)
{
    auto result = ordered_json::array();
    for(const auto& event : events)
    {
        ordered_json entry{{"call", callback_name(event.call)}};
        if(event.allocation)
            entry["allocation"] = "allocation_" + std::to_string(*event.allocation);
        else if(event.call != packet_callback::allocate)
            throw std::runtime_error{"packet callback outside every allocation"};
        if(event.call == packet_callback::copy)
            entry["offset_bytes"] = hex_offset(event.offset_bytes);
        if(event.call != packet_callback::free) entry["size_bytes"] = event.size_bytes;
        if(event.call == packet_callback::allocate)
            entry["flags"] = allocation_flags_json(event.flags);
        if(event.status != HSA_STATUS_SUCCESS) entry["status"] = status_json(event.status);
        result.push_back(std::move(entry));
    }
    return result;
}

ordered_json
create_failure_json(const att_create_failure& failure)
{
    auto written_packets = ordered_json::array();
    if(failure.start_packet_written) written_packets.push_back("start_packet");
    if(failure.stop_packet_written) written_packets.push_back("stop_packet");
    return {
        {"status", status_json(failure.status)},
        {"handle_written", failure.handle_written},
        {"written_packets", std::move(written_packets)},
        {"callbacks", callbacks_json(failure.callbacks)},
    };
}

ordered_json
att_document(const std::string& gfx, const char* cases)
{
    return {
        {"format_version", 1},
        {"gfx", gfx},
        {"topology", "../" + gfx + "_ip_discovery.json"},
        {"byte_order", "little-endian"},
        {cases, ordered_json::array()},
    };
}

void
append_case(ordered_json&      cases,
            const std::string& case_name,
            ordered_json       request,
            const char*        outcome,
            ordered_json       result)
{
    for(const auto& existing : cases)
        if(existing.at("name") == case_name)
            throw std::runtime_error{"duplicate ATT case name " + case_name};

    cases.push_back({
        {"name", case_name},
        {"request", std::move(request)},
        {outcome, std::move(result)},
    });
}
}  // namespace

ordered_json
make_att_json_document(const std::string& gfx)
{
    return att_document(gfx, "att");
}

ordered_json
make_att_codeobj_marker_json_document(const std::string& gfx)
{
    return att_document(gfx, "codeobj_marker");
}

ordered_json
make_att_create_failure_json_document(const std::string& gfx)
{
    return att_document(gfx, "create_failure");
}

void
append_att_json(ordered_json&                                  document,
                const std::string&                             case_name,
                const std::vector<aqlprofile_att_parameter_t>& parameters,
                const att_packet_streams&                      streams)
{
    append_case(document.at("att"),
                case_name,
                att_request_json(parameters),
                "response",
                att_response_json(streams));
}

void
append_att_codeobj_marker_json(ordered_json&                        document,
                               const std::string&                   case_name,
                               const aqlprofile_att_codeobj_data_t& data,
                               const att_codeobj_marker_packet&     marker)
{
    append_case(document.at("codeobj_marker"),
                case_name,
                codeobj_marker_request_json(data),
                "response",
                codeobj_marker_response_json(marker));
}

void
append_att_create_failure_json(ordered_json&                                  document,
                               const std::string&                             case_name,
                               const std::vector<aqlprofile_att_parameter_t>& parameters,
                               const std::optional<att_injected_failure>&     injected_failure,
                               const att_create_failure&                      failure)
{
    append_case(document.at("create_failure"),
                case_name,
                create_failure_request_json(parameters, injected_failure),
                "failure",
                create_failure_json(failure));
}

void
write_att_json(const std::filesystem::path& path, const ordered_json& document)
{
    for(const char* cases : {"att", "codeobj_marker", "create_failure"})
        if(document.contains(cases) && document.at(cases).empty())
            throw std::runtime_error{"ATT dump contains no cases"};
    write_json(path, document);
}

}  // namespace packet_dump
}  // namespace aqlprofile
