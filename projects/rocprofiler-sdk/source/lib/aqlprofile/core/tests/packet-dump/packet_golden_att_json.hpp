// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "packet_golden_utils.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace aqlprofile
{
namespace packet_dump
{
nlohmann::ordered_json
make_att_json_document(const std::string& gfx);

nlohmann::ordered_json
make_att_codeobj_marker_json_document(const std::string& gfx);

nlohmann::ordered_json
make_att_create_failure_json_document(const std::string& gfx);

void
append_att_json(nlohmann::ordered_json&                        document,
                const std::string&                             case_name,
                const std::vector<aqlprofile_att_parameter_t>& parameters,
                const att_packet_streams&                      streams);

void
append_att_codeobj_marker_json(nlohmann::ordered_json&              document,
                               const std::string&                   case_name,
                               const aqlprofile_att_codeobj_data_t& data,
                               const att_codeobj_marker_packet&     marker);

void
append_att_create_failure_json(nlohmann::ordered_json&                        document,
                               const std::string&                             case_name,
                               const std::vector<aqlprofile_att_parameter_t>& parameters,
                               const std::optional<att_injected_failure>&     injected_failure,
                               const att_create_failure&                      failure);

void
write_att_json(const std::filesystem::path& path, const nlohmann::ordered_json& document);

}  // namespace packet_dump
}  // namespace aqlprofile
