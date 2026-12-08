// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "packet_golden_utils.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace aqlprofile
{
namespace packet_dump
{
nlohmann::ordered_json
make_att_json_document(const std::string& gfx);

void
append_att_json(nlohmann::ordered_json&                        document,
                const std::string&                             case_name,
                const std::vector<aqlprofile_att_parameter_t>& parameters,
                const att_packet_streams&                      streams);

void
write_att_json(const std::filesystem::path& path, const nlohmann::ordered_json& document);

}  // namespace packet_dump
}  // namespace aqlprofile
