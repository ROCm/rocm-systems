// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/preset_parser.hpp"
#include "parser/parse_result.hpp"
#include "parser/schema.hpp"

#include "common/string_utility.hpp"

namespace rocprofsys::parser
{
parse_result
preset_parser::parse(const schema& config_schema, const settings_t& settings) const
{
    parse_result result{};
    for(const auto& [variable, value] : settings)
    {
        const auto text = utility::string::trim(value);
        if(text.empty())
        {
            continue;
        }
        if(const auto* param = config_schema.find_param_by_env(variable))
        {
            result.store_if_valid(*param, text);
        }
        else
        {
            result.unmapped.emplace(variable, text);
        }
    }
    return result;
}

}  // namespace rocprofsys::parser
