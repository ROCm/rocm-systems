// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "agent.hpp"

struct CounterSelection
{
    std::string                           base_name{};
    std::string                           raw_name{};
    std::optional<aqlprofile_spm_depth_t> spm_depth{};
};

void
set_counter_definitions_path(std::optional<std::string> path);

std::vector<CounterSelection>
parse_counter_selections(const std::vector<std::string>& counters, bool allow_spm_depth);

void
load_counter_definitions(AgentInfo&                           agent,
                         const std::vector<CounterSelection>& selections,
                         bool                                 apply_spm_depth);

bool
architecture_matches(std::string_view gfxip, std::string_view arch);
int
architecture_match_score(std::string_view gfxip, std::string_view arch);
