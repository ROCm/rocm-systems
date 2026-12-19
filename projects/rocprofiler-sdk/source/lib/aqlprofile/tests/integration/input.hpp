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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

enum class TestMode
{
    All,
    Pmc,
    Spm,
};

struct TestInput
{
    struct Job
    {
        std::string                workload{"copy"};
        std::vector<std::string>   workloads{};
        std::vector<std::string>   architectures{};
        std::optional<uint32_t>    data_size{};
        std::optional<uint16_t>    spm_interval{};
        std::optional<std::string> spm_sample_mode{};
        std::optional<uint16_t>    spm_timeout{};
        std::optional<bool>        spm_dump_segments{};
        std::vector<std::string>   pmc_counters{};
        std::vector<std::string>   spm_counters{};
    };

    std::vector<Job> jobs{};
};

void
parse_command_line(int argc, char** argv);
std::optional<TestInput>
get_test_input_yaml();
std::vector<std::string>
resolve_yaml_pmc_counters();
std::vector<std::string>
resolve_yaml_spm_counters();
TestMode
get_test_mode();
std::optional<std::string>
get_counter_definitions_path();
