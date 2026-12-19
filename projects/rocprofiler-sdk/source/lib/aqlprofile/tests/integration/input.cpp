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

#include "input.hpp"

#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace
{
std::optional<std::string> g_test_input_path   = std::nullopt;
std::optional<std::string> g_counter_defs_path = std::nullopt;

std::string
job_field_name(size_t index, const char* field)
{
    return "jobs[" + std::to_string(index) + "]." + field;
}

std::string
job_option_field_name(size_t index, const char* field)
{
    return job_field_name(index, "options.") + field;
}

std::optional<std::string>
default_file_beside_executable(const char* filename)
{
    std::error_code ec{};
    auto            exe = std::filesystem::canonical("/proc/self/exe", ec);
    if(ec) return std::nullopt;

    auto path = exe.parent_path() / filename;
    if(std::filesystem::exists(path, ec) && !ec) return path.string();
    return std::nullopt;
}

std::optional<std::string>
default_input_path()
{
    return default_file_beside_executable("input.yaml");
}

std::optional<std::string>
default_counter_defs_path()
{
    return default_file_beside_executable("counter-defs.yaml");
}

std::vector<std::string>
parse_yaml_counter_list(const YAML::Node& node, const char* field_name)
{
    if(!node) return {};
    if(!node.IsSequence())
    {
        std::cerr << field_name << " must be a sequence" << std::endl;
        exit(-1);
    }

    std::vector<std::string> counters{};
    for(const auto& entry : node)
    {
        if(!entry.IsScalar())
        {
            std::cerr << field_name << " entries must be strings" << std::endl;
            exit(-1);
        }
        counters.push_back(entry.as<std::string>());
    }
    return counters;
}

std::string
parse_spm_sample_mode(const YAML::Node& node, size_t index)
{
    const auto field_name = job_option_field_name(index, "spm_sample_mode");
    if(!node.IsScalar())
    {
        std::cerr << field_name << " must be a string" << std::endl;
        exit(-1);
    }

    const auto mode = node.as<std::string>();
    if(mode == "SCLK" || mode == "REFCLK") return mode;

    std::cerr << "Unsupported " << field_name << '=' << mode << ", expected SCLK or REFCLK"
              << std::endl;
    exit(-1);
}

TestInput::Job
parse_job(const YAML::Node& job, size_t index)
{
    if(!job.IsMap())
    {
        std::cerr << "job entry must be a map" << std::endl;
        exit(-1);
    }

    TestInput::Job parsed{};
    if(auto workloads = job["workloads"]; workloads)
    {
        parsed.workloads =
            parse_yaml_counter_list(workloads, job_field_name(index, "workloads").c_str());
        if(parsed.workloads.empty())
        {
            std::cerr << "jobs[" << index << "].workloads must be a non-empty sequence"
                      << std::endl;
            exit(-1);
        }
        parsed.workload = parsed.workloads.front();
    }
    else
    {
        parsed.workloads = {parsed.workload};
    }

    parsed.architectures = parse_yaml_counter_list(job["architectures"],
                                                   job_field_name(index, "architectures").c_str());

    parsed.pmc_counters = parse_yaml_counter_list(job["pmc"], job_field_name(index, "pmc").c_str());
    parsed.spm_counters = parse_yaml_counter_list(job["spm"], job_field_name(index, "spm").c_str());

    if(auto options = job["options"]; options)
    {
        if(!options.IsMap())
        {
            std::cerr << job_field_name(index, "options") << " must be a map" << std::endl;
            exit(-1);
        }

        if(auto interval = options["spm_interval"]; interval)
            parsed.spm_interval = interval.as<uint16_t>();
        if(auto data_size = options["data_size"]; data_size)
            parsed.data_size = data_size.as<uint32_t>();
        if(auto sample_mode = options["spm_sample_mode"]; sample_mode)
            parsed.spm_sample_mode = parse_spm_sample_mode(sample_mode, index);
        if(auto timeout = options["spm_timeout"]; timeout)
            parsed.spm_timeout = timeout.as<uint16_t>();
        if(auto dump_segments = options["spm_dump_segments"]; dump_segments)
            parsed.spm_dump_segments = dump_segments.as<bool>();
    }

    if(parsed.pmc_counters.empty() && parsed.spm_counters.empty())
    {
        std::cerr << "jobs[" << index << "] must provide pmc and/or spm counters" << std::endl;
        exit(-1);
    }

    return parsed;
}

}  // namespace

void
parse_command_line(int argc, char** argv)
{
    for(int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if(arg == "-i" || arg == "--input")
        {
            if(i + 1 >= argc)
            {
                std::cerr << arg << " requires a file path" << std::endl;
                exit(-1);
            }
            g_test_input_path = std::string{argv[++i]};
            continue;
        }
        if(arg == "-E" || arg == "--extra-counters")
        {
            if(i + 1 >= argc)
            {
                std::cerr << arg << " requires a file path" << std::endl;
                exit(-1);
            }
            g_counter_defs_path = std::string{argv[++i]};
            continue;
        }

        std::cerr << "Unknown argument: " << arg << std::endl;
        exit(-1);
    }
}

std::optional<TestInput>
get_test_input_yaml()
{
    static const auto input = []() -> std::optional<TestInput> {
        const auto input_path = g_test_input_path ? g_test_input_path : default_input_path();
        if(!input_path) return std::nullopt;

        YAML::Node root = YAML::LoadFile(*input_path);
        if(!root.IsMap())
        {
            std::cerr << "input YAML must contain a YAML map" << std::endl;
            exit(-1);
        }

        TestInput parsed_input{};

        auto jobs = root["jobs"];
        if(!jobs)
        {
            std::cerr << "input YAML must contain jobs" << std::endl;
            exit(-1);
        }
        if(!jobs.IsSequence())
        {
            std::cerr << "jobs must be a non-empty sequence" << std::endl;
            exit(-1);
        }

        if(jobs.size() == 0)
        {
            std::cerr << "jobs must be a non-empty sequence" << std::endl;
            exit(-1);
        }

        for(size_t i = 0; i < jobs.size(); ++i)
            parsed_input.jobs.push_back(parse_job(jobs[i], i));

        return parsed_input;
    }();

    return input;
}

std::vector<std::string>
resolve_yaml_pmc_counters()
{
    const auto input = get_test_input_yaml();
    if(!input) return {};

    std::vector<std::string> counters{};
    for(const auto& job : input->jobs)
    {
        counters.insert(counters.end(), job.pmc_counters.begin(), job.pmc_counters.end());
    }
    return counters;
}

std::vector<std::string>
resolve_yaml_spm_counters()
{
    const auto input = get_test_input_yaml();
    if(!input) return {};

    std::vector<std::string> counters{};
    for(const auto& job : input->jobs)
    {
        counters.insert(counters.end(), job.spm_counters.begin(), job.spm_counters.end());
    }
    return counters;
}

TestMode
get_test_mode()
{
    const char* mode = std::getenv("AQLPROFILE_TESTV2_MODE");
    if(mode != nullptr && mode[0] != '\0')
    {
        if(std::strcmp(mode, "all") == 0) return TestMode::All;
        if(std::strcmp(mode, "pmc") == 0) return TestMode::Pmc;
        if(std::strcmp(mode, "spm") == 0) return TestMode::Spm;

        std::cerr << "Unsupported AQLPROFILE_TESTV2_MODE=" << mode
                  << ", expected one of: all, pmc, spm" << std::endl;
        exit(-1);
    }

    if(const auto input = get_test_input_yaml(); input)
    {
        bool has_pmc = false;
        bool has_spm = false;
        for(const auto& job : input->jobs)
        {
            has_pmc = has_pmc || !job.pmc_counters.empty();
            has_spm = has_spm || !job.spm_counters.empty();
        }
        if(has_pmc && has_spm) return TestMode::All;
        if(has_pmc) return TestMode::Pmc;
        if(has_spm) return TestMode::Spm;

        std::cerr << "jobs must provide pmc and/or spm counters" << std::endl;
        exit(-1);
    }

    return TestMode::All;
}

std::optional<std::string>
get_counter_definitions_path()
{
    return g_counter_defs_path ? g_counter_defs_path : default_counter_defs_path();
}
