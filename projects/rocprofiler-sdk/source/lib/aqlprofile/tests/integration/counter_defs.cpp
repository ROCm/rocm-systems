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

#include "counter_defs.hpp"

#include <cstdlib>
#include <iostream>
#include <map>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace
{
std::optional<std::string> g_counter_defs_path = std::nullopt;

std::optional<aqlprofile_spm_depth_t>
parse_spm_depth_suffix(std::string_view suffix)
{
    if(suffix == "16") return AQLPROFILE_SPM_DEPTH_16_BITS;
    if(suffix == "32") return AQLPROFILE_SPM_DEPTH_32_BITS;
    return std::nullopt;
}

hsa_ven_amd_aqlprofile_block_name_t
parse_block_name(std::string_view block)
{
    static const std::map<std::string, hsa_ven_amd_aqlprofile_block_name_t> block_names = {
        {"CPC", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_CPC},
        {"CPF", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_CPF},
        {"GRBM", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GRBM},
        {"SPI", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SPI},
        {"SQ", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ},
        {"SQG", static_cast<hsa_ven_amd_aqlprofile_block_name_t>(AQLPROFILE_BLOCK_NAME_SQG)},
        {"TA", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TA},
        {"TCP", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TCP},
        {"TCC", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_TCC},
        {"GL2C", HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GL2C},
    };

    const auto it = block_names.find(std::string{block});
    if(it == block_names.end())
    {
        std::cerr << "Unsupported block in counter definitions: " << block << std::endl;
        exit(-1);
    }
    return it->second;
}

std::vector<aqlprofile_pmc_event_t>
resolve_definition_events(const AgentInfo& agent, const CounterSelection& selection)
{
    if(!g_counter_defs_path)
    {
        const auto it = agent.counters.find(selection.base_name);
        if(it == agent.counters.end())
        {
            std::cerr << "Unknown counter: " << selection.base_name << std::endl;
            exit(-1);
        }
        return it->second;
    }

    const YAML::Node root = YAML::LoadFile(*g_counter_defs_path);
    if(!root.IsSequence())
    {
        std::cerr << "counter definitions YAML must be a sequence" << std::endl;
        exit(-1);
    }

    std::vector<aqlprofile_pmc_event_t> events{};
    bool                                found = false;

    for(const auto& counter : root)
    {
        if(!counter.IsMap()) continue;
        const auto name = counter["name"];
        if(!name || !name.IsScalar()) continue;
        if(name.as<std::string>() != selection.base_name) continue;

        const auto definitions = counter["definitions"];
        if(!definitions || !definitions.IsSequence())
        {
            std::cerr << "definitions must be a sequence for counter " << selection.base_name
                      << std::endl;
            exit(-1);
        }

        int best_score = 0;
        for(const auto& definition : definitions)
        {
            if(!definition.IsMap()) continue;
            const auto architectures = definition["architectures"];
            if(!architectures || !architectures.IsSequence()) continue;

            int score = 0;
            for(const auto& architecture : architectures)
            {
                if(architecture.IsScalar())
                    score = std::max(
                        score,
                        architecture_match_score(agent.gfxip, architecture.as<std::string>()));
            }
            best_score = std::max(best_score, score);
        }

        for(const auto& definition : definitions)
        {
            if(!definition.IsMap()) continue;
            const auto architectures = definition["architectures"];
            if(!architectures || !architectures.IsSequence())
            {
                std::cerr << "architectures must be a sequence for counter " << selection.base_name
                          << std::endl;
                exit(-1);
            }

            int score = 0;
            for(const auto& architecture : architectures)
            {
                if(architecture.IsScalar())
                    score = std::max(
                        score,
                        architecture_match_score(agent.gfxip, architecture.as<std::string>()));
            }
            if(score == 0 || score != best_score) continue;

            found = true;

            aqlprofile_pmc_event_flags_t flags{.raw = 0};
            aqlprofile_pmc_event_t       event{
                .block_index = 0,
                .event_id    = definition["event"].as<uint32_t>(),
                .flags       = flags,
                .block_name  = parse_block_name(definition["block"].as<std::string>())};

            if(auto block_index = definition["block_index"]; block_index)
            {
                event.block_index = block_index.as<uint32_t>();
                events.push_back(event);
                continue;
            }

            uint32_t block_count = 1;
            if(auto yaml_block_count = definition["block_count"]; yaml_block_count)
                block_count = yaml_block_count.as<uint32_t>();

            for(uint32_t index = 0; index < block_count; ++index)
            {
                event.block_index = index;
                events.push_back(event);
            }
        }
    }

    if(!found || events.empty())
    {
        std::cerr << "No matching definition found for counter " << selection.base_name << " on "
                  << agent.gfxip << std::endl;
        exit(-1);
    }

    return events;
}

}  // namespace

bool
architecture_matches(std::string_view gfxip, std::string_view arch)
{
    if(gfxip == arch) return true;
    return gfxip.rfind(arch, 0) == 0;
}

int
architecture_match_score(std::string_view gfxip, std::string_view arch)
{
    if(gfxip == arch) return static_cast<int>(arch.size()) + 1000;
    if(gfxip.rfind(arch, 0) == 0) return static_cast<int>(arch.size());
    return 0;
}

void
set_counter_definitions_path(std::optional<std::string> path)
{
    g_counter_defs_path = std::move(path);
}

std::vector<CounterSelection>
parse_counter_selections(const std::vector<std::string>& counters, bool allow_spm_depth)
{
    std::vector<CounterSelection> selections{};
    for(const auto& counter : counters)
    {
        CounterSelection selection{
            .base_name = counter, .raw_name = counter, .spm_depth = std::nullopt};

        const auto dot = counter.rfind('.');
        if(dot != std::string::npos)
        {
            const std::string_view suffix = std::string_view(counter).substr(dot + 1);
            if(const auto depth = parse_spm_depth_suffix(suffix); depth)
            {
                if(!allow_spm_depth)
                {
                    std::cerr << "Depth suffixes are only supported for SPM counters: " << counter
                              << std::endl;
                    exit(-1);
                }
                selection.base_name = counter.substr(0, dot);
                selection.spm_depth = depth;
            }
        }

        selections.push_back(std::move(selection));
    }
    return selections;
}

void
load_counter_definitions(AgentInfo&                           agent,
                         const std::vector<CounterSelection>& selections,
                         bool                                 apply_spm_depth)
{
    for(const auto& selection : selections)
    {
        auto events = resolve_definition_events(agent, selection);
        if(apply_spm_depth && selection.spm_depth)
        {
            for(auto& event : events)
                event.flags.spm_flags.depth = *selection.spm_depth;
        }
        agent.counters[selection.raw_name] = std::move(events);
    }
}
