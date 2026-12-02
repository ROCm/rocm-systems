// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "lib/aqlprofile/pm4/cmd_builder.h"
#include "lib/aqlprofile/pm4/pmc_builder.h"

namespace pm4_builder::test
{
constexpr uint32_t COUNTER_SENTINEL = 0xDEADBEEFu;

// Decode wire fields independently of the production packet builders.
inline std::vector<uint32_t>
copied_grbm_selections(const CmdBuffer&              commands,
                       const std::vector<uintptr_t>& expected_destinations)
{
    constexpr uint32_t packet_type_shift      = 30;
    constexpr uint32_t packet_type3           = 3;
    constexpr uint32_t count_shift            = 16;
    constexpr uint32_t count_mask             = 0x3fff;
    constexpr uint32_t opcode_shift           = 8;
    constexpr uint32_t opcode_mask            = 0xff;
    constexpr uint32_t set_uconfig_reg_opcode = 0x79;
    constexpr uint32_t copy_data_opcode       = 0x40;
    constexpr uint32_t grbm_index_offset      = 0x200;
    constexpr uint32_t destination_shift      = 8;
    constexpr uint32_t destination_mask       = 0xf;
    constexpr uint32_t destination_tc_l2      = 2;
    if(commands.DwSize() == 0) return {};
    const auto* words          = static_cast<const uint32_t*>(commands.Data());
    auto        indices        = std::vector<uint32_t>{};
    uint32_t    selected_index = 0;
    bool        has_selection  = false;
    for(size_t position = 0; position < commands.DwSize();)
    {
        const uint32_t header = words[position];
        EXPECT_EQ(header >> packet_type_shift, packet_type3);
        const size_t length = ((header >> count_shift) & count_mask) + 2;
        if(length > commands.DwSize() - position)
        {
            ADD_FAILURE() << "PM4 packet exceeds command buffer";
            return {};
        }
        const uint32_t opcode = (header >> opcode_shift) & opcode_mask;
        if(opcode == set_uconfig_reg_opcode && length == 3 &&
           words[position + 1] == grbm_index_offset)
        {
            selected_index = words[position + 2];
            has_selection  = true;
        }
        if(opcode == copy_data_opcode && length == 6 &&
           ((words[position + 1] >> destination_shift) & destination_mask) == destination_tc_l2)
        {
            if(!has_selection)
            {
                ADD_FAILURE() << "Counter copy has no preceding GRBM selection";
                return {};
            }
            const auto destination = static_cast<uint64_t>(words[position + 4]) |
                                     (static_cast<uint64_t>(words[position + 5]) << 32);
            if(indices.size() < expected_destinations.size())
                EXPECT_EQ(destination, expected_destinations[indices.size()]);
            else
                ADD_FAILURE() << "Unexpected counter copy destination";
            indices.push_back(selected_index);
        }
        position += length;
    }
    return indices;
}

// gfx11 and gfx12 share these GRBM wire fields and two-word WGP output slots.
// This oracle uses SQ counters with no high register; their high output word is zero.
template <typename Builder>
std::vector<uint32_t>
read_active_wgp_masks(Builder&               builder,
                      const counters_vector& counters,
                      uint32_t               se_count,
                      uint32_t               sa_count)
{
    constexpr uint32_t words_per_slot = 2;
    constexpr uint32_t se_shift       = 16;
    constexpr uint32_t sa_shift       = 8;
    constexpr uint32_t wgp_shift      = 2;
    const auto         span           = static_cast<uint32_t>(builder.GetNumWGPs());
    const auto         output_words   = se_count * sa_count * span * words_per_slot;
    auto               output = std::vector<uint32_t>(std::max(output_words, 1u), COUNTER_SENTINEL);
    CmdBuffer          commands;
    const auto         bytes = builder.Read(&commands, counters, output.data());
    EXPECT_EQ(bytes, output_words * sizeof(uint32_t));
    if(output_words == 0)
    {
        EXPECT_EQ(output.front(), COUNTER_SENTINEL);
    }
    CmdBuffer sizing_commands;
    EXPECT_EQ(builder.Read(&sizing_commands, counters, nullptr), bytes);
    EXPECT_EQ(sizing_commands.DwSize(), commands.DwSize());

    auto masks                 = std::vector<uint32_t>(se_count * sa_count, 0u);
    auto expected_indices      = std::vector<uint32_t>{};
    auto expected_destinations = std::vector<uintptr_t>{};
    for(uint32_t array = 0; array < masks.size(); ++array)
        for(uint32_t wgp = 0; wgp < span; ++wgp)
        {
            const auto offset = (array * span + wgp) * words_per_slot;
            if(output[offset] == COUNTER_SENTINEL)
            {
                masks[array] |= 1u << wgp;
                expected_indices.push_back(((array / sa_count) << se_shift) |
                                           ((array % sa_count) << sa_shift) | (wgp << wgp_shift));
                expected_destinations.push_back(
                    reinterpret_cast<uintptr_t>(output.data() + offset));
            }
            else
                EXPECT_EQ(output[offset], 0u);
            EXPECT_EQ(output[offset + 1], 0u);
        }
    EXPECT_EQ(copied_grbm_selections(commands, expected_destinations), expected_indices);
    return masks;
}
}  // namespace pm4_builder::test
