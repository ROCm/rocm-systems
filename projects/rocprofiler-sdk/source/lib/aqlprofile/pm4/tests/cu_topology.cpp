// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "lib/aqlprofile/pm4/cu_topology.hpp"

TEST(cu_topology, PreGfx11TruncatesAndGfx11OrNewerRejectsIndivisibleTopology)
{
    auto info                 = AgentInfo{};
    info.se_num               = 6;
    info.shader_arrays_per_se = 1;
    info.xcc_num              = 4;
    EXPECT_EQ(pm4_builder::checked_se_count_per_xcc<9>(&info), 1u);
    EXPECT_EQ(pm4_builder::checked_se_count_per_xcc<10>(&info), 1u);
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<11>(&info)),
                 aql_profile::aql_profile_exc_msg);
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<12>(&info)),
                 aql_profile::aql_profile_exc_msg);
    info.se_num  = 2;
    info.xcc_num = 1;
    EXPECT_EQ(pm4_builder::checked_se_count_per_xcc<10>(&info), 2u);
    info.se_num  = 32;
    info.xcc_num = 8;
    EXPECT_EQ(pm4_builder::checked_se_count_per_xcc<9>(&info), 4u);
}

TEST(cu_topology, PreGfx11RejectsInvalidShaderCounts)
{
    auto info                 = AgentInfo{};
    info.se_num               = 2;
    info.shader_arrays_per_se = 1;
    info.xcc_num              = 1;
    for(const auto field : {&AgentInfo::xcc_num, &AgentInfo::shader_arrays_per_se})
    {
        auto invalid   = info;
        invalid.*field = 0;
        EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<9>(&invalid)),
                     aql_profile::aql_profile_exc_msg);
        EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<10>(&invalid)),
                     aql_profile::aql_profile_exc_msg);
    }
    info.xcc_num = 3;
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<9>(&info)),
                 aql_profile::aql_profile_exc_msg);
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<10>(&info)),
                 aql_profile::aql_profile_exc_msg);
}

TEST(cu_topology, NullAgentIsRejectedAcrossGfxLevels)
{
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<9>(nullptr)),
                 aql_profile::aql_profile_exc_msg);
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<10>(nullptr)),
                 aql_profile::aql_profile_exc_msg);
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<11>(nullptr)),
                 aql_profile::aql_profile_exc_msg);
    EXPECT_THROW(static_cast<void>(pm4_builder::checked_se_count_per_xcc<12>(nullptr)),
                 aql_profile::aql_profile_exc_msg);
}
