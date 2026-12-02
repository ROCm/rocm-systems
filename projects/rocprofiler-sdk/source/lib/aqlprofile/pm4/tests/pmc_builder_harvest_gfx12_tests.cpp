// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

// Parse the PMC builder before gfx12_def.h defines the select_value macro.
#include "lib/aqlprofile/pm4/cmd_builder.h"
#include "lib/aqlprofile/pm4/pmc_builder.h"
#include "lib/aqlprofile/core/pmc_read.hpp"
#include "counter_copy.hpp"
#include "lib/aqlprofile/def/gfx12_def.h"
#include "lib/aqlprofile/pm4/gfx12_cmd_builder.h"

namespace
{
using Gfx12PmcBuilder =
    pm4_builder::GpuPmcBuilder<pm4_builder::Gfx12CmdBuilder, gfx12_cntx_prim, false>;

using pm4_builder::test::COUNTER_SENTINEL;

AgentInfo
make_agent(uint32_t se_count, uint32_t sa_count, uint32_t cu_count, uint32_t mask)
{
    AgentInfo info{};
    std::strncpy(info.gfxip, "gfx1201", sizeof(info.gfxip) - 1);
    std::strncpy(info.name, "gfx1201", sizeof(info.name) - 1);
    info.se_num               = se_count;
    info.shader_arrays_per_se = sa_count;
    info.cu_num               = cu_count;
    info.xcc_num              = 1;
    info.xcc_per_aid          = 1;
    for(auto& row : info.cu_bitmap.bits)
        std::fill(std::begin(row), std::end(row), mask);
    return info;
}

pm4_builder::counters_vector
make_sq_counter()
{
    counter_des_t counter{};
    counter.block_des.id = SqcCounterBlockInfo.id;
    counter.block_info   = &SqcCounterBlockInfo;
    pm4_builder::counters_vector counters;
    counters.push_back(counter);
    return counters;
}

std::vector<uint32_t>
read_active_masks(Gfx12PmcBuilder& builder, uint32_t se_count, uint32_t sa_count)
{
    return pm4_builder::test::read_active_wgp_masks(builder, make_sq_counter(), se_count, sa_count);
}
}  // namespace

TEST(pmc_builder_harvest_gfx12_tests, Rx9070DisabledSlotsStayZero)
{
    auto                                         info = make_agent(4, 2, 56, 0u);
    const std::array<std::array<uint32_t, 2>, 4> masks{
        {{{0xfcu, 0xffu}}, {{0xffu, 0x3fu}}, {{0xfcu, 0xffu}}, {{0xffu, 0x3fu}}}};
    for(size_t se = 0; se < masks.size(); ++se)
        std::copy(masks[se].begin(), masks[se].end(), info.cu_bitmap.bits[se]);

    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 4);
    EXPECT_EQ(read_active_masks(builder, 4, 2),
              (std::vector<uint32_t>{0xe, 0xf, 0xf, 0x7, 0xe, 0xf, 0xf, 0x7}));
}

TEST(pmc_builder_harvest_gfx12_tests, UnavailableBitmapReadsCountDerivedSlots)
{
    auto            info = make_agent(2, 2, 32, 0u);
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 4);
    EXPECT_EQ(read_active_masks(builder, 2, 2), (std::vector<uint32_t>(4, 0xfu)));
}

TEST(pmc_builder_harvest_gfx12_tests, InactiveShaderArrayStaysZero)
{
    auto info                 = make_agent(1, 2, 8, 0xffu);
    info.cu_bitmap.bits[0][1] = 0;
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 4);
    EXPECT_EQ(read_active_masks(builder, 1, 2), (std::vector<uint32_t>{0xfu, 0u}));
}

TEST(pmc_builder_harvest_gfx12_tests, PhysicalSpanReachesHighActiveWgp)
{
    auto            info = make_agent(2, 2, 32, 0x33fu);
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 5);
    EXPECT_EQ(read_active_masks(builder, 2, 2), (std::vector<uint32_t>(4, 0x17u)));
}

TEST(pmc_builder_harvest_gfx12_tests, FoldedShaderEnginesUseTwoColumnStride)
{
    auto info = make_agent(6, 1, 12, 0u);
    for(auto& bit : info.cu_bitmap.bits)
        bit[0] = 3u;
    info.cu_bitmap.bits[0][2] = 0xcu;
    info.cu_bitmap.bits[1][2] = 0x30u;
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 3);
    EXPECT_EQ(read_active_masks(builder, 6, 1), (std::vector<uint32_t>{1u, 1u, 1u, 1u, 2u, 4u}));
}

TEST(pmc_builder_harvest_gfx12_tests, MaximumMaskWidthReadsWithoutShiftOverflow)
{
    auto            info = make_agent(1, 1, 32, 0u);
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 16);
    EXPECT_EQ(read_active_masks(builder, 1, 1), (std::vector<uint32_t>{0xffffu}));
}

TEST(pmc_builder_harvest_gfx12_tests, OversizedTopologyIsRejected)
{
    const std::array<std::pair<AgentInfo, const char*>, 3> cases{
        {{make_agent(1, 1, 64, 0u), "exceeds CU mask width"},
         {make_agent(9, 2, 36, 3u), "exceeds gfx12 CU bitmap dimensions"},
         {make_agent(5, 3, 30, 3u), "exceeds gfx12 CU bitmap dimensions"}}};
    for(const auto& test : cases)
    {
        try
        {
            Gfx12PmcBuilder builder(&test.first);
            FAIL() << "Unsupported physical layout was accepted";
        } catch(const aql_profile::aql_profile_exc_msg& error)
        {
            EXPECT_NE(std::string(error.what()).find(test.second), std::string::npos);
        }
    }
}

TEST(pmc_builder_harvest_gfx12_tests, UnavailableBitmapDoesNotRestrictShaderArrayCount)
{
    auto            info = make_agent(5, 3, 30, 0u);
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 1);
    EXPECT_EQ(read_active_masks(builder, 5, 3), (std::vector<uint32_t>(15, 1u)));
}

TEST(pmc_builder_harvest_gfx12_tests, InvalidTopologyIsRejectedBeforeDivision)
{
    EXPECT_THROW(Gfx12PmcBuilder builder(nullptr), aql_profile::aql_profile_exc_msg);
    auto info    = make_agent(2, 2, 32, 0xffu);
    info.xcc_num = 0;
    EXPECT_THROW(Gfx12PmcBuilder builder(&info), aql_profile::aql_profile_exc_msg);
    info.xcc_num = 3;
    EXPECT_THROW(Gfx12PmcBuilder builder(&info), aql_profile::aql_profile_exc_msg);
    info.xcc_num              = 1;
    info.shader_arrays_per_se = 0;
    EXPECT_THROW(Gfx12PmcBuilder builder(&info), aql_profile::aql_profile_exc_msg);
}

TEST(pmc_builder_harvest_gfx12_tests, EmptyCuCountHasNoActiveSlots)
{
    auto            info = make_agent(1, 1, 0, 0u);
    Gfx12PmcBuilder builder(&info);
    ASSERT_EQ(builder.GetNumWGPs(), 0);
    EXPECT_EQ(read_active_masks(builder, 1, 1), (std::vector<uint32_t>{0u}));
}

TEST(pmc_builder_harvest_gfx12_tests, UndersizedLegacyOutputIsRejectedBeforeHostWrites)
{
    auto                      info = make_agent(1, 1, 6, 0xfcu);
    Gfx12PmcBuilder           builder(&info);
    auto                      counters = make_sq_counter();
    std::array<uint32_t, 1>   storage{COUNTER_SENTINEL};
    aql_profile::descriptor_t output{storage.data(), sizeof(storage)};
    pm4_builder::CmdBuffer    commands;
    EXPECT_EQ(aql_profile::build_pmc_read_commands(builder, commands, counters, output),
              HSA_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(output.size, builder.GetNumWGPs() * sizeof(uint64_t));
    EXPECT_EQ(storage[0], COUNTER_SENTINEL);
}

TEST(pmc_builder_harvest_gfx12_tests, LegacyNullSizingAndSufficientOutputUseTheSameLayout)
{
    auto                      info = make_agent(1, 1, 6, 0xfcu);
    Gfx12PmcBuilder           builder(&info);
    auto                      counters = make_sq_counter();
    aql_profile::descriptor_t output{};
    pm4_builder::CmdBuffer    sizing_commands;
    ASSERT_EQ(aql_profile::build_pmc_read_commands(builder, sizing_commands, counters, output),
              HSA_STATUS_SUCCESS);
    auto storage = std::vector<uint32_t>(output.size / sizeof(uint32_t), COUNTER_SENTINEL);
    output.ptr   = storage.data();
    pm4_builder::CmdBuffer commands;
    EXPECT_EQ(aql_profile::build_pmc_read_commands(builder, commands, counters, output),
              HSA_STATUS_SUCCESS);
    EXPECT_EQ(commands.DwSize(), sizing_commands.DwSize());
    EXPECT_EQ(storage,
              (std::vector<uint32_t>{
                  0u, 0u, COUNTER_SENTINEL, 0u, COUNTER_SENTINEL, 0u, COUNTER_SENTINEL, 0u}));
}

TEST(pmc_builder_harvest_gfx12_tests, NonAdjacentDwordRegistersSupportNullSizing)
{
    auto            info = make_agent(1, 1, 2, 3u);
    Gfx12PmcBuilder builder(&info);
    auto            registers  = SqcCounterRegAddr[0];
    registers.register_addr_hi = registers.register_addr_lo;
    registers.register_addr_hi.offset += 7;
    auto block             = SqcCounterBlockInfo;
    block.counter_reg_info = &registers;
    auto counters          = make_sq_counter();
    counters[0].block_info = &block;
    std::array<uint32_t, 2> output{COUNTER_SENTINEL, COUNTER_SENTINEL};
    pm4_builder::CmdBuffer  commands;
    pm4_builder::CmdBuffer  sizing_commands;
    EXPECT_EQ(builder.Read(&commands, counters, output.data()), sizeof(output));
    EXPECT_EQ(builder.Read(&sizing_commands, counters, nullptr), sizeof(output));
    EXPECT_EQ(commands.DwSize(), sizing_commands.DwSize());
    EXPECT_EQ(output[0], COUNTER_SENTINEL);
    EXPECT_EQ(output[1], COUNTER_SENTINEL);
    EXPECT_EQ(
        pm4_builder::test::copied_grbm_selections(commands,
                                                  {reinterpret_cast<uintptr_t>(output.data()),
                                                   reinterpret_cast<uintptr_t>(output.data() + 1)}),
        (std::vector<uint32_t>{0u, 0u}));
}
