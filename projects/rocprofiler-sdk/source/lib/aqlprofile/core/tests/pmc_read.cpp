// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include "lib/aqlprofile/core/pmc_read.hpp"

namespace
{
class mock_pmc_builder : public pm4_builder::PmcBuilder
{
public:
    MOCK_METHOD(void, Enable, (pm4_builder::CmdBuffer*), (override));
    MOCK_METHOD(void, Disable, (pm4_builder::CmdBuffer*), (override));
    MOCK_METHOD(void, WaitIdle, (pm4_builder::CmdBuffer*), (override));
    MOCK_METHOD(void,
                Start,
                (pm4_builder::CmdBuffer*, const pm4_builder::counters_vector&),
                (override));
    MOCK_METHOD(void,
                Stop,
                (pm4_builder::CmdBuffer*, const pm4_builder::counters_vector&),
                (override));
    MOCK_METHOD(uint32_t,
                Read,
                (pm4_builder::CmdBuffer*, const pm4_builder::counters_vector&, void*),
                (override));
    MOCK_METHOD(int, GetNumWGPs, (), (override));
};
}  // namespace

TEST(pmc_read, InconsistentSizingAndEmissionReturnsError)
{
    auto       builder  = ::testing::StrictMock<mock_pmc_builder>{};
    auto       commands = pm4_builder::CmdBuffer{};
    auto       counters = pm4_builder::counters_vector{};
    auto       storage  = std::array<uint32_t, 4>{};
    auto       output   = aql_profile::descriptor_t{storage.data(), sizeof(storage)};
    const auto sequence = ::testing::InSequence{};
    EXPECT_CALL(builder, Read(&commands, ::testing::Ref(counters), nullptr))
        .WillOnce(::testing::Return(sizeof(storage)));
    EXPECT_CALL(builder, Read(&commands, ::testing::Ref(counters), storage.data()))
        .WillOnce(::testing::Return(sizeof(storage) - sizeof(uint32_t)));
    EXPECT_EQ(aql_profile::build_pmc_read_commands(builder, commands, counters, output),
              HSA_STATUS_ERROR);
}
