// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "mock_wrapper.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace rocprofsys::backends::papi::tests
{

inline constexpr int k_ok       = mock_wrapper::k_ok;
inline constexpr int k_failure  = -3;  // PAPI_ESYS
inline constexpr int k_conflict = -8;  // PAPI_ECNFLCT
inline constexpr int k_handle   = 7;
// What real PAPI answers PAPI_stop for a set that never held an event.
inline constexpr int k_no_component = -17;  // PAPI_ENOCMP

inline const std::vector<std::string>&
two_events()
{
    static const std::vector<std::string> k_events = { "PAPI_TOT_INS", "PAPI_TOT_CYC" };
    return k_events;
}

/// @brief Installs a StrictMock PAPI per test and sets the expectations every layer
/// shares.
class fixture_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        g_mock_api = std::make_unique<::testing::StrictMock<gmock_api>>();
    }
    void TearDown() override { g_mock_api.reset(); }

public:
    static gmock_api& api() { return *g_mock_api; }

    static void expect_create(int handle = k_handle)
    {
        EXPECT_CALL(api(), create_eventset(::testing::NotNull()))
            .WillOnce(::testing::DoAll(::testing::SetArgPointee<0>(handle),
                                       ::testing::Return(k_ok)));
    }

    static void expect_add(const std::vector<std::string>& names, int handle = k_handle)
    {
        for(const auto& name : names)
        {
            EXPECT_CALL(api(), add_named_event(handle, ::testing::StrEq(name)))
                .WillOnce(::testing::Return(k_ok));
        }
    }

    /// What releasing a set that holds no event does.
    static void expect_release(int handle = k_handle)
    {
        EXPECT_CALL(api(), stop(handle, ::testing::IsNull()))
            .WillOnce(::testing::Return(k_no_component));
        EXPECT_CALL(api(), cleanup_eventset(handle)).WillOnce(::testing::Return(k_ok));
        EXPECT_CALL(api(), destroy_eventset(::testing::Pointee(handle)))
            .WillOnce(::testing::Return(k_ok));
    }

    static void expect_strerror(int code)
    {
        EXPECT_CALL(api(), strerror(code))
            .WillRepeatedly(::testing::Return("mock error"));
    }
};

}  // namespace rocprofsys::backends::papi::tests
