// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/pmc/device_providers/create_provider.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>

namespace rocprofsys::pmc::device_providers
{
namespace
{
constexpr int k_provider_value = 42;

int g_create_calls = 0;

struct succeeding_factory
{
    static std::shared_ptr<int> create()
    {
        ++g_create_calls;
        return std::make_shared<int>(k_provider_value);
    }
};

struct runtime_error_factory
{
    static std::shared_ptr<int> create()
    {
        ++g_create_calls;
        throw std::runtime_error("the library is not installed");
    }
};

struct logic_error_factory
{
    static std::shared_ptr<int> create()
    {
        throw std::logic_error("a programming error");
    }
};

class create_provider_test_interface : public ::testing::Test
{
protected:
    void SetUp() override { g_create_calls = 0; }
};

TEST_F(create_provider_test_interface, returns_the_provider_when_the_factory_succeeds)
{
    const auto provider = create_provider<succeeding_factory>("test");

    ASSERT_NE(provider, nullptr);
    EXPECT_EQ(*provider, k_provider_value);
    EXPECT_EQ(g_create_calls, 1);
}

TEST_F(create_provider_test_interface, returns_null_when_the_factory_throws_runtime_error)
{
    const auto provider = create_provider<runtime_error_factory>("test");

    EXPECT_EQ(provider, nullptr);
    EXPECT_EQ(g_create_calls, 1);
}

TEST_F(create_provider_test_interface, does_not_catch_other_exceptions)
{
    EXPECT_THROW(static_cast<void>(create_provider<logic_error_factory>("test")),
                 std::logic_error);
}
}  // namespace
}  // namespace rocprofsys::pmc::device_providers
