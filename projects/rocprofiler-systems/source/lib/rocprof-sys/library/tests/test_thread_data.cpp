// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/thread_data.hpp"

#include "core/common.hpp"

#include <gtest/gtest.h>
#include <timemory/utility/types.hpp>

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <thread>

namespace
{
using rocprofsys::construct_on_thread;
using rocprofsys::identity;
using rocprofsys::thread_data;

struct exited_builder_identity_tag
{};
struct exited_builder_optional_tag
{};
struct static_destruction_identity_tag
{};
struct static_destruction_optional_tag
{};

constexpr std::int64_t k_slot  = 3;
constexpr std::int64_t k_value = 42;

template <typename DataT>
std::optional<std::int64_t>
read_after_builder_thread_exits()
{
    std::thread{ []() {
        DataT::construct(construct_on_thread{ k_slot }, k_value);
    } }.join();

    // Reuses the finished thread's stack, and with it its thread-local storage.
    std::thread{ []() {} }.join();

    return DataT::instance(construct_on_thread{ k_slot });
}

template <typename DataT>
[[noreturn]] void
exit_and_read_after_static_destruction()
{
    // Registered before the container's statics exist, so it runs after their
    // destructors.
    const int registered = std::atexit([]() {
        if(DataT::instance(construct_on_thread{ k_slot }) != k_value)
        {
            std::_Exit(EXIT_FAILURE);
        }
    });
    if(registered != 0)
    {
        std::_Exit(EXIT_FAILURE);
    }
    DataT::construct(construct_on_thread{ k_slot }, k_value);
    std::exit(EXIT_SUCCESS);
}
}  // namespace

TEST(thread_data, identity_value_built_on_an_exited_thread_is_readable)
{
    using data_t =
        thread_data<identity<std::optional<std::int64_t>>, exited_builder_identity_tag>;

    const auto value = read_after_builder_thread_exits<data_t>();

    EXPECT_EQ(value, k_value);
}

TEST(thread_data, optional_value_built_on_an_exited_thread_is_readable)
{
    using data_t = thread_data<std::optional<std::int64_t>, exited_builder_optional_tag>;

    const auto value = read_after_builder_thread_exits<data_t>();

    EXPECT_EQ(value, k_value);
}

TEST(thread_data_death_test, identity_value_is_readable_after_static_destruction)
{
    using data_t = thread_data<identity<std::optional<std::int64_t>>,
                               static_destruction_identity_tag>;

    EXPECT_EXIT(exit_and_read_after_static_destruction<data_t>(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST(thread_data_death_test, optional_value_is_readable_after_static_destruction)
{
    using data_t =
        thread_data<std::optional<std::int64_t>, static_destruction_optional_tag>;

    EXPECT_EXIT(exit_and_read_after_static_destruction<data_t>(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}
