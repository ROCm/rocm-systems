// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#include "core/utility.hpp"

#include <cstdint>
#include <memory>
#include <thread>

namespace
{
struct built_on_thread
{
    std::int64_t value = 0;
};

using built_on_thread_ptr = std::unique_ptr<built_on_thread>;

constexpr std::int64_t k_value = 42;
}  // namespace

TEST(generate, object_keeps_its_value_after_the_building_thread_exits)
{
    auto built = built_on_thread_ptr{};
    std::thread{ [&built]() {
        built = rocprofsys::utility::generate<built_on_thread_ptr>{}(k_value);
    } }.join();

    // Reuses the finished thread's stack, and with it its thread-local storage.
    std::thread{ []() {} }.join();

    ASSERT_NE(built, nullptr);
    EXPECT_EQ(built->value, k_value);
}
