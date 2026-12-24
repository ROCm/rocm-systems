// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <random>
#include <string>

namespace profiler_hub::writer::test
{

/** A file name of the running test. The number keeps parallel test runs apart. */
[[nodiscard]] inline std::string
temp_trace_path()
{
    static const auto run  = std::random_device{}();
    const auto*       info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto name = std::string{ info->test_suite_name() } + "_" + info->name() + "_" +
                      std::to_string(run) + ".db";
    return (std::filesystem::temp_directory_path() / name).string();
}

}  // namespace profiler_hub::writer::test
