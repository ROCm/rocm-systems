// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/data_types.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace rocprofsys::trace_cache::data
{
namespace
{
enabled_formats_t
make_with(bool rocpd_enabled, bool perfetto_enabled, bool unified_memory_enabled = false)
{
    return enabled_formats_t{ std::vector<format_t>{
        { .kind             = format_kind::rocpd,
          .process_parallel = true,
          .enabled          = rocpd_enabled,
          .name             = "rocpd" },
        { .kind             = format_kind::perfetto,
          .process_parallel = false,
          .enabled          = perfetto_enabled,
          .name             = "perfetto" },
        { .kind             = format_kind::unified_memory,
          .process_parallel = false,
          .enabled          = unified_memory_enabled,
          .name             = "unified_memory" },
    } };
}
}  // namespace

TEST(enabled_formats_test, names_empty_when_no_formats_enabled)
{
    EXPECT_EQ(make_with(false, false).names(), "");
}

TEST(enabled_formats_test, names_joins_enabled_formats_with_comma)
{
    EXPECT_EQ(make_with(true, true).names(), "rocpd, perfetto");
    EXPECT_EQ(make_with(false, true, true).names(), "perfetto, unified_memory");
    EXPECT_EQ(make_with(true, false).names(), "rocpd");
    EXPECT_EQ(make_with(false, true).names(), "perfetto");
    EXPECT_EQ(make_with(false, false, true).names(), "unified_memory");
}

TEST(enabled_formats_test, has_parallel_formats_true_when_rocpd_enabled)
{
    EXPECT_TRUE(make_with(true, false).has_parallel_formats());
    EXPECT_FALSE(make_with(false, true).has_parallel_formats());
    EXPECT_FALSE(make_with(false, false).has_parallel_formats());
}

TEST(enabled_formats_test, has_sequential_formats_true_when_perfetto_enabled)
{
    EXPECT_TRUE(make_with(false, true).has_sequential_formats());
    EXPECT_TRUE(make_with(false, false, true).has_sequential_formats());
    EXPECT_FALSE(make_with(true, false).has_sequential_formats());
    EXPECT_FALSE(make_with(false, false).has_sequential_formats());
}

TEST(enabled_formats_test, get_parallel_formats_filters_out_sequential)
{
    auto sub = make_with(true, true).get_parallel_formats();

    EXPECT_EQ(sub.formats.size(), 1U);
    EXPECT_EQ(sub.formats.front().kind, format_kind::rocpd);
    EXPECT_TRUE(sub.formats.front().process_parallel);
    EXPECT_TRUE(sub.formats.front().enabled);
}

TEST(enabled_formats_test, get_sequential_formats_filters_out_parallel)
{
    auto sub = make_with(true, true, true).get_sequential_formats();

    EXPECT_EQ(sub.formats.size(), 2U);
    EXPECT_EQ(sub.formats.front().kind, format_kind::perfetto);
    EXPECT_FALSE(sub.formats.front().process_parallel);
    EXPECT_TRUE(sub.formats.front().enabled);
    EXPECT_EQ(sub.formats.back().kind, format_kind::unified_memory);
    EXPECT_FALSE(sub.formats.back().process_parallel);
    EXPECT_TRUE(sub.formats.back().enabled);
}

TEST(enabled_formats_test, is_rocpd_enabled_uses_format_kind)
{
    EXPECT_TRUE(make_with(true, false).is_rocpd_enabled());
    EXPECT_FALSE(make_with(false, true).is_rocpd_enabled());
}

TEST(enabled_formats_test, is_perfetto_enabled_uses_format_kind)
{
    EXPECT_TRUE(make_with(false, true).is_perfetto_enabled());
    EXPECT_FALSE(make_with(true, false).is_perfetto_enabled());
}

TEST(enabled_formats_test, is_unified_memory_enabled_uses_format_kind)
{
    EXPECT_TRUE(make_with(false, false, true).is_unified_memory_enabled());
    EXPECT_FALSE(make_with(true, false, false).is_unified_memory_enabled());
}

TEST(enabled_formats_test, sampling_cpu_clock_is_independent_of_wall_clock)
{
    const auto make_profile = [](bool wall_clock_enabled, bool sampling_enabled) {
        return enabled_formats_t{ std::vector<format_t>{
            { .kind             = format_kind::wall_clock,
              .process_parallel = true,
              .enabled          = wall_clock_enabled,
              .name             = "wall_clock" },
            { .kind             = format_kind::sampling_cpu_clock,
              .process_parallel = true,
              .enabled          = sampling_enabled,
              .name             = "sampling_cpu_clock" },
        } };
    };
    const auto only_wall_clock = make_profile(true, false);
    const auto only_sampling   = make_profile(false, true);

    EXPECT_TRUE(only_wall_clock.is_wall_clock_enabled());
    EXPECT_FALSE(only_wall_clock.is_sampling_cpu_clock_enabled());
    EXPECT_FALSE(only_sampling.is_wall_clock_enabled());
    EXPECT_TRUE(only_sampling.is_sampling_cpu_clock_enabled());
}

}  // namespace rocprofsys::trace_cache::data
