// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocprof-sys-avail/cpu_hw_counter_rows.hpp"

#include "backends/papi/types.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace
{
using rocprofsys::avail::make_cpu_hw_counter_rows;

TEST(cpu_hw_counter_rows, shows_title_and_description_of_an_available_event)
{
    const auto rows = make_cpu_hw_counter_rows(
        { { .name = "PAPI_TOT_CYC", .title = "Cycles", .description = "Total cycles" } });

    ASSERT_EQ(rows.size(), 1);
    EXPECT_TRUE(rows[0].available());
    EXPECT_EQ(rows[0].symbol(), "PAPI_TOT_CYC");
    EXPECT_EQ(rows[0].short_description(), "Cycles");
    EXPECT_EQ(rows[0].long_description(), "Total cycles");
}

std::vector<std::string>
summaries_of(const std::vector<rocprofsys::backends::papi::event_info>& events)
{
    std::vector<std::string> summaries;
    for(const auto& row : make_cpu_hw_counter_rows(events))
    {
        summaries.push_back(row.short_description());
    }
    return summaries;
}

TEST(cpu_hw_counter_rows, takes_the_first_sentence_when_the_title_is_the_name)
{
    const auto summaries =
        summaries_of({ { .name = "A", .title = "A", .description = "First. Second." },
                       { .name = "B", .title = "B", .description = "Only one" },
                       { .name = "C", .title = "C", .description = "" } });

    EXPECT_EQ(summaries, (std::vector<std::string>{ "First", "Only one", "C" }));
}

TEST(cpu_hw_counter_rows, tags_only_overflow_events)
{
    const auto summaries =
        summaries_of({ { .name = "perf::PERF_COUNT_HW_CPU_CYCLES", .title = "T" },
                       { .name = "PERF_COUNT_SW_CPU_CLOCK", .title = "T" },
                       { .name = "perf::PERF_COUNT_HW_CACHE_BPU:MISS", .title = "T" },
                       { .name = "PAPI_TOT_CYC", .title = "T" },
                       { .name = "perf::CYCLES", .title = "T" } });

    EXPECT_EQ(summaries,
              (std::vector<std::string>{ "T (overflow event)", "T (overflow event)",
                                         "T (overflow event)", "T", "T" }));
}

TEST(cpu_hw_counter_rows, tags_the_long_description_too)
{
    const auto rows = make_cpu_hw_counter_rows(
        { { .name = "PERF_COUNT_SW_CPU_CLOCK", .title = "T", .description = "D" } });

    ASSERT_EQ(rows.size(), 1);
    EXPECT_EQ(rows[0].long_description(), "D (overflow event)");
}
}  // namespace
