// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/delimit.hpp"
#include "core/call_tree_report.hpp"
#include "core/sampling_cpu_clock_report.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

using rocprofsys::report_nanoseconds;
using rocprofsys::report_settings;
using rocprofsys::sampling_cpu_clock_report;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

namespace
{
constexpr std::uint64_t      k_thread       = 11;
constexpr std::uint64_t      k_other_thread = 12;
constexpr report_nanoseconds k_ms           = std::chrono::milliseconds{ 1 };
constexpr std::uint64_t      k_leaf_ms      = 5;

struct row
{
    std::string   label;
    std::uint64_t count;
    std::uint64_t sum_ms;

    bool operator==(const row&) const = default;
};

std::ostream&
operator<<(std::ostream& stream, const row& value)
{
    return stream << value.label << " count " << value.count << " sum " << value.sum_ms;
}

struct sampled_stack
{
    std::vector<std::string> frames;
    std::uint64_t            milliseconds = 1;
    std::uint64_t            thread_id    = k_thread;
};

[[nodiscard]] sampling_cpu_clock_report
make_report(const std::vector<sampled_stack>& stacks, report_settings settings = {})
{
    sampling_cpu_clock_report report{ settings };
    for(const auto& stack : stacks)
    {
        report.add_stack(stack.thread_id, stack.frames, stack.milliseconds * k_ms);
    }
    return report;
}

[[nodiscard]] nlohmann::json
report_json(const sampling_cpu_clock_report& report)
{
    return nlohmann::json::parse(report.json())
        .at("rocprofiler-systems")
        .at("sampling_cpu_clock");
}

[[nodiscard]] std::vector<row>
rows_of(const sampling_cpu_clock_report& report)
{
    auto const       document = report_json(report);
    std::vector<row> rows;
    for(const auto& entry : document.at("ranks").at(0).at("graph"))
    {
        rows.push_back({ .label  = entry.at("prefix").get<std::string>(),
                         .count  = entry.at("entry").at("laps").get<std::uint64_t>(),
                         .sum_ms = entry.at("entry").at("value").get<std::uint64_t>() /
                                   k_ms.count() });
    }
    return rows;
}

/// The "% SELF" cells of the text table, in row order.
[[nodiscard]] std::vector<std::string>
self_percents(const sampling_cpu_clock_report& report)
{
    std::vector<std::string> cells;
    for(const auto& line : rocprofsys::delimit(report.text(), "\n"))
    {
        if(line.find(">>> ") == std::string::npos)
        {
            continue;
        }
        auto const end   = line.rfind(" |");
        auto const begin = line.rfind(' ', end - 1) + 1;
        cells.push_back(line.substr(begin, end - begin));
    }
    return cells;
}

/// main calls work in two samples and is innermost itself in one.
[[nodiscard]] std::vector<sampled_stack>
three_stacks()
{
    return { { .frames = { "main", "work" }, .milliseconds = 1 },
             { .frames = { "main" }, .milliseconds = 2 },
             { .frames = { "main", "work", "leaf" }, .milliseconds = k_leaf_ms } };
}

/// walk() three levels deep in one sample, one level in the next.
[[nodiscard]] std::vector<sampled_stack>
recursion()
{
    return { { .frames = { "main", "walk", "walk", "walk" }, .milliseconds = 3 },
             { .frames = { "main", "walk" }, .milliseconds = 1 } };
}
}  // namespace

TEST(sampling_cpu_clock_report, tree_merges_stacks_with_a_common_start)
{
    auto const report = make_report(three_stacks());

    EXPECT_THAT(rows_of(report),
                ElementsAre(row{ "|0>>> main", 3, 8 }, row{ "|0>>> |_work", 2, 6 },
                            row{ "|0>>>   |_leaf", 1, 5 }));
    EXPECT_THAT(self_percents(report), ElementsAre("25.0", "16.7", "100.0"));
}

TEST(sampling_cpu_clock_report, tree_self_is_zero_when_the_children_use_all_the_time)
{
    // As sums of seconds, the two children exceed their parent by one rounding step
    auto const report =
        make_report({ { .frames = { "main", "work" }, .milliseconds = 2 },
                      { .frames = { "main", "rest" }, .milliseconds = 1 },
                      { .frames = { "main", "work" }, .milliseconds = 7 } });

    EXPECT_THAT(self_percents(report), ElementsAre("0.0", "100.0", "100.0"));
}

TEST(sampling_cpu_clock_report, tree_has_one_row_per_level_of_a_recursion)
{
    EXPECT_THAT(rows_of(make_report(recursion())),
                ElementsAre(row{ "|0>>> main", 2, 4 }, row{ "|0>>> |_walk", 2, 4 },
                            row{ "|0>>>   |_walk", 1, 3 },
                            row{ "|0>>>     |_walk", 1, 3 }));
}

TEST(sampling_cpu_clock_report, flat_counts_a_recursive_function_once_per_sample)
{
    auto const report = make_report(recursion(), { .flat = true });

    EXPECT_THAT(rows_of(report),
                ElementsAre(row{ "|0>>> main", 2, 4 }, row{ "|0>>> walk", 2, 4 }));
    EXPECT_THAT(self_percents(report), ElementsAre("0.0", "100.0"));
}

TEST(sampling_cpu_clock_report, flat_self_is_the_share_as_innermost_frame)
{
    // max_depth 1 shows every flat row, and must not turn % SELF into 100
    for(const std::uint16_t depth : { std::uint16_t{ 1 }, std::uint16_t{ 64 } })
    {
        auto const report =
            make_report(three_stacks(), { .flat = true, .max_depth = depth });

        EXPECT_THAT(rows_of(report),
                    ElementsAre(row{ "|0>>> main", 3, 8 }, row{ "|0>>> work", 2, 6 },
                                row{ "|0>>> leaf", 1, 5 }));
        EXPECT_THAT(self_percents(report), ElementsAre("25.0", "16.7", "100.0"));
    }
}

TEST(sampling_cpu_clock_report, tree_counts_cut_off_levels_as_self_time)
{
    auto const report = make_report(three_stacks(), { .max_depth = 2 });

    EXPECT_EQ(rows_of(report).size(), 2U);
    EXPECT_THAT(self_percents(report), ElementsAre("25.0", "100.0"));
}

TEST(sampling_cpu_clock_report, threads_are_separate_or_collapsed)
{
    const std::vector<sampled_stack> stacks{
        { .frames = { "work" }, .milliseconds = 1, .thread_id = k_thread },
        { .frames = { "work" }, .milliseconds = 2, .thread_id = k_other_thread }
    };

    auto const separate = make_report(stacks);
    EXPECT_THAT(rows_of(separate),
                ElementsAre(row{ "|0>>> work", 1, 1 }, row{ "|1>>> work", 1, 2 }));
    EXPECT_EQ(report_json(separate).at("thread_count"), 2);

    auto const collapsed = make_report(stacks, { .collapse_threads = true });
    EXPECT_THAT(rows_of(collapsed), ElementsAre(row{ ">>> work", 2, 3 }));
    EXPECT_EQ(report_json(collapsed).at("thread_count"), 2);
}

TEST(sampling_cpu_clock_report, flat_threads_have_their_own_rows_or_share_them)
{
    const std::vector<sampled_stack> stacks{
        { .frames = { "work" }, .milliseconds = 1, .thread_id = k_thread },
        { .frames = { "work" }, .milliseconds = 2, .thread_id = k_other_thread },
        { .frames = { "work" }, .milliseconds = 3, .thread_id = k_thread }
    };

    EXPECT_THAT(rows_of(make_report(stacks, { .flat = true })),
                ElementsAre(row{ "|0>>> work", 2, 4 }, row{ "|1>>> work", 1, 2 }));
    EXPECT_THAT(rows_of(make_report(stacks, { .flat = true, .collapse_threads = true })),
                ElementsAre(row{ ">>> work", 3, 6 }));
}

TEST(sampling_cpu_clock_report, timeline_keeps_one_row_per_sample)
{
    const std::vector<sampled_stack> stacks{ { .frames = { "main", "work" } },
                                             { .frames = { "main", "work" } } };

    EXPECT_THAT(rows_of(make_report(stacks, { .timeline = true })),
                ElementsAre(row{ "|0>>> main", 1, 1 }, row{ "|0>>> |_work", 1, 1 },
                            row{ "|0>>> main", 1, 1 }, row{ "|0>>> |_work", 1, 1 }));
    EXPECT_THAT(rows_of(make_report(stacks, { .flat = true, .timeline = true })),
                ElementsAre(row{ "|0>>> main", 1, 1 }, row{ "|0>>> work", 1, 1 },
                            row{ "|0>>> main", 1, 1 }, row{ "|0>>> work", 1, 1 }));
}

TEST(sampling_cpu_clock_report, text_and_json_name_the_metric)
{
    auto const report = make_report(three_stacks());

    EXPECT_THAT(report.text(), HasSubstr("CPU CLOCK TIME (VIA SAMPLING)"));
    EXPECT_THAT(report.text(), HasSubstr("| sampling_cpu_clock |"));
    EXPECT_EQ(report_json(report).at("type"), "sampling_cpu_clock");
    EXPECT_EQ(report_json(report).at("description"), "CPU clock time (via sampling)");
}

TEST(sampling_cpu_clock_report, no_stack_gives_an_empty_report)
{
    EXPECT_TRUE(make_report({}).empty());
    EXPECT_TRUE(make_report({ { .frames = {} } }).empty());
    EXPECT_FALSE(make_report(three_stacks()).empty());
}
