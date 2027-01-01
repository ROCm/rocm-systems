// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <ratio>
#include <string>
#include <string_view>

namespace rocprofsys
{
using report_nanoseconds = std::chrono::duration<std::uint64_t, std::nano>;

/// A timing unit of a report, named as timemory prints it, e.g. { "msec", 1ms }.
struct timing_unit
{
    std::string_view         name;
    std::chrono::nanoseconds length;
};

inline constexpr timing_unit  k_timing_seconds{ .name   = "sec",
                                                .length = std::chrono::seconds{ 1 } };
inline constexpr std::int32_t k_report_max_width = 120;
inline constexpr std::int16_t k_report_precision = 6;

/// Looks up a ROCPROFSYS_TIMING_UNITS value by the names timemory accepts, in any case.
[[nodiscard("an unknown unit must be reported")]] std::optional<timing_unit>
find_timing_unit(std::string_view name);

/// Shape and formatting of a report; the defaults are the profile defaults.
struct report_settings
{
    bool          flat             = false;
    bool          timeline         = false;
    bool          collapse_threads = false;
    std::uint16_t max_depth        = std::numeric_limits<std::uint16_t>::max();
    // Width of the text labels; 0 or less does not cut them
    std::int32_t  max_width = k_report_max_width;
    timing_unit   unit      = k_timing_seconds;
    std::int16_t  precision = k_report_precision;
    std::uint64_t rank      = 0;
    std::uint64_t mpi_size  = 1;
};

/// What a report measures: the name of its metric, the title of the text table and the
/// description in the JSON document.
struct report_metric
{
    std::string_view name;
    std::string_view title;
    std::string_view description;
};

/// Call trees with statistics per node, and their text and JSON layout as timemory
/// writes them.
namespace call_tree
{
inline constexpr double k_percent = 100.0;
/// Key of the only tree when threads are collapsed.
inline constexpr std::uint64_t k_collapsed_thread = 0;

/// Count, sum and spread of the times of a node.
struct timing_stats
{
    std::uint64_t count    = 0;
    std::uint64_t total_ns = 0;
    double        sum      = 0.0;
    double        min      = std::numeric_limits<double>::max();
    double        max      = 0.0;
    double        mean     = 0.0;
    double        m2       = 0.0;

    void add(report_nanoseconds elapsed) noexcept
    {
        const auto seconds = std::chrono::duration<double>{ elapsed }.count();
        ++count;
        total_ns += elapsed.count();
        sum += seconds;
        min              = std::min(min, seconds);
        max              = std::max(max, seconds);
        const auto delta = seconds - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (seconds - mean);
    }

    [[nodiscard]] double sum_of_squares() const noexcept
    {
        return m2 + static_cast<double>(count) * mean * mean;
    }

    [[nodiscard]] double variance() const noexcept
    {
        return count > 1 ? m2 / static_cast<double>(count - 1) : 0.0;
    }
};

/// GPU children run beside their parent, so they are no part of its time.
enum class call_kind
{
    cpu,
    gpu
};

/// Whether calls of one name share a child or each gets its own.
enum class child_policy
{
    merge,
    append
};

/// One row of a report and its children.
struct call_node
{
    std::string          name;
    call_kind            kind = call_kind::cpu;
    timing_stats         data = {};
    std::list<call_node> children;
    /// Time in which the node itself ran, for a row whose children do not tell it;
    /// without it, that is the time not spent in CPU children.
    std::optional<report_nanoseconds> self_time;

    /// Linear search keeps first-seen order; it is cheap unless a flat or collapsed
    /// layout puts many distinct names under one node.
    call_node& child(std::string_view child_name, call_kind child_kind,
                     child_policy policy)
    {
        if(policy == child_policy::merge)
        {
            const auto existing =
                std::ranges::find(children, child_name, &call_node::name);
            if(existing != children.end())
            {
                return *existing;
            }
        }
        return children.emplace_back(call_node{
            .name = std::string{ child_name }, .kind = child_kind, .children = {} });
    }

    /// Share of this node's time in which it ran itself. GPU children run
    /// asynchronously and may outlast the launch, so they are not subtracted.
    [[nodiscard]] double self_percent() const noexcept
    {
        if(data.sum <= 0.0)
        {
            return k_percent;
        }
        if(self_time)
        {
            return k_percent * std::chrono::duration<double>{ *self_time }.count() /
                   data.sum;
        }
        // Integers: a difference of sums of seconds can be just below zero
        auto const own_ns = std::accumulate(
            children.begin(), children.end(), static_cast<std::int64_t>(data.total_ns),
            [](std::int64_t remaining, const call_node& kid) {
                return kid.kind == call_kind::gpu
                           ? remaining
                           : remaining - static_cast<std::int64_t>(kid.data.total_ns);
            });
        return k_percent * static_cast<double>(own_ns) /
               static_cast<double>(data.total_ns);
    }
};

/// The roots of the report, one per thread; a root itself is not a row.
struct thread_trees
{
    std::map<std::uint64_t, call_node> by_thread;
    std::size_t                        thread_count = 0;
};

/// The table of the timemory text file; empty when there is no row.
[[nodiscard("the table is the report")]] std::string
format_text(const thread_trees& trees, const report_settings& settings,
            const report_metric& metric);

/// The document of the timemory JSON file.
[[nodiscard("the document is the report")]] std::string
format_json(const thread_trees& trees, const report_settings& settings,
            const report_metric& metric);
}  // namespace call_tree
}  // namespace rocprofsys
