// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/wall_clock_report.hpp"
#include "core/call_tree_report.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocprofsys
{
namespace
{
using call_tree::call_kind;
using call_tree::call_node;
using call_tree::child_policy;
using call_tree::k_collapsed_thread;
using call_tree::thread_trees;
using wall_clock_detail::interval_store;
using wall_clock_detail::stored_interval;

constexpr report_metric k_metric{ .name  = "wall_clock",
                                  .title = "REAL-CLOCK TIMER (I.E. WALL-CLOCK TIMER)",
                                  .description =
                                      "Real-clock timer (i.e. wall-clock timer)" };

void
validate_interval(const wall_clock_interval& interval)
{
    if(interval.end < interval.begin)
    {
        throw std::runtime_error(
            fmt::format("wall_clock: '{}' (thread {}, correlation {}) ends at {} before "
                        "it begins at {}",
                        interval.name, interval.thread_id, interval.correlation_id,
                        interval.end.count(), interval.begin.count()));
    }
}

struct tree_builder
{
    const report_settings&                        settings;
    const interval_store&                         intervals;
    child_policy                                  policy;
    thread_trees                                  trees                    = {};
    std::set<std::uint64_t>                       threads                  = {};
    std::unordered_map<std::uint64_t, call_node*> launch_by_correlation_id = {};

    call_node& tree_of(std::uint64_t thread_id)
    {
        threads.insert(thread_id);
        return trees
            .by_thread[settings.collapse_threads ? k_collapsed_thread : thread_id];
    }

    void nest_regions()
    {
        std::vector<const stored_interval*> sorted;
        sorted.reserve(intervals.regions.size());
        std::ranges::transform(intervals.regions, std::back_inserter(sorted),
                               [](const stored_interval& region) { return &region; });
        std::ranges::sort(sorted,
                          [](const stored_interval* lhs, const stored_interval* rhs) {
                              return std::tie(lhs->thread_id, lhs->begin, rhs->end) <
                                     std::tie(rhs->thread_id, rhs->begin, lhs->end);
                          });

        std::vector<std::pair<call_node*, wall_clock_nanoseconds>> open_regions;
        auto open_regions_thread = std::optional<std::uint64_t>{};
        for(const auto* region : sorted)
        {
            if(open_regions_thread != region->thread_id)
            {
                open_regions.clear();
                open_regions_thread = region->thread_id;
            }

            std::erase_if(open_regions,
                          [&](const auto& open) { return region->begin >= open.second; });

            auto const reversed  = open_regions | std::views::reverse;
            auto const enclosing = std::ranges::find_if(
                reversed, [&](const auto& open) { return open.second >= region->end; });
            auto& parent = (settings.flat || enclosing == std::ranges::end(reversed))
                               ? tree_of(region->thread_id)
                               : *enclosing->first;
            auto& entry =
                parent.child(intervals.names.at(region->name), call_kind::cpu, policy);
            entry.data.add(region->end - region->begin);
            open_regions.emplace_back(&entry, region->end);
            if(region->correlation_id != k_no_correlation)
            {
                launch_by_correlation_id[region->correlation_id] = &entry;
            }
        }
    }

    void attach_gpu_activity()
    {
        for(const auto& activity : intervals.gpu_activity)
        {
            auto const launch = launch_by_correlation_id.find(activity.correlation_id);
            auto& parent = (launch != launch_by_correlation_id.end() && !settings.flat)
                               ? *launch->second
                               : tree_of(activity.thread_id);
            parent.child(intervals.names.at(activity.name), call_kind::gpu, policy)
                .data.add(activity.end - activity.begin);
        }
    }
};

[[nodiscard]] thread_trees
build_thread_trees(const report_settings& settings, const interval_store& intervals)
{
    tree_builder builder{ .settings  = settings,
                          .intervals = intervals,
                          .policy    = settings.timeline ? child_policy::append
                                                         : child_policy::merge };
    builder.nest_regions();
    builder.attach_gpu_activity();
    builder.trees.thread_count = builder.threads.size();
    return std::move(builder.trees);
}

}  // namespace

wall_clock_report::wall_clock_report(report_settings settings)
: m_settings{ settings }
{}

void
wall_clock_report::add_region(const wall_clock_interval& region)
{
    validate_interval(region);
    m_intervals.regions.push_back(m_intervals.compact(region));
}

void
wall_clock_report::add_gpu_activity(const wall_clock_interval& activity)
{
    validate_interval(activity);
    m_intervals.gpu_activity.push_back(m_intervals.compact(activity));
}

bool
wall_clock_report::empty() const noexcept
{
    return m_intervals.regions.empty() && m_intervals.gpu_activity.empty();
}

std::string
wall_clock_report::text() const
{
    return call_tree::format_text(build_thread_trees(m_settings, m_intervals), m_settings,
                                  k_metric);
}

std::string
wall_clock_report::json() const
{
    return call_tree::format_json(build_thread_trees(m_settings, m_intervals), m_settings,
                                  k_metric);
}

}  // namespace rocprofsys
