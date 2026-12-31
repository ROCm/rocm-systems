// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/sampling_cpu_clock_report.hpp"
#include "core/call_tree_report.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace rocprofsys
{
namespace
{
using call_tree::call_kind;
using call_tree::call_node;
using call_tree::child_policy;

constexpr report_metric k_metric{ .name        = "sampling_cpu_clock",
                                  .title       = "CPU CLOCK TIME (VIA SAMPLING)",
                                  .description = "CPU clock time (via sampling)" };

[[nodiscard]] child_policy
policy_of(const report_settings& settings)
{
    return settings.timeline ? child_policy::append : child_policy::merge;
}
}  // namespace

sampling_cpu_clock_report::sampling_cpu_clock_report(report_settings settings)
: m_settings{ settings }
{}

void
sampling_cpu_clock_report::add_path(call_node& root, std::span<const std::string> frames,
                                    report_nanoseconds cpu_time) const
{
    auto* parent = &root;
    for(const auto& name : frames)
    {
        parent = &parent->child(name, call_kind::cpu, policy_of(m_settings));
        parent->data.add(cpu_time);
    }
}

call_node&
sampling_cpu_clock_report::function_row(call_node& root, function_rows& rows,
                                        const std::string& name) const
{
    if(m_settings.timeline)
    {
        return root.child(name, call_kind::cpu, child_policy::append);
    }
    if(const auto found = rows.find(name); found != rows.end())
    {
        return *found->second;
    }
    // The index has no such name, so the search of child() is not needed
    auto& row = root.child(name, call_kind::cpu, child_policy::append);
    rows.emplace(row.name, &row);
    return row;
}

void
sampling_cpu_clock_report::add_functions(call_node& root, function_rows& rows,
                                         std::span<const std::string> frames,
                                         report_nanoseconds           cpu_time) const
{
    for(std::size_t index = 0; index < frames.size(); ++index)
    {
        const auto& name  = frames[index];
        const auto  outer = frames.first(index);
        if(std::ranges::find(outer, name) != outer.end())
        {
            continue;
        }
        auto& function = function_row(root, rows, name);
        function.data.add(cpu_time);
        const auto self    = name == frames.back() ? cpu_time : report_nanoseconds{};
        function.self_time = function.self_time.value_or(report_nanoseconds{}) + self;
    }
}

void
sampling_cpu_clock_report::add_stack(std::uint64_t                thread_id,
                                     std::span<const std::string> frames,
                                     report_nanoseconds           cpu_time)
{
    if(frames.empty())
    {
        return;
    }
    m_threads.insert(thread_id);
    m_trees.thread_count = m_threads.size();
    const auto tree =
        m_settings.collapse_threads ? call_tree::k_collapsed_thread : thread_id;
    auto& root = m_trees.by_thread[tree];
    if(m_settings.flat)
    {
        add_functions(root, m_function_rows[tree], frames, cpu_time);
    }
    else
    {
        add_path(root, frames, cpu_time);
    }
}

bool
sampling_cpu_clock_report::empty() const noexcept
{
    return m_threads.empty();
}

std::string
sampling_cpu_clock_report::text() const
{
    return call_tree::format_text(m_trees, m_settings, k_metric);
}

std::string
sampling_cpu_clock_report::json() const
{
    return call_tree::format_json(m_trees, m_settings, k_metric);
}

}  // namespace rocprofsys
