// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/wall_clock_processor.hpp"
#include "core/agent_manager.hpp"
#include "core/demangler.hpp"
#include "core/trace_cache/call_tree_output.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "core/wall_clock_report.hpp"
#include "library/thread_info.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <utility>

namespace rocprofsys::trace_cache
{
namespace
{
constexpr std::string_view k_thread_lifetime_region = "start_thread";

template <typename Sample>
[[nodiscard("a dropped interval loses the sample")]] std::optional<wall_clock_interval>
make_interval(const Sample& sample, std::string name)
{
    if(sample.end_timestamp < sample.start_timestamp)
    {
        LOG_WARNING("wall_clock: skipping '{}' (thread {}), it ends at {} before it "
                    "begins at {}",
                    name, sample.thread_id, sample.end_timestamp, sample.start_timestamp);
        return std::nullopt;
    }
    return wall_clock_interval{ .thread_id      = sample.thread_id,
                                .name           = std::move(name),
                                .correlation_id = sample.correlation_id_internal,
                                .begin = wall_clock_nanoseconds{ sample.start_timestamp },
                                .end   = wall_clock_nanoseconds{ sample.end_timestamp } };
}

[[nodiscard]] bool
is_application_worker_thread(const thread_info& info)
{
    return info.index_data.has_value() && !info.is_offset &&
           info.index_data->sequent_value != k_main_thread_index &&
           info.get_stop() > info.get_start();
}
}  // namespace

wall_clock_processor_t::wall_clock_processor_t(
    std::shared_ptr<metadata_registry> metadata, std::shared_ptr<agent_manager> agents,
    pid_t pid, report_options options)
: m_metadata{ std::move(metadata) }
, m_pid{ pid }
, m_agents{ std::move(agents) }
, m_options{ std::move(options) }
, m_report{ m_options.settings }
{}

template <typename Sample>
void
wall_clock_processor_t::add_region(const Sample& sample, std::string name)
{
    auto const interval = make_interval(sample, std::move(name));
    if(interval.has_value())
    {
        m_report.add_region(*interval);
    }
}

template <typename Sample>
void
wall_clock_processor_t::add_gpu_activity(const Sample& sample, std::string name)
{
    auto const interval = make_interval(sample, std::move(name));
    if(interval.has_value())
    {
        m_report.add_gpu_activity(*interval);
    }
}

const std::string&
wall_clock_processor_t::kernel_name(std::uint64_t kernel_id)
{
    auto const cached = m_kernel_names.find(kernel_id);
    if(cached != m_kernel_names.end())
    {
        return cached->second;
    }
    auto const symbol = m_metadata->get_kernel_symbol(kernel_id);
    if(!symbol.has_value())
    {
        throw std::runtime_error("Kernel symbol is missing for kernel dispatch");
    }
    return m_kernel_names
        .emplace(kernel_id, rocprofsys::utility::demangle(symbol->kernel_name))
        .first->second;
}

void
wall_clock_processor_t::handle(const region_sample& sample)
{
    add_region(sample, std::string{ sample.name });
}

void
wall_clock_processor_t::handle(const kernel_dispatch_sample& sample)
{
    add_gpu_activity(sample, kernel_name(sample.kernel_id));
}

void
wall_clock_processor_t::handle(const memory_copy_sample& sample)
{
    auto const& src = m_agents->get_agent_by_handle(sample.src_agent_id_handle);
    auto const& dst = m_agents->get_agent_by_handle(sample.dst_agent_id_handle);
    add_gpu_activity(sample, fmt::format("memory_copy: {} -> {}", src.logical_node_id,
                                         dst.logical_node_id));
}

void
wall_clock_processor_t::handle(const scratch_memory_sample& sample)
{
    add_gpu_activity(sample, std::string{ sample.name });
}

void
wall_clock_processor_t::add_thread_lifetimes()
{
    for(const auto& registered : m_metadata->get_thread_info_list())
    {
        const auto& info =
            thread_info::get(static_cast<std::int64_t>(registered.thread_id), SystemTID);
        if(!info.has_value() || !is_application_worker_thread(*info))
        {
            continue;
        }
        m_report.add_region({ .thread_id      = registered.thread_id,
                              .name           = std::string{ k_thread_lifetime_region },
                              .correlation_id = k_no_correlation,
                              .begin = wall_clock_nanoseconds{ info->get_start() },
                              .end   = wall_clock_nanoseconds{ info->get_stop() } });
    }
}

void
wall_clock_processor_t::finalize_processing()
{
    add_thread_lifetimes();
    if(m_report.empty())
    {
        LOG_DEBUG("No regions, kernels or worker threads recorded for PID {}; no "
                  "wall_clock report",
                  m_pid);
        return;
    }

    write_report(m_report, m_options, "wall_clock", m_pid);
}

}  // namespace rocprofsys::trace_cache
