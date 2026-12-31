// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/sampling_cpu_clock_processor.hpp"
#include "core/trace_cache/call_tree_output.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "logger/debug.hpp"

#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache
{
sampling_cpu_clock_processor_t::sampling_cpu_clock_processor_t(
    pid_t pid, report_options options, std::vector<std::string> skipped_module_prefixes)
: m_pid{ pid }
, m_options{ std::move(options) }
, m_report{ m_options.settings }
, m_decoder{ [this](const backtrace_region_sample& slice) { add_slice(slice); },
             std::move(skipped_module_prefixes) }
{}

void
sampling_cpu_clock_processor_t::handle(const callstack_chunk& chunk)
{
    m_decoder.feed(chunk);
}

void
sampling_cpu_clock_processor_t::add_slice(const backtrace_region_sample& slice)
{
    if(slice.thread_id != m_thread_id || slice.end_timestamp != m_end_ns)
    {
        add_pending_stack();
        m_thread_id = slice.thread_id;
        m_start_ns  = slice.start_timestamp;
        m_end_ns    = slice.end_timestamp;
    }
    m_frames.emplace_back(slice.name);
}

void
sampling_cpu_clock_processor_t::add_pending_stack()
{
    m_report.add_stack(m_thread_id, m_frames,
                       report_nanoseconds{ m_end_ns - m_start_ns });
    m_frames.clear();
}

void
sampling_cpu_clock_processor_t::finalize_processing()
{
    add_pending_stack();
    if(m_report.empty())
    {
        LOG_DEBUG("No call-stack samples recorded for PID {}; no sampling_cpu_clock "
                  "report",
                  m_pid);
        return;
    }
    write_report(m_report, m_options, "sampling_cpu_clock", m_pid);
}

}  // namespace rocprofsys::trace_cache
