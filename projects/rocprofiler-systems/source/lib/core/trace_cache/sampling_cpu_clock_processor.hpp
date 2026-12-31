// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/sampling_cpu_clock_report.hpp"
#include "core/trace_cache/call_tree_output.hpp"
#include "core/trace_cache/callstack_decoder.hpp"
#include "core/trace_cache/counter_records.hpp"
#include "core/trace_cache/sample_processor_interface.hpp"
#include "core/trace_cache/sample_type.hpp"

#include <sys/types.h>

#include <cstdint>
#include <string>
#include <vector>

namespace rocprofsys::trace_cache
{
/**
 * @brief Builds the sampling_cpu_clock report of one process from its cached call stacks
 * and writes it when the process is finalized.
 *
 * @throws std::runtime_error From handle() when a call-stack chunk is malformed.
 */
class sampling_cpu_clock_processor_t : public sample_processor_interface
{
public:
    /**
     * @param pid                     Process the report belongs to.
     * @param options                 Settings and outputs of the report.
     * @param skipped_module_prefixes Frames of these modules are left out, see
     *                                callstack_decoder.
     */
    sampling_cpu_clock_processor_t(pid_t pid, report_options options,
                                   std::vector<std::string> skipped_module_prefixes);

    void prepare_for_processing() override {}

    void finalize_processing() override;

    void handle(const callstack_chunk& chunk) override;

    void handle(const region_sample&) override {}
    void handle(const kernel_dispatch_sample&) override {}
    void handle(const in_time_sample&) override {}
    void handle(const pmc_event_with_sample&) override {}
    void handle(const memory_copy_sample&) override {}
    void handle(const memory_allocate_sample&) override {}
    void handle(const scratch_memory_sample&) override {}
    void handle(const parsed_counter_sample&) override {}
    void handle(const gap_marker&) override {}
    void handle(const backtrace_region_sample&) override {}
    void handle(const kfd_sample&) override {}

private:
    // The slices of one sample come one after the other: same thread and same end.
    void add_slice(const backtrace_region_sample& slice);
    void add_pending_stack();

    pid_t                     m_pid;
    report_options            m_options;
    sampling_cpu_clock_report m_report;
    callstack_decoder         m_decoder;
    // The stack whose slices are arriving, outermost frame first
    std::vector<std::string> m_frames;
    std::uint64_t            m_thread_id = 0;
    std::uint64_t            m_start_ns  = 0;
    std::uint64_t            m_end_ns    = 0;
};

}  // namespace rocprofsys::trace_cache
