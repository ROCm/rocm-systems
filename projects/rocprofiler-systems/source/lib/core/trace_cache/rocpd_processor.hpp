// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once
#include "agent_manager.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/sample_processor_interface.hpp"
#include "policies/profiler-hub/writer.hpp"

#include "library/pmc/collectors/hipfile/sample.hpp"
#include "trace_cache/sample_type.hpp"

#include <memory>
#include <string>
#include <sys/types.h>

namespace rocprofsys::trace_cache
{

/**
 * @brief Writes post-processed samples into a rocpd database through a profiler-hub
 * writer.
 *
 * @tparam Writer profiler_hub::writer_t in production; a fake in tests.
 * @tparam Types  Record type bundle the Writer consumes (see profiler_hub_types).
 *
 * Definitions live in rocpd_processor_impl.hpp. rocpd_processor.cpp instantiates
 * the production specialization.
 */
template <typename Writer, typename Types>
class rocpd_processor_t : public sample_processor_interface
{
    // Not a requires-clause: data_types.hpp names the production specialization with
    // forward-declared arguments, where the concept cannot be checked yet.
    static_assert(policies::profiler_hub::writer<Writer, Types>,
                  "Writer does not satisfy policies::profiler_hub::writer");

public:
    /**
     * @param metadata       Registry the cached samples refer to.
     * @param agent_mngr     Agents the cached samples refer to.
     * @param pid            Process the database belongs to.
     * @param db_output_path Path the writer flushes to; registered as an output file.
     * @param writer         Writer bound to @p db_output_path.
     */
    rocpd_processor_t(std::shared_ptr<metadata_registry> metadata,
                      std::shared_ptr<agent_manager> agent_mngr, pid_t pid,
                      std::string db_output_path, std::unique_ptr<Writer> writer);

    void prepare_for_processing() override;
    void finalize_processing() override;

    void handle(const kernel_dispatch_sample& sample) override;
    void handle(const scratch_memory_sample& sample) override;
    void handle(const memory_copy_sample& sample) override;
    void handle(const memory_allocate_sample& sample) override;
    void handle(const region_sample& sample) override;
    void handle(const in_time_sample& sample) override;
    void handle(const pmc_event_with_sample& sample) override;
    void handle(const backtrace_region_sample& sample) override;
    void handle(const gpu_pmc_sample& sample) override;
    void handle(const ainic_pmc_sample& sample) override;
    void handle(const cpu_pmc_sample& sample) override;
    void handle(const gpu_perf_counter_sample& sample) override;
    void handle(const hipfile_pmc_sample& sample) override;
    void handle(const kfd_sample& sample) override;

private:
    void post_process_metadata();

    std::shared_ptr<metadata_registry> m_metadata;
    std::shared_ptr<agent_manager>     m_agent_manager;
    std::unique_ptr<Writer>            m_writer;
    pid_t                              m_pid;
    std::string                        m_db_output_path;
};

}  // namespace rocprofsys::trace_cache
