// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once
#include "agent_manager.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/sample_processor_interface.hpp"
#include "policies/profiler-hub/writer.hpp"

#include "library/pmc/collectors/hipfile/sample.hpp"
#include "trace_cache/sample_type.hpp"

#include "core/node_info.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>

namespace rocprofsys::trace_cache
{

/// Database file a rocpd_processor_t writes, registered as an output at finalize.
struct rocpd_output
{
    std::string path;     ///< Path the writer flushes to.
    pid_t       pid = 0;  ///< Process the database belongs to.
};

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
     * @param output         Database file the writer flushes to.
     * @param writer         Writer bound to @p output.path; must not be null.
     * @throws std::invalid_argument if @p writer is null.
     */
    rocpd_processor_t(std::shared_ptr<metadata_registry> metadata,
                      std::shared_ptr<agent_manager> agent_mngr, rocpd_output output,
                      std::unique_ptr<Writer> writer);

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
    /// What every PMC sample of one collector sample shares.
    struct pmc_sample_context
    {
        typename Types::agent_unique_id_t agent_uid;
        typename Types::event_data_t      event;
        std::uint64_t                     timestamp  = 0;
        size_t                            process_id = 0;
    };

    void insert_pmc_sample(const pmc_sample_context& context, std::string_view pmc_name,
                           std::string_view track_name, double value);
    template <typename Category>
    void insert_gpu_scalar(const pmc_sample_context& context, bool is_enabled,
                           double value);
    void insert_gpu_scalar_metrics(const pmc_sample_context& context,
                                   const gpu_pmc_sample&     gpu_pmc);
    void insert_gpu_xcp_metrics(const pmc_sample_context& context,
                                const gpu_pmc_sample&     gpu_pmc);
    void insert_gpu_device_level_metrics(const pmc_sample_context& context,
                                         const gpu_pmc_sample&     gpu_pmc);
    void insert_gpu_link_metrics(const pmc_sample_context& context,
                                 const gpu_pmc_sample&     gpu_pmc);
    void insert_cpu_process_metrics(const pmc_sample_context& context,
                                    const cpu_pmc_sample&     cpu_pmc_smpl);
    void insert_cpu_core_metrics(const pmc_sample_context& context,
                                 const cpu_pmc_sample&     cpu_pmc_smpl);

    void post_process_metadata();
    void register_node(const node_info& n_info);
    void register_process(size_t node_id, const info::process& process_info);
    void register_agents(size_t node_id, const info::process& process_info);
    void register_strings();
    void register_threads(size_t node_id, const info::process& process_info);
    void register_tracks(size_t node_id, const info::process& process_info);
    void register_code_objects(size_t node_id, const info::process& process_info);
    void register_kernel_symbols(size_t node_id, const info::process& process_info);
    void register_queues(size_t node_id, const info::process& process_info);
    void register_streams(size_t node_id, const info::process& process_info);
    void register_pmc_infos(size_t node_id, const info::process& process_info);

    std::shared_ptr<metadata_registry> m_metadata;
    std::shared_ptr<agent_manager>     m_agent_manager;
    std::unique_ptr<Writer>            m_writer;
    rocpd_output                       m_output;
    // First CPU device seen; process-level CPU metrics are emitted only for it.
    std::optional<size_t> m_process_metrics_device_id;
};

}  // namespace rocprofsys::trace_cache
