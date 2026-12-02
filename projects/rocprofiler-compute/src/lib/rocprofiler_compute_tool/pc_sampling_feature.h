// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once
#include "code_object_writer.h"
#include "output_registry.h"
#include "pc_sample_writer.h"
#include "pc_sampling_collector.h"
#include "sdk_wrapper.h"
#include "source_snapshotter.h"

#include <rocprofiler-sdk/rocprofiler.h>

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofiler_compute_tool
{
PcSamplingMode parse_pc_sampling_mode(const std::string& mode);

/// ROCPROFILER_PC_SAMPLING_UNIT_NONE for an unknown unit, which the SDK refuses.
rocprofiler_pc_sampling_unit_t parse_pc_sampling_unit(std::string_view unit);

/// 0 for an interval that is not a number, which the SDK refuses.
uint64_t parse_pc_sampling_interval(std::string_view interval);

/// The sampling the environment requests, and where its artifacts go.
struct pc_sampling_settings_t
{
    PcSamplingMode                 mode     = PcSamplingMode::Disabled;
    rocprofiler_pc_sampling_unit_t unit     = ROCPROFILER_PC_SAMPLING_UNIT_NONE;
    uint64_t                       interval = 0;
    std::filesystem::path          samples_path;
    std::filesystem::path          code_object_info_path;
    std::filesystem::path          source_snapshot_path;
};

class pc_sampling_feature_t : public OutputWriter
{
public:
    using ptr = std::shared_ptr<pc_sampling_feature_t>;

    pc_sampling_feature_t() = default;
    pc_sampling_feature_t(pc_sampling_settings_t settings, std::shared_ptr<SdkWrapper> sdk_wrapper);
    pc_sampling_feature_t(pc_sampling_settings_t       settings,
                          std::shared_ptr<SdkWrapper>  sdk_wrapper,
                          pc_sampling_collector_t::ptr collector,
                          source_snapshotter_t::ptr    snapshotter,
                          code_object_writer_t::ptr    writer);

    bool enabled() const { return m_enabled; }

    PcSamplingMode mode() const { return m_settings.mode; }

    const std::filesystem::path& samples_path() const { return m_settings.samples_path; }

    const std::filesystem::path& code_object_info_path() const
    {
        return m_settings.code_object_info_path;
    }

    const std::filesystem::path& source_snapshot_path() const
    {
        return m_settings.source_snapshot_path;
    }

    /// Creates the buffer the SDK fills with samples. Call once, from tool_init.
    void create_buffer(rocprofiler_context_id_t context_id);

    /// Turns sampling on for one GPU. Returns the SDK status, since a GPU may
    /// refuse the requested method, unit or interval.
    [[nodiscard]] rocprofiler_status_t configure_agent(rocprofiler_context_id_t context_id,
                                                       rocprofiler_agent_id_t   agent_id);

    void on_code_object_load(const rocprofiler_callback_tracing_code_object_load_data_t& info);

    /// Keeps the PC samples among the records. Safe to call from any thread.
    void on_buffer_records(rocprofiler_record_header_t** headers, size_t num_headers);

    /// Flushes the buffer and writes the samples, then writes the code object
    /// info of dispatched kernels and the source snapshot. Disabled PC sampling
    /// writes nothing.
    void write(tool_data_t& tool_data) override;

    std::string_view name() const override { return "pc_sampling"; }

private:
    static void buffer_callback(rocprofiler_context_id_t      context_id,
                                rocprofiler_buffer_id_t       buffer_id,
                                rocprofiler_record_header_t** headers,
                                size_t                        num_headers,
                                void*                         data,
                                uint64_t                      drop_count);

    std::vector<pc_sample_record_t> take_samples();
    void finalize(const std::set<std::pair<uint64_t, std::string>>& dispatched_symbols);

    bool                                   m_enabled = false;
    pc_sampling_settings_t                 m_settings;
    std::shared_ptr<SdkWrapper>            m_sdk_wrapper;
    pc_sampling_collector_t::ptr           m_collector;
    source_snapshotter_t::ptr              m_snapshotter;
    code_object_writer_t::ptr              m_writer;
    std::optional<rocprofiler_buffer_id_t> m_buffer;
    std::mutex                             m_samples_mutex;
    std::vector<pc_sample_record_t>        m_samples;
};
}  // namespace rocprofiler_compute_tool
