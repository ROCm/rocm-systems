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

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocprofiler_compute_tool
{
struct agent_record_t;

PcSamplingMode parse_pc_sampling_mode(const std::string& mode);

/// Returns 0 when the interval is not a whole number. The SDK refuses 0.
uint64_t parse_pc_sampling_interval(std::string_view interval);

/// The requested PC sampling and the paths of its output files.
struct pc_sampling_settings_t
{
    PcSamplingMode        mode     = PcSamplingMode::Disabled;
    uint64_t              interval = 0;
    std::filesystem::path samples_path;
    std::filesystem::path code_object_info_path;
    std::filesystem::path source_snapshot_path;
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

    /// Sets the paths of the PC sampling output files.
    void set_output_paths(std::filesystem::path samples_path,
                          std::filesystem::path code_object_info_path,
                          std::filesystem::path source_snapshot_path);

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

    /// Creates the sample buffer and turns on PC sampling for each GPU that
    /// HSA can see. Prints a warning for each GPU that refuses, and then the
    /// number of GPUs that accept.
    /// @return The number of GPUs that accept.
    [[nodiscard]] size_t configure(rocprofiler_context_id_t                            context_id,
                                   const std::unordered_map<uint64_t, agent_record_t>& gpu_agents,
                                   rocprofiler_buffer_tracing_cb_t buffer_callback,
                                   void*                           callback_data);

    void on_code_object_load(const rocprofiler_callback_tracing_code_object_load_data_t& info);

    /// Keeps the PC samples among the records. Safe to call from any thread.
    void on_buffer_records(rocprofiler_record_header_t** headers, size_t num_headers);

    /// Writes the samples, then the code object info of dispatched kernels and
    /// the source snapshot. Disabled PC sampling writes nothing.
    void write(tool_data_t& tool_data) override;

    std::string_view name() const override { return "pc_sampling"; }

private:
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
