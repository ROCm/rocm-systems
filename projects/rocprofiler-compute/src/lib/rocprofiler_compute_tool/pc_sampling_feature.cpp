// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "pc_sampling_feature.h"

#include "code_object_writer.h"
#include "gsl_assert.h"
#include "sdk_callbacks.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <string>

using namespace rocprofiler_compute_tool;

namespace
{
// Not tuned.
constexpr size_t kBufferBytes          = 64 * 1024;
constexpr size_t kBufferWatermarkBytes = 60 * 1024;

rocprofiler_pc_sampling_method_t sdk_method(PcSamplingMode mode)
{
    switch (mode)
    {
    case PcSamplingMode::Stochastic:
        return ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC;
    case PcSamplingMode::HostTrap:
        return ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP;
    case PcSamplingMode::Disabled:
        break;
    }
    return ROCPROFILER_PC_SAMPLING_METHOD_NONE;
}

pc_sample_record_t to_sample_record(const rocprofiler_pc_sampling_record_host_trap_v0_t& record)
{
    pc_sample_record_t sample{};
    sample.dispatch_id        = record.dispatch_id;
    sample.code_object_id     = record.pc.code_object_id;
    sample.code_object_offset = record.pc.code_object_offset;
    sample.exec_mask          = record.exec_mask;
    return sample;
}

pc_sample_record_t to_sample_record(const rocprofiler_pc_sampling_record_stochastic_v0_t& record)
{
    pc_sample_record_t sample{};
    sample.dispatch_id        = record.dispatch_id;
    sample.code_object_id     = record.pc.code_object_id;
    sample.code_object_offset = record.pc.code_object_offset;
    sample.exec_mask          = record.exec_mask;
    sample.wave_count         = record.wave_count;
    sample.wave_issued        = record.wave_issued;
    sample.inst_type          = record.inst_type;
    sample.stall_reason       = record.snapshot.reason_not_issued;
    sample.stochastic         = true;
    return sample;
}

std::set<std::pair<uint64_t, std::string>> dispatched_symbols(const tool_data_t& tool_data)
{
    std::set<std::pair<uint64_t, std::string>> symbols;
    for (const auto& dispatch : tool_data.dispatch_records)
    {
        const auto found = tool_data.kernel_symbols.find(dispatch.kernel_id);
        Expects(found != tool_data.kernel_symbols.end());
        symbols.emplace(found->second.code_object_id, found->second.mangled_name);
    }
    return symbols;
}

}  // namespace

PcSamplingMode rocprofiler_compute_tool::parse_pc_sampling_mode(const std::string& mode)
{
    if (mode == "stochastic")
        return PcSamplingMode::Stochastic;
    if (mode == "host_trap")
        return PcSamplingMode::HostTrap;
    return PcSamplingMode::Disabled;
}

rocprofiler_pc_sampling_unit_t rocprofiler_compute_tool::parse_pc_sampling_unit(std::string_view unit)
{
    if (unit == "instructions")
        return ROCPROFILER_PC_SAMPLING_UNIT_INSTRUCTIONS;
    if (unit == "cycles")
        return ROCPROFILER_PC_SAMPLING_UNIT_CYCLES;
    if (unit == "time")
        return ROCPROFILER_PC_SAMPLING_UNIT_TIME;
    return ROCPROFILER_PC_SAMPLING_UNIT_NONE;
}

uint64_t rocprofiler_compute_tool::parse_pc_sampling_interval(std::string_view interval)
{
    try
    {
        size_t     parsed = 0;
        const auto value  = std::stoull(std::string{interval}, &parsed);
        return parsed == interval.size() ? value : 0;
    }
    catch (const std::exception&)
    {
        return 0;
    }
}

pc_sampling_feature_t::pc_sampling_feature_t(pc_sampling_settings_t      settings,
                                             std::shared_ptr<SdkWrapper> sdk_wrapper)
    : pc_sampling_feature_t(std::move(settings),
                            std::move(sdk_wrapper),
                            pc_sampling_collector_t::create(),
                            source_snapshotter_t::create(),
                            std::make_shared<code_object_writer_json_t>())
{
}

pc_sampling_feature_t::pc_sampling_feature_t(pc_sampling_settings_t       settings,
                                             std::shared_ptr<SdkWrapper>  sdk_wrapper,
                                             pc_sampling_collector_t::ptr collector,
                                             source_snapshotter_t::ptr    snapshotter,
                                             code_object_writer_t::ptr    writer)
    : m_enabled(true)
    , m_settings(std::move(settings))
    , m_sdk_wrapper(std::move(sdk_wrapper))
    , m_collector(std::move(collector))
    , m_snapshotter(std::move(snapshotter))
    , m_writer(std::move(writer))
{
    Expects(m_sdk_wrapper);
}

void pc_sampling_feature_t::create_buffer(rocprofiler_context_id_t context_id)
{
    rocprofiler_buffer_id_t buffer{};
    m_sdk_wrapper->create_buffer(context_id,
                                 kBufferBytes,
                                 kBufferWatermarkBytes,
                                 ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                 &pc_sampling_feature_t::buffer_callback,
                                 this,
                                 &buffer);
    m_buffer = buffer;
}

rocprofiler_status_t pc_sampling_feature_t::configure_agent(rocprofiler_context_id_t context_id,
                                                            rocprofiler_agent_id_t   agent_id)
{
    Expects(m_buffer.has_value());
    return m_sdk_wrapper->configure_pc_sampling_service(context_id,
                                                        agent_id,
                                                        sdk_method(m_settings.mode),
                                                        m_settings.unit,
                                                        m_settings.interval,
                                                        *m_buffer);
}

void pc_sampling_feature_t::on_code_object_load(const rocprofiler_callback_tracing_code_object_load_data_t& info)
{
    m_collector->on_code_object_load(info);
}

void pc_sampling_feature_t::on_buffer_records(rocprofiler_record_header_t** headers, size_t num_headers)
{
    std::vector<pc_sample_record_t> samples;
    samples.reserve(num_headers);
    for (size_t index = 0; index < num_headers; ++index)
    {
        const auto* header = headers[index];
        if (header->category != ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING)
            continue;

        // Invalid samples hold no PC to place.
        if (header->kind == ROCPROFILER_PC_SAMPLING_RECORD_HOST_TRAP_V0_SAMPLE)
            samples.push_back(to_sample_record(
                *static_cast<const rocprofiler_pc_sampling_record_host_trap_v0_t*>(header->payload)));
        else if (header->kind == ROCPROFILER_PC_SAMPLING_RECORD_STOCHASTIC_V0_SAMPLE)
            samples.push_back(to_sample_record(
                *static_cast<const rocprofiler_pc_sampling_record_stochastic_v0_t*>(header->payload)));
    }

    std::lock_guard<std::mutex> lock(m_samples_mutex);
    m_samples.insert(m_samples.end(), samples.begin(), samples.end());
}

void pc_sampling_feature_t::buffer_callback(rocprofiler_context_id_t /*context_id*/,
                                            rocprofiler_buffer_id_t /*buffer_id*/,
                                            rocprofiler_record_header_t** headers,
                                            size_t                        num_headers,
                                            void*                         data,
                                            uint64_t /*drop_count*/)
{
    try
    {
        static_cast<pc_sampling_feature_t*>(data)->on_buffer_records(headers, num_headers);
    }
    catch (...)
    {
        std::cerr << "[rocprofiler-compute] Failed to record PC samples\n";
    }
}

void pc_sampling_feature_t::write(tool_data_t& tool_data)
{
    if (!m_enabled)
        return;

    write_pc_samples_csv(m_settings.samples_path, take_samples(), *m_sdk_wrapper);
    finalize(dispatched_symbols(tool_data));
}

std::vector<pc_sample_record_t> pc_sampling_feature_t::take_samples()
{
    if (m_buffer)
    {
        try
        {
            m_sdk_wrapper->flush_buffer(*m_buffer);
        }
        catch (const std::exception& error)
        {
            // Keep the samples that already arrived.
            std::cerr << "[rocprofiler-compute] " << error.what() << std::endl;
        }
    }

    std::lock_guard<std::mutex> lock(m_samples_mutex);
    return std::exchange(m_samples, {});
}

void pc_sampling_feature_t::finalize(const std::set<std::pair<uint64_t, std::string>>& dispatched_symbols)
{
    m_collector->finalize(*m_writer, dispatched_symbols);
    // Processes that loaded no code objects (e.g. non-GPU launchers/forks)
    // should not leave an empty artifact behind.
    if (!m_writer->empty())
    {
        m_writer->flush(m_settings.code_object_info_path);
        m_snapshotter->snapshot(m_collector->get_source_paths(), m_settings.source_snapshot_path);
    }
}
