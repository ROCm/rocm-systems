// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "mocks.h"

#include "gsl_assert.h"

#include <stdexcept>
#include <utility>

std::string_view MockInputParameters::get_output_path()
{
    if (!m_output_path_set || m_output_path.empty())
        return rocprofiler_compute_tool::EnvInputParameters::kDefaultOutputPath;
    return std::string_view{m_output_path};
}

std::string_view MockInputParameters::get_requested_counters()
{
    if (!m_requested_counters_set || m_requested_counters.empty())
        return rocprofiler_compute_tool::EnvInputParameters::kDefaultRequestedCounters;
    return std::string_view{m_requested_counters};
}

std::string_view MockInputParameters::get_iteration_multiplexing()
{
    if (!m_iteration_multiplexing_set || m_iteration_multiplexing.empty())
        return rocprofiler_compute_tool::EnvInputParameters::kDefaultIterationMultiplexing;
    return std::string_view{m_iteration_multiplexing};
}

std::string_view MockInputParameters::get_kernel_filter_include_regex()
{
    if (!m_kernel_filter_include_regex_set || m_kernel_filter_include_regex.empty())
        return rocprofiler_compute_tool::EnvInputParameters::kDefaultKernelFilterIncludeRegex;
    return std::string_view{m_kernel_filter_include_regex};
}

std::string_view MockInputParameters::get_kernel_filter_range()
{
    if (!m_kernel_filter_range_set || m_kernel_filter_range.empty())
        return rocprofiler_compute_tool::EnvInputParameters::kDefaultKernelFilterRange;
    return std::string_view{m_kernel_filter_range};
}

std::string_view MockInputParameters::get_pc_sampling_method()
{
    return std::string_view{m_pc_sampling_method};
}

void MockInputParameters::set_pc_sampling_method(const std::string& method)
{
    m_pc_sampling_method = method;
}

std::string_view MockInputParameters::get_pc_sampling_interval()
{
    return std::string_view{m_pc_sampling_interval};
}

void MockInputParameters::set_pc_sampling_interval(const std::string& interval)
{
    m_pc_sampling_interval = interval;
}

std::string_view MockInputParameters::get_ml_api_trace()
{
    return std::string_view{m_ml_api_trace};
}

void MockInputParameters::set_ml_api_trace(const std::string& value)
{
    m_ml_api_trace = value;
}

std::string_view MockInputParameters::get_attach_pid()
{
    return rocprofiler_compute_tool::EnvInputParameters::kDefaultAttachPid;
}

void MockInputParameters::reload() {}

void MockInputParameters::set_output_path(const std::string& output_path)
{
    m_output_path     = output_path;
    m_output_path_set = true;
}

void MockInputParameters::set_requested_counters(const std::string& counters)
{
    m_requested_counters     = counters;
    m_requested_counters_set = true;
}

void MockInputParameters::set_iteration_multiplexing(const std::string& value)
{
    m_iteration_multiplexing     = value;
    m_iteration_multiplexing_set = true;
}

void MockInputParameters::set_kernel_filter_include_regex(const std::string& regex)
{
    m_kernel_filter_include_regex     = regex;
    m_kernel_filter_include_regex_set = true;
}

void MockInputParameters::set_kernel_filter_range(const std::string& range)
{
    m_kernel_filter_range     = range;
    m_kernel_filter_range_set = true;
}

void MockInputParameters::unset_output_path()
{
    m_output_path_set = false;
}

void MockInputParameters::unset_requested_counters()
{
    m_requested_counters_set = false;
}

void MockInputParameters::unset_iteration_multiplexing()
{
    m_iteration_multiplexing_set = false;
}

void MockInputParameters::unset_kernel_filter_include_regex()
{
    m_kernel_filter_include_regex_set = false;
}

void MockInputParameters::unset_kernel_filter_range()
{
    m_kernel_filter_range_set = false;
}

/////////////////////////////////////////////////////////////////////////
// MockSdkWrapper
void MockSdkWrapper::create_context(rocprofiler_context_id_t* context_id)
{
    context_id->handle = m_created_contexts.size() + 1;
    m_created_contexts.push_back(context_id->handle);
}

void MockSdkWrapper::configure_callback_dispatch_counting_service(
    rocprofiler_context_id_t                   context_id,
    rocprofiler_dispatch_counting_service_cb_t dispatch_callback,
    void*                                      dispatch_callback_args,
    rocprofiler_dispatch_counting_record_cb_t  record_callback,
    void*                                      record_callback_args)
{
    m_dispatch_counting_service_info.push_back(
        dispatch_counting_service_info{context_id.handle,
                                       reinterpret_cast<void*>(dispatch_callback),
                                       dispatch_callback_args,
                                       reinterpret_cast<void*>(record_callback),
                                       record_callback_args});
}

void MockSdkWrapper::configure_callback_tracing_service(rocprofiler_context_id_t context_id,
                                                        rocprofiler_callback_tracing_kind_t kind,
                                                        const rocprofiler_tracing_operation_t* operations,
                                                        size_t operations_count,
                                                        rocprofiler_callback_tracing_cb_t callback,
                                                        void* callback_args)
{
    m_callback_tracing_service_info.push_back(
        callback_tracing_service_info{context_id.handle,
                                      kind,
                                      {operations, operations + operations_count},
                                      callback,
                                      callback_args});
}

void MockSdkWrapper::start_context(rocprofiler_context_id_t context_id)
{
    if (m_start_context_fails)
        throw std::runtime_error("start context failure");

    m_started_contexts.push_back(context_id.handle);
    m_active_contexts.insert(context_id.handle);
}

bool MockSdkWrapper::is_context_active(rocprofiler_context_id_t context_id)
{
    return m_active_contexts.count(context_id.handle) > 0;
}

void MockSdkWrapper::set_start_context_fails(bool fails)
{
    m_start_context_fails = fails;
}

void MockSdkWrapper::stop_all_contexts()
{
    m_active_contexts.clear();
}

void MockSdkWrapper::iterate_agent_supported_counters(rocprofiler_agent_id_t              agent_id,
                                                      rocprofiler_available_counters_cb_t cb,
                                                      void*                               user_data)
{
    auto counters = get_counters();
    cb(agent_id, counters.data(), counters.size(), user_data);
}

std::vector<rocprofiler_counter_id_t> MockSdkWrapper::get_counters() const
{
    std::vector<rocprofiler_counter_id_t> counters;
    for (uint32_t i = 0; i < m_counter_names.size(); ++i)
    {
        rocprofiler_counter_id_t counter_id{i};
        counters.push_back(counter_id);
    }
    return counters;
}

void MockSdkWrapper::query_counter_info(rocprofiler_counter_id_t              counter_id,
                                        rocprofiler_counter_info_version_id_t version,
                                        void*                                 info)
{
    Expects(counter_id.handle < m_counter_names.size());
    Expects(info);

    const auto counter_info = static_cast<rocprofiler_counter_info_v0_t*>(info);
    counter_info->id        = counter_id;
    counter_info->name      = m_counter_names[counter_id.handle].c_str();
}

void MockSdkWrapper::create_counter_config(rocprofiler_agent_id_t           agent_id,
                                           rocprofiler_counter_id_t*        counters_list,
                                           size_t                           counters_count,
                                           rocprofiler_counter_config_id_t* config_id)
{
    Expects(counters_count <= m_counter_names.size());
    create_counter_config_info info;
    for (size_t i = 0; i < counters_count; ++i)
    {
        Expects(counters_list[i].handle < m_counter_names.size());
        info.counter_names.push_back(m_counter_names[counters_list[i].handle]);
    }
    m_create_counter_config_info.push_back(info);
    config_id->handle = m_create_counter_config_info.size() - 1;
}

void MockSdkWrapper::query_record_counter_id(rocprofiler_counter_instance_id_t id,
                                             rocprofiler_counter_id_t*         counter_id)
{
    m_query_counter_record_info.push_back({id, id});
    counter_id->handle = id;
}

void MockSdkWrapper::set_available_counters(const std::vector<std::string>& counter_names)
{
    m_counter_names = counter_names;
}

const std::vector<uint64_t>& MockSdkWrapper::get_created_contexts() const
{
    return m_created_contexts;
}

const std::vector<uint64_t>& MockSdkWrapper::get_started_contexts() const
{
    return m_started_contexts;
}

const std::vector<MockSdkWrapper::dispatch_counting_service_info>&
    MockSdkWrapper::get_dispatch_counting_service_info() const
{
    return m_dispatch_counting_service_info;
}

const std::vector<MockSdkWrapper::callback_tracing_service_info>& MockSdkWrapper::get_callback_tracing_service_info() const
{
    return m_callback_tracing_service_info;
}

const std::vector<MockSdkWrapper::create_counter_config_info>& MockSdkWrapper::get_create_counter_config_info() const
{
    return m_create_counter_config_info;
}

void MockSdkWrapper::at_intercept_table_registration_hsa(rocprofiler_intercept_library_cb_t callback,
                                                         void* user_data)
{
    m_hsa_intercept_registration_info.push_back({callback, user_data});
}

const std::vector<MockSdkWrapper::hsa_intercept_registration_info>&
    MockSdkWrapper::get_hsa_intercept_registration_info() const
{
    return m_hsa_intercept_registration_info;
}

const std::vector<MockSdkWrapper::query_counter_record_info>& MockSdkWrapper::get_query_counter_record_info() const
{
    return m_query_counter_record_info;
}

void MockSdkWrapper::query_available_agents(rocprofiler_query_available_agents_cb_t callback,
                                            void*                                   user_data)
{
    if (m_query_available_agents_fails)
        throw std::runtime_error("query available agents failure");

    std::vector<const void*> agents;
    for (const auto& agent : m_available_agents)
        agents.push_back(&agent);
    callback(ROCPROFILER_AGENT_INFO_VERSION_0, agents.data(), agents.size(), user_data);
}

void MockSdkWrapper::set_available_agents(const std::vector<rocprofiler_agent_t>& agents)
{
    m_available_agents = agents;
}

void MockSdkWrapper::set_query_available_agents_fails(bool fails)
{
    m_query_available_agents_fails = fails;
}

rocprofiler_timestamp_t MockSdkWrapper::get_timestamp()
{
    return ++m_last_timestamp;
}

void MockSdkWrapper::create_buffer(rocprofiler_context_id_t context_id,
                                   size_t /*size*/,
                                   size_t /*watermark*/,
                                   rocprofiler_buffer_policy_t     policy,
                                   rocprofiler_buffer_tracing_cb_t callback,
                                   void*                           callback_args,
                                   rocprofiler_buffer_id_t*        buffer_id)
{
    buffer_id->handle = m_create_buffer_info.size() + 1;
    m_create_buffer_info.push_back(
        {context_id.handle, policy, callback, callback_args, buffer_id->handle});
}

void MockSdkWrapper::flush_buffer(rocprofiler_buffer_id_t buffer_id)
{
    m_flushed_buffers.push_back(buffer_id.handle);
    for (const auto& buffer : m_create_buffer_info)
    {
        if (buffer.buffer != buffer_id.handle || m_records_delivered_on_flush.empty())
            continue;
        buffer.callback(rocprofiler_context_id_t{buffer.context},
                        buffer_id,
                        m_records_delivered_on_flush.data(),
                        m_records_delivered_on_flush.size(),
                        buffer.callback_args,
                        0);
    }
    m_records_delivered_on_flush.clear();
}

rocprofiler_status_t MockSdkWrapper::configure_pc_sampling_service(rocprofiler_context_id_t context_id,
                                                                   rocprofiler_agent_id_t agent_id,
                                                                   rocprofiler_pc_sampling_method_t method,
                                                                   rocprofiler_pc_sampling_unit_t unit,
                                                                   uint64_t interval,
                                                                   rocprofiler_buffer_id_t buffer_id)
{
    m_pc_sampling_service_info.push_back(
        {context_id.handle, agent_id.handle, method, unit, interval, buffer_id.handle});
    const auto refusal = m_pc_sampling_refusals.find(agent_id.handle);
    return refusal == m_pc_sampling_refusals.end() ? ROCPROFILER_STATUS_SUCCESS : refusal->second;
}

std::string_view MockSdkWrapper::pc_sampling_instruction_type_name(rocprofiler_pc_sampling_instruction_type_t type)
{
    const auto name = m_instruction_type_names.find(type);
    return name == m_instruction_type_names.end() ? std::string_view{} : std::string_view{name->second};
}

std::string_view MockSdkWrapper::pc_sampling_not_issued_reason_name(
    rocprofiler_pc_sampling_instruction_not_issued_reason_t reason)
{
    const auto name = m_not_issued_reason_names.find(reason);
    return name == m_not_issued_reason_names.end() ? std::string_view{} : std::string_view{name->second};
}

void MockSdkWrapper::set_pc_sampling_refusal(uint64_t agent_handle, rocprofiler_status_t status)
{
    m_pc_sampling_refusals[agent_handle] = status;
}

void MockSdkWrapper::set_records_delivered_on_flush(std::vector<rocprofiler_record_header_t*> headers)
{
    m_records_delivered_on_flush = std::move(headers);
}

void MockSdkWrapper::set_instruction_type_name(rocprofiler_pc_sampling_instruction_type_t type,
                                               std::string                                name)
{
    m_instruction_type_names[type] = std::move(name);
}

void MockSdkWrapper::set_not_issued_reason_name(rocprofiler_pc_sampling_instruction_not_issued_reason_t reason,
                                                std::string name)
{
    m_not_issued_reason_names[reason] = std::move(name);
}

const std::vector<MockSdkWrapper::create_buffer_info>& MockSdkWrapper::get_create_buffer_info() const
{
    return m_create_buffer_info;
}

const std::vector<uint64_t>& MockSdkWrapper::get_flushed_buffers() const
{
    return m_flushed_buffers;
}

const std::vector<MockSdkWrapper::pc_sampling_service_info>& MockSdkWrapper::get_pc_sampling_service_info() const
{
    return m_pc_sampling_service_info;
}

/////////////////////////////////////////////////////////////////////////
// MockCountersWriter
void MockCountersWriter::write_counters(rocprofiler_compute_tool::tool_data_t* tool_data)
{
    write_counters_info args;
    for (const auto& counter : tool_data->counter_records)
    {
        args.counter_ids.push_back(counter.counter_id);
        args.kernel_id.push_back(counter.kernel_id);
    }
    m_write_counters_args.push_back(std::move(args));
}

const std::vector<MockCountersWriter::write_counters_info>& MockCountersWriter::get_write_counters_info() const
{
    return m_write_counters_args;
}

FakeEnvironCache::FakeEnvironCache(values_t values)
    : rocprofiler_compute_tool::EnvironCache{nullptr}
    , m_values{std::move(values)}
{
}

std::optional<std::string_view> FakeEnvironCache::get(std::string_view name) const
{
    const auto value = m_values.find(name);
    if (value == m_values.end())
        return std::nullopt;
    return std::string_view{value->second};
}

RecordingOutputWriter::RecordingOutputWriter(std::string name)
    : m_name{std::move(name)}
{
}

void RecordingOutputWriter::write(rocprofiler_compute_tool::tool_data_t& tool_data)
{
    written_session_t session;
    session.output_filename = tool_data.output_filename;
    for (const auto& record : tool_data.counter_records)
        session.counter_dispatch_ids.push_back(record.dispatch_id);
    for (const auto& record : tool_data.dispatch_records)
        session.dispatch_ids.push_back(record.dispatch_id);
    for (const auto& record : tool_data.marker_records)
        session.marker_messages.push_back(record.message);
    m_sessions.push_back(std::move(session));
}

std::string_view RecordingOutputWriter::name() const
{
    return m_name;
}

const std::vector<RecordingOutputWriter::written_session_t>& RecordingOutputWriter::get_sessions() const
{
    return m_sessions;
}

void MockCodeObjectWriter::start_code_obj(size_t obj_id, uint64_t /*load_base*/)
{
    m_empty = false;
    m_start_code_obj_ids.push_back(obj_id);
}

void MockCodeObjectWriter::end_code_obj() {}

void MockCodeObjectWriter::start_symbol(const rocprofiler_compute_tool::symbol_t& /*symbol*/)
{
    m_empty = false;
}

void MockCodeObjectWriter::end_symbol() {}

void MockCodeObjectWriter::write_instruction(const rocprofiler_compute_tool::instruction_t& /*inst*/)
{
    m_empty = false;
}

std::string MockCodeObjectWriter::get_result()
{
    return {};
}

void MockCodeObjectWriter::flush(const std::filesystem::path& output_file_path)
{
    m_flush_calls.push_back(output_file_path);
}

bool MockCodeObjectWriter::empty() const
{
    return m_empty;
}

const std::vector<size_t>& MockCodeObjectWriter::get_start_code_obj_ids() const
{
    return m_start_code_obj_ids;
}

const std::vector<std::filesystem::path>& MockCodeObjectWriter::get_flush_calls() const
{
    return m_flush_calls;
}

void MockPcSamplingCollector::on_code_object_load(
    const rocprofiler_callback_tracing_code_object_load_data_t& /*info*/)
{
    ++load_count;
}

void MockPcSamplingCollector::finalize(rocprofiler_compute_tool::code_object_writer_t& writer,
                                       const std::set<std::pair<uint64_t, std::string>>& dispatched_symbols)
{
    ++finalize_count;
    last_dispatched_symbols = dispatched_symbols;
    if (!m_has_code_objects)
        return;

    writer.start_code_obj(1, 0);
    writer.end_code_obj();
}

void MockPcSamplingCollector::set_has_code_objects(bool has_code_objects)
{
    m_has_code_objects = has_code_objects;
}

const std::set<std::filesystem::path>& MockPcSamplingCollector::get_source_paths() const
{
    return m_source_paths;
}

void MockPcSamplingCollector::set_source_paths(const std::set<std::filesystem::path>& source_paths)
{
    m_source_paths = source_paths;
}

void MockSourceSnapshotter::snapshot(const std::set<std::filesystem::path>& source_paths,
                                     const std::filesystem::path&           destination_root)
{
    m_snapshot_calls.push_back({source_paths, destination_root});
}

const std::vector<MockSourceSnapshotter::snapshot_call_t>& MockSourceSnapshotter::get_snapshot_calls() const
{
    return m_snapshot_calls;
}
