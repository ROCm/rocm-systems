// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once
#include "code_object_writer.h"
#include "counters_writer.h"
#include "environ_cache.h"
#include "input_parameters.h"
#include "sdk_callbacks.h"
#include "sdk_wrapper.h"
#include "source_snapshotter.h"

#include <gmock/gmock.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

class MockInputParameters : public rocprofiler_compute_tool::InputParameters
{
public:
    std::string_view get_output_path() override;
    std::string_view get_requested_counters() override;
    std::string_view get_iteration_multiplexing() override;
    std::string_view get_kernel_filter_include_regex() override;
    std::string_view get_kernel_filter_range() override;
    std::string_view get_pc_sampling_method() override;
    std::string_view get_pc_sampling_interval() override;
    std::string_view get_ml_api_trace() override;
    std::string_view get_attach_pid() override;

    /// Does nothing, since the getters already return the latest values.
    void reload() override;

    void set_output_path(const std::string& output_path);
    void set_requested_counters(const std::string& counters);
    void set_iteration_multiplexing(const std::string& value);
    void set_kernel_filter_include_regex(const std::string& regex);
    void set_kernel_filter_range(const std::string& range);
    void set_pc_sampling_method(const std::string& method);
    void set_pc_sampling_interval(const std::string& interval);
    void set_ml_api_trace(const std::string& value);

    void unset_output_path();
    void unset_requested_counters();
    void unset_iteration_multiplexing();
    void unset_kernel_filter_include_regex();
    void unset_kernel_filter_range();

private:
    const char* m_non_empty_str               = "non empty string";
    std::string m_output_path                 = m_non_empty_str;
    std::string m_requested_counters          = m_non_empty_str;
    std::string m_iteration_multiplexing      = m_non_empty_str;
    std::string m_kernel_filter_include_regex = m_non_empty_str;
    std::string m_kernel_filter_range         = m_non_empty_str;
    std::string m_pc_sampling_method;
    std::string m_pc_sampling_interval;
    std::string m_ml_api_trace;

    bool m_output_path_set                 = true;
    bool m_requested_counters_set          = true;
    bool m_iteration_multiplexing_set      = true;
    bool m_kernel_filter_include_regex_set = true;
    bool m_kernel_filter_range_set         = true;
};

class MockSdkWrapper : public rocprofiler_compute_tool::SdkWrapper
{
public:
    struct dispatch_counting_service_info
    {
        uint64_t context                = 0;
        void*    dispatch_callback      = nullptr;
        void*    dispatch_callback_args = nullptr;
        void*    record_callback        = nullptr;
        void*    record_callback_args   = nullptr;
    };

    struct callback_tracing_service_info
    {
        uint64_t                                     context = 0;
        rocprofiler_callback_tracing_kind_t          kind    = ROCPROFILER_CALLBACK_TRACING_NONE;
        std::vector<rocprofiler_tracing_operation_t> operations;
        rocprofiler_callback_tracing_cb_t            callback      = nullptr;
        void*                                        callback_args = nullptr;
    };

    struct create_counter_config_info
    {
        std::vector<std::string> counter_names;
    };

    struct query_counter_record_info
    {
        uint64_t counter_instance_id = 0;
        uint64_t counter_id          = 0;
    };

    struct create_buffer_info
    {
        uint64_t                        context       = 0;
        rocprofiler_buffer_policy_t     policy        = ROCPROFILER_BUFFER_POLICY_NONE;
        rocprofiler_buffer_tracing_cb_t callback      = nullptr;
        void*                           callback_args = nullptr;
        uint64_t                        buffer        = 0;
    };

    struct pc_sampling_service_info
    {
        uint64_t                         context  = 0;
        uint64_t                         agent    = 0;
        rocprofiler_pc_sampling_method_t method   = ROCPROFILER_PC_SAMPLING_METHOD_NONE;
        rocprofiler_pc_sampling_unit_t   unit     = ROCPROFILER_PC_SAMPLING_UNIT_NONE;
        uint64_t                         interval = 0;
        uint64_t                         buffer   = 0;
    };

    ~MockSdkWrapper() override = default;
    void create_context(rocprofiler_context_id_t* context_id) override;
    void configure_callback_dispatch_counting_service(
        rocprofiler_context_id_t                   context_id,
        rocprofiler_dispatch_counting_service_cb_t dispatch_callback,
        void*                                      dispatch_callback_args,
        rocprofiler_dispatch_counting_record_cb_t  record_callback,
        void*                                      record_callback_args) override;
    void configure_callback_tracing_service(rocprofiler_context_id_t               context_id,
                                            rocprofiler_callback_tracing_kind_t    kind,
                                            const rocprofiler_tracing_operation_t* operations,
                                            size_t                                 operations_count,
                                            rocprofiler_callback_tracing_cb_t      callback,
                                            void* callback_args) override;
    void start_context(rocprofiler_context_id_t context_id) override;
    /// True from a start of the context until stop_all_contexts.
    bool is_context_active(rocprofiler_context_id_t context_id) override;
    void iterate_agent_supported_counters(rocprofiler_agent_id_t              agent_id,
                                          rocprofiler_available_counters_cb_t cb,
                                          void*                               user_data) override;
    void query_counter_info(rocprofiler_counter_id_t              counter_id,
                            rocprofiler_counter_info_version_id_t version,
                            void*                                 info) override;
    void create_counter_config(rocprofiler_agent_id_t           agent_id,
                               rocprofiler_counter_id_t*        counters_list,
                               size_t                           counters_count,
                               rocprofiler_counter_config_id_t* config_id) override;
    void query_record_counter_id(rocprofiler_counter_instance_id_t id,
                                 rocprofiler_counter_id_t*         counter_id) override;

    void at_intercept_table_registration_hsa(rocprofiler_intercept_library_cb_t callback,
                                             void*                              user_data) override;

    void query_available_agents(rocprofiler_query_available_agents_cb_t callback, void* user_data) override;

    /// Returns 1, 2, 3, ... so each call is one tick later than the last.
    rocprofiler_timestamp_t get_timestamp() override;

    void create_buffer(rocprofiler_context_id_t        context_id,
                       size_t                          size,
                       size_t                          watermark,
                       rocprofiler_buffer_policy_t     policy,
                       rocprofiler_buffer_tracing_cb_t callback,
                       void*                           callback_args,
                       rocprofiler_buffer_id_t*        buffer_id) override;

    /// Delivers the records set with set_records_delivered_on_flush through
    /// the buffer's callback, as the SDK does before a flush returns.
    void flush_buffer(rocprofiler_buffer_id_t buffer_id) override;

    /// Succeeds unless set_pc_sampling_refusal named the agent.
    rocprofiler_status_t configure_pc_sampling_service(rocprofiler_context_id_t         context_id,
                                                       rocprofiler_agent_id_t           agent_id,
                                                       rocprofiler_pc_sampling_method_t method,
                                                       rocprofiler_pc_sampling_unit_t   unit,
                                                       uint64_t                         interval,
                                                       rocprofiler_buffer_id_t buffer_id) override;

    std::string_view pc_sampling_instruction_type_name(rocprofiler_pc_sampling_instruction_type_t type) override;

    std::string_view pc_sampling_not_issued_reason_name(
        rocprofiler_pc_sampling_instruction_not_issued_reason_t reason) override;

    struct hsa_intercept_registration_info
    {
        rocprofiler_intercept_library_cb_t callback  = nullptr;
        void*                              user_data = nullptr;
    };

    // Test functions
    void set_available_counters(const std::vector<std::string>& counter_names);
    void set_available_agents(const std::vector<rocprofiler_agent_t>& agents);
    void set_query_available_agents_fails(bool fails);
    void set_start_context_fails(bool fails);
    /// Stands for the SDK, which stops the tool's contexts on a detach.
    void stop_all_contexts();
    void set_pc_sampling_refusal(uint64_t agent_handle, rocprofiler_status_t status);
    void set_records_delivered_on_flush(std::vector<rocprofiler_record_header_t*> headers);
    void set_instruction_type_name(rocprofiler_pc_sampling_instruction_type_t type, std::string name);
    void set_not_issued_reason_name(rocprofiler_pc_sampling_instruction_not_issued_reason_t reason,
                                    std::string                                             name);
    const std::vector<uint64_t>&                        get_created_contexts() const;
    const std::vector<uint64_t>&                        get_started_contexts() const;
    const std::vector<dispatch_counting_service_info>&  get_dispatch_counting_service_info() const;
    const std::vector<callback_tracing_service_info>&   get_callback_tracing_service_info() const;
    const std::vector<create_counter_config_info>&      get_create_counter_config_info() const;
    const std::vector<query_counter_record_info>&       get_query_counter_record_info() const;
    const std::vector<hsa_intercept_registration_info>& get_hsa_intercept_registration_info() const;
    const std::vector<create_buffer_info>&              get_create_buffer_info() const;
    const std::vector<uint64_t>&                        get_flushed_buffers() const;
    const std::vector<pc_sampling_service_info>&        get_pc_sampling_service_info() const;

private:
    std::vector<rocprofiler_counter_id_t> get_counters() const;

    std::vector<uint64_t>                        m_created_contexts;
    std::vector<uint64_t>                        m_started_contexts;
    std::set<uint64_t>                           m_active_contexts;
    bool                                         m_start_context_fails = false;
    std::vector<dispatch_counting_service_info>  m_dispatch_counting_service_info;
    std::vector<callback_tracing_service_info>   m_callback_tracing_service_info;
    std ::vector<create_counter_config_info>     m_create_counter_config_info;
    std::vector<query_counter_record_info>       m_query_counter_record_info;
    std::vector<std::string>                     m_counter_names;
    std::vector<hsa_intercept_registration_info> m_hsa_intercept_registration_info;
    std::vector<rocprofiler_agent_t>             m_available_agents;
    bool                                         m_query_available_agents_fails = false;
    rocprofiler_timestamp_t                      m_last_timestamp               = 0;
    std::vector<create_buffer_info>              m_create_buffer_info;
    std::vector<uint64_t>                        m_flushed_buffers;
    std::vector<pc_sampling_service_info>        m_pc_sampling_service_info;
    std::map<uint64_t, rocprofiler_status_t>     m_pc_sampling_refusals;
    std::vector<rocprofiler_record_header_t*>    m_records_delivered_on_flush;
    std::map<rocprofiler_pc_sampling_instruction_type_t, std::string> m_instruction_type_names;
    std::map<rocprofiler_pc_sampling_instruction_not_issued_reason_t, std::string> m_not_issued_reason_names;
};

class MockCountersWriter : public rocprofiler_compute_tool::CountersWriter
{
public:
    struct write_counters_info
    {
        std::vector<uint64_t> counter_ids;
        std::vector<uint64_t> kernel_id;
    };

    void write_counters(rocprofiler_compute_tool::tool_data_t* tool_data) override;
    const std::vector<write_counters_info>& get_write_counters_info() const;

private:
    std::vector<write_counters_info> m_write_counters_args;
};

/// An environment held by the test, in place of the process's own.
class FakeEnvironCache : public rocprofiler_compute_tool::EnvironCache
{
public:
    using values_t = std::map<std::string, std::string, std::less<>>;

    explicit FakeEnvironCache(values_t values);
    std::optional<std::string_view> get(std::string_view name) const override;

private:
    values_t m_values;
};

/// Keeps what each write was given, instead of writing a file.
class RecordingOutputWriter : public rocprofiler_compute_tool::OutputWriter
{
public:
    struct written_session_t
    {
        std::string              output_filename;
        std::vector<uint64_t>    counter_dispatch_ids;
        std::vector<uint64_t>    dispatch_ids;
        std::vector<std::string> marker_messages;
    };

    explicit RecordingOutputWriter(std::string name);

    void             write(rocprofiler_compute_tool::tool_data_t& tool_data) override;
    std::string_view name() const override;

    const std::vector<written_session_t>& get_sessions() const;

private:
    std::string                    m_name;
    std::vector<written_session_t> m_sessions;
};

class MockCodeObjectWriter : public rocprofiler_compute_tool::code_object_writer_t
{
public:
    void        start_code_obj(size_t obj_id, uint64_t load_base) override;
    void        end_code_obj() override;
    void        start_symbol(const rocprofiler_compute_tool::symbol_t& symbol) override;
    void        end_symbol() override;
    void        write_instruction(const rocprofiler_compute_tool::instruction_t& inst) override;
    std::string get_result() override;
    void        flush(const std::filesystem::path& output_file_path) override;
    bool        empty() const override;

    const std::vector<size_t>&                get_start_code_obj_ids() const;
    const std::vector<std::filesystem::path>& get_flush_calls() const;

private:
    bool                               m_empty = true;
    std::vector<size_t>                m_start_code_obj_ids;
    std::vector<std::filesystem::path> m_flush_calls;
};

class MockPcSamplingCollector : public rocprofiler_compute_tool::pc_sampling_collector_t
{
public:
    void on_code_object_load(const rocprofiler_callback_tracing_code_object_load_data_t& info) override;
    void finalize(rocprofiler_compute_tool::code_object_writer_t&   writer,
                  const std::set<std::pair<uint64_t, std::string>>& dispatched_symbols) override;
    const std::set<std::filesystem::path>& get_source_paths() const override;

    void set_has_code_objects(bool has_code_objects);
    void set_source_paths(const std::set<std::filesystem::path>& source_paths);

    std::set<std::pair<uint64_t, std::string>> last_dispatched_symbols;
    int                                        load_count     = 0;
    int                                        finalize_count = 0;

private:
    bool                            m_has_code_objects = false;
    std::set<std::filesystem::path> m_source_paths;
};

class MockSourceSnapshotter : public rocprofiler_compute_tool::source_snapshotter_t
{
public:
    struct snapshot_call_t
    {
        std::set<std::filesystem::path> source_paths;
        std::filesystem::path           destination_root;
    };

    void snapshot(const std::set<std::filesystem::path>& source_paths,
                  const std::filesystem::path&           destination_root) override;

    const std::vector<snapshot_call_t>& get_snapshot_calls() const;

private:
    std::vector<snapshot_call_t> m_snapshot_calls;
};
