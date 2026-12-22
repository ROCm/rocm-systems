// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once
#include <rocprofiler-sdk/rocprofiler.h>

#include <string_view>

namespace rocprofiler_compute_tool
{
class SdkWrapper
{
public:
    virtual ~SdkWrapper()                                             = default;
    virtual void create_context(rocprofiler_context_id_t* context_id) = 0;
    virtual void configure_callback_dispatch_counting_service(
        rocprofiler_context_id_t                   context_id,
        rocprofiler_dispatch_counting_service_cb_t dispatch_callback,
        void*                                      dispatch_callback_args,
        rocprofiler_dispatch_counting_record_cb_t  record_callback,
        void*                                      record_callback_args) = 0;

    virtual void configure_callback_tracing_service(rocprofiler_context_id_t            context_id,
                                                    rocprofiler_callback_tracing_kind_t kind,
                                                    const rocprofiler_tracing_operation_t* operations,
                                                    size_t operations_count,
                                                    rocprofiler_callback_tracing_cb_t callback,
                                                    void* callback_args) = 0;

    virtual void start_context(rocprofiler_context_id_t context_id) = 0;

    virtual void iterate_agent_supported_counters(rocprofiler_agent_id_t              agent_id,
                                                  rocprofiler_available_counters_cb_t cb,
                                                  void* user_data) = 0;

    virtual void query_counter_info(rocprofiler_counter_id_t              counter_id,
                                    rocprofiler_counter_info_version_id_t version,
                                    void*                                 info) = 0;

    virtual void query_counter_instance_count(rocprofiler_agent_id_t   agent_id,
                                              rocprofiler_counter_id_t counter_id,
                                              size_t*                  instance_count) = 0;

    virtual void create_counter_config(rocprofiler_agent_id_t           agent_id,
                                       rocprofiler_counter_id_t*        counters_list,
                                       size_t                           counters_count,
                                       rocprofiler_counter_config_id_t* config_id) = 0;

    virtual void query_record_counter_id(rocprofiler_counter_instance_id_t id,
                                         rocprofiler_counter_id_t*         counter_id) = 0;

    virtual void at_intercept_table_registration_hsa(rocprofiler_intercept_library_cb_t callback,
                                                     void* user_data) = 0;

    virtual void query_available_agents(rocprofiler_query_available_agents_cb_t callback,
                                        void*                                   user_data) = 0;

    /// The SDK clock, in nanoseconds, which also stamps kernel dispatches.
    virtual rocprofiler_timestamp_t get_timestamp() = 0;

    virtual void create_buffer(rocprofiler_context_id_t        context_id,
                               size_t                          size,
                               size_t                          watermark,
                               rocprofiler_buffer_policy_t     policy,
                               rocprofiler_buffer_tracing_cb_t callback,
                               void*                           callback_args,
                               rocprofiler_buffer_id_t*        buffer_id) = 0;

    virtual void flush_buffer(rocprofiler_buffer_id_t buffer_id) = 0;

    /// Returns the SDK status and does not throw. A GPU may refuse the request.
    [[nodiscard]] virtual rocprofiler_status_t configure_pc_sampling_service(
        rocprofiler_context_id_t         context_id,
        rocprofiler_agent_id_t           agent_id,
        rocprofiler_pc_sampling_method_t method,
        rocprofiler_pc_sampling_unit_t   unit,
        uint64_t                         interval,
        rocprofiler_buffer_id_t          buffer_id) = 0;

    /// The SDK enum name, or empty for a value the SDK does not know.
    virtual std::string_view pc_sampling_instruction_type_name(
        rocprofiler_pc_sampling_instruction_type_t type) = 0;

    /// The SDK enum name, or empty for a value the SDK does not know.
    virtual std::string_view pc_sampling_not_issued_reason_name(
        rocprofiler_pc_sampling_instruction_not_issued_reason_t reason) = 0;
};

class SdkWrapperImpl : public SdkWrapper
{
public:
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
    void iterate_agent_supported_counters(rocprofiler_agent_id_t              agent_id,
                                          rocprofiler_available_counters_cb_t cb,
                                          void*                               user_data) override;
    void query_counter_info(rocprofiler_counter_id_t              counter_id,
                            rocprofiler_counter_info_version_id_t version,
                            void*                                 info) override;
    void query_counter_instance_count(rocprofiler_agent_id_t   agent_id,
                                      rocprofiler_counter_id_t counter_id,
                                      size_t*                  instance_count) override;
    void create_counter_config(rocprofiler_agent_id_t           agent_id,
                               rocprofiler_counter_id_t*        counters_list,
                               size_t                           counters_count,
                               rocprofiler_counter_config_id_t* config_id) override;
    void query_record_counter_id(rocprofiler_counter_instance_id_t id,
                                 rocprofiler_counter_id_t*         counter_id) override;

    void at_intercept_table_registration_hsa(rocprofiler_intercept_library_cb_t callback,
                                             void*                              user_data) override;

    void query_available_agents(rocprofiler_query_available_agents_cb_t callback, void* user_data) override;

    rocprofiler_timestamp_t get_timestamp() override;

    void create_buffer(rocprofiler_context_id_t        context_id,
                       size_t                          size,
                       size_t                          watermark,
                       rocprofiler_buffer_policy_t     policy,
                       rocprofiler_buffer_tracing_cb_t callback,
                       void*                           callback_args,
                       rocprofiler_buffer_id_t*        buffer_id) override;

    void flush_buffer(rocprofiler_buffer_id_t buffer_id) override;

    rocprofiler_status_t configure_pc_sampling_service(rocprofiler_context_id_t         context_id,
                                                       rocprofiler_agent_id_t           agent_id,
                                                       rocprofiler_pc_sampling_method_t method,
                                                       rocprofiler_pc_sampling_unit_t   unit,
                                                       uint64_t                         interval,
                                                       rocprofiler_buffer_id_t buffer_id) override;

    std::string_view pc_sampling_instruction_type_name(rocprofiler_pc_sampling_instruction_type_t type) override;

    std::string_view pc_sampling_not_issued_reason_name(
        rocprofiler_pc_sampling_instruction_not_issued_reason_t reason) override;
};
}  // namespace rocprofiler_compute_tool
