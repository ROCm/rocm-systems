// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#pragma once

#include "pc_sampling_feature.h"
#include "sdk_wrapper.h"

#include <rocprofiler-sdk/rocprofiler.h>

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rocprofiler_compute_tool
{
struct kernel_dispatch_info_t
{
    uint64_t           kernel_id;
    uint64_t           queue_id;
    rocprofiler_dim3_t workgroup_size;
    rocprofiler_dim3_t grid_size;
    uint32_t           LDS_memory_size;

    bool operator<(const kernel_dispatch_info_t other) const
    {
        return std::tie(kernel_id,
                        queue_id,
                        workgroup_size.x,
                        workgroup_size.y,
                        workgroup_size.z,
                        grid_size.x,
                        grid_size.y,
                        grid_size.z,
                        LDS_memory_size) < std::tie(other.kernel_id,
                                                    other.queue_id,
                                                    other.workgroup_size.x,
                                                    other.workgroup_size.y,
                                                    other.workgroup_size.z,
                                                    other.grid_size.x,
                                                    other.grid_size.y,
                                                    other.grid_size.z,
                                                    other.LDS_memory_size);
    }
};

/// One completed kernel dispatch. Grid and workgroup sizes are the products of
/// their three dimensions, which is the form analyze consumes.
struct dispatch_record_t
{
    uint64_t dispatch_id          = 0;
    uint64_t agent_id             = 0;
    uint64_t kernel_id            = 0;
    uint64_t grid_size            = 0;
    uint64_t workgroup_size       = 0;
    uint32_t lds_per_workgroup    = 0;
    uint32_t scratch_per_workitem = 0;
    uint64_t start_timestamp      = 0;
    uint64_t end_timestamp        = 0;
    uint64_t correlation_id       = 0;
};

/// Kernel properties that arrive once per kernel on code object load, held by
/// kernel id and joined back at analyze time.
struct kernel_symbol_record_t
{
    std::string kernel_name;
    std::string kernel_short_name;
    /// The ELF symbol name without its ".kd" suffix; with code_object_id it
    /// identifies the kernel's disassembly.
    std::string mangled_name;
    uint64_t    code_object_id   = 0;
    uint32_t    arch_vgpr_count  = 0;
    uint32_t    accum_vgpr_count = 0;
    uint32_t    sgpr_count       = 0;
};

/// A GPU agent. Keyed by its handle in tool_data_t but never written with it:
/// the SDK offsets handles randomly per process, so only node_id identifies a
/// device outside this process.
struct agent_record_t
{
    uint32_t    node_id = 0;
    std::string name;
    std::string product_name;
    /// False when ROCR_VISIBLE_DEVICES hides the GPU.
    bool hsa_visible = true;
};

/// One closed ROCTX range or mark. Kernels launched inside a range carry its
/// correlation id.
struct marker_record_t
{
    uint64_t    thread_id       = 0;
    uint64_t    correlation_id  = 0;
    uint64_t    start_timestamp = 0;
    uint64_t    end_timestamp   = 0;
    std::string message;
};

/// kernel_id is kept for the kernel filter and not written: the dispatch
/// artifact carries it.
struct counter_info_record_t
{
    uint64_t    dispatch_id = 0;
    uint64_t    kernel_id   = 0;
    uint64_t    counter_id  = 0;
    std::string counter_name;
    double      counter_value = 0.;
};

struct tool_data_t
{
    std::mutex                                           mut{};
    std::string                                          output_filename{};
    std::string                                          dispatch_filename{};
    std::string                                          kernel_symbols_filename{};
    std::string                                          agents_filename{};
    std::string                                          markers_filename{};
    std::unordered_map<uint64_t, std::string>            counter_id_name_map{};
    std::string                                          requested_counters{};
    std::string                                          kernel_filter_include_regex{};
    std::vector<std::pair<uint64_t, uint64_t>>           kernel_filter_ranges{};
    std::vector<counter_info_record_t>                   counter_records;
    std::vector<dispatch_record_t>                       dispatch_records;
    std::unordered_map<uint64_t, kernel_symbol_record_t> kernel_symbols{};
    std::unordered_map<uint64_t, agent_record_t>         agents{};
    std::vector<marker_record_t>                         marker_records;
    std::set<uint64_t>                                   target_kernel_ids{};
    bool                                                 iteration_multiplexing{false};
    bool                                                 trace_markers{false};
    pc_sampling_feature_t::ptr pc_sampling{std::make_shared<pc_sampling_feature_t>()};
    /// PC sampling was requested in an attach and no GPU accepts it.
    bool pc_sampling_unavailable{false};
};

/// Splits a ROCPROF_COUNTERS value such as "pmc: a b,pmc: c" into its counter
/// groups. They are sets because the value has no fixed counter order.
std::set<std::set<std::string>> parse_counter_groups(const std::string& requested_counters);

class SdkCallbacks
{
public:
    virtual ~SdkCallbacks() = default;

    virtual void dispatch_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,

                                   rocprofiler_counter_config_id_t* config,
                                   void*                            callback_data_args) = 0;

    virtual void record_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                                 rocprofiler_counter_record_t*                record_data,
                                 size_t                                       record_count,
                                 void* callback_data_args) = 0;

    virtual void tool_tracing_callback(rocprofiler_callback_tracing_record_t record,
                                       void*                                 callback_data) = 0;

    virtual void kernel_dispatch_callback(rocprofiler_callback_tracing_record_t record,
                                          void*                                 callback_data) = 0;

    virtual void marker_callback(rocprofiler_callback_tracing_record_t record, void* callback_data) = 0;

    virtual void pc_sampling_callback(rocprofiler_record_header_t** headers,
                                      size_t                        num_headers,
                                      void*                         callback_data) = 0;

    /// Forgets how often each kernel was dispatched, so a new attach counts from one.
    virtual void reset_session() = 0;
};

class SdkCallbacksImpl : public SdkCallbacks
{
public:
    SdkCallbacksImpl(const std::shared_ptr<SdkWrapper>& sdk_wrapper);

    void dispatch_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                           rocprofiler_counter_config_id_t*             config,
                           void* callback_data_args) override;

    void record_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                         rocprofiler_counter_record_t*                record_data,
                         size_t                                       record_count,
                         void*                                        callback_data_args) override;

    void tool_tracing_callback(rocprofiler_callback_tracing_record_t record, void* callback_data) override;

    void kernel_dispatch_callback(rocprofiler_callback_tracing_record_t record,
                                  void*                                 callback_data) override;

    void marker_callback(rocprofiler_callback_tracing_record_t record, void* callback_data) override;

    void pc_sampling_callback(rocprofiler_record_header_t** headers,
                              size_t                        num_headers,
                              void*                         callback_data) override;

    void reset_session() override;

private:
    /// A ROCTX range between its open and its close. The message is copied at
    /// the open, since the caller's string may be gone by the close.
    struct open_range_t
    {
        uint64_t    start_timestamp = 0;
        std::string message;
    };

    static bool is_targeted_dispatch(const tool_data_t* tool, uint64_t kernel_id, uint64_t kernel_iteration);
    void create_counter_collection_profile(
        tool_data_t*           tool,
        rocprofiler_agent_id_t agent_id,
        std::unordered_map<uint64_t, std::vector<rocprofiler_counter_config_id_t>>& profile_cache) const;

    std::shared_ptr<SdkWrapper>            m_sdk_wrapper;
    std::unordered_map<uint64_t, uint64_t> m_kernel_dispatch_count_by_kernel_id{};
    std::shared_mutex                      m_kernel_id_iteration_mutex;
    std::shared_mutex                      m_mutex = {};
    std::unordered_map<uint64_t, std::vector<rocprofiler_counter_config_id_t>> m_profile_cache_per_agent = {};
    std::unordered_map<uint64_t, std::map<kernel_dispatch_info_t, std::size_t>>
                                               m_iteration_multiplexing_per_agent = {};
    std::mutex                                 m_open_ranges_mutex;
    std::unordered_map<uint64_t, open_range_t> m_open_ranges_by_correlation_id{};

    static std::string range_message(const rocprofiler_callback_tracing_record_t& record);
};
}  // namespace rocprofiler_compute_tool
