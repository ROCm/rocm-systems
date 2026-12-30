// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "sdk_callbacks.h"

#include "gsl_assert.h"
#include "kernel_name.h"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>

using namespace rocprofiler_compute_tool;
using kernel_symbol_data_t = rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t;
using code_object_load_data_t = rocprofiler_callback_tracing_code_object_load_data_t;
using kernel_dispatch_data_t  = rocprofiler_callback_tracing_kernel_dispatch_data_t;
using marker_data_t           = rocprofiler_callback_tracing_marker_api_data_t;

namespace
{
std::vector<std::string> split_by_regex(const std::string& s, const std::string& regex_pattern)
{
    std::vector<std::string> tokens;
    std::regex               re(regex_pattern);

    // -1 indicates to return the submatches that are not part of the delimiter
    // itself
    std::sregex_token_iterator iter(s.begin(), s.end(), re, -1);
    std::sregex_token_iterator end;

    while (iter != end)
    {
        // Ensure that empty strings resulting from consecutive delimiters are not
        // added
        if (!iter->str().empty())
        {
            tokens.push_back(*iter);
        }
        ++iter;
    }
    return tokens;
}
}  // namespace

std::set<std::set<std::string>> rocprofiler_compute_tool::parse_counter_groups(const std::string& requested_counters)
{
    std::set<std::set<std::string>> counter_groups;
    for (const std::string& counters_str : split_by_regex(requested_counters, "[,]"))
    {
        if (!counters_str.empty())
        {
            auto pos = counters_str.find(':');
            if (pos != std::string::npos)
            {
                std::istringstream    ss(counters_str.substr(pos + 1));
                std::set<std::string> counters;
                for (std::string token; ss >> token;)
                {
                    counters.insert(token);
                }
                counter_groups.insert(counters);
            }
        }
    }
    return counter_groups;
}

SdkCallbacksImpl::SdkCallbacksImpl(const std::shared_ptr<SdkWrapper>& sdk_wrapper)
    : m_sdk_wrapper(sdk_wrapper)
{
    Expects(m_sdk_wrapper)
}

void SdkCallbacksImpl::dispatch_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                                         rocprofiler_counter_config_id_t*             config,
                                         void* callback_data_args)
{
    auto kernel_id = dispatch_data.dispatch_info.kernel_id;
    auto agent_id  = dispatch_data.dispatch_info.agent_id.handle;

    uint64_t kernel_dispatch_count = 0;
    {
        // Acquire unique lock for update and ensure map is updated correctly
        std::unique_lock<std::shared_mutex> lock(m_kernel_id_iteration_mutex);
        auto&                               count = m_kernel_dispatch_count_by_kernel_id[kernel_id];
        count += 1;
        kernel_dispatch_count = count;
    }

    // static cast tool
    auto*        tool_data_ptr = static_cast<std::unique_ptr<tool_data_t>*>(callback_data_args);
    tool_data_t* tool;
    {
        std::lock_guard<std::mutex> lock(tool_data_ptr->get()->mut);
        tool = tool_data_ptr->get();
    }

    // kernel filtering
    if (!is_targeted_dispatch(tool, kernel_id, kernel_dispatch_count))
    {
        return;
    }

    // check cache for existing profile for this agent
    auto search_profile_cache = [&]()
    {
        if (auto pos = m_profile_cache_per_agent.find(agent_id); pos != m_profile_cache_per_agent.end())
            return true;
        return false;
    };

    auto set_config_from_cache = [&]()
    {
        if (!search_profile_cache())
            return;
        const auto& profiles = m_profile_cache_per_agent[agent_id];

        if (!tool->iteration_multiplexing)
        {
            *config = profiles[0];
            return;
        }

        kernel_dispatch_info_t dispatch_info{dispatch_data.dispatch_info.kernel_id,
                                             dispatch_data.dispatch_info.queue_id.handle,
                                             dispatch_data.dispatch_info.workgroup_size,
                                             dispatch_data.dispatch_info.grid_size,
                                             dispatch_data.dispatch_info.group_segment_size};
        auto& profile_index = m_iteration_multiplexing_per_agent[agent_id][dispatch_info];
        *config             = profiles[profile_index];
        profile_index       = (profile_index + 1) % profiles.size();
    };

    {
        auto rlock = std::shared_lock{m_mutex};
        if (!tool->iteration_multiplexing && search_profile_cache())
        {
            *config = m_profile_cache_per_agent[agent_id][0];
            return;
        }
    }

    // get write lock to update cache
    auto wlock = std::unique_lock{m_mutex};
    if (search_profile_cache())
    {
        set_config_from_cache();
        return;
    }

    create_counter_collection_profile(tool, dispatch_data.dispatch_info.agent_id, m_profile_cache_per_agent);

    // Return the profile to collect those counters for this dispatch
    set_config_from_cache();
}

bool SdkCallbacksImpl::is_targeted_dispatch(const tool_data_t* tool, uint64_t kernel_id, uint64_t kernel_iteration)
{
    if (!tool->target_kernel_ids.empty() && !tool->target_kernel_ids.count(kernel_id))
        return false;

    if (!tool->kernel_filter_ranges.empty())
        return std::any_of(tool->kernel_filter_ranges.begin(),
                           tool->kernel_filter_ranges.end(),
                           [kernel_iteration](const auto& range)
                           {
                               return kernel_iteration >= range.first && kernel_iteration <= range.second;
                           });

    return true;
}

void SdkCallbacksImpl::create_counter_collection_profile(
    tool_data_t*                                                                tool,
    rocprofiler_agent_id_t                                                      agent_id,
    std::unordered_map<uint64_t, std::vector<rocprofiler_counter_config_id_t>>& profile_cache) const
{
    const auto counters_to_collect = parse_counter_groups(tool->requested_counters);

    // Get available counters for this agent
    std::vector<rocprofiler_counter_id_t> gpu_counters;
    m_sdk_wrapper->iterate_agent_supported_counters(
        agent_id,
        [](rocprofiler_agent_id_t, rocprofiler_counter_id_t* counters, size_t num_counters, void* user_data)
        {
            std::vector<rocprofiler_counter_id_t>* vec =
                static_cast<std::vector<rocprofiler_counter_id_t>*>(user_data);
            for (size_t i = 0; i < num_counters; i++)
            {
                vec->push_back(counters[i]);
            }
            return ROCPROFILER_STATUS_SUCCESS;
        },
        static_cast<void*>(&gpu_counters));

    std::vector<std::string>                        gpu_counter_names;
    std::map<std::string, rocprofiler_counter_id_t> gpu_counter_map;
    for (auto& counter : gpu_counters)
    {
        rocprofiler_counter_info_v0_t info;
        m_sdk_wrapper->query_counter_info(counter,
                                          ROCPROFILER_COUNTER_INFO_VERSION_0,
                                          static_cast<void*>(&info));
        gpu_counter_names.push_back(std::string(info.name));
        gpu_counter_map.insert({std::string(info.name), counter});
    }

    // Identify counters requested to collect which are available
    std::vector<std::vector<std::string>>              collect_counter_names;
    std::vector<std::vector<rocprofiler_counter_id_t>> collect_counters;
    std::vector<std::string>                           unsupported_counters;
    for (const auto& counters : counters_to_collect)
    {
        std::vector<std::string>              counter_names;
        std::vector<rocprofiler_counter_id_t> counter_ids;
        for (const auto& counter_name : counters)
        {
            if (std::find(gpu_counter_names.begin(), gpu_counter_names.end(), counter_name) !=
                gpu_counter_names.end())
            {
                counter_names.push_back(counter_name);
                counter_ids.push_back(gpu_counter_map[counter_name]);
                tool->counter_id_name_map[gpu_counter_map[counter_name].handle] = counter_name;
            }
            else
            {
                unsupported_counters.push_back(counter_name);
            }
        }
        collect_counter_names.push_back(counter_names);
        collect_counters.push_back(counter_ids);
    }

    if (!unsupported_counters.empty())
    {
        std::clog << "\033[33m[rocprofiler-compute] [" << __FUNCTION__
                  << "] WARNING: Requested counters not available: ";
        for (size_t i = 0; i < unsupported_counters.size(); ++i)
        {
            std::clog << unsupported_counters[i];
            if (i + 1 < unsupported_counters.size())
                std::clog << ", ";
        }
        std::clog << "\033[0m" << std::endl;
    }

    // Create a profile cache for the agent
    std::vector<rocprofiler_counter_config_id_t> profiles{};
    // Create a collection profile for the counters
    for (auto& collect_counters_one_iter : collect_counters)
    {
        rocprofiler_counter_config_id_t profile = {.handle = 0};
        m_sdk_wrapper->create_counter_config(agent_id,
                                             collect_counters_one_iter.data(),
                                             collect_counters_one_iter.size(),
                                             &profile);
        profiles.push_back(profile);
        profile_cache[agent_id.handle] = profiles;
    }
}

void SdkCallbacksImpl::record_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                                       rocprofiler_counter_record_t*                record_data,
                                       size_t                                       record_count,
                                       void* callback_data_args)
{
    auto*        tool_data_ptr = static_cast<std::unique_ptr<tool_data_t>*>(callback_data_args);
    tool_data_t* tool;
    {
        std::lock_guard<std::mutex> lock(tool_data_ptr->get()->mut);
        tool = tool_data_ptr->get();
    }

    // For each counter, write: dispatch_id, counter_id, counter_name,
    // counter_value
    for (size_t i = 0; i < record_count; ++i)
    {
        rocprofiler_counter_id_t counter_id{};
        m_sdk_wrapper->query_record_counter_id(record_data[i].id, &counter_id);

        // Store the counter info record in tool_data
        counter_info_record_t record{dispatch_data.dispatch_info.dispatch_id,
                                     dispatch_data.dispatch_info.kernel_id,
                                     counter_id.handle,
                                     tool->counter_id_name_map[counter_id.handle],
                                     record_data[i].counter_value};
        {
            std::lock_guard<std::mutex> lock(tool->mut);
            tool->counter_records.push_back(std::move(record));
        }
    }
}

void SdkCallbacksImpl::kernel_dispatch_callback(rocprofiler_callback_tracing_record_t record,
                                                void*                                 callback_data)
{
    if (record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH ||
        record.operation != ROCPROFILER_KERNEL_DISPATCH_COMPLETE)
        return;

    assert(callback_data);
    assert(record.payload);
    auto*       tool = static_cast<std::unique_ptr<tool_data_t>*>(callback_data)->get();
    const auto* data = static_cast<kernel_dispatch_data_t*>(record.payload);

    const auto&       info = data->dispatch_info;
    dispatch_record_t dispatch{info.dispatch_id,
                               info.agent_id.handle,
                               info.kernel_id,
                               uint64_t{info.grid_size.x} * info.grid_size.y * info.grid_size.z,
                               uint64_t{info.workgroup_size.x} * info.workgroup_size.y *
                                   info.workgroup_size.z,
                               info.group_segment_size,
                               info.private_segment_size,
                               data->start_timestamp,
                               data->end_timestamp,
                               record.correlation_id.internal};
    {
        std::lock_guard<std::mutex> lock(tool->mut);
        tool->dispatch_records.push_back(std::move(dispatch));
    }
}

void SdkCallbacksImpl::marker_callback(rocprofiler_callback_tracing_record_t record, void* callback_data)
{
    // Only ROCTX range events carry the marker payload read below.
    if (record.kind != ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_RANGE_API)
        return;

    assert(callback_data);
    assert(record.payload);
    const auto timestamp      = m_sdk_wrapper->get_timestamp();
    const auto correlation_id = record.correlation_id.internal;

    if (record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        open_range_t open_range{timestamp, range_message(record)};

        std::lock_guard<std::mutex> lock(m_open_ranges_mutex);
        m_open_ranges_by_correlation_id[correlation_id] = std::move(open_range);
        return;
    }

    if (record.phase != ROCPROFILER_CALLBACK_PHASE_EXIT)
        return;

    open_range_t open_range;
    {
        std::lock_guard<std::mutex> lock(m_open_ranges_mutex);
        auto closed = m_open_ranges_by_correlation_id.extract(correlation_id);
        // A range closed without a recorded open has no start time, so it is skipped.
        if (!closed)
            return;
        open_range = std::move(closed.mapped());
    }

    auto* tool = static_cast<std::unique_ptr<tool_data_t>*>(callback_data)->get();
    std::lock_guard<std::mutex> lock(tool->mut);
    tool->marker_records.push_back(marker_record_t{record.thread_id,
                                                   correlation_id,
                                                   open_range.start_timestamp,
                                                   timestamp,
                                                   std::move(open_range.message)});
}

void SdkCallbacksImpl::pc_sampling_callback(rocprofiler_record_header_t** headers,
                                            size_t                        num_headers,
                                            void*                         callback_data)
{
    assert(callback_data);
    auto* tool = static_cast<std::unique_ptr<tool_data_t>*>(callback_data)->get();
    tool->pc_sampling->on_buffer_records(headers, num_headers);
}

void SdkCallbacksImpl::tool_tracing_callback(rocprofiler_callback_tracing_record_t record,
                                             void*                                 callback_data)
{
    if (record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD ||
        record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT)
        return;

    assert(callback_data);
    auto* tool = static_cast<std::unique_ptr<tool_data_t>*>(callback_data)->get();

    if (record.operation == ROCPROFILER_CODE_OBJECT_LOAD)
    {
        if (tool->pc_sampling->enabled())
        {
            assert(record.payload);
            const auto* obj_data = static_cast<code_object_load_data_t*>(record.payload);
            tool->pc_sampling->on_code_object_load(*obj_data);
        }
    }
    else if (record.operation == ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER)
    {
        auto* data = static_cast<kernel_symbol_data_t*>(record.payload);

        auto symbol              = kernel_symbol_record_t{};
        symbol.kernel_name       = format_kernel_name(data->kernel_name);
        symbol.kernel_short_name = truncate_name(symbol.kernel_name);
        if (data->kernel_name)
            symbol.mangled_name = std::string{strip_kernel_descriptor_suffix(data->kernel_name)};
        symbol.code_object_id   = data->code_object_id;
        symbol.arch_vgpr_count  = data->arch_vgpr_count;
        symbol.accum_vgpr_count = data->accum_vgpr_count;
        symbol.sgpr_count       = data->sgpr_count;

        // check if regex can be found in kernel name matches regex from tool data,
        // if matches store kernel id
        // Lock before modifying target_kernel_ids
        std::lock_guard<std::mutex> lock(tool->mut);
        tool->kernel_symbols[data->kernel_id] = std::move(symbol);
        if (!tool->kernel_filter_include_regex.empty())
        {
            try
            {
                const auto& kernel_name = tool->kernel_symbols[data->kernel_id].kernel_short_name;

                std::regex re(tool->kernel_filter_include_regex);
                if (!kernel_name.empty() && std::regex_search(kernel_name, re))
                {
                    tool->target_kernel_ids.insert(data->kernel_id);
                }
            }
            catch (const std::regex_error& e)
            {
                std::cerr << "[rocprofiler-compute] [" << __FUNCTION__
                          << "] ERROR: Invalid regex in ROCPROF_KERNEL_FILTER_INCLUDE_REGEX: "
                          << tool->kernel_filter_include_regex << " : " << e.what() << std::endl;
            }
        }
        // If no regex specified, collect for all kernels
        else
        {
            tool->target_kernel_ids.insert(data->kernel_id);
        }
    }
}

void SdkCallbacksImpl::reset_session()
{
    std::unique_lock<std::shared_mutex> lock(m_kernel_id_iteration_mutex);
    m_kernel_dispatch_count_by_kernel_id.clear();
}

std::string SdkCallbacksImpl::range_message(const rocprofiler_callback_tracing_record_t& record)
{
    const auto& args    = static_cast<const marker_data_t*>(record.payload)->args;
    const char* message = nullptr;
    switch (record.operation)
    {
    case ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxMarkA:
        message = args.roctxMarkA.message;
        break;
    case ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxThreadRangeA:
        message = args.roctxThreadRangeA.message;
        break;
    case ROCPROFILER_MARKER_CORE_RANGE_API_ID_roctxProcessRangeA:
        message = args.roctxProcessRangeA.message;
        break;
    default:
        break;
    }
    return message ? message : "";
}
