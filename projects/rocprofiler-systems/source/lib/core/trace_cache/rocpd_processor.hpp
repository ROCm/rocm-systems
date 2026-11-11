// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "agent.hpp"
#include "agent_manager.hpp"
#include "common/units/data_size.hpp"
#include "core/categories.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/common_types.hpp"
#include "core/demangler.hpp"
#include "core/node_info.hpp"
#include "core/output/output_summary.hpp"
#include "core/trace_cache/counter_records.hpp"
#include "core/trace_cache/counter_schema_table.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/rocpd_helpers.hpp"
#include "core/trace_cache/sample_processor_interface.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/pmc/readers/cpu/sample.hpp"
#include "library/pmc/readers/gpu/types.hpp"
#include "library/pmc/readers/hipfile/sample.hpp"
#include "library/pmc/readers/hipfile/types.hpp"
#include "library/pmc/readers/nic/sample.hpp"
#include "library/thread_info.hpp"
#include "logger/debug.hpp"
#include "policies/profiler-hub/writer.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/version.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <unordered_set>
#include <utility>
#include <vector>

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
 * @tparam Policy Bundles the writer and its record types:
 *         `Policy::writer_t` (profiler_hub::writer_t in production, a fake in tests) and
 *         `Policy::types` (the record type bundle that writer consumes). Must satisfy
 *         policies::profiler_hub::processor_policy.
 *
 */
template <typename Policy>
class rocpd_processor_t : public sample_processor_interface
{
    // Not a requires-clause: data_types.hpp names the production specialization with
    // a forward-declared policy, where the concept cannot be checked yet.
    static_assert(policies::profiler_hub::processor_policy<Policy>,
                  "Policy does not satisfy policies::profiler_hub::processor_policy");

    using writer_t = Policy::writer_t;
    using types    = Policy::types;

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
                      std::unique_ptr<writer_t> writer);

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
    void handle(const parsed_counter_sample& sample) override;
    void handle(const gap_marker& gap) override;

private:
    /// What every PMC sample of one collector sample shares.
    struct pmc_sample_context
    {
        types::agent_unique_id_t agent_uid;
        types::event_data_t      event;
        std::uint64_t            timestamp  = 0;
        size_t                   process_id = 0;
    };

    /** One rocpd counter of a schema column, resolved once before processing. The views
     * point into the schemas held by m_counters. */
    struct counter_slot
    {
        typename types::pmc_info_unique_id_t uid;
        typename types::track_info_t         track;
        const char*                          category  = nullptr;
        bool                                 had_value = false;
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
    /** Registers the registry tracks and those of the counter schemas. */
    void register_tracks(size_t node_id, const info::process& process_info,
                         const std::vector<collection::counter_schema>& counter_schemas);
    void register_code_objects(size_t node_id, const info::process& process_info);
    void register_kernel_symbols(size_t node_id, const info::process& process_info);
    void register_queues(size_t node_id, const info::process& process_info);
    void register_streams(size_t node_id, const info::process& process_info);
    /** Registers the registry PMC info, then that of the counter schemas the registry
     * does not have; a counter PMC whose agent is unknown is skipped with a warning. */
    void register_pmc_infos(
        size_t node_id, const info::process& process_info,
        const std::vector<collection::counter_schema>& counter_schemas);
    void register_pmc_info(size_t node_id, const info::process& process_info,
                           const info::pmc& pmc_info, const agent& pmc_agent);
    void build_counter_slots();
    [[nodiscard]] counter_slot make_counter_slot(
        const collection::counter_schema& description,
        const collection::column_spec& column, size_t process_id) const;
    void insert_counter_value(const counter_slot& slot, std::uint64_t timestamp,
                              double value);

    /** The agent of a counter schema: by type index, then by id.
     * @throws std::out_of_range when neither exists */
    [[nodiscard]] const agent& find_counter_agent(agent_type  type,
                                                  std::size_t index) const;

    std::shared_ptr<metadata_registry> m_metadata;
    std::shared_ptr<agent_manager>     m_agent_manager;
    std::unique_ptr<writer_t>          m_writer;
    rocpd_output                       m_output;
    // First CPU device seen; process-level CPU metrics are emitted only for it.
    std::optional<size_t>              m_process_metrics_device_id;
    counter_schema_table<counter_slot> m_counters;
};

namespace rocpd_detail
{

// CPU and GPU pmc_info is keyed by type index; NIC pmc_info is keyed by device id.
[[nodiscard]] inline const agent&
get_pmc_agent(const agent_manager& agents, const info::pmc& pmc_info)
{
    switch(pmc_info.type)
    {
        case agent_type::cpu:
        case agent_type::gpu:
            return agents.get_agent_by_type_index(pmc_info.agent_type_index,
                                                  pmc_info.type);
        case agent_type::nic:
            return agents.get_agent_by_id(pmc_info.agent_type_index, pmc_info.type);
        default:
            throw std::logic_error(fmt::format("agent_type {} not handled",
                                               static_cast<int>(pmc_info.type)));
    }
}

[[nodiscard]] inline info::pmc
make_counter_pmc_info(const collection::counter_schema& description,
                      const collection::column_spec&    column)
{
    return { .type             = description.agent,
             .agent_type_index = description.agent_index,
             .target_arch      = description.target_arch,
             .event_code       = 0,
             .instance_id      = 0,
             .name             = column.pmc_name,
             .symbol           = column.symbol,
             .description      = column.description,
             .long_description = {},
             .component        = {},
             .units            = column.unit,
             .value_type       = k_absolute,
             .block            = column.counter.block,
             .expression       = column.counter.expression,
             .is_constant      = column.counter.is_constant ? 1U : 0U,
             .is_derived       = column.counter.is_derived ? 1U : 0U,
             .extdata          = "{}" };
}

// The counter-schema PMCs the registry does not have.
[[nodiscard]] inline std::vector<info::pmc>
new_counter_pmc_infos(const std::vector<info::pmc>&                  registry_pmcs,
                      const std::vector<collection::counter_schema>& schemas)
{
    std::unordered_set<info::pmc, info::pmc_info_hash, info::pmc_info_equal> known{
        registry_pmcs.begin(), registry_pmcs.end()
    };
    std::vector<info::pmc> result;
    for(const auto& description : schemas)
    {
        for(const auto& column : description.columns)
        {
            auto pmc_info = make_counter_pmc_info(description, column);
            if(known.insert(pmc_info).second)
            {
                result.push_back(std::move(pmc_info));
            }
        }
    }
    return result;
}

[[nodiscard]] inline std::set<info::track, info::track_less>
merge_counter_tracks(const std::vector<info::track>&                tracks,
                     const std::vector<collection::counter_schema>& schemas)
{
    std::set<info::track, info::track_less> merged{ tracks.begin(), tracks.end() };
    for(const auto& description : schemas)
    {
        for(const auto& column : description.columns)
        {
            merged.insert(info::track{ .track_name = column.rocpd_track_name,
                                       .thread_id  = std::nullopt,
                                       .extdata    = "{}" });
        }
    }
    return merged;
}

// Add output_path and output_file to the process extdata for rocpd summary CLI
[[nodiscard]] inline std::string
add_output_info_to_extdata(std::string_view extdata, const std::string& output_path)
{
    auto json = nlohmann::json::parse(extdata, nullptr, /*allow_exceptions=*/false);
    if(json.is_discarded() || !json.is_object())
    {
        if(!extdata.empty())
        {
            LOG_WARNING("Process extdata is not a valid JSON object; it will be "
                        "replaced with an empty JSON object. Original extdata: {}",
                        extdata);
        }
        json = nlohmann::json::object();
    }
    const auto path     = std::filesystem::path{ output_path };
    json["output_path"] = path.parent_path().string();
    json["output_file"] = path.filename().string();
    return json.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// Calls callback(index, value) for every entry that is not the unsupported sentinel.
template <typename Values, typename Sentinel, typename Callback>
void
for_each_supported(const Values& values, Sentinel sentinel, Callback&& callback)
{
    for(size_t i = 0; i < values.size(); ++i)
    {
        if(values[i] != sentinel)
        {
            callback(i, values[i]);
        }
    }
}

// One serialized per-core value: core id followed by the value (cpu/sample.hpp).
template <typename Value>
struct core_value
{
    size_t id{};
    Value  value{};
};

template <typename Value>
[[nodiscard]] std::vector<core_value<Value>>
deserialize_core_values(const std::vector<std::uint8_t>& buffer)
{
    std::vector<core_value<Value>> result;
    size_t                         offset = 0;
    while(offset + sizeof(Value) + sizeof(size_t) <= buffer.size())
    {
        core_value<Value> core{};
        std::memcpy(&core.id, buffer.data() + offset, sizeof(size_t));
        offset += sizeof(size_t);
        std::memcpy(&core.value, buffer.data() + offset, sizeof(Value));
        offset += sizeof(Value);
        result.push_back(core);
    }
    return result;
}

[[nodiscard]] inline auto
get_handle_from_code_object(
    const rocprofiler_callback_tracing_code_object_load_data_t& code_object)
{
#if(ROCPROFILER_VERSION >= 600)
    return code_object.agent_id.handle;
#else
    return code_object.rocp_agent.handle;
#endif
}

}  // namespace rocpd_detail

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const kernel_dispatch_sample& kds)
{
    const auto& n_info    = node_info::get_instance();
    auto const  process   = m_metadata->get_process_info();
    const auto& agent_ref = m_agent_manager->get_agent_by_handle(kds.agent_id_handle);

    auto kernel_symbol = m_metadata->get_kernel_symbol(kds.kernel_id);
    if(!kernel_symbol.has_value())
    {
        throw std::runtime_error("Kernel symbol is missing for kernel dispatch");
    }

    auto const kernel_name = rocprofsys::utility::demangle(kernel_symbol->kernel_name);

    auto const event = rocpd_helpers::make_event<types>(
        kds.correlation_id_internal, kds.correlation_id_ancestor, 0,
        tim::trait::name<tim::category::rocm_kernel_dispatch>::value);

    typename types::kernel_dispatch_data_t kernel_dispatch;
    kernel_dispatch.event                = event;
    kernel_dispatch.dispatch_id          = kds.dispatch_id;
    kernel_dispatch.start_timestamp      = kds.start_timestamp;
    kernel_dispatch.end_timestamp        = kds.end_timestamp;
    kernel_dispatch.kernel_symbol_id     = kds.kernel_id;
    kernel_dispatch.private_segment_size = kds.private_segment_size;
    kernel_dispatch.group_segment_size   = kds.group_segment_size;
    kernel_dispatch.workgroup_size_x     = kds.workgroup_size_x;
    kernel_dispatch.workgroup_size_y     = kds.workgroup_size_y;
    kernel_dispatch.workgroup_size_z     = kds.workgroup_size_z;
    kernel_dispatch.grid_size_x          = kds.grid_size_x;
    kernel_dispatch.grid_size_y          = kds.grid_size_y;
    kernel_dispatch.grid_size_z          = kds.grid_size_z;
    kernel_dispatch.name                 = kernel_name.c_str();

    auto const env = rocpd_helpers::make_trace_env_with_agent_queue_stream<types>(
        n_info.id, process.pid, kds.thread_id, agent_ref, kds.queue_id_handle,
        kds.stream_handle);

    m_writer->insert_kernel_dispatch_data(kernel_dispatch, env);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const scratch_memory_sample& sms)
{
    auto const& n_info  = node_info::get_instance();
    auto const  process = m_metadata->get_process_info();

    const auto& agent_ref = m_agent_manager->get_agent_by_handle(sms.agent_id_handle);

    auto [memory_operation, memory_type_val] =
        rocpd_helpers::parse_memory_operation_name(sms.name);
    auto extdata_json_str = fmt::format("{{\"flags\": \"{}\"}}", sms.flags);

    auto const event = rocpd_helpers::make_event<types>(
        sms.correlation_id_internal, sms.correlation_id_ancestor, 0,
        tim::trait::name<tim::category::rocm_scratch_memory>::value);

    typename types::memory_alloc_data_t alloc;
    alloc.event           = event;
    alloc.type            = memory_operation.c_str();
    alloc.level           = memory_type_val.c_str();
    alloc.start_timestamp = sms.start_timestamp;
    alloc.end_timestamp   = sms.end_timestamp;
    alloc.address         = 0;
    alloc.size            = sms.allocation_size;
    alloc.extdata         = extdata_json_str;

    auto const env = rocpd_helpers::make_trace_env_with_agent_queue_stream<types>(
        n_info.id, process.pid, sms.thread_id, agent_ref, sms.queue_id_handle,
        sms.stream_handle);

    m_writer->insert_memory_alloc_data(alloc, env);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const memory_copy_sample& mcs)
{
    auto const& n_info  = node_info::get_instance();
    auto const  process = m_metadata->get_process_info();

    const auto& dst_agent = m_agent_manager->get_agent_by_handle(mcs.dst_agent_id_handle);
    const auto& src_agent = m_agent_manager->get_agent_by_handle(mcs.src_agent_id_handle);

    auto const event = rocpd_helpers::make_event<types>(
        mcs.correlation_id_internal, mcs.correlation_id_ancestor, 0,
        tim::trait::name<tim::category::rocm_memory_copy>::value);

    typename types::memory_copy_data_t memory_copy;
    memory_copy.event           = event;
    memory_copy.start_timestamp = mcs.start_timestamp;
    memory_copy.end_timestamp   = mcs.end_timestamp;
    memory_copy.dst_agent_id    = rocpd_helpers::make_agent_uid<types>(dst_agent);
    memory_copy.dst_address     = mcs.dst_address_value;
    memory_copy.src_agent_id    = rocpd_helpers::make_agent_uid<types>(src_agent);
    memory_copy.src_address     = mcs.src_address_value;
    memory_copy.size            = mcs.bytes;
    memory_copy.name            = mcs.name;
    memory_copy.region_name     = mcs.name;

    auto env =
        rocpd_helpers::make_trace_env<types>(n_info.id, process.pid, mcs.thread_id);
    env.stream_id = mcs.stream_handle;
    env.queue_id  = 0;

    m_writer->insert_memory_copy_data(memory_copy, env);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle([[maybe_unused]] const memory_allocate_sample& mas)
{
#if(ROCPROFILER_VERSION >= 600)
    auto const& n_info  = node_info::get_instance();
    auto const  process = m_metadata->get_process_info();

    const auto invalid_context = ROCPROFILER_CONTEXT_NONE;
    if(mas.agent_id_handle != invalid_context.handle)
    {
        const auto& agent_ref = m_agent_manager->get_agent_by_handle(mas.agent_id_handle);

        auto [memory_operation, memory_type_val] =
            rocpd_helpers::parse_memory_operation_name(mas.name);

        auto const event = rocpd_helpers::make_event<types>(
            mas.correlation_id_internal, mas.correlation_id_ancestor, 0,
            tim::trait::name<tim::category::rocm_memory_allocate>::value);

        typename types::memory_alloc_data_t alloc;
        alloc.event           = event;
        alloc.type            = memory_operation;
        alloc.level           = memory_type_val;
        alloc.start_timestamp = mas.start_timestamp;
        alloc.end_timestamp   = mas.end_timestamp;
        alloc.address         = mas.address_value;
        alloc.size            = mas.allocation_size;

        auto env = rocpd_helpers::make_trace_env_with_agent<types>(
            n_info.id, process.pid, mas.thread_id, agent_ref);
        env.stream_id = mas.stream_handle;
        env.queue_id  = 0;

        m_writer->insert_memory_alloc_data(alloc, env);
    }
#endif
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const region_sample& reg_sample)
{
    auto const& n_info  = node_info::get_instance();
    auto const  process = m_metadata->get_process_info();

    auto event = rocpd_helpers::make_event<types>(reg_sample.correlation_id_internal,
                                                  reg_sample.correlation_id_ancestor, 0,
                                                  reg_sample.category.data());
    event.call_stack.push_back({});
    // call_stack and line_info are serialized JSON in the old code; in profiler-hub
    // they are structured types. For now pass the raw JSON via extdata.
    event.extdata = reg_sample.call_stack;

    typename types::region_data_t region;
    region.event           = event;
    region.start_timestamp = reg_sample.start_timestamp;
    region.end_timestamp   = reg_sample.end_timestamp;
    region.name            = reg_sample.name;

    auto const parsed_args = process_arguments_string(reg_sample.args_str);
    for(const auto& arg : parsed_args)
    {
        typename types::arg_data_t arg_data;
        arg_data.position = arg.arg_number;
        arg_data.type     = arg.arg_type;
        arg_data.name     = arg.arg_name;
        arg_data.value    = arg.arg_value;
        region.args.push_back(arg_data);
    }

    auto const env = rocpd_helpers::make_trace_env<types>(n_info.id, process.pid,
                                                          reg_sample.thread_id);
    m_writer->insert_region_data(region, env);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const backtrace_region_sample& bts)
{
    auto const& n_info  = node_info::get_instance();
    auto const  process = m_metadata->get_process_info();

    auto event = rocpd_helpers::make_event<types>(0, 0, 0, bts.category.data());
    event.call_stack.push_back({});
    // call_stack and line_info are serialized JSON in the old code; in profiler-hub
    // they are structured types. For now pass the raw JSON via extdata.
    event.extdata = bts.call_stack;

    typename types::region_data_t region;
    region.event           = event;
    region.start_timestamp = bts.start_timestamp;
    region.end_timestamp   = bts.end_timestamp;
    region.name            = bts.name;

    auto env =
        rocpd_helpers::make_trace_env<types>(n_info.id, process.pid, bts.thread_id);
    env.track_name = bts.track_name;

    m_writer->insert_region_data(region, env);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const in_time_sample& its)
{
    const auto& process_info = m_metadata->get_process_info();
    const auto& agent_ref =
        m_agent_manager->get_agent_by_type_index(its.device_id, agent_type::cpu);

    auto event = rocpd_helpers::make_event<types>(
        its.stack_id, its.parent_stack_id, its.correlation_id, its.track_name.data());
    event.extdata = its.event_metadata;

    typename types::pmc_event_data_t pmc_data;
    pmc_data.event = event;
    pmc_data.value = 0.0;

    typename types::track_info_t track;
    track.name       = its.track_name;
    track.node_id    = node_info::get_instance().id;
    track.process_id = process_info.pid;

    typename types::sample_data_t sample;
    sample.timestamp = its.timestamp_ns;
    sample.track     = track;
    pmc_data.sample  = sample;

    typename types::pmc_info_unique_id_t pmc_uid;
    pmc_uid.name     = its.track_name;
    pmc_uid.agent_id = rocpd_helpers::make_agent_uid<types>(agent_ref);

    m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const pmc_event_with_sample& pmc)
{
    const auto& process_info = m_metadata->get_process_info();
    const auto& agent_ref    = m_agent_manager->get_agent_by_type_index(
        pmc.device_id, static_cast<agent_type>(pmc.device_type));

    auto event = rocpd_helpers::make_event<types>(
        pmc.stack_id, pmc.parent_stack_id, pmc.correlation_id, pmc.track_name.data());
    event.extdata = pmc.event_metadata;

    typename types::pmc_event_data_t pmc_data;
    pmc_data.event   = event;
    pmc_data.value   = pmc.value;
    pmc_data.extdata = pmc.event_metadata;

    typename types::track_info_t track;
    track.name       = pmc.track_name;
    track.node_id    = node_info::get_instance().id;
    track.process_id = process_info.pid;
    track.thread_id  = pmc.system_tid;

    typename types::sample_data_t sample;
    sample.timestamp = pmc.timestamp_ns;
    sample.track     = track;
    pmc_data.sample  = sample;

    typename types::pmc_info_unique_id_t pmc_uid;
    pmc_uid.name     = pmc.pmc_info_name;
    pmc_uid.agent_id = rocpd_helpers::make_agent_uid<types>(agent_ref);

    m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_pmc_sample(const pmc_sample_context& context,
                                             std::string_view          pmc_name,
                                             std::string_view track_name, double value)
{
    typename types::pmc_event_data_t pmc_data;
    pmc_data.event = context.event;
    pmc_data.value = value;

    typename types::track_info_t track;
    track.name       = track_name;
    track.node_id    = node_info::get_instance().id;
    track.process_id = context.process_id;

    typename types::sample_data_t sample;
    sample.timestamp = context.timestamp;
    sample.track     = track;
    pmc_data.sample  = sample;

    typename types::pmc_info_unique_id_t pmc_uid;
    pmc_uid.name     = pmc_name;
    pmc_uid.agent_id = context.agent_uid;

    m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const gpu_pmc_sample& gpu_pmc)
{
    const auto& agent_ref =
        m_agent_manager->get_agent_by_type_index(gpu_pmc.device_id, agent_type::gpu);
    const pmc_sample_context context{
        .agent_uid = rocpd_helpers::make_agent_uid<types>(agent_ref),
        .event     = rocpd_helpers::make_event<types>(
            0, 0, 0, tim::trait::name<tim::category::amd_smi>::value),
        .timestamp  = gpu_pmc.timestamp,
        .process_id = static_cast<size_t>(m_metadata->get_process_info().pid)
    };

    insert_gpu_scalar_metrics(context, gpu_pmc);
    insert_gpu_xcp_metrics(context, gpu_pmc);
    insert_gpu_device_level_metrics(context, gpu_pmc);
    insert_gpu_link_metrics(context, gpu_pmc);
}

template <typename Policy>
template <typename Category>
void
rocpd_processor_t<Policy>::insert_gpu_scalar(const pmc_sample_context& context,
                                             bool is_enabled, double value)
{
    if(is_enabled)
    {
        insert_pmc_sample(context, tim::trait::name<Category>::value,
                          info::format_track_name<Category>(), value);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_gpu_scalar_metrics(const pmc_sample_context& context,
                                                     const gpu_pmc_sample&     gpu_pmc)
{
    const auto& values  = gpu_pmc.metric_values;
    const auto& enabled = gpu_pmc.enabled_metric;

    insert_gpu_scalar<tim::category::amd_smi_gfx_busy>(context, enabled.bits.gfx_activity,
                                                       values.gfx_activity);
    insert_gpu_scalar<tim::category::amd_smi_umc_busy>(context, enabled.bits.umc_activity,
                                                       values.umc_activity);
    insert_gpu_scalar<tim::category::amd_smi_mm_busy>(context, enabled.bits.mm_activity,
                                                      values.mm_activity);
    insert_gpu_scalar<tim::category::amd_smi_temp>(
        context, enabled.bits.hotspot_temperature || enabled.bits.edge_temperature,
        enabled.bits.hotspot_temperature ? values.hotspot_temperature
                                         : values.edge_temperature);
    insert_gpu_scalar<tim::category::amd_smi_power>(
        context, enabled.bits.current_socket_power || enabled.bits.average_socket_power,
        pmc::readers::gpu::select_socket_power(enabled, values));
    insert_gpu_scalar<tim::category::amd_smi_memory_usage>(
        context, enabled.bits.memory_usage,
        common::units::data_size_cast<common::units::megabytes>(
            common::units::bytes{ static_cast<double>(values.memory_usage) })
            .count());
    insert_gpu_scalar<tim::category::amd_smi_sdma_usage>(context, enabled.bits.sdma_usage,
                                                         values.sdma_usage);
    insert_gpu_scalar<tim::category::amd_smi_gfx_clock>(context, enabled.bits.gfx_clock,
                                                        values.gfx_clock_mhz);
    insert_gpu_scalar<tim::category::amd_smi_mem_clock>(context, enabled.bits.mem_clock,
                                                        values.mem_clock_mhz);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_gpu_xcp_metrics(const pmc_sample_context& context,
                                                  const gpu_pmc_sample&     gpu_pmc)
{
    const auto& xcp_stats = gpu_pmc.metric_values.xcp_stats;
    const auto& enabled   = gpu_pmc.enabled_metric;

    auto const insert_engines = [&]<typename Category>(size_t xcp, const auto& engines) {
        rocpd_detail::for_each_supported(
            engines, pmc::readers::gpu::METRIC_VALUE_NOT_SUPPORTED_16,
            [&](size_t engine, auto value) {
                auto const name = info::format_track_name<Category>(
                    static_cast<int>(xcp), static_cast<int>(engine));
                insert_pmc_sample(context, name, name, static_cast<double>(value));
            });
    };

    if(enabled.bits.vcn_busy)
    {
        for(size_t xcp = 0; xcp < xcp_stats.size(); ++xcp)
        {
            insert_engines.template operator()<tim::category::amd_smi_vcn_activity>(
                xcp, xcp_stats[xcp].vcn_busy);
        }
    }
    if(enabled.bits.jpeg_busy)
    {
        for(size_t xcp = 0; xcp < xcp_stats.size(); ++xcp)
        {
            insert_engines.template operator()<tim::category::amd_smi_jpeg_activity>(
                xcp, xcp_stats[xcp].jpeg_busy);
        }
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_gpu_device_level_metrics(
    const pmc_sample_context& context, const gpu_pmc_sample& gpu_pmc)
{
    const auto& values  = gpu_pmc.metric_values;
    const auto& enabled = gpu_pmc.enabled_metric;

    auto const insert_engines = [&](std::string_view base_name, bool is_enabled,
                                    const auto& engines) {
        if(!is_enabled)
        {
            return;
        }
        rocpd_detail::for_each_supported(
            engines, pmc::readers::gpu::METRIC_VALUE_NOT_SUPPORTED_16,
            [&](size_t engine, auto value) {
                auto const name = fmt::format("{}_{}", base_name, engine);
                insert_pmc_sample(context, name, name, static_cast<double>(value));
            });
    };

    insert_engines(info::format_track_name<tim::category::amd_smi_vcn_activity>(),
                   enabled.bits.vcn_activity, values.vcn_activity);
    insert_engines(info::format_track_name<tim::category::amd_smi_jpeg_activity>(),
                   enabled.bits.jpeg_activity, values.jpeg_activity);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_gpu_link_metrics(const pmc_sample_context& context,
                                                   const gpu_pmc_sample&     gpu_pmc)
{
    const auto& values  = gpu_pmc.metric_values;
    const auto& enabled = gpu_pmc.enabled_metric;

    insert_gpu_scalar<tim::category::amd_smi_pcie_link_width>(context, enabled.bits.pcie,
                                                              values.pcie.link.width);
    insert_gpu_scalar<tim::category::amd_smi_pcie_link_speed>(context, enabled.bits.pcie,
                                                              values.pcie.link.speed);
    insert_gpu_scalar<tim::category::amd_smi_pcie_bandwidth_acc>(
        context, enabled.bits.pcie, values.pcie.bandwidth.acc);
    insert_gpu_scalar<tim::category::amd_smi_pcie_bandwidth_inst>(
        context, enabled.bits.pcie, values.pcie.bandwidth.inst);
    insert_gpu_scalar<tim::category::amd_smi_xgmi_link_width>(context, enabled.bits.xgmi,
                                                              values.xgmi.link.width);
    insert_gpu_scalar<tim::category::amd_smi_xgmi_link_speed>(context, enabled.bits.xgmi,
                                                              values.xgmi.link.speed);

    if(!enabled.bits.xgmi)
    {
        return;
    }

    auto const insert_links = [&](std::string_view base_name, const auto& links) {
        rocpd_detail::for_each_supported(
            links, pmc::readers::gpu::METRIC_VALUE_NOT_SUPPORTED_64,
            [&](size_t link, auto value) {
                insert_pmc_sample(context, info::format_link_pmc_name(base_name, link),
                                  info::format_link_track_name(base_name, link),
                                  static_cast<double>(value));
            });
    };

    const auto& data_acc = values.xgmi.data_acc;
    insert_links(tim::trait::name<tim::category::amd_smi_xgmi_read_data>::value,
                 data_acc.read);
    insert_links(tim::trait::name<tim::category::amd_smi_xgmi_write_data>::value,
                 data_acc.write);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle([[maybe_unused]] const ainic_pmc_sample& nic_sample)
{
    // Insert NIC RDMA metrics into rocpd database
    const auto* name         = tim::trait::name<tim::category::amd_smi_nic>::value;
    const auto& process_info = m_metadata->get_process_info();
    const auto& nic_agent =
        m_agent_manager->get_agent_by_id(nic_sample.device_id, agent_type::nic);
    const auto agent_uid = rocpd_helpers::make_agent_uid<types>(nic_agent);

    auto event = rocpd_helpers::make_event<types>(0, 0, 0, name);

    auto const insert_event_and_sample = [&](bool is_enabled, const char* pmc_name,
                                             const char*   track_name,
                                             std::uint64_t value) {
        if(!is_enabled)
        {
            return;
        }

        LOG_TRACE("Inserting metric: pmc_name: {}, track_name: {}, value: {}", pmc_name,
                  track_name, value);

        typename types::pmc_event_data_t pmc_data;
        pmc_data.event = event;
        pmc_data.value = static_cast<double>(value);

        typename types::track_info_t track;
        track.name       = track_name;
        track.node_id    = node_info::get_instance().id;
        track.process_id = process_info.pid;

        typename types::sample_data_t sample;
        sample.timestamp = nic_sample.timestamp;
        sample.track     = track;
        pmc_data.sample  = sample;

        typename types::pmc_info_unique_id_t pmc_uid;
        pmc_uid.name     = pmc_name;
        pmc_uid.agent_id = agent_uid;

        m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
    };

    const auto& mtrcs   = nic_sample.metric_values;
    const auto& enabled = nic_sample.enabled_metric;

    insert_event_and_sample(
        enabled.bits.rx_rdma_ucast_bytes,
        tim::trait::name<tim::category::amd_smi_nic_rx_ucast_bytes>::value,
        "ainic_rx_rdma_ucast_bytes", mtrcs.rx_rdma_ucast_bytes);
    insert_event_and_sample(
        enabled.bits.tx_rdma_ucast_bytes,
        tim::trait::name<tim::category::amd_smi_nic_tx_ucast_bytes>::value,
        "ainic_tx_rdma_ucast_bytes", mtrcs.tx_rdma_ucast_bytes);
    insert_event_and_sample(
        enabled.bits.rx_rdma_ucast_pkts,
        tim::trait::name<tim::category::amd_smi_nic_rx_ucast_pkts>::value,
        "ainic_rx_rdma_ucast_pkts", mtrcs.rx_rdma_ucast_pkts);
    insert_event_and_sample(
        enabled.bits.tx_rdma_ucast_pkts,
        tim::trait::name<tim::category::amd_smi_nic_tx_ucast_pkts>::value,
        "ainic_tx_rdma_ucast_pkts", mtrcs.tx_rdma_ucast_pkts);
    insert_event_and_sample(
        enabled.bits.rx_rdma_cnp_pkts,
        tim::trait::name<tim::category::amd_smi_nic_rx_cnp_pkts>::value,
        "ainic_rx_rdma_cnp_pkts", mtrcs.rx_rdma_cnp_pkts);
    insert_event_and_sample(
        enabled.bits.tx_rdma_cnp_pkts,
        tim::trait::name<tim::category::amd_smi_nic_tx_cnp_pkts>::value,
        "ainic_tx_rdma_cnp_pkts", mtrcs.tx_rdma_cnp_pkts);
    insert_event_and_sample(
        enabled.bits.tx_rdma_ack_timeout,
        tim::trait::name<tim::category::amd_smi_nic_tx_rdma_ack_timeout>::value,
        "ainic_tx_rdma_ack_timeout", mtrcs.tx_rdma_ack_timeout);
    insert_event_and_sample(
        enabled.bits.resp_tx_pkt_seq_err,
        tim::trait::name<tim::category::amd_smi_nic_resp_tx_pkt_seq_err>::value,
        "ainic_resp_tx_pkt_seq_err", mtrcs.resp_tx_pkt_seq_err);
    insert_event_and_sample(
        enabled.bits.req_rx_pkt_seq_err,
        tim::trait::name<tim::category::amd_smi_nic_req_rx_pkt_seq_err>::value,
        "ainic_req_rx_pkt_seq_err", mtrcs.req_rx_pkt_seq_err);
    insert_event_and_sample(
        enabled.bits.req_rx_impl_nak_seq_err,
        tim::trait::name<tim::category::amd_smi_nic_req_rx_impl_nak_seq_err>::value,
        "ainic_req_rx_impl_nak_seq_err", mtrcs.req_rx_impl_nak_seq_err);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const hipfile_pmc_sample& hipfile_sample)
{
    namespace collector = pmc::readers::hipfile;

    const auto* name         = tim::trait::name<tim::category::hipfile>::value;
    const auto& process_info = m_metadata->get_process_info();
    const auto& agent_ref    = m_agent_manager->get_agent_by_type_index(
        hipfile_sample.device_id, agent_type::gpu);

    const auto agent_uid = rocpd_helpers::make_agent_uid<types>(agent_ref);
    const auto event     = rocpd_helpers::make_event<types>(0, 0, 0, name);

    const auto enabled = hipfile_sample.enabled_metric.value;

    for(const auto& metric : collector::METRIC_TABLE)
    {
        if((enabled & (1U << metric.bit)) == 0U)
        {
            continue;
        }

        // track_info_t::name and pmc_info_unique_id_t::name are string_views, so both
        // strings must outlive the insert call rather than being built in place.
        const auto track_label =
            collector::track_name(hipfile_sample.device_id, metric.suffix);
        const auto pmc_identifier = collector::pmc_name(metric.suffix);

        typename types::pmc_event_data_t pmc_data;
        pmc_data.event = event;
        pmc_data.value = metric.value(hipfile_sample.metric_values);

        // Display label for the counter track; the device-independent identifier that
        // RocPD joins on goes in the PMC unique id below.
        typename types::track_info_t track;
        track.name       = track_label;
        track.node_id    = node_info::get_instance().id;
        track.process_id = process_info.pid;

        typename types::sample_data_t sample;
        sample.timestamp = hipfile_sample.timestamp;
        sample.track     = track;
        pmc_data.sample  = sample;

        typename types::pmc_info_unique_id_t pmc_uid;
        pmc_uid.name     = pmc_identifier;
        pmc_uid.agent_id = agent_uid;

        m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(
    [[maybe_unused]] const gpu_perf_counter_sample& gpu_perf_counter)
{
    if(gpu_perf_counter.entries.empty())
    {
        return;
    }

    const auto* name         = "rocm_counter_collection";
    const auto& process_info = m_metadata->get_process_info();
    const auto& agent_ref    = m_agent_manager->get_agent_by_type_index(
        gpu_perf_counter.device_id, agent_type::gpu);
    const auto agent_uid = rocpd_helpers::make_agent_uid<types>(agent_ref);
    auto const event     = rocpd_helpers::make_event<types>(0, 0, 0, name);

    for(const auto& entry : gpu_perf_counter.entries)
    {
        auto name_info = m_metadata->find_gpu_perf_counter_by_id(
            gpu_perf_counter.device_id, entry.counter_id);
        if(!name_info)
        {
            continue;
        }

        const auto& info = name_info->get();

        typename types::pmc_event_data_t pmc_data;
        pmc_data.event = event;
        pmc_data.value = entry.value;

        typename types::track_info_t track;
        track.name       = info.track_name.c_str();
        track.node_id    = node_info::get_instance().id;
        track.process_id = process_info.pid;

        typename types::sample_data_t sample;
        sample.timestamp = gpu_perf_counter.timestamp;
        sample.track     = track;
        pmc_data.sample  = sample;

        typename types::pmc_info_unique_id_t pmc_uid;
        pmc_uid.name     = info.pmc_info_name;
        pmc_uid.agent_id = agent_uid;

        m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const cpu_pmc_sample& cpu_pmc_smpl)
{
    const auto  device_id = static_cast<size_t>(cpu_pmc_smpl.device_id);
    const auto& agent_ref =
        m_agent_manager->get_agent_by_type_index(device_id, agent_type::cpu);
    const pmc_sample_context context{
        .agent_uid = rocpd_helpers::make_agent_uid<types>(agent_ref),
        .event     = rocpd_helpers::make_event<types>(
            0, 0, 0, tim::trait::name<tim::category::cpu_freq>::value),
        .timestamp  = cpu_pmc_smpl.timestamp,
        .process_id = static_cast<size_t>(m_metadata->get_process_info().pid)
    };

    // Process-level metrics are global: emit them only from the first device seen.
    if(!m_process_metrics_device_id)
    {
        m_process_metrics_device_id = device_id;
    }
    if(device_id == *m_process_metrics_device_id)
    {
        insert_cpu_process_metrics(context, cpu_pmc_smpl);
    }
    insert_cpu_core_metrics(context, cpu_pmc_smpl);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_cpu_process_metrics(const pmc_sample_context& context,
                                                      const cpu_pmc_sample& cpu_pmc_smpl)
{
    const auto& enabled = cpu_pmc_smpl.enabled_metric;
    const auto& process = cpu_pmc_smpl.process_data;

    auto const insert_metric = [&]<typename Category>(bool is_enabled, double value) {
        if(is_enabled)
        {
            insert_pmc_sample(context, tim::trait::name<Category>::value,
                              tim::trait::name<Category>::value, value);
        }
    };
    auto const to_megabytes = [](auto bytes) {
        return common::units::data_size_cast<common::units::megabytes>(
                   common::units::bytes{ static_cast<double>(bytes) })
            .count();
    };
    auto const to_seconds = [](auto microseconds) {
        return std::chrono::duration<double>{
            std::chrono::microseconds{ microseconds }
        }.count();
    };

    insert_metric.template operator()<tim::category::process_page>(
        enabled.bits.page_rss, to_megabytes(process.page_rss));
    insert_metric.template operator()<tim::category::process_virt>(
        enabled.bits.virt_mem, to_megabytes(process.virt_mem));
    insert_metric.template operator()<tim::category::process_peak>(
        enabled.bits.peak_rss, to_megabytes(process.peak_rss));
    insert_metric.template operator()<tim::category::process_context_switch>(
        enabled.bits.ctx_switches, static_cast<double>(process.context_switches));
    insert_metric.template operator()<tim::category::process_page_fault>(
        enabled.bits.page_faults, static_cast<double>(process.page_faults));
    insert_metric.template operator()<tim::category::process_user_mode_time>(
        enabled.bits.user_time, to_seconds(process.user_mode_time));
    insert_metric.template operator()<tim::category::process_kernel_mode_time>(
        enabled.bits.kernel_time, to_seconds(process.kernel_mode_time));
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_cpu_core_metrics(const pmc_sample_context& context,
                                                   const cpu_pmc_sample&     cpu_pmc_smpl)
{
    const auto& enabled   = cpu_pmc_smpl.enabled_metric;
    const auto  device_id = cpu_pmc_smpl.device_id;

    auto const insert_cores = [&](std::string_view base_name, const auto& cores) {
        for(const auto& core : cores)
        {
            auto const name =
                fmt::format("{} [{}] Core [{}]", base_name, device_id, core.id);
            insert_pmc_sample(context, name, name, static_cast<double>(core.value));
        }
    };

    if(enabled.bits.frequency)
    {
        insert_cores(tim::trait::name<tim::category::cpu_freq>::value,
                     rocpd_detail::deserialize_core_values<float>(cpu_pmc_smpl.freqs));
    }
    if(enabled.bits.load)
    {
        insert_cores(tim::trait::name<tim::category::cpu_load>::value,
                     rocpd_detail::deserialize_core_values<double>(cpu_pmc_smpl.loads));
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const parsed_counter_sample& sample)
{
    m_counters.for_each_value(sample, [this, &sample](counter_slot& slot, double value) {
        insert_counter_value(slot, sample.timestamp_ns, value);
        slot.had_value = true;
    });
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const gap_marker& gap)
{
    // columns that never had a value get no zero
    m_counters.for_each_slot([this, &gap](const counter_slot& slot) {
        if(slot.had_value)
        {
            insert_counter_value(slot, gap.begin_ns, 0.0);
        }
    });
}

template <typename Policy>
void
rocpd_processor_t<Policy>::insert_counter_value(const counter_slot& slot,
                                                std::uint64_t timestamp, double value)
{
    typename types::pmc_event_data_t pmc_data;
    pmc_data.event            = rocpd_helpers::make_event<types>(0, 0, 0, slot.category);
    pmc_data.value            = value;
    pmc_data.sample.timestamp = timestamp;
    pmc_data.sample.track     = slot.track;
    m_writer->insert_pmc_event_data(pmc_data, slot.uid);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::build_counter_slots()
{
    const auto process_id = static_cast<size_t>(m_metadata->get_process_info().pid);
    m_counters.build(m_metadata->get_counter_schemas(),
                     [this, process_id](const collection::counter_schema& description,
                                        const collection::column_spec&    column) {
                         return make_counter_slot(description, column, process_id);
                     });
}

template <typename Policy>
typename rocpd_processor_t<Policy>::counter_slot
rocpd_processor_t<Policy>::make_counter_slot(
    const collection::counter_schema& description, const collection::column_spec& column,
    size_t process_id) const
{
    const agent& pmc_agent =
        find_counter_agent(description.agent, description.agent_index);

    counter_slot slot;
    slot.uid.name         = column.pmc_name;
    slot.uid.agent_id     = rocpd_helpers::make_agent_uid<types>(pmc_agent);
    slot.track.name       = column.rocpd_track_name;
    slot.track.node_id    = node_info::get_instance().id;
    slot.track.process_id = process_id;
    slot.category         = description.event_category.c_str();
    return slot;
}

template <typename Policy>
const agent&
rocpd_processor_t<Policy>::find_counter_agent(agent_type type, std::size_t index) const
{
    try
    {
        return m_agent_manager->get_agent_by_type_index(index, type);
    } catch(const std::out_of_range&)
    {
        return m_agent_manager->get_agent_by_id(index, type);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::handle(const kfd_sample& kfd)
{
    auto const& n_info       = node_info::get_instance();
    auto const  process_info = m_metadata->get_process_info();

    auto event    = rocpd_helpers::make_event<types>(0, 0, 0, kfd.category.data());
    event.extdata = kfd.event_metadata;

    typename types::region_data_t region;
    region.event           = event;
    region.start_timestamp = kfd.start_timestamp;
    region.end_timestamp   = kfd.end_timestamp;
    region.name            = kfd.name;

    auto const parsed_args = process_arguments_string(kfd.args_str);
    for(const auto& arg : parsed_args)
    {
        typename types::arg_data_t arg_data;
        arg_data.position = arg.arg_number;
        arg_data.type     = arg.arg_type;
        arg_data.name     = arg.arg_name;
        arg_data.value    = arg.arg_value;
        region.args.push_back(arg_data);
    }

    auto const env =
        rocpd_helpers::make_trace_env<types>(n_info.id, process_info.pid, kfd.thread_id);
    m_writer->insert_region_data(region, env);

    const auto& agent_ref = m_agent_manager->get_agent_by_type_index(
        kfd.device_id, static_cast<agent_type>(kfd.device_type));

    typename types::pmc_event_data_t pmc_data;
    pmc_data.event = event;
    pmc_data.value = kfd.value;

    typename types::track_info_t track;
    track.name       = kfd.track_name;
    track.node_id    = n_info.id;
    track.process_id = process_info.pid;
    if(kfd.system_tid.has_value())
    {
        track.thread_id = kfd.system_tid.value();
    }

    typename types::sample_data_t sample;
    sample.timestamp = kfd.start_timestamp;
    sample.track     = track;
    pmc_data.sample  = sample;

    typename types::pmc_info_unique_id_t pmc_uid;
    pmc_uid.name     = kfd.pmc_info_name;
    pmc_uid.agent_id = rocpd_helpers::make_agent_uid<types>(agent_ref);

    m_writer->insert_pmc_event_data(pmc_data, pmc_uid);
}

template <typename Policy>
rocpd_processor_t<Policy>::rocpd_processor_t(std::shared_ptr<metadata_registry> metadata,
                                             std::shared_ptr<agent_manager> agent_mngr,
                                             rocpd_output                   output,
                                             std::unique_ptr<writer_t>      writer)
: sample_processor_interface()
, m_metadata(std::move(metadata))
, m_agent_manager(std::move(agent_mngr))
, m_writer(std::move(writer))
, m_output(std::move(output))
{
    if(!m_writer)
    {
        throw std::invalid_argument("rocpd_processor_t requires a writer");
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::prepare_for_processing()
{
    LOG_DEBUG("Preparing rocpd processor for processing");
    post_process_metadata();
    build_counter_slots();
    LOG_TRACE("Rocpd processor prepared for processing");
}

template <typename Policy>
void
rocpd_processor_t<Policy>::finalize_processing()
{
    LOG_DEBUG("Finalizing rocpd processor");
    m_writer->flush_in_memory_data_to_disk();
    output::registry::instance().register_file(m_output.path, m_output.pid);
    LOG_INFO("Rocpd processor finalized successfully");
}

template <typename Policy>
void
rocpd_processor_t<Policy>::post_process_metadata()
{
    LOG_DEBUG("Post-processing metadata for rocpd");
    auto const n_info       = node_info::get_instance();
    auto const process_info = m_metadata->get_process_info();
    register_node(n_info);
    register_process(n_info.id, process_info);
    register_agents(n_info.id, process_info);
    register_strings();
    register_threads(n_info.id, process_info);
    auto const counter_schemas = m_metadata->get_counter_schemas();
    register_tracks(n_info.id, process_info, counter_schemas);
    register_code_objects(n_info.id, process_info);
    register_kernel_symbols(n_info.id, process_info);
    register_queues(n_info.id, process_info);
    register_streams(n_info.id, process_info);
    register_pmc_infos(n_info.id, process_info, counter_schemas);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_node(const node_info& n_info)
{
    typename types::node_info_t node;
    node.node_id       = n_info.id;
    node.hash          = n_info.hash;
    node.machine_id    = n_info.machine_id;
    node.system_name   = n_info.system_name;
    node.hostname      = n_info.node_name;
    node.release       = n_info.release;
    node.version       = n_info.version;
    node.hardware_name = n_info.machine;
    node.domain_name   = n_info.domain_name;
    m_writer->register_node_info(node);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_process(size_t               node_id,
                                            const info::process& process_info)
{
    auto const proc_extdata =
        rocpd_detail::add_output_info_to_extdata(process_info.extdata, m_output.path);
    typename types::process_info_t proc;
    proc.ppid    = process_info.ppid;
    proc.pid     = process_info.pid;
    proc.init    = 0;
    proc.fini    = 0;
    proc.start   = process_info.start;
    proc.end     = process_info.end;
    proc.command = process_info.command.c_str();
    proc.environment =
        process_info.environment.empty() ? "{}" : process_info.environment.c_str();
    proc.extdata = proc_extdata;
    proc.node_id = node_id;
    m_writer->register_process_info(proc);
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_agents(size_t               node_id,
                                           const info::process& process_info)
{
    const auto& agents  = m_agent_manager->get_agents();
    int         counter = 0;
    for(const auto& rocpd_agent : agents)
    {
        typename types::agent_info_t agent_info;
        agent_info.unique_id      = rocpd_helpers::make_agent_uid<types>(*rocpd_agent);
        agent_info.absolute_index = static_cast<size_t>(counter++);

        agent_info.logical_index = rocpd_agent->logical_node_id;
        agent_info.uuid          = rocpd_agent->device_id;
        agent_info.name          = rocpd_agent->name;
        agent_info.model_name    = rocpd_agent->model_name;
        agent_info.vendor_name   = rocpd_agent->vendor_name;
        agent_info.product_name  = rocpd_agent->product_name;
        agent_info.user_name     = rocpd_agent->product_name;
        agent_info.extdata       = rocpd_agent->agent_info;
        agent_info.node_id       = node_id;
        agent_info.process_id    = process_info.pid;
        m_writer->register_agent_info(agent_info);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_strings()
{
    auto const string_list = m_metadata->get_string_list();
    for(auto const& str : string_list)
    {
        m_writer->register_string(str);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_threads(size_t               node_id,
                                            const info::process& process_info)
{
    auto thread_info_list = m_metadata->get_thread_info_list();
    for(auto& t_info : thread_info_list)
    {
        const auto& extended_info =
            thread_info::get(static_cast<std::int64_t>(t_info.thread_id), SystemTID);
        if(extended_info.has_value())
        {
            t_info.start = extended_info->get_start();
            t_info.end   = extended_info->get_stop();
        }

        auto const thread_name = fmt::format("Thread {}", t_info.thread_id);

        typename types::thread_info_t thread_info;
        thread_info.parent_process_id = process_info.ppid;
        thread_info.thread_id         = t_info.thread_id;
        thread_info.name              = thread_name;
        thread_info.start             = t_info.start;
        thread_info.end               = t_info.end;
        thread_info.node_id           = node_id;
        thread_info.process_id        = process_info.pid;
        m_writer->register_thread_info(thread_info);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_tracks(
    size_t node_id, const info::process& process_info,
    const std::vector<collection::counter_schema>& counter_schemas)
{
    auto const track_info_list = rocpd_detail::merge_counter_tracks(
        m_metadata->get_track_info_list(), counter_schemas);
    for(auto const& track : track_info_list)
    {
        typename types::track_info_t track_info;
        track_info.name       = track.track_name;
        track_info.node_id    = node_id;
        track_info.process_id = process_info.pid;
        track_info.thread_id  = track.thread_id;
        m_writer->register_track_info(track_info);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_code_objects(size_t               node_id,
                                                 const info::process& process_info)
{
    auto const code_object_list = m_metadata->get_code_object_list();
    for(const auto& code_object : code_object_list)
    {
        const auto& code_agent = m_agent_manager->get_agent_by_handle(
            rocpd_detail::get_handle_from_code_object(code_object));

        const char* strg_type = "UNKNOWN";
        switch(code_object.storage_type)
        {
            case ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_FILE: strg_type = "FILE"; break;
            case ROCPROFILER_CODE_OBJECT_STORAGE_TYPE_MEMORY: strg_type = "MEMORY"; break;
            default: break;
        }

        typename types::code_object_info_t code_object_data;
        code_object_data.id           = code_object.code_object_id;
        code_object_data.uri          = code_object.uri;
        code_object_data.load_base    = code_object.load_base;
        code_object_data.load_size    = code_object.load_size;
        code_object_data.load_delta   = code_object.load_delta;
        code_object_data.storage_type = strg_type;
        code_object_data.node_id      = node_id;
        code_object_data.process_id   = process_info.pid;
        code_object_data.agent_id     = rocpd_helpers::make_agent_uid<types>(code_agent);
        m_writer->register_code_object_info(code_object_data);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_kernel_symbols(size_t               node_id,
                                                   const info::process& process_info)
{
    auto const kernel_symbols_list = m_metadata->get_kernel_symbol_list();
    for(const auto& kernel_symbol : kernel_symbols_list)
    {
        auto const kernel_name = rocprofsys::utility::demangle(kernel_symbol.kernel_name);

        typename types::kernel_symbol_info_t ksi;
        ksi.id                        = kernel_symbol.kernel_id;
        ksi.name                      = kernel_symbol.kernel_name;
        ksi.display_name              = kernel_name;
        ksi.kernel_object             = kernel_symbol.kernel_object;
        ksi.kernarg_segment_size      = kernel_symbol.kernarg_segment_size;
        ksi.kernarg_segment_alignment = kernel_symbol.kernarg_segment_alignment;
        ksi.group_segment_size        = kernel_symbol.group_segment_size;
        ksi.private_segment_size      = kernel_symbol.private_segment_size;
        ksi.sgpr_count                = kernel_symbol.sgpr_count;
        ksi.arch_vgpr_count           = kernel_symbol.arch_vgpr_count;
        ksi.accum_vgpr_count          = kernel_symbol.accum_vgpr_count;
        ksi.node_id                   = node_id;
        ksi.process_id                = process_info.pid;
        ksi.code_obj_id               = kernel_symbol.code_object_id;
        m_writer->register_kernel_symbol_info(ksi);

        m_writer->register_string(kernel_name);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_queues(size_t               node_id,
                                           const info::process& process_info)
{
    auto const queue_list = m_metadata->get_queue_list();
    for(const auto& queue_handle : queue_list)
    {
        auto const queue_name = fmt::format("Queue {}", queue_handle);

        typename types::queue_info_t queue_info;
        queue_info.queue_id   = queue_handle;
        queue_info.name       = queue_name;
        queue_info.node_id    = node_id;
        queue_info.process_id = process_info.pid;
        m_writer->register_queue_info(queue_info);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_streams(size_t               node_id,
                                            const info::process& process_info)
{
    auto const stream_list = m_metadata->get_stream_list();
    for(const auto& stream_handle : stream_list)
    {
        auto const stream_name = fmt::format("Stream {}", stream_handle);

        typename types::stream_info_t str_info;
        str_info.stream_id  = stream_handle;
        str_info.name       = stream_name;
        str_info.node_id    = node_id;
        str_info.process_id = process_info.pid;
        m_writer->register_stream_info(str_info);
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_pmc_infos(
    size_t node_id, const info::process& process_info,
    const std::vector<collection::counter_schema>& counter_schemas)
{
    auto const pmc_info_list = m_metadata->get_pmc_info_list();
    for(const auto& pmc_info : pmc_info_list)
    {
        register_pmc_info(node_id, process_info, pmc_info,
                          rocpd_detail::get_pmc_agent(*m_agent_manager, pmc_info));
    }

    for(const auto& pmc_info :
        rocpd_detail::new_counter_pmc_infos(pmc_info_list, counter_schemas))
    {
        register_pmc_info(node_id, process_info, pmc_info,
                          find_counter_agent(pmc_info.type, pmc_info.agent_type_index));
    }
}

template <typename Policy>
void
rocpd_processor_t<Policy>::register_pmc_info(size_t               node_id,
                                             const info::process& process_info,
                                             const info::pmc&     pmc_info,
                                             const agent&         pmc_agent)
{
    auto pmc_agent_uid = rocpd_helpers::make_agent_uid<types>(pmc_agent);

    LOG_TRACE("Inserting PMC description: agent_uid: {}, pmc_info: {}",
              pmc_agent_uid.type_index, pmc_info.name);

    typename types::pmc_info_t           pmc_info_data;
    typename types::pmc_info_unique_id_t uid;
    uid.name                = pmc_info.name;
    uid.agent_id            = pmc_agent_uid;
    pmc_info_data.unique_id = uid;
    // pmc_info_t uses string_view fields throughout, this is safe here because
    // register_pmc_info() consumes the data synchronously (SQLite bind + step)
    // and does NOT retain the string_view after returning. If that contract
    // ever changes, target_arch (and the other string_view fields in pmc_info_t)
    // must be changed to std::string.
    pmc_info_data.target_arch =
        pmc_info.target_arch.empty()
            ? std::nullopt
            : std::optional<std::string_view>{ pmc_info.target_arch };
    pmc_info_data.event_code       = pmc_info.event_code;
    pmc_info_data.instance_id      = pmc_info.instance_id;
    pmc_info_data.symbol           = pmc_info.symbol;
    pmc_info_data.description      = pmc_info.description;
    pmc_info_data.long_description = pmc_info.long_description;
    pmc_info_data.component        = pmc_info.component;
    pmc_info_data.units            = pmc_info.units;
    pmc_info_data.value_type       = pmc_info.value_type;
    pmc_info_data.block            = pmc_info.block;
    pmc_info_data.expression       = pmc_info.expression;
    pmc_info_data.is_constant      = pmc_info.is_constant;
    pmc_info_data.is_derived       = pmc_info.is_derived;
    pmc_info_data.node_id          = node_id;
    pmc_info_data.process_id       = process_info.pid;
    m_writer->register_pmc_info(pmc_info_data);
}

}  // namespace rocprofsys::trace_cache
