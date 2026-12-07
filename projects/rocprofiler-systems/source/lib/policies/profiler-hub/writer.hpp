// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <string_view>

namespace rocprofsys::policies::profiler_hub
{

/**
 * @brief Record types a profiler-hub writer consumes.
 *
 * Types is a bundle of nested aliases (node_info_t, region_data_t, ...) that mirror
 * profiler_hub::writer_types. Production passes the real profiler-hub types; tests pass
 * plain copies so they build without profiler-hub headers.
 */
template <typename Types>
concept writer_types = requires {
    typename Types::agent_unique_id_t;
    typename Types::trace_environment_t;
    typename Types::node_info_t;
    typename Types::process_info_t;
    typename Types::agent_info_t;
    typename Types::pmc_info_unique_id_t;
    typename Types::pmc_info_t;
    typename Types::thread_info_t;
    typename Types::stream_info_t;
    typename Types::queue_info_t;
    typename Types::code_object_info_t;
    typename Types::kernel_symbol_info_t;
    typename Types::track_info_t;
    typename Types::arg_data_t;
    typename Types::event_data_t;
    typename Types::region_data_t;
    typename Types::sample_data_t;
    typename Types::pmc_event_data_t;
    typename Types::kernel_dispatch_data_t;
    typename Types::memory_copy_data_t;
    typename Types::memory_alloc_data_t;
};

/**
 * @brief Writer interface rocpd_processor_t needs from profiler_hub::writer_t.
 *
 * Every register_* call must happen before the insert_* calls that refer to the
 * registered entity; the real writer throws otherwise.
 */
template <typename Writer, typename Types>
concept writer =
    writer_types<Types> &&
    requires(Writer& writer, std::string_view str, const Types::node_info_t& node,
             const Types::process_info_t& process, const Types::agent_info_t& agent,
             const Types::pmc_info_t& pmc, const Types::thread_info_t& thread,
             const Types::stream_info_t& stream, const Types::queue_info_t& queue,
             const Types::code_object_info_t&   code_object,
             const Types::kernel_symbol_info_t& kernel_symbol,
             const Types::track_info_t& track, const Types::trace_environment_t& env,
             const Types::region_data_t& region, const Types::pmc_event_data_t& pmc_event,
             const Types::pmc_info_unique_id_t&   pmc_uid,
             const Types::kernel_dispatch_data_t& kernel_dispatch,
             const Types::memory_copy_data_t&     memory_copy,
             const Types::memory_alloc_data_t&    memory_alloc) {
        writer.register_node_info(node);
        writer.register_process_info(process);
        writer.register_agent_info(agent);
        writer.register_pmc_info(pmc);
        writer.register_thread_info(thread);
        writer.register_stream_info(stream);
        writer.register_queue_info(queue);
        writer.register_code_object_info(code_object);
        writer.register_kernel_symbol_info(kernel_symbol);
        writer.register_track_info(track);
        writer.register_string(str);
        writer.insert_region_data(region, env);
        writer.insert_pmc_event_data(pmc_event, pmc_uid);
        writer.insert_kernel_dispatch_data(kernel_dispatch, env);
        writer.insert_memory_copy_data(memory_copy, env);
        writer.insert_memory_alloc_data(memory_alloc, env);
        writer.flush_in_memory_data_to_disk();
    };

/**
 * @brief What rocpd_processor_t is parameterized on.
 *
 * Policy names the writer and the record types it consumes:
 * `Policy::writer_t` and `Policy::types`. Production binds profiler_hub::writer_t;
 * tests bind a fake.
 */
template <typename Policy>
concept processor_policy = requires {
    typename Policy::writer_t;
    typename Policy::types;
} && writer<typename Policy::writer_t, typename Policy::types>;

}  // namespace rocprofsys::policies::profiler_hub
