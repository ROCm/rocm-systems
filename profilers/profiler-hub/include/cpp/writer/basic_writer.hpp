// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/api_traits.hpp>
#include <profiler-hub/cpp/writer/api_version.hpp>
#include <profiler-hub/cpp/writer/export.hpp>
#include <profiler-hub/cpp/writer/storage_factory.hpp>

#include <memory>
#include <string>
#include <string_view>

namespace profiler_hub::writer
{

class writer_state_t;

/**
 * @brief Writes one trace through write API version `Api`.
 *
 * Clients use the alias profiler_hub::writer_t from writer.hpp.
 *
 * Everything is kept in memory until flush_in_memory_data_to_disk() writes the file. A
 * writer is used by one thread at a time.
 *
 * Entities are registered before they are referenced. Registering the same entity again
 * does nothing. A failed insert rolls back its rows. If rollback itself fails, the
 * call preserves the original exception and all later registrations, inserts and flushes
 * throw std::runtime_error.
 *
 * Every member throws std::invalid_argument for a bad record: a required id that is not
 * set, a value outside the allowed set, an empty string where one is stored in the string
 * table or as the type or name of an arg, args without an event, or a track_name without
 * a thread_id. Everything else is a std::runtime_error: wrong use (a referenced entity
 * that is not registered, any call after the flush) and database or file failures. A
 * counter value that is not a number is stored as NULL.
 */
template <api_version Api>
    requires supported_api<Api>
class PROFILER_HUB_API basic_writer
{
    using traits = api_traits<Api>;

public:
    /**
     * @brief Start a new trace.
     * @param path File the trace is written to. It must not exist yet. A missing parent
     * directory is created. A relative path is resolved now, not at the flush.
     * @param factory Only for tests; clients leave the default
     */
    explicit basic_writer(const std::string& path,
                          storage_factory_t& factory = default_storage_factory());
    ~basic_writer();

    basic_writer(const basic_writer&)            = delete;
    basic_writer& operator=(const basic_writer&) = delete;
    basic_writer(basic_writer&&)                 = delete;
    basic_writer& operator=(basic_writer&&)      = delete;

    void register_node_info(const typename traits::node_info_t& node_info);
    void register_process_info(const typename traits::process_info_t& process_info);
    void register_agent_info(const typename traits::agent_info_t& agent);
    void register_pmc_info(const typename traits::pmc_info_t& pmc_info);
    void register_thread_info(const typename traits::thread_info_t& thread_info);
    void register_stream_info(const typename traits::stream_info_t& stream_info);
    void register_queue_info(const typename traits::queue_info_t& queue_info);
    void register_code_object_info(
        const typename traits::code_object_info_t& code_object);
    void register_kernel_symbol_info(
        const typename traits::kernel_symbol_info_t& kernel_symbol);
    void register_track_info(const typename traits::track_info_t& track);
    void register_string(std::string_view str);

    /**
     * @brief Insert a region.
     * @param region_data The region. Its args require an event.
     * @param trace_environment Node, process and thread are required. With a track_name
     * and an event, a sample on that track is inserted too.
     */
    void insert_region_data(
        const typename traits::region_data_t&       region_data,
        const typename traits::trace_environment_t& trace_environment);

    /**
     * @brief Insert a counter value.
     * @param pmc_event_data The value. Its sample is inserted only when it has an event.
     * @param pmc_unique_id The registered counter it belongs to
     */
    void insert_pmc_event_data(
        const typename traits::pmc_event_data_t&     pmc_event_data,
        const typename traits::pmc_info_unique_id_t& pmc_unique_id);

    /**
     * @brief Insert a kernel dispatch.
     * @param kernel_dispatch_data The dispatch
     * @param trace_environment Node, process, thread, agent, queue and stream are
     * required. track_name works as for insert_region_data().
     */
    void insert_kernel_dispatch_data(
        const typename traits::kernel_dispatch_data_t& kernel_dispatch_data,
        const typename traits::trace_environment_t&    trace_environment);

    /**
     * @brief Insert a memory copy.
     * @param memory_copy_data The copy
     * @param trace_environment Node and process are required. track_name works as for
     * insert_region_data().
     */
    void insert_memory_copy_data(
        const typename traits::memory_copy_data_t&  memory_copy_data,
        const typename traits::trace_environment_t& trace_environment);

    /**
     * @brief Insert a memory allocation.
     * @param memory_alloc_data The allocation
     * @param trace_environment Node and process are required. track_name works as for
     * insert_region_data().
     */
    void insert_memory_alloc_data(
        const typename traits::memory_alloc_data_t& memory_alloc_data,
        const typename traits::trace_environment_t& trace_environment);

    /**
     * @brief Write the trace to its file.
     * @note A successful flush ends the writer. If the destination already exists,
     * this call throws std::runtime_error and preserves its contents. The caller
     * can retry on the same writer once the path is free.
     */
    void flush_in_memory_data_to_disk();

private:
    std::unique_ptr<writer_state_t> m_state;
};

// One line per version. The definitions are compiled into the library, never in a client.
extern template class basic_writer<api_version::v1>;

}  // namespace profiler_hub::writer
