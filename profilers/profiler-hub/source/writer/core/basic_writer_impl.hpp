// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/basic_writer.hpp>

#include "writer/core/string_table.hpp"
#include "writer/core/writer_state.hpp"
#include "writer/interfaces/storage.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

// The member definitions of basic_writer. Only the instantiation unit of each API
// version includes this file, together with the record() functions of its record types.
// The type of the record selects the record() function.

namespace profiler_hub::writer
{

template <api_version Api>
    requires supported_api<Api>
basic_writer<Api>::basic_writer(const std::string& path, storage_factory_t& factory)
{
    auto storage = factory.make(path, Api);
    if(storage == nullptr)
    {
        throw std::runtime_error("The storage factory returned no storage");
    }
    m_state = std::make_unique<writer_state_t>(std::move(storage));
}

template <api_version Api>
    requires supported_api<Api>
basic_writer<Api>::~basic_writer() = default;

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_node_info(const typename traits::node_info_t& node_info)
{
    m_state->check_writable();
    record(*m_state, node_info);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_process_info(
    const typename traits::process_info_t& process_info)
{
    m_state->check_writable();
    record(*m_state, process_info);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_agent_info(const typename traits::agent_info_t& agent)
{
    m_state->check_writable();
    record(*m_state, agent);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_pmc_info(const typename traits::pmc_info_t& pmc_info)
{
    m_state->check_writable();
    record(*m_state, pmc_info);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_thread_info(const typename traits::thread_info_t& thread_info)
{
    m_state->check_writable();
    record(*m_state, thread_info);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_stream_info(const typename traits::stream_info_t& stream_info)
{
    m_state->check_writable();
    record(*m_state, stream_info);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_queue_info(const typename traits::queue_info_t& queue_info)
{
    m_state->check_writable();
    record(*m_state, queue_info);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_code_object_info(
    const typename traits::code_object_info_t& code_object)
{
    m_state->check_writable();
    record(*m_state, code_object);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_kernel_symbol_info(
    const typename traits::kernel_symbol_info_t& kernel_symbol)
{
    m_state->check_writable();
    record(*m_state, kernel_symbol);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_track_info(const typename traits::track_info_t& track)
{
    m_state->check_writable();
    record(*m_state, track);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::register_string(std::string_view str)
{
    m_state->check_writable();
    record_string(*m_state, str);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::insert_region_data(
    const typename traits::region_data_t&       region_data,
    const typename traits::trace_environment_t& trace_environment)
{
    m_state->check_writable();
    record(*m_state, region_data, trace_environment);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::insert_pmc_event_data(
    const typename traits::pmc_event_data_t&     pmc_event_data,
    const typename traits::pmc_info_unique_id_t& pmc_unique_id)
{
    m_state->check_writable();
    record(*m_state, pmc_event_data, pmc_unique_id);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::insert_kernel_dispatch_data(
    const typename traits::kernel_dispatch_data_t& kernel_dispatch_data,
    const typename traits::trace_environment_t&    trace_environment)
{
    m_state->check_writable();
    record(*m_state, kernel_dispatch_data, trace_environment);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::insert_memory_copy_data(
    const typename traits::memory_copy_data_t&  memory_copy_data,
    const typename traits::trace_environment_t& trace_environment)
{
    m_state->check_writable();
    record(*m_state, memory_copy_data, trace_environment);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::insert_memory_alloc_data(
    const typename traits::memory_alloc_data_t& memory_alloc_data,
    const typename traits::trace_environment_t& trace_environment)
{
    m_state->check_writable();
    record(*m_state, memory_alloc_data, trace_environment);
}

template <api_version Api>
    requires supported_api<Api>
void
basic_writer<Api>::flush_in_memory_data_to_disk()
{
    m_state->flush();
}

}  // namespace profiler_hub::writer
