// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/cpp/writer/writer_base.hpp"
#include "writers/shared/writer_resources.hpp"

#include <utility>

namespace profiler_hub
{

writer_base::writer_base(std::unique_ptr<writers::writer_resources> resources)
: m_writers(std::move(resources))
{}

writer_base::~writer_base() = default;

void
writer_base::register_node_info(const api::common::node_info_t& node_info)
{
    m_writers->info->register_node_info(node_info);
}

void
writer_base::register_process_info(const api::common::process_info_t& process_info)
{
    m_writers->info->register_process_info(process_info);
}

void
writer_base::register_agent_info(const api::common::agent_info_t& agent)
{
    m_writers->info->register_agent_info(agent);
}

void
writer_base::register_thread_info(const api::common::thread_info_t& thread_info)
{
    m_writers->info->register_thread_info(thread_info);
}

void
writer_base::register_stream_info(const api::common::stream_info_t& stream_info)
{
    m_writers->info->register_stream_info(stream_info);
}

void
writer_base::register_queue_info(const api::common::queue_info_t& queue_info)
{
    m_writers->info->register_queue_info(queue_info);
}

void
writer_base::register_code_object_info(const api::common::code_object_info_t& code_object)
{
    m_writers->info->register_code_object_info(code_object);
}

void
writer_base::register_kernel_symbol_info(
    const api::common::kernel_symbol_info_t& kernel_symbol)
{
    m_writers->info->register_kernel_symbol_info(kernel_symbol);
}

void
writer_base::register_track_info(const api::common::track_info_t& track)
{
    m_writers->info->register_track_info(track);
}

void
writer_base::register_string(std::string_view str)
{
    m_writers->info->register_string(str);
}

void
writer_base::flush_in_memory_data_to_disk()
{
    m_writers->flush();
}

}  // namespace profiler_hub
