// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "profiler-hub/cpp/writer_types_old.hpp"
#include "writers_old/interfaces/api_writer_base.hpp"

namespace profiler_hub
{

template <typename Derived>
class info_registration_writer_interface : public api_writer_base<Derived>
{
public:
    void register_node_info(const writer_types_old::node_info_t& node_info)
    {
        this->self().register_node_info_impl(node_info);
    }

    void register_process_info(const writer_types_old::process_info_t& process_info)
    {
        this->self().register_process_info_impl(process_info);
    }

    void register_agent_info(const writer_types_old::agent_info_t& agent_info)
    {
        this->self().register_agent_info_impl(agent_info);
    }

    void register_pmc_info(const writer_types_old::pmc_info_t& pmc_info)
    {
        this->self().register_pmc_info_impl(pmc_info);
    }

    void register_thread_info(const writer_types_old::thread_info_t& thread_info)
    {
        this->self().register_thread_info_impl(thread_info);
    }

    void register_stream_info(const writer_types_old::stream_info_t& stream_info)
    {
        this->self().register_stream_info_impl(stream_info);
    }

    void register_queue_info(const writer_types_old::queue_info_t& queue_info)
    {
        this->self().register_queue_info_impl(queue_info);
    }

    void register_code_object_info(
        const writer_types_old::code_object_info_t& code_object_info)
    {
        this->self().register_code_object_info_impl(code_object_info);
    }

    void register_kernel_symbol_info(
        const writer_types_old::kernel_symbol_info_t& kernel_symbol_info)
    {
        this->self().register_kernel_symbol_info_impl(kernel_symbol_info);
    }

    void register_track_info(const writer_types_old::track_info_t& track)
    {
        this->self().register_track_info_impl(track);
    }

    void register_string(std::string_view str) { this->self().register_string_impl(str); }
};

}  // namespace profiler_hub
