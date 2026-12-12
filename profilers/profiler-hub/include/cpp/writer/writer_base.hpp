// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// writer_base: the writer operations that are the same in every API version. Clients do
// not include this header. api_v1.hpp and api_v2.hpp include it, and each versioned
// writer derives from this class. The writers behind it are the version writers of the
// version (writers::v1::version_writers or writers::v2::version_writers).
#pragma once

#include <profiler-hub/cpp/writer/api_common.hpp>

#include <memory>
#include <string_view>

namespace profiler_hub
{

namespace writers
{
class writer_resources;  // resources behind every versioned writer, defined in source/
}

/**
 * @brief Operations that are the same in every API version. Every versioned writer
 * derives from this class. Nothing in here takes a struct that differs between versions,
 * so a new API version adds no function to this class.
 */
class writer_base
{
public:
    ~writer_base();

    writer_base(const writer_base&)            = delete;
    writer_base& operator=(const writer_base&) = delete;
    writer_base(writer_base&&)                 = delete;
    writer_base& operator=(writer_base&&)      = delete;

    /// @brief Insert node info into rocpd
    void register_node_info(const api::common::node_info_t& node_info);

    /// @brief Insert process info into rocpd
    void register_process_info(const api::common::process_info_t& process_info);

    /// @brief Insert agent info into rocpd
    void register_agent_info(const api::common::agent_info_t& agent);

    /// @brief Insert thread info into rocpd
    void register_thread_info(const api::common::thread_info_t& thread_info);

    /// @brief Insert stream info into rocpd
    void register_stream_info(const api::common::stream_info_t& stream_info);

    /// @brief Insert queue info into rocpd
    void register_queue_info(const api::common::queue_info_t& queue_info);

    /// @brief Insert code object info into rocpd
    void register_code_object_info(const api::common::code_object_info_t& code_object);

    /// @brief Insert kernel symbol info into rocpd
    void register_kernel_symbol_info(
        const api::common::kernel_symbol_info_t& kernel_symbol);

    /// @brief Insert track info into rocpd
    void register_track_info(const api::common::track_info_t& track);

    /// @brief Insert string into rocpd
    void register_string(std::string_view str);

    /**
     * @brief Flush in-memory data to disk
     * @note This function is only used with in-memory database option
     */
    void flush_in_memory_data_to_disk();

protected:
    explicit writer_base(std::unique_ptr<writers::writer_resources> resources);

    /// Version writers of the derived writer. Part of the library, not the client API.
    std::unique_ptr<writers::writer_resources> m_writers;
};

}  // namespace profiler_hub
