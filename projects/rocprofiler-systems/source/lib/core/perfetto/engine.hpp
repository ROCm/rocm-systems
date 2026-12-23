// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "fwd.hpp"
#include "sinks/trace_sink.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rocprofsys::core
{
struct engine_config
{
    enum class fill_policy_t
    {
        discard,
        ring_buffer,
    };

    enum class backend_t
    {
        inprocess,
        system,
        all,
    };

    std::uint32_t            buffer_size_kb     = 0;
    std::uint32_t            shmem_size_hint_kb = 0;
    std::uint32_t            flush_period_ms    = 0;
    fill_policy_t            fill_policy        = fill_policy_t::discard;
    backend_t                backend            = backend_t::inprocess;
    std::vector<std::string> disabled_categories;
    bool                     suppress_sdk_log_output = false;
    /// TracePacket.machine_id written on every packet. Perfetto keeps traces with
    /// different machine IDs on separate machines when it merges them.
    std::uint32_t machine_id = 0;
};

/// Machine ID used when the low 32 bits of the machine hash are 0: Perfetto reads machine
/// ID 0 as "no machine ID".
inline constexpr std::uint32_t k_fallback_machine_id = 1;

/// @brief Returns the Perfetto machine ID for a machine hash: the low 32 bits of
/// @p machine_hash, or k_fallback_machine_id when they are 0.
/// @param machine_hash 64-bit hash of what identifies the machine
[[nodiscard]] std::uint32_t
perfetto_machine_id(std::uint64_t machine_hash);

/// @brief Returns TracePacket.machine_id = @p machine_id serialized as protobuf bytes:
/// the tag, then the value. The engine appends these bytes to every packet that it
/// collects.
[[nodiscard]] std::vector<char>
serialize_machine_id(std::uint32_t machine_id);

engine_config
build_engine_config_from_settings();

using cached_engine_collect_fn = void (*)(void*, int, const void*, std::size_t) noexcept;

void*
activate_cached_engine(void* engine, cached_engine_collect_fn collect) noexcept;

bool
clear_active_cached_engine(void* expected, void** observed) noexcept;

template <perfetto_backend Backend>
class basic_cached_perfetto_engine
{
public:
    using backend_t   = Backend;
    using session_ptr = Backend::session_ptr;

    explicit basic_cached_perfetto_engine(engine_config cfg);
    ~basic_cached_perfetto_engine() noexcept;

    basic_cached_perfetto_engine(const basic_cached_perfetto_engine&)            = delete;
    basic_cached_perfetto_engine& operator=(const basic_cached_perfetto_engine&) = delete;
    basic_cached_perfetto_engine(basic_cached_perfetto_engine&&)                 = delete;
    basic_cached_perfetto_engine& operator=(basic_cached_perfetto_engine&&)      = delete;

    void init_sdk();
    void start(const std::shared_ptr<trace_sink_interface>& sink);
    void stop();

    [[nodiscard]] bool is_running() const noexcept;

    void preregister_pids(const std::vector<int>& source_pids);
    /// @brief Stores one serialized packet for @p pid, with the machine ID appended.
    void collect_packet_bytes(int pid, const void* data, std::size_t size) noexcept;

private:
    // Initial per-pid capacity hint, not a cap -- collect_packet_bytes grows the
    // vector past this via normal amortized reallocation. Kept small because
    // preregister_pids reserves this for every cached pid up front; a large value
    // multiplies with pid count on high-rank-count MPI workloads.
    static constexpr std::size_t COLLECTED_BYTES_INITIAL_CAPACITY =
        std::size_t{ 256 } * 1024;

    [[nodiscard]] bool is_system_backend() const noexcept;
    static void        collect_thunk(void* engine, int pid, const void* data,
                                     std::size_t size) noexcept;

    engine_config                       m_cfg{};
    std::vector<char>                   m_serialized_machine_id;
    Backend                             m_backend{};
    bool                                m_running{ false };
    std::weak_ptr<trace_sink_interface> m_active_sink;
    session_ptr                         m_session;

    std::mutex                                 m_collector_mutex;
    std::unordered_map<int, std::vector<char>> m_collected_bytes;
    std::atomic<bool>                          m_collected_bytes_frozen{ false };
    std::atomic<std::size_t>                   m_dropped_packet_count{ 0 };
};

extern template class basic_cached_perfetto_engine<perfetto_sdk_backend>;

void
set_emitting_pid(int pid) noexcept;

int
get_emitting_pid() noexcept;
}  // namespace rocprofsys::core
