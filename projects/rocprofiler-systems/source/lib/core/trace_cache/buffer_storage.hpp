// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/state.hpp"
#include "core/trace_cache/archive.hpp"
#include "core/trace_cache/cache_type_traits.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/record_header.hpp"

#include "logger/debug.hpp"
#include "policies/thread_state_policy.hpp"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include <unistd.h>

namespace rocprofsys::trace_cache
{

using ofs_t             = std::basic_ostream<char>;
using worker_function_t = std::function<void(ofs_t& ofs, bool force)>;

// Status flags exposed for observers (cache_manager, tests). The actual
// thread synchronization is done via std::stop_token inside flush_worker_t;
// these flags are mirrors maintained by the worker for external visibility.
struct worker_synchronization_t
{
    std::atomic_bool is_running{ false };
    std::atomic_bool exit_finished{ false };
    pid_t            origin_pid{};
};
using worker_synchronization_ptr_t = std::shared_ptr<worker_synchronization_t>;

struct flush_worker_t
{
    explicit flush_worker_t(worker_function_t            worker_function,
                            worker_synchronization_ptr_t worker_synchronization_ptr,
                            std::string                  filepath);

    void start(const pid_t& current_pid);

    void stop(const pid_t& current_pid);

private:
    worker_function_t            m_worker_function;
    worker_synchronization_ptr_t m_worker_synchronization;
    std::string                  m_filepath;
    std::ofstream                m_ofs;
    std::jthread                 m_flushing_thread;
};

struct flush_worker_factory_t
{
    using worker_t = flush_worker_t;

    flush_worker_factory_t()                                    = delete;
    flush_worker_factory_t(flush_worker_factory_t&)             = delete;
    flush_worker_factory_t& operator=(flush_worker_factory_t&)  = delete;
    flush_worker_factory_t(flush_worker_factory_t&&)            = delete;
    flush_worker_factory_t& operator=(flush_worker_factory_t&&) = delete;

    static std::shared_ptr<worker_t> get_worker(
        worker_function_t                   worker_function,
        const worker_synchronization_ptr_t& worker_synchronization_ptr,
        std::string                         filepath)
    {
        return std::make_shared<worker_t>(worker_function, worker_synchronization_ptr,
                                          std::move(filepath));
    }
};

template <typename WorkerFactory, typename TypeIdentifierEnum,
          rocprofsys::policies::thread_state_policy ThreadStatePolicy = state::thread>
class buffer_storage
{
    static_assert(type_traits::is_enum_class_v<TypeIdentifierEnum>,
                  "TypeIdentifierEnum must be an enum class");

public:
    explicit buffer_storage(std::string filepath)
    : m_worker{ std::move(
          WorkerFactory::get_worker([this](ofs_t& ofs, bool force) { flush(ofs, force); },
                                    m_worker_synchronization, std::move(filepath))) }
    {}

    ~buffer_storage() { shutdown(); }

    void start(const pid_t& current_pid = getpid())
    {
        if(m_worker == nullptr)
        {
            throw std::runtime_error(
                "Worker is null - unable to start buffered storage.");
        }

        if(is_running())
        {
            return;
        }

        m_worker->start(current_pid);
    }

    void shutdown(const pid_t& current_pid = getpid())
    {
        if(m_worker == nullptr)
        {
            throw std::runtime_error(
                "Worker is null - unable to shutdown buffered storage.");
        }

        if(!is_running())
        {
            return;
        }

        m_worker->stop(current_pid);
    }

    /**
     * @brief Copies one record into the ring buffer; waits for a flush if it is full.
     *
     * A record larger than the whole buffer is skipped with a warning.
     *
     * @throws std::runtime_error if the storage is not running or stops meanwhile.
     */
    template <typename Type>
        requires type_traits::cacheable<Type, TypeIdentifierEnum>
    auto store(const Type& value)
    {
        if(m_worker == nullptr || !is_running())
        {
            throw std::runtime_error(
                "Trying to use buffered storage while it is not running");
        }

        const record_header<TypeIdentifierEnum> header{ .type = Type::type_identifier,
                                                        .size = get_size(value) };
        const size_t record_size = k_header_size<TypeIdentifierEnum> + header.size;

        auto const thread_state_guard =
            ThreadStatePolicy::scoped(ThreadStatePolicy::Internal);

        // The ring keeps room for a fragment marker behind every record.
        if((record_size + k_header_size<TypeIdentifierEnum>) > k_buffer_size) [[unlikely]]
        {
            LOG_WARNING("Trace record of {} bytes is larger than the trace cache buffer "
                        "and is missing from the trace",
                        record_size);
            return;
        }

        // Hold the mutex for the entire reserve-and-write operation so that
        // the flush worker thread never claims a buffer region whose write is
        // still in flight.
        std::unique_lock lock{ m_mutex };

        auto* buf = wait_for_memory_space(lock, record_size);
        write_record(buf, header, value);
    }

    [[nodiscard]] __attribute__((always_inline)) bool is_running() const
    {
        return m_worker_synchronization != nullptr &&
               m_worker_synchronization->is_running;
    }

private:
    struct byte_range
    {
        size_t begin;
        size_t end;
    };

    // Called only by the flush worker. The write needs no lock: writers never pass
    // m_tail, which moves only after it.
    void flush(ofs_t& ofs, bool force)
    {
        auto const thread_state_guard =
            ThreadStatePolicy::scoped(ThreadStatePolicy::Internal);

        auto const range = claim_flush_range(force);
        if(!range.has_value())
        {
            return;
        }

        if(range->end > range->begin)
        {
            ofs.write(reinterpret_cast<const char*>(m_buffer->data() + range->begin),
                      range->end - range->begin);
        }
        else
        {
            ofs.write(reinterpret_cast<const char*>(m_buffer->data() + range->begin),
                      k_buffer_size - range->begin);
            ofs.write(reinterpret_cast<const char*>(m_buffer->data()), range->end);
        }

        {
            std::lock_guard const guard{ m_mutex };
            m_tail = range->end;
        }
        m_space_available.notify_all();

        if(ofs.fail())
        {
            throw std::runtime_error(
                std::string("Error flushing buffered storage to file for pid: ") +
                std::to_string(m_worker_synchronization->origin_pid) + "\n");
        }
    }

    [[nodiscard]] std::optional<byte_range> claim_flush_range(bool force)
    {
        std::lock_guard const guard{ m_mutex };

        bool const is_flush_requested = std::exchange(m_flush_requested, false);

        if(m_head == m_tail)
        {
            return std::nullopt;
        }

        auto const used_space =
            m_head > m_tail ? (m_head - m_tail) : (k_buffer_size - m_tail + m_head);
        if(!force && !is_flush_requested && used_space < k_flush_threshold)
        {
            return std::nullopt;
        }
        return byte_range{ .begin = m_tail, .end = m_head };
    }

    void fragment_memory()
    {
        auto* _data = m_buffer->data();
        memset(_data + m_head, std::numeric_limits<std::uint8_t>::max(),
               k_buffer_size - m_head);

        const record_header<TypeIdentifierEnum> header{
            .type = TypeIdentifierEnum::fragmented_space,
            .size = k_buffer_size - m_head - k_header_size<TypeIdentifierEnum>
        };
        binary_write_archive archive{ .buffer = _data + m_head, .position = 0 };
        archive(header);

        m_head = 0;
    }

    // Caller holds m_mutex. Returns nullptr if unflushed data is in the way. A write
    // never moves m_head onto m_tail, because equal positions mean an empty buffer.
    [[nodiscard]] __attribute__((always_inline)) std::uint8_t* reserve_memory_space(
        size_t number_of_bytes)
    {
        if(m_head < m_tail)
        {
            // Wrapped: only [m_head, m_tail) is free.
            if((m_head + number_of_bytes) >= m_tail) [[unlikely]]
            {
                return nullptr;
            }
        }
        else if((m_head + number_of_bytes + k_header_size<TypeIdentifierEnum>) >
                k_buffer_size) [[unlikely]]
        {
            if(number_of_bytes < m_tail)
            {
                fragment_memory();
            }
            else if(m_head == m_tail)
            {
                m_head = 0;
                m_tail = 0;
            }
            else
            {
                return nullptr;
            }
        }
        auto* ptr = m_buffer->data() + m_head;
        m_head += number_of_bytes;
        return ptr;
    }

    [[nodiscard]] std::uint8_t* wait_for_memory_space(std::unique_lock<std::mutex>& lock,
                                                      size_t number_of_bytes)
    {
        auto* ptr = reserve_memory_space(number_of_bytes);
        while(ptr == nullptr) [[unlikely]]
        {
            if(!is_running())
            {
                throw std::runtime_error(
                    "Buffered storage stopped while a record was waiting for space");
            }
            m_flush_requested = true;
            m_space_available.wait_for(lock, k_cache_file_flush_timeout);
            ptr = reserve_memory_space(number_of_bytes);
        }
        return ptr;
    }

private:
    worker_synchronization_ptr_t m_worker_synchronization{
        std::make_shared<worker_synchronization_t>()
    };

    std::shared_ptr<typename WorkerFactory::worker_t> m_worker;

    std::mutex                      m_mutex;
    std::condition_variable         m_space_available;
    bool                            m_flush_requested{ false };
    size_t                          m_head{ 0 };
    size_t                          m_tail{ 0 };
    std::unique_ptr<buffer_array_t> m_buffer{ std::make_unique<buffer_array_t>() };
};

}  // namespace rocprofsys::trace_cache
