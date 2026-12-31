// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "buffer_storage.hpp"

#include "core/state.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "logger/debug.hpp"

#include <condition_variable>
#include <fcntl.h>
#include <ios>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using namespace std::chrono_literals;

namespace rocprofsys::trace_cache
{

namespace
{
/// Creates an empty file at @p path that only its owner can read and write. A file left
/// there by an earlier run, or put there by somebody else, is replaced.
[[nodiscard]] bool
create_private_file(const std::string& path)
{
    ::unlink(path.c_str());
    const int descriptor =
        ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if(descriptor < 0)
    {
        return false;
    }
    ::close(descriptor);
    return true;
}
}  // namespace

flush_worker_t::flush_worker_t(worker_function_t            worker_function,
                               worker_synchronization_ptr_t worker_synchronization_ptr,
                               std::string                  filepath)

: m_worker_function(std::move(worker_function))
, m_worker_synchronization(std::move(worker_synchronization_ptr))
, m_filepath(std::move(filepath))
{}

void
flush_worker_t::start(const pid_t& current_pid)
{
    if(m_worker_synchronization->is_running)
    {
        LOG_WARNING("Flush worker is already running for pid={}", current_pid);
        throw std::runtime_error("Flush worker is already running");
    }

    LOG_DEBUG("Starting flush worker for pid={}, filepath={}", current_pid, m_filepath);

    // The file can hold raw stack contents: only the owner may read it. It is created
    // new with that mode, and the stream then opens it.
    if(create_private_file(m_filepath))
    {
        m_ofs = std::ofstream{ m_filepath, std::ios::binary | std::ios::out };
    }

    if(!m_ofs.is_open() || !m_ofs.good())
    {
        LOG_CRITICAL("Failed to open file for writing: {}", m_filepath);
        std::stringstream _ss;
        _ss << "Error opening file for writing: " << m_filepath;
        throw std::runtime_error(_ss.str());
    }

    m_worker_synchronization->origin_pid    = current_pid;
    m_worker_synchronization->exit_finished = false;

    // The child thread registers as internal only if its creator is Internal.
    const auto thread_state_guard = state::thread::scoped(state::thread::Internal);
    m_flushing_thread             = std::jthread{ [this](std::stop_token stoken) {
        const auto worker_state_guard = state::thread::scoped(state::thread::Internal);

        LOG_TRACE("Flush worker thread started for pid={}",
                  m_worker_synchronization->origin_pid);

        // Local cv/mutex pair: kept off the worker_synchronization struct so
        // the destructor runs on this thread's stack frame, never during TLS
        // teardown of a foreign thread (TSan DTLS_Destroy deadlock).
        std::condition_variable wait_condition;
        std::mutex              wait_mutex;

        while(!stoken.stop_requested())
        {
            m_worker_function(m_ofs, false);
            std::unique_lock wait_lock{ wait_mutex };
            // Avoid condition_variable_any's stop-token overload here. Its
            // internal stop callback can still be executing notify_all() on
            // the requesting thread while the worker destroys the callback's
            // heap-backed condition-variable state. Polling at the existing
            // 10 ms flush interval bounds shutdown latency without that
            // callback lifetime race.
            wait_condition.wait_for(wait_lock, k_cache_file_flush_timeout,
                                    [&]() { return stoken.stop_requested(); });
        }

        LOG_TRACE("Flush worker thread performing final flush");
        m_worker_function(m_ofs, true);
        m_ofs.close();
        m_worker_synchronization->is_running = false;
        m_worker_synchronization->exit_finished = true;
        LOG_TRACE("Flush worker thread exiting");
    } };

    m_worker_synchronization->is_running = true;

    LOG_DEBUG("Flush worker started successfully for pid={}", current_pid);
}

void
flush_worker_t::stop(const pid_t& current_pid)
{
    LOG_DEBUG("Stopping flush worker for pid={}", current_pid);

    const bool flushing_thread_exist = m_flushing_thread.joinable();
    const bool worker_is_running =
        m_worker_synchronization != nullptr && m_worker_synchronization->is_running;

    if(!flushing_thread_exist || !worker_is_running)
    {
        LOG_TRACE("Flush worker not running or thread doesn't exist, nothing to stop");
        return;
    }

    const bool thread_is_created_in_this_process =
        current_pid == m_worker_synchronization->origin_pid;

    if(!thread_is_created_in_this_process)
    {
        // Child process after fork(): the flush thread does not exist in this
        // address space. Calling detach() or join() would invoke
        // pthread_detach / pthread_join on a thread id that is invalid in the
        // child (UB, and ThreadSanitizer CHECK-fails inside its thread
        // registry). Re-construct the jthread in place to drop the inherited
        // handle without running ~jthread, so no pthread call is made and the
        // member is left non-joinable.
        LOG_DEBUG("Flush worker was created in different process, skipping join");
        m_worker_synchronization->is_running.store(false, std::memory_order_release);
        std::construct_at(&m_flushing_thread);
        return;
    }

    LOG_TRACE("Signaling flush worker to stop");
    m_flushing_thread.request_stop();

    LOG_TRACE("Waiting for flush worker thread to finish");
    m_flushing_thread.join();

    LOG_DEBUG("Flush worker stopped for pid={}", current_pid);
}

}  // namespace rocprofsys::trace_cache
