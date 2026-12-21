// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Out-of-line implementations of rocprofsys::services::callstack::sampler. The
// header keeps the class declaration + trivial accessors; this TU owns
// the heavy bodies and builds the signal trigger at construction.

#include "services/callstack/sampler.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sys/types.h>

#include <csignal>

#include <cpu_snap/core/frame_limits.hpp>
#include <cpu_snap/core/types.hpp>
#include <cpu_snap/sampling/clock_kind.hpp>
#include <cpu_snap/sampling/streaming_pipeline.hpp>
#include <cpu_snap/sampling/triggers/signal/backend.hpp>

namespace rocprofsys::services::callstack
{

namespace
{

using ::cpu_snap::sampling::clock_kind;

namespace internal = ::cpu_snap::sampling::internal;
namespace triggers = ::cpu_snap::sampling::triggers;

// Settings rocprof-sys never changes. They were the defaults of cpu-snap's
// sampler::config, except the clock: rocprof-sys's timeline clock is boottime.
constexpr clock_kind    k_clock            = clock_kind::boottime;
constexpr std::uint32_t k_callchain_depth  = ::cpu_snap::core::k_default_callchain_depth;
constexpr std::uint32_t k_signal_rt_offset = 4;  // delivery signal SIGRTMIN + 4
constexpr std::uint32_t k_stack_snapshot_bytes = 8192;
constexpr std::size_t   k_ring_capacity        = 256;
constexpr std::uint64_t k_start_delay_ns       = 0;

void
validate_config(const sampler::config& cfg)
{
    if(cfg.sample_freq_hz == 0)
    {
        throw std::invalid_argument("sample_freq_hz must be > 0");
    }
}

[[nodiscard]] triggers::signal::backend::config
make_signal_config(const sampler::config& cfg) noexcept
{
    return triggers::signal::backend::config{
        .freq_hz              = cfg.sample_freq_hz,
        .signal_no            = SIGRTMIN + static_cast<int>(k_signal_rt_offset),
        .stack_snapshot_bytes = k_stack_snapshot_bytes,
        .callchain_depth      = k_callchain_depth,
        .ring_capacity        = k_ring_capacity,
        .start_delay_ns       = k_start_delay_ns,
        .clock                = k_clock,
    };
}

}  // namespace

sampler::sampler(config cfg)
: m_cfg{ std::move(cfg) }
{
    validate_config(m_cfg);
    m_backend = std::make_unique<triggers::signal::backend>(make_signal_config(m_cfg));
}

sampler::~sampler()
{
    // Dtor must not throw; stop() may throw on worker.join() if the
    // worker was already joined out-of-band, or from a host-supplied
    // streaming sink that escapes the framer.
    try
    {
        stop();
    }
    // NOLINTNEXTLINE(bugprone-empty-catch): dtor must not throw
    catch(...)
    {
        // sampler destructor: stop() failure must not propagate
        // (E.16); stack unwinding is already best-effort here.
    }
}

void
sampler::on_child_fork() noexcept
{
    // Worker thread does not exist in the child (fork copies only
    // the calling thread). Detach to avoid std::terminate at dtor.
    if(m_worker.joinable()) m_worker.detach();
    m_backend->close_all();
    if(m_streaming) m_streaming->abandon();
    m_streaming.reset();
    // The worker may have held the mutex at fork time; it can never unlock it here.
    std::construct_at(&m_state_mutex);
    m_running.store(false, std::memory_order_release);
    m_paused.store(false, std::memory_order_release);
}

void
sampler::start()
{
    if(m_running.load(std::memory_order_acquire)) return;

    try
    {
        m_paused.store(false, std::memory_order_release);
        {
            const std::lock_guard<std::mutex> lk(m_state_mutex);
            m_streaming.emplace(build_streaming_config());
            m_final_stream_stats = {};
        }

        // The stats count one run: one sampler serves every session of the process.
        m_total.store(0, std::memory_order_relaxed);
        m_lost.store(0, std::memory_order_relaxed);
        m_attached_threads.store(0, std::memory_order_relaxed);
        m_failed_attaches.store(0, std::memory_order_relaxed);
        m_live_stack_samples_at_start.store(unwinder_live_stack_total(),
                                            std::memory_order_relaxed);
        m_attach_failure_logged = false;

        m_shutdown.store(false, std::memory_order_relaxed);
        m_worker_failed.store(false, std::memory_order_relaxed);
        m_worker = std::thread([this] { worker_loop(); });
        m_running.store(true, std::memory_order_release);
    } catch(...)
    {
        rollback_start();
        throw;
    }
}

void
sampler::rollback_start() noexcept
{
    m_shutdown.store(true, std::memory_order_release);
    if(m_worker.joinable()) m_worker.join();

    const std::lock_guard<std::mutex> lk(m_state_mutex);
    m_backend->close_all();
    if(m_streaming)
    {
        m_streaming->abandon();
        m_streaming.reset();
    }
}

void
sampler::pause() noexcept
{
    if(!m_running.load(std::memory_order_acquire)) return;
    if(m_paused.exchange(true, std::memory_order_acq_rel)) return;
    const std::lock_guard<std::mutex> lk(m_state_mutex);
    m_backend->disable_all();
}

void
sampler::resume() noexcept
{
    if(!m_running.load(std::memory_order_acquire)) return;
    if(!m_paused.exchange(false, std::memory_order_acq_rel)) return;
    const std::lock_guard<std::mutex> lk(m_state_mutex);
    m_backend->enable_all();
}

void
sampler::stop()
{
    if(!m_running.exchange(false, std::memory_order_acq_rel)) return;
    {
        // From here no callback queues a request: push_request() checks m_running under
        // this lock. The threads that still run lose their timers in close_all() below.
        const std::lock_guard<common::spin_mutex> lock{ m_requests_mutex };
        m_requests.clear();
    }
    m_shutdown.store(true, std::memory_order_release);
    if(m_worker.joinable()) m_worker.join();

    {
        const std::lock_guard<std::mutex> lk(m_state_mutex);
        // A failed worker may have left a sink error behind: the stream ends where the
        // worker stopped, and nothing more is written to it.
        const bool worker_failed = m_worker_failed.load(std::memory_order_acquire);
        m_backend->disable_all();
        if(!worker_failed)
        {
            drain_once();
        }
        m_backend->close_all();
        if(m_streaming)
        {
            if(worker_failed)
            {
                m_streaming->abandon();
            }
            else
            {
                m_streaming->finalize();
            }
            m_final_stream_stats = m_streaming->snapshot();
            m_streaming.reset();
        }
    }
}

void
sampler::drain_once()
{
    m_backend->drain_into(*m_streaming, m_unwinder);
}

internal::streaming_pipeline::config
sampler::build_streaming_config()
{
    return internal::streaming_pipeline::config{
        .sink               = m_cfg.sink,
        .chunk_bytes        = ::cpu_snap::core::k_default_chunk_bytes,
        .maps_poll_interval = internal::k_default_pipeline_interval,
        .trie_max_nodes     = internal::k_default_trie_max_nodes,
        .total_counter      = &m_total,
        .lost_counter       = &m_lost,
        .clock              = k_clock,
    };
}

void
sampler::push_request(pid_t tid, request_kind kind)
{
    {
        const std::lock_guard<common::spin_mutex> lock{ m_requests_mutex };
        // Checked under the lock: stop() clears the queue under it after m_running
        // becomes false, so no request outlives a run.
        if(!m_running.load(std::memory_order_acquire))
        {
            return;
        }
        m_requests.push_back(thread_request{ .tid = tid, .kind = kind });
    }
    // Without it the worker applies the request only after its wait times out (10 ms):
    // the start of every thread, and threads shorter than that, would go unsampled.
    m_backend->wake();
}

void
sampler::register_thread(threads::pid_type tid)
{
    push_request(tid, request_kind::attach);
}

void
sampler::unregister_thread(threads::pid_type tid) noexcept
{
    // A std::bad_alloc from the queue leaves this noexcept function: std::terminate.
    // Accepted: a lost detach would keep the timer and the ring slot of a dead tid.
    push_request(tid, request_kind::detach);
}

void
sampler::apply_thread_requests()
{
    auto requests = std::vector<thread_request>{};
    {
        const std::lock_guard<common::spin_mutex> lock{ m_requests_mutex };
        requests.swap(m_requests);
    }
    if(requests.empty())
    {
        return;
    }

    // An attach whose detach is in the same batch: the thread has already ended, and
    // timer_create() would fail for it. Neither is applied.
    auto skipped        = std::vector<bool>(requests.size(), false);
    auto pending_attach = std::unordered_map<pid_t, std::size_t>{};
    for(std::size_t i = 0; i < requests.size(); ++i)
    {
        const auto& request = requests[i];
        if(request.kind == request_kind::attach)
        {
            pending_attach[request.tid] = i;
            continue;
        }
        const auto attach = pending_attach.find(request.tid);
        if(attach != pending_attach.end())
        {
            skipped[attach->second] = true;
            skipped[i]              = true;
            pending_attach.erase(attach);
        }
    }

    const std::lock_guard<std::mutex> state_lock{ m_state_mutex };
    for(std::size_t i = 0; i < requests.size(); ++i)
    {
        if(skipped[i])
        {
            continue;
        }
        const auto& request = requests[i];
        switch(request.kind)
        {
            case request_kind::attach: attach_thread(request.tid); break;
            case request_kind::detach:
                m_streaming->on_tid_exit(request.tid);
                m_backend->detach_tid(request.tid);
                break;
            default:
                throw std::logic_error(fmt::format("request_kind {} not handled",
                                                   static_cast<int>(request.kind)));
        }
    }
}

void
sampler::attach_thread(pid_t tid)
{
    // A failed attach costs only this thread's samples: it runs unsampled.
    try
    {
        m_backend->attach_tid(tid);
        // attach_tid() returns without a timer for a thread that has already ended.
        if(m_backend->is_tracked(tid))
        {
            m_attached_threads.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
            // Thread was shorter than the worker's wake-up
            LOG_DEBUG("{}: thread {} ended before its timer was armed",
                      k_cpu_snap_display_name, tid);
        }
    } catch(const std::runtime_error& e)
    {
        on_attach_failure(tid, e);
    } catch(const std::bad_alloc& e)
    {
        on_attach_failure(tid, e);
    }
}

void
sampler::on_attach_failure(pid_t tid, const std::exception& error)
{
    m_failed_attaches.fetch_add(1, std::memory_order_relaxed);
    if(!std::exchange(m_attach_failure_logged, true))
    {
        LOG_WARNING("{}: thread {} is not sampled: {}; the run summary counts later "
                    "failures",
                    k_cpu_snap_display_name, tid, error.what());
    }
}

void
sampler::worker_loop() noexcept
{
    const auto on_exception = [this](const std::exception& error) noexcept {
        m_worker_failed.store(true, std::memory_order_release);
        LOG_ERROR("{}: worker thread terminated by an exception: {}",
                  k_cpu_snap_display_name, error.what());
    };
    try
    {
        // Level-triggered wait is owned by the backend. The timeout bounds the latency
        // of shutdown and of thread attaches and detaches when no ring has data.
        constexpr int k_wait_timeout_ms = 10;

        while(!m_shutdown.load(std::memory_order_acquire))
        {
            (void) m_backend->wait(k_wait_timeout_ms);
            drain_once();
            apply_thread_requests();
        }
    }
    // A runtime failure, such as a sink error, ends this process's stream and keeps the
    // process running. Anything else is a bug: it leaves this noexcept function and calls
    // std::terminate.
    catch(const std::runtime_error& e)
    {
        on_exception(e);
    } catch(const std::bad_alloc& e)
    {
        on_exception(e);
    }
}

}  // namespace rocprofsys::services::callstack
