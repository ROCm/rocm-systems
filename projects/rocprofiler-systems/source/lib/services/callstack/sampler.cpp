// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Out-of-line implementations of rocprofsys::services::callstack::sampler. The
// header keeps the class declaration + trivial accessors; this TU owns
// the heavy bodies.

#include "services/callstack/sampler.hpp"
#include "common/spin_mutex.hpp"
#include "logger/debug.hpp"
#include "services/callstack/display_name.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/streaming_pipeline.hpp"
#include "services/threads/types.hpp"

#include <fmt/format.h>

#include <atomic>
#include <cmath>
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

#include <pthread.h>

namespace rocprofsys::services::callstack
{

namespace
{

[[nodiscard]] sampler::config
validated(sampler::config cfg)
{
    if(!std::isfinite(cfg.sample_freq_hz) || cfg.sample_freq_hz < k_min_sample_freq_hz)
    {
        throw std::invalid_argument(fmt::format(
            "sample_freq_hz must be a finite number of at least {} Hz, not {}",
            k_min_sample_freq_hz, cfg.sample_freq_hz));
    }
    return cfg;
}

// First address above the calling thread's stack, or 0 if glibc cannot tell.
[[nodiscard]] std::uint64_t
own_stack_end()
{
    pthread_attr_t attributes{};
    if(::pthread_getattr_np(::pthread_self(), &attributes) != 0)
    {
        return 0;
    }
    void*       begin = nullptr;
    std::size_t size  = 0;
    (void) ::pthread_attr_getstack(&attributes, &begin, &size);
    (void) ::pthread_attr_destroy(&attributes);
    // The address as a number: it is only compared and computed with, never read through.
    return reinterpret_cast<std::uint64_t>(begin) + size;
}

}  // namespace

sampler::sampler(config cfg)
: m_cfg{ validated(std::move(cfg)) }
, m_capture{ m_cfg.sample_freq_hz }
{}

sampler::~sampler()
{
    // Dtor must not throw; stop() may throw on worker.join() if the
    // worker was already joined out-of-band, or with what the sink throws.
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
    // The worker thread does not exist in the child (fork copies only the calling
    // thread), so pthread_detach() on its handle is undefined. A new object takes its
    // place without destroying it, which would call std::terminate.
    std::construct_at(&m_worker);
    m_capture.on_child_fork();
    // The worker may have been writing to the pipeline. The old one is leaked, its state
    // is not known: nothing of it is written to the sink, which the parent owns.
    std::construct_at(&m_streaming);
    // The worker may have held the mutex at fork time; it can never unlock it here.
    std::construct_at(&m_state_mutex);
    // Another thread may have held the spin lock or been inside push_back(). The old
    // queue is leaked, its state is not known.
    std::construct_at(&m_requests_mutex);
    std::construct_at(&m_requests);
    m_running.store(false, std::memory_order_release);
    m_paused.store(false, std::memory_order_release);
}

void
sampler::start()
{
    if(m_running.load(std::memory_order_acquire))
    {
        return;
    }

    try
    {
        m_paused.store(false, std::memory_order_release);
        {
            const std::lock_guard<std::mutex> lock(m_state_mutex);
            m_streaming.emplace(build_streaming_config());
            m_final_stream_stats = {};
        }

        // The stats count one run: one sampler serves every session of the process.
        m_total.store(0, std::memory_order_relaxed);
        m_lost.store(0, std::memory_order_relaxed);
        m_attached_threads.store(0, std::memory_order_relaxed);
        m_failed_attaches.store(0, std::memory_order_relaxed);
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
    if(m_worker.joinable())
    {
        m_worker.join();
    }

    const std::lock_guard<std::mutex> lock(m_state_mutex);
    m_capture.close_all();
    if(m_streaming)
    {
        m_streaming->abandon();
        m_streaming.reset();
    }
}

void
sampler::pause() noexcept
{
    if(!m_running.load(std::memory_order_acquire))
    {
        return;
    }
    if(m_paused.exchange(true, std::memory_order_acq_rel))
    {
        return;
    }
    const std::lock_guard<std::mutex> lock(m_state_mutex);
    m_capture.disable_all();
}

void
sampler::resume() noexcept
{
    if(!m_running.load(std::memory_order_acquire))
    {
        return;
    }
    if(!m_paused.exchange(false, std::memory_order_acq_rel))
    {
        return;
    }
    const std::lock_guard<std::mutex> lock(m_state_mutex);
    m_capture.enable_all();
}

void
sampler::stop()
{
    if(!m_running.exchange(false, std::memory_order_acq_rel))
    {
        return;
    }
    {
        // Before the wait for the worker: the calling thread may be a sampled one, and
        // its samples would be of that wait. The worker takes the mutex too, so it must
        // be free again before the join.
        const std::lock_guard<std::mutex> lock(m_state_mutex);
        m_capture.disable_all();
    }
    // A stopped sampler is not a paused one: a later resume() has nothing to resume.
    m_paused.store(false, std::memory_order_release);
    discard_requests();
    m_shutdown.store(true, std::memory_order_release);
    if(m_worker.joinable())
    {
        m_worker.join();
    }

    const std::lock_guard<std::mutex> lock(m_state_mutex);
    // A failed worker may have left a sink error behind: the stream ends where the
    // worker stopped, and nothing more is written to it.
    const bool worker_failed = m_worker_failed.load(std::memory_order_acquire);
    // Again: a resume() that had checked m_running before it became false may have armed
    // the timers since.
    m_capture.disable_all();
    if(!worker_failed)
    {
        try
        {
            drain_once();
        } catch(...)
        {
            // The sink failed: release the run as after a failed worker, or the next
            // start() would take over its timers and stream.
            m_capture.close_all();
            end_stream(true);
            throw;
        }
    }
    m_capture.close_all();
    end_stream(worker_failed);
}

void
sampler::discard_requests() noexcept
{
    // From here no callback queues a request: push_request() checks m_running under
    // this lock. The threads that still run lose their timers in stop()'s close_all().
    const std::lock_guard<common::spin_mutex> lock{ m_requests_mutex };
    m_requests.clear();
}

void
sampler::end_stream(bool worker_failed)
{
    if(!m_streaming)
    {
        return;
    }
    if(worker_failed)
    {
        m_streaming->abandon();
    }
    else
    {
        m_streaming->finalize();
    }
    m_final_stream_stats = m_streaming->current_stats();
    m_streaming.reset();
}

void
sampler::drain_once()
{
    m_capture.drain_into(open_stream());
}

streaming_pipeline&
sampler::open_stream()
{
    // All callers run only while a stream is open.
    if(!m_streaming)
    {
        throw std::logic_error("sampler: drain without a streaming pipeline");
    }
    return *m_streaming;
}

streaming_pipeline::config
sampler::build_streaming_config()
{
    return streaming_pipeline::config{
        .sink          = m_cfg.sink,
        .total_counter = &m_total,
        .lost_counter  = &m_lost,
    };
}

void
sampler::push_request(const thread_request& request)
{
    {
        const std::lock_guard<common::spin_mutex> lock{ m_requests_mutex };
        // Checked under the lock: stop() clears the queue under it after m_running
        // becomes false, so no request outlives a run.
        if(!m_running.load(std::memory_order_acquire))
        {
            return;
        }
        m_requests.push_back(request);
    }
    // Without it the worker applies the request only after its wait times out (10 ms):
    // the start of every thread, and threads shorter than that, would go unsampled.
    m_capture.wake();
}

void
sampler::register_thread(threads::pid_type tid)
{
    // Asked here, not on the worker: only the thread itself can ask for its stack. When
    // another thread reports the main thread, this is the end of that other stack. It
    // cannot cut a copy short: it is below the sampled stack and ignored, or above it.
    push_request(
        { .tid = tid, .kind = request_kind::attach, .stack_end = own_stack_end() });
}

void
sampler::unregister_thread(threads::pid_type tid) noexcept
{
    // A std::bad_alloc from the queue leaves this noexcept function: std::terminate.
    // Accepted: a lost detach would keep the timer and the ring slot of a dead tid.
    push_request({ .tid = tid, .kind = request_kind::detach });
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
    auto pending_attach = std::unordered_map<threads::pid_type, std::size_t>{};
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
            case request_kind::attach: attach_thread(request); break;
            case request_kind::detach:
                m_capture.detach_tid(request.tid, open_stream());
                break;
            default:
                throw std::logic_error(fmt::format("request_kind {} not handled",
                                                   static_cast<int>(request.kind)));
        }
    }
}

void
sampler::attach_thread(const thread_request& request)
{
    const threads::pid_type tid = request.tid;
    // A failed attach costs only this thread's samples: it runs unsampled.
    try
    {
        // Before the timer: no thread has samples without being registered.
        m_cfg.on_attach(tid);
        m_capture.attach_tid(tid, request.stack_end);
        // attach_tid() returns without a timer for a thread that has already ended.
        if(m_capture.is_tracked(tid))
        {
            m_attached_threads.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
            // Thread was shorter than the worker's wake-up
            LOG_DEBUG("{}: thread {} ended before its timer was armed", k_display_name,
                      tid);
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
sampler::on_attach_failure(threads::pid_type tid, const std::exception& error)
{
    m_failed_attaches.fetch_add(1, std::memory_order_relaxed);
    if(!std::exchange(m_attach_failure_logged, true))
    {
        LOG_WARNING("{}: thread {} is not sampled: {}; the run summary counts later "
                    "failures",
                    k_display_name, tid, error.what());
    }
}

void
sampler::worker_loop() noexcept
{
    const auto on_exception = [this](const std::exception& error) noexcept {
        m_worker_failed.store(true, std::memory_order_release);
        LOG_ERROR("{}: worker thread terminated by an exception: {}", k_display_name,
                  error.what());
    };
    try
    {
        // Level-triggered wait is owned by m_capture. The timeout bounds the latency
        // of shutdown and of thread attaches and detaches when no ring has data.
        constexpr int k_wait_timeout_ms = 10;

        while(!m_shutdown.load(std::memory_order_acquire))
        {
            (void) m_capture.wait(k_wait_timeout_ms);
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
