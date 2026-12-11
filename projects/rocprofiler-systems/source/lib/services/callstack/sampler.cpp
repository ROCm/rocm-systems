// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Out-of-line implementations of rocprofsys::callstack::sampler. The
// header keeps the class declaration + trivial accessors; this TU owns
// the heavy bodies and builds the signal trigger at construction.

#include "services/callstack/sampler.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <csignal>

#include <cpu_snap/core/frame_limits.hpp>
#include <cpu_snap/core/types.hpp>
#include <cpu_snap/error.hpp>
#include <cpu_snap/sampling/clock_kind.hpp>
#include <cpu_snap/sampling/fork_registry.hpp>
#include <cpu_snap/sampling/logger.hpp>
#include <cpu_snap/sampling/streaming_pipeline.hpp>
#include <cpu_snap/sampling/thread_tracker.hpp>
#include <cpu_snap/sampling/triggers/signal/backend.hpp>

namespace rocprofsys::callstack
{

namespace
{

using ::cpu_snap::config_error;
using ::cpu_snap::sampling::clock_kind;
using ::cpu_snap::sampling::log_level;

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
constexpr bool          k_include_main_thread  = true;
constexpr std::chrono::milliseconds k_rescan_period{ 100 };

void
validate_config(const sampler::config& cfg)
{
    if(cfg.signal.sample_freq_hz == 0)
    {
        throw config_error("signal.sample_freq_hz must be > 0");
    }
}

[[nodiscard]] triggers::signal::backend::config
make_signal_config(const sampler::config& cfg) noexcept
{
    return triggers::signal::backend::config{
        .freq_hz              = cfg.signal.sample_freq_hz,
        .signal_no            = SIGRTMIN + static_cast<int>(k_signal_rt_offset),
        .stack_snapshot_bytes = k_stack_snapshot_bytes,
        .callchain_depth      = k_callchain_depth,
        .ring_capacity        = k_ring_capacity,
        .start_delay_ns       = k_start_delay_ns,
        .clock                = k_clock,
    };
}

[[nodiscard]] std::string
describe_exception(std::exception_ptr error)
{
    try
    {
        std::rethrow_exception(std::move(error));
    } catch(const std::exception& e)
    {
        return e.what();
    } catch(...)
    {
        return "unknown error";
    }
}

}  // namespace

sampler::sampler(config cfg)
: m_cfg{ std::move(cfg) }
{
    validate_config(m_cfg);
    m_threads.emplace(internal::proc_thread_source(), m_cfg.logger, k_clock,
                      k_include_main_thread, m_cfg.threads.is_excluded);

    m_backend = std::make_unique<triggers::signal::backend>(make_signal_config(m_cfg));

    internal::emit(m_cfg.logger, k_clock, log_level::info, [&] {
        return "configuration: backend=signal clock=boottime unwind=dwarf (auto_best) "
               "freq=" +
               std::to_string(m_cfg.signal.sample_freq_hz) + "Hz";
    });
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
    internal::fork_registry::remove(this);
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
            const auto                        guard = hold_rescan_guard();
            const std::lock_guard<std::mutex> lk(m_state_mutex);
            m_streaming.emplace(build_streaming_config());
            m_final_stream_stats = {};

            m_threads->attach_initial(*m_backend, excluded_tid());
        }

        m_shutdown.store(false, std::memory_order_relaxed);
        m_worker_failed.store(false, std::memory_order_relaxed);
        m_worker = std::thread([this] { worker_loop(); });
        internal::fork_registry::add(this, [](void* self) noexcept {
            static_cast<sampler*>(self)->on_child_fork();
        });
        m_running.store(true, std::memory_order_release);
    } catch(...)
    {
        rollback_start();
        throw;
    }

    internal::emit(m_cfg.logger, k_clock, log_level::info, [this] {
        return "sampler started: backend=signal freq=" +
               std::to_string(m_cfg.signal.sample_freq_hz) + " unwind=dwarf";
    });
}

void
sampler::rollback_start() noexcept
{
    m_shutdown.store(true, std::memory_order_release);
    if(m_worker.joinable()) m_worker.join();
    internal::fork_registry::remove(this);

    const std::lock_guard<std::mutex> lk(m_state_mutex);
    m_backend->close_all();
    m_threads->reset();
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
        m_peak_tracked.store(m_backend->tracked_tids(), std::memory_order_relaxed);
        m_backend->close_all();
        m_threads->reset();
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

    internal::emit(m_cfg.logger, k_clock, log_level::info, [this] {
        return "sampler stopped: samples=" + std::to_string(total_samples()) +
               " dropped=" + std::to_string(streaming_dropped_samples()) +
               " internal_errors=" + std::to_string(streaming_internal_errors()) +
               " live_stack_samples=" + std::to_string(unwinder_live_stack_samples());
    });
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
        .sink               = m_cfg.streaming.sink,
        .chunk_bytes        = ::cpu_snap::core::k_default_chunk_bytes,
        .maps_poll_interval = internal::k_default_pipeline_interval,
        .trie_max_nodes     = internal::k_default_trie_max_nodes,
        .total_counter      = &m_total,
        .lost_counter       = &m_lost,
        .clock              = k_clock,
    };
}

pid_t
sampler::excluded_tid() const noexcept
{
    // The sampler never samples its own worker thread.
    return m_worker_tid.load(std::memory_order_acquire);
}

std::shared_ptr<void>
sampler::hold_rescan_guard() const
{
    return m_cfg.threads.rescan_guard ? m_cfg.threads.rescan_guard() : nullptr;
}

void
sampler::rescan_threads()
{
    const auto guard   = hold_rescan_guard();
    const auto current = m_threads->poll();
    if(!current)
    {
        m_rescan_failures.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const std::lock_guard<std::mutex> lk(m_state_mutex);
    const auto                        result = m_threads->rescan(
        *m_backend, m_streaming ? &*m_streaming : nullptr, excluded_tid(), *current);
    m_rescan_failures.fetch_add(result.failed_attaches, std::memory_order_relaxed);
}

void
sampler::worker_loop() noexcept
{
    m_worker_tid.store(static_cast<pid_t>(::syscall(SYS_gettid)),
                       std::memory_order_release);
    try
    {
        // Level-triggered wait is owned by the backend. Timeout bounds
        // tick latency so shutdown + rescan still fire when no ring has
        // data.
        constexpr int k_wait_timeout_ms = 10;
        auto          next_rescan = std::chrono::steady_clock::now() + k_rescan_period;

        while(!m_shutdown.load(std::memory_order_acquire))
        {
            (void) m_backend->wait(k_wait_timeout_ms);
            drain_once();

            if(std::chrono::steady_clock::now() >= next_rescan)
            {
                rescan_threads();
                next_rescan = std::chrono::steady_clock::now() + k_rescan_period;
            }
        }
    }
    // Worker must not propagate to std::terminate.
    catch(...)
    {
        m_worker_failed.store(true, std::memory_order_release);
        internal::emit(m_cfg.logger, k_clock, log_level::error, [] {
            return "worker thread terminated by an exception: " +
                   describe_exception(std::current_exception());
        });
    }
}

}  // namespace rocprofsys::callstack
