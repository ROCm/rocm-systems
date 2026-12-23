// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/collection/poll_driver.hpp"
#include "common/clocks.hpp"
#include "core/collection/fork_gate.hpp"
#include "core/collection/source_options.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace rocprofsys::collection
{
namespace
{
/** Timeline ns at which a source started now has run for `duration`; max when that
 * does not fit (no limit). */
[[nodiscard]] std::uint64_t
deadline_after(std::chrono::nanoseconds duration)
{
    constexpr auto k_max = std::numeric_limits<std::uint64_t>::max();
    const auto     now   = clocks::timeline::now_ns();
    const auto     span  = static_cast<std::uint64_t>(duration.count());
    return span > k_max - now ? k_max : now + span;
}
}  // namespace

poll_driver::poll_driver(std::string name, source_options options, poll_fn poll)
: m_name(std::move(name))
, m_options(std::move(options))
, m_poll(std::move(poll))
, m_poll_loop(m_name)
{}

void
poll_driver::start()
{
    if(m_options.duration < std::chrono::nanoseconds::zero())
    {
        throw std::invalid_argument("collection: a source duration must not be negative");
    }
    m_deadline_ns = deadline_after(m_options.duration);
    m_poll_loop.start(
        m_options.interval,
        [this](std::uint64_t timeline_ns) { return tick(timeline_ns); },
        [this] { init_thread(); });
}

void
poll_driver::init_thread()
{
    m_poll_thread.store(std::this_thread::get_id());
    if(!m_options.on_thread_start)
    {
        return;
    }
    const fork_gate::poll_pass pass{ m_gate, fork_gate::poll_pass::k_wait };
    try
    {
        m_options.on_thread_start(m_name);
    } catch(const std::exception& error)
    {
        // The poll_loop's "stopped polling" line then names the step that failed
        throw std::runtime_error(
            fmt::format("on_thread_start() failed: {}", error.what()));
    }
}

void
poll_driver::pause() noexcept
{
    m_paused.store(true, std::memory_order_release);
}

void
poll_driver::resume() noexcept
{
    m_paused.store(false, std::memory_order_release);
}

void
poll_driver::before_fork()
{
    m_gate.begin_fork();
}

void
poll_driver::after_fork()
{
    m_gate.end_fork();
}

bool
poll_driver::stop()
{
    m_poll_loop.stop();
    if(m_poll_thread.load() == std::this_thread::get_id())
    {
        LOG_WARNING("collection: source '{}' stopped by its own poll; release skipped",
                    m_name);
        return false;
    }
    return true;
}

bool
poll_driver::tick(std::uint64_t timeline_ns)
{
    if(timeline_ns >= m_deadline_ns)
    {
        return false;
    }
    const auto sample_ns = clocks::timeline::now_ns();
    // Checked inside the pass: before_fork() then also waits for a tick that saw the
    // pause flag before it changed
    const fork_gate::poll_pass pass{ m_gate };
    if(!pass || m_paused.load(std::memory_order_acquire))
    {
        return true;
    }
    m_poll(sample_ns);
    return true;
}
}  // namespace rocprofsys::collection
