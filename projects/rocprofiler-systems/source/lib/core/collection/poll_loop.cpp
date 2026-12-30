// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/collection/poll_loop.hpp"
#include "common/clocks.hpp"
#include "logger/debug.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace rocprofsys::collection
{
template <typename Fn>
bool
poll_loop::guarded(Fn&& func) const noexcept
{
    try
    {
        return std::forward<Fn>(func)();
    } catch(const std::exception& error)
    {
        log_stopped(error.what());
    } catch(...)
    {
        log_stopped("unknown exception");
    }
    return false;
}

poll_loop::poll_loop(std::string name)
: m_name(std::move(name))
{}

poll_loop::~poll_loop() { stop(); }

void
poll_loop::start(std::chrono::nanoseconds interval, callback func, thread_start on_start)
{
    if(m_started)
    {
        throw std::logic_error("poll_loop '" + m_name + "' started twice");
    }
    if(interval <= std::chrono::nanoseconds::zero())
    {
        throw std::invalid_argument("poll_loop '" + m_name +
                                    "': the interval must be positive");
    }
    m_callback = std::move(func);
    m_on_start = std::move(on_start);
    m_thread   = std::jthread([this, interval = std::min(interval, k_max_poll_interval)](
                                const std::stop_token& token) { run(token, interval); });
    m_ready.count_down();
    m_started = true;
}

void
poll_loop::stop()
{
    if(!m_thread.joinable())
    {
        return;
    }
    m_thread.request_stop();
    if(m_thread.get_id() == std::this_thread::get_id())
    {
        m_thread.detach();
        return;
    }
    m_thread.join();
}

void
poll_loop::run(const std::stop_token& token, std::chrono::nanoseconds interval)
{
    m_ready.wait();

    if(m_on_start && !guarded([this] {
           m_on_start();
           return true;
       }))
    {
        return;
    }

    std::mutex                  mutex;
    std::condition_variable_any wake;
    auto                        due = std::chrono::steady_clock::now();
    while(!token.stop_requested())
    {
        {
            std::unique_lock lock{ mutex };
            wake.wait_until(lock, token, due, [] { return false; });
        }
        if(token.stop_requested() ||
           !guarded([this] { return m_callback(clocks::timeline::now_ns()); }))
        {
            return;
        }
        due = next_tick(due, std::chrono::steady_clock::now(), interval);
    }
}

void
poll_loop::log_stopped(std::string_view reason) const noexcept
{
    // A throw here would escape the thread body and terminate the process
    try
    {
        LOG_ERROR("collection: '{}' stopped polling: {}", m_name, reason);
    } catch(...)
    {
        return;
    }
}
}  // namespace rocprofsys::collection
