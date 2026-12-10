// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/control/session.hpp"
#include "core/control/waitable_clocks/contract.hpp"
#include "core/state.hpp"
#include "services/threads/internal_thread_list.hpp"

#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

namespace rocprofsys::control::triggers
{
/// A time_window's delay/duration schedule. Clock-agnostic - the same specs
/// can be handed to a time_window<Clock> for any Clock.
struct time_window_specs
{
    waitable_clocks::duration delay{};
    waitable_clocks::duration duration{};
};

template <waitable_clocks::contract Clock>
class time_window
{
public:
    time_window(std::shared_ptr<session> sess, Clock& clk, time_window_specs specs,
                scope event_scope = scope::global)
    : m_session{ std::move(sess) }
    , m_clock{ clk }
    , m_specs{ specs }
    , m_scope{ event_scope }
    {
        m_session->register_trigger(k_trigger_name, initial_action(m_specs), m_scope);
    }

    ~time_window()
    {
        stop();
        m_session->unregister_trigger(k_trigger_name, m_scope);
    }

    time_window(const time_window&)            = delete;
    time_window& operator=(const time_window&) = delete;
    time_window(time_window&&)                 = delete;
    time_window& operator=(time_window&&)      = delete;

    /// Spawn the worker thread that advances the window through delay and
    /// duration phases. Idempotent: a second call is a no-op. Not safe to
    /// call concurrently with stop() from a different thread than the one
    /// serializing start()/stop() calls (guarded via m_lifecycle_mutex).
    void start()
    {
        const auto thread_state_guard = state::thread::scoped(state::thread::Internal);
        const std::scoped_lock window_lk{ m_lifecycle_mutex };
        if(!has_window())
        {
            return;
        }
        if(m_thread.joinable())
        {
            return;
        }
        m_clock.reset();
        m_thread = std::thread{ [this]() { worker(); } };
    }

    void stop() noexcept
    {
        const auto thread_state_guard = state::thread::scoped(state::thread::Internal);
        const std::scoped_lock window_lk{ m_lifecycle_mutex };
        if(!m_thread.joinable())
        {
            return;
        }
        m_clock.interrupt();
        // join() throws if called from the thread being joined; stop() is
        // noexcept, so that would terminate. Treat self-join as already-stopped.
        if(m_thread.get_id() == std::this_thread::get_id())
        {
            return;
        }
        m_thread.join();
    }

private:
    static constexpr std::string_view k_trigger_name = "time_window";

    std::shared_ptr<session> m_session;
    Clock&                   m_clock;
    const time_window_specs  m_specs;
    const scope              m_scope;
    std::thread              m_thread;
    std::mutex               m_lifecycle_mutex;

    [[nodiscard]] static action initial_action(const time_window_specs& specs) noexcept
    {
        if(specs.delay > waitable_clocks::duration::zero())
        {
            return action::pause;
        }
        if(specs.duration > waitable_clocks::duration::zero())
        {
            return action::trace;
        }
        return action::skip;
    }

    [[nodiscard]] bool has_window() const noexcept
    {
        return m_specs.delay > waitable_clocks::duration::zero() ||
               m_specs.duration > waitable_clocks::duration::zero();
    }

    void worker()
    {
        const services::threads::internal_thread_scope internal_thread{
            services::threads::get_internal_thread_list()
        };

        const auto thread_state_guard = state::thread::scoped(state::thread::Internal);

        const auto current_ts   = m_clock.now();
        const bool has_delay    = m_specs.delay > waitable_clocks::duration::zero();
        const bool has_duration = m_specs.duration > waitable_clocks::duration::zero();

        if(has_delay)
        {
            if(!m_clock.sleep_until(current_ts + m_specs.delay))
            {
                return;  // interrupted
            }
            m_session->set_action(k_trigger_name, action::trace, m_scope);
        }

        if(has_duration)
        {
            const auto end = current_ts + m_specs.delay + m_specs.duration;
            if(!m_clock.sleep_until(end))
            {
                return;  // interrupted
            }
            m_session->set_action(k_trigger_name, action::pause, m_scope);  // terminal
        }
    }
};
}  // namespace rocprofsys::control::triggers
