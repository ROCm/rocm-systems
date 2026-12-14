// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "logger/debug.hpp"
#include "services/threads/internal_thread_list.hpp"
#include "services/threads/task_reader.hpp"
#include "services/threads/thread_observer_interface.hpp"
#include "services/threads/thread_subscriber_interface.hpp"
#include "services/threads/thread_watcher.hpp"

#include <fmt/format.h>

#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::services::threads
{
/// Who created a thread.
enum class thread_origin
{
    internal,
    application,
};

/// One reported change of a thread. `origin` and `name` of an exited thread are the
/// ones recorded when it started. The only production caller of run_once() ignores the
/// returned events (the monitor logs them itself); a caller that acts on a pass
/// subscribes with thread_monitor::subscribe() instead.
struct thread_event
{
    pid_type      tid;
    thread_origin origin;
    bool          started;
    std::string   name;
};

/**
 * @brief Observer that classifies thread changes against the internal thread list,
 *        logs them and prunes the list of exited threads.
 *
 * @tparam Posix Backend for `task_reader`.
 */
template <typename Posix>
class thread_monitor final : public thread_observer_interface
{
public:
    explicit thread_monitor(internal_thread_list& list)
    : m_list{ &list }
    {}

    /**
     * @brief Publish application threads to @p subscriber.
     *
     * It is told of every application thread that starts or exits from now on, in the
     * order subscribers were added. Not thread-safe: call it before the thread that
     * calls run_once() starts. The subscriber must outlive the monitor. No production
     * code subscribes yet.
     */
    void subscribe(thread_subscriber_interface& subscriber)
    {
        m_subscribers.push_back(&subscriber);
    }

    /**
     * @brief Run one scan while holding the rescan gate for the whole pass.
     * @return The started and exited threads of this pass; empty when the listing
     *         failed (logged as a warning once until a listing succeeds again).
     */
    [[nodiscard("the events are the result of the pass")]] std::vector<thread_event>
    run_once()
    {
        const auto gate = m_list->begin_rescan();
        m_events.clear();

        if(!m_watcher.scan(*this))
        {
            if(!m_listing_failed)
            {
                LOG_WARNING("Listing the threads of this process failed");
            }
            m_listing_failed = true;
            return {};
        }
        m_listing_failed = false;
        return std::move(m_events);
    }

    void on_thread_started(const thread_entry& entry) override
    {
        const auto origin = m_list->contains(entry.tid) ? thread_origin::internal
                                                        : thread_origin::application;
        auto       name   = task_reader<Posix>::read_comm(entry.tid);
        report(entry.tid, true, origin, name);
        m_started[entry.tid] = { .origin = origin, .name = std::move(name) };
        if(origin == thread_origin::application)
        {
            for(auto* subscriber : m_subscribers)
            {
                subscriber->register_thread(entry.tid);
            }
        }
    }

    void on_thread_exited(const thread_entry& entry) override
    {
        // The watcher reports an exit only for a thread it reported as started, and the
        // internal list has already dropped the thread by now.
        const auto found = m_started.find(entry.tid);
        if(found == m_started.end())
        {
            throw std::logic_error(
                fmt::format("thread {} exited without a recorded start", entry.tid));
        }
        report(entry.tid, false, found->second.origin, found->second.name);
        if(found->second.origin == thread_origin::application)
        {
            for(auto* subscriber : m_subscribers)
            {
                subscriber->unregister_thread(entry.tid);
            }
        }
        m_started.erase(found);
    }

    void on_scan_complete(std::span<const pid_type> live_tids) override
    {
        m_list->prune_exited(live_tids);
    }

private:
    static std::string_view to_string(thread_origin origin)
    {
        switch(origin)
        {
            case thread_origin::internal: return "internal";
            case thread_origin::application: return "application";
            default: throw std::logic_error("thread_origin not handled");
        }
    }

    struct started_thread
    {
        thread_origin origin;
        std::string   name;
    };

    void report(pid_type tid, bool started, thread_origin origin, const std::string& name)
    {
        LOG_WARNING("Thread {} '{}' {} {}", tid, name, to_string(origin),
                    started ? "started" : "exited");
        m_events.push_back(
            { .tid = tid, .origin = origin, .started = started, .name = name });
    }

    internal_thread_list*                     m_list;
    std::vector<thread_subscriber_interface*> m_subscribers;
    thread_watcher<Posix>                     m_watcher;
    std::vector<thread_event>                 m_events;
    std::map<pid_type, started_thread>        m_started;
    bool                                      m_listing_failed = false;
};
}  // namespace rocprofsys::services::threads
