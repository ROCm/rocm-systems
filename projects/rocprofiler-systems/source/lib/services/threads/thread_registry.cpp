// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/thread_registry.hpp"

#include "backends/posix/backend.hpp"
#include "common/static_object.hpp"
#include "core/state.hpp"
#include "logger/debug.hpp"
#include "services/threads/thread_subscriber_interface.hpp"
#include "services/threads/types.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocprofsys::services::threads
{
namespace
{
// Kind the calling thread was registered with. Survives fork in the child, where it is
// the only record of what the forking thread is.
thread_local std::optional<thread_kind> g_current_kind;

constexpr const char*
to_string(thread_kind kind)
{
    switch(kind)
    {
        case thread_kind::application: return "application";
        case thread_kind::internal: return "internal";
        default:
            throw std::logic_error(
                fmt::format("thread_kind {} not handled", static_cast<int>(kind)));
    }
}

std::string
join_sorted(const std::unordered_set<pid_type>& tids)
{
    std::vector<pid_type> sorted{ tids.begin(), tids.end() };
    std::ranges::sort(sorted);
    return fmt::format("{}", fmt::join(sorted, ", "));
}
}  // namespace

void
thread_registry::add_thread(pid_type tid, thread_kind kind)
{
    const std::lock_guard publish{ m_publish_mutex };
    {
        const auto            internal = state::thread::scoped(state::thread::Internal);
        const std::lock_guard lock{ m_mutex };
        if(m_application.contains(tid) || m_internal.contains(tid))
        {
            throw std::logic_error(fmt::format(
                "thread {} added as {} is already registered", tid, to_string(kind)));
        }
        if(kind == thread_kind::application)
        {
            m_application.insert(tid);
        }
        else
        {
            m_internal.insert(tid);
        }
    }

    if(tid == backends::posix::backend::current_tid())
    {
        g_current_kind = kind;
    }

    if(kind != thread_kind::application)
    {
        return;
    }
    for(const auto& subscriber : live_subscribers())
    {
        subscriber->register_thread(tid);
    }
}

void
thread_registry::remove_thread(pid_type tid)
{
    const std::lock_guard publish{ m_publish_mutex };
    bool                  is_application = false;
    {
        const auto            internal = state::thread::scoped(state::thread::Internal);
        const std::lock_guard lock{ m_mutex };
        is_application = m_application.contains(tid);
    }
    if(is_application)
    {
        for(const auto& subscriber : live_subscribers())
        {
            subscriber->unregister_thread(tid);
        }
    }

    {
        const auto            internal = state::thread::scoped(state::thread::Internal);
        const std::lock_guard lock{ m_mutex };
        if(m_application.erase(tid) == 0 && m_internal.erase(tid) == 0)
        {
            throw std::logic_error(
                fmt::format("thread {} removed but not registered", tid));
        }
    }

    if(tid == backends::posix::backend::current_tid())
    {
        g_current_kind.reset();
    }
}

void
thread_registry::register_main_thread()
{
    // Not created by pthread_create, so the gotcha never registers it; init may run on a
    // helper thread (attach).
    auto const tid = backends::posix::backend::current_pid();
    if(contains(tid))
    {
        return;
    }
    add_thread(tid, thread_kind::application);
    LOG_DEBUG("Thread {} registered as application (main thread)", tid);
}

bool
thread_registry::contains(pid_type tid) const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_application.contains(tid) || m_internal.contains(tid);
}

bool
thread_registry::is_internal(pid_type tid) const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_internal.contains(tid);
}

void
thread_registry::subscribe(std::weak_ptr<thread_subscriber_interface> subscriber)
{
    const std::shared_ptr<thread_subscriber_interface> live{ subscriber };
    const std::lock_guard                              publish{ m_publish_mutex };
    std::vector<pid_type>                              existing;
    {
        const auto            internal = state::thread::scoped(state::thread::Internal);
        const std::lock_guard lock{ m_mutex };
        m_subscribers.push_back(std::move(subscriber));
        existing.assign(m_application.begin(), m_application.end());
    }
    std::ranges::sort(existing);
    for(const auto tid : existing)
    {
        live->register_thread(tid);
    }
}

std::vector<std::shared_ptr<thread_subscriber_interface>>
thread_registry::live_subscribers()
{
    std::vector<std::shared_ptr<thread_subscriber_interface>> live;
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    for(const auto& subscriber : m_subscribers)
    {
        if(auto alive = subscriber.lock())
        {
            live.push_back(std::move(alive));
        }
    }
    std::erase_if(m_subscribers,
                  [](const auto& subscriber) { return subscriber.expired(); });
    return live;
}

void
thread_registry::reset_after_fork(pid_type forking_tid) noexcept
{
    // fork() may have caught another thread inside insert/erase, so the inherited sets
    // can be torn: rebuild them in place instead of walking them with clear().
    std::construct_at(&m_publish_mutex);
    std::construct_at(&m_mutex);
    std::construct_at(&m_internal);
    std::construct_at(&m_application);
    std::construct_at(&m_subscribers);

    if(!g_current_kind.has_value())
    {
        return;
    }
    if(*g_current_kind == thread_kind::application)
    {
        m_application.insert(forking_tid);
    }
    else
    {
        m_internal.insert(forking_tid);
    }
}

std::string
thread_registry::dump() const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return fmt::format("application: [{}] internal: [{}]", join_sorted(m_application),
                       join_sorted(m_internal));
}

thread_registry&
get_thread_registry()
{
    static auto*& s_registry =
        common::static_object<thread_registry>::construct(common::do_not_destroy{});
    return *s_registry;
}
}  // namespace rocprofsys::services::threads
