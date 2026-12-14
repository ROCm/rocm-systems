// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"

#include "backends/posix/backend.hpp"
#include "common/static_object.hpp"
#include "core/state.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>

namespace rocprofsys::services::threads
{
namespace
{
pid_type
current_tid()
{
    return backends::posix::backend::current_tid();
}
}  // namespace

creation_scope::creation_scope(std::shared_mutex& gate)
: m_state{ state::thread::scoped(state::thread::Internal) }
, m_lock{ gate }
{}

rescan_scope::rescan_scope(std::shared_mutex& gate)
: m_state{ state::thread::scoped(state::thread::Internal) }
, m_lock{ gate }
{}

rescan_scope::rescan_scope(std::shared_mutex& gate, std::try_to_lock_t)
: m_state{ state::thread::scoped(state::thread::Internal) }
, m_lock{ gate, std::try_to_lock }
{}

bool
rescan_scope::owns_lock() const noexcept
{
    return m_lock.owns_lock();
}

void
internal_thread_list::add(pid_type tid)
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    m_tids.insert(tid);
}

void
internal_thread_list::remove(pid_type tid)
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    m_tids.erase(tid);
}

bool
internal_thread_list::contains(pid_type tid) const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_tids.contains(tid);
}

void
internal_thread_list::prune_exited(std::span<const pid_type> live_tids)
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    std::erase_if(m_tids, [live_tids](pid_type tid) {
        return std::ranges::find(live_tids, tid) == live_tids.end();
    });
}

creation_scope
internal_thread_list::begin_creation() const
{
    return creation_scope{ m_gate };
}

rescan_scope
internal_thread_list::begin_rescan() const
{
    return rescan_scope{ m_gate };
}

rescan_scope
internal_thread_list::try_begin_rescan() const
{
    return rescan_scope{ m_gate, std::try_to_lock };
}

void
internal_thread_list::reset_after_fork() noexcept
{
    std::construct_at(&m_gate);
    std::construct_at(&m_mutex);
    m_tids.clear();
}

internal_thread_list&
get_internal_thread_list()
{
    static auto*& s_list =
        common::static_object<internal_thread_list>::construct(common::do_not_destroy{});
    return *s_list;
}

internal_thread_scope::internal_thread_scope(internal_thread_list& list)
: m_state{ state::thread::scoped(state::thread::Internal) }
, m_list{ &list }
, m_tid{ current_tid() }
{
    m_list->add(m_tid);
}

internal_thread_scope::~internal_thread_scope() { m_list->remove(m_tid); }

scoped_internal_thread::scoped_internal_thread(internal_thread_list& list)
: m_list{ &list }
, m_tid{ current_tid() }
{
    m_list->add(m_tid);
}

scoped_internal_thread::~scoped_internal_thread()
{
    if(m_list != nullptr)
    {
        m_list->remove(m_tid);
    }
}

scoped_internal_thread::scoped_internal_thread(scoped_internal_thread&& other) noexcept
: m_list{ std::exchange(other.m_list, nullptr) }
, m_tid{ other.m_tid }
{}
}  // namespace rocprofsys::services::threads
