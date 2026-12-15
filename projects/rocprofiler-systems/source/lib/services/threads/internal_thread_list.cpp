// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"

#include "core/state.hpp"
#include "services/threads/types.hpp"

#include <memory>
#include <mutex>
#include <unordered_set>

namespace rocprofsys::services::threads
{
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

std::unordered_set<pid_type>
internal_thread_list::snapshot() const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_tids;
}

void
internal_thread_list::reset_after_fork() noexcept
{
    std::construct_at(&m_mutex);
    m_tids.clear();
}

internal_thread_scope::internal_thread_scope()
: m_state{ state::thread::scoped(state::thread::Internal) }
{}
}  // namespace rocprofsys::services::threads
