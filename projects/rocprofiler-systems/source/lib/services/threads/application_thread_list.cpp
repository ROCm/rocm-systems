// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/application_thread_list.hpp"

#include "core/state.hpp"
#include "services/threads/types.hpp"

#include <memory>
#include <mutex>
#include <unordered_set>

namespace rocprofsys::services::threads
{
bool
application_thread_list::add(pid_type tid)
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_tids.insert(tid).second;
}

bool
application_thread_list::remove(pid_type tid)
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_tids.erase(tid) > 0;
}

bool
application_thread_list::contains(pid_type tid) const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_tids.contains(tid);
}

std::unordered_set<pid_type>
application_thread_list::snapshot() const
{
    const auto            internal = state::thread::scoped(state::thread::Internal);
    const std::lock_guard lock{ m_mutex };
    return m_tids;
}

void
application_thread_list::reset_after_fork() noexcept
{
    std::construct_at(&m_mutex);
    m_tids.clear();
}
}  // namespace rocprofsys::services::threads
