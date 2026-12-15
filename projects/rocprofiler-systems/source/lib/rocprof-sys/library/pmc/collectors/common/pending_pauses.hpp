// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/spin_mutex.hpp"

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::collectors
{

/**
 * @brief FIFO of pause timestamps whose zero-valued samples are not written yet.
 *
 * A pause is raised on an application thread, which must not wait for the sampler
 * thread to finish an AMD SMI sweep. The pause is queued here and written by whoever
 * next holds the AMD SMI lock. Every queued timestamp is kept, so closes that land
 * inside one sweep each get their own sample.
 *
 * The lock is a spin lock because pause() can run beneath the pthread mutex gotcha,
 * where a std::mutex would re-enter the wrapper. Callers that need it held across a
 * fork call lock() and unlock() directly.
 */
class pending_pauses
{
public:
    /**
     * @brief Queue a pause timestamp behind the ones already queued.
     *
     * @param timestamp Time of the pause in nanoseconds. Callers push in
     * non-decreasing order, so the queue stays sorted without sorting.
     * @throws std::bad_alloc If the queue cannot grow.
     */
    void push(std::int64_t timestamp)
    {
        const std::scoped_lock lock{ m_mutex };
        m_timestamps.push_back(timestamp);
    }

    /**
     * @brief Remove and return every queued timestamp, oldest first.
     *
     * @return The queued timestamps, or an empty vector if nothing is queued.
     */
    [[nodiscard]] std::vector<std::int64_t> take_all()
    {
        const std::scoped_lock lock{ m_mutex };
        return std::exchange(m_timestamps, std::vector<std::int64_t>{});
    }

    /**
     * @brief Report whether nothing is queued, without taking anything out.
     *
     * Lets the sampler skip the AMD SMI lock when there is no pause to write.
     */
    [[nodiscard]] bool empty() const
    {
        const std::scoped_lock lock{ m_mutex };
        return m_timestamps.empty();
    }

    /// Acquire the queue lock. Pair with unlock().
    void lock() noexcept { m_mutex.lock(); }

    /// Release the queue lock. Callable from a thread other than the one that locked.
    void unlock() noexcept { m_mutex.unlock(); }

private:
    mutable spin_mutex        m_mutex;
    std::vector<std::int64_t> m_timestamps;
};

}  // namespace rocprofsys::pmc::collectors
