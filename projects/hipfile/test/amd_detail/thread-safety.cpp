/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hipfile-warnings.h"
#include "thread-safety.h"

#include <chrono>
#include <condition_variable>
#include <future>

#include <gtest/gtest.h>

using namespace hipFile;
using namespace std::chrono_literals;

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

namespace {

struct Flag {
    Mutex             mutex;
    ConditionVariable changed;
    bool              set HIPFILE_GUARDED_BY(mutex){false};
};

void
setFlag(Flag &flag)
{
    ScopedLock<Mutex> lock{flag.mutex};
    flag.set = true;
    flag.changed.notify_all();
}

}

TEST(HipFileThreadSafety, WaitReturnsWhenNotified)
{
    Flag flag;

    // The setter starts while the mutex is held, so it can't set the flag until the wait releases the
    // mutex, and the loop always waits at least once
    std::future<void> setter;
    {
        ScopedLock<Mutex> lock{flag.mutex};
        setter = std::async(std::launch::async, [&flag] { setFlag(flag); });
        while (!flag.set) {
            flag.changed.wait(flag.mutex);
        }
    }
    setter.get();
}

TEST(HipFileThreadSafety, WaitUntilReturnsWhenNotified)
{
    Flag       flag;
    const auto deadline = std::chrono::steady_clock::now() + 1min;

    // As in WaitReturnsWhenNotified. Declared before the lock, so that if the assertion returns, the lock
    // is released before the future's destructor waits for the setter.
    std::future<void> setter;
    {
        ScopedLock<Mutex> lock{flag.mutex};
        setter = std::async(std::launch::async, [&flag] { setFlag(flag); });
        while (!flag.set) {
            ASSERT_EQ(flag.changed.waitUntil(flag.mutex, deadline), std::cv_status::no_timeout);
        }
    }
    setter.get();
}

TEST(HipFileThreadSafety, WaitUntilTimesOutHoldingTheMutex)
{
    Flag flag;

    std::future<void> setter;
    {
        ScopedLock<Mutex> lock{flag.mutex};
        const auto        deadline = std::chrono::steady_clock::now() + 10ms;
        // It can return early without being notified
        while (flag.changed.waitUntil(flag.mutex, deadline) != std::cv_status::timeout) {
        }

        // The mutex is still held, so another thread can't take it
        setter = std::async(std::launch::async, [&flag] { setFlag(flag); });
        ASSERT_EQ(setter.wait_for(200ms), std::future_status::timeout);
        ASSERT_FALSE(flag.set);
    }
    ASSERT_EQ(setter.wait_for(10s), std::future_status::ready);
}

TEST(HipFileThreadSafety, SharedLockExcludesScopedLock)
{
    SharedMutex mutex;

    std::future<void> reader;
    {
        ScopedLock<SharedMutex> lock{mutex};
        reader = std::async(std::launch::async, [&mutex] { SharedLock shared{mutex}; });
        ASSERT_EQ(reader.wait_for(200ms), std::future_status::timeout);
    }
    ASSERT_EQ(reader.wait_for(10s), std::future_status::ready);
}

TEST(HipFileThreadSafety, SharedLocksDontExcludeEachOther)
{
    SharedMutex mutex;

    // Declared before the lock, so that if the reader is blocked and the assertion returns, the lock is
    // released before the future's destructor waits for the reader
    std::future<void> reader;
    {
        SharedLock lock{mutex};
        reader = std::async(std::launch::async, [&mutex] { SharedLock shared{mutex}; });
        ASSERT_EQ(reader.wait_for(10s), std::future_status::ready);
    }
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
