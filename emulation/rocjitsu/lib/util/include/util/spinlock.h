// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file spinlock.h
/// @brief TTAS (test-and-test-and-set) spinlock for low-contention critical sections.

#ifndef UTIL_SPINLOCK_H_
#define UTIL_SPINLOCK_H_

#include <atomic>
#include <cstdint>

// TSAN annotations: let ThreadSanitizer track this spinlock as a mutex.
#if defined(__SANITIZE_THREAD__)
#define SPINLOCK_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SPINLOCK_TSAN 1
#endif
#endif

#ifdef SPINLOCK_TSAN
#include <sanitizer/tsan_interface.h>
#endif

namespace util {

/// @brief TTAS spinlock suitable for sub-microsecond critical sections.
///
/// @details Uses a test-and-test-and-set strategy: spins on a relaxed load
/// (cache-local) until the lock appears free, then attempts an exchange
/// (cache-line transfer). C++20 atomic::wait() briefly spins and then parks
/// where supported (for example, on a Linux futex), so a descheduled owner does
/// not force waiters to spin indefinitely.
///
/// Release is a sequentially consistent store, and a waiter rechecks the
/// lock with a sequentially consistent load. Both are required by the parking
/// wait, not by mutual exclusion. libstdc++ 13 notify_one() enters the kernel
/// only when a load of its waiter count, shared by many addresses, is nonzero,
/// and a waiter raises that count before its last recheck of the lock word.
/// After a release store the count can be read before the store is visible
/// (store-load reordering, which x86 also performs), so a waiter that
/// registers in between sees the lock still held, parks on it, and is never
/// woken: the lock stays free with a thread asleep on it. Ordering both sides
/// sequentially consistently means either the releaser sees the waiter or the
/// waiter sees the lock free. This is the libstdc++ lost wakeup of GCC
/// PR127757; L2MaintenanceMutex works around it the same way.
///
/// Use for hot paths where the critical section is very short (e.g.,
/// cross-partition queue push/drain). For longer critical sections or
/// blocking waits, prefer std::mutex.
class Spinlock {
public:
  void lock() noexcept {
#ifdef SPINLOCK_TSAN
    __tsan_mutex_pre_lock(this, 0);
#endif
    while (true) {
      // Outer TTAS spin: cache-local relaxed read avoids coherence traffic.
      // The wait rechecks with seq_cst so its read of the lock is ordered
      // after it registers as a waiter (see the class description).
      while (locked_.load(std::memory_order_relaxed)) {
        locked_.wait(1, std::memory_order_seq_cst);
      }
      // Attempt to acquire via exchange (cache-line transfer).
      if (!locked_.exchange(1, std::memory_order_acquire)) {
#ifdef SPINLOCK_TSAN
        __tsan_mutex_post_lock(this, 0, 0);
#endif
        return;
      }
    }
  }

  void unlock() noexcept {
#ifdef SPINLOCK_TSAN
    __tsan_mutex_pre_unlock(this, 0);
#endif
    // A seq_cst store, not a release store: notify_one() must not read the
    // waiter count before the free lock is visible (see the class
    // description).
    locked_.store(0, std::memory_order_seq_cst);
    locked_.notify_one();
#ifdef SPINLOCK_TSAN
    __tsan_mutex_post_unlock(this, 0);
#endif
  }

  bool try_lock() noexcept {
#ifdef SPINLOCK_TSAN
    __tsan_mutex_pre_lock(this, __tsan_mutex_try_lock);
#endif
    bool acquired = !locked_.exchange(1, std::memory_order_acquire);
#ifdef SPINLOCK_TSAN
    if (acquired) {
      __tsan_mutex_post_lock(this, __tsan_mutex_try_lock, 0);
    } else {
      __tsan_mutex_post_lock(this, __tsan_mutex_try_lock | __tsan_mutex_try_lock_failed, 0);
    }
#endif
    return acquired;
  }

private:
  // A native wait word lets Linux wait directly on this lock. A byte-sized
  // flag needs the library's shared proxy counter even for an uncontended
  // notification, adding a contended write between otherwise unrelated locks.
  std::atomic<uint32_t> locked_{0};
};

} // namespace util

#endif // UTIL_SPINLOCK_H_
