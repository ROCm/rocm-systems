// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_futex.h
/// @brief Timed host waits that bypass the syscall interposition boundary.

#pragma once

#include "rocjitsu/kmd/linux/libc_passthrough.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <ctime>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace rocjitsu {

namespace detail {

struct HostFutexSyscallProvider {
  static auto get() noexcept { return libc_passthrough().syscall; }
};

/// @brief Issue futex(2) through the resolved libc wrapper, or libc before it is resolved.
/// @details Wine may call pthread_exit from a signal handler during a wait. The
/// resolved pointer avoids libc's noexcept declaration of syscall, which would
/// terminate forced unwinding instead of releasing the waiter's state.
inline long host_futex(std::atomic<uint32_t> &word, int operation, uint32_t value,
                       const timespec *deadline, uint32_t mask) {
  static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) &&
                    std::atomic<uint32_t>::is_always_lock_free,
                "a futex word must be a plain lock-free 32-bit integer");
  long (*const resolved)(long, ...) = libc_passthrough().syscall;
  if (resolved != nullptr) {
    return resolved(SYS_futex, &word, operation, value, deadline, nullptr, mask);
  }
  return ::syscall(SYS_futex, &word, operation, value, deadline, nullptr, mask);
}

} // namespace detail

/// @brief Sleep while @p word still equals @p expected, until @p deadline or a signal.
/// @param deadline Absolute CLOCK_MONOTONIC time, or nullptr to wait without one.
/// @returns The futex(2) result: 0 after a wake, or -1 with errno set to
/// EAGAIN, ETIMEDOUT or EINTR. Callers re-check their condition either way.
inline long host_futex_wait_until(std::atomic<uint32_t> &word, uint32_t expected,
                                  const timespec *deadline) {
  return detail::host_futex(word, FUTEX_WAIT_BITSET_PRIVATE, expected, deadline,
                            FUTEX_BITSET_MATCH_ANY);
}

/// @brief Wake every thread sleeping on @p word.
inline void host_futex_wake_all(std::atomic<uint32_t> &word) {
  static_cast<void>(detail::host_futex(word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, 0));
}

/// @brief Parking policy for runtime-owned synchronization words.
/// @details The interposer resolves the native table before starting workers.
/// Standalone VM users may run before that initialization; timed sleeping keeps
/// them live without resolving symbols from a contended path or re-entering the
/// interposer. Callers retain the table's resolve-before-workers contract.
/// @tparam Syscalls Supplies the resolved host syscall function pointer.
template <typename Syscalls = detail::HostFutexSyscallProvider> struct HostFutexParking {
  static void wait(uint32_t *word, uint32_t expected, long timeout_ns) {
    auto native_syscall = Syscalls::get();
    if (!native_syscall) {
      std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns));
      return;
    }
    const timespec timeout{0, timeout_ns};
    static_cast<void>(
        native_syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, expected, &timeout, nullptr, 0));
  }

  static void wake(uint32_t *word) {
    if (auto native_syscall = Syscalls::get()) {
      static_cast<void>(
          native_syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0));
    }
  }
};

} // namespace rocjitsu
