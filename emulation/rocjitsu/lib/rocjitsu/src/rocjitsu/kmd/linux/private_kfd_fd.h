// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <mutex>
#include <sys/syscall.h>
#include <type_traits>
#include <unistd.h>

namespace rocjitsu {

/// A driver-owned descriptor. A successful fixed dup disarms the actual
/// owner even before VM publication, during deferred close or in an embedded VM.
class PrivateKfdFd {
public:
  PrivateKfdFd() = default;
  PrivateKfdFd(const PrivateKfdFd &) = delete;
  PrivateKfdFd &operator=(const PrivateKfdFd &) = delete;
  PrivateKfdFd(PrivateKfdFd &&other) noexcept { take(other); }
  PrivateKfdFd &operator=(PrivateKfdFd &&other) noexcept {
    if (this != &other) {
      reset();
      take(other);
    }
    return *this;
  }
  ~PrivateKfdFd() { reset(); }

  int get() const { return fd_.load(std::memory_order_acquire); }

  /// create and replace invoke only native descriptor operations under mutex_.
  template <typename F> int ensure(F &&create) {
    std::lock_guard lock(mutex_);
    if (get() < 0) {
      const int fd = create();
      if (fd < 0) {
        return -1;
      }
      fd_.store(fd, std::memory_order_release);
      next_ = first_;
      first_ = this;
    }
    return get();
  }

  static bool owns(int fd) {
    std::lock_guard lock(mutex_);
    return *find(fd) != nullptr;
  }

  template <typename F> static int replace(int target, F &&invoke) {
    std::lock_guard lock(mutex_);
    const int result = invoke();
    if (result >= 0) {
      auto **link = find(target);
      if (auto *owner = *link) {
        *link = owner->next_;
        owner->fd_.store(-1, std::memory_order_release);
      }
    }
    return result;
  }

private:
  // Usually one or two live entries. The list and its lock need no heap or
  // static destructor, so late interposed closes and repeated dlclose are safe.
  static_assert(std::is_trivially_destructible_v<std::mutex>);
  static inline constinit std::mutex mutex_;
  static inline constinit PrivateKfdFd *first_ = nullptr;
  PrivateKfdFd *next_ = nullptr;
  std::atomic<int> fd_{-1};

  static PrivateKfdFd **find(int fd) {
    auto **link = &first_;
    while (*link && (*link)->get() != fd) {
      link = &(*link)->next_;
    }
    return link;
  }

  void take(PrivateKfdFd &other) {
    std::lock_guard lock(mutex_);
    if (const int fd = other.get(); fd >= 0) {
      *find(fd) = this;
      next_ = other.next_;
      fd_.store(fd, std::memory_order_release);
      other.fd_.store(-1, std::memory_order_release);
    }
  }

  void reset() {
    std::lock_guard lock(mutex_);
    if (const int fd = get(); fd >= 0) {
      *find(fd) = next_;
      fd_.store(-1, std::memory_order_release);
      // Never re-enter the interposer or take a libc cancellation point.
      ::syscall(SYS_close, fd);
    }
  }
};

} // namespace rocjitsu
