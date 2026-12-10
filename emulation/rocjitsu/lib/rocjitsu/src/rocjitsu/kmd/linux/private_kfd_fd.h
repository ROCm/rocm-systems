// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/kmd/linux/libc_passthrough.h"

#include <atomic>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <pthread.h>
#include <type_traits>

namespace rocjitsu {

/// Native cancellation can bypass C++ destructors in a -fno-exceptions
/// build. Mask it while a descriptor transaction owns locks or references.
class DeferCancellation {
public:
  DeferCancellation() { pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &saved_); }
  DeferCancellation(const DeferCancellation &) = delete;
  DeferCancellation &operator=(const DeferCancellation &) = delete;
  ~DeferCancellation() { restore(); }

  void restore() const { pthread_setcancelstate(saved_, nullptr); }

  /// Restore the caller's cancellation state only for a wait with explicit
  /// cleanup. Mask it again before resuming the descriptor transaction.
  template <typename Wait, typename Cleanup> int allow(Wait wait, Cleanup cleanup) const {
    int result;
    pthread_cleanup_push(
        +[](void *arg) {
          pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, nullptr);
          (*static_cast<Cleanup *>(arg))();
        },
        &cleanup);
    restore();
    result = wait();
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, nullptr);
    pthread_cleanup_pop(0);
    return result;
  }

private:
  int saved_;
};

/// A driver-owned descriptor. A successful fixed dup disarms the actual
/// owner even before VM publication or during deferred close.
class PrivateKfdFd {
public:
  PrivateKfdFd() = default;
  /// Adopt a live file while the caller excludes replacement of this slot.
  explicit PrivateKfdFd(int fd) {
    std::lock_guard lock(mutex_);
    if (fd >= 0)
      attach(fd);
  }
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

  int release() {
    std::lock_guard lock(mutex_);
    return detach();
  }

  /// During an unlocked fixed dup, libc can close the target without going
  /// through the interposer. Never give a private owner that slot. If Linux
  /// allocates it anyway, leave that file for the dup to displace (or for
  /// finish to close on error) and retry the allocation.
  class Replacement {
  public:
    Replacement() = default;
    Replacement(const Replacement &) = delete;
    Replacement &operator=(const Replacement &) = delete;

    bool reserve(int source, int target) {
      std::lock_guard lock(mutex_);
      if (*find(target) || libc_passthrough().fcntl(target, F_GETFD) < 0)
        return false;
      source_ = source;
      target_ = target;
      next_ = pending_;
      pending_ = this;
      return true;
    }

    bool finish(bool success) {
      if (target_ < 0)
        return false;
      std::lock_guard lock(mutex_);
      auto **link = &pending_;
      while (*link != this)
        link = &(*link)->next_;
      *link = next_;
      if (allocated_ && !success)
        host_close_fd(target_);
      return true;
    }

    // List updates hold both the interposer lifecycle and registry locks.
    // Route readers hold the former, allocators the latter.
    static bool blocks(int target, int source) {
      for (auto *p = pending_; p; p = p->next_)
        if (target == p->source_ || target == p->target_ || source == p->target_)
          return true;
      return false;
    }

  private:
    friend class PrivateKfdFd;
    int source_ = -1;
    int target_ = -1;
    bool allocated_ = false;
    Replacement *next_ = nullptr;
  };

  template <typename F> static int allocate(F &&create) {
    std::lock_guard lock(mutex_);
    return allocate_locked(create);
  }

  // Ordinary closes and fixed dups can take this lock even before GPU use.
  static void reset_lock_after_fork() {
    new (&mutex_) std::mutex();
    pending_ = nullptr;
  }

  /// create and replace invoke only native descriptor operations under mutex_.
  template <typename F> int ensure(F &&create) {
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (get() < 0) {
      const int fd = allocate_locked(create);
      if (fd < 0) {
        return -1;
      }
      attach(fd);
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
  static inline constinit Replacement *pending_ = nullptr;
  PrivateKfdFd *next_ = nullptr;
  std::atomic<int> fd_{-1};

  template <typename F> static int allocate_locked(F &create) {
    for (;;) {
      const int fd = create();
      auto *p = pending_;
      while (p && p->target_ != fd)
        p = p->next_;
      if (!p)
        return fd;
      p->allocated_ = true;
    }
  }

  void attach(int fd) {
    fd_.store(fd, std::memory_order_release);
    next_ = first_;
    first_ = this;
  }

  int detach() {
    const int fd = get();
    if (fd >= 0) {
      *find(fd) = next_;
      fd_.store(-1, std::memory_order_release);
    }
    return fd;
  }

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
    DeferCancellation guard;
    std::lock_guard lock(mutex_);
    if (const int fd = detach(); fd >= 0) {
      host_close_fd(fd);
    }
  }
};

} // namespace rocjitsu
