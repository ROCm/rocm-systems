// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_word_wait.h
/// @brief Interruptible waits on process-local synchronization words.

#pragma once

#include <atomic>
#include <csignal>
#include <cstdint>
#include <ctime>
#include <memory>
#include <mutex>

namespace rocjitsu {

class PrivateKfdFd;

/// @brief Broadcast changes to interruptible DRM waiters. Each generation
/// shares a level-triggered eventfd until its last waiter leaves.
class HostWaitGeneration {
public:
  [[nodiscard]] uint32_t load() const { return generation_.load(std::memory_order_acquire); }
  void notify();
  // One ioctl can outlive several generations. Keep pending signals masked
  // between predicate checks and restore the caller's mask when it finishes.
  class Waiter {
  public:
    Waiter() = default;
    ~Waiter();
    Waiter(const Waiter &) = delete;
    Waiter &operator=(const Waiter &) = delete;

    [[nodiscard]] int wait_until(HostWaitGeneration &word, uint32_t expected,
                                 const timespec *deadline);

  private:
    sigset_t previous_;
    bool masked_ = false;
  };

private:
  std::atomic<uint32_t> generation_{0};
  std::atomic<bool> registered_{false};
  std::mutex mutex_;
  std::weak_ptr<PrivateKfdFd> event_;
};

/// @brief Park a backing-lock waiter while the word still has its expected value.
class HostWordWait {
public:
  /// @brief ConditionalWakeSpinlock policy with a bounded relative timeout.
  static void wait(const std::atomic<uint32_t> &word, uint32_t expected, long timeout_ns);
  static void wake(const std::atomic<uint32_t> &word);
};

} // namespace rocjitsu
