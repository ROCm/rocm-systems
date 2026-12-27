// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file distributed_shared_mutex.h
/// @brief Shared ownership without one counter contended by every reader.

#include "util/reader_shard.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>

#if defined(__SANITIZE_THREAD__)
#define ROCJITSU_DISTRIBUTED_MUTEX_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define ROCJITSU_DISTRIBUTED_MUTEX_TSAN 1
#endif
#endif
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
#include <sanitizer/tsan_interface.h>
#endif

namespace util {

/// @brief Shared ownership distributed across independent reader counters.
///
/// @details Each shard holds one reference while open. A writer drops this
/// reference and waits for the shard to reach zero before visiting the next.
/// Readers can always join a nonzero shard, including nested VM accesses on
/// the same thread and readers whose hashes collide. Zero remains exclusive
/// until the writer restores the reference. A shard supports UINT32_MAX - 1
/// shared acquisitions at a time. Ownership must be released by the acquiring
/// thread. The mutex must outlive all calls, including notification in unlock_shared().
class DistributedSharedMutex {
public:
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
  DistributedSharedMutex() { __tsan_mutex_create(this, __tsan_mutex_read_reentrant); }
  ~DistributedSharedMutex() { __tsan_mutex_destroy(this, 0); }
#endif

  void lock_shared() {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_pre_lock(this, __tsan_mutex_read_lock);
#endif
    auto &count = reader_count();
    if (!try_join(count)) [[unlikely]] {
      // After the writer has released this mutex every shard is open.
      std::lock_guard lock(writers_);
      count.fetch_add(1, std::memory_order_acquire);
    }
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_lock(this, __tsan_mutex_read_lock, 0);
#endif
  }

  bool try_lock_shared() {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    constexpr unsigned flags = __tsan_mutex_read_lock | __tsan_mutex_try_lock;
    __tsan_mutex_pre_lock(this, flags);
#endif
    const bool acquired = try_join(reader_count());
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_lock(this, flags | (acquired ? 0 : __tsan_mutex_try_lock_failed), 0);
#endif
    return acquired;
  }

  void unlock_shared() {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_pre_unlock(this, __tsan_mutex_read_lock);
#endif
    // Publish each reader's work to the writer through the release sequence
    // on the shard. Also order its last decrement before notify_one's waiter
    // check on libstdc++ versions affected by GCC PR127757.
    auto &count = reader_count();
    if (count.fetch_sub(1, std::memory_order_seq_cst) == 1) [[unlikely]] {
      count.notify_one();
    }
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_unlock(this, __tsan_mutex_read_lock);
#endif
  }

  void lock() {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_pre_lock(this, 0);
#endif
    writers_.lock();
    drain_readers();
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_lock(this, 0, 0);
#endif
  }

  /// Let a caller bound its wait for another writer. Once admitted,
  /// exclude new readers and drain existing ones exactly as lock() does.
  bool lock_writer_for(std::chrono::milliseconds timeout) {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_pre_lock(this, __tsan_mutex_try_lock);
#endif
    const bool acquired = writers_.try_lock() || writers_.try_lock_for(timeout);
    if (acquired) {
      drain_readers();
    }
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_lock(
        this, __tsan_mutex_try_lock | (acquired ? 0 : __tsan_mutex_try_lock_failed), 0);
#endif
    return acquired;
  }

  bool try_lock() {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_pre_lock(this, __tsan_mutex_try_lock);
#endif
    bool acquired = writers_.try_lock();
    if (acquired) {
      for (size_t i = 0; i < shards_.size(); ++i) {
        uint32_t idle = 1;
        if (!shards_[i].count.compare_exchange_strong(idle, 0, std::memory_order_acquire)) {
          unlock_prefix(i);
          acquired = false;
          break;
        }
      }
    }
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_lock(
        this, __tsan_mutex_try_lock | (acquired ? 0 : __tsan_mutex_try_lock_failed), 0);
#endif
    return acquired;
  }

  void unlock() {
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_pre_unlock(this, 0);
#endif
    unlock_prefix(shards_.size());
#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
    __tsan_mutex_post_unlock(this, 0);
#endif
  }

private:
  friend class DistributedSharedMutexTestAccess;
  static constexpr size_t kShards = 128;
  struct alignas(64) Shard {
    std::atomic<uint32_t> count{1};
  };
  std::array<Shard, kShards> shards_;
  std::timed_mutex writers_;

  std::atomic<uint32_t> &reader_count() { return shards_[util::reader_shard<kShards>()].count; }

  static bool try_join(std::atomic<uint32_t> &count) {
    uint32_t current = 1;
    while (current != 0) {
      if (count.compare_exchange_weak(current, current + 1, std::memory_order_acquire,
                                      std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  void drain_readers() {
    for (auto &shard : shards_) {
      if (shard.count.fetch_sub(1, std::memory_order_acquire) != 1) {
        while (uint32_t readers = shard.count.load(std::memory_order_acquire)) {
          shard.count.wait(readers, std::memory_order_relaxed);
        }
      }
    }
  }

  void unlock_prefix(size_t count) {
    while (count != 0) {
      shards_[--count].count.store(1, std::memory_order_release);
    }
    writers_.unlock();
  }
};

} // namespace util

#ifdef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
#undef ROCJITSU_DISTRIBUTED_MUTEX_TSAN
#endif
