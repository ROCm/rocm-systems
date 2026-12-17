// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "util/spinlock.h"

#include <gtest/gtest.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;

constexpr unsigned kThreads = 8;

/// @brief Places worker @p index of @c kThreads at an even stride through the
/// allowed CPU set, so that on a large host workers land on different L3
/// complexes, between which a release store takes longest to become visible.
/// @details Placement only raises the chance of exposing a lost wakeup. A host
/// that rejects it runs the worker wherever the scheduler puts it.
void spread_worker(unsigned index) {
#if defined(__linux__)
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
    return;
  }
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &allowed)) {
      cpus.push_back(cpu);
    }
  }
  if (cpus.size() < 2) {
    return;
  }
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(cpus[index * cpus.size() / kThreads], &one);
  pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
#else
  (void)index;
#endif
}

/// @brief The contended lock and the barrier words, in one cache line.
/// @details Workers spinning on @c rounds and adding to @c arrived keep pulling
/// the line away from a releasing thread, which holds its free-lock store
/// pending longer and widens the window a lost wakeup needs.
struct alignas(64) SharedLine {
  util::Spinlock lock;
  std::atomic<unsigned> arrived{0};
  std::atomic<uint64_t> rounds{0};
};

// Regression: a release store of the free lock followed by notify_one() can
// lose a wakeup. libstdc++ 13 skips the futex wake when its waiter count reads
// zero, and that load can be reordered before the store becomes visible, so a
// thread that has just registered as a waiter parks on a free lock and is
// never woken. In the simulator this hangs a partition worker draining a
// cross-partition queue while every other worker waits at the epoch barrier.
//
// Workers here take the lock in short bursts and then meet at a spinning
// barrier, so a lost wakeup leaves no later unlock() to rescue the parked
// worker. Once the run ends, every worker that is not parked on the free lock
// leaves within the grace period. The test then wakes any worker still parked
// by taking and releasing the lock itself. CTest registers this case with its
// own timeout, which bounds the run if that recovery fails too.
TEST(SpinlockWakeupTest, ReleaseWakesAWaiterThatJustParked) {
  constexpr auto kRunTime = 2s;
  constexpr auto kGracePeriod = 5s;
  SharedLine shared;
  util::Spinlock &lock = shared.lock;
  std::atomic<unsigned> &arrived = shared.arrived;
  std::atomic<uint64_t> &rounds = shared.rounds;
  std::atomic<bool> stop{false};
  std::atomic<unsigned> exited{0};
  std::vector<std::thread> workers;
  for (unsigned index = 0; index < kThreads; ++index) {
    workers.emplace_back([&, index] {
      spread_worker(index);
      uint64_t rng = index + 1;
      volatile uint64_t sink = 0;
      for (uint64_t round = 0; !stop.load(std::memory_order_relaxed); ++round) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        unsigned bursts = 1 + static_cast<unsigned>(rng & 3);
        unsigned work = static_cast<unsigned>((rng >> 8) & 255);
        for (unsigned burst = 0; burst < bursts; ++burst) {
          std::lock_guard<util::Spinlock> guard(lock);
          for (unsigned step = 0; step < work; ++step) {
            sink = sink + step;
          }
        }
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == kThreads) {
          arrived.store(0, std::memory_order_relaxed);
          rounds.store(round + 1, std::memory_order_release);
        } else {
          while (rounds.load(std::memory_order_acquire) <= round &&
                 !stop.load(std::memory_order_relaxed)) {
            std::this_thread::yield();
          }
        }
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  std::this_thread::sleep_for(kRunTime);
  stop.store(true, std::memory_order_relaxed);
  auto deadline = std::chrono::steady_clock::now() + kGracePeriod;
  while (exited.load(std::memory_order_acquire) != kThreads &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(10ms);
  }
  bool stalled = exited.load(std::memory_order_acquire) != kThreads;
  // A release from this thread notifies a parked worker. try_lock() keeps this
  // thread from parking on the lock under test itself.
  while (exited.load(std::memory_order_acquire) != kThreads) {
    if (lock.try_lock()) {
      lock.unlock();
    }
    std::this_thread::sleep_for(1ms);
  }
  for (auto &worker : workers) {
    worker.join();
  }
  EXPECT_FALSE(stalled) << "a worker parked on a free Spinlock and was not woken";
  EXPECT_GT(rounds.load(std::memory_order_acquire), 0u);
}

} // namespace
