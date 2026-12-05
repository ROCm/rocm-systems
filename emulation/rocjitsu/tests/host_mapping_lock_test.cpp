// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <future>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

TEST(HostMappingLockTest, ChildResetsLockHeldByVanishedThread) {
  std::barrier held(2);
  std::barrier release(2);
  std::jthread owner([&] {
    auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
    held.arrive_and_wait();
    release.arrive_and_wait();
  });
  held.arrive_and_wait();
  const pid_t child = fork();
  if (child == 0) {
    alarm(5);
    rocjitsu::reset_host_mapping_lock_after_fork();
    { auto lock = rocjitsu::host_mapping_lock().lock_exclusive(); }
    _exit(0);
  }
  // Releasing the parent's lock cannot release the child's inherited copy.
  release.arrive_and_wait();
  owner.join();
  ASSERT_GE(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child status: " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
  // The child's reset must also leave the parent's lock usable.
  auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
}

TEST(HostMappingLockTest, QuantumKeepsHostMappingLeasesOperationScoped) {
  using namespace std::chrono_literals;

  // Isolate the test so an implementation bug that deadlocks a nested access
  // becomes a bounded failure rather than hanging the whole suite.
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    rocjitsu::reset_host_mapping_lock_after_fork();

    const rocjitsu::amdgpu::GpuVmAccessBatchGuard outer_batch;
    const rocjitsu::amdgpu::GpuVmAccessBatchGuard inner_batch;
    std::atomic<bool> writer_acquired{false};
    std::thread writer;
    {
      auto access = rocjitsu::host_mapping_lock().lock_shared();
      writer = std::thread([&] {
        auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
        writer_acquired.store(true, std::memory_order_release);
      });

      const auto deadline = std::chrono::steady_clock::now() + 5s;
      while (rocjitsu::host_mapping_lock().blocked_writers() == 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
          _exit(1);
        }
        std::this_thread::yield();
      }

      if (writer_acquired.load(std::memory_order_acquire)) {
        _exit(2);
      }
    }
    writer.join();
    if (!writer_acquired.load(std::memory_order_acquire)) {
      _exit(3);
    }

    auto exclusive = rocjitsu::host_mapping_lock().lock_exclusive();
    auto ordinary_access = std::async(std::launch::async, [] {
      auto access = rocjitsu::host_mapping_lock().lock_shared();
      return true;
    });
    if (ordinary_access.wait_for(100ms) != std::future_status::timeout) {
      _exit(4);
    }
    exclusive.unlock();
    if (ordinary_access.wait_for(2s) != std::future_status::ready || !ordinary_access.get()) {
      _exit(5);
    }
    _exit(0);
  }

  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child status: " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(HostMappingLockTest, DataLeaseRequiresAnIdleMappingAndPreservesBackingKeys) {
  rocjitsu::HostMappingLock mapping;
  const uint64_t generation = mapping.generation();
  {
    auto reader = mapping.lock_shared();
    std::jthread competitor([&] {
      EXPECT_FALSE(mapping.try_lock_data_exclusive().owns_lock());
      EXPECT_TRUE(mapping.lock_shared().owns_lock());
    });
  }
  {
    auto lease = mapping.try_lock_data_exclusive();
    ASSERT_TRUE(lease.owns_lock());
    std::jthread competitor([&] { EXPECT_FALSE(mapping.try_lock_data_exclusive().owns_lock()); });
  }
  EXPECT_EQ(mapping.generation(), generation);
  auto update = mapping.lock_exclusive();
  EXPECT_EQ(mapping.generation(), generation + 1);
}
