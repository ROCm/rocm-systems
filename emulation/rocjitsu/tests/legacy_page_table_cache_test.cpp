// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/vm/amdgpu/legacy_address_space.h"
#include "rocjitsu/vm/amdgpu/legacy_page_table.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <pthread.h>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace rocjitsu::amdgpu {
namespace {

TEST(LegacyPageTableCacheStateTest, RegistrationRequiresMutationSerialization) {
  GpuMemory memory("page_cache_registration");
  LegacyAddressSpace space(memory);
  LegacyPageTable pages;
  util::DistributedSharedMutex page_mutex;
  auto state = std::make_shared<LegacyPageTableCacheState>();
  util::StringDiagnostic diagnostics;
  EXPECT_TRUE(
      space.register_process(7, &pages, &page_mutex, nullptr, {}, state, diagnostics.emitter())
          .failed());
  EXPECT_EQ(diagnostics.message(), "cached page-table policies require a shared request mutex");
  auto request_mutex = std::make_shared<util::DistributedSharedMutex>();
  EXPECT_TRUE(
      space.register_process(7, &pages, &page_mutex, nullptr, request_mutex, state).succeeded());
}

TEST(LegacyPageTableCacheStateTest, RequestGuardsRequireTheRegisteredMutex) {
  GpuMemory memory("request_guard");
  LegacyAddressSpace space(memory);
  LegacyPageTable pages;
  util::DistributedSharedMutex page_mutex;
  auto first = std::make_shared<util::DistributedSharedMutex>();
  auto second = std::make_shared<util::DistributedSharedMutex>();
  ASSERT_TRUE(space.register_process(7, &pages, &page_mutex, nullptr, first).succeeded());
  EXPECT_TRUE(space.borrow_page_table_request(7, *first).owns_lock());
  auto owned = space.acquire_page_table_request(7, first);
  ASSERT_TRUE(owned.owns_lock());
  owned.unlock();
  ASSERT_TRUE(space.register_process(7, &pages, &page_mutex, nullptr, second).succeeded());
  EXPECT_FALSE(space.borrow_page_table_request(7, *first).owns_lock());
  EXPECT_FALSE(space.acquire_page_table_request(7, first).owns_lock());
  EXPECT_TRUE(space.borrow_page_table_request(7, *second).owns_lock());
  first.reset();
  EXPECT_TRUE(space.reacquire_page_table_request(7, owned));
}

TEST(LegacyPageTableCacheStateTest, FailedRegistrationPreservesMappingAndCanBeRetried) {
  GpuMemory memory("page_cache_retry");
  LegacyAddressSpace space(memory);
  KfdProcess original(7);
  KfdProcess replacement(7);
  constexpr uint64_t kAddress = 0x40000000;
  std::array<uint8_t, kLegacyPageSize> first_page{};
  std::array<uint8_t, kLegacyPageSize> second_page{};
  first_page[0] = 0x37;
  second_page[0] = 0x58;
  original.map_pages(kAddress, first_page.data(), first_page.size(), Mtype::RW);
  replacement.map_pages(kAddress, second_page.data(), second_page.size(), Mtype::RW);
  ASSERT_TRUE(
      space.register_process(7, &original.page_table_, &original.page_table_mutex_).succeeded());
  EXPECT_TRUE(space
                  .register_process(7, &replacement.page_table_, &replacement.page_table_mutex_,
                                    nullptr, {}, replacement.page_table_cache_state())
                  .failed());
  EXPECT_EQ(space.read8(kAddress, 7), first_page[0]);
  ASSERT_TRUE(space
                  .register_process(7, &replacement.page_table_, &replacement.page_table_mutex_,
                                    nullptr, replacement.page_table_request_mutex(),
                                    replacement.page_table_cache_state())
                  .succeeded());
  EXPECT_EQ(space.read8(kAddress, 7), second_page[0]);
}

TEST(LegacyPageTableCacheStateTest, SlotRefillsReplacePolicyAndAllExtents) {
  GpuMemory memory("page_cache_refill");
  LegacyAddressSpace space(memory);
  KfdProcess process(7);
  // These pages collide in the worker's copied-PTE cache.
  constexpr uint64_t first = 0x40000000;
  constexpr uint64_t second = first + 65 * kLegacyPageSize;
  std::array<uint8_t, 4> bytes{12, 23, 34, 45};
  process.map_pages(first, bytes.data(), 2, Mtype::RW);
  process.map_pages(second, bytes.data() + 2, 1, Mtype::UC);
  process.map_pages(second + 8, bytes.data() + 3, 1, Mtype::UC);
  ASSERT_TRUE(space
                  .register_process(7, &process.page_table_, &process.page_table_mutex_,
                                    process.page_table_generation(),
                                    process.page_table_request_mutex(),
                                    process.page_table_cache_state())
                  .succeeded());
  for (int repeat = 0; repeat < 3; ++repeat) {
    auto policy = space.translation_policy(first, 7);
    EXPECT_EQ(policy.mtype, Mtype::RW);
    EXPECT_EQ(policy.contiguous_bytes, 2u);
    EXPECT_EQ(space.read8(first + 1, 7), 23);
    EXPECT_EQ(space.resolve_host_ptr(first + 8, 7), nullptr);
    policy = space.translation_policy(second, 7);
    EXPECT_EQ(policy.mtype, Mtype::UC);
    EXPECT_EQ(policy.contiguous_bytes, 1u);
    EXPECT_EQ(space.read8(second, 7), 34);
    EXPECT_EQ(space.read8(second + 8, 7), 45);
  }
}

TEST(LegacyPageTableCacheStateTest, AdapterDoesNotInstallFailedRegistration) {
  GpuMemory memory("page_cache_adapter");
  GpuVm gpu_vm;
  LegacyGpuVmAdapter adapter(gpu_vm, &memory);
  KfdProcess process(7);
  util::StringDiagnostic diagnostic;
  auto registration = [&] {
    LegacyAddressSpaceRegistration result{};
    result.page_table = &process.page_table_;
    result.page_table_mutex = &process.page_table_mutex_;
    result.page_table_cache_state = process.page_table_cache_state();
    return result;
  };
  unsigned diagnostic_count = 0;
  auto report = [&](std::string_view message) {
    ++diagnostic_count;
    EXPECT_EQ(adapter.address_space(7), nullptr);
    diagnostic(message);
  };
  EXPECT_FALSE(
      adapter.register_address_space(7, registration(), {}, util::DiagnosticEmitter(report)));
  EXPECT_EQ(diagnostic_count, 1u);
  EXPECT_EQ(diagnostic.message(), "cached page-table policies require a shared request mutex");
  EXPECT_EQ(gpu_vm.active_address_spaces(), 0u);
  EXPECT_EQ(adapter.address_space(7), nullptr);
  auto valid = registration();
  valid.request_mutex = process.page_table_request_mutex();
  const AddressSpaceHandle handle = adapter.register_address_space(7, std::move(valid));
  ASSERT_TRUE(handle);
  EXPECT_EQ(gpu_vm.active_address_spaces(), 1u);
  EXPECT_TRUE(adapter.unregister_address_space(handle));
}

TEST(LegacyPageTableCacheStateTest, InvalidatesOldCopiesAndAdmitsPublishedGeneration) {
  LegacyPageTableCacheState state;
  const uint64_t old_generation = state.generation();
  ASSERT_TRUE(state.try_acquire(old_generation));
  state.release();
  state.invalidate_and_wait();
  EXPECT_FALSE(state.try_acquire(old_generation));
  ASSERT_TRUE(state.try_acquire(state.generation()));
  state.release();
}

TEST(LegacyPageTableCacheStateTest, NoOpMutationRestoresLockFreeHits) {
  EXPECT_EXIT(([] {
                alarm(10);
                GpuMemory memory("page_cache_noop");
                LegacyAddressSpace space(memory);
                KfdProcess process(7);
                constexpr uint64_t kAddress = 0x40000000;
                std::array<uint8_t, kLegacyPageSize> page{};
                page[0] = 0x37;
                process.map_pages(kAddress, page.data(), page.size(), Mtype::RW);
                if (space
                        .register_process(7, &process.page_table_, &process.page_table_mutex_,
                                          process.page_table_generation(),
                                          process.page_table_request_mutex(),
                                          process.page_table_cache_state())
                        .failed()) {
                  _exit(4);
                }
                if (space.read8(kAddress, 7) != page[0]) {
                  _exit(1);
                }
                const uint64_t generation = *process.page_table_generation();
                process.set_page_mtype(kAddress, page.size(), Mtype::RW);
                if (*process.page_table_generation() != generation ||
                    space.read8(kAddress, 7) != page[0]) {
                  _exit(2);
                }

                // The lookup after the no-op must restore admission. Holding
                // the table lock on another thread distinguishes a copied-PTE
                // hit from a fallback that still takes the reader locks.
                std::atomic<bool> locked{false};
                std::atomic<bool> read_done{false};
                std::thread locker([&] {
                  std::unique_lock lock(process.page_table_mutex_);
                  locked.store(true);
                  while (!read_done.load()) {
                    std::this_thread::yield();
                  }
                });
                while (!locked.load()) {
                  std::this_thread::yield();
                }
                if (space.read8(kAddress, 7) != page[0]) {
                  _exit(3);
                }
                read_done.store(true);
                locker.join();
                alarm(0);
                _exit(0);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST(LegacyPageTableCacheStateTest, InvalidationDrainsEveryNestedReader) {
  EXPECT_EXIT(([] {
                alarm(10);
                constexpr size_t kReaders = 32;
                LegacyPageTableCacheState state;
                const uint64_t generation = state.generation();
                std::atomic<size_t> entered{0};
                std::atomic<size_t> partially_released{0};
                std::atomic<unsigned> phase{0};
                std::atomic<bool> writer_done{false};
                std::array<std::atomic<bool>, kReaders> release_last{};
                std::array<std::atomic<bool>, kReaders> left{};
                std::vector<std::thread> readers;
                for (size_t index = 0; index < kReaders; ++index) {
                  readers.emplace_back([&, index] {
                    if (!state.try_acquire(generation) || !state.try_acquire(generation)) {
                      _exit(1);
                    }
                    entered.fetch_add(1);
                    while (phase.load() == 0) {
                      std::this_thread::yield();
                    }
                    state.release();
                    partially_released.fetch_add(1);
                    while (!release_last[index].load()) {
                      std::this_thread::yield();
                    }
                    state.release();
                    left[index].store(true);
                  });
                }
                while (entered.load() != kReaders) {
                  std::this_thread::yield();
                }
                std::thread writer([&] {
                  state.invalidate_and_wait();
                  writer_done.store(true);
                });
                while (state.generation() == generation) {
                  std::this_thread::yield();
                }
                if (state.try_acquire(generation) || writer_done.load()) {
                  _exit(2);
                }
                phase.store(1);
                while (partially_released.load() != kReaders) {
                  std::this_thread::yield();
                }
                // Release readers individually: a writer must drain every admission,
                // including collisions and the second admission on each thread.
                for (size_t index = 0; index < kReaders; ++index) {
                  if (writer_done.load()) {
                    _exit(3);
                  }
                  release_last[index].store(true);
                  while (!left[index].load()) {
                    std::this_thread::yield();
                  }
                }
                for (auto &reader : readers) {
                  reader.join();
                }
                writer.join();
                if (!writer_done.load() || state.try_acquire(generation)) {
                  _exit(4);
                }
                alarm(0);
                _exit(0);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST(LegacyPageTableCacheStateTest, ConcurrentAdmissionsObserveOnlyPublishedCopies) {
  EXPECT_EXIT(([] {
                // TSan plus concurrent CTest jobs can exceed ten seconds without a deadlock.
                alarm(60);
                LegacyPageTableCacheState state;
                std::atomic<uint64_t> published{state.generation()};
                uint64_t payload = published.load();
                std::atomic<bool> stop{false};
                std::atomic<size_t> started{0};
                std::atomic<size_t> reads{0};
                std::vector<std::thread> readers;
                for (size_t index = 0; index < 16; ++index) {
                  readers.emplace_back([&] {
                    started.fetch_add(1);
                    while (!stop.load()) {
                      const uint64_t copy_generation = published.load();
                      if (!state.try_acquire(copy_generation)) {
                        continue;
                      }
                      if (payload != copy_generation) {
                        _exit(1);
                      }
                      reads.fetch_add(1, std::memory_order_relaxed);
                      state.release();
                    }
                  });
                }
                while (started.load() != readers.size() || reads.load() == 0) {
                  std::this_thread::yield();
                }
                for (size_t mutation = 0; mutation < 2000; ++mutation) {
                  state.invalidate_and_wait();
                  // Real PTE copies are published under the mutation-side locks only
                  // after the old admissions drain. This publication models that
                  // boundary, independently of the cache-state generation itself.
                  payload = state.generation();
                  published.store(payload);
                  std::this_thread::yield();
                }
                stop.store(true);
                for (auto &reader : readers) {
                  reader.join();
                }
                state.invalidate_and_wait();
                if (state.try_acquire(published.load())) {
                  _exit(2);
                }
                alarm(0);
                _exit(0);
              }()),
              ::testing::ExitedWithCode(0), "");
}

// glibc carves every thread's static TLS out of its stack, so rocJITsu's TLS
// decides whether the preloaded application can start a small-stack thread.
TEST(LegacyAddressSpaceTest, StaticTlsLeavesRoomForASmallThreadStack) {
  pthread_attr_t attr;
  ASSERT_EQ(pthread_attr_init(&attr), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attr, 64 * 1024), 0);
  pthread_t thread{};
  ASSERT_EQ(pthread_create(&thread, &attr, [](void *) -> void * { return nullptr; }, nullptr), 0);
  EXPECT_EQ(pthread_join(thread, nullptr), 0);
  EXPECT_EQ(pthread_attr_destroy(&attr), 0);
}

} // namespace
} // namespace rocjitsu::amdgpu
