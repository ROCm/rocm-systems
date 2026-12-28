// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_test_util.h"

#include "legacy_gpu_memory_fixture.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_cache.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/l1_scalar_cache.h"
#include "rocjitsu/vm/amdgpu/l1_vector_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_side_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>

namespace rocjitsu::kfd_test {

TEST_F(KfdIoctlTest, KfdGpuMapGrantsGatePinnedVmAccess) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr uint32_t kPeerGpuId = kGpuId + 1;
  auto first_soc = load_standalone_soc(CONFIG_PATH);
  auto second_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(first_soc, nullptr);
  ASSERT_NE(second_soc, nullptr);
  rocjitsu::SimulatedKfd multi_gpu_driver({first_soc.get(), second_soc.get()},
                                          {kGpuId, kPeerGpuId});
  ASSERT_GE(multi_gpu_driver.open(), 0);

  alignas(4096) std::array<std::byte, 4096> host{};
  host[0] = std::byte{0x5a};
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(host.data());
  allocation.mmap_offset = allocation.va_addr;
  allocation.size = host.size();
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  const uint32_t pid = multi_gpu_driver.local_process_id();
  const auto first_handle = first_soc->gpu_vm().find_vmid(pid);
  const auto second_handle = second_soc->gpu_vm().find_vmid(pid);
  ASSERT_TRUE(first_handle);
  ASSERT_TRUE(second_handle);
  {
    const auto first = first_soc->gpu_vm().snapshot_pinned(*first_handle);
    const auto second = second_soc->gpu_vm().snapshot_pinned(*second_handle);
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    std::byte value{};
    const auto read = [&](const rocjitsu::amdgpu::GpuVmAccess &access) {
      return access.read(allocation.va_addr, std::span(&value, 1));
    };
    EXPECT_EQ(read(*first), VmAccessOutcome::Faulted);
    EXPECT_EQ(read(*second), VmAccessOutcome::Faulted);

    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    EXPECT_EQ(read(*first), VmAccessOutcome::Complete);
    const auto first_grant = first->local_admission(allocation.va_addr, 1);
    ASSERT_TRUE(first_grant);
    const auto view = first->local_grant_view(allocation.va_addr, 1);
    EXPECT_TRUE(view.covers(allocation.va_addr, host.size()));
    EXPECT_TRUE(view.covers(allocation.va_addr + host.size() - 1, 1));
    EXPECT_FALSE(view.covers(allocation.va_addr - 1, 1));
    EXPECT_FALSE(view.covers(allocation.va_addr + host.size(), 1));
    EXPECT_FALSE(view.covers(UINT64_MAX, 1));
    EXPECT_FALSE(view.covers(allocation.va_addr, SIZE_MAX));
    EXPECT_FALSE(view.covers(allocation.va_addr, 0));
    EXPECT_FALSE(view.covers(allocation.va_addr + host.size() - 1, 2));
    EXPECT_FALSE(first->local_admission(allocation.va_addr + host.size() - 1, 2));
    EXPECT_EQ(value, std::byte{0x5a});
    EXPECT_EQ(read(*second), VmAccessOutcome::Faulted);

    gpu_id = kPeerGpuId;
    map.n_success = 0;
    ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    EXPECT_EQ(read(*second), VmAccessOutcome::Complete);

    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = allocation.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    gpu_id = kGpuId;
    ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
    EXPECT_FALSE(view.covers(allocation.va_addr, 1));
    EXPECT_FALSE(first->local_admission(allocation.va_addr, 1));
    EXPECT_TRUE(second->local_admission(allocation.va_addr, 1));
    EXPECT_EQ(read(*first), VmAccessOutcome::Faulted);
    EXPECT_EQ(read(*second), VmAccessOutcome::Complete);
    gpu_id = kPeerGpuId;
    unmap.n_success = 0;
    ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
    EXPECT_EQ(read(*second), VmAccessOutcome::Faulted);
  }

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(multi_gpu_driver.close(), 0);
}

TEST_F(KfdIoctlTest, AdjacentGrantedBosPermitCoalescedVectorReadAndWrite) {
  using namespace rocjitsu::amdgpu;
  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  L1VectorCache &vector = cp->compute_units().front()->l1_vector();

  alignas(4096) std::array<uint8_t, 8192> host{};
  std::fill_n(host.data() + 4092, 4, 0x11);
  std::fill_n(host.data() + 4096, 4, 0x22);
  const uint64_t base = reinterpret_cast<uint64_t>(host.data());
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  uint32_t gpu_id = kGpuId;
  for (size_t index = 0; index < allocations.size(); ++index) {
    auto &allocation = allocations[index];
    allocation.va_addr = base + index * 4096;
    allocation.mmap_offset = allocation.va_addr;
    allocation.size = 4096;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const uint64_t lane_addresses[2] = {base + 4092, base + 4096};
  std::array<uint8_t, 8> read_bytes{};
  const uint32_t pid = driver_->local_process_id();
  EXPECT_EQ(vector.load(lane_addresses, 0b11, 4, 1, read_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(read_bytes, (std::array<uint8_t, 8>{0x11, 0x11, 0x11, 0x11, 0x22, 0x22, 0x22, 0x22}));

  const std::array<uint8_t, 8> write_bytes{1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_EQ(vector.store(lane_addresses, 0b11, 4, 1, write_bytes.data(), Mtype::RW,
                         /*non_temporal=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(write_bytes, std::span(host).subspan(4092, 8)));

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocations[1].handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  read_bytes.fill(0xee);
  EXPECT_EQ(vector.load(lane_addresses, 0b11, 4, 1, read_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Faulted);
  EXPECT_TRUE(std::ranges::all_of(read_bytes, [](uint8_t byte) { return byte == 0xee; }));

  // The second page was resident before unmapping. A store to that lane must
  // fault without changing its backing, while the first page remains writable.
  const std::array<uint8_t, 8> replacement{8, 7, 6, 5, 4, 3, 2, 1};
  {
    GpuVmAccessBatchGuard quantum;
    EXPECT_EQ(vector.store(lane_addresses, 0b10, 4, 1, replacement.data(), Mtype::RW,
                           /*non_temporal=*/false, 2, pid),
              VmAccessOutcome::Faulted);
    EXPECT_EQ(vector.store(lane_addresses, 0b01, 4, 1, replacement.data(), Mtype::RW,
                           /*non_temporal=*/false, 2, pid),
              VmAccessOutcome::Complete);
  }
  EXPECT_TRUE(
      std::ranges::equal(std::span(replacement).first(4), std::span(host).subspan(4092, 4)));
  EXPECT_TRUE(std::ranges::equal(std::span(write_bytes).last(4), std::span(host).subspan(4096, 4)));

  for (const auto &allocation : allocations) {
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, AdjacentUnalignedImportsShareCacheLineSafely) {
  using namespace rocjitsu::amdgpu;
  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  L1VectorCache &vector = cp->compute_units().front()->l1_vector();

  alignas(4096) std::array<uint8_t, 4096> host{};
  const uint64_t line = reinterpret_cast<uint64_t>(host.data()) + 128;
  std::fill_n(host.data() + 188, 4, 0x31);
  std::fill_n(host.data() + 192, 4, 0x42);
  std::array<int, 2> fds{-1, -1};
  std::array<kfd_ioctl_import_dmabuf_args, 2> imports{};
  uint32_t gpu_id = kGpuId;
  for (size_t index = 0; index < imports.size(); ++index) {
    fds[index] = static_cast<int>(syscall(SYS_memfd_create, "kfd_split_line", MFD_CLOEXEC));
    ASSERT_GE(fds[index], 0);
    ASSERT_EQ(ftruncate(fds[index], 64), 0);
    auto &import = imports[index];
    import.dmabuf_fd = fds[index];
    import.gpu_id = kGpuId;
    import.va_addr = line + index * 64;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &import), 0);
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = import.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto grant = process->gpu_access_grant(kGpuId, line + 60, 8);
  ASSERT_TRUE(grant.allowed);
  EXPECT_FALSE(grant.cacheable);
  const uint64_t lane_addresses[2] = {line + 60, line + 64};
  std::array<uint8_t, 8> read_bytes{};
  const uint32_t pid = driver_->local_process_id();
  EXPECT_EQ(vector.load(lane_addresses, 0b11, 4, 1, read_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(read_bytes, (std::array<uint8_t, 8>{0x31, 0x31, 0x31, 0x31, 0x42, 0x42, 0x42, 0x42}));

  const std::array<uint8_t, 8> write_bytes{1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_EQ(vector.store(lane_addresses, 0b11, 4, 1, write_bytes.data(), Mtype::RW,
                         /*non_temporal=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(write_bytes, std::span(host).subspan(188, 8)));

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = imports[1].handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  read_bytes.fill(0xee);
  EXPECT_EQ(vector.load(lane_addresses, 0b01, 4, 1, read_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(std::span(write_bytes).first(4), std::span(read_bytes).first(4)));
  read_bytes.fill(0xee);
  EXPECT_EQ(vector.load(lane_addresses, 0b11, 4, 1, read_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Faulted);
  EXPECT_TRUE(std::ranges::all_of(read_bytes, [](uint8_t byte) { return byte == 0xee; }));

  for (size_t index = 0; index < imports.size(); ++index) {
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = imports[index].handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    EXPECT_EQ(close(fds[index]), 0);
  }
}

TEST_F(KfdIoctlTest, SplitGrantLinePreservesDirtyBytesAndBypassesCache) {
  using namespace rocjitsu::amdgpu;
  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  auto *l2 = cu->l2();
  ASSERT_NE(l2, nullptr);
  L1VectorCache &vector = cu->l1_vector();

  alignas(4096) std::array<uint8_t, 4096> host{};
  const uint64_t base = reinterpret_cast<uint64_t>(host.data());
  const uint64_t line = base + 128;
  std::fill_n(host.data() + 192, 4, 0x22);
  const uint32_t pid = driver_->local_process_id();
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);
  process->map_pages(base, host.data(), host.size());

  uint64_t first_handle = 0;
  uint64_t second_handle = 0;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation first{};
    first.gpu_va = line;
    first.size = 128;
    first.handle = process->next_handle_++;
    first.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
    first_handle = first.handle;
    process->allocations_[first_handle] = first;
    process->publish_gpu_grants_locked();
  }

  std::array<uint8_t, 128> dirty_line{};
  std::fill_n(dirty_line.data() + 60, 4, 0x7a);
  ASSERT_EQ(l2->writeback_line(line, dirty_line.data(), 60, 4, Mtype::RW, pid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(host[188], 0u);

  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_[first_handle].size = 64;
    rocjitsu::KfdProcess::GpuAllocation second{};
    second.gpu_va = line + 64;
    second.size = 64;
    second.handle = process->next_handle_++;
    second.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
    second_handle = second.handle;
    process->allocations_[second_handle] = second;
    process->publish_gpu_grants_locked();
  }
  const auto split_grant = process->gpu_access_grant(kGpuId, line + 60, 8);
  ASSERT_TRUE(split_grant.allowed);
  EXPECT_FALSE(split_grant.cacheable);

  const uint64_t lane_addresses[2] = {line + 60, line + 64};
  std::array<uint8_t, 8> read_bytes{};
  EXPECT_EQ(vector.load(lane_addresses, 0b11, 4, 1, read_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(read_bytes, (std::array<uint8_t, 8>{0x7a, 0x7a, 0x7a, 0x7a, 0x22, 0x22, 0x22, 0x22}));
  EXPECT_TRUE(std::ranges::all_of(std::span(host).subspan(188, 4),
                                  [](uint8_t byte) { return byte == 0x7a; }));

  const std::array<uint8_t, 8> write_bytes{1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_EQ(vector.store(lane_addresses, 0b11, 4, 1, write_bytes.data(), Mtype::RW,
                         /*non_temporal=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(write_bytes, std::span(host).subspan(188, 8)));

  // Recreate a dirty line under the first grant, then split the line again
  // and revoke only the second grant. The surviving grant's dirty bytes must
  // reach backing when its now-uncacheable line is read.
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_[first_handle].size = 128;
    process->allocations_.erase(second_handle);
    process->publish_gpu_grants_locked();
  }
  std::fill_n(dirty_line.data() + 60, 4, 0x6b);
  std::fill_n(dirty_line.data() + 64, 4, 0x9c);
  ASSERT_EQ(l2->writeback_line(line, dirty_line.data(), 60, 8, Mtype::RW, pid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(host[188], 1u);
  EXPECT_EQ(host[192], 5u);
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_[first_handle].size = 64;
    rocjitsu::KfdProcess::GpuAllocation second{};
    second.gpu_va = line + 64;
    second.size = 64;
    second.handle = second_handle;
    second.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
    process->allocations_[second_handle] = second;
    process->publish_gpu_grants_locked();
    process->allocations_[second_handle].admission_generations.clear();
    process->publish_gpu_grants_locked();
  }
  std::array<uint8_t, 8> remaining_bytes{};
  EXPECT_EQ(vector.load(lane_addresses, 0b01, 4, 1, remaining_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::all_of(std::span(remaining_bytes).first(4),
                                  [](uint8_t byte) { return byte == 0x6b; }));
  EXPECT_TRUE(std::ranges::all_of(std::span(host).subspan(188, 4),
                                  [](uint8_t byte) { return byte == 0x6b; }));
  EXPECT_TRUE(
      std::ranges::equal(std::span(write_bytes).subspan(4, 4), std::span(host).subspan(192, 4)));
  remaining_bytes.fill(0xee);
  EXPECT_EQ(vector.load(lane_addresses, 0b11, 4, 1, remaining_bytes.data(), Mtype::RW,
                        /*non_temporal=*/false, /*request_l1_bypass=*/false, 2, pid),
            VmAccessOutcome::Faulted);
  EXPECT_TRUE(std::ranges::all_of(remaining_bytes, [](uint8_t byte) { return byte == 0xee; }));

  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.erase(first_handle);
    process->allocations_.erase(second_handle);
    process->publish_gpu_grants_locked();
  }
  process->unmap_pages(base, host.size());
}

TEST_F(KfdIoctlTest, SplitResidentVramAliasesRefuseDirtyLineWitness) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kHalfLine = L2Cache::LINE_SIZE / 2;
  constexpr uint32_t kDirtyByte = 17;

  alignas(4096) std::array<std::byte, 4096> host{};
  const uint64_t line = reinterpret_cast<uint64_t>(host.data()) + L2Cache::LINE_SIZE;
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);

  std::array<std::shared_ptr<const rocjitsu::KfdProcess::GpuBacking>, 2> backings;
  for (auto &backing : backings) {
    const int fd = static_cast<int>(
        syscall(SYS_memfd_create, "kfd_split_witness", MFD_CLOEXEC | MFD_ALLOW_SEALING));
    ASSERT_GE(fd, 0);
    ASSERT_EQ(ftruncate(fd, kHalfLine), 0);
    ASSERT_EQ(fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK), 0);
    backing = rocjitsu::KfdProcess::GpuBacking::create_memfd_alias(fd, kHalfLine, kGpuId);
    ASSERT_EQ(rocjitsu::libc_passthrough().close(fd), 0);
    ASSERT_TRUE(backing);
  }
  backings[0]->data()[kDirtyByte] = std::byte{0x31};
  backings[1]->data()[0] = std::byte{0x42};
  std::array<std::array<std::byte, kHalfLine>, 2> original_bytes{};
  for (size_t index = 0; index < backings.size(); ++index) {
    std::ranges::copy(std::span(backings[index]->data(), kHalfLine), original_bytes[index].begin());
  }

  std::array<uint64_t, 2> handles{};
  {
    std::lock_guard lock(process->alloc_mutex_);
    for (size_t index = 0; index < backings.size(); ++index) {
      rocjitsu::KfdProcess::GpuAllocation allocation{};
      allocation.gpu_va = line + index * kHalfLine;
      allocation.size = kHalfLine;
      allocation.handle = process->next_handle_++;
      allocation.domain = rocjitsu::KfdProcess::GpuGrantDomain::Vram;
      allocation.gpu_id = kGpuId;
      allocation.local_backing_owner = backings[index];
      allocation.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
      handles[index] = allocation.handle;
      process->allocations_[allocation.handle] = std::move(allocation);
    }
    process->publish_gpu_grants_locked();
  }
  for (size_t index = 0; index < backings.size(); ++index) {
    ASSERT_EQ(process->map_pages(line + index * kHalfLine, backings[index]->data(), kHalfLine,
                                 rocjitsu::amdgpu::Mtype::RW,
                                 rocjitsu::KfdProcess::HostExtentOwner::Driver),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  }

  const auto aliases = process->gpu_local_alias_snapshot();
  ASSERT_EQ(aliases->size(), 2u);
  const auto first = std::ranges::find_if(
      *aliases, [&](const auto &alias) { return alias.gpu_id == kGpuId && alias.gpu_va == line; });
  const auto second = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_id == kGpuId && alias.gpu_va == line + kHalfLine;
  });
  ASSERT_NE(first, aliases->end());
  ASSERT_NE(second, aliases->end());
  ASSERT_NE(first->backing_id, second->backing_id);
  ASSERT_NE(first->admission_generation, second->admission_generation);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  {
    auto prepared = driver_->prepare_gpu_alias_writeback(process_id, kGpuId, *access, line, 1);
    ASSERT_EQ(prepared.outcome(), VmAccessOutcome::Complete);
    EXPECT_TRUE(prepared.covers(line, kHalfLine, process_id, access->cache_identity(),
                                first->admission_generation));
    EXPECT_TRUE(prepared.covers(line + kHalfLine, kHalfLine, process_id, access->cache_identity(),
                                second->admission_generation));
  }

  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyByte, 0xa7}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, line, process_id, access->cache_identity(), first->admission_generation, dirty_bytes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, line, process_id, kDirtyByte));
  const uint64_t writes = l2->backing_write_transactions();
  auto resolve_witness = KfdPreparedProviderTestAccess::witness_resolver(*driver_);
  EXPECT_FALSE(resolve_witness(kGpuId, process_id, line, L2Cache::LINE_SIZE,
                               access->cache_identity(), first->admission_generation));
  EXPECT_FALSE(resolve_witness(kGpuId, process_id, line, L2Cache::LINE_SIZE,
                               access->cache_identity(), second->admission_generation));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, line, process_id, kDirtyByte));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::line_clean_or_invalid(*l2, line, process_id));
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  for (size_t index = 0; index < backings.size(); ++index) {
    EXPECT_TRUE(
        std::ranges::equal(std::span(backings[index]->data(), kHalfLine), original_bytes[index]));
  }

  KfdPreparedProviderTestAccess::discard_dirty_l2_line(*l2, line, process_id);
  for (size_t index = 0; index < backings.size(); ++index) {
    EXPECT_EQ(process->unmap_pages(line + index * kHalfLine, kHalfLine),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  }
  {
    std::lock_guard lock(process->alloc_mutex_);
    for (uint64_t handle : handles) {
      process->allocations_.erase(handle);
    }
    process->publish_gpu_grants_locked();
  }
}

TEST_F(KfdIoctlTest, HostRangeTrimsKfdGrantBesideUntrackedAndDeniedPages) {
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  constexpr uint64_t kGpuVa = 0x2000000020000ULL;
  alignas(kPage) std::array<uint8_t, 3 * kPage> backing{};
  backing[0] = 0x7f;
  backing[1] = 'E';
  backing[2] = 'L';
  backing[3] = 'F';
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  ASSERT_EQ(process->map_pages(kGpuVa, backing.data(), backing.size()),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);

  uint64_t granted_handle = 0;
  uint64_t denied_handle = 0;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation granted{};
    granted.gpu_va = kGpuVa;
    granted.size = kPage;
    granted.gpu_id = kGpuId;
    granted.handle = process->next_handle_++;
    granted.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
    granted_handle = granted.handle;
    process->allocations_[granted_handle] = granted;

    auto denied = granted;
    denied.gpu_va += 2 * kPage;
    denied.handle = process->next_handle_++;
    denied.admission_generations.clear();
    denied_handle = denied.handle;
    process->allocations_[denied_handle] = denied;
    process->publish_gpu_grants_locked();
  }

  // KFD rejects the aggregate span after the first tracked allocation, but
  // the middle driver PTE has no allocation and is admitted on its own.
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, kGpuVa, backing.size()).allowed);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, kGpuVa, kPage).allowed);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, kGpuVa + kPage, kPage).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, kGpuVa + 2 * kPage, kPage).allowed);

  const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
  ASSERT_TRUE(access);
  const uint64_t host_base = reinterpret_cast<uint64_t>(backing.data());
  EXPECT_EQ(access->host_range(kGpuVa + 0x180),
            (std::pair<uint64_t, uint64_t>{host_base, 2 * kPage}));
  EXPECT_EQ(access->host_range(kGpuVa + kPage + 0x180),
            (std::pair<uint64_t, uint64_t>{host_base, 2 * kPage}));
  EXPECT_EQ(access->host_range(kGpuVa + 2 * kPage + 0x180), (std::pair<uint64_t, uint64_t>{0, 0}));
  auto *kernel_object_host = access->resolve_host_pointer(kGpuVa + 0x180);
  ASSERT_NE(kernel_object_host, nullptr);
  EXPECT_EQ(reinterpret_cast<uint64_t>(kernel_object_host), host_base + 0x180);

  EXPECT_EQ(process->unmap_pages(kGpuVa, backing.size()),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.erase(granted_handle);
    process->allocations_.erase(denied_handle);
    process->publish_gpu_grants_locked();
  }
}

TEST_F(KfdIoctlTest, DriverScratchGrantRevokesBeforeFreeUnmapsBacking) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr uint64_t kScratchVa = 0x2000000010000ULL;
  const uint32_t pid = driver_->local_process_id();
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);

  void *backing = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(backing, MAP_FAILED);
  uint64_t scratch_handle = 0;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation allocation{};
    allocation.gpu_va = kScratchVa;
    allocation.size = 4096;
    allocation.host_ptr = backing;
    allocation.host_mapping_kind =
        rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking;
    allocation.host_mapping_size = 4096;
    allocation.page_table_mapped_bytes = 4096;
    allocation.handle = process->next_handle_++;
    allocation.driver_gpu_mapping = true;
    allocation.driver_admission_generation = process->next_gpu_admission_generation_locked();
    scratch_handle = allocation.handle;
    process->claim_gpu_range_locked(allocation.gpu_va, allocation.size);
    process->allocations_[scratch_handle] = allocation;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(kScratchVa, backing, 4096, rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto &scalar = cp->compute_units().front()->l1_scalar();
  uint32_t value = 0xffffffffu;
  ASSERT_EQ(scalar.load(kScratchVa, 1, &value, pid), VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0u);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = scratch_handle;
  int free_result = -1;
  bool denied_before_unmap = false;
  bool page_still_mapped = false;
  std::thread freeing;
  {
    // Hold the PTE reader side so FREE pauses after publishing denial and
    // before it can unmap the scratch backing. Do not reenter the page-table
    // reader from scalar.load while an exclusive FREE is waiting for this lock.
    std::shared_lock page_lock(process->page_table_mutex_);
    freeing =
        std::thread([&] { free_result = driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (process->gpu_access_grant(kGpuId, kScratchVa, sizeof(value)).allowed &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    denied_before_unmap = !process->gpu_access_grant(kGpuId, kScratchVa, sizeof(value)).allowed;
    page_still_mapped =
        process->page_table_.contains(kScratchVa >> rocjitsu::KfdProcess::kPageShift);
  }
  freeing.join();

  value = 0xffffffffu;
  const VmAccessOutcome cached_read = scalar.load(kScratchVa, 1, &value, pid);

  EXPECT_TRUE(denied_before_unmap);
  EXPECT_TRUE(page_still_mapped);
  EXPECT_EQ(cached_read, VmAccessOutcome::Faulted);
  EXPECT_EQ(value, 0xffffffffu);
  EXPECT_EQ(free_result, 0);
}

TEST_F(KfdIoctlTest, FixedDoorbellReplacementPublishesOnce) {
  constexpr size_t kPage = 4096;
  const uint32_t process_id = driver_->local_process_id();
  auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kGpuId));

  for (uint32_t flags : {KFD_IOC_ALLOC_MEM_FLAGS_VRAM, KFD_IOC_ALLOC_MEM_FLAGS_GTT,
                         KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
                         KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC}) {
    SCOPED_TRACE(flags);
    const auto release_reservation = [](void *address) {
      EXPECT_EQ(::munmap(address, 3 * kPage), 0);
    };
    void *reserved =
        ::mmap(nullptr, 3 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(reserved, MAP_FAILED);
    std::unique_ptr<void, decltype(release_reservation)> reservation(reserved, release_reservation);
    void *target = static_cast<std::byte *>(reserved) + kPage;
    const uint64_t target_address = reinterpret_cast<uint64_t>(target);
    const uint64_t unrelated_address = reinterpret_cast<uint64_t>(reserved);

    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.va_addr = target_address;
    allocation.size = kPage;
    allocation.gpu_id = kGpuId;
    allocation.flags = flags | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    ASSERT_EQ(driver_->mmap(target, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                            static_cast<off_t>(allocation.mmap_offset)),
              target);
    // VRAM export creates a canonical alias; GTT retains its UC host mapping.
    if (flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM) {
      kfd_ioctl_ipc_export_handle_args exported{};
      exported.handle = allocation.handle;
      exported.gpu_id = kGpuId;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    }
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    ASSERT_FALSE(process->gpu_access_grant(kGpuId, target_address, 1).allowed);
    ASSERT_TRUE(process->gpu_access_grant(kGpuId, unrelated_address, 1).allowed);
    ASSERT_EQ(process->retired_identity_views_.size(), 1u);

    const uint64_t publication = process->gpu_grant_publication().load();
    bool observed_host_change = false;
    void *mapped = driver_->mmap_observing_host_vma_change(
        target, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, doorbell_offset, [&] {
          observed_host_change = true;
          // The host replacement must retain the old grant until the complete
          // doorbell transaction can publish its new permissions.
          EXPECT_EQ(process->gpu_grant_publication().load(), publication);
          EXPECT_FALSE(process->gpu_access_grant(kGpuId, target_address, 1).allowed);
          EXPECT_TRUE(process->gpu_access_grant(kGpuId, unrelated_address, 1).allowed);
        });
    ASSERT_EQ(mapped, target) << errno;
    EXPECT_TRUE(observed_host_change);
    EXPECT_EQ(process->gpu_grant_publication().load(), publication + 1);
    EXPECT_TRUE(process->retired_identity_views_.empty());
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, target_address, 1).allowed);
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, unrelated_address, 1).allowed);
    EXPECT_EQ(access->atomic_store(target_address, sizeof(uint64_t), 97),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(*static_cast<uint64_t *>(target), 97u);
    EXPECT_EQ(access->atomic_store(unrelated_address, sizeof(uint64_t), 91),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(*static_cast<uint64_t *>(reserved), 91u);
    EXPECT_EQ(driver_->munmap(target, kPage), 0);
  }
}

TEST_F(KfdIoctlTest, FreedFixedBoViewsRetireWithHostChanges) {
  constexpr size_t kPage = 4096;
  enum class Release {
    ExactUnmap,
    ContainingUnmap,
    ContainingReplacement,
    SplitUnmap,
    SplitReplacement,
    LiveSplitUnmap,
    LiveSplitReplacement
  };
  const uint32_t process_id = driver_->local_process_id();
  auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kGpuId));

  for (uint32_t flags : {KFD_IOC_ALLOC_MEM_FLAGS_VRAM, KFD_IOC_ALLOC_MEM_FLAGS_GTT,
                         KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
                         KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC}) {
    for (size_t view_size : {kPage, 3 * kPage}) {
      for (auto release :
           {Release::ExactUnmap, Release::ContainingUnmap, Release::ContainingReplacement,
            Release::SplitUnmap, Release::SplitReplacement, Release::LiveSplitUnmap,
            Release::LiveSplitReplacement}) {
        for (bool doorbell : {false, true}) {
          const bool split_before_free =
              release == Release::LiveSplitUnmap || release == Release::LiveSplitReplacement;
          if (split_before_free && view_size == kPage) {
            continue;
          }
          SCOPED_TRACE(::testing::Message()
                       << flags << ':' << view_size << ':' << int(release) << ':' << doorbell);
          const bool canonical = flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
          const size_t reserved_size = view_size + 2 * kPage;
          void *reservation =
              ::mmap(nullptr, reserved_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
          ASSERT_NE(reservation, MAP_FAILED);
          void *view = static_cast<std::byte *>(reservation) + kPage;
          const uint64_t address = reinterpret_cast<uint64_t>(view);
          const std::array containing{
              std::pair{reinterpret_cast<uint64_t>(reservation), uint64_t{reserved_size}}};
          kfd_ioctl_alloc_memory_of_gpu_args allocation{};
          allocation.va_addr = address;
          allocation.size = view_size;
          allocation.gpu_id = kGpuId;
          allocation.flags = flags | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
          ASSERT_EQ(driver_->mmap(process_id, view, view_size, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_FIXED,
                                  static_cast<off_t>(allocation.mmap_offset)),
                    view);
          // VRAM export creates a canonical alias; GTT retains its UC host mapping.
          if (canonical) {
            kfd_ioctl_ipc_export_handle_args exported{};
            exported.handle = allocation.handle;
            exported.gpu_id = kGpuId;
            ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
          }
          uint32_t gpu_id = kGpuId;
          kfd_ioctl_map_memory_to_gpu_args map{};
          map.handle = allocation.handle;
          map.n_devices = 1;
          map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
          {
            const auto grant = process->gpu_peer_backing_grant(kGpuId, address, view_size);
            ASSERT_TRUE(grant.admission.allowed);
            ASSERT_EQ(static_cast<bool>(grant.backing), canonical);
          }

          void *replaced = nullptr;
          const auto release_part = [&](void *part, size_t size) {
            if (release == Release::SplitUnmap || release == Release::LiveSplitUnmap) {
              ASSERT_EQ(driver_->munmap(process_id, part, size), 0);
            } else if (release == Release::LiveSplitReplacement) {
              ASSERT_EQ(driver_->mmap_replacing_client_doorbell_views(
                            part, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
                        part);
            } else {
              const std::array ranges{std::pair{reinterpret_cast<uint64_t>(part), uint64_t{size}}};
              driver_->run_host_vma_replacement(ranges, [&] {
                replaced =
                    ::mmap(part, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
                return replaced != MAP_FAILED;
              });
              ASSERT_EQ(replaced, part);
            }
          };
          if (split_before_free) {
            ASSERT_NO_FATAL_FAILURE(release_part(static_cast<std::byte *>(view) + kPage, kPage));
          }
          kfd_ioctl_free_memory_of_gpu_args free{};
          free.handle = allocation.handle;
          if (canonical) {
            driver_->fail_next_alias_free_final_publish_for_testing();
            EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -ENOMEM);
            std::lock_guard lock(process->alloc_mutex_);
            EXPECT_TRUE(process->retired_identity_views_.empty());
          }
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
          EXPECT_FALSE(process->gpu_access_grant(kGpuId, address, 1).allowed);
          if (view_size > kPage) {
            EXPECT_FALSE(process->gpu_access_grant(kGpuId, address + 2 * kPage, 1).allowed);
          }
          driver_->run_host_vma_replacement(containing, [&] {
            replaced =
                ::mmap(reservation, reserved_size, PROT_NONE, MAP_PRIVATE | MAP_FIXED, -1, 0);
            return replaced != MAP_FAILED;
          });
          ASSERT_EQ(replaced, MAP_FAILED);
          EXPECT_FALSE(process->gpu_access_grant(kGpuId, address, 1).allowed);
          if (view_size > kPage && !split_before_free) {
            ASSERT_NO_FATAL_FAILURE(release_part(static_cast<std::byte *>(view) + kPage, kPage));
            EXPECT_FALSE(process->gpu_access_grant(kGpuId, address, 1).allowed);
            EXPECT_TRUE(process->gpu_access_grant(kGpuId, address + kPage, 1).allowed);
            EXPECT_FALSE(process->gpu_access_grant(kGpuId, address + 2 * kPage, 1).allowed);
          }
          if (release == Release::ExactUnmap) {
            ASSERT_EQ(driver_->munmap(process_id, view, view_size), 0);
          } else if (release == Release::ContainingUnmap) {
            ASSERT_EQ(driver_->munmap(process_id, reservation, reserved_size), 0);
          } else if (release == Release::SplitUnmap || release == Release::SplitReplacement) {
            ASSERT_NO_FATAL_FAILURE(release_part(view, kPage));
            EXPECT_TRUE(process->gpu_access_grant(kGpuId, address, 1).allowed);
            if (view_size > kPage) {
              EXPECT_FALSE(process->gpu_access_grant(kGpuId, address + 2 * kPage, 1).allowed);
              ASSERT_NO_FATAL_FAILURE(
                  release_part(static_cast<std::byte *>(view) + 2 * kPage, kPage));
            }
          } else {
            driver_->run_host_vma_replacement(containing, [&] {
              replaced = ::mmap(reservation, reserved_size, PROT_NONE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
              return replaced != MAP_FAILED;
            });
            ASSERT_EQ(replaced, reservation);
          }
          {
            std::lock_guard lock(process->alloc_mutex_);
            EXPECT_TRUE(process->retired_identity_views_.empty());
          }
          if (doorbell) {
            ASSERT_EQ(driver_->mmap(process_id, view, kPage, PROT_READ | PROT_WRITE,
                                    MAP_SHARED | MAP_FIXED, doorbell_offset),
                      view);
          } else {
            ASSERT_EQ(::mmap(view, view_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
                      view);
            alignas(kfd_ioctl_svm_args)
                std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
                    svm_buffer{};
            auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(svm_buffer.data());
            auto *attribute = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
            svm->start_addr = address;
            svm->size = view_size;
            svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
            svm->nattr = 1;
            attribute->type = KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE;
            attribute->value = kGpuId;
            ASSERT_EQ(
                driver_->ioctl(rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, svm_buffer.size()), svm),
                0);
          }
          *static_cast<uint64_t *>(view) = 0;
          EXPECT_TRUE(process->gpu_access_grant(kGpuId, address, sizeof(uint64_t)).allowed);
          EXPECT_EQ(access->atomic_store(address, sizeof(uint64_t), 91),
                    rocjitsu::amdgpu::VmAccessOutcome::Complete);
          EXPECT_EQ(*static_cast<uint64_t *>(view), 91u);
          if (doorbell) {
            EXPECT_EQ(driver_->munmap(process_id, view, kPage), 0);
            for (size_t offset = kPage; offset < view_size; offset += kPage) {
              SCOPED_TRACE(offset);
              void *part = static_cast<std::byte *>(view) + offset;
              const uint64_t part_address = reinterpret_cast<uint64_t>(part);
              if (split_before_free && offset == kPage) {
                EXPECT_FALSE(process->gpu_access_grant(kGpuId, part_address + 1, 1).allowed);
                EXPECT_EQ(driver_->mmap(process_id, static_cast<std::byte *>(part) + 1, kPage,
                                        PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                                        doorbell_offset),
                          MAP_FAILED);
                EXPECT_EQ(errno, EINVAL);
                EXPECT_FALSE(process->gpu_access_grant(kGpuId, part_address + 1, 1).allowed);
              }
              ASSERT_EQ(driver_->mmap(process_id, part, kPage, PROT_READ | PROT_WRITE,
                                      MAP_SHARED | MAP_FIXED, doorbell_offset),
                        part);
              *static_cast<uint64_t *>(part) = 0;
              EXPECT_TRUE(
                  process->gpu_access_grant(kGpuId, part_address, sizeof(uint64_t)).allowed);
              EXPECT_EQ(access->atomic_store(part_address, sizeof(uint64_t), 97),
                        rocjitsu::amdgpu::VmAccessOutcome::Complete);
              EXPECT_EQ(*static_cast<uint64_t *>(part), 97u);
              EXPECT_EQ(driver_->munmap(process_id, part, kPage), 0);
            }
          }
          int unmapped = -1;
          driver_->run_host_vma_replacement(containing, [&] {
            unmapped = ::munmap(reservation, reserved_size);
            return unmapped == 0;
          });
          EXPECT_EQ(unmapped, 0);
        }
      }
    }
  }
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST_F(KfdIoctlTest, FreedFixedBoViewPermitsLaterHostIdentityReuse) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);

  for (uint32_t kind : {KFD_IOC_ALLOC_MEM_FLAGS_VRAM, KFD_IOC_ALLOC_MEM_FLAGS_GTT}) {
    void *reserved = ::mmap(nullptr, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(reserved, MAP_FAILED);
    const uint64_t address = reinterpret_cast<uint64_t>(reserved);
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.va_addr = address;
    allocation.size = kPage;
    allocation.gpu_id = kGpuId;
    allocation.flags = kind | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    ASSERT_EQ(driver_->mmap(process_id, reserved, kPage, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_FIXED, static_cast<off_t>(allocation.mmap_offset)),
              reserved);
    *static_cast<std::byte *>(reserved) = std::byte{0x42};
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &bo = process->allocations_.at(allocation.handle);
      EXPECT_TRUE(bo.user_va);
      if (kind == KFD_IOC_ALLOC_MEM_FLAGS_VRAM) {
        EXPECT_NE(bo.host_ptr, reserved);
        EXPECT_EQ(bo.host_mapping_kind,
                  rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking);
        EXPECT_TRUE(std::ranges::any_of(bo.client_views, [&](const auto &view) {
          return view.ptr == reserved && view.size == kPage &&
                 view.kind == rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::CallerMapped;
        }));
      } else {
        EXPECT_EQ(bo.host_ptr, reserved);
        EXPECT_TRUE(bo.host_mapping_caller_reserved());
      }
      EXPECT_FALSE(bo.imported);
    }
    std::byte value{};
    ASSERT_EQ(access->read(address, std::span(&value, 1)), VmAccessOutcome::Complete);
    EXPECT_EQ(value, std::byte{0x42});

    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    EXPECT_FALSE(process->gpu_access_grant(kGpuId, address, 1).allowed);
    EXPECT_EQ(access->read(address, std::span(&value, 1)), VmAccessOutcome::Faulted);
    alignas(kfd_ioctl_svm_args)
        std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
            svm_buffer{};
    auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(svm_buffer.data());
    auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
    svm->start_addr = address;
    svm->size = kPage;
    svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
    svm->nattr = 1;
    attr->type = KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE;
    attr->value = kGpuId;
    EXPECT_EQ(driver_->ioctl(rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, svm_buffer.size()), svm),
              -EINVAL);
    EXPECT_FALSE(process->gpu_access_grant(kGpuId, address, 1).allowed);
    ASSERT_EQ(driver_->munmap(process_id, reserved, kPage), 0);
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, address, 1).allowed);
    EXPECT_EQ(access->read(address, std::span(&value, 1)), VmAccessOutcome::Faulted);

    void *reused = ::mmap(reserved, kPage, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    ASSERT_EQ(reused, reserved);
    *static_cast<std::byte *>(reused) = std::byte{0x7b};
    EXPECT_EQ(access->read(address, std::span(&value, 1)), VmAccessOutcome::Complete);
    EXPECT_EQ(value, std::byte{0x7b});
    EXPECT_EQ(::munmap(reused, kPage), 0);
  }

  // A freed USERPTR allocation keeps its caller-owned host pages. Its GPU VA
  // must stay denied even though those pages remain addressable.
  alignas(kPage) std::array<std::byte, kPage> user_pages{};
  kfd_ioctl_alloc_memory_of_gpu_args userptr{};
  userptr.va_addr = reinterpret_cast<uint64_t>(user_pages.data());
  userptr.mmap_offset = userptr.va_addr;
  userptr.size = user_pages.size();
  userptr.gpu_id = kGpuId;
  userptr.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &userptr), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = userptr.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = userptr.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, userptr.va_addr, 1).allowed);
  std::byte value{};
  EXPECT_EQ(access->read(userptr.va_addr, std::span(&value, 1)), VmAccessOutcome::Faulted);
}
#endif

TEST_F(KfdIoctlTest, NewSvmHostGrantClaimsOnlyItsFreedUserptrSpan) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  alignas(kPage) std::array<std::byte, 3 * kPage> pages{};
  const uint64_t base = reinterpret_cast<uint64_t>(pages.data());
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
  ASSERT_TRUE(access);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = base;
  allocation.mmap_offset = base;
  allocation.size = pages.size();
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);

  std::byte value{};
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Faulted);

  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = base + kPage;
  svm->size = kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->type = KFD_IOCTL_SVM_ATTR_SET_FLAGS;
  attr->value = KFD_IOCTL_SVM_FLAG_COHERENT;
  const auto request = rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size());
  ASSERT_EQ(driver_->ioctl(request, svm), 0);
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Faulted);

  pages[kPage] = std::byte{0x5a};
  attr->type = KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE;
  attr->value = 0xdeadbeef;
  EXPECT_EQ(driver_->ioctl(request, svm), -EINVAL);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Faulted);

  attr->value = kGpuId;
  ASSERT_EQ(driver_->ioctl(request, svm), 0);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).cacheable);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId + 1, base + kPage, 1).allowed);
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Complete);
  EXPECT_EQ(value, std::byte{0x5a});
  EXPECT_EQ(access->read(base, std::span(&value, 1)), VmAccessOutcome::Faulted);
  EXPECT_EQ(access->read(base + 2 * kPage, std::span(&value, 1)), VmAccessOutcome::Faulted);

  attr->type = KFD_IOCTL_SVM_ATTR_NO_ACCESS;
  ASSERT_EQ(driver_->ioctl(request, svm), 0);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Faulted);
}

TEST_F(KfdIoctlTest, FreedUserptrSvmGrantEndsOnHostVmaReplacement) {
  constexpr size_t kPage = 4096;
  void *pages =
      ::mmap(nullptr, 2 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pages, MAP_FAILED);
  const uint64_t base = reinterpret_cast<uint64_t>(pages);
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = base;
  allocation.mmap_offset = base;
  allocation.size = 2 * kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);

  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = base;
  svm->size = 2 * kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->type = KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE;
  attr->value = kGpuId;
  ASSERT_EQ(driver_->ioctl(rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size()), svm), 0);
  ASSERT_TRUE(process->gpu_access_grant(kGpuId, base, 1).allowed);
  ASSERT_TRUE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  ASSERT_FALSE(process->gpu_access_grant(kGpuId + 1, base, 1).allowed);

  const std::array replaced{std::pair<uint64_t, uint64_t>{base, kPage}};
  void *mapped = MAP_FAILED;
  driver_->run_host_vma_replacement(replaced, [&] {
    mapped = ::mmap(pages, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1, 0);
    return mapped != MAP_FAILED;
  });
  ASSERT_EQ(mapped, pages);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base, 1).allowed);
  EXPECT_EQ(process->gpu_access_grant(kGpuId, base, 1).generation, 0u);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId + 1, base, 1).allowed);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId + 1, base + kPage, 1).allowed);
  EXPECT_EQ(::munmap(pages, 2 * kPage), 0);
}

TEST_F(KfdIoctlTest, UserptrFreeRetiresOnlySurvivingHostVmaBytes) {
  constexpr size_t kPage = 4096;
  void *pages =
      ::mmap(nullptr, 2 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pages, MAP_FAILED);
  const uint64_t base = reinterpret_cast<uint64_t>(pages);
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = base;
  allocation.mmap_offset = base;
  allocation.size = 2 * kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const std::array removed{std::pair<uint64_t, uint64_t>{base, kPage}};
  int unmap_result = -1;
  driver_->run_host_vma_replacement(removed, [&] {
    unmap_result = ::munmap(pages, kPage);
    return unmap_result == 0;
  });
  ASSERT_EQ(unmap_result, 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);

  void *reused = ::mmap(pages, kPage, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  ASSERT_EQ(reused, pages);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base, 1).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_EQ(::munmap(pages, 2 * kPage), 0);
}

TEST_F(KfdIoctlTest, UserptrPromotionKeepsTheNewHostViewUntilItsRemoval) {
  constexpr size_t kPage = 4096;
  void *page = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  const uint64_t base = reinterpret_cast<uint64_t>(page);
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = base;
  allocation.mmap_offset = base;
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_EQ(
      driver_->clear_host_svm_policy(driver_->local_process_id(), base, kPage, allocation.handle),
      0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base, 1).allowed);

  const std::array removed{std::pair<uint64_t, uint64_t>{base, kPage}};
  int unmap_result = -1;
  driver_->run_host_vma_replacement(removed, [&] {
    unmap_result = ::munmap(page, kPage);
    return unmap_result == 0;
  });
  ASSERT_EQ(unmap_result, 0);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base, 1).allowed);
}

TEST_F(KfdIoctlTest, LiveHostSvmNoAccessRevokesOnlyRequestedGpuSpan) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  alignas(kPage) std::array<std::byte, 3 * kPage> pages{};
  const uint64_t base = reinterpret_cast<uint64_t>(pages.data());
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
  ASSERT_TRUE(access);

  pages[kPage] = std::byte{0x5a};
  std::byte value{};
  ASSERT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Complete);
  EXPECT_EQ(value, std::byte{0x5a});

  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = base + kPage;
  svm->size = kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->type = KFD_IOCTL_SVM_ATTR_NO_ACCESS;
  attr->value = kGpuId;
  const auto request = rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size());
  ASSERT_EQ(driver_->ioctl(request, svm), 0);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Faulted);
  EXPECT_EQ(access->read(base, std::span(&value, 1)), VmAccessOutcome::Complete);
  EXPECT_EQ(access->read(base + 2 * kPage, std::span(&value, 1)), VmAccessOutcome::Complete);

  attr->type = KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE;
  ASSERT_EQ(driver_->ioctl(request, svm), 0);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_EQ(access->read(base + kPage, std::span(&value, 1)), VmAccessOutcome::Complete);
  EXPECT_EQ(value, std::byte{0x5a});
}

TEST_F(KfdIoctlTest, InPlaceSvmLoadsObserveReusedHostBuffers) {
  using namespace rocjitsu::amdgpu;
  constexpr size_t kPage = 4096;
  alignas(kPage) std::array<uint8_t, 3 * kPage> pages{};
  const uint64_t address = reinterpret_cast<uint64_t>(&pages[kPage]);
  const uint32_t pid = driver_->local_process_id();
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);

  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = address;
  svm->size = kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->value = kGpuId;
  const auto request = rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size());
  const auto set_access = [&](uint32_t mode) {
    attr->type = mode;
    return driver_->ioctl(request, svm);
  };

  L2Cache l2("svm_l2", soc_->cache_coherence());
  l2.set_backing_memory(soc_->memory());
  l2.set_gpu_vm(&soc_->gpu_vm());
  uint8_t value = 0;
  ASSERT_EQ(l2.read(address, &value, 1, Mtype::NT, pid), VmAccessOutcome::Complete);
  // Leave the line resident throughout the host update. A GPU read during
  // ACCESS_IN_PLACE would flush the line and mask a stale hit on restoration.
  for (uint8_t payload : {1, 2}) {
    ASSERT_EQ(set_access(KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE), 0);
    pages[kPage] = payload;
    ASSERT_EQ(set_access(KFD_IOCTL_SVM_ATTR_ACCESS), 0);
    const auto restored = process->gpu_access_grant(kGpuId, address, 1);
    ASSERT_TRUE(restored.allowed);
    EXPECT_TRUE(restored.cacheable);
    ASSERT_EQ(l2.read(address, &value, 1, Mtype::NT, pid), VmAccessOutcome::Complete);
    EXPECT_EQ(value, payload);
  }

  // A peer may refill the same slot without a store through this GPU's caches.
  ASSERT_EQ(set_access(KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE), 0);
  for (uint8_t payload : {3, 4, 5}) {
    pages[kPage] = payload;
    ASSERT_EQ(l2.read(address, &value, 1, Mtype::NT, pid), VmAccessOutcome::Complete);
    EXPECT_EQ(value, payload);
  }

  std::pair<uint64_t, uint64_t> bounds{};
  const auto before = process->gpu_access_grant_bounds(kGpuId, address - 1, 1, bounds);
  EXPECT_TRUE(before.allowed && before.cacheable);
  EXPECT_LT(bounds.first, address);
  EXPECT_EQ(bounds.second, address);
  const auto after = process->gpu_access_grant_bounds(kGpuId, address + kPage, 1, bounds);
  EXPECT_TRUE(after.allowed && after.cacheable);
  EXPECT_EQ(bounds.first, address + kPage);
  EXPECT_GT(bounds.second, address + kPage);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, address - 1, 2).cacheable);
  EXPECT_FALSE(process->gpu_access_grant_bounds(kGpuId, address + 1, 1, bounds).cacheable);
  EXPECT_EQ(bounds.first, bounds.second);
  const auto other = process->gpu_access_grant(kGpuId + 1, address, 1);
  EXPECT_TRUE(other.allowed && other.cacheable);

  ASSERT_EQ(set_access(KFD_IOCTL_SVM_ATTR_NO_ACCESS), 0);
  EXPECT_EQ(l2.read(address, &value, 1, Mtype::NT, pid), VmAccessOutcome::Faulted);
}

TEST_F(KfdIoctlTest, DriverScratchFreeRetainsBackingForForeignPteOwnerAndRetries) {
  constexpr uint64_t kScratchVa = 0x2000000011000ULL;
  constexpr uint32_t kBackingValue = 0x12345678;
  const uint32_t pid = driver_->local_process_id();
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);

  void *backing = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(backing, MAP_FAILED);
  *static_cast<uint32_t *>(backing) = kBackingValue;
  uint64_t scratch_handle = 0;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation allocation{};
    allocation.gpu_va = kScratchVa;
    allocation.size = 4096;
    allocation.host_ptr = backing;
    allocation.host_mapping_kind =
        rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking;
    allocation.host_mapping_size = 4096;
    allocation.page_table_mapped_bytes = 4096;
    allocation.handle = process->next_handle_++;
    allocation.driver_gpu_mapping = true;
    allocation.driver_admission_generation = process->next_gpu_admission_generation_locked();
    scratch_handle = allocation.handle;
    process->claim_gpu_range_locked(allocation.gpu_va, allocation.size);
    process->allocations_[scratch_handle] = allocation;
    process->publish_gpu_grants_locked();
  }
  ASSERT_EQ(process->map_pages(kScratchVa, backing, 4096, rocjitsu::amdgpu::Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);

  // Inject a conflicting owner after admission; GEM mapping normally rejects
  // this overlap. FREE must refuse its PTE while retaining its own backing.
  {
    std::unique_lock page_lock(process->page_table_mutex_);
    auto page = process->page_table_.find(kScratchVa >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    page->second.host_extents.front().va_owner = {rocjitsu::KfdProcess::VaOwnerKind::Gem, 17};
  }

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = scratch_handle;
  std::future<int> freeing;
  bool denied_before_owner_check = false;
  bool page_still_mapped = false;
  {
    std::shared_lock page_lock(process->page_table_mutex_);
    freeing = std::async(std::launch::async,
                         [&] { return driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (process->gpu_access_grant(kGpuId, kScratchVa, sizeof(kBackingValue)).allowed &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    denied_before_owner_check =
        !process->gpu_access_grant(kGpuId, kScratchVa, sizeof(kBackingValue)).allowed;
    page_still_mapped =
        process->page_table_.contains(kScratchVa >> rocjitsu::KfdProcess::kPageShift);
  }
  EXPECT_TRUE(denied_before_owner_check);
  EXPECT_TRUE(page_still_mapped);
  EXPECT_EQ(freeing.get(), -EIO);
  EXPECT_EQ(*static_cast<uint32_t *>(backing), kBackingValue);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto it = process->allocations_.find(scratch_handle);
    ASSERT_NE(it, process->allocations_.end());
    EXPECT_TRUE(it->second.retirement_in_progress);
    EXPECT_TRUE(it->second.grants_retired);
    EXPECT_EQ(it->second.page_table_mapped_bytes, 4096u);
    EXPECT_EQ(it->second.host_ptr, backing);
  }
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -EIO);

  {
    std::unique_lock page_lock(process->page_table_mutex_);
    auto page = process->page_table_.find(kScratchVa >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    EXPECT_EQ(page->second.host_extents.front().va_owner.kind,
              rocjitsu::KfdProcess::VaOwnerKind::Gem);
    page->second.host_extents.front().va_owner = {};
  }
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_FALSE(process->allocations_.contains(scratch_handle));
  }
  {
    std::shared_lock page_lock(process->page_table_mutex_);
    EXPECT_FALSE(process->page_table_.contains(kScratchVa >> rocjitsu::KfdProcess::kPageShift));
  }
}

TEST_F(KfdIoctlTest, KfdGpuGrantsGateResidentCachesAndHostPointers) {
  using namespace rocjitsu::amdgpu;
  ASSERT_NE(soc_->memory(), nullptr);
  ASSERT_GT(soc_->num_iods(), 0u);
  MemorySideCache *msc = soc_->iod(0)->msc();
  ASSERT_NE(msc, nullptr);
  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();

  alignas(4096) std::array<std::byte, 4096> host{};
  host.fill(std::byte{0x31});
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(host.data());
  allocation.mmap_offset = allocation.va_addr;
  allocation.size = host.size();
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  const uint32_t pid = driver_->local_process_id();
  const auto handle = soc_->gpu_vm().find_vmid(pid);
  ASSERT_TRUE(handle);
  const auto access = soc_->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);

  L2Cache l2("grant_test_l2", soc_->cache_coherence());
  l2.set_backing_memory(soc_->memory());
  l2.set_gpu_vm(&soc_->gpu_vm());
  L1ScalarCache &scalar = cu->l1_scalar();
  L1VectorCache &vector = cu->l1_vector();
  InstructionCache instruction;
  instruction.set_l2(&l2);

  const uint64_t va = allocation.va_addr;
  const uint64_t lane_address[1] = {va};
  kfd_ioctl_create_event_args no_op_event{};
  no_op_event.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &no_op_event), 0);
  uint8_t no_op_byte = 0xa5;
  EXPECT_EQ(l2.read(va, &no_op_byte, 0, Mtype::RW, pid), VmAccessOutcome::Complete);
  EXPECT_EQ(l2.write(va, &no_op_byte, 0, Mtype::RW, pid), VmAccessOutcome::Complete);
  EXPECT_EQ(msc->read(va, &no_op_byte, 0, pid), VmAccessOutcome::Complete);
  EXPECT_EQ(msc->write(va, &no_op_byte, 0, pid), VmAccessOutcome::Complete);
  EXPECT_EQ(no_op_byte, 0xa5);
  kfd_event_data no_op_fault{};
  no_op_fault.event_id = no_op_event.event_id;
  kfd_ioctl_wait_events_args no_op_wait{};
  no_op_wait.events_ptr = reinterpret_cast<uint64_t>(&no_op_fault);
  no_op_wait.num_events = 1;
  no_op_wait.wait_for_all = 1;
  no_op_wait.timeout = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &no_op_wait), 0);
  EXPECT_EQ(no_op_wait.wait_result, KFD_IOC_WAIT_RESULT_TIMEOUT);
  kfd_ioctl_destroy_event_args destroy_no_op_event{};
  destroy_no_op_event.event_id = no_op_event.event_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_EVENT, &destroy_no_op_event), 0);

  const auto check = [&](VmAccessOutcome wanted, uint8_t expected) {
    std::array<uint8_t, 4> l2_bytes{};
    l2_bytes.fill(0xee);
    EXPECT_EQ(l2.read(va, l2_bytes.data(), l2_bytes.size(), Mtype::RW, pid), wanted);
    EXPECT_TRUE(std::ranges::all_of(l2_bytes, [wanted, expected](uint8_t value) {
      return value == (wanted == VmAccessOutcome::Complete ? expected : 0xee);
    }));

    uint32_t scalar_word = 0xeeeeeeee;
    EXPECT_EQ(scalar.load(va, 1, &scalar_word, pid), wanted);
    if (wanted == VmAccessOutcome::Complete) {
      EXPECT_EQ(scalar_word, uint32_t{expected} * 0x01010101u);
    } else {
      EXPECT_EQ(scalar_word, 0xeeeeeeeeu);
    }

    std::array<uint8_t, 4> vector_bytes{};
    vector_bytes.fill(0xee);
    EXPECT_EQ(vector.load(lane_address, 1, 4, 1, vector_bytes.data(), Mtype::RW,
                          /*non_temporal=*/false, /*request_l1_bypass=*/false, 1, pid),
              wanted);
    EXPECT_TRUE(std::ranges::all_of(vector_bytes, [wanted, expected](uint8_t value) {
      return value == (wanted == VmAccessOutcome::Complete ? expected : 0xee);
    }));

    uint8_t msc_byte = 0xee;
    EXPECT_EQ(msc->read(va, &msc_byte, 1, pid), wanted);
    EXPECT_EQ(msc_byte, wanted == VmAccessOutcome::Complete ? expected : 0xee);

    std::array<uint8_t, InstructionCache::kFetchBytes> code{};
    code.fill(0xee);
    EXPECT_EQ(instruction.fetch(*access, va, code.data()), wanted);
    EXPECT_TRUE(std::ranges::all_of(code, [wanted, expected](uint8_t value) {
      return value == (wanted == VmAccessOutcome::Complete ? expected : 0xee);
    }));

    EXPECT_EQ(access->probe(va, 4, VmAccessKind::Read), wanted);
    EXPECT_EQ(access->atomic_load(va, 4).outcome, wanted);
    EXPECT_EQ(access->resolve_host_pointer(va, 4) != nullptr, wanted == VmAccessOutcome::Complete);
  };

  uint32_t gpu_id = 0;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  check(VmAccessOutcome::Faulted, 0);

  gpu_id = kGpuId;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  check(VmAccessOutcome::Complete, 0x31);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  check(VmAccessOutcome::Faulted, 0);

  host.fill(std::byte{0x72});
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  check(VmAccessOutcome::Complete, 0x72);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  check(VmAccessOutcome::Faulted, 0);

  host.fill(std::byte{0x19});
  allocation.handle = 0;
  allocation.mmap_offset = allocation.va_addr;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  map.handle = allocation.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  check(VmAccessOutcome::Complete, 0x19);
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, PrivateUcGttCopySourceRequiresWholeUnexportedDriverView) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  const uint32_t process_id = driver_->local_process_id();
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = 2 * kPage;
  source.gpu_id = kGpuId;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = source.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  void *host = driver_->mmap(nullptr, source.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(source.mmap_offset));
  ASSERT_NE(host, MAP_FAILED);
  auto crossing = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, source.va_addr + kPage - 8, 16);
  EXPECT_EQ(crossing.outcome, VmAccessOutcome::Complete);
  EXPECT_TRUE(crossing.permit);
  crossing.permit.reset();

  kfd_ioctl_alloc_memory_of_gpu_args partial{};
  partial.size = 2 * kPage;
  partial.gpu_id = kGpuId;
  partial.flags = source.flags;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &partial), 0);
  map = {};
  map.handle = partial.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  void *partial_host = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                     static_cast<off_t>(partial.mmap_offset));
  ASSERT_NE(partial_host, MAP_FAILED);
  auto partial_admission = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, partial.va_addr + 64, sizeof(uint32_t));
  EXPECT_EQ(partial_admission.outcome, VmAccessOutcome::Complete);
  EXPECT_FALSE(partial_admission.permit);

  alignas(4096) std::array<std::byte, 2 * kPage> user_pages{};
  kfd_ioctl_alloc_memory_of_gpu_args userptr{};
  userptr.va_addr = reinterpret_cast<uint64_t>(user_pages.data());
  userptr.mmap_offset = userptr.va_addr;
  userptr.size = user_pages.size();
  userptr.gpu_id = kGpuId;
  userptr.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &userptr), 0);
  map = {};
  map.handle = userptr.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  auto user_admission = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, userptr.va_addr, sizeof(uint32_t));
  EXPECT_EQ(user_admission.outcome, VmAccessOutcome::Complete);
  EXPECT_FALSE(user_admission.permit);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  auto exported_admission = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, source.va_addr + kPage - 8, 16);
  EXPECT_EQ(exported_admission.outcome, VmAccessOutcome::Complete);
  EXPECT_FALSE(exported_admission.permit);

  // IPC export retains the allocation's host view until FREE retires it.
  EXPECT_EQ(driver_->munmap(partial_host, kPage), 0);
  for (const uint64_t handle : {source.handle, partial.handle, userptr.handle}) {
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, PrivateUcGttCopySourceRetirementWaitsForReadPermit) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  enum class Mutation { Unmap, Mmap, Munmap, DmaBufExport, IpcExport, Free };
  const uint32_t process_id = driver_->local_process_id();
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);

  for (const Mutation mutation : {Mutation::Unmap, Mutation::Mmap, Mutation::Munmap,
                                  Mutation::DmaBufExport, Mutation::IpcExport, Mutation::Free}) {
    kfd_ioctl_alloc_memory_of_gpu_args source{};
    source.size = kPage;
    source.gpu_id = kGpuId;
    source.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = source.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    void *host = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                               static_cast<off_t>(source.mmap_offset));
    ASSERT_NE(host, MAP_FAILED);

    auto held = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
        *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
    ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
    ASSERT_TRUE(held.permit);
    int exported_fd = -1;
    auto pending = std::async(std::launch::async, [&] {
      switch (mutation) {
      case Mutation::Unmap: {
        kfd_ioctl_unmap_memory_from_gpu_args unmap{};
        unmap.handle = source.handle;
        unmap.n_devices = 1;
        unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
        return driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
      }
      case Mutation::Mmap:
        return driver_->mmap(host, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                             static_cast<off_t>(source.mmap_offset)) == host
                   ? 0
                   : -errno;
      case Mutation::Munmap:
        return driver_->munmap(host, kPage);
      case Mutation::DmaBufExport: {
        kfd_ioctl_export_dmabuf_args exported{};
        exported.handle = source.handle;
        const int result = driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported);
        if (result == 0) {
          exported_fd = static_cast<int>(exported.dmabuf_fd);
        }
        return result;
      }
      case Mutation::IpcExport: {
        kfd_ioctl_ipc_export_handle_args exported{};
        exported.handle = source.handle;
        exported.gpu_id = kGpuId;
        return driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported);
      }
      case Mutation::Free: {
        kfd_ioctl_free_memory_of_gpu_args free{};
        free.handle = source.handle;
        return driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
      }
      }
      return -EINVAL;
    });

    bool closed = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      auto refused = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
          *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
      if (refused.outcome == VmAccessOutcome::Unavailable ||
          refused.outcome == VmAccessOutcome::Revoked) {
        EXPECT_FALSE(refused.permit);
        closed = true;
        break;
      }
      if (pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
        break;
      }
      std::this_thread::yield();
    }
    EXPECT_TRUE(closed);
    EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    held.permit.reset();
    if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
      std::fputs("private GTT source retirement did not drain\n", stderr);
      std::fflush(stderr);
      std::_Exit(124);
    }
    EXPECT_EQ(pending.get(), 0);
    if (exported_fd >= 0) {
      EXPECT_EQ(::close(exported_fd), 0);
    }

    if (mutation != Mutation::Free) {
      if (mutation != Mutation::Munmap && mutation != Mutation::IpcExport) {
        EXPECT_EQ(driver_->munmap(host, kPage), 0);
      }
      kfd_ioctl_free_memory_of_gpu_args free{};
      free.handle = source.handle;
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    }
  }
}

TEST_F(KfdIoctlTest, PrivateUcGttCopySourceFinalCloseDrainsReadPermit) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  const uint32_t process_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(process_id, 0u);

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kPage;
  source.gpu_id = kGpuId;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = source.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  void *host = driver_->mmap(process_id, nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(source.mmap_offset));
  ASSERT_NE(host, MAP_FAILED);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  auto held = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
  ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held.permit);

  auto pending_close = std::async(std::launch::async, [&] { return driver_->close(process_id); });
  bool revoked = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    auto refused = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
        *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
    if (refused.outcome == VmAccessOutcome::Revoked) {
      EXPECT_FALSE(refused.permit);
      revoked = true;
      break;
    }
    if (pending_close.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(revoked);
  EXPECT_EQ(pending_close.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held.permit.reset();
  if (pending_close.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("private GTT source close did not drain\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending_close.get(), 0);
}

TEST_F(KfdIoctlTest, PreEffectGttFailuresPreserveAndFullRemapRepairsCopySource) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  const uint32_t process_id = driver_->local_process_id();
  auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kPage;
  source.gpu_id = kGpuId;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = source.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  void *host = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(source.mmap_offset));
  ASSERT_NE(host, MAP_FAILED);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  const auto admit = [&] {
    return KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
        *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
  };
  auto initial = admit();
  ASSERT_EQ(initial.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(initial.permit);
  initial.permit.reset();

  // Casting this length to the signed ftruncate offset fails before any view
  // or PTE mutation. The existing source must remain admissible.
  constexpr size_t kOversized = size_t{1} << 63;
  EXPECT_EQ(driver_->mmap(nullptr, kOversized, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(source.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  auto after_early_failure = admit();
  EXPECT_EQ(after_early_failure.outcome, VmAccessOutcome::Complete);
  EXPECT_TRUE(after_early_failure.permit);
  after_early_failure.permit.reset();

  // A redundant MAP has no grant or PTE change. Failure before the atomic
  // grant-index publication must likewise preserve the admitted source.
  driver_->fail_next_private_gtt_map_publish_for_testing();
  map = {};
  map.handle = source.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -ENOMEM);
  EXPECT_EQ(map.n_success, 0u);
  auto after_publish_failure = admit();
  EXPECT_EQ(after_publish_failure.outcome, VmAccessOutcome::Complete);
  EXPECT_TRUE(after_publish_failure.permit);
  after_publish_failure.permit.reset();
  map = {};
  map.handle = source.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 1u);

  // Simulate a prior partial view change. Replacing the complete driver-owned
  // view and its PTEs is sufficient to clear its fail-closed marker.
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.at(source.handle).private_gtt_copy_source_unstable = true;
  }
  auto unavailable = admit();
  EXPECT_EQ(unavailable.outcome, VmAccessOutcome::Unavailable);
  EXPECT_FALSE(unavailable.permit);
  EXPECT_EQ(driver_->mmap(host, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(source.mmap_offset)),
            host);
  auto repaired = admit();
  EXPECT_EQ(repaired.outcome, VmAccessOutcome::Complete);
  EXPECT_TRUE(repaired.permit);
  repaired.permit.reset();

  EXPECT_EQ(driver_->munmap(host, kPage), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = source.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, FailedPrivateUcGttSourceFreeStaysUnavailableUntilRetired) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  const uint32_t process_id = driver_->local_process_id();
  auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kPage;
  source.gpu_id = kGpuId;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = source.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  void *host = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(source.mmap_offset));
  ASSERT_NE(host, MAP_FAILED);
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  auto initial = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
  ASSERT_EQ(initial.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(initial.permit);
  initial.permit.reset();

  const uint64_t page_number = source.va_addr >> rocjitsu::KfdProcess::kPageShift;
  {
    std::unique_lock page_lock(process->page_table_mutex_);
    auto page = process->page_table_.find(page_number);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    page->second.host_extents.front().va_owner = {rocjitsu::KfdProcess::VaOwnerKind::Gem, 17};
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = source.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -EIO);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto allocation = process->allocations_.find(source.handle);
    ASSERT_NE(allocation, process->allocations_.end());
    EXPECT_TRUE(allocation->second.retirement_in_progress);
    EXPECT_TRUE(allocation->second.grants_retired);
    EXPECT_EQ(allocation->second.host_ptr, host);
  }
  auto refused = KfdPreparedProviderTestAccess::admit_private_uc_gtt_copy_source(
      *driver_, process_id, kGpuId, *access, source.va_addr + 64, sizeof(uint32_t));
  EXPECT_EQ(refused.outcome, VmAccessOutcome::Unavailable);
  EXPECT_FALSE(refused.permit);

  {
    std::unique_lock page_lock(process->page_table_mutex_);
    auto page = process->page_table_.find(page_number);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    page->second.host_extents.front().va_owner = {};
  }
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_FALSE(process->allocations_.contains(source.handle));
  }
}

TEST_F(KfdIoctlTest, FreeOfPartiallyMappedBoPreservesAdjacentHostPage) {
  constexpr size_t kPage = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 2 * kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  void *reserved = ::mmap(nullptr, 3 * kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  auto *neighbor = static_cast<uint8_t *>(reserved) + kPage;
  ASSERT_EQ(::mprotect(neighbor, kPage, PROT_READ | PROT_WRITE), 0);
  *neighbor = 0x5a;
  void *mapped = driver_->mmap(reserved, kPage, PROT_READ, MAP_SHARED | MAP_FIXED,
                               static_cast<off_t>(allocation.mmap_offset));
  ASSERT_EQ(mapped, reserved);

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    EXPECT_EQ(page->second.host_extents.front().owner,
              rocjitsu::KfdProcess::HostExtentOwner::Application);
  }

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  unsigned char residency = 0;
  ASSERT_EQ(::mincore(neighbor, kPage, &residency), 0)
      << "FREE must unmap only the BO's actual CPU mapping";
  EXPECT_EQ(*neighbor, 0x5a);
  EXPECT_EQ(::munmap(reserved, 3 * kPage), 0);
}

TEST_F(KfdIoctlTest, AllocationMapFixedRejectsAnotherTrackedCpuView) {
  constexpr size_t kPage = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args first{};
  first.size = kPage;
  first.gpu_id = kGpuId;
  first.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &first), 0);
  kfd_ioctl_alloc_memory_of_gpu_args second = first;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &second), 0);

  void *second_view = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                    static_cast<off_t>(second.mmap_offset));
  ASSERT_NE(second_view, MAP_FAILED);
  *static_cast<uint32_t *>(second_view) = 0x12345678;
  EXPECT_EQ(driver_->mmap(second_view, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(first.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(*static_cast<uint32_t *>(second_view), 0x12345678u);

  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_EQ(process->allocations_.at(second.handle).host_ptr, second_view);
    EXPECT_EQ(process->allocations_.at(first.handle).host_ptr, nullptr);
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page = process->page_table_.find(second.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    EXPECT_EQ(page->second.host_extents.front().host_ptr, second_view);
  }

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = first.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  free.handle = second.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, MunmapWaitsForInFlightFixedAllocationMmap) {
  constexpr size_t kPage = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *initial = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(initial, MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto alias = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kGpuId;
  });
  ASSERT_NE(alias, aliases->end());
  ASSERT_EQ(driver_->munmap(initial, kPage), 0);
  void *fixed = ::mmap(nullptr, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(fixed, MAP_FAILED);
  auto held = driver_->hold_alias_ingress_for_testing(*alias);
  ASSERT_TRUE(held);

  auto pending_map = std::async(std::launch::async, [&] {
    return driver_->mmap(fixed, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         static_cast<off_t>(allocation.mmap_offset));
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(*alias);
    if (closed) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  if (closed) {
    auto pending_unmap =
        std::async(std::launch::async, [&] { return driver_->munmap(fixed, kPage); });
    // Before the fixed mmap publishes, fixed is only an anonymous reservation.
    // It must not be classified as untracked while mmap owns op_mutex_: the
    // interposer's libc fallback would then remove the newly published view.
    EXPECT_EQ(pending_unmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    held->reset();
    if (pending_map.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
        pending_unmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
      std::fputs("fixed mmap or concurrent munmap did not finish after alias permit left\n",
                 stderr);
      std::fflush(stderr);
      std::_Exit(124);
    }
    EXPECT_EQ(pending_map.get(), fixed);
    EXPECT_EQ(pending_unmap.get(), 0);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, nullptr);
      EXPECT_EQ(record.page_table_mapped_bytes, 0u);
    }
  } else {
    held->reset();
    (void)pending_map.get();
  }

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(::munmap(fixed, kPage), 0);
}

TEST_F(KfdIoctlTest, FixedAllocationRemapPublishesDirtyAliasAndRetries) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 48;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *initial =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(initial, MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  auto backing = process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, kPage);
  ASSERT_TRUE(backing.backing);
  backing.backing.bytes()[kDirtyOffset] = std::byte{0x21};
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const auto page_keeps_initial_view = [&] {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    return page != process->page_table_.end() && !page->second.host_extents.empty() &&
           page->second.host_extents.front().host_ptr == initial;
  };
  ASSERT_TRUE(page_keeps_initial_view());
  ASSERT_EQ(initial[kDirtyOffset], 0x21);

  driver_->fail_next_alias_mapping_writeback_for_testing();
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_EQ(initial[kDirtyOffset], 0x21);
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0x21});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));

  driver_->fail_next_alias_mapping_retire_for_testing();
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_EQ(initial[kDirtyOffset], 0xa5);
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));

  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            initial);
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_EQ(initial[kDirtyOffset], 0xa5);
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalCacheableAllocationAllowsViewChangesBeforeFirstGrant) {
  constexpr size_t kPage = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *initial = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(initial, MAP_FAILED);
  *static_cast<uint8_t *>(initial) = 0x5a;
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            initial);
  EXPECT_EQ(*static_cast<uint8_t *>(initial), 0x5a);
  EXPECT_EQ(driver_->munmap(initial, kPage), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, CallerOwnedVramMapAllowsUcButRejectsCacheableWithoutLocalSink) {
  constexpr size_t kPage = 4096;
  alignas(4096) std::array<std::byte, kPage> uncached_pages{};
  alignas(4096) std::array<std::byte, kPage> cacheable_pages{};
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);

  for (const auto &[pages, flags, expected] :
       {std::tuple{uncached_pages.data(), static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED),
                   0},
        std::tuple{cacheable_pages.data(), uint32_t{0}, -EOPNOTSUPP}}) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.va_addr = reinterpret_cast<uint64_t>(pages);
    allocation.size = kPage;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | flags;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), expected);
    EXPECT_EQ(map.n_success, expected == 0 ? 1u : 0u);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_GE(record.backing_fd, 0);
      EXPECT_FALSE(record.local_backing_owner);
      EXPECT_EQ(record.mapped_device_ids.contains(kGpuId), expected == 0);
      EXPECT_EQ(record.admission_generations.contains(kGpuId), expected == 0);
      EXPECT_EQ(record.page_table_mapped_bytes, 0u);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_FALSE(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
    if (expected == 0) {
      kfd_ioctl_unmap_memory_from_gpu_args unmap{};
      unmap.handle = allocation.handle;
      unmap.n_devices = 1;
      unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
      EXPECT_EQ(unmap.n_success, 1u);
    }
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, LocalCacheableFixedRemapPublishesDirtyOwnerL2AndMsc) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::MemorySideCache;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 48;
  constexpr uint32_t kMscLineOffset = MemorySideCache::LINE_SIZE;
  constexpr uint32_t kMscDirtyOffset = kMscLineOffset + 16;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *initial = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(initial, MAP_FAILED);
  *static_cast<uint8_t *>(initial) = 0x5a;
  static_cast<uint8_t *>(initial)[kDirtyOffset] = 0x21;
  static_cast<uint8_t *>(initial)[kMscDirtyOffset] = 0x37;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const uint32_t process_id = driver_->local_process_id();
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  uint64_t generation = 0;
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  ASSERT_GT(soc_->num_iods(), 0u);
  MemorySideCache *msc = soc_->iod(0)->msc();
  ASSERT_NE(msc, nullptr);
  std::array<uint8_t, MemorySideCache::LINE_SIZE> msc_line{};
  std::copy_n(static_cast<uint8_t *>(initial) + kMscLineOffset, msc_line.size(), msc_line.begin());
  msc_line[16] = 0x7b;
  KfdPreparedProviderTestAccess::store_dirty_msc_line(*msc, allocation.va_addr + kMscLineOffset,
                                                      process_id, access->cache_identity(),
                                                      generation, msc_line);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));
  const uint64_t writes = l2->backing_write_transactions();
  const auto page_keeps_initial_view = [&] {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    return page != process->page_table_.end() && !page->second.host_extents.empty() &&
           page->second.host_extents.front().host_ptr == initial;
  };
  ASSERT_TRUE(page_keeps_initial_view());
  uint8_t fd_byte = 0;
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
  ASSERT_EQ(fd_byte, 0x21);
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kMscDirtyOffset), 1);
  ASSERT_EQ(fd_byte, 0x37);

  driver_->fail_next_alias_mapping_writeback_for_testing();
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kDirtyOffset], 0x21);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kMscDirtyOffset], 0x37);
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0x21);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));

  driver_->fail_next_alias_mapping_retire_for_testing();
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kDirtyOffset], 0xa5);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kMscDirtyOffset], 0x7b);
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0xa5);
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kMscDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0x7b);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));

  driver_->fail_next_alias_mapping_after_host_map_for_testing();
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  // The remap has replaced the host view, but the failed publication leaves
  // its GPU PTE absent until the retry completes.
  EXPECT_FALSE(page_keeps_initial_view());
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    EXPECT_EQ(record.host_ptr, initial);
    EXPECT_EQ(record.host_mapping_size, kPage);
    EXPECT_EQ(record.page_table_mapped_bytes, kPage);
  }
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kDirtyOffset], 0xa5);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kMscDirtyOffset], 0x7b);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);

  void *remapped = driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                                 static_cast<off_t>(allocation.mmap_offset));
  EXPECT_EQ(remapped, initial) << errno;
  if (remapped == MAP_FAILED) {
    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = allocation.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    return;
  }
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_EQ(*static_cast<uint8_t *>(initial), 0x5a);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kDirtyOffset], 0xa5);
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0xa5);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kMscDirtyOffset], 0x7b);
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kMscDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0x7b);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  ASSERT_EQ(unmap.n_success, 1u);
  ASSERT_FALSE(page_keeps_initial_view());
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kDirtyOffset], 0xa5);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kMscDirtyOffset], 0x7b);

  // The local backing still owns the CPU view after the last GPU grant retires.
  EXPECT_EQ(driver_->mmap(initial, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            initial);
  EXPECT_TRUE(page_keeps_initial_view());
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kDirtyOffset], 0xa5);
  EXPECT_EQ(static_cast<uint8_t *>(initial)[kMscDirtyOffset], 0x7b);
  EXPECT_EQ(driver_->munmap(initial, kPage), 0);
  EXPECT_FALSE(page_keeps_initial_view());
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, OversizedHostViewIsRejectedBeforeMappingOrGrant) {
  constexpr size_t kPage = 4096;
  constexpr size_t kHostView = 2 * kPage;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kHostView, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  EXPECT_EQ(host, MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    EXPECT_EQ(record.host_ptr, nullptr);
    EXPECT_EQ(record.host_mapping_size, 0u);
    EXPECT_EQ(record.page_table_mapped_bytes, 0u);
    EXPECT_FALSE(record.local_backing_owner);
    EXPECT_TRUE(record.admission_generations.empty());
    EXPECT_TRUE(record.mapped_device_ids.empty());
    struct stat statbuf {};
    ASSERT_EQ(rocjitsu::stat_memory_backing(record.backing_fd, &statbuf), 0);
    EXPECT_EQ(statbuf.st_size, static_cast<off_t>(kPage));
  }
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalCacheableViewChangeWritesBackBeforeRejectingPartialRemap) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr size_t kExtent = 2 * kPage;
  constexpr uint32_t kDirtyOffset = 48;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kExtent;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kExtent, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x21;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  uint64_t generation = 0;
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_bytes);
  const auto expect_original_view = [&] {
    EXPECT_EQ(host[kDirtyOffset], 0x21);
    uint8_t byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fd, &byte, 1, kDirtyOffset), 1);
    EXPECT_EQ(byte, 0x21);
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                             kDirtyOffset));
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, host);
      EXPECT_EQ(record.host_mapping_size, kExtent);
      EXPECT_EQ(record.page_table_mapped_bytes, kExtent);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr, host);
    }
  };
  expect_original_view();

  void *wrong_address = ::mmap(nullptr, kExtent, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(wrong_address, MAP_FAILED);
  // A full view change is permitted once the old alias has been drained and
  // its dirty line reaches the retained backing.
  ASSERT_EQ(driver_->mmap(wrong_address, kExtent, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            wrong_address);
  EXPECT_EQ(host[kDirtyOffset], 0xa5);
  EXPECT_EQ(static_cast<uint8_t *>(wrong_address)[kDirtyOffset], 0xa5);
  uint8_t byte = 0;
  ASSERT_EQ(read_backing_bytes(backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0xa5);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  const auto expect_new_view = [&] {
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, wrong_address);
      EXPECT_EQ(record.host_mapping_size, kExtent);
      EXPECT_EQ(record.page_table_mapped_bytes, kExtent);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr, wrong_address);
    }
  };
  expect_new_view();
  EXPECT_EQ(driver_->mmap(host, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  expect_new_view();

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalCacheableMunmapRetriesBeforeAndAfterWriteback) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 48;
  constexpr uint32_t kCleanOffset = 49;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x21;
  host[kCleanOffset] = 0x42;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_TRUE(record.local_backing_owner);
    EXPECT_FALSE(record.backing_owner);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const auto read_backing = [&](uint32_t offset) {
    uint8_t byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fd, &byte, 1, offset), 1);
    return byte;
  };
  const auto expect_live_view = [&] {
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, host);
      EXPECT_EQ(record.page_table_mapped_bytes, kPage);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr, host);
    }
  };
  EXPECT_EQ(read_backing(kDirtyOffset), 0x21);
  expect_live_view();
  EXPECT_EQ(driver_->munmap(host, 0), -EINVAL);
  EXPECT_EQ(errno, EINVAL);
  expect_live_view();

  driver_->fail_next_alias_mapping_writeback_for_testing();
  EXPECT_EQ(driver_->munmap(host, kPage), -ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(read_backing(kDirtyOffset), 0x21);
  EXPECT_EQ(host[kDirtyOffset], 0x21);
  EXPECT_EQ(host[kCleanOffset], 0x42);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  expect_live_view();
  EXPECT_EQ(driver_->mmap(host, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EAGAIN);

  driver_->fail_next_alias_mapping_retire_for_testing();
  EXPECT_EQ(driver_->munmap(host, kPage), -ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(read_backing(kDirtyOffset), 0xa5);
  EXPECT_EQ(read_backing(kCleanOffset), 0x42);
  EXPECT_EQ(host[kDirtyOffset], 0xa5);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  expect_live_view();

  driver_->fail_next_alias_mapping_after_pte_unmap_for_testing();
  EXPECT_EQ(driver_->munmap(host, kPage), -ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(read_backing(kDirtyOffset), 0xa5);
  EXPECT_EQ(host[kDirtyOffset], 0xa5);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    EXPECT_EQ(record.host_ptr, host);
    EXPECT_EQ(record.host_mapping_size, kPage);
    EXPECT_EQ(record.page_table_mapped_bytes, kPage);
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }

  EXPECT_EQ(driver_->munmap(host, kPage), 0);
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(read_backing(kDirtyOffset), 0xa5);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    EXPECT_EQ(record.host_ptr, nullptr);
    EXPECT_EQ(record.page_table_mapped_bytes, 0u);
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(driver_->mmap(host, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            host);
  EXPECT_EQ(host[kDirtyOffset], 0xa5);
  EXPECT_EQ(host[kCleanOffset], 0x42);
  expect_live_view();

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalCacheableFreeAndCloseAdoptFailedOrdinaryViewChange) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 48;

  for (uint32_t scenario = 0; scenario < 12; ++scenario) {
    const bool fixed_remap = scenario >= 6;
    const bool final_close = (scenario / 3u) % 2u != 0;
    const uint32_t failure_phase = scenario % 3u;
    const uint32_t process_id = driver_->open_process(4243 + scenario);
    ASSERT_NE(process_id, 0u);
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kPage;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    auto *host = static_cast<uint8_t *>(driver_->mmap(process_id, nullptr, kPage,
                                                      PROT_READ | PROT_WRITE, MAP_SHARED,
                                                      static_cast<off_t>(allocation.mmap_offset)));
    ASSERT_NE(host, MAP_FAILED);
    host[kDirtyOffset] = 0x23;
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

    const auto process = driver_->find_process(process_id);
    ASSERT_NE(process, nullptr);
    const auto aliases = process->gpu_local_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
    });
    ASSERT_NE(found, aliases->end());
    const auto alias = *found;
    const auto vmid = soc_->gpu_vm().find_vmid(process_id);
    ASSERT_TRUE(vmid);
    const auto access = soc_->gpu_vm().snapshot(*vmid);
    ASSERT_TRUE(access);
    int backing_fd = -1;
    {
      std::lock_guard lock(process->alloc_mutex_);
      backing_fd = process->allocations_.at(allocation.handle).backing_fd;
    }
    ASSERT_GE(backing_fd, 0);
    const int retained_fd = ::fcntl(backing_fd, F_DUPFD_CLOEXEC, 0);
    ASSERT_GE(retained_fd, 0);
    auto *l2 = soc_->xcd(0)->l2_cache();
    ASSERT_NE(l2, nullptr);
    const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xe7}};
    KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                        access->cache_identity(),
                                                        alias.admission_generation, dirty_bytes);
    const uint64_t writes = l2->backing_write_transactions();
    const auto read_backing = [&] {
      uint8_t byte = 0;
      EXPECT_EQ(read_backing_bytes(retained_fd, &byte, 1, kDirtyOffset), 1);
      return byte;
    };
    ASSERT_EQ(read_backing(), 0x23);

    if (failure_phase == 0) {
      driver_->fail_next_alias_mapping_writeback_for_testing();
    } else if (failure_phase == 1) {
      driver_->fail_next_alias_mapping_retire_for_testing();
    } else if (fixed_remap) {
      driver_->fail_next_alias_mapping_after_host_map_for_testing();
    } else {
      driver_->fail_next_alias_mapping_after_pte_unmap_for_testing();
    }
    if (fixed_remap) {
      EXPECT_EQ(driver_->mmap(process_id, host, kPage, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_FIXED, static_cast<off_t>(allocation.mmap_offset)),
                MAP_FAILED);
      EXPECT_EQ(errno, ENOMEM);
    } else {
      EXPECT_EQ(driver_->munmap(process_id, host, kPage), -ENOMEM);
    }
    EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
    EXPECT_TRUE(process->gpu_alias_grant_current(alias));
    EXPECT_EQ(read_backing(), failure_phase == 0 ? 0x23 : 0xe7);
    EXPECT_EQ(l2->backing_write_transactions(), writes + (failure_phase == 0 ? 0 : 1));
    EXPECT_EQ(host[kDirtyOffset], failure_phase == 0 ? 0x23 : 0xe7);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, host);
      EXPECT_EQ(record.page_table_mapped_bytes, kPage);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_EQ(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift),
          failure_phase != 2);
    }

    if (final_close) {
      ASSERT_EQ(driver_->close(process_id), 0);
      EXPECT_EQ(driver_->find_process(process_id), nullptr);
    } else {
      kfd_ioctl_free_memory_of_gpu_args free{};
      free.handle = allocation.handle;
      ASSERT_EQ(driver_->ioctl(process_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
      EXPECT_EQ(driver_->close(process_id), 0);
    }
    EXPECT_EQ(read_backing(), 0xe7);
    EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
    EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                              kDirtyOffset));
    EXPECT_FALSE(process->gpu_alias_grant_current(alias));
    EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));
    EXPECT_EQ(::close(retained_fd), 0);
  }
}

TEST_F(KfdIoctlTest, LocalCacheableMunmapWaitsForIngressBeforeCpuViewRemoval) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 48;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x31;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    backing_fd = process->allocations_.at(allocation.handle).backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const std::array spans{
      MemoryIngressSpan{allocation.va_addr + kDirtyOffset, sizeof(uint32_t), VmAccessKind::Write}};
  auto held = driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans);
  ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held.permit);

  auto pending = std::async(std::launch::async, [&] { return driver_->munmap(host, kPage); });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(alias);
    if (closed || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (closed) {
    EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans).outcome,
              VmAccessOutcome::Unavailable);
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_TRUE(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
    uint8_t byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fd, &byte, 1, kDirtyOffset), 1);
    EXPECT_EQ(byte, 0x31);
    EXPECT_EQ(host[kDirtyOffset], 0x31);
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                             kDirtyOffset));
    EXPECT_EQ(l2->backing_write_transactions(), writes);
  }

  held.permit.reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("local ordinary munmap did not finish after releasing ingress permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  uint8_t byte = 0;
  ASSERT_EQ(read_backing_bytes(backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalNoncanonicalUnmapWritesBackDirtyOwnerL2BeforeRetirement) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::MemorySideCache;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kFirstDirtyOffset = 48;
  constexpr uint32_t kSecondDirtyOffset = 112;
  constexpr uint32_t kCleanOffset = 49;
  constexpr uint32_t kMscLineOffset = MemorySideCache::LINE_SIZE;
  constexpr uint32_t kMscDirtyOffset = kMscLineOffset + 16;
  constexpr uint32_t kMscCleanOffset = kMscLineOffset + 17;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kFirstDirtyOffset] = 0x21;
  host[kSecondDirtyOffset] = 0x22;
  host[kCleanOffset] = 0x37;
  host[kMscDirtyOffset] = 0x2d;
  host[kMscCleanOffset] = 0x3f;

  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  uint64_t generation = 0;
  int backing_fd = -1;
  void *gpu_backing_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_FALSE(record.backing_owner);
    ASSERT_NE(record.host_ptr, host);
    ASSERT_EQ(record.host_mapping_kind,
              rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking);
    gpu_backing_ptr = record.host_ptr;
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{
      std::pair<uint32_t, uint8_t>{kFirstDirtyOffset, 0xa5},
      std::pair<uint32_t, uint8_t>{kSecondDirtyOffset, 0xc6},
  };
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kFirstDirtyOffset));
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kSecondDirtyOffset));
  ASSERT_GT(soc_->num_iods(), 0u);
  MemorySideCache *msc = soc_->iod(0)->msc();
  ASSERT_NE(msc, nullptr);
  std::array<uint8_t, MemorySideCache::LINE_SIZE> msc_line{};
  std::copy_n(host + kMscLineOffset, msc_line.size(), msc_line.begin());
  msc_line[16] = 0x7b;
  KfdPreparedProviderTestAccess::store_dirty_msc_line(*msc, allocation.va_addr + kMscLineOffset,
                                                      process_id, access->cache_identity(),
                                                      generation, msc_line);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));
  const uint64_t writes = l2->backing_write_transactions();
  std::array<uint8_t, L2Cache::LINE_SIZE> fd_bytes{};
  ASSERT_EQ(read_backing_bytes(backing_fd, fd_bytes.data(), fd_bytes.size(), 0),
            static_cast<ssize_t>(fd_bytes.size()));
  EXPECT_EQ(fd_bytes[kFirstDirtyOffset], 0x21);
  EXPECT_EQ(fd_bytes[kSecondDirtyOffset], 0x22);
  EXPECT_EQ(fd_bytes[kCleanOffset], 0x37);
  std::array<uint8_t, 2> msc_fd_bytes{};
  ASSERT_EQ(
      read_backing_bytes(backing_fd, msc_fd_bytes.data(), msc_fd_bytes.size(), kMscDirtyOffset),
      static_cast<ssize_t>(msc_fd_bytes.size()));
  EXPECT_EQ(msc_fd_bytes, (std::array<uint8_t, 2>{0x2d, 0x3f}));
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::RW);
    ASSERT_FALSE(page->second.host_extents.empty());
    EXPECT_EQ(page->second.host_extents.front().host_ptr, gpu_backing_ptr);
  }

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  ASSERT_EQ(read_backing_bytes(backing_fd, fd_bytes.data(), fd_bytes.size(), 0),
            static_cast<ssize_t>(fd_bytes.size()));
  EXPECT_EQ(fd_bytes[kFirstDirtyOffset], 0xa5);
  EXPECT_EQ(fd_bytes[kSecondDirtyOffset], 0xc6);
  EXPECT_EQ(fd_bytes[kCleanOffset], 0x37);
  ASSERT_EQ(
      read_backing_bytes(backing_fd, msc_fd_bytes.data(), msc_fd_bytes.size(), kMscDirtyOffset),
      static_cast<ssize_t>(msc_fd_bytes.size()));
  EXPECT_EQ(msc_fd_bytes, (std::array<uint8_t, 2>{0x7b, 0x3f}));
  EXPECT_EQ(host[kFirstDirtyOffset], 0xa5);
  EXPECT_EQ(host[kSecondDirtyOffset], 0xc6);
  EXPECT_EQ(host[kCleanOffset], 0x37);
  EXPECT_EQ(host[kMscDirtyOffset], 0x7b);
  EXPECT_EQ(host[kMscCleanOffset], 0x3f);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 2);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kFirstDirtyOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kSecondDirtyOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    EXPECT_EQ(record.host_ptr, gpu_backing_ptr);
    EXPECT_EQ(record.backing_fd, backing_fd);
    EXPECT_TRUE(record.mapped_device_ids.empty());
    EXPECT_TRUE(record.admission_generations.empty());
    EXPECT_EQ(record.page_table_mapped_bytes, 0u);
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }

  l2->invalidate_all();
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalNoncanonicalUnmapRetriesBeforeAndAfterWriteback) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 56;
  constexpr uint32_t kCleanOffset = 57;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x31;
  host[kCleanOffset] = 0x42;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  uint64_t generation = 0;
  int backing_fd = -1;
  void *gpu_backing_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_FALSE(record.backing_owner);
    ASSERT_NE(record.host_ptr, host);
    ASSERT_EQ(record.host_mapping_kind,
              rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking);
    gpu_backing_ptr = record.host_ptr;
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xb5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const auto expect_retained_grant_and_view = [&] {
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, gpu_backing_ptr);
      EXPECT_EQ(record.backing_fd, backing_fd);
      EXPECT_TRUE(record.mapped_device_ids.contains(kGpuId));
      EXPECT_EQ(record.admission_generations.at(kGpuId), generation);
      EXPECT_EQ(record.page_table_mapped_bytes, kPage);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      EXPECT_EQ(page->second.mtype, Mtype::RW);
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr, gpu_backing_ptr);
    }
  };
  const auto read_backing_byte = [&] {
    uint8_t byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fd, &byte, 1, kDirtyOffset), 1);
    return byte;
  };
  ASSERT_EQ(read_backing_byte(), 0x31);
  expect_retained_grant_and_view();

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  driver_->fail_next_local_unmap_writeback_for_testing();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_EQ(read_backing_byte(), 0x31);
  EXPECT_EQ(host[kDirtyOffset], 0x31);
  EXPECT_EQ(host[kCleanOffset], 0x42);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  EXPECT_EQ(KfdPreparedProviderTestAccess::line_generation(*l2, allocation.va_addr, process_id),
            generation);
  expect_retained_grant_and_view();

  ASSERT_TRUE(KfdPreparedProviderTestAccess::set_line_generation(*l2, allocation.va_addr,
                                                                 process_id, generation + 1));
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EIO);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_EQ(read_backing_byte(), 0x31);
  EXPECT_EQ(host[kDirtyOffset], 0x31);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  expect_retained_grant_and_view();
  ASSERT_TRUE(KfdPreparedProviderTestAccess::set_line_generation(*l2, allocation.va_addr,
                                                                 process_id, generation));

  driver_->fail_next_local_unmap_retire_for_testing();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_EQ(read_backing_byte(), 0xb5);
  EXPECT_EQ(host[kDirtyOffset], 0xb5);
  EXPECT_EQ(host[kCleanOffset], 0x42);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::line_clean_or_invalid(*l2, allocation.va_addr, process_id));
  expect_retained_grant_and_view();

  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(read_backing_byte(), 0xb5);
  EXPECT_EQ(host[kDirtyOffset], 0xb5);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalNoncanonicalUnmapWaitsForIngressBeforeWritebackAndRetirement) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 60;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x27;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kGpuId;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    backing_fd = process->allocations_.at(allocation.handle).backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();

  const uint64_t code_va = allocation.va_addr - kPage;
  alignas(4096) std::array<uint32_t, kPage / sizeof(uint32_t)> code{};
  code[0] = 0xC0420080u; // s_store_dword s2, s[0:1], 0x0
  code[1] = 0;
  code[2] = 0xBF800000u;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kPage;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(code_va, code.data(), kPage, rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id);
  wave->set_address_space(*vmid);
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(allocation.va_addr + kDirtyOffset));
  cu->write_sgpr(wave->sgpr_alloc().base + 1,
                 static_cast<uint32_t>((allocation.va_addr + kDirtyOffset) >> 32));
  cu->write_sgpr(wave->sgpr_alloc().base + 2, 0x12345678u);

  const std::array spans{
      MemoryIngressSpan{allocation.va_addr + kDirtyOffset, sizeof(uint32_t), VmAccessKind::Write}};
  auto held = driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans);
  ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held.permit);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  auto pending = std::async(
      std::launch::async, [&] { return driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap); });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(alias);
    if (closed || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (closed) {
    EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans).outcome,
              VmAccessOutcome::Unavailable);
    cu->step();
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_TRUE(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
    uint8_t fd_byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
    EXPECT_EQ(fd_byte, 0x27);
    EXPECT_EQ(host[kDirtyOffset], 0x27);
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                             kDirtyOffset));
    EXPECT_EQ(l2->backing_write_transactions(), writes);
  }

  held.permit.reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("local UNMAP did not finish after releasing ingress permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  uint8_t fd_byte = 0;
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0x9a);
  EXPECT_EQ(host[kDirtyOffset], 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  process->unmap_pages(code_va, kPage);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, LocalNoncanonicalFreePublishesDirtyOwnerL2BeforeBackingRelease) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 64;
  constexpr uint32_t kCleanOffset = 65;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x11;
  host[kCleanOffset] = 0x2b;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  uint64_t generation = 0;
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_FALSE(record.backing_owner);
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  const int retained_fd = ::fcntl(backing_fd, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(retained_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xd4}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  std::array<uint8_t, 2> fd_bytes{};
  ASSERT_EQ(read_backing_bytes(retained_fd, fd_bytes.data(), fd_bytes.size(), kDirtyOffset),
            static_cast<ssize_t>(fd_bytes.size()));
  EXPECT_EQ(fd_bytes, (std::array<uint8_t, 2>{0x11, 0x2b}));

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  ASSERT_EQ(read_backing_bytes(retained_fd, fd_bytes.data(), fd_bytes.size(), kDirtyOffset),
            static_cast<ssize_t>(fd_bytes.size()));
  EXPECT_EQ(fd_bytes, (std::array<uint8_t, 2>{0xd4, 0x2b}));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_FALSE(process->allocations_.contains(allocation.handle));
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(::close(retained_fd), 0);
}

TEST_F(KfdIoctlTest, LocalNoncanonicalFreeAdoptsFailedUnmapWriteback) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 72;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x23;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  uint64_t generation = 0;
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  const int retained_fd = ::fcntl(backing_fd, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(retained_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xe7}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  driver_->fail_next_local_unmap_writeback_for_testing();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_EQ(host[kDirtyOffset], 0x23);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  uint8_t fd_byte = 0;
  ASSERT_EQ(read_backing_bytes(retained_fd, &fd_byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0xe7);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_FALSE(process->allocations_.contains(allocation.handle));
  }
  EXPECT_EQ(::close(retained_fd), 0);
}

TEST_F(KfdIoctlTest, LocalNoncanonicalClosePublishesDirtyOwnerL2BeforeBackingRelease) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 80;
  constexpr uint32_t kCleanOffset = 81;
  const uint32_t closing_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(closing_id, 0u);
  const auto process = driver_->find_process(closing_id);
  ASSERT_NE(process, nullptr);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(closing_id, nullptr, kPage, PROT_READ | PROT_WRITE,
                                           MAP_SHARED, static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x41;
  host[kCleanOffset] = 0x52;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto vmid = soc_->gpu_vm().find_vmid(closing_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  uint64_t generation = 0;
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_FALSE(record.backing_owner);
    generation = record.admission_generations.at(kGpuId);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  const int retained_fd = ::fcntl(backing_fd, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(retained_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xf6}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, closing_id, access->cache_identity(), generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  std::array<uint8_t, 2> fd_bytes{};
  ASSERT_EQ(read_backing_bytes(retained_fd, fd_bytes.data(), fd_bytes.size(), kDirtyOffset),
            static_cast<ssize_t>(fd_bytes.size()));
  EXPECT_EQ(fd_bytes, (std::array<uint8_t, 2>{0x41, 0x52}));
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);

  ASSERT_EQ(driver_->close(closing_id), 0);
  EXPECT_EQ(driver_->find_process(closing_id), nullptr);
  ASSERT_EQ(read_backing_bytes(retained_fd, fd_bytes.data(), fd_bytes.size(), kDirtyOffset),
            static_cast<ssize_t>(fd_bytes.size()));
  EXPECT_EQ(fd_bytes, (std::array<uint8_t, 2>{0xf6, 0x52}));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, closing_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_TRUE(process->allocations_.empty());
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(::close(retained_fd), 0);
}

TEST_F(KfdIoctlTest, FixedVramCpuViewSharesBytesWithIndependentGpuMapping) {
  using namespace rocjitsu::amdgpu;
  constexpr size_t kPage = 4096;
  auto *cpu =
      static_cast<uint8_t *>(::mmap(nullptr, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(cpu, MAP_FAILED);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(cpu);
  alloc.size = kPage;
  alloc.gpu_id = kGpuId;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  const auto map_cpu = [&] {
    return driver_->mmap(cpu, kPage, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED,
                         static_cast<off_t>(alloc.mmap_offset));
  };
  ASSERT_EQ(map_cpu(), cpu);
  uint32_t id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = alloc.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process_id = driver_->local_process_id();
  const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  const auto check_views = [&] {
    const std::array spans{MemoryIngressSpan{alloc.va_addr, 4, VmAccessKind::Write}};
    ASSERT_EQ(::mprotect(cpu, kPage, PROT_READ), 0);
    auto admitted = driver_->admit_gpu_alias_ingress(process_id, id, *access, spans);
    ASSERT_EQ(admitted.outcome, VmAccessOutcome::Complete);
    std::array value{std::byte{0x79}};
    size_t progress = 0;
    VmTransferToken token;
    EXPECT_EQ(access->write(alloc.va_addr, value, progress, token), VmAccessOutcome::Complete);
    EXPECT_EQ(cpu[0], 0x79u);
    ASSERT_EQ(::mprotect(cpu, kPage, PROT_READ | PROT_WRITE), 0);
    cpu[0] = 0x31;
    std::array<std::byte, 1> observed{};
    progress = 0;
    EXPECT_EQ(access->read(alloc.va_addr, observed, progress, token), VmAccessOutcome::Complete);
    EXPECT_EQ(observed[0], std::byte{0x31});
  };
  check_views();
  ASSERT_EQ(map_cpu(), cpu);
  check_views();
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = alloc.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(::munmap(cpu, kPage), 0);
}

TEST_F(KfdIoctlTest, LocalAliasAdmissionRechecksBackingAfterProtectionAndPteChanges) {
  using namespace rocjitsu::amdgpu;
  constexpr size_t kPage = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 3 * kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, allocation.size, PROT_READ | PROT_WRITE,
                                           MAP_SHARED, static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot_pinned(*vmid);
  ASSERT_TRUE(access);
  const auto admit = [&](uint64_t offset, VmAccessKind kind) {
    const std::array spans{MemoryIngressSpan{allocation.va_addr + offset, 4, kind}};
    return driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans).outcome;
  };
  using Owner = LegacyHostExtentOwner;
  ASSERT_EQ(process->unmap_pages(allocation.va_addr, allocation.size),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  ASSERT_EQ(
      process->map_pages(allocation.va_addr, host, allocation.size, Mtype::RW, Owner::Application),
      rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  EXPECT_EQ(access->query_access(allocation.va_addr, 64, VmAccessKind::Read),
            VmAccessOutcome::Complete);
  EXPECT_EQ(admit(0, VmAccessKind::Read), VmAccessOutcome::Complete);
  EXPECT_EQ(admit(0, VmAccessKind::Write), VmAccessOutcome::Complete);
  const std::array wide{
      MemoryIngressSpan{allocation.va_addr, allocation.size, VmAccessKind::Write}};
  const auto wide_write = [&] {
    return driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, wide).outcome;
  };
  EXPECT_EQ(wide_write(), VmAccessOutcome::Complete);
  ASSERT_EQ(::mprotect(host + kPage, kPage, PROT_READ), 0);
  EXPECT_EQ(wide_write(), VmAccessOutcome::Unavailable);
  EXPECT_EQ(admit(2 * kPage, VmAccessKind::Write), VmAccessOutcome::Complete);
  ASSERT_EQ(::mprotect(host + kPage, kPage, PROT_READ | PROT_WRITE), 0);
  EXPECT_EQ(wide_write(), VmAccessOutcome::Complete);
  ASSERT_EQ(::mprotect(host, kPage, PROT_READ), 0);
  EXPECT_EQ(admit(0, VmAccessKind::Write), VmAccessOutcome::Unavailable);
  ASSERT_EQ(::mprotect(host, kPage, PROT_READ | PROT_WRITE), 0);
  EXPECT_EQ(admit(0, VmAccessKind::Write), VmAccessOutcome::Complete);
  ASSERT_EQ(process->unmap_pages(allocation.va_addr + 8, 4),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  EXPECT_EQ(access->query_access(allocation.va_addr, 64, VmAccessKind::Read),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(admit(8, VmAccessKind::Read), VmAccessOutcome::Unavailable);
  EXPECT_EQ(admit(12, VmAccessKind::Read), VmAccessOutcome::Complete);
  ASSERT_EQ(process->map_pages(allocation.va_addr + 8, static_cast<uint8_t *>(host) + 8, 4,
                               Mtype::RW, Owner::Application),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  EXPECT_EQ(admit(8, VmAccessKind::Read), VmAccessOutcome::Complete);
}

TEST_F(KfdIoctlTest, LocalAliasBindingFollowsPinsOfTheSameLiveGeneration) {
  using namespace rocjitsu::amdgpu;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *host = driver_->mmap(nullptr, allocation.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(host, MAP_FAILED);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t pid = driver_->local_process_id();
  auto &vm = soc_->gpu_vm();
  const auto handle = vm.find_vmid(pid);
  ASSERT_TRUE(handle);
  const std::array spans{MemoryIngressSpan{allocation.va_addr, 4, VmAccessKind::Write}};
  const auto admit = [&](const GpuVmAccess &pin) {
    return driver_->admit_gpu_alias_ingress(pid, kGpuId, pin, spans);
  };
  const GpuVmAccessBatchGuard batch;
  const auto first = vm.snapshot_pinned(*handle);
  const auto second = vm.snapshot_pinned(*handle);
  ASSERT_TRUE(first && second);
  ASSERT_NE(first->cache_identity(), second->cache_identity());
  for (const auto *pin : {&*first, &*second, &*first}) {
    const auto admission = admit(*pin);
    EXPECT_EQ(admission.outcome, VmAccessOutcome::Complete);
    EXPECT_TRUE(admission.permit);
  }
  EXPECT_EQ(driver_->admit_gpu_alias_ingress(pid, kGpuId + 1, *second, spans).outcome,
            VmAccessOutcome::Faulted);
  ASSERT_TRUE(vm.invalidate(*handle));
  const auto replacement = vm.snapshot_pinned(*handle);
  ASSERT_TRUE(replacement);
  EXPECT_EQ(admit(*second).outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(admit(*replacement).outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(admit(*first).outcome, VmAccessOutcome::Revoked);

  const auto closing = vm.snapshot_pinned(*handle);
  ASSERT_TRUE(closing);
  ASSERT_EQ(driver_->close(), 0);
  EXPECT_EQ(admit(*closing).outcome, VmAccessOutcome::Revoked);
  ASSERT_GE(driver_->open(), 0);
  EXPECT_EQ(admit(*closing).outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(driver_->admit_gpu_alias_ingress(driver_->local_process_id(), kGpuId, *closing, spans)
                .outcome,
            VmAccessOutcome::Revoked);
}

TEST_F(KfdIoctlTest, LocalCacheableVramSdmaWriteCompletesBeforeAliasRetirement) {
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kOffset = 64;
  constexpr uint32_t kValue = 0xabcdef01u;
  alignas(4096) std::array<uint32_t, kPage / sizeof(uint32_t)> ring{};
  alignas(4096) std::array<uint64_t, kPage / sizeof(uint64_t)> pointers{};

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, aliases->end());
  const auto local = *found;
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto pinned = soc_->gpu_vm().snapshot_pinned(*vmid);
  ASSERT_TRUE(pinned);
  const std::array spans{
      MemoryIngressSpan{allocation.va_addr + kOffset, sizeof(uint32_t), VmAccessKind::Write}};
  auto admitted = driver_->admit_gpu_alias_ingress(process_id, kGpuId, *pinned, spans);
  ASSERT_EQ(admitted.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(admitted.permit);
  admitted.permit.reset();

  const auto map_system_page = [&](void *page) {
    const uint64_t address = reinterpret_cast<uint64_t>(page);
    {
      std::lock_guard lock(process->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation control{};
      control.gpu_va = address;
      control.size = kPage;
      control.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      control.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      control.handle = process->next_handle_++;
      control.admission_generations[kGpuId] = process->next_gpu_admission_generation_locked();
      process->allocations_[control.handle] = control;
      process->publish_gpu_grants_locked();
    }
    process->map_pages(address, page, kPage, Mtype::UC,
                       rocjitsu::KfdProcess::HostExtentOwner::Driver);
  };
  map_system_page(ring.data());
  map_system_page(pointers.data());

  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kGpuId));
  void *doorbell_page =
      driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED, doorbell_offset);
  ASSERT_NE(doorbell_page, MAP_FAILED);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = kPage;
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<std::byte *>(doorbell_page) +
                                                queue.doorbell_offset % kPage);
  ring[0] = 2; // SDMA_OP_WRITE, linear form.
  ring[1] = static_cast<uint32_t>(allocation.va_addr + kOffset);
  ring[2] = static_cast<uint32_t>((allocation.va_addr + kOffset) >> 32);
  ring[3] = 0; // One DWORD.
  ring[4] = kValue;
  constexpr uint64_t kProducer = 5 * sizeof(uint32_t);
  std::atomic_ref<uint64_t>(pointers[1]).store(kProducer, std::memory_order_release);
  std::atomic_ref<uint64_t>(*doorbell).store(kProducer, std::memory_order_release);
  auto &scheduler = soc_->sdma_queue_scheduler();
  ASSERT_TRUE(scheduler.synchronize_host_queue_for_test(process_id, queue.queue_id));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), kProducer);
  uint32_t observed = 0;
  std::memcpy(&observed, host + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kValue);
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    backing_fd = process->allocations_.at(allocation.handle).backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  ASSERT_EQ(read_backing_bytes(backing_fd, &observed, sizeof(observed), kOffset),
            static_cast<ssize_t>(sizeof(observed)));
  EXPECT_EQ(observed, kValue);
  EXPECT_TRUE(process->gpu_alias_grant_current(local));

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_FALSE(process->gpu_alias_grant_current(local));
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  process->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kPage);
  process->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kPage);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

} // namespace rocjitsu::kfd_test
