// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_peer_test_util.h"

#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "simdojo/sim/simulation.h"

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
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <shared_mutex>
#include <span>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::kfd_test {

TEST_F(KfdPeerBindingTest, ProductionProviderPublishesTwoDirtyPeerRunsBeforeFabricRead) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kFirstDirtyOffset = 65;
  constexpr uint32_t kSecondDirtyOffset = 112;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_EQ(allocation.va_addr % rocjitsu::amdgpu::L2Cache::LINE_SIZE, 0u);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  for (uint32_t gpu_id : {kOwner, kRequester}) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0) << gpu_id;
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto alias = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kRequester;
  });
  ASSERT_NE(alias, aliases->end());
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  const auto full_grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr,
                                                          rocjitsu::amdgpu::L2Cache::LINE_SIZE);
  ASSERT_TRUE(full_grant.admission.allowed);
  ASSERT_TRUE(full_grant.backing);
  full_grant.backing.bytes()[kFirstDirtyOffset] = std::byte{0x11};
  full_grant.backing.bytes()[kSecondDirtyOffset] = std::byte{0x22};
  auto *requester_l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(requester_l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kFirstDirtyOffset, 0x5a},
                               std::pair<uint32_t, uint8_t>{kSecondDirtyOffset, 0x6b}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*requester_l2, allocation.va_addr,
                                                      process_id_, access->cache_identity(),
                                                      alias->admission_generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, allocation.va_addr,
                                                           process_id_, kFirstDirtyOffset));
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, allocation.va_addr,
                                                           process_id_, kSecondDirtyOffset));
  const uint64_t epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  // A strided load must leave both dirty runs for the fabric read to publish.
  std::array<std::byte, 8> rows;
  rows.fill(std::byte{0xcc});
  EXPECT_EQ(access->try_read_strided({allocation.va_addr + kFirstDirtyOffset,
                                      kSecondDirtyOffset - kFirstDirtyOffset, 4, 4},
                                     rows),
            0u);
  EXPECT_TRUE(std::ranges::all_of(rows, [](std::byte value) { return value == std::byte{0xcc}; }));
  EXPECT_EQ(full_grant.backing.bytes()[kFirstDirtyOffset], std::byte{0x11});
  EXPECT_EQ(full_grant.backing.bytes()[kSecondDirtyOffset], std::byte{0x22});
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);

  auto effect_backing =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr + kFirstDirtyOffset, 1)
          .backing.retain_backing_range();
  ASSERT_TRUE(effect_backing.storage);
  auto read = machine_->peer_memory_fabric()->prepare_read(
      kRequester, kOwner, std::move(effect_backing), access->retain_effect_gate());
  ASSERT_TRUE(read);
  read.operation->submit();
  std::array<std::byte, 1> result{};
  VmAccessOutcome outcome = VmAccessOutcome::Unavailable;
  for (int step = 0; step < 8 && outcome == VmAccessOutcome::Unavailable; ++step) {
    ASSERT_TRUE(engine_.step());
    outcome = read.operation->poll(result);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(result[0], std::byte{0x5a});
  EXPECT_EQ(full_grant.backing.bytes()[kFirstDirtyOffset], std::byte{0x5a});
  EXPECT_EQ(full_grant.backing.bytes()[kSecondDirtyOffset], std::byte{0x6b});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, allocation.va_addr,
                                                            process_id_, kFirstDirtyOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, allocation.va_addr,
                                                            process_id_, kSecondDirtyOffset));
  EXPECT_GT(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);
}

TEST_F(KfdPeerBindingTest, QueuedPeerWriteRejectsRetiredAndReboundRequesterGrant) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 32;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner = kOwner;
  kfd_ioctl_map_memory_to_gpu_args owner_map{};
  owner_map.handle = allocation.handle;
  owner_map.n_devices = 1;
  owner_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &owner_map), 0);
  uint32_t requester = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  const auto ordinary = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  ASSERT_TRUE(ordinary);
  EXPECT_NE(access->cache_identity(), ordinary->cache_identity());
  auto backing =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(backing);
  backing.bytes()[0] = std::byte{0x12};
  const std::array<std::byte, 4> payload{std::byte{0x61}, std::byte{0x62}, std::byte{0x63},
                                         std::byte{0x64}};
  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  EXPECT_EQ(access->write(allocation.va_addr + kOffset, payload, progress, token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  VmAccessOutcome outcome = VmAccessOutcome::Unavailable;
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(allocation.va_addr + kOffset, payload, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(progress, 0u);
  EXPECT_EQ(backing.bytes()[0], std::byte{0x12});
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);
}

TEST_F(KfdPeerBindingTest, QueuedPeerReadRejectsIncompleteRequesterHostExtent) {
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 96;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  for (uint32_t gpu_id : {kOwner, kRequester}) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  auto backing =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(backing);
  const std::array<std::byte, 4> payload{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                         std::byte{0x44}};
  std::ranges::copy(payload, backing.bytes().begin());
  std::array<std::byte, 4> result{std::byte{0xa5}, std::byte{0xa5}, std::byte{0xa5},
                                  std::byte{0xa5}};
  const auto unchanged_result = result;
  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  ASSERT_EQ(access->read(allocation.va_addr + kOffset, result, progress, token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());
  EXPECT_EQ(progress, 0u);

  // Leave the raw grant and page-table entry present, but remove two host
  // bytes from the queued read before the fabric owner admits its effect.
  ASSERT_EQ(process->unmap_pages(allocation.va_addr + kOffset + 1, 2),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(process->page_table_.contains((allocation.va_addr + kOffset) / kBytes));
  }
  EXPECT_TRUE(process->gpu_access_grant(kRequester, allocation.va_addr + kOffset, 4).allowed);
  EXPECT_EQ(access->classify_data_route(allocation.va_addr + kOffset, 4, VmAccessKind::Read,
                                        /*report_fault=*/false),
            VmDataRoute::Deferred);
  EXPECT_TRUE(process->gpu_peer_backing_grant(kRequester, allocation.va_addr + kOffset, 4).backing);

  VmAccessOutcome outcome = VmAccessOutcome::Unavailable;
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->read(allocation.va_addr + kOffset, result, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(progress, 0u);
  EXPECT_EQ(result, unchanged_result);
  EXPECT_TRUE(std::ranges::equal(backing.bytes(), payload));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 1u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);
}

TEST_F(KfdPeerBindingTest, AdmittedPeerWriteDrainsBeforeRequesterUnmap) {
  using namespace std::chrono_literals;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 48;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_gpu = kOwner;
  kfd_ioctl_map_memory_to_gpu_args owner_map{};
  owner_map.handle = allocation.handle;
  owner_map.n_devices = 1;
  owner_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_gpu);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &owner_map), 0);
  uint32_t requester = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  auto backing =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(backing);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  const std::array<std::byte, 4> payload{std::byte{0x75}, std::byte{0x76}, std::byte{0x77},
                                         std::byte{0x78}};
  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  EXPECT_EQ(access->write(allocation.va_addr + kOffset, payload, progress, token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());

  std::promise<void> entered;
  auto entered_future = entered.get_future();
  std::promise<void> release;
  auto release_future = release.get_future().share();
  auto *endpoint = machine_->peer_memory_fabric();
  endpoint->set_effect_probe_for_testing([&] {
    entered.set_value();
    release_future.wait();
  });
  auto owner = std::async(std::launch::async, [&] { return engine_.step(); });
  if (entered_future.wait_for(5s) != std::future_status::ready) {
    release.set_value();
    owner.wait();
    FAIL() << "peer owner did not admit the effect";
  }
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester);
  auto retiring = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  });
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!driver_->alias_ingress_closed_for_testing(alias) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(retiring.wait_for(20ms), std::future_status::timeout);
  EXPECT_EQ(backing.bytes()[0], std::byte{0});
  release.set_value();
  EXPECT_TRUE(owner.get());
  endpoint->set_effect_probe_for_testing({});
  for (int attempt = 0; attempt < 8 && retiring.wait_for(0ms) != std::future_status::ready;
       ++attempt) {
    ASSERT_TRUE(engine_.step());
  }
  EXPECT_EQ(retiring.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(retiring.get(), 0);
  EXPECT_EQ(access->write(allocation.va_addr + kOffset, payload, progress, token),
            VmAccessOutcome::Complete);
  EXPECT_EQ(progress, payload.size());
  EXPECT_EQ(backing.bytes()[0], payload[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, 1u);
}

TEST_F(KfdPeerBindingTest, ImportedPeerRemainsLiveAfterExporterFreeAndClose) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 64;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner = kOwner;
  kfd_ioctl_map_memory_to_gpu_args owner_map{};
  owner_map.handle = allocation.handle;
  owner_map.n_devices = 1;
  owner_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &owner_map), 0);
  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  uint32_t requester = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = imported.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  auto backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(backing);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  ASSERT_EQ(driver_->close(process_id_), 0);
  process_id_ = 0;
  const std::array<std::byte, 4> payload{std::byte{0x31}, std::byte{0x32}, std::byte{0x33},
                                         std::byte{0x34}};
  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome = access->write(imported.va_addr + kOffset, payload, progress, token);
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(imported.va_addr + kOffset, payload, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, payload.size());
  EXPECT_EQ(backing.bytes()[0], payload[0]);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 1u);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, UnmapPreservesUnrelatedDirtyCanonicalLine) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kSelectedByte = 16;
  constexpr uint32_t kOtherByte = 40;
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  for (auto &allocation : allocations) {
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kOwner;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    uint32_t requester_id = kRequester;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto alias_for = [&](const auto &allocation) {
    return std::ranges::find_if(*aliases, [&](const auto &candidate) {
      return candidate.gpu_id == kRequester && candidate.gpu_va == allocation.va_addr;
    });
  };
  const auto selected_alias = alias_for(allocations[0]);
  const auto other_alias = alias_for(allocations[1]);
  ASSERT_NE(selected_alias, aliases->end());
  ASSERT_NE(other_alias, aliases->end());
  ASSERT_NE(selected_alias->backing_id, other_alias->backing_id);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto selected =
      process->gpu_peer_backing_grant(kRequester, allocations[0].va_addr, L2Cache::LINE_SIZE);
  auto other =
      process->gpu_peer_backing_grant(kRequester, allocations[1].va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(selected.backing);
  ASSERT_TRUE(other.backing);
  selected.backing.bytes()[kSelectedByte] = std::byte{0x11};
  other.backing.bytes()[kOtherByte] = std::byte{0x22};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array selected_dirty{std::pair<uint32_t, uint8_t>{kSelectedByte, 0xa1}};
  const std::array other_dirty{std::pair<uint32_t, uint8_t>{kOtherByte, 0xb2}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocations[0].va_addr, process_id_, access->cache_identity(),
      selected_alias->admission_generation, selected_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocations[1].va_addr, process_id_, access->cache_identity(),
      other_alias->admission_generation, other_dirty);
  const uint64_t epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const uint64_t writes = l2->backing_write_transactions();

  uint32_t requester_id = kRequester;
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocations[0].handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(selected.backing.bytes()[kSelectedByte], std::byte{0xa1});
  EXPECT_EQ(other.backing.bytes()[kOtherByte], std::byte{0x22});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocations[0].va_addr,
                                                            process_id_, kSelectedByte));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocations[1].va_addr, process_id_,
                                                           kOtherByte));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);

  unmap.handle = allocations[1].handle;
  unmap.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(other.backing.bytes()[kOtherByte], std::byte{0xb2});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocations[1].va_addr,
                                                            process_id_, kOtherByte));
}

TEST_F(KfdPeerBindingTest, LocalOnlyRetirementLeavesOtherGpuDirtyResidencyUntouched) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 64;
  const std::array gpu_ids{kOwner, kOwner, kRequester};
  const std::array initial_bytes{uint8_t{0x11}, uint8_t{0x22}, uint8_t{0x33}};
  const std::array dirty_bytes{uint8_t{0xa1}, uint8_t{0xa2}, uint8_t{0xb3}};
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 3> allocations{};
  std::array<uint8_t *, 3> hosts{};
  std::array<int, 3> retained_fds{};

  for (size_t i = 0; i < allocations.size(); ++i) {
    auto &allocation = allocations[i];
    allocation.size = kBytes;
    allocation.gpu_id = gpu_ids[i];
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    hosts[i] = static_cast<uint8_t *>(driver_->mmap(process_id_, nullptr, kBytes,
                                                    PROT_READ | PROT_WRITE, MAP_SHARED,
                                                    static_cast<off_t>(allocation.mmap_offset)));
    ASSERT_NE(hosts[i], MAP_FAILED);
    hosts[i][kDirtyOffset] = initial_bytes[i];
    uint32_t gpu_id = gpu_ids[i];
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto alias_for = [&](size_t index) {
    return std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocations[index].va_addr && alias.gpu_id == gpu_ids[index];
    });
  };
  const auto first = alias_for(0);
  const auto second = alias_for(1);
  const auto other = alias_for(2);
  ASSERT_NE(first, aliases->end());
  ASSERT_NE(second, aliases->end());
  ASSERT_NE(other, aliases->end());
  const auto first_alias = *first;
  const auto second_alias = *second;
  const auto other_alias = *other;
  for (size_t i = 0; i < allocations.size(); ++i) {
    int fd = -1;
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocations[i].handle);
      ASSERT_TRUE(record.local_backing_owner);
      EXPECT_FALSE(record.backing_owner);
      fd = record.backing_fd;
    }
    ASSERT_GE(fd, 0);
    retained_fds[i] = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
    ASSERT_GE(retained_fds[i], 0);
  }
  const auto owner_vmid = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  const auto other_vmid = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_vmid);
  ASSERT_TRUE(other_vmid);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_vmid);
  const auto other_access = machine_->soc(0)->gpu_vm().snapshot(*other_vmid);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(other_access);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  auto *other_l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_NE(other_l2, nullptr);
  for (size_t i : {size_t{0}, size_t{2}}) {
    auto *l2 = i < 2 ? owner_l2 : other_l2;
    const auto &access = i < 2 ? owner_access : other_access;
    const auto &alias = i == 0 ? first_alias : other_alias;
    const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, dirty_bytes[i]}};
    KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocations[i].va_addr, process_id_,
                                                        access->cache_identity(),
                                                        alias.admission_generation, dirty);
  }
  const uint64_t owner_writes = owner_l2->backing_write_transactions();
  const uint64_t other_writes = other_l2->backing_write_transactions();
  const uint64_t other_epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const auto read_byte = [&](size_t index) {
    uint8_t byte = 0;
    EXPECT_EQ(read_backing_bytes(retained_fds[index], &byte, 1, kDirtyOffset), 1);
    return byte;
  };
  const auto expect_other_unchanged = [&] {
    EXPECT_EQ(read_byte(2), initial_bytes[2]);
    EXPECT_EQ(hosts[2][kDirtyOffset], initial_bytes[2]);
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*other_l2, allocations[2].va_addr,
                                                             process_id_, kDirtyOffset));
    EXPECT_EQ(other_l2->backing_write_transactions(), other_writes);
    EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), other_epoch);
    EXPECT_TRUE(process->gpu_alias_grant_current(other_alias));
    EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(other_alias));
  };
  EXPECT_EQ(read_byte(0), initial_bytes[0]);
  EXPECT_EQ(read_byte(1), initial_bytes[1]);
  expect_other_unchanged();

  uint32_t owner_id = kOwner;
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocations[0].handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(read_byte(0), dirty_bytes[0]);
  EXPECT_EQ(hosts[0][kDirtyOffset], dirty_bytes[0]);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocations[0].va_addr,
                                                            process_id_, kDirtyOffset));
  EXPECT_FALSE(process->gpu_alias_grant_current(first_alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(second_alias));
  EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes + 1);
  expect_other_unchanged();

  const std::array second_dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, dirty_bytes[1]}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocations[1].va_addr, process_id_, owner_access->cache_identity(),
      second_alias.admission_generation, second_dirty);
  EXPECT_EQ(read_byte(1), initial_bytes[1]);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocations[1].va_addr,
                                                           process_id_, kDirtyOffset));
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocations[1].handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(read_byte(1), dirty_bytes[1]);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocations[1].va_addr,
                                                            process_id_, kDirtyOffset));
  EXPECT_FALSE(process->gpu_alias_grant_current(second_alias));
  EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes + 2);
  expect_other_unchanged();

  free.handle = allocations[0].handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  expect_other_unchanged();
  free.handle = allocations[2].handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(read_byte(2), dirty_bytes[2]);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*other_l2, allocations[2].va_addr,
                                                            process_id_, kDirtyOffset));
  EXPECT_EQ(other_l2->backing_write_transactions(), other_writes + 1);
  for (int fd : retained_fds) {
    EXPECT_EQ(::close(fd), 0);
  }
}

TEST_F(KfdPeerClientMappingTest, Pm4DataPacketsTransferThroughCanonicalPeerBacking) {
  constexpr size_t kPage = 4096;
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  std::array<std::byte *, 2> hosts{};
  for (size_t i = 0; i < allocations.size(); ++i) {
    auto &allocation = allocations[i];
    allocation.size = kPage;
    allocation.gpu_id = i == 0 ? kRequester : kOwner;
    allocation.flags = (i == 0 ? KFD_IOC_ALLOC_MEM_FLAGS_GTT : KFD_IOC_ALLOC_MEM_FLAGS_VRAM) |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    hosts[i] = static_cast<std::byte *>(driver_->mmap(process_id_, nullptr, kPage,
                                                      PROT_READ | PROT_WRITE, MAP_SHARED,
                                                      static_cast<off_t>(allocation.mmap_offset)));
    ASSERT_NE(hosts[i], MAP_FAILED);
    if (i == 1) {
      kfd_ioctl_ipc_export_handle_args exported{};
      exported.handle = allocation.handle;
      exported.gpu_id = kOwner;
      ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    }
    std::array ids{allocation.gpu_id, kRequester};
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = i == 0 ? 1 : 2;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const uint64_t local = allocations[0].va_addr;
  const uint64_t peer = allocations[1].va_addr;
  std::array<std::byte, 17> source{};
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = std::byte(i + 1);
  }
  std::memcpy(hosts[0] + 512, source.data(), source.size());
  std::vector<uint32_t> words;
  const auto copy = [&](uint64_t source, uint64_t destination, uint32_t bytes) {
    words.insert(words.end(), {0xc0055000u, 0u, uint32_t(source), uint32_t(source >> 32),
                               uint32_t(destination), uint32_t(destination >> 32), bytes});
  };
  copy(local + 512, peer + 64, source.size());
  words.insert(words.end(), {0xc0055000u, 2u << 29, 0x78563412u, 0u, uint32_t(peer + 128),
                             uint32_t((peer + 128) >> 32), 7u});
  words.insert(words.end(), {0xc0053700u, 5u << 8, uint32_t(peer + 192),
                             uint32_t((peer + 192) >> 32), 0x12345678u, 0x87654321u, 99u});
  words.insert(words.end(), {0xc0044000u, 1u | (5u << 8) | (1u << 16), uint32_t(peer + 192),
                             uint32_t((peer + 192) >> 32), uint32_t(local + 640),
                             uint32_t((local + 640) >> 32)});
  copy(peer + 64, local + 672, source.size());
  copy(peer + 128, local + 704, 7);
  std::memcpy(hosts[0], words.data(), words.size() * sizeof(uint32_t));

  auto *soc = machine_->soc(0);
  const auto handle = soc->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  auto *cp = soc->xcd(0)->command_processor();
  ASSERT_TRUE(cp->register_drm_queue(
      {.address_space = *handle, .process_id = process_id_, .queue_id = 99}));
  bool completed = false;
  rocjitsu::amdgpu::Pm4Submission submission;
  submission.buffers.push_back({.address = local, .dwords = static_cast<uint32_t>(words.size())});
  submission.complete = [&](bool success) {
    EXPECT_TRUE(success);
    completed = true;
  };
  ASSERT_TRUE(cp->submit_pm4(99, process_id_, std::move(submission)));
  while (!completed) {
    ASSERT_TRUE(engine_.step());
    std::this_thread::yield();
  }
  cp->unregister_drm_queue(99, process_id_);
  const std::array<uint32_t, 2> written{0x12345678u, 0x87654321u};
  EXPECT_EQ(std::memcmp(hosts[0] + 640, written.data(), sizeof(written)), 0);
  EXPECT_EQ(std::memcmp(hosts[0] + 672, source.data(), source.size()), 0);
  const std::array<uint8_t, 7> filled{0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56};
  EXPECT_EQ(std::memcmp(hosts[0] + 704, filled.data(), filled.size()), 0);
  EXPECT_GT(machine_->peer_memory_fabric()->diagnostics().effects, 0u);
  for (const auto &allocation : allocations) {
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdPeerClientMappingTest, LocalOrdinaryMunmapLeavesOtherGpuDirtyResidencyUntouched) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 48;
  const std::array gpu_ids{kOwner, kRequester};
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  std::array<uint8_t *, 2> hosts{};
  std::array<int, 2> backing_fds{};
  for (size_t i = 0; i < allocations.size(); ++i) {
    auto &allocation = allocations[i];
    allocation.size = kPage;
    allocation.gpu_id = gpu_ids[i];
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    hosts[i] = static_cast<uint8_t *>(driver_->mmap(process_id_, nullptr, kPage,
                                                    PROT_READ | PROT_WRITE, MAP_SHARED,
                                                    static_cast<off_t>(allocation.mmap_offset)));
    ASSERT_NE(hosts[i], MAP_FAILED);
    hosts[i][kDirtyOffset] = i == 0 ? 0x11 : 0x22;
    uint32_t gpu_id = gpu_ids[i];
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_local_alias_snapshot();
  const auto alias_for = [&](size_t i) {
    return std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocations[i].va_addr && alias.gpu_id == gpu_ids[i];
    });
  };
  const auto owner = alias_for(0);
  const auto other = alias_for(1);
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(other, aliases->end());
  for (size_t i = 0; i < backing_fds.size(); ++i) {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocations[i].handle);
    ASSERT_TRUE(record.local_backing_owner);
    ASSERT_FALSE(record.backing_owner);
    backing_fds[i] = ::fcntl(record.backing_fd, F_DUPFD_CLOEXEC, 0);
    ASSERT_GE(backing_fds[i], 0);
  }
  const auto owner_vmid = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  const auto other_vmid = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_vmid);
  ASSERT_TRUE(other_vmid);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_vmid);
  const auto other_access = machine_->soc(0)->gpu_vm().snapshot(*other_vmid);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(other_access);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  auto *other_l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_NE(other_l2, nullptr);
  const std::array owner_dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa1}};
  const std::array other_dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xb2}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*owner_l2, allocations[0].va_addr,
                                                      process_id_, owner_access->cache_identity(),
                                                      owner->admission_generation, owner_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*other_l2, allocations[1].va_addr,
                                                      process_id_, other_access->cache_identity(),
                                                      other->admission_generation, other_dirty);
  const uint64_t other_epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const uint64_t other_writes = other_l2->backing_write_transactions();
  const auto read_backing = [&](size_t i) {
    uint8_t byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fds[i], &byte, 1, kDirtyOffset), 1);
    return byte;
  };
  const auto expect_other_unchanged = [&] {
    EXPECT_EQ(read_backing(1), 0x22);
    EXPECT_EQ(hosts[1][kDirtyOffset], 0x22);
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*other_l2, allocations[1].va_addr,
                                                             process_id_, kDirtyOffset));
    EXPECT_EQ(other_l2->backing_write_transactions(), other_writes);
    EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), other_epoch);
    EXPECT_TRUE(process->gpu_alias_grant_current(*other));
    EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(*other));
  };
  expect_other_unchanged();
  EXPECT_EQ(driver_->munmap(process_id_, hosts[0], kPage), 0);
  EXPECT_EQ(read_backing(0), 0xa1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocations[0].va_addr,
                                                            process_id_, kDirtyOffset));
  EXPECT_TRUE(process->gpu_alias_grant_current(*owner));
  expect_other_unchanged();
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocations[0].handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  expect_other_unchanged();
  free.handle = allocations[1].handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(read_backing(1), 0xb2);
  EXPECT_EQ(other_l2->backing_write_transactions(), other_writes + 1);
  for (int fd : backing_fds) {
    EXPECT_EQ(::close(fd), 0);
  }
}

TEST_F(KfdPeerBindingTest, PreparedCanonicalWritebackPinsRawGrantAndExactVmGate) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 64;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  const auto map_gpu = [&](uint32_t gpu_id) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    return driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
  };
  ASSERT_EQ(map_gpu(kOwner), 0);
  ASSERT_EQ(map_gpu(kRequester), 0);
  const std::shared_ptr<rocjitsu::KfdProcess> process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const std::shared_ptr<const rocjitsu::KfdProcess::GpuAliasSnapshot> aliases =
      process->gpu_canonical_alias_snapshot();
  const auto alias = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kRequester;
  });
  ASSERT_NE(alias, aliases->end());
  ASSERT_NE(alias->admission_generation, 0u);

  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  const auto full_backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, 128);
  EXPECT_TRUE(full_backing.admission.allowed);
  EXPECT_TRUE(full_backing.backing);
  EXPECT_EQ(access->classify_data_route(allocation.va_addr, 128,
                                        rocjitsu::amdgpu::VmAccessKind::Write,
                                        /*report_fault=*/false),
            rocjitsu::amdgpu::VmDataRoute::Deferred);
  auto prepared = driver_->prepare_gpu_alias_writeback(process_id_, kRequester, *access,
                                                       allocation.va_addr + kOffset, 4);
  ASSERT_EQ(prepared.outcome(), VmAccessOutcome::Complete);
  EXPECT_TRUE(prepared.covers(allocation.va_addr, 128, access->info().vmid,
                              access->cache_identity(), alias->admission_generation));
  EXPECT_FALSE(prepared.covers(allocation.va_addr + 128, 1, access->info().vmid,
                               access->cache_identity(), alias->admission_generation));

  const auto lease =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(lease);
  const std::array<std::byte, 4> payload{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                         std::byte{0x44}};
  const std::array<std::byte, 4> unchanged{lease.bytes()[0], lease.bytes()[1], lease.bytes()[2],
                                           lease.bytes()[3]};
  EXPECT_EQ(prepared.write(allocation.va_addr + kOffset, payload, access->info().vmid,
                           access->cache_identity(), 0),
            VmAccessOutcome::Unavailable);
  EXPECT_EQ(prepared.write(allocation.va_addr + kOffset, payload, access->info().vmid,
                           access->cache_identity() + 1, alias->admission_generation),
            VmAccessOutcome::Unavailable);
  EXPECT_TRUE(std::ranges::equal(lease.bytes(), unchanged));
  EXPECT_EQ(prepared.write(allocation.va_addr + kOffset, payload, access->info().vmid,
                           access->cache_identity(), alias->admission_generation),
            VmAccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(lease.bytes(), payload));

  const std::array<std::byte, 4> second{std::byte{0xaa}, std::byte{0xbb}, std::byte{0xcc},
                                        std::byte{0xdd}};
  access->retain_effect_gate()->revoke();
  EXPECT_EQ(prepared.write(allocation.va_addr + kOffset, second, access->info().vmid,
                           access->cache_identity(), alias->admission_generation),
            VmAccessOutcome::Revoked);
  EXPECT_TRUE(std::ranges::equal(lease.bytes(), payload));
}

TEST_F(KfdPeerBindingTest, PreparedCanonicalWritebackRejectsIncompleteRequesterPte) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  ASSERT_EQ(driver_
                ->prepare_gpu_alias_writeback(process_id_, kRequester, *access,
                                              allocation.va_addr + 192, 4)
                .outcome(),
            VmAccessOutcome::Complete);

  // Model an incomplete resident PTE while the metadata grant remains open.
  // A write to byte 192 prepares the whole 128-byte cache-line envelope.
  ASSERT_EQ(process->unmap_pages(allocation.va_addr + 224, 16),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  EXPECT_EQ(driver_
                ->prepare_gpu_alias_writeback(process_id_, kRequester, *access,
                                              allocation.va_addr + 192, 4)
                .outcome(),
            VmAccessOutcome::Unavailable);
}

TEST_F(KfdPeerBindingTest, PreparedCanonicalWritebackPermitDrainsBeforeUnmapPublication) {
  using rocjitsu::amdgpu::PreparedCanonicalWriteback;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const std::shared_ptr<rocjitsu::KfdProcess> process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const std::shared_ptr<const rocjitsu::KfdProcess::GpuAliasSnapshot> aliases =
      process->gpu_canonical_alias_snapshot();
  const auto alias = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kOwner;
  });
  ASSERT_NE(alias, aliases->end());
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  std::optional<PreparedCanonicalWriteback> held;
  held.emplace(driver_->prepare_gpu_alias_writeback(process_id_, kOwner, *access,
                                                    allocation.va_addr + 64, 4));
  ASSERT_EQ(held->outcome(), VmAccessOutcome::Complete);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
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
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_TRUE(process->gpu_alias_grant_current(*alias));
  const std::array<std::byte, 4> payload{std::byte{0x51}, std::byte{0x52}, std::byte{0x53},
                                         std::byte{0x54}};
  if (closed) {
    EXPECT_EQ(held->write(allocation.va_addr + 64, payload, access->info().vmid,
                          access->cache_identity(), alias->admission_generation),
              VmAccessOutcome::Complete);
  }

  held.reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("UNMAP did not finish after prepared writeback released its permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_FALSE(process->gpu_alias_grant_current(*alias));
  EXPECT_FALSE(driver_->prepare_gpu_alias_writeback(process_id_, kOwner, *access,
                                                    allocation.va_addr + 64, 4));
}

class KfdTwoRequesterBindingTest : public ::testing::Test {
protected:
  static constexpr uint32_t kOwner = kGpuId;
  static constexpr uint32_t kFirstRequester = kGpuId + 1;
  static constexpr uint32_t kSecondRequester = kGpuId + 2;
  virtual bool connect_second_requester() const { return true; }

  void SetUp() override {
    std::vector<std::unique_ptr<rocjitsu::SoC>> socs;
    for (int i = 0; i < 3; ++i) {
      auto soc = load_standalone_soc(CONFIG_PATH);
      ASSERT_NE(soc, nullptr);
      socs.push_back(std::move(soc));
    }
    auto machine = std::make_unique<rocjitsu::VirtualMachine>(
        std::move(socs), std::vector<uint32_t>{kFirstRequester, kSecondRequester, kOwner},
        /*daemon_mode=*/true);
    machine_ = machine.get();
    engine_.topology().set_root(std::move(machine));

    rocjitsu::config::SystemGraph graph;
    graph.explicit_manifest = true;
    rocjitsu::config::SystemGpuInstance first;
    first.id = "first";
    first.device.gpu_id = kFirstRequester;
    rocjitsu::config::SystemGpuInstance second;
    second.id = "second";
    second.device.gpu_id = kSecondRequester;
    rocjitsu::config::SystemGpuInstance owner;
    owner.id = "owner";
    owner.device.gpu_id = kOwner;
    graph.nodes.push_back({"local", {std::move(first), std::move(second), std::move(owner)}});
    graph.endpoints = {{"first_ep", rocjitsu::config::SystemEndpointKind::Gpu, "first", ""},
                       {"second_ep", rocjitsu::config::SystemEndpointKind::Gpu, "second", ""},
                       {"owner_ep", rocjitsu::config::SystemEndpointKind::Gpu, "owner", ""},
                       {"switch", rocjitsu::config::SystemEndpointKind::Switch, "", ""}};
    graph.links = {{"first_ep", "switch", rocjitsu::config::SystemLinkClass::ScaleUp},
                   {"owner_ep", "switch", rocjitsu::config::SystemLinkClass::ScaleUp}};
    if (connect_second_requester()) {
      graph.links.push_back({"second_ep", "switch", rocjitsu::config::SystemLinkClass::ScaleUp});
    }
    auto routes = project_test_routes(graph, "local");
    ASSERT_EQ(routes.routes().size(), connect_second_requester() ? 3u : 1u);
    ASSERT_TRUE(machine_
                    ->install_peer_routes(std::move(routes), engine_.topology(),
                                          simdojo::ExecMode::FUNCTIONAL)
                    .succeeded());
    ASSERT_TRUE(engine_.create().succeeded());
    engine_.register_as_primary();
    started_ = true;
    driver_ = machine_->driver();
    ASSERT_NE(driver_, nullptr);
    process_id_ = driver_->open_process(/*client_pid=*/4242);
    ASSERT_NE(process_id_, 0u);
  }

  void TearDown() override {
    if (driver_ && process_id_ != 0) {
      driver_->close(process_id_);
    }
    if (started_) {
      engine_.primary_release();
      engine_.shutdown();
    }
  }

  simdojo::SimulationEngine engine_{{.num_threads = 1}};
  rocjitsu::VirtualMachine *machine_ = nullptr;
  rocjitsu::SimulatedKfd *driver_ = nullptr;
  uint32_t process_id_ = 0;
  bool started_ = false;
};

TEST_F(KfdPeerBindingTest, CanonicalOwnerCuIngressRetriesAndRechecksLiveBinding) {
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kOffset = 32;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_id == kOwner && alias.gpu_va == allocation.va_addr;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  const std::array spans{
      MemoryIngressSpan{allocation.va_addr + kOffset, sizeof(uint32_t), VmAccessKind::Write}};
  const auto joined = driver_->join_gpu_aliases(process_id_, kOwner, *access, spans);
  ASSERT_EQ(joined.outcome, VmAccessOutcome::Complete);
  ASSERT_EQ(joined.aliases.size(), 1u);
  EXPECT_EQ(joined.aliases.front().alias.admission_generation, alias.admission_generation);
  EXPECT_EQ(joined.aliases.front().cache_namespace, access->cache_namespace());
  EXPECT_EQ(joined.aliases.front().cache_identity, access->cache_identity());
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  const auto pinned = machine_->soc(1)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(pinned);
  EXPECT_NE(pinned->cache_identity(), joined.aliases.front().cache_identity);
  EXPECT_EQ(driver_->join_gpu_aliases(process_id_, kOwner, *pinned, spans).outcome,
            VmAccessOutcome::Complete);

  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  bool drained = false;
  auto held = driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans);
  ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held.permit);
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(alias, post, [&] {
    drained = true;
    return 0;
  }));
  EXPECT_TRUE(owner_queue.empty());
  EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans).outcome,
            VmAccessOutcome::Unavailable);
  held.permit.reset();
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_FALSE(drained);
  EXPECT_FALSE(driver_->reopen_gpu_alias_ingress(alias));
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_TRUE(drained);
  ASSERT_TRUE(driver_->reopen_gpu_alias_ingress(alias));

  // Fetch real SMEM instructions from this KFD binding, with the canonical
  // owner data using its UC local path. A closed gate must leave both the
  // register destination and backing untouched until the retry is admitted.
  const uint64_t code_va = allocation.va_addr - kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code[0] = 0xC0020000u; // s_load_dword s0, s[0:1], 0x0
  code[1] = 0;
  code[2] = 0xBF800000u;
  code[3] = 0xC0420080u; // s_store_dword s2, s[0:1], 0x0
  code[4] = 0;
  code[5] = 0xBF800000u;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kOwner] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  auto backing = process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(backing);
  constexpr uint32_t kInitial = 0x12345678u;
  constexpr uint32_t kWritten = 0xfedcba98u;
  std::memcpy(backing.data(), &kInitial, sizeof(kInitial));
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(1)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*handle);
  const auto address_regs = [&] {
    cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(allocation.va_addr + kOffset));
    cu->write_sgpr(wave->sgpr_alloc().base + 1,
                   static_cast<uint32_t>((allocation.va_addr + kOffset) >> 32));
  };
  address_regs();
  drained = false;
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(alias, post, [&] {
    drained = true;
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u); // No admitted effect remains.
  EXPECT_FALSE(driver_->reopen_gpu_alias_ingress(alias));
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base),
            static_cast<uint32_t>(allocation.va_addr + kOffset));
  uint32_t observed = 0;
  std::memcpy(&observed, backing.data(), sizeof(observed));
  EXPECT_EQ(observed, kInitial);
  owner_queue.back()();
  owner_queue.clear();
  ASSERT_TRUE(drained);
  ASSERT_TRUE(driver_->reopen_gpu_alias_ingress(alias));
  cu->step();
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), kInitial);

  wave->pc = code_va + 12;
  address_regs();
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kWritten);
  drained = false;
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(alias, post, [&] {
    drained = true;
    return 0;
  }));
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  std::memcpy(&observed, backing.data(), sizeof(observed));
  EXPECT_EQ(observed, kInitial);
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.back()();
  owner_queue.clear();
  ASSERT_TRUE(drained);
  ASSERT_TRUE(driver_->reopen_gpu_alias_ingress(alias));
  cu->step();
  std::memcpy(&observed, backing.data(), sizeof(observed));
  EXPECT_EQ(observed, kWritten);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_FALSE(process->gpu_alias_grant_current(alias));
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto remapped = driver_->join_gpu_aliases(process_id_, kOwner, *access, spans);
  ASSERT_EQ(remapped.outcome, VmAccessOutcome::Complete);
  ASSERT_EQ(remapped.aliases.size(), 1u);
  EXPECT_NE(remapped.aliases.front().alias.admission_generation, alias.admission_generation);
  ASSERT_TRUE(machine_->soc(1)->gpu_vm().invalidate(*handle));
  EXPECT_EQ(driver_->join_gpu_aliases(process_id_, kOwner, *access, spans).outcome,
            VmAccessOutcome::Revoked);
  const auto fresh = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(fresh);
  EXPECT_EQ(driver_->join_gpu_aliases(process_id_, kOwner, *fresh, spans).outcome,
            VmAccessOutcome::Complete);
  EXPECT_EQ(driver_->join_gpu_aliases(process_id_, kRequester, *fresh, spans).outcome,
            VmAccessOutcome::Revoked);
  EXPECT_EQ(
      driver_->join_gpu_aliases(process_id_, /*unknown GPU=*/UINT32_MAX, *fresh, spans).outcome,
      VmAccessOutcome::Faulted);
}

TEST_F(KfdPeerBindingTest, CanonicalOwnerSdmaWriteRetriesClosedIngressAndNewAliasGeneration) {
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kOffset = 64;
  constexpr uint32_t kInitial = 0x12345678u;
  constexpr uint32_t kFirst = 0xabcdef01u;
  constexpr uint32_t kSecond = 0x13579bdfu;

  const std::shared_ptr<rocjitsu::KfdProcess> process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  const auto alias_snapshot = process->gpu_canonical_alias_snapshot();
  const auto alias_it = std::ranges::find_if(*alias_snapshot, [&](const auto &candidate) {
    return candidate.gpu_id == kOwner && candidate.gpu_va == allocation.va_addr;
  });
  ASSERT_NE(alias_it, alias_snapshot->end());
  const auto old_alias = *alias_it;
  const auto backing =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, sizeof(uint32_t));
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data(), &kInitial, sizeof(kInitial));

  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> ring{};
  alignas(4096) std::array<uint64_t, kBytes / sizeof(uint64_t)> pointers{};
  const auto map_system_page = [&](void *page) {
    const uint64_t address = reinterpret_cast<uint64_t>(page);
    {
      std::lock_guard lock(process->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation control{};
      control.gpu_va = address;
      control.size = kBytes;
      control.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      control.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      control.handle = process->next_handle_++;
      control.admission_generations[kOwner] = process->next_gpu_admission_generation_locked();
      process->allocations_[control.handle] = control;
      process->publish_gpu_grants_locked();
    }
    process->map_pages(address, page, kBytes, Mtype::UC,
                       rocjitsu::KfdProcess::HostExtentOwner::Driver);
  };
  map_system_page(ring.data());
  map_system_page(pointers.data());

  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kOwner));
  void *doorbell_page = driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE,
                                      MAP_SHARED, doorbell_offset);
  ASSERT_NE(doorbell_page, MAP_FAILED);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kOwner;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = kBytes;
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<std::byte *>(doorbell_page) +
                                                queue.doorbell_offset % kBytes);
  auto &scheduler = machine_->soc(1)->sdma_queue_scheduler();
  const auto publish_write = [&](size_t word_offset, uint32_t value) {
    ring[word_offset] = 2; // SDMA_OP_WRITE, linear form.
    ring[word_offset + 1] = static_cast<uint32_t>(allocation.va_addr + kOffset);
    ring[word_offset + 2] = static_cast<uint32_t>((allocation.va_addr + kOffset) >> 32);
    ring[word_offset + 3] = 0; // One DWORD.
    ring[word_offset + 4] = value;
    const uint64_t producer = (word_offset + 5) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    return producer;
  };
  const auto value_at_alias = [&] {
    uint32_t value = 0;
    std::memcpy(&value, backing.backing.data(), sizeof(value));
    return value;
  };

  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(old_alias, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  const uint64_t first_cursor = publish_write(0, kFirst);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(value_at_alias(), kInitial);
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), 0u);
  owner_queue.back()();
  owner_queue.clear();
  ASSERT_TRUE(driver_->reopen_gpu_alias_ingress(old_alias));
  ASSERT_TRUE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id));
  EXPECT_EQ(value_at_alias(), kFirst);
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), first_cursor);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto remapped = process->gpu_canonical_alias_snapshot();
  const auto new_alias_it = std::ranges::find_if(*remapped, [&](const auto &candidate) {
    return candidate.gpu_id == kOwner && candidate.gpu_va == allocation.va_addr;
  });
  ASSERT_NE(new_alias_it, remapped->end());
  EXPECT_NE(new_alias_it->admission_generation, old_alias.admission_generation);
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(old_alias, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  const uint64_t second_cursor = publish_write(5, kSecond);
  ASSERT_TRUE(scheduler.synchronize_host_queue_for_test(process_id_, queue.queue_id));
  EXPECT_EQ(value_at_alias(), kSecond);
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), second_cursor);
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_TRUE(driver_->reopen_gpu_alias_ingress(old_alias));

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  process->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kBytes);
}

TEST_F(KfdPeerBindingTest, UnmapWaitsForExactAliasIngressBeforeRetiringGrant) {
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kOffset = 64;
  constexpr uint32_t kInitial = 0x12345678u;
  constexpr uint32_t kWritten = 0xabcdef01u;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  ASSERT_EQ(map.n_success, 1u);

  // A second canonical BO keeps a different GPU's grant live while UNMAP
  // removes the last grant and PTE of the first BO.
  kfd_ioctl_alloc_memory_of_gpu_args unaffected{};
  unaffected.size = kBytes;
  unaffected.gpu_id = kOwner;
  unaffected.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unaffected), 0);
  kfd_ioctl_ipc_export_handle_args other_export{};
  other_export.handle = unaffected.handle;
  other_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &other_export), 0);
  kfd_ioctl_map_memory_to_gpu_args other_map{};
  other_map.handle = unaffected.handle;
  other_map.n_devices = 1;
  other_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&ids[1]);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &other_map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == unaffected.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto old_owner = *owner;
  const auto other_gpu = *requester;
  const auto backing =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, 4).backing;
  ASSERT_TRUE(backing);
  std::memcpy(backing.data(), &kInitial, sizeof(kInitial));
  const auto value_at_alias = [&] {
    uint32_t value = 0;
    std::memcpy(&value, backing.data(), sizeof(value));
    return value;
  };

  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);

  // The real CU store must retry while the ioctl is waiting for the held
  // permit. Its destination is the exported canonical alias, not a gate stub.
  const uint64_t code_va = allocation.va_addr - kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code[0] = 0xC0420080u; // s_store_dword s2, s[0:1], 0x0
  code[1] = 0;
  code[2] = 0xBF800000u;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kOwner] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(1)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*handle);
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(allocation.va_addr + kOffset));
  cu->write_sgpr(wave->sgpr_alloc().base + 1,
                 static_cast<uint32_t>((allocation.va_addr + kOffset) >> 32));
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kWritten);

  const auto access = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  const std::array spans{
      MemoryIngressSpan{allocation.va_addr + kOffset, sizeof(uint32_t), VmAccessKind::Write}};
  auto held = driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans);
  ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held.permit);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  });
  bool closed = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans).outcome ==
        VmAccessOutcome::Unavailable) {
      closed = true;
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_TRUE(process->gpu_alias_grant_current(old_owner));
  EXPECT_TRUE(process->gpu_alias_grant_current(other_gpu));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  if (closed) {
    EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans).outcome,
              VmAccessOutcome::Unavailable);
    cu->step();
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
    EXPECT_EQ(value_at_alias(), kInitial);
  }

  held.permit.reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("UNMAP did not finish after releasing the alias ingress permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124); // std::async's future destructor would otherwise wait forever.
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_FALSE(process->gpu_alias_grant_current(old_owner));
  EXPECT_TRUE(process->gpu_alias_grant_current(other_gpu));
  EXPECT_TRUE(process->gpu_access_grant(kRequester, unaffected.va_addr, 4).allowed);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(value_at_alias(), kInitial);

  map.n_success = 0;
  map.n_devices = 1;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto remapped = process->gpu_canonical_alias_snapshot();
  const auto fresh = std::ranges::find_if(*remapped, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(fresh, remapped->end());
  EXPECT_NE(fresh->admission_generation, old_owner.admission_generation);
  EXPECT_TRUE(process->gpu_alias_grant_current(*fresh));
  EXPECT_TRUE(process->gpu_alias_grant_current(other_gpu));
  process->unmap_pages(code_va, kBytes);
}

TEST_F(KfdPeerBindingTest, LastAliasUnmapPublishesDirtyRequesterLineBeforeRetirement) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kFirst = 8;
  constexpr uint32_t kSibling = 9;
  constexpr uint32_t kSecond = 112;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_EQ(allocation.va_addr % L2Cache::LINE_SIZE, 0u);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  for (uint32_t gpu_id : {kOwner, kRequester}) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  // Leave the requester as the last grant so its UNMAP also retires the PTE.
  kfd_ioctl_unmap_memory_from_gpu_args unmap_owner{};
  uint32_t owner_id = kOwner;
  unmap_owner.handle = allocation.handle;
  unmap_owner.n_devices = 1;
  unmap_owner.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap_owner), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kRequester;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.admission.allowed);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kFirst] = std::byte{0x11};
  grant.backing.bytes()[kSibling] = std::byte{0x33};
  grant.backing.bytes()[kSecond] = std::byte{0x22};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kFirst, 0x5a},
                               std::pair<uint32_t, uint8_t>{kSecond, 0x6b}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id_,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const uint64_t writes = l2->backing_write_transactions();
  auto held = driver_->hold_alias_ingress_for_testing(alias);
  ASSERT_TRUE(held);

  uint32_t requester_id = kRequester;
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  });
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
    EXPECT_TRUE(process->gpu_alias_grant_current(alias));
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_TRUE(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
    EXPECT_EQ(grant.backing.bytes()[kFirst], std::byte{0x11});
    EXPECT_EQ(grant.backing.bytes()[kSecond], std::byte{0x22});
    EXPECT_EQ(grant.backing.bytes()[kSibling], std::byte{0x33});
    EXPECT_TRUE(
        KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_, kFirst));
    EXPECT_EQ(l2->backing_write_transactions(), writes);
    EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);
  }

  held->reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("last-alias UNMAP did not finish after releasing ingress permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(grant.backing.bytes()[kFirst], std::byte{0x5a});
  EXPECT_EQ(grant.backing.bytes()[kSecond], std::byte{0x6b});
  EXPECT_EQ(grant.backing.bytes()[kSibling], std::byte{0x33});
  EXPECT_FALSE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_, kFirst));
  EXPECT_FALSE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_, kSecond));
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::line_clean_or_invalid(*l2, allocation.va_addr, process_id_));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 2);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);
  EXPECT_FALSE(process->gpu_alias_grant_current(alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
}

TEST_F(KfdPeerBindingTest, UnmapRetryAfterFinalMaintenanceDoesNotWriteBackTwice) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 48;
  constexpr uint32_t kSiblingOffset = 49;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  for (uint32_t gpu_id : {kOwner, kRequester}) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }
  uint32_t owner_id = kOwner;
  kfd_ioctl_unmap_memory_from_gpu_args unmap_owner{};
  unmap_owner.handle = allocation.handle;
  unmap_owner.n_devices = 1;
  unmap_owner.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap_owner), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kRequester;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kDirtyOffset] = std::byte{0x13};
  grant.backing.bytes()[kSiblingOffset] = std::byte{0x37};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id_,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const uint64_t epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  uint32_t requester_id = kRequester;
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  driver_->fail_next_alias_unmap_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_FALSE(driver_->hold_alias_ingress_for_testing(alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(grant.backing.bytes()[kSiblingOffset], std::byte{0x37});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                            kDirtyOffset));
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::line_clean_or_invalid(*l2, allocation.va_addr, process_id_));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);

  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(grant.backing.bytes()[kSiblingOffset], std::byte{0x37});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(process->gpu_alias_grant_current(alias));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, UnmapRetriesClosedAliasAfterPreMaintenanceFailure) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 72;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kOwner;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kOwner, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kDirtyOffset] = std::byte{0x21};
  auto *l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x91}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id_,
                                                      access->cache_identity(),
                                                      alias.admission_generation + 1, dirty_bytes);
  const uint64_t epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t writes = l2->backing_write_transactions();
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EIO);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0x21});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                           kDirtyOffset));
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), epoch);

  // Correct the resident tag while the old generation remains closed, then
  // retry the same UNMAP generation without admitting new GPU ingress.
  ASSERT_TRUE(KfdPreparedProviderTestAccess::set_line_generation(
      *l2, allocation.va_addr, process_id_, alias.admission_generation));
  ASSERT_EQ(KfdPreparedProviderTestAccess::line_generation(*l2, allocation.va_addr, process_id_),
            alias.admission_generation);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0x91});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                            kDirtyOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), epoch);
  EXPECT_FALSE(process->gpu_alias_grant_current(alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
}

TEST_F(KfdPeerBindingTest, OrdinaryUnmapBypassesUnrelatedPublicationReader) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  auto publication_reader = driver_->hold_alias_publication_for_testing();
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  });
  const auto status = pending.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(status, std::future_status::ready);
  publication_reader.unlock();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("ordinary UNMAP did not resume after publication reader left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_EQ(unmap.n_success, 1u);
}

TEST_F(KfdPeerBindingTest, CanonicalFreeCloseDoesNotBlockOrdinaryGttRetirement) {
  constexpr size_t kBytes = 4096;
  uint32_t owner_id = kOwner;
  kfd_ioctl_alloc_memory_of_gpu_args canonical{};
  canonical.size = kBytes;
  canonical.gpu_id = kOwner;
  canonical.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &canonical), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = canonical.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  kfd_ioctl_map_memory_to_gpu_args canonical_map{};
  canonical_map.handle = canonical.handle;
  canonical_map.n_devices = 1;
  canonical_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &canonical_map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == canonical.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  auto held = driver_->hold_alias_ingress_for_testing(alias);
  ASSERT_TRUE(held);

  const uint32_t other_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(other_id, 0u);
  kfd_ioctl_alloc_memory_of_gpu_args ordinary{};
  ordinary.size = kBytes;
  ordinary.gpu_id = kOwner;
  ordinary.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ordinary), 0);
  kfd_ioctl_map_memory_to_gpu_args ordinary_map{};
  ordinary_map.handle = ordinary.handle;
  ordinary_map.n_devices = 1;
  ordinary_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &ordinary_map), 0);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = canonical.handle;
  auto pending_free = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(alias);
    if (closed ||
        pending_free.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending_free.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = ordinary.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  auto pending_unmap = std::async(std::launch::async, [&] {
    return driver_->ioctl(other_id, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  });
  const auto unmap_status = pending_unmap.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(unmap_status, std::future_status::ready);
  kfd_ioctl_free_memory_of_gpu_args ordinary_free{};
  ordinary_free.handle = ordinary.handle;
  auto pending_ordinary_free = std::async(std::launch::async, [&] {
    return driver_->ioctl(other_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &ordinary_free);
  });
  const auto ordinary_free_status = pending_ordinary_free.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(ordinary_free_status, std::future_status::ready);
  EXPECT_EQ(pending_free.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);

  held->reset();
  if (pending_free.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
      pending_unmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
      pending_ordinary_free.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("canonical FREE or ordinary GTT retirement did not finish\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending_free.get(), 0);
  EXPECT_EQ(pending_unmap.get(), 0);
  EXPECT_EQ(pending_ordinary_free.get(), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(driver_->close(other_id), 0);
}

TEST_F(KfdPeerClientMappingTest, CanonicalFreeBlocksImportedAliasPublicationUntilRetirement) {
  constexpr size_t kBytes = 4096;
  uint32_t owner_id = kOwner;
  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kBytes;
  source.gpu_id = kOwner;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                 KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  ASSERT_NE(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(source.mmap_offset)),
            MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  kfd_ioctl_map_memory_to_gpu_args source_map{};
  source_map.handle = source.handle;
  source_map.n_devices = 1;
  source_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &source_map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == source.va_addr && candidate.gpu_id == kOwner;
  });
  ASSERT_NE(found, aliases->end());
  const auto source_alias = *found;
  auto held = driver_->hold_alias_ingress_for_testing(source_alias);
  ASSERT_TRUE(held);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = source.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = 1;
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> unrelated{};
  for (auto &allocation : unrelated) {
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  }
  void *const mapped = driver_->mmap(importer_id, nullptr, kBytes, PROT_READ | PROT_WRITE,
                                     MAP_SHARED, static_cast<off_t>(unrelated[0].mmap_offset));
  ASSERT_NE(mapped, MAP_FAILED);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = source.handle;
  auto pending_free = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(source_alias);
    if (closed ||
        pending_free.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending_free.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

  auto pending_map = std::async(std::launch::async, [&] {
    return driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map);
  });
  auto pending_mmap = std::async(std::launch::async, [&] {
    return driver_->mmap(importer_id, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                         static_cast<off_t>(unrelated[1].mmap_offset));
  });
  auto pending_munmap =
      std::async(std::launch::async, [&] { return driver_->munmap(importer_id, mapped, kBytes); });
  EXPECT_EQ(pending_map.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_EQ(pending_mmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_EQ(pending_munmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_TRUE(importer->gpu_canonical_alias_snapshot()->empty());
  held->reset();
  if (pending_free.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
      pending_map.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
      pending_mmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
      pending_munmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("FREE or unrelated importer work did not finish after releasing alias ingress\n",
               stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending_free.get(), 0);
  EXPECT_EQ(pending_map.get(), 0);
  void *const mapped_after = pending_mmap.get();
  EXPECT_NE(mapped_after, MAP_FAILED);
  EXPECT_EQ(pending_munmap.get(), 0);
  EXPECT_EQ(imported_map.n_success, 1u);
  EXPECT_FALSE(process->gpu_alias_grant_current(source_alias));
  EXPECT_TRUE(importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 4).backing);
  if (mapped_after != MAP_FAILED) {
    EXPECT_EQ(driver_->munmap(importer_id, mapped_after, kBytes), 0);
  }
  for (const auto &allocation : unrelated) {
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
  free.handle = imported.handle;
  EXPECT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, ConcurrentProcessUnmapWaitsForExclusiveCloseClaim) {
  constexpr size_t kBytes = 4096;
  const uint32_t other_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(other_id, 0u);
  const std::array process_ids{process_id_, other_id};
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  uint32_t owner_id = kOwner;
  for (size_t index = 0; index < process_ids.size(); ++index) {
    auto &allocation = allocations[index];
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_ids[index], AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kOwner;
    ASSERT_EQ(driver_->ioctl(process_ids[index], AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    ASSERT_EQ(driver_->ioctl(process_ids[index], AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }
  kfd_ioctl_alloc_memory_of_gpu_args free_allocation{};
  free_allocation.size = kBytes;
  free_allocation.gpu_id = kOwner;
  free_allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &free_allocation), 0);
  kfd_ioctl_ipc_export_handle_args free_export{};
  free_export.handle = free_allocation.handle;
  free_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &free_export), 0);
  kfd_ioctl_map_memory_to_gpu_args free_map{};
  free_map.handle = free_allocation.handle;
  free_map.n_devices = 1;
  free_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &free_map), 0);

  const auto first_process = driver_->find_process(process_id_);
  const auto other_process = driver_->find_process(other_id);
  ASSERT_NE(first_process, nullptr);
  ASSERT_NE(other_process, nullptr);
  const auto alias_for = [&](const auto &process, const auto &allocation) {
    const auto aliases = process->gpu_canonical_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &candidate) {
      return candidate.gpu_va == allocation.va_addr && candidate.gpu_id == kOwner;
    });
    EXPECT_NE(found, aliases->end());
    return found == aliases->end() ? rocjitsu::KfdProcess::GpuAliasRecord{} : *found;
  };
  const auto first_alias = alias_for(first_process, allocations[0]);
  const auto other_alias = alias_for(other_process, allocations[1]);
  const auto free_alias = alias_for(other_process, free_allocation);
  ASSERT_NE(first_alias.admission_generation, 0u);
  ASSERT_NE(other_alias.admission_generation, 0u);
  ASSERT_NE(free_alias.admission_generation, 0u);
  auto held = driver_->hold_alias_ingress_for_testing(first_alias);
  ASSERT_TRUE(held);

  kfd_ioctl_unmap_memory_from_gpu_args first_unmap{};
  first_unmap.handle = allocations[0].handle;
  first_unmap.n_devices = 1;
  first_unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &first_unmap);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(first_alias);
    if (closed || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

  kfd_ioctl_free_memory_of_gpu_args unrelated_free{};
  unrelated_free.handle = free_allocation.handle;
  EXPECT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &unrelated_free), -EAGAIN);
  {
    std::lock_guard lock(other_process->alloc_mutex_);
    const auto found = other_process->allocations_.find(free_allocation.handle);
    EXPECT_NE(found, other_process->allocations_.end());
    if (found != other_process->allocations_.end()) {
      EXPECT_FALSE(found->second.retirement_in_progress);
      EXPECT_FALSE(found->second.grants_retired);
    }
  }
  EXPECT_TRUE(other_process->gpu_alias_grant_current(free_alias));
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(free_alias));
  EXPECT_TRUE(driver_->hold_alias_ingress_for_testing(free_alias));

  kfd_ioctl_unmap_memory_from_gpu_args other_unmap{};
  other_unmap.handle = allocations[1].handle;
  other_unmap.n_devices = 1;
  other_unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  EXPECT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &other_unmap), -EAGAIN);
  EXPECT_EQ(other_unmap.n_success, 0u);
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(other_alias));
  EXPECT_TRUE(other_process->gpu_alias_grant_current(other_alias));
  EXPECT_TRUE(driver_->hold_alias_ingress_for_testing(other_alias));
  {
    std::shared_lock lock(other_process->page_table_mutex_);
    EXPECT_TRUE(other_process->page_table_.contains(allocations[1].va_addr >>
                                                    rocjitsu::KfdProcess::kPageShift));
  }

  held->reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("first UNMAP did not finish after releasing its alias permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_FALSE(first_process->gpu_alias_grant_current(first_alias));
  ASSERT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &other_unmap), 0);
  EXPECT_EQ(other_unmap.n_success, 1u);
  EXPECT_FALSE(other_process->gpu_alias_grant_current(other_alias));
  EXPECT_EQ(driver_->ioctl(other_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &unrelated_free), 0);
  EXPECT_FALSE(other_process->gpu_alias_grant_current(free_alias));
  EXPECT_EQ(driver_->close(other_id), 0);
}

TEST_F(KfdPeerBindingTest, FreeWaitsForEveryCanonicalAliasPermitBeforeRetiringBacking) {
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  kfd_ioctl_ipc_export_handle_args unrelated_export{};
  unrelated_export.handle = unrelated.handle;
  unrelated_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &unrelated_export), 0);
  kfd_ioctl_map_memory_to_gpu_args unrelated_map{};
  unrelated_map.handle = unrelated.handle;
  unrelated_map.n_devices = 1;
  unrelated_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &unrelated_map), 0);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = 1;
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto retained_import =
      importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 4).backing;
  ASSERT_TRUE(retained_import);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    host_ptr = process->allocations_.at(allocation.handle).host_ptr;
  }
  ASSERT_NE(host_ptr, nullptr);
  const std::array spans{MemoryIngressSpan{allocation.va_addr, 4, VmAccessKind::Write}};
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  ASSERT_TRUE(owner_access);
  auto held_owner = driver_->admit_gpu_alias_ingress(process_id_, kOwner, *owner_access, spans);
  // Requester CU traffic takes the deferred fabric route, so hold its real
  // published gate key directly to exercise the same permit release path.
  auto held_requester = driver_->hold_alias_ingress_for_testing(requester_alias);
  ASSERT_EQ(held_owner.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held_owner.permit);
  ASSERT_TRUE(held_requester);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool both_closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    both_closed = driver_->alias_ingress_closed_for_testing(owner_alias) &&
                  driver_->alias_ingress_closed_for_testing(requester_alias);
    if (both_closed ||
        pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(both_closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (both_closed) {
    EXPECT_TRUE(process->gpu_alias_grant_current(owner_alias));
    EXPECT_TRUE(process->gpu_alias_grant_current(requester_alias));
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_TRUE(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
    const std::array unrelated_span{MemoryIngressSpan{unrelated.va_addr, 4, VmAccessKind::Write}};
    EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id_, kOwner, *owner_access, unrelated_span)
                  .outcome,
              VmAccessOutcome::Complete);
    EXPECT_EQ(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                            static_cast<off_t>(allocation.mmap_offset)),
              MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), -EAGAIN);
  }

  held_owner.permit.reset();
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_requester->reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("FREE did not finish after releasing both alias ingress permits\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_FALSE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(requester_alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_TRUE(importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 4)
                  .backing.same_backing(retained_import));
  const auto imported_owner_handle = machine_->soc(1)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(imported_owner_handle);
  const auto imported_access = machine_->soc(1)->gpu_vm().snapshot(*imported_owner_handle);
  ASSERT_TRUE(imported_access);
  EXPECT_EQ(imported_access->probe(imported.va_addr, 4, VmAccessKind::Read),
            VmAccessOutcome::Complete);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  free.handle = unrelated.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  free.handle = imported.handle;
  EXPECT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, FreePublishesDirtyOwnerAndRequesterBytesBeforeRetirement) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kOwnerOffset = 8;
  constexpr uint32_t kRequesterOffset = L2Cache::LINE_SIZE + 48;
  constexpr uint32_t kRequesterLineOffset = kRequesterOffset - L2Cache::LINE_SIZE;
  constexpr uint32_t kUnrelatedOffset = 80;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_EQ(allocation.va_addr % L2Cache::LINE_SIZE, 0u);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  kfd_ioctl_ipc_export_handle_args unrelated_export{};
  unrelated_export.handle = unrelated.handle;
  unrelated_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &unrelated_export), 0);
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args unrelated_map{};
  unrelated_map.handle = unrelated.handle;
  unrelated_map.n_devices = 1;
  unrelated_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &unrelated_map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  const auto unrelated_alias = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == unrelated.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  ASSERT_NE(unrelated_alias, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  ASSERT_TRUE(requester_handle);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot(*requester_handle);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(requester_access);
  auto grant =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr, 2 * L2Cache::LINE_SIZE);
  auto unrelated_grant =
      process->gpu_peer_backing_grant(kRequester, unrelated.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.admission.allowed);
  ASSERT_TRUE(grant.backing);
  ASSERT_TRUE(unrelated_grant.backing);
  grant.backing.bytes()[kOwnerOffset] = std::byte{0x11};
  grant.backing.bytes()[kRequesterOffset] = std::byte{0x22};
  unrelated_grant.backing.bytes()[kUnrelatedOffset] = std::byte{0x33};
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  auto *requester_l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_NE(requester_l2, nullptr);
  const std::array owner_dirty{std::pair<uint32_t, uint8_t>{kOwnerOffset, 0xa1}};
  const std::array requester_dirty{std::pair<uint32_t, uint8_t>{kRequesterLineOffset, 0xb2}};
  const std::array unrelated_dirty{std::pair<uint32_t, uint8_t>{kUnrelatedOffset, 0xc3}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocation.va_addr, process_id_, owner_access->cache_identity(),
      owner_alias.admission_generation, owner_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_,
      requester_access->cache_identity(), requester_alias.admission_generation, requester_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *requester_l2, unrelated.va_addr, process_id_, requester_access->cache_identity(),
      unrelated_alias->admission_generation, unrelated_dirty);
  const uint64_t owner_writes = owner_l2->backing_write_transactions();
  const uint64_t requester_writes = requester_l2->backing_write_transactions();
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  auto held = driver_->hold_alias_ingress_for_testing(requester_alias);
  ASSERT_TRUE(held);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(owner_alias) &&
             driver_->alias_ingress_closed_for_testing(requester_alias);
    if (closed || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (closed) {
    EXPECT_TRUE(process->gpu_alias_grant_current(owner_alias));
    EXPECT_TRUE(process->gpu_alias_grant_current(requester_alias));
    {
      std::shared_lock lock(process->page_table_mutex_);
      EXPECT_TRUE(
          process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
    EXPECT_EQ(grant.backing.bytes()[kOwnerOffset], std::byte{0x11});
    EXPECT_EQ(grant.backing.bytes()[kRequesterOffset], std::byte{0x22});
    EXPECT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0x33});
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocation.va_addr,
                                                             process_id_, kOwnerOffset));
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(
        *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_, kRequesterLineOffset));
    EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes);
    EXPECT_EQ(requester_l2->backing_write_transactions(), requester_writes);
  }

  held->reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("FREE did not finish after releasing requester ingress permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_EQ(grant.backing.bytes()[kOwnerOffset], std::byte{0xa1});
  EXPECT_EQ(grant.backing.bytes()[kRequesterOffset], std::byte{0xb2});
  EXPECT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0x33});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocation.va_addr,
                                                            process_id_, kOwnerOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(
      *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_, kRequesterLineOffset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, unrelated.va_addr,
                                                           process_id_, kUnrelatedOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes + 1);
  EXPECT_EQ(requester_l2->backing_write_transactions(), requester_writes + 1);
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  EXPECT_FALSE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(requester_alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_TRUE(process->gpu_alias_grant_current(*unrelated_alias));
  free.handle = unrelated.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0xc3});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, unrelated.va_addr,
                                                            process_id_, kUnrelatedOffset));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, FreeRefusesOverlappingDirtyWritersInRetiringBatch) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 32;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto alias_for = [&](uint32_t gpu_id) {
    return std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == gpu_id;
    });
  };
  const auto owner = alias_for(kOwner);
  const auto requester = alias_for(kRequester);
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  ASSERT_TRUE(requester_handle);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot(*requester_handle);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(requester_access);
  auto backing =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr, L2Cache::LINE_SIZE).backing;
  ASSERT_TRUE(backing);
  backing.bytes()[kDirtyOffset] = std::byte{0x11};
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  auto *requester_l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_NE(requester_l2, nullptr);
  const std::array owner_dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa1}};
  const std::array requester_dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xb2}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*owner_l2, allocation.va_addr, process_id_,
                                                      owner_access->cache_identity(),
                                                      owner->admission_generation, owner_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *requester_l2, allocation.va_addr, process_id_, requester_access->cache_identity(),
      requester->admission_generation, requester_dirty);
  const uint64_t owner_writes = owner_l2->backing_write_transactions();
  const uint64_t requester_writes = requester_l2->backing_write_transactions();
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -EIO);
  EXPECT_EQ(backing.bytes()[kDirtyOffset], std::byte{0x11});
  EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes);
  EXPECT_EQ(requester_l2->backing_write_transactions(), requester_writes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocation.va_addr,
                                                           process_id_, kDirtyOffset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*requester_l2, allocation.va_addr,
                                                           process_id_, kDirtyOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  EXPECT_TRUE(process->gpu_alias_grant_current(*owner));
  EXPECT_TRUE(process->gpu_alias_grant_current(*requester));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(*owner));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(*requester));
}

TEST_F(KfdPeerBindingTest, FreeRetriesClosedBatchAfterPreMaintenanceFailure) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kOwnerOffset = 16;
  constexpr uint32_t kRequesterOffset = L2Cache::LINE_SIZE + 96;
  constexpr uint32_t kRequesterLineOffset = kRequesterOffset - L2Cache::LINE_SIZE;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  ASSERT_TRUE(requester_handle);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot(*requester_handle);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(requester_access);
  auto grant =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr, 2 * L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kOwnerOffset] = std::byte{0x21};
  grant.backing.bytes()[kRequesterOffset] = std::byte{0x32};
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  auto *requester_l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_NE(requester_l2, nullptr);
  const std::array owner_dirty{std::pair<uint32_t, uint8_t>{kOwnerOffset, 0xa4}};
  const std::array requester_dirty{std::pair<uint32_t, uint8_t>{kRequesterLineOffset, 0xb5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocation.va_addr, process_id_, owner_access->cache_identity(),
      owner_alias.admission_generation, owner_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_,
      requester_access->cache_identity(), requester_alias.admission_generation + 1,
      requester_dirty);
  const uint64_t owner_writes = owner_l2->backing_write_transactions();
  const uint64_t requester_writes = requester_l2->backing_write_transactions();
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -EIO);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(owner_alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(requester_alias));
  EXPECT_FALSE(driver_->hold_alias_ingress_for_testing(owner_alias));
  EXPECT_FALSE(driver_->hold_alias_ingress_for_testing(requester_alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(requester_alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(grant.backing.bytes()[kOwnerOffset], std::byte{0x21});
  EXPECT_EQ(grant.backing.bytes()[kRequesterOffset], std::byte{0x32});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocation.va_addr,
                                                           process_id_, kOwnerOffset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(
      *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_, kRequesterLineOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes);
  EXPECT_EQ(requester_l2->backing_write_transactions(), requester_writes);
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);

  ASSERT_TRUE(KfdPreparedProviderTestAccess::set_line_generation(
      *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_,
      requester_alias.admission_generation));
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(grant.backing.bytes()[kOwnerOffset], std::byte{0xa4});
  EXPECT_EQ(grant.backing.bytes()[kRequesterOffset], std::byte{0xb5});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocation.va_addr,
                                                            process_id_, kOwnerOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(
      *requester_l2, allocation.va_addr + L2Cache::LINE_SIZE, process_id_, kRequesterLineOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), owner_writes + 1);
  EXPECT_EQ(requester_l2->backing_write_transactions(), requester_writes + 1);
  EXPECT_FALSE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(requester_alias));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, FreeAdoptsFailedUnmapAndPublishesItsDirtyRequesterByte) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 72;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kDirtyOffset] = std::byte{0x18};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xc9}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id_, access->cache_identity(),
      requester_alias.admission_generation + 1, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();

  uint32_t requester_id = kRequester;
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EIO);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(requester_alias));
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(owner_alias));
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0x18});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                           kDirtyOffset));
  ASSERT_TRUE(KfdPreparedProviderTestAccess::set_line_generation(
      *l2, allocation.va_addr, process_id_, requester_alias.admission_generation));

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xc9});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                            kDirtyOffset));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(requester_alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerClientMappingTest, FreeRetriesClosedAliasBatchAfterGrantPublicationFailure) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_NE(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    host_ptr = process->allocations_.at(allocation.handle).host_ptr;
  }
  ASSERT_NE(host_ptr, nullptr);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  driver_->fail_next_alias_free_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(owner_alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(requester_alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_TRUE(process->gpu_alias_grant_current(requester_alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  map.n_success = 0;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EAGAIN);
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EAGAIN);
  EXPECT_EQ(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EAGAIN);
  EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), -EAGAIN);
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -EAGAIN);

  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(requester_alias));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  EXPECT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, FreeRetriesAfterFinalGrantPublicationFailure) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 48;
  constexpr uint32_t kSiblingOffset = 49;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kDirtyOffset] = std::byte{0x13};
  grant.backing.bytes()[kSiblingOffset] = std::byte{0x37};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id_, access->cache_identity(),
      requester_alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const uint64_t epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  driver_->fail_next_alias_free_final_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -ENOMEM);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(owner_alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(requester_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(process->gpu_alias_grant_current(requester_alias));
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(grant.backing.bytes()[kSiblingOffset], std::byte{0x37});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                            kDirtyOffset));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), epoch);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &retiring = process->allocations_.at(allocation.handle);
    EXPECT_TRUE(retiring.retirement_in_progress);
    EXPECT_TRUE(retiring.grants_retired);
    EXPECT_EQ(retiring.page_table_mapped_bytes, 0u);
    EXPECT_GE(retiring.backing_fd, 0);
    EXPECT_NE(retiring.host_ptr, nullptr);
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -EAGAIN);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(grant.backing.bytes()[kSiblingOffset], std::byte{0x37});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_FALSE(process->allocations_.contains(allocation.handle));
  }
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdPeerBindingTest, ProcessClosePublishesDirtyRequesterLineBeforeRetirement) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr uint32_t kDirtyOffset = 48;

  const uint32_t closing_id = driver_->open_process(/*client_pid=*/4245);
  ASSERT_NE(closing_id, 0u);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(closing_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(requester, aliases->end());
  const auto alias = *requester;
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(closing_id);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kDirtyOffset] = std::byte{0x21};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, closing_id,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();

  driver_->fail_next_alias_close_writeback_for_testing();
  EXPECT_EQ(driver_->close(closing_id), -ENOMEM);
  EXPECT_EQ(driver_->find_process(closing_id), nullptr);
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0x21});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, closing_id,
                                                           kDirtyOffset));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  driver_->fail_next_alias_close_retire_for_testing();
  EXPECT_EQ(driver_->close(closing_id), -ENOMEM);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, closing_id,
                                                            kDirtyOffset));
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(driver_->close(closing_id), 0);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, closing_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(process->gpu_alias_grant_current(alias));
  EXPECT_EQ(driver_->find_process(closing_id), nullptr);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, CloseAllRetainsAndRetriesFailedProcessClose) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(owner, aliases->end());
  const auto alias = *owner;

  driver_->fail_next_alias_close_writeback_for_testing();
  EXPECT_EQ(driver_->close_all_processes(), -ENOMEM);
  EXPECT_EQ(driver_->find_process(process_id_), nullptr);
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(driver_->close_all_processes(), 0);
  EXPECT_FALSE(process->gpu_alias_grant_current(alias));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, FailedCloseKeepsOtherDirtyProcessResolverVisible) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr uint32_t kSourceOffset = 16;
  constexpr uint32_t kImportedOffset = L2Cache::LINE_SIZE + 32;

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = 4096;
  source.gpu_id = kOwner;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args source_map{};
  source_map.handle = source.handle;
  source_map.n_devices = 1;
  source_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &source_map), 0);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4248);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = source.va_addr + 2 * source.size;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = 1;
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);

  const auto source_process = driver_->find_process(process_id_);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(source_process, nullptr);
  ASSERT_NE(importer, nullptr);
  const auto source_aliases = source_process->gpu_canonical_alias_snapshot();
  const auto imported_aliases = importer->gpu_canonical_alias_snapshot();
  const auto source_alias = std::ranges::find_if(*source_aliases, [&](const auto &alias) {
    return alias.gpu_va == source.va_addr && alias.gpu_id == kOwner;
  });
  const auto imported_alias = std::ranges::find_if(*imported_aliases, [&](const auto &alias) {
    return alias.gpu_va == imported.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(source_alias, source_aliases->end());
  ASSERT_NE(imported_alias, imported_aliases->end());
  const auto source_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  const auto imported_handle = machine_->soc(1)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(source_handle);
  ASSERT_TRUE(imported_handle);
  const auto source_access = machine_->soc(1)->gpu_vm().snapshot(*source_handle);
  const auto imported_access = machine_->soc(1)->gpu_vm().snapshot(*imported_handle);
  ASSERT_TRUE(source_access);
  ASSERT_TRUE(imported_access);
  auto backing =
      source_process->gpu_peer_backing_grant(kOwner, source.va_addr, source.size).backing;
  ASSERT_TRUE(backing);
  EXPECT_TRUE(importer->gpu_peer_backing_grant(kOwner, imported.va_addr, source.size)
                  .backing.same_backing(backing));
  backing.bytes()[kSourceOffset] = std::byte{0x11};
  backing.bytes()[kImportedOffset] = std::byte{0x22};
  auto *l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array source_dirty{std::pair<uint32_t, uint8_t>{kSourceOffset, 0xa1}};
  const std::array imported_dirty{std::pair<uint32_t, uint8_t>{32, 0xb2}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, source.va_addr, process_id_, source_access->cache_identity(),
      source_alias->admission_generation, source_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, imported.va_addr + L2Cache::LINE_SIZE, importer_id, imported_access->cache_identity(),
      imported_alias->admission_generation, imported_dirty);

  driver_->fail_next_alias_close_writeback_for_testing();
  EXPECT_EQ(driver_->close(process_id_), -ENOMEM);
  EXPECT_EQ(driver_->find_process(process_id_), nullptr);
  EXPECT_EQ(driver_->close(importer_id), -EAGAIN);
  EXPECT_EQ(driver_->find_process(importer_id), importer);
  EXPECT_EQ(importer->open_ref_count(), 1u);
  EXPECT_TRUE(importer->gpu_alias_grant_current(*imported_alias));
  EXPECT_EQ(backing.bytes()[kSourceOffset], std::byte{0x11});
  EXPECT_EQ(backing.bytes()[kImportedOffset], std::byte{0x22});

  EXPECT_EQ(driver_->close(process_id_), 0);
  EXPECT_EQ(backing.bytes()[kSourceOffset], std::byte{0xa1});
  EXPECT_EQ(backing.bytes()[kImportedOffset], std::byte{0xb2});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, source.va_addr, process_id_,
                                                            kSourceOffset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(
      *l2, imported.va_addr + L2Cache::LINE_SIZE, importer_id, 32));
  EXPECT_EQ(driver_->close(importer_id), 0);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, CloseFlushesOpenDirtyAliasOfPreclaimPendingProcess) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr uint32_t kDirtyOffset = 32;

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = 4096;
  source.gpu_id = kOwner;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args source_map{};
  source_map.handle = source.handle;
  source_map.n_devices = 1;
  source_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &source_map), 0);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4249);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = source.va_addr + 2 * source.size;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = 1;
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);

  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto aliases = importer->gpu_canonical_alias_snapshot();
  const auto alias = std::ranges::find_if(*aliases, [&](const auto &candidate) {
    return candidate.gpu_va == imported.va_addr && candidate.gpu_id == kOwner;
  });
  ASSERT_NE(alias, aliases->end());
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto backing = importer->gpu_peer_backing_grant(kOwner, imported.va_addr, source.size).backing;
  ASSERT_TRUE(backing);
  backing.bytes()[kDirtyOffset] = std::byte{0x21};
  auto *l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xb2}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, imported.va_addr, importer_id,
                                                      access->cache_identity(),
                                                      alias->admission_generation, dirty_bytes);

  driver_->fail_next_alias_close_prepare_for_testing();
  EXPECT_EQ(driver_->close(importer_id), -ENOMEM);
  EXPECT_EQ(driver_->find_process(importer_id), nullptr);
  EXPECT_TRUE(importer->gpu_alias_grant_current(*alias));
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(*alias));
  EXPECT_EQ(backing.bytes()[kDirtyOffset], std::byte{0x21});

  EXPECT_EQ(driver_->close(process_id_), 0);
  EXPECT_EQ(backing.bytes()[kDirtyOffset], std::byte{0xb2});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, imported.va_addr, importer_id,
                                                            kDirtyOffset));
  EXPECT_EQ(driver_->close(importer_id), 0);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, CApiCloseReportsFailureAndRetainsCheckedDestroy) {
  const auto map_alias = [&](uint32_t process_id) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = 4096;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    if (driver_->ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation) != 0) {
      return false;
    }
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kOwner;
    if (driver_->ioctl(process_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported) != 0) {
      return false;
    }
    uint32_t owner_id = kOwner;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    return driver_->ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map) == 0;
  };

  rj_vm_t api{};
  api.vm = machine_;
  ASSERT_TRUE(map_alias(process_id_));
  driver_->fail_next_alias_close_writeback_for_testing();
  EXPECT_EQ(rj_vm_device_close(&api, process_id_), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_EQ(rj_vm_device_close(&api, process_id_), ROCJITSU_STATUS_SUCCESS);

  const uint32_t other_id = driver_->open_process(/*client_pid=*/4246);
  ASSERT_NE(other_id, 0u);
  ASSERT_TRUE(map_alias(other_id));
  driver_->fail_next_alias_close_writeback_for_testing();
  EXPECT_EQ(rj_vm_close_all_devices(&api), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_EQ(rj_vm_close_all_devices(&api), ROCJITSU_STATUS_SUCCESS);

  const uint32_t final_id = driver_->open_process(/*client_pid=*/4247);
  ASSERT_NE(final_id, 0u);
  ASSERT_TRUE(map_alias(final_id));
  auto *checked = new rj_vm_t;
  checked->vm = machine_;
  rj_vm_retain(checked);
  driver_->fail_next_alias_close_writeback_for_testing();
  EXPECT_EQ(rj_vm_destroy_checked(checked), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_FALSE(checked->is_destroyed());
  EXPECT_EQ(rj_vm_destroy_checked(checked), ROCJITSU_STATUS_SUCCESS);
  EXPECT_TRUE(checked->is_destroyed());
  rj_vm_release(checked);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, ProcessCloseSettlesFailedFreeAliasBatch) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr uint32_t kDirtyOffset = 48;
  const uint32_t closing_id = driver_->open_process(/*client_pid=*/4244);
  ASSERT_NE(closing_id, 0u);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(closing_id);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(requester, aliases->end());
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(closing_id);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  auto grant = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(grant.backing);
  grant.backing.bytes()[kDirtyOffset] = std::byte{0x13};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, closing_id,
                                                      access->cache_identity(),
                                                      requester->admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  driver_->fail_next_alias_free_final_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -ENOMEM);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 2u);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_EQ(driver_->close(closing_id), 0);
  EXPECT_EQ(grant.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
}

TEST_F(KfdPeerBindingTest, FreeImportedAllocationDrainsItsAliasesButRetainsSourceBacking) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 96;
  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kBytes;
  source.gpu_id = kOwner;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args source_map{};
  source_map.handle = source.handle;
  source_map.n_devices = 1;
  source_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &source_map), 0);
  const auto source_process = driver_->find_process(process_id_);
  ASSERT_NE(source_process, nullptr);
  auto source_backing =
      source_process->gpu_peer_backing_grant(kOwner, source.va_addr, L2Cache::LINE_SIZE).backing;
  ASSERT_TRUE(source_backing);
  const auto source_aliases = source_process->gpu_canonical_alias_snapshot();
  const auto source_alias = std::ranges::find_if(*source_aliases, [&](const auto &alias) {
    return alias.gpu_va == source.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(source_alias, source_aliases->end());
  const auto source_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(source_handle);
  const auto source_access = machine_->soc(1)->gpu_vm().snapshot(*source_handle);
  ASSERT_TRUE(source_access);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  source_backing.bytes()[kDirtyOffset] = std::byte{0x21};
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, source.va_addr, process_id_, source_access->cache_identity(),
      source_alias->admission_generation, dirty_bytes);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = source.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = ids.size();
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto aliases = importer->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == imported.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == imported.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 4).backing;
  ASSERT_TRUE(imported_backing);
  EXPECT_TRUE(imported_backing.same_backing(source_backing));
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(owner_handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  ASSERT_TRUE(access);
  const std::array spans{MemoryIngressSpan{imported.va_addr, 4, VmAccessKind::Write}};
  auto held_owner = driver_->admit_gpu_alias_ingress(importer_id, kOwner, *access, spans);
  auto held_requester = driver_->hold_alias_ingress_for_testing(requester_alias);
  ASSERT_EQ(held_owner.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held_owner.permit);
  ASSERT_TRUE(held_requester);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, source.va_addr, process_id_,
                                                           kDirtyOffset));
  const uint64_t epoch = machine_->soc(1)->cache_coherence()->current_epoch();

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = imported.handle;
  auto pending = std::async(std::launch::async, [&] {
    return driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(owner_alias) &&
             driver_->alias_ingress_closed_for_testing(requester_alias);
    if (closed || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_TRUE(source_process->gpu_peer_backing_grant(kOwner, source.va_addr, 4)
                  .backing.same_backing(imported_backing));
  held_owner.permit.reset();
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_requester->reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("imported FREE did not finish after both alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_EQ(source_backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, source.va_addr, process_id_,
                                                            kDirtyOffset));
  EXPECT_GT(machine_->soc(1)->cache_coherence()->current_epoch(), epoch);
  EXPECT_FALSE(importer->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(importer->gpu_alias_grant_current(requester_alias));
  EXPECT_TRUE(source_process->gpu_peer_backing_grant(kOwner, source.va_addr, 4)
                  .backing.same_backing(imported_backing));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  free.handle = source.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, ProcessCloseWaitsForImportedOwnerAndRequesterAliasPermits) {
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kBytes;
  source.gpu_id = kOwner;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args source_map{};
  source_map.handle = source.handle;
  source_map.n_devices = 1;
  source_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &source_map), 0);
  const auto source_process = driver_->find_process(process_id_);
  ASSERT_NE(source_process, nullptr);
  const auto source_backing =
      source_process->gpu_peer_backing_grant(kOwner, source.va_addr, 4).backing;
  ASSERT_TRUE(source_backing);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = source.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = ids.size();
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto aliases = importer->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == imported.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == imported.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 4).backing;
  ASSERT_TRUE(imported_backing);
  ASSERT_TRUE(imported_backing.same_backing(source_backing));
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(owner_handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  ASSERT_TRUE(access);
  const std::array spans{MemoryIngressSpan{imported.va_addr, 4, VmAccessKind::Write}};
  auto held_owner = driver_->admit_gpu_alias_ingress(importer_id, kOwner, *access, spans);
  auto held_requester = driver_->hold_alias_ingress_for_testing(requester_alias);
  ASSERT_EQ(held_owner.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held_owner.permit);
  ASSERT_TRUE(held_requester);

  auto pending = std::async(std::launch::async, [&] { return driver_->close(importer_id); });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closing = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closing = importer->event_state_.is_closing() && driver_->find_process(importer_id) == nullptr;
    if (closing || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closing);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (closing) {
    bool op_released = false;
    const auto lock_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < lock_deadline) {
      std::unique_lock op_try(importer->op_mutex_, std::try_to_lock);
      if (op_try.owns_lock()) {
        op_released = true;
        break;
      }
      std::this_thread::yield();
    }
    EXPECT_TRUE(op_released);
    EXPECT_TRUE(importer->gpu_alias_grant_current(owner_alias));
    EXPECT_TRUE(importer->gpu_alias_grant_current(requester_alias));
    EXPECT_TRUE(importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 4)
                    .backing.same_backing(imported_backing));
    {
      std::shared_lock lock(importer->page_table_mutex_);
      EXPECT_TRUE(
          importer->page_table_.contains(imported.va_addr >> rocjitsu::KfdProcess::kPageShift));
    }
  }

  held_owner.permit.reset();
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_requester->reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("process close did not finish after both alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  EXPECT_FALSE(importer->gpu_alias_grant_current(owner_alias));
  EXPECT_FALSE(importer->gpu_alias_grant_current(requester_alias));
  {
    std::shared_lock lock(importer->page_table_mutex_);
    EXPECT_FALSE(
        importer->page_table_.contains(imported.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  EXPECT_TRUE(source_process->gpu_peer_backing_grant(kOwner, source.va_addr, 4)
                  .backing.same_backing(imported_backing));
  EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = source.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdPeerClientMappingTest, OrdinaryMunmapAndMmapDrainEveryLiveAlias) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_NE(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  const auto requester = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(owner, aliases->end());
  ASSERT_NE(requester, aliases->end());
  const auto owner_alias = *owner;
  const auto requester_alias = *requester;
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    host_ptr = process->allocations_.at(allocation.handle).host_ptr;
  }
  ASSERT_NE(host_ptr, nullptr);
  void *untracked =
      ::mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(untracked, MAP_FAILED);

  const auto wait_for_both_closed = [&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      if (driver_->alias_ingress_closed_for_testing(owner_alias) &&
          driver_->alias_ingress_closed_for_testing(requester_alias)) {
        return true;
      }
      std::this_thread::yield();
    }
    return false;
  };
  const auto page_is_mapped = [&] {
    std::shared_lock lock(process->page_table_mutex_);
    return process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
  };

  auto held_owner = driver_->hold_alias_ingress_for_testing(owner_alias);
  auto held_requester = driver_->hold_alias_ingress_for_testing(requester_alias);
  ASSERT_TRUE(held_owner);
  ASSERT_TRUE(held_requester);
  auto pending_unmap = std::async(std::launch::async,
                                  [&] { return driver_->munmap(process_id_, host_ptr, kBytes); });
  const bool unmap_closed = wait_for_both_closed();
  EXPECT_TRUE(unmap_closed);
  EXPECT_EQ(pending_unmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (unmap_closed) {
    EXPECT_TRUE(page_is_mapped());
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_EQ(process->allocations_.at(allocation.handle).host_ptr, host_ptr);
  }
  auto other_map = std::async(std::launch::async, [&] {
    void *mapped = driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(unrelated.mmap_offset));
    return std::pair{mapped, errno};
  });
  // Client mapping completes on another thread after the CU/SDMA permit owner
  // releases its permit. An unrelated allocation waits for op_mutex_, rather
  // than inheriting the first allocation's closed alias as a retryable error.
  EXPECT_EQ(other_map.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  auto untracked_unmap = std::async(
      std::launch::async, [&] { return driver_->munmap(process_id_, untracked, kBytes); });
  EXPECT_EQ(untracked_unmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_owner->reset();
  EXPECT_EQ(pending_unmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_requester->reset();
  if (pending_unmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("ordinary munmap did not finish after alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending_unmap.get(), 0);
  if (other_map.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("unrelated mmap did not finish after alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  const auto [other_host_ptr, other_map_errno] = other_map.get();
  EXPECT_NE(other_host_ptr, MAP_FAILED) << other_map_errno;
  if (untracked_unmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("untracked munmap did not finish after alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(untracked_unmap.get(), -ENOENT);
  EXPECT_EQ(::munmap(untracked, kBytes), 0);
  EXPECT_FALSE(page_is_mapped());
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(owner_alias));
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(requester_alias));

  held_owner = driver_->hold_alias_ingress_for_testing(owner_alias);
  held_requester = driver_->hold_alias_ingress_for_testing(requester_alias);
  ASSERT_TRUE(held_owner);
  ASSERT_TRUE(held_requester);
  auto pending_map = std::async(std::launch::async, [&] {
    return driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                         static_cast<off_t>(allocation.mmap_offset));
  });
  const bool map_closed = wait_for_both_closed();
  EXPECT_TRUE(map_closed);
  EXPECT_EQ(pending_map.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (map_closed) {
    EXPECT_FALSE(page_is_mapped());
  }
  auto other_unmap = std::async(
      std::launch::async, [&] { return driver_->munmap(process_id_, other_host_ptr, kBytes); });
  EXPECT_EQ(other_unmap.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_owner->reset();
  EXPECT_EQ(pending_map.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  held_requester->reset();
  if (pending_map.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("ordinary mmap did not finish after alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_NE(pending_map.get(), MAP_FAILED);
  if (other_unmap.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("unrelated munmap did not finish after alias permits left\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(other_unmap.get(), 0);
  EXPECT_TRUE(page_is_mapped());
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(owner_alias));
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(requester_alias));

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = unrelated.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdPeerClientMappingTest, OrdinaryMunmapPublishesDirtyRequesterByteAndRetries) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 48;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_NE(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
  });
  ASSERT_NE(found, aliases->end());
  const auto alias = *found;
  const auto vmid = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(vmid);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.backing);
  backing.backing.bytes()[kDirtyOffset] = std::byte{0x21};
  auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id_,
                                                      access->cache_identity(),
                                                      alias.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    host_ptr = process->allocations_.at(allocation.handle).host_ptr;
  }
  ASSERT_NE(host_ptr, nullptr);
  const auto page_is_mapped = [&] {
    std::shared_lock lock(process->page_table_mutex_);
    return process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
  };

  driver_->fail_next_alias_mapping_writeback_for_testing();
  EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), -ENOMEM);
  EXPECT_TRUE(page_is_mapped());
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0x21});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                           kDirtyOffset));
  EXPECT_EQ(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EAGAIN);
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));

  driver_->fail_next_alias_mapping_retire_for_testing();
  EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), -ENOMEM);
  EXPECT_TRUE(page_is_mapped());
  EXPECT_TRUE(process->gpu_alias_grant_current(alias));
  EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                            kDirtyOffset));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);

  EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), 0);
  EXPECT_FALSE(page_is_mapped());
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdPeerClientMappingTest, FreeAndCloseSettleFailedOrdinaryMunmap) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 48;

  for (bool final_close : {false, true}) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    ASSERT_NE(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                            static_cast<off_t>(allocation.mmap_offset)),
              MAP_FAILED);
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kOwner;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    uint32_t requester_id = kRequester;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

    const auto process = driver_->find_process(process_id_);
    ASSERT_NE(process, nullptr);
    const auto aliases = process->gpu_canonical_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kRequester;
    });
    ASSERT_NE(found, aliases->end());
    const auto alias = *found;
    const auto vmid = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
    ASSERT_TRUE(vmid);
    const auto access = machine_->soc(0)->gpu_vm().snapshot(*vmid);
    ASSERT_TRUE(access);
    auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
    ASSERT_TRUE(backing.backing);
    backing.backing.bytes()[kDirtyOffset] = std::byte{0x21};
    auto *l2 = machine_->soc(0)->xcd(0)->l2_cache();
    ASSERT_NE(l2, nullptr);
    const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
    KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id_,
                                                        access->cache_identity(),
                                                        alias.admission_generation, dirty_bytes);
    const uint64_t writes = l2->backing_write_transactions();
    void *host_ptr = nullptr;
    {
      std::lock_guard lock(process->alloc_mutex_);
      host_ptr = process->allocations_.at(allocation.handle).host_ptr;
    }
    ASSERT_NE(host_ptr, nullptr);

    driver_->fail_next_alias_mapping_retire_for_testing();
    EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), -ENOMEM);
    EXPECT_TRUE(process->gpu_alias_grant_current(alias));
    EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(alias));
    EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
    EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id_,
                                                              kDirtyOffset));
    EXPECT_EQ(l2->backing_write_transactions(), writes + 1);

    if (final_close) {
      ASSERT_EQ(driver_->close(process_id_), 0);
      process_id_ = 0;
    } else {
      kfd_ioctl_free_memory_of_gpu_args free{};
      free.handle = allocation.handle;
      ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    }
    EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
    EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
    EXPECT_FALSE(process->gpu_alias_grant_current(alias));
    EXPECT_FALSE(driver_->alias_ingress_closed_for_testing(alias));
    EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  }
}

TEST_F(KfdPeerClientMappingTest, UnmapRetriesClosedGenerationAfterPublicationFailure) {
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_NE(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(found, aliases->end());
  const auto old_alias = *found;
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  const std::array spans{MemoryIngressSpan{allocation.va_addr, 4, VmAccessKind::Write}};

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  driver_->fail_next_alias_unmap_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
  EXPECT_EQ(unmap.n_success, 0u);
  EXPECT_TRUE(process->gpu_alias_grant_current(old_alias));
  EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans).outcome,
            VmAccessOutcome::Unavailable);
  EXPECT_FALSE(driver_->reopen_gpu_alias_ingress(old_alias));
  EXPECT_EQ(driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EAGAIN);
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_EQ(process->allocations_.at(allocation.handle).page_table_mapped_bytes, 0u);
    host_ptr = process->allocations_.at(allocation.handle).host_ptr;
  }
  EXPECT_EQ(driver_->munmap(process_id_, host_ptr, kBytes), -EAGAIN);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }

  // A duplicate MAP must not restore the PTE while the old grant's gate is
  // closed; UNMAP still needs to retire that same generation on retry.
  map.n_success = 0;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EAGAIN);
  EXPECT_EQ(map.n_success, 0u);
  EXPECT_TRUE(process->gpu_alias_grant_current(old_alias));
  EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans).outcome,
            VmAccessOutcome::Unavailable);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }

  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_FALSE(process->gpu_alias_grant_current(old_alias));
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto remapped = process->gpu_canonical_alias_snapshot();
  const auto fresh = std::ranges::find_if(*remapped, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(fresh, remapped->end());
  EXPECT_NE(fresh->admission_generation, old_alias.admission_generation);
  EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id_, kOwner, *access, spans).outcome,
            VmAccessOutcome::Complete);
}

TEST_F(KfdPeerBindingTest, FreeDiscardsAbandonedFailedUnmapGeneration) {
  constexpr size_t kBytes = 4096;
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);

  for (int attempt = 0; attempt < 3; ++attempt) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kOwner;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    uint32_t owner_id = kOwner;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    const auto aliases = process->gpu_canonical_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
    });
    ASSERT_NE(found, aliases->end());
    const auto old_alias = *found;

    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = allocation.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    driver_->fail_next_alias_unmap_publish_for_testing();
    EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
    EXPECT_EQ(unmap.n_success, 0u);
    EXPECT_TRUE(process->gpu_alias_grant_current(old_alias));
    EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 1u);

    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
    EXPECT_FALSE(process->gpu_alias_grant_current(old_alias));
    EXPECT_FALSE(process->gpu_access_grant(kOwner, allocation.va_addr, 4).allowed);
    EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  }
}

TEST_F(KfdPeerBindingTest, ProcessCloseSettlesFailedUnmapGeneration) {
  constexpr size_t kBytes = 4096;

  for (int attempt = 0; attempt < 3; ++attempt) {
    const uint32_t closing_id = driver_->open_process(/*client_pid=*/4243 + attempt);
    ASSERT_NE(closing_id, 0u);
    const auto process = driver_->find_process(closing_id);
    ASSERT_NE(process, nullptr);
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kOwner;
    ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    uint32_t owner_id = kOwner;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    ASSERT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    const auto aliases = process->gpu_canonical_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
    });
    ASSERT_NE(found, aliases->end());
    const auto old_alias = *found;

    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = allocation.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    driver_->fail_next_alias_unmap_publish_for_testing();
    EXPECT_EQ(driver_->ioctl(closing_id, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -ENOMEM);
    EXPECT_EQ(unmap.n_success, 0u);
    EXPECT_TRUE(process->gpu_alias_grant_current(old_alias));
    EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 1u);

    ASSERT_EQ(driver_->close(closing_id), 0);
    EXPECT_EQ(driver_->find_process(closing_id), nullptr);
    EXPECT_FALSE(process->gpu_alias_grant_current(old_alias));
    EXPECT_FALSE(process->gpu_access_grant(kOwner, allocation.va_addr, 4).allowed);
    EXPECT_EQ(driver_->tracked_alias_ingress_generations_for_testing(), 0u);
  }
}

class KfdMissingPeerRouteTest : public KfdTwoRequesterBindingTest {
protected:
  bool connect_second_requester() const override { return false; }
};

TEST_F(KfdTwoRequesterBindingTest, CanonicalAliasSnapshotFollowsGpuGrantsAndBackingLifetime) {
  constexpr size_t kBytes = 4096;
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto find_alias =
      [](const rocjitsu::KfdProcess::GpuAliasSnapshot &snapshot, uint64_t va,
         uint32_t gpu_id) -> std::optional<rocjitsu::KfdProcess::GpuAliasRecord> {
    const auto it = std::ranges::find_if(
        snapshot, [&](const auto &alias) { return alias.gpu_va == va && alias.gpu_id == gpu_id; });
    if (it == snapshot.end()) {
      return std::nullopt;
    }
    return *it;
  };
  const auto map_gpu = [&](uint32_t pid, uint64_t handle, uint32_t gpu_id) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    return driver_->ioctl(pid, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
  };
  const auto unmap_gpu = [&](uint32_t pid, uint64_t handle, uint32_t gpu_id) {
    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    return driver_->ioctl(pid, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  };

  kfd_ioctl_alloc_memory_of_gpu_args first{};
  first.size = kBytes;
  first.gpu_id = kOwner;
  first.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &first), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = first.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  EXPECT_TRUE(process->gpu_canonical_alias_snapshot()->empty()); // Export alone is not a MAP grant.
  EXPECT_FALSE(process->gpu_peer_backing_grant(kOwner, first.va_addr, 1).backing);

  ASSERT_EQ(map_gpu(process_id_, first.handle, kOwner), 0);
  const auto owner_alias =
      find_alias(*process->gpu_canonical_alias_snapshot(), first.va_addr, kOwner);
  ASSERT_TRUE(owner_alias);
  EXPECT_NE(owner_alias->backing_id, 0u);
  const auto owner_lease = process->gpu_peer_backing_grant(kOwner, first.va_addr, kBytes).backing;
  ASSERT_TRUE(owner_lease);
  EXPECT_EQ(owner_alias->backing_id, owner_lease.backing_id());
  EXPECT_EQ(owner_alias->process_id, process_id_);
  EXPECT_NE(owner_alias->process_incarnation, 0u);
  EXPECT_EQ(owner_alias->backing_offset, 0u);
  EXPECT_EQ(owner_alias->extent, kBytes);
  EXPECT_EQ(owner_lease.file_offset(), 0u);
  EXPECT_EQ(owner_lease.size(), kBytes);
  EXPECT_NE(owner_alias->admission_generation, 0u);

  kfd_ioctl_ipc_export_handle_args exported_again{};
  exported_again.handle = first.handle;
  exported_again.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported_again), 0);
  const auto repeated_alias =
      find_alias(*process->gpu_canonical_alias_snapshot(), first.va_addr, kOwner);
  ASSERT_TRUE(repeated_alias);
  EXPECT_EQ(repeated_alias->backing_id, owner_alias->backing_id);
  EXPECT_EQ(repeated_alias->admission_generation, owner_alias->admission_generation);

  kfd_ioctl_alloc_memory_of_gpu_args second{};
  second.size = kBytes;
  second.gpu_id = kOwner;
  second.flags = first.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &second), 0);
  ASSERT_EQ(map_gpu(process_id_, second.handle, kOwner), 0);
  kfd_ioctl_ipc_export_handle_args second_export{};
  second_export.handle = second.handle;
  second_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &second_export), 0);
  const auto second_alias =
      find_alias(*process->gpu_canonical_alias_snapshot(), second.va_addr, kOwner);
  ASSERT_TRUE(second_alias);
  EXPECT_NE(second_alias->backing_id, owner_alias->backing_id);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = first.va_addr + 4 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_NE(imported.va_addr, first.va_addr);
  EXPECT_TRUE(importer->gpu_canonical_alias_snapshot()->empty());
  ASSERT_EQ(map_gpu(importer_id, imported.handle, kOwner), 0);
  const auto imported_alias =
      find_alias(*importer->gpu_canonical_alias_snapshot(), imported.va_addr, kOwner);
  ASSERT_TRUE(imported_alias);
  EXPECT_EQ(imported_alias->backing_id, owner_alias->backing_id);
  EXPECT_NE(imported_alias->process_incarnation, owner_alias->process_incarnation);
  EXPECT_NE(imported_alias->admission_generation, 0u);
  kfd_ioctl_ipc_import_handle_args imported_again{};
  std::copy(std::begin(exported_again.share_handle), std::end(exported_again.share_handle),
            std::begin(imported_again.share_handle));
  imported_again.gpu_id = kOwner;
  imported_again.va_addr = first.va_addr + 5 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported_again), 0);
  EXPECT_FALSE(
      find_alias(*importer->gpu_canonical_alias_snapshot(), imported_again.va_addr, kOwner));
  ASSERT_EQ(map_gpu(importer_id, imported_again.handle, kOwner), 0);
  const auto second_import =
      find_alias(*importer->gpu_canonical_alias_snapshot(), imported_again.va_addr, kOwner);
  ASSERT_TRUE(second_import);
  EXPECT_EQ(second_import->backing_id, owner_alias->backing_id);
  EXPECT_NE(second_import->admission_generation, imported_alias->admission_generation);
  const auto first_view =
      process->gpu_peer_backing_grant(kOwner, first.va_addr, 1).backing.retain_backing_range();
  const auto imported_view =
      importer->gpu_peer_backing_grant(kOwner, imported.va_addr, 1).backing.retain_backing_range();
  EXPECT_EQ(first_view.storage.backing_id(), owner_alias->backing_id);
  EXPECT_EQ(imported_view.storage.backing_id(), owner_alias->backing_id);

  ASSERT_EQ(map_gpu(process_id_, first.handle, kFirstRequester), 0);
  ASSERT_EQ(map_gpu(process_id_, first.handle, kSecondRequester), 0);
  const auto old_snapshot = process->gpu_canonical_alias_snapshot();
  const auto first_peer = find_alias(*old_snapshot, first.va_addr, kFirstRequester);
  const auto second_peer = find_alias(*old_snapshot, first.va_addr, kSecondRequester);
  ASSERT_TRUE(first_peer);
  ASSERT_TRUE(second_peer);
  EXPECT_NE(first_peer->admission_generation, second_peer->admission_generation);
  ASSERT_EQ(unmap_gpu(process_id_, first.handle, kFirstRequester), 0);
  const auto after_unmap = process->gpu_canonical_alias_snapshot();
  EXPECT_FALSE(find_alias(*after_unmap, first.va_addr, kFirstRequester));
  EXPECT_TRUE(find_alias(*after_unmap, first.va_addr, kSecondRequester));
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_EQ(process->allocations_.at(first.handle).page_table_mapped_bytes, kBytes);
  }
  EXPECT_TRUE(find_alias(*old_snapshot, first.va_addr, kFirstRequester));
  ASSERT_EQ(map_gpu(process_id_, first.handle, kFirstRequester), 0);
  const auto remapped =
      find_alias(*process->gpu_canonical_alias_snapshot(), first.va_addr, kFirstRequester);
  ASSERT_TRUE(remapped);
  EXPECT_EQ(remapped->backing_id, owner_alias->backing_id);
  EXPECT_NE(remapped->admission_generation, first_peer->admission_generation);

  kfd_ioctl_alloc_memory_of_gpu_args ineligible{};
  ineligible.size = kBytes;
  ineligible.gpu_id = kOwner;
  ineligible.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ineligible), 0);
  ASSERT_EQ(map_gpu(process_id_, ineligible.handle, kOwner), 0);
  kfd_ioctl_ipc_export_handle_args ineligible_export{};
  ineligible_export.handle = ineligible.handle;
  ineligible_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &ineligible_export), 0);
  EXPECT_FALSE(find_alias(*process->gpu_canonical_alias_snapshot(), ineligible.va_addr, kOwner));

  auto retained = owner_lease;
  ASSERT_TRUE(retained);
  retained.bytes()[0] = std::byte{0x5a};
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = first.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(find_alias(*process->gpu_canonical_alias_snapshot(), first.va_addr, kOwner));
  EXPECT_FALSE(
      find_alias(*process->gpu_canonical_alias_snapshot(), first.va_addr, kFirstRequester));
  EXPECT_TRUE(find_alias(*old_snapshot, first.va_addr, kFirstRequester));
  EXPECT_TRUE(find_alias(*importer->gpu_canonical_alias_snapshot(), imported.va_addr, kOwner));
  EXPECT_EQ(retained.bytes()[0], std::byte{0x5a});

  kfd_ioctl_alloc_memory_of_gpu_args reused{};
  reused.va_addr = first.va_addr;
  reused.size = kBytes;
  reused.gpu_id = kOwner;
  reused.flags = first.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &reused), 0);
  ASSERT_EQ(reused.va_addr, first.va_addr);
  EXPECT_FALSE(find_alias(*process->gpu_canonical_alias_snapshot(), reused.va_addr, kOwner));
  ASSERT_EQ(map_gpu(process_id_, reused.handle, kOwner), 0);
  kfd_ioctl_ipc_export_handle_args reused_export{};
  reused_export.handle = reused.handle;
  reused_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &reused_export), 0);
  const auto reused_alias =
      find_alias(*process->gpu_canonical_alias_snapshot(), reused.va_addr, kOwner);
  ASSERT_TRUE(reused_alias);
  EXPECT_NE(reused_alias->backing_id, owner_alias->backing_id);
  EXPECT_NE(reused_alias->admission_generation, owner_alias->admission_generation);
  const auto old_owner_alias = find_alias(*old_snapshot, first.va_addr, kOwner);
  ASSERT_TRUE(old_owner_alias);
  EXPECT_EQ(old_owner_alias->backing_id, owner_alias->backing_id);

  free.handle = imported.handle;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(find_alias(*importer->gpu_canonical_alias_snapshot(), imported.va_addr, kOwner));
  EXPECT_TRUE(
      find_alias(*importer->gpu_canonical_alias_snapshot(), imported_again.va_addr, kOwner));
  free.handle = imported_again.handle;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_TRUE(importer->gpu_canonical_alias_snapshot()->empty());
  ASSERT_EQ(driver_->close(importer_id), 0);
  ASSERT_EQ(driver_->close(process_id_), 0);
  EXPECT_TRUE(process->gpu_canonical_alias_snapshot()->empty());
  EXPECT_TRUE(find_alias(*old_snapshot, first.va_addr, kFirstRequester));
  EXPECT_EQ(retained.backing_id(), owner_alias->backing_id);
  EXPECT_EQ(retained.bytes()[0], std::byte{0x5a});
}

TEST_F(KfdMissingPeerRouteTest, PublicPeerMapRejectsAbsentSameNodeRouteBeforePublishingGrant) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  ASSERT_TRUE(process->gpu_peer_backing_grant(kOwner, allocation.va_addr, 4).backing);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  ASSERT_TRUE(endpoint->can_route(kFirstRequester, kOwner));
  ASSERT_FALSE(endpoint->can_route(kSecondRequester, kOwner));

  uint32_t requester_id = kSecondRequester;
  map.n_success = 0;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 0u);
  EXPECT_FALSE(process->gpu_access_grant(kSecondRequester, allocation.va_addr, 4).allowed);
  EXPECT_FALSE(process->gpu_peer_backing_grant(kSecondRequester, allocation.va_addr, 4).backing);
  EXPECT_TRUE(process->gpu_access_grant(kOwner, allocation.va_addr, 4).allowed);

  requester_id = kFirstRequester;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 1u);
  EXPECT_TRUE(process->gpu_peer_backing_grant(kFirstRequester, allocation.va_addr, 4).backing);
  EXPECT_FALSE(process->gpu_access_grant(kSecondRequester, allocation.va_addr, 4).allowed);
}

TEST_F(KfdTwoRequesterBindingTest, PublicPeerMapsRemainIndependentAcrossRequesterUnmap) {
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 32;
  const std::array<std::byte, 4> initial{std::byte{0x12}, std::byte{0x34}, std::byte{0x56},
                                         std::byte{0x78}};
  const std::array<std::byte, 4> updated{std::byte{0x87}, std::byte{0x65}, std::byte{0x43},
                                         std::byte{0x21}};

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto generation_for = [&](uint32_t gpu_id) -> uint64_t {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &generations = process->allocations_.at(allocation.handle).admission_generations;
    const auto it = generations.find(gpu_id);
    return it == generations.end() ? 0 : it->second;
  };
  const auto owner_backing =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, initial.size()).backing;
  ASSERT_TRUE(owner_backing);
  std::ranges::copy(initial, owner_backing.bytes().begin());
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  ASSERT_TRUE(endpoint->can_route(kFirstRequester, kOwner));
  ASSERT_TRUE(endpoint->can_route(kSecondRequester, kOwner));

  const auto first_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  const auto second_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(first_handle);
  ASSERT_TRUE(second_handle);
  const auto first_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*first_handle);
  const auto second_access = machine_->soc(1)->gpu_vm().snapshot_pinned(*second_handle);
  ASSERT_TRUE(first_access);
  ASSERT_TRUE(second_access);
  const auto route = [&](const rocjitsu::amdgpu::GpuVmAccess &access) {
    return access.classify_data_route(allocation.va_addr + kOffset, initial.size(),
                                      VmAccessKind::Read);
  };
  EXPECT_EQ(route(*first_access), VmDataRoute::Faulted);
  EXPECT_EQ(route(*second_access), VmDataRoute::Faulted);

  uint32_t requester_id = kFirstRequester;
  map.n_success = 0;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const uint64_t first_generation = generation_for(kFirstRequester);
  ASSERT_NE(first_generation, 0u);
  EXPECT_EQ(route(*first_access), VmDataRoute::Deferred);
  EXPECT_EQ(route(*second_access), VmDataRoute::Faulted);

  requester_id = kSecondRequester;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const uint64_t second_generation = generation_for(kSecondRequester);
  ASSERT_NE(second_generation, 0u);
  EXPECT_EQ(route(*first_access), VmDataRoute::Deferred);
  EXPECT_EQ(route(*second_access), VmDataRoute::Deferred);

  const auto read_peer = [&](const rocjitsu::amdgpu::GpuVmAccess &access) {
    std::array<std::byte, 4> observed{};
    std::size_t progress = 0;
    rocjitsu::amdgpu::VmTransferToken token;
    VmAccessOutcome outcome = access.read(allocation.va_addr + kOffset, observed, progress, token);
    for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
      EXPECT_TRUE(engine_.step());
      outcome = access.read(allocation.va_addr + kOffset, observed, progress, token);
    }
    EXPECT_EQ(outcome, VmAccessOutcome::Complete);
    EXPECT_EQ(progress, observed.size());
    return observed;
  };
  EXPECT_EQ(read_peer(*first_access), initial);
  EXPECT_EQ(read_peer(*second_access), initial);
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  requester_id = kFirstRequester;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(route(*first_access), VmDataRoute::Faulted);
  EXPECT_EQ(route(*second_access), VmDataRoute::Deferred);
  EXPECT_EQ(generation_for(kFirstRequester), 0u);
  EXPECT_EQ(generation_for(kSecondRequester), second_generation);

  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome =
      second_access->write(allocation.va_addr + kOffset, updated, progress, token);
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = second_access->write(allocation.va_addr + kOffset, updated, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, updated.size());
  EXPECT_TRUE(std::ranges::equal(owner_backing.bytes(), updated));
  EXPECT_EQ(endpoint->diagnostics().effects, 3u);

  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_NE(generation_for(kFirstRequester), first_generation);
  EXPECT_EQ(generation_for(kSecondRequester), second_generation);
  EXPECT_EQ(route(*first_access), VmDataRoute::Deferred);
  EXPECT_EQ(read_peer(*first_access), updated);
  EXPECT_EQ(endpoint->diagnostics().effects, 4u);
}

} // namespace rocjitsu::kfd_test
