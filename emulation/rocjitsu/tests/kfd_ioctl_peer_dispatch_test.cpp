// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "decode_test_util.h"
#include "kfd_ioctl_peer_test_util.h"

#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/tensor_dma.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/host_signal_wait.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_side_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "hsa/hsa.h"
RJ_DIAGNOSTIC_POP

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace rocjitsu::kfd_test {

uint32_t build_branch_word(rocjitsu::IsaFamily arch) {
  auto word = rocjitsu::build_s_branch(-1, arch);
  if (word.failed()) {
    ADD_FAILURE() << "cannot encode branch for KFD test";
    std::abort();
  }
  return word.value();
}

TEST_F(KfdPeerBindingTest, ControlledOwnerCuStoreUsesLocalEffect) {
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kInitialWord = 0x12345678u;
  constexpr uint32_t kStoredWord = 0x87654321u;
  constexpr size_t kOffset = 32;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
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

  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto backing = process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, 4);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data(), &kInitialWord, sizeof(kInitialWord));

  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u);
  code[0] = 0xC0420080u; // s_store_dword s2, s[0:1], 0x0
  code[1] = 0;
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

  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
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
  const uint64_t address = allocation.va_addr + kOffset;
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(address));
  cu->write_sgpr(wave->sgpr_alloc().base + 1, static_cast<uint32_t>(address >> 32));
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kStoredWord);
  const auto before = machine_->peer_memory_fabric()->diagnostics();
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, before.submissions + 1);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, before.effects);
  uint32_t observed = 0;
  std::memcpy(&observed, backing.backing.data(), sizeof(observed));
  EXPECT_EQ(observed, kInitialWord);
  for (unsigned attempt = 0; attempt < 16 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
       ++attempt) {
    ASSERT_TRUE(engine_.step());
    cu->step();
  }
  EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  std::memcpy(&observed, backing.backing.data(), sizeof(observed));
  EXPECT_EQ(observed, kStoredWord);
  const auto after = machine_->peer_memory_fabric()->diagnostics();
  EXPECT_EQ(after.effects, before.effects + 1);
  EXPECT_EQ(after.request_messages, before.request_messages);
  EXPECT_EQ(after.response_messages, before.response_messages);
  process->unmap_pages(code_va, kBytes);
}

TEST_F(KfdCdna5PeerBindingTest, ControlledOwnerSdmaWriteAndFillPreserveDisjointDirtyLine) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 64;
  constexpr size_t kCancelledOffset = 256;
  constexpr uint32_t kInitial = 0x12345678u;
  constexpr uint32_t kWritten = 0x87654321u;
  constexpr uint32_t kFilled = 0xa1b2c3d4u;
  constexpr uint32_t kCancelledInitial = 0x13579bdfu;
  constexpr uint32_t kCancelledWrite = 0x2468ace0u;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
  uint32_t gpu_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  gpu_id = kRequester;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto owner_backing = process->gpu_peer_backing_grant(kOwner, allocation.va_addr, kBytes);
  ASSERT_TRUE(owner_backing.admission.first_controlled_local_write_candidate);
  ASSERT_TRUE(owner_backing.backing);
  const auto requester_backing =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(requester_backing.admission.cacheable);
  ASSERT_TRUE(requester_backing.backing.same_backing(owner_backing.backing));
  std::memcpy(owner_backing.backing.data() + kOffset, &kInitial, sizeof(kInitial));
  std::memcpy(owner_backing.backing.data() + kCancelledOffset, &kCancelledInitial,
              sizeof(kCancelledInitial));
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::line_clean_or_invalid(*owner_l2, allocation.va_addr,
                                                                   process_id_));
  ASSERT_TRUE(KfdPreparedProviderTestAccess::line_clean_or_invalid(
      *owner_l2, allocation.va_addr + kCancelledOffset, process_id_));

  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u);
  code[0] = 0xEE050004u; // gfx1250 global_load_b32 v1, v0, s[4:5].
  code[1] = 0x00000001u;
  code[2] = 0x00000000u;
  // Keep the requester wave in mapped code while the engine services SDMA.
  code[3] = build_branch_word(machine_->soc(0)->arch());
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  ASSERT_EQ(process->map_pages(code_va, code.data(), kBytes, Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*requester_handle);
  wave->set_exec(1);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  const auto read_requester = [&](uint32_t expected) {
    wave->pc = code_va;
    const uint64_t address = allocation.va_addr + kOffset;
    cu->write_sgpr(wave->sgpr_alloc().base + 4, static_cast<uint32_t>(address));
    cu->write_sgpr(wave->sgpr_alloc().base + 5, static_cast<uint32_t>(address >> 32));
    cu->write_vgpr(wave->vgpr_alloc().base, 0, 0);
    cu->write_vgpr(wave->vgpr_alloc().base + 1, 0, 0);
    cu->step();
    for (unsigned attempt = 0;
         attempt < 32 && cu->read_vgpr(wave->vgpr_alloc().base + 1, 0) != expected; ++attempt) {
      (void)engine_.step();
      cu->step();
    }
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 1, 0), expected);
  };
  read_requester(kInitial);
  const uint64_t after_fill = endpoint->diagnostics().effects;
  ASSERT_EQ(after_fill, 1u);
  read_requester(kInitial);
  ASSERT_EQ(endpoint->diagnostics().effects, after_fill)
      << "the requester CU must hold a real vector cache hit";

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  ASSERT_TRUE(driver_->enable_cacheable_peer_allocation_for_testing(process_id_, unrelated.handle));
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args unrelated_map{};
  unrelated_map.handle = unrelated.handle;
  unrelated_map.n_devices = 1;
  unrelated_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &unrelated_map), 0);
  kfd_ioctl_ipc_export_handle_args unrelated_export{};
  unrelated_export.handle = unrelated.handle;
  unrelated_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &unrelated_export), 0);
  const auto unrelated_grant =
      process->gpu_peer_backing_grant(kOwner, unrelated.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(unrelated_grant.admission.first_controlled_local_write_candidate);
  ASSERT_TRUE(unrelated_grant.backing);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto unrelated_alias = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_id == kOwner && alias.gpu_va == unrelated.va_addr;
  });
  ASSERT_NE(unrelated_alias, aliases->end());
  const auto owner_live = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(owner_live);
  constexpr uint32_t kUnrelatedOffset = 8;
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kUnrelatedOffset, 0x6d}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, unrelated.va_addr, process_id_, owner_live->cache_identity(),
      unrelated_alias->admission_generation, dirty_bytes);
  ASSERT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0});
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kUnrelatedOffset));
  const uint64_t backing_writes = owner_l2->backing_write_transactions();
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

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
    ASSERT_EQ(process->map_pages(address, page, kBytes, Mtype::UC,
                                 rocjitsu::KfdProcess::HostExtentOwner::Driver),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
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
  const auto publish_write = [&](size_t word_offset, size_t offset, uint32_t value) {
    const uint64_t address = allocation.va_addr + offset;
    ring[word_offset] = 2; // SDMA_OP_WRITE, linear form.
    ring[word_offset + 1] = static_cast<uint32_t>(address);
    ring[word_offset + 2] = static_cast<uint32_t>(address >> 32);
    ring[word_offset + 3] = 0; // One DWORD.
    ring[word_offset + 4] = value;
    const uint64_t producer = (word_offset + 5) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    return producer;
  };
  const auto publish_fill = [&](size_t word_offset, size_t offset, uint32_t pattern) {
    const uint64_t address = allocation.va_addr + offset;
    ring[word_offset] = 11; // SDMA_OP_CONST_FILL.
    ring[word_offset + 1] = static_cast<uint32_t>(address);
    ring[word_offset + 2] = static_cast<uint32_t>(address >> 32);
    ring[word_offset + 3] = pattern;
    ring[word_offset + 4] = sizeof(uint32_t) - 1;
    const uint64_t producer = (word_offset + 5) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    return producer;
  };
  const auto backing_word = [&](size_t offset) {
    uint32_t word = 0;
    std::memcpy(&word, owner_backing.backing.data() + offset, sizeof(word));
    return word;
  };

  const auto before = endpoint->diagnostics();
  const uint64_t first_cursor = publish_write(0, kOffset, kWritten);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), 0u);
  EXPECT_EQ(backing_word(kOffset), kInitial);
  ASSERT_EQ(endpoint->diagnostics().submissions, before.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects);
  ASSERT_TRUE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                                   [&] { EXPECT_TRUE(engine_.step()); }));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), first_cursor);
  EXPECT_EQ(backing_word(kOffset), kWritten);
  const auto after_write = endpoint->diagnostics();
  EXPECT_EQ(after_write.submissions, before.submissions + 1);
  EXPECT_EQ(after_write.effects, before.effects + 1);
  EXPECT_EQ(after_write.request_messages, before.request_messages);
  EXPECT_EQ(after_write.response_messages, before.response_messages);
  EXPECT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kUnrelatedOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), backing_writes);
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  ASSERT_TRUE(scheduler.synchronize_host_queue_for_test(process_id_, queue.queue_id));
  EXPECT_EQ(endpoint->diagnostics().effects, after_write.effects);
  EXPECT_EQ(backing_word(kOffset), kWritten);

  read_requester(kWritten);
  EXPECT_EQ(endpoint->diagnostics().effects, after_write.effects + 1)
      << "the requester CU must refetch the new canonical word";

  const auto before_fill_packet = endpoint->diagnostics();
  const uint64_t fill_cursor = publish_fill(5, kOffset, kFilled);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), first_cursor);
  EXPECT_EQ(backing_word(kOffset), kWritten);
  ASSERT_EQ(endpoint->diagnostics().submissions, before_fill_packet.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_fill_packet.effects);
  ASSERT_TRUE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                                   [&] { EXPECT_TRUE(engine_.step()); }));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), fill_cursor);
  EXPECT_EQ(backing_word(kOffset), kFilled);
  EXPECT_EQ(endpoint->diagnostics().effects, before_fill_packet.effects + 1);
  EXPECT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kUnrelatedOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), backing_writes);
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  read_requester(kFilled);
  EXPECT_EQ(endpoint->diagnostics().effects, before_fill_packet.effects + 2)
      << "the requester CU must refetch the filled word";

  const auto before_cancel = endpoint->diagnostics();
  publish_write(10, kCancelledOffset, kCancelledWrite);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), fill_cursor);
  EXPECT_EQ(backing_word(kCancelledOffset), kCancelledInitial);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_cancel.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_cancel.effects);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  for (unsigned step = 0; step < 4; ++step) {
    ASSERT_TRUE(engine_.step());
  }
  EXPECT_EQ(endpoint->diagnostics().effects, before_cancel.effects);
  EXPECT_EQ(endpoint->diagnostics().request_messages, before_cancel.request_messages);
  EXPECT_EQ(endpoint->diagnostics().response_messages, before_cancel.response_messages);
  EXPECT_EQ(backing_word(kCancelledOffset), kCancelledInitial);
  EXPECT_EQ(backing_word(kOffset), kFilled);
  EXPECT_EQ(unrelated_grant.backing.bytes()[kUnrelatedOffset], std::byte{0});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kUnrelatedOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), backing_writes);
  process->unmap_pages(code_va, kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kBytes);
}

TEST_F(KfdCdna5PeerBindingTest, ControlledOwnerSdmaCopyAndFillRefreshCachedRequester) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 64;
  constexpr size_t kCancelledOffset = 256;
  constexpr uint32_t kFillPattern = 0x87654321u;
  constexpr uint32_t kMutatedSource = 0x0badf00du;
  constexpr uint32_t kCancelledPattern = 0xdeadbeefu;
  constexpr uint32_t kCancelledInitial = 0x13579bdfu;
  constexpr std::array<uint32_t, 4> kInitial{0x12345678u, 0x23456789u, 0x3456789au, 0x456789abu};
  constexpr std::array<uint32_t, 4> kCopied{0xa1b2c3d4u, 0xb2c3d4e5u, 0xc3d4e5f6u, 0xd4e5f607u};
  constexpr size_t kPayloadBytes = sizeof(kCopied);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
  uint32_t gpu_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  gpu_id = kRequester;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto owner_backing = process->gpu_peer_backing_grant(kOwner, allocation.va_addr, kBytes);
  ASSERT_TRUE(owner_backing.admission.first_controlled_local_write_candidate);
  ASSERT_TRUE(owner_backing.backing);
  const auto requester_backing =
      process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(requester_backing.admission.cacheable);
  ASSERT_TRUE(requester_backing.backing.same_backing(owner_backing.backing));
  std::memcpy(owner_backing.backing.data() + kOffset, kInitial.data(), kPayloadBytes);
  std::memcpy(owner_backing.backing.data() + kCancelledOffset, &kCancelledInitial,
              sizeof(kCancelledInitial));
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const auto controlled_line_clean = [&](size_t offset) {
    return KfdPreparedProviderTestAccess::line_clean_or_invalid(
        *owner_l2, allocation.va_addr + offset / L2Cache::LINE_SIZE * L2Cache::LINE_SIZE,
        process_id_);
  };
  ASSERT_TRUE(controlled_line_clean(kOffset));
  ASSERT_TRUE(controlled_line_clean(kCancelledOffset));

  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u);
  code[0] = 0xEE050004u; // gfx1250 global_load_b32 v1, v0, s[4:5].
  code[1] = 0x00000001u;
  code[2] = 0x00000000u;
  code[3] = build_branch_word(machine_->soc(0)->arch());
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  ASSERT_EQ(process->map_pages(code_va, code.data(), kBytes, Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*requester_handle);
  wave->set_exec(1);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  const auto read_requester = [&](uint32_t expected) {
    wave->pc = code_va;
    const uint64_t address = allocation.va_addr + kOffset;
    cu->write_sgpr(wave->sgpr_alloc().base + 4, static_cast<uint32_t>(address));
    cu->write_sgpr(wave->sgpr_alloc().base + 5, static_cast<uint32_t>(address >> 32));
    cu->write_vgpr(wave->vgpr_alloc().base, 0, 0);
    cu->write_vgpr(wave->vgpr_alloc().base + 1, 0, 0);
    cu->step();
    for (unsigned attempt = 0;
         attempt < 32 && cu->read_vgpr(wave->vgpr_alloc().base + 1, 0) != expected; ++attempt) {
      (void)engine_.step();
      cu->step();
    }
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 1, 0), expected);
  };
  read_requester(kInitial[0]);
  const uint64_t after_fill = endpoint->diagnostics().effects;
  ASSERT_EQ(after_fill, 1u);
  read_requester(kInitial[0]);
  ASSERT_EQ(endpoint->diagnostics().effects, after_fill);

  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> ring{};
  alignas(4096) std::array<uint64_t, kBytes / sizeof(uint64_t)> pointers{};
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> source{};
  std::ranges::copy(kCopied, source.begin());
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
    ASSERT_EQ(process->map_pages(address, page, kBytes, Mtype::UC,
                                 rocjitsu::KfdProcess::HostExtentOwner::Driver),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  };
  map_system_page(ring.data());
  map_system_page(pointers.data());
  map_system_page(source.data());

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
  const auto publish = [&](size_t end_word) {
    const uint64_t producer = end_word * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    return producer;
  };
  const auto publish_copy = [&](size_t word_offset) {
    const uint64_t source_address = reinterpret_cast<uint64_t>(source.data());
    const uint64_t destination = allocation.va_addr + kOffset;
    ring[word_offset] = 1; // SDMA_OP_COPY, linear form.
    ring[word_offset + 1] = kPayloadBytes - 1;
    ring[word_offset + 2] = 0;
    ring[word_offset + 3] = static_cast<uint32_t>(source_address);
    ring[word_offset + 4] = static_cast<uint32_t>(source_address >> 32);
    ring[word_offset + 5] = static_cast<uint32_t>(destination);
    ring[word_offset + 6] = static_cast<uint32_t>(destination >> 32);
    return publish(word_offset + 7);
  };
  const auto publish_fill = [&](size_t word_offset, size_t offset, uint32_t pattern, size_t bytes) {
    const uint64_t destination = allocation.va_addr + offset;
    ring[word_offset] = 11; // SDMA_OP_CONST_FILL.
    ring[word_offset + 1] = static_cast<uint32_t>(destination);
    ring[word_offset + 2] = static_cast<uint32_t>(destination >> 32);
    ring[word_offset + 3] = pattern;
    ring[word_offset + 4] = bytes - 1;
    return publish(word_offset + 5);
  };
  const auto backing_words = [&] {
    std::array<uint32_t, kInitial.size()> words{};
    std::memcpy(words.data(), owner_backing.backing.data() + kOffset, kPayloadBytes);
    return words;
  };
  const auto backing_word = [&](size_t offset) {
    uint32_t word = 0;
    std::memcpy(&word, owner_backing.backing.data() + offset, sizeof(word));
    return word;
  };

  // Prepared SDMA data maintenance uses whole-domain writeback/invalidate.
  // These controlled destination lines must be clean before each packet.
  ASSERT_TRUE(controlled_line_clean(kOffset));
  const auto before_copy = endpoint->diagnostics();
  const uint64_t copy_cursor = publish_copy(0);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), 0u);
  EXPECT_EQ(backing_words(), kInitial);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_copy.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_copy.effects);
  // The read payload is retained while the controlled destination waits.
  source[0] = kMutatedSource;
  ASSERT_TRUE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                                   [&] { EXPECT_TRUE(engine_.step()); }));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), copy_cursor);
  EXPECT_EQ(backing_words(), kCopied);
  EXPECT_EQ(source[0], kMutatedSource);
  const auto after_copy = endpoint->diagnostics();
  EXPECT_EQ(after_copy.submissions, before_copy.submissions + 1);
  EXPECT_EQ(after_copy.effects, before_copy.effects + 1);
  EXPECT_EQ(after_copy.request_messages, before_copy.request_messages);
  EXPECT_EQ(after_copy.response_messages, before_copy.response_messages);
  ASSERT_TRUE(scheduler.synchronize_host_queue_for_test(process_id_, queue.queue_id));
  EXPECT_EQ(endpoint->diagnostics().effects, after_copy.effects);
  read_requester(kCopied[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, after_copy.effects + 1);
  read_requester(kCopied[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, after_copy.effects + 1);

  ASSERT_TRUE(controlled_line_clean(kOffset));
  const auto before_fill = endpoint->diagnostics();
  const uint64_t fill_cursor = publish_fill(7, kOffset, kFillPattern, kPayloadBytes);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), copy_cursor);
  EXPECT_EQ(backing_words(), kCopied);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_fill.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_fill.effects);
  ASSERT_TRUE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                                   [&] { EXPECT_TRUE(engine_.step()); }));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), fill_cursor);
  EXPECT_EQ(backing_words(),
            (std::array<uint32_t, 4>{kFillPattern, kFillPattern, kFillPattern, kFillPattern}));
  const auto after_fill_packet = endpoint->diagnostics();
  EXPECT_EQ(after_fill_packet.submissions, before_fill.submissions + 1);
  EXPECT_EQ(after_fill_packet.effects, before_fill.effects + 1);
  EXPECT_EQ(after_fill_packet.request_messages, before_fill.request_messages);
  EXPECT_EQ(after_fill_packet.response_messages, before_fill.response_messages);
  ASSERT_TRUE(scheduler.synchronize_host_queue_for_test(process_id_, queue.queue_id));
  EXPECT_EQ(endpoint->diagnostics().effects, after_fill_packet.effects);
  read_requester(kFillPattern);
  EXPECT_EQ(endpoint->diagnostics().effects, after_fill_packet.effects + 1);

  ASSERT_TRUE(controlled_line_clean(kCancelledOffset));
  const auto before_cancel = endpoint->diagnostics();
  publish_fill(12, kCancelledOffset, kCancelledPattern, sizeof(uint32_t));
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), fill_cursor);
  EXPECT_EQ(backing_word(kCancelledOffset), kCancelledInitial);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_cancel.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_cancel.effects);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  for (unsigned step = 0; step < 4; ++step) {
    ASSERT_TRUE(engine_.step());
  }
  EXPECT_EQ(endpoint->diagnostics().effects, before_cancel.effects);
  EXPECT_EQ(endpoint->diagnostics().request_messages, before_cancel.request_messages);
  EXPECT_EQ(endpoint->diagnostics().response_messages, before_cancel.response_messages);
  EXPECT_EQ(backing_word(kCancelledOffset), kCancelledInitial);
  EXPECT_EQ(backing_words(),
            (std::array<uint32_t, 4>{kFillPattern, kFillPattern, kFillPattern, kFillPattern}));
  process->unmap_pages(code_va, kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(source.data()), kBytes);
}

TEST_F(KfdCdna5PeerClientMappingTest,
       ControlledOwnerSdmaCopyFromPrivateGttPreservesDisjointDirtyLine) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kBytes = 4096;
  constexpr size_t kSourceBytes = 2 * kBytes;
  constexpr size_t kSourceOffset = kBytes - 8;
  constexpr size_t kOffset = 64;
  constexpr uint32_t kDirtyOffset = 8;
  constexpr std::array<uint32_t, 4> kInitial{0x12345678u, 0x23456789u, 0x3456789au, 0x456789abu};
  constexpr std::array<uint32_t, 4> kCopied{0xa1b2c3d4u, 0xb2c3d4e5u, 0xc3d4e5f6u, 0xd4e5f607u};

  kfd_ioctl_alloc_memory_of_gpu_args destination{};
  destination.size = kBytes;
  destination.gpu_id = kOwner;
  destination.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &destination), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, destination.handle));
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args destination_map{};
  destination_map.handle = destination.handle;
  destination_map.n_devices = 1;
  destination_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &destination_map), 0);
  kfd_ioctl_ipc_export_handle_args destination_export{};
  destination_export.handle = destination.handle;
  destination_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &destination_export), 0);
  uint32_t requester_id = kRequester;
  destination_map.n_success = 0;
  destination_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &destination_map), 0);

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = destination.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  ASSERT_TRUE(driver_->enable_cacheable_peer_allocation_for_testing(process_id_, unrelated.handle));
  kfd_ioctl_map_memory_to_gpu_args unrelated_map{};
  unrelated_map.handle = unrelated.handle;
  unrelated_map.n_devices = 1;
  unrelated_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &unrelated_map), 0);
  kfd_ioctl_ipc_export_handle_args unrelated_export{};
  unrelated_export.handle = unrelated.handle;
  unrelated_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &unrelated_export), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto destination_backing =
      process->gpu_peer_backing_grant(kOwner, destination.va_addr, kBytes);
  ASSERT_TRUE(destination_backing.admission.first_controlled_local_write_candidate);
  ASSERT_TRUE(destination_backing.backing);
  const auto requester_backing =
      process->gpu_peer_backing_grant(kRequester, destination.va_addr, kBytes);
  ASSERT_TRUE(requester_backing.admission.cacheable);
  ASSERT_TRUE(requester_backing.backing.same_backing(destination_backing.backing));
  std::memcpy(destination_backing.backing.data() + kOffset, kInitial.data(), sizeof(kInitial));
  const auto unrelated_backing =
      process->gpu_peer_backing_grant(kOwner, unrelated.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(unrelated_backing.admission.first_controlled_local_write_candidate);
  ASSERT_TRUE(unrelated_backing.backing);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::line_clean_or_invalid(
      *owner_l2, destination.va_addr + kOffset, process_id_));

  const uint64_t code_va = destination.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u);
  code[0] = 0xEE050004u; // gfx1250 global_load_b32 v1, v0, s[4:5].
  code[1] = 0x00000001u;
  code[2] = 0x00000000u;
  code[3] = build_branch_word(machine_->soc(0)->arch());
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  ASSERT_EQ(process->map_pages(code_va, code.data(), kBytes, Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*requester_handle);
  wave->set_exec(1);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  const auto read_requester = [&](uint32_t expected) {
    wave->pc = code_va;
    const uint64_t address = destination.va_addr + kOffset;
    cu->write_sgpr(wave->sgpr_alloc().base + 4, static_cast<uint32_t>(address));
    cu->write_sgpr(wave->sgpr_alloc().base + 5, static_cast<uint32_t>(address >> 32));
    cu->write_vgpr(wave->vgpr_alloc().base, 0, 0);
    cu->write_vgpr(wave->vgpr_alloc().base + 1, 0, 0);
    cu->step();
    for (unsigned attempt = 0;
         attempt < 32 && cu->read_vgpr(wave->vgpr_alloc().base + 1, 0) != expected; ++attempt) {
      (void)engine_.step();
      cu->step();
    }
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 1, 0), expected);
  };
  read_requester(kInitial[0]);
  const auto cached = endpoint->diagnostics();
  ASSERT_EQ(cached.effects, 1u);
  read_requester(kInitial[0]);
  ASSERT_EQ(endpoint->diagnostics().effects, cached.effects)
      << "the requester must hold a real vector cache hit";

  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = kSourceBytes;
  source.gpu_id = kOwner;
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  kfd_ioctl_map_memory_to_gpu_args source_map{};
  source_map.handle = source.handle;
  source_map.n_devices = 1;
  source_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &source_map), 0);
  auto *source_host = static_cast<std::byte *>(
      driver_->mmap(process_id_, nullptr, kSourceBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                    static_cast<off_t>(source.mmap_offset)));
  ASSERT_NE(source_host, MAP_FAILED);
  std::memcpy(source_host + kSourceOffset, kCopied.data(), sizeof(kCopied));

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
    ASSERT_EQ(process->map_pages(address, page, kBytes, Mtype::UC,
                                 rocjitsu::KfdProcess::HostExtentOwner::Driver),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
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

  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto unrelated_alias = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_id == kOwner && alias.gpu_va == unrelated.va_addr;
  });
  ASSERT_NE(unrelated_alias, aliases->end());
  const auto owner_live = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(owner_live);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x6d}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, unrelated.va_addr, process_id_, owner_live->cache_identity(),
      unrelated_alias->admission_generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kDirtyOffset));
  const auto unrelated_tag =
      KfdPreparedProviderTestAccess::line_tag(*owner_l2, unrelated.va_addr, process_id_);
  ASSERT_TRUE(unrelated_tag);
  ASSERT_TRUE(unrelated_tag->valid);
  ASSERT_TRUE(unrelated_tag->dirty);
  std::array<std::byte, L2Cache::LINE_SIZE> unrelated_bytes{};
  std::memcpy(unrelated_bytes.data(), unrelated_backing.backing.data(), unrelated_bytes.size());
  const uint64_t backing_writes = owner_l2->backing_write_transactions();
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const auto unrelated_unchanged = [&] {
    const auto tag =
        KfdPreparedProviderTestAccess::line_tag(*owner_l2, unrelated.va_addr, process_id_);
    return tag && tag->tag == unrelated_tag->tag &&
           tag->coherence_epoch == unrelated_tag->coherence_epoch &&
           tag->admission_generation == unrelated_tag->admission_generation &&
           tag->cache_identity == unrelated_tag->cache_identity &&
           tag->valid_bytes == unrelated_tag->valid_bytes && tag->vmid == unrelated_tag->vmid &&
           tag->valid == unrelated_tag->valid && tag->dirty == unrelated_tag->dirty &&
           tag->coherence == unrelated_tag->coherence &&
           KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr, process_id_,
                                                        kDirtyOffset) &&
           std::ranges::equal(unrelated_bytes,
                              unrelated_backing.backing.bytes().first(L2Cache::LINE_SIZE)) &&
           owner_l2->backing_write_transactions() == backing_writes &&
           machine_->soc(1)->cache_coherence()->current_epoch() == owner_epoch &&
           machine_->soc(0)->cache_coherence()->current_epoch() == requester_epoch;
  };
  ASSERT_TRUE(unrelated_unchanged());
  ASSERT_TRUE(KfdPreparedProviderTestAccess::line_clean_or_invalid(
      *owner_l2, destination.va_addr + kOffset, process_id_));
  const auto destination_words = [&] {
    std::array<uint32_t, kCopied.size()> words{};
    std::memcpy(words.data(), destination_backing.backing.data() + kOffset, sizeof(words));
    return words;
  };
  ASSERT_EQ(destination_words(), kInitial);

  ring[0] = 1; // SDMA_OP_COPY, linear form.
  ring[1] = sizeof(kCopied) - 1;
  ring[2] = 0;
  const uint64_t source_address = source.va_addr + kSourceOffset;
  ring[3] = static_cast<uint32_t>(source_address);
  ring[4] = static_cast<uint32_t>(source_address >> 32);
  const uint64_t destination_address = destination.va_addr + kOffset;
  ring[5] = static_cast<uint32_t>(destination_address);
  ring[6] = static_cast<uint32_t>(destination_address >> 32);
  const uint64_t producer = 7 * sizeof(uint32_t);
  const auto before_copy = endpoint->diagnostics();
  std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
  std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)))
      << "COPY must reach the owner-local destination within the bounded wait";
  ASSERT_EQ(endpoint->diagnostics().submissions, before_copy.submissions + 1);
  ASSERT_EQ(endpoint->diagnostics().effects, before_copy.effects);
  ASSERT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), 0u);
  ASSERT_TRUE(unrelated_unchanged())
      << "reading the private GTT source must not maintain the disjoint owner line";
  ASSERT_TRUE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                                   [&] { EXPECT_TRUE(engine_.step()); }));
  ASSERT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire), producer);
  EXPECT_EQ(destination_words(), kCopied);
  const auto after_copy = endpoint->diagnostics();
  EXPECT_EQ(after_copy.submissions, before_copy.submissions + 1);
  EXPECT_EQ(after_copy.effects, before_copy.effects + 1);
  EXPECT_EQ(after_copy.request_messages, before_copy.request_messages);
  EXPECT_EQ(after_copy.response_messages, before_copy.response_messages);
  ASSERT_TRUE(unrelated_unchanged())
      << "the owner-local COPY effect must preserve the disjoint dirty line";
  ASSERT_TRUE(scheduler.synchronize_host_queue_for_test(process_id_, queue.queue_id));
  read_requester(kCopied[0]);
  const auto after_refetch = endpoint->diagnostics();
  EXPECT_EQ(after_refetch.effects, after_copy.effects + 1)
      << "the requester must refetch the copied canonical word";
  EXPECT_GT(after_refetch.request_messages, after_copy.request_messages);
  EXPECT_GT(after_refetch.response_messages, after_copy.response_messages);
  read_requester(kCopied[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, after_copy.effects + 1);
  EXPECT_EQ(endpoint->diagnostics().request_messages, after_refetch.request_messages);
  EXPECT_EQ(endpoint->diagnostics().response_messages, after_refetch.response_messages);
  EXPECT_TRUE(unrelated_unchanged());

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  process->unmap_pages(code_va, kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kBytes);
  ASSERT_EQ(driver_->munmap(process_id_, source_host, kSourceBytes), 0);
}

TEST_F(KfdCdna5PeerBindingTest, ProductionAqlTensorStoreRefreshesCachedRequester) {
  using namespace rocjitsu::amdhsa;
  using rocjitsu::amdgpu::WfState;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 128;
  constexpr uint32_t kOriginal = 0x12345678u;
  constexpr std::array<uint32_t, 4> kStored{0x87654321u, 0x13579bdfu, 0x2468ace0u, 0xfedcba98u};

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args owner_map{};
  owner_map.handle = allocation.handle;
  owner_map.n_devices = 1;
  owner_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &owner_map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args requester_map{};
  requester_map.handle = allocation.handle;
  requester_map.n_devices = 1;
  requester_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &requester_map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.admission.allowed);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kOffset, &kOriginal, sizeof(kOriginal));
  const auto backing_word = [&](size_t offset) {
    uint32_t value = 0;
    std::memcpy(&value, backing.backing.data() + offset, sizeof(value));
    return value;
  };

  // Fill the requester scalar cache before the owner submits its store.
  const uint64_t requester_code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> requester_code{};
  requester_code.fill(0xBF800000u);
  const auto load_words = rocjitsu::cdna5::build_smem(
      rocjitsu::cdna5::kSLoadB32Smem, {.sbase = 0,
                                       .sdata = 4,
                                       .scale_offset = 1,
                                       .soffset = rocjitsu::amdgpu::kModernNullSelector});
  std::copy(load_words.begin(), load_words.end(), requester_code.begin());
  requester_code[load_words.size()] = build_branch_word(machine_->soc(0)->arch());
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = requester_code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  ASSERT_EQ(process->map_pages(requester_code_va, requester_code.data(), kBytes,
                               rocjitsu::amdgpu::Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  rocjitsu::amdgpu::ComputeUnitCore *requester_cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!requester_cu && !cp->compute_units().empty()) {
      requester_cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(requester_cu, nullptr);
  auto *requester_wave = requester_cu->dispatch_wf(/*wg_id=*/0, requester_code_va,
                                                   /*sgprs=*/128, /*vgprs=*/32);
  ASSERT_NE(requester_wave, nullptr);
  requester_wave->set_process_id(process_id_);
  requester_wave->set_address_space(*requester_handle);
  requester_wave->set_exec(1);
  const auto load_scalar = [&] {
    requester_wave->pc = requester_code_va;
    const uint64_t address = allocation.va_addr + kOffset;
    requester_cu->write_sgpr(requester_wave->sgpr_alloc().base, static_cast<uint32_t>(address));
    requester_cu->write_sgpr(requester_wave->sgpr_alloc().base + 1,
                             static_cast<uint32_t>(address >> 32));
    requester_cu->step();
    for (unsigned attempt = 0; attempt < 8 && requester_wave->state() == WfState::VM_RETRY;
         ++attempt) {
      requester_cu->step();
      if (requester_wave->state() == WfState::VM_RETRY) {
        (void)engine_.step();
      }
    }
    EXPECT_EQ(requester_wave->state(), WfState::RUNNING);
    return requester_cu->read_sgpr_storage(requester_wave->sgpr_alloc().base + 4);
  };
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  EXPECT_EQ(load_scalar(), kOriginal);
  const auto filled = endpoint->diagnostics();
  ASSERT_GT(filled.effects, 0u);
  EXPECT_EQ(load_scalar(), kOriginal);
  ASSERT_EQ(endpoint->diagnostics().effects, filled.effects);

  blocked_arena_ = std::make_unique<KfdPeerAqlArena>();
  kfd_ioctl_create_queue_args queue{};
  void *doorbell_page = nullptr;
  ASSERT_TRUE(prepare_aql_queue(process_id_, process, *blocked_arena_, queue, doorbell_page));
  auto *descriptor = reinterpret_cast<kernel_descriptor_t *>(blocked_arena_->bytes.data());
  descriptor->group_segment_fixed_size = 256;
  RJ_AMDHSA_BITS_SET(descriptor->compute_pgm_rsrc1,
                     COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 3);
  const std::array<uint32_t, 4> program{0xd0714001u, 0x7c000000u, 0x7c7c0c00u,
                                        build_endpgm_word(machine_->soc(1)->arch())};
  std::memcpy(blocked_arena_->bytes.data() + sizeof(*descriptor), program.data(), sizeof(program));

  class InitializeTensorStore final : public rocjitsu::ExecutionPlugin {
  public:
    InitializeTensorStore(uint32_t process_id, uint64_t address, std::array<uint32_t, 4> values,
                          rocjitsu::PeerMemoryFabric &endpoint, const void *backing_word)
        : ExecutionPlugin("initialize-tensor-store"), process_id_(process_id), address_(address),
          values_(values), endpoint_(endpoint), backing_word_(backing_word) {}

    void onAmdgpuWavefrontDispatched(rocjitsu::amdgpu::Wavefront &wf) override {
      EXPECT_EQ(wf.process_id(), process_id_);
      wave = &wf;
      ++dispatches;
      const auto write_sgpr = [&](uint32_t reg, uint32_t value) {
        wf.debug_write_sgpr(reg, value);
      };
      write_sgpr(0, 1);
      write_sgpr(1, 0);
      write_sgpr(2, static_cast<uint32_t>(address_));
      write_sgpr(3, static_cast<uint32_t>(address_ >> 32) | 0x80000000u);
      write_sgpr(12, 2u << 16);
      write_sgpr(13, static_cast<uint32_t>(values_.size()) << 16);
      write_sgpr(14, 0);
      write_sgpr(15, static_cast<uint32_t>(values_.size()) << 16);
      for (uint32_t reg = 16; reg <= 19; ++reg) {
        write_sgpr(reg, 0);
      }
      for (size_t index = 0; index < values_.size(); ++index) {
        wf.lds().write32(wf.lds_base() + index * sizeof(uint32_t), values_[index]);
      }
    }

    void onAmdgpuAfterExecuteInstruction(uint64_t, const rocjitsu::Instruction &inst,
                                         rocjitsu::amdgpu::Wavefront &) override {
      if (inst.mnemonic() != "tensor_store_from_lds") {
        return;
      }
      ++issues;
      issue_outcome = rocjitsu::amdgpu::tensor_dma_outcome(inst);
      const auto diagnostics = endpoint_.diagnostics();
      issue_submissions = diagnostics.submissions;
      issue_effects = diagnostics.effects;
      std::memcpy(&issue_backing_word, backing_word_, sizeof(issue_backing_word));
    }

    rocjitsu::amdgpu::Wavefront *wave = nullptr;
    uint32_t dispatches = 0;
    uint32_t issues = 0;
    rocjitsu::amdgpu::VmAccessOutcome issue_outcome = rocjitsu::amdgpu::VmAccessOutcome::Complete;
    uint64_t issue_submissions = 0;
    uint64_t issue_effects = 0;
    uint32_t issue_backing_word = 0;

  private:
    uint32_t process_id_;
    uint64_t address_;
    std::array<uint32_t, 4> values_;
    rocjitsu::PeerMemoryFabric &endpoint_;
    const void *backing_word_;
  };
  auto group = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto initializer =
      std::make_unique<InitializeTensorStore>(process_id_, allocation.va_addr + kOffset, kStored,
                                              *endpoint, backing.backing.data() + kOffset);
  auto *initializer_view = initializer.get();
  ASSERT_TRUE(group->add(std::move(initializer)));
  machine_->soc(1)->set_plugin_group(group);
  for (auto *cu : machine_->soc(1)->all_cus()) {
    cu->set_functional_quantum(1);
  }

  auto *owner_cp = machine_->soc(1)->xcd(0)->command_processor();
  ASSERT_NE(owner_cp, nullptr);
  const auto before_store = endpoint->diagnostics();
  submit_aql_one_wave(*blocked_arena_, queue, doorbell_page, /*wave_size=*/32);
  for (unsigned attempt = 0;
       attempt < 10000 && endpoint->diagnostics().submissions == before_store.submissions;
       ++attempt) {
    (void)engine_.step();
  }
  ASSERT_EQ(initializer_view->dispatches, 1u);
  ASSERT_NE(initializer_view->wave, nullptr);
  ASSERT_EQ(owner_cp->accepted_entry_count_for_test(queue.queue_id, process_id_), 1u);
  ASSERT_EQ(initializer_view->issues, 1u);
  EXPECT_EQ(initializer_view->issue_outcome, rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(initializer_view->issue_submissions, before_store.submissions + 1);
  EXPECT_EQ(initializer_view->issue_effects, before_store.effects);
  EXPECT_EQ(initializer_view->issue_backing_word, kOriginal);
  EXPECT_EQ(initializer_view->wave->state(), WfState::VM_RETRY);
  EXPECT_EQ(aql_signal_value(*blocked_arena_), 1u);

  for (unsigned attempt = 0; attempt < 10000 && aql_signal_value(*blocked_arena_) != 0; ++attempt) {
    (void)engine_.step();
  }
  ASSERT_EQ(aql_signal_value(*blocked_arena_), 0u);
  EXPECT_EQ(aql_read_pointer(*blocked_arena_), 1u);
  EXPECT_FALSE(owner_cp->queue_faulted_for_test(queue.queue_id, process_id_));
  EXPECT_EQ(initializer_view->dispatches, 1u);
  const auto after_store = endpoint->diagnostics();
  EXPECT_EQ(after_store.submissions, before_store.submissions + kStored.size());
  EXPECT_EQ(after_store.effects, before_store.effects + kStored.size());
  for (size_t index = 0; index < kStored.size(); ++index) {
    EXPECT_EQ(backing_word(kOffset + index * sizeof(uint32_t)), kStored[index]);
  }
  EXPECT_EQ(load_scalar(), kStored[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, after_store.effects + 1);
  EXPECT_EQ(load_scalar(), kStored[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, after_store.effects + 1);
  process->unmap_pages(requester_code_va, kBytes);
}

TEST_F(KfdCdna5PeerBindingTest, ControlledOwnerTensorDmaStoresRefreshCachedRequester) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kCoalescedOffset = 128;
  constexpr size_t kSingleOffset = 256;
  constexpr size_t kRawOffset = 384;
  constexpr size_t kCancelledOffset = 512;
  constexpr size_t kRevokedOffset = 640;
  constexpr uint32_t kCoalescedOriginal = 0x12345678u;
  constexpr uint32_t kSingleOriginal = 0xabcdef01u;
  constexpr uint32_t kCancelledOriginal = 0x1a2b3c4du;
  constexpr uint32_t kRevokedOriginal = 0x5e6f7081u;
  constexpr uint32_t kReplacementOriginal = 0x82a3c4e5u;
  constexpr std::array<uint32_t, 5> kRawOriginal{0x10203040u, 0x11223344u, 0x55667788u, 0x99aabbccu,
                                                 0xddeeff00u};
  constexpr uint32_t kRawStored = 0xdecafbadu;
  constexpr std::array<uint32_t, 4> kCoalescedStored{0x87654321u, 0x13579bdfu, 0x2468ace0u,
                                                     0xfedcba98u};
  constexpr std::array<uint32_t, 1> kSingleStored{0x31415926u};
  constexpr std::array<uint32_t, 1> kCancelledStored{0x11223344u};
  constexpr std::array<uint32_t, 4> kRevokedStored{0x22334455u, 0x33445566u, 0x44556677u,
                                                   0x55667788u};

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args owner_map{};
  owner_map.handle = allocation.handle;
  owner_map.n_devices = 1;
  owner_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &owner_map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args requester_map{};
  requester_map.handle = allocation.handle;
  requester_map.n_devices = 1;
  requester_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &requester_map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, rocjitsu::amdgpu::Mtype::RW);
  }
  for (uint32_t ordinal : {0u, 1u}) {
    ASSERT_TRUE(machine_->soc(ordinal)->gpu_vm().controlled_cache_backing_overlaps(
        process_id_, allocation.va_addr + kCoalescedOffset, sizeof(kCoalescedStored)));
  }
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.admission.allowed);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kCoalescedOffset, &kCoalescedOriginal,
              sizeof(kCoalescedOriginal));
  std::memcpy(backing.backing.data() + kSingleOffset, &kSingleOriginal, sizeof(kSingleOriginal));
  std::memcpy(backing.backing.data() + kRawOffset, kRawOriginal.data(), sizeof(kRawOriginal));
  std::memcpy(backing.backing.data() + kCancelledOffset, &kCancelledOriginal,
              sizeof(kCancelledOriginal));
  std::memcpy(backing.backing.data() + kRevokedOffset, &kRevokedOriginal, sizeof(kRevokedOriginal));
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const auto controlled_line_clean = [&](size_t offset) {
    return rocjitsu::amdgpu::KfdPreparedProviderTestAccess::line_clean_or_invalid(
        *owner_l2,
        allocation.va_addr +
            offset / rocjitsu::amdgpu::L2Cache::LINE_SIZE * rocjitsu::amdgpu::L2Cache::LINE_SIZE,
        process_id_);
  };
  for (size_t offset : {kCoalescedOffset, kSingleOffset, kCancelledOffset, kRevokedOffset}) {
    ASSERT_TRUE(controlled_line_clean(offset));
  }
  const auto read_backing_word = [&](const auto &lease, size_t offset) {
    uint32_t word = 0;
    std::memcpy(&word, lease.data() + offset, sizeof(word));
    return word;
  };

  // The requester fetches through its scalar cache. Its instruction page is
  // local, so only these data reads contribute fabric effects.
  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u);
  const auto load_words = rocjitsu::cdna5::build_smem(
      rocjitsu::cdna5::kSLoadB32Smem, {.sbase = 0,
                                       .sdata = 4,
                                       .scale_offset = 1,
                                       .soffset = rocjitsu::amdgpu::kModernNullSelector});
  std::copy(load_words.begin(), load_words.end(), code.begin());
  code[load_words.size()] = build_branch_word(machine_->soc(0)->arch());
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    instruction.admission_generations[kOwner] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  rocjitsu::amdgpu::ComputeUnitCore *requester_cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!requester_cu && !cp->compute_units().empty()) {
      requester_cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(requester_cu, nullptr);
  auto *requester_wave = requester_cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/128,
                                                   /*vgprs=*/32);
  ASSERT_NE(requester_wave, nullptr);
  requester_wave->set_process_id(process_id_);
  requester_wave->set_address_space(*requester_handle);
  requester_wave->set_exec(1);
  const auto load_scalar = [&](size_t offset) {
    requester_wave->pc = code_va;
    const uint64_t address = allocation.va_addr + offset;
    requester_cu->write_sgpr(requester_wave->sgpr_alloc().base, static_cast<uint32_t>(address));
    requester_cu->write_sgpr(requester_wave->sgpr_alloc().base + 1,
                             static_cast<uint32_t>(address >> 32));
    requester_cu->step();
    for (int attempt = 0;
         attempt < 8 && requester_wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY; ++attempt) {
      requester_cu->step();
      if (requester_wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY) {
        (void)engine_.step();
      }
    }
    EXPECT_EQ(requester_wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    return requester_cu->read_sgpr_storage(requester_wave->sgpr_alloc().base + 4);
  };

  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  EXPECT_EQ(load_scalar(kCoalescedOffset), kCoalescedOriginal);
  EXPECT_EQ(load_scalar(kSingleOffset), kSingleOriginal);
  EXPECT_EQ(load_scalar(kRawOffset), kRawOriginal.front());
  EXPECT_EQ(load_scalar(kCancelledOffset), kCancelledOriginal);
  EXPECT_EQ(load_scalar(kRevokedOffset), kRevokedOriginal);
  const auto filled = endpoint->diagnostics();
  ASSERT_GE(filled.effects, 5u);
  EXPECT_EQ(load_scalar(kCoalescedOffset), kCoalescedOriginal);
  EXPECT_EQ(load_scalar(kSingleOffset), kSingleOriginal);
  EXPECT_EQ(load_scalar(kRawOffset), kRawOriginal.front());
  EXPECT_EQ(load_scalar(kCancelledOffset), kCancelledOriginal);
  EXPECT_EQ(load_scalar(kRevokedOffset), kRevokedOriginal);
  ASSERT_EQ(endpoint->diagnostics().effects, filled.effects);

  // IPC imports keep UC PTEs but retain the backing's controlled write
  // policy, even when the owner uses a different process and GPU VA.
  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 32 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  {
    std::shared_lock lock(importer->page_table_mutex_);
    const auto page =
        importer->page_table_.find(imported.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, importer->page_table_.end());
    EXPECT_EQ(page->second.mtype, rocjitsu::amdgpu::Mtype::UC);
  }
  kfd_ioctl_map_memory_to_gpu_args imported_map{};
  imported_map.handle = imported.handle;
  imported_map.n_devices = 1;
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);
  imported_map.n_success = 0;
  imported_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &imported_map), 0);
  const auto imported_grant =
      importer->gpu_peer_backing_grant(kOwner, imported.va_addr + kRawOffset, 4);
  ASSERT_TRUE(imported_grant.admission.allowed);
  ASSERT_TRUE(imported_grant.backing);
  EXPECT_FALSE(imported_grant.admission.cacheable);
  EXPECT_FALSE(imported_grant.admission.direct_backing_write_allowed);
  EXPECT_TRUE(imported_grant.backing.same_backing(backing.backing));
  ASSERT_TRUE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      importer_id, imported.va_addr + kRawOffset, 4));
  EXPECT_EQ(read_backing_word(imported_grant.backing, 0), kRawOriginal.front());
  EXPECT_EQ(endpoint->diagnostics().effects, filled.effects);

  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  rocjitsu::amdgpu::ComputeUnitCore *owner_cu = nullptr;
  machine_->soc(1)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!owner_cu && !cp->compute_units().empty()) {
      owner_cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(owner_cu, nullptr);
  auto *owner_wave = owner_cu->dispatch_wf(
      /*wg_id=*/0, code_va + load_words.size() * sizeof(uint32_t), /*sgprs=*/128, /*vgprs=*/32);
  ASSERT_NE(owner_wave, nullptr);
  owner_wave->set_process_id(process_id_);
  owner_wave->set_address_space(*owner_handle);
  owner_wave->set_lds_base(owner_cu->allocate_lds(256));
  owner_wave->set_lds_size(256);
  const std::array<uint32_t, 3> store_words{0xd0714001u, 0x7c000000u, 0x7c7c0c00u};
  auto decoder = rocjitsu::Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<rocjitsu::Instruction> store(
      rocjitsu::decode_valid(*decoder, store_words.data()));
  ASSERT_NE(store, nullptr);
  ASSERT_EQ(store->mnemonic(), "tensor_store_from_lds");
  const auto run_store = [&](uint64_t address, std::span<const uint32_t> words) {
    const auto write_sgpr = [&](uint32_t reg, uint32_t value) {
      owner_cu->write_sgpr(owner_wave->sgpr_alloc().base + reg, value);
    };
    write_sgpr(0, 1); // Active count.
    write_sgpr(1, 0); // LDS base.
    write_sgpr(2, static_cast<uint32_t>(address));
    write_sgpr(3, static_cast<uint32_t>(address >> 32) | 0x80000000u);
    write_sgpr(12, 2u << 16); // i32 elements.
    write_sgpr(13, static_cast<uint32_t>(words.size()) << 16);
    write_sgpr(14, 0);
    write_sgpr(15, static_cast<uint32_t>(words.size()) << 16);
    for (uint32_t reg = 16; reg <= 19; ++reg) {
      write_sgpr(reg, 0);
    }
    for (size_t index = 0; index < words.size(); ++index) {
      owner_cu->lds().write32(owner_wave->lds_base() + index * sizeof(uint32_t), words[index]);
    }
    EXPECT_TRUE(owner_cu->execute_instruction(store.get(), *owner_wave).succeeded());
    return rocjitsu::amdgpu::tensor_dma_outcome(*store);
  };
  const auto finish_store = [&] {
    VmAccessOutcome outcome = rocjitsu::amdgpu::tensor_dma_outcome(*store);
    for (int attempt = 0; attempt < 64 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
      EXPECT_TRUE(engine_.step());
      outcome = rocjitsu::amdgpu::resume_tensor_dma(*store, *owner_wave);
    }
    return outcome;
  };

  ASSERT_TRUE(controlled_line_clean(kCoalescedOffset));
  const auto before_coalesced = endpoint->diagnostics();
  ASSERT_EQ(run_store(allocation.va_addr + kCoalescedOffset, kCoalescedStored),
            VmAccessOutcome::Unavailable);
  EXPECT_EQ(read_backing_word(backing.backing, kCoalescedOffset), kCoalescedOriginal);
  for (size_t index = 1; index < kCoalescedStored.size(); ++index) {
    EXPECT_EQ(read_backing_word(backing.backing, kCoalescedOffset + index * sizeof(uint32_t)), 0u);
  }
  EXPECT_EQ(load_scalar(kCoalescedOffset), kCoalescedOriginal);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_coalesced.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_coalesced.effects);
  EXPECT_EQ(rocjitsu::amdgpu::resume_tensor_dma(*store, *owner_wave), VmAccessOutcome::Unavailable);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_coalesced.submissions + 1);
  ASSERT_EQ(finish_store(), VmAccessOutcome::Complete);
  const auto after_coalesced = endpoint->diagnostics();
  EXPECT_EQ(after_coalesced.submissions, before_coalesced.submissions + kCoalescedStored.size());
  EXPECT_EQ(after_coalesced.effects, before_coalesced.effects + kCoalescedStored.size());
  EXPECT_EQ(after_coalesced.request_messages, before_coalesced.request_messages);
  EXPECT_EQ(after_coalesced.response_messages, before_coalesced.response_messages);
  for (size_t index = 0; index < kCoalescedStored.size(); ++index) {
    EXPECT_EQ(read_backing_word(backing.backing, kCoalescedOffset + index * sizeof(uint32_t)),
              kCoalescedStored[index]);
  }
  EXPECT_EQ(load_scalar(kCoalescedOffset), kCoalescedStored[0]);
  const auto after_coalesced_refetch = endpoint->diagnostics();
  EXPECT_EQ(after_coalesced_refetch.effects, after_coalesced.effects + 1);

  ASSERT_TRUE(controlled_line_clean(kSingleOffset));
  const auto before_single = endpoint->diagnostics();
  ASSERT_EQ(run_store(allocation.va_addr + kSingleOffset, kSingleStored),
            VmAccessOutcome::Unavailable);
  EXPECT_EQ(read_backing_word(backing.backing, kSingleOffset), kSingleOriginal);
  EXPECT_EQ(load_scalar(kSingleOffset), kSingleOriginal);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_single.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_single.effects);
  EXPECT_EQ(rocjitsu::amdgpu::resume_tensor_dma(*store, *owner_wave), VmAccessOutcome::Unavailable);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_single.submissions + 1);
  ASSERT_EQ(finish_store(), VmAccessOutcome::Complete);
  const auto after_single = endpoint->diagnostics();
  EXPECT_EQ(after_single.submissions, before_single.submissions + 1);
  EXPECT_EQ(after_single.effects, before_single.effects + 1);
  EXPECT_EQ(after_single.request_messages, before_single.request_messages);
  EXPECT_EQ(after_single.response_messages, before_single.response_messages);
  EXPECT_EQ(read_backing_word(backing.backing, kSingleOffset), kSingleStored[0]);
  EXPECT_EQ(load_scalar(kSingleOffset), kSingleStored[0]);
  EXPECT_EQ(endpoint->diagnostics().effects, after_single.effects + 1);
  EXPECT_EQ(load_scalar(kSingleOffset), kSingleStored[0]);
  const auto after_refetch = endpoint->diagnostics();

  // Each raw owner accessor targets a distinct word. Refusal must happen
  // before its backing write or a coherence effect reaches the requester.
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(owner_access);
  const auto payload = std::as_bytes(std::span(&kRawStored, 1));
  EXPECT_FALSE(owner_access->try_write_contiguous(allocation.va_addr + kRawOffset, payload));
  size_t completed_bytes = 0;
  EXPECT_EQ(owner_access->write(allocation.va_addr + kRawOffset + 4, payload, completed_bytes),
            VmAccessOutcome::Malformed);
  EXPECT_EQ(completed_bytes, 0u);
  EXPECT_EQ(owner_access->atomic_store(allocation.va_addr + kRawOffset + 8, 4, kRawStored),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(
      owner_access
          ->compare_exchange(allocation.va_addr + kRawOffset + 12, 4, kRawOriginal[3], kRawStored)
          .outcome,
      VmAccessOutcome::Faulted);
  bool mutation_called = false;
  EXPECT_EQ(owner_access->atomic_modify(allocation.va_addr + kRawOffset + 16, 4,
                                        [&](std::span<std::byte> bytes) {
                                          mutation_called = true;
                                          std::memcpy(bytes.data(), &kRawStored,
                                                      sizeof(kRawStored));
                                        }),
            VmAccessOutcome::Faulted);
  EXPECT_FALSE(mutation_called);
  const auto imported_access = machine_->soc(1)->gpu_vm().snapshot_vmid(importer_id);
  ASSERT_TRUE(imported_access);
  EXPECT_FALSE(imported_access->try_write_contiguous(imported.va_addr + kRawOffset, payload));
  EXPECT_EQ(imported_access->atomic_store(imported.va_addr + kRawOffset, 4, kRawStored),
            VmAccessOutcome::Faulted);
  for (size_t index = 0; index < kRawOriginal.size(); ++index) {
    EXPECT_EQ(read_backing_word(backing.backing, kRawOffset + index * sizeof(uint32_t)),
              kRawOriginal[index]);
  }
  EXPECT_EQ(load_scalar(kRawOffset), kRawOriginal.front());
  EXPECT_EQ(endpoint->diagnostics().submissions, after_refetch.submissions);
  EXPECT_EQ(endpoint->diagnostics().effects, after_refetch.effects);

  // Dropping the instruction state cancels a selected store before its owner
  // event can publish either backing bytes or a coherence effect.
  ASSERT_TRUE(controlled_line_clean(kCancelledOffset));
  const auto before_cancel = endpoint->diagnostics();
  ASSERT_EQ(run_store(allocation.va_addr + kCancelledOffset, kCancelledStored),
            VmAccessOutcome::Unavailable);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_cancel.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_cancel.effects);
  store->set_data(nullptr);
  for (int step = 0; step < 4; ++step) {
    EXPECT_TRUE(engine_.step());
  }
  EXPECT_EQ(read_backing_word(backing.backing, kCancelledOffset), kCancelledOriginal);
  EXPECT_EQ(load_scalar(kCancelledOffset), kCancelledOriginal);
  EXPECT_EQ(endpoint->diagnostics().effects, before_cancel.effects);

  // Rebind the same VA while a multi-element store is pending. Its captured
  // VM and token must reconcile with the retired BO, not write the new BO.
  ASSERT_TRUE(controlled_line_clean(kRevokedOffset));
  const auto before_revoke = endpoint->diagnostics();
  ASSERT_EQ(run_store(allocation.va_addr + kRevokedOffset, kRevokedStored),
            VmAccessOutcome::Unavailable);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_revoke.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_revoke.effects);
  EXPECT_EQ(read_backing_word(backing.backing, kRevokedOffset), kRevokedOriginal);

  // Retiring this BO releases the guard. A new, ordinary BO at the same VA
  // must accept the same tensor DMA instruction through both copy paths.
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  // The source's retirement must not drop an importer's guard or policy.
  EXPECT_FALSE(imported_access->try_write_contiguous(imported.va_addr + kRawOffset, payload));
  EXPECT_EQ(read_backing_word(imported_grant.backing, 0), kRawOriginal.front());
  EXPECT_TRUE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      importer_id, imported.va_addr + kRawOffset, 4));
  for (uint32_t ordinal : {0u, 1u}) {
    EXPECT_FALSE(machine_->soc(ordinal)->gpu_vm().controlled_cache_backing_overlaps(
        process_id_, allocation.va_addr + kCoalescedOffset, sizeof(kCoalescedStored)));
  }
  kfd_ioctl_alloc_memory_of_gpu_args reused{};
  reused.va_addr = allocation.va_addr;
  reused.size = kBytes;
  reused.gpu_id = kOwner;
  reused.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &reused), 0);
  ASSERT_EQ(reused.va_addr, allocation.va_addr);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = reused.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto ordinary = process->gpu_local_backing_grant(kOwner, reused.va_addr, kBytes);
  ASSERT_TRUE(ordinary.backing);
  std::memcpy(ordinary.backing.data() + kRevokedOffset, &kReplacementOriginal,
              sizeof(kReplacementOriginal));
  ASSERT_EQ(finish_store(), VmAccessOutcome::Revoked);
  for (int step = 0; step < 4; ++step) {
    EXPECT_TRUE(engine_.step());
  }
  EXPECT_EQ(read_backing_word(backing.backing, kRevokedOffset), kRevokedOriginal);
  EXPECT_EQ(read_backing_word(ordinary.backing, kRevokedOffset), kReplacementOriginal);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_revoke.submissions + 1);
  EXPECT_EQ(endpoint->diagnostics().effects, before_revoke.effects);
  const auto before_ordinary = endpoint->diagnostics();
  EXPECT_EQ(run_store(reused.va_addr + kCoalescedOffset, kCoalescedStored),
            VmAccessOutcome::Complete);
  for (size_t index = 0; index < kCoalescedStored.size(); ++index) {
    EXPECT_EQ(read_backing_word(ordinary.backing, kCoalescedOffset + index * sizeof(uint32_t)),
              kCoalescedStored[index]);
  }
  EXPECT_EQ(run_store(reused.va_addr + kSingleOffset, kSingleStored), VmAccessOutcome::Complete);
  EXPECT_EQ(read_backing_word(ordinary.backing, kSingleOffset), kSingleStored[0]);
  EXPECT_EQ(endpoint->diagnostics().submissions, before_ordinary.submissions);
  EXPECT_EQ(endpoint->diagnostics().effects, before_ordinary.effects);
  process->unmap_pages(code_va, kBytes);
  ASSERT_EQ(driver_->close(process_id_), 0);
  process_id_ = 0;
  EXPECT_FALSE(imported_access->try_write_contiguous(imported.va_addr + kRawOffset, payload));
  EXPECT_EQ(read_backing_word(imported_grant.backing, 0), kRawOriginal.front());
  kfd_ioctl_free_memory_of_gpu_args free_import{};
  free_import.handle = imported.handle;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_import), 0);
  EXPECT_FALSE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      importer_id, imported.va_addr + kRawOffset, 4));
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, ControlledBackingRejectsDmabufAliasesAndSurvivesIpcReexport) {
  constexpr size_t kBytes = 4096;
  const auto allocate = [&]() {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    return allocation;
  };

  const auto prior_export = allocate();
  ASSERT_NE(prior_export.handle, 0u);
  kfd_ioctl_export_dmabuf_args dmabuf{};
  dmabuf.handle = prior_export.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_EXPORT_DMABUF, &dmabuf), 0);
  ASSERT_GE(static_cast<int>(dmabuf.dmabuf_fd), 0);
  EXPECT_FALSE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, prior_export.handle));
  EXPECT_EQ(::close(static_cast<int>(dmabuf.dmabuf_fd)), 0);

  const auto controlled = allocate();
  ASSERT_NE(controlled.handle, 0u);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, controlled.handle));
  dmabuf = {};
  dmabuf.handle = controlled.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_EXPORT_DMABUF, &dmabuf), -EOPNOTSUPP);

  kfd_ioctl_ipc_export_handle_args first_export{};
  first_export.handle = controlled.handle;
  first_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &first_export), 0);
  const uint32_t first_importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(first_importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args first_import{};
  std::copy(std::begin(first_export.share_handle), std::end(first_export.share_handle),
            std::begin(first_import.share_handle));
  first_import.gpu_id = kOwner;
  first_import.va_addr = controlled.va_addr + 8 * kBytes;
  kfd_ioctl_alloc_memory_of_gpu_args old_alias{};
  old_alias.va_addr = first_import.va_addr;
  old_alias.size = kBytes;
  old_alias.gpu_id = kOwner;
  old_alias.flags = controlled.flags;
  ASSERT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &old_alias), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args old_map{};
  old_map.handle = old_alias.handle;
  old_map.n_devices = 1;
  old_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &old_map), 0);
  const auto first_importer = driver_->find_process(first_importer_id);
  ASSERT_NE(first_importer, nullptr);
  const auto old_access = machine_->soc(1)->gpu_vm().snapshot_vmid(first_importer_id);
  ASSERT_TRUE(old_access);
  constexpr uint32_t kOldWord = 0x12345678u;
  constexpr uint32_t kAfterRefusal = 0x87654321u;
  ASSERT_EQ(old_access->atomic_store(old_alias.va_addr, 4, kOldWord),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &first_import),
            -EINVAL);
  EXPECT_EQ(old_access->atomic_store(old_alias.va_addr, 4, kAfterRefusal),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  const auto old_backing = first_importer->gpu_local_backing_grant(kOwner, old_alias.va_addr, 4);
  ASSERT_TRUE(old_backing.backing);
  uint32_t old_observed = 0;
  std::memcpy(&old_observed, old_backing.backing.data(), sizeof(old_observed));
  EXPECT_EQ(old_observed, kAfterRefusal);
  EXPECT_FALSE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      first_importer_id, first_import.va_addr, 4));
  kfd_ioctl_free_memory_of_gpu_args free_old{};
  free_old.handle = old_alias.handle;
  ASSERT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_old), 0);
  alignas(4096) std::array<std::byte, kBytes> resident_page{};
  ASSERT_EQ(first_importer->map_pages(first_import.va_addr, resident_page.data(), kBytes,
                                      rocjitsu::amdgpu::Mtype::RW,
                                      rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  EXPECT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &first_import),
            -EINVAL);
  {
    std::shared_lock lock(first_importer->page_table_mutex_);
    const auto page =
        first_importer->page_table_.find(first_import.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, first_importer->page_table_.end());
    EXPECT_EQ(page->second.mtype, rocjitsu::amdgpu::Mtype::RW);
  }
  ASSERT_EQ(first_importer->unmap_pages(first_import.va_addr, kBytes),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  auto busy_writer = first_importer->raw_write_gate_->try_acquire(first_import.va_addr, kBytes);
  ASSERT_TRUE(busy_writer);
  EXPECT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &first_import),
            -EAGAIN);
  EXPECT_FALSE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      first_importer_id, first_import.va_addr, 4));
  busy_writer.reset();
  ASSERT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &first_import), 0);
  dmabuf = {};
  dmabuf.handle = first_import.handle;
  EXPECT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_EXPORT_DMABUF, &dmabuf), -EOPNOTSUPP);

  kfd_ioctl_ipc_export_handle_args second_export{};
  second_export.handle = first_import.handle;
  second_export.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(first_importer_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &second_export), 0);
  const uint32_t second_importer_id = driver_->open_process(/*client_pid=*/4244);
  ASSERT_NE(second_importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args second_import{};
  std::copy(std::begin(second_export.share_handle), std::end(second_export.share_handle),
            std::begin(second_import.share_handle));
  second_import.gpu_id = kOwner;
  second_import.va_addr = controlled.va_addr + 16 * kBytes;
  ASSERT_EQ(driver_->ioctl(second_importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &second_import), 0);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = second_import.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(second_importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto second_importer = driver_->find_process(second_importer_id);
  ASSERT_NE(second_importer, nullptr);
  const auto reexported = second_importer->gpu_peer_backing_grant(kOwner, second_import.va_addr, 4);
  EXPECT_TRUE(reexported.admission.allowed);
  EXPECT_FALSE(reexported.admission.direct_backing_write_allowed);
  EXPECT_TRUE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      second_importer_id, second_import.va_addr, 4));

  EXPECT_EQ(driver_->close(second_importer_id), 0);
  EXPECT_EQ(driver_->close(first_importer_id), 0);
}

TEST_F(KfdPeerBindingTest, ControlledPeerEnableRetriesWhileRawWriterActive) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args ordinary{};
  ordinary.size = kBytes;
  ordinary.gpu_id = kOwner;
  ordinary.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ordinary), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = ordinary.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  ASSERT_TRUE(process->gpu_access_grant(kOwner, ordinary.va_addr, 4).allowed);
  auto raw_writer = process->raw_write_gate_->try_acquire(ordinary.va_addr, ordinary.size);
  ASSERT_TRUE(raw_writer);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = ordinary.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  kfd_ioctl_alloc_memory_of_gpu_args controlled{};
  controlled.va_addr = ordinary.va_addr;
  controlled.size = kBytes;
  controlled.gpu_id = kOwner;
  controlled.flags = ordinary.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &controlled), 0);
  ASSERT_EQ(controlled.va_addr, ordinary.va_addr);
  EXPECT_FALSE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, controlled.handle));
  for (uint32_t ordinal : {0u, 1u}) {
    EXPECT_FALSE(machine_->soc(ordinal)->gpu_vm().controlled_cache_backing_overlaps(
        process_id_, controlled.va_addr, 4));
  }

  raw_writer.reset();
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, controlled.handle));
  for (uint32_t ordinal : {0u, 1u}) {
    EXPECT_TRUE(machine_->soc(ordinal)->gpu_vm().controlled_cache_backing_overlaps(
        process_id_, controlled.va_addr, 4));
  }
  map.handle = controlled.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto grant = process->gpu_access_grant(kOwner, controlled.va_addr, 4);
  ASSERT_TRUE(grant.allowed);
  EXPECT_FALSE(grant.direct_backing_write_allowed);
}

TEST_F(KfdPeerBindingTest, ControlledPeerCacheHitSurvivesRefusedOwnerDirtyWriteback) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 16;
  constexpr size_t kMscOffset = 256;
  constexpr uint32_t kOriginal = 0x12345678u;
  constexpr uint32_t kDirty = 0x87654321u;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
  for (uint32_t gpu_id : {kOwner, kRequester}) {
    if (gpu_id == kRequester) {
      kfd_ioctl_ipc_export_handle_args exported{};
      exported.handle = allocation.handle;
      exported.gpu_id = kOwner;
      ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    }
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  // This process has one page table: both MAP grants name the same VA and
  // canonical BO, so both GPU-local cache sinks must see the guard.
  EXPECT_TRUE(machine_->soc(0)->gpu_vm().controlled_cache_backing_overlaps(
      process_id_, allocation.va_addr + kOffset, sizeof(kOriginal)));
  EXPECT_TRUE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      process_id_, allocation.va_addr + kOffset, sizeof(kOriginal)));
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kOffset, &kOriginal, sizeof(kOriginal));
  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u);
  code[0] = 0xC0020000u; // s_load_dword s0, s[0:1], 0x0
  code[1] = 0;
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = process->next_handle_++;
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(code_va, code.data(), kBytes, Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*handle);
  wave->set_exec(1);
  const auto load_scalar = [&] {
    wave->pc = code_va;
    const uint64_t address = allocation.va_addr + kOffset;
    cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(address));
    cu->write_sgpr(wave->sgpr_alloc().base + 1, static_cast<uint32_t>(address >> 32));
    cu->step();
    for (int attempt = 0; attempt < 8 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
         ++attempt) {
      cu->step();
      if (wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY) {
        (void)engine_.step();
      }
    }
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), kOriginal);
  };

  load_scalar();
  const uint64_t filled_effects = machine_->peer_memory_fabric()->diagnostics().effects;
  ASSERT_GT(filled_effects, 0u);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(owner_access);
  const auto dirty_grant =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, sizeof(kDirty));
  ASSERT_TRUE(dirty_grant.admission.allowed);
  ASSERT_NE(dirty_grant.admission.generation, 0u);
  std::array<std::pair<uint32_t, uint8_t>, sizeof(kDirty)> dirty_bytes{};
  const auto *dirty_source = reinterpret_cast<const uint8_t *>(&kDirty);
  for (size_t index = 0; index < dirty_bytes.size(); ++index) {
    dirty_bytes[index] = {kOffset + static_cast<uint32_t>(index), dirty_source[index]};
  }
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocation.va_addr, process_id_, owner_access->cache_identity(),
      dirty_grant.admission.generation, dirty_bytes);
  EXPECT_EQ(owner_l2->flush_line(allocation.va_addr, process_id_), VmAccessOutcome::Unavailable);
  EXPECT_EQ(owner_l2->invalidate_range(allocation.va_addr + kOffset, sizeof(kDirty), process_id_),
            VmAccessOutcome::Unavailable);
  auto *owner_msc = machine_->soc(1)->iod(0)->msc();
  ASSERT_NE(owner_msc, nullptr);
  const auto owner_grant = process->gpu_peer_backing_grant(
      kOwner, allocation.va_addr + kMscOffset, rocjitsu::amdgpu::MemorySideCache::LINE_SIZE);
  ASSERT_TRUE(owner_grant.admission.allowed);
  ASSERT_NE(owner_grant.admission.generation, 0u);
  std::array<uint8_t, rocjitsu::amdgpu::MemorySideCache::LINE_SIZE> msc_dirty{};
  msc_dirty.fill(0x6b);
  KfdPreparedProviderTestAccess::store_dirty_msc_line(*owner_msc, allocation.va_addr + kMscOffset,
                                                      process_id_, owner_access->cache_identity(),
                                                      owner_grant.admission.generation, msc_dirty);
  EXPECT_EQ(owner_msc->flush_range(allocation.va_addr + kMscOffset, 4, process_id_),
            VmAccessOutcome::Unavailable);
  EXPECT_EQ(owner_msc->flush_all(), VmAccessOutcome::Unavailable);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *owner_msc, allocation.va_addr + kMscOffset, process_id_));
  const std::array domains{
      rocjitsu::amdgpu::DeviceCacheDomain{machine_->soc(1)->cache_coherence(), kOwner}};
  auto refused = rocjitsu::amdgpu::DeviceCacheCoherence::acquire_cache_maintenance_group(
      domains, rocjitsu::amdgpu::DeviceCacheOperation::WritebackInvalidate,
      KfdPreparedProviderTestAccess::ordinary_resolver(*driver_));
  ASSERT_TRUE(refused.succeeded());
  EXPECT_EQ(refused.value().outcome, rocjitsu::amdgpu::CacheMaintenanceOutcome::Retry);
  EXPECT_TRUE(refused.value().leases.empty());
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocation.va_addr,
                                                           process_id_, kOffset));
  uint32_t canonical = 0;
  std::memcpy(&canonical, backing.backing.data() + kOffset, sizeof(canonical));
  EXPECT_EQ(canonical, kOriginal);
  EXPECT_EQ(backing.backing.bytes()[kMscOffset], std::byte{0});
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, filled_effects);
  load_scalar();
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, filled_effects);

  process->unmap_pages(code_va, kBytes);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(machine_->soc(0)->gpu_vm().controlled_cache_backing_overlaps(
      process_id_, allocation.va_addr + kOffset, sizeof(kOriginal)));
  EXPECT_FALSE(machine_->soc(1)->gpu_vm().controlled_cache_backing_overlaps(
      process_id_, allocation.va_addr + kOffset, sizeof(kOriginal)));
  std::memcpy(&canonical, backing.backing.data() + kOffset, sizeof(canonical));
  EXPECT_EQ(canonical, kDirty);
  EXPECT_EQ(backing.backing.bytes()[kMscOffset], std::byte{0x6b});
}

TEST_F(KfdPeerBindingTest, UnrelatedDrainCannotPublishControlledDirtyLine) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyOffset = 16;
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  for (size_t index = 0; index < allocations.size(); ++index) {
    auto &allocation = allocations[index];
    allocation.size = kBytes;
    allocation.gpu_id = kOwner;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    if (index == 1) {
      ASSERT_TRUE(
          driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
    }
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
  }

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(owner_access);
  const auto protected_grant =
      process->gpu_peer_backing_grant(kOwner, allocations[1].va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(protected_grant.admission.allowed);
  ASSERT_TRUE(protected_grant.backing);
  protected_grant.backing.bytes()[kDirtyOffset] = std::byte{0x13};
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocations[1].va_addr, process_id_, owner_access->cache_identity(),
      protected_grant.admission.generation, dirty_bytes);
  const uint64_t before_writes = owner_l2->backing_write_transactions();
  const uint64_t before_effects = machine_->peer_memory_fabric()->diagnostics().effects;

  kfd_ioctl_free_memory_of_gpu_args free_a{};
  free_a.handle = allocations[0].handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_a), -EIO);
  EXPECT_EQ(protected_grant.backing.bytes()[kDirtyOffset], std::byte{0x13});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocations[1].va_addr,
                                                           process_id_, kDirtyOffset));
  EXPECT_EQ(owner_l2->backing_write_transactions(), before_writes);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, before_effects);

  // The failed A drain remains closed. Remove only the test-created B writer,
  // then retry A and retire B through their ordinary KFD ownership paths.
  KfdPreparedProviderTestAccess::discard_dirty_l2_line(*owner_l2, allocations[1].va_addr,
                                                       process_id_);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_a), 0);
  kfd_ioctl_free_memory_of_gpu_args free_b{};
  free_b.handle = allocations[1].handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_b), 0);
}

// HIP waits for a kernel on a signal without an event (event id zero), so the
// command processor interrupt after that dispatch's signal decrement must
// still wake sleeping host signal waits.
TEST_F(KfdPeerBindingTest, GpuOnlyAqlDispatchWakesHostSignalWaits) {
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  blocked_arena_ = std::make_unique<KfdPeerAqlArena>();
  kfd_ioctl_create_queue_args queue{};
  void *doorbell_page = nullptr;
  ASSERT_TRUE(prepare_aql_queue(process_id_, process, *blocked_arena_, queue, doorbell_page));
  // AMD signal layout: kind, value, event mailbox pointer, event id.
  const auto *signal =
      reinterpret_cast<const uint64_t *>(blocked_arena_->bytes.data() + kAqlSignalOffset);
  ASSERT_EQ(signal[kAqlSignalValueIndex + 1], 0u);
  ASSERT_EQ(signal[kAqlSignalValueIndex + 2], 0u);

  const rocjitsu::HostSignalWaitNotifier &notifier = rocjitsu::HostSignalWaitNotifier::instance();
  const uint32_t notifications_before = notifier.generation();
  submit_aql_one_wave(*blocked_arena_, queue, doorbell_page);
  for (unsigned attempt = 0; attempt < 10000 && (aql_signal_value(*blocked_arena_) != 0 ||
                                                 notifier.generation() == notifications_before);
       ++attempt) {
    (void)engine_.step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(aql_signal_value(*blocked_arena_), 0u);
  EXPECT_NE(notifier.generation(), notifications_before);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
}

TEST_F(KfdPeerBindingTest, ProductionAqlCompletionRetriesAfterSelectedPeerWriteback) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr uint32_t kDirtyOffset = 16;

  kfd_ioctl_alloc_memory_of_gpu_args controlled{};
  controlled.size = kAqlPage;
  controlled.gpu_id = kOwner;
  controlled.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &controlled), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, controlled.handle));
  for (uint32_t gpu_id : {kOwner, kRequester}) {
    if (gpu_id == kRequester) {
      kfd_ioctl_ipc_export_handle_args exported{};
      exported.handle = controlled.handle;
      exported.gpu_id = kOwner;
      ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    }
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = controlled.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0) << gpu_id;
  }

  const auto owner_process = driver_->find_process(process_id_);
  ASSERT_NE(owner_process, nullptr);
  const auto backing =
      owner_process->gpu_peer_backing_grant(kOwner, controlled.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(backing.admission.allowed);
  ASSERT_TRUE(backing.backing);
  backing.backing.bytes()[kDirtyOffset] = std::byte{0x13};

  const uint32_t other_process_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(other_process_id, 0u);
  additional_process_ids_.push_back(other_process_id);
  const auto other_process = driver_->find_process(other_process_id);
  ASSERT_NE(other_process, nullptr);
  blocked_arena_ = std::make_unique<KfdPeerAqlArena>();
  independent_arena_ = std::make_unique<KfdPeerAqlArena>();
  kfd_ioctl_create_queue_args blocked_queue{};
  kfd_ioctl_create_queue_args independent_queue{};
  void *blocked_doorbell_page = nullptr;
  void *independent_doorbell_page = nullptr;
  ASSERT_TRUE(prepare_aql_queue(process_id_, owner_process, *blocked_arena_, blocked_queue,
                                blocked_doorbell_page));
  ASSERT_TRUE(prepare_aql_queue(other_process_id, other_process, *independent_arena_,
                                independent_queue, independent_doorbell_page));

  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(owner_access);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*owner_l2, controlled.va_addr, process_id_,
                                                      owner_access->cache_identity(),
                                                      backing.admission.generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                           process_id_, kDirtyOffset));

  auto *owner_cp = machine_->soc(1)->xcd(0)->command_processor();
  ASSERT_NE(owner_cp, nullptr);
  const auto dispatched_workgroups = [&] {
    uint64_t total = 0;
    for (uint32_t xcd = 0; xcd < machine_->soc(1)->num_xcds(); ++xcd) {
      total += machine_->soc(1)->xcd(xcd)->command_processor()->dispatched_workgroups();
    }
    return total;
  };
  const uint64_t before_dispatch = dispatched_workgroups();
  submit_aql_one_wave(*blocked_arena_, blocked_queue, blocked_doorbell_page);
  for (unsigned attempt = 0;
       attempt < 10000 &&
       (owner_cp->accepted_entry_count_for_test(blocked_queue.queue_id, process_id_) != 1 ||
        dispatched_workgroups() != before_dispatch + 1 ||
        !owner_cp->completion_flush_retry_pending_for_test(blocked_queue.queue_id, process_id_));
       ++attempt) {
    (void)engine_.step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(owner_cp->accepted_entry_count_for_test(blocked_queue.queue_id, process_id_), 1u);
  ASSERT_EQ(dispatched_workgroups(), before_dispatch + 1);
  // The retained completion still owns its ring slot while its flush retries.
  ASSERT_EQ(aql_read_pointer(*blocked_arena_), 0u);
  ASSERT_TRUE(
      owner_cp->completion_flush_retry_pending_for_test(blocked_queue.queue_id, process_id_));
  for (unsigned attempt = 0; attempt < 200; ++attempt) {
    (void)engine_.step();
  }
  ASSERT_EQ(aql_signal_value(*blocked_arena_), 1u);
  ASSERT_FALSE(owner_cp->queue_faulted_for_test(blocked_queue.queue_id, process_id_));
  ASSERT_TRUE(
      owner_cp->completion_flush_retry_pending_for_test(blocked_queue.queue_id, process_id_));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                           process_id_, kDirtyOffset));
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0x13});

  submit_aql_one_wave(*independent_arena_, independent_queue, independent_doorbell_page);
  for (unsigned attempt = 0; attempt < 10000 && aql_signal_value(*independent_arena_) != 0;
       ++attempt) {
    (void)engine_.step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(aql_signal_value(*independent_arena_), 0u);
  ASSERT_EQ(aql_signal_value(*blocked_arena_), 1u);
  EXPECT_TRUE(
      owner_cp->completion_flush_retry_pending_for_test(blocked_queue.queue_id, process_id_));
  EXPECT_EQ(aql_read_pointer(*independent_arena_), 1u);
  EXPECT_EQ(owner_cp->accepted_entry_count_for_test(independent_queue.queue_id, other_process_id),
            1u);
  EXPECT_EQ(owner_cp->accepted_entry_count_for_test(blocked_queue.queue_id, process_id_), 1u);
  EXPECT_EQ(dispatched_workgroups(), before_dispatch + 2);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                           process_id_, kDirtyOffset));
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0x13});

  // The unrelated process can retire its ordinary GTT queue while the owner's
  // retained completion snapshot and controlled writer remain live.
  ASSERT_EQ(driver_->close(other_process_id), 0);
  additional_process_ids_.clear();
  EXPECT_EQ(aql_signal_value(*blocked_arena_), 1u);
  EXPECT_TRUE(
      owner_cp->completion_flush_retry_pending_for_test(blocked_queue.queue_id, process_id_));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                           process_id_, kDirtyOffset));
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0x13});

  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*requester_handle);
  ASSERT_TRUE(requester_access);
  ASSERT_EQ(requester_access->classify_data_route(controlled.va_addr + kDirtyOffset, 1,
                                                  rocjitsu::amdgpu::VmAccessKind::Read),
            rocjitsu::amdgpu::VmDataRoute::Deferred);
  const uint64_t before_peer_effects = machine_->peer_memory_fabric()->diagnostics().effects;
  std::array<std::byte, 1> observed{};
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome =
      requester_access->read(controlled.va_addr + kDirtyOffset, observed, progress, token);
  for (unsigned attempt = 0; attempt < 32 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = requester_access->read(controlled.va_addr + kDirtyOffset, observed, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, observed.size());
  EXPECT_EQ(observed[0], std::byte{0xa5});
  EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, before_peer_effects + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                            process_id_, kDirtyOffset));

  for (unsigned attempt = 0; attempt < 10000 && aql_signal_value(*blocked_arena_) != 0; ++attempt) {
    (void)engine_.step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(aql_signal_value(*blocked_arena_), 0u);
  for (unsigned attempt = 0; attempt < 200; ++attempt) {
    (void)engine_.step();
  }
  EXPECT_EQ(aql_signal_value(*blocked_arena_), 0u);
  EXPECT_EQ(aql_read_pointer(*blocked_arena_), 1u);
  EXPECT_EQ(owner_cp->accepted_entry_count_for_test(blocked_queue.queue_id, process_id_), 1u);
  EXPECT_EQ(dispatched_workgroups(), before_dispatch + 2);
  EXPECT_FALSE(owner_cp->queue_faulted_for_test(blocked_queue.queue_id, process_id_));
}

TEST_F(KfdPeerBindingTest, SelectedUnmapCannotPublishPendingAqlCompletion) {
  verify_completion_blocked_by_selected_retirement(SelectedRetirement::Unmap);
}

TEST_F(KfdPeerBindingTest, SelectedFreeCannotPublishPendingAqlCompletion) {
  verify_completion_blocked_by_selected_retirement(SelectedRetirement::Free);
}

TEST_F(KfdPeerBindingTest, ProcessCloseCannotPublishPendingAqlCompletion) {
  verify_completion_blocked_by_selected_retirement(SelectedRetirement::Close);
}

TEST_F(KfdPeerBindingTest, ControlledGuardSurvivesFailedFreeThenReleasesReusedVa) {
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_TRUE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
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
  auto &owner_vm = machine_->soc(1)->gpu_vm();
  ASSERT_TRUE(owner_vm.controlled_cache_backing_overlaps(process_id_, allocation.va_addr, 4));

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  driver_->fail_next_alias_free_final_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), -ENOMEM);
  EXPECT_TRUE(owner_vm.controlled_cache_backing_overlaps(process_id_, allocation.va_addr, 4));
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(owner_vm.controlled_cache_backing_overlaps(process_id_, allocation.va_addr, 4));

  kfd_ioctl_alloc_memory_of_gpu_args reused{};
  reused.va_addr = allocation.va_addr;
  reused.size = kBytes;
  reused.gpu_id = kOwner;
  reused.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &reused), 0);
  ASSERT_EQ(reused.va_addr, allocation.va_addr);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = reused.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  constexpr uint32_t kValue = 0xabcdef12u;
  EXPECT_EQ(owner_l2->write(reused.va_addr, reinterpret_cast<const uint8_t *>(&kValue),
                            sizeof(kValue), Mtype::RW, process_id_),
            VmAccessOutcome::Complete);
  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    host_ptr = process->allocations_.at(reused.handle).host_ptr;
  }
  ASSERT_NE(host_ptr, nullptr);
  uint32_t observed = 0;
  std::memcpy(&observed, host_ptr, sizeof(observed));
  EXPECT_EQ(observed, kValue);
}

TEST_F(KfdPeerBindingTest, RejectedEnableLeavesOrdinaryOwnerBackingUnguarded) {
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 16;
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
  EXPECT_FALSE(
      driver_->enable_cacheable_peer_allocation_for_testing(process_id_, allocation.handle));
  for (uint32_t ordinal : {0u, 1u}) {
    EXPECT_FALSE(machine_->soc(ordinal)->gpu_vm().controlled_cache_backing_overlaps(
        process_id_, allocation.va_addr + kOffset, 4));
  }

  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  constexpr uint32_t kValue = 0xabcdef12u;
  EXPECT_EQ(owner_l2->write(allocation.va_addr + kOffset,
                            reinterpret_cast<const uint8_t *>(&kValue), sizeof(kValue), Mtype::RW,
                            process_id_),
            VmAccessOutcome::Complete);
  EXPECT_EQ(owner_l2->flush_line(allocation.va_addr, process_id_), VmAccessOutcome::Complete);
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  void *host_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    host_ptr = process->allocations_.at(allocation.handle).host_ptr;
  }
  ASSERT_NE(host_ptr, nullptr);
  uint32_t observed = 0;
  std::memcpy(&observed, static_cast<uint8_t *>(host_ptr) + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kValue);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdPeerBindingTest, RoutesOnlyGrantedLeasedPeerChunksAndRetainsPreparedBacking) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  uint32_t mapped_gpu = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&mapped_gpu);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  mapped_gpu = kRequester;
  map.n_success = 0;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);

  const uint32_t pid = process_id_;
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);
  const uint64_t local_va = allocation.va_addr - kBytes;
  alignas(4096) std::array<std::byte, kBytes> local_bytes{};
  local_bytes[kBytes - 2] = std::byte{0xa1};
  local_bytes[kBytes - 1] = std::byte{0xb2};
  {
    std::lock_guard lock(process->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation local{};
    local.gpu_va = local_va;
    local.size = kBytes;
    local.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    local.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    local.handle = process->next_handle_++;
    local.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[local.handle] = local;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(local_va, local_bytes.data(), local_bytes.size(), rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(pid);
  ASSERT_TRUE(handle);
  auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  EXPECT_EQ(
      access->classify_data_route(allocation.va_addr, 4, rocjitsu::amdgpu::VmAccessKind::Read),
      VmDataRoute::Faulted);

  // Public peer MAP is still closed. Publish only the directed fixture grant
  // to exercise the already registered requester's live binding.
  {
    std::lock_guard lock(process->alloc_mutex_);
    auto &record = process->allocations_.at(allocation.handle);
    record.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->publish_gpu_grants_locked();
  }
  EXPECT_EQ(
      access->classify_data_route(allocation.va_addr, 4, rocjitsu::amdgpu::VmAccessKind::Read),
      VmDataRoute::Deferred);
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.at(allocation.handle).gpu_id = kOwner + 2;
    process->publish_gpu_grants_locked();
  }
  EXPECT_EQ(
      access->classify_data_route(allocation.va_addr, 4, rocjitsu::amdgpu::VmAccessKind::Read),
      VmDataRoute::Faulted);
  std::array<std::byte, 4> denied_bytes{};
  std::size_t denied_progress = 0;
  rocjitsu::amdgpu::VmTransferToken denied_token;
  EXPECT_EQ(access->read(allocation.va_addr, denied_bytes, denied_progress, denied_token),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(denied_progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.at(allocation.handle).gpu_id = kOwner;
    process->publish_gpu_grants_locked();
  }
  EXPECT_EQ(
      access->classify_data_route(allocation.va_addr, 4, rocjitsu::amdgpu::VmAccessKind::Execute),
      VmDataRoute::Faulted);
  EXPECT_EQ(
      access->classify_data_route(local_va + kBytes - 2, 4, rocjitsu::amdgpu::VmAccessKind::Read),
      VmDataRoute::Deferred);
  EXPECT_EQ(access->resolve_host_pointer(allocation.va_addr, 4), nullptr);

  std::array<std::byte, 4> value{};
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  // A grant without canonical export backing cannot read through the process
  // page table, even though that host mapping is present.
  EXPECT_EQ(access->read(allocation.va_addr, value, progress, token), VmAccessOutcome::Faulted);
  EXPECT_EQ(progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  auto retained = process->gpu_peer_backing_grant(kRequester, allocation.va_addr + 8, 4).backing;
  ASSERT_TRUE(retained);
  std::array<std::byte, 4> retained_before{};
  std::ranges::copy(retained.bytes(), retained_before.begin());
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.at(allocation.handle).gpu_id = kOwner + 2;
    process->publish_gpu_grants_locked();
  }
  EXPECT_EQ(
      access->classify_data_route(allocation.va_addr, 4, rocjitsu::amdgpu::VmAccessKind::Read),
      VmDataRoute::Faulted);
  denied_progress = 0;
  EXPECT_EQ(access->read(allocation.va_addr, denied_bytes, denied_progress, denied_token),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(denied_progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);
  {
    std::lock_guard lock(process->alloc_mutex_);
    process->allocations_.at(allocation.handle).gpu_id = kOwner;
    process->publish_gpu_grants_locked();
  }

  const std::array<std::byte, 4> mixed_payload{std::byte{0x51}, std::byte{0x62}, std::byte{0x73},
                                               std::byte{0x84}};
  progress = 0;
  VmAccessOutcome mixed_outcome =
      access->write(local_va + kBytes - 2, mixed_payload, progress, token);
  EXPECT_EQ(mixed_outcome, VmAccessOutcome::Unavailable);
  EXPECT_EQ(progress, 2u);
  for (int attempt = 0; attempt < 8 && mixed_outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    mixed_outcome = access->write(local_va + kBytes - 2, mixed_payload, progress, token);
  }
  ASSERT_EQ(mixed_outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, mixed_payload.size());
  EXPECT_EQ(local_bytes[kBytes - 2], mixed_payload[0]);
  EXPECT_EQ(local_bytes[kBytes - 1], mixed_payload[1]);

  std::array<std::byte, 4> mixed_result{};
  progress = 0;
  mixed_outcome = access->read(local_va + kBytes - 2, mixed_result, progress, token);
  EXPECT_EQ(mixed_outcome, VmAccessOutcome::Unavailable);
  EXPECT_EQ(progress, 2u);
  for (int attempt = 0; attempt < 8 && mixed_outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    mixed_outcome = access->read(local_va + kBytes - 2, mixed_result, progress, token);
  }
  ASSERT_EQ(mixed_outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(mixed_result, mixed_payload);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);

  // Fetch a real gfx9 scalar load from the requester's KFD binding. The
  // instruction must wait for the endpoint, while a second load from the
  // system page retains the ordinary scalar-cache path.
  const uint64_t code_va = local_va - kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code[0] = 0xC0020000u; // s_load_dword s0, s[0:1], 0x0
  code[1] = 0;
  code[2] = 0xBF800000u; // s_nop 0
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
    instruction.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->allocations_[instruction.handle] = instruction;
    process->publish_gpu_grants_locked();
  }
  process->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
                     rocjitsu::KfdProcess::HostExtentOwner::Driver);
  auto peer_word = process->gpu_peer_backing_grant(kRequester, allocation.va_addr + 16, 4).backing;
  ASSERT_TRUE(peer_word);
  constexpr uint32_t kPeerWord = 0x12345678u;
  std::memcpy(peer_word.data(), &kPeerWord, sizeof(kPeerWord));
  constexpr uint32_t kLocalWord = 0xa5b6c7d8u;
  std::memcpy(local_bytes.data() + kBytes - 8, &kLocalWord, sizeof(kLocalWord));

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(pid);
  wave->set_address_space(*handle);
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(allocation.va_addr + 16));
  cu->write_sgpr(wave->sgpr_alloc().base + 1,
                 static_cast<uint32_t>((allocation.va_addr + 16) >> 32));
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  ASSERT_TRUE(engine_.step());
  for (int attempt = 0; attempt < 8 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
       ++attempt) {
    cu->step();
  }
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), kPeerWord);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 3u);

  wave->pc = code_va;
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(local_va + kBytes - 8));
  cu->write_sgpr(wave->sgpr_alloc().base + 1, static_cast<uint32_t>((local_va + kBytes - 8) >> 32));
  cu->step();
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), kLocalWord);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 3u);

  auto peer_store = process->gpu_peer_backing_grant(kRequester, allocation.va_addr + 20, 4).backing;
  ASSERT_TRUE(peer_store);
  constexpr uint32_t kStoredPeerWord = 0xfedcba98u;
  wave->pc = code_va + 12;
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(allocation.va_addr + 20));
  cu->write_sgpr(wave->sgpr_alloc().base + 1,
                 static_cast<uint32_t>((allocation.va_addr + 20) >> 32));
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kStoredPeerWord);
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  ASSERT_TRUE(engine_.step());
  for (int attempt = 0; attempt < 8 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
       ++attempt) {
    cu->step();
  }
  uint32_t observed_peer_store = 0;
  std::memcpy(&observed_peer_store, peer_store.data(), sizeof(observed_peer_store));
  EXPECT_EQ(observed_peer_store, kStoredPeerWord);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 4u);

  constexpr uint32_t kStoredLocalWord = 0x10203040u;
  wave->pc = code_va + 12;
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(local_va + kBytes - 8));
  cu->write_sgpr(wave->sgpr_alloc().base + 1, static_cast<uint32_t>((local_va + kBytes - 8) >> 32));
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kStoredLocalWord);
  cu->step();
  uint32_t observed_local_store = 0;
  std::memcpy(&observed_local_store, local_bytes.data() + kBytes - 8, sizeof(observed_local_store));
  EXPECT_EQ(observed_local_store, kStoredLocalWord);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 4u);

  const std::array<std::byte, 4> payload{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                         std::byte{0x44}};
  progress = 0;
  EXPECT_EQ(access->write(allocation.va_addr + 8, payload, progress, token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  VmAccessOutcome outcome = VmAccessOutcome::Unavailable;
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(allocation.va_addr + 8, payload, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(progress, 0u);
  EXPECT_TRUE(std::ranges::equal(retained.bytes(), retained_before));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 4u);
  process->unmap_pages(local_va, kBytes);
  process->unmap_pages(code_va, kBytes);
}

} // namespace rocjitsu::kfd_test
