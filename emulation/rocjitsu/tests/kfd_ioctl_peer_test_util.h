// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "kfd_ioctl_test_util.h"

#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "simdojo/sim/simulation.h"
#include "util/diagnostic.h"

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
#include <cassert>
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
#include <optional>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::kfd_test {

inline uint32_t build_endpgm_word(rocjitsu::IsaFamily arch) {
  auto word = rocjitsu::build_s_endpgm(arch);
  if (word.failed()) {
    ADD_FAILURE() << "cannot encode endpgm for KFD test";
    std::abort();
  }
  return word.value();
}

inline rocjitsu::config::SystemPeerRouteProjection
project_test_routes(const rocjitsu::config::SystemGraph &graph, std::string_view node) {
  util::StringDiagnostic diagnostic;
  auto routes = graph.local_peer_routes(diagnostic.emitter(), node);
  if (routes.failed()) {
    ADD_FAILURE() << diagnostic.message();
    std::abort();
  }
  return std::move(routes.value());
}

struct alignas(4096) KfdPeerAqlArena {
  std::array<uint8_t, 4 * 4096> bytes{};
};

struct alignas(4096) KfdPeerCuCodePage {
  std::array<uint32_t, 4096 / sizeof(uint32_t)> words{};
};

class KfdPeerBindingTest : public ::testing::Test {
protected:
  static constexpr uint32_t kRequester = kGpuId + 1;
  static constexpr uint32_t kOwner = kGpuId;
  static constexpr size_t kAqlPage = 4096;
  static constexpr size_t kAqlRingOffset = kAqlPage;
  static constexpr size_t kAqlDescriptorOffset = 2 * kAqlPage;
  static constexpr size_t kAqlSignalOffset = 3 * kAqlPage;
  static constexpr uint32_t kAqlSignalValueIndex = 1;

  bool prepare_aql_queue(uint32_t process_id, const std::shared_ptr<rocjitsu::KfdProcess> &process,
                         KfdPeerAqlArena &arena, kfd_ioctl_create_queue_args &queue,
                         void *&doorbell_page) {
    using namespace rocjitsu::amdhsa;
    using rocjitsu::amdgpu::Mtype;
    static_assert(sizeof(amd_queue_t) <= kAqlPage);
    const uint64_t address = reinterpret_cast<uint64_t>(arena.bytes.data());
    {
      std::lock_guard lock(process->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation allocation{};
      allocation.gpu_va = address;
      allocation.size = arena.bytes.size();
      allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      allocation.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      allocation.handle = process->next_handle_++;
      allocation.admission_generations[kOwner] = process->next_gpu_admission_generation_locked();
      process->allocations_[allocation.handle] = allocation;
      process->publish_gpu_grants_locked();
    }
    if (process->map_pages(address, arena.bytes.data(), arena.bytes.size(), Mtype::UC,
                           rocjitsu::KfdProcess::HostExtentOwner::Driver) !=
        rocjitsu::KfdProcess::PageTableMutationResult::Applied) {
      return false;
    }

    kernel_descriptor_t descriptor{};
    descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
    std::memcpy(arena.bytes.data(), &descriptor, sizeof(descriptor));
    const uint32_t endpgm = build_endpgm_word(machine_->soc(1)->arch());
    std::memcpy(arena.bytes.data() + sizeof(descriptor), &endpgm, sizeof(endpgm));
    auto *signal = reinterpret_cast<uint64_t *>(arena.bytes.data() + kAqlSignalOffset);
    std::atomic_ref<uint64_t>(signal[kAqlSignalValueIndex]).store(1, std::memory_order_release);

    const off_t offset =
        static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kOwner));
    doorbell_page =
        driver_->mmap(process_id, nullptr, kAqlPage, PROT_READ | PROT_WRITE, MAP_SHARED, offset);
    if (doorbell_page == MAP_FAILED) {
      return false;
    }
    auto *queue_descriptor =
        reinterpret_cast<amd_queue_t *>(arena.bytes.data() + kAqlDescriptorOffset);
    queue.gpu_id = kOwner;
    queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    queue.ring_base_address = reinterpret_cast<uint64_t>(arena.bytes.data() + kAqlRingOffset);
    queue.ring_size = kAqlPage;
    queue.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor->read_dispatch_id);
    queue.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor->write_dispatch_id);
    queue.queue_percentage = 100;
    return driver_->ioctl(process_id, AMDKFD_IOC_CREATE_QUEUE, &queue) == 0;
  }

  static uint64_t aql_signal_value(const KfdPeerAqlArena &arena) {
    auto *signal = reinterpret_cast<const uint64_t *>(arena.bytes.data() + kAqlSignalOffset);
    return std::atomic_ref<uint64_t>(const_cast<uint64_t &>(signal[kAqlSignalValueIndex]))
        .load(std::memory_order_acquire);
  }

  static uint64_t aql_read_pointer(const KfdPeerAqlArena &arena) {
    auto *descriptor =
        reinterpret_cast<const amd_queue_t *>(arena.bytes.data() + kAqlDescriptorOffset);
    return std::atomic_ref<uint64_t>(const_cast<uint64_t &>(descriptor->read_dispatch_id))
        .load(std::memory_order_acquire);
  }

  static void submit_aql_one_wave(KfdPeerAqlArena &arena, const kfd_ioctl_create_queue_args &queue,
                                  void *doorbell_page, uint32_t wave_size = 64) {
    auto *packet =
        reinterpret_cast<hsa_kernel_dispatch_packet_t *>(arena.bytes.data() + kAqlRingOffset);
    packet->setup = 1;
    packet->workgroup_size_x = wave_size;
    packet->workgroup_size_y = packet->workgroup_size_z = 1;
    packet->grid_size_x = wave_size;
    packet->grid_size_y = packet->grid_size_z = 1;
    packet->kernel_object = reinterpret_cast<uint64_t>(arena.bytes.data());
    packet->completion_signal.handle =
        reinterpret_cast<uint64_t>(arena.bytes.data() + kAqlSignalOffset);
    // No acquire flush may consume the deliberately blocked line before the wave runs.
    constexpr uint16_t kHeader = HSA_PACKET_TYPE_KERNEL_DISPATCH |
                                 (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                                 (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    std::atomic_ref<uint16_t>(packet->header).store(kHeader, std::memory_order_release);
    auto *descriptor = reinterpret_cast<amd_queue_t *>(arena.bytes.data() + kAqlDescriptorOffset);
    std::atomic_ref<uint64_t>(const_cast<uint64_t &>(descriptor->write_dispatch_id))
        .store(1, std::memory_order_release);
    auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(doorbell_page) +
                                                  queue.doorbell_offset % kAqlPage);
    std::atomic_ref<uint64_t>(*doorbell).store(0, std::memory_order_release);
  }

  enum class SelectedRetirement { Unmap, Free, Close };

  void verify_completion_blocked_by_selected_retirement(SelectedRetirement operation) {
    using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
    using rocjitsu::amdgpu::L2Cache;
    constexpr uint32_t kDirtyOffset = 16;

    kfd_ioctl_alloc_memory_of_gpu_args controlled{};
    controlled.size = kAqlPage;
    controlled.gpu_id = kOwner;
    controlled.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &controlled), 0);
    ASSERT_TRUE(
        driver_->enable_cacheable_peer_allocation_for_testing(process_id_, controlled.handle));
    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = controlled.handle;
    exported.gpu_id = kOwner;
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    for (uint32_t gpu_id : {kOwner, kRequester}) {
      kfd_ioctl_map_memory_to_gpu_args map{};
      map.handle = controlled.handle;
      map.n_devices = 1;
      map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
      ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    }

    const auto process = driver_->find_process(process_id_);
    ASSERT_NE(process, nullptr);
    const auto aliases = process->gpu_canonical_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == controlled.va_addr && alias.gpu_id == kOwner;
    });
    ASSERT_NE(found, aliases->end());
    const auto owner_alias = *found;
    const auto backing =
        process->gpu_peer_backing_grant(kOwner, controlled.va_addr, L2Cache::LINE_SIZE);
    ASSERT_TRUE(backing.admission.allowed);
    ASSERT_TRUE(backing.backing);
    backing.backing.bytes()[kDirtyOffset] = std::byte{0x13};

    blocked_arena_ = std::make_unique<KfdPeerAqlArena>();
    kfd_ioctl_create_queue_args queue{};
    void *doorbell_page = nullptr;
    ASSERT_TRUE(prepare_aql_queue(process_id_, process, *blocked_arena_, queue, doorbell_page));
    const auto owner_access = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
    ASSERT_TRUE(owner_access);
    auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
    ASSERT_NE(owner_l2, nullptr);
    const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xa5}};
    KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
        *owner_l2, controlled.va_addr, process_id_, owner_access->cache_identity(),
        owner_alias.admission_generation, dirty_bytes);
    const uint64_t before_writes = owner_l2->backing_write_transactions();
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
    submit_aql_one_wave(*blocked_arena_, queue, doorbell_page);
    for (unsigned attempt = 0;
         attempt < 10000 &&
         (owner_cp->accepted_entry_count_for_test(queue.queue_id, process_id_) != 1 ||
          dispatched_workgroups() != before_dispatch + 1 ||
          !owner_cp->completion_flush_retry_pending_for_test(queue.queue_id, process_id_));
         ++attempt) {
      (void)engine_.step();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(owner_cp->accepted_entry_count_for_test(queue.queue_id, process_id_), 1u);
    ASSERT_EQ(dispatched_workgroups(), before_dispatch + 1);
    // The public consumer stays on this live packet until retirement completes.
    ASSERT_EQ(aql_read_pointer(*blocked_arena_), 0u);
    ASSERT_TRUE(owner_cp->completion_flush_retry_pending_for_test(queue.queue_id, process_id_));
    ASSERT_EQ(aql_signal_value(*blocked_arena_), 1u);
    ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                             process_id_, kDirtyOffset));

    auto held = driver_->hold_alias_ingress_for_testing(owner_alias);
    ASSERT_TRUE(held);
    uint32_t owner_id = kOwner;
    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = controlled.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = controlled.handle;
    auto pending = std::async(std::launch::async, [&] {
      if (operation == SelectedRetirement::Unmap) {
        return driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
      }
      if (operation == SelectedRetirement::Free) {
        return driver_->ioctl(process_id_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
      }
      return driver_->close(process_id_);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    const bool process_close = operation == SelectedRetirement::Close;
    bool checkpoint_reached = false;
    while (std::chrono::steady_clock::now() < deadline) {
      checkpoint_reached = process_close ? process->event_state_.is_closing() &&
                                               driver_->find_process(process_id_) == nullptr
                                         : driver_->alias_ingress_closed_for_testing(owner_alias);
      if (checkpoint_reached ||
          pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
        break;
      }
      std::this_thread::yield();
    }
    EXPECT_TRUE(checkpoint_reached);
    EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    if (checkpoint_reached) {
      // Process close waits for this permit before it can close the alias gate.
      EXPECT_EQ(driver_->alias_ingress_closed_for_testing(owner_alias), !process_close);
      const uint64_t before_retry_passes = owner_cp->doorbell_handle_count_for_test();
      (void)owner_cp->schedule_retry_event_for_test();
      for (unsigned attempt = 0;
           attempt < 10000 && owner_cp->doorbell_handle_count_for_test() == before_retry_passes;
           ++attempt) {
        (void)engine_.step();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      EXPECT_GT(owner_cp->doorbell_handle_count_for_test(), before_retry_passes);
      // The queue-head probe also proves its grid share has not been published.
      EXPECT_EQ(driver_->alias_ingress_closed_for_testing(owner_alias), !process_close);
      EXPECT_TRUE(owner_cp->completion_flush_retry_pending_for_test(queue.queue_id, process_id_));
      EXPECT_EQ(aql_signal_value(*blocked_arena_), 1u);
      EXPECT_FALSE(owner_cp->queue_faulted_for_test(queue.queue_id, process_id_));
      EXPECT_TRUE(process->gpu_alias_grant_current(owner_alias));
      EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                               process_id_, kDirtyOffset));
      EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0x13});
      EXPECT_EQ(owner_l2->backing_write_transactions(), before_writes);
      EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    }

    held->reset();
    if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
      std::fputs("selected retirement did not finish after releasing ingress permit\n", stderr);
      std::fflush(stderr);
      std::_Exit(124);
    }
    const int result = pending.get();
    EXPECT_EQ(result, 0);
    EXPECT_EQ(backing.backing.bytes()[kDirtyOffset], std::byte{0xa5});
    EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, controlled.va_addr,
                                                              process_id_, kDirtyOffset));
    if (operation == SelectedRetirement::Unmap) {
      EXPECT_EQ(unmap.n_success, 1u);
    }
    if (process_close) {
      EXPECT_EQ(owner_cp->queue_uses_kfd_abi_for_test(queue.queue_id, process_id_), std::nullopt);
      for (unsigned attempt = 0; attempt < 200; ++attempt) {
        (void)engine_.step();
      }
      EXPECT_EQ(aql_signal_value(*blocked_arena_), 1u);
      EXPECT_EQ(aql_read_pointer(*blocked_arena_), 0u);
    } else {
      for (unsigned attempt = 0; attempt < 10000 && aql_signal_value(*blocked_arena_) != 0;
           ++attempt) {
        (void)engine_.step();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      EXPECT_EQ(aql_signal_value(*blocked_arena_), 0u);
      EXPECT_EQ(aql_read_pointer(*blocked_arena_), 1u);
      EXPECT_FALSE(owner_cp->completion_flush_retry_pending_for_test(queue.queue_id, process_id_));
      EXPECT_FALSE(owner_cp->queue_faulted_for_test(queue.queue_id, process_id_));
    }
    if (process_close && result == 0) {
      process_id_ = 0;
    }
  }

  virtual const std::string &soc_config_path() const { return CONFIG_PATH; }
  virtual bool daemon_mode() const { return true; }
  virtual bool install_peer_route() const { return true; }
  virtual rocjitsu::config::SystemLinkClass peer_link_class() const {
    return rocjitsu::config::SystemLinkClass::ScaleUp;
  }

  void SetUp() override {
    auto requester = load_standalone_soc(soc_config_path());
    auto owner = load_standalone_soc(soc_config_path());
    ASSERT_NE(requester, nullptr);
    ASSERT_NE(owner, nullptr);
    std::vector<std::unique_ptr<rocjitsu::SoC>> socs;
    socs.push_back(std::move(requester));
    socs.push_back(std::move(owner));
    auto machine = std::make_unique<rocjitsu::VirtualMachine>(
        std::move(socs), std::vector<uint32_t>{kRequester, kOwner}, daemon_mode());
    machine_ = machine.get();
    engine_.topology().set_root(std::move(machine));
    rocjitsu::config::SystemGraph graph;
    graph.explicit_manifest = true;
    rocjitsu::config::SystemGpuInstance requester_gpu;
    requester_gpu.id = "requester";
    requester_gpu.device.gpu_id = kRequester;
    rocjitsu::config::SystemGpuInstance owner_gpu;
    owner_gpu.id = "owner";
    owner_gpu.device.gpu_id = kOwner;
    graph.nodes.push_back({"local", {std::move(requester_gpu), std::move(owner_gpu)}});
    if (install_peer_route()) {
      graph.endpoints = {{"e0", rocjitsu::config::SystemEndpointKind::Gpu, "requester", ""},
                         {"sw", rocjitsu::config::SystemEndpointKind::Switch, "", ""},
                         {"e1", rocjitsu::config::SystemEndpointKind::Gpu, "owner", ""}};
      graph.links = {{"e0", "sw", peer_link_class()}, {"e1", "sw", peer_link_class()}};
    }
    auto routes = project_test_routes(graph, "local");
    ASSERT_EQ(routes.routes().size(), install_peer_route() ? 1u : 0u);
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
    for (uint32_t process_id : additional_process_ids_) {
      if (driver_) {
        driver_->close(process_id);
      }
    }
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
  std::vector<uint32_t> additional_process_ids_;
  std::unique_ptr<KfdPeerAqlArena> blocked_arena_;
  std::unique_ptr<KfdPeerAqlArena> independent_arena_;
  std::unique_ptr<KfdPeerCuCodePage> controlled_code_page_;
  bool started_ = false;
};

class KfdCdna5PeerBindingTest : public KfdPeerBindingTest {
protected:
  const std::string &soc_config_path() const override { return CDNA5_CONFIG_PATH; }
};

// Ordinary CPU unmap tests need a client-owned view. Daemon mode instead maps
// the server's retained GPU backing, whose direct munmap is prohibited.
class KfdPeerClientMappingTest : public KfdPeerBindingTest {
protected:
  bool daemon_mode() const override { return false; }
};

class KfdCdna5PeerClientMappingTest : public KfdCdna5PeerBindingTest {
protected:
  bool daemon_mode() const override { return false; }
};

class KfdOwnerNoPeerRouteTest : public KfdPeerBindingTest {
protected:
  bool install_peer_route() const override { return false; }
};

} // namespace rocjitsu::kfd_test
