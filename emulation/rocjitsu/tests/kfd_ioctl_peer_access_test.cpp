// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_peer_test_util.h"

#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/sdma_packet_processor.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/peer_memory_fabric.h"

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
#include <optional>
#include <shared_mutex>
#include <span>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace rocjitsu::kfd_test {

TEST_F(KfdPeerBindingTest, IpcExportPublishesDirtyOwnerBytesBeforeUncachedPeerAlias) {
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 8;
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
  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  auto *owner_soc = machine_->soc(1);
  ASSERT_NE(owner_soc, nullptr);
  auto *owner_l2 = owner_soc->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const uint64_t owner_epoch = owner_soc->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  std::array<uint8_t, L2Cache::LINE_SIZE> dirty_line{};
  dirty_line[kOffset] = 0x7a;
  ASSERT_EQ(owner_l2->writeback_line(allocation.va_addr, dirty_line.data(), kOffset, 1, Mtype::RW,
                                     process_id_),
            VmAccessOutcome::Complete);
  {
    std::lock_guard lock(process->alloc_mutex_);
    ASSERT_NE(process->allocations_.at(allocation.handle).host_ptr, nullptr);
    EXPECT_EQ(static_cast<uint8_t *>(process->allocations_.at(allocation.handle).host_ptr)[kOffset],
              0u);
  }

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  const auto backing = process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, 1);
  ASSERT_TRUE(backing.backing);
  EXPECT_EQ(backing.backing.bytes()[0], std::byte{0x7a});
  EXPECT_FALSE(backing.admission.cacheable);
  EXPECT_GT(owner_soc->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::UC);
  }
  uint8_t owner_value = 0;
  ASSERT_EQ(owner_l2->read(allocation.va_addr + kOffset, &owner_value, 1, Mtype::UC, process_id_),
            VmAccessOutcome::Complete);
  EXPECT_EQ(owner_value, 0x7a);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  {
    std::shared_lock lock(importer->page_table_mutex_);
    const auto page =
        importer->page_table_.find(imported.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, importer->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::UC);
  }
  map.handle = imported.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kOwner, imported.va_addr + kOffset, 1);
  ASSERT_TRUE(imported_backing.backing);
  EXPECT_FALSE(imported_backing.admission.cacheable);
  uint8_t imported_value = 0;
  ASSERT_EQ(owner_l2->read(imported.va_addr + kOffset, &imported_value, 1, Mtype::UC, importer_id),
            VmAccessOutcome::Complete);
  EXPECT_EQ(imported_value, 0x7a);

  // Public peer MAP is closed until P2C6. Admit this single directed fixture
  // grant and drive the registered requester binding through the endpoint.
  {
    std::lock_guard lock(process->alloc_mutex_);
    auto &source = process->allocations_.at(allocation.handle);
    source.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->publish_gpu_grants_locked();
  }
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*requester_handle);
  ASSERT_TRUE(requester_access);
  const std::array<std::byte, 1> updated{std::byte{0x5c}};
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome =
      requester_access->write(allocation.va_addr + kOffset, updated, progress, token);
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = requester_access->write(allocation.va_addr + kOffset, updated, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, updated.size());
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 1u);
  owner_value = 0;
  imported_value = 0;
  EXPECT_EQ(owner_l2->read(allocation.va_addr + kOffset, &owner_value, 1, Mtype::UC, process_id_),
            VmAccessOutcome::Complete);
  EXPECT_EQ(owner_l2->read(imported.va_addr + kOffset, &imported_value, 1, Mtype::UC, importer_id),
            VmAccessOutcome::Complete);
  EXPECT_EQ(owner_value, 0x5c);
  EXPECT_EQ(imported_value, 0x5c);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, IpcExportRetriesWhenOwnerCacheCannotWriteBack) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  {
    rocjitsu::amdgpu::L2Cache missing_backing("peer_export_missing_backing",
                                              machine_->soc(1)->cache_coherence());
    EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -EIO);
    std::lock_guard lock(process->alloc_mutex_);
    const auto &source = process->allocations_.at(allocation.handle);
    EXPECT_FALSE(source.backing_promotion_attempted);
    EXPECT_FALSE(source.backing_owner);
  }

  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_TRUE(process->allocations_.at(allocation.handle).backing_owner);
  }
}

namespace {

constexpr uint32_t kSdmaAtomic = 10;

void expect_sdma_packet(SimulatedKfd &driver, uint32_t gpu_id, const amdgpu::GpuVmAccess &access,
                        std::span<const uint32_t> packet, amdgpu::PacketProcessStatus expected,
                        amdgpu::VmAccessKind kind) {
  using namespace amdgpu;
  unsigned ingress_count = 0;
  unsigned signals = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.signal_completed = [&] { ++signals; };
  // The queue installs an interrupt callback even for ordinary peer counters.
  callbacks.deliver_interrupt = [](uint32_t) {
    ADD_FAILURE() << "unexpected HSA mailbox interrupt";
    return VmAccessOutcome::Faulted;
  };
  callbacks.admit_memory_ingress = [&](const GpuVmAccess &snapshot,
                                       std::span<const MemoryIngressSpan> spans) {
    ++ingress_count;
    EXPECT_EQ(spans.size(), 1u);
    for (const auto &span : spans) {
      EXPECT_EQ(span.access, kind);
    }
    return driver.admit_gpu_alias_ingress(snapshot.info().vmid, gpu_id, snapshot, spans);
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const auto result = processor.process(
      {.available_dwords = packet, .access = access, .continuation = continuation});
  EXPECT_EQ(result.packet.status, expected);
  const bool complete = expected == PacketProcessStatus::Complete;
  EXPECT_EQ(result.packet.retirement, complete ? PacketRetirement::Retire : PacketRetirement::Hold);
  const bool add = (packet[0] & 0xffu) == kSdmaAtomic;
  EXPECT_EQ(result.operation_committed, complete && add);
  EXPECT_EQ(ingress_count, complete ? 1u : 0u);
  EXPECT_EQ(signals, complete && add && (packet[0] >> 25) == 47u ? 1u : 0u);
  EXPECT_FALSE(continuation.pending());
}

std::array<uint32_t, 8> sdma_add32(uint64_t address) {
  return {kSdmaAtomic | (15u << 25), static_cast<uint32_t>(address),
          static_cast<uint32_t>(address >> 32), 1};
}

std::array<uint32_t, 6> sdma_wait_eq(uint64_t address, uint32_t expected) {
  return {8u | (3u << 28) | (1u << 31),
          static_cast<uint32_t>(address),
          static_cast<uint32_t>(address >> 32),
          expected,
          UINT32_MAX,
          0};
}

class KfdFabricAtomicTest : public KfdPeerBindingTest {
protected:
  void map_ipc(bool writable = true, uint32_t alias_offset = 0);

  config::SystemLinkClass peer_link_class() const override {
    return config::SystemLinkClass::InfinityFabric;
  }

  uint32_t importer_ = 0;
  uint64_t imported_handle_ = 0;
  uint64_t owner_va_ = 0;
  uint64_t peer_va_ = 0;
  std::optional<amdgpu::GpuVmAccess> owner_;
  std::optional<amdgpu::GpuVmAccess> peer_;
};

void KfdFabricAtomicTest::map_ipc(bool writable, uint32_t alias_offset) {
  using namespace amdgpu;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kOwner;
  allocation.flags =
      KFD_IOC_ALLOC_MEM_FLAGS_VRAM | (writable ? KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE : 0);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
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

  importer_ = driver_->open_process(4243);
  ASSERT_NE(importer_, 0u);
  additional_process_ids_.push_back(importer_);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::ranges::copy(exported.share_handle, imported.share_handle);
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 8192 + alias_offset;
  ASSERT_EQ(driver_->ioctl(importer_, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  auto &vm = machine_->soc(0)->gpu_vm();
  const auto handle = vm.find_vmid(importer_);
  ASSERT_TRUE(handle);
  peer_ = vm.snapshot_pinned(*handle);
  ASSERT_TRUE(peer_);
  owner_va_ = allocation.va_addr;
  peer_va_ = allocation.va_addr + 8192 + (alias_offset ? 8 : 0);
  imported_handle_ = imported.handle;
  EXPECT_EQ(peer_->classify_data_route(peer_va_, 8, VmAccessKind::Atomic), VmDataRoute::Faulted);
  gpu_id = kRequester;
  map.handle = imported.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  ASSERT_EQ(map.n_success, 1u);
  EXPECT_EQ(peer_->classify_data_route(peer_va_, 8, VmAccessKind::Read), VmDataRoute::Deferred);
  EXPECT_EQ(peer_->classify_data_route(peer_va_, 8, VmAccessKind::Write), VmDataRoute::Deferred);
  EXPECT_EQ(peer_->resolve_host_pointer(peer_va_, 8), nullptr);
  auto &owner_vm = machine_->soc(1)->gpu_vm();
  const auto owner_handle = owner_vm.find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  owner_ = owner_vm.snapshot_pinned(*owner_handle);
  ASSERT_TRUE(owner_);
}

TEST_F(KfdFabricAtomicTest, MappedIpcAtomicsUpdateOwnerWithoutGrantingRawPeerAccess) {
  using namespace amdgpu;
  ASSERT_NO_FATAL_FAILURE(map_ipc());
  ASSERT_EQ(peer_->atomic_store(peer_va_, 8, 0x1234567800000001ull), VmAccessOutcome::Complete);
  expect_sdma_packet(*driver_, kRequester, *peer_, sdma_add32(peer_va_),
                     PacketProcessStatus::Complete, VmAccessKind::Atomic);
  ASSERT_TRUE(peer_->compare_exchange(peer_va_, 4, 2, 42).exchanged);
  EXPECT_EQ(owner_->atomic_load(owner_va_, 8).value, 0x123456780000002aull);

  uint32_t gpu_id = kRequester;
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = imported_handle_;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(importer_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_NE(peer_->atomic_store(peer_va_, 4, 0), VmAccessOutcome::Complete);
  EXPECT_EQ(owner_->atomic_load(owner_va_, 4).value, 42u);
}

TEST_F(KfdFabricAtomicTest, Gfx1250FusedCopyIncrementsAnImportedPeerCounter) {
  using namespace amdgpu;
  ASSERT_NO_FATAL_FAILURE(map_ipc());
  ASSERT_EQ(owner_->atomic_store(owner_va_, 8, 4), VmAccessOutcome::Complete);
  ASSERT_EQ(owner_->atomic_store(owner_va_ + 8, 4, 17), VmAccessOutcome::Complete);
  const uint64_t source = peer_va_ + 8;
  const uint64_t destination = peer_va_ + 16;
  const std::array<uint32_t, 12> copy = {0x80000001,
                                         3,
                                         0,
                                         static_cast<uint32_t>(source),
                                         static_cast<uint32_t>(source >> 32),
                                         static_cast<uint32_t>(destination),
                                         static_cast<uint32_t>(destination >> 32),
                                         0x6f,
                                         static_cast<uint32_t>(peer_va_),
                                         static_cast<uint32_t>(peer_va_ >> 32),
                                         1,
                                         0};
  SdmaPacketCallbacks callbacks;
  callbacks.admit_memory_ingress = [&](const GpuVmAccess &snapshot,
                                       std::span<const MemoryIngressSpan> spans) {
    return driver_->admit_gpu_alias_ingress(importer_, kRequester, snapshot, spans);
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  SdmaPacketContinuation continuation;
  auto result =
      processor.process({.available_dwords = copy, .access = *peer_, .continuation = continuation});
  for (unsigned attempt = 0; attempt < 16 && result.packet.status == PacketProcessStatus::Blocked;
       ++attempt) {
    (void)engine_.step();
    result =
        processor.process({.available_dwords = {}, .access = *peer_, .continuation = continuation});
  }
  ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(owner_->atomic_load(owner_va_ + 16, 4).value, 17u);
  EXPECT_EQ(owner_->atomic_load(owner_va_, 8).value, 5u);
}

TEST_F(KfdFabricAtomicTest, RejectsReadOnlyPeerAtomic) {
  using namespace amdgpu;
  ASSERT_NO_FATAL_FAILURE(map_ipc(/*writable=*/false));
  ASSERT_EQ(peer_->classify_data_route(peer_va_, 8, VmAccessKind::Atomic), VmDataRoute::Faulted);
  EXPECT_EQ(peer_->atomic_store(peer_va_, 8, 42), VmAccessOutcome::Faulted);
  expect_sdma_packet(*driver_, kRequester, *peer_, sdma_wait_eq(peer_va_, 0),
                     PacketProcessStatus::Faulted, VmAccessKind::Atomic);
  expect_sdma_packet(*driver_, kOwner, *owner_, sdma_wait_eq(owner_va_, 0),
                     PacketProcessStatus::Complete, VmAccessKind::Read);
}

TEST_F(KfdFabricAtomicTest, RejectsMisalignedBackingForAlignedPeerAtomic) {
  using namespace amdgpu;
  // The operand is aligned at the GPU VA but misaligned in the shared backing.
  ASSERT_NO_FATAL_FAILURE(map_ipc(/*writable=*/true, /*alias_offset=*/1));
  ASSERT_EQ(peer_->classify_data_route(peer_va_, 8, VmAccessKind::Atomic), VmDataRoute::Faulted);
  EXPECT_EQ(peer_->atomic_store(peer_va_, 8, 42), VmAccessOutcome::Faulted);
}

TEST_F(KfdFabricAtomicTest, MisalignedSdmaAddReportsLocalAndPeerOperandAddresses) {
  using namespace amdgpu;
  ASSERT_NO_FATAL_FAILURE(map_ipc());
  EXPECT_EQ(peer_->classify_data_route(peer_va_ + 2, 4, VmAccessKind::Atomic,
                                       /*report_fault=*/false),
            VmDataRoute::Faulted);
  for (bool peer : {false, true}) {
    SCOPED_TRACE(peer);
    const auto pid = peer ? importer_ : process_id_;
    const auto address = (peer ? peer_va_ : owner_va_) + 2;
    kfd_ioctl_create_event_args event{};
    event.event_type = KFD_IOC_EVENT_MEMORY;
    ASSERT_EQ(driver_->ioctl(pid, AMDKFD_IOC_CREATE_EVENT, &event), 0);
    expect_sdma_packet(*driver_, peer ? kRequester : kOwner, peer ? *peer_ : *owner_,
                       sdma_add32(address), PacketProcessStatus::Malformed, VmAccessKind::Atomic);
    kfd_event_data fault{};
    fault.event_id = event.event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&fault);
    wait.num_events = 1;
    wait.wait_for_all = 1;
    ASSERT_EQ(driver_->ioctl(pid, AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
    EXPECT_EQ(fault.memory_exception_data.va, address);
  }
}

TEST_F(KfdFabricAtomicTest, PeerSignalSubtractSkipsMailboxAndPollUsesAtomicIngress) {
  using namespace amdgpu;
  ASSERT_NO_FATAL_FAILURE(map_ipc());
  ASSERT_EQ(owner_->atomic_store(owner_va_, 8, 2), VmAccessOutcome::Complete);
  expect_sdma_packet(*driver_, kRequester, *peer_, sdma_wait_eq(peer_va_, 2),
                     PacketProcessStatus::Complete, VmAccessKind::Atomic);
  const std::array<uint32_t, 8> subtract{kSdmaAtomic | (47u << 25), static_cast<uint32_t>(peer_va_),
                                         static_cast<uint32_t>(peer_va_ >> 32), UINT32_MAX,
                                         UINT32_MAX};
  expect_sdma_packet(*driver_, kRequester, *peer_, subtract, PacketProcessStatus::Complete,
                     VmAccessKind::Atomic);
  EXPECT_EQ(owner_->atomic_load(owner_va_, 8).value, 1u);
}

TEST_F(KfdFabricAtomicTest, GlobalAtomicAddWaveUpdatesImportedOwnerWord) {
  using namespace amdgpu;
  ASSERT_NO_FATAL_FAILURE(map_ipc());
  ASSERT_EQ(owner_->atomic_store(owner_va_, 8, 0x1234567800000001ull), VmAccessOutcome::Complete);
  const auto importer = driver_->find_process(importer_);
  ASSERT_NE(importer, nullptr);
  controlled_code_page_ = std::make_unique<KfdPeerCuCodePage>();
  auto &code = controlled_code_page_->words;
  code[0] = 0xdd098000u;
  code[1] = 0x007f0102u; // global_atomic_add v0, v[2:3], v1, off sc0
  code[2] = 0xbf810000u; // s_endpgm
  constexpr uint64_t kCodeVa = 0x600000000ULL;
  importer->map_pages(kCodeVa, code.data(), sizeof(code), Mtype::RW,
                      KfdProcess::HostExtentOwner::Driver);
  ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(0, kCodeVa, 16, 4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(importer_);
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(importer_);
  ASSERT_TRUE(handle);
  wave->set_address_space(*handle);
  wave->set_exec(3);
  const auto base = wave->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < 2; ++lane) {
    cu->write_vgpr(base + 1, lane, lane + 1);
    cu->write_vgpr(base + 2, lane, static_cast<uint32_t>(peer_va_));
    cu->write_vgpr(base + 3, lane, static_cast<uint32_t>(peer_va_ >> 32));
  }
  cu->step();
  EXPECT_EQ(owner_->atomic_load(owner_va_, 8).value, 0x1234567800000004ull);
}

} // namespace

TEST_F(KfdPeerBindingTest, PublicPeerMapAdmitsImportedAliasAndUnmapRejectsQueuedWrite) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kReadOffset = 16;
  constexpr size_t kStoreOffset = 20;
  constexpr size_t kPendingOffset = 24;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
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
  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_NE(imported.va_addr, allocation.va_addr);
  auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(requester_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*requester_handle);
  ASSERT_TRUE(requester_access);

  std::array<std::byte, 4> denied{};
  std::size_t denied_progress = 0;
  rocjitsu::amdgpu::VmTransferToken denied_token;
  EXPECT_EQ(requester_access->classify_data_route(imported.va_addr + kReadOffset, denied.size(),
                                                  rocjitsu::amdgpu::VmAccessKind::Read),
            VmDataRoute::Faulted);
  EXPECT_EQ(
      requester_access->read(imported.va_addr + kReadOffset, denied, denied_progress, denied_token),
      VmAccessOutcome::Faulted);
  EXPECT_EQ(denied_progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 0u);

  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args requester_map{};
  requester_map.handle = imported.handle;
  requester_map.n_devices = 1;
  requester_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &requester_map), 0);
  EXPECT_EQ(requester_map.n_success, 1u);
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr + kReadOffset, 4).backing;
  ASSERT_TRUE(imported_backing);
  auto exporter = driver_->find_process(process_id_);
  ASSERT_NE(exporter, nullptr);
  const auto exported_backing =
      exporter->gpu_peer_backing_grant(kOwner, allocation.va_addr + kReadOffset, 4).backing;
  ASSERT_TRUE(exported_backing);
  EXPECT_TRUE(imported_backing.same_backing(exported_backing));
  EXPECT_EQ(requester_access->classify_data_route(imported.va_addr + kReadOffset, 4,
                                                  rocjitsu::amdgpu::VmAccessKind::Atomic),
            VmDataRoute::Faulted);
  expect_sdma_packet(
      *driver_, kRequester, *requester_access, sdma_add32(imported.va_addr + kReadOffset),
      rocjitsu::amdgpu::PacketProcessStatus::Faulted, rocjitsu::amdgpu::VmAccessKind::Atomic);
  EXPECT_EQ(requester_access->classify_data_route(imported.va_addr + kReadOffset, 4,
                                                  rocjitsu::amdgpu::VmAccessKind::Read),
            VmDataRoute::Deferred);

  const uint64_t code_va = imported.va_addr - kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code[0] = 0xC0020000u; // s_load_dword s0, s[0:1], 0x0
  code[1] = 0;
  code[2] = 0xBF800000u; // s_nop 0
  code[3] = 0xC0420080u; // s_store_dword s2, s[0:1], 0x0
  code[4] = 0;
  code[5] = 0xBF800000u;
  {
    std::lock_guard lock(importer->alloc_mutex_);
    rocjitsu::KfdProcess::GpuAllocation instruction{};
    instruction.gpu_va = code_va;
    instruction.size = kBytes;
    instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
    instruction.handle = importer->next_handle_++;
    instruction.admission_generations[kRequester] =
        importer->next_gpu_admission_generation_locked();
    importer->allocations_[instruction.handle] = instruction;
    importer->publish_gpu_grants_locked();
  }
  importer->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
                      rocjitsu::KfdProcess::HostExtentOwner::Driver);
  constexpr uint32_t kPeerWord = 0x12345678u;
  std::memcpy(imported_backing.data(), &kPeerWord, sizeof(kPeerWord));
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(importer_id);
  wave->set_address_space(*requester_handle);
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(imported.va_addr + kReadOffset));
  cu->write_sgpr(wave->sgpr_alloc().base + 1,
                 static_cast<uint32_t>((imported.va_addr + kReadOffset) >> 32));
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  ASSERT_TRUE(engine_.step());
  for (int attempt = 0; attempt < 8 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
       ++attempt) {
    cu->step();
  }
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), kPeerWord);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 1u);

  constexpr uint32_t kStoredWord = 0xfedcba98u;
  wave->pc = code_va + 12;
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(imported.va_addr + kStoreOffset));
  cu->write_sgpr(wave->sgpr_alloc().base + 1,
                 static_cast<uint32_t>((imported.va_addr + kStoreOffset) >> 32));
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kStoredWord);
  cu->step();
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  ASSERT_TRUE(engine_.step());
  for (int attempt = 0; attempt < 8 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
       ++attempt) {
    cu->step();
  }
  uint32_t observed_store = 0;
  const auto stored_backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr + kStoreOffset, 4).backing;
  ASSERT_TRUE(stored_backing);
  std::memcpy(&observed_store, stored_backing.data(), sizeof(observed_store));
  EXPECT_EQ(observed_store, kStoredWord);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);

  // Stop accepting endpoint work while the public peer grant remains live.
  // Restore the endpoint before the remaining transfer and fixture teardown.
  auto *endpoint = machine_->peer_memory_fabric();
  endpoint->shutdown();
  std::array<std::byte, 4> disconnected{};
  std::size_t disconnected_progress = 0;
  rocjitsu::amdgpu::VmTransferToken disconnected_token;
  const VmAccessOutcome disconnected_outcome = requester_access->read(
      imported.va_addr + kReadOffset, disconnected, disconnected_progress, disconnected_token);
  const auto disconnected_submissions = endpoint->diagnostics().submissions;
  ASSERT_TRUE(endpoint->initialize().succeeded());
  EXPECT_EQ(disconnected_outcome, VmAccessOutcome::Faulted);
  EXPECT_EQ(disconnected_progress, 0u);
  EXPECT_EQ(disconnected_submissions, 2u);

  const std::array<std::byte, 4> pending_payload{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                                 std::byte{0x44}};
  const auto pending_backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr + kPendingOffset, 4).backing;
  ASSERT_TRUE(pending_backing);
  std::array<std::byte, 4> before_pending{};
  std::ranges::copy(pending_backing.bytes(), before_pending.begin());
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  EXPECT_EQ(
      requester_access->write(imported.va_addr + kPendingOffset, pending_payload, progress, token),
      VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 3u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = imported.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(requester_access->classify_data_route(imported.va_addr + kPendingOffset, 4,
                                                  rocjitsu::amdgpu::VmAccessKind::Read),
            VmDataRoute::Faulted);
  denied_progress = 0;
  EXPECT_EQ(requester_access->read(imported.va_addr + kPendingOffset, denied, denied_progress,
                                   denied_token),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(denied_progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 3u);

  VmAccessOutcome pending_outcome = VmAccessOutcome::Unavailable;
  for (int attempt = 0; attempt < 8 && pending_outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    pending_outcome = requester_access->write(imported.va_addr + kPendingOffset, pending_payload,
                                              progress, token);
  }
  EXPECT_EQ(pending_outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(progress, 0u);
  EXPECT_TRUE(std::ranges::equal(pending_backing.bytes(), before_pending));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 3u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);
  importer->unmap_pages(code_va, kBytes);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, LivePeerEffectSelectsDistinctVaAliasesWithoutFlushingDirtySibling) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint64_t kEffectOffset = 24;
  constexpr uint64_t kSiblingLineOffset = 256;
  constexpr uint32_t kDirtyByteOffset = 7;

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

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_NE(imported.va_addr, allocation.va_addr);
  uint32_t requester_id = kRequester;
  map.handle = imported.handle;
  map.n_success = 0;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  map.handle = unrelated.handle;
  map.n_success = 0;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto owner_process = driver_->find_process(process_id_);
  const auto importer_process = driver_->find_process(importer_id);
  ASSERT_NE(owner_process, nullptr);
  ASSERT_NE(importer_process, nullptr);
  const auto owner_aliases = owner_process->gpu_canonical_alias_snapshot();
  const auto owner_alias = std::ranges::find_if(*owner_aliases, [&](const auto &candidate) {
    return candidate.gpu_id == kOwner && candidate.gpu_va == allocation.va_addr;
  });
  ASSERT_NE(owner_alias, owner_aliases->end());
  const auto owner_handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(owner_handle);
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot(*owner_handle);
  ASSERT_TRUE(owner_access);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const auto sibling_backing = owner_process->gpu_peer_backing_grant(
      kOwner, allocation.va_addr + kSiblingLineOffset + kDirtyByteOffset, 1);
  ASSERT_TRUE(sibling_backing.backing);
  sibling_backing.backing.bytes()[0] = std::byte{0x11};
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyByteOffset, 0x7a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocation.va_addr + kSiblingLineOffset, process_id_,
      owner_access->cache_identity(), owner_alias->admission_generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, allocation.va_addr + kSiblingLineOffset, process_id_, kDirtyByteOffset));
  const auto local_aliases = owner_process->gpu_local_alias_snapshot();
  const auto local_alias = std::ranges::find_if(*local_aliases, [&](const auto &candidate) {
    return candidate.gpu_id == kOwner && candidate.gpu_va == unrelated.va_addr;
  });
  ASSERT_NE(local_alias, local_aliases->end());
  const auto unrelated_backing =
      owner_process->gpu_local_backing_grant(kOwner, unrelated.va_addr + kDirtyByteOffset, 1);
  ASSERT_TRUE(unrelated_backing.backing);
  unrelated_backing.backing.bytes()[0] = std::byte{0x13};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, unrelated.va_addr, process_id_, owner_access->cache_identity(),
      local_alias->admission_generation, dirty_bytes);
  ASSERT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kDirtyByteOffset));

  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(requester_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*requester_handle);
  ASSERT_TRUE(requester_access);
  const std::array payload{std::byte{0x5c}};
  ASSERT_EQ(requester_access->classify_data_route(imported.va_addr + kEffectOffset, payload.size(),
                                                  rocjitsu::amdgpu::VmAccessKind::Write),
            rocjitsu::amdgpu::VmDataRoute::Deferred);
  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome =
      requester_access->write(imported.va_addr + kEffectOffset, payload, progress, token);
  EXPECT_EQ(outcome, VmAccessOutcome::Unavailable);
  EXPECT_TRUE(token.pending());
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = requester_access->write(imported.va_addr + kEffectOffset, payload, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete)
      << "submissions=" << machine_->peer_memory_fabric()->diagnostics().submissions
      << " effects=" << machine_->peer_memory_fabric()->diagnostics().effects;
  EXPECT_EQ(progress, payload.size());
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 1u);
  const auto written = owner_process->gpu_peer_backing_grant(
      kOwner, allocation.va_addr + kEffectOffset, payload.size());
  ASSERT_TRUE(written.backing);
  EXPECT_EQ(written.backing.bytes()[0], payload[0]);
  EXPECT_EQ(sibling_backing.backing.bytes()[0], std::byte{0x11});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, allocation.va_addr + kSiblingLineOffset, process_id_, kDirtyByteOffset));
  EXPECT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0x13});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, unrelated.va_addr,
                                                           process_id_, kDirtyByteOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, ImportedPeerFreeAndVaReuseRejectQueuedWriteWithoutEffect) {
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 40;
  const std::array<std::byte, 4> pending_payload{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                                 std::byte{0x44}};
  const std::array<std::byte, 4> replacement_value{std::byte{0xa1}, std::byte{0xb2},
                                                   std::byte{0xc3}, std::byte{0xd4}};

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

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  const uint64_t import_va = imported.va_addr;
  uint32_t requester_id = kRequester;
  map.handle = imported.handle;
  map.n_success = 0;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto old_backing =
      importer->gpu_peer_backing_grant(kRequester, import_va + kOffset, pending_payload.size())
          .backing;
  ASSERT_TRUE(old_backing);
  std::array<std::byte, 4> old_before{};
  std::ranges::copy(old_backing.bytes(), old_before.begin());
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(requester_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*requester_handle);
  ASSERT_TRUE(requester_access);
  ASSERT_EQ(requester_access->classify_data_route(import_va + kOffset, pending_payload.size(),
                                                  VmAccessKind::Write),
            VmDataRoute::Deferred);
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  ASSERT_EQ(requester_access->write(import_va + kOffset, pending_payload, progress, token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());
  EXPECT_EQ(progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 1u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = imported.handle;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(
      importer->gpu_access_grant(kRequester, import_va + kOffset, pending_payload.size()).allowed);

  kfd_ioctl_alloc_memory_of_gpu_args reused{};
  reused.va_addr = import_va;
  reused.size = kBytes;
  reused.gpu_id = kRequester;
  reused.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &reused), 0);
  ASSERT_EQ(reused.va_addr, import_va);
  void *replacement_host = nullptr;
  {
    std::lock_guard lock(importer->alloc_mutex_);
    replacement_host = importer->allocations_.at(reused.handle).host_ptr;
  }
  ASSERT_NE(replacement_host, nullptr);
  auto *replacement_bytes = static_cast<std::byte *>(replacement_host) + kOffset;
  std::ranges::copy(replacement_value, replacement_bytes);
  map.handle = reused.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(requester_access->classify_data_route(import_va + kOffset, replacement_value.size(),
                                                  VmAccessKind::Read),
            VmDataRoute::Local);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);

  VmAccessOutcome outcome = VmAccessOutcome::Unavailable;
  for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = requester_access->write(import_va + kOffset, pending_payload, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Revoked);
  EXPECT_EQ(progress, 0u);
  EXPECT_TRUE(std::ranges::equal(old_backing.bytes(), old_before));
  EXPECT_TRUE(std::ranges::equal(std::span(replacement_bytes, replacement_value.size()),
                                 replacement_value));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 1u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 0u);

  std::array<std::byte, 4> observed{};
  EXPECT_EQ(requester_access->read(import_va + kOffset, observed), VmAccessOutcome::Complete);
  EXPECT_EQ(observed, replacement_value);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, PublicPeerMapAndUnmapKeepOrderedPrefixAcrossBackingRetry) {
  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);

  std::array<uint32_t, 2> ids{kOwner, kRequester};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = ids.size();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 1u);
  EXPECT_TRUE(process->gpu_access_grant(kOwner, allocation.va_addr, 4).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kRequester, allocation.va_addr, 4).allowed);
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 1u);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 2u);
  EXPECT_TRUE(process->gpu_peer_backing_grant(kRequester, allocation.va_addr, 4).backing);
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 2u);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = ids.size();
  ids[1] = kOwner + 2;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_FALSE(process->gpu_access_grant(kOwner, allocation.va_addr, 4).allowed);
  EXPECT_TRUE(process->gpu_access_grant(kRequester, allocation.va_addr, 4).allowed);
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 1u);
  ids[1] = kRequester;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 2u);
  EXPECT_FALSE(process->gpu_access_grant(kRequester, allocation.va_addr, 4).allowed);
}

TEST_F(KfdPeerBindingTest, ProductionSdmaCopiesBetweenLocalAndPeerBacking) {
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kBytes = 4096;
  constexpr size_t kPayloadBytes = 4;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> ring{};
  alignas(4096) std::array<uint64_t, kBytes / sizeof(uint64_t)> pointers{};
  alignas(4096) std::array<std::byte, kBytes> local{};
  const std::array<std::byte, kPayloadBytes> payload{std::byte{0x11}, std::byte{0x22},
                                                     std::byte{0x33}, std::byte{0x44}};
  std::ranges::copy(payload, local.begin());
  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);

  const auto map_system_page = [&](void *page) {
    const uint64_t address = reinterpret_cast<uint64_t>(page);
    {
      std::lock_guard lock(process->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation allocation{};
      allocation.gpu_va = address;
      allocation.size = kBytes;
      allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      allocation.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      allocation.handle = process->next_handle_++;
      allocation.admission_generations[kRequester] =
          process->next_gpu_admission_generation_locked();
      process->allocations_[allocation.handle] = allocation;
      process->publish_gpu_grants_locked();
    }
    process->map_pages(address, page, kBytes, Mtype::UC,
                       rocjitsu::KfdProcess::HostExtentOwner::Driver);
  };
  map_system_page(ring.data());
  map_system_page(pointers.data());
  map_system_page(local.data());

  kfd_ioctl_alloc_memory_of_gpu_args peer{};
  peer.size = kBytes;
  peer.gpu_id = kOwner;
  peer.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &peer), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = peer.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = peer.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  {
    std::lock_guard lock(process->alloc_mutex_);
    auto &allocation = process->allocations_.at(peer.handle);
    allocation.admission_generations[kRequester] = process->next_gpu_admission_generation_locked();
    process->publish_gpu_grants_locked();
  }
  const auto backing = process->gpu_peer_backing_grant(kRequester, peer.va_addr, kPayloadBytes);
  ASSERT_TRUE(backing.backing);

  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kRequester));
  void *doorbell_page = driver_->mmap(process_id_, nullptr, kBytes, PROT_READ | PROT_WRITE,
                                      MAP_SHARED, doorbell_offset);
  ASSERT_NE(doorbell_page, MAP_FAILED);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kRequester;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = kBytes;
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<std::byte *>(doorbell_page) +
                                                queue.doorbell_offset % kBytes);

  const auto submit_copy = [&](uint64_t source, uint64_t destination, size_t word_offset) {
    uint32_t *packet = ring.data() + word_offset;
    packet[0] = 1; // SDMA_OP_COPY, linear form.
    packet[1] = kPayloadBytes - 1;
    packet[2] = 0;
    packet[3] = static_cast<uint32_t>(source);
    packet[4] = static_cast<uint32_t>(source >> 32);
    packet[5] = static_cast<uint32_t>(destination);
    packet[6] = static_cast<uint32_t>(destination >> 32);
    const uint64_t producer = (word_offset + 7) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    auto &scheduler = machine_->soc(0)->sdma_queue_scheduler();
    if (!scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                    std::chrono::seconds(1))) {
      return false;
    }
    if (!scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                              [&] { EXPECT_TRUE(engine_.step()); })) {
      return false;
    }
    return std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire) == producer;
  };

  ASSERT_TRUE(submit_copy(reinterpret_cast<uint64_t>(local.data()), peer.va_addr, 0));
  EXPECT_TRUE(std::ranges::equal(backing.backing.bytes(), payload));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 1u);
  ASSERT_TRUE(submit_copy(peer.va_addr, reinterpret_cast<uint64_t>(local.data() + 16), 7));
  EXPECT_TRUE(std::ranges::equal(std::span(local).subspan(16, kPayloadBytes), payload));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);

  // Peer MAP is intentionally closed in this phase. Revoke the directed
  // fixture grant after the queue has posted its endpoint request but before
  // fabric admission. The queued write must fault without changing backing.
  std::array<std::byte, kPayloadBytes> retained_before_revocation{};
  std::ranges::copy(backing.backing.bytes().subspan(32, kPayloadBytes),
                    retained_before_revocation.begin());
  std::ranges::copy(payload, local.begin() + 32);
  uint32_t *revoked_packet = ring.data() + 14;
  revoked_packet[0] = 1;
  revoked_packet[1] = kPayloadBytes - 1;
  revoked_packet[2] = 0;
  revoked_packet[3] = static_cast<uint32_t>(reinterpret_cast<uint64_t>(local.data() + 32));
  revoked_packet[4] = static_cast<uint32_t>(reinterpret_cast<uint64_t>(local.data() + 32) >> 32);
  revoked_packet[5] = static_cast<uint32_t>(peer.va_addr + 32);
  revoked_packet[6] = static_cast<uint32_t>((peer.va_addr + 32) >> 32);
  constexpr uint64_t kRevokedProducer = 21 * sizeof(uint32_t);
  std::atomic_ref<uint64_t>(pointers[1]).store(kRevokedProducer, std::memory_order_release);
  std::atomic_ref<uint64_t>(*doorbell).store(kRevokedProducer, std::memory_order_release);
  auto &scheduler = machine_->soc(0)->sdma_queue_scheduler();
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(process_id_, queue.queue_id,
                                                         std::chrono::seconds(1)));
  {
    std::lock_guard lock(process->alloc_mutex_);
    auto &allocation = process->allocations_.at(peer.handle);
    allocation.admission_generations.erase(kRequester);
    process->publish_gpu_grants_locked();
  }
  EXPECT_FALSE(scheduler.synchronize_queue_for_test(process_id_, queue.queue_id,
                                                    [&] { EXPECT_TRUE(engine_.step()); }));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire),
            kRevokedProducer);
  EXPECT_TRUE(std::ranges::equal(backing.backing.bytes().subspan(32, kPayloadBytes),
                                 retained_before_revocation));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);
  const auto requester_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(requester_handle);
  const auto requester_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*requester_handle);
  ASSERT_TRUE(requester_access);
  std::array<std::byte, kPayloadBytes> denied{};
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  EXPECT_EQ(requester_access->read(peer.va_addr + 32, denied, progress, token),
            rocjitsu::amdgpu::VmAccessOutcome::Faulted);
  EXPECT_EQ(progress, 0u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  process->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kBytes);
  process->unmap_pages(reinterpret_cast<uint64_t>(local.data()), kBytes);
}

TEST_F(KfdPeerBindingTest, ImportedPeerAliasCopiesBothDirectionsThroughKfdSdmaQueue) {
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kBytes = 4096;
  constexpr size_t kPayloadBytes = 4;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> ring{};
  alignas(4096) std::array<uint64_t, kBytes / sizeof(uint64_t)> pointers{};
  alignas(4096) std::array<std::byte, kBytes> local{};
  const std::array<std::byte, kPayloadBytes> payload{std::byte{0x11}, std::byte{0x22},
                                                     std::byte{0x33}, std::byte{0x44}};
  std::ranges::copy(payload, local.begin());

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = kOwner;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args owner_map{};
  owner_map.handle = allocation.handle;
  owner_map.n_devices = 1;
  owner_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &owner_map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kRequester;
  EXPECT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -EINVAL);
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 2 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_NE(imported.va_addr, allocation.va_addr);
  auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);

  const auto map_system_page = [&](void *page) {
    const uint64_t address = reinterpret_cast<uint64_t>(page);
    {
      std::lock_guard lock(importer->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation system{};
      system.gpu_va = address;
      system.size = kBytes;
      system.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      system.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      system.handle = importer->next_handle_++;
      system.admission_generations[kRequester] = importer->next_gpu_admission_generation_locked();
      importer->allocations_[system.handle] = system;
      importer->publish_gpu_grants_locked();
    }
    importer->map_pages(address, page, kBytes, Mtype::UC,
                        rocjitsu::KfdProcess::HostExtentOwner::Driver);
  };
  map_system_page(ring.data());
  map_system_page(pointers.data());
  map_system_page(local.data());

  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args peer_map{};
  peer_map.handle = imported.handle;
  peer_map.n_devices = 1;
  peer_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &peer_map), 0);
  EXPECT_EQ(peer_map.n_success, 1u);
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr, kPayloadBytes).backing;
  ASSERT_TRUE(imported_backing);
  auto exporter = driver_->find_process(process_id_);
  ASSERT_NE(exporter, nullptr);
  const auto owner_backing =
      exporter->gpu_peer_backing_grant(kOwner, allocation.va_addr, kPayloadBytes).backing;
  ASSERT_TRUE(owner_backing);
  EXPECT_TRUE(imported_backing.same_backing(owner_backing));

  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kRequester));
  void *doorbell_page = driver_->mmap(importer_id, nullptr, kBytes, PROT_READ | PROT_WRITE,
                                      MAP_SHARED, doorbell_offset);
  ASSERT_NE(doorbell_page, MAP_FAILED);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kRequester;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = kBytes;
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<std::byte *>(doorbell_page) +
                                                queue.doorbell_offset % kBytes);

  const auto submit_copy = [&](uint64_t source, uint64_t destination, size_t word_offset) {
    uint32_t *packet = ring.data() + word_offset;
    packet[0] = 1; // SDMA_OP_COPY, linear form.
    packet[1] = kPayloadBytes - 1;
    packet[2] = 0;
    packet[3] = static_cast<uint32_t>(source);
    packet[4] = static_cast<uint32_t>(source >> 32);
    packet[5] = static_cast<uint32_t>(destination);
    packet[6] = static_cast<uint32_t>(destination >> 32);
    const uint64_t producer = (word_offset + 7) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    auto &scheduler = machine_->soc(0)->sdma_queue_scheduler();
    if (!scheduler.wait_for_blocked_packet_for_test(importer_id, queue.queue_id,
                                                    std::chrono::seconds(1))) {
      return false;
    }
    if (!scheduler.synchronize_queue_for_test(importer_id, queue.queue_id,
                                              [&] { EXPECT_TRUE(engine_.step()); })) {
      return false;
    }
    return std::atomic_ref<uint64_t>(pointers[0]).load(std::memory_order_acquire) == producer;
  };

  ASSERT_TRUE(submit_copy(reinterpret_cast<uint64_t>(local.data()), imported.va_addr, 0));
  EXPECT_TRUE(std::ranges::equal(imported_backing.bytes(), payload));
  EXPECT_TRUE(std::ranges::equal(owner_backing.bytes(), payload));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 1u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 1u);
  ASSERT_TRUE(submit_copy(imported.va_addr, reinterpret_cast<uint64_t>(local.data() + 16), 7));
  EXPECT_TRUE(std::ranges::equal(std::span(local).subspan(16, kPayloadBytes), payload));
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().submissions, 2u);
  EXPECT_EQ(machine_->peer_memory_fabric()->diagnostics().effects, 2u);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  importer->unmap_pages(reinterpret_cast<uint64_t>(ring.data()), kBytes);
  importer->unmap_pages(reinterpret_cast<uint64_t>(pointers.data()), kBytes);
  importer->unmap_pages(reinterpret_cast<uint64_t>(local.data()), kBytes);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

TEST_F(KfdPeerBindingTest, CuScalarAndVectorPeerReadsReuseRequesterCache) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kScalarWord = 0x12345678u;
  constexpr uint32_t kVectorWord = 0x87654321u;
  constexpr size_t kScalarOffset = 16;
  constexpr size_t kVectorOffset = 256; // A different 128-byte cache line.
  constexpr size_t kDelayedOffset = 512;
  constexpr uint32_t kDelayedBefore = 0x31415926u;
  constexpr uint32_t kDelayedAfter = 0x27182818u;
  constexpr size_t kVmInvalidateOffset = 768;
  constexpr uint32_t kVmInvalidateWord = 0x13579bdfu;
  constexpr size_t kMixedPeerOffset = 1024;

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

  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.admission.allowed);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_NE(backing.admission.generation, 0u);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kScalarOffset, &kScalarWord, sizeof(kScalarWord));
  std::memcpy(backing.backing.data() + kVectorOffset, &kVectorWord, sizeof(kVectorWord));
  std::memcpy(backing.backing.data() + kDelayedOffset, &kDelayedBefore, sizeof(kDelayedBefore));
  std::memcpy(backing.backing.data() + kVmInvalidateOffset, &kVmInvalidateWord,
              sizeof(kVmInvalidateWord));

  // The instruction page is local to the requester. Only the data reads take
  // the KFD peer route; no cache tags are installed by the test.
  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u); // s_nop 0 after either load while its pipeline drains.
  code[0] = 0xC0020000u;  // s_load_dword s0, s[0:1], 0x0
  code[1] = 0;
  code[4] = 0xDC500000u; // flat_load_dword v2, v[0:1]
  code[5] = 0x027F0000u;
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

  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  EXPECT_EQ(access->query_mtype(allocation.va_addr), rocjitsu::amdgpu::Mtype::RW);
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

  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  auto issue_scalar = [&](size_t offset) {
    wave->pc = code_va;
    const uint64_t address = allocation.va_addr + offset;
    cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(address));
    cu->write_sgpr(wave->sgpr_alloc().base + 1, static_cast<uint32_t>(address >> 32));
    cu->step();
  };
  auto finish_scalar = [&](uint32_t expected) {
    for (int attempt = 0; attempt < 8 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
         ++attempt) {
      cu->step();
      if (wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY) {
        (void)engine_.step();
      }
    }
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), expected);
  };
  auto run_scalar = [&](size_t offset, uint32_t expected) {
    issue_scalar(offset);
    finish_scalar(expected);
  };
  auto run_vector = [&] {
    wave->pc = code_va + 16;
    const uint64_t address = allocation.va_addr + kVectorOffset;
    cu->write_vgpr(wave->vgpr_alloc().base, 0, static_cast<uint32_t>(address));
    cu->write_vgpr(wave->vgpr_alloc().base + 1, 0, static_cast<uint32_t>(address >> 32));
    cu->write_vgpr(wave->vgpr_alloc().base + 2, 0, 0);
    cu->step();
    for (int attempt = 0;
         attempt < 8 && cu->read_vgpr(wave->vgpr_alloc().base + 2, 0) != kVectorWord; ++attempt) {
      (void)engine_.step();
      cu->step();
    }
    EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 2, 0), kVectorWord);
  };

  run_scalar(kScalarOffset, kScalarWord);
  const uint64_t after_scalar = endpoint->diagnostics().effects;
  ASSERT_GT(after_scalar, 0u);
  run_scalar(kScalarOffset, kScalarWord);
  EXPECT_EQ(endpoint->diagnostics().effects, after_scalar)
      << "the second scalar read should hit the requester cache";

  run_vector();
  const uint64_t after_vector = endpoint->diagnostics().effects;
  ASSERT_GT(after_vector, after_scalar);
  run_vector();
  EXPECT_EQ(endpoint->diagnostics().effects, after_vector)
      << "the second vector read should hit the requester cache";

  // A selected peer effect must leave an unrelated owner's dirty line and
  // both cache-coherence epochs untouched.
  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  gpu_id = kOwner;
  map.handle = unrelated.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  gpu_id = kRequester;
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  constexpr uint32_t kUnrelatedOffset = 8;
  std::array<uint8_t, rocjitsu::amdgpu::L2Cache::LINE_SIZE> dirty_line{};
  dirty_line[kUnrelatedOffset] = 0x6d;
  ASSERT_EQ(owner_l2->writeback_line(unrelated.va_addr, dirty_line.data(), kUnrelatedOffset, 1,
                                     rocjitsu::amdgpu::Mtype::RW, process_id_),
            VmAccessOutcome::Complete);
  const auto unrelated_backing =
      process->gpu_local_backing_grant(kOwner, unrelated.va_addr + kUnrelatedOffset, 1);
  ASSERT_TRUE(unrelated_backing.backing);
  ASSERT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  ASSERT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  // The imported alias has another VA and process but the same canonical
  // backing. Let the first read effect finish without polling its CU reply,
  // then advance that backing through a selected peer write.
  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 4 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_NE(imported.va_addr, allocation.va_addr);
  map.handle = imported.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr, kBytes);
  ASSERT_TRUE(imported_backing.backing);
  ASSERT_TRUE(imported_backing.backing.same_backing(backing.backing));
  const auto imported_handle = machine_->soc(0)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(imported_handle);
  const auto imported_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*imported_handle);
  ASSERT_TRUE(imported_access);
  const auto write_alias = [&](size_t offset, uint32_t word) {
    std::array<std::byte, sizeof(word)> payload{};
    std::memcpy(payload.data(), &word, sizeof(word));
    size_t progress = 0;
    rocjitsu::amdgpu::VmTransferToken token;
    VmAccessOutcome outcome =
        imported_access->write(imported.va_addr + offset, payload, progress, token);
    for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
      EXPECT_TRUE(engine_.step());
      outcome = imported_access->write(imported.va_addr + offset, payload, progress, token);
    }
    EXPECT_EQ(outcome, VmAccessOutcome::Complete);
    EXPECT_EQ(progress, payload.size());
  };

  issue_scalar(kDelayedOffset);
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  const uint64_t before_delayed = endpoint->diagnostics().effects;
  ASSERT_TRUE(engine_.step());
  ASSERT_EQ(endpoint->diagnostics().effects, before_delayed + 1);
  write_alias(kDelayedOffset, kDelayedAfter);
  EXPECT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  EXPECT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  finish_scalar(kDelayedBefore); // The committed result is still architectural.
  const uint64_t before_refetch = endpoint->diagnostics().effects;
  run_scalar(kDelayedOffset, kDelayedAfter);
  EXPECT_GT(endpoint->diagnostics().effects, before_refetch)
      << "a stale reply must not install a requester cache line";

  // Maintenance on the imported alias of a different line must allow this
  // sampled reply to populate the requester caches.
  constexpr size_t kPendingOffset = 1536;
  issue_scalar(kPendingOffset);
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  const uint64_t before_pending = endpoint->diagnostics().effects;
  ASSERT_TRUE(engine_.step());
  ASSERT_EQ(endpoint->diagnostics().effects, before_pending + 1);
  write_alias(kDelayedOffset, kDelayedAfter);
  finish_scalar(0);
  const uint64_t after_unrelated_write = endpoint->diagnostics().effects;
  run_scalar(kPendingOffset, 0);
  EXPECT_EQ(endpoint->diagnostics().effects, after_unrelated_write);

  // A completed peer read keeps its architectural result if its VM access is
  // invalidated before CU polling, but its old cache namespace cannot receive
  // the optional fill.
  issue_scalar(kVmInvalidateOffset);
  ASSERT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  const uint64_t before_vm_invalidate = endpoint->diagnostics().effects;
  ASSERT_TRUE(engine_.step());
  ASSERT_EQ(endpoint->diagnostics().effects, before_vm_invalidate + 1);
  ASSERT_TRUE(machine_->soc(0)->gpu_vm().invalidate(*handle));
  const auto fresh_access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(fresh_access);
  ASSERT_NE(fresh_access->info().translation_epoch, access->info().translation_epoch);
  finish_scalar(kVmInvalidateWord);
  EXPECT_EQ(endpoint->diagnostics().effects, before_vm_invalidate + 1)
      << "CU polling must preserve the completed read without replaying it";
  const uint64_t before_vm_refetch = endpoint->diagnostics().effects;
  run_scalar(kVmInvalidateOffset, kVmInvalidateWord);
  EXPECT_GT(endpoint->diagnostics().effects, before_vm_refetch)
      << "a reply from the old VM namespace must not fill the requester cache";

  // Retire and restore only the requester's grant. Its old resident line
  // cannot satisfy the new admission generation after an alias write.
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  const uint32_t kRemappedWord = 0xabcdef12u;
  write_alias(kDelayedOffset, kRemappedWord);
  map.handle = allocation.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const uint64_t before_remapped_read = endpoint->diagnostics().effects;
  run_scalar(kDelayedOffset, kRemappedWord);
  EXPECT_GT(endpoint->diagnostics().effects, before_remapped_read)
      << "UNMAP and MAP must discard the old requester cache line";

  // A cacheable peer lane must not divert its local neighbor around V$/L2.
  wave->set_exec(0b11);
  wave->pc = code_va + 16;
  const uint64_t local_address = code_va + 128;
  const uint64_t peer_address = allocation.va_addr + kMixedPeerOffset;
  constexpr uint32_t kMixedPeerWord = 0x654321abu;
  std::memcpy(backing.backing.data() + kMixedPeerOffset, &kMixedPeerWord, sizeof(kMixedPeerWord));
  for (const auto &[lane, address] :
       {std::pair<uint32_t, uint64_t>{0, local_address}, {1, peer_address}}) {
    cu->write_vgpr(wave->vgpr_alloc().base, lane, static_cast<uint32_t>(address));
    cu->write_vgpr(wave->vgpr_alloc().base + 1, lane, static_cast<uint32_t>(address >> 32));
    cu->write_vgpr(wave->vgpr_alloc().base + 2, lane, 0xeeeeeeeeu);
  }
  const uint64_t before_mixed_submissions = endpoint->diagnostics().submissions;
  const uint64_t before_mixed_effects = endpoint->diagnostics().effects;
  cu->step();
  for (unsigned attempt = 0;
       attempt < 16 && (cu->read_vgpr(wave->vgpr_alloc().base + 2, 0) != code[32] ||
                        cu->read_vgpr(wave->vgpr_alloc().base + 2, 1) != kMixedPeerWord);
       ++attempt) {
    (void)engine_.step();
    cu->step();
  }
  EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 2, 0), code[32]);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 2, 1), kMixedPeerWord);
  EXPECT_GT(endpoint->diagnostics().submissions, before_mixed_submissions);
  EXPECT_GT(endpoint->diagnostics().effects, before_mixed_effects);

  process->unmap_pages(code_va, kBytes);
  EXPECT_EQ(driver_->close(importer_id), 0);
}

class KfdPeerPipelineInstruction final : public rocjitsu::Instruction {
public:
  explicit KfdPeerPipelineInstruction(std::unique_ptr<rocjitsu::DynamicInstState> state)
      : Instruction("peer_pipeline_test", nullptr) {
    flags_ |= rocjitsu::MEMORY_OP;
    set_data(std::move(state));
  }
};

TEST_F(KfdPeerBindingTest, MixedLocalAndUcPeerRequestsKeepRequesterCacheSemantics) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  namespace amdgpu = rocjitsu::amdgpu;
  constexpr size_t kBytes = 4096;
  constexpr size_t kVectorOffset = 128;
  constexpr size_t kScalarOffset = kBytes - sizeof(uint32_t);
  constexpr uint32_t kBackingLocal = 0x11111111u;
  constexpr uint32_t kDirtyVector = 0x22222222u;
  constexpr uint32_t kDirtyScalar = 0x44444444u;
  constexpr uint32_t kPeerVector = 0x77777777u;
  constexpr uint32_t kPeerScalar = 0x88888888u;

  kfd_ioctl_alloc_memory_of_gpu_args local{};
  local.size = kBytes;
  local.gpu_id = kRequester;
  local.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &local), 0);
  kfd_ioctl_alloc_memory_of_gpu_args peer{};
  peer.size = kBytes;
  peer.gpu_id = kOwner;
  peer.flags = local.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &peer), 0);
  ASSERT_EQ(peer.va_addr, local.va_addr + kBytes);
  uint32_t gpu_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = local.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  gpu_id = kOwner;
  map.handle = peer.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = peer.handle;
  exported.gpu_id = kOwner;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  gpu_id = kRequester;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto local_backing = process->gpu_local_backing_grant(kRequester, local.va_addr, kBytes);
  const auto peer_backing = process->gpu_peer_backing_grant(kRequester, peer.va_addr, kBytes);
  ASSERT_TRUE(local_backing.backing);
  ASSERT_TRUE(peer_backing.backing);
  ASSERT_FALSE(peer_backing.admission.cacheable);
  const auto put = [](std::byte *bytes, size_t offset, uint32_t word) {
    std::memcpy(bytes + offset, &word, sizeof(word));
  };
  put(local_backing.backing.data(), kVectorOffset, kBackingLocal);
  put(local_backing.backing.data(), kScalarOffset, kBackingLocal);
  put(peer_backing.backing.data(), kVectorOffset, kPeerVector);
  put(peer_backing.backing.data(), 0, kPeerScalar);

  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  EXPECT_EQ(
      access->classify_data_route(local.va_addr + kVectorOffset, 4, amdgpu::VmAccessKind::Read),
      amdgpu::VmDataRoute::Local);
  EXPECT_EQ(
      access->classify_data_route(peer.va_addr + kVectorOffset, 4, amdgpu::VmAccessKind::Read),
      amdgpu::VmDataRoute::Deferred);
  amdgpu::ComputeUnitCore *cu = nullptr;
  machine_->soc(0)->for_each_cp([&](amdgpu::CommandProcessor *cp) {
    if (!cu && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(0, 0, 16, 16);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  wave->set_address_space(*handle);
  wave->set_exec(3);
  auto *l2 = cu->l2();
  ASSERT_NE(l2, nullptr);
  std::array<uint8_t, amdgpu::L2Cache::LINE_SIZE> line{};
  put(reinterpret_cast<std::byte *>(line.data()), 0, kDirtyVector);
  ASSERT_EQ(l2->writeback_line(local.va_addr + kVectorOffset, line.data(), 0, 4, amdgpu::Mtype::RW,
                               process_id_),
            VmAccessOutcome::Complete);
  EXPECT_EQ(local_backing.backing.bytes()[kVectorOffset], std::byte{0x11});

  auto complete = [&](auto &pipeline) {
    for (unsigned attempt = 0; attempt < 32 && !pipeline.empty(); ++attempt) {
      (void)engine_.step();
      pipeline.tick();
    }
    EXPECT_TRUE(pipeline.empty());
    EXPECT_EQ(wave->state(), amdgpu::WfState::RUNNING);
  };
  amdgpu::GlobalMemPipeline vector(&cu->l1_vector(), l2);
  const auto vector_state = [&](bool load, uint32_t local_word, uint32_t peer_word) {
    auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
    state->elem_size = 4;
    state->num_elems = 1;
    state->wf_size = wave->wf_size();
    state->exec_mask = 3;
    state->lane_mask = 3;
    state->is_load = load;
    state->dst_reg_base = wave->vgpr_alloc().base + 2;
    state->per_lane_addr[0] = local.va_addr + kVectorOffset;
    state->per_lane_addr[1] = peer.va_addr + kVectorOffset;
    state->store_data.resize(state->wf_size * sizeof(uint32_t));
    put(reinterpret_cast<std::byte *>(state->store_data.data()), 0, local_word);
    put(reinterpret_cast<std::byte *>(state->store_data.data()), 4, peer_word);
    return state;
  };
  ASSERT_EQ(vector.issue_deferred(new KfdPeerPipelineInstruction(vector_state(true, 0, 0)), *wave),
            VmAccessOutcome::Complete);
  complete(vector);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 2, 0), kDirtyVector);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 2, 1), kPeerVector);

  constexpr uint32_t kVectorStoredLocal = 0x33333333u;
  constexpr uint32_t kVectorStoredPeer = 0x99999999u;
  ASSERT_EQ(vector.issue_deferred(new KfdPeerPipelineInstruction(
                                      vector_state(false, kVectorStoredLocal, kVectorStoredPeer)),
                                  *wave),
            VmAccessOutcome::Complete);
  complete(vector);
  uint32_t cached = 0;
  ASSERT_EQ(l2->read(local.va_addr + kVectorOffset, reinterpret_cast<uint8_t *>(&cached), 4,
                     amdgpu::Mtype::RW, process_id_),
            VmAccessOutcome::Complete);
  EXPECT_EQ(cached, kVectorStoredLocal);
  uint32_t peer_stored = 0;
  std::memcpy(&peer_stored, peer_backing.backing.data() + kVectorOffset, 4);
  EXPECT_EQ(peer_stored, kVectorStoredPeer);

  line.fill(0);
  put(reinterpret_cast<std::byte *>(line.data()), amdgpu::L2Cache::LINE_SIZE - 4, kDirtyScalar);
  ASSERT_EQ(l2->writeback_line(local.va_addr + kBytes - amdgpu::L2Cache::LINE_SIZE, line.data(),
                               amdgpu::L2Cache::LINE_SIZE - 4, 4, amdgpu::Mtype::RW, process_id_),
            VmAccessOutcome::Complete);
  amdgpu::ScalarMemPipeline scalar(&cu->l1_scalar());
  auto scalar_load = std::make_unique<amdgpu::ScalarMemState>();
  scalar_load->addr = local.va_addr + kScalarOffset;
  scalar_load->num_dwords = 2;
  scalar_load->dst_register = {amdgpu::ScalarRegisterStorage::SGPR, 4, 2};
  ASSERT_EQ(scalar.issue_deferred(new KfdPeerPipelineInstruction(std::move(scalar_load)), *wave),
            VmAccessOutcome::Complete);
  complete(scalar);
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base + 4), kDirtyScalar);
  EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base + 5), kPeerScalar);

  auto scalar_store = std::make_unique<amdgpu::ScalarMemState>();
  scalar_store->addr = local.va_addr + kScalarOffset;
  scalar_store->num_dwords = 2;
  scalar_store->is_load = false;
  scalar_store->store_data[0] = 0x55555555u;
  scalar_store->store_data[1] = 0xaaaaaaaau;
  ASSERT_EQ(scalar.issue_deferred(new KfdPeerPipelineInstruction(std::move(scalar_store)), *wave),
            VmAccessOutcome::Complete);
  complete(scalar);
  ASSERT_EQ(cu->l1_scalar().load(local.va_addr + kScalarOffset, 1, &cached, process_id_),
            VmAccessOutcome::Complete);
  EXPECT_EQ(cached, 0x55555555u);
  std::memcpy(&peer_stored, peer_backing.backing.data(), 4);
  EXPECT_EQ(peer_stored, 0xaaaaaaaau);
}

TEST_F(KfdPeerBindingTest, ControlledRequesterCuStoreRefreshesCachedPeerLine) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 16;
  constexpr size_t kVectorOffset = 256;
  constexpr uint32_t kBefore = 0x12345678u;
  constexpr uint32_t kAfter = 0x87654321u;
  constexpr uint32_t kVectorBefore = 0x55667788u;
  constexpr uint32_t kVectorAfter = 0xa5b6c7d8u;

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

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  additional_process_ids_.push_back(importer_id);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 4 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_NE(imported.va_addr, allocation.va_addr);
  map.handle = imported.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  auto owner = driver_->find_process(process_id_);
  auto importer = driver_->find_process(importer_id);
  ASSERT_NE(owner, nullptr);
  ASSERT_NE(importer, nullptr);
  const auto owner_backing = owner->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  const auto imported_backing =
      importer->gpu_peer_backing_grant(kRequester, imported.va_addr, kBytes);
  ASSERT_TRUE(owner_backing.admission.cacheable);
  ASSERT_FALSE(imported_backing.admission.cacheable);
  ASSERT_TRUE(owner_backing.backing);
  ASSERT_TRUE(imported_backing.backing.same_backing(owner_backing.backing));
  std::memcpy(owner_backing.backing.data() + kOffset, &kBefore, sizeof(kBefore));
  std::memcpy(owner_backing.backing.data() + kVectorOffset, &kVectorBefore, sizeof(kVectorBefore));

  const uint64_t owner_code_va = allocation.va_addr + 16 * kBytes;
  controlled_code_page_ = std::make_unique<KfdPeerCuCodePage>();
  auto &owner_code = controlled_code_page_->words;
  owner_code.fill(0xBF800000u);
  owner_code[0] = 0xC0020000u; // s_load_dword s0, s[0:1], 0x0
  owner_code[1] = 0;
  owner_code[4] = 0xC0420080u; // s_store_dword s2, s[0:1], 0x0
  owner_code[5] = 0;
  owner_code[8] = 0xDC500000u; // flat_load_dword v2, v[0:1]
  owner_code[9] = 0x027F0000u;
  owner_code[12] = 0xDC700000u; // flat_store_dword v[0:1], v2
  owner_code[13] = 0x007F0200u;
  {
    {
      std::lock_guard lock(owner->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation instruction{};
      instruction.gpu_va = owner_code_va;
      instruction.size = kBytes;
      instruction.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      instruction.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      instruction.handle = owner->next_handle_++;
      instruction.admission_generations[kRequester] = owner->next_gpu_admission_generation_locked();
      owner->allocations_[instruction.handle] = instruction;
      owner->publish_gpu_grants_locked();
    }
    ASSERT_EQ(owner->map_pages(owner_code_va, owner_code.data(), kBytes,
                               rocjitsu::amdgpu::Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  }

  const auto owner_handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  const auto importer_handle = machine_->soc(0)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(owner_handle);
  ASSERT_TRUE(importer_handle);
  const auto owner_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*owner_handle);
  const auto importer_access = machine_->soc(0)->gpu_vm().snapshot_pinned(*importer_handle);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(importer_access);
  EXPECT_EQ(owner_access->classify_data_route(allocation.va_addr + kOffset, sizeof(kAfter),
                                              rocjitsu::amdgpu::VmAccessKind::Write),
            VmDataRoute::Deferred);
  EXPECT_EQ(importer_access->classify_data_route(imported.va_addr + kOffset, sizeof(kAfter),
                                                 rocjitsu::amdgpu::VmAccessKind::Read),
            VmDataRoute::Deferred);

  std::array<rocjitsu::amdgpu::ComputeUnitCore *, 2> units{};
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    for (auto *candidate : cp->compute_units()) {
      if (!units[0]) {
        units[0] = candidate;
      } else if (!units[1] && candidate != units[0]) {
        units[1] = candidate;
      }
    }
  });
  ASSERT_NE(units[0], nullptr);
  ASSERT_NE(units[1], nullptr);
  auto *reader_wave = units[0]->dispatch_wf(/*wg_id=*/0, owner_code_va, /*sgprs=*/16,
                                            /*vgprs=*/4);
  auto *writer_wave = units[1]->dispatch_wf(/*wg_id=*/1, owner_code_va, /*sgprs=*/16,
                                            /*vgprs=*/4);
  ASSERT_NE(reader_wave, nullptr);
  ASSERT_NE(writer_wave, nullptr);
  reader_wave->set_process_id(process_id_);
  reader_wave->set_address_space(*owner_handle);
  reader_wave->set_exec(1);
  writer_wave->set_process_id(process_id_);
  writer_wave->set_address_space(*owner_handle);
  writer_wave->set_exec(1);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);

  const auto read_peer = [&](rocjitsu::amdgpu::ComputeUnitCore *cu, auto *wave, uint64_t code_va,
                             uint64_t address, uint32_t expected) {
    wave->pc = code_va;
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
    EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), expected);
  };
  read_peer(units[0], reader_wave, owner_code_va, allocation.va_addr + kOffset, kBefore);
  const uint64_t after_fills = endpoint->diagnostics().effects;
  ASSERT_EQ(after_fills, 1u);
  read_peer(units[0], reader_wave, owner_code_va, allocation.va_addr + kOffset, kBefore);
  ASSERT_EQ(endpoint->diagnostics().effects, after_fills)
      << "the requester CU must hold a real scalar cache hit";

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  gpu_id = kOwner;
  map.handle = unrelated.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  constexpr uint32_t kUnrelatedOffset = 8;
  std::array<uint8_t, rocjitsu::amdgpu::L2Cache::LINE_SIZE> dirty_line{};
  dirty_line[kUnrelatedOffset] = 0x6d;
  ASSERT_EQ(owner_l2->writeback_line(unrelated.va_addr, dirty_line.data(), kUnrelatedOffset, 1,
                                     rocjitsu::amdgpu::Mtype::RW, process_id_),
            VmAccessOutcome::Complete);
  const auto unrelated_backing =
      owner->gpu_local_backing_grant(kOwner, unrelated.va_addr + kUnrelatedOffset, 1);
  ASSERT_TRUE(unrelated_backing.backing);
  ASSERT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  ASSERT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  writer_wave->pc = owner_code_va + 16;
  const uint64_t store_address = allocation.va_addr + kOffset;
  units[1]->write_sgpr(writer_wave->sgpr_alloc().base, static_cast<uint32_t>(store_address));
  units[1]->write_sgpr(writer_wave->sgpr_alloc().base + 1,
                       static_cast<uint32_t>(store_address >> 32));
  units[1]->write_sgpr(writer_wave->sgpr_alloc().base + 2, kAfter);
  const auto before_store = endpoint->diagnostics();
  units[1]->step();
  for (int attempt = 0; attempt < 8 && writer_wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
       ++attempt) {
    (void)engine_.step();
    units[1]->step();
  }
  ASSERT_EQ(endpoint->diagnostics().submissions, before_store.submissions + 1)
      << "the cacheable CU store must submit through the deferred peer route";
  ASSERT_EQ(writer_wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  ASSERT_EQ(endpoint->diagnostics().effects, before_store.effects + 1)
      << "the store must commit one fabric effect";
  uint32_t observed = 0;
  std::memcpy(&observed, owner_backing.backing.data() + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kAfter);
  EXPECT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  EXPECT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);

  read_peer(units[0], reader_wave, owner_code_va, allocation.va_addr + kOffset, kAfter);
  EXPECT_EQ(endpoint->diagnostics().effects, before_store.effects + 2)
      << "the other CU must refetch the new word";

  const auto read_vector_peer = [&](uint32_t expected) {
    reader_wave->pc = owner_code_va + 32;
    const uint64_t vector_address = allocation.va_addr + kVectorOffset;
    units[0]->write_vgpr(reader_wave->vgpr_alloc().base, 0, static_cast<uint32_t>(vector_address));
    units[0]->write_vgpr(reader_wave->vgpr_alloc().base + 1, 0,
                         static_cast<uint32_t>(vector_address >> 32));
    units[0]->write_vgpr(reader_wave->vgpr_alloc().base + 2, 0, 0);
    units[0]->step();
    for (int attempt = 0;
         attempt < 16 && units[0]->read_vgpr(reader_wave->vgpr_alloc().base + 2, 0) != expected;
         ++attempt) {
      (void)engine_.step();
      units[0]->step();
    }
    EXPECT_EQ(reader_wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(units[0]->read_vgpr(reader_wave->vgpr_alloc().base + 2, 0), expected);
  };
  read_vector_peer(kVectorBefore);
  const uint64_t after_vector_fill = endpoint->diagnostics().effects;
  ASSERT_EQ(after_vector_fill, before_store.effects + 3);
  read_vector_peer(kVectorBefore);
  ASSERT_EQ(endpoint->diagnostics().effects, after_vector_fill)
      << "the requester CU must hold a real vector cache hit";
  const auto vector_access = machine_->soc(0)->gpu_vm().snapshot(*owner_handle);
  ASSERT_TRUE(vector_access);
  std::array<uint8_t, sizeof(kVectorBefore)> cached_vector{};
  const uint64_t vector_address = allocation.va_addr + kVectorOffset;
  ASSERT_TRUE(units[0]->l1_vector().try_read_peer_cached(vector_address, cached_vector, process_id_,
                                                         owner_backing.admission.generation,
                                                         vector_access->cache_identity()));
  uint32_t cached_word = 0;
  std::memcpy(&cached_word, cached_vector.data(), sizeof(cached_word));
  EXPECT_EQ(cached_word, kVectorBefore);

  writer_wave->pc = owner_code_va + 48;
  units[1]->write_vgpr(writer_wave->vgpr_alloc().base, 0, static_cast<uint32_t>(vector_address));
  units[1]->write_vgpr(writer_wave->vgpr_alloc().base + 1, 0,
                       static_cast<uint32_t>(vector_address >> 32));
  units[1]->write_vgpr(writer_wave->vgpr_alloc().base + 2, 0, kVectorAfter);
  const auto before_vector_store = endpoint->diagnostics();
  units[1]->step();
  for (int attempt = 0;
       attempt < 16 && endpoint->diagnostics().effects == before_vector_store.effects; ++attempt) {
    (void)engine_.step();
    units[1]->step();
  }
  EXPECT_EQ(endpoint->diagnostics().submissions, before_vector_store.submissions + 1);
  ASSERT_EQ(endpoint->diagnostics().effects, before_vector_store.effects + 1);
  ASSERT_EQ(writer_wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  std::memcpy(&observed, owner_backing.backing.data() + kVectorOffset, sizeof(observed));
  EXPECT_EQ(observed, kVectorAfter);
  EXPECT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  EXPECT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  EXPECT_FALSE(units[0]->l1_vector().try_read_peer_cached(
      vector_address, cached_vector, process_id_, owner_backing.admission.generation,
      vector_access->cache_identity()));

  read_vector_peer(kVectorAfter);
  EXPECT_EQ(endpoint->diagnostics().effects, before_vector_store.effects + 2)
      << "the previously cached requester CU must refetch the vector word";
  const auto read_imported = [&](size_t offset, uint32_t expected) {
    std::array<std::byte, sizeof(expected)> imported_word{};
    size_t progress = 0;
    rocjitsu::amdgpu::VmTransferToken token;
    VmAccessOutcome outcome =
        importer_access->read(imported.va_addr + offset, imported_word, progress, token);
    for (int attempt = 0; attempt < 8 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
      (void)engine_.step();
      outcome = importer_access->read(imported.va_addr + offset, imported_word, progress, token);
    }
    EXPECT_EQ(outcome, VmAccessOutcome::Complete);
    EXPECT_EQ(progress, imported_word.size());
    uint32_t imported_observed = 0;
    std::memcpy(&imported_observed, imported_word.data(), sizeof(imported_observed));
    EXPECT_EQ(imported_observed, expected);
  };
  read_imported(kOffset, kAfter);
  read_imported(kVectorOffset, kVectorAfter);

  owner->unmap_pages(owner_code_va, kBytes);
  const int close_result = driver_->close(importer_id);
  EXPECT_EQ(close_result, 0);
  if (close_result == 0) {
    std::erase(additional_process_ids_, importer_id);
  }
}

TEST_F(KfdPeerBindingTest, ControlledRequesterWriteRetriesBusyCanonicalAlias) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 16;
  constexpr uint32_t kBefore = 0x10203040u;
  constexpr uint32_t kAfter = 0x50607080u;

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
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kOffset, &kBefore, sizeof(kBefore));
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto owner_alias = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kOwner;
  });
  ASSERT_NE(owner_alias, aliases->end());
  auto held = driver_->hold_alias_ingress_for_testing(*owner_alias);
  ASSERT_TRUE(held);

  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  const auto before = endpoint->diagnostics();
  std::array<std::byte, sizeof(kAfter)> payload{};
  std::memcpy(payload.data(), &kAfter, sizeof(kAfter));
  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  ASSERT_EQ(access->write(allocation.va_addr + kOffset, payload, progress, token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());
  ASSERT_EQ(endpoint->diagnostics().submissions, before.submissions + 1);

  for (int attempt = 0; attempt < 128; ++attempt) {
    (void)engine_.step();
  }
  const auto blocked = endpoint->diagnostics();
  EXPECT_GT(blocked.request_messages, before.request_messages)
      << "the selected effect must reach the busy owner alias";
  EXPECT_EQ(blocked.effects, before.effects);
  EXPECT_EQ(access->write(allocation.va_addr + kOffset, payload, progress, token),
            VmAccessOutcome::Unavailable);
  EXPECT_TRUE(token.pending());
  EXPECT_EQ(progress, 0u);
  uint32_t observed = 0;
  std::memcpy(&observed, backing.backing.data() + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kBefore);
  EXPECT_FALSE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::can_reserve_peer_line(
      *driver_, backing.backing.backing_id(), backing.backing.file_offset() + kOffset,
      payload.size()))
      << "a busy selection must retain its canonical line reservation";

  held->reset();
  VmAccessOutcome outcome = VmAccessOutcome::Unavailable;
  for (int attempt = 0; attempt < 128 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    (void)engine_.step();
    outcome = access->write(allocation.va_addr + kOffset, payload, progress, token);
  }
  EXPECT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, payload.size());
  EXPECT_FALSE(token.pending());
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects + 1);
  std::memcpy(&observed, backing.backing.data() + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kAfter);
  EXPECT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::can_reserve_peer_line(
      *driver_, backing.backing.backing_id(), backing.backing.file_offset() + kOffset,
      payload.size()));
}

TEST_F(KfdCdna5PeerBindingTest, ControlledRequesterVectorStoreRefreshesCachedPeerLine) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 256;
  constexpr uint32_t kBefore = 0x12345678u;
  constexpr uint32_t kAfter = 0xa5b6c7d8u;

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

  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kOffset, &kBefore, sizeof(kBefore));

  const uint64_t code_va = allocation.va_addr + 16 * kBytes;
  controlled_code_page_ = std::make_unique<KfdPeerCuCodePage>();
  auto &code = controlled_code_page_->words;
  code.fill(0xBF800000u);
  // gfx1250 VGLOBAL: global_load_b32 v1, v0, s[4:5].
  code[0] = 0xEE050004u;
  code[1] = 0x00000001u;
  code[2] = 0x00000000u;
  // The store encoding is also exercised by Gfx1250SimulationTest.
  code[4] = 0xEE068004u; // global_store_b32 v0, v1, s[4:5]
  code[5] = 0x00800000u;
  code[6] = 0x00000000u;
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
  ASSERT_EQ(process->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Driver),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);

  kfd_ioctl_alloc_memory_of_gpu_args unrelated{};
  unrelated.size = kBytes;
  unrelated.gpu_id = kOwner;
  unrelated.flags = allocation.flags;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unrelated), 0);
  gpu_id = kOwner;
  map.handle = unrelated.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  constexpr uint32_t kUnrelatedOffset = 8;
  std::array<uint8_t, rocjitsu::amdgpu::L2Cache::LINE_SIZE> dirty_line{};
  dirty_line[kUnrelatedOffset] = 0x6d;
  ASSERT_EQ(owner_l2->writeback_line(unrelated.va_addr, dirty_line.data(), kUnrelatedOffset, 1,
                                     rocjitsu::amdgpu::Mtype::RW, process_id_),
            VmAccessOutcome::Complete);
  const auto unrelated_backing =
      process->gpu_local_backing_grant(kOwner, unrelated.va_addr + kUnrelatedOffset, 1);
  ASSERT_TRUE(unrelated_backing.backing);
  ASSERT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  ASSERT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));

  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  const uint64_t address = allocation.va_addr + kOffset;
  EXPECT_EQ(
      access->classify_data_route(address, sizeof(kAfter), rocjitsu::amdgpu::VmAccessKind::Write),
      rocjitsu::amdgpu::VmDataRoute::Deferred);
  std::array<rocjitsu::amdgpu::ComputeUnitCore *, 2> units{};
  machine_->soc(0)->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    for (auto *candidate : cp->compute_units()) {
      if (!units[0]) {
        units[0] = candidate;
      } else if (!units[1] && candidate != units[0]) {
        units[1] = candidate;
      }
    }
  });
  ASSERT_NE(units[0], nullptr);
  ASSERT_NE(units[1], nullptr);
  auto *reader_wave = units[0]->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  auto *writer_wave = units[1]->dispatch_wf(/*wg_id=*/1, code_va + 16, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(reader_wave, nullptr);
  ASSERT_NE(writer_wave, nullptr);
  for (auto *wave : {reader_wave, writer_wave}) {
    wave->set_process_id(process_id_);
    wave->set_address_space(*handle);
    wave->set_exec(1);
  }
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  // All three payloads are nonzero. Stop on a stale reply too, before issuing another load.
  const auto read_vector = [&](uint32_t expected) {
    reader_wave->pc = code_va;
    units[0]->write_sgpr(reader_wave->sgpr_alloc().base + 4, static_cast<uint32_t>(address));
    units[0]->write_sgpr(reader_wave->sgpr_alloc().base + 5, static_cast<uint32_t>(address >> 32));
    units[0]->write_vgpr(reader_wave->vgpr_alloc().base, 0, 0);
    units[0]->write_vgpr(reader_wave->vgpr_alloc().base + 1, 0, 0);
    units[0]->step();
    for (int attempt = 0;
         attempt < 32 && units[0]->read_vgpr(reader_wave->vgpr_alloc().base + 1, 0) == 0;
         ++attempt) {
      (void)engine_.step();
      units[0]->step();
    }
    EXPECT_EQ(reader_wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(units[0]->read_vgpr(reader_wave->vgpr_alloc().base + 1, 0), expected);
  };
  const auto before = endpoint->diagnostics();
  read_vector(kBefore);
  ASSERT_EQ(endpoint->diagnostics().effects, before.effects + 1);
  read_vector(kBefore);
  ASSERT_EQ(endpoint->diagnostics().effects, before.effects + 1)
      << "the gfx1250 requester vector read must hit its cache";
  const auto resident_access = machine_->soc(0)->gpu_vm().snapshot(*handle);
  ASSERT_TRUE(resident_access);
  std::array<uint8_t, sizeof(kBefore)> cached{};
  uint32_t observed = 0;
  const auto expect_cached_before = [&](auto &cache) {
    cached.fill(0);
    ASSERT_TRUE(cache.try_read_peer_cached(address, cached, process_id_,
                                           backing.admission.generation,
                                           resident_access->cache_identity()));
    std::memcpy(&observed, cached.data(), sizeof(observed));
    EXPECT_EQ(observed, kBefore);
  };
  expect_cached_before(units[0]->l1_vector());
  ASSERT_NE(units[0]->l2(), nullptr);
  expect_cached_before(*units[0]->l2());
  ASSERT_GT(machine_->soc(0)->num_iods(), 0u);
  for (uint32_t iod = 0; iod < machine_->soc(0)->num_iods(); ++iod) {
    expect_cached_before(*machine_->soc(0)->iod(iod)->msc());
  }
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();

  units[1]->write_sgpr(writer_wave->sgpr_alloc().base + 4, static_cast<uint32_t>(address));
  units[1]->write_sgpr(writer_wave->sgpr_alloc().base + 5, static_cast<uint32_t>(address >> 32));
  units[1]->write_vgpr(writer_wave->vgpr_alloc().base, 0, 0);
  units[1]->write_vgpr(writer_wave->vgpr_alloc().base + 1, 0, kAfter);
  const auto before_store = endpoint->diagnostics();
  units[1]->step();
  for (int attempt = 0; attempt < 32 && endpoint->diagnostics().effects == before_store.effects;
       ++attempt) {
    (void)engine_.step();
    units[1]->step();
  }
  EXPECT_EQ(endpoint->diagnostics().submissions, before_store.submissions + 1);
  ASSERT_EQ(endpoint->diagnostics().effects, before_store.effects + 1);
  EXPECT_EQ(writer_wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  std::memcpy(&observed, backing.backing.data() + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kAfter);
  EXPECT_EQ(unrelated_backing.backing.bytes()[0], std::byte{0});
  EXPECT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::dirty_l2_byte(
      *owner_l2, unrelated.va_addr, process_id_, kUnrelatedOffset));
  EXPECT_EQ(machine_->soc(1)->cache_coherence()->current_epoch(), owner_epoch);
  EXPECT_EQ(machine_->soc(0)->cache_coherence()->current_epoch(), requester_epoch);
  const auto expect_selected_invalidated = [&](auto &cache) {
    EXPECT_FALSE(cache.try_read_peer_cached(address, cached, process_id_,
                                            backing.admission.generation,
                                            resident_access->cache_identity()));
  };
  expect_selected_invalidated(units[0]->l1_vector());
  expect_selected_invalidated(*units[0]->l2());
  for (uint32_t iod = 0; iod < machine_->soc(0)->num_iods(); ++iod) {
    expect_selected_invalidated(*machine_->soc(0)->iod(iod)->msc());
  }

  read_vector(kAfter);
  EXPECT_EQ(endpoint->diagnostics().effects, before_store.effects + 2);

  // Model a direct backing write protected by device-wide maintenance.
  // After V$ and L2 miss, no IOD may return the previous peer value.
  constexpr uint32_t kExternal = 0x42434445u;
  {
    auto lease = machine_->soc(0)->cache_coherence()->acquire_cache_maintenance(
        rocjitsu::amdgpu::DeviceCacheOperation::WritebackInvalidate);
    ASSERT_FALSE(lease.failed());
    std::memcpy(backing.backing.data() + kOffset, &kExternal, sizeof(kExternal));
  }
  read_vector(kExternal);
  EXPECT_EQ(endpoint->diagnostics().effects, before_store.effects + 3);
  process->unmap_pages(code_va, kBytes);
}

TEST_F(KfdPeerBindingTest, QueuedSameLinePeerWriteFollowsFirstEffect) {
  using namespace std::chrono_literals;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 16;
  constexpr uint32_t kInitial = 0x10203040u;
  constexpr uint32_t kFirst = 0x11223344u;
  constexpr uint32_t kLater = 0x55667788u;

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

  auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto backing = process->gpu_peer_backing_grant(kRequester, allocation.va_addr, kBytes);
  ASSERT_TRUE(backing.admission.cacheable);
  ASSERT_TRUE(backing.backing);
  std::memcpy(backing.backing.data() + kOffset, &kInitial, sizeof(kInitial));
  const auto handle = machine_->soc(0)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(0)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);

  std::array<std::byte, sizeof(kFirst)> first_bytes{};
  std::array<std::byte, sizeof(kLater)> later_bytes{};
  std::memcpy(first_bytes.data(), &kFirst, sizeof(kFirst));
  std::memcpy(later_bytes.data(), &kLater, sizeof(kLater));
  size_t first_progress = 0;
  size_t later_progress = 0;
  rocjitsu::amdgpu::VmTransferToken first_token;
  rocjitsu::amdgpu::VmTransferToken later_token;
  ASSERT_EQ(access->write(allocation.va_addr + kOffset, first_bytes, first_progress, first_token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(first_token.pending());
  ASSERT_EQ(access->write(allocation.va_addr + kOffset, later_bytes, later_progress, later_token),
            VmAccessOutcome::Unavailable);
  ASSERT_TRUE(later_token.pending());
  ASSERT_EQ(endpoint->diagnostics().submissions, 2u);

  std::promise<void> entered;
  auto entered_future = entered.get_future();
  std::promise<void> release;
  auto release_future = release.get_future().share();
  std::atomic<uint32_t> later_probe_backing{0};
  std::atomic<uint32_t> probe_calls{0};
  endpoint->set_effect_probe_for_testing([&] {
    const uint32_t call = probe_calls.fetch_add(1, std::memory_order_acq_rel);
    if (call == 0) {
      entered.set_value();
      release_future.wait();
    } else if (call == 1) {
      uint32_t word = 0;
      std::memcpy(&word, backing.backing.data() + kOffset, sizeof(word));
      later_probe_backing.store(word, std::memory_order_release);
    }
  });
  std::promise<bool> first_step_done;
  auto first_step_result = first_step_done.get_future();
  std::promise<bool> resume_steps;
  auto resume_result = resume_steps.get_future();
  struct DrainResult {
    VmAccessOutcome first = VmAccessOutcome::Unavailable;
    VmAccessOutcome later = VmAccessOutcome::Unavailable;
    bool step_failed = false;
  };
  auto engine_owner = std::async(std::launch::async, [&] {
    for (int attempt = 0; attempt < 32 && probe_calls.load(std::memory_order_acquire) == 0;
         ++attempt) {
      if (!engine_.step()) {
        break;
      }
    }
    first_step_done.set_value(probe_calls.load(std::memory_order_acquire) != 0);
    DrainResult result;
    if (!resume_result.get()) {
      return result;
    }
    for (int attempt = 0; attempt < 32 && (result.first == VmAccessOutcome::Unavailable ||
                                           result.later == VmAccessOutcome::Unavailable);
         ++attempt) {
      if (result.first == VmAccessOutcome::Unavailable) {
        result.first =
            access->write(allocation.va_addr + kOffset, first_bytes, first_progress, first_token);
      }
      if (result.later == VmAccessOutcome::Unavailable) {
        result.later =
            access->write(allocation.va_addr + kOffset, later_bytes, later_progress, later_token);
      }
      if (result.first != VmAccessOutcome::Unavailable &&
          result.later != VmAccessOutcome::Unavailable) {
        break;
      }
      if (!engine_.step()) {
        result.step_failed = true;
        break;
      }
    }
    return result;
  });
  const auto wait_for_ready = [](auto &future, const char *failure) {
    if (future.wait_for(5s) == std::future_status::ready) {
      return;
    }
    std::fputs(failure, stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    std::_Exit(124);
  };
  if (entered_future.wait_for(5s) != std::future_status::ready) {
    release.set_value();
    wait_for_ready(first_step_result, "first KFD write did not drain after probe release");
    endpoint->set_effect_probe_for_testing({});
    resume_steps.set_value(false);
    wait_for_ready(engine_owner, "KFD engine owner did not stop after a missed probe");
    engine_owner.get();
    FAIL() << "the first production KFD write did not enter its target effect";
  }

  const uint64_t backing_id = backing.backing.backing_id();
  const uint64_t line_offset = backing.backing.file_offset() + kOffset;
  EXPECT_FALSE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::can_reserve_peer_line(
      *driver_, backing_id, line_offset, later_bytes.size()));
  const auto during_first = endpoint->diagnostics();
  EXPECT_EQ(during_first.effects, 0u);
  uint32_t observed = 0;
  std::memcpy(&observed, backing.backing.data() + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kInitial);

  release.set_value();
  wait_for_ready(first_step_result, "first KFD write did not drain after probe release");
  const bool first_step_ok = first_step_result.get();
  EXPECT_TRUE(first_step_ok);

  resume_steps.set_value(first_step_ok);
  wait_for_ready(engine_owner, "queued KFD writes did not finish on the engine owner");
  const DrainResult drained = engine_owner.get();
  endpoint->set_effect_probe_for_testing({});
  EXPECT_FALSE(drained.step_failed);
  EXPECT_EQ(drained.first, VmAccessOutcome::Complete);
  EXPECT_EQ(drained.later, VmAccessOutcome::Complete);
  EXPECT_EQ(probe_calls.load(std::memory_order_acquire), 2u);
  EXPECT_EQ(later_probe_backing.load(std::memory_order_acquire), kFirst)
      << "the later effect must observe the first committed word";
  EXPECT_TRUE(rocjitsu::amdgpu::KfdPreparedProviderTestAccess::can_reserve_peer_line(
      *driver_, backing_id, line_offset, later_bytes.size()));
  EXPECT_EQ(first_progress, first_bytes.size());
  EXPECT_EQ(later_progress, later_bytes.size());
  EXPECT_EQ(endpoint->diagnostics().submissions, 2u);
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);
  std::memcpy(&observed, backing.backing.data() + kOffset, sizeof(observed));
  EXPECT_EQ(observed, kLater);
}

TEST_F(KfdPeerBindingTest, ControlledOwnerWriteUsesSelectedLocalEffectForCanonicalAliases) {
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 64;
  const std::array<std::byte, 4> original{std::byte{0x12}, std::byte{0x34}, std::byte{0x56},
                                          std::byte{0x78}};
  const std::array<std::byte, 4> owner_bytes{std::byte{0x87}, std::byte{0x65}, std::byte{0x43},
                                             std::byte{0x21}};
  const std::array<std::byte, 4> imported_bytes{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                                std::byte{0x44}};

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

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const uint64_t address = allocation.va_addr + kOffset;
  const auto grant = process->gpu_peer_backing_grant(kOwner, address, original.size());
  ASSERT_TRUE(grant.admission.allowed);
  ASSERT_TRUE(grant.admission.first_controlled_local_write_candidate);
  EXPECT_FALSE(grant.admission.first_peer_candidate);
  EXPECT_FALSE(grant.admission.direct_backing_write_allowed);
  ASSERT_TRUE(grant.backing);
  std::ranges::copy(original, grant.backing.bytes().begin());
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  EXPECT_EQ(access->classify_data_route(address, original.size(), VmAccessKind::Write),
            VmDataRoute::Deferred);
  EXPECT_EQ(access->classify_data_route(address, original.size(), VmAccessKind::Read),
            VmDataRoute::Local);
  EXPECT_EQ(access->resolve_host_pointer(address, original.size()), nullptr);
  EXPECT_FALSE(access->try_write_contiguous(address, owner_bytes));
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  const auto before = endpoint->diagnostics();
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome = access->write(address, owner_bytes, progress, token);
  ASSERT_EQ(outcome, VmAccessOutcome::Unavailable);
  EXPECT_TRUE(token.pending());
  EXPECT_EQ(progress, 0u);
  EXPECT_TRUE(std::ranges::equal(grant.backing.bytes(), original));
  for (unsigned attempt = 0; attempt < 16 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(address, owner_bytes, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, owner_bytes.size());
  EXPECT_TRUE(std::ranges::equal(grant.backing.bytes(), owner_bytes));
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects + 1);

  // A distinct-VA IPC import has a UC PTE but retains the controlled backing.
  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  additional_process_ids_.push_back(importer_id);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 32 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  map.handle = imported.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(importer, nullptr);
  const uint64_t imported_address = imported.va_addr + kOffset;
  const auto imported_grant =
      importer->gpu_peer_backing_grant(kOwner, imported_address, imported_bytes.size());
  ASSERT_TRUE(imported_grant.admission.allowed);
  ASSERT_TRUE(imported_grant.admission.first_controlled_local_write_candidate);
  EXPECT_FALSE(imported_grant.admission.cacheable);
  EXPECT_FALSE(imported_grant.admission.direct_backing_write_allowed);
  ASSERT_TRUE(imported_grant.backing);
  EXPECT_TRUE(imported_grant.backing.same_backing(grant.backing));
  const auto imported_handle = machine_->soc(1)->gpu_vm().find_vmid(importer_id);
  ASSERT_TRUE(imported_handle);
  const auto imported_access = machine_->soc(1)->gpu_vm().snapshot_pinned(*imported_handle);
  ASSERT_TRUE(imported_access);
  EXPECT_EQ(imported_access->classify_data_route(imported_address, imported_bytes.size(),
                                                 VmAccessKind::Write),
            VmDataRoute::Deferred);
  EXPECT_EQ(imported_access->resolve_host_pointer(imported_address, imported_bytes.size()),
            nullptr);
  EXPECT_FALSE(imported_access->try_write_contiguous(imported_address, imported_bytes));
  progress = 0;
  token = {};
  outcome = imported_access->write(imported_address, imported_bytes, progress, token);
  ASSERT_EQ(outcome, VmAccessOutcome::Unavailable);
  EXPECT_EQ(progress, 0u);
  EXPECT_TRUE(std::ranges::equal(grant.backing.bytes(), owner_bytes));
  for (unsigned attempt = 0; attempt < 16 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = imported_access->write(imported_address, imported_bytes, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, imported_bytes.size());
  EXPECT_TRUE(std::ranges::equal(grant.backing.bytes(), imported_bytes));
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects + 2);

  // A request crossing a cache line must submit two bounded local effects.
  const uint64_t crossing_address = allocation.va_addr + rocjitsu::amdgpu::L2Cache::LINE_SIZE - 2;
  const std::array<std::byte, 4> crossing_bytes{std::byte{0xa1}, std::byte{0xb2}, std::byte{0xc3},
                                                std::byte{0xd4}};
  const auto crossing =
      process->gpu_peer_backing_grant(kOwner, crossing_address, crossing_bytes.size());
  ASSERT_TRUE(crossing.backing);
  progress = 0;
  token = {};
  outcome = access->write(crossing_address, crossing_bytes, progress, token);
  ASSERT_EQ(outcome, VmAccessOutcome::Unavailable);
  for (unsigned attempt = 0; attempt < 32 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(crossing_address, crossing_bytes, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, crossing_bytes.size());
  EXPECT_TRUE(std::ranges::equal(crossing.backing.bytes(), crossing_bytes));
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects + 4);
  EXPECT_EQ(endpoint->diagnostics().request_messages, before.request_messages);
  EXPECT_EQ(endpoint->diagnostics().response_messages, before.response_messages);
}

TEST_F(KfdPeerBindingTest, ControlledOwnerWritePreservesDisjointDirtyLocalLine) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kOtherByte = 40;
  const std::array<std::byte, 4> initial{std::byte{0x12}, std::byte{0x34}, std::byte{0x56},
                                         std::byte{0x78}};
  const std::array<std::byte, 4> effect{std::byte{0x87}, std::byte{0x65}, std::byte{0x43},
                                        std::byte{0x21}};
  std::array<kfd_ioctl_alloc_memory_of_gpu_args, 2> allocations{};
  for (auto &allocation : allocations) {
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
    uint32_t owner_id = kOwner;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
    ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  }
  uint32_t requester_id = kRequester;
  kfd_ioctl_map_memory_to_gpu_args requester_map{};
  requester_map.handle = allocations[0].handle;
  requester_map.n_devices = 1;
  requester_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&requester_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &requester_map), 0);

  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto aliases = process->gpu_canonical_alias_snapshot();
  const auto other_alias = std::ranges::find_if(*aliases, [&](const auto &alias) {
    return alias.gpu_id == kOwner && alias.gpu_va == allocations[1].va_addr;
  });
  ASSERT_NE(other_alias, aliases->end());
  const auto selected =
      process->gpu_peer_backing_grant(kOwner, allocations[0].va_addr, L2Cache::LINE_SIZE);
  const auto other =
      process->gpu_peer_backing_grant(kOwner, allocations[1].va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(selected.backing);
  ASSERT_TRUE(other.backing);
  ASSERT_NE(selected.backing.backing_id(), other.backing.backing_id());
  std::ranges::copy(initial, selected.backing.bytes().begin());
  other.backing.bytes()[kOtherByte] = std::byte{0x22};

  // Fill a real requester CU cache line before the owner effect so the
  // selected maintenance must invalidate it for the later reread.
  const uint64_t code_va = allocations[0].va_addr + 16 * kBytes;
  alignas(4096) std::array<uint32_t, kBytes / sizeof(uint32_t)> code{};
  code.fill(0xBF800000u); // s_nop 0 while the peer read drains.
  code[0] = 0xC0020000u;  // s_load_dword s0, s[0:1], 0x0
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
  ASSERT_EQ(process->map_pages(code_va, code.data(), kBytes, rocjitsu::amdgpu::Mtype::RW,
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
  const auto read_requester = [&](uint32_t expected) {
    wave->pc = code_va;
    cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(allocations[0].va_addr));
    cu->write_sgpr(wave->sgpr_alloc().base + 1,
                   static_cast<uint32_t>(allocations[0].va_addr >> 32));
    cu->step();
    for (int attempt = 0; attempt < 16 && wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY;
         ++attempt) {
      cu->step();
      if (wave->state() == rocjitsu::amdgpu::WfState::VM_RETRY) {
        (void)engine_.step();
      }
    }
    EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
    EXPECT_EQ(cu->read_sgpr_storage(wave->sgpr_alloc().base), expected);
  };
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  const uint64_t before_fill = endpoint->diagnostics().effects;
  read_requester(0x78563412u);
  ASSERT_EQ(endpoint->diagnostics().effects, before_fill + 1);
  read_requester(0x78563412u);
  ASSERT_EQ(endpoint->diagnostics().effects, before_fill + 1)
      << "the requester CU must hold a real cache hit";

  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot_pinned(*handle);
  const auto owner_live = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  ASSERT_TRUE(access);
  ASSERT_TRUE(owner_live);
  auto *owner_l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(owner_l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kOtherByte, 0xb2}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *owner_l2, allocations[1].va_addr, process_id_, owner_live->cache_identity(),
      other_alias->admission_generation, dirty_bytes);
  const uint64_t before_writes = owner_l2->backing_write_transactions();
  const uint64_t owner_epoch = machine_->soc(1)->cache_coherence()->current_epoch();
  const uint64_t requester_epoch = machine_->soc(0)->cache_coherence()->current_epoch();
  const auto before = endpoint->diagnostics();

  size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome = access->write(allocations[0].va_addr, effect, progress, token);
  ASSERT_EQ(outcome, VmAccessOutcome::Unavailable);
  for (unsigned attempt = 0; attempt < 16 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(allocations[0].va_addr, effect, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, effect.size());
  EXPECT_TRUE(std::ranges::equal(selected.backing.bytes().first(effect.size()), effect));
  EXPECT_EQ(other.backing.bytes()[kOtherByte], std::byte{0x22});
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*owner_l2, allocations[1].va_addr,
                                                           process_id_, kOtherByte));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::line_clean_or_invalid(
      *owner_l2, allocations[1].va_addr, process_id_));
  EXPECT_EQ(owner_l2->backing_write_transactions(), before_writes);
  EXPECT_EQ(owner_epoch, machine_->soc(1)->cache_coherence()->current_epoch());
  EXPECT_EQ(requester_epoch, machine_->soc(0)->cache_coherence()->current_epoch());
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects + 1);
  read_requester(0x21436587u);
  EXPECT_EQ(endpoint->diagnostics().effects, before.effects + 2)
      << "the requester CU must refetch the new owner word";
}

TEST_F(KfdPeerBindingTest, ScopedMaintenanceRejectsOmittedDirtyImportedAlias) {
  using rocjitsu::amdgpu::DeviceCacheAliasScope;
  using rocjitsu::amdgpu::DeviceCacheCoherence;
  using rocjitsu::amdgpu::DeviceCacheDomain;
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kDirtyByte = 48;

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
  uint32_t owner_id = kOwner;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  ASSERT_EQ(driver_->ioctl(process_id_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t importer_id = driver_->open_process(/*client_pid=*/4243);
  ASSERT_NE(importer_id, 0u);
  additional_process_ids_.push_back(importer_id);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kOwner;
  imported.va_addr = allocation.va_addr + 32 * kBytes;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  map.handle = imported.handle;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(importer_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const auto process = driver_->find_process(process_id_);
  const auto importer = driver_->find_process(importer_id);
  ASSERT_NE(process, nullptr);
  ASSERT_NE(importer, nullptr);
  const auto owner_aliases = process->gpu_canonical_alias_snapshot();
  const auto owner_alias = std::ranges::find_if(*owner_aliases, [&](const auto &alias) {
    return alias.gpu_id == kOwner && alias.gpu_va == allocation.va_addr;
  });
  ASSERT_NE(owner_alias, owner_aliases->end());
  const auto imported_aliases = importer->gpu_canonical_alias_snapshot();
  const auto imported_alias = std::ranges::find_if(*imported_aliases, [&](const auto &alias) {
    return alias.gpu_id == kOwner && alias.gpu_va == imported.va_addr;
  });
  ASSERT_NE(imported_alias, imported_aliases->end());
  ASSERT_EQ(owner_alias->backing_id, imported_alias->backing_id);
  ASSERT_EQ(owner_alias->backing_offset, imported_alias->backing_offset);
  const auto owner_grant =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr, L2Cache::LINE_SIZE);
  ASSERT_TRUE(owner_grant.backing);
  owner_grant.backing.bytes()[kDirtyByte] = std::byte{0x31};
  const auto owner_access = machine_->soc(1)->gpu_vm().snapshot_vmid(process_id_);
  const auto imported_access = machine_->soc(1)->gpu_vm().snapshot_vmid(importer_id);
  ASSERT_TRUE(owner_access);
  ASSERT_TRUE(imported_access);
  auto *l2 = machine_->soc(1)->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyByte, 0xa7}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, imported.va_addr, importer_id, imported_access->cache_identity(),
      imported_alias->admission_generation, dirty_bytes);

  const std::array domains{DeviceCacheDomain{machine_->soc(1)->cache_coherence(), kOwner}};
  const std::array scopes{
      DeviceCacheAliasScope{.domain = domains[0],
                            .vmid = process_id_,
                            .address = allocation.va_addr,
                            .size = L2Cache::LINE_SIZE,
                            .admission_generation = owner_alias->admission_generation,
                            .cache_identity = owner_access->cache_identity(),
                            .backing_id = owner_alias->backing_id,
                            .backing_offset = owner_alias->backing_offset}};
  auto resolve_witness = KfdPreparedProviderTestAccess::witness_resolver(*driver_);
  const auto witness =
      resolve_witness(kOwner, importer_id, imported.va_addr, L2Cache::LINE_SIZE,
                      imported_access->cache_identity(), imported_alias->admission_generation);
  ASSERT_TRUE(witness);
  ASSERT_TRUE(witness->retention);
  ASSERT_EQ(witness->backing_id, scopes[0].backing_id);
  ASSERT_EQ(witness->backing_offset, scopes[0].backing_offset);
  const uint64_t epoch = domains[0].coherence->current_epoch();
  const uint64_t writes = l2->backing_write_transactions();
  auto refused = DeviceCacheCoherence::acquire_scoped_alias_maintenance_group(
      domains, scopes,
      [&](uint32_t, uint32_t, uint64_t, size_t) -> rocjitsu::amdgpu::PreparedCanonicalWriteback {
        ADD_FAILURE() << "an absent selected line must not resolve a writeback";
        std::abort();
      },
      resolve_witness);
  ASSERT_TRUE(refused.succeeded());
  EXPECT_EQ(refused.value().outcome, rocjitsu::amdgpu::CacheMaintenanceOutcome::Retry);
  EXPECT_TRUE(refused.value().leases.empty());
  EXPECT_EQ(owner_grant.backing.bytes()[kDirtyByte], std::byte{0x31});
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, imported.va_addr, importer_id, kDirtyByte));
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_EQ(domains[0].coherence->current_epoch(), epoch);
}

TEST_F(KfdOwnerNoPeerRouteTest, ControlledOwnerWriteUsesEndpointWithoutPeerRoute) {
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmDataRoute;
  constexpr size_t kBytes = 4096;
  constexpr size_t kOffset = 32;
  const std::array<std::byte, 4> bytes{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                       std::byte{0x44}};
  auto *endpoint = machine_->peer_memory_fabric();
  ASSERT_NE(endpoint, nullptr);
  EXPECT_FALSE(endpoint->can_route(kRequester, kOwner));
  EXPECT_TRUE(endpoint->routes().empty());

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
  const auto process = driver_->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  const auto backing =
      process->gpu_peer_backing_grant(kOwner, allocation.va_addr + kOffset, bytes.size());
  ASSERT_TRUE(backing.admission.first_controlled_local_write_candidate);
  ASSERT_TRUE(backing.backing);
  const auto handle = machine_->soc(1)->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(handle);
  const auto access = machine_->soc(1)->gpu_vm().snapshot_pinned(*handle);
  ASSERT_TRUE(access);
  EXPECT_EQ(
      access->classify_data_route(allocation.va_addr + kOffset, bytes.size(), VmAccessKind::Write),
      VmDataRoute::Deferred);
  const auto before = endpoint->diagnostics();
  std::size_t progress = 0;
  rocjitsu::amdgpu::VmTransferToken token;
  VmAccessOutcome outcome = access->write(allocation.va_addr + kOffset, bytes, progress, token);
  ASSERT_EQ(outcome, VmAccessOutcome::Unavailable);
  for (unsigned attempt = 0; attempt < 16 && outcome == VmAccessOutcome::Unavailable; ++attempt) {
    ASSERT_TRUE(engine_.step());
    outcome = access->write(allocation.va_addr + kOffset, bytes, progress, token);
  }
  ASSERT_EQ(outcome, VmAccessOutcome::Complete);
  EXPECT_EQ(progress, bytes.size());
  EXPECT_TRUE(std::ranges::equal(backing.backing.bytes(), bytes));
  const auto after = endpoint->diagnostics();
  EXPECT_EQ(after.submissions, before.submissions + 1);
  EXPECT_EQ(after.effects, before.effects + 1);
  EXPECT_EQ(after.request_messages, before.request_messages);
  EXPECT_EQ(after.response_messages, before.response_messages);
}

} // namespace rocjitsu::kfd_test
