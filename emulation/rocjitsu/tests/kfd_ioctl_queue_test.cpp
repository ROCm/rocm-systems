// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_test_util.h"

#include "aql_queue.h"
#include "instruction_failure_test_util.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/kmd/linux/host_signal_wait.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/interrupt_sink.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_side_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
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
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <poll.h>
#include <shared_mutex>
#include <string>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::amdgpu {

class KfdInterruptTestAccess {
public:
  // Install before queue creation and retain the returned owner until teardown.
  // Forward the driver's actual packet route, including its GPU mailbox rule,
  // while isolating the independent synthetic idle channel.
  [[nodiscard]] static InterruptSubscription isolate_cp_packet_interrupts(SimulatedKfd &driver,
                                                                          uint32_t gpu_id) {
    auto &subscription = driver.find_gpu(gpu_id)->cp_interrupt_subscription;
    auto owner = std::move(subscription);
    subscription =
        InterruptSubscription([sink = owner.sink()](uint32_t process_id, uint32_t event_id) {
          sink.deliver(process_id, event_id);
        });
    return owner;
  }
};

} // namespace rocjitsu::amdgpu

namespace rocjitsu::test {

class KfdCuAtomicTestAccess {
public:
  static amdgpu::VmAccessOutcome route(amdgpu::ComputeUnitCore &cu,
                                       std::unique_ptr<Instruction> &&instruction,
                                       amdgpu::Wavefront &wave) {
    return cu.route_memory_inst(instruction, wave);
  }

  static void retry(amdgpu::ComputeUnitCore &cu) { cu.global_mem_pipeline_.tick(); }
};

} // namespace rocjitsu::test

namespace rocjitsu::kfd_test {

struct PreGfx12TrapParam {
  const char *name;
  const char *config_path;
  uint32_t gpu_id;
  uint32_t profiling_move;
  uint32_t exception_move;
  uint32_t sendmsg_interrupt;
  uint32_t trap;
};

void PrintTo(const PreGfx12TrapParam &param, std::ostream *stream) { *stream << param.name; }

class KfdIoctlPreGfx12TrapTest : public KfdIoctlTest,
                                 public ::testing::WithParamInterface<PreGfx12TrapParam> {
protected:
  void SetUp() override { SetUpWithConfig(GetParam().config_path); }
};

struct KfdNativePm4Target {
  const char *name;
  const char *config;
  uint32_t gpu_id;
};

class KfdNativePm4Test : public KfdIoctlTest,
                         public ::testing::WithParamInterface<KfdNativePm4Target> {
protected:
  void SetUp() override { SetUpWithConfig(std::string(CONFIG_DIR) + "/" + GetParam().config); }
};

INSTANTIATE_TEST_SUITE_P(
    KfdTargets, KfdNativePm4Test,
    ::testing::Values(KfdNativePm4Target{"gfx1100", "gfx1100_w7900.json", kRdna3GpuId},
                      KfdNativePm4Target{"gfx1201", "gfx1201_r9700.json", 8716},
                      KfdNativePm4Target{"gfx1151", "gfx1151_8060s.json", 36524}),
    [](const ::testing::TestParamInfo<KfdNativePm4Target> &info) { return info.param.name; });

class KfdAqlPm4Test : public KfdIoctlTest,
                      public ::testing::WithParamInterface<KfdNativePm4Target> {
protected:
  void SetUp() override { SetUpWithConfig(std::string(CONFIG_DIR) + "/" + GetParam().config); }
};

INSTANTIATE_TEST_SUITE_P(
    KfdTargets, KfdAqlPm4Test,
    ::testing::Values(KfdNativePm4Target{"gfx942", "gfx942_cdna3_kmd.json", 50148},
                      KfdNativePm4Target{"gfx950", "gfx950_mi350x_kmd.json", kGpuId}),
    [](const ::testing::TestParamInfo<KfdNativePm4Target> &info) { return info.param.name; });

TEST_P(KfdAqlPm4Test, ExecutesEveryXcdAndRetainsBlockedIndirectBuffer) {
  ASSERT_EQ(soc_->num_xcds(), 8u);
  alignas(4096) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  alignas(4096) std::array<uint64_t, 512> data{};
  alignas(4096) std::array<uint32_t, 1024> commands{};
  const uint64_t data_va = reinterpret_cast<uint64_t>(data.data());
  const uint64_t ib_va = reinterpret_cast<uint64_t>(commands.data());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(data_va, data.data(), sizeof(data));
  process->map_pages(ib_va, commands.data(), sizeof(commands));
  size_t n = 0;
  const auto emit = [&](std::initializer_list<uint32_t> words) {
    for (const uint32_t word : words) {
      commands[n++] = word;
    }
  };
  for (uint32_t xcc = 0; xcc < 8; ++xcc) {
    // Only the selected XCD writes its slot; all eight must execute this IB.
    const uint64_t address = data_va + (8 + xcc) * 8;
    emit({0xc0002300, (1u << (24 + xcc)) | 5});
    emit({0xc0033700, 5u << 8, uint32_t(address), uint32_t(address >> 32), xcc + 1});
  }
  // An atomic before the wait catches accidental command replay on each retry.
  const uint64_t counter = data_va + 16 * 8;
  emit({0xc0071e00, 15, uint32_t(counter), uint32_t(counter >> 32), 1, 0, 0, 0, 0});
  const uint64_t gate = data_va + 17 * 8;
  emit({0xc0053c00, (1u << 4) | 3, uint32_t(gate), uint32_t(gate >> 32), 1, UINT32_MAX, 4});
  data[25] = 1; // Signal value at handle + 8.
  ring[0] = rocjitsu::test::make_pm4_ib_packet(ib_va, n, data_va + 24 * 8);
  ring[0].header |= 1 << HSA_PACKET_HEADER_BARRIER;
  const uint64_t successor = ib_va + n * 4;
  const size_t start = n;
  const uint64_t output = data_va + 18 * 8;
  emit({0xc0033700, 5u << 8, uint32_t(output), uint32_t(output >> 32), 99});
  ring[1] = rocjitsu::test::make_pm4_ib_packet(successor, n - start);

  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = GetParam().gpu_id;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  alignas(4096) amd_queue_t descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&descriptor), &descriptor, sizeof(descriptor));
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&descriptor.read_dispatch_id);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&descriptor.write_dispatch_id);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);
  std::atomic_ref<uint64_t>(const_cast<uint64_t &>(descriptor.write_dispatch_id))
      .store(2, std::memory_order_release);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell)).store(1, std::memory_order_release);
  // The KFD monitor retries blocked IBs on a host thread at a wall-clock cadence.
  // Idle step() calls can finish before its next wake, so allow host progress
  // while driving the engine and bound each wait by elapsed time.
  const auto step_until = [&](const std::function<bool()> &ready) {
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready() && std::chrono::steady_clock::now() < deadline) {
      (void)engine_->step();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  };
  step_until([&] { return data[16] == 8; });
  for (uint32_t xcc = 0; xcc < 8; ++xcc) {
    EXPECT_EQ(data[8 + xcc], xcc + 1);
  }
  ASSERT_EQ(data[16], 8u);
  // Observe a further pass on every XCD before checking that retries leave the
  // IB's completed atomic and its blocked successor untouched.
  std::array<uint64_t, 8> passes{};
  for (uint32_t xcc = 0; xcc < 8; ++xcc) {
    passes[xcc] = soc_->xcd(xcc)->command_processor()->doorbell_handle_count_for_test();
  }
  step_until([&] {
    for (uint32_t xcc = 0; xcc < 8; ++xcc) {
      if (soc_->xcd(xcc)->command_processor()->doorbell_handle_count_for_test() <= passes[xcc]) {
        return false;
      }
    }
    return true;
  });
  for (uint32_t xcc = 0; xcc < 8; ++xcc) {
    EXPECT_GT(soc_->xcd(xcc)->command_processor()->doorbell_handle_count_for_test(), passes[xcc])
        << "XCD=" << xcc;
  }
  EXPECT_EQ(data[16], 8u);
  EXPECT_EQ(data[18], 0u);
  EXPECT_EQ(data[25], 1u);
  std::atomic_ref<uint64_t>(data[17]).store(1, std::memory_order_release);
  step_until([&] { return data[18] == 99 && data[25] == 0; });
  EXPECT_EQ(data[18], 99u);
  EXPECT_EQ(data[25], 0u);
  EXPECT_EQ(data[16], 8u);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  process->unmap_pages(reinterpret_cast<uint64_t>(&descriptor), sizeof(descriptor));
}

TEST_P(KfdNativePm4Test, ReleaseInterruptUsesContextAndMarkedMailboxes) {
  alignas(4096) std::array<uint32_t, 1024> ring{};
  struct alignas(4096) Cursors {
    // Native PM4 retirement publishes a 32-bit dword cursor.
    uint32_t read = 0;
    // Host producer cursor supplied in the KFD queue descriptor.
    uint64_t write = 0;
    // Unsatisfied successor predicate that keeps the queue active.
    uint32_t wait_word = 0;
  } pointers;
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto packet_route = rocjitsu::amdgpu::KfdInterruptTestAccess::isolate_cp_packet_interrupts(
      *driver_, GetParam().gpu_id);
  ASSERT_TRUE(packet_route);
  process->map_pages(reinterpret_cast<uint64_t>(&pointers), &pointers, sizeof(pointers));
  uint64_t *mailboxes = nullptr;
  for (uint32_t interrupt : {0u, 1u, 2u, 3u, 4u}) {
    for (uint32_t context : {0u, 1u, UINT32_MAX}) {
      for (uint32_t marked : {0u, 1u, 2u}) {
        SCOPED_TRACE(::testing::Message() << interrupt << ':' << context << ':' << marked);
        std::array<kfd_ioctl_create_event_args, 2> events{};
        for (auto &event : events) {
          event.event_type = KFD_IOC_EVENT_SIGNAL;
          event.auto_reset = 1;
          event.node_id = GetParam().gpu_id;
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
        }
        if (!mailboxes) {
          void *page = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                     static_cast<off_t>(events[0].event_page_offset));
          ASSERT_NE(page, MAP_FAILED);
          mailboxes = static_cast<uint64_t *>(page);
        }
        pointers = {};
        const size_t mailbox_index = marked == 2 ? 1 : 0;
        const uint64_t mailbox =
            reinterpret_cast<uint64_t>(&mailboxes[events[mailbox_index].event_slot_index]);
        const uint64_t gate = reinterpret_cast<uint64_t>(&pointers.wait_word);
        const std::array packets{
            0xc0064900u, 0u, (marked ? 2u << 29 : 0u) | (interrupt << 24), uint32_t(mailbox),
            uint32_t(mailbox >> 32), events[mailbox_index].event_id, 0u,
            context == 1 ? events[0].event_id : context,
            // Observe interrupt delivery while the queue still has pending work.
            0xc0053c00u, (1u << 4) | 3u, uint32_t(gate), uint32_t(gate >> 32), 1u, UINT32_MAX, 4u};
        std::copy(packets.begin(), packets.end(), ring.begin());
        kfd_ioctl_create_queue_args queue{};
        queue.gpu_id = GetParam().gpu_id;
        queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
        queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
        queue.ring_size = sizeof(ring);
        queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers.read);
        queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers.write);
        queue.queue_percentage = 100;
        ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
        void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                       static_cast<off_t>(queue.doorbell_offset));
        ASSERT_NE(doorbell, MAP_FAILED);
        std::atomic_ref<uint64_t>(pointers.write).store(packets.size(), std::memory_order_release);
        std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
            .store(packets.size(), std::memory_order_release);
        auto &read_pointer = pointers.read;
        while (std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire) != 8u) {
          (void)engine_->step();
          std::this_thread::yield();
        }
        const bool enabled = interrupt == 1 || interrupt == 2 || interrupt == 4;
        for (size_t index = 0; index < events.size(); ++index) {
          kfd_event_data event{};
          event.event_id = events[index].event_id;
          kfd_ioctl_wait_events_args wait{};
          wait.events_ptr = reinterpret_cast<uint64_t>(&event);
          wait.num_events = 1;
          const bool expected = enabled && marked != 0 && index == marked - 1;
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
          EXPECT_EQ(wait.wait_result,
                    expected ? KFD_IOC_WAIT_RESULT_COMPLETE : KFD_IOC_WAIT_RESULT_TIMEOUT);
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
          EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_TIMEOUT);
        }
        EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 8u);
        kfd_ioctl_destroy_queue_args destroy{};
        destroy.queue_id = queue.queue_id;
        ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
        ASSERT_EQ(driver_->munmap(process_id, doorbell, 4096), 0);
        for (const auto &event : events) {
          kfd_ioctl_destroy_event_args destroy_event{};
          destroy_event.event_id = event.event_id;
          ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_EVENT, &destroy_event), 0);
        }
      }
    }
  }
  EXPECT_EQ(driver_->munmap(process_id, mailboxes, 4096), 0);
}

TEST_P(KfdNativePm4Test, HostDoorbellExecutesWrappedPacketHdpFlushAndIndirectBuffer) {
  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(4096) std::array<uint64_t, 512> pointers{};
  alignas(4096) std::array<uint32_t, 1024> indirect{};
  const uint64_t output = reinterpret_cast<uint64_t>(&pointers[2]);
  const uint64_t ib = reinterpret_cast<uint64_t>(indirect.data());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(output & ~uint64_t(4095), pointers.data(), sizeof(pointers));
  process->map_pages(ib, indirect.data(), sizeof(indirect));
  // A fresh native queue starts at zero regardless of the writeback contents.
  // Only the low 32 bits are written by PM4 consumer-pointer publication.
  pointers[0] = 0xfeed1234deadbeefull;
  auto &read_pointer = *reinterpret_cast<uint32_t *>(&pointers[0]);
  std::fill_n(ring.begin(), 1022, 0x80000000u); // Type-2 NOPs advance to the wrap.
  // WRITE_DATA straddles the ring boundary, followed by an indirect buffer.
  const std::array<uint32_t, 9> packets{
      0xc0033700, 5u << 8,      uint32_t(output),   uint32_t(output >> 32), 0x12345678,
      0xc0023f00, uint32_t(ib), uint32_t(ib >> 32), (1u << 23) | 12u};
  // The qualified NBIO/NBIF profiles share this HDP request/completion pair.
  indirect[0] = 0xc0053c00;
  indirect[1] = (1u << 6) | 5u;
  indirect[2] = 0xe26;
  indirect[3] = 0xe27;
  indirect[4] = indirect[5] = UINT32_MAX;
  indirect[6] = 4;
  indirect[7] = 0xc0033700;
  indirect[8] = 5u << 8;
  indirect[9] = uint32_t(output + 4);
  indirect[10] = uint32_t((output + 4) >> 32);
  indirect[11] = 0xabcdef01;
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = GetParam().gpu_id;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  // Map after queue creation, as tinygrad does for its first queue.
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(1022, std::memory_order_release);
  for (unsigned i = 0;
       i < 2000 && std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire) != 1022;
       ++i) {
    (void)engine_->step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 1022u);
  for (size_t i = 0; i < packets.size(); ++i) {
    ring[(1022 + i) % ring.size()] = packets[i];
  }
  constexpr uint64_t producer = 1031;
  std::atomic_ref<uint64_t>(pointers[1]).store(producer, std::memory_order_release);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(producer, std::memory_order_release);
  for (unsigned i = 0;
       i < 2000 && std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire) !=
                       producer % ring.size();
       ++i) {
    (void)engine_->step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire),
            producer % ring.size());
  EXPECT_EQ(pointers[0] >> 32, 0xfeed1234u);
  EXPECT_EQ(pointers[2], 0xabcdef0112345678ull);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(soc_->queue_registry().active_queues(), 0u);
  for (uint32_t i = 0; i < soc_->num_xcds(); ++i) {
    EXPECT_FALSE(soc_->xcd(i)->command_processor()->doorbell_monitor_running_for_test());
  }
}

TEST_P(KfdNativePm4Test, NativePm4PauseResumeRejectsInvalidRingAndTerminalFault) {
  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(4096) std::array<uint64_t, 512> pointers{};
  const uint64_t output = reinterpret_cast<uint64_t>(&pointers[2]);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(reinterpret_cast<uint64_t>(pointers.data()), pointers.data(),
                     sizeof(pointers));
  const std::array<uint32_t, 5> packet{0xc0033700, 5u << 8, uint32_t(output),
                                       uint32_t(output >> 32), 0x12345678};
  std::copy(packet.begin(), packet.end(), ring.begin());
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = GetParam().gpu_id;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);
  auto &read_pointer = *reinterpret_cast<uint32_t *>(&pointers[0]);
  const auto pump = [&] {
    for (unsigned i = 0; i < 200; ++i) {
      (void)engine_->step();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  };
  kfd_ioctl_update_queue_args update{};
  update.queue_id = queue.queue_id;
  update.ring_base_address = queue.ring_base_address;
  update.ring_size = queue.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell)).store(5, std::memory_order_release);
  pump();
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 0u);
  EXPECT_EQ(pointers[2], 0u);
  update.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  pump();
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 5u);
  EXPECT_EQ(pointers[2], 0x12345678u);

  // KFD also disables a queue with a null ring address and size, preserving
  // its cursor so restoring the original ring resumes already-published work.
  update.ring_base_address = 0;
  update.ring_size = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  std::copy(packet.begin(), packet.end(), ring.begin() + 5);
  ring[9] = 0x87654321;
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(10, std::memory_order_release);
  pump();
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 5u);
  EXPECT_EQ(pointers[2], 0x12345678u);
  update.ring_base_address = queue.ring_base_address;
  update.ring_size = queue.ring_size;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  pump();
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 10u);
  EXPECT_EQ(pointers[2], 0x87654321u);

  update.ring_base_address = queue.ring_base_address + 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);
  update.ring_base_address = queue.ring_base_address;
  update.ring_size = 3;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);
  update.ring_size = queue.ring_size;
  // Invalid updates must leave the old ring live at its previous cursor.
  std::copy(packet.begin(), packet.end(), ring.begin() + 10);
  ring[14] = 0xabcdef01;
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(15, std::memory_order_release);
  const auto pump_until = [&](const auto &ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready() && std::chrono::steady_clock::now() < deadline) {
      (void)engine_->step();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return ready();
  };
  ASSERT_TRUE(pump_until([&] {
    return std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire) == 15;
  }));
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 15u);
  EXPECT_EQ(pointers[2], 0xabcdef01u);

  ring[15] = 0; // Invalid type: the queue enters terminal failure.
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(16, std::memory_order_release);
  ASSERT_TRUE(pump_until([&] {
    bool faulted = false;
    soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
      faulted |= cp->queue_faulted_for_test(queue.queue_id, driver_->local_process_id());
    });
    return faulted;
  }));
  EXPECT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire), 15u);
  update.queue_percentage = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);
  update.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(soc_->queue_registry().active_queues(), 0u);
}

TEST_P(KfdNativePm4Test, NativePm4GracefulCloseWaitsForBatchCompletion) {
  using rocjitsu::amdgpu::QueueCloseStatus;
  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(4096) std::array<uint64_t, 512> pointers{};
  const uint64_t output = reinterpret_cast<uint64_t>(&pointers[2]);
  const uint64_t wait_address = reinterpret_cast<uint64_t>(&pointers[3]);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(reinterpret_cast<uint64_t>(pointers.data()), pointers.data(),
                     sizeof(pointers));
  const std::array<uint32_t, 12> packets{0xc0033700,
                                         5u << 8,
                                         uint32_t(output),
                                         uint32_t(output >> 32),
                                         0x12345678,
                                         0xc0053c00,
                                         (1u << 4) | 3u,
                                         uint32_t(wait_address),
                                         uint32_t(wait_address >> 32),
                                         1,
                                         UINT32_MAX,
                                         4};
  std::copy(packets.begin(), packets.end(), ring.begin());
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = GetParam().gpu_id;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  const auto handle = process->queue_doorbell_map_.at(queue.queue_id).queue_handle;
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(packets.size(), std::memory_order_release);
  for (unsigned i = 0; i < 2000 && pointers[2] != 0x12345678u; ++i) {
    (void)engine_->step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(pointers[2], 0x12345678u);
  EXPECT_EQ(soc_->queue_registry().unregister_queue(handle).status, QueueCloseStatus::Busy);
  EXPECT_TRUE(soc_->queue_registry().contains(handle));
  pointers[3] = 1;
  auto &read_pointer = *reinterpret_cast<uint32_t *>(&pointers[0]);
  for (unsigned i = 0;
       i < 2000 &&
       std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire) != packets.size();
       ++i) {
    (void)engine_->step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_EQ(std::atomic_ref<uint32_t>(read_pointer).load(std::memory_order_acquire),
            packets.size());
  EXPECT_EQ(soc_->queue_registry().unregister_queue(handle).status, QueueCloseStatus::Closed);
  EXPECT_FALSE(soc_->queue_registry().contains(handle));
  EXPECT_FALSE(soc_->xcd(0)->command_processor()->doorbell_monitor_running_for_test());
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
}

struct KfdPreparedSdmaConfig {
  const std::string *path;
  uint32_t gpu_id;
  const char *name;
};

void PrintTo(const KfdPreparedSdmaConfig &config, std::ostream *stream) {
  *stream << config.name << " gpu_id=" << config.gpu_id;
}

class KfdPreparedSdmaTest : public KfdIoctlTest,
                            public ::testing::WithParamInterface<KfdPreparedSdmaConfig> {
protected:
  static constexpr size_t kPage = 4096;

  struct LocalAlias {
    uint64_t va = 0;
    uint64_t handle = 0;
    uint8_t *host = nullptr;
    rocjitsu::KfdProcess::GpuAliasRecord record;
    uint64_t cache_identity = 0;
    int backing_fd = -1;
  };

  bool create_local_alias(LocalAlias &out) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kPage;
    allocation.gpu_id = gpu_id_;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    if (driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation) != 0) {
      return false;
    }
    out.va = allocation.va_addr;
    out.handle = allocation.handle;
    out.host =
        static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                             static_cast<off_t>(allocation.mmap_offset)));
    if (out.host == MAP_FAILED) {
      return false;
    }
    uint32_t gpu_id = gpu_id_;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    if (driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map) != 0) {
      return false;
    }
    const auto aliases = process_->gpu_local_alias_snapshot();
    const auto found = std::ranges::find_if(*aliases, [&](const auto &alias) {
      return alias.gpu_va == out.va && alias.gpu_id == gpu_id_;
    });
    if (found == aliases->end()) {
      return false;
    }
    out.record = *found;
    const auto handle = soc_->gpu_vm().find_vmid(process_id_);
    const auto access = handle ? soc_->gpu_vm().snapshot(*handle) : std::nullopt;
    if (!access) {
      return false;
    }
    out.cache_identity = access->cache_identity();
    std::lock_guard lock(process_->alloc_mutex_);
    out.backing_fd = process_->allocations_.at(out.handle).backing_fd;
    return out.backing_fd >= 0;
  }

  void SetUp() override {
    gpu_id_ = GetParam().gpu_id;
    SetUpWithConfig(*GetParam().path);
    if (!driver_) {
      return;
    }
    process_id_ = driver_->local_process_id();
    process_ = driver_->find_process(process_id_);
    ASSERT_NE(process_, nullptr);
    map_control(ring_.data());
    if (HasFatalFailure()) {
      return;
    }
    map_control(pointers_.data());
    if (HasFatalFailure()) {
      return;
    }
    map_control(target_.data());
    if (HasFatalFailure()) {
      return;
    }

    const off_t doorbell_offset =
        static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(gpu_id_));
    void *doorbell_page =
        driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED, doorbell_offset);
    ASSERT_NE(doorbell_page, MAP_FAILED);
    kfd_ioctl_create_queue_args queue{};
    queue.gpu_id = gpu_id_;
    queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
    queue.ring_base_address = reinterpret_cast<uint64_t>(ring_.data());
    queue.ring_size = kPage;
    queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers_[0]);
    queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers_[1]);
    queue.queue_percentage = 100;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
    queue_id_ = queue.queue_id;
    doorbell_ = reinterpret_cast<uint64_t *>(static_cast<std::byte *>(doorbell_page) +
                                             queue.doorbell_offset % kPage);
  }

  void TearDown() override {
    if (queue_id_ != 0) {
      kfd_ioctl_destroy_queue_args destroy{};
      destroy.queue_id = queue_id_;
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
    }
    if (process_) {
      for (void *page : mapped_controls_) {
        EXPECT_EQ(process_->unmap_pages(reinterpret_cast<uint64_t>(page), kPage),
                  rocjitsu::KfdProcess::PageTableMutationResult::Applied);
      }
    }
    KfdIoctlTest::TearDown();
  }

  void map_control(void *page) {
    const uint64_t address = reinterpret_cast<uint64_t>(page);
    {
      std::lock_guard lock(process_->alloc_mutex_);
      rocjitsu::KfdProcess::GpuAllocation control{};
      control.gpu_va = address;
      control.size = kPage;
      control.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
      control.domain = rocjitsu::KfdProcess::GpuGrantDomain::System;
      control.handle = process_->next_handle_++;
      control.admission_generations[gpu_id_] = process_->next_gpu_admission_generation_locked();
      process_->allocations_[control.handle] = control;
      process_->publish_gpu_grants_locked();
    }
    ASSERT_EQ(process_->map_pages(address, page, kPage, rocjitsu::amdgpu::Mtype::UC,
                                  rocjitsu::KfdProcess::HostExtentOwner::Driver),
              rocjitsu::KfdProcess::PageTableMutationResult::Applied);
    mapped_controls_.push_back(page);
  }

  uint64_t submit_fence(size_t word_offset, size_t target_index, uint32_t value) {
    ring_[word_offset] = 5; // SDMA_OP_FENCE.
    const uint64_t destination = reinterpret_cast<uint64_t>(&target_[target_index]);
    ring_[word_offset + 1] = static_cast<uint32_t>(destination);
    ring_[word_offset + 2] = static_cast<uint32_t>(destination >> 32);
    ring_[word_offset + 3] = value;
    const uint64_t producer = (word_offset + 4) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(pointers_[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell_).store(producer, std::memory_order_release);
    return producer;
  }

  alignas(4096) std::array<uint32_t, kPage / sizeof(uint32_t)> ring_{};
  alignas(4096) std::array<uint64_t, kPage / sizeof(uint64_t)> pointers_{};
  alignas(4096) std::array<uint32_t, kPage / sizeof(uint32_t)> target_{};
  std::shared_ptr<rocjitsu::KfdProcess> process_;
  std::vector<void *> mapped_controls_;
  uint32_t gpu_id_ = 0;
  uint32_t process_id_ = 0;
  uint32_t queue_id_ = 0;
  uint64_t *doorbell_ = nullptr;
};

TEST_P(KfdPreparedSdmaTest, FencePublishesDirtyLocalAliasToRetainedBacking) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr uint32_t kDirtyOffset = 48;
  LocalAlias local;
  ASSERT_TRUE(create_local_alias(local));
  local.host[kDirtyOffset] = 0x31;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, local.va, process_id_, local.cache_identity, local.record.admission_generation, dirty);
  const uint64_t writes = l2->backing_write_transactions();
  uint8_t byte = 0;
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  ASSERT_EQ(byte, 0x31);

  const uint64_t producer = submit_fence(0, 0, 0x11223344u);
  ASSERT_TRUE(soc_->sdma_queue_scheduler().synchronize_host_queue_for_test(process_id_, queue_id_));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), producer);
  EXPECT_EQ(target_[0], 0x11223344u);
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, local.va, process_id_, kDirtyOffset));
}

TEST_P(KfdPreparedSdmaTest, ClosedUnrelatedDirtyAliasRetriesFenceWithoutEffect) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr uint32_t kDirtyOffset = 48;
  LocalAlias local;
  ASSERT_TRUE(create_local_alias(local));
  local.host[kDirtyOffset] = 0x31;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, local.va, process_id_, local.cache_identity, local.record.admission_generation, dirty);
  const uint64_t writes = l2->backing_write_transactions();

  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(local.record, post, [] { return 0; }));
  struct ClosureGuard {
    std::function<void()> cleanup;
    ~ClosureGuard() {
      if (cleanup) {
        cleanup();
      }
    }
  } closure{[&] {
    if (!owner_queue.empty()) {
      owner_queue.back()();
    }
    (void)driver_->reopen_gpu_alias_ingress(local.record);
  }};
  ASSERT_EQ(owner_queue.size(), 1u);
  const uint64_t producer = submit_fence(0, 0, 0x55667788u);
  const bool blocked = soc_->sdma_queue_scheduler().wait_for_blocked_packet_for_test(
      process_id_, queue_id_, std::chrono::seconds(1));
  EXPECT_TRUE(blocked);
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), 0u);
  EXPECT_EQ(target_[0], 0u);
  uint8_t byte = 0;
  EXPECT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x31);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, local.va, process_id_, kDirtyOffset));

  owner_queue.back()();
  owner_queue.clear();
  const bool reopened = driver_->reopen_gpu_alias_ingress(local.record);
  EXPECT_TRUE(reopened);
  if (!reopened) {
    return;
  }
  closure.cleanup = {};
  ASSERT_TRUE(soc_->sdma_queue_scheduler().synchronize_queue_for_test(process_id_, queue_id_));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), producer);
  EXPECT_EQ(target_[0], 0x55667788u);
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
}

TEST_P(KfdPreparedSdmaTest, FencePublishesDirtyPromotedCanonicalAlias) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr uint32_t kDirtyOffset = 48;
  LocalAlias local;
  ASSERT_TRUE(create_local_alias(local));
  local.host[kDirtyOffset] = 0x31;
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = local.handle;
  exported.gpu_id = gpu_id_;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  const auto canonical = process_->gpu_canonical_alias_snapshot();
  const auto found = std::ranges::find_if(*canonical, [&](const auto &alias) {
    return alias.gpu_va == local.va && alias.gpu_id == gpu_id_;
  });
  ASSERT_NE(found, canonical->end());
  EXPECT_FALSE(found->local);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, local.va, process_id_, local.cache_identity, found->admission_generation, dirty);
  const uint64_t writes = l2->backing_write_transactions();
  uint8_t byte = 0;
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  ASSERT_EQ(byte, 0x31);

  const uint64_t producer = submit_fence(0, 0, 0x11223344u);
  ASSERT_TRUE(soc_->sdma_queue_scheduler().synchronize_host_queue_for_test(process_id_, queue_id_));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), producer);
  EXPECT_EQ(target_[0], 0x11223344u);
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, local.va, process_id_, kDirtyOffset));
}

TEST_P(KfdPreparedSdmaTest, MixedVmidWritersRefuseFenceWithoutEffect) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  constexpr uint32_t kDirtyOffset = 48;
  LocalAlias local;
  ASSERT_TRUE(create_local_alias(local));
  local.host[kDirtyOffset] = 0x31;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, local.va, process_id_, local.cache_identity, local.record.admission_generation, dirty);
  const uint64_t zero_line = local.va + L2Cache::LINE_SIZE;
  const std::array zero_dirty{std::pair<uint32_t, uint8_t>{0, 0x5c}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, zero_line, 0, 0, 0, zero_dirty);
  const uint64_t writes = l2->backing_write_transactions();

  const uint64_t producer = submit_fence(0, 0, 0x11223344u);
  EXPECT_TRUE(soc_->sdma_queue_scheduler().wait_for_blocked_packet_for_test(
      process_id_, queue_id_, std::chrono::seconds(1)));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), 0u);
  EXPECT_EQ(target_[0], 0u);
  uint8_t byte = 0;
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x31);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, local.va, process_id_, kDirtyOffset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, zero_line, 0, 0));

  KfdPreparedProviderTestAccess::discard_dirty_l2_line(*l2, zero_line, 0);
  ASSERT_TRUE(soc_->sdma_queue_scheduler().synchronize_queue_for_test(process_id_, queue_id_));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), producer);
  EXPECT_EQ(target_[0], 0x11223344u);
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
}

TEST_P(KfdPreparedSdmaTest, StaleDirtyGenerationFaultsFenceBeforeEffect) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr uint32_t kDirtyOffset = 48;
  LocalAlias local;
  ASSERT_TRUE(create_local_alias(local));
  local.host[kDirtyOffset] = 0x31;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, local.va, process_id_,
                                                      local.cache_identity,
                                                      local.record.admission_generation + 1, dirty);
  const uint64_t writes = l2->backing_write_transactions();
  submit_fence(0, 0, 0x11223344u);
  EXPECT_FALSE(
      soc_->sdma_queue_scheduler().synchronize_host_queue_for_test(process_id_, queue_id_));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), 0u);
  EXPECT_EQ(target_[0], 0u);
  uint8_t byte = 0;
  ASSERT_EQ(read_backing_bytes(local.backing_fd, &byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(byte, 0x31);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, local.va, process_id_, kDirtyOffset));
  KfdPreparedProviderTestAccess::discard_dirty_l2_line(*l2, local.va, process_id_);
}

class KfdCuAtomicInstruction final : public rocjitsu::Instruction {
public:
  explicit KfdCuAtomicInstruction(std::unique_ptr<rocjitsu::DynamicInstState> state)
      : Instruction("global_atomic_add", nullptr) {
    flags_ |= rocjitsu::MEMORY_OP;
    set_amdgpu_operation(rocjitsu::amdgpu::Operation::GLOBAL_ATOMIC_ADD);
    set_amdgpu_memory(rocjitsu::amdgpu::MemoryAddressing::Global,
                      rocjitsu::amdgpu::MemoryKind::Atomic);
    set_data(std::move(state));
  }
};

TEST(KfdCuAtomicTest, VmidZeroAtomicSurvivesKfdFrontendTeardown) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  auto soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(soc, nullptr);
  {
    rocjitsu::SimulatedKfd driver(*soc);
    ASSERT_GE(driver.open(), 0);
  }

  auto *cp = soc->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  auto *wave = cu->dispatch_wf(0, 0, cu->sgpr_allocation_block_size(), 32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(0);
  wave->set_exec(1);

  constexpr uint64_t kAddress = 0x1000;
  constexpr uint32_t kInitial = 10;
  constexpr uint32_t kIncrement = 7;
  soc->memory()->write32(kAddress, kInitial);
  auto atomic = std::make_unique<rocjitsu::amdgpu::VectorMemState>(rocjitsu::amdgpu::GLOBAL_MEM);
  atomic->elem_size = sizeof(uint32_t);
  atomic->num_elems = 1;
  atomic->is_load = true;
  atomic->atomic_op = rocjitsu::amdgpu::AtomicOp::ADD;
  atomic->wf_size = wave->wf_size();
  atomic->exec_mask = 1;
  atomic->lane_mask = 1;
  atomic->per_lane_addr[0] = kAddress;
  atomic->dst_reg_base = wave->vgpr_alloc().base + 8;
  atomic->store_data.resize(atomic->wf_size * sizeof(uint32_t));
  std::memcpy(atomic->store_data.data(), &kIncrement, sizeof(kIncrement));

  EXPECT_EQ(rocjitsu::test::KfdCuAtomicTestAccess::route(
                *cu, std::make_unique<KfdCuAtomicInstruction>(std::move(atomic)), *wave),
            VmAccessOutcome::Complete);
  EXPECT_EQ(soc->memory()->read32(kAddress), kInitial + kIncrement);
}

TEST_P(KfdPreparedSdmaTest, CuVmidZeroAtomicRetainsKfdDirtyGrantBoundary) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  LocalAlias closed;
  ASSERT_TRUE(create_local_alias(closed));
  constexpr uint32_t kDirtyOffset = 48;
  closed.host[kDirtyOffset] = 0x31;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, closed.va, process_id_,
                                                      closed.cache_identity,
                                                      closed.record.admission_generation, dirty);

  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(closed.record, post, [] { return 0; }));
  struct ClosureGuard {
    std::function<void()> cleanup;
    ~ClosureGuard() {
      if (cleanup) {
        cleanup();
      }
    }
  } closure{[&] {
    if (!owner_queue.empty()) {
      owner_queue.back()();
    }
    (void)driver_->reopen_gpu_alias_ingress(closed.record);
  }};
  ASSERT_EQ(owner_queue.size(), 1u);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  auto *wave = cu->dispatch_wf(0, 0, cu->sgpr_allocation_block_size(), 32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(0);
  wave->set_exec(1);
  constexpr uint64_t kAddress = 0x1000;
  constexpr uint32_t kInitial = 10;
  constexpr uint32_t kIncrement = 7;
  soc_->memory()->write32(kAddress, kInitial);
  auto atomic = std::make_unique<rocjitsu::amdgpu::VectorMemState>(rocjitsu::amdgpu::GLOBAL_MEM);
  atomic->elem_size = sizeof(uint32_t);
  atomic->num_elems = 1;
  atomic->is_load = true;
  atomic->atomic_op = rocjitsu::amdgpu::AtomicOp::ADD;
  atomic->wf_size = wave->wf_size();
  atomic->exec_mask = 1;
  atomic->lane_mask = 1;
  atomic->per_lane_addr[0] = kAddress;
  atomic->dst_reg_base = wave->vgpr_alloc().base + 8;
  atomic->store_data.resize(atomic->wf_size * sizeof(uint32_t));
  std::memcpy(atomic->store_data.data(), &kIncrement, sizeof(kIncrement));

  EXPECT_EQ(rocjitsu::test::KfdCuAtomicTestAccess::route(
                *cu, std::make_unique<KfdCuAtomicInstruction>(std::move(atomic)), *wave),
            VmAccessOutcome::Complete);
  EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  EXPECT_EQ(soc_->memory()->read32(kAddress), kInitial);
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, closed.va, process_id_, kDirtyOffset));

  owner_queue.back()();
  owner_queue.clear();
  ASSERT_TRUE(driver_->reopen_gpu_alias_ingress(closed.record));
  closure.cleanup = {};
  rocjitsu::test::KfdCuAtomicTestAccess::retry(*cu);
  EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  EXPECT_EQ(soc_->memory()->read32(kAddress), kInitial + kIncrement);
  EXPECT_EQ(closed.host[kDirtyOffset], 0x9a);
}

TEST_P(KfdPreparedSdmaTest, CuAtomicRetriesClosedDirtyAliasBeforeAnyEffect) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  LocalAlias target;
  LocalAlias closed;
  ASSERT_TRUE(create_local_alias(target));
  ASSERT_TRUE(create_local_alias(closed));
  constexpr uint32_t kInitial = 10;
  constexpr uint32_t kIncrement = 7;
  constexpr uint32_t kSecondInitial = 20;
  constexpr uint32_t kSecondIncrement = 3;
  constexpr uint32_t kMscSiblingOffset = 32;
  constexpr uint32_t kSiblingOffset = 48;
  constexpr uint32_t kClosedOffset = 64;
  std::memcpy(target.host, &kInitial, sizeof(kInitial));
  std::memcpy(target.host + sizeof(uint32_t), &kSecondInitial, sizeof(kSecondInitial));
  target.host[kMscSiblingOffset] = 0x23;
  target.host[kSiblingOffset] = 0x31;
  closed.host[kClosedOffset] = 0x42;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array sibling_dirty{std::pair<uint32_t, uint8_t>{kSiblingOffset, 0x9a}};
  const std::array closed_dirty{std::pair<uint32_t, uint8_t>{kClosedOffset, 0xbc}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, target.va, process_id_, target.cache_identity, target.record.admission_generation,
      sibling_dirty);
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, closed.va, process_id_, closed.cache_identity, closed.record.admission_generation,
      closed_dirty);
  ASSERT_GT(soc_->num_iods(), 0u);
  auto *msc = soc_->iod(0)->msc();
  ASSERT_NE(msc, nullptr);
  std::array<uint8_t, rocjitsu::amdgpu::MemorySideCache::LINE_SIZE> msc_line{};
  std::copy_n(target.host, msc_line.size(), msc_line.begin());
  msc_line[kMscSiblingOffset] = 0x5e;
  KfdPreparedProviderTestAccess::store_dirty_msc_line(*msc, target.va, process_id_,
                                                      target.cache_identity,
                                                      target.record.admission_generation, msc_line);

  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  ASSERT_TRUE(driver_->close_gpu_alias_ingress(closed.record, post, [] { return 0; }));
  struct ClosureGuard {
    std::function<void()> cleanup;
    ~ClosureGuard() {
      if (cleanup) {
        cleanup();
      }
    }
  } closure{[&] {
    if (!owner_queue.empty()) {
      owner_queue.back()();
    }
    (void)driver_->reopen_gpu_alias_ingress(closed.record);
  }};
  ASSERT_EQ(owner_queue.size(), 1u);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  auto *wave = cu->dispatch_wf(0, 0, cu->sgpr_allocation_block_size(), 32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  const auto address_space = soc_->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(address_space);
  wave->set_address_space(*address_space);
  const auto ordinary_access = soc_->gpu_vm().snapshot(*address_space);
  const auto pinned_access = soc_->gpu_vm().snapshot_pinned(*address_space);
  ASSERT_TRUE(ordinary_access);
  ASSERT_TRUE(pinned_access);
  ASSERT_EQ(pinned_access->cache_namespace(), ordinary_access->cache_namespace());
  ASSERT_NE(pinned_access->cache_identity(), ordinary_access->cache_identity());
  wave->set_vm_access(
      util::IntrusiveSharedPtr<rocjitsu::amdgpu::GpuVmAccessSnapshot>::make(*pinned_access));
  wave->set_exec(3);
  auto atomic = std::make_unique<rocjitsu::amdgpu::VectorMemState>(rocjitsu::amdgpu::GLOBAL_MEM);
  atomic->elem_size = sizeof(uint32_t);
  atomic->num_elems = 1;
  atomic->is_load = true;
  atomic->atomic_op = rocjitsu::amdgpu::AtomicOp::ADD;
  atomic->wf_size = wave->wf_size();
  atomic->exec_mask = 3;
  atomic->lane_mask = 3;
  atomic->per_lane_addr[0] = target.va;
  atomic->per_lane_addr[1] = target.va + sizeof(uint32_t);
  atomic->dst_reg_base = wave->vgpr_alloc().base + 8;
  atomic->store_data.resize(atomic->wf_size * sizeof(uint32_t));
  std::memcpy(atomic->store_data.data(), &kIncrement, sizeof(kIncrement));
  std::memcpy(atomic->store_data.data() + sizeof(uint32_t), &kSecondIncrement,
              sizeof(kSecondIncrement));
  const uint64_t epoch = l2->coherence_domain()->current_epoch();
  const uint64_t writes = l2->backing_write_transactions();
  EXPECT_EQ(rocjitsu::test::KfdCuAtomicTestAccess::route(
                *cu, std::make_unique<KfdCuAtomicInstruction>(std::move(atomic)), *wave),
            VmAccessOutcome::Complete);
  EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::VM_RETRY);
  uint32_t observed = 0;
  std::memcpy(&observed, target.host, sizeof(observed));
  EXPECT_EQ(observed, kInitial);
  std::memcpy(&observed, target.host + sizeof(uint32_t), sizeof(observed));
  EXPECT_EQ(observed, kSecondInitial);
  EXPECT_EQ(target.host[kMscSiblingOffset], 0x23);
  EXPECT_EQ(target.host[kSiblingOffset], 0x31);
  EXPECT_EQ(closed.host[kClosedOffset], 0x42);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_EQ(l2->coherence_domain()->current_epoch(), epoch);
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, target.va, process_id_, kSiblingOffset));
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, closed.va, process_id_, kClosedOffset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_msc_line(*msc, target.va, process_id_));

  owner_queue.back()();
  owner_queue.clear();
  ASSERT_TRUE(driver_->reopen_gpu_alias_ingress(closed.record));
  closure.cleanup = {};
  rocjitsu::test::KfdCuAtomicTestAccess::retry(*cu);
  EXPECT_EQ(wave->state(), rocjitsu::amdgpu::WfState::RUNNING);
  EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + 8, 0), kInitial);
  EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base + 8, 1), kSecondInitial);
  std::memcpy(&observed, target.host, sizeof(observed));
  EXPECT_EQ(observed, kInitial + kIncrement);
  std::memcpy(&observed, target.host + sizeof(uint32_t), sizeof(observed));
  EXPECT_EQ(observed, kSecondInitial + kSecondIncrement);
  EXPECT_EQ(target.host[kMscSiblingOffset], 0x5e);
  EXPECT_EQ(target.host[kSiblingOffset], 0x9a);
  EXPECT_EQ(closed.host[kClosedOffset], 0xbc);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_msc_line(*msc, target.va, process_id_));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 4);
  EXPECT_EQ(l2->coherence_domain()->current_epoch(), epoch + 1);
}

TEST_P(KfdPreparedSdmaTest, CuAtomicRejectsStaleDirtyGenerationBeforeAnyEffect) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::VmAccessOutcome;
  LocalAlias target;
  ASSERT_TRUE(create_local_alias(target));
  constexpr uint32_t kInitial = 10;
  constexpr uint32_t kIncrement = 7;
  constexpr uint32_t kDirtyOffset = 48;
  std::memcpy(target.host, &kInitial, sizeof(kInitial));
  target.host[kDirtyOffset] = 0x31;
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, target.va, process_id_, target.cache_identity, target.record.admission_generation + 1,
      dirty);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  auto *wave = cu->dispatch_wf(0, 0, cu->sgpr_allocation_block_size(), 32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(process_id_);
  const auto address_space = soc_->gpu_vm().find_vmid(process_id_);
  ASSERT_TRUE(address_space);
  wave->set_address_space(*address_space);
  wave->set_exec(1);
  auto atomic = std::make_unique<rocjitsu::amdgpu::VectorMemState>(rocjitsu::amdgpu::GLOBAL_MEM);
  atomic->elem_size = sizeof(uint32_t);
  atomic->num_elems = 1;
  atomic->is_load = true;
  atomic->atomic_op = rocjitsu::amdgpu::AtomicOp::ADD;
  atomic->wf_size = wave->wf_size();
  atomic->exec_mask = 1;
  atomic->lane_mask = 1;
  atomic->per_lane_addr[0] = target.va;
  atomic->dst_reg_base = wave->vgpr_alloc().base + 8;
  atomic->store_data.resize(atomic->wf_size * sizeof(uint32_t));
  std::memcpy(atomic->store_data.data(), &kIncrement, sizeof(kIncrement));
  const uint64_t epoch = l2->coherence_domain()->current_epoch();
  const uint64_t writes = l2->backing_write_transactions();
  EXPECT_EQ(rocjitsu::test::KfdCuAtomicTestAccess::route(
                *cu, std::make_unique<KfdCuAtomicInstruction>(std::move(atomic)), *wave),
            VmAccessOutcome::Revoked);
  uint32_t observed = 0;
  std::memcpy(&observed, target.host, sizeof(observed));
  EXPECT_EQ(observed, kInitial);
  EXPECT_EQ(target.host[kDirtyOffset], 0x31);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_EQ(l2->coherence_domain()->current_epoch(), epoch);
  EXPECT_TRUE(
      KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, target.va, process_id_, kDirtyOffset));
  KfdPreparedProviderTestAccess::discard_dirty_l2_line(*l2, target.va, process_id_);
}

INSTANTIATE_TEST_SUITE_P(
    Architecture, KfdPreparedSdmaTest,
    ::testing::Values(KfdPreparedSdmaConfig{&CONFIG_PATH, kGpuId, "Gfx950"},
                      KfdPreparedSdmaConfig{&CDNA5_CONFIG_PATH, kCdna5GpuId, "Gfx1250"}),
    [](const ::testing::TestParamInfo<KfdPreparedSdmaConfig> &info) { return info.param.name; });

TEST_F(KfdIoctlTest, FixedSpecialMmapsAndAllocationMmapPreserveTrackedViews) {
  constexpr size_t kPage = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *allocation_view = driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                        static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(allocation_view, MAP_FAILED);
  *static_cast<uint32_t *>(allocation_view) = 0xabcdef01;

  const off_t events_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_EVENTS | rocjitsu::kfd_mmap_gpu_id(kGpuId));
  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kGpuId));
  EXPECT_EQ(driver_->mmap(allocation_view, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          events_offset),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(driver_->mmap(allocation_view, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          doorbell_offset),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(*static_cast<uint32_t *>(allocation_view), 0xabcdef01u);

  void *event_page =
      driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED, events_offset);
  ASSERT_NE(event_page, MAP_FAILED);
  EXPECT_TRUE(driver_->find_process(driver_->local_process_id())->event_state_.has_page());
  EXPECT_EQ(driver_->mmap(event_page, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(allocation.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_TRUE(driver_->find_process(driver_->local_process_id())->event_state_.has_page());
  EXPECT_EQ(*static_cast<uint32_t *>(allocation_view), 0xabcdef01u);

  EXPECT_EQ(driver_->munmap(event_page, kPage), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, FixedDoorbellMmapRejectsGemVaBeforeReplacingHostMapping) {
  constexpr size_t kPage = 4096;
  constexpr uint64_t kDrmFileId = 17;
  constexpr uint32_t kHostMarker = 0x12345678;
  constexpr uint32_t kGemMarker = 0x87654321;
  void *fixed = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(fixed, MAP_FAILED);
  *static_cast<uint32_t *>(fixed) = kHostMarker;
  alignas(4096) std::array<uint32_t, kPage / sizeof(uint32_t)> gem_backing{};
  gem_backing[0] = kGemMarker;
  const uint64_t gpu_va = reinterpret_cast<uint64_t>(fixed);
  {
    auto transaction = driver_->begin_gem_va_transaction();
    ASSERT_NE(transaction, nullptr);
    ASSERT_EQ(transaction->map(gpu_va, gem_backing.data(), kPage,
                               KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE,
                               false, kDrmFileId),
              0);
  }

  const off_t doorbell_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kGpuId));
  errno = 0;
  EXPECT_EQ(
      driver_->mmap(fixed, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, doorbell_offset),
      MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  unsigned char residency = 0;
  ASSERT_EQ(::mincore(fixed, kPage, &residency), 0)
      << "rejected MAP_FIXED must retain the original host mapping";
  EXPECT_EQ(*static_cast<uint32_t *>(fixed), kHostMarker);

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page = process->page_table_.find(gpu_va >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    ASSERT_FALSE(page->second.host_extents.empty());
    const auto &extent = page->second.host_extents.front();
    EXPECT_EQ(extent.host_ptr, reinterpret_cast<uint8_t *>(gem_backing.data()));
    EXPECT_EQ(extent.va_owner.kind, rocjitsu::KfdProcess::VaOwnerKind::Gem);
    EXPECT_EQ(extent.va_owner.identity, kDrmFileId);
    EXPECT_EQ(*gem_backing.data(), kGemMarker);
  }

  {
    auto transaction = driver_->begin_gem_va_transaction();
    ASSERT_NE(transaction, nullptr);
    EXPECT_TRUE(transaction->unmap(gpu_va, kPage, kDrmFileId));
  }
  EXPECT_EQ(::munmap(fixed, kPage), 0);
}

// Both compute formats share queue ownership; a native PM4 queue stays on one XCD.
TEST_F(KfdIoctlTest, CreateQueueAcceptsPm4ComputeAndRejectsUnknownTypes) {
  const uint32_t num_xcds = soc_->num_xcds();
  ASSERT_GT(num_xcds, 1u);

  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};

  auto registered_on_all_xcds = [&]() {
    size_t total = 0;
    for (uint32_t xi = 0; xi < num_xcds; ++xi) {
      total += soc_->xcd(xi)->command_processor()->registered_queue_count_for_test();
    }
    return total;
  };

  ASSERT_EQ(registered_on_all_xcds(), 0u);
  kfd_ioctl_create_queue_args pm4{};
  pm4.gpu_id = kGpuId;
  pm4.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  pm4.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  pm4.ring_size = static_cast<uint32_t>(ring.size());
  pm4.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  pm4.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  pm4.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &pm4), 0);
  EXPECT_EQ(registered_on_all_xcds(), 1u);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = pm4.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(registered_on_all_xcds(), 0u);

  // PM4 target placement is initial queue configuration, separate from decoding.
  ASSERT_GT(num_xcds, 2u);
  pm4.queue_percentage = 100 | (2u << 8);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &pm4), 0);
  EXPECT_EQ(soc_->xcd(2)->command_processor()->registered_queue_count_for_test(), 1u);
  EXPECT_EQ(soc_->xcd(0)->command_processor()->registered_queue_count_for_test(), 0u);
  destroy.queue_id = pm4.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(registered_on_all_xcds(), 0u);
  pm4.queue_percentage = 100 | (num_xcds << 8);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &pm4), -EINVAL);

  pm4.queue_percentage = (2u << 8) | 101;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &pm4), -EINVAL);
  pm4.queue_percentage = 2u << 8;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &pm4), 0);
  auto *owner = soc_->xcd(2)->command_processor();
  EXPECT_TRUE(owner->queue_runtime_suspended_for_test(pm4.queue_id, driver_->local_process_id()));
  kfd_ioctl_update_queue_args update{};
  update.queue_id = pm4.queue_id;
  update.ring_base_address = pm4.ring_base_address;
  update.ring_size = pm4.ring_size;
  update.queue_percentage = (2u << 8) | 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  EXPECT_FALSE(owner->queue_runtime_suspended_for_test(pm4.queue_id, driver_->local_process_id()));
  update.queue_percentage = 2u << 8;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  EXPECT_TRUE(owner->queue_runtime_suspended_for_test(pm4.queue_id, driver_->local_process_id()));
  update.queue_percentage = (2u << 8) | 101;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);
  update.queue_percentage = (num_xcds << 8) | 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);
  update.queue_percentage = (1u << 8) | 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EOPNOTSUPP);
  EXPECT_TRUE(owner->queue_runtime_suspended_for_test(pm4.queue_id, driver_->local_process_id()));
  destroy.queue_id = pm4.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(registered_on_all_xcds(), 0u);

  kfd_ioctl_create_queue_args unknown{};
  unknown.gpu_id = kGpuId;
  unknown.queue_type = KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID + 1;
  unknown.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  unknown.ring_size = static_cast<uint32_t>(ring.size());
  unknown.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  unknown.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  unknown.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &unknown), -ENOTSUP);
  EXPECT_EQ(registered_on_all_xcds(), 0u);
}

TEST_P(KfdNativePm4Test, QueueAdmissionIsIndependentOfDiscoveryMetadata) {
  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(8) std::array<uint64_t, 2> pointers{};
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = GetParam().gpu_id;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers[1]);
  queue.queue_percentage = 100;

  auto device = loaded_.device;
  device.ip_versions.clear();
  driver_->setup_topology(device, 1);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);

  device.ip_versions = loaded_.device.ip_versions;
  device.gfx_target_version = 110002; // Discovery does not govern queue admission.
  driver_->setup_topology(device, 1);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(soc_->queue_registry().active_queues(), 0u);
}

// Replication makes every CP hold a host-accessible queue, so "does this CP have
// a KFD queue" stops answering "does this CP have a queue of its own". Two
// queues land on different XCDs, and destroying the first leaves the second's
// replica behind on the XCD that owned it. That CP must then be back to owning
// nothing: a predicate that counted the leftover replica would keep its doorbell
// monitor alive for a ring it never reads, and would let the queue be reported
// idle from more than one CP.
TEST_F(KfdIoctlTest, DestroyingOneOwnerLeavesTheOtherQueueUnaffected) {
  const uint32_t num_xcds = soc_->num_xcds();
  ASSERT_GT(num_xcds, 1u);

  alignas(4096) std::array<std::byte, 8192> ring_a{};
  alignas(4096) std::array<std::byte, 8192> ring_b{};
  alignas(64) std::array<uint64_t, 8> ptrs_a{};
  alignas(64) std::array<uint64_t, 8> ptrs_b{};

  auto create = [&](std::array<std::byte, 8192> &ring, std::array<uint64_t, 8> &ptrs) {
    kfd_ioctl_create_queue_args args{};
    args.gpu_id = kGpuId;
    args.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    args.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
    args.ring_size = static_cast<uint32_t>(ring.size());
    args.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
    args.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
    args.queue_percentage = 100;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args), 0);
    return args.queue_id;
  };

  // Find the CP that owns a queue: exactly one polls, the rest hold replicas.
  auto owning_cp = [&]() -> rocjitsu::amdgpu::CommandProcessor * {
    rocjitsu::amdgpu::CommandProcessor *found = nullptr;
    for (uint32_t xi = 0; xi < num_xcds; ++xi) {
      auto *cp = soc_->xcd(xi)->command_processor();
      if (cp->polled_kfd_queue_count_for_test() > 0) {
        EXPECT_EQ(found, nullptr) << "more than one CP claims to own a queue";
        found = cp;
      }
    }
    return found;
  };

  const uint32_t queue_a = create(ring_a, ptrs_a);
  auto *cp_a = owning_cp();
  ASSERT_NE(cp_a, nullptr);

  create(ring_b, ptrs_b);
  // Both queues are replicated everywhere, so every CP now holds two entries --
  // but only two CPs own one, and the rest own none. That gap between holding a
  // queue and owning one is the whole point.
  size_t total_owned = 0;
  for (uint32_t xi = 0; xi < num_xcds; ++xi) {
    auto *cp = soc_->xcd(xi)->command_processor();
    EXPECT_EQ(cp->registered_queue_count_for_test(), 2u) << "xcd" << xi;
    EXPECT_LE(cp->polled_kfd_queue_count_for_test(), 1u) << "xcd" << xi;
    total_owned += cp->polled_kfd_queue_count_for_test();
  }
  EXPECT_EQ(total_owned, 2u) << "each queue is owned by exactly one XCD";
  EXPECT_EQ(cp_a->polled_kfd_queue_count_for_test(), 1u) << "the first queue's owner still owns it";

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue_a;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);

  // The first queue's owner still holds the second queue's replica, so it still
  // has a KFD queue -- but it no longer owns one, which is what its doorbell
  // monitor and the idle walk must key off.
  EXPECT_EQ(cp_a->registered_queue_count_for_test(), 1u) << "the peer's replica is still here";
  EXPECT_EQ(cp_a->polled_kfd_queue_count_for_test(), 0u)
      << "a leftover replica is not a queue of its own";

  // ...and the surviving queue is still owned by exactly one CP, a different one.
  auto *cp_b = owning_cp();
  ASSERT_NE(cp_b, nullptr);
  EXPECT_NE(cp_b, cp_a);

  // The census above is necessary but not sufficient: it would still pass if the
  // monitor kept keying off "has a KFD queue". Observe the behavior the owner-only
  // predicate exists for. cp_a polls a ring it no longer owns unless its monitor
  // retires, while cp_b must keep polling for the queue it does own.
  auto wait_for_monitor = [](rocjitsu::amdgpu::CommandProcessor *cp, bool expected) {
    // The monitor retires on its own cadence; allow generous slack for CI load.
    for (int i = 0; i < 2000 && cp->doorbell_monitor_running_for_test() != expected; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return cp->doorbell_monitor_running_for_test();
  };
  EXPECT_FALSE(wait_for_monitor(cp_a, false))
      << "a CP left holding only a replica must not keep a monitor for a ring it never reads";
  EXPECT_TRUE(cp_b->doorbell_monitor_running_for_test())
      << "the surviving queue's owner must still poll its own ring";
}

// A CP that owns one queue may also hold another queue's fan-out replica. The
// monitor must count and poll only the queue it owns; replicas consume dispatch
// shards pushed by their owner and never inspect the shared ring themselves.
// Queue placement is by process-local ordinal, so process B's second queue lands
// on a different XCD than process A's first and creates the mixed shape here.
TEST_F(KfdIoctlTest, ActiveOwnerDoesNotPollFanoutReplicas) {
  const uint32_t num_xcds = soc_->num_xcds();
  ASSERT_GT(num_xcds, 1u);

  // Extra processes on the fixture's own driver, which already has a topology;
  // a freshly constructed SimulatedKfd would not know this GPU.
  const uint32_t pid_a = driver_->open_process();
  const uint32_t pid_b = driver_->open_process();
  ASSERT_NE(pid_a, 0u);
  ASSERT_NE(pid_b, pid_a);

  alignas(4096) std::array<std::byte, 32768> rings{};
  alignas(64) std::array<uint64_t, 32> ptrs{};

  auto create = [&](uint32_t pid, size_t slot) {
    kfd_ioctl_create_queue_args args{};
    args.gpu_id = kGpuId;
    args.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    args.ring_base_address = reinterpret_cast<uint64_t>(rings.data() + slot * 8192);
    args.ring_size = 8192;
    args.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[slot * 4]);
    args.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[slot * 4 + 1]);
    args.queue_percentage = 100;
    EXPECT_EQ(driver_->ioctl(pid, AMDKFD_IOC_CREATE_QUEUE, &args), 0);
    return args.queue_id;
  };

  auto *owner_of_a = soc_->xcd(0)->command_processor();
  auto *owner_of_b2 = soc_->xcd(1)->command_processor();
  ASSERT_NE(owner_of_a, owner_of_b2);

  // Closing both processes stops their queue monitors before fixture teardown.
  struct ObserverGuard {
    rocjitsu::SimulatedKfd *driver;
    uint32_t pid_a;
    uint32_t pid_b;
    ~ObserverGuard() {
      driver->close(pid_a);
      driver->close(pid_b);
    }
  } observer_guard{driver_, pid_a, pid_b};

  // A's only queue takes ordinal 0; B's queues take ordinals 0 and 1, so B's
  // second one is owned by a different XCD than A's.
  create(pid_a, 0);
  create(pid_b, 1);
  create(pid_b, 2);

  // owner_of_b2 must be running a monitor of its own -- otherwise its idle sweep
  // never executes and this test cannot see the walk at all.
  ASSERT_GT(owner_of_b2->polled_kfd_queue_count_for_test(), 0u);
  ASSERT_GT(owner_of_b2->registered_queue_count_for_test(),
            owner_of_b2->polled_kfd_queue_count_for_test())
      << "the XCD under test must also hold a replica it does not own";
  EXPECT_EQ(owner_of_a->polled_kfd_queue_count_for_test(), 2u)
      << "the first XCD owns one queue from each process";
  EXPECT_EQ(owner_of_b2->polled_kfd_queue_count_for_test(), 1u)
      << "the second XCD owns only process B's second queue";

  // The observers below are installed only on the two owners, so a replica-only
  // XCD that started a monitor of its own would run the same idle sweep and report
  // queues it does not own without this test ever seeing it. Pin that directly:
  // holding replicas must not make a CP polled, and must not start a monitor.
  for (uint32_t xi = 0; xi < soc_->num_xcds(); ++xi) {
    auto *cp = soc_->xcd(xi)->command_processor();
    if (cp == owner_of_a || cp == owner_of_b2) {
      continue;
    }
    EXPECT_GT(cp->registered_queue_count_for_test(), 0u)
        << "xcd" << xi << " should hold replicas of the fanned-out queues";
    EXPECT_EQ(cp->polled_kfd_queue_count_for_test(), 0u)
        << "xcd" << xi << " owns no queue of its own and must poll nothing";
    EXPECT_FALSE(cp->doorbell_monitor_running_for_test())
        << "xcd" << xi << " started a doorbell monitor for replicas alone";
  }

  EXPECT_TRUE(owner_of_a->doorbell_monitor_running_for_test());
  EXPECT_TRUE(owner_of_b2->doorbell_monitor_running_for_test());
}

TEST_F(KfdIoctlCdna5Test, SdmaInterruptRequiresMarkedMailbox) {
  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(64) std::array<uint64_t, 2> cursors{};
  const uint32_t process_id = driver_->local_process_id();
  std::array<kfd_ioctl_create_event_args, 2> events{};
  for (auto &event : events) {
    event.event_type = KFD_IOC_EVENT_SIGNAL;
    event.auto_reset = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
  }
  void *page = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(events[0].event_page_offset));
  ASSERT_NE(page, MAP_FAILED);
  auto *mailboxes = static_cast<uint64_t *>(page);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kCdna5GpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&cursors[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&cursors[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);

  size_t count = 0;
  for (uint32_t context : {0u, events[0].event_id, uint32_t{KFD_SIGNAL_EVENT_LIMIT}}) {
    for (uint32_t marked : {0u, 1u, 2u}) {
      SCOPED_TRACE(::testing::Message() << context << ':' << marked);
      for (size_t index = 0; index < events.size(); ++index) {
        std::atomic_ref<uint64_t>(mailboxes[events[index].event_slot_index])
            .store(marked == index + 1 ? events[index].event_id : UINT64_MAX,
                   std::memory_order_release);
      }
      ring[count++] = 6; // SDMA_OP_TRAP; GC 12.1 still requires its mailbox.
      ring[count++] = context;
      const uint64_t bytes = count * sizeof(uint32_t);
      std::atomic_ref<uint64_t>(cursors[1]).store(bytes, std::memory_order_release);
      std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
          .store(bytes, std::memory_order_release);
      ASSERT_TRUE(
          soc_->sdma_queue_scheduler().synchronize_host_queue_for_test(process_id, queue.queue_id));
      EXPECT_EQ(std::atomic_ref<uint64_t>(cursors[0]).load(std::memory_order_acquire), bytes);
      for (size_t index = 0; index < events.size(); ++index) {
        kfd_event_data event{};
        event.event_id = events[index].event_id;
        kfd_ioctl_wait_events_args wait{};
        wait.events_ptr = reinterpret_cast<uint64_t>(&event);
        wait.num_events = 1;
        ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
        EXPECT_EQ(wait.wait_result,
                  marked == index + 1 ? KFD_IOC_WAIT_RESULT_COMPLETE : KFD_IOC_WAIT_RESULT_TIMEOUT);
      }
    }
  }
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  for (const auto &event : events) {
    kfd_ioctl_destroy_event_args destroy_event{};
    destroy_event.event_id = event.event_id;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_EVENT, &destroy_event), 0);
  }
  EXPECT_EQ(driver_->munmap(process_id, doorbell, 4096), 0);
  EXPECT_EQ(driver_->munmap(process_id, page, 4096), 0);
}

// SDMA raises no interrupt for a GPU-only signal (event id zero), so the
// simulated KFD must wake sleeping host signal waits from the decrement itself.
TEST_F(KfdIoctlCdna5Test, SdmaGpuOnlySignalDecrementWakesHostSignalWaits) {
  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(64) std::array<uint64_t, 2> cursors{};
  // AMD signal layout: value, event mailbox pointer, event id.
  struct alignas(4096) SignalPage {
    std::array<uint64_t, 3> signal{2, 0, 0};
  } page;
  std::array<uint64_t, 3> &signal = page.signal;
  const uint32_t process_id = driver_->local_process_id();
  const std::shared_ptr<rocjitsu::KfdProcess> process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  process->map_pages(reinterpret_cast<uint64_t>(&page), &page, sizeof(page));
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kCdna5GpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&cursors[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&cursors[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);

  const uint64_t address = reinterpret_cast<uint64_t>(&signal[0]);
  // SDMA_OP_ATOMIC with a 64-bit add of -1: the runtime's signal decrement.
  const std::array<uint32_t, 8> decrement = {10u | (47u << 25),
                                             uint32_t(address),
                                             uint32_t(address >> 32),
                                             UINT32_MAX,
                                             UINT32_MAX,
                                             0,
                                             0,
                                             0};
  std::copy(decrement.begin(), decrement.end(), ring.begin());
  const uint32_t notifications_before = rocjitsu::HostSignalWaitNotifier::instance().generation();
  const uint64_t bytes = decrement.size() * sizeof(uint32_t);
  std::atomic_ref<uint64_t>(cursors[1]).store(bytes, std::memory_order_release);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
      .store(bytes, std::memory_order_release);
  ASSERT_TRUE(
      soc_->sdma_queue_scheduler().synchronize_host_queue_for_test(process_id, queue.queue_id));
  EXPECT_EQ(std::atomic_ref<uint64_t>(cursors[0]).load(std::memory_order_acquire), bytes);
  EXPECT_EQ(std::atomic_ref<uint64_t>(signal[0]).load(std::memory_order_acquire), 1u);
  EXPECT_NE(rocjitsu::HostSignalWaitNotifier::instance().generation(), notifications_before);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver_->munmap(process_id, doorbell, 4096), 0);
}

TEST_F(KfdIoctlCdna5Test, Pm4InterruptSignalsAnUnmarkedNamedEvent) {
  struct alignas(4096) Storage {
    // ROCr queue descriptor, including the producer and retirement indices.
    amd_queue_v2_t descriptor{};
    // One vendor packet carries the PM4 indirect buffer through the AQL queue.
    alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
    // First-XCD command stream; the other replicas skip its effects.
    std::array<uint32_t, 64> commands{};
    // Unsatisfied successor predicate that keeps the IB active.
    uint32_t gate = 0;
    // WRITE_DATA confirms that the preceding interrupt has been delivered.
    uint32_t stage = 0;
  } storage;
  auto &descriptor = storage.descriptor;
  auto &ring = storage.ring;
  for (auto &packet : ring) {
    packet.header = HSA_PACKET_TYPE_INVALID;
  }
  descriptor.hsa_queue.base_address = ring.data();
  descriptor.hsa_queue.size = ring.size();
  descriptor.hsa_queue.type = HSA_QUEUE_TYPE_MULTI;
  descriptor.hsa_queue.features = HSA_QUEUE_FEATURE_KERNEL_DISPATCH;
  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto packet_route =
      rocjitsu::amdgpu::KfdInterruptTestAccess::isolate_cp_packet_interrupts(*driver_, kCdna5GpuId);
  ASSERT_TRUE(packet_route);
  process->map_pages(reinterpret_cast<uint64_t>(&storage), &storage, sizeof(storage));
  const uint64_t gate = reinterpret_cast<uint64_t>(&storage.gate);
  const uint64_t stage = reinterpret_cast<uint64_t>(&storage.stage);
  std::array<kfd_ioctl_create_event_args, 2> events{};
  for (auto &event : events) {
    event.event_type = KFD_IOC_EVENT_SIGNAL;
    event.auto_reset = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
  }
  void *page = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(events[0].event_page_offset));
  ASSERT_NE(page, MAP_FAILED);
  auto *mailboxes = static_cast<uint64_t *>(page);
  std::atomic_ref<uint64_t>(mailboxes[events[1].event_slot_index])
      .store(events[1].event_id, std::memory_order_release);
  const std::array commands{0xc0002300u, (1u << 24) | 20u,
                            // Interrupt-only RELEASE_MEM names A without writing either mailbox.
                            0xc0064900u, 0u, 1u << 24, 0u, 0u, 0u, 0u, events[0].event_id,
                            0xc0033700u, 0x100u, uint32_t(stage), uint32_t(stage >> 32), 1u,
                            0xc0053c00u, 0x13u, uint32_t(gate), uint32_t(gate >> 32), 1u,
                            UINT32_MAX, 4u};
  std::copy(commands.begin(), commands.end(), storage.commands.begin());
  ring[0] = rocjitsu::test::make_pm4_ib_packet(reinterpret_cast<uint64_t>(storage.commands.data()),
                                               commands.size());
  const uint32_t notifications_before = rocjitsu::HostSignalWaitNotifier::instance().generation();
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kCdna5GpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&descriptor.read_dispatch_id);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&descriptor.write_dispatch_id);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);
  std::atomic_ref<uint64_t>(const_cast<uint64_t &>(descriptor.write_dispatch_id))
      .store(1, std::memory_order_release);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell)).store(0, std::memory_order_release);
  auto *cp = soc_->xcd(0)->command_processor();
  // PM4 byte copies do not provide ordered host accesses. The existing queue
  // lock serializes this observation with packet processing.
  bool ready = false;
  while (!ready) {
    cp->with_queue_lock_for_test([&] { ready = storage.stage == 1; });
    if (!ready) {
      (void)engine_->step();
      std::this_thread::yield();
    }
  }
  // Every command processor interrupt also wakes sleeping host signal waits.
  EXPECT_NE(rocjitsu::HostSignalWaitNotifier::instance().generation(), notifications_before);
  for (size_t index = 0; index < events.size(); ++index) {
    kfd_event_data event{};
    event.event_id = events[index].event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&event);
    wait.num_events = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    EXPECT_EQ(wait.wait_result,
              index == 0 ? KFD_IOC_WAIT_RESULT_COMPLETE : KFD_IOC_WAIT_RESULT_TIMEOUT);
  }
  EXPECT_EQ(mailboxes[events[0].event_slot_index], UINT64_MAX);
  EXPECT_EQ(mailboxes[events[1].event_slot_index], events[1].event_id);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  for (const auto &event : events) {
    kfd_ioctl_destroy_event_args destroy_event{};
    destroy_event.event_id = event.event_id;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_EVENT, &destroy_event), 0);
  }
  EXPECT_EQ(driver_->munmap(process_id, doorbell, 4096), 0);
  EXPECT_EQ(driver_->munmap(process_id, page, 4096), 0);
}

TEST_F(KfdIoctlCdna5Test, SdmaCreateNormalizesSmallRingsAndRejectsNonPowersOfTwo) {
  alignas(4096) std::array<std::byte, 4096> ring{};
  alignas(4096) std::array<std::byte, 4096> replacement_ring{};
  alignas(uint64_t) uint64_t read_pointer = 0;
  alignas(uint64_t) uint64_t write_pointer = 0;

  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = 0;
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  EXPECT_EQ(create.ring_size, 1024u);
  EXPECT_EQ(soc_->sdma_queue_scheduler().active_queues(), 1u);

  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = reinterpret_cast<uint64_t>(replacement_ring.data());
  update.ring_size = 0;
  update.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  EXPECT_EQ(update.ring_size, 0u)
      << "UPDATE_QUEUE is write-only, so internal normalization must not alter caller storage";

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);

  create = {};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = 1536;
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), -EINVAL);
  EXPECT_EQ(soc_->sdma_queue_scheduler().active_queues(), 0u);

  create.ring_size = 512;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  EXPECT_EQ(create.ring_size, 1024u);
  destroy.queue_id = create.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
}

TEST_F(KfdIoctlCdna5Test, BusySdmaUpdatePreservesPublishedRingGeometry) {
  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset =
      static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(kCdna5GpuId));
  void *doorbell_page = driver_->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE,
                                      MAP_SHARED, doorbell_mmap_offset);
  ASSERT_NE(doorbell_page, MAP_FAILED);

  alignas(4096) std::array<uint32_t, 1024> ring{};
  alignas(4096) std::array<uint32_t, 256> replacement_ring{};
  alignas(uint64_t) uint64_t read_pointer = 0;
  alignas(uint64_t) uint64_t write_pointer = 0;
  constexpr std::size_t kMarkerIndex = 128;
  constexpr std::size_t kPollIndex = 130;
  constexpr uint32_t kMarkerValue = 0x1234abcdu;
  const uint64_t marker_address = reinterpret_cast<uint64_t>(&ring[kMarkerIndex]);
  const uint64_t poll_address = reinterpret_cast<uint64_t>(&ring[kPollIndex]);
  const std::array<uint32_t, 13> packets = {
      11u,
      static_cast<uint32_t>(marker_address),
      static_cast<uint32_t>(marker_address >> 32),
      kMarkerValue,
      3u,
      8u | (5u << 8) | (3u << 28),
      static_cast<uint32_t>(poll_address),
      static_cast<uint32_t>(poll_address >> 32),
      1u,
      0u,
      UINT32_MAX,
      UINT32_MAX,
      0u,
  };
  std::ranges::copy(packets, ring.begin());

  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(sizeof(ring));
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<std::byte *>(doorbell_page) +
                                                create.doorbell_offset % doorbell_page_size);
  std::atomic_ref<uint64_t>(*doorbell).store(sizeof(packets), std::memory_order_release);
  ASSERT_TRUE(soc_->sdma_queue_scheduler().wait_for_blocked_packet_for_test(
      driver_->local_process_id(), create.queue_id, std::chrono::seconds(1)));

  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = reinterpret_cast<uint64_t>(replacement_ring.data());
  update.ring_size = static_cast<uint32_t>(sizeof(replacement_ring));
  update.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EBUSY);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_queue_snapshot_entry entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  ASSERT_EQ(entry.queue_id, create.queue_id);
  EXPECT_EQ(entry.ring_base_address, reinterpret_cast<uint64_t>(ring.data()));
  EXPECT_EQ(entry.ring_size, sizeof(ring));

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(ring[kMarkerIndex], kMarkerValue);
}

TEST_F(KfdIoctlCdna5Test, ZeroRingSizeNormalizesAndNullBaseSuspendsAql) {
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kKernelAddress = 0x10000;
  alignas(4096) std::array<uint8_t, 4096> code{};
  kernel_descriptor_t descriptor{};
  descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
  std::memcpy(code.data(), &descriptor, sizeof(descriptor));
  util::FailureOr<uint32_t> maybe_s_endpgm_2 = rocjitsu::build_s_endpgm(soc_->arch());
  ASSERT_TRUE(maybe_s_endpgm_2.succeeded());
  const uint32_t endpgm = maybe_s_endpgm_2.value();
  std::memcpy(code.data() + sizeof(descriptor), &endpgm, sizeof(endpgm));
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code.data(), code.size());

  alignas(4096) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(create.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  const auto dispatched = [&] {
    uint64_t total = 0;
    soc_->for_each_cp(
        [&](rocjitsu::amdgpu::CommandProcessor *cp) { total += cp->dispatched_workgroups(); });
    return total;
  };
  for (const auto &[base, size, percentage] :
       {std::tuple<uint64_t, uint32_t, uint32_t>{0, 0, 100},
        std::tuple<uint64_t, uint32_t, uint32_t>{0, 8192, 0},
        std::tuple<uint64_t, uint32_t, uint32_t>{create.ring_base_address, 0, 100}}) {
    SCOPED_TRACE(::testing::Message() << base << ":" << size << ":" << percentage);
    kfd_ioctl_update_queue_args update{};
    update.queue_id = create.queue_id;
    update.ring_base_address = base;
    update.ring_size = size;
    update.queue_percentage = percentage;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);

    kfd_queue_snapshot_entry entry{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot.pid = static_cast<uint32_t>(getpid());
    snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
    snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
    snapshot.queue_snapshot.num_queues = 1;
    snapshot.queue_snapshot.entry_size = sizeof(entry);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
    ASSERT_EQ(entry.queue_id, create.queue_id);
    EXPECT_EQ(entry.ring_base_address, base);
    EXPECT_EQ(entry.ring_size, size == 0 ? 1024u : size);
    EXPECT_EQ(update.ring_size, size);

    const uint64_t slot = __atomic_load_n(&queue_descriptor.write_dispatch_id, __ATOMIC_ACQUIRE);
    auto &packet = ring[slot];
    packet.setup = 1;
    packet.workgroup_size_x = 64;
    packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.grid_size_x = 64;
    packet.grid_size_y = packet.grid_size_z = 1;
    packet.kernel_object = kKernelAddress;
    std::atomic_ref<uint16_t>(packet.header)
        .store(HSA_PACKET_TYPE_KERNEL_DISPATCH, std::memory_order_release);
    const uint64_t prior_dispatches = dispatched();
    __atomic_store_n(&queue_descriptor.write_dispatch_id, slot + 1, __ATOMIC_RELEASE);
    std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
        .store(slot, std::memory_order_release);
    const bool active = base != 0 && percentage != 0;
    for (unsigned step = 0; step < (active ? 2000u : 200u); ++step) {
      (void)engine_->step();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
      if (active &&
          __atomic_load_n(&queue_descriptor.read_dispatch_id, __ATOMIC_ACQUIRE) == slot + 1) {
        break;
      }
    }
    EXPECT_EQ(__atomic_load_n(&queue_descriptor.read_dispatch_id, __ATOMIC_ACQUIRE),
              slot + (active ? 1 : 0));
    EXPECT_EQ(dispatched(), prior_dispatches + (active ? 1 : 0));

    update.ring_base_address = create.ring_base_address;
    update.ring_size = create.ring_size;
    update.queue_percentage = 100;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
    for (unsigned step = 0; step < 2000 && __atomic_load_n(&queue_descriptor.read_dispatch_id,
                                                           __ATOMIC_ACQUIRE) != slot + 1;
         ++step) {
      (void)engine_->step();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    EXPECT_EQ(__atomic_load_n(&queue_descriptor.read_dispatch_id, __ATOMIC_ACQUIRE), slot + 1);
    EXPECT_EQ(dispatched(), prior_dispatches + 1);
  }

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  process->unmap_pages(kKernelAddress, code.size());
  process->unmap_pages(reinterpret_cast<uint64_t>(&queue_descriptor), sizeof(queue_descriptor));
}

enum class ScratchNotificationFault { MissingSignal, StatusStore, MailboxStore };

class KfdScratchNotificationFaultTest
    : public KfdIoctlCdna5Test,
      public ::testing::WithParamInterface<ScratchNotificationFault> {};

TEST_P(KfdScratchNotificationFaultTest, DestroyReturnsEioAndReleasesDoorbell) {
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kKernelAddress = 0x10000;
  constexpr uint64_t kSignalAddress = 0x20000;
  // The GPU VM rejects this address before attempting host passthrough.
  constexpr uint64_t kUnmappedAddress = 0x800000000000ULL;
  constexpr uint32_t kPrivateBytes = 288;
  const uint32_t pid = driver_->local_process_id();
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);

  alignas(4096) std::array<uint8_t, 4096> code{};
  kernel_descriptor_t descriptor{};
  descriptor.private_segment_fixed_size = kPrivateBytes;
  descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
  std::memcpy(code.data(), &descriptor, sizeof(descriptor));
  process->map_pages(kKernelAddress, code.data(), code.size());

  // The scratch status can be written, but its mailbox points to an unmapped page.
  alignas(4096) std::array<uint64_t, 8> signal{};
  signal[2] = kUnmappedAddress;
  process->map_pages(kSignalAddress, signal.data(), sizeof(signal));

  alignas(4096) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  if (GetParam() == ScratchNotificationFault::StatusStore) {
    queue_descriptor.queue_inactive_signal.handle = kUnmappedAddress;
  } else if (GetParam() == ScratchNotificationFault::MailboxStore) {
    queue_descriptor.queue_inactive_signal.handle = kSignalAddress;
  }
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  const uint64_t doorbell_offset = create.doorbell_offset;
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);

  auto &packet = ring.front();
  packet.setup = 1;
  packet.workgroup_size_x = packet.grid_size_x = 64;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.grid_size_y = packet.grid_size_z = 1;
  packet.private_segment_size = kPrivateBytes;
  packet.kernel_object = kKernelAddress;
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  __atomic_store_n(&queue_descriptor.write_dispatch_id, 1, __ATOMIC_RELEASE);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell)).store(1, std::memory_order_release);

  const auto faulted = [&] {
    bool found = false;
    soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
      found |= cp->queue_faulted_for_test(create.queue_id, pid);
    });
    return found;
  };
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!faulted() && std::chrono::steady_clock::now() < deadline) {
    (void)engine_->step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ASSERT_TRUE(faulted());
  EXPECT_EQ(__atomic_load_n(&queue_descriptor.read_dispatch_id, __ATOMIC_ACQUIRE), 0u);
  if (GetParam() == ScratchNotificationFault::MailboxStore) {
    EXPECT_NE(signal[1], 0u);
  }

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), -EIO);
  EXPECT_EQ(soc_->queue_registry().active_queues(), 0u);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), -EINVAL);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  EXPECT_EQ(create.doorbell_offset, doorbell_offset);
  destroy.queue_id = create.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
}

INSTANTIATE_TEST_SUITE_P(ScratchNotification, KfdScratchNotificationFaultTest,
                         ::testing::Values(ScratchNotificationFault::MissingSignal,
                                           ScratchNotificationFault::StatusStore,
                                           ScratchNotificationFault::MailboxStore),
                         [](const ::testing::TestParamInfo<ScratchNotificationFault> &test) {
                           switch (test.param) {
                           case ScratchNotificationFault::MissingSignal:
                             return "MissingSignal";
                           case ScratchNotificationFault::StatusStore:
                             return "StatusStore";
                           case ScratchNotificationFault::MailboxStore:
                             return "MailboxStore";
                           }
                           return "";
                         });

TEST_F(KfdIoctlCdna5Test, UpdateQueueValidatesRingAndRejectsMissingQueue) {
  kfd_ioctl_update_queue_args update{};
  update.queue_id = 0xdeadbeef;
  update.ring_base_address = 0x1000;
  update.ring_size = 1536;
  update.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EINVAL);

  update.ring_size = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), -EFAULT);
  EXPECT_EQ(update.ring_size, 0u)
      << "UPDATE_QUEUE is write-only, so internal normalization must not alter caller storage";
}

enum class GwsFailureKind { SemaphoreTimeout, UninitializedBarrier };

class KfdGwsFailureTest : public KfdIoctlTest,
                          public ::testing::WithParamInterface<GwsFailureKind> {
protected:
  void SetUp() override { SetUpWithConfig(CDNA2_CONFIG_PATH); }
};

TEST_P(KfdGwsFailureTest, MultipleCuFailuresPublishWithoutAcknowledgment) {
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  constexpr uint64_t kStatusAddress = 0x600002000ULL;
  constexpr uint32_t kEventId = 37;
  constexpr uint32_t kCwsrSize = 0x40000;
  std::vector<uint8_t> cwsr(kCwsrSize * soc_->num_xcds());
  alignas(4096) std::array<uint8_t, 4096> exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(reinterpret_cast<uint64_t>(cwsr.data()), cwsr.data(), cwsr.size());
  process->map_pages(kStatusAddress, exception_page.data(), exception_page.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kStatusAddress, sizeof(kStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kEventId, sizeof(kEventId));
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna2GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  std::atomic<uint32_t> publications{0}, successful_deliveries{0};
  struct QueueGuard {
    rocjitsu::SimulatedKfd *driver;
    uint32_t queue_id;
    ~QueueGuard() {
      driver->set_interrupt_callback_for_testing(nullptr);
      driver->set_runtime_exception_result_hook_for_testing(nullptr);
      kfd_ioctl_destroy_queue_args destroy{};
      destroy.queue_id = queue_id;
      driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
    }
  } guard{driver_, create.queue_id};
  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    if (event_id != kEventId) {
      return;
    }
    EXPECT_EQ(vm_read64(kStatusAddress, process_id), kWaveAbort);
    ++publications;
    std::lock_guard lock(process->alloc_mutex_);
    const auto &snapshot = process->queue_snapshot_map_.at(create.queue_id);
    EXPECT_EQ(snapshot.exception_status & kWaveAbort, kWaveAbort);
    EXPECT_EQ(snapshot.runtime_exception_pending_status & kWaveAbort, kWaveAbort);
    // Deliberately never acknowledge. Publication must still transfer ownership.
  });
  driver_->set_runtime_exception_result_hook_for_testing([&](bool delivered) {
    EXPECT_TRUE(delivered);
    successful_deliveries += delivered;
  });
  soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
    cp->set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds(0));
  });
  const auto &cus = soc_->xcd(0)->command_processor()->compute_units();
  ASSERT_GE(cus.size(), 2u);
  std::array<rocjitsu::amdgpu::Wavefront *, 2> waves{};
  for (unsigned i = 0; i < waves.size(); ++i) {
    cus[i]->set_gws_wait_limit(1);
    waves[i] = cus[i]->dispatch_wf(0, 0, 96, 4);
    ASSERT_NE(waves[i], nullptr);
    waves[i]->set_process_id(driver_->local_process_id());
    waves[i]->set_queue_id(create.queue_id);
    cus[i]->begin_workgroup(0, 0, 1);
    if (GetParam() == GwsFailureKind::SemaphoreTimeout) {
      cus[i]->gws_sema_p(*waves[i], 0);
    }
  }
  const auto fail_wave = [&](unsigned i) {
    cus[i]->with_wave_state_locked([&] {
      if (GetParam() == GwsFailureKind::UninitializedBarrier) {
        cus[i]->gws_barrier_arrive(*waves[i], 0, 1);
      } else {
        cus[i]->step();
      }
    });
  };
  // Queue the second failure after the first CU unlocks but before it flushes.
  // Holding a peer CU's lock during notification delivery would invert the CP's
  // queue-lock -> wave-lock order, unlike the production pooled execution path.
  cus[0]->set_notification_flush_hook_for_testing([&] {
    EXPECT_EQ(publications.load(), 0u);
    fail_wave(1);
  });
  fail_wave(0);
  EXPECT_EQ(publications.load(), 2u);
  EXPECT_EQ(successful_deliveries.load(), 2u);
  for (auto *wave : waves) {
    EXPECT_TRUE(wave->is_halted());
    EXPECT_EQ(wave->trap_runtime_exception_status(), 0u);
  }
  std::lock_guard lock(process->alloc_mutex_);
  EXPECT_EQ(process->queue_snapshot_map_.at(create.queue_id).runtime_exception_pending_status &
                kWaveAbort,
            0u);
}

INSTANTIATE_TEST_SUITE_P(GwsFailures, KfdGwsFailureTest,
                         ::testing::Values(GwsFailureKind::SemaphoreTimeout,
                                           GwsFailureKind::UninitializedBarrier),
                         [](const ::testing::TestParamInfo<GwsFailureKind> &info) {
                           return info.param == GwsFailureKind::SemaphoreTimeout
                                      ? "SemaphoreTimeout"
                                      : "UninitializedBarrier";
                         });

enum class RejectionKind { Decode, Operand, Unimplemented };

struct InstructionRejectionCase {
  const char *name;
  RejectionKind kind;
  bool debugger = false;
  bool runtime_signal = true;
  bool registered = true;
  bool polling = false;
  bool acknowledge = true;
  bool status_mapped = true;
  uint32_t workgroups_per_xcd = 1;
};

class KfdInstructionRejectionTest : public KfdIoctlTest,
                                    public ::testing::WithParamInterface<InstructionRejectionCase> {
protected:
  void SetUp() override {
    SetUpWithConfig(GetParam().kind == RejectionKind::Unimplemented ? CONFIG_PATH
                                                                    : CDNA5_CONFIG_PATH);
  }
};

TEST_P(KfdInstructionRejectionTest, RoutesFailureToQueueOwner) {
  class RejectionLifecyclePlugin final : public rocjitsu::ExecutionPlugin {
  public:
    RejectionLifecyclePlugin() : ExecutionPlugin("rejection_lifecycle") {}
    std::vector<rocjitsu::amdgpu::Wavefront *> waves;
    std::vector<rocjitsu::amdgpu::InstructionExecutionError> errors;
    std::vector<uint64_t> failure_pcs;
    uint32_t halts = 0;
    uint32_t completions = 0;
    void onAmdgpuWavefrontDispatched(rocjitsu::amdgpu::Wavefront &wave) override {
      waves.push_back(&wave);
      // Let every XCD admit its shard before the test releases execution.
      wave.set_debug_suspended(true);
    }
    void onAmdgpuWavefrontCancelled(rocjitsu::amdgpu::Wavefront &wave) override {
      EXPECT_FALSE(wave.is_halted());
      errors.push_back(wave.instruction_execution_error());
      failure_pcs.push_back(wave.pc);
    }
    void onAmdgpuWavefrontHalted(rocjitsu::amdgpu::Wavefront &) override { ++halts; }
    void onAmdgpuDispatchExecutionEnd(uint32_t) override { ++completions; }
  };
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kCompletionSignal = kKernelAddress + 1024;
  constexpr uint64_t kBarrierSignal = kKernelAddress + 1088;
  const uint32_t exception_event_id = GetParam().polling ? 0 : 37;
  constexpr uint64_t kWaveIllegalInstruction = KFD_EC_MASK(EC_QUEUE_WAVE_ILLEGAL_INSTRUCTION);
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  const uint64_t expected_status = GetParam().kind != RejectionKind::Decode
                                       ? KFD_EC_MASK(EC_QUEUE_WAVE_ABORT)
                                       : kWaveIllegalInstruction;
  int debugger_notifier = -1;
  if (GetParam().debugger) {
    kfd_ioctl_runtime_enable_args runtime{};
    runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
    debugger_notifier = make_debug_fd();
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = debugger_notifier;
    enable.enable.exception_mask = kWaveIllegalInstruction | kWaveAbort;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  }
  std::array<uint8_t, 4096> code_page{};
  constexpr uint32_t kCwsrSize = 0x40000;
  std::vector<uint8_t> cwsr(kCwsrSize * soc_->num_xcds());
  alignas(4096) std::array<uint8_t, 4096> exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(reinterpret_cast<uint64_t>(cwsr.data()), cwsr.data(), cwsr.size());
  // Use a distinct GPU address so unmapping cannot fall back to host identity memory.
  constexpr uint64_t kExceptionStatusAddress = 0x600002000ULL;
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  if (GetParam().runtime_signal) {
    std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
                sizeof(kExceptionStatusAddress));
    std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &exception_event_id,
                sizeof(exception_event_id));
  }

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = GetParam().kind == RejectionKind::Unimplemented ? kGpuId : kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  if (!GetParam().status_mapped) {
    process->unmap_pages(kExceptionStatusAddress, exception_page.size());
  }
  if (!GetParam().acknowledge || GetParam().workgroups_per_xcd > 1) {
    soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
      cp->set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds(0));
    });
  }
  std::mutex interrupt_mutex;
  std::atomic<uint64_t> delivered_status{0};
  std::atomic<uint32_t> deliveries{0};
  class QueueGuard {
  public:
    QueueGuard(rocjitsu::SimulatedKfd *driver, uint32_t queue_id)
        : driver_(driver), queue_id_(queue_id) {}
    ~QueueGuard() {
      driver_->set_interrupt_callback_for_testing(nullptr);
      kfd_ioctl_destroy_queue_args destroy{};
      destroy.queue_id = queue_id_;
      driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
    }

  private:
    rocjitsu::SimulatedKfd *driver_;
    uint32_t queue_id_;
  } guard{driver_, create.queue_id};

  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    // Polling exception signals can use event ID zero. Serialize status
    // sampling and host acknowledgement for concurrent observers.
    if (event_id == 0 && exception_event_id != 0) {
      return;
    }
    const std::lock_guard lock(interrupt_mutex);
    EXPECT_EQ(process_id, driver_->local_process_id());
    EXPECT_EQ(event_id, exception_event_id);
    const uint64_t status = vm_read64(kExceptionStatusAddress, process_id);
    if (event_id == 0 && status == 0) {
      return;
    }
    delivered_status = status;
    ++deliveries;
    // Acknowledge the runtime exception without completing the failed kernel.
    // ROCr removes its async handler after acknowledging the first exception.
    if (GetParam().acknowledge && deliveries.load() == 1) {
      (void)vm_write64(kExceptionStatusAddress, 0, process_id);
    }
  });

  // Cover decode errors, unsupported operands, and decoded instructions with no
  // implementation. Only decode errors represent an illegal GPU instruction.
  std::array<uint32_t, 3> words{rocjitsu::test::kUndecodableInstruction, 0, 0};
  auto expected_error = rocjitsu::amdgpu::InstructionExecutionError::DecodeFailure;
  if (GetParam().kind == RejectionKind::Operand) {
    words = {0xd0710001u, 0x7c000000u, 0x7c7c0c00u};
    expected_error = rocjitsu::amdgpu::InstructionExecutionError::UnsupportedOperandValue;
  } else if (GetParam().kind == RejectionKind::Unimplemented) {
    words = {rocjitsu::test::kUnimplementedInstruction[0],
             rocjitsu::test::kUnimplementedInstruction[1], 0};
    expected_error = rocjitsu::amdgpu::InstructionExecutionError::UnimplementedInstruction;
  }
  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t descriptor{};
  descriptor.kernel_code_entry_byte_offset = sizeof(descriptor);
  const uint32_t wave_size = GetParam().kind == RejectionKind::Unimplemented ? 64u : 32u;
  RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                     KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, wave_size == 32);
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                     COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 11);
  std::memcpy(code_page.data(), &descriptor, sizeof(descriptor));
  std::memcpy(code_page.data() + sizeof(descriptor), words.data(), sizeof(words));
  const uint64_t initial_signal_value = 1;
  std::memcpy(code_page.data() + 1024 + 8, &initial_signal_value, sizeof(initial_signal_value));
  std::memcpy(code_page.data() + 1088 + 8, &initial_signal_value, sizeof(initial_signal_value));
  const uint64_t entry_pc = kKernelAddress + sizeof(descriptor);
  auto lifecycle = std::make_unique<RejectionLifecyclePlugin>();
  auto *observed = lifecycle.get();
  auto group = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(lifecycle)));
  soc_->set_plugin_group(group);
  auto *queue_owner = soc_->xcd(0)->command_processor();
  auto *cu = queue_owner->compute_units().front();
  if (GetParam().registered) {
    void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                   static_cast<off_t>(create.doorbell_offset));
    ASSERT_NE(doorbell, MAP_FAILED);
    const uint32_t workgroups = soc_->num_xcds() * GetParam().workgroups_per_xcd;
    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    packet.setup = 1;
    packet.workgroup_size_x = wave_size;
    packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.grid_size_x = workgroups * wave_size;
    packet.grid_size_y = packet.grid_size_z = 1;
    packet.kernel_object = kKernelAddress;
    packet.completion_signal.handle = kCompletionSignal;
    std::memcpy(ring.data(), &packet, sizeof(packet));
    hsa_barrier_and_packet_t barrier{};
    barrier.header = HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER);
    barrier.completion_signal.handle = kBarrierSignal;
    std::memcpy(ring.data() + sizeof(packet), &barrier, sizeof(barrier));
    std::atomic_ref<uint64_t>(const_cast<uint64_t &>(queue_descriptor.write_dispatch_id))
        .store(2, std::memory_order_release);
    std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
        .store(1, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (observed->waves.size() < workgroups && std::chrono::steady_clock::now() < deadline) {
      ASSERT_TRUE(engine_->step());
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(observed->waves.size(), workgroups);
    soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
      for (auto *candidate : cp->compute_units()) {
        if (candidate->wf(observed->waves.front()->wf_id()) == observed->waves.front()) {
          cu = candidate;
          queue_owner = cp;
        }
      }
    });
    EXPECT_TRUE(queue_owner->has_dispatch_for_test(create.queue_id, driver_->local_process_id(),
                                                   observed->waves.front()->dispatch_id()));
  } else {
    auto *unregistered = cu->dispatch_wf(0, entry_pc, /*sgprs=*/96, /*vgprs=*/4);
    ASSERT_NE(unregistered, nullptr);
    unregistered->set_process_id(driver_->local_process_id());
    unregistered->set_queue_id(create.queue_id + 1);
    group->onAmdgpuWavefrontDispatched(*unregistered);
  }
  ASSERT_FALSE(observed->waves.empty());
  auto *wave = observed->waves.front();
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    for (auto *candidate : cp->compute_units()) {
      candidate->with_wave_state_locked([&] {
        for (uint32_t slot = 0; slot < candidate->num_wf_slots(); ++slot) {
          auto *resident = candidate->wf(slot);
          if (!resident || resident->is_halted()) {
            continue;
          }
          resident->set_debug_suspended(false);
          if (GetParam().kind == RejectionKind::Operand) {
            candidate->write_sgpr(resident->sgpr_alloc().base, 2u);
          }
        }
      });
    }
  });
  cu->step();
  // Fatal engine exit can precede peer events. Production shutdown drains these
  // inboxes after workers join; this foreground test drains them explicitly.
  if (!GetParam().debugger || GetParam().kind != RejectionKind::Decode) {
    soc_->for_each_cp(
        [](rocjitsu::amdgpu::CommandProcessor *cp) { cp->drain_fanout_inbox_for_test(); });
  }
  EXPECT_EQ(vm_read64(kCompletionSignal + 8, driver_->local_process_id()), 1u);
  EXPECT_EQ(vm_read64(kBarrierSignal + 8, driver_->local_process_id()), 1u);
  const bool engine_failed = GetParam().kind != RejectionKind::Decode || !GetParam().debugger ||
                             !GetParam().runtime_signal || !GetParam().status_mapped;
  EXPECT_EQ(engine_->last_exit().code, engine_failed ? 1 : 0);
  if (!GetParam().runtime_signal || !GetParam().registered) {
    EXPECT_EQ(deliveries.load(), 0u);
    EXPECT_TRUE(wave->is_halted());
    EXPECT_EQ(std::ranges::count(observed->errors, expected_error), 1);
    return;
  }
  if (debugger_notifier != -1 && GetParam().kind == RejectionKind::Decode) {
    EXPECT_EQ(wave->instruction_execution_error(),
              rocjitsu::amdgpu::InstructionExecutionError::None);
    EXPECT_EQ(wave->trapsts(), 1u << 11);
    EXPECT_EQ(deliveries.load(), 0u);
    uint64_t notification = 0;
    EXPECT_EQ(::read(debugger_notifier, &notification, sizeof(notification)), sizeof(notification));
    EXPECT_NE(notification, 0u);
    EXPECT_TRUE(wave->fatal_exception_pending());
    EXPECT_TRUE(wave->debug_stopped());
    // The debugger owns the illegal-instruction exception until it forwards it.
    kfd_ioctl_dbg_trap_args forward{};
    forward.pid = static_cast<uint32_t>(getpid());
    forward.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
    forward.send_runtime_event.gpu_id = create.gpu_id;
    forward.send_runtime_event.queue_id = create.queue_id;
    forward.send_runtime_event.exception_mask = expected_status;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0);
    EXPECT_FALSE(wave->is_halted());
    EXPECT_TRUE(wave->fatal_exception_pending());
    EXPECT_TRUE(wave->debug_suspended());
    EXPECT_EQ(wave->pc, entry_pc);
    EXPECT_TRUE(observed->errors.empty());
    EXPECT_EQ(deliveries.load(), 1u);
    EXPECT_EQ(delivered_status.load(), expected_status);
    return;
  }
  if (debugger_notifier != -1 && GetParam().kind != RejectionKind::Decode) {
    // dbgapi needs an architectural stop reason to surface an exception. A
    // simulator support failure instead reaches ROCr without a debugger event.
    uint64_t notification = 0;
    EXPECT_EQ(::read(debugger_notifier, &notification, sizeof(notification)), -1);
    EXPECT_EQ(errno, EAGAIN);
  }
  EXPECT_EQ(deliveries.load(), GetParam().status_mapped ? 1u : 0u);
  EXPECT_EQ(delivered_status.load(), GetParam().status_mapped ? expected_status : 0u);
  EXPECT_TRUE(wave->is_halted());
  EXPECT_EQ(wave->trap_runtime_exception_status(), 0u);
  EXPECT_EQ(std::ranges::count(observed->errors, expected_error), 1);
  EXPECT_TRUE(
      std::ranges::all_of(observed->failure_pcs, [](uint64_t pc) { return pc == entry_pc; }));
  EXPECT_EQ(observed->halts, 0u);
  EXPECT_EQ(observed->completions, 0u);
  EXPECT_EQ(observed->errors.size(), observed->waves.size());
  for (auto *resident : observed->waves) {
    EXPECT_TRUE(resident->is_halted());
  }
  EXPECT_TRUE(queue_owner->queue_faulted_for_test(create.queue_id, driver_->local_process_id()));
}

INSTANTIATE_TEST_SUITE_P(
    InstructionFailures, KfdInstructionRejectionTest,
    ::testing::Values(
        InstructionRejectionCase{.name = "DecodeCancelsFourWorkgroupsPerXcd",
                                 .kind = RejectionKind::Decode,
                                 .workgroups_per_xcd = 4},
        InstructionRejectionCase{.name = "OperandCancelsFourWorkgroupsPerXcd",
                                 .kind = RejectionKind::Operand,
                                 .workgroups_per_xcd = 4},
        InstructionRejectionCase{.name = "UnimplementedCancelsFourWorkgroupsPerXcd",
                                 .kind = RejectionKind::Unimplemented,
                                 .workgroups_per_xcd = 4},
        InstructionRejectionCase{.name = "DecodeWithoutAcknowledgment",
                                 .kind = RejectionKind::Decode,
                                 .acknowledge = false},
        InstructionRejectionCase{.name = "DecodeWithUnmappedStatus",
                                 .kind = RejectionKind::Decode,
                                 .status_mapped = false},
        InstructionRejectionCase{.name = "OperandWithoutAcknowledgment",
                                 .kind = RejectionKind::Operand,
                                 .acknowledge = false},
        InstructionRejectionCase{.name = "OperandWithoutAcknowledgmentWithDebugger",
                                 .kind = RejectionKind::Operand,
                                 .debugger = true,
                                 .acknowledge = false},
        InstructionRejectionCase{.name = "OperandWithUnmappedStatus",
                                 .kind = RejectionKind::Operand,
                                 .status_mapped = false},
        InstructionRejectionCase{.name = "OperandWithUnmappedStatusWithDebugger",
                                 .kind = RejectionKind::Operand,
                                 .debugger = true,
                                 .status_mapped = false},
        InstructionRejectionCase{.name = "UnimplementedWithoutAcknowledgment",
                                 .kind = RejectionKind::Unimplemented,
                                 .acknowledge = false},
        InstructionRejectionCase{.name = "UnimplementedWithoutAcknowledgmentWithDebugger",
                                 .kind = RejectionKind::Unimplemented,
                                 .debugger = true,
                                 .acknowledge = false},
        InstructionRejectionCase{.name = "UnimplementedWithUnmappedStatus",
                                 .kind = RejectionKind::Unimplemented,
                                 .status_mapped = false},
        InstructionRejectionCase{.name = "UnimplementedWithUnmappedStatusWithDebugger",
                                 .kind = RejectionKind::Unimplemented,
                                 .debugger = true,
                                 .status_mapped = false},
        InstructionRejectionCase{.name = "Decode", .kind = RejectionKind::Decode},
        InstructionRejectionCase{.name = "Operand", .kind = RejectionKind::Operand},
        InstructionRejectionCase{
            .name = "DecodeWithDebugger", .kind = RejectionKind::Decode, .debugger = true},
        InstructionRejectionCase{
            .name = "OperandWithDebugger", .kind = RejectionKind::Operand, .debugger = true},
        InstructionRejectionCase{.name = "Unimplemented", .kind = RejectionKind::Unimplemented},
        InstructionRejectionCase{.name = "UnimplementedWithDebugger",
                                 .kind = RejectionKind::Unimplemented,
                                 .debugger = true},
        InstructionRejectionCase{.name = "DecodeWithoutRuntimeSignal",
                                 .kind = RejectionKind::Decode,
                                 .runtime_signal = false},
        InstructionRejectionCase{.name = "OperandWithoutRuntimeSignal",
                                 .kind = RejectionKind::Operand,
                                 .runtime_signal = false},
        InstructionRejectionCase{
            .name = "OperandWithUnknownQueue", .kind = RejectionKind::Operand, .registered = false},
        InstructionRejectionCase{
            .name = "DecodeWithPollingSignal", .kind = RejectionKind::Decode, .polling = true},
        InstructionRejectionCase{
            .name = "OperandWithPollingSignal", .kind = RejectionKind::Operand, .polling = true}),
    [](const ::testing::TestParamInfo<InstructionRejectionCase> &info) { return info.param.name; });

TEST_F(KfdIoctlCdna5Test, RuntimeTrapInterruptSignalsQueueExceptionFromM0) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600001000ULL;
  constexpr uint32_t kExceptionEventId = 37;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  constexpr uint64_t kWaveTrap = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);

  std::array<uint8_t, 4096> code_page{};
  std::array<uint8_t, 4096> trap_handler_page{};
  alignas(4096) std::array<uint8_t, 4096> cwsr{};
  alignas(4096) std::array<uint8_t, 4096> exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kTrapHandlerAddress, trap_handler_page.data(), trap_handler_page.size());
  const uint64_t exception_status_address = reinterpret_cast<uint64_t>(exception_page.data());
  process->map_pages(exception_status_address, exception_page.data(), exception_page.size());

  // ROCr allocates this header as host-backed identity memory rather than a
  // KFD allocation. Queue creation must still discover the error signal and
  // event from the first-level CWSR header.
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &exception_status_address,
              sizeof(exception_status_address));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kCdna5GpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  const int debugger_notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(debugger_notifier, 0);
  debug_fds_.push_back(debugger_notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = debugger_notifier;
  enable.enable.exception_mask = kWaveTrap;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  ASSERT_NE(cu, nullptr);

  std::mutex delivered_mutex;
  uint64_t delivered_status = 0;
  uint32_t delivered_event_id = 0;
  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    if (event_id != kExceptionEventId) {
      return;
    }
    EXPECT_EQ(process_id, driver_->local_process_id());
    std::lock_guard<std::mutex> lock(delivered_mutex);
    delivered_status = vm_read64(exception_status_address, process_id);
    delivered_event_id = event_id;
    // ROCr consumes and clears the queue error signal before returning from
    // its asynchronous callback.
    (void)vm_write64(exception_status_address, 0, process_id);
  });

  struct ObserverGuard {
    rocjitsu::SimulatedKfd *driver;
    rocjitsu::amdgpu::CommandProcessor *cp;
    uint32_t queue_id = 0;
    ~ObserverGuard() {
      if (queue_id != 0) {
        kfd_ioctl_destroy_queue_args destroy{};
        destroy.queue_id = queue_id;
        driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
      }
      driver->set_interrupt_callback_for_testing(nullptr);
    }
  } observer_guard{driver_, cp};

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                  sizeof(queue_descriptor));
  volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
  volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  observer_guard.queue_id = create.queue_id;

  constexpr uint32_t kSTrapAbort = 0xBF900002u;
  constexpr uint32_t kSSendmsgInterrupt = 0xBFB60001u;
  const uint32_t handler[] = {
      0xBEFD00FFu,        0x00000007u,              // s_mov_b32 m0, doorbell_id
      kSSendmsgInterrupt, 0xBEFD00FFu, 0x00000400u, // s_mov_b32 m0, PC-sampling event 1024
      kSSendmsgInterrupt, 0xBEFD00FFu, 0x00000400u, // s_mov_b32 m0, perf event 1024
      kSSendmsgInterrupt, 0xBEFD00FFu, 0x00000407u, // s_mov_b32 m0, WAVE_ABORT | doorbell_id
      kSSendmsgInterrupt,
  };
  (void)vm_write32(kKernelAddress, kSTrapAbort, driver_->local_process_id());
  for (uint32_t i = 0; i < std::size(handler); ++i) {
    (void)vm_write32(kTrapHandlerAddress + i * sizeof(uint32_t), handler[i],
                     driver_->local_process_id());
  }

  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  auto *peer_cp = soc_->xcd(1)->command_processor();
  ASSERT_NE(peer_cp, nullptr);
  ASSERT_FALSE(peer_cp->compute_units().empty());
  auto *peer = peer_cp->compute_units().front()->dispatch_wf(
      /*wg_id=*/1, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(peer, nullptr);
  peer->set_process_id(driver_->local_process_id());
  peer->set_queue_id(create.queue_id);

  rocjitsu::amdgpu::DispatchEntry pending_peer{};
  pending_peer.dispatch_id = 99;
  pending_peer.queue_id = create.queue_id;
  pending_peer.process_id = driver_->local_process_id();
  pending_peer.kernel_entry_pc = kKernelAddress;
  pending_peer.sgprs_per_wf = 16;
  pending_peer.vgprs_per_wf = 4;
  pending_peer.grid_size_x = 64;
  pending_peer.grid_wgs_x = 1;
  pending_peer.total_wgs = 1;
  pending_peer.kind = rocjitsu::amdgpu::DispatchPacketKind::Kernel;
  const uint64_t peer_workgroups = peer_cp->dispatched_workgroups();
  // GCC 13 warns about moving the vector in the disengaged enabled_cus optional.
  peer_cp->accept_fanout_shard(pending_peer);

  cu->step(); // Enter the configured trap handler.
  cu->step(); // Load a doorbell-only M0 value.
  cu->step(); // A plain interrupt must not become a queue exception.
  {
    std::lock_guard<std::mutex> lock(delivered_mutex);
    EXPECT_EQ(delivered_status, 0u);
  }
  cu->step(); // Load a PC-sampling event id that aliases WAVE_ABORT.
  wave->set_trapsts(wave->trapsts() | (1u << 22));
  cu->step(); // A profiling interrupt must not become a queue exception.
  wave->set_trapsts(wave->trapsts() & ~(1u << 22));
  {
    std::lock_guard<std::mutex> lock(delivered_mutex);
    EXPECT_EQ(delivered_status, 0u);
  }
  cu->step(); // Load a stochastic performance-sampling event id.
  wave->set_trapsts(wave->trapsts() | (1u << 26));
  cu->step(); // A performance-snapshot interrupt is not a queue exception.
  wave->set_trapsts(wave->trapsts() & ~(1u << 26));
  {
    std::lock_guard<std::mutex> lock(delivered_mutex);
    EXPECT_EQ(delivered_status, 0u);
  }
  (void)vm_write64(exception_status_address, kWaveTrap, driver_->local_process_id());
  cu->step(); // Add EC_QUEUE_WAVE_ABORT above the doorbell bits.
  wave->set_trapsts(wave->trapsts() | (1u << 23));
  cu->step(); // Deliver it after releasing the CU wave-state lock.
  wave->set_trapsts(wave->trapsts() & ~(1u << 23));

  {
    std::lock_guard<std::mutex> lock(delivered_mutex);
    EXPECT_EQ(delivered_status, kWaveTrap | kWaveAbort);
    EXPECT_EQ(delivered_event_id, kExceptionEventId);
  }
  uint64_t debugger_notifications = 0;
  EXPECT_EQ(::read(debugger_notifier, &debugger_notifications, sizeof(debugger_notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  EXPECT_TRUE(wave->debug_suspended());
  EXPECT_TRUE(peer->debug_suspended());
  EXPECT_TRUE(peer->fatal_exception_pending());
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *replica) {
    EXPECT_TRUE(
        replica->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
  });

  for (uint32_t attempt = 0; attempt < 16 && peer_cp->accepted_entry_count_for_test(
                                                 create.queue_id, driver_->local_process_id()) == 0;
       ++attempt) {
    ASSERT_TRUE(engine_->step());
  }
  EXPECT_EQ(peer_cp->accepted_entry_count_for_test(create.queue_id, driver_->local_process_id()),
            1u);
  EXPECT_EQ(peer_cp->dispatched_workgroups(), peer_workgroups)
      << "the fatal queue gate must block an already-fanned-out peer shard";

  std::array<uint64_t, 8192> doorbells{};
  struct DoorbellGuard {
    rocjitsu::SoC *soc;
    uint32_t process_id;
    ~DoorbellGuard() {
      soc->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *processor) {
        processor->set_doorbell_base(process_id, nullptr);
      });
    }
  } doorbell_guard{soc_, driver_->local_process_id()};
  doorbells.fill(std::numeric_limits<uint64_t>::max());
  const auto &doorbell = process->queue_doorbell_map_.at(create.queue_id);
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *replica) {
    replica->set_doorbell_base(driver_->local_process_id(), doorbells.data());
  });
  hsa_barrier_and_packet_t pending{};
  pending.header = HSA_PACKET_TYPE_BARRIER_AND;
  std::memcpy(ring.data(), &pending, sizeof(pending));
  write_pointer = 1;
  std::atomic_ref<uint64_t>(doorbells[doorbell.doorbell_offset / sizeof(uint64_t)])
      .store(0, std::memory_order_release);
  EXPECT_EQ(soc_->queue_registry().submit_producer(doorbell.queue_handle, 0).status,
            rocjitsu::amdgpu::QueueSubmissionStatus::Accepted);
  const uint64_t owner_passes = cp->doorbell_handle_count_for_test();
  engine_->schedule_event_now(cp->doorbell_event());
  for (uint32_t attempt = 0; attempt < 16 && cp->doorbell_handle_count_for_test() == owner_passes;
       ++attempt) {
    ASSERT_TRUE(engine_->step());
  }
  EXPECT_GT(cp->doorbell_handle_count_for_test(), owner_passes);
  EXPECT_EQ(read_pointer, 0u) << "the fatal queue gate must prevent pending packet fetch";

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = kWaveAbort;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  pollfd ready{debugger_notifier, POLLIN, 0};
  ASSERT_EQ(::poll(&ready, 1, 2000), 1);
  ASSERT_EQ(::read(debugger_notifier, &debugger_notifications, sizeof(debugger_notifications)),
            static_cast<ssize_t>(sizeof(debugger_notifications)));
  EXPECT_EQ(debugger_notifications, 1u);
  kfd_ioctl_dbg_trap_args query{};
  query.pid = exceptions.pid;
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = kWaveAbort;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kWaveAbort | KFD_EC_MASK(EC_QUEUE_NEW));
  query.query_debug_event.exception_mask = kWaveAbort;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  cp->set_queue_debug_suspended(create.queue_id, driver_->local_process_id(), false,
                                /*resolve_exception=*/true);
  for (uint32_t attempt = 0; attempt < 32 && read_pointer == 0; ++attempt) {
    static_cast<void>(engine_->step());
  }
  EXPECT_EQ(read_pointer, 1u) << "the published packet must advance after the exception gate opens";
}

void KfdIoctlCdna5Test::expect_failed_runtime_exception(bool reject_overlapping_debug_notification,
                                                        bool unmap_status_on_interrupt) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600001000ULL;
  constexpr uint64_t kExceptionStatusAddress = 0x600002000ULL;
  constexpr uint64_t kExceptionEventId = 83;
  const uint64_t exception_mask = reject_overlapping_debug_notification
                                      ? KFD_EC_MASK(EC_QUEUE_WAVE_TRAP)
                                      : KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  std::array<uint8_t, 4096> code_page{};
  std::array<uint8_t, 4096> trap_handler_page{};
  std::array<uint8_t, 4096> exception_page{};
  alignas(4096) std::array<uint8_t, 4096> cwsr{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kTrapHandlerAddress, trap_handler_page.data(), trap_handler_page.size());
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
              sizeof(kExceptionStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kCdna5GpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                  sizeof(queue_descriptor));
  volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
  volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *processor) {
    processor->set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds(10));
  });
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  // An absent ROCr handler leaves the published status unchanged.
  bool status_unmapped = false;
  driver_->set_interrupt_callback_for_testing([&](uint32_t, uint32_t event_id) {
    if (unmap_status_on_interrupt && event_id == kExceptionEventId) {
      EXPECT_EQ(vm_read64(kExceptionStatusAddress, driver_->local_process_id()), exception_mask);
      process->unmap_pages(kExceptionStatusAddress, exception_page.size());
      status_unmapped = true;
    }
  });
  struct InterruptGuard {
    rocjitsu::SimulatedKfd *driver;
    ~InterruptGuard() { driver->set_interrupt_callback_for_testing(nullptr); }
  } interrupt_guard{driver_};
  const uint32_t trap_instruction =
      reject_overlapping_debug_notification ? 0xBF900001u : 0xBF900002u;
  (void)vm_write32(kKernelAddress, trap_instruction, driver_->local_process_id());
  (void)vm_write32(kTrapHandlerAddress, 0xBFB60001u,
                   driver_->local_process_id()); // s_sendmsg MSG_INTERRUPT
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  cu->step();
  wave->set_m0((exception_mask << 10) | create.queue_id);
  const int notifier = make_debug_fd();
  ASSERT_GE(notifier, 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = exception_mask;
  bool runtime_delivered = true;
  driver_->set_runtime_exception_result_hook_for_testing([&](bool delivered) {
    runtime_delivered = delivered;
    if (!reject_overlapping_debug_notification) {
      return;
    }
    // The runtime reservation still owns this bit until the result hook
    // returns. A failed debugger-only occurrence must preserve that owner.
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
    const uint64_t saturated = std::numeric_limits<uint64_t>::max() - 1;
    ASSERT_EQ(::write(notifier, &saturated, sizeof(saturated)),
              static_cast<ssize_t>(sizeof(saturated)));
    EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, exception_mask,
                                                         /*retain_on_rejection=*/false));
    uint64_t notifications = 0;
    ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
              static_cast<ssize_t>(sizeof(notifications)));
    EXPECT_EQ(notifications, saturated);
  });
  cu->step();
  driver_->set_runtime_exception_result_hook_for_testing({});
  EXPECT_FALSE(runtime_delivered);
  if (unmap_status_on_interrupt) {
    EXPECT_TRUE(status_unmapped);
    const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
    ASSERT_TRUE(access);
    EXPECT_NE(access->atomic_load(kExceptionStatusAddress, sizeof(uint64_t)).outcome,
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
  } else {
    EXPECT_EQ(vm_read64(kExceptionStatusAddress, driver_->local_process_id()), exception_mask);
  }
  EXPECT_TRUE(wave->fatal_exception_pending());
  EXPECT_TRUE(wave->debug_suspended());
  EXPECT_EQ(wave->trap_runtime_exception_status(), 0u);

  if (!reject_overlapping_debug_notification) {
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  }
  pollfd ready{notifier, POLLIN, 0};
  ASSERT_EQ(::poll(&ready, 1, 2000), 1);
  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = exception_mask;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask & exception_mask, exception_mask);
}

TEST_F(KfdIoctlCdna5Test, RuntimeExceptionTimeoutRetainsEventForLaterDebugger) {
  expect_failed_runtime_exception(/*reject_overlapping_debug_notification=*/false);
}

TEST_F(KfdIoctlCdna5Test, RuntimeExceptionTimeoutSurvivesRejectedDebuggerNotification) {
  expect_failed_runtime_exception(/*reject_overlapping_debug_notification=*/true);
}

TEST_F(KfdIoctlCdna5Test, MissingRuntimeStatusBeforeAcknowledgmentRetainsEvent) {
  expect_failed_runtime_exception(/*reject_overlapping_debug_notification=*/false,
                                  /*unmap_status_on_interrupt=*/true);
}

TEST_F(KfdIoctlCdna5Test, DebuggerResumeRejectsPendingRuntimeExceptionPublication) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600001000ULL;
  constexpr uint64_t kExceptionStatusAddress = 0x600002000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint64_t kExceptionEventId = 83;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  std::array<uint8_t, 4096> code_page{};
  std::array<uint8_t, 4096> trap_handler_page{};
  std::array<uint8_t, 4096> exception_page{};
  std::vector<uint8_t> cwsr(kCwsrSize * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kTrapHandlerAddress, trap_handler_page.data(), trap_handler_page.size());
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
              sizeof(kExceptionStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kCdna5GpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
    cp->set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds(10));
  });
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  (void)vm_write32(kKernelAddress, 0xBF900002u, driver_->local_process_id()); // s_trap 2
  (void)vm_write32(kTrapHandlerAddress, 0xBFB60001u,
                   driver_->local_process_id()); // s_sendmsg MSG_INTERRUPT
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  cu->step();
  wave->set_m0((kWaveAbort << 10) | create.queue_id);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  kfd_queue_snapshot_entry entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  auto expect_stopped = [&] {
    EXPECT_TRUE(wave->fatal_exception_pending());
    EXPECT_TRUE(wave->debug_suspended());
    soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
      EXPECT_TRUE(
          cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
    });
  };
  auto expect_resume_rejected = [&] {
    uint32_t queue_id = create.queue_id;
    kfd_ioctl_dbg_trap_args resume{};
    resume.pid = static_cast<uint32_t>(getpid());
    resume.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
    resume.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    resume.resume_queues.num_queues = 1;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &resume), 0);
    EXPECT_EQ(queue_id, create.queue_id | KFD_DBG_QUEUE_ERROR_MASK);
    expect_stopped();
    EXPECT_TRUE(wave->fatal_exception_cwsr_valid());
  };
  bool interrupted = false;
  driver_->set_interrupt_callback_for_testing([&](uint32_t, uint32_t event_id) {
    if (event_id != kExceptionEventId) {
      return;
    }
    interrupted = true;
    // Run on the publication stack: its acknowledgment wait cannot finish
    // until these debugger requests return, regardless of scheduler timing.
    uint32_t queue_id = create.queue_id;
    kfd_ioctl_dbg_trap_args suspend{};
    suspend.pid = static_cast<uint32_t>(getpid());
    suspend.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
    suspend.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    suspend.suspend_queues.num_queues = 1;
    suspend.suspend_queues.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), 1);
    EXPECT_TRUE(wave->fatal_exception_cwsr_valid());
    expect_resume_rejected();
  });
  bool result_observed = false;
  driver_->set_runtime_exception_result_hook_for_testing([&](bool delivered) {
    result_observed = true;
    EXPECT_FALSE(delivered);
    // The CP has timed out, but its result is not committed to the queue yet.
    expect_resume_rejected();
  });
  struct HookGuard {
    rocjitsu::SimulatedKfd *driver;
    ~HookGuard() {
      driver->set_interrupt_callback_for_testing(nullptr);
      driver->set_runtime_exception_result_hook_for_testing({});
    }
  } hook_guard{driver_};
  cu->step();
  ASSERT_TRUE(result_observed);
  ASSERT_TRUE(interrupted);
  EXPECT_EQ(vm_read64(kExceptionStatusAddress, driver_->local_process_id()), kWaveAbort);
  expect_stopped();

  // Once completion releases the runtime reservation, explicit debugger
  // recovery may use the image preserved by the rejected resume attempts.
  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args resume{};
  resume.pid = static_cast<uint32_t>(getpid());
  resume.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  resume.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  resume.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &resume), 1);
  EXPECT_EQ(queue_id, create.queue_id);
  EXPECT_FALSE(wave->fatal_exception_pending());
  EXPECT_FALSE(wave->debug_suspended());
  EXPECT_FALSE(wave->fatal_exception_cwsr_valid());
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    EXPECT_FALSE(
        cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
  });
}

void KfdIoctlTest::check_software_queue_exception_event(uint32_t gpu_id, bool forwarded) {
  constexpr uint64_t kExceptionStatusAddress = 0x600900000ULL;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  using Page = std::array<uint8_t, 4096>;
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) Page ring{};
  alignas(4096) Page cwsr{};
  alignas(4096) Page exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto packet_route =
      rocjitsu::amdgpu::KfdInterruptTestAccess::isolate_cp_packet_interrupts(*driver_, gpu_id);
  ASSERT_TRUE(packet_route);
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());

  std::array<kfd_ioctl_create_event_args, 2> events{};
  for (auto &event : events) {
    event.event_type = KFD_IOC_EVENT_SIGNAL;
    event.auto_reset = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
  }
  void *page = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(events[0].event_page_offset));
  ASSERT_NE(page, MAP_FAILED);
  auto *mailboxes = static_cast<uint64_t *>(page);
  ASSERT_EQ(mailboxes[events[0].event_slot_index], UINT64_MAX);
  // A software event must neither require its own mailbox nor consume another
  // event's pending GPU notification.
  std::atomic_ref<uint64_t>(mailboxes[events[1].event_slot_index])
      .store(events[1].event_id, std::memory_order_release);
  const uint64_t exception_event_id = events[0].event_id;
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
              sizeof(kExceptionStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &exception_event_id,
              sizeof(exception_event_id));

  if (forwarded) {
    kfd_ioctl_runtime_enable_args runtime{};
    runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = make_debug_fd();
    enable.enable.exception_mask = kWaveAbort;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  }

  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = gpu_id;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  auto *publisher = soc_->assign_queue_owner_cp(create.queue_id - 1);
  ASSERT_NE(publisher, nullptr);

  kfd_event_data runtime_event{};
  runtime_event.event_id = events[0].event_id;
  runtime_event.signal_event_data.last_event_age = 1;
  kfd_ioctl_wait_events_args runtime_wait{};
  runtime_wait.events_ptr = reinterpret_cast<uint64_t>(&runtime_event);
  runtime_wait.num_events = 1;
  runtime_wait.timeout = UINT32_MAX;
  int runtime_result = -1;
  uint64_t observed_status = 0;
  std::thread runtime_handler([&] {
    runtime_result = driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &runtime_wait);
    observed_status = vm_read64(kExceptionStatusAddress, process->process_id());
  });
  while (process->event_state_.waiter_count(events[0].event_id) != 1) {
    std::this_thread::yield();
  }

  if (forwarded) {
    kfd_ioctl_dbg_trap_args forward{};
    forward.pid = static_cast<uint32_t>(getpid());
    forward.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
    forward.send_runtime_event.gpu_id = gpu_id;
    forward.send_runtime_event.queue_id = create.queue_id;
    forward.send_runtime_event.exception_mask = kWaveAbort;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0);
  } else {
    EXPECT_TRUE(publisher->signal_queue_exception(create.queue_id, process->process_id(),
                                                  kWaveAbort, /*publish_interrupt=*/false));
    EXPECT_TRUE(publisher->publish_queue_exception(create.queue_id, process->process_id(),
                                                   kWaveAbort, /*wait_for_ack=*/false));
  }
  EXPECT_EQ(vm_read64(kExceptionStatusAddress, process->process_id()), kWaveAbort);
  for (size_t index = 0; index < events.size(); ++index) {
    kfd_event_data event{};
    event.event_id = events[index].event_id;
    event.signal_event_data.last_event_age = 1;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&event);
    wait.num_events = 1;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    EXPECT_EQ(wait.wait_result,
              index == 0 ? KFD_IOC_WAIT_RESULT_COMPLETE : KFD_IOC_WAIT_RESULT_TIMEOUT);
    if (index == 0 && wait.wait_result != KFD_IOC_WAIT_RESULT_COMPLETE) {
      // A failing publication must still release the parked test thread.
      kfd_ioctl_destroy_event_args destroy_event{};
      destroy_event.event_id = events[0].event_id;
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_EVENT, &destroy_event), 0);
      continue;
    }
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_TIMEOUT);
  }
  runtime_handler.join();
  EXPECT_EQ(runtime_result, 0);
  EXPECT_EQ(runtime_wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
  EXPECT_EQ(observed_status, kWaveAbort);
  EXPECT_EQ(mailboxes[events[0].event_slot_index], UINT64_MAX);
  EXPECT_EQ(mailboxes[events[1].event_slot_index], events[1].event_id);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver_->munmap(process->process_id(), page, 4096), 0);
}

TEST_P(KfdAqlPm4Test, SoftwareQueueExceptionSignalsUnmarkedEvent) {
  check_software_queue_exception_event(GetParam().gpu_id, false);
}

TEST_P(KfdAqlPm4Test, DebuggerForwardedExceptionSignalsUnmarkedEvent) {
  check_software_queue_exception_event(GetParam().gpu_id, true);
}

TEST_P(KfdNativePm4Test, SoftwareQueueExceptionSignalsUnmarkedEvent) {
  check_software_queue_exception_event(GetParam().gpu_id, false);
}

TEST_P(KfdNativePm4Test, DebuggerForwardedExceptionSignalsUnmarkedEvent) {
  check_software_queue_exception_event(GetParam().gpu_id, true);
}

TEST_F(KfdIoctlCdna5Test, SoftwareQueueExceptionSignalsUnmarkedEvent) {
  check_software_queue_exception_event(kCdna5GpuId, false);
}

TEST_F(KfdIoctlCdna5Test, DebuggerForwardedExceptionSignalsUnmarkedEvent) {
  check_software_queue_exception_event(kCdna5GpuId, true);
}

TEST_F(KfdIoctlCdna5Test, DebuggerForwardsQueueExceptionsWithoutRuntimeAcknowledgment) {
  constexpr uint64_t kExceptionStatusAddress = 0x600900000ULL;
  constexpr uint32_t kExceptionEventId = 84;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  constexpr uint64_t kMathError = KFD_EC_MASK(EC_QUEUE_WAVE_MATH_ERROR);
  using Page = std::array<uint8_t, 4096>;
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) Page ring{};
  alignas(4096) Page cwsr{};
  Page exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
              sizeof(kExceptionStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  enable.enable.exception_mask = kWaveAbort | kMathError;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  // An immediate deadline makes the old acknowledgment requirement fail
  // deterministically without a wall-clock assertion or a one-second wait.
  soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
    cp->set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds(0));
  });
  std::vector<uint64_t> delivered;
  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    if (event_id != kExceptionEventId) {
      return;
    }
    EXPECT_EQ(process_id, driver_->local_process_id());
    delivered.push_back(vm_read64(kExceptionStatusAddress, process_id));
    // ROCr clears the signal and removes its async handler after the first
    // fatal exception. Later waves still forward their stops to this queue.
    if (delivered.size() == 1) {
      (void)vm_write64(kExceptionStatusAddress, 0, process_id);
    }
  });
  struct ObserverGuard {
    rocjitsu::SimulatedKfd *driver;
    ~ObserverGuard() { driver->set_interrupt_callback_for_testing(nullptr); }
  } observer_guard{driver_};

  kfd_ioctl_dbg_trap_args forward{};
  forward.pid = static_cast<uint32_t>(getpid());
  forward.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
  forward.send_runtime_event.gpu_id = kCdna5GpuId;
  forward.send_runtime_event.queue_id = create.queue_id;
  forward.send_runtime_event.exception_mask = kWaveAbort;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0);
  EXPECT_EQ(vm_read64(kExceptionStatusAddress, driver_->local_process_id()), 0u);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0);
  EXPECT_EQ(vm_read64(kExceptionStatusAddress, driver_->local_process_id()), kWaveAbort);
  forward.send_runtime_event.exception_mask = kMathError;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0);
  EXPECT_EQ(delivered, (std::vector<uint64_t>{kWaveAbort, kWaveAbort, kWaveAbort | kMathError}));
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    EXPECT_TRUE(
        cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
  });

  // Runtime-owned delivery still requires acknowledgment before releasing its
  // retained debugger fallback. The debugger ioctl's contract is different.
  EXPECT_FALSE(driver_->signal_runtime_queue_exception_for_testing(
      kCdna5GpuId, create.queue_id, driver_->local_process_id(), kWaveAbort));
  const size_t delivered_before_unmap = delivered.size();
  process->unmap_pages(kExceptionStatusAddress, exception_page.size());
  EXPECT_LT(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0)
      << "a live queue with inaccessible exception storage must not report publication success";
  EXPECT_EQ(delivered.size(), delivered_before_unmap);

  // KFD accepts a late forwarding request for a queue already destroyed by
  // the runtime; there is no live queue to signal or storage to touch.
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward), 0);
  EXPECT_EQ(delivered.size(), delivered_before_unmap);
}

TEST_F(KfdIoctlCdna5Test, RuntimeExceptionFanoutCanDrainPendingCuNotification) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  using Page = std::array<uint8_t, 4096>;
  ASSERT_EXIT(
      {
        alarm(5);
        constexpr uint64_t kExceptionStatusAddress = 0x600900000ULL;
        constexpr uint32_t kExceptionEventId = 79;
        constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
        constexpr uint64_t kWaveTrap = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);

        alignas(rocjitsu::amdgpu::kAqlPacketBytes) Page ring{};
        alignas(4096) Page cwsr{};
        Page exception_page{};
        auto process = driver_->find_process(driver_->local_process_id());
        if (!process) {
          _exit(1);
        }
        process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
        std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
                    sizeof(kExceptionStatusAddress));
        std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
                    sizeof(kExceptionEventId));

        alignas(4096) amd_queue_v2_t queue_descriptor{};
        driver_->find_process(driver_->local_process_id())
            ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                        sizeof(queue_descriptor));
        volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
        volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
        kfd_ioctl_create_queue_args create{};
        create.gpu_id = kCdna5GpuId;
        create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
        create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
        create.ring_size = static_cast<uint32_t>(ring.size());
        create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
        create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
        create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
        create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
        if (driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create) != 0) {
          _exit(2);
        }

        auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();

        driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
          if (event_id == kExceptionEventId) {
            (void)vm_write64(kExceptionStatusAddress, 0, process_id);
          }
        });

        std::promise<void> flush_boundary;
        auto flush_boundary_future = flush_boundary.get_future();
        std::promise<void> release_flush;
        auto release_flush_future = release_flush.get_future().share();
        cu->set_notification_flush_hook_for_testing([&] {
          flush_boundary.set_value();
          release_flush_future.wait();
        });
        auto pending = std::async(std::launch::async, [&] {
          return cu->defer_queue_exception_for_testing(create.queue_id, driver_->local_process_id(),
                                                       kWaveAbort);
        });
        if (flush_boundary_future.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
          _exit(3);
        }

        auto fanout = std::async(std::launch::async, [&] {
          return driver_->signal_runtime_queue_exception_for_testing(
              kCdna5GpuId, create.queue_id, driver_->local_process_id(), kWaveTrap);
        });
        if (fanout.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
          _exit(4);
        }
        if (!fanout.get()) {
          _exit(5);
        }

        release_flush.set_value();
        if (pending.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
          _exit(6);
        }
        if (!pending.get()) {
          _exit(7);
        }
        _exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(KfdIoctlCdna5Test, RuntimeExceptionPublicationDoesNotBlockIndependentQueue) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  using Page = std::array<uint8_t, 4096>;
  ASSERT_EXIT(
      {
        alarm(5);
        constexpr uint64_t kFirstStatusAddress = 0x600900000ULL;
        constexpr uint64_t kSecondStatusAddress = 0x600901000ULL;
        constexpr uint32_t kFirstEventId = 80;
        constexpr uint32_t kSecondEventId = 81;
        constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);

        alignas(rocjitsu::amdgpu::kAqlPacketBytes) Page first_ring{};
        alignas(rocjitsu::amdgpu::kAqlPacketBytes) Page second_ring{};
        alignas(4096) Page first_cwsr{};
        alignas(4096) Page second_cwsr{};
        Page first_status{};
        Page second_status{};
        auto process = driver_->find_process(driver_->local_process_id());
        if (!process) {
          _exit(1);
        }
        process->map_pages(kFirstStatusAddress, first_status.data(), first_status.size());
        process->map_pages(kSecondStatusAddress, second_status.data(), second_status.size());

        auto prepare_header = [](Page &cwsr, uint64_t status_address, uint32_t event_id) {
          std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &status_address, sizeof(status_address));
          std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &event_id,
                      sizeof(event_id));
        };
        prepare_header(first_cwsr, kFirstStatusAddress, kFirstEventId);
        prepare_header(second_cwsr, kSecondStatusAddress, kSecondEventId);

        alignas(4096) amd_queue_v2_t first_queue_descriptor{};
        driver_->find_process(driver_->local_process_id())
            ->map_pages(reinterpret_cast<uint64_t>(&first_queue_descriptor),
                        &first_queue_descriptor, sizeof(first_queue_descriptor));
        volatile uint64_t &first_read_pointer = first_queue_descriptor.read_dispatch_id;
        volatile uint64_t &first_write_pointer = first_queue_descriptor.write_dispatch_id;
        alignas(4096) amd_queue_v2_t second_queue_descriptor{};
        driver_->find_process(driver_->local_process_id())
            ->map_pages(reinterpret_cast<uint64_t>(&second_queue_descriptor),
                        &second_queue_descriptor, sizeof(second_queue_descriptor));
        volatile uint64_t &second_read_pointer = second_queue_descriptor.read_dispatch_id;
        volatile uint64_t &second_write_pointer = second_queue_descriptor.write_dispatch_id;
        auto create_queue = [&](Page &ring, Page &cwsr, volatile uint64_t &read_pointer,
                                volatile uint64_t &write_pointer) {
          kfd_ioctl_create_queue_args create{};
          create.gpu_id = kCdna5GpuId;
          create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
          create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
          create.ring_size = static_cast<uint32_t>(ring.size());
          create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
          create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
          create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
          create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
          if (driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create) != 0) {
            return uint32_t{0};
          }
          return create.queue_id;
        };
        const uint32_t first_queue =
            create_queue(first_ring, first_cwsr, first_read_pointer, first_write_pointer);
        const uint32_t second_queue =
            create_queue(second_ring, second_cwsr, second_read_pointer, second_write_pointer);
        if (first_queue == 0 || second_queue == 0) {
          _exit(2);
        }

        std::promise<void> first_callback;
        auto first_callback_future = first_callback.get_future();
        std::promise<void> release_first;
        auto release_first_future = release_first.get_future().share();
        driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
          if (event_id == kFirstEventId) {
            first_callback.set_value();
            release_first_future.wait();
            (void)vm_write64(kFirstStatusAddress, 0, process_id);
          } else if (event_id == kSecondEventId) {
            (void)vm_write64(kSecondStatusAddress, 0, process_id);
          }
        });

        auto first = std::async(std::launch::async, [&] {
          return driver_->signal_runtime_queue_exception_for_testing(
              kCdna5GpuId, first_queue, driver_->local_process_id(), kWaveAbort);
        });
        if (first_callback_future.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
          _exit(3);
        }

        auto second = std::async(std::launch::async, [&] {
          return driver_->signal_runtime_queue_exception_for_testing(
              kCdna5GpuId, second_queue, driver_->local_process_id(), kWaveAbort);
        });
        if (second.wait_for(std::chrono::milliseconds(250)) != std::future_status::ready) {
          _exit(4);
        }
        if (!second.get()) {
          _exit(5);
        }

        release_first.set_value();
        if (first.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
          _exit(6);
        }
        if (!first.get()) {
          _exit(7);
        }
        _exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(KfdIoctlCdna5Test, ConcurrentRuntimeExceptionPublicationReclaimsQueueLock) {
  constexpr uint64_t kExceptionStatusAddress = 0x600900000ULL;
  constexpr uint32_t kExceptionEventId = 82;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) std::array<uint8_t, 4096> cwsr{};
  std::array<uint8_t, 4096> exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
              sizeof(kExceptionStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

  alignas(4096) amd_queue_v2_t queue_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                  sizeof(queue_descriptor));
  volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
  volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    if (event_id == kExceptionEventId) {
      (void)vm_write64(kExceptionStatusAddress, 0, process_id);
    }
  });

  std::thread::id first_thread;
  struct CleanupHandshake {
    std::mutex mutex;
    std::condition_variable cv;
    bool first_before = false;
    bool second_before = false;
    bool first_finished = false;
    bool release_first = false;
    bool abort = false;
    bool timed_out = false;
  } handshake;
  driver_->set_queue_exception_cleanup_hook_for_testing([&](bool after_cleanup) {
    const bool first = std::this_thread::get_id() == first_thread;
    std::unique_lock<std::mutex> lock(handshake.mutex);
    if (!after_cleanup && first) {
      handshake.first_before = true;
      handshake.cv.notify_all();
      if (!handshake.cv.wait_for(lock, std::chrono::seconds(1),
                                 [&] { return handshake.second_before || handshake.abort; })) {
        handshake.timed_out = true;
      }
    } else if (!after_cleanup) {
      handshake.second_before = true;
      handshake.cv.notify_all();
      if (!handshake.cv.wait_for(lock, std::chrono::seconds(1),
                                 [&] { return handshake.first_finished || handshake.abort; })) {
        handshake.timed_out = true;
      }
    } else if (first) {
      handshake.first_finished = true;
      handshake.cv.notify_all();
      if (!handshake.cv.wait_for(lock, std::chrono::seconds(1),
                                 [&] { return handshake.release_first || handshake.abort; })) {
        handshake.timed_out = true;
      }
    }
  });

  auto abort_handshake = [&] {
    std::lock_guard<std::mutex> lock(handshake.mutex);
    handshake.abort = true;
    handshake.release_first = true;
    handshake.cv.notify_all();
  };

  auto first = std::async(std::launch::async, [&] {
    first_thread = std::this_thread::get_id();
    return driver_->signal_runtime_queue_exception_for_testing(
        kCdna5GpuId, create.queue_id, driver_->local_process_id(), kWaveAbort);
  });
  {
    std::unique_lock<std::mutex> lock(handshake.mutex);
    if (!handshake.cv.wait_for(lock, std::chrono::seconds(1),
                               [&] { return handshake.first_before; })) {
      lock.unlock();
      abort_handshake();
      EXPECT_EQ(first.wait_for(std::chrono::seconds(2)), std::future_status::ready);
      if (first.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        first.get();
      }
      driver_->set_queue_exception_cleanup_hook_for_testing({});
      FAIL() << "first publisher did not reach registry cleanup";
    }
  }

  auto second = std::async(std::launch::async, [&] {
    return driver_->signal_runtime_queue_exception_for_testing(
        kCdna5GpuId, create.queue_id, driver_->local_process_id(), kWaveAbort);
  });
  if (second.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
    abort_handshake();
    EXPECT_EQ(first.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(second.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    if (first.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      first.get();
    }
    if (second.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      second.get();
    }
    driver_->set_queue_exception_cleanup_hook_for_testing({});
    FAIL() << "second publisher did not finish while the first retained its lock reference";
  }

  const bool second_published = second.get();
  if (!second_published) {
    abort_handshake();
  }
  EXPECT_TRUE(second_published);
  // The first publisher remains alive after its release check. A weak-pointer
  // registry lets both publishers see the other's strong reference and leaves
  // this entry expired but present; the explicit user count erases it here.
  EXPECT_EQ(driver_->queue_exception_lock_count_for_testing(), 0u);
  {
    std::lock_guard<std::mutex> lock(handshake.mutex);
    handshake.release_first = true;
    handshake.cv.notify_all();
  }
  EXPECT_TRUE(first.get());
  EXPECT_FALSE(handshake.timed_out);
  driver_->set_queue_exception_cleanup_hook_for_testing({});
}

TEST_P(KfdIoctlPreGfx12TrapTest, ProfilingCompletionAndQueueExceptionUseDistinctSendSites) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600001000ULL;
  constexpr uint32_t kExceptionEventId = 41;

  std::array<uint8_t, 4096> code_page{};
  std::array<uint8_t, 4096> trap_handler_page{};
  alignas(4096) std::array<uint8_t, 4096> cwsr{};
  alignas(4096) std::array<uint8_t, 4096> exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kTrapHandlerAddress, trap_handler_page.data(), trap_handler_page.size());
  const uint64_t exception_status_address = reinterpret_cast<uint64_t>(exception_page.data());
  process->map_pages(exception_status_address, exception_page.data(), exception_page.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &exception_status_address,
              sizeof(exception_status_address));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = GetParam().gpu_id;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  ASSERT_NE(cu, nullptr);

  std::atomic<bool> delivered = false;
  driver_->set_interrupt_callback_for_testing([&](uint32_t, uint32_t event_id) {
    if (event_id == kExceptionEventId) {
      delivered.store(true, std::memory_order_release);
      (void)vm_write64(exception_status_address, 0, driver_->local_process_id());
    }
  });
  struct ObserverGuard {
    rocjitsu::SimulatedKfd *driver;
    rocjitsu::amdgpu::CommandProcessor *cp;
    uint32_t queue_id = 0;
    ~ObserverGuard() {
      if (queue_id != 0) {
        kfd_ioctl_destroy_queue_args destroy{};
        destroy.queue_id = queue_id;
        driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
      }
      driver->set_interrupt_callback_for_testing(nullptr);
    }
  } observer_guard{driver_, cp};

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                  sizeof(queue_descriptor));
  volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
  volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = GetParam().gpu_id;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  observer_guard.queue_id = create.queue_id;

  const uint32_t handler[] = {
      GetParam().profiling_move,    // s_mov_b32 m0, ttmp7 (profiling event id)
      0xBF800000u,                  // s_nop 0
      GetParam().sendmsg_interrupt, // s_sendmsg sendmsg(MSG_INTERRUPT)
      GetParam().exception_move,    // s_mov_b32 m0, ttmp3 (packed queue exception)
      0xBF800000u,                  // s_nop 0
      GetParam().sendmsg_interrupt, // s_sendmsg sendmsg(MSG_INTERRUPT)
  };
  (void)vm_write32(kKernelAddress, GetParam().trap, driver_->local_process_id());
  for (uint32_t i = 0; i < std::size(handler); ++i) {
    (void)vm_write32(kTrapHandlerAddress + i * sizeof(uint32_t), handler[i],
                     driver_->local_process_id());
  }

  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  cu->step(); // Enter the pre-GFX12 trap handler.
  // Make every register-value heuristic ambiguous: the profiling path's live
  // value equals both saved-M0 candidates, while both architecture-specific
  // provenance markers are present.
  wave->set_ttmp(7, 0x400u);
  wave->set_ttmp(2, 0x400u);
  wave->set_ttmp(6, 0x400u);
  wave->set_ttmp(13, 0x400u);
  wave->set_ttmp(11, wave->ttmp(11) | (1u << 22));
  wave->set_ttmp(13, wave->ttmp(13) | (1u << 21));
  cu->step(); // s_mov_b32 m0, ttmp7
  EXPECT_EQ(wave->m0(), 0x400u);
  cu->step(); // s_nop
  cu->step(); // Send the profiling completion from its distinct site.

  EXPECT_FALSE(delivered.load(std::memory_order_acquire));
  EXPECT_FALSE(
      cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
  // Model a concurrent exception after send_signal changed its scratch state.
  // The profiling marker remains set and saved-M0 values now differ, so only
  // the actual send site reliably identifies this as a queue exception.
  wave->set_ttmp(2, 0x400u);
  wave->set_ttmp(6, 0x55u);
  wave->set_ttmp(13, wave->ttmp(13) | 0x800u);
  wave->set_ttmp(3, 0x407u);
  cu->step(); // s_mov_b32 m0, ttmp3
  EXPECT_EQ(wave->m0(), 0x407u);
  cu->step(); // s_nop
  cu->step(); // Route the queue exception from its distinct site.
  EXPECT_TRUE(delivered.load(std::memory_order_acquire));
  EXPECT_TRUE(cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
}

INSTANTIATE_TEST_SUITE_P(
    PreGfx12Architectures, KfdIoctlPreGfx12TrapTest,
    ::testing::Values(PreGfx12TrapParam{"Gfx90a", CDNA2_CONFIG_PATH.c_str(), kCdna2GpuId,
                                        0xBEFC0073u, 0xBEFC006Fu, 0xBF900001u, 0xBF920001u},
                      PreGfx12TrapParam{"Gfx950", CONFIG_PATH.c_str(), kGpuId, 0xBEFC0073u,
                                        0xBEFC006Fu, 0xBF900001u, 0xBF920001u},
                      PreGfx12TrapParam{"Gfx1100", RDNA3_CONFIG_PATH.c_str(), kRdna3GpuId,
                                        0xBEFD0073u, 0xBEFD006Fu, 0xBFB60001u, 0xBF900001u}),
    [](const ::testing::TestParamInfo<PreGfx12TrapParam> &info) { return info.param.name; });

} // namespace rocjitsu::kfd_test
