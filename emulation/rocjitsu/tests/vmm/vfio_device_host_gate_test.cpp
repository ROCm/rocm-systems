// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/scratch_pci_device.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "rocjitsu/vmm/vfu/vfio_device_host.h"
#include "rocjitsu/vmm/vfu/vfio_target_grants.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <ostream>
#include <shared_mutex>
#include <thread>

namespace rocjitsu::test {

/// @brief Reaches the gate and the window record of a host that serves nobody.
class VfioDeviceHostTestAccess {
public:
  /// @brief Stand where a copy that bypasses the library stands.
  [[nodiscard]] static std::shared_lock<util::DistributedSharedMutex>
  enter_mapped_copy(VfioDeviceHost &host) {
    return host.mapped_gate_.lock_shared();
  }

  /// @brief How many threads are waiting for the copies to leave.
  [[nodiscard]] static uint64_t waiting_for_mapped_copies(const VfioDeviceHost &host) {
    return host.mapped_gate_.blocked_writers();
  }

  /// @brief Stand in for a client, which a host address is recorded only for.
  static void mark_client_attached(VfioDeviceHost &host) {
    const std::lock_guard lock(host.state_mutex_);
    host.attached_ = true;
  }

  /// @brief What a copy that bypasses the library would find at @p guest_phys.
  [[nodiscard]] static std::byte *mapped_span(const VfioDeviceHost &host, uint64_t guest_phys,
                                              std::size_t length) {
    const std::shared_lock gate = host.mapped_gate_.lock_shared();
    return host.guest_regions_.host_span(guest_phys, length, simdojo::DmaAccess::Read);
  }

  [[nodiscard]] static std::size_t recorded_windows(const VfioDeviceHost &host) {
    const std::lock_guard lock(host.state_mutex_);
    return host.guest_regions_.size();
  }
};

} // namespace rocjitsu::test

namespace {

using rocjitsu::VfioDeviceHost;
using rocjitsu::test::VfioDeviceHostTestAccess;

constexpr simdojo::PciId kTestId = {.vendor = 0x1002,
                                    .device = 0x1250,
                                    .subsys_vendor = 0x1002,
                                    .subsys = 0x0000,
                                    .cls = 0x12,
                                    .subcls = 0x00,
                                    .prog_if = 0x00,
                                    .revision = 0x00};

constexpr uint64_t kWindowBase = 0x10000;
constexpr uint64_t kWindowLength = 0x1000;

/// @brief How long a thread is given to finish or to be seen waiting.
/// @details Only a host that does neither runs into it, so it bounds a broken
/// run rather than deciding a healthy one.
constexpr std::chrono::seconds kDeadline{30};

simdojo::DmaRegion window() {
  return {.guest_phys = kWindowBase,
          .length = kWindowLength,
          .access = simdojo::DmaAccess::Read | simdojo::DmaAccess::Write};
}

/// @brief What became of a change to the window record made while a copy was
/// inside the gate.
enum class Change {
  Finished, ///< It returned with the copy still inside.
  Waited,   ///< It was seen waiting for the copy, and finished once the copy left.
  Overran,  ///< It waited at the gate and still finished with the copy inside.
  Stuck     ///< It neither finished nor waited before the deadline.
};

std::ostream &operator<<(std::ostream &out, Change change) {
  switch (change) {
  case Change::Finished:
    return out << "finished with the copy still inside";
  case Change::Waited:
    return out << "waited for the copy to leave";
  case Change::Overran:
    return out << "waited at the gate, yet finished with the copy still inside";
  case Change::Stuck:
    return out << "neither finished nor waited";
  }
  return out << "unknown";
}

/// @brief Run @p change on another thread while this one stands inside the
/// gate as a copy would, and report whether the change had to wait for it.
/// @details Waiting is read from the gate's own count of blocked writers, so a
/// change that never takes the gate cannot be mistaken for one that was merely
/// slow to reach it.
Change change_during_a_mapped_copy(VfioDeviceHost &host, const std::function<void()> &change) {
  std::shared_lock copy = VfioDeviceHostTestAccess::enter_mapped_copy(host);
  std::atomic<bool> finished{false};
  std::thread changer([&] {
    change();
    finished.store(true, std::memory_order_release);
  });

  Change outcome = Change::Stuck;
  const auto deadline = std::chrono::steady_clock::now() + kDeadline;
  while (std::chrono::steady_clock::now() < deadline) {
    if (finished.load(std::memory_order_acquire)) {
      outcome = Change::Finished;
      break;
    }
    if (VfioDeviceHostTestAccess::waiting_for_mapped_copies(host) != 0) {
      // The copy is still inside, so a change that waits for it cannot finish.
      outcome = finished.load(std::memory_order_acquire) ? Change::Overran : Change::Waited;
      break;
    }
    std::this_thread::yield();
  }
  copy.unlock();
  changer.join();
  return outcome;
}

// A function served in a group reaches guest memory only through the library,
// under the lock its window callbacks already hold. No copy stands inside the
// gate there, so recording or withdrawing a window does not take it: the
// exclusive side locks every reader shard, and a guest that shares memory page
// by page would pay that for each of its windows.
TEST(VfioDeviceHostGate, AGroupedHostChangesItsWindowsWithoutTheGate) {
  rocjitsu::ScratchPciDevice device("scratch", kTestId, nullptr);
  rocjitsu::VfioTargetGrants grants(2);
  auto fabric = rocjitsu::PeerMemoryFabric::create({});
  ASSERT_NE(fabric, nullptr);
  VfioDeviceHost host("unserved.sock", device);
  ASSERT_TRUE(host.enable_target_grants(grants, 0, 0, *fabric));

  EXPECT_EQ(
      change_during_a_mapped_copy(host, [&] { EXPECT_TRUE(host.record_guest_region(window())); }),
      Change::Finished);
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(host), 1u);

  EXPECT_EQ(change_during_a_mapped_copy(host, [&] { host.forget_guest_region(window()); }),
            Change::Finished);
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(host), 0u);

  ASSERT_TRUE(host.record_guest_region(window()));
  EXPECT_EQ(change_during_a_mapped_copy(host, [&] { host.detach(); }), Change::Finished);
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(host), 0u);
}

// A standalone host copies straight to a mapped window, and the library unmaps
// a window as soon as the callback that withdraws it returns. Every change to
// the record therefore waits for the copies inside the gate to leave.
TEST(VfioDeviceHostGate, AStandaloneHostWaitsOutMappedCopies) {
  rocjitsu::ScratchPciDevice device("scratch", kTestId, nullptr);
  VfioDeviceHost host("unserved.sock", device);

  EXPECT_EQ(
      change_during_a_mapped_copy(host, [&] { EXPECT_TRUE(host.record_guest_region(window())); }),
      Change::Waited);
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(host), 1u);

  EXPECT_EQ(change_during_a_mapped_copy(host, [&] { host.forget_guest_region(window()); }),
            Change::Waited);
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(host), 0u);

  ASSERT_TRUE(host.record_guest_region(window()));
  EXPECT_EQ(change_during_a_mapped_copy(host, [&] { host.detach(); }), Change::Waited);
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(host), 0u);
}

// Nothing on a grouped host waits for a copy to leave a window, so nothing
// there may be handed an address to copy to: the window is recorded, but only
// the library can reach it.
TEST(VfioDeviceHostGate, AGroupedHostRecordsNoAddressToCopyTo) {
  std::array<std::byte, kWindowLength> memory{};

  rocjitsu::ScratchPciDevice standalone_device("scratch", kTestId, nullptr);
  VfioDeviceHost standalone("unserved.sock", standalone_device);
  VfioDeviceHostTestAccess::mark_client_attached(standalone);
  ASSERT_TRUE(standalone.record_guest_region(window(), memory.data()));
  ASSERT_EQ(VfioDeviceHostTestAccess::mapped_span(standalone, kWindowBase, kWindowLength),
            memory.data())
      << "a host that keeps no address at all would prove nothing below";

  rocjitsu::ScratchPciDevice grouped_device("scratch", kTestId, nullptr);
  rocjitsu::VfioTargetGrants grants(2);
  auto fabric = rocjitsu::PeerMemoryFabric::create({});
  ASSERT_NE(fabric, nullptr);
  VfioDeviceHost grouped("unserved.sock", grouped_device);
  ASSERT_TRUE(grouped.enable_target_grants(grants, 0, 0, *fabric));
  VfioDeviceHostTestAccess::mark_client_attached(grouped);
  ASSERT_TRUE(grouped.record_guest_region(window(), memory.data()));
  EXPECT_EQ(VfioDeviceHostTestAccess::recorded_windows(grouped), 1u);
  EXPECT_EQ(VfioDeviceHostTestAccess::mapped_span(grouped, kWindowBase, kWindowLength), nullptr);
}

} // namespace
