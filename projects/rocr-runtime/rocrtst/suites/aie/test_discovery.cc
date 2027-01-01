/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Discovery tests for AIE agents: what initializing the runtime may and may not do to the NPU.
//
// An idle NPU is runtime suspended, and resuming it takes on the order of 100 ms. Most processes
// that initialize the runtime never use the NPU, so discovery must not resume it: the agent is
// listed from what sysfs says, and the device is asked for anything only once the agent is used.
//
// Self-contained: needs no AIE kernel artifacts.

#include <chrono>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "aie_test_env.h"

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

constexpr uint16_t kAmdPciVendorId = 0x1022;

/// @brief Runtime power management state of an AMD accel device, as sysfs reports it.
class DevicePower {
 public:
  /// @brief Finds the first accel device with AMD's PCI vendor ID.
  /// @return whether there is one
  bool Find() {
    for (int minor = 0; minor < 64; ++minor) {
      const std::string device = "/sys/class/accel/accel" + std::to_string(minor) + "/device";
      std::ifstream vendor_file(device + "/vendor");
      uint16_t vendor = 0;
      if (vendor_file.good() && (vendor_file >> std::hex >> vendor) && vendor == kAmdPciVendorId) {
        power_dir_ = device + "/power";
        return true;
      }
    }
    return false;
  }

  /// @brief "active", "suspended", "suspending" or "resuming"; empty if it cannot be read.
  std::string Status() const { return ReadWord("runtime_status"); }

  /// @brief Whether the kernel is allowed to runtime suspend the device at all.
  bool SuspendAllowed() const { return ReadWord("control") == "auto"; }

  /// @brief How long the device stays active after its last use before it is suspended.
  std::chrono::milliseconds AutosuspendDelay() const {
    const std::string delay = ReadWord("autosuspend_delay_ms");
    return std::chrono::milliseconds(delay.empty() ? 0 : std::stol(delay));
  }

  /// @brief Waits for the device to be suspended.
  /// @return whether it was suspended before @p timeout ran out
  bool WaitSuspended(std::chrono::milliseconds timeout) const {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (Status() != "suspended") {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return true;
  }

 private:
  std::string ReadWord(const char* attribute) const {
    std::ifstream file(power_dir_ + "/" + attribute);
    std::string word;
    file >> word;
    return word;
  }

  std::string power_dir_;
};

hsa_status_t CountPools(hsa_amd_memory_pool_t pool, void* data) {
  size_t size = 0;
  const hsa_status_t status =
      hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &size);
  if (status != HSA_STATUS_SUCCESS) {
    return status;
  }
  ++*static_cast<int*>(data);
  return HSA_STATUS_SUCCESS;
}

}  // namespace

// A process that initializes the runtime and shuts it down without touching the AIE agent, which
// is what a GPU-only program does, must not resume the NPU at any point.
TEST(Discovery, InitAndShutDownLeaveDeviceSuspended) {
  DevicePower power;
  if (!power.Find()) {
    GTEST_SKIP() << "No AMD accel device found; skipping test";
  }
  if (!power.SuspendAllowed()) {
    GTEST_SKIP() << "Runtime power management is disabled for the NPU; skipping test";
  }
  if (!power.WaitSuspended(power.AutosuspendDelay() + std::chrono::seconds(10))) {
    GTEST_SKIP() << "The NPU did not suspend (in use by another process?); skipping test";
  }

  ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);
  EXPECT_EQ(power.Status(), "suspended") << "hsa_init() resumed the NPU";
  EXPECT_EQ(hsa_shut_down(), HSA_STATUS_SUCCESS);
  EXPECT_EQ(power.Status(), "suspended") << "hsa_shut_down() resumed the NPU";
}

// Initializing the runtime, enumerating the AIE agent, reading its properties and memory pools,
// and shutting the runtime down again must leave a suspended NPU suspended. Using the agent
// afterwards must still work: creating a queue resumes the device on demand.
TEST(Discovery, InitDoesNotResumeDevice) {
  DevicePower power;
  if (!power.Find()) {
    GTEST_SKIP() << "No AMD accel device found; skipping test";
  }
  if (!power.SuspendAllowed()) {
    GTEST_SKIP() << "Runtime power management is disabled for the NPU; skipping test";
  }
  // The device may have just been used, by an earlier test for instance. Give it its autosuspend
  // delay, and some slack, to go idle.
  if (!power.WaitSuspended(power.AutosuspendDelay() + std::chrono::seconds(10))) {
    GTEST_SKIP() << "The NPU did not suspend (in use by another process?); skipping test";
  }

  ASSERT_EQ(hsa_init(), HSA_STATUS_SUCCESS);

  std::vector<hsa_agent_t> aie_agents;
  ASSERT_EQ(hsa_iterate_agents(aie_test::discover_agents<HSA_DEVICE_TYPE_AIE>, &aie_agents),
            HSA_STATUS_SUCCESS);
  ASSERT_FALSE(aie_agents.empty()) << "the NPU was not listed as an AIE agent";
  const hsa_agent_t agent = aie_agents.front();

  char name[64] = {};
  EXPECT_EQ(hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name), HSA_STATUS_SUCCESS);
  EXPECT_NE(name[0], '\0');
  uint32_t queue_size = 0;
  EXPECT_EQ(hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size),
            HSA_STATUS_SUCCESS);
  EXPECT_NE(queue_size, 0u);
  int pools = 0;
  EXPECT_EQ(hsa_amd_agent_iterate_memory_pools(agent, CountPools, &pools), HSA_STATUS_SUCCESS);
  EXPECT_GT(pools, 0);

  EXPECT_EQ(power.Status(), "suspended")
      << "initializing the runtime and enumerating the AIE agent resumed the NPU";

  // The device work that discovery leaves out happens here instead.
  hsa_queue_t* queue = nullptr;
  ASSERT_EQ(
      hsa_queue_create(agent, queue_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, 0, 0, &queue),
      HSA_STATUS_SUCCESS);
  EXPECT_EQ(hsa_queue_destroy(queue), HSA_STATUS_SUCCESS);

  EXPECT_EQ(hsa_shut_down(), HSA_STATUS_SUCCESS);
}
