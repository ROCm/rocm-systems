// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU APIs called from several threads, each for its own socket. The sockets and the ESMI calls
// behind the APIs are fake, so no EPYC, HSMP driver or root is needed.

#ifdef ENABLE_ESMI_LIB
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "e_smi/e_smi.h"
#include "test_fixture_utils.h"

namespace {
std::atomic<bool> use_fake_esmi{false};
std::atomic<int> caps_for_another_socket{0};
}  // namespace

extern "C" {
decltype(esmi_first_online_core_on_socket) __real_esmi_first_online_core_on_socket;
decltype(esmi_first_online_core_on_socket) __wrap_esmi_first_online_core_on_socket;
// Answers with the socket it was asked about.
esmi_status_t __wrap_esmi_first_online_core_on_socket(uint32_t socket, uint32_t* core) {
  if (!use_fake_esmi) return __real_esmi_first_online_core_on_socket(socket, core);
  *core = socket;
  return ESMI_SUCCESS;
}
decltype(esmi_socket_power_cap_set) __real_esmi_socket_power_cap_set;
decltype(esmi_socket_power_cap_set) __wrap_esmi_socket_power_cap_set;
// The test passes the socket as the cap, so the two differ when a call reaches the wrong socket.
esmi_status_t __wrap_esmi_socket_power_cap_set(uint32_t socket, uint32_t cap) {
  if (!use_fake_esmi) return __real_esmi_socket_power_cap_set(socket, cap);
  if (socket != cap) ++caps_for_another_socket;
  return ESMI_SUCCESS;
}
}  // extern "C"

namespace {

TEST(SystemUnit, CpuApisKeepToTheirOwnSocketOnSeveralThreads) {
  constexpr uint32_t kSockets = 8;
  constexpr int kCallsPerThread = 50000;
  ScopedAmdsmiInit init;
  // Registered before the threads start: the registry is not theirs to change.
  std::vector<std::unique_ptr<amd::smi::AMDSmiProcessor>> cpus;
  std::vector<std::unique_ptr<amd::smi::testing::ScopedProcessorRegistration>> handles;
  for (uint32_t socket = 0; socket < kSockets; ++socket) {
    cpus.push_back(
        std::make_unique<amd::smi::AMDSmiProcessor>(AMDSMI_PROCESSOR_TYPE_AMD_CPU, socket));
    handles.push_back(
        std::make_unique<amd::smi::testing::ScopedProcessorRegistration>(cpus.back().get()));
  }
  use_fake_esmi = true;
  caps_for_another_socket = 0;

  // Without the fake, the setter below would reach the machine's own CPUs.
  uint32_t last = UINT32_MAX;
  ASSERT_EQ(amdsmi_first_online_core_on_cpu_socket(handles.back()->handle(), &last),
            AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(last, kSockets - 1);

  std::atomic<int> wrong{0};
  std::atomic<int> thrown{0};
  std::vector<std::thread> threads;
  for (uint32_t socket = 0; socket < kSockets; ++socket) {
    threads.emplace_back([&, socket] {
      for (int i = 0; i < kCallsPerThread; ++i) {
        try {
          uint32_t core = UINT32_MAX;
          const auto status =
              amdsmi_first_online_core_on_cpu_socket(handles[socket]->handle(), &core);
          if (status != AMDSMI_STATUS_SUCCESS || core != socket) ++wrong;
          if (amdsmi_set_cpu_socket_power_cap(handles[socket]->handle(), socket) !=
              AMDSMI_STATUS_SUCCESS) {
            ++wrong;
          }
        } catch (const std::exception&) {
          ++thrown;
        }
      }
    });
  }
  for (auto& thread : threads) thread.join();
  use_fake_esmi = false;

  EXPECT_EQ(wrong, 0) << "calls that failed or answered for another thread's socket";
  EXPECT_EQ(caps_for_another_socket, 0) << "power caps set on another thread's socket";
  EXPECT_EQ(thrown, 0) << "calls that let a C++ exception out of the C API";
}

}  // namespace
#endif  // ENABLE_ESMI_LIB
