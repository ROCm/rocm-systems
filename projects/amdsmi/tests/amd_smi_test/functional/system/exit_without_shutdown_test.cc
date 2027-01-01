// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "test_fixture_utils.h"

// A process may exit without calling amdsmi_shut_down(). The death-test child re-runs this
// test and exits right after its second amdsmi_init(); under LeakSanitizer a leak fails it.
TEST(SystemFunctionalReadOnly, ExitWithoutShutDownIsClean) {
  amdsmi_status_t status = amdsmi_init(AMDSMI_INIT_AMD_GPUS);
  if (status == AMDSMI_STATUS_DRIVER_NOT_LOADED) GTEST_SKIP() << "amdgpu driver not loaded";
  ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);

  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) std::exit(2);
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}

static std::vector<amdsmi_processor_handle> GetGpuHandles() {
  std::vector<amdsmi_processor_handle> gpus;
  uint32_t socket_count = 0;
  amdsmi_get_socket_handles(&socket_count, nullptr);
  std::vector<amdsmi_socket_handle> sockets(socket_count);
  amdsmi_get_socket_handles(&socket_count, sockets.data());
  for (auto socket : sockets) {
    uint32_t count = 0;
    amdsmi_get_processor_handles(socket, &count, nullptr);
    std::vector<amdsmi_processor_handle> handles(count);
    amdsmi_get_processor_handles(socket, &count, handles.data());
    gpus.insert(gpus.end(), handles.begin(), handles.begin() + count);
  }
  return gpus;
}

// Initializes the library and reports whether it found a GPU, then shuts it down again.
static bool HaveGpus(amdsmi_status_t* status) {
  *status = amdsmi_init(AMDSMI_INIT_AMD_GPUS);
  if (*status != AMDSMI_STATUS_SUCCESS) return false;
  const bool found = !GetGpuHandles().empty();
  *status = amdsmi_shut_down();
  return found;
}

// exit() runs static destructors while other threads may still be inside the library.
// The race is timing-dependent, so the child runs several times.
TEST(SystemFunctionalReadOnly, ExitWhileOtherThreadsCallLibraryIsClean) {
  amdsmi_status_t status;
  const bool have_gpus = HaveGpus(&status);
  if (status == AMDSMI_STATUS_DRIVER_NOT_LOADED) GTEST_SKIP() << "amdgpu driver not loaded";
  ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS);
  if (!have_gpus) GTEST_SKIP() << "no AMD GPUs";

  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  for (int round = 0; round < 10; ++round) {
    EXPECT_EXIT(
        {
          alarm(15);  // a hang fails the round instead of stalling the run
          if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) std::exit(2);
          const auto gpus = GetGpuHandles();
          if (gpus.empty()) std::exit(3);
          for (int t = 0; t < 4; ++t) {
            std::thread([gpus] {
              for (;;) {
                for (auto gpu : gpus) {
                  amdsmi_asic_info_t asic;
                  amdsmi_get_gpu_asic_info(gpu, &asic);
                  int64_t temp;
                  amdsmi_get_temp_metric(gpu, AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT,
                                         &temp);
                  amdsmi_gpu_metrics_t metrics;
                  amdsmi_get_gpu_metrics_info(gpu, &metrics);
                  amdsmi_cuid_info_t cuid;
                  amdsmi_get_gpu_cuid_info(gpu, &cuid);
                }
              }
            }).detach();
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
          std::exit(0);
        },
        ::testing::ExitedWithCode(0), "")
        << "round " << round;
  }
}

// Set only in a death-test child: the exit handler then keeps the process alive after the
// destructors registered before it, so a thread still inside the library reaches freed memory.
static std::atomic<bool> g_linger_at_exit{false};

static void RegisterLingerAtExit() {
  static const bool registered = [] {
    std::atexit([] {
      if (g_linger_at_exit) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    });
    return true;
  }();
  (void)registered;
}

// Like ExitWhileOtherThreadsCallLibraryIsClean, but one API per child, with freed memory
// overwritten (glibc tunables; tcache is off because it skips the overwrite) and the exit kept
// open, so a use-after-free crashes in a release build too instead of reading stale data.
TEST(SystemFunctionalReadOnly, ExitWhileOtherThreadsCallEachApiIsClean) {
  RegisterLingerAtExit();  // before any amdsmi_init(), so it runs after the library's singletons
                           // die
  amdsmi_status_t status;
  const bool have_gpus = HaveGpus(&status);
  if (status == AMDSMI_STATUS_DRIVER_NOT_LOADED) GTEST_SKIP() << "amdgpu driver not loaded";
  ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS);
  if (!have_gpus) GTEST_SKIP() << "no AMD GPUs";

  const struct {
    const char* name;
    std::function<void(amdsmi_processor_handle)> call;
  } apis[] = {
      {"asic_info",
       [](amdsmi_processor_handle gpu) {
         amdsmi_asic_info_t asic;
         amdsmi_get_gpu_asic_info(gpu, &asic);
       }},
      {"temp_metric",
       [](amdsmi_processor_handle gpu) {
         int64_t temp;
         amdsmi_get_temp_metric(gpu, AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT, &temp);
       }},
      {"gpu_metrics",
       [](amdsmi_processor_handle gpu) {
         amdsmi_gpu_metrics_t metrics;
         amdsmi_get_gpu_metrics_info(gpu, &metrics);
       }},
      {"cuid_info",
       [](amdsmi_processor_handle gpu) {
         amdsmi_cuid_info_t cuid;
         amdsmi_get_gpu_cuid_info(gpu, &cuid);
       }},
  };

  amd::smi::testing::ScopedEnvVar tunables("GLIBC_TUNABLES",
                                           "glibc.malloc.perturb=165:glibc.malloc.tcache_count=0");
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  for (const auto& api : apis) {
    EXPECT_EXIT(
        {
          alarm(15);
          g_linger_at_exit = true;
          if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) std::exit(2);
          const auto gpus = GetGpuHandles();
          if (gpus.empty()) std::exit(3);
          for (int t = 0; t < 4; ++t) {
            std::thread([gpus, call = api.call] {
              for (;;) {
                for (auto gpu : gpus) call(gpu);
              }
            }).detach();
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
          std::exit(0);
        },
        ::testing::ExitedWithCode(0), "")
        << api.name;
  }
}
