// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Pins event handle validation in the performance counter APIs: a handle that
// is not currently live must give AMDSMI_STATUS_INVAL, not be dereferenced.
// Each call runs in a child process so a regression shows up as a failed test
// instead of taking the whole test binary down.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_utils.h"

namespace {

// Driverless runners (e.g. the ASAN CI container) cannot init; any other init failure is still
// a test failure. Each death-test child then initializes the library on its own.
#define REQUIRE_AMDSMI_INIT()                                   \
  do {                                                          \
    amdsmi_status_t status = amdsmi_init(AMDSMI_INIT_AMD_GPUS); \
    if (status == AMDSMI_STATUS_DRIVER_NOT_LOADED) {            \
      GTEST_SKIP() << "amdgpu driver not loaded";               \
    }                                                           \
    ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS);                   \
    ASSERT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);       \
  } while (0)

// Exits 2 when amdsmi_init() fails, so that is told apart from a wrong counter status.
void InitOrExit() {
  if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) {
    std::exit(2);
  }
}

// Exits 0 when status is AMDSMI_STATUS_INVAL, 1 otherwise; a crash kills the child.
void ExitOnInval(amdsmi_status_t status) {
  std::fprintf(stderr, "received %s\n", smi_amdgpu_get_status_string(status, false).c_str());
  std::exit(status == AMDSMI_STATUS_INVAL ? 0 : 1);
}

void ReadCounter(amdsmi_event_handle_t handle) {
  InitOrExit();
  amdsmi_counter_value_t value = {};
  ExitOnInval(amdsmi_gpu_read_counter(handle, &value));
}

void DestroyCounter(amdsmi_event_handle_t handle) {
  InitOrExit();
  ExitOnInval(amdsmi_gpu_destroy_counter(handle));
}

void StartCounter(amdsmi_event_handle_t handle) {
  InitOrExit();
  ExitOnInval(amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_START, nullptr));
}

void StopCounter(amdsmi_event_handle_t handle) {
  InitOrExit();
  ExitOnInval(amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_STOP, nullptr));
}

// A readable address that is not an event: dereferencing it must not happen either.
uint64_t g_not_an_event[8] = {0xdeadbeefdeadbeefULL, 0xdeadbeefdeadbeefULL};

const amdsmi_event_handle_t kNotAnEvent = reinterpret_cast<amdsmi_event_handle_t>(&g_not_an_event);

const amdsmi_event_handle_t kBadHandles[] = {
    0, 1, 0x1234, UINT32_MAX, UINTPTR_MAX - 1, UINTPTR_MAX, kNotAnEvent};

}  // namespace

TEST(GpuUnit, ReadCounterRejectsUnknownHandle) {
  REQUIRE_AMDSMI_INIT();

  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(ReadCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_read_counter did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}

TEST(GpuUnit, DestroyCounterRejectsUnknownHandle) {
  REQUIRE_AMDSMI_INIT();

  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(DestroyCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_destroy_counter did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}

TEST(GpuUnit, ControlCounterRejectsUnknownHandle) {
  REQUIRE_AMDSMI_INIT();

  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(StartCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_control_counter(START) did not return AMDSMI_STATUS_INVAL for a bad handle";
    EXPECT_EXIT(StopCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_control_counter(STOP) did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}
