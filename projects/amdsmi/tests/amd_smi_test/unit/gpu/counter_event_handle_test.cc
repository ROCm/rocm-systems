// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Pins event handle validation in the performance counter APIs without a GPU: a handle that is
// not currently live must give AMDSMI_STATUS_INVAL, not be dereferenced. Each call runs in a
// child process so a regression shows up as a failed test instead of taking the whole test binary
// down.

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_utils.h"
#include "test_fixture_utils.h"

namespace {

// Exits 0 when status is AMDSMI_STATUS_INVAL, 1 otherwise; a crash kills the child.
void ExitOnInval(amdsmi_status_t status) {
  std::fprintf(stderr, "received %s\n", smi_amdgpu_get_status_string(status, false).c_str());
  _exit(status == AMDSMI_STATUS_INVAL ? 0 : 1);
}

void ReadCounter(amdsmi_event_handle_t handle) {
  amdsmi_counter_value_t value = {};
  ExitOnInval(amdsmi_gpu_read_counter(handle, &value));
}

void DestroyCounter(amdsmi_event_handle_t handle) {
  ExitOnInval(amdsmi_gpu_destroy_counter(handle));
}

void StartCounter(amdsmi_event_handle_t handle) {
  ExitOnInval(amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_START, nullptr));
}

void StopCounter(amdsmi_event_handle_t handle) {
  ExitOnInval(amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_STOP, nullptr));
}

// A readable address that is not an event: dereferencing it must not happen either.
uint64_t g_not_an_event[8] = {0xdeadbeefdeadbeefULL, 0xdeadbeefdeadbeefULL};

const amdsmi_event_handle_t kNotAnEvent = reinterpret_cast<amdsmi_event_handle_t>(&g_not_an_event);

const amdsmi_event_handle_t kBadHandles[] = {
    0, 1, 0x1234, UINT32_MAX, UINTPTR_MAX - 1, UINTPTR_MAX, kNotAnEvent};

}  // namespace

TEST(GpuUnit, ReadCounterRejectsUnknownHandle) {
  ScopedAmdsmiInit init;

  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(ReadCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_read_counter did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}

TEST(GpuUnit, DestroyCounterRejectsUnknownHandle) {
  ScopedAmdsmiInit init;

  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(DestroyCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_destroy_counter did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}

TEST(GpuUnit, ControlCounterRejectsUnknownHandle) {
  ScopedAmdsmiInit init;

  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(StartCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_control_counter(START) did not return AMDSMI_STATUS_INVAL for a bad handle";
    EXPECT_EXIT(StopCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_control_counter(STOP) did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}
