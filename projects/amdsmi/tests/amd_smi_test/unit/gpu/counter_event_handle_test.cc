// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Pins event handle validation in the performance counter APIs: a handle that
// is not currently live must give AMDSMI_STATUS_INVAL, not be dereferenced.
// Each call runs in a child process so a regression shows up as a failed test
// instead of taking the whole test binary down.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>

#include "amd_smi/amdsmi.h"

namespace {

// Exits 0 when status is AMDSMI_STATUS_INVAL, 1 otherwise; a crash kills the child.
void ExitOnInval(amdsmi_status_t status) { std::exit(status == AMDSMI_STATUS_INVAL ? 0 : 1); }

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

// Handles count up from 1, so a small value could be live if an earlier test left a counter
// behind; these values are never reached.
const amdsmi_event_handle_t kBadHandles[] = {0, UINT32_MAX, UINTPTR_MAX - 1, UINTPTR_MAX,
                                             kNotAnEvent};

}  // namespace

TEST(GpuUnit, ReadCounterRejectsUnknownHandle) {
  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(ReadCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_read_counter did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}

TEST(GpuUnit, DestroyCounterRejectsUnknownHandle) {
  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(DestroyCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_destroy_counter did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}

TEST(GpuUnit, ControlCounterRejectsUnknownHandle) {
  for (amdsmi_event_handle_t handle : kBadHandles) {
    SCOPED_TRACE(handle);
    EXPECT_EXIT(StartCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_control_counter(START) did not return AMDSMI_STATUS_INVAL for a bad handle";
    EXPECT_EXIT(StopCounter(handle), ::testing::ExitedWithCode(0), "")
        << "amdsmi_gpu_control_counter(STOP) did not return AMDSMI_STATUS_INVAL for a bad handle";
  }
}
