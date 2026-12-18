// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_event_notification() must reject an oversized num_elem with
// AMDSMI_STATUS_INVAL instead of letting the buffer allocation throw. No GPU
// required beyond library initialization.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "amd_smi/amdsmi.h"

namespace {

class ScopedAmdSmiInit {
 public:
  ScopedAmdSmiInit() { status_ = amdsmi_init(AMDSMI_INIT_AMD_GPUS); }
  ~ScopedAmdSmiInit() {
    if (status_ == AMDSMI_STATUS_SUCCESS) {
      amdsmi_shut_down();
    }
  }
  amdsmi_status_t status() const { return status_; }

 private:
  amdsmi_status_t status_;
};

TEST(GpuUnit, EventNotificationHugeNumElemIsInval) {
  ScopedAmdSmiInit init;
  if (init.status() != AMDSMI_STATUS_SUCCESS) {
    GTEST_SKIP() << "amdsmi_init failed";
  }
  amdsmi_evt_notification_data_t data;
  uint32_t num_elem = 0x7FFFFFFF;
  EXPECT_EQ(amdsmi_get_gpu_event_notification(0, &num_elem, &data), AMDSMI_STATUS_INVAL);
}

TEST(GpuUnit, EventNotificationNumElemAboveCapIsInval) {
  ScopedAmdSmiInit init;
  if (init.status() != AMDSMI_STATUS_SUCCESS) {
    GTEST_SKIP() << "amdsmi_init failed";
  }
  amdsmi_evt_notification_data_t data;
  uint32_t num_elem = AMDSMI_MAX_EVT_NOTIFICATION_ELEMS + 1;
  EXPECT_EQ(amdsmi_get_gpu_event_notification(0, &num_elem, &data), AMDSMI_STATUS_INVAL);
}

TEST(GpuUnit, EventNotificationNumElemAtCapIsNotRejectedForSize) {
  ScopedAmdSmiInit init;
  if (init.status() != AMDSMI_STATUS_SUCCESS) {
    GTEST_SKIP() << "amdsmi_init failed";
  }
  std::vector<amdsmi_evt_notification_data_t> data(AMDSMI_MAX_EVT_NOTIFICATION_ELEMS);
  uint32_t num_elem = AMDSMI_MAX_EVT_NOTIFICATION_ELEMS;
  // Events are not initialized here, so the call may fail for another reason;
  // it only must not be the size check.
  amdsmi_status_t status = amdsmi_get_gpu_event_notification(0, &num_elem, data.data());
  EXPECT_NE(status, AMDSMI_STATUS_INVAL);
}

}  // namespace
