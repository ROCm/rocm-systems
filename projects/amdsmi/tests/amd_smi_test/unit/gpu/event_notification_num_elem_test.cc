// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_event_notification() must reject an oversized num_elem with
// AMDSMI_STATUS_INVAL instead of letting the buffer allocation throw.

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "test_fixture_utils.h"

namespace {

TEST(GpuUnit, EventNotificationHugeNumElemIsInval) {
  ScopedAmdsmiInit smi_init;
  amdsmi_evt_notification_data_t data;
  uint32_t num_elem = 0x7FFFFFFF;
  EXPECT_EQ(amdsmi_get_gpu_event_notification(0, &num_elem, &data), AMDSMI_STATUS_INVAL);
}

TEST(GpuUnit, EventNotificationNumElemAboveCapIsInval) {
  ScopedAmdsmiInit smi_init;
  amdsmi_evt_notification_data_t data;
  uint32_t num_elem = AMDSMI_MAX_EVT_NOTIFICATION_ELEMS + 1;
  EXPECT_EQ(amdsmi_get_gpu_event_notification(0, &num_elem, &data), AMDSMI_STATUS_INVAL);
}

TEST(GpuUnit, EventNotificationNumElemAtCapIsNotRejectedForSize) {
  ScopedAmdsmiInit smi_init;
  std::vector<amdsmi_evt_notification_data_t> data(AMDSMI_MAX_EVT_NOTIFICATION_ELEMS);
  uint32_t num_elem = AMDSMI_MAX_EVT_NOTIFICATION_ELEMS;
  // Without an event stream the call returns the status of a leftover errno, so
  // pin that; the call must only get past the size check.
  errno = EAGAIN;
  amdsmi_status_t status = amdsmi_get_gpu_event_notification(0, &num_elem, data.data());
  EXPECT_NE(status, AMDSMI_STATUS_INVAL);
}

}  // namespace
