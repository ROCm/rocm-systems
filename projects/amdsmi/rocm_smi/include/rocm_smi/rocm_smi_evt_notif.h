// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_EVT_NOTIF_H_
#define ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_EVT_NOTIF_H_

#include <cstdint>
#include <string>

namespace amd::smi {

// What FormatEvtNotifMessage() makes of one KFD SMI event line.
struct [[nodiscard]] EvtNotifResult {
  std::string message;     // the message rsmi_event_notification_get() reports
  std::string event_name;  // the event's name for the log, such as "QUEUE_EVICTION"
  // Empty, or why the line is invalid, such as "line has 2 of 4 required fields; missing node,
  // evict_trigger".
  std::string parse_error;

  // False when the line matched its event's format.
  bool has_parse_error() const { return !parse_error.empty(); }
};

// Renders the payload of one KFD SMI event line (the text after the event number) as the
// message rsmi_event_notification_get() reports. The payload layouts are the KFD_EVENT_FMT_*
// macros in the kernel's include/uapi/linux/kfd_ioctl.h. The caller logs parse_error when
// has_parse_error() is true.
EvtNotifResult FormatEvtNotifMessage(uint32_t event, const std::string& payload);

}  // namespace amd::smi

#endif  // ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_EVT_NOTIF_H_
