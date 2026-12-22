// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file queue_doorbell.h
/// @brief Transport-independent queue notification modes.

#pragma once

#include <cstdint>

namespace rocjitsu::amdgpu {

/// @brief Result of servicing one doorbell notification.
enum class DoorbellDisposition : uint8_t {
  Ignored,  ///< The receiver does not own this doorbell.
  Complete, ///< The receiver consumed the notification.
  Retry,    ///< A transient dependency requires retrying this receiver.
  Faulted,  ///< The notification or its retained work failed terminally.
};

/// @brief How a queue owner learns that its producer cursor advanced.
enum class QueueDoorbellMode : uint8_t {
  /// Poll a host-mapped doorbell page for producer notifications.
  HostPolled,
  /// Poll a doorbell value through the queue's GPU virtual address space.
  VmPolled,
  /// Rely solely on explicit frontend notifications and clamp to their cursor.
  Explicit,
};

} // namespace rocjitsu::amdgpu
