// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_parking_lock.h
/// @brief Timed parking for rarely contended host memory locks.

#pragma once

#include "rocjitsu/kmd/linux/host_futex.h"
#include "util/conditional_wake_spinlock.h"

namespace rocjitsu {

using HostParkingLock = util::ConditionalWakeSpinlock<HostFutexParking<>>;

} // namespace rocjitsu
