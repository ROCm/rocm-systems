// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/writer_preferred_shared_mutex.h"

namespace rocjitsu::amdgpu {

/// @brief Reader admission and exclusion for device cache maintenance.
using L2MaintenanceMutex = util::WriterPreferredSharedMutex;

} // namespace rocjitsu::amdgpu
