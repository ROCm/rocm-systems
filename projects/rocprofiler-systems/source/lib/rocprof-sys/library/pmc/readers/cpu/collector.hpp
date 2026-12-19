// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT

#pragma once

#include "library/pmc/readers/base/collector.hpp"
#include "library/pmc/readers/cpu/cpu_traits.hpp"

namespace rocprofsys::pmc::readers::cpu
{

/**
 * @brief CPU metrics collector for performance monitoring.
 *
 * Specializes base::collector for CPU devices via procfs.
 * All CPU-specific behavior is defined in cpu_traits.
 *
 * @tparam DeviceProvider Type providing CPU enumeration and backend access
 * @tparam Config Configuration policy providing settings and output policies
 */
template <typename DeviceProvider, typename Config>
using collector = base::collector<cpu_traits<DeviceProvider>, DeviceProvider, Config>;

}  // namespace rocprofsys::pmc::readers::cpu
