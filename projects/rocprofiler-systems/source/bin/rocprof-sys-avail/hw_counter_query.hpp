// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/cpu_hw_counter/probe_interface.hpp"

#include <timemory/backends/hardware_counters.hpp>
#include <vector>

namespace rocprofsys::avail
{
std::vector<tim::hardware_counters::info>
query_gpu_hw_counters();

/// @brief The CPU events @p probe can count, in the shape avail prints.
std::vector<tim::hardware_counters::info>
query_cpu_hw_counters(const services::cpu_hw_counter::probe_interface& probe);
}  // namespace rocprofsys::avail
