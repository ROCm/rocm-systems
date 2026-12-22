// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"

#include <timemory/backends/hardware_counters.hpp>

#include <vector>

namespace rocprofsys::avail
{
/// @brief Table rows of the CPU events, in the same order. An event without a short
/// description gets the first sentence of its long one. The events that can trigger
/// overflow sampling (ROCPROFSYS_SAMPLING_OVERFLOW_EVENT) have " (overflow event)" at the
/// end of both descriptions.
[[nodiscard]] std::vector<tim::hardware_counters::info>
make_cpu_hw_counter_rows(const std::vector<backends::papi::event_info>& events);
}  // namespace rocprofsys::avail
