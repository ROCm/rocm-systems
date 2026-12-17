// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file topology_compute_unit.h
/// @brief The settings of a built topology's compute units, in both build modes.

#pragma once

#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "simdojo/sim/component.h"

namespace rocjitsu::config {

/// @brief The parsed settings of @p component when it is a compute unit of a
/// built topology, or null.
/// @details Covers constructed compute units and the placeholders a validation
/// build adds in their place. A check over a WGP's compute units that uses it
/// therefore applies the same in validate_config() and in a full load.
const amdgpu::ComputeUnitCore::Config *
topology_compute_unit_settings(const simdojo::Component &component);

} // namespace rocjitsu::config
