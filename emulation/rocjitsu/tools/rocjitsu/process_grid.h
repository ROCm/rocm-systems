// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace rocjitsu::launcher {

class LaunchEnvironment;

class ProcessGridOptions {
public:
  uint32_t num_nodes = 1;
  uint32_t nproc_per_node = 1;
  uint32_t gpus_per_rank = 1;
  bool requested = false;

  uint64_t world_size() const { return uint64_t{num_nodes} * nproc_per_node; }

  uint32_t local_device_rank(uint32_t local_rank) const {
    return gpus_per_rank == 0 ? 0 : local_rank % gpus_per_rank;
  }
};

bool process_grid_owns_environment_variable(std::string_view name);

void apply_process_grid_environment_defaults(LaunchEnvironment &environment);

std::optional<uint16_t> pick_process_grid_head_port();

int launch_process_grid(char *const app_argv[], LaunchEnvironment &environment,
                        const ProcessGridOptions &grid, uint16_t head_port);

} // namespace rocjitsu::launcher
