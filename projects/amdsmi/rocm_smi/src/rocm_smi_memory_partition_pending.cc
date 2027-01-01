// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocm_smi/rocm_smi_memory_partition_pending.h"

#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "rocm_smi/rocm_smi_utils.h"

namespace {

rsmi_memory_partition_type_t mode_from_string(const std::string& mode) {
  if (mode == "NPS1") return RSMI_MEMORY_PARTITION_NPS1;
  if (mode == "NPS2") return RSMI_MEMORY_PARTITION_NPS2;
  if (mode == "NPS4") return RSMI_MEMORY_PARTITION_NPS4;
  if (mode == "NPS8") return RSMI_MEMORY_PARTITION_NPS8;
  return RSMI_MEMORY_PARTITION_UNKNOWN;
}

}  // namespace

namespace amd::smi {

rsmi_status_t parse_memory_partition_pending(
    const std::vector<std::string>& lines, rsmi_memory_partition_type_t* pending_mode,
    rsmi_memory_partition_pending_action_t* pending_action) {
  *pending_mode = RSMI_MEMORY_PARTITION_UNKNOWN;
  *pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN;

  if (lines.size() == 1) {
    // A driver without the pending line applies a change with a reload.
    *pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  }
  if (lines.size() < 2) {
    return RSMI_STATUS_SUCCESS;
  }

  const std::string active_mode = trim(lines[0]);

  std::istringstream iss(lines[1]);
  const std::vector<std::string> tokens{std::istream_iterator<std::string>(iss),
                                        std::istream_iterator<std::string>()};
  if (tokens == std::vector<std::string>{"P:", "NONE"}) {
    *pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
    return RSMI_STATUS_SUCCESS;
  }
  if (tokens.size() != 4 || tokens[0] != "P:" || tokens[2] != "A:") {
    return RSMI_STATUS_UNEXPECTED_DATA;
  }
  const std::string& p_mode = tokens[1];
  const std::string& a_code = tokens[3];

  rsmi_memory_partition_pending_action_t action;
  if (a_code == "D") {
    action = RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  } else if (a_code == "S") {
    action = RSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT;
  } else {
    return RSMI_STATUS_UNEXPECTED_DATA;
  }

  rsmi_memory_partition_type_t mode = mode_from_string(p_mode);
  if (mode == RSMI_MEMORY_PARTITION_UNKNOWN) {
    return RSMI_STATUS_UNEXPECTED_DATA;
  }

  // A pending mode matching the active mode is a stale entry left behind by
  // cycling back to the original mode -- nothing is actually pending.
  if (p_mode == active_mode) {
    *pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
    return RSMI_STATUS_SUCCESS;
  }

  *pending_mode = mode;
  *pending_action = action;
  return RSMI_STATUS_SUCCESS;
}

}  // namespace amd::smi
