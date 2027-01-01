// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Build-internal helper exposed with real linkage (namespace amd::smi, not
// an anonymous namespace) purely so gtest can exercise the pure-parsing
// logic directly, without any sysfs I/O, root privileges, or mock-sysfs
// overlay -- mirroring the precedent set by
// amd::smi::parse_ampp_writable_slot_mask in rocm_smi_ampp.h /
// ampp_writable_slot_mask_parse_test.cc. Not part of the public amdsmi.h or
// rocm_smi.h API.

#ifndef ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_MEMORY_PARTITION_PENDING_H_
#define ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_MEMORY_PARTITION_PENDING_H_

#include <string>
#include <vector>

#include "rocm_smi/rocm_smi.h"

namespace amd::smi {

// Parses the lines read from current_memory_partition's sysfs file into a
// pending memory-partition (NPS) mode and the action required to apply it.
//
// The first line is the active mode. A driver that reports pending state adds
// a second line: "P: NONE" when nothing is pending, or "P: <mode> A: <D|S>"
// while a change is pending ('D' => driver reload, 'S' => system reboot).
// A driver that doesn't report pending state has no second line.
//
// @param[in]  lines Lines read from current_memory_partition, in order.
// @param[out] pending_mode The pending mode, or RSMI_MEMORY_PARTITION_UNKNOWN
//             when there is none or it is not known.
// @param[out] pending_action The action for the pending mode;
//             RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE when the second line
//             says nothing is pending ("P: NONE", or a "P:" mode equal to the
//             active mode); RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD
//             when there is no second line, since a reload is how such a
//             driver applies a change; RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN
//             when the second line does not parse or |lines| is empty.
// @retval RSMI_STATUS_SUCCESS |lines| has no second line or a well-formed one.
// @retval RSMI_STATUS_UNEXPECTED_DATA the second line does not parse.
rsmi_status_t parse_memory_partition_pending(
    const std::vector<std::string>& lines, rsmi_memory_partition_type_t* pending_mode,
    rsmi_memory_partition_pending_action_t* pending_action);

}  // namespace amd::smi

#endif  // ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_MEMORY_PARTITION_PENDING_H_
