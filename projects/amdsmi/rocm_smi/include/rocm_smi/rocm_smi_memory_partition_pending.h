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
// current_memory_partition's first line always reports the active mode. A
// second line, "P: <mode> A: <D|S>", appears only while a different mode
// change is pending ('D' => driver reload, 'S' => system reboot); it
// disappears once the change is applied.
//
// @param[in]  lines Lines read from current_memory_partition, in order
//             (lines[0] is the active mode, lines[1] -- if present -- is
//             the "P: ... A: ..." pending line).
// @param[out] pending_mode Set to the pending mode on a well-formed,
//             genuinely-pending second line; otherwise
//             RSMI_MEMORY_PARTITION_UNKNOWN.
// @param[out] pending_action Set to the parsed action on a well-formed,
//             genuinely-pending second line; otherwise
//             RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE.
// @retval RSMI_STATUS_SUCCESS |lines| has no second line (nothing pending,
//         not an error -- true for every driver today), or has a
//         well-formed one.
// @retval RSMI_STATUS_UNEXPECTED_DATA |lines| has a second line that does
//         not parse as "P: <mode> A: <D|S>". *pending_mode and
//         *pending_action are still set to the safe "nothing pending"
//         defaults above.
//
// A second line whose "P:" mode equals the active (first-line) mode is a
// stale leftover from a mode change that was requested then cancelled by
// cycling back to the original mode -- this is reported as no pending
// change (RSMI_STATUS_SUCCESS, UNKNOWN/NONE) rather than the stale entry.
rsmi_status_t parse_memory_partition_pending(
    const std::vector<std::string>& lines, rsmi_memory_partition_type_t* pending_mode,
    rsmi_memory_partition_pending_action_t* pending_action);

}  // namespace amd::smi

#endif  // ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_MEMORY_PARTITION_PENDING_H_
