// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Build-internal helper exposed with real linkage (namespace amd::smi, not
// an anonymous namespace) purely so gtest can exercise the pure errno
// classification logic directly, without any sysfs I/O, root privileges, or
// mock-sysfs overlay -- mirroring the precedent set by
// amd::smi::parse_ampp_writable_slot_mask in rocm_smi_ampp.cc /
// rocm_smi_ampp.h. Not part of the public amdsmi.h or rocm_smi.h API.

#ifndef ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_POWER_STABILIZATION_H_
#define ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_POWER_STABILIZATION_H_

#include "rocm_smi/rocm_smi.h"

namespace amd::smi {

// Maps an errno observed while reading or writing a power_stabilization/
// sysfs node to the closest rsmi_status_t. Pure logic -- no filesystem I/O --
// so it can be unit-tested directly. EIO has no fixed meaning here: it falls
// through to RSMI_STATUS_FILE_ERROR, since on the read path it indicates a
// genuine I/O fault. See classify_power_stabilization_write_errno() for the
// write-only EIO reinterpretation.
rsmi_status_t classify_power_stabilization_errno(int err);

// Write-path wrapper around classify_power_stabilization_errno(): the driver
// returns EIO for a write specifically rejected because host_control_enabled
// is false (the host does not currently have control of Power
// Stabilization), matching amdsmi_set_power_stabilization_param's documented
// "driver rejects the write due to an unmet dependency" case. A read
// returning EIO has no such meaning, so this reinterpretation must not apply
// there -- see classify_power_stabilization_errno().
rsmi_status_t classify_power_stabilization_write_errno(int err);

}  // namespace amd::smi

#endif  // ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_POWER_STABILIZATION_H_
