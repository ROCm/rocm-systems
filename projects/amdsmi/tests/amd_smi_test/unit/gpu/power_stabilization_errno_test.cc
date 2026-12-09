// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression coverage for classify_power_stabilization_errno() and
// classify_power_stabilization_write_errno(), which map an errno observed
// on a power_stabilization/ sysfs node to the closest rsmi_status_t. Pure
// logic -- no sysfs, root, or mock-sysfs overlay required.
#include <gtest/gtest.h>

#include <cerrno>

#include "rocm_smi/rocm_smi_power_stabilization.h"

namespace {

using amd::smi::classify_power_stabilization_errno;
using amd::smi::classify_power_stabilization_write_errno;

TEST(GpuUnit, PowerStabilizationErrnoEaccesIsPermission) {
  EXPECT_EQ(classify_power_stabilization_errno(EACCES), RSMI_STATUS_PERMISSION);
}

TEST(GpuUnit, PowerStabilizationErrnoEpermIsPermission) {
  EXPECT_EQ(classify_power_stabilization_errno(EPERM), RSMI_STATUS_PERMISSION);
}

TEST(GpuUnit, PowerStabilizationErrnoEnoentIsNotSupported) {
  EXPECT_EQ(classify_power_stabilization_errno(ENOENT), RSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, PowerStabilizationErrnoEinvalIsInvalidArgs) {
  EXPECT_EQ(classify_power_stabilization_errno(EINVAL), RSMI_STATUS_INVALID_ARGS);
}

TEST(GpuUnit, PowerStabilizationErrnoErangeIsInputOutOfBounds) {
  EXPECT_EQ(classify_power_stabilization_errno(ERANGE), RSMI_STATUS_INPUT_OUT_OF_BOUNDS);
}

TEST(GpuUnit, PowerStabilizationErrnoEbusyIsBusy) {
  EXPECT_EQ(classify_power_stabilization_errno(EBUSY), RSMI_STATUS_BUSY);
}

TEST(GpuUnit, PowerStabilizationErrnoEnotsupIsNotSupported) {
  EXPECT_EQ(classify_power_stabilization_errno(ENOTSUP), RSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, PowerStabilizationErrnoEnodevIsNotSupported) {
  EXPECT_EQ(classify_power_stabilization_errno(ENODEV), RSMI_STATUS_NOT_SUPPORTED);
}

// A read returning EIO has no special meaning (unlike the write path below),
// so it falls through to the generic file-error classification.
TEST(GpuUnit, PowerStabilizationErrnoEioIsFileError) {
  EXPECT_EQ(classify_power_stabilization_errno(EIO), RSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, PowerStabilizationErrnoUnrecognizedIsFileError) {
  EXPECT_EQ(classify_power_stabilization_errno(EFAULT), RSMI_STATUS_FILE_ERROR);
}

// The driver returns EIO -- not EACCES/EPERM -- when host_control_enabled is
// false and the host attempts to write a Power Stabilization parameter it
// does not currently control. This reinterpretation is write-only.
TEST(GpuUnit, PowerStabilizationWriteErrnoEioIsNotSupported) {
  EXPECT_EQ(classify_power_stabilization_write_errno(EIO), RSMI_STATUS_NOT_SUPPORTED);
}

// Every other errno falls through to the shared classifier unchanged.
TEST(GpuUnit, PowerStabilizationWriteErrnoEaccesIsPermission) {
  EXPECT_EQ(classify_power_stabilization_write_errno(EACCES), RSMI_STATUS_PERMISSION);
}

}  // namespace
