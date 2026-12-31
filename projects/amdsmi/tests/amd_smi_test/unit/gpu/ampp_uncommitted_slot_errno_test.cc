// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression coverage for amd::smi::is_ampp_uncommitted_slot_errno(), which
// identifies the errno the driver returns when reading a profile_N/<field>
// value file whose slot has never actually had a recipe committed to it.
// Pure logic -- no sysfs, root, or mock-sysfs overlay required.
#include <gtest/gtest.h>

#include <cerrno>

#include "rocm_smi/rocm_smi_ampp.h"

namespace {

using amd::smi::is_ampp_uncommitted_slot_errno;

TEST(GpuUnit, AmppUncommittedSlotErrnoEioIsUncommitted) {
  EXPECT_TRUE(is_ampp_uncommitted_slot_errno(EIO));
}

TEST(GpuUnit, AmppUncommittedSlotErrnoEnoentIsNotUncommitted) {
  EXPECT_FALSE(is_ampp_uncommitted_slot_errno(ENOENT));
}

TEST(GpuUnit, AmppUncommittedSlotErrnoEaccesIsNotUncommitted) {
  EXPECT_FALSE(is_ampp_uncommitted_slot_errno(EACCES));
}

TEST(GpuUnit, AmppUncommittedSlotErrnoEinvalIsNotUncommitted) {
  EXPECT_FALSE(is_ampp_uncommitted_slot_errno(EINVAL));
}

TEST(GpuUnit, AmppUncommittedSlotErrnoZeroIsNotUncommitted) {
  EXPECT_FALSE(is_ampp_uncommitted_slot_errno(0));
}

}  // namespace
