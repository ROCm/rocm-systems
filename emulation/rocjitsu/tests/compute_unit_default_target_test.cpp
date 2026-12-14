// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_unit_default_target_test.cpp
/// @brief Compute unit validation against an image whose registry links an executable
/// CDNA5 whose default target, gfx1250, is decode-only, and whose first target,
/// gfx1251, executes.

#include "compute_unit_registry_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace {
using namespace rocjitsu;

using ComputeUnitDefaultTargetTest = test::ComputeUnitRegistryFixture;
using test::config_for;

TEST_F(ComputeUnitDefaultTargetTest, RejectsTheArchitectureWhenItsDefaultTargetIsDecodeOnly) {
  EXPECT_THAT(create(config_for(IsaFamily::Cdna5), false),
              testing::HasSubstr("execution is not implemented for the architecture"));
}

TEST_F(ComputeUnitDefaultTargetTest, RejectsTheDecodeOnlyDefaultTarget) {
  EXPECT_THAT(create(config_for(IsaFamily::Cdna5, ROCJITSU_CODE_TARGET_GFX1250), false),
              testing::HasSubstr("execution is not implemented for the concrete GPU target"));
}

TEST_F(ComputeUnitDefaultTargetTest, AcceptsAnExecutableTarget) {
  EXPECT_EQ(create(config_for(IsaFamily::Cdna5, ROCJITSU_CODE_TARGET_GFX1251), true), "");
}

} // namespace
