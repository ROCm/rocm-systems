// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_unit_registry_test.cpp
/// @brief Compute unit validation against an image whose registry links full CDNA5 and
/// model-only RDNA4, and no other architecture.

#include "compute_unit_registry_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace {
using namespace rocjitsu;

using ComputeUnitRegistryTest = test::ComputeUnitRegistryFixture;
using test::config_for;

TEST_F(ComputeUnitRegistryTest, AcceptsTheExecutableArchitecture) {
  EXPECT_EQ(create(config_for(IsaFamily::Cdna5), true), "");
  EXPECT_EQ(create(config_for(IsaFamily::Cdna5, ROCJITSU_CODE_TARGET_GFX1250), true), "");
}

TEST_F(ComputeUnitRegistryTest, RejectsAnArchitectureThatIsNotLinked) {
  EXPECT_THAT(create(config_for(IsaFamily::Cdna3), false),
              testing::HasSubstr("architecture is not linked into this image"));
}

TEST_F(ComputeUnitRegistryTest, RejectsADecodeOnlyConcreteTarget) {
  EXPECT_THAT(create(config_for(IsaFamily::Rdna4, ROCJITSU_CODE_TARGET_GFX1200), false),
              testing::HasSubstr("execution is not implemented for the concrete GPU target"));
}

TEST_F(ComputeUnitRegistryTest, RejectsADecodeOnlyArchitecture) {
  EXPECT_THAT(create(config_for(IsaFamily::Rdna4), false),
              testing::HasSubstr("execution is not implemented for the architecture"));
}

} // namespace
