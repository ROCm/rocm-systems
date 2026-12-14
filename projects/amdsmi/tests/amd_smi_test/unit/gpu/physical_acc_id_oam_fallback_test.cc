// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// apply_physical_acc_id_oam_fallback() lets MI3XX (no UALink fabric) report
// physical_acc_id from oam_id instead of an honest-but-unhelpful N/A. Gated on
// an explicit has_ualink capability check -- not just physical_acc_id's
// UINT32_MAX sentinel -- so a UALoE session that merely failed to open on
// fabric-equipped hardware isn't mistaken for "no fabric" and doesn't get a
// confidently-wrong oam_id substituted for a real physical identifier.
// No GPU required.

#include <gtest/gtest.h>

#include <limits>

#include "amd_smi/impl/amd_smi_ualoe.h"

namespace {

constexpr auto kSentinel = std::numeric_limits<uint32_t>::max();

}  // namespace

TEST(GpuUnit, PhysicalAccIdFallbackFiresWithNoUalinkAndOamIdPresent) {
  uint32_t physical_acc_id = kSentinel;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/false, /*oam_id=*/7, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, 7u);
}

TEST(GpuUnit, PhysicalAccIdFallbackLeavesSentinelWithNoUalinkAndNoOamId) {
  uint32_t physical_acc_id = kSentinel;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/false, /*oam_id=*/kSentinel, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, kSentinel);
}

TEST(GpuUnit, PhysicalAccIdFallbackDoesNotOverrideRealUalinkValue) {
  uint32_t physical_acc_id = 3;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/true, /*oam_id=*/7, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, 3u);
}

// Regression case: a UALink-equipped device whose UALoE query merely failed
// (driver/permission/daemon issue) must not have oam_id silently substituted
// for a confidently-wrong physical_acc_id.
TEST(GpuUnit, PhysicalAccIdFallbackDoesNotFireWhenUalinkPresentButQueryFailed) {
  uint32_t physical_acc_id = kSentinel;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/true, /*oam_id=*/7, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, kSentinel);
}

TEST(GpuUnit, PhysicalAccIdFallbackIgnoresNullOutParam) {
  // Must not crash; nothing to assert on a null out-param.
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/false, /*oam_id=*/7, nullptr);
}
