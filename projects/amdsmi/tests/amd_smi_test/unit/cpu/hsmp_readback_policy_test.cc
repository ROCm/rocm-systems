// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for the HSMP read-back policy behind the APB status, XGMI
// link width and DF P-state range getters: protocol 7 or later and Family 1Ah
// Model 50h-5Fh, otherwise AMDSMI_STATUS_NOT_SUPPORTED.

#include <gtest/gtest.h>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_hsmp_testing.h"

// The policy helpers are defined inside the ENABLE_ESMI_LIB block of amd_smi.cc.
#ifdef ENABLE_ESMI_LIB

namespace {

constexpr uint32_t kFamily1Ah = 0x1A;

TEST(CpuUnit, HsmpReadbackSupportedAtModelBounds) {
  EXPECT_EQ(smi_hsmp_readback_policy(7, kFamily1Ah, 0x50), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(smi_hsmp_readback_policy(7, kFamily1Ah, 0x5F), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(smi_hsmp_readback_policy(8, kFamily1Ah, 0x55), AMDSMI_STATUS_SUCCESS);
}

TEST(CpuUnit, HsmpReadbackRejectsOldProtocol) {
  EXPECT_EQ(smi_hsmp_readback_policy(6, kFamily1Ah, 0x50), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(smi_hsmp_readback_policy(0, kFamily1Ah, 0x50), AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(CpuUnit, HsmpReadbackRejectsOtherFamily) {
  EXPECT_EQ(smi_hsmp_readback_policy(7, 0x19, 0x50), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(smi_hsmp_readback_policy(7, 0x1B, 0x50), AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(CpuUnit, HsmpReadbackRejectsModelOutsideRange) {
  EXPECT_EQ(smi_hsmp_readback_policy(7, kFamily1Ah, 0x4F), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(smi_hsmp_readback_policy(7, kFamily1Ah, 0x60), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(smi_hsmp_readback_policy(7, kFamily1Ah, 0x00), AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(CpuUnit, HsmpFamily1AhModelRangeIsInclusive) {
  EXPECT_TRUE(smi_hsmp_is_family_1ah_model_50h_5fh(kFamily1Ah, 0x50));
  EXPECT_TRUE(smi_hsmp_is_family_1ah_model_50h_5fh(kFamily1Ah, 0x5F));
  EXPECT_FALSE(smi_hsmp_is_family_1ah_model_50h_5fh(kFamily1Ah, 0x4F));
  EXPECT_FALSE(smi_hsmp_is_family_1ah_model_50h_5fh(kFamily1Ah, 0x60));
  EXPECT_FALSE(smi_hsmp_is_family_1ah_model_50h_5fh(0x19, 0x50));
}

}  // namespace

#endif  // ENABLE_ESMI_LIB
