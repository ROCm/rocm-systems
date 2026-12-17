// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Covers apply_physical_acc_id_oam_fallback(), gated on has_ualink rather
// than physical_acc_id's UINT32_MAX sentinel. No GPU required.

#include <gtest/gtest.h>

#include <limits>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_ualoe.h"
#include "test_fixture_utils.h"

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

TEST(GpuUnit, PhysicalAccIdFallbackDoesNotOverrideRealValueWithNoUalink) {
  uint32_t physical_acc_id = 5;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/false, /*oam_id=*/7, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, 5u);
}

TEST(GpuUnit, PhysicalAccIdFallbackFiresWithZeroOamId) {
  uint32_t physical_acc_id = kSentinel;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/false, /*oam_id=*/0, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, 0u);
}

// A UALink-equipped device whose UALoE query merely failed (driver/permission/
// daemon issue) must not have oam_id silently substituted for physical_acc_id.
TEST(GpuUnit, PhysicalAccIdFallbackDoesNotFireWhenUalinkPresentButQueryFailed) {
  uint32_t physical_acc_id = kSentinel;
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/true, /*oam_id=*/7, &physical_acc_id);
  EXPECT_EQ(physical_acc_id, kSentinel);
}

TEST(GpuUnit, PhysicalAccIdFallbackIgnoresNullOutParam) {
  // Must not crash; nothing to assert on a null out-param.
  apply_physical_acc_id_oam_fallback(/*has_ualink=*/false, /*oam_id=*/7, nullptr);
}

// Below: the fallback wired through the two real entry points over a fake
// sysfs tree, instead of calling apply_physical_acc_id_oam_fallback()
// directly. No "device/ualink" directory is written, so device_has_ualink()
// is false and the fallback fires, the same as a UALink-less GPU.

TEST(GpuUnit, PhysicalAccIdFallbackWiredThroughEnumerationInfo) {
  constexpr uint32_t kGpuNode = 0;
  constexpr uint32_t kDrmCard = 9001;  // a card index no host has
  constexpr uint64_t kGpuId = 90010001;
  constexpr uint32_t kOamId = 5;
  const std::string card_dir = "card" + std::to_string(kDrmCard) + "/device/";

  FakeSysfsTree tree;
  WriteGpuNode(tree, kGpuNode, kDrmCard, kGpuId);
  tree.WriteFile(card_dir + "xgmi_physical_id", std::to_string(kOamId) + "\n");
  FakeKfdTopology topology(tree);

  amdsmi_enumeration_info_t enum_info{};
  ASSERT_EQ(amdsmi_get_gpu_enumeration_info(topology.handle(kGpuNode), &enum_info),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(enum_info.oam_id, kOamId);
  EXPECT_EQ(enum_info.physical_acc_id, kOamId);
}

TEST(GpuUnit, PhysicalAccIdFallbackWiredThroughAsicInfo) {
  constexpr uint32_t kGpuNode = 0;
  constexpr uint32_t kDrmCard = 9002;
  constexpr uint64_t kGpuId = 90020002;
  constexpr uint32_t kOamId = 6;
  const std::string card_dir = "card" + std::to_string(kDrmCard) + "/device/";

  FakeSysfsTree tree;
  WriteGpuNode(tree, kGpuNode, kDrmCard, kGpuId);
  tree.WriteFile(card_dir + "xgmi_physical_id", std::to_string(kOamId) + "\n");
  FakeKfdTopology topology(tree);

  amdsmi_asic_info_t asic_info{};
  // No /dev/dri render node exists on the fake tree, so this errors out
  // later on; the oam_id fallback has already run by then.
  ASSERT_NE(amdsmi_get_gpu_asic_info(topology.handle(kGpuNode), &asic_info), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(asic_info.oam_id, kOamId);
  EXPECT_EQ(asic_info.physical_acc_id, kOamId);
}
