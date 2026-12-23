// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_xgmi_info() reports only the hive id. Runs the real discovery over a fake KFD
// topology and checks that every other byte of the output is 0 whatever the caller's buffer held,
// so no field can carry the caller's data back as XGMI information. No GPU required.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include "amd_smi/amdsmi.h"
#include "test_common.h"
#include "test_fixture_utils.h"

namespace {

constexpr uint32_t kNode = 1;
constexpr uint32_t kCard = 0;
constexpr uint64_t kGpuId = 23456;
constexpr unsigned char kPrefills[] = {0x00, 0xAB};

amdsmi_status_t CallXgmiInfo(amdsmi_processor_handle handle, amdsmi_xgmi_info_t* info,
                             amdsmi_status_t expected) {
  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_xgmi_info", "", verbose);
  amdsmi_status_t status = amdsmi_get_xgmi_info(handle, info);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, status, expected);
  return status;
}

void ExpectOnlyHiveIdSet(const FakeKfdTopology& topology, uint64_t hive_id) {
  amdsmi_xgmi_info_t expected;
  std::memset(&expected, 0, sizeof(expected));
  expected.xgmi_hive_id = hive_id;

  for (unsigned char prefill : kPrefills) {
    SCOPED_TRACE(::testing::Message() << "prefill 0x" << std::hex << static_cast<int>(prefill));
    amdsmi_xgmi_info_t info;
    std::memset(&info, prefill, sizeof(info));

    ASSERT_EQ(CallXgmiInfo(topology.handle(kNode), &info, AMDSMI_STATUS_SUCCESS),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(info.xgmi_hive_id, hive_id);
    EXPECT_EQ(info.xgmi_lanes, 0u);
    EXPECT_EQ(info.xgmi_node_id, 0u);
    EXPECT_EQ(info.index, 0u);
    EXPECT_EQ(std::memcmp(&info, &expected, sizeof(info)), 0)
        << "a reserved or padding byte kept the prefill";
  }
}

TEST(GpuUnit, XgmiInfoNonXgmiGpuZeroesAllFields) {
  FakeSysfsTree tree;
  WriteGpuNode(tree, kNode, kCard, kGpuId);
  FakeKfdTopology topology(tree);

  ExpectOnlyHiveIdSet(topology, 0);
}

TEST(GpuUnit, XgmiInfoXgmiGpuReportsHiveIdAndZeroesTheRest) {
  constexpr uint64_t kHiveId = 0x1234567890ABCDEFull;

  FakeSysfsTree tree;
  WriteGpuNode(tree, kNode, kCard, kGpuId, kHiveId);
  FakeKfdTopology topology(tree);

  ExpectOnlyHiveIdSet(topology, kHiveId);
}

TEST(GpuUnit, XgmiInfoNullOutputIsInvalid) {
  FakeSysfsTree tree;
  WriteGpuNode(tree, kNode, kCard, kGpuId);
  FakeKfdTopology topology(tree);

  EXPECT_EQ(CallXgmiInfo(topology.handle(kNode), nullptr, AMDSMI_STATUS_INVAL),
            AMDSMI_STATUS_INVAL);
}

}  // namespace
