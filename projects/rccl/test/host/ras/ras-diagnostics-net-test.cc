/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for `src/ras/diagnostics_net.cc`.

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "comm.h"
#include "ras/diagnostics_checks_common.h"

#include RAS_DIAGNOSTICS_NET_CC_PATH

namespace {

std::string FormatDeviceType(int type) {
  struct rasDiagnosticsNetDeviceData netData {};
  netData.netDeviceType = (int8_t)type;
  char buffer[256];
  rasDiagnosticsNetFormatProps(buffer, sizeof(buffer), &netData);
  return buffer;
}

TEST(RasDiagnosticsNetMicrotest, FormatProps_NamesEveryNetDeviceTypeIncludingRcclGinBackends) {
  EXPECT_NE(FormatDeviceType(NCCL_NET_DEVICE_HOST).find("net device type=Host,"), std::string::npos);
  EXPECT_NE(FormatDeviceType(NCCL_NET_DEVICE_GIN_EFA_GDA).find("net device type=GIN EFA GDA,"), std::string::npos);
  EXPECT_NE(FormatDeviceType(NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA).find("net device type=GIN rocSHMEM GDA,"),
            std::string::npos);
  EXPECT_NE(FormatDeviceType(NCCL_NET_DEVICE_GIN_ANVIL_SDMA).find("net device type=GIN Anvil SDMA,"),
            std::string::npos);
  EXPECT_NE(FormatDeviceType(NCCL_NET_DEVICE_GIN_ANVIL_SDMA + 1).find("net device type=unknown,"), std::string::npos);
  EXPECT_NE(FormatDeviceType(-1).find("net device type=unknown,"), std::string::npos);
}

std::vector<std::string> g_lines;

ncclResult_t RecordingEmit(void* /*target*/, const char* line) {
  g_lines.emplace_back(line);
  return ncclSuccess;
}

bool AnyLineContains(const std::string& needle) {
  for (const std::string& line : g_lines) {
    if (line.find(needle) != std::string::npos) return true;
  }
  return false;
}

struct NetRecord {
  int rank;
  uint64_t hostHash;
  const char* name;
  int speed;
  int netDeviceType = NCCL_NET_DEVICE_HOST;
  int linkLayer = RAS_DIAG_NET_LINK_INFINIBAND;
  int portState = RAS_DIAG_NET_PORT_ACTIVE;
  bool ibVerbsWithoutDevice = false;
};

std::vector<char> MakeRecords(const std::vector<NetRecord>& entries) {
  const size_t stride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsNetDeviceData));
  std::vector<char> records(entries.size() * stride, 0);
  for (size_t index = 0; index < entries.size(); index++) {
    const auto& entry = entries[index];
    auto* header = reinterpret_cast<struct rasDiagnosticsRankHeader*>(records.data() + index * stride);
    header->commId = {0x1234, 0x10, 0x20};
    header->commRank = entry.rank;
    header->commNRanks = 4;
    auto* netData =
      reinterpret_cast<struct rasDiagnosticsNetDeviceData*>(records.data() + index * stride + sizeof(*header));
    netData->hostHash = entry.hostHash;
    netData->speed = entry.speed;
    netData->port = 1;
    netData->netDeviceType = entry.netDeviceType;
    netData->linkLayer = entry.linkLayer;
    netData->portState = entry.portState;
    netData->physState = RAS_DIAG_NET_PHYS_LINKUP;
    netData->ibVerbsWithoutDevice = entry.ibVerbsWithoutDevice;
    snprintf(netData->name, sizeof(netData->name), "%s", entry.name);
  }
  return records;
}

ncclResult_t Summarize(const std::vector<char>& records) {
  rasDiagnosticsReporter reporter{};
  reporter.emit = RecordingEmit;
  g_lines.clear();
  return rasDiagnosticsNetDeviceSummarize(nullptr, &reporter, records.data(), (int)records.size());
}

TEST(RasDiagnosticsNetMicrotest, Summarize_ReportsConsistentNicsAcrossNodes) {
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords({{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                                {2, 2, "mlx5_0", 400000}, {3, 2, "mlx5_0", 400000}})));
  EXPECT_TRUE(AnyLineContains("[OK]   Net device: NIC configuration consistent across 2 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("differ"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_FlagsSpeedMismatchAcrossAndWithinNodes) {
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords({{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                                {2, 2, "mlx5_0", 400000}, {3, 2, "mlx5_0", 200000}})));
  EXPECT_TRUE(AnyLineContains("Net device mlx5_0:1: rank(s) {3} differ from rank 0"));
  EXPECT_TRUE(AnyLineContains("speed=400000 Mbps, link layer=InfiniBand, state=ACTIVE/LinkUp"));
  EXPECT_TRUE(AnyLineContains("differs within 1 of 2 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_FlagsDeviceMissingOnANode) {
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords({{0, 1, "mlx5_0", 400000}, {0, 1, "mlx5_1", 400000},
                                                {1, 1, "mlx5_0", 400000}, {2, 2, "mlx5_0", 400000},
                                                {3, 2, "mlx5_0", 400000}})));
  EXPECT_TRUE(AnyLineContains("Net device mlx5_1:1: reported on only 1 of 2 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_FlagsInactivePortsEvenWhenAllRanksAgree) {
  std::vector<NetRecord> entries = {{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                   {2, 2, "mlx5_0", 400000}, {3, 2, "mlx5_0", 400000}};
  for (auto& entry : entries) entry.portState = 1;
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords(entries)));
  EXPECT_TRUE(AnyLineContains("(port is not active)"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_CountsUninspectedHostsAsExpectedNodes) {
  std::vector<NetRecord> entries = {{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                   {2, 2, "mlx5_0", 400000}, {3, 3, "", 0}};
  entries.back().ibVerbsWithoutDevice = true;
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords(entries)));
  EXPECT_TRUE(AnyLineContains("Net device: not inspected across 1 ranks in comm 0x1234"));
  EXPECT_TRUE(AnyLineContains("Net device mlx5_0:1: reported on only 2 of 3 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("skipped across"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_ExcludesSkippedHostsFromExpectedNodes) {
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords({{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                                {2, 2, "mlx5_0", 400000}, {3, 3, "", 0}})));
  EXPECT_TRUE(AnyLineContains("Net device: skipped across 1 ranks in comm 0x1234"));
  EXPECT_TRUE(AnyLineContains("[OK]   Net device: NIC configuration consistent across 2 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("not inspected across"));
  EXPECT_FALSE(AnyLineContains("reported on only"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_ReportsIncompleteCommunicatorsWithoutAllClear) {
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords({{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                                {2, 2, "mlx5_0", 400000}})));
  EXPECT_TRUE(AnyLineContains("Net device: diagnostics incomplete, gathered 3/4 ranks in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_FlagsDeviceTypeMismatch) {
  std::vector<NetRecord> entries = {{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                   {2, 2, "mlx5_0", 400000}, {3, 2, "mlx5_0", 400000}};
  entries.back().netDeviceType = NCCL_NET_DEVICE_GIN_ANVIL_SDMA;
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords(entries)));
  EXPECT_TRUE(AnyLineContains("Net device mlx5_0:1: rank(s) {3} differ from rank 0"));
  EXPECT_TRUE(AnyLineContains("differs within 1 of 2 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Summarize_FlagsLinkLayerMismatch) {
  std::vector<NetRecord> entries = {{0, 1, "mlx5_0", 400000}, {1, 1, "mlx5_0", 400000},
                                   {2, 2, "mlx5_0", 400000}, {3, 2, "mlx5_0", 400000}};
  entries.back().linkLayer = RAS_DIAG_NET_LINK_ETHERNET;
  ASSERT_EQ(ncclSuccess, Summarize(MakeRecords(entries)));
  EXPECT_TRUE(AnyLineContains("Net device mlx5_0:1: rank(s) {3} differ from rank 0"));
  EXPECT_TRUE(AnyLineContains("differs within 1 of 2 nodes in comm 0x1234"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST(RasDiagnosticsNetMicrotest, Prepare_ExpandsMergedDevicesIntoUniqueMembers) {
  std::vector<ncclTopoNetPropertiesSnapshot> props(4);
  const char* names[] = {"mlx5_0+mlx5_1", "mlx5_0", "mlx5_1", "mlx5_9"};
  for (int index = 0; index < 4; index++) {
    props[index].propertiesValid = index != 3;
    props[index].vProps.ndevs = 1;
    props[index].vProps.devs[0] = index;
    props[index].speed = 100000 * (index + 1);
    props[index].port = 1;
    props[index].netDeviceType = NCCL_NET_DEVICE_HOST;
    snprintf(props[index].name, sizeof(props[index].name), "%s", names[index]);
  }
  props[0].vProps.ndevs = 2;
  props[0].vProps.devs[0] = 2;
  props[0].vProps.devs[1] = 1;

  std::vector<struct rasDiagnosticsNetDeviceData> out(4);
  ASSERT_EQ(2, rasDiagnosticsNetDevicePrepare(props.data(), 4, 0xabc, reinterpret_cast<char*>(out.data()),
                                              sizeof(out[0]), 4));
  EXPECT_STREQ("mlx5_1", out[0].name);
  EXPECT_STREQ("mlx5_0", out[1].name);
  EXPECT_EQ(300000, out[0].speed);
  EXPECT_EQ(200000, out[1].speed);
  for (int index = 0; index < 2; index++) {
    EXPECT_EQ(0xabcu, out[index].hostHash);
    EXPECT_EQ(1, out[index].port);
    EXPECT_EQ(NCCL_NET_DEVICE_HOST, out[index].netDeviceType);
  }
}

}  // namespace
