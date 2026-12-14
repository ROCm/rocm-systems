/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for `src/ras/diagnostics_net.cc`.

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include "comm.h"
#include "ScopedHook.h"
#include "fakes/os_fakes.h"
#include "fakes/ras_diagnostics_test_support.h"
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

class RasDiagnosticsNetSysfsMicrotest : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_NE(nullptr, mkdtemp(root_)); }
  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(root_, error);
    EXPECT_FALSE(error) << error.message();
  }
  char root_[64] = "/tmp/rccl-ras-net-XXXXXX";
};

// On multiplane NICs, sysfs reports one plane's rate, not the plugin's aggregate speed.
TEST_F(RasDiagnosticsNetSysfsMicrotest, ReadPortAttrs_KeepsPluginSpeedOverSysfsRate) {
  const std::string ports = std::string(root_) + "/mlx5_0/ports";
  ASSERT_EQ(0, mkdir((std::string(root_) + "/mlx5_0").c_str(), 0700));
  ASSERT_EQ(0, mkdir(ports.c_str(), 0700));
  ASSERT_EQ(0, mkdir((ports + "/1").c_str(), 0700));
  FILE* state = fopen((ports + "/1/state").c_str(), "w");  // rasDiagnosticsNetHasOnePort() probes it with access()
  ASSERT_NE(nullptr, state);
  fclose(state);
  ScopedHook sysfs(g_ncclOsTopoGetStrFromSys, [](const char*, const char* file, char* value, int maxLen) {
    const char* answer = strcmp(file, "link_layer") == 0   ? "InfiniBand"
                         : strcmp(file, "state") == 0      ? "4: ACTIVE"
                         : strcmp(file, "phys_state") == 0 ? "5: LinkUp"
                         : strcmp(file, "rate") == 0       ? "200 Gb/sec (4X HDR)"
                                                           : "";
    snprintf(value, maxLen, "%s", answer);
    return ncclSuccess;
  });

  struct rasDiagnosticsNetDeviceData netData {};
  snprintf(netData.name, sizeof(netData.name), "mlx5_0");
  netData.speed = 400000;
  rasDiagnosticsNetReadPortAttrs(&netData, root_);

  EXPECT_EQ(1, netData.port);
  EXPECT_EQ(RAS_DIAG_NET_LINK_INFINIBAND, netData.linkLayer);
  EXPECT_EQ(4, netData.portState);
  EXPECT_EQ(400000, netData.speed) << "the sysfs rate replaced the plugin's port speed";
}

// Two nodes, one rank each; optionally omit the second NIC or change its node's first NIC speed.
std::vector<std::string> SummarizeTwoNodes(bool secondDeviceOnBothNodes, int secondNodeSpeed = 400000,
                                         int devicesPerNode = 2) {
  std::vector<std::pair<rasDiagnosticsRankHeader, rasDiagnosticsNetDeviceData>> records;
  for (int rank = 0; rank < 2; rank++) {
    for (int dev = 0; dev < (rank == 0 || secondDeviceOnBothNodes ? devicesPerNode : 1); dev++) {
      rasDiagnosticsRankHeader header{};
      header.commId.commHash = 0x4000;
      header.commRank = rank;
      header.commNRanks = 2;
      rasDiagnosticsNetDeviceData netData{};
      netData.hostHash = 0x100 + rank;
      netData.speed = rank == 1 && dev == 0 ? secondNodeSpeed : 400000;
      netData.port = 1;
      netData.linkLayer = RAS_DIAG_NET_LINK_INFINIBAND;
      netData.portState = 4;
      netData.physState = 5;
      snprintf(netData.name, sizeof(netData.name), "mlx5_%d", dev);
      records.emplace_back(header, netData);
    }
  }
  const std::vector<char> data = ras_test::BuildRecords(records);
  ras_test::ReporterState state;
  const rasDiagnosticsReporter reporter = ras_test::MakeReporter(&state);
  rasDiagnosticsContext ctx{};
  EXPECT_EQ(ncclSuccess, rasDiagnosticsNetDeviceSummarize(&ctx, &reporter, data.data(), (int)data.size()));
  return state.lines;
}

// Healthy NICs go to NCCL_DEBUG_SUBSYS=DIAG; the report holds one summary line.
TEST(RasDiagnosticsNetMicrotest, Summarize_HealthyNicsYieldOneSummaryLine) {
  const std::vector<std::string> lines = SummarizeTwoNodes(/*secondDeviceOnBothNodes=*/true);
  ASSERT_EQ(1u, lines.size()) << (lines.empty() ? "" : lines[0]);
  EXPECT_EQ("[OK]   Net device: NIC configuration consistent across 2 nodes in comm 0x4000", lines[0]);
}

// A failing NIC is reported on its own; the healthy one and the "consistent" summary are not.
TEST(RasDiagnosticsNetMicrotest, Summarize_ReportsOnlyFailingNics) {
  const std::vector<std::string> lines = SummarizeTwoNodes(/*secondDeviceOnBothNodes=*/false);
  ASSERT_EQ(1u, lines.size()) << (lines.empty() ? "" : lines[0]);
  EXPECT_EQ(0u, lines[0].find("[INFO] Net device mlx5_1:1: ")) << lines[0];
  EXPECT_NE(std::string::npos, lines[0].find("reported on only 1 of 2 nodes")) << lines[0];
}

TEST(RasDiagnosticsNetMicrotest, Summarize_SpeedMismatchYieldsOnlyMismatchLine) {
  const std::vector<std::string> lines = SummarizeTwoNodes(true, 200000, 1);
  ASSERT_EQ(1u, lines.size());
  EXPECT_EQ(0u, lines[0].find("[INFO] Net device mlx5_0:1: ")) << lines[0];
  EXPECT_NE(std::string::npos, lines[0].find("rank(s) {1} differ from rank 0")) << lines[0];
  EXPECT_NE(std::string::npos, lines[0].find("speed=400000 Mbps")) << lines[0];
  EXPECT_EQ(std::string::npos, lines[0].find("[OK]"));
  EXPECT_EQ(std::string::npos, lines[0].find("mlx5_1"));
}

}  // namespace
