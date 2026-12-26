// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit tests for amd::smi::DiscoverGpuCpuLinks() (rocm_smi_cpu_link.cc), the
// backing layer for amdsmi_get_gpu_cpu_links(). Exercises it directly against
// a mock KFD topology via the KfdNodesPathRoot test hook, the same hook used
// by kfd_numa_node_test.cc in this directory -- no GPU or node_handle/board
// fabrication involved, so there is no WSLGPUBackend short-circuit to guard
// against here (DiscoverGpuCpuLinks and its callees have no
// ENABLE_WSL_BACKEND branch; WSLGPUBackend only intercepts the amd_smi.cc
// public-API layer, which this test does not go through).

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <string>
#include <vector>

#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi_cpu_link.h"
#include "rocm_smi/rocm_smi_io_link.h"
#include "rocm_smi/rocm_smi_kfd.h"
#include "test_fixture_utils.h"

namespace {

// MI450-like topology: GPU node 1 has a direct XGMI io_link to CPU node 0.
TEST(SystemUnit, DiscoverGpuCpuLinksFindsDirectXgmiCpuLink) {
  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/0, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  std::vector<amd::smi::GpuCpuLink> links;
  ASSERT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), 0);

  ASSERT_EQ(links.size(), 1u);
  EXPECT_EQ(links[0].numa_node_id, 0u);
  EXPECT_EQ(links[0].type, amd::smi::IOLINK_TYPE_XGMI);
}

// GPU node 1's only io_link neighbor is peer GPU node 2 (not a CPU) -- no CPU
// link exists, which must be reported as an empty, successful result.
TEST(SystemUnit, DiscoverGpuCpuLinksEmptyWhenOnlyPeerGpuNeighbor) {
  FakeSysfsTree tree;
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  WriteGpuNode(tree, /*node_idx=*/2, /*card_idx=*/1, /*gpu_id=*/23456);  // peer GPU, not a CPU node
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  std::vector<amd::smi::GpuCpuLink> links;
  ASSERT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), 0);
  EXPECT_TRUE(links.empty());
}

// GPU node 1 has both a peer-GPU XGMI neighbor and a direct CPU PCIe
// neighbor -- only the CPU link must be reported.
TEST(SystemUnit, DiscoverGpuCpuLinksIgnoresNonCpuNeighbors) {
  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  WriteGpuNode(tree, /*node_idx=*/2, /*card_idx=*/1, /*gpu_id=*/23456);  // peer GPU, not a CPU node
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/1, /*node_to=*/0, amd::smi::IOLINK_TYPE_PCIEXPRESS,
              /*weight=*/20);
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  std::vector<amd::smi::GpuCpuLink> links;
  ASSERT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), 0);

  ASSERT_EQ(links.size(), 1u);
  EXPECT_EQ(links[0].numa_node_id, 0u);
  EXPECT_EQ(links[0].type, amd::smi::IOLINK_TYPE_PCIEXPRESS);
}

// GPU node 1 has two io_link neighbors: a real CPU (node 0) and a peer whose
// gpu_id file exists but can't be read as a clean number (node 2) -- e.g. a
// real GPU peer whose sysfs read is permission-denied by a container/device
// cgroup restriction, which ReadKFDGpuId() observes as empty content (not a
// missing file) and reports as ENXIO, not ENOENT. The unreadable neighbor's
// identity can't be determined, so it must be skipped -- neither
// misclassified as a CPU link nor treated as a hard failure for the whole
// query.
TEST(SystemUnit, DiscoverGpuCpuLinksSkipsNeighborWithUnreadableGpuId) {
  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  tree.WriteFile("2/gpu_id", "");  // exists but empty: ReadKFDGpuId() -> ENXIO
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/0, amd::smi::IOLINK_TYPE_PCIEXPRESS,
              /*weight=*/20);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/1, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  std::vector<amd::smi::GpuCpuLink> links;
  ASSERT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), 0);

  ASSERT_EQ(links.size(), 1u);
  EXPECT_EQ(links[0].numa_node_id, 0u);
  EXPECT_EQ(links[0].type, amd::smi::IOLINK_TYPE_PCIEXPRESS);
}

// GPU node 1 has a CPU neighbor (node 0) and a peer GPU (node 2) whose gpu_id
// file denies access (EACCES/EPERM, as under cgroup/Slurm/k8s per-GPU
// isolation). ReadKFDGpuId() must report the permission error rather than
// conflating it with ENXIO, and DiscoverGpuCpuLinks() must skip that peer and
// still return the CPU link cleanly.
TEST(SystemUnit, DiscoverGpuCpuLinksSkipsPermissionDeniedPeerGpuId) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "Root bypasses chmod(0) permission checks";
  }

  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  tree.WriteFile("2/gpu_id", "23456\n");
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/0, amd::smi::IOLINK_TYPE_PCIEXPRESS,
              /*weight=*/20);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/1, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);

  const std::string peer_gpu_id_path = tree.root() + "/2/gpu_id";
  ASSERT_EQ(::chmod(peer_gpu_id_path.c_str(), 0), 0);
  struct RestorePermissions {
    std::string path;
    ~RestorePermissions() { ::chmod(path.c_str(), 0644); }
  } restore{peer_gpu_id_path};

  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  uint64_t peer_gpu_id = 0;
  const int read_ret = amd::smi::ReadKFDGpuId(2, &peer_gpu_id);
  EXPECT_TRUE(read_ret == EACCES || read_ret == EPERM) << "unexpected errno: " << read_ret;

  std::vector<amd::smi::GpuCpuLink> links;
  ASSERT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), 0);

  ASSERT_EQ(links.size(), 1u);
  EXPECT_EQ(links[0].numa_node_id, 0u);
  EXPECT_EQ(links[0].type, amd::smi::IOLINK_TYPE_PCIEXPRESS);
}

}  // namespace
