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

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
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

// A gpu_id that reads as something other than a number is bad topology data, not
// a hidden peer, so the query fails instead of returning an incomplete list.
TEST(SystemUnit, DiscoverGpuCpuLinksFailsOnMalformedPeerGpuId) {
  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/0, amd::smi::IOLINK_TYPE_PCIEXPRESS,
              /*weight=*/20);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/1, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  for (const char* gpu_id : {"", "\n", "garbage\n"}) {
    SCOPED_TRACE(::testing::PrintToString(gpu_id));
    tree.WriteFile("2/gpu_id", gpu_id);
    std::vector<amd::smi::GpuCpuLink> links;
    EXPECT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), ENXIO);
  }
}

// KFD opens the gpu_id of a GPU outside the process's device cgroup and fails
// the read with EPERM. /proc/1/timerslack_ns does the same for a process without
// CAP_SYS_NICE, so a link to it stands in for that file.
TEST(SystemUnit, DiscoverGpuCpuLinksSkipsPeerGpuIdThatFailsToRead) {
  const char* denied = "/proc/1/timerslack_ns";
  const int fd = ::open(denied, O_RDONLY | O_CLOEXEC);
  char byte;
  const bool read_denied = fd >= 0 && ::read(fd, &byte, 1) < 0 && errno == EPERM;
  if (fd >= 0) ::close(fd);
  if (!read_denied) {
    GTEST_SKIP() << denied << " does not open and then fail to read with EPERM";
  }

  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  tree.WriteFile("2/name", "");
  ASSERT_EQ(::symlink(denied, (tree.root() + "/2/gpu_id").c_str()), 0);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/0, amd::smi::IOLINK_TYPE_PCIEXPRESS,
              /*weight=*/20);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/1, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  uint64_t peer_gpu_id = 0;
  EXPECT_EQ(amd::smi::ReadKFDGpuId(2, &peer_gpu_id), EPERM);

  std::vector<amd::smi::GpuCpuLink> links;
  ASSERT_EQ(amd::smi::DiscoverGpuCpuLinks(1, &links), 0);
  ASSERT_EQ(links.size(), 1u);
  EXPECT_EQ(links[0].numa_node_id, 0u);
}

// A stale EPERM in errno before ReadKFDGpuId() must not turn a readable empty
// gpu_id file into a permission error instead of ENXIO.
TEST(SystemUnit, ReadKfdGpuIdEmptyFileIgnoresStaleErrno) {
  FakeSysfsTree tree;
  tree.WriteFile("2/gpu_id", "");
  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  uint64_t gpu_id = 0;
  errno = EPERM;
  EXPECT_EQ(amd::smi::ReadKFDGpuId(2, &gpu_id), ENXIO);
}

// A peer GPU whose gpu_id cannot be opened (chmod 0 -> EACCES, distinct from
// KFD's cgroup behavior where open succeeds and read fails with EPERM, covered
// by DiscoverGpuCpuLinksSkipsPeerGpuIdThatFailsToRead) must also be skipped so
// CPU link discovery still returns the CPU link.
TEST(SystemUnit, DiscoverGpuCpuLinksSkipsPermissionDeniedPeerGpuId) {
  constexpr mode_t kNoPermissions = 0000;

  FakeSysfsTree tree;
  WriteCpuNode(tree, /*node_idx=*/0);
  WriteGpuNode(tree, /*node_idx=*/1, /*card_idx=*/0, /*gpu_id=*/12345);
  tree.WriteFile("2/gpu_id", "23456\n");
  tree.SetPermissions("2/gpu_id", kNoPermissions);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/0, /*node_to=*/0, amd::smi::IOLINK_TYPE_PCIEXPRESS,
              /*weight=*/20);
  WriteIoLink(tree, /*node_idx=*/1, /*link_idx=*/1, /*node_to=*/2, amd::smi::IOLINK_TYPE_XGMI,
              /*weight=*/15);

  amd::smi::testing::ScopedOverride<std::string> kfd_root(amd::smi::test_hooks::KfdNodesPathRoot,
                                                          amd::smi::test_hooks::SetKfdNodesPathRoot,
                                                          tree.root());

  auto discover = [&]() -> amdsmi_status_t {
    uint64_t peer_gpu_id = 0;
    const int read_ret = amd::smi::ReadKFDGpuId(2, &peer_gpu_id);
    EXPECT_TRUE(read_ret == EACCES || read_ret == EPERM) << "unexpected errno: " << read_ret;

    std::vector<amd::smi::GpuCpuLink> links;
    const int discover_ret = amd::smi::DiscoverGpuCpuLinks(1, &links);
    EXPECT_EQ(discover_ret, 0);
    if (discover_ret != 0) {
      return AMDSMI_STATUS_FILE_ERROR;
    }

    EXPECT_EQ(links.size(), 1u);
    if (links.size() == 1u) {
      EXPECT_EQ(links[0].numa_node_id, 0u);
      EXPECT_EQ(links[0].type, amd::smi::IOLINK_TYPE_PCIEXPRESS);
    }
    return AMDSMI_STATUS_SUCCESS;
  };

  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(discover), AMDSMI_STATUS_SUCCESS);
}

}  // namespace
