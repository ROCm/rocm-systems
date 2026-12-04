// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit tests for WSLGPUBackend activation and detection logic.
// No-op unless the WSL backend was compiled in (ENABLE_WSL_BACKEND=ON).

#include "config/amd_smi_config.h"

#if defined(ENABLE_WSL_BACKEND)

#include <gtest/gtest.h>
#include <unistd.h>

#include <set>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "amd_smi/impl/amd_smi_socket.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "amd_smi/impl/amd_smi_wsl_device.h"
#include "test_fixture_utils.h"

using amd::smi::AMDSmiProcessor;
using amd::smi::AMDSmiSocket;
using amd::smi::WSLGPUBackend;

// IsActive() is false before any TryPopulate() call.
TEST(GpuUnit, InactiveByDefault) { EXPECT_FALSE(WSLGPUBackend::IsActive()); }

// TryPopulate() on a machine without /dev/dxg returns NOT_SUPPORTED.
// Skipped on real WSL machines where /dev/dxg is present.
TEST(GpuUnit, TryPopulateWithoutDxg) {
  if (access("/dev/dxg", F_OK) == 0) {
    GTEST_SKIP() << "/dev/dxg present — skipped on WSL machines";
  }
  std::vector<AMDSmiSocket*> sockets;
  std::set<AMDSmiProcessor*> processors;
  amdsmi_status_t r = WSLGPUBackend::TryPopulate(sockets, processors);
  EXPECT_EQ(r, AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_TRUE(sockets.empty());
  EXPECT_TRUE(processors.empty());
  EXPECT_FALSE(WSLGPUBackend::IsActive());
}

// TryPopulate() checks the dxg device at the DxgDevPath() hook, not a hard-coded /dev/dxg: a
// missing path is "not WSL" even on a WSL host, and a present one is "WSL" even on a host
// without the device.
TEST(GpuUnit, TryPopulateReadsDxgDevPathHook) {
  FakeSysfsTree tree;
  std::vector<AMDSmiSocket*> sockets;
  std::set<AMDSmiProcessor*> processors;
  {
    amd::smi::testing::ScopedOverride<std::string> dxg(amd::smi::test_hooks::DxgDevPath,
                                                       amd::smi::test_hooks::SetDxgDevPath,
                                                       tree.root() + "/dxg");
    EXPECT_EQ(WSLGPUBackend::TryPopulate(sockets, processors), AMDSMI_STATUS_NOT_SUPPORTED)
        << "an absent dxg device at the hooked path must not select the WSL backend";
    EXPECT_TRUE(sockets.empty());
    EXPECT_FALSE(WSLGPUBackend::IsActive());
  }

  tree.WriteFile("dxg", "");
  amdsmi_status_t status = AMDSMI_STATUS_NOT_SUPPORTED;
  {
    amd::smi::testing::ScopedOverride<std::string> dxg(amd::smi::test_hooks::DxgDevPath,
                                                       amd::smi::test_hooks::SetDxgDevPath,
                                                       tree.root() + "/dxg");
    status = WSLGPUBackend::TryPopulate(sockets, processors);
  }
  EXPECT_NE(status, AMDSMI_STATUS_NOT_SUPPORTED)
      << "a dxg device at the hooked path must be treated as WSL, whatever /dev/dxg holds";
  for (auto* socket : sockets) delete socket;
  if (WSLGPUBackend::IsActive()) EXPECT_EQ(WSLGPUBackend::Shutdown(), AMDSMI_STATUS_SUCCESS);
}

// FakeKfdTopology runs KFD/DRM discovery over its fake tree even where the dxg device exists, so
// the handles it returns come from the tree, not from the WSL backend.
TEST(GpuUnit, FakeKfdTopologyBypassesWslBackend) {
  constexpr uint32_t kNode = 0;
  constexpr uint32_t kCard = 0;
  constexpr uint64_t kGpuId = 4242;
  FakeSysfsTree tree;
  WriteGpuNode(tree, kNode, kCard, kGpuId);
  FakeKfdTopology topology(tree);

  EXPECT_FALSE(WSLGPUBackend::IsActive())
      << "FakeKfdTopology discovery selected the WSL backend instead of its fake KFD tree";
  amdsmi_kfd_info_t info{};
  ASSERT_EQ(amdsmi_get_gpu_kfd_info(topology.handle(kNode), &info), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(info.node_id, kNode) << "KFD node id must come from the fake topology";
  EXPECT_EQ(info.kfd_id, kGpuId) << "KFD id must be the fake node's gpu_id";
}

#endif  // ENABLE_WSL_BACKEND
