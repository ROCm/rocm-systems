// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The BDFs amdsmi reports on the WSL backend must match what rocdxg reports through
// rocdxg_smi_get_device_info(). Skipped unless the WSL backend is active.

#include "config/amd_smi_config.h"

#if defined(ENABLE_WSL_BACKEND)

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_wsl_device.h"
#include "functional/wsl/wsl_fixture.h"
#include "hsakmt/hsakmt.h"
#include "hsakmt/rocdxg_smi.h"

namespace {

uint64_t PackBdf(uint64_t domain, uint64_t bus, uint64_t device, uint64_t function) {
  return (domain << 16) | (bus << 8) | (device << 3) | function;
}

std::vector<uint64_t> PublicBdfs() {
  std::vector<uint64_t> bdfs;
  uint32_t socket_count = 0;
  if (amdsmi_get_socket_handles(&socket_count, nullptr) != AMDSMI_STATUS_SUCCESS) return bdfs;
  std::vector<amdsmi_socket_handle> sockets(socket_count);
  if (amdsmi_get_socket_handles(&socket_count, sockets.data()) != AMDSMI_STATUS_SUCCESS) {
    return bdfs;
  }
  for (auto socket : sockets) {
    uint32_t count = 0;
    if (amdsmi_get_processor_handles(socket, &count, nullptr) != AMDSMI_STATUS_SUCCESS) continue;
    std::vector<amdsmi_processor_handle> procs(count);
    if (amdsmi_get_processor_handles(socket, &count, procs.data()) != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    for (uint32_t i = 0; i < count; ++i) {
      amdsmi_bdf_t bdf{};
      if (amdsmi_get_gpu_device_bdf(procs[i], &bdf) != AMDSMI_STATUS_SUCCESS) continue;
      bdfs.push_back(PackBdf(bdf.bdf.domain_number, bdf.bdf.bus_number, bdf.bdf.device_number,
                             bdf.bdf.function_number));
    }
  }
  return bdfs;
}

std::vector<uint64_t> RocdxgBdfs(uint32_t num_nodes) {
  std::vector<uint64_t> bdfs;
  for (uint32_t node = 0; node < num_nodes; ++node) {
    HsaNodeProperties props = {};
    if (hsaKmtGetNodeProperties(node, &props) != HSAKMT_STATUS_SUCCESS) continue;
    if (props.NumFComputeCores == 0) continue;
    rocdxg_smi_device_info_t info{};
    if (rocdxg_smi_get_device_info(node, &info) != HSAKMT_STATUS_SUCCESS) continue;
    bdfs.push_back(PackBdf(info.bdf.domain_number, info.bdf.bus_number, info.bdf.device_number,
                           info.bdf.function_number));
  }
  return bdfs;
}

}  // namespace

TEST_F(WslFunctionalReadOnly, PublicBdfMatchesRocdxgDeviceInfo) {
  RequireGpu();
  if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) {
    GTEST_SKIP() << "amdsmi_init failed";
  }
  if (!amd::smi::WSLGPUBackend::IsActive()) {
    amdsmi_shut_down();
    GTEST_SKIP() << "WSL backend not active";
  }

  std::vector<uint64_t> expected = RocdxgBdfs(num_nodes_);
  std::vector<uint64_t> actual = PublicBdfs();
  amdsmi_shut_down();

  ASSERT_FALSE(expected.empty());
  std::sort(expected.begin(), expected.end());
  std::sort(actual.begin(), actual.end());
  EXPECT_EQ(actual, expected);
}

#endif  // ENABLE_WSL_BACKEND
