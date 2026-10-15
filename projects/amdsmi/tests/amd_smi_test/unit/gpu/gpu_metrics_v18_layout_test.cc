// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gpu_metrics v1.8 and xcp_metrics v1.0 are fixed C structs written by amdgpu
// (struct gpu_metrics_v1_8 and struct amdgpu_partition_metrics_v1_0 in
// drivers/gpu/drm/amd/include/kgd_pp_interface.h). These tests place values at the
// kernel's byte offsets, not at our structs' offsets, and read them back.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_gpu_metrics.h"
#include "test_fixture_utils.h"

namespace {

// struct amdgpu_xcp_metrics_v1_2 (MAX_XCC 8, NUM_JPEG_ENG_V1 40, NUM_VCN 4)
constexpr std::size_t kXcpGfxBusyInst = 0;
constexpr std::size_t kXcpGfxBelowHostLimitTotalAcc = 376;
constexpr std::size_t kXcpSize = 440;

// struct gpu_metrics_v1_8
constexpr std::size_t kV18XcpStats = 344;
constexpr std::size_t kV18PcieLcPerfOtherEndRecovery = 3864;
constexpr std::size_t kV18Size = 3872;

// struct amdgpu_partition_metrics_v1_0
constexpr std::size_t kXcpV10GfxBusyInst = 48;
constexpr std::size_t kXcpV10GfxBelowHostLimitTotalAcc = 424;
constexpr std::size_t kXcpV10Size = 488;

constexpr uint16_t kNotAvailable16 = std::numeric_limits<uint16_t>::max();

template <typename T>
void Put(std::string& blob, std::size_t offset, T value) {
  ASSERT_LE(offset + sizeof(T), blob.size());
  std::memcpy(blob.data() + offset, &value, sizeof(T));
}

std::string MetricsBlob(std::size_t size, uint8_t format_revision, uint8_t content_revision) {
  std::string blob(size, '\0');
  amd::smi::AMDGpuMetricsHeader_v1_t header{};
  header.m_structure_size = static_cast<uint16_t>(size);
  header.m_format_revision = format_revision;
  header.m_content_revision = content_revision;
  std::memcpy(blob.data(), &header, sizeof(header));
  return blob;
}

}  // namespace

TEST(GpuUnit, GPUMetricsV18ReadsKernelLayout) {
  EXPECT_EQ(sizeof(amd::smi::amdgpu_xcp_metrics_v1_2), kXcpSize);
  EXPECT_EQ(sizeof(amd::smi::AMDGpuMetrics_v18_t), kV18Size);

  auto blob = MetricsBlob(kV18Size, 1, 8);
  for (std::size_t xcp = 0; xcp < RSMI_MAX_NUM_XCP; ++xcp) {
    const std::size_t base = kV18XcpStats + xcp * kXcpSize;
    Put<uint32_t>(blob, base + kXcpGfxBusyInst, 0x1000 + static_cast<uint32_t>(xcp));
    Put<uint64_t>(blob, base + kXcpGfxBelowHostLimitTotalAcc + 7 * sizeof(uint64_t),
                  0xA000000000000000ULL + xcp);
  }
  Put<uint32_t>(blob, kV18PcieLcPerfOtherEndRecovery, 0xC0FFEE);

  FakeSysfsTree tree;
  tree.WriteFile("card0/device/gpu_metrics", blob);
  const ScopedRocmSmiDevice device(tree.root() + "/card0");

  rsmi_gpu_metrics_t metrics{};
  ASSERT_EQ(rsmi_dev_gpu_metrics_info_get(device.index(), &metrics), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(metrics.common_header.content_revision, 8);

  for (std::size_t xcp = 0; xcp < RSMI_MAX_NUM_XCP; ++xcp) {
    SCOPED_TRACE(testing::Message() << "xcp_stats[" << xcp << "]");
    EXPECT_EQ(metrics.xcp_stats[xcp].gfx_busy_inst[0], 0x1000 + xcp);
    EXPECT_EQ(metrics.xcp_stats[xcp].gfx_below_host_limit_total_acc[7],
              0xA000000000000000ULL + xcp);
    EXPECT_EQ(metrics.xcp_stats[xcp].temperature_xcd[0], kNotAvailable16)
        << "v1.8 carries no XCD temperature";
  }
  EXPECT_EQ(metrics.pcie_lc_perf_other_end_recovery, 0xC0FFEEu);
}

TEST(GpuUnit, XCPMetricsV10ReadsKernelLayout) {
  EXPECT_EQ(sizeof(amd::smi::AMDGpuMetrics_v18_Partition_v1_0_t), kXcpV10Size);

  auto blob = MetricsBlob(kXcpV10Size, 1, 0);
  Put<uint32_t>(blob, kXcpV10GfxBusyInst, 0x1234);
  Put<uint64_t>(blob, kXcpV10GfxBelowHostLimitTotalAcc + 7 * sizeof(uint64_t),
                0xB000000000000007ULL);

  FakeSysfsTree tree;
  tree.WriteFile("card0/device/xcp/xcp_metrics", blob);
  const ScopedRocmSmiDevice device(tree.root() + "/card0");

  rsmi_gpu_metrics_t metrics{};
  ASSERT_EQ(rsmi_dev_gpu_partition_metrics_info_get(device.index(), &metrics), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(metrics.xcp_stats[0].gfx_busy_inst[0], 0x1234u);
  EXPECT_EQ(metrics.xcp_stats[0].gfx_below_host_limit_total_acc[7], 0xB000000000000007ULL);
  EXPECT_EQ(metrics.xcp_stats[0].temperature_xcd[0], kNotAvailable16)
      << "xcp_metrics v1.0 carries no XCD temperature";
}
