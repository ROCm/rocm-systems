// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_activity() on GPUs split into compute partitions, through the real public API
// on synthetic devices and sysfs files: no GPU required.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_gpu_metrics.h"
#include "rocm_smi/rocm_smi_main.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::ScopedProcessorRegistration;

// What amdsmi_engine_usage_t holds for an activity that is not available.
constexpr uint32_t kNotAvailable = std::numeric_limits<uint16_t>::max();

// KFD ids no real GPU is likely to have, one per test processor.
constexpr uint64_t kFirstKfdGpuId = 0x5eed0;

template <typename T>
std::string Bytes(const T& table) {
  return std::string(reinterpret_cast<const char*>(&table), sizeof(table));
}

// One processor of a GPU, at sysfs/<card>, registered so that the public API accepts its handle.
class TestProcessor {
 public:
  explicit TestProcessor(const std::string& card)
      : card_(card),
        rocm_device_(sysfs_.root() + "/" + card),
        gpu_device_(rocm_device_.index(), card, amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {}

  amdsmi_processor_handle handle() const { return registration_.handle(); }

  // The compute partition mode, which only the first partition of a GPU reports.
  void WriteMode(const std::string& mode) {
    sysfs_.WriteFile(card_ + "/device/current_compute_partition", mode + "\n");
  }

  // The whole GPU's gpu_metrics, which only the first partition of a GPU has.
  void WriteGpuMetrics(uint16_t gfx, uint16_t umc, uint16_t mm) {
    amd::smi::AMDGpuMetrics_v10_t metrics{};
    metrics.m_common_header.m_structure_size = static_cast<uint16_t>(sizeof(metrics));
    metrics.m_common_header.m_format_revision = 1;
    metrics.m_common_header.m_content_revision = 0;
    metrics.m_average_gfx_activity = gfx;
    metrics.m_average_umc_activity = umc;
    metrics.m_average_mm_activity = mm;
    sysfs_.WriteFile(card_ + "/device/gpu_metrics", Bytes(metrics));
  }

  // The partition's own metrics: the busy percentage of each of its XCCs. The driver fills the
  // slots of the XCCs the partition does not have with all-ones.
  void WritePartitionMetrics(const std::vector<uint32_t>& gfx_busy) {
    amd::smi::AMDGpuMetrics_v18_Partition_v1_0_t metrics{};
    metrics.m_common_header.m_structure_size = static_cast<uint16_t>(sizeof(metrics));
    metrics.m_common_header.m_format_revision = 1;
    metrics.m_common_header.m_content_revision = 0;
    std::fill(std::begin(metrics.m_gfx_busy_inst), std::end(metrics.m_gfx_busy_inst),
              std::numeric_limits<uint32_t>::max());
    std::copy(gfx_busy.begin(), gfx_busy.end(), std::begin(metrics.m_gfx_busy_inst));
    sysfs_.WriteFile(card_ + "/device/xcp/xcp_metrics", Bytes(metrics));
  }

  // rocm_smi's address of a partition holds its ID in bits 31:28; reading it needs the
  // device's KFD node.
  void SetPartitionId(uint32_t partition_id) {
    const uint32_t index = rocm_device_.index();
    auto& device = *amd::smi::RocmSMI::getInstance().devices()[index];
    device.set_kfd_gpu_id(kFirstKfdGpuId + index);
    device.set_bdfid(uint64_t{partition_id} << 28);
    kfd_node_.emplace(kFirstKfdGpuId + index, index);
  }

 private:
  FakeSysfsTree sysfs_;
  std::string card_;
  ScopedRocmSmiDevice rocm_device_;
  AMDSmiDrm drm_;
  AMDSmiGPUDevice gpu_device_;
  ScopedProcessorRegistration registration_;
  std::optional<ScopedKfdNode> kfd_node_;
};

}  // namespace

// Each partition of a GPU split in two reports the rounded mean busy percentage of its own XCCs:
// not the whole GPU's average_gfx_activity, which only the first partition has. The memory and
// multimedia activity stay the whole GPU's on the first partition, and the second has none.
TEST(GpuUnit, GpuActivityOfAComputePartitionIsItsOwnXccs) {
  ScopedAmdsmiInit smi_init;

  TestProcessor first("card_dpx_0");
  first.WriteMode("DPX");
  first.WriteGpuMetrics(50, 7, 9);
  first.WritePartitionMetrics({100, 100, 99});

  TestProcessor second("card_dpx_1");
  second.SetPartitionId(1);
  second.WritePartitionMetrics({0, 30, 31});

  amdsmi_engine_usage_t usage{};
  ASSERT_EQ(amdsmi_get_gpu_activity(first.handle(), &usage), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(usage.gfx_activity, 100u);  // 99.67
  EXPECT_EQ(usage.umc_activity, 7u);
  EXPECT_EQ(usage.mm_activity, 9u);

  usage = {};
  ASSERT_EQ(amdsmi_get_gpu_activity(second.handle(), &usage), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(usage.gfx_activity, 20u);  // 20.33
  EXPECT_EQ(usage.umc_activity, kNotAvailable);
  EXPECT_EQ(usage.mm_activity, kNotAvailable);
}

// A GPU in SPX, or one that cannot be split (no mode, partition ID 0), keeps the whole GPU's
// activity, whatever its partition table reads.
TEST(GpuUnit, GpuActivityOfAWholeGpuIsTheGpuMetricsValue) {
  ScopedAmdsmiInit smi_init;

  TestProcessor spx("card_spx");
  spx.WriteMode("SPX");
  spx.WriteGpuMetrics(37, 7, 9);
  spx.WritePartitionMetrics({100, 100, 100, 100});

  TestProcessor unsplit("card_unsplit");
  unsplit.SetPartitionId(0);
  unsplit.WriteGpuMetrics(37, 7, 9);
  unsplit.WritePartitionMetrics({100, 100, 100, 100});

  for (const TestProcessor* gpu : {&spx, &unsplit}) {
    amdsmi_engine_usage_t usage{};
    ASSERT_EQ(amdsmi_get_gpu_activity(gpu->handle(), &usage), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(usage.gfx_activity, 37u);
    EXPECT_EQ(usage.umc_activity, 7u);
    EXPECT_EQ(usage.mm_activity, 9u);
  }
}

// A partition whose table has no XCC reading, or no table at all, reads as before: the first
// partition reports the whole GPU's activity, the others none.
TEST(GpuUnit, GpuActivityOfAPartitionWithoutXccReadingsIsTheWholeGpus) {
  ScopedAmdsmiInit smi_init;

  TestProcessor first("card_dpx_no_xcc_0");
  first.WriteMode("DPX");
  first.WriteGpuMetrics(50, 7, 9);
  first.WritePartitionMetrics({});

  TestProcessor second("card_dpx_no_table_1");
  second.SetPartitionId(1);

  amdsmi_engine_usage_t usage{};
  ASSERT_EQ(amdsmi_get_gpu_activity(first.handle(), &usage), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(usage.gfx_activity, 50u);
  EXPECT_EQ(amdsmi_get_gpu_activity(second.handle(), &usage), AMDSMI_STATUS_NOT_SUPPORTED);
}

// Only a busy value of 0-100 is an XCC reading: a value above 100 is N/A, as the all-ones of an
// XCC the partition does not have is, and stays out of the mean.
TEST(GpuUnit, GpuActivityOfAPartitionIgnoresBusyValuesAbove100) {
  ScopedAmdsmiInit smi_init;

  TestProcessor first("card_dpx_over_100_0");
  first.WriteMode("DPX");
  first.WriteGpuMetrics(50, 7, 9);
  first.WritePartitionMetrics({0, 200});

  TestProcessor second("card_dpx_over_100_1");
  second.SetPartitionId(1);
  second.WritePartitionMetrics({101, 30, 40});

  amdsmi_engine_usage_t usage{};
  ASSERT_EQ(amdsmi_get_gpu_activity(first.handle(), &usage), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(usage.gfx_activity, 0u);  // not 100, the mean of 0 and 200

  usage = {};
  ASSERT_EQ(amdsmi_get_gpu_activity(second.handle(), &usage), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(usage.gfx_activity, 35u);  // not 57, the mean of 101, 30 and 40
}

// A partition whose busy values are all above 100 has no XCC reading, so it reads as one
// without a table: the first partition reports the whole GPU's activity, the others none.
TEST(GpuUnit, GpuActivityOfAPartitionWithOnlyBusyValuesAbove100IsTheWholeGpus) {
  ScopedAmdsmiInit smi_init;

  TestProcessor first("card_dpx_all_over_100_0");
  first.WriteMode("DPX");
  first.WriteGpuMetrics(50, 7, 9);
  first.WritePartitionMetrics({200, 101});

  TestProcessor second("card_dpx_all_over_100_1");
  second.SetPartitionId(1);
  second.WritePartitionMetrics({150, 255});

  amdsmi_engine_usage_t usage{};
  ASSERT_EQ(amdsmi_get_gpu_activity(first.handle(), &usage), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(usage.gfx_activity, 50u);
  EXPECT_EQ(usage.umc_activity, 7u);
  EXPECT_EQ(usage.mm_activity, 9u);
  EXPECT_EQ(amdsmi_get_gpu_activity(second.handle(), &usage), AMDSMI_STATUS_NOT_SUPPORTED);
}
