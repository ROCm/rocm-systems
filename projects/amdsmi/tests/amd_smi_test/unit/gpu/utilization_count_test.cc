// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for amdsmi_get_utilization_count(). The firmware leaves the gfx and memory
// activity accumulators of gpu_metrics at all ones when it does not provide them, which is not a
// value: a caller that subtracts two samples would see 0% busy under full load. A fake sysfs tree
// holds the gpu_metrics table.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_gpu_metrics.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::test_hooks::SetSysfsDrmRoot;
using amd::smi::test_hooks::SysfsDrmRoot;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr char kCard[] = "card_util_count";
constexpr uint32_t kNotAvailable = std::numeric_limits<uint32_t>::max();
constexpr uint64_t kTimestamp = 123456789;

// What amdsmi_get_utilization_count() returns for the requested counter types of a fake GPU whose
// gpu_metrics (v1.3) holds these accumulators.
struct Result {
  amdsmi_status_t status;
  amdsmi_utilization_counter_t counters[2];
  uint64_t timestamp;
};

Result Query(uint32_t gfx_acc, uint32_t mem_acc, amdsmi_utilization_counter_type_t first,
             amdsmi_utilization_counter_type_t second) {
  FakeSysfsTree tree;
  amd::smi::AMDGpuMetrics_v13_t metrics{};
  metrics.m_common_header.m_structure_size = static_cast<uint16_t>(sizeof(metrics));
  metrics.m_common_header.m_format_revision = 1;
  metrics.m_common_header.m_content_revision = 3;
  metrics.m_gfx_activity_acc = gfx_acc;
  metrics.m_mem_activity_acc = mem_acc;
  metrics.m_system_clock_counter = kTimestamp;
  tree.WriteFile(std::string(kCard) + "/device/gpu_metrics",
                 std::string(reinterpret_cast<const char*>(&metrics), sizeof(metrics)));

  ScopedOverride<std::string> root_guard(SysfsDrmRoot, SetSysfsDrmRoot, tree.root());
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + kCard);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), kCard, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  Result result{};
  result.counters[0].type = first;
  result.counters[1].type = second;
  result.status =
      amdsmi_get_utilization_count(registration.handle(), result.counters, 2, &result.timestamp);
  return result;
}

}  // namespace

// The accumulators the firmware fills are reported as values.
TEST(GpuUnit, UtilizationCountReportsTheCoarseAccumulators) {
  ScopedAmdsmiInit smi_init;
  Result r = Query(1000, 2000, AMDSMI_COARSE_GRAIN_GFX_ACTIVITY, AMDSMI_COARSE_GRAIN_MEM_ACTIVITY);
  ASSERT_EQ(r.status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(r.counters[0].value, 1000u);
  EXPECT_EQ(r.counters[1].value, 2000u);
  EXPECT_EQ(r.timestamp, kTimestamp);
}

// All ones is the firmware's "not available" marker, as for the energy accumulator.
TEST(GpuUnit, UtilizationCountWithoutGfxAccumulatorIsNotSupported) {
  ScopedAmdsmiInit smi_init;
  Result r = Query(kNotAvailable, 2000, AMDSMI_COARSE_GRAIN_GFX_ACTIVITY,
                   AMDSMI_COARSE_GRAIN_MEM_ACTIVITY);
  EXPECT_EQ(r.status, AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, UtilizationCountWithoutMemAccumulatorIsNotSupported) {
  ScopedAmdsmiInit smi_init;
  Result r = Query(1000, kNotAvailable, AMDSMI_COARSE_GRAIN_GFX_ACTIVITY,
                   AMDSMI_COARSE_GRAIN_MEM_ACTIVITY);
  EXPECT_EQ(r.status, AMDSMI_STATUS_NOT_SUPPORTED);
}

// A marker only matters for the counter that is asked for.
TEST(GpuUnit, UtilizationCountIgnoresTheMarkerOfACounterNotRequested) {
  ScopedAmdsmiInit smi_init;
  Result r = Query(kNotAvailable, 2000, AMDSMI_COARSE_GRAIN_MEM_ACTIVITY,
                   AMDSMI_COARSE_GRAIN_MEM_ACTIVITY);
  ASSERT_EQ(r.status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(r.counters[0].value, 2000u);
}

// The fine grain counters already say "no data" with a count of 0; that stays.
TEST(GpuUnit, UtilizationCountFineGrainMarkerReportsNoValues) {
  ScopedAmdsmiInit smi_init;
  Result r = Query(kNotAvailable, kNotAvailable, AMDSMI_FINE_GRAIN_GFX_ACTIVITY,
                   AMDSMI_FINE_GRAIN_MEM_ACTIVITY);
  ASSERT_EQ(r.status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(r.counters[0].fine_value_count, 0u);
  EXPECT_EQ(r.counters[1].fine_value_count, 0u);
}
