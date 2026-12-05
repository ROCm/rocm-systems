// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The energy accumulator in gpu_metrics counts in units of 2^-16 J
// (15.2587890625 uJ), as PMFW defines it. amdsmi_get_energy_count() must
// report exactly that as counter_resolution: a rounded 15.3 uJ made every
// energy_accumulator * counter_resolution product 0.27 % too high.
//
// The fixture is a fake sysfs tree holding a v1.3 gpu_metrics table, so this
// runs on any host without a GPU.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_gpu_metrics.h"
#include "test_fixture_utils.h"

namespace {

// 2^-16 J in micro-Joules; exactly representable as a float.
constexpr float kEnergyUnitMicroJoules = 15.2587890625F;

// Accumulator reading from an MI350X under load; any value would do.
constexpr uint64_t kEnergyAccumulator = 4027596288ULL;
constexpr uint64_t kSystemClockCounter = 123456789ULL;

std::string V13MetricsBlob() {
  amd::smi::AMDGpuMetrics_v13_t table;
  std::memset(&table, 0xFF, sizeof(table));
  table.m_common_header.m_structure_size = static_cast<uint16_t>(sizeof(table));
  table.m_common_header.m_format_revision = 1;
  table.m_common_header.m_content_revision = 3;
  table.m_energy_accumulator = kEnergyAccumulator;
  table.m_system_clock_counter = kSystemClockCounter;
  std::string blob(sizeof(table), '\0');
  std::memcpy(blob.data(), &table, sizeof(table));
  return blob;
}

// A fake GPU whose only populated node is gpu_metrics, registered with RocmSMI
// and AMDSmiSystem for the life of the object so the public API can reach it.
class FakeMetricsGpu {
 public:
  FakeMetricsGpu()
      : device_(tree_.root() + "/card0"),
        gpu_device_(device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
    tree_.WriteFile("card0/device/gpu_metrics", V13MetricsBlob());
  }

  amdsmi_processor_handle handle() const { return registration_.handle(); }

 private:
  ScopedAmdsmiInit init_;
  FakeSysfsTree tree_;
  ScopedRocmSmiDevice device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
};

}  // namespace

TEST(GpuUnit, EnergyCountResolutionIsTwoToMinusSixteenJoules) {
  ASSERT_EQ(kEnergyUnitMicroJoules, static_cast<float>(std::ldexp(1e6, -16)));

  FakeMetricsGpu fake;
  uint64_t energy_accumulator = 0;
  float counter_resolution = 0.0F;
  uint64_t timestamp = 0;
  ASSERT_EQ(
      amdsmi_get_energy_count(fake.handle(), &energy_accumulator, &counter_resolution, &timestamp),
      AMDSMI_STATUS_SUCCESS);

  EXPECT_EQ(energy_accumulator, kEnergyAccumulator);
  EXPECT_EQ(timestamp, kSystemClockCounter);
  EXPECT_EQ(counter_resolution, kEnergyUnitMicroJoules)
      << "counter_resolution must be 2^-16 J = 15.2587890625 uJ, not a rounded value";
}
