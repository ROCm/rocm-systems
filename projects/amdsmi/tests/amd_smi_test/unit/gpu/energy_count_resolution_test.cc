// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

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

TEST(GpuUnit, EnergyCountResolutionIsTwoToMinusSixteenJoules) {
  ScopedAmdsmiInit init;
  FakeSysfsTree tree;

  amd::smi::AMDGpuMetrics_v13_t metrics;
  std::memset(&metrics, 0xFF, sizeof(metrics));
  metrics.m_common_header.m_structure_size = static_cast<uint16_t>(sizeof(metrics));
  metrics.m_common_header.m_format_revision = 1;
  metrics.m_common_header.m_content_revision = 3;
  metrics.m_energy_accumulator = 65536;
  metrics.m_system_clock_counter = 123456789;
  std::string blob(sizeof(metrics), '\0');
  std::memcpy(blob.data(), &metrics, sizeof(metrics));
  tree.WriteFile("card0/device/gpu_metrics", blob);

  ScopedRocmSmiDevice rocm_device(tree.root() + "/card0");
  amd::smi::AMDSmiDrm drm;
  amd::smi::AMDSmiGPUDevice gpu_device(rocm_device.index(), "card0", amdsmi_bdf_t{}, drm);
  amd::smi::testing::ScopedProcessorRegistration registration(&gpu_device);

  uint64_t energy_accumulator = 0;
  float counter_resolution = 0.0F;
  uint64_t timestamp = 0;
  ASSERT_EQ(amdsmi_get_energy_count(registration.handle(), &energy_accumulator, &counter_resolution,
                                    &timestamp),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(energy_accumulator, metrics.m_energy_accumulator);
  EXPECT_EQ(timestamp, metrics.m_system_clock_counter);
  EXPECT_EQ(counter_resolution, std::ldexp(1.0e6F, -16));
  EXPECT_DOUBLE_EQ(static_cast<double>(energy_accumulator) * counter_resolution / 1.0e6, 1.0);
}
