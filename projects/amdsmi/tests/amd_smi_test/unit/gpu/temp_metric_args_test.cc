// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_utils.h"

namespace {

amdsmi_temperature_type_t AsType(uint32_t value) {
  return static_cast<amdsmi_temperature_type_t>(value);
}

amdsmi_temperature_metric_t AsMetric(uint32_t value) {
  return static_cast<amdsmi_temperature_metric_t>(value);
}

}  // namespace

// Every defined metric, including the last one (shutdown), is a valid
// argument; whether a sensor reports it is a support question, not INVAL.
TEST(GpuUnit, TempQueryAcceptsEveryDefinedMetric) {
  for (uint32_t m = AMDSMI_TEMP_FIRST; m <= AMDSMI_TEMP_LAST; ++m) {
    EXPECT_TRUE(smi_amdgpu_is_valid_temp_query(AMDSMI_TEMPERATURE_TYPE_EDGE, AsMetric(m)))
        << "defined metric " << m << " was rejected as an invalid argument";
  }
  EXPECT_TRUE(smi_amdgpu_is_valid_temp_query(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_SHUTDOWN));
}

// A metric past the enum must be rejected for every sensor type, including
// PLX, which otherwise answers with the current reading for any metric.
TEST(GpuUnit, TempQueryRejectsMetricOutsideEnum) {
  for (uint32_t m : {static_cast<uint32_t>(AMDSMI_TEMP_LAST) + 1, 16u, 1000u, UINT32_MAX}) {
    EXPECT_FALSE(smi_amdgpu_is_valid_temp_query(AMDSMI_TEMPERATURE_TYPE_EDGE, AsMetric(m)))
        << "EDGE accepted out-of-range metric " << m;
    EXPECT_FALSE(smi_amdgpu_is_valid_temp_query(AMDSMI_TEMPERATURE_TYPE_PLX, AsMetric(m)))
        << "PLX accepted out-of-range metric " << m;
  }
}

// Sensor types are valid in the declared ranges only: the per-GPU sensors up
// to PLX and the GPU board / baseboard block from 100 to the enum maximum.
TEST(GpuUnit, TempQueryChecksSensorTypeRanges) {
  for (uint32_t t : {static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_EDGE),
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_PLX),
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST),
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_FIRST),
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_BASEBOARD_FIRST),
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE__MAX)}) {
    EXPECT_TRUE(smi_amdgpu_is_valid_temp_query(AsType(t), AMDSMI_TEMP_CURRENT))
        << "declared sensor type " << t << " was rejected";
  }
  for (uint32_t t : {static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_PLX) + 1,
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST) - 1,
                     static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE__MAX) + 1, UINT32_MAX}) {
    EXPECT_FALSE(smi_amdgpu_is_valid_temp_query(AsType(t), AMDSMI_TEMP_CURRENT))
        << "undeclared sensor type " << t << " was accepted";
  }
}

// hwmon reports a limit the driver does not define as absolute zero
// (-273150 millidegrees); returning it as -273 C with SUCCESS hands the caller
// a bogus threshold, so it must come back unsupported and leave the output.
TEST(GpuUnit, TempAbsoluteZeroReadingReportsNotSupported) {
  int64_t temperature = 12345;
  EXPECT_EQ(smi_amdgpu_temp_from_millidegrees(-273150, &temperature), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(temperature, 12345) << "an unsupported reading must leave the output untouched";
  EXPECT_EQ(smi_amdgpu_temp_from_millidegrees(-300000, &temperature), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(temperature, 12345);

  // Real readings, including sub-zero ones, still convert to degrees.
  EXPECT_EQ(smi_amdgpu_temp_from_millidegrees(65000, &temperature), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, 65);
  EXPECT_EQ(smi_amdgpu_temp_from_millidegrees(-40000, &temperature), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, -40);
}
