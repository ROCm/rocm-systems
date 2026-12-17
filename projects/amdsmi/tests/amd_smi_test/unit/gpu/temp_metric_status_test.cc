// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Status codes and values of amdsmi_get_temp_metric() on a fake sysfs GPU, so
// they are checked on any host.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_gpu_metrics.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_monitor.h"
#include "test_fixture_utils.h"

namespace {

// Preset in the caller's variable; a failed call must leave it alone.
constexpr int64_t kUntouched = 777777;

constexpr uint16_t kVrSocTemp = 38;

amdsmi_temperature_type_t AsType(uint32_t value) {
  return static_cast<amdsmi_temperature_type_t>(value);
}

amdsmi_temperature_metric_t AsMetric(uint32_t value) {
  return static_cast<amdsmi_temperature_metric_t>(value);
}

// A fake GPU with the hwmon temperature files of a Navi48 board and a
// gpu_metrics table, registered with RocmSMI and AMDSmiSystem for the life of
// the object so the public API can reach it.
class FakeThermalDevice {
 public:
  FakeThermalDevice()
      : device_(tree_.root() + "/card0"),
        gpu_device_(device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
    WriteSensor(1, "edge", 31000, 110000, 115000);
    WriteSensor(2, "junction", 34000, 110000, 115000);
    WriteSensor(3, "mem", 30000, 108000, 113000);

    amd::smi::AMDGpuMetrics_v10_t metrics{};
    metrics.m_common_header = {sizeof(metrics), 1, 0};
    metrics.m_temperature_vrsoc = kVrSocTemp;
    tree_.WriteFile("card0/device/gpu_metrics",
                    std::string(reinterpret_cast<const char*>(&metrics), sizeof(metrics)));

    auto monitor = std::make_shared<amd::smi::Monitor>(tree_.root() + "/" + kHwmon, nullptr);
    monitor->setTempSensorLabelMap();
    amd::smi::RocmSMI::getInstance().devices()[device_.index()]->set_monitor(monitor);
  }

  void WriteHwmon(const std::string& name, int64_t millidegrees) {
    tree_.WriteFile(std::string(kHwmon) + "/" + name, std::to_string(millidegrees) + "\n");
  }

  amdsmi_status_t Get(amdsmi_temperature_type_t type, amdsmi_temperature_metric_t metric,
                      int64_t* temperature) const {
    return amdsmi_get_temp_metric(registration_.handle(), type, metric, temperature);
  }

 private:
  static constexpr char kHwmon[] = "card0/device/hwmon/hwmon0";

  // amdgpu reports the critical hysteresis, which it does not define, as
  // absolute zero.
  void WriteSensor(int index, const std::string& label, int64_t input, int64_t crit,
                   int64_t emergency) {
    const std::string prefix = "temp" + std::to_string(index) + "_";
    tree_.WriteFile(std::string(kHwmon) + "/" + prefix + "label", label + "\n");
    WriteHwmon(prefix + "input", input);
    WriteHwmon(prefix + "crit", crit);
    WriteHwmon(prefix + "crit_hyst", -273150);
    WriteHwmon(prefix + "emergency", emergency);
  }

  ScopedAmdsmiInit init_;
  FakeSysfsTree tree_;
  ScopedRocmSmiDevice device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
};

// Expects `status` and an untouched output for one query.
void ExpectFailure(const FakeThermalDevice& fake, uint32_t type, uint32_t metric,
                   amdsmi_status_t status) {
  int64_t temperature = kUntouched;
  EXPECT_EQ(fake.Get(AsType(type), AsMetric(metric), &temperature), status)
      << "sensor type " << type << ", metric " << metric;
  EXPECT_EQ(temperature, kUntouched) << "sensor type " << type << ", metric " << metric;
}

}  // namespace

TEST(GpuUnit, TempMetricReadsSensorsInDegrees) {
  FakeThermalDevice fake;
  const struct {
    amdsmi_temperature_type_t type;
    amdsmi_temperature_metric_t metric;
    int64_t degrees;
  } readings[] = {
      {AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT, 31},
      {AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CRITICAL, 110},
      {AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_EMERGENCY, 115},
      {AMDSMI_TEMPERATURE_TYPE_HOTSPOT, AMDSMI_TEMP_CURRENT, 34},
      {AMDSMI_TEMPERATURE_TYPE_VRAM, AMDSMI_TEMP_CRITICAL, 108},
      {AMDSMI_TEMPERATURE_TYPE_PLX, AMDSMI_TEMP_CURRENT, kVrSocTemp},
  };
  for (const auto& reading : readings) {
    int64_t temperature = kUntouched;
    EXPECT_EQ(fake.Get(reading.type, reading.metric, &temperature), AMDSMI_STATUS_SUCCESS)
        << "sensor type " << reading.type << ", metric " << reading.metric;
    EXPECT_EQ(temperature, reading.degrees)
        << "sensor type " << reading.type << ", metric " << reading.metric;
  }
}

// A real reading below zero is still a reading.
TEST(GpuUnit, TempMetricKeepsSubZeroReading) {
  FakeThermalDevice fake;
  fake.WriteHwmon("temp1_input", -40000);
  int64_t temperature = kUntouched;
  EXPECT_EQ(fake.Get(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT, &temperature),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, -40);

  // So is a value just above absolute zero.
  fake.WriteHwmon("temp1_crit_hyst", -272000);
  temperature = kUntouched;
  EXPECT_EQ(fake.Get(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CRITICAL_HYST, &temperature),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, -272);
}

// A limit the driver leaves undefined must not come back as -273 C.
TEST(GpuUnit, TempMetricUndefinedLimitIsNotSupported) {
  FakeThermalDevice fake;
  for (uint32_t type : {static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_EDGE),
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_HOTSPOT),
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_VRAM)}) {
    ExpectFailure(fake, type, AMDSMI_TEMP_CRITICAL_HYST, AMDSMI_STATUS_NOT_SUPPORTED);
  }
  // Anything below absolute zero is not a temperature either.
  fake.WriteHwmon("temp1_crit_hyst", -273151);
  ExpectFailure(fake, AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CRITICAL_HYST,
                AMDSMI_STATUS_NOT_SUPPORTED);
}

// Zero cannot be told apart from a real limit, so it is passed through.
TEST(GpuUnit, TempMetricKeepsZeroHysteresis) {
  FakeThermalDevice fake;
  fake.WriteHwmon("temp1_crit_hyst", 0);
  int64_t temperature = kUntouched;
  EXPECT_EQ(fake.Get(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CRITICAL_HYST, &temperature),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, 0);
}

// The shutdown metric is defined, but no sensor reports it: amdgpu gives the
// shutdown limit as the emergency metric.
TEST(GpuUnit, TempMetricShutdownIsNotSupported) {
  FakeThermalDevice fake;
  for (uint32_t type : {static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_EDGE),
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST),
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VR_FIRST),
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_BASEBOARD_FIRST)}) {
    ExpectFailure(fake, type, AMDSMI_TEMP_SHUTDOWN, AMDSMI_STATUS_NOT_SUPPORTED);
  }
}

// gpu_metrics carries only the current PLX reading.
TEST(GpuUnit, TempMetricPlxLimitIsNotSupported) {
  FakeThermalDevice fake;
  for (uint32_t metric :
       {static_cast<uint32_t>(AMDSMI_TEMP_MAX), static_cast<uint32_t>(AMDSMI_TEMP_CRITICAL),
        static_cast<uint32_t>(AMDSMI_TEMP_SHUTDOWN)}) {
    ExpectFailure(fake, AMDSMI_TEMPERATURE_TYPE_PLX, metric, AMDSMI_STATUS_NOT_SUPPORTED);
  }
}

// A bad handle is reported as such, not as an unsupported query.
TEST(GpuUnit, TempMetricNullHandleIsInvalid) {
  FakeThermalDevice fake;
  const struct {
    amdsmi_temperature_type_t type;
    amdsmi_temperature_metric_t metric;
  } queries[] = {
      {AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT},
      {AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_SHUTDOWN},
      {AMDSMI_TEMPERATURE_TYPE_PLX, AMDSMI_TEMP_CRITICAL},
  };
  for (const auto& query : queries) {
    int64_t temperature = kUntouched;
    EXPECT_EQ(amdsmi_get_temp_metric(nullptr, query.type, query.metric, &temperature),
              AMDSMI_STATUS_INVAL)
        << "sensor type " << query.type << ", metric " << query.metric;
    EXPECT_EQ(temperature, kUntouched);
  }
}

// A null output is rejected before the support rules are applied.
TEST(GpuUnit, TempMetricNullOutputIsInvalid) {
  FakeThermalDevice fake;
  EXPECT_EQ(fake.Get(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT, nullptr),
            AMDSMI_STATUS_INVAL);
  EXPECT_EQ(fake.Get(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_SHUTDOWN, nullptr),
            AMDSMI_STATUS_INVAL);
  EXPECT_EQ(fake.Get(AMDSMI_TEMPERATURE_TYPE_PLX, AMDSMI_TEMP_CRITICAL, nullptr),
            AMDSMI_STATUS_INVAL);
}

// Every declared metric gets an answer, never an internal error.
TEST(GpuUnit, TempMetricEveryDeclaredMetricIsAnswered) {
  FakeThermalDevice fake;
  for (uint32_t type : {static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_EDGE),
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST)}) {
    for (uint32_t metric = AMDSMI_TEMP_FIRST; metric <= AMDSMI_TEMP_LAST; ++metric) {
      int64_t temperature = kUntouched;
      const amdsmi_status_t status = fake.Get(AsType(type), AsMetric(metric), &temperature);
      EXPECT_TRUE(status == AMDSMI_STATUS_SUCCESS || status == AMDSMI_STATUS_NOT_SUPPORTED)
          << "sensor type " << type << ", metric " << metric << ", status " << status;
    }
  }
}

TEST(GpuUnit, TempMetricUndefinedMetricIsInvalid) {
  FakeThermalDevice fake;
  for (uint32_t metric : {static_cast<uint32_t>(AMDSMI_TEMP_LAST) + 1, 16u, 1000u, UINT32_MAX}) {
    ExpectFailure(fake, AMDSMI_TEMPERATURE_TYPE_EDGE, metric, AMDSMI_STATUS_INVAL);
    ExpectFailure(fake, AMDSMI_TEMPERATURE_TYPE_PLX, metric, AMDSMI_STATUS_INVAL);
  }
}

TEST(GpuUnit, TempMetricUndefinedSensorTypeIsInvalid) {
  FakeThermalDevice fake;
  for (uint32_t type : {static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_PLX) + 1,
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FIRST) - 1,
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE__MAX) + 1, UINT32_MAX}) {
    ExpectFailure(fake, type, AMDSMI_TEMP_CURRENT, AMDSMI_STATUS_INVAL);
  }
}

// The declared range runs past the last named baseboard sensor; those values
// are unsupported, not an internal error.
TEST(GpuUnit, TempMetricDeclaredTypeWithoutSensorIsNotSupported) {
  FakeThermalDevice fake;
  for (uint32_t type : {static_cast<uint32_t>(RSMI_TEMP_TYPE_LAST) + 1,
                        static_cast<uint32_t>(AMDSMI_TEMPERATURE_TYPE__MAX)}) {
    ExpectFailure(fake, type, AMDSMI_TEMP_CURRENT, AMDSMI_STATUS_NOT_SUPPORTED);
  }
}
