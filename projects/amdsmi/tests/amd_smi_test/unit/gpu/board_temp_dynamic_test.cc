// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rocm_smi/rocm_smi_board_temp.h"
#include "rocm_smi/rocm_smi_dyn_gpu_metrics.h"
#include "test_fixture_utils.h"

namespace {

using AttrId = amd::smi::details::AMDGpuMetricAttributeId_t;
using AttrType = amd::smi::details::AMDGpuMetricAttributeType_t;
#ifdef ENABLE_REVISIONED_BOARD_TEMPS
using RevId = amd::smi::RevisionedBoardTempAttrId_t;
#endif

template <typename T>
constexpr AttrType AttrTypeOf() {
  static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
  constexpr bool is_signed = std::is_signed_v<T>;
  if constexpr (sizeof(T) == 1) {
    return is_signed ? AttrType::TYPE_INT8 : AttrType::TYPE_UINT8;
  } else if constexpr (sizeof(T) == 2) {
    return is_signed ? AttrType::TYPE_INT16 : AttrType::TYPE_UINT16;
  } else if constexpr (sizeof(T) == 4) {
    return is_signed ? AttrType::TYPE_INT32 : AttrType::TYPE_UINT32;
  } else {
    static_assert(sizeof(T) == 8);
    return is_signed ? AttrType::TYPE_INT64 : AttrType::TYPE_UINT64;
  }
}

// Writes a dynamic board temperature table with one T value per attribute, as the driver emits
// it, into tree and returns its path. Attributes are given as raw wire IDs.
template <typename T>
std::string WriteRawBoardTempTable(FakeSysfsTree& tree,
                                   const std::vector<std::pair<uint32_t, T>>& attrs) {
  std::string blob;
  auto put = [&blob](const auto& v) { blob.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
  put(amd::smi::details::AMDGpuDynamicMetricsHeader_v1_t{0, 1, 1});
  put(static_cast<uint32_t>(attrs.size()));
  for (const auto& [id, value] : attrs) {
    put(amd::smi::details::amdgpu_metrics_encode_attr(0, static_cast<uint64_t>(AttrTypeOf<T>()),
                                                      static_cast<uint64_t>(id), 1));
    put(value);
  }
  const auto size = static_cast<uint16_t>(blob.size());
  std::memcpy(blob.data(), &size, sizeof(size));
  tree.WriteFile("board_temp_metrics", blob);
  return tree.root() + "/board_temp_metrics";
}

// Same, for tables that use the legacy AMDGpuMetricAttributeId_t layout (no REVISION attribute).
template <typename T>
std::string WriteBoardTempTable(FakeSysfsTree& tree,
                                const std::vector<std::pair<AttrId, T>>& attrs) {
  std::vector<std::pair<uint32_t, T>> raw;
  for (const auto& [id, value] : attrs) {
    raw.emplace_back(static_cast<uint32_t>(id), value);
  }
  return WriteRawBoardTempTable<T>(tree, raw);
}

#ifdef ENABLE_REVISIONED_BOARD_TEMPS
constexpr uint32_t Id(RevId id) { return static_cast<uint32_t>(id); }
#endif

// The driver marks a sensor the board does not have with 0xFF bytes: -1 for a signed type, the
// max value for an unsigned one. kReal must still read as a temperature. Unsigned types use 0:
// UINT32 values above 0xFFFFFF are decoded as encoded temperatures instead.
template <typename T>
struct Readings {
  static constexpr T kMissing = std::is_signed_v<T> ? T(-1) : std::numeric_limits<T>::max();
  static constexpr T kReal = std::is_signed_v<T> ? T(-2) : T(0);
  static constexpr int64_t kRealMillidegrees = static_cast<int64_t>(kReal) * 1000;
};

template <typename T>
::testing::Message WidthName() {
  return ::testing::Message() << (std::is_signed_v<T> ? "int" : "uint") << sizeof(T) * 8
                              << "_t values";
}

template <typename T>
void ExpectBaseboardTemps() {
  SCOPED_TRACE(WidthName<T>());
  FakeSysfsTree tree;
  const auto path =
      WriteBoardTempTable<T>(tree, {{AttrId::SYSTEM_TEMP_UBB_FPGA, T{55}},
                                    {AttrId::SYSTEM_TEMP_UBB_FRONT, Readings<T>::kReal},
                                    {AttrId::SYSTEM_TEMP_UBB_OAM1, Readings<T>::kMissing}});

  int64_t value = 0;
  EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(path.c_str(),
                                                       RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, 55000);
  EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(path.c_str(),
                                                       RSMI_TEMP_TYPE_BASEBOARD_UBB_FRONT, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, Readings<T>::kRealMillidegrees);
  EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(path.c_str(),
                                                       RSMI_TEMP_TYPE_BASEBOARD_UBB_OAM1, &value),
            RSMI_STATUS_NOT_SUPPORTED);
}

template <typename T>
void ExpectGpuboardTemps() {
  SCOPED_TRACE(WidthName<T>());
  FakeSysfsTree tree;
  const auto path = WriteBoardTempTable<T>(tree, {{AttrId::NODE_TEMP_RETIMER, T{28}},
                                                  {AttrId::NODE_TEMP_IBC_2, Readings<T>::kReal},
                                                  {AttrId::NODE_TEMP_IBC, Readings<T>::kMissing}});

  int64_t value = 0;
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, 28000);
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC_2, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, Readings<T>::kRealMillidegrees);
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC, &value),
            RSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, DynamicBaseboardTempUnavailableSensorIsNotSupported) {
  ExpectBaseboardTemps<int8_t>();
  ExpectBaseboardTemps<int16_t>();
  ExpectBaseboardTemps<int32_t>();
  ExpectBaseboardTemps<int64_t>();
  ExpectBaseboardTemps<uint8_t>();
  ExpectBaseboardTemps<uint16_t>();
  ExpectBaseboardTemps<uint32_t>();
  ExpectBaseboardTemps<uint64_t>();
}

TEST(GpuUnit, DynamicGpuboardTempUnavailableSensorIsNotSupported) {
  ExpectGpuboardTemps<int8_t>();
  ExpectGpuboardTemps<int16_t>();
  ExpectGpuboardTemps<int32_t>();
  ExpectGpuboardTemps<int64_t>();
  ExpectGpuboardTemps<uint8_t>();
  ExpectGpuboardTemps<uint16_t>();
  ExpectGpuboardTemps<uint32_t>();
  ExpectGpuboardTemps<uint64_t>();
}

}  // namespace

#ifdef ENABLE_REVISIONED_BOARD_TEMPS
// The same numeric attribute ID names a different sensor in the legacy and revisioned layouts, so
// the REVISION attribute must pick the table. ID 54 is NODE_TEMP_RETIMER in the legacy layout and
// NODE_TEMP_EAM_IBC1 in the revisioned one.
TEST(GpuUnit, DynamicGpuboardTempLayoutIsChosenByRevisionPresence) {
  ASSERT_EQ(static_cast<uint32_t>(AttrId::NODE_TEMP_RETIMER), Id(RevId::NODE_TEMP_EAM_IBC1));

  int64_t value = 0;
  {
    FakeSysfsTree tree;
    const auto path = WriteRawBoardTempTable<int16_t>(
        tree, {{static_cast<uint32_t>(AttrId::NODE_TEMP_RETIMER), 41}});
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 41000);
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                        RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
              RSMI_STATUS_NOT_SUPPORTED);
  }
  {
    FakeSysfsTree tree;
    const auto path = WriteRawBoardTempTable<int16_t>(
        tree, {{Id(RevId::NODE_TEMP_EAM_IBC1), 42}, {Id(RevId::REVISION), 1}});
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                        RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 42000);
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
              RSMI_STATUS_NOT_SUPPORTED);
  }
}

TEST(GpuUnit, DynamicGpuboardTempRevisionedLayoutMapsNodeAndVrSensors) {
  FakeSysfsTree tree;
  const auto path =
      WriteRawBoardTempTable<int16_t>(tree, {{Id(RevId::NODE_TEMP_EAM_FPGA_TEMP), 50},
                                             {Id(RevId::NODE_TEMP_EAM_PCB_TEMP_SENSOR_9), 51},
                                             {Id(RevId::VR_TEMP_VDDCR_X0), 52},
                                             {Id(RevId::VR_TEMP_VDDIO_HBM_B), 53},
                                             {Id(RevId::VR_TEMP_VDDAN_075), 54},
                                             {Id(RevId::REVISION), 1}});

  const std::vector<std::pair<rsmi_temperature_type_t, int64_t>> expected = {
      {RSMI_TEMP_TYPE_GPUBOARD_NODE_FPGA, 50000},
      {RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_9, 51000},
      {RSMI_TEMP_TYPE_GPUBOARD_VDDCR_X0, 52000},
      {RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_B, 53000},
      {RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075, 54000}};
  for (const auto& [type, millidegrees] : expected) {
    int64_t value = 0;
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(), type, &value),
              RSMI_STATUS_SUCCESS)
        << "type " << type;
    EXPECT_EQ(value, millidegrees) << "type " << type;
  }
  // Sensors the table does not carry stay unsupported, including ones from the legacy layout.
  int64_t value = 0;
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                      RSMI_TEMP_TYPE_GPUBOARD_VDDCR_VDD0, &value),
            RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC, &value),
            RSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, DynamicBaseboardTempLayoutIsChosenByRevisionPresence) {
  int64_t value = 0;
  {
    // Legacy: the first system ID is SYSTEM_TEMP_UBB_FPGA; AMC sensors do not exist.
    FakeSysfsTree tree;
    const auto path = WriteRawBoardTempTable<int16_t>(
        tree, {{static_cast<uint32_t>(AttrId::SYSTEM_TEMP_UBB_FPGA), 61}});
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(path.c_str(),
                                                         RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 61000);
  }
  {
    FakeSysfsTree tree;
    const auto path =
        WriteRawBoardTempTable<int16_t>(tree, {{Id(RevId::SYSTEM_TEMP_AMC_THERMAL_SENSOR_1), 62},
                                               {Id(RevId::SYSTEM_TEMP_AMC_THERMAL_FPGA_DX), 63},
                                               {Id(RevId::REVISION), 1}});
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 62000);
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 63000);
    // Legacy-only sensors are not reported by a revisioned table.
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(path.c_str(),
                                                         RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA, &value),
              RSMI_STATUS_NOT_SUPPORTED);
  }
}

// REVISION marks the layout even when its own value reads as unavailable.
TEST(GpuUnit, DynamicGpuboardTempRevisionWithUnavailableValueStillSelectsLayout) {
  FakeSysfsTree tree;
  const auto path = WriteRawBoardTempTable<int16_t>(
      tree, {{Id(RevId::NODE_TEMP_EAM_IBC3), 44}, {Id(RevId::REVISION), int16_t{-1}}});
  int64_t value = 0;
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                      RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_3, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, 44000);
}
#else
// Without revisioned support a table carrying REVISION must not be read through the legacy IDs:
// ID 54 is NODE_TEMP_RETIMER there but a different sensor in the revisioned layout.
TEST(GpuUnit, DynamicBoardTempRevisionedTableIsNotSupportedWithoutRevisionedSupport) {
  constexpr uint32_t kRevisionId = 106;
  FakeSysfsTree tree;
  const auto path = WriteRawBoardTempTable<int16_t>(
      tree, {{static_cast<uint32_t>(AttrId::NODE_TEMP_RETIMER), 41}, {kRevisionId, 1}});

  int64_t value = 0;
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
            RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                      RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
            RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, &value),
            RSMI_STATUS_NOT_SUPPORTED);
}
#endif  // ENABLE_REVISIONED_BOARD_TEMPS
