// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_board_temp.h"
#include "rocm_smi/rocm_smi_dyn_gpu_metrics.h"
#include "test_fixture_utils.h"

namespace {

using AttrId = amd::smi::details::AMDGpuMetricAttributeId_t;
using AttrType = amd::smi::details::AMDGpuMetricAttributeType_t;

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

// One attribute in the wire format: its ID, value type, value, how many times the value is
// repeated, and its unit.
struct WireAttr {
  uint32_t id;
  AttrType type;
  int64_t value;
  uint32_t instances = 1;
  uint32_t unit = 0;
};

template <typename T>
constexpr WireAttr Attr(uint32_t id, T value) {
  return {id, AttrTypeOf<T>(), static_cast<int64_t>(value)};
}

// A dynamic board temperature table in the wire format.
std::string BuildWireBoardTempBlob(const std::vector<WireAttr>& attrs) {
  std::string blob;
  auto put = [&blob](const auto& v) { blob.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
  put(amd::smi::details::AMDGpuDynamicMetricsHeader_v1_t{0, 1, 1});
  put(static_cast<uint32_t>(attrs.size()));
  for (const auto& attr : attrs) {
    put(amd::smi::details::amdgpu_metrics_encode_attr(attr.unit, static_cast<uint64_t>(attr.type),
                                                      static_cast<uint64_t>(attr.id),
                                                      attr.instances));
    for (uint32_t i = 0; i < attr.instances; ++i) {
      blob.append(reinterpret_cast<const char*>(&attr.value),
                  amd::smi::details::get_metric_bytes(attr.type));
    }
  }
  const auto size = static_cast<uint16_t>(blob.size());
  std::memcpy(blob.data(), &size, sizeof(size));
  return blob;
}

// Writes the table into tree and returns its path.
std::string WriteWireBoardTempTable(FakeSysfsTree& tree, const std::vector<WireAttr>& attrs,
                                    const std::string& relative_path = "board_temp_metrics") {
  tree.WriteFile(relative_path, BuildWireBoardTempBlob(attrs));
  return tree.root() + "/" + relative_path;
}

// Same, with one T value per attribute. Attributes are given as raw wire IDs.
template <typename T>
std::string WriteRawBoardTempTable(FakeSysfsTree& tree,
                                   const std::vector<std::pair<uint32_t, T>>& attrs) {
  std::vector<WireAttr> wire;
  for (const auto& [id, value] : attrs) {
    wire.push_back(Attr<T>(id, value));
  }
  return WriteWireBoardTempTable(tree, wire);
}

// Same, for tables that use the AMDGpuMetricAttributeId_t layout.
template <typename T>
std::string WriteBoardTempTable(FakeSysfsTree& tree,
                                const std::vector<std::pair<AttrId, T>>& attrs) {
  std::vector<std::pair<uint32_t, T>> raw;
  for (const auto& [id, value] : attrs) {
    raw.emplace_back(static_cast<uint32_t>(id), value);
  }
  return WriteRawBoardTempTable<T>(tree, raw);
}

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

// Wire IDs below are literals, deliberately not the library's enums, so reordering an enum cannot
// change both the table written here and the decoder under test.
struct WireSensor {
  uint32_t id;
  const char* name;
  rsmi_temperature_type_t type;
  // The library reports this sensor unless RSMI_DISABLE_REVISIONED_BOARD_TEMPS is "1".
  bool needs_revisioned_support = false;
};

// Sets or clears RSMI_DISABLE_REVISIONED_BOARD_TEMPS for the duration of a test and restores
// whatever was there, so one case cannot change what a later one sees. The library reads the
// variable at runtime, so tests that need a specific state must set it explicitly rather than
// rely on the ambient environment.
class ScopedRevisionedBoardTempsToggle {
 public:
  explicit ScopedRevisionedBoardTempsToggle(bool disable) {
    const char* previous = std::getenv(kVar);
    had_previous_ = previous != nullptr;
    if (had_previous_) previous_ = previous;
    if (disable) {
      setenv(kVar, "1", 1);
    } else {
      unsetenv(kVar);
    }
  }
  ~ScopedRevisionedBoardTempsToggle() {
    if (had_previous_) {
      setenv(kVar, previous_.c_str(), 1);
    } else {
      unsetenv(kVar);
    }
  }
  ScopedRevisionedBoardTempsToggle(const ScopedRevisionedBoardTempsToggle&) = delete;
  ScopedRevisionedBoardTempsToggle& operator=(const ScopedRevisionedBoardTempsToggle&) = delete;

 private:
  static constexpr const char* kVar = amd::smi::kRsmiDisableRevisionedBoardTempsEnvVar;
  bool had_previous_ = false;
  std::string previous_;
};

bool RevisionedSupportEnabled() {
  const char* value = std::getenv(amd::smi::kRsmiDisableRevisionedBoardTempsEnvVar);
  return value == nullptr || std::strcmp(value, "1") != 0;
}

constexpr uint32_t kAccumulationCounterWireId = 9;
constexpr uint32_t kLabelVersionWireId = 52;
constexpr uint32_t kNodeIdWireId = 53;
constexpr uint32_t kRevisionWireId = 106;
constexpr uint16_t kRevision1 = 1;
// AMDGPU_METRICS_UNIT_TEMP_1 in kgd_pp_interface.h: degrees Celsius.
constexpr uint32_t kTempUnit = 2;

// Writes a synthetic table for sensors: the leading counters, each sensor reading back its own
// wire ID in degrees so that any two swapped IDs are visible, and REVISION when given.
template <std::size_t N>
std::string WriteSensorTable(FakeSysfsTree& tree, const WireSensor (&sensors)[N],
                             const uint16_t* revision,
                             const std::string& relative_path = "board_temp_metrics") {
  std::vector<WireAttr> attrs = {Attr<uint64_t>(kAccumulationCounterWireId, 12345),
                                 Attr<uint16_t>(kLabelVersionWireId, 1),
                                 Attr<uint16_t>(kNodeIdWireId, 0)};
  for (const auto& s : sensors) {
    auto attr = Attr<int16_t>(s.id, static_cast<int16_t>(s.id));
    attr.unit = kTempUnit;
    attrs.push_back(attr);
  }
  if (revision != nullptr) {
    attrs.push_back(Attr<uint16_t>(kRevisionWireId, *revision));
  }
  return WriteWireBoardTempTable(tree, attrs, relative_path);
}

using TempGetter = rsmi_status_t (*)(const char*, rsmi_temperature_type_t, int64_t*);

template <std::size_t N>
void ExpectSensorsReadTheirWireId(TempGetter get, const std::string& path,
                                  const WireSensor (&sensors)[N]) {
  for (const auto& s : sensors) {
    int64_t value = 0;
    if (s.needs_revisioned_support && !RevisionedSupportEnabled()) {
      EXPECT_EQ(get(path.c_str(), s.type, &value), RSMI_STATUS_NOT_SUPPORTED) << s.name;
      continue;
    }
    EXPECT_EQ(get(path.c_str(), s.type, &value), RSMI_STATUS_SUCCESS) << s.name;
    EXPECT_EQ(value, static_cast<int64_t>(s.id) * 1000) << s.name;
  }
}

template <std::size_t N>
std::vector<rsmi_temperature_type_t> TypesOf(const WireSensor (&sensors)[N]) {
  std::vector<rsmi_temperature_type_t> types;
  for (const auto& s : sensors) {
    types.push_back(s.type);
  }
  return types;
}

// The sensor types in a that b does not report.
template <std::size_t N, std::size_t M>
std::vector<rsmi_temperature_type_t> TypesOnlyIn(const WireSensor (&a)[N],
                                                 const WireSensor (&b)[M]) {
  const auto in_b = TypesOf(b);
  std::vector<rsmi_temperature_type_t> types;
  for (const auto type : TypesOf(a)) {
    if (std::find(in_b.begin(), in_b.end(), type) == in_b.end()) {
      types.push_back(type);
    }
  }
  return types;
}

void ExpectNotSupported(TempGetter get, const std::string& path,
                        const std::vector<rsmi_temperature_type_t>& types) {
  for (const auto type : types) {
    int64_t value = 0;
    EXPECT_EQ(get(path.c_str(), type, &value), RSMI_STATUS_NOT_SUPPORTED) << "type " << type;
  }
}

// The gpuboard_temp and baseboard_temp tables of SMU 15.0.8 in amd-staging-drm-next, IDs from
// enum amdgpu_metrics_attr_id in kgd_pp_interface.h. That driver reports REVISION 1 with these
// IDs ("drm/amd/pm: Add a metrics revision for SMU 15.0.8"); older drivers report the same IDs
// without REVISION.
constexpr WireSensor kLegacyGpuboardWire[] = {
    {54, "NODE_TEMP_RETIMER", RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X},
    {55, "NODE_TEMP_IBC", RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC},
    {56, "NODE_TEMP_IBC_2", RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC_2},
    {57, "NODE_TEMP_VDD18_VR", RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_VDD18_VR},
    {58, "NODE_TEMP_04_HBM_B_VR", RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_B_VR},
    {59, "NODE_TEMP_04_HBM_D_VR", RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_04_HBM_D_VR},
    {60, "VR_TEMP_VDDCR_SOCIO_A", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_SOCIO_A},
    {61, "VR_TEMP_VDDCR_SOCIO_C", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_SOCIO_C},
    {62, "VR_TEMP_VDDCR_X0", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_VDD0},
    {63, "VR_TEMP_VDDCR_X1", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_VDD1},
    {64, "VR_TEMP_VDDIO_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_B, true},
    {65, "VR_TEMP_VDDIO_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_D, true},
    {66, "VR_TEMP_VDDIO_04_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_04_HBM_B},
    {67, "VR_TEMP_VDDIO_04_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_04_HBM_D},
    {68, "VR_TEMP_VDDCR_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_11_HBM_B},
    {69, "VR_TEMP_VDDCR_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_11_HBM_D},
    {70, "VR_TEMP_VDDCR_075_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_075_HBM_B},
    {71, "VR_TEMP_VDDCR_075_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_075_HBM_D},
    {72, "VR_TEMP_VDDIO_11_GTA_A", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_11_GTA_A},
    {73, "VR_TEMP_VDDIO_11_GTA_C", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_11_GTA_C},
    {74, "VR_TEMP_VDDAN_075_GTA_A", RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075_GTA_A},
    {75, "VR_TEMP_VDDAN_075_GTA_C", RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075_GTA_C},
    {76, "VR_TEMP_VDDCR_075_UCIE", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_075_UCIE},
    {77, "VR_TEMP_VDDIO_065_UCIEAA", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_065_UCIEAA},
    {78, "VR_TEMP_VDDIO_065_UCIEAM_A", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_065_UCIEAM_A},
    {79, "VR_TEMP_VDDIO_065_UCIEAM_C", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_065_UCIEAM_C},
    {80, "VR_TEMP_VDDAN_075", RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075},
};

constexpr WireSensor kLegacyBaseboardWire[] = {
    {81, "SYSTEM_TEMP_UBB_FPGA", RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA},
    {82, "SYSTEM_TEMP_UBB_FRONT", RSMI_TEMP_TYPE_BASEBOARD_UBB_FRONT},
    {83, "SYSTEM_TEMP_UBB_BACK", RSMI_TEMP_TYPE_BASEBOARD_UBB_BACK},
    {84, "SYSTEM_TEMP_UBB_OAM7", RSMI_TEMP_TYPE_BASEBOARD_UBB_OAM7},
    {85, "SYSTEM_TEMP_UBB_IBC", RSMI_TEMP_TYPE_BASEBOARD_UBB_IBC},
    {86, "SYSTEM_TEMP_UBB_UFPGA", RSMI_TEMP_TYPE_BASEBOARD_UBB_UFPGA},
    {87, "SYSTEM_TEMP_UBB_OAM1", RSMI_TEMP_TYPE_BASEBOARD_UBB_OAM1},
    {88, "SYSTEM_TEMP_OAM_0_1_HSC", RSMI_TEMP_TYPE_BASEBOARD_OAM_0_1_HSC},
    {89, "SYSTEM_TEMP_OAM_2_3_HSC", RSMI_TEMP_TYPE_BASEBOARD_OAM_2_3_HSC},
    {90, "SYSTEM_TEMP_OAM_4_5_HSC", RSMI_TEMP_TYPE_BASEBOARD_OAM_4_5_HSC},
    {91, "SYSTEM_TEMP_OAM_6_7_HSC", RSMI_TEMP_TYPE_BASEBOARD_OAM_6_7_HSC},
    {92, "SYSTEM_TEMP_UBB_FPGA_0V72_VR", RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA_0V72_VR},
    {93, "SYSTEM_TEMP_UBB_FPGA_3V3_VR", RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA_3V3_VR},
    {94, "SYSTEM_TEMP_RETIMER_0_1_2_3_1V2_VR", RSMI_TEMP_TYPE_BASEBOARD_RETIMER_0_1_2_3_1V2_VR},
    {95, "SYSTEM_TEMP_RETIMER_4_5_6_7_1V2_VR", RSMI_TEMP_TYPE_BASEBOARD_RETIMER_4_5_6_7_1V2_VR},
    {96, "SYSTEM_TEMP_RETIMER_0_1_0V9_VR", RSMI_TEMP_TYPE_BASEBOARD_RETIMER_0_1_0V9_VR},
    {97, "SYSTEM_TEMP_RETIMER_4_5_0V9_VR", RSMI_TEMP_TYPE_BASEBOARD_RETIMER_4_5_0V9_VR},
    {98, "SYSTEM_TEMP_RETIMER_2_3_0V9_VR", RSMI_TEMP_TYPE_BASEBOARD_RETIMER_2_3_0V9_VR},
    {99, "SYSTEM_TEMP_RETIMER_6_7_0V9_VR", RSMI_TEMP_TYPE_BASEBOARD_RETIMER_6_7_0V9_VR},
    {100, "SYSTEM_TEMP_OAM_0_1_2_3_3V3_VR", RSMI_TEMP_TYPE_BASEBOARD_OAM_0_1_2_3_3V3_VR},
    {101, "SYSTEM_TEMP_OAM_4_5_6_7_3V3_VR", RSMI_TEMP_TYPE_BASEBOARD_OAM_4_5_6_7_3V3_VR},
    {102, "SYSTEM_TEMP_IBC_HSC", RSMI_TEMP_TYPE_BASEBOARD_IBC_HSC},
    {103, "SYSTEM_TEMP_IBC", RSMI_TEMP_TYPE_BASEBOARD_IBC},
};

// Tables for the library's renumbered maps. They reuse IDs 54 to 101 for different sensors, so ID
// 54 is NODE_TEMP_RETIMER above and NODE_TEMP_EAM_IBC1 here. What differs is where the tables end:
// this GPU board table runs to ID 96 and this baseboard table starts at 97, while the ones above
// split at 80/81.
constexpr WireSensor kRenumberedGpuboardWire[] = {
    {54, "NODE_TEMP_EAM_IBC1", RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1},
    {55, "NODE_TEMP_EAM_IBC2", RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_2},
    {56, "NODE_TEMP_EAM_IBC3", RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_3},
    {57, "NODE_TEMP_EAM_VDD_18_POL", RSMI_TEMP_TYPE_GPUBOARD_NODE_VDD_18_POL},
    {58, "NODE_TEMP_EAM_VDD_18_HBM_B_POL", RSMI_TEMP_TYPE_GPUBOARD_NODE_VDD_18_HBM_B_POL},
    {59, "NODE_TEMP_EAM_VDD_18_HBM_D_POL", RSMI_TEMP_TYPE_GPUBOARD_NODE_VDD_18_HBM_D_POL},
    {60, "NODE_TEMP_EAM_54V_FUSE", RSMI_TEMP_TYPE_GPUBOARD_NODE_54V_FUSE},
    {61, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_0", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_0},
    {62, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_1", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_1},
    {63, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_2", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_2},
    {64, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_3", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_3},
    {65, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_4", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_4},
    {66, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_5", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_5},
    {67, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_6", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_6},
    {68, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_7", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_7},
    {69, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_8", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_8},
    {70, "NODE_TEMP_EAM_PCB_TEMP_SENSOR_9", RSMI_TEMP_TYPE_GPUBOARD_NODE_PCB_TEMP_SENSOR_9},
    {71, "NODE_TEMP_EAM_GPU_THERMAL_SENSOR_0", RSMI_TEMP_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_0},
    {72, "NODE_TEMP_EAM_GPU_THERMAL_SENSOR_1", RSMI_TEMP_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_1},
    {73, "NODE_TEMP_EAM_GPU_THERMAL_SENSOR_2", RSMI_TEMP_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_2},
    {74, "NODE_TEMP_EAM_GPU_THERMAL_SENSOR_3", RSMI_TEMP_TYPE_GPUBOARD_NODE_GPU_THERMAL_SENSOR_3},
    {75, "NODE_TEMP_EAM_FPGA_TEMP", RSMI_TEMP_TYPE_GPUBOARD_NODE_FPGA},
    {76, "VR_TEMP_VDDCR_SOCIO_A", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_SOCIO_A},
    {77, "VR_TEMP_VDDCR_SOCIO_C", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_SOCIO_C},
    {78, "VR_TEMP_VDDCR_X0", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_X0},
    {79, "VR_TEMP_VDDCR_X1", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_X1},
    {80, "VR_TEMP_VDDIO_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_B},
    {81, "VR_TEMP_VDDIO_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_D},
    {82, "VR_TEMP_VDDIO_04_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_04_HBM_B},
    {83, "VR_TEMP_VDDIO_04_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_04_HBM_D},
    {84, "VR_TEMP_VDDCR_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_HBM_B},
    {85, "VR_TEMP_VDDCR_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_HBM_D},
    {86, "VR_TEMP_VDDCR_075_HBM_B", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_075_HBM_B},
    {87, "VR_TEMP_VDDCR_075_HBM_D", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_075_HBM_D},
    {88, "VR_TEMP_VDDIO_11_GTA_A", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_11_GTA_A},
    {89, "VR_TEMP_VDDIO_11_GTA_C", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_11_GTA_C},
    {90, "VR_TEMP_VDDAN_075_GTA_A", RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075_GTA_A},
    {91, "VR_TEMP_VDDAN_075_GTA_C", RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075_GTA_C},
    {92, "VR_TEMP_VDDCR_075_UCIE", RSMI_TEMP_TYPE_GPUBOARD_VDDCR_075_UCIE},
    {93, "VR_TEMP_VDDIO_065_UCIEAA", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_065_UCIEAA},
    {94, "VR_TEMP_VDDIO_065_UCIEAM_A", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_065_UCIEAM_A},
    {95, "VR_TEMP_VDDIO_065_UCIEAM_C", RSMI_TEMP_TYPE_GPUBOARD_VDDIO_065_UCIEAM_C},
    {96, "VR_TEMP_VDDAN_075", RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075},
};

constexpr WireSensor kRenumberedBaseboardWire[] = {
    {97, "SYSTEM_TEMP_AMC_THERMAL_SENSOR_1", RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1},
    {98, "SYSTEM_TEMP_AMC_THERMAL_SENSOR_2", RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_2},
    {99, "SYSTEM_TEMP_AMC_THERMAL_SENSOR_3", RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_3},
    {100, "SYSTEM_TEMP_AMC_THERMAL_SENSOR_4", RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_4},
    {101, "SYSTEM_TEMP_AMC_THERMAL_FPGA_DX", RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX},
};

// The table reads the same with REVISION 1 and without REVISION.
// REVISION (wire ID 106, see kLegacyGpuboardWire's comment above) plays no part in telling the
// layouts apart -- that is entirely has_moved_attr, checked elsewhere. So every table here reads
// correctly regardless of what REVISION says: absent, 1, any other value, repeated, or an
// unreadable multi-instance attribute.
TEST(GpuUnit, DynamicBoardTempLegacyLayoutReadsWithAndWithoutRevision) {
  ScopedRevisionedBoardTempsToggle enable_revisioned(/*disable=*/false);
  for (const uint16_t* revision : {static_cast<const uint16_t*>(nullptr), &kRevision1}) {
    SCOPED_TRACE(revision ? "REVISION 1" : "no REVISION");
    {
      FakeSysfsTree tree;
      const auto path = WriteSensorTable(tree, kLegacyGpuboardWire, revision);
      ExpectSensorsReadTheirWireId(amd::smi::get_gpuboard_temp_value_dynamic, path,
                                   kLegacyGpuboardWire);
      ExpectNotSupported(amd::smi::get_gpuboard_temp_value_dynamic, path,
                         TypesOnlyIn(kRenumberedGpuboardWire, kLegacyGpuboardWire));
    }
    {
      FakeSysfsTree tree;
      const auto path = WriteSensorTable(tree, kLegacyBaseboardWire, revision);
      ExpectSensorsReadTheirWireId(amd::smi::get_baseboard_temp_value_dynamic, path,
                                   kLegacyBaseboardWire);
      ExpectNotSupported(amd::smi::get_baseboard_temp_value_dynamic, path,
                         TypesOnlyIn(kRenumberedBaseboardWire, kLegacyBaseboardWire));
    }
  }
  for (const uint16_t revision : {uint16_t{0}, uint16_t{2}, uint16_t{3}, uint16_t{0xFFFF}}) {
    SCOPED_TRACE(::testing::Message() << "REVISION " << revision);
    FakeSysfsTree tree;
    const auto path = WriteSensorTable(tree, kLegacyGpuboardWire, &revision);
    ExpectSensorsReadTheirWireId(amd::smi::get_gpuboard_temp_value_dynamic, path,
                                 kLegacyGpuboardWire);
  }
  {
    // Repeated, and a multi-instance (unreadable) REVISION.
    const auto retimer = Attr<int16_t>(54, 54);
    const std::vector<std::vector<WireAttr>> tables = {
        {retimer, Attr<uint16_t>(kRevisionWireId, 1), Attr<uint16_t>(kRevisionWireId, 2)},
        {retimer, Attr<uint16_t>(kRevisionWireId, 2), Attr<uint16_t>(kRevisionWireId, 1)},
        {retimer, WireAttr{kRevisionWireId, AttrType::TYPE_UINT16, 1, 2}},
    };
    for (std::size_t i = 0; i < tables.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "table " << i);
      FakeSysfsTree tree;
      const auto path = WriteWireBoardTempTable(tree, tables[i]);
      int64_t value = 0;
      EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                    path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
                RSMI_STATUS_SUCCESS);
      EXPECT_EQ(value, 54000);
    }
  }
}

// The layout is told by which attributes a table has, so an attribute whose value is unavailable
// (-1) counts like any other.
TEST(GpuUnit, DynamicBoardTempLayoutCountsSensorsWithoutAReading) {
  int64_t value = 0;
  {
    // ID 81 marks the first layout's baseboard table: 97 is a retimer regulator there.
    FakeSysfsTree tree;
    const auto path = WriteWireBoardTempTable(
        tree, {Attr<int16_t>(81, -1), Attr<int16_t>(97, 97), Attr<uint16_t>(kRevisionWireId, 1)});
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_RETIMER_4_5_0V9_VR, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 97000);
    ExpectNotSupported(
        amd::smi::get_baseboard_temp_value_dynamic, path,
        {RSMI_TEMP_TYPE_BASEBOARD_UBB_FPGA, RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1});
  }
  {
    // ID 96 marks the renumbered GPU board table: 54 is IBC 1 there, not the retimer.
    FakeSysfsTree tree;
    const auto path = WriteWireBoardTempTable(
        tree, {Attr<int16_t>(54, 54), Attr<int16_t>(96, -1), Attr<uint16_t>(kRevisionWireId, 1)});
    ExpectNotSupported(amd::smi::get_gpuboard_temp_value_dynamic, path,
                       {RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075});
    {
      ScopedRevisionedBoardTempsToggle enable_revisioned(/*disable=*/false);
      EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                    path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
                RSMI_STATUS_SUCCESS);
      EXPECT_EQ(value, 54000);
    }
    {
      ScopedRevisionedBoardTempsToggle disable_revisioned(/*disable=*/true);
      EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                    path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
                RSMI_STATUS_NOT_SUPPORTED);
    }
  }
}

TEST(GpuUnit, DynamicBoardTempGpuboardWithoutMovedIdsAssumesLegacy) {
  int64_t value = 0;
  FakeSysfsTree tree;
  const auto path =
      WriteWireBoardTempTable(tree, {Attr<int16_t>(54, 54), Attr<uint16_t>(kRevisionWireId, 1)});

  // Reads under the legacy name for the same wire ID.
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, 54000);
  // The renumbered table's actual name for this reading is not reachable.
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                      RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
            RSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, DynamicBoardTempBaseboardWithoutMovedIdsAssumesRenumbered) {
  int64_t value = 0;
  FakeSysfsTree tree;
  const auto path =
      WriteWireBoardTempTable(tree, {Attr<int16_t>(97, 97), Attr<uint16_t>(kRevisionWireId, 1)});

  {
    // Reads under the renumbered name for the same wire ID.
    ScopedRevisionedBoardTempsToggle enable_revisioned(/*disable=*/false);
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 97000);
  }
  {
    // RSMI_DISABLE_REVISIONED_BOARD_TEMPS applies the strict policy instead: not supported.
    ScopedRevisionedBoardTempsToggle disable_revisioned(/*disable=*/true);
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, &value),
              RSMI_STATUS_NOT_SUPPORTED);
  }
  // The legacy table's actual name for this reading is not reachable, regardless of the toggle.
  EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_RETIMER_4_5_0V9_VR, &value),
            RSMI_STATUS_NOT_SUPPORTED);
}

// The parser rejects the whole table, including sensors that precede the damage, rather than
// reading a partial one. Each case is checked against the intact table so the damage is the cause.
TEST(GpuUnit, DynamicBoardTempMalformedTableIsRejected) {
  const auto get = amd::smi::get_gpuboard_temp_value_dynamic;
  const std::vector<WireAttr> attrs = {Attr<int16_t>(54, 54), Attr<int16_t>(55, 55)};
  const auto blob = BuildWireBoardTempBlob(attrs);
  constexpr std::size_t kValueSize = sizeof(int16_t);
  constexpr std::size_t kAttrHeaderSize = sizeof(uint64_t);

  const std::pair<const char*, std::string> truncated[] = {
      {"mid value", blob.substr(0, blob.size() - kValueSize / 2)},
      {"mid attribute header", blob.substr(0, blob.size() - kValueSize - kAttrHeaderSize / 2)},
  };
  for (const auto& [name, damaged] : truncated) {
    SCOPED_TRACE(name);
    FakeSysfsTree tree;
    const auto path = WriteWireBoardTempTable(tree, attrs);
    int64_t value = 0;
    ASSERT_EQ(get(path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
              RSMI_STATUS_SUCCESS);
    tree.WriteFile("board_temp_metrics", damaged);
    EXPECT_EQ(get(path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
              RSMI_STATUS_UNEXPECTED_SIZE);
    EXPECT_EQ(get(path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC, &value),
              RSMI_STATUS_UNEXPECTED_SIZE);
  }

  FakeSysfsTree tree;
  const auto path = WriteWireBoardTempTable(tree, {});
  int64_t value = 0;
  EXPECT_EQ(get(path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
            RSMI_STATUS_UNEXPECTED_DATA);
}

// A sensor with several instances is skipped by instances * size, so the sensor after it still
// reads its own value.
TEST(GpuUnit, DynamicBoardTempSkipsMultiInstanceAttribute) {
  FakeSysfsTree tree;
  const auto path = WriteWireBoardTempTable(
      tree,
      {Attr<int16_t>(54, 54), WireAttr{55, AttrType::TYPE_INT16, 55, 3}, Attr<int16_t>(56, 56)});

  int64_t value = 0;
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, 54000);
  EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_OAM_X_IBC_2, &value),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(value, 56000);
}

// A synthetic GPU whose board temperature tables are the given ones, read through the public API.
class BoardTempGpu {
 public:
  template <std::size_t N, std::size_t M>
  BoardTempGpu(const WireSensor (&gpuboard)[N], const WireSensor (&baseboard)[M],
               const uint16_t* revision)
      : gpuboard_path_(WriteSensorTable(tree_, gpuboard, revision,
                                        std::string(kCard) + "/device/board/gpuboard_temp")),
        baseboard_path_(WriteSensorTable(tree_, baseboard, revision,
                                         std::string(kCard) + "/device/board/baseboard_temp")),
        rocm_device_(tree_.root() + "/" + kCard),
        gpu_device_(rocm_device_.index(), kCard, amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {}

  amdsmi_status_t Read(amdsmi_temperature_type_t type, int64_t* temperature,
                       amdsmi_temperature_metric_t metric = AMDSMI_TEMP_CURRENT) const {
    return amdsmi_get_temp_metric(registration_.handle(), type, metric, temperature);
  }

 private:
  static constexpr const char* kCard = "card_test_board_temp";

  ScopedAmdsmiInit smi_init_;
  FakeSysfsTree tree_;
  std::string gpuboard_path_;
  std::string baseboard_path_;
  ScopedRocmSmiDevice rocm_device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
};

// amdsmi_get_temp_metric() reads the same tables, in degrees Celsius.
TEST(GpuUnit, DynamicBoardTempLegacyLayoutReadsThroughPublicApi) {
  BoardTempGpu gpu(kLegacyGpuboardWire, kLegacyBaseboardWire, &kRevision1);

  int64_t temperature = 0;
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_RETIMER_X, &temperature),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, 54);
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075, &temperature),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, 80);
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA, &temperature),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, 81);
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_BASEBOARD_IBC, &temperature), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(temperature, 103);

  // Sensors only the renumbered tables carry.
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_1, &temperature),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, &temperature),
            AMDSMI_STATUS_NOT_SUPPORTED);
  // Board sensors have a current reading only.
  EXPECT_EQ(
      gpu.Read(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_RETIMER_X, &temperature, AMDSMI_TEMP_MAX),
      AMDSMI_STATUS_NOT_SUPPORTED);
}

// With REVISION 1 or without REVISION, every sensor reads under its own name.
TEST(GpuUnit, DynamicBoardTempRenumberedLayoutIsRecognisedByItsSensorIds) {
  ScopedRevisionedBoardTempsToggle enable_revisioned(/*disable=*/false);
  for (const uint16_t* revision : {&kRevision1, static_cast<const uint16_t*>(nullptr)}) {
    SCOPED_TRACE(revision ? "REVISION 1" : "no REVISION");
    {
      FakeSysfsTree tree;
      const auto path = WriteSensorTable(tree, kRenumberedGpuboardWire, revision);
      ExpectSensorsReadTheirWireId(amd::smi::get_gpuboard_temp_value_dynamic, path,
                                   kRenumberedGpuboardWire);
      // Sensors only the first layout has share their IDs with other sensors here.
      ExpectNotSupported(amd::smi::get_gpuboard_temp_value_dynamic, path,
                         TypesOnlyIn(kLegacyGpuboardWire, kRenumberedGpuboardWire));
    }
    {
      FakeSysfsTree tree;
      const auto path = WriteSensorTable(tree, kRenumberedBaseboardWire, revision);
      ExpectSensorsReadTheirWireId(amd::smi::get_baseboard_temp_value_dynamic, path,
                                   kRenumberedBaseboardWire);
      ExpectNotSupported(amd::smi::get_baseboard_temp_value_dynamic, path,
                         TypesOf(kLegacyBaseboardWire));
    }
  }
}

// Attributes this layout has no sensor for (IDs 102 to 105, with u64 values at 104 and 105, and an
// ID above REVISION) are skipped by their real size, so the sensors around them still read.
TEST(GpuUnit, DynamicBoardTempRenumberedLayoutSkipsUnknownAttributes) {
  ScopedRevisionedBoardTempsToggle enable_revisioned(/*disable=*/false);
  const std::vector<WireAttr> unknown = {Attr<uint16_t>(102, 102), Attr<uint32_t>(103, 103),
                                         Attr<uint64_t>(104, 104), Attr<uint64_t>(105, 105),
                                         Attr<uint32_t>(107, 107)};
  int64_t value = 0;
  {
    std::vector<WireAttr> attrs = {Attr<int16_t>(54, 54)};
    attrs.insert(attrs.end(), unknown.begin(), unknown.end());
    attrs.push_back(Attr<int16_t>(96, 96));
    attrs.push_back(Attr<uint16_t>(kRevisionWireId, 1));
    FakeSysfsTree tree;
    const auto path = WriteWireBoardTempTable(tree, attrs);
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                        RSMI_TEMP_TYPE_GPUBOARD_NODE_IBC_1, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 54000);
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(path.c_str(),
                                                        RSMI_TEMP_TYPE_GPUBOARD_VDDAN_075, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 96000);
  }
  {
    std::vector<WireAttr> attrs = {Attr<int16_t>(97, 97)};
    attrs.insert(attrs.end(), unknown.begin(), unknown.end());
    attrs.push_back(Attr<int16_t>(101, 101));
    attrs.push_back(Attr<uint16_t>(kRevisionWireId, 1));
    FakeSysfsTree tree;
    const auto path = WriteWireBoardTempTable(tree, attrs);
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 97000);
    EXPECT_EQ(amd::smi::get_baseboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 101000);
    // 102 and 103 name sensors in the first layout only.
    ExpectNotSupported(amd::smi::get_baseboard_temp_value_dynamic, path,
                       {RSMI_TEMP_TYPE_BASEBOARD_IBC_HSC, RSMI_TEMP_TYPE_BASEBOARD_IBC});
  }
}

// The first and last type of each new group reach the board tables through the public enum, whose
// values the library passes on unchanged.
TEST(GpuUnit, DynamicBoardTempRenumberedLayoutReadsThroughPublicApi) {
  ScopedRevisionedBoardTempsToggle enable_revisioned(/*disable=*/false);
  BoardTempGpu gpu(kRenumberedGpuboardWire, kRenumberedBaseboardWire, &kRevision1);

  const std::pair<amdsmi_temperature_type_t, int64_t> expected[] = {
      {AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_IBC_1, 54},
      {AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_FPGA, 75},
      {AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_X0, 78},
      {AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDCR_HBM_D, 85},
      {AMDSMI_TEMPERATURE_TYPE_GPUBOARD_VDDAN_075, 96},
      {AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_1, 97},
      {AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_SENSOR_4, 100},
      {AMDSMI_TEMPERATURE_TYPE_BASEBOARD_AMC_THERMAL_FPGA_DX, 101},
  };
  for (const auto& [type, degrees] : expected) {
    int64_t temperature = 0;
    EXPECT_EQ(gpu.Read(type, &temperature), AMDSMI_STATUS_SUCCESS) << "type " << type;
    EXPECT_EQ(temperature, degrees) << "type " << type;
  }

  int64_t temperature = 0;
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_GPUBOARD_NODE_RETIMER_X, &temperature),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(gpu.Read(AMDSMI_TEMPERATURE_TYPE_BASEBOARD_UBB_FPGA, &temperature),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

// With RSMI_DISABLE_REVISIONED_BOARD_TEMPS set, the renumbered layout's tables must not be read
// through either set of names.
TEST(GpuUnit, DynamicBoardTempRenumberedLayoutIsNotSupportedWhenDisabled) {
  ScopedRevisionedBoardTempsToggle disable_revisioned(/*disable=*/true);
  {
    FakeSysfsTree tree;
    const auto path = WriteSensorTable(tree, kRenumberedGpuboardWire, &kRevision1);
    ExpectNotSupported(amd::smi::get_gpuboard_temp_value_dynamic, path,
                       TypesOf(kLegacyGpuboardWire));
    ExpectNotSupported(amd::smi::get_gpuboard_temp_value_dynamic, path,
                       TypesOf(kRenumberedGpuboardWire));
  }
  {
    FakeSysfsTree tree;
    const auto path = WriteSensorTable(tree, kRenumberedBaseboardWire, &kRevision1);
    ExpectNotSupported(amd::smi::get_baseboard_temp_value_dynamic, path,
                       TypesOf(kLegacyBaseboardWire));
    ExpectNotSupported(amd::smi::get_baseboard_temp_value_dynamic, path,
                       TypesOf(kRenumberedBaseboardWire));
  }
}

// The kill switch leaves a legacy table's own sensors alone but turns off the two sensors that
// need revisioned support (VDDIO_HBM_B/D), which are not in the legacy map.
TEST(GpuUnit, DynamicBoardTempLegacyLayoutDropsRevisionedOnlySensorsWhenDisabled) {
  ScopedRevisionedBoardTempsToggle disable_revisioned(/*disable=*/true);
  for (const uint16_t* revision : {static_cast<const uint16_t*>(nullptr), &kRevision1}) {
    SCOPED_TRACE(revision ? "REVISION 1" : "no REVISION");
    FakeSysfsTree tree;
    const auto path = WriteSensorTable(tree, kLegacyGpuboardWire, revision);
    int64_t value = 0;

    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_B, &value),
              RSMI_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_VDDIO_HBM_D, &value),
              RSMI_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                  path.c_str(), RSMI_TEMP_TYPE_GPUBOARD_NODE_RETIMER_X, &value),
              RSMI_STATUS_SUCCESS);
    EXPECT_EQ(value, 54000);

    // Every other legacy sensor still reads; the helper expects NOT_SUPPORTED for the flagged ones.
    ExpectSensorsReadTheirWireId(amd::smi::get_gpuboard_temp_value_dynamic, path,
                                 kLegacyGpuboardWire);
  }
  {
    // The legacy baseboard table has no revisioned-only sensors, so nothing changes for it.
    FakeSysfsTree tree;
    const auto path = WriteSensorTable(tree, kLegacyBaseboardWire, &kRevision1);
    ExpectSensorsReadTheirWireId(amd::smi::get_baseboard_temp_value_dynamic, path,
                                 kLegacyBaseboardWire);
  }
}

// Only the exact value "1" disables the revisioned layout; "0" and an empty value leave it on.
TEST(GpuUnit, DynamicBoardTempRevisionedLayoutStaysEnabledForNonOneValues) {
  ScopedRevisionedBoardTempsToggle restore(/*disable=*/false);
  for (const char* value : {"0", ""}) {
    setenv(amd::smi::kRsmiDisableRevisionedBoardTempsEnvVar, value, 1);
    FakeSysfsTree tree;
    const auto path = WriteSensorTable(tree, kRenumberedGpuboardWire, &kRevision1);
    int64_t temperature = 0;
    EXPECT_EQ(amd::smi::get_gpuboard_temp_value_dynamic(
                  path.c_str(), TypesOf(kRenumberedGpuboardWire).front(), &temperature),
              RSMI_STATUS_SUCCESS)
        << "value='" << value << "'";
  }
}

}  // namespace
