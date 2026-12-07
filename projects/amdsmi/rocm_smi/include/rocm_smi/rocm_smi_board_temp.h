// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_BOARD_TEMP_H_
#define ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_BOARD_TEMP_H_

#include <cstdint>

#include "rocm_smi/rocm_smi.h"

// Headers from the driver
namespace amd::smi {
enum amdgpu_vr_temp {
  AMDGPU_VDDCR_VDD0_TEMP,
  AMDGPU_VDDCR_VDD1_TEMP,
  AMDGPU_VDDCR_VDD2_TEMP,
  AMDGPU_VDDCR_VDD3_TEMP,
  AMDGPU_VDDCR_SOC_A_TEMP,
  AMDGPU_VDDCR_SOC_C_TEMP,
  AMDGPU_VDDCR_SOCIO_A_TEMP,
  AMDGPU_VDDCR_SOCIO_C_TEMP,
  AMDGPU_VDD_085_HBM_TEMP,
  AMDGPU_VDDCR_11_HBM_B_TEMP,
  AMDGPU_VDDCR_11_HBM_D_TEMP,
  AMDGPU_VDD_USR_TEMP,
  AMDGPU_VDDIO_11_E32_TEMP,
  AMDGPU_VR_MAX_TEMP_ENTRIES,
};

enum amdgpu_system_temp {
  AMDGPU_UBB_FPGA_TEMP,
  AMDGPU_UBB_FRONT_TEMP,
  AMDGPU_UBB_BACK_TEMP,
  AMDGPU_UBB_OAM7_TEMP,
  AMDGPU_UBB_IBC_TEMP,
  AMDGPU_UBB_UFPGA_TEMP,
  AMDGPU_UBB_OAM1_TEMP,
  AMDGPU_OAM_0_1_HSC_TEMP,
  AMDGPU_OAM_2_3_HSC_TEMP,
  AMDGPU_OAM_4_5_HSC_TEMP,
  AMDGPU_OAM_6_7_HSC_TEMP,
  AMDGPU_UBB_FPGA_0V72_VR_TEMP,
  AMDGPU_UBB_FPGA_3V3_VR_TEMP,
  AMDGPU_RETIMER_0_1_2_3_1V2_VR_TEMP,
  AMDGPU_RETIMER_4_5_6_7_1V2_VR_TEMP,
  AMDGPU_RETIMER_0_1_0V9_VR_TEMP,
  AMDGPU_RETIMER_4_5_0V9_VR_TEMP,
  AMDGPU_RETIMER_2_3_0V9_VR_TEMP,
  AMDGPU_RETIMER_6_7_0V9_VR_TEMP,
  AMDGPU_OAM_0_1_2_3_3V3_VR_TEMP,
  AMDGPU_OAM_4_5_6_7_3V3_VR_TEMP,
  AMDGPU_IBC_HSC_TEMP,
  AMDGPU_IBC_TEMP,
  AMDGPU_SYSTEM_MAX_TEMP_ENTRIES = 32,
};

enum amdgpu_node_temp {
  AMDGPU_RETIMER_X_TEMP,
  AMDGPU_OAM_X_IBC_TEMP,
  AMDGPU_OAM_X_IBC_2_TEMP,
  AMDGPU_OAM_X_VDD18_VR_TEMP,
  AMDGPU_OAM_X_04_HBM_B_VR_TEMP,
  AMDGPU_OAM_X_04_HBM_D_VR_TEMP,
  AMDGPU_NODE_MAX_TEMP_ENTRIES = 12,
};

// Set to disable the revisioned GPU board/baseboard sensor-ID layout at runtime without
// rebuilding: a table that would otherwise be read with it instead returns
// AMDSMI_STATUS_NOT_SUPPORTED for every sensor on it, as if the device did not support any of
// them. See RevisionedBoardTempsDisabled and the getters in rocm_smi_board_temp.cc.
constexpr const char* kRsmiDisableRevisionedBoardTempsEnvVar =
    "RSMI_DISABLE_REVISIONED_BOARD_TEMPS";

// Attribute IDs of the second layout of the dynamic board temperature tables. It renumbers the
// sensors after NODE_ID relative to AMDGpuMetricAttributeId_t, so the same ID names a different
// sensor in the two layouts. The values are wire IDs and must match the driver's enum
// amdgpu_metrics_attr_id. IDs below NODE_TEMP_EAM_IBC1 are identical in both layouts and are not
// repeated here. REVISION does not identify the layout; rocm_smi_board_temp.cc says how a table's
// layout is recognised.
enum class RevisionedBoardTempAttrId_t : uint32_t {
  NODE_TEMP_EAM_IBC1 = 54,
  NODE_TEMP_EAM_IBC2,
  NODE_TEMP_EAM_IBC3,
  NODE_TEMP_EAM_VDD_18_POL,
  NODE_TEMP_EAM_VDD_18_HBM_B_POL,
  NODE_TEMP_EAM_VDD_18_HBM_D_POL,
  NODE_TEMP_EAM_54V_FUSE,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_0,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_1,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_2,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_3,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_4,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_5,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_6,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_7,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_8,
  NODE_TEMP_EAM_PCB_TEMP_SENSOR_9,
  NODE_TEMP_EAM_GPU_THERMAL_SENSOR_0,
  NODE_TEMP_EAM_GPU_THERMAL_SENSOR_1,
  NODE_TEMP_EAM_GPU_THERMAL_SENSOR_2,
  NODE_TEMP_EAM_GPU_THERMAL_SENSOR_3,
  NODE_TEMP_EAM_FPGA_TEMP,
  VR_TEMP_VDDCR_SOCIO_A,
  VR_TEMP_VDDCR_SOCIO_C,
  VR_TEMP_VDDCR_X0,
  VR_TEMP_VDDCR_X1,
  VR_TEMP_VDDIO_HBM_B,
  VR_TEMP_VDDIO_HBM_D,
  VR_TEMP_VDDIO_04_HBM_B,
  VR_TEMP_VDDIO_04_HBM_D,
  VR_TEMP_VDDCR_HBM_B,
  VR_TEMP_VDDCR_HBM_D,
  VR_TEMP_VDDCR_075_HBM_B,
  VR_TEMP_VDDCR_075_HBM_D,
  VR_TEMP_VDDIO_11_GTA_A,
  VR_TEMP_VDDIO_11_GTA_C,
  VR_TEMP_VDDAN_075_GTA_A,
  VR_TEMP_VDDAN_075_GTA_C,
  VR_TEMP_VDDCR_075_UCIE,
  VR_TEMP_VDDIO_065_UCIEAA,
  VR_TEMP_VDDIO_065_UCIEAM_A,
  VR_TEMP_VDDIO_065_UCIEAM_C,
  VR_TEMP_VDDAN_075,
  SYSTEM_TEMP_AMC_THERMAL_SENSOR_1,
  SYSTEM_TEMP_AMC_THERMAL_SENSOR_2,
  SYSTEM_TEMP_AMC_THERMAL_SENSOR_3,
  SYSTEM_TEMP_AMC_THERMAL_SENSOR_4,
  SYSTEM_TEMP_AMC_THERMAL_FPGA_DX,
  RESERVED_0,
  RESERVED_1,
  XGMI_READ_BANDWIDTH_ACC,
  XGMI_WRITE_BANDWIDTH_ACC,
  // Same ID in both layouts.
  REVISION,
};

static_assert(static_cast<uint32_t>(RevisionedBoardTempAttrId_t::VR_TEMP_VDDCR_SOCIO_A) == 76);
static_assert(
    static_cast<uint32_t>(RevisionedBoardTempAttrId_t::SYSTEM_TEMP_AMC_THERMAL_SENSOR_1) == 97);
static_assert(static_cast<uint32_t>(RevisionedBoardTempAttrId_t::REVISION) == 106);

struct amdgpu_gpuboard_temp_metrics_v1_0 {
  struct metrics_table_header_t common_header;
  uint16_t label_version;
  uint16_t node_id;
  uint64_t accumulation_counter;
  /* Encoded temperature in Celsius, 24:31 is sensor id 0:23 is temp value */
  uint32_t node_temp[AMDGPU_NODE_MAX_TEMP_ENTRIES];
  uint32_t vr_temp[AMDGPU_VR_MAX_TEMP_ENTRIES];
};

struct amdgpu_baseboard_temp_metrics_v1_0 {
  struct metrics_table_header_t common_header;
  uint16_t label_version;
  uint16_t node_id;
  uint64_t accumulation_counter;
  /* Encoded temperature in Celsius, 24:31 is sensor id 0:23 is temp value */
  uint32_t system_temp[AMDGPU_SYSTEM_MAX_TEMP_ENTRIES];
};

struct gpu_metrics_attr {
  uint64_t encoded_attr;
};

struct amdgpu_gpuboard_temp_metrics_v1_1 {
  struct metrics_table_header_t common_header;
  uint32_t attr_count;
  struct gpu_metrics_attr metrics_attrs[];
};

struct amdgpu_baseboard_temp_metrics_v1_1 {
  struct metrics_table_header_t common_header;
  uint32_t attr_count;
  struct gpu_metrics_attr metrics_attrs[];
};

rsmi_status_t read_gpuboard_temp_metrics(const char* filename,
                                         amdgpu_gpuboard_temp_metrics_v1_0& metrics);
rsmi_status_t read_baseboard_temp_metrics(const char* filename,
                                          amdgpu_baseboard_temp_metrics_v1_0& metrics);

rsmi_status_t get_baseboard_temp_value(const amdgpu_baseboard_temp_metrics_v1_0& metrics,
                                       rsmi_temperature_type_t temperature_type, int64_t* value);

rsmi_status_t get_gpuboard_temp_value(const amdgpu_gpuboard_temp_metrics_v1_0& metrics,
                                      rsmi_temperature_type_t temperature_type, int64_t* value);

rsmi_status_t get_gpuboard_temp_value_dynamic(const char* filename,
                                              rsmi_temperature_type_t temperature_type,
                                              int64_t* value);

rsmi_status_t get_baseboard_temp_value_dynamic(const char* filename,
                                               rsmi_temperature_type_t temperature_type,
                                               int64_t* value);
}  // namespace amd::smi
#endif  // ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_BOARD_TEMP_H_
