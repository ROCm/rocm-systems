// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU APIs must reject a NULL output pointer before they reach E-SMI, so a fake
// CPU processor is enough to check them: no HSMP driver is needed.

#include <gtest/gtest.h>

#include <functional>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "test_fixture_utils.h"

#if ENABLE_ESMI_LIB
namespace {

using amd::smi::AMDSmiProcessor;
using amd::smi::testing::ScopedProcessorRegistration;

TEST(SystemUnit, CpuNullOutputIsInval) {
  ScopedAmdsmiInit smi_init;
  AMDSmiProcessor cpu(AMDSMI_PROCESSOR_TYPE_AMD_CPU, 0);
  ScopedProcessorRegistration registration(&cpu);
  const amdsmi_processor_handle handle = registration.handle();

  uint16_t u16 = 0;
  char* src_type[1] = {};
  amdsmi_link_id_bw_type_t link = {};

  const struct {
    const char* name;
    std::function<amdsmi_status_t()> call;
  } kCases[] = {
#define NULL_OUTPUT_CASE(api, ...)                              \
  {                                                             \
    #api "(" #__VA_ARGS__ ")", [&] { return api(__VA_ARGS__); } \
  }
      NULL_OUTPUT_CASE(amdsmi_get_cpu_core_boostlimit, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_core_current_freq_limit, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_ddr_bw, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_model_name, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_dimm_temp_range_and_refresh_rate, handle, 0, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_dimm_power_consumption, handle, 0, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_dimm_thermal_sensor, handle, 0, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_lclk_dpm_level, handle, 0, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_core_energy, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_energy, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_current_active_freq_limit, handle, nullptr, src_type),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_current_active_freq_limit, handle, &u16, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_freq_range, handle, nullptr, &u16),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_freq_range, handle, &u16, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_socket_temperature, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_current_io_bandwidth, handle, link, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_cpu_current_xgmi_bw, handle, link, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_hsmp_metrics_table_version, handle, nullptr),
      NULL_OUTPUT_CASE(amdsmi_get_hsmp_metrics_table, handle, nullptr),
#undef NULL_OUTPUT_CASE
  };
  for (const auto& c : kCases) {
    EXPECT_EQ(c.call(), AMDSMI_STATUS_INVAL) << c.name;
  }
}

}  // namespace
#endif  // ENABLE_ESMI_LIB
