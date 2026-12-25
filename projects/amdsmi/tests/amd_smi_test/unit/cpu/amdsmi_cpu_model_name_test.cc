// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_cpu_model_name() input validation through the public API, using synthetic
// processors registered with AMDSmiSystem. No CPU or GPU hardware is required.

#include <gtest/gtest.h>

#include <cstring>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "test_fixture_utils.h"

#ifdef ENABLE_ESMI_LIB

namespace {

using amd::smi::AMDSmiProcessor;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr char kSentinel[] = "unchanged";

amdsmi_cpu_info_t SentinelInfo() {
  amdsmi_cpu_info_t info = {};
  std::strncpy(info.model_name, kSentinel, sizeof(info.model_name) - 1);
  return info;
}

}  // namespace

TEST(CpuUnit, ModelNameBeforeInitIsNotInit) {
  amdsmi_cpu_info_t info = SentinelInfo();

  EXPECT_EQ(amdsmi_get_cpu_model_name(nullptr, &info), AMDSMI_STATUS_NOT_INIT);
  EXPECT_STREQ(info.model_name, kSentinel);
}

TEST(CpuUnit, ModelNameNullArgumentsAreInval) {
  ScopedAmdsmiInit smi_init;
  AMDSmiProcessor cpu(AMDSMI_PROCESSOR_TYPE_AMD_CPU, 0);
  ScopedProcessorRegistration registration(&cpu);
  amdsmi_cpu_info_t info = SentinelInfo();

  EXPECT_EQ(amdsmi_get_cpu_model_name(nullptr, &info), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_model_name(registration.handle(), nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_STREQ(info.model_name, kSentinel);
}

TEST(CpuUnit, ModelNameRejectsGpuHandle) {
  ScopedAmdsmiInit smi_init;
  AMDSmiProcessor gpu(AMDSMI_PROCESSOR_TYPE_AMD_GPU, 0);
  ScopedProcessorRegistration registration(&gpu);
  amdsmi_cpu_info_t info = SentinelInfo();

  EXPECT_EQ(amdsmi_get_cpu_model_name(registration.handle(), &info), AMDSMI_STATUS_INVAL);
  EXPECT_STREQ(info.model_name, kSentinel);
}

TEST(CpuUnit, ModelNameRejectsCpuCoreHandle) {
  ScopedAmdsmiInit smi_init;
  AMDSmiProcessor core(AMDSMI_PROCESSOR_TYPE_AMD_CPU_CORE, 0);
  ScopedProcessorRegistration registration(&core);
  amdsmi_cpu_info_t info = SentinelInfo();

  EXPECT_EQ(amdsmi_get_cpu_model_name(registration.handle(), &info), AMDSMI_STATUS_INVAL);
  EXPECT_STREQ(info.model_name, kSentinel);
}

#endif  // ENABLE_ESMI_LIB
