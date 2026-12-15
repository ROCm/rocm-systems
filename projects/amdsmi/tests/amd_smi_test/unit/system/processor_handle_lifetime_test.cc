// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiProcessor;
using amd::smi::testing::ScopedProcessorRegistration;

// Registering the same object again reuses its address, as a later session can after
// amdsmi_shut_down() frees and reallocates its processors.
TEST(SystemUnit, ProcessorHandleFromEarlierRegistrationIsNotFound) {
  ScopedAmdsmiInit smi_init;
  AMDSmiProcessor gpu(AMDSMI_PROCESSOR_TYPE_AMD_GPU);

  amdsmi_processor_handle old_handle = nullptr;
  {
    ScopedProcessorRegistration registration(&gpu);
    old_handle = registration.handle();
  }
  ScopedProcessorRegistration registration(&gpu);

  EXPECT_NE(old_handle, registration.handle());
  amdsmi_processor_type_t type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
  EXPECT_EQ(amdsmi_get_processor_type(old_handle, &type), AMDSMI_STATUS_NOT_FOUND);
  EXPECT_EQ(amdsmi_get_processor_type(registration.handle(), &type), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(type, AMDSMI_PROCESSOR_TYPE_AMD_GPU);
}

}  // namespace
