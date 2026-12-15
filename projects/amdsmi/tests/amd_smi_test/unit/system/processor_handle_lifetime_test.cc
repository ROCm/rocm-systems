// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_processor.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiProcessor;
using amd::smi::testing::ScopedProcessorRegistration;

// The status name, so a failed expectation reads "got AMDSMI_STATUS_SUCCESS", not "got 0".
std::string Name(amdsmi_status_t status) {
  const char* text = nullptr;
  amdsmi_status_code_to_string(status, &text);
  return text != nullptr ? std::string(text).substr(0, std::string(text).find(':'))
                         : std::to_string(status);
}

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
  amdsmi_status_t status = amdsmi_get_processor_type(old_handle, &type);
  EXPECT_EQ(status, AMDSMI_STATUS_NOT_FOUND)
      << "amdsmi_get_processor_type(old handle): expected AMDSMI_STATUS_NOT_FOUND, got "
      << Name(status);
  status = amdsmi_get_processor_type(registration.handle(), &type);
  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS)
      << "amdsmi_get_processor_type(new handle): expected AMDSMI_STATUS_SUCCESS, got "
      << Name(status);
  EXPECT_EQ(type, AMDSMI_PROCESSOR_TYPE_AMD_GPU);
}

}  // namespace
