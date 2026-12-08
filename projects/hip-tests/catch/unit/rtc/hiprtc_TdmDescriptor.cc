/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip/hiprtc.h>

#include <string>

HIP_TEST_CASE(Unit_hiprtc_TdmDescriptorHeader) {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, device));
  const std::string arch = properties.gcnArchName;
  const auto baseArch = arch.substr(0, arch.find(':'));
  if (baseArch != "gfx1250" && baseArch != "gfx1250-strict" && baseArch != "gfx1251") {
    HIP_SKIP_TEST("TDM descriptor test requires gfx1250 or gfx1251");
  }

  // Compile the SDK header as HIPRTC sees it, without a native-vector macro shim.
  constexpr auto source = R"(
    #include <stdint.h>
    #include <hip/amd_detail/amd_gfx1250_TDM.h>

    extern "C" __global__ void tdm_descriptor(unsigned* output) {
      gfx1250_TDM_GROUP0 group0{};
      gfx1250_TDM_GROUP1 group1{};
      group1.tileDim0(32);
      output[0] = group0.m_bitfield[0];
      output[1] = group1.m_bitfield[3];
    }
  )";
  const std::string target = "--offload-arch=" + arch;
  const char* options[] = {target.c_str(), "-I" TDM_HIP_INCLUDE_DIR};
  hiprtcProgram program{};
  HIPRTC_CHECK(hiprtcCreateProgram(&program, source, "tdm_descriptor.hip", 0, nullptr, nullptr));
  const auto result = hiprtcCompileProgram(program, 2, options);

  size_t logSize = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(program, &logSize));
  std::string log(logSize, '\0');
  if (logSize != 0) {
    HIPRTC_CHECK(hiprtcGetProgramLog(program, log.data()));
  }
  HIPRTC_CHECK(hiprtcDestroyProgram(&program));
  INFO(log.c_str());
  REQUIRE(result == HIPRTC_SUCCESS);
}
