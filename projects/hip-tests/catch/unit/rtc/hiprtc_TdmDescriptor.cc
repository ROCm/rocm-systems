/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip/hiprtc.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>

namespace {
std::filesystem::path FindTdmIncludeDir() {
  const auto* hipRoot = std::getenv("HIP_PATH");
  const auto* rocmRoot = std::getenv("ROCM_PATH");
  const bool hasSdkRoot = (hipRoot != nullptr && *hipRoot != '\0') ||
                          (rocmRoot != nullptr && *rocmRoot != '\0');
  const char* roots[] = {hipRoot, rocmRoot, hasSdkRoot ? nullptr : "/opt/rocm"};
  for (const auto* root : roots) {
    if (root == nullptr || *root == '\0') {
      continue;
    }
    const auto includeDir = std::filesystem::path(root) / "include";
    std::error_code error;
    if (std::filesystem::is_regular_file(includeDir / "hip/amd_detail/amd_gfx1250_TDM.h", error)) {
      return includeDir;
    }
  }
  return {};
}
}  // namespace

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

  const auto includeDir = FindTdmIncludeDir();
  if (includeDir.empty()) {
    HIP_SKIP_TEST("TDM descriptor header not found; set HIP_PATH or ROCM_PATH to the HIP SDK root");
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
  const std::string includeOption = "-I" + includeDir.generic_string();
  const char* options[] = {target.c_str(), includeOption.c_str()};
  hiprtcProgram program{};
  HIPRTC_CHECK(hiprtcCreateProgram(&program, source, "tdm_descriptor.hip", 0, nullptr, nullptr));
  const auto destroyProgram = [](hiprtcProgram handle) { return hiprtcDestroyProgram(&handle); };
  std::unique_ptr<std::remove_pointer_t<hiprtcProgram>, decltype(destroyProgram)> ownedProgram(
      program, destroyProgram);
  const auto result = hiprtcCompileProgram(ownedProgram.get(), 2, options);

  size_t logSize = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(ownedProgram.get(), &logSize));
  std::string log(logSize, '\0');
  if (logSize != 0) {
    HIPRTC_CHECK(hiprtcGetProgramLog(ownedProgram.get(), log.data()));
  }
  HIPRTC_CHECK(destroyProgram(ownedProgram.release()));
  INFO(log.c_str());
  REQUIRE(result == HIPRTC_SUCCESS);
}
