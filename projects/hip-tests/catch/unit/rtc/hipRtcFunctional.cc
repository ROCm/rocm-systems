/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/* This test verifies few functional scenarios of hiprtc
 * hipRTC program should be created even if the name passed is empty or null
 * hipRTC program compilation should succeed even if gpu arch is not specified in the options
 * hipRTC should be able to compile kernels using  __forceinline__ keyword
 * hipRTC program compilation should succeed when the same program is compiled again
 * hipRTC program name is a label: a long name, "." or ".." must not change the compilation
 */
#include <hip_test_common.hh>

#include <hip/hiprtc.h>
#include <hip/hip_runtime.h>
#include <iostream>
#include <string>
#include <vector>

const char* funname = "testinline";
static constexpr auto code{
    R"(
__forceinline__ __device__ float f() { return 123.4f; }
extern "C"
__global__ void testinline()
{
 f();
}
)"};

static void LaunchCode(const std::vector<char>& codec) {
#if HT_NVIDIA
  int device = 0;
  HIPCHECK(hipInit(0));
  hipCtx_t ctx;
  HIPCHECK(hipCtxCreate(&ctx, 0, device));
#endif

  hipModule_t module;
  hipFunction_t function;
  HIP_CHECK(hipModuleLoadData(&module, codec.data()));
  HIP_CHECK(hipModuleGetFunction(&function, module, funname));

  HIP_CHECK(hipModuleLaunchKernel(function, 1, 1, 1, 64, 1, 1, 0, 0, nullptr, 0));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipModuleUnload(module));

#if HT_NVIDIA
  HIPCHECK(hipCtxDestroy(ctx));
#endif
}

HIP_TEST_CASE(Unit_hiprtc_functional) {
  using namespace std;
  hiprtcProgram prog;
  HIPRTC_CHECK(hiprtcCreateProgram(&prog, code, nullptr, 0, nullptr, nullptr));

  hiprtcResult compileResult{hiprtcCompileProgram(prog, 0, 0)};
  size_t logSize;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(prog, &logSize));
  if (logSize) {
    string log(logSize, '\0');
    HIPRTC_CHECK(hiprtcGetProgramLog(prog, &log[0]));
    cout << log << '\n';
  }
  REQUIRE(compileResult == HIPRTC_SUCCESS);
  size_t codeSize;
  HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));

  vector<char> codec(codeSize);
  HIPRTC_CHECK(hiprtcGetCode(prog, codec.data()));
  HIPRTC_CHECK(hiprtcDestroyProgram(&prog));

  LaunchCode(codec);
}

HIP_TEST_CASE(Unit_hiprtc_program_name_is_a_label) {
  // Names that are not usable as the name of a file: longer than a file name can be, at the limit
  // of a file name (255), and the names of directories.
  const std::vector<std::string> names{std::string(252, 'n') + ".hip", std::string(4096, 'n'),
                                       std::string(251, 'n') + ".hip", ".", ".."};
  for (const auto& name : names) {
    INFO("Program name of " << name.size() << " characters: " << name.substr(0, 16));
    hiprtcProgram prog;
    HIPRTC_CHECK(hiprtcCreateProgram(&prog, code, name.c_str(), 0, nullptr, nullptr));

    hiprtcResult compileResult{hiprtcCompileProgram(prog, 0, 0)};
    size_t logSize;
    HIPRTC_CHECK(hiprtcGetProgramLogSize(prog, &logSize));
    std::string log(logSize, '\0');
    if (logSize) {
      HIPRTC_CHECK(hiprtcGetProgramLog(prog, &log[0]));
    }
    INFO("Program log: " << log);
    REQUIRE(compileResult == HIPRTC_SUCCESS);

    size_t codeSize;
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    REQUIRE(codeSize > 0);
    std::vector<char> codec(codeSize);
    HIPRTC_CHECK(hiprtcGetCode(prog, codec.data()));
    HIPRTC_CHECK(hiprtcDestroyProgram(&prog));

    // The code must have the kernel.
    LaunchCode(codec);
  }
}

HIP_TEST_CASE(Unit_hiprtc_compile_twice) {
  hiprtcProgram prog;
  HIPRTC_CHECK(hiprtcCreateProgram(&prog, code, nullptr, 0, nullptr, nullptr));
  HIPRTC_CHECK(hiprtcCompileProgram(prog, 0, 0));
  HIPRTC_CHECK(hiprtcCompileProgram(prog, 0, 0));

  size_t codeSize;
  HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
  REQUIRE(codeSize > 0);
  std::vector<char> codec(codeSize);
  HIPRTC_CHECK(hiprtcGetCode(prog, codec.data()));
  HIPRTC_CHECK(hiprtcDestroyProgram(&prog));

  LaunchCode(codec);
}
