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
 * hipRTC program compiled again should not keep the log or the code of the previous compilation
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

static constexpr auto codeWithError{
    R"(
#ifdef BAD
#error OLD_FAILURE_MARKER
#endif
extern "C" __global__ void testinline() {}
)"};

static std::string GetLog(hiprtcProgram prog) {
  size_t logSize = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(prog, &logSize));
  std::string log(logSize, '\0');
  if (logSize) {
    HIPRTC_CHECK(hiprtcGetProgramLog(prog, &log[0]));
  }
  return log;
}

HIP_TEST_CASE(Unit_hiprtc_compile_again_resets_results) {
  const char* bad[] = {"-DBAD"};

  SECTION("The log of a failed compilation is not kept by a successful one") {
    hiprtcProgram prog;
    HIPRTC_CHECK(hiprtcCreateProgram(&prog, codeWithError, "again.cu", 0, nullptr, nullptr));
    HIPRTC_CHECK_ERROR(hiprtcCompileProgram(prog, 1, bad), HIPRTC_ERROR_COMPILATION);
    REQUIRE(GetLog(prog).find("OLD_FAILURE_MARKER") != std::string::npos);

    HIPRTC_CHECK(hiprtcCompileProgram(prog, 0, nullptr));
    const std::string log = GetLog(prog);
    INFO("Program log after the successful compilation: " << log);
    REQUIRE(log.find("OLD_FAILURE_MARKER") == std::string::npos);

    size_t codeSize = 0;
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    std::vector<char> codec(codeSize);
    HIPRTC_CHECK(hiprtcGetCode(prog, codec.data()));
    HIPRTC_CHECK(hiprtcDestroyProgram(&prog));
    LaunchCode(codec);
  }

#if HT_AMD
  SECTION("The code of a successful compilation is not kept by a failed one") {
    hiprtcProgram prog;
    HIPRTC_CHECK(hiprtcCreateProgram(&prog, codeWithError, "again.cu", 0, nullptr, nullptr));
    HIPRTC_CHECK(hiprtcCompileProgram(prog, 0, nullptr));
    size_t codeSize = 0;
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    REQUIRE(codeSize > 0);

    HIPRTC_CHECK_ERROR(hiprtcCompileProgram(prog, 1, bad), HIPRTC_ERROR_COMPILATION);
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    REQUIRE(codeSize == 0);
    HIPRTC_CHECK(hiprtcDestroyProgram(&prog));
  }

  SECTION("The code is not kept by a compilation to bitcode") {
    const char* rdc[] = {"-fgpu-rdc"};
    hiprtcProgram prog;
    HIPRTC_CHECK(hiprtcCreateProgram(&prog, codeWithError, "again.cu", 0, nullptr, nullptr));
    HIPRTC_CHECK(hiprtcCompileProgram(prog, 0, nullptr));
    HIPRTC_CHECK(hiprtcCompileProgram(prog, 1, rdc));
    size_t codeSize = 1, bitcodeSize = 0;
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    REQUIRE(codeSize == 0);
    HIPRTC_CHECK(hiprtcGetBitcodeSize(prog, &bitcodeSize));
    REQUIRE(bitcodeSize > 0);
    HIPRTC_CHECK(hiprtcDestroyProgram(&prog));
  }

  SECTION("The bitcode is not kept by a compilation to code") {
    const char* rdc[] = {"-fgpu-rdc"};
    hiprtcProgram prog;
    HIPRTC_CHECK(hiprtcCreateProgram(&prog, codeWithError, "again.cu", 0, nullptr, nullptr));
    HIPRTC_CHECK(hiprtcCompileProgram(prog, 1, rdc));
    size_t codeSize = 0, bitcodeSize = 0;
    HIPRTC_CHECK(hiprtcGetBitcodeSize(prog, &bitcodeSize));
    REQUIRE(bitcodeSize > 0);

    HIPRTC_CHECK(hiprtcCompileProgram(prog, 0, nullptr));
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    REQUIRE(codeSize > 0);
    // There is no bitcode after a compilation to code.
    HIPRTC_CHECK_ERROR(hiprtcGetBitcodeSize(prog, &bitcodeSize), HIPRTC_ERROR_INVALID_PROGRAM);
    HIPRTC_CHECK(hiprtcDestroyProgram(&prog));
  }
#endif
}
