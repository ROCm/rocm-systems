/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <hip/hiprtc.h>
#include <hip/hip_ext_ocp.h>

// Returns the HIP include directory that holds hip/hip_ext_ocp.h, or an empty string.
static std::string FindHipIncludeDir() {
  std::vector<std::string> candidates;
#ifdef HIP_TEST_HIP_INCLUDE_DIR
  candidates.push_back(HIP_TEST_HIP_INCLUDE_DIR);
#endif
  for (const char* var : {"HIP_PATH", "ROCM_PATH"}) {
    const char* val = std::getenv(var);
    if (val != nullptr) candidates.push_back(std::string(val) + "/include");
  }
  for (const auto& dir : candidates) {
    if (std::ifstream(dir + "/hip/hip_ext_ocp.h").good()) return dir;
  }
  return "";
}

/**
 * Test Description
 * ------------------------
 *  - A hipRTC program that has `#include <hip/hip_ext_ocp.h>` must compile.
 *    The kernel converts floats to OCP FP8 E4M3 and back with the C++ types
 *    of the header, and the result is compared with the host conversion.
 * Test source
 * ------------------------
 *  - unit/rtc/hiprtc_ext_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hiprtc_ext_ocp_include) {
  constexpr const char* source = R"(
#include <hip/hip_ext_ocp.h>
extern "C" __global__ void float_to_fp8_to_float(float* out, float* in, size_t size) {
  size_t i = threadIdx.x;
  if (i < size) {
    __hipext_ocp_fp8_e4m3 tmp(in[i]);
    out[i] = tmp;
  }
}
)";

  const std::string include_dir = FindHipIncludeDir();
  if (include_dir.empty()) {
    HIP_SKIP_TEST("The HIP include directory was not found");
    return;
  }

  hiprtcProgram prog;
  HIPRTC_CHECK(hiprtcCreateProgram(&prog, source, "ext_ocp.cu", 0, nullptr, nullptr));
  hipDeviceProp_t props;
  int device = 0;
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  std::string arch = std::string("--gpu-architecture=") + props.gcnArchName;
  std::string include = "-I" + include_dir;
  const char* options[] = {arch.c_str(), include.c_str()};
  hiprtcResult compileResult{hiprtcCompileProgram(prog, 2, options)};
  size_t logSize;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(prog, &logSize));
  if (logSize) {
    std::string log(logSize, '\0');
    HIPRTC_CHECK(hiprtcGetProgramLog(prog, &log[0]));
    std::cout << log << '\n';
  }
  REQUIRE(compileResult == HIPRTC_SUCCESS);

  size_t codeSize{};
  HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));

  std::vector<char> code(codeSize);
  HIPRTC_CHECK(hiprtcGetCode(prog, code.data()));

  HIPRTC_CHECK(hiprtcDestroyProgram(&prog));

  std::vector<float> in = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 1.5f, -1.5f, 2.0f, 3.3f, 448.0f};
  const size_t size = in.size();

  float *d_in, *d_out;
  HIP_CHECK(hipMalloc(&d_in, size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out, size * sizeof(float)));

  hipModule_t module;
  hipFunction_t kernel;
  HIP_CHECK(hipModuleLoadData(&module, code.data()));
  HIP_CHECK(hipModuleGetFunction(&kernel, module, "float_to_fp8_to_float"));

  HIP_CHECK(hipMemcpy(d_in, in.data(), size * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_out, 0, size * sizeof(float)));

  struct {
    float* out;
    float* in;
    size_t size;
  } args{d_out, d_in, size};

  auto arg_size = sizeof(args);
  void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size,
                    HIP_LAUNCH_PARAM_END};

  HIP_CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, size, 1, 1, 0, nullptr, nullptr, config));

  std::vector<float> out(size, 0.0f);
  HIP_CHECK(hipMemcpy(out.data(), d_out, size * sizeof(float), hipMemcpyDeviceToHost));

  for (size_t i = 0; i < size; i++) {
    __hipext_ocp_fp8_e4m3 tmp(in[i]);
    float cpu_out = tmp;
    INFO("Index: " << i << " in: " << in[i] << " GPU: " << out[i] << " cpu: " << cpu_out);
    REQUIRE(cpu_out == out[i]);
  }

  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_out));

  HIP_CHECK(hipModuleUnload(module));
}
