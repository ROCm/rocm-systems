/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>
#include <cstdlib>
#include <fstream>
#include <string>
#ifdef __linux__
#include <unistd.h>
#endif

constexpr int LEN = 64;
constexpr auto SIZE = (LEN << 2);
constexpr auto CODE_OBJ_SINGLEARCH = "vcpy_kernel.code";
constexpr auto kernel_name = "hello_world";
#ifdef __linux__
constexpr auto CODE_OBJ_MULTIARCH = "vcpy_kernel_multarch.code";
#endif

/**
 * @addtogroup hipModuleLoad
 * @{
 * @ingroup ModuleTest
 * `hipError_t hipModuleLoad(hipModule_t* module, const char* fname)` -
 * Loads code object from file into a module
 */

/**
 * Test Description
 * ------------------------
 * - Test case to load and execute a code object file for the current GPU architecture.
 * - Test case to load and execute a code object file for the multiple GPU architectures including
 the current

 * Test source
 * ------------------------
 * - catch/unit/module/hipModuleLoad.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 5.6
*/

bool testCodeObjFile(const char* codeObjFile) {
  float *A, *B, *Ad, *Bd;
  A = new float[LEN];
  B = new float[LEN];

  for (uint32_t i = 0; i < LEN; i++) {
    A[i] = i * 1.0f;
    B[i] = 0.0f;
  }

  HIP_CHECK(hipMalloc(&Ad, SIZE));
  HIP_CHECK(hipMalloc(&Bd, SIZE));
  HIP_CHECK(hipMemcpy(Ad, A, SIZE, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(Bd, B, SIZE, hipMemcpyHostToDevice));

  hipModule_t Module;
  hipFunction_t Function;
  HIP_CHECK(hipModuleLoad(&Module, codeObjFile));
  HIP_CHECK(hipModuleGetFunction(&Function, Module, kernel_name));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));

  struct {
    void* _Ad;
    void* _Bd;
  } args;
  args._Ad = reinterpret_cast<void*>(Ad);
  args._Bd = reinterpret_cast<void*>(Bd);
  size_t size = sizeof(args);

  void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                    HIP_LAUNCH_PARAM_END};
  HIP_CHECK(hipModuleLaunchKernel(Function, 1, 1, 1, LEN, 1, 1, 0, stream, NULL,
                                  reinterpret_cast<void**>(&config)));

  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipStreamDestroy(stream));

  HIP_CHECK(hipMemcpy(B, Bd, SIZE, hipMemcpyDeviceToHost));

  bool btestPassed = true;
  for (uint32_t i = 0; i < LEN; i++) {
    if (A[i] != B[i]) {
      btestPassed = false;
      break;
    }
  }
  HIP_CHECK(hipFree(Bd));
  HIP_CHECK(hipFree(Ad));
  delete[] B;
  delete[] A;
  HIP_CHECK(hipModuleUnload(Module));
  return btestPassed;
}



#ifdef __linux__
#if defined(__HIP_PLATFORM_AMD__)
// Tests run from an installed ROCm, so prefer ROCM_PATH over the build-time compiler path.
// Returns the quoted compiler plus any options it needs to locate HIP.
static std::string getDeviceCompilerCommand() {
  if (const char* rocm_path = std::getenv("ROCM_PATH")) {
    std::string compiler = std::string(rocm_path) + "/lib/llvm/bin/amdclang++";
    if (access(compiler.c_str(), X_OK) == 0) {
      return "\"" + compiler + "\"";
    }
  }
#ifdef HIP_TEST_HIP_COMPILER
  if (access(HIP_TEST_HIP_COMPILER, X_OK) == 0) {
    std::string command = std::string("\"") + HIP_TEST_HIP_COMPILER + "\"";
#ifdef HIP_TEST_HIP_PATH
    // CMAKE_HIP_COMPILER may live outside the ROCm tree, so point it at HIP explicitly,
    // as the build-time code object rules do.
    if (access(HIP_TEST_HIP_PATH, F_OK) == 0) {
      command += std::string(" --hip-path=\"") + HIP_TEST_HIP_PATH + "\"";
    }
#endif
    return command;
  }
#endif
  return "amdclang++";
}
#endif
#endif

bool testMultiTargArchCodeObj() {
  bool btestPassed = true;
#ifdef __linux__
  hipDeviceProp_t props;
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  // Hardcoding the codeobject lines in multiple string to avoid cpplint warning
  std::string CodeObjL1 = "#include \"hip/hip_runtime.h\"\n";
  std::string CodeObjL2 = "extern \"C\" __global__ void hello_world(float* a, float* b) {\n";
  std::string CodeObjL3 = "  int tx = threadIdx.x;\n";
  std::string CodeObjL4 = "  b[tx] = a[tx];\n";
  std::string CodeObjL5 = "}";
  // Creating the full code object string
  static std::string CodeObj = CodeObjL1 + CodeObjL2 + CodeObjL3 + CodeObjL4 + CodeObjL5;
  std::ofstream ofs("/tmp/vcpy_kernel.cpp", std::ofstream::out);
  ofs << CodeObj;
  ofs.close();
  // Copy the file into current working location if not available
  if (access("/tmp/vcpy_kernel.cpp", F_OK) == -1) {
    INFO("Code Object File: /tmp/vcpy_kernel.cpp not found \n");
    return true;
  }
  // Generate the command to generate multi architecture code object file
  const std::string input_codeobj = "/tmp/vcpy_kernel.cpp";
  const std::string offload_arch = std::string("--offload-arch=") + props.gcnArchName;
#if defined(__HIP_PLATFORM_AMD__)
  const std::string command = getDeviceCompilerCommand() + " -x hip --offload-device-only -O3 " +
                              offload_arch + " " + input_codeobj + " -o " + CODE_OBJ_MULTIARCH;
#else
#ifdef HIP_HIPCC_EXECUTABLE
  const std::string hipcc = std::string("\"") + HIP_HIPCC_EXECUTABLE + "\"";
#else
  const std::string hipcc = "hipcc";
#endif
  const std::string command =
      hipcc + " " + offload_arch + " " + input_codeobj + " -o " + CODE_OBJ_MULTIARCH + " --genco";
#endif
  INFO("Compiling code object: " << command);
  system(command.c_str());
  // Check if the code object file is created
  const std::string code_obj_path = std::string("./") + CODE_OBJ_MULTIARCH;

  if (access(code_obj_path.c_str(), F_OK) == -1) {
    INFO("Code Object File not found \n");
    return true;
  }
  btestPassed = testCodeObjFile(CODE_OBJ_MULTIARCH);
#endif
  return btestPassed;
}

HIP_TEST_CASE(Unit_hipModule_Functional) {
  bool TestPassed = true;
  SECTION("Code object file test on current GPU") {
    TestPassed &= testCodeObjFile(CODE_OBJ_SINGLEARCH);
    REQUIRE(TestPassed == true);
  }
  SECTION("Code object file test on multiple GPUs") {
#ifndef __linux__
    WARN("Skipping section: " << HipTest::SkipReason::kRequiresLinux);
    return;
#endif
    TestPassed &= testMultiTargArchCodeObj();
    REQUIRE(TestPassed == true);
  }
}
