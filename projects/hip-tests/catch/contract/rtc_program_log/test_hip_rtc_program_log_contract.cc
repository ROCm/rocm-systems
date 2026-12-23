/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <cstring>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>
#include <hip_test_common.hh>
#include <contract_cleanup.hh>

// Minimal valid kernel source that compiles cleanly on any backend.
namespace {
constexpr char const kValidSource[] =
    "extern \"C\" __global__ void noop() {}\n";

// Source with a syntax error that reliably fails compilation on any backend.
constexpr char const kInvalidSource[] =
    "extern \"C\" __global__ void bad( { @@@ }\n";
}  // namespace

// Verifies that hiprtcGetProgramLogSize reports at least 1 (the terminating NUL)
// after a successful compilation, and that hiprtcGetProgramLog writes a
// NUL-terminated buffer whose last byte is '\0'. This pins the NVRTC-compatible
// contract: callers allocate logSize bytes and get a C string without adding +1.
// @asserts: hiprtcGetProgramLogSize - reports at least 1 after a clean compile and the written log is NUL-terminated
HIP_TEST_CASE(Contract_RtcProgramLog_HiprtcGetProgramLogSize_CleanCompile_IsNulTerminated) {
  hip::contract::ContractCleanup cleanup;

  hiprtcProgram program{};
  HIPRTC_CHECK(hiprtcCreateProgram(&program, kValidSource, "clean.cu", 0, nullptr, nullptr));
  cleanup.Add([program]() mutable { (void)hiprtcDestroyProgram(&program); });

#if HT_AMD
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  const std::string offload_arch = std::string("--offload-arch=") + properties.gcnArchName;
  const char* options[] = {offload_arch.c_str()};
  const int num_options = 1;
#else
  const char* options[] = {nullptr};
  const int num_options = 0;
#endif

  HIPRTC_CHECK(hiprtcCompileProgram(program, num_options, options));

  size_t log_size = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(program, &log_size));

  // The size must include at least the terminating NUL.
  REQUIRE(log_size >= 1);

  std::vector<char> buf(log_size, 'X');
  HIPRTC_CHECK(hiprtcGetProgramLog(program, buf.data()));

  // The last byte written must be '\0'.
  REQUIRE(buf[log_size - 1] == '\0');
}

// Verifies that after a failed compilation the log is non-empty (contains
// diagnostic text) and NUL-terminated, with strlen(buf) == logSize - 1.
// This ensures the original bug (reading past the end of the log with printf
// "%s") cannot silently regress.
// @asserts: hiprtcGetProgramLog - after a failed compile the log is non-empty and strlen equals logSize minus 1
HIP_TEST_CASE(Contract_RtcProgramLog_HiprtcGetProgramLog_FailedCompile_HasDiagnosticText) {
  hip::contract::ContractCleanup cleanup;

  hiprtcProgram program{};
  HIPRTC_CHECK(hiprtcCreateProgram(&program, kInvalidSource, "bad.cu", 0, nullptr, nullptr));
  cleanup.Add([program]() mutable { (void)hiprtcDestroyProgram(&program); });

#if HT_AMD
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  const std::string offload_arch = std::string("--offload-arch=") + properties.gcnArchName;
  const char* options[] = {offload_arch.c_str()};
  const int num_options = 1;
#else
  const char* options[] = {nullptr};
  const int num_options = 0;
#endif

  const hiprtcResult compile_result = hiprtcCompileProgram(program, num_options, options);
  REQUIRE(compile_result == HIPRTC_ERROR_COMPILATION);

  size_t log_size = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(program, &log_size));

  // A failed compile must produce diagnostic text, so logSize must exceed the
  // bare NUL terminator.
  REQUIRE(log_size > 1);

  std::vector<char> buf(log_size, 'X');
  HIPRTC_CHECK(hiprtcGetProgramLog(program, buf.data()));

  // The written buffer must be a valid C string whose length matches logSize - 1.
  REQUIRE(buf[log_size - 1] == '\0');
  REQUIRE(std::strlen(buf.data()) == log_size - 1);
}
