/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <string>

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>
#include <hip_test_common.hh>

// BACKEND-DIFF: hiprtcCompileProgram option handling and build-log error
// detection are AMD-specific; the NVIDIA backend uses NVRTC which has its own
// option validation.  Parity would require the NVIDIA backend to surface the
// same HIPRTC_ERROR_COMPILATION behavior for invalid options.
#if HT_AMD

namespace {

// Minimal valid kernel used as compile input.
constexpr char kValidKernel[] = R"(
extern "C" __global__ void kern() {}
)";

// Kernel whose #pragma message text starts with "error:" — this emits a
// warning diagnostic with "error:" in the message body, which must NOT be
// mistaken for a real compile error.
constexpr char kPragmaMessageErrorKernel[] = R"(
#pragma message("error: not a real error")
extern "C" __global__ void kern() {}
)";

// Kernel containing a string literal with ": error:" that also triggers a
// benign warning (unused variable).  The echoed source line in the warning
// output contains ": error:" but the compile is successful.
constexpr char kStringLiteralErrorKernel[] = R"(
extern "C" __global__ void kern() {
  const char* unused_msg = "status: error: something";
}
)";

// Helper: compile src with the given options and return the hiprtcResult.
// On return, `log` contains the program log (may be empty on success).
hiprtcResult compileWithOptions(const char* src, const char* const* options,
                                int numOptions, std::string& log) {
  hiprtcProgram prog{};
  HIPRTC_CHECK(hiprtcCreateProgram(&prog, src, "test.hip", 0, nullptr, nullptr));

  hiprtcResult result = hiprtcCompileProgram(prog, numOptions, options);

  size_t logSize = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(prog, &logSize));
  if (logSize > 1) {  // logSize includes the NUL terminator
    log.resize(logSize - 1);
    HIPRTC_CHECK(hiprtcGetProgramLog(prog, log.data()));
  } else {
    log.clear();
  }

  HIPRTC_CHECK(hiprtcDestroyProgram(&prog));
  return result;
}

// Helper: return the --gpu-architecture= option for the current device.
std::string gpuArchOption() {
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  return std::string("--gpu-architecture=") + props.gcnArchName;
}

}  // namespace

// hiprtcCompileProgram rejects an invalid GPU target by returning
// HIPRTC_ERROR_COMPILATION and placing an "error:" diagnostic in the program
// log.  Previously comgr returned success for this case and the bad target was
// silently dropped.
// @asserts: hiprtcCompileProgram - returns HIPRTC_ERROR_COMPILATION for an invalid GPU target
HIP_TEST_CASE(Contract_RtcCompile_HiprtcCompileProgram_InvalidTarget_IsRejected) {
  const char* options[] = {"--gpu-architecture=gfx9999"};
  std::string log;
  hiprtcResult result = compileWithOptions(kValidKernel, options, 1, log);

  REQUIRE(result == HIPRTC_ERROR_COMPILATION);
  REQUIRE(log.find("error:") != std::string::npos);
}

// hiprtcCompileProgram rejects an unknown compiler option by returning
// HIPRTC_ERROR_COMPILATION and placing an "error:" diagnostic in the program
// log.  Previously comgr returned success and the unrecognised option was
// silently dropped.
// @asserts: hiprtcCompileProgram - returns HIPRTC_ERROR_COMPILATION for an unknown compiler option
HIP_TEST_CASE(Contract_RtcCompile_HiprtcCompileProgram_UnknownOption_IsRejected) {
  std::string arch = gpuArchOption();
  const char* options[] = {arch.c_str(), "-bogus-option-xyz"};
  std::string log;
  hiprtcResult result = compileWithOptions(kValidKernel, options, 2, log);

  REQUIRE(result == HIPRTC_ERROR_COMPILATION);
  REQUIRE(log.find("error:") != std::string::npos);
}

// A #pragma message whose text starts with "error:" emits a warning (not an
// error).  The build-log scanner must not treat the warning text as a compile
// error — the compile must still succeed.
// @asserts: hiprtcCompileProgram - succeeds when a warning message contains the text "error:"
HIP_TEST_CASE(Contract_RtcCompile_HiprtcCompileProgram_PragmaMessageError_Succeeds) {
  std::string arch = gpuArchOption();
  const char* options[] = {arch.c_str()};
  std::string log;
  hiprtcResult result = compileWithOptions(kPragmaMessageErrorKernel, options, 1, log);

  REQUIRE(result == HIPRTC_SUCCESS);
}

// A kernel whose source text contains a ": error:" string literal that also
// triggers a benign warning (unused variable) must still compile successfully.
// The echoed source in the warning output must not be mistaken for an error.
// @asserts: hiprtcCompileProgram - succeeds when echoed source contains a ": error:" string literal
HIP_TEST_CASE(Contract_RtcCompile_HiprtcCompileProgram_StringLiteralError_Succeeds) {
  std::string arch = gpuArchOption();
  // -Wunused-variable triggers a warning whose echoed source contains ": error:".
  const char* options[] = {arch.c_str(), "-Wunused-variable"};
  std::string log;
  hiprtcResult result = compileWithOptions(kStringLiteralErrorKernel, options, 2, log);

  REQUIRE(result == HIPRTC_SUCCESS);
}

#endif  // HT_AMD
