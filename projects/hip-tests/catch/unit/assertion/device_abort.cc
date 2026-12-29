/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

#include <csignal>

/**
 * @addtogroup abort abort
 * @{
 * @ingroup DeviceLanguageTest
 * `void abort()` -
 * Stops the kernel and terminates the host process.
 */

namespace {

constexpr int kSigAbrtExitCode = 128 + SIGABRT;  // SpawnProc encodes signals as 128 + signal

struct ExeResult {
  int exitCode;
  std::string output;
};

// Runs deviceAbort_exe in the given mode with the runtime asked to skip aborts on GPU errors.
ExeResult RunDeviceAbortExe(const std::string& mode) {
  hip::SpawnProc proc("deviceAbort_exe", true, true);
  proc.setEnv("HIP_SKIP_ABORT_ON_GPU_ERROR", "1");
  proc.setEnv("AMD_LOG_LEVEL", "2");  // needed by IsAbortReportingUnsupported
  const int exitCode = proc.run(mode);
  return {exitCode, proc.getOutput()};
}

// Returns true if the runtime logged that the driver cannot report why a kernel stopped.
bool IsAbortReportingUnsupported(const std::string& output) {
  return output.find("cannot tell if the kernel aborted: HSA_STATUS_ERROR_NOT_SUPPORTED") !=
         std::string::npos;
}

constexpr char kAbortReportingUnsupported[] =
    "the driver does not support exception debugging, so kernel aborts cannot be detected.";

}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Launches a kernel that calls abort() in a child process with a core file limit of 0 and
 *    HIP_SKIP_ABORT_ON_GPU_ERROR=1.
 *  - Expects the child to be terminated by SIGABRT: a device-side abort always aborts the host
 *    process.
 *  - Skipped if the driver cannot report that a kernel aborted.
 * Test source
 * ------------------------
 *  - unit/assertion/device_abort.cc
 * Test requirements
 * ------------------------
 *  - AMD Linux with exception debugging support in the KFD
 */
HIP_TEST_CASE(Unit_DeviceAbort_Positive_AbortTerminatesProcess) {
  const ExeResult result = RunDeviceAbortExe("abort");
  INFO("deviceAbort_exe abort output: " << result.output);
  if (IsAbortReportingUnsupported(result.output)) {
    HIP_SKIP_TEST(kAbortReportingUnsupported);
  }
  REQUIRE(result.exitCode == kSigAbrtExitCode);
}

/**
 * Test Description
 * ------------------------
 *  - Launches a kernel with a failing assert() in a child process with a core file limit of 0
 *    and HIP_SKIP_ABORT_ON_GPU_ERROR=1.
 *  - Expects the child to be terminated by SIGABRT, as for abort().
 *  - Skipped if the driver cannot report that a kernel aborted.
 * Test source
 * ------------------------
 *  - unit/assertion/device_abort.cc
 * Test requirements
 * ------------------------
 *  - AMD Linux with exception debugging support in the KFD
 */
HIP_TEST_CASE(Unit_DeviceAbort_Positive_AssertTerminatesProcess) {
  const ExeResult result = RunDeviceAbortExe("assert");
  INFO("deviceAbort_exe assert output: " << result.output);
  if (IsAbortReportingUnsupported(result.output)) {
    HIP_SKIP_TEST(kAbortReportingUnsupported);
  }
  REQUIRE(result.exitCode == kSigAbrtExitCode);
}

/**
 * Test Description
 * ------------------------
 *  - Launches a kernel that executes s_trap 1 (a trap other than abort) in a child process with
 *    a core file limit of 0 and HIP_SKIP_ABORT_ON_GPU_ERROR=1.
 *  - Expects the child to survive and hipDeviceSynchronize to return hipErrorLaunchFailure:
 *    other wave exceptions stay recoverable.
 * Test source
 * ------------------------
 *  - unit/assertion/device_abort.cc
 * Test requirements
 * ------------------------
 *  - AMD Linux with exception debugging support in the KFD
 */
HIP_TEST_CASE(Unit_DeviceAbort_Positive_OtherTrapIsRecoverable) {
  const ExeResult result = RunDeviceAbortExe("trap");
  INFO("deviceAbort_exe trap output: " << result.output);
  REQUIRE(result.exitCode == 0);
}

/**
 * End doxygen group DeviceLanguageTest.
 * @}
 */
