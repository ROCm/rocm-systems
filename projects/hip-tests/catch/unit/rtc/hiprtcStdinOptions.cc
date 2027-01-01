/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include <hip/hiprtc.h>

#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>

namespace {
// Gives the process its standard input back at the end of the scope, also when an assertion of
// the test throws: the other test cases of the binary must not run with a redirected fd 0.
class StdinRestorer {
 public:
  explicit StdinRestorer(int savedStdin) : savedStdin_(savedStdin) {}
  ~StdinRestorer() {
    if (savedStdin_ >= 0) {
      dup2(savedStdin_, STDIN_FILENO);
      close(savedStdin_);
    }
  }
  StdinRestorer(const StdinRestorer&) = delete;
  StdinRestorer& operator=(const StdinRestorer&) = delete;

 private:
  const int savedStdin_;
};
}  // namespace
#endif

/**
 * @addtogroup hiprtcCompileProgram hiprtcCompileProgram
 * @{
 * @ingroup hiprtc
 */

/**
 * Test Description
 * ------------------------
 *  - hiprtcCompileProgram compiles only the source given to hiprtcCreateProgram. "-" and "--"
 *    are not compile options: a compiler driver takes "-" as "read the source from the standard
 *    input" and what follows "--" as names of source files. They are rejected with
 *    HIPRTC_ERROR_INVALID_OPTION, and the standard input of the application is not read: the
 *    data waiting in it is still there after the call.
 * Test source
 * ------------------------
 *  - unit/rtc/hiprtcStdinOptions.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hiprtcCompileProgram_StdinOptionsRejected) {
  static constexpr const char* kSource = R"(extern "C" __global__ void k(int* a) { a[0] = 1; })";
  static const std::string kInput = "input of the application\n";
  const std::vector<std::vector<const char*>> optionLists{
      {"-"}, {"--"}, {"-O3", "-"}, {"-O3", "--", "-std=c++17"}};

#if !defined(_WIN32)
  // The standard input is a pipe that holds the input of the application and is closed on the
  // other end: reading it does not block, and what the compilation reads is missing afterwards.
  int fds[2];
  REQUIRE(pipe(fds) == 0);
  REQUIRE(write(fds[1], kInput.data(), kInput.size()) == static_cast<ssize_t>(kInput.size()));
  close(fds[1]);
  const int savedStdin = dup(STDIN_FILENO);
  const StdinRestorer restoreStdin(savedStdin);
  REQUIRE(savedStdin >= 0);
  REQUIRE(dup2(fds[0], STDIN_FILENO) == STDIN_FILENO);
  close(fds[0]);
#endif

  std::vector<hiprtcResult> results;
  for (const auto& options : optionLists) {
    hiprtcProgram program = nullptr;
    HIPRTC_CHECK(hiprtcCreateProgram(&program, kSource, "stdin.cu", 0, nullptr, nullptr));
    results.push_back(
        hiprtcCompileProgram(program, static_cast<int>(options.size()), options.data()));
    HIPRTC_CHECK(hiprtcDestroyProgram(&program));
  }

#if !defined(_WIN32)
  std::string remaining(kInput.size() + 1, '\0');
  const ssize_t bytes = read(STDIN_FILENO, &remaining[0], remaining.size());
  remaining.resize(bytes > 0 ? bytes : 0);
#endif

  for (size_t i = 0; i < optionLists.size(); ++i) {
    INFO("Option list " << i << ", first option: " << optionLists[i][0]);
    HIPRTC_CHECK_ERROR(results[i], HIPRTC_ERROR_INVALID_OPTION);
  }
#if !defined(_WIN32)
  REQUIRE(remaining == kInput);
#endif
}

/**
 * End doxygen group hiprtcCompileProgram.
 * @}
 */
