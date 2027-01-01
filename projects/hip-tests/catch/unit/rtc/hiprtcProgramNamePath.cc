/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_filesystem.hh>
#include <hip_test_temp_path.hh>

#include <hip/hiprtc.h>

#include <fstream>
#include <iterator>
#include <string>

/**
 * @addtogroup hiprtcCreateProgram hiprtcCreateProgram
 * @{
 * @ingroup hiprtc
 */

static std::string ReadFile(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/**
 * Test Description
 * ------------------------
 *  - The program name passed to hiprtcCreateProgram is only a label. A name that contains a
 *    relative path which leads out of the temporary directory of the compiler ("../../<file>")
 *    must not make hiprtcCompileProgram create or overwrite that file: the program compiles and
 *    an existing file at that path keeps its content.
 * Test source
 * ------------------------
 *  - unit/rtc/hiprtcProgramNamePath.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hiprtcCreateProgram_NameWithPathStaysInTempDir) {
  static constexpr const char* kSource = R"(extern "C" __global__ void k(int* a) { a[0] = 1; })";
  static const std::string kOriginal = "ORIGINAL USER DATA\n";

  // A scratch directory with a file that the compilation must leave alone.
  const fs::path dir = hip_test::TempPath("hiprtc_program_name", "");
  REQUIRE(fs::create_directory(dir));
  const fs::path victim = dir / "victim.hip";
  {
    std::ofstream file(victim, std::ios::binary);
    file << kOriginal;
  }
  REQUIRE(ReadFile(victim) == kOriginal);

  // Enough "../" to reach the root directory from any temporary directory, then the path of the
  // file without its root.
  std::string name;
  for (int i = 0; i < 16; ++i) {
    name += "../";
  }
  name += fs::absolute(victim).relative_path().generic_string();

  hiprtcProgram program = nullptr;
  HIPRTC_CHECK(hiprtcCreateProgram(&program, kSource, name.c_str(), 0, nullptr, nullptr));
  const hiprtcResult compileResult = hiprtcCompileProgram(program, 0, nullptr);
  HIPRTC_CHECK(hiprtcDestroyProgram(&program));

  const std::string content = ReadFile(victim);
  fs::remove_all(dir);

  // The name is a label: it must not stop a valid program from compiling.
  REQUIRE(compileResult == HIPRTC_SUCCESS);
  INFO("Content of the file named by the program name after the compilation:\n" << content);
  REQUIRE(content == kOriginal);
}

/**
 * End doxygen group hiprtcCreateProgram.
 * @}
 */
