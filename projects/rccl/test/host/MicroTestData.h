/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_TEST_HOST_MICRO_TEST_DATA_H_
#define RCCL_TEST_HOST_MICRO_TEST_DATA_H_

#include <filesystem>
#include <string>
#include <system_error>

// Where a host unit test finds the files it reads at run time.
//
// A test run from the build tree reads them where CMake found them, in the source or build tree.
// A test run from an installed package (TheRock's test artifact, on a machine with neither tree)
// reads the copy the build installs beside the micro binaries, through rccl_install_micro_data()
// in cmake/RcclTargetHelpers.cmake.

// The directory of the running test binary, or an empty path when /proc/self/exe cannot be read.
inline std::filesystem::path rcclMicroTestBinaryDir() {
  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? std::filesystem::path() : exe.parent_path();
}

// *buildPath* when it exists. Otherwise *installedPath*, relative to the test binary's directory,
// when that exists. Otherwise *buildPath*, so a failure names the path the build tree would use.
inline std::string rcclMicroTestPath(const std::string& buildPath, const std::string& installedPath) {
  std::error_code ec;
  if (std::filesystem::exists(buildPath, ec)) return buildPath;
  const std::filesystem::path dir = rcclMicroTestBinaryDir();
  if (!dir.empty()) {
    const std::filesystem::path installed = dir / installedPath;
    if (std::filesystem::exists(installed, ec)) return installed.string();
  }
  return buildPath;
}

// A directory under which a test may write a file and then execute it: *buildDir* when it exists,
// since TMPDIR is mounted noexec on some developer machines, else TMPDIR. From an installed package
// there is no build tree; a test that then finds TMPDIR noexec fails, saying where it wrote.
inline std::string rcclMicroTestExecScratchBase(const std::string& buildDir) {
  std::error_code ec;
  if (std::filesystem::is_directory(buildDir, ec)) return buildDir;
  return std::filesystem::temp_directory_path().string();
}

#endif  // RCCL_TEST_HOST_MICRO_TEST_DATA_H_
