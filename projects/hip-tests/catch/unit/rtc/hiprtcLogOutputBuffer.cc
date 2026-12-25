/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

#include <hip/hiprtc.h>

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <string>

/**
 * @addtogroup hiprtcGetCode hiprtcGetCode
 * @{
 * @ingroup hiprtc
 */

namespace {
constexpr const char* kSource = R"(extern "C" __global__ void k(int* a) { a[0] = 1; })";
constexpr const char* kSecret = "SECRET_LEFT_IN_OUTPUT_BUFFER";

// A buffer of exactly `size` bytes with no zero byte in it, that ends where a page without
// access starts: reading it as a C string runs into that page.
class GuardedBuffer {
 public:
  explicit GuardedBuffer(size_t size) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t length = ((size + page - 1) / page) * page;
    mapSize_ = length + page;
    map_ = mmap(nullptr, mapSize_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(map_ != MAP_FAILED);
    REQUIRE(mprotect(static_cast<char*>(map_) + length, page, PROT_NONE) == 0);
    data_ = static_cast<char*>(map_) + length - size;
    memset(data_, 'A', size);
  }
  ~GuardedBuffer() { munmap(map_, mapSize_); }
  char* data() { return data_; }

 private:
  void* map_;
  size_t mapSize_;
  char* data_;
};
}  // namespace

// Runs in a child process of Unit_hiprtc_LogLevel_OutputBufferNotRead, with AMD_LOG_LEVEL set.
TEST_CASE("Unit_hiprtc_LogLevel_OutputBufferNotRead_Probe", "[.]") {
  // -O9 is not a level of optimization: the compilation succeeds with a warning in the log.
  const char* options[] = {"-O9"};
  hiprtcProgram program = nullptr;
  HIPRTC_CHECK(hiprtcCreateProgram(&program, kSource, "probe.cu", 0, nullptr, nullptr));
  HIPRTC_CHECK(hiprtcCompileProgram(program, 1, options));

  size_t logSize = 0;
  HIPRTC_CHECK(hiprtcGetProgramLogSize(program, &logSize));
  REQUIRE(logSize > 0);
  GuardedBuffer log(logSize);
  HIPRTC_CHECK(hiprtcGetProgramLog(program, log.data()));

  size_t codeSize = 0;
  HIPRTC_CHECK(hiprtcGetCodeSize(program, &codeSize));
  REQUIRE(codeSize > 0);
  GuardedBuffer code(codeSize);
  HIPRTC_CHECK(hiprtcGetCode(program, code.data()));

  // A buffer that still has the data of its previous use.
  std::string reused(codeSize + strlen(kSecret) + 1, '\0');
  strcpy(&reused[0], kSecret);
  HIPRTC_CHECK(hiprtcGetCode(program, &reused[0]));

  const char* rdc[] = {"-fgpu-rdc"};
  HIPRTC_CHECK(hiprtcCompileProgram(program, 1, rdc));
  size_t bitcodeSize = 0;
  HIPRTC_CHECK(hiprtcGetBitcodeSize(program, &bitcodeSize));
  REQUIRE(bitcodeSize > 0);
  GuardedBuffer bitcode(bitcodeSize);
  HIPRTC_CHECK(hiprtcGetBitcode(program, bitcode.data()));

  HIPRTC_CHECK(hiprtcDestroyProgram(&program));
}

/**
 * Test Description
 * ------------------------
 *  - hiprtcGetCode, hiprtcGetProgramLog and hiprtcGetBitcode write to a buffer of the
 *    application. With AMD_LOG_LEVEL=3 the trace of the call must print the address of that
 *    buffer and not read it as a string: a buffer of exactly the returned size, with no zero
 *    byte and followed by a page without access, does not crash the process, and the content
 *    of a buffer is not printed in the log.
 * Test source
 * ------------------------
 *  - unit/rtc/hiprtcLogOutputBuffer.cc
 * Test requirements
 * ------------------------
 *  - Linux
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hiprtc_LogLevel_OutputBufferNotRead) {
  hip::SpawnProc proc(getSelfExePath(), true, /*captureStderr=*/true);
  proc.setEnv("AMD_LOG_LEVEL", "3");

  const int result = proc.run("Unit_hiprtc_LogLevel_OutputBufferNotRead_Probe");
  const std::string output = proc.getOutput();

  // 128 + signal number when the child process is killed by a signal.
  REQUIRE(result == 0);
  // The calls are traced, so the log is on in the child process.
  REQUIRE(output.find("hiprtcGetCode (") != std::string::npos);
  REQUIRE(output.find("hiprtcGetProgramLog (") != std::string::npos);
  REQUIRE(output.find("hiprtcGetBitcode (") != std::string::npos);
  REQUIRE(output.find(kSecret) == std::string::npos);
  REQUIRE(output.find("AAAAAAAA") == std::string::npos);
}

/**
 * End doxygen group hiprtcGetCode.
 * @}
 */
