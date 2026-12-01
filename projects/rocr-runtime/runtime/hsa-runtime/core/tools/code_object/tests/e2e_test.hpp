////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in the
//    documentation and/or other materials provided with the distribution.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_E2E_TEST_HPP_
#define HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_E2E_TEST_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <sys/types.h>

namespace code_object_e2e {

struct ExpectedObject {
  uint64_t executable = 0;
  uint64_t load_base = 0;
  uint64_t load_size = 0;
  int64_t load_delta = 0;
  uint64_t elf_size = 0;
  uint32_t gpu_id = 0;
  bool memory = false;
  char uri[1024] = {};
};

struct TargetMessage {
  uint32_t count = 0;
  ExpectedObject objects[2];
};

enum class TargetMode {
  live,
  archive,
  exit_after_attach,
  exit_before_attach,
  reinit,
  no_bytes_reinit
};

struct TargetProcess {
  ~TargetProcess();
  TargetProcess(const TargetProcess&) = delete;
  TargetProcess& operator=(const TargetProcess&) = delete;

  pid_t pid = -1;
  int output = -1;
  int control = -1;
};

TargetProcess StartTarget(TargetMode mode);
void FinishTarget(TargetProcess& target);
bool ReadFull(int fd, void* data, size_t size);
bool WriteFull(int fd, const void* data, size_t size);
bool ReadMessage(TargetProcess& target, TargetMessage& message);
void SendCommand(TargetProcess& target, char command);
std::vector<uint8_t> ReadFixture();

}  // namespace code_object_e2e

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_E2E_TEST_HPP_
