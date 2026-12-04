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

#include <hsa.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <sys/types.h>

namespace code_object_e2e {

constexpr uint32_t message_magic = 0x524f4341;
constexpr size_t uri_capacity = 1024;

struct ExpectedObject {
  uint64_t executable;
  uint64_t load_base;
  uint64_t load_size;
  int64_t load_delta;
  uint64_t elf_addr;
  uint64_t elf_size;
  uint32_t gpu_id;
  bool memory;
  bool embedded;
  char uri[uri_capacity];
};

struct TargetMessage {
  uint32_t magic;
  uint32_t count;
  ExpectedObject objects[2];
  uint32_t wrapper_loads;
  uint32_t wrapper_unloads;
  char hsa_path[PATH_MAX];
};

struct TargetProcess {
  pid_t pid;
  int output;
  int control;
};

enum class TargetMode { basic, disabled, churn, embedded, shutdown, ven_loader, wrapper };

bool WriteFull(int fd, const void* data, size_t size);
bool ReadFull(int fd, void* data, size_t size);
const std::string& FixturePath();
std::vector<uint8_t> ReadFixture();
std::string LoadedHsaPath();
TargetProcess StartTarget(TargetMode mode);
void FinishTarget(const TargetProcess& target);

}  // namespace code_object_e2e

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_E2E_TEST_HPP_
