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

#ifndef HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_REGISTRY_H_
#define HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_REGISTRY_H_

#include <cstddef>
#include <cstdint>

struct amd_code_object_registry_entry_v1 {
  uint64_t load_id;
  uint64_t executable;
  uint64_t load_base;
  uint64_t load_size;
  int64_t load_delta;
  uint64_t elf_addr;
  uint64_t elf_size;
  uint64_t hash;
  uint32_t gpu_id;
  uint16_t context;
  uint16_t flags;
  uint64_t uri;
  uint64_t file_dev;
  uint64_t file_inode;
  uint64_t file_mtime_ns;
};

struct amd_code_object_registry_v1 {
  uint32_t magic;
  uint16_t version;
  uint16_t entry_size;
  uint64_t seq;
  uint64_t count;
  uint64_t capacity;
  uint64_t entries;
};

#define AMD_CODE_OBJECT_REGISTRY_MAGIC 0x524f4341u
#define AMD_CODE_OBJECT_REGISTRY_VERSION 1u

extern "C" {
extern amd_code_object_registry_v1 _amdgpu_code_object_registry;
}

static_assert(sizeof(amd_code_object_registry_entry_v1) == 104, "unexpected registry entry ABI");
static_assert(offsetof(amd_code_object_registry_entry_v1, uri) == 72,
              "unexpected registry entry ABI");
static_assert(sizeof(amd_code_object_registry_v1) == 40, "unexpected registry ABI");
static_assert(offsetof(amd_code_object_registry_v1, entries) == 32, "unexpected registry ABI");

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_REGISTRY_H_
