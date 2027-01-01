// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef ROCPROFILER_SDK_CODEOBJ_REGISTRY_H_
#define ROCPROFILER_SDK_CODEOBJ_REGISTRY_H_

#include <stdint.h>

/* ROCr will own the authoritative definition of this shared target-memory layout. */
struct amd_code_object_registry_entry_v1
{
    uint64_t load_id;
    uint64_t executable;
    uint64_t load_base;
    uint64_t load_size;
    int64_t  load_delta;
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

struct amd_code_object_registry_v1
{
    uint32_t magic;
    uint16_t version;
    uint16_t entry_size;
    uint64_t seq;
    uint64_t count;
    uint64_t capacity;
    uint64_t entries;
};

#define AMD_CODE_OBJECT_REGISTRY_MAGIC   0x524f4341u
#define AMD_CODE_OBJECT_REGISTRY_VERSION 1u

#ifdef __cplusplus
static_assert(sizeof(amd_code_object_registry_entry_v1) == 104, "unexpected registry entry ABI");
static_assert(sizeof(amd_code_object_registry_v1) == 40, "unexpected registry ABI");
#endif

#endif
