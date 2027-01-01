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

#ifndef ROCM_CODEOBJ_RCMF_PROTOCOL_H_
#define ROCM_CODEOBJ_RCMF_PROTOCOL_H_

#include <stddef.h>
#include <stdint.h>

#define RCMF_WIRE_MAGIC 0x464d4352u
#define RCMF_WIRE_VERSION 1u

#define RCMF_WIRE_HELLO 1u
#define RCMF_WIRE_SNAPSHOT_BEGIN 2u
#define RCMF_WIRE_OBJECT 3u
#define RCMF_WIRE_SNAPSHOT_END 4u
#define RCMF_WIRE_UNLOAD 5u
#define RCMF_WIRE_ERROR 6u
#define RCMF_WIRE_GAP 7u

#define RCMF_WIRE_STATE_LIVE 1u
#define RCMF_WIRE_STATE_UNLOADED 2u

#define RCMF_WIRE_FLAG_RAW_ISA (1u << 0)
#define RCMF_WIRE_FLAG_REWRITTEN (1u << 1)
#define RCMF_WIRE_FLAG_NO_BYTES (1u << 2)
#define RCMF_WIRE_FLAG_URI_OMITTED (1u << 3)

#define RCMF_WIRE_GAP_ARCHIVE 1u
#define RCMF_WIRE_GAP_DELIVERY 2u
#define RCMF_WIRE_GAP_COLLISION 3u
#define RCMF_WIRE_GAP_URI 4u

#define RCMF_WIRE_MAX_ELF_SIZE (1024ull * 1024ull * 1024ull)
#define RCMF_WIRE_MAX_URI_SIZE (64ull * 1024ull)

typedef struct rcmf_wire_header {
  uint32_t magic;
  uint16_t version;
  uint16_t type;
  uint64_t sequence;
  uint32_t payload_size;
  uint32_t reserved;
} rcmf_wire_header;

typedef struct rcmf_wire_hello {
  uint64_t session_lo;
  uint64_t session_hi;
  uint32_t version;
  uint32_t flags;
} rcmf_wire_hello;

typedef struct rcmf_wire_watermark {
  uint64_t sequence;
  uint64_t archive_gap_count;
} rcmf_wire_watermark;

typedef struct rcmf_wire_unload {
  uint64_t load_id;
  uint64_t unload_ns;
} rcmf_wire_unload;

typedef struct rcmf_wire_gap {
  uint64_t archive_gap_count;
  uint32_t kind;
  uint32_t reserved;
} rcmf_wire_gap;

typedef struct rcmf_wire_object {
  uint64_t load_id;
  uint64_t executable;
  uint64_t load_base;
  uint64_t load_size;
  int64_t load_delta;
  uint64_t elf_size;
  uint64_t hash;
  uint64_t load_ns;
  uint64_t unload_ns;
  uint32_t gpu_id;
  uint16_t context;
  uint16_t flags;
  uint32_t state;
  uint32_t uri_size;
} rcmf_wire_object;

#if defined(__cplusplus)
#define RCMF_WIRE_STATIC_ASSERT static_assert
#else
#define RCMF_WIRE_STATIC_ASSERT _Static_assert
#endif

RCMF_WIRE_STATIC_ASSERT(sizeof(rcmf_wire_header) == 24,
                        "RCMF header must be 24 bytes");
RCMF_WIRE_STATIC_ASSERT(offsetof(rcmf_wire_header, sequence) == 8,
                        "RCMF sequence offset");
RCMF_WIRE_STATIC_ASSERT(offsetof(rcmf_wire_header, payload_size) == 16,
                        "RCMF payload size offset");
RCMF_WIRE_STATIC_ASSERT(offsetof(rcmf_wire_header, reserved) == 20,
                        "RCMF reserved offset");
RCMF_WIRE_STATIC_ASSERT(sizeof(rcmf_wire_hello) == 24,
                        "RCMF HELLO must be 24 bytes");
RCMF_WIRE_STATIC_ASSERT(sizeof(rcmf_wire_watermark) == 16,
                        "RCMF watermark must be 16 bytes");
RCMF_WIRE_STATIC_ASSERT(sizeof(rcmf_wire_unload) == 16,
                        "RCMF UNLOAD must be 16 bytes");
RCMF_WIRE_STATIC_ASSERT(sizeof(rcmf_wire_gap) == 16,
                        "RCMF GAP prefix must be 16 bytes");
RCMF_WIRE_STATIC_ASSERT(sizeof(rcmf_wire_object) == 88,
                        "RCMF OBJECT must be 88 bytes");

#undef RCMF_WIRE_STATIC_ASSERT

#endif
