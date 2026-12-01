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

#ifndef ROCPROFILER_SDK_CODEOBJ_RCOT_H_
#define ROCPROFILER_SDK_CODEOBJ_RCOT_H_

#include <stdint.h>
#include <sys/types.h>

#if defined(__GNUC__)
#    define RCOT_API __attribute__((visibility("default")))
#else
#    define RCOT_API
#endif

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct rcot_session rcot_session_t;

#define RCOT_CODE_OBJECT_V1_SIZE 128u

/* A session is used by one thread at a time; independent sessions may be used concurrently. */
typedef struct rcot_code_object
{
    uint64_t    size;
    uint64_t    load_id;
    uint64_t    executable;
    uint64_t    load_base;
    uint64_t    load_size;
    int64_t     load_delta;
    uint64_t    elf_addr;
    uint64_t    elf_size;
    uint64_t    hash;
    uint32_t    gpu_id;
    uint16_t    context;
    uint16_t    flags;
    uint64_t    file_dev;
    uint64_t    file_inode;
    uint64_t    file_mtime_ns;
    uint32_t    marks;
    uint32_t    reserved;
    const char* uri;
    const void* elf;
} rcot_code_object_t;

/* The record, uri, and elf pointers are valid only during this callback.
 * The callback must not close or re-enter the session, including another snapshot or fetch. */
typedef void (*rcot_object_cb)(const rcot_code_object_t*, void* user);

enum
{
    RCOT_MARK_STATE    = 1u << 0,
    RCOT_MARK_NO_BYTES = 1u << 1
};

enum
{
    RCOT_FLAG_RAW_ISA   = 1u << 0,
    RCOT_FLAG_REWRITTEN = 1u << 1
};

enum
{
    RCOT_OK                = 0,
    RCOT_ERROR             = -1,
    RCOT_INVALID_ARGUMENT  = -2,
    RCOT_NOT_FOUND         = -3,
    RCOT_PERMISSION_DENIED = -4,
    RCOT_RETRY_LIMIT       = -5
};

RCOT_API int
rcot_open(pid_t pid, rcot_session_t** session);
/* Reader failures occur before any callback; RCOT_OK may call back zero times. */
RCOT_API int
rcot_snapshot(rcot_session_t* session, rcot_object_cb callback, void* user);

/* Consumes all fields except elf; uri is optional and larger trailing input fields are ignored.
 * Unreadable or mismatched bytes return RCOT_OK with RCOT_MARK_NO_BYTES and elf == NULL. */
RCOT_API int
rcot_fetch_bytes(rcot_session_t*           session,
                 const rcot_code_object_t* input,
                 rcot_object_cb            callback,
                 void*                     user);
/* Returns RCOT_INVALID_ARGUMENT for NULL. */
RCOT_API int
rcot_close(rcot_session_t* session);

/* Never NULL; valid until the next rcot call on this thread, initially empty. */
RCOT_API const char*
rcot_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
