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

#ifndef ROCPROFILER_SDK_CODEOBJ_MEMFD_H_
#define ROCPROFILER_SDK_CODEOBJ_MEMFD_H_

#include <stdint.h>
#include <sys/types.h>

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(_WIN32)
#    define RCMF_PUBLIC_API
#else
#    define RCMF_PUBLIC_API __attribute__((visibility("default")))
#endif

#define RCMF_OBJECT_V1_SIZE 136u
#define RCMF_MAX_ELF_SIZE   (1024ull * 1024ull * 1024ull)
#define RCMF_MAX_URI_SIZE   (64ull * 1024ull)

#define RCMF_EVENT_OBJECT       3u
#define RCMF_EVENT_SNAPSHOT_END 4u
#define RCMF_EVENT_UNLOAD       5u
#define RCMF_EVENT_GAP          7u
#define RCMF_STATE_LIVE         1u
#define RCMF_STATE_UNLOADED     2u
#define RCMF_FLAG_RAW_ISA       (1u << 0)
#define RCMF_FLAG_REWRITTEN     (1u << 1)
#define RCMF_FLAG_NO_BYTES      (1u << 2)
#define RCMF_FLAG_URI_OMITTED   (1u << 3)

#define RCMF_GAP_ARCHIVE     1u
#define RCMF_GAP_DELIVERY    2u
#define RCMF_GAP_COLLISION   3u
#define RCMF_GAP_URI_OMITTED 4u

typedef enum rcmf_status_t
{
    RCMF_OK                = 0,
    RCMF_EOF               = 1,
    RCMF_TIMEOUT           = 2,
    RCMF_NOT_FOUND         = 3,
    RCMF_INVALID_ARGUMENT  = 4,
    RCMF_PERMISSION_DENIED = 5,
    RCMF_NO_BYTES          = 6,
    RCMF_ERROR             = 7
} rcmf_status_t;

typedef struct rcmf_session_t rcmf_session_t;

typedef struct rcmf_object_t
{
    uint64_t    size; /* input: at least RCMF_OBJECT_V1_SIZE */
    uint32_t    type;
    uint32_t    snapshot_complete;
    uint64_t    sequence; /* event sequence, or SNAPSHOT_END watermark */
    uint64_t    archive_gap_count;
    uint64_t    load_id;
    uint64_t    executable;
    uint64_t    load_base;
    uint64_t    load_size;
    int64_t     load_delta;
    uint64_t    elf_size;
    uint64_t    hash;
    uint64_t    load_ns;
    uint64_t    unload_ns;
    uint32_t    gpu_id;
    uint16_t    context;
    uint16_t    flags;
    uint32_t    state; /* OBJECT/UNLOAD state, or GAP kind */
    uint32_t    uri_size;
    int         memfd; /* borrowed until rcmf_close; dup for longer survival */
    uint32_t    reserved;
    const char* uri; /* valid until the next rcmf_read on this session */
} rcmf_object_t;

#if defined(__cplusplus)
static_assert(sizeof(rcmf_object_t) == RCMF_OBJECT_V1_SIZE, "RCMF v1 object size");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rcmf_object_t) == RCMF_OBJECT_V1_SIZE, "RCMF v1 object size");
#endif

/* Discover a live publisher for pid and complete HELLO. No snapshot record is consumed. */
RCMF_PUBLIC_API int
rcmf_open(pid_t pid, rcmf_session_t** out);

/* Reconnect an existing session to the same pinned publisher UUID and merge its archive. */
RCMF_PUBLIC_API int
rcmf_reconnect(rcmf_session_t* session);

/*
 * Return the next OBJECT, UNLOAD, SNAPSHOT_END or GAP event, or EOF.
 * timeout_ms is infinite when negative one and polls once when zero.
 * Sessions are single-threaded: do not call rcmf_read or rcmf_close concurrently.
 * NO_BYTES applies to OBJECT byte-fetch results: metadata has memfd=-1 and NO_BYTES set.
 * UNLOAD still returns RCMF_OK with metadata and memfd=-1.
 * Fatal protocol errors poison the session. Other errors return no event.
 */
RCMF_PUBLIC_API int
rcmf_read(rcmf_session_t* session, rcmf_object_t* out, int timeout_ms);

/* Close the socket and every fd owned by the session. NULL is ignored. */
RCMF_PUBLIC_API void
rcmf_close(rcmf_session_t* session);

/* Thread-local diagnostic, never NULL and valid until the next API call on this thread. */
RCMF_PUBLIC_API const char*
rcmf_last_error(void);

#if defined(__cplusplus)
}
#endif

#endif
