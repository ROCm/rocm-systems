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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// The C half of the range-replay ABI test, mirroring
// kernel_replay/tests/replay_abi_c.c. See that file for why a C translation unit exists at
// all: the public headers are consumed by C tools, but nothing else in the tree compiles
// them as C, so a C++-only construct reaching one would go unnoticed until a downstream
// tool failed to build. Compiling this file is that check, and the offsets it reports let
// the C++ side confirm both languages derive the same layout from the same header.

// sigsetjmp and sigjmp_buf are POSIX, not ISO C; the host-begin macro documents that its callers
// need them.
#if !defined(_POSIX_C_SOURCE)
#    define _POSIX_C_SOURCE 200809L
#endif

#include <rocprofiler-sdk-roctx/api_trace.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <rocprofiler-sdk/experimental/range_replay.h>

#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>

typedef struct rocprofiler_callback_tracing_range_replay_data_t range_data_c_t;
typedef struct roctxRangeReplayApiTable_t                       roctx_rr_table_c_t;

size_t
rocprofiler_test_c_range_record_size(void)
{
    return sizeof(range_data_c_t);
}

size_t
rocprofiler_test_c_range_record_align(void)
{
    return _Alignof(range_data_c_t);
}

size_t
rocprofiler_test_c_range_offset_size(void)
{
    return offsetof(range_data_c_t, size);
}

size_t
rocprofiler_test_c_range_offset_range_id(void)
{
    return offsetof(range_data_c_t, range_id);
}

size_t
rocprofiler_test_c_range_offset_pass_count_cb(void)
{
    return offsetof(range_data_c_t, pass_count_cb);
}

size_t
rocprofiler_test_c_range_offset_replay_continue_cb(void)
{
    return offsetof(range_data_c_t, replay_continue_cb);
}

size_t
rocprofiler_test_c_range_offset_current_pass(void)
{
    return offsetof(range_data_c_t, current_pass);
}

size_t
rocprofiler_test_c_range_offset_total_passes(void)
{
    return offsetof(range_data_c_t, total_passes);
}

size_t
rocprofiler_test_c_range_offset_local_start_context(void)
{
    return offsetof(range_data_c_t, replay_local_start_context_cb);
}

size_t
rocprofiler_test_c_range_offset_local_stop_context(void)
{
    return offsetof(range_data_c_t, replay_local_stop_context_cb);
}

size_t
rocprofiler_test_c_range_offset_agent_id(void)
{
    return offsetof(range_data_c_t, agent_id);
}

size_t
rocprofiler_test_c_range_offset_dispatch_count(void)
{
    return offsetof(range_data_c_t, dispatch_count);
}

size_t
rocprofiler_test_c_range_offset_status(void)
{
    return offsetof(range_data_c_t, status);
}

size_t
rocprofiler_test_c_range_offset_divergence_count(void)
{
    return offsetof(range_data_c_t, divergence_count);
}

size_t
rocprofiler_test_c_range_offset_range_name(void)
{
    return offsetof(range_data_c_t, range_name);
}

size_t
rocprofiler_test_c_roctx_rr_table_size(void)
{
    return sizeof(roctx_rr_table_c_t);
}

size_t
rocprofiler_test_c_roctx_rr_table_align(void)
{
    return _Alignof(roctx_rr_table_c_t);
}

size_t
rocprofiler_test_c_roctx_rr_offset_size(void)
{
    return offsetof(roctx_rr_table_c_t, size);
}

size_t
rocprofiler_test_c_roctx_rr_offset_push(void)
{
    return offsetof(roctx_rr_table_c_t, roctxRangePushAReplayable_fn);
}

size_t
rocprofiler_test_c_roctx_rr_offset_pop(void)
{
    return offsetof(roctx_rr_table_c_t, roctxRangePopReplayable_fn);
}

size_t
rocprofiler_test_c_roctx_rr_offset_track_host_memory(void)
{
    return offsetof(roctx_rr_table_c_t, roctxTrackHostMemory_fn);
}

int
rocprofiler_test_c_roctx_rr_version_major(void)
{
    return ROCTX_RANGE_REPLAY_API_TABLE_VERSION_MAJOR;
}

int
rocprofiler_test_c_roctx_rr_version_step(void)
{
    return ROCTX_RANGE_REPLAY_API_TABLE_VERSION_STEP;
}

#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)
// The host-begin macro has to compile as a C statement: ISO C only allows sigsetjmp in a few
// syntactic positions, and a macro that put it anywhere else would compile but be undefined
// behaviour. Never called (the test does not link the SDK), and static inline so it is not
// emitted; it exists for the compiler to check the expansion.
static inline __attribute__((unused)) rocprofiler_status_t
rocprofiler_test_c_range_host_begin_compiles(uint64_t range_id)
{
    rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
    ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(range_id, status);
    return status;
}
#endif

// Verify the roctx function-based range replay declarations compile cleanly as strict ISO C11.
static inline __attribute__((unused)) int
rocprofiler_test_c_roctx_range_replay_compiles(void* ptr, size_t size)
{
    roctxTrackHostMemory(ptr, size);
    int level = roctxRangePushA("c11-check");
    (void) roctxRangePop();
    return level;
}

static void
rocprofiler_test_c_range_body(uint64_t pass, void* user_data)
{
    *(uint64_t*) user_data += pass;
}

// The host_run entry point and its body type, as a C caller writes them. Not emitted, like the
// host-begin check above.
static inline __attribute__((unused)) rocprofiler_status_t
rocprofiler_test_c_range_host_run_compiles(uint64_t range_id)
{
    uint64_t                        sum  = 0;
    rocprofiler_range_replay_body_t body = rocprofiler_test_c_range_body;
    return rocprofiler_range_replay_host_run(range_id, body, &sum);
}

// Enum values as C sees them. An enum whose underlying type differs between the languages would
// show up as a mismatch here rather than as a wrong branch taken at runtime in a tool.
int
rocprofiler_test_c_range_operation_last(void)
{
    return (int) ROCPROFILER_RANGE_REPLAY_LAST;
}

int
rocprofiler_test_c_range_status_last(void)
{
    return (int) ROCPROFILER_RANGE_REPLAY_STATUS_LAST;
}

int
rocprofiler_test_c_range_tracing_kind(void)
{
    return (int) ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY;
}

// The C compiler's view of the status enum's size. The SDK writes `status` as a member of the
// record, so a language disagreement about the enum's underlying type shifts every field after it.
size_t
rocprofiler_test_c_range_status_enum_size(void)
{
    return sizeof(rocprofiler_range_replay_status_t);
}

// Fill a CLOSE record the way the SDK does, from C, so the C++ side can verify it reads back the
// same values through its own view of the struct.
void
rocprofiler_test_c_range_fill_close(void*    record,
                                    uint64_t range_id,
                                    uint64_t dispatch_count,
                                    int      status,
                                    uint64_t divergence_count)
{
    range_data_c_t* rec = (range_data_c_t*) record;

    rec->size             = sizeof(range_data_c_t);
    rec->range_id         = range_id;
    rec->dispatch_count   = dispatch_count;
    rec->status           = (rocprofiler_range_replay_status_t) status;
    rec->divergence_count = divergence_count;
}
