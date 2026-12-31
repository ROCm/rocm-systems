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

#pragma once

// Function-based ROCTx front-end for host range replay.
//
// Hooks libroctx's 4th API table (roctxRangeReplayApiTable_t) registered via rocprofiler-register:
//  - roctxRangePushAReplayable_fn: forwards to the underlying ROCTx marker push, opens a host
//    range-replay range with range_name = message and range_id = hash_range_name(message) when a
//    RANGE_REPLAY context is active and the caller came through roctxRangePushAReplayable (non-null
//    jmpbuf), and returns host_jmp_target() in *jmpbuf so roctx_stub.S tail-calls __sigsetjmp.
//  - roctxRangePopReplayable_fn: forwards nested/non-replayed pops to the underlying ROCTx marker
//    pop; when popping the replayed range itself, drives end_range() and populates *jmpbuf / *pass
//    so roctxRangePop executes siglongjmp back to roctxRangePushA without popping the marker stack
//    prematurely.
//  - roctxTrackHostMemory_fn: forwards to rocprofiler_range_replay_host_track_memory().

#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"

#include <rocprofiler-sdk-roctx/api_trace.h>
#include <rocprofiler-sdk/experimental/range_replay.h>

#include <cstdint>

namespace rocprofiler
{
namespace range_replay
{
// Deterministic 64-bit FNV-1a hash of an ROCTx range message, used as range_id for ranges opened
// through roctxRangePushA. Returns 0 when name is nullptr.
uint64_t
hash_range_name(const char* name);

// Shared helpers implemented in api.cpp for closing a range and advancing/finishing host replay.
void
close_range(range_context_t&                  ctx,
            rocprofiler_range_replay_status_t status,
            uint64_t                          divergence_count);

int64_t
end_range();

// Table lifecycle hooks called from registration.cpp when libroctx registers its 4th table.
void
restore_roctx_table(roctxRangeReplayApiTable_t* orig, uint64_t tbl_instance);

void
copy_roctx_table(roctxRangeReplayApiTable_t* orig, uint64_t tbl_instance);

void
update_roctx_table(roctxRangeReplayApiTable_t* orig);
}  // namespace range_replay
}  // namespace rocprofiler
