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

#include "lib/rocprofiler-sdk/range_replay/roctx_replay.hpp"

#include "lib/common/logging.hpp"
#include "lib/common/static_object.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_interposition.hpp"
#include "lib/rocprofiler-sdk/range_replay/host_replay.hpp"
#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"
#include "lib/rocprofiler-sdk/range_replay/replay_callbacks.hpp"

#include <rocprofiler-sdk-roctx/api_trace.h>
#include <rocprofiler-sdk/experimental/range_replay.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace rocprofiler
{
namespace range_replay
{
namespace
{
roctxRangeReplayApiTable_t*
saved_roctx_table()
{
    static auto*& _v = common::static_object<roctxRangeReplayApiTable_t>::construct(
        common::init_public_api_struct(roctxRangeReplayApiTable_t{}));
    return _v;
}

// Per-thread state for a range opened through roctxRangePushAReplayable. Keeping track of how many
// nested roctx ranges are currently open inside the replayed range ensures that nested pops forward
// to the normal marker path while the pop that closes the replayed range itself drives end_range()
// and defers the underlying marker pop until after the final pass.
thread_local bool tl_roctx_replay_active = false;
thread_local int  tl_roctx_replay_level  = -1;
thread_local int  tl_roctx_nested_depth  = 0;

int
roctx_push_replayable(const char* message, void** jmpbuf)
{
    if(jmpbuf != nullptr) *jmpbuf = nullptr;

    auto*     saved = saved_roctx_table();
    const int level = (saved != nullptr && saved->roctxRangePushAReplayable_fn != nullptr)
                          ? saved->roctxRangePushAReplayable_fn(message, nullptr)
                          : 0;

    if(tl_roctx_replay_active)
    {
        ++tl_roctx_nested_depth;
        return level;
    }

    // Callers built against an older roctx.h or with ROCTX_DISABLE_RANGE_REPLAY pass jmpbuf ==
    // nullptr because their call site is not annotated returns_twice. Never replay them.
    if(jmpbuf == nullptr) return level;

    if(!has_active_range_replay_contexts() || current_range() != nullptr) return level;

    const auto range_id = hash_range_name(message);
    if(!open_range(range_id)) return level;

    auto*       ctx     = current_range();
    const auto* corr_id = ::rocprofiler::context::get_latest_correlation_id();
    ctx->thread_id = (corr_id != nullptr) ? corr_id->thread_idx : ::rocprofiler::common::get_tid();
    ctx->internal_corr_id = (corr_id != nullptr) ? corr_id->internal : 0;
    ctx->ancestor_corr_id = (corr_id != nullptr) ? corr_id->ancestor : 0;

    ctx->plan = execute_config_callback(
        range_id, message, ctx->thread_id, ctx->internal_corr_id, ctx->ancestor_corr_id);

    // Tool opted out of replaying this range: close it immediately without consuming pending host
    // memory registrations and without preventing inner roctx ranges from being replayed. When
    // peer_sync_cb is set on an MPI job, keep the range open until roctxRangePop() so this rank
    // still meets its peers at the pass-0 PASS_END collective instead of leaving them deadlocked.
    if(!ctx->plan.replay_requested)
    {
        if(!uses_peer_sync(ctx->plan))
        {
            auto taken = range_context_t{};
            if(take_range(taken))
                close_range(taken, ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT, 0);
            return level;
        }
        tl_roctx_replay_active = true;
        tl_roctx_replay_level  = level;
        tl_roctx_nested_depth  = 0;
        return level;
    }

    auto pending_regions = take_pending_host_regions();

    if(::rocprofiler::hsa::queue_interposition::supports_queue_interposition())
    {
        static std::atomic<bool> _warned{false};
        if(!_warned.exchange(true, std::memory_order_relaxed))
            ROCP_WARNING << "range replay: not supported with queue interposition enabled; ranges "
                            "will be declined";
        ctx->record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_UNSUPPORTED_QUEUE_PATH);
    }

    if(ctx->record.eligible()) host::enter_range(*ctx, std::move(pending_regions));

    tl_roctx_replay_active = true;
    tl_roctx_replay_level  = level;
    tl_roctx_nested_depth  = 0;

    if(ctx->record.eligible() && ctx->host.enabled)
    {
        // Clear any stale macro arming without swapping away the active buffer.
        (void) take_host_jmp_armed();
        *jmpbuf = host_jmp_target();
    }

    return level;
}

int
roctx_pop_replayable(void** jmpbuf, int* pass)
{
    if(jmpbuf != nullptr) *jmpbuf = nullptr;
    if(pass != nullptr) *pass = 0;

    auto* saved         = saved_roctx_table();
    auto  call_orig_pop = [&]() -> int {
        return (saved != nullptr && saved->roctxRangePopReplayable_fn != nullptr)
                    ? saved->roctxRangePopReplayable_fn(nullptr, nullptr)
                    : -1;
    };

    if(!tl_roctx_replay_active) return call_orig_pop();

    if(tl_roctx_nested_depth > 0)
    {
        --tl_roctx_nested_depth;
        return call_orig_pop();
    }

    const auto next = end_range();
    if(next > 0 && jmpbuf != nullptr && pass != nullptr)
    {
        // Another pass will run: leave the underlying marker push open on the stack so nesting
        // levels and marker::range's stack remain balanced across passes.
        *jmpbuf = host_jmp_target();
        *pass   = static_cast<int>(std::min<int64_t>(next, INT_MAX));
        return tl_roctx_replay_level;
    }

    tl_roctx_replay_active = false;
    tl_roctx_replay_level  = -1;
    tl_roctx_nested_depth  = 0;
    return call_orig_pop();
}

void
roctx_track_host_memory(void* ptr, size_t size)
{
    (void) rocprofiler_range_replay_host_track_memory(ptr, static_cast<uint64_t>(size));
}
}  // namespace

uint64_t
hash_range_name(const char* name)
{
    if(name == nullptr) return 0;

    constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime       = 1099511628211ULL;

    uint64_t hash = kFnvOffsetBasis;
    for(const auto* p = reinterpret_cast<const unsigned char*>(name); *p != 0; ++p)
    {
        hash ^= static_cast<uint64_t>(*p);
        hash *= kFnvPrime;
    }
    return hash;
}

void
restore_roctx_table(roctxRangeReplayApiTable_t* orig, uint64_t /*tbl_instance*/)
{
    auto* saved = saved_roctx_table();
    if(orig == nullptr || saved == nullptr) return;

    if(offsetof(roctxRangeReplayApiTable_t, roctxRangePushAReplayable_fn) < orig->size &&
       saved->roctxRangePushAReplayable_fn != nullptr)
        orig->roctxRangePushAReplayable_fn = saved->roctxRangePushAReplayable_fn;

    if(offsetof(roctxRangeReplayApiTable_t, roctxRangePopReplayable_fn) < orig->size &&
       saved->roctxRangePopReplayable_fn != nullptr)
        orig->roctxRangePopReplayable_fn = saved->roctxRangePopReplayable_fn;

    if(offsetof(roctxRangeReplayApiTable_t, roctxTrackHostMemory_fn) < orig->size &&
       saved->roctxTrackHostMemory_fn != nullptr)
        orig->roctxTrackHostMemory_fn = saved->roctxTrackHostMemory_fn;
}

void
copy_roctx_table(roctxRangeReplayApiTable_t* orig, uint64_t /*tbl_instance*/)
{
    auto* saved = saved_roctx_table();
    if(orig == nullptr || saved == nullptr) return;

    if(offsetof(roctxRangeReplayApiTable_t, roctxRangePushAReplayable_fn) < orig->size &&
       saved->roctxRangePushAReplayable_fn == nullptr)
        saved->roctxRangePushAReplayable_fn = orig->roctxRangePushAReplayable_fn;

    if(offsetof(roctxRangeReplayApiTable_t, roctxRangePopReplayable_fn) < orig->size &&
       saved->roctxRangePopReplayable_fn == nullptr)
        saved->roctxRangePopReplayable_fn = orig->roctxRangePopReplayable_fn;

    if(offsetof(roctxRangeReplayApiTable_t, roctxTrackHostMemory_fn) < orig->size &&
       saved->roctxTrackHostMemory_fn == nullptr)
        saved->roctxTrackHostMemory_fn = orig->roctxTrackHostMemory_fn;
}

void
update_roctx_table(roctxRangeReplayApiTable_t* orig)
{
    if(orig == nullptr) return;
    if(!has_registered_range_replay_context()) return;

    if(offsetof(roctxRangeReplayApiTable_t, roctxRangePushAReplayable_fn) < orig->size &&
       orig->roctxRangePushAReplayable_fn != nullptr)
        orig->roctxRangePushAReplayable_fn = &roctx_push_replayable;

    if(offsetof(roctxRangeReplayApiTable_t, roctxRangePopReplayable_fn) < orig->size &&
       orig->roctxRangePopReplayable_fn != nullptr)
        orig->roctxRangePopReplayable_fn = &roctx_pop_replayable;

    if(offsetof(roctxRangeReplayApiTable_t, roctxTrackHostMemory_fn) < orig->size &&
       orig->roctxTrackHostMemory_fn != nullptr)
        orig->roctxTrackHostMemory_fn = &roctx_track_host_memory;
}
}  // namespace range_replay
}  // namespace rocprofiler
