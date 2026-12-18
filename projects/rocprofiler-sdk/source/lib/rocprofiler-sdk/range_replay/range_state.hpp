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

// Open-range state for range replay (see experimental/range_replay.h).
//
// A range is thread-scoped: rocprofiler_range_replay_begin() opens one on the calling thread and
// rocprofiler_range_replay_end() closes it. While it is open, WriteInterceptor hands every
// submission from that thread to note_submission(), which counts its dispatches. Nothing is
// recorded: the extra passes of a host-replay range re-run the application's own code via
// siglongjmp (see host_replay.hpp), so the SDK never holds packets to re-submit.
//
// The eligibility bookkeeping is deliberately GPU-free and lives in range_record_t so it can be
// unit tested without HSA.
//
// Declining is never fatal. The application's own execution of the range -- pass 0 -- is forwarded
// unmodified in every case; a decline only means the SDK will not run extra passes.

#include "lib/rocprofiler-sdk/hsa/replay_window.hpp"
#include "lib/rocprofiler-sdk/hsa/rocprofiler_packet.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/local_context.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_snapshot.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_tracker.hpp"
#include "lib/rocprofiler-sdk/range_replay/digest.hpp"
#include "lib/rocprofiler-sdk/range_replay/replay_callbacks.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <rocprofiler-sdk/fwd.h>

#include <hsa/hsa.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace rocprofiler
{
namespace hsa
{
class Queue;
}  // namespace hsa

namespace range_replay
{
// GPU-free record of one open range: what it recorded and whether it is still replayable.
class range_record_t
{
public:
    range_record_t() = default;
    explicit range_record_t(uint64_t range_id)
    : m_range_id{range_id}
    {}

    uint64_t range_id() const { return m_range_id; }

    // Dispatches seen while the range was open and still eligible. This is what the range reports
    // to the tool. Counting stops at a decline, so for a range declined partway through this is a
    // lower bound on the dispatches the range actually contained.
    size_t observed_dispatch_count() const { return m_observed; }

    // The recorded decline reason, or ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED when the range has
    // not been declined. "REPLAYED" is the neutral value here: a range that is still eligible when
    // it closes and then runs at least one extra pass reports exactly that status to the tool.
    rocprofiler_range_replay_status_t status() const { return m_status; }
    bool                              eligible() const;

    // Record a decline. First reason wins: later observations cannot mask the original cause, and a
    // declined range stops counting.
    void decline(rocprofiler_range_replay_status_t reason);

    // Count dispatches. No-op once declined.
    void count_dispatches(size_t count);

private:
    uint64_t                          m_range_id = 0;
    rocprofiler_range_replay_status_t m_status   = ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;
    size_t                            m_observed = 0;
};

// Cross-thread decline channel. Other threads (a foreign dispatch, an async copy) observe that a
// range's isolation assumption is broken, but only the owning thread may touch range_record_t. They
// publish the reason here instead; the owner folds it in when it next records and at close.
// ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED (0) means "nothing published".
struct external_decline_t
{
    std::atomic<uint32_t> reason = {ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED};
    // Device writes from the range's own thread (or attributed RCCL proxy/helper threads). They
    // are part of the program a host range re-executes, so they are not a decline on their own.
    // finish_pass snapshots this around the tool callbacks: a copy those callbacks submit runs
    // after the pass fence, and the compute queue barrier does not wait for it.
    std::atomic<uint64_t> owning_device_writes = {0};
    // RCCL collective attribution for host range replay:
    //  - rccl_api_depth > 0 while the range-owning thread is inside a wrapped RCCL API call
    //    (e.g. ncclAllReduce / ncclGroupEnd spawning asyncJobLaunch helper threads).
    //  - rccl_seen becomes true once the owning thread invokes an RCCL API call or submits an
    //    RCCL device kernel during this range, allowing RCCL's internal proxy/service threads to
    //    progress collectives without falsely tripping CONCURRENT_DISPATCH / MEMORY_COPY_IN_RANGE.
    //  - pass_zero tracks whether the range is still on pass 0 so helper-thread dispatches are
    //    counted once and folded into range_record_t.
    std::atomic<uint32_t> rccl_api_depth        = {0};
    std::atomic<bool>     rccl_seen             = {false};
    std::atomic<bool>     pass_zero             = {true};
    std::atomic<uint64_t> attributed_dispatches = {0};
    std::atomic<uint64_t> attributed_agent_id   = {0};
};

// Device state of one GPU agent captured when a host-replay range opens.
struct host_agent_state_t
{
    hsa_agent_t                                hsa_agent = {.handle = 0};
    rocprofiler_agent_id_t                     agent_id  = {.handle = 0};
    kernel_replay::memory_snapshot::snapshot_t snapshot  = {};
    // Base, size and lifetime of each entry allocation. Reusing a freed address is not unchanged.
    kernel_replay::memory_tracker::tracked_map_t tracked              = {};
    kernel_replay::memory_tracker::tracked_map_t tracked_fine_grained = {};
    digest::region_digests_t                     exit_digests         = {};
};

// Host memory the application registered with rocprofiler_range_replay_host_track_memory.
struct host_region_t
{
    void*                ptr         = nullptr;
    std::vector<uint8_t> saved       = {};
    uint64_t             exit_digest = 0;
};

namespace host
{
// How long a host replay fence waits, over all its queues and agents, before the range declines:
// ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS, read once, or the drain budget.
std::chrono::milliseconds
fence_timeout();
}  // namespace host

struct host_range_state_t
{
    bool     enabled = false;
    uint64_t pass    = 0;  // pass the application is executing: 0 is its own run

    bool                            snapshot_taken        = false;
    std::vector<host_agent_state_t> agents                = {};
    std::vector<host_region_t>      regions               = {};
    uint64_t                        code_object_watermark = 0;
    bool                            exit_digests_taken    = false;

    // How long one fence, over all its queues and agents, waits for GPU work before the range
    // declines. Always host::fence_timeout() in production; a field so that a test can reach the
    // timeout in milliseconds.
    std::chrono::milliseconds fence_budget = host::fence_timeout();

    // Carries the PASS callback context from the PHASE_ENTER raised just before a siglongjmp to the
    // PHASE_EXIT raised when that pass reaches end() again.
    pass_context_state_t pass_state = {};

    // The local-context override must outlive the jumps between passes, so it is heap-owned here
    // rather than scoped to one call frame. Released when the range closes.
    std::shared_ptr<kernel_replay::scoped_local_context_control> local_context = {};
};

// The live, HSA-facing half of an open range: the record, the agent of its first dispatch, the plan
// the tool supplied at CONFIG, and the host-replay state.
struct range_context_t
{
    range_record_t         record   = {};
    rocprofiler_agent_id_t agent_id = {.handle = 0};

    std::shared_ptr<external_decline_t> external = {};

    // What the tool asked for at CONFIG, and the contexts this range's PASS/CLOSE callbacks go to.
    range_plan_t plan = {};

    // Thread and correlation identity captured at begin() so PASS and CLOSE callbacks carry the
    // same provenance the CONFIG callback did.
    uint64_t thread_id        = 0;
    uint64_t internal_corr_id = 0;
    uint64_t ancestor_corr_id = 0;

    host_range_state_t host = {};
};

// Staged thread-local sigjmp_buf behind rocprofiler_range_replay_host_jmpbuf(). host_jmpbuf() arms
// it; take_host_jmp_armed() consumes the arming and promotes the staged target only without an open
// range, so a rejected nested begin cannot replace the active range's target.
void*
host_jmpbuf();

bool
take_host_jmp_armed();

// The buffer itself, without arming. Only a valid siglongjmp target for a range whose begin()
// consumed an arming.
void*
host_jmp_target();

// Host regions registered while no range was open on this thread, consumed by the next begin().
struct pending_host_region_t
{
    void*  ptr  = nullptr;
    size_t size = 0;
};

void
add_pending_host_region(void* ptr, size_t size);

std::vector<pending_host_region_t>
take_pending_host_regions();

// Mark the calling thread's open range as host replay. Only then does its registry entry match
// foreign dispatches and device writes from other threads; device writes from the owning thread are
// part of the re-executed program and are only counted.
void
set_host_mode(range_context_t& ctx);

// Id of the most recently loaded code object (0 when none is loaded).
uint64_t
newest_code_object_id();

// Publish a decline reason from a thread that does not own the range.
void
publish_external_decline(external_decline_t& channel, rocprofiler_range_replay_status_t reason);

// Fold any externally published decline into the record. Called by the owning thread.
void
fold_external_decline(range_context_t& ctx);

// True while any thread in the process has a range open. Read on the dispatch path before any
// locking, so a run with no open range pays one relaxed atomic load.
bool
any_range_open();

// This thread's open range, or nullptr.
range_context_t*
current_range();

// Open a range on the calling thread. Fails if one is already open.
bool
open_range(uint64_t range_id);

// Detach the thread's range at close, unregistering it first so no further cross-thread declines
// can be published, then folding in whatever was published already. Returns false when no range was
// open.
bool
take_range(range_context_t& out);

// Called from the queue path for every submission made by a thread with an open range. Counts the
// submission's dispatches. A host-replay range counts only the application's own execution (pass
// 0): the re-executed passes submit the same work again.
void
note_submission(const hsa::Queue&              queue,
                const hsa::rocprofiler_packet* packets,
                size_t                         packet_count);

// Called from the queue path independently of this thread's own range: a dispatch from another
// thread breaks the isolation of every open host-replay range unless it is attributed to an
// internal RCCL proxy/helper thread progressing a collective on behalf of an open RCCL range.
void
note_foreign_dispatch(uint64_t agent_key, bool rccl_attributed = false, size_t dispatch_count = 0);

// Pure classifiers for RCCL device kernels and RCCL internal proxy/service pthread names.
bool
is_rccl_kernel_name(std::string_view name);

bool
is_rccl_thread_name(std::string_view name);

bool
is_rccl_internal_thread();

// Marks an active RCCL API call on the calling thread's open host range so helper threads spawned
// inside ncclGroupEnd() / collective launches and RCCL background proxy threads are attributed to
// the range rather than causing false CONCURRENT_DISPATCH / MEMORY_COPY_IN_RANGE declines.
void
enter_rccl_api_scope();

void
exit_rccl_api_scope();

struct scoped_rccl_api_call
{
    scoped_rccl_api_call() { enter_rccl_api_scope(); }
    ~scoped_rccl_api_call() { exit_rccl_api_scope(); }

    scoped_rccl_api_call(const scoped_rccl_api_call&) = delete;
    scoped_rccl_api_call& operator=(const scoped_rccl_api_call&) = delete;
};

// Called from the async-copy path when a copy writes memory owned by a GPU agent. Every open
// host-replay range is declined by a copy from another thread; the range's own copies re-run with
// every pass, so they are only counted.
void
note_device_write(uint64_t agent_key);

// Called when a code object is about to be unloaded. Every open host-replay range is declined,
// because its snapshot holds executable globals whose addresses an unload invalidates.
void
note_code_object_unload();
}  // namespace range_replay
}  // namespace rocprofiler
