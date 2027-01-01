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

#pragma once

#include "lib/rocprofiler-sdk/hsa/rocprofiler_packet.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_snapshot.hpp"
#include "lib/rocprofiler-sdk/tracing/fwd.hpp"

#include <rocprofiler-sdk/experimental/kernel_replay.h>
#include <rocprofiler-sdk/fwd.h>

#include <cstdint>
#include <optional>

namespace rocprofiler
{
namespace hsa
{
class Queue;
}
namespace kernel_replay
{
struct replay_plan_t
{
    bool                    replay_requested = false;
    uint64_t                total_passes     = 1;
    bool                    indefinite       = false;
    rocprofiler_user_data_t user_data        = {.value = 0};

    rocprofiler_callback_tracing_kernel_replay_data_t config_data = {};
    tracing::callback_context_data_vec_t              config_contexts{};
    tracing::external_correlation_id_map_t            external_correlation_ids{};

    // The application's packet, the template for a pass's replacement dispatch, and the dispatch it
    // describes (delivered to tools as app_dispatch).
    hsa::rocprofiler_packet              app_packet   = {};
    rocprofiler_kernel_replay_dispatch_t app_dispatch = {};

    uint64_t (*replay_pass_count)(rocprofiler_kernel_dispatch_info_t dispatch_info,
                                  rocprofiler_user_data_t            user_data) = nullptr;
    int (*replay_continue)(rocprofiler_kernel_dispatch_info_t dispatch_info,
                           uint64_t                           current_pass,
                           uint64_t                           total_passes,
                           rocprofiler_user_data_t            user_data)        = nullptr;

    // The options config_data.replay_options points to during CONFIG PHASE_ENTER.
    rocprofiler_kernel_replay_options_t options = {};

    // Where the snapshot may live, from the tool's replay_options.
    memory_snapshot::capture_mode snapshot_mode = memory_snapshot::capture_mode::automatic;
};

// Why the SDK cannot honor a tool's replay options, or nullptr when it can: an unknown flag, or a
// flag naming memory the SDK cannot keep a snapshot in yet.
const char*
options_rejection(const rocprofiler_kernel_replay_options_t* options);

// The snapshot's capture mode for a tool's replay options, or nullopt when the SDK cannot honor
// them.
std::optional<memory_snapshot::capture_mode>
capture_mode_for(const rocprofiler_kernel_replay_options_t* options);

// Per-pass callback context state. Populated during PASS PHASE_ENTER and reused for PASS
// PHASE_EXIT so the exit record carries the same thread id, correlation ids, operation, and
// tool-written user_data captured at enter (the exit callback derives these from the record
// stored during enter).
struct pass_context_state_t
{
    tracing::callback_context_data_vec_t   contexts{};
    tracing::external_correlation_id_map_t external_correlation_ids{};

    // Per-pass replay_continue. Seeded from replay_plan_t::replay_continue at PASS PHASE_ENTER; the
    // tool may reassign it from its PASS PHASE_EXIT callback and it drives only this pass's
    // continue decision -- the next pass re-seeds from the config default. Mirrors the per-pass
    // scoping of user_data.
    rocprofiler_kernel_replay_continue_cb_t replay_continue = nullptr;

    // Pass-scoped user_data delivered to replay_continue: the value this pass's PASS PHASE_EXIT
    // left (see should_continue_replay), not the sequence-wide CONFIG value.
    rocprofiler_user_data_t user_data = {.value = 0};

    // The packet this pass submits instead of the application's, set by the tool through
    // replay_set_dispatch during PASS PHASE_ENTER. Empty means the application's packet.
    std::optional<hsa::rocprofiler_packet> dispatch_override = std::nullopt;
};

// Set once when a tool configures a KERNEL_REPLAY callback-tracing service. Acts as a cheap
// process-global fast-path gate so has_active_replay_contexts() (and thus WriteInterceptor) does
// not walk the active-context list on every dispatch when replay is never used.
void
set_replay_service_configured(bool enabled);

bool
has_active_replay_contexts();

// True if any registered context already has a KERNEL_REPLAY service configured. Checked at
// configuration time to reject a second subscriber: the replay loop runs a single plan (pass count
// + user_data) per dispatch, so exactly one context may own replay process-wide.
bool
has_registered_replay_context();

// Atomically claim replay ownership for the process. Returns false if another context already holds
// it. Pairs with release_replay_service_claim() on any configuration path that fails after the
// claim succeeded, so a rejected configuration does not leave replay permanently owned.
bool
try_claim_replay_service();

void
release_replay_service_claim();

rocprofiler_kernel_dispatch_info_t
make_dispatch_info(const hsa::Queue&                           queue,
                   const rocprofiler_kernel_replay_dispatch_t& dispatch,
                   rocprofiler_dispatch_id_t                   dispatch_id);

replay_plan_t
execute_config_phase_enter(const hsa::Queue&              queue,
                           const hsa::rocprofiler_packet& pkt,
                           rocprofiler_thread_id_t        thr_id,
                           uint64_t                       internal_corr_id,
                           uint64_t                       ancestor_corr_id,
                           rocprofiler_dispatch_id_t      dispatch_id);

void
execute_config_phase_exit(const replay_plan_t&    plan,
                          rocprofiler_thread_id_t thr_id,
                          uint64_t                internal_corr_id,
                          uint64_t                ancestor_corr_id);

void
execute_pass_phase_enter(const replay_plan_t&    plan,
                         uint64_t                current_pass,
                         rocprofiler_thread_id_t thr_id,
                         uint64_t                internal_corr_id,
                         uint64_t                ancestor_corr_id,
                         pass_context_state_t&   out_pass_state);

void
execute_pass_phase_exit(const replay_plan_t&  plan,
                        uint64_t              current_pass,
                        pass_context_state_t& pass_state);

// Tool-facing callback (rocprofiler_callback_tracing_kernel_replay_data_t::replay_set_dispatch).
// Legal only while a PASS PHASE_ENTER callback runs; returns
// ROCPROFILER_STATUS_ERROR_CONTEXT_ERROR otherwise.
rocprofiler_status_t
replay_set_dispatch(const rocprofiler_kernel_replay_dispatch_t* dispatch);

bool
should_continue_replay(const replay_plan_t&        plan,
                       const pass_context_state_t& pass_state,
                       uint64_t                    current_pass,
                       bool                        is_final_pass);
}  // namespace kernel_replay
}  // namespace rocprofiler
