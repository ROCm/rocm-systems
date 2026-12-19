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

// Coordination logic for kernel replay of RCCL collective kernels.
//
// A multi-GPU RCCL collective (e.g., ncclGroupStart() + ncclAllReduce() across K GPUs +
// ncclGroupEnd()) launches one collective kernel per participating GPU. Replaying GPU 0
// synchronously inside WriteInterceptor before GPU 1's kernel is submitted deadlocks on the
// inter-GPU rendezvous. In addition, RCCL splits its device state across coarse-grained VRAM
// (devComm->conn.step, sendbuff/recvbuff) and fine-grained/uncached VRAM (sendDevMem->head,
// recvDevMem->tail, P2P channel ring buffers); restoring one without the other desynchronizes the
// ring protocol on subsequent passes.
//
// This module:
//   1. Identifies RCCL collective device kernels from their kernel symbol names.
//   2. Tracks communicator cliques created via ncclCommInitAll / ncclCommInitRank so that
//      multi-process (e.g. MPI+RCCL) collectives where peer ranks live outside this process
//      decline replay cleanly instead of deadlocking.
//   3. Coordinates thread-local ncclGroupStart/ncclGroupEnd scopes and negotiates an all-or-nothing
//      synchronized replay plan across all participating ranks in a collective batch.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace rocprofiler
{
namespace kernel_replay
{
namespace rccl_collective
{
struct collective_rank_plan_t
{
    bool     replay_requested = false;
    uint64_t total_passes     = 1;
    bool     indefinite       = false;
};

struct collective_plan_decision_t
{
    bool        can_replay     = false;
    uint64_t    agreed_passes  = 1;
    bool        indefinite     = false;
    const char* decline_reason = nullptr;
};

// Returns true when `kernel_name` (with or without the `.kd` descriptor suffix) names a RCCL
// collective / reduction device kernel.
bool
is_rccl_collective_kernel(std::string_view kernel_name);

// Communicator lifecycle hooks invoked from the RCCL API table wrapper.
void
register_comm_init_all(const void* const* comms, int ndev);

void
register_comm_init_rank(const void* comm,
                        int         nranks,
                        const void* unique_id_bytes,
                        size_t      unique_id_size);

void
unregister_comm(const void* comm);

// True if `comm` is registered and all of its ranks live in this process. Returns false for
// multi-process communicators (where peer ranks exist in other processes) or unknown handles.
bool
is_comm_process_local(const void* comm);

// True if any registered communicator spans more than one rank. Used as a deadlock guard for
// ungrouped standalone RCCL dispatches: when a multi-rank communicator is active outside a group
// scope, a single-rank synchronous replay could block waiting for a peer on another host thread or
// process.
bool
has_multi_rank_communicator();

// Pure plan negotiation across all ranks captured in a collective batch. Enforces all-or-nothing
// replay and computes the synchronized pass count so every rank executes the exact same number of
// passes.
collective_plan_decision_t
decide_collective_plan(const std::vector<collective_rank_plan_t>& ranks, bool process_local);

// Flush callback installed by hsa::queue so on_group_end() can trigger multi-agent collective
// replay without creating a link-time dependency from kernel_replay on hsa::queue.
using group_flush_fn_t = void (*)(bool process_local);

void
register_group_flush_callback(group_flush_fn_t fn);

// Group-scope hooks invoked from the RCCL API table wrapper on the calling host thread.
void
on_group_start();

void
note_group_comm(const void* comm);

void
on_group_end();

// True while the calling thread is inside a top-level or nested ncclGroupStart/ncclGroupEnd scope.
bool
in_rccl_group();

// Test helper: clears communicator registry and calling thread's group state.
void
reset_for_test();
}  // namespace rccl_collective
}  // namespace kernel_replay
}  // namespace rocprofiler
