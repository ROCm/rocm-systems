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

#include "lib/rocprofiler-sdk/kernel_replay/rccl_collective.hpp"

#include "lib/common/static_object.hpp"
#include "lib/common/synchronized.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace rocprofiler
{
namespace kernel_replay
{
namespace rccl_collective
{
namespace
{
struct comm_entry_t
{
    int      nranks    = 0;
    uint64_t clique_id = 0;
};

struct comm_registry_t
{
    std::unordered_map<const void*, comm_entry_t> comms{};
    std::unordered_map<uint64_t, int>             clique_local_counts{};
    uint64_t                                      next_synthetic_clique = 1;
};

common::Synchronized<comm_registry_t>&
registry()
{
    struct rccl_comm_registry_tag
    {};
    static auto*& _v = common::static_object<common::Synchronized<comm_registry_t>,
                                             rccl_comm_registry_tag>::construct();
    return *_v;
}

std::atomic<group_flush_fn_t>&
flush_callback_slot()
{
    struct rccl_group_flush_tag
    {};
    static auto*& _v =
        common::static_object<std::atomic<group_flush_fn_t>, rccl_group_flush_tag>::construct(
            nullptr);
    return *_v;
}

// 64-bit FNV-1a hash of ncclUniqueId bytes, tagged with the high bit set so it cannot collide with
// monotonically increasing synthetic clique IDs assigned by ncclCommInitAll.
uint64_t
hash_unique_id(const void* bytes, size_t size)
{
    constexpr uint64_t offset_basis = 14695981039346656037ULL;
    constexpr uint64_t prime        = 1099511628211ULL;
    uint64_t           h            = offset_basis;
    const auto*        p            = static_cast<const uint8_t*>(bytes);
    for(size_t i = 0; i < size; ++i)
    {
        h ^= static_cast<uint64_t>(p[i]);
        h *= prime;
    }
    return h | (uint64_t{1} << 63);
}

struct thread_group_state_t
{
    uint32_t                 depth         = 0;
    bool                     process_local = true;
    std::vector<const void*> comms{};
};

thread_group_state_t&
thread_group_state()
{
    thread_local thread_group_state_t state{};
    return state;
}

void
erase_comm_locked(comm_registry_t& reg, const void* comm)
{
    const auto itr = reg.comms.find(comm);
    if(itr == reg.comms.end()) return;
    const auto clique = itr->second.clique_id;
    reg.comms.erase(itr);
    if(auto citr = reg.clique_local_counts.find(clique); citr != reg.clique_local_counts.end())
    {
        if(--citr->second <= 0) reg.clique_local_counts.erase(citr);
    }
}
}  // namespace

bool
is_rccl_collective_kernel(std::string_view kernel_name)
{
    constexpr std::string_view descriptor_suffix{".kd"};
    if(kernel_name.size() > descriptor_suffix.size() &&
       kernel_name.compare(kernel_name.size() - descriptor_suffix.size(),
                           descriptor_suffix.size(),
                           descriptor_suffix) == 0)
    {
        kernel_name.remove_suffix(descriptor_suffix.size());
    }

    // Match both C-linkage kernel names and C++-mangled / templated RCCL device kernels.
    constexpr auto patterns = std::array<std::string_view, 8>{
        "ncclDevKernel_",
        "ncclSymkRun_",
        "ncclSymkDevKernel",
        "ncclGenkRun_",
        "ncclGenkDevKernel",
        "oneRankReduce",
        "ncclCeLocalReduce",
        "mscclKernel",
    };

    for(const auto pattern : patterns)
    {
        if(kernel_name.find(pattern) != std::string_view::npos) return true;
    }
    return false;
}

void
register_comm_init_all(const void* const* comms, int ndev)
{
    if(registration::get_fini_status() > 0 || comms == nullptr || ndev <= 0) return;

    registry().wlock([&](comm_registry_t& reg) {
        const uint64_t clique = reg.next_synthetic_clique++ & ((uint64_t{1} << 63) - 1);
        for(int i = 0; i < ndev; ++i)
        {
            if(comms[i] == nullptr) continue;
            erase_comm_locked(reg, comms[i]);
            reg.comms[comms[i]] = comm_entry_t{ndev, clique};
            ++reg.clique_local_counts[clique];
        }
    });
}

void
register_comm_init_rank(const void* comm,
                        int         nranks,
                        const void* unique_id_bytes,
                        size_t      unique_id_size)
{
    if(registration::get_fini_status() > 0 || comm == nullptr || nranks <= 0) return;

    registry().wlock([&](comm_registry_t& reg) {
        erase_comm_locked(reg, comm);
        const uint64_t clique = (unique_id_bytes != nullptr && unique_id_size > 0)
                                    ? hash_unique_id(unique_id_bytes, unique_id_size)
                                    : (reg.next_synthetic_clique++ & ((uint64_t{1} << 63) - 1));
        reg.comms[comm]       = comm_entry_t{nranks, clique};
        ++reg.clique_local_counts[clique];
    });
}

void
unregister_comm(const void* comm)
{
    if(registration::get_fini_status() > 0 || comm == nullptr) return;
    registry().wlock([&](comm_registry_t& reg) { erase_comm_locked(reg, comm); });
}

bool
is_comm_process_local(const void* comm)
{
    if(registration::get_fini_status() > 0 || comm == nullptr) return false;
    return registry().rlock([&](const comm_registry_t& reg) {
        const auto itr = reg.comms.find(comm);
        if(itr == reg.comms.end()) return false;
        const auto citr = reg.clique_local_counts.find(itr->second.clique_id);
        if(citr == reg.clique_local_counts.end()) return false;
        return citr->second >= itr->second.nranks;
    });
}

bool
has_multi_rank_communicator()
{
    if(registration::get_fini_status() > 0) return false;
    return registry().rlock([&](const comm_registry_t& reg) {
        for(const auto& [_, entry] : reg.comms)
        {
            if(entry.nranks > 1) return true;
        }
        return false;
    });
}

collective_plan_decision_t
decide_collective_plan(const std::vector<collective_rank_plan_t>& ranks, bool process_local)
{
    auto decision = collective_plan_decision_t{};
    if(ranks.empty())
    {
        decision.decline_reason = "no collective dispatches were captured";
        return decision;
    }
    if(!process_local)
    {
        decision.decline_reason =
            "communicator spans ranks outside this process (multi-process collectives cannot be "
            "replayed locally without peer-process coordination)";
        return decision;
    }

    bool     any_finite = false;
    uint64_t min_passes = std::numeric_limits<uint64_t>::max();
    for(const auto& rank : ranks)
    {
        if(!rank.replay_requested)
        {
            decision.decline_reason =
                "at least one rank declined replay (collectives require all-or-nothing replay)";
            return decision;
        }
        if(!rank.indefinite)
        {
            if(rank.total_passes == 0)
            {
                decision.decline_reason = "a rank requested zero replay passes";
                return decision;
            }
            any_finite = true;
            min_passes = std::min(min_passes, rank.total_passes);
        }
    }

    decision.can_replay = true;
    if(any_finite)
    {
        decision.indefinite    = false;
        decision.agreed_passes = min_passes;
    }
    else
    {
        decision.indefinite    = true;
        decision.agreed_passes = 0;
    }
    return decision;
}

void
register_group_flush_callback(group_flush_fn_t fn)
{
    flush_callback_slot().store(fn, std::memory_order_release);
}

void
on_group_start()
{
    auto& state = thread_group_state();
    if(state.depth == 0)
    {
        state.process_local = true;
        state.comms.clear();
    }
    ++state.depth;
}

void
note_group_comm(const void* comm)
{
    auto& state = thread_group_state();
    if(state.depth == 0 || comm == nullptr) return;
    state.comms.push_back(comm);
}

void
on_group_end()
{
    auto& state = thread_group_state();
    if(state.depth == 0) return;
    if(--state.depth > 0) return;

    bool process_local = state.process_local;
    if(process_local)
    {
        for(const void* comm : state.comms)
        {
            if(!is_comm_process_local(comm))
            {
                process_local = false;
                break;
            }
        }
    }
    state.comms.clear();
    state.process_local = true;

    if(auto* cb = flush_callback_slot().load(std::memory_order_acquire); cb != nullptr)
        cb(process_local);
}

bool
in_rccl_group()
{
    return thread_group_state().depth > 0;
}

void
reset_for_test()
{
    registry().wlock([](comm_registry_t& reg) {
        reg.comms.clear();
        reg.clique_local_counts.clear();
        reg.next_synthetic_clique = 1;
    });
    auto& state         = thread_group_state();
    state.depth         = 0;
    state.process_local = true;
    state.comms.clear();
}
}  // namespace rccl_collective
}  // namespace kernel_replay
}  // namespace rocprofiler
