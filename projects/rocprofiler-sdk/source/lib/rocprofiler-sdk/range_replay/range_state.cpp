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

#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/static_object.hpp"
#include "lib/common/synchronized.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/code_object/hsa/code_object.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/fwd.h>

#include <fmt/format.h>
#include <hsa/hsa.h>

#include <algorithm>
#include <atomic>
#include <csetjmp>
#include <cstring>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__)
#    include <pthread.h>
#endif

namespace rocprofiler
{
namespace range_replay
{
namespace
{
// Number of ranges open across the process. The dispatch path reads this before taking any lock.
std::atomic<int64_t>&
open_range_counter()
{
    static auto _v = std::atomic<int64_t>{0};
    return _v;
}

// One entry per open range. Small (bounded by the number of threads inside a range), so a vector
// scanned under a read lock is cheaper than a map. Only a host-replay entry can be declined by
// another thread: it snapshots every GPU agent at begin, so a foreign dispatch, a device-writing
// copy or a code object unload on any agent breaks it. A range the tool did not open for host
// replay is not replayed, so there is nothing for those events to invalidate.
struct registry_entry_t
{
    uint64_t                            thread_id = 0;
    std::shared_ptr<external_decline_t> external  = {};
    const range_context_t*              owner     = nullptr;
    bool                                host      = false;
};

using registry_t = std::vector<registry_entry_t>;

common::Synchronized<registry_t>&
registry()
{
    static auto*& _v = common::static_object<common::Synchronized<registry_t>>::construct();
    return *_v;
}

thread_local std::unique_ptr<range_context_t> tl_range = {};

thread_local sigjmp_buf                         tl_host_jmp_buffers[2]  = {};
thread_local sigjmp_buf*                        tl_host_jmp_staged      = &tl_host_jmp_buffers[0];
thread_local sigjmp_buf*                        tl_host_jmp_active      = &tl_host_jmp_buffers[1];
thread_local bool                               tl_host_jmp_armed       = false;
thread_local std::vector<pending_host_region_t> tl_pending_host_regions = {};

uint64_t
newest_loaded_code_object_id()
{
    auto newest = uint64_t{0};
    code_object::iterate_loaded_code_objects([&](const code_object::hsa::code_object& co) {
        newest = std::max(newest, co.rocp_data.code_object_id);
    });
    return newest;
}

bool
is_dispatch_packet(const hsa::rocprofiler_packet& packet)
{
    const auto type = (packet.kernel_dispatch.header >> HSA_PACKET_HEADER_TYPE) &
                      ((1U << HSA_PACKET_HEADER_WIDTH_TYPE) - 1U);

    if(type == HSA_PACKET_TYPE_KERNEL_DISPATCH) return true;
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x0D
    if(type == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
       packet.ext_kernel_dispatch.amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH)
        return true;
#endif
    return false;
}
}  // namespace

bool
range_record_t::eligible() const
{
    return m_status == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;
}

void
range_record_t::decline(rocprofiler_range_replay_status_t reason)
{
    if(reason == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED) return;
    if(!eligible()) return;  // first reason wins

    m_status = reason;
}

void
range_record_t::count_dispatches(size_t count)
{
    if(eligible()) m_observed += count;
}

void
publish_external_decline(external_decline_t& channel, rocprofiler_range_replay_status_t reason)
{
    auto expected = uint32_t{ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED};
    channel.reason.compare_exchange_strong(
        expected, static_cast<uint32_t>(reason), std::memory_order_relaxed);
}

void
fold_external_decline(range_context_t& ctx)
{
    if(!ctx.external) return;
    const auto reason = ctx.external->reason.load(std::memory_order_relaxed);
    if(reason != ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED)
        ctx.record.decline(static_cast<rocprofiler_range_replay_status_t>(reason));
    const auto attributed =
        ctx.external->attributed_dispatches.exchange(0, std::memory_order_relaxed);
    if(attributed > 0) ctx.record.count_dispatches(attributed);
    if(ctx.agent_id.handle == 0)
    {
        const auto attr_agent = ctx.external->attributed_agent_id.load(std::memory_order_relaxed);
        if(attr_agent != 0) ctx.agent_id.handle = attr_agent;
    }
}

bool
any_range_open()
{
    return open_range_counter().load(std::memory_order_relaxed) > 0;
}

void*
host_jmpbuf()
{
    tl_host_jmp_armed = true;
    return tl_host_jmp_staged;
}

bool
take_host_jmp_armed()
{
    const bool armed = std::exchange(tl_host_jmp_armed, false);
    // A nested HOST_BEGIN writes only the staged buffer; consuming its rejected begin must not
    // replace the enclosing range's live siglongjmp target.
    if(armed && !tl_range) std::swap(tl_host_jmp_staged, tl_host_jmp_active);
    return armed;
}

void*
host_jmp_target()
{
    return tl_host_jmp_active;
}

void
add_pending_host_region(void* ptr, size_t size)
{
    tl_pending_host_regions.emplace_back(pending_host_region_t{ptr, size});
}

std::vector<pending_host_region_t>
take_pending_host_regions()
{
    return std::exchange(tl_pending_host_regions, {});
}

void
set_host_mode(range_context_t& ctx)
{
    ctx.host.enabled = true;
    const auto* self = &ctx;
    registry().wlock([&](registry_t& entries) {
        for(auto& entry : entries)
            if(entry.owner == self) entry.host = true;
    });
}

uint64_t
newest_code_object_id()
{
    return newest_loaded_code_object_id();
}

range_context_t*
current_range()
{
    return tl_range.get();
}

bool
open_range(uint64_t range_id)
{
    if(tl_range) return false;

    auto ctx      = std::make_unique<range_context_t>();
    ctx->record   = range_record_t{range_id};
    ctx->external = std::make_shared<external_decline_t>();

    registry().wlock([&](registry_t& entries) {
        entries.emplace_back(registry_entry_t{common::get_tid(), ctx->external, ctx.get()});
    });

    tl_range = std::move(ctx);
    open_range_counter().fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool
take_range(range_context_t& out)
{
    if(!tl_range) return false;

    // Unregister before folding: once the entry is gone no other thread can publish, so the fold
    // below sees the final value.
    const auto* self = tl_range.get();
    registry().wlock([&](registry_t& entries) {
        for(auto itr = entries.begin(); itr != entries.end(); ++itr)
        {
            if(itr->owner == self)
            {
                entries.erase(itr);
                break;
            }
        }
    });
    open_range_counter().fetch_sub(1, std::memory_order_relaxed);

    fold_external_decline(*tl_range);
    out = std::move(*tl_range);
    tl_range.reset();
    return true;
}

void
note_submission(const hsa::Queue&              queue,
                const hsa::rocprofiler_packet* packets,
                size_t                         packet_count)
{
    auto* ctx = current_range();
    if(ctx == nullptr) return;

    fold_external_decline(*ctx);
    if(!ctx->record.eligible()) return;

    // Only the application's own execution is counted: the re-executed passes of a host range
    // submit the same work again, and the PASS/CLOSE dispatch_count describes one execution of the
    // range.
    if(ctx->host.enabled && ctx->host.pass != 0) return;

    const auto* rocp_agent = queue.get_agent().get_rocp_agent();
    if(ctx->agent_id.handle == 0 && rocp_agent != nullptr) ctx->agent_id = rocp_agent->id;

    // Launch-descriptor dispatches count too, although is_dispatch_packet does not treat them as
    // plain dispatch packets.
    auto dispatches = size_t{0};
    for(size_t i = 0; i < packet_count; ++i)
    {
        const auto& packet   = packets[i];
        auto        dispatch = is_dispatch_packet(packet);
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x18
        const auto type = (packet.kernel_dispatch.header >> HSA_PACKET_HEADER_TYPE) &
                          ((1U << HSA_PACKET_HEADER_WIDTH_TYPE) - 1U);
        dispatch = dispatch || (type == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
                                packet.ext_kernel_dispatch.amd_format ==
                                    HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD);
#endif
        if(dispatch) ++dispatches;
    }
    ctx->record.count_dispatches(dispatches);
}

bool
is_rccl_kernel_name(std::string_view name)
{
    if(name.empty()) return false;
    return name.find("ncclDevKernel_") != std::string_view::npos ||
           name.find("ncclSymkRun_") != std::string_view::npos ||
           name.find("ncclSymkDevKernel") != std::string_view::npos ||
           name.find("ncclGenkRun_") != std::string_view::npos ||
           name.find("ncclGenkDevKernel") != std::string_view::npos ||
           name.find("oneRankReduce") != std::string_view::npos ||
           name.find("ncclCeLocalReduce") != std::string_view::npos ||
           name.find("mscclKernel") != std::string_view::npos;
}

bool
is_rccl_thread_name(std::string_view name)
{
    if(name.empty()) return false;
    constexpr std::string_view prefixes[] = {
        "NCCL Progress",
        "NCCL Service",
        "NCCL UDS Svc",
        "NCCL RMA PPrg",
        "NCCL GIN P",
        "RCCL ",
    };
    for(const auto prefix : prefixes)
    {
        if(name.size() >= prefix.size() && name.compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
}

bool
is_rccl_internal_thread()
{
#if defined(__linux__)
    char name[64] = {};
    if(pthread_getname_np(pthread_self(), name, sizeof(name)) == 0)
        return is_rccl_thread_name(name);
#endif
    return false;
}

void
enter_rccl_api_scope()
{
    if(!any_range_open()) return;
    auto* ctx = current_range();
    if(ctx == nullptr || !ctx->host.enabled || !ctx->external) return;
    ctx->external->rccl_seen.store(true, std::memory_order_release);
    ctx->external->rccl_api_depth.fetch_add(1, std::memory_order_acq_rel);
}

void
exit_rccl_api_scope()
{
    if(!any_range_open()) return;
    auto* ctx = current_range();
    if(ctx == nullptr || !ctx->host.enabled || !ctx->external) return;
    auto cur = ctx->external->rccl_api_depth.load(std::memory_order_relaxed);
    while(cur > 0 && !ctx->external->rccl_api_depth.compare_exchange_weak(
                         cur, cur - 1, std::memory_order_acq_rel, std::memory_order_relaxed))
    {}
}

void
note_foreign_dispatch(uint64_t agent_key, bool rccl_attributed, size_t dispatch_count)
{
    if(!any_range_open()) return;

    const auto tid           = common::get_tid();
    auto       checked_rccl  = false;
    auto       rccl_internal = false;

    registry().rlock([&](const registry_t& entries) {
        for(const auto& entry : entries)
        {
            if(!entry.host || entry.thread_id == tid) continue;
            if(!entry.external) continue;

            const bool active_rccl_scope =
                entry.external->rccl_api_depth.load(std::memory_order_acquire) > 0;
            const bool range_has_rccl =
                active_rccl_scope || entry.external->rccl_seen.load(std::memory_order_acquire);

            if(range_has_rccl)
            {
                if(!checked_rccl)
                {
                    rccl_internal = is_rccl_internal_thread();
                    checked_rccl  = true;
                }
                if(rccl_internal || (rccl_attributed && active_rccl_scope))
                {
                    if(dispatch_count > 0 &&
                       entry.external->pass_zero.load(std::memory_order_relaxed))
                    {
                        entry.external->attributed_dispatches.fetch_add(dispatch_count,
                                                                        std::memory_order_relaxed);
                        auto expected = uint64_t{0};
                        if(agent_key != 0)
                            entry.external->attributed_agent_id.compare_exchange_strong(
                                expected, agent_key, std::memory_order_relaxed);
                    }
                    continue;
                }
            }

            publish_external_decline(*entry.external,
                                     ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
        }
    });
}

void note_device_write(uint64_t)
{
    if(!any_range_open()) return;

    const auto tid           = common::get_tid();
    auto       checked_rccl  = false;
    auto       rccl_internal = false;

    registry().rlock([&](const registry_t& entries) {
        for(const auto& entry : entries)
        {
            if(!entry.host) continue;
            if(entry.thread_id == tid)
            {
                if(entry.external)
                    entry.external->owning_device_writes.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if(!entry.external) continue;

            const bool active_rccl_scope =
                entry.external->rccl_api_depth.load(std::memory_order_acquire) > 0;
            const bool range_has_rccl =
                active_rccl_scope || entry.external->rccl_seen.load(std::memory_order_acquire);
            if(range_has_rccl)
            {
                if(!checked_rccl)
                {
                    rccl_internal = is_rccl_internal_thread();
                    checked_rccl  = true;
                }
                if(rccl_internal || active_rccl_scope)
                {
                    entry.external->owning_device_writes.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }

            publish_external_decline(*entry.external,
                                     ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE);
        }
    });
}

void
note_code_object_unload()
{
    if(!any_range_open()) return;

    registry().rlock([](const registry_t& entries) {
        for(const auto& entry : entries)
        {
            // Host snapshots also contain executable globals, whose addresses an unload
            // invalidates.
            if(!entry.host || !entry.external) continue;
            publish_external_decline(*entry.external,
                                     ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE);
        }
    });
}
}  // namespace range_replay
}  // namespace rocprofiler
