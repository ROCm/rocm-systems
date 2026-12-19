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

#include "lib/rocprofiler-sdk/range_replay/host_replay.hpp"
#include "lib/common/environment.hpp"
#include "lib/common/logging.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/hsa/queue.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/hsa/replay_window.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/local_context.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_snapshot.hpp"
#include "lib/rocprofiler-sdk/range_replay/digest.hpp"
#include "lib/rocprofiler-sdk/range_replay/peer_sync.hpp"
#include "lib/rocprofiler-sdk/range_replay/replay_callbacks.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/cxx/operators.hpp>

#include <fmt/format.h>
#include <hsa/hsa.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofiler
{
namespace range_replay
{
namespace host
{
namespace
{
using phase_clock = std::chrono::steady_clock;

constexpr auto fence_timeout_env =
    std::string_view{"ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS"};

double
elapsed_ms(phase_clock::duration elapsed)
{
    return std::chrono::duration<double, std::milli>{elapsed}.count();
}

// Every GPU agent, in agent-id order. The order is also the lock order for the restore.
std::vector<host_agent_state_t>
gpu_agents()
{
    auto out = std::vector<host_agent_state_t>{};
    for(const auto* agent : agent::get_agents())
    {
        if(agent == nullptr || agent->type != ROCPROFILER_AGENT_TYPE_GPU) continue;
        const auto hsa_agent = agent::get_hsa_agent(agent);
        if(!hsa_agent) continue;

        auto state      = host_agent_state_t{};
        state.hsa_agent = *hsa_agent;
        state.agent_id  = agent->id;
        out.emplace_back(std::move(state));
    }
    std::sort(out.begin(), out.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.agent_id.handle < rhs.agent_id.handle;
    });
    return out;
}

// Whether the work submitted to `queue` before the fence finished by `deadline`. A queue the
// barrier cannot be written to is not waited on.
bool
fence_queue(const hsa::Queue& queue, const hsa::replay_deadline_t& deadline)
{
    if(queue.get_engine_type() != hsa::Queue::engine_type::compute) return true;
    // Earlier queues used up the fence's budget. A barrier written now could only time out, and
    // its signal would then have to be leaked.
    if(deadline.expired()) return false;

    auto                         signal        = hsa_signal_t{.handle = 0};
    hsa::Queue::pooled_signal_t* pooled_signal = nullptr;
    if(!hsa::Queue::try_create_signal(0, &signal, /*use_pool=*/true, &pooled_signal))
    {
        ROCP_WARNING << "range replay: host replay could not allocate a fence signal; "
                        "the range will not be replayed";
        return false;
    }

    auto       leak_signal = false;
    const auto _release    = common::scope_destructor{[&]() {
        if(leak_signal) return;
        if(pooled_signal != nullptr)
            hsa::Queue::release_signal(pooled_signal);
        else if(signal.handle != 0)
            queue.core_api().hsa_signal_destroy_fn(signal);
    }};

    switch(hsa::replay_barrier_and_wait(queue, signal, deadline))
    {
        case hsa::barrier_wait_result_t::completed: return true;
        // Nothing reached the ring, so the signal goes back to the pool.
        case hsa::barrier_wait_result_t::ring_full: return false;
        case hsa::barrier_wait_result_t::timed_out:
            // The barrier is still in the ring and the packet processor decrements this signal
            // when it retires. Released, the signal could be handed to another dispatch or
            // destroyed before that write, so it is leaked.
            leak_signal = true;
            return false;
        case hsa::barrier_wait_result_t::not_submitted: break;
    }
    ROCP_WARNING << "range replay: host replay could not fence a queue with a barrier; "
                    "relying on the application having synchronized the device";
    return true;
}

// Fence compute queues while excluding destruction, but without holding the queue-map lock.
// Copies and non-compute work must already have been synchronized by the application. Returns
// false at the first queue or handler drain that does not finish by `deadline`.
bool
fence_agent(hsa_agent_t agent, const hsa::replay_deadline_t& deadline)
{
    auto fenced = true;
    if(auto* controller = hsa::get_queue_controller(); controller != nullptr)
    {
        controller->iterate_queues_with_lifetime([&](const hsa::Queue* queue) {
            if(fenced && queue != nullptr &&
               queue->get_agent().get_hsa_agent().handle == agent.handle)
                fenced = fence_queue(*queue, deadline);
        });
    }
    return fenced && hsa::replay_drain_agent(agent, deadline);
}

// Fences every agent the range snapshots, all against one deadline, so the range waits at most one
// fence budget however many queues and agents there are. GPU work that does not finish by then
// declines the range rather than aborting the application: a snapshot or restore taken while that
// work runs would race it.
bool
fence_all(range_context_t& ctx, const hsa::replay_deadline_t& deadline)
{
    for(const auto& agent : ctx.host.agents)
    {
        if(fence_agent(agent.hsa_agent, deadline)) continue;
        ROCP_WARNING << fmt::format(
            "range replay: GPU work on agent {} did not finish within {:g}s of host range {}'s "
            "fence; the range will not be replayed",
            agent.agent_id.handle,
            std::chrono::duration<double>{ctx.host.fence_budget}.count(),
            ctx.record.range_id());
        ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_FENCE_TIMEOUT);
        return false;
    }
    return true;
}

// Device digests of every agent followed by the host regions', so two points in time compare
// positionally. Only meaningful while the allocation sets are unchanged, which finish_pass checks
// first.
bool
state_digests(const host_range_state_t& host, std::vector<digest::region_digests_t>& out)
{
    out.clear();
    for(const auto& agent : host.agents)
    {
        const auto snapshot = kernel_replay::memory_snapshot::snap(agent.hsa_agent);
        if(!snapshot.complete()) return false;
        out.emplace_back(snapshot_digests(snapshot));
    }
    auto regions = digest::region_digests_t{};
    for(const auto& region : host.regions)
        regions.emplace_back(digest::hash_bytes(region.ptr, region.saved.size()));
    out.emplace_back(std::move(regions));
    return true;
}

bool
store_exit_digests(host_range_state_t& host)
{
    auto digests = std::vector<digest::region_digests_t>{};
    if(!state_digests(host, digests)) return false;
    for(size_t i = 0; i < host.agents.size(); ++i)
        host.agents[i].exit_digests = std::move(digests[i]);
    for(size_t i = 0; i < host.regions.size(); ++i)
        host.regions[i].exit_digest = digests.back()[i];
    host.exit_digests_taken = true;
    return true;
}

std::optional<uint64_t>
count_divergence(const host_range_state_t& host)
{
    if(!host.exit_digests_taken) return uint64_t{0};
    auto digests = std::vector<digest::region_digests_t>{};
    if(!state_digests(host, digests)) return std::nullopt;

    auto divergent = uint64_t{0};
    for(size_t i = 0; i < host.agents.size(); ++i)
        divergent += digest::count_divergent(host.agents[i].exit_digests, digests[i]);
    for(size_t i = 0; i < host.regions.size(); ++i)
        if(host.regions[i].exit_digest != digests.back()[i]) ++divergent;
    return divergent;
}

bool
allocations_unchanged(const host_range_state_t& host)
{
    return std::all_of(host.agents.begin(), host.agents.end(), [](const auto& agent) {
        return kernel_replay::memory_tracker::allocations_match(agent.hsa_agent, agent.tracked);
    });
}

std::vector<std::unique_lock<std::shared_mutex>>
lock_agents(const host_range_state_t& host)
{
    auto guards = std::vector<std::unique_lock<std::shared_mutex>>{};
    guards.reserve(host.agents.size());
    for(const auto& agent : host.agents)
        guards.emplace_back(hsa::agent_replay_mutex(agent.agent_id));
    return guards;
}

std::vector<uint64_t>
submit_epochs(const host_range_state_t& host)
{
    auto epochs = std::vector<uint64_t>{};
    epochs.reserve(host.agents.size());
    for(const auto& agent : host.agents)
        epochs.emplace_back(
            hsa::agent_submit_epoch(agent.agent_id).load(std::memory_order_acquire));
    return epochs;
}

// Fences without re-running anything between: a tool's PASS exit or continue callback, which runs
// after the pass's fence, can itself submit GPU work. Bounded so a thread that never stops
// submitting declines the range instead of starving it.
constexpr int max_refences = 8;

// Writer locks over a fence that no dispatch overtook. `fenced_epochs` were read before that
// fence. A dispatch whose epoch advance is visible under the writer locks wrote its packets after
// the read, so the fence may not cover it: release, fence again, and re-check. Every submit
// advances the epoch under the reader lock, so with the writer locks held nothing is mid-submit.
// A range that declines here still gets the locks; the caller sees the decline in its record.
std::vector<std::unique_lock<std::shared_mutex>>
lock_after_fence(range_context_t&              ctx,
                 std::vector<uint64_t>         fenced_epochs,
                 const hsa::replay_deadline_t& deadline)
{
    for(int refences = 0;; ++refences)
    {
        auto guards = lock_agents(ctx.host);
        if(submit_epochs(ctx.host) == fenced_epochs) return guards;
        if(refences == max_refences)
        {
            ROCP_WARNING << fmt::format("range replay: host range {} kept seeing new dispatches "
                                        "after {} fences; it will not be replayed",
                                        ctx.record.range_id(),
                                        refences + 1);
            ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
            return guards;
        }
        guards.clear();
        fenced_epochs = submit_epochs(ctx.host);
        if(!fence_all(ctx, deadline)) return lock_agents(ctx.host);
    }
}

rocprofiler_range_replay_status_t
restore_entry_state(range_context_t& ctx)
{
    const auto& host = ctx.host;
    // The caller holds every agent's writer lock, taken after its final fence, through this
    // restore. Frees do not take those locks. Validate every agent before the first copy and keep
    // the inventory read-locked across all copies so a free/reallocation cannot reuse an entry
    // address.
    return kernel_replay::memory_tracker::inventory().rlock([&](const auto& inventory) {
        fold_external_decline(ctx);
        if(!ctx.record.eligible()) return ctx.record.status();
        for(const auto& agent : host.agents)
            if(!kernel_replay::memory_tracker::allocations_match(
                   agent.hsa_agent, agent.tracked, inventory))
                return ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE;

        for(const auto& agent : host.agents)
        {
            ROCP_FATAL_IF(!kernel_replay::memory_snapshot::restore(agent.snapshot, inventory))
                << fmt::format(
                       "range replay: host replay could not restore the range-entry snapshot of "
                       "agent {} (partial host->device copy); aborting rather than re-running the "
                       "range over corrupted device memory",
                       agent.agent_id.handle);
        }
        restore_regions(host.regions);
        return ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;
    });
}
}  // namespace

host_region_t
capture_region(void* ptr, size_t size)
{
    auto        region = host_region_t{};
    const auto* bytes  = static_cast<const uint8_t*>(ptr);
    region.ptr         = ptr;
    if(size > 0) region.saved.assign(bytes, bytes + size);
    return region;
}

// Newest first, so a byte covered by several regions ends with its earliest capture, the one
// closest to range entry.
void
restore_regions(const std::vector<host_region_t>& regions)
{
    for(auto itr = regions.rbegin(); itr != regions.rend(); ++itr)
        if(!itr->saved.empty()) std::memcpy(itr->ptr, itr->saved.data(), itr->saved.size());
}

std::chrono::milliseconds
parse_fence_timeout(const std::optional<std::string>& value)
{
    const auto fallback = std::chrono::milliseconds{std::chrono::seconds{hsa::drain_budget_secs}};
    if(!value) return fallback;

    errno            = 0;
    char*      end   = nullptr;
    const auto count = std::strtoll(value->c_str(), &end, 10);
    if(end == value->c_str() || *end != '\0' || errno == ERANGE || count < 1 ||
       count > max_fence_timeout.count())
    {
        ROCP_WARNING << fmt::format("range replay: ignoring invalid {}='{}' (expected a whole "
                                    "number of milliseconds from 1 to {}); using {} ms",
                                    fence_timeout_env,
                                    *value,
                                    max_fence_timeout.count(),
                                    fallback.count());
        return fallback;
    }
    return std::chrono::milliseconds{count};
}

std::chrono::milliseconds
fence_timeout()
{
    static const auto timeout = [] {
        const auto value = common::get_env_optional(fence_timeout_env);
        const auto ms    = parse_fence_timeout(value);
        if(value) ROCP_INFO << fmt::format("range replay: host fence timeout is {} ms", ms.count());
        return ms;
    }();
    return timeout;
}

void
enter_range(range_context_t& ctx, std::vector<pending_host_region_t>&& pending_regions)
try
{
    set_host_mode(ctx);
    auto& host = ctx.host;
    host.pass  = 0;

    // Without extra passes there is nothing to restore later, so the range only reports CLOSE.
    if(!ctx.plan.replay_requested || !ctx.record.eligible()) return;

    const auto start = phase_clock::now();

    host.agents = gpu_agents();

    // Fence before taking the writer locks: the barrier rings the intercept queue's doorbell, which
    // needs that queue's ROCr intercept lock. Another thread can hold that lock while it waits in
    // WriteInterceptor for this agent's reader lock.
    const auto deadline = hsa::replay_deadline_t{ctx.host.fence_budget};
    const auto epochs   = submit_epochs(host);
    if(!fence_all(ctx, deadline))
    {
        host.agents.clear();
        return;
    }
    const auto fenced_at = phase_clock::now();

    // A foreign dispatch publishes its decline before it takes the reader lock, so after the
    // writer locks are held, any dispatch that slipped in after the fence is visible here.
    const auto guards = lock_after_fence(ctx, epochs, deadline);
    fold_external_decline(ctx);
    if(!ctx.record.eligible())
    {
        host.agents.clear();
        return;
    }

    // Drain callbacks before taking executable lifetime protection: a callback can unload a module.
    const auto executable_guard = std::shared_lock{code_object::executable_lifetime_mutex()};
    host.code_object_watermark  = newest_code_object_id();

    auto device_bytes = size_t{0};
    for(auto& agent : host.agents)
    {
        agent.tracked  = kernel_replay::memory_tracker::snap_allocation_identity(agent.hsa_agent);
        agent.snapshot = kernel_replay::memory_snapshot::snap(agent.hsa_agent);
        if(!agent.snapshot.complete() ||
           !kernel_replay::memory_tracker::allocations_match(agent.hsa_agent, agent.tracked))
        {
            ROCP_WARNING << fmt::format(
                "range replay: host replay snapshot of agent {} failed (memory pressure or copy "
                "error); range {} will not be replayed",
                agent.agent_id.handle,
                ctx.record.range_id());
            ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
            host.agents.clear();
            return;
        }
        device_bytes += agent.snapshot.footprint_bytes();
    }

    auto host_bytes = size_t{0};
    for(const auto& region : pending_regions)
    {
        host.regions.emplace_back(capture_region(region.ptr, region.size));
        host_bytes += region.size;
    }
    host.snapshot_taken = true;

    ROCP_INFO << fmt::format("range replay: host range {} entry: fence {:.3f} ms, snapshot {:.3f} "
                             "ms ({} device bytes on {} agents, {} host bytes in {} regions)",
                             ctx.record.range_id(),
                             elapsed_ms(fenced_at - start),
                             elapsed_ms(phase_clock::now() - fenced_at),
                             device_bytes,
                             host.agents.size(),
                             host_bytes,
                             host.regions.size());
} catch(const std::bad_alloc&)
{
    ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
    ctx.host.snapshot_taken = false;
    ctx.host.agents.clear();
    ctx.host.regions.clear();
} catch(const std::length_error&)
{
    ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
    ctx.host.snapshot_taken = false;
    ctx.host.agents.clear();
    ctx.host.regions.clear();
}

void
track_region(range_context_t& ctx, void* ptr, size_t size)
{
    auto& host = ctx.host;
    if(!host.enabled || host.pass != 0 || !host.snapshot_taken || !ctx.record.eligible()) return;
    try
    {
        host.regions.emplace_back(capture_region(ptr, size));
    } catch(const std::bad_alloc&)
    {
        ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
        host.regions.clear();
    } catch(const std::length_error&)
    {
        ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
        host.regions.clear();
    }
}

step_result_t
finish_pass(range_context_t& ctx)
{
    auto&      host           = ctx.host;
    const auto pass           = host.pass;
    const auto dispatch_count = static_cast<uint64_t>(ctx.record.observed_dispatch_count());

    // The pass's GPU tail belongs to the pass: its records are emitted before PASS exit, and the
    // checks below see settled memory. The writer locks are taken just before the restore. A tail
    // that outlasts the fence budget declines the range, and the eligibility check below finishes
    // it after PASS exit.
    const auto deadline = hsa::replay_deadline_t{ctx.host.fence_budget};
    const auto epochs   = submit_epochs(host);
    if(host.snapshot_taken) fence_all(ctx, deadline);
    // Writes the application made during the pass are already in this count. A tool callback that
    // copies afterwards moves it, and that copy is not waited on by the compute-queue fence.
    const auto writes_at_fence =
        ctx.external ? ctx.external->owning_device_writes.load(std::memory_order_relaxed) : 0;

    if(pass > 0)
        execute_pass_phase_exit(ctx.plan, pass, ctx.agent_id, dispatch_count, host.pass_state);

    // Unload publishes declines before retiring metadata under exclusive lifetime ownership.
    // Hold shared ownership from the final decline check through globals capture/restore.
    auto executable_guard = std::shared_lock{code_object::executable_lifetime_mutex()};

    // Peer coordination (multi-process jobs). Every process calls the tool's collective exactly
    // once per pass boundary, however its pass ended, so an early decline here cannot leave its
    // peers waiting in a collective that this process never enters. `exchanged` records that this
    // boundary's call was made, either by `finish` or by the continuing path below.
    const bool peers     = uses_peer_sync(ctx.plan);
    auto       exchanged = false;

    auto done = [&](rocprofiler_range_replay_status_t status, uint64_t divergence = 0) {
        host.local_context.reset();
        return step_result_t{0, status, divergence};
    };

    auto finish = [&](rocprofiler_range_replay_status_t status, uint64_t divergence = 0) {
        if(peers && !exchanged)
        {
            exchanged = true;
            // The collective blocks for as long as the slowest peer needs: never under lifetime
            // protection. A process finishing here has nothing left to decide, so the answer is
            // not used; the call is how its peers learn what it did.
            if(executable_guard.owns_lock()) executable_guard.unlock();
            const auto finished_replayed =
                status == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED && ctx.record.eligible();
            execute_peer_sync(ctx.plan,
                              pass,
                              ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END,
                              peer::local_flags(finished_replayed, false));
        }
        return done(status, divergence);
    };

    auto decline_if_callback_copied = [&]() {
        if(ctx.external != nullptr &&
           ctx.external->owning_device_writes.load(std::memory_order_relaxed) != writes_at_fence)
            ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE);
    };

    // PASS exit and the continuation callback run after the pass fence. Dispatches they submit
    // advance the epoch and are fenced again here, before divergence or the restore observes
    // memory.
    auto settle_callback_gpu_work = [&]() {
        if(executable_guard.owns_lock()) executable_guard.unlock();
        auto guards = lock_after_fence(ctx, epochs, deadline);
        guards.clear();
        executable_guard.lock();
        fold_external_decline(ctx);
        decline_if_callback_copied();
    };

    fold_external_decline(ctx);
    if(!ctx.record.eligible()) return finish(ctx.record.status());
    if(!ctx.plan.replay_requested) return finish(ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT);
    if(!host.snapshot_taken) return finish(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);

    if(pass == 0)
    {
        if(dispatch_count == 0) return finish(ROCPROFILER_RANGE_REPLAY_STATUS_NO_DISPATCH);
        // HIP loads a module on the first launch of one of its kernels, so a range that is the
        // first to use a kernel loads its code object here. Declining would refuse ordinary
        // applications; the cost of accepting is that module variables of such a code object are
        // not rewound, which only matters to kernels that write __device__ globals.
        if(newest_code_object_id() > host.code_object_watermark)
            ROCP_WARNING << fmt::format(
                "range replay: host range {} loaded a code object during its first execution; its "
                "__device__ / __constant__ variables are not rewound between passes (launch each "
                "kernel once before the range to include them)",
                ctx.record.range_id());
    }

    // A restore into an allocation set that differs from the snapshot's would write into memory
    // the application has repurposed, or leave a new allocation un-rewound.
    if(!allocations_unchanged(host))
        return finish(ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE);

    if(pass == 0 && divergence_check_enabled() && !store_exit_digests(host))
        return finish(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);

    // The application's own run always gets at least one re-execution once the tool asked for
    // replay: replay_continue_cb is not consulted before pass 1.
    const bool is_final = !ctx.plan.indefinite && (pass + 1 >= ctx.plan.total_passes);
    if(pass > 0)
    {
        // A continuation callback may unload an executable. Never call it under lifetime
        // protection.
        executable_guard.unlock();
        const bool continue_replay = should_continue_replay(ctx.plan, pass, is_final);
        executable_guard.lock();
        fold_external_decline(ctx);
        if(!ctx.record.eligible()) return finish(ctx.record.status());
        if(!allocations_unchanged(host))
            return finish(ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE);
        if(!continue_replay)
        {
            settle_callback_gpu_work();
            if(!ctx.record.eligible()) return finish(ctx.record.status());
            const auto divergence = count_divergence(host);
            if(!divergence) return finish(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
            return finish(ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED, *divergence);
        }
    }

    const auto next = pass + 1;
    if(next > static_cast<uint64_t>(INT_MAX))
    {
        ROCP_WARNING << "range replay: host replay pass count exceeds the siglongjmp value range; "
                        "stopping";
        settle_callback_gpu_work();
        if(!ctx.record.eligible()) return finish(ctx.record.status());
        const auto divergence = count_divergence(host);
        if(!divergence) return finish(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
        return finish(ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED, *divergence);
    }

    // Writer locks in gpu_agents() order, taken without the lifetime lock held. They are not held
    // across the fence or the tool callbacks above: the fence barrier needs the queue's ROCr
    // intercept lock, which a foreign submitter can hold while it waits for the reader lock, and a
    // tool callback that submits on this thread would wait for its own writer lock.
    // restore_entry_state re-reads the decline channel under them, and a foreign dispatch publishes
    // its decline before taking the reader lock, so none can be in flight during the restore. GPU
    // work the callbacks submitted after the fence is caught by the epoch check and fenced again.
    if(executable_guard.owns_lock()) executable_guard.unlock();
    auto guards = lock_after_fence(ctx, epochs, deadline);
    executable_guard.lock();
    fold_external_decline(ctx);
    decline_if_callback_copied();
    if(!ctx.record.eligible())
    {
        guards.clear();
        return finish(ctx.record.status());
    }

    if(peers)
    {
        // Agree with the job while the writer locks are held, so that nothing in this process can
        // dispatch between the agreement and the restore. A peer may still be reading this
        // process's device memory until it finishes its own pass, which is why the collective
        // must not return early, and why it comes before the restore.
        const auto local = peer::local_flags(true, true);
        executable_guard.unlock();
        const auto global =
            execute_peer_sync(ctx.plan, pass, ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END, local);
        exchanged = true;
        executable_guard.lock();

        switch(peer::resolve(local, global, pass))
        {
            case peer::action_t::restore_and_continue: break;
            case peer::action_t::stop_replayed:
            {
                // Stop where we are. settle takes the writer locks itself.
                guards.clear();
                settle_callback_gpu_work();
                if(!ctx.record.eligible()) return done(ctx.record.status());
                const auto divergence = count_divergence(host);
                if(!divergence) return done(ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
                return done(ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED, *divergence);
            }
            case peer::action_t::keep:
            case peer::action_t::stop_declined:
            {
                ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_PEER_DECLINED);
                guards.clear();
                return done(ctx.record.status());
            }
        }

        // The job agreed to restore. A decline published during the collective (another thread
        // dispatching or copying) is too late to back out of: the peers will restore and re-run.
        fold_external_decline(ctx);
        decline_if_callback_copied();
        ROCP_FATAL_IF(!ctx.record.eligible())
            << fmt::format("range replay: host range {} was declined ({}) after every process of "
                           "the job agreed to run pass {}; the peers cannot be brought back. "
                           "Another thread used the devices inside a multi-process range.",
                           ctx.record.range_id(),
                           static_cast<int>(ctx.record.status()),
                           next);
    }

    const auto restore_start  = phase_clock::now();
    const auto restore_status = restore_entry_state(ctx);
    if(restore_status != ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED)
    {
        ROCP_FATAL_IF(peers) << fmt::format(
            "range replay: host range {} could not restore its entry state (status {}) after "
            "every process of the job agreed to run pass {}; the peers cannot be brought back",
            ctx.record.range_id(),
            static_cast<int>(restore_status),
            next);
        return finish(restore_status);
    }
    executable_guard.unlock();
    guards.clear();
    ROCP_TRACE << fmt::format("range replay: host range {} restore before pass {}: {:.3f} ms",
                              ctx.record.range_id(),
                              next,
                              elapsed_ms(phase_clock::now() - restore_start));

    // Created on the first re-executed pass and kept for the rest of the range, so toggles are
    // sticky across passes. It is installed for the whole host pass,
    // not just around the tool callback, because the dispatches that must honor it are the
    // application's.
    if(!host.local_context)
        host.local_context = std::make_shared<kernel_replay::scoped_local_context_control>(
            context::get_active_contexts());

    // Visible to the PASS enter callback. Leaving it at the previous pass made that callback's
    // dispatches count as pass 0 and made host_track_memory capture regions on a re-executed pass.
    host.pass       = next;
    host.pass_state = pass_context_state_t{};
    execute_pass_phase_enter(ctx.plan,
                             next,
                             ctx.agent_id,
                             dispatch_count,
                             ctx.thread_id,
                             ctx.internal_corr_id,
                             ctx.ancestor_corr_id,
                             host.pass_state);

    // No process starts the next pass until every process has restored: the first MPI call of the
    // re-executed range would otherwise pair with a peer whose memory is still mid-restore.
    if(peers)
        execute_peer_sync(ctx.plan,
                          next,
                          ROCPROFILER_RANGE_REPLAY_PEER_SYNC_RESTORED,
                          peer::flag_eligible | peer::flag_continue);

    return step_result_t{next, ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED, 0};
}

void
exchange_unarmed_boundary(range_context_t& ctx)
{
    if(!uses_peer_sync(ctx.plan)) return;
    execute_peer_sync(ctx.plan,
                      0,
                      ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END,
                      peer::local_flags(ctx.record.eligible(), false));
}
}  // namespace host
}  // namespace range_replay
}  // namespace rocprofiler
