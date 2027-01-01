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

#include "lib/rocprofiler-sdk/kernel_replay/blit-copy.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_tracker.hpp"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace rocprofiler
{
namespace kernel_replay
{
// Save/restore of one agent's tracked device memory for kernel replay. A pure planning pass assigns
// each complete region to GPU-local or pinned-host storage, then capture materializes at most one
// arena per tier before reading application memory.
namespace memory_snapshot
{
enum class storage_kind : uint8_t
{
    none,
    gpu_local,
    pinned_host,
    mixed,
};

enum class liveness_kind : uint8_t
{
    tracked_allocation,
    tracked_fine_grained_device,
    module_variable,
    retired,
};

enum class capture_status : uint8_t
{
    complete,
    unavailable,
    invalid_plan,
    copy_failed,
};

enum class capture_mode : uint8_t
{
    automatic,  // the SDK chooses: GPU first, then pinned host, within limits of its own
    force_gpu,
    force_pinned,
    gpu_then_pinned,  // the tool allowed both: GPU first, then pinned host, without those limits
};

struct block_t
{
    size_t size = 0;
    void*  data = nullptr;

    explicit operator bool() const { return data != nullptr; }
};

// What happens to a snapshot's backing once the replay that captured it finishes.
enum class retain_mode : uint8_t
{
    per_replay,      // freed back to its pool
    across_replays,  // kept as its pool's high-water arena for the agent's later replays
};

// RAII handle for one materialized HSA arena. Releasing it frees the arena or keeps it for the
// agent's later replays, according to its retain mode.
class owned_block_t
{
public:
    owned_block_t() = default;
    owned_block_t(block_t, storage_kind, hsa_amd_memory_pool_t, hsa_agent_t, retain_mode);
    ~owned_block_t();

    owned_block_t(const owned_block_t&) = delete;
    owned_block_t& operator=(const owned_block_t&) = delete;
    owned_block_t(owned_block_t&& rhs) noexcept;
    owned_block_t& operator=(owned_block_t&& rhs) noexcept;

    block_t      block() const { return m_block; }
    storage_kind kind() const { return m_kind; }
    explicit     operator bool() const { return static_cast<bool>(m_block); }

    void reset() noexcept;

private:
    block_t               m_block{};
    storage_kind          m_kind = storage_kind::none;
    hsa_amd_memory_pool_t m_pool{.handle = 0};
    hsa_agent_t           m_agent{.handle = 0};
    retain_mode           m_retain = retain_mode::per_replay;
};

struct snapshot_region_t
{
    size_t        size         = 0;
    void*         live_address = nullptr;
    liveness_kind liveness     = liveness_kind::tracked_allocation;
};

struct storage_segment_t
{
    size_t        size = 0;
    size_t        tier = 0;
    owned_block_t backing{};
};

struct snapshot_extent_t
{
    size_t size = 0;

    size_t region_index  = 0;
    size_t region_offset = 0;

    size_t segment_index  = 0;
    size_t segment_offset = 0;
};

struct capture_context_t
{
    hsa_agent_t           agent{};
    hsa_agent_t           cpu_agent{};
    hsa_amd_memory_pool_t gpu_pool{};
    hsa_amd_memory_pool_t pinned_pool{};
    capture_mode          mode                        = capture_mode::automatic;
    bool                  gpu_backend_available       = true;
    bool                  include_fine_grained_device = false;
};

struct storage_budgets_t
{
    size_t gpu_bytes  = 0;
    size_t host_bytes = 0;
};

// A captured set of device allocations for a single agent.
struct snapshot_t
{
    std::vector<snapshot_region_t> regions{};
    std::vector<storage_segment_t> segments{};
    std::vector<snapshot_extent_t> extents{};
    capture_status                 status{capture_status::unavailable};
    bool                           batched                 = false;  // through a batch callback
    uint64_t                       inventory_generation    = 0;      // when captured
    uint64_t                       fine_grained_generation = 0;      // when captured
    bool                           includes_fine_grained_device = false;

    bool         complete() const { return status == capture_status::complete; }
    size_t       footprint_bytes() const;
    size_t       stored_bytes(storage_kind kind) const;
    storage_kind storage() const;
};

using batch_copy_fn_t = std::function<hsa_status_t(const std::vector<blit::copy_region_t>&)>;

// The budgets snap(const capture_context_t&) places against. When the SDK chooses, the GPU budget
// is at most half of the device's memory and the host budget at most half of what the host has
// available. A mode the tool chose drops those limits, but still leaves the application 5% of the
// free device memory.
storage_budgets_t
plan_budgets(const capture_context_t&);

// Place regions against queried GPU and host budgets, in that order. A region that does not fit
// what is left of the GPU budget is cut, and the rest goes to pinned host memory. Materialize at
// most one arena per tier, and capture only after every required arena exists. Arenas are kept for
// later replays only when the mode is automatic.
snapshot_t
snap(const capture_context_t&);

// Every extent, GPU-local and pinned-host alike, is captured through one batch blit callback,
// which must finish the copy before it returns. Without a callback, extents are captured
// synchronously.
snapshot_t
snap(const capture_context_t&, const batch_copy_fn_t& batch_copy);

// A forced mode sets the other memory's budget to zero.
snapshot_t
snap(const capture_context_t&, storage_budgets_t, const batch_copy_fn_t& batch_copy = {});

// Direct-test convenience: force the nearest CPU agent's pinned HSA pool, with no size limit of the
// SDK's own, and free the arena when the snapshot is destroyed.
snapshot_t
snap(hsa_agent_t agent);

snapshot_t
snap(hsa_agent_t agent, bool include_fine_grained_device);

// Bytes of the arena kept in the pool for the agent's later replays, or 0 when none is kept.
size_t
kept_arena_bytes(hsa_amd_memory_pool_t pool, hsa_agent_t agent) noexcept;

// Frees the arena kept in the pool for the agent's later replays, if there is one.
void
release_kept_arena(hsa_amd_memory_pool_t pool, hsa_agent_t agent) noexcept;

// Copy each saved region back to its live device allocation. A region freed after snap is skipped.
// A failed copy returns false immediately because the snapshot is then only partially applied.
bool
restore(const snapshot_t& snapshot);

// Restore without reacquiring the tracker lock. The caller must hold inventory()'s read lock
// (and fine_grained_device_inventory()'s read lock when the overload below is used) and validate
// all allocation identities before copying anything, keeping those locks through restore.
bool
restore(const snapshot_t& snapshot, const memory_tracker::tracked_map_t& locked_inventory);

bool
restore(const snapshot_t&                    snapshot,
        const memory_tracker::tracked_map_t& locked_inventory,
        const memory_tracker::tracked_map_t& locked_fine_grained_inventory);

// A snapshot captured through a batch callback restores every extent through this one. Otherwise
// pinned-host extents restore synchronously first and the callback gets only the GPU-local ones,
// possibly none, so the caller still submits the target.
bool
restore(const snapshot_t& snapshot, const batch_copy_fn_t& batch_copy);

// Whether every region the snapshot captured is still allocated: one comparison unless the
// inventory changed since the capture. Call it under the inventory's lock.
bool
captured_regions_live(const snapshot_t& snapshot, const memory_tracker::tracked_map_t& inventory);

bool
captured_regions_live(const snapshot_t&                    snapshot,
                      const memory_tracker::tracked_map_t& inventory,
                      const memory_tracker::tracked_map_t& fine_grained_inventory);

// Runs `use()` under the inventory read lock if every region the snapshot captured is still
// allocated, so it can read and write them all. Returns nothing, without running it, if one was
// freed. A template, so the call does not allocate.
template <typename Use>
std::optional<hsa_status_t>
with_captured_regions(const snapshot_t& snapshot, Use&& use)
{
    if(!snapshot.complete()) return std::nullopt;
    return memory_tracker::inventory().rlock(
        [&](const memory_tracker::tracked_map_t& inventory) -> std::optional<hsa_status_t> {
            if(!snapshot.includes_fine_grained_device)
            {
                if(!captured_regions_live(snapshot, inventory)) return std::nullopt;
                return use();
            }
            return memory_tracker::fine_grained_device_inventory().rlock(
                [&](const memory_tracker::tracked_map_t& fine_inventory)
                    -> std::optional<hsa_status_t> {
                    if(!captured_regions_live(snapshot, inventory, fine_inventory))
                        return std::nullopt;
                    return use();
                });
        });
}
}  // namespace memory_snapshot
}  // namespace kernel_replay
}  // namespace rocprofiler
