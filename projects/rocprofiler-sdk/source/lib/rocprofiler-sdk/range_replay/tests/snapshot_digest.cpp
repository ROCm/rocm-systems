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

// Snapshot digests and the close-time allocation check, the two pieces of host replay that decide
// divergence_count and ALLOCATION_CHANGED_IN_RANGE without touching a device.

#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_snapshot.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_tracker.hpp"
#include "lib/rocprofiler-sdk/range_replay/digest.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rr = rocprofiler::range_replay;

namespace
{
namespace memory_snapshot = rocprofiler::kernel_replay::memory_snapshot;
using snapshot_t          = memory_snapshot::snapshot_t;

// A snapshot frees its storage through the HSA table. The copies below are test memory, not HSA
// memory, so the table's free does nothing while one of these snapshots exists.
struct pool_free_disabled
{
    pool_free_disabled()
    : m_saved{std::exchange(
          rocprofiler::hsa::get_amd_ext_table()->hsa_amd_memory_pool_free_fn,
          +[](void*) { return HSA_STATUS_SUCCESS; })}
    {}
    ~pool_free_disabled()
    {
        rocprofiler::hsa::get_amd_ext_table()->hsa_amd_memory_pool_free_fn = m_saved;
    }

    pool_free_disabled(const pool_free_disabled&)            = delete;
    pool_free_disabled& operator=(const pool_free_disabled&) = delete;

private:
    decltype(rocprofiler::hsa::hsa_amd_ext_table_t::hsa_amd_memory_pool_free_fn) m_saved = nullptr;
};

// A complete snapshot of `regions`, stored the way snap(hsa_agent_t) stores one: every copy in one
// pinned-host segment. `pieces` cuts each copy into that many extents, listed last piece first.
struct host_snapshot_t
{
    // Declared in this order so the snapshot goes first, while its storage and the disabled free
    // still exist.
    std::unique_ptr<pool_free_disabled> free_disabled = std::make_unique<pool_free_disabled>();
    std::unique_ptr<std::byte[]>        storage       = {};
    snapshot_t                          snapshot      = {};
};

host_snapshot_t
make_snapshot(const std::vector<std::pair<void*, std::string>>& regions, size_t pieces = 1)
{
    auto total = size_t{0};
    for(const auto& region : regions)
        total += region.second.size();

    auto out            = host_snapshot_t{};
    out.storage         = std::make_unique<std::byte[]>(total);
    out.snapshot.status = memory_snapshot::capture_status::complete;
    out.snapshot.segments.push_back(memory_snapshot::storage_segment_t{
        total,
        0,
        memory_snapshot::owned_block_t{memory_snapshot::block_t{total, out.storage.get()},
                                       memory_snapshot::storage_kind::pinned_host,
                                       hsa_amd_memory_pool_t{.handle = 0},
                                       hsa_agent_t{.handle = 1},
                                       memory_snapshot::retain_mode::per_replay}});

    auto offset = size_t{0};
    for(const auto& [addr, contents] : regions)
    {
        const auto index = out.snapshot.regions.size();
        out.snapshot.regions.push_back(memory_snapshot::snapshot_region_t{
            contents.size(), addr, memory_snapshot::liveness_kind::tracked_allocation});
        std::memcpy(out.storage.get() + offset, contents.data(), contents.size());

        const auto step = (contents.size() + pieces - 1) / pieces;
        for(auto piece = pieces; piece-- > 0;)
        {
            const auto begin = std::min(piece * step, contents.size());
            const auto end   = std::min(begin + step, contents.size());
            if(begin == end) continue;
            out.snapshot.extents.push_back(
                memory_snapshot::snapshot_extent_t{end - begin, index, begin, 0, offset + begin});
        }
        offset += contents.size();
    }
    return out;
}

// Arbitrary distinct device addresses. Never dereferenced: the digest reads the stored copy and
// only sorts on the device address.
void* const ADDR_LOW  = reinterpret_cast<void*>(uintptr_t{0x1000});
void* const ADDR_MID  = reinterpret_cast<void*>(uintptr_t{0x2000});
void* const ADDR_HIGH = reinterpret_cast<void*>(uintptr_t{0x3000});
}  // namespace

// ---------------------------------------------------------------------------
// Snapshot digests
// ---------------------------------------------------------------------------

// The snapshot inventory is unordered, so two snapshots of the same regions can enumerate them in
// different orders. Digests are ordered by device address so the comparison is positional; without
// that, a reordered inventory would report every region as divergent.
TEST(range_replay_snapshot_digest, digests_are_ordered_by_device_address)
{
    const auto forward =
        make_snapshot({{ADDR_LOW, "alpha"}, {ADDR_MID, "beta"}, {ADDR_HIGH, "gamma"}});
    const auto shuffled =
        make_snapshot({{ADDR_HIGH, "gamma"}, {ADDR_LOW, "alpha"}, {ADDR_MID, "beta"}});

    const auto forward_digests  = rr::snapshot_digests(forward.snapshot);
    const auto shuffled_digests = rr::snapshot_digests(shuffled.snapshot);

    ASSERT_EQ(forward_digests.size(), 3u);
    EXPECT_EQ(forward_digests, shuffled_digests);
    EXPECT_EQ(rocprofiler::range_replay::digest::count_divergent(forward_digests, shuffled_digests),
              0u);
}

// A region whose contents changed between the application's execution and the last replayed pass is
// reported, and only that region: the count is what CLOSE hands the tool as divergence_count.
TEST(range_replay_snapshot_digest, only_changed_regions_are_counted_as_divergent)
{
    const auto before =
        make_snapshot({{ADDR_LOW, "alpha"}, {ADDR_MID, "beta"}, {ADDR_HIGH, "gamma"}});
    const auto after =
        make_snapshot({{ADDR_HIGH, "gamma"}, {ADDR_MID, "BETA"}, {ADDR_LOW, "alpha"}});

    EXPECT_EQ(rocprofiler::range_replay::digest::count_divergent(
                  rr::snapshot_digests(before.snapshot), rr::snapshot_digests(after.snapshot)),
              1u);
}

// A copy can be stored in several pieces, and a piece can sit anywhere in the storage. The digest
// of a region is the digest of its bytes in region order, however they were cut.
TEST(range_replay_snapshot_digest, a_region_stored_in_pieces_digests_like_one_piece)
{
    const auto regions = std::vector<std::pair<void*, std::string>>{
        {ADDR_LOW, "alpha-alpha-alpha"}, {ADDR_MID, "beta"}, {ADDR_HIGH, "gamma-gamma"}};
    const auto whole = make_snapshot(regions);
    const auto cut   = make_snapshot(regions, 3);

    ASSERT_GT(cut.snapshot.extents.size(), whole.snapshot.extents.size());
    EXPECT_EQ(rr::snapshot_digests(whole.snapshot), rr::snapshot_digests(cut.snapshot));
}

// A region that was freed before the capture read it has no copy. It is left out, so the two
// snapshots no longer describe the same regions and every region counts as divergent.
TEST(range_replay_snapshot_digest, a_region_retired_before_capture_has_no_digest)
{
    const auto before =
        make_snapshot({{ADDR_LOW, "alpha"}, {ADDR_MID, "beta"}, {ADDR_HIGH, "gamma"}});
    auto after = make_snapshot({{ADDR_LOW, "alpha"}, {ADDR_MID, "beta"}, {ADDR_HIGH, "gamma"}});
    after.snapshot.regions[1].liveness = memory_snapshot::liveness_kind::retired;

    const auto after_digests = rr::snapshot_digests(after.snapshot);
    EXPECT_EQ(after_digests.size(), 2u);
    EXPECT_EQ(rocprofiler::range_replay::digest::count_divergent(
                  rr::snapshot_digests(before.snapshot), after_digests),
              3u);
}

TEST(range_replay_snapshot_digest, an_empty_snapshot_digests_to_nothing)
{
    EXPECT_TRUE(rr::snapshot_digests(snapshot_t{}).empty());
}

// The entry snapshot is restored into whatever lives at its addresses at close, so the close-time
// check has to tell a surviving allocation from one that was freed and allocated again at the same
// address. A list of base pointers cannot: it is identical in both cases.
namespace
{
namespace mt = rocprofiler::kernel_replay::memory_tracker;

constexpr auto kAgent      = hsa_agent_t{.handle = 1};
constexpr auto kOtherAgent = hsa_agent_t{.handle = 2};

mt::alloc_info_t
allocation(size_t size, uint64_t lifetime, hsa_agent_t agent = kAgent)
{
    return mt::alloc_info_t{size, agent, lifetime};
}
}  // namespace

TEST(range_replay_snapshot_digest, unchanged_allocations_match_the_entry_snapshot)
{
    const auto entry =
        mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)}, {ADDR_MID, allocation(8192, 2)}};
    EXPECT_TRUE(mt::allocations_match(kAgent, entry, entry));
    EXPECT_TRUE(mt::allocations_match(kAgent, mt::tracked_map_t{}, mt::tracked_map_t{}));
}

TEST(range_replay_snapshot_digest, a_freed_address_allocated_again_is_a_different_allocation)
{
    const auto entry = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)}};
    // Same address and same size: the pointer list is unchanged, the allocation is not.
    const auto reused = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 7)}};
    EXPECT_FALSE(mt::allocations_match(kAgent, entry, reused));
}

TEST(range_replay_snapshot_digest, an_address_reused_at_another_size_does_not_match)
{
    const auto entry   = mt::tracked_map_t{{ADDR_LOW, allocation(8192, 1)}};
    const auto smaller = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 7)}};
    EXPECT_FALSE(mt::allocations_match(kAgent, entry, smaller));
}

TEST(range_replay_snapshot_digest, an_allocation_made_or_freed_in_the_range_does_not_match)
{
    const auto entry =
        mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)}, {ADDR_MID, allocation(4096, 2)}};
    const auto added = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)},
                                         {ADDR_MID, allocation(4096, 2)},
                                         {ADDR_HIGH, allocation(4096, 3)}};
    const auto freed = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)}};
    EXPECT_FALSE(mt::allocations_match(kAgent, entry, added));
    EXPECT_FALSE(mt::allocations_match(kAgent, entry, freed));
}

TEST(range_replay_snapshot_digest, another_agents_allocations_are_not_compared)
{
    const auto entry = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)}};
    const auto now   = mt::tracked_map_t{{ADDR_LOW, allocation(4096, 1)},
                                         {ADDR_HIGH, allocation(4096, 9, kOtherAgent)}};
    EXPECT_TRUE(mt::allocations_match(kAgent, entry, now));
}
