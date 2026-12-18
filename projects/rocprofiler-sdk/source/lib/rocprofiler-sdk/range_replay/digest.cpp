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

#include "lib/rocprofiler-sdk/range_replay/digest.hpp"
#include "lib/common/environment.hpp"

#include <algorithm>
#include <tuple>
#include <utility>
#include <vector>

namespace rocprofiler
{
namespace range_replay
{
namespace digest
{
// FNV-1a. Equal bytes hash equal, so a mismatch means the region changed. A match is not a proof
// the bytes are identical; the check reports how many regions differ, which is enough to say the
// passes did not end in the same state.
uint64_t
hash_bytes(const void* data, size_t size)
{
    constexpr uint64_t offset_basis = 14695981039346656037ULL;
    return hash_bytes(data, size, offset_basis);
}

uint64_t
hash_bytes(const void* data, size_t size, uint64_t hash)
{
    constexpr uint64_t prime = 1099511628211ULL;

    if(data == nullptr) return hash;

    const auto* bytes = static_cast<const uint8_t*>(data);
    for(size_t i = 0; i < size; ++i)
    {
        hash ^= bytes[i];
        hash *= prime;
    }
    return hash;
}

size_t
count_divergent(const region_digests_t& lhs, const region_digests_t& rhs)
{
    if(lhs.size() != rhs.size()) return std::max(lhs.size(), rhs.size());

    size_t divergent = 0;
    for(size_t i = 0; i < lhs.size(); ++i)
        if(lhs[i] != rhs[i]) ++divergent;
    return divergent;
}
}  // namespace digest

digest::region_digests_t
snapshot_digests(const kernel_replay::memory_snapshot::snapshot_t& snapshot)
{
    namespace memory_snapshot = kernel_replay::memory_snapshot;

    // A region's copy can be stored in several pieces. Hash them in the order they sit in the
    // region, so the digest does not depend on where the pieces were placed.
    auto extents = std::vector<const memory_snapshot::snapshot_extent_t*>{};
    extents.reserve(snapshot.extents.size());
    for(const auto& extent : snapshot.extents)
        extents.emplace_back(&extent);
    std::sort(extents.begin(), extents.end(), [](const auto* lhs, const auto* rhs) {
        return std::tie(lhs->region_index, lhs->region_offset) <
               std::tie(rhs->region_index, rhs->region_offset);
    });

    auto hashes = std::vector<uint64_t>(snapshot.regions.size(), digest::hash_bytes(nullptr, 0));
    for(const auto* extent : extents)
    {
        const auto& backing = snapshot.segments.at(extent->segment_index).backing;
        if(backing.kind() != memory_snapshot::storage_kind::pinned_host) continue;
        const auto* bytes = static_cast<const std::byte*>(backing.block().data);
        auto&       hash  = hashes.at(extent->region_index);
        hash              = digest::hash_bytes(bytes + extent->segment_offset, extent->size, hash);
    }

    // A region freed before the capture read it has no copy to hash.
    auto keyed = std::vector<std::pair<const void*, uint64_t>>{};
    keyed.reserve(snapshot.regions.size());
    for(size_t i = 0; i < snapshot.regions.size(); ++i)
    {
        const auto& region = snapshot.regions[i];
        if(region.liveness == memory_snapshot::liveness_kind::retired) continue;
        keyed.emplace_back(region.live_address, hashes[i]);
    }

    std::sort(keyed.begin(), keyed.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });

    auto out = digest::region_digests_t{};
    out.reserve(keyed.size());
    for(const auto& [addr, hash] : keyed)
        out.emplace_back(hash);
    return out;
}

bool
divergence_check_enabled()
{
    static const bool _enabled = common::get_env("ROCPROFILER_RANGE_REPLAY_VERIFY", false);
    return _enabled;
}
}  // namespace range_replay
}  // namespace rocprofiler
