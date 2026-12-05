// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"

namespace rocjitsu::amdgpu {

/// Uniform local allocation permissions published by one frontend binding.
class VmLocalGrants {
public:
  VmLocalGrants(uint64_t identity, std::shared_ptr<const std::atomic<uint64_t>> publication,
                std::function<VmLocalGrant(uint64_t, size_t)> lookup)
      : identity_(identity), publication_(std::move(publication)), lookup_(std::move(lookup)) {}

  const std::atomic<uint64_t> *publication() const { return publication_.get(); }

  std::optional<uint64_t> generation(uint64_t address, size_t size) const {
    if (const auto *grant = find(address, size)) {
      return grant->generation;
    }
    return std::nullopt;
  }

  const VmLocalGrant *find(uint64_t address, size_t size) const {
    if (!publication_ || !size) {
      return nullptr;
    }
    const uint64_t epoch = publication_->load(std::memory_order_acquire);
    if (epoch == UINT64_MAX) {
      return nullptr;
    }
    auto &cache = thread_cache();
    // Adjacent cache levels usually check subspans of the same allocation.
    if (cache.last.covers(identity_, epoch, address, size)) {
      return &cache.last.grant;
    }
    return find_other(cache, epoch, address, size);
  }

  /// Probe cached grants only. A miss never invokes the frontend.
  bool cached_covers(uint64_t address, size_t size) const {
    if (!publication_ || !size)
      return false;
    const uint64_t epoch = publication_->load(std::memory_order_acquire);
    if (epoch == UINT64_MAX)
      return false;
    auto &cache = thread_cache();
    return cache.last.covers(identity_, epoch, address, size) ||
           cache.recall(identity_, epoch, address, size);
  }

private:
  struct Entry {
    uint64_t identity = 0, epoch = 0;
    VmLocalGrant grant;

    bool covers(uint64_t id, uint64_t generation, uint64_t address, size_t size) const {
      return identity == id && epoch == generation && address >= grant.begin &&
             address < grant.end && size <= grant.end - address;
    }
  };

  struct Cache {
    Entry last;
    std::array<Entry, 8> entries;
    unsigned next = 0;

    bool recall(uint64_t identity, uint64_t epoch, uint64_t address, size_t size) {
      for (const auto &entry : entries) {
        if (entry.covers(identity, epoch, address, size)) {
          last = entry;
          return true;
        }
      }
      return false;
    }
  };

  static Cache &thread_cache() {
    static thread_local Cache cache{};
    return cache;
  }

  RJ_NOINLINE const VmLocalGrant *find_other(Cache &cache, uint64_t epoch, uint64_t address,
                                             size_t size) const {
    if (cache.recall(identity_, epoch, address, size)) {
      return &cache.last.grant;
    }
    if (!lookup_) {
      return nullptr;
    }
    const auto grant = lookup_(address, size);
    if (!grant.end || address < grant.begin || address >= grant.end || size > grant.end - address) {
      return nullptr;
    }
    cache.last = cache.entries[cache.next++ % cache.entries.size()] = {identity_, epoch, grant};
    return &cache.last.grant;
  }

  const uint64_t identity_;
  const std::shared_ptr<const std::atomic<uint64_t>> publication_;
  const std::function<VmLocalGrant(uint64_t, size_t)> lookup_;
};

} // namespace rocjitsu::amdgpu
