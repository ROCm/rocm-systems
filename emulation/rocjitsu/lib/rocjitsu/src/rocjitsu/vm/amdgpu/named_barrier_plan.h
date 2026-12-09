// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace rocjitsu {

inline constexpr size_t kMaxNamedBarrierCodeWords = 1024;
inline constexpr unsigned kMaxNamedBarrierWaves = 16;

struct NamedBarrierSite {
  unsigned wave;
  uint64_t pc;
  unsigned barrier;
  bool operator==(const NamedBarrierSite &) const = default;
};

struct NamedBarrierPlan {
  struct Wait {
    NamedBarrierSite site;
    std::vector<NamedBarrierSite> releases;
  };
  std::vector<Wait> waits;
};

// Exact synchronization paths for a bounded, acyclic wave32 kernel.
// Null means the dispatch needs the ordinary observed-round policy.
std::shared_ptr<const NamedBarrierPlan> analyze_named_barriers(std::span<const uint32_t> code,
                                                               uint64_t entry, unsigned waves,
                                                               unsigned allocated,
                                                               std::span<const std::byte> kernarg);
} // namespace rocjitsu
