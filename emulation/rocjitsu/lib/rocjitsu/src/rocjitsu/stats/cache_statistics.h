// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/statistics.h"

#include <array>
#include <cstdint>

namespace rocjitsu {

/// @brief Optional cache read accounting, bound while the owning cache is quiescent.
/// @details Requests count incoming spans, while classifications count controller
/// chunks. L1 vector spans follow coalescing; scalar dword loads classify dword
/// chunks; L2 and scalar byte loads classify line chunks. A failed admission can
/// leave a request unclassified, and a classified miss can subsequently retry.
/// These observations describe the functional cache model, not silicon counters.
class CacheStatistics {
public:
  void bind(const stats::ScopeHandle &scope) {
    *this = CacheStatistics{};
    if (!scope)
      return;
    requests_ = scope->value.counter("cache.read_requests", "requests",
                                     "Nonempty incoming read spans attempted, including retries");
    bytes_ =
        scope->value.counter("cache.read_bytes", "bytes", "Bytes in attempted incoming read spans");
    hits_ = scope->value.counter("cache.read_hit_chunks", "chunks",
                                 "Demand chunks served by resident bytes");
    misses_ = scope->value.counter(
        "cache.read_miss_chunks", "chunks",
        "Demand lookups without usable resident bytes, including retried misses");
    bypasses_ =
        scope->value.counter("cache.read_bypass_chunks", "chunks",
                             "Demand chunks bypassing cache lookup or forcing coherent refetch");
    unavailable_probes_ = scope->value.counter("cache.peer_probe_unavailable", "requests",
                                               "Peer probes refused before resident-byte lookup");
    constexpr std::array bounds{1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024., 4096.};
    sizes_ = scope->value.histogram("cache.read_size", "bytes",
                                    "Attempted incoming read span sizes", bounds);
    observe_requests_ = requests_ || bytes_ || sizes_;
  }

  bool observes_cached_reads() const noexcept { return observe_requests_ || hits_; }
  bool observes_uncached_reads() const noexcept { return observe_requests_ || bypasses_; }

  void request(uint64_t bytes) const noexcept {
    if (!observe_requests_ || bytes == 0)
      return;
    if (requests_)
      requests_->value.increment();
    if (bytes_)
      bytes_->value.add(bytes);
    if (sizes_)
      sizes_->value.observe(static_cast<double>(bytes));
  }

  void hit(uint64_t chunks = 1) const noexcept {
    if (hits_)
      hits_->value.add(chunks);
  }

  void miss() const noexcept {
    if (misses_)
      misses_->value.increment();
  }

  void bypass(uint64_t chunks = 1) const noexcept {
    if (bypasses_)
      bypasses_->value.add(chunks);
  }

  void peer_probe_unavailable() const noexcept {
    if (unavailable_probes_)
      unavailable_probes_->value.increment();
  }

private:
  stats::CounterHandle requests_;
  stats::CounterHandle bytes_;
  stats::CounterHandle hits_;
  stats::CounterHandle misses_;
  stats::CounterHandle bypasses_;
  stats::CounterHandle unavailable_probes_;
  stats::HistogramHandle sizes_;
  bool observe_requests_ = false;
};

} // namespace rocjitsu
