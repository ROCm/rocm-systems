// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/statistics_metrics.h"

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
  void bind(const stats::ScopeHandle &scope);

  bool observes_uncached_reads() const noexcept { return observe_requests_ || bypasses_; }

  void request(uint64_t bytes) const noexcept {
    if (!observe_requests_ || bytes == 0) {
      return;
    }
    if (requests_) {
      requests_->value.increment();
    }
    if (bytes_) {
      bytes_->value.add(bytes);
    }
    if (sizes_) {
      sizes_->value.observe(static_cast<double>(bytes));
    }
  }

  void hit(uint64_t chunks = 1) const noexcept {
    if (hits_) {
      hits_->value.add(chunks);
    }
  }

  void miss() const noexcept {
    if (misses_) {
      misses_->value.increment();
    }
  }

  void bypass(uint64_t chunks = 1) const noexcept {
    if (bypasses_) {
      bypasses_->value.add(chunks);
    }
  }

  void peer_probe_unavailable() const noexcept {
    if (unavailable_probes_) {
      unavailable_probes_->value.increment();
    }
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
