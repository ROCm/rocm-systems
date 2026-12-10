// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file local_event_queue.h
/// @brief Typed events processed together on a component's clock edges.

#pragma once

#include "simdojo/sim/sim_types.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <utility>
#include <vector>

namespace simdojo {

/// @brief Scheduling metadata and the value delivered when the event fires.
/// @tparam Key A tick, domain cycle, or a time followed by tie-break fields.
template <typename T, typename Key = Tick> struct Scheduled {
  Key time;
  [[no_unique_address]] T value;
};

/// @brief Pending work local to one component on one simulation partition.
/// @details The owner schedules an engine event for the earliest time and
/// drains due entries in its callback. This allows subcomponents sharing an
/// edge to use value types and static dispatch. Only the key is compared.
/// Include an explicit tie-break in the key when order matters.
template <typename T, typename Key = Tick> class LocalEventQueue {
public:
  using Entry = Scheduled<T, Key>;

  bool empty() const { return entries_.empty(); }
  std::size_t size() const { return entries_.size(); }
  void clear() { entries_.clear(); }
  void reserve(std::size_t capacity) { entries_.reserve(capacity); }
  const Entry &front() const {
    assert(!empty());
    return entries_.front();
  }

  void push(Key time, T value) {
    entries_.push_back({std::move(time), std::move(value)});
    std::push_heap(entries_.begin(), entries_.end(), later);
  }

  Entry pop() {
    assert(!empty());
    std::pop_heap(entries_.begin(), entries_.end(), later);
    Entry entry = std::move(entries_.back());
    entries_.pop_back();
    return entry;
  }

private:
  static bool later(const Entry &a, const Entry &b) { return a.time > b.time; }

  std::vector<Entry> entries_;
};

} // namespace simdojo
