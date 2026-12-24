// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file bounded_pipe.h
/// @brief A shared, bounded, fixed-latency pipe with one request in and one out per cycle.

#pragma once

#include "simdojo/components/issue_queue.h"
#include "simdojo/sim/sim_types.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>

namespace simdojo {

/// @brief A unit that several producers share: a bounded queue in front of a
/// fixed-latency delay line, admitting one request and completing one per
/// cycle, so its producers contend for its bandwidth.
///
/// @details A producer that intends to send a request first reserve()s queue
/// space, so it can tell, before committing, that the request will fit; it
/// then either accept()s the request into that space or unreserve()s it.
/// Each tick() completes the oldest request whose latency has elapsed and
/// returns it to the owner, then admits the oldest queued request into the
/// delay line. The pipe holds no reference to its owner: the owner decides
/// what a completed request means.
///
/// @code
///   producers                                            owner
///   reserve()   --> +---------------+     +------------+
///   accept()    --> | queue (depth) | --> | delay line | --> tick() returns
///   unreserve() --> |               |     | (latency)  |     one completed request
///                   +---------------+     +------------+
/// @endcode
///
/// Cycles count the owning component's clock. The owner tick()s the pipe at
/// most once per cycle, so successive tick() calls pass strictly increasing
/// cycles; a second tick() in one cycle would admit a request a cycle early.
/// A request admitted in cycle c completes in c + latency at the earliest. tick()
/// admits after it completes, so the earliest cycle a request accepted in
/// cycle c can be admitted is c if it was accepted before that cycle's tick(),
/// or c + 1 if after it. These are lower bounds: each tick() admits only the
/// oldest queued request, so older queued requests, or cycles the owner does
/// not tick(), delay admission and completion further.
///
/// The pipe is not thread-safe: its owner and all of its producers must run in
/// one simulation partition, on one thread.
///
/// @tparam T Request type. It must be movable.
template <typename T> class BoundedPipe {
public:
  /// @param latency Cycles from admission to completion; positive.
  /// @param depth Requests the queue holds, reserved ones included; positive.
  BoundedPipe(uint32_t latency, uint32_t depth) : latency_(latency), depth_(depth) {
    assert(latency > 0 && depth > 0 && "a bounded pipe needs a positive latency and depth");
  }

  /// @brief Whether another request would still fit the queue.
  bool has_room() const { return queue_.size() + reserved_ < depth_; }
  /// @brief Hold queue space for a request until it is accepted or released.
  /// @pre has_room().
  void reserve() {
    assert(has_room() && "reserving space the queue does not have");
    ++reserved_;
  }
  /// @brief Release the space of a reserved request that will not be sent.
  void unreserve() {
    assert(reserved_ > 0 && "releasing space that was not reserved");
    --reserved_;
  }
  /// @brief Queue @p request in space reserve() held for it.
  void accept(T request) {
    assert(reserved_ > 0 && "accepting a request without reserved space");
    --reserved_;
    queue_.push_back(std::move(request));
  }

  /// @brief Run one cycle: complete one request, then admit one.
  /// @details At most one request completes per call, even when several are
  /// ready because the owner skipped cycles; the rest complete in later calls.
  /// @param cycle The owner's current cycle, greater than the previous call's.
  /// @returns The request whose latency elapsed by @p cycle, oldest first, if any.
  std::optional<T> tick(uint64_t cycle) {
    std::optional<T> completed;
    // Compare admission cycles so a deadline beyond kMaxCycle stays pending.
    if (cycle >= latency_ && in_flight_.ready(cycle - latency_)) {
      completed.emplace(in_flight_.pop());
    }
    if (!queue_.empty()) {
      in_flight_.push(std::move(queue_.front()), cycle);
      queue_.pop_front();
    }
    return completed;
  }

  /// @brief Whether no accepted request is queued or in flight.
  bool empty() const { return queue_.empty() && in_flight_.empty(); }

  /// @brief The first cycle after @p cycle whose tick() does anything, or
  /// kMaxCycle if no such cycle is representable.
  /// @details Every tick() before it neither admits nor completes a request,
  /// so an owner whose tick of @p cycle has run may skip to it. A queued
  /// request is admitted on the next tick.
  /// @code
  ///   queued request          -> cycle + 1
  ///   only in flight          -> max(cycle + 1, oldest one's completion cycle)
  ///   empty or beyond range   -> kMaxCycle
  /// @endcode
  uint64_t next_event_cycle(uint64_t cycle) const {
    if (cycle == kMaxCycle) {
      return kMaxCycle;
    }
    if (!queue_.empty()) {
      return cycle + 1;
    }
    const uint64_t admitted = in_flight_.next_ready_cycle();
    if (admitted > kMaxCycle - latency_) {
      return kMaxCycle;
    }
    return std::max(cycle + 1, admitted + latency_);
  }

  /// @brief Cycles from admission to completion.
  uint32_t latency() const { return latency_; }
  /// @brief Requests the queue holds, reserved ones included.
  uint32_t depth() const { return depth_; }

private:
  std::deque<T> queue_; ///< Accepted, waiting for admission.
  /// All requests have the same latency, so the queue stores admission cycles.
  IssueQueue<T> in_flight_;
  uint32_t reserved_ = 0; ///< Space held for requests not yet accepted.
  const uint32_t latency_;
  const uint32_t depth_;
};

} // namespace simdojo
