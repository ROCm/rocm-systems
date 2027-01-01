/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

#ifndef HSA_RUNTIME_CORE_INC_INTERCEPT_QUEUE_LOGIC_H_
#define HSA_RUNTIME_CORE_INC_INTERCEPT_QUEUE_LOGIC_H_

#include <cstdint>

// Pure decision logic for InterceptQueue::Submit, factored out so it can be unit
// tested without the HSA runtime or a GPU (regression coverage for the retry/overflow fix).
namespace rocr {
namespace core {
namespace intercept_queue_logic {

struct SubmitPlan {
  // Number of (non-marker) packets to copy to the wrapped queue this iteration.
  uint64_t submitted_count;
  // Whether a fresh retry barrier must be inserted to drain the remaining packets.
  bool insert_retry_barrier;
};

// The read index slot accounting should use. The hardware read index can lag behind a retry
// barrier that already completed, so the index the runtime recorded when the barrier retired
// (retired_upto) is used when it lies in (read, write]. A retired index at or below read adds
// nothing, and one above write cannot be right for this snapshot, so both are ignored.
inline uint64_t EffectiveRead(uint64_t read, uint64_t write, uint64_t retired_upto) {
  return (retired_upto > read && retired_upto <= write) ? retired_upto : read;
}

// Decide how many packets fit now and whether a retry barrier is needed. write/read are read
// non-atomically, so a transient read > write is clamped to "queue full" (no underflow/OOB).
inline SubmitPlan PlanSubmit(uint64_t write, uint64_t read, uint64_t qsize, uint64_t count,
                             uint64_t marker_count, bool pending_retry_point,
                             bool overflow_nonempty) {
  uint64_t inflight = (write >= read) ? (write - read) : qsize;
  if (inflight > qsize) inflight = qsize;
  uint64_t free_slots = qsize - inflight;

  const uint64_t non_marker = count - marker_count;
  uint64_t submitted_count = non_marker;

  if (submitted_count >= qsize) {
    // Submit what fits, always reserving one slot so a replacement retry barrier can be
    // placed once a pending barrier completes (saturating: free_slots may be 0).
    submitted_count = (free_slots > 1) ? (free_slots - 1) : 0;
  } else if (free_slots < submitted_count + 1) {
    // Out of space: prefer all-or-nothing, but when draining overflow submit what fits.
    // Always reserve one slot for a retry barrier (even if one is already pending, so
    // packets written after it cannot fill the ring and block the replacement barrier).
    // Require strictly more than 2 free slots so at least one data packet is drained
    // beyond the reserved barrier slot.
    submitted_count = (overflow_nonempty && free_slots > 2) ? (free_slots - 1) : 0;
  }

  // packets[] has exactly non_marker non-marker entries; never copy more than that.
  if (submitted_count > non_marker) submitted_count = non_marker;

  // Need a replacement barrier only when packets remain, none is pending, and a slot is
  // free (a completed-but-unread barrier may still occupy its slot).
  const bool insert_retry_barrier =
      submitted_count < non_marker && !pending_retry_point && free_slots >= 1;

  return SubmitPlan{submitted_count, insert_retry_barrier};
}

}  // namespace intercept_queue_logic
}  // namespace core
}  // namespace rocr

#endif  // HSA_RUNTIME_CORE_INC_INTERCEPT_QUEUE_LOGIC_H_
