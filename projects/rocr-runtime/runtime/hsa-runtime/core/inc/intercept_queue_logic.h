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
  // Packets remain, none is pending and no barrier can be inserted: nothing on the device will
  // wake this queue, so the caller must arrange its own wake-up. Reachable only while
  // retired_slots hides slots the read index has already released (see PlanSubmit).
  // InterceptQueue::EnsureDrainWakeup() re-derives this from overflow_ and the retry flag
  // after the whole rewrite; the field documents and tests the planner's side of that contract.
  bool needs_wakeup;
};

// Read index to plan with. A completed retry barrier (barrier bit set) proves every packet up
// to and including it was consumed, while the hardware read index may not show that yet.
// retired_upto is one past the last completed retry barrier; it is ignored once the read index
// has caught up, and a value beyond write cannot be valid.
inline uint64_t EffectiveReadIndex(uint64_t read, uint64_t retired_upto, uint64_t write) {
  return (retired_upto > read && retired_upto <= write) ? retired_upto : read;
}

// Free slots between write and read. write/read are read non-atomically, so a transient
// read > write is clamped to "queue full" (no underflow/OOB).
inline uint64_t FreeSlots(uint64_t write, uint64_t read, uint64_t qsize) {
  uint64_t inflight = (write >= read) ? (write - read) : qsize;
  if (inflight > qsize) inflight = qsize;
  return qsize - inflight;
}

// Decide how many packets fit now and whether a retry barrier is needed.
//
// Wake-up invariant: while packets wait in overflow_ and no retry barrier is pending, a plan
// always sees a free slot, so it can arm a barrier. Only this planner (under the queue lock)
// advances the write index and the read index never moves back, so it is enough that every
// plan leaves one spare slot free as seen through the read index it used. The one exception
// is a barrier that takes the last free slot; its completion then frees its slot through
// EffectiveReadIndex. Without the spare, a retry barrier completing while top-ups made behind
// it filled the ring, with a read index that lags the command processor, leaves the
// completion handler with a full ring and nothing that will ever wake it again.
//
// retired_slots caps the free slots. The HSA System Architecture specification (Queues) lets
// a producer write a slot only once read_index has passed it and its format field reads
// INVALID. The packet processor normally stores the INVALID header of a consumed packet before
// it moves the read index past it, but rarely (about 1e-7 per packet on MI250) that store
// becomes visible only after the read index has moved, and a retired retry barrier may be
// counted as free before its own INVALID store lands. A header written into such a slot is
// overwritten by the late INVALID store, which leaves a hole the processor waits at forever.
// The caller passes the number of consecutive slots at the write index whose header already
// reads INVALID.
inline SubmitPlan PlanSubmit(uint64_t write, uint64_t read, uint64_t qsize, uint64_t count,
                             uint64_t marker_count, bool pending_retry_point,
                             bool overflow_nonempty, uint64_t retired_slots = UINT64_MAX) {
  uint64_t free_slots = FreeSlots(write, read, qsize);
  if (retired_slots < free_slots) free_slots = retired_slots;

  const uint64_t non_marker = count - marker_count;
  uint64_t submitted_count = non_marker;

  // Slots this plan leaves unused: the spare, plus the slot of the retry barrier when one is
  // inserted (none is while a retry is pending).
  const uint64_t reserve = pending_retry_point ? 1 : 2;

  if (submitted_count >= qsize) {
    // Submit what fits, keeping the reserve (saturating: free_slots may be 0).
    submitted_count = (free_slots > reserve) ? (free_slots - reserve) : 0;
  } else if (free_slots < submitted_count + 1) {
    // Out of space: prefer all-or-nothing, but when draining overflow submit what fits.
    // Require strictly more free slots than the reserve so at least one data packet is
    // actually drained.
    submitted_count = (overflow_nonempty && free_slots > reserve) ? (free_slots - reserve) : 0;
  }

  // packets[] has exactly non_marker non-marker entries; never copy more than that.
  if (submitted_count > non_marker) submitted_count = non_marker;

  // Need a replacement barrier only when packets remain, none is pending, and a slot is
  // free. The barrier may take the last free slot: refusing would leave the remaining packets
  // with no wake-up at all.
  const bool insert_retry_barrier =
      submitted_count < non_marker && !pending_retry_point && free_slots >= 1;

  const bool needs_wakeup =
      submitted_count < non_marker && !pending_retry_point && !insert_retry_barrier;

  return SubmitPlan{submitted_count, insert_retry_barrier, needs_wakeup};
}

}  // namespace intercept_queue_logic
}  // namespace core
}  // namespace rocr

#endif  // HSA_RUNTIME_CORE_INC_INTERCEPT_QUEUE_LOGIC_H_
