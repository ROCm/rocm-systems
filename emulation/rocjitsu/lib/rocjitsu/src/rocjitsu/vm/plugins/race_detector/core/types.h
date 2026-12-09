// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/dim3d.h"
#include "rocjitsu/vm/plugins/race_detector/core/lds_stored_bytes.h"
#include <algorithm>
#include <compare>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// Identifies a wave (SIMD execution unit) within a workgroup. Wave 0 runs
/// lanes [0, waveSize), wave 1 runs [waveSize, 2*waveSize), and so on.
/// Strongly typed to prevent accidental mixing with lane indices, register
/// indices, or event IDs.
struct WaveId {
  int value;
  bool operator==(WaveId o) const { return value == o.value; }
  bool operator!=(WaveId o) const { return value != o.value; }
  bool operator<(WaveId o) const { return value < o.value; }
};

/// Identifies a memory event within a workgroup. Each memory instruction
/// (LDS read/write, global load/store) creates an event via
/// RaceDetector::allocateEventId(). The event ID is used to track the event
/// through its lifecycle: registration, wave-local completion, and barrier
/// retirement. Strongly typed to prevent accidental mixing with wave IDs,
/// register indices, or byte addresses.
struct EventId {
  static constexpr int kInvalidValue = -1;

  int value = kInvalidValue;

  bool isValid() const { return value != kInvalidValue; }
  bool operator==(EventId o) const { return value == o.value; }
  bool operator!=(EventId o) const { return value != o.value; }
  bool operator<(EventId o) const { return value < o.value; }
};

/// Identifies one round of one barrier within a workgroup: the signals counted
/// between two completions. Waves release into a round when they signal it and
/// acquire it when they pass the wait it released.
struct BarrierRoundId {
  uint8_t barrier = 0;     ///< The simulator's completion bit for the barrier.
  uint32_t namedId = 0;    ///< Named barrier ID, or 0.
  uint64_t generation = 0; ///< Distinguishes successive rounds of one barrier.

  auto operator<=>(const BarrierRoundId &) const = default;
};

/// An LDS barrier cell is one 64-bit LDS word (CDNA5 ISA 11.2.2, Table 70).
inline constexpr int kBarrierCellBytes = 8;

/// How a wave arrived at an LDS barrier cell (CDNA5 ISA 11.2.2), which
/// determines the pending operations the arrival is ordered after. Mirrors
/// amdgpu::LdsBarrierArrivalObservation::Source.
enum class BarrierCellArrival {
  /// ds_atomic_barrier_arrive_rtn_b64: in order with the wave's DS operations
  /// and the LDS lanes of its FLAT operations (CDNA5 ISA 5.7.1.3, 5.7.1.4). It
  /// returns the cell as it was before the arrival (CDNA5 ISA 11.2.2, "returns
  /// pre-op barrier value"), so it also reads it.
  Ds,
  /// ds_atomic_async_barrier_arrive_b64: in order with the wave's async loads
  /// to LDS (CDNA5 ISA 10.8).
  Async,
  /// The arrival a tensor DMA descriptor requests, sent when the transfer
  /// completes (CDNA5 ISA 10.11.3).
  Tensor,
};

/// A contiguous run of LDS bytes, for events described by byte ranges rather
/// than per-lane addresses.
struct LdsByteRange {
  uint32_t address = 0; ///< Absolute CU LDS byte address.
  uint32_t bytes = 0;
};

inline void removeFromUnorderedList(std::vector<EventId> &list, EventId eventId) {
  auto it = std::ranges::find(list, eventId);
  if (it != list.end()) {
    std::swap(*it, list.back());
    list.pop_back();
  }
}

/// Status of a memory event in the race detection lifecycle.
enum class EventStatus {
  ACTIVE,        // Pending; in flight.
  WAVE_COMPLETE, // Owning-wave wait passed; LDS evidence is retained for peer waves.
  RETIRED        // Fully retired; no longer referenced.
};

/// Kind of LDS hazard, named by the earlier access and then the current one.
enum class LdsHazard : uint8_t {
  ReadAfterWrite, ///< The current access reads bytes of an unordered write.
  WriteAfterRead, ///< The current access writes bytes of an unordered read.
  /// The current access reads bytes that two or more unordered writes can
  /// supply. Their order decides the value it reads.
  WriteAfterWrite,
};

/// A write that can still supply the value of some LDS bytes. It keeps what a
/// report needs, since its event can be retired and trimmed before the read.
struct LdsWriteRecord {
  EventId event;
  WaveId wave;
  InstructionSnapshot instruction;
  MemoryEventType type;
  bool readModifyWrite;
  uint8_t alignedAtomicBytes;
  /// The bytes the write stores where they are known, or null when none are.
  std::shared_ptr<const LdsStoredBytes> storedBytes;

  friend bool operator==(const LdsWriteRecord &lhs, const LdsWriteRecord &rhs) {
    return lhs.event == rhs.event;
  }
};

/// Describes a detected race condition. Used by the race detection layer
/// to report violations without depending on any exception type.
struct RaceViolation {
  int index;    ///< Conflicting LDS byte address.
  int wave;     ///< Wave that triggered the violation.
  int lane;     ///< Lane within the wave, or -1 for no lane (scalar or tensor DMA).
  bool isWrite; ///< True if the violating access was a write.
  LdsHazard hazard;
  Dim3d workgroupId;
  /// Exact pending memory event that caused the violation. For a
  /// write-after-write, the newest of `possibleWriters`.
  EventId conflictingEvent;
  /// For a write-after-write, the writes that can supply the bytes read,
  /// newest first. None of them is ordered before another.
  std::vector<LdsWriteRecord> possibleWriters;
  /// For a write-after-write, the bytes of the read that every possible
  /// writer writes.
  int readAddress = 0;
  int readBytes = 0;

  bool conflictsWithSrc2Read = false; ///< The conflicting bytes are the LDS source operand.
  /// The conflicting bytes are the barrier cell a tensor transfer arrives at.
  bool conflictsWithBarrierArrive = false;

  RaceViolation(int index, int wave, int lane, bool isWrite, LdsHazard hazard, Dim3d workgroupId,
                EventId conflictingEvent)
      : index(index), wave(wave), lane(lane), isWrite(isWrite), hazard(hazard),
        workgroupId(workgroupId), conflictingEvent(conflictingEvent) {}
};

struct WaitCounterUpdate {
  amdgpu::WaitCounterType type;
  int threshold;
};

/// Counter thresholds changed by one wait instruction. A wait can update one
/// or more counters; counters absent from this list retain their prior state.
struct PendingWaitCount {
  void add(amdgpu::WaitCounterType type, int threshold) {
    if (threshold >= 0) {
      updates.push_back({type, threshold});
    }
  }

  [[nodiscard]] bool empty() const { return updates.empty(); }

  std::vector<WaitCounterUpdate> updates;
};

} // namespace rocjitsu::plugins::race_detector
