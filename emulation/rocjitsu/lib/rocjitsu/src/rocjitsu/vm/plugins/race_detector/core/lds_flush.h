// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <ranges>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// @brief Reports a tensor or asynchronous copy of LDS bytes stored by an
/// earlier DS or FLAT write, when no LDS flush is ordered between the write and
/// the copy.
///
/// A flush is a 32-bit DS OR from six or more lanes to one dword, completed by
/// a DS wait (docs/race-detector.md, "LDS flush reporting").
///
/// A write by the copying wave is checked whenever it issued before the copy.
/// A write by another wave is checked only once a barrier orders it before the
/// copy; before that, the detector reports the pair as a race.
class LdsFlushTracker {
public:
  /// Whether `event`, an LDS access, is ordered before an access by `accessor`.
  using OrderedBefore = std::function<bool(WaveId accessor, EventId event)>;
  /// Whether `event` has completed for its own wave.
  using Completed = std::function<bool(EventId event)>;

  /// An atomic with fewer active lanes is not a flush.
  static constexpr int kFlushLanes = 6;

  LdsFlushTracker(int waves, OrderedBefore orderedBefore, Completed completed)
      : waves_(static_cast<size_t>(waves)), orderedBefore_(std::move(orderedBefore)),
        completed_(std::move(completed)) {}

  /// @brief Record a DS or FLAT store or atomic to LDS.
  void recordWrite(WaveId wave, EventId event, const IntervalSet &bytes,
                   const InstructionSnapshot &instruction) {
    addWrite(waves_[wave.value], event, bytes, instruction);
  }

  /// @brief Record a DS OR, as a flush or as a write.
  ///
  /// `dword` is the LDS dword every active lane addresses, or nullopt when the
  /// lanes address more than one. Returns whether the atomic is a flush.
  bool recordAtomic(WaveId wave, EventId event, std::optional<int> dword, int lanes,
                    const IntervalSet &bytes, const InstructionSnapshot &instruction) {
    if (!dword || lanes < kFlushLanes || !event.isValid()) {
      addWrite(waves_[wave.value], event, bytes, instruction);
      return false;
    }
    const int flush = static_cast<int>(flushes_.size());
    flushes_.push_back({event, wave});
    unreleased_.push_back(flush);
    for (size_t i = 0; i < waves_.size(); ++i) {
      const bool own = static_cast<int>(i) == wave.value;
      for (auto &write : waves_[i].writes) {
        // DS instructions of a wave issue in order, so the flush follows each
        // earlier write of its own wave; another wave's write must be ordered
        // before the flush.
        if (coveredByWave(write, wave) || (!own && !orderedBefore_(wave, write.event))) {
          continue;
        }
        write.flushes.push_back(flush);
      }
    }
    return true;
  }

  struct Finding {
    WaveId writerWave{-1};
    InstructionSnapshot writer;
    /// The lowest range of the copy's bytes that overlaps the write.
    Interval bytes{0, 0};
  };

  /// @brief Check a copy by `accessor` that accesses `bytes`, read or written.
  ///
  /// Returns the earlier writes with no flush ordered between them and the
  /// copy, one per writing instruction.
  std::vector<Finding> checkCopy(WaveId accessor, const IntervalSet &bytes) {
    retireFlushes();
    std::vector<Finding> findings;
    for (size_t i = 0; i < waves_.size(); ++i) {
      for (const auto &write : waves_[i].writes) {
        const auto overlap = firstOverlap(write.bytes, bytes);
        // A write by the copying wave is earlier once it has issued; a flush
        // must follow it even when no wait does.
        if (!overlap ||
            (static_cast<int>(i) != accessor.value && !orderedBefore_(accessor, write.event))) {
          continue;
        }
        if (std::ranges::any_of(write.flushes, [&](int flush) {
              const EventId event = flushes_[static_cast<size_t>(flush)].event;
              return completed_(event) && orderedBefore_(accessor, event);
            })) {
          continue;
        }
        if (std::ranges::any_of(findings, [&](const Finding &f) {
              return f.writer.pc() == write.instruction.pc();
            })) {
          continue;
        }
        findings.push_back({.writerWave = WaveId{static_cast<int>(i)},
                            .writer = write.instruction,
                            .bytes = *overlap});
      }
    }
    return findings;
  }

private:
  struct Write {
    EventId event;
    IntervalSet bytes;
    InstructionSnapshot instruction;
    /// Indices into flushes_ of the flushes ordered after the write, at most
    /// one per flushing wave: the wave's first.
    std::vector<int> flushes;
  };
  struct Wave {
    std::vector<Write> writes;
  };
  struct Flush {
    EventId event;
    WaveId wave;
  };

  bool coveredByWave(const Write &write, WaveId wave) const {
    return std::ranges::any_of(write.flushes, [&](int flush) {
      return flushes_[static_cast<size_t>(flush)].wave == wave;
    });
  }

  void addWrite(Wave &w, EventId event, const IntervalSet &bytes,
                const InstructionSnapshot &instruction) {
    if (!event.isValid() || bytes.empty()) {
      return;
    }
    // Drop an earlier write whose bytes this write covers when it can add no
    // finding: it has the same PC, so its findings repeat this write's, or it
    // has not completed, so a wait or barrier that orders it orders this write.
    std::erase_if(w.writes, [&](const Write &old) {
      return covers(bytes, old.bytes) &&
             (old.instruction.pc() == instruction.pc() || !completed_(old.event));
    });
    w.writes.push_back({event, bytes, instruction, {}});
  }

  /// Drop the writes covered by a flush that has completed and is ordered before
  /// every wave.
  void retireFlushes() {
    std::vector<int> released;
    std::erase_if(unreleased_, [&](int flush) {
      const EventId event = flushes_[static_cast<size_t>(flush)].event;
      const bool done =
          completed_(event) &&
          std::ranges::all_of(std::views::iota(0, static_cast<int>(waves_.size())),
                              [&](int v) { return orderedBefore_(WaveId{v}, event); });
      if (done) {
        released.push_back(flush);
      }
      return done;
    });
    if (released.empty()) {
      return;
    }
    for (auto &w : waves_) {
      std::erase_if(w.writes, [&](const Write &write) {
        return std::ranges::any_of(write.flushes, [&](int flush) {
          return std::ranges::find(released, flush) != released.end();
        });
      });
    }
  }

  /// Whether `outer` covers every byte of `inner`. Both are finalized.
  static bool covers(const IntervalSet &outer, const IntervalSet &inner) {
    for (const auto &iv : inner) {
      auto it = std::ranges::upper_bound(outer, iv.start, {}, &Interval::start);
      if (it == outer.begin() || std::prev(it)->end < iv.end) {
        return false;
      }
    }
    return true;
  }

  static std::optional<Interval> firstOverlap(const IntervalSet &a, const IntervalSet &b) {
    for (const auto &iv : b) {
      if (const auto at = a.firstOverlap(iv.start, iv.end)) {
        int end = *at + 1;
        while (end < iv.end && a.contains(end)) {
          ++end;
        }
        return Interval{*at, end};
      }
    }
    return std::nullopt;
  }

  std::vector<Wave> waves_;
  std::vector<Flush> flushes_;
  /// Flushes that are not yet both completed and ordered before every wave.
  std::vector<int> unreleased_;
  OrderedBefore orderedBefore_;
  Completed completed_;
};

} // namespace rocjitsu::plugins::race_detector
