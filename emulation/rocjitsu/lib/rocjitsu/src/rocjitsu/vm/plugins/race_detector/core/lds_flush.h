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
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// @brief Reports a tensor or asynchronous copy of LDS bytes stored by an
/// earlier DS or FLAT write, when no LDS flush is ordered between the write and
/// the copy.
///
/// A flush is a 32-bit DS OR from six or more lanes to one dword
/// (docs/race-detector.md, "LDS flush reporting").
///
/// A write by the copying wave is checked whenever it issued before the copy.
/// A write by another wave is checked only once a barrier or an LDS barrier
/// cell orders it before the copy; before that, the detector reports the pair
/// as a race.
class LdsFlushTracker {
public:
  /// Whether `event`, an LDS access, is ordered before an access by `accessor`.
  using OrderedBefore = std::function<bool(WaveId accessor, EventId event)>;

  /// An atomic with fewer active lanes is not a flush.
  static constexpr int kFlushLanes = 6;

  LdsFlushTracker(int waves, OrderedBefore orderedBefore)
      : waves_(static_cast<size_t>(waves)), orderedBefore_(std::move(orderedBefore)) {}

  /// @brief Record a DS or FLAT store or atomic to LDS.
  void recordWrite(WaveId wave, EventId event, const IntervalSet &bytes,
                   const InstructionSnapshot &instruction) {
    addWrite(wave, event, bytes, instruction);
  }

  /// @brief Record a DS OR, as a flush or as a write.
  ///
  /// `dword` is the LDS dword every active lane addresses, or nullopt when the
  /// lanes address more than one. Returns whether the atomic is a flush.
  bool recordAtomic(WaveId wave, EventId event, std::optional<int> dword, int lanes,
                    const IntervalSet &bytes, const InstructionSnapshot &instruction) {
    if (!dword || lanes < kFlushLanes || !event.isValid()) {
      addWrite(wave, event, bytes, instruction);
      return false;
    }
    const int flush = static_cast<int>(flushes_.size());
    int refs = 0;
    for (size_t i = 0; i < waves_.size(); ++i) {
      const bool own = static_cast<int>(i) == wave.value;
      for (auto &write : waves_[i].writes) {
        // DS instructions of a wave issue in order, so the flush follows each
        // earlier write of its own wave; another wave's write must be ordered
        // before the flush.
        if (coveredByWave(write, wave) || (!own && !ordered(wave, write.event))) {
          continue;
        }
        write.flushes.push_back(flush);
        ++refs;
      }
    }
    std::erase_if(unreleased_, [&](int f) { return flushes_[static_cast<size_t>(f)].refs == 0; });
    // A flush covers only earlier writes, so one that covers none never will.
    if (refs != 0) {
      flushes_.push_back({event, wave, refs});
      unreleased_.push_back(flush);
    }
    return true;
  }

  /// @brief Forget the writes and flushes that `wave` recorded at event `from`
  /// or later, for an issue that was cancelled.
  void cancel(WaveId wave, EventId from) {
    const auto cancelled = [&](EventId event) { return event.value >= from.value; };
    const auto cancelledFlush = [&](int flush) {
      const Flush &f = flushes_[static_cast<size_t>(flush)];
      return f.wave == wave && cancelled(f.event);
    };
    std::erase_if(unreleased_, cancelledFlush);
    for (auto &w : waves_) {
      for (auto &write : w.writes) {
        std::erase_if(write.flushes, cancelledFlush);
      }
    }
    Wave &w = waves_[wave.value];
    std::erase_if(w.writes, [&](const Write &write) {
      const bool drop = cancelled(write.event);
      if (drop) {
        release(write);
      }
      return drop;
    });
    if (w.latest.isValid() && cancelled(w.latest)) {
      for (auto &write : w.overwritten) {
        std::erase_if(write.flushes, cancelledFlush);
        for (const int flush : write.flushes) {
          if (flushes_[static_cast<size_t>(flush)].refs++ == 0 &&
              std::ranges::find(unreleased_, flush) == unreleased_.end()) {
            unreleased_.push_back(flush);
          }
        }
        w.writes.push_back(std::move(write));
      }
      w.overwritten.clear();
      w.latest = EventId{};
    }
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
            (static_cast<int>(i) != accessor.value && !ordered(accessor, write.event))) {
          continue;
        }
        if (std::ranges::any_of(write.flushes, [&](int flush) {
              return ordered(accessor, flushes_[static_cast<size_t>(flush)].event);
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

  /// Writes of `wave` that the tracker holds.
  size_t trackedWrites(WaveId wave) const { return waves_[wave.value].writes.size(); }
  /// Flushes that cover a write the tracker holds and are not yet ordered
  /// before every wave.
  size_t trackedFlushes() const {
    return static_cast<size_t>(std::ranges::count_if(
        unreleased_, [&](int flush) { return flushes_[static_cast<size_t>(flush)].refs > 0; }));
  }
  /// Calls to the OrderedBefore function so far.
  uint64_t orderingQueries() const { return orderingQueries_; }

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
    /// The writes that the wave's latest write overwrote, kept until the
    /// wave's next write so that cancelling the latest write restores them.
    std::vector<Write> overwritten;
    EventId latest;
  };
  struct Flush {
    EventId event;
    WaveId wave;
    /// The number of held writes whose `flushes` include this flush.
    int refs;
  };

  bool ordered(WaveId accessor, EventId event) {
    ++orderingQueries_;
    return orderedBefore_(accessor, event);
  }

  bool orderedBeforeEveryWave(EventId event) {
    return std::ranges::all_of(std::views::iota(0, static_cast<int>(waves_.size())),
                               [&](int v) { return ordered(WaveId{v}, event); });
  }

  bool coveredByWave(const Write &write, WaveId wave) const {
    return std::ranges::any_of(write.flushes, [&](int flush) {
      return flushes_[static_cast<size_t>(flush)].wave == wave;
    });
  }

  void addWrite(WaveId wave, EventId event, const IntervalSet &bytes,
                const InstructionSnapshot &instruction) {
    if (!event.isValid() || bytes.empty()) {
      return;
    }
    // Only the last write to a byte can need a flush: a copy ordered after an
    // earlier write and not after the later one races with the later write,
    // and the race checks report it (a write-after-write race with a tensor or
    // asynchronous load only with lds_waw).
    Wave &w = waves_[wave.value];
    w.overwritten.clear();
    w.latest = event;
    std::erase_if(w.writes, [&](Write &older) {
      const bool drop = covers(bytes, older.bytes);
      if (drop) {
        release(older);
        w.overwritten.push_back(std::move(older));
      }
      return drop;
    });
    w.writes.push_back({event, bytes, instruction, {}});
  }

  void release(const Write &write) {
    for (const int flush : write.flushes) {
      --flushes_[static_cast<size_t>(flush)].refs;
    }
  }

  /// Drop the flushes that cover no write the tracker holds, and the writes
  /// covered by a flush that is ordered before every wave.
  void retireFlushes() {
    std::vector<int> released;
    std::erase_if(unreleased_, [&](int flush) {
      const Flush &f = flushes_[static_cast<size_t>(flush)];
      if (f.refs == 0) {
        return true;
      }
      const bool done = orderedBeforeEveryWave(f.event);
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
        const bool drop = std::ranges::any_of(write.flushes, [&](int flush) {
          return std::ranges::find(released, flush) != released.end();
        });
        if (drop) {
          release(write);
        }
        return drop;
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
  /// Flushes that covered a write when they issued, indexed by Write::flushes.
  std::vector<Flush> flushes_;
  /// Flushes that cover a write the tracker holds and are not yet ordered
  /// before every wave.
  std::vector<int> unreleased_;
  OrderedBefore orderedBefore_;
  uint64_t orderingQueries_ = 0;
};

} // namespace rocjitsu::plugins::race_detector
