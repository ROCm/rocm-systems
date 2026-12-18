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
/// Tensor and asynchronous loads into LDS can trigger a check, but the plugin
/// does not record them as earlier writes here. For example, the sequence
/// `tensor_load_to_lds`, `s_wait_tensorcnt 0`, `tensor_store_from_lds` on the
/// same bytes is not checked for a missing flush between the two transfers.
///
/// The plugin passes recordFlush() only the flush that docs/race-detector.md,
/// "LDS flush reporting", describes.
///
/// A write by the copying wave is checked whenever it issued before the copy.
/// A write by another wave is checked only once a barrier or an LDS barrier
/// cell orders it before the copy; before that, the detector reports the pair
/// as a race.
class LdsFlushTracker {
public:
  /// Whether `event`, an LDS access, is ordered before an access by `accessor`.
  using OrderedBefore = std::function<bool(WaveId accessor, EventId event)>;

  LdsFlushTracker(int waves, OrderedBefore orderedBefore)
      : waves_(static_cast<size_t>(waves)), orderedBefore_(std::move(orderedBefore)) {}

  /// @brief Record a DS or FLAT store or atomic to LDS.
  void recordWrite(WaveId wave, EventId event, const IntervalSet &bytes,
                   const InstructionSnapshot &instruction) {
    if (!event.isValid() || bytes.empty()) {
      return;
    }
    // Only the last write to a byte can need a flush: a copy ordered after an
    // earlier write and not after the later one races with the later write,
    // and the race checks report it (a write-after-write race with a tensor or
    // asynchronous load only with lds_waw).
    Wave &w = waves_[wave.value];
    if (w.late) {
      normalize(w);
    }
    for (const auto &saved : w.overwritten) {
      release(saved);
    }
    w.overwritten.clear();
    w.latest = event;
    overwrite(w, event, bytes, /*save=*/true);
    w.writes.push_back({event, bytes, instruction, {}});
  }

  /// @brief Record a late write: a write recorded at its issue position once
  /// it accesses LDS, after later writes of its wave, such as the LDS lanes of
  /// a mixed FLAT store.
  ///
  /// `flush`, if valid, is the first flush its wave issued after the write.
  void recordLateWrite(WaveId wave, EventId event, const IntervalSet &bytes,
                       const InstructionSnapshot &instruction, EventId flush) {
    if (!event.isValid()) {
      return;
    }
    Wave &w = waves_[wave.value];
    IntervalSet rest = bytes;
    // The latest write may still be cancelled, so the late write keeps the
    // bytes it shares with the latest write until the wave's next write or a
    // cancel.
    for (const auto &later : w.writes) {
      if (later.event.value > event.value && later.event != w.latest) {
        rest = subtract(rest, later.bytes);
      }
    }
    if (rest.empty()) {
      return;
    }
    overwrite(w, event, rest, /*save=*/false);
    std::vector<int> flushes;
    if (flush.isValid()) {
      const int f = allocateFlush(flush, wave);
      flushes_[static_cast<size_t>(f)].refs = 1;
      unreleased_.push_back(f);
      flushes.push_back(f);
    }
    w.writes.push_back({event, std::move(rest), instruction, std::move(flushes)});
    w.late = w.late || (w.latest.isValid() && w.latest.value > event.value);
  }

  /// @brief Record an LDS flush.
  void recordFlush(WaveId wave, EventId event) {
    if (!event.isValid()) {
      return;
    }
    const int flush = allocateFlush(event, wave);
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
        ++flushes_[static_cast<size_t>(flush)].refs;
      }
    }
    // A flush covers only earlier writes, so one that covers none never will.
    if (flushes_[static_cast<size_t>(flush)].refs == 0) {
      free_.push_back(flush);
    } else {
      unreleased_.push_back(flush);
    }
  }

  /// @brief Forget the writes and flushes that `wave` recorded at event `from`
  /// or later, for an issue that was cancelled.
  void cancel(WaveId wave, EventId from) {
    const auto cancelled = [&](EventId event) { return event.value >= from.value; };
    std::vector<int> gone;
    std::erase_if(unreleased_, [&](int flush) {
      const Flush &f = flushes_[static_cast<size_t>(flush)];
      const bool drop = f.wave == wave && cancelled(f.event);
      if (drop) {
        gone.push_back(flush);
      }
      return drop;
    });
    if (!gone.empty()) {
      const auto isGone = [&](int flush) { return std::ranges::find(gone, flush) != gone.end(); };
      for (auto &w : waves_) {
        for (auto &write : w.writes) {
          std::erase_if(write.flushes, isGone);
        }
        for (auto &write : w.overwritten) {
          std::erase_if(write.flushes, isGone);
        }
      }
      for (const int flush : gone) {
        flushes_[static_cast<size_t>(flush)].refs = 0;
        free_.push_back(flush);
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
      for (auto &saved : w.overwritten) {
        auto rest = std::ranges::find(w.writes, saved.event, &Write::event);
        if (rest == w.writes.end()) {
          w.writes.push_back(std::move(saved));
        } else {
          rest->bytes = std::move(saved.bytes);
          release(saved);
        }
      }
      w.overwritten.clear();
      w.latest = EventId{};
      normalize(w);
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
  /// Flushes that cover a write the tracker holds, or a write it keeps to
  /// restore if the overwriting issue is cancelled.
  size_t trackedFlushes() const { return unreleased_.size(); }
  /// Flush records allocated, in use or free.
  size_t flushCapacity() const { return flushes_.size(); }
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
    /// The wave's writes as they were before its latest write overwrote some
    /// of their bytes, kept until the wave's next write so that cancelling the
    /// latest write restores them.
    std::vector<Write> overwritten;
    EventId latest;
    /// A late write was recorded after the latest write, so a byte may belong
    /// to two writes until normalize() runs.
    bool late = false;
  };
  struct Flush {
    EventId event;
    WaveId wave;
    /// The number of writes in Wave::writes and Wave::overwritten whose
    /// `flushes` include this flush. The record is free when it is zero.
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

  int allocateFlush(EventId event, WaveId wave) {
    if (free_.empty()) {
      flushes_.push_back({event, wave, 0});
      return static_cast<int>(flushes_.size() - 1);
    }
    const int flush = free_.back();
    free_.pop_back();
    flushes_[static_cast<size_t>(flush)] = {event, wave, 0};
    return flush;
  }

  /// Remove `bytes` from the writes of `w` issued before `event`, saving each
  /// changed write in Wave::overwritten if `save`.
  void overwrite(Wave &w, EventId event, const IntervalSet &bytes, bool save) {
    for (auto &older : w.writes) {
      if (older.event.value < event.value && overlaps(older.bytes, bytes)) {
        if (save) {
          w.overwritten.push_back(older);
          acquire(older);
        }
        older.bytes = subtract(older.bytes, bytes);
      }
    }
    std::erase_if(w.writes, [&](const Write &older) {
      const bool drop = older.bytes.empty();
      if (drop) {
        release(older);
      }
      return drop;
    });
  }

  /// Give each byte of `w` to its last write in issue order, after a late
  /// write or a restore by cancel() left a byte in two writes.
  void normalize(Wave &w) {
    w.late = false;
    std::vector<Write *> order;
    for (auto &write : w.writes) {
      order.push_back(&write);
    }
    std::ranges::sort(order, std::ranges::greater{},
                      [](const Write *write) { return write->event.value; });
    IntervalSet taken;
    for (Write *write : order) {
      IntervalSet bytes = write->bytes;
      write->bytes = subtract(write->bytes, taken);
      for (const auto &iv : bytes) {
        taken.append(iv.start, iv.end);
      }
      taken.finalize();
    }
    std::erase_if(w.writes, [&](const Write &write) {
      const bool drop = write.bytes.empty();
      if (drop) {
        release(write);
      }
      return drop;
    });
  }

  void acquire(const Write &write) {
    for (const int flush : write.flushes) {
      ++flushes_[static_cast<size_t>(flush)].refs;
    }
  }

  void release(const Write &write) {
    for (const int flush : write.flushes) {
      if (--flushes_[static_cast<size_t>(flush)].refs == 0) {
        std::erase(unreleased_, flush);
        free_.push_back(flush);
      }
    }
  }

  /// Drop the writes covered by a flush that is ordered before every wave.
  void retireFlushes() {
    std::vector<int> released;
    std::erase_if(unreleased_, [&](int flush) {
      const bool done = orderedBeforeEveryWave(flushes_[static_cast<size_t>(flush)].event);
      if (done) {
        released.push_back(flush);
      }
      return done;
    });
    if (released.empty()) {
      return;
    }
    // A write kept for a cancel is dropped too: the flush covers it if restored.
    const auto covered = [&](const Write &write) {
      const bool drop = std::ranges::any_of(write.flushes, [&](int flush) {
        return std::ranges::find(released, flush) != released.end();
      });
      if (drop) {
        release(write);
      }
      return drop;
    };
    for (auto &w : waves_) {
      std::erase_if(w.writes, covered);
      std::erase_if(w.overwritten, covered);
    }
  }

  static bool overlaps(const IntervalSet &a, const IntervalSet &b) {
    return std::ranges::any_of(
        b, [&](const Interval &iv) { return a.overlapsRange(iv.start, iv.end); });
  }

  /// The bytes of `a` not in `b`. Both are finalized.
  static IntervalSet subtract(const IntervalSet &a, const IntervalSet &b) {
    IntervalSet rest;
    auto next = b.begin();
    for (const auto &iv : a) {
      while (next != b.end() && next->end <= iv.start) {
        ++next;
      }
      int start = iv.start;
      for (auto cut = next; cut != b.end() && cut->start < iv.end; ++cut) {
        if (cut->start > start) {
          rest.append(start, cut->start);
        }
        start = std::max(start, cut->end);
      }
      if (start < iv.end) {
        rest.append(start, iv.end);
      }
    }
    return rest;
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
  /// Flush records, indexed by Write::flushes.
  std::vector<Flush> flushes_;
  /// Indices of the flush records not in use.
  std::vector<int> free_;
  /// Flushes that some held write references, which retireFlushes() checks.
  std::vector<int> unreleased_;
  OrderedBefore orderedBefore_;
  uint64_t orderingQueries_ = 0;
};

} // namespace rocjitsu::plugins::race_detector
