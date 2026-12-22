// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/core/named_barrier_replay.h"
#include "rocjitsu/vm/amdgpu/cu/barrier_counter.h"

#include <algorithm>
#include <array>
#include <optional>

namespace rocjitsu::plugins::race_detector {
namespace {
using enum amdgpu::Operation;
constexpr unsigned kMaxNamedBarrierWaves = NamedBarrierReplay::kMaxWaves;
constexpr unsigned kMaxNamedBarrierId = 16;
/// Per-barrier state is indexed by named barrier ID; slot zero is unused.
constexpr unsigned kBarrierSlots = kMaxNamedBarrierId + 1;
/// Member and signal counts are seven-bit fields.
constexpr unsigned kMaxCount = 0x7f;
/// Larger than any member count a wave can assign.
constexpr unsigned kNoAssignment = kMaxCount + 1;
/// Changes to one counter in an interval whose orders are enumerated exactly.
constexpr size_t kMaxOrderedChanges = 4;
/// Counter transitions the exact enumeration may take across a workgroup.
constexpr unsigned kCounterTransitionBudget = 4096;
using Counts = std::array<unsigned, kBarrierSlots>;
/// The barrier instructions of one wave between two workgroup rendezvous.
using Phase = std::span<const NamedBarrierAction>;

/// The range of a named barrier's member count and counted signals that some
/// schedule can produce at an interval boundary.
struct CounterBounds {
  unsigned min_threshold = 0;
  unsigned max_threshold = 0;
  unsigned min_arrivals = 0;
  unsigned max_arrivals = 0;
};

/// What an interval can assume about the state earlier intervals left behind.
struct Entry {
  std::array<CounterBounds, kBarrierSlots> counters{};
  /// The joined barrier whose earlier notification a wave may not have consumed, or zero.
  std::array<unsigned, kMaxNamedBarrierWaves> pending_barrier{};
};

/// A counter change: the wave that made it and its one-based position in the wave's phase.
struct CounterSite {
  unsigned wave;
  unsigned step;
};
/// The last notification can come from more than one wave.
constexpr CounterSite kAnyWriter{kMaxNamedBarrierWaves, 0};

struct CounterResult {
  CounterBounds state;
  /// The most notifications any order of the changes produces.
  unsigned notifications = 0;
  /// When one wave made the last notifying change in every order that notifies,
  /// its latest such change; otherwise kAnyWriter.
  CounterSite last = kAnyWriter;
};

struct Change {
  amdgpu::Operation op;
  unsigned count;
  CounterSite site;
};

/// One order of counter changes, replayed with the compute unit's transitions.
struct CounterExecution {
  amdgpu::BarrierCounter counter;
  unsigned notifications = 0;
  CounterSite last = kAnyWriter;
};

void apply_change(CounterExecution &execution, const Change &change) {
  if (change.op == S_BARRIER_INIT) {
    execution.counter.initialize(change.count);
    return;
  }
  if (change.op == S_BARRIER_SIGNAL && !execution.counter.signal(change.count)) {
    return;
  }
  if (change.op == S_BARRIER_LEAVE) {
    execution.counter.leave();
  }
  if (execution.counter.reached_threshold()) {
    ++execution.notifications;
    execution.last = change.site;
    execution.counter.complete_round();
  }
}

unsigned subtract_leaves(unsigned threshold, unsigned leaves) {
  return threshold - std::min(threshold, leaves);
}

// At a rendezvous every wave has finished its path. Only a wave's last assignment
// can set the final threshold. Only signals after its last INIT can remain as arrivals.
CounterBounds bound_final_counter(std::span<const Phase> paths, unsigned id,
                                  const CounterBounds &entry) {
  unsigned lowest_assignment = kNoAssignment, highest_after_own_leaves = 0;
  unsigned possible_leaves = 0, possible_signals = 0;
  bool reset = false;
  for (const Phase path : paths) {
    unsigned assignment = 0, leaves = 0, signals = 0;
    for (const NamedBarrierAction &action : path) {
      if (static_cast<unsigned>(action.id) != id) {
        continue;
      }
      if (action.op == S_BARRIER_INIT || action.op == S_BARRIER_SIGNAL) {
        if (action.count) {
          assignment = action.count;
          leaves = 0;
        }
        if (action.op == S_BARRIER_INIT) {
          reset = true;
          signals = 0;
        } else {
          ++signals;
        }
      } else if (action.op == S_BARRIER_LEAVE) {
        ++leaves;
      }
    }
    if (assignment) {
      lowest_assignment = std::min(lowest_assignment, assignment);
      highest_after_own_leaves =
          std::max(highest_after_own_leaves, subtract_leaves(assignment, leaves));
    }
    possible_leaves += leaves;
    possible_signals += signals;
  }
  // The winning wave's later leaves must run. Other waves' suffix leaves may
  // run on either side of the winning assignment.
  const bool assigned = lowest_assignment != kNoAssignment;
  const unsigned low =
      subtract_leaves(assigned ? lowest_assignment : entry.min_threshold, possible_leaves);
  const unsigned high =
      assigned ? highest_after_own_leaves : subtract_leaves(entry.max_threshold, possible_leaves);
  const unsigned arrivals = (reset ? 0 : entry.max_arrivals) + possible_signals;
  return {low, high, 0, std::min(arrivals, high ? high - 1 : 0)};
}

// Counter changes from different waves may interleave; changes from the same wave
// retain program order. Ignoring waits and lost notifications can only add orders.
class CounterHistory {
public:
  void append(CounterSite site, const NamedBarrierAction &action, const CounterBounds &entry) {
    if (action.op == S_BARRIER_WAIT || action.op == S_BARRIER_JOIN) {
      return;
    }
    const Change change{action.op, action.count, site};
    if (!length_ && entry.min_threshold == entry.max_threshold &&
        entry.min_arrivals == entry.max_arrivals) {
      serial_ = CounterExecution{{entry.min_threshold, entry.min_arrivals}};
    }
    if (length_ && changes_[0].site.wave != site.wave) {
      serial_.reset();
    }
    if (serial_) {
      apply_change(*serial_, change);
    }
    if (length_ < changes_.size()) {
      changes_[length_] = change;
    }
    ++length_;
    signals_ += action.op == S_BARRIER_SIGNAL;
    leaves_ += action.op == S_BARRIER_LEAVE;
    reset_ |= action.op == S_BARRIER_INIT;
    if (action.count) {
      smallest_assignment_ = std::min(smallest_assignment_, action.count);
      largest_assignment_ = std::max(largest_assignment_, action.count);
    }
  }

  unsigned max_notifications(const CounterBounds &entry, unsigned &budget) const {
    if (const std::optional<CounterResult> result = ordered_result(entry, budget)) {
      return result->notifications;
    }
    return notification_bound(entry);
  }

  CounterResult after_phase(const CounterBounds &entry, unsigned &budget,
                            std::span<const Phase> paths, unsigned id) const {
    if (const std::optional<CounterResult> result = ordered_result(entry, budget)) {
      return *result;
    }
    return {bound_final_counter(paths, id, entry), notification_bound(entry)};
  }

private:
  std::optional<CounterResult> ordered_result(const CounterBounds &entry, unsigned &budget) const {
    if (!length_) {
      return CounterResult{entry};
    }
    if (serial_) {
      const amdgpu::BarrierCounter &counter = serial_->counter;
      return CounterResult{{counter.member_count(), counter.member_count(), counter.signal_count(),
                            counter.signal_count()},
                           serial_->notifications,
                           serial_->last};
    }

    const auto [low, high, fewest_arrivals, most_arrivals] = entry;
    // Ordinary signals commute. Dividing the arrivals by the threshold gives
    // the number of completions and the number of arrivals left in the next round.
    if (!reset_ && !leaves_ && low == high &&
        (!largest_assignment_ || (smallest_assignment_ == low && largest_assignment_ == low))) {
      if (!low) {
        return CounterResult{entry};
      }
      const unsigned notifications = (most_arrivals + signals_) / low;
      const bool one_round = (fewest_arrivals + signals_) / low == notifications;
      return CounterResult{{low, high, one_round ? (fewest_arrivals + signals_) % low : 0,
                            one_round ? (most_arrivals + signals_) % low : low - 1},
                           notifications};
    }

    if (length_ <= changes_.size() && budget) {
      CounterResult exact{{kMaxCount, 0, kMaxCount, 0}};
      bool complete = true;
      for (unsigned threshold = low; threshold <= high && complete; ++threshold) {
        for (unsigned arrivals = fewest_arrivals; arrivals <= most_arrivals && complete;
             ++arrivals) {
          complete = enumerate(0, {{threshold, arrivals}}, exact, budget);
        }
      }
      if (complete) {
        return exact;
      }
    }

    return std::nullopt;
  }

  unsigned notification_bound(const CounterBounds &entry) const {
    // A threshold that gets overwritten can still produce a notification before
    // the next assignment. Keeping arrivals discarded by INIT can only add rounds.
    const unsigned minimum =
        subtract_leaves(std::min(entry.min_threshold, smallest_assignment_), leaves_);
    const unsigned mutations = signals_ + leaves_;
    return minimum ? std::min(mutations, (entry.max_arrivals + signals_) / minimum) : mutations;
  }

  bool enumerate(unsigned executed, CounterExecution value, CounterResult &out,
                 unsigned &budget) const {
    if (executed == (1u << length_) - 1) {
      const amdgpu::BarrierCounter &counter = value.counter;
      out.state.min_threshold = std::min(out.state.min_threshold, counter.member_count());
      out.state.max_threshold = std::max(out.state.max_threshold, counter.member_count());
      out.state.min_arrivals = std::min(out.state.min_arrivals, counter.signal_count());
      out.state.max_arrivals = std::max(out.state.max_arrivals, counter.signal_count());
      if (value.notifications) {
        if (!out.notifications) {
          out.last = value.last;
        } else if (out.last.wave != value.last.wave) {
          out.last = kAnyWriter;
        } else {
          out.last.step = std::max(out.last.step, value.last.step);
        }
        out.notifications = std::max(out.notifications, value.notifications);
      }
      return true;
    }
    unsigned writers = 0;
    for (unsigned i = 0; i < length_; ++i) {
      const unsigned bit = 1u << i, writer = 1u << changes_[i].site.wave;
      if ((executed & bit) || (writers & writer)) {
        continue;
      }
      // This is the first remaining mutation from this wave.
      writers |= writer;
      if (!budget) {
        return false;
      }
      --budget;
      CounterExecution next = value;
      apply_change(next, changes_[i]);
      if (!enumerate(executed | bit, next, out, budget)) {
        return false;
      }
    }
    return true;
  }

  std::array<Change, kMaxOrderedChanges> changes_;
  unsigned length_ = 0;
  unsigned signals_ = 0, leaves_ = 0;
  unsigned smallest_assignment_ = kNoAssignment, largest_assignment_ = 0;
  bool reset_ = false;
  std::optional<CounterExecution> serial_;
};

// The signal and wait are consecutive on the synchronization path. LDS operations may
// occur between them. Their ordering remains the responsibility of the workgroup clock.
std::optional<Phase> next_phase(std::span<NamedBarrierAction> &path, unsigned &joined,
                                unsigned allocated) {
  for (size_t i = 0; i < path.size(); ++i) {
    NamedBarrierAction &action = path[i];
    if (action.id == -1) {
      if (action.op != S_BARRIER_SIGNAL || i + 1 >= path.size() ||
          path[i + 1].op != S_BARRIER_WAIT || path[i + 1].id != -1 || action.count) {
        return {};
      }
      const Phase phase = path.first(i);
      path = path.subspan(i + 2);
      return phase;
    }
    if (action.id < 0 || action.count > kMaxCount) {
      return {};
    }
    switch (action.op) {
    case S_BARRIER_WAIT:
    case S_BARRIER_LEAVE:
      if (!joined) {
        return {};
      }
      action.id = static_cast<int>(joined);
      if (action.op == S_BARRIER_LEAVE) {
        joined = 0;
      }
      break;
    case S_BARRIER_JOIN:
      if (static_cast<unsigned>(action.id) > allocated) {
        return {};
      }
      joined = action.id;
      break;
    case S_BARRIER_INIT:
    case S_BARRIER_SIGNAL:
      if (action.id == 0 || static_cast<unsigned>(action.id) > allocated) {
        return {};
      }
      break;
    default:
      return {};
    }
  }
  return {};
}

// Each sweep holds one source back until none of its peers can advance. We allow
// discarded arrivals to count and a possibly pending bit to satisfy the first wait.
// Any source release still required in this relaxed machine precedes the real wait.
bool required_releases(std::span<const Phase> paths, const Entry &entry, unsigned &budget,
                       auto require) {
  for (unsigned source = 0; source < paths.size(); ++source) {
    if (std::ranges::none_of(paths[source], [](const NamedBarrierAction &action) {
          return action.op == S_BARRIER_SIGNAL || action.op == S_BARRIER_LEAVE;
        })) {
      continue;
    }
    std::array<CounterHistory, kBarrierSlots> histories;
    std::array<size_t, kMaxNamedBarrierWaves> positions{};
    std::array<Counts, kMaxNamedBarrierWaves> consumed{};
    unsigned last_release = 0;
    // Advance `wave` past its next action, unless that action is a wait the
    // possible notifications cannot yet satisfy.
    auto step = [&](unsigned wave) {
      if (positions[wave] == paths[wave].size()) {
        return false;
      }
      const NamedBarrierAction &action = paths[wave][positions[wave]];
      const unsigned id = action.id;
      if (action.op == S_BARRIER_WAIT) {
        const unsigned needed = 1 + consumed[wave][id] - (entry.pending_barrier[wave] == id);
        if (needed && histories[id].max_notifications(entry.counters[id], budget) < needed) {
          return false;
        }
        ++consumed[wave][id];
        if (last_release && wave != source) {
          require(action.step, source, last_release);
        }
      } else {
        histories[id].append({wave, static_cast<unsigned>(positions[wave] + 1)}, action,
                             entry.counters[id]);
      }
      if (wave == source && (action.op == S_BARRIER_SIGNAL || action.op == S_BARRIER_LEAVE)) {
        last_release = action.step;
      }
      ++positions[wave];
      return true;
    };
    while (true) {
      bool advanced = false;
      for (unsigned wave = 0; wave < paths.size(); ++wave) {
        if (wave != source) {
          while (step(wave)) {
            advanced = true;
          }
        }
      }
      if (!advanced && !step(source)) {
        break;
      }
    }
    for (unsigned wave = 0; wave < paths.size(); ++wave) {
      if (positions[wave] != paths[wave].size()) {
        return false;
      }
    }
  }
  return true;
}

// Bound each counter and each wave's unconsumed notification at the rendezvous
// that ends these phases.
void next_entry(Entry &entry, std::span<const Phase> paths, std::span<const unsigned> joined,
                unsigned allocated, unsigned &budget) {
  std::array<CounterHistory, kBarrierSlots> histories;
  std::array<Counts, kMaxNamedBarrierWaves> consumed{};
  std::array<unsigned, kMaxNamedBarrierWaves> last_clear{};
  for (unsigned wave = 0; wave < paths.size(); ++wave) {
    unsigned step = 0;
    for (const NamedBarrierAction &action : paths[wave]) {
      ++step;
      histories[action.id].append({wave, step}, action, entry.counters[action.id]);
      consumed[wave][action.id] += action.op == S_BARRIER_WAIT;
      if (action.op == S_BARRIER_JOIN || action.op == S_BARRIER_LEAVE ||
          action.op == S_BARRIER_WAIT) {
        last_clear[wave] = step;
      }
    }
  }
  std::array<CounterResult, kBarrierSlots> results{};
  for (unsigned id = 1; id <= allocated; ++id) {
    results[id] = histories[id].after_phase(entry.counters[id], budget, paths, id);
    entry.counters[id] = results[id].state;
  }
  for (unsigned wave = 0; wave < paths.size(); ++wave) {
    const unsigned id = joined[wave];
    const CounterResult &result = results[id];
    const bool incoming = entry.pending_barrier[wave] == id;
    const bool unconsumed = consumed[wave][id] < result.notifications + incoming;
    // A LEAVE clears membership before it can notify. When every possible last
    // notification was issued by this listener, its own last clear orders the two.
    const bool can_latch =
        result.notifications && (result.last.wave != wave || result.last.step > last_clear[wave]);
    entry.pending_barrier[wave] =
        unconsumed && (can_latch || (incoming && !last_clear[wave])) ? id : 0;
  }
}
} // namespace

bool NamedBarrierReplay::replay() {
  auto &paths = paths_;
  constexpr auto allocated = kMaxNamedBarrierId;
  std::vector<std::span<NamedBarrierAction>> remaining(paths.begin(), paths.end());
  std::vector<Phase> phases(paths.size());
  std::array<unsigned, kMaxNamedBarrierWaves> joined{};
  Entry entry;
  unsigned counter_steps = kCounterTransitionBudget;
  const auto require = [&](unsigned wait, unsigned owner, unsigned release) {
    steps_[wait].clock[owner] = release;
  };
  while (true) {
    for (unsigned wave = 0; wave < paths.size(); ++wave) {
      const std::optional<Phase> phase = next_phase(remaining[wave], joined[wave], allocated);
      if (!phase) {
        return false;
      }
      phases[wave] = *phase;
      if (entry.pending_barrier[wave]) {
        // Joining or leaving before the first wait discards the incoming bit.
        for (const NamedBarrierAction &action : *phase) {
          if (action.op == S_BARRIER_WAIT) {
            break;
          }
          if (action.op == S_BARRIER_JOIN || action.op == S_BARRIER_LEAVE) {
            entry.pending_barrier[wave] = 0;
            break;
          }
        }
      }
    }
    if (!required_releases(phases, entry, counter_steps, require)) {
      return false;
    }
    if (std::ranges::all_of(remaining,
                            [](std::span<NamedBarrierAction> path) { return path.empty(); })) {
      break;
    }
    next_entry(entry, phases, joined, allocated, counter_steps);
  }

  // Now replay just the releases and passed waits in execution order. A release
  // carries earlier acquisitions too. Workgroup waits were handled live and
  // their epochs are already excluded from the candidates.
  std::vector<Clock> acquired(paths.size());
  for (unsigned index = 1; index < steps_.size(); ++index) {
    auto &step = steps_[index];
    Clock &clock = acquired[step.wave];
    if (step.epoch) {
      clock[step.wave] = step.epoch;
    } else {
      for (unsigned source : step.clock) {
        if (!source) {
          continue;
        }
        if (source >= index) {
          return false;
        }
        const auto &release = steps_[source].clock;
        for (unsigned owner = 0; owner < paths.size(); ++owner) {
          clock[owner] = std::max(clock[owner], release[owner]);
        }
      }
    }
    step.clock = clock;
  }
  return true;
}

NamedBarrierReplay::NamedBarrierReplay(unsigned waves) : paths_(waves), floor_(waves), steps_(1) {}

bool NamedBarrierReplay::record(unsigned wave, amdgpu::Operation op, int id, unsigned count,
                                uint32_t epoch) {
  if (++actions_ > kMaxActions) {
    return false;
  }
  unsigned step = 0;
  if (id != -1 && (op == S_BARRIER_SIGNAL || op == S_BARRIER_LEAVE || op == S_BARRIER_WAIT)) {
    step = static_cast<unsigned>(steps_.size());
    steps_.push_back({wave, epoch});
    if (op == S_BARRIER_WAIT) {
      latestWait_[wave] = step;
    }
  }
  paths_[wave].push_back({op, id, count, step});
  return true;
}

void NamedBarrierReplay::workgroupWait(unsigned wave, std::span<const uint32_t> clock) {
  latestWait_[wave] = 0;
  std::copy_n(clock.begin(), paths_.size(), floor_[wave].begin());
}

uint32_t NamedBarrierReplay::covered(unsigned owner) const {
  uint32_t minimum = UINT32_MAX;
  for (unsigned wave = 0; wave < paths_.size(); ++wave) {
    if (wave != owner) {
      minimum = std::min(minimum, floor_[wave][owner]);
    }
  }
  return minimum;
}

bool NamedBarrierReplay::seen(const Conflict &conflict) const {
  return std::ranges::any_of(candidates_, [&](const Candidate &other) {
    return other.wait == latestWait_[conflict.wave] && other.conflict == conflict;
  });
}

bool NamedBarrierReplay::defer(const Conflict &conflict, std::function<void()> report) {
  if (candidates_.size() == kMaxCandidates) {
    return false;
  }
  candidates_.push_back({conflict, latestWait_[conflict.wave], std::move(report)});
  return true;
}

void NamedBarrierReplay::finish(bool complete) {
  const bool solved = complete && !candidates_.empty() && replay();
  for (const auto &candidate : candidates_) {
    const auto &c = candidate.conflict;
    const bool ordered =
        solved ? steps_[candidate.wait].clock[c.owner] >= c.epoch : c.observedOrdered;
    if (!ordered) {
      candidate.report();
    }
  }
}

} // namespace rocjitsu::plugins::race_detector
