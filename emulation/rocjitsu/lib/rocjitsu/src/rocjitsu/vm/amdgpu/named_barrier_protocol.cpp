// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/named_barrier_protocol.h"
#include "rocjitsu/vm/amdgpu/cu/barrier_counter.h"

#include <algorithm>
#include <array>
#include <optional>

namespace rocjitsu {
namespace {
using enum amdgpu::Operation;
constexpr unsigned barrier_slots = 17;
using Counts = std::array<unsigned, barrier_slots>;
using Phase = std::span<const NamedBarrierAction>;

struct Counter {
  unsigned min_threshold = 0;
  unsigned max_threshold = 0;
  unsigned min_arrivals = 0;
  unsigned max_arrivals = 0;
};

struct Entry {
  std::array<Counter, barrier_slots> counters{};
  std::array<unsigned, kMaxNamedBarrierWaves> pending_barrier{};
};

struct CounterSite {
  unsigned wave;
  unsigned step;
};
constexpr CounterSite any_writer{kMaxNamedBarrierWaves, 0};

struct CounterResult {
  Counter state;
  unsigned notifications = 0;
  CounterSite last = any_writer;
};

struct Change {
  amdgpu::Operation op;
  unsigned count;
  CounterSite site;
};

struct CounterExecution {
  amdgpu::BarrierCounter counter;
  unsigned notifications = 0;
  CounterSite last = any_writer;

  void apply(const Change &change) {
    if (change.op == S_BARRIER_INIT) {
      counter.initialize(change.count);
      return;
    }
    if (change.op == S_BARRIER_SIGNAL && !counter.signal(change.count)) {
      return;
    }
    if (change.op == S_BARRIER_LEAVE) {
      counter.leave();
    }
    if (counter.reached_threshold()) {
      ++notifications;
      last = change.site;
      counter.complete_round();
    }
  }
};

unsigned subtract_leaves(unsigned threshold, unsigned leaves) {
  return threshold - std::min(threshold, leaves);
}

// At a rendezvous every wave has finished its path. Only a wave's last assignment
// can set the final threshold. Only signals after its last INIT can remain as arrivals.
Counter bound_final_counter(std::span<const Phase> paths, unsigned id, const Counter &entry) {
  unsigned lowest_assignment = 128, highest_after_own_leaves = 0;
  unsigned possible_leaves = 0, possible_signals = 0;
  bool reset = false;
  for (auto path : paths) {
    unsigned assignment = 0, leaves = 0, signals = 0;
    for (const auto &s : path) {
      if (unsigned(s.id) != id) {
        continue;
      }
      if (s.op == S_BARRIER_INIT || s.op == S_BARRIER_SIGNAL) {
        if (s.count) {
          assignment = s.count;
          leaves = 0;
        }
        if (s.op == S_BARRIER_INIT) {
          reset = true;
          signals = 0;
        } else {
          ++signals;
        }
      } else if (s.op == S_BARRIER_LEAVE) {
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
  const bool assigned = lowest_assignment != 128;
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
  void append(CounterSite site, const NamedBarrierAction &s, const Counter &entry) {
    if (s.op == S_BARRIER_WAIT || s.op == S_BARRIER_JOIN) {
      return;
    }
    Change change{s.op, s.count, site};
    if (!length_ && entry.min_threshold == entry.max_threshold &&
        entry.min_arrivals == entry.max_arrivals) {
      serial_ = CounterExecution{{entry.min_threshold, entry.min_arrivals}};
    }
    if (length_ && changes_[0].site.wave != site.wave) {
      serial_.reset();
    }
    if (serial_) {
      serial_->apply(change);
    }
    if (length_ < changes_.size()) {
      changes_[length_] = change;
    }
    ++length_;
    signals_ += s.op == S_BARRIER_SIGNAL;
    leaves_ += s.op == S_BARRIER_LEAVE;
    reset_ |= s.op == S_BARRIER_INIT;
    if (s.count) {
      smallest_assignment_ = std::min(smallest_assignment_, s.count);
      largest_assignment_ = std::max(largest_assignment_, s.count);
    }
  }

  unsigned max_notifications(const Counter &entry, unsigned &budget) const {
    if (auto result = ordered_result(entry, budget)) {
      return result->notifications;
    }
    return notification_bound(entry);
  }

  CounterResult after_phase(const Counter &entry, unsigned &budget, std::span<const Phase> paths,
                            unsigned id) const {
    if (auto result = ordered_result(entry, budget)) {
      return *result;
    }
    return {bound_final_counter(paths, id, entry), notification_bound(entry)};
  }

private:
  std::optional<CounterResult> ordered_result(const Counter &entry, unsigned &budget) const {
    if (!length_) {
      return CounterResult{entry};
    }
    if (serial_) {
      const auto &c = serial_->counter;
      return CounterResult{{c.member_count(), c.member_count(), c.signal_count(), c.signal_count()},
                           serial_->notifications,
                           serial_->last};
    }

    const auto [low, high, first, last] = entry;
    // Ordinary signals commute. Dividing the arrivals by the threshold gives
    // the number of completions and the number of arrivals left in the next round.
    if (!reset_ && !leaves_ && low == high &&
        (!largest_assignment_ || (smallest_assignment_ == low && largest_assignment_ == low))) {
      if (!low) {
        return CounterResult{entry};
      }
      const unsigned notifications = (last + signals_) / low;
      const bool one_round = (first + signals_) / low == notifications;
      return CounterResult{{low, high, one_round ? (first + signals_) % low : 0,
                            one_round ? (last + signals_) % low : low - 1},
                           notifications};
    }

    if (length_ <= changes_.size() && budget) {
      CounterResult exact{{127, 0, 127, 0}};
      bool complete = true;
      for (unsigned threshold = low; threshold <= high && complete; ++threshold) {
        for (unsigned arrivals = first; arrivals <= last && complete; ++arrivals) {
          complete = enumerate(0, {{threshold, arrivals}}, exact, budget);
        }
      }
      if (complete) {
        return exact;
      }
    }

    return std::nullopt;
  }

  unsigned notification_bound(const Counter &entry) const {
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
      const auto &c = value.counter;
      out.state.min_threshold = std::min(out.state.min_threshold, c.member_count());
      out.state.max_threshold = std::max(out.state.max_threshold, c.member_count());
      out.state.min_arrivals = std::min(out.state.min_arrivals, c.signal_count());
      out.state.max_arrivals = std::max(out.state.max_arrivals, c.signal_count());
      if (value.notifications) {
        if (!out.notifications) {
          out.last = value.last;
        } else if (out.last.wave != value.last.wave) {
          out.last = any_writer;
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
      auto next = value;
      next.apply(changes_[i]);
      if (!enumerate(executed | bit, next, out, budget)) {
        return false;
      }
    }
    return true;
  }

  std::array<Change, 4> changes_;
  unsigned length_ = 0;
  unsigned signals_ = 0, leaves_ = 0;
  unsigned smallest_assignment_ = 128, largest_assignment_ = 0;
  bool reset_ = false;
  std::optional<CounterExecution> serial_;
};

// The signal and wait are consecutive on the synchronization path. LDS operations may
// occur between them. Their ordering remains the responsibility of the workgroup clock.
std::optional<Phase> next_phase(std::span<NamedBarrierAction> &path, unsigned &joined,
                                unsigned allocated) {
  for (size_t i = 0; i < path.size(); ++i) {
    auto &s = path[i];
    if (s.id == -1) {
      if (s.op != S_BARRIER_SIGNAL || i + 1 >= path.size() || path[i + 1].op != S_BARRIER_WAIT ||
          path[i + 1].id != -1 || s.count) {
        return {};
      }
      Phase phase = path.first(i);
      path = path.subspan(i + 2);
      return phase;
    }
    if (s.id < 0 || s.count > 127) {
      return {};
    }
    switch (s.op) {
    case S_BARRIER_WAIT:
    case S_BARRIER_LEAVE:
      if (!joined) {
        return {};
      }
      s.id = static_cast<int>(joined);
      if (s.op == S_BARRIER_LEAVE) {
        joined = 0;
      }
      break;
    case S_BARRIER_JOIN:
      if (unsigned(s.id) > allocated) {
        return {};
      }
      joined = s.id;
      break;
    case S_BARRIER_INIT:
    case S_BARRIER_SIGNAL:
      if (s.id == 0 || unsigned(s.id) > allocated) {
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
bool required_releases(NamedBarrierPlan &plan, std::span<const Phase> paths, const Entry &entry,
                       unsigned &budget) {
  const size_t first_wait = plan.waits.size();
  for (unsigned w = 0; w < paths.size(); ++w) {
    for (const auto &s : paths[w]) {
      if (s.op == S_BARRIER_WAIT) {
        plan.waits.push_back({{w, s.pc, unsigned(s.id)}, {}});
      }
    }
  }
  auto waits = std::span(plan.waits).subspan(first_wait);
  if (waits.empty()) {
    return true;
  }

  for (unsigned source = 0; source < paths.size(); ++source) {
    if (std::ranges::none_of(paths[source], [](const auto &s) {
          return s.op == S_BARRIER_SIGNAL || s.op == S_BARRIER_LEAVE;
        })) {
      continue;
    }
    std::array<CounterHistory, barrier_slots> histories;
    std::array<size_t, kMaxNamedBarrierWaves> pos{};
    std::array<Counts, kMaxNamedBarrierWaves> consumed{};
    std::optional<NamedBarrierSite> last;
    auto step = [&](unsigned w) {
      if (pos[w] == paths[w].size()) {
        return false;
      }
      const auto &s = paths[w][pos[w]];
      const unsigned id = s.id;
      NamedBarrierSite site{w, s.pc, id};
      if (s.op == S_BARRIER_WAIT) {
        const unsigned needed = 1 + consumed[w][id] - (entry.pending_barrier[w] == id);
        if (needed && histories[id].max_notifications(entry.counters[id], budget) < needed) {
          return false;
        }
        ++consumed[w][id];
        if (last && w != source) {
          std::ranges::find(waits, site, &NamedBarrierPlan::Wait::site)->releases.push_back(*last);
        }
      } else {
        histories[id].append({w, unsigned(pos[w] + 1)}, s, entry.counters[id]);
      }
      if (w == source && (s.op == S_BARRIER_SIGNAL || s.op == S_BARRIER_LEAVE)) {
        last = site;
      }
      ++pos[w];
      return true;
    };
    while (true) {
      bool advanced = false;
      for (unsigned w = 0; w < paths.size(); ++w) {
        if (w != source) {
          while (step(w)) {
            advanced = true;
          }
        }
      }
      if (!advanced && !step(source)) {
        break;
      }
    }
    for (unsigned w = 0; w < paths.size(); ++w) {
      if (pos[w] != paths[w].size()) {
        return false;
      }
    }
  }
  return true;
}

void next_entry(Entry &entry, std::span<const Phase> paths, std::span<const unsigned> joined,
                unsigned allocated, unsigned &budget) {
  std::array<CounterHistory, barrier_slots> histories;
  std::array<Counts, kMaxNamedBarrierWaves> consumed{};
  std::array<unsigned, kMaxNamedBarrierWaves> last_clear{};
  for (unsigned w = 0; w < paths.size(); ++w) {
    unsigned step = 0;
    for (const auto &s : paths[w]) {
      ++step;
      histories[s.id].append({w, step}, s, entry.counters[s.id]);
      consumed[w][s.id] += s.op == S_BARRIER_WAIT;
      if (s.op == S_BARRIER_JOIN || s.op == S_BARRIER_LEAVE || s.op == S_BARRIER_WAIT) {
        last_clear[w] = step;
      }
    }
  }
  std::array<CounterResult, barrier_slots> results{};
  for (unsigned id = 1; id <= allocated; ++id) {
    results[id] = histories[id].after_phase(entry.counters[id], budget, paths, id);
    entry.counters[id] = results[id].state;
  }
  for (unsigned w = 0; w < paths.size(); ++w) {
    const unsigned id = joined[w];
    const auto &result = results[id];
    const bool incoming = entry.pending_barrier[w] == id;
    const bool unconsumed = consumed[w][id] < result.notifications + incoming;
    // A LEAVE clears membership before it can notify. When every possible last
    // notification was issued by this listener, its own last clear orders the two.
    const bool can_latch =
        result.notifications && (result.last.wave != w || result.last.step > last_clear[w]);
    entry.pending_barrier[w] = unconsumed && (can_latch || (incoming && !last_clear[w])) ? id : 0;
  }
}
} // namespace

std::shared_ptr<const NamedBarrierPlan>
analyze_named_barrier_protocol(std::span<NamedBarrierPath> paths, unsigned allocated) {
  if (paths.size() < 2 || paths.size() > kMaxNamedBarrierWaves || !allocated ||
      allocated >= barrier_slots) {
    return {};
  }
  std::vector<std::span<NamedBarrierAction>> remaining(paths.begin(), paths.end());
  std::vector<Phase> phases(paths.size());
  std::array<unsigned, kMaxNamedBarrierWaves> joined{};
  Entry entry;
  unsigned counter_steps = 4096;
  auto plan = std::make_shared<NamedBarrierPlan>();
  while (true) {
    for (unsigned w = 0; w < paths.size(); ++w) {
      auto phase = next_phase(remaining[w], joined[w], allocated);
      if (!phase) {
        return {};
      }
      phases[w] = *phase;
      if (entry.pending_barrier[w]) {
        // Joining or leaving before the first wait discards the incoming bit.
        for (const auto &s : *phase) {
          if (s.op == S_BARRIER_WAIT) {
            break;
          }
          if (s.op == S_BARRIER_JOIN || s.op == S_BARRIER_LEAVE) {
            entry.pending_barrier[w] = 0;
            break;
          }
        }
      }
    }
    if (!required_releases(*plan, phases, entry, counter_steps)) {
      return {};
    }
    if (std::ranges::all_of(remaining, [](auto p) { return p.empty(); })) {
      return plan;
    }
    next_entry(entry, phases, joined, allocated, counter_steps);
  }
}
} // namespace rocjitsu
