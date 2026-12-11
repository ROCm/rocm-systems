// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file clocked.h
/// @brief CRTP mixin for clock-driven simulation components.

#ifndef SIMDOJO_SIM_CLOCKED_H_
#define SIMDOJO_SIM_CLOCKED_H_

#include "simdojo/sim/clock_domain.h"
#include "simdojo/sim/component.h"
#include "simdojo/sim/event_queue.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace simdojo {

/// @brief CRTP mixin for components that operate on a clock.
///
/// @details Derives clock period and phase from a ClockDomain. Subclasses
/// override advance() which is called on each rising edge. Owns a
/// reusable Event that is enqueued into the engine at each cycle. Edges fall
/// on ClockDomain::edge(), so a clock whose frequency does not divide
/// TICKS_PER_SECOND keeps its frequency exactly; clock_cycle() numbers them.
///
/// @tparam Base A Component-derived type (i.e., Component, CompositeComponent).
template <typename Base> class Clocked : public Base {
public:
  /// @brief Construct a clocked component in the given clock domain.
  /// @param name Human-readable component name.
  /// @param domain Clock domain that provides period and phase.
  Clocked(std::string name, const ClockDomain &domain) : Base(std::move(name)), domain_(domain) {}

  /// @brief Start the clock on its first edge when the simulation starts.
  /// @details A clock that resume_clock() already started, for example from
  /// a parent's startup(), keeps its pending edge.
  void startup() override {
    assert(this->engine() && "Clocked component must be added to a topology before startup()");
    resume_clock(0);
  }

  /// @brief Stop clocking when the simulation ends.
  /// @details An engine's shutdown discards its queued events, the next clock
  /// edge included, so the clock is no longer running. A component recreated
  /// in a new engine generation then starts its clock again in startup() or
  /// resume_clock(). An override must call this.
  void shutdown() override {
    running_ = false;
    Base::shutdown();
  }

  /// @brief Resume clocking from the next clock edge at or after the given tick.
  /// No-op if already running.
  /// @param after Earliest tick from which to resume clocking.
  void resume_clock(Tick after) {
    if (running_) {
      return;
    }
    running_ = true;
    edge_ = std::max<uint64_t>(1, domain_.cycle_at_or_after(after));
    this->schedule_event(&clock_event_, domain_.edge(edge_));
  }

  /// @brief Return the index of this component's current clock edge.
  /// @details During advance(), the edge being processed:
  /// clock_domain().edge(clock_cycle()) is its tick. Between edges while the
  /// clock runs, the next edge scheduled. After advance() returns false and
  /// stops the clock, the edge it processed. After shutdown() stops a running
  /// clock, the pending edge that shutdown discarded, which advance() never
  /// processed; a model that reports the last cycle it processed should
  /// record clock_cycle() in advance(). Edges count from the domain's phase
  /// offset, not from when this clock started, so components of one domain
  /// agree on the cycle of a tick. The index saturates at UINT64_MAX, an edge
  /// at TICK_MAX, so a clock that reaches it keeps clocking at TICK_MAX
  /// rather than wrapping back to tick zero. Only a single-threaded engine
  /// delivers edges at TICK_MAX: a multi-threaded engine takes TICK_MAX as
  /// having no events pending, so it can finish with such an edge undelivered
  /// and running() still true.
  /// @returns Edge index.
  uint64_t clock_cycle() const { return edge_; }

  /// @brief Return whether the clock is currently running.
  /// @retval true Clock is active and scheduling events.
  /// @retval false Clock is stopped.
  bool running() const { return running_; }

  /// @brief Return the clock domain this component belongs to.
  /// @returns Const reference to the clock domain.
  const ClockDomain &clock_domain() const { return domain_; }

  /// @brief Return clock period in simulation ticks.
  /// @returns Period in ticks.
  Tick period() const { return domain_.period(); }

  /// @brief Return clock frequency in Hz.
  /// @returns Frequency in Hz.
  uint64_t frequency() const { return domain_.frequency(); }

  /// @brief Execute one quantum of work on the rising clock edge.
  /// @param now The simulation tick of this clock edge.
  /// @retval true Continue clocking.
  /// @retval false Halt this component's clock.
  virtual bool advance(Tick now) = 0;

private:
  const ClockDomain &domain_; ///< Clock source for period/phase.
  /// @brief Reusable clock edge event. Handler re-enqueues on the next edge
  /// if advance() returns true, otherwise stops the clock.
  Event clock_event_{this, EventType::TIMER_CALLBACK, [this](Tick now, Message *) {
                       if (advance(now)) {
                         if (edge_ < std::numeric_limits<uint64_t>::max()) {
                           ++edge_;
                         }
                         this->schedule_event(&clock_event_, domain_.edge(edge_));
                       } else {
                         running_ = false;
                       }
                     }};
  bool running_ = false; ///< True while the clock is active.
  uint64_t edge_ = 0;    ///< Index of the current clock edge; see clock_cycle().
};

} // namespace simdojo

#endif // SIMDOJO_SIM_CLOCKED_H_
