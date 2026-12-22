// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file clocked.h
/// @brief Clock-driven simulation components.

#ifndef SIMDOJO_SIM_CLOCKED_H_
#define SIMDOJO_SIM_CLOCKED_H_

#include "simdojo/sim/clock_domain.h"
#include "simdojo/sim/component.h"
#include "simdojo/sim/event.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace simdojo {

/// @brief Run consecutive or sparse rising edges on the owning partition.
/// @tparam Base A Component-derived type constructible from a name.
template <typename Base> class Clocked : public Base {
public:
  /// @brief Borrow a shared clock domain that outlives the component.
  Clocked(std::string name, const ClockDomain &domain) : Base(std::move(name)), domain_(domain) {}

  /// @brief Own a component-local domain constructed during configuration.
  Clocked(std::string name, ClockDomain &&domain)
      : Base(std::move(name)), owned_(std::make_unique<ClockDomain>(std::move(domain))),
        domain_(*owned_) {}

  void startup() override {
    assert(this->engine() && "Clocked component must be added to a topology before startup()");
    resume_clock(0);
  }

  /// @brief Forget pending edges when the engine discards its event queue.
  void shutdown() override {
    next_cycle_ = 0;
    cycle_ = 0;
    Base::shutdown();
  }

  /// @brief Start an idle clock on the first future edge at or after @p after.
  void resume_clock(Tick after) {
    if (!running()) {
      wake_on(domain_.cycle_at_or_after(after));
    }
  }

  /// @brief First future edge that can sample an input ready at @p ready.
  /// @param setup_ticks Minimum separation from the calling event, in ticks.
  uint64_t landing_cycle(Tick ready, Tick setup_ticks = 1) const {
    const Tick earliest = add_ticks(this->current_tick(), std::max<Tick>(1, setup_ticks));
    return std::max<uint64_t>(1, domain_.cycle_at_or_after(std::max(earliest, ready)));
  }

  /// @brief Request one edge, keeping the earliest request. Past edges roll
  /// forward to the first future edge. The caller retains any later work and
  /// requests its next edge from advance().
  void wake_on(uint64_t cycle) {
    cycle = std::max<uint64_t>(1, cycle);
    if (next_cycle_ && next_cycle_ <= cycle) {
      return;
    }
    Tick edge = domain_.edge(cycle);
    const Tick now = this->current_tick();
    if (edge <= now) {
      if (now == kMaxTick) {
        return;
      }
      cycle = std::max<uint64_t>(1, domain_.cycle_after(now, 1));
      edge = domain_.edge(cycle);
    }
    arm(cycle, edge);
  }

  /// @brief Bring an idle or deferred clock forward to the next edge.
  /// Work arriving during advance() is observed by the running callback.
  void wake_next() {
    if (advancing_ || !this->engine() || (next_cycle_ && next_cycle_ == cycle_ + 1)) {
      return;
    }
    wake_on(1);
  }

  /// @brief Absolute cycle of the executing or most recently executed edge.
  /// Zero before the first edge of an engine generation.
  uint64_t clock_cycle() const { return cycle_; }

  /// @brief Whether the clock is executing or has a pending edge.
  bool running() const { return advancing_ || next_cycle_ != 0; }

  const ClockDomain &clock_domain() const { return domain_; }
  Tick period() const { return domain_.period(); }
  uint64_t frequency() const { return domain_.frequency(); }

  /// @brief Execute one rising edge. Return true to request the adjacent
  /// edge, or false to fire again only when explicitly scheduled.
  virtual bool advance(Tick now) = 0;

private:
  void arm(uint64_t cycle, Tick edge) {
    if (next_cycle_ && next_cycle_ <= cycle) {
      return;
    }
    if (std::exchange(next_cycle_, cycle)) {
      this->bring_forward(&clock_event_, edge);
    } else {
      this->schedule_event(&clock_event_, edge);
    }
  }

  void fire(Tick now) {
    assert(next_cycle_ && domain_.edge(next_cycle_) == now);
    cycle_ = std::exchange(next_cycle_, 0);
    advancing_ = true;
    const bool again = advance(now);
    advancing_ = false;
    if (again && now != kMaxTick) {
      arm(cycle_ + 1, domain_.edge(cycle_ + 1));
    }
  }

  const std::unique_ptr<ClockDomain> owned_;
  const ClockDomain &domain_;
  Event clock_event_{this, EventType::TIMER_CALLBACK, [this](Tick now, Message *) { fire(now); }};
  uint64_t cycle_ = 0;
  uint64_t next_cycle_ = 0; ///< Zero when no clock event is pending.
  bool advancing_ = false;
};

} // namespace simdojo

#endif // SIMDOJO_SIM_CLOCKED_H_
