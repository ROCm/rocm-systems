// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file clock_domain.h
/// @brief Clock domain definition for shared frequency, period, and phase among components.

#ifndef SIMDOJO_SIM_CLOCK_DOMAIN_H_
#define SIMDOJO_SIM_CLOCK_DOMAIN_H_

#include "simdojo/sim/sim_types.h"

#include "util/big_int.h"
#include "util/diagnostic.h"
#include "util/result.h"
#include <cstdint>
#include <string>
#include <utility>

namespace simdojo {

/// @brief Delay an event without wrapping its timestamp into the past.
constexpr Tick add_ticks(Tick at, Tick delay) {
  return delay > kMaxTick - at ? kMaxTick : at + delay;
}

/// @brief A clock domain defines a shared clock source for simulation
/// components.
///
/// @details Components in the same clock domain share identical frequency,
/// period, and phase offset. Derived domains can be created from a parent
/// by using a divider.
class ClockDomain {
public:
  /// @brief Create a clock domain with a positive frequency.
  /// @param name Human-readable domain name.
  /// @param frequency_hz Clock frequency in Hz.
  /// @param phase_offset Phase offset in simulation ticks.
  /// @param emit_error Destination for failure diagnostics. Omitting it discards the message.
  /// @returns A domain, or failure with a diagnostic if the frequency is zero
  /// or exceeds TICKS_PER_SECOND.
  static util::FailureOr<ClockDomain> create(std::string name, uint64_t frequency_hz,
                                             Tick phase_offset = 0,
                                             util::DiagnosticEmitter emit_error = {}) {
    if (frequency_hz == 0) {
      return emit_error.emit() << "Clock frequency must be positive";
    }
    if (frequency_hz > TICKS_PER_SECOND) {
      return emit_error.emit() << "Clock frequency must not exceed " << TICKS_PER_SECOND << " Hz";
    }
    return ClockDomain(std::move(name), frequency_hz, phase_offset);
  }

  /// @brief Create a derived domain with a divided frequency.
  /// @param[in] name Name for the derived domain.
  /// @param[in] divisor Frequency divisor (parent freq / divisor).
  /// @param[in] phase_offset Additional phase offset in simulation ticks.
  /// @param emit_error Destination for failure diagnostics. Omitting it discards the message.
  /// @returns A domain, or failure for an invalid divisor, frequency or phase.
  util::FailureOr<ClockDomain> derive(std::string name, uint32_t divisor, Tick phase_offset = 0,
                                      util::DiagnosticEmitter emit_error = {}) const {
    if (divisor == 0) {
      return emit_error.emit() << "Clock divisor must be positive";
    }
    if (phase_offset > kMaxTick - phase_offset_) {
      return emit_error.emit() << "Derived clock phase exceeds the simulation tick range";
    }
    return create(std::move(name), frequency_ / divisor, phase_offset_ + phase_offset, emit_error);
  }

  /// @brief Return the human-readable domain name.
  /// @returns Const reference to the domain name.
  const std::string &name() const { return name_; }

  /// @brief Return the clock frequency in Hz.
  /// @returns Frequency in Hz.
  uint64_t frequency() const { return frequency_; }

  /// @brief Return the clock period in simulation ticks.
  /// @details The exact period, TICKS_PER_SECOND / frequency, rounded down to
  /// a whole tick. Clock edges do not accumulate that rounding; see edge().
  /// @returns Period in ticks.
  Tick period() const { return period_; }

  /// @brief Return the phase offset in simulation ticks.
  /// @returns Phase offset in ticks.
  Tick phase_offset() const { return phase_offset_; }

  /// @brief Return the tick of rising edge @p edge_index.
  /// @details Edges lie on the exact period, rounded down to a tick once per
  /// edge rather than once per period, so they never drift from the
  /// frequency:
  ///
  /// @code
  ///   edge(n) = phase_offset + floor(n * TICKS_PER_SECOND / frequency)
  ///
  ///   3 GHz:  edge   0    1    2     3     4     5     6
  ///           tick   0  333  666  1000  1333  1666  2000
  ///           gap      333  333   334   333   333   334
  /// @endcode
  ///
  /// Stepping by period() instead would put edge 3e9 at 0.999 s rather than
  /// 1 s. Edge 0 is the phase offset; a clocked component's first edge is
  /// edge(1). A frequency that divides TICKS_PER_SECOND has a whole-tick
  /// period, and its edges are computed without the wide division. The
  /// product of an edge index and TICKS_PER_SECOND can exceed 64 bits, so it
  /// is formed in util::uint128_t.
  /// @param edge_index Edge index.
  /// @returns The edge's tick, or kMaxTick if it lies beyond kMaxTick.
  Tick edge(uint64_t edge_index) const {
    const util::uint128_t offset =
        exact_ ? util::uint128_t{edge_index} * period_
               : util::uint128_t{edge_index} * TICKS_PER_SECOND / frequency_;
    if (offset > kMaxTick - phase_offset_) {
      return kMaxTick;
    }
    return phase_offset_ + static_cast<Tick>(offset);
  }

  /// @brief Return the tick of the first edge at or after @p tick.
  /// @param tick Simulation tick.
  /// @returns The edge's tick, or kMaxTick if it lies beyond kMaxTick.
  Tick next_edge(Tick tick) const { return edge(cycle_at_or_after(tick)); }

  /// @brief Return the index of the first edge at or after @p tick.
  /// @details The inverse of edge(): edge(cycle_at_or_after(t)) >= t, and the
  /// edge before it is earlier than t. A tick at or before the phase offset
  /// is edge 0.
  /// @param tick Simulation tick.
  /// @returns Edge index.
  uint64_t cycle_at_or_after(Tick tick) const {
    if (tick <= phase_offset_) {
      return 0;
    }
    // edge(n) >= tick exactly when n * TICKS_PER_SECOND / frequency >= tick - phase_offset.
    const util::uint128_t scaled = util::uint128_t{tick - phase_offset_} * frequency_;
    return static_cast<uint64_t>((scaled + TICKS_PER_SECOND - 1) / TICKS_PER_SECOND);
  }

  /// @brief First cycle at least @p delay ticks after @p at.
  uint64_t cycle_after(Tick at, Tick delay) const {
    return cycle_at_or_after(add_ticks(at, delay));
  }

  /// @brief Quantize a latency to the nearest cycle, independent of phase.
  /// A positive latency takes at least one cycle. Exact half cycles round up.
  /// Use cycle_at_or_after() for an absolute arrival deadline.
  uint64_t latency_cycles(Tick duration) const {
    if (duration == 0) {
      return 0;
    }
    const util::uint128_t scaled = util::uint128_t{duration} * frequency_;
    const auto n = static_cast<uint64_t>((scaled + TICKS_PER_SECOND / 2) / TICKS_PER_SECOND);
    return n == 0 ? 1 : n;
  }

private:
  // Only create() calls this constructor, after validating a usable frequency.
  ClockDomain(std::string name, uint64_t frequency_hz, Tick phase_offset)
      : name_(std::move(name)), frequency_(frequency_hz), period_(TICKS_PER_SECOND / frequency_hz),
        phase_offset_(phase_offset), exact_(TICKS_PER_SECOND % frequency_hz == 0) {}

  const std::string name_;
  const uint64_t frequency_;
  const Tick period_;
  const Tick phase_offset_;
  /// True when the frequency divides TICKS_PER_SECOND, so period_ is exact and
  /// edge() can multiply by it instead of dividing.
  const bool exact_;
};

} // namespace simdojo

#endif // SIMDOJO_SIM_CLOCK_DOMAIN_H_
