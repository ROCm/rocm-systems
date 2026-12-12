////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2020, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/util/timer.h"

#include <atomic>
#include <mutex>

namespace rocr {
namespace timer {

accurate_clock::init::init() {
  freq = os::AccurateClockFrequency();
  accurate_clock::period_ns = 1e9 / double(freq);
}

namespace {

// One reading of the fast clock, bracketed by two readings of the accurate
// clock.
struct ClockSample {
  double seconds;           // accurate clock at the middle of the bracket
  fast_clock::raw_rep raw;  // fast clock
  double width;             // time between the two accurate readings, in seconds
};

// Takes a few bracketed readings and keeps the one with the narrowest bracket,
// which is the one least disturbed by an interrupt or a thread switch.
ClockSample TakeSample() {
  const double accurate_period = 1.0 / double(os::AccurateClockFrequency());
  ClockSample best = {0.0, 0, 1e30};
  for (int i = 0; i < 5; i++) {
    const uint64_t t0 = os::ReadAccurateClock();
    std::atomic_signal_fence(std::memory_order_acq_rel);
    const fast_clock::raw_rep r = fast_clock::raw_now();
    std::atomic_signal_fence(std::memory_order_acq_rel);
    const uint64_t t1 = os::ReadAccurateClock();
    const double width = double(t1 - t0) * accurate_period;
    if (width < best.width) {
      best.seconds = (double(t0) + double(t1 - t0) * 0.5) * accurate_period;
      best.raw = r;
      best.width = width;
    }
  }
  return best;
}

std::mutex calibration_lock;

// Shortest interval the fast clock is measured over.
constexpr double kMinWindowSeconds = 1e-3;

// A measurement is accepted when the brackets at its two ends are together no
// wider than this fraction of the interval between them. Where the fast clock
// was read inside each bracket is unknown, so this bounds the relative error
// of the measured period.
constexpr double kMaxRelativeError = 1e-3;

// Fewest fast clock ticks an accepted interval may span.
constexpr fast_clock::raw_rep kMinTicks = 1000;

}  // namespace

// Measures the fast clock's tick period against the accurate clock by spinning
// for a short interval, and records it. Runs once, in the first thread that
// needs the period; a thread that needs it meanwhile waits for the result.
//
// The whole measurement is made here, in one go. A measurement spread from an
// earlier point (library load, say) to the first use would cost no spinning,
// but that span can include a system suspend, during which the accurate clock
// stops and the fast clock may not.
double fast_clock::calibrate() {
  std::lock_guard<std::mutex> guard(calibration_lock);
  double period = period_ps.load(std::memory_order_relaxed);
  if (period != 0.0) return period;

  double window = kMinWindowSeconds;
  for (;;) {
    const ClockSample begin = TakeSample();
    ClockSample end;
    do {
      end = TakeSample();
    } while (end.seconds - begin.seconds < window);

    const double elapsed = end.seconds - begin.seconds;
    if ((end.raw > begin.raw) && (end.raw - begin.raw >= kMinTicks) &&
        (begin.width + end.width <= elapsed * kMaxRelativeError)) {
      period = 1e12 * elapsed / double(end.raw - begin.raw);
      break;
    }

    // A reading was disturbed or the fast clock is too coarse for this
    // interval: measure again over a longer one.
    window += window;
  }

  period_ps.store(period, std::memory_order_relaxed);
  return period;
}

double accurate_clock::period_ns;
accurate_clock::raw_frequency accurate_clock::freq;
accurate_clock::init accurate_clock::accurate_clock_init;

#if defined(__x86_64__) || defined(_M_X64)
// Zero until calibrate() has measured it.
std::atomic<double> fast_clock::period_ps(0.0);
#else
// raw_now() counts nanoseconds here, so the period is known and nothing is
// measured.
std::atomic<double> fast_clock::period_ps(1000.0);
#endif
}   //  namespace timer
}   //  namespace rocr
