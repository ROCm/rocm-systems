/* TEMPORARY INSTRUMENTATION - Remove before merging.
 *
 * App-thread accounting for the AQL dispatch path, to answer: when HIP graphs
 * cut doorbell syscalls on the native-AQL path but buy no throughput, where is
 * the time actually going?
 *
 * The submit-side probes in libhsakmt/impl/wddm/submit_prof.h cover everything
 * from RingDoorbell down. They cannot see the producer side, so they cannot
 * distinguish "the app thread had spare capacity and graphs freed more of it"
 * from "the app thread was already blocked waiting on the GPU". That is exactly
 * the distinction needed here, and it lives in ReserveAqlSlots: the ring-full
 * spin is where a producer blocks when the consumer is the bottleneck.
 *
 * Opt in with CLR_DISPATCH_PROF=1; every probe is a predictable-branch no-op
 * otherwise. Report is printed via std::atexit.
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace amd::roc {

class ClrDispatchProf {
 public:
  static bool Enabled() {
    static const bool on = [] {
      const char* e = getenv("CLR_DISPATCH_PROF");
      return e != nullptr && atoi(e) != 0;
    }();
    return on;
  }

  static uint64_t NowNs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
  }

  static ClrDispatchProf& I() {
    static ClrDispatchProf inst;
    return inst;
  }

  // One ReserveAqlSlots call. `stall_ns` is time spent in the ring-full yield
  // loop; `yields` is how many times it went round. Both are zero on the fast
  // path, which is the common case when the GPU is keeping up.
  void Reserve(uint64_t total_ns, uint64_t stall_ns, uint32_t yields) {
    reserve_calls_.fetch_add(1, std::memory_order_relaxed);
    reserve_ns_.fetch_add(total_ns, std::memory_order_relaxed);
    if (yields != 0) {
      reserve_stalled_calls_.fetch_add(1, std::memory_order_relaxed);
      reserve_stall_ns_.fetch_add(stall_ns, std::memory_order_relaxed);
      reserve_yields_.fetch_add(yields, std::memory_order_relaxed);
      Max(reserve_stall_ns_max_, stall_ns);
    }
  }

  // Interval between the end of one ReserveAqlSlots and the start of the next,
  // on the same producer thread. This is the time the producer spent somewhere
  // other than reserving a slot: writing packets, setting kernargs, ringing the
  // doorbell, or blocked. Pairing it with SignalWait below splits "busy" from
  // "blocked", which is what decides whether the producer could ever go faster.
  void Gap(uint64_t ns) {
    gap_count_.fetch_add(1, std::memory_order_relaxed);
    gap_ns_.fetch_add(ns, std::memory_order_relaxed);
    Max(gap_ns_max_, ns);
  }

  // WaitForSignal returned immediately because the signal had already been
  // retired - no blocking occurred.
  void SignalWaitFast() { wait_fast_.fetch_add(1, std::memory_order_relaxed); }

  // WaitForSignal had to actually wait. This is producer time blocked on the GPU.
  void SignalWaitBlocked(uint64_t ns) {
    wait_blocked_.fetch_add(1, std::memory_order_relaxed);
    wait_ns_.fetch_add(ns, std::memory_order_relaxed);
    Max(wait_ns_max_, ns);
  }

  // RAII so every return path out of WaitForSignal is covered.
  struct WaitScope {
    uint64_t t0;
    bool on;
    WaitScope() : t0(0), on(ClrDispatchProf::Enabled()) {
      if (on) t0 = ClrDispatchProf::NowNs();
    }
    ~WaitScope() {
      if (on) ClrDispatchProf::I().SignalWaitBlocked(ClrDispatchProf::NowNs() - t0);
    }
  };

  // Wall time of the whole process region we care about. Started lazily on the
  // first Reserve() so model load and GGUF mmap are excluded.
  void NoteStart() {
    uint64_t expected = 0;
    start_ns_.compare_exchange_strong(expected, NowNs(), std::memory_order_relaxed);
  }

  void Dump() const {
    const uint64_t calls = reserve_calls_.load();
    if (calls == 0) return;
    const uint64_t wall = NowNs() - start_ns_.load();
    const uint64_t stall = reserve_stall_ns_.load();
    const uint64_t total = reserve_ns_.load();

    std::fprintf(stderr, "\n==== CLR_DISPATCH_PROF (AQL producer side) ====\n");
    std::fprintf(stderr, "  wall since first dispatch : %.1f ms\n", wall / 1e6);
    std::fprintf(stderr, "  ReserveAqlSlots calls     : %llu\n",
                 static_cast<unsigned long long>(calls));
    std::fprintf(stderr, "  time in ReserveAqlSlots   : %.3f ms  (%.2f%% of wall)  avg %.3f us\n",
                 total / 1e6, wall ? 100.0 * total / wall : 0.0, total / 1e3 / calls);
    std::fprintf(stderr, "  ring-full stalled calls   : %llu  (%.2f%% of calls)\n",
                 static_cast<unsigned long long>(reserve_stalled_calls_.load()),
                 100.0 * reserve_stalled_calls_.load() / calls);
    std::fprintf(stderr, "  time stalled on ring-full : %.3f ms  (%.2f%% of wall)  max %.1f us\n",
                 stall / 1e6, wall ? 100.0 * stall / wall : 0.0,
                 reserve_stall_ns_max_.load() / 1e3);
    std::fprintf(stderr, "  yield iterations          : %llu\n",
                 static_cast<unsigned long long>(reserve_yields_.load()));

    const uint64_t waitns = wait_ns_.load();
    const uint64_t gapns = gap_ns_.load();
    std::fprintf(stderr, "  --- producer time split ---\n");
    std::fprintf(stderr, "  inter-dispatch gap total  : %.1f ms (%.2f%% of wall)  avg %.3f us  max %.1f us\n",
                 gapns / 1e6, wall ? 100.0 * gapns / wall : 0.0,
                 gap_count_.load() ? gapns / 1e3 / gap_count_.load() : 0.0,
                 gap_ns_max_.load() / 1e3);
    std::fprintf(stderr, "  WaitForSignal fast returns: %llu  (signal already retired)\n",
                 static_cast<unsigned long long>(wait_fast_.load()));
    std::fprintf(stderr, "  WaitForSignal blocked     : %llu calls, %.1f ms (%.2f%% of wall)  max %.1f us\n",
                 static_cast<unsigned long long>(wait_blocked_.load()),
                 waitns / 1e6, wall ? 100.0 * waitns / wall : 0.0, wait_ns_max_.load() / 1e3);
    std::fprintf(stderr, "  >> blocked on ring-full   : %.2f%% of wall\n",
                 wall ? 100.0 * stall / wall : 0.0);
    std::fprintf(stderr, "  >> blocked in signal wait : %.2f%% of wall\n",
                 wall ? 100.0 * waitns / wall : 0.0);
    std::fprintf(stderr, "===============================================\n");
  }

 private:
  ClrDispatchProf() {
    // Registered with atexit rather than relying on a static destructor: the
    // DLL unload order on Windows has burned this before.
    std::atexit([] { ClrDispatchProf::I().Dump(); });
  }

  static void Max(std::atomic<uint64_t>& slot, uint64_t v) {
    uint64_t cur = slot.load(std::memory_order_relaxed);
    while (v > cur && !slot.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
  }

  std::atomic<uint64_t> start_ns_{0};
  std::atomic<uint64_t> reserve_calls_{0};
  std::atomic<uint64_t> reserve_ns_{0};
  std::atomic<uint64_t> reserve_stalled_calls_{0};
  std::atomic<uint64_t> reserve_stall_ns_{0};
  std::atomic<uint64_t> reserve_stall_ns_max_{0};
  std::atomic<uint64_t> reserve_yields_{0};
  std::atomic<uint64_t> gap_count_{0};
  std::atomic<uint64_t> gap_ns_{0};
  std::atomic<uint64_t> gap_ns_max_{0};
  std::atomic<uint64_t> wait_fast_{0};
  std::atomic<uint64_t> wait_blocked_{0};
  std::atomic<uint64_t> wait_ns_{0};
  std::atomic<uint64_t> wait_ns_max_{0};
};

}  // namespace amd::roc
