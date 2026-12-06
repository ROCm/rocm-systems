////////////////////////////////////////////////////////////////////////////////
//
// TEMPORARY INSTRUMENTATION - Remove before merging.
//
// Submission-path profiling probes for the ROCr core AQL queue, i.e. the
// native Linux/KFD path. Companion to libhsakmt/include/impl/wddm/submit_prof.h,
// which covers the WDDM thunk. Same opt-in: ROCR_SUBMIT_PROF=1, otherwise every
// probe is a predictable-branch no-op.
//
// On KFD, AqlQueue::StoreRelaxed *is* the doorbell: a store to a mapped
// doorbell page, no kernel transition. On DXG the same call forwards to
// hsaKmtQueueRingDoorbell, which ends in D3DKMTSubmitCommandToHwQueue. Timing
// it here therefore gives a directly comparable "time in RingDoorbell" figure
// for both paths.
//
// The report answers, for the threads that ring doorbells (the app threads):
//   app thread time = enqueue + GPU drain
//     enqueue   : time the thread spent outside hsa_signal_wait_*, i.e. ROCclr
//                 building packets, reserving slots, and ringing doorbells
//                 (measured between waits). The first interval on each thread
//                 (first doorbell -> first wait) is reported separately as
//                 "startup": it absorbs HIP init, code-object load, etc.
//     doorbell  : subset of enqueue spent inside AqlQueue::StoreRelaxed
//     GPU drain : time blocked in hsa_signal_wait_* waiting for the GPU
// ROCR_SUBMIT_PROF_HEADERS=1 additionally records the AQL header of each
// doorbelled packet (barrier bit, fence scopes); see HeaderCensus() for cost.
//
// This is the same split batchcount prints from the app side
// (enqueue_us / sync_us), but measured inside the runtime.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTIME_CORE_INC_SUBMIT_PROF_H_
#define HSA_RUNTIME_CORE_INC_SUBMIT_PROF_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>

namespace rocr {
namespace core {

class SubmitProf {
 public:
  static bool Enabled() {
    static const bool on = [] {
      const char* e = getenv("ROCR_SUBMIT_PROF");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
  }

  // ROCR_SUBMIT_PROF_HEADERS=1: also census AQL packet headers at doorbell
  // time. Off by default because reading the packet back from the uncached
  // ring costs ~0.65 us per doorbell and moves the run into a different
  // producer/consumer regime. The rest of the probes are in the noise.
  static bool HeaderCensus() {
    static const bool on = [] {
      const char* e = getenv("ROCR_SUBMIT_PROF_HEADERS");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
  }

  static SubmitProf& I() {
    static SubmitProf inst;
    return inst;
  }

  static uint64_t NowNs() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
  }

  // ---- doorbell ------------------------------------------------------------
  // `wptr` is the packet index ROCclr rang with; `rptr` is what the CP had
  // retired (amd_queue_.read_dispatch_id) at the time of the ring.
  void Doorbell(uint64_t wptr, uint64_t rptr, uint64_t t0, uint64_t dur_ns) {
    ThreadState& ts = Tls();
    if (!ts.submitter) {
      // First doorbell on this thread: start its app-time clock here.
      ts.submitter = true;
      ts.active_start_ns = t0;
      submitter_threads_.fetch_add(1, std::memory_order_relaxed);
    }

    doorbells_.fetch_add(1, std::memory_order_relaxed);
    doorbell_ns_.fetch_add(dur_ns, std::memory_order_relaxed);
    Max(doorbell_ns_max_, dur_ns);

    // Packets published since the previous doorbell (any queue; the harness
    // uses a single stream so this is per-queue in practice).
    uint64_t prev = last_wptr_.exchange(wptr, std::memory_order_relaxed);
    uint64_t covered = (wptr >= prev) ? (wptr - prev) : 0;
    packets_.fetch_add(covered, std::memory_order_relaxed);
    Bucket(covered_hist_, covered);

    uint64_t outstanding = (wptr >= rptr) ? (wptr - rptr) : 0;
    outstanding_sum_.fetch_add(outstanding, std::memory_order_relaxed);
    Max(outstanding_max_, outstanding);
    Bucket(outstanding_hist_, outstanding);
    if (outstanding == 0)
      ring_was_drained_.fetch_add(1, std::memory_order_relaxed);
    else if (outstanding > 1)
      ring_was_busy_.fetch_add(1, std::memory_order_relaxed);
  }

  // Distinct 16-bit AQL headers seen at doorbell time (barrier bit, fences).
  void Header(uint16_t h) {
    const uint32_t key = uint32_t(h) | 0x10000u;  // 0 means "empty slot"
    for (int i = 0; i < kHdrSlots; i++) {
      uint32_t cur = hdr_key_[i].load(std::memory_order_relaxed);
      if (cur == 0) {
        uint32_t expect = 0;
        if (hdr_key_[i].compare_exchange_strong(expect, key, std::memory_order_relaxed)) {
          hdr_count_[i].fetch_add(1, std::memory_order_relaxed);
          return;
        }
        cur = expect;
      }
      if (cur == key) {
        hdr_count_[i].fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    hdr_overflow_.fetch_add(1, std::memory_order_relaxed);
  }

  // ---- signal waits --------------------------------------------------------
  // One hsa_signal_wait_* call spanning [t0, t1]. On a submitter thread this
  // closes the current enqueue interval and adds to GPU drain; on any other
  // thread (ROCr async handler, etc.) it is only counted for reference.
  void Wait(uint64_t t0, uint64_t t1) {
    const uint64_t dur = t1 - t0;
    ThreadState& ts = Tls();
    if (!ts.submitter) {
      other_waits_.fetch_add(1, std::memory_order_relaxed);
      other_wait_ns_.fetch_add(dur, std::memory_order_relaxed);
      return;
    }
    if (!ts.seen_wait) {
      ts.seen_wait = true;
      if (t0 > ts.active_start_ns)
        startup_ns_.fetch_add(t0 - ts.active_start_ns, std::memory_order_relaxed);
    } else {
      // Clamp to the last Reset() so a pre-reset interval on any thread is
      // not attributed to the new phase.
      const uint64_t from = std::max(ts.active_start_ns, reset_ns_.load(std::memory_order_relaxed));
      if (t0 > from) {
      const uint64_t enq = t0 - from;
      enqueue_ns_.fetch_add(enq, std::memory_order_relaxed);
      enqueue_intervals_.fetch_add(1, std::memory_order_relaxed);
      Max(enqueue_ns_max_, enq);
      }
    }
    ts.active_start_ns = t1;
    drain_waits_.fetch_add(1, std::memory_order_relaxed);
    drain_ns_.fetch_add(dur, std::memory_order_relaxed);
    Max(drain_ns_max_, dur);
  }

  // RAII wrapper for the hsa_signal_wait_* entry points.
  struct WaitScope {
    uint64_t t0;
    bool on;
    WaitScope() : t0(0), on(Enabled()) {
      if (on) t0 = NowNs();
    }
    ~WaitScope() {
      if (on) I().Wait(t0, NowNs());
    }
  };

  ~SubmitProf() {
    if (Enabled()) Dump();
  }

  // Zero every counter. Lets one process attribute counters to a phase (e.g.
  // the timed loop only, excluding hipMalloc and warm-up), via the exported
  // rocrSubmitProfDumpReset(). Mirrors SubmitProf::Reset in the WDDM thunk.
  void Reset() {
    reset_ns_ = NowNs();
    startup_ns_ = 0;
    enqueue_ns_ = 0; enqueue_intervals_ = 0; enqueue_ns_max_ = 0;
    drain_ns_ = 0; drain_waits_ = 0; drain_ns_max_ = 0;
    other_waits_ = 0; other_wait_ns_ = 0;
    doorbells_ = 0; doorbell_ns_ = 0; doorbell_ns_max_ = 0;
    packets_ = 0;
    outstanding_sum_ = 0; outstanding_max_ = 0;
    ring_was_drained_ = 0; ring_was_busy_ = 0;
    for (int i = 0; i < kBuckets; i++) {
      covered_hist_[i] = 0;
      outstanding_hist_[i] = 0;
    }
    for (int i = 0; i < kHdrSlots; i++) { hdr_key_[i] = 0; hdr_count_[i] = 0; }
    hdr_overflow_ = 0;
    // last_wptr_ is a running ring index, not a count: preserved.
    // submitter_threads_ is identity, not a count: preserved.
  }

  void Dump() const {
    const uint64_t db = doorbells_.load();
    const uint64_t pk = packets_.load();
    const uint64_t enq = enqueue_ns_.load();
    const uint64_t drn = drain_ns_.load();
    const uint64_t dbns = doorbell_ns_.load();
    const uint64_t app = enq + drn;

    std::fprintf(stderr, "\n==== ROCR_SUBMIT_PROF (ROCr core AQL queue) ====\n");
    std::fprintf(stderr, "app (doorbell-ringing) threads : %llu\n",
                 (unsigned long long)submitter_threads_.load());
    std::fprintf(stderr, "app thread time                : %.3f ms  (= enqueue + GPU drain)\n",
                 app / 1e6);
    std::fprintf(stderr,
                 "  enqueue (outside waits)      : %.3f ms  (%.1f%%)  %llu intervals  "
                 "max %.1f us\n",
                 enq / 1e6, app ? 100.0 * enq / app : 0.0,
                 (unsigned long long)enqueue_intervals_.load(), enqueue_ns_max_.load() / 1e3);
    std::fprintf(stderr,
                 "    RingDoorbell (all, incl. startup): %.3f ms  (%.1f%% of enqueue)\n",
                 dbns / 1e6, enq ? 100.0 * dbns / enq : 0.0);
    std::fprintf(stderr,
                 "  GPU drain (signal waits)     : %.3f ms  (%.1f%%)  %llu waits  "
                 "max %.1f us\n",
                 drn / 1e6, app ? 100.0 * drn / app : 0.0,
                 (unsigned long long)drain_waits_.load(), drain_ns_max_.load() / 1e3);
    std::fprintf(stderr, "  (startup, excluded           : %.3f ms  first doorbell -> first wait)\n",
                 startup_ns_.load() / 1e6);
    if (other_waits_.load())
      std::fprintf(stderr, "  (non-app-thread waits        : %llu, %.3f ms, not counted)\n",
                   (unsigned long long)other_waits_.load(), other_wait_ns_.load() / 1e6);

    std::fprintf(stderr, "RingDoorbell (AqlQueue::StoreRelaxed; KFD = MMIO store, no syscall):\n");
    std::fprintf(stderr, "  doorbells                    : %llu\n", (unsigned long long)db);
    std::fprintf(stderr, "  AQL packets published        : %llu\n", (unsigned long long)pk);
    if (db) {
      std::fprintf(stderr, "  packets per doorbell         : %.2f\n", double(pk) / double(db));
      std::fprintf(stderr, "  time in RingDoorbell         : %.3f ms total, %.3f us avg, %.3f us max\n",
                   dbns / 1e6, double(dbns) / double(db) / 1e3, doorbell_ns_max_.load() / 1e3);
      std::fprintf(stderr, "  outstanding at doorbell      : avg %.2f  max %llu\n",
                   double(outstanding_sum_.load()) / double(db),
                   (unsigned long long)outstanding_max_.load());
      std::fprintf(stderr, "    ring drained (==0)         : %llu  (%.1f%%)\n",
                   (unsigned long long)ring_was_drained_.load(),
                   100.0 * double(ring_was_drained_.load()) / double(db));
      std::fprintf(stderr, "    ring busy (>1)             : %llu  (%.1f%%)\n",
                   (unsigned long long)ring_was_busy_.load(),
                   100.0 * double(ring_was_busy_.load()) / double(db));
      DumpHist("  packets/doorbell hist        ", covered_hist_);
      DumpHist("  outstanding hist             ", outstanding_hist_);
    }

    bool any_hdr = false;
    for (int i = 0; i < kHdrSlots; i++)
      if (hdr_key_[i].load()) any_hdr = true;
    if (any_hdr) {
      std::fprintf(stderr, "AQL packet headers at doorbell (bit15..0):\n");
      static const char* scope[4] = {"NONE", "AGENT", "SYSTEM", "?3"};
      for (int i = 0; i < kHdrSlots; i++) {
        const uint32_t k = hdr_key_[i].load();
        if (!k) continue;
        const uint16_t h = uint16_t(k & 0xFFFF);
        std::fprintf(stderr,
                     "  0x%04x x%-10llu type=%u barrier=%u scacquire=%s screlease=%s\n", h,
                     (unsigned long long)hdr_count_[i].load(), unsigned(h & 0xFF),
                     unsigned((h >> 8) & 0x1), scope[(h >> 9) & 0x3], scope[(h >> 11) & 0x3]);
      }
      if (hdr_overflow_.load())
        std::fprintf(stderr, "  (+%llu in unrecorded distinct headers)\n",
                     (unsigned long long)hdr_overflow_.load());
    }
    std::fprintf(stderr, "================================================\n");
  }

 private:
  SubmitProf() = default;

  struct ThreadState {
    bool submitter = false;
    bool seen_wait = false;
    uint64_t active_start_ns = 0;
  };
  static ThreadState& Tls() {
    static thread_local ThreadState ts;
    return ts;
  }

  // 0, 1, 2, 3-4, 5-8, 9-16, 17-64, >64
  static constexpr int kBuckets = 8;
  static int BucketOf(uint64_t v) {
    if (v == 0) return 0;
    if (v == 1) return 1;
    if (v <= 2) return 2;
    if (v <= 4) return 3;
    if (v <= 8) return 4;
    if (v <= 16) return 5;
    if (v <= 64) return 6;
    return 7;
  }
  static void Bucket(std::atomic<uint64_t>* h, uint64_t v) {
    h[BucketOf(v)].fetch_add(1, std::memory_order_relaxed);
  }
  static void Max(std::atomic<uint64_t>& slot, uint64_t v) {
    uint64_t cur = slot.load(std::memory_order_relaxed);
    while (v > cur && !slot.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
  }
  static void DumpHist(const char* label, const std::atomic<uint64_t>* h) {
    static const char* names[kBuckets] = {"0", "1", "2", "3-4", "5-8", "9-16", "17-64", ">64"};
    std::fprintf(stderr, "%s:", label);
    for (int i = 0; i < kBuckets; i++) {
      const uint64_t v = h[i].load();
      if (v) std::fprintf(stderr, "  %s=%llu", names[i], (unsigned long long)v);
    }
    std::fprintf(stderr, "\n");
  }

  std::atomic<uint64_t> submitter_threads_{0};
  std::atomic<uint64_t> startup_ns_{0};
  std::atomic<uint64_t> reset_ns_{0};
  std::atomic<uint64_t> enqueue_ns_{0}, enqueue_intervals_{0}, enqueue_ns_max_{0};
  std::atomic<uint64_t> drain_ns_{0}, drain_waits_{0}, drain_ns_max_{0};
  std::atomic<uint64_t> other_waits_{0}, other_wait_ns_{0};

  std::atomic<uint64_t> doorbells_{0}, doorbell_ns_{0}, doorbell_ns_max_{0};
  std::atomic<uint64_t> packets_{0}, last_wptr_{0};
  std::atomic<uint64_t> outstanding_sum_{0}, outstanding_max_{0};
  std::atomic<uint64_t> ring_was_drained_{0}, ring_was_busy_{0};
  std::atomic<uint64_t> covered_hist_[kBuckets]{};
  std::atomic<uint64_t> outstanding_hist_[kBuckets]{};

  static constexpr int kHdrSlots = 8;
  std::atomic<uint32_t> hdr_key_[kHdrSlots]{};
  std::atomic<uint64_t> hdr_count_[kHdrSlots]{};
  std::atomic<uint64_t> hdr_overflow_{0};
};

}  // namespace core
}  // namespace rocr

#endif  // HSA_RUNTIME_CORE_INC_SUBMIT_PROF_H_
