////////////////////////////////////////////////////////////////////////////////
//
// Submission-path profiling probes for the WDDM thunk. Investigation aid, not
// production telemetry: opt in with ROCR_SUBMIT_PROF=1, otherwise every probe
// is a predictable-branch no-op.
//
// What this is for. On the native-AQL path a doorbell is
// D3DKMTSubmitCommandToHwQueue -- a kernel transition on the application
// thread -- whereas on Linux/KFD the same doorbell is a store to a mapped BAR
// page. The open question is whether those submits are *necessary*: the KMD
// consumes the ring via the wptr/rptr registered at D3DKMTCreateHwQueue, and
// SubmitToAqlQueue passes CommandLength=64 (one packet) while demonstrably
// covering many, so the submitted extent is advisory. If the GPU already has
// unconsumed packets when we ring, the kick may be redundant.
//
// So the headline metric here is `outstanding` = wptr_at_doorbell - rptr. A
// doorbell rung while outstanding > 1 is a candidate for elision.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSAKMT_WDDM_SUBMIT_PROF_H
#define HSAKMT_WDDM_SUBMIT_PROF_H

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace wsl {
namespace thunk {

class SubmitProf {
 public:
  // Cached once. A relaxed load of a bool is noise next to a ~10 us syscall,
  // but it also keeps the probes out of the way when profiling is off.
  static bool Enabled() {
    static const bool on = [] {
      const char* e = getenv("ROCR_SUBMIT_PROF");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
  }

  static SubmitProf& I() {
    static SubmitProf inst;
    return inst;
  }

  // Experiment knob, ROCR_AQL_DOORBELL_MULTIPLY=N: issue each native-AQL
  // doorbell N times instead of once.
  //
  // Extra kicks are idempotent -- the KMD consumes the ring via the wptr/rptr
  // registered at D3DKMTCreateHwQueue, and the submitted CommandBuffer extent
  // is advisory (64 bytes declared while demonstrably covering ~16 packets) --
  // so this inflates submit count without altering the dispatch stream. That
  // separates "each submit costs GPU time" from "each dispatch costs GPU time",
  // which the profile counters alone cannot distinguish. Raising it should be
  // free on the GPU side if submits only cost CPU.
  static int DoorbellMultiply() {
    static const int n = [] {
      const char* e = getenv("ROCR_AQL_DOORBELL_MULTIPLY");
      const int v = e ? atoi(e) : 1;
      return v < 1 ? 1 : (v > 64 ? 64 : v);
    }();
    return n;
  }

  using Clock = std::chrono::steady_clock;
  static uint64_t NowNs() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        Clock::now().time_since_epoch())
                        .count());
  }

  // ---- native-AQL doorbell -------------------------------------------------
  // `wptr` is the index ROCr just published; `rptr` is what the CP has retired.
  void AqlDoorbell(uint64_t wptr, uint64_t rptr, uint64_t dur_ns) {
    aql_doorbells_.fetch_add(1, std::memory_order_relaxed);
    aql_doorbell_ns_.fetch_add(dur_ns, std::memory_order_relaxed);

    // Packets this doorbell published since the previous one. Serialised on
    // last_wptr_ so a concurrent producer cannot double-count; profiling-only
    // contention, and the AQL doorbell is already serialised by the syscall.
    uint64_t prev = last_wptr_.exchange(wptr, std::memory_order_relaxed);
    uint64_t covered = (wptr >= prev) ? (wptr - prev) : 0;
    aql_packets_.fetch_add(covered, std::memory_order_relaxed);
    Bucket(covered_hist_, covered);

    // The elision signal: how much work the GPU had still unconsumed when we
    // paid for this kick.
    uint64_t outstanding = (wptr >= rptr) ? (wptr - rptr) : 0;
    outstanding_sum_.fetch_add(outstanding, std::memory_order_relaxed);
    Max(outstanding_max_, outstanding);
    Bucket(outstanding_hist_, outstanding);
    if (outstanding == 0)
      ring_was_drained_.fetch_add(1, std::memory_order_relaxed);
    else if (outstanding > 1)
      ring_was_busy_.fetch_add(1, std::memory_order_relaxed);
  }

  // A doorbell the elision experiment skipped. Counted but not timed: the
  // whole point is that it costs nothing.
  void AqlDoorbellElided(uint64_t wptr, uint64_t rptr) {
    aql_elided_.fetch_add(1, std::memory_order_relaxed);
    uint64_t prev = last_wptr_.exchange(wptr, std::memory_order_relaxed);
    if (wptr >= prev) aql_packets_.fetch_add(wptr - prev, std::memory_order_relaxed);
    (void)rptr;
  }

  // ROCR_AQL_DOORBELL_ELIDE=1, see the call site in ComputeQueue::RingDoorbell.
  static bool DoorbellElide() {
    static const bool on = [] {
      const char* e = getenv("ROCR_AQL_DOORBELL_ELIDE");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
  }

  // ---- PM4 "doorbell" -----------------------------------------------------
  // The PM4 path's RingDoorbell is a condvar notify_one(), not a submit. Timed
  // so the structural claim ("PM4 replaces a syscall with a wakeup") is a
  // measurement, and counted so we can show ROCclr rings it once per dispatch
  // here while skipping 15 of every 16 on the native-AQL path.
  void Pm4Notify(uint64_t dur_ns) {
    pm4_notify_calls_.fetch_add(1, std::memory_order_relaxed);
    pm4_notify_ns_.fetch_add(dur_ns, std::memory_order_relaxed);
    NoteTid(notify_tid_, notify_tid_multi_);
  }

  // ---- AQL packet header --------------------------------------------------
  // Records the distinct 16-bit headers ROCclr actually publishes, so the
  // barrier bit and the scacquire/screlease scopes are read off a running
  // workload rather than inferred from the header-construction source.
  // Lock-free linear probe over a tiny table; the set is expected to be ~2.
  void Header(uint16_t h) {
    const uint32_t key = uint32_t(h) | 0x10000u;  // 0 means "empty slot"
    for (int i = 0; i < kHdrSlots; i++) {
      uint32_t cur = hdr_key_[i].load(std::memory_order_relaxed);
      if (cur == 0) {
        uint32_t expect = 0;
        if (!hdr_key_[i].compare_exchange_strong(expect, key, std::memory_order_relaxed)) {
          cur = expect;  // lost the race; fall through and compare
        } else {
          hdr_count_[i].fetch_add(1, std::memory_order_relaxed);
          return;
        }
      }
      if (cur == key) {
        hdr_count_[i].fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    hdr_overflow_.fetch_add(1, std::memory_order_relaxed);
  }

  // ---- PM4 translation ----------------------------------------------------
  // What KernelDispatchAqlToPm4 actually emitted for this dispatch. Counting
  // the emission rather than reading the source is the point: it settles
  // whether a merged run elides cache maintenance (it does not).
  void Pm4Dispatch(bool has_signal, bool barrier, uint32_t acquires, uint32_t bytes) {
    pm4_dispatches_.fetch_add(1, std::memory_order_relaxed);
    if (has_signal) pm4_signaled_.fetch_add(1, std::memory_order_relaxed);
    if (barrier) pm4_barriers_.fetch_add(1, std::memory_order_relaxed);
    pm4_acquires_.fetch_add(acquires, std::memory_order_relaxed);
    pm4_ib_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    merge_cur_run_.fetch_add(1, std::memory_order_relaxed);
    NoteTid(xlate_tid_, xlate_tid_multi_);
  }

  // Which of the five SwitchAql2PM4 gate conditions ended a merge run, and how
  // long the run was. kReasonMax-1 is "ran on", i.e. the gate let it continue.
  enum MergeReason {
    kMergeSignal = 0,   // dispatch carried a completion signal
    kMergeLimit = 1,    // write_index hit the AqlMergeLimit boundary
    kMergeFirst = 2,    // sync_point == 0, first submission
    kMergeHwIdle = 3,   // HW queue already drained
    kMergeAqlIdle = 4,  // no further AQL packets published
    kMergeNonKernel = 5,  // barrier / vendor-specific packet terminates the run
    kReasonMax = 6
  };
  // Run length is taken from the internal per-dispatch counter rather than
  // passed in, so the caller does not have to mirror ComputeQueue state.
  void MergeBreak(int reason) {
    const uint64_t run_len = merge_cur_run_.exchange(0, std::memory_order_relaxed);
    if (reason >= 0 && reason < kReasonMax)
      merge_reason_[reason].fetch_add(1, std::memory_order_relaxed);
    merge_runs_.fetch_add(1, std::memory_order_relaxed);
    merge_packets_.fetch_add(run_len, std::memory_order_relaxed);
    Max(merge_run_max_, run_len);
    Bucket(merge_run_hist_, run_len);
  }

  // ---- D3DKMTSubmitCommandToHwQueue ---------------------------------------
  void Submit(uint64_t dur_ns, bool aql_path) {
    NoteTid(aql_path ? submit_aql_tid_ : submit_pm4_tid_,
            aql_path ? submit_aql_tid_multi_ : submit_pm4_tid_multi_);
    auto& calls = aql_path ? submit_aql_calls_ : submit_pm4_calls_;
    auto& total = aql_path ? submit_aql_ns_ : submit_pm4_ns_;
    auto& peak = aql_path ? submit_aql_ns_max_ : submit_pm4_ns_max_;
    calls.fetch_add(1, std::memory_order_relaxed);
    total.fetch_add(dur_ns, std::memory_order_relaxed);
    Max(peak, dur_ns);
  }

  ~SubmitProf() {
    if (Enabled()) Dump();
  }

  // Zero every counter. Lets one process measure several batch sizes in
  // sequence and attribute submits to each, instead of needing one process per
  // point -- process-to-process variance on this box is larger than the effect
  // being measured.
  void Reset() {
    aql_doorbells_ = 0;
    aql_doorbell_ns_ = 0;
    aql_packets_ = 0;
    outstanding_sum_ = 0;
    outstanding_max_ = 0;
    ring_was_drained_ = 0;
    ring_was_busy_ = 0;
    aql_elided_ = 0;
    submit_aql_calls_ = 0;
    submit_aql_ns_ = 0;
    submit_aql_ns_max_ = 0;
    submit_pm4_calls_ = 0;
    submit_pm4_ns_ = 0;
    submit_pm4_ns_max_ = 0;
    for (int i = 0; i < kBuckets; i++) {
      covered_hist_[i] = 0;
      outstanding_hist_[i] = 0;
      merge_run_hist_[i] = 0;
    }
    pm4_notify_calls_ = 0; pm4_notify_ns_ = 0;
    pm4_dispatches_ = 0; pm4_signaled_ = 0; pm4_barriers_ = 0;
    pm4_acquires_ = 0; pm4_ib_bytes_ = 0;
    merge_runs_ = 0; merge_packets_ = 0; merge_run_max_ = 0; merge_cur_run_ = 0;
    for (int i = 0; i < kReasonMax; i++) merge_reason_[i] = 0;
    for (int i = 0; i < kHdrSlots; i++) { hdr_key_[i] = 0; hdr_count_[i] = 0; }
    hdr_overflow_ = 0;
    // last_wptr_ is deliberately preserved: it is a running ring index, not a
    // count, and zeroing it would make the next doorbell's `covered` absurd.
  }

  void Dump() const {
    const uint64_t db = aql_doorbells_.load();
    const uint64_t pk = aql_packets_.load();
    const uint64_t sa = submit_aql_calls_.load();
    const uint64_t sp = submit_pm4_calls_.load();

    std::fprintf(stderr, "\n==== ROCR_SUBMIT_PROF ====\n");
    std::fprintf(stderr, "native-AQL doorbells      : %llu submitted, %llu elided\n",
                 (unsigned long long)db, (unsigned long long)aql_elided_.load());
    std::fprintf(stderr, "  AQL packets published   : %llu\n", (unsigned long long)pk);
    if (db) {
      std::fprintf(stderr, "  packets per doorbell    : %.2f\n", double(pk) / double(db));
      std::fprintf(stderr, "  time in RingDoorbell    : %.3f ms total, %.3f us avg\n",
                   double(aql_doorbell_ns_.load()) / 1e6,
                   double(aql_doorbell_ns_.load()) / double(db) / 1e3);
      std::fprintf(stderr, "  outstanding at doorbell : avg %.2f  max %llu\n",
                   double(outstanding_sum_.load()) / double(db),
                   (unsigned long long)outstanding_max_.load());
      std::fprintf(stderr, "    ring drained (==0)    : %llu  (%.1f%%)  kick required\n",
                   (unsigned long long)ring_was_drained_.load(),
                   100.0 * double(ring_was_drained_.load()) / double(db));
      std::fprintf(stderr, "    ring busy (>1)        : %llu  (%.1f%%)  <-- elision candidates\n",
                   (unsigned long long)ring_was_busy_.load(),
                   100.0 * double(ring_was_busy_.load()) / double(db));
      DumpHist("  packets/doorbell hist   ", covered_hist_);
      DumpHist("  outstanding hist        ", outstanding_hist_);
    }

    std::fprintf(stderr, "D3DKMTSubmitCommandToHwQueue:\n");
    if (sa)
      std::fprintf(stderr, "  AQL  calls %llu  total %.3f ms  avg %.3f us  max %.3f us\n",
                   (unsigned long long)sa, double(submit_aql_ns_.load()) / 1e6,
                   double(submit_aql_ns_.load()) / double(sa) / 1e3,
                   double(submit_aql_ns_max_.load()) / 1e3);
    if (sp)
      std::fprintf(stderr, "  PM4  calls %llu  total %.3f ms  avg %.3f us  max %.3f us\n",
                   (unsigned long long)sp, double(submit_pm4_ns_.load()) / 1e6,
                   double(submit_pm4_ns_.load()) / double(sp) / 1e3,
                   double(submit_pm4_ns_max_.load()) / 1e3);
    if (!sa && !sp) std::fprintf(stderr, "  (none)\n");
    if (sa) DumpTid("  AQL submit thread       ", submit_aql_tid_, submit_aql_tid_multi_);
    if (sp) DumpTid("  PM4 submit thread       ", submit_pm4_tid_, submit_pm4_tid_multi_);

    const uint64_t pn = pm4_notify_calls_.load();
    if (pn)
      std::fprintf(stderr,
                   "PM4 RingDoorbell (condvar notify, no syscall):\n"
                   "  calls %llu  total %.3f ms  avg %.3f us\n",
                   (unsigned long long)pn, double(pm4_notify_ns_.load()) / 1e6,
                   double(pm4_notify_ns_.load()) / double(pn) / 1e3);
    if (pn) DumpTid("  notify thread           ", notify_tid_, notify_tid_multi_);

    const uint64_t pd = pm4_dispatches_.load();
    if (pd) {
      std::fprintf(stderr, "PM4 translation (per dispatch emitted):\n");
      std::fprintf(stderr, "  dispatches translated   : %llu  (%llu with completion signal, %.2f%%)\n",
                   (unsigned long long)pd, (unsigned long long)pm4_signaled_.load(),
                   100.0 * double(pm4_signaled_.load()) / double(pd));
      std::fprintf(stderr, "  BuildBarrier emitted    : %llu  (%.3f per dispatch)\n",
                   (unsigned long long)pm4_barriers_.load(),
                   double(pm4_barriers_.load()) / double(pd));
      std::fprintf(stderr, "  BuildAcquireMem emitted : %llu  (%.3f per dispatch)\n",
                   (unsigned long long)pm4_acquires_.load(),
                   double(pm4_acquires_.load()) / double(pd));
      std::fprintf(stderr, "  BuildReleaseMem emitted : 0  (no such builder in libhsakmt)\n");
      std::fprintf(stderr, "  IB bytes per dispatch   : %.1f\n",
                   double(pm4_ib_bytes_.load()) / double(pd));
      DumpTid("  translation thread      ", xlate_tid_, xlate_tid_multi_);
    }

    const uint64_t mr = merge_runs_.load();
    if (mr) {
      static const char* rn[kReasonMax] = {"completion-signal", "merge-limit", "first-submit",
                                           "hw-queue-idle",     "aql-ring-idle", "non-kernel-pkt"};
      std::fprintf(stderr, "PM4 merge runs:\n");
      std::fprintf(stderr, "  runs %llu  packets %llu  avg %.2f  max %llu\n",
                   (unsigned long long)mr, (unsigned long long)merge_packets_.load(),
                   double(merge_packets_.load()) / double(mr),
                   (unsigned long long)merge_run_max_.load());
      std::fprintf(stderr, "  run terminated by       :");
      for (int i = 0; i < kReasonMax; i++) {
        const uint64_t v = merge_reason_[i].load();
        if (v)
          std::fprintf(stderr, "  %s=%llu(%.1f%%)", rn[i], (unsigned long long)v,
                       100.0 * double(v) / double(mr));
      }
      std::fprintf(stderr, "\n");
      DumpHist("  merge run length hist   ", merge_run_hist_);
    }

    bool any_hdr = false;
    for (int i = 0; i < kHdrSlots; i++)
      if (hdr_key_[i].load()) any_hdr = true;
    if (any_hdr) {
      std::fprintf(stderr, "AQL packet headers observed (bit15..0):\n");
      for (int i = 0; i < kHdrSlots; i++) {
        const uint32_t k = hdr_key_[i].load();
        if (!k) continue;
        const uint16_t h = uint16_t(k & 0xFFFF);
        // HSA_PACKET_HEADER: TYPE[7:0]=bits0-7, BARRIER=bit8,
        // SCACQUIRE_FENCE_SCOPE=bits9-10, SCRELEASE_FENCE_SCOPE=bits11-12.
        static const char* scope[4] = {"NONE", "AGENT", "SYSTEM", "?3"};
        std::fprintf(stderr,
                     "  0x%04x x%-10llu type=%u barrier=%u scacquire=%s screlease=%s\n", h,
                     (unsigned long long)hdr_count_[i].load(), unsigned(h & 0xFF),
                     unsigned((h >> 8) & 0x1), scope[(h >> 9) & 0x3], scope[(h >> 11) & 0x3]);
      }
      if (hdr_overflow_.load())
        std::fprintf(stderr, "  (+%llu in unrecorded distinct headers)\n",
                     (unsigned long long)hdr_overflow_.load());
    }
    std::fprintf(stderr, "==========================\n");
  }

 private:
  SubmitProf() = default;

  // 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, >64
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
  // Identity of the thread a probe fires on. The whole structural claim --
  // "AQL submits inline on the app thread, PM4 submits on a worker" -- rests on
  // this, so it is recorded rather than asserted.
  static void NoteTid(std::atomic<uint64_t>& slot, std::atomic<uint64_t>& multi) {
    const uint64_t me = uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    uint64_t cur = slot.load(std::memory_order_relaxed);
    if (cur == 0) {
      uint64_t expect = 0;
      if (slot.compare_exchange_strong(expect, me, std::memory_order_relaxed)) return;
      cur = expect;
    }
    if (cur != me) multi.fetch_add(1, std::memory_order_relaxed);
  }
  static void DumpTid(const char* label, const std::atomic<uint64_t>& slot,
                      const std::atomic<uint64_t>& multi) {
    std::fprintf(stderr, "%s: hash %016llx%s\n", label, (unsigned long long)slot.load(),
                 multi.load() ? "  (MORE THAN ONE THREAD)" : "  (single thread)");
  }

  static void DumpHist(const char* label, const std::atomic<uint64_t>* h) {
    static const char* names[kBuckets] = {"0", "1", "2", "3-4",
                                          "5-8", "9-16", "17-64", ">64"};
    std::fprintf(stderr, "%s:", label);
    for (int i = 0; i < kBuckets; i++) {
      const uint64_t v = h[i].load();
      if (v) std::fprintf(stderr, "  %s=%llu", names[i], (unsigned long long)v);
    }
    std::fprintf(stderr, "\n");
  }

  std::atomic<uint64_t> aql_doorbells_{0};
  std::atomic<uint64_t> aql_doorbell_ns_{0};
  std::atomic<uint64_t> aql_packets_{0};
  std::atomic<uint64_t> last_wptr_{0};
  std::atomic<uint64_t> outstanding_sum_{0};
  std::atomic<uint64_t> outstanding_max_{0};
  std::atomic<uint64_t> ring_was_drained_{0};
  std::atomic<uint64_t> ring_was_busy_{0};
  std::atomic<uint64_t> aql_elided_{0};
  std::atomic<uint64_t> covered_hist_[kBuckets]{};
  std::atomic<uint64_t> outstanding_hist_[kBuckets]{};

  std::atomic<uint64_t> submit_aql_calls_{0};
  std::atomic<uint64_t> submit_aql_ns_{0};
  std::atomic<uint64_t> submit_aql_ns_max_{0};
  std::atomic<uint64_t> submit_pm4_calls_{0};
  std::atomic<uint64_t> submit_pm4_ns_{0};
  std::atomic<uint64_t> submit_pm4_ns_max_{0};

  static constexpr int kHdrSlots = 8;
  std::atomic<uint32_t> hdr_key_[kHdrSlots]{};
  std::atomic<uint64_t> hdr_count_[kHdrSlots]{};
  std::atomic<uint64_t> hdr_overflow_{0};

  std::atomic<uint64_t> pm4_notify_calls_{0};
  std::atomic<uint64_t> pm4_notify_ns_{0};
  std::atomic<uint64_t> notify_tid_{0}, notify_tid_multi_{0};
  std::atomic<uint64_t> pm4_dispatches_{0};
  std::atomic<uint64_t> pm4_signaled_{0};
  std::atomic<uint64_t> pm4_barriers_{0};
  std::atomic<uint64_t> pm4_acquires_{0};
  std::atomic<uint64_t> pm4_ib_bytes_{0};

  std::atomic<uint64_t> merge_cur_run_{0};
  std::atomic<uint64_t> merge_runs_{0};
  std::atomic<uint64_t> merge_packets_{0};
  std::atomic<uint64_t> merge_run_max_{0};
  std::atomic<uint64_t> merge_reason_[kReasonMax]{};
  std::atomic<uint64_t> merge_run_hist_[kBuckets]{};

  std::atomic<uint64_t> xlate_tid_{0}, xlate_tid_multi_{0};
  std::atomic<uint64_t> submit_aql_tid_{0}, submit_aql_tid_multi_{0};
  std::atomic<uint64_t> submit_pm4_tid_{0}, submit_pm4_tid_multi_{0};
};

}  // namespace thunk
}  // namespace wsl

#endif  // HSAKMT_WDDM_SUBMIT_PROF_H
