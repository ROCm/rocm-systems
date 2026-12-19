////////////////////////////////////////////////////////////////////////////////
//
// AILIROCR-620 HANG PROBE - DO NOT MERGE.
//
// Temporary stall detector for the intermittent gfx94X PC sampling CI hang. It is SILENT in
// the normal case: nothing is printed unless one of the instrumented waits has made no
// progress for longer than the stall threshold (default 30 s, override with the environment
// variable AILIROCR620_STALL_SEC). On the first stall in a process it prints the wait site,
// the live state of that wait (signal value, queue read/write indices, PC sampling session
// state), and then one process-wide dump: the stuck thread's own backtrace, an all-thread gdb
// backtrace if gdb is available, per-thread /proc state, and KFD state.
//
// Two mechanisms:
//  - StallWatch: for waits that poll in the calling thread. The unbounded wait is cut into
//    bounded slices and the calling thread itself reports, so the report carries live
//    values. The wait still never gives up, so semantics are unchanged.
//  - ArmedDeadline: for waits that block in the kernel or on a lock (thread joins, queue
//    teardown, KFD ioctls). The site is recorded in a lock-free slot table that a detached
//    watchdog thread scans once a second. The thread is only started the first time such a
//    site is armed, which only happens on the PC sampling path.
//
// Every report line starts with [AILIROCR620-STALL] so it can be grepped out of a CI log.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTIME_CORE_INC_AILIROCR620_STALL_PROBE_H_
#define HSA_RUNTIME_CORE_INC_AILIROCR620_STALL_PROBE_H_

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(__linux__)
#include <execinfo.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "core/inc/hsa_internal.h"
#include "core/util/os.h"

namespace rocr {
namespace ailirocr620 {

inline uint64_t StallThresholdNs() {
  static const uint64_t threshold_ns = []() {
    uint64_t seconds = 30;
    const char* env = getenv("AILIROCR620_STALL_SEC");
    if (env != nullptr && *env != '\0') {
      char* end = nullptr;
      unsigned long long v = strtoull(env, &end, 10);
      if (end != env && v > 0) seconds = v;
    }
    return seconds * 1000000000ull;
  }();
  return threshold_ns;
}

// One second in HSA timestamp ticks, the unit of a signal wait timeout. The HSA timestamp is
// the system clock (os::ReadSystemClock), so read its frequency directly instead of through
// hsa_system_get_info, which fails (and would be cached) if first called while the runtime is
// not open. A zero frequency degrades the slice to the original unbounded wait.
inline uint64_t WaitSliceTicks() {
  static const uint64_t ticks = []() {
    const uint64_t freq = os::SystemClockFrequency();
    return freq == 0 ? UINT64_MAX : freq;
  }();
  return ticks;
}

inline long ThreadId() {
#if defined(__linux__)
  return static_cast<long>(syscall(SYS_gettid));
#else
  return 0;
#endif
}

inline long ProcessId() {
#if defined(__linux__)
  return static_cast<long>(getpid());
#else
  return 0;
#endif
}

// Free-form tag naming the caller of a generic wait (ExecutePM4, blit copy/fill), so a stall
// in shared code still says which PC sampling step it was serving.
inline const char*& ContextTag() {
  thread_local const char* tag = nullptr;
  return tag;
}

class ScopedContext {
 public:
  explicit ScopedContext(const char* tag) : prev_(ContextTag()) { ContextTag() = tag; }
  ~ScopedContext() { ContextTag() = prev_; }
  ScopedContext(const ScopedContext&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;

 private:
  const char* prev_;
};

#if defined(__GNUC__)
inline void Report(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void Report(const char* fmt, ...) {
  char body[768];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(body, sizeof(body), fmt, ap);
  va_end(ap);
  fprintf(stderr, "[AILIROCR620-STALL] pid=%ld tid=%ld t=%lluus %s\n", ProcessId(), ThreadId(),
          static_cast<unsigned long long>(os::TimeNanos() / 1000ull), body);
  fflush(stderr);
}

// Process-wide dump, at most once per process.
inline void DumpProcessOnce(const char* reason) {
  static std::atomic<bool> dumped{false};
  if (dumped.exchange(true, std::memory_order_acq_rel)) {
    Report("process dump already taken earlier; skipping (%s)", reason);
    return;
  }
  Report("BEGIN process dump (%s)", reason);
#if defined(__linux__)
  // The reporting thread's own stack, always available.
  void* frames[64];
  int n = backtrace(frames, 64);
  fprintf(stderr, "[AILIROCR620-STALL] reporting thread backtrace (%d frames):\n", n);
  fflush(stderr);
  backtrace_symbols_fd(frames, n, 2);

  // Let a gdb child attach to this process even under Yama ptrace_scope=1.
  prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);

  const long pid = ProcessId();
  char cmd[1024];
  snprintf(cmd, sizeof(cmd),
           "echo '[AILIROCR620-STALL] gdb all-thread backtrace:' >&2; "
           "timeout 180 gdb -p %ld -batch -ex 'set pagination off' "
           "-ex 'thread apply all bt' -ex detach -ex quit >&2 2>&1 "
           "|| echo '[AILIROCR620-STALL] gdb unavailable or failed' >&2",
           pid);
  if (system(cmd) == -1) Report("system() failed for gdb dump");

  snprintf(cmd, sizeof(cmd),
           "echo '[AILIROCR620-STALL] per-thread /proc state:' >&2; "
           "for t in /proc/%ld/task/*; do "
           "echo \"---tid $(basename $t) comm=$(cat $t/comm 2>/dev/null)---\"; "
           "grep -E '^(State|voluntary_ctxt_switches|nonvoluntary_ctxt_switches)' $t/status "
           "2>/dev/null; "
           "echo \"wchan: $(cat $t/wchan 2>/dev/null)\"; "
           "echo \"syscall: $(cat $t/syscall 2>/dev/null)\"; "
           "cat $t/stack 2>/dev/null; "
           "done >&2",
           pid);
  if (system(cmd) == -1) Report("system() failed for /proc dump");

  if (system("echo '[AILIROCR620-STALL] /sys/class/kfd/kfd/proc:' >&2; "
             "ls -la /sys/class/kfd/kfd/proc/ >&2 2>&1; "
             "echo '[AILIROCR620-STALL] KFD debugfs hqds/mqds/rls (root + debugfs only):' >&2; "
             "for f in hqds mqds rls; do echo \"--- $f ---\"; "
             "head -n 400 /sys/kernel/debug/kfd/$f 2>&1; done >&2; "
             "echo '[AILIROCR620-STALL] dmesg tail (may fail without root):' >&2; "
             "dmesg 2>&1 | tail -n 150 >&2") == -1)
    Report("system() failed for KFD dump");
#endif
  Report("END process dump (%s)", reason);
}

// In-thread detector for polled waits. Expired() is true exactly once, the first time the
// wait has been running for longer than the threshold. If the wait later completes after
// having been reported, the destructor says so, which separates a slow wait from a hang.
class StallWatch {
 public:
  explicit StallWatch(const char* site) : site_(site), start_ns_(os::TimeNanos()) {}
  ~StallWatch() {
    if (reported_)
      Report("RECOVERED site=\"%s\" ctx=\"%s\" after %llu ms", site_,
             ctx_ ? ctx_ : "-", static_cast<unsigned long long>(ElapsedMs()));
  }
  StallWatch(const StallWatch&) = delete;
  StallWatch& operator=(const StallWatch&) = delete;

  bool Expired() {
    if (reported_) return false;
    if (os::TimeNanos() - start_ns_ < StallThresholdNs()) return false;
    reported_ = true;
    ctx_ = ContextTag();
    return true;
  }
  uint64_t ElapsedMs() const { return (os::TimeNanos() - start_ns_) / 1000000ull; }
  const char* site() const { return site_; }
  const char* ctx() const { return ctx_ ? ctx_ : "-"; }

 private:
  const char* site_;
  const char* ctx_ = nullptr;
  uint64_t start_ns_;
  bool reported_ = false;
};

// Watchdog-served detector for blocking waits. Slots are lock-free so a fork() in another
// thread can never leave a lock held in the child.
class ArmedDeadline {
 public:
  ArmedDeadline(const char* site, const char* label_a, uint64_t a, const char* label_b,
                uint64_t b) {
    StartWatchdogOnce();
    for (uint32_t i = 0; i < kSlots; i++) {
      uint32_t expected = kFree;
      if (Slots()[i].state.compare_exchange_strong(expected, kClaiming,
                                                    std::memory_order_acq_rel)) {
        Slot& s = Slots()[i];
        s.site.store(site, std::memory_order_relaxed);
        s.label_a.store(label_a, std::memory_order_relaxed);
        s.label_b.store(label_b, std::memory_order_relaxed);
        s.a.store(a, std::memory_order_relaxed);
        s.b.store(b, std::memory_order_relaxed);
        s.tid.store(ThreadId(), std::memory_order_relaxed);
        s.start_ns.store(os::TimeNanos(), std::memory_order_relaxed);
        s.reported.store(false, std::memory_order_relaxed);
        s.state.store(kArmed, std::memory_order_release);
        slot_ = &s;
        return;
      }
    }
    // Table full: this site goes unwatched; the CI-side watchdog still covers it.
  }
  ~ArmedDeadline() {
    if (slot_ == nullptr) return;
    if (slot_->reported.load(std::memory_order_acquire))
      Report("RECOVERED site=\"%s\" after %llu ms", slot_->site.load(std::memory_order_relaxed),
             static_cast<unsigned long long>(
                 (os::TimeNanos() - slot_->start_ns.load(std::memory_order_relaxed)) /
                 1000000ull));
    slot_->state.store(kFree, std::memory_order_release);
  }
  ArmedDeadline(const ArmedDeadline&) = delete;
  ArmedDeadline& operator=(const ArmedDeadline&) = delete;

 private:
  static constexpr uint32_t kSlots = 32;
  static constexpr uint32_t kFree = 0;
  static constexpr uint32_t kClaiming = 1;
  static constexpr uint32_t kArmed = 2;

  struct Slot {
    std::atomic<uint32_t> state{kFree};
    std::atomic<const char*> site{nullptr};
    std::atomic<const char*> label_a{nullptr};
    std::atomic<const char*> label_b{nullptr};
    std::atomic<uint64_t> a{0};
    std::atomic<uint64_t> b{0};
    std::atomic<long> tid{0};
    std::atomic<uint64_t> start_ns{0};
    std::atomic<bool> reported{false};
  };

  static Slot* Slots() {
    static Slot slots[kSlots];
    return slots;
  }

  static void Scan() {
    const uint64_t now = os::TimeNanos();
    for (uint32_t i = 0; i < kSlots; i++) {
      Slot& s = Slots()[i];
      if (s.state.load(std::memory_order_acquire) != kArmed) continue;
      const uint64_t start = s.start_ns.load(std::memory_order_relaxed);
      if (now - start < StallThresholdNs()) continue;
      if (s.reported.exchange(true, std::memory_order_acq_rel)) continue;
      // The slot may have been released and re-claimed between the checks above and the
      // exchange. Re-check; if it changed, undo the mark so the new owner is not mis-reported.
      if (s.state.load(std::memory_order_acquire) != kArmed ||
          s.start_ns.load(std::memory_order_relaxed) != start) {
        s.reported.store(false, std::memory_order_release);
        continue;
      }
      const char* la = s.label_a.load(std::memory_order_relaxed);
      const char* lb = s.label_b.load(std::memory_order_relaxed);
      Report("STALL site=\"%s\" blocked_tid=%ld elapsed=%llu ms %s=0x%llx %s=0x%llx",
             s.site.load(std::memory_order_relaxed), s.tid.load(std::memory_order_relaxed),
             static_cast<unsigned long long>((now - start) / 1000000ull), la ? la : "a",
             static_cast<unsigned long long>(s.a.load(std::memory_order_relaxed)),
             lb ? lb : "b", static_cast<unsigned long long>(s.b.load(std::memory_order_relaxed)));
      DumpProcessOnce("blocking wait stalled, reported by watchdog thread");
    }
  }

  static void StartWatchdogOnce() {
    static std::atomic<bool> started{false};
    if (started.load(std::memory_order_acquire)) return;
    if (started.exchange(true, std::memory_order_acq_rel)) return;
    try {
      std::thread([]() {
        for (;;) {
          std::this_thread::sleep_for(std::chrono::seconds(1));
          Scan();
        }
      }).detach();
    } catch (...) {
      // No watchdog thread: blocking sites go unwatched, the CI-side watchdog still runs.
    }
  }

  Slot* slot_ = nullptr;
};

}  // namespace ailirocr620
}  // namespace rocr

#endif  // HSA_RUNTIME_CORE_INC_AILIROCR620_STALL_PROBE_H_
