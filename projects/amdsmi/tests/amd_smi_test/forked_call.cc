// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// TraceOpens(), declared in test_fixture_utils.h. How its forked children report back stays
// private to this file.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/limits.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <system_error>

#include "test_fixture_utils.h"

namespace fs = std::filesystem;

namespace amd::smi::testing {

namespace {

// ---- How a forked child reports back ----
//
// gtest state does not cross fork(), so a child can only report through stderr and what it sends
// over a pipe.

// The user the child drops to when it should not have root's file access.
constexpr uid_t kNobody = 65534;

struct ChildReport {
  int32_t status;  // What the call returned: always the call's own value.
  uint32_t
      gtest_failed;  // Nonzero if the call recorded a gtest failure, which the parent never sees.
};

// gid first: after setuid() the process can no longer change its gid.
bool DropToNobody(const char* caller) {
  if (setgid(kNobody) == 0 && setuid(kNobody) == 0) return true;
  std::cerr << caller << ": dropping to uid " << kNobody << " failed: " << strerror(errno)
            << std::endl;
  return false;
}

ChildReport RunInChild(const std::function<amdsmi_status_t()>& fn) {
  const amdsmi_status_t status = fn();
  return ChildReport{static_cast<int32_t>(status), ::testing::Test::HasFailure() ? 1u : 0u};
}

void SendChildReport(int fd, const ChildReport& report) {
  const ssize_t written = write(fd, &report, sizeof(report));
  static_cast<void>(written);
}

// Empty when no (or only part of a) report arrived, e.g. because the child crashed.
std::optional<ChildReport> ReceiveChildReport(int fd) {
  ChildReport report;
  if (read(fd, &report, sizeof(report)) != static_cast<ssize_t>(sizeof(report))) {
    return std::nullopt;
  }
  return report;
}

// The call's status from a child's report, in the parent. A child that sent no report, or that
// recorded a gtest failure, is recorded here as a failure of the calling test, so a call's own
// status is never replaced by a made-up one. Empty if there was no report.
std::optional<amdsmi_status_t> StatusFromReport(const char* caller,
                                                const std::optional<ChildReport>& report) {
  if (!report) {
    ADD_FAILURE() << caller << ": the child did not report a status";
    return std::nullopt;
  }
  if (report->gtest_failed != 0) {
    ADD_FAILURE() << caller << ": a gtest failure was recorded in the child (see its output above)";
  }
  return static_cast<amdsmi_status_t>(report->status);
}

}  // namespace

// ---- TraceOpens() ----
//
// Three processes take part:
//
//   test process --fork--> tracer --fork--> tracee
//   (gtest)                (counts)         (runs the call under test)
//
// The tracee traces itself and asks the kernel, through seccomp, to stop it at the open syscalls
// only, so the rest of the call runs at full speed. The tracer counts the stops that name the file
// of interest and whether each open worked. It is a process of its own because waitpid(-1), which
// it needs to see every thread of the tracee, would otherwise also reap a child some other test
// left behind. It reports to the test process over a pipe, which is also where the test process
// enforces a deadline.
//
// Everything below depends on the x86_64 register layout and syscall numbers, so it is compiled for
// that architecture only; elsewhere TraceOpens() reports "unavailable" and tests skip.

#if defined(__x86_64__)

namespace {

// How long TraceOpens() waits for tracing to start, and then again for the call to finish, before
// it gives up and kills the traced process. It only guards against something hanging: the calls
// traced here take a few milliseconds, and the slowest seen on a machine running four times as
// many busy loops as cores was about a tenth of a second.
constexpr std::chrono::seconds kDeadline{2};

// The tracee's exit code for "ptrace or seccomp refused", as opposed to a crash.
constexpr int kTracingRefusedExit = 111;

// With PTRACE_O_TRACESYSGOOD, ptrace marks a stop at a syscall's return by adding 0x80 to SIGTRAP.
constexpr int kSyscallReturnStop = SIGTRAP | 0x80;

// What the tracer process sends the test process; plain data so it can cross a pipe as bytes.
struct TracerReport {
  uint32_t available;  // 0 unless the call ran under the tracer
  uint32_t attempted;
  uint32_t succeeded;
  uint32_t has_child_report;  // 0 if the traced call never reported, e.g. it crashed
  ChildReport child;
};

void SendReport(int fd, const TracerReport& report) {
  const ssize_t written = write(fd, &report, sizeof(report));
  static_cast<void>(written);
}

int PtraceEvent(int wait_status) { return wait_status >> 16; }

// ---- What an open call asked for ----

// A C string from the tracee's memory, read one aligned word at a time. (process_vm_readv() is
// refused for a process that dropped privileges unless it is dumpable, so PEEKDATA is used.)
//
// Aligned words matter: a word read that starts inside the string and runs past its NUL would fail
// if the string ends at the end of a mapped page, and the open would be missed. An aligned word
// never crosses into a page that the string does not touch.
std::string ReadTraceeString(pid_t tid, unsigned long addr) {
  constexpr unsigned long kWord = sizeof(long);
  std::string text;
  for (unsigned long word_addr = addr & ~(kWord - 1); text.size() < PATH_MAX; word_addr += kWord) {
    errno = 0;
    const long word = ptrace(PTRACE_PEEKDATA, tid, word_addr, nullptr);
    if (errno != 0) return {};
    char bytes[kWord];
    std::memcpy(bytes, &word, kWord);
    // Only the first word starts before `addr`; skip the bytes in front of the string there.
    for (unsigned long i = std::max(addr, word_addr) - word_addr; i < kWord; ++i) {
      if (bytes[i] == '\0') return text;
      text += bytes[i];
    }
  }
  return {};
}

// The path the open that `tid` is stopped at asks for, made absolute against the tracee's cwd or
// directory fd. Empty if it can't be worked out.
fs::path OpenedPath(pid_t tid, const user_regs_struct& regs) {
  const bool has_dirfd = regs.orig_rax == SYS_openat;
  const fs::path name = ReadTraceeString(tid, has_dirfd ? regs.rsi : regs.rdi);
  if (name.empty() || name.is_absolute()) return name;

  const int dirfd = has_dirfd ? static_cast<int>(regs.rdi) : AT_FDCWD;
  const fs::path proc = fs::path("/proc") / std::to_string(tid);
  std::error_code ec;
  const fs::path base =
      fs::read_symlink(dirfd == AT_FDCWD ? proc / "cwd" : proc / "fd" / std::to_string(dirfd), ec);
  return ec ? fs::path() : base / name;
}

// ---- The tracee: runs the call under test ----

// Makes the kernel stop this process at every open syscall, and only those. It has to be called
// after the tracer is attached: a trap with no tracer fails the syscall with ENOSYS.
bool TrapOpenSyscalls() {
  // Each jump skips the given number of following instructions when true (first) or false (second).
  struct sock_filter filter[] = {
      // A syscall from another ABI (32-bit compat) numbers things differently: let it through.
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 0, 4),  // not x86_64 -> allow
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_open, 3, 0),    // -> trace
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_openat, 2, 0),  // -> trace
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_creat, 1, 0),   // -> trace
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRACE),
  };
  struct sock_fprog program = {static_cast<unsigned short>(sizeof(filter) / sizeof(filter[0])),
                               filter};
  return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
         prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) == 0;
}

// Runs `fn` as the process being traced and reports its status on `status_fd`. Once it is running
// under the filter, and before it runs `fn`, it sends a byte on `ready_fd` so the test process can
// tell a tracing setup that is stuck from a call that is. Never returns.
[[noreturn]] void RunTracee(const std::function<amdsmi_status_t()>& fn, bool as_unprivileged,
                            int status_fd, int ready_fd) {
  if (ptrace(PTRACE_TRACEME, 0, nullptr, nullptr) != 0) _exit(kTracingRefusedExit);
  raise(SIGSTOP);  // The tracer sets its options while we are stopped here.

  const bool dropped = !as_unprivileged || geteuid() != 0 || DropToNobody("TraceOpens");
  // Dropping privileges makes the process non-dumpable, which hides its memory from the tracer.
  prctl(PR_SET_DUMPABLE, 1, 0, 0, 0);
  if (!TrapOpenSyscalls()) _exit(kTracingRefusedExit);

  const ssize_t written = write(ready_fd, "r", 1);
  static_cast<void>(written);
  if (dropped) SendChildReport(status_fd, RunInChild(fn));
  _exit(0);
}

// ---- The tracer: counts the tracee's opens of one file ----

// Follows the tracee and every thread and child it starts.
class OpenFollower {
 public:
  OpenFollower(const fs::path& target, pid_t tracee) : target_(target), tracee_(tracee) {}

  // Waits for the tracee's first stop and sets the tracing options. False if it never got there,
  // e.g. because the tracee could not trace itself.
  bool Attach() {
    int status = 0;
    if (waitpid(tracee_, &status, __WALL) != tracee_ || !WIFSTOPPED(status)) return false;
    // PTRACE_O_EXITKILL makes the tracee die with this process, however this one ends.
    const long options = PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACESECCOMP | PTRACE_O_TRACECLONE |
                         PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK | PTRACE_O_EXITKILL;
    if (ptrace(PTRACE_SETOPTIONS, tracee_, nullptr, options) != 0) {
      kill(tracee_, SIGKILL);
      return false;
    }
    ptrace(PTRACE_CONT, tracee_, nullptr, nullptr);  // Past the SIGSTOP, which is not the test's.
    return true;
  }

  // Counts until the tracee exits and returns its wait status, or nothing if it was lost.
  std::optional<int> FollowUntilExit() {
    for (;;) {
      int status = 0;
      const pid_t tid = waitpid(-1, &status, __WALL);
      if (tid < 0) {
        if (errno == EINTR) continue;
        return std::nullopt;
      }
      if (WIFEXITED(status) || WIFSIGNALED(status)) {
        awaiting_return_.erase(tid);
        if (tid == tracee_) return status;
      } else if (WIFSTOPPED(status)) {
        const Resume next = OnStop(tid, status);
        ptrace(next.request, tid, nullptr, next.signal);
      }
    }
  }

  uint32_t attempted() const { return attempted_; }
  uint32_t succeeded() const { return succeeded_; }

 private:
  struct Resume {
    __ptrace_request request = PTRACE_CONT;
    int signal = 0;
  };

  Resume OnStop(pid_t tid, int status) {
    const int sig = WSTOPSIG(status);
    const int event = PtraceEvent(status);
    if (event == PTRACE_EVENT_SECCOMP) return OnOpenAttempt(tid);
    if (sig == kSyscallReturnStop) {
      OnOpenReturn(tid);
      return {};
    }
    // Pass a real signal on to the tracee, but not a stop that tracing itself causes, such as the
    // first stop of a new thread.
    const bool caused_by_tracing = event != 0 || sig == SIGSTOP || sig == SIGTRAP;
    return {PTRACE_CONT, caused_by_tracing ? 0 : sig};
  }

  // The tracee is stopped at an open syscall, before it runs.
  Resume OnOpenAttempt(pid_t tid) {
    user_regs_struct regs;
    if (ptrace(PTRACE_GETREGS, tid, nullptr, &regs) != 0) return {};
    const fs::path opened = OpenedPath(tid, regs);
    if (opened.empty() || opened.lexically_normal() != target_) return {};

    ++attempted_;
    awaiting_return_.insert(tid);
    return {PTRACE_SYSCALL, 0};  // Stop again when it returns, to see whether it worked.
  }

  // A thread we stopped at a matching open has now returned from it.
  void OnOpenReturn(pid_t tid) {
    user_regs_struct regs;
    if (awaiting_return_.erase(tid) == 0 || ptrace(PTRACE_GETREGS, tid, nullptr, &regs) != 0)
      return;
    if (static_cast<long>(regs.rax) >= 0) ++succeeded_;  // A file descriptor, not -errno.
  }

  fs::path target_;  // Lexically normal.
  pid_t tracee_;
  std::set<pid_t> awaiting_return_;  // Threads stopped at a matching open, until it returns.
  uint32_t attempted_ = 0;
  uint32_t succeeded_ = 0;
};

// The tracer process's whole job: start the tracee, follow it, and report what it found.
TracerReport RunTracer(const fs::path& target, const std::function<amdsmi_status_t()>& fn,
                       bool as_unprivileged, int ready_fd) {
  TracerReport report = {};

  // Run as the same user as the tracee: reading /proc/<tid>/cwd or fd/ of a process owned by
  // another user needs CAP_SYS_PTRACE, which root in a default container does not have. If this
  // fails, the tracee's own drop below fails the same way, and that is what gets reported.
  if (as_unprivileged && geteuid() == 0) DropToNobody("TraceOpens");

  int status_pipe[2];
  if (pipe2(status_pipe, O_CLOEXEC | O_NONBLOCK) != 0) return report;
  const pid_t tracee = fork();
  if (tracee < 0) return report;
  if (tracee == 0) RunTracee(fn, as_unprivileged, status_pipe[1], ready_fd);
  close(status_pipe[1]);
  close(ready_fd);  // Only the tracee signals readiness.

  OpenFollower follower(target, tracee);
  if (!follower.Attach()) return report;
  const std::optional<int> exit_status = follower.FollowUntilExit();

  const bool refused =
      exit_status && WIFEXITED(*exit_status) && WEXITSTATUS(*exit_status) == kTracingRefusedExit;
  report.available = refused ? 0 : 1;
  report.attempted = follower.attempted();
  report.succeeded = follower.succeeded();
  const std::optional<ChildReport> child = ReceiveChildReport(status_pipe[0]);
  report.has_child_report = child ? 1 : 0;
  if (child) report.child = *child;
  return report;
}

// ---- The test process side ----

struct Tracer {
  pid_t pid;
  int report_fd;  // Where the report arrives.
  int ready_fd;   // Where the traced process says it is running under the filter.
};

std::optional<Tracer> StartTracer(const fs::path& target,
                                  const std::function<amdsmi_status_t()>& fn,
                                  bool as_unprivileged) {
  int report[2];
  int ready[2];
  if (pipe2(report, O_CLOEXEC) != 0 || pipe2(ready, O_CLOEXEC) != 0) {
    ADD_FAILURE() << "TraceOpens: pipe() failed: " << strerror(errno);
    return std::nullopt;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    ADD_FAILURE() << "TraceOpens: fork() failed: " << strerror(errno);
    for (int fd : {report[0], report[1], ready[0], ready[1]}) close(fd);
    return std::nullopt;
  }
  if (pid == 0) {
    close(report[0]);
    close(ready[0]);
    SendReport(report[1], RunTracer(target, fn, as_unprivileged, ready[1]));
    _exit(0);
  }
  close(report[1]);
  close(ready[1]);
  return Tracer{pid, report[0], ready[0]};
}

// poll() until `deadline`, resuming with the time left after an interruption. Like poll(), it
// returns 0 if the deadline passed.
int PollUntil(pollfd* fds, nfds_t count, std::chrono::steady_clock::time_point deadline) {
  int ready;
  do {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
    ready = poll(fds, count, static_cast<int>(std::max<int64_t>(left.count(), 0)));
  } while (ready < 0 && errno == EINTR);
  return ready;
}

enum class Outcome {
  kReported,        // The tracer finished and reported (or died without a report).
  kTracingStalled,  // Tracing did not start in time.
  kCallStalled,     // Tracing started but the call did not finish in time.
};

struct Awaited {
  Outcome outcome = Outcome::kReported;
  std::optional<TracerReport> report;  // Set only for kReported, and only if it arrived intact.
};

// Waits for the tracer in two steps, each limited by kDeadline: for tracing to start, then for the
// call to finish and be reported. Telling them apart is what lets a tracing setup that is stuck
// disable tracing, while a call that is stuck only fails its own test. Always reaps the tracer.
Awaited AwaitReport(const Tracer& tracer) {
  Awaited awaited;
  pollfd starting[] = {{tracer.ready_fd, POLLIN, 0}, {tracer.report_fd, POLLIN, 0}};
  if (PollUntil(starting, 2, std::chrono::steady_clock::now() + kDeadline) == 0) {
    awaited.outcome = Outcome::kTracingStalled;
  } else if (starting[1].revents == 0) {  // Started; the call has not finished yet.
    pollfd finishing = {tracer.report_fd, POLLIN, 0};
    if (PollUntil(&finishing, 1, std::chrono::steady_clock::now() + kDeadline) == 0) {
      awaited.outcome = Outcome::kCallStalled;
    }
  }

  if (awaited.outcome == Outcome::kReported) {
    TracerReport report = {};
    if (read(tracer.report_fd, &report, sizeof(report)) == static_cast<ssize_t>(sizeof(report))) {
      awaited.report = report;
    }
  } else {
    // Killing the tracer kills the tracee with it (PTRACE_O_EXITKILL).
    kill(tracer.pid, SIGKILL);
  }
  close(tracer.report_fd);
  close(tracer.ready_fd);
  waitpid(tracer.pid, nullptr, 0);
  return awaited;
}

// Set once tracing is known not to work in this process, so later calls skip it at once instead of
// forking and waiting again. It is set when tracing is refused or does not start, never when only
// one call hangs: that is the call's problem, not the environment's.
bool g_tracing_unavailable = false;

}  // namespace

OpenTraceResult TraceOpens(const std::string& path, const std::function<amdsmi_status_t()>& fn,
                           bool as_unprivileged) {
  OpenTraceResult result;
  if (g_tracing_unavailable) return result;
  // Absolute, like the paths the tracee's opens are made into, or nothing would ever match.
  const auto tracer = StartTracer(fs::absolute(path).lexically_normal(), fn, as_unprivileged);
  if (!tracer) return result;

  const Awaited awaited = AwaitReport(*tracer);
  if (awaited.outcome == Outcome::kTracingStalled) {
    g_tracing_unavailable = true;
    std::cerr << "TraceOpens: tracing did not start within " << kDeadline.count()
              << " s; treating it as unavailable for the rest of this run" << std::endl;
    return result;
  }
  if (awaited.outcome == Outcome::kCallStalled) {
    ADD_FAILURE() << "TraceOpens: the traced call did not finish in " << kDeadline.count() << " s";
    result.available = true;  // Tracing worked; the call never returned a status.
    return result;
  }
  if (!awaited.report || awaited.report->available == 0) {
    g_tracing_unavailable = true;
    return result;
  }

  result.available = true;
  result.attempted = awaited.report->attempted;
  result.succeeded = awaited.report->succeeded;
  result.status =
      StatusFromReport("TraceOpens", awaited.report->has_child_report != 0
                                         ? std::optional<ChildReport>(awaited.report->child)
                                         : std::nullopt);
  return result;
}

#else  // !__x86_64__

OpenTraceResult TraceOpens(const std::string&, const std::function<amdsmi_status_t()>&, bool) {
  return OpenTraceResult{};  // Unavailable: the tests that use it skip.
}

#endif  // __x86_64__

}  // namespace amd::smi::testing
