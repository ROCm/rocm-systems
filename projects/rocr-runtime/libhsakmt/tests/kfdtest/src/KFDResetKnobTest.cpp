/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 *
 */

#include "KFDResetTest.hpp"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "PM4Packet.hpp"
#include "PM4Queue.hpp"

/*
 * Reset knobs (reset lane, see KFDResetTest.hpp and README.txt).
 *
 * amdgpu has module parameters that select what happens when a queue hangs:
 * gpu_recovery (whether and how the GPU is recovered), halt_if_hws_hang (stop
 * for debugging instead of recovering) and debug_mask (bit 0x40 disables queue
 * reset). Each test reads the parameters it depends on and FAILS with "reset
 * lane misconfigured: requires amdgpu.<param>==<value> (currently <value>)"
 * if the box is not in that configuration, before touching the device. All
 * parameters are logged at the start of every test. Tests:
 *   KnobRecoveryDefault   gpu_recovery=-1 (default): a hung queue is reset
 *                         alone; its process gets one event, a bystander
 *                         process gets none and keeps completing work, and
 *                         the GPU is not reset
 *   KnobHaltOnQueueReset_HwsOnly
 *                         halt_if_hws_hang=0x4, set by the test: the driver
 *                         halts before resetting a hung queue; once the test
 *                         sets it back to 0 the queue is reset alone (see
 *                         HaltGuard for how 0 is restored on every exit path)
 *   KnobRecoveryOff_HwsOnly_Reload
 *                         gpu_recovery=0: nothing is reset when a queue hangs;
 *                         record-only apart from that and the crash markers
 *                         (its expected behaviour is to be confirmed by
 *                         reviewers)
 *   KnobRecoveryMode2FullReset_Reload
 *                         gpu_recovery=4, reset_method=-1: a full reset uses
 *                         MODE2 on parts that support it, not MODE1
 *   KnobRingResetOffFullReset_HwsOnly_Reload
 *                         debug_mask bit 0x40: queue reset is disabled, so a
 *                         hung queue makes the driver reset the whole GPU
 * Tests whose name ends in _Reload need amdgpu loaded with non-default
 * read-only parameters; they are not in any profile (README.txt,
 * "Module-parameter tests").
 *
 * The parent drives each child over its ResetPeer with one-byte commands:
 *   parent -> child  'h'  hang a queue of your own
 *                    'c'  end the current progress window and report it
 *                    'd'  clean up and exit
 *   child -> parent  'r'  ready; 'k' command handled and checks passed;
 *                    'f' command handled but a check failed (see the child's log);
 *                    'x' about to destroy the hung queue; 'D' the destroy returned
 * Children report pass/fail through their exit status; 'k'/'f' only make the
 * log readable. A child that times out waiting for a command, or gets one it did
 * not expect, fails and exits. ResetPeer::Recv() cannot tell EOF from "no data
 * yet", so a child parked in ProgressPump::PumpUntilCommand() does not notice a
 * parent that failed: the parent sends 'd' on an early exit (DoneOnExit) and the
 * command deadline is the backstop.
 */

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

#define AMDGPU_PARAMS "/sys/module/amdgpu/parameters/"
#define KFD_DEBUGFS "/sys/kernel/debug/kfd/"
#define HALT_IF_HWS_HANG_PATH AMDGPU_PARAMS "halt_if_hws_hang"

namespace {

// Commands, parent -> child.
const char CMD_HANG = 'h';
const char CMD_CHECK = 'c';
const char CMD_DONE = 'd';
// Replies, child -> parent.
const char MSG_READY = 'r';
const char MSG_OK = 'k';
const char MSG_FAILED = 'f';
const char MSG_DESTROYING = 'x';
const char MSG_DESTROYED = 'D';

// Quiet time after a reset event before "exactly one event" is accepted.
const unsigned int kQuietMs = 2000;
// Poll time of an event check; HW exception events latch, so this only needs to look.
const unsigned int kCheckQuietMs = 100;
// Bystander stall limit on a non-HWS scheduler (MES).
const unsigned int kSpecStallMs = 2000;
// Margin added to the preemption timeout for the bystander stall limit on HWS.
const unsigned int kHwsMarginMs = 2000;
// amdgpu.queue_preemption_timeout_ms default, used if the parameter is unreadable.
const unsigned int kDefaultPreemptionMs = 9000;
// A full GPU reset (as opposed to a per-queue one).
const char *const kFullResetRe = "GPU reset\\(\\d+\\)|GPU reset begin";
// amdgpu.debug_mask bit that disables ring/queue reset (AMDGPU_DEBUG_DISABLE_GPU_RING_RESET).
const long long kDebugMaskDisableRingReset = 0x40;
// halt_if_hws_hang bit that halts before a queue reset (reset_queues_on_hws_hang()).
const long long kHaltBeforeQueueReset = 0x4;
// How long a halt must hold (no reset, destroy still blocked) to count as one.
const unsigned int kHaltConfirmMs = 2000;
// Upper bound for the destroy to return and the queue reset to be logged once the
// halt is released.
const unsigned int kReleaseToResetMs = 30000;
// Longest time halt_if_hws_hang stays set (HaltGuard watchdog).
const unsigned int kHaltWatchdogMaxMs = 60000;

// Messages of a queue or GPU reset (see KFDResetTest::ExpectReset()).
const char *const kResetLinesRe =
    "Queues reset on process|queue id 0x[0-9a-f]+ at pasid \\d+ is reset|GPU reset";
// Where the test expects to see the hang: the failed preemption that leads to
// reset_queues_on_hws_hang() (kfd_check_hiq_mqd_doorbell_id()), where the halt
// under test happens; or the HIQ unmap's fence timeout (amdkfd_fence_wait_timeout()),
// which means that halt point was never reached (any halt_if_hws_hang semantics).
const char *const kHaltPointRe =
    "Queue preemption failed for queue with doorbell_id|qcm fence wait loop timeout expired";

HSAuint64 NowMs() {
    return GetSystemTickCountInMicroSec() / 1000;
}

// Read amdgpu module parameter @name; false if it is missing or not a number.
bool ReadKnob(const char *name, long long *val) {
    const std::string path = std::string(AMDGPU_PARAMS) + name;
    char buf[64];
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);

    if (fd < 0)
        return false;
    ssize_t n;
    while ((n = read(fd, buf, sizeof(buf) - 1)) < 0 && errno == EINTR)
        ;
    close(fd);
    if (n <= 0)
        return false;
    buf[n] = '\0';

    char *end = nullptr;
    errno = 0;
    long long v = strtoll(buf, &end, 0);
    if (errno || end == buf)
        return false;
    *val = v;
    return true;
}

// @name=<value> for the log; "?" if unreadable.
std::string KnobText(const char *name, bool hex = false) {
    long long v;
    std::ostringstream s;

    s << name << "=";
    if (!ReadKnob(name, &v))
        s << "?";
    else if (hex)
        s << "0x" << std::hex << v << std::dec;
    else
        s << v;
    return s.str();
}

// Every parameter these tests depend on, in one line for the log.
std::string KnobSummary() {
    return KnobText("gpu_recovery") + " " + KnobText("reset_method") + " " +
           KnobText("halt_if_hws_hang") + " " + KnobText("debug_mask", true) + " " +
           KnobText("queue_preemption_timeout_ms") + " " + KnobText("cwsr_enable");
}

// One module-parameter precondition for RequireKnobs().
struct KnobReq {
    enum Op {
        Eq,        // value == @value
        AllSet,    // every bit of @value set
        AllClear,  // every bit of @value clear
    };
    const char *param;
    Op op;
    long long value;
};

// Succeed if every requirement holds, else "reset lane misconfigured: ..." with
// each unmet one and @hint on how to get there.
AssertionResult RequireKnobs(std::initializer_list<KnobReq> reqs, const char *hint) {
    std::vector<std::string> missing;

    for (const KnobReq &r : reqs) {
        std::ostringstream m;
        long long v;

        m << "requires amdgpu." << r.param;
        if (r.op == KnobReq::Eq)
            m << "==" << r.value;
        else
            m << " with bits 0x" << std::hex << r.value << std::dec
              << (r.op == KnobReq::AllSet ? " set" : " clear");

        if (!ReadKnob(r.param, &v)) {
            m << " (cannot read " AMDGPU_PARAMS << r.param << ")";
            missing.push_back(m.str());
            continue;
        }

        bool ok;
        switch (r.op) {
        case KnobReq::Eq:     ok = v == r.value; break;
        case KnobReq::AllSet: ok = (v & r.value) == r.value; break;
        default:              ok = (v & r.value) == 0; break;
        }
        if (ok)
            continue;
        if (r.op == KnobReq::Eq)
            m << " (currently " << v << ")";
        else
            m << " (currently 0x" << std::hex << v << std::dec << ")";
        missing.push_back(m.str());
    }

    if (missing.empty())
        return AssertionSuccess();

    AssertionResult res = AssertionFailure();
    res << "reset lane misconfigured: ";
    for (size_t i = 0; i < missing.size(); i++)
        res << (i ? "; " : "") << missing[i];
    res << "; " << hint;
    return res;
}

// A victim destroys its hung queue (up to the reset timeout), waits for the
// event (up to the reset timeout), then stays quiet for kQuietMs.
unsigned int VictimTimeoutMs(unsigned int resetMs) {
    return 2 * resetMs + kQuietMs + 10000;
}

// How long a child waits for its next command: the parent's longest wait on
// other children plus a reap. A failing parent first sends 'd' to a child that
// may be pumping (DoneOnExit); the deadline is the backstop for the others.
unsigned int CommandTimeoutMs(unsigned int resetMs) {
    return 2 * VictimTimeoutMs(resetMs) + 3 * ChildWaitTimeoutMs();
}

/*
 * Longest time a bystander's queue may go without completing work. On HWS,
 * destroying a hung queue unmaps every process's queues (unmap_queues_cpsch())
 * and the preemption waits up to queue_preemption_timeout_ms for the hung one,
 * so there the limit is that timeout plus a margin; elsewhere 2 s.
 */
unsigned int StallLimitMs(QueueScheduler scheduler) {
    if (scheduler != QueueScheduler::Hws) {
        LOG() << "bystander stall limit " << kSpecStallMs << " ms" << std::endl;
        return kSpecStallMs;
    }

    long long ms = 0;
    const bool known = ReadKnob("queue_preemption_timeout_ms", &ms) && ms > 0;
    const unsigned int preemptMs = known ? (unsigned int)ms : kDefaultPreemptionMs;

    LOG() << "bystander stall limit " << preemptMs + kHwsMarginMs << " ms: HWS, destroying "
          << "a hung queue preempts every process's queues for up to "
          << "queue_preemption_timeout_ms (" << preemptMs
          << (known ? "" : ", parameter unreadable: KFD default") << ") + " << kHwsMarginMs
          << " ms margin" << std::endl;
    return preemptMs + kHwsMarginMs;
}

// amdgpu.queue_preemption_timeout_ms, or the KFD default if unreadable.
unsigned int PreemptionTimeoutMs() {
    long long ms = 0;

    return ReadKnob("queue_preemption_timeout_ms", &ms) && ms > 0 ? (unsigned int)ms
                                                                  : kDefaultPreemptionMs;
}

// gpu_id of @node: its properties, else the topology in sysfs; 0 if unknown.
HSAuint32 GpuIdOf(const HsaNodeProperties *props, unsigned int node) {
    if (props && props->KFDGpuID)
        return props->KFDGpuID;

    const std::string path = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) +
                             "/gpu_id";
    FILE *f = fopen(path.c_str(), "r");
    unsigned long id = 0;

    if (f) {
        if (fscanf(f, "%lu", &id) != 1)
            id = 0;
        fclose(f);
    }
    return (HSAuint32)id;
}

// True while forked child @pid has not exited. Never reaps it (ReapChild() does).
bool ChildAlive(pid_t pid) {
    siginfo_t info;

    memset(&info, 0, sizeof(info));
    if (waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT) != 0)
        return false;  // not our child any more
    return info.si_pid == 0;
}

std::string Trim(const std::string &s) {
    size_t b = s.find_first_not_of(" \t\r\n");

    if (b == std::string::npos)
        return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

bool ReadText(const std::string &path, std::string *out, std::string *why) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);

    if (fd < 0) {
        *why = "cannot open " + path + ": " + strerror(errno);
        return false;
    }
    out->clear();
    char buf[16384];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0) {
            *why = "cannot read " + path + ": " + strerror(errno);
            close(fd);
            return false;
        }
        if (n == 0)
            break;
        out->append(buf, n);
    }
    close(fd);
    return true;
}

// Result of a ReadBounded() helper thread.
struct BoundedRead {
    std::mutex lock;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    std::string text;  // file contents, or why the read failed
};

/*
 * Read @path on a helper thread and wait at most @timeoutMs for it, for a
 * debugfs file that may block while the device is halted or wedged. On timeout
 * the thread is detached: it holds only its own copy of the state.
 */
AssertionResult ReadBounded(const std::string &path, unsigned int timeoutMs, std::string *out) {
    std::shared_ptr<BoundedRead> call = std::make_shared<BoundedRead>();

    try {
        std::thread t([call, path]() {
            std::string text, why;
            const bool ok = ReadText(path, &text, &why);
            std::lock_guard<std::mutex> g(call->lock);
            call->ok = ok;
            call->text = ok ? text : why;
            call->done = true;
            call->cv.notify_all();
        });

        std::unique_lock<std::mutex> g(call->lock);
        if (!call->cv.wait_for(g, std::chrono::milliseconds(timeoutMs),
                               [&call]() { return call->done; })) {
            g.unlock();
            t.detach();
            return AssertionFailure() << "reading " << path << " did not return within "
                                      << timeoutMs << " ms";
        }
        g.unlock();
        t.join();
    } catch (const std::exception &e) {
        return AssertionFailure() << "cannot read " << path << " on a thread: " << e.what();
    }
    if (!call->ok)
        return AssertionFailure() << call->text;
    *out = call->text;
    return AssertionSuccess();
}

/*
 * For the log: the HQDs that debugfs kfd/hqds (dqm_debugfs_hqds(), which takes
 * no dqm lock, so it can be read while the scheduler is halted) shows for
 * @gpuId: the HIQ count and every CP queue with bit 0 of CP_HQD_ACTIVE set
 * (third register of its first dump line, see ParseHqds() in KFDResetTest.cpp).
 */
std::string ActiveHqdSummary(const std::string &text, HSAuint32 gpuId) {
    std::istringstream in(text);
    std::string line, label;
    bool inSection = false, found = false, stopped = false, wantDump = false;
    unsigned int hiqs = 0, cpQueues = 0;
    std::vector<std::string> active;

    while (std::getline(in, line)) {
        if (line.compare(0, 5, "Node ") == 0 && line.find(", gpu_id ") != std::string::npos) {
            const unsigned long id =
                strtoul(line.c_str() + line.find(", gpu_id ") + 9, nullptr, 16);
            inSection = id == gpuId;
            found |= inSection;
            wantDump = false;
            continue;
        }
        if (!inSection)
            continue;
        if (line.find("Device is stopped") != std::string::npos) {
            stopped = true;
            continue;
        }
        if (line.find("HIQ on MEC") != std::string::npos) {
            hiqs++;
            wantDump = false;
            continue;
        }
        if (line.find("CP Pipe") != std::string::npos) {
            label = Trim(line);
            cpQueues++;
            wantDump = true;
            continue;
        }
        if (line.find("SDMA Engine") != std::string::npos) {
            wantDump = false;
            continue;
        }
        if (!wantDump)
            continue;
        wantDump = false;

        const size_t colon = line.find(':');
        std::istringstream vals(colon == std::string::npos ? "" : line.substr(colon + 1));
        std::string v[3];
        if (!(vals >> v[0] >> v[1] >> v[2]))
            continue;
        if (strtoul(v[2].c_str(), nullptr, 16) & 1)
            active.push_back(label);
    }

    std::ostringstream s;
    s << "gpu_id 0x" << std::hex << gpuId << std::dec;
    if (!found)
        return s.str() + " not found";
    if (stopped)
        s << " (device stopped)";
    s << ": " << hiqs << " HIQ dump(s), " << cpQueues << " CP queue dump(s), " << active.size()
      << " active";
    for (const std::string &a : active)
        s << "; " << a;
    return s.str();
}

/* ---- halt_if_hws_hang --------------------------------------------------- */

/*
 * State of the armed HaltGuard, shared with the signal handler and the atexit
 * hook. The handler uses only async-signal-safe calls: getpid(), open(),
 * write(), close(), sigaction(), raise(), and errno is saved and restored.
 */
const int kHaltSignals[] = {SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGABRT,
                            SIGSEGV, SIGBUS, SIGILL, SIGFPE};
const int kNumHaltSignals = (int)(sizeof(kHaltSignals) / sizeof(kHaltSignals[0]));

volatile sig_atomic_t g_HaltArmed = 0;    // halt_if_hws_hang may be non-zero
volatile pid_t g_HaltOwner = 0;           // the process that set it
struct sigaction g_HaltOldAction[kNumHaltSignals];
volatile sig_atomic_t g_HaltInstalled[kNumHaltSignals];
bool g_HaltAtExitRegistered = false;

// Write "0" to halt_if_hws_hang. Async-signal-safe: open(), write(), close().
void WriteHaltZero() {
    int fd = open(HALT_IF_HWS_HANG_PATH, O_WRONLY | O_CLOEXEC);

    if (fd >= 0) {
        ssize_t n = write(fd, "0", 1);
        (void)n;
        close(fd);
    }
}

// Restore 0 if armed by this process (a forked child inherits the state, never acts).
// Returns true if it restored.
bool HaltRestoreIfOwner() {
    if (g_HaltArmed && getpid() == g_HaltOwner) {
        WriteHaltZero();
        g_HaltArmed = 0;
        return true;
    }
    return false;
}

// Tell the user the knob was restored outside the test body; write() only.
void HaltReportRestored() {
    static const char msg[] = "kfdtest: restored amdgpu.halt_if_hws_hang=0\n";
    ssize_t n = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)n;
}

// Fatal or terminating signal while armed: restore 0, put back the previous
// action and raise the signal again. The signal is blocked while the handler
// runs, so it is delivered with the previous action once the handler returns;
// a synchronous fault (SIGSEGV, ...) re-faults into it.
void HaltSignalHandler(int sig) {
    const int savedErrno = errno;

    if (HaltRestoreIfOwner())
        HaltReportRestored();
    for (int i = 0; i < kNumHaltSignals; i++) {
        if (kHaltSignals[i] == sig && g_HaltInstalled[i]) {
            sigaction(sig, &g_HaltOldAction[i], nullptr);
            g_HaltInstalled[i] = 0;
        }
    }
    errno = savedErrno;
    raise(sig);
}

// exit() while armed (an uncaught exception ends in abort(), which the handler covers).
void HaltAtExit() {
    if (HaltRestoreIfOwner())
        HaltReportRestored();
}

// Write @value to module parameter @name; normal (not signal) context.
bool WriteKnob(const char *name, long long value, std::string *why) {
    const std::string path = std::string(AMDGPU_PARAMS) + name;
    const std::string text = std::to_string(value);
    int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC);

    if (fd < 0) {
        *why = "cannot open " + path + " for writing: " + strerror(errno);
        return false;
    }
    ssize_t n;
    while ((n = write(fd, text.c_str(), text.size())) < 0 && errno == EINTR)
        ;
    const int err = errno;
    close(fd);
    if (n != (ssize_t)text.size()) {
        *why = "writing " + text + " to " + path + " failed: " + strerror(err);
        return false;
    }
    return true;
}

// Half of kernel.hung_task_timeout_secs in ms, capped at kHaltWatchdogMaxMs.
unsigned int HaltWatchdogMs() {
    FILE *f = fopen("/proc/sys/kernel/hung_task_timeout_secs", "r");
    unsigned long secs = 0;

    if (f) {
        if (fscanf(f, "%lu", &secs) != 1)
            secs = 0;
        fclose(f);
    }
    if (secs > 0 && secs * 1000 / 2 < kHaltWatchdogMaxMs)
        return (unsigned int)(secs * 1000 / 2);
    return kHaltWatchdogMaxMs;
}

/*
 * Sets amdgpu.halt_if_hws_hang for the duration of a test step and makes sure it
 * goes back to 0, since a non-zero value fails every later reset-lane test and
 * leaves a hung queue halted forever. Parent only, one at a time. 0 is restored:
 *   - by Release(), which writes 0 and reads it back;
 *   - by the destructor if the test left the step early (failed ASSERT, exception),
 *     which also fails the test;
 *   - by a watchdog thread after HaltWatchdogMs() (at most 60 s, at most half of
 *     the hung-task timeout, so tasks blocked behind the halt are not reported);
 *     the clock starts at Arm(), not at the halt: the normal path takes ~15 s and
 *     only failure paths approach the limit. Release() then fails the test;
 *   - by a signal handler for SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGABRT, SIGSEGV,
 *     SIGBUS, SIGILL and SIGFPE, installed only while armed (signals whose action
 *     was SIG_IGN are left alone) and restored by Release();
 *   - by an atexit() hook (registered once) on exit() while armed.
 * SIGKILL cannot be caught; README.txt gives the manual recovery.
 * Keep the guard in an inner block with no SpawnChild(), ReapChild(),
 * RunInChild() or fork() inside, so it is released before any child is reaped
 * and never inherited by one.
 */
class HaltGuard {
 public:
    HaltGuard() : m_Armed(false), m_Stop(false), m_Fired(false), m_FiredAfterMs(0),
                  m_ArmedMs(0), m_LimitMs(0) {}
    ~HaltGuard() {
        if (!m_Armed)
            return;
        AssertionResult r = Release();
        ADD_FAILURE() << "halt_if_hws_hang guard left while armed (the test step ended "
                         "early); " << (r ? std::string("restored to 0") : r.message());
    }

    // Set halt_if_hws_hang to @value (from 0) and read it back.
    AssertionResult Arm(long long value) {
        if (m_Armed || g_HaltArmed)
            return AssertionFailure() << "halt_if_hws_hang is already armed";

        long long cur = -1;
        if (!ReadKnob("halt_if_hws_hang", &cur))
            return AssertionFailure() << "cannot read " HALT_IF_HWS_HANG_PATH;
        if (cur != 0)
            return AssertionFailure() << "halt_if_hws_hang is " << cur << ", expected 0 before "
                                         "arming";
        if (!g_HaltAtExitRegistered) {
            if (atexit(HaltAtExit) != 0)
                return AssertionFailure() << "cannot register the halt_if_hws_hang exit hook";
            g_HaltAtExitRegistered = true;
        }

        m_Armed = true;
        InstallHandlers();
        g_HaltOwner = getpid();
        g_HaltArmed = 1;  // before the write: a signal during it restores 0

        std::string why;
        if (!WriteKnob("halt_if_hws_hang", value, &why)) {
            Release();
            return AssertionFailure() << why;
        }
        if (!g_HaltArmed) {
            // A handled signal restored 0 during the write; the write may have come after.
            Release();
            return AssertionFailure() << "a signal arrived while setting halt_if_hws_hang";
        }
        if (!ReadKnob("halt_if_hws_hang", &cur) || cur != value) {
            Release();
            return AssertionFailure() << "halt_if_hws_hang reads " << cur << " after writing "
                                      << value;
        }

        m_LimitMs = HaltWatchdogMs();
        m_ArmedMs = NowMs();
        m_Stop = false;
        m_Fired = false;
        try {
            m_Watchdog = std::thread(&HaltGuard::Watchdog, this);
        } catch (const std::exception &e) {
            Release();
            return AssertionFailure() << "cannot start the halt_if_hws_hang watchdog: "
                                      << e.what();
        }
        LOG() << "halt_if_hws_hang set to 0x" << std::hex << value << std::dec
              << " (kernel tainted); watchdog restores 0 after " << m_LimitMs << " ms"
              << std::endl;
        return AssertionSuccess();
    }

    // Write 0, read it back and remove the signal handlers. Idempotent. Fails if
    // the read-back is not 0 or the watchdog had to restore it.
    AssertionResult Release() {
        if (!m_Armed)
            return AssertionSuccess();

        {
            std::lock_guard<std::mutex> g(m_Lock);
            m_Stop = true;
            m_Cv.notify_all();
        }
        if (m_Watchdog.joinable())
            m_Watchdog.join();

        // Always written: a handled signal may have cleared g_HaltArmed and
        // returned to a write that set the value again.
        std::string why;
        const bool written = WriteKnob("halt_if_hws_hang", 0, &why);
        g_HaltArmed = 0;
        RestoreHandlers();
        m_Armed = false;

        long long v = -1;
        if (!written)
            return AssertionFailure() << why << "; restore it by hand: echo 0 > "
                                         HALT_IF_HWS_HANG_PATH;
        if (!ReadKnob("halt_if_hws_hang", &v) || v != 0)
            return AssertionFailure() << "halt_if_hws_hang reads " << v << " after writing 0";
        LOG() << "halt_if_hws_hang restored to 0" << std::endl;
        if (m_Fired)
            return AssertionFailure() << "halt_if_hws_hang was restored by the watchdog after "
                                      << m_FiredAfterMs << " ms (limit " << m_LimitMs
                                      << " ms): the test step took too long";
        return AssertionSuccess();
    }

    HaltGuard(const HaltGuard&) = delete;
    HaltGuard& operator=(const HaltGuard&) = delete;

 private:
    void InstallHandlers() {
        struct sigaction sa;

        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = HaltSignalHandler;
        sa.sa_flags = SA_RESTART;
        sigemptyset(&sa.sa_mask);
        for (int i = 0; i < kNumHaltSignals; i++)
            sigaddset(&sa.sa_mask, kHaltSignals[i]);

        for (int i = 0; i < kNumHaltSignals; i++) {
            // Saved before installing, so the handler always finds it.
            if (sigaction(kHaltSignals[i], nullptr, &g_HaltOldAction[i]) != 0)
                continue;
            if (!(g_HaltOldAction[i].sa_flags & SA_SIGINFO) &&
                g_HaltOldAction[i].sa_handler == SIG_IGN)
                continue;  // ignored: it cannot end the process
            g_HaltInstalled[i] = 1;
            if (sigaction(kHaltSignals[i], &sa, nullptr) != 0)
                g_HaltInstalled[i] = 0;
        }
    }

    void RestoreHandlers() {
        for (int i = 0; i < kNumHaltSignals; i++) {
            if (g_HaltInstalled[i]) {
                sigaction(kHaltSignals[i], &g_HaltOldAction[i], nullptr);
                g_HaltInstalled[i] = 0;
            }
        }
    }

    void Watchdog() {
        std::unique_lock<std::mutex> g(m_Lock);

        if (m_Cv.wait_for(g, std::chrono::milliseconds(m_LimitMs), [this]() { return m_Stop; }))
            return;
        WriteHaltZero();
        g_HaltArmed = 0;
        m_Fired = true;
        m_FiredAfterMs = NowMs() - m_ArmedMs;
    }

    bool m_Armed;             // Arm() set the parameter; Release() not done yet
    std::mutex m_Lock;        // guards m_Stop, m_Fired and m_FiredAfterMs
    std::condition_variable m_Cv;
    bool m_Stop;
    bool m_Fired;             // the watchdog restored 0
    HSAuint64 m_FiredAfterMs;
    HSAuint64 m_ArmedMs;
    unsigned int m_LimitMs;
    std::thread m_Watchdog;
};

/* ---- control channel ---------------------------------------------------- */

// Parent: wait for byte @want from @who.
AssertionResult AwaitByte(ResetPeer &peer, const char *who, char want, unsigned int timeoutMs) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << " sent no '" << want << "' within " << timeoutMs
                                  << " ms (timeout or the child died)";
    if (c != want)
        return AssertionFailure() << who << " sent '" << c << "' instead of '" << want << "'";
    return AssertionSuccess();
}

// Parent: wait for @who's 'k'/'f' reply to @cmd ('f' is logged only: the child's exit
// status carries the failure).
AssertionResult AwaitReply(ResetPeer &peer, const char *who, char cmd, unsigned int timeoutMs) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << " did not answer command '" << cmd << "' within "
                                  << timeoutMs << " ms (timeout or the child died)";
    if (c == MSG_FAILED) {
        LOG() << who << " reported a failed check for '" << cmd << "' (see its log)"
              << std::endl;
        return AssertionSuccess();
    }
    if (c != MSG_OK)
        return AssertionFailure() << who << " answered command '" << cmd << "' with '" << c << "'";
    return AssertionSuccess();
}

// Parent: send @cmd to @who and wait for its reply (see AwaitReply()).
AssertionResult Command(ResetPeer &peer, const char *who, char cmd, unsigned int timeoutMs) {
    if (!peer.Send(cmd))
        return AssertionFailure() << who << " is gone: cannot send command '" << cmd << "'";
    return AwaitReply(peer, who, cmd, timeoutMs);
}

// Child: receive the next command; fails on timeout, EOF or a byte other than @want.
AssertionResult ExpectCommand(ResetPeer &peer, const char *who, char want,
                              unsigned int timeoutMs) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << ": no command '" << want << "' from the parent within "
                                  << timeoutMs << " ms (parent gone?)";
    if (c != want)
        return AssertionFailure() << who << ": got command '" << c << "', expected '" << want
                                  << "'";
    return AssertionSuccess();
}

// Parent: on an early return, send CMD_DONE to a child that may be parked in
// PumpUntilCommand(), which cannot tell EOF from "no byte yet" (ResetPeer::Recv()).
class DoneOnExit {
public:
    explicit DoneOnExit(ResetPeer &peer) : m_Peer(&peer) {}
    ~DoneOnExit() {
        if (m_Peer)
            m_Peer->Send(CMD_DONE);
    }
    void Disarm() { m_Peer = nullptr; }
    DoneOnExit(const DoneOnExit&) = delete;
    DoneOnExit& operator=(const DoneOnExit&) = delete;

private:
    ResetPeer *m_Peer;
};

/* ---- checks ------------------------------------------------------------- */

// Exactly one HW exception event within @timeoutMs for a per-queue reset on
// @node: GPU_HANG, MemoryLost set, NodeId @node; nothing more for kQuietMs.
AssertionResult ExpectOneReset(HwExceptionWatcher &watch, unsigned int timeoutMs,
                               unsigned int node) {
    HwExceptionInfo info = {};
    AssertionResult got = watch.Wait(timeoutMs, &info);

    if (!got)
        return got;
    if (info.memoryLost != 1)
        return AssertionFailure() << "MemoryLost is " << info.memoryLost << ", expected 1";
    if (info.nodeId != node)
        return AssertionFailure() << "event is for node " << info.nodeId << ", expected " << node;
    if (info.resetCause != HSA_EVENTID_HW_EXCEPTION_GPU_HANG)
        return AssertionFailure() << "reset cause is " << info.resetCause << ", expected GPU_HANG";

    AssertionResult more = watch.ExpectNone(kQuietMs);

    if (!more)
        return AssertionFailure() << "more than one reset event: " << more.message();
    return AssertionSuccess();
}

/* ---- progress workload -------------------------------------------------- */

// Progress of a ProgressPump between two PumpUntilCommand() calls.
struct PumpWindow {
    HSAuint64 completions;  // operations completed and verified
    HSAuint64 maxStallMs;   // longest time without a completion
    bool failed;            // an operation timed out; the pump stopped
    std::string why;
};

/*
 * Keeps one PM4 queue of the calling process busy on the calling thread and
 * records how long it goes without completing work: each operation is a
 * WRITE_DATA of a new sequence number followed by a RELEASE_MEM, and the CPU
 * waits (up to the operation timeout) for the number to land. Single-threaded,
 * so the process's KFD calls and gtest assertions all stay on one thread; the
 * control channel is polled between operations. Create in a child only.
 */
class ProgressPump {
 public:
    ProgressPump(unsigned int node, unsigned int opTimeoutMs)
        : m_Node(node), m_OpTimeoutMs(opTimeoutMs), m_Seq(0), m_LastMs(0), m_Failed(false) {}

    // Create the queue and buffer and complete a first operation within 10 s.
    AssertionResult Start() {
        m_Queue.reset(new PM4Queue());
        HSAKMT_STATUS st = m_Queue->Create(m_Node);
        if (st != HSAKMT_STATUS_SUCCESS) {
            m_Queue.reset();
            return AssertionFailure() << "creating the progress queue failed, status " << st;
        }
        m_Dst.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true));

        std::string why;
        if (!DoOp(10000, &why))
            return AssertionFailure() << "progress queue: " << why;
        m_LastMs = NowMs();
        return AssertionSuccess();
    }

    /*
     * Keep completing work until a command byte arrives (returned in *@cmd) or
     * @cmdMs pass (*@cmd = 0). Recv() cannot tell EOF from "no byte yet", so a
     * parent that died is only noticed at the deadline. Once the command is in, one more
     * operation must complete, so a pump that wedged during the window cannot
     * pass on earlier completions. Returns the window since the previous call
     * (or Start()); a stall still open at the end counts.
     */
    PumpWindow PumpUntilCommand(ResetPeer &peer, char *cmd, unsigned int cmdMs) {
        const HSAuint64 deadline = NowMs() + cmdMs;
        PumpWindow w;

        w.completions = 0;
        w.maxStallMs = 0;
        *cmd = 0;
        for (;;) {
            if (!m_Failed)
                Step(&w);
            if (peer.Recv(cmd, 0))
                break;
            *cmd = 0;
            if (NowMs() >= deadline)
                break;
            if (m_Failed)
                Delay(100);
        }
        if (*cmd && !m_Failed)
            Step(&w);  // liveness at the end of the window
        if (!m_Failed && NowMs() - m_LastMs > w.maxStallMs)
            w.maxStallMs = NowMs() - m_LastMs;
        w.failed = m_Failed;
        w.why = m_Why;
        return w;
    }

    // Destroy the queue.
    HSAKMT_STATUS Destroy() {
        return m_Queue ? m_Queue->Destroy() : HSAKMT_STATUS_SUCCESS;
    }

    ProgressPump(const ProgressPump&) = delete;
    ProgressPump& operator=(const ProgressPump&) = delete;

 private:
    bool DoOp(unsigned int timeoutMs, std::string *why) {
        unsigned int *dst = m_Dst->As<unsigned int*>();

        m_Seq++;
        m_Queue->PlaceAndSubmitPacket(PM4WriteDataPacket(dst, m_Seq));
        // WRITE_DATA can leave the data in the GPU L2; RELEASE_MEM writes it back.
        m_Queue->PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(m_Queue->GetFamilyId(), true,
                                                             0, 0));
        if (!WaitOnValue(dst, m_Seq, timeoutMs)) {
            *why = "operation " + std::to_string(m_Seq) + " did not complete within " +
                   std::to_string(timeoutMs) + " ms";
            return false;
        }
        return true;
    }

    void Step(PumpWindow *w) {
        std::string why;

        if (!DoOp(m_OpTimeoutMs, &why)) {
            m_Failed = true;
            m_Why = why;
            return;
        }
        const HSAuint64 now = NowMs();
        if (now - m_LastMs > w->maxStallMs)
            w->maxStallMs = now - m_LastMs;
        m_LastMs = now;
        w->completions++;
    }

    const unsigned int m_Node;
    const unsigned int m_OpTimeoutMs;
    unsigned int m_Seq;
    HSAuint64 m_LastMs;
    bool m_Failed;
    std::string m_Why;
    // Buffer before the queue: members are destroyed in reverse order, so the
    // queue goes away before the memory it writes.
    std::unique_ptr<HsaMemoryBuffer> m_Dst;
    std::unique_ptr<PM4Queue> m_Queue;
};

// Log @w and judge it: work completed, no failure, no stall over @limitMs.
AssertionResult CheckWindow(const char *who, const char *when, const PumpWindow &w,
                            unsigned int limitMs) {
    LOG() << who << " " << when << ": " << w.completions << " ops, max stall " << w.maxStallMs
          << " ms" << (w.failed ? ", failed: " + w.why : std::string()) << std::endl;
    if (w.failed)
        return AssertionFailure() << who << " " << when << ": progress queue failed: " << w.why;
    if (w.completions == 0)
        return AssertionFailure() << who << " " << when << ": progress queue completed no work";
    if (w.maxStallMs > limitMs)
        return AssertionFailure() << who << " " << when << ": no progress for " << w.maxStallMs
                                  << " ms (limit " << limitMs << " ms)";
    return AssertionSuccess();
}

}  // namespace

/**
 * KFDResetTest.KnobRecoveryDefault
 *
 * With the default amdgpu.gpu_recovery=-1 and per-queue reset support, a hung
 * queue is reset on its own. A victim child hangs a queue (HangByPreemptFail())
 * and must get exactly one HW exception event (GPU_HANG, MemoryLost, its node).
 * A bystander child keeps a PM4 queue completing work the whole time: it must
 * get no event and never stall longer than the bystander limit (2 s; on HWS
 * queue_preemption_timeout_ms + 2 s, see StallLimitMs()). The parent owns no
 * queue and gets no event; the GPU is not reset (ResetScope::PerQueue) and is
 * usable afterwards. Needs gpu_recovery=-1 exactly: 1 also recovers, but this
 * test checks the default.
 */
TEST_F(KFDResetTest, KnobRecoveryDefault) {
    TEST_START(TESTPROFILE_RUNALL);

    LOG() << "Knobs: " << KnobSummary() << std::endl;
    ASSERT_TRUE(Require(NEED_PER_QUEUE_RESET));
    ASSERT_TRUE(RequireKnobs({{"gpu_recovery", KnobReq::Eq, -1}},
                             "run with the default amdgpu.gpu_recovery=-1"));
    ExpectReset(ResetScope::PerQueue);

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int victimMs = VictimTimeoutMs(resetMs);
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);
    const unsigned int stallMs = StallLimitMs(Scheduler());

    // Never signalled: the parent owns no queue.
    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *bystander = SpawnChild([this, resetMs, cmdMs, stallMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ProgressPump pump(m_Node, resetMs);
        ASSERT_TRUE(pump.Start()) << "bystander";
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        // The window opened at ready and spans the victim's reset.
        char cmd = 0;
        const PumpWindow w = pump.PumpUntilCommand(peer, &cmd, cmdMs);
        ASSERT_EQ(CMD_CHECK, cmd) << "bystander: no 'c' from the parent within " << cmdMs
                                  << " ms (parent gone?)";
        AssertionResult quiet = watch.ExpectNone(kCheckQuietMs);
        EXPECT_TRUE(quiet) << "bystander: got a reset event although none of its queues "
                              "was reset";
        AssertionResult progress = CheckWindow("bystander", "during the victim's reset", w,
                                               stallMs);
        EXPECT_TRUE(progress);
        ASSERT_TRUE(peer.Send(quiet && progress ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "bystander", CMD_DONE, cmdMs));
        EXPECT_SUCCESS(pump.Destroy());
    });
    ASSERT_NOTNULL(bystander);
    DoneOnExit bystanderDone(bystander->peer);

    Child *victim = SpawnChild([this, resetMs, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_HANG, cmdMs));
        HangResult hang = {};
        AssertionResult hung = HangByPreemptFail(m_Node, &hang);
        EXPECT_TRUE(hung);
        AssertionResult one = hung ? ExpectOneReset(watch, resetMs, m_Node) : hung;
        EXPECT_TRUE(one) << "victim: own per-queue reset";
        ASSERT_TRUE(peer.Send(hung && one ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_DONE, cmdMs));
    });
    ASSERT_NOTNULL(victim);

    ASSERT_TRUE(AwaitByte(bystander->peer, "bystander", MSG_READY, ChildWaitTimeoutMs()));
    ASSERT_TRUE(AwaitByte(victim->peer, "victim", MSG_READY, ChildWaitTimeoutMs()));

    LOG() << "The victim hangs a queue" << std::endl;
    ASSERT_TRUE(Command(victim->peer, "victim", CMD_HANG, victimMs));
    // The bystander may be inside one operation (<= resetMs) and does one more.
    ASSERT_TRUE(Command(bystander->peer, "bystander", CMD_CHECK,
                        2 * resetMs + ChildWaitTimeoutMs()));
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "the parent owns no queue";

    ASSERT_TRUE(victim->peer.Send(CMD_DONE)) << "victim gone";
    bystanderDone.Disarm();
    ASSERT_TRUE(bystander->peer.Send(CMD_DONE)) << "bystander gone";
    EXPECT_TRUE(ReapChild(victim)) << "victim: see the child's failures above";
    EXPECT_TRUE(ReapChild(bystander)) << "bystander: see the child's failures above";

    // The parent does no GPU work after a full reset (see the fixture): if the
    // per-queue reset escalated, only a child may check the device.
    std::string fullReset;
    if (WaitForDmesg(kFullResetRe, 0, &fullReset)) {
        ADD_FAILURE() << "per-queue reset escalated to a full GPU reset: " << fullReset;
        EXPECT_TRUE(RunInChild([this](ResetPeer &) { EXPECT_TRUE(DeviceUsable(m_Node)); }));
    } else {
        EXPECT_TRUE(DeviceUsable(m_Node));
    }

    TEST_END
}

/**
 * KFDResetTest.KnobHaltOnQueueReset_HwsOnly
 *
 * amdgpu.halt_if_hws_hang=0x4 must make the driver halt right before it resets
 * a hung queue (reset_queues_on_hws_hang() spins while the bit is set, holding
 * the queue manager's lock), and the queue reset must follow once the bit is
 * cleared. This checks that a non-zero 0x4 halts before the per-queue reset; it
 * does not prove that the bitmask is selective (that other values or bits do not
 * halt there, or that 0x4 does not halt a full reset). That would need a separate
 * full-reset test (0x4 plus hang_hws), left as a follow-up.
 * The parent sets the parameter at runtime (HaltGuard) after the child
 * has started. The child wedges a queue of its own (HangByPreemptFail()) and
 * destroys it. The parent then checks:
 *   - the preemption of the hung queue failed ("Queue preemption failed"); a halt
 *     at the fence timeout instead ("qcm fence wait loop timeout expired") means
 *     the HIQ unmap itself timed out, so the halt point under test was never
 *     reached: a failure that does not identify the driver's halt_if_hws_hang
 *     semantics (an on/off driver halts at the same point and passes);
 *   - for kHaltConfirmMs: no reset message, the destroy has not returned and the
 *     child is alive;
 *   - debugfs kfd/hqds is readable while halted (bounded read); this gpu's active
 *     HQDs are logged. kfd/mqds and snapshots take the lock the halt holds, so
 *     they are not read until the halt is released;
 * then releases the halt (0, read back) and checks that within kReleaseToResetMs
 * the destroy returns and "Queues reset on process" is logged, that the child
 * gets exactly one GPU_HANG event, that the parameter reads 0 and that the
 * device is usable. Writing halt_if_hws_hang taints the kernel (README.txt).
 */
TEST_F(KFDResetTest, KnobHaltOnQueueReset_HwsOnly) {
    TEST_START(TESTPROFILE_RUNALL);

    LOG() << "Knobs: " << KnobSummary() << std::endl;
    ASSERT_TRUE(Require(NEED_HWS | NEED_PER_QUEUE_RESET));
    ASSERT_TRUE(RequireKnobs({{"halt_if_hws_hang", KnobReq::Eq, 0}},
                             "set it back with: echo 0 > " HALT_IF_HWS_HANG_PATH));
    {
        // Opening for writing does not change the parameter.
        const int fd = open(HALT_IF_HWS_HANG_PATH, O_WRONLY | O_CLOEXEC);
        const int err = errno;
        ASSERT_GE(fd, 0) << "reset lane misconfigured: cannot open " HALT_IF_HWS_HANG_PATH
                            " for writing (" << strerror(err) << ")";
        close(fd);
    }
    ExpectReset(ResetScope::PerQueue);

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);
    const unsigned int preemptMs = PreemptionTimeoutMs();
    const HSAuint32 gpuId = GpuIdOf(m_NodeInfo.GetNodeProperties(m_Node), m_Node);

    // Never signalled: the parent owns no queue.
    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *child = SpawnChild([this, resetMs, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        PM4Queue queue;
        ASSERT_SUCCESS(queue.Create(m_Node));
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        // Hang only once the parent has armed the halt.
        ASSERT_TRUE(ExpectCommand(peer, "child", CMD_HANG, cmdMs));
        ASSERT_TRUE(HangByPreemptFail(queue));
        ASSERT_TRUE(peer.Send(MSG_DESTROYING)) << "parent gone";
        const HSAuint64 start = NowMs();
        const HSAKMT_STATUS st = queue.Destroy();
        LOG() << "child: destroying the hung queue returned " << st << " after "
              << NowMs() - start << " ms" << std::endl;
        ASSERT_TRUE(peer.Send(MSG_DESTROYED)) << "parent gone";

        AssertionResult one = ExpectOneReset(watch, resetMs, m_Node);
        EXPECT_TRUE(one) << "child: own per-queue reset after the halt was released";
        ASSERT_TRUE(peer.Send(one ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "child", CMD_DONE, cmdMs));
    });
    ASSERT_NOTNULL(child);
    ASSERT_TRUE(AwaitByte(child->peer, "child", MSG_READY, ChildWaitTimeoutMs()));

    bool destroyed = false;  // the child reported that its destroy returned
    bool fenceTimeout = false;  // HIQ unmap timed out before the queue-reset halt point
    {
        // Armed only inside this block: no SpawnChild(), ReapChild(), RunInChild()
        // or fork() in here (see HaltGuard).
        HaltGuard guard;
        ASSERT_TRUE(guard.Arm(kHaltBeforeQueueReset));

        LOG() << "The child hangs a queue and destroys it" << std::endl;
        ASSERT_TRUE(child->peer.Send(CMD_HANG)) << "child gone";
        // HangByPreemptFail() waits up to 5 s for the bad packet to be fetched.
        ASSERT_TRUE(AwaitByte(child->peer, "child", MSG_DESTROYING, 5000 + ChildWaitTimeoutMs()));

        std::string line;
        ASSERT_TRUE(WaitForDmesg(kHaltPointRe, preemptMs + 10000, &line))
            << "the hung queue's preemption did not fail";
        if (line.find("qcm fence wait loop timeout expired") != std::string::npos) {
            fenceTimeout = true;
            ADD_FAILURE() << "HIQ unmap timed out (fence timeout) before the queue-reset halt "
                             "point was reached (\"" << line << "\")";
        } else {
            LOG() << "Preemption failed: " << line << std::endl;

            std::string reset;
            EXPECT_FALSE(WaitForDmesg(kResetLinesRe, kHaltConfirmMs, &reset))
                << "reset while halt_if_hws_hang=0x4: " << reset;
            char c = 0;
            if (child->peer.Recv(&c, 0)) {
                destroyed = c == MSG_DESTROYED;
                ADD_FAILURE() << "the child sent '" << c << "' while halted; its destroy "
                                 "must block until the halt is released";
            }
            EXPECT_TRUE(ChildAlive(child->pid)) << "the child exited while halted";

            std::string hqds;
            AssertionResult read = ReadBounded(KFD_DEBUGFS "hqds", 5000, &hqds);
            EXPECT_TRUE(read) << "kfd/hqds must be readable while halted";
            if (read)
                LOG() << "kfd/hqds while halted: " << ActiveHqdSummary(hqds, gpuId) << std::endl;
        }

        const HSAuint64 released = NowMs();
        EXPECT_TRUE(guard.Release());
        if (!destroyed) {
            ASSERT_TRUE(AwaitByte(child->peer, "child", MSG_DESTROYED, kReleaseToResetMs))
                << "the destroy did not return after the halt was released";
        }
        const HSAuint64 waited = NowMs() - released;
        EXPECT_TRUE(WaitForDmesg("Queues reset on process", waited >= kReleaseToResetMs ? 0 :
                                 (unsigned int)(kReleaseToResetMs - waited), &line))
            << "no queue reset within " << kReleaseToResetMs << " ms of releasing the halt";
        LOG() << "Destroy returned and queue reset logged " << NowMs() - released
              << " ms after releasing the halt" << std::endl;
    }

    ASSERT_TRUE(AwaitReply(child->peer, "child", CMD_HANG,
                           resetMs + kQuietMs + ChildWaitTimeoutMs()));
    long long halt = -1;
    EXPECT_TRUE(ReadKnob("halt_if_hws_hang", &halt) && halt == 0)
        << "halt_if_hws_hang is " << halt << " after the test, expected 0";
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "the parent owns no queue";

    ASSERT_TRUE(child->peer.Send(CMD_DONE)) << "child gone";
    EXPECT_TRUE(ReapChild(child)) << "child: see its failures above";

    // The parent does no GPU work after a full reset (see the fixture). A fence
    // timeout (the HIQ unmap itself timed out, before the queue-reset halt point)
    // escalates to one through kfd_hws_hang, so only a child may check the
    // device then.
    std::string fullReset;
    if (fenceTimeout || WaitForDmesg(kFullResetRe, 0, &fullReset)) {
        ADD_FAILURE() << "per-queue reset escalated to a full GPU reset: "
                      << (fullReset.empty() ? std::string("(HIQ unmap fence timeout)")
                                            : fullReset);
        EXPECT_TRUE(RunInChild([this](ResetPeer &) { EXPECT_TRUE(DeviceUsable(m_Node)); }));
    } else {
        EXPECT_TRUE(DeviceUsable(m_Node));
    }

    TEST_END
}

/**
 * KFDResetTest.KnobRecoveryOff_HwsOnly_Reload
 *
 * With amdgpu.gpu_recovery=0 the driver does not recover from a hung queue:
 * KFD reports the hang ("GPU recovery disabled.") and resets neither the queue
 * nor the GPU, so the scheduler stays hung until amdgpu is reloaded. A victim
 * child hangs a queue (HangByPreemptFail()) while a bystander child keeps a PM4
 * queue busy.
 * Asserted: no queue or GPU reset message (ResetScope::None, the SetUp()
 * default) and no kernel crash marker (hung task, WARNING, ...), plus the
 * harness: the children start, answer and exit with success.
 * Recorded in the log only: the destroy status and time of the hung queue, the
 * HW exception events of the victim, bystander and parent, when the victim exits
 * and its KFD process (sysfs kfd/proc) goes away, the bystander's progress
 * before and after the hang, other kernel messages, and whether a fresh child
 * can use the device afterwards. The leak check is off and every kernel warning
 * is allowed. Which of these should become checks is to be confirmed by
 * reviewers.
 * Needs amdgpu loaded with gpu_recovery=0 and debug_mask without 0x40, so it is
 * not in any profile (README.txt, "Module-parameter tests"). HWS only: the
 * reported hang path (kfd_hws_hang()) is the HWS one.
 */
TEST_F(KFDResetTest, KnobRecoveryOff_HwsOnly_Reload) {
    TEST_START(TESTPROFILE_RUNALL);

    LOG() << "Knobs: " << KnobSummary() << std::endl;
    ASSERT_TRUE(Require(NEED_HWS));
    ASSERT_TRUE(RequireKnobs({{"gpu_recovery", KnobReq::Eq, 0},
                              {"debug_mask", KnobReq::AllClear, kDebugMaskDisableRingReset}},
                             "reload amdgpu with gpu_recovery=0 (README.txt, "
                             "\"Module-parameter tests\")"));
    // Record-only: the hung scheduler keeps the victim's queue and memory, and its
    // warnings are what this test records. ResetScope::None still forbids every
    // reset message, and crash markers can never be allowed.
    m_CheckSnapshotOnTearDown = false;
    AllowDmesg(".");

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);
    const unsigned int stallMs = StallLimitMs(Scheduler());
    // A bystander may be inside one operation (<= resetMs) and does one more.
    const unsigned int windowMs = 2 * resetMs + ChildWaitTimeoutMs();

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *bystander = SpawnChild([this, resetMs, cmdMs, stallMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ProgressPump pump(m_Node, resetMs);
        ASSERT_TRUE(pump.Start()) << "bystander";
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        const char *const windows[] = {"before the hang", "after the hang"};
        for (const char *when : windows) {
            char cmd = 0;
            const PumpWindow w = pump.PumpUntilCommand(peer, &cmd, cmdMs);
            ASSERT_EQ(CMD_CHECK, cmd) << "bystander: no 'c' from the parent within " << cmdMs
                                      << " ms (parent gone?)";
            AssertionResult progress = CheckWindow("bystander", when, w, stallMs);
            if (!progress)
                LOG() << progress.message() << " (recorded, not judged)" << std::endl;
            AssertionResult quiet = watch.ExpectNone(kCheckQuietMs);
            LOG() << "bystander " << when << ": "
                  << (quiet ? std::string("no HW exception event") : quiet.message())
                  << " (recorded, not judged)" << std::endl;
            ASSERT_TRUE(peer.Send(MSG_OK)) << "parent gone";
        }

        ASSERT_TRUE(ExpectCommand(peer, "bystander", CMD_DONE, cmdMs));
        LOG() << "bystander: destroying its queue returned " << pump.Destroy()
              << " (recorded, not judged)" << std::endl;
    });
    ASSERT_NOTNULL(bystander);
    DoneOnExit bystanderDone(bystander->peer);

    Child *victim = SpawnChild([this, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_HANG, cmdMs));
        HangResult hang = {};
        ASSERT_TRUE(HangByPreemptFail(m_Node, &hang));
        LOG() << "victim: destroying the hung queue returned " << hang.destroyStatus
              << " after " << hang.destroyMs << " ms (recorded, not judged)" << std::endl;
        AssertionResult quiet = watch.ExpectNone(kCheckQuietMs);
        LOG() << "victim: " << (quiet ? std::string("no HW exception event") : quiet.message())
              << " (recorded, not judged)" << std::endl;
        // Exits after the reply; the parent records when.
        ASSERT_TRUE(peer.Send(MSG_OK)) << "parent gone";
    });
    ASSERT_NOTNULL(victim);
    const pid_t victimPid = victim->pid;

    ASSERT_TRUE(AwaitByte(bystander->peer, "bystander", MSG_READY, ChildWaitTimeoutMs()));
    ASSERT_TRUE(AwaitByte(victim->peer, "victim", MSG_READY, ChildWaitTimeoutMs()));
    ASSERT_TRUE(Command(bystander->peer, "bystander", CMD_CHECK, windowMs));

    LOG() << "The victim hangs a queue" << std::endl;
    const HSAuint64 hangAt = NowMs();
    ASSERT_TRUE(Command(victim->peer, "victim", CMD_HANG, VictimTimeoutMs(resetMs)));
    LOG() << "victim answered " << NowMs() - hangAt << " ms after the hang command" << std::endl;

    // When the victim exits and its KFD process goes away: recorded only.
    HSAuint64 deadline = NowMs() + resetMs;
    while (ChildAlive(victimPid) && NowMs() < deadline)
        Delay(50);
    LOG() << "victim " << (ChildAlive(victimPid) ? "still running " : "exited ")
          << NowMs() - hangAt << " ms after the hang command (recorded, not judged)"
          << std::endl;
    EXPECT_TRUE(ReapChild(victim)) << "victim: see its failures above";

    const std::string procDir = "/sys/class/kfd/kfd/proc/" + std::to_string(victimPid);
    deadline = NowMs() + 10000;
    while (access(procDir.c_str(), F_OK) == 0 && NowMs() < deadline)
        Delay(50);
    LOG() << "victim's KFD process " << (access(procDir.c_str(), F_OK) == 0 ? "still listed "
                                                                              : "gone ")
          << NowMs() - hangAt << " ms after the hang command (recorded, not judged)"
          << std::endl;

    ASSERT_TRUE(Command(bystander->peer, "bystander", CMD_CHECK, windowMs));
    AssertionResult parentQuiet = parentWatch.ExpectNone(kCheckQuietMs);
    LOG() << "parent: "
          << (parentQuiet ? std::string("no HW exception event") : parentQuiet.message())
          << " (recorded, not judged)" << std::endl;
    bystanderDone.Disarm();
    ASSERT_TRUE(bystander->peer.Send(CMD_DONE)) << "bystander gone";
    EXPECT_TRUE(ReapChild(bystander)) << "bystander: see its failures above";

    // Whether a fresh process can still use the device: recorded only, so the
    // child reports through the channel and does not fail on it.
    Child *probe = SpawnChild([this](ResetPeer &peer) {
        AssertionResult usable = DeviceUsable(m_Node);
        if (!usable)
            LOG() << "probe: " << usable.message() << std::endl;
        peer.Send(usable ? MSG_OK : MSG_FAILED);
    });
    ASSERT_NOTNULL(probe);
    char c = 0;
    // DeviceUsable() waits up to 15 s for a queue and 10 s for the packet.
    const bool answered = probe->peer.Recv(&c, 25000 + ChildWaitTimeoutMs());
    LOG() << "Device after the hang: "
          << (!answered ? "no answer from the probe child" :
              c == MSG_OK ? "usable from a fresh process" : "not usable from a fresh process")
          << " (recorded, not judged)" << std::endl;
    AssertionResult probeOk = ReapChild(probe);
    LOG() << "probe child: " << (probeOk ? std::string("exited cleanly") : probeOk.message())
          << " (recorded, not judged)" << std::endl;

    // The kernel messages of this GPU so far, for the record; TearDown() still
    // checks every one of them for reset messages and crash markers.
    std::string line;
    for (unsigned int n = 0; n < 200 && WaitForDmesg(".", 0, &line); n++)
        LOG() << "kernel log: " << line << std::endl;

    TEST_END
}

/**
 * KFDResetTest.KnobRecoveryMode2FullReset_Reload
 *
 * amdgpu.gpu_recovery=4 asks for MODE2 when the GPU is recovered, on GFX 9.4.2
 * and later GFX9 parts (reset_method must stay -1: it overrides gpu_recovery).
 * A victim child keeps a working queue across a full reset forced through
 * amdgpu_gpu_recover, as SmokeGpuRecoverFullReset: the reset must succeed, both
 * the victim and the parent must get the HW exception, and the device must be
 * usable afterwards (ForceFullReset()). The MODE2 handler of these parts logs
 * only at debug level, so the test cannot require a MODE2 message; it requires
 * that no MODE1 reset was logged ("MODE1 reset", "GPU mode1 reset") and logs a
 * "MODE2 reset" line if amdgpu dynamic debug is on (README.txt).
 * Needs a module reload, so it is not in any profile; run it in its own
 * kfdtest invocation (README.txt, "Module-parameter tests").
 */
TEST_F(KFDResetTest, KnobRecoveryMode2FullReset_Reload) {
    TEST_START(TESTPROFILE_RUNALL);

    LOG() << "Knobs: " << KnobSummary() << std::endl;
    ASSERT_TRUE(RequireKnobs({{"gpu_recovery", KnobReq::Eq, 4},
                              {"reset_method", KnobReq::Eq, -1}},
                             "reload amdgpu with gpu_recovery=4 reset_method=-1 (README.txt, "
                             "\"Module-parameter tests\")"));
    const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);
    ASSERT_NOTNULL(props);
    const unsigned int major = props->EngineId.ui32.Major;
    const unsigned int minor = props->EngineId.ui32.Minor;
    const unsigned int stepping = props->EngineId.ui32.Stepping;
    // The kernel picks MODE2 for gpu_recovery 4/5 by MP1 version (13.0.6, 13.0.12,
    // 13.0.14; soc15_asic_reset_method()), which for current parts is the GFX 9.4.2
    // and later check below.
    ASSERT_TRUE(major == 9 && (minor > 4 || (minor == 4 && stepping >= 2)))
        << "reset lane misconfigured: gpu_recovery=4 selects MODE2 on GFX 9.4.2 and later "
           "GFX9 parts only (node " << m_Node << " is GFX " << major << "." << minor << "."
        << stepping << ")";
    ASSERT_TRUE(Require(NEED_GPU_RECOVERY));
    ExpectReset(ResetScope::Full);

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    // Same victim as the fixture's full-reset smoke tests: a working queue held
    // across the reset, and the HW exception it must get.
    Child *victim = SpawnChild([this](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());

        HsaMemoryBuffer destBuf(PAGE_SIZE, m_Node, false);
        PM4Queue queue;
        ASSERT_SUCCESS(queue.Create(m_Node));
        destBuf.Fill(0xFF);
        queue.PlaceAndSubmitPacket(PM4WriteDataPacket(destBuf.As<unsigned int*>(), 0, 0));
        queue.PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(queue.GetFamilyId(), true, 0, 0));
        ASSERT_TRUE(WaitOnValue(destBuf.As<unsigned int*>(), 0, 10000))
            << "victim queue does not work";
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        HwExceptionInfo info = {};
        EXPECT_TRUE(watch.Wait(ResetTimeoutMs(), &info));
        EXPECT_EQ(1u, info.memoryLost);
        EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause);

        ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_DONE, ResetTimeoutMs()));
        // The queue was reset; its destroy status is not judged.
        queue.Destroy();
    });
    ASSERT_NOTNULL(victim);
    ASSERT_TRUE(AwaitByte(victim->peer, "victim", MSG_READY, ChildWaitTimeoutMs()));

    HSAuint64 elapsedMs = 0;
    ASSERT_TRUE(ForceFullReset(FullResetMethod::GpuRecover, &elapsedMs));
    LOG() << "Full reset took " << elapsedMs << " ms" << std::endl;

    // Waiting on events is not GPU work, so the parent may do it after the reset.
    HwExceptionInfo info = {};
    EXPECT_TRUE(parentWatch.Wait(ResetTimeoutMs(), &info));

    ASSERT_TRUE(victim->peer.Send(CMD_DONE)) << "victim gone";
    EXPECT_TRUE(ReapChild(victim)) << "victim: see its failures above";

    std::string line;
    EXPECT_FALSE(WaitForDmesg("MODE1 reset|GPU mode1 reset", 0, &line))
        << "MODE1 reset although gpu_recovery=4 asks for MODE2: " << line;
    if (WaitForDmesg("MODE2 reset", 0, &line))
        LOG() << "MODE2 message: " << line << std::endl;
    else
        LOG() << "No MODE2 message: the MODE2 handler logs at debug level (enable amdgpu "
                 "dynamic debug to see it, README.txt)" << std::endl;
    // ForceFullReset() already checked the device from a fresh child; the parent
    // does no GPU work after the reset.

    TEST_END
}

/**
 * KFDResetTest.KnobRingResetOffFullReset_HwsOnly_Reload
 *
 * With bit 0x40 of amdgpu.debug_mask set, queue (ring) reset is disabled, so a
 * hung queue on a part that supports per-queue reset must make the driver reset
 * the whole GPU instead. A victim child hangs a queue (HangByPreemptFail()); the
 * driver's full reset must succeed ("GPU reset(N) succeeded"), the victim must
 * get a GPU_HANG event with MemoryLost set, the parent (no queues) must get the
 * event too, and no per-queue reset may be logged ("Queues reset on process" is
 * printed only on the per-queue path). The device is then checked from a fresh
 * child.
 * The fixture's "the parent went through a full reset" state is private and set
 * only by ForceFullReset(), so this driver-triggered reset does not set it. The
 * test copes: the parent does no GPU work after the reset, checks the device
 * only through RunInChild(), and the test runs alone (FullReset and _Reload in
 * its name). Fixture follow-up once the KFDResetTest fixture is merged: a way to
 * mark a driver-triggered full reset, so later tests in the process refuse to run
 * as they do after ForceFullReset().
 * Needs amdgpu loaded with debug_mask=0x40, so it is not in any profile (README.txt,
 * "Module-parameter tests"). HWS only, as the hang path it relies on.
 */
TEST_F(KFDResetTest, KnobRingResetOffFullReset_HwsOnly_Reload) {
    TEST_START(TESTPROFILE_RUNALL);

    LOG() << "Knobs: " << KnobSummary() << std::endl;
    ASSERT_TRUE(Require(NEED_HWS | NEED_GPU_RECOVERY));
    ASSERT_TRUE(RequireKnobs({{"debug_mask", KnobReq::AllSet, kDebugMaskDisableRingReset}},
                             "reload amdgpu with debug_mask=0x40 (README.txt, "
                             "\"Module-parameter tests\")"));
    // Without the capability a hang resets the GPU anyway, and debug_mask would
    // not be what made the difference.
    const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);
    ASSERT_NOTNULL(props);
    ASSERT_TRUE(props->Capability.ui32.PerQueueResetSupported)
        << "reset lane misconfigured: node " << m_Node << " does not support per-queue "
           "reset (capability not set; firmware too old?), so disabling it proves nothing";
    ExpectReset(ResetScope::Full);

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int victimMs = VictimTimeoutMs(resetMs);
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *victim = SpawnChild([this, resetMs, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_HANG, cmdMs));
        HangResult hang = {};
        AssertionResult hung = HangByPreemptFail(m_Node, &hang);
        EXPECT_TRUE(hung);
        HwExceptionInfo info = {};
        AssertionResult got = hung ? watch.Wait(resetMs, &info) : hung;
        EXPECT_TRUE(got) << "victim: full reset event";
        EXPECT_EQ(1u, info.memoryLost);
        EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause);
        const bool ok = hung && got && info.memoryLost == 1 &&
                        info.resetCause == HSA_EVENTID_HW_EXCEPTION_GPU_HANG;
        ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_DONE, cmdMs));
    });
    ASSERT_NOTNULL(victim);
    ASSERT_TRUE(AwaitByte(victim->peer, "victim", MSG_READY, ChildWaitTimeoutMs()));

    LOG() << "The victim hangs a queue" << std::endl;
    const HSAuint64 hangAt = NowMs();
    ASSERT_TRUE(victim->peer.Send(CMD_HANG)) << "victim gone";

    std::string line;
    ASSERT_TRUE(WaitForDmesg("GPU reset\\(\\d+\\) succeeded", victimMs, &line))
        << "no successful full reset after the hang";
    LOG() << "Full reset " << NowMs() - hangAt << " ms after the hang command: " << line
          << std::endl;
    // Waiting on events is not GPU work, so the parent may do it after the reset.
    HwExceptionInfo info = {};
    EXPECT_TRUE(parentWatch.Wait(resetMs, &info)) << "parent: full reset event";
    ASSERT_TRUE(AwaitReply(victim->peer, "victim", CMD_HANG, victimMs));

    EXPECT_FALSE(WaitForDmesg("Queues reset on process", 0, &line))
        << "per-queue reset although debug_mask disables it: " << line;

    ASSERT_TRUE(victim->peer.Send(CMD_DONE)) << "victim gone";
    EXPECT_TRUE(ReapChild(victim)) << "victim: see its failures above";

    // The parent crossed the reset: check the device from a fresh child only.
    ASSERT_TRUE(RunInChild([this](ResetPeer&) {
        EXPECT_TRUE(DeviceUsable(m_Node));
    })) << "device not usable after the full reset";

    TEST_END
}
