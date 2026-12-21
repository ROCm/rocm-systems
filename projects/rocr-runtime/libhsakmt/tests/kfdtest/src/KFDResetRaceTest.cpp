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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "PM4Packet.hpp"
#include "PM4Queue.hpp"
#include "SDMAPacket.hpp"
#include "SDMAQueue.hpp"
#include "kfd_ioctl.h"  // KFD_HW_EXCEPTION_WHOLE_GPU_RESET

/*
 * Reset races (reset lane, see KFDResetTest.hpp and README.txt).
 *
 * A queue that is being reset can race with another path that takes the queue
 * manager lock: destroying the queue, or evicting the process. Both are run here
 * against a queue that hangs (preemption fails), with a bystander process that must
 * not be affected. Each test runs on its own children; the parent owns no queue.
 *   RaceDestroy   a thread evicts the process in a loop (mprotect of a registered SVM
 *                 range with GPU_ALWAYS_MAPPED; each CPU invalidation evicts the
 *                 process's queues synchronously) while the victim
 *                 destroys its hung queue. Either path may be the one that resets the
 *                 queue; a random lead decides which starts first. The queue must be
 *                 reset exactly once, the destroy must return success and free it,
 *                 the process must be restored, the reset queue must never run, and
 *                 the other queue of the victim must keep working.
 *   RaceEvict     the victim evicts its own process (same mprotect trigger) while its
 *                 queue hangs, so the eviction is what resets the queue. Strict and
 *                 expected to fail on kernels where restoring the process maps the
 *                 reset queue again (restore_process_queues_cpsch() treats it as
 *                 active); that failure is the finding, so the check is never weakened.
 *   RaceDestroyDuringFullReset
 *                 the victim destroys its hung queue and a healthy one while the
 *                 parent resets the whole GPU. The destroys may return success or
 *                 -EIO (a queue freed with an error is accepted only here), every
 *                 process gets the full-reset event, and no queue survives. One
 *                 iteration per invocation (a full reset ends the parent's use of
 *                 the device, see README.txt). Not in any profile (FullReset).
 * The _NoCwsr variants hang the queue with an endless kernel instead of a bad packet
 * (needs cwsr_enable=0). They are built but only the plain variants are validated.
 *
 * Iterations: RaceDestroy and RaceEvict repeat KFDTEST_RESET_RACE_ITERATIONS times
 * (default 20, 1..10000; anything else fails) with a fresh victim each time, since KFD
 * never clears a process's reset state. A jitter (0..50 ms) and the lead of
 * RaceDestroy are drawn from a generator seeded by KFDTEST_RESET_RACE_SEED (decimal,
 * 0..4294967295, default taken from the clock). The seed is always logged; run again
 * with the same value (same build) to replay the sequence of delays. The race itself
 * is not deterministic.
 *
 * Every destroy, mprotect and eviction-loop call is measured against OpLimitMs(), a
 * deadlock guard sized for two preemption timeouts in a row; the worst case is logged
 * per iteration and per test.
 *
 * Each test forks a bystander (PM4 and SDMA progress loops) and, per iteration, a
 * victim. The parent drives them over ResetPeer with one-byte commands:
 *   parent -> child  'g'  go: hang the queue and run the race (victim)
 *                    'c'  end the current window: no reset event since the last check,
 *                         copies verified, progress loops kept completing (bystander)
 *                    'w'  a full reset is about to start; stop the loops (bystander)
 *                    'p'  the full reset is over; check the state it left
 *                    'd'  clean up and exit
 *   child -> parent  'r'  ready; 'k' command handled and checks passed;
 *                    'f' command handled but a check failed (see the child's log)
 * Children report pass/fail through their exit status; 'k'/'f' only make the log
 * readable. A child that sees EOF (the parent failed and TearDown() closed the
 * channel) or times out waiting for a command fails and exits.
 *
 * Limitations: HW exception events auto-reset, so signals that arrive before a Wait()
 * coalesce; "exactly one event" is a Wait() followed by kQuietMs without another.
 * Whether a destroy or an eviction ran first is decided by the kernel's lock order,
 * not by the test; the logged timestamps (monotonic, comparable with dmesg) show
 * what happened. The full-reset test aims the destroys at the reset from the time a
 * snapshot takes (an approximate window); a hook in ForceFullReset() that signals the
 * moment the reset starts would make it exact (follow-up, fixture change).
 * Helpers shared with KFDResetScopeTest.cpp are copied here for now; a common
 * KFDResetUtil is a follow-up once the reset-lane PRs have merged.
 */

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

namespace {

// Commands, parent -> child.
const char CMD_GO = 'g';
const char CMD_CHECK = 'c';
const char CMD_WATCH = 'w';
const char CMD_PROBE = 'p';
const char CMD_DONE = 'd';
// Replies, child -> parent.
const char MSG_READY = 'r';
const char MSG_OK = 'k';
const char MSG_FAILED = 'f';

// Quiet time after a reset event before "exactly one event" is accepted.
const unsigned int kQuietMs = 2000;
// Poll time of a window check; events latch, so this only needs to look.
const unsigned int kCheckQuietMs = 100;
// Dwords copied by each SDMA operation of a progress loop.
const unsigned int kSdmaWords = 64;
// How long a reset queue is watched for work it must never do. A working queue
// completes a write in well under a millisecond, and KFD's restore worker runs within
// 100 ms of an eviction, so a queue that was going to run would do so long before this.
const unsigned int kNoRunMs = 3000;
// How long a healthy queue may take to complete a write after an eviction: the process
// is restored by workers (the SVM restore is queued about 1 ms after an eviction, KFD's
// process restore runs after 100 ms), so this is only a guard.
const unsigned int kRestoreMs = 10000;
// How long a plain queue operation (WRITE_DATA + RELEASE_MEM) may take on a healthy queue.
const unsigned int kWorkMs = 10000;
// How long active CP HQDs may take to settle to an expected count after a queue is
// destroyed or reset.
const unsigned int kSettleMs = 5000;
// Words of the victim's host buffer: ring re-run marker, sentinel behind the bad packet,
// late submission, and a scratch word for the healthy queue where there is no evictable range.
const unsigned int kWordMarker = 0;
const unsigned int kWordSentinel = 1;
const unsigned int kWordLate = 2;
const unsigned int kWordOk = 3;
// Values written to them.
const unsigned int kMarkerValue = 0x4d41524b;    // "MARK"
const unsigned int kSentinelValue = 0x53454e54;  // "SENT"
const unsigned int kLateValue = 0x4c415445;      // "LATE"
// Iteration count limits of KFDTEST_RESET_RACE_ITERATIONS.
const unsigned int kDefaultIterations = 20;
const unsigned int kMinIterations = 1;
const unsigned int kMaxIterations = 10000;
// Jitter drawn per iteration, in milliseconds (0..kMaxJitterMs).
const unsigned int kMaxJitterMs = 50;
// A full-reset victim waits (offset byte * this) after the parent's go before it destroys.
const unsigned int kOffsetUnitMs = 10;

// CLOCK_MONOTONIC in microseconds; comparable with dmesg timestamps.
HSAuint64 MonoUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// @us as "seconds.microseconds".
std::string MonoStr(HSAuint64 us) {
    char buf[48];

    snprintf(buf, sizeof(buf), "%llu.%06llu", (unsigned long long)(us / 1000000),
             (unsigned long long)(us % 1000000));
    return buf;
}

/* ---- timeouts ------------------------------------------------------------ */

// Longest one destroy, mprotect or eviction-loop call may take. Destroying or evicting
// a hung queue waits for one preemption timeout; a path that waits behind the other one
// (or twice) can take a second, so two timeouts in a row are tolerated, plus slack.
// A guard against a deadlock between the paths, not a performance limit.
unsigned int OpLimitMs(unsigned int preemptMs) {
    return 2 * preemptMs + 10000;
}

// Everything one victim does in an iteration, as a deadlock guard for the parent's
// wait on its reply: setup is bounded by ChildWaitTimeoutMs() and not counted here; then
// up to six timed operations (two mprotects, a probe eviction and destroys), the reset
// event wait, the restore waits, the no-run window and the quiet periods.
unsigned int VictimTimeoutMs(unsigned int resetMs, unsigned int opMs) {
    return 6 * opMs + 2 * resetMs + 3 * kRestoreMs + 4 * kQuietMs + kNoRunMs + 30000;
}

// How long a child waits for its next command: the parent's longest wait on other
// children plus a reap. A failing parent releases children with EOF first.
unsigned int CommandTimeoutMs(unsigned int resetMs, unsigned int opMs) {
    return 2 * VictimTimeoutMs(resetMs, opMs) + 3 * ChildWaitTimeoutMs();
}

// How long a child of the full-reset test waits for the command that follows the
// reset: the parent's reset (bounded by @resetMs, then a device check in a fresh child
// that has the fixture's reap deadline) plus the other child's checks.
unsigned int FullResetCommandTimeoutMs(unsigned int resetMs) {
    return 3 * resetMs + 4 * ChildWaitTimeoutMs() + 30000;
}

/* ---- control channel ---------------------------------------------------- */

// Parent: wait for @who's ready byte.
AssertionResult AwaitReady(ResetPeer &peer, const char *who, unsigned int timeoutMs) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << " was not ready within " << timeoutMs
                                  << " ms (timeout or the child died)";
    if (c != MSG_READY)
        return AssertionFailure() << who << " sent '" << c << "' instead of ready";
    return AssertionSuccess();
}

// Parent: wait for @who's 'k'/'f' reply to @cmd. An 'f' is logged and, with @failed, also
// reported to the caller (set true): the child's exit status carries the failure too, but a
// parent that drives a loop must stop at once instead of at the reap.
AssertionResult AwaitReply(ResetPeer &peer, const char *who, char cmd, unsigned int timeoutMs,
                           bool *failed = nullptr) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << " did not answer command '" << cmd << "' within "
                                  << timeoutMs << " ms (timeout or the child died)";
    if (c == MSG_FAILED) {
        LOG() << who << " reported a failed check for '" << cmd << "' (see its log)"
              << std::endl;
        if (failed)
            *failed = true;
        return AssertionSuccess();
    }
    if (c != MSG_OK)
        return AssertionFailure() << who << " answered command '" << cmd << "' with '" << c << "'";
    return AssertionSuccess();
}

// Parent: send @cmd to @who and wait for its reply (see AwaitReply()).
AssertionResult Command(ResetPeer &peer, const char *who, char cmd, unsigned int timeoutMs,
                        bool *failed = nullptr) {
    if (!peer.Send(cmd))
        return AssertionFailure() << who << " is gone: cannot send command '" << cmd << "'";
    return AwaitReply(peer, who, cmd, timeoutMs, failed);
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

// Exactly one HW exception event within @timeoutMs, with MemoryLost set; nothing
// more for kQuietMs. For a per-queue reset only (@node >= 0); also checks NodeId and
// a GPU_HANG cause. A full reset signals once per node of the reset domain: use
// ExpectFullReset(). @node -1 skips the NodeId/cause checks.
AssertionResult ExpectOneReset(HwExceptionWatcher &watch, unsigned int timeoutMs, int node) {
    HwExceptionInfo info = {};
    AssertionResult got = watch.Wait(timeoutMs, &info);

    if (!got)
        return got;
    if (info.memoryLost != 1)
        return AssertionFailure() << "MemoryLost is " << info.memoryLost << ", expected 1";
    if (node >= 0 && info.nodeId != (HSAuint32)node)
        return AssertionFailure() << "event is for node " << info.nodeId << ", expected " << node;
    if (node >= 0 && info.resetCause != HSA_EVENTID_HW_EXCEPTION_GPU_HANG)
        return AssertionFailure() << "reset cause is " << info.resetCause << ", expected GPU_HANG";

    AssertionResult more = watch.ExpectNone(kQuietMs);

    if (!more)
        return AssertionFailure() << "more than one reset event: " << more.message();
    return AssertionSuccess();
}

// Number of KFD GPU nodes a full reset of @node signals: the nodes of the same
// physical device plus, on an XGMI hive (HiveID != 0), every GPU node of that hive.
// amdgpu resets the whole hive and KFD signals each process once per node it
// resets, so a process holding a queue on @node can see up to this many events for
// one full reset. Partitions do not share LocationId (KFD ORs the partition's
// node_id into it when a device has several nodes), but a multi-partition device
// gets a non-zero HiveID equal to its PCI id, so partitions are counted through the
// HiveID clause; the same-domain+LocationId clause only matches @node itself there.
// On an XGMI hive with amdgpu.use_xgmi_p2p=0 the GPUs report HiveID 0 while the
// whole hive is still reset, so N is undercounted and more events than N can occur.
// Logs how it got there.
unsigned int ResetDomainNodes(const HsaNodeInfo &info, unsigned int node) {
    const HsaNodeProperties *self = info.GetNodeProperties(node);
    unsigned int n = 0;

    if (!self)
        return 1;
    for (int gpu : info.GetNodesWithGPU()) {
        const HsaNodeProperties *p = info.GetNodeProperties(gpu);

        if (!p)
            continue;
        const bool sameDevice = p->Domain == self->Domain && p->LocationId == self->LocationId;
        const bool sameHive = self->HiveID != 0 && p->HiveID == self->HiveID;

        if (sameDevice || sameHive)
            n++;
    }
    if (n == 0)
        n = 1;  // @node itself
    LOG() << "Reset domain of node " << node << ": " << n << " KFD node(s) (same PCI domain+"
          << "LocationId, i.e. @node itself on a partitioned device, plus all GPU nodes "
          << "(partitions included) of HiveID 0x" << std::hex << self->HiveID
          << std::dec << " if non-zero)" << std::endl;
    return n;
}

// Payload of every event of a full reset, whichever node of the reset domain it names
// (NodeId is not checked: on a hive it can name another GPU): a whole-GPU reset
// (ResetType KFD_HW_EXCEPTION_WHOLE_GPU_RESET, kfd_ioctl.h) caused by a hang, with
// memory lost. @n numbers the event in the message. KFD reports ResetType 0 for every
// reset event today (hw_exception_data is zeroed in kfd_signal_reset_event), so the
// ResetType check pins the uAPI value but cannot tell a per-queue event apart.
AssertionResult CheckFullResetPayload(const HwExceptionInfo &info, unsigned int n) {
    if (info.resetCause != HSA_EVENTID_HW_EXCEPTION_GPU_HANG)
        return AssertionFailure() << "event " << n << ": ResetCause " << info.resetCause
                                  << ", expected GPU_HANG ("
                                  << HSA_EVENTID_HW_EXCEPTION_GPU_HANG << ")";
    if (info.resetType != KFD_HW_EXCEPTION_WHOLE_GPU_RESET)
        return AssertionFailure() << "event " << n << ": ResetType " << info.resetType
                                  << ", expected a whole-GPU reset ("
                                  << KFD_HW_EXCEPTION_WHOLE_GPU_RESET << ")";
    if (info.memoryLost != 1)
        return AssertionFailure() << "event " << n << ": MemoryLost " << info.memoryLost
                                  << ", expected 1";
    return AssertionSuccess();
}

// A full reset signals a process once per KFD node in the reset domain (@nodes, see
// ResetDomainNodes()). Wait for the first event, then count further events until
// kQuietMs pass without one. @nodes == 1: exactly one event. Otherwise 1..@nodes
// events are accepted; events auto-reset and may coalesce, and a coalesced event
// carries the payload of its last signal. Every event received, the first and each
// drained one, must have the full-reset payload (CheckFullResetPayload()).
AssertionResult ExpectFullReset(HwExceptionWatcher &watch, unsigned int timeoutMs,
                                unsigned int nodes) {
    HwExceptionInfo info = {};
    AssertionResult got = watch.Wait(timeoutMs, &info);

    if (!got)
        return got;

    std::string badPayload;
    AssertionResult first = CheckFullResetPayload(info, 1);
    if (!first)
        badPayload = first.message();

    unsigned int events = 1;

    // Drain with Wait(), not ExpectNone(), so each further event's payload is checked
    // too. The bound only stops a runaway storm; anything over @nodes fails below.
    while (events <= nodes) {
        HwExceptionInfo more = {};

        if (!watch.Wait(kQuietMs, &more))
            break;  // kQuietMs without an event (a failed wait is caught below)
        events++;
        if (badPayload.empty()) {
            AssertionResult p = CheckFullResetPayload(more, events);
            if (!p)
                badPayload = p.message();
        }
    }
    LOG() << "Full reset: " << events << " event(s) for " << nodes << " node(s) in the reset domain"
          << std::endl;
    if (events > nodes)
        return AssertionFailure() << events << " reset events (more than " << nodes
                                  << " KFD node(s) in the reset domain; a second GPU reset may "
                                     "have followed: a destroy whose preemption wait was cut "
                                     "short by the reset may have called kfd_hws_hang())";
    if (!badPayload.empty())
        return AssertionFailure() << "full reset event payload: " << badPayload;
    // Wait() fails alike on a timeout and on a failed wait; ExpectNone() tells them apart.
    AssertionResult ended = watch.ExpectNone(0);
    if (!ended)
        return AssertionFailure() << "after " << events << " reset event(s): " << ended.message();
    return AssertionSuccess();
}

/* ---- progress workload -------------------------------------------------- */

// Place @p from the calling thread; *ok is false if this placement hit a fatal
// assertion. ASSERT_NO_FATAL_FAILURE watches the current thread only, unlike
// Test::HasFatalFailure(), which reads the shared result list without a lock.
void PlaceOn(BaseQueue &q, const BasePacket &p, bool submit, bool *ok) {
    *ok = false;
    if (submit) {
        ASSERT_NO_FATAL_FAILURE(q.PlaceAndSubmitPacket(p));
    } else {
        ASSERT_NO_FATAL_FAILURE(q.PlacePacket(p));
    }
    *ok = true;
}

// Progress of a ProgressLoop between two TakeWindow() calls.
struct ProgressWindow {
    HSAuint64 completions;    // operations completed and verified
    HSAuint64 maxStallMs;     // longest time without a completion, including one still open
    HSAuint64 maxStallEndUs;  // MonoUs() when that stall ended (or the window closed)
    bool failed;              // an operation timed out or returned wrong data; loop stopped
    std::string why;
};

// A queue that can drop its ring buffer after the kernel freed it although the destroy
// failed, so ~BaseQueue does not destroy it again (see the RaceQueue comment).
template <class Q>
class ForgettableQueue : public Q {
 public:
    void Forget() {
        delete this->m_QueueBuf;
        this->m_QueueBuf = NULL;
    }
};

/*
 * Keeps one queue of the calling process busy from a thread and records how
 * long it ever goes without completing work. Each operation carries a new
 * sequence number and the CPU waits for it:
 *   PM4:  WRITE_DATA of the number, then RELEASE_MEM so it reaches memory.
 *   SDMA: COPY of a buffer filled with the number, then FENCE with the number;
 *         the copy is verified.
 * The thread makes no KFD ioctls (ring writes and doorbells only) and does not log.
 * Packets are placed with the queue's normal PlacePacket()/PlaceAndSubmitPacket();
 * assertions inside them are recorded under gtest's own lock (thread-safe build).
 * The loop detects them per thread with ASSERT_NO_FATAL_FAILURE (PlaceOn()) and
 * never calls Test::HasFatalFailure() off the main thread: that reads the shared
 * result list without a lock and is test-wide. Create in a child only.
 */
class ProgressLoop {
 public:
    enum Engine { PM4, SDMA };

    ProgressLoop(unsigned int node, Engine engine, unsigned int opTimeoutMs)
        : m_Node(node), m_Engine(engine), m_OpTimeoutMs(opTimeoutMs), m_Stop(false),
          m_LastUs(0), m_MaxGapUs(0), m_MaxGapEndUs(0), m_Completions(0), m_Failed(false) {}
    // Stop(); the queue is destroyed before its buffers (member order).
    ~ProgressLoop() { Stop(); }

    // Create the queue and buffers, start the thread, wait <= 10 s for a first completion.
    AssertionResult Start();
    // Progress since the previous call (or Start()); starts a new window. Call
    // before Stop() for a meaningful last window.
    ProgressWindow TakeWindow();
    // Wait until an operation completes after @sinceUs, the loop fails, or the
    // open stall exceeds @limitMs; TakeWindow() then reports which. Only for a
    // running loop: after Stop() it would wait for the limit and then report a stall.
    void AwaitProgressAfter(HSAuint64 sinceUs, unsigned int limitMs) {
        for (;;) {
            {
                std::lock_guard<std::mutex> g(m_Lock);
                if (m_Failed || m_LastUs >= sinceUs ||
                    MonoUs() - m_LastUs > (HSAuint64)limitMs * 1000)
                    return;
            }
            Delay(10);
        }
    }
    // Stop and join the thread; idempotent, bounded by one 100 ms wait slice.
    void Stop();
    // Destroy the queue; call after Stop().
    HSAKMT_STATUS DestroyQueue() { return m_Queue ? m_Queue->Destroy() : HSAKMT_STATUS_SUCCESS; }
    // Drop the queue's ring buffer so the destructor does not destroy it again; only
    // after kfd/mqds showed that the kernel freed the queue although DestroyQueue() failed.
    void Forget() {
        if (m_Forget)
            m_Forget();
    }
    const char *Name() const { return m_Engine == PM4 ? "PM4" : "SDMA"; }

    ProgressLoop(const ProgressLoop&) = delete;
    ProgressLoop& operator=(const ProgressLoop&) = delete;

 private:
    void Run();
    bool DoOp(unsigned int seq, std::string *why);
    // WaitOnValue() in 100 ms slices: false on Stop() or after the op timeout.
    bool WaitValue(const volatile unsigned int *p, unsigned int v);

    const unsigned int m_Node;
    const Engine m_Engine;
    const unsigned int m_OpTimeoutMs;
    // Buffers before the queue: members are destroyed in reverse order, so the
    // queue goes away before the memory it writes.
    std::unique_ptr<HsaMemoryBuffer> m_Src;    // SDMA source
    std::unique_ptr<HsaMemoryBuffer> m_Dst;    // PM4 target / SDMA destination
    std::unique_ptr<HsaMemoryBuffer> m_Fence;  // SDMA fence
    std::unique_ptr<BaseQueue> m_Queue;
    std::function<void()> m_Forget;  // drops m_Queue's ring buffer (see ForgettableQueue)
    std::atomic<bool> m_Stop;
    std::thread m_Thread;
    std::mutex m_Lock;  // guards the fields below
    HSAuint64 m_LastUs, m_MaxGapUs, m_MaxGapEndUs, m_Completions;
    bool m_Failed;
    std::string m_Why;
};

AssertionResult ProgressLoop::Start() {
    if (m_Engine == PM4) {
        ForgettableQueue<PM4Queue> *q = new ForgettableQueue<PM4Queue>();

        m_Queue.reset(q);
        m_Forget = [q]() { q->Forget(); };
    } else {
        ForgettableQueue<SDMAQueue> *q = new ForgettableQueue<SDMAQueue>();

        m_Queue.reset(q);
        m_Forget = [q]() { q->Forget(); };
    }

    HSAKMT_STATUS st = m_Queue->Create(m_Node);

    if (st != HSAKMT_STATUS_SUCCESS) {
        m_Queue.reset();
        m_Forget = nullptr;
        return AssertionFailure() << "creating the " << Name() << " queue failed, status " << st;
    }

    m_Dst.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true));
    if (m_Engine == SDMA) {
        m_Src.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true));
        m_Fence.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true));
    }

    m_LastUs = MonoUs();
    m_Thread = std::thread(&ProgressLoop::Run, this);

    const HSAuint64 deadline = MonoUs() + 10000000;

    for (;;) {
        {
            std::lock_guard<std::mutex> g(m_Lock);

            if (m_Failed)
                return AssertionFailure() << Name() << " loop failed: " << m_Why;
            if (m_Completions > 0)
                return AssertionSuccess();
        }
        if (MonoUs() >= deadline)
            return AssertionFailure() << Name() << " queue completed no work within 10 s";
        Delay(10);
    }
}

ProgressWindow ProgressLoop::TakeWindow() {
    std::lock_guard<std::mutex> g(m_Lock);
    const HSAuint64 now = MonoUs();
    ProgressWindow w;

    w.completions = m_Completions;
    w.maxStallEndUs = m_MaxGapEndUs;
    HSAuint64 gap = m_MaxGapUs;
    // A stall that is still open counts, ending now.
    if (!m_Failed && now - m_LastUs > gap) {
        gap = now - m_LastUs;
        w.maxStallEndUs = now;
    }
    w.maxStallMs = gap / 1000;
    w.failed = m_Failed;
    w.why = m_Why;

    // m_LastUs is kept: a stall spanning the window boundary is counted again in
    // the next window, which errs on the strict side.
    m_Completions = 0;
    m_MaxGapUs = 0;
    m_MaxGapEndUs = 0;
    return w;
}

void ProgressLoop::Stop() {
    m_Stop = true;
    if (m_Thread.joinable())
        m_Thread.join();
}

bool ProgressLoop::WaitValue(const volatile unsigned int *p, unsigned int v) {
    const HSAuint64 deadline = MonoUs() + (HSAuint64)m_OpTimeoutMs * 1000;

    while (!WaitOnValue(p, v, 100))
        if (m_Stop || MonoUs() >= deadline)
            return false;
    return true;
}

bool ProgressLoop::DoOp(unsigned int seq, std::string *why) {
    const unsigned int fam = m_Queue->GetFamilyId();

    if (m_Engine == PM4) {
        unsigned int *dst = m_Dst->As<unsigned int*>();

        bool ok;

        PlaceOn(*m_Queue, PM4WriteDataPacket(dst, seq), true, &ok);
        if (!ok) {
            *why = "placing the WRITE_DATA packet failed";
            return false;
        }
        PlaceOn(*m_Queue, PM4ReleaseMemoryPacket(fam, true, 0, 0), true, &ok);
        if (!ok) {
            *why = "placing the RELEASE_MEM packet failed";
            return false;
        }
        if (!WaitValue(dst, seq)) {
            *why = "no completion within the operation timeout";
            return false;
        }
        return true;
    }

    volatile unsigned int *src = m_Src->As<volatile unsigned int*>();
    volatile unsigned int *dst = m_Dst->As<volatile unsigned int*>();
    volatile unsigned int *fence = m_Fence->As<volatile unsigned int*>();

    for (unsigned int i = 0; i < kSdmaWords; i++)
        src[i] = seq;
    bool ok;

    PlaceOn(*m_Queue, SDMACopyDataPacket(fam, (void*)dst, (void*)src, kSdmaWords * 4), false, &ok);
    if (!ok) {
        *why = "placing the SDMA copy packet failed";
        return false;
    }
    PlaceOn(*m_Queue, SDMAFencePacket(fam, (void*)fence, seq), true, &ok);
    if (!ok) {
        *why = "placing the SDMA fence packet failed";
        return false;
    }
    if (!WaitValue(fence, seq)) {
        *why = "no completion within the operation timeout";
        return false;
    }
    for (unsigned int i = 0; i < kSdmaWords; i++) {
        if (dst[i] != seq) {
            *why = "copy of word " + std::to_string(i) + " is " + std::to_string(dst[i]) +
                   ", expected " + std::to_string(seq);
            return false;
        }
    }
    return true;
}

void ProgressLoop::Run() {
    for (unsigned int seq = 1; !m_Stop; seq++) {
        std::string why;

        if (!DoOp(seq, &why)) {
            if (m_Stop)  // interrupted by Stop()
                break;
            std::lock_guard<std::mutex> g(m_Lock);
            m_Failed = true;
            m_Why = why;
            break;
        }

        const HSAuint64 now = MonoUs();
        std::lock_guard<std::mutex> g(m_Lock);
        const HSAuint64 gap = now - m_LastUs;

        if (gap > m_MaxGapUs) {
            m_MaxGapUs = gap;
            m_MaxGapEndUs = now;
        }
        m_LastUs = now;
        m_Completions++;
    }
}

// Stall limit of a bystander on a non-HWS scheduler (MES): 2 s.
const unsigned int kSpecStallMs = 2000;
// Margin added to the preemption timeout on HWS.
const unsigned int kHwsMarginMs = 2000;
// amdgpu.queue_preemption_timeout_ms default (KFD's), used if the parameter is unreadable.
const unsigned int kDefaultPreemptionMs = 9000;

// Read amdgpu.queue_preemption_timeout_ms; false if unreadable or not positive.
bool ReadPreemptionTimeoutMs(unsigned int *ms) {
    FILE *f = fopen("/sys/module/amdgpu/parameters/queue_preemption_timeout_ms", "r");
    long long v = 0;
    bool ok = false;

    if (f) {
        ok = fscanf(f, "%lld", &v) == 1 && v > 0;
        fclose(f);
    }
    if (ok)
        *ms = (unsigned int)v;
    return ok;
}

// Close @loop's window, log it, and fail unless it kept completing work with no
// stall over @limitMs. Liveness is required at each window close: first wait for a
// completion after now (or for the open stall to exceed @limitMs), so a loop that
// wedged during the window fails here instead of passing on earlier completions.
// @loop must be running (not Stop()ped).
AssertionResult CheckProgress(const char *who, int step, ProgressLoop &loop,
                              unsigned int limitMs) {
    loop.AwaitProgressAfter(MonoUs(), limitMs);
    const ProgressWindow w = loop.TakeWindow();

    LOG() << who << " step " << step << " " << loop.Name() << ": " << w.completions
          << " ops, max stall " << w.maxStallMs << " ms ending at " << MonoStr(w.maxStallEndUs)
          << " (monotonic, compare with dmesg)" << std::endl;

    if (w.failed)
        return AssertionFailure() << who << " " << loop.Name() << " loop failed: " << w.why;
    if (w.completions == 0)
        return AssertionFailure() << who << " " << loop.Name() << " queue completed no work";
    if (w.maxStallMs > limitMs) {
        LOG() << who << " step " << step << " " << loop.Name() << ": cause, on HWS: destroying "
              << "a hung queue unmaps every process's queues (destroy_queue_cpsch -> "
              << "unmap_queues_cpsch(FILTER_DYNAMIC_QUEUES)) and the preemption waits up to "
              << "amdgpu.queue_preemption_timeout_ms for the hung queue" << std::endl;
        return AssertionFailure()
               << who << " step " << step << " " << loop.Name() << ": no progress for "
               << w.maxStallMs << " ms (limit " << limitMs << " ms) ending at "
               << MonoStr(w.maxStallEndUs);
    }
    return AssertionSuccess();
}

// A bystander's window: no reset event, and both loops kept completing work with
// no stall over @limitMs. EXPECTs each part so all are reported; returns true if
// all passed.
bool BystanderCheck(const char *who, int step, HwExceptionWatcher &watch,
                    ProgressLoop &pm4, ProgressLoop &sdma, unsigned int limitMs) {
    AssertionResult quiet = watch.ExpectNone(kCheckQuietMs);
    EXPECT_TRUE(quiet) << who << " step " << step
                       << ": got a reset event although none of its queues was reset";
    AssertionResult p = CheckProgress(who, step, pm4, limitMs);
    EXPECT_TRUE(p);
    AssertionResult s = CheckProgress(who, step, sdma, limitMs);
    EXPECT_TRUE(s);
    return quiet && p && s;
}

/* ---- configuration -------------------------------------------------------- */

// Number of iterations from KFDTEST_RESET_RACE_ITERATIONS: unset means
// kDefaultIterations; anything but a plain decimal number from kMinIterations to
// kMaxIterations fails. *set tells whether the variable was present.
AssertionResult RaceIterationsFromEnv(unsigned int *iterations, bool *set) {
    const char *env = getenv("KFDTEST_RESET_RACE_ITERATIONS");

    *iterations = kDefaultIterations;
    *set = env != nullptr;
    if (!env)
        return AssertionSuccess();

    const std::string s(env);
    if (s.empty() || s.size() > 6 || s.find_first_not_of("0123456789") != std::string::npos)
        return AssertionFailure() << "KFDTEST_RESET_RACE_ITERATIONS=\"" << s << "\" is not a "
                                  << "number of iterations (a decimal number from "
                                  << kMinIterations << " to " << kMaxIterations << ")";
    const unsigned long v = strtoul(s.c_str(), nullptr, 10);
    if (v < kMinIterations || v > kMaxIterations)
        return AssertionFailure() << "KFDTEST_RESET_RACE_ITERATIONS=" << v << " is out of "
                                  << "range: " << kMinIterations << " to " << kMaxIterations
                                  << " iterations";
    *iterations = (unsigned int)v;
    return AssertionSuccess();
}

// Seed from KFDTEST_RESET_RACE_SEED: a plain decimal number from 0 to 4294967295. Unset
// takes the clock (microseconds, mixed with the pid so two runs in one microsecond differ).
AssertionResult RaceSeedFromEnv(uint32_t *seed) {
    const char *env = getenv("KFDTEST_RESET_RACE_SEED");

    if (!env) {
        const uint64_t us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();

        *seed = (uint32_t)us ^ ((uint32_t)getpid() << 16);
        return AssertionSuccess();
    }

    const std::string s(env);
    if (s.empty() || s.size() > 10 || s.find_first_not_of("0123456789") != std::string::npos)
        return AssertionFailure() << "KFDTEST_RESET_RACE_SEED=\"" << s << "\" is not a seed (a "
                                  << "decimal number from 0 to 4294967295)";
    const unsigned long long v = strtoull(s.c_str(), nullptr, 10);
    if (v > 0xFFFFFFFFULL)
        return AssertionFailure() << "KFDTEST_RESET_RACE_SEED=" << v << " is out of range: 0 to "
                                  << "4294967295";
    *seed = (uint32_t)v;
    return AssertionSuccess();
}

/* ---- queue, memory and eviction helpers ---------------------------------- */

/*
 * A PM4 queue that can be forgotten after the kernel freed it although the destroy
 * failed. pqm_destroy_queue() frees the queue on -ETIME and -EIO and the ioctl still
 * returns the error; libhsakmt then reports failure and keeps the queue's buffers,
 * and BaseQueue keeps its ring buffer, so the destructor would destroy the queue again
 * ("Queue id does not match any known queue" in the kernel log). Forget() (see
 * ForgettableQueue) drops the ring buffer object so that does not happen. Only use it
 * after kfd/mqds showed that the kernel freed the queue. libhsakmt's own buffers of the
 * queue (EOP, CWSR, ...) stay allocated until the process exits, which reclaims them: a
 * leak limited to the child.
 */
using RaceQueue = ForgettableQueue<PM4Queue>;

/*
 * Anonymous memory registered with KFD and mapped to the GPU, flagged GPU_ALWAYS_MAPPED.
 * hsaKmtRegisterMemory() registers through the KFD SVM API (not a userptr BO). On an
 * xnack-on node, svm_range_evict() only unmaps the range from the GPUs and never quiesces
 * queues, unless the range has KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED; with it, each CPU
 * invalidation of populated pages (mprotect() in either direction) calls
 * svm_range_evict() -> kgd2kfd_quiesce_mm() synchronously, which evicts the process's
 * queues. The restore is queued about 1 ms later and succeeds even while the range is
 * read-only (it maps it read-only), so the process is only evicted for the duration of
 * the quiesce, not while the range stays read-only. KFD refuses this flag (and the
 * registration) on a node with StallOnRetryFault. The CPU must not write to the range
 * while a thread keeps it read-only (EvictLoop). The destructor makes it writable
 * again before unmapping.
 */
class EvictableRange {
 public:
    EvictableRange() : m_Cpu(nullptr), m_Gpu(nullptr), m_Registered(false), m_Mapped(false) {}
    ~EvictableRange() { Release(); }

    // Map, register, GPU-map and flag GPU_ALWAYS_MAPPED one page.
    AssertionResult Create() {
        void *p = mmap(nullptr, Bytes(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                       -1, 0);

        if (p == MAP_FAILED)
            return AssertionFailure() << "mmap of the evictable range failed: " << strerror(errno);
        m_Cpu = p;
        memset(p, 0, Bytes());

        HSAKMT_STATUS st = HSAKMT_CALL(hsaKmtRegisterMemory, g_baseTest->m_hsakmt_current_ctx, p,
                                       Bytes());

        if (st != HSAKMT_STATUS_SUCCESS) {
            Release();
            return AssertionFailure() << "registering the evictable range failed, status " << st
                                      << " (refused on a StallOnRetryFault node)";
        }
        m_Registered = true;

        HSAuint64 gpuva = 0;

        st = HSAKMT_CALL(hsaKmtMapMemoryToGPU, g_baseTest->m_hsakmt_current_ctx, p, Bytes(),
                         &gpuva);
        if (st != HSAKMT_STATUS_SUCCESS) {
            Release();
            return AssertionFailure() << "mapping the evictable range to the GPU failed, status "
                                      << st;
        }
        m_Mapped = true;
        m_Gpu = gpuva ? reinterpret_cast<void*>(gpuva) : p;

        // Without this flag an mprotect() only unmaps the range and evicts no queue.
        HSA_SVM_ATTRIBUTE attr = { HSA_SVM_ATTR_SET_FLAGS, HSA_SVM_FLAG_GPU_ALWAYS_MAPPED };

        st = HSAKMT_CALL(hsaKmtSVMSetAttr, g_baseTest->m_hsakmt_current_ctx, p, Bytes(), 1,
                         &attr);
        if (st != HSAKMT_STATUS_SUCCESS) {
            Release();
            return AssertionFailure() << "setting HSA_SVM_FLAG_GPU_ALWAYS_MAPPED on the range "
                                         "failed, status " << st << ": without it mprotect() "
                                         "does not evict the process's queues (refused on a "
                                         "StallOnRetryFault node)";
        }
        return AssertionSuccess();
    }

    // Address the GPU uses.
    unsigned int *Gpu() { return static_cast<unsigned int*>(m_Gpu); }
    // Address the CPU uses.
    volatile unsigned int *Cpu() { return static_cast<volatile unsigned int*>(m_Cpu); }
    // Start of the range, for mprotect().
    void *Base() { return m_Cpu; }
    size_t Bytes() const { return (size_t)PAGE_SIZE; }

    EvictableRange(const EvictableRange&) = delete;
    EvictableRange& operator=(const EvictableRange&) = delete;

 private:
    void Release() {
        if (!m_Cpu)
            return;
        mprotect(m_Cpu, Bytes(), PROT_READ | PROT_WRITE);
        if (m_Mapped)
            HSAKMT_CALL(hsaKmtUnmapMemoryToGPU, g_baseTest->m_hsakmt_current_ctx, m_Cpu);
        if (m_Registered)
            HSAKMT_CALL(hsaKmtDeregisterMemory, g_baseTest->m_hsakmt_current_ctx, m_Cpu);
        munmap(m_Cpu, Bytes());
        m_Cpu = nullptr;
    }

    void *m_Cpu;
    void *m_Gpu;
    bool m_Registered;
    bool m_Mapped;
};

// What an EvictLoop did.
struct EvictStats {
    unsigned long calls;       // mprotect calls that returned
    HSAuint64 maxCallUs;       // longest mprotect call
    HSAuint64 firstCallStartUs;  // MonoUs() when the first call began; 0 if none did
    HSAuint64 lastEndUs;       // MonoUs() when the last call returned
    int err;                   // errno of the first failed call, 0 if none failed
    bool endedRw;              // the range is writable again (always true unless RW failed)
};

/*
 * Evicts the process in a loop from a thread: mprotect(PROT_READ), 1 ms, mprotect(RW),
 * 2 ms. A stop request is only looked at before a cycle starts, so the range always
 * ends writable. The thread makes no KFD ioctls and uses no gtest or log (mprotect
 * enters KFD through the invalidation, and gtest is not safe from here); it only
 * records timing and errno under a lock. A failing call records errno, tries to make the
 * range writable and ends the loop. An optional start delay (in 1 ms slices that
 * check the stop request) lets the caller lead with another operation.
 */
class EvictLoop {
 public:
    EvictLoop(void *addr, size_t len, unsigned int startDelayMs)
        : m_Addr(addr), m_Len(len), m_StartDelayMs(startDelayMs), m_Stop(false),
          m_Begun(false), m_Stats() {
        m_Stats.endedRw = true;
    }
    ~EvictLoop() { Stop(); }

    // Start the thread.
    void Start() { m_Thread = std::thread(&EvictLoop::Run, this); }

    // Wait until the first mprotect call has begun (it may block inside the kernel for a
    // long time, so this does not wait for it to return); false after @timeoutMs.
    bool AwaitFirstCall(unsigned int timeoutMs) {
        const HSAuint64 deadline = MonoUs() + (HSAuint64)timeoutMs * 1000;

        for (;;) {
            {
                std::lock_guard<std::mutex> g(m_Lock);
                if (m_Begun)
                    return true;
            }
            if (MonoUs() >= deadline)
                return false;
            Delay(1);
        }
    }

    // Ask the thread to finish its cycle and join it; idempotent. Blocks while an
    // mprotect call is, which the caller bounds by checking the call times afterwards.
    void Stop() {
        m_Stop = true;
        if (m_Thread.joinable())
            m_Thread.join();
    }

    EvictStats Get() {
        std::lock_guard<std::mutex> g(m_Lock);
        return m_Stats;
    }

    EvictLoop(const EvictLoop&) = delete;
    EvictLoop& operator=(const EvictLoop&) = delete;

 private:
    // One mprotect call, timed; false (errno recorded) if it failed.
    bool Call(int prot) {
        const HSAuint64 t0 = MonoUs();

        {
            std::lock_guard<std::mutex> g(m_Lock);
            if (!m_Begun) {
                m_Begun = true;
                m_Stats.firstCallStartUs = t0;
            }
        }
        const int rc = mprotect(m_Addr, m_Len, prot);
        const int err = errno;
        const HSAuint64 t1 = MonoUs();
        std::lock_guard<std::mutex> g(m_Lock);

        m_Stats.calls++;
        if (t1 - t0 > m_Stats.maxCallUs)
            m_Stats.maxCallUs = t1 - t0;
        m_Stats.lastEndUs = t1;
        if (rc != 0 && m_Stats.err == 0)
            m_Stats.err = err;
        return rc == 0;
    }

    void Run() {
        for (unsigned int i = 0; i < m_StartDelayMs && !m_Stop; i++)
            usleep(1000);
        while (!m_Stop) {
            if (!Call(PROT_READ)) {
                // Best effort to leave the range writable; not counted as a call.
                const bool rw = mprotect(m_Addr, m_Len, PROT_READ | PROT_WRITE) == 0;

                std::lock_guard<std::mutex> g(m_Lock);
                m_Stats.endedRw = rw;
                return;
            }
            usleep(1000);
            if (!Call(PROT_READ | PROT_WRITE)) {
                std::lock_guard<std::mutex> g(m_Lock);
                m_Stats.endedRw = false;
                return;
            }
            usleep(2000);
        }
    }

    void *m_Addr;
    size_t m_Len;
    const unsigned int m_StartDelayMs;
    std::atomic<bool> m_Stop;
    std::thread m_Thread;
    std::mutex m_Lock;  // guards the fields below
    bool m_Begun;
    EvictStats m_Stats;
};

// mprotect() timed; fails on an error or if it took longer than @opMs. *ms is the time.
AssertionResult TimedMprotect(void *addr, size_t len, int prot, unsigned int opMs,
                              HSAuint64 *ms) {
    const HSAuint64 t0 = MonoUs();
    const int rc = mprotect(addr, len, prot);
    const int err = errno;
    const char *what = prot == PROT_READ ? "read-only" : "read-write";

    *ms = (MonoUs() - t0) / 1000;
    LOG() << "mprotect(" << what << ") took " << *ms << " ms, started " << MonoStr(t0)
          << " (monotonic)" << std::endl;
    if (rc != 0)
        return AssertionFailure() << "mprotect(" << what << ") failed: " << strerror(err);
    if (*ms > opMs)
        return AssertionFailure() << "mprotect(" << what << ") took " << *ms << " ms (limit "
                                  << opMs << " ms)";
    return AssertionSuccess();
}

// Place @p on @queue and ring its doorbell; fails if placing hit a fatal assertion.
AssertionResult Submit(PM4Queue &queue, const BasePacket &p) {
    bool ok = false;

    PlaceOn(queue, p, true, &ok);
    if (!ok)
        return AssertionFailure() << "placing a packet on the queue failed";
    return AssertionSuccess();
}

// Complete one WRITE_DATA of @value on @queue into @gpuDst (seen by the CPU as @cpu);
// RELEASE_MEM writes it back from the GPU L2 so the CPU sees it (as DeviceUsable() does).
// The CPU first writes ~@value there, so the caller must not hold the range read-only.
AssertionResult QueueWorksAt(PM4Queue &queue, unsigned int *gpuDst, volatile unsigned int *cpu,
                             unsigned int value, unsigned int timeoutMs) {
    *cpu = ~value;
    AssertionResult w = Submit(queue, PM4WriteDataPacket(gpuDst, value));
    if (!w)
        return w;
    AssertionResult r = Submit(queue, PM4ReleaseMemoryPacket(queue.GetFamilyId(), true, 0, 0));
    if (!r)
        return r;
    if (!WaitOnValue(cpu, value, timeoutMs))
        return AssertionFailure() << "write-data packet did not complete within " << timeoutMs
                                  << " ms";
    return AssertionSuccess();
}

// Evicted time of this process on gpu_id @gpuId in milliseconds
// (/sys/class/kfd/kfd/proc/<pid>/stats_<gpu_id>/evicted_ms, kfd_procfs_stats_show());
// false if the file cannot be read.
bool ReadEvictedMs(unsigned int gpuId, pid_t pid, unsigned long long *ms) {
    const std::string path = "/sys/class/kfd/kfd/proc/" + std::to_string(pid) + "/stats_" +
                             std::to_string(gpuId) + "/evicted_ms";
    FILE *f = fopen(path.c_str(), "r");
    unsigned long long v = 0;
    bool ok = false;

    if (f) {
        ok = fscanf(f, "%llu", &v) == 1;
        fclose(f);
    }
    if (ok)
        *ms = v;
    return ok;
}

// A write of the late value must never appear if the reset queue is not scheduled again,
// nor the marker (the ring was started over) or the sentinel behind the bad packet. Looks
// at once and then every 10 ms for @windowMs.
AssertionResult QhNeverRan(volatile unsigned int *h, unsigned int windowMs) {
    const HSAuint64 end = MonoUs() + (HSAuint64)windowMs * 1000;

    for (;;) {
        if (h[kWordMarker] == kMarkerValue)
            return AssertionFailure() << "the reset queue ran again from the start of its ring "
                                         "(marker rewritten)";
        if (h[kWordSentinel] == kSentinelValue)
            return AssertionFailure() << "the packet behind the bad packet ran: the reset queue "
                                         "was scheduled again";
        if (h[kWordLate] == kLateValue)
            return AssertionFailure() << "a packet submitted after the reset ran: the reset "
                                         "queue was scheduled again";
        if (MonoUs() >= end)
            break;
        Delay(10);
    }
    return AssertionSuccess();
}

// ADD_FAILURE() with @what in front of the message when @r failed; returns @r.
bool Expect(const char *what, const AssertionResult &r) {
    if (!r)
        ADD_FAILURE() << what << ": " << r.message();
    return r;
}

/* ---- what the children need from the fixture ----------------------------- */

// One raw dword as a packet (e.g. a type-2 filler: PM4NopPacket(1) would have count -1).
class RawDword : public BasePacket {
 public:
    explicit RawDword(unsigned int v) : m_V(v) {}
    PACKETTYPE PacketType() const override { return PACKETTYPE_PM4; }
    const void *GetPacket() const override { return &m_V; }
    unsigned int SizeInBytes() const override { return 4; }

 private:
    unsigned int m_V;
};

// Everything a child needs from the parent, copied before forking (children must not
// touch the topology) plus the fixture calls it may make.
struct RaceEnv {
    unsigned int node;         // tested node
    unsigned int resetMs;      // fixture reset timeout
    unsigned int opMs;         // limit of one destroy, mprotect or eviction call
    unsigned int gpuId;        // KFD gpu_id of the node, for sysfs
    bool hws;                  // HWS scheduler: kfd/hqds shows the queues
    unsigned int pipeResets;   // MEC pipe resets seen so far in this run (for messages)
    unsigned int hqdsBase;     // active CP HQDs at the start of the test (no bystander yet)
    unsigned int hangPadDw;    // filler dwords Hang() places before the sentinel (see there)
    std::function<AssertionResult(PM4Queue&, EndlessKernel*)> hang;  // wedge a queue
    std::function<AssertionResult(ResetSnapshot*)> snap;             // TakeSnapshot()
};

/* ---- per-XCC scheduler diagnostics ----------------------------------------- */

/*
 * kfd/hqds (dqm_debugfs_hqds(), kgd_gfx_v9_hqd_dump()) prints, for every XCC instance, the HIQ
 * ("   Inst N, HIQ on MEC m Pipe p Queue q") and every CP queue slot (" Inst N,  CP Pipe p,
 * Queue q"), each followed by the 56 registers CP_MQD_BASE_ADDR .. CP_HQD_PQ_WPTR_HI as
 * "<byte addr>: <v0> .. <v7>" lines (the register addresses carry a per-XCC prefix, so
 * registers are found by their distance from the first one, not by absolute address).
 * Word offsets from gc_9_4_3_offset.h (regCP_*, same layout on gfx950):
 *   CP_MQD_BASE_ADDR 0x1245 (index 0), CP_HQD_ACTIVE 0x1247, CP_HQD_PQ_RPTR 0x124f,
 *   CP_HQD_IB_CONTROL 0x125a (bit 31 PROCESSING_IB), CP_HQD_PQ_WPTR_LO 0x127b,
 *   CP_HQD_PQ_WPTR_HI 0x127c (index 55), CP_HQD_PQ_CONTROL 0x1256 (QUEUE_SIZE = bits 5:0).
 * CP_HQD_PQ_WPTR_LO is a free-running dword count while CP_HQD_PQ_RPTR wraps at the ring
 * size, so "idle" means rptr == wptr mod ring, ring = 2^(QUEUE_SIZE+1) dwords (the kernel
 * programs QUEUE_SIZE = order_base_2(queue_bytes / 4) - 1, kfd_mqd_manager_v9.c).
 */
const unsigned int kHqdRegs = 56;
const unsigned int kRegBase = 0x1245;           // CP_MQD_BASE_ADDR
const unsigned int kIdxActive = 0x1247 - kRegBase;
const unsigned int kIdxPqRptr = 0x124f - kRegBase;
const unsigned int kIdxIbControl = 0x125a - kRegBase;
const unsigned int kIdxPqControl = 0x1256 - kRegBase;
const unsigned int kIdxPqWptrLo = 0x127b - kRegBase;
const unsigned int kProcessingIb = 0x80000000u;  // CP_HQD_IB_CONTROL__PROCESSING_IB_MASK
const char *const kKfdHqdsPath = "/sys/kernel/debug/kfd/hqds";
const unsigned int kXccSettleMs = 4000;          // an HIQ still busy after this is stuck

struct XccInfo {
    unsigned int inst;
    unsigned int cpSlots;      // CP queue slots dumped
    unsigned int userActive;   // slots with CP_HQD_ACTIVE bit 0 or bit 1 set
    std::string activeRaw;     // the raw CP_HQD_ACTIVE values of those slots
    bool hasHiq;
    uint32_t hiqRptr, hiqWptr, hiqIbControl, hiqPqControl;

    XccInfo() : inst(0), cpSlots(0), userActive(0), hasHiq(false), hiqRptr(0), hiqWptr(0),
                hiqIbControl(0), hiqPqControl(0) {}
    // Ring size in dwords from CP_HQD_PQ_CONTROL.QUEUE_SIZE, 0 if not usable.
    uint64_t HiqRingDw() const {
        const unsigned int qs = hiqPqControl & 0x3f;

        return qs >= 31 ? 0 : 1ull << (qs + 1);
    }
    // rptr == wptr mod ring; only meaningful when HiqRingDw() != 0.
    bool HiqRptrAtWptr() const {
        return (uint64_t)hiqRptr == (uint64_t)hiqWptr % HiqRingDw();
    }
    // Not idle: inside a runlist IB, or (when the ring size is known) rptr != wptr mod ring.
    bool HiqBusy() const {
        if (!hasHiq)
            return false;
        if (hiqIbControl & kProcessingIb)
            return true;
        return HiqRingDw() != 0 && !HiqRptrAtWptr();
    }
    // The rptr/wptr half cannot be judged (QUEUE_SIZE unusable) and PROCESSING_IB is clear.
    bool HiqUnjudged() const {
        return hasHiq && HiqRingDw() == 0 && (hiqIbControl & kProcessingIb) == 0;
    }
};

std::string Hex32(uint32_t v) {
    char b[16];

    snprintf(b, sizeof(b), "0x%x", v);
    return b;
}

bool ReadTextFile(const char *path, std::string *out, std::string *why) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);

    if (fd < 0) {
        *why = std::string("cannot open ") + path + ": " + strerror(errno);
        return false;
    }
    out->clear();
    char buf[16384];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));

        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0) {
            *why = std::string("cannot read ") + path + ": " + strerror(errno);
            close(fd);
            return false;
        }
        if (n == 0)
            break;
        out->append(buf, (size_t)n);
    }
    close(fd);
    return true;
}

// Parse kfd/hqds text for @gpuId into one XccInfo per XCC instance. False with *why set on
// anything unexpected; never throws or crashes on malformed input.
bool ParseXccHqds(const std::string &text, unsigned int gpuId, std::map<unsigned int, XccInfo> *xcc,
                  std::string *why) {
    std::istringstream in(text);
    std::string line;
    bool inSection = false, found = false;
    enum { NONE, HIQ, CP } kind = NONE;
    unsigned int inst = 0;
    std::vector<uint32_t> vals;
    uint64_t addr0 = 0;
    bool haveAddr0 = false;

    xcc->clear();

    // Close the register block being collected.
    auto finish = [&]() -> bool {
        const bool had = kind != NONE;
        const int k = kind;

        kind = NONE;
        if (!had)
            return true;
        if (vals.size() != kHqdRegs) {
            *why = "kfd/hqds dump of XCC " + std::to_string(inst) + " has " +
                   std::to_string(vals.size()) + " registers, expected " +
                   std::to_string(kHqdRegs);
            return false;
        }
        XccInfo &x = (*xcc)[inst];

        x.inst = inst;
        if (k == HIQ) {
            x.hasHiq = true;
            x.hiqRptr = vals[kIdxPqRptr];
            x.hiqWptr = vals[kIdxPqWptrLo];
            x.hiqIbControl = vals[kIdxIbControl];
            x.hiqPqControl = vals[kIdxPqControl];
        } else {
            x.cpSlots++;
            const uint32_t act = vals[kIdxActive];

            if (act & 3) {
                x.userActive++;
                x.activeRaw += (x.activeRaw.empty() ? "" : ",") + Hex32(act);
            }
        }
        return true;
    };

    while (std::getline(in, line)) {
        if (line.compare(0, 5, "Node ") == 0 && line.find(", gpu_id ") != std::string::npos) {
            if (!finish())
                return false;
            unsigned long id = strtoul(line.c_str() + line.find(", gpu_id ") + 9, nullptr, 16);

            inSection = id == gpuId;
            found |= inSection;
            continue;
        }
        if (!inSection)
            continue;
        if (line.find("Device is stopped") != std::string::npos) {
            *why = "kfd/hqds reports the device stopped";
            return false;
        }
        const bool isHiq = line.find("HIQ on MEC") != std::string::npos;
        const bool isCp = line.find("CP Pipe") != std::string::npos;
        const bool isSdma = line.find("SDMA Engine") != std::string::npos;

        if (isHiq || isCp || isSdma) {
            if (!finish())
                return false;
            kind = isHiq ? HIQ : isCp ? CP : NONE;
            // Single-XCC kernels may print no "Inst N".
            const size_t p = line.find("Inst ");

            inst = p == std::string::npos ? 0 : (unsigned int)strtoul(line.c_str() + p + 5,
                                                                      nullptr, 10);
            vals.clear();
            haveAddr0 = false;
            continue;
        }
        if (kind == NONE)
            continue;

        // "<8 hex digits>: v v v ..." (up to 8 values per line)
        const size_t colon = line.find(':');

        if (colon == std::string::npos) {
            *why = "cannot parse kfd/hqds dump line \"" + line + "\"";
            return false;
        }
        char *end = nullptr;
        const uint64_t a = strtoull(line.c_str(), &end, 16);

        if (end == line.c_str()) {
            *why = "cannot parse kfd/hqds dump line \"" + line + "\"";
            return false;
        }
        if (!haveAddr0) {
            addr0 = a;
            haveAddr0 = true;
        }
        if (a != addr0 + 4ull * vals.size()) {
            *why = "kfd/hqds dump registers are not contiguous at \"" + line + "\"";
            return false;
        }
        std::istringstream vs(line.substr(colon + 1));
        std::string tok;

        while (vs >> tok) {
            char *e2 = nullptr;
            const unsigned long v = strtoul(tok.c_str(), &e2, 16);

            if (*e2) {
                *why = "cannot parse kfd/hqds dump line \"" + line + "\"";
                return false;
            }
            vals.push_back((uint32_t)v);
        }
    }
    if (!finish())
        return false;
    if (!found) {
        *why = "gpu_id 0x" + Hex32(gpuId).substr(2) + " not found in kfd/hqds";
        return false;
    }
    if (xcc->empty()) {
        *why = "no HQD dump found for the gpu in kfd/hqds";
        return false;
    }
    return true;
}

// One line per XCC: user HQDs (raw CP_HQD_ACTIVE of the active ones) and the HIQ state.
std::string XccSummary(const std::map<unsigned int, XccInfo> &xcc) {
    std::string s;

    for (const auto &kv : xcc) {
        const XccInfo &x = kv.second;

        s += "\n    XCC" + std::to_string(x.inst) + ": " + std::to_string(x.userActive) +
             " active user HQD(s)";
        if (!x.activeRaw.empty())
            s += " (CP_HQD_ACTIVE " + x.activeRaw + ")";
        if (x.hasHiq)
            s += ", HIQ rptr " + Hex32(x.hiqRptr) + " wptr " + Hex32(x.hiqWptr) +
                 " PROCESSING_IB " + ((x.hiqIbControl & kProcessingIb) ? "1" : "0") +
                 " ring " + std::to_string(x.HiqRingDw()) + " dw" +
                 (x.HiqBusy() ? " (not idle)" : x.HiqUnjudged() ? " (cannot judge)" : "");
        else
            s += ", no HIQ dump";
    }
    return s;
}

// True if the XCC schedulers are out of step: XCCs disagree on the number of active user
// HQDs, or an HIQ is inside a runlist IB or has rptr != wptr mod ring. *why says what was seen.
bool XccDesync(const std::map<unsigned int, XccInfo> &xcc, std::string *why) {
    bool differ = false, busy = false;
    unsigned int first = 0;
    bool haveFirst = false;

    for (const auto &kv : xcc) {
        if (!haveFirst) {
            first = kv.second.userActive;
            haveFirst = true;
        } else if (kv.second.userActive != first) {
            differ = true;
        }
        if (kv.second.HiqBusy())
            busy = true;
    }
    why->clear();
    if (differ)
        *why += "XCCs disagree on the active queues";
    if (busy)
        *why += std::string(differ ? "; " : "") + "an HIQ is not idle (rptr != wptr mod ring "
                "or PROCESSING_IB=1)";
    return differ || busy;
}

// Text for failure messages: the per-XCC summary and, if the XCCs are out of step, the
// driver finding. Never fails: an unreadable or unparsable kfd/hqds is explained instead.
std::string XccDiagnosis(unsigned int gpuId) {
    std::string text, why;
    std::map<unsigned int, XccInfo> xcc;

    if (!ReadTextFile(kKfdHqdsPath, &text, &why) || !ParseXccHqds(text, gpuId, &xcc, &why))
        return "per-XCC HQD summary unavailable: " + why;

    std::string reason;
    std::string s = "per-XCC HQD summary:" + XccSummary(xcc);

    if (XccDesync(xcc, &reason))
        s += "\n  XCC scheduler desync after per-queue resets (driver finding): " + reason;
    return s;
}

// Parent, between iterations: wait up to @settleMs for every XCC's HIQ to be idle and the
// XCCs to agree on the queues. *checked is false when kfd/hqds could not be used (the
// caller then skips the check). On failure the message holds the per-XCC summary.
AssertionResult XccSchedulersInStep(unsigned int gpuId, unsigned int settleMs, bool *checked) {
    const HSAuint64 end = MonoUs() + (HSAuint64)settleMs * 1000;
    std::string why;

    *checked = false;
    for (;;) {
        std::string text, reason;
        std::map<unsigned int, XccInfo> xcc;

        if (!ReadTextFile(kKfdHqdsPath, &text, &why) || !ParseXccHqds(text, gpuId, &xcc, &why))
            return AssertionSuccess();  // unverifiable, explained by *checked == false
        bool anyHiq = false;

        for (const auto &kv : xcc)
            anyHiq |= kv.second.hasHiq;
        if (!anyHiq)
            return AssertionSuccess();
        *checked = true;
        if (!XccDesync(xcc, &reason))
            return AssertionSuccess();
        // A desync means the device needs a full reset; the caller marks the rest of the
        // run untrustworthy (see the TODO in RunPerQueueRace()).
        if (MonoUs() >= end)
            return AssertionFailure() << "XCC scheduler desync after per-queue resets (driver "
                   "finding); the device may have silently lost queues: " << reason << " for "
                   << settleMs << " ms; per-XCC HQD summary:" << XccSummary(xcc);
        Delay(100);
    }
}

/*
 * Own /dev/kmsg reader, only to read the microsecond timestamps of the records (the
 * fixture's monitor does not keep them). Used for the pipe-reset fallback: a per-queue reset
 * that escalates to a MEC pipe reset takes about (preempt-ms - 900) / 2 longer between
 * "Queue preemption failed" and "... is reset".
 */
class KmsgTap {
 public:
    KmsgTap() : m_Fd(open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_CLOEXEC)) {
        if (m_Fd >= 0 && lseek(m_Fd, 0, SEEK_END) < 0) {
            close(m_Fd);
            m_Fd = -1;
        }
    }
    ~KmsgTap() {
        if (m_Fd >= 0)
            close(m_Fd);
    }
    bool Ok() const { return m_Fd >= 0; }

    // Read what was logged since the last call.
    void Poll() {
        char buf[8192];

        if (m_Fd < 0)
            return;
        for (int i = 0; i < 100000; i++) {
            ssize_t n = read(m_Fd, buf, sizeof(buf) - 1);

            if (n < 0 && (errno == EINTR || errno == EPIPE))
                continue;
            if (n <= 0)
                break;
            buf[n] = '\0';
            Parse(buf);
        }
    }

    // Resets whose preempt-failed -> "is reset" gap was at least @minGapUs; consumes the
    // events.
    unsigned int TakeSlowResets(HSAuint64 minGapUs) {
        unsigned int n = 0;
        bool haveFail = false;
        HSAuint64 failUs = 0;

        for (const Ev &e : m_Ev) {
            if (e.fail) {
                haveFail = true;
                failUs = e.us;
            } else if (haveFail) {
                if (e.us >= failUs && e.us - failUs >= minGapUs)
                    n++;
                haveFail = false;  // one failed preemption resets all its queues at once
            }
        }
        m_Ev.clear();
        return n;
    }

 private:
    struct Ev {
        HSAuint64 us;
        bool fail;  // "Queue preemption failed", else "queue id .. is reset"
    };

    // Record: "prio,seq,usec,flags[,...];text\n[ KEY=value\n]..."
    void Parse(const char *raw) {
        const char *semi = strchr(raw, ';');

        if (!semi || (strtoul(raw, nullptr, 10) >> 3) != 0)
            return;
        const char *c1 = strchr(raw, ',');
        const char *c2 = c1 ? strchr(c1 + 1, ',') : nullptr;

        if (!c2 || c2 > semi)
            return;
        std::string text(semi + 1);

        text = text.substr(0, text.find('\n'));
        Ev e;

        e.us = strtoull(c2 + 1, nullptr, 10);
        if (text.find("Queue preemption failed") != std::string::npos)
            e.fail = true;
        else if (text.find("at pasid") != std::string::npos &&
                 text.find(" is reset") != std::string::npos)
            e.fail = false;
        else
            return;
        m_Ev.push_back(e);
    }

    int m_Fd;
    std::vector<Ev> m_Ev;
};

// Number of queues of the calling process on the tested node (kfd/mqds).
AssertionResult QueueCount(const RaceEnv &env, unsigned int *n) {
    ResetSnapshot s;
    AssertionResult r = env.snap(&s);

    if (!r)
        return r;
    std::map<pid_t, unsigned>::const_iterator it = s.queues.find(getpid());

    *n = it == s.queues.end() ? 0 : it->second;
    return AssertionSuccess();
}

// Succeed once exactly @want CP HQDs are active, retrying for up to @settleMs (kfd/hqds
// has no queue identity, so the count is the only way to see that a queue is mapped).
// HWS only: on MES kfd/hqds does not show the queues, so the check is skipped.
// @last (optional) receives the last count seen.
AssertionResult HqdsSettleTo(const RaceEnv &env, unsigned int want, unsigned int settleMs,
                             const char *what, unsigned int *last = nullptr) {
    if (!env.hws) {
        LOG() << "skipping the active-HQD check (" << what << "): not observable without HWS "
              << "(kfd/hqds does not show the queues)" << std::endl;
        return AssertionSuccess();
    }

    const HSAuint64 end = MonoUs() + (HSAuint64)settleMs * 1000;
    unsigned int got = 0;

    for (;;) {
        ResetSnapshot s;
        AssertionResult r = env.snap(&s);

        if (!r)
            return r;
        got = s.activeCpHqds;
        if (last)
            *last = got;
        if (got == want)
            return AssertionSuccess();
        if (MonoUs() >= end)
            break;
        Delay(100);
    }
    return AssertionFailure() << what << ": " << got << " active CP HQD(s) after " << settleMs
                              << " ms, expected " << want << " (" << env.pipeResets
                              << " pipe reset(s) so far); " << XccDiagnosis(env.gpuId);
}

// Positive control of the HQD unit, parent side, once the bystander's loops run: its one
// PM4 queue must show as exactly 1 active CP HQD above the baseline (the fixture's
// kfd/hqds parser counts one per user queue). Anything else means the lane is not what the
// expectations assume. HWS only.
AssertionResult CheckHqdUnit(const RaceEnv &env) {
    if (!env.hws) {
        LOG() << "skipping the HQD unit check: not observable without HWS (kfd/hqds does not "
              << "show the queues)" << std::endl;
        return AssertionSuccess();
    }

    unsigned int got = 0;
    AssertionResult r = HqdsSettleTo(env, env.hqdsBase + 1, kSettleMs,
                                     "the bystander's PM4 queue", &got);

    if (!r)
        return AssertionFailure() << "reset lane misconfigured: the bystander's PM4 queue shows "
               "as " << (long)got - (long)env.hqdsBase << " active CP HQD(s) above the baseline ("
               << got << " now, " << env.hqdsBase << " before) after " << kSettleMs
               << " ms, expected 1; something else is using the GPU, or kfd/hqds is not counted "
               "per queue (" << r.message() << ")";
    LOG() << "HQD unit check: the bystander's PM4 queue is 1 active CP HQD (" << got
          << " with a baseline of " << env.hqdsBase << ")" << std::endl;
    return AssertionSuccess();
}

// Destroy @queue and check the outcome against what kfd/mqds shows: the process must
// have one queue fewer than before the call when the destroy worked. A failed destroy
// that nevertheless freed the queue (pqm_destroy_queue() does on -ETIME and -EIO) is a
// driver finding, except where @allowEio and errno is EIO (a destroy racing a full
// reset); the queue is then forgotten so its destructor does not destroy it a second
// time. A failed destroy that left the queue is a failure. A destroy longer than
// env.opMs fails. *worstMs is raised to the time of this call. @knownBefore (optional) is
// the queue count before the call, taken earlier by the caller: a race-timed destroy must
// not be delayed by a snapshot's debugfs traffic.
AssertionResult DestroyChecked(const RaceEnv &env, RaceQueue &queue, const char *who,
                               bool allowEio, HSAuint64 *worstMs,
                               const unsigned int *knownBefore = nullptr) {
    unsigned int before = 0;

    if (knownBefore) {
        before = *knownBefore;
    } else {
        AssertionResult pre = QueueCount(env, &before);

        if (!pre)
            return AssertionFailure() << "before the destroy of " << who << ": "
                                      << pre.message();
    }
    if (before == 0)
        return AssertionFailure() << "before the destroy of " << who << " the process has no "
                                  << "queue";

    errno = 0;
    const HSAuint64 t0 = MonoUs();
    const HSAKMT_STATUS st = queue.Destroy();
    const int err = errno;
    const HSAuint64 t1 = MonoUs();
    const HSAuint64 ms = (t1 - t0) / 1000;
    unsigned int n = 0;

    LOG() << "destroy of " << who << ": status " << st << ", errno " << err << " (" << strerror(err)
          << "), " << ms << " ms, " << MonoStr(t0) << " to " << MonoStr(t1) << " (monotonic)"
          << std::endl;
    if (worstMs && ms > *worstMs)
        *worstMs = ms;

    AssertionResult cnt = QueueCount(env, &n);

    if (!cnt)
        return AssertionFailure() << "after the destroy of " << who << ": " << cnt.message();

    std::string why;

    if (ms > env.opMs)
        why += "the destroy of " + std::string(who) + " took " + std::to_string(ms) +
               " ms (limit " + std::to_string(env.opMs) + " ms); ";
    if (st == HSAKMT_STATUS_SUCCESS) {
        if (n != before - 1)
            why += "after the destroy of " + std::string(who) + " the process has " +
                   std::to_string(n) + " queue(s), expected " + std::to_string(before - 1) +
                   " (" + std::to_string(before) + " before); ";
    } else if (n == before - 1) {
        // The kernel freed the queue although the ioctl failed.
        queue.Forget();
        if (allowEio && err == EIO)
            LOG() << "destroy of " << who << " failed with EIO and freed the queue: accepted "
                  << "while the GPU is being reset" << std::endl;
        else
            why += "destroy of " + std::string(who) + " returned " + std::to_string(st) +
                   " (errno " + std::to_string(err) + ", " + strerror(err) + ") after freeing "
                   "the queue (driver finding: pqm_destroy_queue() frees the queue on -ETIME and "
                   "-EIO and still fails the ioctl); ";
    } else {
        why += "destroy of " + std::string(who) + " returned " + std::to_string(st) +
               " (errno " + std::to_string(err) + ", " + strerror(err) + ") and the queue is "
               "still there: the process has " + std::to_string(n) + " queue(s), expected " +
               std::to_string(before - 1) + " if it had been freed (" + std::to_string(before) +
               " before); ";
    }
    if (why.empty())
        return AssertionSuccess();
    return AssertionFailure() << why;
}

// Destroy @queue during a full reset and look at nothing else: no snapshot (it would
// add its own kfd/debugfs traffic to the window being tested). Time, status and errno
// are captured right after the call. Fails if the destroy took longer than env.opMs, or
// failed with anything but EIO. *eio is set when the destroy failed with EIO (the kernel
// freed the queue; the caller Forget()s it once the reset is over and kfd/mqds confirms).
// *worstMs is raised to the time of this call.
AssertionResult TimedDestroyOnly(const RaceEnv &env, RaceQueue &queue, const char *who,
                                 bool *eio, HSAuint64 *worstMs) {
    errno = 0;
    const HSAuint64 t0 = MonoUs();
    const HSAKMT_STATUS st = queue.Destroy();
    const int err = errno;
    const HSAuint64 t1 = MonoUs();
    const HSAuint64 ms = (t1 - t0) / 1000;

    LOG() << "destroy of " << who << ": status " << st << ", errno " << err << " (" << strerror(err)
          << "), " << ms << " ms, " << MonoStr(t0) << " to " << MonoStr(t1) << " (monotonic)"
          << std::endl;
    if (worstMs && ms > *worstMs)
        *worstMs = ms;
    *eio = st != HSAKMT_STATUS_SUCCESS && err == EIO;

    std::string why;

    if (ms > env.opMs)
        why += "the destroy of " + std::string(who) + " took " + std::to_string(ms) +
               " ms (limit " + std::to_string(env.opMs) + " ms); ";
    if (st != HSAKMT_STATUS_SUCCESS && err != EIO)
        why += "destroy of " + std::string(who) + " returned " + std::to_string(st) +
               " (errno " + std::to_string(err) + ", " + strerror(err) + "), only success or "
               "EIO is accepted while the GPU is being reset; ";
    if (why.empty())
        return AssertionSuccess();
    return AssertionFailure() << why;
}

// A 64-bit value in memory shared with the parent (mapped before forking), for a child
// to report the worst operation time of an iteration.
class SharedMs {
 public:
    SharedMs() : m_P(nullptr) {
        void *p = mmap(nullptr, (size_t)PAGE_SIZE, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_ANONYMOUS, -1, 0);

        if (p != MAP_FAILED)
            m_P = static_cast<volatile HSAuint64*>(p);
    }
    ~SharedMs() {
        if (m_P)
            munmap(const_cast<HSAuint64*>(m_P), (size_t)PAGE_SIZE);
    }

    bool Ok() const { return m_P != nullptr; }
    void Set(HSAuint64 v) { if (m_P) *m_P = v; }
    HSAuint64 Get() const { return m_P ? *m_P : 0; }

    SharedMs(const SharedMs&) = delete;
    SharedMs& operator=(const SharedMs&) = delete;

 private:
    volatile HSAuint64 *m_P;
};

/*
 * What a victim holds. Declared in destruction order: the queues go first, then the
 * endless kernel they may run, the buffers and the event. A healthy queue qok and the
 * queue to hang, qh, both on the tested node. With @evictable the healthy queue writes
 * into an evictable range (so mprotect() evicts the process); without, into a word of the
 * host buffer. The host buffer holds the words the checks of the hung queue use.
 */
struct VictimRig {
    VictimRig(const RaceEnv &e, bool evictable)
        : env(e), useRange(evictable), watch(e.node), hb(PAGE_SIZE, e.node, true),
          h(hb.As<volatile unsigned int*>()), okSeq(0), haveEvicted(false), evictedBefore(0) {}

    const RaceEnv &env;
    const bool useRange;
    HwExceptionWatcher watch;
    EvictableRange range;
    HsaMemoryBuffer hb;
    volatile unsigned int *h;
    EndlessKernel kernel;
    RaceQueue qok;
    RaceQueue qh;
    unsigned int okSeq;
    bool haveEvicted;
    unsigned long long evictedBefore;

    // GPU and CPU address of the word the healthy queue writes.
    unsigned int *OkGpu() { return useRange ? range.Gpu() : hb.As<unsigned int*>() + kWordOk; }
    volatile unsigned int *OkCpu() { return useRange ? range.Cpu() : h + kWordOk; }

    // Create both queues and check them, including the positive controls that make the
    // later "queue is gone" checks meaningful: both are active (HWS) and kfd/mqds shows two.
    AssertionResult Setup() {
        if (watch.Status() != HSAKMT_STATUS_SUCCESS)
            return AssertionFailure() << "creating the HW exception event failed, status "
                                      << watch.Status();
        if (useRange) {
            AssertionResult u = range.Create();

            if (!u)
                return u;
        }
        HSAKMT_STATUS st = qok.Create(env.node);

        if (st != HSAKMT_STATUS_SUCCESS)
            return AssertionFailure() << "creating the healthy queue failed, status " << st;
        st = qh.Create(env.node);
        if (st != HSAKMT_STATUS_SUCCESS)
            return AssertionFailure() << "creating the queue to hang failed, status " << st;

        AssertionResult okw = OkWorks(kWorkMs);

        if (!okw)
            return AssertionFailure() << "healthy queue: " << okw.message();
        AssertionResult qhw = QueueWorksAt(qh, hb.As<unsigned int*>() + kWordMarker,
                                           h + kWordMarker, kMarkerValue, kWorkMs);
        if (!qhw)
            return AssertionFailure() << "queue to hang: " << qhw.message();

        // The bystander's PM4 queue (its SDMA queue is not a CP HQD) plus our two. The
        // fixture's kfd/hqds parser counts one active CP HQD per user queue (it looks at
        // CP_HQD_ACTIVE bit 0 only); the parent verified that unit with the bystander.
        const unsigned int want = env.hqdsBase + (1 + 2);
        unsigned int seen = 0;
        AssertionResult q = HqdsSettleTo(env, want, kSettleMs,
                                         "setup: bystander PM4 queue + healthy + to-hang active",
                                         &seen);

        if (!q) {
            if (env.hws && seen > want)
                return AssertionFailure() << "reset lane misconfigured: " << seen << " active CP "
                       "HQD(s) with a baseline of " << env.hqdsBase << " and the bystander's, "
                       "the healthy and the to-hang queue expected (one HQD per queue, " << want
                       << " in all); something else is using the GPU. " << q.message();
            if (env.hws && seen < want)
                return AssertionFailure() << "queues not mapped by the HW scheduler: " << seen
                       << " of " << want << " expected active CP HQD(s) (baseline "
                       << env.hqdsBase << "; the bystander's queue included) - a queue created "
                       "and used successfully is missing from kfd/hqds; possible scheduler stall "
                       "after an earlier reset. " << q.message();
            return q;
        }
        unsigned int n = 0;
        AssertionResult cnt = QueueCount(env, &n);

        if (!cnt)
            return cnt;
        if (n != 2)
            return AssertionFailure() << "kfd/mqds shows " << n << " queue(s) for the victim "
                                      << "after setup, expected 2";
        if (useRange)
            haveEvicted = ReadEvictedMs(env.gpuId, getpid(), &evictedBefore);
        return AssertionSuccess();
    }

    // A WRITE_DATA on the healthy queue completes (a new value each call).
    AssertionResult OkWorks(unsigned int timeoutMs) {
        return QueueWorksAt(qok, OkGpu(), OkCpu(), 0x1000u + ++okSeq, timeoutMs);
    }

    // Wedge qh, then PLACE (not submit) env.hangPadDw filler dwords and a RELEASE_MEM that
    // writes the sentinel. HangByPreemptFail's bad packet has a header count one too high, so
    // the CP waits mid-packet for one more dword; a submit that makes the next dword visible
    // (a sentinel's header) completes the packet and un-wedges the queue, so the destroy or
    // eviction would preempt it cleanly and no reset would happen. Placed but unsubmitted,
    // the filler and the sentinel only become visible at the next submit (SubmitLate()),
    // which is after the reset, so the sentinel can run only if the reset queue is scheduled
    // again. Nothing may ring qh's doorbell between Hang() and the destroy/eviction. The
    // marker word is cleared so a ring that starts over is noticed too.
    AssertionResult Hang() {
        AssertionResult hung = env.hang(qh, &kernel);

        if (!hung)
            return hung;
        h[kWordMarker] = 0;

        bool ok = false;

        for (unsigned int i = 0; i < env.hangPadDw; i++) {
            PlaceOn(qh, RawDword(0x80000000), false, &ok);  // type-2 filler, one dword
            if (!ok)
                return AssertionFailure() << "placing the filler dword failed";
        }
        PlaceOn(qh, PM4ReleaseMemoryPacket(qh.GetFamilyId(), true,
                                           (uint64_t)(h + kWordSentinel), kSentinelValue),
                false, &ok);
        if (!ok)
            return AssertionFailure() << "placing the sentinel packet failed";
        return AssertionSuccess();
    }

    // Queue a RELEASE_MEM writing the late value on qh and ring the doorbell. This also
    // makes the filler and the sentinel placed by Hang() visible, so call it only after the
    // reset (it is the first doorbell of qh since the hang).
    AssertionResult SubmitLate() {
        return Submit(qh, PM4ReleaseMemoryPacket(qh.GetFamilyId(), true,
                                                 (uint64_t)(h + kWordLate), kLateValue));
    }

    VictimRig(const VictimRig&) = delete;
    VictimRig& operator=(const VictimRig&) = delete;
};

/* ---- children ------------------------------------------------------------- */

// Bystander of the per-queue tests: PM4 and SDMA progress loops, a HW exception
// watcher; answers 'c' (window check) until 'd'. It never gets an event: it owns no
// queue that is reset.
void RunBystander(const RaceEnv &env, ResetPeer &peer, unsigned int cmdMs, unsigned int stallMs) {
    HwExceptionWatcher watch(env.node);
    ASSERT_SUCCESS(watch.Status());
    ProgressLoop pm4(env.node, ProgressLoop::PM4, env.resetMs);
    ProgressLoop sdma(env.node, ProgressLoop::SDMA, env.resetMs);
    ASSERT_TRUE(pm4.Start()) << "bystander";
    ASSERT_TRUE(sdma.Start()) << "bystander";
    ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

    for (int step = 1;; step++) {
        char c = 0;

        ASSERT_TRUE(peer.Recv(&c, cmdMs)) << "bystander: no command from the parent within "
                                          << cmdMs << " ms (parent gone?)";
        if (c == CMD_DONE)
            break;
        ASSERT_EQ(CMD_CHECK, c) << "bystander: unexpected command '" << c << "'";
        ASSERT_TRUE(peer.Send(BystanderCheck("bystander", step, watch, pm4, sdma, stallMs)
                                  ? MSG_OK : MSG_FAILED)) << "parent gone";
    }
    pm4.Stop();
    sdma.Stop();
    HSAKMT_STATUS s1 = pm4.DestroyQueue(), s2 = sdma.DestroyQueue();
    EXPECT_SUCCESS(s1);  // a bystander's queues were never reset
    EXPECT_SUCCESS(s2);
}

// Log a victim's worst operation time and hand it to the parent through @worst.
void ReportWorst(const char *who, HSAuint64 worstMs, SharedMs *worst) {
    LOG() << who << ": worst destroy/mprotect/eviction call " << worstMs << " ms" << std::endl;
    worst->Set(worstMs);
}

// Victim of RaceDestroy: an EvictLoop evicts the process while qh is destroyed;
// @evictFirst picks which starts first, @jitterMs the gap between them.
// *noOverlap is set to 1 if the eviction loop did not overlap the destroy, else 0.
void RunVictimDestroy(const RaceEnv &env, ResetPeer &peer, unsigned int cmdMs,
                      unsigned int jitterMs, bool evictFirst, SharedMs *worst,
                      SharedMs *noOverlap) {
    VictimRig rig(env, true);
    ASSERT_TRUE(rig.Setup()) << "victim setup";
    ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";
    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_GO, cmdMs));
    ASSERT_TRUE(rig.Hang()) << "hanging the queue";

    bool ok = true;
    HSAuint64 worstMs = 0;
    EvictLoop loop(rig.range.Base(), rig.range.Bytes(), evictFirst ? 0 : jitterMs);
    // Rig.Setup() checked the victim has qok + qh; no snapshot between the jitter and the destroy.
    const unsigned int queuesBefore = 2;

    loop.Start();
    if (evictFirst) {
        ok = Expect("eviction loop start", loop.AwaitFirstCall(env.opMs)
                        ? AssertionSuccess() : AssertionFailure() << "no mprotect call began "
                          "within " << env.opMs << " ms") && ok;
        Delay(jitterMs);
    }
    ok = Expect("destroy of the hung queue",
                DestroyChecked(env, rig.qh, "qh", false, &worstMs, &queuesBefore)) && ok;
    const HSAuint64 destroyEndUs = MonoUs();

    // Let the eviction loop run a little after the destroy, then stop it (the range ends writable).
    Delay(100);
    loop.Stop();

    const EvictStats st = loop.Get();

    LOG() << "eviction loop: " << st.calls << " mprotect call(s), longest " << st.maxCallUs / 1000
          << " ms, first call began " << MonoStr(st.firstCallStartUs) << ", last ended "
          << MonoStr(st.lastEndUs) << " (monotonic); destroy returned at "
          << MonoStr(destroyEndUs) << std::endl;
    if (st.maxCallUs / 1000 > worstMs)
        worstMs = st.maxCallUs / 1000;
    ok = Expect("eviction loop", st.err == 0 ? AssertionSuccess()
                : AssertionFailure() << "an mprotect call failed: " << strerror(st.err)) && ok;
    ok = Expect("eviction loop", st.endedRw ? AssertionSuccess()
                : AssertionFailure() << "the range was not made writable again") && ok;
    ok = Expect("eviction loop", st.calls > 0 ? AssertionSuccess()
                : AssertionFailure() << "no mprotect call returned") && ok;
    ok = Expect("eviction loop", st.maxCallUs / 1000 <= env.opMs ? AssertionSuccess()
                : AssertionFailure() << "an mprotect call took " << st.maxCallUs / 1000
                  << " ms (limit " << env.opMs << " ms)") && ok;
    // Overlap: the loop's first call began before the destroy returned. It is guaranteed
    // (so enforced per iteration) when the loop starts first (evictFirst waits for its
    // first call) or on HWS. On MES with the destroy first, a destroy that returns fast
    // (before the loop's thread has started) is legitimate: only logged and counted, and
    // the parent fails the test if no iteration at all overlapped.
    const bool overlapped = st.firstCallStartUs != 0 && st.firstCallStartUs < destroyEndUs;

    noOverlap->Set(overlapped ? 0 : 1);
    if (!overlapped) {
        const std::string msg = "the eviction loop did not overlap the destroy: its first call "
                                "began at " + MonoStr(st.firstCallStartUs) +
                                ", the destroy returned at " + MonoStr(destroyEndUs);

        if (env.hws || evictFirst)
            ok = Expect("eviction loop", AssertionFailure() << msg) && ok;
        else
            LOG() << msg << " (not enforced for this iteration)" << std::endl;
    }

    const AssertionResult oneReset = ExpectOneReset(rig.watch, env.resetMs, env.node);

    if (!oneReset && evictFirst &&
        std::string(oneReset.message()).find("more than one reset event") != std::string::npos)
        ok = Expect("reset event of the victim",
                    AssertionFailure() << oneReset.message() << " (eviction first: the restore "
                    "may have mapped the reset queue again, see RaceEvict)") && ok;
    else
        ok = Expect("reset event of the victim", oneReset) && ok;
    ok = Expect("healthy queue after the reset and the evictions",
                rig.OkWorks(kRestoreMs)) && ok;
    ok = Expect("the reset queue must not run again", QhNeverRan(rig.h, kNoRunMs)) && ok;
    ok = Expect("reset queue mapped again",
                HqdsSettleTo(env, env.hqdsBase + (1 + 1), kSettleMs,
                "after the reset: bystander PM4 queue + healthy queue active")) && ok;

    unsigned long long evictedAfter = 0;

    if (rig.haveEvicted && ReadEvictedMs(env.gpuId, getpid(), &evictedAfter)) {
        LOG() << "evicted_ms " << rig.evictedBefore << " -> " << evictedAfter << std::endl;
        ok = Expect("evicted_ms", evictedAfter > rig.evictedBefore ? AssertionSuccess()
                    : AssertionFailure() << "the process was never evicted (evicted_ms stayed "
                      << evictedAfter << "): the mprotect trigger did not work") && ok;
    } else {
        LOG() << "evicted_ms is not readable here: skipping the eviction control" << std::endl;
    }
    ok = Expect("destroy of the healthy queue",
                DestroyChecked(env, rig.qok, "qok", false, &worstMs)) && ok;

    ReportWorst("victim", worstMs, worst);
    ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";
    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_DONE, cmdMs));
}

// Victim of RaceEvict: the victim evicts its own process while qh hangs, so the
// eviction resets the queue. Strict: see the header comment. Each mprotect() of the
// range (either direction) is an eviction followed by a restore about 1 ms later.
void RunVictimEvict(const RaceEnv &env, ResetPeer &peer, unsigned int cmdMs,
                    unsigned int jitterMs, SharedMs *worst) {
    VictimRig rig(env, true);
    ASSERT_TRUE(rig.Setup()) << "victim setup";
    ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";
    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_GO, cmdMs));
    ASSERT_TRUE(rig.Hang()) << "hanging the queue";

    bool ok = true;
    HSAuint64 worstMs = 0, ms = 0;
    const int rw = PROT_READ | PROT_WRITE;

    Delay(jitterMs);
    // The read-only call is the eviction: it preempts the hung queue and resets it. The
    // restore is queued about 1 ms later and succeeds even though the range is read-only
    // (it maps it read-only), so the process is not kept evicted by the range. Every
    // mprotect() of the populated page is its own eviction, including the read-write one
    // below: it must not reset the queue again (see the later checks).
    ok = Expect("eviction (read-only)",
                TimedMprotect(rig.range.Base(), rig.range.Bytes(), PROT_READ, env.opMs, &ms)) && ok;
    worstMs = std::max(worstMs, ms);
    // Exactly one reset, before the range is touched again: a queue that the restore mapped
    // again would be reset a second time by the next eviction.
    ok = Expect("reset during eviction", ExpectOneReset(rig.watch, env.resetMs, env.node)) && ok;
    ok = Expect("second eviction (read-write)",
                TimedMprotect(rig.range.Base(), rig.range.Bytes(), rw, env.opMs, &ms)) && ok;
    worstMs = std::max(worstMs, ms);
    ok = Expect("second reset during the read-write eviction: Qh was re-added after the "
                "restore (driver finding)", rig.watch.ExpectNone(kCheckQuietMs)) && ok;
    ok = Expect("restore after eviction", rig.OkWorks(kRestoreMs)) && ok;
    ok = Expect("reset queue Qh re-added after restore (driver finding: "
                "restore_process_queues_cpsch() re-activates it; QUEUE_IS_ACTIVE ignores is_reset)",
                HqdsSettleTo(env, env.hqdsBase + (1 + 1), kSettleMs,
                             "after the restore: bystander PM4 queue + healthy queue active"))
         && ok;
    ok = Expect("late submission", rig.SubmitLate()) && ok;
    ok = Expect("the reset queue must not run again", QhNeverRan(rig.h, kNoRunMs)) && ok;

    // A further eviction: a queue that was mapped again hangs it again and is reset again.
    ok = Expect("probe eviction (read-only)",
                TimedMprotect(rig.range.Base(), rig.range.Bytes(), PROT_READ, env.opMs, &ms)) && ok;
    LOG() << "probe eviction: the read-only call took " << ms << " ms (a reset queue that is "
          << "not mapped again makes it fast)" << std::endl;
    worstMs = std::max(worstMs, ms);
    ok = Expect("probe eviction (read-write)",
                TimedMprotect(rig.range.Base(), rig.range.Bytes(), rw, env.opMs, &ms)) && ok;
    worstMs = std::max(worstMs, ms);
    ok = Expect("second reset during the probe eviction: Qh was re-added after the restore "
                "(driver finding)", rig.watch.ExpectNone(kCheckQuietMs)) && ok;
    ok = Expect("healthy queue after the probe eviction", rig.OkWorks(kRestoreMs)) && ok;

    unsigned long long evictedAfter = 0;

    if (rig.haveEvicted && ReadEvictedMs(env.gpuId, getpid(), &evictedAfter)) {
        LOG() << "evicted_ms " << rig.evictedBefore << " -> " << evictedAfter << std::endl;
        ok = Expect("evicted_ms", evictedAfter > rig.evictedBefore ? AssertionSuccess()
                    : AssertionFailure() << "the process was never evicted (evicted_ms stayed "
                      << evictedAfter << ")") && ok;
    } else {
        LOG() << "evicted_ms is not readable here: skipping the eviction control" << std::endl;
    }
    ok = Expect("destroy of the reset queue",
                DestroyChecked(env, rig.qh, "qh", false, &worstMs)) && ok;
    ok = Expect("destroying the reset queue reset it again",
                rig.watch.ExpectNone(kCheckQuietMs)) && ok;
    ok = Expect("destroy of the healthy queue",
                DestroyChecked(env, rig.qok, "qok", false, &worstMs)) && ok;

    ReportWorst("victim", worstMs, worst);
    ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";
    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_DONE, cmdMs));
}

// Bystander of the full-reset test: like RunBystander() until 'w'. Then it ends its
// window and stops both loops before the reset (it revokes the process's doorbell mappings,
// so a store from a loop would raise SIGBUS), and waits for the reset's events.
void RunFullResetBystander(const RaceEnv &env, ResetPeer &peer, unsigned int cmdMs,
                           unsigned int fullMs, unsigned int stallMs, unsigned int resetNodes) {
    HwExceptionWatcher watch(env.node);
    ASSERT_SUCCESS(watch.Status());
    ProgressLoop pm4(env.node, ProgressLoop::PM4, env.resetMs);
    ProgressLoop sdma(env.node, ProgressLoop::SDMA, env.resetMs);
    ASSERT_TRUE(pm4.Start()) << "bystander";
    ASSERT_TRUE(sdma.Start()) << "bystander";
    ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

    ASSERT_TRUE(ExpectCommand(peer, "bystander", CMD_WATCH, cmdMs));
    // All copies so far were verified by the loops, and no event reached us.
    bool ok = BystanderCheck("bystander", 1, watch, pm4, sdma, stallMs);

    pm4.Stop();
    sdma.Stop();
    ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

    ok = Expect("full reset event of the bystander",
                ExpectFullReset(watch, env.resetMs, resetNodes)) && ok;
    ASSERT_TRUE(ExpectCommand(peer, "bystander", CMD_PROBE, fullMs));
    ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

    ASSERT_TRUE(ExpectCommand(peer, "bystander", CMD_DONE, fullMs));
    // Reset with the GPU: the results are logged, not judged. A destroy that failed but
    // freed the queue (-EIO) must not be repeated by the destructors: the process has no
    // queue left, or fewer, then.
    const HSAKMT_STATUS s1 = pm4.DestroyQueue();
    const HSAKMT_STATUS s2 = sdma.DestroyQueue();

    LOG() << "bystander: destroying the PM4 queue returned " << s1 << ", the SDMA queue " << s2
          << std::endl;
    if (s1 != HSAKMT_STATUS_SUCCESS || s2 != HSAKMT_STATUS_SUCCESS) {
        unsigned int n = 99;

        if (QueueCount(env, &n) && n == 0) {
            if (s1 != HSAKMT_STATUS_SUCCESS)
                pm4.Forget();
            if (s2 != HSAKMT_STATUS_SUCCESS)
                sdma.Forget();
        }
    }
}

// Victim of RaceDestroyDuringFullReset: hangs qh, then waits for the parent's go and
// an offset byte (10 ms units: how long the parent's snapshot took, so the destroys land
// around the start of the reset), destroys qh and qok, and checks the reset's events.
void RunFullResetVictim(const RaceEnv &env, ResetPeer &peer, unsigned int cmdMs,
                        unsigned int fullMs, unsigned int jitterMs, unsigned int resetNodes,
                        SharedMs *worst, SharedMs *destroyStartUs, SharedMs *destroyEndUs) {
    VictimRig rig(env, false);
    ASSERT_TRUE(rig.Setup()) << "victim setup";
    ASSERT_TRUE(rig.Hang()) << "hanging the queue";
    ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_GO, cmdMs));
    char offset = 0;
    ASSERT_TRUE(peer.Recv(&offset, cmdMs)) << "victim: no offset byte from the parent";

    bool ok = true;
    HSAuint64 worstMs = 0;
    const unsigned int waitMs = (unsigned int)(unsigned char)offset * kOffsetUnitMs + jitterMs;

    Delay(waitMs);
    LOG() << "victim: destroying from " << MonoStr(MonoUs()) << " (monotonic), " << waitMs
          << " ms after the go (offset " << (unsigned int)(unsigned char)offset * kOffsetUnitMs
          << " ms + jitter " << jitterMs << " ms)" << std::endl;
    // No snapshot (kfd/debugfs reads) while the reset runs: the destroys are only timed.
    bool eioH = false, eioOk = false;

    destroyStartUs->Set(MonoUs());  // for the parent's overlap check
    ok = Expect("destroy of the hung queue",
                TimedDestroyOnly(env, rig.qh, "qh", &eioH, &worstMs)) && ok;
    destroyEndUs->Set(MonoUs());
    ok = Expect("destroy of the healthy queue",
                TimedDestroyOnly(env, rig.qok, "qok", &eioOk, &worstMs)) && ok;
    ok = Expect("full reset event of the victim", ExpectFullReset(rig.watch, env.resetMs,
                                                                   resetNodes)) && ok;

    ReportWorst("victim", worstMs, worst);
    ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

    // Nothing the hung queue was to do ever ran. No doorbell is rung: the reset revoked
    // the mapping (SIGBUS) and nothing would run.
    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_PROBE, fullMs));
    // The parent confirmed the reset has finished. No queue survives it (a destroy that
    // failed with EIO freed its queue).
    unsigned int n = 99;
    AssertionResult q = QueueCount(env, &n);

    ok = Expect("queues after the full reset", q) && ok;
    if (q && n != 0)
        ok = Expect("queues after the full reset", AssertionFailure() << "the victim still has "
                    << n << " queue(s)") && ok;
    if (q && n == 0) {
        // The kernel freed those queues: the destructors must not destroy them again.
        if (eioH)
            rig.qh.Forget();
        if (eioOk)
            rig.qok.Forget();
    }
    ok = Expect("the hung queue must not run", QhNeverRan(rig.h, 0)) && ok;
    ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

    ASSERT_TRUE(ExpectCommand(peer, "victim", CMD_DONE, fullMs));
}

}  // namespace

/*
 * The tests are in the KFDResetRaceTest test case, built on a fixture derived from
 * KFDResetTest that adds the shared parent flows: they are used by several tests and
 * need the fixture's protected members, so they are methods of this class.
 */
class KFDResetRaceTest : public KFDResetTest {
 protected:
    enum class Kind { Destroy, Evict };

    // The environment the children need.
    void FillEnv(RaceEnv *env, bool noCwsr, unsigned int preemptMs);
    // RaceDestroy / RaceEvict with or without CWSR (see the header comment).
    void RunPerQueueRace(Kind kind, bool noCwsr);
    // RaceDestroyDuringFullReset with or without CWSR.
    void RunFullResetRace(bool noCwsr);
};

void KFDResetRaceTest::FillEnv(RaceEnv *env, bool noCwsr, unsigned int preemptMs) {
    const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);

    env->node = m_Node;
    env->resetMs = ResetTimeoutMs();
    env->opMs = OpLimitMs(preemptMs);
    env->gpuId = props ? props->KFDGpuID : 0;
    env->hws = Scheduler() == QueueScheduler::Hws;
    env->pipeResets = 0;
    env->hqdsBase = m_Baseline.activeCpHqds;
    LOG() << "active CP HQDs at the start (baseline): " << env->hqdsBase << std::endl;
    // The bad packet of HangByPreemptFail is one dword short (see VictimRig::Hang()); the
    // endless kernel is a complete dispatch and needs no filler.
    env->hangPadDw = noCwsr ? 0 : 1;
    env->hang = [this, noCwsr](PM4Queue &q, EndlessKernel *kernel) {
        return noCwsr ? HangByEndlessKernel(q, kernel) : HangByPreemptFail(q);
    };
    env->snap = [this](ResetSnapshot *s) { return TakeSnapshot(s); };
}

void KFDResetRaceTest::RunPerQueueRace(Kind kind, bool noCwsr) {
    const char *name = kind == Kind::Destroy ? "RaceDestroy" : "RaceEvict";

    ASSERT_TRUE(Require(NEED_PER_QUEUE_RESET | (noCwsr ? (unsigned)NEED_CWSR_DISABLED : 0u)));

    // The eviction trigger is a GPU_ALWAYS_MAPPED SVM range, which KFD refuses on a
    // stall-on-fault node.
    const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);
    ASSERT_NOTNULL(props);
    if (props->Capability2.ui32.StallOnRetryFault)
        FAIL() << "cannot run on a node in recoverable-fault mode (StallOnRetryFault): node "
               << m_Node << " refuses HSA_SVM_FLAG_GPU_ALWAYS_MAPPED, and " << name
               << " has no way to evict the process here";

    unsigned int iterations = 0;
    bool iterationsSet = false;
    uint32_t seed = 0;

    ASSERT_TRUE(RaceIterationsFromEnv(&iterations, &iterationsSet));
    ASSERT_TRUE(RaceSeedFromEnv(&seed));

    ExpectReset(ResetScope::PerQueue);
    if (Scheduler() == QueueScheduler::Mes) {
        // evict_process_queues_cpsch(), MES only; the messages of an eviction that races a
        // reset. Verify on the first MES run.
        AllowDmesg("^amdgpu [0-9a-f:.]+: Failed to evict queue \\d+$");
        AllowDmesg("^amdgpu [0-9a-f:.]+: Failed to evict queues of pasid 0x[0-9a-f]+$");
    }

    unsigned int preemptMs = kDefaultPreemptionMs;
    const bool known = ReadPreemptionTimeoutMs(&preemptMs);
    RaceEnv env;

    FillEnv(&env, noCwsr, preemptMs);

    const unsigned int victimMs = VictimTimeoutMs(env.resetMs, env.opMs);
    const unsigned int cmdMs = CommandTimeoutMs(env.resetMs, env.opMs);
    // A bystander may wait for the preemption of a hung queue behind a destroy and again
    // behind an eviction (see OpLimitMs()); on MES the bystander stall limit (2 s) applies.
    const unsigned int stallMs = env.hws ? 2 * preemptMs + kHwsMarginMs : kSpecStallMs;

    LOG() << name << ": " << iterations << " iteration(s) (KFDTEST_RESET_RACE_ITERATIONS "
          << (iterationsSet ? "set" : "unset, default") << "), seed " << seed
          << " (replay: KFDTEST_RESET_RACE_SEED=" << seed << ")" << std::endl;
    // Measured on gfx950 with 9000 ms: RaceDestroy 15.7 s, RaceEvict 29 s per iteration
    // (about 1 and 3 preemption timeouts plus a few seconds).
    const HSAuint64 iterMs = kind == Kind::Destroy ? preemptMs + 7000 : 3 * preemptMs + 2000;

    LOG() << "queue_preemption_timeout_ms " << preemptMs << (known ? "" : " (unreadable: KFD "
          "default)") << ", operation limit " << env.opMs << " ms, bystander stall limit "
          << stallMs << " ms; one iteration takes about " << iterMs / 1000
          << " s, so about " << (unsigned long long)iterations * iterMs / 60000
          << " min in all" << std::endl;

    std::mt19937 rng(seed);
    SharedMs worst;
    SharedMs noOverlap;  // RaceDestroy: 1 if the iteration's eviction loop missed the destroy
    ASSERT_TRUE(worst.Ok() && noOverlap.Ok()) << "cannot map shared memory";

    // Never signalled: the parent owns no queue.
    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *b = SpawnChild([env, cmdMs, stallMs](ResetPeer &peer) {
        RunBystander(env, peer, cmdMs, stallMs);
    });
    ASSERT_NOTNULL(b);
    ASSERT_TRUE(AwaitReady(b->peer, "bystander", ChildWaitTimeoutMs()));
    ASSERT_TRUE(CheckHqdUnit(env));

    HSAuint64 testWorstMs = 0;
    unsigned int missedOverlap = 0;  // RaceDestroy iterations without an overlap
    bool unplannedFullReset = false;
    bool xccDesync = false;
    unsigned int done = 0;

    // Does a per-queue reset escalate to a MEC pipe reset? On gfx950 HWS it does, every
    // time ("Attempting pipe reset on XCC 0 pipe id 0", about (preempt-ms - 900) / 2 after
    // "Queue preemption failed"), and repeated pipe resets can desync the per-XCC HW
    // schedulers. kgd_gfx_v9_hqd_reset() prints that line with pr_debug(), so it is in the
    // kernel log only with dynamic debug enabled for amdgpu_amdkfd_gfx_v9.c; without it the
    // gap between "Queue preemption failed" and "... is reset" (own timestamps) is used. As
    // a KERN_DEBUG record the line is never flagged by the fixture's kernel log check.
    KmsgTap tap;
    unsigned int pipeResets = 0;
    bool pipeStringSeen = false;
    // Half of the expected escalation delay: a reset that does not escalate shows a gap
    // near 0, one that does about (preempt-ms - 900) / 2 (4053 ms measured with 9000 ms).
    const HSAuint64 slowGapUs = preemptMs > 900 ? (HSAuint64)(preemptMs - 900) / 4 * 1000 : 0;
    auto resetsNote = [&pipeResets]() {
        return " (" + std::to_string(pipeResets) + " pipe reset(s) so far)";
    };

    // Checks the per-XCC scheduler state (HWS only) and marks the run on a desync. Also
    // used when the victim failed before the iteration ran: that is where a desync (queues
    // not mapped by the HW scheduler) shows up first, and the parent must not skip the check.
    // Returns true on a desync.
    auto checkXccInStep = [&](unsigned int it) {
        if (!env.hws || xccDesync)
            return false;

        bool checked = false;
        AssertionResult inStep = XccSchedulersInStep(env.gpuId, kXccSettleMs, &checked);

        if (!inStep) {
            ADD_FAILURE() << "iteration " << it << ": " << inStep.message() << resetsNote();
            xccDesync = true;
            // The device may have silently lost queues, which the kernel log does not
            // show, so later tests in this invocation must not run on it.
            MarkRunUntrustworthy(std::string("an XCC scheduler desync during ") + name + " iteration " +
                                 std::to_string(it));
            return true;
        }
        if (!checked && it == 1)
            LOG() << "per-XCC HIQ check skipped: " << XccDiagnosis(env.gpuId) << std::endl;
        return false;
    };

    for (unsigned int it = 1; it <= iterations; it++) {
        if (HasFailure()) {
            LOG() << "stopping after " << done << " iteration(s): an earlier one failed"
                  << std::endl;
            break;
        }
        // Always draw both, so the sequence of a seed does not depend on the test.
        const unsigned int jitterMs = (unsigned int)(rng() % (kMaxJitterMs + 1));
        const bool evictFirst = (rng() & 1) != 0;
        SharedMs *w = &worst;
        SharedMs *no = &noOverlap;
        const HSAuint64 startUs = MonoUs();

        LOG() << name << " iteration " << it << "/" << iterations << ": jitter " << jitterMs
              << " ms" << (kind == Kind::Destroy ? (evictFirst ? ", eviction first"
                                                                : ", destroy first") : "")
              << ", started " << MonoStr(startUs) << " (monotonic)" << std::endl;
        worst.Set(0);
        noOverlap.Set(0);

        env.pipeResets = pipeResets;  // children get a copy, for their failure messages
        Child *v = SpawnChild([env, kind, cmdMs, jitterMs, evictFirst, w, no](ResetPeer &peer) {
            if (kind == Kind::Destroy)
                RunVictimDestroy(env, peer, cmdMs, jitterMs, evictFirst, w, no);
            else
                RunVictimEvict(env, peer, cmdMs, jitterMs, w);
        });
        ASSERT_NOTNULL(v);
        const pid_t victimPid = v->pid;

        AssertionResult victimReady = AwaitReady(v->peer, "victim", ChildWaitTimeoutMs());
        AssertionResult victimGo = victimReady ? Command(v->peer, "victim", CMD_GO, victimMs)
                                               : victimReady;

        if (!victimGo) {
            // A victim that fails in VictimRig::Setup is where an XCC scheduler desync shows
            // up ("queues not mapped by the HW scheduler"). Returning here would skip the
            // per-XCC check and MarkRunUntrustworthy() below, so run them first.
            ADD_FAILURE() << "iteration " << it << ": " << victimGo.message();
            EXPECT_TRUE(ReapChild(v)) << "victim: see the child's failures above";
            checkXccInStep(it);
            break;
        }
        bool bystanderFailed = false;
        ASSERT_TRUE(Command(b->peer, "bystander", CMD_CHECK, ChildWaitTimeoutMs(),
                            &bystanderFailed));
        if (bystanderFailed)
            ADD_FAILURE() << "iteration " << it
                          << ": the bystander reported a failed check (see its log)";
        EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "the parent owns no queue";

        // The reset must have been a per-queue one.
        std::string line;
        if (WaitForDmesg("GPU reset begin|GPU reset\\(\\d+\\)", 0, &line)) {
            ADD_FAILURE() << "iteration " << it << ": unplanned full GPU reset: " << line;
            unplannedFullReset = true;
            // The parent's KFD process may cross this driver-initiated full reset. TearDown()
            // also catches it from the kernel log, but only once the reset has completed, so
            // mark the run here as well (the first reason wins).
            MarkRunUntrustworthy(std::string("an unplanned full GPU reset during ") + name + " iteration " +
                                 std::to_string(it));
            LOG() << "a full reset revokes the bystander's doorbell mappings; the bystander may die "
                  << "(SIGBUS on the revoked mappings) as a consequence: its failure is "
                  << "secondary to this one" << std::endl;
            ASSERT_TRUE(v->peer.Send(CMD_DONE)) << "victim gone";
            EXPECT_TRUE(ReapChild(v)) << "victim: see the child's failures above";
            break;
        }
        // Exactly one process was reset: the victim. The kernel names it by tgid.
        AssertionResult got = WaitForDmesg("Queues reset on process", 5000, &line);

        if (!got) {
            ADD_FAILURE() << "iteration " << it << ": no \"Queues reset on process\" message: "
                          << got.message() << resetsNote();
        } else {
            if (line.find(" tid " + std::to_string(victimPid) + " ") == std::string::npos)
                ADD_FAILURE() << "iteration " << it << ": the reset was reported for another "
                              << "process than the victim " << victimPid << ": " << line
                              << resetsNote();
            std::string more;

            if (WaitForDmesg("Queues reset on process", 0, &more)) {
                if (more.find(" tid " + std::to_string(victimPid) + " ") != std::string::npos)
                    ADD_FAILURE() << "iteration " << it << ": a second reset of the victim "
                                  << (kind == Kind::Destroy
                                      ? (evictFirst ? "(eviction first: the restore may have "
                                                      "mapped the reset queue again, see "
                                                      "RaceEvict)" : "")
                                      : "(the reset queue was mapped again after the restore; "
                                        "driver finding)")
                                  << ": " << more << resetsNote();
                else
                    ADD_FAILURE() << "iteration " << it << ": more than one process was reset: "
                                  << more << resetsNote();
            }
        }

        ASSERT_TRUE(v->peer.Send(CMD_DONE)) << "victim gone";
        EXPECT_TRUE(ReapChild(v)) << "victim: see the child's failures above";

        // The victim's KFD process must be gone before the next one starts.
        const HSAuint64 deadline = MonoUs() + 10000000;

        for (;;) {
            ResetSnapshot s;
            AssertionResult snap = TakeSnapshot(&s);

            if (!snap) {
                ADD_FAILURE() << "iteration " << it << ": " << snap.message() << resetsNote();
                break;
            }
            if (!s.kfdProcesses.count(victimPid))
                break;
            if (MonoUs() >= deadline) {
                ADD_FAILURE() << "iteration " << it << ": the victim " << victimPid
                              << " still has a KFD process 10 s after it exited" << resetsNote();
                break;
            }
            Delay(100);
        }

        // Did this iteration's reset escalate to a pipe reset? WaitForDmesg() consumes the
        // records it matches, but only those of its own regex ("Queues reset on process" is
        // counted separately above).
        {
            std::string pl;
            unsigned int viaString = 0;

            if (WaitForDmesg("Attempting pipe reset on XCC \\d+ pipe id \\d+", 500, &pl)) {
                do {
                    viaString++;
                    LOG() << "kernel log: " << pl << std::endl;
                } while (WaitForDmesg("Attempting pipe reset on XCC \\d+ pipe id \\d+", 0, &pl));
            }
            tap.Poll();
            const unsigned int viaGap = tap.TakeSlowResets(slowGapUs);

            if (viaString) {
                pipeStringSeen = true;
                pipeResets += viaString;
            } else if (!pipeStringSeen && tap.Ok() && slowGapUs > 0) {
                pipeResets += viaGap;
                if (it == 1)
                    LOG() << "no \"Attempting pipe reset\" line in the kernel log (pr_debug: "
                          << "needs dynamic debug for amdgpu_amdkfd_gfx_v9.c); counting resets "
                          << "that took at least " << slowGapUs / 1000 << " ms from \"Queue "
                          << "preemption failed\" to \"is reset\" instead" << std::endl;
            }
            LOG() << "iteration " << it << ": " << (viaString ? viaString : viaGap)
                  << " pipe reset(s) this iteration, " << pipeResets << " pipe resets so far"
                  << std::endl;
        }

        // The XCC schedulers must be in step again once the victim is gone: every HIQ idle
        // (rptr == wptr, PROCESSING_IB 0) and every XCC mapping the same queues. Nothing is
        // recovered here; the fixture's TearDown and leak checks run, and KFDResetTest.
        // SmokeGpuRecoverFullReset (a full reset, see README) restores the device.
        if (checkXccInStep(it))
            break;

        const HSAuint64 worstMs = worst.Get();

        testWorstMs = std::max(testWorstMs, worstMs);
        if (kind == Kind::Destroy && noOverlap.Get() != 0)
            missedOverlap++;
        done++;
        LOG() << name << " iteration " << it << " took " << (MonoUs() - startUs) / 1000
              << " ms, worst destroy/mprotect/eviction call " << worstMs << " ms" << std::endl;
    }

    ASSERT_TRUE(b->peer.Send(CMD_DONE)) << "bystander gone";
    EXPECT_TRUE(ReapChild(b)) << "bystander: see the child's failures above";
    LOG() << name << ": " << done << " iteration(s), seed " << seed << ", worst destroy/mprotect/"
          << "eviction call " << testWorstMs << " ms (limit " << env.opMs << " ms)" << std::endl;

    if (kind == Kind::Destroy && done > 0 && missedOverlap == done)
        ADD_FAILURE() << name << ": the eviction loop overlapped the destroy in none of the "
                      << done << " iteration(s): the race was never exercised";
    if (kind == Kind::Destroy)
        LOG() << name << ": " << (done - std::min(done, missedOverlap)) << " of " << done
              << " iteration(s) overlapped the destroy and the eviction loop" << std::endl;

    LOG() << name << ": " << pipeResets << " pipe resets in all" << std::endl;

    // No full reset happened, so the parent may check the device itself. Not after an XCC
    // scheduler desync: the device may have lost queues silently and the check could hang.
    if (!unplannedFullReset && !xccDesync) {
        EXPECT_TRUE(DeviceUsable(m_Node));
    }
}

void KFDResetRaceTest::RunFullResetRace(bool noCwsr) {
    const char *name = noCwsr ? "RaceDestroyDuringFullReset_NoCwsr" : "RaceDestroyDuringFullReset";

    // The victim's hang needs per-queue reset support, as in EventScopeFullReset.
    ASSERT_TRUE(Require(NEED_GPU_RECOVERY | NEED_PER_QUEUE_RESET |
                        (noCwsr ? (unsigned)NEED_CWSR_DISABLED : 0u)));

    unsigned int iterations = 0;
    bool iterationsSet = false;
    uint32_t seed = 0;

    ASSERT_TRUE(RaceIterationsFromEnv(&iterations, &iterationsSet));
    ASSERT_TRUE(RaceSeedFromEnv(&seed));

    // Full also allows the messages of a per-queue reset (see ExpectReset()).
    ExpectReset(ResetScope::Full);
    // pqm_destroy_queue(): a destroy that raced the reset and returned -EIO (-5).
    AllowDmesg("Pasid 0x[0-9a-f]+ destroy queue \\d+ failed, ret -5$");

    unsigned int preemptMs = kDefaultPreemptionMs;
    ReadPreemptionTimeoutMs(&preemptMs);
    RaceEnv env;

    FillEnv(&env, noCwsr, preemptMs);

    const unsigned int cmdMs = CommandTimeoutMs(env.resetMs, env.opMs);
    const unsigned int fullMs = FullResetCommandTimeoutMs(env.resetMs);
    const unsigned int stallMs = env.hws ? 2 * preemptMs + kHwsMarginMs : kSpecStallMs;
    // Computed before forking: children must not touch the topology.
    const unsigned int resetNodes = ResetDomainNodes(m_NodeInfo, m_Node);

    LOG() << name << ": seed " << seed << " (replay: KFDTEST_RESET_RACE_SEED=" << seed << ")"
          << std::endl;
    if (iterationsSet)
        LOG() << "KFDTEST_RESET_RACE_ITERATIONS is ignored here: a full reset ends the use of "
              << "the device in this process, so there is one iteration per invocation; loop "
              << "in the shell (see README.txt)" << std::endl;

    std::mt19937 rng(seed);
    const unsigned int jitterMs = (unsigned int)(rng() % (kMaxJitterMs + 1));
    (void)rng();  // the lead of the per-queue tests: drawn so the sequence matches
    SharedMs worst;
    ASSERT_TRUE(worst.Ok()) << "cannot map shared memory";
    SharedMs destroyStart, destroyEnd;  // the victim's qh destroy, MonoUs()
    ASSERT_TRUE(destroyStart.Ok() && destroyEnd.Ok()) << "cannot map shared memory";
    SharedMs *w = &worst;
    SharedMs *ds = &destroyStart;
    SharedMs *de = &destroyEnd;

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *b = SpawnChild([env, cmdMs, fullMs, stallMs, resetNodes](ResetPeer &peer) {
        RunFullResetBystander(env, peer, cmdMs, fullMs, stallMs, resetNodes);
    });
    ASSERT_NOTNULL(b);
    ASSERT_TRUE(AwaitReady(b->peer, "bystander", ChildWaitTimeoutMs()));
    ASSERT_TRUE(CheckHqdUnit(env));
    Child *v = SpawnChild([env, cmdMs, fullMs, jitterMs, resetNodes, w, ds, de](ResetPeer &peer) {
        RunFullResetVictim(env, peer, cmdMs, fullMs, jitterMs, resetNodes, w, ds, de);
    });
    ASSERT_NOTNULL(v);
    ASSERT_TRUE(AwaitReady(v->peer, "victim", ChildWaitTimeoutMs()));
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "the parent owns no queue";

    // The bystander ends its window and stops its loops: the reset revokes doorbells.
    bool bystanderFailed = false;
    ASSERT_TRUE(Command(b->peer, "bystander", CMD_WATCH, ChildWaitTimeoutMs(),
                        &bystanderFailed));
    if (bystanderFailed)
        ADD_FAILURE() << "the bystander reported a failed check before the reset (see its log)";

    // The reset starts about as long after this as a snapshot takes (ForceFullReset()
    // takes one first); the victim waits that long (in 10 ms units) before it destroys.
    // An approximate window: a hook in ForceFullReset() that fires when the reset starts
    // would make it exact (follow-up, fixture change).
    ResetSnapshot snap;
    const HSAuint64 t0 = MonoUs();

    ASSERT_TRUE(TakeSnapshot(&snap));
    const unsigned int snapMs = (unsigned int)((MonoUs() - t0) / 1000);
    const unsigned int units = std::min(255u, (snapMs + kOffsetUnitMs - 1) / kOffsetUnitMs);

    LOG() << "snapshot took " << snapMs << " ms: the victim destroys " << units * kOffsetUnitMs
          << " ms (+ jitter " << jitterMs << " ms) after the go" << std::endl;
    ASSERT_TRUE(v->peer.Send(CMD_GO)) << "victim gone";
    ASSERT_TRUE(v->peer.Send((char)units)) << "victim gone";

    HSAuint64 elapsedMs = 0;
    const HSAuint64 resetCallUs = MonoUs();
    LOG() << "go sent at " << MonoStr(resetCallUs) << " (monotonic)" << std::endl;
    ASSERT_TRUE(ForceFullReset(FullResetMethod::GpuRecover, &elapsedMs));
    const HSAuint64 resetReturnUs = MonoUs();
    LOG() << "Full reset took " << elapsedMs << " ms" << std::endl;

    // Waiting on events is not GPU work, so the parent may do it after the reset.
    EXPECT_TRUE(ExpectFullReset(parentWatch, env.resetMs, resetNodes)) << "parent";

    // ForceFullReset() consumed the kernel log record of the reset it triggered, so any
    // further "GPU reset(N)" record is a second reset.
    // amdgpu prints "GPU reset(N) succeeded!" for each device of an XGMI hive: only this
    // device's record counts (dev_info prefix "amdgpu <bdf>: ").
    std::string secondReset;
    const HsaNodeProperties *nodeProps = m_NodeInfo.GetNodeProperties(m_Node);
    ASSERT_NOTNULL(nodeProps);
    char bdf[32];  // as the fixture builds m_PciBdf
    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x", nodeProps->Domain,
             (nodeProps->LocationId >> 8) & 0xff, (nodeProps->LocationId >> 3) & 0x1f,
             nodeProps->LocationId & 0x7);
    std::string bdfRe;
    for (const char *c = bdf; *c; c++) {
        if (*c == '.')
            bdfRe += '\\';
        bdfRe += *c;
    }

    const std::string secondRe = "amdgpu " + bdfRe + ": GPU reset\\(\\d+\\)";
    const char *secondMsg = "a second GPU reset followed (a destroy whose preemption wait was "
                            "cut short by the reset may have called kfd_hws_hang()); driver "
                            "finding: ";

    if (WaitForDmesg(secondRe, env.resetMs, &secondReset))
        ADD_FAILURE() << secondMsg << secondReset;

    bool victimFailed = false;
    ASSERT_TRUE(AwaitReply(v->peer, "victim", CMD_GO, fullMs, &victimFailed));
    if (victimFailed)
        ADD_FAILURE() << "the victim reported a failed check around the reset (see its log)";

    // Did the destroy of qh really overlap the reset? ForceFullReset() takes a snapshot
    // before it triggers the reset (about snapMs, as measured above), so the trigger is
    // taken to start at resetCallUs + snapMs; the reset ends when the call returns. This is
    // an approximation (a hook in ForceFullReset() would make it exact). Logged only: a
    // run that missed the reset does not fail (pending a decision whether it should).
    {
        const HSAuint64 dStart = destroyStart.Get();
        const HSAuint64 dEnd = destroyEnd.Get();
        const HSAuint64 trigUs = resetCallUs + (HSAuint64)snapMs * 1000;
        const bool overlap = dStart != 0 && dEnd != 0 && dStart <= resetReturnUs
                             && dEnd >= trigUs;

        LOG() << "destroy of qh [" << MonoStr(dStart) << ".." << MonoStr(dEnd)
              << "] vs reset [" << MonoStr(trigUs) << ".." << MonoStr(resetReturnUs)
              << "]: destroy overlapped the reset: " << (overlap ? "yes" : "no")
              << (dStart == 0 || dEnd == 0 ? " (victim reported no times)"
                  : dStart < trigUs ? " (started before)" : " (started after)")
              << std::endl;
    }
    // The reset is over: both children check the state it left.
    ASSERT_TRUE(Command(v->peer, "victim", CMD_PROBE, fullMs, &victimFailed));
    if (victimFailed)
        ADD_FAILURE() << "the victim reported a failed probe after the reset (see its log)";
    bool bystanderProbeFailed = false;
    ASSERT_TRUE(Command(b->peer, "bystander", CMD_PROBE, fullMs, &bystanderProbeFailed));
    if (bystanderProbeFailed)
        ADD_FAILURE() << "the bystander reported a failed probe after the reset (see its log)";
    // The probes took a while: a second reset may have started meanwhile.
    if (secondReset.empty() && WaitForDmesg(secondRe, 0, &secondReset))
        ADD_FAILURE() << secondMsg << secondReset;
    LOG() << name << ": worst destroy call " << worst.Get() << " ms (limit " << env.opMs << " ms)"
          << std::endl;

    ASSERT_TRUE(v->peer.Send(CMD_DONE)) << "victim gone";
    ASSERT_TRUE(b->peer.Send(CMD_DONE)) << "bystander gone";
    EXPECT_TRUE(ReapChild(v)) << "victim: see the child's failures above";
    EXPECT_TRUE(ReapChild(b)) << "bystander: see the child's failures above";
    // ForceFullReset() already checked the device from a fresh child; the parent does
    // no GPU work after the reset.
}

/**
 * KFDResetRaceTest.RaceDestroy
 *
 * Destroy a hung queue while the process is evicted in a loop from another thread.
 * Both paths take the queue manager lock and either may be the one that resets the
 * queue. Children: a bystander with PM4 and SDMA progress loops, and per iteration a
 * victim with a healthy queue (writing into a GPU_ALWAYS_MAPPED SVM range) and a queue that hangs.
 * The victim's eviction thread mprotect()s the range read-only and read-write in a
 * loop; a random lead (and a jitter) picks whether the eviction or the destroy starts
 * first.
 *   Victim: the destroy returns success and leaves one queue; the loop made calls, none
 *           failed, each within the operation limit, and its first call began before the
 *           destroy returned; exactly one reset event (GPU_HANG, MemoryLost); the
 *           healthy queue works again once the range is writable; the reset queue
 *           never runs (marker, sentinel behind the bad packet, nothing) and its HQD is
 *           not active (HWS); evicted_ms grew; the healthy queue is destroyed.
 *   Parent: exactly one "Queues reset on process" message, for the victim; no event for
 *           the parent; the bystander saw no event and never stalled longer than two
 *           preemption timeouts (+ 2 s) on HWS; no full reset.
 * Repeats KFDTEST_RESET_RACE_ITERATIONS times with a seed (see the header comment).
 * Needs per-queue reset and a node without stall-on-retry-fault (GPU_ALWAYS_MAPPED).
 */
TEST_F(KFDResetRaceTest, RaceDestroy) {
    TEST_START(TESTPROFILE_RUNALL);

    RunPerQueueRace(Kind::Destroy, false);

    TEST_END
}

/**
 * KFDResetRaceTest.RaceEvict
 *
 * Evict the process while its queue hangs, so the eviction (not a destroy) is what
 * resets the queue, then let it be restored. The victim mprotect()s its range
 * read-only and read-write once; each call evicts the process synchronously and the
 * restore follows about 1 ms later, even while the range is read-only.
 *   Victim: exactly one reset event; the healthy queue works after the restore; the reset
 *           queue is not active again (HWS) and never runs; a second (probe) eviction
 *           resets nothing; evicted_ms grew; destroying the reset queue resets nothing.
 * EXPECTED TO FAIL on kernels where restoring a process maps its reset queue again:
 * restore_process_queues_cpsch() decides "active" with QUEUE_IS_ACTIVE(), which ignores
 * is_reset, so the queue is back in the runlist and a later eviction resets it again.
 * That failure is the finding, so the check is never weakened. Stays in the reset
 * profile for that reason (like EventScopeAfterOwnReset).
 * Same iterations, seed and requirements as RaceDestroy.
 */
TEST_F(KFDResetRaceTest, RaceEvict) {
    TEST_START(TESTPROFILE_RUNALL);

    RunPerQueueRace(Kind::Evict, false);

    TEST_END
}

/**
 * KFDResetRaceTest.RaceDestroyDuringFullReset
 *
 * The victim destroys its hung queue and a healthy one while the parent resets the
 * whole GPU. The parent starts the reset when a snapshot's time after telling the
 * victim to go; the victim waits that time plus a jitter, so the destroys land around the
 * start of the reset (an approximate window, see the header comment). The bystander ends
 * its window and stops its loops first.
 *   Victim: each destroy returns success, or fails with EIO after freeing the queue
 *           (accepted only here); no destroy takes longer than the operation limit; every
 *           process gets the full-reset events (GPU_HANG, whole-GPU reset, MemoryLost); the
 *           victim then has no queue and the hung queue never ran.
 *   Parent: the reset succeeds and the device works from a fresh child; its own events.
 * One iteration per invocation (KFDTEST_RESET_RACE_ITERATIONS is ignored, the seed is
 * used); named *FullReset* so no profile runs it: loop it from a shell under an
 * exclusive lock (see README.txt).
 */
TEST_F(KFDResetRaceTest, RaceDestroyDuringFullReset) {
    TEST_START(TESTPROFILE_RUNALL);

    RunFullResetRace(false);

    TEST_END
}

/**
 * KFDResetRaceTest.RaceDestroy_NoCwsr
 *
 * RaceDestroy with an endless kernel instead of the bad packet. Needs cwsr_enable=0.
 * Built, not validated.
 */
TEST_F(KFDResetRaceTest, RaceDestroy_NoCwsr) {
    TEST_START(TESTPROFILE_RUNALL);

    RunPerQueueRace(Kind::Destroy, true);

    TEST_END
}

/**
 * KFDResetRaceTest.RaceEvict_NoCwsr
 *
 * RaceEvict with an endless kernel instead of the bad packet. Needs cwsr_enable=0.
 * Built, not validated; strict like RaceEvict.
 */
TEST_F(KFDResetRaceTest, RaceEvict_NoCwsr) {
    TEST_START(TESTPROFILE_RUNALL);

    RunPerQueueRace(Kind::Evict, true);

    TEST_END
}

/**
 * KFDResetRaceTest.RaceDestroyDuringFullReset_NoCwsr
 *
 * RaceDestroyDuringFullReset with an endless kernel instead of the bad packet. Needs
 * cwsr_enable=0. Built, not validated.
 */
TEST_F(KFDResetRaceTest, RaceDestroyDuringFullReset_NoCwsr) {
    TEST_START(TESTPROFILE_RUNALL);

    RunFullResetRace(true);

    TEST_END
}
