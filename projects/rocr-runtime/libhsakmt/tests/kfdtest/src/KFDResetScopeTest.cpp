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
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "PM4Packet.hpp"
#include "PM4Queue.hpp"
#include "SDMAPacket.hpp"
#include "SDMAQueue.hpp"
#include "kfd_ioctl.h"  // KFD_HW_EXCEPTION_WHOLE_GPU_RESET

/*
 * Reset event scope (reset lane, see KFDResetTest.hpp and README.txt).
 *
 * A HW exception event for a reset must reach the processes whose queues were
 * reset, and only them, while other processes keep running. Several forked
 * children hold queues while one of them hangs a queue (per-queue reset) or the
 * parent resets the whole GPU. Three tests:
 *   EventScope               per-queue resets of A, then B, with bystanders that
 *                            must see no event and keep making progress
 *   EventScopeAfterOwnReset  a process that already had its own queue reset must
 *                            not be signalled for another process's reset; strict,
 *                            expected to fail on kernels that never clear a
 *                            process's reset state
 *   EventScopeFullReset      a full GPU reset signals every process with a hang
 *                            payload and no memory event, and leaves every process
 *                            holding queues (B, C, D) unable to update or add
 *                            queues; strict, expected to fail on kernels that
 *                            still create queues in a process evicted by the
 *                            reset (own invocation, see README.txt)
 *
 * The parent drives each child over its ResetPeer with one-byte commands:
 *   parent -> child  'h'  hang a queue of your own; expect exactly one reset event
 *                    'c'  end the current window: no reset event since the last
 *                         check, and progress loops kept completing work
 *                    'w'  a full reset is about to start; expect its event(s)
 *                         (no reply: the parent is busy resetting)
 *                    'p'  the full reset is over; probe your queues and reply
 *                         for 'w' and 'p' together
 *                    'd'  clean up and exit
 *   child -> parent  'r'  ready; 'k' command handled and checks passed;
 *                    'f' command handled but a check failed (see the child's log)
 * Children report pass/fail through their exit status; 'k'/'f' only make the log
 * readable. A child that sees EOF (the parent failed and TearDown() closed the
 * channel) or times out waiting for a command fails and exits, so one failing
 * process never leaves another blocked.
 *
 * Limitation: HW exception events auto-reset, so signals that arrive before a
 * Wait() coalesce. "Exactly one event" is a Wait() followed by kQuietMs without
 * another; two signals delivered back to back look like one. The same latch is
 * what lets a single ExpectNone() at the end of a window catch any event during it.
 * Memory exception watchers are created manual-reset, so a signal stays set
 * until checked and a single look covers everything since creation.
 */

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

namespace {

// Commands, parent -> child.
const char CMD_HANG = 'h';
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
// How long a queue created after a full reset is watched for work it must never do.
// A working queue completes the write in well under a millisecond, and KFD's restore
// worker runs 100 ms after an eviction (PROCESS_RESTORE_TIME_MS), so a queue that
// was going to run would do so long before this.
const unsigned int kNoRunMs = 3000;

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

// A victim destroys its hung queue (up to the reset timeout), waits for the
// event (up to the reset timeout), then stays quiet for kQuietMs.
unsigned int VictimTimeoutMs(unsigned int resetMs) {
    return 2 * resetMs + kQuietMs + 10000;
}

// How long a child waits for its next command: the parent's longest wait on
// other children plus a reap. A failing parent releases children with EOF first.
unsigned int CommandTimeoutMs(unsigned int resetMs) {
    return 2 * VictimTimeoutMs(resetMs) + 3 * ChildWaitTimeoutMs();
}

// How long a child may take to answer CMD_PROBE: the rest of its full-reset checks
// (a Wait() of up to @resetMs, then up to @nodes + 1 quiet periods), three queue
// operations that may each wait for a preemption (less than @resetMs each), the
// no-run window and two event polls, plus slack. Only a deadlock guard: the probe
// normally takes about kNoRunMs.
unsigned int ProbeTimeoutMs(unsigned int resetMs, unsigned int nodes) {
    return 4 * resetMs + (nodes + 1) * kQuietMs + kNoRunMs + 2 * kCheckQuietMs + 10000;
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

/* ---- checks ------------------------------------------------------------- */

// Complete one WRITE_DATA on @queue into @buf; RELEASE_MEM writes it back from the
// GPU L2 so the CPU sees it (as DeviceUsable() does).
AssertionResult QueueWorks(PM4Queue &queue, HsaMemoryBuffer &buf) {
    buf.Fill(0xFF);
    queue.PlaceAndSubmitPacket(PM4WriteDataPacket(buf.As<unsigned int*>(), 0, 0));
    queue.PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(queue.GetFamilyId(), true, 0, 0));
    if (!WaitOnValue(buf.As<unsigned int*>(), 0, 10000))
        return AssertionFailure() << "write-data packet did not complete within 10 s";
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
                                  << " KFD node(s) in the reset domain)";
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
    std::atomic<bool> m_Stop;
    std::thread m_Thread;
    std::mutex m_Lock;  // guards the fields below
    HSAuint64 m_LastUs, m_MaxGapUs, m_MaxGapEndUs, m_Completions;
    bool m_Failed;
    std::string m_Why;
};

AssertionResult ProgressLoop::Start() {
    if (m_Engine == PM4)
        m_Queue.reset(new PM4Queue());
    else
        m_Queue.reset(new SDMAQueue());

    HSAKMT_STATUS st = m_Queue->Create(m_Node);

    if (st != HSAKMT_STATUS_SUCCESS) {
        m_Queue.reset();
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


// Stall limit of a bystander on a non-HWS scheduler (MES): the ticket's 2 s.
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

/* ---- full reset --------------------------------------------------------- */

/*
 * Owns a memory exception event (HSA_EVENTTYPE_MEMORY) in the calling process, as
 * KFDExceptionTest/KFDRASTest create them, and destroys it with the object. The
 * event is manual-reset, so a signal stays set until checked: one ExpectNone() covers
 * everything since the watcher was created (set_event() latches manual-reset events
 * unconditionally). Create it before a full reset: the first event of a process
 * allocates GPU memory for the events page.
 */
class MemoryEventWatcher {
 public:
    explicit MemoryEventWatcher(unsigned int node) : m_Node(node), m_Event(nullptr) {
        HsaEventDescriptor desc = {};

        desc.EventType = HSA_EVENTTYPE_MEMORY;
        desc.NodeId = node;
        desc.SyncVar.SyncVar.UserData = NULL;
        desc.SyncVar.SyncVarSize = 0;
        m_Status = HSAKMT_CALL(hsaKmtCreateEvent, g_baseTest->m_hsakmt_current_ctx, &desc,
                               true /* ManualReset */, false /* IsSignaled */, &m_Event);
        if (m_Status != HSAKMT_STATUS_SUCCESS)
            m_Event = nullptr;
    }
    ~MemoryEventWatcher() {
        if (m_Event)
            HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, m_Event);
    }

    HSAKMT_STATUS Status() const { return m_Status; }

    // Succeed only if the event is not signalled within @quietMs.
    AssertionResult ExpectNone(unsigned int quietMs) {
        if (!m_Event)
            return AssertionFailure() << "memory exception event on node " << m_Node
                                      << " was not created (status " << m_Status << ")";

        HSAKMT_STATUS st = HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx,
                                       m_Event, quietMs);
        if (st == HSAKMT_STATUS_WAIT_TIMEOUT)
            return AssertionSuccess();
        if (st == HSAKMT_STATUS_SUCCESS) {
            const HsaMemoryAccessFault &f = m_Event->EventData.EventData.MemoryAccessFault;

            return AssertionFailure() << "memory exception event: node " << f.NodeId
                                      << ", address 0x" << std::hex << f.VirtualAddress << std::dec
                                      << ", ErrorType " << f.Failure.ErrorType << ", ECC "
                                      << f.Failure.ECC << ", Imprecise " << f.Failure.Imprecise;
        }
        return AssertionFailure() << "waiting on the memory exception event failed (status "
                                  << st << ")";
    }

    MemoryEventWatcher(const MemoryEventWatcher&) = delete;
    MemoryEventWatcher& operator=(const MemoryEventWatcher&) = delete;

 private:
    unsigned int m_Node;
    HsaEvent *m_Event;
    HSAKMT_STATUS m_Status;
};

// A process's view of a full reset: its HW exception event(s) with the full-reset
// payload (ExpectFullReset()), and no memory exception event: KFD signals memory
// events on a reset only for an ECC cause (kfd_signal_reset_event()), and this reset
// is caused by a hang. *@memQuiet tells whether the memory check passed, so a later
// check does not report the same latched event twice. EXPECTs each part; returns
// true if both passed.
bool FullResetChecks(const char *who, HwExceptionWatcher &hw, MemoryEventWatcher &mem,
                     unsigned int timeoutMs, unsigned int nodes, bool *memQuiet) {
    AssertionResult events = ExpectFullReset(hw, timeoutMs, nodes);
    EXPECT_TRUE(events) << who << ": full reset";
    AssertionResult quiet = mem.ExpectNone(kCheckQuietMs);
    EXPECT_TRUE(quiet) << who << ": memory exception event for a full reset caused by a hang";
    *memQuiet = quiet;
    return events && quiet;
}

/*
 * SIGBUS guard for ringing a doorbell after a full reset. amdgpu_device_gpu_recover()
 * unmaps every doorbell user mapping before a mode1 reset (amdgpu_amdkfd_clear_kfd_mapping()
 * -> kfd_dev_unmap_mapping_range()), and kfd_doorbell_mmap() installs no fault handler, so
 * the next doorbell store from a process that mapped its doorbells earlier raises SIGBUS
 * (BUS_ADRERR). libhsakmt reuses that mapping for queues created after the reset.
 * Only a fault inside the doorbell page is caught; any other SIGBUS keeps killing the
 * process. File-local state: used on a child's main thread only.
 */
sigjmp_buf g_doorbellEnv;
volatile uintptr_t g_doorbellStart;
volatile uintptr_t g_doorbellEnd;

void DoorbellSigbus(int sig, siginfo_t *info, void *) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(info->si_addr);

    if (addr >= g_doorbellStart && addr < g_doorbellEnd)
        siglongjmp(g_doorbellEnv, 1);
    signal(sig, SIG_DFL);  // unrelated fault: die as before
    raise(sig);
}

/*
 * Rings @queue's doorbell (PM4Queue::SubmitPacket(): wptr write, then doorbell store).
 * Returns false if the doorbell store faulted with SIGBUS in the doorbell page.
 * SubmitPacket() has no locals with destructors, so jumping out of it is safe.
 */
bool RingDoorbellGuarded(PM4Queue &queue) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    // Queue_DoorBell_aql is the address SubmitPacket() stores to (Queue_DoorBell is the
    // same union member for pre-Vega10 families).
    const uintptr_t db = reinterpret_cast<uintptr_t>(queue.GetResource()->Queue_DoorBell_aql);
    struct sigaction sa, old;
    volatile bool rang = false;

    g_doorbellStart = db & ~(page - 1);
    g_doorbellEnd = g_doorbellStart + page;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = DoorbellSigbus;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGBUS, &sa, &old);
    if (!sigsetjmp(g_doorbellEnv, 1)) {
        queue.SubmitPacket();
        rang = true;
    }
    sigaction(SIGBUS, &old, nullptr);
    return rang;
}

/*
 * After a full reset, from a child whose process held @queue across it. KFD marks
 * every queue reset and every process holding queues as having a reset queue
 * (kfd_dqm_set_queues_as_reset() from kgd2kfd_post_reset()), and it does not resume
 * the processes it evicted for the reset. So the process must be unable to:
 *   (a) update @queue: update_queue() refuses a process with a reset queue;
 *   (b) create a queue;
 *   (c) if (b) succeeded anyway, get work done on the new queue within kNoRunMs. The
 *       reset also revokes the process's doorbell mapping, so ringing the new queue
 *       may fault (SIGBUS, caught); the queue is watched for kNoRunMs either way.
 * @buf is host memory allocated before the reset; only creating the new queue
 * allocates after it (its ring and libhsakmt's EOP/CWSR buffers), which is part of
 * (b). @mem is checked again if it was quiet so far (@memQuiet). Main thread only;
 * the queue calls are not time-bounded, a hang is bounded by the parent's reply wait
 * and ReapChild(). EXPECTs each check; returns true if all passed.
 */
bool ProbeAfterFullReset(const char *who, unsigned int node, PM4Queue &queue,
                         HsaMemoryBuffer &buf, MemoryEventWatcher &mem, bool memQuiet) {
    errno = 0;
    const HSAKMT_STATUS up = queue.Update(BaseQueue::DEFAULT_QUEUE_PERCENTAGE,
                                          BaseQueue::DEFAULT_PRIORITY, false);
    const int upErrno = errno;

    LOG() << who << ": updating its queue after the full reset returned " << up << " (errno "
          << upErrno << ", " << strerror(upErrno) << ")" << std::endl;
    EXPECT_NE(HSAKMT_STATUS_SUCCESS, up)
        << who << ": a queue that went through a full reset could still be updated";
    bool ok = up != HSAKMT_STATUS_SUCCESS;

    PM4Queue fresh;
    const HSAKMT_STATUS st = fresh.Create(node);

    LOG() << who << ": creating a queue after the full reset returned " << st << std::endl;
    /*
     * Strict on purpose: a process the reset left evicted must not get queues that
     * can never run. Current kernels create one anyway: create_queue_cpsch() has no
     * reset check and creates the queue evicted and inactive. Do not relax this
     * check; it passes once the kernel refuses the queue.
     */
    EXPECT_NE(HSAKMT_STATUS_SUCCESS, st)
        << who << ": created a queue after the full reset (driver finding, expected to fail "
        "on current kernels: the reset leaves the process evicted, kgd2kfd_post_reset() "
        "does not resume it, yet create_queue_cpsch() has no reset check and creates the "
        "queue anyway, evicted and never scheduled; the reset also revokes the process's "
        "doorbell mapping, and its doorbell store faults)";
    if (st == HSAKMT_STATUS_SUCCESS) {
        ok = false;
        // (c) The process stays evicted, so this queue must never run.
        bool placed = false;

        buf.Fill(0xFF);
        // Place without submitting (ring and wptr writes only); ring the doorbell below.
        PlaceOn(fresh, PM4WriteDataPacket(buf.As<unsigned int*>(), 0, 0), false, &placed);
        if (placed)
            PlaceOn(fresh, PM4ReleaseMemoryPacket(fresh.GetFamilyId(), true, 0, 0), false,
                    &placed);
        EXPECT_TRUE(placed) << who << ": cannot place packets on the queue created after the reset";
        if (placed) {
            /*
             * A doorbell fault only means the reset revoked the doorbell mapping. The
             * wptr is already written and the MQD polls it, so a queue mapped later
             * could still run: watch the buffer for kNoRunMs either way.
             */
            if (!RingDoorbellGuarded(fresh))
                LOG() << who << ": ringing the new queue's doorbell faulted (SIGBUS): the "
                      << "full reset unmapped the process's doorbells "
                      << "(amdgpu_amdkfd_clear_kfd_mapping)" << std::endl;

            const bool ran = WaitOnValue(buf.As<unsigned int*>(), 0, kNoRunMs);

            LOG() << who << ": the queue created after the reset "
                  << (ran ? "completed work" : "completed no work") << " within "
                  << kNoRunMs << " ms" << std::endl;
            EXPECT_FALSE(ran) << who << ": a queue created after the full reset completed "
                                        "work although its process stays evicted";
        }
        LOG() << who << ": destroying the queue created after the reset returned "
              << fresh.Destroy() << std::endl;  // not judged
    }

    if (memQuiet) {
        AssertionResult quiet = mem.ExpectNone(kCheckQuietMs);
        EXPECT_TRUE(quiet) << who << ": memory exception event while probing queues after the "
                                     "full reset";
        ok = ok && quiet;
    }
    return ok;
}

}  // namespace

/**
 * KFDResetTest.EventScope
 *
 * A per-queue reset must signal only the process whose queue was reset; other
 * processes get no HW exception event and their queues keep completing work.
 * Children A, B and C on the tested node: A is the victim, B and C keep a PM4
 * and an SDMA queue busy. The parent owns no queue.
 *   Step 1: A hangs a queue and gets exactly one event (GPU_HANG, MemoryLost,
 *           NodeId). B, C and the parent get none, and B's and C's queues never
 *           stall longer than the bystander limit. A then exits.
 *   Step 2: B stops its loops and hangs a queue. B gets exactly one event;
 *           C and the parent get none and C keeps completing work.
 * Bystander stall limit: 2 s (the ticket's value), except on HWS where
 * destroying the hung queue preempts every process's queues and may stall them
 * for up to queue_preemption_timeout_ms: there it is that timeout + 2 s. A
 * bystander that was wrongly reset gets an event and fails; one that wedges stops
 * completing work, and since liveness is required at each window close (a
 * completion after the check starts, or the open stall exceeds the limit) it fails
 * in the window where it stopped. Only the documented HWS preemption stall is
 * tolerated. This deliberately deviates from the ticket's 2 s for HWS.
 * Whether a process that already had its queue reset is signalled for another
 * process's reset is covered by EventScopeAfterOwnReset.
 * All children run on the same node. With DPX/CPX partitioning a bystander on
 * another partition's node would also cover cross-partition scope; not done here.
 */
TEST_F(KFDResetTest, EventScope) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_PER_QUEUE_RESET));
    ExpectReset(ResetScope::PerQueue);

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int victimMs = VictimTimeoutMs(resetMs);
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);

    // Bystander stall limit, chosen once here and passed to the children by value.
    unsigned int stallMs = kSpecStallMs;

    if (Scheduler() == QueueScheduler::Hws) {
        unsigned int preemptMs = kDefaultPreemptionMs;
        const bool known = ReadPreemptionTimeoutMs(&preemptMs);

        stallMs = preemptMs + kHwsMarginMs;
        LOG() << "bystander stall limit " << stallMs << " ms: HWS, destroying a hung queue "
              << "preempts every process's queues for up to queue_preemption_timeout_ms ("
              << preemptMs << (known ? "" : ", parameter unreadable: KFD default") << ") + "
              << kHwsMarginMs << " ms margin" << std::endl;
    } else {
        LOG() << "bystander stall limit " << stallMs << " ms (spec)" << std::endl;
    }

    // Never signalled: the parent owns no queue. Events latch, so checking after
    // each step covers the whole test.
    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    // A: victim in step 1, then gone.
    Child *a = SpawnChild([this, resetMs, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "A", CMD_HANG, cmdMs));
        HangResult hang = {};
        AssertionResult hung = HangByPreemptFail(m_Node, &hang);
        EXPECT_TRUE(hung);
        AssertionResult one = hung ? ExpectOneReset(watch, resetMs, m_Node) : hung;
        EXPECT_TRUE(one) << "A step 1: own per-queue reset";
        ASSERT_TRUE(peer.Send(hung && one ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "A", CMD_DONE, cmdMs));
    });
    ASSERT_NOTNULL(a);

    // B and C: bystanders in step 1; B is the victim in step 2, C stays a bystander.
    auto progressChild = [this, resetMs, cmdMs, stallMs](const char *who, bool victimInStep2) {
        return [this, resetMs, cmdMs, stallMs, who, victimInStep2](ResetPeer &peer) {
            HwExceptionWatcher watch(m_Node);
            ASSERT_SUCCESS(watch.Status());
            ProgressLoop pm4(m_Node, ProgressLoop::PM4, resetMs);
            ProgressLoop sdma(m_Node, ProgressLoop::SDMA, resetMs);
            ASSERT_TRUE(pm4.Start()) << who;
            ASSERT_TRUE(sdma.Start()) << who;
            ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

            // Step 1: A's queue is reset. The window opened at ready.
            ASSERT_TRUE(ExpectCommand(peer, who, CMD_CHECK, cmdMs));
            ASSERT_TRUE(peer.Send(BystanderCheck(who, 1, watch, pm4, sdma, stallMs) ? MSG_OK
                                                                                    : MSG_FAILED));

            if (victimInStep2) {
                ASSERT_TRUE(ExpectCommand(peer, who, CMD_HANG, cmdMs));
                /*
                 * Stop the loops before hanging: the reset preempts and may reset
                 * this process's queues as well, which would make the loops fail
                 * for reasons this test does not judge, and it keeps all KFD
                 * calls of this process on one thread. The queues stay created.
                 */
                CheckProgress(who, 2, pm4, stallMs);  // logged only
                CheckProgress(who, 2, sdma, stallMs);
                pm4.Stop();
                sdma.Stop();
                HangResult hang = {};
                AssertionResult hung = HangByPreemptFail(m_Node, &hang);
                EXPECT_TRUE(hung);
                AssertionResult one = hung ? ExpectOneReset(watch, resetMs, m_Node) : hung;
                EXPECT_TRUE(one) << who << " step 2: own per-queue reset";
                ASSERT_TRUE(peer.Send(hung && one ? MSG_OK : MSG_FAILED));
            } else {
                // Step 2: B's queue is reset. The window opened at the step 1 check.
                ASSERT_TRUE(ExpectCommand(peer, who, CMD_CHECK, cmdMs));
                ASSERT_TRUE(peer.Send(BystanderCheck(who, 2, watch, pm4, sdma, stallMs)
                                          ? MSG_OK : MSG_FAILED));
            }

            ASSERT_TRUE(ExpectCommand(peer, who, CMD_DONE, cmdMs));
            pm4.Stop();
            sdma.Stop();
            HSAKMT_STATUS s1 = pm4.DestroyQueue(), s2 = sdma.DestroyQueue();
            if (!victimInStep2) {  // a bystander's queues were never reset
                EXPECT_SUCCESS(s1);
                EXPECT_SUCCESS(s2);
            }
        };
    };
    Child *b = SpawnChild(progressChild("B", true));
    ASSERT_NOTNULL(b);
    Child *c = SpawnChild(progressChild("C", false));
    ASSERT_NOTNULL(c);

    ASSERT_TRUE(AwaitReady(a->peer, "A", ChildWaitTimeoutMs()));
    ASSERT_TRUE(AwaitReady(b->peer, "B", ChildWaitTimeoutMs()));
    ASSERT_TRUE(AwaitReady(c->peer, "C", ChildWaitTimeoutMs()));

    LOG() << "Step 1: A hangs a queue" << std::endl;
    ASSERT_TRUE(Command(a->peer, "A", CMD_HANG, victimMs));
    ASSERT_TRUE(Command(b->peer, "B", CMD_CHECK, ChildWaitTimeoutMs()));
    ASSERT_TRUE(Command(c->peer, "C", CMD_CHECK, ChildWaitTimeoutMs()));
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "step 1: the parent owns no queue";
    ASSERT_TRUE(a->peer.Send(CMD_DONE)) << "A gone";
    EXPECT_TRUE(ReapChild(a)) << "A: see the child's failures above";

    LOG() << "Step 2: B hangs a queue" << std::endl;
    ASSERT_TRUE(Command(b->peer, "B", CMD_HANG, victimMs));
    ASSERT_TRUE(Command(c->peer, "C", CMD_CHECK, ChildWaitTimeoutMs()));
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "step 2: the parent owns no queue";

    ASSERT_TRUE(b->peer.Send(CMD_DONE)) << "B gone";
    ASSERT_TRUE(c->peer.Send(CMD_DONE)) << "C gone";
    EXPECT_TRUE(ReapChild(b)) << "B: see the child's failures above";
    EXPECT_TRUE(ReapChild(c)) << "C: see the child's failures above";

    // No full reset happened, so the parent may check the device itself (as SmokePreemptFail).
    EXPECT_TRUE(DeviceUsable(m_Node));

    TEST_END
}

/**
 * KFDResetTest.EventScopeAfterOwnReset
 *
 * A process whose own queue was already reset must not be signalled again for a
 * per-queue reset of another process. Children A and B, no bystander loops.
 * A holds a healthy control queue.
 *   Step 1: A hangs a second queue and gets exactly one event; B and the parent
 *           get none.
 *   Step 2: B hangs a queue and gets exactly one event; A must get none; the
 *           parent gets none.
 *   Step 3: A tries to update its healthy queue and to create a new one after
 *           its reset; the results are logged, not judged.
 * EXPECTED TO FAIL on kernels where KFD never clears a process's reset state
 * (has_reset_queue): see the comment at A's step 2 check. That failure is the
 * finding, so the check is never weakened. Named so that it runs in the reset
 * profiles (not *FullReset*, _HwsOnly or _NoCwsr).
 */
TEST_F(KFDResetTest, EventScopeAfterOwnReset) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_PER_QUEUE_RESET));
    ExpectReset(ResetScope::PerQueue);

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int victimMs = VictimTimeoutMs(resetMs);
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    // A: victim in step 1, observer in step 2.
    Child *a = SpawnChild([this, resetMs, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        HsaMemoryBuffer buf(PAGE_SIZE, m_Node, false);
        PM4Queue healthy;
        ASSERT_SUCCESS(healthy.Create(m_Node));
        ASSERT_TRUE(QueueWorks(healthy, buf)) << "A";
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        // Step 1: our own queue is reset.
        ASSERT_TRUE(ExpectCommand(peer, "A", CMD_HANG, cmdMs));
        HangResult hang = {};
        AssertionResult hung = HangByPreemptFail(m_Node, &hang);
        EXPECT_TRUE(hung);
        AssertionResult one = hung ? ExpectOneReset(watch, resetMs, m_Node) : hung;
        EXPECT_TRUE(one) << "A step 1: own per-queue reset";
        ASSERT_TRUE(peer.Send(hung && one ? MSG_OK : MSG_FAILED)) << "parent gone";

        // Step 2: B's queue is reset, not ours.
        ASSERT_TRUE(ExpectCommand(peer, "A", CMD_CHECK, cmdMs));
        /*
         * Strict on purpose: a process must only be told about resets of its own
         * queues. KFD never clears a process's "queue was reset" state
         * (has_reset_queue), and kfd_signal_reset_event() signals every process
         * with that state on each per-queue reset, so A is signalled again by B's
         * reset on current kernels and this check fails there. Do not relax it;
         * it passes once the kernel scopes the event to the reset queue's process.
         */
        AssertionResult quiet = watch.ExpectNone(kCheckQuietMs);
        EXPECT_TRUE(quiet) << "A step 2: signalled for another process's per-queue reset "
                           "(expected to fail while KFD never clears has_reset_queue: "
                           "kfd_signal_reset_event() re-signals every process that "
                           "already had a queue reset)";
        ASSERT_TRUE(peer.Send(quiet ? MSG_OK : MSG_FAILED)) << "parent gone";

        // Step 3: what a process whose queue was reset can still do. Logged only:
        // the expected behaviour is not settled. Update() and Create() are not
        // time-bounded here; a hang is bounded by the parent's ReapChild() deadline.
        ASSERT_TRUE(ExpectCommand(peer, "A", CMD_DONE, cmdMs));
        LOG() << "A: update of the healthy queue after the reset returned "
              << healthy.Update(BaseQueue::DEFAULT_QUEUE_PERCENTAGE, BaseQueue::DEFAULT_PRIORITY,
                                false)
              << std::endl;
        PM4Queue fresh;
        HSAKMT_STATUS st = fresh.Create(m_Node);
        LOG() << "A: creating a queue after the reset returned " << st << std::endl;
        if (st == HSAKMT_STATUS_SUCCESS)
            LOG() << "A: destroying it returned " << fresh.Destroy() << std::endl;
        // The queues were reset or belong to a reset process; destroy results not judged.
        LOG() << "A: destroying the healthy queue returned " << healthy.Destroy() << std::endl;
    });
    ASSERT_NOTNULL(a);

    // B: bystander in step 1, victim in step 2.
    Child *b = SpawnChild([this, resetMs, cmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        // Step 1: A's queue is reset, not ours.
        ASSERT_TRUE(ExpectCommand(peer, "B", CMD_CHECK, cmdMs));
        AssertionResult quiet = watch.ExpectNone(kCheckQuietMs);
        EXPECT_TRUE(quiet) << "B step 1: got a reset event although none of its queues was reset";
        ASSERT_TRUE(peer.Send(quiet ? MSG_OK : MSG_FAILED)) << "parent gone";

        // Step 2: our own queue is reset.
        ASSERT_TRUE(ExpectCommand(peer, "B", CMD_HANG, cmdMs));
        HangResult hang = {};
        AssertionResult hung = HangByPreemptFail(m_Node, &hang);
        EXPECT_TRUE(hung);
        AssertionResult one = hung ? ExpectOneReset(watch, resetMs, m_Node) : hung;
        EXPECT_TRUE(one) << "B step 2: own per-queue reset";
        ASSERT_TRUE(peer.Send(hung && one ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "B", CMD_DONE, cmdMs));
    });
    ASSERT_NOTNULL(b);

    ASSERT_TRUE(AwaitReady(a->peer, "A", ChildWaitTimeoutMs()));
    ASSERT_TRUE(AwaitReady(b->peer, "B", ChildWaitTimeoutMs()));

    LOG() << "Step 1: A hangs a queue" << std::endl;
    ASSERT_TRUE(Command(a->peer, "A", CMD_HANG, victimMs));
    ASSERT_TRUE(Command(b->peer, "B", CMD_CHECK, ChildWaitTimeoutMs()));
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "step 1: the parent owns no queue";

    LOG() << "Step 2: B hangs a queue" << std::endl;
    ASSERT_TRUE(Command(b->peer, "B", CMD_HANG, victimMs));
    ASSERT_TRUE(Command(a->peer, "A", CMD_CHECK, ChildWaitTimeoutMs()));
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs)) << "step 2: the parent owns no queue";

    LOG() << "Step 3: A probes its queues after its reset" << std::endl;
    ASSERT_TRUE(a->peer.Send(CMD_DONE)) << "A gone";
    EXPECT_TRUE(ReapChild(a)) << "A: see the child's failures above";
    ASSERT_TRUE(b->peer.Send(CMD_DONE)) << "B gone";
    EXPECT_TRUE(ReapChild(b)) << "B: see the child's failures above";

    // No full reset happened, so the parent may check the device itself (as SmokePreemptFail).
    EXPECT_TRUE(DeviceUsable(m_Node));

    TEST_END
}

/**
 * KFDResetTest.EventScopeFullReset
 *
 * A full GPU reset must signal every process on the device, including one whose
 * queue was already reset by an earlier per-queue reset, and must leave every
 * process holding queues unable to use them or add new ones. B and C hold a
 * working PM4 queue. D holds a healthy control queue, then hangs a second queue
 * and consumes its per-queue reset event. The parent, B, C and D each watch for HW
 * exception and memory exception events; the parent then resets the GPU through
 * amdgpu_gpu_recover.
 *   Events: each process gets one HW exception event per GPU node in the reset
 *           domain (partitions of the device, plus the whole XGMI hive if any):
 *           exactly one on a single-node GPU, 1..N otherwise (see
 *           ResetDomainNodes()). Every event received says GPU_HANG, whole-GPU
 *           reset and MemoryLost. No process gets a memory exception event.
 *   Queues: once the reset is over, B, C and D each
 *           (a) update the queue they held across the reset: must fail;
 *           (b) create a new PM4 queue: must fail, the process stays evicted;
 *           (c) if (b) succeeded anyway, place a write on the new queue and ring
 *               it: it must not complete within kNoRunMs. The reset revokes the
 *               process's doorbell mapping, so the doorbell store may fault
 *               (SIGBUS, caught); the queue is watched for kNoRunMs either way
 *               (the wptr is already written), then destroyed.
 *           The parent owns no queue and must not create one after a full reset
 *           (KFDResetTest.hpp), so it only checks its events.
 * EXPECTED TO FAIL on kernels that still create queues in a process evicted by a
 * full reset (create_queue_cpsch() has no reset check): (b) fails in B, C and D.
 * That failure is the finding, so the check is never weakened. D's (a) would fail
 * on D's own per-queue reset alone, since KFD never clears a process's reset
 * state; B and C make (a) discriminating.
 * Not in any profile: run it in its own kfdtest invocation (see README.txt).
 *
 * KFD resets dqm->detect_hang_count to 0 after each per-queue reset, so the
 * later full reset signals every process, not only those with a reset queue.
 */
TEST_F(KFDResetTest, EventScopeFullReset) {
    TEST_START(TESTPROFILE_RUNALL);

    // D's per-queue reset needs per-queue reset support; without it the hang
    // would itself reset the GPU before the test does.
    ASSERT_TRUE(Require(NEED_GPU_RECOVERY | NEED_PER_QUEUE_RESET));
    // Full also allows the messages of D's per-queue reset (see ExpectReset()).
    ExpectReset(ResetScope::Full);
    // pqm_create_queue() prints this when the queue manager refuses a queue. Current
    // kernels create the queue in (b) and print nothing; a kernel that refuses it, as
    // this test asks, prints it once from each of B, C and D.
    AllowDmesg("DQM create queue type \\d+ failed\\. ret -\\d+$");

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);
    // Computed before forking: children must not touch the topology.
    const unsigned int resetNodes = ResetDomainNodes(m_NodeInfo, m_Node);
    const unsigned int probeMs = ProbeTimeoutMs(resetMs, resetNodes);
    const unsigned int doneMs = probeMs + ChildWaitTimeoutMs();

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());
    // Before the reset: creating an event may allocate GPU memory (see MemoryEventWatcher).
    MemoryEventWatcher parentMem(m_Node);
    ASSERT_SUCCESS(parentMem.Status());

    Child *d = SpawnChild([this, resetMs, cmdMs, resetNodes, doneMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());
        // A healthy queue held across both resets, for the probe after the full reset.
        HsaMemoryBuffer buf(PAGE_SIZE, m_Node, false);
        PM4Queue control;
        ASSERT_SUCCESS(control.Create(m_Node));
        ASSERT_TRUE(QueueWorks(control, buf)) << "D control queue does not work";
        HangResult hang = {};
        ASSERT_TRUE(HangByPreemptFail(m_Node, &hang));
        ASSERT_TRUE(ExpectOneReset(watch, resetMs, m_Node)) << "D: own per-queue reset";
        // Created after D's own reset, so it covers the full reset only.
        MemoryEventWatcher mem(m_Node);
        ASSERT_SUCCESS(mem.Status());
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "D", CMD_WATCH, cmdMs));
        bool memQuiet = false;
        bool ok = FullResetChecks("D", watch, mem, resetMs, resetNodes, &memQuiet);
        ASSERT_TRUE(ExpectCommand(peer, "D", CMD_PROBE, cmdMs));
        ok = ProbeAfterFullReset("D", m_Node, control, buf, mem, memQuiet) && ok;
        ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

        ASSERT_TRUE(ExpectCommand(peer, "D", CMD_DONE, doneMs));
        LOG() << "D: destroying the control queue returned " << control.Destroy()
              << std::endl;  // reset with the GPU; not judged
    });
    ASSERT_NOTNULL(d);
    ASSERT_TRUE(AwaitReady(d->peer, "D", VictimTimeoutMs(resetMs) + ChildWaitTimeoutMs()));
    // Keeps "exactly one" after the full reset meaningful; EventScope covers this scope.
    EXPECT_TRUE(parentWatch.ExpectNone(kCheckQuietMs))
        << "parent signalled for D's per-queue reset";

    auto holder = [this, resetMs, cmdMs, resetNodes, doneMs](const char *who) {
        return [this, resetMs, cmdMs, resetNodes, doneMs, who](ResetPeer &peer) {
            HwExceptionWatcher watch(m_Node);
            ASSERT_SUCCESS(watch.Status());
            MemoryEventWatcher mem(m_Node);
            ASSERT_SUCCESS(mem.Status());
            HsaMemoryBuffer buf(PAGE_SIZE, m_Node, false);
            PM4Queue queue;
            ASSERT_SUCCESS(queue.Create(m_Node));
            ASSERT_TRUE(QueueWorks(queue, buf)) << who << " queue does not work";
            ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

            ASSERT_TRUE(ExpectCommand(peer, who, CMD_WATCH, cmdMs));
            bool memQuiet = false;
            bool ok = FullResetChecks(who, watch, mem, resetMs, resetNodes, &memQuiet);
            ASSERT_TRUE(ExpectCommand(peer, who, CMD_PROBE, cmdMs));
            ok = ProbeAfterFullReset(who, m_Node, queue, buf, mem, memQuiet) && ok;
            ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";

            ASSERT_TRUE(ExpectCommand(peer, who, CMD_DONE, doneMs));
            LOG() << who << ": destroying its queue returned " << queue.Destroy()
                  << std::endl;  // reset with the GPU; not judged
        };
    };
    Child *b = SpawnChild(holder("B"));
    ASSERT_NOTNULL(b);
    Child *c = SpawnChild(holder("C"));
    ASSERT_NOTNULL(c);
    ASSERT_TRUE(AwaitReady(b->peer, "B", ChildWaitTimeoutMs()));
    ASSERT_TRUE(AwaitReady(c->peer, "C", ChildWaitTimeoutMs()));

    // Children start waiting just before the reset; the event latches if it is early.
    ASSERT_TRUE(d->peer.Send(CMD_WATCH)) << "D gone";
    ASSERT_TRUE(b->peer.Send(CMD_WATCH)) << "B gone";
    ASSERT_TRUE(c->peer.Send(CMD_WATCH)) << "C gone";

    HSAuint64 elapsedMs = 0;
    ASSERT_TRUE(ForceFullReset(FullResetMethod::GpuRecover, &elapsedMs));
    LOG() << "Full reset took " << elapsedMs << " ms" << std::endl;

    // Waiting on events is not GPU work, so the parent may do it after the reset.
    bool parentMemQuiet = false;
    FullResetChecks("parent", parentWatch, parentMem, resetMs, resetNodes, &parentMemQuiet);

    // The reset is over (ForceFullReset() saw it succeed and used the device from a
    // fresh child), so the children probe the state it left. Events are signalled
    // before the reset starts (kgd2kfd_pre_reset()), so 'w' alone is too early for
    // this. All three probe at once; replies are collected afterwards.
    LOG() << "Children probe their queues after the full reset" << std::endl;
    ASSERT_TRUE(d->peer.Send(CMD_PROBE)) << "D gone";
    ASSERT_TRUE(b->peer.Send(CMD_PROBE)) << "B gone";
    ASSERT_TRUE(c->peer.Send(CMD_PROBE)) << "C gone";
    ASSERT_TRUE(AwaitReply(d->peer, "D", CMD_PROBE, probeMs));
    ASSERT_TRUE(AwaitReply(b->peer, "B", CMD_PROBE, probeMs));
    ASSERT_TRUE(AwaitReply(c->peer, "C", CMD_PROBE, probeMs));

    ASSERT_TRUE(d->peer.Send(CMD_DONE)) << "D gone";
    ASSERT_TRUE(b->peer.Send(CMD_DONE)) << "B gone";
    ASSERT_TRUE(c->peer.Send(CMD_DONE)) << "C gone";
    EXPECT_TRUE(ReapChild(d)) << "D: see the child's failures above";
    EXPECT_TRUE(ReapChild(b)) << "B: see the child's failures above";
    EXPECT_TRUE(ReapChild(c)) << "C: see the child's failures above";
    // ForceFullReset() already checked the device from a fresh child; the parent
    // does no GPU work after the reset.

    TEST_END
}
