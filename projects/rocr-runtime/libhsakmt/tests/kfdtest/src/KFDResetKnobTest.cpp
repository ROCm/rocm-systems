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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <initializer_list>
#include <memory>
#include <sstream>
#include <string>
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
 * Tests whose name ends in _Reload need amdgpu loaded with non-default
 * read-only parameters; they are not in any profile (README.txt,
 * "Module-parameter tests").
 *
 * The parent drives each child over its ResetPeer with one-byte commands:
 *   parent -> child  'h'  hang a queue of your own
 *                    'c'  end the current progress window and report it
 *                    'd'  clean up and exit
 *   child -> parent  'r'  ready; 'k' command handled and checks passed;
 *                    'f' command handled but a check failed (see the child's log)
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

namespace {

// Commands, parent -> child.
const char CMD_HANG = 'h';
const char CMD_CHECK = 'c';
const char CMD_DONE = 'd';
// Replies, child -> parent.
const char MSG_READY = 'r';
const char MSG_OK = 'k';
const char MSG_FAILED = 'f';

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
