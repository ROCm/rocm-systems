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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "PM4Packet.hpp"
#include "PM4Queue.hpp"
#include "SDMAPacket.hpp"
#include "SDMAQueue.hpp"

/*
 * Repeated resets (reset lane, see KFDResetTest.hpp and README.txt).
 *
 * Resets must not leak or degrade anything: after many of them the device must
 * hold what it held before, queue creation must not shrink and resets must not
 * get slower. Two tests:
 *   CycleNoLeak            N per-queue reset cycles (KFDTEST_RESET_CYCLES,
 *                          default 50, at least 20). A probe before the first
 *                          cycle ("probe 0") is the reference; every 10 cycles
 *                          another probe must reach the same counts. At the end
 *                          the device state must match the state before the
 *                          first cycle, and the median reset latency of the last
 *                          10 cycles must be at most twice that of the first 10.
 *                          In the last 10 cycles the long-lived child's median
 *                          may exceed the fresh children's by at most 1 s.
 *                          No full GPU reset may happen.
 *   CycleNoLeakFullReset   a probe, then one full GPU reset (amdgpu_gpu_recover)
 *                          while a child holds working queues, then another
 *                          probe, which must reach the same counts as the first,
 *                          and the same state check. The fixture allows one full
 *                          reset per kfdtest process, so the reset_full_cycle
 *                          profile of run_kfdtest.sh repeats this test in
 *                          separate kfdtest invocations (KFDTEST_FULL_RESET_RUNS).
 *
 * A probe, always in a fresh child, counts what a new process can get: it creates
 * SDMA queues (default type) until Create() fails or 256 exist, then compute queues
 * until Create() fails or 128 exist, completes a packet on every one of them
 * (all submitted first, then waited for against one deadline) and destroys them
 * all. It records both counts and what stopped each; a later probe must match the
 * reference in both counts, and the reference must have created at least one SDMA
 * queue, or the SDMA comparison would be vacuous. The SDMA pool size the topology
 * implies (SDMA engines x queues per engine) is logged, not checked: KFD reserves
 * some queues and the pool is shared by every process on the device.
 *
 * One reset cycle, always in a child: create 2 compute queues and 1 SDMA queue
 * and complete a packet on each; hang one compute queue (HangByPreemptFail()),
 * then destroy it: the failed preemption makes KFD reset that queue. The child
 * must get one GPU_HANG HW exception event with MemoryLost set for its node. The
 * healthy compute queue must still complete a packet, and both healthy queues
 * must be destroyed without error. Every wait on the GPU is bounded.
 *
 * Reset latency of a cycle: from the hang trigger returning (the bad packet was
 * fetched) to the HW exception event arriving in the child. It includes the
 * destroy of the hung queue, which waits for the preemption to time out
 * (amdgpu.queue_preemption_timeout_ms). That makes about 9 s per cycle with the
 * default 9 s preemption timeout (measured: 50 cycles and 6 probes took 442 s on
 * a gfx950).
 *
 * Odd cycles run in a fresh child each. Even cycles run in one long-lived child,
 * spawned before the first cycle, so it accumulates resets: KFD never clears a
 * process's "queue was reset" state, and the long-lived child shows whether that
 * state degrades later resets in the same process. The parent drives it over its
 * ResetPeer with one-byte commands:
 *   parent -> child  'c'  run one reset cycle
 *                    'd'  clean up and exit
 *   child -> parent  'r'  ready (once, after start-up)
 *                    'k'  cycle done and all checks passed
 *                    'f'  a check failed (see the child's log); the child exits
 * The child reports pass/fail through its exit status; 'k'/'f' let the parent
 * stop the loop at the failing cycle. A child that sees EOF (the parent failed
 * and TearDown() closed the channel) or times out waiting for a command fails
 * and exits. Children count their own cycles; the cycle number of the n-th 'c'
 * is 2n.
 *
 * CycleNoLeak checks the kernel log at the end of every cycle (CheckDmesg()), so
 * /dev/kmsg is drained as the run goes (a long run would otherwise overflow the
 * ring and fail as "cannot be verified") and the loop stops at the cycle that
 * produced an unexpected message. Records already reported are not reported again,
 * so the check at TearDown() still covers the rest of the test.
 *
 * Children report results (each cycle's latency, each probe's queue counts and
 * what stopped them) through an anonymous shared mapping the parent creates before
 * the first fork. It is host memory only, so the full-reset test may create it
 * before the reset and read it afterwards.
 *
 * Limitations:
 * - A forked child inherits the parent's gtest results and exits non-zero if any
 *   check failed before the fork (ExitChildProcess()). So once a parent-side check
 *   fails, no new child is spawned: the cycle loop stops, and the full-reset test
 *   does not probe after the reset.
 * - The probe stops at 256 SDMA and 128 compute queues. KFD limits a process to
 *   127 queues of all types on most parts (255 on a few), shared by every queue
 *   type, so the probe creates SDMA queues first and the compute count is whatever
 *   remains, up to 128. A per-process or per-device limit below that is
 *   accepted as long as every probe reaches the reference counts. KFD logs a
 *   failed queue creation (an exhausted SDMA pool, too many queues) as a warning
 *   or error, and with HWS many queues make the kernel warn that the runlist is
 *   oversubscribed, so those messages are allowed in the kernel log.
 * - The latency checks have no absolute limit. The 2x check compares the start
 *   and the end of one run; both 10-cycle windows mix fresh and long-lived cycles
 *   and the latency is dominated by the fixed preemption timeout, so it only
 *   catches a large slowdown. A slowdown confined to the long-lived process (whose
 *   reset state KFD never clears) is caught by the second check instead: in the
 *   last window, the median of the long-lived (even) cycles may exceed that of the
 *   fresh (odd) cycles by at most kLongLivedSlackMs. Both run in the same window on
 *   the same device, so the comparison does not depend on the preemption timeout;
 *   a long-lived process that is faster than fresh ones is not a failure.
 */

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

namespace {

// Commands, parent -> child.
const char CMD_CYCLE = 'c';
const char CMD_DONE = 'd';
// Replies, child -> parent.
const char MSG_READY = 'r';
const char MSG_OK = 'k';
const char MSG_FAILED = 'f';

// Default and minimum number of per-queue reset cycles (KFDTEST_RESET_CYCLES).
// The latency check compares the first 10 cycles with the last 10.
const unsigned int kDefaultCycles = 50;
const unsigned int kMinCycles = 20;
// Upper bound for KFDTEST_RESET_CYCLES, only to keep the arithmetic safe.
const unsigned int kMaxCycles = 100000;
// Cycles between two probes, and cycles in each latency median.
const unsigned int kProbeEvery = 10;
const unsigned int kLatencyWindow = 10;
// How much slower than fresh children the long-lived child's median reset latency
// may be in the last window.
const HSAuint64 kLongLivedSlackMs = 1000;
// Most compute queues and most SDMA queues a probe creates.
const unsigned int kProbeCap = 128;
const unsigned int kSdmaProbeCap = 256;
// Time for one packet on a working queue to complete.
const unsigned int kWorkMs = 10000;
// Time for the packets of all of a probe's SDMA and compute queues to complete
// (one deadline for all of them).
const unsigned int kProbeWorkMs = 30000;
// Time the snapshot may take to settle back to the state before the test.
const unsigned int kSettleMs = 10000;

// Shared-memory value of a cycle latency that was not recorded.
const HSAuint64 kNotRecorded = UINT64_MAX;
// ProbeSlot.stopStatus/sdmaStopStatus when the probe reached its cap.
const HSAuint64 kStopCap = UINT64_MAX;

HSAuint64 NowMs() {
    return GetSystemTickCountInMicroSec() / 1000;
}

/* ---- shared results ------------------------------------------------------ */

// Result of one probe, written by the probe child.
struct ProbeSlot {
    HSAuint64 done;            // 1 once the probe wrote its result
    HSAuint64 created;         // compute queues created
    HSAuint64 stopStatus;      // HSAKMT_STATUS of the compute Create() that failed, or kStopCap
    HSAuint64 sdmaCreated;     // SDMA queues created
    HSAuint64 sdmaStopStatus;  // HSAKMT_STATUS of the SDMA Create() that failed, or kStopCap
};

/*
 * Anonymous MAP_SHARED mapping created by the parent before any fork, so every
 * child writes into the same pages the parent reads: @cycles latencies (ms),
 * then @probes ProbeSlots. Children leave through _exit() and never unmap it.
 */
class SharedResults {
 public:
    SharedResults() : m_Base(MAP_FAILED), m_Size(0), m_Cycles(0) {}
    ~SharedResults() {
        if (m_Base != MAP_FAILED)
            munmap(m_Base, m_Size);
    }

    AssertionResult Map(unsigned int cycles, unsigned int probes) {
        m_Size = cycles * sizeof(HSAuint64) + probes * sizeof(ProbeSlot);
        if (m_Size == 0)
            m_Size = sizeof(HSAuint64);
        m_Base = mmap(nullptr, m_Size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (m_Base == MAP_FAILED)
            return AssertionFailure() << "mmap of " << m_Size << " bytes of shared memory failed: "
                                      << strerror(errno);
        m_Cycles = cycles;
        for (unsigned int i = 0; i < cycles; i++)
            Latency(i + 1)[0] = kNotRecorded;
        for (unsigned int i = 0; i < probes; i++) {
            Probe(i)->done = 0;
            Probe(i)->created = 0;
            Probe(i)->stopStatus = 0;
            Probe(i)->sdmaCreated = 0;
            Probe(i)->sdmaStopStatus = 0;
        }
        return AssertionSuccess();
    }

    // Latency slot of 1-based @cycle.
    volatile HSAuint64 *Latency(unsigned int cycle) {
        return static_cast<volatile HSAuint64*>(m_Base) + (cycle - 1);
    }
    // Slot of 0-based probe @i.
    volatile ProbeSlot *Probe(unsigned int i) {
        return reinterpret_cast<volatile ProbeSlot*>(static_cast<char*>(m_Base) +
                                                     m_Cycles * sizeof(HSAuint64)) + i;
    }

    SharedResults(const SharedResults&) = delete;
    SharedResults& operator=(const SharedResults&) = delete;

 private:
    void *m_Base;
    size_t m_Size;
    unsigned int m_Cycles;
};

/* ---- configuration and timeouts ----------------------------------------- */

// Number of cycles from KFDTEST_RESET_CYCLES: unset means kDefaultCycles; anything
// but a plain decimal number from kMinCycles to kMaxCycles fails.
AssertionResult CyclesFromEnv(unsigned int *cycles) {
    const char *env = getenv("KFDTEST_RESET_CYCLES");

    *cycles = kDefaultCycles;
    if (!env)
        return AssertionSuccess();

    const std::string s(env);
    if (s.empty() || s.size() > 6 || s.find_first_not_of("0123456789") != std::string::npos)
        return AssertionFailure() << "KFDTEST_RESET_CYCLES=\"" << s << "\" is not a number of "
                                  << "cycles (a decimal number from " << kMinCycles << " to "
                                  << kMaxCycles << ")";
    const unsigned long v = strtoul(s.c_str(), nullptr, 10);
    if (v < kMinCycles || v > kMaxCycles)
        return AssertionFailure() << "KFDTEST_RESET_CYCLES=" << v << " is out of range: "
                                  << kMinCycles << " to " << kMaxCycles << " cycles (the "
                                  << "latency check compares the first " << kLatencyWindow
                                  << " cycles with the last " << kLatencyWindow << ")";
    *cycles = (unsigned int)v;
    return AssertionSuccess();
}

// The fixture's default ReapChild() deadline (reset timeout + 30 s, at least
// ChildWaitTimeoutMs()). Every child here, a fresh cycle, a probe or one cycle of
// the long-lived child, must finish within it.
unsigned int StepTimeoutMs(unsigned int resetMs) {
    return std::max(ChildWaitTimeoutMs(), resetMs + 30000);
}

// How long the long-lived child waits for its next command: while it idles the
// parent runs one fresh cycle and possibly a probe, each bounded by StepTimeoutMs().
// A failing parent releases it with EOF first.
unsigned int CommandTimeoutMs(unsigned int resetMs) {
    return 2 * StepTimeoutMs(resetMs) + 60000;
}

/* ---- work on queues ------------------------------------------------------ */

// Complete one WRITE_DATA of @value on @queue into @buf; RELEASE_MEM writes it back
// from the GPU L2 so the CPU sees it (as DeviceUsable() does). Bounded by kWorkMs.
AssertionResult Pm4Works(PM4Queue &queue, HsaMemoryBuffer &buf, unsigned int value) {
    unsigned int *dst = buf.As<unsigned int*>();

    dst[0] = ~value;
    queue.PlaceAndSubmitPacket(PM4WriteDataPacket(dst, value));
    queue.PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(queue.GetFamilyId(), true, 0, 0));
    if (!WaitOnValue(dst, value, kWorkMs))
        return AssertionFailure() << "compute write-data packet did not complete within "
                                  << kWorkMs << " ms";
    return AssertionSuccess();
}

// Complete one SDMA WRITE_DATA of @value into @buf[0], then a FENCE of @value into
// @buf[1]; wait for the fence (bounded by kWorkMs) and check the data.
AssertionResult SdmaWorks(SDMAQueue &queue, HsaMemoryBuffer &buf, unsigned int value) {
    unsigned int *dst = buf.As<unsigned int*>();
    const unsigned int fam = queue.GetFamilyId();

    dst[0] = ~value;
    dst[1] = ~value;
    queue.PlacePacket(SDMAWriteDataPacket(fam, &dst[0], value));
    queue.PlaceAndSubmitPacket(SDMAFencePacket(fam, &dst[1], value));
    if (!WaitOnValue(&dst[1], value, kWorkMs))
        return AssertionFailure() << "SDMA fence did not complete within " << kWorkMs << " ms";
    if (dst[0] != value)
        return AssertionFailure() << "SDMA write-data wrote 0x" << std::hex << dst[0]
                                  << ", expected 0x" << value << std::dec;
    return AssertionSuccess();
}

/* ---- reset cycle --------------------------------------------------------- */

// What a cycle needs from the fixture; built by each test, used in its children.
struct CycleEnv {
    unsigned int node;
    unsigned int resetMs;                                // ResetTimeoutMs()
    std::function<AssertionResult(PM4Queue&)> hang;      // HangByPreemptFail(PM4Queue&)
};

/*
 * One per-queue reset cycle in the calling child (see the file comment); @kind
 * names the child in the log. On success *@latencyMs receives the reset latency.
 * Records failures through gtest; call ::testing::Test::HasFailure() afterwards.
 */
void RunResetCycle(const CycleEnv &env, unsigned int cycle, const char *kind,
                   volatile HSAuint64 *latencyMs) {
    // Buffers before queues: on an early return the queues are destroyed first.
    HsaMemoryBuffer hungBuf(PAGE_SIZE, env.node, true);
    HsaMemoryBuffer healthyBuf(PAGE_SIZE, env.node, true);
    HsaMemoryBuffer sdmaBuf(PAGE_SIZE, env.node, true);
    HwExceptionWatcher watch(env.node);
    ASSERT_SUCCESS(watch.Status()) << "cycle " << cycle;

    PM4Queue hung, healthy;
    SDMAQueue sdma;
    ASSERT_SUCCESS(hung.Create(env.node)) << "cycle " << cycle << ": compute queue 1";
    ASSERT_SUCCESS(healthy.Create(env.node)) << "cycle " << cycle << ": compute queue 2";
    ASSERT_SUCCESS(sdma.Create(env.node)) << "cycle " << cycle << ": SDMA queue";

    ASSERT_TRUE(Pm4Works(hung, hungBuf, cycle)) << "cycle " << cycle << ": compute queue 1";
    ASSERT_TRUE(Pm4Works(healthy, healthyBuf, cycle)) << "cycle " << cycle << ": compute queue 2";
    ASSERT_TRUE(SdmaWorks(sdma, sdmaBuf, cycle)) << "cycle " << cycle << ": SDMA queue";

    // Wedge compute queue 1; destroying it fails to preempt it and KFD resets it.
    ASSERT_TRUE(env.hang(hung)) << "cycle " << cycle;
    const HSAuint64 t0 = NowMs();
    const HSAKMT_STATUS destroyed = hung.Destroy();  // the queue was reset: not judged
    const HSAuint64 destroyMs = NowMs() - t0;

    HwExceptionInfo info = {};
    AssertionResult got = watch.Wait(env.resetMs, &info);
    const HSAuint64 latency = NowMs() - t0;
    ASSERT_TRUE(got) << "cycle " << cycle << " (destroying the hung queue returned "
                     << destroyed << " after " << destroyMs << " ms)";
    EXPECT_EQ(1u, info.memoryLost) << "cycle " << cycle;
    EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause) << "cycle " << cycle;
    EXPECT_EQ(env.node, info.nodeId) << "cycle " << cycle;
    *latencyMs = latency;

    LOG() << "Cycle " << cycle << " (" << kind << " child): latency " << latency
          << " ms, destroy " << destroyMs << " ms (status " << destroyed << "), event wait "
          << info.waitMs << " ms" << std::endl;

    // Another queue's reset must leave the healthy queues working.
    EXPECT_TRUE(Pm4Works(healthy, healthyBuf, cycle + 1))
        << "cycle " << cycle << ": healthy compute queue after the reset of another queue";
    EXPECT_SUCCESS(healthy.Destroy()) << "cycle " << cycle << ": healthy compute queue";
    EXPECT_SUCCESS(sdma.Destroy()) << "cycle " << cycle << ": healthy SDMA queue";
}

/* ---- probe --------------------------------------------------------------- */

// Create queues of type Q on @node until Create() fails or @cap exist; *@stop
// receives the failing HSAKMT_STATUS, or kStopCap.
template <typename Q>
void CreateQueues(unsigned int node, unsigned int cap, std::vector<std::unique_ptr<Q> > *queues,
                  HSAuint64 *stop) {
    *stop = kStopCap;
    while (queues->size() < cap) {
        std::unique_ptr<Q> q(new Q());
        const HSAKMT_STATUS st = q->Create(node);
        if (st != HSAKMT_STATUS_SUCCESS) {
            *stop = (HSAuint64)st;
            return;
        }
        queues->push_back(std::move(q));
    }
}

// Destroy every queue of @queues; every destroy must succeed. @what names them.
template <typename Q>
void DestroyQueues(std::vector<std::unique_ptr<Q> > *queues, const char *who, const char *what) {
    unsigned int failed = 0;
    HSAKMT_STATUS firstFailed = HSAKMT_STATUS_SUCCESS;

    for (std::unique_ptr<Q> &q : *queues) {
        const HSAKMT_STATUS st = q->Destroy();
        if (st != HSAKMT_STATUS_SUCCESS) {
            if (!failed)
                firstFailed = st;
            failed++;
        }
    }
    EXPECT_EQ(0u, failed) << who << ": destroying " << failed << " of " << queues->size()
                          << " " << what << " queues failed (first status " << firstFailed << ")";
}

// Milliseconds left until @deadline, at least 1 so that WaitOnValue() still looks.
unsigned int MsLeft(HSAuint64 deadline) {
    const HSAuint64 now = NowMs();
    return now >= deadline ? 1 : (unsigned int)(deadline - now);
}

/*
 * In the calling child: create SDMA queues on @node until Create() fails or
 * kSdmaProbeCap is reached, then compute queues until Create() fails or kProbeCap
 * is reached (SDMA first: the per-process queue limit is shared by all queue types,
 * see the file comment). Submit a WRITE_DATA on every compute queue and a write-data
 * and fence on every SDMA queue, then wait for all of them against one deadline
 * (kProbeWorkMs), and destroy all queues. Writes the counts and stop reasons to
 * @slot before the work, so the parent can log them even if the work fails.
 * Records failures through gtest.
 */
void RunProbe(unsigned int node, const char *who, volatile ProbeSlot *slot) {
    // Buffers before queues: on an early return the queues are destroyed first.
    HsaMemoryBuffer buf(PAGE_SIZE, node, true);
    HsaMemoryBuffer sdmaBuf(PAGE_SIZE, node, true);
    static_assert(kProbeCap * sizeof(unsigned int) <= PAGE_SIZE, "probe buffer too small");
    static_assert(2 * kSdmaProbeCap * sizeof(unsigned int) <= PAGE_SIZE,
                  "SDMA probe buffer too small");
    std::vector<std::unique_ptr<PM4Queue> > queues;
    std::vector<std::unique_ptr<SDMAQueue> > sdmaQueues;
    HSAuint64 stop = kStopCap;
    HSAuint64 sdmaStop = kStopCap;

    CreateQueues(node, kSdmaProbeCap, &sdmaQueues, &sdmaStop);
    CreateQueues(node, kProbeCap, &queues, &stop);
    slot->created = queues.size();
    slot->stopStatus = stop;
    slot->sdmaCreated = sdmaQueues.size();
    slot->sdmaStopStatus = sdmaStop;
    slot->done = 1;
    ASSERT_FALSE(queues.empty()) << who << ": cannot create a single compute queue (status "
                                 << stop << ")";

    // Compute: one WRITE_DATA + RELEASE_MEM per queue.
    unsigned int *dst = buf.As<unsigned int*>();
    for (size_t i = 0; i < queues.size(); i++)
        dst[i] = 0;
    // SDMA: WRITE_DATA into sdst[2i], FENCE into sdst[2i + 1] (as SdmaWorks() does for
    // one queue).
    unsigned int *sdst = sdmaBuf.As<unsigned int*>();
    for (size_t i = 0; i < sdmaQueues.size(); i++) {
        sdst[2 * i] = 0;
        sdst[2 * i + 1] = 0;
    }

    // Submit everything first, then wait for it all against one deadline.
    for (size_t i = 0; i < queues.size(); i++) {
        queues[i]->PlaceAndSubmitPacket(PM4WriteDataPacket(&dst[i], (unsigned int)i + 1));
        queues[i]->PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(queues[i]->GetFamilyId(), true,
                                                               0, 0));
    }
    for (size_t i = 0; i < sdmaQueues.size(); i++) {
        const unsigned int fam = sdmaQueues[i]->GetFamilyId();
        sdmaQueues[i]->PlacePacket(SDMAWriteDataPacket(fam, &sdst[2 * i], (unsigned int)i + 1));
        sdmaQueues[i]->PlaceAndSubmitPacket(SDMAFencePacket(fam, &sdst[2 * i + 1],
                                                            (unsigned int)i + 1));
    }

    const HSAuint64 deadline = NowMs() + kProbeWorkMs;
    unsigned int incomplete = 0;
    size_t firstIncomplete = 0;
    for (size_t i = 0; i < queues.size(); i++) {
        if (!WaitOnValue(&dst[i], (unsigned int)i + 1, MsLeft(deadline))) {
            if (!incomplete)
                firstIncomplete = i;
            incomplete++;
        }
    }
    EXPECT_EQ(0u, incomplete) << who << ": " << incomplete << " of " << queues.size()
                              << " compute queues did not complete their packet within "
                              << kProbeWorkMs << " ms (first: queue " << firstIncomplete << ")";

    unsigned int sdmaIncomplete = 0, sdmaWrong = 0;
    size_t firstSdmaIncomplete = 0, firstSdmaWrong = 0;
    for (size_t i = 0; i < sdmaQueues.size(); i++) {
        if (!WaitOnValue(&sdst[2 * i + 1], (unsigned int)i + 1, MsLeft(deadline))) {
            if (!sdmaIncomplete)
                firstSdmaIncomplete = i;
            sdmaIncomplete++;
        } else if (sdst[2 * i] != (unsigned int)i + 1) {
            if (!sdmaWrong)
                firstSdmaWrong = i;
            sdmaWrong++;
        }
    }
    EXPECT_EQ(0u, sdmaIncomplete) << who << ": " << sdmaIncomplete << " of "
                                  << sdmaQueues.size() << " SDMA queues did not complete their "
                                  << "fence within " << kProbeWorkMs << " ms (first: queue "
                                  << firstSdmaIncomplete << ")";
    EXPECT_EQ(0u, sdmaWrong) << who << ": " << sdmaWrong << " of " << sdmaQueues.size()
                             << " SDMA queues completed the fence but wrote wrong data "
                             << "(first: queue " << firstSdmaWrong << ")";

    DestroyQueues(&queues, who, "compute");
    DestroyQueues(&sdmaQueues, who, "SDMA");
}

// A copy of @slot, read after the probe child exited.
ProbeSlot ReadProbe(volatile ProbeSlot *slot) {
    ProbeSlot p;

    p.done = slot->done;
    p.created = slot->created;
    p.stopStatus = slot->stopStatus;
    p.sdmaCreated = slot->sdmaCreated;
    p.sdmaStopStatus = slot->sdmaStopStatus;
    return p;
}

// What stopped a probe's queue creation (@stopStatus, cap @cap), for the log.
std::string StopReason(HSAuint64 stopStatus, unsigned int cap) {
    if (stopStatus == kStopCap)
        return "cap of " + std::to_string(cap) + " reached";
    return "Create() returned status " + std::to_string(stopStatus);
}

// Both counts of probe @p and what stopped them, for the log.
std::string ProbeSummary(const ProbeSlot &p) {
    return std::to_string(p.created) + " compute queue(s) (" +
           StopReason(p.stopStatus, kProbeCap) + "), " + std::to_string(p.sdmaCreated) +
           " SDMA queue(s) (" + StopReason(p.sdmaStopStatus, kSdmaProbeCap) + ")";
}

// Probe @res (@who) must reach the counts of the reference probe @ref (@refWho).
void ExpectSameProbe(const ProbeSlot &ref, const std::string &refWho, const ProbeSlot &res,
                     const std::string &who) {
    EXPECT_EQ(ref.created, res.created)
        << who << " created " << res.created << " compute queue(s), " << refWho << " created "
        << ref.created << "; it stopped because " << StopReason(res.stopStatus, kProbeCap);
    EXPECT_EQ(ref.sdmaCreated, res.sdmaCreated)
        << who << " created " << res.sdmaCreated << " SDMA queue(s), " << refWho << " created "
        << ref.sdmaCreated << "; it stopped because "
        << StopReason(res.sdmaStopStatus, kSdmaProbeCap);
}

// Log the SDMA pool size the topology implies; for inspection only (see the file comment).
void LogSdmaPool(int gpuIndex, unsigned int engines, unsigned int queuesPerEngine) {
    if (gpuIndex < 0) {
        LOG() << "SDMA pool size from the topology: unknown (no GPU index for the node)"
              << std::endl;
        return;
    }
    LOG() << "SDMA pool size from the topology: " << engines << " engine(s) x "
          << queuesPerEngine << " queue(s) = " << engines * queuesPerEngine
          << " (KFD may reserve some; the pool is shared device-wide)" << std::endl;
}

/*
 * Kernel messages a probe causes; it stops creating queues at the first failure.
 * Each regex is commented with the kernel function printing the message.
 */
const char *const kProbeDmesg[] = {
    // pqm_create_queue(): "process pid %d DQM create queue type %d failed. ret %d",
    // pr_warn() for an SDMA queue failing with -ENOMEM, pr_err() otherwise.
    "process pid \\d+ DQM create queue type \\d+ failed\\. ret -?\\d+",
    // create_queue_cpsch() and create_queue_nocpsch(): "Can't create new usermode
    // queue because %d queues were already created".
    "Can't create new usermode queue because \\d+ queues were already created",
    // allocate_sdma_queue(), called by create_queue_cpsch()/create_queue_nocpsch()
    // for the default SDMA type: dev_warn() "No more SDMA queue to allocate (%d total
    // queues)" since 6.16; older kernels print dev_err() "No more SDMA queue to
    // allocate".
    "^amdgpu [0-9a-f:.]+: No more SDMA queue to allocate( \\(\\d+ total queues\\))?$",
    // pm_create_runlist_ib() (kfd_packet_manager.c), HWS only, once the queue count
    // exceeds what the HW can map at once: dev_warn() "Runlist is getting
    // oversubscribed due to%s%s%s%s. Expect reduced ROCm performance." since 6.14
    // (here " too many queues"), "Runlist is getting oversubscribed. Expect reduced
    // ROCm performance." before.
    "^amdgpu [0-9a-f:.]+: Runlist is getting oversubscribed(\\.| due to too many queues)",
};

/*
 * Run a probe in a fresh child through @runInChild into @slot and log it as @who.
 * Fails if the child failed or reported no result; *@res receives the result.
 */
AssertionResult Probe(const std::function<AssertionResult(std::function<void(ResetPeer&)>)>
                          &runInChild,
                      unsigned int node, const std::string &who, volatile ProbeSlot *slot,
                      ProbeSlot *res) {
    AssertionResult r = runInChild([node, who, slot](ResetPeer&) {
        RunProbe(node, who.c_str(), slot);
    });
    *res = ReadProbe(slot);
    if (res->done)
        LOG() << who << ": " << ProbeSummary(*res) << std::endl;
    if (!r)
        return AssertionFailure() << who << " failed: " << r.message();
    if (res->done != 1)
        return AssertionFailure() << who << " reported no result";
    return AssertionSuccess();
}

// The doubled median (sum of the two middle values) of @n values from @v; doubled
// so that it stays an integer.
HSAuint64 DoubledMedian(std::vector<HSAuint64> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? 2 * v[n / 2] : v[n / 2 - 1] + v[n / 2];
}

// A doubled median as "<ms>[.5]".
std::string MedianStr(HSAuint64 doubled) {
    return std::to_string(doubled / 2) + ((doubled % 2) ? ".5" : "");
}

// The doubled median of the cycles of the same parity as @parity (0: even, the
// long-lived child; 1: odd, fresh children) among cycles @from..@to (1-based).
HSAuint64 DoubledMedianOf(const std::vector<HSAuint64> &latencies, unsigned int from,
                          unsigned int to, unsigned int parity) {
    std::vector<HSAuint64> v;
    for (unsigned int c = from; c <= to; c++)
        if (c % 2 == parity)
            v.push_back(latencies[c - 1]);
    return DoubledMedian(v);
}

}  // namespace

/**
 * KFDResetTest.CycleNoLeak
 *
 * N per-queue reset cycles (KFDTEST_RESET_CYCLES, default 50, minimum 20), odd
 * cycles in fresh children and even cycles in one long-lived child (see the file
 * comment). Before the first cycle, probe 0 counts how many compute queues (up to
 * 128) and SDMA queues (up to 256) a fresh process can create and use; after every
 * 10 cycles another probe must reach the same counts. The kernel log is checked
 * after every cycle. No full GPU reset may happen, the device state at the end must
 * match the state before the first cycle (VRAM within the fixture's tolerance), and
 * the median reset latency of the last 10 cycles must be at most twice that of the
 * first 10; in the last 10 cycles the median of the long-lived child may exceed that
 * of the fresh children by at most 1 s. The loop stops at the first failing cycle, probe or kernel-log check.
 */
TEST_F(KFDResetTest, CycleNoLeak) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_PER_QUEUE_RESET | NEED_GPU_RECOVERY));
    // Also forbids any GPU reset in the kernel log.
    ExpectReset(ResetScope::PerQueue);
    for (const char *re : kProbeDmesg)
        AllowDmesg(re);

    unsigned int cycles = 0;
    ASSERT_TRUE(CyclesFromEnv(&cycles));
    // Probe 0 before the first cycle, then one after every kProbeEvery cycles.
    const unsigned int probes = cycles / kProbeEvery + 1;
    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int stepMs = StepTimeoutMs(resetMs);
    const unsigned int cmdMs = CommandTimeoutMs(resetMs);
    LOG() << cycles << " reset cycles, a probe every " << kProbeEvery << ", reset timeout "
          << resetMs << " ms" << std::endl;
    const int gpuIndex = Get_NodeInfo()->HsaGPUindexFromGpuNode(m_Node);
    LogSdmaPool(gpuIndex, gpuIndex >= 0 ? Get_NumSdmaEngines(gpuIndex) : 0,
                gpuIndex >= 0 ? Get_NumSdmaSdmaQueuesPerEngine(gpuIndex) : 0);

    SharedResults shared;
    ASSERT_TRUE(shared.Map(cycles, probes));

    const CycleEnv env = { m_Node, resetMs,
                           [this](PM4Queue &q) { return HangByPreemptFail(q); } };
    auto runInChild = [this](std::function<void(ResetPeer&)> body) {
        return RunInChild(body);
    };

    ResetSnapshot before;
    ASSERT_TRUE(TakeSnapshot(&before));

    // Probe 0, before any reset: the reference for every later probe.
    const std::string refWho = "probe 0 (before the first cycle)";
    ProbeSlot ref = {};
    ASSERT_TRUE(Probe(runInChild, m_Node, refWho, shared.Probe(0), &ref)) << "stopping";
    ASSERT_GE(ref.sdmaCreated, 1u) << refWho << " created no SDMA queue; the SDMA pool check "
                                   << "would be vacuous";

    // The long-lived child runs the even cycles.
    SharedResults *sh = &shared;
    Child *keeper = SpawnChild([sh, env, cmdMs](ResetPeer &peer) {
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";
        for (unsigned int n = 1;; n++) {
            char c = 0;
            ASSERT_TRUE(peer.Recv(&c, cmdMs)) << "long-lived child: no command from the parent "
                                                 "within " << cmdMs << " ms (parent gone?)";
            if (c == CMD_DONE)
                return;
            ASSERT_EQ(CMD_CYCLE, c) << "long-lived child: unknown command";

            const unsigned int cycle = 2 * n;
            RunResetCycle(env, cycle, "long-lived", sh->Latency(cycle));
            const bool ok = !::testing::Test::HasFailure();
            ASSERT_TRUE(peer.Send(ok ? MSG_OK : MSG_FAILED)) << "parent gone";
            if (!ok)
                return;
        }
    });
    ASSERT_NOTNULL(keeper);
    char msg = 0;
    ASSERT_TRUE(keeper->peer.Recv(&msg, ChildWaitTimeoutMs()))
        << "timed out waiting for the long-lived child";
    ASSERT_EQ(MSG_READY, msg);

    bool stopped = false;

    for (unsigned int i = 1; i <= cycles && !stopped; i++) {
        if (i % 2) {
            AssertionResult r = RunInChild([sh, env, i](ResetPeer&) {
                RunResetCycle(env, i, "fresh", sh->Latency(i));
            });
            ASSERT_TRUE(r) << "cycle " << i << " of " << cycles << " (fresh child) failed; "
                           << "stopping";
        } else {
            ASSERT_TRUE(keeper->peer.Send(CMD_CYCLE))
                << "cycle " << i << ": the long-lived child is gone";
            char reply = 0;
            ASSERT_TRUE(keeper->peer.Recv(&reply, stepMs))
                << "cycle " << i << " of " << cycles << " (long-lived child): no reply within "
                << stepMs << " ms (timeout or the child died); stopping";
            ASSERT_EQ(MSG_OK, reply) << "cycle " << i << " of " << cycles << " (long-lived "
                                     << "child) failed (see its log); stopping";
        }
        const HSAuint64 latency = *shared.Latency(i);
        ASSERT_NE(kNotRecorded, latency) << "cycle " << i << " recorded no latency";

        if (i % kProbeEvery == 0) {
            const unsigned int p = i / kProbeEvery;
            const std::string who = "probe " + std::to_string(p) + " (after cycle " +
                                    std::to_string(i) + ")";
            ProbeSlot res = {};
            ASSERT_TRUE(Probe(runInChild, m_Node, who, shared.Probe(p), &res)) << "stopping";
            ExpectSameProbe(ref, refWho, res, who);
            // A child forked now would inherit the failure and exit non-zero.
            if (::testing::Test::HasFailure()) {
                LOG() << "Stopping after cycle " << i << ": a check failed" << std::endl;
                stopped = true;
            }
        }

        // Drain /dev/kmsg every cycle and stop at the cycle that logged something
        // unexpected; TearDown() checks only the records after this point.
        ASSERT_TRUE(CheckDmesg()) << "after cycle " << i;
    }

    ASSERT_TRUE(keeper->peer.Send(CMD_DONE)) << "the long-lived child is gone";
    ASSERT_TRUE(ReapChild(keeper));

    EXPECT_TRUE(SnapshotMatches(before, kSettleMs));

    if (stopped) {
        std::ostringstream part;
        unsigned int last = 0;
        for (unsigned int i = 1; i <= cycles && *shared.Latency(i) != kNotRecorded; i++) {
            part << (i > 1 ? " " : "") << *shared.Latency(i);
            last = i;
        }
        LOG() << "Stopped early; reset latencies recorded so far (ms, cycle 1.." << last
              << "): " << part.str() << std::endl;
        return;
    }

    std::vector<HSAuint64> latencies;
    std::ostringstream all;
    for (unsigned int i = 1; i <= cycles; i++) {
        latencies.push_back(static_cast<HSAuint64>(*shared.Latency(i)));
        all << (i > 1 ? " " : "") << latencies.back();
    }
    const HSAuint64 first2 = DoubledMedian(std::vector<HSAuint64>(
        latencies.begin(), latencies.begin() + kLatencyWindow));
    const HSAuint64 last2 = DoubledMedian(std::vector<HSAuint64>(
        latencies.end() - kLatencyWindow, latencies.end()));
    const unsigned int lastFrom = cycles - kLatencyWindow + 1;
    LOG() << "Reset latencies (ms, cycle 1.." << cycles << "): " << all.str() << std::endl;
    LOG() << "Median reset latency: first " << kLatencyWindow << " cycles "
          << MedianStr(first2) << " ms, last " << kLatencyWindow << " cycles "
          << MedianStr(last2) << " ms" << std::endl;
    const HSAuint64 longLived2 = DoubledMedianOf(latencies, lastFrom, cycles, 0);
    const HSAuint64 fresh2 = DoubledMedianOf(latencies, lastFrom, cycles, 1);
    LOG() << "Median reset latency of cycles " << lastFrom << ".." << cycles
          << ": long-lived child (even cycles) " << MedianStr(longLived2) << " ms, fresh "
          << "children (odd cycles) " << MedianStr(fresh2) << " ms" << std::endl;
    // long-lived <= fresh + slack, on doubled medians.
    EXPECT_LE(longLived2, fresh2 + 2 * kLongLivedSlackMs)
        << "reset latency of the long-lived child degraded: in cycles " << lastFrom << ".."
        << cycles << " its median " << MedianStr(longLived2) << " ms exceeds the fresh "
        << "children's median " << MedianStr(fresh2) << " ms by more than "
        << kLongLivedSlackMs << " ms";
    // last <= 2 * first, on doubled medians.
    EXPECT_LE(last2, 2 * first2) << "reset latency degraded: median of the last "
                                 << kLatencyWindow << " cycles " << MedianStr(last2)
                                 << " ms is more than twice the median of the first "
                                 << kLatencyWindow << " cycles " << MedianStr(first2) << " ms";

    TEST_END
}

/**
 * KFDResetTest.CycleNoLeakFullReset
 *
 * A probe child first counts how many compute queues (up to 128) and SDMA queues
 * (up to 256) a fresh process can create and use. Then one full GPU reset through
 * amdgpu_gpu_recover (HWS and MES) while a victim child holds 2 working compute
 * queues and 1 SDMA queue. The victim and the parent must get the HW exception;
 * then a second probe must reach the same counts as the first, and the device state
 * must match the state before the reset. Only one full reset is allowed per kfdtest
 * process, so the reset_full_cycle profile runs this test repeatedly, each in its
 * own kfdtest invocation (see README.txt).
 */
TEST_F(KFDResetTest, CycleNoLeakFullReset) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_GPU_RECOVERY));
    ExpectReset(ResetScope::Full);
    for (const char *re : kProbeDmesg)
        AllowDmesg(re);

    const unsigned int resetMs = ResetTimeoutMs();
    // The victim waits for 'd' while the parent resets (bounded by the reset timeout),
    // checks the device from a fresh child and waits for its own event.
    const unsigned int victimCmdMs = 2 * StepTimeoutMs(resetMs) + resetMs;
    const int gpuIndex = Get_NodeInfo()->HsaGPUindexFromGpuNode(m_Node);
    LogSdmaPool(gpuIndex, gpuIndex >= 0 ? Get_NumSdmaEngines(gpuIndex) : 0,
                gpuIndex >= 0 ? Get_NumSdmaSdmaQueuesPerEngine(gpuIndex) : 0);

    // Host memory, created before the reset; the parent allocates no GPU memory after it.
    // Slot 0: the probe before the reset, slot 1: the probe after it.
    SharedResults shared;
    ASSERT_TRUE(shared.Map(0, 2));
    auto runInChild = [this](std::function<void(ResetPeer&)> body) {
        return RunInChild(body);
    };

    ResetSnapshot before;
    ASSERT_TRUE(TakeSnapshot(&before));

    // The reference probe; its child does GPU work and is reaped before the reset.
    const std::string refWho = "probe before the full reset";
    ProbeSlot ref = {};
    ASSERT_TRUE(Probe(runInChild, m_Node, refWho, shared.Probe(0), &ref));
    ASSERT_GE(ref.sdmaCreated, 1u) << refWho << " created no SDMA queue; the SDMA pool check "
                                   << "would be vacuous";

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    Child *victim = SpawnChild([this, resetMs, victimCmdMs](ResetPeer &peer) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());

        HsaMemoryBuffer buf1(PAGE_SIZE, m_Node, true);
        HsaMemoryBuffer buf2(PAGE_SIZE, m_Node, true);
        HsaMemoryBuffer sdmaBuf(PAGE_SIZE, m_Node, true);
        PM4Queue q1, q2;
        SDMAQueue sdma;
        ASSERT_SUCCESS(q1.Create(m_Node)) << "victim: compute queue 1";
        ASSERT_SUCCESS(q2.Create(m_Node)) << "victim: compute queue 2";
        ASSERT_SUCCESS(sdma.Create(m_Node)) << "victim: SDMA queue";
        ASSERT_TRUE(Pm4Works(q1, buf1, 1)) << "victim: compute queue 1";
        ASSERT_TRUE(Pm4Works(q2, buf2, 2)) << "victim: compute queue 2";
        ASSERT_TRUE(SdmaWorks(sdma, sdmaBuf, 3)) << "victim: SDMA queue";
        ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

        HwExceptionInfo info = {};
        EXPECT_TRUE(watch.Wait(resetMs, &info)) << "victim";
        EXPECT_EQ(1u, info.memoryLost) << "victim";
        EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause) << "victim";

        char cmd = 0;
        ASSERT_TRUE(peer.Recv(&cmd, victimCmdMs)) << "victim: no command from the parent within "
                                                  << victimCmdMs << " ms (parent gone?)";
        ASSERT_EQ(CMD_DONE, cmd);
        // The queues went through the full reset; their destroy status is not judged.
        const HSAKMT_STATUS st1 = q1.Destroy();
        const HSAKMT_STATUS st2 = q2.Destroy();
        const HSAKMT_STATUS st3 = sdma.Destroy();
        LOG() << "Victim: destroying its queues after the reset returned " << st1 << ", "
              << st2 << ", " << st3 << std::endl;
    });
    ASSERT_NOTNULL(victim);

    char msg = 0;
    ASSERT_TRUE(victim->peer.Recv(&msg, ChildWaitTimeoutMs()))
        << "timed out waiting for the victim";
    ASSERT_EQ(MSG_READY, msg);

    HSAuint64 elapsedMs = 0;
    ASSERT_TRUE(ForceFullReset(FullResetMethod::GpuRecover, &elapsedMs));
    LOG() << "Full reset took " << elapsedMs << " ms" << std::endl;

    HwExceptionInfo info = {};
    EXPECT_TRUE(parentWatch.Wait(resetMs, &info)) << "parent";

    ASSERT_TRUE(victim->peer.Send(CMD_DONE)) << "victim gone";
    ASSERT_TRUE(ReapChild(victim));

    // A child forked now would inherit an earlier failure and exit non-zero.
    ASSERT_FALSE(::testing::Test::HasFailure()) << "not probing: a check above failed";

    const std::string who = "probe after the full reset";
    ProbeSlot res = {};
    ASSERT_TRUE(Probe(runInChild, m_Node, who, shared.Probe(1), &res));
    ExpectSameProbe(ref, refWho, res, who);

    EXPECT_TRUE(SnapshotMatches(before, kSettleMs));

    TEST_END
}
