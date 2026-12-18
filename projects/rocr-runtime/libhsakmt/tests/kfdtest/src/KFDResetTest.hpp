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

#ifndef __KFD_RESET_TEST__H__
#define __KFD_RESET_TEST__H__

#include <gtest/gtest.h>
#include <sys/types.h>

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "KFDBaseComponentTest.hpp"

/*
 * Fixture for the reset and recovery lane (see README.txt). These tests hang
 * queues and reset the GPU on purpose, so they are excluded from the default
 * ASIC filters and only run through the reset* profiles of run_kfdtest.sh, which
 * also set KFDTEST_RESET_LANE=1; every test FAILS without that variable.
 *
 * Rules for tests built on this fixture:
 * - KFD never clears a process's "queue was reset" state, and kfdtest keeps
 *   one KFD process for the whole run, so every queue that may be reset must
 *   live in a forked child (SpawnChild/RunInChild). The parent owns no queues
 *   across a reset.
 * - After ForceFullReset() the parent must not allocate or map GPU memory or create
 *   queues; do post-reset GPU work in a child (DeviceUsable() already does).
 * - Unmet preconditions FAIL with "reset lane misconfigured: ..." rather than
 *   skipping, so a misconfigured lane can never pass silently.
 * - A full reset in the kernel log without ExpectReset(ResetScope::Full), or a
 *   MarkRunUntrustworthy() call, fails every later KFDReset test of the process.
 */

// How ForceFullReset() resets the whole GPU.
enum class FullResetMethod {
    HangHws,     // hang the HW scheduler through debugfs kfd/hang_hws (HWS only)
    GpuRecover,  // read debugfs dri/<minor>/amdgpu_gpu_recover
};

// Reset the test expects to see; selects the kernel-log expectations.
enum class ResetScope {
    None,      // no reset of any kind may happen
    PerQueue,  // queues of one process are reset, the GPU is not
    Full,      // the whole GPU is reset
};

// Queue scheduler in use on the tested node.
enum class QueueScheduler {
    NoHws,  // sched_policy=2, KFD maps queues itself
    Hws,    // CP firmware scheduler (HIQ/runlist)
    Mes,    // MES firmware scheduler
};

// Preconditions for Require(); OR them together.
enum ResetNeed : unsigned {
    NEED_HWS = 1,              // scheduler is HWS
    NEED_CWSR_DISABLED = 2,    // amdgpu.cwsr_enable=0
    NEED_PER_QUEUE_RESET = 4,  // per-queue reset capability set, not disabled by debug_mask
                               // or gpu_recovery=0
    NEED_GPU_RECOVERY = 8,     // amdgpu.gpu_recovery != 0
};

// Payload of a received HW exception event.
struct HwExceptionInfo {
    HSAuint32 nodeId;                          // node the event was raised for
    HSAuint32 resetType;                       // HsaHwException.ResetType
    HSAuint32 memoryLost;                      // HsaHwException.MemoryLost
    HSA_EVENTID_HW_EXCEPTION_CAUSE resetCause; // HsaHwException.ResetCause
    HSAuint64 waitMs;                          // time spent waiting for the event
};

// Owns a HW exception event on one node, created in the calling process.
class HwExceptionWatcher {
 public:
    // Create the event; check Status() before use.
    explicit HwExceptionWatcher(unsigned int node);
    // Destroy the event.
    ~HwExceptionWatcher();

    // Result of creating the event.
    HSAKMT_STATUS Status() const { return m_Status; }
    // Wait up to @timeoutMs for the event; @info receives its payload.
    ::testing::AssertionResult Wait(unsigned int timeoutMs, HwExceptionInfo *info = nullptr);
    // Succeed only if no event arrives within @quietMs.
    ::testing::AssertionResult ExpectNone(unsigned int quietMs);

    HwExceptionWatcher(const HwExceptionWatcher&) = delete;
    HwExceptionWatcher& operator=(const HwExceptionWatcher&) = delete;

 private:
    unsigned int m_Node;
    HsaEvent *m_Event;
    HSAKMT_STATUS m_Status;
};

// What the device and KFD hold at one point in time.
struct ResetSnapshot {
    // pids with a KFD process (sysfs kfd/proc and debugfs kfd/mqds)
    std::set<pid_t> kfdProcesses;
    // user queues per pid on this gpu_id (debugfs kfd/mqds)
    std::map<pid_t, unsigned> queues;
    // GEM objects per pid of each DRM file (debugfs dri/<minor>/amdgpu_gem_info)
    std::map<pid_t, unsigned> gemObjects;
    // CP HQDs of this gpu_id with CP_HQD_ACTIVE set (debugfs kfd/hqds); HWS only,
    // not compared on MES where kfd/hqds does not show the queues
    unsigned activeCpHqds;
    // mem_info_vram_used of the device
    HSAuint64 vramUsedBytes;
};

// Outcome of a hang trigger; recorded for the log, not judged.
struct HangResult {
    HSAKMT_STATUS destroyStatus;  // status of destroying the hung queue
    HSAuint64 destroyMs;          // time the destroy took
};

// One end of the parent/child control channel (a socketpair).
class ResetPeer {
 public:
    // Wrap @fd; the peer owns and closes it.
    explicit ResetPeer(int fd = -1) : m_Fd(fd) {}
    // Close the descriptor.
    ~ResetPeer() { Close(); }

    // Send one byte; false if the other end is gone.
    bool Send(char c);
    // Receive one byte within @timeoutMs; false on timeout or EOF.
    bool Recv(char *c, unsigned int timeoutMs);

    ResetPeer(const ResetPeer&) = delete;
    ResetPeer& operator=(const ResetPeer&) = delete;

 private:
    friend class KFDResetTest;
    void Close();

    int m_Fd;
};

class Dispatch;
class KmsgMonitor;
class PM4Queue;

// Owns the ISA and dispatch of an endless kernel; destroy its queue before this object.
class EndlessKernel {
 public:
    EndlessKernel();
    ~EndlessKernel();

    EndlessKernel(const EndlessKernel&) = delete;
    EndlessKernel& operator=(const EndlessKernel&) = delete;

 private:
    friend class KFDResetTest;
    std::unique_ptr<HsaMemoryBuffer> m_Isa;  // kernel code, read by the running wave
    std::unique_ptr<Dispatch> m_Dispatch;    // IB and completion event; references m_Isa
};

class KFDResetTest : public KFDBaseComponentTest {
 public:
    KFDResetTest();
    ~KFDResetTest();

 protected:
    // Check the lane preconditions, start the kernel-log monitor, take m_Baseline.
    virtual void SetUp();
    // Reap leftover children, compare against m_Baseline, check the kernel log.
    virtual void TearDown();

    // Succeed if every ResetNeed bit in @needs holds, else explain what is missing.
    ::testing::AssertionResult Require(unsigned needs);
    // Scheduler detected in SetUp().
    QueueScheduler Scheduler() const { return m_Scheduler; }
    // Upper bound for one reset to complete: queue_preemption_timeout_ms + 60 s.
    unsigned int ResetTimeoutMs() const;

    // A forked child and the parent's end of its control channel.
    struct Child {
        pid_t pid;      // child pid, -1 once reaped
        ResetPeer peer; // parent's end of the channel
    };

    // Fork a child that re-opens KFD and runs @body; the fixture owns the result.
    Child *SpawnChild(std::function<void(ResetPeer&)> body);
    // Close the channel and wait for the child; fails unless it exited with 0.
    // With the default deadline (@timeoutMs == 0: reset timeout plus margin) a child
    // still running at the deadline is killed and marks the device wedged; a caller's
    // own @timeoutMs only fails. The reap never blocks: a child that survives SIGKILL
    // for 10 s is stuck in the driver and also marks the device wedged.
    ::testing::AssertionResult ReapChild(Child *child, unsigned int timeoutMs = 0);
    // SpawnChild() + ReapChild().
    ::testing::AssertionResult RunInChild(std::function<void(ResetPeer&)> body);

    // Child only: hang a compute queue with a bad packet, then destroy it.
    ::testing::AssertionResult HangByPreemptFail(unsigned int node, HangResult *result = nullptr);
    // Child only: run an endless kernel (needs cwsr_enable=0), then destroy the queue.
    ::testing::AssertionResult HangByEndlessKernel(unsigned int node, HangResult *result = nullptr);
    // Child only: wedge caller-owned @queue with a bad packet; returns once fetched (<= 5 s).
    ::testing::AssertionResult HangByPreemptFail(PM4Queue &queue);
    // Child only: start an endless kernel on caller-owned @queue (needs cwsr_enable=0).
    ::testing::AssertionResult HangByEndlessKernel(PM4Queue &queue, EndlessKernel *kernel);
    // Parent only: reset the whole GPU and check from a fresh child that it is
    // usable again; a device that is not marks it wedged.
    ::testing::AssertionResult ForceFullReset(FullResetMethod method,
                                              HSAuint64 *elapsedMs = nullptr);

    // Set the kernel-log expectations checked at TearDown() for @scope.
    void ExpectReset(ResetScope scope);
    // Also accept warning-or-worse kernel messages matching regex @re.
    void AllowDmesg(const std::string &re);
    // Wait up to @timeoutMs for a kernel message matching regex @re.
    ::testing::AssertionResult WaitForDmesg(const std::string &re, unsigned int timeoutMs,
                                            std::string *line = nullptr);
    // Check the kernel log so far against the expectations.
    ::testing::AssertionResult CheckDmesg();
    // Parent only: fail every later KFDReset test in this process at SetUp, naming @reason.
    void MarkRunUntrustworthy(const std::string &reason);

    // Capture the current KFD/device state.
    ::testing::AssertionResult TakeSnapshot(ResetSnapshot *snapshot);
    // Succeed once the state matches @base, retrying for up to @settleMs.
    ::testing::AssertionResult SnapshotMatches(const ResetSnapshot &base, unsigned int settleMs);
    // Create a queue on @node and complete a packet on it; in a fresh child
    // if the parent has been through a full reset.
    ::testing::AssertionResult DeviceUsable(unsigned int node);

    unsigned int m_Node;                // tested GPU node
    ResetSnapshot m_Baseline;           // state at the end of SetUp()
    bool m_CheckSnapshotOnTearDown;     // compare against m_Baseline in TearDown()
    HSAuint64 m_VramToleranceBytes;     // allowed VRAM usage drift

 private:
    ::testing::AssertionResult CheckLane();
    unsigned int ReapTimeoutMs() const;
    void TimedDestroy(PM4Queue *queue, HangResult *result);

    std::unique_ptr<KmsgMonitor> m_Kmsg;
    std::vector<std::unique_ptr<Child> > m_Children;
    std::set<pid_t> m_SpawnedPids;
    pid_t m_ParentPid;
    HSAuint32 m_GpuId;
    std::string m_PciBdf;
    std::string m_DriDebugfs;
    QueueScheduler m_Scheduler;
    bool m_Ready;
    bool m_BaseUp;  // KFDBaseComponentTest::SetUp() ran, so TearDown() must undo it
    ResetScope m_ExpectedScope;  // last ExpectReset() scope, judged in TearDown()
};

#endif  // __KFD_RESET_TEST__H__
