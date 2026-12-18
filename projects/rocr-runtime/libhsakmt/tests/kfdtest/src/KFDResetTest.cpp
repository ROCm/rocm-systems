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

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>

#include "Dispatch.hpp"
#include "PM4Packet.hpp"
#include "PM4Queue.hpp"

#define KFD_DEBUGFS "/sys/kernel/debug/kfd/"
#define DRI_DEBUGFS "/sys/kernel/debug/dri/"
#define AMDGPU_PARAMS "/sys/module/amdgpu/parameters/"

// sched_policy value selecting the non-HWS scheduler (KFD_SCHED_POLICY_NO_HWS).
#define SCHED_POLICY_NO_HWS 2
// amdgpu.debug_mask bit that disables ring/queue reset (AMDGPU_DEBUG_DISABLE_GPU_RING_RESET).
#define DEBUG_MASK_DISABLE_RING_RESET 0x40
// amdgpu.queue_preemption_timeout_ms default.
#define DEFAULT_PREEMPTION_TIMEOUT_MS 9000
// Highest kernel log level counted as a warning (KERN_WARNING).
#define KMSG_LEVEL_WARNING 4

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

namespace {

// Process-wide: gtest builds a new fixture per test, but a wedged device stays wedged.
std::atomic<bool> s_DeviceWedged{false};

/*
 * Process-wide: set once the parent has been through a full reset. Its KFD
 * process and GPU VM crossed the reset (and VRAM loss), so from then on the
 * parent judges the device only from fresh children (see DeviceUsable()).
 * Re-opening KFD in the parent would not help: the KFD process belongs to the
 * mm, and libhsakmt keeps /dev/kfd open across hsaKmtCloseKFD(), so the parent
 * would get the same KFD process and VM back. Only a new mm (a child) gets a
 * fresh one.
 */
std::atomic<bool> s_ParentCrossedFullReset{false};

/*
 * Why the rest of a kfdtest process can no longer be trusted, e.g. it went
 * through a full reset: later tests would run on a GPU and KFD process state
 * they did not set up. The first reason wins. s_RunTrust is the process-wide
 * instance checked in SetUp(); ResetLaneLogicTest uses its own.
 */
class RunTrust {
 public:
    RunTrust() : m_Set(false) {}

    // Record @reason, seen in test @test; false if a reason was already recorded.
    bool Mark(const std::string &reason, const std::string &test) {
        std::lock_guard<std::mutex> lock(m_Lock);
        if (m_Set)
            return false;
        m_Set = true;
        m_Reason = reason;
        m_Test = test;
        return true;
    }

    bool Untrusted() const {
        std::lock_guard<std::mutex> lock(m_Lock);
        return m_Set;
    }

    // "<reason> in <test>", empty while trusted.
    std::string Reason() const {
        std::lock_guard<std::mutex> lock(m_Lock);
        return m_Set ? m_Reason + " in " + m_Test : std::string();
    }

    // SetUp() failure message of a later test.
    std::string Message() const {
        return "reset lane: this kfdtest process can no longer be trusted: " + Reason() +
               "; run each full-reset test in its own kfdtest invocation";
    }

 private:
    mutable std::mutex m_Lock;
    bool m_Set;
    std::string m_Reason;
    std::string m_Test;
};

RunTrust s_RunTrust;

// "Suite.Test" of the running test, or "(no test)" outside one.
std::string CurrentTestName() {
    const ::testing::TestInfo *t = ::testing::UnitTest::GetInstance()->current_test_info();
    if (!t)
        return "(no test)";
    return std::string(t->test_case_name()) + "." + t->name();
}

/*
 * True for the kernel messages of a completed full GPU reset:
 * amdgpu_device_sched_resume() "GPU reset(N) succeeded!" and the amdgpu reset
 * path's "VRAM is lost due to GPU reset!".
 * A failed reset is not matched: it already fails the test and wedges the device.
 */
bool IsFullResetRecord(const std::string &text) {
    static const std::string kReset = "GPU reset(";
    static const std::string kOk = ") succeeded";

    if (text.find("VRAM is lost due to GPU reset") != std::string::npos)
        return true;
    for (size_t p = text.find(kReset); p != std::string::npos; p = text.find(kReset, p)) {
        p += kReset.size();
        size_t d = p;
        while (d < text.size() && isdigit((unsigned char)text[d]))
            d++;
        if (d > p && text.compare(d, kOk.size(), kOk) == 0)
            return true;
    }
    return false;
}

HSAuint64 NowMs() {
    return GetSystemTickCountInMicroSec() / 1000;
}

bool ReadFile(const std::string &path, std::string *out, std::string *why) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);

    if (fd < 0) {
        if (why)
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
            if (why)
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

bool ReadInt(const std::string &path, long long *val) {
    std::string text;

    if (!ReadFile(path, &text, nullptr))
        return false;

    char *end = nullptr;
    errno = 0;
    long long v = strtoll(text.c_str(), &end, 0);
    if (errno || end == text.c_str())
        return false;
    *val = v;
    return true;
}

bool ReadParam(const char *name, long long *val) {
    return ReadInt(std::string(AMDGPU_PARAMS) + name, val);
}

bool PathExists(const std::string &path) {
    struct stat st;

    return stat(path.c_str(), &st) == 0;
}

std::string Hex(HSAuint64 v) {
    std::ostringstream s;

    s << std::hex << v;
    return s.str();
}

bool StartsWith(const std::string &s, const char *prefix) {
    return s.compare(0, strlen(prefix), prefix) == 0;
}

std::string Trim(const std::string &s) {
    size_t b = s.find_first_not_of(" \t\r\n");

    if (b == std::string::npos)
        return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

const char *SchedulerName(QueueScheduler s) {
    switch (s) {
    case QueueScheduler::NoHws: return "no-HWS";
    case QueueScheduler::Hws:   return "HWS";
    case QueueScheduler::Mes:   return "MES";
    }
    return "?";
}

/*
 * Run a syscall that can block for as long as the device is wedged (a reset
 * trigger) on a helper thread and wait at most @timeoutMs for it. On timeout
 * the thread is detached: it holds only its own copy of the state, and the
 * test fails telling the operator to reboot.
 */
struct BlockingCall {
    std::mutex lock;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    std::string result;
};

bool RunBounded(std::function<bool(std::string*)> fn, unsigned int timeoutMs,
                bool *timedOut, std::string *result) {
    std::shared_ptr<BlockingCall> call = std::make_shared<BlockingCall>();
    *timedOut = false;

    try {
        std::thread t([call, fn]() {
            std::string r;
            bool ok = fn(&r);
            std::lock_guard<std::mutex> g(call->lock);
            call->ok = ok;
            call->result = r;
            call->done = true;
            call->cv.notify_all();
        });

        std::unique_lock<std::mutex> g(call->lock);
        if (!call->cv.wait_for(g, std::chrono::milliseconds(timeoutMs),
                               [&call]() { return call->done; })) {
            g.unlock();
            t.detach();
            *timedOut = true;
            return false;
        }
        g.unlock();
        t.join();
    } catch (const std::exception &e) {
        *result = std::string("cannot run reset trigger: ") + e.what();
        return false;
    }

    *result = call->result;
    return call->ok;
}

// A compiled regex; construction never throws out of here.
struct DmesgPattern {
    std::string src;
    std::regex re;
};

bool Compile(const std::string &src, DmesgPattern *p, std::string *why) {
    try {
        p->re = std::regex(src, std::regex::ECMAScript);
        p->src = src;
        return true;
    } catch (const std::exception &e) {
        *why = "bad kernel log regex /" + src + "/: " + e.what();
        return false;
    }
}

/*
 * Kernel messages that mean the kernel itself went wrong. They fail the test
 * whatever the expectations are and can never be allowlisted.
 */
bool IsCrashMarker(const std::string &text) {
    static const char *const markers[] = {
        "WARNING: CPU:", "BUG:", "Oops", "Call Trace", "circular locking",
        "blocked for more than", "soft lockup", "hard LOCKUP", "kernel BUG at",
    };

    for (const char *m : markers)
        if (text.find(m) != std::string::npos)
            return true;

    // Newer kernels print "WARNING: <file>:<line> at <func>, CPU#<n>: <comm>/<pid>".
    // Compiled once; a failure to compile only disables this check.
    static const DmesgPattern warn = [] {
        DmesgPattern p;
        std::string why;
        if (!Compile("^WARNING: \\S+:\\d+ at .*, CPU#\\d+: ", &p, &why))
            p.src.clear();
        return p;
    }();

    if (!warn.src.empty()) {
        try {
            return std::regex_search(text, warn.re);
        } catch (const std::exception &) {
        }
    }
    return false;
}

}  // namespace

/*
 * Reads /dev/kmsg from the point the test started and checks it against the
 * expectations set by ExpectReset()/AllowDmesg(). A record is in scope if it
 * names our PCI device (DEVICE=+pci:<bdf>), or has no device and mentions
 * amdgpu/kfd/drm; crash markers are in scope wherever they come from.
 * Only the kernel facility is read, so kfdtest's own syslog lines never count.
 */
class KmsgMonitor {
 public:
    explicit KmsgMonitor(const std::string &bdf)
        : m_Fd(-1), m_Device("+pci:" + bdf), m_Overrun(false), m_Dropped(0) {}
    ~KmsgMonitor() { CloseFd(); }

    bool Open(std::string *why) {
        m_Fd = open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (m_Fd < 0) {
            *why = std::string("cannot open /dev/kmsg: ") + strerror(errno);
            return false;
        }
        if (lseek(m_Fd, 0, SEEK_END) < 0) {
            *why = std::string("cannot seek /dev/kmsg: ") + strerror(errno);
            CloseFd();
            return false;
        }
        return true;
    }

    void CloseFd() {
        if (m_Fd >= 0)
            close(m_Fd);
        m_Fd = -1;
    }

    bool IsOpen() const { return m_Fd >= 0; }

    // Drain the records written since the last call.
    void Poll() {
        char buf[8192];

        if (m_Fd < 0)
            return;

        for (int i = 0; i < 100000; i++) {
            ssize_t n = read(m_Fd, buf, sizeof(buf) - 1);
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                if (errno == EPIPE) {
                    // Records were overwritten before we read them.
                    m_Overrun = true;
                    continue;
                }
                if (errno != EAGAIN && m_ReadError.empty())
                    m_ReadError = std::string("reading /dev/kmsg failed: ") + strerror(errno);
                break;  // EAGAIN: no more records
            }
            if (n == 0)
                break;
            buf[n] = '\0';
            Parse(std::string(buf, n));
        }
    }

    void ClearExpectations() {
        m_Allowed.clear();
        m_Required.clear();
        m_Forbidden.clear();
    }

    void Allow(const std::string &re) { Add(re, &m_Allowed); }
    void AllowAlways(const std::string &re) { Add(re, &m_ExtraAllowed); }
    void Require(const std::string &re) { Add(re, &m_Required); }
    void Forbid(const std::string &re) { Add(re, &m_Forbidden); }

    // Wait for an unconsumed record matching @re at or after record index @from;
    // @index (optional) receives the index of the matching record.
    AssertionResult Wait(const std::string &re, unsigned int timeoutMs, std::string *line,
                         size_t from = 0, size_t *index = nullptr) {
        DmesgPattern p;
        std::string why;

        if (m_Fd < 0)
            return AssertionFailure() << "kernel log is only monitored in the parent";
        if (!Compile(re, &p, &why))
            return AssertionFailure() << why;

        const HSAuint64 deadline = NowMs() + timeoutMs;
        for (;;) {
            Poll();
            for (size_t i = from; i < m_Records.size(); i++) {
                Record &r = m_Records[i];
                if (r.consumed || !Matches(p, r.text))
                    continue;
                r.consumed = true;
                if (line)
                    *line = r.text;
                if (index)
                    *index = i;
                return AssertionSuccess();
            }
            if (NowMs() >= deadline)
                return AssertionFailure() << "no kernel message matching /" << re
                                          << "/ within " << timeoutMs << " ms";
            usleep(50000);
        }
    }

    AssertionResult Check() {
        std::vector<std::string> problems;
        unsigned unexpected = 0;

        Poll();

        problems.insert(problems.end(), m_BadPatterns.begin(), m_BadPatterns.end());
        if (m_Overrun)
            problems.push_back("kernel log was overwritten while the test ran (EPIPE on "
                               "/dev/kmsg), it cannot be verified");
        if (m_Dropped)
            problems.push_back(std::to_string(m_Dropped) + " kernel log records were dropped "
                               "(too many), it cannot be verified");
        if (!m_ReadError.empty())
            problems.push_back(m_ReadError + ", the kernel log cannot be verified");

        for (Record &r : m_Records) {
            if (r.reported)
                continue;
            if (r.crash) {
                r.reported = true;
                problems.push_back("kernel crash marker: " + r.text);
            } else if (AnyMatches(m_Forbidden, r.text)) {
                r.reported = true;
                problems.push_back("forbidden kernel message: " + r.text);
            } else if (r.level <= KMSG_LEVEL_WARNING &&
                       !AnyMatches(m_Allowed, r.text) &&
                       !AnyMatches(m_ExtraAllowed, r.text) &&
                       !AnyMatches(m_Required, r.text)) {
                r.reported = true;
                if (++unexpected <= 20)
                    problems.push_back("unexpected kernel message (level " +
                                       std::to_string(r.level) + "): " + r.text);
            }
        }
        if (unexpected > 20)
            problems.push_back(std::to_string(unexpected - 20) +
                               " more unexpected kernel messages");

        for (const DmesgPattern &p : m_Required) {
            bool seen = false;
            for (const Record &r : m_Records)
                if (Matches(p, r.text)) {
                    seen = true;
                    break;
                }
            if (!seen)
                problems.push_back("missing required kernel message /" + p.src + "/");
        }
        problems.insert(problems.end(), m_MatchErrors.begin(), m_MatchErrors.end());

        if (problems.empty())
            return AssertionSuccess();

        AssertionResult res = AssertionFailure();
        res << "kernel log check failed:";
        for (const std::string &p : problems)
            res << "\n  " << p;
        return res;
    }

    // Find the first in-scope record of this test, at any level, for which @pred holds.
    bool Find(bool (*pred)(const std::string &), std::string *text) {
        Poll();
        for (const Record &r : m_Records)
            if (pred(r.text)) {
                *text = r.text;
                return true;
            }
        return false;
    }

 private:
    // Search @text for @p; a regex engine error is recorded as a check failure.
    bool Matches(const DmesgPattern &p, const std::string &text) {
        try {
            return std::regex_search(text, p.re);
        } catch (const std::exception &e) {
            const std::string err = "kernel log regex /" + p.src + "/ failed: " + e.what();
            if (std::find(m_MatchErrors.begin(), m_MatchErrors.end(), err) == m_MatchErrors.end())
                m_MatchErrors.push_back(err);
            return false;
        }
    }

    bool AnyMatches(const std::vector<DmesgPattern> &list, const std::string &text) {
        for (const DmesgPattern &p : list)
            if (Matches(p, text))
                return true;
        return false;
    }

    struct Record {
        unsigned level;
        std::string text;
        bool crash;
        bool consumed;
        bool reported;
    };

    void Add(const std::string &re, std::vector<DmesgPattern> *list) {
        DmesgPattern p;
        std::string why;

        if (Compile(re, &p, &why))
            list->push_back(p);
        else
            m_BadPatterns.push_back(why);
    }

    // Record format: "prio,seq,usec,flags[,...];text\n[ KEY=value\n]..."
    void Parse(const std::string &raw) {
        size_t semi = raw.find(';');
        if (semi == std::string::npos)
            return;

        unsigned long prio = strtoul(raw.c_str(), nullptr, 10);
        if ((prio >> 3) != 0)
            return;  // not the kernel facility

        size_t eol = raw.find('\n', semi);
        std::string text = raw.substr(semi + 1, eol == std::string::npos ?
                                                std::string::npos : eol - semi - 1);
        std::string device;
        while (eol != std::string::npos && eol + 1 < raw.size()) {
            size_t next = raw.find('\n', eol + 1);
            std::string kv = raw.substr(eol + 1, next == std::string::npos ?
                                                 std::string::npos : next - eol - 1);
            if (StartsWith(kv, " DEVICE="))
                device = kv.substr(8);
            eol = next;
        }

        Record r;
        r.level = prio & 7;
        r.text = text;
        r.crash = IsCrashMarker(text);
        r.consumed = false;
        r.reported = false;

        bool ours;
        if (!device.empty())
            ours = device == m_Device;
        else
            ours = text.find("amdgpu") != std::string::npos ||
                   text.find("kfd") != std::string::npos ||
                   text.find("KFD") != std::string::npos ||
                   text.find("drm") != std::string::npos;
        if (!ours && !r.crash)
            return;

        if (m_Records.size() >= 100000) {
            m_Dropped++;
            return;
        }
        m_Records.push_back(r);
    }

    int m_Fd;
    std::string m_Device;
    bool m_Overrun;
    unsigned long m_Dropped;
    std::vector<Record> m_Records;
    std::vector<DmesgPattern> m_Allowed;
    std::vector<DmesgPattern> m_ExtraAllowed;
    std::vector<DmesgPattern> m_Required;
    std::vector<DmesgPattern> m_Forbidden;
    std::vector<std::string> m_BadPatterns;
    std::vector<std::string> m_MatchErrors;
    std::string m_ReadError;
};

/* ---------------------------------------------------------------------- */

HwExceptionWatcher::HwExceptionWatcher(unsigned int node)
    : m_Node(node), m_Event(nullptr) {
    m_Status = CreateHWExceptionEvent(false, false, node, &m_Event);
    if (m_Status != HSAKMT_STATUS_SUCCESS)
        m_Event = nullptr;
}

HwExceptionWatcher::~HwExceptionWatcher() {
    if (m_Event)
        HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, m_Event);
}

AssertionResult HwExceptionWatcher::Wait(unsigned int timeoutMs, HwExceptionInfo *info) {
    if (info)
        *info = HwExceptionInfo();
    if (!m_Event)
        return AssertionFailure() << "HW exception event on node " << m_Node
                                  << " was not created (status " << m_Status << ")";

    const HSAuint64 start = NowMs();
    HSAKMT_STATUS st = HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx,
                                   m_Event, timeoutMs);
    const HSAuint64 waited = NowMs() - start;

    if (st != HSAKMT_STATUS_SUCCESS)
        return AssertionFailure() << "no HW exception event on node " << m_Node << " within "
                                  << timeoutMs << " ms (status " << st << ")";
    if (m_Event->EventData.EventType != HSA_EVENTTYPE_HW_EXCEPTION)
        return AssertionFailure() << "event on node " << m_Node << " has type "
                                  << m_Event->EventData.EventType << ", not HW_EXCEPTION";

    const HsaHwException &hw = m_Event->EventData.EventData.HwException;
    if (info) {
        info->nodeId = hw.NodeId;
        info->resetType = hw.ResetType;
        info->memoryLost = hw.MemoryLost;
        info->resetCause = hw.ResetCause;
        info->waitMs = waited;
    }
    LOG() << "HW exception on node " << std::dec << hw.NodeId << " after " << waited
          << " ms: ResetType " << hw.ResetType << " MemoryLost " << hw.MemoryLost
          << " ResetCause " << hw.ResetCause << std::endl;
    return AssertionSuccess();
}

AssertionResult HwExceptionWatcher::ExpectNone(unsigned int quietMs) {
    if (!m_Event)
        return AssertionFailure() << "HW exception event on node " << m_Node
                                  << " was not created (status " << m_Status << ")";

    HSAKMT_STATUS st = HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx,
                                   m_Event, quietMs);
    if (st == HSAKMT_STATUS_WAIT_TIMEOUT)
        return AssertionSuccess();
    if (st == HSAKMT_STATUS_SUCCESS)
        return AssertionFailure() << "unexpected HW exception event on node " << m_Node
                                  << " (ResetType "
                                  << m_Event->EventData.EventData.HwException.ResetType << ")";
    return AssertionFailure() << "waiting on the HW exception event failed (status " << st << ")";
}

/* ---------------------------------------------------------------------- */

bool ResetPeer::Send(char c) {
    if (m_Fd < 0)
        return false;

    ssize_t n;
    while ((n = send(m_Fd, &c, 1, MSG_NOSIGNAL)) < 0 && errno == EINTR)
        ;
    return n == 1;
}

bool ResetPeer::Recv(char *c, unsigned int timeoutMs) {
    if (m_Fd < 0)
        return false;
    return ReadPipeTimeout(m_Fd, c, timeoutMs);
}

void ResetPeer::Close() {
    if (m_Fd >= 0)
        close(m_Fd);
    m_Fd = -1;
}

/* ---------------------------------------------------------------------- */

KFDResetTest::KFDResetTest()
    : m_Node(0), m_CheckSnapshotOnTearDown(true), m_VramToleranceBytes(1 << 20),
      m_ParentPid(0), m_GpuId(0), m_Scheduler(QueueScheduler::NoHws), m_Ready(false),
      m_BaseUp(false), m_ExpectedScope(ResetScope::None) {
    m_Baseline.activeCpHqds = 0;
    m_Baseline.vramUsedBytes = 0;
}

KFDResetTest::~KFDResetTest() {
}

/*
 * Lane preconditions. Anything missing means the lane box or the command line
 * is wrong, which must not look like a pass.
 */
AssertionResult KFDResetTest::CheckLane() {
    std::string why;
    long long v;

    if (geteuid() != 0)
        return AssertionFailure() << "must run as root";

    int fd = open(KFD_DEBUGFS "hqds", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return AssertionFailure() << "cannot read " KFD_DEBUGFS "hqds (" << strerror(errno)
                                  << "); debugfs must be mounted and kernel lockdown off";
    close(fd);

    const int node = m_NodeInfo.HsaDefaultGPUNode();
    if (node < 0)
        return AssertionFailure() << "no GPU node";
    m_Node = node;
    const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);
    if (!props)
        return AssertionFailure() << "no properties for node " << m_Node;

    m_GpuId = props->KFDGpuID;
    if (!m_GpuId) {
        long long id;
        if (ReadInt("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(m_Node) + "/gpu_id", &id))
            m_GpuId = (HSAuint32)id;
    }
    if (!m_GpuId)
        return AssertionFailure() << "cannot find the gpu_id of node " << m_Node;

    char bdf[32];
    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x", props->Domain,
             (props->LocationId >> 8) & 0xff, (props->LocationId >> 3) & 0x1f,
             props->LocationId & 0x7);
    m_PciBdf = bdf;
    const std::string pciDir = "/sys/bus/pci/devices/" + m_PciBdf;
    if (!PathExists(pciDir))
        return AssertionFailure() << "PCI device " << pciDir << " of node " << m_Node
                                  << " does not exist";

    m_Kmsg.reset(new KmsgMonitor(m_PciBdf));
    if (!m_Kmsg->Open(&why))
        return AssertionFailure() << why;

    if (!ReadParam("halt_if_hws_hang", &v))
        return AssertionFailure() << "cannot read amdgpu.halt_if_hws_hang";
    if (v != 0)
        return AssertionFailure() << "amdgpu.halt_if_hws_hang=" << v << ", must be 0";

    if (!ReadParam("sched_policy", &v))
        return AssertionFailure() << "cannot read amdgpu.sched_policy";
    if (v == SCHED_POLICY_NO_HWS) {
        m_Scheduler = QueueScheduler::NoHws;
        return AssertionFailure() << "amdgpu.sched_policy=2 (no HWS) cannot reset queues";
    }

    // MES firmware loaded => MES scheduler. Fall back to the GFX generation
    // if the firmware query is unavailable.
    m_Scheduler = props->EngineId.ui32.Major >= 11 ? QueueScheduler::Mes : QueueScheduler::Hws;
#ifdef AMDGPU_INFO_FW_MES
    {
        int rn = FindDRMRenderNode(m_Node);
        uint32_t ver = 0, feature = 0;
        if (rn >= 0 && amdgpu_query_firmware_version(m_RenderNodes[rn].device_handle,
                                                     AMDGPU_INFO_FW_MES, 0, 0,
                                                     &ver, &feature) == 0)
            m_Scheduler = ver ? QueueScheduler::Mes : QueueScheduler::Hws;
    }
#endif

    // Debugfs dir of the primary DRM minor: dri/<bdf> on newer kernels,
    // dri/<card minor> otherwise. Its "name" must name our device.
    std::vector<std::string> candidates;
    candidates.push_back(DRI_DEBUGFS + m_PciBdf);
    DIR *dir = opendir((pciDir + "/drm").c_str());
    if (dir) {
        struct dirent *de;
        while ((de = readdir(dir)) != nullptr) {
            unsigned minor;
            char tail;
            if (sscanf(de->d_name, "card%u%c", &minor, &tail) == 1)
                candidates.push_back(DRI_DEBUGFS + std::to_string(minor));
        }
        closedir(dir);
    }
    for (const std::string &c : candidates) {
        std::string name;
        if (ReadFile(c + "/name", &name, nullptr) &&
            name.find(m_PciBdf) != std::string::npos &&
            PathExists(c + "/amdgpu_gem_info") && PathExists(c + "/amdgpu_gpu_recover")) {
            m_DriDebugfs = c;
            break;
        }
    }
    if (m_DriDebugfs.empty())
        return AssertionFailure() << "no " DRI_DEBUGFS "<dir> with amdgpu_gem_info and "
                                     "amdgpu_gpu_recover names " << m_PciBdf;

    return AssertionSuccess();
}

void KFDResetTest::SetUp() {
    ROUTINE_START

    // Checked before any device access: these tests reset queues or the whole GPU, so
    // they only run when the lane was asked for explicitly.
    const char *lane = getenv("KFDTEST_RESET_LANE");
    if (!lane || strcmp(lane, "1") != 0)
        FAIL() << "reset lane misconfigured: KFDTEST_RESET_LANE=1 not set; these tests reset "
                  "queues or the whole GPU, run them via run_kfdtest.sh -p reset* or set it "
                  "explicitly";

    // Also before any device access: base SetUp, debugfs and sysfs reads can block.
    if (s_DeviceWedged.load())
        FAIL() << "reset lane: device wedged by an earlier test; reboot required";

    // The base SetUp re-opens KFD and maps memory in the parent, which the parent's KFD
    // process and VM cannot survive after a full reset; and a test that found the process
    // untrustworthy (MarkRunUntrustworthy()) leaves state no later test set up. Every
    // setter of s_ParentCrossedFullReset also marks s_RunTrust with its reason.
    if (s_RunTrust.Untrusted())
        FAIL() << s_RunTrust.Message();
    if (s_ParentCrossedFullReset.load())
        FAIL() << "reset lane: this kfdtest process already went through a full reset; "
                  "run each full-reset test in its own kfdtest invocation";

    KFDBaseComponentTest::SetUp();
    // Even a failed base SetUp may have left state that the base TearDown releases.
    m_BaseUp = true;
    if (HasFatalFailure())
        return;

    m_ParentPid = getpid();

    AssertionResult laneOk = CheckLane();
    if (!laneOk)
        FAIL() << "reset lane misconfigured: " << laneOk.message();

    long long cwsr = -1, recovery = -99, method = -99, mask = 0;
    ReadParam("cwsr_enable", &cwsr);
    ReadParam("gpu_recovery", &recovery);
    ReadParam("reset_method", &method);
    ReadParam("debug_mask", &mask);
    const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);
    LOG() << "Reset lane: node " << std::dec << m_Node << " gpu_id 0x" << std::hex << m_GpuId
          << std::dec << " pci " << m_PciBdf << " dri " << m_DriDebugfs
          << " scheduler " << SchedulerName(m_Scheduler) << " cwsr_enable " << cwsr
          << " gpu_recovery " << recovery << " reset_method " << method
          << " debug_mask 0x" << std::hex << mask << std::dec
          << " per-queue reset cap " << props->Capability.ui32.PerQueueResetSupported
          << " reset timeout " << ResetTimeoutMs() << " ms" << std::endl;

    ExpectReset(ResetScope::None);

    /*
     * The lane needs the GPU to itself: a full reset kills every KFD user, and
     * other processes' queues and VRAM would blur the leak check. kfd/proc lists
     * KFD processes system-wide and cannot be narrowed to this GPU (KFD creates a
     * per-device entry for every GPU when a process opens /dev/kfd, and a full
     * reset can take a whole XGMI hive down), so any other KFD process fails.
     * Children of an earlier test can take a moment to disappear; wait for them.
     */
    std::string others;
    for (const HSAuint64 deadline = NowMs() + 10000;;) {
        AssertionResult snap = TakeSnapshot(&m_Baseline);
        if (!snap)
            FAIL() << "reset lane misconfigured: cannot take the baseline snapshot: "
                   << snap.message();

        others.clear();
        for (pid_t pid : m_Baseline.kfdProcesses)
            if (pid != m_ParentPid)
                others += (others.empty() ? "" : " ") + std::to_string(pid);
        if (others.empty() || NowMs() >= deadline)
            break;
        Delay(200);
    }
    if (!others.empty())
        FAIL() << "reset lane misconfigured: other KFD processes on the device: " << others
               << "; the lane needs an exclusive GPU";

    m_Ready = true;

    ROUTINE_END
}

void KFDResetTest::TearDown() {
    ROUTINE_START

    if (getpid() == m_ParentPid) {
        for (std::unique_ptr<Child> &c : m_Children) {
            if (c->pid <= 0)
                continue;
            if (s_DeviceWedged.load()) {
                // Waiting for it could block in D-state forever.
                c->peer.Close();
                kill(c->pid, SIGKILL);
                c->pid = -1;
            } else {
                // A child missing its deadline marks the device wedged.
                EXPECT_TRUE(ReapChild(c.get()));
            }
        }

        if (s_DeviceWedged.load()) {
            // Reading debugfs could block in D-state forever.
            LOG() << "Device wedged: killed the children without reaping them and skipped "
                     "the leak check; reboot required" << std::endl;
            if (m_Ready) {
                EXPECT_TRUE(CheckDmesg());
            }
        } else if (m_Ready) {
            if (m_CheckSnapshotOnTearDown) {
                EXPECT_TRUE(SnapshotMatches(m_Baseline, 10000));
            }
            EXPECT_TRUE(CheckDmesg());
        }

        // A full reset the test did not expect: the parent's KFD process and VM crossed it.
        // The None/PerQueue expectations already fail this test; stop the later ones too.
        std::string line;
        if (m_Ready && m_Kmsg && m_ExpectedScope != ResetScope::Full &&
            m_Kmsg->Find(IsFullResetRecord, &line)) {
            s_ParentCrossedFullReset.store(true);
            MarkRunUntrustworthy("it already went through a full reset the test did not "
                                 "expect (\"" + line + "\")");
        }
    }
    m_Children.clear();
    m_Kmsg.reset();
    m_Ready = false;

    if (s_DeviceWedged.load()) {
        // Closing the KFD fd or freeing queues can block on a wedged device.
        LOG() << "Device wedged: skipping KFDBaseComponentTest::TearDown" << std::endl;
        fflush(stdout);
        fflush(stderr);
        return;
    }
    if (!m_BaseUp)
        return;  // SetUp refused the test before the base SetUp ran
    m_BaseUp = false;

    KFDBaseComponentTest::TearDown();

    ROUTINE_END
}

AssertionResult KFDResetTest::Require(unsigned needs) {
    std::vector<std::string> missing;
    long long v;

    if ((needs & NEED_HWS) && m_Scheduler != QueueScheduler::Hws)
        missing.push_back(std::string("requires HWS (scheduler is ") +
                          SchedulerName(m_Scheduler) + ")");

    if (needs & NEED_CWSR_DISABLED) {
        if (!ReadParam("cwsr_enable", &v))
            missing.push_back("requires cwsr_enable=0 (cannot read amdgpu.cwsr_enable)");
        else if (v != 0)
            missing.push_back("requires cwsr_enable=0 (currently " + std::to_string(v) +
                              "; boot with amdgpu.cwsr_enable=0)");
    }

    if (needs & NEED_PER_QUEUE_RESET) {
        const HsaNodeProperties *props = m_NodeInfo.GetNodeProperties(m_Node);
        long long mask = 0;
        ReadParam("debug_mask", &mask);
        if (!props || !props->Capability.ui32.PerQueueResetSupported)
            missing.push_back("requires per-queue reset (node capability not set; "
                              "firmware too old?)");
        else if (mask & DEBUG_MASK_DISABLE_RING_RESET)
            missing.push_back("requires per-queue reset (disabled by amdgpu.debug_mask 0x40)");
        else if (!ReadParam("gpu_recovery", &v))
            missing.push_back("requires per-queue reset (cannot read amdgpu.gpu_recovery)");
        else if (v == 0)
            missing.push_back("requires per-queue reset (disabled by amdgpu.gpu_recovery=0)");
    }

    if (needs & NEED_GPU_RECOVERY) {
        if (!ReadParam("gpu_recovery", &v))
            missing.push_back("requires GPU recovery (cannot read amdgpu.gpu_recovery)");
        else if (v == 0)
            missing.push_back("requires GPU recovery (amdgpu.gpu_recovery=0)");
    }

    if (missing.empty())
        return AssertionSuccess();

    AssertionResult res = AssertionFailure();
    res << "reset lane misconfigured: ";
    for (size_t i = 0; i < missing.size(); i++)
        res << (i ? "; " : "") << missing[i];
    return res;
}

unsigned int KFDResetTest::ResetTimeoutMs() const {
    long long ms = DEFAULT_PREEMPTION_TIMEOUT_MS;

    if (!ReadParam("queue_preemption_timeout_ms", &ms) || ms <= 0)
        ms = DEFAULT_PREEMPTION_TIMEOUT_MS;
    return (unsigned int)ms + 60000;
}

unsigned int KFDResetTest::ReapTimeoutMs() const {
    return std::max(ChildWaitTimeoutMs(), ResetTimeoutMs() + 30000);
}

/* ---------------------------------------------------------------------- */

KFDResetTest::Child *KFDResetTest::SpawnChild(std::function<void(ResetPeer&)> body) {
    int sv[2];

    if (getpid() != m_ParentPid) {
        ADD_FAILURE() << "SpawnChild() must be called from the parent";
        return nullptr;
    }
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) {
        ADD_FAILURE() << "socketpair() failed: " << strerror(errno);
        return nullptr;
    }

    // Don't let buffered output be written twice.
    std::cout.flush();
    std::cerr.flush();
    fflush(nullptr);

    pid_t pid = fork();
    if (pid < 0) {
        ADD_FAILURE() << "fork() failed: " << strerror(errno);
        close(sv[0]);
        close(sv[1]);
        return nullptr;
    }

    if (pid == 0) {
        // Child: drop the parent's ends so peers see EOF when the parent goes.
        close(sv[0]);
        for (std::unique_ptr<Child> &c : m_Children)
            c->peer.Close();
        if (m_Kmsg)
            m_Kmsg->CloseFd();

        ResetPeer peer(sv[1]);
        try {
            // Refresh setup for HSA device and mem buffer use in child
            KFDBaseComponentTest::TearDown();
            KFDBaseComponentTest::SetUp();
            if (!HasFatalFailure())
                body(peer);
        } catch (...) {
            ADD_FAILURE() << "exception in child";
        }
        ExitChildProcess();
    }

    close(sv[1]);
    std::unique_ptr<Child> child(new Child());
    child->pid = pid;
    child->peer.m_Fd = sv[0];
    m_SpawnedPids.insert(pid);
    m_Children.push_back(std::move(child));
    LOG() << "Spawned child " << std::dec << pid << std::endl;
    return m_Children.back().get();
}

// Wait until @pid has exited, without reaping it, or until @timeoutMs have passed.
// Never blocks: the child may be stuck in the driver.
static bool PollChildExited(pid_t pid, unsigned int timeoutMs) {
    const HSAuint64 deadline = NowMs() + timeoutMs;

    for (;;) {
        siginfo_t info;
        info.si_pid = 0;
        int ret = waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT);
        if (ret == 0 && info.si_pid != 0)
            return true;
        if (ret < 0 && errno != EINTR)
            return true;  // not our child (any more): let the reaper report it
        if (NowMs() >= deadline)
            return false;
        usleep(10000);
    }
}

AssertionResult KFDResetTest::ReapChild(Child *child, unsigned int timeoutMs) {
    std::string why;

    if (!child || child->pid <= 0)
        return AssertionFailure() << "ReapChild(): no live child";

    // Close our end first so a child blocked in Recv() sees EOF.
    child->peer.Close();
    const pid_t pid = child->pid;
    child->pid = -1;
    const bool defaultDeadline = (timeoutMs == 0);
    const unsigned int deadlineMs = defaultDeadline ? ReapTimeoutMs() : timeoutMs;

    if (PollChildExited(pid, deadlineMs)) {
        // Already exited, so this reaps and decodes the status without blocking.
        if (!WaitChildExit(pid, 1000, &why))
            return AssertionFailure() << why;
        return AssertionSuccess();
    }

    // Missed the deadline: kill it, then wait a bounded time for the kernel to reap it.
    kill(pid, SIGKILL);
    if (!PollChildExited(pid, 10000)) {
        // Still alive after SIGKILL: stuck in the driver (D-state), so later tests
        // would block on the device as well.
        s_DeviceWedged.store(true);
        return AssertionFailure() << "child " << pid << " did not exit after SIGKILL (stuck in "
                                     "the driver); device wedged; reboot required";
    }
    WaitChildExit(pid, 1000, &why);  // reap; the status is "killed by signal 9"

    std::string msg = "child " + std::to_string(pid) + " did not exit within " +
                      std::to_string(deadlineMs) + " ms, killed";
    // Only the default deadline (reset timeout plus margin) says anything about the
    // device; a caller's short timeout must not poison the rest of the run.
    if (defaultDeadline) {
        s_DeviceWedged.store(true);
        msg += "; device wedged; reboot required";
    }
    return AssertionFailure() << msg;
}

AssertionResult KFDResetTest::RunInChild(std::function<void(ResetPeer&)> body) {
    Child *child = SpawnChild(body);

    if (!child)
        return AssertionFailure() << "cannot spawn child";
    return ReapChild(child);
}

/* ---------------------------------------------------------------------- */

EndlessKernel::EndlessKernel() {
}

EndlessKernel::~EndlessKernel() {
}

AssertionResult KFDResetTest::HangByPreemptFail(PM4Queue &queue) {
    if (getpid() == m_ParentPid)
        return AssertionFailure() << "HangByPreemptFail() must run in a child";

    // A release-mem with a bad header count wedges the CP on this queue, so
    // preempting it (destroy, eviction) fails and KFD resets the queue.
    PM4ReleaseMemoryPacket packet(GetFamilyIdFromNodeId(queue.GetNodeId()), true, 0, 0,
                                  false, false, 1);
    queue.PlaceAndSubmitPacket(packet);

    const HSAuint64 deadline = NowMs() + 5000;
    while (!queue.AllPacketsSubmitted() && NowMs() < deadline)
        Delay(10);
    if (!queue.AllPacketsSubmitted())
        LOG() << "Bad packet not fetched after 5 s; treating the queue as hung" << std::endl;
    return AssertionSuccess();
}

AssertionResult KFDResetTest::HangByEndlessKernel(PM4Queue &queue, EndlessKernel *kernel) {
    const unsigned int node = queue.GetNodeId();
    long long cwsr;

    if (getpid() == m_ParentPid)
        return AssertionFailure() << "HangByEndlessKernel() must run in a child";
    if (!ReadParam("cwsr_enable", &cwsr) || cwsr != 0)
        return AssertionFailure() << "reset lane misconfigured: HangByEndlessKernel() requires "
                                     "cwsr_enable=0";
    if (!kernel || kernel->m_Isa)
        return AssertionFailure() << "HangByEndlessKernel() needs an unused EndlessKernel";

    Assembler *asmblr = GetAssemblerFromNodeId(node);
    if (!asmblr)
        return AssertionFailure() << "no assembler for node " << node;

    kernel->m_Isa.reset(new HsaMemoryBuffer(PAGE_SIZE, node, true/*zero*/, false/*local*/,
                                            true/*exec*/));
    if (asmblr->RunAssembleBuf(InfiniteLoopIsa, kernel->m_Isa->As<char*>()) !=
        HSAKMT_STATUS_SUCCESS)
        return AssertionFailure() << "cannot assemble the endless kernel for node " << node
               << " (kfdtest's LLVM may not support this GPU target)";

    // Without CWSR the running wave cannot be saved, so preempting the queue
    // (destroy, eviction) fails and KFD resets it.
    kernel->m_Dispatch.reset(new Dispatch(*kernel->m_Isa));
    kernel->m_Dispatch->SetDim(1, 1, 1);
    kernel->m_Dispatch->Submit(queue);
    Delay(100);
    if (kernel->m_Dispatch->SyncWithStatus(200) == 0)
        return AssertionFailure() << "the endless kernel completed";
    return AssertionSuccess();
}

void KFDResetTest::TimedDestroy(PM4Queue *queue, HangResult *result) {
    LOG() << "Child ==> destroying the hung queue" << std::endl;
    const HSAuint64 start = NowMs();
    HSAKMT_STATUS st = queue->Destroy();
    const HSAuint64 ms = NowMs() - start;
    LOG() << "Child ==> destroy returned " << st << " after " << ms << " ms" << std::endl;

    if (result) {
        result->destroyStatus = st;
        result->destroyMs = ms;
    }
}

AssertionResult KFDResetTest::HangByPreemptFail(unsigned int node, HangResult *result) {
    if (getpid() == m_ParentPid)
        return AssertionFailure() << "HangByPreemptFail() must run in a child";

    PM4Queue queue;
    HSAKMT_STATUS st = queue.Create(node);
    if (st != HSAKMT_STATUS_SUCCESS)
        return AssertionFailure() << "cannot create a queue on node " << node
                                  << " (status " << st << ")";

    AssertionResult hung = HangByPreemptFail(queue);
    if (!hung)
        return hung;
    TimedDestroy(&queue, result);
    return AssertionSuccess();
}

AssertionResult KFDResetTest::HangByEndlessKernel(unsigned int node, HangResult *result) {
    if (getpid() == m_ParentPid)
        return AssertionFailure() << "HangByEndlessKernel() must run in a child";

    // Declared first so the queue is destroyed before the kernel it runs.
    EndlessKernel kernel;
    PM4Queue queue;
    HSAKMT_STATUS st = queue.Create(node);
    if (st != HSAKMT_STATUS_SUCCESS)
        return AssertionFailure() << "cannot create a queue on node " << node
                                  << " (status " << st << ")";

    AssertionResult hung = HangByEndlessKernel(queue, &kernel);
    if (!hung)
        return hung;
    TimedDestroy(&queue, result);
    return AssertionSuccess();
}

AssertionResult KFDResetTest::ForceFullReset(FullResetMethod method, HSAuint64 *elapsedMs) {
    ResetSnapshot now;
    std::string result, line;
    bool timedOut = false;
    bool ok;

    if (getpid() != m_ParentPid)
        return AssertionFailure() << "ForceFullReset() must be called from the parent";
    if (s_DeviceWedged.load())
        return AssertionFailure() << "device wedged by an earlier reset; reboot required";
    // The parent's KFD process and VM went through the reset, and KFD cannot be re-opened
    // in it, so a second full reset in this process is refused.
    if (s_ParentCrossedFullReset.load())
        return AssertionFailure() << "reset lane: this kfdtest process already went through "
                                     "a full reset; run each full-reset test in its own "
                                     "kfdtest invocation";

    AssertionResult need = Require(method == FullResetMethod::HangHws ?
                                   NEED_HWS | NEED_GPU_RECOVERY : NEED_GPU_RECOVERY);
    if (!need)
        return need;

    AssertionResult snap = TakeSnapshot(&now);
    if (!snap)
        return snap;
    if (now.queues[m_ParentPid])
        return AssertionFailure() << "the parent owns " << now.queues[m_ParentPid]
                                  << " queue(s); reset victims must live in children";

    const unsigned int timeoutMs = ResetTimeoutMs();
    const HSAuint64 start = NowMs();

    if (method == FullResetMethod::HangHws) {
        // The write returns success even where hang_hws is not supported, so
        // only the reset result in the kernel log tells whether it worked.
        const std::string gpuId = std::to_string(m_GpuId);
        LOG() << "Hanging HWS on gpu_id " << gpuId << std::endl;
        ok = RunBounded([gpuId](std::string *r) {
                int fd = open(KFD_DEBUGFS "hang_hws", O_WRONLY | O_CLOEXEC);
                if (fd < 0) {
                    *r = std::string("cannot open " KFD_DEBUGFS "hang_hws: ") + strerror(errno);
                    return false;
                }
                ssize_t n = write(fd, gpuId.c_str(), gpuId.size());
                int err = errno;
                close(fd);
                if (n != (ssize_t)gpuId.size()) {
                    *r = std::string("write to hang_hws failed: ") + strerror(err);
                    return false;
                }
                return true;
            }, timeoutMs, &timedOut, &result);
    } else {
        const std::string path = m_DriDebugfs + "/amdgpu_gpu_recover";
        LOG() << "Reading " << path << std::endl;
        ok = RunBounded([path](std::string *r) {
                std::string why;
                if (!ReadFile(path, r, &why)) {
                    *r = why;
                    return false;
                }
                return true;
            }, timeoutMs, &timedOut, &result);
        if (ok && Trim(result) != "0") {
            return AssertionFailure() << "amdgpu_gpu_recover returned \"" << Trim(result)
                                      << "\", expected \"0\"";
        }
    }

    if (timedOut) {
        s_DeviceWedged.store(true);
        return AssertionFailure() << "reset trigger did not return within " << timeoutMs
                                  << " ms: device wedged; reboot required";
    }
    if (!ok)
        return AssertionFailure() << result;

    if (!m_Kmsg)
        return AssertionFailure() << "kernel log monitor not running";
    const HSAuint64 left = NowMs() - start >= timeoutMs ? 1000 : timeoutMs - (NowMs() - start);
    size_t resetRecord = 0;
    AssertionResult seen = m_Kmsg->Wait("GPU reset\\(\\d+\\) (succeeded|failed)",
                                        (unsigned int)left, &line, 0, &resetRecord);
    if (!seen)
        return AssertionFailure() << seen.message()
                                  << ": device may be wedged; reboot if it does not recover";
    // The parent's KFD process and VM crossed the reset (see s_ParentCrossedFullReset).
    s_ParentCrossedFullReset.store(true);
    MarkRunUntrustworthy("it already went through a full reset (ForceFullReset)");
    const HSAuint64 ms = NowMs() - start;
    LOG() << "Full reset finished after " << ms << " ms: " << line << std::endl;
    if (elapsedMs)
        *elapsedMs = ms;
    if (line.find("failed") != std::string::npos)
        return AssertionFailure() << "GPU reset failed: " << line;

    // MES that stops answering after the reset (or a full MES ring) never
    // recovers without a reboot, and further submissions can hang the host.
    // Both are printed by mes_v*_submit_pkt_and_poll_completion().
    // MES REMOVE_QUEUE/SUSPEND failures logged after the reset record can only come from
    // the post-reset check child, so treating them as "MES not responding" is intended.
    const std::string mesDead = "MES(\\(\\d+(, \\d+)?\\))? failed to respond to msg=|"
                                "MES ring buffer is full";
    if (m_Scheduler == QueueScheduler::Mes &&
        m_Kmsg->Wait(mesDead, 2000, &line, resetRecord + 1)) {
        s_DeviceWedged.store(true);
        return AssertionFailure() << "MES is not responding after the reset: " << line
                                  << "; device wedged; reboot required";
    }

    // Judge the device from a fresh process: the parent's VM crossed the reset.
    AssertionResult usable = DeviceUsable(m_Node);
    if (m_Scheduler == QueueScheduler::Mes &&
        m_Kmsg->Wait(mesDead, 0, &line, resetRecord + 1)) {
        s_DeviceWedged.store(true);
        return AssertionFailure() << "MES is not responding after the reset: " << line
                                  << "; device wedged; reboot required";
    }
    if (!usable) {
        s_DeviceWedged.store(true);
        return AssertionFailure() << "device not usable after a successful reset ("
                                  << usable.message() << "); reboot required";
    }
    return AssertionSuccess();
}

/* ---------------------------------------------------------------------- */

/*
 * Each regex is commented with the kernel function printing the message.
 */
void KFDResetTest::ExpectReset(ResetScope scope) {
    m_ExpectedScope = scope;
    if (!m_Kmsg)
        return;

    m_Kmsg->ClearExpectations();

    // GPU reset: amdgpu_device_sched_resume() prints "GPU reset(N) succeeded!"
    // or "GPU reset(N) failed with error E"; older kernels print
    // "GPU reset begin!" from amdgpu_device_gpu_recover().
    switch (scope) {
    case ResetScope::None:
        m_Kmsg->Forbid("Queues reset on process");                     // kfd_signal_reset_event()
        m_Kmsg->Forbid("queue id 0x[0-9a-f]+ at pasid \\d+ is reset"); // set_queue_as_reset()
        m_Kmsg->Forbid("GPU reset begin");
        m_Kmsg->Forbid("GPU reset\\(\\d+\\)");
        break;

    case ResetScope::Full:
        // amdkfd_fence_wait_timeout()
        m_Kmsg->Allow("qcm fence wait loop timeout expired");
        // unmap_queues_cpsch()
        m_Kmsg->Allow("The cp might be in an unrecoverable state");
        // kfd_dqm_set_queues_as_reset()
        m_Kmsg->Allow("GPU reset: queues of \\d+ process\\(es\\) are no longer usable");
        // kfd_suspend_all_processes(), pr_err() without a device
        m_Kmsg->Allow("^amdgpu: Failed to suspend process pid \\d+$");
        // evict_process_queues_cpsch(), MES only: one queue, or all queues of the
        // process when the firmware supports remove-all
        if (m_Scheduler == QueueScheduler::Mes) {
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+: Failed to evict queue \\d+$");
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+: Failed to evict queues of pasid "
                          "0x[0-9a-f]+$");
            // remove_all_kfd_queues_mes(), from halt_cpsch() when the reset stops
            // the scheduler: one queue, or all queues of a process when the
            // firmware supports remove-all
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+: remove_all_kfd_queues_mes: Failed to remove "
                          "queue \\d+ for dev \\d+$");
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+: remove_all_kfd_queues_mes: Failed to remove "
                          "queues of pasid 0x[0-9a-f]+ for dev \\d+$");
        }
        m_Kmsg->Require("GPU reset\\(\\d+\\) succeeded");
        m_Kmsg->Forbid("GPU reset\\(\\d+\\) failed");
        // fall through: a full reset may follow a failed per-queue reset
    case ResetScope::PerQueue:
        // wq_cpu_intensive_report(): a preemption timeout holds dqm_lock in
        // amdkfd_fence_wait_timeout()'s busy loop, and kfd_sdma_activity_worker
        // (run on sdma_* sysfs reads) spins on that lock long enough to be reported.
        m_Kmsg->Allow("^workqueue: kfd_sdma_activity_worker \\[amdgpu\\] hogged CPU for "
                      ">\\d+us \\d+ times, consider switching to WQ_UNBOUND$");
        // kfd_check_hiq_mqd_doorbell_id()
        m_Kmsg->Allow("Queue preemption failed for queue with doorbell_id");
        // set_queue_as_reset()
        m_Kmsg->Allow("queue id 0x[0-9a-f]+ at pasid \\d+ is reset");
        // kfd_signal_reset_event()
        m_Kmsg->Allow("Queues reset on process");
        // mes_v*_submit_pkt_and_poll_completion()
        if (m_Scheduler == QueueScheduler::Mes)
            m_Kmsg->Allow("MES(\\(\\d+(, \\d+)?\\))? failed to respond to "
                          "msg=(REMOVE_QUEUE|SUSPEND)");
        if (m_Scheduler == QueueScheduler::Mes) {
            // amdgpu_vm_print_task_info(), called by reset_queues_mes() for the
            // process owning the reset queues; dev_err(" Process %s pid %d
            // thread %s pid %d"), hence the two spaces after the device prefix.
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+:  Process .* pid \\d+ thread .* pid \\d+$");
            // amdgpu_mes_suspend()
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+: failed to suspend all gangs$");
            // mes_v1x_0_reset_queue_mmio(), compute queue branch
            m_Kmsg->Allow("^amdgpu [0-9a-f:.]+: failed to wait on hqd deactivate$");
        }
        if (scope == ResetScope::PerQueue) {
            m_Kmsg->Require("Queues reset on process");
            m_Kmsg->Forbid("GPU reset begin");
            m_Kmsg->Forbid("GPU reset\\(\\d+\\)");
        }
        break;
    }
}

void KFDResetTest::AllowDmesg(const std::string &re) {
    if (m_Kmsg)
        m_Kmsg->AllowAlways(re);
}

AssertionResult KFDResetTest::WaitForDmesg(const std::string &re, unsigned int timeoutMs,
                                           std::string *line) {
    if (!m_Kmsg)
        return AssertionFailure() << "kernel log monitor not running";
    return m_Kmsg->Wait(re, timeoutMs, line);
}

void KFDResetTest::MarkRunUntrustworthy(const std::string &reason) {
    if (getpid() != m_ParentPid) {
        ADD_FAILURE() << "MarkRunUntrustworthy() must be called from the parent; report the "
                         "condition over the ResetPeer";
        return;
    }
    const std::string test = CurrentTestName();
    if (s_RunTrust.Mark(reason, test))
        LOG() << "Reset lane: later KFDReset tests in this process will fail: " << reason
              << " in " << test << std::endl;
}

AssertionResult KFDResetTest::CheckDmesg() {
    if (!m_Kmsg || !m_Kmsg->IsOpen())
        return AssertionFailure() << "kernel log monitor not running";
    return m_Kmsg->Check();
}

/* ---------------------------------------------------------------------- */

namespace {

/*
 * debugfs kfd/mqds (kfd_debugfs_mqds_by_process(), pqm_debugfs_mqds()):
 *   "Process <tgid> PASID <n>:"
 *   "  Compute queue on device <gpu_id hex>" / "  SDMA queue on device <hex>"
 *   followed by MQD dumps.
 */
bool ParseMqds(const std::string &text, HSAuint32 gpuId, ResetSnapshot *s, std::string *why) {
    std::istringstream in(text);
    std::string line;
    pid_t cur = -1;

    while (std::getline(in, line)) {
        if (StartsWith(line, "Process ")) {
            char *end = nullptr;
            long pid = strtol(line.c_str() + 8, &end, 10);
            if (end == line.c_str() + 8 || pid <= 0) {
                *why = "cannot parse kfd/mqds line \"" + line + "\"";
                return false;
            }
            cur = (pid_t)pid;
            s->kfdProcesses.insert(cur);
            s->queues[cur] += 0;
            continue;
        }

        std::string t = Trim(line);
        if (!StartsWith(t, "Compute queue on device ") && !StartsWith(t, "SDMA queue on device ") &&
            !StartsWith(t, "Queue node with bad user queue type "))
            continue;
        if (cur < 0) {
            *why = "kfd/mqds queue line before any process: \"" + line + "\"";
            return false;
        }
        size_t at = t.rfind("on device ");
        char *end = nullptr;
        unsigned long id = strtoul(t.c_str() + at + 10, &end, 16);
        if (end == t.c_str() + at + 10) {
            *why = "cannot parse kfd/mqds line \"" + line + "\"";
            return false;
        }
        if (id == gpuId)
            s->queues[cur]++;
    }
    return true;
}

enum HqdsParse { HQDS_OK, HQDS_STOPPED, HQDS_ERROR };

/*
 * debugfs kfd/hqds (kfd_debugfs_hqds_by_device(), dqm_debugfs_hqds()):
 *   "Node <n>, gpu_id <hex>:"
 *   "   Inst <x>, HIQ on MEC <m> Pipe <p> Queue <q>"   + register dump
 *   " Inst <x>,  CP Pipe <p>, Queue <q>"               + register dump
 *   "  SDMA Engine <e>, RLC <q>"                       + register dump
 * or " Device is stopped" while the scheduler is down (e.g. mid-reset).
 * Register dumps (seq_reg_dump()) are "    <addr>: <val> <val> ..." over
 * CP_MQD_BASE_ADDR..CP_HQD_PQ_WPTR_HI, so the third value is CP_HQD_ACTIVE.
 */
HqdsParse ParseHqds(const std::string &text, HSAuint32 gpuId, unsigned *active, std::string *why) {
    std::istringstream in(text);
    std::string line;
    bool inSection = false, found = false, wantDump = false;

    *active = 0;
    while (std::getline(in, line)) {
        if (StartsWith(line, "Node ") && line.find(", gpu_id ") != std::string::npos) {
            if (wantDump) {
                *why = "kfd/hqds CP queue without a register dump";
                return HQDS_ERROR;
            }
            unsigned long id = strtoul(line.c_str() + line.find(", gpu_id ") + 9, nullptr, 16);
            inSection = id == gpuId;
            found |= inSection;
            continue;
        }
        if (!inSection)
            continue;
        if (line.find("Device is stopped") != std::string::npos)
            return HQDS_STOPPED;
        if (line.find("CP Pipe") != std::string::npos) {
            if (wantDump) {
                *why = "kfd/hqds CP queue without a register dump";
                return HQDS_ERROR;
            }
            wantDump = true;
            continue;
        }
        if (line.find("HIQ on MEC") != std::string::npos ||
            line.find("SDMA Engine") != std::string::npos) {
            if (wantDump) {
                *why = "kfd/hqds CP queue without a register dump";
                return HQDS_ERROR;
            }
            continue;
        }
        if (!wantDump)
            continue;

        // First dump line of a CP queue: "<addr>: <MQD_BASE> <MQD_BASE_HI> <HQD_ACTIVE> ..."
        wantDump = false;
        size_t colon = line.find(':');
        if (colon == std::string::npos) {
            *why = "cannot parse kfd/hqds dump line \"" + line + "\"";
            return HQDS_ERROR;
        }
        std::istringstream vals(line.substr(colon + 1));
        std::string v[3];
        if (!(vals >> v[0] >> v[1] >> v[2])) {
            *why = "kfd/hqds dump line has fewer than 3 registers: \"" + line + "\"";
            return HQDS_ERROR;
        }
        char *end = nullptr;
        unsigned long hqdActive = strtoul(v[2].c_str(), &end, 16);
        if (*end) {
            *why = "cannot parse kfd/hqds dump line \"" + line + "\"";
            return HQDS_ERROR;
        }
        // Every CP Pipe/Queue dump is read and bit 0 of CP_HQD_ACTIVE is counted. On gfx950
        // SPX, XCC0 reports 0x1 and XCC1-7 report 0x2 for one PM4 queue, so "& 1" counts the
        // queue once.
        if (hqdActive & 1)
            (*active)++;
    }
    if (wantDump) {
        *why = "kfd/hqds CP queue without a register dump";
        return HQDS_ERROR;
    }
    if (!found) {
        *why = "gpu_id 0x" + Hex(gpuId) + " not found in kfd/hqds";
        return HQDS_ERROR;
    }
    return HQDS_OK;
}

/*
 * debugfs dri/<minor>/amdgpu_gem_info (amdgpu_debugfs_gem_info_show()):
 *   "pid <pid> command <comm>:" per DRM file, then one
 *   "\t\t0x<handle>: <size> byte <placement> ..." line per GEM object
 *   (amdgpu_bo_print_info()), possibly followed by fence lines.
 */
bool ParseGemInfo(const std::string &text, ResetSnapshot *s, std::string *why) {
    std::istringstream in(text);
    std::string line;
    pid_t cur = -1;

    while (std::getline(in, line)) {
        if (StartsWith(line, "pid ")) {
            char *end = nullptr;
            long pid = strtol(line.c_str() + 4, &end, 10);
            if (end == line.c_str() + 4) {
                *why = "cannot parse amdgpu_gem_info line \"" + line + "\"";
                return false;
            }
            cur = (pid_t)pid;
            s->gemObjects[cur] += 0;
            continue;
        }
        std::string t = Trim(line);
        if (StartsWith(t, "0x") && t.find(" byte ") != std::string::npos && cur >= 0)
            s->gemObjects[cur]++;
    }
    return true;
}

}  // namespace

AssertionResult KFDResetTest::TakeSnapshot(ResetSnapshot *s) {
    std::string text, why;
    const HSAuint64 deadline = NowMs() + 10000;

    s->kfdProcesses.clear();
    s->queues.clear();
    s->gemObjects.clear();
    s->activeCpHqds = 0;
    s->vramUsedBytes = 0;

    if (s_DeviceWedged.load())
        return AssertionFailure() << "device wedged by an earlier reset; reboot required";

    // KFD processes: sysfs proc dir plus the processes kfd/mqds lists.
    DIR *dir = opendir("/sys/class/kfd/kfd/proc");
    if (dir) {
        struct dirent *de;
        while ((de = readdir(dir)) != nullptr) {
            char *end = nullptr;
            long pid = strtol(de->d_name, &end, 10);
            if (*end == '\0' && end != de->d_name && pid > 0)
                s->kfdProcesses.insert((pid_t)pid);
        }
        closedir(dir);
    }

    if (!ReadFile(KFD_DEBUGFS "mqds", &text, &why))
        return AssertionFailure() << why;
    if (!ParseMqds(text, m_GpuId, s, &why))
        return AssertionFailure() << why;
    if (!s->kfdProcesses.count(getpid()))
        return AssertionFailure() << "own pid " << getpid() << " missing from kfd/mqds";

    for (;;) {
        if (!ReadFile(KFD_DEBUGFS "hqds", &text, &why))
            return AssertionFailure() << why;
        HqdsParse r = ParseHqds(text, m_GpuId, &s->activeCpHqds, &why);
        if (r == HQDS_OK)
            break;
        if (r == HQDS_ERROR)
            return AssertionFailure() << why;
        if (NowMs() >= deadline)
            return AssertionFailure() << "kfd/hqds reports the device stopped for 10 s";
        Delay(100);
    }

    // Any DRM ioctl moves drm_file ownership to the caller (drm_file_update_pid()),
    // so a forked child using an inherited fd makes our files look like the child's.
    // Take them back before reading amdgpu_gem_info.
    // libhsakmt holds render fds of its own, so walk all of ours.
    if (getpid() == m_ParentPid) {
        DIR *fds = opendir("/proc/self/fd");
        struct dirent *de;
        while (fds && (de = readdir(fds)) != nullptr) {
            char link[64];
            const std::string path = std::string("/proc/self/fd/") + de->d_name;
            ssize_t n = readlink(path.c_str(), link, sizeof(link) - 1);
            if (n <= 0)
                continue;
            link[n] = '\0';
            if (!StartsWith(link, "/dev/dri/"))
                continue;
            drmVersionPtr v = drmGetVersion(atoi(de->d_name));
            if (v)
                drmFreeVersion(v);
        }
        if (fds)
            closedir(fds);
    }

    if (!ReadFile(m_DriDebugfs + "/amdgpu_gem_info", &text, &why))
        return AssertionFailure() << why;
    if (!ParseGemInfo(text, s, &why))
        return AssertionFailure() << why;

    long long vram;
    const std::string vramPath = "/sys/bus/pci/devices/" + m_PciBdf + "/mem_info_vram_used";
    if (!ReadInt(vramPath, &vram))
        return AssertionFailure() << "cannot read " << vramPath;
    s->vramUsedBytes = (HSAuint64)vram;

    return AssertionSuccess();
}

AssertionResult KFDResetTest::SnapshotMatches(const ResetSnapshot &base, unsigned int settleMs) {
    const HSAuint64 start = NowMs();

    for (;;) {
        ResetSnapshot now;
        std::vector<std::string> diffs;

        AssertionResult snap = TakeSnapshot(&now);
        if (!snap)
            return snap;

        for (pid_t pid : m_SpawnedPids) {
            if (now.kfdProcesses.count(pid))
                diffs.push_back("child " + std::to_string(pid) + " still has a KFD process");
            if (now.queues.count(pid) && now.queues[pid])
                diffs.push_back("child " + std::to_string(pid) + " still has " +
                                std::to_string(now.queues[pid]) + " queue(s)");
            // A dead child's pid can still label one of our DRM files (see
            // TakeSnapshot()), so only a live child is blamed for one.
            if (now.gemObjects.count(pid) && kill(pid, 0) == 0)
                diffs.push_back("child " + std::to_string(pid) + " still has a DRM file with " +
                                std::to_string(now.gemObjects[pid]) + " GEM object(s)");
        }
        for (pid_t pid : now.kfdProcesses) {
            if (!base.kfdProcesses.count(pid) && !m_SpawnedPids.count(pid))
                diffs.push_back("unexpected KFD process " + std::to_string(pid) +
                                " (the lane box must be exclusive)");
        }
        for (const std::pair<const pid_t, unsigned> &q : base.queues) {
            std::map<pid_t, unsigned>::const_iterator it = now.queues.find(q.first);
            if (it != now.queues.end() && it->second != q.second)
                diffs.push_back("pid " + std::to_string(q.first) + " has " +
                                std::to_string(it->second) + " queue(s), baseline " +
                                std::to_string(q.second));
        }
        // MES maps queues itself and kfd/hqds dumps only zeros there, so active
        // HQDs are not observable on MES.
        if (m_Scheduler != QueueScheduler::Mes && now.activeCpHqds != base.activeCpHqds)
            diffs.push_back(std::to_string(now.activeCpHqds) + " active CP HQD(s), baseline " +
                            std::to_string(base.activeCpHqds));
        const HSAuint64 drift = now.vramUsedBytes > base.vramUsedBytes ?
                                now.vramUsedBytes - base.vramUsedBytes :
                                base.vramUsedBytes - now.vramUsedBytes;
        if (drift > m_VramToleranceBytes)
            diffs.push_back("VRAM used " + std::to_string(now.vramUsedBytes) + " bytes, baseline " +
                            std::to_string(base.vramUsedBytes) + " (tolerance " +
                            std::to_string(m_VramToleranceBytes) + ")");

        if (diffs.empty())
            return AssertionSuccess();

        const HSAuint64 waited = NowMs() - start;
        if (waited >= settleMs) {
            AssertionResult res = AssertionFailure();
            res << "state differs from the baseline after " << waited << " ms:";
            for (const std::string &d : diffs)
                res << "\n  " << d;
            return res;
        }
        Delay(100);
    }
}

AssertionResult KFDResetTest::DeviceUsable(unsigned int node) {
    if (s_DeviceWedged.load())
        return AssertionFailure() << "device wedged by an earlier reset; reboot required";

    // After a full reset the parent's own VM is not a fair witness (see
    // s_ParentCrossedFullReset): check from a fresh child instead.
    if (getpid() == m_ParentPid && s_ParentCrossedFullReset.load()) {
        AssertionResult r = RunInChild([this, node](ResetPeer&) {
            AssertionResult usable = DeviceUsable(node);
            EXPECT_TRUE(usable);
        });
        if (!r)
            return AssertionFailure() << "device check in a fresh child failed: " << r.message();
        return AssertionSuccess();
    }

    HsaMemoryBuffer destBuf(PAGE_SIZE, node, false);
    PM4Queue queue;
    HSAKMT_STATUS st;
    const HSAuint64 deadline = NowMs() + 15000;

    // Queue creation may fail for a while after a reset.
    while ((st = queue.Create(node)) != HSAKMT_STATUS_SUCCESS) {
        if (NowMs() >= deadline)
            return AssertionFailure() << "cannot create a queue on node " << node
                                      << " for 15 s (status " << st << ")";
        Delay(200);
    }

    destBuf.Fill(0xFF);
    queue.PlaceAndSubmitPacket(PM4WriteDataPacket(destBuf.As<unsigned int*>(), 0, 0));
    // WRITE_DATA can leave the data in the GPU L2; RELEASE_MEM writes it back.
    queue.PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(queue.GetFamilyId(), true, 0, 0));
    const bool written = WaitOnValue(destBuf.As<unsigned int*>(), 0, 10000);
    st = queue.Destroy();

    if (!written)
        return AssertionFailure() << "write-data packet on node " << node
                                  << " did not complete within 10 s";
    if (st != HSAKMT_STATUS_SUCCESS)
        return AssertionFailure() << "destroying the queue on node " << node
                                  << " failed (status " << st << ")";
    return AssertionSuccess();
}

/* ---------------------------------------------------------------------- */

/**
 * KFDResetTest.SnapshotNoOp
 *
 * No reset. Checks the leak detection itself: while a child holds a queue and
 * 2 MiB of VRAM the snapshot must differ from the baseline and name the child;
 * once it exits, and after a second child did some work, it must match again.
 */
TEST_F(KFDResetTest, SnapshotNoOp) {
    TEST_START(TESTPROFILE_RUNALL);

    Child *child = SpawnChild([this](ResetPeer &peer) {
        PM4Queue queue;
        ASSERT_SUCCESS(queue.Create(m_Node));
        HsaMemoryBuffer vram(2 * 1024 * 1024, m_Node, false/*zero*/, true/*local*/);
        ASSERT_TRUE(peer.Send('r')) << "parent gone";
        char cmd = 0;
        ASSERT_TRUE(peer.Recv(&cmd, ChildWaitTimeoutMs())) << "timed out waiting for parent";
        ASSERT_EQ('d', cmd);
        EXPECT_SUCCESS(queue.Destroy());
    });
    ASSERT_NOTNULL(child);
    const pid_t pid = child->pid;

    char msg = 0;
    ASSERT_TRUE(child->peer.Recv(&msg, ChildWaitTimeoutMs())) << "timed out waiting for child";
    ASSERT_EQ('r', msg);

    // Positive control: the live child's KFD process, queue and VRAM must be noticed.
    AssertionResult dirty = SnapshotMatches(m_Baseline, 0);
    const std::string diff = dirty.message();
    const std::string who = "child " + std::to_string(pid);
    EXPECT_FALSE(dirty) << "snapshot did not notice " << who;
    EXPECT_NE(std::string::npos, diff.find(who + " still has a KFD process")) << diff;
    EXPECT_NE(std::string::npos, diff.find(who + " still has 1 queue(s)")) << diff;
    EXPECT_NE(std::string::npos, diff.find("VRAM used ")) << diff;
    // kfd/hqds shows only HWS-mapped queues; MES maps queues itself.
    if (Scheduler() == QueueScheduler::Hws) {
        EXPECT_NE(std::string::npos, diff.find(" active CP HQD(s), baseline ")) << diff;
    }
    // Whether the child's DRM file is listed under its pid depends on libdrm
    // device sharing after fork, so it is only logged.
    if (diff.find(who + " still has a DRM file") == std::string::npos)
        LOG() << "No DRM file attributed to " << who << std::endl;

    ASSERT_TRUE(child->peer.Send('d')) << "child gone";
    ASSERT_TRUE(ReapChild(child));

    ASSERT_TRUE(RunInChild([this](ResetPeer&) {
        EXPECT_TRUE(DeviceUsable(m_Node));
    }));

    EXPECT_TRUE(SnapshotMatches(m_Baseline, 10000));

    TEST_END
}

/**
 * KFDResetTest.SmokePreemptFail
 *
 * A child hangs a compute queue with a bad packet and destroys it. The failed
 * preemption must reset only that queue: the child gets a GPU_HANG HW
 * exception with MemoryLost set, the parent gets nothing and the GPU is not
 * reset.
 */
TEST_F(KFDResetTest, SmokePreemptFail) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_PER_QUEUE_RESET));
    ExpectReset(ResetScope::PerQueue);

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    ASSERT_TRUE(RunInChild([this](ResetPeer&) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());

        HangResult hang;
        ASSERT_TRUE(HangByPreemptFail(m_Node, &hang));

        HwExceptionInfo info = {};
        ASSERT_TRUE(watch.Wait(ResetTimeoutMs(), &info));
        EXPECT_EQ(1u, info.memoryLost);
        EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause);
        EXPECT_EQ(m_Node, info.nodeId);
    }));

    EXPECT_TRUE(parentWatch.ExpectNone(500));
    EXPECT_TRUE(DeviceUsable(m_Node));

    TEST_END
}

/**
 * KFDResetTest.SmokeEndlessKernel_NoCwsr
 *
 * As SmokePreemptFail, but the queue runs an endless kernel. Needs
 * amdgpu.cwsr_enable=0 so the wave cannot be context-saved.
 */
TEST_F(KFDResetTest, SmokeEndlessKernel_NoCwsr) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_CWSR_DISABLED | NEED_PER_QUEUE_RESET));
    ExpectReset(ResetScope::PerQueue);

    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    ASSERT_TRUE(RunInChild([this](ResetPeer&) {
        HwExceptionWatcher watch(m_Node);
        ASSERT_SUCCESS(watch.Status());

        HangResult hang;
        ASSERT_TRUE(HangByEndlessKernel(m_Node, &hang));

        HwExceptionInfo info = {};
        ASSERT_TRUE(watch.Wait(ResetTimeoutMs(), &info));
        EXPECT_EQ(1u, info.memoryLost);
        EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause);
        EXPECT_EQ(m_Node, info.nodeId);
    }));

    EXPECT_TRUE(parentWatch.ExpectNone(500));
    EXPECT_TRUE(DeviceUsable(m_Node));

    TEST_END
}

/*
 * Body shared by the full-reset smoke tests, a macro because it needs the
 * fixture's protected members and gtest ASSERTs: a victim child keeps a
 * working queue across the reset; both the child and the parent must receive
 * the HW exception, and ForceFullReset() checks the device is usable again.
 */
#define FULL_RESET_SMOKE(method)                                                        \
    do {                                                                                \
        ExpectReset(ResetScope::Full);                                                  \
                                                                                        \
        HwExceptionWatcher parentWatch(m_Node);                                         \
        ASSERT_SUCCESS(parentWatch.Status());                                           \
                                                                                        \
        Child *victim = SpawnChild([this](ResetPeer &peer) {                            \
            HwExceptionWatcher watch(m_Node);                                           \
            ASSERT_SUCCESS(watch.Status());                                             \
                                                                                        \
            HsaMemoryBuffer destBuf(PAGE_SIZE, m_Node, false);                          \
            PM4Queue queue;                                                             \
            ASSERT_SUCCESS(queue.Create(m_Node));                                       \
            destBuf.Fill(0xFF);                                                         \
            queue.PlaceAndSubmitPacket(PM4WriteDataPacket(destBuf.As<unsigned int*>(),  \
                                                          0, 0));                       \
            queue.PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(queue.GetFamilyId(),      \
                                                              true, 0, 0));             \
            ASSERT_TRUE(WaitOnValue(destBuf.As<unsigned int*>(), 0, 10000))             \
                << "victim queue does not work";                                        \
            ASSERT_TRUE(peer.Send('r')) << "parent gone";                               \
                                                                                        \
            HwExceptionInfo info = {};                                                  \
            EXPECT_TRUE(watch.Wait(ResetTimeoutMs(), &info));                           \
            EXPECT_EQ(1u, info.memoryLost);                                             \
            EXPECT_EQ(HSA_EVENTID_HW_EXCEPTION_GPU_HANG, info.resetCause);              \
                                                                                        \
            char cmd = 0;                                                               \
            ASSERT_TRUE(peer.Recv(&cmd, ResetTimeoutMs())) << "timed out on parent";    \
            ASSERT_EQ('d', cmd);                                                        \
            /* The queue was reset; its destroy status is not judged. */                \
            queue.Destroy();                                                            \
        });                                                                             \
        ASSERT_NOTNULL(victim);                                                         \
                                                                                        \
        char msg = 0;                                                                   \
        ASSERT_TRUE(victim->peer.Recv(&msg, ChildWaitTimeoutMs()))                      \
            << "timed out waiting for the victim";                                      \
        ASSERT_EQ('r', msg);                                                            \
                                                                                        \
        HSAuint64 elapsedMs = 0;                                                        \
        ASSERT_TRUE(ForceFullReset(method, &elapsedMs));                                \
        LOG() << "Full reset took " << elapsedMs << " ms" << std::endl;                 \
                                                                                        \
        HwExceptionInfo info = {};                                                      \
        EXPECT_TRUE(parentWatch.Wait(ResetTimeoutMs(), &info));                         \
                                                                                        \
        ASSERT_TRUE(victim->peer.Send('d')) << "victim gone";                           \
        EXPECT_TRUE(ReapChild(victim));                                                 \
    } while (0)

/**
 * KFDResetTest.SmokeHangHwsFullReset_HwsOnly
 *
 * Hang the HW scheduler through debugfs kfd/hang_hws. The resulting full GPU
 * reset must succeed, every KFD process (the victim child and the parent)
 * must get the HW exception, and the device must be usable afterwards.
 * Only HWS supports hang_hws.
 */
TEST_F(KFDResetTest, SmokeHangHwsFullReset_HwsOnly) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_HWS | NEED_GPU_RECOVERY));
    FULL_RESET_SMOKE(FullResetMethod::HangHws);

    TEST_END
}

/**
 * KFDResetTest.SmokeGpuRecoverFullReset
 *
 * As SmokeHangHwsFullReset_HwsOnly, with the reset forced through debugfs
 * dri/<minor>/amdgpu_gpu_recover. Works with HWS and MES.
 */
TEST_F(KFDResetTest, SmokeGpuRecoverFullReset) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(Require(NEED_GPU_RECOVERY));
    FULL_RESET_SMOKE(FullResetMethod::GpuRecover);

    TEST_END
}

#undef FULL_RESET_SMOKE

/*
 * ResetLaneLogicTest: GPU-free checks of the reset lane's decision helpers. Not
 * named KFDReset*, so they run in the default ASIC filters and not in the reset
 * profiles. They use their own RunTrust and never touch s_RunTrust, which would
 * fail every later KFDReset test of the run.
 */
TEST(ResetLaneLogicTest, FullResetRecord) {
    EXPECT_TRUE(IsFullResetRecord("amdgpu 0000:83:00.0: GPU reset(5) succeeded!"));
    EXPECT_TRUE(IsFullResetRecord("amdgpu 0000:83:00.0: VRAM is lost due to GPU reset!"));

    EXPECT_FALSE(IsFullResetRecord("amdgpu 0000:83:00.0: GPU reset(5) failed with error -110"));
    EXPECT_FALSE(IsFullResetRecord("amdgpu 0000:83:00.0: GPU reset begin!"));
    EXPECT_FALSE(IsFullResetRecord("amdgpu 0000:83:00.0: GPU reset() succeeded!"));
    EXPECT_FALSE(IsFullResetRecord("amdgpu 0000:83:00.0: queue id 0x0 at pasid 1 is reset"));
    EXPECT_FALSE(IsFullResetRecord("amdgpu: Queues reset on process 1234"));
    EXPECT_FALSE(IsFullResetRecord(
        "amdgpu 0000:83:00.0: GPU reset: queues of 1 process(es) are no longer usable"));
    EXPECT_FALSE(IsFullResetRecord(""));
}

TEST(ResetLaneLogicTest, FirstReasonWins) {
    RunTrust trust;

    EXPECT_FALSE(trust.Untrusted());
    EXPECT_EQ("", trust.Reason());

    EXPECT_TRUE(trust.Mark("XCC desync", "KFDResetTest.SnapshotNoOp"));
    EXPECT_TRUE(trust.Untrusted());
    EXPECT_FALSE(trust.Mark("it already went through a full reset (ForceFullReset)",
                            "KFDResetTest.Other"));
    EXPECT_EQ("XCC desync in KFDResetTest.SnapshotNoOp", trust.Reason());

    const std::string msg = trust.Message();
    EXPECT_NE(std::string::npos, msg.find("can no longer be trusted: XCC desync in "
                                          "KFDResetTest.SnapshotNoOp;")) << msg;
    EXPECT_EQ(std::string::npos, msg.find("KFDResetTest.Other")) << msg;
}

TEST(ResetLaneLogicTest, ForceFullResetMessage) {
    RunTrust trust;

    trust.Mark("it already went through a full reset (ForceFullReset)",
               "KFDResetTest.SmokeGpuRecoverFullReset");
    const std::string msg = trust.Message();
    EXPECT_NE(std::string::npos, msg.find("already went through a full reset")) << msg;
    EXPECT_NE(std::string::npos, msg.find("KFDResetTest.SmokeGpuRecoverFullReset")) << msg;
}

TEST(ResetLaneLogicTest, CurrentTestName) {
    EXPECT_EQ("ResetLaneLogicTest.CurrentTestName", CurrentTestName());
}
