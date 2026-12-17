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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Dispatch.hpp"
#include "IndirectBuffer.hpp"
#include "PM4Packet.hpp"
#include "PM4Queue.hpp"
#include "SDMAPacket.hpp"
#include "SDMAQueue.hpp"
#include "XgmiOptimizedSDMAQueue.hpp"
#include "kfd_ioctl.h"  // KFD_HW_EXCEPTION_WHOLE_GPU_RESET

/*
 * Full GPU reset across compute partition modes (reset lane, see
 * KFDResetTest.hpp and README.txt).
 *
 * A device split into compute partitions shows one KFD node per partition. A
 * full reset of the device must leave every partition intact: every process
 * gets the reset event, the expected reset method is used, the partition mode
 * and the KFD topology are unchanged, and each partition runs new work within
 * 10 s. The tests run in whatever mode the device is in; run_reset_partitions.sh
 * switches modes between kfdtest invocations.
 *
 * Partition nodes of one device share the PCI domain and device id, and their
 * location_id is the PCI id with the partition number in the low three
 * (function) bits. The fixture derives the device's PCI address from the tested
 * node's location_id, which is right only for the first partition, so --node
 * must name the first partition node (checked).
 *
 * The parent owns no queue. One victim child per partition node keeps a
 * dispatch loop (PM4 queue, copy shader) and a copy loop (SDMA queue) busy
 * until the reset. The parent drives each child over its ResetPeer:
 *   parent -> child  'w'  a full reset is about to start: check the loops are
 *                         still completing work, reply, then expect the
 *                         reset event(s) and report
 *                    'd'  (fresh children) clean up and exit
 *   child -> parent  'r'  ready; 'k' command handled and checks passed;
 *                    'f' command handled but a check failed (see the child's log)
 * Victims reply twice to 'w': once before the reset (loops progressing) and once
 * after their reset events. Children report pass/fail through their exit status;
 * 'k'/'f' only make the log readable and time the fresh children. A child that
 * sees EOF or times out waiting for a command fails and exits.
 *
 * The victims' loops keep ringing doorbells through the reset. The recover path
 * unmaps every KFD doorbell mapping before it suspends the queues, so a store to
 * a doorbell in that window raises SIGBUS; a per-thread guard catches that, and
 * only that (DoorbellFaultGuard). What the loops do after 'w' is logged, not
 * judged: the reset kills their queues.
 *
 * ForceFullReset() marks the parent as having crossed a full reset, after which
 * it must not use the GPU; every later check is a sysfs/debugfs read, an event
 * wait on a watcher created before the reset, or a forked child. A forked child
 * exits with status 1 if its parent had already recorded a failure, so the
 * parent's checks after the reset are collected as text and reported after the
 * last fork.
 *
 * Helpers marked "local copy" duplicate ones from KFDResetTest.cpp, whose
 * helpers are file-local and not exported.
 */

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

class KFDResetPartitionTest : public KFDResetTest {
 protected:
    // The whole test; see the file comment and the test descriptions below.
    void RunPartitionFullReset(FullResetMethod method);
};

namespace {

// Commands, parent -> child.
const char CMD_WATCH = 'w';
const char CMD_DONE = 'd';
// Replies, child -> parent.
const char MSG_READY = 'r';
const char MSG_OK = 'k';
const char MSG_FAILED = 'f';

// Quiet time after a reset event before no further event is assumed.
const unsigned int kQuietMs = 2000;
// Poll time of a "no event" check; events latch, so this only needs to look.
const unsigned int kCheckQuietMs = 100;
// Bound on one operation of a work loop, and on a loop's first completion.
const unsigned int kWorkMs = 10000;
// A process created after the reset must complete work on each partition within this,
// measured by the parent from fork to the child's reply.
const unsigned int kFreshBudgetMs = 10000;
// Dwords copied by each SDMA operation.
const unsigned int kSdmaWords = 64;
// Most partitions a device can have: the partition number lives in the three
// function bits of location_id.
const unsigned int kMaxPartitions = 8;
// How long sysfs may refuse reads (EPERM) after a reset.
const unsigned int kSysfsSettleMs = 10000;

#define KFD_TOPOLOGY "/sys/class/kfd/kfd/topology/"
#define PCI_DEVICES "/sys/bus/pci/devices/"

/*
 * Reset method messages, matched against the kernel log text (the device prefix
 * "amdgpu <bdf>: " included). soc15_asic_reset() prints the method it picks
 * ("MODE1 reset", "MODE2 reset", "BACO reset", "PCI reset", "Link reset");
 * amdgpu_device_mode1_reset() prints "GPU mode1 reset" and "GPU smu mode1 reset"
 * or "GPU psp mode1 reset". GPUs whose reset goes through a per-IP reset handler
 * name the method only in the dynamic-debug message "Getting reset handler for
 * method <n>" (2 = MODE1, 3 = MODE2, the amdgpu.reset_method values); for MODE2
 * that is the only evidence, which is why run_reset_partitions.sh enables it.
 */
const char *const kMode1Re = "(: MODE1 reset|GPU (smu |psp )?mode1 reset|"
                             "Getting reset handler for method 2)$";
const char *const kMode2Re = "(: MODE2 reset|Getting reset handler for method 3)$";
const char *const kOtherRe = ": (BACO|PCI|Link) reset$";

// amdgpu.reset_method values naming a method.
const long long RESET_METHOD_MODE1 = 2;
const long long RESET_METHOD_MODE2 = 3;

enum class ResetKind { Mode1, Mode2 };

const char *ResetKindName(ResetKind k) {
    return k == ResetKind::Mode1 ? "MODE1" : "MODE2";
}

// CLOCK_MONOTONIC in microseconds (local copy: the KFDResetTest.cpp helpers are file-local and not exported).
HSAuint64 MonoUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* ---- sysfs ---------------------------------------------------------------- */

// Read @path into @out; on failure return false with errno in *@err.
bool ReadText(const std::string &path, std::string *out, int *err) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);

    if (fd < 0) {
        *err = errno;
        return false;
    }
    out->clear();
    char buf[4096];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0) {
            *err = errno;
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

std::string TrimWs(const std::string &s) {
    size_t b = s.find_first_not_of(" \t\r\n");

    if (b == std::string::npos)
        return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

bool ParseU64(const std::string &text, HSAuint64 *v) {
    const std::string t = TrimWs(text);
    char *end = nullptr;

    if (t.empty())
        return false;
    errno = 0;
    unsigned long long x = strtoull(t.c_str(), &end, 0);
    if (errno || *end)
        return false;
    *v = x;
    return true;
}

// Read amdgpu module parameter @name.
bool ReadAmdgpuParam(const char *name, long long *v) {
    std::string text;
    int err = 0;

    if (!ReadText(std::string("/sys/module/amdgpu/parameters/") + name, &text, &err))
        return false;
    const std::string t = TrimWs(text);
    char *end = nullptr;
    errno = 0;
    long long x = strtoll(t.c_str(), &end, 0);
    if (errno || end == t.c_str() || *end)
        return false;
    *v = x;
    return true;
}

// One GPU node of the KFD topology, from sysfs.
struct PartNode {
    unsigned int sysfsId;   // topology/nodes/<n>
    int node;               // libhsakmt node id (of the parent, before the reset); -1 if none
    HSAuint32 gpuId;
    HSAuint32 domain;
    HSAuint32 deviceId;
    HSAuint32 locationId;
    HSAuint64 hiveId;
    unsigned int numXcc;
    unsigned int sdma;      // num_sdma_engines
    unsigned int sdmaXgmi;  // num_sdma_xgmi_engines
    unsigned int renderMinor;
};

// The tested device's partitions as sysfs shows them at one point in time.
struct PartLayout {
    std::string bdf;            // PCI address of the device
    std::string computeMode;    // current_compute_partition, "" if the device has none
    std::string memoryMode;     // current_memory_partition, "" if the device has none
    HSAuint64 generation;       // topology/generation_id
    std::vector<PartNode> gpus;    // every GPU node, by sysfs id
    std::vector<PartNode> device;  // the tested device's nodes, by location_id
    unsigned int hivePeers;        // GPU nodes of other devices in the same XGMI hive
                                   // (amdgpu xgmi_hive_info, see ReadLayout)
};

/*
 * Read the topology fresh from sysfs and find the device of gpu_id @selfGpuId.
 * @gpuToNode maps gpu_id to the libhsakmt node id. A read that fails stops the
 * scan; *@err receives its errno (0 for anything else), so a caller can retry on
 * EPERM, which sysfs returns while a reset is still settling.
 */
AssertionResult ReadLayout(HSAuint32 selfGpuId, const std::map<HSAuint32, int> &gpuToNode,
                           PartLayout *l, int *err) {
    std::string text;

    *err = 0;
    l->gpus.clear();
    l->device.clear();
    l->hivePeers = 0;

    if (!ReadText(KFD_TOPOLOGY "generation_id", &text, err) || !ParseU64(text, &l->generation))
        return AssertionFailure() << "cannot read " KFD_TOPOLOGY "generation_id"
                                  << (*err ? std::string(": ") + strerror(*err) : "");

    DIR *dir = opendir(KFD_TOPOLOGY "nodes");
    if (!dir) {
        *err = errno;
        return AssertionFailure() << "cannot list " KFD_TOPOLOGY "nodes: " << strerror(*err);
    }
    std::vector<unsigned int> ids;
    struct dirent *de;
    while ((de = readdir(dir)) != nullptr) {
        char *end = nullptr;
        unsigned long id = strtoul(de->d_name, &end, 10);
        if (end != de->d_name && *end == '\0')
            ids.push_back((unsigned int)id);
    }
    closedir(dir);
    std::sort(ids.begin(), ids.end());

    for (unsigned int id : ids) {
        const std::string base = KFD_TOPOLOGY "nodes/" + std::to_string(id) + "/";
        HSAuint64 gpuId = 0;

        if (!ReadText(base + "gpu_id", &text, err) || !ParseU64(text, &gpuId))
            return AssertionFailure() << "cannot read " << base << "gpu_id"
                                      << (*err ? std::string(": ") + strerror(*err) : "");
        if (!gpuId)
            continue;  // CPU node
        if (!ReadText(base + "properties", &text, err))
            return AssertionFailure() << "cannot read " << base << "properties: " << strerror(*err);

        std::map<std::string, HSAuint64> props;
        std::istringstream in(text);
        std::string key;
        unsigned long long value;
        while (in >> key >> value)
            props[key] = value;

        static const char *const needed[] = {
            "domain", "device_id", "location_id", "hive_id", "num_xcc", "num_sdma_engines",
            "num_sdma_xgmi_engines", "drm_render_minor",
        };
        for (const char *k : needed)
            if (!props.count(k))
                return AssertionFailure() << base << "properties has no " << k;

        PartNode n;
        n.sysfsId = id;
        std::map<HSAuint32, int>::const_iterator it = gpuToNode.find((HSAuint32)gpuId);
        n.node = it == gpuToNode.end() ? -1 : it->second;
        n.gpuId = (HSAuint32)gpuId;
        n.domain = (HSAuint32)props["domain"];
        n.deviceId = (HSAuint32)props["device_id"];
        n.locationId = (HSAuint32)props["location_id"];
        n.hiveId = props["hive_id"];
        n.numXcc = (unsigned int)props["num_xcc"];
        n.sdma = (unsigned int)props["num_sdma_engines"];
        n.sdmaXgmi = (unsigned int)props["num_sdma_xgmi_engines"];
        n.renderMinor = (unsigned int)props["drm_render_minor"];
        l->gpus.push_back(n);
    }

    const PartNode *self = nullptr;
    for (const PartNode &n : l->gpus)
        if (n.gpuId == selfGpuId)
            self = &n;
    if (!self)
        return AssertionFailure() << "gpu_id 0x" << std::hex << selfGpuId << std::dec
                                  << " of the tested node is not in the KFD topology";

    for (const PartNode &n : l->gpus)
        if (n.domain == self->domain && n.deviceId == self->deviceId &&
            (n.locationId & ~7u) == (self->locationId & ~7u))
            l->device.push_back(n);
    std::sort(l->device.begin(), l->device.end(),
              [](const PartNode &a, const PartNode &b) { return a.locationId < b.locationId; });

    const PartNode &first = l->device[0];
    char bdf[32];
    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x", first.domain, (first.locationId >> 8) & 0xff,
             (first.locationId >> 3) & 0x1f, first.locationId & 0x7);
    l->bdf = bdf;

    struct { const char *file; std::string *out; } modes[] = {
        { "current_compute_partition", &l->computeMode },
        { "current_memory_partition", &l->memoryMode },
    };
    for (auto &m : modes) {
        const std::string path = std::string(PCI_DEVICES) + l->bdf + "/" + m.file;
        int e = 0;
        if (ReadText(path, &text, &e)) {
            *m.out = TrimWs(text);
        } else if (e == ENOENT) {
            m.out->clear();  // the device has no partitions
        } else {
            *err = e;
            return AssertionFailure() << "cannot read " << path << ": " << strerror(e);
        }
    }

    // Hive peers come from amdgpu's xgmi_hive_info, not from KFD's hive_id: the
    // two match only with amdgpu.use_xgmi_p2p=1, but a full reset takes down the
    // whole XGMI hive either way. A device without xgmi_hive_info has no peers.
    std::string myHive;
    int e = 0;
    const std::string hivePath = "/xgmi_hive_info/xgmi_hive_id";
    if (ReadText(std::string(PCI_DEVICES) + l->bdf + hivePath, &text, &e)) {
        myHive = TrimWs(text);
    } else if (e != ENOENT) {
        *err = e;
        return AssertionFailure() << "cannot read " << PCI_DEVICES << l->bdf << hivePath << ": "
                                  << strerror(e);
    }
    if (!myHive.empty()) {
        // Group the other GPU nodes by PCI device (domain, locationId & ~7) and
        // derive each group's BDF from its lowest locationId, as for the device
        // under test above.
        std::map<std::pair<HSAuint32, HSAuint32>, const PartNode *> peerDevs;
        for (const PartNode &n : l->gpus) {
            bool mine = false;
            for (const PartNode &d : l->device)
                mine |= d.gpuId == n.gpuId;
            if (mine)
                continue;
            const std::pair<HSAuint32, HSAuint32> key(n.domain, n.locationId & ~7u);
            std::map<std::pair<HSAuint32, HSAuint32>, const PartNode *>::iterator it =
                peerDevs.find(key);
            if (it == peerDevs.end())
                peerDevs[key] = &n;
            else if (n.locationId < it->second->locationId)
                it->second = &n;
        }
        for (const auto &pd : peerDevs) {
            const PartNode &first = *pd.second;
            char pbdf[32];
            snprintf(pbdf, sizeof(pbdf), "%04x:%02x:%02x.%x", first.domain,
                     (first.locationId >> 8) & 0xff, (first.locationId >> 3) & 0x1f,
                     first.locationId & 0x7);
            // A missing PCI directory is a BDF derivation error; a missing
            // xgmi_hive_info under an existing one just means "not in a hive".
            struct stat st;
            const std::string pdir = std::string(PCI_DEVICES) + pbdf;
            if (stat(pdir.c_str(), &st) != 0) {
                *err = errno;
                return AssertionFailure() << "node " << first.sysfsId << " (gpu_id 0x" << std::hex
                                          << first.gpuId << std::dec << "): derived BDF " << pbdf
                                          << " has no PCI device " << pdir << ": "
                                          << strerror(errno);
            }
            std::string h;
            e = 0;
            if (ReadText(pdir + hivePath, &text, &e)) {
                h = TrimWs(text);
            } else if (e != ENOENT) {
                *err = e;
                return AssertionFailure() << "cannot read " << pdir << hivePath << ": "
                                          << strerror(e);
            }
            if (h != myHive)
                continue;
            for (const PartNode &n : l->gpus)
                if (n.domain == first.domain && (n.locationId & ~7u) == pd.first.second)
                    l->hivePeers++;
        }
    }
    return AssertionSuccess();
}

// ReadLayout(), retried for up to kSysfsSettleMs while sysfs answers EPERM.
AssertionResult ReadLayoutSettled(HSAuint32 selfGpuId, const std::map<HSAuint32, int> &gpuToNode,
                                  PartLayout *l) {
    const HSAuint64 deadline = MonoUs() + (HSAuint64)kSysfsSettleMs * 1000;

    for (;;) {
        int err = 0;
        AssertionResult r = ReadLayout(selfGpuId, gpuToNode, l, &err);

        if (r || err != EPERM || MonoUs() >= deadline)
            return r;
        Delay(200);
    }
}

std::string ModeName(const std::string &mode) {
    return mode.empty() ? "(none)" : mode;
}

// The layout as a table, for the log.
std::string Describe(const PartLayout &l) {
    std::ostringstream s;

    s << "PCI " << l.bdf << ": compute partition " << ModeName(l.computeMode)
      << ", memory partition " << ModeName(l.memoryMode) << ", topology generation "
      << l.generation << ", " << l.device.size() << " node(s), " << l.hivePeers
      << " hive peer node(s) (from amdgpu xgmi_hive_info)\n"
      << "  node sysfs   gpu_id location_id num_xcc sdma sdma_xgmi render hive_id\n";
    for (const PartNode &n : l.device) {
        char line[160];
        snprintf(line, sizeof(line), "  %4d %5u %8x %11x %7u %4u %9u %6u %llx\n", n.node,
                 n.sysfsId, n.gpuId, n.locationId, n.numXcc, n.sdma, n.sdmaXgmi,
                 n.renderMinor, (unsigned long long)n.hiveId);
        s << line;
    }
    return s.str();
}

// KFD nodes a compute partition mode gives a device: 1 to 4, 0 for CPX (one per
// XCC), -1 for a mode this test does not know.
int NodesForMode(const std::string &mode) {
    if (mode == "SPX")
        return 1;
    if (mode == "DPX")
        return 2;
    if (mode == "TPX")
        return 3;
    if (mode == "QPX")
        return 4;
    if (mode == "CPX")
        return 0;
    return -1;
}

/*
 * Before the reset: the device's nodes must match its partition mode, and
 * @selfNode (--node) must be its first partition.
 */
AssertionResult CheckLayout(const PartLayout &l, unsigned int selfNode) {
    const unsigned int n = l.device.size();
    const PartNode &first = l.device[0];
    std::ostringstream nodes;

    for (const PartNode &p : l.device)
        nodes << (p.sysfsId == first.sysfsId ? "" : " ") << p.node;

    // The fixture's CheckLane() normally rejects a non-first partition node first
    // (its BDF comes from the node's LocationId, partition bits included).
    if (first.node != (int)selfNode)
        return AssertionFailure() << "reset lane misconfigured: --node=" << selfNode
                                  << " is not the first partition of PCI device " << l.bdf
                                  << " (its nodes, first first: " << nodes.str()
                                  << "); run with --node=" << first.node;
    for (const PartNode &p : l.device)
        if (p.node < 0)
            return AssertionFailure() << "sysfs node " << p.sysfsId << " (gpu_id 0x" << std::hex
                                      << p.gpuId << std::dec << ") has no libhsakmt node";

    const int want = NodesForMode(l.computeMode);
    if (l.computeMode.empty()) {
        if (n != 1)
            return AssertionFailure() << "PCI device " << l.bdf << " has no compute partition "
                                      << "mode but " << n << " KFD nodes";
    } else if (want < 0) {
        return AssertionFailure() << "reset lane misconfigured: unknown compute partition mode \""
                                  << l.computeMode << "\" on " << l.bdf;
    } else if (want > 0 && n != (unsigned int)want) {
        return AssertionFailure() << l.computeMode << " on " << l.bdf << " has " << n
                                  << " KFD node(s), expected " << want;
    } else if (want == 0) {
        for (const PartNode &p : l.device)
            if (p.numXcc != 1)
                return AssertionFailure() << "CPX on " << l.bdf << ": node " << p.node << " has "
                                          << p.numXcc << " XCCs, expected 1";
    }

    if (n > kMaxPartitions)
        return AssertionFailure() << l.bdf << " has " << n << " KFD nodes, more than the "
                                  << kMaxPartitions << " location_id can number";
    for (const PartNode &p : l.device) {
        if (!p.numXcc || p.numXcc != first.numXcc)
            return AssertionFailure() << "node " << p.node << " has " << p.numXcc << " XCCs, node "
                                      << first.node << " has " << first.numXcc
                                      << "; partitions must be equal and non-empty";
        if (!p.sdma && !p.sdmaXgmi)
            return AssertionFailure() << "node " << p.node << " has no SDMA engine";
    }
    if (n > 1) {
        for (unsigned int i = 0; i < n; i++)
            if ((l.device[i].locationId & 7) != i)
                return AssertionFailure() << "partition location_ids of " << l.bdf
                                          << " are not numbered 0.." << n - 1 << " (node "
                                          << l.device[i].node << " has location_id 0x" << std::hex
                                          << l.device[i].locationId << std::dec << ")";
        for (const PartNode &p : l.device)
            if (!p.hiveId || p.hiveId != first.hiveId)
                return AssertionFailure() << "partitions of " << l.bdf << " must share a non-zero "
                                          << "hive_id (node " << p.node << " has 0x" << std::hex
                                          << p.hiveId << ", node " << first.node << " 0x"
                                          << first.hiveId << std::dec << ")";
    }
    return AssertionSuccess();
}

// After the reset: the partition mode and every GPU node must be as before.
AssertionResult SameLayout(const PartLayout &a, const PartLayout &b) {
    std::vector<std::string> diffs;

    if (a.computeMode != b.computeMode)
        diffs.push_back("compute partition " + ModeName(b.computeMode) + ", was " +
                        ModeName(a.computeMode));
    if (a.memoryMode != b.memoryMode)
        diffs.push_back("memory partition " + ModeName(b.memoryMode) + ", was " +
                        ModeName(a.memoryMode));
    if (a.generation != b.generation)
        diffs.push_back("topology generation_id " + std::to_string(b.generation) + ", was " +
                        std::to_string(a.generation));
    if (a.gpus.size() != b.gpus.size()) {
        diffs.push_back(std::to_string(b.gpus.size()) + " GPU nodes, was " +
                        std::to_string(a.gpus.size()));
    } else {
        for (size_t i = 0; i < a.gpus.size(); i++) {
            const PartNode &x = a.gpus[i], &y = b.gpus[i];
            if (x.sysfsId != y.sysfsId || x.gpuId != y.gpuId || x.locationId != y.locationId ||
                x.numXcc != y.numXcc || x.renderMinor != y.renderMinor) {
                char line[200];
                snprintf(line, sizeof(line), "GPU node %u gpu_id %x location_id %x num_xcc %u "
                         "render %u, was node %u gpu_id %x location_id %x num_xcc %u render %u",
                         y.sysfsId, y.gpuId, y.locationId, y.numXcc, y.renderMinor, x.sysfsId,
                         x.gpuId, x.locationId, x.numXcc, x.renderMinor);
                diffs.push_back(line);
            }
        }
    }
    if (diffs.empty())
        return AssertionSuccess();

    AssertionResult res = AssertionFailure();
    res << "partition layout changed across the reset:";
    for (const std::string &d : diffs)
        res << "\n  " << d;
    return res;
}

/* ---- reset method --------------------------------------------------------- */

/*
 * The reset method the test expects: KFDTEST_RESET_METHOD=mode1|mode2, or else
 * amdgpu.reset_method when it names one (2 = MODE1, 3 = MODE2). With neither
 * there is nothing to check against, which fails as a misconfigured lane:
 * run_reset_partitions.sh always supplies the expectation.
 */
AssertionResult ExpectedResetMethod(ResetKind *kind, std::string *source) {
    long long param = -99;
    const bool haveParam = ReadAmdgpuParam("reset_method", &param);
    const char *env = getenv("KFDTEST_RESET_METHOD");

    if (env) {
        const std::string v(env);
        if (v == "mode1")
            *kind = ResetKind::Mode1;
        else if (v == "mode2")
            *kind = ResetKind::Mode2;
        else
            return AssertionFailure() << "reset lane misconfigured: KFDTEST_RESET_METHOD=\"" << v
                                      << "\" is neither mode1 nor mode2";
        if (haveParam && ((param == RESET_METHOD_MODE1 && *kind != ResetKind::Mode1) ||
                          (param == RESET_METHOD_MODE2 && *kind != ResetKind::Mode2)))
            return AssertionFailure() << "reset lane misconfigured: KFDTEST_RESET_METHOD=" << v
                                      << " contradicts amdgpu.reset_method=" << param;
        *source = "KFDTEST_RESET_METHOD=" + v;
        return AssertionSuccess();
    }

    if (haveParam && param == RESET_METHOD_MODE1) {
        *kind = ResetKind::Mode1;
    } else if (haveParam && param == RESET_METHOD_MODE2) {
        *kind = ResetKind::Mode2;
    } else {
        return AssertionFailure() << "reset lane misconfigured: cannot tell which reset method to "
                                  << "expect: KFDTEST_RESET_METHOD is not set and "
                                  << "amdgpu.reset_method is "
                                  << (haveParam ? std::to_string(param) : "unreadable")
                                  << " (only 2 = MODE1 and 3 = MODE2 name one); set "
                                  << "KFDTEST_RESET_METHOD=mode1|mode2 or run "
                                  << "run_reset_partitions.sh";
    }
    *source = "amdgpu.reset_method=" + std::to_string(param);
    return AssertionSuccess();
}

/* ---- events (local copy: the KFDResetTest.cpp helpers are file-local and not exported) -------------------------------------- */

// Payload of every event of a full reset: a whole-GPU reset (ResetType
// KFD_HW_EXCEPTION_WHOLE_GPU_RESET) caused by a hang, with memory lost. @n numbers
// the event in the message.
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

/*
 * A full reset signals each process once per KFD node it resets (every partition
 * of the device, and every node of its XGMI hive), and HW exception events
 * auto-reset, so signals that arrive before a Wait() coalesce. Wait up to
 * @timeoutMs for the first event, then count further events until kQuietMs pass
 * without one: exactly one is required when @maxEvents is 1, else 1..@maxEvents.
 * Every event received must carry the full-reset payload and, if @nodes is given,
 * name one of those nodes.
 */
AssertionResult ExpectFullResetEvents(HwExceptionWatcher &watch, unsigned int timeoutMs,
                                      unsigned int maxEvents, const std::set<HSAuint32> *nodes) {
    HwExceptionInfo info = {};
    AssertionResult got = watch.Wait(timeoutMs, &info);

    if (!got)
        return got;

    std::string bad;
    unsigned int events = 1;
    for (;;) {
        if (bad.empty()) {
            AssertionResult p = CheckFullResetPayload(info, events);
            if (!p)
                bad = p.message();
            else if (nodes && !nodes->count(info.nodeId))
                bad = "event " + std::to_string(events) + ": NodeId " +
                      std::to_string(info.nodeId) + " is not a node of the reset device";
        }
        // The bound only stops a runaway storm; anything over @maxEvents fails below.
        if (events > maxEvents)
            break;
        info = HwExceptionInfo();
        if (!watch.Wait(kQuietMs, &info))
            break;  // kQuietMs without an event (a failed wait is caught below)
        events++;
    }
    LOG() << "Full reset: " << events << " event(s), at most " << maxEvents << " expected"
          << std::endl;
    if (events > maxEvents)
        return AssertionFailure() << events << " reset events, more than the " << maxEvents
                                  << " KFD node(s) the reset covers";
    if (!bad.empty())
        return AssertionFailure() << "full reset event: " << bad;
    // Wait() fails alike on a timeout and on a failed wait; ExpectNone() tells them apart.
    AssertionResult ended = watch.ExpectNone(0);
    if (!ended)
        return AssertionFailure() << "after " << events << " reset event(s): " << ended.message();
    return AssertionSuccess();
}

/* ---- control channel (local copy: the KFDResetTest.cpp helpers are file-local and not exported) ----------------------------- */

// Parent: wait for @who's ready byte.
AssertionResult AwaitReady(ResetPeer &peer, const std::string &who, unsigned int timeoutMs) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << " was not ready within " << timeoutMs
                                  << " ms (timeout or the child died)";
    if (c != MSG_READY)
        return AssertionFailure() << who << " sent '" << c << "' instead of ready";
    return AssertionSuccess();
}

// Parent: wait for @who's reply to @cmd. 'f' fails only if @strict; otherwise it is
// logged and the child's exit status carries the failure.
AssertionResult AwaitReply(ResetPeer &peer, const std::string &who, char cmd,
                           unsigned int timeoutMs, bool strict) {
    char c = 0;

    if (!peer.Recv(&c, timeoutMs))
        return AssertionFailure() << who << " did not answer command '" << cmd << "' within "
                                  << timeoutMs << " ms (timeout or the child died)";
    if (c == MSG_FAILED) {
        if (strict)
            return AssertionFailure() << who << " reported a failed check for '" << cmd
                                      << "' (see its log)";
        LOG() << who << " reported a failed check for '" << cmd << "' (see its log)" << std::endl;
        return AssertionSuccess();
    }
    if (c != MSG_OK)
        return AssertionFailure() << who << " answered command '" << cmd << "' with '" << c << "'";
    return AssertionSuccess();
}

// Child: receive the next command; fails on timeout, EOF or a byte other than @want.
AssertionResult ExpectCommand(ResetPeer &peer, const std::string &who, char want,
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

// True once child @pid has exited; does not reap it.
bool ChildExited(pid_t pid) {
    siginfo_t info;

    info.si_pid = 0;
    int ret = waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT);
    return (ret == 0 && info.si_pid != 0) || (ret < 0 && errno != EINTR);
}

/* ---- doorbell fault guard ------------------------------------------------- */

/*
 * The recover path unmaps every KFD doorbell mapping before it resets the GPU,
 * and the doorbell mapping has no fault handler, so the next doorbell store of a
 * process that mapped its doorbells before raises SIGBUS. SubmitGuarded() turns
 * that into a return value for the calling thread. Any other SIGBUS (another
 * thread, or an address outside the guarded doorbell page) is reported on stderr
 * with its address and re-raised with the previous action, which normally kills
 * the process. Install one DoorbellFaultGuard per child, on its main thread,
 * before any thread submits and for as long as they do.
 */
thread_local sigjmp_buf t_DoorbellEnv;
thread_local volatile sig_atomic_t t_DoorbellArmed;
thread_local uintptr_t t_DoorbellStart;
thread_local uintptr_t t_DoorbellEnd;
struct sigaction g_OldSigbus;

// Append @s to @buf at *@len (async-signal-safe).
void AppendStr(char *buf, size_t size, size_t *len, const char *s) {
    while (*s && *len + 1 < size)
        buf[(*len)++] = *s++;
}

// Append @v in hex to @buf at *@len (async-signal-safe).
void AppendHex(char *buf, size_t size, size_t *len, uintptr_t v) {
    char digits[2 * sizeof(v) + 1];
    int i = sizeof(digits) - 1;

    digits[i] = '\0';
    do {
        digits[--i] = "0123456789abcdef"[v & 0xf];
        v >>= 4;
    } while (v && i > 0);
    AppendStr(buf, size, len, "0x");
    AppendStr(buf, size, len, &digits[i]);
}

void DoorbellSigbus(int sig, siginfo_t *info, void *) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(info->si_addr);

    // SA_NODEFER keeps SIGBUS unblocked after the siglongjmp out of this handler; for
    // an unrelated SIGBUS the old action is restored first, then the signal re-raised.
    if (t_DoorbellArmed && addr >= t_DoorbellStart && addr < t_DoorbellEnd)
        siglongjmp(t_DoorbellEnv, 1);

    char msg[200];
    size_t len = 0;
    AppendStr(msg, sizeof(msg), &len, "kfdtest: SIGBUS at ");
    AppendHex(msg, sizeof(msg), &len, addr);
    AppendStr(msg, sizeof(msg), &len, " (si_code ");
    AppendHex(msg, sizeof(msg), &len, (uintptr_t)(unsigned int)info->si_code);
    AppendStr(msg, sizeof(msg), &len, ") outside a guarded doorbell store; re-raising\n");
    ssize_t ignored = write(STDERR_FILENO, msg, len);
    (void)ignored;

    sigaction(SIGBUS, &g_OldSigbus, nullptr);
    raise(sig);
}

class DoorbellFaultGuard {
 public:
    DoorbellFaultGuard() : m_Installed(false) {
        struct sigaction sa;

        memset(&sa, 0, sizeof(sa));
        sa.sa_sigaction = DoorbellSigbus;
        sa.sa_flags = SA_SIGINFO | SA_NODEFER;
        sigemptyset(&sa.sa_mask);
        m_Installed = sigaction(SIGBUS, &sa, &g_OldSigbus) == 0;
    }
    ~DoorbellFaultGuard() {
        if (m_Installed)
            sigaction(SIGBUS, &g_OldSigbus, nullptr);
    }
    bool Installed() const { return m_Installed; }

    DoorbellFaultGuard(const DoorbellFaultGuard&) = delete;
    DoorbellFaultGuard& operator=(const DoorbellFaultGuard&) = delete;

 private:
    bool m_Installed;
};

/*
 * Ring @queue's doorbell (SubmitPacket(): wptr store, then doorbell store) under
 * the guard; false if the doorbell store faulted. SubmitPacket() has no locals
 * with destructors, so jumping out of it is safe. Queue_DoorBell_aql is the
 * address SubmitPacket() stores to (Queue_DoorBell is the same union member for
 * pre-Vega10 families).
 */
bool SubmitGuarded(BaseQueue &queue) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t db = reinterpret_cast<uintptr_t>(queue.GetResource()->Queue_DoorBell_aql);

    t_DoorbellStart = db & ~(page - 1);
    t_DoorbellEnd = t_DoorbellStart + page;
    if (sigsetjmp(t_DoorbellEnv, 1)) {
        t_DoorbellArmed = 0;
        return false;
    }
    t_DoorbellArmed = 1;
    queue.SubmitPacket();
    t_DoorbellArmed = 0;
    return true;
}

/* ---- work loops ----------------------------------------------------------- */

// Place @p on @q without submitting; *ok is false if this placement hit a fatal
// assertion. ASSERT_NO_FATAL_FAILURE watches the calling thread only (same
// logic as other reset tests' event checks; candidate for a shared helper).
void PlaceOn(BaseQueue &q, const BasePacket &p, bool *ok) {
    *ok = false;
    ASSERT_NO_FATAL_FAILURE(q.PlacePacket(p));
    *ok = true;
}

/*
 * Keeps one queue of the calling process busy. Each operation carries a new
 * sequence number, and the CPU waits (at most kWorkMs) for a fence written by the
 * operation's own end-of-work packet, then checks the data:
 *   DISPATCH: PM4 queue; replay an IB that runs the copy-dword shader (src -> dst),
 *             prepared once, then RELEASE_MEM of the number to the fence.
 *   COPY:     SDMA queue (the XGMI-optimized kind if the node has only those);
 *             COPY of a buffer filled with the number, then FENCE with the number.
 * Start() runs the operations on a thread that rings doorbells through
 * SubmitGuarded() and makes no KFD ioctls; RunOnce() runs a single operation on
 * the calling thread. Create in a child only.
 */
class WorkLoop {
 public:
    enum Kind { DISPATCH, COPY };

    WorkLoop(unsigned int node, Kind kind, bool xgmiSdma)
        : m_Node(node), m_Kind(kind), m_XgmiSdma(xgmiSdma), m_Ib(nullptr), m_Stop(false),
          m_Watching(false), m_Completions(0), m_CompletionsAfterWatch(0), m_LastUs(0),
          m_FaultsBefore(0), m_FaultsAfter(0), m_Failed(false) {}
    // Stop(); the queue is destroyed before the IB and buffers (member order).
    ~WorkLoop() { Stop(); }

    // Create the queue, buffers and IB, run the thread, and wait up to kWorkMs for
    // a first completion.
    AssertionResult Start();
    // Create everything and complete one operation on the calling thread.
    AssertionResult RunOnce();
    // Succeed once an operation completes within @limitMs from now; fail if the
    // loop failed or a doorbell faulted before MarkWatch().
    AssertionResult ExpectProgress(unsigned int limitMs);
    // From now on, doorbell faults and completions count as "after the warning".
    void MarkWatch() { m_Watching = true; }
    // Stop and join the thread; idempotent, bounded by one 100 ms wait slice.
    void Stop() {
        m_Stop = true;
        if (m_Thread.joinable())
            m_Thread.join();
    }
    // Log what the loop did after MarkWatch(); call after Stop().
    void LogAfterWatch(const std::string &who);
    // Destroy the queue; call after Stop().
    HSAKMT_STATUS DestroyQueue() { return m_Queue ? m_Queue->Destroy() : HSAKMT_STATUS_SUCCESS; }
    const char *Name() const { return m_Kind == DISPATCH ? "dispatch" : "copy"; }

    WorkLoop(const WorkLoop&) = delete;
    WorkLoop& operator=(const WorkLoop&) = delete;

 private:
    AssertionResult Setup();
    void Run();
    bool DoOp(unsigned int seq, bool guarded, std::string *why);
    bool WaitValue(const volatile unsigned int *p, unsigned int v);

    const unsigned int m_Node;
    const Kind m_Kind;
    const bool m_XgmiSdma;
    unsigned int m_FamilyId;
    // Members are destroyed in reverse order: the queue first, then the IB (in
    // m_Dispatch), then the shader and buffers it reads and writes.
    std::unique_ptr<HsaMemoryBuffer> m_Isa;    // copy-dword shader (DISPATCH)
    std::unique_ptr<HsaMemoryBuffer> m_Src;
    std::unique_ptr<HsaMemoryBuffer> m_Dst;
    std::unique_ptr<HsaMemoryBuffer> m_Fence;
    std::unique_ptr<Dispatch> m_Dispatch;      // owns the IB (DISPATCH)
    IndirectBuffer *m_Ib;
    std::unique_ptr<BaseQueue> m_Queue;
    std::atomic<bool> m_Stop;
    std::atomic<bool> m_Watching;
    std::thread m_Thread;
    std::mutex m_Lock;  // guards the fields below
    HSAuint64 m_Completions, m_CompletionsAfterWatch, m_LastUs;
    unsigned int m_FaultsBefore, m_FaultsAfter;
    bool m_Failed;
    std::string m_Why;
};

AssertionResult WorkLoop::Setup() {
    if (m_Kind == DISPATCH)
        m_Queue.reset(new PM4Queue());
    else if (m_XgmiSdma)
        m_Queue.reset(new XgmiOptimizedSDMAQueue());
    else
        m_Queue.reset(new SDMAQueue());

    HSAKMT_STATUS st = m_Queue->Create(m_Node);
    if (st != HSAKMT_STATUS_SUCCESS) {
        m_Queue.reset();
        return AssertionFailure() << "creating the " << Name() << " queue on node " << m_Node
                                  << " failed (status " << st << ")";
    }
    m_FamilyId = m_Queue->GetFamilyId();

    m_Src.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true));
    m_Dst.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true));
    // The fence must be uncached: for the dispatch loop it is written by a RELEASE_MEM
    // data write with no writeback after it, so the value can stay in the GPU L2 and
    // the CPU would never see it. (Other kfdtest dispatches get a writeback from a
    // trailing interrupt RELEASE_MEM.)
    m_Fence.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true, false, false, false, false,
                                      true /* uncached */));

    if (m_Kind == DISPATCH) {
        Assembler *asmblr = g_baseTest->GetAssemblerFromNodeId(m_Node);
        if (!asmblr)
            return AssertionFailure() << "no assembler for node " << m_Node;
        m_Isa.reset(new HsaMemoryBuffer(PAGE_SIZE, m_Node, true/*zero*/, false/*local*/,
                                        true/*exec*/));
        if (asmblr->RunAssembleBuf(CopyDwordIsa, m_Isa->As<char*>()) != HSAKMT_STATUS_SUCCESS)
            return AssertionFailure() << "cannot assemble the copy-dword shader for node "
                                      << m_Node << " (kfdtest's LLVM may not support this GPU)";
        m_Dispatch.reset(new Dispatch(*m_Isa));
        m_Dispatch->SetArgs(m_Src->As<void*>(), m_Dst->As<void*>());
        m_Dispatch->SetDim(1, 1, 1);
        // Built once and replayed: the IB ends with its own RELEASE_MEM/WAIT_REG_MEM
        // pair on a constant, which only orders it; DoOp() adds the completion fence.
        m_Ib = m_Dispatch->PrepareIb();
    }
    return AssertionSuccess();
}

AssertionResult WorkLoop::Start() {
    AssertionResult setup = Setup();

    if (!setup)
        return setup;
    m_LastUs = MonoUs();
    try {
        m_Thread = std::thread(&WorkLoop::Run, this);
    } catch (const std::exception &e) {
        return AssertionFailure() << "cannot start the " << Name() << " thread: " << e.what();
    }

    const HSAuint64 deadline = MonoUs() + (HSAuint64)kWorkMs * 1000;
    for (;;) {
        {
            std::lock_guard<std::mutex> g(m_Lock);
            if (m_Failed)
                return AssertionFailure() << Name() << " loop on node " << m_Node
                                          << " failed: " << m_Why;
            if (m_Completions > 0)
                return AssertionSuccess();
        }
        if (MonoUs() >= deadline)
            return AssertionFailure() << Name() << " queue on node " << m_Node
                                      << " completed no work within " << kWorkMs << " ms";
        Delay(10);
    }
}

AssertionResult WorkLoop::RunOnce() {
    AssertionResult setup = Setup();

    if (!setup)
        return setup;
    std::string why;
    if (!DoOp(1, false, &why))
        return AssertionFailure() << Name() << " on node " << m_Node << ": " << why;
    return AssertionSuccess();
}

AssertionResult WorkLoop::ExpectProgress(unsigned int limitMs) {
    const HSAuint64 since = MonoUs();
    const HSAuint64 deadline = since + (HSAuint64)limitMs * 1000;

    for (;;) {
        {
            std::lock_guard<std::mutex> g(m_Lock);
            if (m_FaultsBefore)
                return AssertionFailure() << Name() << " loop on node " << m_Node << ": "
                                          << m_FaultsBefore << " doorbell fault(s) before any "
                                          << "reset";
            if (m_Failed)
                return AssertionFailure() << Name() << " loop on node " << m_Node
                                          << " failed: " << m_Why;
            if (m_LastUs >= since)
                return AssertionSuccess();
        }
        if (MonoUs() >= deadline)
            return AssertionFailure() << Name() << " queue on node " << m_Node
                                      << " completed no work for " << limitMs << " ms";
        Delay(10);
    }
}

void WorkLoop::LogAfterWatch(const std::string &who) {
    std::lock_guard<std::mutex> g(m_Lock);

    LOG() << who << " " << Name() << " loop: " << m_Completions << " operation(s), "
          << m_CompletionsAfterWatch << " after the reset warning, " << m_FaultsAfter
          << " doorbell fault(s) after it"
          << (m_Failed ? ", stopped: " + m_Why : std::string(", stopped by the test"))
          << " (logged only, the reset kills the queue)" << std::endl;
}

bool WorkLoop::WaitValue(const volatile unsigned int *p, unsigned int v) {
    const HSAuint64 deadline = MonoUs() + (HSAuint64)kWorkMs * 1000;

    while (!WaitOnValue(p, v, 100))
        if (m_Stop || MonoUs() >= deadline)
            return false;
    return true;
}

bool WorkLoop::DoOp(unsigned int seq, bool guarded, std::string *why) {
    volatile unsigned int *src = m_Src->As<volatile unsigned int*>();
    volatile unsigned int *dst = m_Dst->As<volatile unsigned int*>();
    volatile unsigned int *fence = m_Fence->As<volatile unsigned int*>();
    const unsigned int words = m_Kind == DISPATCH ? 1 : kSdmaWords;
    bool ok;

    for (unsigned int i = 0; i < words; i++)
        src[i] = seq;

    if (m_Kind == DISPATCH) {
        PlaceOn(*m_Queue, PM4IndirectBufPacket(m_Ib), &ok);
        if (ok)
            PlaceOn(*m_Queue, PM4ReleaseMemoryPacket(m_FamilyId, true, (HSAuint64)fence, seq),
                    &ok);
    } else {
        PlaceOn(*m_Queue, SDMACopyDataPacket(m_FamilyId, (void*)dst, (void*)src, words * 4), &ok);
        if (ok)
            PlaceOn(*m_Queue, SDMAFencePacket(m_FamilyId, (void*)fence, seq), &ok);
    }
    if (!ok) {
        *why = "placing the packets failed";
        return false;
    }

    bool faulted = false;
    if (!guarded) {
        m_Queue->SubmitPacket();
    } else if (!SubmitGuarded(*m_Queue)) {
        faulted = true;
        std::lock_guard<std::mutex> g(m_Lock);
        if (m_Watching)
            m_FaultsAfter++;
        else
            m_FaultsBefore++;
    }

    // The wptr is written even if the doorbell store faulted, so wait either way.
    if (!WaitValue(fence, seq)) {
        *why = std::string("no completion within ") + std::to_string(kWorkMs) + " ms" +
               (faulted ? " (its doorbell store faulted)" : "");
        return false;
    }
    for (unsigned int i = 0; i < words; i++) {
        if (dst[i] != seq) {
            *why = "word " + std::to_string(i) + " is " + std::to_string(dst[i]) +
                   ", expected " + std::to_string(seq);
            return false;
        }
    }
    return true;
}

void WorkLoop::Run() {
    for (unsigned int seq = 1; !m_Stop; seq++) {
        std::string why;

        if (!DoOp(seq, true, &why)) {
            if (m_Stop)  // interrupted by Stop()
                break;
            std::lock_guard<std::mutex> g(m_Lock);
            m_Failed = true;
            m_Why = why;
            break;
        }

        std::lock_guard<std::mutex> g(m_Lock);
        m_LastUs = MonoUs();
        m_Completions++;
        if (m_Watching)
            m_CompletionsAfterWatch++;
    }
}

/* ---- timeouts -------------------------------------------------------------- */

// A victim's wait for its first reset event, from the parent's 'w': the parent
// starts the reset right after the last victim's reply, ForceFullReset() bounds it
// by @resetMs, and KFD signals the events before the reset starts.
unsigned int EventTimeoutMs(unsigned int resetMs) {
    return resetMs + 5000;
}

// A victim's report after 'w': the event wait, draining up to @maxEvents events,
// and stopping both loops.
unsigned int VictimReportMs(unsigned int resetMs, unsigned int maxEvents) {
    return EventTimeoutMs(resetMs) + (maxEvents + 1) * kQuietMs + 2 * kWorkMs;
}

}  // namespace

/* ---------------------------------------------------------------------------- */

void KFDResetPartitionTest::RunPartitionFullReset(FullResetMethod method) {
    // 1. Preconditions. A failure here, before any child is forked, is fatal.
    ASSERT_TRUE(Require(method == FullResetMethod::HangHws ? NEED_HWS | NEED_GPU_RECOVERY
                                                           : NEED_GPU_RECOVERY));

    ResetKind expected = ResetKind::Mode1;
    std::string methodSource;
    ASSERT_TRUE(ExpectedResetMethod(&expected, &methodSource));

    const HsaNodeProperties *selfProps = m_NodeInfo.GetNodeProperties(m_Node);
    ASSERT_NOTNULL(selfProps);
    const HSAuint32 selfGpuId = selfProps->KFDGpuID;
    ASSERT_NE(0u, selfGpuId) << "no gpu_id for node " << m_Node;

    std::map<HSAuint32, int> gpuToNode;
    for (int n : m_NodeInfo.GetNodesWithGPU()) {
        const HsaNodeProperties *p = m_NodeInfo.GetNodeProperties(n);
        if (p && p->KFDGpuID)
            gpuToNode[p->KFDGpuID] = n;
    }

    PartLayout before;
    int readErr = 0;
    ASSERT_TRUE(ReadLayout(selfGpuId, gpuToNode, &before, &readErr));
    LOG() << "Before the reset: " << Describe(before);
    ASSERT_TRUE(CheckLayout(before, m_Node));

    const unsigned int parts = before.device.size();
    const unsigned int maxEvents = parts + before.hivePeers;
    // On an XGMI hive an event can name another GPU's node, so NodeId is only
    // checked when the reset covers this device alone.
    std::set<HSAuint32> deviceNodes;
    for (const PartNode &p : before.device)
        deviceNodes.insert((HSAuint32)p.node);
    const bool checkNodeIds = before.hivePeers == 0;

    const unsigned int resetMs = ResetTimeoutMs();
    const unsigned int eventMs = EventTimeoutMs(resetMs);
    const unsigned int reportMs = VictimReportMs(resetMs, maxEvents);
    // A victim's wait for 'w': the parent first waits for every victim to be ready.
    const unsigned int watchCmdMs = (parts + 1) * ChildWaitTimeoutMs() + kWorkMs;
    // A fresh child's wait for 'd': the parent first waits for every fresh child's reply.
    const unsigned int doneCmdMs = 2 * ChildWaitTimeoutMs();

    LOG() << "Expecting a " << ResetKindName(expected) << " reset (" << methodSource << "), "
          << parts << " partition(s), 1.." << maxEvents << " reset event(s) per process"
          << (checkNodeIds ? "" : " (XGMI hive: event NodeIds not checked)") << std::endl;

    // 2. Kernel-log expectations; the parent's watcher exists before the reset.
    // The kernel-log scope stays None (no reset lines allowed) until just before the
    // reset, so a failure before it is not also reported as a missing reset message.
    HwExceptionWatcher parentWatch(m_Node);
    ASSERT_SUCCESS(parentWatch.Status());

    // 3. One victim per partition, each with a dispatch and a copy loop.
    struct Peer {
        Child *child;
        std::string who;
    };
    std::vector<Peer> victims;
    for (const PartNode &p : before.device) {
        const unsigned int node = p.node;
        const bool xgmi = p.sdma == 0;
        const std::string who = "victim on node " + std::to_string(node);

        Child *c = SpawnChild([node, xgmi, who, watchCmdMs, eventMs, maxEvents, deviceNodes,
                               checkNodeIds](ResetPeer &peer) {
            HwExceptionWatcher watch(node);
            ASSERT_SUCCESS(watch.Status()) << who;
            // Before the loops, so it outlives their threads.
            DoorbellFaultGuard guard;
            ASSERT_TRUE(guard.Installed()) << who << ": cannot install the SIGBUS handler";
            WorkLoop dispatch(node, WorkLoop::DISPATCH, false);
            WorkLoop copy(node, WorkLoop::COPY, xgmi);
            ASSERT_TRUE(dispatch.Start()) << who;
            ASSERT_TRUE(copy.Start()) << who;
            ASSERT_TRUE(peer.Send(MSG_READY)) << "parent gone";

            ASSERT_TRUE(ExpectCommand(peer, who, CMD_WATCH, watchCmdMs));
            AssertionResult dp = dispatch.ExpectProgress(kWorkMs);
            EXPECT_TRUE(dp) << who;
            AssertionResult cp = copy.ExpectProgress(kWorkMs);
            EXPECT_TRUE(cp) << who;
            dispatch.MarkWatch();
            copy.MarkWatch();
            ASSERT_TRUE(peer.Send(dp && cp ? MSG_OK : MSG_FAILED)) << "parent gone";
            if (!dp || !cp)
                return;  // the parent stops here too

            // The loops keep running into the reset.
            AssertionResult events = ExpectFullResetEvents(watch, eventMs, maxEvents,
                                                           checkNodeIds ? &deviceNodes : nullptr);
            EXPECT_TRUE(events) << who << ": full reset events";
            dispatch.Stop();
            copy.Stop();
            dispatch.LogAfterWatch(who);
            copy.LogAfterWatch(who);
            ASSERT_TRUE(peer.Send(events ? MSG_OK : MSG_FAILED)) << "parent gone";

            // The queues went through the reset; destroy results are not judged.
            const HSAKMT_STATUS s1 = dispatch.DestroyQueue();
            const HSAKMT_STATUS s2 = copy.DestroyQueue();
            LOG() << who << ": destroying the queues returned " << s1 << " and " << s2
                  << std::endl;
        });
        ASSERT_NOTNULL(c);
        victims.push_back(Peer{c, who});
    }
    for (Peer &v : victims)
        ASSERT_TRUE(AwaitReady(v.child->peer, v.who, ChildWaitTimeoutMs()));

    // Warn every victim, then wait for each to confirm its loops still progress.
    for (Peer &v : victims)
        ASSERT_TRUE(v.child->peer.Send(CMD_WATCH)) << v.who << " gone";
    for (Peer &v : victims)
        ASSERT_TRUE(AwaitReply(v.child->peer, v.who, CMD_WATCH, 2 * kWorkMs + 5000, true));

    // 4. The reset: the only one this process may do.
    ExpectReset(ResetScope::Full);
    HSAuint64 elapsedMs = 0;
    ASSERT_TRUE(ForceFullReset(method, &elapsedMs));
    LOG() << "Full reset took " << elapsedMs << " ms" << std::endl;

    // 5. After the reset. Failures are collected and reported after the last fork,
    // so the fresh children below do not inherit them (see the file comment).
    std::vector<std::string> failures;
    auto defer = [&failures](const std::string &what, const AssertionResult &r) {
        if (!r)
            failures.push_back(what + ": " + r.message());
    };

    // Waiting on an event created before the reset is not GPU work.
    defer("parent", ExpectFullResetEvents(parentWatch, eventMs, maxEvents,
                                          checkNodeIds ? &deviceNodes : nullptr));

    for (Peer &v : victims)
        defer(v.who, AwaitReply(v.child->peer, v.who, CMD_WATCH, reportMs, false));
    for (Peer &v : victims) {
        AssertionResult reaped = ReapChild(v.child);
        if (!reaped)
            failures.push_back(v.who + ": " + reaped.message() + " (see the child's log)");
    }

    // The reset method, from the kernel log.
    {
        const std::string want = expected == ResetKind::Mode1 ? kMode1Re : kMode2Re;
        const std::string other = expected == ResetKind::Mode1 ? kMode2Re : kMode1Re;
        std::string line;

        if (WaitForDmesg(want, 2000, &line)) {
            LOG() << "Reset method " << ResetKindName(expected) << " confirmed by: " << line
                  << std::endl;
        } else if (expected == ResetKind::Mode2) {
            failures.push_back("reset method: no kernel message shows a MODE2 reset (/" + want +
                               "/). GPUs that reset through a per-IP reset handler name MODE2 "
                               "only in the dynamic-debug message \"Getting reset handler for "
                               "method 3\"; run_reset_partitions.sh enables it (echo 'format "
                               "\"Getting reset handler\" +p' > "
                               "/sys/kernel/debug/dynamic_debug/control)");
        } else {
            failures.push_back("reset method: no kernel message shows a MODE1 reset (/" + want +
                               "/)");
        }
        if (WaitForDmesg(other, 0, &line))
            failures.push_back(std::string("reset method: expected ") + ResetKindName(expected) +
                               ", but the kernel log shows: " + line);
        if (WaitForDmesg(kOtherRe, 0, &line))
            failures.push_back(std::string("reset method: expected ") + ResetKindName(expected) +
                               ", but the kernel log shows: " + line);
    }

    // Partition mode and topology, read fresh from sysfs.
    PartLayout after;
    bool sameLayout = false;
    AssertionResult readAfter = ReadLayoutSettled(selfGpuId, gpuToNode, &after);
    if (!readAfter) {
        failures.push_back("after the reset: " + std::string(readAfter.message()));
    } else {
        LOG() << "After the reset: " << Describe(after);
        AssertionResult same = SameLayout(before, after);
        defer("after the reset", same);
        sameLayout = same;
    }

    /*
     * New work on every partition from fresh processes, all at once. Each must
     * create a PM4 and an SDMA queue and complete a dispatch and a copy within
     * kFreshBudgetMs of being forked (measured here, from fork to its reply),
     * see no reset event, and destroy its queues cleanly.
     */
    if (!sameLayout) {
        failures.push_back("fresh processes not started: the partition layout is not the one "
                           "they would be checked against");
    } else {
        struct Fresh {
            Child *child;
            std::string who;
            HSAuint64 forkUs;
            bool answered;
            char reply;
            HSAuint64 ms;
        };
        std::vector<Fresh> fresh;

        for (const PartNode &p : before.device) {
            const unsigned int node = p.node;
            const bool xgmi = p.sdma == 0;
            const std::string who = "fresh process on node " + std::to_string(node);
            const HSAuint64 forkUs = MonoUs();

            Child *c = SpawnChild([node, xgmi, who, doneCmdMs](ResetPeer &peer) {
                HwExceptionWatcher watch(node);
                EXPECT_SUCCESS(watch.Status()) << who;
                WorkLoop dispatch(node, WorkLoop::DISPATCH, false);
                WorkLoop copy(node, WorkLoop::COPY, xgmi);
                AssertionResult dp = dispatch.RunOnce();
                EXPECT_TRUE(dp) << who;
                AssertionResult cp = copy.RunOnce();
                EXPECT_TRUE(cp) << who;
                ASSERT_TRUE(peer.Send(dp && cp ? MSG_OK : MSG_FAILED)) << "parent gone";

                ASSERT_TRUE(ExpectCommand(peer, who, CMD_DONE, doneCmdMs));
                if (watch.Status() == HSAKMT_STATUS_SUCCESS) {
                    EXPECT_TRUE(watch.ExpectNone(kCheckQuietMs))
                        << who << ": a process created after the reset got a reset event";
                }
                EXPECT_SUCCESS(dispatch.DestroyQueue()) << who;
                EXPECT_SUCCESS(copy.DestroyQueue()) << who;
            });
            if (!c) {
                failures.push_back(who + ": cannot fork");
                continue;
            }
            fresh.push_back(Fresh{c, who, forkUs, false, 0, 0});
        }

        // Poll every child in turn so each reply is timed when it arrives.
        const HSAuint64 deadline = MonoUs() + (HSAuint64)ChildWaitTimeoutMs() * 1000;
        for (;;) {
            bool pending = false;
            for (Fresh &f : fresh) {
                if (f.answered)
                    continue;
                char c = 0;
                if (f.child->peer.Recv(&c, 10)) {
                    f.answered = true;
                    f.reply = c;
                    f.ms = (MonoUs() - f.forkUs) / 1000;
                } else if (ChildExited(f.child->pid)) {
                    // Gone: take a reply it sent just before, else it died without one
                    // (reaped below).
                    f.answered = true;
                    if (f.child->peer.Recv(&c, 0)) {
                        f.reply = c;
                        f.ms = (MonoUs() - f.forkUs) / 1000;
                    }
                } else {
                    pending = true;
                }
            }
            if (!pending || MonoUs() >= deadline)
                break;
        }
        for (Fresh &f : fresh) {
            if (!f.answered)
                failures.push_back(f.who + ": no reply within " +
                                   std::to_string(ChildWaitTimeoutMs()) + " ms");
            else if (f.reply == 0)
                failures.push_back(f.who + ": exited without replying (see its log)");
            else if (f.reply != MSG_OK)
                failures.push_back(f.who + ": could not complete a dispatch and a copy (see its "
                                   "log)");
            else if (f.ms > kFreshBudgetMs)
                failures.push_back(f.who + ": completed a dispatch and a copy " +
                                   std::to_string(f.ms) + " ms after it was forked, budget " +
                                   std::to_string(kFreshBudgetMs) + " ms");
            else
                LOG() << f.who << ": dispatch and copy done " << f.ms << " ms after fork"
                      << std::endl;
        }
        for (Fresh &f : fresh)
            f.child->peer.Send(CMD_DONE);  // a dead child is caught by the reap
        for (Fresh &f : fresh) {
            AssertionResult reaped = ReapChild(f.child);
            if (!reaped)
                failures.push_back(f.who + ": " + reaped.message() + " (see the child's log)");
        }
    }

    // 6. Every child has been forked: report. TearDown() then checks for leaks and
    // the kernel log.
    for (const std::string &f : failures)
        ADD_FAILURE() << f;
}

/**
 * KFDResetPartitionTest.GpuRecoverFullReset
 *
 * A full GPU reset through debugfs dri/<minor>/amdgpu_gpu_recover must leave the
 * device's compute partitions intact, in whatever compute partition mode the
 * device is in. Run with --node set to the device's first partition node.
 *   Before: the partition nodes match the mode (SPX 1, DPX 2, TPX 3, QPX 4, CPX
 *           one per XCC), with equal XCC counts and SDMA engines on each.
 *   During: one victim process per partition keeps a dispatch and a copy loop
 *           busy into the reset.
 *   After:  every process (each victim and the parent) gets 1 reset event per
 *           partition at most and at least 1 (exactly 1 with one partition),
 *           each with a hang cause, whole-GPU reset type and memory lost; the
 *           kernel log shows the expected reset method (KFDTEST_RESET_METHOD,
 *           or amdgpu.reset_method 2/3) and no other; the partition mode, the
 *           memory partition mode, the topology generation and every GPU node's
 *           ids, XCC count and render minor are unchanged; and a new process on
 *           each partition creates a PM4 and an SDMA queue, completes a
 *           dispatch and a copy within 10 s, sees no reset event and destroys
 *           its queues.
 * Run it in its own kfdtest invocation; run_reset_partitions.sh runs it in each
 * compute partition mode.
 */
TEST_F(KFDResetPartitionTest, GpuRecoverFullReset) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_NO_FATAL_FAILURE(RunPartitionFullReset(FullResetMethod::GpuRecover));

    TEST_END
}

/**
 * KFDResetPartitionTest.HangHwsFullReset_HwsOnly
 *
 * As GpuRecoverFullReset, with the full reset caused by hanging the HW
 * scheduler through debugfs kfd/hang_hws on the first partition. HWS only.
 */
TEST_F(KFDResetPartitionTest, HangHwsFullReset_HwsOnly) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_NO_FATAL_FAILURE(RunPartitionFullReset(FullResetMethod::HangHws));

    TEST_END
}
