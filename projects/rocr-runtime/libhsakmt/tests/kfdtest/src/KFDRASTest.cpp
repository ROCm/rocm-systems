/*
 * Copyright (C) 2019 Advanced Micro Devices, Inc. All Rights Reserved.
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

#include <math.h>
#include <limits.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "kfd_ioctl.h"
#include "KFDRASTest.hpp"
#include "PM4Queue.hpp"

#define AMDGPU_DEBUGFS_NODES "/sys/kernel/debug/dri/"
#define RAS_CONTROL "ras/ras_ctrl"
#define DRM_RENDER_NUMBER 64

// A successful injection resets the GPU, and KFD keeps this process evicted
// afterwards. SetUp therefore fails before touching KFD if an injection already
// ran in this process. The guard covers only KFDRASTest, so always run one test
// per invocation:
//   --gtest_also_run_disabled_tests --gtest_filter=KFDRASTest.<one test>
static bool s_rasResetAttempted = false;

// Uncorrectable UMC error injection through the amdgpu RAS debugfs control file:
//   inject <block> <type> <sub-block> <address> <method> [instance-mask]
// The numeric fields must be either all 0x-hex or all decimal. UMC method 1 is
// SINGLE_SHOT, a non-address method, so the address is U64_MAX (ignored by the
// kernel). The 5th field is the injection method, and U64_MAX is the no-address
// sentinel only on the unified RAS-manager path (MI300-class and newer). On
// legacy RAS parts this command is invalid by construction (the address fails
// the bad-page check). The instance mask is explicit because, unlike
// GFX/SDMA/VCN, the kernel passes the UMC mask to the RAS TA unchanged, so a 0
// mask selects no instance.
// UNCONFIRMED: the method and instance mask still need RAS-team confirmation for
// MI350-class parts (the kernel only defines the method values to match the RAS
// TA). With this command, and also with no mask, the TA currently rejects the
// injection on such a part, so the write fails with EINVAL.
static const char kUmcUeInjectCmd[] = "inject umc ue 0x0 0xffffffffffffffff 0x1 0x1";
// The kernel parses at most this many bytes of a RAS control command.
static const size_t kRasCtrlMaxCmdLen = 64;

void KFDRASTest::SetUp() {
    ROUTINE_START

    // Initialize first so that TearDown is safe however SetUp exits.
    m_pFile = NULL;
    m_pRasEvent = NULL;
    m_pHwExceptionEvent = NULL;
    m_setupStatus = false;
    m_baseSetUpDone = false;

    // Must precede the base SetUp, which reopens KFD and maps MMIO in a process
    // that the GPU reset left evicted.
    if (s_rasResetAttempted)
        FAIL() << "precondition: a RAS injection already ran in this process; KFD keeps processes "
                  "evicted after a GPU reset, so run each KFDRASTest in its own kfdtest invocation";

    KFDBaseComponentTest::SetUp();
    // The base SetUp ran (even if it failed), so the base TearDown must run too.
    m_baseSetUpDone = true;
    if (HasFatalFailure())
        return;

    char path[256], name[128], tmp[128];
    int renderNode, minor, i, ret;
    FILE *pDriMinor, *pDriPrimary;
    uint32_t rasFeatures = 0;
    HsaEventDescriptor eventDesc;
    size_t n;

    m_defaultGPUNode = m_NodeInfo.HsaDefaultGPUNode();
    if (m_defaultGPUNode < 0)
        FAIL() << "precondition: no GPU node found";

    renderNode = KFDBaseComponentTest::FindDRMRenderNode(m_defaultGPUNode);
    if (renderNode < 0)
        FAIL() << "precondition: no DRM render node for GPU node " << m_defaultGPUNode;

    ret = amdgpu_query_info(m_RenderNodes[renderNode].device_handle,
                            AMDGPU_INFO_RAS_ENABLED_FEATURES, sizeof(rasFeatures), &rasFeatures);
    if (ret)
        FAIL() << "precondition: amdgpu_query_info(RAS_ENABLED_FEATURES) failed: " << strerror(-ret);
    if (!(rasFeatures & AMDGPU_INFO_RAS_ENABLED_UMC))
        FAIL() << "precondition: UMC RAS is not enabled (features 0x" << std::hex << rasFeatures << ")";

    minor = renderNode + 128;
    snprintf(path, sizeof(path), "%s%d/%s", AMDGPU_DEBUGFS_NODES, minor, "name");
    pDriMinor = fopen(path, "r");
    if (!pDriMinor)
        FAIL() << "precondition: cannot open " << path << " (needs root and debugfs): " << strerror(errno);
    memset(name, 0, sizeof(name));
    n = fread(name, 1, sizeof(name) - 1, pDriMinor);
    fclose(pDriMinor);
    if (n == 0)
        FAIL() << "precondition: could not read " << path;

    for (i = 0; i < DRM_RENDER_NUMBER; i++) {
        snprintf(path, sizeof(path), "%s%d/%s", AMDGPU_DEBUGFS_NODES, i, "name");
        pDriPrimary = fopen(path, "r");
        if (!pDriPrimary)
            continue;
        memset(tmp, 0, sizeof(tmp));
        n = fread(tmp, 1, sizeof(tmp) - 1, pDriPrimary);
        fclose(pDriPrimary);
        if (n > 0 && !strcmp(name, tmp))
            break;
    }
    if (i == DRM_RENDER_NUMBER)
        FAIL() << "precondition: no primary debugfs node matches render minor " << minor;

    snprintf(path, sizeof(path), "%s%d/%s", AMDGPU_DEBUGFS_NODES, i, RAS_CONTROL);
    m_pFile = fopen(path, "w");
    if (!m_pFile)
        FAIL() << "precondition: cannot open " << path << " for writing: " << strerror(errno);
    // Unbuffered: each fwrite() is exactly one write() and reports its own error,
    // and fclose() never re-issues a failed command.
    setvbuf(m_pFile, NULL, _IONBF, 0);

    memset(&eventDesc, 0, sizeof(eventDesc));
    eventDesc.EventType = HSA_EVENTTYPE_MEMORY;
    eventDesc.NodeId = m_defaultGPUNode;
    eventDesc.SyncVar.SyncVar.UserData = NULL;
    eventDesc.SyncVar.SyncVarSize = 0;
    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtCreateEvent, m_hsakmt_current_ctx, &eventDesc, true, false, &m_pRasEvent));

    eventDesc.EventType = HSA_EVENTTYPE_HW_EXCEPTION;
    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtCreateEvent, m_hsakmt_current_ctx, &eventDesc, true, false,
                               &m_pHwExceptionEvent));

    m_setupStatus = true;

    ROUTINE_END
}

void KFDRASTest::TearDown() {
    ROUTINE_START

    if (m_pHwExceptionEvent) {
        EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtDestroyEvent, m_hsakmt_current_ctx, m_pHwExceptionEvent));
        m_pHwExceptionEvent = NULL;
    }
    if (m_pRasEvent) {
        EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtDestroyEvent, m_hsakmt_current_ctx, m_pRasEvent));
        m_pRasEvent = NULL;
    }
    if (m_pFile) {
        fclose(m_pFile);
        m_pFile = NULL;
    }

    if (m_baseSetUpDone)
        KFDBaseComponentTest::TearDown();

    ROUTINE_END
}

bool KFDRASTest::InjectRasError(const char* cmd) {
    size_t len = strlen(cmd);

    if (len == 0 || len > kRasCtrlMaxCmdLen) {
        ADD_FAILURE() << "RAS command length " << len << " not in 1.." << kRasCtrlMaxCmdLen << ": " << cmd;
        return false;
    }
    // The kernel accepts a command only at file offset 0.
    clearerr(m_pFile);
    errno = 0;
    if (fseek(m_pFile, 0L, SEEK_SET) != 0) {
        ADD_FAILURE() << "seek on RAS control file failed: " << strerror(errno);
        return false;
    }
    errno = 0;
    if (fwrite(cmd, 1, len, m_pFile) != len) {
        ADD_FAILURE() << "RAS inject \"" << cmd << "\" rejected: " << strerror(errno ? errno : EIO)
                      << " (see dmesg); on legacy (non-unified) RAS parts this command is invalid, "
                         "check dmesg for 'input address ... is invalid'";
        return false;
    }
    errno = 0;
    if (fflush(m_pFile) != 0) {
        ADD_FAILURE() << "RAS inject \"" << cmd << "\" flush failed: " << strerror(errno);
        return false;
    }
    s_rasResetAttempted = true;
    LOG() << "RAS inject accepted by kernel: " << cmd << std::endl;
    return true;
}

// An uncorrectable ECC error makes the driver reset the GPU. Before the reset,
// KFD (kfd_signal_reset_event) signals every HW exception event with reset
// cause and memory_lost = 1, and, if the cause is ECC, every memory event with
// ErrorType = KFD_MEM_ERR_SRAM_ECC. Both events latch, so they can be waited on
// one after the other. ResetCause is per node and the last node to reset wins.
// Only the first node of the erroring device records ECC
// (kgd2kfd_set_sram_ecc_flag), so with partitions or an XGMI hive it can read
// GPU_HANG. The SRAM_ECC memory event is the ECC evidence.
void KFDRASTest::CheckRasResetEvents() {
    HSAKMT_STATUS status;

    status = HSAKMT_CALL(hsaKmtWaitOnEvent, m_hsakmt_current_ctx, m_pHwExceptionEvent, g_TestTimeOut);
    EXPECT_SUCCESS(status) << "no GPU reset (HW exception) event after RAS injection; check dmesg (if it shows 'error injection currently inaccessible', the kernel accepted the write without injecting)";
    if (status == HSAKMT_STATUS_SUCCESS) {
        const HsaHwException &hw = m_pHwExceptionEvent->EventData.EventData.HwException;
        // NodeId is only logged: the data is overwritten by every node reset.
        LOG() << "HW exception: node " << hw.NodeId << " reset type " << hw.ResetType
              << " cause " << hw.ResetCause << " memory lost " << hw.MemoryLost << std::endl;
        // Assert the cause only when a single node can have recorded it.
        if (m_NodeInfo.GetNodesWithGPU().size() == 1)
            EXPECT_EQ((HSAuint32)HSA_EVENTID_HW_EXCEPTION_ECC, hw.ResetCause);
        else
            LOG() << "Multiple GPU nodes: reset cause not asserted" << std::endl;
        EXPECT_EQ(1U, hw.MemoryLost);
        EXPECT_EQ((HSAuint32)KFD_HW_EXCEPTION_WHOLE_GPU_RESET, hw.ResetType);
    }

    status = HSAKMT_CALL(hsaKmtWaitOnEvent, m_hsakmt_current_ctx, m_pRasEvent, g_TestTimeOut);
    EXPECT_SUCCESS(status) << "no memory event after RAS injection; check dmesg (if it shows 'error injection currently inaccessible', the kernel accepted the write without injecting)";
    if (status == HSAKMT_STATUS_SUCCESS)
        EXPECT_EQ((unsigned int)KFD_MEM_ERR_SRAM_ECC,
                  (unsigned int)m_pRasEvent->EventData.EventData.MemoryAccessFault.Failure.ErrorType);
}

TEST_F(KFDRASTest, DISABLED_BasicTest) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(m_setupStatus) << "SetUp did not complete";

    ASSERT_TRUE(InjectRasError(kUmcUeInjectCmd));
    CheckRasResetEvents();

    TEST_END;
}

TEST_F(KFDRASTest, DISABLED_MixEventsTest) {
    TEST_START(TESTPROFILE_RUNALL);

    ASSERT_TRUE(m_setupStatus) << "SetUp did not complete";

    PM4Queue queue;
    HsaEvent* pHsaEvent;

    ASSERT_SUCCESS(CreateQueueTypeEvent(false, false, m_defaultGPUNode, &pHsaEvent));
    ASSERT_NE(0, pHsaEvent->EventData.HWData2);
    ASSERT_SUCCESS(queue.Create(m_defaultGPUNode));
    queue.PlaceAndSubmitPacket(PM4ReleaseMemoryPacket(m_FamilyId, false,
            pHsaEvent->EventData.HWData2, pHsaEvent->EventId));
    queue.Wait4PacketConsumption();
    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtWaitOnEvent, m_hsakmt_current_ctx, pHsaEvent, g_TestTimeOut));
    // The GPU reset that follows leaves this process's queues evicted, so
    // destroy the queue first. The signal event stays alive, so signal,
    // memory and HW exception events still coexist across the RAS error.
    EXPECT_SUCCESS(queue.Destroy());

    // Not ASSERT, so the signal event is still destroyed when the inject is rejected.
    if (InjectRasError(kUmcUeInjectCmd))
        CheckRasResetEvents();

    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtDestroyEvent, m_hsakmt_current_ctx, pHsaEvent));

    TEST_END;
}
