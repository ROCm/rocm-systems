/*
 * Copyright (C) 2017-2018 Advanced Micro Devices, Inc. All Rights Reserved.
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

#include "KFDIPCTest.hpp"
#include <sys/types.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <vector>
#include "PM4Queue.hpp"
#include "PM4Packet.hpp"
#include "SDMAQueue.hpp"
#include "SDMAPacket.hpp"

void KFDIPCTest::SetUp() {
    ROUTINE_START

    KFDBaseComponentTest::SetUp();

    ROUTINE_END
}

void KFDIPCTest::TearDown() {
    ROUTINE_START

    KFDBaseComponentTest::TearDown();

    ROUTINE_END
}

KFDIPCTest::~KFDIPCTest(void) {
    /* exit() is necessary for the child process. Otherwise when the
     * child process finishes, gtest assumes the test has finished and
     * starts the next test while the parent is still active.
     */
    if (m_ChildPid == 0)
        exit(::testing::UnitTest::GetInstance()->current_test_info()->result()->Failed());
}

/* Import shared Local Memory from parent process. Check for the pattern
 * filled in by the parent process. Then fill a new pattern.
 *
 * Check import handle has same HsaMemFlags as export handle to verify thunk and KFD
 * import export handle ioctl pass HsaMemFlags correctly.
 */
void KFDIPCTest::BasicTestChildProcess(int defaultGPUNode, int *pipefd, HsaMemFlags mflags) {
    /* Open KFD device for child process. This needs to called before
     * any memory definitions
     */
    TearDown();
    SetUp();

    SDMAQueue sdmaQueue;
    HsaSharedMemoryHandle sharedHandleLM;
    HSAuint64 size = PAGE_SIZE, sharedSize;
    HsaMemoryBuffer tempSysBuffer(size, defaultGPUNode, false);
    HSAuint32 *sharedLocalBuffer = NULL;

    /* Read from Pipe the shared Handle. Import shared Local Memory */
    ASSERT_GE(read(pipefd[0], reinterpret_cast<void*>(&sharedHandleLM), sizeof(sharedHandleLM)), 0);

    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtRegisterSharedHandle, m_hsakmt_current_ctx, &sharedHandleLM,
                  reinterpret_cast<void**>(&sharedLocalBuffer), &sharedSize));
    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtMapMemoryToGPUNodes, m_hsakmt_current_ctx, sharedLocalBuffer, sharedSize, NULL,
                  mflags, 1, reinterpret_cast<HSAuint32 *>(&defaultGPUNode)));

    /* Check for pattern in the shared Local Memory */
    ASSERT_SUCCESS(sdmaQueue.Create(defaultGPUNode));
    size = size < sharedSize ? size : sharedSize;
    sdmaQueue.PlaceAndSubmitPacket(SDMACopyDataPacket(sdmaQueue.GetFamilyId(), tempSysBuffer.As<HSAuint32*>(),
        sharedLocalBuffer, size));
    sdmaQueue.Wait4PacketConsumption();
    EXPECT_TRUE(WaitOnValue(tempSysBuffer.As<HSAuint32*>(), 0xAAAAAAAA));

    /* Fill in the Local Memory with different pattern */
    sdmaQueue.PlaceAndSubmitPacket(SDMAWriteDataPacket(sdmaQueue.GetFamilyId(), sharedLocalBuffer, 0xBBBBBBBB));
    sdmaQueue.Wait4PacketConsumption();

    HsaPointerInfo ptrInfo;
    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtQueryPointerInfo, m_hsakmt_current_ctx, sharedLocalBuffer, &ptrInfo));
    EXPECT_EQ(ptrInfo.Type, HSA_POINTER_REGISTERED_SHARED);
    EXPECT_EQ(ptrInfo.Node, (HSAuint32)defaultGPUNode);
    EXPECT_EQ(ptrInfo.GPUAddress, (HSAuint64)sharedLocalBuffer);
    EXPECT_EQ(ptrInfo.SizeInBytes, sharedSize);
    EXPECT_EQ(ptrInfo.MemFlags.Value, mflags.Value);

    /* Clean up */
    EXPECT_SUCCESS(sdmaQueue.Destroy());
    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtUnmapMemoryToGPU, m_hsakmt_current_ctx, sharedLocalBuffer));
    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtDeregisterMemory, m_hsakmt_current_ctx, sharedLocalBuffer));
}

/* Fill a pattern into Local Memory and share with the child process.
 * Then wait until Child process to exit and check for the new pattern
 * filled in by the child process.
 */

void KFDIPCTest::BasicTestParentProcess(int defaultGPUNode, pid_t cpid, int *pipefd, HsaMemFlags mflags) {
    HSAuint64 size = PAGE_SIZE, sharedSize;
    int status;
    HSAuint64 AlternateVAGPU;
    void *toShareLocalBuffer;
    HsaMemoryBuffer tempSysBuffer(PAGE_SIZE, defaultGPUNode, false);
    SDMAQueue sdmaQueue;
    HsaSharedMemoryHandle sharedHandleLM;

    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtAllocMemory, m_hsakmt_current_ctx, defaultGPUNode, size, mflags, &toShareLocalBuffer));
    /* Fill a Local Buffer with a pattern */
    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtMapMemoryToGPUNodes, m_hsakmt_current_ctx, toShareLocalBuffer, size, &AlternateVAGPU,
                       mflags, 1, reinterpret_cast<HSAuint32 *>(&defaultGPUNode)));
    tempSysBuffer.Fill(0xAAAAAAAA);

    /* Copy pattern in Local Memory before sharing it */
    ASSERT_SUCCESS(sdmaQueue.Create(defaultGPUNode));
    sdmaQueue.PlaceAndSubmitPacket(SDMACopyDataPacket(sdmaQueue.GetFamilyId(), toShareLocalBuffer,
        tempSysBuffer.As<HSAuint32*>(), size));
    sdmaQueue.Wait4PacketConsumption();

    /* Share it with the child process */
    ASSERT_SUCCESS(HSAKMT_CALL(hsaKmtShareMemory, m_hsakmt_current_ctx, toShareLocalBuffer, size, &sharedHandleLM));

    ASSERT_GE(write(pipefd[1], reinterpret_cast<void*>(&sharedHandleLM), sizeof(sharedHandleLM)), 0);

    /* Wait for the child to finish */
    waitpid(cpid, &status, 0);

    EXPECT_EQ(WIFEXITED(status), 1);
    EXPECT_EQ(WEXITSTATUS(status), 0);

    /* Check for the new pattern filled in by child process */
    sdmaQueue.PlaceAndSubmitPacket(SDMACopyDataPacket(sdmaQueue.GetFamilyId(), tempSysBuffer.As<HSAuint32*>(),
        toShareLocalBuffer, size));
    sdmaQueue.Wait4PacketConsumption();
    EXPECT_TRUE(WaitOnValue(tempSysBuffer.As<HSAuint32*>(), 0xBBBBBBBB));

    /* Clean up */
    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtUnmapMemoryToGPU, m_hsakmt_current_ctx, toShareLocalBuffer));
    EXPECT_SUCCESS(sdmaQueue.Destroy());
}

/* Mirrors HsaSharedMemoryStruct in fmm.c, which is what the opaque
 * HsaSharedMemoryHandle carries. The test needs the size field so that a
 * rejected import retires an amount of the aperture a handful of calls can
 * exhaust.
 */
struct IpcSharedHandleLayout {
    HSAuint32 ShareHandle[4];
    HSAuint32 ApeType;
    HSAuint32 ApeIdx;
    HSAuint32 SizeInPages;
    HSAuint32 ExportGpuId;
};

/* An import that the kernel rejects must give the VA reservation it took back.
 * If it does not, every failed import retires that much of the aperture for
 * the life of the process, and the reservation itself starts failing: the
 * status seen by the caller turns from ERROR, meaning the import was refused,
 * into NO_MEMORY, meaning there was no address space left to try it in.
 */
TEST_F(KFDIPCTest, ImportFailureReleasesReservation) {
    TEST_START(TESTPROFILE_RUNALL)

    ASSERT_SUCCESS(KFDTestLaunch([this](int gpuNode) {
        if (!GetVramSize(gpuNode)) {
            LOG() << "Skipping test: No VRAM found." << std::endl;
            return;
        }

        /* Each rejected import must retire enough of the aperture that the
         * loop below exhausts it if the reservation is never given back.
         * hsakmt_fmm_register_shared_memory rejects a request larger than the
         * aperture with INVALID_PARAMETER before it reserves anything, so the
         * largest size the aperture will take is found by asking for a big one
         * and halving until it is no longer refused on that ground. The
         * starting point is bounded by SizeInPages being 32-bit.
         */
        const HSAuint64 startBytesPerImport = 8ULL << 40;
        const HSAuint64 minBytesPerImport = 64ULL << 20;
        const int attempts = 40;
        HsaMemFlags mflags = {0};
        HsaSharedMemoryHandle handle;
        void *buffer = NULL;
        int refused = 0, outOfAddressSpace = 0, unexpected = 0;

        mflags.ui32.NonPaged = 1;
        mflags.ui32.CoarseGrain = 1;

        ASSERT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtAllocMemory, m_hsakmt_current_ctx,
                                       gpuNode, PAGE_SIZE, mflags, &buffer), gpuNode);
        ASSERT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtShareMemory, m_hsakmt_current_ctx,
                                       buffer, PAGE_SIZE, &handle), gpuNode);

        /* Keep the aperture and the exporting GPU, break the handle so the
         * import ioctl refuses it, and ask for a size worth noticing.
         */
        IpcSharedHandleLayout *layout =
            reinterpret_cast<IpcSharedHandleLayout *>(&handle);
        layout->ShareHandle[0] ^= 0xdeadbeefu;
        layout->ShareHandle[1] ^= 0x5a5a5a5au;

        HSAuint64 bytesPerImport = startBytesPerImport;
        for (; bytesPerImport >= minBytesPerImport; bytesPerImport >>= 1) {
            void *imported = NULL;
            HSAuint64 importedSize = 0;

            layout->SizeInPages = bytesPerImport / PAGE_SIZE;
            HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtRegisterSharedHandle,
                                               m_hsakmt_current_ctx, &handle,
                                               &imported, &importedSize);
            /* Refused on the aperture bound, or placeable in principle but not
             * in the space left: either way this size is too big to drive the
             * loop with. Only one probe can ever reserve, because the first
             * one that gets past the bound ends the loop, so a leak cannot
             * accumulate here and skew the halving.
             */
            if (status != HSAKMT_STATUS_INVALID_PARAMETER &&
                status != HSAKMT_STATUS_NO_MEMORY)
                break;
        }

        if (bytesPerImport < minBytesPerImport) {
            LOG() << "Skipping test: aperture too small to exhaust." << std::endl;
            EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtFreeMemory, m_hsakmt_current_ctx,
                                           buffer, PAGE_SIZE), gpuNode);
            return;
        }

        layout->SizeInPages = bytesPerImport / PAGE_SIZE;

        for (int i = 0; i < attempts; i++) {
            void *imported = NULL;
            HSAuint64 importedSize = 0;
            HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtRegisterSharedHandle,
                                               m_hsakmt_current_ctx, &handle,
                                               &imported, &importedSize);
            if (status == HSAKMT_STATUS_ERROR)
                refused++;
            else if (status == HSAKMT_STATUS_NO_MEMORY)
                outOfAddressSpace++;
            else
                unexpected++;
        }

        EXPECT_EQ_GPU(attempts, refused, gpuNode);
        EXPECT_EQ_GPU(0, outOfAddressSpace, gpuNode);
        EXPECT_EQ_GPU(0, unexpected, gpuNode);

        EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtFreeMemory, m_hsakmt_current_ctx,
                                       buffer, PAGE_SIZE), gpuNode);
    }));

    TEST_END
}

/* Test IPC memory.
 * 1. Parent Process [Create/Fill] LocalMemory (LM) --share--> Child Process
 * 2. Child Process import LM and check for the pattern.
 * 3. Child Process fill in a new pattern and quit.
 * 4. Parent Process wait for the Child process to finish and then check for
 * the new pattern in LM
 *
 * IPC support is limited to Local Memory.
 */

TEST_F(KFDIPCTest, BasicTest) {
    TEST_START(TESTPROFILE_RUNALL)

    const std::vector<int>& GpuNodes = m_NodeInfo.GetNodesWithGPU();
    int defaultGPUNode = m_NodeInfo.HsaDefaultGPUNode();
    int pipefd[2];
    HsaMemFlags mflags = {0};

    ASSERT_GE(defaultGPUNode, 0) << "failed to get default GPU Node";

    if (!GetVramSize(defaultGPUNode)) {
        LOG() << "Skipping test: No VRAM found." << std::endl;
        return;
    }

    /* Test libhsakmt fork() clean up by defining some buffers. These
     * buffers gets duplicated in the child process but not are not valid
     * as it doesn't have proper mapping in GPU. The clean up code in libhsakmt
     * should handle it
     */
    volatile HSAuint32 stackData[1];
    HsaMemoryBuffer tmpSysBuffer(PAGE_SIZE, defaultGPUNode, false);
    HsaMemoryBuffer tmpUserptrBuffer((void *)&stackData[0], sizeof(HSAuint32));

    /* Create Pipes for communicating shared handles */
    ASSERT_EQ(pipe(pipefd), 0);

    /* Create a child process and share the above Local Memory with it */
    mflags.ui32.NonPaged = 1;
    mflags.ui32.CoarseGrain = 1;

    m_ChildPid = fork();
    if (m_ChildPid == 0)
        BasicTestChildProcess(defaultGPUNode, pipefd, mflags); /* Child Process */
    else
        BasicTestParentProcess(defaultGPUNode, m_ChildPid, pipefd, mflags); /* Parent proces */

    /* Code path executed by both parent and child with respective fds */
    close(pipefd[1]);
    close(pipefd[0]);

    TEST_END
}
