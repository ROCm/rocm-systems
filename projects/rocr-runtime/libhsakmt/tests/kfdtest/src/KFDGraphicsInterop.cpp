/*
 * Copyright (C) 2016-2018 Advanced Micro Devices, Inc. All Rights Reserved.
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

#include "KFDGraphicsInterop.hpp"

#include <fcntl.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "hsakmt/linux/udmabuf.h"
#include "Dispatch.hpp"
#include "PM4Queue.hpp"

void KFDGraphicsInterop::RegisterGraphicsHandle(int gpuNode) {

    HsaNodeInfo* m_NodeInfo = Get_NodeInfo();
    const HsaNodeProperties *pNodeProps = m_NodeInfo->GetNodeProperties(gpuNode);
    const HSAuint32 familyID = FamilyIdFromNode(pNodeProps);

    if (isTonga(pNodeProps)) {
        LOG() << "Skipping test: Tonga workaround in thunk returns incorrect allocation size." << std::endl;
        return;
    }

    HSAuint32 nodes[1] = {(uint32_t)gpuNode};

    const char metadata[] = "This data is really meta.";
    unsigned metadata_size = strlen(metadata)+1;
    int rn = FindDRMRenderNode(gpuNode);

    if (rn < 0) {
        LOG() << "Skipping test: Could not find render node for default GPU node." << std::endl;
        return;
    }

    // Create the buffer with metadata and get a dmabuf handle to it
    struct amdgpu_bo_alloc_request alloc;
    amdgpu_bo_handle handle;
    if (familyID == FAMILY_CZ || isTonga(pNodeProps))
        alloc.alloc_size = PAGE_SIZE * 8;
    else
        alloc.alloc_size = PAGE_SIZE;
    alloc.phys_alignment = PAGE_SIZE;
    alloc.preferred_heap = AMDGPU_GEM_DOMAIN_VRAM;
    alloc.flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
    ASSERT_EQ_GPU(0, amdgpu_bo_alloc(m_RenderNodes[rn].device_handle, &alloc, &handle), gpuNode);

    void *pCpuMap;
    ASSERT_EQ_GPU(0, amdgpu_bo_cpu_map(handle, &pCpuMap), gpuNode);
    memset(pCpuMap, 0xaa, PAGE_SIZE);
    EXPECT_EQ_GPU(0, amdgpu_bo_cpu_unmap(handle), gpuNode);

    struct amdgpu_bo_metadata meta;
    meta.flags = 0;
    meta.tiling_info = 0;
    meta.size_metadata = metadata_size;
    memcpy(meta.umd_metadata, metadata, metadata_size);
    EXPECT_EQ_GPU(0, amdgpu_bo_set_metadata(handle, &meta), gpuNode);

    uint32_t dmabufFd;
    EXPECT_EQ_GPU(0, amdgpu_bo_export(handle, amdgpu_bo_handle_type_dma_buf_fd, &dmabufFd), gpuNode);

    // Register it with HSA
    HsaGraphicsResourceInfo info;
    ASSERT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtRegisterGraphicsHandleToNodes, m_hsakmt_current_ctx, dmabufFd, &info,
                                                       1, nodes), gpuNode);

    /* DMA buffer handle and GEM handle are no longer needed, KFD
     * should have taken a reference to the BO
     */
    EXPECT_EQ_GPU(0, close(dmabufFd), gpuNode);
    EXPECT_EQ_GPU(0, amdgpu_bo_free(handle), gpuNode);

    // Check that buffer size and metadata match
    EXPECT_EQ_GPU(info.SizeInBytes, alloc.alloc_size, gpuNode);
    EXPECT_EQ_GPU(info.MetadataSizeInBytes, metadata_size, gpuNode);
    EXPECT_EQ_GPU(0, strcmp(metadata, (const char *)info.Metadata), gpuNode);

    // Map the buffer
    ASSERT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtMapMemoryToGPU, m_hsakmt_current_ctx, info.MemoryAddress,
                                        info.SizeInBytes,
                                        NULL), gpuNode);

    // Copy contents to a system memory buffer for comparison
    HsaMemoryBuffer isaBuffer(PAGE_SIZE, gpuNode, true/*zero*/, false/*local*/, true/*exec*/);

    Assembler* m_pAsm;
    m_pAsm = GetAssemblerFromNodeId(gpuNode);
    ASSERT_NOTNULL_GPU(m_pAsm, gpuNode);

    ASSERT_SUCCESS(m_pAsm->RunAssembleBuf(CopyDwordIsa, isaBuffer.As<char*>()));

    HsaMemoryBuffer dstBuffer(PAGE_SIZE, gpuNode, true/*zero*/);

    PM4Queue queue;
    ASSERT_SUCCESS_GPU(queue.Create(gpuNode), gpuNode);
    Dispatch dispatch(isaBuffer);

    dispatch.SetArgs(info.MemoryAddress, dstBuffer.As<void*>());
    dispatch.Submit(queue);
    dispatch.Sync(g_TestTimeOut);

    EXPECT_SUCCESS_GPU(queue.Destroy(), gpuNode);

    EXPECT_EQ_GPU(dstBuffer.As<unsigned int *>()[0], 0xaaaaaaaa, gpuNode);

    // Test QueryMem before the cleanup
    HsaPointerInfo ptrInfo;
    EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtQueryPointerInfo, m_hsakmt_current_ctx, (const void *)info.MemoryAddress, &ptrInfo), gpuNode);
    EXPECT_EQ_GPU(ptrInfo.Type, HSA_POINTER_REGISTERED_GRAPHICS, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.Node, (HSAuint32)gpuNode, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.GPUAddress, (HSAuint64)info.MemoryAddress, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.SizeInBytes, alloc.alloc_size, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.MemFlags.ui32.CoarseGrain, 1, gpuNode);

    // Cleanup
    EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtUnmapMemoryToGPU, m_hsakmt_current_ctx, info.MemoryAddress), gpuNode);
    EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtDeregisterMemory, m_hsakmt_current_ctx, info.MemoryAddress), gpuNode);

}

TEST_F(KFDGraphicsInterop, RegisterGraphicsHandle) {
    TEST_START(TESTPROFILE_RUNALL)

    ASSERT_SUCCESS(KFDTestLaunch([this](int gpuNode) {
        this->RegisterGraphicsHandle(gpuNode);
    }));

    TEST_END
}

/* udmabuf stands in for any dma-buf exporter other than amdgpu. */
void KFDGraphicsInterop::RegisterForeignDmaBuf(int gpuNode) {
    // Foreign dma-buf import landed together with KFD ioctl version 1.12.
    if (Get_Version()->KernelInterfaceMinorVersion < 12) {
        LOG() << "Skipping test, requires KFD ioctl version 1.12 or newer" << std::endl;
        return;
    }

    int udmabufDev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (udmabufDev < 0) {
        LOG() << "Skipping test: /dev/udmabuf is not available: " << strerror(errno) << std::endl;
        return;
    }

    const HSAuint64 size = PAGE_SIZE * 4;
    int memfd = memfd_create("kfdtest", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    ASSERT_GE_GPU(memfd, 0, gpuNode);
    ASSERT_EQ_GPU(0, ftruncate(memfd, size), gpuNode);
    // Required by udmabuf.
    ASSERT_EQ_GPU(0, fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK), gpuNode);
    HSAuint32 *cpuMap = (HSAuint32 *)mmap(NULL, size, PROT_READ | PROT_WRITE,
                                          MAP_SHARED, memfd, 0);
    ASSERT_NE_GPU((void *)cpuMap, MAP_FAILED, gpuNode);
    memset(cpuMap, 0xaa, size);

    struct udmabuf_create create = {};
    create.memfd = memfd;
    create.flags = UDMABUF_FLAGS_CLOEXEC;
    create.size = size;
    int dmabufFd = ioctl(udmabufDev, UDMABUF_CREATE, &create);
    // The udmabuf and cpuMap keep the pages.
    EXPECT_EQ_GPU(0, close(udmabufDev), gpuNode);
    EXPECT_EQ_GPU(0, close(memfd), gpuNode);
    ASSERT_GE_GPU(dmabufFd, 0, gpuNode);
    // Any fd holder can set the name, which fdinfo prints after the real fields.
    EXPECT_EQ_GPU(0, ioctl(dmabufFd, DMA_BUF_SET_NAME, "x\nsize:\t4096\nexp_name:\tdrm"), gpuNode);

    HSAuint32 nodes[1] = {(HSAuint32)gpuNode};
    HsaGraphicsResourceInfo info;
    HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtRegisterGraphicsHandleToNodes, m_hsakmt_current_ctx, dmabufFd,
                                       &info, 1, nodes);
    // Two GPUs are refused: the second couldn't map the import under IOMMU translation.
    const std::vector<int> gpuNodes = Get_NodeInfo()->GetNodesWithGPU();
    if (gpuNodes.size() > 1) {
        HSAuint32 twoNodes[2] = {(HSAuint32)gpuNodes[0], (HSAuint32)gpuNodes[1]};
        HsaGraphicsResourceInfo twoInfo;
        EXPECT_NE_GPU(HSAKMT_STATUS_SUCCESS, HSAKMT_CALL(hsaKmtRegisterGraphicsHandleToNodes,
                      m_hsakmt_current_ctx, dmabufFd, &twoInfo, 2, twoNodes), gpuNode);
    }
    // KFD keeps its own reference.
    EXPECT_EQ_GPU(0, close(dmabufFd), gpuNode);
    ASSERT_SUCCESS_GPU(status, gpuNode);

    EXPECT_EQ_GPU(info.SizeInBytes, size, gpuNode);
    EXPECT_EQ_GPU(info.MetadataSizeInBytes, 0, gpuNode);

    ASSERT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtMapMemoryToGPU, m_hsakmt_current_ctx, info.MemoryAddress,
                                        info.SizeInBytes, NULL), gpuNode);

    HsaMemoryBuffer isaBuffer(PAGE_SIZE, gpuNode, true/*zero*/, false/*local*/, true/*exec*/);
    Assembler* m_pAsm = GetAssemblerFromNodeId(gpuNode);
    ASSERT_NOTNULL_GPU(m_pAsm, gpuNode);
    ASSERT_SUCCESS(m_pAsm->RunAssembleBuf(CopyDwordIsa, isaBuffer.As<char*>()));

    PM4Queue queue;
    ASSERT_SUCCESS_GPU(queue.Create(gpuNode), gpuNode);

    HsaMemoryBuffer dstBuffer(PAGE_SIZE, gpuNode, true/*zero*/);
    Dispatch dispatch(isaBuffer);
    dispatch.SetArgs(info.MemoryAddress, dstBuffer.As<void*>());
    dispatch.Submit(queue);
    dispatch.Sync(g_TestTimeOut);
    EXPECT_EQ_GPU(dstBuffer.As<HSAuint32 *>()[0], 0xaaaaaaaa, gpuNode);

    EXPECT_SUCCESS_GPU(queue.Destroy(), gpuNode);

    HsaPointerInfo ptrInfo;
    EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtQueryPointerInfo, m_hsakmt_current_ctx, (const void *)info.MemoryAddress, &ptrInfo), gpuNode);
    EXPECT_EQ_GPU(ptrInfo.Type, HSA_POINTER_REGISTERED_GRAPHICS, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.Node, (HSAuint32)gpuNode, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.SizeInBytes, size, gpuNode);
    EXPECT_EQ_GPU(ptrInfo.MemFlags.ui32.CoarseGrain, 1, gpuNode);

    EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtUnmapMemoryToGPU, m_hsakmt_current_ctx, info.MemoryAddress), gpuNode);
    EXPECT_SUCCESS_GPU(HSAKMT_CALL(hsaKmtDeregisterMemory, m_hsakmt_current_ctx, info.MemoryAddress), gpuNode);
    EXPECT_EQ_GPU(0, munmap(cpuMap, size), gpuNode);
}

TEST_F(KFDGraphicsInterop, RegisterForeignDmaBuf) {
    TEST_START(TESTPROFILE_RUNALL)

    ASSERT_SUCCESS(KFDTestLaunch([this](int gpuNode) {
        this->RegisterForeignDmaBuf(gpuNode);
    }));

    TEST_END
}

#if 0
/* This test isn't testing things the way we wanted it to. It is flaky and
 * will end up failing if the memory is evicted, which isn't possible for what 
 * it is intended to test. It needs a rework
 */

/* Third-party device memory can be registered for GPU access in
 * ROCm stack. Test this feature. Third party device is mimicked
 * in multi-GPU system using Graphics stack (libdrm). CPU accessible
 * device memory is allocated using Graphics stack on gpuNode2 and
 * this memory will be registered on gpuNode1 for GPU access.
 */
TEST_F(KFDGraphicsInterop, RegisterForeignDeviceMem) {
    TEST_START(TESTPROFILE_RUNALL)

    if (!hsakmt_is_dgpu()) {
        LOG() << "Skipping test: Only supported on multi-dGPU system." << std::endl;
        return;
    }

    const std::vector<int> gpuNodes = m_NodeInfo.GetNodesWithGPU();
    if (gpuNodes.size() < 2) {
        LOG() << "Skipping test: At least two GPUs are required." << std::endl;
        return;
    }

    /* gpuNode2 must have public memory (large bar) to allocate CPU accessible
     * device memory.
     */
    HSAint32 gpuNode1 = m_NodeInfo.HsaDefaultGPUNode(), gpuNode2 = 0;
    const HsaNodeProperties *pNodeProperties;

    gpuNode2 = m_NodeInfo.FindLargeBarGPUNode();
    if (gpuNode2 < 0) {
        LOG() << "Skipping test: At least one large bar GPU is required." << std::endl;
        return;
    }
    if (gpuNode1 == gpuNode2) {
        for (unsigned i = 0; i < gpuNodes.size(); i++) {
            if (gpuNodes.at(i) != gpuNode2) {
                gpuNode1 = gpuNodes.at(i);
                break;
            }
        }
    }

    const HsaNodeProperties *pNodeProps =
        m_NodeInfo.GetNodeProperties(gpuNode2);
    const HSAuint32 familyID = FamilyIdFromNode(pNodeProps);

    int rn = FindDRMRenderNode(gpuNode2);
    if (rn < 0) {
        LOG() << "Skipping test: Cound not find render node for 2nd GPU." << std::endl;
        return;
    }

    // Allocate CPU accessible device memory on gpuNode2
    struct amdgpu_bo_alloc_request alloc;
    amdgpu_bo_handle handle;
    if (familyID == FAMILY_CZ || isTonga(pNodeProps))
        alloc.alloc_size = PAGE_SIZE * 8;
    else
        alloc.alloc_size = PAGE_SIZE;
    alloc.phys_alignment = PAGE_SIZE;
    alloc.preferred_heap = AMDGPU_GEM_DOMAIN_VRAM;
    alloc.flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
    ASSERT_EQ(0, amdgpu_bo_alloc(m_RenderNodes[rn].device_handle, &alloc, &handle));

    void *pCpuMap;
    ASSERT_EQ(0, amdgpu_bo_cpu_map(handle, &pCpuMap));
    memset(pCpuMap, 0xAA, PAGE_SIZE);

    /* Register third-party device memory in KFD. Test GPU access
     * by carrying out a simple copy test
     */
    HsaMemoryBuffer lockDeviceMemory(pCpuMap, PAGE_SIZE);
    HsaMemoryBuffer isaBuffer(PAGE_SIZE, gpuNode1, true/*zero*/, false/*local*/, true/*exec*/);
    HsaMemoryBuffer dstBuffer(PAGE_SIZE, gpuNode1, true/*zero*/);
    PM4Queue queue;
    Dispatch dispatch(isaBuffer);

    m_pIsaGen->GetCopyDwordIsa(isaBuffer);
    ASSERT_SUCCESS(queue.Create(gpuNode1));

    dispatch.SetArgs(lockDeviceMemory.As<void*>(), dstBuffer.As<void*>());
    dispatch.Submit(queue);
    dispatch.Sync(g_TestTimeOut);

    EXPECT_SUCCESS(queue.Destroy());
    EXPECT_EQ(dstBuffer.As<HSAuint32*>()[0], 0xAAAAAAAA);

    EXPECT_EQ(0, amdgpu_bo_cpu_unmap(handle));
    EXPECT_EQ(0, amdgpu_bo_free(handle));

    TEST_END
}
#endif
