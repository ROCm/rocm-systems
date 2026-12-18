/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/

#ifndef RCCL_PROXY_HOST_MEM_H_
#define RCCL_PROXY_HOST_MEM_H_

#include <unistd.h>
#include "alloc.h"
#include "checks.h"
#include "gdrwrap.h"
#include "plugin/nccl_net.h"
#include "plugin/nccl_rma.h"

extern int64_t ncclParamDmaBufEnable();

// Host buffers the GIN and RMA proxies register with the NIC. Host cuMem has no pages ibv_reg_mr can pin, so it
// registers through a DMA-BUF fd; where that path is unavailable these buffers stay on pinned host memory.

static inline bool rcclIsHostCuMem(void* addr) {
#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE
  CUmemGenericAllocationHandle handle;
  if (!ncclCuMemHostEnable() || CUPROBE(cuMemRetainAllocationHandle(&handle, addr)) != CUDA_SUCCESS) return false;
  (void)cuMemRelease(handle);
  return true;
#else
  (void)addr;
  return false;
#endif
}

// True when a backend advertising ptrSupport can register host cuMem.
static inline bool rcclHostCuMemNicUsable(ncclRma_t* rma, int ptrSupport) {
#if NCCL_CUMEM_DMABUF_EXPORT_GATE
  return ncclParamDmaBufEnable() && (ptrSupport & NCCL_PTR_DMABUF) && rma->regMrSymDmaBuf != nullptr;
#else
  (void)rma;
  (void)ptrSupport;
  return false;
#endif
}

// Exports the DMA-BUF fd of a host cuMem range; the caller closes it.
static inline ncclResult_t rcclHostCuMemDmaBufFd(void* addr, size_t size, int* fd) {
#if defined(__HIP_PLATFORM_AMD__) && NCCL_CUMEM_HOST_GATE && NCCL_CUMEM_DMABUF_EXPORT_GATE
  size_t alignedSize = size;
  ALIGN_SIZE(alignedSize, (size_t)sysconf(_SC_PAGESIZE));
  if (CUPROBE(cuMemGetHandleForAddressRange((void*)fd, (CUdeviceptr)addr, alignedSize,
                                            CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0)) != CUDA_SUCCESS) {
    return ncclSystemError;
  }
  return ncclSuccess;
#else
  (void)addr;
  (void)size;
  (void)fd;
  return ncclInvalidUsage;
#endif
}

// allocMemCPUAccessible, except that host memory comes from hipHostMalloc when the backend can't register host cuMem.
template <typename T>
static ncclResult_t rcclProxyAllocNicHostBuf(ncclRma_t* rma, int ptrSupport, T** ptr, T** devPtr, size_t nelem,
                                             void** gdrHandle, struct ncclMemManager* manager, bool forceHost = false) {
  if ((!ncclGdrCopy || forceHost) && ncclCuMemHostEnable() && !rcclHostCuMemNicUsable(rma, ptrSupport)) {
    NCCLCHECK(ncclCudaHostCalloc(ptr, nelem));
    *devPtr = *ptr;
    if (gdrHandle) *gdrHandle = NULL;
    return ncclSuccess;
  }
  return allocMemCPUAccessible(ptr, devPtr, nelem, 0, gdrHandle, manager, forceHost);
}

template <typename T>
static ncclResult_t rcclProxyFreeNicHostBuf(T* ptr, void* gdrHandle, struct ncclMemManager* manager) {
  if (gdrHandle == NULL && ncclCuMemHostEnable() && !rcclIsHostCuMem(ptr)) return ncclCudaHostFree(ptr);
  return freeMemCPUAccessible(ptr, gdrHandle, manager);
}

// Registers a host buffer: host cuMem through its DMA-BUF fd, other host memory through ibv_reg_mr.
static inline ncclResult_t rcclProxyRegHostMrSym(ncclRma_t* rma, void* collComm, int ptrSupport, void* addr,
                                                 size_t size, uint64_t mrFlags, void** mhandle) {
  if (!rcclIsHostCuMem(addr)) return rma->regMrSym(collComm, addr, size, NCCL_PTR_HOST, mrFlags, mhandle);
  int fd = -1;
  if (!rcclHostCuMemNicUsable(rma, ptrSupport) || rcclHostCuMemDmaBufFd(addr, size, &fd) != ncclSuccess) {
    WARN("Host cuMem buffer %p (%zu bytes) needs DMA-BUF registration: set NCCL_DMABUF_ENABLE=1 on a DMA-BUF "
         "capable NIC, or NCCL_CUMEM_HOST_ENABLE=0", addr, size);
    return ncclSystemError;
  }
  ncclResult_t res = rma->regMrSymDmaBuf(collComm, addr, size, NCCL_PTR_HOST, 0, fd, mrFlags, mhandle);
  close(fd);
  return res;
}

// Registers a buffer from rcclProxyAllocNicHostBuf with reg(devPtr); host cuMem whose registration fails moves to
// hipHostMalloc and retries. GDRCopy memory (gdrHandle set) is GPU memory and never moves.
template <typename T, typename RegFn>
static ncclResult_t rcclProxyRegNicHostBuf(T** ptr, T** devPtr, size_t nelem, void* gdrHandle, RegFn reg) {
  ncclResult_t res = reg(*devPtr);
  if (res == ncclSuccess || gdrHandle != NULL || !rcclIsHostCuMem(*ptr)) return res;
  INFO(NCCL_INIT | NCCL_NET, "DMA-BUF registration of host cuMem %p failed (%d); using hipHostMalloc", *ptr, res);
  NCCLCHECK(freeMemCPUAccessible(*ptr, NULL, NULL));
  *ptr = *devPtr = NULL;
  NCCLCHECK(ncclCudaHostCalloc(ptr, nelem));
  *devPtr = *ptr;
  return reg(*devPtr);
}

#endif  // RCCL_PROXY_HOST_MEM_H_
