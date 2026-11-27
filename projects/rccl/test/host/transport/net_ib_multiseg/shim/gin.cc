/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// NET_IB_GIN_CC_PATH for IB-MSEG: route the fork's spellings through gin-test.cc's seam window.
#define ncclNetIbMseg ncclNetIb
#define IbMsegInitDevices ncclIbInitDevices
#define IbMsegFinalizeDevices ncclIbFinalizeDevices
#define IbMsegGdrSupport ncclIbGdrSupport
#define IbMsegPeerMemSupport ncclIbPeerMemSupport
#define IbMsegDmaBufSupport ncclIbDmaBufSupport
#define IbMsegConnectImpl ncclIbConnectImpl
#define IbMsegAcceptImpl ncclIbAcceptImpl
#define IbMsegSetTrafficClass ncclIbSetTrafficClass
#define IbMsegCreateFlushQp ncclIbCreateFlushQp
#define IbMsegRegMrDmaBufInternal ncclIbRegMrDmaBufInternal

#include "rocmwrap.h"

namespace {
// The develop scenes hand gin.cc an int as the listen comm, so the fork's GIN mark is a no-op unless a test hooks it.
std::function<void(void*, void*)> g_ginMarkListen = [](void*, void*) {};
void TestGinMarkListen(void* handle, void* listenComm) { g_ginMarkListen(handle, listenComm); }
// The fork's single-segment DMA-BUF export; it fails unless a test hooks it.
std::function<hsa_status_t(const void*, size_t, int*, uint64_t*)> g_ginExportDmaBuf =
    [](const void*, size_t, int*, uint64_t*) { return HSA_STATUS_ERROR; };
hsa_status_t TestGinExportDmaBuf(const void* ptr, size_t size, int* fd, uint64_t* offset) {
  return g_ginExportDmaBuf(ptr, size, fd, offset);
}
}  // namespace
#define rcclIbMarkGinListen TestGinMarkListen
#define hsa_amd_portable_export_dmabuf TestGinExportDmaBuf

#include NET_IB_MSEG_GIN_CC_PATH

#undef hsa_amd_portable_export_dmabuf
#undef rcclIbMarkGinListen
#undef IbMsegRegMrDmaBufInternal
#undef IbMsegCreateFlushQp
#undef IbMsegSetTrafficClass
#undef IbMsegAcceptImpl
#undef IbMsegConnectImpl
#undef IbMsegDmaBufSupport
#undef IbMsegPeerMemSupport
#undef IbMsegGdrSupport
#undef IbMsegFinalizeDevices
#undef IbMsegInitDevices
#undef ncclNetIbMseg
