/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Linux-specific ThunkLoader implementation

#include "core/runtime/thunk_loader_platform.h"
#include "core/inc/runtime.h"
#include <core/util/os.h>
#include <hsakmt/rocdxg_version.h>
#include <fcntl.h>
#include <unistd.h>

#if defined(HSAKMT_VIRTIO_ENABLED) && defined(__linux__)
#include "hsakmt/hsakmt_virtio.h"
#endif

#define ROCR_ROCDXG_STR2(v) #v
#define ROCR_ROCDXG_STR(v) ROCR_ROCDXG_STR2(v)
#define ROCR_ROCDXG_LIBNAME_VERSIONED "librocdxg.so." ROCR_ROCDXG_STR(ROCDXG_LIB_VERSION_MAJOR)
#define ROCR_ROCDXG_LIBNAME_UNVERSIONED "librocdxg.so"

namespace rocr {
namespace core {

const char* GetDtifLibraryName() {
  return "libdtif.so";
}

const char* GetDxgLibraryName() {
  return ROCR_ROCDXG_LIBNAME_VERSIONED;
}

const char* GetDxgLibraryNameFallback() {
  return ROCR_ROCDXG_LIBNAME_UNVERSIONED;
}

bool DetectDxgDriver() {
  // Only check for DXG if detection is enabled
  if (!core::Runtime::runtime_singleton_->flag().enable_dxg_detection()) {
    return false;
  }
  // Check for /dev/dxg (WSL2 DXG driver)
  int fd = open("/dev/dxg", O_RDWR);
  if (fd >= 0) {
    close(fd);
    return true;
  }
  return false;
}

bool LoadPlatformDynamicApis(ThunkLoader* loader, void* thunk_handle) {
  // No Windows-only APIs to load on Linux
  // drmCommandWriteRead is loaded in the common path
  return true;
}

void BindPlatformStaticApis(ThunkLoader* loader) {
  loader->DRM_PFN(drmCommandWriteRead) =
      (ThunkLoader::DRM_DEF(drmCommandWriteRead)*)(&drmCommandWriteRead);
}

#if defined(HSAKMT_VIRTIO_ENABLED) && defined(__linux__)
// Route the process-wide thunk table to the virtio implementations when the
// thunk-only build is selected (see ThunkLoader::whoami).
void BindVirtioStaticApis(ThunkLoader* loader) {
#define VHSAKMT_BIND_PFN(name) \
  loader->HSAKMT_PFN(name) = (ThunkLoader::HSAKMT_DEF(name)*)(&v##name)
#define VDRM_BIND_PFN(name) \
  loader->DRM_PFN(name) = (ThunkLoader::DRM_DEF(name)*)(&v##name)

  VHSAKMT_BIND_PFN(hsaKmtAcquireSystemProperties);
  VHSAKMT_BIND_PFN(hsaKmtAisReadWriteFile);
  VHSAKMT_BIND_PFN(hsaKmtAllocMemory);
  VHSAKMT_BIND_PFN(hsaKmtAllocMemoryAlign);
  VHSAKMT_BIND_PFN(hsaKmtAllocQueueGWS);
  VHSAKMT_BIND_PFN(hsaKmtAvailableMemory);
  VHSAKMT_BIND_PFN(hsaKmtCloseKFD);
  VHSAKMT_BIND_PFN(hsaKmtCreateEvent);
  VHSAKMT_BIND_PFN(hsaKmtCreateQueue);
  VHSAKMT_BIND_PFN(hsaKmtCreateQueueExt);
  VHSAKMT_BIND_PFN(hsaKmtCreateQueueV2);
  VHSAKMT_BIND_PFN(hsaKmtDeregisterMemory);
  VHSAKMT_BIND_PFN(hsaKmtDestroyEvent);
  VHSAKMT_BIND_PFN(hsaKmtDestroyQueue);
  VHSAKMT_BIND_PFN(hsaKmtExportDMABufHandle);
  VHSAKMT_BIND_PFN(hsaKmtFreeMemory);
  VHSAKMT_BIND_PFN(hsaKmtGetAMDGPUDeviceHandle);
  VHSAKMT_BIND_PFN(hsaKmtGetClockCounters);
  VHSAKMT_BIND_PFN(hsaKmtGetNodeCacheProperties);
  VHSAKMT_BIND_PFN(hsaKmtGetNodeIoLinkProperties);
  VHSAKMT_BIND_PFN(hsaKmtGetNodeMemoryProperties);
  VHSAKMT_BIND_PFN(hsaKmtGetNodeProperties);
  VHSAKMT_BIND_PFN(hsaKmtGetQueueInfo);
  VHSAKMT_BIND_PFN(hsaKmtGetRuntimeCapabilities);
  VHSAKMT_BIND_PFN(hsaKmtGetTileConfig);
  VHSAKMT_BIND_PFN(hsaKmtGetVersion);
  VHSAKMT_BIND_PFN(hsaKmtGetXNACKMode);
  VHSAKMT_BIND_PFN(hsaKmtMapGraphicHandle);
  VHSAKMT_BIND_PFN(hsaKmtMapMemoryToGPU);
  VHSAKMT_BIND_PFN(hsaKmtMapMemoryToGPUNodes);
  VHSAKMT_BIND_PFN(hsaKmtModelEnabled);
  VHSAKMT_BIND_PFN(hsaKmtOpenKFD);
  VHSAKMT_BIND_PFN(hsaKmtOpenSMI);
  VHSAKMT_BIND_PFN(hsaKmtProcessVMRead);
  VHSAKMT_BIND_PFN(hsaKmtProcessVMWrite);
  VHSAKMT_BIND_PFN(hsaKmtQueryEventState);
  VHSAKMT_BIND_PFN(hsaKmtQueryPointerInfo);
  VHSAKMT_BIND_PFN(hsaKmtRegisterGraphicsHandleToNodes);
  VHSAKMT_BIND_PFN(hsaKmtRegisterGraphicsHandleToNodesExt);
  VHSAKMT_BIND_PFN(hsaKmtRegisterMemory);
  VHSAKMT_BIND_PFN(hsaKmtRegisterMemoryToNodes);
  VHSAKMT_BIND_PFN(hsaKmtRegisterMemoryWithFlags);
  VHSAKMT_BIND_PFN(hsaKmtRegisterSharedHandle);
  VHSAKMT_BIND_PFN(hsaKmtRegisterSharedHandleToNodes);
  VHSAKMT_BIND_PFN(hsaKmtReleaseSystemProperties);
  VHSAKMT_BIND_PFN(hsaKmtReplaceAsanHeaderPage);
  VHSAKMT_BIND_PFN(hsaKmtResetEvent);
  VHSAKMT_BIND_PFN(hsaKmtReturnAsanHeaderPage);
  VHSAKMT_BIND_PFN(hsaKmtRuntimeDisable);
  VHSAKMT_BIND_PFN(hsaKmtRuntimeEnable);
  VHSAKMT_BIND_PFN(hsaKmtSPMAcquire);
  VHSAKMT_BIND_PFN(hsaKmtSPMRelease);
  VHSAKMT_BIND_PFN(hsaKmtSPMSetDestBuffer);
  VHSAKMT_BIND_PFN(hsaKmtSVMGetAttr);
  VHSAKMT_BIND_PFN(hsaKmtSVMSetAttr);
  VHSAKMT_BIND_PFN(hsaKmtSetEvent);
  VHSAKMT_BIND_PFN(hsaKmtSetMemoryPolicy);
  VHSAKMT_BIND_PFN(hsaKmtSetMemoryUserData);
  VHSAKMT_BIND_PFN(hsaKmtSetQueueCUMask);
  VHSAKMT_BIND_PFN(hsaKmtSetTrapHandler);
  VHSAKMT_BIND_PFN(hsaKmtSetXNACKMode);
  VHSAKMT_BIND_PFN(hsaKmtShareMemory);
  VHSAKMT_BIND_PFN(hsaKmtUnmapGraphicHandle);
  VHSAKMT_BIND_PFN(hsaKmtUnmapMemoryToGPU);
  VHSAKMT_BIND_PFN(hsaKmtUpdateQueue);
  VHSAKMT_BIND_PFN(hsaKmtWaitOnEvent);
  VHSAKMT_BIND_PFN(hsaKmtWaitOnEvent_Ext);
  VHSAKMT_BIND_PFN(hsaKmtWaitOnMultipleEvents);
  VHSAKMT_BIND_PFN(hsaKmtWaitOnMultipleEvents_Ext);

  VDRM_BIND_PFN(amdgpu_device_initialize);
  VDRM_BIND_PFN(amdgpu_device_deinitialize);
  VDRM_BIND_PFN(amdgpu_query_gpu_info);
  VDRM_BIND_PFN(amdgpu_bo_cpu_map);
  VDRM_BIND_PFN(amdgpu_bo_free);
  VDRM_BIND_PFN(amdgpu_bo_export);
  VDRM_BIND_PFN(amdgpu_bo_import);
  VDRM_BIND_PFN(amdgpu_bo_va_op);
  VDRM_BIND_PFN(amdgpu_bo_query_info);
  VDRM_BIND_PFN(amdgpu_bo_set_metadata);
  VDRM_BIND_PFN(drmCommandWriteRead);

#undef VDRM_BIND_PFN
#undef VHSAKMT_BIND_PFN
}
#endif  // defined(HSAKMT_VIRTIO_ENABLED) && defined(__linux__)

}  // namespace core
}  // namespace rocr
