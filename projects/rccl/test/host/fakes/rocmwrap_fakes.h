/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fakes for the symbols defined by src/misc/rocmwrap.cc. Deliberately does NOT
// include rocmwrap.h: init.cc already declares pfn_hsa_amd_portable_export_dmabuf
// through it, and pulling checks.h in here would reach the non-hipified
// recorder.h alongside the hipified copy init.cc includes.

#ifndef RCCL_TEST_HOST_ROCMWRAP_FAKES_H_
#define RCCL_TEST_HOST_ROCMWRAP_FAKES_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>

#include "nccl.h"

extern std::vector<int> g_exportedFds;
extern int g_nextExportFd;

hsa_status_t FakeExportDmaBuf(const void* ptr, size_t size, int* fd, uint64_t* offset);
hsa_status_t FailExportDmaBuf(const void* ptr, size_t size, int* fd, uint64_t* offset);
bool FdOpen(int fd);

struct CuMemExport {
  void* ptr;
  size_t size;
  unsigned long long flags;
  int fd;
  int type;  // a hipMemRangeHandleType, which exists only alongside the export API
};

struct CuMemExportRecorder : std::vector<CuMemExport> {
  hipError_t result = hipSuccess;
  void Install();
  void CloseOpen();
};

extern int g_rocmLibraryInitCalls;

// ncclCuMemExportPosixFdQuiet. Defaults to one hipMemExportToShareableHandle (a fresh-fd runtime).
extern std::function<ncclResult_t(int*, hipMemGenericAllocationHandle_t)> g_ncclCuMemExportPosixFdQuiet;
ncclResult_t DefaultCuMemExportPosixFdQuiet(int* fd, hipMemGenericAllocationHandle_t handle);

// ncclIsCuMemPtr. Defaults to true. ncclCuMemGetDmaBufFd is one hipMemGetHandleForAddressRange (a fresh-fd runtime).
extern std::function<bool(void*)> g_ncclIsCuMemPtr;
// ncclCuMemRangeStartsMapping. Defaults to true.
extern std::function<bool(void*, size_t)> g_ncclCuMemRangeStartsMapping;

// Resets the dmaBufSupported gate (pfn_hsa_amd_portable_export_dmabuf) to NULL, i.e. unsupported,
// and g_ncclCuMemExportPosixFdQuiet, g_ncclIsCuMemPtr and g_ncclCuMemRangeStartsMapping to their defaults.
void ResetRocmWrapFakes();

#endif  // RCCL_TEST_HOST_ROCMWRAP_FAKES_H_
