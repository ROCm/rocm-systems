/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ppc64le TOC references survive --gc-sections, so host microtests that link
// dev_runtime.cc or the debug/alloc inlines but not every defining .cc file
// fail to link. Provide weak fallbacks; the real definitions override them
// where linked. Added to the link on ppc64le only (see the test CMake).

#if defined(__powerpc64__) || defined(__PPC64__)

#include <cstdint>

#include "dev_runtime.h"  // struct ncclDevCommCompat
#include "alloc.h"        // struct allocationTracker, MAX_ALLOC_TRACK_NGPU
#include "param/param.h"  // ncclParam<>
#include "transport/net_ib_multiseg/common_mseg.h"  // IbMsegDev, MAX_IB_DEVS, decls
#include "device.h"       // ncclFuncStr/ncclAlgoStr/ncclProtoStr, NCCL_NUM_* sizes

__attribute__((weak)) struct ncclDevCommCompat ncclDevCommCompat_v22902 = {};
__attribute__((weak)) struct ncclDevCommCompat ncclDevCommCompat_v22907 = {};
__attribute__((weak)) struct ncclDevCommCompat ncclDevCommCompat_v23000 = {};
__attribute__((weak)) struct ncclDevCommCompat ncclDevCommCompat_v23100 = {};
__attribute__((weak)) struct ncclDevCommCompat ncclDevCommCompat_v23204 = {};
__attribute__((weak)) struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};
__attribute__((weak)) std::uint32_t ncclDebugLevelMask = 0;
__attribute__((weak)) std::uint64_t ncclDebugMask = 0;

// net_ib_multiseg symbols the RMA single-MR microtest references only from dead code.
__attribute__((weak)) int IbMsegNDevs = -1;
__attribute__((weak)) struct IbMsegDev IbMsegDevs[MAX_IB_DEVS] = {};
__attribute__((weak)) const char* IbMsegReqTypeStr[] = {nullptr};

__attribute__((weak)) ncclResult_t IbMsegGetProperties(int, ncclNetProperties_t*) {
  return ncclInternalError;
}

__attribute__((weak)) ncclResult_t IbMsegGetGidIndex(struct ibv_context*, uint8_t, struct ibv_port_attr*, int*) {
  return ncclInternalError;
}

// ncclParamIbTc is a ncclParam<int32_t> object; weak raw storage resolves the
// dead reference without running the param-registry constructor.
alignas(ncclParam<std::int32_t>) __attribute__((weak))
unsigned char ncclParamIbTc[sizeof(ncclParam<std::int32_t>)] = {};

// Enum-name tables the graph-tuning microtest references only from dead code.
// They are defined in init.cc, which the microtest does not link; these weak
// definitions resolve the dead TOC references and are overridden by the real
// tables wherever init.cc is linked.
__attribute__((weak)) const char* ncclFuncStr[NCCL_NUM_FUNCTIONS + 4] = {};
__attribute__((weak)) const char* ncclAlgoStr[NCCL_NUM_ALGORITHMS] = {};
__attribute__((weak)) const char* ncclProtoStr[NCCL_NUM_PROTOCOLS] = {};

#endif  // ppc64le
