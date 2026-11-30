/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "nccl.h"

#include <cuda_runtime.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace dda::common {

// Host side of the peer-phased peer-major TDM push (RCCL_DDA_A2A_TDM_PEERS_IN_FLIGHT). The kernel
// ddaAllToAllFabricTdmPushPeerPhased<8192, 2> lives in its own TU (dda_alltoall_fabric_tdm_phased.cu), so the TU of the
// default TDM push keeps its device code; dda_alltoall_fabric.cu reaches it only through these two functions.

// Opts the kernel into the full dynamic LDS once per device; ncclInvalidUsage when the device offers less.
ncclResult_t ddaAllToAllFabricTdmPhasedPrepare();

// Launches the kernel with ddaAllToAllFabricTdmPushPeer's launch (8 KiB tiles, two per wave window) and `groups`
// destinations in flight. The caller checks the launch error.
void ddaAllToAllFabricTdmPhasedLaunch(dim3 grid, dim3 block, int smemBytes, cudaStream_t stream, hipEvent_t stopEvent,
                                      uint8_t* const* scratch, uint8_t* recvbuff, const uint8_t* sendbuff,
                                      size_t bytesPerRank, int selfRank, int nRanks, int blocksPerPeer,
                                      unsigned pieces, unsigned drain, FabricGpuBarrier barrier, int groups);

} // namespace dda::common
