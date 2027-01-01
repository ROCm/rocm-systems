/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * LL128-protocol all-to-all device kernel for the DDA fabric path (gfx1250), in the
 * register-packed wire format of all_gather_dda_fabric_ll128.h (see CollCommon_ll128.h).
 * No GPU barrier; staging uses comm->ddaScratch reached via comm->ddaPeerPtrsDev.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_ll128.h"
#include "algorithms/dda/device/CollCommon_ll128_wire.h"

namespace dda::common {

// LL128 AllToAll: block column x serves peers self+x+1, self+x+1+gridDim.x, ..., one 2 KiB slice
// per warp at a time. The self copy uses the whole grid; per-peer slots share one scratch bank.

constexpr size_t ddaLL128A2ASlotWords(size_t bankSize, int nRanks) {
  return ddaLL128SlotWords(bankSize, nRanks, 1);
}

template <typename T>
#if defined(USE_ROCM)
__launch_bounds__(1024)
#endif
  __global__ void ddaAllToAllFabricLL128(T* const* __restrict__ peerScratch, T* __restrict__ recvbuff,
                                         const T* __restrict__ sendbuff,
                                         size_t perChunkBytes, // per-peer payload; multiple of 16
                                         int selfRank, int nRanks, uint32_t* __restrict__ epochDev, int epochLen,
                                         size_t slicesTotal, // slices per peer chunk
                                         size_t bankSize, DdaKernelParams params) {
  const DdaPeerColumns peerCols{nRanks - 1};
  const auto peerOf = [=](int x) { return (selfRank + x + 1) % nRanks; };
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const int flatBlockId = (int)(blockIdx.x * gridDim.y + blockIdx.y);
  const int total = (int)(gridDim.x * gridDim.y);
  const auto wire = ddaLL128CtxInit(epochDev, epochLen, bankSize, nRanks, 1, flatBlockId, total);
  const int lane = wire.lane;
  const bool flagLane = wire.flagLane;

  const size_t gwarp = wire.sliceFirst(blockIdx.y);
  const size_t wstride = wire.sliceStride(gridDim.y);

  for (const int x : peerCols) {
    const int peer = peerOf(x);
    const int8_t* srcBytes = reinterpret_cast<const int8_t*>(sendbuff) + (size_t)peer * perChunkBytes;
    uint64_t* scatterSlot = wire.slot(peerScratch, peer, selfRank);
    for (size_t s = gwarp; s < slicesTotal; s += wstride) {
      const size_t dataByte = s * (size_t)kDdaLL128DataBytesPerSlice;
      const int eltInSlice = ddaLL128SliceBytes(perChunkBytes, s);
      uint64_t regs[kDdaLL128WordsPerThread];
      ddaLL128LoadRegsBatched<int8_t>(regs, srcBytes + dataByte, eltInSlice, lane, flagLane);
      wire.push(scatterSlot, s, regs);
    }
  }

  ddaGridCopy16B(reinterpret_cast<const int8_t*>(sendbuff) + (size_t)selfRank * perChunkBytes,
                 reinterpret_cast<int8_t*>(recvbuff) + (size_t)selfRank * perChunkBytes, perChunkBytes,
                 (size_t)flatBlockId * (size_t)nthreads + (size_t)tid, (size_t)total * (size_t)nthreads);

  bool aborted = false;
  for (const int x : peerCols) {
    const int peer = peerOf(x);
    const uint64_t* gatherSlot = wire.slot(peerScratch, selfRank, peer);
    int8_t* dstBytes = reinterpret_cast<int8_t*>(recvbuff) + (size_t)peer * perChunkBytes;
    for (size_t s = gwarp; s < slicesTotal; s += wstride) {
      const size_t dataByte = s * (size_t)kDdaLL128DataBytesPerSlice;
      const int eltInSlice = ddaLL128SliceBytes(perChunkBytes, s);
      uint64_t vr[kDdaLL128WordsPerThread];
      const bool landed = wire.poll(gatherSlot, s, vr, params);
      if (!landed) {
        aborted = true; // the epoch update below still runs
        break;
      }
      ddaLL128StoreRegs<int8_t>(dstBytes + dataByte, vr, eltInSlice, lane, flagLane);
    }
    if (aborted) {
      break;
    }
  }
  ddaLL128WaitStores();
  wire.commit();
}

} // namespace dda::common
