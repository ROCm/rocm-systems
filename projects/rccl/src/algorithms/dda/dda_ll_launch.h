/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Launches of the DDA LL kernels shared by the fabric (gfx1250) and the single-node IPC (gfx942, gfx950) launchers.
 * Each launcher picks its grid and its LL region; the kernel instances live in dda_ll_launch.cu alone, so each is
 * compiled into one code object.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#ifndef DDA_LL_LAUNCH_H_
#define DDA_LL_LAUNCH_H_

#include <cstddef>
#include <type_traits>

#include <cuda_runtime.h>

#include "algorithms/dda/dda_ll_region.h"
#include "nccl.h"

struct ncclComm;

namespace nccl_dda_detail {

// Calls pick with the compile-time rank count of an LL kernel instance: 4 and 8 unrolled, 0 the runtime fallback.
template <typename Pick>
inline auto ddaLLPickRanksCt(int nRanks, Pick pick) {
  switch (nRanks) {
  case 4:
    return pick(std::integral_constant<int, 4>{});
  case 8:
    return pick(std::integral_constant<int, 8>{});
  default:
    return pick(std::integral_constant<int, 0>{});
  }
}

// Calls pick with the rank count (ddaLLPickRanksCt) and the kInPlace flag of an LL kernel instance. In place, the
// kInPlace instance reads its input through recvbuff, so __restrict__ holds on the user buffers.
template <typename Pick>
inline void ddaLLPickInstance(int nRanks, bool inPlace, Pick pick) {
  ddaLLPickRanksCt(nRanks, [&](auto ranks) {
    if (inPlace) {
      pick(ranks, std::true_type{});
    } else {
      pick(ranks, std::false_type{});
    }
  });
}

// What a launcher picked for an LL launch: its grid, its block and the LL region of its transport.
struct DdaLLLaunch {
  dim3 grid;
  dim3 block;
  DdaLLRegion region;
};

// AllGather of perRankBytes per rank as raw bytes; in place when sendbuff is recvbuff's self slot.
ncclResult_t ddaAllGatherLLLaunch(const void* sendbuff, void* recvbuff, size_t perRankBytes, ncclComm* comm,
                                  const DdaLLLaunch& launch, cudaStream_t stream);

// AlltoAll of perChunkBytes per peer as raw bytes; in place when sendbuff is recvbuff.
ncclResult_t ddaAllToAllLLLaunch(const void* sendbuff, void* recvbuff, size_t perChunkBytes, ncclComm* comm,
                                 const DdaLLLaunch& launch, cudaStream_t stream);

// The AllReduce LL one-shot over count elements; in place when sendbuff is recvbuff. Instantiated in
// dda_ll_launch.cu for the LL datatypes: float, half, bf16, fp8e4m3 and fp8e5m2.
template <typename T>
ncclResult_t ddaAllReduceLLLaunch(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                  const DdaLLLaunch& launch, cudaStream_t stream);

// The ReduceScatter LL shard kernel over recvcount elements per rank; in place when recvbuff is sendbuff's self
// chunk. Instantiated in dda_ll_launch.cu for the same datatypes as ddaAllReduceLLLaunch.
template <typename T>
ncclResult_t ddaReduceScatterLLLaunch(const void* sendbuff, void* recvbuff, size_t recvcount, ncclComm* comm,
                                      const DdaLLLaunch& launch, cudaStream_t stream);

// Broadcast of bytes from root, by the aligned kernel when ddaLLBcAligned holds.
ncclResult_t ddaBroadcastLLLaunch(const void* sendbuff, void* recvbuff, size_t bytes, int root, bool aligned,
                                  ncclComm* comm, const DdaLLLaunch& launch, cudaStream_t stream);

// The Broadcast LL geometry, the same on both transports.

// Block width: RCCL_DDA_LL_BC_THREADS when it is a multiple of the wave size and at most kDdaBcMaxThreads, else 256.
unsigned ddaLLBcThreads(const ncclComm* comm);

// Root: one column per peer (at least one block each, as AllGather LL128), the rest of the block budget split across
// chunks. Non-root: chunks within the budget.
dim3 ddaLLBcGrid(const ncclComm* comm, bool isRoot, size_t bytes);

// Whether this rank's own buffers move in 4-byte words: recvbuff, and sendbuff on the root. The wire format does not
// depend on it.
bool ddaLLBcAligned(const void* sendbuff, const void* recvbuff, bool isRoot);

} // namespace nccl_dda_detail

#endif // DDA_LL_LAUNCH_H_
