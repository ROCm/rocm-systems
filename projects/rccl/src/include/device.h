/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_DEVICE_H_
#define NCCL_DEVICE_H_

#include "nccl.h"
#include "rccl_float8.h"
#if ROCM_VERSION >= 60000
  // This is a workaround for the fact that the old hip_bfloat16.h header file may still be used by some rocm files.
// The _HIP_INCLUDE_HIP_AMD_DETAIL_HIP_BFLOAT16_H_ and _HIP_BFLOAT16_H_ macros are defined in the old hip_bfloat16.h header
#if !defined(_HIP_INCLUDE_HIP_AMD_DETAIL_HIP_BFLOAT16_H_) && !defined(_HIP_BFLOAT16_H_)
#define _HIP_INCLUDE_HIP_AMD_DETAIL_HIP_BFLOAT16_H_
#define _HIP_BFLOAT16_H_
#include <hip/hip_bf16.h>
typedef __hip_bfloat16 hip_bfloat16;
#elif ROCM_VERSION >= 70000
#include <hip/hip_bf16.h>
#else
#error "RCCL is not using the correct hip_bf16.h file. Please make sure that the correct header is included!"
#endif
#else
#include <hip/hip_bfloat16.h>
#endif
#include "nccl_tuner.h"
#include "bitops.h"
#include <algorithm>
#include <stdint.h>
#include <sys/types.h>
#include <unordered_map>
#include <string>
#include "debug.h"

#ifdef ENABLE_ROCSHMEM
#include <rocshmem/rocshmem.hpp>
#endif
#if SQTT_ENABLED
#include <rocprof-trace-decoder/rocprof_trace_decoder/cxx/markers.hpp>
#else
#define sqtt_marker_enter(name) do {} while(0)
#define sqtt_marker_exit(name) do {} while(0)
#endif

extern const char* ncclFuncStr[NCCL_NUM_FUNCTIONS + 4];

extern const char* ncclAlgoStr[NCCL_NUM_ALGORITHMS];

extern const char* ncclProtoStr[NCCL_NUM_PROTOCOLS];

#define NCCL_MAX_OPS 2048
#define NCCL_STEPS 8

// Build gate for the experimental TDM SIMPLE path, set to 1 by -DENABLE_TDM_SIMPLE=ON.
// Always defined so every site can use `#if ENABLE_TDM_SIMPLE` rather than mixing ifdef and if.
#ifndef ENABLE_TDM_SIMPLE
#define ENABLE_TDM_SIMPLE 0
#endif

// Global-address alignment for TDM's direct L2->LDS path.
#define RCCL_TDM_ALIGN 256

// Per-warp TDM staging. 4KB is the mover's floor; 16KB measured best. In ncclShmemData, so
// every kernel pays the LDS: 167KB of 320KB at 16KB/warp. The arch check cannot move to CMake:
// it must be zero on every device pass that is not gfx1250, or those kernels reserve LDS they
// can never use. Host and non-gfx1250 passes therefore see 0 and the member disappears.
#if ENABLE_TDM_SIMPLE && (defined(__gfx1250__) || defined(__gfx1250_strict__))
#define RCCL_TDM_STAGE_BYTES_PER_WARP 16384
#else
#define RCCL_TDM_STAGE_BYTES_PER_WARP 0
#endif

// Build gate for the TDM path of the NaN-flag protocol (-DENABLE_TDM_NAN=ON), defined like
// ENABLE_TDM_SIMPLE above.
#ifndef ENABLE_TDM_NAN
#define ENABLE_TDM_NAN 0
#endif

// NaN-flag TDM staging, shared with the SIMPLE stage above (one protocol runs at a time). Each
// warp gets a receive window and a source window of RCCL_TDM_NAN_WINDOW_BYTES, and the block
// one all-ones window that the sentinel restore stores from. With the generic kernel's 83.5 KiB
// of other LDS, 8 warps of 12 KiB windows come to 290 KiB of the 320 KiB per workgroup.
#if ENABLE_TDM_NAN && (defined(__gfx1250__) || defined(__gfx1250_strict__))
#ifndef RCCL_TDM_NAN_WINDOW_BYTES
#define RCCL_TDM_NAN_WINDOW_BYTES 12288
#endif
#else
#undef RCCL_TDM_NAN_WINDOW_BYTES
#define RCCL_TDM_NAN_WINDOW_BYTES 0
#endif

#ifdef __CUDA_ARCH__
#define NCCL_CUDA_ARCH __CUDA_ARCH__
#else
#define NCCL_CUDA_ARCH 0
#endif

#ifdef __CUDA_ARCH_SPECIFIC__
#define NCCL_CUDA_ARCH_SPECIFIC __CUDA_ARCH_SPECIFIC__
#elif defined(__CUDA_ARCH_HAS_FEATURE__)
#if __CUDA_ARCH_HAS_FEATURE__(SM90_ALL)
#define NCCL_CUDA_ARCH_SPECIFIC 900
#elif __CUDA_ARCH_HAS_FEATURE__(SM100_ALL)
#define NCCL_CUDA_ARCH_SPECIFIC 1000
#elif __CUDA_ARCH_HAS_FEATURE__(SM101_ALL)
#define NCCL_CUDA_ARCH_SPECIFIC 1010
#elif __CUDA_ARCH_HAS_FEATURE__(SM120_ALL)
#define NCCL_CUDA_ARCH_SPECIFIC 1200
#elif __CUDA_ARCH_HAS_FEATURE__(RUBIN_ALL)
#define NCCL_CUDA_ARCH_SPECIFIC 1070
#else
#define NCCL_CUDA_ARCH_SPECIFIC 0
#endif
#else
#define NCCL_CUDA_ARCH_SPECIFIC 0
#endif

#ifdef __CUDA_ARCH_FAMILY_SPECIFIC__
#define NCCL_CUDA_ARCH_FAMILY_SPECIFIC __CUDA_ARCH_FAMILY_SPECIFIC__
#else
#define NCCL_CUDA_ARCH_FAMILY_SPECIFIC 0
#endif

#include "nccl_device/net_device.h"
#include "nccl_device/impl/ll__types.h"
#include "nccl_device/impl/ll128__types.h"

enum ncclDevRedOp_t {
  ncclDevSum,
  ncclDevProd,
  ncclDevMinMax,
  ncclDevPreMulSum,
  ncclDevSumPostDiv,
  ncclNumDevRedOps
};
struct ncclDevRedOpFull {
  ncclDevRedOp_t op;
  ncclRedOp_t proxyOp;
  bool scalarArgIsPtr;
  uint64_t scalarArg;
};

#include "nccl_device/rccl_ptr.h"

// ncclLLFifoLine now lives in nccl_device/impl/ll__types.h (included above). RCCL device code
// (op128.h, prims_ll.h) relies on its v4u member for b128 loads/stores; the asserts below guard
// the layout those accesses assume.
static_assert(sizeof(union ncclLLFifoLine) == 16, "ncclLLFifoLine must stay 16 bytes");
static_assert(alignof(union ncclLLFifoLine) == 16, "ncclLLFifoLine must stay 16-byte aligned");

#if __HIP_DEVICE_COMPILE__
#if defined(__GFX9__)
#define WARP_SIZE 64
#else
#define WARP_SIZE 32
#endif
#if defined(__gfx950__)
#define NCCL_MAX_NTHREADS 256
#else
#define NCCL_MAX_NTHREADS 256
#endif
// Number of named barriers supported by CUDA
#define NCCL_MAX_GROUPS (NCCL_MAX_NTHREADS / WARP_SIZE)
#else
 /* IMPORTANT Note ragarding WARP_SIZE, NCCL_MAX_NTHREADS and NCCL_MAX_GROUPS:
 * These should NEVER be referenced by host code in RCCL. It is defined here
 * solely as a workaround to allow RCCL to compile, since the host still compiles __device__ functions,
 * and they need to be defined. These __device__ functions will not be called from the host.
 * The host warp size is handled in src/enqueue.cc by calling hipDeviceGetAttributes(). */
#define WARP_SIZE 32
#define NCCL_MAX_NTHREADS 256
  // Number of named barriers supported by CUDA
#define NCCL_MAX_GROUPS (NCCL_MAX_NTHREADS / WARP_SIZE)
#endif

#ifdef ENABLE_WARP_SPEED
#define MAXCHANNELS 512
#else
// Raised from 128 -> 256 to let single- and multi-node configurations request
// up to 256 channels via NCCL_MAX_NCHANNELS / NCCL_MIN_NCHANNELS. The actual
// per-call channel count is still picked by the existing tuner; this only
// lifts the upper bound.
#define MAXCHANNELS 256
#endif
// Number of channel bits packed into one uint64_t word of channelMasks. The
// global channelId for bit `x` in word `i` is `i*CHANNELS_PER_MASK_WORD + x`.
#define CHANNELS_PER_MASK_WORD 64
#define CHANNEL_LIMIT 16 // this is used to limit channels for pre MI3xx GPUs
#define NCCL_MAX_CGA_CLUSTER_SIZE 8
#define NCCL_MAX_LOCAL_RANKS 144
#define NCCL_MIN_NTHREADS (4 * WARP_SIZE)
#define NCCL_SIMPLE_MAX_NTHREADS NCCL_MAX_NTHREADS
#define NCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE (3 * WARP_SIZE)
#define NCCL_LL_MAX_NTHREADS NCCL_MAX_NTHREADS
// Make sure the clean mask will last for at least NCCL_NSTEPS
static_assert(NCCL_LL_CLEAN_MASK % NCCL_STEPS == 0, "Invalid NCCL_LL_CLEAN_MASK value");

/* RCCL: nccl_device/impl/ll128__types.h (included above) carries upstream's NVIDIA values
 * (128-byte lines, 640 threads, 8 shmem elems). Replace them with RCCL's arch-dependent values. */
#undef NCCL_LL128_LINESIZE
#undef NCCL_LL128_MAX_NTHREADS
#undef NCCL_LL128_SHMEM_ELEMS_PER_THREAD
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#undef NCCL_LL128_ELEMS_PER_THREAD
#endif

/* Note regarding LL128 macros settings in RCCL below:
 * Device code: NCCL_LL128_LINESIZE is arch-dependent (128 for gfx1250, 64 otherwise).
 * Host code: Must NOT use these macros for logic as they default to 64. Instead use
 * rcclLL128LineElemsFromArch() / rcclLL128DataElemsFromArch() (archinfo.h) or
 * comm->ll128LineElems / comm->ll128DataElems (and proxyState->* in the net proxy). */

#if __HIP_DEVICE_COMPILE__
#if (defined(__gfx1250__) || defined(__gfx1250_strict__))
#define NCCL_LL128_LINESIZE 128
#else
#define NCCL_LL128_LINESIZE 64
#endif
#else
#define NCCL_LL128_LINESIZE 64
#endif

#define NCCL_LL128_MAX_NTHREADS 256
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
// Upstream NCCL value (120 = 8 lines * 15 dataElems for 128-byte lines).
// On RCCL/HIP the host derives the per-channel LL128 buffer size from
// rcclLL128ElemsPerThreadFromArch() (see rcclSetDefaultBuffSizes), so this
// macro is unused on HIP and intentionally left undefined to prevent drift.
#define NCCL_LL128_ELEMS_PER_THREAD 120
#endif

/* Same host/device split as NCCL_LL128_LINESIZE above.
 * Device code: 32 on gfx1250 (wider slices roughly double large-message LL128 bandwidth),
 * 8 elsewhere. Host code: must NOT use this macro for logic as it defaults to 8. Use
 * rcclLL128ShmemElemsPerThreadFromArch() (archinfo.h) or comm->ll128ShmemElemsPerThread
 * instead. */
#if __HIP_DEVICE_COMPILE__
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
#define NCCL_LL128_SHMEM_ELEMS_PER_THREAD 32
#else
#define NCCL_LL128_SHMEM_ELEMS_PER_THREAD 8
#endif
#else
#define NCCL_LL128_SHMEM_ELEMS_PER_THREAD 8
#endif

/* NaN-flag protocol (src/device/prims_nan.h). There is no flag lane: a slice has
 * arrived once none of its elements read back as NaN. The receive FIFO therefore
 * has to sit at a NaN sentinel whenever it is free, and the receiver restores that
 * sentinel over every slice it consumes before releasing the slot's credit.
 *
 * The sentinel is all-ones bytes for every supported dtype rather than a per-dtype
 * NaN, because one buffer is shared by collectives of different dtypes: a slot left
 * holding two bf16 NaNs (0x7FC07FC0) reads back as a finite float. All-ones is NaN
 * under f16, bf16, f32 and f64 alike, so the invariant survives a dtype change. */
#define NCCL_NAN_ELEMS_PER_THREAD 8
/* Wire words per thread the step slot is sized for. Deliberately decoupled from
 * the register count above, the same way LL128's buffer is: a step holds many
 * register-slices, so one credit round-trip covers many inner iterations rather
 * than one.
 *
 * 256 puts the FIFO at 4 MiB (512 KiB per step). calcCollChunking() caps only the
 * tree chunk, so a ring round moves up to one full step. */
#define NCCL_NAN_STEP_ELEMS_PER_THREAD 256
/* The gfx1250 TDM path pays a fixed sync per op (poll, sentinel restore, tensorcnt
 * wait), so it wants a deeper step: 8 MiB FIFO, 1 MiB per step. Only used while
 * the TDM path is enabled. */
#define NCCL_NAN_TDM_STEP_ELEMS_PER_THREAD 512

#define NCCL_P2P_WRITE 0x01
#define NCCL_P2P_READ 0x02
#define NCCL_DIRECT_NIC 0x04
#define NCCL_GPU_PRODUCER 0x40 // RCCL: a peer GPU kernel publishes this conn's head/tail steps, not a proxy or copy engine
#define NCCL_NVLS_MIN_POLL 0x80
static_assert((NCCL_GPU_PRODUCER & (NCCL_P2P_WRITE | NCCL_P2P_READ | NCCL_DIRECT_NIC | NCCL_NVLS_MIN_POLL)) == 0,
              "NCCL_GPU_PRODUCER must not share a bit with another conn flag");

// RCCL: gfx950 Simple polls a head/tail step with a sys-scope acquire unless a peer GPU kernel publishes it.
__host__ __device__ constexpr bool ncclConnStepNeedsSysAcquire(int connFlags) {
  return (connFlags & NCCL_GPU_PRODUCER) == 0;
}

#define NCCL_REGULAR_BUFFER 0x00
#define NCCL_IPC_REG_BUFFER 0x01
#define NCCL_NVLS_REG_BUFFER 0x02
#define NCCL_NET_REG_BUFFER 0x04

#define RCCL_FUNC_ID_MASK 0xF
#define RCCL_COLL_SHIFT 0
#define RCCL_ALGO_SHIFT 4
#define RCCL_PROTO_SHIFT 8
#define RCCL_REDOP_SHIFT 12
#define RCCL_DTYPE_SHIFT 16
#define RCCL_ACC_SHIFT 20
#define RCCL_PIPELINE_SHIFT 24
#define RCCL_REG_SHIFT 28

struct ncclConnInfo {
  // Regular comm mechanism
  char* buffs[NCCL_NUM_PROTOCOLS]; // Local for recv, remote for send
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t* tail; // Local for recv, remote for send
  uint64_t* head; // Local for send, remote for recv

  int flags;          // Direct communication / other flags
  int shared;         // Buffers are shared
  uint32_t stepSize;  // Step size in bytes for the SIMPLE buffer
  void** ptrExchange; // Pointer exchange for direct communication
  uint64_t* redOpArgExchange; // PreOp scaler exchange for direct pull case

  struct ncclConnFifo* connFifo; // Used for GPU - Proxy communication

  uint64_t step; // Keep where we are
  uint64_t llLastCleaning;

  // GPU's HDP_MEM_FLUSH_ADDR: HDP Memory Coherency Flush Control. This register
  // allows software to explicitly initiate a flush read to HDP memory. See more
  // descriptions in primitives.h.
  uint32_t* next_hdp_reg; // Next GPU in ring (for p2p transport use only)
  uint32_t* curr_hdp_reg; // Current GPU's HDP register
  ncclNetDeviceHandle_t netDeviceHandle;
  // Net recv only: RO=0 GPU flags, one per QP, each written by the remote NIC
  // after the payload it carried on that QP. When set, the GPU waits until the
  // flags selected by gdrFlushSeq[step % NCCL_STEPS] reach its sequence instead
  // of the proxy issuing a GDR flush. Both live in local VRAM.
  uint64_t* gdrFlushFlag;
  uint64_t* gdrFlushSeq;
};

// A gdrFlushSeq entry packs the flag value in its low bits with the per-QP
// flags that must reach it: `count` consecutive flags starting at flag `first`.
// Zero means nothing to wait for.
#define NCCL_GDR_FLUSH_SEQ_BITS 48
#define NCCL_GDR_FLUSH_SEQ_MASK ((1ULL << NCCL_GDR_FLUSH_SEQ_BITS) - 1)
#define NCCL_GDR_FLUSH_FIRST_SHIFT 48
#define NCCL_GDR_FLUSH_COUNT_SHIFT 56
// Byte distance between per-QP flags: each flag sits alone in a GPU L2
// cacheline so NIC writes and GPU polls of different QPs never share one.
#define NCCL_GDR_FLUSH_FLAG_STRIDE 128
// Most per-QP flags one step can wait on; the GPU polls them all at once.
#define NCCL_GDR_FLUSH_MAX_WAIT_QPS 8

struct ncclProxyConnector {
  bool initialized;
  int rank;
  int tpRank;
  int tpLocalRank;
  int sameProcess;
  int connId; // Server-issued integer handle, used as the wire identifier on subsequent proxy RPCs.
  struct ncclProxyConnection* connection;
  ncclResult_t (*proxyProgress)(struct ncclProxyState* proxyState,
                                struct ncclProxyArgs*); // Copied from transport if necessary
  ncclResult_t (*proxyGinProgress)(struct ncclProxyState* proxyState);
};

struct ncclConnector {
  int connected;
  int hasSeen;
  int p2pOnly;
  bool useCe;
  struct ncclProxyConnector proxyConn;
  struct ncclTransportComm* transportComm;
  void* transportResources;
  struct ncclConnInfo conn;
};

struct ncclRing {
  // Shortcuts for userRanks[1] and userRanks[n-1]
  int prev;
  int next;

  // Maps an internal nccl index to user-specified rank order. This is necessary
  // since we need to know how the user expects data to be ordered across
  // devices. Ordered from current device.
  int* userRanks;
  // Maps a user rank to an internal ring index.
  int* rankToIndex; // inverse lookup of userRanks, setup in setupChannel
  int index; // This rank's index in the ring
};

// The root of each tree only has one node down (+1 intra-node).
#define NCCL_MAX_TREE_ARITY_TOP 2
// Nodes inside the binary tree can have to two nodes down (+1 intra-node).
#define NCCL_MAX_TREE_ARITY 3
// Connection index zero is used by the symmetric ring. Tree edges use stable reciprocal indices so compact peer
// ordering may differ at the two endpoints without aliasing persistent Flow state.
constexpr int ncclFlowTreeIndexChild0 = 1;
constexpr int ncclFlowTreeIndexChild1 = 2;
constexpr int ncclFlowTreeIndexIntra = 3;
constexpr int ncclFlowTreeIndexCount = 4;
struct ncclTree {
  int depth;
  int up;
  int down[NCCL_MAX_TREE_ARITY];
  int upIndex;
  int downIndices[NCCL_MAX_TREE_ARITY];
};

#define NCCL_MAX_DIRECT_ARITY 7
struct ncclDirect {
  int depth;
  int out;
  int nHeads; // Number of parallel N<->1<->net operations we'll do in parallel; size of up/down
  int headRank; // Index in 0..nHeads-1 I am the head rank of. -1 if I'm not a head rank (no local NIC)
  int shift; // Shuffling of send/recv for scatter/gather operations, basically localRank%nHeads
  // The heads[...] are guaranteed to be in rotated order start with self:
  //   headRank, (headRank+1)%nHeads, (headRank+2)%nHeads, ...
  int heads[NCCL_MAX_DIRECT_ARITY + 1];
  int up[NCCL_MAX_DIRECT_ARITY];
  int down[NCCL_MAX_DIRECT_ARITY];
};

#define NCCL_CONN_IDX_P2P_NET 2
#define NCCL_CONN_IDX_P2P_CE 3
#define NCCL_MAX_NVLS_ARITY 32
#define NCCL_MAX_NVLS_TREE_ARITY 3
struct ncclNvls {
  int out;
  int nHeads; // Number of parallel N<->1<->net operations we'll do in parallel; size of up/down
  int headRank; // Index in 0..nHeads-1 I am the head rank of. -1 if I'm not a head rank (no local NIC)
  int up[NCCL_MAX_NVLS_ARITY];
  int down;
  int treeUp;
  int treeDown[NCCL_MAX_NVLS_TREE_ARITY];
};

#if __CUDA_ARCH__ >= 900
#define NCCL_MAX_ARITY NCCL_MAX_NVLS_ARITY
#else
#define NCCL_MAX_ARITY NCCL_MAX_DIRECT_ARITY
#endif

#define NCCL_MAX_CONNS 4
struct ncclChannelPeer {
  struct ncclConnector send[NCCL_MAX_CONNS];
  struct ncclConnector recv[NCCL_MAX_CONNS];
  int refCount;
};

struct ncclKernelComm;

#pragma pack(push) /* push current alignment to stack */
#pragma pack(8) /* set alignment to 8 bytes boundary */

struct alignas(16) ncclDevWorkP2p {
  void *sendAddr, *recvAddr;
  size_t sendBytes, recvBytes;
  int sendRank, recvRank;
  uint64_t sendOpCount, recvOpCount;
  // From the part index, nP2pChannels, and channelBase the device code can
  // calculate which part of the transfer a channel is responsible for.
  uint8_t nP2pChannels; // Always equal to comm->p2pnChannels
  uint8_t channelBase; // Round base passed to ncclP2pChannelForPart; not necessarily the channel of part 0.
  // Zero channels indicates no work in that direction.
  uint8_t nSendChannels, nRecvChannels;
  // Chunk size stored in 8 bits via u32fp8Encode/Decode.
  uint8_t sendChunkSize_u32fp8, recvChunkSize_u32fp8;

  // Set when the send/recv is latency-bound and should use the LL-family latency
  // protocol instead of SIMPLE. Which one (legacy LL or LL128) is fixed by the kernel
  // variant selected on the host via ncclDevFuncId_P2p(useLL128, useNaN).
  uint8_t sendProtoLL:1, recvProtoLL:1;
  uint8_t sendNetReg:1, recvNetReg:1;
  uint8_t sendIpcReg:1, recvIpcReg:1;

  uint8_t profilerEnabled:1;
  // NaN kernel variant only. With ProtoLL set, Nan picks the NaN-flag protocol
  // over legacy LL; NanF64 says the payload is f64, so only each element's high
  // dword marks arrival.
  uint8_t sendNan:1, recvNan:1;
  uint8_t sendNanF64:1, recvNanF64:1;

  uint8_t sendConnIndex:2, recvConnIndex:2;
};

// Compute the subset of the data transfer corresponding to the given part index.
inline __host__ __device__ void ncclP2pPartBounds(int nParts, int part, size_t bytes, size_t* partBeg,
                                                  size_t* partEnd) {
  size_t partBytes = alignUp(divUp(bytes, nParts), 4 << 10);
#if __CUDA_ARCH__
  *partBeg = min((part + 0) * partBytes, bytes);
  *partEnd = min((part + 1) * partBytes, bytes);
#else
  *partBeg = std::min<size_t>((part + 0) * partBytes, bytes);
  *partEnd = std::min<size_t>((part + 1) * partBytes, bytes);
#endif
}

// implemented in channel.h
inline __host__ uint8_t ncclP2pChannelBaseForRound(struct ncclComm* comm, int p2pRound, int p2pBatchEnable);

// ncclP2pChannelToPart and ncclP2pChannelForPart are inverses. The device code
// uses ncclP2pChannelToPart to determine which part "this" channel is responsible for.
inline __host__ int ncclP2pChannelForPart(int nP2pChannels, int base, int part, int nParts, int nNodes, int shiftSize) {
  if (shiftSize == -1 && nNodes > 2) {
    // use bit-reversal
    int nChannelsLog2 = countOneBits(nP2pChannels - 1);
    int delta = reverseBits(part, nChannelsLog2);
    return (base + delta) & (nP2pChannels - 1);
  } else if (nNodes > 2) {
    // multi-node and shift-size specified -> linear mapping with shiftsize
    // Only works because nP2pChannels is pow2
    return (base + ((part + (base >> shiftSize)) << shiftSize)) & (nP2pChannels - 1);
  } else {
    // this is equivalent to lineart mapping with shiftSize but only when nParts is 2
    return (base * nParts + part) & (nP2pChannels - 1);
  }
}
inline __host__ __device__ int ncclP2pChannelToPart(int nP2pChannels, int base, int channel, int nParts, int nNodes,
                                                    int shiftSize) {
  if (shiftSize == -1 && nNodes > 2) {
    // use bit-reversal
    // Only works because nP2pChannels is pow2
    int nChannelsLog2 = countOneBits(nP2pChannels - 1);
    int delta = (channel - base) & (nP2pChannels - 1);
    return reverseBits(delta, nChannelsLog2);
  }
  if (nNodes > 2) {
    // Only works because nP2pChannels is pow2
    return (((channel - base) - ((base >> shiftSize) << shiftSize)) >> shiftSize) & ((nP2pChannels >> shiftSize) - 1);
  } else {
    return (channel - base * nParts) & (nP2pChannels - 1);
  }
}
// Whether `channel` runs part 0 of a P2P work: exactly one of the channels running the work does, so it is the
// one that counts the work's completion. That channel need not be `base` (see ncclP2pChannelForPart).
inline __host__ __device__ bool ncclP2pChannelRunsFirstPart(int nP2pChannels, int base, int channel, int nParts,
                                                            int nNodes, int shiftSize) {
  return ncclP2pChannelToPart(nP2pChannels, base, channel, nParts, nNodes, shiftSize) == 0;
}

struct alignas(16) ncclDevWorkColl {
  // Running on channels [channelLo..channelHi], hi is inclusive.
  //   nChannels == (channelHi - channelLo) + 1
#ifdef ENABLE_WARP_SPEED
  uint32_t channelLo:16, channelHi:16;
#else
  uint32_t channelLo:8, channelHi:8;
#endif
  uint32_t nWarps:8;
  uint32_t redOpArgIsPtr:1, regUsed:1, netRegUsed:1, oneNode:1, direct:2, isOneRPN:1, rcclUseOneSlice:1;
  uint32_t root:30, connIndex:2;
  uint16_t pivotA2ANumBiRings:15, profilerEnabled:1;
  void* recvbuff;
  void* sendbuff;
  void* acc;
  uintptr_t sendbuffOffset;
  uintptr_t recvbuffOffset;
  uintptr_t* sendbuffRmtAddrs;
  uintptr_t* recvbuffRmtAddrs;

  bool enableDirectReduceScatter;
  // Per-work (per kernel launch) limit for Direct ReduceScatter in bytes.
  // This is set by the host and used as a device-side safety gate.
  uint32_t directReduceScatterLimitBytes;
  void* tempBuff;
  int currentRank;
  size_t count;

  union {
    // Continuous-byte-distribution scheduling. The lo and hi channels are of
    // different size than the channels in the middle.
    struct {
      size_t countLo, countMid, countHi;
      // Chunk counts where units are ncclProtoGrainSize(protocol) bytes
      uint64_t chunkGrainsLo:21, chunkGrainsMid:21, chunkGrainsHi:21;
    } cbd;
    // Collnet scheduling. All channels divide work evenly.
    struct {
      size_t count; // Total size, not divided per channel.
      uint32_t chunkCount;
    } collnet;
  };
  uint64_t redOpArg;
  uint64_t opCount;

#ifdef ENABLE_ROCSHMEM
  rocshmem::rocshmem_team_t team;
  int enableRocshmem;
  void* tempbuff;
  void* sndbuff;
  int size;
  int rank;
  size_t* sizes;
  size_t* sendSizes;
  size_t* sendDispls;
  size_t* recvSizes;
  size_t* recvDispls;
#endif
};

struct alignas(16) ncclDevWorkBcast {
  int ringDepth;
  int chunkSize;
  void* sendbuff;
  void* recvbuff;
  size_t bytes;
  size_t bytes_done;
  // Compiler will add any necessary padding at the end to ensure 16-byte size granularity.
};

__device__ constexpr int ncclProtoGrainSize(int proto) {
  return proto == NCCL_PROTO_LL     ? 16 :
         proto == NCCL_PROTO_LL128  ? WARP_SIZE * NCCL_LL128_SHMEM_ELEMS_PER_THREAD / NCCL_LL128_LINEELEMS *
                                        NCCL_LL128_DATAELEMS * sizeof(uint64_t) :
         proto == NCCL_PROTO_SIMPLE ? 512 :
         // Every wire word is payload, so a warp's slice is its whole register set.
         proto == NCCL_PROTO_NAN ? WARP_SIZE * NCCL_NAN_ELEMS_PER_THREAD * sizeof(uint64_t) :
                                   -1;
}

template <typename Int>
__device__ inline void ncclCollCbdPart(struct ncclDevWorkColl* work, uint32_t channelId, int proto, int eltSize,
                                       Int* count, Int* partOffset, Int* partCount, Int* chunkCount) {
  int eltPerGrain = ncclProtoGrainSize(proto) / eltSize;
  int nMidChannels = work->channelHi - work->channelLo - 1;
  // We can assum that nMidChannels<0 implies countMid==0, which let's us assume
  // that countMid*nMidChannels == 0.
  if (count != nullptr) {
    *count = work->cbd.countLo + work->cbd.countMid * nMidChannels + work->cbd.countHi;
  }
  if (channelId == work->channelLo) {
    *partOffset = 0;
    *partCount = work->cbd.countLo;
    *chunkCount = work->cbd.chunkGrainsLo * eltPerGrain;
  } else if (channelId == work->channelHi) {
    *partOffset = work->cbd.countLo + nMidChannels * work->cbd.countMid;
    *partCount = work->cbd.countHi;
    *chunkCount = work->cbd.chunkGrainsHi * eltPerGrain;
  } else {
    int mid = channelId - work->channelLo - 1;
    *partOffset = work->cbd.countLo + mid * work->cbd.countMid;
    *partCount = work->cbd.countMid;
    *chunkCount = work->cbd.chunkGrainsMid * eltPerGrain;
  }
}

struct alignas(16) ncclDevWorkCollReg {
  struct ncclDevWorkColl coll;
  void* dnInputs[NCCL_MAX_DIRECT_ARITY + 1];
  void* dnOutputs[NCCL_MAX_DIRECT_ARITY + 1];
  void* upOutputs[NCCL_MAX_DIRECT_ARITY + 1];
};

enum ncclDevWorkType : uint8_t {
  ncclDevWorkTypeP2p,
  ncclDevWorkTypeColl,
  ncclDevWorkTypeCollReg,
  ncclDevWorkTypeBcast, // for batched broadcast
};

constexpr size_t ncclDevWorkSize(enum ncclDevWorkType type) {
  return type == ncclDevWorkTypeP2p     ? sizeof(ncclDevWorkP2p) :
         type == ncclDevWorkTypeColl    ? sizeof(ncclDevWorkColl) :
         type == ncclDevWorkTypeCollReg ? sizeof(ncclDevWorkCollReg) :
         type == ncclDevWorkTypeBcast   ? sizeof(ncclDevWorkBcast) :
                                          0;
}

__host__ __device__ constexpr int ncclMaxDevWorkBatchBytes(int cudaArch = NCCL_CUDA_ARCH) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // HIP has no __CUDA_ARCH__, so NCCL_CUDA_ARCH is 0 at device compile time and
  // would return 1 KiB. All RCCL supported gfx targets can accommodate 16 KiB.
  return (16 << 10);
#else
  return cudaArch < 800 ? (1 << 10) : cudaArch < 900 ? (8 << 10) : (16 << 10);
#endif
}

#define NCCL_MAX_DEV_WORK_BATCH_BYTES 192
#define NCCL_MAX_DEV_WORK_BATCH_COLLS (NCCL_MAX_DEV_WORK_BATCH_BYTES / sizeof(ncclDevWorkColl))
#define NCCL_MAX_DEV_WORK_P2P_PER_BATCH 2
#define NCCL_MAX_DEV_WORK_P2P_ELEMENTS 2
// RCCL: funcId needs 15 bits for the generated device function count (NCCL uses
// 11). func carries the progress-counter slot so it arrives with the batch
// descriptor the kernel already loads rather than costing a lookup in device
// memory; RCCL's ncclNumFuncs + 1 slots need 5 bits. To keep the batch at 16
// bytes, nextJump is narrowed to NCCL_DEV_WORK_BATCH_NEXT_JUMP_BITS, which only
// has to span the batches that fit in the kernel args (asserted below).
constexpr int NCCL_DEV_WORK_BATCH_NEXT_JUMP_BITS = 9;
constexpr int NCCL_DEV_WORK_BATCH_FUNC_ID_BITS = 15;
constexpr int NCCL_DEV_WORK_BATCH_FUNC_BITS = 5;
static_assert(NCCL_NUM_PROGRESS_COUNTERS <= (1 << NCCL_DEV_WORK_BATCH_FUNC_BITS),
              "Progress-counter slots must fit in ncclDevWorkBatch::func");
struct alignas(16) ncclDevWorkBatch {
  union {
    struct {
      // nextExtends: should next one be merged into this one.
      // nextJump=0: end of this channel's batch list
      // nextJump>0: batches[thisIndex+nextJump] is next batch in this list
      uint32_t nextJump : NCCL_DEV_WORK_BATCH_NEXT_JUMP_BITS, nextExtends:1;
      // func is the ncclFunc_t this batch's completions are counted under; the
      // device would otherwise have to translate funcId through a table in
      // global memory on the batch-entry path.
      uint32_t workType:2, funcId : NCCL_DEV_WORK_BATCH_FUNC_ID_BITS, func : NCCL_DEV_WORK_BATCH_FUNC_BITS;
    };
    // Unioning bitfields with underlying type hints compiler to emit the best
    // SASS LD/ST accesses.
    uint32_t flags;
  };
  // Rolling offset in fifo where this batch's work structs begin
  uint32_t offsetBase;
  // Set of relative offsets from offsetBase for this channel's subset of the batch:
  // For each bit index i in offsetMask, find work at fifo offset: offsetBase + i*sizeof(WorkStructType)
  uint64_t offsetBitset;
};

struct ncclDevChannelPeer {
  // Stripped version of ncclChannelPeer where we only keep the ncclConnInfo
  // instead of the full ncclConnector.
  struct ncclConnInfo send[NCCL_MAX_CONNS];
  struct ncclConnInfo recv[NCCL_MAX_CONNS];
};
#pragma pack(pop) /* restore original alignment from stack */

struct alignas(16) ncclDevChannel {
  struct ncclDevChannelPeer** peers;
  struct ncclRing ring;
  struct ncclTree tree;
  struct ncclTree collnetChain;
  struct ncclDirect collnetDirect;
  struct ncclTree binTree;
  struct ncclNvls nvls;
  uint32_t* workFifoDone; // Location of done counter, device writes index+1 of last work processed
  uint64_t workCounter;
};

#define MAX_PROFILER_EVENTS_PER_CHANNEL 64
struct ncclDevProfiler {
  struct {
    uint64_t counter;
    uint64_t timestamp;
  } data[MAX_PROFILER_EVENTS_PER_CHANNEL];
};

// Phase boundary indices into ncclDevProfilerPhases::timestamps[]. Adjacent boundaries
// form three sub-events: BEGIN->AFTER_OPEN (initial_sync), AFTER_OPEN->BEFORE_CLOSE
// (compute), BEFORE_CLOSE->END (final_sync). BEGIN/END always bracket the true kernel
// span. LL kernels fuse the peer sync into the first data exchange, so AFTER_OPEN lands
// at the end of the first epoch (initial_sync absorbs it -- for a single-iteration
// message it covers most of the kernel) and BEFORE_CLOSE ~= END (LL has no closing
// barrier). That is expected for LL, not a measurement bug.
#define NCCL_KERNEL_PHASE_BEGIN 0
#define NCCL_KERNEL_PHASE_AFTER_OPEN 1
#define NCCL_KERNEL_PHASE_BEFORE_CLOSE 2
#define NCCL_KERNEL_PHASE_END 3
#define MAX_PROFILER_PHASES 4
struct ncclDevProfilerPhases {
  struct {
    uint64_t counter;
    uint64_t timestamps[MAX_PROFILER_PHASES];
  } data[MAX_PROFILER_EVENTS_PER_CHANNEL];
};

// Shared layout for device progress counters and their pinned host mirror.
// Each channel owns one active-slot bitmask to avoid inter-channel atomics.
// completedTimeNs is in nanoseconds on the GPU timer; adding gpuTimerOffsetNs maps it onto clockNano().
struct ncclProgressCountersBlock {
  uint64_t completedWorkCount[NCCL_NUM_PROGRESS_COUNTERS];
  uint64_t completedTimeNs[NCCL_NUM_PROGRESS_COUNTERS];
  uint64_t collOpActive[MAXCHANNELS];
};

// [RCCL] Scale of the device globaltimer() to nanoseconds. On AMD it reads wall_clock64(), which ticks at
// hipDeviceAttributeWallClockRate; on NVIDIA %globaltimer already counts nanoseconds and the scale is {1, 0}.
struct ncclGpuTimerScale {
  uint32_t nsPerTick;     // integer part of the nanoseconds per tick
  uint32_t nsPerTickFrac; // fractional part, in units of 2^-32 ns
};

// ticks * (nsPerTick + nsPerTickFrac / 2^32), rounded down. Splitting ticks into 32-bit halves keeps every
// partial product within 64 bits, so this is exact for any result below 2^64 ns (~584 years).
inline __host__ __device__ uint64_t ncclGpuTimerTicksToNs(uint64_t ticks, struct ncclGpuTimerScale scale) {
  uint64_t fracNs = (ticks >> 32) * scale.nsPerTickFrac + (((ticks & 0xffffffffull) * scale.nsPerTickFrac) >> 32);
  return ticks * scale.nsPerTick + fracNs;
}

struct ncclKernelComm {
  int rank;
  int nRanks;
  int node;
  int nNodes;
  int buffSizes[NCCL_NUM_PROTOCOLS];
  int p2pLl128BuffSize;
  int p2pChunkSize;
  bool p2pCrossClique;
  int isAllNvlink;
  int p2pnChannelsPerPeer;
  int cheapPostSendFenceOff; // RCCL: true if cheap post-peer fence is disabled (comm-global)
#if ENABLE_TDM_SIMPLE
  int tdmSimpleEnable; // RCCL: route copy-shaped SIMPLE slices through the TDM mover
  int tdmSimpleReduceEnable; // RCCL: route reduction-shaped SIMPLE slices through the TDM mover
#endif
#if ENABLE_TDM_PRIM_LL128
  int tdmLl128Enable; // RCCL: route LL128 user-buffer legs through the async-to-LDS engine
#endif
#if ENABLE_TDM_NAN
  int nanTdmMinBytes; // RCCL: smallest NaN-flag op, in bytes, moved by TDM; -1 = never
#endif
  int patSharedQps; // true if PAT ReduceScatter and AllGather share one connection set
  int p2pChannelShiftSize; // [RCCL] Modifies how parts are mapped to p2p channels
  int* collNetDenseToUserRank;

  int* denseToUserRank;

  // Flag to ask NCCL kernels to abort
  volatile uint32_t* abortFlag;

  // Channels, device side
  struct ncclDevChannel* channels /*[MAXCHANNELS]*/;

  int* rankToLocalRank;

  // Profiler counters
  struct ncclDevProfiler* workStarted /*[MAXCHANNELS]*/;
  struct ncclDevProfiler* workCompleted /*[MAXCHANNELS]*/;

  // GPU-resident progress-counter block; null when GPU progress counters are disabled.
  struct ncclProgressCountersBlock* progressCounters;
  // Converts globaltimer() to progressCounters->completedTimeNs; set only when progressCounters is.
  struct ncclGpuTimerScale progressTimerScale;

#ifdef ENABLE_FAULT_INJECTION
  uint64_t faults;
#endif
};

#ifdef ENABLE_FAULT_INJECTION
#define RANDOM_DELAY_ON_WARP_START 0x1L
#endif

struct alignas(16) ncclKernelCommAndChannels {
  struct ncclKernelComm comm;
  struct ncclDevChannel channels[MAXCHANNELS];
};

enum ncclDevWorkStorageType : uint8_t {
  ncclDevWorkStorageTypeArgs = 0,
  ncclDevWorkStorageTypeFifo = 1,
  ncclDevWorkStorageTypePersistent = 2
};

struct channelMasks {
  uint64_t masks[MAXCHANNELS / CHANNELS_PER_MASK_WORD];
};
static_assert(MAXCHANNELS % CHANNELS_PER_MASK_WORD == 0, "MAXCHANNELS must be a multiple of CHANNELS_PER_MASK_WORD");

// Overload of the bitops countOneBits() so code synced from upstream NCCL, which assumes a plain
// uint64_t channel mask, keeps working with RCCL's wide multi-word mask.
inline __host__ __device__ int countOneBits(struct channelMasks const& x) {
  int n = 0;
  for (int i = 0; i < (int)(MAXCHANNELS / CHANNELS_PER_MASK_WORD); i++) n += countOneBits(x.masks[i]);
  return n;
}

// Channel of the channelOrdinal-th set bit of mask, or -1; needs 0 <= lane < WARP_SIZE.
// Lane checks bits lane and WARP_SIZE + lane (wave32) per word.
__device__ __forceinline__ int ncclChannelMaskNthChannelId(struct channelMasks const& mask, int channelOrdinal,
                                                           int lane) {
  int total = 0;
  for (int i = 0; i < (int)(MAXCHANNELS / CHANNELS_PER_MASK_WORD); i++) {
    const uint64_t word = mask.masks[i];
    int bit = lane;
    if ((word & (1ull << bit)) && total + __popcll(word & ((1ull << bit) - 1)) == channelOrdinal) {
      return bit + i * CHANNELS_PER_MASK_WORD;
    }
    if (WARP_SIZE < 64) {
      bit = WARP_SIZE + lane;
      if ((word & (1ull << bit)) && total + __popcll(word & ((1ull << bit) - 1)) == channelOrdinal) {
        return bit + i * CHANNELS_PER_MASK_WORD;
      }
    }
    total += __popcll(word);
  }
  return -1;
}

#define RCCL_DEV_FLAG_PROFILER 0x1 // profiler plugin loaded
#define RCCL_DEV_FLAG_PROGRESS 0x2 // comm->deviceCountersBlock is allocated iff device progress counters are enabled

struct alignas(16) ncclDevKernelArgs {
  struct ncclKernelComm* comm;
#ifdef ENABLE_WARP_SPEED
  int warpLevelComm;
#endif
  struct channelMasks channelMask;
  enum ncclDevWorkStorageType workStorageType;
  uint8_t devFlags; // RCCL_DEV_FLAG_* bits; uses the padding before workMask, so sizeof is unchanged
  uint32_t workMask;
  void* workBuf;
  // A channel's first batch is at `blockIdx.x`. Use `nextJump` to follow rest of list.
  // struct ncclDevWorkBatch batches[];
};

template <size_t capacity>
struct alignas(16) ncclDevKernelArgsStorage {
  union {
    struct ncclDevKernelArgs args;
    ulong2 storage[capacity / sizeof(ulong2)];
  };
};

typedef ncclDevKernelArgsStorage<(5 << 10)> ncclDevKernelArgs5K;
typedef ncclDevKernelArgsStorage<(4 << 10)> ncclDevKernelArgs4K;
// typedef ncclDevKernelArgsStorage<(32<<10)-4> ncclDevKernelArgs31K;

#ifdef ENABLE_WARP_SPEED
// needed extra storage for accomodating more channels than 128 for WarpSpeed support
// 256 channels (i.e. 256 warps) would hang without this extra storage
// 5KB should be sufficient for now
typedef ncclDevKernelArgs5K ncclDevKernelArgsDefaultStorage;
#else
// 5KB needed so 256-channel non-WarpSpeed builds can fit one batch per channel
// in the kernel-args buffer (4KB only fits ~252 batches).
typedef ncclDevKernelArgs5K ncclDevKernelArgsDefaultStorage;
#endif
__host__ __device__ constexpr int ncclMaxKernelArgsSize(/*int cudaDriver, */ int cudaArch = NCCL_CUDA_ARCH) {
  // return (cudaArch < 700 || cudaDriver < 12010) ? 4<<10 : (32<<10)-4;
  return sizeof(ncclDevKernelArgsDefaultStorage);
}
static_assert(ncclMaxKernelArgsSize() / sizeof(struct ncclDevWorkBatch) <= (1 << NCCL_DEV_WORK_BATCH_NEXT_JUMP_BITS),
              "ncclDevWorkBatch::nextJump must span every batch that fits in the kernel args");
static_assert(sizeof(struct ncclDevWorkBatch) == 16, "ncclDevWorkBatch must stay 16 bytes");

template <typename T>
__host__ __device__ constexpr T min_constexpr(T a) {
  return a;
}
template <typename T, typename... Ts>
__host__ __device__ constexpr T min_constexpr(T a, T b, Ts... c) {
  return min_constexpr<T>((a < b ? a : b), c...);
}

template <typename T>
__host__ __device__ constexpr T max_constexpr(T a) {
  return a;
}
template <typename T, typename... Ts>
__host__ __device__ constexpr T max_constexpr(T a, T b, Ts... c) {
  return max_constexpr<T>((a > b ? a : b), c...);
}

constexpr int ncclDevMaxChannelsForArgsBytes(size_t argsBytes) {
  return (int)min_constexpr<size_t>(MAXCHANNELS,
                                    (argsBytes - sizeof(struct ncclDevKernelArgs)) / sizeof(struct ncclDevWorkBatch));
}

// Calculate the unroll factor given:
// * bytePerPack: number of bytes accessed per instruction
// * insns: max permissible unroll value
// * bytes: desired number of in-flight bytes per iteration ( = unroll*bytePerPack)
__host__ __device__ constexpr int ncclCalcUnroll(int bytePerPack, int insns, int bytes) {
  return min_constexpr(insns, (bytes + bytePerPack - 1) / bytePerPack);
}

// Note that all unroll value logic should depend on a given cudaArch argument
// and not __CUDA_ARCH__ since these need to be host-side executable where the
// arch value is strictly runtime only. By defaulting to NCCL_CUDA_ARCH, device
// side code can elide passing the arch for brevity.

__host__ __device__ constexpr int ncclCollUnroll(int cudaArch = NCCL_CUDA_ARCH) {
  // Our collective unroll should move to the same bytes&insns model as NVLS.
  return cudaArch >= 800 ? (cudaArch / 100 == 12 ? 6 : 8) : 4;
}

__host__ __device__ constexpr int ncclNvlsUnrollBytes(int cudaArch = NCCL_CUDA_ARCH) {
  return 4 * 16;
}
__host__ __device__ constexpr int ncclNvlsUnrollInsns(int cudaArch = NCCL_CUDA_ARCH) {
  return 16;
}

__host__ __device__ constexpr int ncclNvlsUnroll(int bytePerPack, int cudaArch = NCCL_CUDA_ARCH) {
  return ncclCalcUnroll(bytePerPack, ncclNvlsUnrollInsns(cudaArch), ncclNvlsUnrollBytes(cudaArch));
}

// The amount of dynamic shmem per warp
__device__ constexpr int ncclShmemScratchWarpSize(int cudaArch = NCCL_CUDA_ARCH) {
  return (max_constexpr<int>(
            /*LL    */ 0,
            /*LL128 */ (NCCL_LL128_SHMEM_ELEMS_PER_THREAD * WARP_SIZE) * sizeof(uint64_t),
            /*SIMPLE*/ (ncclCollUnroll(cudaArch) * WARP_SIZE + 1) * 16,
            // NVLS needs an extra 16B to read unaligned data.
            /*NVLS  */ WARP_SIZE * (cudaArch >= 900 ? ncclNvlsUnrollBytes(cudaArch) : 0) + 16) +
          15) &
         -16; // pad to 16 bytes
}

// Per-warp async-tile staging window. The widest tile any deep loop stages is 16 KiB
// (ncclSymkDeepUnrollPacks(4) x 2 peers, and AllGather's 256 B tier), so this leaves a
// little slack above that. At the symmetric kernels' 16 warps that is 288 KiB of the
// 320 KiB these kernels already reserve via cudaFuncAttributeMaxDynamicSharedMemorySize.
__host__ __device__ constexpr int ncclTmaShmemScratchWarpSize(void) {
  return 18 << 10;
}

// RCCL has its own varient of ncclShmemDynamicSize and ncclShmemScratchWarpSize
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
// The amount of dynamic shmem per block
__device__ constexpr int ncclShmemDynamicSize(int cudaArch = NCCL_CUDA_ARCH) {
  return cudaArch < 700 ? 0 : ncclShmemScratchWarpSize(cudaArch) * (NCCL_MAX_NTHREADS / WARP_SIZE);
}
#endif

// Host-side table of kernel function pointers.
extern int const ncclDevKernelCount;
extern void* ncclDevKernelList[/*ncclDevKernelCount*/];
extern int ncclDevKernelRequirements[/*ncclDevKernelCount*/];

// Table of most specialized kernel function to run given func index.
extern int const ncclDevFuncRowToId[];
extern void* const ncclDevKernelForFunc[/*funcIndex*/];
extern bool const ncclDevKernelForFuncIsSpecialized[/*funcIndex*/];

// Launch a one-rank reduction on stream.
ncclResult_t ncclLaunchOneRank(void* dst, void const* src, size_t nElts, struct ncclDevRedOpFull redOp,
                               ncclDataType_t type, cudaStream_t stream, cudaEvent_t launchCompletionEvent,
                               void const* acc = nullptr);

// `ncclNvlsSupported()` needs to be in sync with "func_valid" in "src/device/generate.py"
inline bool ncclNvlsSupported(int devRedOp, int type) {
  switch (type) {
  case ncclInt32:
  case ncclUint32:
  case ncclInt64:
  case ncclUint64:
  case ncclFloat16:
  case ncclBfloat16:
    return devRedOp == ncclDevSum || devRedOp == ncclDevMinMax;
  case ncclFloat:
  case ncclDouble:
    return devRedOp == ncclDevSum;
  default:
    return false;
  }
}

// Map the uint64_t key to funcIdx
extern std::unordered_map<uint64_t, int> ncclDevFuncNameToId;

// LL128 for these collectives is generated as two separate kernels selected by
// user-buffer registration mode (UserRegMode 1=registered, 2=non-registered).
// Keep in sync with `ll128_reg_variant_colls` in src/device/generate.py.
inline bool ncclDevFuncIsLL128RegVariant(int coll, int proto) {
  return proto == NCCL_PROTO_LL128 &&
         (coll == ncclFuncAllReduce || coll == ncclFuncAllGather || coll == ncclFuncBroadcast);
}

// Map user-buffer registration status to the LL128 reg-variant UserRegMode:
//   1 = registered     (Direct path, system-scope cache-bypassing load/store)
//   2 = non-registered (plain / non-temporal path)
// A buffer counts as registered if either the IPC/NVLS (regUsed) or the network
// (netRegUsed) registration is active. Keep in sync with the UserRegMode kernel
// dimension in src/device/generate.py and the selection in src/enqueue.cc.
inline int ncclDevFuncLL128RegMode(bool regUsed, bool netRegUsed) {
  return (regUsed || netRegUsed) ? 1 : 2;
}

// Which unroll-factor tables were generated in this build, indexed by the
// NCCL_UNROLL_* enum. Generated in host_table.cpp by generate.py.
extern bool const ncclDevFuncUnrollGenerated[NCCL_NUM_UNROLLS];

// Arch each unroll factor's device functions were compiled for, or nullptr when
// the unroll carries no arch restriction. Neither table implies the other, so both
// have to be consulted: an entry names its arch even for an unroll this build left
// out. BUILD_ALL_UNROLLS does not clear the pin.
extern char const* const ncclDevFuncUnrollArch[NCCL_NUM_UNROLLS];

// `ncclDevFuncId()` needs to be in sync with 'all_colls' in generate.py
// `reg` is the user-buffer registration mode (0=n/a, 1=registered, 2=non-registered)
// and is only used to distinguish the LL128 reg-variant collectives.
inline int ncclDevFuncId(int coll, int devRedOp, int type, int algo, int proto, int acc = 0, int pipeline = 0,
                         int reg = 0) {
  int row = -1;
  uint64_t key;
  // Pack 4-bit fields from right (LSB) to left in order:
  // coll, algo, proto, devRedOp, type, acc, pipeline, reg
  // This logic must be in sync with the key generation logic in generate.py
  if (coll == ncclFuncBroadcast) {
    key = ((uint64_t)(coll & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
          ((uint64_t)(proto & RCCL_FUNC_ID_MASK) << RCCL_PROTO_SHIFT) |
          ((uint64_t)(reg & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT);
  } else if (coll == ncclFuncSendRecv) {
    // SendRecv has three latency-protocol kernel variants distinguished by reg
    // (0 = legacy LL, 1 = LL128, 2 = NaN). reg=0 preserves the historical coll-only key.
    key = ((uint64_t)(coll & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
          ((uint64_t)(reg & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT);
  } else if (coll == ncclFuncAlltoAllPivot || coll == ncclFuncAlltoAllGda || coll == ncclFuncAlltoAllvGda) {
    key = ((uint64_t)(coll & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT);
  } else {
    key = ((uint64_t)(coll & RCCL_FUNC_ID_MASK) << RCCL_COLL_SHIFT) |
          ((uint64_t)(algo & RCCL_FUNC_ID_MASK) << RCCL_ALGO_SHIFT) |
          ((uint64_t)(proto & RCCL_FUNC_ID_MASK) << RCCL_PROTO_SHIFT) |
          ((uint64_t)(devRedOp & RCCL_FUNC_ID_MASK) << RCCL_REDOP_SHIFT) |
          ((uint64_t)(type & RCCL_FUNC_ID_MASK) << RCCL_DTYPE_SHIFT) |
          ((uint64_t)(acc & RCCL_FUNC_ID_MASK) << RCCL_ACC_SHIFT) |
          ((uint64_t)(pipeline & RCCL_FUNC_ID_MASK) << RCCL_PIPELINE_SHIFT) |
          ((uint64_t)(reg & RCCL_FUNC_ID_MASK) << RCCL_REG_SHIFT);
  }
  auto it = ncclDevFuncNameToId.find(key);
  if (it != ncclDevFuncNameToId.end()) {
    row = it->second;
  }
  if (row < 0) {
    WARN("Fatal error: ncclDevFuncId: %lu not found for coll: %d, algo: %d, proto: %d, devRedOp: %d, type: %d, acc: "
         "%d, pipeline: %d, reg: %d",
         key, coll, algo, proto, devRedOp, type, acc, pipeline, reg);
    return -1;
  }
  return row;
}

// Selects the SendRecv kernel variant: useNaN -> the NaN-flag kernel (reg=2,
// NCCL_PROTO=NaN intra-node float payloads); useLL128 -> the LL128 latency kernel
// (reg=1, gfx942/gfx950 via NCCL_ALLOC_P2P_NET_LL_BUFFERS, gfx1250 via
// NCCL_P2P_LL128_ENABLE=1); otherwise the legacy LL kernel (reg=0). Keep in sync
// with reg_values_of("SendRecv") in the device codegen.
inline int ncclDevFuncId_P2p(bool useLL128 = false, bool useNaN = false) {
  static int ncclDevFuncIdP2pLL =
    ncclDevFuncId(ncclFuncSendRecv, -1, -1, NCCL_ALGO_UNDEF, NCCL_PROTO_UNDEF, 0, 0, /*reg=*/0);
  static int ncclDevFuncIdP2pLL128 =
    ncclDevFuncId(ncclFuncSendRecv, -1, -1, NCCL_ALGO_UNDEF, NCCL_PROTO_UNDEF, 0, 0, /*reg=*/1);
  if (useNaN) {
    static int ncclDevFuncIdP2pNaN =
      ncclDevFuncId(ncclFuncSendRecv, -1, -1, NCCL_ALGO_UNDEF, NCCL_PROTO_UNDEF, 0, 0, /*reg=*/2);
    return ncclDevFuncIdP2pNaN;
  }
  return useLL128 ? ncclDevFuncIdP2pLL128 : ncclDevFuncIdP2pLL;
}

#endif
