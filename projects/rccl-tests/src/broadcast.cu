/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <atomic>
#include <mutex>

// The device Flow API (flow-ring tier) is compiled only under this macro, which
// nvcc sets for --extended-lambda. HIP always supports __device__ lambdas; without
// it the nccl_device reduce/copy entry points are static_assert stubs.
#ifndef __CUDACC_EXTENDED_LAMBDA__
#define __CUDACC_EXTENDED_LAMBDA__ 1
#endif

#include "cuda_runtime.h"
#include "common.h"
#include "gin_sdma_broadcast_policy.h"  // pure host/device Broadcast tier policy (gin_sdma::)
#include "gin_sdma_allgather_reqs.h"  // ginSdmaGcnArchName
#include "gin_sdma_devtime.h"  // shared device-side (wall_clock64) timing scaffold
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
#include "nccl_device.h"
// v4u / v4u_gptr / RCCL_SYSTEM_SYNCSCOPE / RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS for
// nontemporal system-scope b128 peer stores (the store path LL/host use over xGMI).
#include "nccl_device/rccl_ptr.h"
#include "rccl_vector_types.h"
#include "gin_resource_sharing.h"  // --gin_resource_sharing mode selection
// nccl_device.h already pulls in the Flow API when the install ships it.
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0) && __has_include("nccl_device/flow.h")
#define BC_HAVE_FLOW 1
#endif
#endif

// LL (low-latency, packed data+flag) small-message Broadcast path. Broadcast is
// one-to-all, so it maps directly onto the LL A2A session's bcast() primitive:
// only the root writes the payload (into every peer's epoch-tagged scratch), and
// every rank polls it out of its OWN scratch into its local recvbuff. The
// epoch-tag recv replaces the EXIT barrier, and each rank writes only its own
// recvbuff, so it is immune to the initData recvbuff-memset race. Unlike
// AllGather LL it keeps a single ENTRY barrier for correctness (broadcast lacks
// mutual-recv backpressure; see BroadcastLLImpl for the deadlock rationale). The
// device types come from nccl_device.h, which common.h includes on the device
// API (>=2.28) or any >=2.29 build; gate on that.
#if (defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)) || NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0)
#define BC_HAVE_LL 1
// The compile ceiling (gin_sdma::kBroadcastLLMaxBytes, 64 KiB) and default
// LL<->LSA cutover (gin_sdma::kBroadcastLLDefaultMaxBytes, 2 KiB) live in
// gin_sdma_broadcast_policy.h so the kernel branch, the requirements sizing and
// the host unit tests all share one source. The actual cutover is runtime-gated
// via env NCCL_GIN_ANVIL_BCAST_LL_MAX_BYTES (0 = disable). LL wins for tiny
// broadcasts by dropping one of the two LSA barriers: on 8x MI355X (50 iters x 3
// reps, 2026-07-27) it cut small-message latency a robust 13-16% at <=1 KiB and
// ~8% at 2 KiB, crossing over (~+3%) at 4 KiB, hence the 2 KiB default.
// LL scratch handle: bufHandle assigned during ncclDevCommCreate; nSlots set by
// ncclLLA2ACreateRequirement when the LL path is enabled. nSlots==0 => LL not
// configured, so the kernel uses the direct-LSA fan-out. The cutover is tunable
// via NCCL_GIN_ANVIL_BCAST_LL_MAX_BYTES=<bytes> (0 = disable, unset = default
// BROADCAST_LL_DEFAULT_MAX_BYTES); the value is clamped to BROADCAST_LL_MAX_BYTES
// and the pre-sized slot count makes it the effective cutoff.
//
// thread_local, not plain static: with -t N each host thread runs its own
// requirements/DevCommCreate/runColl sequence, and g_bcastLLReq is linked into
// that thread's ncclDevCommRequirements list (`req.next = reqs->...list`). One
// shared node spliced into N different lists corrupts them; one node per thread
// does not. bufHandle itself is a device-independent uint32 resource index, so a
// thread's single handle stays valid for every device it drives under -g N.
thread_local size_t g_bcastLLMaxBytes = 0;  // resolved from env at requirements time
thread_local ncclLLA2AHandle g_bcastLLHandle = {};
thread_local ncclDevResourceRequirements g_bcastLLReq = {};
#endif

#ifdef BC_HAVE_FLOW
// Flow-ring tier resources, thread_local for the same reason as the LL ones;
// BroadcastRunTest hands thread 0's copy to threads that created no devComms.
// g_bcastFlowCtas stays 0 unless the requirements provisioned the FIFO, which is
// what keeps the tier unselectable otherwise. Channel count and slot size are
// fixed at requirements time: the persistent connection state is per channel and
// the FIFO is sized in slots. Each launch moves at most one slot per step.
thread_local int g_bcastFlowCtas = 0;
thread_local size_t g_bcastFlowChunkBytes = 0;
thread_local ncclDevResourceHandle g_bcastFlowFifo = {};
thread_local ncclDevResourceHandle g_bcastFlowState = {};
thread_local ncclDevResourceRequirements g_bcastFlowFifoReq = {};
thread_local ncclDevResourceRequirements g_bcastFlowStateReq = {};
#endif

// ---------------------------------------------------------------------------
// Self-contained GIN-SDMA launch / threshold / put helpers.
//
// The upstream (stage2j) design carried these in common.h so every collective
// shared them. On this branch the per-collective .cu files stay self-contained
// (see all_gather.cu, which keeps its own threshold resolver and launcher), so
// Broadcast defines exactly the helpers it needs here rather than widening
// common.h. The pure size math (gin_sdma::parseSize/resolveThreshold and the
// put-segmentation kGin* constants) is reused from gin_sdma_broadcast_policy.h
// and the backend put-policy header, so there is no duplicated policy logic.
// ---------------------------------------------------------------------------

// Sentinel meaning "no per-collective override; use the device/backend value
// (rsCtx->sdmaThreshold, populated from NCCL_GIN_ANVIL_SDMA_THRESHOLD)".
#ifndef TEST_SDMA_THRESHOLD_UNSET
#define TEST_SDMA_THRESHOLD_UNSET (gin_sdma::kThresholdUnset)
#endif

// Parse a per-collective LSA<->GIN threshold env var (bytes; optional K/M/G
// suffix). Returns TEST_SDMA_THRESHOLD_UNSET when unset/empty/unparseable so the
// kernel falls back to the shared NCCL_GIN_ANVIL_SDMA_THRESHOLD value. Thin
// getenv() wrapper over the pure, unit-tested gin_sdma::parseSize().
static inline size_t testParseSdmaThresholdEnv(const char* name) {
  return gin_sdma::parseSize(getenv(name));
}

// Resolve a collective's LSA<->GIN threshold with the fallback chain:
//   1. the collective-specific env var (collVar), if set;
//   2. the shared NCCL_GIN_ANVIL_SDMA_THRESHOLD, if explicitly set;
//   3. the collective's data-driven default (collDefault).
static inline size_t testResolveSdmaThreshold(const char* collVar, size_t collDefault) {
  return gin_sdma::resolveThreshold(gin_sdma::parseSize(getenv(collVar)),
                                    gin_sdma::parseSize(getenv("NCCL_GIN_ANVIL_SDMA_THRESHOLD")),
                                    collDefault);
}

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
// NOTE: large-put segmentation is NOT done here anymore. The Anvil-SDMA backend
// ncclGinApi_Put (gin_anvil_sdma.h) internally splits any put into <=128 MiB
// (gin_sdma::kGinPutSegBytes) in-order copies, carrying the remote action on the
// final segment, so a single gin.put() of an arbitrarily large message is both
// overflow-safe (30-bit SDMA copy-count) and hang-safe (MI355X 256 MiB stall) for
// ALL callers. The test therefore issues plain gin.put() calls and exercises the
// same path a real application would; see gin_anvil_sdma_put_policy.h.

// Like common.h's testLaunchDeviceKernel but threads one extra per-collective
// size_t through to the kernel, and lets the caller pick the grid (CTA count)
// instead of the global deviceCtaCount (-V).
//
// The trailing size_t is deliberately named `kernelArg` rather than after any one
// use: the flat/LL tier passes an LSA<->GIN threshold override, while the ring
// tier passes its pipeline depth (nChunks). The requested grid must be <= the
// lsaBarrier count registered in BroadcastGetDevCommRequirements (sized to
// max(deviceCtaCount, ring CTAs)); the kernels index devComm.lsaBarrier by
// blockIdx.x, so over-launching would corrupt/hang.
template <typename F>
testResult_t testLaunchDeviceKernelThresholdCtas(F kernel, void* sendbuff, size_t sendoffset, void* recvbuff, size_t recvoffset, size_t count, ncclDataType_t type, ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, size_t kernelArg, int gridCtas) {
  if (kernel == nullptr) return testNotImplemented;
  ncclDevComm* devComm = (ncclDevComm*)comm;
  ncclWindow_t sendwin = (ncclWindow_t)sendbuff;
  ncclWindow_t recvwin = (ncclWindow_t)recvbuff;
  if (gridCtas < 1) gridCtas = 1;
  kernel<<<gridCtas, 512, 0, stream>>>(sendwin, sendoffset, recvwin, recvoffset, count, root, *devComm, kernelArg);
  return testSuccess;
}

// Variant that also forwards an LL (low-latency, packed data+flag) handle as the
// last kernel argument. Used by the Broadcast GIN kernel for its tiny-message LL
// fast path; the handle is a small POD ({bufHandle, nSlots}) assigned during
// ncclDevCommCreate.
template <typename F>
testResult_t testLaunchDeviceKernelThresholdLL(F kernel, void* sendbuff, size_t sendoffset, void* recvbuff, size_t recvoffset, size_t count, ncclDataType_t type, ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, size_t sdmaThresholdOverride, ncclLLA2AHandle llHandle, size_t llMaxBytes, int gridCtas) {
  if (kernel == nullptr) return testNotImplemented;
  ncclDevComm* devComm = (ncclDevComm*)comm;
  ncclWindow_t sendwin = (ncclWindow_t)sendbuff;
  ncclWindow_t recvwin = (ncclWindow_t)recvbuff;
  if (gridCtas < 1) gridCtas = 1;
  kernel<<<gridCtas, 512, 0, stream>>>(sendwin, sendoffset, recvwin, recvoffset, count, root, *devComm, sdmaThresholdOverride, llHandle, llMaxBytes);
  return testSuccess;
}

// Like common.h's testLaunchDeviceKernel but the caller picks the grid (CTA count).
template <typename F>
testResult_t testLaunchDeviceKernelCtas(F kernel, void* sendbuff, size_t sendoffset, void* recvbuff, size_t recvoffset, size_t count, ncclDataType_t type, ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, int gridCtas) {
  if (kernel == nullptr) return testNotImplemented;
  ncclDevComm* devComm = (ncclDevComm*)comm;
  ncclWindow_t sendwin = (ncclWindow_t)sendbuff;
  ncclWindow_t recvwin = (ncclWindow_t)recvbuff;
  if (gridCtas < 1) gridCtas = 1;
  kernel<<<gridCtas, 512, 0, stream>>>(sendwin, sendoffset, recvwin, recvoffset, count, root, *devComm);
  return testSuccess;
}
#endif  // ENABLE_DEVICE_API && >= 2.28.0

// Set RCCL_TESTS_ALLGATHERV_ENABLE=1 to run grouped-broadcast (AllGatherV fusion) mode
static int broadcast_grouped = [] {
  const char* s = getenv("RCCL_TESTS_ALLGATHERV_ENABLE");
  return s != nullptr && s[0] == '1';
}();

void BroadcastGetCollByteCount(size_t *sendcount, size_t *recvcount, size_t *paramcount, size_t *sendInplaceOffset, size_t *recvInplaceOffset, size_t count, size_t eltSize, int nranks) {
  if (broadcast_grouped) {
    if (count < (size_t)nranks) {
      *sendcount = *recvcount = *paramcount = *sendInplaceOffset = *recvInplaceOffset = 0;
      return;
    }
    size_t chunkElems = (count / nranks) & -(16 / eltSize);
    if (chunkElems == 0) {
      *sendcount = *recvcount = *paramcount = *sendInplaceOffset = *recvInplaceOffset = 0;
      return;
    }
    *sendcount  = chunkElems;
    *recvcount  = chunkElems * nranks;
    *paramcount = chunkElems;
    *sendInplaceOffset = chunkElems;
    *recvInplaceOffset = 0;
  } else {
    *sendcount = count;
    *recvcount = count;
    *sendInplaceOffset = 0;
    *recvInplaceOffset = 0;
    *paramcount = *sendcount;
  }
}

testResult_t BroadcastInitData(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int rep, int in_place) {
  if (broadcast_grouped) {
    size_t chunkElems = args->sendBytes / wordSize(type);
    int nranks = args->nProcs * args->nThreads * args->nGpus;
    for (int i = 0; i < args->nGpus; i++) {
      CUDACHECK(cudaSetDevice(args->gpus[i]));
      int rank = (args->proc * args->nThreads + args->thread) * args->nGpus + i;
      CUDACHECK(cudaMemset(args->recvbuffs[i], 0, args->expectedBytes));
      void* data = in_place ? ((char*)args->recvbuffs[i]) + rank * args->sendBytes : args->sendbuffs[i];
      TESTCHECK(InitData(data, chunkElems, 0, type, ncclSum, rank + 1, 1, 0));
      for (int k = 0; k < nranks; k++) {
        char* slot = (char*)args->expected[i] + (size_t)k * chunkElems * wordSize(type);
        TESTCHECK(InitData(slot, chunkElems, 0, type, ncclSum, k + 1, 1, 0));
      }
      CUDACHECK(cudaDeviceSynchronize());
    }
    return testSuccess;
  }

  size_t sendcount = args->sendBytes / wordSize(type);
  size_t recvcount = args->expectedBytes / wordSize(type);

  for (int i=0; i<args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    int rank = ((args->proc*args->nThreads + args->thread)*args->nGpus + i);
    CUDACHECK(cudaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    void* data = in_place ? args->recvbuffs[i] : args->sendbuffs[i];
    if (rank == root) TESTCHECK(InitData(data, sendcount, 0, type, ncclSum, rep, 1, 0));
    TESTCHECK(InitData(args->expected[i], recvcount, 0, type, ncclSum, rep, 1, 0));
    CUDACHECK(cudaDeviceSynchronize());
  }
  return testSuccess;
}

testResult_t  BroadcastGetAlgoProtoChannels(ncclComm_t comm, size_t count, ncclDataType_t type, int* algo, int* proto, int* nchannels) {
  if(rcclTestsGetAlgoInfo == NULL) return testInternalError;
  NCCLCHECK(rcclTestsGetAlgoInfo(comm, ncclFuncBroadcast , count, type , 0, 0, 1, algo, proto, nchannels));
  return testSuccess;
}

extern int nGpus;
extern int agg_iters;

testResult_t  BroadcastGetCollImplInfo(ncclComm_t comm, size_t count, ncclDataType_t type, ncclRedOp_t op,
    const void* sendbuff, void* recvbuff, int graphCapturing, int* algo, int* proto, int* nchannels) {
  if(rcclTestsGetCollImplInfo == NULL) return testInternalError;
  // Grouped broadcasts (AllGatherV mode, -g > 1, -m > 1) always enqueue; let the caller fall back to the enqueue reporter.
  if (broadcast_grouped || nGpus > 1 || agg_iters > 1) return testNotImplemented;
  NCCLCHECK(rcclTestsGetCollImplInfo(comm, ncclFuncBroadcast, count, type, op, sendbuff, recvbuff, graphCapturing, algo, proto, nchannels));
  return testSuccess;
}

void BroadcastGetBw(size_t count, size_t typesize, double sec, double* algBw, double* busBw, int nranks) {
  if (broadcast_grouped) {
    double baseBw = (double)(count * nranks * typesize) / 1.0E9 / sec;
    *algBw = baseBw;
    double factor = (double)(nranks - 1) / (double)nranks;
    *busBw = baseBw * factor;
  } else {
    double baseBw = (double)(count * typesize) / 1.0E9 / sec;
    *algBw = baseBw;
    double factor = 1;
    *busBw = baseBw * factor;
  }
}

// CTA (stripe) count for the GIN ring broadcast kernels. The ring picks its own
// count (its throughput is CTA-bound -- it needs enough CTAs to saturate all xGMI
// links; measured on 8x MI355X @2 GiB: 32 CTAs = 238 GB/s, 64 = 345, 128 = 350;
// SAG does not scale this way). This count is DECOUPLED from -V/deviceCtaCount:
// -V defaults to 16 (tuned for every OTHER collective, several of which regress
// with more CTAs -- e.g. Reduce), so clamping the ring to -V would have starved
// it (16 CTAs ~= 140 GB/s). Instead the ring always self-selects 128 (or the
// NCCL_GIN_ANVIL_BCAST_RING_CTAS override), so the promoted 350 GB/s holds under
// the bare default AND under the gate/board's -V 32. Only power-of-2 counts avoid
// a wave-quantization cliff (non-pow2 like 96 collapse to ~140 GB/s), so the
// result is rounded DOWN to a power of 2 in [1,128]. Read identically here and in
// BroadcastGetDevCommRequirements, which allocates max(deviceCtaCount, this) LSA
// barriers so the launched grid never exceeds the allocated lsaBarrier count
// (kernels index devComm.lsaBarrier by blockIdx.x, so over-launching would
// corrupt/hang).
static inline int bcastRingCtasUncached() {
  int pref = 128;
  const char* e = getenv("NCCL_GIN_ANVIL_BCAST_RING_CTAS");
  // Base 10 and a full-string check, matching BroadcastParseCtasEnv: the old
  // strtol(e, nullptr, 0) accepted "64foo" as 64 and read "010" as octal 8.
  if (e != nullptr && e[0] != '\0' && e[0] != '-') {
    char* end = nullptr;
    long p = strtol(e, &end, 10);
    // Clamp in long before narrowing to int: huge values wrap to small positives
    // (e.g. 4294967296 -> 0 -> floored to 1) instead of hitting the 128 hard cap.
    if (end != e && *end == '\0' && p >= 1) {
      if (p > 128) p = 128;
      pref = (int)p;
    }
  }
  int v = pref;                           // ring's own count, independent of -V
  if (v < 1) v = 1;
  if (v > 128) v = 128;                   // hard cap (barrier resource / tested range)
  int p2 = 1;
  while ((p2 << 1) <= v) p2 <<= 1;        // largest power of 2 <= v
  return p2;
}

// Cached: BroadcastGetDevCommRequirements uses this to size lsaBarrierCount and
// BroadcastRunColl uses it to pick the launched grid. Re-reading getenv at each
// call site made those two independent reads of a mutable environment, and the
// comment above is explicit that a grid larger than the barrier pool corrupts or
// hangs. One function-local static (thread-safe initialization since C++11) makes
// the launched grid provably the same value the pool was sized from.
static inline int bcastRingCtas() {
  static const int v = bcastRingCtasUncached();
  return v;
}

// Parse NCCL_GIN_ANVIL_BCAST_CTAS (diagnostic pin) into a size_t, returning the
// "unset" sentinel when absent/empty/unparseable so bcastHybridCtas()/bcastSagCtas()
// fall back to the size-adaptive ladder.
static inline size_t BroadcastParseCtasEnv() {
  const char* e = getenv("NCCL_GIN_ANVIL_BCAST_CTAS");
  // strtoull() wraps a leading '-' into a huge unsigned value, and stops at the
  // first non-digit without complaining, so "-1" and "8foo" would both pin a
  // nonsense CTA count. Reject both, plus a literal value colliding with the
  // sentinel. Mirrors gin_sdma_allgather::parseAllGatherCtasEnv().
  if (e == nullptr || e[0] == '\0' || e[0] == '-') return gin_sdma::kBroadcastCtasUnset;
  char* end = nullptr;
  unsigned long long v = strtoull(e, &end, 10);
  if (end == e || *end != '\0') return gin_sdma::kBroadcastCtasUnset;
  if ((size_t)v == gin_sdma::kBroadcastCtasUnset) return gin_sdma::kBroadcastCtasUnset;
  return (size_t)v;
}

#ifdef BC_HAVE_FLOW
static_assert(gin_sdma::kBroadcastFlowFifoSlots == ncclFlowFifoSlots, "Flow FIFO slot count drifted");
#endif

// Flow-ring cutover, NCCL_GIN_ANVIL_BCAST_FLOW_MIN_BYTES; unset or 0 keeps the
// tier off and its FIFO unprovisioned. Read by the requirements and the dispatch.
static inline size_t BroadcastResolveFlowMin() {
  static const size_t v = testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_FLOW_MIN_BYTES");
  return v;
}

// The cutover as the dispatch sees it: off unless this thread's requirements
// provisioned the FIFO, which the older requirements ABI and installs without the
// Flow API never do.
static inline size_t BroadcastResolveFlowMinProvisioned() {
#ifdef BC_HAVE_FLOW
  if (g_bcastFlowCtas > 0) return BroadcastResolveFlowMin();
#endif
  return gin_sdma::kThresholdUnset;
}

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0)
testResult_t BroadcastGetDevCommRequirements(int deviceImpl, ncclDevCommRequirements* reqs, ncclComm_t comm) {
  if (!reqs || !comm) return testInternalError;

  ncclCommProperties_t commProperties = NCCL_COMM_PROPERTIES_INITIALIZER;
  if (ncclCommQueryProperties(comm, &commProperties) != ncclSuccess) {
    return testNcclError;
  }

  switch(deviceImpl) {
    case 3: { // GinHybridBroadcastKernel: LSA direct (small) + root GIN puts (large)
      if (commProperties.ginType == NCCL_GIN_TYPE_NONE) {
        fprintf(stderr, "This test requires GIN support, but GIN support is not enabled for this communicator.\n");
        return testInternalError;
      }
#ifdef NCCL_GIN_BACKEND_MASK_ALL
      TESTCHECK(testCheckGinBackendCompiled(commProperties.ginType));
#endif
      // Barriers must cover BOTH the size-adaptive hybrid/SAG grids (pool =
      // max(-V, ladder peak)) and the ring's own (larger) CTA count.
      {
        int barCtas = gin_sdma::bcastPoolCtas(deviceCtaCount, bcastRingCtas());
        reqs->barrierCount = barCtas;
        reqs->lsaBarrierCount = barCtas;
      }
      // >=2 so the scatter+allgather large tier can use two independent
      // signal indices (scatter=0, gather=1); the flat/LSA paths use only 0.
      reqs->ginSignalCount = gin_sdma::bcastSignalCount(deviceCtaCount);
      // LL scratch for the tiny-message fast path (single CTA => nBlocks=1),
      // on by default up to BROADCAST_LL_DEFAULT_MAX_BYTES, tunable via
      // NCCL_GIN_ANVIL_BCAST_LL_MAX_BYTES (bytes; 0 = disable). Broadcast carries
      // a single message (only the root sends), so a receiver needs just cap/8
      // u64 slots -- unlike AllGather/AllToAll which need nRanks*cap/8.
      {
        g_bcastLLMaxBytes = gin_sdma::resolveLLCap(
            testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_LL_MAX_BYTES"),
            gin_sdma::kBroadcastLLDefaultMaxBytes, gin_sdma::kBroadcastLLMaxBytes);
        if (g_bcastLLMaxBytes > 0) {
          int llMaxElts = (int)(g_bcastLLMaxBytes / 8);
          int nSlots = ncclLLA2ACalcSlots(llMaxElts, /*maxEltSize=*/8);
          ncclLLA2ACreateRequirement(/*nBlocks=*/1, nSlots, &g_bcastLLHandle, &g_bcastLLReq);
          g_bcastLLReq.next = reqs->resourceRequirementsList;
          reqs->resourceRequirementsList = &g_bcastLLReq;
        }
      }
#ifdef BC_HAVE_FLOW
      g_bcastFlowCtas = 0;
      if (gin_sdma::bcastFlowProvision(BroadcastResolveFlowMin(), commProperties.nRanks, commProperties.nLsaTeams)) {
        g_bcastFlowCtas = gin_sdma::bcastFlowCtas(testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_FLOW_CTAS"));
        g_bcastFlowChunkBytes =
            gin_sdma::bcastFlowChunkBytes(testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_FLOW_CHUNK_BYTES"));
        g_bcastFlowFifoReq = {};
        g_bcastFlowFifoReq.bufferSize = (size_t)g_bcastFlowCtas * ncclFlowFifoSlots * g_bcastFlowChunkBytes;
        g_bcastFlowFifoReq.bufferAlign = 128;
        g_bcastFlowFifoReq.outBufferHandle = &g_bcastFlowFifo;
        g_bcastFlowFifoReq.next = reqs->resourceRequirementsList;
        reqs->resourceRequirementsList = &g_bcastFlowFifoReq;
        g_bcastFlowStateReq = {};
        g_bcastFlowStateReq.bufferSize = (size_t)g_bcastFlowCtas * sizeof(ncclFlowConnState);
        g_bcastFlowStateReq.bufferAlign = alignof(ncclFlowConnState);
        g_bcastFlowStateReq.outBufferHandle = &g_bcastFlowState;
        g_bcastFlowStateReq.next = reqs->resourceRequirementsList;
        reqs->resourceRequirementsList = &g_bcastFlowStateReq;
      }
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,7)
      reqs->ginConnectionType = NCCL_GIN_CONNECTION_FULL;
#else
      reqs->ginForceEnable = true;
#endif
      return testSuccess;
    }
    default:
      return testNotImplemented;
  }
}
#elif defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
bool BroadcastGetDevCommRequirements(int deviceImpl, ncclDevCommRequirements* reqs) {
  if (!reqs) return false;
  memset(reqs, 0, sizeof(*reqs));

  switch(deviceImpl) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
    case 3: { // GinHybridBroadcastKernel: LSA direct (small) + root GIN puts (large)
      // Cover hybrid/SAG size-adaptive grids and the ring's own larger CTA count.
      int barCtas = gin_sdma::bcastPoolCtas(deviceCtaCount, bcastRingCtas());
      reqs->barrierCount = barCtas;
      reqs->lsaBarrierCount = barCtas;
      // >=2 for the scatter+allgather large tier's two signal indices.
      reqs->ginSignalCount = gin_sdma::bcastSignalCount(deviceCtaCount);
      // No LL resource is provisioned on this older two-argument requirements
      // ABI, unlike the >=2.29 arm above. The LL branch still compiles here
      // (BC_HAVE_LL follows from ENABLE_DEVICE_API && >=2.28), but
      // g_bcastLLHandle.nSlots stays 0, so bcastLLEligible is false and every
      // message takes the LSA/GIN tiers. Wiring LL up on 2.28.x needs a build of
      // that line to validate against, which this work has not been tested on.
      return true;
    }
#endif
    default:
      return false;
  }
}
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
__device__ size_t BroadcastGetSdmaThreshold(struct ncclDevComm const& devComm) {
// nccl_device.h delivers the Anvil SDMA context type transitively through
// gin_device_api.h only when NCCL_GIN_ANVIL_SDMA_ENABLE self-detects the backend
// (a non-GIN install ships no anvil_sdma headers), so read it only when enabled.
#if NCCL_GIN_ANVIL_SDMA_ENABLE
  using nccl::utility::loadConst;
  if (devComm.ginConnectionCount == 0 || devComm.ginHandles[0] == nullptr) {
    return NCCL_GIN_ANVIL_SDMA_THRESHOLD_DEFAULT;
  }
  ncclGinAnvilSdmaGPUContext* rsCtx =
      (ncclGinAnvilSdmaGPUContext*)devComm.ginHandles[0];
  if (rsCtx == nullptr ||
      loadConst(&rsCtx->layoutMagic) != NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC) {
    return NCCL_GIN_ANVIL_SDMA_THRESHOLD_DEFAULT;
  }
  return loadConst(&rsCtx->sdmaThreshold);
#else
  // No Anvil SDMA backend installed: no GIN context to read, so fall back to the
  // anvil-free default from the shared tier policy.
  (void)devComm;
  return gin_sdma::kBroadcastSdmaThresholdDefault;
#endif
}

// Local send->recv copy on the root (out-of-place). Uses 16-byte vector stores
// when both buffers and the byte count are 16-byte aligned, else scalar.
template <typename T>
__device__ void BroadcastLocalCopy(T* dst, const T* src, size_t count, int tid, int nthreads) {
  const size_t bytes = count * sizeof(T);
  const uintptr_t da = (uintptr_t)dst;
  const uintptr_t sa = (uintptr_t)src;
  if ((bytes % sizeof(uint4)) == 0 && (da % sizeof(uint4)) == 0 && (sa % sizeof(uint4)) == 0) {
    uint4* d4 = (uint4*)dst;
    const uint4* s4 = (const uint4*)src;
    const size_t n4 = bytes / sizeof(uint4);
    for (size_t i = tid; i < n4; i += nthreads) d4[i] = s4[i];
  } else {
    for (size_t i = tid; i < count; i += nthreads) dst[i] = src[i];
  }
}

// Streaming peer copy: like BroadcastLocalCopy but the DESTINATION stores use
// nontemporal system-scope 128-bit writes (__builtin_amdgcn_global_store_b128 with
// RCCL_SYSTEM_SYNCSCOPE) instead of cached uint4 stores. This is the store path the
// LL A2A primitive and the host ring use to push xGMI writes at full rate without
// polluting cache; the source read stays a normal (cached) load since it is local.
// Falls back to BroadcastLocalCopy when the b128 builtin or 16B alignment is absent.
template <typename T>
__device__ void BroadcastPeerCopyStream(T* dst, const T* src, size_t count, int tid, int nthreads) {
#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS
  const size_t bytes = count * sizeof(T);
  const uintptr_t da = (uintptr_t)dst;
  const uintptr_t sa = (uintptr_t)src;
  if ((bytes % sizeof(uint4)) == 0 && (da % sizeof(uint4)) == 0 && (sa % sizeof(uint4)) == 0) {
    const uint4* s4 = (const uint4*)src;
    uint4* d4 = (uint4*)dst;
    const size_t n4 = bytes / sizeof(uint4);
    for (size_t i = tid; i < n4; i += nthreads) {
      union { uint4 u; v4u v; } cv;
      cv.u = s4[i];
      __builtin_amdgcn_global_store_b128((v4u_gptr)(d4 + i), cv.v, RCCL_SYSTEM_SYNCSCOPE);
    }
    return;
  }
#endif
  BroadcastLocalCopy<T>(dst, src, count, tid, nthreads);
}

// Root reads one send slice and writes the same recv offset on every LSA peer
// (including itself, which also covers the out-of-place self copy).
template <typename T>
__device__ void BroadcastLsaDirect(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int nRanks, int tid, int nthreads) {
  T* src = (T*)ncclGetLocalPointer(sendwin, sendoffset);
  for (size_t i = tid; i < count; i += nthreads) {
    T value = src[i];
    for (int lp = 0; lp < nRanks; lp++) {
      T* dst = (T*)ncclGetLsaPointer(recvwin, recvoffset, lp);
      dst[i] = value;
    }
  }
}

// LL (low-latency) Broadcast for tiny messages, single CTA. Only the root has
// the payload, so only the root bcast()s its message (as 8-byte units) into the
// epoch-tagged LL scratch of every peer; every rank (root included) then polls
// the message out of its OWN scratch into its local recvbuff. The recv's epoch
// tag replaces the exit barrier (a non-root knows the payload arrived when the
// tag matches), and cross-rank traffic stays in the LL scratch (each rank writes
// only its own recvbuff), so this is immune to the initData recvbuff-memset race.
//
// Why an ENTRY barrier is still required (unlike AllGather LL, which needs none).
// The LL session double-buffers by epoch parity ((epoch&1)*nSlots), so it only
// tolerates a <2-epoch skew between writer and reader. In AllGather every rank
// both sends and receives, so the mutual recv self-throttles all ranks to within
// one epoch. Broadcast has no such backpressure: only the root writes, so across
// the perf loop's back-to-back kernel launches a fast root can run >=2 epochs
// ahead of a lagging non-root and overwrite a slot region that rank is still
// polling with a newer tag -> the reader's tag never matches -> deadlock
// (reproduced on MI355 as a hang). The entry LSA barrier bounds the skew to <1
// epoch, making the double-buffer safe; the exit barrier stays removed.
__device__ void BroadcastLLImpl(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset,
                                size_t chunkU64, int root, struct ncclDevComm const& devComm, ncclTeam lsa,
                                ncclLLA2AHandle llHandle) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  uint64_t* dst = (uint64_t*)ncclGetLocalPointer(recvwin, recvoffset);

  // Entry barrier: bounds root-vs-laggard epoch skew (see note above).
  ncclLsaBarrierSession<ncclCoopCta> lsaBar { ncclCoopCta(), devComm, lsa, devComm.lsaBarrier, /*block=*/0 };
  lsaBar.sync(ncclCoopCta(), cuda::memory_order_relaxed);

  ncclLLA2ASession<ncclCoopCta> ll { ncclCoopCta(), devComm, lsa, llHandle, /*block=*/0,
                                     /*maxElts=*/(int)chunkU64 };

  // Root broadcasts its message into every peer's scratch slot [0..chunkU64).
  // NB: ll.bcast() already fans out to all N peers per call with an 8-way
  // unrolled, register-reusing store loop, so it is more efficient than an
  // explicit per-(peer,slot) send flatten across the LL range (measured: the
  // flatten helps only <=512 B but regresses 1-2 KiB by 20-40%). Unlike Scatter
  // (which had a genuinely serial explicit-send loop), keep bcast() here.
  if (devComm.rank == root) {
    const uint64_t* src = (const uint64_t*)ncclGetLocalPointer(sendwin, sendoffset);
    for (size_t j = tid; j < chunkU64; j += nthreads) {
      ll.bcast((int)j, src[j]);
    }
  }
  // Every rank (root included) gathers the message out of its own scratch.
  for (size_t j = tid; j < chunkU64; j += nthreads) {
    dst[j] = ll.recv<uint64_t>((int)j);
  }
  ll.endEpoch(ncclCoopCta());
}

// Single-node hybrid Broadcast (-D 3): flat / star fan-out from root.
//   msgBytes <= LL cap (opt-in):  LL packed data+flag, single CTA (tiny, no barrier).
//   msgBytes <= sdmaThreshold:    root writes every peer's recvbuff via LSA.
//   msgBytes >  sdmaThreshold:    root issues one GIN put per non-self peer
//                                 (Anvil picks IPC or SDMA by size).
// Non-root ranks only participate in the entry/exit barriers (LSA path).
//
// sdmaThresholdOverride lets the Broadcast-specific env var
// NCCL_GIN_ANVIL_SDMA_THRESHOLD_BROADCAST tune this LSA<->GIN cutover
// independently. The host always resolves it to a concrete value before launch
// (testResolveSdmaThreshold falls back to NCCL_GIN_ANVIL_SDMA_THRESHOLD and then
// to kBroadcastSdmaThresholdDefault), so the TEST_SDMA_THRESHOLD_UNSET arm below
// is unreachable from this caller; it is kept only so the kernel stays callable
// with the sentinel, matching AllGather.
//
// The LL tier is on by default up to BROADCAST_LL_DEFAULT_MAX_BYTES (disable with
// NCCL_GIN_ANVIL_BCAST_LL_MAX_BYTES=0, which leaves llHandle.nSlots==0).
template <typename T>
__global__ void GinHybridBroadcastKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm devComm, size_t sdmaThresholdOverride, ncclLLA2AHandle llHandle, size_t llMaxBytes) {
  const size_t msgBytes = count * sizeof(T);
  const size_t sdmaThreshold = (sdmaThresholdOverride != TEST_SDMA_THRESHOLD_UNSET)
                                   ? sdmaThresholdOverride
                                   : BroadcastGetSdmaThreshold(devComm);
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  const int nthreads = blockDim.x * gridDim.x;

  // Switch on the shared tier function rather than re-deriving the ladder here,
  // so the decision the host unit tests assert is literally the one that runs.
  // llMaxBytes is the env-RESOLVED cap the host used to size the slot pool and to
  // pick this grid, not gin_sdma::kBroadcastLLMaxBytes (the 64 KiB compile
  // ceiling). Passing the resolved value keeps both sides on the same bound: the
  // two used to agree only because bcastLLEligible's second test (msgBytes/8 <=
  // nSlots) re-imposed the cap via the slot count, so any future rounding-up in
  // ncclLLA2ACalcSlots would have let the device take LL above a cap the host had
  // already sized the grid for LSA against.
  const gin_sdma::BcastTier tier =
      gin_sdma::bcastKernelTier(msgBytes, sdmaThreshold, llHandle.nSlots, llMaxBytes);

  if (tier != gin_sdma::BcastTier::Flat) {
    ncclTeam lsa = ncclTeamLsa(devComm);

    // Tiny messages: LL packed data+flag path (single CTA), barrier-free and
    // memset-race-immune. Used when LL is configured (nSlots>0), the message is
    // 8-byte aligned, and it fits the pre-sized slot count.
    if (tier == gin_sdma::BcastTier::LL) {
      if (blockIdx.x != 0) return;  // single CTA
      const size_t chunkU64 = msgBytes / 8;
      BroadcastLLImpl(sendwin, sendoffset, recvwin, recvoffset, chunkU64, root, devComm, lsa, llHandle);
      return;
    }

    ncclLsaBarrierSession<ncclCoopCta> lsaBar { ncclCoopCta(), devComm, lsa, devComm.lsaBarrier, blockIdx.x };
    lsaBar.sync(ncclCoopCta(), cuda::memory_order_relaxed);
    if (devComm.rank == root) {
      BroadcastLsaDirect<T>(sendwin, sendoffset, recvwin, recvoffset, count, lsa.nRanks, tid, nthreads);
    }
    lsaBar.sync(ncclCoopCta(), cuda::memory_order_release);
    return;
  }

  const int ginContext = 0;
  const unsigned int signalIndex = 0;
  // Only block 0 communicates (commCta below), one thread per peer QP
  // (single-owner), so THREAD mode drops the SQ lock.
  ncclGin gin { devComm, ginContext, ginResourceSharingModeDev() };

  // All GIN traffic on this path is confined to block 0, and so are the signal
  // read and wait that bracket it. `bar` synchronizes same-index blocks across
  // ranks, so it orders block n against block n of every peer and nothing else.
  // With the read on every CTA, a non-root's block n could sample the signal
  // AFTER the root's block 0 had already landed its put -- block 0 and block n
  // share no barrier edge -- and would then wait for base+2, which nobody posts.
  // Keeping the read, the puts and the wait all on block 0 puts them on the one
  // edge that does order them. Other CTAs still run the grid-strided local copy.
  const bool commCta = (blockIdx.x == 0);

  // The put's SignalInc is a *remote* action: each put increments the receiving
  // peer's signal (confirmed vs AllGather/AlltoAll, where a rank receives N puts
  // and waits base+N). So the root -- which receives no puts -- must not wait on
  // its own signal; instead every non-root receives exactly one put and waits
  // base+1. flush() alone does not guarantee remote data has settled, so this
  // receiver-side waitSignal is what makes the payload visible on non-roots.
  const uint64_t signalValue = commCta ? gin.readSignal(signalIndex) : 0;

  // Entry barrier: every rank's recv buffer quiescent before root starts writing.
  // Block 0 only: the remote puts and their receiver-side wait are block 0's, so
  // block 0 carries the one cross-rank edge the puts need; CTAs 1..N only do the
  // root's LOCAL self-copy, which needs no cross-rank order. Confining it to block
  // 0 keeps the world barrier single-poster on qps[peer] for THREAD mode (the
  // barrier signals/flushes those QPs too). Symmetric across ranks, so no hang.
  if (commCta) {
    ncclBarrierSession<ncclCoopCta> bar { ncclCoopCta(), ncclTeamTagWorld(), gin, 0 };
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }

  if (devComm.rank == root) {
    // Out-of-place self copy (no-op when in-place: local src == local dst).
    T* lsrc = (T*)ncclGetLocalPointer(sendwin, sendoffset);
    T* ldst = (T*)ncclGetLocalPointer(recvwin, recvoffset);
    if (lsrc != ldst) {
      BroadcastLocalCopy<T>(ldst, lsrc, count, tid, nthreads);
    }

    // Flat fan-out: one put per non-self peer; skip self. The backend segments
    // large messages internally (<=128 MiB copies, signal on the final one).
    // Strided by blockDim.x rather than grid-wide, so block 0 covers every rank
    // even where nRanks exceeds one block's width.
    if (commCta) {
      for (int r = threadIdx.x; r < devComm.nRanks; r += blockDim.x) {
        if (r == root) continue;
        gin.put(ncclTeamWorld(devComm), r,
            recvwin, recvoffset,
            sendwin, sendoffset,
            msgBytes, TEST_GIN_WEAK_SIGNAL_INC(signalIndex));
      }

      // flush(): all source buffers safe to reuse once the puts are pushed.
      gin.flush(ncclCoopCta());
    }
  } else if (commCta) {
    // Each non-root receives exactly one put from root; wait for it to settle.
    gin.waitSignal(ncclCoopCta(), signalIndex, signalValue + 1);
  }
}

// Large-message Broadcast via scatter + in-place allgather (van de Geijn).
//
// The flat fan-out (GinHybridBroadcastKernel large path) is latency-optimal
// (1 hop) but its bandwidth is capped by *root egress*: the root alone pushes
// N-1 full copies of the message, so busBw = B_root_egress / N (measured
// ~60 GB/s @128 MiB on 8x MI355X). This kernel breaks that ceiling by making
// every rank forward data, the same way the AllGather GIN path reaches
// ~388 GB/s:
//
//   Phase 1 (scatter): the root sends chunk r (= the r-th M/N slice) to rank r,
//     so only M total bytes leave the root instead of (N-1)*M. Each non-root
//     receives exactly one scatter put (signal 0) and waits base0+1; the root
//     copies its own slice locally (its slot is never written by the allgather).
//   Phase 2 (allgather): every rank puts its own slice into every peer's
//     matching slot, so egress is distributed across all N ranks. Each rank
//     receives exactly N-1 puts (signal 1) and waits base1+(N-1).
//
// Two distinct signal indices (scatter=0, gather=1) keep the per-phase completion
// counts from interleaving, so NO inter-phase barrier is needed: a non-root only
// begins forwarding after its waitSignal(0) (a CTA-wide op that also makes the
// scatter data visible), and the root reads its own slice from the stable
// sendwin (not the just-written recvwin), so its local copy needs no ordering
// vs its allgather puts. Only the entry barrier is kept (recvbuff quiescent
// before the root writes -- initData memset race, as in the flat path).
//
// Host-gated to large messages (NCCL_GIN_ANVIL_BCAST_SCATTER_AG_MIN_BYTES,
// default 2 MiB) with count >= nRanks, where the egress ceiling dominates the
// extra round + scatter setup. Requires ginSignalCount >= 2 (set in
// BroadcastGetDevCommRequirements case 3).
template <typename T>
__global__ void GinScatterAllgatherBroadcastKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm devComm) {
  const int N = devComm.nRanks;
  const int rank = devComm.rank;
  // Even split with the remainder folded into the last rank's slice (shared with
  // the host unit tests via gin_sdma::sagChunk). Host guarantees count >= N.
  const size_t baseCount = count / (size_t)N;
  const gin_sdma::Chunk myChunk = gin_sdma::sagChunk(count, N, rank);
  const size_t myCount = myChunk.count;
  const size_t myByteOff = myChunk.eltOffset * sizeof(T);
  const size_t myBytes = myCount * sizeof(T);

  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  const int nthreads = blockDim.x * gridDim.x;

  // Only block 0 communicates (commCta below), one thread per peer QP in both
  // phases (single-owner), so THREAD mode drops the SQ lock.
  ncclGin gin { devComm, /*context=*/0, ginResourceSharingModeDev() };
  const unsigned int sigScatter = 0;
  const unsigned int sigGather = 1;

  // Both phases put over ranks rather than over elements, so all GIN traffic
  // here is block 0's, and both signal reads and both waits stay with it. `bar`
  // only orders block n against block n of each peer, so a read on any other CTA
  // could sample a signal an incoming put had already advanced and then wait for
  // a value nobody posts. See the matching note in GinHybridBroadcastKernel.
  const bool commCta = (blockIdx.x == 0);
  const uint64_t baseScatter = commCta ? gin.readSignal(sigScatter) : 0;
  const uint64_t baseGather = commCta ? gin.readSignal(sigGather) : 0;

  // Entry barrier: every rank's recvbuff quiescent before the root scatters.
  // Block 0 only: all GIN (scatter/allgather puts, their waits) is block 0's, so
  // block 0 carries the cross-rank edge; CTAs 1..N only do the root's LOCAL slice
  // self-copy, which needs no cross-rank order. Confining it keeps the world
  // barrier single-poster on qps[peer] for THREAD mode. Symmetric, so no hang.
  if (commCta) {
    ncclBarrierSession<ncclCoopCta> bar { ncclCoopCta(), ncclTeamTagWorld(), gin, 0 };
    bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  }

  // --- Phase 1: scatter chunk r -> rank r (root only) ---
  if (rank == root) {
    // The root's own slot is never written by the allgather (peers only forward
    // their own slice), so fill it locally from the source. Independent of the
    // allgather puts below (which read the root slice from sendwin), so no
    // intra-CTA ordering is required. No-op when in-place (local src == dst).
    T* lsrc = (T*)ncclGetLocalPointer(sendwin, sendoffset);
    T* ldst = (T*)ncclGetLocalPointer(recvwin, recvoffset);
    if (lsrc != ldst) {
      const size_t myElt = (size_t)rank * baseCount;
      BroadcastLocalCopy<T>(ldst + myElt, lsrc + myElt, myCount, tid, nthreads);
    }
    if (commCta) {
      for (int r = threadIdx.x; r < N; r += blockDim.x) {
        if (r == root) continue;
        const gin_sdma::Chunk rChunk = gin_sdma::sagChunk(count, N, r);
        const size_t rOff = rChunk.eltOffset * sizeof(T);
        // Backend segments large copies internally (<=128 MiB, 30-bit-safe).
        gin.put(ncclTeamWorld(devComm), r,
            recvwin, recvoffset + rOff,
            sendwin, sendoffset + rOff,
            rChunk.count * sizeof(T), TEST_GIN_WEAK_SIGNAL_INC(sigScatter));
      }
    }
    // No intermediate flush: the scatter and allgather sources are both the
    // read-only sendwin, so there is no source-reuse hazard, and completion is
    // signal-based. Skipping it lets the scatter and allgather puts pipeline;
    // the single flush at the end drains all dirty queues.
  } else if (commCta) {
    // Wait (CTA-wide) for my scatter slice before I forward it in the allgather.
    // Only block 0 forwards, so only block 0 needs the scatter data visible.
    gin.waitSignal(ncclCoopCta(), sigScatter, baseScatter + 1);
  }

  // --- Phase 2: in-place allgather of the N slices ---
  // My slice source: the root reads its stable sendwin (avoids a local-copy vs
  // put ordering hazard); non-roots read the scatter result in their recvwin
  // (made visible by the waitSignal above).
  ncclWindow_t myWin = (rank == root) ? sendwin : recvwin;
  const size_t myWinOff = (rank == root) ? (sendoffset + myByteOff) : (recvoffset + myByteOff);
  if (commCta) {
    for (int r = threadIdx.x; r < N; r += blockDim.x) {
      if (r == rank) continue;
      // Backend segments large copies internally (<=128 MiB, 30-bit-safe).
      gin.put(ncclTeamWorld(devComm), r,
          recvwin, recvoffset + myByteOff,
          myWin, myWinOff,
          myBytes, TEST_GIN_WEAK_SIGNAL_INC(sigGather));
    }
    // Every rank (root included) receives exactly N-1 allgather puts. Block 0
    // issued them all, so it is also the only CTA with queues left to drain.
    gin.waitSignal(ncclCoopCta(), sigGather, baseGather + (uint64_t)(N - 1));
    gin.flush(ncclCoopCta());
  }
}

// Pipelined scatter+allgather (see the design note above bcastSagPipePiece). The
// root owns no piece and only scatters: piece o of each of the K chunks goes to
// owner o (signal 0). An owner forwards each piece to every other rank as soon as
// its signal 0 reaches that chunk (signal 1), so the allgather of chunk k overlaps
// the scatter of chunk k+1, and every GPU sends and receives about one message.
//
// Out of place, the owners also forward to the root, filling its recvbuff from
// otherwise idle ingress instead of a local copy. Whether to do so is read from
// each rank's own windows, so every rank must run in place or every rank out of
// place, as rccl-tests always does.
//
// All GIN traffic is block 0's, one thread per peer QP, so the kernel launches one
// CTA. kernelArg carries K.
template <typename T>
__global__ void GinPipelinedSagBroadcastKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm devComm, size_t nChunksArg) {
  if (blockIdx.x != 0) return;
  const int N = devComm.nRanks;
  const int rank = devComm.rank;
  const int K = (int)nChunksArg;
  const int nOwners = N - 1;
  const int owner = gin_sdma::bcastSagPipeOwner(rank, root, N);
  const size_t unit = gin_sdma::kBroadcastSagPipeAlignBytes / sizeof(T);
  const bool inPlace = ncclGetLocalPointer(sendwin, sendoffset) == ncclGetLocalPointer(recvwin, recvoffset);

  ncclGin gin { devComm, /*context=*/0, ginResourceSharingModeDev() };
  const unsigned int sigScatter = 0;
  const unsigned int sigGather = 1;
  const uint64_t baseScatter = gin.readSignal(sigScatter);
  const uint64_t baseGather = gin.readSignal(sigGather);

  // Entry barrier: every rank's recvbuff quiescent before the root scatters.
  ncclBarrierSession<ncclCoopCta> bar { ncclCoopCta(), ncclTeamTagWorld(), gin, 0 };
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);

  if (rank == root) {
    // Each thread drives its own peers' queues, chunk after chunk, so the owners'
    // signal 0 counts their pieces in chunk order.
    for (int r = threadIdx.x; r < N; r += blockDim.x) {
      if (r == root) continue;
      const int o = gin_sdma::bcastSagPipeOwner(r, root, N);
      for (int k = 0; k < K; k++) {
        const gin_sdma::Chunk pc = gin_sdma::bcastSagPipePiece(count, unit, K, nOwners, k, o);
        const size_t off = pc.eltOffset * sizeof(T);
        gin.put(ncclTeamWorld(devComm), r,
            recvwin, recvoffset + off,
            sendwin, sendoffset + off,
            pc.count * sizeof(T), TEST_GIN_WEAK_SIGNAL_INC(sigScatter));
      }
    }
    if (!inPlace) gin.waitSignal(ncclCoopCta(), sigGather, baseGather + (uint64_t)K * (uint64_t)nOwners);
  } else {
    for (int k = 0; k < K; k++) {
      // The root signals each piece after it lands and in chunk order, so chunk k's
      // piece is here once signal 0 has gone up by k+1.
      gin.waitSignal(ncclCoopCta(), sigScatter, baseScatter + (uint64_t)(k + 1));
      const gin_sdma::Chunk pc = gin_sdma::bcastSagPipePiece(count, unit, K, nOwners, k, owner);
      const size_t off = pc.eltOffset * sizeof(T);
      for (int r = threadIdx.x; r < N; r += blockDim.x) {
        if (r == rank || (r == root && inPlace)) continue;
        gin.put(ncclTeamWorld(devComm), r,
            recvwin, recvoffset + off,
            recvwin, recvoffset + off,
            pc.count * sizeof(T), TEST_GIN_WEAK_SIGNAL_INC(sigGather));
      }
    }
    // Every other owner forwards one piece per chunk.
    gin.waitSignal(ncclCoopCta(), sigGather, baseGather + (uint64_t)K * (uint64_t)(nOwners - 1));
  }
  gin.flush(ncclCoopCta());
}

#ifdef BC_HAVE_FLOW
// Copy-only ops for the flow-ring tier. Each hop has one source (the user input
// on the root, else this rank's receive FIFO) and up to MaxDsts destinations (the
// local output and/or the next rank's FIFO).
// The AMD LSA Flow port polls its ready signal with a relaxed load and then
// syncs the workers at block scope only, so a reused FIFO slot can still be
// served from lines cached at its previous use. The b128 path reads with
// system-scope loads, which bypass those lines; anything read through the caches
// needs a system acquire first, which on gfx1250 invalidates the whole L2.
#ifndef BC_FLOW_COPY_UNROLL
#define BC_FLOW_COPY_UNROLL 8
#endif
struct BcastFlowCopyOps {
  __device__ __forceinline__ static uint4 load16(const uint4* p) {
#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS
    union { uint4 u; v4u v; } cv;
    cv.v = __builtin_amdgcn_global_load_b128((v4u_gptr)p, RCCL_SYSTEM_SYNCSCOPE);
    return cv.u;
#else
    return *p;
#endif
  }
  __device__ __forceinline__ static void store16(uint4* p, uint4 v) {
#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS
    union { uint4 u; v4u v; } cv;
    cv.u = v;
    __builtin_amdgcn_global_store_b128((v4u_gptr)p, cv.v, RCCL_SYSTEM_SYNCSCOPE);
#else
    *p = v;
#endif
  }

  template <typename T, typename RedOp, int MaxSrcs, int MaxDsts, typename SrcFn, typename DstFn>
  __device__ __forceinline__ void reduceCopy(int thread, int nThreads, int nSrcs, SrcFn const& srcFn, int nDsts,
                                             DstFn const& dstFn, RedOp const&, int nElts) const {
    if (nSrcs == 0 || nDsts == 0) return;
    constexpr int kMaxDsts = MaxDsts > 0 ? MaxDsts : 1;
    const char* src = (const char*)srcFn(0);
    char* dst[kMaxDsts];
    uintptr_t addrBits = (uintptr_t)src;
#pragma unroll
    for (int d = 0; d < kMaxDsts; d++) {
      dst[d] = d < nDsts ? (char*)dstFn(d) : nullptr;
      addrBits |= (uintptr_t)dst[d];
    }
    const size_t bytes = (size_t)nElts * sizeof(T);
    const bool vec = (addrBits % sizeof(uint4)) == 0;
    if (!RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS || !vec || bytes % sizeof(uint4) != 0) {
      cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
    }
    size_t done = 0;
    if (vec) {
      constexpr int kUnroll = BC_FLOW_COPY_UNROLL;
      const uint4* s4 = (const uint4*)src;
      const size_t n4 = bytes / sizeof(uint4);
      size_t i = thread;
      for (; i + (size_t)(kUnroll - 1) * nThreads < n4; i += (size_t)kUnroll * nThreads) {
        uint4 v[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; u++) v[u] = load16(s4 + i + (size_t)u * nThreads);
#pragma unroll
        for (int d = 0; d < kMaxDsts; d++) {
          if (d >= nDsts) break;
#pragma unroll
          for (int u = 0; u < kUnroll; u++) store16((uint4*)dst[d] + i + (size_t)u * nThreads, v[u]);
        }
      }
      for (; i < n4; i += nThreads) {
        const uint4 v = load16(s4 + i);
        for (int d = 0; d < nDsts; d++) store16((uint4*)dst[d] + i, v);
      }
      done = n4 * sizeof(uint4);
    }
    for (size_t i = done + thread; i < bytes; i += nThreads) {
      const char c = src[i];
      for (int d = 0; d < nDsts; d++) dst[d][i] = c;
    }
  }

  template <typename RedOp>
  __device__ __forceinline__ uint64_t reducePacked(RedOp const&, uint64_t a, uint64_t) const {
    return a;
  }
};

struct BcastFlowNoRedOp {};

// Large-message Broadcast as a multi-channel ring on the device Flow API, the
// protocol RCCL's host path runs (Simple, FIFO staging, per-connection credits).
// CTA b is channel b and carries chunks b, b+grid, ... of the message around the
// world ring: the root injects, its ring predecessor only receives, every other
// rank receives and forwards. Flow publishes each chunk to the next rank with a
// point-to-point signal and takes a credit back when that rank has drained its
// FIFO slot, so a hop waits only on its two neighbours and the kernel needs no
// team barrier. Each rank writes only its own output; the remote writes land in
// FIFOs, which close() leaves consistent for the next launch whatever its root.
// A chunk is stepBytes (at most one slotBytes FIFO slot, see bcastFlowStepBytes).
// The split depends only on nBytes, stepBytes and the grid, so every rank drives
// each connection through the same number of steps.
__global__ void __launch_bounds__(512) GinFlowRingBroadcastKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t nBytes, int root, struct ncclDevComm devComm, ncclDevResourceHandle fifo, ncclDevResourceHandle state, size_t slotBytes, size_t stepBytes) {
  const ncclTeam world = ncclTeamWorld(devComm);
  const int nRanks = world.nRanks;
  const int rank = world.rank;
  const int sendPeers[1] = {(rank + 1) % nRanks};
  const int recvPeers[1] = {(rank + nRanks - 1) % nRanks};
  const int next = sendPeers[0];
  constexpr int kSignalWarps = ncclFlowGetSignalWarpsPerPart(ncclFlowProtocolSimple);
  const int nWorkerWarps = (int)blockDim.x / WARP_SIZE - kSignalWarps;
  // Flow syncs warp subsets; AMD emulates those named barriers in LDS, which
  // starts uninitialized.
  ncclCoopNamedBarrierInit();
  __shared__ ncclFlowShmem flowShmem;
  const ncclFlowConfig<0> cfg{ncclGetResourceBuffer(devComm, fifo), ncclGetResourceBuffer(devComm, state),
                              (size_t)ncclFlowFifoSlots * slotBytes, ncclFlowFifoSlots,
                              /*connStatesPerChannel=*/1};
  ncclFlowProcessor<0, /*SlicesPerChunk=*/1, /*MaxPeers=*/1, ncclFlowProtocolSimple, BcastFlowCopyOps> flow(
      BcastFlowCopyOps{}, devComm, cfg, sendPeers, 1, recvPeers, 1, blockIdx.x, nWorkerWarps, flowShmem);

  const ncclSymPtr<uint8_t> input(sendwin, sendoffset);
  const ncclSymPtr<uint8_t> output(recvwin, recvoffset);
  const size_t nChunks = (nBytes + stepBytes - 1) / stepBytes;
  ncclFlowNullPtrFn<uint8_t> nullPtr;
  BcastFlowNoRedOp op;
  for (size_t c = blockIdx.x; c < nChunks; c += gridDim.x) {
    const size_t off = c * stepBytes;
    const int n = (int)(nBytes - off < stepBytes ? nBytes - off : stepBytes);
    uint8_t* const dst = (output + off).localPtr();
    if (rank == root) {
      uint8_t* const src = (input + off).localPtr();
      const int nLocal = src != dst;
      flow.process(ncclFlowSend{}, ncclFlowNoRecv{}, input + off, output + off,
                   [=] __device__(int) -> uint8_t* { return src; }, 1,
                   [=] __device__(int) -> uint8_t* { return dst; }, nLocal, op, n);
    } else if (next == root) {
      flow.process(ncclFlowNoSend{}, ncclFlowRecv{}, input + off, output + off, nullPtr, 0,
                   [=] __device__(int) -> uint8_t* { return dst; }, 1, op, n);
    } else {
      flow.process(ncclFlowSend{}, ncclFlowRecv{}, input + off, output + off, nullPtr, 0,
                   [=] __device__(int) -> uint8_t* { return dst; }, 1, op, n);
    }
  }
  flow.close();
}
#endif

// Large-message Broadcast via a device-side PIPELINED RING (the van de Geijn ring
// shape RCCL's host path uses). Motivation: the SAG tier above still carries a
// serial, root-only scatter phase -- ~M bytes leaving one GPU on one SDMA channel
// -- that stops being hidden as M grows, so SAG plateaus (~229 GB/s @>=256 MiB)
// while the host ring keeps climbing (~322 GB/s @2 GiB). The ring removes that
// hotspot entirely: the message is split into `nChunks` chunks streamed around a
// Hamiltonian cycle, so at steady state every ring link carries a DIFFERENT chunk
// concurrently and every GPU drives its own egress (unlike SAG's scatter, where
// one root engine drives all N-1 puts). Deep pipelining across chunks hides the
// (N-1)-hop fill latency.
//
// Forwarding uses direct xGMI peer stores issued by the whole CTA
// (ncclGetLsaPointer + vectorized 16-byte stores -- the same SM-copy mechanism
// BroadcastLsaDirect uses). Two alternatives were implemented and measured on
// 8x MI355X, and both lost, so neither ships here:
//   * SDMA-put ring (one descriptor per hop issued by tid 0, gated on a
//     completion signal): latency-bound, plateaus ~13 GB/s regardless of N.
//   * Per-hop point-to-point signaling instead of the per-step LSA barrier
//     (2026-08-04, @2 GiB): 191 GB/s vs 232 for the barrier. The barrier bundles
//     the cross-GPU release fence with the sync, whereas P2P pays a
//     __threadfence_system per chunk/hop and loses lock-step pipelining.
//
// Parallelism / correctness model, shared by both kernels below:
//  * Each CTA owns a contiguous stripe [sBase,sEnd) of the buffer and runs an
//    INDEPENDENT ring pipeline on it, so multiple CTAs stripe the message for
//    aggregate xGMI bandwidth. Block i only ever touches block i's stripe on
//    every rank, so a per-block-index LSA barrier is a sufficient team sync (no
//    grid-wide sync needed).
//  * The stripe is split into C chunks. At pipeline step s the rank at ring
//    position p forwards chunk c = s-p to its successor (0<=c<C, p<N-1). A rank
//    reads chunk c from its OWN recvbuff (written by its predecessor at step s-1)
//    and writes it into the successor's recvbuff; the per-step release barrier
//    publishes that write before the successor reads it next step. The root reads
//    the source (sendwin OOP / recvwin in-place) and, out-of-place, also fills its
//    own recvbuff chunk so it ends with the full result. The tail (p==N-1) never
//    forwards -- it only receives. Total steps = C + N - 2, identical on every
//    rank (count/gridDim/C/N match), so all ranks issue the same barrier sequence.
//  * The stripe and chunk splits come from gin_sdma::ringStripe/ringChunk so the
//    exact tiling both kernels use is the one the host unit tests assert.
//
// Two ring geometries ship, differing only in how each rank picks its successor:
//   GinRingSmTableBroadcastKernel (default) walks a host-computed edge-disjoint
//     decomposition covering all N-1 links, and
//   GinRingSmMultiBroadcastKernel (immediately below) is the coprime-stride
//     fallback for the rank counts where that decomposition does not exist
//     (Tillson: N=4 and N=6).
//
// ---------------------------------------------------------------------------
// COPRIME-STRIDE MULTI-RING fallback. Every stride s with gcd(s,N)=1 is an
// independent Hamiltonian ring (order root, root+s, root+2s, ...), and CTA b is
// assigned strides[b % nStrides]. Successor = (rank+s)%N differs per stride, so
// across CTAs each GPU forwards on nStrides distinct links in parallel. Stripes
// partition the buffer, so every element is broadcast exactly once via whichever
// ring its CTA uses. This reaches only the odd offsets (N=8 => {1,3,5,7}, i.e. 4
// of each GPU's 7 links; N=4 => {1,3}), which is why the table kernel below is
// preferred wherever the full decomposition exists.
template <typename T>
__global__ void GinRingSmMultiBroadcastKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm devComm, size_t nChunksArg) {
  const int N = devComm.nRanks;
  const int rank = devComm.rank;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  // Strides coprime to N form single Hamiltonian rings; each is one link direction.
  int strides[64];
  int nStrides = 0;
  for (int s = 1; s < N && nStrides < 64; s++) {
    int a = s, b = N;
    while (b) { int t = a % b; a = b; b = t; }   // gcd(s,N)
    if (a == 1) strides[nStrides++] = s;
  }
  if (nStrides == 0) { strides[0] = 1; nStrides = 1; }   // N==1 guard

  const int s = strides[blockIdx.x % nStrides];
  int sinv = 1;                                          // modular inverse of s mod N
  for (int k = 1; k < N; k++) { if ((s * k) % N == 1) { sinv = k; break; } }

  const int pos = (int)(((long)(((rank - root) % N + N) % N) * sinv) % N);
  const bool isRoot = (pos == 0);
  const int nextRank = (rank + s) % N;                   // this ring's successor

  const gin_sdma::Chunk stripe = gin_sdma::ringStripe(count, (int)blockIdx.x, (int)gridDim.x);
  const size_t sBase  = stripe.eltOffset;
  const size_t sCount = stripe.count;

  int C = (int)((size_t)nChunksArg < sCount ? (size_t)nChunksArg : sCount);
  if (C < 1) C = 1;

  T* myRecv   = (T*)ncclGetLocalPointer(recvwin, recvoffset);
  T* mySend   = (T*)ncclGetLocalPointer(sendwin, sendoffset);
  T* peerRecv = (T*)ncclGetLsaPointer(recvwin, recvoffset, nextRank);
  const bool inPlace = (mySend == myRecv);
  T* fwdSrc = isRoot ? (inPlace ? myRecv : mySend) : myRecv;

  ncclTeam lsa = ncclTeamLsa(devComm);
  ncclLsaBarrierSession<ncclCoopCta> bar { ncclCoopCta(), devComm, lsa, devComm.lsaBarrier, blockIdx.x };
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed);

  int totalSteps = C + (N - 1) - 1;
  if (totalSteps < 1) totalSteps = 1;

  for (int step = 0; step < totalSteps; step++) {
    const int c = step - pos;
    const bool active = (pos < N - 1) && (c >= 0) && (c < C);
    if (active) {
      const gin_sdma::Chunk ck = gin_sdma::ringChunk(sBase, sCount, c, C);
      const size_t cStart = ck.eltOffset;
      const size_t cCount = ck.count;
      BroadcastLocalCopy<T>(peerRecv + cStart, fwdSrc + cStart, cCount, tid, nthreads);
      if (isRoot && !inPlace) {
        BroadcastLocalCopy<T>(myRecv + cStart, mySend + cStart, cCount, tid, nthreads);
      }
    }
    // acq_rel: next-step consumer reads peerRecv written here over xGMI.
    bar.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// FULL edge-disjoint multi-ring SM broadcast (attack (a), maximal): use ALL of
// a GPU's outgoing xGMI links by decomposing the complete symmetric digraph K_N*
// into N-1 arc-disjoint directed Hamiltonian cycles (Tillson: exists for N!=4,6).
// The coprime-stride set (GinRingSmMultiBroadcastKernel) only reaches 4 of 8
// GPUs' 7 links (offsets 1,3,5,7 -- even offsets don't form single cycles); this
// path uses a host-computed decomposition covering every arc, so each GPU drives
// all N-1 links at once (mirrors how RCCL's 28 rotated-ring channels saturate the
// fabric). The N-1 cycles are found by verified backtracking on the host and
// uploaded to constant memory; CTA b runs ring b%nRings on buffer stripe b.
#define BCAST_RING_MAXR 16
#define BCAST_RING_MAXN 16
__constant__ int c_bcastNRings;
__constant__ int c_bcastRingSucc[BCAST_RING_MAXR * BCAST_RING_MAXN];  // [ring*N + rank] -> successor rank
__constant__ int c_bcastRingPos[BCAST_RING_MAXR * BCAST_RING_MAXN];   // [ring*N + rank] -> position in cycle
__constant__ int c_bcastStream;  // 1 => peer writes use nontemporal system-scope b128 stores

// Per-device record of the ring decomposition uploaded to the __constant__ tables
// above. Written by BroadcastRunColl once the decomposition for the current rank
// count is built + uploaded; read by BroadcastDeviceTime to gate whether in-kernel
// timing can run the ring body (needs the tables present on THIS device).
//
// Keyed by device ordinal because __constant__ memory is per device: a -g N run
// drives N devices from one process, and a single process-wide flag would record
// device 0's upload as covering all of them.
struct BcastRingState {
  int builtN = -1;
  int builtNRings = 0;
};
#define BCAST_MAX_DEVICES 64
static BcastRingState g_bcastRingState[BCAST_MAX_DEVICES];

// hipify maps cudaMemcpyToSymbolAsync(sym, src, nbytes, offset, stream) to
// hipMemcpyToSymbolAsync without hipMemcpyKind; ROCm 7.x requires the kind arg.
// Template on the symbol so scalar __constant__ ints and array tables both resolve.
template <typename Symbol>
inline cudaError_t bcastMemcpyConstantAsync(Symbol& symbol, const void* src,
                                            size_t nbytes, cudaStream_t stream) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
  return hipMemcpyToSymbolAsync(symbol, src, nbytes, 0, hipMemcpyHostToDevice, stream);
#else
  return cudaMemcpyToSymbolAsync(symbol, src, nbytes, 0, stream);
#endif
}

// startColl() calls cudaSetDevice(args->gpus[i]) immediately before runColl on the
// device-API path, so the current device identifies the state slot. Out-of-range
// ordinals fall back to slot 0 rather than scribbling past the array; that only
// costs the (untested, >64 GPU) case the same sharing bug we are fixing here.
static inline BcastRingState& bcastRingState() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= BCAST_MAX_DEVICES) dev = 0;
  return g_bcastRingState[dev];
}

// Body extracted so the device-timing kernel below can run it skip+loop times
// under one persistent launch. Each call re-creates its LSA barrier session and
// re-syncs (like the AllGather timed body), so looping is self-contained.
template <typename T>
__device__ void ginRingSmTableBroadcastBody(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm& devComm, size_t nChunksArg) {
  const int N = devComm.nRanks;
  const int rank = devComm.rank;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  const int nRings = c_bcastNRings;
  const int ring = (int)(blockIdx.x % (unsigned)nRings);
  const int nextRank = c_bcastRingSucc[ring * N + rank];
  const int posCur   = c_bcastRingPos[ring * N + rank];
  const int posRoot  = c_bcastRingPos[ring * N + root];
  const int pos = (posCur - posRoot + N) % N;   // hops from root along this ring
  const bool isRoot = (pos == 0);

  const gin_sdma::Chunk stripe = gin_sdma::ringStripe(count, (int)blockIdx.x, (int)gridDim.x);
  const size_t sBase  = stripe.eltOffset;
  const size_t sCount = stripe.count;

  int C = (int)((size_t)nChunksArg < sCount ? (size_t)nChunksArg : sCount);
  if (C < 1) C = 1;

  T* myRecv   = (T*)ncclGetLocalPointer(recvwin, recvoffset);
  T* mySend   = (T*)ncclGetLocalPointer(sendwin, sendoffset);
  T* peerRecv = (T*)ncclGetLsaPointer(recvwin, recvoffset, nextRank);
  const bool inPlace = (mySend == myRecv);
  T* fwdSrc = isRoot ? (inPlace ? myRecv : mySend) : myRecv;

  ncclTeam lsa = ncclTeamLsa(devComm);
  ncclLsaBarrierSession<ncclCoopCta> bar { ncclCoopCta(), devComm, lsa, devComm.lsaBarrier, blockIdx.x };
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed);

  int totalSteps = C + (N - 1) - 1;
  if (totalSteps < 1) totalSteps = 1;

  for (int step = 0; step < totalSteps; step++) {
    const int c = step - pos;
    const bool active = (pos < N - 1) && (c >= 0) && (c < C);
    if (active) {
      const gin_sdma::Chunk ck = gin_sdma::ringChunk(sBase, sCount, c, C);
      const size_t cStart = ck.eltOffset;
      const size_t cCount = ck.count;
      // Streaming (nontemporal system-scope b128) peer stores vs cached uint4 is an
      // A/B knob (c_bcastStream); the local root self-copy stays cached.
      if (c_bcastStream) {
        BroadcastPeerCopyStream<T>(peerRecv + cStart, fwdSrc + cStart, cCount, tid, nthreads);
      } else {
        BroadcastLocalCopy<T>(peerRecv + cStart, fwdSrc + cStart, cCount, tid, nthreads);
      }
      if (isRoot && !inPlace) {
        BroadcastLocalCopy<T>(myRecv + cStart, mySend + cStart, cCount, tid, nthreads);
      }
    }
    // acq_rel: the consumer at the next step reads peerRecv written here over xGMI;
    // release alone does not acquire the predecessor's stores (LSA barrier maps
    // release to relaxed acquire on the inbox).
    bar.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
  }
}

template <typename T>
__global__ void GinRingSmTableBroadcastKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm devComm, size_t nChunksArg) {
  ginRingSmTableBroadcastBody<T>(sendwin, sendoffset, recvwin, recvoffset, count, root, devComm, nChunksArg);
}

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// Device-timing kernel (shared gin_devtime methodology): run skip+loop back-to-back
// ring bodies under ONE persistent launch, bracketing only the timed region with
// wall_clock64() per CTA. min(start)..max(end) over CTAs is the grid busy window.
template <typename T>
__global__ void GinRingSmTableBroadcastTimedKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, struct ncclDevComm devComm, size_t nChunksArg, int loop, int skip, long long* start_time, long long* end_time) {
  for (int i = 0; i < skip + loop; i++) {
    if (i == skip) {
      __syncthreads();
      if (threadIdx.x == 0) start_time[blockIdx.x] = wall_clock64();
    }
    ginRingSmTableBroadcastBody<T>(sendwin, sendoffset, recvwin, recvoffset, count, root, devComm, nChunksArg);
  }
  __syncthreads();
  if (threadIdx.x == 0) end_time[blockIdx.x] = wall_clock64();
}
#endif

// Host-side decomposition of K_N* into (N-1) arc-disjoint directed Hamiltonian
// cycles by verified backtracking (Tillson guarantees existence for N!=4,6; the
// search simply fails and we fall back to the coprime-stride kernel otherwise).
// Fills succ[ring*N+rank] and pos[ring*N+rank]; returns nRings (N-1) or 0.
struct BcastRingDecomp {
  int N;
  bool used[BCAST_RING_MAXN][BCAST_RING_MAXN];
  int order[BCAST_RING_MAXR][BCAST_RING_MAXN];
  long budget;
  bool extend(int r, int* path, bool* vis, int len) {
    if (--budget < 0) return false;
    const int cur = path[len - 1];
    if (len == N) {
      if (used[cur][0]) return false;                     // must close to start
      for (int i = 0; i < N; i++) used[path[i]][path[(i + 1) % N]] = true;
      for (int i = 0; i < N; i++) order[r][i] = path[i];
      if (solve(r + 1)) return true;
      for (int i = 0; i < N; i++) used[path[i]][path[(i + 1) % N]] = false;
      return false;
    }
    for (int nx = 1; nx < N; nx++) {                      // start vertex 0 fixed
      if (!vis[nx] && !used[cur][nx]) {
        vis[nx] = true; path[len] = nx;
        if (extend(r, path, vis, len + 1)) return true;
        vis[nx] = false;
      }
    }
    return false;
  }
  bool solve(int r) {
    if (r == N - 1) return true;                          // N-1 arc-disjoint cycles placed
    int path[BCAST_RING_MAXN]; bool vis[BCAST_RING_MAXN];
    for (int i = 0; i < N; i++) vis[i] = false;
    path[0] = 0; vis[0] = true;
    return extend(r, path, vis, 1);
  }
};

static int buildBcastRingDecomp(int N, int* succ, int* pos) {
  if (N < 2 || N > BCAST_RING_MAXN || (N - 1) > BCAST_RING_MAXR) return 0;
  // thread_local, not plain static: -t N host threads call this concurrently for
  // their own devices and would otherwise share one backtracking scratch object.
  thread_local static BcastRingDecomp d;                  // large; keep off-stack
  d.N = N;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) d.used[i][j] = false;
  d.budget = 20000000L;                                   // ample for N<=8; else fall back
  if (!d.solve(0)) return 0;
  for (int r = 0; r < N - 1; r++) {
    for (int k = 0; k < N; k++) {
      const int rk = d.order[r][k];
      succ[r * N + rk] = d.order[r][(k + 1) % N];
      pos[r * N + rk]  = k;
    }
  }
  return N - 1;
}
#endif
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// Which -D 3 kernel actually launched. A broadcast is correct whichever tier
// serves it, so #wrong stays 0 even when a tier is removed and its messages fall
// through to the next one -- a functional test that only checks the data cannot
// tell the two apart, and the tier it meant to cover ends up covered by nothing.
// Naming the launched kernel gives those tests something that fails.
//
// Opt-in via RCCL_TESTS_BCAST_TIER_LOG so default stdout stays byte-identical
// for the perf harness. Reported once per distinct tier: RunColl is called for
// warmup, every iteration and every root, and one line per launch would flood
// the results table it shares stdout with.
enum class BcastLaunchTier { RingTable, RingMulti, ScatterAllgather, Flat, LsaDirect, LL, ScatterAllgatherPipelined, FlowRing };

static void bcastReportTier(BcastLaunchTier tier) {
  static const char* const kTierNames[] = {
    "ring-table", "ring-multi", "scatter-allgather", "flat-gin", "lsa-direct", "ll", "scatter-allgather-pipelined",
    "flow-ring"
  };
  // Env read once, like the threshold lookups above: RunColl is on the timed
  // path and is called for every iteration and every root.
  static const bool enabled = getenv("RCCL_TESTS_BCAST_TIER_LOG") != nullptr;
  if (!enabled || !is_main_proc) return;
  // -t N host threads reach this concurrently; fetch_or makes "first one wins"
  // per tier rather than a read-then-set race that can print twice.
  static std::atomic<unsigned> reported{0};
  const unsigned bit = 1u << (unsigned)tier;
  if (reported.fetch_or(bit, std::memory_order_relaxed) & bit) return;
  // Leading '#' keeps this out of the results table: the pytest row regex is
  // anchored on a leading size field, and rccl-tests already prints #-prefixed
  // side-channel lines (see #[bcast-devtime]).
  printf("#[bcast-tier] %s\n", kTierNames[(unsigned)tier]);
  fflush(stdout);
}
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// Single source of truth for the -D 3 broadcast tier thresholds. BroadcastRunColl
// (dispatch), BroadcastDeviceTime and BroadcastGetDeviceImplInfo (tier report) all
// call these, so the reported tier cannot drift from the launched kernel. Each is
// parsed once per process. Mirrors AllGatherResolveSdmaThreshold().
//
// LSA<->GIN cutover. Default = 256 KiB (full message): on 8x MI355X
// (NCCL_GIN_TYPE=6) LSA wins <=256K and GIN wins >=512K (measured 2026-07-24).
// Override with NCCL_GIN_ANVIL_SDMA_THRESHOLD_BROADCAST, or the shared
// NCCL_GIN_ANVIL_SDMA_THRESHOLD.
static inline size_t BroadcastResolveSdmaThreshold() {
  static const size_t v = testResolveSdmaThreshold("NCCL_GIN_ANVIL_SDMA_THRESHOLD_BROADCAST", gin_sdma::kBroadcastSdmaThresholdDefault);
  return v;
}

// Large-message scatter + in-place allgather (SAG) tier. Distributes egress across
// all ranks to beat the flat fan-out's root-egress ceiling (busBw = B_root_egress / N).
// Gated via NCCL_GIN_ANVIL_BCAST_SCATTER_AG_MIN_BYTES (bytes, optional K/M/G suffix;
// default 2 MiB; 0 = disable, keeping the proven flat path). Crossover measured on
// 8x MI355X (-V 32, in-place, 2026-07-27): SAG is a slight win at 2M (35.9 vs flat
// 33.4), decisive >=4M (4M 62 vs 42, 128M 224 vs 60), and loses <2M (1M 19.4 vs 23.7).
static inline size_t BroadcastResolveSagMin() {
  static const size_t v = []() {
    size_t e = testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_SCATTER_AG_MIN_BYTES");
    return (e == TEST_SDMA_THRESHOLD_UNSET) ? gin_sdma::kBroadcastScatterAgMinDefault : e;
  }();
  return v;
}

// Pipelined-ring large tier: distributes forwarding across all ranks with no serial
// root-scatter phase, to beat the SAG plateau at very large messages. Enabled by
// default from 32 MiB (the measured SAG crossover), and off by default on gfx1250
// (bcastArchRingMinDefault). NCCL_GIN_ANVIL_BCAST_RING_MIN_BYTES overrides both,
// where 0 disables the tier and falls back to SAG; the pipeline depth is
// NCCL_GIN_ANVIL_BCAST_RING_CHUNKS (else size-derived).
// Selection also requires the LSA team to cover the world -- see bcastUseRing.
static inline size_t BroadcastResolveRingMin() {
  static const size_t v = []() {
    size_t e = testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_RING_MIN_BYTES");
    return (e == TEST_SDMA_THRESHOLD_UNSET) ? gin_sdma::bcastArchRingMinDefault(ginSdmaGcnArchName()) : e;
  }();
  return v;
}

static inline int BroadcastResolveSagSdmaCtas() {
  static const int v = gin_sdma::bcastArchSagSdmaCtas(ginSdmaGcnArchName());
  return v;
}

// Pipelined SAG chunk count for this message, or 0 for the original SAG kernel.
// NCCL_GIN_ANVIL_BCAST_SAG_CHUNKS: 0 selects the original kernel, N >= 1 pins the
// chunk count; unset gives bcastSagPipeChunksDefault where bcastArchSagPipelined.
static inline int BroadcastResolveSagChunks(size_t msgBytes, int nRanks) {
  static const size_t env = testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_SAG_CHUNKS");
  static const bool archOn = gin_sdma::bcastArchSagPipelined(ginSdmaGcnArchName());
  return gin_sdma::bcastSagPipeChunks(msgBytes, nRanks, env, archOn);
}
#endif

testResult_t BroadcastRunColl(void* sendbuff, size_t sendoffset, void* recvbuff, size_t recvoffset, size_t count, ncclDataType_t type, ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, int deviceImpl, void* bias = nullptr) {
  if (broadcast_grouped) {
    // nranks broadcasts with distinct roots inside one group — fuses into AllGatherV ring kernel
    if (deviceImpl != 0) return testNotImplemented;
    int nranks;
    NCCLCHECK(ncclCommCount(comm, &nranks));
    char* sptr = (char*)sendbuff + sendoffset;
    char* rptr = (char*)recvbuff + recvoffset;
    NCCLCHECK(ncclGroupStart());
    for (int k = 0; k < nranks; k++) {
      NCCLCHECK(ncclBroadcast(sptr, rptr + (size_t)k * count * wordSize(type),
                              count, type, /*root=*/k, comm, stream));
    }
    NCCLCHECK(ncclGroupEnd());
    return testSuccess;
  }

  if (deviceImpl == 0) {
    int rank;
    NCCLCHECK(ncclCommUserRank(comm, &rank));

    char* sptr = (char*)sendbuff + sendoffset;
    char* rptr = (char*)recvbuff + recvoffset;
#if NCCL_MAJOR >= 2 && NCCL_MINOR >= 2
    NCCLCHECK(ncclBroadcast(sptr, rptr, count, type, root, comm, stream));
#else
    if (rank == root) {
      NCCLCHECK(ncclBcast(sptr, count, type, root, comm, stream));
    } else {
      NCCLCHECK(ncclBcast(rptr, count, type, root, comm, stream));
    }
#endif
  } else {
    switch(deviceImpl) {
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
      case 3: {
        // Tier thresholds are shared with the tier report; see BroadcastResolve*().
        const size_t bcastThr = BroadcastResolveSdmaThreshold();
        const size_t bcastSagMin = BroadcastResolveSagMin();
        const size_t bcastRingMin = BroadcastResolveRingMin();
        static const size_t bcastRingChunksEnv =
            testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_RING_CHUNKS");
        // In the -D 3 path `comm` is the ncclDevComm handle (testLaunchDeviceKernel*
        // casts it), NOT a real ncclComm_t -- so read nRanks from the devComm
        // struct rather than ncclCommCount (which would fault on a corrupted comm).
        const int sagRanks = (int)((struct ncclDevComm*)comm)->nRanks;
        // Ring-tier legality, not a performance input: the ring forwards through
        // ncclGetLsaPointer with world rank indices, so it is only correct when
        // the LSA team is the whole world. See bcastUseRing.
        const int lsaSize = (int)((struct ncclDevComm*)comm)->lsaSize;
        const size_t msgBytes = count * wordSize(type);
        static const size_t bcastCtasEnv = BroadcastParseCtasEnv();
        const int hybridPool = gin_sdma::bcastHybridPoolCtas(deviceCtaCount);
        // One tier decision, not two independent predicates: under the shipped
        // defaults both the ring (>=32 MiB) and SAG (>=2 MiB) gates are true for
        // every large message, so what runs is set by the precedence inside
        // bcastLargeTier, where the host tests can assert it.
        const gin_sdma::BcastLargeTier largeTier =
            gin_sdma::bcastLargeTier(msgBytes, count, sagRanks, lsaSize, bcastRingMin, bcastSagMin,
                                     BroadcastResolveFlowMinProvisioned());
#ifdef BC_HAVE_FLOW
        if (largeTier == gin_sdma::BcastLargeTier::FlowRing) {
          bcastReportTier(BcastLaunchTier::FlowRing);
          struct ncclDevComm* devComm = (struct ncclDevComm*)comm;
          GinFlowRingBroadcastKernel<<<g_bcastFlowCtas, 512, 0, stream>>>(
              (ncclWindow_t)sendbuff, sendoffset, (ncclWindow_t)recvbuff, recvoffset, msgBytes, root, *devComm,
              g_bcastFlowFifo, g_bcastFlowState, g_bcastFlowChunkBytes,
              gin_sdma::bcastFlowStepBytes(msgBytes, g_bcastFlowCtas, g_bcastFlowChunkBytes));
          return testSuccess;
        }
#endif
        if (largeTier == gin_sdma::BcastLargeTier::Ring) {
          const int ringCtas = bcastRingCtas();
          const size_t nChunks = (size_t)gin_sdma::bcastRingChunks(msgBytes, ringCtas, bcastRingChunksEnv);
          // The decomposition is uploaded to __constant__ memory, which exists once
          // per DEVICE, so the "already built" gate has to be per device as well.
          // With -g N a single process drives N devices through this same code: a
          // process-wide flag would let device 0 upload, then let devices 1..N-1
          // skip their upload and run the ring against a zero-filled table
          // (nRings==0 => modulo by zero, and every rank reading pos 0 => every
          // rank believes it is the root). Distinct host threads own distinct
          // devices, so keying on the device also keeps -t N off a shared slot.
          BcastRingState& rs = bcastRingState();
          if (rs.builtN != sagRanks) {
            // thread_local staging: -t N threads can be here concurrently for
            // different devices and must not share the buffers they hand to
            // buildBcastRingDecomp / cudaMemcpyToSymbol.
            thread_local int h_succ[BCAST_RING_MAXR * BCAST_RING_MAXN];
            thread_local int h_pos[BCAST_RING_MAXR * BCAST_RING_MAXN];
            rs.builtNRings = buildBcastRingDecomp(sagRanks, h_succ, h_pos);
            if (rs.builtNRings > 0) {
              // Streaming (nontemporal system-scope b128) peer stores default ON;
              // NCCL_GIN_ANVIL_BCAST_RING_STREAM=0 reverts to cached uint4 stores.
              static const int streamStores = []() {
                const char* e = getenv("NCCL_GIN_ANVIL_BCAST_RING_STREAM");
                return (e && e[0] == '0') ? 0 : 1;
              }();
              CUDACHECK(bcastMemcpyConstantAsync(c_bcastNRings, &rs.builtNRings, sizeof(int), stream));
              CUDACHECK(bcastMemcpyConstantAsync(c_bcastRingSucc, h_succ, sizeof(int) * sagRanks * rs.builtNRings, stream));
              CUDACHECK(bcastMemcpyConstantAsync(c_bcastRingPos, h_pos, sizeof(int) * sagRanks * rs.builtNRings, stream));
              CUDACHECK(bcastMemcpyConstantAsync(c_bcastStream, &streamStores, sizeof(int), stream));
            }
            rs.builtN = sagRanks;
          }
          bcastReportTier(rs.builtNRings > 0 ? BcastLaunchTier::RingTable
                                             : BcastLaunchTier::RingMulti);
          // The SM ring kernels launch their own power-of-2 CTA count (bcastRingCtas,
          // default 128) instead of -V/deviceCtaCount: the pipeline is CTA-bound and
          // needs ~128 CTAs to saturate all xGMI links (238 -> 350 GB/s @2 GiB).
          if (rs.builtNRings > 0) {
            TESTCHECK(testLaunchDeviceKernelThresholdCtas(SPECIALIZE_KERNEL(GinRingSmTableBroadcastKernel, type, op), sendbuff, sendoffset, recvbuff, recvoffset, count, type, op, root, comm, stream, nChunks, ringCtas));
          } else {
            // No edge-disjoint decomposition exists for N=4 or N=6 (Tillson), and
            // the backtracking search can also run out of budget; both land here.
            TESTCHECK(testLaunchDeviceKernelThresholdCtas(SPECIALIZE_KERNEL(GinRingSmMultiBroadcastKernel, type, op), sendbuff, sendoffset, recvbuff, recvoffset, count, type, op, root, comm, stream, nChunks, ringCtas));
          }
          return testSuccess;
        }
        if (largeTier == gin_sdma::BcastLargeTier::ScatterAG) {
          const int sagChunks = BroadcastResolveSagChunks(msgBytes, sagRanks);
          if (sagChunks > 0) {
            bcastReportTier(BcastLaunchTier::ScatterAllgatherPipelined);
            TESTCHECK(testLaunchDeviceKernelThresholdCtas(SPECIALIZE_KERNEL(GinPipelinedSagBroadcastKernel, type, op), sendbuff, sendoffset, recvbuff, recvoffset, count, type, op, root, comm, stream, (size_t)sagChunks, 1));
            return testSuccess;
          }
          bcastReportTier(BcastLaunchTier::ScatterAllgather);
          const int sagGrid = gin_sdma::bcastSagCtas(msgBytes, sagRanks, bcastThr, bcastCtasEnv, hybridPool,
                                                     BroadcastResolveSagSdmaCtas());
          TESTCHECK(testLaunchDeviceKernelCtas(SPECIALIZE_KERNEL(GinScatterAllgatherBroadcastKernel, type, op), sendbuff, sendoffset, recvbuff, recvoffset, count, type, op, root, comm, stream, sagGrid));
          return testSuccess;
        }
        {
          // BC_HAVE_LL is implied here: its condition is a superset of this
          // block's (ENABLE_DEVICE_API && >= 2.28.0), so the LL launcher is the
          // only reachable arm and the previous #else was dead. When LL is not
          // provisioned -- either NCCL_GIN_ANVIL_BCAST_LL_MAX_BYTES=0, or a
          // 2.28.x build whose requirements arm cannot create the LL resource --
          // nSlots stays 0, bcastLLEligible is false, and the kernel takes LSA.
          const int llSlots = g_bcastLLHandle.nSlots;
          // The hybrid kernel picks LL / direct-LSA / flat-GIN internally, so ask
          // the same policy the kernel uses rather than reporting "hybrid" and
          // leaving the three indistinguishable to the tests.
          switch (gin_sdma::bcastKernelTier(msgBytes, bcastThr, llSlots, g_bcastLLMaxBytes)) {
            case gin_sdma::BcastTier::LL:        bcastReportTier(BcastLaunchTier::LL); break;
            case gin_sdma::BcastTier::LSADirect: bcastReportTier(BcastLaunchTier::LsaDirect); break;
            case gin_sdma::BcastTier::Flat:      bcastReportTier(BcastLaunchTier::Flat); break;
          }
          const int hybridGrid = gin_sdma::bcastHybridCtas(msgBytes, bcastThr, llSlots, g_bcastLLMaxBytes, bcastCtasEnv, hybridPool);
          TESTCHECK(testLaunchDeviceKernelThresholdLL(SPECIALIZE_KERNEL(GinHybridBroadcastKernel, type, op), sendbuff, sendoffset, recvbuff, recvoffset, count, type, op, root, comm, stream, bcastThr, g_bcastLLHandle, g_bcastLLMaxBytes, hybridGrid));
        }
        return testSuccess;
      }
#endif
      default:
        return testNotImplemented;
    }
  }
  return testSuccess;
}

// Device-side (in-kernel wall_clock64) timing for the GIN-SDMA Broadcast (-D 3),
// via the shared gin_devtime scaffold. Opt-in via --device_timing: 1=augment
// (print an extra #[bcast-devtime] line next to the graph numbers), 2=device-time-only
// (report the in-kernel latency as the out-of-place metric; in-place keeps normal
// timing). loop/skip come from --devtime_loop/--devtime_skip (default 10/10); size-
// tier overrides via --devtime_loop_mid/_large and --devtime_skip_mid/_large. Times
// the default large tier -- the SM edge-disjoint ring -- so it only runs when the
// ring is the active tier (message >= cutover, decomposition built during warmup);
// otherwise it leaves the host-timed metric untouched.
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
testResult_t BroadcastDeviceTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place, double* outDeltaSec) {
  if (!deviceTimingMode) return testSuccess;

  // Only the GIN hybrid impl (-D 3) provisions the GIN signals/barriers the timed
  // body relies on. Other device impls would fault or hang on missing GIN state.
  if (deviceImpl != 3) return testSuccess;

  const size_t count = args->nbytes / wordSize(type);   // broadcast message count
  if (count == 0 || devtimeLoop < 1) return testSuccess;
  const size_t msgBytes = count * wordSize(type);

  int loop = devtimeLoop;
  int skip = devtimeSkip < 0 ? 0 : devtimeSkip;
  if (devtimeLoopLarge > 0 && msgBytes >= (size_t)64 * 1024 * 1024) {
    loop = devtimeLoopLarge;
    if (devtimeSkipLarge >= 0) skip = devtimeSkipLarge;
    else skip = (skip < 1) ? skip : 1;
  } else if (devtimeLoopMid > 0 && msgBytes >= (size_t)8 * 1024 * 1024) {
    loop = devtimeLoopMid;
    if (devtimeSkipMid >= 0) skip = devtimeSkipMid;
    else skip = (skip < 2) ? skip : 2;
  }

  const size_t bcastRingMin = BroadcastResolveRingMin();
  const int nRanks = (int)(args->devComms[0].nRanks);
  const int lsaSize = (int)(args->devComms[0].lsaSize);
  // Only device-time the ring when it is the active tier and its tables are built
  // on this device. builtNRings > 0 is exactly the condition under which
  // BroadcastRunColl launches the table kernel, so the timed kernel below always
  // matches the kernel that actually ran (N=4/6 fall back to the coprime-stride
  // kernel, which has no timed variant, and are skipped here).
  if (gin_sdma::bcastUseFlow(msgBytes, nRanks, lsaSize, BroadcastResolveFlowMinProvisioned())) return testSuccess;
  if (!gin_sdma::bcastUseRing(msgBytes, count, nRanks, lsaSize, bcastRingMin)) return testSuccess;
  if (bcastRingState().builtNRings <= 0) return testSuccess;

  auto kernel = SPECIALIZE_KERNEL(GinRingSmTableBroadcastTimedKernel, type, op);
  if (kernel == nullptr) return testSuccess;

  static const size_t chunksEnv = testParseSdmaThresholdEnv("NCCL_GIN_ANVIL_BCAST_RING_CHUNKS");
  const int gridCtas = bcastRingCtas();
  const size_t nChunks = (size_t)gin_sdma::bcastRingChunks(msgBytes, gridCtas, chunksEnv);
  double devUs = 0.0;
  TESTCHECK(gin_devtime::measure(args, gridCtas, loop,
      [&](int i, long long* d_start, long long* d_end) {
        ncclDevComm* devComm = testDevComms(args, i);
        ncclWindow_t sendwin = (ncclWindow_t)(in_place ? args->recvRegHandles[i] : args->sendRegHandles[i]);
        ncclWindow_t recvwin = (ncclWindow_t)args->recvRegHandles[i];
        kernel<<<gridCtas, 512, 0, args->streams[i]>>>(sendwin, 0, recvwin, 0, count, root, *devComm,
                 nChunks, loop, skip, d_start, d_end);
      },
      &devUs));

  if (outDeltaSec != nullptr) {
    *outDeltaSec = (devUs > 0.0) ? devUs * 1.0e-6 : -1.0;
    return testSuccess;
  }

  if (args->proc == 0 && args->thread == 0 && devUs > 0.0) {
    double sec = devUs * 1.0e-6;
    double algBw = (double)msgBytes / 1.0e9 / sec;   // broadcast busbw factor = 1
    snprintf(args->devtimeAugmentLine, sizeof(args->devtimeAugmentLine),
             "#[bcast-devtime] size %12zu B  ctas %2d  loop %2d skip %2d  devtime %10.2f us  algbw %8.2f GB/s  busbw %8.2f GB/s\n",
             msgBytes, gridCtas, loop, skip, devUs, algBw, algBw);
  }
  return testSuccess;
}
#else
testResult_t BroadcastDeviceTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place, double* outDeltaSec) {
  return testSuccess;  // device API path not available in this build
}
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// Tier report for -D 3. Uses the SAME threshold resolvers as BroadcastRunColl
// (BroadcastResolve*) and mirrors its precedence:
//   large tier first -- RING (direct LSA stores) / SAG (gin.put scatter+allgather,
//   PSAG when pipelined), else the hybrid kernel's own LL / LSA-direct / flat-GIN
//   (DIRECT) choice.
// algo names the movement pattern (T-RING / T-SAG / T-PSAG / T-DIRECT; "T-" marks a
// rccl-Test device kernel), proto the transport (LSA / GIN / LL).
testResult_t BroadcastGetDeviceImplInfo(int /*deviceImpl*/, size_t count, ncclDataType_t type,
    int nRanks, int lsaSize, char* algoOut, char* protoOut) {
  const size_t bcastThr = BroadcastResolveSdmaThreshold();
  const size_t bcastSagMin = BroadcastResolveSagMin();
  const size_t bcastRingMin = BroadcastResolveRingMin();
  const size_t msgBytes = count * wordSize(type);
  const gin_sdma::BcastLargeTier largeTier =
      gin_sdma::bcastLargeTier(msgBytes, count, nRanks, lsaSize, bcastRingMin, bcastSagMin,
                               BroadcastResolveFlowMinProvisioned());
  if (largeTier == gin_sdma::BcastLargeTier::FlowRing) {
    snprintf(algoOut, 16, "%s", "T-FRING");
    snprintf(protoOut, 16, "%s", "LSA");
  } else if (largeTier == gin_sdma::BcastLargeTier::Ring) {
    snprintf(algoOut, 16, "%s", "T-RING");
    snprintf(protoOut, 16, "%s", "LSA");
  } else if (largeTier == gin_sdma::BcastLargeTier::ScatterAG) {
    snprintf(algoOut, 16, "%s", BroadcastResolveSagChunks(msgBytes, nRanks) > 0 ? "T-PSAG" : "T-SAG");
    snprintf(protoOut, 16, "%s", "GIN");
  } else {
    snprintf(algoOut, 16, "%s", "T-DIRECT");
    switch (gin_sdma::bcastKernelTier(msgBytes, bcastThr, g_bcastLLHandle.nSlots, g_bcastLLMaxBytes)) {
      case gin_sdma::BcastTier::LL:        snprintf(protoOut, 16, "%s", "LL");  break;
      case gin_sdma::BcastTier::LSADirect: snprintf(protoOut, 16, "%s", "LSA"); break;
      case gin_sdma::BcastTier::Flat:      snprintf(protoOut, 16, "%s", "GIN"); break;
    }
  }
  return testSuccess;
}
#else
testResult_t BroadcastGetDeviceImplInfo(int, size_t, ncclDataType_t, int, int, char* algoOut, char* protoOut) {
  snprintf(algoOut, 16, "%s", "T-DIRECT");
  snprintf(protoOut, 16, "%s", "GIN");
  return testSuccess;
}
#endif

struct testColl broadcastTest = {
  "Broadcast",
  BroadcastGetCollByteCount,
  BroadcastInitData,
  BroadcastGetBw,
  BroadcastRunColl,
  BroadcastGetAlgoProtoChannels,
  NULL,
  BroadcastGetCollImplInfo,
  BroadcastDeviceTime,
  BroadcastGetDeviceImplInfo
};

void BroadcastGetBuffSize(size_t *sendcount, size_t *recvcount, size_t count, int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  BroadcastGetCollByteCount(sendcount, recvcount, &paramcount, &sendInplaceOffset, &recvInplaceOffset, count, /*eltSize=*/1, nranks);
}

testResult_t BroadcastRunTest(struct threadArgs* args, int root, ncclDataType_t type, const char* typeName, ncclRedOp_t op, const char* opName) {
  args->collTest = &broadcastTest;
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  for (int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    TESTCHECK(uploadGinResourceSharingMode());
  }
#endif
#ifdef BC_HAVE_FLOW
  // Without -p 1 only host thread 0 ran the requirements and created the
  // devComms, so only it holds the flow-ring state; every rank must pick the
  // same tier. The handles are offsets ncclDevCommCreate derives from the
  // requirements list alone, the same for every devComm created from it, so
  // the other threads take thread 0's copy.
  if (deviceImpl == 3) {
    static std::mutex flowStateMutex;
    static int sharedFlowCtas = 0;
    static size_t sharedFlowChunkBytes = 0;
    static ncclDevResourceHandle sharedFlowFifo = {};
    static ncclDevResourceHandle sharedFlowState = {};
    if (g_bcastFlowCtas > 0) {
      std::lock_guard<std::mutex> lock(flowStateMutex);
      sharedFlowCtas = g_bcastFlowCtas;
      sharedFlowChunkBytes = g_bcastFlowChunkBytes;
      sharedFlowFifo = g_bcastFlowFifo;
      sharedFlowState = g_bcastFlowState;
    }
    Barrier(args);
    if (g_bcastFlowCtas == 0) {
      std::lock_guard<std::mutex> lock(flowStateMutex);
      g_bcastFlowCtas = sharedFlowCtas;
      g_bcastFlowChunkBytes = sharedFlowChunkBytes;
      g_bcastFlowFifo = sharedFlowFifo;
      g_bcastFlowState = sharedFlowState;
    }
  }
#endif
  ncclDataType_t *run_types;
  const char **run_typenames;
  int type_count;

  if ((int)type != -1) {
    type_count = 1;
    run_types = &type;
    run_typenames = &typeName;
  } else {
    type_count = test_typenum;
    run_types = test_types;
    run_typenames = test_typenames;
  }

  if (broadcast_grouped) {
    for (int i = 0; i < type_count; i++)
      TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], (ncclRedOp_t)0, "none", -1));
    return testSuccess;
  }

  int begin_root, end_root;
  if (root != -1) {
    begin_root = end_root = root;
  } else {
    begin_root = 0;
    end_root = args->nProcs*args->nThreads*args->nGpus-1;
  }

  for (int i=0; i<type_count; i++) {
    for (int j=begin_root; j<=end_root; j++) {
      TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], (ncclRedOp_t)0, "none", j));
    }
  }
  return testSuccess;
}

NCCL_WEAK struct testEngine ncclTestEngine = {
  /* .getBuffSize = */ BroadcastGetBuffSize,
  /* .runTest = */ BroadcastRunTest,
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,14,0)
  /* .initCommConfig = */ nullptr,
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0) || (defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0))
  /* .getDevCommRequirements = */ BroadcastGetDevCommRequirements,
#endif
};
