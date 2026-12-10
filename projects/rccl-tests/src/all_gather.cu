
/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <cstdlib>
#include "cuda_runtime.h"
#include "common.h"
#include "gin_sdma_allgather_policy.h"
#include "gin_sdma_allgather_reqs.h"
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
#include "nccl_device.h"
#include "rccl_vector_types.h"
#include "gin_sdma_devtime.h" // shared device-side (wall_clock64) timing scaffold
#include "gin_resource_sharing.h"  // --gin_resource_sharing mode selection
#endif

void AllGatherGetCollByteCount(size_t *sendcount, size_t *recvcount, size_t *paramcount, size_t *sendInplaceOffset, size_t *recvInplaceOffset, size_t count, size_t eltSize, int nranks) {
  size_t base = gin_sdma_allgather::chunkBaseCount(count, eltSize, nranks);
  *sendcount = base;
  *recvcount = base*nranks;
  *sendInplaceOffset = base;
  *recvInplaceOffset = 0;
  *paramcount = base;
}

testResult_t AllGatherInitData(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int rep, int in_place) {
  size_t sendcount = args->sendBytes / wordSize(type);
  size_t recvcount = args->expectedBytes / wordSize(type);
  int nranks = args->nProcs*args->nThreads*args->nGpus;

  for (int i=0; i<args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    int rank = ((args->proc*args->nThreads + args->thread)*args->nGpus + i);
    CUDACHECK(cudaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    void* data = in_place ? ((char*)args->recvbuffs[i])+rank*args->sendBytes : args->sendbuffs[i];
    TESTCHECK(InitData(data, sendcount, 0, type, ncclSum, 33*rep + rank, 1, 0));
    for (int j=0; j<nranks; j++) {
      TESTCHECK(InitData((char*)args->expected[i] + args->sendBytes*j, sendcount, 0, type, ncclSum, 33*rep + j, 1, 0));
    }
    CUDACHECK(cudaDeviceSynchronize());
  }
  return testSuccess;
}

testResult_t  AllGatherGetAlgoProtoChannels(ncclComm_t comm, size_t count, ncclDataType_t type, int* algo, int* proto, int* nchannels) {
  if(rcclTestsGetAlgoInfo == NULL) return testInternalError;
  NCCLCHECK(rcclTestsGetAlgoInfo(comm, ncclFunc_t::ncclFuncAllGather , count, type , 0, 0, 1, algo, proto, nchannels));
  return testSuccess;
}

testResult_t  AllGatherGetSymkInfo(ncclComm_t comm, size_t count, ncclDataType_t type, ncclRedOp_t op, int* algo, int* proto, int* nchannels) {
  if(rcclTestsGetSymkInfo == NULL) return testInternalError;
  NCCLCHECK(rcclTestsGetSymkInfo(comm, ncclFunc_t::ncclFuncAllGather , count, type , op, algo, proto, nchannels));
  return testSuccess;
}

testResult_t  AllGatherGetCollImplInfo(ncclComm_t comm, size_t count, ncclDataType_t type, ncclRedOp_t op,
    const void* sendbuff, void* recvbuff, int graphCapturing, int* algo, int* proto, int* nchannels) {
  if(rcclTestsGetCollImplInfo == NULL) return testInternalError;
  NCCLCHECK(rcclTestsGetCollImplInfo(comm, ncclFuncAllGather, count, type, op, sendbuff, recvbuff, graphCapturing, algo, proto, nchannels));
  return testSuccess;
}

void AllGatherGetBw(size_t count, size_t typesize, double sec, double* algBw, double* busBw, int nranks) {
  gin_sdma_allgather::bandwidthGBps(count, typesize, sec, nranks, algBw, busBw);
}

// -D 3 is GinHybridAllGatherKernel: LSA direct (small) + direct GIN puts (large).
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0)
testResult_t AllGatherGetDevCommRequirements(int deviceImpl, ncclDevCommRequirements* reqs, ncclComm_t comm) {
  return ginSdmaAllGatherDevCommRequirements(deviceImpl, reqs, comm, "GinHybridAllGatherKernel");
}
#elif defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
bool AllGatherGetDevCommRequirements(int deviceImpl, ncclDevCommRequirements* reqs) {
  return ginSdmaAllGatherDevCommRequirements(deviceImpl, reqs);
}
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// -D 3 launch settings for ginSdmaResolve*() (gin_sdma_allgather_reqs.h).
struct AllGatherSdmaColl {
  static constexpr const char* kThresholdEnv = gin_sdma_allgather::kAllGatherSdmaThresholdEnv;
  static constexpr size_t kDefaultThreshold = gin_sdma_allgather::kAllGatherSdmaThresholdDefault;
  static size_t hostThresholdDefault() {
    return gin_sdma_allgather::allGatherArchSdmaThreshold(ginSdmaGcnArchName());
  }
  static constexpr const char* kCtasEnv = gin_sdma_allgather::kAllGatherCtasEnv;
  static constexpr const char* kCtasAlias = gin_sdma_allgather::kAllGatherCtasEnvAlias;
  static constexpr int kSdmaCtas = gin_sdma_allgather::kAllGatherCtasSdma;
  static int lsaCtas(size_t chunkBytes) {
    static const gin_sdma_allgather::ArchLsaCtaLadder* ladder =
        gin_sdma_allgather::allGatherLsaCtaLadder(ginSdmaGcnArchName());
    return gin_sdma_allgather::archLsaCtas(ladder, chunkBytes);
  }
};

static inline size_t AllGatherResolveSdmaThreshold() {
  return ginSdmaResolveSdmaThreshold<AllGatherSdmaColl>();
}

// The words travel as double or float, which only moves bits here. An integer or char
// store may alias the window fields ncclGetLsaPointer() reads, so the compiler reloads
// them after every store; that made a 4-byte copy up to 2.7x slower on gfx950.
template <typename W>
__device__ void AllGatherLsaCopy(const char* src, ncclWindow_t recvwin, size_t recvoffset, size_t dstOff, size_t chunkBytes, int lsaRanks, int tid, int nthreads) {
  const W* s = (const W*)src;
  const size_t n = chunkBytes / sizeof(W);
  for (size_t i = tid; i < n; i += nthreads) {
    const W v = s[i];
    for (int lp = 0; lp < lsaRanks; lp++) {
      ((W*)((char*)ncclGetLsaPointer(recvwin, recvoffset, lp) + dstOff))[i] = v;
    }
  }
}

// Each rank stores its chunk into its slice of every LSA peer's recv buffer. AllGather
// only moves bytes, so the word width follows the architecture and alignment, not the
// element type, with a byte copy for chunks that are not 4-byte aligned. On gfx1250,
// 8-byte stores are up to 13% faster at the top of the LSA tier. On gfx942 and gfx950,
// 4-byte stores beat 8-byte ones (by up to 12% and 7%), and on gfx950 16-byte ones; the
// gfx950 crossover and CTA ladder were measured with them. In place, the store to this
// rank's own slice rewrites src with itself.
__device__ void AllGatherLsaDirect(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t chunkBytes, int rank, int lsaRanks, int tid, int nthreads) {
  const char* src = (const char*)ncclGetLocalPointer(sendwin, sendoffset);
  const size_t dstOff = gin_sdma_allgather::allGatherRecvSliceOffset(rank, chunkBytes);
  // Every peer pointer has this rank's alignment, but checking only its own makes the
  // gfx950 copy up to 8% slower.
  uintptr_t align = (uintptr_t)src | chunkBytes;
  for (int lp = 0; lp < lsaRanks; lp++) {
    align |= (uintptr_t)ncclGetLsaPointer(recvwin, recvoffset, lp) + dstOff;
  }
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  if ((align & 7) == 0) {
    AllGatherLsaCopy<double>(src, recvwin, recvoffset, dstOff, chunkBytes, lsaRanks, tid, nthreads);
    return;
  }
#endif
  if ((align & 3) == 0) {
    AllGatherLsaCopy<float>(src, recvwin, recvoffset, dstOff, chunkBytes, lsaRanks, tid, nthreads);
  } else {
    AllGatherLsaCopy<char>(src, recvwin, recvoffset, dstOff, chunkBytes, lsaRanks, tid, nthreads);
  }
}

// Single-node hybrid AllGather body (-D 3), factored out so both the production
// kernel and the device-timing kernel share one implementation:
//   chunkBytes <= sdmaThreshold: direct LSA (all CTAs).
//   chunkBytes >  sdmaThreshold: one GIN put per peer, issued by a single thread
//     (peer p is sent by CTA p % gridDim.x, thread p / gridDim.x); only the
//     receiving CTA waits on its signal (AllToAll pattern).
// Each invocation re-derives its entry barrier (LSA barrier for the small tier,
// GIN world barrier + signal read for the large tier), so back-to-back calls are
// self-synchronizing -- the timed kernel loops this body with no extra bookkeeping.
template <typename T>
__device__ void ginAllGatherBody(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, size_t sdmaThreshold, const struct ncclDevComm& devComm) {
  const size_t chunkBytes = count * sizeof(T);

  if (gin_sdma_allgather::chunkUsesLsaTier(chunkBytes, sdmaThreshold)) {
    ncclTeam lsa = ncclTeamLsa(devComm);
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int nthreads = blockDim.x * gridDim.x;

    ncclLsaBarrierSession<ncclCoopCta> lsaBar { ncclCoopCta(), devComm, lsa, devComm.lsaBarrier, blockIdx.x };
    lsaBar.sync(ncclCoopCta(), cuda::memory_order_relaxed);
    AllGatherLsaDirect(sendwin, sendoffset, recvwin, recvoffset, chunkBytes, devComm.rank, lsa.nRanks, tid, nthreads);
    lsaBar.sync(ncclCoopCta(), cuda::memory_order_release);
    return;
  }

  const int ginContext = 0;
  const unsigned int signalIndex = blockIdx.x;
  // GPU-locked, NOT --gin_resource_sharing: unlike alltoall/broadcast, the puts
  // here are spread across CTAs (peer r on CTA r%gridDim.x) and every CTA posts
  // the world barrier, so qps[peer] is multi-poster -- THREAD's lock elision would
  // race. Keep the SQ lock regardless of the CLI selection.
  ncclGin gin { devComm, ginContext, NCCL_GIN_RESOURCE_SHARING_GPU };
  const uint64_t signalValue = gin.readSignal(signalIndex);

  ncclBarrierSession<ncclCoopCta> bar { ncclCoopCta(), ncclTeamTagWorld(), gin, blockIdx.x };
  bar.sync(ncclCoopCta(), cuda::memory_order_acquire, ncclGinFenceLevel::Relaxed);

  // One put per (sender rank, peer), issued by exactly ONE thread. gin.put()
  // defaults to Coop = ncclCoopThread, i.e. it is a per-thread call: every thread
  // that reaches it submits its own SDMA descriptor and its own SignalInc. Peer r
  // is therefore owned by CTA (r % gridDim.x) -- so inbound completion for this
  // rank lands on signal (rank % gridDim.x) and only that CTA calls waitSignal
  // (the receivingCta idea from GinAlltoAllKernel) -- and, within that CTA, by
  // thread (r / gridDim.x). Dropping the threadIdx.x term would submit blockDim.x
  // duplicate puts per peer onto that peer's single SDMA queue and inflate its
  // signal by blockDim.x, making waitSignal return before the data landed.
  const int peerStride = gridDim.x;
  for (int r = blockIdx.x + (int)threadIdx.x * peerStride; r < devComm.nRanks;
       r += peerStride * (int)blockDim.x) {
    gin.put(ncclTeamWorld(devComm), r,
        recvwin, recvoffset + (size_t)devComm.rank * chunkBytes,
        sendwin, sendoffset,
        chunkBytes, TEST_GIN_WEAK_SIGNAL_INC(signalIndex));
  }
  // The puts above are per-thread; the flush below is CTA-collective and must not
  // run until every issuing thread in this CTA has submitted.
  __syncthreads();

  if (blockIdx.x == (devComm.rank % peerStride))
    gin.waitSignal(ncclCoopCta(), signalIndex, signalValue + devComm.nRanks);
  gin.flush(ncclCoopCta());

  bar.sync(ncclCoopCta(), cuda::memory_order_release, ncclGinFenceLevel::Relaxed);
}

// Single-node hybrid AllGather (-D 3): one AllGather via the shared body.
template <typename T>
__global__ void GinHybridAllGatherKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, size_t sdmaThreshold, struct ncclDevComm devComm) {
  (void)root;
  ginAllGatherBody<T>(sendwin, sendoffset, recvwin, recvoffset, count, sdmaThreshold, devComm);
}

// Device-timing kernel (shared gin_devtime methodology): run skip+loop back-to-back
// AllGather bodies under ONE persistent launch, bracketing only the timed region
// with wall_clock64() per CTA. Every body re-derives its entry barrier (a full
// inter-iteration sync), so looping is correct with no extra bookkeeping.
template <typename T>
__global__ void GinHybridAllGatherTimedKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, size_t sdmaThreshold, struct ncclDevComm devComm, int loop, int skip, long long* start_time, long long* end_time) {
  (void)root;
  for (int i = 0; i < skip + loop; i++) {
    if (i == skip) {
      __syncthreads();
      if (threadIdx.x == 0) start_time[blockIdx.x] = wall_clock64();
    }
    ginAllGatherBody<T>(sendwin, sendoffset, recvwin, recvoffset, count, sdmaThreshold, devComm);
  }
  __syncthreads();
  if (threadIdx.x == 0) end_time[blockIdx.x] = wall_clock64();
}

#endif
#endif

testResult_t AllGatherRunColl(void* sendbuff, size_t sendoffset, void* recvbuff, size_t recvoffset, size_t count, ncclDataType_t type, ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, int deviceImpl, void* bias = nullptr) {
  if (deviceImpl == 0) {
    char* sptr = (char*)sendbuff + sendoffset;
    char* rptr = (char*)recvbuff + recvoffset;
    NCCLCHECK(ncclAllGather(sptr, rptr, count, type, comm, stream));
  } else {
    switch(deviceImpl) {
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
      case 3: {
        // Size-adaptive CTA count (decoupled from -V), keyed off the same LSA<->SDMA
        // tier predicate the kernel evaluates: the architecture's ladder (16 CTAs
        // without one) for the direct-store LSA tier, few (4) for the GIN-put/SDMA
        // tier, where only nRanks threads issue the puts and extra CTAs are pure
        // barrier overhead. NCCL_GIN_ANVIL_SDMA_ALLGATHER_CTAS pins a fixed count
        // (diagnostic).
        const size_t agSdmaThreshold = AllGatherResolveSdmaThreshold();
        const size_t agChunkBytes = gin_sdma_allgather::chunkBytes(count, (size_t)wordSize(type));
        const int agGridCtas = ginSdmaResolveLaunchCtas<AllGatherSdmaColl>(agChunkBytes, agSdmaThreshold);
        TESTCHECK(ginSdmaLaunchDeviceKernel(SPECIALIZE_KERNEL(GinHybridAllGatherKernel, type, op), sendbuff, sendoffset, recvbuff, recvoffset, count, root, comm, stream, agSdmaThreshold, agGridCtas));
        return testSuccess;
      }
#endif
      default:
        return testNotImplemented;
    }
  }
  return testSuccess;
}

// Device-side (in-kernel wall_clock64) timing for the GIN-SDMA AllGather (-D 3),
// via the shared gin_devtime scaffold. Opt-in via --device_timing: 1=augment
// (print an extra #[ag-devtime] line next to the graph numbers), 2=device-time-only
// (report the in-kernel latency as the out-of-place metric; in-place keeps normal
// timing). loop/skip come from --devtime_loop/--devtime_skip (default 10/10); size-
// tier overrides via --devtime_loop_mid/_large and --devtime_skip_mid/_large. Self-
// selects the same size-adaptive CTA count as the perf path (decoupled from -V),
// threading the host-resolved per-collective sdmaThreshold so the timed tier matches
// the launched cfg.
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
testResult_t AllGatherDeviceTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place, double* outDeltaSec) {
  if (!deviceTimingMode) return testSuccess;

  // Only the GIN hybrid impl (-D 3) provisions the GIN signals/barriers the timed
  // body relies on. Other device impls would fault or hang on missing GIN state.
  if (deviceImpl != 3) return testSuccess;

  const size_t count = args->nbytes / wordSize(type);   // per-rank input-chunk count
  if (count == 0 || devtimeLoop < 1) return testSuccess;

  const size_t chunkBytes = gin_sdma_allgather::chunkBytes(count, (size_t)wordSize(type));
  int loop = 0;
  int skip = 0;
  gin_devtime::resolveLoopSkip(chunkBytes, loop, skip);

  auto kernel = SPECIALIZE_KERNEL(GinHybridAllGatherTimedKernel, type, op);
  if (kernel == nullptr) return testSuccess;

  const size_t sdmaThreshold = AllGatherResolveSdmaThreshold();
  const int gridCtas = ginSdmaResolveLaunchCtas<AllGatherSdmaColl>(chunkBytes, sdmaThreshold);
  double devUs = 0.0;
  TESTCHECK(gin_devtime::measure(args, gridCtas, loop,
      [&](int i, long long* d_start, long long* d_end) {
        ncclDevComm* devComm = testDevComms(args, i);
        ncclWindow_t sendwin = (ncclWindow_t)(in_place ? args->recvRegHandles[i] : args->sendRegHandles[i]);
        ncclWindow_t recvwin = (ncclWindow_t)args->recvRegHandles[i];
        size_t sendoff = in_place ? args->sendInplaceOffset * (size_t)devComm->rank : 0;
        size_t recvoff = in_place ? args->recvInplaceOffset * (size_t)devComm->rank : 0;
        kernel<<<gridCtas, 512, 0, args->streams[i]>>>(sendwin, sendoff, recvwin, recvoff, count, root, sdmaThreshold, *devComm,
                 loop, skip, d_start, d_end);
      },
      &devUs));

  if (outDeltaSec != nullptr) {
    *outDeltaSec = (devUs > 0.0) ? devUs * 1.0e-6 : -1.0;
    return testSuccess;
  }

  if (args->proc == 0 && args->thread == 0 && devUs > 0.0) {
    int nRanksGlobal = args->nProcs * args->nThreads * args->nGpus;
    const size_t totalBytes = chunkBytes * (size_t)nRanksGlobal;
    double sec = devUs * 1.0e-6;
    double algBw = 0.0, busBw = 0.0;
    gin_sdma_allgather::bandwidthGBps(count, (size_t)wordSize(type), sec, nRanksGlobal, &algBw, &busBw);
    const char* tierName = gin_sdma_allgather::chunkUsesLsaTier(chunkBytes, sdmaThreshold) ? "LSA" : "SDMA";
    snprintf(args->devtimeAugmentLine, sizeof(args->devtimeAugmentLine),
             "#[ag-devtime] size %12zu B  tier %-4s  ctas %2d  loop %2d skip %2d  devtime %10.2f us  algbw %8.2f GB/s  busbw %8.2f GB/s\n",
             totalBytes, tierName, gridCtas, loop, skip, devUs, algBw, busBw);
  }
  return testSuccess;
}
#else
testResult_t AllGatherDeviceTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place, double* outDeltaSec) {
  return testSuccess;  // device API path not available in this build
}
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// Tier report for -D 3. An all-peers DIRECT allgather whose transport the hybrid
// kernel picks per-rank, keyed on the same chunkBytes-vs-threshold crossover the
// device evaluates (chunkUsesLsaTier): <= threshold -> direct-LSA all-peers store;
// > threshold -> GIN-put (Anvil-SDMA). `count` here is the per-rank input-chunk
// element count (args->nbytes/eltSize), matching gin_sdma_allgather::chunkBytes.
testResult_t AllGatherGetDeviceImplInfo(int /*deviceImpl*/, size_t count, ncclDataType_t type,
    int /*nRanks*/, int /*lsaSize*/, char* algoOut, char* protoOut) {
  snprintf(algoOut, 16, "%s", "T-DIRECT");
  const size_t sdmaThreshold = AllGatherResolveSdmaThreshold();
  const size_t chunkBytes = gin_sdma_allgather::chunkBytes(count, (size_t)wordSize(type));
  snprintf(protoOut, 16, "%s", gin_sdma_allgather::chunkUsesLsaTier(chunkBytes, sdmaThreshold) ? "LSA" : "GIN");
  return testSuccess;
}
#else
testResult_t AllGatherGetDeviceImplInfo(int, size_t, ncclDataType_t, int, int, char* algoOut, char* protoOut) {
  snprintf(algoOut, 16, "%s", "T-DIRECT");
  snprintf(protoOut, 16, "%s", "GIN");
  return testSuccess;
}
#endif

struct testColl allGatherTest = {
  "AllGather",
  AllGatherGetCollByteCount,
  AllGatherInitData,
  AllGatherGetBw,
  AllGatherRunColl,
  AllGatherGetAlgoProtoChannels,
  AllGatherGetSymkInfo,
  AllGatherGetCollImplInfo,
  AllGatherDeviceTime,
  AllGatherGetDeviceImplInfo
};

void AllGatherGetBuffSize(size_t *sendcount, size_t *recvcount, size_t count, int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  AllGatherGetCollByteCount(sendcount, recvcount, &paramcount, &sendInplaceOffset, &recvInplaceOffset, count, /*eltSize=*/1, nranks);
}

testResult_t AllGatherRunTest(struct threadArgs* args, int root, ncclDataType_t type, const char* typeName, ncclRedOp_t op, const char* opName) {
  args->collTest = &allGatherTest;
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  for (int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    TESTCHECK(uploadGinResourceSharingMode());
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

  for (int i=0; i<type_count; i++) {
    TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], (ncclRedOp_t)0, "none", -1));
  }
  return testSuccess;
}

NCCL_WEAK struct testEngine ncclTestEngine = {
  /* .getBuffSize = */ AllGatherGetBuffSize,
  /* .runTest = */ AllGatherRunTest,
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,14,0)
  /* .initCommConfig = */ nullptr,
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0) || (defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0))
  /* .getDevCommRequirements = */ AllGatherGetDevCommRequirements,
#endif
};
