
/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <climits>
#include <cstdlib>
#include <mutex>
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
// The LL128 tier needs device resource requirements (2.29) for its staging buffer.
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0) && defined(NCCL_OS_LINUX)
#define AG_HAVE_LL128 1
#include "nccl_device/rccl_ptr.h"
#include "allgather_ll128.h"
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

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
#define AG_HAVE_LL 1
// LL buffer of the -D 3 LL tier. bufHandle is assigned during ncclDevCommCreate and
// nSlots by ncclLLA2ACreateRequirement; nSlots == 0 means no LL buffer, so the kernel
// never takes the LL tier. thread_local because with -p 1 each host thread links its own
// requirement node into its own requirements list. Without -p 1 only thread 0 fills
// these, and AllGatherRunTest copies its handle and cap to the other threads.
thread_local size_t g_agLLMaxBytes = 0;
thread_local ncclLLA2AHandle g_agLLHandle = {};
thread_local ncclDevResourceRequirements g_agLLReq = {};
// CTA budget of every -D 3 launch (NCCL_GIN_ANVIL_ALLGATHER_MAX_CTAS), 0 for none.
// AllGatherRunTest agrees it across threads and ranks, since every rank must launch the
// same grid.
thread_local size_t g_agMaxCtas = 0;

// Resolved LL cap the kernel and the launch grid use, or 0 without an LL buffer.
static inline size_t AllGatherLLMaxBytes() {
  return g_agLLHandle.nSlots != 0 ? g_agLLMaxBytes : 0;
}
#endif

#ifdef AG_HAVE_LL128
// Staging buffer of the -D 3 LL128 tier and its cap; g_agLL128Ready marks the handle
// assigned. AllGatherRunTest agrees the cap across ranks and threads.
thread_local size_t g_agLL128MaxBytes = 0;
thread_local bool g_agLL128Ready = false;
thread_local ncclDevResourceHandle_t g_agLL128Buf = 0;
thread_local ncclDevResourceRequirements g_agLL128Req = {};
// The LL cap without and with the LL128 tier; AllGatherRunTest picks one from the agreed
// LL128 cap (allGatherLLCapWithLL128).
thread_local size_t g_agLLMaxBytesWithout = 0;
thread_local size_t g_agLLMaxBytesWith = 0;

static inline size_t AllGatherLL128MaxBytes() {
  return g_agLL128Ready ? g_agLL128MaxBytes : 0;
}

// 1 when the device code has the LL128 line store (the cooperative-atomic builtins);
// the host pass always sees RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS as 0.
__global__ void AllGatherLL128ProbeKernel(int* out) { *out = RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS; }

// Runs the probe once per process on the current device; false if it cannot run.
static bool AllGatherLL128DeviceHasLineStore() {
  static std::once_flag once;
  static bool has = false;
  std::call_once(once, [] {
    int* d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return;
    int h = 0;
    AllGatherLL128ProbeKernel<<<1, 1>>>(d);
    has = cudaGetLastError() == cudaSuccess && cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
          h == 1;
    (void)cudaFree(d);
  });
  return has;
}

// LL128 geometry for one chunk, with the NCCL_GIN_ANVIL_ALLGATHER_LL128_{CTAS,THREADS}
// pins read once per process.
static inline gin_sdma_allgather::AllGatherLL128Config AllGatherResolveLL128Config(int nRanks, size_t chunkBytes) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return gin_sdma_allgather::allGatherLL128Config(nRanks, chunkBytes);
#else
  static const size_t ctas = gin_sdma_allgather::parseCtasEnv(gin_sdma_allgather::kAllGatherLL128CtasEnv);
  static const size_t threads = gin_sdma_allgather::parseCtasEnv(gin_sdma_allgather::kAllGatherLL128ThreadsEnv);
  return gin_sdma_allgather::allGatherLL128Config(nRanks, chunkBytes, ctas, threads, g_agMaxCtas);
#endif
}
#else
static inline size_t AllGatherLL128MaxBytes() { return 0; }
#endif

// -D 3 is GinHybridAllGatherKernel: LL (tiny) + LSA direct (small) + direct GIN puts
// (large), or GinAllGatherLL128Kernel for the LL128 tier between LL and GIN puts.
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0)
testResult_t AllGatherGetDevCommRequirements(int deviceImpl, ncclDevCommRequirements* reqs, ncclComm_t comm) {
  testResult_t res = ginSdmaAllGatherDevCommRequirements(deviceImpl, reqs, comm, "GinHybridAllGatherKernel");
  if (res != testSuccess || deviceImpl != 3) return res;
#if defined(AG_HAVE_LL) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
  g_agLLHandle = {};
  const int lsaRanks = ncclTeamLsa(comm).nRanks;
#ifdef AG_HAVE_LL128
  // LL128 overtakes LL at small sizes, so its cap comes first. Two banks of nRanks
  // staging slots, (cap / 1920) * 2 KiB each, plus the epoch cells.
  int nRanks = 0;
  NCCLCHECK(ncclCommCount(comm, &nRanks));
  g_agLL128Ready = false;
  g_agLL128Buf = 0;
  g_agLL128MaxBytes = gin_sdma_allgather::allGatherLL128Capable(nRanks, lsaRanks)
                          ? gin_sdma_allgather::resolveLL128MaxBytesFromEnv(ginSdmaGcnArchName(),
                                                                            AllGatherLL128DeviceHasLineStore())
                          : 0;
  if (g_agLL128MaxBytes > 0) {
    g_agLL128Req = {};
    g_agLL128Req.bufferSize = gin_sdma_allgather::allGatherLL128BufferBytes(nRanks, g_agLL128MaxBytes);
    g_agLL128Req.bufferAlign = 128;
    g_agLL128Req.outBufferHandle = &g_agLL128Buf;
    g_agLL128Req.next = reqs->resourceRequirementsList;
    reqs->resourceRequirementsList = &g_agLL128Req;
    g_agLL128Ready = true;
  }
#endif
  // The LL buffer follows the cap without LL128, which AllGatherRunTest falls back to when
  // the agreed LL128 cap does not take every size the cap with LL128 gives up.
  const size_t archLLMaxBytes = gin_sdma_allgather::allGatherArchLLMaxBytes(ginSdmaGcnArchName());
  const size_t llWithout = gin_sdma_allgather::resolveLLMaxBytesFromEnv(archLLMaxBytes);
#ifdef AG_HAVE_LL128
  g_agLLMaxBytesWithout = llWithout;
  g_agLLMaxBytesWith = gin_sdma_allgather::resolveLLMaxBytesFromEnv(
      gin_sdma_allgather::allGatherLLRankCap(archLLMaxBytes, lsaRanks, /*withLL128=*/true));
  g_agLLMaxBytes = gin_sdma_allgather::allGatherLLCapWithLL128(llWithout, g_agLLMaxBytesWith, AllGatherLL128MaxBytes());
#else
  g_agLLMaxBytes = llWithout;
#endif
  if (llWithout > 0) {
    const int nSlots = ncclLLA2ACalcSlots(gin_sdma_allgather::allGatherLLSlots(lsaRanks),
                                          /*maxEltSize=*/8);
    NCCLCHECK(ncclLLA2ACreateRequirement(gin_sdma_allgather::kAllGatherCtasLLMax, nSlots, &g_agLLHandle, &g_agLLReq));
    g_agLLReq.next = reqs->resourceRequirementsList;
    reqs->resourceRequirementsList = &g_agLLReq;
  }
#endif
  return testSuccess;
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
  static size_t hostThresholdDefault() { return kDefaultThreshold; }
  static constexpr const char* kCtasEnv = gin_sdma_allgather::kAllGatherCtasEnv;
  static constexpr const char* kCtasAlias = gin_sdma_allgather::kAllGatherCtasEnvAlias;
  static constexpr int kSdmaCtas = gin_sdma_allgather::kAllGatherCtasSdma;
  static int lsaCtas(size_t) { return gin_sdma_allgather::kAllGatherCtasLsa; }
};

static inline size_t AllGatherResolveSdmaThreshold() {
  return ginSdmaResolveSdmaThreshold<AllGatherSdmaColl>();
}

// Launched grid for the tier the kernel will pick from the same inputs, within the CTA
// budget. The LL tier indexes its LL buffer by blockIdx.x, the other tiers their
// barrier/signal pools.
static inline int AllGatherLaunchCtas(size_t chunkBytes, size_t sdmaThreshold, size_t llMaxBytes,
                                      size_t sendoffset, size_t recvoffset, int lsaRanks) {
  const gin_sdma_allgather::AllGatherTier tier =
      gin_sdma_allgather::allGatherTier(chunkBytes, sdmaThreshold, llMaxBytes, sendoffset, recvoffset);
  const int otherCtas = tier == gin_sdma_allgather::AllGatherTier::LL
                            ? 0
                            : ginSdmaResolveLaunchCtas<AllGatherSdmaColl>(chunkBytes, sdmaThreshold);
  return gin_sdma_allgather::allGatherLaunchCtas(tier, chunkBytes, ginSdmaResolveCtasEnv<AllGatherSdmaColl>(), lsaRanks,
                                                 otherCtas, g_agMaxCtas);
}

template <typename T>
__device__ void AllGatherLsaDirect(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int rank, int lsaRanks, int tid, int nthreads) {
  T* src = (T*)ncclGetLocalPointer(sendwin, sendoffset);
  const size_t dstOff = gin_sdma_allgather::allGatherRecvSliceOffset(rank, count);
  for (size_t i = tid; i < count; i += nthreads) {
    T value = src[i];
    for (int lp = 0; lp < lsaRanks; lp++) {
      T* dst = (T*)ncclGetLsaPointer(recvwin, recvoffset, lp) + dstOff;
      dst[i] = value;
    }
  }
}

// LL tier (see gin_sdma_allgather_policy.h): the chunk is split evenly over the grid, at
// most kAllGatherLLPacksPerEpoch packs per CTA per epoch. CTA b moves packs
// [b*ppe, b*ppe + ppe) of every rank's chunk per epoch, then the next gridDim.x*ppe.
// Slot peer*n + p of CTA b holds pack p of that epoch from LSA peer `peer`. Each CTA runs
// the same epochs on every rank, which is what makes the per-CTA epoch-parity slot sets
// reuse-safe.
__device__ void AllGatherLL(ncclLLA2ASession<ncclCoopCta>& ll, ncclWindow_t sendwin, size_t sendoffset,
                            ncclWindow_t recvwin, size_t recvoffset, size_t chunkBytes, ncclTeam lsa) {
  const uint64_t* src = (const uint64_t*)ncclGetLocalPointer(sendwin, sendoffset);
  uint64_t* dst = (uint64_t*)ncclGetLocalPointer(recvwin, recvoffset);
  const int nPacks = (int)(chunkBytes / 8);
  const int t = threadIdx.x;
  const int tn = blockDim.x;
  const int ppe = gin_sdma_allgather::allGatherLLPacksPerEpoch(nPacks, (int)gridDim.x);
  constexpr int Unroll = 8;
  for (int base = blockIdx.x * ppe; base < nPacks; base += gridDim.x * ppe) {
    const int n = min(nPacks - base, ppe);
    if (t < n) ll.bcast(/*slot=*/n * lsa.rank + t, src[base + t]);
    const int total = lsa.nRanks * n;
    for (int i0 = t; i0 < total; i0 += Unroll * tn) {
      const int cnt = min(Unroll, (total - i0 + tn - 1) / tn);
      uint64_t got[Unroll];
      ll.recvUnrolled</*MinEltCount=*/1, Unroll>(i0, cnt, tn, got);
      for (int u = 0; u < cnt; u++) {
        const int i = i0 + u * tn;
        dst[gin_sdma_allgather::allGatherRecvSliceOffset(i / n, nPacks) + base + i % n] = got[u];
      }
    }
    ll.endEpoch(ncclCoopCta());
  }
}

// Single-node hybrid AllGather body (-D 3) of the barrier tiers, factored out so both
// the production kernel and the device-timing kernel share one implementation:
//   chunkBytes <= sdmaThreshold: direct LSA (all CTAs).
//   chunkBytes >  sdmaThreshold: one GIN put per peer, issued by a single thread
//     (peer p is sent by CTA p % gridDim.x, thread p / gridDim.x); only the
//     receiving CTA waits on its signal (AllToAll pattern).
// Each invocation re-derives its entry barrier (LSA barrier for the small tier,
// GIN world barrier + signal read for the large tier), so back-to-back calls are
// self-synchronizing -- the timed kernel loops this body with no extra bookkeeping.
// The kernels run the LL tier (AllGatherLL) themselves, ahead of this body.
template <typename T>
__device__ void ginAllGatherBody(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, size_t sdmaThreshold, const struct ncclDevComm& devComm) {
  const size_t chunkBytes = count * sizeof(T);

  if (gin_sdma_allgather::chunkUsesLsaTier(chunkBytes, sdmaThreshold)) {
    ncclTeam lsa = ncclTeamLsa(devComm);
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int nthreads = blockDim.x * gridDim.x;

    ncclLsaBarrierSession<ncclCoopCta> lsaBar { ncclCoopCta(), devComm, lsa, devComm.lsaBarrier, blockIdx.x };
    lsaBar.sync(ncclCoopCta(), cuda::memory_order_relaxed);
    AllGatherLsaDirect<T>(sendwin, sendoffset, recvwin, recvoffset, count, devComm.rank, lsa.nRanks, tid, nthreads);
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
  // No exit barrier: waitSignal completes the inbound chunks (each SignalInc lands
  // after its put's data) and flush completes this rank's outbound puts. Both open
  // with a CTA sync, so every thread has submitted its puts before either runs.
  if (blockIdx.x == (devComm.rank % peerStride))
    gin.waitSignal(ncclCoopCta(), signalIndex, signalValue + devComm.nRanks);
  gin.flush(ncclCoopCta());
}

// Single-node hybrid AllGather (-D 3): one AllGather, LL or via the shared body.
template <typename T>
__global__ void GinHybridAllGatherKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, size_t sdmaThreshold, struct ncclDevComm devComm, ncclLLA2AHandle llHandle, size_t llMaxBytes) {
  (void)root;
  const size_t chunkBytes = count * sizeof(T);
  if (gin_sdma_allgather::allGatherTier(chunkBytes, sdmaThreshold, llMaxBytes, sendoffset, recvoffset) ==
      gin_sdma_allgather::AllGatherTier::LL) {
    ncclTeam lsa = ncclTeamLsa(devComm);
    ncclLLA2ASession<ncclCoopCta> ll { ncclCoopCta(), devComm, lsa, llHandle, blockIdx.x, /*maxElts=*/(int)blockDim.x };
    AllGatherLL(ll, sendwin, sendoffset, recvwin, recvoffset, chunkBytes, lsa);
    return;
  }
  ginAllGatherBody<T>(sendwin, sendoffset, recvwin, recvoffset, count, sdmaThreshold, devComm);
}

// Device-timing kernel (shared gin_devtime methodology): run skip+loop back-to-back
// AllGather bodies under ONE persistent launch, bracketing only the timed region
// with wall_clock64() per CTA. Every body re-derives its entry barrier (a full
// inter-iteration sync) or, in the LL tier, advances the one session's epoch, so
// looping is correct with no extra bookkeeping.
template <typename T>
__global__ void GinHybridAllGatherTimedKernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin, size_t recvoffset, size_t count, int root, size_t sdmaThreshold, struct ncclDevComm devComm, ncclLLA2AHandle llHandle, size_t llMaxBytes, int loop, int skip, long long* start_time, long long* end_time) {
  (void)root;
  const size_t chunkBytes = count * sizeof(T);
  auto timedLoop = [&](auto&& body) {
    for (int i = 0; i < skip + loop; i++) {
      if (i == skip) {
        __syncthreads();
        if (threadIdx.x == 0) start_time[blockIdx.x] = wall_clock64();
      }
      body();
    }
    __syncthreads();
    if (threadIdx.x == 0) end_time[blockIdx.x] = wall_clock64();
  };
  if (gin_sdma_allgather::allGatherTier(chunkBytes, sdmaThreshold, llMaxBytes, sendoffset, recvoffset) ==
      gin_sdma_allgather::AllGatherTier::LL) {
    ncclTeam lsa = ncclTeamLsa(devComm);
    ncclLLA2ASession<ncclCoopCta> ll { ncclCoopCta(), devComm, lsa, llHandle, blockIdx.x, /*maxElts=*/(int)blockDim.x };
    timedLoop([&] { AllGatherLL(ll, sendwin, sendoffset, recvwin, recvoffset, chunkBytes, lsa); });
    return;
  }
  timedLoop([&] { ginAllGatherBody<T>(sendwin, sendoffset, recvwin, recvoffset, count, sdmaThreshold, devComm); });
}

#ifdef AG_HAVE_LL128
// LL128 tier (allgather_ll128.h) on a (peerCtas, blocksPerPeer) grid; slotBytes is
// the agreed cap's staging slot, the same on every rank.
__global__ void GinAllGatherLL128Kernel(ncclWindow_t sendwin, size_t sendoffset, ncclWindow_t recvwin,
                                        size_t recvoffset, size_t chunkBytes, size_t slotBytes,
                                        struct ncclDevComm devComm, ncclDevResourceHandle buf) {
  ag_ll128::allGatherBody(sendwin, sendoffset, recvwin, recvoffset, chunkBytes, slotBytes, devComm, buf);
}

// Lowest and highest epoch cell of the staging buffer. Only GinAllGatherLL128Kernel writes
// the cells, each launch every cell, so both equal the LL128 launches so far.
__global__ void AllGatherLL128EpochsKernel(struct ncclDevComm devComm, ncclDevResourceHandle buf, size_t slotBytes,
                                           uint32_t* out) {
  const uint32_t* epochs = (const uint32_t*)((const char*)ncclGetResourceBufferLocalPointer(devComm, buf) +
                                             2 * (size_t)devComm.nRanks * slotBytes);
  uint32_t lo = UINT32_MAX, hi = 0;
  for (int e = 0; e < gin_sdma_allgather::kAllGatherLL128CtasMax; e++) {
    lo = epochs[e] < lo ? epochs[e] : lo;
    hi = epochs[e] > hi ? epochs[e] : hi;
  }
  out[0] = lo;
  out[1] = hi;
}
#endif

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
        // Size-adaptive CTA count (decoupled from -V), keyed off the same tier
        // predicate the kernel evaluates: allGatherLLCtas (packs per CTA shrink with the
        // LSA ranks) for the LL tier,
        // ~16 CTAs for the direct-store LSA tier, few (4) for the GIN-put/SDMA tier
        // where only nRanks threads issue the puts and extra CTAs are pure barrier
        // overhead. NCCL_GIN_ANVIL_SDMA_ALLGATHER_CTAS pins a fixed count (diagnostic), and
        // NCCL_GIN_ANVIL_ALLGATHER_MAX_CTAS caps every tier, LL128 included.
        const size_t agSdmaThreshold = AllGatherResolveSdmaThreshold();
        const size_t agLLMaxBytes = AllGatherLLMaxBytes();
        const size_t agChunkBytes = gin_sdma_allgather::chunkBytes(count, (size_t)wordSize(type));
        ncclDevComm* devComm = (ncclDevComm*)comm;
#ifdef AG_HAVE_LL128
        if (gin_sdma_allgather::allGatherTier(agChunkBytes, agSdmaThreshold, agLLMaxBytes, sendoffset, recvoffset,
                                              AllGatherLL128MaxBytes()) == gin_sdma_allgather::AllGatherTier::LL128) {
          const gin_sdma_allgather::AllGatherLL128Config ll128 =
              AllGatherResolveLL128Config(devComm->nRanks, agChunkBytes);
          GinAllGatherLL128Kernel<<<dim3(ll128.peerCtas, ll128.blocksPerPeer), ll128.threads, 0, stream>>>(
              (ncclWindow_t)sendbuff, sendoffset, (ncclWindow_t)recvbuff, recvoffset, agChunkBytes,
              gin_sdma_allgather::allGatherLL128SlotBytes(g_agLL128MaxBytes), *devComm, g_agLL128Buf);
          return testSuccess;
        }
#endif
        const int agGridCtas = AllGatherLaunchCtas(agChunkBytes, agSdmaThreshold, agLLMaxBytes, sendoffset, recvoffset,
                                                   devComm->lsaSize);
        auto kernel = SPECIALIZE_KERNEL(GinHybridAllGatherKernel, type, op);
        if (kernel == nullptr) return testNotImplemented;
        kernel<<<agGridCtas, gin_sdma_allgather::kAllGatherLLThreads, 0, stream>>>((ncclWindow_t)sendbuff, sendoffset,
            (ncclWindow_t)recvbuff, recvoffset, count, root, agSdmaThreshold, *devComm, g_agLLHandle, agLLMaxBytes);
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
#ifdef AG_HAVE_LL128
// Seconds per production launch over `loop` launches after `skip`, on the host clock like
// the host loop, the MAX across threads and ranks.
static testResult_t AllGatherHostTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root,
                                      int in_place, size_t count, int skip, int loop, double* outSec) {
  auto launchAll = [&]() -> testResult_t {
    for (int i = 0; i < args->nGpus; i++) {
      CUDACHECK(cudaSetDevice(args->gpus[i]));
      ncclDevComm* devComm = testDevComms(args, i);
      void* sendwin = in_place ? args->recvRegHandles[i] : args->sendRegHandles[i];
      const size_t sendoff = in_place ? args->sendInplaceOffset * (size_t)devComm->rank : 0;
      const size_t recvoff = in_place ? args->recvInplaceOffset * (size_t)devComm->rank : 0;
      TESTCHECK(AllGatherRunColl(sendwin, sendoff, args->recvRegHandles[i], recvoff, count, type, op, root,
                                 (ncclComm_t)devComm, args->streams[i], deviceImpl));
    }
    return testSuccess;
  };
  for (int it = 0; it < skip; it++) TESTCHECK(launchAll());
  TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  Barrier(args);
  timer tim;
  for (int it = 0; it < loop; it++) TESTCHECK(launchAll());
  TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  double sec = tim.elapsed() / loop;
  Allreduce(args, &sec, /*max*/3);
  *outSec = sec;
  return testSuccess;
}
#endif

// The --device_timing=1 line, from proc 0 thread 0. `clock` names how `us` was timed.
static void AllGatherAugmentLine(struct threadArgs* args, size_t count, ncclDataType_t type, const char* tierName,
                                 int ctas, int loop, int skip, const char* clock, double us) {
  if (args->proc != 0 || args->thread != 0 || us <= 0.0) return;
  const int nRanksGlobal = args->nProcs * args->nThreads * args->nGpus;
  const size_t totalBytes = count * (size_t)wordSize(type) * (size_t)nRanksGlobal;
  double algBw = 0.0, busBw = 0.0;
  gin_sdma_allgather::bandwidthGBps(count, (size_t)wordSize(type), us * 1.0e-6, nRanksGlobal, &algBw, &busBw);
  snprintf(args->devtimeAugmentLine, sizeof(args->devtimeAugmentLine),
           "#[ag-devtime] size %12zu B  tier %-4s  ctas %2d  loop %2d skip %2d  %s %10.2f us  algbw %8.2f GB/s  busbw %8.2f GB/s\n",
           totalBytes, tierName, ctas, loop, skip, clock, us, algBw, busBw);
}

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
  const size_t llMaxBytes = AllGatherLLMaxBytes();
  // The in-place offsets are multiples of the 16-byte-aligned chunk, so every rank and
  // both placements resolve the same tier and grid as out-of-place (offsets 0).
  const gin_sdma_allgather::AllGatherTier tier =
      gin_sdma_allgather::allGatherTier(chunkBytes, sdmaThreshold, llMaxBytes, 0, 0, AllGatherLL128MaxBytes());
  // The timed kernel has no LL128 tier, so LL128 sizes time the production launches on the
  // host clock: the metric under --device_timing=2, which skips the host loop. Both modes
  // print a "hosttime" line, which under =2 marks the row as host-timed.
#ifdef AG_HAVE_LL128
  if (tier == gin_sdma_allgather::AllGatherTier::LL128) {
    double sec = -1.0;
    TESTCHECK(AllGatherHostTime(args, type, op, root, in_place, count, skip, loop, &sec));
    if (outDeltaSec != nullptr) *outDeltaSec = sec;
    if (in_place == 0) {
      const gin_sdma_allgather::AllGatherLL128Config ll128 =
          AllGatherResolveLL128Config(testDevComms(args, 0)->nRanks, chunkBytes);
      AllGatherAugmentLine(args, count, type, "LL128", ll128.peerCtas * ll128.blocksPerPeer, loop, skip, "hosttime",
                           sec * 1.0e6);
    }
    return testSuccess;
  }
#endif
  const int gridCtas = AllGatherLaunchCtas(chunkBytes, sdmaThreshold, llMaxBytes, 0, 0, testDevComms(args, 0)->lsaSize);
  double devUs = 0.0;
  TESTCHECK(gin_devtime::measure(args, gridCtas, loop,
      [&](int i, long long* d_start, long long* d_end) {
        ncclDevComm* devComm = testDevComms(args, i);
        ncclWindow_t sendwin = (ncclWindow_t)(in_place ? args->recvRegHandles[i] : args->sendRegHandles[i]);
        ncclWindow_t recvwin = (ncclWindow_t)args->recvRegHandles[i];
        size_t sendoff = in_place ? args->sendInplaceOffset * (size_t)devComm->rank : 0;
        size_t recvoff = in_place ? args->recvInplaceOffset * (size_t)devComm->rank : 0;
        kernel<<<gridCtas, gin_sdma_allgather::kAllGatherLLThreads, 0, args->streams[i]>>>(sendwin, sendoff, recvwin, recvoff,
                 count, root, sdmaThreshold, *devComm, g_agLLHandle, llMaxBytes, loop, skip, d_start, d_end);
      },
      &devUs));

  if (outDeltaSec != nullptr) {
    *outDeltaSec = (devUs > 0.0) ? devUs * 1.0e-6 : -1.0;
    return testSuccess;
  }

  const char* tierName = tier == gin_sdma_allgather::AllGatherTier::LL    ? "LL"
                         : tier == gin_sdma_allgather::AllGatherTier::Lsa ? "LSA"
                                                                          : "SDMA";
  AllGatherAugmentLine(args, count, type, tierName, gridCtas, loop, skip, "devtime", devUs);
  return testSuccess;
}
#else
testResult_t AllGatherDeviceTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place, double* outDeltaSec) {
  return testSuccess;  // device API path not available in this build
}
#endif

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
// Tier report for -D 3. An all-peers DIRECT allgather whose transport the hybrid
// kernel picks per-rank, keyed on the same tier predicate the device evaluates
// (allGatherTier): <= LL cap -> LL; <= LL128 cap -> LL128 (GinAllGatherLL128Kernel);
// <= threshold -> direct-LSA all-peers store;
// > threshold -> GIN-put (Anvil-SDMA). `count` here is the per-rank input-chunk
// element count (args->nbytes/eltSize), matching gin_sdma_allgather::chunkBytes.
testResult_t AllGatherGetDeviceImplInfo(int /*deviceImpl*/, size_t count, ncclDataType_t type,
    int /*nRanks*/, int /*lsaSize*/, char* algoOut, char* protoOut) {
  snprintf(algoOut, 16, "%s", "T-DIRECT");
  const size_t sdmaThreshold = AllGatherResolveSdmaThreshold();
  const size_t chunkBytes = gin_sdma_allgather::chunkBytes(count, (size_t)wordSize(type));
  const gin_sdma_allgather::AllGatherTier tier =
      gin_sdma_allgather::allGatherTier(chunkBytes, sdmaThreshold, AllGatherLLMaxBytes(), 0, 0,
                                        AllGatherLL128MaxBytes());
  snprintf(protoOut, 16, "%s", tier == gin_sdma_allgather::AllGatherTier::LL      ? "LL"
                               : tier == gin_sdma_allgather::AllGatherTier::LL128 ? "LL128"
                               : tier == gin_sdma_allgather::AllGatherTier::Lsa   ? "LSA"
                                                                                  : "GIN");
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

#ifdef AG_HAVE_LL128
// Prints the epoch cells of GPU 0's LL128 staging buffer: the LL128 launches of the run.
static testResult_t AllGatherReportLL128Epochs(struct threadArgs* args) {
  if (args->proc != 0 || args->thread != 0 || AllGatherLL128MaxBytes() == 0) return testSuccess;
  CUDACHECK(cudaSetDevice(args->gpus[0]));
  uint32_t* d = nullptr;
  CUDACHECK(cudaMalloc(&d, 2 * sizeof(uint32_t)));
  AllGatherLL128EpochsKernel<<<1, 1>>>(*testDevComms(args, 0), g_agLL128Buf,
                                       gin_sdma_allgather::allGatherLL128SlotBytes(g_agLL128MaxBytes), d);
  CUDACHECK(cudaGetLastError());
  uint32_t h[2] = {};
  CUDACHECK(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost));
  CUDACHECK(cudaFree(d));
  printf("#[ag-ll128] epoch cells min %u max %u\n", h[0], h[1]);
  return testSuccess;
}
#endif

testResult_t AllGatherRunTest(struct threadArgs* args, int root, ncclDataType_t type, const char* typeName, ncclRedOp_t op, const char* opName) {
  args->collTest = &allGatherTest;
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  for (int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    TESTCHECK(uploadGinResourceSharingMode());
  }
#endif
#ifdef AG_HAVE_LL
  if (deviceImpl == 3) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const size_t envMaxCtas = gin_sdma_allgather::kAllGatherCtasUnset;
#else
    static const size_t envMaxCtas = gin_sdma_allgather::parseCtasEnv(gin_sdma_allgather::kAllGatherMaxCtasEnv);
#endif
    long long maxCtas = envMaxCtas == gin_sdma_allgather::kAllGatherCtasUnset || envMaxCtas == 0
                            ? LLONG_MAX
                            : (long long)envMaxCtas;
    Allreduce(args, &maxCtas, /*min*/2);
    g_agMaxCtas = maxCtas == LLONG_MAX ? 0 : (size_t)maxCtas;
  }
#endif
#if defined(AG_HAVE_LL) && NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0)
  // Without -p 1 only host thread 0 created the devComms, so only it holds the LL
  // buffer, the LL128 staging buffer and their caps. The handles are offsets
  // ncclDevCommCreate derives from the requirements list alone, the same for every
  // devComm created from that list, so the other threads take thread 0's copy. The caps
  // come from per-process environment; MIN across threads and MPI ranks agrees them,
  // since every rank must pick the same tier.
  if (deviceImpl == 3) {
    struct Shared {
      ncclLLA2AHandle llHandle;
      size_t llMaxBytes;
#ifdef AG_HAVE_LL128
      size_t llMaxBytesWithout;
      size_t llMaxBytesWith;
      bool ll128Ready;
      ncclDevResourceHandle_t ll128Buf;
      size_t ll128MaxBytes;
#endif
    };
    static std::mutex sharedMutex;
    static Shared shared = {};
    if (args->thread == 0) {
      std::lock_guard<std::mutex> lock(sharedMutex);
      shared.llHandle = g_agLLHandle;
      shared.llMaxBytes = g_agLLMaxBytes;
#ifdef AG_HAVE_LL128
      shared.llMaxBytesWithout = g_agLLMaxBytesWithout;
      shared.llMaxBytesWith = g_agLLMaxBytesWith;
      shared.ll128Ready = g_agLL128Ready;
      shared.ll128Buf = g_agLL128Buf;
      shared.ll128MaxBytes = g_agLL128MaxBytes;
#endif
    }
    Barrier(args);
    if (args->thread != 0) {
      std::lock_guard<std::mutex> lock(sharedMutex);
      if (g_agLLHandle.nSlots == 0) {
        g_agLLHandle = shared.llHandle;
        g_agLLMaxBytes = shared.llMaxBytes;
#ifdef AG_HAVE_LL128
        g_agLLMaxBytesWithout = shared.llMaxBytesWithout;
        g_agLLMaxBytesWith = shared.llMaxBytesWith;
#endif
      }
#ifdef AG_HAVE_LL128
      if (!g_agLL128Ready) {
        g_agLL128Ready = shared.ll128Ready;
        g_agLL128Buf = shared.ll128Buf;
        g_agLL128MaxBytes = shared.ll128MaxBytes;
      }
#endif
    }
#ifdef AG_HAVE_LL128
    // Peers address this rank's staging buffer with the slot size of the agreed cap, so
    // every rank provisioned at least that much.
    long long ll128Max = (long long)AllGatherLL128MaxBytes();
    for (int i = 0; i < args->nGpus; i++) {
      const ncclDevComm* devComm = testDevComms(args, i);
      if (!gin_sdma_allgather::allGatherLL128Capable(devComm->nRanks, devComm->lsaSize)) ll128Max = 0;
    }
    // Peers also push at their own staging handle. The resource buffer is laid out in
    // requirements-list order with the LL buffer ahead of it, so a per-rank LL cap moves
    // the handle; LL128 runs only where every rank's handle is the same.
    long long ll128BufMin = (long long)g_agLL128Buf;
    long long ll128BufMax = ll128BufMin;
    Allreduce(args, &ll128BufMin, /*min*/2);
    Allreduce(args, &ll128BufMax, /*max*/3);
    if (ll128BufMin != ll128BufMax) ll128Max = 0;
    Allreduce(args, &ll128Max, /*min*/2);
    g_agLL128MaxBytes = (size_t)ll128Max;
    // The LL cap shrinks only where the agreed LL128 cap takes over.
    g_agLLMaxBytes = gin_sdma_allgather::allGatherLLCapWithLL128(g_agLLMaxBytesWithout, g_agLLMaxBytesWith,
                                                                 AllGatherLL128MaxBytes());
#endif
    long long llMax = (long long)AllGatherLLMaxBytes();
    Allreduce(args, &llMax, /*min*/2);
    g_agLLMaxBytes = (size_t)llMax;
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
#ifdef AG_HAVE_LL128
  if (deviceImpl == 3) TESTCHECK(AllGatherReportLL128Epochs(args));
#endif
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
