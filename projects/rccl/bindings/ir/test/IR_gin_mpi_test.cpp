/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * IR_gin_mpi_test.cpp — multi-rank functional test for the bucket [C]
 * GIN / composite barrier thunks exported by librccl_device.bc.
 *
 * Unlike IR_test.cpp (single process, structural + link coverage only), this
 * binary stands up a real multi-rank ncclComm with an established GIN connection
 * and drives these bitcode thunks end-to-end on device:
 *
 *   ncclGinBarrierSessionInit / ncclGinBarrierSessionSync   (rail GIN barrier)
 *   ncclBarrierSessionInit     / ncclBarrierSessionSync     (composite barrier)
 *   ncclBarrierSessionInitWorld_P / ncclBarrierSessionSync_P (world hybrid barrier)
 *   ncclGinBarrierSessionInit_P / ncclGinBarrierSessionSync_P (world GIN barrier)
 *   ncclGinPut_P / PutValue_P / Signal_P / Flush_P and the signal, counter and
 *   context shims                                          (GIN data path)
 *
 * It is a separate binary because a GIN barrier is inherently collective: it
 * signals peer ranks over the network, so it needs MPI (>=2 ranks on >=2
 * GPUs), the host RCCL library (ncclCommInitRank / ncclDevCommCreate) AND the
 * device bitcode linked in for the thunks — none of which the single-process
 * IR_test harness provides.
 *
 * Modeled on test/transport/GinDeviceMPITests.cpp::Barrier_TwoRanks, but the
 * kernels call the exported C thunks from the bitcode instead of the C++
 * ncclGinBarrierSession<> / ncclBarrierSession<> templates directly — that is
 * what makes this a test of librccl_device.bc rather than of the headers.
 *
 * Run (single node, 2 GPUs, IB GIN proxy):
 *   NCCL_CUMEM_ENABLE=1 NCCL_GIN_TYPE=2 NCCL_GIN_ENABLE=1 \
 *   RCCL_ENABLE_INTRANET=1 \
 *   mpirun -np 2 ./IR_gin_mpi_test.exe
 *
 * Any rank count >= 2 works, one GPU per rank. C3 only exercises the case its
 * fix is for (FULL GIN with more than one GPU per node) when some node runs
 * two or more ranks, e.g. 2 nodes x 2 ranks; it prints which GIN barrier the
 * layout ran and checks that the sync raised that barrier's signals only.
 *
 * Every case GTEST_SKIPs (rather than fails) when a prerequisite is absent so
 * the suite is safe on machines without GIN-capable hardware. If one rank
 * lacks a prerequisite, every rank skips. A rank whose local setup fails makes
 * every rank fail the test. Once the ranks have entered a collective step
 * together (the communicator, window registration, the device comm, a kernel
 * that waits for every rank), an error on one rank aborts the job: the others
 * would wait for it with no timeout. So does a kernel still running after
 * kKernelTimeoutSec: the shims' waits have no timeout of their own.
 ************************************************************************/

#include <mpi.h>
#include <hip/hip_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device_wrapper.h>

/* -----------------------------------------------------------------------
 * Error-checking macros. HIP_LOCAL / NCCL_LOCAL record a local setup error and
 * clear `ok`; the test then fails on every rank through allRanksOk().
 * HIP_OR_ABORT / NCCL_OR_ABORT abort the job, for any step after the ranks
 * entered a collective one together. A plain ASSERT returns on this rank only,
 * so use it only where no other rank can be waiting for this one.
 * --------------------------------------------------------------------- */
#define HIP_LOCAL(ok, stmt)                                                  \
  do {                                                                       \
    hipError_t _e = (stmt);                                                  \
    if (_e != hipSuccess) {                                                  \
      ADD_FAILURE() << "HIP error " << (int)_e << " (" << hipGetErrorName(_e) \
                    << ") at " << __FILE__ << ":" << __LINE__;               \
      (ok) = false;                                                          \
    }                                                                        \
  } while (0)

#define NCCL_LOCAL(ok, stmt)                                                 \
  do {                                                                       \
    ncclResult_t _r = (stmt);                                                \
    if (_r != ncclSuccess) {                                                 \
      ADD_FAILURE() << "NCCL error " << (int)_r << " ("                      \
                    << ncclGetErrorString(_r) << ") at " << __FILE__ << ":"  \
                    << __LINE__;                                             \
      (ok) = false;                                                          \
    }                                                                        \
  } while (0)

#define HIP_OR_ABORT(stmt)                                                   \
  do {                                                                       \
    hipError_t _e = (stmt);                                                  \
    if (_e != hipSuccess)                                                    \
      abortJob("HIP", hipGetErrorString(_e), __FILE__, __LINE__);            \
  } while (0)

#define NCCL_OR_ABORT(stmt)                                                  \
  do {                                                                       \
    ncclResult_t _r = (stmt);                                                \
    if (_r != ncclSuccess)                                                   \
      abortJob("NCCL", ncclGetErrorString(_r), __FILE__, __LINE__);          \
  } while (0)

/* Exported by librccl.so (src/include/rocmwrap.h). Must be declared at file
 * scope: a block-scope extern inside the unnamed namespace below would name
 * (anonymous namespace)::ncclCuMemRuntimeSupported, which never links. */
extern int ncclCuMemRuntimeSupported();

namespace {

/* -----------------------------------------------------------------------
 * GIN prerequisite checks — mirrored from GinDeviceMPITests.cpp so this
 * standalone binary skips for the same reasons the in-tree MPI suite does.
 * --------------------------------------------------------------------- */
std::string ginEnvDisabledReason() {
  if (const char* e = std::getenv("NCCL_GIN_ENABLE"); e && std::strcmp(e, "0") == 0)
    return "GIN explicitly disabled by environment (NCCL_GIN_ENABLE=0)";
  return "";
}

std::string ginTypeReason() {
  const char* ginType = std::getenv("NCCL_GIN_TYPE");
  if (!ginType) return "GIN type not set (required NCCL_GIN_TYPE=2)";
  if (std::atoi(ginType) != 2)
    return std::string("Invalid GIN type: ") + ginType + " (required NCCL_GIN_TYPE=2)";
  return "";
}

std::string cuMemReason() {
  const char* cumem = std::getenv("NCCL_CUMEM_ENABLE");
  if (!cumem || std::strcmp(cumem, "1") != 0)
    return "Symmetric memory required (NCCL_CUMEM_ENABLE=1)";
  if (!ncclCuMemRuntimeSupported())
    return "Symmetric memory not supported on this platform (cuMem requires kernel dma-buf/P2PDMA support)";
  return "";
}

/* Single-node runs need intranet mode, else the topology pruner removes the
 * NET node and GIN has no path to bind. */
std::string intranetReason(int nodeSize, int worldSize) {
  if (nodeSize != worldSize) return "";  /* genuinely multi-node */
  const char* intra = std::getenv("RCCL_ENABLE_INTRANET");
  if (!intra || std::strcmp(intra, "1") != 0)
    return "Intranet mode required for single-node run (RCCL_ENABLE_INTRANET=1)";
  return "";
}

/* Local checks only: no MPI calls, so a rank that fails an early check
 * cannot skip a collective the other ranks enter. */
std::string ginProxyTestSkipReason(int nodeSize, int worldSize) {
  for (auto check : {ginEnvDisabledReason, ginTypeReason, cuMemReason}) {
    if (auto reason = check(); !reason.empty()) return reason;
  }
  return intranetReason(nodeSize, worldSize);
}

/* Node-local rank and rank count, used to bind each MPI rank to its own GPU. */
void localRankOf(MPI_Comm world, int* localRank, int* localSize) {
  MPI_Comm nodeComm;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
  MPI_Comm_rank(nodeComm, localRank);
  MPI_Comm_size(nodeComm, localSize);
  MPI_Comm_free(&nodeComm);
}

/* True on every rank if it is true on any rank. A local copy of
 * MPIHelpers::anyRankTrue (test/common/MPIHelpers.hpp), which is not on this
 * binary's include path. */
bool anyRankTrue(bool localValue) {
  int value = localValue ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return value != 0;
}

/* True on every rank if `ok` is true on every rank. */
bool allRanksOk(bool ok) { return !anyRankTrue(!ok); }

[[noreturn]] void abortJob(const char* what, const char* error, const char* file, int line) {
  int rank = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::fprintf(stderr, "[rank %d] %s error at %s:%d: %s; aborting, since the other ranks may be waiting\n", rank,
               what, file, line, error);
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::abort();
}

/* Longer than C4's own 20 s deadline, and shorter than the harness's 300 s
 * limit on the whole run, which would report no reason. */
constexpr int kKernelTimeoutSec = 60;

/* hipStreamSynchronize with a deadline. A wait shim never returns once the GIN
 * proxy thread has stopped on an error, or once a peer has, so abort then and
 * say what the kernel was doing. `progress` returns text to append. */
template <typename Progress>
void finishKernelOrAbort(hipStream_t stream, const char* file, int line, Progress progress) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kKernelTimeoutSec);
  hipError_t e;
  while ((e = hipStreamQuery(stream)) == hipErrorNotReady) {
    if (std::chrono::steady_clock::now() > deadline) {
      const std::string what =
          "the kernel did not finish within " + std::to_string(kKernelTimeoutSec) + " s" + progress();
      abortJob("GIN", what.c_str(), file, line);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (e != hipSuccess) abortJob("HIP", hipGetErrorString(e), file, line);
}
void finishKernelOrAbort(hipStream_t stream, const char* file, int line) {
  finishKernelOrAbort(stream, file, line, [] { return std::string(); });
}

}  // namespace

/* =====================================================================
 * Device kernels — call the bitcode thunks (not the templates).
 *
 * The ncclGin_C constructor and ncclTeam* are NCCL_DEVICE_INLINE helpers from
 * the staged headers (they inline into the kernel); only the four
 * nccl*BarrierSession* symbols are external thunks resolved from
 * librccl_device.bc.
 * ==================================================================== */

/* [C1] GIN-only rail barrier: Init once, then Sync `iters` times. Each Sync
 * bumps cell (base + myRank) on every peer and waits on its own (base + peer)
 * cell to reach the incremented shadow value, so completion after many rounds
 * proves the ranks stayed in lockstep (broken shadow bookkeeping would
 * deadlock at iter 1). barrierIndex 0 < railGinBarrierCount. */
__global__ void k_ir_gin_barrier(int iters, struct ncclDevComm devComm) {
  /* ncclGin_C / the *_C session structs have no default ctor: the net is
   * constructed via its parameterized ctor, and the session is left as raw
   * aligned storage that the Init thunk placement-news into. */
  ncclGin_C net(devComm, NCCL_GIN_BACKEND_MASK_ALL, /*contextIndex=*/0,
                NCCL_GIN_RESOURCE_SHARING_GPU);

  ncclCoopAny coop;
  ncclCoopAnyInitCta(&coop);

  __attribute__((aligned(alignof(ncclGinBarrierSession_C))))
      char sbuf[sizeof(ncclGinBarrierSession_C)];
  ncclGinBarrierSession_C* session =
      reinterpret_cast<ncclGinBarrierSession_C*>(sbuf);

  /* net is passed by pointer (NCCL 2.31.2, NVIDIA/nccl#2243): a by-value
   * ncclGin_C could be spilled to an under-aligned slot by non-C++ frontends,
   * faulting on the 8-byte read of its leading ncclDevComm reference. */
  ncclGinBarrierSessionInit(session, coop, &net, ncclTeamRail(devComm),
                            devComm.railGinBarrier, /*index=*/0);
  for (int i = 0; i < iters; ++i) {
    ncclGinBarrierSessionSync(session, coop, cuda::memory_order_relaxed,
                              ncclGinFenceLevel::Relaxed);
  }
}

/* [C2] Composite barrier: inner LSA (lsa team / lsaBarrier) + outer GIN (rail
 * team / railGinBarrier), matching the ncclTeamTagWorld decomposition. */
__global__ void k_ir_composite_barrier(int iters, struct ncclDevComm devComm) {
  ncclGin_C net(devComm, NCCL_GIN_BACKEND_MASK_ALL, /*contextIndex=*/0,
                NCCL_GIN_RESOURCE_SHARING_GPU);

  ncclCoopAny coop;
  ncclCoopAnyInitCta(&coop);

  __attribute__((aligned(alignof(ncclBarrierSession_C))))
      char sbuf[sizeof(ncclBarrierSession_C)];
  ncclBarrierSession_C* session =
      reinterpret_cast<ncclBarrierSession_C*>(sbuf);

  ncclBarrierSessionInit(session, coop,
                         /*innerTeam=*/ncclTeamLsa(devComm),
                         /*outerTeam=*/ncclTeamRail(devComm),
                         &net,
                         /*innerBarHandle=*/devComm.lsaBarrier,
                         /*outerBarHandle=*/devComm.railGinBarrier,
                         /*index=*/0,
                         /*multimem=*/false,
                         /*innerMmHandle=*/ncclMultimemHandle{});
  for (int i = 0; i < iters; ++i) {
    ncclBarrierSessionSync(session, coop, cuda::memory_order_relaxed,
                           ncclGinFenceLevel::Relaxed);
  }
}

/* [C3] World hybrid barrier through the pointer-taking shims, with the
 * default Put|Get fence. With a FULL connection (ginContextStride 1) and more
 * than one rank per node, selectBarrierAlgo picks the dense GIN barrier, or
 * the rail one plus a producer flush on an auto-flush backend; the
 * explicit-team Init_P builds no dense barrier and so picks nothing. info[0..2]
 * records which of the session's barriers InitWorld_P built, and info[3]
 * whether this layout's sync runs the dense barrier.
 *
 * Completion alone cannot show that a sync waits, so slowRank stalls for
 * delayTicks before each sync and every rank reports the wall-clock ticks its
 * syncs took in *elapsed: a sync that waits holds the other ranks back too.
 * Nor does it show which barrier ran, so delta[] reports how far the signals of
 * the rail and the dense GIN barrier rose over the syncs. A Sync_P that lost
 * the Put fence would run the rail barrier where the dense one belongs. */
__device__ uint64_t ginBarrierSignalSum(ncclGinBarrierSession<ncclCoopAny> const& bar) {
  const int slots = ncclGinBarrierSlots(bar.net._barrierOptions(), bar.team.nRanks);
  uint64_t sum = 0;
  for (int i = 0; i < slots; ++i) sum += bar.net.readSignal(bar.signal + i);
  return sum;
}

/* Whether selectBarrierAlgo (impl/barrier__funcs.h) runs the dense GIN barrier
 * of a world session: with the Put fence, a ginContextStride other than the
 * rail team's, and a backend that does not flush every put on any signal. */
__device__ bool syncUsesDenseGinBarrier(ncclBarrierSession<ncclCoopAny> const& bar, unsigned int fence) {
  const ncclDevComm& comm = bar.gin.thing.comm;
  if (!(fence & ncclGinFenceLevel::Put) || comm.ginContextStride == ncclTeamRail(comm).stride) return false;
  return !bar.gin.thing._flushesAllPutsOnAnySignal();
}

__global__ void k_ir_world_barrier_p(int iters, struct ncclDevComm devComm, int* info, bool slow,
                                     long long delayTicks, long long* elapsed, unsigned long long* delta) {
  ncclGin_C net(devComm, NCCL_GIN_BACKEND_MASK_ALL, /*contextIndex=*/0,
                NCCL_GIN_RESOURCE_SHARING_GPU);

  ncclCoopAny coop;
  ncclCoopAnyInitCta(&coop);

  __attribute__((aligned(alignof(ncclBarrierSession_C))))
      char sbuf[sizeof(ncclBarrierSession_C)];
  ncclBarrierSession_C* session =
      reinterpret_cast<ncclBarrierSession_C*>(sbuf);

  ncclBarrierSessionInitWorld_P(session, &coop, &net, /*index=*/0);
  const unsigned int fence =
      (unsigned int)(ncclGinFenceLevel::Put | ncclGinFenceLevel::Get);
  uint64_t rail0 = 0, dense0 = 0;
  if (threadIdx.x == 0) {
    info[0] = session->bar.innerLsaBar.present;
    info[1] = session->bar.outerRailGinBar.present;
    info[2] = session->bar.outerDenseGinBar.present;
    info[3] = syncUsesDenseGinBarrier(session->bar, fence);
    rail0 = ginBarrierSignalSum(session->bar.outerRailGinBar.thing);
    dense0 = ginBarrierSignalSum(session->bar.outerDenseGinBar.thing);
  }
  const long long t0 = wall_clock64();
  for (int i = 0; i < iters; ++i) {
    if (slow) {
      for (long long s = wall_clock64(); wall_clock64() - s < delayTicks;) {}
    }
    ncclBarrierSessionSync_P(session, &coop, /*acq_rel=*/4, fence);
  }
  if (threadIdx.x == 0) {
    *elapsed = wall_clock64() - t0;
    delta[0] = ginBarrierSignalSum(session->bar.outerRailGinBar.thing) - rail0;
    delta[1] = ginBarrierSignalSum(session->bar.outerDenseGinBar.thing) - dense0;
  }
  ncclBarrierSessionDestroy(session);
}

/* [C5] World GIN barrier through ncclGinBarrierSessionInit_P / Sync_P: `iters`
 * syncs with the Put|Get fence, then `iters` with none. As in C3, one rank
 * stalls before each sync and *elapsed shows whether the others wait for it.
 * The Put fence also makes a rank signal itself, so *signalSum, the sum of the
 * barrier's signals after the last sync, shows which fence each sync ran. */
__global__ void k_ir_gin_barrier_p(int iters, struct ncclDevComm devComm, bool slow, long long delayTicks,
                                   long long* elapsed, unsigned long long* signalSum) {
  __attribute__((aligned(alignof(ncclGin_C)))) char netBuf[sizeof(ncclGin_C)];
  ncclGin_C* net = reinterpret_cast<ncclGin_C*>(netBuf);
  ncclGin_C_init_P(net, ncclGin_BackendMaskAll(), &devComm, /*contextIndex=*/0);

  ncclCoopAny coop;
  ncclCoopAnyInitCta(&coop);

  __attribute__((aligned(alignof(ncclGinBarrierSession_C)))) char sbuf[sizeof(ncclGinBarrierSession_C)];
  ncclGinBarrierSession_C* session = reinterpret_cast<ncclGinBarrierSession_C*>(sbuf);

  unsigned int signal0, unused;
  ncclDevComm_WorldGinBarrier_P(&devComm, &signal0, &unused);
  ncclGinBarrierSessionInit_P(session, &coop, net, ncclDevComm_WorldTeam_NRanks_P(&devComm),
                              ncclDevComm_WorldTeam_Rank_P(&devComm), ncclDevComm_WorldTeam_Stride_P(&devComm),
                              signal0, unused, /*index=*/0);
  const unsigned int fences[] = {(unsigned int)(ncclGinFenceLevel::Put | ncclGinFenceLevel::Get),
                                 (unsigned int)ncclGinFenceLevel::None};
  const long long t0 = wall_clock64();
  for (unsigned int fence : fences) {
    for (int i = 0; i < iters; ++i) {
      if (slow) {
        for (long long s = wall_clock64(); wall_clock64() - s < delayTicks;) {}
      }
      ncclGinBarrierSessionSync_P(session, &coop, /*acq_rel=*/4, fence);
    }
  }
  if (threadIdx.x == 0) {
    *elapsed = wall_clock64() - t0;
    *signalSum = ginBarrierSignalSum(session->bar);
  }
  ncclGinBarrierSessionDestroy(session);
}

/* [C4] GIN data path through the pointer-taking shims. Each rank sends to the
 * next rank of a ring and receives from the previous one. Signal and counter 0
 * are named only by puts that carry no signal or counter, so they must stay 0,
 * and the ids in use differ so that swapped arguments show. */
constexpr int kGinSignals = 4, kGinCounters = 4;
constexpr unsigned int kSigNone = 0, kSigValue = 1, kSigAdd = 2, kSigPut = 3;
constexpr unsigned int kCntNone = 0, kCntPut = 1, kCntFlush = 2;
constexpr unsigned long long kPutArg = 7, kSignalArg1 = 5, kSignalArg2 = 6;
constexpr unsigned long long kValueArg = 10, kValueSignal = kValueArg + 2;

/* The bulk put is large enough to be still in flight when a counter wait or a
 * flush that returns early lets the kernel read its counter. */
constexpr size_t kBulkSrcOff = 4096, kBulkDstOff = 8192, kBulkBytes = 8 << 20;
constexpr size_t kWinBytes = kBulkDstOff + kBulkBytes;
constexpr size_t kPutSrcOff = 1024, kPutDstOff = 2048, kPutBytes = 512;
constexpr size_t kValueDstOff = 256, kValueStride = 16;
constexpr size_t kBadValueDstOff = kValueDstOff + 4 * kValueStride;  /* left at the fill: no valid size */
constexpr unsigned long long kValue = 0x1122334455667788ull;

struct GinDataPathOut {
  int contextOk[7];                     /* one per context shim, see the EXPECTs */
  int arrived;                          /* every polled signal and counter reached its value */
  unsigned long long afterSignalWait;   /* kSigAdd right after ncclGinWaitSignal_P */
  unsigned long long afterCounterWait;  /* kCntPut right after ncclGinWaitCounter_P */
  unsigned long long afterFlush;        /* kCntFlush right after ncclGinFlush_P */
  unsigned long long signals[kGinSignals], counters[kGinCounters];
  unsigned long long signalsReset[kGinSignals], countersReset[kGinCounters];
};

__global__ void k_ir_gin_data_path_p(struct ncclDevComm devComm, ncclWindow_t srcWin, ncclWindow_t dstWin,
                                     GinDataPathOut* out, bool slow, long long delayTicks, long long timeoutTicks) {
  constexpr int kAcquire = 2, kAdd = 1, kInc = 0, kThread = 0, kDevice = 2;
  __shared__ int arrived;

  ncclCoopAny coop;
  ncclCoopAnyInitCta(&coop);

  /* Context shims, on context 1 so that the connection and context ids differ.
   * It is only read back, never used to communicate. */
  if (threadIdx.x == 0) {
    ncclGin ref(devComm, /*contextIndex=*/1, NCCL_GIN_RESOURCE_SHARING_THREAD);
    __attribute__((aligned(alignof(ncclGin_C)))) char refBuf[sizeof(ncclGin_C)];
    ncclGin_C* net1 = reinterpret_cast<ncclGin_C*>(refBuf);
    ncclGin_C_initRSM_P(net1, ncclGin_BackendMaskAll(), &devComm, /*contextIndex=*/1,
                        (int)NCCL_GIN_RESOURCE_SHARING_THREAD);
    unsigned long long mcBase = 1;
    ncclDevComm_LsaMultimem_P(&devComm, &mcBase);
    out->contextOk[0] = net1->resourceSharingMode == NCCL_GIN_RESOURCE_SHARING_THREAD;
    out->contextOk[1] = ncclGin_C_connectionId_P(net1) == ref.connectionId;
    out->contextOk[2] = ncclGin_C_contextId_P(net1) == ref.contextId;
    out->contextOk[3] = ncclGin_C_ginHandle_P(net1) == (unsigned long long)(uintptr_t)ref._ginHandle;
    out->contextOk[4] = ncclGin_C_signalShadows_P(net1) == (unsigned long long)(uintptr_t)ref._signalShadows;
    out->contextOk[5] = ncclGinGetSignalShadowPtr_P(net1, kSigPut) ==
                        (unsigned long long)(uintptr_t)(ref._signalShadows + kSigPut);
    out->contextOk[6] = mcBase == (unsigned long long)(uintptr_t)devComm.lsaMultimem.mcBasePtr;
  }

  __attribute__((aligned(alignof(ncclGin_C)))) char netBuf[sizeof(ncclGin_C)];
  ncclGin_C* net = reinterpret_cast<ncclGin_C*>(netBuf);
  ncclGin_C_init_P(net, ncclGin_BackendMaskAll(), &devComm, /*contextIndex=*/0);

  const int nRanks = ncclDevComm_WorldTeam_NRanks_P(&devComm);
  const int rank = ncclDevComm_WorldTeam_Rank_P(&devComm);
  const int stride = ncclDevComm_WorldTeam_Stride_P(&devComm);
  const int next = (rank + 1) % nRanks;

  /* The first put carries neither a signal nor a counter: the signal of the
   * second one covers it, because the devcomm's signals are strong. */
  ncclGinPut_P(net, nRanks, rank, stride, next, dstWin, kBulkDstOff, srcWin, kBulkSrcOff, kBulkBytes,
               /*isSignal=*/0, kSigNone, kAdd, 99, /*isCounter=*/0, kCntNone, &coop, kThread, kDevice);
  ncclGinPut_P(net, nRanks, rank, stride, next, dstWin, kPutDstOff, srcWin, kPutSrcOff, kPutBytes,
               /*isSignal=*/1, kSigPut, kAdd, kPutArg, /*isCounter=*/1, kCntPut, &coop, kThread, kDevice);
  /* An increment, an add, a value without a signal (which must leave kSigNone at 0), and an increment that
   * covers it: kValueSignal in all. */
  const struct { int isSignal; unsigned int id; int op; unsigned long long arg; } valueSignals[4] = {
      {1, kSigValue, kInc, 0}, {1, kSigValue, kAdd, kValueArg}, {0, kSigNone, kAdd, 99}, {1, kSigValue, kInc, 0}};
  for (int i = 0; i < 4; ++i)
    ncclGinPutValue_P(net, nRanks, rank, stride, next, dstWin, kValueDstOff + i * kValueStride, kValue,
                      /*size=*/1ull << i, valueSignals[i].isSignal, valueSignals[i].id, valueSignals[i].op,
                      valueSignals[i].arg, &coop, kThread, kDevice);
  /* A size other than 1, 2, 4 or 8 sends nothing: the host checks that these bytes keep their fill and that
   * kSigValue counts only the puts above. */
  const unsigned long long badSizes[] = {0, 3, 16};
  for (unsigned long long badSize : badSizes)
    ncclGinPutValue_P(net, nRanks, rank, stride, next, dstWin, kBadValueDstOff, kValue, badSize,
                      /*isSignal=*/1, kSigValue, kInc, 0, &coop, kThread, kDevice);
  ncclGinSignal_P(net, nRanks, rank, stride, next, /*isSignal=*/1, kSigAdd, kAdd, kSignalArg1, &coop, kThread,
                  kDevice);

  /* Poll with a deadline first, so that a lost signal fails with its own
   * message. The waits below have none, as polling before them would hide one
   * that returns early; finishKernelOrAbort bounds them. */
  if (threadIdx.x == 0) {
    const long long t0 = wall_clock64();
    do {
      arrived = ncclGinReadSignal_P(net, kSigPut, 64, kAcquire) >= kPutArg &&
                ncclGinReadSignal_P(net, kSigValue, 64, kAcquire) >= kValueSignal &&
                ncclGinReadSignal_P(net, kSigAdd, 64, kAcquire) >= kSignalArg1 &&
                ncclGinReadCounter_P(net, kCntPut, 64, kAcquire) >= 1;
    } while (!arrived && wall_clock64() - t0 < timeoutTicks);
    out->arrived = arrived;
  }
  ncclCoopSync(&coop);

  /* The last rank stalls before its second signal, so a wait on rank 0 that
   * returns early reads the first signal's value. Every rank sends, whether or
   * not its own polls passed: the next rank may be waiting. */
  if (slow) {
    for (long long s = wall_clock64(); wall_clock64() - s < delayTicks;) {}
  }
  ncclGinSignal_P(net, nRanks, rank, stride, next, /*isSignal=*/1, kSigAdd, kAdd, kSignalArg2, &coop, kThread,
                  kDevice);
  if (arrived) {
    ncclGinWaitSignal_P(net, &coop, kSigAdd, kSignalArg1 + kSignalArg2, 64, kAcquire);
    if (threadIdx.x == 0) out->afterSignalWait = ncclGinReadSignal_P(net, kSigAdd, 64, kAcquire);

    /* Repeats of the bulk put, so they change no data. */
    ncclGinPut_P(net, nRanks, rank, stride, next, dstWin, kBulkDstOff, srcWin, kBulkSrcOff, kBulkBytes,
                 /*isSignal=*/0, kSigNone, kInc, 0, /*isCounter=*/1, kCntPut, &coop, kThread, kDevice);
    ncclGinWaitCounter_P(net, &coop, kCntPut, 2, 64, kAcquire);
    if (threadIdx.x == 0) out->afterCounterWait = ncclGinReadCounter_P(net, kCntPut, 64, kAcquire);

    ncclGinPut_P(net, nRanks, rank, stride, next, dstWin, kBulkDstOff, srcWin, kBulkSrcOff, kBulkBytes,
                 /*isSignal=*/0, kSigNone, kInc, 0, /*isCounter=*/1, kCntFlush, &coop, kThread, kDevice);
    ncclGinFlush_P(net, &coop, kAcquire);

    /* Everything sent to this rank has arrived and its own puts are complete,
     * so the resets race with nothing. */
    if (threadIdx.x == 0) {
      out->afterFlush = ncclGinReadCounter_P(net, kCntFlush, 64, kAcquire);
      for (int i = 0; i < kGinSignals; ++i) out->signals[i] = ncclGinReadSignal_P(net, i, 64, kAcquire);
      for (int i = 0; i < kGinCounters; ++i) out->counters[i] = ncclGinReadCounter_P(net, i, 64, kAcquire);
      ncclGinResetSignal_P(net, kSigAdd);
      ncclGinResetCounter_P(net, kCntPut);
      for (int i = 0; i < kGinSignals; ++i) out->signalsReset[i] = ncclGinReadSignal_P(net, i, 64, kAcquire);
      for (int i = 0; i < kGinCounters; ++i) out->countersReset[i] = ncclGinReadCounter_P(net, i, 64, kAcquire);
    }
  } else {
    /* The run failed, but this rank's puts may still be reading its source:
     * wait for them, so the host does not deregister and free it under them.
     * If they never complete, finishKernelOrAbort ends the job. */
    ncclGinFlush_P(net, &coop, kAcquire);
  }
  ncclCoopSync(&coop);
}

/* =====================================================================
 * Fixture — builds a world comm + GIN device comm once per test, with full
 * skip-gating. Each rank is bound to its own node-local GPU.
 * ==================================================================== */
class IRGinBarrierMPITest : public ::testing::Test {
 protected:
  ncclComm_t  comm_   = nullptr;
  hipStream_t stream_ = nullptr;
  ncclDevComm devComm_{};
  bool        devCommValid_ = false;
  int         worldRank_ = -1, worldSize_ = -1;

  void SetUp() override {
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank_);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize_);

    /* The ranks must agree on skipping: a rank that skips alone waits in
     * TearDown's MPI_Barrier while the others wait in ncclCommInitRank. The
     * GPU count differs per node, and so can the environment. */
    int local = 0, localSize = 0;
    localRankOf(MPI_COMM_WORLD, &local, &localSize);
    std::string reason = ginProxyTestSkipReason(localSize, worldSize_);
    if (reason.empty() && worldSize_ < 2)
      reason = "Requires at least 2 ranks (got " + std::to_string(worldSize_) + ")";
    if (reason.empty()) {
      int nDev = 0;
      if (hipGetDeviceCount(&nDev) != hipSuccess)
        reason = "hipGetDeviceCount failed";
      else if (nDev < localSize)
        reason = "Requires >=" + std::to_string(localSize) + " GPUs on this node (got " +
                 std::to_string(nDev) + ")";
    }
    if (anyRankTrue(!reason.empty()))
      GTEST_SKIP() << (reason.empty() ? std::string("Another rank skipped") : reason);

    ncclUniqueId id{};
    bool ok = true;
    HIP_LOCAL(ok, hipSetDevice(local));
    if (ok) HIP_LOCAL(ok, hipStreamCreate(&stream_));
    if (worldRank_ == 0) NCCL_LOCAL(ok, ncclGetUniqueId(&id));
    ASSERT_TRUE(allRanksOk(ok)) << "a rank failed to set up (its errors are above)";
    MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, MPI_COMM_WORLD);

    NCCL_OR_ABORT(ncclCommInitRank(&comm_, worldSize_, id, worldRank_));

    /* ncclDevCommCreate is collective, so a rank must not skip it alone: agree
     * on its prerequisites first. (With GIN on, ranks that disagree on
     * symmetric memory fail earlier, in ncclCommInitRank, and abort.) */
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_OR_ABORT(ncclCommQueryProperties(comm_, &props));
    if (!props.deviceApiSupport)
      reason = "The communicator does not support symmetric memory on this rank (needs working VMM and HIP >= 7.12 / "
               "ROCm 7.0.2.x, and NCCL_WIN_ENABLE not 0)";
    else if (props.ginConnectionType != NCCL_GIN_CONNECTION_FULL)
      reason = "The communicator does not support FULL GIN connections";
    if (anyRankTrue(!reason.empty()))
      GTEST_SKIP() << (reason.empty() ? std::string("Another rank skipped") : reason);
  }

  /* Build the GIN device comm. SetUp has checked the prerequisites on every
   * rank, so a failure is an error, and the other ranks may be waiting inside
   * ncclDevCommCreate: abort the job instead of leaving them there. */
  void makeGinDevComm(int signals = 0, int counters = 0) {
    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginConnectionType  = NCCL_GIN_CONNECTION_FULL;
    /* ginForceEnable is required: ncclDevCommCreate only activates GIN when
     * nNodes>1 / ginForceEnable / ginSignalCount / ginCounterCount is set, and
     * the gate intentionally ignores *BarrierCount. Without it a single-node
     * barrier-only request gets NULL ginHandles[0] and faults on device. */
    reqs.ginForceEnable     = true;
    reqs.lsaBarrierCount    = 1;   /* composite inner barrier */
    reqs.railGinBarrierCount = 1;  /* GIN + composite outer barrier (index 0) */
    reqs.barrierCount       = 1;   /* hybrid LSA, rail and dense pools (C3) */
    reqs.worldGinBarrierCount = 1; /* C5 */
    reqs.ginSignalCount     = signals;
    reqs.ginCounterCount    = counters;

    if (ncclResult_t r = ncclDevCommCreate(comm_, &reqs, &devComm_); r != ncclSuccess) {
      std::fprintf(stderr, "[rank %d] ncclDevCommCreate failed: %s\n", worldRank_, ncclGetErrorString(r));
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    devCommValid_ = true;
    MPI_Barrier(MPI_COMM_WORLD);  /* all ranks set up before any launch */
  }

  void TearDown() override {
    if (devCommValid_) (void)ncclDevCommDestroy(comm_, &devComm_);
    if (stream_)       (void)hipStreamDestroy(stream_);
    if (comm_)         (void)ncclCommDestroy(comm_);
    if (worldSize_ >= 2) MPI_Barrier(MPI_COMM_WORLD);
  }
};

/* Large enough that a stuck epoch deadlocks at iter 1 instead of silently
 * passing on iter 0; small enough to stay fast. */
static constexpr int kIters = 16;

/* =====================================================================
 * [C1] ncclGinBarrierSession{Init,Sync} — functional rail GIN barrier
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C1_GinBarrierSession_TwoRanks) {
  makeGinDevComm();

  k_ir_gin_barrier<<<1, 32, 0, stream_>>>(kIters, devComm_);
  HIP_OR_ABORT(hipGetLastError());
  /* Kernel completion IS the assertion: Init + kIters Syncs across the ranks
   * over the GIN rail barrier all succeeded in lockstep. */
  finishKernelOrAbort(stream_, __FILE__, __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
}

/* =====================================================================
 * [C2] ncclBarrierSession{Init,Sync} — functional composite (LSA+GIN) barrier
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C2_CompositeBarrierSession_TwoRanks) {
  makeGinDevComm();

  k_ir_composite_barrier<<<1, 32, 0, stream_>>>(kIters, devComm_);
  HIP_OR_ABORT(hipGetLastError());
  finishKernelOrAbort(stream_, __FILE__, __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
}

/* =====================================================================
 * [C3] ncclBarrierSessionInitWorld_P / ncclBarrierSessionSync_P — world
 *      hybrid barrier with the Put fence
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C3_WorldBarrierSessionP_TwoRanks) {
  /* The last rank stalls kDelayMs before each of kIters syncs, so a rank whose
   * syncs wait spends about kIters * kDelayMs in them. Launch skew between the
   * ranks only moves that by the skew, so half of it is the bound. */
  constexpr long long kDelayMs = 10;
  int dev = 0, wallClockKHz = 0;
  int* dInfo = nullptr;
  long long* dElapsed = nullptr;
  unsigned long long* dDelta = nullptr;
  bool ok = true;
  HIP_LOCAL(ok, hipGetDevice(&dev));
  HIP_LOCAL(ok, hipDeviceGetAttribute(&wallClockKHz, hipDeviceAttributeWallClockRate, dev));
  EXPECT_GT(wallClockKHz, 0);
  ok = ok && wallClockKHz > 0;
  HIP_LOCAL(ok, hipMalloc(&dInfo, 4 * sizeof(int)));
  HIP_LOCAL(ok, hipMalloc(&dElapsed, sizeof(long long)));
  HIP_LOCAL(ok, hipMalloc(&dDelta, 2 * sizeof(unsigned long long)));
  if (ok) {
    HIP_LOCAL(ok, hipMemset(dInfo, 0xFF, 4 * sizeof(int)));
    HIP_LOCAL(ok, hipMemset(dElapsed, 0, sizeof(long long)));
    HIP_LOCAL(ok, hipMemset(dDelta, 0xFF, 2 * sizeof(unsigned long long)));
  }
  ASSERT_TRUE(allRanksOk(ok)) << "a rank failed to set up (its errors are above)";
  const long long delayTicks = kDelayMs * wallClockKHz;
  const bool slow = worldRank_ == worldSize_ - 1;

  makeGinDevComm();
  k_ir_world_barrier_p<<<1, 32, 0, stream_>>>(kIters, devComm_, dInfo, slow, delayTicks, dElapsed, dDelta);
  HIP_OR_ABORT(hipGetLastError());
  finishKernelOrAbort(stream_, __FILE__, __LINE__);
  int info[4] = {};
  long long elapsedTicks = 0;
  unsigned long long delta[2] = {};
  HIP_OR_ABORT(hipMemcpy(info, dInfo, sizeof info, hipMemcpyDeviceToHost));
  HIP_OR_ABORT(hipMemcpy(&elapsedTicks, dElapsed, sizeof elapsedTicks, hipMemcpyDeviceToHost));
  HIP_OR_ABORT(hipMemcpy(delta, dDelta, sizeof delta, hipMemcpyDeviceToHost));
  HIP_OR_ABORT(hipFree(dInfo));
  HIP_OR_ABORT(hipFree(dElapsed));
  HIP_OR_ABORT(hipFree(dDelta));
  MPI_Barrier(MPI_COMM_WORLD);

  EXPECT_EQ(info[0], 1) << "inner LSA barrier";
  EXPECT_EQ(info[1], 1) << "outer rail GIN barrier";
  EXPECT_EQ(info[2], 1) << "outer dense GIN barrier: InitWorld_P did not use the "
                           "ncclTeamTagWorld constructor";
  /* Exactly one of the two GIN barriers runs: the dense one when info[3] says
   * this layout selects it, else the rail one (hierarchical or producer-flush
   * path). */
  const bool dense = info[3] == 1;
  if (worldRank_ == 0)
    std::printf("[C3] sync runs the %s GIN barrier: rail signals +%llu, dense signals +%llu%s\n",
                dense ? "dense" : "rail", delta[0], delta[1],
                dense ? "" : " (the dense path needs FULL GIN and more than one rank on a node)");
  EXPECT_EQ(delta[0] > 0, !dense) << "rail GIN barrier signals rose by " << delta[0] << ", but this layout "
                                  << (dense ? "selects the dense barrier" : "selects the rail barrier");
  EXPECT_EQ(delta[1] > 0, dense) << "dense GIN barrier signals rose by " << delta[1] << ", but this layout "
                                 << (dense ? "selects the dense barrier: did ncclBarrierSessionSync_P drop the "
                                             "Put fence?"
                                           : "selects the rail barrier");
  if (!slow) {
    const double elapsedMs = (double)elapsedTicks / wallClockKHz;
    EXPECT_GE(elapsedMs, kIters * kDelayMs / 2.0)
        << "rank " << worldRank_ << " finished " << kIters << " syncs in " << elapsedMs << " ms while rank "
        << worldSize_ - 1 << " stalled " << kDelayMs << " ms before each: ncclBarrierSessionSync_P did not wait";
  }
}

/* =====================================================================
 * [C4] ncclGinPut_P / PutValue_P / Signal_P / Flush_P, the signal and counter
 *      reads, waits and resets, and the GIN context shims
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C4_GinDataPathP_TwoRanks) {
  constexpr long long kDelayMs = 10, kTimeoutMs = 20000;
  int dev = 0, wallClockKHz = 0;
  bool ok = true;
  HIP_LOCAL(ok, hipGetDevice(&dev));
  HIP_LOCAL(ok, hipDeviceGetAttribute(&wallClockKHz, hipDeviceAttributeWallClockRate, dev));
  EXPECT_GT(wallClockKHz, 0);
  ok = ok && wallClockKHz > 0;

  /* Every rank's source holds its own pattern, so data from a wrong rank shows. */
  auto pattern = [](int rank, size_t i) { return (uint8_t)(1 + rank * 37 + i * 7 + (i >> 8) * 13); };
  constexpr uint8_t kFill = 0xEE;
  std::vector<uint8_t> src(kWinBytes), dst(kWinBytes, kFill), want(kWinBytes, kFill);
  const int prev = (worldRank_ + worldSize_ - 1) % worldSize_;
  for (size_t i = 0; i < kWinBytes; ++i) src[i] = pattern(worldRank_, i);
  for (size_t i = 0; i < kBulkBytes; ++i) want[kBulkDstOff + i] = pattern(prev, kBulkSrcOff + i);
  for (size_t i = 0; i < kPutBytes; ++i) want[kPutDstOff + i] = pattern(prev, kPutSrcOff + i);
  for (int i = 0; i < 4; ++i) std::memcpy(&want[kValueDstOff + i * kValueStride], &kValue, size_t(1) << i);

  void *dSrc = nullptr, *dDst = nullptr;
  ncclWindow_t srcWin = nullptr, dstWin = nullptr;
  /* In host memory, so that the host can read `arrived` while the kernel hangs. */
  GinDataPathOut* hOut = nullptr;
  NCCL_LOCAL(ok, ncclMemAlloc(&dSrc, kWinBytes));
  NCCL_LOCAL(ok, ncclMemAlloc(&dDst, kWinBytes));
  HIP_LOCAL(ok, hipHostMalloc(&hOut, sizeof *hOut, hipHostMallocCoherent));
  if (ok) {
    HIP_LOCAL(ok, hipMemcpy(dSrc, src.data(), kWinBytes, hipMemcpyHostToDevice));
    HIP_LOCAL(ok, hipMemcpy(dDst, dst.data(), kWinBytes, hipMemcpyHostToDevice));
    std::memset(hOut, 0xFF, sizeof *hOut);
  }
  ASSERT_TRUE(allRanksOk(ok)) << "a rank failed to set up (its errors are above)";

  NCCL_OR_ABORT(ncclCommWindowRegister(comm_, dSrc, kWinBytes, &srcWin, NCCL_WIN_COLL_SYMMETRIC));
  NCCL_OR_ABORT(ncclCommWindowRegister(comm_, dDst, kWinBytes, &dstWin, NCCL_WIN_COLL_SYMMETRIC));
  makeGinDevComm(kGinSignals, kGinCounters);
  k_ir_gin_data_path_p<<<1, 32, 0, stream_>>>(devComm_, srcWin, dstWin, hOut, worldRank_ == worldSize_ - 1,
                                              kDelayMs * wallClockKHz, kTimeoutMs * wallClockKHz);
  HIP_OR_ABORT(hipGetLastError());
  finishKernelOrAbort(stream_, __FILE__, __LINE__, [hOut] {
    const int arrived = *const_cast<volatile int*>(&hOut->arrived);
    return std::string(arrived == 1   ? ", after its polled signals and counter arrived"
                       : arrived == 0 ? ", after a polled signal or the local put counter did not arrive in time"
                                      : ", before its polls ended");
  });
  MPI_Barrier(MPI_COMM_WORLD);
  const GinDataPathOut out = *hOut;
  HIP_OR_ABORT(hipMemcpy(dst.data(), dDst, kWinBytes, hipMemcpyDeviceToHost));
  HIP_OR_ABORT(hipHostFree(hOut));
  NCCL_OR_ABORT(ncclDevCommDestroy(comm_, &devComm_));
  devCommValid_ = false;
  NCCL_OR_ABORT(ncclCommWindowDeregister(comm_, srcWin));
  NCCL_OR_ABORT(ncclCommWindowDeregister(comm_, dstWin));
  NCCL_OR_ABORT(ncclMemFree(dSrc));
  NCCL_OR_ABORT(ncclMemFree(dDst));

  const char* const contextShims[] = {"ncclGin_C_initRSM_P",       "ncclGin_C_connectionId_P",
                                      "ncclGin_C_contextId_P",     "ncclGin_C_ginHandle_P",
                                      "ncclGin_C_signalShadows_P", "ncclGinGetSignalShadowPtr_P",
                                      "ncclDevComm_LsaMultimem_P"};
  for (int i = 0; i < 7; ++i) EXPECT_EQ(out.contextOk[i], 1) << contextShims[i];

  /* The whole window: the puts and values landed, and nothing else changed. */
  size_t bad = 0;
  while (bad < kWinBytes && dst[bad] == want[bad]) ++bad;
  EXPECT_EQ(bad, kWinBytes) << "rank " << worldRank_ << ": destination byte " << bad << " is " << (int)dst[bad]
                            << ", expected " << (int)want[bad];

  ASSERT_EQ(out.arrived, 1) << "rank " << worldRank_ << ": a signal from rank " << prev
                            << " or the local put counter did not arrive within " << kTimeoutMs << " ms";
  EXPECT_EQ(out.afterSignalWait, kSignalArg1 + kSignalArg2) << "ncclGinWaitSignal_P returned early";
  EXPECT_EQ(out.afterCounterWait, 2u) << "ncclGinWaitCounter_P returned early";
  EXPECT_EQ(out.afterFlush, 1u) << "ncclGinFlush_P returned before the put completed";
  const unsigned long long signals[kGinSignals] = {0, kValueSignal, kSignalArg1 + kSignalArg2, kPutArg};
  const unsigned long long counters[kGinCounters] = {0, 2, 1, 0};
  for (int i = 0; i < kGinSignals; ++i) {
    EXPECT_EQ(out.signals[i], signals[i]) << "signal " << i;
    EXPECT_EQ(out.signalsReset[i], i == (int)kSigAdd ? 0 : signals[i]) << "signal " << i << " after the reset";
  }
  for (int i = 0; i < kGinCounters; ++i) {
    EXPECT_EQ(out.counters[i], counters[i]) << "counter " << i;
    EXPECT_EQ(out.countersReset[i], i == (int)kCntPut ? 0 : counters[i]) << "counter " << i << " after the reset";
  }
}

/* =====================================================================
 * [C5] ncclGinBarrierSessionInit_P / ncclGinBarrierSessionSync_P — world GIN
 *      barrier, with and without the Put|Get fence
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C5_GinBarrierSessionP_TwoRanks) {
  constexpr long long kDelayMs = 10;
  int dev = 0, wallClockKHz = 0;
  long long* hElapsed = nullptr;
  unsigned long long* hSignalSum = nullptr;
  bool ok = true;
  HIP_LOCAL(ok, hipGetDevice(&dev));
  HIP_LOCAL(ok, hipDeviceGetAttribute(&wallClockKHz, hipDeviceAttributeWallClockRate, dev));
  EXPECT_GT(wallClockKHz, 0);
  ok = ok && wallClockKHz > 0;
  HIP_LOCAL(ok, hipHostMalloc(&hElapsed, sizeof *hElapsed, hipHostMallocCoherent));
  HIP_LOCAL(ok, hipHostMalloc(&hSignalSum, sizeof *hSignalSum, hipHostMallocCoherent));
  ASSERT_TRUE(allRanksOk(ok)) << "a rank failed to set up (its errors are above)";
  *hElapsed = 0;
  *hSignalSum = 0;
  const bool slow = worldRank_ == worldSize_ - 1;

  makeGinDevComm();
  k_ir_gin_barrier_p<<<1, 32, 0, stream_>>>(kIters, devComm_, slow, kDelayMs * wallClockKHz, hElapsed, hSignalSum);
  HIP_OR_ABORT(hipGetLastError());
  finishKernelOrAbort(stream_, __FILE__, __LINE__);
  const double elapsedMs = (double)*hElapsed / wallClockKHz;
  const unsigned long long signalSum = *hSignalSum;
  HIP_OR_ABORT(hipHostFree(hElapsed));
  HIP_OR_ABORT(hipHostFree(hSignalSum));
  MPI_Barrier(MPI_COMM_WORLD);

  if (!slow)
    EXPECT_GE(elapsedMs, 2 * kIters * kDelayMs / 2)
        << "rank " << worldRank_ << " finished " << 2 * kIters << " syncs without waiting for rank " << worldSize_ - 1;
  /* The proxy backend, which SetUp requires, runs the barrier with one signal per rank. */
  EXPECT_EQ(signalSum, (unsigned long long)kIters * (worldSize_ + (worldSize_ - 1)))
      << "each sync with the Put fence raises one signal per rank, each one without it one per other rank";
}

/* =====================================================================
 * MPI bring-up via a GoogleTest global environment.
 *
 * Keeps this binary in the same format as IR_test.cpp (links gtest_main, no
 * custom main): gtest_main calls RUN_ALL_TESTS, and this environment's
 * SetUp/TearDown run MPI_Init/MPI_Finalize around the whole suite.
 * ==================================================================== */
namespace {
class MPIEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited) MPI_Init(nullptr, nullptr);
  }
  void TearDown() override {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) MPI_Finalize();
  }
};

const ::testing::Environment* const kMpiEnv =
    ::testing::AddGlobalTestEnvironment(new MPIEnvironment);
}  // namespace
