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
 * lacks a prerequisite, every rank skips.
 ************************************************************************/

#include <mpi.h>
#include <hip/hip_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device_wrapper.h>

/* -----------------------------------------------------------------------
 * Error-checking macros — fail the current assertion rather than abort the
 * whole MPI job, so one rank's HIP/NCCL error is still reported cleanly.
 * --------------------------------------------------------------------- */
#define HIP_ASSERT(stmt)                                                     \
  do {                                                                       \
    hipError_t _e = (stmt);                                                  \
    ASSERT_EQ(_e, hipSuccess)                                                \
        << "HIP error " << (int)_e << " (" << hipGetErrorName(_e) << ") at " \
        << __FILE__ << ":" << __LINE__ << ": " << hipGetErrorString(_e);     \
  } while (0)

#define NCCL_ASSERT(stmt)                                                    \
  do {                                                                       \
    ncclResult_t _r = (stmt);                                                \
    ASSERT_EQ(_r, ncclSuccess)                                               \
        << "NCCL error " << (int)_r << " (" << ncclGetErrorString(_r)        \
        << ") at " << __FILE__ << ":" << __LINE__;                           \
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
    ASSERT_EQ(hipSetDevice(local), hipSuccess);

    ncclUniqueId id{};
    if (worldRank_ == 0) ASSERT_EQ(ncclGetUniqueId(&id), ncclSuccess);
    MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, MPI_COMM_WORLD);

    ASSERT_EQ(ncclCommInitRank(&comm_, worldSize_, id, worldRank_), ncclSuccess);
    ASSERT_EQ(hipStreamCreate(&stream_), hipSuccess);
  }

  /* Try to build the GIN device comm. Returns the ncclResult_t so the caller
   * can GTEST_SKIP (vs FAIL) when device-comm creation is blocked by an
   * environment prerequisite rather than by the code under test. */
  ncclResult_t makeGinDevComm() {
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

    ncclResult_t r = ncclDevCommCreate(comm_, &reqs, &devComm_);
    if (r == ncclSuccess) {
      devCommValid_ = true;
      MPI_Barrier(MPI_COMM_WORLD);  /* all ranks set up before any launch */
    }
    return r;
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
  /* ncclDevCommCreate needs symmetric-memory (cuMem/VMM) support, which the
   * runtime disables on hosts without working VMM / DMA-BUF export or a HIP version below
   * the cuMem threshold (ROCm 7.0.2.x backport / HIP >= 7.12). Skip (not fail)
   * when a GIN device comm cannot be created on this host. */
  if (ncclResult_t r = makeGinDevComm(); r != ncclSuccess)
    GTEST_SKIP() << "ncclDevCommCreate failed (" << ncclGetErrorString(r)
                 << "): GIN device comm requires symmetric-memory (cuMem) "
                    "support — working VMM and HIP >= 7.12 / ROCm "
                    "7.0.2.x. Not available on this host.";

  k_ir_gin_barrier<<<1, 32, 0, stream_>>>(kIters, devComm_);
  HIP_ASSERT(hipGetLastError());
  /* Kernel completion IS the assertion: Init + kIters Syncs across the ranks
   * over the GIN rail barrier all succeeded in lockstep. */
  HIP_ASSERT(hipStreamSynchronize(stream_));
  MPI_Barrier(MPI_COMM_WORLD);
}

/* =====================================================================
 * [C2] ncclBarrierSession{Init,Sync} — functional composite (LSA+GIN) barrier
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C2_CompositeBarrierSession_TwoRanks) {
  /* Same symmetric-memory (cuMem) prerequisite as C1; skip when unavailable. */
  if (ncclResult_t r = makeGinDevComm(); r != ncclSuccess)
    GTEST_SKIP() << "ncclDevCommCreate failed (" << ncclGetErrorString(r)
                 << "): GIN device comm requires symmetric-memory (cuMem) "
                    "support — working VMM and HIP >= 7.12 / ROCm "
                    "7.0.2.x. Not available on this host.";

  k_ir_composite_barrier<<<1, 32, 0, stream_>>>(kIters, devComm_);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipStreamSynchronize(stream_));
  MPI_Barrier(MPI_COMM_WORLD);
}

/* =====================================================================
 * [C3] ncclBarrierSessionInitWorld_P / ncclBarrierSessionSync_P — world
 *      hybrid barrier with the Put fence
 * ==================================================================== */
TEST_F(IRGinBarrierMPITest, C3_WorldBarrierSessionP_TwoRanks) {
  /* Same symmetric-memory (cuMem) prerequisite as C1; skip when unavailable. */
  if (ncclResult_t r = makeGinDevComm(); r != ncclSuccess)
    GTEST_SKIP() << "ncclDevCommCreate failed (" << ncclGetErrorString(r)
                 << "): GIN device comm requires symmetric-memory (cuMem) "
                    "support — working VMM and HIP >= 7.12 / ROCm "
                    "7.0.2.x. Not available on this host.";

  /* The last rank stalls kDelayMs before each of kIters syncs, so a rank whose
   * syncs wait spends about kIters * kDelayMs in them. Launch skew between the
   * ranks only moves that by the skew, so half of it is the bound. */
  constexpr long long kDelayMs = 10;
  int dev = 0, wallClockKHz = 0;
  HIP_ASSERT(hipGetDevice(&dev));
  HIP_ASSERT(hipDeviceGetAttribute(&wallClockKHz, hipDeviceAttributeWallClockRate, dev));
  ASSERT_GT(wallClockKHz, 0);
  const long long delayTicks = kDelayMs * wallClockKHz;
  const bool slow = worldRank_ == worldSize_ - 1;

  int* dInfo = nullptr;
  long long* dElapsed = nullptr;
  unsigned long long* dDelta = nullptr;
  HIP_ASSERT(hipMalloc(&dInfo, 4 * sizeof(int)));
  HIP_ASSERT(hipMalloc(&dElapsed, sizeof(long long)));
  HIP_ASSERT(hipMalloc(&dDelta, 2 * sizeof(unsigned long long)));
  HIP_ASSERT(hipMemset(dInfo, 0xFF, 4 * sizeof(int)));
  HIP_ASSERT(hipMemset(dElapsed, 0, sizeof(long long)));
  HIP_ASSERT(hipMemset(dDelta, 0xFF, 2 * sizeof(unsigned long long)));
  k_ir_world_barrier_p<<<1, 32, 0, stream_>>>(kIters, devComm_, dInfo, slow, delayTicks, dElapsed, dDelta);
  HIP_ASSERT(hipGetLastError());
  HIP_ASSERT(hipStreamSynchronize(stream_));
  int info[4] = {};
  long long elapsedTicks = 0;
  unsigned long long delta[2] = {};
  HIP_ASSERT(hipMemcpy(info, dInfo, sizeof info, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipMemcpy(&elapsedTicks, dElapsed, sizeof elapsedTicks, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipMemcpy(delta, dDelta, sizeof delta, hipMemcpyDeviceToHost));
  HIP_ASSERT(hipFree(dInfo));
  HIP_ASSERT(hipFree(dElapsed));
  HIP_ASSERT(hipFree(dDelta));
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
