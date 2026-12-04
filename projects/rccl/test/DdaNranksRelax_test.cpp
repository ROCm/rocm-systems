/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Unit tests for the RCCL_DDA_NRANKS_RELAX low-rank DDA IPC AllReduce gate.
//
// These exercise ncclAllReduceDdaIpcEligible() and ncclDdaNranksRelaxEnabled()
// with the mock ncclComm (no GPUs required).
//
// RCCL_PARAM values are cached per-process, so the fixture tests below cover the
// default (relax-off) semantics that the eligibility change must preserve:
// exactly kDdaNranks stays eligible, and 2..7 rank comms are rejected unless the
// operator explicitly opts in.
//
// The relax-enabled path is covered by DdaNranksRelaxIsolatedTest, which re-execs
// this binary with RCCL_DDA_NRANKS_RELAX=1 pre-set (the value must be in the
// environment before any param read) and asserts every count in
// [2, kDdaNranks] becomes eligible while counts outside that range do not.
// End-to-end engagement is covered too: the dda_nranks_relax_4rank and
// dda_nranks_relax_7rank suites in mi355x_thor2_roce.json and
// mi300x_mellanox_ib.json run the rccl-tests sweep at 4 and 7 ranks with
// RCCL_DDA_NRANKS_RELAX=1 set in the environment. The isolated-process tests
// here remain the tighter check -- they call the DDA entry points directly, so
// no threshold or backend choice can route around the kernel under test.

#include "common/DdaIpcTestHelpers.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"

#include <rccl/rccl.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "algorithms/dda/all_gather/dda_all_gather.h"
#include "algorithms/dda/all_reduce/dda_all_reduce.h"
#include "algorithms/dda/alltoall/dda_alltoall.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"
#include "gtest/gtest.h"

namespace RcclUnitTesting
{

class DdaNranksRelaxTest : public ::testing::Test
{
protected:
    DdaIpcMockComm mockComm_;
    void*          sendbuff_{reinterpret_cast<void*>(0x10)};
    void*          recvbuff_{reinterpret_cast<void*>(0x20)};
    static constexpr size_t kCount{1024};  // 4 KiB fp32: flat path, 16B aligned
};

// With RCCL_DDA_NRANKS_RELAX unset the knob defaults to disabled.
TEST_F(DdaNranksRelaxTest, RelaxDisabledByDefault)
{
    EXPECT_FALSE(ncclDdaNranksRelaxEnabled());
}

// Default behaviour is preserved: a full kDdaNranks (8) clique stays eligible.
TEST_F(DdaNranksRelaxTest, FullCliqueEligibleByDefault)
{
    mockComm_.comm.nRanks = nccl_dda_detail::kDdaNranks;
    EXPECT_TRUE(ncclAllReduceDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum));
}

// Without the relax knob, 4-rank comms are NOT eligible for the DDA IPC path.
TEST_F(DdaNranksRelaxTest, FourRanksRejectedWhenRelaxOff)
{
    mockComm_.comm.nRanks = 4;
    EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum));
}

// Likewise for 2-rank comms.
TEST_F(DdaNranksRelaxTest, TwoRanksRejectedWhenRelaxOff)
{
    mockComm_.comm.nRanks = 2;
    EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum));
}

// With relax off (default), any count other than the full kDdaNranks clique is
// rejected -- e.g. a 3-rank comm.
TEST_F(DdaNranksRelaxTest, ThreeRanksRejectedWhenRelaxOff)
{
    mockComm_.comm.nRanks = 3;
    EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum));
}

// Standard eligibility guards remain intact at full clique size.
TEST_F(DdaNranksRelaxTest, NullCommRejected)
{
    EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
        nullptr, sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum));
}

TEST_F(DdaNranksRelaxTest, NonSumOpRejected)
{
    mockComm_.comm.nRanks = nccl_dda_detail::kDdaNranks;
    EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, kCount, ncclFloat32, ncclMax));
}

TEST_F(DdaNranksRelaxTest, MissingIpcResourcesRejected)
{
    mockComm_.comm.nRanks = nccl_dda_detail::kDdaNranks;
    mockComm_.setIpcResourcesPresent(false);
    EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
        mockComm_.get(), sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum));
}

// The dispatch gate agrees with eligibility when relax is off: the full clique
// reaches the launch path (and fails only the scratch-size check), while a
// low-rank comm is refused by ncclDdaIpcNranksSupported() before it. Distinct
// return codes keep the two apart. No GPU: both return before any kernel launch.
TEST_F(DdaNranksRelaxTest, DispatchRejectsLowRankWhenRelaxOff)
{
    mockComm_.comm.ddaScratchBytes = 0;

    mockComm_.comm.nRanks = nccl_dda_detail::kDdaNranks;
    EXPECT_EQ(ncclAllReduceDdaIpc(sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum,
                                  mockComm_.get(), nullptr),
              ncclInvalidArgument);

    for (int nRanks : {2, 3, 4, 5, 6, 7})
    {
        mockComm_.comm.nRanks = nRanks;
        EXPECT_EQ(ncclAllReduceDdaIpc(sendbuff_, recvbuff_, kCount, ncclFloat32, ncclSum,
                                      mockComm_.get(), nullptr),
                  ncclInvalidUsage)
            << "nRanks=" << nRanks << " must be refused with relax off";
    }
}

// Relaxed path (RCCL_DDA_NRANKS_RELAX=1). RCCL_PARAM caches per-process and
// NCCL_NO_CACHE is parsed once, so the relaxed value has to be set before any
// param read: run in a fresh re-exec'd process with the env pre-set. This proves
// the eligibility gate opens for every single-node count in [2, kDdaNranks] (and
// still rejects counts outside that range) when the operator opts in. The
// dda_nranks_relax_4rank and dda_nranks_relax_7rank test_runner suites exercise
// the 4- and 7-rank counts on hardware (7 is the widest runtime-kernel count;
// 8 uses the compile-time kernel); this test covers the whole range without
// needing GPUs.
TEST(DdaNranksRelaxIsolatedTest, RelaxedPathAdmitsTwoThroughEightRanks)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "RelaxedPathAdmitsTwoThroughEightRanks",
        []()
        {
            void*                  sendbuff = reinterpret_cast<void*>(0x10);
            void*                  recvbuff = reinterpret_cast<void*>(0x20);
            constexpr size_t       count    = 1024;  // 4 KiB fp32: flat path, 16B aligned
            DdaIpcMockComm         mockComm;

            EXPECT_TRUE(ncclDdaNranksRelaxEnabled());

            // With relax on, every single-node count in [2, kDdaNranks] is eligible
            // (kDdaNranks uses the specialised kernel, the rest the NRANKS == 0 one).
            for (int nRanks = 2; nRanks <= nccl_dda_detail::kDdaNranks; ++nRanks)
            {
                mockComm.comm.nRanks = nRanks;
                EXPECT_TRUE(ncclAllReduceDdaIpcEligible(
                    mockComm.get(), sendbuff, recvbuff, count, ncclFloat32, ncclSum))
                    << "nRanks=" << nRanks << " should be eligible with relax on";
            }

            // AllGather, ReduceScatter and AllToAll are also relaxed by this
            // branch (DdaNranksRelaxCollectives_test.cpp verifies that
            // directly across the relaxed rank counts); the 8-rank-only invariant that
            // held for them on the AllReduce-only PR does not apply here.

            // Counts outside [2, kDdaNranks] stay ineligible.
            for (int nRanks : {1, 9, 16})
            {
                mockComm.comm.nRanks = nRanks;
                EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
                    mockComm.get(), sendbuff, recvbuff, count, ncclFloat32, ncclSum))
                    << "nRanks=" << nRanks << " must not be eligible";
            }

            // Eligibility alone does not prove the dispatch routes the count: with
            // only the checks above, deleting a supported count from
            // ncclAllReduceDdaIpcTyped() would still pass. Drive the real entry
            // point and separate the two failure modes by rank count.
            //
            // ddaScratchBytes = 0 makes every supported count fail the scratch-size
            // check inside ncclAllReduceDdaIpcLaunch() and return
            // ncclInvalidArgument, which is reached only after the dispatch has
            // accepted the count -- and before any barrier deref or kernel launch,
            // so this needs no GPU. An unsupported count is rejected earlier by the
            // ncclDdaIpcNranksSupported() gate and returns ncclInvalidUsage.
            mockComm.comm.ddaScratchBytes = 0;

            for (int nRanks = 2; nRanks <= nccl_dda_detail::kDdaNranks; ++nRanks)
            {
                mockComm.comm.nRanks = nRanks;
                EXPECT_EQ(ncclAllReduceDdaIpc(sendbuff, recvbuff, count, ncclFloat32,
                                              ncclSum, mockComm.get(), nullptr),
                          ncclInvalidArgument)
                    << "nRanks=" << nRanks
                    << " should reach the launch path and fail the scratch check";
            }

            for (int nRanks : {1, 9, 16})
            {
                mockComm.comm.nRanks = nRanks;
                EXPECT_EQ(ncclAllReduceDdaIpc(sendbuff, recvbuff, count, ncclFloat32,
                                              ncclSum, mockComm.get(), nullptr),
                          ncclInvalidUsage)
                    << "nRanks=" << nRanks << " must be refused by the dispatch gate";
            }
        },
        {{"RCCL_DDA_NRANKS_RELAX", "1"}});
}

// The isolated test above only ever uses count=1024 (4 KiB), always below
// kDdaFlatTreeThresholdBytes (256 KiB), so the tree branch's
// `count % comm->nRanks` divisibility check is never exercised at a relaxed
// (non-8) rank count -- that branch only runs above the threshold, and 8 was
// the only rank count reachable there before this PR. Pin it directly at
// nRanks=3: one count that divides evenly (eligible) and one immediately
// above it that does not (ineligible), both otherwise identical.
TEST(DdaNranksRelaxIsolatedTest, TreeThresholdDivisibilityAtRelaxedRankCount)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "TreeThresholdDivisibilityAtRelaxedRankCount",
        []()
        {
            void*          sendbuff = reinterpret_cast<void*>(0x10);
            void*          recvbuff = reinterpret_cast<void*>(0x20);
            DdaIpcMockComm mockComm;
            mockComm.comm.nRanks = 3;

            // 196608 floats = 786432 B (> 256 KiB, tree path); 196608 % 3 == 0
            // and the per-rank slice (65536 floats = 262144 B) is 16-byte aligned.
            EXPECT_TRUE(ncclAllReduceDdaIpcEligible(
                mockComm.get(), sendbuff, recvbuff, 196608, ncclFloat32, ncclSum))
                << "196608 % 3 == 0 should be eligible for the tree path";

            // One count higher: same size class, but 196612 % 3 == 1.
            EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
                mockComm.get(), sendbuff, recvbuff, 196612, ncclFloat32, ncclSum))
                << "196612 % 3 == 1 must not be eligible for the tree path";

            // At nRanks=2, 196612 floats = 786448 B: passes the total-bytes 16-byte
            // check (786448 % 16 == 0) and is divisible by nRanks (196612 % 2 == 0),
            // but the per-rank slice (98306 floats = 393224 B) is not itself
            // 16-byte aligned: 393224 % 16 == 8. Total-bytes alignment and
            // divisibility are each individually satisfied here; only the
            // per-rank-slice check (the one specific to the tree path) catches
            // this, so this case actually exercises it -- unlike a count that
            // also fails the total-bytes check, which would be rejected earlier
            // regardless of the tree-specific logic.
            mockComm.comm.nRanks = 2;
            EXPECT_FALSE(ncclAllReduceDdaIpcEligible(
                mockComm.get(), sendbuff, recvbuff, 196612, ncclFloat32, ncclSum))
                << "196612 % 2 == 0 but the per-rank slice is not 16-byte aligned";
        },
        {{"RCCL_DDA_NRANKS_RELAX", "1"}});
}

// ncclAllReduceDdaIpcTreeEligible() directly: the pure predicate both
// ncclAllReduceDdaIpcEligible() and the IPC launch path call, so a mutation
// or drift between them shows up here as well as at the call sites above.
// No GPU, no comm, no relaxed-rank env var needed.
TEST(DdaAllReduceIpcTreeEligibleTest, RejectsNonPositiveRanks)
{
    EXPECT_FALSE(ncclAllReduceDdaIpcTreeEligible(/*count=*/1024, /*nRanks=*/0, /*typeSize=*/4));
    EXPECT_FALSE(ncclAllReduceDdaIpcTreeEligible(/*count=*/1024, /*nRanks=*/-1, /*typeSize=*/4));
}

TEST(DdaAllReduceIpcTreeEligibleTest, RejectsNonDivisibleCount)
{
    // 196612 % 3 == 1.
    EXPECT_FALSE(ncclAllReduceDdaIpcTreeEligible(/*count=*/196612, /*nRanks=*/3, /*typeSize=*/4));
}

TEST(DdaAllReduceIpcTreeEligibleTest, RejectsDivisibleButUnalignedSlice)
{
    // 196611 % 3 == 0, but (196611 / 3) * 4 == 262148, and 262148 % 16 == 4.
    EXPECT_FALSE(ncclAllReduceDdaIpcTreeEligible(/*count=*/196611, /*nRanks=*/3, /*typeSize=*/4));
}

TEST(DdaAllReduceIpcTreeEligibleTest, AcceptsDivisibleAndAlignedSlice)
{
    // 196608 % 3 == 0, and (196608 / 3) * 4 == 262144, which is 16-byte aligned.
    EXPECT_TRUE(ncclAllReduceDdaIpcTreeEligible(/*count=*/196608, /*nRanks=*/3, /*typeSize=*/4));
}

// ---------------------------------------------------------------------------
// Real-GPU comm-init engagement
// ---------------------------------------------------------------------------
//
// Everything above uses DdaIpcMockComm, which fabricates comm->ddaIpcMemHandler
// and comm->ddaScratch directly. None of it reaches the gate in init.cc:
//
//     } else if (comm->nNodes == 1 && ncclDdaIpcNranksSupported(comm->nRanks)) {
//       NCCLCHECKGOTO(ncclDdaIpcCommInit(comm), res, fail);
//
// Reverting that condition to the pre-feature `comm->nRanks == kDdaNranks`
// would leave the low-rank path dead at runtime with every test above still
// passing. The tests below close that: a real ncclCommInitRank at 2, 3 and 4
// ranks, then an assertion on whether ncclDdaIpcCommInit() actually stamped the
// communicator. 3 ranks is there on purpose: indexing that is only right for
// power-of-two clique sizes (a `% nRanks` turned into `& (nRanks - 1)`, a
// parity pick hardcoded to one value) passes at 2 and 4 and fails at 3.
//
// The negative control (relax off -> no resources) is what makes the positive
// case meaningful: without it, "the gate opened for 4 ranks" and "comm init
// always allocates these" are indistinguishable.
//
// --- Why fork() one process per rank, and not ncclCommInitAll ---
//
// comm->directMode is set whenever a single process drives more than one local
// rank, and ncclDdaIpcCommInit() bails out on it before allocating anything.
// ncclCommInitAll runs every rank in one process, so directMode is always true
// and the DDA IPC pointers stay null no matter what the gate decides -- the
// assertion would hold identically on a reverted build, proving nothing. One
// process per rank keeps directMode false and the gate observable. This mirrors
// P2pThenCollective_SameBuffer in RegisterTests.cpp, which forks for the same
// reason. The HIP runtime is not fork-safe, so the parent makes no HIP or RCCL
// call: rank 0's child performs the preconditions and publishes the unique ID.

namespace
{

enum class DdaInitState : int
{
    NotReady = 0,
    Ready    = 1,
    Skip     = -1,
};

struct DdaInitShared
{
    ncclUniqueId              id;
    std::atomic<DdaInitState> state;
};

enum DdaInitChildExit
{
    kDdaInitChildOk   = 0,
    kDdaInitChildFail = 1,
    kDdaInitChildSkip = 2,
};

// GTest assertions do not propagate across fork(); children report via exit code.
#define DDA_INIT_CHILD_HC(x)                                                              \
    do                                                                                    \
    {                                                                                     \
        hipError_t _e = (x);                                                              \
        if (_e != hipSuccess)                                                             \
        {                                                                                 \
            printf("[rank %d] HIP error %d (%s) @ %s:%d\n", rank, _e,                     \
                   hipGetErrorString(_e), __FILE__, __LINE__);                            \
            return kDdaInitChildFail;                                                     \
        }                                                                                 \
    } while (0)

#define DDA_INIT_CHILD_NC(x)                                                              \
    do                                                                                    \
    {                                                                                     \
        ncclResult_t _e = (x);                                                            \
        if (_e != ncclSuccess)                                                             \
        {                                                                                 \
            printf("[rank %d] RCCL error %d (%s) @ %s:%d\n", rank, _e,                    \
                   ncclGetErrorString(_e), __FILE__, __LINE__);                           \
            return kDdaInitChildFail;                                                     \
        }                                                                                 \
    } while (0)

// ncclDdaIpcCommInit() only runs on the architectures the DDA IPC kernels
// support; elsewhere it bails before allocating and the test cannot observe the
// gate either way.
bool ddaInitArchSupported(const char* gcnArchName)
{
    return strncmp(gcnArchName, "gfx942", 6) == 0 || strncmp(gcnArchName, "gfx950", 6) == 0;
}

bool allDevicesSupportDdaInit(int numDevices, char* unsupportedArchOut, size_t outLen)
{
    for (int dev = 0; dev < numDevices; dev++)
    {
        hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess)
        {
            return false;
        }
        if (!ddaInitArchSupported(prop.gcnArchName))
        {
            if (unsupportedArchOut && outLen > 0)
            {
                strncpy(unsupportedArchOut, prop.gcnArchName, outLen - 1);
                unsupportedArchOut[outLen - 1] = '\0';
            }
            return false;
        }
    }
    return true;
}

// Rank 0's preconditions and unique-ID generation, split out so that the
// DDA_INIT_CHILD_* macros' early returns stay inside it: whatever code this
// returns, the single caller below is then guaranteed to publish a terminal
// state for the other ranks. A path that returned without publishing would
// leave them waiting on a state that never arrives.
int ddaInitRank0Prepare(int rank, int nranks, DdaInitShared* shared)
{
    int numDevices = 0;
    DDA_INIT_CHILD_HC(hipGetDeviceCount(&numDevices));
    if (numDevices < nranks)
    {
        printf("Requires %d GPUs (detected %d).\n", nranks, numDevices);
        return kDdaInitChildSkip;
    }

    char unsupportedArch[256] = {0};
    if (!allDevicesSupportDdaInit(nranks, unsupportedArch, sizeof(unsupportedArch)))
    {
        printf("Unsupported GPU architecture '%s' for DDA IPC (requires gfx942 or gfx950).\n", unsupportedArch);
        return kDdaInitChildSkip;
    }

    // ncclDdaIpcCommInit() requires direct GPU-to-GPU P2P across the whole
    // clique; without it the resources stay null regardless of the gate.
    for (int i = 0; i < nranks; i++)
    {
        for (int j = i + 1; j < nranks; j++)
        {
            int canAccess = 0;
            DDA_INIT_CHILD_HC(hipDeviceCanAccessPeer(&canAccess, i, j));
            if (!canAccess)
            {
                printf("No direct P2P between GPU %d and %d; DDA IPC would not engage.\n", i, j);
                return kDdaInitChildSkip;
            }
        }
    }

    DDA_INIT_CHILD_NC(ncclGetUniqueId(&shared->id));
    return kDdaInitChildOk;
}

// Drives one real DDA IPC AllReduce on the live communicator and checks the
// numbers that come back.
//
// This is what pins the relaxed rank counts to a working kernel. Comm init only
// proves the resources were allocated; every other case in this file stops at
// the scratch check (ddaScratchBytes = 0) before the rank count is ever read, so
// nothing else here would notice if the NRANKS == 0 runtime kernel's
// `nRanksRuntime` were replaced by a hardcoded 8. At a 4-rank clique that
// substitution makes the kernel fold in peer slots 4..7, which ipc_init.cu
// deliberately leaves null/zeroed -- a wrong sum rather than a crash, which is
// exactly the kind of defect only a checked result catches.
//
// It calls ncclAllReduceDdaIpc() rather than ncclAllReduce() on purpose: the
// public entry point's backend choice depends on size thresholds and tuning
// heuristics, so it could silently stop selecting DDA and leave this test
// passing without ever running the kernel it exists to cover.
//
// Both kernels are exercised. They are separate template instantiations and the
// flat/tree split is by message size (kDdaFlatTreeThresholdBytes, 256 KiB), so
// covering only one would leave the other free to regress.
int ddaInitRunAllReduceCheck(int rank, int nranks, ncclComm* comm)
{
    hipStream_t stream = nullptr;
    DDA_INIT_CHILD_HC(hipStreamCreate(&stream));

    // 4 KiB stays under the 256 KiB flat/tree threshold; ~1 MiB clears it. The
    // launcher only takes the tree kernel when count % nranks == 0 and the
    // per-rank slice (count / nranks floats) is 16-byte aligned, and otherwise
    // falls back to flat without complaint. 262128 = 48 * 5461 meets both for
    // every rank count tested here (slices of 524256, 349504 and 262128 bytes
    // at 2, 3 and 4 ranks); 262144 would silently drop the 3-rank run to flat.
    const size_t counts[] = {1024, 262128};

    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci)
    {
        const size_t count = counts[ci];
        const size_t bytes = count * sizeof(float);

        void* sendbuff = nullptr;
        void* recvbuff = nullptr;
        DDA_INIT_CHILD_HC(hipMalloc(&sendbuff, bytes));
        DDA_INIT_CHILD_HC(hipMalloc(&recvbuff, bytes));

        // Rank r contributes r+1 everywhere, so a correct sum is nranks*(nranks+1)/2
        // in every element -- and a kernel folding in the wrong set of peers
        // lands on a different value.
        std::vector<float> host(count, static_cast<float>(rank + 1));
        DDA_INIT_CHILD_HC(hipMemcpy(sendbuff, host.data(), bytes, hipMemcpyHostToDevice));
        DDA_INIT_CHILD_HC(hipMemset(recvbuff, 0, bytes));

        const ncclResult_t ar =
            ncclAllReduceDdaIpc(sendbuff, recvbuff, count, ncclFloat32, ncclSum, comm, stream);
        if (ar != ncclSuccess)
        {
            printf("[rank %d] ncclAllReduceDdaIpc(count=%zu) failed: %d (%s)\n", rank, count, ar,
                   ncclGetErrorString(ar));
            return kDdaInitChildFail;
        }
        DDA_INIT_CHILD_HC(hipStreamSynchronize(stream));

        std::vector<float> out(count, 0.0f);
        DDA_INIT_CHILD_HC(hipMemcpy(out.data(), recvbuff, bytes, hipMemcpyDeviceToHost));

        const float expected = static_cast<float>(nranks * (nranks + 1) / 2);
        for (size_t i = 0; i < count; ++i)
        {
            if (out[i] != expected)
            {
                printf("[rank %d] count=%zu element %zu: expected %.1f, got %.1f "
                       "(a wrong participant set would produce exactly this)\n",
                       rank, count, i, expected, out[i]);
                return kDdaInitChildFail;
            }
        }

        DDA_INIT_CHILD_HC(hipFree(sendbuff));
        DDA_INIT_CHILD_HC(hipFree(recvbuff));
    }

    DDA_INIT_CHILD_HC(hipStreamDestroy(stream));
    return kDdaInitChildOk;
}

// The three non-AllReduce DDA IPC collectives, on the same live communicator.
//
// Each has its own <T, 0> runtime-rank instantiation, and each is dispatched by
// the same NRANKS == 0 fallback the AllReduce check above covers -- but they are
// separate kernels, so covering AllReduce alone leaves these three free to
// regress. Like that check these call the ncclXxxDdaIpc() entry points directly
// rather than the public collectives, so no size threshold or backend choice can
// route around the kernel under test.
//
// Every payload below encodes the contributing rank, not a constant: a kernel
// that folds in the wrong participant set (peer slots 4..7 are null/zeroed at 4
// ranks) produces a wrong value rather than a crash, and only a checked result
// catches that.
//
// sendcount is a multiple of 4 so sendcount * sizeof(float) is 16-byte aligned,
// which the AllGather and AllToAll eligibility predicates both require.
constexpr size_t kDdaInitCollectiveCount = 65536;

// AllGather: rank r contributes r+1, so chunk j of the gathered result must hold
// j+1. A wrong peer set leaves some chunk at its memset zero instead.
int ddaInitRunAllGatherCheck(int rank, int nranks, ncclComm* comm)
{
    hipStream_t stream = nullptr;
    DDA_INIT_CHILD_HC(hipStreamCreate(&stream));

    const size_t sendcount = kDdaInitCollectiveCount;
    const size_t sendBytes = sendcount * sizeof(float);
    const size_t recvBytes = sendBytes * static_cast<size_t>(nranks);

    void* sendbuff = nullptr;
    void* recvbuff = nullptr;
    DDA_INIT_CHILD_HC(hipMalloc(&sendbuff, sendBytes));
    DDA_INIT_CHILD_HC(hipMalloc(&recvbuff, recvBytes));

    std::vector<float> host(sendcount, static_cast<float>(rank + 1));
    DDA_INIT_CHILD_HC(hipMemcpy(sendbuff, host.data(), sendBytes, hipMemcpyHostToDevice));
    DDA_INIT_CHILD_HC(hipMemset(recvbuff, 0, recvBytes));

    const ncclResult_t ag =
        ncclAllGatherDdaIpc(sendbuff, recvbuff, sendcount, ncclFloat32, comm, stream);
    if (ag != ncclSuccess)
    {
        printf("[rank %d] ncclAllGatherDdaIpc(sendcount=%zu) failed: %d (%s)\n", rank, sendcount, ag,
               ncclGetErrorString(ag));
        return kDdaInitChildFail;
    }
    DDA_INIT_CHILD_HC(hipStreamSynchronize(stream));

    std::vector<float> out(sendcount * static_cast<size_t>(nranks), 0.0f);
    DDA_INIT_CHILD_HC(hipMemcpy(out.data(), recvbuff, recvBytes, hipMemcpyDeviceToHost));

    for (int j = 0; j < nranks; ++j)
    {
        const float expected = static_cast<float>(j + 1);
        for (size_t k = 0; k < sendcount; ++k)
        {
            const size_t i = static_cast<size_t>(j) * sendcount + k;
            if (out[i] != expected)
            {
                printf("[rank %d] allgather chunk %d element %zu: expected %.1f, got %.1f\n", rank, j,
                       k, expected, out[i]);
                return kDdaInitChildFail;
            }
        }
    }

    DDA_INIT_CHILD_HC(hipFree(sendbuff));
    DDA_INIT_CHILD_HC(hipFree(recvbuff));
    DDA_INIT_CHILD_HC(hipStreamDestroy(stream));
    return kDdaInitChildOk;
}



// ReduceScatter: rank r fills chunk j with (r+1)*(j+1), so the shard rank r keeps
// is sum over sources s of (s+1)*(r+1) = (r+1) * nranks*(nranks+1)/2. Scaling by
// the chunk index makes the expected value differ per rank, so this also catches a
// kernel that reduces the right peers into the wrong shard -- which a payload
// constant across chunks would hide.
//
// Two shard sizes, one either side of kDdaRsIpcKernelCopyMaxBytes (1 MiB): the
// launcher stages the send buffer into scratch in-kernel for the small shard and
// with a host cudaMemcpyAsync for the large one. Those are separate kernel
// instantiations, and only the in-kernel one loops over the shards itself, so a
// single size would leave the other free to regress at a non-8 rank count.
int ddaInitRunReduceScatterCheck(int rank, int nranks, ncclComm* comm)
{
    hipStream_t stream = nullptr;
    DDA_INIT_CHILD_HC(hipStreamCreate(&stream));

    // 256 KiB shard (in-kernel staging) and 2 MiB shard (host pre-copy).
    const size_t recvcounts[] = {kDdaInitCollectiveCount, 8 * kDdaInitCollectiveCount};

    for (size_t ci = 0; ci < sizeof(recvcounts) / sizeof(recvcounts[0]); ++ci)
    {
        const size_t recvcount = recvcounts[ci];
        const size_t recvBytes = recvcount * sizeof(float);
        const size_t sendBytes = recvBytes * static_cast<size_t>(nranks);

        void* sendbuff = nullptr;
        void* recvbuff = nullptr;
        DDA_INIT_CHILD_HC(hipMalloc(&sendbuff, sendBytes));
        DDA_INIT_CHILD_HC(hipMalloc(&recvbuff, recvBytes));

        std::vector<float> host(recvcount * static_cast<size_t>(nranks), 0.0f);
        for (int j = 0; j < nranks; ++j)
        {
            const float v = static_cast<float>((rank + 1) * (j + 1));
            for (size_t k = 0; k < recvcount; ++k)
            {
                host[static_cast<size_t>(j) * recvcount + k] = v;
            }
        }
        DDA_INIT_CHILD_HC(hipMemcpy(sendbuff, host.data(), sendBytes, hipMemcpyHostToDevice));
        DDA_INIT_CHILD_HC(hipMemset(recvbuff, 0, recvBytes));

        const ncclResult_t rs = ncclReduceScatterDdaIpc(sendbuff, recvbuff, recvcount, ncclFloat32,
                                                        ncclSum, comm, stream);
        if (rs != ncclSuccess)
        {
            printf("[rank %d] ncclReduceScatterDdaIpc(recvcount=%zu) failed: %d (%s)\n", rank,
                   recvcount, rs, ncclGetErrorString(rs));
            return kDdaInitChildFail;
        }
        DDA_INIT_CHILD_HC(hipStreamSynchronize(stream));

        std::vector<float> out(recvcount, 0.0f);
        DDA_INIT_CHILD_HC(hipMemcpy(out.data(), recvbuff, recvBytes, hipMemcpyDeviceToHost));

        const float expected = static_cast<float>((rank + 1) * (nranks * (nranks + 1) / 2));
        for (size_t k = 0; k < recvcount; ++k)
        {
            if (out[k] != expected)
            {
                printf("[rank %d] reducescatter recvcount=%zu element %zu: expected %.1f, got %.1f\n",
                       rank, recvcount, k, expected, out[k]);
                return kDdaInitChildFail;
            }
        }

        DDA_INIT_CHILD_HC(hipFree(sendbuff));
        DDA_INIT_CHILD_HC(hipFree(recvbuff));
    }

    DDA_INIT_CHILD_HC(hipStreamDestroy(stream));
    return kDdaInitChildOk;
}
// AllToAll: rank r sends (r+1)*10 + (d+1) to destination d, so the chunk rank r
// receives from source s must hold (s+1)*10 + (r+1). Encoding both endpoints is
// what makes this catch a transposed exchange -- a payload keyed on the sender
// alone would look identical whether the kernel read row r or column r. At 4
// ranks the largest value is 44, exactly representable in float.
//
// Two per-pair sizes, one either side of the single-block cutoff
// (ddaAlltoAllSingleBlockGrid, 8 KiB per pair): below it the kernel stages the
// whole send buffer into scratch itself, sized by the rank count; above it the
// host copies first. Those are separate instantiations, so one size alone would
// leave the other unexercised at a non-8 rank count.
int ddaInitRunAllToAllCheck(int rank, int nranks, ncclComm* comm)
{
    hipStream_t stream = nullptr;
    DDA_INIT_CHILD_HC(hipStreamCreate(&stream));

    // 4 KiB per pair (in-kernel staging) and 256 KiB per pair (host pre-copy).
    const size_t counts[] = {1024, kDdaInitCollectiveCount};

    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci)
    {
        const size_t count = counts[ci];  // elements per rank pair
        const size_t bytes = count * sizeof(float) * static_cast<size_t>(nranks);

        void* sendbuff = nullptr;
        void* recvbuff = nullptr;
        DDA_INIT_CHILD_HC(hipMalloc(&sendbuff, bytes));
        DDA_INIT_CHILD_HC(hipMalloc(&recvbuff, bytes));

        std::vector<float> host(count * static_cast<size_t>(nranks), 0.0f);
        for (int d = 0; d < nranks; ++d)
        {
            const float v = static_cast<float>((rank + 1) * 10 + (d + 1));
            for (size_t k = 0; k < count; ++k)
            {
                host[static_cast<size_t>(d) * count + k] = v;
            }
        }
        DDA_INIT_CHILD_HC(hipMemcpy(sendbuff, host.data(), bytes, hipMemcpyHostToDevice));
        DDA_INIT_CHILD_HC(hipMemset(recvbuff, 0, bytes));

        const ncclResult_t a2a =
            ncclAllToAllDdaIpc(sendbuff, recvbuff, count, ncclFloat32, comm, stream);
        if (a2a != ncclSuccess)
        {
            printf("[rank %d] ncclAllToAllDdaIpc(count=%zu) failed: %d (%s)\n", rank, count, a2a,
                   ncclGetErrorString(a2a));
            return kDdaInitChildFail;
        }
        DDA_INIT_CHILD_HC(hipStreamSynchronize(stream));

        std::vector<float> out(count * static_cast<size_t>(nranks), 0.0f);
        DDA_INIT_CHILD_HC(hipMemcpy(out.data(), recvbuff, bytes, hipMemcpyDeviceToHost));

        for (int src = 0; src < nranks; ++src)
        {
            const float expected = static_cast<float>((src + 1) * 10 + (rank + 1));
            for (size_t k = 0; k < count; ++k)
            {
                const size_t i = static_cast<size_t>(src) * count + k;
                if (out[i] != expected)
                {
                    printf("[rank %d] alltoall count=%zu chunk-from-%d element %zu: expected %.1f, got %.1f\n",
                           rank, count, src, k, expected, out[i]);
                    return kDdaInitChildFail;
                }
            }
        }

        DDA_INIT_CHILD_HC(hipFree(sendbuff));
        DDA_INIT_CHILD_HC(hipFree(recvbuff));
    }

    DDA_INIT_CHILD_HC(hipStreamDestroy(stream));
    return kDdaInitChildOk;
}
// Runs entirely inside a forked child: the first HIP/RCCL call happens here.
int ddaInitRunRank(int rank, int nranks, DdaInitShared* shared, bool expectResources)
{
    if (rank == 0)
    {
        const int prep = ddaInitRank0Prepare(rank, nranks, shared);
        // Publish on every path, including the HIP/RCCL error ones: the other
        // ranks are already waiting and only rank 0 can release them.
        shared->state.store(prep == kDdaInitChildOk ? DdaInitState::Ready : DdaInitState::Skip,
                            std::memory_order_release);
        if (prep != kDdaInitChildOk)
        {
            return prep;
        }
    }
    else
    {
        // Bounded wait rather than an unbounded spin. Rank 0 always publishes,
        // so the deadline should never be reached; it is here so that a future
        // path that somehow does not publish costs a failed test rather than a
        // wedged run (the runner kills the re-exec'd child by pid, not the
        // process group, so a spinner would outlive the suite timeout).
        constexpr int kWaitSeconds = 120;
        DdaInitState  st           = DdaInitState::NotReady;
        const auto    deadline     = std::chrono::steady_clock::now() + std::chrono::seconds(kWaitSeconds);
        while ((st = shared->state.load(std::memory_order_acquire)) == DdaInitState::NotReady)
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                printf("[rank %d] rank 0 published no state within %d s; giving up.\n", rank, kWaitSeconds);
                return kDdaInitChildFail;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (st == DdaInitState::Skip)
        {
            return kDdaInitChildSkip;
        }
    }

    ncclUniqueId id = shared->id;

    DDA_INIT_CHILD_HC(hipSetDevice(rank));

    ncclComm_t commHandle{};
    DDA_INIT_CHILD_NC(ncclCommInitRank(&commHandle, nranks, id, rank));

    // Cast to the internal struct to observe what comm init actually did.
    ncclComm*  c       = commHandle;
    const bool haveDda = (c->ddaIpcMemHandler != nullptr) && (c->ddaScratch != nullptr) &&
                         (c->ddaPeerPtrsDev != nullptr);

    int rc = kDdaInitChildOk;
    if (haveDda != expectResources)
    {
        printf("[rank %d] nranks=%d relax=%d: expected DDA IPC resources %s, but "
               "ddaIpcMemHandler=%p ddaScratch=%p ddaPeerPtrsDev=%p\n",
               rank, nranks, expectResources ? 1 : 0, expectResources ? "present" : "absent",
               c->ddaIpcMemHandler, c->ddaScratch, c->ddaPeerPtrsDev);
        rc = kDdaInitChildFail;
    }

    // Only meaningful when the gate opened: with relax off at a non-8 rank count
    // the resources are absent by design and there is no DDA kernel to drive.
    if (rc == kDdaInitChildOk && expectResources)
    {
        rc = ddaInitRunAllReduceCheck(rank, nranks, c);
    }
    if (rc == kDdaInitChildOk && expectResources)
    {
        rc = ddaInitRunAllGatherCheck(rank, nranks, c);
    }
    if (rc == kDdaInitChildOk && expectResources)
    {
        rc = ddaInitRunReduceScatterCheck(rank, nranks, c);
    }
    if (rc == kDdaInitChildOk && expectResources)
    {
        rc = ddaInitRunAllToAllCheck(rank, nranks, c);
    }

    // A failed check must not end in ncclCommDestroy(): it waits in an
    // intra-node barrier for peers that are themselves parked in the next
    // collective's GPU barrier waiting for this rank, so nobody would exit and
    // the run would burn the supervisor's whole deadline as a generic timeout.
    // Aborting lets this rank exit at once, and the supervisor then kills the
    // stranded peers and reports this rank as the one that failed.
    if (rc != kDdaInitChildOk)
    {
        (void)ncclCommAbort(commHandle);
        return rc;
    }

    DDA_INIT_CHILD_NC(ncclCommDestroy(commHandle));
    return rc;
}

// Upper bound on the whole run, from the first fork to the last child exiting.
// It must sit clearly below the isolated runner's per-test timeout
// (kDefaultTestTimeoutSeconds, 300 s, in ProcessIsolatedTestRunner.cpp): when
// that fires the runner abandons the test thread and kills the re-exec'd
// supervisor by pid only, so any rank still alive -- hung in ncclCommInitRank,
// or in a DDA kernel's GPU barrier waiting on a peer that already returned --
// would be orphaned with its GPU held. 240 s plus the reap grace below still
// leaves the runner ~40 s, and is far above a healthy run (seconds) and above
// the 120 s rank-0 handshake bound in ddaInitRunRank().
constexpr int kDdaInitSupervisorTimeoutSeconds = 240;
// How long to wait for SIGKILLed children to be reaped. Normally immediate; a
// child in an uninterruptible driver call can take longer, and we would rather
// report it than block the supervisor past the runner's deadline.
constexpr int kDdaInitReapGraceSeconds = 20;
constexpr int kDdaInitPollIntervalMs   = 10;

struct DdaInitRankChild
{
    pid_t pid       = -1;     // -1 until forked
    int   status    = 0;      // waitpid status; valid once reaped
    bool  reaped    = false;
    bool  killed    = false;  // the supervisor sent it SIGKILL
    int   waitErrno = 0;      // non-zero if waitpid itself failed for it
};

bool ddaInitChildSucceededOrSkipped(int status)
{
    return WIFEXITED(status) &&
           (WEXITSTATUS(status) == kDdaInitChildOk || WEXITSTATUS(status) == kDdaInitChildSkip);
}

// Non-blocking reap of one child. Returns true once the child is accounted for
// (exited, or waitpid failed for a reason other than EINTR).
bool ddaInitTryReap(DdaInitRankChild& kid)
{
    if (kid.pid <= 0 || kid.reaped)
    {
        return true;
    }
    int         status = 0;
    const pid_t got    = waitpid(kid.pid, &status, WNOHANG);
    if (got == 0 || (got < 0 && errno == EINTR))
    {
        return false;
    }
    kid.reaped = true;
    if (got < 0)
    {
        kid.waitErrno = errno;
    }
    else
    {
        kid.status = status;
    }
    return true;
}

// SIGKILLs every forked child that has not been reaped yet, then reaps them
// all within kDdaInitReapGraceSeconds, so no rank outlives the test holding a
// GPU and none is left behind as a zombie.
void ddaInitKillAndReap(std::vector<DdaInitRankChild>& kids)
{
    for (DdaInitRankChild& kid : kids)
    {
        if (kid.pid > 0 && !kid.reaped)
        {
            kill(kid.pid, SIGKILL);
            kid.killed = true;
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kDdaInitReapGraceSeconds);
    for (;;)
    {
        bool allReaped = true;
        for (DdaInitRankChild& kid : kids)
        {
            allReaped = ddaInitTryReap(kid) && allReaped;
        }
        if (allReaped || std::chrono::steady_clock::now() > deadline)
        {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kDdaInitPollIntervalMs));
    }
}

// Forks nranks children, each initialising one rank of a real communicator, and
// checks whether comm init engaged the DDA IPC path.
//
// The children are polled rather than waited on: a rank that fails returns
// early, and its peers may then block forever in comm init or in a DDA
// kernel's GPU barrier waiting for it. So the first failing rank, or the
// overall deadline, ends the run -- every remaining rank is killed and reaped
// here instead of being left to the runner, which cannot see them.
void runDdaIpcCommInitEngagementTest(int nranks, bool expectResources)
{
    // Shared region set up before any fork and before any HIP/RCCL call.
    DdaInitShared* shared = static_cast<DdaInitShared*>(
        mmap(nullptr, sizeof(DdaInitShared), PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(shared, MAP_FAILED) << "mmap for shared bootstrap failed";
    new (&shared->state) std::atomic<DdaInitState>(DdaInitState::NotReady);

    // Anything still buffered here would otherwise be inherited, and printed
    // again, by every child.
    fflush(stdout);

    // Started before the first fork, so the bound covers spawning as well.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kDdaInitSupervisorTimeoutSeconds);

    std::vector<DdaInitRankChild> kids(nranks);
    for (int r = 0; r < nranks; r++)
    {
        const pid_t pid = fork();
        if (pid < 0)
        {
            const int forkErrno = errno;
            ddaInitKillAndReap(kids);
            munmap(shared, sizeof(DdaInitShared));
            FAIL() << "fork() failed for rank " << r << " (" << strerror(forkErrno) << "); killed the "
                   << r << " rank(s) already started.";
        }
        if (pid == 0)
        {
            // stdout is a pipe to the runner, hence fully buffered. A rank the
            // supervisor SIGKILLs never reaches the flush below, so without this
            // its "expected X, got Y" line would be lost with it.
            setvbuf(stdout, nullptr, _IONBF, 0);
            const int rc = ddaInitRunRank(r, nranks, shared, expectResources);
            // _exit() skips stdio teardown; flush so the rank's diagnostics
            // reach the runner's captured output.
            fflush(stdout);
            _exit(rc);
        }
        kids[r].pid = pid;
    }

    int  firstFailed = -1;
    bool timedOut    = false;
    for (;;)
    {
        bool allReaped = true;
        for (int r = 0; r < nranks; r++)
        {
            const bool wasReaped = kids[r].reaped;
            if (!ddaInitTryReap(kids[r]))
            {
                allReaped = false;
                continue;
            }
            if (!wasReaped && firstFailed < 0 &&
                (kids[r].waitErrno != 0 || !ddaInitChildSucceededOrSkipped(kids[r].status)))
            {
                firstFailed = r;
            }
        }
        if (allReaped || firstFailed >= 0)
        {
            break;
        }
        if (std::chrono::steady_clock::now() > deadline)
        {
            timedOut = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kDdaInitPollIntervalMs));
    }

    ddaInitKillAndReap(kids);
    munmap(shared, sizeof(DdaInitShared));

    // A child that exited on its own between the last poll and the SIGKILL
    // keeps its real status; only a SIGKILL death counts as killed by us.
    std::string killedRanks;
    for (int r = 0; r < nranks; r++)
    {
        DdaInitRankChild& kid = kids[r];
        if (kid.killed && kid.reaped && kid.waitErrno == 0)
        {
            if (WIFSIGNALED(kid.status) && WTERMSIG(kid.status) == SIGKILL)
            {
                killedRanks += (killedRanks.empty() ? "" : ", ") + std::to_string(r);
            }
            else
            {
                kid.killed = false;
            }
        }
    }
    const std::string killedNote =
        killedRanks.empty() ? std::string() : "; killed still-running rank(s) " + killedRanks;

    if (timedOut)
    {
        ADD_FAILURE() << "Ranks did not all finish within " << kDdaInitSupervisorTimeoutSeconds
                      << " s (hung in ncclCommInitRank or a DDA collective?)" << killedNote << ".";
    }

    bool anySkip = false;
    bool anyFail = timedOut;
    for (int r = 0; r < nranks; r++)
    {
        const DdaInitRankChild& kid  = kids[r];
        const std::string       note = (r == firstFailed) ? killedNote : std::string();
        if (!kid.reaped)
        {
            anyFail = true;
            ADD_FAILURE() << "Rank " << r << " child (pid " << kid.pid << ") did not exit within "
                          << kDdaInitReapGraceSeconds << " s of SIGKILL; it may still hold GPU " << r << ".";
        }
        else if (kid.waitErrno != 0)
        {
            anyFail = true;
            ADD_FAILURE() << "waitpid() failed for rank " << r << " child (pid " << kid.pid
                          << "): " << strerror(kid.waitErrno) << note << ".";
        }
        else if (kid.killed)
        {
            // Already covered by the failing rank's or the timeout's message.
            anyFail = true;
        }
        else if (WIFEXITED(kid.status))
        {
            const int code = WEXITSTATUS(kid.status);
            if (code == kDdaInitChildSkip)
            {
                anySkip = true;
            }
            else if (code != kDdaInitChildOk)
            {
                anyFail = true;
                ADD_FAILURE() << "Rank " << r << " child exited with failure code " << code << note << ".";
            }
        }
        else
        {
            anyFail = true;
            ADD_FAILURE() << "Rank " << r << " child terminated abnormally (status " << kid.status
                          << (WIFSIGNALED(kid.status) ? ", signal " + std::to_string(WTERMSIG(kid.status))
                                                      : std::string())
                          << ")" << note << ".";
        }
    }

    if (anySkip && !anyFail)
    {
        GTEST_SKIP() << "Requires " << nranks
                     << " P2P-capable gfx942/gfx950 GPUs; preconditions not met.";
    }
}

}  // namespace

// With the knob on, a 4-rank communicator must come out of ncclCommInitRank with
// the DDA IPC resources allocated -- i.e. init.cc's gate admitted a non-8 rank
// count and ncclDdaIpcCommInit() ran to completion. Reverting that gate to
// `comm->nRanks == kDdaNranks` makes this fail.
TEST(DdaNranksRelaxIsolatedTest, FourRankCommInitAllocatesDdaIpcResources)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "FourRankCommInitAllocatesDdaIpcResources",
        []() { runDdaIpcCommInitEngagementTest(/*nranks=*/4, /*expectResources=*/true); },
        {{"RCCL_DDA_NRANKS_RELAX", "1"}});
}

// Same as above at the smallest relaxed clique, where every rank has exactly
// one peer.
TEST(DdaNranksRelaxIsolatedTest, TwoRankCommInitAllocatesDdaIpcResources)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "TwoRankCommInitAllocatesDdaIpcResources",
        []() { runDdaIpcCommInitEngagementTest(/*nranks=*/2, /*expectResources=*/true); },
        {{"RCCL_DDA_NRANKS_RELAX", "1"}});
}

// Same as above at an odd, non-power-of-two clique: the only tested count at
// which `% nRanks` and `& (nRanks - 1)` disagree, or a parity-based pick lands
// on the other value.
TEST(DdaNranksRelaxIsolatedTest, ThreeRankCommInitAllocatesDdaIpcResources)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "ThreeRankCommInitAllocatesDdaIpcResources",
        []() { runDdaIpcCommInitEngagementTest(/*nranks=*/3, /*expectResources=*/true); },
        {{"RCCL_DDA_NRANKS_RELAX", "1"}});
}

// Negative control for the test above: with the knob off, the same 4-rank
// communicator must NOT get DDA IPC resources. Without this, the positive test
// cannot distinguish "the gate opened" from "comm init always allocates these".
TEST(DdaNranksRelaxIsolatedTest, FourRankCommInitSkipsDdaIpcWhenRelaxOff)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "FourRankCommInitSkipsDdaIpcWhenRelaxOff",
        []() { runDdaIpcCommInitEngagementTest(/*nranks=*/4, /*expectResources=*/false); },
        {{"RCCL_DDA_NRANKS_RELAX", "0"}});
}

}  // namespace RcclUnitTesting
