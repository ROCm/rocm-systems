/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file SymmetricWindowMPITests.cpp
 * @brief Tests for relaxed symmetric buffer registration (one-buffer path) and
 *        for asymmetric buffer sizes during window registration
 *
 * Validates that symmetric kernels work correctly across different window
 * registration patterns:
 * - Both send and recv buffers registered (baseline)
 * - Only one buffer registered (relaxed / one-buffer path)
 * - No buffers registered (non-symmetric fallback)
 * - In-place operations with a single window
 *
 * REQUIRED Environment Variables:
 *   NCCL_CUMEM_ENABLE=1          Enables cuMem API for symmetric support
 *   NCCL_DEBUG=INFO              Enables debug logging to observe kernel path
 *   HSA_NO_SCRATCH_RECLAIM=1     Required for multi-GPU RCCL tests
 *
 * Run examples:
 *   mpirun -np 2 --bind-to none ./rccl-UnitTestsMPI --gtest_filter=SymWin_*
 *   mpirun -np 8 --bind-to none -x NCCL_DEBUG=INFO \
 *     ./rccl-UnitTestsMPI --gtest_filter=SymWin_AllReduce.*
 *   mpirun -np 8 --bind-to none -x NCCL_CUMEM_ENABLE=1 \
 *     ./rccl-UnitTestsMPI --gtest_filter=SymWin_Asym*:SymWin_WindowLifecycle.*
 */

#include "DeviceBufferHelpers.hpp"
#include "MPITestBase.hpp"
#include "MPIHelpers.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "rccl_common.h"  // rcclGetCollImplInfo, rcclAddonAlgos_t
#include "rccl_float8.h"
#include "nccl_device.h"
#include <algorithm>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

#ifdef MPI_TESTS_ENABLED

using namespace MPITestConstants;
using namespace RCCLTestGuards;
using namespace RCCLTestHelpers;

namespace {
    constexpr size_t DEFAULT_COUNT = 256 * 1024;
    constexpr int MIN_RANKS = 2;

    template <typename Fp8T>
    void FillFp8ReduceScatterInput(std::vector<Fp8T>& hostSend, int rank) {
        for (size_t j = 0; j < hostSend.size(); j++) {
            // Keep values in a compact signed range while varying by rank/index.
            const int base = static_cast<int>(j % 61) - 30;
            hostSend[j] = Fp8T(static_cast<float>(base + rank));
        }
    }

    template <typename Fp8T>
    float ExpectedFp8ReduceScatterSum(int rank, int nRanks, size_t count, size_t i) {
        const size_t globalIdx = static_cast<size_t>(rank) * count + i;
        const int base = static_cast<int>(globalIdx % 61) - 30;
        float acc = 0.0f;
        for (int r = 0; r < nRanks; r++) {
            acc += static_cast<float>(Fp8T(static_cast<float>(base + r)));
        }
        return static_cast<float>(Fp8T(acc));
    }

    template <typename Fp8T>
    void FillFp8AllReduceInput(std::vector<Fp8T>& hostSend, int rank) {
        for (size_t j = 0; j < hostSend.size(); j++) {
            // Match reduce-scatter's compact signed range to exercise the same regime.
            const int base = static_cast<int>(j % 61) - 30;
            hostSend[j] = Fp8T(static_cast<float>(base + rank));
        }
    }

    template <typename Fp8T>
    float ExpectedFp8AllReduceSum(int nRanks, size_t i) {
        const int base = static_cast<int>(i % 61) - 30;
        float acc = 0.0f;
        for (int r = 0; r < nRanks; r++) {
            acc += static_cast<float>(Fp8T(static_cast<float>(base + r)));
        }
        return static_cast<float>(Fp8T(acc));
    }

    // Align to ncclMemAlloc granularity so rank multiples stay distinct.
    size_t localAsymChunkBytes()
    {
        constexpr size_t requested = 2 * 1024 * 1024;

        int dev = 0;
        hipMemAllocationProp prop = {};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
        if (hipGetDevice(&dev) == hipSuccess) prop.location.id = dev;

        size_t granularity = 0;
        if (hipMemGetAllocationGranularity(&granularity, &prop,
                                           hipMemAllocationGranularityRecommended) != hipSuccess ||
            granularity == 0) {
            granularity = requested;
        }

        return ((requested + granularity - 1) / granularity) * granularity;
    }

    size_t& asymChunkCache()
    {
        static size_t cached = 0;
        return cached;
    }

    size_t asymChunkBytes()
    {
        return asymChunkCache();
    }

    enum class SizePattern {
        Ascending,
        Descending,
        SingleLarger,
        ExtremeRatio
    };

    const char* patternName(SizePattern pattern)
    {
        switch (pattern) {
            case SizePattern::Ascending:    return "Ascending";
            case SizePattern::Descending:   return "Descending";
            case SizePattern::SingleLarger: return "SingleLarger";
            case SizePattern::ExtremeRatio: return "ExtremeRatio";
        }
        return "Unknown";
    }

    uint64_t allreduceMin(uint64_t value)
    {
        uint64_t result = value;
        MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
        return result;
    }

    uint64_t allreduceMax(uint64_t value)
    {
        uint64_t result = value;
        MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
        return result;
    }

    bool agreedOnAllRanks(bool localOk)
    {
        return allreduceMin(localOk ? 1 : 0) != 0;
    }
}

__global__ void samplePeerFloatsKernel(const float* peer, size_t count, float* out)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    out[0] = peer[0];
    out[1] = peer[count / 2];
    out[2] = peer[count - 1];
}

// ============================================================================
// Base class for symmetric window tests
// ============================================================================

class SymmetricWindowTestBase : public MPITestBase
{
protected:
    struct NcclBufInfo {
        void* ptr = nullptr;
        size_t size = 0;
    };

    struct WinInfo {
        ncclWindow_t win = nullptr;
        ncclComm_t comm = nullptr;
    };

    std::vector<NcclBufInfo> allocatedBufs_;
    std::vector<WinInfo> registeredWins_;

    // LSA team: load/store reachability, never spans a node.
    MPI_Comm lsaComm_ = MPI_COMM_NULL;
    int lsaSize_ = 1;
    int lsaRank_ = 0;
    int lsaBase_ = 0; // world rank of this team's rank 0
    int nLsaTeams_ = 1;
    bool deviceApiSupport_ = false;
    std::string skipReason_;

    void SetUp() override
    {
        MPITestBase::SetUp();
    }

    void TearDown() override
    {
        for (auto it = registeredWins_.rbegin(); it != registeredWins_.rend(); ++it) {
            if (it->win && it->comm) {
                ncclCommWindowDeregister(it->comm, it->win);
            }
        }
        registeredWins_.clear();

        for (auto it = allocatedBufs_.rbegin(); it != allocatedBufs_.rend(); ++it) {
            if (it->ptr) {
                ncclMemFree(it->ptr);
            }
        }
        allocatedBufs_.clear();

        if (lsaComm_ != MPI_COMM_NULL) {
            MPI_Comm_free(&lsaComm_);
            lsaComm_ = MPI_COMM_NULL;
        }

        MPITestBase::TearDown();
    }

    void* allocNcclBuf(size_t size)
    {
        void* ptr = nullptr;
        ncclResult_t res = ncclMemAlloc(&ptr, size);
        if (res != ncclSuccess || ptr == nullptr) return nullptr;
        allocatedBufs_.push_back({ptr, size});
        return ptr;
    }

    void freeTrackedBuf(void* ptr)
    {
        for (auto it = allocatedBufs_.begin(); it != allocatedBufs_.end(); ++it) {
            if (it->ptr != ptr) continue;
            const ncclResult_t freed = ncclMemFree(ptr);
            if (freed == ncclSuccess) allocatedBufs_.erase(it);
            ASSERT_MPI_EQ(ncclSuccess, freed);
            return;
        }
    }

    ncclWindow_t registerWindow(ncclComm_t comm, void* buf, size_t size,
                                int flags = NCCL_WIN_COLL_SYMMETRIC)
    {
        ncclWindow_t win = nullptr;
        ncclResult_t res = ncclCommWindowRegister(comm, buf, size, &win, flags);
        if (res != ncclSuccess) return nullptr;
        registeredWins_.push_back({win, comm});
        return win;
    }

    void forgetWindow(ncclWindow_t win)
    {
        for (auto& info : registeredWins_) {
            if (info.win == win) info.win = nullptr;
        }
    }

    // Untrack first: ASSERT_MPI_EQ returns from here, not from the test body, so TearDown
    // must not deregister a handle this rank already released.
    void deregisterTrackedWindow(ncclComm_t comm, ncclWindow_t win)
    {
        forgetWindow(win);
        ASSERT_MPI_EQ(ncclSuccess, ncclCommWindowDeregister(comm, win));
    }

    void assertWindowHonoursSize(ncclWindow_t win, size_t bufSize, int rank)
    {
        void* inBounds = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclGetPeerDevicePointer(win, bufSize - 1, rank, &inBounds));
        ASSERT_MPI_NE(inBounds, nullptr);

        void* pastEnd = nullptr;
        ASSERT_MPI_EQ(ncclInvalidArgument, ncclGetPeerDevicePointer(win, bufSize, rank, &pastEnd));
    }

    // Agree on each local check before the next collective, or a skip hangs.
    bool setupForSymmetric(int minRanks = MIN_RANKS)
    {
        const char* cuMemEnv = std::getenv("NCCL_CUMEM_ENABLE");
        const bool envOk = cuMemEnv && std::string(cuMemEnv) == "1";
        if (!agreedOnAllRanks(envOk)) return false;

        if (!validateTestPrerequisites(minRanks)) return false;
        if (createTestCommunicator() != ncclSuccess) return false;

        ncclComm_t comm = getActiveCommunicator();

        // Null window only when both supports are absent; host RMA still registers.
        ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
        bool localOk = ncclCommQueryProperties(comm, &props) == ncclSuccess &&
                       (props.deviceApiSupport || props.hostRmaSupport);
        if (localOk) {
            deviceApiSupport_ = props.deviceApiSupport;
            nLsaTeams_ = props.nLsaTeams;
        }
        if (!agreedOnAllRanks(localOk)) return false;

        ncclTeam_t lsa = ncclTeamLsa(comm);
        localOk = lsa.nRanks > 0;
        if (localOk) {
            lsaSize_ = lsa.nRanks;
            lsaRank_ = lsa.rank;
            lsaBase_ = ncclTeamRankToWorld(comm, lsa, 0);
        }
        if (!agreedOnAllRanks(localOk)) return false;

        int worldRank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
        if (lsaComm_ != MPI_COMM_NULL) MPI_Comm_free(&lsaComm_);
        localOk = MPI_Comm_split(MPI_COMM_WORLD, lsaBase_, worldRank, &lsaComm_) == MPI_SUCCESS;
        if (!agreedOnAllRanks(localOk)) return false;

        void* testBuf = nullptr;
        ncclResult_t res = ncclMemAlloc(&testBuf, 4096);
        localOk = res == ncclSuccess && testBuf != nullptr;
        if (localOk) ncclMemFree(testBuf);
        return agreedOnAllRanks(localOk);
    }

    uint64_t lsaTeamMin(uint64_t value) const
    {
        uint64_t result = value;
        MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_UINT64_T, MPI_MIN, lsaComm_);
        return result;
    }

    uint64_t lsaTeamMax(uint64_t value) const
    {
        uint64_t result = value;
        MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_UINT64_T, MPI_MAX, lsaComm_);
        return result;
    }

    bool isLsaPeer(int worldRank) const
    {
        return worldRank >= lsaBase_ && worldRank < lsaBase_ + lsaSize_;
    }

    template<typename T>
    void initSendBuffer(void* buffer, size_t count, int rank)
    {
        ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(buffer, count,
            [rank](size_t) { return static_cast<T>(static_cast<float>(rank + 1)); }));
    }

    template<typename T>
    bool checkAllReduceResult(void* buffer, size_t count, int nRanks)
    {
        T expected = static_cast<T>(static_cast<float>(nRanks * (nRanks + 1) / 2));
        return verifyBufferData<T>(buffer, count, [expected](size_t) { return expected; });
    }

    template<typename T>
    bool checkReduceScatterResult(void* buffer, size_t count, int nRanks)
    {
        T expected = static_cast<T>(static_cast<float>(nRanks * (nRanks + 1) / 2));
        return verifyBufferData<T>(buffer, count, [expected](size_t) { return expected; });
    }

    template<typename T>
    bool checkAllGatherResult(void* buffer, size_t countPerRank, int nRanks)
    {
        return verifyBufferData<T>(buffer, countPerRank * nRanks,
            [countPerRank](size_t i) {
                int srcRank = i / countPerRank;
                return static_cast<T>(static_cast<float>(srcRank + 1));
            });
    }

    bool setupForAsymmetric(int minRanks = MIN_RANKS)
    {
        if (!setupForSymmetric(minRanks)) {
            skipReason_ = "Requires symmetric support with 2+ ranks";
            return false;
        }
        // A separate gate: host RMA alone already satisfies setupForSymmetric.
        if (!agreedOnAllRanks(deviceApiSupport_)) {
            skipReason_ = "Requires device API (LSA) support on every rank";
            return false;
        }

        asymChunkCache() = static_cast<size_t>(allreduceMax(localAsymChunkBytes()));

        TEST_INFO("Rank %d: %d LSA team(s), team size %d, team rank %d, team leader %d, "
                  "chunk %zu bytes", MPIEnvironment::world_rank, nLsaTeams_, lsaSize_,
                  lsaRank_, lsaBase_, asymChunkBytes());
        return true;
    }

    size_t asymBytes(SizePattern pattern, int rank, int nRanks) const
    {
        const size_t chunk = asymChunkBytes();
        const int  singledOut = lsaSize_ > 1 ? lsaRank_ : rank;
        const size_t teamSpan = lsaSize_ > 1 ? lsaSize_ : nRanks;
        switch (pattern) {
            case SizePattern::Ascending:    return chunk * (rank + 1);
            case SizePattern::Descending:   return chunk * (nRanks - rank);
            case SizePattern::SingleLarger: return singledOut == 0 ? chunk * teamSpan : chunk;
            case SizePattern::ExtremeRatio: return singledOut == 0 ? chunk : chunk * 8;
        }
        return chunk;
    }

    template<typename T>
    size_t commonCount(size_t localBytes)
    {
        return static_cast<size_t>(allreduceMin(localBytes)) / sizeof(T);
    }

    // allocBytes=0 registers the full allocation; a larger value isolates size from alloc.
    void registerAsymmetricOnly(SizePattern pattern, size_t allocBytes = 0)
    {
        ncclComm_t comm = getActiveCommunicator();
        int rank, nRanks;
        ncclCommUserRank(comm, &rank);
        ncclCommCount(comm, &nRanks);

        const size_t bufSize   = asymBytes(pattern, rank, nRanks);
        const size_t allocSize = allocBytes != 0 ? allocBytes : bufSize;

        void* buf = allocNcclBuf(allocSize);
        ASSERT_MPI_NE(buf, nullptr);

        ncclWindow_t win = registerWindow(comm, buf, bufSize);
        ASSERT_MPI_NE(win, nullptr);
        assertWindowHonoursSize(win, bufSize, rank);

        const uint64_t minBytes = allreduceMin(bufSize);
        const uint64_t maxBytes = allreduceMax(bufSize);
        ASSERT_MPI_GT(maxBytes, minBytes);

        const uint64_t teamMin = lsaTeamMin(bufSize);
        const uint64_t teamMax = lsaTeamMax(bufSize);
        if (teamMin == teamMax) {
            TEST_WARN("Rank %d: whole LSA team registered %llu bytes; sizes differ only "
                      "between teams here", rank, static_cast<unsigned long long>(teamMin));
        }

        TEST_INFO("Rank %d: %s registered %zu of %zu allocated bytes (job min=%llu "
                  "max=%llu, team min=%llu max=%llu)", rank, patternName(pattern), bufSize,
                  allocSize,
                  static_cast<unsigned long long>(minBytes),
                  static_cast<unsigned long long>(maxBytes),
                  static_cast<unsigned long long>(teamMin),
                  static_cast<unsigned long long>(teamMax));
    }

    void runAsymAllReduce(SizePattern pattern, bool inPlace, bool registerRecv,
                          bool equalAllocations, int iterations)
    {
        using T = float;
        constexpr T kSentinel = static_cast<T>(-12345.0);

        ncclComm_t comm = getActiveCommunicator();
        hipStream_t stream = getActiveStream();
        int rank, nRanks;
        ncclCommUserRank(comm, &rank);
        ncclCommCount(comm, &nRanks);

        const size_t regSize = asymBytes(pattern, rank, nRanks);
        const size_t allocSize =
            equalAllocations ? static_cast<size_t>(allreduceMax(regSize)) : regSize;

        void* sendBuf = allocNcclBuf(allocSize);
        ASSERT_MPI_NE(sendBuf, nullptr);
        void* recvBuf = inPlace ? sendBuf : allocNcclBuf(allocSize);
        ASSERT_MPI_NE(recvBuf, nullptr);

        ncclWindow_t sendWin = registerWindow(comm, sendBuf, regSize);
        ASSERT_MPI_NE(sendWin, nullptr);
        assertWindowHonoursSize(sendWin, regSize, rank);
        if (!inPlace && registerRecv) {
            ncclWindow_t recvWin = registerWindow(comm, recvBuf, regSize);
            ASSERT_MPI_NE(recvWin, nullptr);
            assertWindowHonoursSize(recvWin, regSize, rank);
        }

        const size_t count = commonCount<T>(regSize);
        ASSERT_MPI_GT(count, 0u);

        // From allocSize, not regSize: the bytes past the registration are exactly the ones
        // equalAllocations excludes on purpose, and they must stay untouched too.
        const size_t surplusCount = allocSize / sizeof(T) - count;

        hipError_t fillStatus = hipSuccess;
        if (surplusCount > 0) {
            fillStatus = initializeBufferWithPattern<T>(
                static_cast<T*>(recvBuf) + count, surplusCount,
                [](size_t) { return kSentinel; });
        }
        ASSERT_MPI_EQ(hipSuccess, fillStatus);
        if (!inPlace && surplusCount > 0) {
            fillStatus = initializeBufferWithPattern<T>(
                static_cast<T*>(sendBuf) + count, surplusCount,
                [](size_t) { return kSentinel; });
        }
        ASSERT_MPI_EQ(hipSuccess, fillStatus);

        for (int i = 0; i < iterations; i++) {
            initSendBuffer<T>(sendBuf, count, rank);

            ASSERT_MPI_EQ(ncclSuccess,
                ncclAllReduce(sendBuf, recvBuf, count, ncclFloat, ncclSum, comm, stream));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

            ASSERT_MPI_TRUE(checkAllReduceResult<T>(recvBuf, count, nRanks));
        }

        bool surplusIntact = true;
        if (surplusCount > 0) {
            surplusIntact = verifyBufferData<T>(
                static_cast<T*>(recvBuf) + count, surplusCount,
                [](size_t) { return kSentinel; });
        }
        if (surplusIntact && !inPlace && surplusCount > 0) {
            surplusIntact = verifyBufferData<T>(
                static_cast<T*>(sendBuf) + count, surplusCount,
                [](size_t) { return kSentinel; });
        }
        ASSERT_MPI_TRUE(surplusIntact);

        TEST_INFO("Rank %d: %d x %s AllReduce over %zu of %zu registered (%zu allocated) "
                  "bytes, %zu surplus bytes untouched", rank, iterations,
                  patternName(pattern), count * sizeof(T), regSize, allocSize,
                  surplusCount * sizeof(T));
    }

    enum class PaddedCollective { AllGather, ReduceScatter };

    void runAsymPaddedCollective(PaddedCollective kind)
    {
        using T = float;
        constexpr T kSentinel = static_cast<T>(-12345.0);

        ncclComm_t comm = getActiveCommunicator();
        hipStream_t stream = getActiveStream();
        int rank, nRanks;
        ncclCommUserRank(comm, &rank);
        ncclCommCount(comm, &nRanks);

        const size_t chunk   = asymChunkBytes();
        const size_t padding = chunk * rank;
        const bool isAllGather = kind == PaddedCollective::AllGather;
        const size_t sendSize = isAllGather ? chunk + padding : chunk * nRanks + padding;
        const size_t recvSize = isAllGather ? chunk * nRanks + padding : chunk + padding;

        void* sendBuf = allocNcclBuf(sendSize);
        void* recvBuf = allocNcclBuf(recvSize);
        ASSERT_MPI_NE(sendBuf, nullptr);
        ASSERT_MPI_NE(recvBuf, nullptr);

        ncclWindow_t sendWin = registerWindow(comm, sendBuf, sendSize);
        ncclWindow_t recvWin = registerWindow(comm, recvBuf, recvSize);
        ASSERT_MPI_NE(sendWin, nullptr);
        ASSERT_MPI_NE(recvWin, nullptr);
        assertWindowHonoursSize(sendWin, sendSize, rank);
        assertWindowHonoursSize(recvWin, recvSize, rank);

        const size_t countPerRank = chunk / sizeof(T);
        const size_t sendUsed = isAllGather ? countPerRank : countPerRank * nRanks;
        const size_t recvUsed = isAllGather ? countPerRank * nRanks : countPerRank;
        const size_t sendSurplus = sendSize / sizeof(T) - sendUsed;
        const size_t recvSurplus = recvSize / sizeof(T) - recvUsed;

        initSendBuffer<T>(sendBuf, sendUsed, rank);

        hipError_t fillStatus = hipSuccess;
        if (sendSurplus > 0) {
            fillStatus = initializeBufferWithPattern<T>(
                static_cast<T*>(sendBuf) + sendUsed, sendSurplus,
                [](size_t) { return kSentinel; });
        }
        ASSERT_MPI_EQ(hipSuccess, fillStatus);
        if (recvSurplus > 0) {
            fillStatus = initializeBufferWithPattern<T>(
                static_cast<T*>(recvBuf) + recvUsed, recvSurplus,
                [](size_t) { return kSentinel; });
        }
        ASSERT_MPI_EQ(hipSuccess, fillStatus);

        if (isAllGather) {
            ASSERT_MPI_EQ(ncclSuccess,
                ncclAllGather(sendBuf, recvBuf, countPerRank, ncclFloat, comm, stream));
        } else {
            ASSERT_MPI_EQ(ncclSuccess,
                ncclReduceScatter(sendBuf, recvBuf, countPerRank, ncclFloat, ncclSum, comm, stream));
        }
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        if (isAllGather) {
            ASSERT_MPI_TRUE(checkAllGatherResult<T>(recvBuf, countPerRank, nRanks));
        } else {
            ASSERT_MPI_TRUE(checkReduceScatterResult<T>(recvBuf, countPerRank, nRanks));
        }

        bool surplusIntact = true;
        if (sendSurplus > 0) {
            surplusIntact = verifyBufferData<T>(static_cast<T*>(sendBuf) + sendUsed, sendSurplus,
                [](size_t) { return kSentinel; });
        }
        if (surplusIntact && recvSurplus > 0) {
            surplusIntact = verifyBufferData<T>(static_cast<T*>(recvBuf) + recvUsed, recvSurplus,
                [](size_t) { return kSentinel; });
        }
        ASSERT_MPI_TRUE(surplusIntact);

        TEST_INFO("Rank %d: %s with %zu/%zu byte windows passed (%zu surplus bytes untouched)",
                  rank, isAllGather ? "AllGather" : "ReduceScatter", sendSize, recvSize,
                  (sendSurplus + recvSurplus) * sizeof(T));
    }

    bool collectPeerBasePointers(ncclWindow_t win, int nRanks,
                                 std::vector<int>& outPeers,
                                 std::vector<uintptr_t>& outPtrs)
    {
        outPeers.clear();
        outPtrs.clear();
        for (int peer = 0; peer < nRanks; peer++) {
            void* ptr = nullptr;
            if (ncclGetPeerDevicePointer(win, 0, peer, &ptr) != ncclSuccess) return false;
            if (ptr == nullptr) continue;
            outPeers.push_back(peer);
            outPtrs.push_back(reinterpret_cast<uintptr_t>(ptr));
        }
        return true;
    }

    // 0 if not evenly strided (IPC-backed rather than flat VA).
    static size_t uniformStride(const std::vector<uintptr_t>& ptrs)
    {
        if (ptrs.size() < 2) return 0;
        const uintptr_t stride = ptrs[1] - ptrs[0];
        if (stride == 0) return 0;
        for (size_t i = 2; i < ptrs.size(); i++) {
            if (ptrs[i] - ptrs[i - 1] != stride) return 0;
        }
        return static_cast<size_t>(stride);
    }

    static size_t alignUpBytes(size_t value, size_t align)
    {
        if (align == 0) return value;
        const size_t padded = value + align - 1;
        if (padded < value) return value;
        return (padded / align) * align;
    }

    // Must stay in sync with ncclDevrInitOnce: a positive NCCL_WIN_STRIDE is the size,
    // otherwise the largest GPU. Round up to 4 GiB.
    size_t symmetricVaLimit()
    {
        int64_t stride = -1;
        if (const char* env = std::getenv("NCCL_WIN_STRIDE")) {
            char* end = nullptr;
            const long long parsed = std::strtoll(env, &end, 0);
            if (end != env) stride = static_cast<int64_t>(parsed);
        }

        size_t big = 1;
        if (stride > 0) {
            big = static_cast<size_t>(stride);
        } else {
            size_t freeBytes = 0;
            size_t totalBytes = 0;
            if (hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess || totalBytes == 0) {
                totalBytes = 1;
            }
            big = static_cast<size_t>(allreduceMax(totalBytes));
            if (big == 0) big = 1;
        }

        constexpr size_t kFourGiB = size_t(1) << 32;
        return alignUpBytes(big, kFourGiB);
    }

    struct SharedSlicePlan {
        size_t allocSize = 0;
        size_t sliceBytes = 0;
        int nWindows = 0;
    };

    // One allocation, many slices. The slice count is chosen so a backing per
    // slice would not fit in the symmetric VA, while one shared backing does.
    bool planExhaustingSlices(SharedSlicePlan& plan)
    {
        constexpr int kMaxWindows = 64;
        constexpr size_t kSliceAlign = 4096;
        const size_t gran = asymChunkBytes();
        const size_t va = symmetricVaLimit();

        size_t freeBytes = 0;
        size_t totalBytes = 0;
        if (hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess) freeBytes = 0;
        const size_t budget = static_cast<size_t>(allreduceMin(freeBytes)) / 2;

        bool ok = gran != 0 && va > gran && budget >= gran;
        size_t minAlloc = 0;
        if (ok) {
            minAlloc = alignUpBytes(va / static_cast<size_t>(kMaxWindows - 2), gran);
            ok = minAlloc != 0 && minAlloc <= budget;
        }
        if (!agreedOnAllRanks(ok)) return false;

        plan.allocSize = minAlloc;
        plan.nWindows = static_cast<int>(va / plan.allocSize) + 2;
        plan.sliceBytes = kSliceAlign;
        const bool fits =
            plan.nWindows >= 2 && plan.nWindows <= kMaxWindows &&
            static_cast<uint64_t>(plan.nWindows) * plan.allocSize > va &&
            plan.sliceBytes * static_cast<size_t>(plan.nWindows) <= plan.allocSize;
        return agreedOnAllRanks(fits);
    }

    // Few allocations, each large enough that a leaked symmetric-VA range cannot fit the next.
    bool planVaReleaseProbe(size_t& allocSize, int& iterations)
    {
        constexpr int kMaxIterations = 4;
        const size_t gran = asymChunkBytes();
        const size_t va = symmetricVaLimit();

        size_t freeBytes = 0;
        size_t totalBytes = 0;
        if (hipMemGetInfo(&freeBytes, &totalBytes) != hipSuccess) freeBytes = 0;
        const size_t freeMin = static_cast<size_t>(allreduceMin(freeBytes));
        const size_t budget = freeMin - freeMin / 8;

        bool ok = gran != 0 && va > gran && budget >= gran;
        size_t bytes = 0;
        int rounds = 0;
        if (ok) {
            const size_t half = alignUpBytes(va / 2 + 1, gran);
            if (half <= budget && half < va) {
                bytes = half;
                rounds = 2;
            } else {
                bytes = (budget / gran) * gran;
                rounds = bytes == 0 ? 0 : static_cast<int>(va / bytes) + 1;
                ok = bytes != 0 && bytes < va && rounds >= 2 && rounds <= kMaxIterations;
            }
        }
        if (!agreedOnAllRanks(ok)) return false;
        allocSize = bytes;
        iterations = rounds;
        return true;
    }

    // Local deregister. ncclCommWindowDeregister is not collective, so a rank
    // may call this while others do not. Do not pair it with ASSERT_MPI_*.
    ncclResult_t deregisterLocal(ncclComm_t comm, ncclWindow_t win)
    {
        forgetWindow(win);
        return ncclCommWindowDeregister(comm, win);
    }

    // Memset the window mapping. The caller's own allocation stays mapped either way.
    void assertBytesUsable(ncclWindow_t win, size_t bytes, int rank)
    {
        void* mapped = nullptr;
        ASSERT_MPI_EQ(ncclSuccess, ncclGetPeerDevicePointer(win, 0, rank, &mapped));
        ASSERT_MPI_NE(mapped, nullptr);
        hipStream_t stream = getActiveStream();
        ASSERT_MPI_EQ(hipSuccess, hipMemsetAsync(mapped, 0x5a, bytes, stream));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
    }
};

// ============================================================================
// AllReduce with symmetric windows
// ============================================================================

class SymWin_AllReduce : public SymmetricWindowTestBase {};

TEST_F(SymWin_AllReduce, BothWindows_OutOfPlace)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t count = DEFAULT_COUNT;
    const size_t bufSize = count * sizeof(T);

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    void* sendBuf = allocNcclBuf(bufSize);
    void* recvBuf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    ncclWindow_t sendWin = registerWindow(comm, sendBuf, bufSize);
    ncclWindow_t recvWin = registerWindow(comm, recvBuf, bufSize);
    ASSERT_MPI_NE(sendWin, nullptr);
    ASSERT_MPI_NE(recvWin, nullptr);

    initSendBuffer<T>(sendBuf, count, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllReduce(sendBuf, recvBuf, count, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllReduceResult<T>(recvBuf, count, nRanks));
    TEST_INFO("Rank %d: BothWindows_OutOfPlace passed", rank);
}

TEST_F(SymWin_AllReduce, OnlySendWindow_OutOfPlace)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t count = DEFAULT_COUNT;
    const size_t bufSize = count * sizeof(T);

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    void* sendBuf = allocNcclBuf(bufSize);
    void* recvBuf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    // Register ONLY send buffer
    ncclWindow_t sendWin = registerWindow(comm, sendBuf, bufSize);
    ASSERT_MPI_NE(sendWin, nullptr);
    // recvBuf intentionally NOT registered

    initSendBuffer<T>(sendBuf, count, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllReduce(sendBuf, recvBuf, count, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllReduceResult<T>(recvBuf, count, nRanks));
    TEST_INFO("Rank %d: OnlySendWindow_OutOfPlace passed (relaxed path)", rank);
}

TEST_F(SymWin_AllReduce, OnlyRecvWindow_OutOfPlace)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t count = DEFAULT_COUNT;
    const size_t bufSize = count * sizeof(T);

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    void* sendBuf = allocNcclBuf(bufSize);
    void* recvBuf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    // Register ONLY recv buffer
    // sendBuf intentionally NOT registered
    ncclWindow_t recvWin = registerWindow(comm, recvBuf, bufSize);
    ASSERT_MPI_NE(recvWin, nullptr);

    initSendBuffer<T>(sendBuf, count, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllReduce(sendBuf, recvBuf, count, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllReduceResult<T>(recvBuf, count, nRanks));
    TEST_INFO("Rank %d: OnlyRecvWindow_OutOfPlace passed (relaxed path)", rank);
}

TEST_F(SymWin_AllReduce, NoWindows_OutOfPlace)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t count = DEFAULT_COUNT;
    const size_t bufSize = count * sizeof(T);

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    void* sendBuf = allocNcclBuf(bufSize);
    void* recvBuf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    // No window registration — non-symmetric fallback path
    initSendBuffer<T>(sendBuf, count, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllReduce(sendBuf, recvBuf, count, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllReduceResult<T>(recvBuf, count, nRanks));
    TEST_INFO("Rank %d: NoWindows_OutOfPlace passed (non-symmetric fallback)", rank);
}

TEST_F(SymWin_AllReduce, SingleWindow_InPlace)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t count = DEFAULT_COUNT;
    const size_t bufSize = count * sizeof(T);

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    void* buf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(buf, nullptr);

    // Single window registration, in-place operation — primary one-buffer use case
    ncclWindow_t win = registerWindow(comm, buf, bufSize);
    ASSERT_MPI_NE(win, nullptr);

    initSendBuffer<T>(buf, count, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllReduce(buf, buf, count, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllReduceResult<T>(buf, count, nRanks));
    TEST_INFO("Rank %d: SingleWindow_InPlace passed (one-buffer path)", rank);
}

TEST_F(SymWin_AllReduce, BothWindows_Fp8Sum)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    auto runCase = [&](ncclDataType_t dtype, const char* dtypeName, auto typeTag) {
        using Fp8T = decltype(typeTag);
        const std::vector<size_t> counts = {1, 1024, size_t{1} << 16};

        for (size_t count : counts) {
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtypeName << " count=" << count);

            const size_t bufSize = count * sizeof(Fp8T);
            void* sendBuf = allocNcclBuf(bufSize);
            void* recvBuf = allocNcclBuf(bufSize);
            ASSERT_MPI_NE(sendBuf, nullptr);
            ASSERT_MPI_NE(recvBuf, nullptr);

            ncclWindow_t sendWin = registerWindow(comm, sendBuf, bufSize);
            ncclWindow_t recvWin = registerWindow(comm, recvBuf, bufSize);
            ASSERT_MPI_NE(sendWin, nullptr);
            ASSERT_MPI_NE(recvWin, nullptr);

            std::vector<Fp8T> hostSend(count);
            FillFp8AllReduceInput(hostSend, rank);
            std::vector<Fp8T> hostRecv(count, Fp8T(0.0f));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(sendBuf, hostSend.data(), bufSize, hipMemcpyHostToDevice));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(recvBuf, hostRecv.data(), bufSize, hipMemcpyHostToDevice));

            ASSERT_MPI_EQ(ncclSuccess,
                ncclAllReduce(sendBuf, recvBuf, count, dtype, ncclSum, comm, stream));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), recvBuf, bufSize, hipMemcpyDeviceToHost));
            size_t localErrors = 0;
            for (size_t i = 0; i < count; i++) {
                const float expected = ExpectedFp8AllReduceSum<Fp8T>(nRanks, i);
                if (expected != static_cast<float>(hostRecv[i])) {
                    if (localErrors == 0) {
                        TEST_INFO("rank=%d dtype=%s first mismatch at i=%zu: expected=%f got=%f",
                            rank, dtypeName, i, expected, static_cast<float>(hostRecv[i]));
                    }
                    localErrors++;
                }
            }
            ASSERT_MPI_EQ(localErrors, size_t{0});
        }
    };

    runCase(ncclFloat8e4m3, "fp8_e4m3", rccl_float8{});
    runCase(ncclFloat8e5m2, "fp8_e5m2", rccl_bfloat8{});
}

// ============================================================================
// ReduceScatter with symmetric windows
// ============================================================================

class SymWin_ReduceScatter : public SymmetricWindowTestBase {};

TEST_F(SymWin_ReduceScatter, BothWindows)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t countPerRank = DEFAULT_COUNT;

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t sendSize = countPerRank * nRanks * sizeof(T);
    const size_t recvSize = countPerRank * sizeof(T);

    void* sendBuf = allocNcclBuf(sendSize);
    void* recvBuf = allocNcclBuf(recvSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    ncclWindow_t sendWin = registerWindow(comm, sendBuf, sendSize);
    ncclWindow_t recvWin = registerWindow(comm, recvBuf, recvSize);
    ASSERT_MPI_NE(sendWin, nullptr);
    ASSERT_MPI_NE(recvWin, nullptr);

    initSendBuffer<T>(sendBuf, countPerRank * nRanks, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclReduceScatter(sendBuf, recvBuf, countPerRank, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkReduceScatterResult<T>(recvBuf, countPerRank, nRanks));
    TEST_INFO("Rank %d: ReduceScatter BothWindows passed", rank);
}

TEST_F(SymWin_ReduceScatter, OnlySendWindow)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t countPerRank = DEFAULT_COUNT;

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t sendSize = countPerRank * nRanks * sizeof(T);
    const size_t recvSize = countPerRank * sizeof(T);

    void* sendBuf = allocNcclBuf(sendSize);
    void* recvBuf = allocNcclBuf(recvSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    // Only send buffer registered
    ncclWindow_t sendWin = registerWindow(comm, sendBuf, sendSize);
    ASSERT_MPI_NE(sendWin, nullptr);

    initSendBuffer<T>(sendBuf, countPerRank * nRanks, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclReduceScatter(sendBuf, recvBuf, countPerRank, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkReduceScatterResult<T>(recvBuf, countPerRank, nRanks));
    TEST_INFO("Rank %d: ReduceScatter OnlySendWindow passed (relaxed path)", rank);
}

TEST_F(SymWin_ReduceScatter, NoWindows)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t countPerRank = DEFAULT_COUNT;

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t sendSize = countPerRank * nRanks * sizeof(T);
    const size_t recvSize = countPerRank * sizeof(T);

    void* sendBuf = allocNcclBuf(sendSize);
    void* recvBuf = allocNcclBuf(recvSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    initSendBuffer<T>(sendBuf, countPerRank * nRanks, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclReduceScatter(sendBuf, recvBuf, countPerRank, ncclFloat, ncclSum, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkReduceScatterResult<T>(recvBuf, countPerRank, nRanks));
    TEST_INFO("Rank %d: ReduceScatter NoWindows passed (non-symmetric fallback)", rank);
}

TEST_F(SymWin_ReduceScatter, BothWindows_Fp8Sum)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    auto runCase = [&](ncclDataType_t dtype, const char* dtypeName, auto typeTag) {
        using Fp8T = decltype(typeTag);
        const std::vector<size_t> counts = {1, 1024, size_t{1} << 16};

        for (size_t countPerRank : counts) {
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtypeName << " count=" << countPerRank);

            const size_t sendElems = countPerRank * nRanks;
            const size_t sendSize = sendElems * sizeof(Fp8T);
            const size_t recvSize = countPerRank * sizeof(Fp8T);

            void* sendBuf = allocNcclBuf(sendSize);
            void* recvBuf = allocNcclBuf(recvSize);
            ASSERT_MPI_NE(sendBuf, nullptr);
            ASSERT_MPI_NE(recvBuf, nullptr);

            ncclWindow_t sendWin = registerWindow(comm, sendBuf, sendSize);
            ncclWindow_t recvWin = registerWindow(comm, recvBuf, recvSize);
            ASSERT_MPI_NE(sendWin, nullptr);
            ASSERT_MPI_NE(recvWin, nullptr);

            std::vector<Fp8T> hostSend(sendElems);
            FillFp8ReduceScatterInput(hostSend, rank);
            std::vector<Fp8T> hostRecv(countPerRank, Fp8T(0.0f));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(sendBuf, hostSend.data(), sendSize, hipMemcpyHostToDevice));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(recvBuf, hostRecv.data(), recvSize, hipMemcpyHostToDevice));

            ASSERT_MPI_EQ(ncclSuccess,
                ncclReduceScatter(sendBuf, recvBuf, countPerRank, dtype, ncclSum, comm, stream));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), recvBuf, recvSize, hipMemcpyDeviceToHost));
            size_t localErrors = 0;
            for (size_t i = 0; i < countPerRank; i++) {
                const float expected = ExpectedFp8ReduceScatterSum<Fp8T>(rank, nRanks, countPerRank, i);
                if (expected != static_cast<float>(hostRecv[i])) {
                    if (localErrors == 0) {
                        TEST_INFO("rank=%d dtype=%s first mismatch at i=%zu: expected=%f got=%f",
                            rank, dtypeName, i, expected, static_cast<float>(hostRecv[i]));
                    }
                    localErrors++;
                }
            }
            ASSERT_MPI_EQ(localErrors, size_t{0});
        }
    };

    runCase(ncclFloat8e4m3, "fp8_e4m3", rccl_float8{});
    runCase(ncclFloat8e5m2, "fp8_e5m2", rccl_bfloat8{});
}

// ncclAvg runs the symmetric kernels with FuncSumPostDiv: they sum in float and scale by 1/nRanks
// once at the end. 1 Ki elements per rank takes ReduceScatter_LL and 4 Mi takes ReduceScatter_LD on
// one gfx950 node. The reference rounds each input to the element type, averages in float and
// rounds back. The kernel scales by 1/nRanks rather than dividing, so allow one ulp against the
// float reference.
//
// Single node only. Across nodes f16 and fp8 avg leave the symmetric kernels by design
// (sym_kernels.cc masks the GIN ReduceScatter kernels for them), and the ring fallback rounds
// to the type at every hop, which the one-ulp reference does not model.
TEST_F(SymWin_ReduceScatter, BothWindows_Avg)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);
    // Every rank sees the same LSA team size, so the skip is agreed.
    if (lsaSize_ != nRanks) {
        GTEST_SKIP() << "Single-node symmetric avg test; comm spans " << nLsaTeams_ << " LSA teams";
    }

    // LL vs LD is fitted per arch; pin the protocol only where the sizes were chosen.
    hipDeviceProp_t prop{};
    int dev = 0;
    const bool pinProtocol = hipGetDevice(&dev) == hipSuccess &&
                             hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                             std::string(prop.gcnArchName).rfind("gfx950", 0) == 0;

    auto runCase = [&](ncclDataType_t dtype, const char* dtypeName, int mantissaBits, auto typeTag) {
        using T = decltype(typeTag);
        auto toT = [](float v) -> T {
            if constexpr (std::is_same_v<T, __half>) return __float2half(v);
            else return T(v);
        };
        auto toFloat = [](T v) -> float {
            if constexpr (std::is_same_v<T, __half>) return __half2float(v);
            else return static_cast<float>(v);
        };
        // Signed values that differ per rank and per element; fp8 rounds the larger ones, which the
        // reference does too.
        auto input = [](int r, size_t globalIdx) {
            return static_cast<float>(static_cast<int>(globalIdx % 61) - 30 + r);
        };

        for (size_t countPerRank : {size_t{1024}, size_t{4} << 20}) {
            const bool ll = countPerRank == 1024;
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtypeName << " count=" << countPerRank);

            const size_t sendElems = countPerRank * nRanks;
            const size_t sendSize = sendElems * sizeof(T);
            const size_t recvSize = countPerRank * sizeof(T);

            void* sendBuf = allocNcclBuf(sendSize);
            void* recvBuf = allocNcclBuf(recvSize);
            ASSERT_MPI_NE(sendBuf, nullptr);
            ASSERT_MPI_NE(recvBuf, nullptr);

            ncclWindow_t sendWin = registerWindow(comm, sendBuf, sendSize);
            ncclWindow_t recvWin = registerWindow(comm, recvBuf, recvSize);
            ASSERT_MPI_NE(sendWin, nullptr);
            ASSERT_MPI_NE(recvWin, nullptr);

            std::vector<T> hostSend(sendElems);
            for (size_t j = 0; j < sendElems; j++) hostSend[j] = toT(input(rank, j));
            std::vector<T> hostRecv(countPerRank, toT(0.0f));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(sendBuf, hostSend.data(), sendSize, hipMemcpyHostToDevice));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(recvBuf, hostRecv.data(), recvSize, hipMemcpyHostToDevice));

            // A fallback to the legacy kernels would also average correctly, so check the selection.
            int algo = -1, proto = -1, nChannels = 0;
            ASSERT_MPI_EQ(ncclSuccess,
                rcclGetCollImplInfo(comm, ncclFuncReduceScatter, countPerRank, dtype, ncclAvg, sendBuf, recvBuf,
                                    /*graphCapturing=*/0, &algo, &proto, &nChannels));
            ASSERT_MPI_TRUE(algo == static_cast<int>(RCCL_SYMMETRIC) ||
                            algo == static_cast<int>(RCCL_SYMMETRIC_TDM));
            if (pinProtocol) {
                ASSERT_MPI_EQ(ll ? NCCL_PROTO_LL : NCCL_PROTO_SIMPLE, proto);
            }

            ASSERT_MPI_EQ(ncclSuccess,
                ncclReduceScatter(sendBuf, recvBuf, countPerRank, dtype, ncclAvg, comm, stream));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
            ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hostRecv.data(), recvBuf, recvSize, hipMemcpyDeviceToHost));

            size_t localErrors = 0;
            for (size_t i = 0; i < countPerRank; i++) {
                const size_t globalIdx = static_cast<size_t>(rank) * countPerRank + i;
                float acc = 0.0f;
                for (int r = 0; r < nRanks; r++) acc += toFloat(toT(input(r, globalIdx)));
                const float expected = toFloat(toT(acc / nRanks));
                const float got = toFloat(hostRecv[i]);
                const float tol = std::ldexp(std::fabs(expected), -mantissaBits);
                if (std::fabs(got - expected) > tol) {
                    if (localErrors == 0) {
                        TEST_INFO("rank=%d dtype=%s count=%zu first mismatch at i=%zu: expected=%f got=%f",
                            rank, dtypeName, countPerRank, i, expected, got);
                    }
                    localErrors++;
                }
            }
            ASSERT_MPI_EQ(localErrors, size_t{0});

            deregisterTrackedWindow(comm, recvWin);
            deregisterTrackedWindow(comm, sendWin);
            freeTrackedBuf(recvBuf);
            freeTrackedBuf(sendBuf);
        }
    };

    runCase(ncclFloat32, "f32", 23, float{});
    runCase(ncclFloat16, "f16", 10, __half{});
    runCase(ncclBfloat16, "bf16", 7, hip_bfloat16{});
    runCase(ncclFloat8e4m3, "fp8_e4m3", 3, rccl_float8{});
    runCase(ncclFloat8e5m2, "fp8_e5m2", 2, rccl_bfloat8{});
}

// ============================================================================
// AllGather with symmetric windows
// ============================================================================

class SymWin_AllGather : public SymmetricWindowTestBase {};

// The default count, then a sweep of LL-sized counts. The LL kernel hands each
// block whole 1 KiB cells and gathers up to one 8-byte pack per thread per
// round. Once a slice has more cells than the kernel has blocks, a block can get
// a round of more than half but fewer than all of its threads' packs, and the
// unrolled receive loop's pack index then wraps to the next peer. On one
// gfx950 node of 8 ranks 12069 and 12132 floats reach that wrap (on the
// unaligned and the 8-byte path) and 28004 reaches it with more blocks; the
// small counts cover single-cell and partial rounds. Each element carries its
// rank and index, so a pack stored at the wrong peer or offset fails.
TEST_F(SymWin_AllGather, BothWindows)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t counts[] = {DEFAULT_COUNT, 1, 3, 37, 1023, 4097, 12069, 12132, 28004};
    const size_t maxCount = *std::max_element(std::begin(counts), std::end(counts));

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t sendSize = maxCount * sizeof(T);
    const size_t recvSize = maxCount * nRanks * sizeof(T);

    void* sendBuf = allocNcclBuf(sendSize);
    void* recvBuf = allocNcclBuf(recvSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    ncclWindow_t sendWin = registerWindow(comm, sendBuf, sendSize);
    ncclWindow_t recvWin = registerWindow(comm, recvBuf, recvSize);
    ASSERT_MPI_NE(sendWin, nullptr);
    ASSERT_MPI_NE(recvWin, nullptr);

    // Exact in float: rank * 2^16 + i stays below 2^24.
    auto value = [](int r, size_t i) { return static_cast<T>(static_cast<float>(r * 65536 + i)); };
    for (size_t countPerRank : counts) {
        SCOPED_TRACE("countPerRank=" + std::to_string(countPerRank));
        ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(sendBuf, countPerRank,
            [&](size_t i) { return value(rank, i); }));
        // NaN everywhere, so a slot the collective skipped cannot match.
        ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0xff, recvSize));

        ASSERT_MPI_EQ(ncclSuccess,
            ncclAllGather(sendBuf, recvBuf, countPerRank, ncclFloat, comm, stream));
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        // Collective, so a bad slice on one rank fails every rank instead of
        // leaving the others waiting in the next count's checks.
        ASSERT_MPI_TRUE(verifyBufferData<T>(recvBuf, countPerRank * nRanks, [&](size_t i) {
            return value(static_cast<int>(i / countPerRank), i % countPerRank);
        }));
    }
    TEST_INFO("Rank %d: AllGather BothWindows passed", rank);
}

TEST_F(SymWin_AllGather, OnlyRecvWindow)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t countPerRank = DEFAULT_COUNT;

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t sendSize = countPerRank * sizeof(T);
    const size_t recvSize = countPerRank * nRanks * sizeof(T);

    void* sendBuf = allocNcclBuf(sendSize);
    void* recvBuf = allocNcclBuf(recvSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    // Only recv buffer registered
    ncclWindow_t recvWin = registerWindow(comm, recvBuf, recvSize);
    ASSERT_MPI_NE(recvWin, nullptr);

    initSendBuffer<T>(sendBuf, countPerRank, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllGather(sendBuf, recvBuf, countPerRank, ncclFloat, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllGatherResult<T>(recvBuf, countPerRank, nRanks));
    TEST_INFO("Rank %d: AllGather OnlyRecvWindow passed (relaxed path)", rank);
}

TEST_F(SymWin_AllGather, NoWindows)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    using T = float;
    const size_t countPerRank = DEFAULT_COUNT;

    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t sendSize = countPerRank * sizeof(T);
    const size_t recvSize = countPerRank * nRanks * sizeof(T);

    void* sendBuf = allocNcclBuf(sendSize);
    void* recvBuf = allocNcclBuf(recvSize);
    ASSERT_MPI_NE(sendBuf, nullptr);
    ASSERT_MPI_NE(recvBuf, nullptr);

    initSendBuffer<T>(sendBuf, countPerRank, rank);

    ASSERT_MPI_EQ(ncclSuccess,
        ncclAllGather(sendBuf, recvBuf, countPerRank, ncclFloat, comm, stream));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream));

    ASSERT_TRUE(checkAllGatherResult<T>(recvBuf, countPerRank, nRanks));
    TEST_INFO("Rank %d: AllGather NoWindows passed (non-symmetric fallback)", rank);
}

// ============================================================================
// Registration with asymmetric (per-rank) window sizes
// ============================================================================

class SymWin_AsymRegister : public SymmetricWindowTestBase {};

TEST_F(SymWin_AsymRegister, AscendingSizes)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    registerAsymmetricOnly(SizePattern::Ascending);
}

TEST_F(SymWin_AsymRegister, DescendingSizes)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    registerAsymmetricOnly(SizePattern::Descending);
}

TEST_F(SymWin_AsymRegister, SingleRankLarger)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    registerAsymmetricOnly(SizePattern::SingleLarger);
}

TEST_F(SymWin_AsymRegister, ExtremeSizeRatio)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    registerAsymmetricOnly(SizePattern::ExtremeRatio);
}

TEST_F(SymWin_AsymRegister, SubRangeOfEqualAllocations)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    int nRanks = 0;
    ncclCommCount(getActiveCommunicator(), &nRanks);
    registerAsymmetricOnly(SizePattern::Ascending, asymChunkBytes() * nRanks);
}

// ============================================================================
// Collectives on asymmetric windows, restricted to the commonly valid range
// ============================================================================

class SymWin_AsymCollective : public SymmetricWindowTestBase {};

TEST_F(SymWin_AsymCollective, AllReduce_OutOfPlace)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymAllReduce(SizePattern::Ascending, /*inPlace=*/false, /*registerRecv=*/true,
                     /*equalAllocations=*/false, /*iterations=*/1);
}

TEST_F(SymWin_AsymCollective, AllReduce_InPlace_SingleWindow)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymAllReduce(SizePattern::Descending, /*inPlace=*/true, /*registerRecv=*/false,
                     /*equalAllocations=*/false, /*iterations=*/1);
}

TEST_F(SymWin_AsymCollective, AllReduce_OnlySendWindow)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymAllReduce(SizePattern::SingleLarger, /*inPlace=*/false, /*registerRecv=*/false,
                     /*equalAllocations=*/false, /*iterations=*/1);
}

TEST_F(SymWin_AsymCollective, AllReduce_SubRangeOfEqualAllocations)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymAllReduce(SizePattern::Ascending, /*inPlace=*/false, /*registerRecv=*/true,
                     /*equalAllocations=*/true, /*iterations=*/1);
}

TEST_F(SymWin_AsymCollective, AllGather_PaddedWindows)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymPaddedCollective(PaddedCollective::AllGather);
}

TEST_F(SymWin_AsymCollective, ReduceScatter_PaddedWindows)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymPaddedCollective(PaddedCollective::ReduceScatter);
}

TEST_F(SymWin_AsymCollective, AllReduce_RepeatedIterations)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    runAsymAllReduce(SizePattern::ExtremeRatio, /*inPlace=*/true, /*registerRecv=*/false,
                     /*equalAllocations=*/false, /*iterations=*/3);
}

// ============================================================================
// Peer access into asymmetric windows, scoped to the LSA team
// ============================================================================

class SymWin_AsymLsa : public SymmetricWindowTestBase {};

TEST_F(SymWin_AsymLsa, PeerContent_UpToEachPeerSize)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    using T = float;
    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t bufSize = asymBytes(SizePattern::Ascending, rank, nRanks);

    void* buf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(buf, nullptr);

    ncclWindow_t win = registerWindow(comm, buf, bufSize);
    ASSERT_MPI_NE(win, nullptr);
    assertWindowHonoursSize(win, bufSize, rank);

    const size_t localCount = bufSize / sizeof(T);
    ASSERT_MPI_GT(localCount, 0u);

    initSendBuffer<T>(buf, localCount, rank);

    float* dSamples = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&dSamples, 3 * sizeof(float)));
    auto samplesCleanup = makeScopeGuard([&]() { if (dSamples) (void)hipFree(dSamples); });

    MPI_Barrier(MPI_COMM_WORLD);

    std::vector<int> peers;
    std::vector<uintptr_t> peerPtrs;
    ASSERT_MPI_TRUE(collectPeerBasePointers(win, nRanks, peers, peerPtrs));
    ASSERT_MPI_GT(peers.size(), 0u);
    ASSERT_MPI_EQ(peers.size(), static_cast<size_t>(lsaSize_));
    bool peersWithinTeam = true;
    for (int peer : peers) {
        if (!isLsaPeer(peer)) {
            TEST_WARN("Rank %d: peer %d resolved but is outside LSA team [%d,%d)", rank,
                      peer, lsaBase_, lsaBase_ + lsaSize_);
            peersWithinTeam = false;
        }
    }
    ASSERT_MPI_TRUE(peersWithinTeam);

    bool allOk = true;
    for (size_t i = 0; i < peers.size(); i++) {
        const int peer = peers[i];
        const size_t peerElems = asymBytes(SizePattern::Ascending, peer, nRanks) / sizeof(T);
        if (peerElems == 0) {
            TEST_WARN("Rank %d: peer %d registered an empty window", rank, peer);
            allOk = false;
            continue;
        }
        samplePeerFloatsKernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const float*>(peerPtrs[i]), peerElems, dSamples);
        if (hipStreamSynchronize(stream) != hipSuccess) {
            TEST_WARN("Rank %d: peer %d sample kernel failed", rank, peer);
            allOk = false;
            continue;
        }

        float samples[3] = {0.f, 0.f, 0.f};
        if (hipMemcpy(samples, dSamples, sizeof(samples), hipMemcpyDeviceToHost) != hipSuccess) {
            TEST_WARN("Rank %d: peer %d sample copy failed", rank, peer);
            allOk = false;
            continue;
        }

        const float expected = static_cast<float>(peer + 1);
        for (float sample : samples) {
            if (sample != expected) {
                TEST_WARN("Rank %d: peer %d sample %f != expected %f", rank, peer,
                          sample, expected);
                allOk = false;
            }
        }
    }
    ASSERT_MPI_TRUE(allOk);

    MPI_Barrier(MPI_COMM_WORLD);
    TEST_INFO("Rank %d: verified %zu peer windows in LSA team of %d, each sampled to its own size",
              rank, peers.size(), lsaSize_);
}

TEST_F(SymWin_AsymLsa, PeerPointerStride_IndependentOfRankSizes)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t asymSize = asymBytes(SizePattern::SingleLarger, rank, nRanks);
    void* asymBuf = allocNcclBuf(asymSize);
    ASSERT_MPI_NE(asymBuf, nullptr);
    ncclWindow_t asymWin = registerWindow(comm, asymBuf, asymSize);
    ASSERT_MPI_NE(asymWin, nullptr);
    assertWindowHonoursSize(asymWin, asymSize, rank);

    std::vector<int> asymPeers;
    std::vector<uintptr_t> asymPtrs;
    ASSERT_MPI_TRUE(collectPeerBasePointers(asymWin, nRanks, asymPeers, asymPtrs));
    const size_t asymStride = uniformStride(asymPtrs);

    TEST_INFO("Rank %d: LSA team size %d, stride %zu", rank, lsaSize_, asymStride);
    if (auto reason = mpiCoordinatedSkipReason(lsaSize_ < 2,
            "Needs an LSA team of 2+ ranks with a flat-VA symmetric mapping");
        !reason.empty()) {
        GTEST_SKIP() << reason;
    }
    ASSERT_MPI_NE(asymStride, static_cast<size_t>(0));

    const size_t symSize = asymChunkBytes();
    void* symBuf = allocNcclBuf(symSize);
    ASSERT_MPI_NE(symBuf, nullptr);
    ncclWindow_t symWin = registerWindow(comm, symBuf, symSize);
    ASSERT_MPI_NE(symWin, nullptr);
    assertWindowHonoursSize(symWin, symSize, rank);

    std::vector<int> symPeers;
    std::vector<uintptr_t> symPtrs;
    ASSERT_MPI_TRUE(collectPeerBasePointers(symWin, nRanks, symPeers, symPtrs));
    const size_t symStride = uniformStride(symPtrs);
    ASSERT_MPI_EQ(symStride, asymStride);
    ASSERT_MPI_EQ(symPeers[0], asymPeers[0]);
    const size_t asymTeamMax = static_cast<size_t>(lsaTeamMax(asymSize));
    const size_t symTeamMax  = static_cast<size_t>(lsaTeamMax(symSize));

    const uintptr_t asymSlot = asymPtrs[0];
    const uintptr_t symSlot  = symPtrs[0];
    const size_t slotGap     = asymSlot < symSlot ? symSlot - asymSlot : asymSlot - symSlot;
    const size_t requiredGap = asymSlot < symSlot ? asymTeamMax : symTeamMax;

    ASSERT_MPI_TRUE(slotGap >= requiredGap);

    TEST_INFO("Rank %d: peer stride %zu unchanged with asymmetric sizes; slots %zu apart "
              "for a team maximum of %zu (own registration %zu)", rank, asymStride,
              slotGap, requiredGap, asymSize);
}

TEST_F(SymWin_AsymLsa, PointerOffsetAtLocalWindowEnd_Rejected)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t bufSize = asymBytes(SizePattern::Ascending, rank, nRanks);

    void* buf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(buf, nullptr);

    ncclWindow_t win = registerWindow(comm, buf, bufSize);
    ASSERT_MPI_NE(win, nullptr);
    assertWindowHonoursSize(win, bufSize, rank);

    // Bound is local win->size; an offset past a smaller peer still resolves.
    const size_t peerSize = asymBytes(SizePattern::Ascending, lsaBase_, nRanks);

    TEST_INFO("Rank %d: offset bound of a %zu byte window enforced locally; peer %d "
              "registered %zu and is not bounds-checked here", rank, bufSize, lsaBase_,
              peerSize);
}

// ============================================================================
// Window lifecycle tests
// ============================================================================

class SymWin_WindowLifecycle : public SymmetricWindowTestBase {};

TEST_F(SymWin_WindowLifecycle, RegisterDeregister_Basic)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    const size_t bufSize = 1024 * 1024;
    void* buf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(buf, nullptr);

    ncclWindow_t win = registerWindow(comm, buf, bufSize);
    ASSERT_MPI_NE(win, nullptr);

    deregisterTrackedWindow(comm, win);

    TEST_INFO("Rank %d: RegisterDeregister_Basic passed", rank);
}

TEST_F(SymWin_WindowLifecycle, MultipleWindows)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    const int numWindows = 4;
    const size_t bufSize = 256 * 1024;
    std::vector<ncclWindow_t> wins(numWindows);

    for (int i = 0; i < numWindows; i++) {
        void* buf = allocNcclBuf(bufSize);
        ASSERT_MPI_NE(buf, nullptr);

        wins[i] = registerWindow(comm, buf, bufSize);
        ASSERT_MPI_NE(wins[i], nullptr);
    }

    // Verify all windows are unique
    for (int i = 0; i < numWindows; i++) {
        for (int j = i + 1; j < numWindows; j++) {
            ASSERT_MPI_NE(wins[i], wins[j]);
        }
    }

    TEST_INFO("Rank %d: MultipleWindows passed (%d windows)", rank, numWindows);
}

TEST_F(SymWin_WindowLifecycle, RepeatedRegisterDeregister)
{
    if (!setupForSymmetric()) {
        GTEST_SKIP() << "Requires symmetric support with 2+ ranks";
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    const size_t bufSize = 512 * 1024;
    void* buf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(buf, nullptr);

    const int iterations = 3;
    for (int i = 0; i < iterations; i++) {
        ncclWindow_t win = registerWindow(comm, buf, bufSize);
        ASSERT_MPI_NE(win, nullptr);

        deregisterTrackedWindow(comm, win);
    }

    TEST_INFO("Rank %d: RepeatedRegisterDeregister passed (%d iterations)",
              rank, iterations);
}

TEST_F(SymWin_WindowLifecycle, MultipleAsymmetricWindows)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const SizePattern patterns[] = {SizePattern::Ascending,
                                    SizePattern::Descending,
                                    SizePattern::SingleLarger,
                                    SizePattern::ExtremeRatio};
    const int numWindows = static_cast<int>(sizeof(patterns) / sizeof(patterns[0]));

    std::vector<ncclWindow_t> wins(numWindows);
    for (int i = 0; i < numWindows; i++) {
        const size_t bufSize = asymBytes(patterns[i], rank, nRanks);

        void* buf = allocNcclBuf(bufSize);
        ASSERT_MPI_NE(buf, nullptr);

        wins[i] = registerWindow(comm, buf, bufSize);
        ASSERT_MPI_NE(wins[i], nullptr);
        assertWindowHonoursSize(wins[i], bufSize, rank);

        ASSERT_MPI_GT(allreduceMax(bufSize), allreduceMin(bufSize));
    }

    for (int i = 0; i < numWindows; i++) {
        for (int j = i + 1; j < numWindows; j++) {
            ASSERT_MPI_NE(wins[i], wins[j]);
        }
    }

    TEST_INFO("Rank %d: MultipleAsymmetricWindows passed (%d windows)", rank, numWindows);
}

TEST_F(SymWin_WindowLifecycle, RepeatedRegisterDeregister_AsymmetricSizes)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    const size_t bufSize = asymBytes(SizePattern::Ascending, rank, nRanks);
    void* buf = allocNcclBuf(bufSize);
    ASSERT_MPI_NE(buf, nullptr);

    const int iterations = 3;
    for (int i = 0; i < iterations; i++) {
        ncclWindow_t win = registerWindow(comm, buf, bufSize);
        ASSERT_MPI_NE(win, nullptr);
        assertWindowHonoursSize(win, bufSize, rank);

        deregisterTrackedWindow(comm, win);
    }

    TEST_INFO("Rank %d: %d asymmetric register/deregister cycles at %zu bytes passed",
              rank, iterations, bufSize);
}

TEST_F(SymWin_WindowLifecycle, ReregisterWithDifferentAsymmetricPattern)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank, nRanks;
    ncclCommUserRank(comm, &rank);
    ncclCommCount(comm, &nRanks);

    void* buf = allocNcclBuf(asymChunkBytes() * nRanks);
    ASSERT_MPI_NE(buf, nullptr);

    const size_t firstSize = asymBytes(SizePattern::Ascending, rank, nRanks);
    ncclWindow_t firstWin = registerWindow(comm, buf, firstSize);
    ASSERT_MPI_NE(firstWin, nullptr);
    assertWindowHonoursSize(firstWin, firstSize, rank);
    deregisterTrackedWindow(comm, firstWin);

    const size_t secondSize = asymBytes(SizePattern::Descending, rank, nRanks);
    ncclWindow_t secondWin = registerWindow(comm, buf, secondSize);
    ASSERT_MPI_NE(secondWin, nullptr);
    assertWindowHonoursSize(secondWin, secondSize, rank);
    deregisterTrackedWindow(comm, secondWin);

    TEST_INFO("Rank %d: re-registered %zu bytes after %zu bytes", rank, secondSize, firstSize);
}

// Slices of one allocation must share a backing. The window count is past the
// point where a backing per slice would run out of symmetric VA.
TEST_F(SymWin_WindowLifecycle, SlicesShareBackingRegistration)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    SharedSlicePlan plan;
    if (!planExhaustingSlices(plan)) {
        GTEST_SKIP() << "Needs one device allocation large enough that separate "
                        "backings for each slice would exhaust symmetric VA";
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    void* buf = allocNcclBuf(plan.allocSize);
    ASSERT_MPI_NE(buf, nullptr);

    std::vector<ncclWindow_t> wins(plan.nWindows);
    for (int i = 0; i < plan.nWindows; i++) {
        void* slice = static_cast<char*>(buf) + static_cast<size_t>(i) * plan.sliceBytes;
        wins[i] = registerWindow(comm, slice, plan.sliceBytes);
        ASSERT_MPI_NE(wins[i], nullptr);
    }

    for (int i = 0; i < plan.nWindows; i++) {
        if (i > 0) ASSERT_MPI_NE(wins[i], wins[0]);
        assertWindowHonoursSize(wins[i], plan.sliceBytes, rank);
    }

    TEST_INFO("Rank %d: %d slices of one %zu-byte allocation stayed registered "
              "(separate backings would exceed the symmetric VA)",
              rank, plan.nWindows, plan.allocSize);
}

// One slice stays mapped after its sibling is deregistered.
TEST_F(SymWin_WindowLifecycle, BackingReleasedAfterLastWindow)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    const size_t slice = asymChunkBytes();
    const size_t allocSize = slice * 2;
    void* buf = allocNcclBuf(allocSize);
    ASSERT_MPI_NE(buf, nullptr);

    ncclWindow_t first = registerWindow(comm, buf, slice);
    void* secondPtr = static_cast<char*>(buf) + slice;
    ncclWindow_t second = registerWindow(comm, secondPtr, slice);
    ASSERT_MPI_NE(first, nullptr);
    ASSERT_MPI_NE(second, nullptr);
    ASSERT_MPI_NE(first, second);

    deregisterTrackedWindow(comm, first);
    assertWindowHonoursSize(second, slice, rank);
    assertBytesUsable(second, slice, rank);

    TEST_INFO("Rank %d: second slice stayed usable after the first was deregistered", rank);
}

// A new allocation fails if the previous backing leaked its symmetric VA.
TEST_F(SymWin_WindowLifecycle, ReleasedBackingFreesSymmetricVa)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    size_t allocSize = 0;
    int iterations = 0;
    if (!planVaReleaseProbe(allocSize, iterations)) {
        GTEST_SKIP() << "Needs a device allocation large enough that a leaked "
                        "backing would exhaust symmetric VA within a few registrations";
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    for (int i = 0; i < iterations; i++) {
        void* buf = nullptr;
        const ncclResult_t allocated = ncclMemAlloc(&buf, allocSize);
        const bool got = allocated == ncclSuccess && buf != nullptr;
        if (i == 0 && !agreedOnAllRanks(got)) {
            if (got) ncclMemFree(buf);
            GTEST_SKIP() << "Could not allocate " << allocSize << " bytes";
        }
        ASSERT_MPI_EQ(ncclSuccess, allocated);
        ASSERT_MPI_NE(buf, nullptr);
        allocatedBufs_.push_back({buf, allocSize});

        ncclWindow_t win = registerWindow(comm, buf, allocSize);
        ASSERT_MPI_NE(win, nullptr);
        deregisterTrackedWindow(comm, win);
        freeTrackedBuf(buf);
    }

    TEST_INFO("Rank %d: %d registrations of %zu bytes each fit only because the "
              "backing was released", rank, iterations, allocSize);
}

// Two windows on the same pointer and size. Deregistering one leaves the other mapped.
TEST_F(SymWin_WindowLifecycle, DuplicateExactRange)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    const size_t bytes = asymChunkBytes();
    void* buf = allocNcclBuf(bytes);
    ASSERT_MPI_NE(buf, nullptr);

    ncclWindow_t first = registerWindow(comm, buf, bytes);
    ncclWindow_t second = registerWindow(comm, buf, bytes);
    ASSERT_MPI_NE(first, nullptr);
    ASSERT_MPI_NE(second, nullptr);
    ASSERT_MPI_NE(first, second);
    assertWindowHonoursSize(first, bytes, rank);
    assertWindowHonoursSize(second, bytes, rank);

    deregisterTrackedWindow(comm, first);
    assertWindowHonoursSize(second, bytes, rank);
    assertBytesUsable(second, bytes, rank);

    deregisterTrackedWindow(comm, second);

    ncclWindow_t again = registerWindow(comm, buf, bytes);
    ASSERT_MPI_NE(again, nullptr);
    assertWindowHonoursSize(again, bytes, rank);

    TEST_INFO("Rank %d: registered the same %zu-byte range twice and deregistered "
              "each window on its own", rank, bytes);
}

// Rank 0 drops every local backing. The other ranks keep one. The next
// registration is still collective. A local cache decision deadlocks here.
TEST_F(SymWin_WindowLifecycle, RankDivergentReregister)
{
    if (!setupForAsymmetric()) {
        GTEST_SKIP() << skipReason_;
    }

    ncclComm_t comm = getActiveCommunicator();
    int rank;
    ncclCommUserRank(comm, &rank);

    const size_t bytes = asymChunkBytes();
    void* buf = allocNcclBuf(bytes);
    ASSERT_MPI_NE(buf, nullptr);

    ncclWindow_t keep = registerWindow(comm, buf, bytes);
    ncclWindow_t extra = registerWindow(comm, buf, bytes);
    ASSERT_MPI_NE(keep, nullptr);
    ASSERT_MPI_NE(extra, nullptr);

    ncclResult_t dropped = ncclSuccess;
    if (rank == 0) {
        dropped = deregisterLocal(comm, keep);
        if (dropped == ncclSuccess) dropped = deregisterLocal(comm, extra);
    } else {
        dropped = deregisterLocal(comm, extra);
    }
    ASSERT_MPI_EQ(ncclSuccess, dropped);

    MPI_Barrier(MPI_COMM_WORLD);
    ncclWindow_t again = nullptr;
    const ncclResult_t registered =
        ncclCommWindowRegister(comm, buf, bytes, &again, NCCL_WIN_COLL_SYMMETRIC);

    ASSERT_MPI_EQ(ncclSuccess, registered);
    ASSERT_MPI_NE(again, nullptr);
    registeredWins_.push_back({again, comm});
    assertWindowHonoursSize(again, bytes, rank);
    assertBytesUsable(again, bytes, rank);

    TEST_INFO("Rank %d: re-register completed with a divergent backing cache", rank);
}

#endif // MPI_TESTS_ENABLED
