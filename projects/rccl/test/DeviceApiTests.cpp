/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <malloc.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#include "nccl_device/host.h"  // ncclDevCommRequirements_t / ncclDevCommCreate (moved out of core.h in NCCL 2.32)
#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/lsa_barrier__funcs.h"

#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"

// `cuda::memory_order` and `cuda::atomic_ref` are polyfilled on HIP via
// nccl_device/hip_compat.h (transitively included by lsa_barrier__funcs.h),
// so the test kernel can use the same upstream-NCCL signatures on both
// platforms. See [RCCL] PR #6259 (a572f1aabf).

namespace RcclUnitTesting
{

namespace
{

constexpr int    kPositiveRanks    = 2;
constexpr int    kNegativeRanks    = 1;
constexpr int    kBlocksPerRank    = 1;
constexpr int    kThreadsPerBlock  = 64;
constexpr size_t kBufferBytes      = sizeof(int);
constexpr int    kNegativeTestSeed = 7;
constexpr int    kUnwrittenValue   = -1;

// The parent scores a GTEST_SKIP in its isolated child as a pass, so a child
// that uses this hands its skip reason back through the file named here.
constexpr char kSkipFileEnv[] = "RCCL_UT_DEVICE_API_SKIP_FILE";

// Each rank reads one integer from its peer through a symmetric window.
__global__ void
    lsaReadPeerValueKernel(ncclWindow_t inputWindow, int* outputValue, ncclDevComm_t devComm)
{
    ncclLsaBarrierSession<ncclCoopCta> barrier(ncclCoopCta(),
                                               devComm,
                                               ncclTeamLsa(devComm),
                                               devComm.lsaBarrier,
                                               blockIdx.x);
    barrier.sync(ncclCoopCta(), cuda::memory_order_relaxed);

    if(threadIdx.x == 0)
    {
        const int peer      = (devComm.rank + 1) % devComm.nRanks;
        int*      peerInput = reinterpret_cast<int*>(ncclGetLsaPointer(inputWindow, 0, peer));
        outputValue[0]      = peerInput[0];
    }

    barrier.sync(ncclCoopCta(), cuda::memory_order_release);
}

// Same peer-read as above, except the window is resolved on the device from the
// local user pointer instead of being handed in by the host. ncclFindWindow is
// warp-coalesced, so every thread must enter it before the single-thread read.
// The resolved handle is written out for the host to compare against the one
// ncclCommWindowRegister returned; it is used unchecked because ncclFindWindow
// never yields nullptr (see runFindWindowRemoteReadTest).
__global__ void findWindowReadPeerValueKernel(void*         localInputPtr,
                                              int*          outputValue,
                                              ncclWindow_t* resolvedWindow,
                                              ncclDevComm_t devComm)
{
    ncclLsaBarrierSession<ncclCoopCta> barrier(ncclCoopCta(),
                                               devComm,
                                               ncclTeamLsa(devComm),
                                               devComm.lsaBarrier,
                                               blockIdx.x);
    barrier.sync(ncclCoopCta(), cuda::memory_order_relaxed);

    const ncclWindow_t window = ncclFindWindow(ncclCoopCta(), devComm, localInputPtr);

    if(threadIdx.x == 0)
    {
        resolvedWindow[0] = window;

        const int peer      = (devComm.lsaRank + 1) % devComm.lsaSize;
        int*      peerInput = reinterpret_cast<int*>(ncclGetLsaPointer(window, 0, peer));
        outputValue[0]      = peerInput[0];
    }

    barrier.sync(ncclCoopCta(), cuda::memory_order_release);
}

// Store own value, sync a seq_cst LSA barrier, read the peer's slot (pre-filled with kUnwrittenValue).
// releaseOrderOf(seq_cst) stays seq_cst, so the barrier fence takes atomic_thread_fence's seq_cst arm.
// The thread-scope fence is compiler-only on AMD and must not change what the peer reads.
__global__ void lsaSeqCstWriteReadPeerKernel(ncclWindow_t  window,
                                             int           localValue,
                                             int*          outputValue,
                                             ncclDevComm_t devComm)
{
    ncclLsaBarrierSession<ncclCoopCta> barrier(ncclCoopCta(),
                                               devComm,
                                               ncclTeamLsa(devComm),
                                               devComm.lsaBarrier,
                                               blockIdx.x);

    if(threadIdx.x == 0)
    {
        int* localSlot = reinterpret_cast<int*>(ncclGetLsaPointer(window, 0, devComm.lsaRank));
        localSlot[0]   = localValue;
        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_thread);
    }

    barrier.sync(ncclCoopCta(), cuda::memory_order_seq_cst);

    if(threadIdx.x == 0)
    {
        const int peer      = (devComm.lsaRank + 1) % devComm.lsaSize;
        int*      peerInput = reinterpret_cast<int*>(ncclGetLsaPointer(window, 0, peer));
        outputValue[0]      = peerInput[0];
    }

    barrier.sync(ncclCoopCta(), cuda::memory_order_seq_cst);
}

struct DeviceApiRankResources
{
    int           device               = -1;
    ncclComm_t    comm                 = nullptr;
    hipStream_t   stream               = nullptr;
    int*          inputBuffer          = nullptr;
    int*          outputBuffer         = nullptr;
    ncclWindow_t* resolvedWindowBuffer = nullptr;
    ncclWindow_t  inputWindow          = nullptr;
    ncclDevComm_t devComm              = {};
    bool          devCommCreated       = false;
};

struct DeviceApiResources
{
    explicit DeviceApiResources(int rankCount) : ranks(static_cast<size_t>(rankCount))
    {
        for(int rank = 0; rank < rankCount; ++rank)
            ranks[rank].device = rank;
    }

    ~DeviceApiResources()
    {
        for(auto& rank : ranks)
        {
            if(rank.device >= 0)
                (void)hipSetDevice(rank.device);

            if(rank.stream != nullptr)
                (void)hipStreamSynchronize(rank.stream);

            if(rank.devCommCreated && rank.comm != nullptr)
                (void)ncclDevCommDestroy(rank.comm, &rank.devComm);

            if(rank.inputWindow != nullptr && rank.comm != nullptr)
                (void)ncclCommWindowDeregister(rank.comm, rank.inputWindow);

            if(rank.outputBuffer != nullptr)
                (void)hipFree(rank.outputBuffer);

            if(rank.resolvedWindowBuffer != nullptr)
                (void)hipFree(rank.resolvedWindowBuffer);

            if(rank.inputBuffer != nullptr)
                (void)ncclMemFree(rank.inputBuffer);

            if(rank.stream != nullptr)
                (void)hipStreamDestroy(rank.stream);

            if(rank.comm != nullptr)
                (void)ncclCommDestroy(rank.comm);
        }
    }

    std::vector<DeviceApiRankResources> ranks;
};

static int getVisibleGpuCount()
{
    int gpuCount = 0;
    return hipGetDeviceCount(&gpuCount) == hipSuccess ? gpuCount : 0;
}

static bool hasFullDirectP2p(int gpuCount)
{
    for(int src = 0; src < gpuCount; ++src)
    {
        for(int dst = 0; dst < gpuCount; ++dst)
        {
            if(src == dst)
                continue;

            int canAccessPeer = 0;
            if(hipDeviceCanAccessPeer(&canAccessPeer, src, dst) != hipSuccess || !canAccessPeer)
                return false;
        }
    }

    return true;
}

// ncclFindWindow relies on device-side symmetric window resolution that is not
// yet functional on gfx950 (tracked by ROCM-27777). Skip there so CI reports a
// skip instead of a spurious failure until the platform enablement lands.
static bool isFindWindowUnsupportedArch()
{
    hipDeviceProp_t props{};
    // Without a readable architecture the gate cannot be evaluated, so report
    // unsupported: skipping is preferable to running a test we failed to gate.
    if(hipGetDeviceProperties(&props, 0) != hipSuccess)
        return true;

    return std::string(props.gcnArchName).find("gfx950") != std::string::npos;
}

static void initializeCommunicators(DeviceApiResources& resources)
{
    std::vector<ncclComm_t> comms(resources.ranks.size(), nullptr);

    ASSERT_EQ(ncclCommInitAll(comms.data(), static_cast<int>(comms.size()), nullptr), ncclSuccess);

    for(size_t rank = 0; rank < resources.ranks.size(); ++rank)
        resources.ranks[rank].comm = comms[rank];
}

static void allocateInputBuffer(DeviceApiRankResources& rank, int inputValue)
{
    ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);

    void* rawInput = nullptr;
    ASSERT_EQ(ncclMemAlloc(&rawInput, kBufferBytes), ncclSuccess);
    rank.inputBuffer = static_cast<int*>(rawInput);

    ASSERT_EQ(hipMemcpy(rank.inputBuffer, &inputValue, kBufferBytes, hipMemcpyHostToDevice),
              hipSuccess);
}

static void allocatePositiveBuffers(DeviceApiResources&                    resources,
                                    const std::array<int, kPositiveRanks>& inputValues)
{
    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto& rank = resources.ranks[rankIdx];
        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        ASSERT_EQ(hipStreamCreate(&rank.stream), hipSuccess);

        ASSERT_NO_FATAL_FAILURE(allocateInputBuffer(rank, inputValues[rankIdx]));

        ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&rank.outputBuffer), kBufferBytes),
                  hipSuccess);
        ASSERT_EQ(hipMemset(rank.outputBuffer, 0, kBufferBytes), hipSuccess);
    }
}

// Registers a symmetric window per rank and returns the registration result
// instead of asserting success, so callers can distinguish an unsupported
// configuration from an unexpected failure. In NCCL 2.30 an unsupported
// configuration (cuMem / symmetric windows disabled) is rejected here at
// ncclCommWindowRegister with ncclInvalidUsage, whereas older releases accepted
// registration and rejected later at ncclDevCommCreate. Returns the first
// non-success per-rank result, otherwise the ncclGroupEnd() result.
static ncclResult_t tryRegisterInputWindows(DeviceApiResources& resources)
{
    if(ncclGroupStart() != ncclSuccess)
        return ncclInternalError;

    std::vector<ncclResult_t> results(resources.ranks.size(), ncclSuccess);
    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto& rank       = resources.ranks[rankIdx];
        results[rankIdx] = ncclCommWindowRegister(rank.comm,
                                                  rank.inputBuffer,
                                                  kBufferBytes,
                                                  &rank.inputWindow,
                                                  NCCL_WIN_COLL_SYMMETRIC);
    }

    const ncclResult_t groupResult = ncclGroupEnd();

    for(const auto& result : results)
        if(result != ncclSuccess)
            return result;
    return groupResult;
}

static void clearHipErrorState()
{
    (void)hipGetLastError();
}

// Registers a symmetric window per rank, then creates a device communicator
// with one LSA barrier per block. Both are preconditions, not the behavior
// under test: an unsupported configuration (ncclInvalidUsage) or a missing
// window sets *skipReason for the caller to skip on; any other error fails.
static void setUpSymmetricDevComms(DeviceApiResources& resources, std::string* skipReason)
{
    skipReason->clear();

    const ncclResult_t registerResult = tryRegisterInputWindows(resources);
    if(registerResult == ncclInvalidUsage)
    {
        *skipReason = "Symmetric window registration is unsupported on this configuration.";
        return;
    }
    ASSERT_EQ(registerResult, ncclSuccess);

    for(const auto& rank : resources.ranks)
    {
        if(rank.inputWindow == nullptr)
        {
            *skipReason = "Symmetric window registration is unavailable on this configuration.";
            return;
        }
    }

    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    requirements.lsaBarrierCount           = kBlocksPerRank;

    ASSERT_EQ(ncclGroupStart(), ncclSuccess);

    // Inside a group the per-call return is not yet the final status, so capture
    // each ncclDevCommCreate result and validate it once ncclGroupEnd has
    // flushed the group (skip on ncclInvalidUsage, assert ncclSuccess otherwise).
    std::vector<ncclResult_t> createResults(resources.ranks.size(), ncclSuccess);
    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto& rank             = resources.ranks[rankIdx];
        createResults[rankIdx] = ncclDevCommCreate(rank.comm, &requirements, &rank.devComm);
    }

    const ncclResult_t groupResult = ncclGroupEnd();

    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        if(createResults[rankIdx] == ncclSuccess)
            resources.ranks[rankIdx].devCommCreated = true;
    }

    bool unsupportedConfiguration = (groupResult == ncclInvalidUsage);
    for(const auto& result : createResults)
        unsupportedConfiguration |= (result == ncclInvalidUsage);

    if(unsupportedConfiguration)
    {
        *skipReason = "Symmetric device API is unsupported on this configuration.";
        return;
    }

    for(const auto& result : createResults)
        ASSERT_EQ(result, ncclSuccess);
    ASSERT_EQ(groupResult, ncclSuccess);
}

// Why the 2-rank positive tests cannot run on this host, or "" when they can.
static std::string positiveRanksUnavailableReason()
{
    if(getVisibleGpuCount() < kPositiveRanks)
        return "This test requires at least 2 visible GPUs.";
    if(!hasFullDirectP2p(kPositiveRanks))
        return "This test requires direct P2P access between the first 2 GPUs.";
    return "";
}

static void synchronizeRankStreams(DeviceApiResources& resources)
{
    for(auto& rank : resources.ranks)
    {
        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(rank.stream), hipSuccess);
    }
}

// Each rank's output buffer must hold the value its peer contributed.
static void expectPeerValues(DeviceApiResources&                    resources,
                             const std::array<int, kPositiveRanks>& peerValues)
{
    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto& rank       = resources.ranks[rankIdx];
        int   hostOutput = 0;

        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        ASSERT_EQ(hipMemcpy(&hostOutput, rank.outputBuffer, kBufferBytes, hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(hostOutput, peerValues[(rankIdx + 1) % kPositiveRanks])
            << "rank " << rankIdx << " read the wrong value from its peer";
    }
}

static void runPositiveLsaRemoteReadTest()
{
    const std::string unavailable = positiveRanksUnavailableReason();
    if(!unavailable.empty())
        GTEST_SKIP() << unavailable;

    DeviceApiResources resources(kPositiveRanks);
    ASSERT_NO_FATAL_FAILURE(initializeCommunicators(resources));

    const std::array<int, kPositiveRanks> inputValues = {7, 11};
    ASSERT_NO_FATAL_FAILURE(allocatePositiveBuffers(resources, inputValues));

    std::string skipReason;
    ASSERT_NO_FATAL_FAILURE(setUpSymmetricDevComms(resources, &skipReason));
    if(!skipReason.empty())
        GTEST_SKIP() << skipReason;

    for(auto& rank : resources.ranks)
    {
        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        clearHipErrorState();

        hipLaunchKernelGGL(lsaReadPeerValueKernel,
                           dim3(kBlocksPerRank),
                           dim3(kThreadsPerBlock),
                           0,
                           rank.stream,
                           rank.inputWindow,
                           rank.outputBuffer,
                           rank.devComm);
        const hipError_t launchError = hipGetLastError();
        ASSERT_EQ(launchError, hipSuccess) << "lsaReadPeerValueKernel launch failed on device "
                                           << rank.device << ": " << hipGetErrorString(launchError);
    }

    ASSERT_NO_FATAL_FAILURE(synchronizeRankStreams(resources));
    expectPeerValues(resources, inputValues);
}

static void runLsaBarrierSeqCstAndThreadFenceTest()
{
    const std::string unavailable = positiveRanksUnavailableReason();
    if(!unavailable.empty())
    {
        SkipOrHandToParent(kSkipFileEnv, unavailable);
        return;
    }

    DeviceApiResources resources(kPositiveRanks);
    ASSERT_NO_FATAL_FAILURE(initializeCommunicators(resources));

    const std::array<int, kPositiveRanks> unwritten = {kUnwrittenValue, kUnwrittenValue};
    ASSERT_NO_FATAL_FAILURE(allocatePositiveBuffers(resources, unwritten));

    std::string skipReason;
    ASSERT_NO_FATAL_FAILURE(setUpSymmetricDevComms(resources, &skipReason));
    if(!skipReason.empty())
    {
        SkipOrHandToParent(kSkipFileEnv, skipReason);
        return;
    }

    const std::array<int, kPositiveRanks> kernelValues = {31, 37};

    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto& rank = resources.ranks[rankIdx];
        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        clearHipErrorState();

        hipLaunchKernelGGL(lsaSeqCstWriteReadPeerKernel,
                           dim3(kBlocksPerRank),
                           dim3(kThreadsPerBlock),
                           0,
                           rank.stream,
                           rank.inputWindow,
                           kernelValues[rankIdx],
                           rank.outputBuffer,
                           rank.devComm);
        const hipError_t launchError = hipGetLastError();
        ASSERT_EQ(launchError, hipSuccess)
            << "lsaSeqCstWriteReadPeerKernel launch failed on device " << rank.device << ": "
            << hipGetErrorString(launchError);
    }

    ASSERT_NO_FATAL_FAILURE(synchronizeRankStreams(resources));
    expectPeerValues(resources, kernelValues);
}

// Exercises the device-side window registry lookup (ncclFindWindow): each rank
// hands the kernel only its local user pointer and the kernel resolves the
// backing symmetric window on-device, then reads its peer's value through it.
// The resolved handle is compared against the one ncclCommWindowRegister
// returned, which catches a registry that maps the pointer to the wrong window
// rather than merely to some window. A non-null check would prove nothing:
// ncclFindWindow returns only from its hit path, and on a miss it walks to the
// null terminator of the table list and faults, so it never yields nullptr.
static void runFindWindowRemoteReadTest()
{
    const std::string unavailable = positiveRanksUnavailableReason();
    if(!unavailable.empty())
        GTEST_SKIP() << unavailable;

    DeviceApiResources resources(kPositiveRanks);
    ASSERT_NO_FATAL_FAILURE(initializeCommunicators(resources));

    const std::array<int, kPositiveRanks> inputValues = {23, 29};
    ASSERT_NO_FATAL_FAILURE(allocatePositiveBuffers(resources, inputValues));

    // Per-rank slot holding the handle ncclFindWindow resolved on the device.
    // Owned by resources, so ~DeviceApiResources frees it after synchronizing
    // the rank's stream, on the assertion and skip paths as well.
    for(auto& rank : resources.ranks)
    {
        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        ASSERT_EQ(
            hipMalloc(reinterpret_cast<void**>(&rank.resolvedWindowBuffer), sizeof(ncclWindow_t)),
            hipSuccess);
        ASSERT_EQ(hipMemset(rank.resolvedWindowBuffer, 0, sizeof(ncclWindow_t)), hipSuccess);
    }

    std::string skipReason;
    ASSERT_NO_FATAL_FAILURE(setUpSymmetricDevComms(resources, &skipReason));
    if(!skipReason.empty())
        GTEST_SKIP() << skipReason;

    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto& rank = resources.ranks[rankIdx];
        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        clearHipErrorState();

        hipLaunchKernelGGL(findWindowReadPeerValueKernel,
                           dim3(kBlocksPerRank),
                           dim3(kThreadsPerBlock),
                           0,
                           rank.stream,
                           rank.inputBuffer,
                           rank.outputBuffer,
                           rank.resolvedWindowBuffer,
                           rank.devComm);
        const hipError_t launchError = hipGetLastError();
        ASSERT_EQ(launchError, hipSuccess)
            << "findWindowReadPeerValueKernel launch failed on device " << rank.device << ": "
            << hipGetErrorString(launchError);
    }

    ASSERT_NO_FATAL_FAILURE(synchronizeRankStreams(resources));

    const std::array<int, kPositiveRanks> expectedOutputs = {inputValues[1], inputValues[0]};

    for(size_t rankIdx = 0; rankIdx < resources.ranks.size(); ++rankIdx)
    {
        auto&        rank                 = resources.ranks[rankIdx];
        ncclWindow_t deviceResolvedWindow = nullptr;
        int          hostOutput           = 0;

        ASSERT_EQ(hipSetDevice(rank.device), hipSuccess);
        ASSERT_EQ(hipMemcpy(&deviceResolvedWindow,
                            rank.resolvedWindowBuffer,
                            sizeof(ncclWindow_t),
                            hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(&hostOutput, rank.outputBuffer, kBufferBytes, hipMemcpyDeviceToHost),
                  hipSuccess);

        EXPECT_EQ(deviceResolvedWindow, rank.inputWindow)
            << "ncclFindWindow resolved a different window than ncclCommWindowRegister returned "
               "on device "
            << rank.device;
        EXPECT_EQ(hostOutput, expectedOutputs[rankIdx]);
    }
}

static void runDevCommCreateFailureTest()
{
    if(getVisibleGpuCount() < kNegativeRanks)
        GTEST_SKIP() << "This test requires at least 1 visible GPU.";

    DeviceApiResources resources(kNegativeRanks);
    ASSERT_NO_FATAL_FAILURE(initializeCommunicators(resources));
    ASSERT_NO_FATAL_FAILURE(allocateInputBuffer(resources.ranks[0], kNegativeTestSeed));

    // The device API is gated off in these configs (cuMem / symmetric windows
    // disabled). NCCL 2.30 rejects the unsupported configuration at symmetric-
    // window registration; older releases accepted registration and rejected
    // later at ncclDevCommCreate. Accept the rejection at whichever point the
    // runtime raises it.
    const ncclResult_t registerResult = tryRegisterInputWindows(resources);
    if(registerResult != ncclSuccess)
    {
        EXPECT_EQ(registerResult, ncclInvalidUsage);
        return;
    }

    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    requirements.lsaBarrierCount           = kBlocksPerRank;

    const ncclResult_t createResult
        = ncclDevCommCreate(resources.ranks[0].comm, &requirements, &resources.ranks[0].devComm);

    EXPECT_EQ(createResult, ncclInvalidUsage);
    if(createResult == ncclSuccess)
        resources.ranks[0].devCommCreated = true;
}

#if defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 33)
#define DEVICE_API_TEST_HAS_MALLINFO2 1
#endif
#endif

// Heap bytes currently handed out by malloc, summed over every arena.
// mallinfo2 needs glibc 2.33; older glibc only has the int-sized mallinfo.
static long long heapInUseBytes()
{
#ifdef DEVICE_API_TEST_HAS_MALLINFO2
    return static_cast<long long>(mallinfo2().uordblks);
#else
    return static_cast<long long>(mallinfo().uordblks);
#endif
}

// ncclDevCommCreate deep-copies the caller's requirements before it validates
// them, so a request rejected after the copy must free it (NVIDIA/nccl#2225).
// NCCL_CFT_MULTIMEM is rejected after the copy on every AMD communicator that
// supports the device API (no CFT, no NVLS), and that must leave the heap where
// it was. A long resource list makes each copy large, so a leak over the loop
// dwarfs allocator noise.
static void runDevCommCreateRejectedAfterCopyTest()
{
    constexpr int kResourceNodes = 256;
    constexpr int kWarmupCalls   = 16;
    constexpr int kCalls         = 2000;

    DeviceApiResources resources(kNegativeRanks);
    ASSERT_NO_FATAL_FAILURE(initializeCommunicators(resources));
    ncclComm_t comm = resources.ranks[0].comm;

    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    ASSERT_EQ(ncclCommQueryProperties(comm, &props), ncclSuccess);
    // Without device API support the request is turned away before the copy
    // (dev_runtime.cc:2802), so the loop below would prove nothing.
    if(!props.deviceApiSupport)
        GTEST_SKIP() << "Device API unsupported here; the request is rejected before the "
                        "requirements are copied.";
    const ncclResult_t expected = ncclInvalidArgument;

    std::vector<ncclDevResourceRequirements_t> resourceList(kResourceNodes);
    for(int i = 0; i + 1 < kResourceNodes; ++i)
        resourceList[i].next = &resourceList[i + 1];

    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    requirements.resourceRequirementsList  = resourceList.data();
    requirements.cftCaps                   = NCCL_CFT_MULTIMEM;

    ncclDevComm_t devComm = {};
    for(int i = 0; i < kWarmupCalls; ++i)
        ASSERT_EQ(ncclDevCommCreate(comm, &requirements, &devComm), expected);

    int             rejected = 0;
    const long long before   = heapInUseBytes();
    for(int i = 0; i < kCalls; ++i)
    {
        if(ncclDevCommCreate(comm, &requirements, &devComm) == expected)
            ++rejected;
    }
    const long long growth = heapInUseBytes() - before;

    const long long copyBytes = static_cast<long long>(
        sizeof(ncclDevCommRequirements_t) + kResourceNodes * sizeof(ncclDevResourceRequirements_t));
    EXPECT_EQ(rejected, kCalls);
    // A leaked copy per call would add kCalls * copyBytes; allow one copy for
    // allocations made meanwhile by RCCL's own threads.
    EXPECT_LT(growth, copyBytes)
        << kCalls << " rejected calls left " << growth << " heap bytes behind; one copy is "
        << copyBytes;
}

// Per-test config notes:
//   - These are single-process multi-GPU tests (ncclCommInitAll). All rank-to-
//     rank bootstrap traffic is intra-host by construction, so we pin NCCL's
//     bootstrap socket to loopback. This makes the tests self-contained on
//     any host network configuration (single-NIC, multi-NIC, containers with
//     shared host netns, etc.) without relying on the caller to set
//     NCCL_SOCKET_IFNAME.
//   - withNumGpus(N) declares how many physical GPUs the test occupies so
//     ProcessIsolatedTestRunner can schedule it correctly under
//     maxParallelJobs > 1. The positive test runs 2 ranks (one per GPU); the
//     negative tests run 1 rank but still hipSetDevice / hipMalloc / call
//     ncclCommInitAll on a real GPU, so they declare 1 slot too.
static ProcessIsolatedTestRunner::TestConfig
    makeDeviceApiEnabledConfig(const std::string&    name,
                               std::function<void()> testFn,
                               const std::string&    skipFile = "")
{
    std::unordered_map<std::string, std::string> env = {
        { "NCCL_CUMEM_ENABLE",  "1"},
        {   "NCCL_WIN_ENABLE",  "1"},
        {"NCCL_SOCKET_IFNAME", "lo"}
    };
    if(!skipFile.empty())
        env[kSkipFileEnv] = skipFile;

    return ProcessIsolatedTestRunner::TestConfig(name, testFn)
        .withEnvironment(env)
        .withTimeout(std::chrono::seconds(60))
        .withNumGpus(kPositiveRanks);
}

// The negative configs additionally pin NCCL_IB_DISABLE=1: these are single-
// node 2-GPU tests that don't need IB/RDMA, and on the unsupported-config
// rejection path NCCL 2.30 otherwise enters the IB transport and can surface
// an environment-dependent ncclSystemError (ibv_create_qp) that masks the
// clean ncclInvalidUsage gating signal the test is asserting.
static ProcessIsolatedTestRunner::TestConfig makeCuMemDisabledConfig(const std::string&    name,
                                                                     std::function<void()> testFn)
{
    return ProcessIsolatedTestRunner::TestConfig(name, testFn)
        .withEnvironment({
            { "NCCL_CUMEM_ENABLE",  "0"},
            {   "NCCL_WIN_ENABLE",  "1"},
            {"NCCL_SOCKET_IFNAME", "lo"},
            {   "NCCL_IB_DISABLE",  "1"}
    })
        .withTimeout(std::chrono::seconds(60))
        .withNumGpus(kNegativeRanks);
}

static ProcessIsolatedTestRunner::TestConfig makeWinDisabledConfig(const std::string&    name,
                                                                   std::function<void()> testFn)
{
    return ProcessIsolatedTestRunner::TestConfig(name, testFn)
        .withEnvironment({
            { "NCCL_CUMEM_ENABLE",  "1"},
            {   "NCCL_WIN_ENABLE",  "0"},
            {"NCCL_SOCKET_IFNAME", "lo"},
            {   "NCCL_IB_DISABLE",  "1"}
    })
        .withTimeout(std::chrono::seconds(60))
        .withNumGpus(kNegativeRanks);
}

// Device API enabled on a single GPU. ncclDevCommCreate holds its copy of the
// requirements in an in-group task by default and in an async job with
// NCCL_ENQUEUE_REARCH_ENABLE=1, so the leak check runs once per path.
static ProcessIsolatedTestRunner::TestConfig makeDeviceApiSingleGpuConfig(
    const std::string& name, std::function<void()> testFn, bool rearch)
{
    return ProcessIsolatedTestRunner::TestConfig(name, testFn)
        .withEnvironment({
            {          "NCCL_CUMEM_ENABLE",               "1"},
            {            "NCCL_WIN_ENABLE",               "1"},
            {         "NCCL_SOCKET_IFNAME",              "lo"},
            {            "NCCL_IB_DISABLE",               "1"},
            {"NCCL_ENQUEUE_REARCH_ENABLE", rearch ? "1" : "0"}
    })
        .withTimeout(std::chrono::seconds(60))
        .withNumGpus(kNegativeRanks);
}

} // namespace

TEST(DeviceApi, LsaRemoteRead)
{
    RUN_ISOLATED_TESTS(makeDeviceApiEnabledConfig("DeviceApi.LsaRemoteRead",
                                                  []() { runPositiveLsaRemoteReadTest(); }));
}

TEST(DeviceApi, LsaBarrierSeqCstAndThreadFence)
{
    // The child hands its skips back through skipFile (see kSkipFileEnv), so
    // gtest reports a skip here instead of a pass.
    const std::string skipFile
        = "/tmp/rccl_ut_device_api_skip_" + std::to_string(getpid());
    std::remove(skipFile.c_str());
    RUN_ISOLATED_TESTS(makeDeviceApiEnabledConfig("DeviceApi.LsaBarrierSeqCstAndThreadFence",
                                                  []() { runLsaBarrierSeqCstAndThreadFenceTest(); },
                                                  skipFile));
    const std::string reason = TakeHandedSkip(skipFile);
    if(!reason.empty())
        GTEST_SKIP() << reason;
}

TEST(DeviceApi, FindWindowRemoteRead)
{
    // Gated here rather than inside the isolated body: RUN_ISOLATED_TESTS ends in
    // EXPECT_TRUE(), so a GTEST_SKIP() in the child is reported as a pass by the
    // parent. Checking the architecture up front makes gtest report a real skip.
    if(isFindWindowUnsupportedArch())
        GTEST_SKIP() << "ncclFindWindow is not yet functional on gfx950 (ROCM-27777).";

    RUN_ISOLATED_TESTS(makeDeviceApiEnabledConfig("DeviceApi.FindWindowRemoteRead",
                                                  []() { runFindWindowRemoteReadTest(); }));
}

TEST(DeviceApi, CuMemDisabled)
{
    RUN_ISOLATED_TESTS(makeCuMemDisabledConfig("DeviceApi.CuMemDisabled",
                                               []() { runDevCommCreateFailureTest(); }));
}

TEST(DeviceApi, WinDisabled)
{
    RUN_ISOLATED_TESTS(
        makeWinDisabledConfig("DeviceApi.WinDisabled", []() { runDevCommCreateFailureTest(); }));
}

// Gated here for the reason given at FindWindowRemoteRead: a GTEST_SKIP() in
// the isolated child is reported as a pass by the parent.
TEST(DeviceApi, RejectedCreateReleasesRequirements)
{
    if(getVisibleGpuCount() < kNegativeRanks)
        GTEST_SKIP() << "This test requires at least 1 visible GPU.";

    RUN_ISOLATED_TESTS(makeDeviceApiSingleGpuConfig("DeviceApi.RejectedCreateReleasesRequirements",
                                                    []() { runDevCommCreateRejectedAfterCopyTest(); },
                                                    false));
}

TEST(DeviceApi, RejectedCreateReleasesRequirementsRearch)
{
    if(getVisibleGpuCount() < kNegativeRanks)
        GTEST_SKIP() << "This test requires at least 1 visible GPU.";

    RUN_ISOLATED_TESTS(
        makeDeviceApiSingleGpuConfig("DeviceApi.RejectedCreateReleasesRequirementsRearch",
                                     []() { runDevCommCreateRejectedAfterCopyTest(); },
                                     true));
}

} // namespace RcclUnitTesting
