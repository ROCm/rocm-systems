/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ROCM-33800: 1-rank grouped send/recv to self at 256 P2P channels per peer must complete.
// ROCM-36619: a 1-rank out-of-place send to self longer than its recv must fail in ncclGroupEnd without
// writing; a shorter one must copy only the send size into the start of the receive buffer, and an
// in-place pair of either size must leave the buffer unchanged.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/TestChecks.hpp"

namespace RcclUnitTesting
{
namespace
{
using EnvMap = std::unordered_map<std::string, std::string>;

// A regression here spins while growing host memory by gigabytes per second, so the timeout stays
// short; each healthy case takes about 2 s on MI350X.
constexpr int    kTimeoutSeconds = 30;
constexpr size_t kCount          = 16;

void groupedSendRecvToSelf()
{
    int dev = 0;
    HIP_CHECK(hipSetDevice(dev));
    ncclComm_t comm;
    ASSERT_EQ(ncclCommInitAll(&comm, 1, &dev), ncclSuccess);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    float* send = nullptr;
    float* recv = nullptr;
    HIP_CHECK(hipMalloc(&send, kCount * sizeof(float)));
    HIP_CHECK(hipMalloc(&recv, kCount * sizeof(float)));
    std::vector<float> in(kCount), out(kCount, 0.0f);
    std::iota(in.begin(), in.end(), 1.0f);
    HIP_CHECK(hipMemcpy(send, in.data(), kCount * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(recv, 0, kCount * sizeof(float)));

    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    ASSERT_EQ(ncclSend(send, kCount, ncclFloat32, 0, comm, stream), ncclSuccess);
    ASSERT_EQ(ncclRecv(recv, kCount, ncclFloat32, 0, comm, stream), ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    HIP_CHECK(hipStreamSynchronize(stream));

    HIP_CHECK(hipMemcpy(out.data(), recv, kCount * sizeof(float), hipMemcpyDeviceToHost));
    EXPECT_EQ(in, out);
    HIP_EXPECT(hipFree(send));
    HIP_EXPECT(hipFree(recv));
    HIP_EXPECT(hipStreamDestroy(stream));
    EXPECT_EQ(ncclCommDestroy(comm), ncclSuccess);
}

ProcessIsolatedTestRunner::TestConfig isolated(const std::string& name, const EnvMap& env)
{
    EnvMap full = {{"NCCL_DEBUG", "WARN"}};
    full.insert(env.begin(), env.end());
    return ProcessIsolatedTestRunner::TestConfig(name, groupedSendRecvToSelf)
        .withNumGpus(1)
        .withEnvironment(full)
        .withTimeout(std::chrono::seconds(kTimeoutSeconds));
}

constexpr uint8_t kGuardByte      = 0xA5;
constexpr size_t  kShortCount     = 512;
constexpr size_t  kMultiPartCount = 64 << 10; // 256 KiB, split across several P2P channels
constexpr size_t  kLargeCount     = 2 << 20;  // 8 MiB, enough to use every P2P channel of the peer

// A send to self longer than its recv must fail without writing; a shorter one must fill the first
// sendCount floats and leave the rest alone. A misrouted self copy writes at most sendBytes past the
// receive buffer, so the guard is that long.
void selfSendRecvSizes(size_t sendCount, size_t recvCount)
{
    int dev = 0;
    HIP_CHECK(hipSetDevice(dev));
    ncclComm_t comm;
    ASSERT_EQ(ncclCommInitAll(&comm, 1, &dev), ncclSuccess);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    const size_t sendBytes    = sendCount * sizeof(float);
    const size_t guardedBytes = recvCount * sizeof(float) + sendBytes;
    float*       send         = nullptr;
    float*       recv         = nullptr;
    HIP_CHECK(hipMalloc(&send, std::max<size_t>(sendBytes, 1)));
    HIP_CHECK(hipMalloc(&recv, std::max<size_t>(guardedBytes, 1)));
    std::vector<float> in(sendCount);
    std::iota(in.begin(), in.end(), 1.0f);
    HIP_CHECK(hipMemcpy(send, in.data(), sendBytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(recv, kGuardByte, guardedBytes));

    auto expectWritten = [&](size_t writtenBytes, const char* when) {
        std::vector<uint8_t> expected(guardedBytes, kGuardByte);
        std::copy_n(reinterpret_cast<const uint8_t*>(in.data()), writtenBytes, expected.begin());
        std::vector<uint8_t> out(guardedBytes);
        HIP_CHECK(hipMemcpy(out.data(), recv, guardedBytes, hipMemcpyDeviceToHost));
        const size_t firstWrong = std::mismatch(out.begin(), out.end(), expected.begin()).first - out.begin();
        EXPECT_EQ(firstWrong, guardedBytes) << when << ": first wrong byte of " << guardedBytes << " guarded bytes";
    };

    const bool sendFits = sendCount <= recvCount;
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    ASSERT_EQ(ncclSend(send, sendCount, ncclFloat32, 0, comm, stream), ncclSuccess);
    ASSERT_EQ(ncclRecv(recv, recvCount, ncclFloat32, 0, comm, stream), ncclSuccess);
    EXPECT_EQ(ncclGroupEnd(), sendFits ? ncclSuccess : ncclInvalidUsage);
    HIP_CHECK(hipStreamSynchronize(stream));
    expectWritten(sendFits ? sendBytes : 0, "unequal pair");

    if (sendFits) {
        // An equal self pair on the same communicator still copies.
        HIP_CHECK(hipMemset(recv, kGuardByte, guardedBytes));
        ASSERT_EQ(ncclGroupStart(), ncclSuccess);
        ASSERT_EQ(ncclSend(send, sendCount, ncclFloat32, 0, comm, stream), ncclSuccess);
        ASSERT_EQ(ncclRecv(recv, sendCount, ncclFloat32, 0, comm, stream), ncclSuccess);
        ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
        HIP_CHECK(hipStreamSynchronize(stream));
        expectWritten(sendBytes, "equal pair");
    }

    HIP_EXPECT(hipFree(send));
    HIP_EXPECT(hipFree(recv));
    HIP_EXPECT(hipStreamDestroy(stream));
    // ncclInvalidUsage is fatal for the communicator, so it has to be aborted, not destroyed.
    EXPECT_EQ(sendFits ? ncclCommDestroy(comm) : ncclCommAbort(comm), ncclSuccess);
}

ProcessIsolatedTestRunner::TestConfig selfPair(const std::string& name, size_t sendCount, size_t recvCount)
{
    return ProcessIsolatedTestRunner::TestConfig(name, [=] { selfSendRecvSizes(sendCount, recvCount); })
        .withNumGpus(1)
        .withEnvironment({{"NCCL_DEBUG", "WARN"}})
        .withTimeout(std::chrono::seconds(kTimeoutSeconds));
}

// An in-place send to self with a count different from its recv must leave the buffer unchanged.
void selfSendRecvInPlace(size_t sendCount, size_t recvCount)
{
    int dev = 0;
    HIP_CHECK(hipSetDevice(dev));
    ncclComm_t comm;
    ASSERT_EQ(ncclCommInitAll(&comm, 1, &dev), ncclSuccess);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    const size_t count = std::max(sendCount, recvCount);
    float*       buf   = nullptr;
    HIP_CHECK(hipMalloc(&buf, count * sizeof(float)));
    std::vector<float> in(count), out(count, 0.0f);
    std::iota(in.begin(), in.end(), 1.0f);
    HIP_CHECK(hipMemcpy(buf, in.data(), count * sizeof(float), hipMemcpyHostToDevice));

    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    ASSERT_EQ(ncclSend(buf, sendCount, ncclFloat32, 0, comm, stream), ncclSuccess);
    ASSERT_EQ(ncclRecv(buf, recvCount, ncclFloat32, 0, comm, stream), ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    HIP_CHECK(hipStreamSynchronize(stream));

    HIP_CHECK(hipMemcpy(out.data(), buf, count * sizeof(float), hipMemcpyDeviceToHost));
    EXPECT_EQ(in, out);
    HIP_EXPECT(hipFree(buf));
    HIP_EXPECT(hipStreamDestroy(stream));
    EXPECT_EQ(ncclCommDestroy(comm), ncclSuccess);
}

ProcessIsolatedTestRunner::TestConfig selfPairInPlace(const std::string& name,
                                                      size_t             sendCount,
                                                      size_t             recvCount,
                                                      const EnvMap&      env = {})
{
    EnvMap full = {{"NCCL_DEBUG", "WARN"}};
    full.insert(env.begin(), env.end());
    return ProcessIsolatedTestRunner::TestConfig(name, [=] { selfSendRecvInPlace(sendCount, recvCount); })
        .withNumGpus(1)
        .withEnvironment(full)
        .withTimeout(std::chrono::seconds(kTimeoutSeconds));
}
} // namespace

TEST(SendRecv, SingleRankGroupedSendRecvToSelf)
{
    RUN_ISOLATED_TESTS(isolated("DefaultEnv", {}),
                       isolated("Forced256ChannelsPerPeer",
                                {{"RCCL_SATURATE_P2P_NCHANNELS", "1"},
                                 {"NCCL_MAX_P2P_NCHANNELS", "256"},
                                 {"NCCL_MIN_P2P_NCHANNELS", "256"}}));
}

TEST(SendRecv, SingleRankSelfSendRecvSizes)
{
    RUN_ISOLATED_TESTS(selfPair("SendMoreThanRecv", 2 * kShortCount, kShortCount),
                       selfPair("SendSomeRecvZero", kShortCount, 0),
                       selfPair("SendLessThanRecvSinglePart", kShortCount, 2 * kShortCount),
                       selfPair("SendLessThanRecvMultiPart", kMultiPartCount, kMultiPartCount + 1),
                       selfPair("SendLessThanRecvAllChannels", kLargeCount, kLargeCount + 1024),
                       selfPair("SendLessThanRecvFewerSendChannels", kMultiPartCount, kLargeCount + 1024),
                       selfPair("SendZeroRecvSome", 0, kShortCount),
                       selfPair("EqualSizes", kLargeCount, kLargeCount),
                       selfPairInPlace("InPlaceSendMoreThanRecv", 2 * kShortCount, kShortCount),
                       selfPairInPlace("InPlaceSendMoreThanRecvMultiPart", kMultiPartCount + 1024, kMultiPartCount),
                       // Without P2P batching a single-node comm drops an in-place self pair before the device.
                       selfPairInPlace("InPlaceSendMoreThanRecvMultiPartBatched",
                                       kMultiPartCount + 1024,
                                       kMultiPartCount,
                                       {{"RCCL_P2P_BATCH_ENABLE", "1"}}));
}
} // namespace RcclUnitTesting
