#include "DeviceTestBase.hpp"

#ifndef RCCL_DEVICE_LINKER
#define RCCL_DEVICE_LINKER
#endif
#include "device.h"
#include "primitives.h"

#include <array>
#include <cstdint>
#include <limits>

namespace RcclUnitTesting
{
namespace
{

constexpr int kStepLines = 256;
constexpr uint32_t kSentinel = 0xa5a5a5a5;

__global__ void runLlCleanup(ncclDevChannelPeer** peers, uint32_t* abortFlag,
                             const uint64_t* input, uint64_t* output, int count)
{
#if defined(__gfx950__)
    if(threadIdx.x == 0)
    {
        ncclShmem.comm.buffSizes[NCCL_PROTO_LL] = NCCL_STEPS * kStepLines * sizeof(ncclLLFifoLine);
        ncclShmem.comm.abortFlag = abortFlag;
        ncclShmem.channel.peers = peers;
        ncclShmem.groups[0].barrier = 0;
        ncclShmem.aborted = 0;
#ifdef ENABLE_WARP_SPEED
        ncclShmem.warpComm = 0;
#endif
    }
    __syncthreads();
    const int sendPeers[1]{0};
    const int recvPeers[1]{-1};
    Primitives<uint64_t, FuncSum<uint64_t>, FanAsymmetric<0, 1>, 0, ProtoLL, 0>
        primitive(threadIdx.x, blockDim.x, recvPeers, sendPeers, input, output, 0);
    primitive.copySend(0, 0, count);
#endif
}

class LlCleanupTest : public DeviceTestBase
{
protected:
    void check(const std::array<uint64_t, 3>& steps)
    {
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&properties, 0));
        if(std::string(properties.gcnArchName).rfind("gfx950", 0) != 0)
        {
            GTEST_SKIP() << "This seeded primitive fixture targets gfx950";
        }
        for(uint64_t step : steps)
        {
            for(int count : {0, 1, 65, 129})
            {
                SCOPED_TRACE(::testing::Message() << "step=" << step << " count=" << count);
                ncclLLFifoLine sentinel{};
                sentinel.data1 = sentinel.flag1 = sentinel.data2 = sentinel.flag2 = kSentinel;
                std::vector<ncclLLFifoLine> expectedLines(NCCL_STEPS * kStepLines + 2, sentinel);
                DeviceBuffer<ncclLLFifoLine> lines(expectedLines.size());
                DeviceBuffer<ncclDevChannelPeer> peer(1);
                DeviceBuffer<ncclDevChannelPeer*> peers(1);
                DeviceBuffer<uint64_t> head(1);
                DeviceBuffer<uint32_t> abortFlag(1);
                DeviceBuffer<ncclConnFifo> fifo(NCCL_STEPS);
                DeviceBuffer<uint64_t> input(count + 2);
                DeviceBuffer<uint64_t> output(count + 2);
                const uint64_t guard = 0xdeadbeef12345678;
                std::vector<uint64_t> inputValues(count + 2, guard);
                std::vector<uint64_t> expectedOutput(count + 2, guard);
                for(int element = 0; element < count; ++element)
                {
                    inputValues[element + 1] = (uint64_t{0x12345678} << 32) | (element + 1);
                    expectedOutput[element + 1] = inputValues[element + 1];
                }
                input.copyFrom(inputValues);
                output.copyFrom(std::vector<uint64_t>(count + 2, guard));
                lines.copyFrom(expectedLines);
                head.upload(step);
                abortFlag.zero();
                std::vector<ncclConnFifo> fifoValues(NCCL_STEPS);
                for(auto& entry : fifoValues)
                {
                    entry.size = -1;
                }
                fifo.copyFrom(fifoValues);
                ncclDevChannelPeer state{};
                state.send[0].buffs[NCCL_PROTO_LL] = reinterpret_cast<char*>(lines.ptr + 1);
                state.send[0].head = head.ptr;
                state.send[0].step = step;
                state.send[0].connFifo = fifo.ptr;
                peer.upload(state);
                peers.upload(peer.ptr);
                runLlCleanup<<<1, 64>>>(peers.ptr, abortFlag.ptr, input.ptr + 1, output.ptr + 1, count);
                syncAndCheck();
                ASSERT_EQ(inputValues, input.copyTo());
                ASSERT_EQ(expectedOutput, output.copyTo());
                ASSERT_EQ(step + 1, peer.download().send[0].step);
                const bool cleanup = (step & NCCL_LL_CLEAN_MASK) == NCCL_LL_CLEAN_MASK;
                const size_t active = 1 + (step % NCCL_STEPS) * kStepLines;
                for(int line = 0; line < (cleanup ? kStepLines : count); ++line)
                {
                    auto& expected = expectedLines[active + line];
                    expected.data1 = line < count ? line + 1 : 0;
                    expected.data2 = line < count ? 0x12345678 : 0;
                    expected.flag1 = expected.flag2 = NCCL_LL_FLAG(step + 1);
                }
                const auto actualLines = lines.copyTo();
                for(size_t line = 0; line < expectedLines.size(); ++line)
                {
                    ASSERT_EQ(expectedLines[line].v[0], actualLines[line].v[0]) << "line=" << line;
                    ASSERT_EQ(expectedLines[line].v[1], actualLines[line].v[1]) << "line=" << line;
                }
                const auto actualFifo = fifo.copyTo();
                for(int slot = 0; slot < NCCL_STEPS; ++slot)
                {
                    const ssize_t expected = slot == step % NCCL_STEPS
                        ? (cleanup ? kStepLines : count) * static_cast<ssize_t>(sizeof(ncclLLFifoLine)) : ssize_t{-1};
                    ASSERT_EQ(expected, actualFifo[slot].size) << "slot=" << slot;
                }
            }
        }
    }
};

TEST_F(LlCleanupTest, CleanupBoundary)
{
    check({uint64_t{NCCL_LL_CLEAN_MASK} - 1, NCCL_LL_CLEAN_MASK, uint64_t{NCCL_LL_CLEAN_MASK} + 8});
}

TEST_F(LlCleanupTest, FlagWrap)
{
#ifdef TEST_LL_CLEANUP
    constexpr uint64_t maximum = NCCL_LL_FLAG_MAX - 1;
#else
    constexpr uint64_t maximum = std::numeric_limits<uint32_t>::max();
#endif
    check({maximum - 1, maximum, maximum + 1});
}

}
}
