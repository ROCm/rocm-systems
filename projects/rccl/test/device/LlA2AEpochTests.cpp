#include "DeviceTestBase.hpp"
#include "nccl_device/coop.h"
#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/ll_a2a__funcs.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>

namespace RcclUnitTesting
{
namespace
{

struct EpochResult
{
    uint32_t epoch;
    uint32_t slotsOffset;
};

class EpochWatchdog
{
public:
    EpochWatchdog()
    {
        HIP_EXPECT(hipHostMalloc(reinterpret_cast<void**>(&hostFlag_), sizeof(uint32_t),
                                hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
        if(hostFlag_ != nullptr)
        {
            *hostFlag_ = 0;
            HIP_EXPECT(hipHostGetDevicePointer(reinterpret_cast<void**>(&deviceFlag_), hostFlag_, 0));
        }
        HIP_EXPECT(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    }

    ~EpochWatchdog()
    {
        if(hostFlag_ != nullptr)
        {
            __atomic_store_n(hostFlag_, 1u, __ATOMIC_SEQ_CST);
        }
        if(stream_ != nullptr)
        {
            HIP_EXPECT(hipStreamSynchronize(stream_));
            HIP_EXPECT(hipStreamDestroy(stream_));
        }
        if(hostFlag_ != nullptr)
        {
            HIP_EXPECT(hipHostFree(hostFlag_));
        }
    }

    EpochWatchdog(const EpochWatchdog&) = delete;
    EpochWatchdog& operator=(const EpochWatchdog&) = delete;

    uint32_t* deviceFlag() const { return deviceFlag_; }
    hipStream_t stream() const { return stream_; }

    bool wait(std::chrono::milliseconds timeout = std::chrono::seconds(5))
    {
        const auto start = std::chrono::steady_clock::now();
        bool fired = false;
        while(hipStreamQuery(stream_) == hipErrorNotReady)
        {
            if(!fired && std::chrono::steady_clock::now() - start >= timeout)
            {
                __atomic_store_n(hostFlag_, 1u, __ATOMIC_SEQ_CST);
                fired = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        HIP_EXPECT(hipStreamSynchronize(stream_));
        return fired;
    }

private:
    uint32_t* hostFlag_ = nullptr;
    uint32_t* deviceFlag_ = nullptr;
    hipStream_t stream_ = nullptr;
};

__global__ void runLlA2AEpoch(ncclDevComm comm, ncclLLA2AHandle handle,
                             uint64_t* received, EpochResult* result, bool send = true)
{
    ncclCoopCta coop;
    ncclLLA2ASession<ncclCoopCta> session(coop, comm, ncclTeamLsa(comm), handle, 1, handle.nSlots);
    for(uint32_t slot = coop.thread_rank(); slot < handle.nSlots; slot += coop.size())
    {
        if(send)
        {
            session.send(0, slot, (uint64_t{0x12345678} << 32) | (slot + 1));
        }
    }
    coop.sync();
    for(uint32_t slot = coop.thread_rank(); slot < handle.nSlots; slot += coop.size())
    {
        received[slot] = session.recv<uint64_t>(slot);
    }
    session.endEpoch(coop);
    if(coop.thread_rank() == 0)
    {
        *result = EpochResult{session.epoch, session.slotsOffset};
    }
}

class LlA2AEpochTest : public DeviceTestBase {};

TEST_F(LlA2AEpochTest, WrapClearsBothBanksAndPreservesNeighbors)
{
    constexpr uint32_t maximum = std::numeric_limits<uint32_t>::max();
    const std::array<uint32_t, 4> epochs{maximum - 2, maximum - 1, maximum, 2};
    const std::array<uint32_t, 4> nextEpochs{maximum - 1, maximum, 2, 3};
    const std::array<uint32_t, 3> slotCounts{1, 65, 257};
    for(uint32_t slots : slotCounts)
    {
        const uint32_t blockLines = 1 + 2 * slots;
        std::vector<uint4> expected(3 * blockLines, uint4{0xabcdef01, 0x23456789, 0xabcdef01, 0x23456789});
        expected[blockLines].x = epochs[0] - 2;
        DeviceBuffer<uint4> backing(expected.size());
        DeviceBuffer<uint64_t> received(slots);
        DeviceBuffer<EpochResult> result(1);
        EpochWatchdog watchdog;
        ASSERT_NE(nullptr, watchdog.deviceFlag());
        ASSERT_NE(nullptr, watchdog.stream());
        backing.copyFrom(expected);
        ncclDevComm comm{};
        comm.nRanks = 1;
        comm.lsaSize = 1;
        comm.abortFlag = watchdog.deviceFlag();
        comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(backing.ptr);
        ncclLLA2AHandle handle{};
        handle.nSlots = slots;
        for(size_t step = 0; step < epochs.size(); ++step)
        {
            SCOPED_TRACE(::testing::Message() << "slots=" << slots << " epoch=" << epochs[step]);
            received.zero();
            result.zero();
            runLlA2AEpoch<<<1, 64, 0, watchdog.stream()>>>(comm, handle, received.ptr, result.ptr);
            ASSERT_EQ(hipSuccess, hipGetLastError());
            ASSERT_FALSE(watchdog.wait()) << "LL all-to-all receive exceeded five seconds";
            const auto payloads = received.copyTo();
            for(uint32_t slot = 0; slot < slots; ++slot)
            {
                ASSERT_EQ((uint64_t{0x12345678} << 32) | (slot + 1), payloads[slot]);
            }
            const uint32_t bank = blockLines + 1 + (epochs[step] & 1) * slots;
            for(uint32_t slot = 0; slot < slots; ++slot)
            {
                expected[bank + slot] = epochs[step] >= maximum - 1
                    ? uint4{0, 0, 0, 0}
                    : uint4{slot + 1, epochs[step], 0x12345678, epochs[step]};
            }
            expected[blockLines].x = nextEpochs[step] - 2;
            const EpochResult observed = result.download();
            ASSERT_EQ(nextEpochs[step], observed.epoch);
            ASSERT_EQ(blockLines + 1 + (nextEpochs[step] & 1) * slots, observed.slotsOffset);
            const auto actual = backing.copyTo();
            for(size_t line = 0; line < expected.size(); ++line)
            {
                ASSERT_EQ(expected[line].x, actual[line].x) << "line=" << line;
                ASSERT_EQ(expected[line].y, actual[line].y) << "line=" << line;
                ASSERT_EQ(expected[line].z, actual[line].z) << "line=" << line;
                ASSERT_EQ(expected[line].w, actual[line].w) << "line=" << line;
            }
        }
    }
}

TEST_F(LlA2AEpochTest, MissingArrivalAborts)
{
    DeviceBuffer<uint4> backing(9);
    DeviceBuffer<uint64_t> received(1);
    DeviceBuffer<EpochResult> result(1);
    EpochWatchdog watchdog;
    ASSERT_NE(nullptr, watchdog.deviceFlag());
    ASSERT_NE(nullptr, watchdog.stream());
    backing.zero();
    received.zero();
    result.zero();
    ncclDevComm comm{};
    comm.nRanks = comm.lsaSize = 1;
    comm.abortFlag = watchdog.deviceFlag();
    comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(backing.ptr);
    ncclLLA2AHandle handle{};
    handle.nSlots = 1;
    runLlA2AEpoch<<<1, 64, 0, watchdog.stream()>>>(comm, handle, received.ptr, result.ptr, false);
    ASSERT_EQ(hipSuccess, hipGetLastError());
    ASSERT_TRUE(watchdog.wait(std::chrono::milliseconds(20)));
    EXPECT_EQ(3u, result.download().epoch);
}

}
}
