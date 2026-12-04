#include "DeviceTestBase.hpp"
#include "nccl_device/coop.h"
#include "nccl_device/impl/core__funcs.h"
#include "nccl_device/impl/ll_a2a__funcs.h"

#include <array>
#include <cstdint>
#include <limits>

namespace RcclUnitTesting
{
namespace
{

struct EpochResult
{
    uint32_t epoch;
    uint32_t slotsOffset;
};

__global__ void runLlA2AEpoch(ncclDevComm comm, ncclLLA2AHandle handle,
                             uint64_t* received, EpochResult* result)
{
    ncclCoopCta coop;
    ncclLLA2ASession<ncclCoopCta> session(coop, comm, ncclTeamLsa(comm), handle, 1, handle.nSlots);
    for(uint32_t slot = coop.thread_rank(); slot < handle.nSlots; slot += coop.size())
    {
        session.send(0, slot, (uint64_t{0x12345678} << 32) | (slot + 1));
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
        DeviceBuffer<uint32_t> abortFlag(1);
        DeviceBuffer<EpochResult> result(1);
        backing.copyFrom(expected);
        abortFlag.zero();
        ncclDevComm comm{};
        comm.nRanks = 1;
        comm.lsaSize = 1;
        comm.abortFlag = abortFlag.ptr;
        comm.resourceWindow_inlined.lsaFlatBase = reinterpret_cast<char*>(backing.ptr);
        ncclLLA2AHandle handle{};
        handle.nSlots = slots;
        for(size_t step = 0; step < epochs.size(); ++step)
        {
            SCOPED_TRACE(::testing::Message() << "slots=" << slots << " epoch=" << epochs[step]);
            received.zero();
            result.zero();
            runLlA2AEpoch<<<1, 64>>>(comm, handle, received.ptr, result.ptr);
            syncAndCheck();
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

}
}
