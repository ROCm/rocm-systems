#ifdef MPI_TESTS_ENABLED

#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "comm.h"
#include "rccl_common.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>

class LL128BoundaryMPITest : public MPITestBase
{
protected:
    template <typename Value>
    void run(bool reduceScatter, ncclDataType_t datatype)
    {
        if(!validateTestPrerequisites(2, 8, false, 1, 1))
        {
            GTEST_SKIP() << "Requires 2-8 ranks on one node";
        }
        const char* protocol = std::getenv("NCCL_PROTO");
        const char* algorithm = std::getenv("NCCL_ALGO");
        if(MPIHelpers::anyRankTrue(protocol == nullptr || std::strcmp(protocol, "LL128") != 0 ||
                                  algorithm == nullptr || std::strcmp(algorithm, "Ring") != 0))
        {
            GTEST_SKIP() << "Set NCCL_PROTO=LL128 and NCCL_ALGO=Ring before process startup";
        }
        ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
        ncclComm_t comm = getActiveCommunicator();
        hipStream_t stream = getActiveStream();
        int rank = -1, ranks = 0;
        ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(comm, &rank));
        ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(comm, &ranks));
        constexpr Value sentinel = -16384.0f;
        const std::array<size_t, 6> counts{1, 3, 31, 65, 4099, 65537};
        const std::array<size_t, 4> offsets{0, 1, 2, 3};
        auto pattern = [](int source, int call, size_t offset) {
            return static_cast<Value>(1000 * source + 13 * call + offset % 251);
        };
        for(size_t count : counts)
        {
            for(size_t offset : offsets)
            {
                const size_t sendCount = reduceScatter ? count * ranks : count;
                const size_t receiveCount = reduceScatter ? count : count * ranks;
                const size_t sendOffset = 4 + (offset + rank) % 4;
                const size_t receiveOffset = 4 + (3 * offset + rank) % 4;
                std::vector<Value> input(sendCount + 16, sentinel);
                std::vector<Value> output(receiveCount + 16, sentinel);
                Value* deviceInput = nullptr;
                Value* deviceOutput = nullptr;
                auto cleanup = RCCLTestGuards::makeScopeGuard([&]() {
                    if(deviceOutput) EXPECT_EQ(hipSuccess, hipFree(deviceOutput));
                    if(deviceInput) EXPECT_EQ(hipSuccess, hipFree(deviceInput));
                });
                ASSERT_MPI_EQ(hipSuccess, hipMalloc(&deviceInput, input.size() * sizeof(Value)));
                ASSERT_MPI_EQ(hipSuccess, hipMalloc(&deviceOutput, output.size() * sizeof(Value)));
                Value* send = deviceInput + sendOffset;
                Value* receive = deviceOutput + receiveOffset;
                int selectedAlgorithm = -1, selectedProtocol = -1, channels = 0;
                ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm,
                    reduceScatter ? ncclFuncReduceScatter : ncclFuncAllGather, count, datatype, ncclSum,
                    send, receive, 0, &selectedAlgorithm, &selectedProtocol, &channels));
                ASSERT_MPI_EQ(NCCL_ALGO_RING, selectedAlgorithm);
                ASSERT_MPI_EQ(NCCL_PROTO_LL128, selectedProtocol);
                ASSERT_MPI_TRUE(channels > 0);
                for(int call = 0; call < 2; ++call)
                {
                    SCOPED_TRACE(::testing::Message() << "count=" << count << " sendOffset=" << sendOffset
                        << " receiveOffset=" << receiveOffset << " call=" << call);
                    for(size_t index = 0; index < sendCount; ++index)
                    {
                        input[sendOffset + index] = pattern(rank, call, index);
                    }
                    std::fill(output.begin(), output.end(), sentinel);
                    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(deviceInput, input.data(), input.size() * sizeof(Value),
                                                       hipMemcpyHostToDevice));
                    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(deviceOutput, output.data(), output.size() * sizeof(Value),
                                                       hipMemcpyHostToDevice));
                    const ncclResult_t result = reduceScatter
                        ? ncclReduceScatter(send, receive, count, datatype, ncclSum, comm, stream)
                        : ncclAllGather(send, receive, count, datatype, comm, stream);
                    ASSERT_MPI_EQ(ncclSuccess, result);
                    ASSERT_MPI_EQ(hipSuccess, hipGetLastError());
                    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));
                    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(output.data(), deviceOutput, output.size() * sizeof(Value),
                                                       hipMemcpyDeviceToHost));
                    size_t firstMismatch = output.size();
                    for(size_t index = 0; index < output.size(); ++index)
                    {
                        Value expected = sentinel;
                        if(index >= receiveOffset && index - receiveOffset < receiveCount)
                        {
                            const size_t element = index - receiveOffset;
                            if(reduceScatter)
                            {
                                expected = 0;
                                for(int source = 0; source < ranks; ++source)
                                {
                                    expected += pattern(source, call, rank * count + element);
                                }
                            }
                            else
                            {
                                expected = pattern(element / count, call, element % count);
                            }
                        }
                        if(output[index] != expected)
                        {
                            firstMismatch = index;
                            ADD_FAILURE() << "rank=" << rank << " index=" << index
                                          << " expected=" << expected << " observed=" << output[index];
                            break;
                        }
                    }
                    ASSERT_MPI_EQ(output.size(), firstMismatch);
                    std::vector<Value> inputAfter(input.size());
                    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(inputAfter.data(), deviceInput, inputAfter.size() * sizeof(Value),
                                                       hipMemcpyDeviceToHost));
                    ASSERT_MPI_TRUE(inputAfter == input);
                }
            }
        }
    }
};

TEST_F(LL128BoundaryMPITest, AllGatherUnalignedOffsets)
{
    run<float>(false, ncclFloat32);
}

TEST_F(LL128BoundaryMPITest, ReduceScatterMisalignedChunks)
{
    run<float>(true, ncclFloat32);
}

TEST_F(LL128BoundaryMPITest, ReduceScatterMisalignedDoubleChunks)
{
    run<double>(true, ncclFloat64);
}

#endif
