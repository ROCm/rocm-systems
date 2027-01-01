/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifdef MPI_TESTS_ENABLED

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "DeviceBufferHelpers.hpp"
#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "ProfilerRecorderHelpers.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "comm.h"
#include "plugin/nccl_profiler.h"

using namespace RCCLTestGuards;
using namespace RCCLTestHelpers;

namespace {

float inputValue(int rank, size_t index, int call) {
  // Vary the total by position and give each index one winning rank.
  const float position = static_cast<float>((index + call) % 5);
  return 1.0f + position + static_cast<float>((rank + index + 5 * call) % MPIEnvironment::world_size);
}

float biasValue(int rank, size_t index, int call) {
  return static_cast<float>(3 * static_cast<int>((rank + index + 3 * call) % 11) - 4);
}

float expectedValue(int rank, size_t index, int call, ncclRedOp_t op) {
  float reduced = 0.0f;
  for (int peer = 0; peer < MPIEnvironment::world_size; ++peer) {
    const float value = inputValue(peer, index, call);
    reduced = op == ncclSum ? reduced + value : std::max(reduced, value);
  }
  const float bias = biasValue(rank, index, call);
  return op == ncclSum ? reduced + bias : std::max(reduced, bias);
}

// Archs that build the bias kernels (rcclIsArchSupportedForFunc).
bool biasSupported(const char* arch) {
  return std::strncmp(arch, "gfx942", 6) == 0 || std::strncmp(arch, "gfx950", 6) == 0 ||
         std::strncmp(arch, "gfx1250", 7) == 0;
}

} // namespace

class AllReduceBiasForwardingMPITest : public MPITestBase {
protected:
  // The recorder plugin must be in place before the first communicator of the process.
  void SetUp() override {
    MPITestBase::SetUp();
    const std::string mask = std::to_string(ncclProfileGroup | ncclProfileColl);
    maskGuard_ = std::make_unique<MPIHelpers::MpiEnvGuard>("RCCL_TEST_KCH_EVENT_MASK", mask.c_str());
    recorder_.Load();
  }

  void TearDown() override {
    MPITestBase::TearDown();
    recorder_.Unload();
    maskGuard_.reset();
  }

  // Empty when the profiler records since `from` hold one AllReduce Coll on TREE/SIMPLE.
  std::string profiledDispatch(size_t from) const {
    const std::vector<RcclKchRecord> recs = recorder_.Snapshot();
    int colls = 0;
    std::ostringstream why;
    for (size_t i = from; i < recs.size(); ++i) {
      const RcclKchRecord& r = recs[i];
      if (r.type != ncclProfileColl) continue;
      ++colls;
      if (std::strcmp(r.func, "AllReduce") != 0) {
        why << " func=" << r.func;
      } else if (std::strcmp(r.algo, "TREE") != 0 || std::strcmp(r.proto, "SIMPLE") != 0) {
        why << " algo=" << r.algo << " proto=" << r.proto;
      }
    }
    if (colls != 1) why << " " << colls << " Coll events, expected 1";
    return why.str();
  }

  template <typename T>
  void runTreeSimple(ncclRedOp_t op) {
    RECORDER_REQUIRE(recorder_);
    SKIP_UNLESS_MPI_PREREQS(16, 16, false, 2, 2);

    // RCCL caches these overrides, so the runner must set them before startup.
    const char* algo = std::getenv("NCCL_ALGO");
    const char* proto = std::getenv("NCCL_PROTO");
    if (!mpiAllRanks(algo && proto && std::string(algo) == "Tree" && std::string(proto) == "Simple")) {
      GTEST_SKIP() << "Run with NCCL_ALGO=Tree NCCL_PROTO=Simple";
    }

    MPI_Comm localComm = MPI_COMM_NULL;
    ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm));
    int localRanks = 0;
    const int localSizeResult = MPI_Comm_size(localComm, &localRanks);
    ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Comm_free(&localComm));
    ASSERT_MPI_EQ(MPI_SUCCESS, localSizeResult);
    if (!mpiAllRanks(localRanks == 8)) {
      GTEST_SKIP() << "Need eight GPU ranks on each of two nodes";
    }

    const int rank = MPIEnvironment::world_rank;
    MPIHelpers::MpiEnvGuard debug("NCCL_DEBUG", "INFO");
    MPIHelpers::MpiEnvGuard subsys("NCCL_DEBUG_SUBSYS", "TUNING");
    MPIHelpers::TestLogAssertionContext logs(MPIHelpers::makeNcclDebugFileAssertionOptions(rank));
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    const std::string notLoaded = recorder_.NotLoadedOnAnyRank();
    ASSERT_TRUE(notLoaded.empty()) << notLoaded;
    const std::string noBias = mpiCoordinatedSkipReason(!biasSupported(getActiveCommunicator()->archName),
                                                        "ncclAllReduceWithBias needs gfx942, gfx950 or gfx1250");
    if (!noBias.empty()) {
      GTEST_SKIP() << noBias;
    }

    int call = 0;
    for (size_t count : {size_t{1024}, size_t{1048576 + 3}}) {
      SCOPED_TRACE("count=" + std::to_string(count));
      void* send = nullptr;
      void* recv = nullptr;
      void* bias = nullptr;
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&send, count * sizeof(T)));
      DeviceBufferAutoGuard sendGuard(send);
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recv, count * sizeof(T)));
      DeviceBufferAutoGuard recvGuard(recv);
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&bias, count * sizeof(T)));
      DeviceBufferAutoGuard biasGuard(bias);

      // All partial sums and biased results are exact integers in bf16 at 16 ranks.
      ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(
        send, count, [=](size_t i) { return T(inputValue(rank, i, call)); }));
      ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<T>(
        bias, count, [=](size_t i) { return T(biasValue(rank, i, call)); }));
      ASSERT_MPI_EQ(hipSuccess, hipMemset(recv, 0xFF, count * sizeof(T)));

      const size_t from = recorder_.Snapshot().size();
      ASSERT_MPI_EQ(ncclSuccess, ncclAllReduceWithBias(send, recv, count, getNcclDataType<T>(), op,
                                                     getActiveCommunicator(), getActiveStream(), bias));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

      size_t badIndex = 0;
      T expected{}, actual{};
      const bool correct = verifyBufferData<T>(
        recv, count, [=](size_t i) { return T(expectedValue(rank, i, call, op)); },
        0, 0.0, &badIndex, &expected, &actual);
      EXPECT_TRUE(correct) << "Rank " << rank << ", index " << badIndex << ": expected "
                           << static_cast<float>(expected) << ", got " << static_cast<float>(actual);
      ASSERT_MPI_TRUE(correct);

      const std::string log = rank == 0 ? logs.readNcclDebugLog() : "";
      const std::string dispatch = "AllReduce: " + std::to_string(count * sizeof(T)) +
                                   " Bytes -> Algo TREE proto SIMPLE ";
      const bool selected = rank != 0 || log.find(dispatch) != std::string::npos;
      EXPECT_TRUE(selected) << "Missing dispatch: " << dispatch << '\n' << log;
      ASSERT_MPI_TRUE(selected);

      // The log above covers rank 0; the profiler covers every rank.
      const std::string profiled = profiledDispatch(from);
      EXPECT_TRUE(profiled.empty()) << "Rank " << rank << " profiler:" << profiled;
      ASSERT_MPI_TRUE(profiled.empty());
      ++call;
    }
  }

  ProfilerRecorder recorder_;
  std::unique_ptr<MPIHelpers::MpiEnvGuard> maskGuard_;
};

TEST_F(AllReduceBiasForwardingMPITest, TreeSimpleSum_Float32) {
  runTreeSimple<float>(ncclSum);
}

TEST_F(AllReduceBiasForwardingMPITest, TreeSimpleMax_Float32) {
  runTreeSimple<float>(ncclMax);
}

TEST_F(AllReduceBiasForwardingMPITest, TreeSimpleSum_Bfloat16) {
  runTreeSimple<hip_bfloat16>(ncclSum);
}

TEST_F(AllReduceBiasForwardingMPITest, TreeSimpleMax_Bfloat16) {
  runTreeSimple<hip_bfloat16>(ncclMax);
}

#endif // MPI_TESTS_ENABLED
