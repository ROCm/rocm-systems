/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ncclAllReduceWithBias under forced Tree + Simple. Each call must be correct
// and must report algo "TREE" and proto "SIMPLE" through the profiler plugin.
//
// With a bias buffer, Tree + Simple runs the split tree kernel (runTreeSplit in
// all_reduce.h), not the up/down one. On gfx942 and gfx950 tuning drops Tree +
// Simple when every rank is on one node, so the suite needs 2 or more nodes.
// Launch with NCCL_ALGO=Tree NCCL_PROTO=Simple: rccl_wrap.cc caches per process
// whether they are set, so setenv inside the test does not force them.

#ifdef MPI_TESTS_ENABLED

#include <mpi.h>
#include <strings.h>

#include <algorithm>
#include <cstddef>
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

namespace {

using RCCLTestHelpers::getNcclDataType;
using RCCLTestHelpers::getTypeName;
using RCCLTestHelpers::initializeBufferWithPattern;
using RCCLTestHelpers::verifyBufferData;

constexpr int kMinNodes = 2;
constexpr int kSentinelByte = 0x7b;  // fills the output before every call
constexpr int kPatternMod = 4;       // input and bias values are 0..3
constexpr ncclRedOp_t kOps[] = {ncclSum, ncclMax};
constexpr size_t kNumOps = sizeof(kOps) / sizeof(kOps[0]);
constexpr size_t kNumTypes = 2;  // float, bf16

// One small call and one large enough to run several chunks per channel, with an odd tail.
constexpr size_t kCounts[] = {1024, (1u << 20) + 3};
constexpr size_t kNumCounts = sizeof(kCounts) / sizeof(kCounts[0]);

// The suite checks forced Tree + Simple, so it needs both at launch.
bool treeSimpleForcedAtLaunch() {
  const char* algo = getenv("NCCL_ALGO");
  const char* proto = getenv("NCCL_PROTO");
  return algo != nullptr && strcasecmp(algo, "Tree") == 0 &&
         proto != nullptr && strcasecmp(proto, "Simple") == 0;
}

// Small integers, so float and bf16 sums over up to 64 ranks are exact.
double inputValue(int rank, size_t i) {
  return static_cast<double>((rank + i) % kPatternMod);
}

double biasValue(size_t i) {
  return static_cast<double>(i % kPatternMod);
}

// The bias is folded in once, with the same op as the reduction across ranks.
double expectedValue(int nranks, size_t i, ncclRedOp_t op) {
  double acc = biasValue(i);
  for (int r = 0; r < nranks; ++r) {
    const double v = inputValue(r, i);
    acc = op == ncclMax ? std::max(acc, v) : acc + v;
  }
  return acc;
}

template <typename T>
T fromDouble(double v) {
  return static_cast<T>(static_cast<float>(v));
}

// Archs that build the bias kernels (rcclIsArchSupportedForFunc).
bool biasSupported(const char* arch) {
  return strncmp(arch, "gfx942", 6) == 0 || strncmp(arch, "gfx950", 6) == 0 ||
         strncmp(arch, "gfx1250", 7) == 0;
}

const char* opName(ncclRedOp_t op) {
  return op == ncclMax ? "max" : "sum";
}

}  // namespace

class AllReduceBiasMPITest : public MPITestBase {
 protected:
  void SetUp() override {
    MPITestBase::SetUp();
    const std::string mask = std::to_string(ncclProfileGroup | ncclProfileColl);
    maskGuard_ = std::make_unique<MPIHelpers::MpiEnvGuard>(
        "RCCL_TEST_KCH_EVENT_MASK", mask.c_str());
    recorder_.Load();
    notForcedReason_ = mpiCoordinatedSkipReason(
        !treeSimpleForcedAtLaunch(),
        "NCCL_ALGO=Tree NCCL_PROTO=Simple are not set at launch; this suite "
        "checks forced Tree + Simple");
  }

  void TearDown() override {
    MPITestBase::TearDown();
    recorder_.Unload();
    maskGuard_.reset();
  }

  // Under forced Tree + Simple on 2+ nodes a missing Tree path is a bug, so this fails rather than skips.
  void createTreeComm() {
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    comm_ = getActiveCommunicator();
    stream_ = getActiveStream();
    const std::string notLoaded = recorder_.NotLoadedOnAnyRank();
    ASSERT_TRUE(notLoaded.empty()) << notLoaded;
    const float bw =
        comm_->bandwidths[ncclFuncAllReduce][NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE];
    std::ostringstream local;
    if (bw <= 0) {
      local << "tuning disables Tree/Simple for AllReduce on " << comm_->nNodes
            << " node(s), " << comm_->nRanks << " ranks";
    }
    const std::string why =
        mpiCoordinatedSkipReason(bw <= 0, local.str().c_str());
    ASSERT_TRUE(why.empty()) << why;
    TEST_INFO("AllReduce TREE/SIMPLE bandwidth %.2f, nNodes %d, nRanks %d", bw,
              comm_->nNodes, comm_->nRanks);
  }

  // Empty when the records since `from` hold one AllReduce Coll on TREE/SIMPLE.
  std::string checkAlgo(size_t from) {
    std::vector<RcclKchRecord> recs = recorder_.Snapshot();
    int colls = 0;
    std::ostringstream why;
    for (size_t i = from; i < recs.size(); ++i) {
      const RcclKchRecord& r = recs[i];
      if (r.type != ncclProfileColl) {
        continue;
      }
      ++colls;
      if (strcmp(r.func, "AllReduce") != 0) {
        why << " func=" << r.func;
      } else if (strcmp(r.algo, "TREE") != 0 ||
                 strcmp(r.proto, "SIMPLE") != 0) {
        why << " algo=" << r.algo << " proto=" << r.proto;
      }
    }
    if (colls != 1) {
      why << " " << colls << " Coll events, expected 1";
    }
    return why.str();
  }

  // Returns false only when a rank could not run the call; wrong data or algo counts as a local failure.
  template <typename T>
  bool allReduceWithBias(size_t count, ncclRedOp_t op) {
    const int nranks = MPIEnvironment::world_size;
    const int rank = MPIEnvironment::world_rank;
    std::ostringstream what;
    what << "AllReduceWithBias " << getTypeName<T>() << " " << opName(op)
         << " count=" << count;
    const size_t bytes = count * sizeof(T);
    RCCLTestGuards::DeviceBufferAutoGuard send;
    RCCLTestGuards::DeviceBufferAutoGuard recv;
    RCCLTestGuards::DeviceBufferAutoGuard bias;
    bool failed = hipMalloc(send.ptr(), bytes) != hipSuccess ||
                  hipMalloc(recv.ptr(), bytes) != hipSuccess ||
                  hipMalloc(bias.ptr(), bytes) != hipSuccess;
    if (!failed) {
      failed =
          hipMemsetAsync(recv.get(), kSentinelByte, bytes, stream_) !=
              hipSuccess ||
          hipStreamSynchronize(stream_) != hipSuccess ||
          initializeBufferWithPattern<T>(send.get(), count, [&](size_t i) {
            return fromDouble<T>(inputValue(rank, i));
          }) != hipSuccess ||
          initializeBufferWithPattern<T>(bias.get(), count, [](size_t i) {
            return fromDouble<T>(biasValue(i));
          }) != hipSuccess;
    }
    if (MPIHelpers::anyRankTrue(failed)) {
      ADD_FAILURE() << what.str()
                    << ": buffer setup failed on at least one rank";
      return false;
    }

    const size_t from = recorder_.Snapshot().size();
    // A failed local launch skips the wait, but its peers stay in the collective until the timeout.
    const bool ok =
        ncclAllReduceWithBias(send.get(), recv.get(), count,
                              getNcclDataType<T>(), op, comm_, stream_,
                              bias.get()) == ncclSuccess &&
        hipStreamSynchronize(stream_) == hipSuccess;
    if (MPIHelpers::anyRankTrue(!ok)) {
      ADD_FAILURE() << what.str() << ": collective failed on at least one rank";
      return false;
    }
    const std::string algo = checkAlgo(from);
    if (!algo.empty()) {
      ADD_FAILURE() << what.str() << ":" << algo;
      ++localFailures_;
    }
    size_t idx = 0;
    T exp{};
    T act{};
    auto expected = [&](size_t i) {
      return fromDouble<T>(expectedValue(nranks, i, op));
    };
    if (!verifyBufferData<T>(recv.get(), count, expected, 0, 0.0, &idx, &exp,
                             &act)) {
      ADD_FAILURE() << what.str() << ": element " << idx << " expected "
                    << static_cast<float>(exp) << " got "
                    << static_cast<float>(act);
      ++localFailures_;
    }
    ++calls_;
    return true;
  }

  template <typename T>
  bool runMatrix() {
    for (size_t count : kCounts) {
      for (ncclRedOp_t op : kOps) {
        if (!allReduceWithBias<T>(count, op)) {
          return false;
        }
      }
    }
    return true;
  }

  ProfilerRecorder recorder_;
  std::unique_ptr<MPIHelpers::MpiEnvGuard> maskGuard_;
  ncclComm_t comm_ = nullptr;
  hipStream_t stream_ = nullptr;
  std::string notForcedReason_;
  int localFailures_ = 0;
  size_t calls_ = 0;
};

// Sum and max with bias, float and bf16, take Tree + Simple across nodes and are exact.
TEST_F(AllReduceBiasMPITest, TreeSimple) {
  RECORDER_REQUIRE(recorder_);
  if (!notForcedReason_.empty()) {
    GTEST_SKIP() << notForcedReason_;
  }
  SKIP_UNLESS_MPI_PREREQS(2, MPITestConstants::kNoProcessLimit,
                          MPITestConstants::kNoPowerOfTwoRequired, kMinNodes);
  ASSERT_NO_FATAL_FAILURE(createTreeComm());
  const std::string noBias = mpiCoordinatedSkipReason(
      !biasSupported(comm_->archName),
      "ncclAllReduceWithBias needs gfx942, gfx950 or gfx1250");
  if (!noBias.empty()) {
    GTEST_SKIP() << noBias;
  }
  ASSERT_TRUE(runMatrix<float>() && runMatrix<hip_bfloat16>());
  EXPECT_EQ(kNumTypes * kNumCounts * kNumOps, calls_)
      << "not every collective ran";
  EXPECT_FALSE(MPIHelpers::anyRankTrue(localFailures_ != 0))
      << localFailures_ << " check(s) failed on this rank; other ranks may "
      << "report theirs";
}

#endif  // MPI_TESTS_ENABLED
