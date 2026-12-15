/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define NCCL_HOSTLIB_ONLY
#include "nccl_device.h"
#undef NCCL_HOSTLIB_ONLY
#include "reshard_internal.h"
#include "staging_buffer.h"
#include "reshard_call_setup.h"
#include "reshard_split.h"

namespace {

class DevCommCacheTest : public ::testing::Test {
protected:
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;
  int savedCapacity = 0;
  std::string savedEnv;
  bool hadEnv = false;

  void SetUp() override {
    ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
    packStagingSynchronize();
    reshardSplitSynchronizeCommBLanes();
    cacheFinalize();
    reshardSplitCommFinalize();
    reshardClearResourceQuarantine();
    savedCapacity = gReshardDevCommCacheCapacity;
    const char* value = getenv("NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY");
    if (value != nullptr) { hadEnv = true; savedEnv = value; }
    gReshardDevCommCacheCapacity = 2;
    int devices[] = {0};
    ASSERT_EQ(ncclSuccess, ncclCommInitAll(&comm, 1, devices));
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }

  void TearDown() override {
    reshardSplitSynchronizeCommBLanes();
    cacheFinalize();
    reshardSplitCommFinalize();
    reshardClearResourceQuarantine();
    gReshardDevCommCacheCapacity = savedCapacity;
    if (hadEnv) setenv("NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY", savedEnv.c_str(), 1);
    else unsetenv("NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY");
    if (stream != nullptr) cudaStreamDestroy(stream);
    if (comm != nullptr) ncclCommDestroy(comm);
  }

  ncclResult_t acquire(int contexts) {
    ncclDevComm dev{};
    ReshardDevCommUse use;
    ncclResult_t result = reshardGetOrCreateDevComm(comm, 0, 0, 0, RESHARD_DEVCOMM_BARRIER_NONE,
                                                    contexts, stream, &dev, &use);
    return result == ncclSuccess ? reshardRecordDevCommUse(&use, stream) : result;
  }
};

TEST_F(DevCommCacheTest, CapacityFailurePreservesExistingEntriesAndHitsStillWork) {
  ASSERT_EQ(ncclSuccess, acquire(1));
  ASSERT_EQ(ncclSuccess, acquire(2));
  const ReshardDevCommCacheKey first{comm, 0, 0, 0, 1, NCCL_GIN_CONNECTION_FULL, RESHARD_DEVCOMM_BARRIER_NONE};
  const ReshardDevCommCacheKey second{comm, 0, 0, 0, 2, NCCL_GIN_CONNECTION_FULL, RESHARD_DEVCOMM_BARRIER_NONE};
  ncclDevComm* firstEntry = findCachedDevComm(first);
  ncclDevComm* secondEntry = findCachedDevComm(second);
  ASSERT_NE(nullptr, firstEntry);
  ASSERT_NE(nullptr, secondEntry);
  EXPECT_EQ(ncclInvalidUsage, acquire(3));
  const std::string error = ncclM2nGetLastError();
  EXPECT_NE(std::string::npos, error.find("runtime eviction is disabled"));
  EXPECT_NE(std::string::npos, error.find("NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY"));
  EXPECT_EQ(firstEntry, findCachedDevComm(first));
  EXPECT_EQ(secondEntry, findCachedDevComm(second));
  EXPECT_EQ(ncclSuccess, acquire(1));
  EXPECT_EQ(ncclSuccess, acquire(2));
}

TEST_F(DevCommCacheTest, PendingReservationsConsumeCapacityAndReleaseOnFailure) {
  ReshardDevCommCacheReservation first;
  ASSERT_EQ(ncclSuccess, reserveDevCommCacheEntry(&first));
  int released = -1;
  {
    ReshardDevCommCacheReservation pending;
    ASSERT_EQ(ncclSuccess, reserveDevCommCacheEntry(&pending));
    released = pending.index;
    EXPECT_NE(first.index, pending.index);
    ReshardDevCommCacheReservation rejected;
    EXPECT_EQ(ncclInvalidUsage, reserveDevCommCacheEntry(&rejected));
    EXPECT_EQ(-1, rejected.index);
  }
  ReshardDevCommCacheReservation retry;
  ASSERT_EQ(ncclSuccess, reserveDevCommCacheEntry(&retry));
  EXPECT_EQ(released, retry.index);
}

TEST_F(DevCommCacheTest, EnvironmentCanIncreaseCapacityWithoutChangingSplitLimits) {
  ASSERT_EQ(0, setenv("NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY", "128", 1));
  applyReshardEnv();
  ASSERT_EQ(128, gReshardDevCommCacheCapacity);
  EXPECT_EQ(64, MAX_DEVCOMM_CACHE_ENTRIES);
  std::vector<std::unique_ptr<ReshardDevCommCacheReservation>> entries;
  for (int i = 0; i < 128; i++) {
    auto entry = std::make_unique<ReshardDevCommCacheReservation>();
    ASSERT_EQ(ncclSuccess, reserveDevCommCacheEntry(entry.get()));
    entries.push_back(std::move(entry));
  }
  ReshardDevCommCacheReservation rejected;
  EXPECT_EQ(ncclInvalidUsage, reserveDevCommCacheEntry(&rejected));
}

TEST_F(DevCommCacheTest, AllocatedCapacityDoesNotChangeWithinEpoch) {
  gReshardDevCommCacheCapacity = 1;
  ReshardDevCommCacheReservation first;
  ASSERT_EQ(ncclSuccess, reserveDevCommCacheEntry(&first));
  gReshardDevCommCacheCapacity = 128;
  ReshardDevCommCacheReservation rejected;
  EXPECT_EQ(ncclInvalidUsage, reserveDevCommCacheEntry(&rejected));
}

TEST_F(DevCommCacheTest, InvalidCapacityEnvironmentDoesNotReplaceCurrentValue) {
  for (const char* value : {"0", "-1", "garbage", "2147483648"}) {
    ASSERT_EQ(0, setenv("NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY", value, 1));
    applyReshardEnv();
    EXPECT_EQ(2, gReshardDevCommCacheCapacity);
  }
}

class PipeControlSlotsTest : public DevCommCacheTest {
protected:
  int savedSlots = 0;
  std::string savedSlotsEnv;
  bool hadSlotsEnv = false;
  ReshardLogLevel savedLogLevel = RESHARD_LOG_WARN;
  std::string savedLogLevelEnv;
  bool hadLogLevelEnv = false;

  void SetUp() override {
    DevCommCacheTest::SetUp();
    savedSlots = gReshardPipeControlSlots;
    const char* value = getenv("NCCL_RESHARD_PIPE_CONTROL_SLOTS");
    if (value != nullptr) { hadSlotsEnv = true; savedSlotsEnv = value; }
    savedLogLevel = reshardGetLogLevel();
    value = getenv("NCCL_RESHARD_LOG_LEVEL");
    if (value != nullptr) { hadLogLevelEnv = true; savedLogLevelEnv = value; }
  }

  void TearDown() override {
    gReshardPipeControlSlots = savedSlots;
    if (hadSlotsEnv) setenv("NCCL_RESHARD_PIPE_CONTROL_SLOTS", savedSlotsEnv.c_str(), 1);
    else unsetenv("NCCL_RESHARD_PIPE_CONTROL_SLOTS");
    if (hadLogLevelEnv) setenv("NCCL_RESHARD_LOG_LEVEL", savedLogLevelEnv.c_str(), 1);
    else unsetenv("NCCL_RESHARD_LOG_LEVEL");
    reshardSetLogLevel(savedLogLevel);
    DevCommCacheTest::TearDown();
  }
};

TEST_F(PipeControlSlotsTest, EnvironmentAcceptsMaximumAndIgnoresLargerValues) {
  gReshardPipeControlSlots = 7;
  ASSERT_EQ(0, setenv("NCCL_RESHARD_PIPE_CONTROL_SLOTS", "256", 1));
  applyReshardEnv();
  EXPECT_EQ(256, gReshardPipeControlSlots);
  EXPECT_EQ(256, STAGING_PIPE_MAX_CONTROL_SLOTS);

  gReshardPipeControlSlots = 7;
  ASSERT_EQ(0, setenv("NCCL_RESHARD_PIPE_CONTROL_SLOTS", "257", 1));
  // The warning is the only output checked, and applyReshardEnv reapplies NCCL_RESHARD_LOG_LEVEL.
  ASSERT_EQ(0, setenv("NCCL_RESHARD_LOG_LEVEL", "WARN", 1));
  testing::internal::CaptureStdout();
  applyReshardEnv();
  const std::string out = testing::internal::GetCapturedStdout();
  EXPECT_EQ(7, gReshardPipeControlSlots);
  EXPECT_NE(std::string::npos, out.find("ignoring NCCL_RESHARD_PIPE_CONTROL_SLOTS=257"));
}

TEST_F(PipeControlSlotsTest, NewSignatureFailsOnceSlotsAreExhausted) {
  gReshardPipeControlSlots = 2;
  ReshardStagingPipeSignature signatures[3] = {};
  for (int i = 0; i < 3; i++) signatures[i].tensorSignature.srcNdims = i + 1;
  int slot = -1;
  ASSERT_EQ(ncclSuccess, reshardGetOrCreatePersistentControlSlot(comm, signatures[0], 0, &slot));
  EXPECT_EQ(0, slot);
  ASSERT_EQ(ncclSuccess, reshardGetOrCreatePersistentControlSlot(comm, signatures[1], 0, &slot));
  EXPECT_EQ(1, slot);
  EXPECT_EQ(ncclInvalidArgument, reshardGetOrCreatePersistentControlSlot(comm, signatures[2], 0, &slot));
  EXPECT_NE(std::string::npos, std::string(ncclM2nGetLastError()).find("PIPE persistent control slots exhausted"));
  ASSERT_EQ(ncclSuccess, reshardGetOrCreatePersistentControlSlot(comm, signatures[0], 0, &slot));
  EXPECT_EQ(0, slot);
}

struct ReleaseGate {
  cudaStream_t stream = nullptr;
  std::atomic<bool> open{false};
  ~ReleaseGate() {
    open.store(true, std::memory_order_release);
    cudaStreamSynchronize(stream);
  }
};

void CUDART_CB waitForGate(void* data) {
  auto* gate = static_cast<ReleaseGate*>(data);
  while (!gate->open.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

TEST_F(DevCommCacheTest, TeardownDrainWaitsForAllExistingLaneEvents) {
  cudaEvent_t blocked = nullptr, complete = nullptr;
  ASSERT_EQ(cudaSuccess, cudaEventCreateWithFlags(&blocked, cudaEventDisableTiming));
  ASSERT_EQ(cudaSuccess, cudaEventCreateWithFlags(&complete, cudaEventDisableTiming));
  reshardSplitSetLaneCompletionForTest(0, blocked);
  reshardSplitSetLaneCompletionForTest(1, complete);
  ReleaseGate gate;
  gate.stream = stream;
  ASSERT_EQ(cudaSuccess, cudaLaunchHostFunc(stream, waitForGate, &gate));
  ASSERT_EQ(cudaSuccess, cudaEventRecord(blocked, stream));
  ASSERT_EQ(cudaSuccess, cudaEventRecord(complete, nullptr));
  std::atomic<bool> started{false}, drained{false};
  std::thread waiter([&] {
    cudaSetDevice(0);
    started.store(true, std::memory_order_release);
    reshardSplitSynchronizeCommBLanes();
    drained.store(true, std::memory_order_release);
  });
  while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_FALSE(drained.load(std::memory_order_acquire));
  gate.open.store(true, std::memory_order_release);
  waiter.join();
  EXPECT_TRUE(drained.load(std::memory_order_acquire));
  EXPECT_FALSE(reshardResourcesNeedQuarantine());
}

TEST_F(DevCommCacheTest, MultiBucketFallbackReturnsBeforeSplitSetup) {
  const ReshardCopyAlgorithm copy = gReshardCopyAlgorithm;
  const int buckets = gReshardStagingBucketCount;
  gReshardCopyAlgorithm = RESHARD_COPY_ALGO_PACK;
  gReshardStagingBucketCount = 2;
  int dims[] = {1, 1};
  ncclMesh_t src = NCCL_M2N_MESH_INITIALIZER, dst = NCCL_M2N_MESH_INITIALIZER;
  src.ndims = dst.ndims = 2;
  src.dims = dst.dims = dims;
  dst.startRank = 1;
  ReshardSplitComms split{};
  EXPECT_EQ(ncclSuccess, reshardGetOrCreateSplitComms(comm, &src, &dst, 1, 1, false, 1, stream, &split));
  EXPECT_FALSE(split.active);
  EXPECT_EQ(nullptr, split.commA);
  EXPECT_EQ(nullptr, split.commB);
  gReshardCopyAlgorithm = copy;
  gReshardStagingBucketCount = buckets;
}

TEST_F(DevCommCacheTest, StagingPoolCapsEntriesPerGpu) {
  StagingBufferState* state = nullptr;
  for (int i = 0; i < MAX_STAGING_BUFFER_ENTRIES_PER_GPU; ++i) stagingBufferPoolAddPlaceholderForTest(0);
  EXPECT_EQ(ncclSystemError, ensureStagingBufferPool(comm, 1, stream, 1, 1, 1, false, &state));
  EXPECT_EQ(nullptr, state);

  // The same number of entries on another GPU leaves room on this one.
  cacheFinalize();
  for (int i = 0; i < MAX_STAGING_BUFFER_ENTRIES_PER_GPU; ++i) stagingBufferPoolAddPlaceholderForTest(1);
  ASSERT_EQ(ncclSuccess, ensureStagingBufferPool(comm, 1, stream, 1, 1, 1, false, &state));
  EXPECT_NE(nullptr, state);
  EXPECT_EQ(ncclSuccess, stagingBufferPoolRecordEvent(comm, 1, stream));
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
}

// An explicit channel size gives Host-RMA PIPE a non-adaptive pool, so its capacity must not come from the
// first call: a plan with more edge colors than that capacity fails and a smaller one runs, in either order.
TEST_F(DevCommCacheTest, HostRmaChannelSizePoolIgnoresCallOrder) {
  if (getenv("NCCL_RESHARD_STAGING_NUM_CHANNELS") != nullptr) {
    GTEST_SKIP() << "NCCL_RESHARD_STAGING_NUM_CHANNELS is set";
  }
  const ReshardCopyAlgorithm savedCopy = gReshardCopyAlgorithm;
  const ReshardPipeNetMode savedNetMode = gReshardPipeNetMode;
  const char* savedSize = getenv("NCCL_RESHARD_STAGING_CHANNEL_SIZE");
  const std::string savedSizeValue = savedSize != nullptr ? savedSize : "";
  gReshardCopyAlgorithm = RESHARD_COPY_ALGO_PIPE;
  gReshardPipeNetMode = RESHARD_PIPE_NET_HOST_RMA;
  setenv("NCCL_RESHARD_STAGING_CHANNEL_SIZE", std::to_string(64ULL << 20).c_str(), 1);
  resolveReshardStagingRuntimeConfig();

  const int few = 4;
  const int many = 16;
  const int capacity = stagingPoolCapacityChannels(true, true, few);
  EXPECT_EQ(capacity, stagingPoolCapacityChannels(true, true, many));
  EXPECT_LT(capacity, many);
  for (bool manyFirst : {false, true}) {
    SCOPED_TRACE(manyFirst ? "16 channels first" : "4 channels first");
    cacheFinalize();
    for (int active : {manyFirst ? many : few, manyFirst ? few : many}) {
      StagingBufferState* state = nullptr;
      const ncclResult_t r =
        ensureStagingBufferPool(comm, 1, stream, active, stagingPoolCapacityChannels(true, true, active), 1, false,
                                &state);
      if (active == many) {
        EXPECT_NE(ncclSuccess, r);
        EXPECT_EQ(nullptr, state);
        continue;
      }
      ASSERT_EQ(ncclSuccess, r);
      ASSERT_NE(nullptr, state);
      EXPECT_EQ(few, state->numChannels);
      EXPECT_EQ(ncclSuccess, stagingBufferPoolRecordEvent(comm, 1, stream));
    }
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
  }

  if (savedSize != nullptr) setenv("NCCL_RESHARD_STAGING_CHANNEL_SIZE", savedSizeValue.c_str(), 1);
  else unsetenv("NCCL_RESHARD_STAGING_CHANNEL_SIZE");
  gReshardCopyAlgorithm = savedCopy;
  gReshardPipeNetMode = savedNetMode;
  resolveReshardStagingRuntimeConfig();
}

// A zeroed pool slot already reads as GPU 0, so only a comm on another GPU shows that real entries count against
// their own GPU.
TEST_F(DevCommCacheTest, StagingPoolCountsRealEntriesOnTheirGpu) {
  int deviceCount = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&deviceCount));
  if (deviceCount < 2) GTEST_SKIP() << "needs two GPUs";

  ncclComm_t comm1 = nullptr;
  cudaStream_t stream1 = nullptr;
  int devices[] = {1};
  ASSERT_EQ(ncclSuccess, ncclCommInitAll(&comm1, 1, devices));
  ASSERT_EQ(cudaSuccess, cudaSetDevice(1));
  ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));

  StagingBufferState* state = nullptr;
  EXPECT_EQ(ncclSuccess, ensureStagingBufferPool(comm1, 1, stream1, 1, 1, 1, false, &state));
  EXPECT_EQ(ncclSuccess, stagingBufferPoolRecordEvent(comm1, 1, stream1));
  for (int i = 1; i < MAX_STAGING_BUFFER_ENTRIES_PER_GPU; ++i) stagingBufferPoolAddPlaceholderForTest(1);
  state = nullptr;
  EXPECT_EQ(ncclSystemError, ensureStagingBufferPool(comm1, 2, stream1, 1, 1, 1, false, &state));
  EXPECT_EQ(nullptr, state);

  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream1));
  cacheFinalize();
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream1));
  EXPECT_EQ(ncclSuccess, ncclCommDestroy(comm1));
  EXPECT_EQ(cudaSuccess, cudaSetDevice(0));
}

} // namespace
