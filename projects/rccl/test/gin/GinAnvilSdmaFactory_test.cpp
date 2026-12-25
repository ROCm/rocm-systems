/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Suite F: SDMA factory unit tests (real HSA/KFD queue setup, HW-dependent).
// Exercises gin_anvil_sdma_probe/create/destroy against real SDMA hardware.
// Calls the factory C API directly — does not go through the RCCL GIN plugin
// layer (see Suite G for plugin vtable tests).
// Validation tests (null args, bad ranks) run on any machine; queue creation
// tests skip via GTEST_SKIP when probe() fails (no GPU or SDMA unavailable).

#include "gin/gin_anvil_queue_plan.h"
#include "gin/gin_anvil_sdma_factory.h"
#include "gin/gin_anvil_sdma_host_inc.h"
#include "nccl_device/gin/anvil_sdma/gin_anvil_sdma_device_host_common.h"
#include "sdma/anvil.hpp"

#include "../common/ScopedEnv.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

// Stubs: gin_anvil_sdma_factory.cc uses WARN() which references these.
// Self-contained test — no librccl.so link — so provide no-op fallbacks.
#include "debug.h"
uint32_t ncclDebugLevelMask = 0;
uint64_t ncclDebugMask = 0;
thread_local int ncclDebugNoWarn = 0;
void ncclDebugLog(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}

// Defined in rocmwrap.cc in the real build; referenced by common/EnvVars.cpp's
// GPU probe. This binary never needs cuMem, so report it unsupported.
int ncclCuMemRuntimeSupported() { return 0; }

using RcclUnitTesting::ScopedEnv;

namespace {

// Once armed, the next hipGetDeviceCount runs g_onDeviceCount. With Anvil already initialized, the
// only such call in gin_anvil_sdma_create sits between its placement snapshot and its plan.
std::atomic<bool> g_onDeviceCountArmed{false};
std::function<void()> g_onDeviceCount;

}  // namespace

extern "C" hipError_t hipGetDeviceCount(int* count) {
  using Fn = hipError_t (*)(int*);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipGetDeviceCount"));
  const hipError_t err = real(count);
  if (g_onDeviceCountArmed.exchange(false)) g_onDeviceCount();
  return err;
}

namespace {

int mockAllgatherFail(void*, void*, size_t) { return -1; }

// Mock allgather callbacks receive nRanks via the context pointer (cast to
// intptr_t). bytes_per_rank is the per-rank element size
// (sizeof(gin_anvil_sdma_peer_t)), not the total buffer size — nRanks cannot be
// derived from it.

constexpr uint64_t kHostA = 0xA0A0;

// The record the factory filled in before calling allgather.
const gin_anvil_sdma_peer_t* ownRecord(const gin_anvil_sdma_peer_t* peers, int nRanks) {
  for (int i = 0; i < nRanks; ++i) {
    if (peers[i].device_id >= 0) return &peers[i];
  }
  return nullptr;
}

int mockAllgatherLeaveInvalidPeer(void* ctx, void* buf, size_t) {
  const int nRanks = static_cast<int>(reinterpret_cast<intptr_t>(ctx));
  auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
  for (int i = 0; i < nRanks; ++i) {
    if (i == 1) peers[i].device_id = -1;
  }
  return 0;
}

int mockAllgatherFillDevices(void* ctx, void* buf, size_t) {
  const int nRanks = static_cast<int>(reinterpret_cast<intptr_t>(ctx));
  auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
  const gin_anvil_sdma_peer_t* self = ownRecord(peers, nRanks);
  const uint64_t host = self ? self->host_id : 0;
  for (int i = 0; i < nRanks; ++i) {
    if (peers[i].device_id < 0) peers[i] = gin_anvil_sdma_peer_t{i, 0, host};
  }
  return 0;
}

// Every other rank sits on another host and reports g_remoteDevice, an ordinal on
// its own host that need not exist here.
int g_remoteDevice = 0;
int mockAllgatherRemoteHost(void* ctx, void* buf, size_t) {
  const int nRanks = static_cast<int>(reinterpret_cast<intptr_t>(ctx));
  auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
  const gin_anvil_sdma_peer_t* self = ownRecord(peers, nRanks);
  const uint64_t host = self ? self->host_id : 0;
  for (int i = 0; i < nRanks; ++i) {
    if (peers[i].device_id < 0) peers[i] = gin_anvil_sdma_peer_t{g_remoteDevice, 0, host + 1};
  }
  return 0;
}

// Rank i (other than the caller) reports g_peerTable[i]: an ordinal and an offset added to the
// caller's host id, so an offset of 0 is a peer on this host.
struct PeerSpec {
  int device;
  uint64_t hostOffset;
};
std::vector<PeerSpec> g_peerTable;
int mockAllgatherPeerTable(void* ctx, void* buf, size_t) {
  const int nRanks = static_cast<int>(reinterpret_cast<intptr_t>(ctx));
  auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
  const gin_anvil_sdma_peer_t* self = ownRecord(peers, nRanks);
  const uint64_t host = self ? self->host_id : 0;
  for (int i = 0; i < nRanks; ++i) {
    if (peers[i].device_id < 0) {
      const PeerSpec& s = g_peerTable[static_cast<size_t>(i)];
      peers[i] = gin_anvil_sdma_peer_t{s.device, 0, host + s.hostOffset};
    }
  }
  return 0;
}

int mockAllgatherDevice0AtRank1(void* ctx, void* buf, size_t) {
  const int nRanks = static_cast<int>(reinterpret_cast<intptr_t>(ctx));
  auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
  const gin_anvil_sdma_peer_t* self = ownRecord(peers, nRanks);
  const uint64_t host = self ? self->host_id : 0;
  for (int rank = 0; rank < nRanks; ++rank) {
    if (peers[rank].device_id < 0) peers[rank] = gin_anvil_sdma_peer_t{rank == 0 ? 1 : rank, 0, host};
  }
  return 0;
}

struct CreateOut {
  gin_anvil_sdma_handle_t handle{nullptr};
  void* gpu_handles{nullptr};
  uint64_t* sdma_dirty{nullptr};
};

void* mockCtx(int nRanks) { return reinterpret_cast<void*>(static_cast<intptr_t>(nRanks)); }

int tryCreate(int nRanks, int myRank, int deviceId, int (*allgather)(void*, void*, size_t),
              int num_channels, CreateOut* out, int remoteHostsOk = 0) {
  return gin_anvil_sdma_create(nRanks, myRank, deviceId, kHostA, remoteHostsOk, allgather, mockCtx(nRanks),
                               num_channels, &out->handle, &out->gpu_handles, &out->sdma_dirty);
}

void destroyOut(CreateOut* out) {
  if (out->handle) gin_anvil_sdma_destroy(out->handle);
  out->handle = nullptr;
  out->gpu_handles = nullptr;
  out->sdma_dirty = nullptr;
}

std::vector<void*> readTable(const CreateOut& out, int count) {
  std::vector<void*> table(count, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(hipMemcpy(table.data(), out.gpu_handles, count * sizeof(void*), hipMemcpyDeviceToHost),
            hipSuccess);
  return table;
}

bool hasXgmiPeerAccess(int peer) {
  int canAccess = 0;
  uint32_t linkType = 0;
  uint32_t hopCount = 0;
  const hipError_t peerStatus = hipDeviceCanAccessPeer(&canAccess, 0, peer);
  EXPECT_EQ(peerStatus, hipSuccess);
  if (peerStatus != hipSuccess || !canAccess) return false;
  const hipError_t linkStatus = hipExtGetLinkTypeAndHopCount(0, peer, &linkType, &hopCount);
  EXPECT_EQ(linkStatus, hipSuccess);
  return linkStatus == hipSuccess && linkType == HSA_AMD_LINK_INFO_TYPE_XGMI;
}

// Whether this GPU's SDMA engines fit two remote queue sets beside the self queue. With fewer, two
// remote GPUs correctly share one set (see Create_RemoteGpusShareQueuesPastTheEngineCount).
bool twoRemoteQueueSetsFit() {
  return ginAnvilRemoteQueueSets(/*localQueueSets=*/1, /*remoteGpus=*/2, /*numChannels=*/1,
                                 sdma_anvil::anvil.sdmaEngineCount()) >= 2;
}

class GinAnvilSdmaFactoryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int ndev = 0;
    hipError_t err = hipGetDeviceCount(&ndev);
    if (err == hipErrorNoDevice || ndev < 1) return;
    ASSERT_EQ(err, hipSuccess);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    // Queues outlive each case in the process-global singleton. Past the engine count remote GPUs
    // share queues, so on a GPU with few engines (6 per MI450 DPX partition) queues left by earlier
    // cases would decide whether a new remote GPU gets a queue of its own.
    sdma_anvil::anvil.disconnect();
  }
};

}  // namespace

// F1: probe returns 0 or 1 depending on HIP + Anvil init.
TEST_F(GinAnvilSdmaFactoryTest, Probe_ReturnsZeroOrOne) {
  const int rc = gin_anvil_sdma_probe();
  EXPECT_TRUE(rc == 0 || rc == 1);
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
    EXPECT_EQ(rc, 0);
  }
}

// F2: null / invalid output and rank arguments.
TEST_F(GinAnvilSdmaFactoryTest, Create_NullOutParams) {
  CreateOut out{};
  EXPECT_EQ(gin_anvil_sdma_create(1, 0, 0, kHostA, 0, mockAllgatherFillDevices, mockCtx(1), 1,
                                  nullptr, &out.gpu_handles, &out.sdma_dirty),
            -1);
  EXPECT_EQ(gin_anvil_sdma_create(1, 0, 0, kHostA, 0, mockAllgatherFillDevices, mockCtx(1), 1, &out.handle,
                                  nullptr, &out.sdma_dirty),
            -1);
  EXPECT_EQ(gin_anvil_sdma_create(1, 0, 0, kHostA, 0, mockAllgatherFillDevices, mockCtx(1), 1, &out.handle,
                                  &out.gpu_handles, nullptr),
            -1);
  EXPECT_EQ(gin_anvil_sdma_create(1, 0, 0, kHostA, 0, nullptr, mockCtx(1), 1, &out.handle, &out.gpu_handles,
                                  &out.sdma_dirty),
            -1);
}

TEST_F(GinAnvilSdmaFactoryTest, Create_InvalidRankArgs) {
  CreateOut out{};
  EXPECT_EQ(tryCreate(0, 0, 0, mockAllgatherFillDevices, 1, &out), -1);
  EXPECT_EQ(tryCreate(2, -1, 0, mockAllgatherFillDevices, 1, &out), -1);
  EXPECT_EQ(tryCreate(2, 2, 0, mockAllgatherFillDevices, 1, &out), -1);
}

// F3: allgather failure.
TEST_F(GinAnvilSdmaFactoryTest, Create_AllgatherFail) {
  CreateOut out{};
  EXPECT_EQ(tryCreate(2, 0, 0, mockAllgatherFail, 1, &out), -1);
  EXPECT_EQ(out.handle, nullptr);
}

// F4: post-allgather invalid device id.
TEST_F(GinAnvilSdmaFactoryTest, Create_InvalidPeerDev) {
  CreateOut out{};
  EXPECT_EQ(tryCreate(2, 0, 0, mockAllgatherLeaveInvalidPeer, 1, &out), -1);
  EXPECT_EQ(out.handle, nullptr);
}

// F5–F7: success path (skipped when probe fails).
TEST_F(GinAnvilSdmaFactoryTest, Create_Success_1Rank) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed (no GPU or USE_SDMA off)";
  }

  CreateOut out{};
  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
  EXPECT_NE(out.handle, nullptr);
  EXPECT_NE(out.gpu_handles, nullptr);
  EXPECT_NE(out.sdma_dirty, nullptr);

  EXPECT_EQ(gin_anvil_sdma_get_n_ranks(out.handle), 1);
  EXPECT_EQ(gin_anvil_sdma_get_num_channels(out.handle), 1);
  EXPECT_GE(gin_anvil_sdma_get_channel_stride(out.handle), 0);
  EXPECT_LE(gin_anvil_sdma_get_channel_stride(out.handle), 1);

  uint64_t dirty = 0xDEADBEEFULL;
  ASSERT_EQ(hipMemcpy(&dirty, out.sdma_dirty, sizeof(dirty), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(dirty, 0ULL);

  destroyOut(&out);
}

TEST_F(GinAnvilSdmaFactoryTest, Create_NumChannelsClamp) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  CreateOut out{};
  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 0, &out), 0);
  EXPECT_EQ(gin_anvil_sdma_get_num_channels(out.handle), 1);
  destroyOut(&out);

  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 99, &out), 0);
  EXPECT_EQ(gin_anvil_sdma_get_num_channels(out.handle), 8);
  destroyOut(&out);
}

TEST_F(GinAnvilSdmaFactoryTest, SpreadChannels_Env) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  {
    ScopedEnv spread("NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS", "0");
    CreateOut out{};
    ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
    EXPECT_EQ(gin_anvil_sdma_get_channel_stride(out.handle), 0);
    destroyOut(&out);
  }

  {
    ScopedEnv spread("NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS", "1");
    CreateOut out{};
    ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
    EXPECT_EQ(gin_anvil_sdma_get_channel_stride(out.handle), 1);
    destroyOut(&out);
  }

  unsetenv("NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS");
  CreateOut outDefault{};
  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &outDefault), 0);
  EXPECT_EQ(gin_anvil_sdma_get_channel_stride(outDefault.handle), 1);
  destroyOut(&outDefault);
}

// F8: destroy null and valid.
TEST_F(GinAnvilSdmaFactoryTest, Destroy_NullAndValid) {
  gin_anvil_sdma_destroy(nullptr);
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  CreateOut out{};
  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
  destroyOut(&out);
}

// F9: getters on null handle.
TEST_F(GinAnvilSdmaFactoryTest, Getters_NullHandle) {
  EXPECT_EQ(gin_anvil_sdma_get_n_ranks(nullptr), 0);
  EXPECT_EQ(gin_anvil_sdma_get_num_channels(nullptr), 0);
  EXPECT_EQ(gin_anvil_sdma_get_channel_stride(nullptr), 0);
  const int* slots = reinterpret_cast<const int*>(0x1);
  int poolSize = -1;
  EXPECT_EQ(gin_anvil_sdma_get_split_plan(nullptr, &slots, &poolSize), 1);
  EXPECT_EQ(slots, nullptr);
  EXPECT_EQ(poolSize, 0);
  EXPECT_EQ(gin_anvil_sdma_get_split_peers(nullptr), nullptr);
}

// A queue per rank leaves every put whole.
TEST_F(GinAnvilSdmaFactoryTest, Create_QueuePerRankDoesNotSplitPuts) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  CreateOut out{};
  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
  const int* slots = reinterpret_cast<const int*>(0x1);
  int poolSize = -1;
  EXPECT_EQ(gin_anvil_sdma_get_split_plan(out.handle, &slots, &poolSize), 1);
  EXPECT_EQ(slots, nullptr);
  EXPECT_EQ(poolSize, 0);
  EXPECT_EQ(gin_anvil_sdma_get_split_plan(out.handle, nullptr, nullptr), 1);
  EXPECT_EQ(gin_anvil_sdma_get_split_peers(out.handle), nullptr);
  destroyOut(&out);
}

// F10: multi-channel loopback (exercises channel stride + multi-queue setup).
// Multi-rank and cross-device creation are covered by Create_MultiRankTable.
TEST_F(GinAnvilSdmaFactoryTest, Create_MultiChannel) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  CreateOut out{};
  ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 4, &out), 0);
  EXPECT_EQ(gin_anvil_sdma_get_n_ranks(out.handle), 1);
  EXPECT_EQ(gin_anvil_sdma_get_num_channels(out.handle), 4);
  EXPECT_GE(gin_anvil_sdma_get_channel_stride(out.handle), 0);
  EXPECT_LE(gin_anvil_sdma_get_channel_stride(out.handle), 1);
  destroyOut(&out);
}

namespace {
std::vector<void*> queueHandles(const CreateOut& out, int nRanks) {
  std::vector<void*> handles(static_cast<size_t>(nRanks), nullptr);
  EXPECT_EQ(hipMemcpy(handles.data(), out.gpu_handles, handles.size() * sizeof(void*), hipMemcpyDeviceToHost),
            hipSuccess);
  return handles;
}
}  // namespace

// In an MI450 fabric pod, a peer on another host reports an ordinal from its own
// host, which may not exist here or may equal this rank's own. Either way it gets
// a queue of its own: a queue is an in-order ring, and sharing this rank's would
// serialize its copies behind the self copies.
TEST_F(GinAnvilSdmaFactoryTest, Create_RemoteHostPeerGetsItsOwnQueue) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  for (int ordinal : {0, ndev + 1}) {
    SCOPED_TRACE("remote ordinal " + std::to_string(ordinal));
    g_remoteDevice = ordinal;
    CreateOut out{};
    ASSERT_EQ(tryCreate(2, 0, 0, mockAllgatherRemoteHost, 1, &out, /*remoteHostsOk=*/1), 0);
    EXPECT_EQ(gin_anvil_sdma_get_n_ranks(out.handle), 2);
    const std::vector<void*> h = queueHandles(out, 2);
    EXPECT_NE(h[0], nullptr);
    EXPECT_NE(h[1], nullptr);
    EXPECT_NE(h[1], h[0]);
    destroyOut(&out);
  }
}

// The 2P8G case: a peer on this host and a peer on another host with the same
// ordinal must not share a queue.
TEST_F(GinAnvilSdmaFactoryTest, Create_LocalAndRemotePeerWithTheSameOrdinalGetSeparateQueues) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  if (ndev < 2) GTEST_SKIP() << "needs a second local GPU for the same-host peer";
  g_peerTable = {{0, 0}, {1, 0}, {1, 0x10}};

  CreateOut out{};
  ASSERT_EQ(tryCreate(3, 0, 0, mockAllgatherPeerTable, 1, &out, /*remoteHostsOk=*/1), 0);
  const std::vector<void*> h = queueHandles(out, 3);
  EXPECT_NE(h[1], nullptr);
  EXPECT_NE(h[2], nullptr);
  EXPECT_NE(h[2], h[1]);
  EXPECT_NE(h[2], h[0]);
  destroyOut(&out);
}

TEST_F(GinAnvilSdmaFactoryTest, Create_RemotePeersOnDifferentHostsWithTheSameOrdinalGetSeparateQueues) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  if (!twoRemoteQueueSetsFit()) GTEST_SKIP() << "too few SDMA engines for two remote queue sets";
  g_peerTable = {{0, 0}, {1, 0x20}, {1, 0x21}};

  CreateOut out{};
  ASSERT_EQ(tryCreate(3, 0, 0, mockAllgatherPeerTable, 1, &out, /*remoteHostsOk=*/1), 0);
  const std::vector<void*> h = queueHandles(out, 3);
  EXPECT_NE(h[1], nullptr);
  EXPECT_NE(h[2], nullptr);
  EXPECT_NE(h[2], h[1]);
  destroyOut(&out);
}

// Two GPUs on the same remote host: the key must name the GPU as well as the host.
TEST_F(GinAnvilSdmaFactoryTest, Create_RemotePeersOnTheSameHostWithDifferentOrdinalsGetSeparateQueues) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  if (!twoRemoteQueueSetsFit()) GTEST_SKIP() << "too few SDMA engines for two remote queue sets";
  g_peerTable = {{0, 0}, {0, 0x40}, {1, 0x40}};

  CreateOut out{};
  ASSERT_EQ(tryCreate(3, 0, 0, mockAllgatherPeerTable, 1, &out, /*remoteHostsOk=*/1), 0);
  const std::vector<void*> h = queueHandles(out, 3);
  EXPECT_NE(h[1], nullptr);
  EXPECT_NE(h[2], nullptr);
  EXPECT_NE(h[2], h[1]);
  destroyOut(&out);
}

// Queues live in the process-global Anvil singleton and a later communicator
// reuses them, so a second create must not take more queues for the same peer.
TEST_F(GinAnvilSdmaFactoryTest, Create_RemotePeerQueueReusedByLaterCreate) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  g_peerTable = {{0, 0}, {3, 0x30}};

  const uint32_t before = sdma_anvil::anvil.queuesUsed();
  CreateOut first{};
  ASSERT_EQ(tryCreate(2, 0, 0, mockAllgatherPeerTable, 1, &first, /*remoteHostsOk=*/1), 0);
  const uint32_t afterFirst = sdma_anvil::anvil.queuesUsed();
  EXPECT_GT(afterFirst, before);
  CreateOut second{};
  ASSERT_EQ(tryCreate(2, 0, 0, mockAllgatherPeerTable, 1, &second, /*remoteHostsOk=*/1), 0);
  EXPECT_EQ(sdma_anvil::anvil.queuesUsed(), afterFirst);
  EXPECT_EQ(queueHandles(second, 2)[1], queueHandles(first, 2)[1]);
  destroyOut(&first);
  destroyOut(&second);
}

// A process driving two local GPUs in a pod: each reaches the same remote GPU
// through a queue on its own SDMA engines, so the second must not reuse the first's.
TEST_F(GinAnvilSdmaFactoryTest, Create_RemotePeerQueueIsPerLocalDevice) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  if (ndev < 2) GTEST_SKIP() << "needs two local GPUs";
  g_peerTable = {{0, 0}, {3, 0x50}};

  CreateOut onDev0{};
  ASSERT_EQ(tryCreate(2, 0, 0, mockAllgatherPeerTable, 1, &onDev0, /*remoteHostsOk=*/1), 0);
  const uint32_t afterDev0 = sdma_anvil::anvil.queuesUsed();
  CreateOut onDev1{};
  ASSERT_EQ(tryCreate(2, 0, 1, mockAllgatherPeerTable, 1, &onDev1, /*remoteHostsOk=*/1), 0);
  EXPECT_GT(sdma_anvil::anvil.queuesUsed(), afterDev0);
  const void* remoteFromDev1 = queueHandles(onDev1, 2)[1];
  EXPECT_NE(remoteFromDev1, nullptr);
  EXPECT_NE(remoteFromDev1, queueHandles(onDev0, 2)[1]);
  destroyOut(&onDev0);
  destroyOut(&onDev1);
}

// rocSHMEM's anvil_engine_map_gtest pins the engine-choice helpers; these pin
// that connect and connectRemotePeer feed them this process's live queue load. Earlier cases leave
// queues on the singleton, so the expected engine is computed from the load seen
// just before each connect rather than assumed.
TEST(AnvilEngineChoice, RemotePeerQueueGoesOnTheLeastLoadedUsableEngine) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  auto& anvil = sdma_anvil::anvil;
  const uint64_t keys[] = {0xE5C0000000000001ull, 0xE5C0000000000002ull};
  // The second connect's expected engine includes the first's queue in its load.
  for (uint64_t key : keys) {
    ASSERT_EQ(anvil.getRemotePeerQueue(key, 0), nullptr);
    const int expected = sdma_anvil::leastLoadedUsableEngine(anvil.queuesPerEngine());
    ASSERT_TRUE(anvil.connectRemotePeer(/*srcDeviceId=*/0, key, /*numChannels=*/1));
    const sdma_anvil::SdmaQueue* q = anvil.getRemotePeerQueue(key, 0);
    ASSERT_NE(q, nullptr);
    EXPECT_EQ(q->engineId() % 2, 0u);
    EXPECT_EQ(static_cast<int>(q->engineId()), expected);
  }
  for (uint64_t key : keys) anvil.disconnectRemotePeer(key);
}

TEST(AnvilEngineChoice, LocalPeerQueuesGoOnTheLeastLoadedPreferredEngine) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  auto& anvil = sdma_anvil::anvil;
  if (ndev < 3) GTEST_SKIP() << "needs two local GPUs besides device 0";
  const std::vector<int> dsts = {1, 2};
  for (int d : dsts) {
    anvil.disconnectDevice(d);
    ASSERT_EQ(anvil.getSdmaQueue(0, d, 0), nullptr);
  }

  int checked = 0;
  for (int d : dsts) {
    SCOPED_TRACE("0 -> " + std::to_string(d));
    const std::vector<uint32_t> load = anvil.queuesPerEngine();
    sdma_anvil::EnablePeerAccess(0, d);
    ASSERT_TRUE(anvil.connect(0, d, /*numChannels=*/1));
    const sdma_anvil::SdmaQueue* q = anvil.getSdmaQueue(0, d, 0);
    ASSERT_NE(q, nullptr);
    const sdma_anvil::EngineSelection& sel = q->selection();
    if (!sel.usedPreferred) continue;  // HSA gave no mask; the OAM map chose
    EXPECT_EQ(static_cast<int>(q->engineId()), sdma_anvil::leastLoadedPreferredEngine(sel.preferredMask, load))
        << "mask=0x" << std::hex << sel.preferredMask;
    ++checked;
  }
  for (int d : dsts) anvil.disconnectDevice(d);
  if (checked == 0) GTEST_SKIP() << "HSA reported no preferred engine for these pairs";
}

// Outside a fabric pod (MI300, MI350, or MI450 without one) SDMA cannot reach
// another host, so a remote peer fails creation rather than aliasing a local GPU.
TEST_F(GinAnvilSdmaFactoryTest, Create_RemoteHostPeerRejectedOutsidePod) {
  g_remoteDevice = 0;
  CreateOut out{};
  EXPECT_EQ(tryCreate(2, 0, 0, mockAllgatherRemoteHost, 1, &out, /*remoteHostsOk=*/0), -1);
  EXPECT_EQ(out.handle, nullptr);
}

// The dirty mask has a bit per peer and channel. A queue past it would never be
// flushed, so creation stops at the mask rather than at the first missed flush.
TEST_F(GinAnvilSdmaFactoryTest, Create_PeersTimesChannelsBoundedByTheDirtyMask) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  constexpr int kBits = NCCL_GIN_ANVIL_SDMA_DIRTY_BITS;
  g_remoteDevice = 0;
  CreateOut out{};
  ASSERT_EQ(tryCreate(kBits, 0, 0, mockAllgatherRemoteHost, 1, &out, /*remoteHostsOk=*/1), 0);
  EXPECT_EQ(gin_anvil_sdma_get_n_ranks(out.handle), kBits);
  std::vector<uint64_t> dirty(NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS, ~0ULL);
  ASSERT_EQ(hipMemcpy(dirty.data(), out.sdma_dirty, dirty.size() * sizeof(uint64_t), hipMemcpyDeviceToHost),
            hipSuccess);
  EXPECT_EQ(dirty, std::vector<uint64_t>(NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS, 0)) << "every word of the mask starts clean";
  destroyOut(&out);
  ASSERT_EQ(tryCreate(kBits / 2, 0, 0, mockAllgatherRemoteHost, 2, &out, /*remoteHostsOk=*/1), 0);
  destroyOut(&out);

  EXPECT_EQ(tryCreate(kBits + 1, 0, 0, mockAllgatherRemoteHost, 1, &out, /*remoteHostsOk=*/1), -1);
  EXPECT_EQ(out.handle, nullptr);
  EXPECT_EQ(tryCreate(kBits / 2 + 1, 0, 0, mockAllgatherRemoteHost, 2, &out, /*remoteHostsOk=*/1), -1);
  EXPECT_EQ(out.handle, nullptr);
}

// F10b: multi-rank create. The device table is pe-major (local_pe * numChannels + c) and
// peers sharing a device share one queue (the connect loop skips an existing queue).
TEST_F(GinAnvilSdmaFactoryTest, Create_MultiRankTable_SameDevice) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  auto allOnDevice0 = [](void* ctx, void* buf, size_t) -> int {
    const int nRanks = static_cast<int>(reinterpret_cast<intptr_t>(ctx));
    auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
    const gin_anvil_sdma_peer_t* self = ownRecord(peers, nRanks);
    const uint64_t host = self ? self->host_id : 0;
    for (int i = 0; i < nRanks; ++i) {
      if (peers[i].device_id < 0) peers[i] = gin_anvil_sdma_peer_t{0, 0, host};
    }
    return 0;
  };

  void* dev0Handle = nullptr;
  {
    CreateOut one{};
    ASSERT_EQ(tryCreate(1, 0, 0, allOnDevice0, 1, &one), 0);
    dev0Handle = readTable(one, 1)[0];
    ASSERT_NE(dev0Handle, nullptr);
    destroyOut(&one);
  }
  for (int nRanks : {2, 3}) {
    SCOPED_TRACE("nRanks=" + std::to_string(nRanks));
    std::vector<void*> first;
    for (int pass = 0; pass < 2; ++pass) {
      CreateOut out{};
      ASSERT_EQ(tryCreate(nRanks, 0, 0, allOnDevice0, 1, &out), 0);
      EXPECT_EQ(gin_anvil_sdma_get_n_ranks(out.handle), nRanks);
      std::vector<void*> t = readTable(out, nRanks);
      for (int pe = 0; pe < nRanks; ++pe) {
        EXPECT_NE(t[pe], nullptr) << "pe=" << pe;
        EXPECT_EQ(t[pe], t[0]) << "pe=" << pe;
      }
      if (pass == 0) {
        first = t;
      } else {
        EXPECT_EQ(t, first);
      }
      EXPECT_EQ(t[0], dev0Handle);
      destroyOut(&out);
    }
  }
}

TEST_F(GinAnvilSdmaFactoryTest, Create_MultiRankTable_CrossDevice) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  if (ndev < 2) {
    GTEST_SKIP() << "Cross-device case requires at least two GPUs";
  }
  if (!hasXgmiPeerAccess(1)) {
    GTEST_SKIP() << "GPUs 0 and 1 require peer-accessible XGMI";
  }

  sdma_anvil::anvil.disconnectDevice(0);
  sdma_anvil::anvil.disconnectDevice(1);
  ASSERT_EQ(sdma_anvil::anvil.getSdmaQueue(0, 0, 0), nullptr);
  ASSERT_EQ(sdma_anvil::anvil.getSdmaQueue(0, 1, 0), nullptr);

  // A failed create on this peer-accessible XGMI path is a regression, not a skip.
  CreateOut out2{};
  ASSERT_EQ(tryCreate(2, 1, 0, mockAllgatherDevice0AtRank1, 1, &out2), 0);
  hipPointerAttribute_t attributes{};
  ASSERT_EQ(hipPointerGetAttributes(&attributes, out2.gpu_handles), hipSuccess);
  EXPECT_EQ(attributes.device, 0);
  std::vector<void*> t2 = readTable(out2, 2);
  EXPECT_NE(t2[0], nullptr);
  EXPECT_NE(t2[1], nullptr);
  EXPECT_NE(t2[0], t2[1]);
  ASSERT_NE(sdma_anvil::anvil.getSdmaQueue(0, 1, 0), nullptr);
  ASSERT_NE(sdma_anvil::anvil.getSdmaQueue(0, 0, 0), nullptr);
  EXPECT_EQ(t2[0], sdma_anvil::anvil.getSdmaQueue(0, 1, 0)->deviceHandle());
  EXPECT_EQ(t2[1], sdma_anvil::anvil.getSdmaQueue(0, 0, 0)->deviceHandle());
  destroyOut(&out2);
}

TEST_F(GinAnvilSdmaFactoryTest, Create_MultiRankTable_TwoChannels) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  // With 2 channels a channel-major table differs from the pe-major one; peers reuse whatever queues already exist.
  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  if (ndev < 3) {
    GTEST_SKIP() << "Two-channel case requires at least three GPUs";
  }
  if (!hasXgmiPeerAccess(1)) {
    GTEST_SKIP() << "GPUs 0 and 1 require peer-accessible XGMI";
  }
  if (!hasXgmiPeerAccess(2)) {
    GTEST_SKIP() << "GPUs 0 and 2 require peer-accessible XGMI";
  }
  sdma_anvil::anvil.disconnectDevice(2);
  ASSERT_EQ(sdma_anvil::anvil.getSdmaQueue(0, 2, 0), nullptr);
  constexpr int kChannels = 2;
  constexpr int devices[] = {1, 0, 2};
  CreateOut out3{};
  ASSERT_EQ(tryCreate(3, 1, 0, mockAllgatherDevice0AtRank1, kChannels, &out3), 0);
  std::vector<void*> t3 = readTable(out3, 3 * kChannels);
  for (int rank = 0; rank < 3; ++rank) {
    for (int channel = 0; channel < kChannels; ++channel) {
      sdma_anvil::SdmaQueue* queue = sdma_anvil::anvil.getSdmaQueue(0, devices[rank], channel);
      EXPECT_EQ(t3[rank * kChannels + channel], queue ? static_cast<void*>(queue->deviceHandle()) : nullptr)
          << "rank=" << rank << " channel=" << channel;
    }
  }
  EXPECT_NE(t3[2 * kChannels], nullptr);
  EXPECT_NE(t3[2 * kChannels + 1], nullptr);
  destroyOut(&out3);
}

// The CPX fold is not visible on a queue handle, and getSdmaEngineIdFromOamMap is
// private. These assert when the fold runs, including the in-range diagonal a
// partition must still fold. The engine the fold picks is rocSHMEM's contract and
// is pinned by its anvil_engine_map_gtest.
TEST(AnvilOamMapEngine, CpxPartitionFoldsTheInRangeDiagonal) {
  EXPECT_TRUE(sdma_anvil::oamMapEngineNeedsFold(/*numSdmaXgmiEngines=*/0, /*numSdmaEnginesTotal=*/2,
                                               /*doubledEngineId=*/0));
}

TEST(AnvilOamMapEngine, SpxInRangeDoesNotFold) {
  EXPECT_FALSE(sdma_anvil::oamMapEngineNeedsFold(/*numSdmaXgmiEngines=*/8, /*numSdmaEnginesTotal=*/16,
                                                /*doubledEngineId=*/0));
  EXPECT_FALSE(sdma_anvil::oamMapEngineNeedsFold(8, 16, 14));
}

TEST(AnvilOamMapEngine, OutOfRangeFoldsEvenWithXgmiEngines) {
  EXPECT_TRUE(sdma_anvil::oamMapEngineNeedsFold(/*numSdmaXgmiEngines=*/8, /*numSdmaEnginesTotal=*/2,
                                               /*doubledEngineId=*/14));
}

TEST(AnvilOamMapEngine, ZeroEnginesDoesNotFold) {
  EXPECT_FALSE(sdma_anvil::oamMapEngineNeedsFold(0, 0, 0));
}

// pciFunctionBus decides getOamId's fallback: physBusId differing from busId is what gives it a
// second candidate to read, so a tail it refuses to parse means the physical-BDF read never runs.
// getBusId lowercases an "00000000:00:00.0" buffer, so the function digit is the last character.
TEST(AnvilPciFunctionBus, PartitionTailYieldsFunctionAndPhysicalBdf) {
  const auto loc = sdma_anvil::pciFunctionBus("00000000:1b:00.1");
  EXPECT_EQ(loc.function, 1);
  EXPECT_EQ(loc.busId, "00000000:1b:00.1");
  EXPECT_EQ(loc.physBusId, "00000000:1b:00.0");  // the second candidate getOamId reads
}

// PCI function numbers are three bits, so '0'-'7' is the whole range and both ends must parse.
TEST(AnvilPciFunctionBus, WholeDigitRangeParses) {
  for (int fn = 0; fn <= 7; ++fn) {
    const std::string bdf = "00000000:1b:00." + std::to_string(fn);
    const auto loc = sdma_anvil::pciFunctionBus(bdf);
    EXPECT_EQ(loc.function, fn) << bdf;
    EXPECT_EQ(loc.physBusId, "00000000:1b:00.0") << bdf;
  }
}

// Function 0 parses but rewrites to itself, so physBusId == busId collapses getOamId's candidate
// list to one entry -- the same shape as an unparsable tail, reached for a different reason.
TEST(AnvilPciFunctionBus, FunctionZeroLeavesOneCandidate) {
  const auto loc = sdma_anvil::pciFunctionBus("00000000:1b:00.0");
  EXPECT_EQ(loc.function, 0);
  EXPECT_EQ(loc.physBusId, loc.busId);
}

// A tail outside the range is not function 0: it stays -1 so foldOamMapEngine's unreadable-function
// path is what runs, and busId is left untouched rather than rewritten to something that does not
// exist. '8' and '9' are the ones that matter -- they are digits, so a std::isdigit test here would
// accept them and invent a function PCI cannot express.
TEST(AnvilPciFunctionBus, TailOutsideRangeIsNotFunctionZero) {
  for (const char* bdf : {"00000000:1b:00.8", "00000000:1b:00.9", "00000000:1b:00.f",
                          "00000000:1b:00.", "00000000:1b:00.a"}) {
    const auto loc = sdma_anvil::pciFunctionBus(bdf);
    EXPECT_EQ(loc.function, -1) << bdf;
    EXPECT_EQ(loc.physBusId, loc.busId) << bdf;
    EXPECT_EQ(loc.busId, bdf) << bdf;
  }
}

// The parse is the last character and nothing else, so a BDF with no function field at all is read
// as function 0 whenever it happens to end in a function digit. getBusId always writes a
// "00000000:00:00.0" buffer so this does not arise today, and pinning it says which invariant
// getOamId leans on: if that format ever loses its ".N" suffix, this returns a function and a
// physBusId equal to busId rather than refusing, and the fallback read silently stops happening.
TEST(AnvilPciFunctionBus, ParsesTheLastCharacterOnlyNotTheBdfShape) {
  const auto noFn = sdma_anvil::pciFunctionBus("0000:1b:00");
  EXPECT_EQ(noFn.function, 0);
  EXPECT_EQ(noFn.physBusId, noFn.busId);
  // A bare digit is accepted for the same reason: nothing checks the shape.
  EXPECT_EQ(sdma_anvil::pciFunctionBus("3").function, 3);
}

// back() on an empty string is undefined, so the empty guard is load-bearing rather than defensive.
TEST(AnvilPciFunctionBus, EmptyInputIsRefusedWithoutReadingTheTail) {
  const auto loc = sdma_anvil::pciFunctionBus("");
  EXPECT_EQ(loc.function, -1);
  EXPECT_TRUE(loc.busId.empty());
  EXPECT_TRUE(loc.physBusId.empty());
}

// The budget observable. Without it the refusal in connect() and the per-destination teardown in
// disconnectDevice() are only visible in a log line, so neither the up-front refusal nor the
// rollback that follows a part-way failure has anything a case can assert.
//
// Both of connect()'s failure exits have to land on the same count: the budget compare returns
// before touching sdma_channels_, and a create that fails after some channels succeeded runs
// rollback(), which gives back only the valid queues it charged. The request below is far past any
// partition's budget, so the first exit is the expected one and the second is the fallback when a
// node does not report a budget at all.
//
// disconnectDevice() is deliberately not called on the success branch: the channel map is
// process-global, so dropping device 0 would destroy queues the fixture cases still hold.
TEST(AnvilQueueBudget, FailedConnectDoesNotChargeTheBudget) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  auto& anvil = sdma_anvil::anvil;
  const uint32_t before = anvil.queuesUsed();
  if (anvil.connect(/*srcDeviceId=*/0, /*dstDeviceId=*/0, /*numChannels=*/1 << 20)) {
    GTEST_SKIP() << "node satisfied an over-subscribed connect; neither failure exit was reached";
  }
  EXPECT_EQ(anvil.queuesUsed(), before);
}

// F11: spread env atoi paths (non-zero/non-one numeric and invalid string).
TEST_F(GinAnvilSdmaFactoryTest, SpreadChannels_EnvAtoi) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }

  {
    ScopedEnv spread("NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS", "2");
    CreateOut out{};
    ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
    EXPECT_EQ(gin_anvil_sdma_get_channel_stride(out.handle), 1);
    destroyOut(&out);
  }

  {
    ScopedEnv spread("NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS", "x");
    CreateOut out{};
    ASSERT_EQ(tryCreate(1, 0, 0, mockAllgatherFillDevices, 1, &out), 0);
    EXPECT_EQ(gin_anvil_sdma_get_channel_stride(out.handle), 0);
    destroyOut(&out);
  }
}

// The 4P16G case on one GPU: one remote GPU per SDMA engine plus the self queue would put two busy
// fabric queues on one engine, which runs far slower than one queue carrying both peers. The remote
// GPUs then spread over the engines left after the self queue. Later communicators over the same
// GPUs, in another rank order or one GPU at a time, take no more queues. Starts and ends with no queues,
// because earlier cases leave remote queues on the process-global singleton and those count
// against the engines too.
TEST_F(GinAnvilSdmaFactoryTest, Create_RemoteGpusShareQueuesPastTheEngineCount) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  const int engines = static_cast<int>(sdma_anvil::anvil.sdmaEngineCount());
  if (engines < 2) GTEST_SKIP() << "SDMA engine count unknown or too small to share (" << engines << ")";
  sdma_anvil::anvil.disconnect();

  const int nRanks = engines + 1;
  g_peerTable.assign(static_cast<size_t>(nRanks), PeerSpec{0, 0});
  for (int i = 1; i < nRanks; ++i) g_peerTable[static_cast<size_t>(i)] = PeerSpec{i - 1, 0x60};

  CreateOut out{};
  ASSERT_EQ(tryCreate(nRanks, 0, 0, mockAllgatherPeerTable, 1, &out, /*remoteHostsOk=*/1), 0);
  const uint32_t queuesAfterFirst = sdma_anvil::anvil.queuesUsed();
  const std::vector<void*> h = queueHandles(out, nRanks);
  std::vector<void*> remote;
  for (int i = 1; i < nRanks; ++i) {
    ASSERT_NE(h[static_cast<size_t>(i)], nullptr) << "rank " << i;
    EXPECT_NE(h[static_cast<size_t>(i)], h[0]) << "rank " << i;
    if (std::find(remote.begin(), remote.end(), h[static_cast<size_t>(i)]) == remote.end()) {
      remote.push_back(h[static_cast<size_t>(i)]);
    }
  }
  EXPECT_EQ(static_cast<int>(remote.size()), engines - 1);

  // engines + 1 ranks on engines queues: puts split over min(engines, kGinAnvilMaxSplitSegments)
  // queues, and the pool names each queue once, by the first rank that uses it.
  const int* slotsDev = nullptr;
  int poolSize = 0;
  EXPECT_EQ(gin_anvil_sdma_get_split_plan(out.handle, &slotsDev, &poolSize),
            std::min(engines, kGinAnvilMaxSplitSegments));
  ASSERT_EQ(poolSize, engines);
  ASSERT_NE(slotsDev, nullptr);
  std::vector<int> slots(static_cast<size_t>(poolSize));
  ASSERT_EQ(hipMemcpy(slots.data(), slotsDev, slots.size() * sizeof(int), hipMemcpyDeviceToHost), hipSuccess);
  std::vector<void*> pooled;
  for (int slot : slots) {
    ASSERT_GE(slot, 0);
    ASSERT_LT(slot, nRanks);
    EXPECT_EQ(std::find(h.begin(), h.begin() + slot, h[static_cast<size_t>(slot)]), h.begin() + slot)
      << "slot " << slot << " is not the first rank on its queue";
    pooled.push_back(h[static_cast<size_t>(slot)]);
  }
  std::sort(pooled.begin(), pooled.end());
  EXPECT_EQ(std::unique(pooled.begin(), pooled.end()), pooled.end());
  uint64_t* splitPeersDev = gin_anvil_sdma_get_split_peers(out.handle);
  ASSERT_NE(splitPeersDev, nullptr);
  std::vector<uint64_t> splitPeers(NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS, ~0ULL);
  ASSERT_EQ(
    hipMemcpy(splitPeers.data(), splitPeersDev, splitPeers.size() * sizeof(uint64_t), hipMemcpyDeviceToHost),
    hipSuccess);
  EXPECT_EQ(splitPeers, std::vector<uint64_t>(NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS, 0)) << "no peer has been split to yet";

  // The same remote GPUs in reverse rank order, then each GPU on the shared queue alone. Planned
  // afresh, a lone GPU would get a set of its own; only the recorded placement keeps the one that
  // does not own the queue on it.
  std::vector<PeerSpec> reversed = g_peerTable;
  std::reverse(reversed.begin() + 1, reversed.end());
  std::vector<std::vector<PeerSpec>> tables = {reversed};
  for (int i = 1; i < nRanks; ++i) {
    if (std::count(h.begin() + 1, h.end(), h[static_cast<size_t>(i)]) > 1) {
      tables.push_back({g_peerTable[0], g_peerTable[static_cast<size_t>(i)]});
    }
  }
  ASSERT_EQ(tables.size(), 3u) << "expected exactly two remote GPUs on one queue";
  for (const std::vector<PeerSpec>& table : tables) {
    SCOPED_TRACE(table.size() == reversed.size() ? std::string("reversed")
                                                 : "alone: device " + std::to_string(table[1].device));
    g_peerTable = table;
    const int n = static_cast<int>(table.size());
    CreateOut later{};
    ASSERT_EQ(tryCreate(n, 0, 0, mockAllgatherPeerTable, 1, &later, /*remoteHostsOk=*/1), 0);
    EXPECT_EQ(sdma_anvil::anvil.queuesUsed(), queuesAfterFirst);
    const std::vector<void*> lh = queueHandles(later, n);
    for (int i = 1; i < n; ++i) {
      const int firstRank = table[static_cast<size_t>(i)].device + 1;
      EXPECT_EQ(lh[static_cast<size_t>(i)], h[static_cast<size_t>(firstRank)]) << "rank " << i;
    }
    destroyOut(&later);
  }
  destroyOut(&out);
  sdma_anvil::anvil.disconnect();
}

namespace {

// Rank i (other than the caller) reports table[i], like mockAllgatherPeerTable, for creates that
// run at the same time and so cannot share g_peerTable.
struct PeerTableCtx {
  std::vector<PeerSpec> table;
};
int mockAllgatherPeerTableCtx(void* ctx, void* buf, size_t) {
  const std::vector<PeerSpec>& table = static_cast<const PeerTableCtx*>(ctx)->table;
  const int nRanks = static_cast<int>(table.size());
  auto* peers = static_cast<gin_anvil_sdma_peer_t*>(buf);
  const gin_anvil_sdma_peer_t* self = ownRecord(peers, nRanks);
  const uint64_t host = self ? self->host_id : 0;
  for (int i = 0; i < nRanks; ++i) {
    const PeerSpec& s = table[static_cast<size_t>(i)];
    if (peers[i].device_id < 0) peers[i] = gin_anvil_sdma_peer_t{s.device, 0, host + s.hostOffset};
  }
  return 0;
}

int createFromTable(const PeerTableCtx& ctx, CreateOut* out) {
  return gin_anvil_sdma_create(static_cast<int>(ctx.table.size()), 0, 0, kHostA, /*remote_hosts_ok=*/1,
                               mockAllgatherPeerTableCtx, const_cast<PeerTableCtx*>(&ctx), 1, &out->handle,
                               &out->gpu_handles, &out->sdma_dirty);
}

// A table of this GPU plus one remote GPU per engine on host offset hostOffset.
PeerTableCtx remoteGpuPerEngine(int engines, uint64_t hostOffset) {
  PeerTableCtx ctx;
  ctx.table.assign(1, PeerSpec{0, 0});
  for (int d = 0; d < engines; ++d) ctx.table.push_back(PeerSpec{d, hostOffset});
  return ctx;
}

}  // namespace

// Two creates on this GPU overlap: the second starts while the first is between its placement
// snapshot and its commit. The second must still plan around the first's remote GPUs, and both
// placements must survive, or a later communicator gives those GPUs queues past the engine count.
TEST_F(GinAnvilSdmaFactoryTest, Create_OverlappingCreatesKeepEachOthersPlacements) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  const int engines = static_cast<int>(sdma_anvil::anvil.sdmaEngineCount());
  if (engines < 2) GTEST_SKIP() << "SDMA engine count unknown or too small to share (" << engines << ")";
  sdma_anvil::anvil.disconnect();

  const PeerTableCtx first = remoteGpuPerEngine(engines, 0x60);
  const PeerTableCtx second = remoteGpuPerEngine(engines, 0x70);
  CreateOut outFirst{}, outSecond{};
  std::future<int> secondDone;
  g_onDeviceCount = [&]() {
    secondDone = std::async(std::launch::async, [&]() { return createFromTable(second, &outSecond); });
    // Long enough for the second create to finish if nothing holds it back.
    secondDone.wait_for(std::chrono::seconds(1));
  };
  g_onDeviceCountArmed = true;
  ASSERT_EQ(createFromTable(first, &outFirst), 0);
  EXPECT_FALSE(g_onDeviceCountArmed.load()) << "the first create never reached its plan";
  ASSERT_TRUE(secondDone.valid());
  ASSERT_EQ(secondDone.get(), 0);
  g_onDeviceCount = nullptr;

  // The self queue and one set per engine left; the second create's GPUs share those sets.
  EXPECT_EQ(sdma_anvil::anvil.queuesUsed(), static_cast<uint32_t>(engines));

  PeerTableCtx both = first;
  both.table.insert(both.table.end(), second.table.begin() + 1, second.table.end());
  CreateOut later{};
  ASSERT_EQ(createFromTable(both, &later), 0);
  EXPECT_EQ(sdma_anvil::anvil.queuesUsed(), static_cast<uint32_t>(engines)) << "a placement was lost";

  destroyOut(&later);
  destroyOut(&outSecond);
  destroyOut(&outFirst);
  sdma_anvil::anvil.disconnect();
}

// A queue an earlier communicator holds to another local GPU takes an engine as well, so a
// communicator with one local GPU and a remote GPU per engine leaves room for two fewer sets.
TEST_F(GinAnvilSdmaFactoryTest, Create_LocalQueuesHeldForOtherCommunicatorsCountAgainstTheEngines) {
  if (gin_anvil_sdma_probe() <= 0) {
    GTEST_SKIP() << "Anvil SDMA probe failed";
  }
  int ndev = 0;
  ASSERT_EQ(hipGetDeviceCount(&ndev), hipSuccess);
  if (ndev < 2) GTEST_SKIP() << "needs a second local GPU for the earlier communicator";
  const int engines = static_cast<int>(sdma_anvil::anvil.sdmaEngineCount());
  if (engines < 3) GTEST_SKIP() << "SDMA engine count unknown or too small to share (" << engines << ")";
  sdma_anvil::anvil.disconnect();

  g_peerTable = {{0, 0}, {1, 0}};
  CreateOut local{};
  ASSERT_EQ(tryCreate(2, 0, 0, mockAllgatherPeerTable, 1, &local, /*remoteHostsOk=*/1), 0);

  const int nRanks = engines + 1;
  g_peerTable.assign(static_cast<size_t>(nRanks), PeerSpec{0, 0});
  for (int i = 1; i < nRanks; ++i) g_peerTable[static_cast<size_t>(i)] = PeerSpec{i - 1, 0x60};
  CreateOut out{};
  ASSERT_EQ(tryCreate(nRanks, 0, 0, mockAllgatherPeerTable, 1, &out, /*remoteHostsOk=*/1), 0);
  const std::vector<void*> h = queueHandles(out, nRanks);
  std::vector<void*> remote(h.begin() + 1, h.end());
  std::sort(remote.begin(), remote.end());
  remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
  EXPECT_EQ(static_cast<int>(remote.size()), engines - 2);
  EXPECT_EQ(sdma_anvil::anvil.queuesUsed(), static_cast<uint32_t>(engines));

  destroyOut(&out);
  destroyOut(&local);
  sdma_anvil::anvil.disconnect();
}

// gin_anvil_sdma_host_inc: host-driven SDMA atomic adds. Skipped without SDMA hardware, like the cases above.
namespace {

class GinAnvilSdmaHostIncTest : public GinAnvilSdmaFactoryTest {
 protected:
  void SetUp() override {
    GinAnvilSdmaFactoryTest::SetUp();
    if (gin_anvil_sdma_probe() <= 0) GTEST_SKIP() << "Anvil SDMA probe failed (no GPU or USE_SDMA off)";
    ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&cell_), kCells * sizeof(uint64_t)), hipSuccess);
    ASSERT_EQ(hipMemset(cell_, 0, kCells * sizeof(uint64_t)), hipSuccess);
    if (gin_anvil_sdma_host_inc_create(0, &ctx_) != 0) GTEST_SKIP() << "cannot create a host-inc SDMA queue";
  }
  void TearDown() override {
    gin_anvil_sdma_host_inc_destroy(ctx_);
    if (cell_ != nullptr) (void)hipFree(cell_);
    sdma_anvil::anvil.disconnect();
  }

  uint64_t Read(size_t i) {
    uint64_t v = ~0ull;
    EXPECT_EQ(hipMemcpy(&v, cell_ + i, sizeof(v), hipMemcpyDeviceToHost), hipSuccess);
    return v;
  }
  // Submits and waits for the engine to consume everything.
  void SubmitAndWait(const std::vector<gin_anvil_sdma_inc_t>& incs) {
    uint64_t ticket = 0;
    ASSERT_EQ(gin_anvil_sdma_host_inc_submit(ctx_, incs.data(), incs.size(), &ticket), 0);
    ASSERT_EQ(gin_anvil_sdma_host_inc_wait(ctx_, ticket, /*timeout_us=*/10'000'000), 0);
  }

  static constexpr size_t kCells = 4;
  uint64_t* cell_ = nullptr;
  gin_anvil_sdma_host_inc_t ctx_ = nullptr;
};

}  // namespace

TEST_F(GinAnvilSdmaHostIncTest, Create_SecondContextOnTheSameDeviceIsRefused) {
  gin_anvil_sdma_host_inc_t second = reinterpret_cast<gin_anvil_sdma_host_inc_t>(0x1);
  EXPECT_EQ(gin_anvil_sdma_host_inc_create(0, &second), -1);
  EXPECT_EQ(second, nullptr);
}

TEST_F(GinAnvilSdmaHostIncTest, Submit_AppliesEachAdd) {
  SubmitAndWait({{cell_ + 0, 5}, {cell_ + 1, 7}, {cell_ + 0, 3}});
  EXPECT_EQ(Read(0), 8u);
  EXPECT_EQ(Read(1), 7u);
}

TEST_F(GinAnvilSdmaHostIncTest, Submit_MisalignedOrNullEntryIsRejectedAndNothingIsQueued) {
  uint64_t ticket = 0;
  const char* base = reinterpret_cast<const char*>(cell_);
  std::vector<gin_anvil_sdma_inc_t> misaligned = {
      {cell_ + 2, 100}, {reinterpret_cast<uint64_t*>(const_cast<char*>(base) + 4), 1}};
  EXPECT_EQ(gin_anvil_sdma_host_inc_submit(ctx_, misaligned.data(), misaligned.size(), &ticket), -1);
  std::vector<gin_anvil_sdma_inc_t> withNull = {{cell_ + 2, 100}, {nullptr, 1}};
  EXPECT_EQ(gin_anvil_sdma_host_inc_submit(ctx_, withNull.data(), withNull.size(), &ticket), -1);
  // The valid first entries of the rejected batches must not have been applied.
  SubmitAndWait({{cell_ + 3, 1}});
  EXPECT_EQ(Read(2), 0u);
  EXPECT_EQ(Read(3), 1u);
}

// More entries than one doorbell chunk (4096): the batch is split and every add still lands.
TEST_F(GinAnvilSdmaHostIncTest, Submit_BatchLargerThanOneChunkAppliesEveryAdd) {
  const size_t n = 2 * 4096 + 5;
  std::vector<gin_anvil_sdma_inc_t> incs(n, gin_anvil_sdma_inc_t{cell_, 1});
  SubmitAndWait(incs);
  EXPECT_EQ(Read(0), static_cast<uint64_t>(n));
}
