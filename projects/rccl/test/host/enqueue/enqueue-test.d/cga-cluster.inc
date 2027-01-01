/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// rcclCgaLaunchClusterSize / rcclCgaLaunch: the gfx1250 workgroup-cluster arm of ncclLaunchKernel.
// Included into enqueue-test.cc's translation unit; see README.md.
//
// The occupancy and launch seams default to fail-loud, so a case that expects a plain launch also
// proves no cluster API was touched.

#ifdef HIP_CLUSTER_LAUNCH
namespace {
const void* const kCgaKernel = reinterpret_cast<const void*>(0xC6A);

struct CgaComm {
  std::unique_ptr<ncclComm> comm{new ncclComm{}};
  explicit CgaComm(bool supported) { comm->cgaSupported = supported; }
  ncclComm* c() { return comm.get(); }
};

ncclKernelPlan CgaPlan(int requested, bool persistent = false) {
  ncclKernelPlan plan{};
  plan.cgaClusterSize = requested;
  plan.persistent = persistent;
  return plan;
}

int CgaSize(ncclComm* comm, ncclKernelPlan* plan, unsigned grid = 64) {
  return rcclCgaLaunchClusterSize(comm, plan, kCgaKernel, dim3(grid), dim3(256), 0);
}

// Occupancy seams answering a fixed kernel max and active-cluster count, counting calls.
struct CgaOccupancy {
  int potentialCalls = 0, activeCalls = 0;
  unsigned activeClusterDimX = 0, activeGridX = 0;
  ScopedHook<hipError_t(int*, const void*, const hipLaunchConfig_t*)> potential;
  ScopedHook<hipError_t(int*, const void*, const hipLaunchConfig_t*)> active;
  ScopedHook<hipError_t(hipFuncAttributes*, const void*)> attrs{g_hipFuncGetAttributes,
                                                                 [](hipFuncAttributes* a, const void*) {
                                                                   *a = {};
                                                                   return hipSuccess;
                                                                 }};
  CgaOccupancy(int maxCluster, int maxActive, hipError_t potentialResult = hipSuccess)
      : potential(g_hipOccupancyMaxPotentialClusterSize,
                  [this, maxCluster, potentialResult](int* out, const void*, const hipLaunchConfig_t*) {
                    potentialCalls++;
                    *out = maxCluster;
                    return potentialResult;
                  }),
        active(g_hipOccupancyMaxActiveClusters, [this, maxActive](int* out, const void*, const hipLaunchConfig_t* lc) {
          activeCalls++;
          activeClusterDimX = lc->numAttrs ? lc->attrs[0].val.clusterDim.x : 0;
          activeGridX = lc->gridDim.x;
          if (activeClusterDimX && lc->gridDim.x % activeClusterDimX) return hipErrorInvalidClusterSize;  // as HIP
          *out = maxActive;
          return hipSuccess;
        }) {}
};
}  // namespace

TEST_F(EnqueueMicrotest, CgaClusterSize_DeviceUnsupported_PlainLaunchWithoutQueries) {
  CgaComm cc(false);
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(0, CgaSize(cc.c(), &plan));
}

TEST_F(EnqueueMicrotest, CgaClusterSize_DefaultRequest_PlainLaunchWithoutQueries) {
  CgaComm cc(true);
  ncclKernelPlan plan = CgaPlan(NCCL_CGA_CLUSTER_SIZE_DEFAULT);
  EXPECT_EQ(0, CgaSize(cc.c(), &plan));
}

TEST_F(EnqueueMicrotest, CgaClusterSize_SupportedAndResident_UsesRequestedSize) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(4, CgaSize(cc.c(), &plan));
  EXPECT_EQ(4u, occ.activeClusterDimX);  // co-residency asked about the size actually launched
}

TEST_F(EnqueueMicrotest, CgaClusterSize_RequestAboveKernelMax_QueriesAndLaunchesClampedSize) {
  CgaComm cc(true);
  CgaOccupancy occ(8, 64);
  ncclKernelPlan plan = CgaPlan(16);
  EXPECT_EQ(8, CgaSize(cc.c(), &plan));
  EXPECT_EQ(8u, occ.activeClusterDimX);
}

TEST_F(EnqueueMicrotest, CgaClusterSize_GraphCapturedPlan_UsesRequestedSize) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4, /*persistent=*/true);
  EXPECT_EQ(4, CgaSize(cc.c(), &plan));
}

TEST_F(EnqueueMicrotest, CgaClusterSize_KernelMaxQueryFails_PlainLaunchNotError) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64, hipErrorInvalidValue);
  ScopedHook lastError(g_hipGetLastError, [] { return hipSuccess; });
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(0, CgaSize(cc.c(), &plan));
}

TEST_F(EnqueueMicrotest, CgaClusterSize_TooFewActiveClusters_PlainLaunch) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 15);  // 15 clusters of 4 < 64 workgroups
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(0, CgaSize(cc.c(), &plan));
}

TEST_F(EnqueueMicrotest, CgaClusterSize_RepeatedLaunchShape_QueriesOnce) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(4, CgaSize(cc.c(), &plan));
  EXPECT_EQ(4, CgaSize(cc.c(), &plan));
  EXPECT_EQ(1, occ.potentialCalls);
  EXPECT_EQ(1, occ.activeCalls);
}

TEST_F(EnqueueMicrotest, CgaClusterSize_ShapesUpToCacheSize_EachQueriedOnce) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4);
  for (int pass = 0; pass < 2; pass++) {
    for (int s = 0; s < RCCL_CGA_CACHE_SIZE; s++) {
      EXPECT_EQ(4, rcclCgaLaunchClusterSize(cc.c(), &plan, kCgaKernel, dim3(64), dim3(256), s));
    }
  }
  EXPECT_EQ(RCCL_CGA_CACHE_SIZE, occ.potentialCalls);
}

TEST_F(EnqueueMicrotest, CgaClusterSize_CacheSlotIndexWraps_EvictsInsteadOfOverrunning) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4);
  cc.c()->cgaCacheCount = RCCL_CGA_CACHE_SIZE;
  cc.c()->cgaCacheNext = ~0u;  // the next miss lands in the last slot, then wraps to slot 0
  EXPECT_EQ(4, rcclCgaLaunchClusterSize(cc.c(), &plan, kCgaKernel, dim3(64), dim3(256), 1));
  EXPECT_EQ(4, rcclCgaLaunchClusterSize(cc.c(), &plan, kCgaKernel, dim3(64), dim3(256), 2));
  EXPECT_EQ(kCgaKernel, cc.c()->cgaCache[RCCL_CGA_CACHE_SIZE - 1].fn);
  EXPECT_EQ(kCgaKernel, cc.c()->cgaCache[0].fn);
  EXPECT_EQ(RCCL_CGA_CACHE_SIZE, cc.c()->cgaCacheCount);
  EXPECT_EQ(4, rcclCgaLaunchClusterSize(cc.c(), &plan, kCgaKernel, dim3(64), dim3(256), 1));
  EXPECT_EQ(2, occ.potentialCalls);  // the third call hits the entry written by the first
}

TEST_F(EnqueueMicrotest, CgaClusterSize_FirstLaunchGridNotDivisible_LaterDivisibleGridStillClusters) {
  // HIP rejects an occupancy query whose grid is not a multiple of the cluster size; the cached
  // per-kernel limit must not depend on the first launch's grid.
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(0, CgaSize(cc.c(), &plan, 1));
  EXPECT_EQ(0u, occ.activeGridX % 4);
  EXPECT_EQ(4, CgaSize(cc.c(), &plan, 256));
}

TEST_F(EnqueueMicrotest, CgaClusterSize_GridNotDivisibleOnCachedShape_PlainLaunch) {
  CgaComm cc(true);
  CgaOccupancy occ(16, 64);
  ncclKernelPlan plan = CgaPlan(4);
  EXPECT_EQ(4, CgaSize(cc.c(), &plan, 64));
  EXPECT_EQ(0, CgaSize(cc.c(), &plan, 6));
}

TEST_F(EnqueueMicrotest, CgaLaunch_PassesGeometryClusterDimAndExtraThrough) {
  hipFunction_t const fn = reinterpret_cast<hipFunction_t>(0xF0);
  hipStream_t const stream = reinterpret_cast<hipStream_t>(0x5);
  void* extra[] = {HIP_LAUNCH_PARAM_END};
  int calls = 0;
  ScopedHook launch(g_hipDrvLaunchKernelEx,
                    [&](const HIP_LAUNCH_CONFIG* cfg, hipFunction_t f, void** params, void** ex) {
                      calls++;
                      EXPECT_EQ(fn, f);
                      EXPECT_EQ(nullptr, params);
                      EXPECT_EQ(extra, ex);
                      EXPECT_EQ(64u, cfg->gridDimX);
                      EXPECT_EQ(256u, cfg->blockDimX);
                      EXPECT_EQ(4096u, cfg->sharedMemBytes);
                      EXPECT_EQ(stream, cfg->hStream);
                      EXPECT_EQ(1u, cfg->numAttrs);  // cluster dimension only, no SPREAD policy on AMD
                      EXPECT_EQ(hipLaunchAttributeClusterDimension, cfg->attrs[0].id);
                      EXPECT_EQ(4u, cfg->attrs[0].val.clusterDim.x);
                      return hipSuccess;
                    });
  EXPECT_EQ(hipSuccess, rcclCgaLaunch(fn, dim3(64), dim3(256), 4096, stream, extra, 4));
  EXPECT_EQ(1, calls);
}
// ---- ncclLaunchKernel: the cluster launch shares the standard tail (user event, launch, doneEvent, tag)

namespace {
hipEvent_t const kCgaDoneEvent = reinterpret_cast<hipEvent_t>(0xD01E);
hipEvent_t const kCgaUserEvent = reinterpret_cast<hipEvent_t>(0x05E7);
hipStream_t const kCgaStream = reinterpret_cast<hipStream_t>(0x57E);
hipFunction_t const kCgaFn = reinterpret_cast<hipFunction_t>(0xF17);

// One stream, 64 channels, 256 threads: a clusterable eager plan for ncclLaunchKernel.
struct CgaLaunchScene {
  CgaComm cc{true};
  ncclCudaStreamList streams{nullptr, kCgaStream};
  ncclKernelPlan plan{};
  char args[64] = {};
  std::vector<std::string> calls;  // in order: "event:<handle>", "launch:<cluster x>"
  CgaOccupancy occ{16, 64};
  ScopedHook<hipError_t(hipFunction_t*, const void*)> fn{g_hipGetFuncBySymbol, [](hipFunction_t* f, const void*) {
                                                           *f = kCgaFn;
                                                           return hipSuccess;
                                                         }};
  ScopedHook<hipError_t(hipEvent_t, hipStream_t)> record{g_hipEventRecord, [this](hipEvent_t e, hipStream_t s) {
                                                           EXPECT_EQ(kCgaStream, s);
                                                           calls.push_back(e == kCgaDoneEvent ? "event:done"
                                                                                              : "event:user");
                                                           return hipSuccess;
                                                         }};
  hipError_t launchResult = hipSuccess;
  ScopedHook<hipError_t(const HIP_LAUNCH_CONFIG*, hipFunction_t, void**, void**)> launch{
      g_hipDrvLaunchKernelEx, [this](const HIP_LAUNCH_CONFIG* c, hipFunction_t f, void**, void**) {
        EXPECT_EQ(kCgaFn, f);
        calls.push_back("launch:" + std::to_string(c->numAttrs ? c->attrs[0].val.clusterDim.x : 0));
        return launchResult;
      }};

  CgaLaunchScene() {
    ncclComm* c = cc.c();
    c->doneEvent = kCgaDoneEvent;
    c->planner.streams = &streams;
    c->planner.numStreams = 1;
    c->WarpSize = 32;
    plan.channelMask.masks[0] = ~0ull;
    plan.threadPerBlock = 256;
    plan.kernelFn = const_cast<void*>(kCgaKernel);
    plan.kernelArgs = reinterpret_cast<struct ncclDevKernelArgs*>(args);
    plan.kernelArgsSize = sizeof(args);
    plan.cgaClusterSize = 4;
  }
};
}  // namespace

TEST_F(EnqueueMicrotest, LaunchKernel_ClusterLaunch_RecordsUserEventLaunchesThenDoneEventAndTag) {
  CgaLaunchScene s;
  s.plan.launchCompletionEvent = kCgaUserEvent;
  EXPECT_EQ(ncclSuccess, ncclLaunchKernel(s.cc.c(), &s.plan));
  EXPECT_EQ((std::vector<std::string>{"event:user", "launch:4", "event:done"}), s.calls);
  EXPECT_EQ(ncclStreamTag(kCgaStream), s.cc.c()->lastStreamTag);
}

TEST_F(EnqueueMicrotest, LaunchKernel_GraphCapturedClusterLaunch_RecordsDoneEventAndTag) {
  CgaLaunchScene s;
  s.plan.persistent = true;
  EXPECT_EQ(ncclSuccess, ncclLaunchKernel(s.cc.c(), &s.plan));
  EXPECT_EQ((std::vector<std::string>{"launch:4", "event:done"}), s.calls);
  EXPECT_EQ(ncclStreamTag(kCgaStream), s.cc.c()->lastStreamTag);
}

TEST_F(EnqueueMicrotest, LaunchKernel_ClusterLaunchFails_ReturnsErrorWithoutDoneEventOrTag) {
  CgaLaunchScene s;
  s.launchResult = hipErrorInvalidClusterSize;
  s.cc.c()->lastStreamTag = 7;
  EXPECT_NE(ncclSuccess, ncclLaunchKernel(s.cc.c(), &s.plan));
  EXPECT_EQ((std::vector<std::string>{"launch:4"}), s.calls);
  EXPECT_EQ(7u, s.cc.c()->lastStreamTag);
}
#endif  // HIP_CLUSTER_LAUNCH
