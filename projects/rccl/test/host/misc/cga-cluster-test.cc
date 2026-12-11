/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/misc/cga_cluster.cc: the gfx1250 gate, clamping and fallbacks that turn
// NCCL's cgaClusterSize into a HIP workgroup-cluster launch (AICOMRCCL-873).

#include <gtest/gtest.h>

#include "device.h"

#include CGA_CLUSTER_CC_PATH

namespace {

// ---- device gate ----

TEST(CgaClusterDeviceMicrotest, Gfx1250WithClusterLaunch_IsSupported) {
  EXPECT_TRUE(rcclCgaDeviceSupported("gfx1250", 1));
  EXPECT_TRUE(rcclCgaDeviceSupported("gfx1250:sramecc+:xnack-", 1));
}

TEST(CgaClusterDeviceMicrotest, Gfx1250WithoutClusterLaunch_IsUnsupported) {
  EXPECT_FALSE(rcclCgaDeviceSupported("gfx1250", 0));
}

TEST(CgaClusterDeviceMicrotest, OtherArchEvenWithClusterLaunch_IsUnsupported) {
  for (const char* arch : {"gfx942", "gfx950", "gfx90a", "gfx1201", "gfx1100"}) {
    EXPECT_FALSE(rcclCgaDeviceSupported(arch, 1)) << arch;
  }
}

TEST(CgaClusterDeviceMicrotest, NullArch_IsUnsupported) { EXPECT_FALSE(rcclCgaDeviceSupported(nullptr, 1)); }

// ---- effective cluster size ----

struct Eff {
  int size;
  rcclCgaFallback why;
};
Eff Effective(int requested, bool supported, int maxCluster, unsigned grid, int maxActive) {
  Eff r{-1, rcclCgaFallbackNone};
  r.size = rcclCgaEffectiveClusterSize(requested, supported, maxCluster, grid, maxActive, &r.why);
  return r;
}

TEST(CgaClusterSizeMicrotest, RequestZeroOrOne_PlainLaunch) {
  for (int req : {0, 1}) {
    Eff e = Effective(req, true, 16, 64, 1000);
    EXPECT_EQ(0, e.size) << req;
    EXPECT_EQ(rcclCgaFallbackNotRequested, e.why) << req;
  }
}

TEST(CgaClusterSizeMicrotest, UnsupportedDevice_PlainLaunch) {
  Eff e = Effective(4, false, 16, 64, 1000);
  EXPECT_EQ(0, e.size);
  EXPECT_EQ(rcclCgaFallbackUnsupported, e.why);
}

TEST(CgaClusterSizeMicrotest, KernelMaxQueryFailed_PlainLaunch) {
  Eff e = Effective(4, true, 0, 64, 1000);
  EXPECT_EQ(0, e.size);
  EXPECT_EQ(rcclCgaFallbackUnsupported, e.why);
}

TEST(CgaClusterSizeMicrotest, SupportedDivisibleResident_UsesRequestedSize) {
  Eff e = Effective(4, true, 16, 64, 1000);
  EXPECT_EQ(4, e.size);
  EXPECT_EQ(rcclCgaFallbackNone, e.why);
}

TEST(CgaClusterSizeMicrotest, OversizedRequest_ClampedToKernelMax) {
  Eff e = Effective(32, true, 16, 64, 1000);
  EXPECT_EQ(16, e.size);
  EXPECT_EQ(rcclCgaFallbackClamped, e.why);
}

TEST(CgaClusterSizeMicrotest, GridNotDivisible_PlainLaunch) {
  Eff e = Effective(4, true, 16, 6, 1000);
  EXPECT_EQ(0, e.size);
  EXPECT_EQ(rcclCgaFallbackGridNotDivisible, e.why);
}

TEST(CgaClusterSizeMicrotest, ClampedSizeNotDividingGrid_PlainLaunch) {
  // 16 clamps to 8, which does not divide 20 even though 4 would.
  Eff e = Effective(16, true, 8, 20, 1000);
  EXPECT_EQ(0, e.size);
  EXPECT_EQ(rcclCgaFallbackGridNotDivisible, e.why);
}

TEST(CgaClusterSizeMicrotest, EmptyGrid_PlainLaunch) {
  EXPECT_EQ(0, Effective(4, true, 16, 0, 1000).size);
}

TEST(CgaClusterSizeMicrotest, TooFewActiveClusters_PlainLaunch) {
  Eff e = Effective(4, true, 16, 64, 15);  // 15 * 4 < 64 workgroups
  EXPECT_EQ(0, e.size);
  EXPECT_EQ(rcclCgaFallbackNotCoResident, e.why);
}

TEST(CgaClusterSizeMicrotest, ActiveClustersExactlyCoverGrid_UsesRequestedSize) {
  EXPECT_EQ(4, Effective(4, true, 16, 64, 16).size);
}

TEST(CgaClusterSizeMicrotest, ActiveClustersUnknown_SkipsCoResidencyCheck) {
  EXPECT_EQ(4, Effective(4, true, 16, 64, -1).size);
}

TEST(CgaClusterSizeMicrotest, NullReason_StillReturnsSize) {
  EXPECT_EQ(8, rcclCgaEffectiveClusterSize(8, true, 16, 64, -1, nullptr));
}

TEST(CgaClusterSizeMicrotest, EveryFallback_HasDescription) {
  for (int r = rcclCgaFallbackNone; r <= rcclCgaFallbackGraphCapture; r++) {
    EXPECT_STRNE("unknown", rcclCgaFallbackString((rcclCgaFallback)r)) << r;
  }
}

// ---- platform default and cap ----

TEST(CgaClusterConfigMicrotest, AmdDefault_IsOff) { EXPECT_EQ(0, NCCL_CGA_CLUSTER_SIZE_DEFAULT); }

TEST(CgaClusterConfigMicrotest, AmdCap_IsGfx1250HardwareMax) { EXPECT_EQ(16, NCCL_MAX_CGA_CLUSTER_SIZE); }

// ---- launch attributes ----

#ifdef HIP_CLUSTER_LAUNCH
TEST(CgaClusterAttrsMicrotest, ClusterSize_EmitsOnlyClusterDimension) {
  hipLaunchAttribute attrs[4] = {};
  int n = rcclCgaLaunchAttrs(attrs, 4, 4);
  ASSERT_EQ(1, n);
  EXPECT_EQ(hipLaunchAttributeClusterDimension, attrs[0].id);
  EXPECT_EQ(4u, attrs[0].val.clusterDim.x);
  EXPECT_EQ(1u, attrs[0].val.clusterDim.y);
  EXPECT_EQ(1u, attrs[0].val.clusterDim.z);
  for (int i = 0; i < n; i++) EXPECT_NE(hipLaunchAttributeClusterSchedulingPolicyPreference, attrs[i].id);
}

TEST(CgaClusterAttrsMicrotest, PlainSize_EmitsNoAttributes) {
  hipLaunchAttribute attrs[1] = {};
  EXPECT_EQ(0, rcclCgaLaunchAttrs(attrs, 1, 0));
  EXPECT_EQ(0, rcclCgaLaunchAttrs(attrs, 1, 1));
}

TEST(CgaClusterAttrsMicrotest, NoRoom_EmitsNoAttributes) {
  hipLaunchAttribute attrs[1] = {};
  EXPECT_EQ(0, rcclCgaLaunchAttrs(attrs, 0, 4));
  EXPECT_EQ(0, rcclCgaLaunchAttrs(nullptr, 1, 4));
}
#endif

}  // namespace
