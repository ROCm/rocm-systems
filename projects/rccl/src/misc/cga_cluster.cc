/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "cga_cluster.h"

#include "archinfo.h"

const char* rcclCgaFallbackString(enum rcclCgaFallback reason) {
  switch (reason) {
  case rcclCgaFallbackNone:
    return "none";
  case rcclCgaFallbackNotRequested:
    return "not requested";
  case rcclCgaFallbackUnsupported:
    return "device does not support cluster launch";
  case rcclCgaFallbackClamped:
    return "clamped to kernel max cluster size";
  case rcclCgaFallbackGridNotDivisible:
    return "grid not divisible by cluster size";
  case rcclCgaFallbackNotCoResident:
    return "clusters cannot all be resident";
  case rcclCgaFallbackGraphCapture:
    return "disabled under graph capture";
  }
  return "unknown";
}

bool rcclCgaDeviceSupported(const char* archName, int clusterLaunchProp) {
  // compCap >= 90 is NCCL's gate; on AMD every recent arch passes it, so gate on arch + capability.
  return archName != nullptr && IsArchMatch(archName, "gfx1250") && clusterLaunchProp != 0;
}

int rcclCgaEffectiveClusterSize(int requested, bool deviceSupported, int maxClusterSize, unsigned gridX,
                                int maxActiveClusters, enum rcclCgaFallback* reason) {
  enum rcclCgaFallback why = rcclCgaFallbackNone;
  int size = requested;
  if (size <= 1) {
    why = rcclCgaFallbackNotRequested;
    size = 0;
  } else if (!deviceSupported || maxClusterSize <= 1) {
    why = rcclCgaFallbackUnsupported;
    size = 0;
  } else {
    if (size > maxClusterSize) {
      why = rcclCgaFallbackClamped;
      size = maxClusterSize;
    }
    // As NCCL: a grid not divisible by the cluster size gets no clustering (NCCL's size 1).
    if (gridX == 0 || gridX % (unsigned)size != 0) {
      why = rcclCgaFallbackGridNotDivisible;
      size = 0;
    } else if (maxActiveClusters >= 0 && (long long)maxActiveClusters * size < (long long)gridX) {
      // RCCL channels spin on peers, so a partially resident grid could hang.
      why = rcclCgaFallbackNotCoResident;
      size = 0;
    }
  }
  if (reason) *reason = why;
  return size;
}

#ifdef HIP_CLUSTER_LAUNCH
int rcclCgaLaunchAttrs(hipLaunchAttribute* attrs, int maxAttrs, int clusterSize) {
  if (attrs == nullptr || maxAttrs < 1 || clusterSize <= 1) return 0;
  attrs[0] = {};
  attrs[0].id = hipLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = (unsigned)clusterSize;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  return 1;
}
#endif
