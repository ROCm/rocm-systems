/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_CGA_CLUSTER_H_
#define RCCL_CGA_CLUSTER_H_

#include <hip/hip_runtime.h>

// NCCL CGA cluster size mapped to HIP workgroup clusters (gfx1250 only). 0 means a plain launch.

// Why a requested cluster size was reduced; logged once per launch shape.
enum rcclCgaFallback {
  rcclCgaFallbackNone = 0,
  rcclCgaFallbackNotRequested,   // requested size <= 1
  rcclCgaFallbackUnsupported,    // arch or device cannot launch clusters
  rcclCgaFallbackClamped,        // reduced to the device / kernel maximum (still clustered)
  rcclCgaFallbackGridNotDivisible,
  rcclCgaFallbackNotCoResident,  // not every cluster fits on the device at once
  rcclCgaFallbackGraphCapture,   // clusters disabled under stream capture
};

const char* rcclCgaFallbackString(enum rcclCgaFallback reason);

// Device-wide gate: true only for gfx1250 devices that report cluster launch support.
bool rcclCgaDeviceSupported(const char* archName, int clusterLaunchProp);

// Effective cluster size for a launch; 0 for a plain launch. maxClusterSize is the queried
// kernel/device limit (<= 0 if unknown/unsupported); maxActiveClusters < 0 skips the co-residency check.
int rcclCgaEffectiveClusterSize(int requested, bool deviceSupported, int maxClusterSize, unsigned gridX,
                                int maxActiveClusters, enum rcclCgaFallback* reason);

#ifdef HIP_CLUSTER_LAUNCH
// Fills attrs with the cluster dimension only; AMD rejects the scheduling-policy attribute
// (no SPREAD equivalent), so it is never added. Returns the attribute count.
int rcclCgaLaunchAttrs(hipLaunchAttribute* attrs, int maxAttrs, int clusterSize);
#endif

#endif
