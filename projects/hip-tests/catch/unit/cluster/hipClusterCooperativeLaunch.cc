/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Kernel launches that set both the cooperative and the cluster dimension launch attributes.

#include <hip_test_common.hh>
#include <resource_guards.hh>
#include <utils.hh>
#include <hip/hip_cooperative_groups.h>

#include <vector>

#include "ClusterHelper.hpp"

namespace cg = cooperative_groups;

namespace {

constexpr unsigned int kBlocks = 4;
constexpr unsigned int kThreads = 64;
constexpr unsigned int kClusterX = 2;

// Every block records the cluster shape it runs in.
__global__ void RecordClusterDims(dim3* out) {
  if (threadIdx.x == 0) out[blockIdx.x] = cg::this_cluster().dim_blocks();
}

std::vector<hipLaunchAttribute> CooperativeClusterAttrs(bool cooperative_first) {
  hipLaunchAttribute cluster{};
  cluster.id = hipLaunchAttributeClusterDimension;
  cluster.val.clusterDim.x = kClusterX;
  cluster.val.clusterDim.y = 1;
  cluster.val.clusterDim.z = 1;
  hipLaunchAttribute cooperative{};
  cooperative.id = hipLaunchAttributeCooperative;
  cooperative.val.cooperative = 1;
  if (cooperative_first) return {cooperative, cluster};
  return {cluster, cooperative};
}

bool CooperativeClusterSupported() {
  return CheckTargetSupport() && DeviceAttributesSupport(0, hipDeviceAttributeCooperativeLaunch);
}

}  // namespace

/**
 * @addtogroup cluster
 * @{
 * @ingroup ClusterTest
 */

/**
 * Test Description
 * ------------------------
 *  - A kernel is launched with both hipLaunchAttributeCooperative and
 *    hipLaunchAttributeClusterDimension = {2, 1, 1}, in either attribute order, through
 *    hipLaunchKernelExC and hipDrvLaunchKernelEx. Every block must run in a 2x1x1 cluster.
 *
 * Test source
 * ------------------------
 *  - catch/unit/cluster/hipClusterCooperativeLaunch.cc
 *
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipClusterLaunch_Cooperative_ClusterDims) {
  if (!CooperativeClusterSupported()) {
    HIP_SKIP_TEST("Cooperative cluster launch is not supported on this device");
    return;
  }
  LinearAllocGuard<dim3> out_guard(LinearAllocs::hipMalloc, kBlocks * sizeof(dim3));
  dim3* d_out = out_guard.ptr();
  HIP_CHECK(hipMemset(d_out, 0, kBlocks * sizeof(dim3)));
  void* args[] = {&d_out};

  const bool cooperative_first = GENERATE(false, true);
  INFO("attribute order: " << (cooperative_first ? "cooperative first" : "cluster first"));
  std::vector<hipLaunchAttribute> attrs = CooperativeClusterAttrs(cooperative_first);

  SECTION("hipLaunchKernelExC") {
    hipLaunchConfig_t config{};
    config.gridDim = dim3(kBlocks);
    config.blockDim = dim3(kThreads);
    config.attrs = attrs.data();
    config.numAttrs = static_cast<unsigned int>(attrs.size());
    HIP_CHECK(hipLaunchKernelExC(&config, reinterpret_cast<const void*>(RecordClusterDims), args));
  }
  SECTION("hipDrvLaunchKernelEx") {
    hipFunction_t func = nullptr;
    HIP_CHECK(hipGetFuncBySymbol(&func, reinterpret_cast<const void*>(RecordClusterDims)));
    HIP_LAUNCH_CONFIG config{};
    config.gridDimX = kBlocks;
    config.gridDimY = 1;
    config.gridDimZ = 1;
    config.blockDimX = kThreads;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.attrs = attrs.data();
    config.numAttrs = static_cast<unsigned int>(attrs.size());
    HIP_CHECK(hipDrvLaunchKernelEx(&config, func, args, nullptr));
  }
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<dim3> out(kBlocks);
  HIP_CHECK(hipMemcpy(out.data(), d_out, kBlocks * sizeof(dim3), hipMemcpyDeviceToHost));
  for (unsigned int b = 0; b < kBlocks; ++b) {
    INFO("block " << b);
    REQUIRE(out[b].x == kClusterX);
    REQUIRE(out[b].y == 1);
    REQUIRE(out[b].z == 1);
  }
}

/**
 * Test Description
 * ------------------------
 *  - A cooperative launch with hipLaunchAttributeClusterDimension = {2, 1, 1} is accepted with
 *    as many clusters as hipOccupancyMaxActiveClusters reports, and must fail with
 *    hipErrorCooperativeLaunchTooLarge with one cluster more.
 *
 * Test source
 * ------------------------
 *  - catch/unit/cluster/hipClusterCooperativeLaunch.cc
 *
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.0
 */
HIP_TEST_CASE(Unit_hipClusterLaunch_Cooperative_Negative_TooManyClusters) {
  if (!CooperativeClusterSupported()) {
    HIP_SKIP_TEST("Cooperative cluster launch is not supported on this device");
    return;
  }
  const void* kernel = reinterpret_cast<const void*>(RecordClusterDims);
  std::vector<hipLaunchAttribute> attrs = CooperativeClusterAttrs(false);
  hipLaunchConfig_t config{};
  config.gridDim = dim3(kClusterX);
  config.blockDim = dim3(kThreads);
  config.attrs = attrs.data();
  config.numAttrs = static_cast<unsigned int>(attrs.size());
  int max_clusters = 0;
  HIP_CHECK(hipOccupancyMaxActiveClusters(&max_clusters, kernel, &config));
  REQUIRE(max_clusters > 0);

  const unsigned int max_blocks = static_cast<unsigned int>(max_clusters) * kClusterX;
  LinearAllocGuard<dim3> out_guard(LinearAllocs::hipMalloc,
                                   (max_blocks + kClusterX) * sizeof(dim3));
  dim3* d_out = out_guard.ptr();
  void* args[] = {&d_out};

  config.gridDim = dim3(max_blocks);
  HIP_CHECK(hipLaunchKernelExC(&config, kernel, args));
  HIP_CHECK(hipDeviceSynchronize());

  config.gridDim = dim3(max_blocks + kClusterX);
  HIP_CHECK_ERROR(hipLaunchKernelExC(&config, kernel, args), hipErrorCooperativeLaunchTooLarge);
  HIP_CHECK_ERROR(hipGetLastError(), hipErrorCooperativeLaunchTooLarge);
}

/**
 * End doxygen group ClusterTest.
 * @}
 */
