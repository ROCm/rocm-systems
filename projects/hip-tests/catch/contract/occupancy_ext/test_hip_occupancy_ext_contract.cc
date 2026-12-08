/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <contract_cleanup.hh>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>

namespace {
__global__ void OccupancyExtKernel(int* output) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && output != nullptr) {
    *output = 1;
  }
}
}  // namespace

// @asserts: hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags - the default-flags query returns the same block count as the non-flags query
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_Default_DefaultMatchesPlain) {
  // The default-flags occupancy query must agree with the non-flags query for
  // the same kernel and block size. The runtime documents that the default
  // occupancy flag is the baseline behavior, so both entry points must be
  // consistent.
  constexpr int kBlockSize = 64;
  constexpr size_t kDynamicSmem = 0;

  int num_blocks_plain = -1;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks_plain, OccupancyExtKernel,
                                                         kBlockSize, kDynamicSmem));
  REQUIRE(num_blocks_plain > 0);

  int num_blocks_with_flags = -1;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      &num_blocks_with_flags, OccupancyExtKernel, kBlockSize, kDynamicSmem, hipOccupancyDefault));
  REQUIRE(num_blocks_with_flags > 0);

  REQUIRE(num_blocks_with_flags == num_blocks_plain);
}

// @asserts: hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags - the disable-caching-override flag is accepted and yields a non-negative block count
HIP_TEST_CASE(
    Contract_OccupancyExt_HipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_Default_DisableCachingOverrideSucceeds) {
  // The disable-caching-override flag must be accepted by the with-flags query
  // and must return a non-negative occupancy. The value may legitimately differ
  // from the default-flags query, so no equality is asserted.
  constexpr int kBlockSize = 64;
  constexpr size_t kDynamicSmem = 0;

  int num_blocks = -1;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      &num_blocks, OccupancyExtKernel, kBlockSize, kDynamicSmem,
      hipOccupancyDisableCachingOverride));

  REQUIRE(num_blocks >= 0);
}

// @asserts: hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags - rejects a null output pointer and an invalid flag value with hipErrorInvalidValue
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_Default_RejectsInvalidInputs) {
  // A null output pointer and an invalid flag value must both be rejected with
  // hipErrorInvalidValue.
  constexpr int kBlockSize = 64;
  constexpr size_t kDynamicSmem = 0;

  HIP_CHECK_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                      nullptr, OccupancyExtKernel, kBlockSize, kDynamicSmem, hipOccupancyDefault),
                  hipErrorInvalidValue);

  int num_blocks = -1;
  const unsigned int invalid_flags = 0xFFFFFFFFu;
  HIP_CHECK_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                      &num_blocks, OccupancyExtKernel, kBlockSize, kDynamicSmem, invalid_flags),
                  hipErrorInvalidValue);
}

// BACKEND-DIFF: The cluster-occupancy queries (hipOccupancyMaxPotentialClusterSize,
// hipOccupancyMaxActiveClusters) and the hipLaunchAttributeClusterDimension
// attribute are AMD-only in this HIP release; the NVIDIA backend headers do not
// define them, so this contract builds only on AMD. The per-multiprocessor
// occupancy contracts above are portable. Parity would require NVIDIA to expose
// the cluster-occupancy query wrappers (CUDA has the underlying cluster APIs).
#if HT_AMD
// @asserts: hipOccupancyMaxPotentialClusterSize - on cluster-capable devices the cluster-occupancy queries report a usable range (size >= 1, active clusters >= 0)
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxPotentialClusterSize_ClusterQueries_CapabilityGatedRange) {
  int current_device = 0;
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDevice(&current_device));
  HIP_CHECK(hipGetDeviceProperties(&props, current_device));

  if (!props.clusterLaunch) {
    HIP_SKIP_TEST("Cluster launch is not supported on this device.");
    return;
  }

  // Build a minimal launch configuration with a single cluster-dimension
  // attribute. The cluster queries must succeed and report a usable range: a
  // maximum cluster size of at least one block and a non-negative count of
  // concurrently active clusters.
  hipLaunchAttribute cluster_attr{};
  cluster_attr.id = hipLaunchAttributeClusterDimension;
  cluster_attr.val.clusterDim.x = 1;
  cluster_attr.val.clusterDim.y = 1;
  cluster_attr.val.clusterDim.z = 1;

  hipLaunchConfig_t config{};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(128, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = nullptr;
  config.attrs = &cluster_attr;
  config.numAttrs = 1;

  const void* kernel = reinterpret_cast<const void*>(&OccupancyExtKernel);

  int cluster_size = -1;
  HIP_CHECK(hipOccupancyMaxPotentialClusterSize(&cluster_size, kernel, &config));
  REQUIRE(cluster_size >= 1);

  int num_clusters = -1;
  HIP_CHECK(hipOccupancyMaxActiveClusters(&num_clusters, kernel, &config));
  REQUIRE(num_clusters >= 0);
}

namespace {
struct ClusterQuery {
  hipLaunchAttribute attr{};
  hipLaunchConfig_t config{};
  const void* kernel = reinterpret_cast<const void*>(&OccupancyExtKernel);

  ClusterQuery() {
    attr.id = hipLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = 4;
    attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    config.gridDim = dim3(1024);
    config.blockDim = dim3(128);
    config.attrs = &attr;
    config.numAttrs = 1;
  }

  std::pair<int, int> Query(hipStream_t stream) {
    config.stream = stream;
    int size = -1, active = -1;
    HIP_CHECK(hipOccupancyMaxPotentialClusterSize(&size, kernel, &config));
    HIP_CHECK(hipOccupancyMaxActiveClusters(&active, kernel, &config));
    return {size, active};
  }
};

void RequireUnmaskedEnvironment() {
  if (!TestContext::getEnvVar("ROC_GLOBAL_CU_MASK").empty() ||
      !TestContext::getEnvVar("HSA_CU_MASK").empty()) {
    HIP_SKIP_TEST("An external CU mask can change the effective stream mask.");
  }
}

int ClusterDevice() {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  if (!props.clusterLaunch) HIP_SKIP_TEST("Cluster launch is unavailable.");
  return device;
}
}  // namespace

// @asserts: hipOccupancyMaxActiveClusters - both cluster queries reject null arguments and invalid streams
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxActiveClusters_Stream_InvalidArguments) {
  ClusterQuery q;
  hipStream_t stale = nullptr;
  HIP_CHECK(hipStreamCreate(&stale));
  HIP_CHECK(hipStreamDestroy(stale));
  for (auto query : {hipOccupancyMaxActiveClusters, hipOccupancyMaxPotentialClusterSize}) {
    int out = -1;
    q.config.stream = nullptr;
    HIP_CHECK_ERROR(query(nullptr, q.kernel, &q.config), hipErrorInvalidValue);
    HIP_CHECK_ERROR(query(&out, q.kernel, nullptr), hipErrorInvalidValue);
    q.config.stream = stale;
    HIP_CHECK_ERROR(query(&out, q.kernel, &q.config), hipErrorInvalidHandle);
  }
}

// @asserts: hipOccupancyMaxPotentialClusterSize - both queries agree for default and unrestricted streams
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxPotentialClusterSize_Stream_Defaults) {
  hip::contract::ContractCleanup cleanup;
  ClusterDevice();
  ClusterQuery q;
  const auto baseline = q.Query(nullptr);
  REQUIRE(q.Query(hipStreamLegacy) == baseline);
  REQUIRE(q.Query(hipStreamPerThread) == baseline);
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  REQUIRE(q.Query(stream) == baseline);
}

// @asserts: hipOccupancyMaxPotentialClusterSize - both queries retain the stream device without changing the caller's device
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxPotentialClusterSize_Stream_OwningDevice) {
  hip::contract::ContractCleanup cleanup;
  RequireUnmaskedEnvironment();
  const int owner = ClusterDevice();
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  // Identical GPUs can give the same default answer even if the stream is ignored.
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, owner));
  std::vector<uint32_t> mask((props.multiProcessorCount + 31) / 32, 0);
  mask[0] = 0x3;  // Too few units for the four-block cluster.
  hipStream_t masked = nullptr;
  HIP_CHECK(hipExtStreamCreateWithCUMask(&masked, mask.size(), mask.data()));
  cleanup.Add([masked] { (void)hipStreamDestroy(masked); });
  cleanup.Add([owner] { (void)hipSetDevice(owner); });

  ClusterQuery q;
  const auto baseline = q.Query(nullptr);
  const auto restricted = q.Query(masked);
  REQUIRE(restricted.first < baseline.first);
  REQUIRE(restricted.second == 0);
  REQUIRE(baseline.second > 0);

  if (count < 2) HIP_SKIP_TEST("Requires two devices.");
  const int other = (owner + 1) % count;
  HIP_CHECK(hipSetDevice(other));
  REQUIRE(q.Query(stream) == baseline);
  REQUIRE(q.Query(masked) == restricted);
  int current = -1;
  HIP_CHECK(hipGetDevice(&current));
  REQUIRE(current == other);
}

// @asserts: hipOccupancyMaxActiveClusters - equal-sized masks can admit different cluster sizes and active counts
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxActiveClusters_Stream_DistributedMask) {
  RequireUnmaskedEnvironment();
  hip::contract::ContractCleanup cleanup;
  const int device = ClusterDevice();
  int xccs = 0;
  HIP_CHECK(hipDeviceGetAttribute(&xccs, hipDeviceAttributeNumberOfXccs, device));
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  if (xccs < 4 || std::string(props.gcnArchName).find("gfx1250") != 0) {
    HIP_SKIP_TEST("Requires gfx1250 with at least four interleaved XCCs.");
  }
  ClusterQuery q;
  const auto full = q.Query(nullptr);
  REQUIRE(full.first >= 4);
  REQUIRE(full.second > 0);

  // Eight consecutive bits select at most two WGPs per XCC on this topology.
  std::vector<uint32_t> mask((props.multiProcessorCount + 31) / 32, 0);
  mask[0] = 0xff;
  hipStream_t stream = nullptr;
  HIP_CHECK(hipExtStreamCreateWithCUMask(&stream, mask.size(), mask.data()));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });
  const auto restricted = q.Query(stream);
  REQUIRE(restricted.first > 0);
  REQUIRE(restricted.first <= (8 + xccs - 1) / xccs);
  REQUIRE(restricted.second == 0);

  // A mask with eight units on a single two-SE XCC can host a four-block cluster.
  if (props.multiProcessorCount >= 8 * xccs) {
    mask[0] = 0;
    for (int i = 0; i < 8; ++i) {
      const int bit = i * xccs;
      mask[bit / 32] |= 1u << (bit % 32);
    }
    hipStream_t concentrated = nullptr;
    HIP_CHECK(hipExtStreamCreateWithCUMask(&concentrated, mask.size(), mask.data()));
    cleanup.Add([concentrated] { (void)hipStreamDestroy(concentrated); });
    const auto available = q.Query(concentrated);
    REQUIRE(available.first >= 4);
    REQUIRE(available.first <= 8);
    REQUIRE(available.second > 0);
    REQUIRE(available.second <= full.second);
  }
}

// @asserts: hipOccupancyMaxActiveClusters - both queries honor execution-context resources and reject detached streams
HIP_TEST_CASE(Contract_OccupancyExt_HipOccupancyMaxActiveClusters_Stream_ExecutionContext) {
  RequireUnmaskedEnvironment();
  const int device = ClusterDevice();
  hipExecutionCtx_t ctx = nullptr;
  hip::contract::ContractCleanup cleanup;
  hipDevResource all{}, part{}, remainder{};
  unsigned groups = 1;
  const auto supported = [](hipError_t status) {
    if (status == hipErrorNotSupported) HIP_SKIP_TEST("Execution contexts are unavailable.");
    HIP_CHECK(status);
  };
  supported(hipDeviceGetDevResource(device, &all, hipDevResourceTypeSm));
  supported(hipDevSmResourceSplitByCount(&part, &groups, &all, &remainder, 0, 1));
  if (!groups || part.sm.smCount >= 4) HIP_SKIP_TEST("Requires a partition below four units.");
  hipDevResourceDesc_t desc{};
  supported(hipDevResourceGenerateDesc(&desc, &part, 1));
  supported(hipGreenCtxCreate(&ctx, desc, device, 0));
  cleanup.Add([&ctx] {
    if (ctx) (void)hipExecutionCtxDestroy(ctx);
  });
  hipStream_t stream = nullptr;
  supported(hipExecutionCtxStreamCreate(&stream, ctx, hipStreamNonBlocking, 0));
  cleanup.Add([stream] { (void)hipStreamDestroy(stream); });

  ClusterQuery q;
  const auto restricted = q.Query(stream);
  REQUIRE(restricted.first > 0);
  REQUIRE(restricted.first <= part.sm.smCount);
  REQUIRE(restricted.second == 0);
  HIP_CHECK(hipExecutionCtxDestroy(ctx));
  ctx = nullptr;
  int out = -1;
  HIP_CHECK_ERROR(hipOccupancyMaxActiveClusters(&out, q.kernel, &q.config), hipErrorStreamDetached);
  HIP_CHECK_ERROR(hipOccupancyMaxPotentialClusterSize(&out, q.kernel, &q.config),
                  hipErrorStreamDetached);
}
#endif  // HT_AMD
