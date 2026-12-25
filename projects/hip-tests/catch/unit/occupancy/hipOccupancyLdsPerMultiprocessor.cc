/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Testcase Scenarios :
Unit_hipOccupancy_Positive_SharedMemPerMultiprocessorConsistency - Validate that the shared memory
fields of hipDeviceProp_t agree with each other. On targets with a WGP (2 CUs sharing one LDS pool)
the per multiprocessor pool is larger than the per block limit, and both per multiprocessor fields
have to report that same pool.
Unit_hipOccupancy_Positive_OccupancyMatchesSharedMemPerMultiprocessor - Validate that the occupancy
reported by hipOccupancyMaxActiveBlocksPerMultiprocessor never claims more LDS than
sharedMemPerMultiprocessor advertises, i.e. that the API and the device properties describe the
same pool in the same unit.
Unit_hipOccupancy_Positive_ZeroLdsMatchesThreadLimit - Validate that a kernel which uses no LDS is
limited only by maxThreadsPerMultiProcessor, i.e. that the occupancy is reported per the same
multiprocessor that multiProcessorCount counts.
Unit_hipOccupancy_Positive_WgpModeDoublesLdsPool - Validate that on gfx10, gfx11 and gfx12 (before
gfx1250), which run in WGP mode unless GPU_ENABLE_WGP_MODE=0, a multiprocessor is a WGP with twice
the LDS of a block, and that two blocks each using the per block maximum fit on it.
Unit_hipOccupancy_Positive_LdsAbovePerBlockLimitIsZero - Validate that a block whose static plus
dynamic LDS exceeds sharedMemPerBlock gets an occupancy of 0 and no suggested block size, also on
targets where the per multiprocessor pool (a WGP) is larger than the per block limit, and when the
dynamic size is so large that static plus dynamic wraps around (SIZE_MAX with static LDS).

Note: the LDS allocation granularity is not exposed through hipDeviceProp_t, so these tests avoid
depending on it. They verify that the occupancy API and the device properties stay consistent with
each other, which no single field can be checked against on its own. Verifying that the pool is
physically correct requires measuring co-residency on the device.
*/

#include "occupancy_common.hh"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

static __global__ void dynLdsKernel(unsigned int* out) {
  extern __shared__ unsigned int smem[];
  if (threadIdx.x == UINT_MAX) {  // never taken; keeps smem live
    out[0] = smem[0];
  }
}

static __global__ void staticDynLdsKernel(unsigned int* out) {
  __shared__ unsigned int st[2];
  extern __shared__ unsigned int smem[];
  st[threadIdx.x & 1] = threadIdx.x;
  smem[threadIdx.x] = threadIdx.x;
  __syncthreads();
  if (threadIdx.x == 0) {
    out[blockIdx.x] = st[1] + smem[blockDim.x - 1];
  }
}

HIP_TEST_CASE(Unit_hipOccupancy_Positive_SharedMemPerMultiprocessorConsistency) {
  hipDeviceProp_t devProp;
  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  REQUIRE(devProp.sharedMemPerBlock > 0);
  REQUIRE(devProp.sharedMemPerMultiprocessor > 0);

  // A multiprocessor holds at least one maximally sized block, and its pool is a whole number of
  // per block limits (1x in CU mode, 2x when a WGP of 2 CUs is the multiprocessor).
  REQUIRE(devProp.sharedMemPerMultiprocessor >= devProp.sharedMemPerBlock);
  REQUIRE((devProp.sharedMemPerMultiprocessor % devProp.sharedMemPerBlock) == 0);

  // Both per multiprocessor fields describe the same pool and are filled in by separate code
  // paths, so they must not drift apart.
  REQUIRE(devProp.maxSharedMemoryPerMultiProcessor == devProp.sharedMemPerMultiprocessor);

}

HIP_TEST_CASE(Unit_hipOccupancy_Positive_OccupancyMatchesSharedMemPerMultiprocessor) {
  hipDeviceProp_t devProp;
  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  const int blockSize = devProp.warpSize * 2;
  REQUIRE(blockSize <= devProp.maxThreadsPerBlock);

  int prevNumBlocks = std::numeric_limits<int>::max();
  size_t prevLds = 0;

  // Sizing the request as a fraction of the advertised pool keeps this independent of the LDS
  // allocation granularity: rounding up can only ever reduce the block count, never raise it.
  // The fractions are walked from smallest to largest request so that the monotonicity check
  // below sees a strictly growing LDS size.
  for (const int fraction : {16, 8, 4, 3, 2}) {
    const size_t dynLds = devProp.sharedMemPerMultiprocessor / fraction;
    if (dynLds == 0 || dynLds > devProp.sharedMemPerBlock) {
      continue;  // a single block cannot allocate more than the per block limit
    }

    int numBlocks = 0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocks, reinterpret_cast<const void*>(dynLdsKernel), blockSize, dynLds));

    INFO("dynLds = " << dynLds << ", numBlocks = " << numBlocks);
    REQUIRE(numBlocks >= 1);

    // The blocks reported as co-resident must fit in the advertised pool. This fails if the
    // occupancy calculation and the reported property disagree about the size of a
    // multiprocessor's LDS.
    REQUIRE(static_cast<size_t>(numBlocks) * dynLds <= devProp.sharedMemPerMultiprocessor);

    // And they must still fit in the thread budget of the same multiprocessor.
    REQUIRE((numBlocks * blockSize) <= devProp.maxThreadsPerMultiProcessor);

    // Occupancy cannot rise as a block asks for more LDS.
    if (prevLds != 0 && dynLds > prevLds) {
      REQUIRE(numBlocks <= prevNumBlocks);
    }
    prevNumBlocks = numBlocks;
    prevLds = dynLds;
  }
}

HIP_TEST_CASE(Unit_hipOccupancy_Positive_ZeroLdsMatchesThreadLimit) {
  hipDeviceProp_t devProp;
  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  const int blockSize = devProp.warpSize * 2;
  REQUIRE(blockSize <= devProp.maxThreadsPerBlock);

  if ((devProp.maxThreadsPerMultiProcessor % blockSize) != 0) {
    WARN("maxThreadsPerMultiProcessor is not a multiple of the block size; skipping");
    return;
  }

  int numBlocks = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
      &numBlocks, reinterpret_cast<const void*>(dynLdsKernel), blockSize, 0));

  // With no LDS in play the only limit left is the thread budget, so the two have to agree. They
  // are only comparable if both are expressed per the same multiprocessor, which is what this
  // checks: a kernel scheduled on a smaller unit than multiProcessorCount counts would report
  // proportionally fewer blocks here.
  INFO("blockSize = " << blockSize << ", numBlocks = " << numBlocks);
  REQUIRE((numBlocks * blockSize) == devProp.maxThreadsPerMultiProcessor);
}

namespace {
// True for the targets whose runtime defaults to WGP mode: gfx10, gfx11 and gfx12 before gfx1250.
bool RunsInWgpMode(const hipDeviceProp_t& devProp) {
  const char* env = std::getenv("GPU_ENABLE_WGP_MODE");
  // Parsed as the runtime parses a bool flag: on only for "true" or a non-zero number.
  if (env != nullptr && std::strcmp(env, "true") != 0 && std::atoi(env) == 0) {
    return false;
  }
  const std::string arch = devProp.gcnArchName;
  if (arch.rfind("gfx1", 0) != 0 || arch.size() < 7) {
    return false;  // gfx9 and older have no WGP
  }
  return arch.rfind("gfx125", 0) != 0;
}
}  // namespace

HIP_TEST_CASE(Unit_hipOccupancy_Positive_WgpModeDoublesLdsPool) {
  hipDeviceProp_t devProp;
  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  const size_t expectedPool = devProp.sharedMemPerBlock * (RunsInWgpMode(devProp) ? 2 : 1);
  INFO("arch " << devProp.gcnArchName << ", sharedMemPerBlock " << devProp.sharedMemPerBlock
               << ", sharedMemPerMultiprocessor " << devProp.sharedMemPerMultiprocessor);
  REQUIRE(devProp.sharedMemPerMultiprocessor == expectedPool);
  REQUIRE(devProp.maxSharedMemoryPerMultiProcessor == expectedPool);

  // One wave per block keeps the thread budget out of the way, so LDS is the only limit.
  int numBlocks = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
      &numBlocks, reinterpret_cast<const void*>(dynLdsKernel), devProp.warpSize,
      devProp.sharedMemPerBlock));
  REQUIRE(static_cast<size_t>(numBlocks) == expectedPool / devProp.sharedMemPerBlock);
}

HIP_TEST_CASE(Unit_hipOccupancy_Positive_LdsAbovePerBlockLimitIsZero) {
  hipDeviceProp_t devProp;
  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  hipFuncAttributes attr;
  HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(staticDynLdsKernel)));
  const size_t staticLds = attr.sharedSizeBytes;
  REQUIRE(staticLds > 0);
  REQUIRE(staticLds < devProp.sharedMemPerBlock);

  const int blockSize = devProp.warpSize * 2;
  const size_t maxDynLds = devProp.sharedMemPerBlock - staticLds;

  // The largest block that fits the per block limit is resident.
  int numBlocks = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
      &numBlocks, reinterpret_cast<const void*>(staticDynLdsKernel), blockSize, maxDynLds));
  REQUIRE(numBlocks >= 1);

  int gridSize = 0;
  int suggestedBlockSize = 0;
  HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&gridSize, &suggestedBlockSize, staticDynLdsKernel,
                                              maxDynLds, 0));
  REQUIRE(gridSize > 0);
  REQUIRE(suggestedBlockSize > 0);

  // Anything above it cannot be launched, so it cannot be resident either, even if it would fit
  // the per multiprocessor pool (sharedMemPerMultiprocessor, 2x sharedMemPerBlock on a WGP).
  // The last two wrap around when the static LDS is added: SIZE_MAX to staticLds - 1, and
  // SIZE_MAX - staticLds + 1 to 0. Neither may be read as a small request.
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();
  for (const size_t dynLds :
       {maxDynLds + 1, maxDynLds + 8, devProp.sharedMemPerBlock,
        devProp.sharedMemPerMultiprocessor - staticLds, kSizeMax, kSizeMax - staticLds + 1}) {
    if (dynLds <= maxDynLds) {
      continue;
    }
    INFO("static LDS = " << staticLds << ", dynamic LDS = " << dynLds);

    numBlocks = -1;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocks, reinterpret_cast<const void*>(staticDynLdsKernel), blockSize, dynLds));
    REQUIRE(numBlocks == 0);

    gridSize = -1;
    suggestedBlockSize = -1;
    HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&gridSize, &suggestedBlockSize,
                                                staticDynLdsKernel, dynLds, 0));
    REQUIRE(gridSize == 0);
    REQUIRE(suggestedBlockSize == 0);
  }
}
