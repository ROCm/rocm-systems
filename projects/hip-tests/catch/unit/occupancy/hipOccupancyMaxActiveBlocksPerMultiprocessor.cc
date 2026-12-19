/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Testcase Scenarios :
Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Positive_RangeValidation - Test correct execution
of hipOccupancyMaxActiveBlocksPerMultiprocessor for diffrent parameter values
Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Positive_TemplateInvocation - Test correct
execution of hipOccupancyMaxActiveBlocksPerMultiprocessor template for diffrent parameter values
Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Negative_Parameters - Test unsuccessful execution
of hipOccupancyMaxActiveBlocksPerMultiprocessor api when parameters are invalid
*/
#include "occupancy_common.hh"
#include <hip/hip_cooperative_groups.h>
#include <limits>

static __global__ void f1(float* a) { *a = 1.0; }

template <typename T> static __global__ void f2(T* a) { *a = 1; }

// we must use a template parameter to specify the number of barriers; using LDS dynamic memory to
// store barriers is not possible, it needs to be known at compile time
template <size_t NumBarriers>
static __global__ void kernWithNamedBarriers()
{
#if defined(__AMDGCN__) && __has_builtin(__builtin_amdgcn_s_barrier_init)
  __shared__ __amdgpu_named_workgroup_barrier_t barriers[NumBarriers];

  if (threadIdx.x < warpSize) {
    for (int i =0; i < NumBarriers; i++) {
        __builtin_amdgcn_s_barrier_init(&barriers[i], 2);
    }
  }

  // this will hang if there is oversubscription; but on a correct occupancy calculation this kernel
  // must terminate ok
  cooperative_groups::this_grid().sync();
#endif
}

HIP_TEST_CASE(Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Negative_Parameters) {
  int numBlocks = 0;
  int blockSize = 0;
  int gridSize = 0;

  // Get potential blocksize
  HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&gridSize, &blockSize, f1, 0, 0));

  // Common negative tests
  MaxActiveBlocksPerMultiprocessorNegative(
      [](int* numBlocks, int blockSize, size_t dynSharedMemPerBlk) {
        return hipOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, f1, blockSize,
                                                            dynSharedMemPerBlk);
      },
      blockSize);

  SECTION("Kernel function is NULL") {
    HIP_CHECK_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, NULL, blockSize, 0),
                    hipErrorInvalidDeviceFunction);
  }

  SECTION("Block size is 0 and dynSharedMemPerBlk is max") {
    const hipError_t ret = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocks, f1, 0, std::numeric_limits<std::size_t>::max());
    REQUIRE(ret != hipSuccess);
  }
}

HIP_TEST_CASE(Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Positive_RangeValidation) {
  hipDeviceProp_t devProp;
  int blockSize = 0;
  int gridSize = 0;

  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  SECTION("dynSharedMemPerBlk = 0") {
    // Get potential blocksize
    HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&gridSize, &blockSize, f1, 0, 0));

    MaxActiveBlocksPerMultiprocessor(
        [blockSize](int* numBlocks) {
          return hipOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, f1, blockSize, 0);
        },
        blockSize, devProp.maxThreadsPerMultiProcessor);
  }
  SECTION("dynSharedMemPerBlk = sharedMemPerBlock") {
    // Get potential blocksize
    HIP_CHECK(
        hipOccupancyMaxPotentialBlockSize(&gridSize, &blockSize, f1, devProp.sharedMemPerBlock, 0));

    MaxActiveBlocksPerMultiprocessor(
        [blockSize, devProp](int* numBlocks) {
          return hipOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, f1, blockSize,
                                                              devProp.sharedMemPerBlock);
        },
        blockSize, devProp.maxThreadsPerMultiProcessor);
  }
}

HIP_TEST_CASE(Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Positive_TemplateInvocation) {
  hipDeviceProp_t devProp;
  int blockSize = 0;
  int gridSize = 0;

  HIP_CHECK(hipGetDeviceProperties(&devProp, 0));

  SECTION("dynSharedMemPerBlk = 0") {
    // Get potential blocksize
    HIP_CHECK(hipOccupancyMaxPotentialBlockSize<void (*)(int*)>(&gridSize, &blockSize, f2, 0, 0));

    MaxActiveBlocksPerMultiprocessor(
        [blockSize](int* numBlocks) {
          return hipOccupancyMaxActiveBlocksPerMultiprocessor<void (*)(int*)>(numBlocks, f2,
                                                                              blockSize, 0);
        },
        blockSize, devProp.maxThreadsPerMultiProcessor);
  }

  SECTION("dynSharedMemPerBlk = sharedMemPerBlock") {
    // Get potential blocksize
    HIP_CHECK(hipOccupancyMaxPotentialBlockSize<void (*)(int*)>(&gridSize, &blockSize, f2,
                                                                devProp.sharedMemPerBlock, 0));

    MaxActiveBlocksPerMultiprocessor(
        [blockSize, devProp](int* numBlocks) {
          return hipOccupancyMaxActiveBlocksPerMultiprocessor<void (*)(int*)>(
              numBlocks, f2, blockSize, devProp.sharedMemPerBlock);
        },
        blockSize, devProp.maxThreadsPerMultiProcessor);
  }
}

HIP_TEST_CASE(Unit_hipOccupancyMaxActiveBlocksPerMultiprocessor_Positive_NamedBarriers) {
  int deviceId = -1;
  HIP_CHECK(hipGetDevice(&deviceId));

  if (!HipTest::areNamedBarriersSupported(deviceId)) {
    HIP_SKIP_TEST("Named barriers not supported in this device");
  }

  SECTION("basic")
  {
    constexpr int threads = 64;
    int blocksPerMultiprocessor;

    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor,
                                                           kernWithNamedBarriers<1>,
                                                           threads, 0));

    REQUIRE(blocksPerMultiprocessor == 16);
  }

  SECTION("multiple groups") {
    constexpr int threads = 64;
    int blocksPerMultiprocessor;

    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor,
                                                           kernWithNamedBarriers<9>,
                                                           threads, 0));

    REQUIRE(blocksPerMultiprocessor == 5);
  }

  SECTION("inside limit")
  {
    constexpr int threads = 64;
    int blocksPerMultiprocessor;

    // A work-group may allocate up to 16 additional barriers to use across all or a subset of the
    // waves in the work-group
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor,
                                                           kernWithNamedBarriers<16>,
                                                           threads, 0));

    REQUIRE(blocksPerMultiprocessor == 4);
  }

  SECTION("over limit")
  {
    constexpr int threads = 64;
    int blocksPerMultiprocessor;

    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor,
                                                           kernWithNamedBarriers<17>,
                                                           threads, 0));

    REQUIRE(blocksPerMultiprocessor == 0);
  }
}
