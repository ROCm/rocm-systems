/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Test the Grid_Launch syntax.

#include <hip_test_kernels.hh>
#include <hip_test_checkers.hh>
#include <hip_test_common.hh>

#include "hip/hip_ext.h"

static unsigned threadsPerBlock = 256;
static unsigned blocksPerCU = 6;

struct _t {
  double _a, _b, _c, _d, _e, _f, _g, _h, _i, _j;
};

typedef struct _t _T;

__global__ void sKernel(_T s, double* a) {
  *a = s._a + s._b + s._c + s._d + s._e + s._f + s._g + s._h + s._i + s._j;
}

__global__ void mKernel(char f, int16_t a, int b, double c, int16_t d, int e, double* res) {
  *res = a + b + c + d + e + f;
}

void testMixData() {
  double m = 0;
  double* d_m;
  HIP_CHECK(hipMalloc(&d_m, sizeof(double)));
  int a = 1, e = 10;
  int16_t b = 2, d = 4;
  double c = 3.0;
  char ff = 10;
  hipExtLaunchKernelGGL(mKernel, 1, 1, 0, 0, nullptr, nullptr, 0, ff, b, a, c, d, e, d_m);
  HIP_CHECK(hipMemcpy(&m, d_m, sizeof(double), hipMemcpyDeviceToHost));
  REQUIRE(m == 30.0);
  HIP_CHECK(hipFree(d_m));
}

void testStruct() {
  double m = 0;
  double* d_m;
  HIP_CHECK(hipMalloc(&d_m, sizeof(double)));
  _T s{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  hipExtLaunchKernelGGL(sKernel, 1, 1, 0, 0, nullptr, nullptr, 0, s, d_m);
  HIP_CHECK(hipMemcpy(&m, d_m, sizeof(double), hipMemcpyDeviceToHost));
  REQUIRE(m == 55.0);
  HIP_CHECK(hipFree(d_m));
}

void test(size_t N) {
  size_t Nbytes = N * sizeof(int);
  int *A_d, *B_d, *C_d;
  int *A_h, *B_h, *C_h;

  HipTest::initArrays(&A_d, &B_d, &C_d, &A_h, &B_h, &C_h, N);

  unsigned blocks = HipTest::setNumBlocks(blocksPerCU, threadsPerBlock, N);

  HIP_CHECK(hipMemcpy(A_d, A_h, Nbytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(B_d, B_h, Nbytes, hipMemcpyHostToDevice));

  hipExtLaunchKernelGGL(HipTest::vectorADD, dim3(blocks), dim3(threadsPerBlock), 0, 0, nullptr,
                        nullptr, 0, static_cast<const int*>(A_d), static_cast<const int*>(B_d), C_d,
                        N);

  HIP_CHECK(hipMemcpy(C_h, C_d, Nbytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipDeviceSynchronize());
  HipTest::checkVectorADD(A_h, B_h, C_h, N);
  HipTest::freeArrays(A_d, B_d, C_d, A_h, B_h, C_h, false);
}

/**
* @addtogroup hipExtLaunchKernelGGL hipExtLaunchKernelGGL
* @{
* @ingroup KernelTest
* `void hipExtLaunchKernelGGL(F kernel, const dim3& numBlocks, const dim3& dimBlocks,
                              std::uint32_t sharedMemBytes, hipStream_t stream,
                              hipEvent_t startEvent, hipEvent_t stopEvent, std::uint32_t flags,
                              Args... args)` -
* Launches kernel with dimention parameters and shared memory on stream with templated kernel and
arguments
*/

/**
 * Test Description
 * ------------------------
 *    - Test case to verify sample array with hipExtLaunchKernelGGL()
 * and verify the results.
 *    - Test case to verify struct data with hipExtLaunchKernelGGL()
 * and verify the results.
 *    - Test case to verify mix datatypes with hipExtLaunchKernelGGL()
 * and verify the results.

 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtLaunchKernelGGL.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.5
 */

HIP_TEST_CASE(Unit_hipExtLaunchKernelGGL) {
  SECTION("test run") {
    size_t N = isQuickLevel() ? 100 * 1024 : 4 * 1024 * 1024;
    test(N);
  }
  SECTION("testStruct run") { testStruct(); }
  SECTION("testMixData run") { testMixData(); }
}

/**
 * Test Description
 * ------------------------
 *    - Launches a kernel many times with a start event, which needs an interrupt signal for the
 * event's callback, and checks that device memory stays flat. Each such launch swaps the queue
 * slot's plain signal for an interrupt signal. While the event still holds the interrupt signal
 * when the slot comes up for reuse, the slot gets a spare signal instead. The plain signal that
 * was swapped out must be reused later; when it was not, the runtime allocated a new 64-signal
 * batch (2 MB of device memory) every 64 launches, 128 MB over 4096 launches. The leak needs
 * device-memory queue signals (large BAR, DEBUG_CLR_DEV_SIGNALS) and active wait; on other
 * configurations the check passes without exercising it.
 * Test source
 * ------------------------
 *    - catch/unit/kernel/hipExtLaunchKernelGGLBasic.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipExtLaunchKernelGGL_StartEvent_NoMemoryGrowth) {
  constexpr int kWarmup = 256;
  // An event recorded again within a few launches drops its signal before the slot is reused, and
  // then no spare is needed (measured: 4 pairs show no growth, 8 pairs 32 MB, 16 pairs 128 MB),
  // so the launches cycle through 16 event pairs, as a program timing many kernels does
  constexpr int kEventPairs = 16;
  // 4096 launches leak 128 MB without the fix, four times the limit below; more launches add
  // run time without making the check stronger
  constexpr int kLaunches = 4096;
  // A leak of 2 MB per 64 launches reaches 128 MB at 4096 launches (measured); with the fix the
  // growth measured 0 MB. 32 MB sits between the two, with room for the runtime's pools settling.
  constexpr size_t kMaxGrowthBytes = 32ull << 20;

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  hipEvent_t start[kEventPairs], stop[kEventPairs];
  for (int pair = 0; pair < kEventPairs; ++pair) {
    HIP_CHECK(hipEventCreate(&start[pair]));
    HIP_CHECK(hipEventCreate(&stop[pair]));
  }
  double* d_out;
  HIP_CHECK(hipMalloc(&d_out, sizeof(double)));

  // Synchronizing after each launch makes the event callback race the next slot reuse, as in the
  // reported workload
  auto run = [&](int count) {
    for (int i = 0; i < count; ++i) {
      const int pair = i % kEventPairs;
      hipExtLaunchKernelGGL(mKernel, 1, 1, 0, stream, start[pair], stop[pair], 0, char{1},
                            int16_t{2}, 3, 4.0, int16_t{5}, 6, d_out);
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipStreamSynchronize(stream));
    }
  };
  run(kWarmup);
  size_t free_before = 0, free_after = 0, total = 0;
  HIP_CHECK(hipMemGetInfo(&free_before, &total));
  run(kLaunches);
  HIP_CHECK(hipMemGetInfo(&free_after, &total));

  float ms = 0;
  HIP_CHECK(hipEventElapsedTime(&ms, start[0], stop[0]));
  const size_t growth = (free_before > free_after) ? (free_before - free_after) : 0;

  // Released before the checks, so a failure leaves nothing behind for the next test
  HIP_CHECK(hipFree(d_out));
  for (int pair = 0; pair < kEventPairs; ++pair) {
    HIP_CHECK(hipEventDestroy(start[pair]));
    HIP_CHECK(hipEventDestroy(stop[pair]));
  }
  HIP_CHECK(hipStreamDestroy(stream));

  REQUIRE(ms >= 0.0f);
  INFO("Device memory growth over " << kLaunches << " launches: " << growth << " bytes");
  REQUIRE(growth <= kMaxGrowthBytes);
}

/**
 * End doxygen group KernelTest.
 * @}
 */
