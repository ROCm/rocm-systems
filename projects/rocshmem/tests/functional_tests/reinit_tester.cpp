/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include "reinit_tester.hpp"

#include <rocshmem/rocshmem.hpp>

#include <cstdlib>
#include <iostream>

using namespace rocshmem;

__global__ void ReinitTestPut(int *dest, int value, int pe) {
  rocshmem_int_p(dest, value, pe);
  rocshmem_quiet();
}

static int reinit_test_value(int pe) { return 1000 + pe; }

ReinitTester::ReinitTester(TesterArguments args) : Tester(args) {}

ReinitTester::~ReinitTester() {}

void ReinitTester::execute() {
  int me = rocshmem_my_pe();
  int npes = rocshmem_n_pes();
  int next = (me + 1) % npes;
  int prev = (me - 1 + npes) % npes;

  int *dest = static_cast<int *>(rocshmem_malloc(sizeof(int)));
  if (dest == nullptr) {
    std::cerr << "PE " << me << ": FAILED: rocshmem_malloc returned NULL\n";
    abort();
  }
  CHECK_HIP(hipMemsetAsync(dest, 0, sizeof(int), stream));
  CHECK_HIP(hipStreamSynchronize(stream));
  rocshmem_barrier_all();

  hipLaunchKernelGGL(ReinitTestPut, dim3(1), dim3(1), 0, stream, dest,
                     reinit_test_value(me), next);
  CHECK_HIP(hipStreamSynchronize(stream));
  rocshmem_barrier_all();

  int received = -1;
  CHECK_HIP(hipMemcpy(&received, dest, sizeof(int), hipMemcpyDeviceToHost));
  if (received != reinit_test_value(prev)) {
    std::cerr << "PE " << me << ": FAILED: received " << received
              << " from PE " << prev << ", expected " << reinit_test_value(prev)
              << "\n";
    abort();
  }

  rocshmem_free(dest);
}

void ReinitTester::resetBuffers([[maybe_unused]] size_t size) {}

void ReinitTester::launchKernel([[maybe_unused]] dim3 gridSize,
                              [[maybe_unused]] dim3 blockSize,
                              [[maybe_unused]] int loop,
                              [[maybe_unused]] size_t size) {}

void ReinitTester::verifyResults([[maybe_unused]] size_t size) {}
