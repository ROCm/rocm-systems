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

// Minimal Tester base class implementation for rocshmem_bitcode_tests.
// Provides only the methods needed by DeviceBitcodeTester, without pulling
// in Tester::create() and the rest of the tester factory headers.

#include "tester.hpp"

#include <hip/hip_runtime.h>
#include <iostream>
#include <rocshmem/rocshmem.hpp>

using namespace rocshmem;

Tester::Tester(TesterArguments args) : args(args) {
  _type          = (TestType)args.algorithm;
  _shmem_context = args.shmem_context;
  CHECK_HIP(hipGetDevice(&device_id));
  CHECK_HIP(hipGetDeviceProperties(&deviceProps, device_id));
  wf_size   = deviceProps.warpSize;
  num_warps = (args.wg_size - 1) / wf_size + 1;
  CHECK_HIP(hipStreamCreate(&stream));
  CHECK_HIP(hipEventCreate(&start_event));
  CHECK_HIP(hipEventCreate(&stop_event));
  CHECK_HIP(hipDeviceGetAttribute(&wall_clk_rate, hipDeviceAttributeWallClockRate, device_id));
  num_timers = args.num_wgs;
  CHECK_HIP(hipMalloc((void**)&timer, sizeof(long long int) * num_timers));
  CHECK_HIP(hipMalloc((void**)&start_time, sizeof(long long int) * num_timers));
  CHECK_HIP(hipMalloc((void**)&end_time, sizeof(long long int) * num_timers));
  CHECK_HIP(hipHostMalloc((void**)&verification_error, sizeof(bool)));
  *verification_error = false;
  batch_size          = (args.batch > 0) ? args.batch : args.loop;
  max_msg_size        = args.max_msg_size;
}

Tester::~Tester() {
  CHECK_HIP(hipFree(end_time));
  CHECK_HIP(hipFree(start_time));
  CHECK_HIP(hipFree(timer));
  CHECK_HIP(hipEventDestroy(stop_event));
  CHECK_HIP(hipEventDestroy(start_event));
  CHECK_HIP(hipStreamDestroy(stream));
  CHECK_HIP(hipHostFree(verification_error));
}

void Tester::execute() {}

void* Tester::alloc_test_buffer(size_t size, enum UserBufType user_buf_type) {
  void* buffer;
  int err = ROCSHMEM_SUCCESS;

  switch (user_buf_type) {
  case USER_BUF_TYPE_HOST:
    CHECK_HIP(hipHostMalloc(&buffer, size));
    break;
  case USER_BUF_TYPE_DEVICE:
    CHECK_HIP(hipMalloc(&buffer, size));
    break;
  case USER_BUF_TYPE_FINE:
    CHECK_HIP(hipExtMallocWithFlags(&buffer, size, hipDeviceMallocFinegrained));
    break;
  case USER_BUF_TYPE_UNCACHED:
#ifdef HAVE_DEVICE_MALLOC_UNCACHED
    CHECK_HIP(hipExtMallocWithFlags(&buffer, size, hipDeviceMallocUncached));
#else
    std::cerr << "hipDeviceMallocUncached is unsupported. Please use another local memory type"
              << std::endl;
    exit(-1);
#endif
    break;
  case USER_BUF_TYPE_MANAGED:
    CHECK_HIP(hipMallocManaged(&buffer, size, hipMemAttachGlobal));
    break;
  case USER_BUF_TYPE_HEAP:
  default:
    buffer = rocshmem_malloc(size);
    if (buffer == nullptr) {
      std::cerr << "Error allocating memory from symmetric heap" << std::endl;
      exit(-1);
    }
    return buffer;
  }

  err = rocshmem_buffer_register(buffer, size);
  if (ROCSHMEM_SUCCESS != err) {
    return nullptr;
  }

  return buffer;
}

void Tester::free_test_buffer(void* buffer, enum UserBufType user_buf_type) {
  int err = ROCSHMEM_SUCCESS;

  switch (user_buf_type) {
  case USER_BUF_TYPE_HOST:
    err = rocshmem_buffer_unregister(buffer);
    CHECK_HIP(hipHostFree(buffer));
    break;
  case USER_BUF_TYPE_DEVICE:
  case USER_BUF_TYPE_FINE:
  case USER_BUF_TYPE_UNCACHED:
  case USER_BUF_TYPE_MANAGED:
    err = rocshmem_buffer_unregister(buffer);
    CHECK_HIP(hipFree(buffer));
    break;
  case USER_BUF_TYPE_HEAP:
  default:
    rocshmem_free(buffer);
    break;
  }

  if (ROCSHMEM_SUCCESS != err) {
    fprintf(stderr, "Deregistration Error");
  }
}
