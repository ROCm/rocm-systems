/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "OCLSubBufferRace.h"

#include <atomic>
#include <thread>
#include <vector>

#include "CL/cl.h"

// One thread enqueues kernels that write to a buffer, while other threads create and release
// sub-buffers of the same buffer. OpenCL allows it: only clSetKernelArg() is not thread safe.

const static size_t RegionSize = 4096;
const static size_t NumRegions = 256;
const static unsigned int NumThreads = 3;
const static unsigned int NumSlots = 64;
const static unsigned int NumKernels = 200000;
const static unsigned int KernelsPerFinish = 256;

const static char* strKernel =
    "__kernel void increment(__global uint* data) { data[get_global_id(0)] += 1; }\n";

OCLSubBufferRace::OCLSubBufferRace() { _numSubTests = 1; }

OCLSubBufferRace::~OCLSubBufferRace() {}

void OCLSubBufferRace::open(unsigned int test, char* units, double& conversion,
                            unsigned int deviceId) {
  OCLTestImp::open(test, units, conversion, deviceId);
  CHECK_RESULT((error_ != CL_SUCCESS), "Error opening test");

  program_ = _wrapper->clCreateProgramWithSource(context_, 1, &strKernel, NULL, &error_);
  CHECK_RESULT((error_ != CL_SUCCESS), "clCreateProgramWithSource() failed");
  error_ = _wrapper->clBuildProgram(program_, 1, &devices_[deviceId], NULL, NULL, NULL);
  CHECK_RESULT((error_ != CL_SUCCESS), "clBuildProgram() failed");
  kernel_ = _wrapper->clCreateKernel(program_, "increment", &error_);
  CHECK_RESULT((error_ != CL_SUCCESS), "clCreateKernel() failed");

  cl_mem buffer =
      _wrapper->clCreateBuffer(context_, CL_MEM_READ_WRITE, RegionSize * NumRegions, NULL, &error_);
  CHECK_RESULT((error_ != CL_SUCCESS), "clCreateBuffer() failed");
  buffers_.push_back(buffer);
}

void OCLSubBufferRace::run(void) {
  cl_mem buffer = buffers()[0];
  std::atomic<bool> stop(false);
  std::atomic<cl_int> threadError(CL_SUCCESS);

  error_ = _wrapper->clSetKernelArg(kernel_, 0, sizeof(cl_mem), &buffer);
  CHECK_RESULT((error_ != CL_SUCCESS), "clSetKernelArg() failed");

  std::vector<std::thread> threads;
  for (unsigned int t = 0; t < NumThreads; ++t) {
    threads.emplace_back([&, t]() {
      std::vector<cl_mem> views(NumSlots, nullptr);
      for (size_t i = t; !stop; ++i) {
        cl_mem& view = views[(i * 7) % NumSlots];
        if (view != nullptr) {
          _wrapper->clReleaseMemObject(view);
        }
        cl_buffer_region region = {((i * 13) % NumRegions) * RegionSize, RegionSize};
        cl_int error = CL_SUCCESS;
        view = _wrapper->clCreateSubBuffer(buffer, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION,
                                           &region, &error);
        if (error != CL_SUCCESS) {
          view = nullptr;
          threadError = error;
          break;
        }
      }
      for (cl_mem view : views) {
        if (view != nullptr) {
          _wrapper->clReleaseMemObject(view);
        }
      }
    });
  }

  const size_t gws = 64;
  for (unsigned int i = 0; (i < NumKernels) && (error_ == CL_SUCCESS); ++i) {
    error_ = _wrapper->clEnqueueNDRangeKernel(cmdQueues_[_deviceId], kernel_, 1, NULL, &gws, NULL,
                                              0, NULL, NULL);
    if ((error_ == CL_SUCCESS) && ((i % KernelsPerFinish) == 0)) {
      error_ = _wrapper->clFinish(cmdQueues_[_deviceId]);
    }
  }

  // Join before any check, because CHECK_RESULT returns
  stop = true;
  for (std::thread& thread : threads) {
    thread.join();
  }
  CHECK_RESULT((error_ != CL_SUCCESS), "clEnqueueNDRangeKernel() or clFinish() failed");
  CHECK_RESULT((threadError != CL_SUCCESS), "clCreateSubBuffer() failed");
  error_ = _wrapper->clFinish(cmdQueues_[_deviceId]);
  CHECK_RESULT((error_ != CL_SUCCESS), "clFinish() failed");
}

unsigned int OCLSubBufferRace::close(void) { return OCLTestImp::close(); }
