/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
Testcase Scenarios :

 1) Passing width as 0 in extent, verify hipMemset3D api returns success and
 doesn't modify the buffer passed.
 2) Passing width as 0 in extent, verify hipMemset3DAsync api returns success
 and doesn't modify the buffer passed.

 3) Passing height as 0 in extent, verify hipMemset3D api returns success and
 doesn't modify the buffer passed.
 4) Passing height as 0 in extent, verify hipMemset3DAsync api returns success
 and doesn't modify the buffer passed.

 5) Passing depth as 0 in extent, verify hipMemset3D api returns success and
 doesn't modify the buffer passed.
 6) Passing depth as 0 in extent, verify hipMemset3DAsync api returns success
 and doesn't modify the buffer passed.

 7) When extent passed with width, height and depth all as zeroes, verify
 hipMemset3D api returns success and doesn't modify the buffer passed.
 8) When extent passed with width, height and depth all as zeroes, verify
 hipMemset3DAsync api returns success and doesn't modify the buffer passed.

 9) Validate data after performing memory set operation with max memset value
 for hipMemset3D api.
 10) Validate data after performing memory set operation with max memset value
 for hipMemset3DAsync api.

 11) Select random slice of 3d array and Memset complete slice with
 hipMemset3D api.
 12) Select random slice of 3d array and Memset complete slice with
 hipMemset3DAsync api.

 13) Seek device pitched ptr to desired portion of 3d array and memset the
 portion with hipMemset3D api.
 14) Seek device pitched ptr to desired portion of 3d array and memset the
 portion with hipMemset3DAsync api.
 15) Preserve slice and row gaps in full-width cropped subvolumes for direct,
 asynchronous and captured fills.
 16) Reject invalid slice heights and strided spans at the direct, asynchronous
 and captured API call.
*/

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include <hip_test_common.hh>
#include <resource_guards.hh>

/*
 * Defines
 */
#define MEMSETVAL 1
#define TESTVAL 2
#define NUMH_EXT 256
#define NUMW_EXT 100
#define DEPTH_EXT 10
#define NUMH_MAX 256
#define NUMW_MAX 256
#define DEPTH_MAX 10
#define ZSIZE_S 32
#define YSIZE_S 32
#define XSIZE_S 32
#define ZSIZE_P 30
#define YSIZE_P 30
#define XSIZE_P 30
#define ZPOS_START 10
#define ZSET_LEN 10
#define ZPOS_END 19
#define YPOS_START 10
#define YSET_LEN 10
#define YPOS_END 19
#define XPOS_START 10
#define XSET_LEN 10
#define XPOS_END 19


/**
 * Memset with extent passed and verify data to be intact
 */
static void testMemsetWithExtent(bool bAsync, hipExtent tstExtent) {
  hipPitchedPtr devPitchedPtr;
  hipError_t ret;
  char* A_h;
  size_t numH = NUMH_EXT, numW = NUMW_EXT, depth = DEPTH_EXT;
  size_t width = numW * sizeof(char);
  hipExtent extent = make_hipExtent(width, numH, depth);

  size_t sizeElements = width * numH * depth;
  size_t elements = numW * numH * depth;

  A_h = reinterpret_cast<char*>(malloc(sizeElements));
  REQUIRE(A_h != nullptr);
  memset(A_h, 0, sizeElements);
  HIP_CHECK(hipMalloc3D(&devPitchedPtr, extent));
  if (bAsync) {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    ret = hipMemset3DAsync(devPitchedPtr, MEMSETVAL, extent, stream);
    INFO("testMemsetWithExtent(" << extent.width << "," << extent.height << "," << extent.depth
                                 << ") memset " << MEMSETVAL << ", ret : " << ret);
    REQUIRE(ret == hipSuccess);

    ret = hipMemset3DAsync(devPitchedPtr, TESTVAL, tstExtent, stream);
    INFO("testMemsetWithExtent(" << tstExtent.width << "," << tstExtent.height << ","
                                 << tstExtent.depth << ") memset " << TESTVAL << "ret : " << ret);
    REQUIRE(ret == hipSuccess);

    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipStreamDestroy(stream));
  } else {
    ret = hipMemset3D(devPitchedPtr, MEMSETVAL, extent);
    INFO("testMemsetWithExtent(" << extent.width << "," << extent.height << "," << extent.depth
                                 << ") memset " << MEMSETVAL << ",ret : " << ret);
    REQUIRE(ret == hipSuccess);

    ret = hipMemset3D(devPitchedPtr, TESTVAL, tstExtent);
    INFO("testMemsetWithExtent(" << tstExtent.width << "," << tstExtent.height << ","
                                 << tstExtent.depth << ") memset " << TESTVAL << ",ret : " << ret);
    REQUIRE(ret == hipSuccess);
  }


  hipMemcpy3DParms myparms{};
  myparms.srcPos = make_hipPos(0, 0, 0);
  myparms.dstPos = make_hipPos(0, 0, 0);
  myparms.dstPtr = make_hipPitchedPtr(A_h, width, numW, numH);
  myparms.srcPtr = devPitchedPtr;
  myparms.extent = extent;
#if HT_NVIDIA
  myparms.kind = hipMemcpyKindToCudaMemcpyKind(hipMemcpyDeviceToHost);
#else
  myparms.kind = hipMemcpyDeviceToHost;
#endif

  HIP_CHECK(hipMemcpy3D(&myparms));

  for (size_t i = 0; i < elements; i++) {
    if (A_h[i] != MEMSETVAL) {
      INFO("testMemsetWithExtent: index:" << i << ",computed:" << std::hex
                                          << static_cast<int>(A_h[i]) << ",memsetval:" << std::hex
                                          << MEMSETVAL);
      REQUIRE(false);
    }
  }

  HIP_CHECK(hipFree(devPitchedPtr.ptr));
  free(A_h);
}


/**
 * Validates data after performing memory set operation with max memset value
 */
static void testMemsetMaxValue(bool bAsync) {
  hipPitchedPtr devPitchedPtr;
  unsigned char* A_h;
  int memsetval = std::numeric_limits<unsigned char>::max();
  size_t numH = NUMH_MAX, numW = NUMW_MAX, depth = DEPTH_MAX;
  size_t width = numW * sizeof(unsigned char);
  hipExtent extent = make_hipExtent(width, numH, depth);
  size_t sizeElements = width * numH * depth;
  size_t elements = numW * numH * depth;

  A_h = reinterpret_cast<unsigned char*>(malloc(sizeElements));
  REQUIRE(A_h != nullptr);
  memset(A_h, 0, sizeElements);

  HIP_CHECK(hipMalloc3D(&devPitchedPtr, extent));
  if (bAsync) {
    SECTION("Using user created stream") {
      hipStream_t stream;
      HIP_CHECK(hipStreamCreate(&stream));
      HIP_CHECK(hipMemset3DAsync(devPitchedPtr, memsetval, extent, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      HIP_CHECK(hipStreamDestroy(stream));
    }
    SECTION("Using hipStreamPerThread") {
      HIP_CHECK(hipMemset3DAsync(devPitchedPtr, memsetval, extent, hipStreamPerThread));
      HIP_CHECK(hipStreamSynchronize(hipStreamPerThread));
    }
  } else {
    HIP_CHECK(hipMemset3D(devPitchedPtr, memsetval, extent));
  }

  hipMemcpy3DParms myparms{};
  myparms.srcPos = make_hipPos(0, 0, 0);
  myparms.dstPos = make_hipPos(0, 0, 0);
  myparms.dstPtr = make_hipPitchedPtr(A_h, width, numW, numH);
  myparms.srcPtr = devPitchedPtr;
  myparms.extent = extent;
#if HT_NVIDIA
  myparms.kind = hipMemcpyKindToCudaMemcpyKind(hipMemcpyDeviceToHost);
#else
  myparms.kind = hipMemcpyDeviceToHost;
#endif

  HIP_CHECK(hipMemcpy3D(&myparms));

  for (size_t i = 0; i < elements; i++) {
    if (A_h[i] != memsetval) {
      INFO("testMemsetMaxValue: index:" << i << ",computed:" << std::hex << static_cast<int>(A_h[i])
                                        << ",memsetval:" << std::hex << memsetval);
      REQUIRE(false);
    }
  }
  HIP_CHECK(hipFree(devPitchedPtr.ptr));
  free(A_h);
}

/**
 * Function seeks device ptr to random slice and performs Memset operation
 * on the slice selected.
 */
static void seekAndSet3DArraySlice(bool bAsync) {
  char array3D[ZSIZE_S][YSIZE_S][XSIZE_S]{};
  dim3 arr_dimensions = dim3(ZSIZE_S, YSIZE_S, XSIZE_S);
  hipExtent extent =
      make_hipExtent(sizeof(char) * arr_dimensions.x, arr_dimensions.y, arr_dimensions.z);
  hipPitchedPtr devicePitchedPointer;
  int memsetval = MEMSETVAL, memsetval4seeked = TESTVAL;

  HIP_CHECK(hipMalloc3D(&devicePitchedPointer, extent));
  HIP_CHECK(hipMemset3D(devicePitchedPointer, memsetval, extent));

  // select random slice for memset
  unsigned int seed = time(nullptr);
  int slice_index = HipTest::RAND_R(&seed) % ZSIZE_S;

  INFO("memset3d for sliceindex " << slice_index);

  // Get attributes from device pitched pointer
  size_t pitch = devicePitchedPointer.pitch;
  size_t slicePitch = pitch * extent.height;

  // Point devptr to selected slice
  char* devPtrSlice =
      (reinterpret_cast<char*>(devicePitchedPointer.ptr)) + slice_index * slicePitch;
  hipExtent extentSlice = make_hipExtent(sizeof(char) * arr_dimensions.x, arr_dimensions.y, 1);
  hipPitchedPtr modDevPitchedPtr =
      make_hipPitchedPtr(devPtrSlice, pitch, arr_dimensions.x, arr_dimensions.y);

  if (bAsync) {
    // Memset selected slice (Async)
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipMemset3DAsync(modDevPitchedPtr, memsetval4seeked, extentSlice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipStreamDestroy(stream));
  } else {
    // Memset selected slice
    HIP_CHECK(hipMemset3D(modDevPitchedPtr, memsetval4seeked, extentSlice));
  }

  // Copy result back to host buffer
  hipMemcpy3DParms myparms{};
  myparms.srcPos = make_hipPos(0, 0, 0);
  myparms.dstPos = make_hipPos(0, 0, 0);
  myparms.dstPtr = make_hipPitchedPtr(array3D, sizeof(char) * arr_dimensions.x, arr_dimensions.x,
                                      arr_dimensions.y);
  myparms.srcPtr = devicePitchedPointer;
  myparms.extent = extent;
#if HT_NVIDIA
  myparms.kind = hipMemcpyKindToCudaMemcpyKind(hipMemcpyDeviceToHost);
#else
  myparms.kind = hipMemcpyDeviceToHost;
#endif

  HIP_CHECK(hipMemcpy3D(&myparms));

  for (int z = 0; z < ZSIZE_S; z++) {
    for (int y = 0; y < YSIZE_S; y++) {
      for (int x = 0; x < XSIZE_S; x++) {
        if (z == slice_index) {
          if (array3D[z][y][x] != memsetval4seeked) {
            INFO("seekAndSet3DArray Slice: mismatch at index: Arr("
                 << z << "," << y << "," << x << ") " << "computed:" << std::hex << array3D[z][y][x]
                 << ", memsetval:" << std::hex << memsetval4seeked);
            REQUIRE(false);
          }
        } else {
          if (array3D[z][y][x] != memsetval) {
            INFO("seekAndSet3DArray Slice: mismatch at index: Arr("
                 << z << "," << y << "," << x << ") " << "computed:" << std::hex << array3D[z][y][x]
                 << ", memsetval:" << std::hex << memsetval);
            REQUIRE(false);
          }
        }
      }
    }
  }

  HIP_CHECK(hipFree(devicePitchedPointer.ptr));
}

/**
 * Function seeks device ptr to selected portion of 3d array
 * and performs Memset operation on the portion.
 */
static void seekAndSet3DArrayPortion(bool bAsync) {
  char array3D[ZSIZE_P][YSIZE_P][XSIZE_P]{};
  dim3 arr_dimensions = dim3(ZSIZE_P, YSIZE_P, XSIZE_P);
  hipExtent extent =
      make_hipExtent(sizeof(char) * arr_dimensions.x, arr_dimensions.y, arr_dimensions.z);
  hipPitchedPtr devicePitchedPointer;
  int memsetval = MEMSETVAL, memsetval4seeked = TESTVAL;

  HIP_CHECK(hipMalloc3D(&devicePitchedPointer, extent));
  HIP_CHECK(hipMemset3D(devicePitchedPointer, memsetval, extent));

  // For memsetting extent/size(10,10,10) in the mid portion of cube(30,30,30),
  // seek device ptr to (10,10,10) and then memset 10 bytes across x,y,z axis.
  size_t pitch = devicePitchedPointer.pitch;
  size_t slicePitch = pitch * extent.height;
  int slice_index = ZPOS_START, y = YPOS_START, x = XPOS_START;

  // Select 10th slice
  char* devPtrSlice =
      (reinterpret_cast<char*>(devicePitchedPointer.ptr)) + slice_index * slicePitch;

  // Now select row at height as 10
  char* current_row = reinterpret_cast<char*>(devPtrSlice + y * pitch);

  // Now select index of selected row as 10
  char* devPtrIndexed = &current_row[x];

  // Make dev Pitchedptr, extent
  hipPitchedPtr modDevPitchedPtr =
      make_hipPitchedPtr(devPtrIndexed, pitch, arr_dimensions.x, arr_dimensions.y);
  hipExtent setExtent = make_hipExtent(sizeof(char) * XSET_LEN, YSET_LEN, ZSET_LEN);

  if (bAsync) {
    // Memset selected portion (Async)
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipMemset3DAsync(modDevPitchedPtr, memsetval4seeked, setExtent, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipStreamDestroy(stream));
  } else {
    // Memset selected portion
    HIP_CHECK(hipMemset3D(modDevPitchedPtr, memsetval4seeked, setExtent));
  }

  // Copy result back to host buffer
  hipMemcpy3DParms myparms{};
  myparms.srcPos = make_hipPos(0, 0, 0);
  myparms.dstPos = make_hipPos(0, 0, 0);
  myparms.dstPtr = make_hipPitchedPtr(array3D, sizeof(char) * arr_dimensions.x, arr_dimensions.y,
                                      arr_dimensions.z);
  myparms.srcPtr = devicePitchedPointer;
  myparms.extent = extent;
#if HT_NVIDIA
  myparms.kind = hipMemcpyKindToCudaMemcpyKind(hipMemcpyDeviceToHost);
#else
  myparms.kind = hipMemcpyDeviceToHost;
#endif

  HIP_CHECK(hipMemcpy3D(&myparms));

  for (int z = 0; z < ZSIZE_P; z++) {
    for (int y = 0; y < YSIZE_P; y++) {
      for (int x = 0; x < XSIZE_P; x++) {
        if ((z >= ZPOS_START && z <= ZPOS_END) && (y >= YPOS_START && y <= YPOS_END) &&
            (x >= XPOS_START && x <= XPOS_END)) {
          if (array3D[z][y][x] != memsetval4seeked) {
            INFO("seekAndSet3DArray Portion: mismatch at index: Arr("
                 << z << "," << y << "," << x << ") " << "computed:" << std::hex << array3D[z][y][x]
                 << ", memsetval:" << std::hex << memsetval4seeked);
            REQUIRE(false);
          }
        } else {
          if (array3D[z][y][x] != memsetval) {
            INFO("seekAndSet3DArray Portion: mismatch at index: Arr("
                 << z << "," << y << "," << x << ") " << "computed:" << std::hex << array3D[z][y][x]
                 << ", memsetval:" << std::hex << memsetval);
            REQUIRE(false);
          }
        }
      }
    }
  }

  HIP_CHECK(hipFree(devicePitchedPointer.ptr));
}


/**
 * Test Memset3D with different combinations of extent
 * taking zero and non-zero fields.
 */
HIP_TEST_CASE(Unit_hipMemset3D_MemsetWithExtent) {

  hipExtent testExtent;
  size_t numH = NUMH_EXT, numW = NUMW_EXT, depth = DEPTH_EXT;

  SECTION("Memset with extent width(0)") {
    // Memset with extent width(0) and verify data to be intact
    testExtent = make_hipExtent(0, numH, depth);
    testMemsetWithExtent(0, testExtent);
  }

  SECTION("Memset with extent height(0)") {
    // Memset with extent height(0) and verify data to be intact
    testExtent = make_hipExtent(numW, 0, depth);
    testMemsetWithExtent(0, testExtent);
  }

  SECTION("Memset with extent depth(0)") {
    // Memset with extent depth(0) and verify data to be intact
    testExtent = make_hipExtent(numW, numH, 0);
    testMemsetWithExtent(0, testExtent);
  }

  SECTION("Memset with extent width,height,depth as 0") {
    // Memset with extent width,height,depth as 0 and verify data to be intact
    testExtent = make_hipExtent(0, 0, 0);
    testMemsetWithExtent(0, testExtent);
  }
}


/**
 * Test Memset3DAsync with different combinations of extent
 * taking zero and non-zero fields.
 */
HIP_TEST_CASE(Unit_hipMemset3DAsync_MemsetWithExtent) {

  hipExtent testExtent;
  size_t numH = NUMH_EXT, numW = NUMW_EXT, depth = DEPTH_EXT;

  SECTION("Memset with extent width(0)") {
    // Memset with extent width(0) and verify data to be intact
    testExtent = make_hipExtent(0, numH, depth);
    testMemsetWithExtent(1, testExtent);
  }

  SECTION("Memset with extent height(0)") {
    // Memset with extent height(0) and verify data to be intact
    testExtent = make_hipExtent(numW, 0, depth);
    testMemsetWithExtent(1, testExtent);
  }

  SECTION("Memset with extent depth(0)") {
    // Memset with extent depth(0) and verify data to be intact
    testExtent = make_hipExtent(numW, numH, 0);
    testMemsetWithExtent(1, testExtent);
  }

  SECTION("Memset with extent width,height,depth as 0") {
    // Memset with extent width,height,depth as 0 and verify data to be intact
    testExtent = make_hipExtent(0, 0, 0);
    testMemsetWithExtent(1, testExtent);
  }
}

/**
 * Memset3D with max unsigned char and verify memset operation is success
 */
HIP_TEST_CASE(Unit_hipMemset3D_MemsetMaxValue) {

  testMemsetMaxValue(0);
}

/**
 * Memset3DAsync with max unsigned char and verify memset operation is success
 */
HIP_TEST_CASE(Unit_hipMemset3DAsync_MemsetMaxValue) {

  testMemsetMaxValue(1);
}

/**
 * Seek and set random slice of 3d array, verify memset is success
 */
HIP_TEST_CASE(Unit_hipMemset3D_SeekSetSlice) {

  seekAndSet3DArraySlice(0);
}

/**
 * Seek and set random slice of 3d array with async, verify memset is success
 */
HIP_TEST_CASE(Unit_hipMemset3DAsync_SeekSetSlice) {

  seekAndSet3DArraySlice(1);
}

/**
 * Memset3D selected portion of 3d array
 */
HIP_TEST_CASE(Unit_hipMemset3D_SeekSetArrayPortion) {

  seekAndSet3DArrayPortion(0);
}

/**
 * Memset3DAsync selected portion of 3d array
 */
HIP_TEST_CASE(Unit_hipMemset3DAsync_SeekSetArrayPortion) {

  seekAndSet3DArrayPortion(1);
}

enum class SubvolumeFillMode { Direct, Async, Captured };

/**
 * Test Description
 * ------------------------
 * - Fill full-width rows of a cropped subvolume and preserve slice and row gaps.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemset3DFunctional.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.18
 */
HIP_TEST_CASE(Unit_hipMemset3D_FullRowSubvolumePadding) {
  const auto mode =
      GENERATE(SubvolumeFillMode::Direct, SubvolumeFillMode::Async, SubvolumeFillMode::Captured);
  const size_t fillHeight = GENERATE(1, 5);
  constexpr size_t pitch = 256;
  constexpr size_t height = 7;
  constexpr size_t depth = 5;
  constexpr size_t bytes = pitch * height * depth;
  constexpr size_t offset = pitch * (height + 1);
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, bytes);
  StreamGuard stream(Streams::withFlags, hipStreamNonBlocking);
  std::vector<uint8_t> poison(bytes, 0xa5);
  std::vector<uint8_t> expected(poison);
  std::vector<uint8_t> output(bytes);
  HIP_CHECK(hipMemcpy(device.ptr(), poison.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  for (size_t z = 0; z < 3; ++z) {
    for (size_t y = 0; y < fillHeight; ++y) {
      for (size_t x = 0; x < pitch; ++x) {
        expected[offset + z * pitch * height + y * pitch + x] = 0x31;
      }
    }
  }
  const auto dst = make_hipPitchedPtr(device.ptr() + offset, pitch, pitch, height);
  const auto extent = make_hipExtent(pitch, fillHeight, 3);
  if (mode == SubvolumeFillMode::Direct) {
    HIP_CHECK(hipMemset3D(dst, 0x31, extent));
    HIP_CHECK(hipDeviceSynchronize());
  } else {
    if (mode == SubvolumeFillMode::Captured) {
      HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeGlobal));
    }
    HIP_CHECK(hipMemset3DAsync(dst, 0x31, extent, stream.stream()));
    if (mode == SubvolumeFillMode::Captured) {
      hipGraph_t graph = nullptr;
      hipGraphExec_t graphExec = nullptr;
      HIP_CHECK(hipStreamEndCapture(stream.stream(), &graph));
      HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
      HIP_CHECK(hipGraphLaunch(graphExec, stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      HIP_CHECK(hipGraphExecDestroy(graphExec));
      HIP_CHECK(hipGraphDestroy(graph));
    } else {
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
    }
  }
  HIP_CHECK(hipMemcpy(output.data(), device.ptr(), bytes, hipMemcpyDeviceToHost));
  const auto mismatch = std::mismatch(output.begin(), output.end(), expected.begin());
  const size_t first = std::distance(output.begin(), mismatch.first);
  INFO("first mismatch byte=" << first << ", slice=" << first / (pitch * height) << ", row="
                              << (first / pitch) % height << ", column=" << first % pitch);
  INFO("actual=" << (first < output.size() ? static_cast<unsigned>(output[first]) : 0)
                 << ", expected="
                 << (first < expected.size() ? static_cast<unsigned>(expected[first]) : 0));
  REQUIRE(mismatch.first == output.end());
}

/**
 * Test Description
 * ------------------------
 * - Reject invalid slice heights and out-of-allocation strided spans.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemset3DFunctional.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.18
 */
HIP_TEST_CASE(Unit_hipMemset3D_CroppedSpanValidation) {
  const auto mode =
      GENERATE(SubvolumeFillMode::Direct, SubvolumeFillMode::Async, SubvolumeFillMode::Captured);
  constexpr size_t pitch = 256;
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, pitch * 6);
  StreamGuard stream(Streams::withFlags, hipStreamNonBlocking);
  const auto fill = [&](void* pointer, size_t sliceHeight, hipExtent extent) {
    const auto dst = make_hipPitchedPtr(pointer, pitch, pitch, sliceHeight);
    if (mode == SubvolumeFillMode::Direct) return hipMemset3D(dst, 0x31, extent);
    if (mode == SubvolumeFillMode::Async)
      return hipMemset3DAsync(dst, 0x31, extent, stream.stream());
    HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeGlobal));
    const auto status = hipMemset3DAsync(dst, 0x31, extent, stream.stream());
    hipGraph_t graph = nullptr;
    const auto endStatus = hipStreamEndCapture(stream.stream(), &graph);
    if (endStatus == hipSuccess) {
      size_t count = 0;
      HIP_CHECK(hipGraphGetNodes(graph, nullptr, &count));
      HIP_CHECK(hipGraphDestroy(graph));
      REQUIRE(count == 0);
    } else {
      REQUIRE(endStatus == hipErrorStreamCaptureInvalidated);
      REQUIRE(graph == nullptr);
    }
    return status;
  };
  HIP_CHECK_ERROR(fill(device.ptr() + pitch * 4, 3, make_hipExtent(pitch, 1, 2)),
                  hipErrorInvalidValue);
  for (size_t sliceHeight : {size_t{0}, size_t{1}}) {
    HIP_CHECK_ERROR(fill(device.ptr(), sliceHeight, make_hipExtent(pitch, 2, 3)),
                    hipErrorInvalidValue);
  }
  HIP_CHECK_ERROR(fill(device.ptr(), std::numeric_limits<size_t>::max() / pitch + 1,
                       make_hipExtent(pitch, 1, 2)),
                  hipErrorInvalidValue);
  // All dimensions are nonzero, but their product wraps to zero.
  const size_t depth = std::numeric_limits<size_t>::max() / pitch + 1;
  HIP_CHECK_ERROR(fill(device.ptr(), 1, make_hipExtent(pitch, 1, depth)), hipErrorInvalidValue);
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  // Do not leak the deliberately rejected calls into the next test.
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - Preserve the last slice across the gfx12 Y workgroup limit.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemset3DFunctional.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipMemset3D_CroppedSliceCount) {
  const size_t depth = GENERATE(65536, 65537);
  std::vector<uint8_t> expected(2 * depth, 0xa5), actual(expected.size());
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, expected.size());
  HIP_CHECK(hipMemset(device.ptr(), 0xa5, expected.size()));
  const auto dst = make_hipPitchedPtr(device.ptr(), 1, 1, 2);
  HIP_CHECK(hipMemset3D(dst, 0x31, make_hipExtent(1, 1, depth)));
  HIP_CHECK(hipMemcpy(actual.data(), device.ptr(), actual.size(), hipMemcpyDeviceToHost));
  for (size_t z = 0; z < depth; ++z) expected[2 * z] = 0x31;
  REQUIRE(actual == expected);
}

/**
 * Test Description
 * ------------------------
 * - A reservation can contain unmapped addresses after the destination mapping.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemset3DFunctional.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.19
 */
#if HT_AMD
HIP_TEST_CASE(Unit_hipMemset3D_CroppedMappedRange) {
  int device = 0, supported = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported,
                                  device));
  if (!supported) HIP_SKIP_TEST(HipTest::SkipReason::kVmmUnsupported);
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  size_t bytes;
  HIP_CHECK(hipMemGetAllocationGranularity(&bytes, &prop, hipMemAllocationGranularityMinimum));
  hipMemGenericAllocationHandle_t handle;
  HIP_CHECK(hipMemCreate(&handle, bytes, &prop, 0));
  void* reservation = nullptr;
  HIP_CHECK(hipMemAddressReserve(&reservation, 2 * bytes, 0, nullptr, 0));
  const bool last = GENERATE(false, true);
  auto* base = static_cast<uint8_t*>(reservation) + (last ? bytes : 0);
  HIP_CHECK(hipMemMap(base, bytes, 0, handle, 0));
  hipMemAccessDesc access{};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipMemSetAccess(base, bytes, &access, 1));
  StreamGuard stream(Streams::created);
  for (size_t stride : {bytes - 1, bytes}) {
    HIP_CHECK(hipStreamBeginCapture(stream.stream(), hipStreamCaptureModeGlobal));
    const auto status = hipMemset3DAsync(make_hipPitchedPtr(base, 1, 1, stride), 0x31,
                                         make_hipExtent(1, 1, 2), stream.stream());
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream.stream(), &graph));
    HIP_CHECK(hipGraphDestroy(graph));
    REQUIRE(status == (stride < bytes ? hipSuccess : hipErrorInvalidValue));
    static_cast<void>(hipGetLastError());
  }
  HIP_CHECK(hipMemUnmap(base, bytes));
  HIP_CHECK(hipMemRelease(handle));
  HIP_CHECK(hipMemAddressFree(reservation, 2 * bytes));
}
#endif
