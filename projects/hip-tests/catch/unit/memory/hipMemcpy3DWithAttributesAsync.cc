/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>
#include <resource_guards.hh>

namespace {
constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kGiB = size_t{1} << 30;
constexpr unsigned char kSentinel = 0xA5;

hipMemcpy3DBatchOp MakePointerToPointerOp(void* source, void* destination, hipExtent extent) {
  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = source;
  op.dst.type = hipMemcpyOperandTypePointer;
  op.dst.op.ptr.ptr = destination;
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;
  return op;
}

// floor(2^64 / golden ratio), the 64-bit multiplicative-hash constant. The top byte of the
// product depends on every bit of i, so the fill never repeats with a power-of-two period and a
// source offset that is wrong by any amount (including a layer offset truncated at 2^32) is
// detected.
constexpr uint64_t kFillHashMultiplier = 0x9E3779B97F4A7C15ull;

__global__ void FillPattern(unsigned char* buf, size_t n, unsigned int salt) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    // Shift by 56 (64 - 8) to keep the top byte of the 64-bit product.
    buf[i] = static_cast<unsigned char>((static_cast<uint64_t>(i) * kFillHashMultiplier) >> 56) ^
             static_cast<unsigned char>(salt);
  }
}

// A device allocation for the large and near-capacity cases. hipMemGetInfo is only a snapshot,
// so the allocation itself can still run out of memory; that skips the test instead of failing it.
class SkippingDeviceAlloc {
 public:
  explicit SkippingDeviceAlloc(size_t bytes) {
    const hipError_t status = hipMalloc(reinterpret_cast<void**>(&ptr_), bytes);
    if (status == hipErrorOutOfMemory) {
      static_cast<void>(hipGetLastError());
      HIP_SKIP_TEST("Device allocation failed with hipErrorOutOfMemory");
    }
    HIP_CHECK(status);
  }
  ~SkippingDeviceAlloc() { static_cast<void>(hipFree(ptr_)); }
  SkippingDeviceAlloc(const SkippingDeviceAlloc&) = delete;
  SkippingDeviceAlloc& operator=(const SkippingDeviceAlloc&) = delete;
  unsigned char* ptr() const { return ptr_; }

 private:
  unsigned char* ptr_ = nullptr;
};

// Walks every byte of the destination allocation. Bytes inside the copied volume must match the
// source byte at the same (x, y, z); bytes in row or layer padding must still be the sentinel.
__global__ void CountMismatches3D(const unsigned char* src, size_t src_row, size_t src_layer_rows,
                                  const unsigned char* dst, size_t dst_row, size_t dst_layer_rows,
                                  size_t width, size_t height, size_t depth, size_t dst_total,
                                  unsigned long long* bad) {
  const size_t dst_layer = dst_row * dst_layer_rows;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < dst_total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t z = i / dst_layer;
    const size_t y = (i % dst_layer) / dst_row;
    const size_t x = i % dst_row;
    const bool in_volume = x < width && y < height && z < depth;
    const unsigned char expected =
        in_volume ? src[z * src_row * src_layer_rows + y * src_row + x] : kSentinel;
    if (dst[i] != expected) {
      atomicAdd(bad, 1ull);
    }
  }
}

// Copies a width x height x depth byte volume device to device with row and layer padding that
// differs between source and destination, then verifies the whole destination allocation on the
// device. Skips when free memory is short or an allocation runs out of memory.
void LargeVolumeCopy(size_t width, size_t height, size_t depth) {
  const size_t src_row = width + 13, src_layer_rows = height + 1;
  const size_t dst_row = width + 29, dst_layer_rows = height + 2;
  const size_t src_total = src_row * src_layer_rows * depth;
  const size_t dst_total = dst_row * dst_layer_rows * depth;
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  INFO("extent " << width << "x" << height << "x" << depth << " volume bytes "
                 << width * height * depth << " free " << free_mem);
  if (free_mem < src_total + dst_total + 64 * kMiB) {
    HIP_SKIP_TEST("Not enough free device memory");
  }

  StreamGuard stream(Streams::created);
  SkippingDeviceAlloc src(src_total);
  SkippingDeviceAlloc dst(dst_total);
  LinearAllocGuard<unsigned long long> bad(LinearAllocs::hipMalloc, sizeof(unsigned long long));
  FillPattern<<<1024, 256>>>(src.ptr(), src_total, static_cast<unsigned int>(depth));
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_total));
  HIP_CHECK(hipMemset(bad.ptr(), 0, sizeof(unsigned long long)));
  HIP_CHECK(hipDeviceSynchronize());

  hipMemcpy3DBatchOp op =
      MakePointerToPointerOp(src.ptr(), dst.ptr(), make_hipExtent(width, height, depth));
  op.src.op.ptr.rowLength = src_row;
  op.src.op.ptr.layerHeight = src_layer_rows;
  op.dst.op.ptr.rowLength = dst_row;
  op.dst.op.ptr.layerHeight = dst_layer_rows;
  HIP_CHECK(hipMemcpy3DWithAttributesAsync(&op, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  CountMismatches3D<<<4096, 256>>>(src.ptr(), src_row, src_layer_rows, dst.ptr(), dst_row,
                                   dst_layer_rows, width, height, depth, dst_total, bad.ptr());
  HIP_CHECK(hipGetLastError());
  unsigned long long bad_h = 0;
  HIP_CHECK(hipMemcpy(&bad_h, bad.ptr(), sizeof(bad_h), hipMemcpyDeviceToHost));
  REQUIRE(bad_h == 0);
}
}  // namespace

/**
 * @addtogroup hipMemcpy3DWithAttributesAsync hipMemcpy3DWithAttributesAsync
 * @{
 * @ingroup MemoryTest
 * `hipError_t hipMemcpy3DWithAttributesAsync(hipMemcpy3DBatchOp* op, unsigned long long flags,
 * hipStream_t stream)`
 */

/**
 * Test Description
 * ------------------------
 * - A pointer-to-pointer copy of a 4x3x2 uint32 volume, tightly packed or with source and
 *   destination layer heights of 4 and 5 rows: after stream sync, the destination layers match
 *   the source layers and the destination layer padding is unchanged.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_PointerToPointer_MatchesSourceAfterSync) {
  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  const size_t layer_padding = GENERATE(0, 1);
  INFO("layer_padding: " << layer_padding);
  const size_t source_layer_height = kHeight + layer_padding;
  const size_t destination_layer_height = kHeight + 2 * layer_padding;
  const size_t source_count = kWidth * source_layer_height * kDepth;
  const size_t destination_count = kWidth * destination_layer_height * kDepth;
  const size_t source_bytes = source_count * sizeof(uint32_t);
  const size_t destination_bytes = destination_count * sizeof(uint32_t);
  std::vector<uint32_t> pattern(source_count);
  for (uint32_t i = 0; i < source_count; ++i) {
    pattern[i] = 0x22000000u + i;
  }
  std::vector<uint32_t> expected(destination_count, 0xFFFFFFFFu);
  for (size_t z = 0; z < kDepth; ++z) {
    std::copy_n(pattern.begin() + z * kWidth * source_layer_height, kWidth * kHeight,
                expected.begin() + z * kWidth * destination_layer_height);
  }
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint32_t> source(LinearAllocs::hipMalloc, source_bytes);
  LinearAllocGuard<uint32_t> destination(LinearAllocs::hipMalloc, destination_bytes);
  HIP_CHECK(hipMemcpy(source.ptr(), pattern.data(), source_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(destination.ptr(), 0xFF, destination_bytes));

  hipMemcpy3DBatchOp op = MakePointerToPointerOp(
      source.ptr(), destination.ptr(), make_hipExtent(kWidth * sizeof(uint32_t), kHeight, kDepth));
  op.src.op.ptr.layerHeight = source_layer_height;
  op.dst.op.ptr.layerHeight = destination_layer_height;

  HIP_CHECK(hipMemcpy3DWithAttributesAsync(&op, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint32_t> copied(destination_count);
  HIP_CHECK(hipMemcpy(copied.data(), destination.ptr(), destination_bytes, hipMemcpyDeviceToHost));
  REQUIRE(copied == expected);
}

/**
 * Test Description
 * ------------------------
 * - Host to device and device to host pointer copies of a padded 3D byte volume: after stream
 *   sync, the destination volume matches the source.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_HostAndDevice_MatchesSourceAfterSync) {
  constexpr size_t kWidth = 33, kHeight = 5, kDepth = 3, kRow = 40;
  constexpr size_t kBytes = kRow * kHeight * kDepth;
  const bool to_device = GENERATE(true, false);
  INFO("to_device: " << to_device);
  std::vector<uint8_t> host(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    host[i] = static_cast<uint8_t>(i * 5 + 1);
  }
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, kBytes);
  std::vector<uint8_t> result(kBytes, 0);

  if (to_device) {
    HIP_CHECK(hipMemset(device.ptr(), 0, kBytes));
    hipMemcpy3DBatchOp op =
        MakePointerToPointerOp(host.data(), device.ptr(), make_hipExtent(kWidth, kHeight, kDepth));
    op.src.op.ptr.rowLength = op.dst.op.ptr.rowLength = kRow;
    HIP_CHECK(hipMemcpy3DWithAttributesAsync(&op, 0, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
    HIP_CHECK(hipMemcpy(result.data(), device.ptr(), kBytes, hipMemcpyDeviceToHost));
  } else {
    HIP_CHECK(hipMemcpy(device.ptr(), host.data(), kBytes, hipMemcpyHostToDevice));
    hipMemcpy3DBatchOp op =
        MakePointerToPointerOp(device.ptr(), result.data(), make_hipExtent(kWidth, kHeight, kDepth));
    op.src.op.ptr.rowLength = op.dst.op.ptr.rowLength = kRow;
    HIP_CHECK(hipMemcpy3DWithAttributesAsync(&op, 0, stream.stream()));
    HIP_CHECK(hipStreamSynchronize(stream.stream()));
  }
  for (size_t z = 0; z < kDepth; ++z) {
    for (size_t y = 0; y < kHeight; ++y) {
      for (size_t x = 0; x < kWidth; ++x) {
        const size_t i = z * kRow * kHeight + y * kRow + x;
        INFO("x " << x << " y " << y << " z " << z);
        REQUIRE(result[i] == host[i]);
      }
    }
  }
}

/**
 * Test Description
 * ------------------------
 * - A pointer-to-array copy of a 4x3x2 uint32 volume, whose extent width counts array
 *   elements: after stream sync, the array matches the source.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_PointerToArray_MatchesSourceAfterSync) {
  CHECK_IMAGE_SUPPORT

  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 3;
  constexpr size_t kDepth = 2;
  constexpr size_t kElementCount = kWidth * kHeight * kDepth;
  constexpr size_t kRowBytes = kWidth * sizeof(uint32_t);
  constexpr size_t kVolumeBytes = kElementCount * sizeof(uint32_t);
  const hipExtent extent = make_hipExtent(kWidth, kHeight, kDepth);
  std::vector<uint32_t> pattern(kElementCount);
  for (uint32_t i = 0; i < kElementCount; ++i) {
    pattern[i] = 0x33000000u + i;
  }
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint32_t> source(LinearAllocs::hipMalloc, kVolumeBytes);
  ArrayAllocGuard<uint32_t> destination(extent);
  HIP_CHECK(hipMemcpy(source.ptr(), pattern.data(), kVolumeBytes, hipMemcpyHostToDevice));

  hipMemcpy3DBatchOp op{};
  op.src.type = hipMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = source.ptr();
  op.dst.type = hipMemcpyOperandTypeArray;
  op.dst.op.array.array = destination.ptr();
  op.extent = extent;
  op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
  op.flags = hipMemcpyFlagDefault;

  HIP_CHECK(hipMemcpy3DWithAttributesAsync(&op, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));

  std::vector<uint32_t> copied(kElementCount);
  hipMemcpy3DParms read{};
  read.srcArray = destination.ptr();
  read.dstPtr = make_hipPitchedPtr(copied.data(), kRowBytes, kRowBytes, kHeight);
  read.extent = extent;
  read.kind = hipMemcpyDeviceToHost;
  HIP_CHECK(hipMemcpy3D(&read));
  REQUIRE(copied == pattern);
}

/**
 * Test Description
 * ------------------------
 * - A host to device pointer copy with each valid source access order (stream, during API call,
 *   any) matches the source after stream sync.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_SrcAccessOrders_MatchesSourceAfterSync) {
  constexpr size_t kWidth = 64, kHeight = 4, kDepth = 2;
  constexpr size_t kBytes = kWidth * kHeight * kDepth;
  const hipMemcpySrcAccessOrder order =
      GENERATE(hipMemcpySrcAccessOrderStream, hipMemcpySrcAccessOrderDuringApiCall,
               hipMemcpySrcAccessOrderAny);
  INFO("srcAccessOrder: " << order);
  std::vector<uint8_t> host(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    host[i] = static_cast<uint8_t>(0x80 + i);
  }
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> device(LinearAllocs::hipMalloc, kBytes);
  hipMemcpy3DBatchOp op =
      MakePointerToPointerOp(host.data(), device.ptr(), make_hipExtent(kWidth, kHeight, kDepth));
  op.srcAccessOrder = order;
  HIP_CHECK(hipMemcpy3DWithAttributesAsync(&op, 0, stream.stream()));
  HIP_CHECK(hipStreamSynchronize(stream.stream()));
  std::vector<uint8_t> result(kBytes, 0);
  HIP_CHECK(hipMemcpy(result.data(), device.ptr(), kBytes, hipMemcpyDeviceToHost));
  REQUIRE(result == host);
}

/**
 * Test Description
 * ------------------------
 * - A null op, non-zero flags, a zero extent on any axis, an invalid source access order, or a
 *   rowLength or layerHeight shorter than the extent returns hipErrorInvalidValue.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_Negative_Parameters) {
  constexpr size_t kBytes = 256;
  StreamGuard stream(Streams::created);
  LinearAllocGuard<uint8_t> source(LinearAllocs::hipMalloc, kBytes);
  LinearAllocGuard<uint8_t> destination(LinearAllocs::hipMalloc, kBytes);
  hipMemcpy3DBatchOp op =
      MakePointerToPointerOp(source.ptr(), destination.ptr(), make_hipExtent(4, 3, 2));
  unsigned long long flags = 0;

  HIP_CHECK_ERROR(hipMemcpy3DWithAttributesAsync(nullptr, 0, stream.stream()),
                  hipErrorInvalidValue);
  static_cast<void>(hipGetLastError());

  SECTION("non-zero flags") { flags = 1; }
  SECTION("zero width") { op.extent.width = 0; }
  SECTION("zero height") { op.extent.height = 0; }
  SECTION("zero depth") { op.extent.depth = 0; }
  SECTION("invalid source access order") { op.srcAccessOrder = hipMemcpySrcAccessOrderInvalid; }
  SECTION("source rowLength shorter than width") { op.src.op.ptr.rowLength = 3; }
  SECTION("destination layerHeight shorter than height") { op.dst.op.ptr.layerHeight = 2; }

  HIP_CHECK_ERROR(hipMemcpy3DWithAttributesAsync(&op, flags, stream.stream()),
                  hipErrorInvalidValue);
  static_cast<void>(hipGetLastError());
}

/**
 * Test Description
 * ------------------------
 * - A device to device copy of a padded byte volume of more than 4 GiB, with source and
 *   destination row lengths and layer heights that differ: every byte of the destination matches
 *   the source inside the volume and the sentinel in the padding. Offsets past 2^32 catch 32-bit
 *   truncation in the pitch and layer arithmetic.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 * Test requirements
 * ------------------------
 * - About 8.3 GiB of free device memory; skipped otherwise.
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_Large_DeviceToDevice) {
  // 65539 x 1024 x 65 bytes is about 4.06 GiB of payload in each direction.
  constexpr size_t kWidth = 64 * 1024 + 3, kHeight = 1024, kDepth = 65;
  static_assert(kWidth * kHeight * kDepth > 4 * kGiB, "volume must exceed 4 GiB");
  LargeVolumeCopy(kWidth, kHeight, kDepth);
}

/**
 * Test Description
 * ------------------------
 * - A device to device copy of a padded byte volume whose source and destination allocations
 *   together take about 80% of the free device memory: every byte of the destination matches the
 *   source inside the volume and the sentinel in the padding.
 * Test source
 * ------------------------
 * - catch/unit/memory/hipMemcpy3DWithAttributesAsync.cc
 */
HIP_TEST_CASE(Unit_hipMemcpy3DWithAttributesAsync_NearCapacity_DeviceToDevice) {
  constexpr size_t kWidth = 1 * kMiB + 7, kHeight = 16;
  // Layer bytes including the padding added by LargeVolumeCopy, for the larger of the two sides.
  constexpr size_t kLayerBytes = (kWidth + 29) * (kHeight + 2);
  size_t free_mem = 0, total_mem = 0;
  HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
  const size_t depth = (free_mem / 100 * 40) / kLayerBytes;
  if (depth == 0) {
    HIP_SKIP_TEST("Not enough free device memory");
  }
  LargeVolumeCopy(kWidth, kHeight, depth);
}

/**
 * End doxygen group hipMemcpy3DWithAttributesAsync.
 * @}
 */
