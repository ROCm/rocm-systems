/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Large-size and near-capacity tests for the memset APIs: hipMemset, hipMemsetAsync,
hipMemsetD8/D16/D32, hipMemset2D, hipMemsetD2D8/D2D16/D2D32, hipMemset3D, and the Async form of
each.

The large cases set more than 4 GiB, and the 16- and 32-bit APIs are also run with more than
2^32 elements, so byte and element counts truncated to 32 bits are detected. The near-capacity
cases set one buffer that uses about 80% of free device memory. Every byte of the allocation is
checked: bytes inside the set range or region must hold the value, and bytes outside it (guard
bytes and row and layer padding) must be unchanged.
*/

#include <hip_test_common.hh>
#include <large_memory_common.hh>
#include <resource_guards.hh>

namespace {
using large_memory::kGiB;
using large_memory::kGuard;
using large_memory::kSentinel;

enum class MemsetApi {
  kMemset,
  kMemsetAsync,
  kMemsetD8,
  kMemsetD8Async,
  kMemsetD16,
  kMemsetD16Async,
  kMemsetD32,
  kMemsetD32Async,
  kMemset2D,
  kMemset2DAsync,
  kMemsetD2D8,
  kMemsetD2D8Async,
  kMemsetD2D16,
  kMemsetD2D16Async,
  kMemsetD2D32,
  kMemsetD2D32Async,
  kMemset3D,
  kMemset3DAsync,
};

const char* ApiName(MemsetApi api) {
  switch (api) {
    case MemsetApi::kMemset:
      return "hipMemset";
    case MemsetApi::kMemsetAsync:
      return "hipMemsetAsync";
    case MemsetApi::kMemsetD8:
      return "hipMemsetD8";
    case MemsetApi::kMemsetD8Async:
      return "hipMemsetD8Async";
    case MemsetApi::kMemsetD16:
      return "hipMemsetD16";
    case MemsetApi::kMemsetD16Async:
      return "hipMemsetD16Async";
    case MemsetApi::kMemsetD32:
      return "hipMemsetD32";
    case MemsetApi::kMemsetD32Async:
      return "hipMemsetD32Async";
    case MemsetApi::kMemset2D:
      return "hipMemset2D";
    case MemsetApi::kMemset2DAsync:
      return "hipMemset2DAsync";
    case MemsetApi::kMemsetD2D8:
      return "hipMemsetD2D8";
    case MemsetApi::kMemsetD2D8Async:
      return "hipMemsetD2D8Async";
    case MemsetApi::kMemsetD2D16:
      return "hipMemsetD2D16";
    case MemsetApi::kMemsetD2D16Async:
      return "hipMemsetD2D16Async";
    case MemsetApi::kMemsetD2D32:
      return "hipMemsetD2D32";
    case MemsetApi::kMemsetD2D32Async:
      return "hipMemsetD2D32Async";
    case MemsetApi::kMemset3D:
      return "hipMemset3D";
    case MemsetApi::kMemset3DAsync:
      return "hipMemset3DAsync";
  }
  return "unknown";
}

// Size in bytes of the element each API sets.
size_t ElementBytes(MemsetApi api) {
  switch (api) {
    case MemsetApi::kMemsetD16:
    case MemsetApi::kMemsetD16Async:
    case MemsetApi::kMemsetD2D16:
    case MemsetApi::kMemsetD2D16Async:
      return 2;
    case MemsetApi::kMemsetD32:
    case MemsetApi::kMemsetD32Async:
    case MemsetApi::kMemsetD2D32:
    case MemsetApi::kMemsetD2D32Async:
      return 4;
    default:
      return 1;
  }
}

// Number of dimensions of the region each API sets.
int Dimensions(MemsetApi api) {
  switch (api) {
    case MemsetApi::kMemset2D:
    case MemsetApi::kMemset2DAsync:
    case MemsetApi::kMemsetD2D8:
    case MemsetApi::kMemsetD2D8Async:
    case MemsetApi::kMemsetD2D16:
    case MemsetApi::kMemsetD2D16Async:
    case MemsetApi::kMemsetD2D32:
    case MemsetApi::kMemsetD2D32Async:
      return 2;
    case MemsetApi::kMemset3D:
    case MemsetApi::kMemset3DAsync:
      return 3;
    default:
      return 1;
  }
}

// Element values whose bytes all differ from each other and from the sentinel, so that a byte
// written at the wrong position within an element is detected.
constexpr unsigned char kValue8 = 0x3C;
constexpr unsigned short kValue16 = 0xBEEF;
constexpr unsigned int kValue32 = 0x12345678;

unsigned int ElementValue(size_t element_bytes) {
  return element_bytes == 1 ? kValue8 : element_bytes == 2 ? kValue16 : kValue32;
}

// The region set by one call: `width` elements per row, `height` rows per layer and `depth`
// layers, starting `start` bytes into the allocation, with `pitch` bytes per row and `rows` rows
// per layer. A 1D memset is a single row of `width` elements.
struct Region {
  size_t start;
  size_t width;
  size_t height;
  size_t depth;
  size_t pitch;
  size_t rows;
  size_t total;  // Bytes in the allocation.
};

// Counts bytes of dst (`total` bytes) that differ from the expected contents after a memset of
// `region` with elements of `element_bytes` bytes holding `value` (little endian). Bytes before
// region.start and outside the region must still be the sentinel.
__global__ void CountFillMismatches(const unsigned char* dst, Region region, size_t element_bytes,
                                    unsigned int value, unsigned long long* bad) {
  const size_t width_bytes = region.width * element_bytes;
  const size_t layer = region.pitch * region.rows;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < region.total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    bool in_region = false;
    size_t x = 0;
    if (i >= region.start) {
      const size_t j = i - region.start;
      const size_t z = j / layer;
      const size_t y = (j % layer) / region.pitch;
      x = j % region.pitch;
      in_region = x < width_bytes && y < region.height && z < region.depth;
    }
    const unsigned char expected =
        in_region ? static_cast<unsigned char>(value >> (8 * (x % element_bytes))) : kSentinel;
    if (dst[i] != expected) {
      atomicAdd(bad, 1ull);
    }
  }
}

// Sets `region` of `base` with `api` and waits for the memset to complete.
void DoMemset(MemsetApi api, unsigned char* base, const Region& region, hipStream_t stream) {
  unsigned char* const dst = base + region.start;
  const hipDeviceptr_t dptr = reinterpret_cast<hipDeviceptr_t>(dst);
  const size_t count = region.width;
  switch (api) {
    case MemsetApi::kMemset:
      HIP_CHECK(hipMemset(dst, kValue8, count));
      return;
    case MemsetApi::kMemsetAsync:
      HIP_CHECK(hipMemsetAsync(dst, kValue8, count, stream));
      break;
    case MemsetApi::kMemsetD8:
      HIP_CHECK(hipMemsetD8(dptr, kValue8, count));
      return;
    case MemsetApi::kMemsetD8Async:
      HIP_CHECK(hipMemsetD8Async(dptr, kValue8, count, stream));
      break;
    case MemsetApi::kMemsetD16:
      HIP_CHECK(hipMemsetD16(dptr, kValue16, count));
      return;
    case MemsetApi::kMemsetD16Async:
      HIP_CHECK(hipMemsetD16Async(dptr, kValue16, count, stream));
      break;
    case MemsetApi::kMemsetD32:
      HIP_CHECK(hipMemsetD32(dptr, static_cast<int>(kValue32), count));
      return;
    case MemsetApi::kMemsetD32Async:
      HIP_CHECK(hipMemsetD32Async(dptr, static_cast<int>(kValue32), count, stream));
      break;
    case MemsetApi::kMemset2D:
      HIP_CHECK(hipMemset2D(dst, region.pitch, kValue8, region.width, region.height));
      return;
    case MemsetApi::kMemset2DAsync:
      HIP_CHECK(hipMemset2DAsync(dst, region.pitch, kValue8, region.width, region.height, stream));
      break;
    case MemsetApi::kMemsetD2D8:
      HIP_CHECK(hipMemsetD2D8(dptr, region.pitch, kValue8, region.width, region.height));
      return;
    case MemsetApi::kMemsetD2D8Async:
      HIP_CHECK(
          hipMemsetD2D8Async(dptr, region.pitch, kValue8, region.width, region.height, stream));
      break;
    case MemsetApi::kMemsetD2D16:
      HIP_CHECK(hipMemsetD2D16(dptr, region.pitch, kValue16, region.width, region.height));
      return;
    case MemsetApi::kMemsetD2D16Async:
      HIP_CHECK(
          hipMemsetD2D16Async(dptr, region.pitch, kValue16, region.width, region.height, stream));
      break;
    case MemsetApi::kMemsetD2D32:
      HIP_CHECK(hipMemsetD2D32(dptr, region.pitch, kValue32, region.width, region.height));
      return;
    case MemsetApi::kMemsetD2D32Async:
      HIP_CHECK(
          hipMemsetD2D32Async(dptr, region.pitch, kValue32, region.width, region.height, stream));
      break;
    case MemsetApi::kMemset3D:
      HIP_CHECK(hipMemset3D(make_hipPitchedPtr(dst, region.pitch, region.width, region.rows),
                            kValue8, make_hipExtent(region.width, region.height, region.depth)));
      return;
    case MemsetApi::kMemset3DAsync:
      HIP_CHECK(hipMemset3DAsync(make_hipPitchedPtr(dst, region.pitch, region.width, region.rows),
                                 kValue8,
                                 make_hipExtent(region.width, region.height, region.depth),
                                 stream));
      break;
  }
  HIP_CHECK(hipStreamSynchronize(stream));
}

// Bytes added to the end of a row to form the pitch: a multiple of 4 so every row of a 16- or
// 32-bit memset starts aligned, and not a power of two.
constexpr size_t kRowPadding = 28;

// A 1D region of `count` elements starting at an offset into the allocation that is aligned to
// the element but not to anything larger.
Region LinearRegion(size_t count, size_t element_bytes) {
  const size_t start = kGuard + (element_bytes == 1 ? 3 : element_bytes);
  const size_t bytes = count * element_bytes;
  return Region{start, count, 1, 1, bytes, 1, start + bytes + kGuard};
}

// A 2D region of `height` rows of about 64 KiB, each row a whole number of elements.
Region PitchedRegion(size_t height, size_t element_bytes) {
  const size_t width_bytes = element_bytes == 1 ? 65539 : 65540;
  const size_t pitch = 65540 + kRowPadding;
  return Region{0, width_bytes / element_bytes, height, 1, pitch, height, pitch * height};
}

// A 3D region of `depth` layers of 1024 rows of 65539 bytes, with two padding rows per layer.
Region VolumeRegion(size_t depth) {
  const size_t pitch = 65540 + kRowPadding;
  const size_t rows = 1026;
  return Region{0, 65539, 1024, depth, pitch, rows, pitch * rows * depth};
}

// Sets `region` with `api` and checks every byte of the allocation.
void CheckMemset(MemsetApi api, const Region& region) {
  const size_t element_bytes = ElementBytes(api);
  INFO(ApiName(api) << " width " << region.width << " height " << region.height << " depth "
                    << region.depth << " start " << region.start << " total " << region.total);
  large_memory::RequireFreeDeviceMemory(region.total);
  large_memory::SkippingDeviceAlloc buffer(region.total);
  StreamGuard stream(Streams::created);

  HIP_CHECK(hipMemset(buffer.ptr(), kSentinel, region.total));
  HIP_CHECK(hipDeviceSynchronize());

  DoMemset(api, buffer.ptr(), region, stream.stream());

  large_memory::MismatchCounter bad;
  CountFillMismatches<<<4096, 256>>>(buffer.ptr(), region, element_bytes,
                                     ElementValue(element_bytes), bad.ptr());
  HIP_CHECK(hipGetLastError());
  REQUIRE(bad.Read() == 0);
}

// The large region for `api`: just over 4 GiB in each shape.
Region LargeRegion(MemsetApi api) {
  const size_t element_bytes = ElementBytes(api);
  switch (Dimensions(api)) {
    case 1:
      // Just over 4 GiB: 4 GiB + 5 bytes for the byte APIs, a few elements more otherwise.
      return LinearRegion((4 * kGiB + 5) / element_bytes + (element_bytes == 1 ? 0 : 3),
                          element_bytes);
    case 2:
      // 65539 or 65540 bytes x 65540 rows, just over 4 GiB.
      return PitchedRegion(65540, element_bytes);
    default:
      // 65539 x 1024 x 65 bytes, about 4.06 GiB.
      return VolumeRegion(65);
  }
}

// The region for `api` that fills one buffer of about 80% of free device memory.
Region NearCapacityRegion(MemsetApi api) {
  const size_t element_bytes = ElementBytes(api);
  const size_t buffer_bytes = large_memory::NearCapacityBufferBytes(1);
  switch (Dimensions(api)) {
    case 1:
      return LinearRegion((buffer_bytes - 2 * kGuard - 4) / element_bytes, element_bytes);
    case 2:
      return PitchedRegion(buffer_bytes / (65540 + kRowPadding), element_bytes);
    default:
      return VolumeRegion(buffer_bytes / ((65540 + kRowPadding) * 1026));
  }
}
}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Sets just over 4 GiB with each memset API: a 1D range at an unaligned start for the 1D
 *    APIs, 65540 rows of about 64 KiB with row padding for the 2D APIs, and a 65539 x 1024 x 65
 *    volume with row and layer padding for the 3D APIs. Verifies on the device that every byte
 *    of the region holds the value and that the guard and padding bytes are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemsetLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemsetLarge_AllApis) {
  const MemsetApi api = GENERATE(
      MemsetApi::kMemset, MemsetApi::kMemsetAsync, MemsetApi::kMemsetD8, MemsetApi::kMemsetD8Async,
      MemsetApi::kMemsetD16, MemsetApi::kMemsetD16Async, MemsetApi::kMemsetD32,
      MemsetApi::kMemsetD32Async, MemsetApi::kMemset2D, MemsetApi::kMemset2DAsync,
      MemsetApi::kMemsetD2D8, MemsetApi::kMemsetD2D8Async, MemsetApi::kMemsetD2D16,
      MemsetApi::kMemsetD2D16Async, MemsetApi::kMemsetD2D32, MemsetApi::kMemsetD2D32Async,
      MemsetApi::kMemset3D, MemsetApi::kMemset3DAsync);
  CheckMemset(api, LargeRegion(api));
}

/**
 * Test Description
 * ------------------------
 *  - Sets 2^32 + 3 elements with hipMemsetD16, hipMemsetD32 and their Async forms (8 GiB and
 *    16 GiB), and 65536 rows of 65537 elements with hipMemsetD2D16, hipMemsetD2D32 and their
 *    Async forms, so element counts as well as byte counts exceed 32 bits. Verifies on the
 *    device that every byte of the region holds the value and that the guard and padding bytes
 *    are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemsetLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemsetLarge_ElementCountOver32Bits) {
  const MemsetApi api = GENERATE(
      MemsetApi::kMemsetD16, MemsetApi::kMemsetD16Async, MemsetApi::kMemsetD32,
      MemsetApi::kMemsetD32Async, MemsetApi::kMemsetD2D16, MemsetApi::kMemsetD2D16Async,
      MemsetApi::kMemsetD2D32, MemsetApi::kMemsetD2D32Async);
  const size_t element_bytes = ElementBytes(api);
  Region region{};
  if (Dimensions(api) == 1) {
    region = LinearRegion((size_t{1} << 32) + 3, element_bytes);
  } else {
    // 65537 x 65536 elements is 2^32 + 65536.
    const size_t width = 65537;
    const size_t pitch = width * element_bytes + kRowPadding;
    region = Region{0, width, 65536, 1, pitch, 65536, pitch * 65536};
  }
  CheckMemset(api, region);
}

/**
 * Test Description
 * ------------------------
 *  - Sets a region of one buffer that uses about 80% of free device memory, with each memset
 *    API, in the same shapes as Unit_hipMemsetLarge_AllApis. Verifies on the device that every
 *    byte of the region holds the value and that the guard and padding bytes are unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemsetLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemsetLarge_NearCapacity) {
  const MemsetApi api = GENERATE(
      MemsetApi::kMemset, MemsetApi::kMemsetAsync, MemsetApi::kMemsetD8, MemsetApi::kMemsetD8Async,
      MemsetApi::kMemsetD16, MemsetApi::kMemsetD16Async, MemsetApi::kMemsetD32,
      MemsetApi::kMemsetD32Async, MemsetApi::kMemset2D, MemsetApi::kMemset2DAsync,
      MemsetApi::kMemsetD2D8, MemsetApi::kMemsetD2D8Async, MemsetApi::kMemsetD2D16,
      MemsetApi::kMemsetD2D16Async, MemsetApi::kMemsetD2D32, MemsetApi::kMemsetD2D32Async,
      MemsetApi::kMemset3D, MemsetApi::kMemset3DAsync);
  CheckMemset(api, NearCapacityRegion(api));
}
