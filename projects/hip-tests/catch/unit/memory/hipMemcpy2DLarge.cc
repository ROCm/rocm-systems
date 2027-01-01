/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Large-size and near-capacity tests for the pitched copy APIs: hipMemcpy2D, hipMemcpy2DAsync,
hipMemcpyParam2D, hipMemcpyParam2DAsync, hipDrvMemcpy2DUnaligned, hipMemcpy3D, hipMemcpy3DAsync,
hipDrvMemcpy3D and hipDrvMemcpy3DAsync.

The large cases copy a region of more than 4 GiB, so size, pitch and layer arithmetic that is
truncated to 32 bits is detected. Source and destination have different row pitches (and, in 3D,
different layer heights), and every byte of the destination is checked: bytes inside the copied
region must match the source byte at the same (x, y, z), and padding bytes must be unchanged.
*/

#include <cstring>
#include <optional>

#include <hip_test_common.hh>
#include <large_memory_common.hh>
#include <resource_guards.hh>

namespace {
using large_memory::kSentinel;

enum class PitchedApi {
  kMemcpy2D,
  kMemcpy2DAsync,
  kMemcpyParam2D,
  kMemcpyParam2DAsync,
  kDrvMemcpy2DUnaligned,
  kMemcpy3D,
  kMemcpy3DAsync,
  kDrvMemcpy3D,
  kDrvMemcpy3DAsync,
};

const char* ApiName(PitchedApi api) {
  switch (api) {
    case PitchedApi::kMemcpy2D:
      return "hipMemcpy2D";
    case PitchedApi::kMemcpy2DAsync:
      return "hipMemcpy2DAsync";
    case PitchedApi::kMemcpyParam2D:
      return "hipMemcpyParam2D";
    case PitchedApi::kMemcpyParam2DAsync:
      return "hipMemcpyParam2DAsync";
    case PitchedApi::kDrvMemcpy2DUnaligned:
      return "hipDrvMemcpy2DUnaligned";
    case PitchedApi::kMemcpy3D:
      return "hipMemcpy3D";
    case PitchedApi::kMemcpy3DAsync:
      return "hipMemcpy3DAsync";
    case PitchedApi::kDrvMemcpy3D:
      return "hipDrvMemcpy3D";
    case PitchedApi::kDrvMemcpy3DAsync:
      return "hipDrvMemcpy3DAsync";
  }
  return "unknown";
}

// A width x height x depth region copied between a source with src_pitch bytes per row and
// src_rows rows per layer and a destination with dst_pitch and dst_rows. 2D copies have depth 1.
struct Shape {
  size_t width;
  size_t height;
  size_t depth;
  size_t src_pitch;
  size_t src_rows;
  size_t dst_pitch;
  size_t dst_rows;

  size_t SrcBytes() const { return src_pitch * src_rows * depth; }
  size_t DstBytes() const { return dst_pitch * dst_rows * depth; }
};

// Row padding of the source and destination; different odd values so that a copy that uses the
// wrong pitch, or the width as the pitch, is detected.
constexpr size_t kSrcRowPadding = 13;
constexpr size_t kDstRowPadding = 29;
// A row width that is not a multiple of any copy granularity.
constexpr size_t kWidth = 65539;

// 65539 x 65540 bytes, just over 4 GiB in total.
constexpr Shape kLarge2D{kWidth, 65540, 1, kWidth + kSrcRowPadding, 65540,
                         kWidth + kDstRowPadding, 65540};
// 65539 x 1024 x 65 bytes, about 4.06 GiB, with one and two padding rows per layer.
constexpr Shape kLarge3D{kWidth, 1024, 65, kWidth + kSrcRowPadding, 1025,
                         kWidth + kDstRowPadding, 1026};

// A 2D or 3D shape whose source and destination together use about 80% of free device memory.
Shape NearCapacityShape(bool is_3d) {
  const size_t buffer_bytes = large_memory::NearCapacityBufferBytes(2);
  Shape shape = is_3d ? kLarge3D : kLarge2D;
  // The destination has the larger pitch and layer, so size the region by it.
  if (is_3d) {
    shape.depth = buffer_bytes / (shape.dst_pitch * shape.dst_rows);
  } else {
    shape.height = buffer_bytes / shape.dst_pitch;
    shape.src_rows = shape.height;
    shape.dst_rows = shape.height;
  }
  return shape;
}

bool Is3D(PitchedApi api) {
  return api == PitchedApi::kMemcpy3D || api == PitchedApi::kMemcpy3DAsync ||
         api == PitchedApi::kDrvMemcpy3D || api == PitchedApi::kDrvMemcpy3DAsync;
}

// Copies `shape` from src to dst with the given API and waits for the copy to complete. The
// kind says which of src and dst are host memory.
void PitchedCopy(PitchedApi api, hipMemcpyKind kind, unsigned char* dst, unsigned char* src,
                 const Shape& shape, hipStream_t stream) {
  const bool src_host = kind == hipMemcpyHostToDevice;
  const bool dst_host = kind == hipMemcpyDeviceToHost;
  const hipMemoryType src_type = src_host ? hipMemoryTypeHost : hipMemoryTypeDevice;
  const hipMemoryType dst_type = dst_host ? hipMemoryTypeHost : hipMemoryTypeDevice;

  hip_Memcpy2D copy_2d{};
  copy_2d.srcMemoryType = src_type;
  copy_2d.srcHost = src;
  copy_2d.srcDevice = src;
  copy_2d.srcPitch = shape.src_pitch;
  copy_2d.dstMemoryType = dst_type;
  copy_2d.dstHost = dst;
  copy_2d.dstDevice = dst;
  copy_2d.dstPitch = shape.dst_pitch;
  copy_2d.WidthInBytes = shape.width;
  copy_2d.Height = shape.height;

  hipMemcpy3DParms copy_3d{};
  copy_3d.srcPtr = make_hipPitchedPtr(src, shape.src_pitch, shape.width, shape.src_rows);
  copy_3d.dstPtr = make_hipPitchedPtr(dst, shape.dst_pitch, shape.width, shape.dst_rows);
  copy_3d.extent = make_hipExtent(shape.width, shape.height, shape.depth);
  copy_3d.kind = kind;

  HIP_MEMCPY3D drv_3d{};
  drv_3d.srcMemoryType = src_type;
  drv_3d.srcHost = src;
  drv_3d.srcDevice = src;
  drv_3d.srcPitch = shape.src_pitch;
  drv_3d.srcHeight = shape.src_rows;
  drv_3d.dstMemoryType = dst_type;
  drv_3d.dstHost = dst;
  drv_3d.dstDevice = dst;
  drv_3d.dstPitch = shape.dst_pitch;
  drv_3d.dstHeight = shape.dst_rows;
  drv_3d.WidthInBytes = shape.width;
  drv_3d.Height = shape.height;
  drv_3d.Depth = shape.depth;

  switch (api) {
    case PitchedApi::kMemcpy2D:
      HIP_CHECK(hipMemcpy2D(dst, shape.dst_pitch, src, shape.src_pitch, shape.width, shape.height,
                            kind));
      return;
    case PitchedApi::kMemcpy2DAsync:
      HIP_CHECK(hipMemcpy2DAsync(dst, shape.dst_pitch, src, shape.src_pitch, shape.width,
                                 shape.height, kind, stream));
      break;
    case PitchedApi::kMemcpyParam2D:
      HIP_CHECK(hipMemcpyParam2D(&copy_2d));
      return;
    case PitchedApi::kMemcpyParam2DAsync:
      HIP_CHECK(hipMemcpyParam2DAsync(&copy_2d, stream));
      break;
    case PitchedApi::kDrvMemcpy2DUnaligned:
      HIP_CHECK(hipDrvMemcpy2DUnaligned(&copy_2d));
      return;
    case PitchedApi::kMemcpy3D:
      HIP_CHECK(hipMemcpy3D(&copy_3d));
      return;
    case PitchedApi::kMemcpy3DAsync:
      HIP_CHECK(hipMemcpy3DAsync(&copy_3d, stream));
      break;
    case PitchedApi::kDrvMemcpy3D:
      HIP_CHECK(hipDrvMemcpy3D(&drv_3d));
      return;
    case PitchedApi::kDrvMemcpy3DAsync:
      HIP_CHECK(hipDrvMemcpy3DAsync(&drv_3d, stream));
      break;
  }
  HIP_CHECK(hipStreamSynchronize(stream));
}

// Host or device memory for one side of a copy.
class Buffer {
 public:
  Buffer(size_t bytes, bool host) {
    if (host) {
      host_.emplace(bytes, /*pinned=*/true);
    } else {
      device_.emplace(bytes);
    }
  }
  unsigned char* ptr() const { return host_ ? host_->ptr() : device_->ptr(); }

 private:
  std::optional<large_memory::SkippingHostAlloc> host_;
  std::optional<large_memory::SkippingDeviceAlloc> device_;
};

// Copies `shape` in direction `kind` with `api` and checks every byte of the destination.
// Host memory is pinned.
void CheckPitchedCopy(PitchedApi api, hipMemcpyKind kind, const Shape& shape) {
  INFO(ApiName(api) << " kind " << kind << " width " << shape.width << " height " << shape.height
                    << " depth " << shape.depth);
  const bool src_host = kind == hipMemcpyHostToDevice;
  const bool dst_host = kind == hipMemcpyDeviceToHost;
  const size_t src_bytes = shape.SrcBytes();
  const size_t dst_bytes = shape.DstBytes();
  const auto salt = static_cast<unsigned int>(src_bytes);

  large_memory::RequireFreeDeviceMemory((src_host ? 0 : src_bytes) + (dst_host ? 0 : dst_bytes));
  if (src_host || dst_host) {
    large_memory::RequireFreeHostMemory(src_host ? src_bytes : dst_bytes);
  }
  Buffer src(src_bytes, src_host);
  Buffer dst(dst_bytes, dst_host);
  StreamGuard stream(Streams::created);

  if (src_host) {
    large_memory::FillHostPattern(src.ptr(), src_bytes, salt);
  } else {
    large_memory::FillPattern<<<4096, 256>>>(src.ptr(), src_bytes, salt);
    HIP_CHECK(hipGetLastError());
  }
  if (dst_host) {
    std::memset(dst.ptr(), kSentinel, dst_bytes);
  } else {
    HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_bytes));
  }
  HIP_CHECK(hipDeviceSynchronize());

  PitchedCopy(api, kind, dst.ptr(), src.ptr(), shape, stream.stream());

  unsigned long long bad = 0;
  if (dst_host) {
    bad = large_memory::CountHostPitchedMismatches(dst.ptr(), shape.dst_pitch, shape.dst_rows,
                                                   shape.src_pitch, shape.src_rows, shape.width,
                                                   shape.height, shape.depth, dst_bytes, salt);
  } else {
    large_memory::MismatchCounter counter;
    large_memory::CountPitchedMismatches<<<4096, 256>>>(
        dst.ptr(), shape.dst_pitch, shape.dst_rows, shape.src_pitch, shape.src_rows, shape.width,
        shape.height, shape.depth, dst_bytes, salt, counter.ptr());
    HIP_CHECK(hipGetLastError());
    bad = counter.Read();
  }
  REQUIRE(bad == 0);
}
}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Copies a 65539 x 65540-byte region (just over 4 GiB) between pitched buffers with
 *    different row pitches, device to device, host to device and device to host, with each 2D
 *    copy API. Host memory is pinned. Verifies that every byte inside the region matches the
 *    source and that the row padding is unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpy2DLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpy2DLarge_AllDirections) {
  const PitchedApi api =
      GENERATE(PitchedApi::kMemcpy2D, PitchedApi::kMemcpy2DAsync, PitchedApi::kMemcpyParam2D,
               PitchedApi::kMemcpyParam2DAsync, PitchedApi::kDrvMemcpy2DUnaligned);
  const hipMemcpyKind kind =
      GENERATE(hipMemcpyDeviceToDevice, hipMemcpyHostToDevice, hipMemcpyDeviceToHost);
  CheckPitchedCopy(api, kind, kLarge2D);
}

/**
 * Test Description
 * ------------------------
 *  - Copies a 65539 x 1024 x 65-byte volume (about 4.06 GiB) between pitched buffers with
 *    different row pitches and layer heights, device to device, host to device and device to
 *    host, with each 3D copy API. Host memory is pinned. Verifies that every byte inside the
 *    volume matches the source and that the row and layer padding is unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpy2DLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpy3DLarge_AllDirections) {
  const PitchedApi api = GENERATE(PitchedApi::kMemcpy3D, PitchedApi::kMemcpy3DAsync,
                                  PitchedApi::kDrvMemcpy3D, PitchedApi::kDrvMemcpy3DAsync);
  const hipMemcpyKind kind =
      GENERATE(hipMemcpyDeviceToDevice, hipMemcpyHostToDevice, hipMemcpyDeviceToHost);
  CheckPitchedCopy(api, kind, kLarge3D);
}

/**
 * Test Description
 * ------------------------
 *  - Copies a region between two pitched device buffers that together use about 80% of free
 *    device memory, with each 2D and 3D copy API. Verifies that every byte inside the region
 *    matches the source and that the padding is unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipMemcpy2DLarge.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipMemcpy2DLarge_NearCapacity_DeviceToDevice) {
  const PitchedApi api =
      GENERATE(PitchedApi::kMemcpy2D, PitchedApi::kMemcpy2DAsync, PitchedApi::kMemcpyParam2D,
               PitchedApi::kMemcpyParam2DAsync, PitchedApi::kDrvMemcpy2DUnaligned,
               PitchedApi::kMemcpy3D, PitchedApi::kMemcpy3DAsync, PitchedApi::kDrvMemcpy3D,
               PitchedApi::kDrvMemcpy3DAsync);
  CheckPitchedCopy(api, hipMemcpyDeviceToDevice, NearCapacityShape(Is3D(api)));
}
