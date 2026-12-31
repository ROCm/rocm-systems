/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
Large-size and near-capacity tests for the array APIs: hipMallocArray, hipArrayCreate,
hipMalloc3DArray, hipArray3DCreate, hipMallocMipmappedArray, hipMipmappedArrayCreate,
hipMemcpy2DToArray(Async), hipMemcpy2DFromArray(Async), hipMemcpy2DArrayToArray,
hipMemcpyToArray, hipMemcpyFromArray, hipMemcpyHtoA(Async), hipMemcpyAtoH(Async),
hipMemcpyAtoA, hipMemcpyAtoD and hipMemcpyDtoA.

Array sizes are capped by the texture dimension limits. The large 2D array has the maximum
width and enough rows to reach 4 GiB, or the maximum height if that comes first (16384 x 16384
texels of 16 bytes, exactly 4 GiB, on current AMD GPUs). The large 3D array has the maximum
width, layers of at most 1 GiB, and enough layers to exceed 4 GiB, so layer offsets pass 2^32.
The row copies (hipMemcpyHtoA, hipMemcpyAtoH, hipMemcpyAtoA, hipMemcpyAtoD, hipMemcpyDtoA)
address a single row, so they copy a full row of the large 2D array.

Arrays are opaque, so their contents are checked independently of the copy APIs: a kernel reads
every texel through a texture object and compares it with the pattern it was written from.
hipMemMapArrayAsync is not covered: it returns hipErrorNotSupported on AMD.
*/

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <hip_test_common.hh>
#include <large_memory_common.hh>
#include <resource_guards.hh>

namespace {
using large_memory::kGiB;
using large_memory::kGuard;
using large_memory::kSentinel;

// Texels are four 32-bit unsigned channels, the largest texel format, so the arrays reach the
// largest byte size the dimension limits allow.
constexpr size_t kTexelBytes = 16;
// Row padding of the linear buffers copied to and from the arrays, in bytes; different values
// so that a copy that uses the wrong pitch is detected.
constexpr size_t kSrcRowPadding = 32;
constexpr size_t kDstRowPadding = 80;

// Where the texels of a region came from: texel (x, y, z) of the region holds the bytes at
// `offset + z * pitch * rows + y * pitch + x * kTexelBytes` of a buffer filled with the pattern
// for `salt`. With salt_per_layer, each layer z was copied from the start of a buffer filled with
// the pattern for salt ^ z instead.
struct Layout {
  size_t offset;
  size_t pitch;
  size_t rows;
  unsigned int salt;
  bool salt_per_layer;
};

// A box of texels, [x0, x1) x [y0, y1) x [z0, z1), whose contents follow `layout` with
// coordinates relative to (x0, y0, z0).
struct Box {
  size_t x0, x1, y0, y1, z0, z1;
  Layout layout;
};

constexpr Box kEmptyBox{0, 0, 0, 0, 0, 0, Layout{0, 0, 0, 0, false}};

__device__ uint4 ExpectedTexel(const Layout& layout, size_t x, size_t y, size_t z) {
  const unsigned int salt = layout.salt_per_layer ? layout.salt ^ static_cast<unsigned int>(z)
                                                  : layout.salt;
  const size_t layer = layout.salt_per_layer ? 0 : z;
  const size_t base =
      layout.offset + layer * layout.pitch * layout.rows + y * layout.pitch + x * kTexelBytes;
  unsigned int channel[4];
  for (int c = 0; c < 4; ++c) {
    channel[c] = 0;
    for (int b = 0; b < 4; ++b) {
      channel[c] |= static_cast<unsigned int>(large_memory::PatternByte(base + 4 * c + b, salt))
                    << (8 * b);
    }
  }
  return make_uint4(channel[0], channel[1], channel[2], channel[3]);
}

// Reads every texel of a width x height x depth array (depth 0 for a 2D array) through `tex`
// and counts the texels that differ from `base`, or from `box.layout` inside `box`.
__global__ void CountTexelMismatches(hipTextureObject_t tex, size_t width, size_t height,
                                     size_t depth, Layout base, Box box,
                                     unsigned long long* bad) {
  const size_t layers = depth == 0 ? 1 : depth;
  const size_t texels = width * height * layers;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < texels;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t x = i % width;
    const size_t y = (i / width) % height;
    const size_t z = i / (width * height);
#if !__HIP_NO_IMAGE_SUPPORT
    const uint4 value = depth == 0 ? tex2D<uint4>(tex, x + 0.5f, y + 0.5f)
                                   : tex3D<uint4>(tex, x + 0.5f, y + 0.5f, z + 0.5f);
#else
    // Not reached: the tests skip on devices without image support.
    const uint4 value = make_uint4(0, 0, 0, 0);
#endif
    const bool in_box = x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1 &&
                        z >= box.z0 && z < box.z1;
    const uint4 expected = in_box ? ExpectedTexel(box.layout, x - box.x0, y - box.y0, z - box.z0)
                                  : ExpectedTexel(base, x, y, z);
    if (value.x != expected.x || value.y != expected.y || value.z != expected.z ||
        value.w != expected.w) {
      atomicAdd(bad, 1ull);
    }
  }
}

enum class ArrayApi {
  kMallocArray,
  kArrayCreate,
  kMalloc3DArray,
  kArray3DCreate,
  kMallocMipmappedArray,
  kMipmappedArrayCreate,
};

const char* ApiName(ArrayApi api) {
  switch (api) {
    case ArrayApi::kMallocArray:
      return "hipMallocArray";
    case ArrayApi::kArrayCreate:
      return "hipArrayCreate";
    case ArrayApi::kMalloc3DArray:
      return "hipMalloc3DArray";
    case ArrayApi::kArray3DCreate:
      return "hipArray3DCreate";
    case ArrayApi::kMallocMipmappedArray:
      return "hipMallocMipmappedArray";
    case ArrayApi::kMipmappedArrayCreate:
      return "hipMipmappedArrayCreate";
  }
  return "unknown";
}

bool Is3D(ArrayApi api) {
  return api == ArrayApi::kMalloc3DArray || api == ArrayApi::kArray3DCreate;
}

// An array of uint4 texels allocated with one of the array APIs (level 0 of a two-level
// mipmapped array for the mipmapped APIs), freed on destruction. Skips the test when the
// allocation runs out of memory.
class LargeArray {
 public:
  LargeArray(ArrayApi api, size_t width, size_t height, size_t depth) : api_(api) {
    const hipChannelFormatDesc desc = hipCreateChannelDesc<uint4>();
    HIP_ARRAY3D_DESCRIPTOR desc3d{};
    desc3d.Width = width;
    desc3d.Height = height;
    desc3d.Depth = depth;
    desc3d.Format = HIP_AD_FORMAT_UNSIGNED_INT32;
    desc3d.NumChannels = 4;
    hipError_t status = hipSuccess;
    switch (api) {
      case ArrayApi::kMallocArray:
        status = hipMallocArray(&array_, &desc, width, height);
        break;
      case ArrayApi::kArrayCreate: {
        HIP_ARRAY_DESCRIPTOR desc2d{};
        desc2d.Width = width;
        desc2d.Height = height;
        desc2d.Format = HIP_AD_FORMAT_UNSIGNED_INT32;
        desc2d.NumChannels = 4;
        status = hipArrayCreate(&array_, &desc2d);
        break;
      }
      case ArrayApi::kMalloc3DArray:
        status = hipMalloc3DArray(&array_, &desc, make_hipExtent(width, height, depth), 0);
        break;
      case ArrayApi::kArray3DCreate:
        status = hipArray3DCreate(&array_, &desc3d);
        break;
      case ArrayApi::kMallocMipmappedArray:
        status = hipMallocMipmappedArray(&mipmapped_, &desc, make_hipExtent(width, height, 0),
                                         kMipmapLevels, 0);
        break;
      case ArrayApi::kMipmappedArrayCreate:
        status = hipMipmappedArrayCreate(&driver_mipmapped_, &desc3d, kMipmapLevels);
        break;
    }
    if (status == hipErrorOutOfMemory) {
      static_cast<void>(hipGetLastError());
      HIP_SKIP_TEST("Array allocation failed with hipErrorOutOfMemory");
    }
    HIP_CHECK(status);
    if (mipmapped_ != nullptr) {
      const hipError_t level_status = hipGetMipmappedArrayLevel(&array_, mipmapped_, 0);
      if (level_status != hipSuccess) {
        static_cast<void>(hipFreeMipmappedArray(mipmapped_));
        HIP_CHECK(level_status);
      }
    } else if (driver_mipmapped_ != nullptr) {
      const hipError_t level_status = hipMipmappedArrayGetLevel(&array_, driver_mipmapped_, 0);
      if (level_status != hipSuccess) {
        static_cast<void>(hipMipmappedArrayDestroy(driver_mipmapped_));
        HIP_CHECK(level_status);
      }
    }
  }

  ~LargeArray() {
    if (mipmapped_ != nullptr) {
      static_cast<void>(hipFreeMipmappedArray(mipmapped_));
    } else if (driver_mipmapped_ != nullptr) {
      static_cast<void>(hipMipmappedArrayDestroy(driver_mipmapped_));
    } else if (api_ == ArrayApi::kArrayCreate || api_ == ArrayApi::kArray3DCreate) {
      static_cast<void>(hipArrayDestroy(array_));
    } else {
      static_cast<void>(hipFreeArray(array_));
    }
  }

  LargeArray(const LargeArray&) = delete;
  LargeArray& operator=(const LargeArray&) = delete;

  hipArray_t get() const { return array_; }

 private:
  static constexpr unsigned int kMipmapLevels = 2;
  ArrayApi api_;
  hipArray_t array_ = nullptr;
  hipMipmappedArray_t mipmapped_ = nullptr;
  // hipMipmappedArrayCreate is a driver API, and its handle is a different type on NVIDIA.
  hipmipmappedArray driver_mipmapped_ = nullptr;
};

// A 2D array of the maximum width, with the maximum height or enough rows to reach 4 GiB, and a
// 3D array of the maximum width that is just over 4 GiB.
struct Dimensions {
  size_t width;
  size_t height;
  size_t depth;  // 0 for a 2D array.

  size_t RowBytes() const { return width * kTexelBytes; }
  size_t Bytes() const { return RowBytes() * height * (depth == 0 ? 1 : depth); }
};

Dimensions Largest2D() {
  hipDeviceProp_t props{};
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  const size_t width = static_cast<size_t>(props.maxTexture2D[0]);
  const size_t rows_for_4gib = (4 * kGiB + width * kTexelBytes - 1) / (width * kTexelBytes);
  return Dimensions{width, std::min(static_cast<size_t>(props.maxTexture2D[1]), rows_for_4gib),
                    0};
}

Dimensions Large3D() {
  hipDeviceProp_t props{};
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  const size_t width = static_cast<size_t>(props.maxTexture3D[0]);
  // Layers of at most 1 GiB, so that several of them are needed to pass 4 GiB.
  const size_t height =
      std::min(static_cast<size_t>(props.maxTexture3D[1]), kGiB / (width * kTexelBytes));
  const size_t depth = 4 * kGiB / (width * height * kTexelBytes) + 1;
  if (depth > static_cast<size_t>(props.maxTexture3D[2])) {
    HIP_SKIP_TEST("The maximum 3D array is smaller than 4 GiB");
  }
  return Dimensions{width, height, depth};
}

// A point-sampled, unnormalized texture object over an array.
class TextureView {
 public:
  explicit TextureView(hipArray_t array) {
    hipResourceDesc res{};
    res.resType = hipResourceTypeArray;
    res.res.array.array = array;
    hipTextureDesc tex{};
    tex.addressMode[0] = hipAddressModeClamp;
    tex.addressMode[1] = hipAddressModeClamp;
    tex.addressMode[2] = hipAddressModeClamp;
    tex.filterMode = hipFilterModePoint;
    tex.readMode = hipReadModeElementType;
    tex.normalizedCoords = 0;
    HIP_CHECK(hipCreateTextureObject(&tex_, &res, &tex, nullptr));
  }
  ~TextureView() { static_cast<void>(hipDestroyTextureObject(tex_)); }
  TextureView(const TextureView&) = delete;
  TextureView& operator=(const TextureView&) = delete;
  hipTextureObject_t get() const { return tex_; }

 private:
  hipTextureObject_t tex_ = 0;
};

// Returns the number of texels of `array` that differ from `base`, or from `box.layout` inside
// `box`.
unsigned long long CountArrayMismatches(hipArray_t array, const Dimensions& dims,
                                        const Layout& base, const Box& box = kEmptyBox) {
  TextureView view(array);
  large_memory::MismatchCounter bad;
  CountTexelMismatches<<<4096, 256>>>(view.get(), dims.width, dims.height, dims.depth, base, box,
                                      bad.ptr());
  HIP_CHECK(hipGetLastError());
  return bad.Read();
}

// A linear device or pinned host buffer of `bytes`.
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

// Fills `bytes` of a device or host buffer with the pattern for `salt`.
void FillBuffer(unsigned char* ptr, size_t bytes, bool host, unsigned int salt) {
  if (host) {
    large_memory::FillHostPattern(ptr, bytes, salt);
  } else {
    large_memory::FillPattern<<<4096, 256>>>(ptr, bytes, salt);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
  }
}

// Fills the whole array with the pattern for `salt`, copied from a device buffer with padded
// rows, and returns the layout it was filled with.
Layout FillArray(hipArray_t array, const Dimensions& dims, unsigned int salt) {
  const size_t pitch = dims.RowBytes() + kSrcRowPadding;
  const size_t layers = dims.depth == 0 ? 1 : dims.depth;
  large_memory::SkippingDeviceAlloc src(pitch * dims.height * layers);
  FillBuffer(src.ptr(), pitch * dims.height * layers, false, salt);
  if (dims.depth == 0) {
    HIP_CHECK(hipMemcpy2DToArray(array, 0, 0, src.ptr(), pitch, dims.RowBytes(), dims.height,
                                 hipMemcpyDeviceToDevice));
  } else {
    hipMemcpy3DParms params{};
    params.srcPtr = make_hipPitchedPtr(src.ptr(), pitch, dims.width, dims.height);
    params.dstArray = array;
    params.extent = make_hipExtent(dims.width, dims.height, dims.depth);
    params.kind = hipMemcpyDeviceToDevice;
    HIP_CHECK(hipMemcpy3D(&params));
  }
  return Layout{0, pitch, dims.height, salt, false};
}

// Salts of the first and second patterns written to an array.
constexpr unsigned int kSaltA = 0x5A;
constexpr unsigned int kSaltB = 0xC3;
}  // namespace

/**
 * Test Description
 * ------------------------
 *  - Allocates the large arrays with each array allocation API: the 2D array (about 4 GiB, up
 *    to the dimension limits) with hipMallocArray and hipArrayCreate, level 0 of the same size
 *    in a two-level mipmapped array with hipMallocMipmappedArray and hipMipmappedArrayCreate,
 *    and the 3D array (just over 4 GiB) with hipMalloc3DArray and hipArray3DCreate. Fills the
 *    array and reads every texel back through a texture object.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_Allocate) {
  CHECK_IMAGE_SUPPORT
  const ArrayApi api = GENERATE(ArrayApi::kMallocArray, ArrayApi::kArrayCreate,
                                ArrayApi::kMalloc3DArray, ArrayApi::kArray3DCreate,
                                ArrayApi::kMallocMipmappedArray, ArrayApi::kMipmappedArrayCreate);
  const Dimensions dims = Is3D(api) ? Large3D() : Largest2D();
  INFO(ApiName(api) << " " << dims.width << " x " << dims.height << " x " << dims.depth);
  // The array, and the source buffer it is filled from.
  large_memory::RequireFreeDeviceMemory(2 * dims.Bytes() + 2 * kGiB);
  LargeArray array(api, dims.width, dims.height, dims.depth);

  const Layout layout = FillArray(array.get(), dims, kSaltA);
  REQUIRE(CountArrayMismatches(array.get(), dims, layout) == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Copies into the large 2D array, from device memory and from pinned host memory, with
 *    hipMemcpy2DToArray, hipMemcpy2DToArrayAsync and hipMemcpyToArray. The 2D APIs copy the
 *    whole array, and also a region at a texel offset of (3, 7) that stops short of the far
 *    edges; hipMemcpyToArray copies the whole array. The array is filled with a different
 *    pattern first, and every texel is read back through a texture object: texels inside the
 *    copied region must match the source and texels outside it must keep the first pattern.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_CopyToArray) {
  CHECK_IMAGE_SUPPORT
  enum class Api { k2DToArray, k2DToArrayAsync, kToArray };
  const Api api = GENERATE(Api::k2DToArray, Api::k2DToArrayAsync, Api::kToArray);
  const bool host = GENERATE(false, true);
  const bool partial = GENERATE(false, true);
  if (api == Api::kToArray && partial) {
    // hipMemcpyToArray copies whole rows from the start of the array; there is no partial case.
    return;
  }
  const Dimensions dims = Largest2D();
  INFO("api " << static_cast<int>(api) << " host " << host << " partial " << partial);

  // hipMemcpyToArray copies `count` bytes as whole rows of a source without padding.
  const size_t src_pitch = api == Api::kToArray ? dims.RowBytes() : dims.RowBytes() + 48;
  const size_t src_bytes = src_pitch * dims.height;
  large_memory::RequireFreeDeviceMemory(2 * dims.Bytes() + (host ? 0 : src_bytes) + 2 * kGiB);
  if (host) {
    large_memory::RequireFreeHostMemory(src_bytes);
  }
  LargeArray array(ArrayApi::kMallocArray, dims.width, dims.height, 0);
  const Layout base = FillArray(array.get(), dims, kSaltA);
  Buffer src(src_bytes, host);
  FillBuffer(src.ptr(), src_bytes, host, kSaltB);
  StreamGuard stream(Streams::created);

  // The region copied, in texels.
  const size_t x0 = partial ? 3 : 0;
  const size_t y0 = partial ? 7 : 0;
  const size_t width = dims.width - x0 - (partial ? 5 : 0);
  const size_t height = dims.height - y0 - (partial ? 2 : 0);
  const hipMemcpyKind kind = host ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
  switch (api) {
    case Api::k2DToArray:
      HIP_CHECK(hipMemcpy2DToArray(array.get(), x0 * kTexelBytes, y0, src.ptr(), src_pitch,
                                   width * kTexelBytes, height, kind));
      break;
    case Api::k2DToArrayAsync:
      HIP_CHECK(hipMemcpy2DToArrayAsync(array.get(), x0 * kTexelBytes, y0, src.ptr(), src_pitch,
                                        width * kTexelBytes, height, kind, stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      break;
    case Api::kToArray:
      HIP_CHECK(hipMemcpyToArray(array.get(), 0, 0, src.ptr(), src_bytes, kind));
      break;
  }

  const Box box{x0, x0 + width, y0, y0 + height, 0, 1,
                Layout{0, src_pitch, dims.height, kSaltB, false}};
  REQUIRE(CountArrayMismatches(array.get(), dims, base, box) == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Fills the large 2D array, then copies all of it out to device memory and to pinned host
 *    memory with hipMemcpy2DFromArray, hipMemcpy2DFromArrayAsync (into rows padded to a
 *    different pitch) and hipMemcpyFromArray. Verifies every destination byte: copied bytes must
 *    match the texel they came from and row padding must be unchanged.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_CopyFromArray) {
  CHECK_IMAGE_SUPPORT
  enum class Api { k2DFromArray, k2DFromArrayAsync, kFromArray };
  const Api api = GENERATE(Api::k2DFromArray, Api::k2DFromArrayAsync, Api::kFromArray);
  const bool host = GENERATE(false, true);
  const Dimensions dims = Largest2D();
  INFO("api " << static_cast<int>(api) << " host " << host);

  // hipMemcpyFromArray copies `count` bytes as whole rows of a destination without padding.
  const size_t dst_pitch =
      api == Api::kFromArray ? dims.RowBytes() : dims.RowBytes() + kDstRowPadding;
  const size_t dst_bytes = dst_pitch * dims.height;
  large_memory::RequireFreeDeviceMemory(2 * dims.Bytes() + (host ? 0 : dst_bytes) + 2 * kGiB);
  if (host) {
    large_memory::RequireFreeHostMemory(dst_bytes);
  }
  LargeArray array(ArrayApi::kMallocArray, dims.width, dims.height, 0);
  const Layout layout = FillArray(array.get(), dims, kSaltA);
  Buffer dst(dst_bytes, host);
  if (host) {
    std::memset(dst.ptr(), kSentinel, dst_bytes);
  } else {
    HIP_CHECK(hipMemset(dst.ptr(), kSentinel, dst_bytes));
  }
  StreamGuard stream(Streams::created);

  const hipMemcpyKind kind = host ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;
  switch (api) {
    case Api::k2DFromArray:
      HIP_CHECK(hipMemcpy2DFromArray(dst.ptr(), dst_pitch, array.get(), 0, 0, dims.RowBytes(),
                                     dims.height, kind));
      break;
    case Api::k2DFromArrayAsync:
      HIP_CHECK(hipMemcpy2DFromArrayAsync(dst.ptr(), dst_pitch, array.get(), 0, 0,
                                          dims.RowBytes(), dims.height, kind, stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
      break;
    case Api::kFromArray:
      HIP_CHECK(hipMemcpyFromArray(dst.ptr(), array.get(), 0, 0, dst_bytes, kind));
      break;
  }

  unsigned long long bad = 0;
  if (host) {
    bad = large_memory::CountHostPitchedMismatches(dst.ptr(), dst_pitch, dims.height,
                                                   layout.pitch, layout.rows, dims.RowBytes(),
                                                   dims.height, 1, dst_bytes, kSaltA);
  } else {
    large_memory::MismatchCounter counter;
    large_memory::CountPitchedMismatches<<<4096, 256>>>(
        dst.ptr(), dst_pitch, dims.height, layout.pitch, layout.rows, dims.RowBytes(),
        dims.height, 1, dst_bytes, kSaltA, counter.ptr());
    HIP_CHECK(hipGetLastError());
    bad = counter.Read();
  }
  REQUIRE(bad == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Copies between two of the large 2D arrays with hipMemcpy2DArrayToArray: the whole array,
 *    and a region from texel offset (2, 4) of the source to texel offset (3, 7) of the
 *    destination. Every texel of the destination is read back through a texture object.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_ArrayToArray) {
  CHECK_IMAGE_SUPPORT
  const bool partial = GENERATE(false, true);
  const Dimensions dims = Largest2D();
  INFO("partial " << partial);
  large_memory::RequireFreeDeviceMemory(3 * dims.Bytes() + 2 * kGiB);
  LargeArray src(ArrayApi::kMallocArray, dims.width, dims.height, 0);
  LargeArray dst(ArrayApi::kArrayCreate, dims.width, dims.height, 0);
  const Layout src_layout = FillArray(src.get(), dims, kSaltA);
  const Layout dst_layout = FillArray(dst.get(), dims, kSaltB);

  const size_t src_x = partial ? 2 : 0, src_y = partial ? 4 : 0;
  const size_t dst_x = partial ? 3 : 0, dst_y = partial ? 7 : 0;
  const size_t width = dims.width - (partial ? 3 + 4 : 0);
  const size_t height = dims.height - (partial ? 7 + 1 : 0);
  HIP_CHECK(hipMemcpy2DArrayToArray(dst.get(), dst_x * kTexelBytes, dst_y, src.get(),
                                    src_x * kTexelBytes, src_y, width * kTexelBytes, height,
                                    hipMemcpyDeviceToDevice));

  Layout copied = src_layout;
  copied.offset = src_y * src_layout.pitch + src_x * kTexelBytes;
  const Box box{dst_x, dst_x + width, dst_y, dst_y + height, 0, 1, copied};
  REQUIRE(CountArrayMismatches(dst.get(), dims, dst_layout, box) == 0);
}

/**
 * Test Description
 * ------------------------
 *  - The row copy APIs address one row of an array, so they copy a full row of the large 2D
 *    array, from a texel offset of 3 (48 bytes) to the end of the row:
 *    - hipMemcpyHtoA, hipMemcpyHtoAAsync and hipMemcpyDtoA write the row; every texel of the
 *      array is then read back through a texture object.
 *    - hipMemcpyAtoH, hipMemcpyAtoHAsync and hipMemcpyAtoD read the row into a buffer with
 *      guard bytes; every byte of the buffer is verified.
 *    - hipMemcpyAtoA copies the row to another array at texel offset 2; every texel of the
 *      destination array is read back through a texture object.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_RowCopies) {
  CHECK_IMAGE_SUPPORT
  enum class Api { kHtoA, kHtoAAsync, kDtoA, kAtoH, kAtoHAsync, kAtoD, kAtoA };
  const Api api = GENERATE(Api::kHtoA, Api::kHtoAAsync, Api::kDtoA, Api::kAtoH, Api::kAtoHAsync,
                           Api::kAtoD, Api::kAtoA);
  const Dimensions dims = Largest2D();
  INFO("api " << static_cast<int>(api));
  constexpr size_t kArrayOffset = 3 * kTexelBytes;
  const size_t count = dims.RowBytes() - kArrayOffset;
  // The array, the buffer it is filled from, and for hipMemcpyAtoA the destination array.
  large_memory::RequireFreeDeviceMemory((api == Api::kAtoA ? 3 : 2) * dims.Bytes() + 2 * kGiB);
  LargeArray array(ArrayApi::kMallocArray, dims.width, dims.height, 0);
  const Layout base = FillArray(array.get(), dims, kSaltA);
  StreamGuard stream(Streams::created);

  if (api == Api::kHtoA || api == Api::kHtoAAsync || api == Api::kDtoA) {
    const bool host = api != Api::kDtoA;
    Buffer src(count, host);
    FillBuffer(src.ptr(), count, host, kSaltB);
    if (api == Api::kHtoA) {
      HIP_CHECK(hipMemcpyHtoA(array.get(), kArrayOffset, src.ptr(), count));
    } else if (api == Api::kHtoAAsync) {
      HIP_CHECK(hipMemcpyHtoAAsync(array.get(), kArrayOffset, src.ptr(), count, stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
    } else {
      HIP_CHECK(hipMemcpyDtoA(array.get(), kArrayOffset,
                              reinterpret_cast<hipDeviceptr_t>(src.ptr()), count));
    }
    const Box box{3, dims.width, 0, 1, 0, 1, Layout{0, dims.RowBytes(), 1, kSaltB, false}};
    REQUIRE(CountArrayMismatches(array.get(), dims, base, box) == 0);
  } else if (api == Api::kAtoA) {
    LargeArray dst(ArrayApi::kArrayCreate, dims.width, dims.height, 0);
    const Layout dst_base = FillArray(dst.get(), dims, kSaltB);
    constexpr size_t kDstOffset = 2 * kTexelBytes;
    HIP_CHECK(hipMemcpyAtoA(dst.get(), kDstOffset, array.get(), kArrayOffset, count));
    Layout copied = base;
    copied.offset = kArrayOffset;
    const Box box{2, 2 + count / kTexelBytes, 0, 1, 0, 1, copied};
    REQUIRE(CountArrayMismatches(dst.get(), dims, dst_base, box) == 0);
  } else {
    const bool host = api != Api::kAtoD;
    const size_t total = kGuard + count + kGuard;
    Buffer dst(total, host);
    if (host) {
      std::memset(dst.ptr(), kSentinel, total);
    } else {
      HIP_CHECK(hipMemset(dst.ptr(), kSentinel, total));
    }
    if (api == Api::kAtoH) {
      HIP_CHECK(hipMemcpyAtoH(dst.ptr() + kGuard, array.get(), kArrayOffset, count));
    } else if (api == Api::kAtoHAsync) {
      HIP_CHECK(hipMemcpyAtoHAsync(dst.ptr() + kGuard, array.get(), kArrayOffset, count,
                                   stream.stream()));
      HIP_CHECK(hipStreamSynchronize(stream.stream()));
    } else {
      HIP_CHECK(hipMemcpyAtoD(reinterpret_cast<hipDeviceptr_t>(dst.ptr() + kGuard), array.get(),
                              kArrayOffset, count));
    }
    // Row 0 of the array holds bytes [0, RowBytes()) of the fill pattern.
    unsigned long long bad = 0;
    if (host) {
      bad = large_memory::CountHostLinearMismatches(dst.ptr(), total, kGuard, count,
                                                    kArrayOffset, kSaltA);
    } else {
      large_memory::MismatchCounter counter;
      large_memory::CountLinearMismatches<<<4096, 256>>>(dst.ptr(), total, kGuard, count,
                                                         kArrayOffset, kSaltA, counter.ptr());
      HIP_CHECK(hipGetLastError());
      bad = counter.Read();
    }
    REQUIRE(bad == 0);
  }
}

/**
 * Test Description
 * ------------------------
 *  - Allocates a 3D array with the width and layer size of the large 3D array, deep enough to
 *    use about 80% of free device memory, with hipMalloc3DArray and hipArray3DCreate. Fills it
 *    one layer at a time, each layer with its own pattern, and reads every texel back through a
 *    texture object.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_NearCapacity3D) {
  CHECK_IMAGE_SUPPORT
  const ArrayApi api = GENERATE(ArrayApi::kMalloc3DArray, ArrayApi::kArray3DCreate);
  Dimensions dims = Large3D();
  hipDeviceProp_t props{};
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  const size_t layer_bytes = dims.RowBytes() * dims.height;
  // Leave room for the one-layer source buffer.
  const size_t budget = large_memory::NearCapacityBufferBytes(1);
  dims.depth = std::min(static_cast<size_t>(props.maxTexture3D[2]),
                        budget > layer_bytes ? budget / layer_bytes - 1 : 0);
  if (dims.depth < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }
  INFO(ApiName(api) << " " << dims.width << " x " << dims.height << " x " << dims.depth);
  LargeArray array(api, dims.width, dims.height, dims.depth);

  // One layer of source, refilled for each layer.
  large_memory::SkippingDeviceAlloc layer(layer_bytes);
  for (size_t z = 0; z < dims.depth; ++z) {
    FillBuffer(layer.ptr(), layer_bytes, false, kSaltA ^ static_cast<unsigned int>(z));
    hipMemcpy3DParms params{};
    params.srcPtr = make_hipPitchedPtr(layer.ptr(), dims.RowBytes(), dims.width, dims.height);
    params.dstArray = array.get();
    params.dstPos = make_hipPos(0, 0, z);
    params.extent = make_hipExtent(dims.width, dims.height, 1);
    params.kind = hipMemcpyDeviceToDevice;
    HIP_CHECK(hipMemcpy3D(&params));
  }

  const Layout layout{0, dims.RowBytes(), dims.height, kSaltA, true};
  REQUIRE(CountArrayMismatches(array.get(), dims, layout) == 0);
}

/**
 * Test Description
 * ------------------------
 *  - Allocates as many of the large 2D arrays as fit in about 80% of free device memory (at
 *    least two), alternating hipMallocArray and hipArrayCreate. Fills each with its own pattern
 *    and then reads every texel of every array back through a texture object, so arrays that
 *    share or lose backing memory are detected.
 * Test source
 * ------------------------
 *  - unit/memory/hipArrayLarge.cc
 * Test requirements
 * ------------------------
 *  - Image support
 *  - HIP_VERSION >= 7.2
 */
HIP_TEST_CASE(Unit_hipArrayLarge_NearCapacityManyArrays) {
  CHECK_IMAGE_SUPPORT
  const Dimensions dims = Largest2D();
  // Leave room for the source buffer each array is filled from.
  const size_t budget = large_memory::NearCapacityBufferBytes(1);
  const size_t count = budget > dims.Bytes() ? budget / dims.Bytes() - 1 : 0;
  INFO("arrays " << count << " of " << dims.Bytes() << " bytes");
  if (count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kNotEnoughFreeGpuMemory);
  }
  std::vector<std::unique_ptr<LargeArray>> arrays;
  std::vector<Layout> layouts;
  for (size_t i = 0; i < count; ++i) {
    arrays.push_back(std::make_unique<LargeArray>(
        i % 2 == 0 ? ArrayApi::kMallocArray : ArrayApi::kArrayCreate, dims.width, dims.height, 0));
    layouts.push_back(FillArray(arrays.back()->get(), dims, kSaltA + static_cast<unsigned>(i)));
  }
  size_t bad_arrays = 0;
  for (size_t i = 0; i < count; ++i) {
    bad_arrays += CountArrayMismatches(arrays[i]->get(), dims, layouts[i]) != 0;
  }
  REQUIRE(bad_arrays == 0);
}
