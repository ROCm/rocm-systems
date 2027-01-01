/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

/**
 * @file tile_shapes_tester.cpp
 * @brief Tile put/get tests over a table of edge-case geometries.
 *
 * The geometries stress both IPC copy paths (load/store and SDMA): byte and half-word elements at
 * unaligned addresses, X, Y and Z extents beyond one SDMA packet, permuted outer strides, a fourth
 * dimension, a row pitch too wide for the packet's pitch field, a multi-chunk linear copy, and a
 * tile with no unit-stride dimension, which SDMA cannot express. Every byte of the destination
 * buffer is compared with a host reference, so writes outside a tile are caught too.
 */

#include "tile_shapes_tester.hpp"

#include <algorithm>
#include <cstring>

#include <rocshmem/rocshmem.hpp>

#include "../../src/context_incl.hpp"

#include <rocshmem/rocshmem_TILE_impl.hpp>

using namespace rocshmem;

namespace {

enum class TileShapesScope { Thread, Wave, WG };

struct TileShapesInfo {
  bool valid;
  bool is_put;
  TileShapesScope scope;
};

// X(name, is_put, scope)
#define TILE_SHAPES_FOREACH_TEST_TYPE(X) \
  X(TileShapesPut, true, Thread)         \
  X(TileShapesGet, false, Thread)        \
  X(TileShapesPutWave, true, Wave)       \
  X(TileShapesGetWave, false, Wave)      \
  X(TileShapesPutWG, true, WG)           \
  X(TileShapesGetWG, false, WG)

__host__ __device__ constexpr TileShapesInfo tile_shapes_info(TestType type) {
#define TILE_SHAPES_INFO_CASE(NAME, IS_PUT, SCOPE) \
  case NAME##TestType:                             \
    return TileShapesInfo{true, IS_PUT, TileShapesScope::SCOPE};
  switch (type) {
    TILE_SHAPES_FOREACH_TEST_TYPE(TILE_SHAPES_INFO_CASE)
  default:
    return TileShapesInfo{false, false, TileShapesScope::Thread};
  }
#undef TILE_SHAPES_INFO_CASE
}

}  // namespace

// The tile API needs tensor and tuple types with linkage, so these stay out of the anonymous
// namespace.
template <typename T, int N>
struct ShapesTensor {
  using element_type        = T;
  static constexpr int ndim = N;

  T* data;
  int s[N];

  __device__ ShapesTensor(T* data_, const int* strides) : data(data_) {
    for (int d = 0; d < N; d++)
      s[d] = strides[d];
  }

  __device__ T* data_handle() const { return data; }
  __device__ int stride(int dim) const { return s[dim]; }
};

template <int N>
struct ShapesTuple {
  int v[N];

  __device__ explicit ShapesTuple(const int* vals) {
    for (int d = 0; d < N; d++)
      v[d] = vals[d];
  }
  __device__ int get(int dim) const { return v[dim]; }
};

namespace {

template <bool IsPut, TileShapesScope Scope, typename T, int N>
__device__ void tile_shapes_op(rocshmem_ctx_t ctx, T* dst_data, T* src_data, const int* ext,
                               const int* dst_s, const int* src_s) {
  constexpr int pe  = 1;
  const int zero[N] = {};
  ShapesTensor<T, N> dst(dst_data, dst_s);
  ShapesTensor<T, N> src(src_data, src_s);
  ShapesTuple<N> start(zero);
  ShapesTuple<N> boundary(ext);
  if constexpr (IsPut) {
    if constexpr (Scope == TileShapesScope::Thread) {
      rocshmem_ctx_tile_put(ctx, dst, src, start, boundary, pe, 0);
    } else if constexpr (Scope == TileShapesScope::Wave) {
      rocshmem_ctx_tile_put_wave(ctx, dst, src, start, boundary, pe, 0);
    } else {
      rocshmem_ctx_tile_put_wg(ctx, dst, src, start, boundary, pe, 0);
    }
  } else {
    if constexpr (Scope == TileShapesScope::Thread) {
      rocshmem_ctx_tile_get(ctx, dst, src, start, boundary, pe, 0);
    } else if constexpr (Scope == TileShapesScope::Wave) {
      rocshmem_ctx_tile_get_wave(ctx, dst, src, start, boundary, pe, 0);
    } else {
      rocshmem_ctx_tile_get_wg(ctx, dst, src, start, boundary, pe, 0);
    }
  }
}

template <bool IsPut, TileShapesScope Scope>
__device__ void tile_shapes_copy(rocshmem_ctx_t ctx, uint8_t* dest, uint8_t* source,
                                 const TileShape& shape) {
  uint8_t* dst = dest + shape.dst_off;
  uint8_t* src = source + shape.src_off;
  switch (shape.elem_bytes) {
  case 1:
    tile_shapes_op<IsPut, Scope, uint8_t, 4>(ctx, dst, src, shape.ext, shape.dst_s, shape.src_s);
    break;
  case 2:
    tile_shapes_op<IsPut, Scope, uint16_t, 4>(ctx, reinterpret_cast<uint16_t*>(dst),
                                              reinterpret_cast<uint16_t*>(src), shape.ext,
                                              shape.dst_s, shape.src_s);
    break;
  case 4:
    tile_shapes_op<IsPut, Scope, uint32_t, 4>(ctx, reinterpret_cast<uint32_t*>(dst),
                                              reinterpret_cast<uint32_t*>(src), shape.ext,
                                              shape.dst_s, shape.src_s);
    break;
  default:
    tile_shapes_op<IsPut, Scope, uint64_t, 4>(ctx, reinterpret_cast<uint64_t*>(dst),
                                              reinterpret_cast<uint64_t*>(src), shape.ext,
                                              shape.dst_s, shape.src_s);
    break;
  }
}

__device__ void tile_shapes_start_timer(rocshmem_ctx_t ctx, long long int* start_time) {
  __syncthreads();
  if (threadIdx.x == 0) {
    rocshmem_ctx_quiet(ctx);
    start_time[get_flat_grid_id()] = wall_clock64();
  }
  __syncthreads();
}

__device__ void tile_shapes_stop_timer(rocshmem_ctx_t ctx, long long int* end_time) {
  __syncthreads();
  if (threadIdx.x == 0) {
    rocshmem_ctx_quiet(ctx);
    end_time[get_flat_grid_id()] = wall_clock64();
  }
}

}  // namespace

/******************************************************************************
 * DEVICE KERNELS
 *****************************************************************************/

// Only the first thread, wavefront or workgroup copies, so tiles never race with each other.
template <TestType Type>
__global__ void TileShapesTest(int loop, int skip, long long int* start_time,
                               long long int* end_time, uint8_t* source, uint8_t* dest,
                               const TileShape* shapes, int num_shapes, ShmemContextType ctx_type,
                               int wf_size) {
  constexpr TileShapesInfo info = tile_shapes_info(Type);
  __shared__ rocshmem_ctx_t ctx;
  rocshmem_wg_ctx_create(ctx_type, &ctx);

  bool active = get_flat_grid_id() == 0;
  if constexpr (info.scope == TileShapesScope::Thread)
    active = active && threadIdx.x == 0;
  if constexpr (info.scope == TileShapesScope::Wave)
    active = active && threadIdx.x < wf_size;

  for (int i = 0; i < loop + skip; i++) {
    if (i == skip)
      tile_shapes_start_timer(ctx, start_time);
    if (active) {
      for (int s = 0; s < num_shapes; s++) {
        tile_shapes_copy<info.is_put, info.scope>(ctx, dest, source, shapes[s]);
      }
    }
  }

  tile_shapes_stop_timer(ctx, end_time);
  rocshmem_wg_ctx_destroy(&ctx);
}

/******************************************************************************
 * SHAPE TABLE
 *****************************************************************************/

namespace {

struct ShapeSpec {
  const char* name;
  int elem_bytes;
  int ext[4];
  int src_s[4];  // 0 for a unit dimension: filled in as packed
  int dst_s[4];
  int src_misalign;  // elements
  int dst_misalign;
};

const ShapeSpec kShapeSpecs[] = {
    {"u8 unaligned rows", 1, {1, 1, 33, 77}, {0, 0, 100, 1}, {0, 0, 81, 1}, 1, 3},
    {"u16 column-major", 2, {1, 1, 50, 20}, {0, 0, 1, 64}, {0, 0, 1, 52}, 0, 5},
    {"u8 X beyond one packet", 1, {1, 1, 2, 40001}, {0, 0, 40011, 1}, {0, 0, 40003, 1}, 0, 0},
    {"u16 Y beyond one packet", 2, {1, 1, 17000, 4}, {0, 0, 6, 1}, {0, 0, 5, 1}, 0, 0},
    {"u32 Z beyond one packet", 4, {1, 2100, 2, 8}, {0, 40, 12, 1}, {0, 32, 10, 1}, 0, 0},
    {"u32 permuted outer strides", 4, {1, 6, 5, 8}, {0, 10, 64, 1}, {0, 50, 10, 1}, 0, 0},
    {"u64 4-D", 8, {3, 5, 6, 7}, {1000, 108, 9, 1}, {700, 51, 8, 1}, 0, 0},
    {"u8 pitch beyond the pitch field", 1, {1, 1, 3, 33}, {0, 0, 600001, 1}, {0, 0, 64, 1}, 0, 0},
    {"u8 multi-chunk linear", 1, {1, 1, 1, 5000000}, {0, 0, 0, 1}, {0, 0, 0, 1}, 2, 1},
    {"u32 no unit stride (CU path)", 4, {1, 1, 16, 16}, {0, 0, 48, 3}, {0, 0, 40, 2}, 0, 0},
    {"u32 merged outer dimensions", 4, {1, 4, 8, 16}, {0, 160, 20, 1}, {0, 192, 24, 1}, 0, 0},
    {"u32 packed to padded", 4, {1, 1, 100, 300}, {0, 0, 300, 1}, {0, 0, 333, 1}, 0, 0},
};
constexpr int kNumShapes = sizeof(kShapeSpecs) / sizeof(kShapeSpecs[0]);

size_t shape_span(const int* ext, const int* s, int eb) {
  size_t last = 0;
  for (int d = 0; d < 4; d++)
    last += static_cast<size_t>(ext[d] - 1) * s[d];
  return (last + 1) * eb;
}

void fill_unit_strides(const int* ext, int* s) {
  for (int d = 3; d >= 0; d--) {
    if (s[d] != 0)
      continue;
    size_t span = 1;
    for (int k = d + 1; k < 4; k++)
      span += static_cast<size_t>(ext[k] - 1) * s[k];
    s[d] = static_cast<int>(span);
  }
}

size_t align_up(size_t v, size_t a) {
  return (v + a - 1) / a * a;
}

void reference_copy(const TileShape& sh, uint8_t* dst, const uint8_t* src) {
  for (int i0 = 0; i0 < sh.ext[0]; i0++) {
    for (int i1 = 0; i1 < sh.ext[1]; i1++) {
      for (int i2 = 0; i2 < sh.ext[2]; i2++) {
        for (int i3 = 0; i3 < sh.ext[3]; i3++) {
          const size_t so =
              static_cast<size_t>(i0) * sh.src_s[0] + static_cast<size_t>(i1) * sh.src_s[1] +
              static_cast<size_t>(i2) * sh.src_s[2] + static_cast<size_t>(i3) * sh.src_s[3];
          const size_t d_o =
              static_cast<size_t>(i0) * sh.dst_s[0] + static_cast<size_t>(i1) * sh.dst_s[1] +
              static_cast<size_t>(i2) * sh.dst_s[2] + static_cast<size_t>(i3) * sh.dst_s[3];
          std::memcpy(dst + sh.dst_off + d_o * sh.elem_bytes, src + sh.src_off + so * sh.elem_bytes,
                      sh.elem_bytes);
        }
      }
    }
  }
}

constexpr uint8_t kDestFill = 0xcd;

uint8_t source_byte(size_t i) {
  return static_cast<uint8_t>(i * 131 + 7);
}

}  // namespace

/******************************************************************************
 * HOST TESTER CLASS
 *****************************************************************************/

TileShapesTester::TileShapesTester(TesterArguments args) : Tester(args) {
  const TileShapesInfo info = tile_shapes_info(_type);
  if (!info.valid) {
    std::cerr << "TileShapesTester: unhandled TestType " << _type << "\n";
    exit(EXIT_FAILURE);
  }

  size_t src_end     = 0;
  size_t dst_end     = 0;
  size_t total_bytes = 0;
  for (const ShapeSpec& spec : kShapeSpecs) {
    TileShape sh{};
    sh.elem_bytes = spec.elem_bytes;
    size_t elems  = 1;
    for (int d = 0; d < 4; d++) {
      sh.ext[d]   = spec.ext[d];
      sh.src_s[d] = spec.src_s[d];
      sh.dst_s[d] = spec.dst_s[d];
      elems *= spec.ext[d];
    }
    fill_unit_strides(sh.ext, sh.src_s);
    fill_unit_strides(sh.ext, sh.dst_s);
    sh.src_off = align_up(src_end, 256) + spec.src_misalign * spec.elem_bytes;
    sh.dst_off = align_up(dst_end, 256) + spec.dst_misalign * spec.elem_bytes;
    src_end    = sh.src_off + shape_span(sh.ext, sh.src_s, sh.elem_bytes);
    dst_end    = sh.dst_off + shape_span(sh.ext, sh.dst_s, sh.elem_bytes);
    total_bytes += elems * sh.elem_bytes;
    shapes.push_back(sh);
  }
  buf_bytes = align_up(std::max(src_end, dst_end) + 256, 256);
  CHECK_HIP(hipMalloc(&shapes_d, shapes.size() * sizeof(TileShape)));
  CHECK_HIP(
      hipMemcpy(shapes_d, shapes.data(), shapes.size() * sizeof(TileShape), hipMemcpyHostToDevice));
  max_msg_size            = total_bytes;
  this->args.min_msg_size = total_bytes;

  buf_a = static_cast<uint8_t*>(rocshmem_malloc(buf_bytes));
  buf_b = static_cast<uint8_t*>(rocshmem_malloc(buf_bytes));
  if (!buf_a || !buf_b) {
    std::cerr << "TileShapesTester: rocshmem_malloc of " << buf_bytes << " bytes failed\n";
    exit(EXIT_FAILURE);
  }
  // Put: local source, remote dest. Get: remote source, local dest.
  source = info.is_put ? buf_a : buf_b;
  dest   = info.is_put ? buf_b : buf_a;
}

TileShapesTester::~TileShapesTester() {
  rocshmem_free(buf_a);
  rocshmem_free(buf_b);
  if (shapes_d)
    CHECK_HIP(hipFree(shapes_d));
}

void TileShapesTester::resetBuffers(uint64_t /*size*/) {
  CHECK_HIP(hipMemset(dest, kDestFill, buf_bytes));
  shape_src.resize(buf_bytes);
  for (size_t i = 0; i < buf_bytes; i++)
    shape_src[i] = source_byte(i);
  CHECK_HIP(hipMemcpy(source, shape_src.data(), buf_bytes, hipMemcpyHostToDevice));
}

void TileShapesTester::launchKernel(dim3 gridSize, dim3 blockSize, int loop, uint64_t /*size*/) {
#define TILE_SHAPES_LAUNCH_CASE(NAME, IS_PUT, SCOPE)                                         \
  case NAME##TestType:                                                                       \
    hipLaunchKernelGGL(TileShapesTest<NAME##TestType>, gridSize, blockSize, 0, stream, loop, \
                       args.skip, start_time, end_time, source, dest, shapes_d, kNumShapes,  \
                       _shmem_context, wf_size);                                             \
    break;

  switch (_type) {
    TILE_SHAPES_FOREACH_TEST_TYPE(TILE_SHAPES_LAUNCH_CASE)
  default:
    std::cerr << "TileShapesTester: unhandled TestType " << _type << "\n";
    exit(EXIT_FAILURE);
  }
#undef TILE_SHAPES_LAUNCH_CASE

  num_msgs       = loop + args.skip;
  num_timed_msgs = loop;
}

void TileShapesTester::verifyResults(uint64_t /*size*/) {
  // Put lands on PE 1; get lands on PE 0.
  if (args.myid != (tile_shapes_info(_type).is_put ? 1 : 0))
    return;

  std::vector<uint8_t> expected(buf_bytes, kDestFill);
  for (const TileShape& sh : shapes)
    reference_copy(sh, expected.data(), shape_src.data());

  std::vector<uint8_t> actual(buf_bytes);
  CHECK_HIP(hipMemcpy(actual.data(), dest, buf_bytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < buf_bytes; i++) {
    if (actual[i] == expected[i])
      continue;
    int owner = -1;
    for (int s = 0; s < kNumShapes; s++) {
      if (i >= shapes[s].dst_off &&
          i < shapes[s].dst_off +
                  shape_span(shapes[s].ext, shapes[s].dst_s, shapes[s].elem_bytes)) {
        owner = s;
      }
    }
    std::cerr << "TileShapesTester: verification failed at byte " << i << " (shape "
              << (owner >= 0 ? kShapeSpecs[owner].name : "none: outside every tile")
              << ") got=" << static_cast<int>(actual[i])
              << " expected=" << static_cast<int>(expected[i]) << "\n";
    exit(EXIT_FAILURE);
  }
}
