/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

/**
 * @file tile_sdma_tester.cpp
 * @brief Tile put/get tests aimed at the IPC backend's SDMA tile path.
 *
 * Sweep tests copy a SWEEP_ROWS-row sub-tile of a float matrix whose rows are padded past the
 * widest tile, so every size is a genuinely strided 2-D copy. The column count scales with the
 * message size. One tile per thread, wavefront or workgroup, depending on the scope. Run with
 * ROCSHMEM_SDMA_TILE_ENABLED=0 and =1 to compare the CU and SDMA paths.
 *
 * Shapes tests copy a table of geometries chosen to hit the SDMA planner's edge cases: byte and
 * half-word elements at unaligned addresses, X, Y and Z extents beyond one packet, permuted outer
 * strides, a fourth dimension, a row pitch too wide for the pitch field, a multi-chunk linear
 * copy, and a tile with no unit-stride dimension that must take the CU path. Every byte of the
 * destination buffer is compared with a host reference, so writes outside a tile are caught too.
 */

#include "tile_sdma_tester.hpp"

#include <algorithm>
#include <cstring>

#include <rocshmem/rocshmem.hpp>

#include "../../src/context_incl.hpp"

#include <rocshmem/rocshmem_TILE_impl.hpp>

using namespace rocshmem;

namespace {

enum class TileSdmaScope { Thread, Wave, WG };

struct TileSdmaInfo {
  bool valid;
  bool is_put;
  TileSdmaScope scope;
  bool shapes;
};

// X(name, is_put, scope, shapes)
#define TILE_SDMA_FOREACH_SWEEP_TYPE(X)         \
  X(TileSdmaPut2D,         true,  Thread, false) \
  X(TileSdmaGet2D,         false, Thread, false) \
  X(TileSdmaPutWave2D,     true,  Wave,   false) \
  X(TileSdmaGetWave2D,     false, Wave,   false) \
  X(TileSdmaPutWG2D,       true,  WG,     false) \
  X(TileSdmaGetWG2D,       false, WG,     false)

#define TILE_SDMA_FOREACH_SHAPES_TYPE(X)        \
  X(TileSdmaShapesPut,     true,  Thread, true)  \
  X(TileSdmaShapesGet,     false, Thread, true)  \
  X(TileSdmaShapesPutWave, true,  Wave,   true)  \
  X(TileSdmaShapesGetWave, false, Wave,   true)  \
  X(TileSdmaShapesPutWG,   true,  WG,     true)  \
  X(TileSdmaShapesGetWG,   false, WG,     true)

#define TILE_SDMA_FOREACH_TEST_TYPE(X) \
  TILE_SDMA_FOREACH_SWEEP_TYPE(X)      \
  TILE_SDMA_FOREACH_SHAPES_TYPE(X)

__host__ __device__ constexpr TileSdmaInfo tile_sdma_info(TestType type) {
#define TILE_SDMA_INFO_CASE(NAME, IS_PUT, SCOPE, SHAPES) \
  case NAME##TestType:                                   \
    return TileSdmaInfo{true, IS_PUT, TileSdmaScope::SCOPE, SHAPES};
  switch (type) {
    TILE_SDMA_FOREACH_TEST_TYPE(TILE_SDMA_INFO_CASE)
    default:
      return TileSdmaInfo{false, false, TileSdmaScope::Thread, false};
  }
#undef TILE_SDMA_INFO_CASE
}

}  // namespace

// The tile API needs tensor and tuple types with linkage, so these stay out of the anonymous
// namespace.
template <typename T, int N>
struct SdmaTensor {
  using element_type = T;
  static constexpr int ndim = N;

  T* data;
  int s[N];

  __device__ SdmaTensor(T* data_, const int* strides) : data(data_) {
    for (int d = 0; d < N; d++) s[d] = strides[d];
  }

  __device__ T* data_handle() const { return data; }
  __device__ int stride(int dim) const { return s[dim]; }
};

template <int N>
struct SdmaTuple {
  int v[N];

  __device__ explicit SdmaTuple(const int* vals) {
    for (int d = 0; d < N; d++) v[d] = vals[d];
  }
  __device__ int get(int dim) const { return v[dim]; }
};

namespace {

template <bool IsPut, TileSdmaScope Scope, typename T, int N>
__device__ void tile_sdma_op(rocshmem_ctx_t ctx, T* dst_data, T* src_data, const int* ext,
                             const int* dst_s, const int* src_s) {
  constexpr int pe = 1;
  const int zero[N] = {};
  SdmaTensor<T, N> dst(dst_data, dst_s);
  SdmaTensor<T, N> src(src_data, src_s);
  SdmaTuple<N> start(zero);
  SdmaTuple<N> boundary(ext);
  if constexpr (IsPut) {
    if constexpr (Scope == TileSdmaScope::Thread) {
      rocshmem_ctx_tile_put(ctx, dst, src, start, boundary, pe, 0);
    } else if constexpr (Scope == TileSdmaScope::Wave) {
      rocshmem_ctx_tile_put_wave(ctx, dst, src, start, boundary, pe, 0);
    } else {
      rocshmem_ctx_tile_put_wg(ctx, dst, src, start, boundary, pe, 0);
    }
  } else {
    if constexpr (Scope == TileSdmaScope::Thread) {
      rocshmem_ctx_tile_get(ctx, dst, src, start, boundary, pe, 0);
    } else if constexpr (Scope == TileSdmaScope::Wave) {
      rocshmem_ctx_tile_get_wave(ctx, dst, src, start, boundary, pe, 0);
    } else {
      rocshmem_ctx_tile_get_wg(ctx, dst, src, start, boundary, pe, 0);
    }
  }
}

template <bool IsPut, TileSdmaScope Scope>
__device__ void tile_sdma_shape(rocshmem_ctx_t ctx, uint8_t* dest, uint8_t* source,
                                const TileSdmaShape& shape) {
  uint8_t* dst = dest + shape.dst_off;
  uint8_t* src = source + shape.src_off;
  switch (shape.elem_bytes) {
    case 1:
      tile_sdma_op<IsPut, Scope, uint8_t, 4>(ctx, dst, src, shape.ext, shape.dst_s, shape.src_s);
      break;
    case 2:
      tile_sdma_op<IsPut, Scope, uint16_t, 4>(ctx, reinterpret_cast<uint16_t*>(dst),
                                              reinterpret_cast<uint16_t*>(src), shape.ext,
                                              shape.dst_s, shape.src_s);
      break;
    case 4:
      tile_sdma_op<IsPut, Scope, uint32_t, 4>(ctx, reinterpret_cast<uint32_t*>(dst),
                                              reinterpret_cast<uint32_t*>(src), shape.ext,
                                              shape.dst_s, shape.src_s);
      break;
    default:
      tile_sdma_op<IsPut, Scope, uint64_t, 4>(ctx, reinterpret_cast<uint64_t*>(dst),
                                              reinterpret_cast<uint64_t*>(src), shape.ext,
                                              shape.dst_s, shape.src_s);
      break;
  }
}

__device__ void tile_sdma_start_timer(rocshmem_ctx_t ctx, long long int* start_time) {
  __syncthreads();
  if (threadIdx.x == 0) {
    rocshmem_ctx_quiet(ctx);
    start_time[get_flat_grid_id()] = wall_clock64();
  }
  __syncthreads();
}

__device__ void tile_sdma_stop_timer(rocshmem_ctx_t ctx, long long int* end_time) {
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

template <TestType Type>
__global__ void TileSdmaSweepTest(int loop, int skip, long long int* start_time,
                                  long long int* end_time, float* source, float* dest, int cols,
                                  int pitch, size_t slot_elems, ShmemContextType ctx_type,
                                  int wf_size) {
  constexpr TileSdmaInfo info = tile_sdma_info(Type);
  __shared__ rocshmem_ctx_t ctx;
  rocshmem_wg_ctx_create(ctx_type, &ctx);

  size_t slot;
  if constexpr (info.scope == TileSdmaScope::Thread) {
    slot = get_flat_id();
  } else if constexpr (info.scope == TileSdmaScope::Wave) {
    slot = get_flat_id() / wf_size;
  } else {
    slot = get_flat_grid_id();
  }
  const int ext[2] = {TileSdmaTester::SWEEP_ROWS, cols};
  const int strides[2] = {pitch, 1};

  for (int i = 0; i < loop + skip; i++) {
    if (i == skip) tile_sdma_start_timer(ctx, start_time);
    tile_sdma_op<info.is_put, info.scope, float, 2>(ctx, dest + slot * slot_elems,
                                                    source + slot * slot_elems, ext, strides,
                                                    strides);
  }

  tile_sdma_stop_timer(ctx, end_time);
  rocshmem_wg_ctx_destroy(&ctx);
}

// Only the first thread, wavefront or workgroup copies, so tiles never race with each other.
template <TestType Type>
__global__ void TileSdmaShapesTest(int loop, int skip, long long int* start_time,
                                   long long int* end_time, uint8_t* source, uint8_t* dest,
                                   const TileSdmaShape* shapes, int num_shapes,
                                   ShmemContextType ctx_type, int wf_size) {
  constexpr TileSdmaInfo info = tile_sdma_info(Type);
  __shared__ rocshmem_ctx_t ctx;
  rocshmem_wg_ctx_create(ctx_type, &ctx);

  bool active = get_flat_grid_id() == 0;
  if constexpr (info.scope == TileSdmaScope::Thread) active = active && threadIdx.x == 0;
  if constexpr (info.scope == TileSdmaScope::Wave) active = active && threadIdx.x < wf_size;

  for (int i = 0; i < loop + skip; i++) {
    if (i == skip) tile_sdma_start_timer(ctx, start_time);
    if (active) {
      for (int s = 0; s < num_shapes; s++) {
        tile_sdma_shape<info.is_put, info.scope>(ctx, dest, source, shapes[s]);
      }
    }
  }

  tile_sdma_stop_timer(ctx, end_time);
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
  for (int d = 0; d < 4; d++) last += static_cast<size_t>(ext[d] - 1) * s[d];
  return (last + 1) * eb;
}

void fill_unit_strides(const int* ext, int* s) {
  for (int d = 3; d >= 0; d--) {
    if (s[d] != 0) continue;
    size_t span = 1;
    for (int k = d + 1; k < 4; k++) span += static_cast<size_t>(ext[k] - 1) * s[k];
    s[d] = static_cast<int>(span);
  }
}

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

void reference_copy(const TileSdmaShape& sh, uint8_t* dst, const uint8_t* src) {
  for (int i0 = 0; i0 < sh.ext[0]; i0++) {
    for (int i1 = 0; i1 < sh.ext[1]; i1++) {
      for (int i2 = 0; i2 < sh.ext[2]; i2++) {
        for (int i3 = 0; i3 < sh.ext[3]; i3++) {
          const size_t so = static_cast<size_t>(i0) * sh.src_s[0] +
                            static_cast<size_t>(i1) * sh.src_s[1] +
                            static_cast<size_t>(i2) * sh.src_s[2] +
                            static_cast<size_t>(i3) * sh.src_s[3];
          const size_t d_o = static_cast<size_t>(i0) * sh.dst_s[0] +
                             static_cast<size_t>(i1) * sh.dst_s[1] +
                             static_cast<size_t>(i2) * sh.dst_s[2] +
                             static_cast<size_t>(i3) * sh.dst_s[3];
          std::memcpy(dst + sh.dst_off + d_o * sh.elem_bytes,
                      src + sh.src_off + so * sh.elem_bytes, sh.elem_bytes);
        }
      }
    }
  }
}

constexpr uint8_t kDestFill = 0xcd;

uint8_t source_byte(size_t i) { return static_cast<uint8_t>(i * 131 + 7); }

float sweep_value(size_t slot, int row, int col) {
  return static_cast<float>((slot * 7 + static_cast<size_t>(row) * 131 + col) % 251);
}

}  // namespace

/******************************************************************************
 * HOST TESTER CLASS
 *****************************************************************************/

TileSdmaTester::TileSdmaTester(TesterArguments args) : Tester(args) {
  const TileSdmaInfo info = tile_sdma_info(_type);
  if (!info.valid) {
    std::cerr << "TileSdmaTester: unhandled TestType " << _type << "\n";
    exit(EXIT_FAILURE);
  }

  if (info.shapes) {
    size_t src_end = 0;
    size_t dst_end = 0;
    size_t total_bytes = 0;
    for (const ShapeSpec& spec : kShapeSpecs) {
      TileSdmaShape sh{};
      sh.elem_bytes = spec.elem_bytes;
      size_t elems = 1;
      for (int d = 0; d < 4; d++) {
        sh.ext[d] = spec.ext[d];
        sh.src_s[d] = spec.src_s[d];
        sh.dst_s[d] = spec.dst_s[d];
        elems *= spec.ext[d];
      }
      fill_unit_strides(sh.ext, sh.src_s);
      fill_unit_strides(sh.ext, sh.dst_s);
      sh.src_off = align_up(src_end, 256) + spec.src_misalign * spec.elem_bytes;
      sh.dst_off = align_up(dst_end, 256) + spec.dst_misalign * spec.elem_bytes;
      src_end = sh.src_off + shape_span(sh.ext, sh.src_s, sh.elem_bytes);
      dst_end = sh.dst_off + shape_span(sh.ext, sh.dst_s, sh.elem_bytes);
      total_bytes += elems * sh.elem_bytes;
      shapes.push_back(sh);
    }
    buf_bytes = align_up(std::max(src_end, dst_end) + 256, 256);
    CHECK_HIP(hipMalloc(&shapes_d, shapes.size() * sizeof(TileSdmaShape)));
    CHECK_HIP(hipMemcpy(shapes_d, shapes.data(), shapes.size() * sizeof(TileSdmaShape),
                        hipMemcpyHostToDevice));
    max_msg_size = total_bytes;
    this->args.min_msg_size = total_bytes;
  } else {
    const size_t row_bytes = SWEEP_ROWS * sizeof(float);
    max_msg_size = std::max(args.max_msg_size / row_bytes, size_t{1}) * row_bytes;
    this->args.min_msg_size = std::min(SWEEP_MIN_BYTES, max_msg_size);
    sweep_pitch = static_cast<int>(max_msg_size / row_bytes) + SWEEP_ROW_PAD;
    sweep_slot_elems = static_cast<size_t>(SWEEP_ROWS) * sweep_pitch;
    buf_bytes = numTiles() * sweep_slot_elems * sizeof(float);
  }

  buf_a = static_cast<uint8_t*>(rocshmem_malloc(buf_bytes));
  buf_b = static_cast<uint8_t*>(rocshmem_malloc(buf_bytes));
  if (!buf_a || !buf_b) {
    std::cerr << "TileSdmaTester: rocshmem_malloc of " << buf_bytes << " bytes failed\n";
    exit(EXIT_FAILURE);
  }
  // Put: local source, remote dest. Get: remote source, local dest.
  source = info.is_put ? buf_a : buf_b;
  dest = info.is_put ? buf_b : buf_a;
}

TileSdmaTester::~TileSdmaTester() {
  rocshmem_free(buf_a);
  rocshmem_free(buf_b);
  if (shapes_d) CHECK_HIP(hipFree(shapes_d));
}

size_t TileSdmaTester::numTiles() const {
  switch (tile_sdma_info(_type).scope) {
    case TileSdmaScope::Thread:
      return static_cast<size_t>(args.num_wgs) * args.wg_size;
    case TileSdmaScope::Wave:
      return static_cast<size_t>(args.num_wgs) * num_warps;
    default:
      return args.num_wgs;
  }
}

void TileSdmaTester::resetBuffers(uint64_t /*size*/) {
  if (tile_sdma_info(_type).shapes) {
    resetShapes();
  } else {
    resetSweep();
  }
}

void TileSdmaTester::resetSweep() {
  CHECK_HIP(hipMemset(dest, 0, buf_bytes));
  // Fill every column up to the pitch so a copy that runs past a row is detectable.
  std::vector<float> h_src(buf_bytes / sizeof(float), -1.0f);
  for (size_t slot = 0; slot < numTiles(); slot++) {
    for (int r = 0; r < SWEEP_ROWS; r++) {
      for (int c = 0; c < sweep_pitch; c++) {
        h_src[slot * sweep_slot_elems + static_cast<size_t>(r) * sweep_pitch + c] =
            sweep_value(slot, r, c);
      }
    }
  }
  CHECK_HIP(hipMemcpy(source, h_src.data(), buf_bytes, hipMemcpyHostToDevice));
}

void TileSdmaTester::resetShapes() {
  CHECK_HIP(hipMemset(dest, kDestFill, buf_bytes));
  shape_src.resize(buf_bytes);
  for (size_t i = 0; i < buf_bytes; i++) shape_src[i] = source_byte(i);
  CHECK_HIP(hipMemcpy(source, shape_src.data(), buf_bytes, hipMemcpyHostToDevice));
}

void TileSdmaTester::launchKernel(dim3 gridSize, dim3 blockSize, int loop, uint64_t size) {
  const TileSdmaInfo info = tile_sdma_info(_type);
  const int cols = static_cast<int>(size / (SWEEP_ROWS * sizeof(float)));

#define TILE_SDMA_LAUNCH_SWEEP(NAME, IS_PUT, SCOPE, SHAPES)                                \
  case NAME##TestType:                                                                     \
    hipLaunchKernelGGL(TileSdmaSweepTest<NAME##TestType>, gridSize, blockSize, 0, stream,  \
                       loop, args.skip, start_time, end_time,                              \
                       reinterpret_cast<float*>(source), reinterpret_cast<float*>(dest),   \
                       cols, sweep_pitch, sweep_slot_elems, _shmem_context, wf_size);      \
    break;
#define TILE_SDMA_LAUNCH_SHAPES(NAME, IS_PUT, SCOPE, SHAPES)                               \
  case NAME##TestType:                                                                     \
    hipLaunchKernelGGL(TileSdmaShapesTest<NAME##TestType>, gridSize, blockSize, 0, stream, \
                       loop, args.skip, start_time, end_time, source, dest, shapes_d,      \
                       kNumShapes, _shmem_context, wf_size);                               \
    break;

  switch (_type) {
    TILE_SDMA_FOREACH_SWEEP_TYPE(TILE_SDMA_LAUNCH_SWEEP)
    TILE_SDMA_FOREACH_SHAPES_TYPE(TILE_SDMA_LAUNCH_SHAPES)
    default:
      std::cerr << "TileSdmaTester: unhandled TestType " << _type << "\n";
      exit(EXIT_FAILURE);
  }
#undef TILE_SDMA_LAUNCH_SWEEP
#undef TILE_SDMA_LAUNCH_SHAPES

  const size_t tiles_per_loop = info.shapes ? 1 : numTiles();
  num_msgs = (loop + args.skip) * tiles_per_loop;
  num_timed_msgs = loop * tiles_per_loop;
}

void TileSdmaTester::verifyResults(uint64_t size) {
  // Put lands on PE 1; get lands on PE 0.
  if (args.myid != (tile_sdma_info(_type).is_put ? 1 : 0)) return;
  if (tile_sdma_info(_type).shapes) {
    verifyShapes();
  } else {
    verifySweep(size);
  }
}

void TileSdmaTester::verifySweep(uint64_t size) {
  const int cols = static_cast<int>(size / (SWEEP_ROWS * sizeof(float)));
  std::vector<float> h_dest(buf_bytes / sizeof(float));
  CHECK_HIP(hipMemcpy(h_dest.data(), dest, buf_bytes, hipMemcpyDeviceToHost));
  for (size_t slot = 0; slot < numTiles(); slot++) {
    for (int r = 0; r < SWEEP_ROWS; r++) {
      for (int c = 0; c < sweep_pitch; c++) {
        const float expected = c < cols ? sweep_value(slot, r, c) : 0.0f;
        const float actual =
            h_dest[slot * sweep_slot_elems + static_cast<size_t>(r) * sweep_pitch + c];
        if (actual != expected) {
          std::cerr << "TileSdmaTester: sweep verification failed size=" << size
                    << " slot=" << slot << " row=" << r << " col=" << c
                    << (c < cols ? "" : " (padding)") << " got=" << actual
                    << " expected=" << expected << "\n";
          exit(EXIT_FAILURE);
        }
      }
    }
  }
}

void TileSdmaTester::verifyShapes() {
  std::vector<uint8_t> expected(buf_bytes, kDestFill);
  for (const TileSdmaShape& sh : shapes) reference_copy(sh, expected.data(), shape_src.data());

  std::vector<uint8_t> actual(buf_bytes);
  CHECK_HIP(hipMemcpy(actual.data(), dest, buf_bytes, hipMemcpyDeviceToHost));
  for (size_t i = 0; i < buf_bytes; i++) {
    if (actual[i] == expected[i]) continue;
    int owner = -1;
    for (int s = 0; s < kNumShapes; s++) {
      if (i >= shapes[s].dst_off &&
          i < shapes[s].dst_off + shape_span(shapes[s].ext, shapes[s].dst_s, shapes[s].elem_bytes)) {
        owner = s;
      }
    }
    std::cerr << "TileSdmaTester: shapes verification failed at byte " << i << " (shape "
              << (owner >= 0 ? kShapeSpecs[owner].name : "none: outside every tile")
              << ") got=" << static_cast<int>(actual[i])
              << " expected=" << static_cast<int>(expected[i]) << "\n";
    exit(EXIT_FAILURE);
  }
}
