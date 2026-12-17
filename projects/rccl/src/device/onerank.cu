/*************************************************************************
 * Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "alloc.h"
#include "collectives.h"
#include "cudawrap.h"
#include "common_kernel.h"
#include <cuda_runtime.h>
#include <type_traits>

#if defined(__gfx950__)
#define COLL_UNROLL 1
#elif defined(__gfx908__) || defined(__gfx942__)
#define COLL_UNROLL 2
#else
#define COLL_UNROLL 4
#endif

namespace {
// rccl_float8 and rccl_bfloat8 are different types in the host pass and the gfx942 device
// pass (rccl_float8.h), so a kernel templated on them is registered under a name the gfx942
// code object does not contain. The fp8 kernels are instantiated on these stand-ins instead,
// and the element type is resolved in the kernel body, which only the device pass compiles.
struct OneRankFloat8e4m3 {};
struct OneRankFloat8e5m2 {};

template <typename T>
struct OneRankEltType {
  using Type = T;
};
#if defined(RCCL_FLOAT8)
template <>
struct OneRankEltType<OneRankFloat8e4m3> {
  using Type = rccl_float8;
};
template <>
struct OneRankEltType<OneRankFloat8e5m2> {
  using Type = rccl_bfloat8;
};
#endif

template <template <typename> class Func, typename Elt>
__global__ __launch_bounds__(512, 1) void oneRankReduce(void* dst, void* src, void* acc, size_t nElts,
                                                        uint64_t redOpArg, bool redOpArgIsPtr) {
  using T = typename OneRankEltType<Elt>::Type;
  using RedOp = Func<T>;
  int tid = threadIdx.x;
  int tn = blockDim.x;
  int bid = blockIdx.x;
  int bn = gridDim.x;

    // each block/channel gets a roughly equal segment of 16 byte packs
  constexpr int EltPerPack = 16 / sizeof(T);
  intptr_t i0 = (bid + 0) * alignUp(divUp(nElts, bn), EltPerPack);
  intptr_t i1 = (bid + 1) * alignUp(divUp(nElts, bn), EltPerPack);
  i0 = min(i0, nElts);
  i1 = min(i1, nElts);

  // As in common.h: RedOpArg knows how the scalar in user memory maps onto opArg, which
  // for fp8 is not simply its own bits.
  if constexpr (RedOpArg<RedOp>::ArgUsed) {
    if (redOpArgIsPtr) {
      redOpArg = RedOpArg<RedOp>::loadArg(reinterpret_cast<void*>(redOpArg));
    }
  }

  if (acc != nullptr) {
    void* srcPtr = (T*)src + i0;
    void* accPtr = (T*)acc + i0;
    void* dstPtr = (T*)dst + i0;
    void* srcs[2] = {srcPtr, accPtr};
    void* dsts[1] = {dstPtr};
    reduceCopy<COLL_UNROLL, 0, RedOp, T, 0, 2, 2, 0, 1, 1, /*PreOpSrcs=*/1>(tid, tn, redOpArg, true, 2, srcs, 1, dsts,
                                                                            i1 - i0);
  } else {
    src = (T*)src + i0;
    dst = (T*)dst + i0;
    reduceCopy<COLL_UNROLL, 0, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/1>(tid, tn, redOpArg, true, 1, &src, 1, &dst,
                                                                            i1 - i0);
  }
}

// [RCCL] fp8 <-> float conversion kernels for the widened fp8 ReduceScatter (collectives.cc). They reuse
// the stand-in types above so the gfx942 code object finds its kernels (see OneRankEltType).
template <typename Elt>
__global__ __launch_bounds__(512, 1) void fp8WidenKernel(float* dst, const void* src, size_t rowStride, size_t chunk,
                                                         size_t n) {
  using T = typename OneRankEltType<Elt>::Type;
  const T* in = (const T*)src;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    size_t r = i / chunk;
    size_t c = i - r * chunk;
    dst[i] = float(in[r * rowStride + c]);
  }
}

// float -> fp8 without saturation: an overflow comes back as NaN (or infinity for OCP e5m2), so amax tracking and loss
// scaling still see it. The fp8 ring converts its partials the same way on gfx942 and gfx1250 (cvt_pk_fp8_f32 with
// clamping off). The HIP fp8 types saturate by default, so they convert through __hip_cvt_float_to_fp8 with
// __HIP_NOSAT. The software fp8 types used where HIP has none (rccl_float8.h) are converted by their constructor, which
// clips, as the ring on those archs does. HIP's fp8 names only exist in passes where rccl_float8.h includes hip_fp8.h
// (RCCL_FLOAT8_IS_HIP_FP8), and clang checks them even in a discarded if-constexpr branch, so that branch is compiled
// only there.
template <typename T, typename = void>
struct Fp8HipInterpretation {
  static constexpr bool kHip = false;
};
template <typename T>
struct Fp8HipInterpretation<T, std::void_t<decltype(T::__default_interpret)>> {
  static constexpr bool kHip = true;
};

template <typename T>
__device__ __forceinline__ void fp8StoreNoSat(T* out, float v) {
  static_assert(sizeof(T) == sizeof(uint8_t), "fp8 types are one byte");
#if defined(RCCL_FLOAT8_IS_HIP_FP8)
  if constexpr (Fp8HipInterpretation<T>::kHip) {
    *reinterpret_cast<__hip_fp8_storage_t*>(out) = __hip_cvt_float_to_fp8(v, __HIP_NOSAT, T::__default_interpret);
  } else {
    *out = T(v);
  }
#else
  *out = T(v);
#endif
}

template <typename Elt>
__global__ __launch_bounds__(512, 1) void fp8NarrowKernel(void* dst, const float* src, size_t n, float divisor) {
  using T = typename OneRankEltType<Elt>::Type;
  T* out = (T*)dst;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    fp8StoreNoSat(out + i, src[i] / divisor);
  }
}

// Two-level widened ReduceScatter, stage 2: dst[i] = sum over s of float(src[s * n + i]), in slice order.
template <typename Elt>
__global__ __launch_bounds__(512, 1) void fp8SumSlicesKernel(float* dst, const void* src, size_t nSlices, size_t n) {
  using T = typename OneRankEltType<Elt>::Type;
  const T* in = (const T*)src;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float acc = 0.0f;
    for (size_t s = 0; s < nSlices; s++) acc += float(in[s * n + i]);
    dst[i] = acc;
  }
}

// Two-level widened ReduceScatter, stage 4: dst[i] = fp8(sum over s of slice s / divisor), where slice `self` is read
// from `selfSrc` and the others from src[s * n + i].
template <typename Elt>
__global__ __launch_bounds__(512, 1) void fp8SumNarrowKernel(void* dst, const float* src, const float* selfSrc,
                                                             size_t self, size_t nSlices, size_t n, float divisor) {
  using T = typename OneRankEltType<Elt>::Type;
  T* out = (T*)dst;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float acc = 0.0f;
    for (size_t s = 0; s < nSlices; s++) acc += s == self ? selfSrc[i] : src[s * n + i];
    fp8StoreNoSat(out + i, acc / divisor);
  }
}
} // namespace

ncclResult_t ncclLaunchOneRank(void* dst, void const* src, size_t nElts, struct ncclDevRedOpFull redOp,
                               ncclDataType_t eltType, cudaStream_t stream, cudaEvent_t launchCompletionEvent,
                               void const* acc) {
  size_t eltSize = ncclTypeSize(eltType);

  // handles all_reduce for non-PreMulSum ops
  // for 1 rank, out-of-place is memcpy to self, and in-place is nop
  if (acc == nullptr && redOp.op != ncclDevPreMulSum) {
    if (dst != src) {
      NCCLCHECK(ncclCudaMemcpyAsync((char*)dst, (char*)src, nElts * eltSize, stream));
    }
    return ncclSuccess;
  }

  // handles all_reduce (both in-place and out-of-place) for PreMulSum
  //
  // handles all_reduce_bias (both in-place and out-of-place) for all ops
  // bias is applied as op(allreduce_result, bias), using the same reduction op:
  //   Sum/Avg/PreMulSum -> result + bias  (applyReduce delegates to FuncSum)
  //   Prod              -> result * bias
  //   Min/Max           -> min/max(result, bias)
  // SumPostDiv (ncclAvg on integers) maps to FuncSum here because:
  //   1. applyReduce for FuncSumPostDiv delegates to FuncSum (addition)
  //   2. for 1-rank, post-divide by nRanks=1 is identity
  //   3. FuncSumPostDiv has a static_assert restricting it to unsigned types
  void const* kernel;

#define CASE(ncclDataType, dataType) \
  case ncclDataType: \
    switch (redOp.op) { \
    case ncclDevSum: \
      kernel = (void const*)&oneRankReduce<FuncSum, dataType>; \
      break; \
    case ncclDevProd: \
      kernel = (void const*)&oneRankReduce<FuncProd, dataType>; \
      break; \
    case ncclDevMinMax: \
      kernel = (void const*)&oneRankReduce<FuncMinMax, dataType>; \
      break; \
    case ncclDevPreMulSum: \
      kernel = (void const*)&oneRankReduce<FuncPreMulSum, dataType>; \
      break; \
    case ncclDevSumPostDiv: \
      kernel = (void const*)&oneRankReduce<FuncSum, dataType>; \
      break; \
    default: \
      return ncclInvalidArgument; \
    } \
    break;

  switch (eltType) {
    CASE(ncclInt8, int8_t)
    CASE(ncclUint8, uint8_t)
    CASE(ncclInt32, int32_t)
    CASE(ncclUint32, uint32_t)
    CASE(ncclInt64, int64_t)
    CASE(ncclUint64, uint64_t)
#if defined(RCCL_FLOAT8)
    CASE(ncclFloat8e4m3, OneRankFloat8e4m3)
    CASE(ncclFloat8e5m2, OneRankFloat8e5m2)
#endif
    CASE(ncclFloat16, half)
#if defined(RCCL_BFLOAT16)
    CASE(ncclBfloat16, hip_bfloat16)
#endif
    CASE(ncclFloat32, float)
    CASE(ncclFloat64, double)
  default:
    return ncclInvalidArgument;
  }
#undef CASE

  dim3 grid = {0, 1, 1};
  grid.x = std::min(32, (int)divUp(nElts * eltSize, 16 << 10));
  dim3 block = {512, 1, 1};
  void* mutableSrc = const_cast<void*>(src);
  void* mutableAcc = const_cast<void*>(acc);
  void* args[6] = {&dst, &mutableSrc, &mutableAcc, &nElts, &redOp.scalarArg, &redOp.scalarArgIsPtr};

#if CUDART_VERSION >= 12030
  if (launchCompletionEvent != nullptr) {
    int driverVersion;
    NCCLCHECK(ncclCudaDriverVersion(&driverVersion));
    if (driverVersion >= 12030) {
      cudaLaunchAttribute attr = {};
      attr.id = cudaLaunchAttributeLaunchCompletionEvent;
      attr.val.launchCompletionEvent.event = launchCompletionEvent;
      attr.val.launchCompletionEvent.flags = 0;
      cudaLaunchConfig_t config = {};
      config.gridDim = grid;
      config.blockDim = block;
      config.stream = stream;
      config.attrs = &attr;
      config.numAttrs = 1;
      CUDACHECK(cudaLaunchKernelExC(&config, kernel, args));
      return ncclSuccess;
    }
  }
#endif
  if (launchCompletionEvent != nullptr) {
    WARN("CUDA launch-completion events require CUDA 12.3 or newer; recording the user event before launch");
    CUDACHECK(cudaEventRecord(launchCompletionEvent, stream));
  }
  CUDACHECK(cudaLaunchKernel(kernel, grid, block, args, 0, stream));
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// Profiler GPU-clock probe.
//
// A 1-thread kernel that samples the GPU globaltimer -- the same
// clock the device profiler stamps into KernelCh timestamps -- into a
// host-visible location. The profiler thread launches this
// around CPU clock reads to build a GPU->CPU time mapping, so it can
// convert GPU-derived event timestamps (KernelCh, KernelPhase) to
// CLOCK_MONOTONIC/CLOCK_REALTIME. Only used when a plugin asks for
// NCCL-sourced timings.
// ---------------------------------------------------------------------------
namespace {
__global__ void ncclProfClockProbeKernel(unsigned long long* out) {
#if defined(__HIP_PLATFORM_AMD__)
  // [RCCL] device/common.h's globaltimer() is wall_clock64() on AMD; that header is not included here.
  *out = wall_clock64();
#else
  *out = globaltimer();
#endif
}
} // namespace

ncclResult_t ncclProfilerProbeGpuClock(unsigned long long* devOut, cudaStream_t stream) {
  void* args[1] = {(void*)&devOut};
  // Deliberately not CUDACHECK: this probe runs continuously on the
  // profiler thread and is often the first CUDA call to observe a
  // context poisoned by unrelated GPU work (e.g. a driver-contained
  // NVLink/hardware fault). A WARN here would wrongly implicate the
  // profiler during triage, so fail quietly, clear the sticky error,
  // and let the caller skip this calibration anchor.
  cudaError_t err =
    cudaLaunchKernel((void const*)&ncclProfClockProbeKernel, dim3(1, 1, 1), dim3(1, 1, 1), args, 0, stream);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return ncclUnhandledCudaError;
  }
  return ncclSuccess;
}

// ---------------------------------------------------------------------------
// [RCCL] fp8 widen / narrow launchers (widened fp8 ReduceScatter).
// ---------------------------------------------------------------------------
static dim3 rcclFp8CastGrid(size_t n) {
  return dim3((unsigned)std::min<size_t>(divUp(n, 512), 4096), 1, 1);
}

ncclResult_t rcclLaunchFp8Widen(float* dst, void const* src, size_t rowStride, size_t nRows, size_t chunk,
                                ncclDataType_t type, cudaStream_t stream) {
#if defined(RCCL_FLOAT8)
  size_t n = nRows * chunk;
  if (n == 0) return ncclSuccess;
  void const* kernel;
  switch (type) {
  case ncclFloat8e4m3:
    kernel = (void const*)&fp8WidenKernel<OneRankFloat8e4m3>;
    break;
  case ncclFloat8e5m2:
    kernel = (void const*)&fp8WidenKernel<OneRankFloat8e5m2>;
    break;
  default:
    return ncclInvalidArgument;
  }
  void* args[5] = {&dst, &src, &rowStride, &chunk, &n};
  CUDACHECK(cudaLaunchKernel(kernel, rcclFp8CastGrid(n), dim3(512, 1, 1), args, 0, stream));
  return ncclSuccess;
#else
  return ncclInvalidArgument;
#endif
}

ncclResult_t rcclLaunchFp8Narrow(void* dst, float const* src, size_t n, float divisor, ncclDataType_t type,
                                 cudaStream_t stream) {
#if defined(RCCL_FLOAT8)
  if (n == 0) return ncclSuccess;
  void const* kernel;
  switch (type) {
  case ncclFloat8e4m3:
    kernel = (void const*)&fp8NarrowKernel<OneRankFloat8e4m3>;
    break;
  case ncclFloat8e5m2:
    kernel = (void const*)&fp8NarrowKernel<OneRankFloat8e5m2>;
    break;
  default:
    return ncclInvalidArgument;
  }
  void* args[4] = {&dst, &src, &n, &divisor};
  CUDACHECK(cudaLaunchKernel(kernel, rcclFp8CastGrid(n), dim3(512, 1, 1), args, 0, stream));
  return ncclSuccess;
#else
  return ncclInvalidArgument;
#endif
}

ncclResult_t rcclLaunchFp8SumSlices(float* dst, void const* src, size_t nSlices, size_t n, ncclDataType_t type,
                                    cudaStream_t stream) {
#if defined(RCCL_FLOAT8)
  if (n == 0) return ncclSuccess;
  void const* kernel;
  switch (type) {
  case ncclFloat8e4m3:
    kernel = (void const*)&fp8SumSlicesKernel<OneRankFloat8e4m3>;
    break;
  case ncclFloat8e5m2:
    kernel = (void const*)&fp8SumSlicesKernel<OneRankFloat8e5m2>;
    break;
  default:
    return ncclInvalidArgument;
  }
  void* args[4] = {&dst, &src, &nSlices, &n};
  CUDACHECK(cudaLaunchKernel(kernel, rcclFp8CastGrid(n), dim3(512, 1, 1), args, 0, stream));
  return ncclSuccess;
#else
  return ncclInvalidArgument;
#endif
}

ncclResult_t rcclLaunchFp8SumNarrow(void* dst, float const* src, float const* selfSrc, size_t self, size_t nSlices,
                                    size_t n, float divisor, ncclDataType_t type, cudaStream_t stream) {
#if defined(RCCL_FLOAT8)
  if (n == 0) return ncclSuccess;
  void const* kernel;
  switch (type) {
  case ncclFloat8e4m3:
    kernel = (void const*)&fp8SumNarrowKernel<OneRankFloat8e4m3>;
    break;
  case ncclFloat8e5m2:
    kernel = (void const*)&fp8SumNarrowKernel<OneRankFloat8e5m2>;
    break;
  default:
    return ncclInvalidArgument;
  }
  void* args[7] = {&dst, &src, &selfSrc, &self, &nSlices, &n, &divisor};
  CUDACHECK(cudaLaunchKernel(kernel, rcclFp8CastGrid(n), dim3(512, 1, 1), args, 0, stream));
  return ncclSuccess;
#else
  return ncclInvalidArgument;
#endif
}
