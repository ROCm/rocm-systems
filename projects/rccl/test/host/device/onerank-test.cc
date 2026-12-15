/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/device/onerank.cu: ncclLaunchOneRank's copy-or-reduce choice, its kernel
// table and launch geometry, observed through hip_fakes.cc's launch and copy hooks.

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <cstring>
#include <vector>

#include <hip/hip_runtime.h>

#include "nccl.h"
#include "debug.h"
#include "device.h"

#include "ScopedHook.h"
#include "fakes/hip_fakes.h"

// device/common.h is the kernel-side runtime (shared memory, work batches) and does not compile host-only;
// onerank.cu only needs the reduceCopy and RedOp templates common_kernel.h layers on top of it.
#define NCCL_DEVICE_COMMON_H_
#include ONERANK_CC_PATH

namespace {

constexpr size_t kElts = 100;

struct Launch {
  const void* fn;
  dim3 grid;
  dim3 block;
  size_t shmem;
  hipStream_t stream;
  void* dst;
  void* src;
  void* acc;
  size_t nElts;
  uint64_t scalarArg;
  bool scalarArgIsPtr;
};

ncclDevRedOpFull Op(ncclDevRedOp_t op, uint64_t scalarArg = 0, bool scalarArgIsPtr = false) {
  ncclDevRedOpFull full{};
  full.op = op;
  full.scalarArg = scalarArg;
  full.scalarArgIsPtr = scalarArgIsPtr;
  return full;
}

template <template <typename> class Func, typename T>
const void* Kernel() {
  return reinterpret_cast<const void*>(&oneRankReduce<Func, T>);
}

class OnerankMicrotest : public ::testing::Test {
 protected:
  void TearDown() override { ResetHipFakes(); }  // g_hipMemcpyAsyncArgs

  ncclResult_t LaunchOneRank(ncclDevRedOpFull op, ncclDataType_t type, const void* acc = nullptr,
                             hipEvent_t event = nullptr, size_t nElts = kElts) {
    return ncclLaunchOneRank(dst_, src_, nElts, op, type, stream_, event, acc);
  }

  char dstStorage_[8] = {};
  char srcStorage_[8] = {};
  void* dst_ = dstStorage_;
  void* src_ = srcStorage_;
  hipStream_t stream_ = reinterpret_cast<hipStream_t>(0x5a);

  std::vector<std::string> trace_;
  hipError_t memcpyResult_ = hipSuccess;
  std::vector<hipStreamCaptureMode> captureModes_;
  int exchangeFailAt_ = 0;
  std::vector<Launch> launches_;
  hipError_t launchResult_ = hipSuccess;
  std::vector<std::pair<hipEvent_t, hipStream_t>> eventRecords_;
  hipError_t eventRecordResult_ = hipSuccess;

  ScopedHook<hipError_t(hipStreamCaptureMode*)> exchange_{
      g_hipThreadExchangeStreamCaptureMode, [this](hipStreamCaptureMode* mode) {
        trace_.push_back("exchange");
        captureModes_.push_back(*mode);
        if (static_cast<int>(captureModes_.size()) == exchangeFailAt_) return hipErrorInvalidValue;
        *mode = captureModes_.size() % 2 ? hipStreamCaptureModeThreadLocal : hipStreamCaptureModeRelaxed;
        return hipSuccess;
      }};
  // hip_fakes.cc records the copy's operands in g_hipMemcpyAsyncArgs; this keeps the order and scripts the result.
  ScopedHook<hipError_t(void*, const void*, size_t, hipMemcpyKind, hipStream_t)> memcpy_{
      g_hipMemcpyAsync, [this](void*, const void*, size_t, hipMemcpyKind, hipStream_t) {
        trace_.push_back("memcpy");
        return memcpyResult_;
      }};
  ScopedHook<hipError_t(hipEvent_t, hipStream_t)> record_{g_hipEventRecord, [this](hipEvent_t e, hipStream_t st) {
    trace_.push_back("record");
    eventRecords_.push_back({e, st});
    return eventRecordResult_;
  }};
  ScopedHook<hipError_t(const void*, dim3, dim3, void**, size_t, hipStream_t)> launch_{
      g_hipLaunchKernel, [this](const void* fn, dim3 grid, dim3 block, void** args, size_t shmem, hipStream_t st) {
        trace_.push_back("launch");
        launches_.push_back({fn, grid, block, shmem, st, *static_cast<void**>(args[0]), *static_cast<void**>(args[1]),
                             *static_cast<void**>(args[2]), *static_cast<size_t*>(args[3]),
                             *static_cast<uint64_t*>(args[4]), *static_cast<bool*>(args[5])});
        return launchResult_;
      }};
};

TEST_F(OnerankMicrotest, InPlaceWithoutBiasIsANoOp) {
  src_ = dst_;
  for (ncclDevRedOp_t op : {ncclDevSum, ncclDevProd, ncclDevMinMax, ncclDevSumPostDiv, ncclNumDevRedOps}) {
    EXPECT_EQ(ncclSuccess, LaunchOneRank(Op(op), ncclFloat32)) << op;
  }
  EXPECT_TRUE(trace_.empty());
}

TEST_F(OnerankMicrotest, OutOfPlaceWithoutBiasIsOneRelaxedCopy) {
  EXPECT_EQ(ncclSuccess, LaunchOneRank(Op(ncclDevMinMax), ncclFloat64));
  EXPECT_EQ((std::vector<std::string>{"exchange", "memcpy", "exchange"}), trace_);
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(dst_, g_hipMemcpyAsyncArgs[0].dst);
  EXPECT_EQ(src_, g_hipMemcpyAsyncArgs[0].src);
  EXPECT_EQ(kElts * sizeof(double), g_hipMemcpyAsyncArgs[0].bytes);
  EXPECT_EQ(hipMemcpyDefault, g_hipMemcpyAsyncArgs[0].kind);
  EXPECT_EQ(stream_, g_hipMemcpyAsyncArgs[0].stream);
  // Relaxed for the copy, then the caller's mode put back.
  EXPECT_EQ((std::vector<hipStreamCaptureMode>{hipStreamCaptureModeRelaxed, hipStreamCaptureModeThreadLocal}),
            captureModes_);
}

TEST_F(OnerankMicrotest, CopyFailuresAreHipErrors) {
  memcpyResult_ = hipErrorInvalidValue;
  EXPECT_EQ(ncclUnhandledCudaError, LaunchOneRank(Op(ncclDevSum), ncclInt8));
  EXPECT_EQ(2u, captureModes_.size());  // the mode is restored on the failure path too
  memcpyResult_ = hipSuccess;
  captureModes_.clear();
  g_hipMemcpyAsyncArgs.clear();
  exchangeFailAt_ = 1;
  EXPECT_EQ(ncclUnhandledCudaError, LaunchOneRank(Op(ncclDevSum), ncclInt8));
  EXPECT_TRUE(g_hipMemcpyAsyncArgs.empty());
  captureModes_.clear();
  exchangeFailAt_ = 2;  // restoring the caller's mode fails after the copy was issued
  EXPECT_EQ(ncclUnhandledCudaError, LaunchOneRank(Op(ncclDevSum), ncclInt8));
  EXPECT_EQ(1u, g_hipMemcpyAsyncArgs.size());
}

TEST_F(OnerankMicrotest, PreMulSumAlwaysReduces) {
  src_ = dst_;
  EXPECT_EQ(ncclSuccess, LaunchOneRank(Op(ncclDevPreMulSum, 0x3f800000u, true), ncclFloat32));
  EXPECT_TRUE(g_hipMemcpyAsyncArgs.empty());
  ASSERT_EQ(1u, launches_.size());
  const Launch& l = launches_[0];
  EXPECT_EQ((Kernel<FuncPreMulSum, float>()), l.fn);
  EXPECT_EQ(dst_, l.dst);
  EXPECT_EQ(dst_, l.src);
  EXPECT_EQ(nullptr, l.acc);
  EXPECT_EQ(kElts, l.nElts);
  EXPECT_EQ(0x3f800000u, l.scalarArg);
  EXPECT_TRUE(l.scalarArgIsPtr);
  EXPECT_EQ(512u, l.block.x);
  EXPECT_EQ(1u, l.block.y);
  EXPECT_EQ(1u, l.grid.y);
  EXPECT_EQ(0u, l.shmem);
  EXPECT_EQ(stream_, l.stream);
}

TEST_F(OnerankMicrotest, BiasReducesWithEveryOp) {
  int acc = 0;
  EXPECT_EQ(ncclSuccess, LaunchOneRank(Op(ncclDevSum, 7), ncclInt32, &acc));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ((Kernel<FuncSum, int32_t>()), launches_[0].fn);
  EXPECT_EQ(&acc, launches_[0].acc);
  EXPECT_EQ(src_, launches_[0].src);
  EXPECT_EQ(7u, launches_[0].scalarArg);
  EXPECT_FALSE(launches_[0].scalarArgIsPtr);
  EXPECT_TRUE(g_hipMemcpyAsyncArgs.empty());
}

// SumPostDiv divides by nRanks == 1, so it runs as Sum.
TEST_F(OnerankMicrotest, KernelTableCoversEveryOpAndType) {
  struct Case {
    ncclDataType_t type;
    std::vector<const void*> kernels;  // Sum, Prod, MinMax, PreMulSum, SumPostDiv
  };
#define KERNELS(T) {Kernel<FuncSum, T>(), Kernel<FuncProd, T>(), Kernel<FuncMinMax, T>(), \
                    Kernel<FuncPreMulSum, T>(), Kernel<FuncSum, T>()}
  const std::vector<Case> cases = {
      {ncclInt8, KERNELS(int8_t)},
      {ncclUint8, KERNELS(uint8_t)},
      {ncclInt32, KERNELS(int32_t)},
      {ncclUint32, KERNELS(uint32_t)},
      {ncclInt64, KERNELS(int64_t)},
      {ncclUint64, KERNELS(uint64_t)},
      {ncclFloat8e4m3, KERNELS(OneRankFloat8e4m3)},
      {ncclFloat8e5m2, KERNELS(OneRankFloat8e5m2)},
      {ncclFloat16, KERNELS(half)},
      {ncclBfloat16, KERNELS(hip_bfloat16)},
      {ncclFloat32, KERNELS(float)},
      {ncclFloat64, KERNELS(double)},
  };
#undef KERNELS
  const ncclDevRedOp_t ops[] = {ncclDevSum, ncclDevProd, ncclDevMinMax, ncclDevPreMulSum, ncclDevSumPostDiv};
  int acc = 0;
  for (const Case& tc : cases) {
    for (size_t i = 0; i < 5; i++) {
      SCOPED_TRACE(std::to_string(tc.type) + "/" + std::to_string(ops[i]));
      launches_.clear();
      ASSERT_EQ(ncclSuccess, LaunchOneRank(Op(ops[i]), tc.type, &acc));
      ASSERT_EQ(1u, launches_.size());
      EXPECT_EQ(tc.kernels[i], launches_[0].fn);
    }
  }
  // The table maps to distinct instantiations, not one kernel for everything.
  EXPECT_NE((Kernel<FuncSum, float>()), (Kernel<FuncProd, float>()));
  EXPECT_NE((Kernel<FuncSum, float>()), (Kernel<FuncSum, double>()));
}

TEST_F(OnerankMicrotest, UnknownOpOrTypeIsInvalid) {
  int acc = 0;
  EXPECT_EQ(ncclInvalidArgument, LaunchOneRank(Op(ncclNumDevRedOps), ncclFloat32, &acc));
  EXPECT_EQ(ncclInvalidArgument, LaunchOneRank(Op(ncclNumDevRedOps), ncclInt8, &acc));
  EXPECT_EQ(ncclInvalidArgument, LaunchOneRank(Op(ncclDevSum), ncclNumTypes, &acc));
  EXPECT_EQ(ncclInvalidArgument, LaunchOneRank(Op(ncclDevPreMulSum), ncclNumTypes));
  EXPECT_TRUE(launches_.empty());
}

// One block per 16 KiB, at most 32.
TEST_F(OnerankMicrotest, GridGrowsWithTheMessageUpTo32Blocks) {
  int acc = 0;
  const std::vector<std::pair<size_t, unsigned>> cases = {
      {1, 1}, {4096, 1}, {4097, 2}, {32 * 4096, 32}, {32 * 4096 + 1, 32}, {size_t(1) << 30, 32}};
  for (const auto& [nElts, blocks] : cases) {
    launches_.clear();
    ASSERT_EQ(ncclSuccess, LaunchOneRank(Op(ncclDevSum), ncclFloat32, &acc, nullptr, nElts));
    ASSERT_EQ(1u, launches_.size());
    EXPECT_EQ(blocks, launches_[0].grid.x) << nElts;
    EXPECT_EQ(nElts, launches_[0].nElts);
  }
}

// Without the CUDA 12.3 launch attribute the user event is recorded just before the launch.
TEST_F(OnerankMicrotest, CompletionEventIsRecordedBeforeTheLaunch) {
  int acc = 0;
  hipEvent_t event = reinterpret_cast<hipEvent_t>(0xe7);
  EXPECT_EQ(ncclSuccess, LaunchOneRank(Op(ncclDevSum), ncclFloat32, &acc, event));
  EXPECT_EQ((std::vector<std::string>{"record", "launch"}), trace_);
  ASSERT_EQ(1u, eventRecords_.size());
  EXPECT_EQ(event, eventRecords_[0].first);
  EXPECT_EQ(stream_, eventRecords_[0].second);

  trace_.clear();
  eventRecordResult_ = hipErrorInvalidHandle;
  EXPECT_EQ(ncclUnhandledCudaError, LaunchOneRank(Op(ncclDevSum), ncclFloat32, &acc, event));
  EXPECT_EQ(std::vector<std::string>{"record"}, trace_);
}

TEST_F(OnerankMicrotest, NoCompletionEventNoRecord) {
  int acc = 0;
  EXPECT_EQ(ncclSuccess, LaunchOneRank(Op(ncclDevSum), ncclFloat32, &acc));
  EXPECT_TRUE(eventRecords_.empty());
  EXPECT_EQ(std::vector<std::string>{"launch"}, trace_);
}

TEST_F(OnerankMicrotest, LaunchFailureIsAHipError) {
  int acc = 0;
  launchResult_ = hipErrorLaunchFailure;
  EXPECT_EQ(ncclUnhandledCudaError, LaunchOneRank(Op(ncclDevSum), ncclFloat32, &acc));
  EXPECT_EQ(std::vector<std::string>{"launch"}, trace_);
}


// fp8 widen / narrow launchers for the widened fp8 ReduceScatter (collectives.cc). Their argument lists differ from
// oneRankReduce's, so they get their own launch hook.
class OnerankFp8CastMicrotest : public ::testing::Test {
 protected:
  void TearDown() override { ResetHipFakes(); }

  struct CastLaunch {
    const void* fn;
    dim3 grid;
    dim3 block;
    hipStream_t stream;
    std::vector<uint64_t> args;  // every argument is a pointer or a size_t, copied while the launcher's locals live
  };
  std::vector<CastLaunch> launches_;
  hipError_t launchResult_ = hipSuccess;
  size_t nArgs_ = 0;
  size_t floatArg_ = SIZE_MAX;
  hipStream_t stream_ = reinterpret_cast<hipStream_t>(0x5b);
  float floatBuf_[4] = {};
  char fp8Buf_[4] = {};

  ScopedHook<hipError_t(const void*, dim3, dim3, void**, size_t, hipStream_t)> launch_{
      g_hipLaunchKernel, [this](const void* fn, dim3 grid, dim3 block, void** args, size_t, hipStream_t st) {
        std::vector<uint64_t> values;
        for (size_t i = 0; i < nArgs_; i++) {
          // The one float argument (the narrow launchers' divisor) is 4 bytes; keep its bits in the low half.
          uint64_t v = 0;
          if (i == floatArg_) {
            std::memcpy(&v, args[i], sizeof(float));
          } else {
            v = *static_cast<uint64_t*>(args[i]);
          }
          values.push_back(v);
        }
        launches_.push_back({fn, grid, block, st, values});
        return launchResult_;
      }};
};

TEST_F(OnerankFp8CastMicrotest, WidenPicksThePerFormatKernelAndPassesTheLayout) {
  nArgs_ = 5;
  const std::vector<std::pair<ncclDataType_t, const void*>> cases = {
      {ncclFloat8e4m3, reinterpret_cast<const void*>(&fp8WidenKernel<OneRankFloat8e4m3>)},
      {ncclFloat8e5m2, reinterpret_cast<const void*>(&fp8WidenKernel<OneRankFloat8e5m2>)}};
  for (const auto& [type, kernel] : cases) {
    SCOPED_TRACE(type);
    launches_.clear();
    ASSERT_EQ(ncclSuccess, rcclLaunchFp8Widen(floatBuf_, fp8Buf_, /*rowStride=*/1000, /*nRows=*/4, /*chunk=*/300,
                                              type, stream_));
    ASSERT_EQ(1u, launches_.size());
    const CastLaunch& l = launches_[0];
    EXPECT_EQ(kernel, l.fn);
    EXPECT_EQ(stream_, l.stream);
    EXPECT_EQ(512u, l.block.x);
    EXPECT_EQ(3u, l.grid.x);  // 1200 elements, 512 per block
    EXPECT_EQ(reinterpret_cast<uint64_t>(floatBuf_), l.args[0]);
    EXPECT_EQ(reinterpret_cast<uint64_t>(fp8Buf_), l.args[1]);
    EXPECT_EQ(1000u, l.args[2]);  // rowStride
    EXPECT_EQ(300u, l.args[3]);   // chunk
    EXPECT_EQ(1200u, l.args[4]);  // nRows * chunk
  }
  // Each format has its own instantiation.
  EXPECT_NE(cases[0].second, cases[1].second);
}

TEST_F(OnerankFp8CastMicrotest, NarrowPicksThePerFormatKernelAndPassesTheDivisor) {
  nArgs_ = 4;
  floatArg_ = 3;
  const std::vector<std::pair<ncclDataType_t, const void*>> cases = {
      {ncclFloat8e4m3, reinterpret_cast<const void*>(&fp8NarrowKernel<OneRankFloat8e4m3>)},
      {ncclFloat8e5m2, reinterpret_cast<const void*>(&fp8NarrowKernel<OneRankFloat8e5m2>)}};
  for (const auto& [type, kernel] : cases) {
    SCOPED_TRACE(type);
    launches_.clear();
    ASSERT_EQ(ncclSuccess, rcclLaunchFp8Narrow(fp8Buf_, floatBuf_, /*n=*/513, /*divisor=*/7.0f, type, stream_));
    ASSERT_EQ(1u, launches_.size());
    EXPECT_EQ(kernel, launches_[0].fn);
    EXPECT_EQ(2u, launches_[0].grid.x);
    EXPECT_EQ(reinterpret_cast<uint64_t>(fp8Buf_), launches_[0].args[0]);
    EXPECT_EQ(reinterpret_cast<uint64_t>(floatBuf_), launches_[0].args[1]);
    EXPECT_EQ(513u, launches_[0].args[2]);
    float divisor = 0;
    std::memcpy(&divisor, &launches_[0].args[3], sizeof(float));
    EXPECT_EQ(7.0f, divisor);
  }
}

// The grid stops at 4096 blocks; the kernels grid-stride over the rest.
TEST_F(OnerankFp8CastMicrotest, GridIsCappedAt4096Blocks) {
  nArgs_ = 4;
  floatArg_ = 3;
  ASSERT_EQ(ncclSuccess, rcclLaunchFp8Narrow(fp8Buf_, floatBuf_, size_t(1) << 30, 1.0f, ncclFloat8e4m3, stream_));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(4096u, launches_[0].grid.x);
}

TEST_F(OnerankFp8CastMicrotest, EmptyCastsDoNotLaunch) {
  EXPECT_EQ(ncclSuccess, rcclLaunchFp8Widen(floatBuf_, fp8Buf_, 8, 4, 0, ncclFloat8e4m3, stream_));
  EXPECT_EQ(ncclSuccess, rcclLaunchFp8Widen(floatBuf_, fp8Buf_, 8, 0, 8, ncclFloat8e4m3, stream_));
  EXPECT_EQ(ncclSuccess, rcclLaunchFp8Narrow(fp8Buf_, floatBuf_, 0, 1.0f, ncclFloat8e4m3, stream_));
  EXPECT_TRUE(launches_.empty());
}

TEST_F(OnerankFp8CastMicrotest, NonFp8TypeIsInvalid) {
  EXPECT_EQ(ncclInvalidArgument, rcclLaunchFp8Widen(floatBuf_, fp8Buf_, 8, 4, 8, ncclFloat32, stream_));
  EXPECT_EQ(ncclInvalidArgument, rcclLaunchFp8Narrow(fp8Buf_, floatBuf_, 8, 1.0f, ncclFloat16, stream_));
  EXPECT_TRUE(launches_.empty());
}

// Two-level path, stage 2: dst[i] = sum over the nSlices fp8 slices of n elements each.
TEST_F(OnerankFp8CastMicrotest, SumSlicesPicksThePerFormatKernelAndPassesTheLayout) {
  nArgs_ = 4;
  const std::vector<std::pair<ncclDataType_t, const void*>> cases = {
      {ncclFloat8e4m3, reinterpret_cast<const void*>(&fp8SumSlicesKernel<OneRankFloat8e4m3>)},
      {ncclFloat8e5m2, reinterpret_cast<const void*>(&fp8SumSlicesKernel<OneRankFloat8e5m2>)}};
  for (const auto& [type, kernel] : cases) {
    SCOPED_TRACE(type);
    launches_.clear();
    ASSERT_EQ(ncclSuccess, rcclLaunchFp8SumSlices(floatBuf_, fp8Buf_, /*nSlices=*/8, /*n=*/1025, type, stream_));
    ASSERT_EQ(1u, launches_.size());
    const CastLaunch& l = launches_[0];
    EXPECT_EQ(kernel, l.fn);
    EXPECT_EQ(stream_, l.stream);
    EXPECT_EQ(512u, l.block.x);
    EXPECT_EQ(3u, l.grid.x);  // one thread per output element: 1025 of them
    EXPECT_EQ(reinterpret_cast<uint64_t>(floatBuf_), l.args[0]);
    EXPECT_EQ(reinterpret_cast<uint64_t>(fp8Buf_), l.args[1]);
    EXPECT_EQ(8u, l.args[2]);
    EXPECT_EQ(1025u, l.args[3]);
  }
  EXPECT_NE(cases[0].second, cases[1].second);
}

// Two-level path, stage 4: sum nSlices float slices (slice `self` from selfSrc), divide, narrow.
TEST_F(OnerankFp8CastMicrotest, SumNarrowPicksThePerFormatKernelAndPassesTheDivisor) {
  nArgs_ = 7;
  floatArg_ = 6;
  const float* self = floatBuf_ + 2;
  const std::vector<std::pair<ncclDataType_t, const void*>> cases = {
      {ncclFloat8e4m3, reinterpret_cast<const void*>(&fp8SumNarrowKernel<OneRankFloat8e4m3>)},
      {ncclFloat8e5m2, reinterpret_cast<const void*>(&fp8SumNarrowKernel<OneRankFloat8e5m2>)}};
  for (const auto& [type, kernel] : cases) {
    SCOPED_TRACE(type);
    launches_.clear();
    ASSERT_EQ(ncclSuccess, rcclLaunchFp8SumNarrow(fp8Buf_, floatBuf_, self, /*self=*/1, /*nSlices=*/4, /*n=*/513,
                                                  /*divisor=*/24.0f, type, stream_));
    ASSERT_EQ(1u, launches_.size());
    const CastLaunch& l = launches_[0];
    EXPECT_EQ(kernel, l.fn);
    EXPECT_EQ(2u, l.grid.x);
    EXPECT_EQ(reinterpret_cast<uint64_t>(fp8Buf_), l.args[0]);
    EXPECT_EQ(reinterpret_cast<uint64_t>(floatBuf_), l.args[1]);
    EXPECT_EQ(reinterpret_cast<uint64_t>(self), l.args[2]);
    EXPECT_EQ(1u, l.args[3]);
    EXPECT_EQ(4u, l.args[4]);
    EXPECT_EQ(513u, l.args[5]);
    float divisor = 0;
    std::memcpy(&divisor, &l.args[6], sizeof(float));
    EXPECT_EQ(24.0f, divisor);
  }
  EXPECT_NE(cases[0].second, cases[1].second);
}

TEST_F(OnerankFp8CastMicrotest, EmptyTwoLevelStepsDoNotLaunch) {
  EXPECT_EQ(ncclSuccess, rcclLaunchFp8SumSlices(floatBuf_, fp8Buf_, 8, 0, ncclFloat8e4m3, stream_));
  EXPECT_EQ(ncclSuccess, rcclLaunchFp8SumNarrow(fp8Buf_, floatBuf_, floatBuf_, 0, 2, 0, 1.0f, ncclFloat8e5m2, stream_));
  EXPECT_TRUE(launches_.empty());
}

TEST_F(OnerankFp8CastMicrotest, TwoLevelStepsRejectNonFp8Types) {
  EXPECT_EQ(ncclInvalidArgument, rcclLaunchFp8SumSlices(floatBuf_, fp8Buf_, 8, 4, ncclBfloat16, stream_));
  EXPECT_EQ(ncclInvalidArgument,
            rcclLaunchFp8SumNarrow(fp8Buf_, floatBuf_, floatBuf_, 0, 2, 4, 1.0f, ncclFloat32, stream_));
  EXPECT_TRUE(launches_.empty());
}

TEST_F(OnerankFp8CastMicrotest, LaunchFailureIsAHipError) {
  nArgs_ = 4;
  launchResult_ = hipErrorLaunchFailure;
  floatArg_ = 3;
  EXPECT_EQ(ncclUnhandledCudaError, rcclLaunchFp8Narrow(fp8Buf_, floatBuf_, 8, 1.0f, ncclFloat8e4m3, stream_));
  nArgs_ = 5;
  floatArg_ = SIZE_MAX;
  EXPECT_EQ(ncclUnhandledCudaError, rcclLaunchFp8Widen(floatBuf_, fp8Buf_, 8, 4, 8, ncclFloat8e4m3, stream_));
  nArgs_ = 4;
  EXPECT_EQ(ncclUnhandledCudaError, rcclLaunchFp8SumSlices(floatBuf_, fp8Buf_, 2, 4, ncclFloat8e4m3, stream_));
  nArgs_ = 7;
  floatArg_ = 6;
  EXPECT_EQ(ncclUnhandledCudaError,
            rcclLaunchFp8SumNarrow(fp8Buf_, floatBuf_, floatBuf_, 0, 2, 4, 1.0f, ncclFloat8e4m3, stream_));
}

}  // namespace
