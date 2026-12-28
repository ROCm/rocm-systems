/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only microtests for src/rma/rma_proxy_launch.cc.
 *************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "ScopedHook.h"
#include "fakes/hip_fakes.h"

#include "nccl.h"
#include "comm.h"
#include "dev_runtime_internal.h"
#include "gdrwrap.h"
#include "rma/rma_proxy.h"

// Persistent descriptors own two CPU-accessible sequence words. The production
// helper is file-static and version-gated, so route only this included unit's
// calls through a deterministic allocator. The tests can then drive allocation
// failures and observe cleanup without a GPU or driver VMM.
struct RmaProxyCpuAllocCall {
  size_t count;
  void* host;
  void* device;
  void* gdrHandle;
};
struct RmaProxyCpuFreeCall {
  void* host;
  void* gdrHandle;
};
static int g_rmaProxyCpuAllocFailAt = -1;
static int g_rmaProxyCpuAllocErrorAfterAllocAt = -1;
static int g_rmaProxyCpuAllocCallIndex = 0;
static bool g_rmaProxyCpuAllocUseGdrHandle = true;
static std::vector<RmaProxyCpuAllocCall> g_rmaProxyCpuAllocCalls;
static std::vector<RmaProxyCpuFreeCall> g_rmaProxyCpuFreeCalls;

static void ResetRmaProxyCpuAllocFake() {
  g_rmaProxyCpuAllocFailAt = -1;
  g_rmaProxyCpuAllocErrorAfterAllocAt = -1;
  g_rmaProxyCpuAllocCallIndex = 0;
  g_rmaProxyCpuAllocUseGdrHandle = true;
  g_rmaProxyCpuAllocCalls.clear();
  g_rmaProxyCpuFreeCalls.clear();
}

template <typename T>
static ncclResult_t RmaProxyAllocMemCPUAccessible(T** ptr, T** devPtr, size_t nelem,
                                                  int, void** gdrHandle,
                                                  struct ncclMemManager*, bool = false) {
  int call = g_rmaProxyCpuAllocCallIndex++;
  if (call == g_rmaProxyCpuAllocFailAt) return ncclSystemError;
  *ptr = static_cast<T*>(std::calloc(nelem, sizeof(T)));
  if (*ptr == nullptr && nelem != 0) return ncclSystemError;
  *devPtr = *ptr;
  *gdrHandle = g_rmaProxyCpuAllocUseGdrHandle
                   ? reinterpret_cast<void*>(0xA000 + call * 0x10)
                   : nullptr;
  g_rmaProxyCpuAllocCalls.push_back({nelem, *ptr, *devPtr, *gdrHandle});
  if (call == g_rmaProxyCpuAllocErrorAfterAllocAt) return ncclSystemError;
  return ncclSuccess;
}

template <typename T>
static ncclResult_t RmaProxyFreeMemCPUAccessible(T* ptr, void* gdrHandle,
                                                 struct ncclMemManager*) {
  g_rmaProxyCpuFreeCalls.push_back({ptr, gdrHandle});
  std::free(ptr);
  return ncclSuccess;
}

struct RmaProxyCallocCall {
  size_t count;
  void* allocation;
};
static int g_rmaProxyCallocFailAt = -1;
static int g_rmaProxyCallocCallIndex = 0;
static int g_rmaProxyFreeCallCount = 0;
static std::vector<RmaProxyCallocCall> g_rmaProxyCallocCalls;
static std::vector<void*> g_rmaProxyFreeCalls;
static std::function<void(void*)> g_rmaProxyFreeObserver;

static void ResetRmaProxyHeapFake() {
  g_rmaProxyCallocFailAt = -1;
  g_rmaProxyCallocCallIndex = 0;
  g_rmaProxyFreeCallCount = 0;
  g_rmaProxyCallocCalls.clear();
  g_rmaProxyFreeCalls.clear();
  g_rmaProxyFreeObserver = nullptr;
}

template <typename T>
static ncclResult_t RmaProxyCalloc(const char* file, int line, const char* fn,
                                   T** ptr, size_t nelem) {
  int call = g_rmaProxyCallocCallIndex++;
  if (call == g_rmaProxyCallocFailAt) return ncclSystemError;
  ncclResult_t result = ncclCallocDebug(ptr, nelem, file, line, fn, true);
  if (result == ncclSuccess) g_rmaProxyCallocCalls.push_back({nelem, *ptr});
  return result;
}

static void RmaProxyFree(void* ptr) {
  g_rmaProxyFreeCallCount++;
  if (ptr != nullptr) {
    if (g_rmaProxyFreeObserver) g_rmaProxyFreeObserver(ptr);
    g_rmaProxyFreeCalls.push_back(ptr);
  }
  std::free(ptr);
}

// Let queue tests advance a consumer only after the UUT has observed the
// corresponding full state. The default preserves the production atomic load.
static std::function<void(const uint32_t*, uint32_t)> g_rmaProxyAtomicLoad32Hook;

static uint32_t RmaProxyAtomicLoad32(const uint32_t* ptr,
                                     std::memory_order order) {
  uint32_t value = __atomic_load_n(ptr, NCCL_CONVERT_ORDER(order));
  if (g_rmaProxyAtomicLoad32Hook) g_rmaProxyAtomicLoad32Hook(ptr, value);
  return value;
}

// rma_proxy.cc is not linked here, and fakes/rma_fakes.cc fakes this unit itself. These tests build one rail
// spanning every rank, for which the real world-to-rail-peer mapping is the identity.
ncclResult_t ncclRmaProxyWorldToPeer(const struct ncclRmaProxyCtx*, int worldRank, int* peer) {
  *peer = worldRank;
  return ncclSuccess;
}

#define allocMemCPUAccessible RmaProxyAllocMemCPUAccessible
#define freeMemCPUAccessible RmaProxyFreeMemCPUAccessible
#undef ncclCalloc
#define ncclCalloc(...) RmaProxyCalloc(__FILE__, __LINE__, __func__, __VA_ARGS__)
#define free(ptr) RmaProxyFree(ptr)
#undef COMPILER_ATOMIC_LOAD_32
#define COMPILER_ATOMIC_LOAD_32(ptr, order) RmaProxyAtomicLoad32((ptr), (order))
#include RMA_PROXY_LAUNCH_CC_PATH
#undef COMPILER_ATOMIC_LOAD_32
#undef free
#undef ncclCalloc
#undef freeMemCPUAccessible
#undef allocMemCPUAccessible

namespace {

constexpr unsigned int kDefaultWriteValueFlags = 0;

void ExpectWriteValue(const hipStreamBatchMemOpParams& param, size_t index,
                      hipDeviceptr_t expectedAddress, uint64_t expectedValue,
                      unsigned int expectedFlags = kDefaultWriteValueFlags) {
  SCOPED_TRACE(::testing::Message() << "stream memop[" << index << "]");
  ASSERT_EQ(hipStreamMemOpWriteValue64, param.operation);
  EXPECT_EQ(expectedAddress, param.writeValue.address);
  EXPECT_EQ(expectedValue, param.writeValue.value64);
  EXPECT_EQ(expectedFlags, param.writeValue.flags);
}

void ExpectWaitValue(const hipStreamBatchMemOpParams& param, size_t index,
                     hipDeviceptr_t expectedAddress, uint64_t expectedValue,
                     unsigned int expectedFlags = hipStreamWaitValueGte) {
  SCOPED_TRACE(::testing::Message() << "stream memop[" << index << "]");
  ASSERT_EQ(hipStreamMemOpWaitValue64, param.operation);
  EXPECT_EQ(expectedAddress, param.waitValue.address);
  EXPECT_EQ(expectedValue, param.waitValue.value64);
  EXPECT_EQ(expectedFlags, param.waitValue.flags);
}

// ---------------------------------------------------------------------------
// RCCL's HIP batch-memory-operation wrapper.
// ---------------------------------------------------------------------------

class RmaProxyBatchMemOpTest : public ::testing::Test {
protected:
  void SetUp() override { ResetHipFakes(); }
  void TearDown() override { ResetHipFakes(); }
};

class NoStreamMemOpCalls {
public:
  explicit NoStreamMemOpCalls(const char* message)
      : message_(message),
        batch_(g_hipStreamBatchMemOp,
               [this](hipStream_t, unsigned int, hipStreamBatchMemOpParams*,
                      unsigned int) {
                 ADD_FAILURE() << message_;
                 return hipErrorInvalidValue;
               }),
        write_(g_hipStreamWriteValue64,
               [this](hipStream_t, void*, uint64_t, unsigned int) {
                 ADD_FAILURE() << message_;
                 return hipErrorInvalidValue;
               }),
        wait_(g_hipStreamWaitValue64,
              [this](hipStream_t, void*, uint64_t, unsigned int, uint64_t) {
                ADD_FAILURE() << message_;
                return hipErrorInvalidValue;
              }) {}

  int calls() const { return batch_.calls + write_.calls + wait_.calls; }

private:
  const char* message_;
  ScopedHook<hipError_t(hipStream_t, unsigned int,
                        hipStreamBatchMemOpParams*, unsigned int)> batch_;
  ScopedHook<hipError_t(hipStream_t, void*, uint64_t, unsigned int)> write_;
  ScopedHook<hipError_t(hipStream_t, void*, uint64_t, unsigned int,
                        uint64_t)> wait_;
};

class FullQueueConsumerAdvance {
public:
  FullQueueConsumerAdvance(uint32_t* consumer, uint32_t blockedValue,
                           uint32_t advancedValue)
      : consumer_(consumer),
        blockedValue_(blockedValue),
        advancedValue_(advancedValue),
        load_(g_rmaProxyAtomicLoad32Hook,
              [this](const uint32_t* ptr, uint32_t value) {
                if (ptr != consumer_ || value != blockedValue_) return;
                fullReads_++;
                __atomic_store_n(consumer_, advancedValue_, __ATOMIC_RELEASE);
                {
                  std::lock_guard<std::mutex> lock(mutex_);
                  advanced_ = true;
                }
                condition_.notify_one();
              }),
        watchdog_([this] {
          std::unique_lock<std::mutex> lock(mutex_);
          if (!condition_.wait_for(lock, std::chrono::seconds(2),
                                   [this] { return advanced_; })) {
            timedOut_ = true;
            __atomic_store_n(consumer_, advancedValue_, __ATOMIC_RELEASE);
          }
        }) {}

  ~FullQueueConsumerAdvance() {
    if (!watchdog_.joinable()) return;
    __atomic_store_n(consumer_, advancedValue_, __ATOMIC_RELEASE);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      advanced_ = true;
    }
    condition_.notify_one();
    watchdog_.join();
  }

  void Wait() {
    if (watchdog_.joinable()) watchdog_.join();
  }
  int fullReads() const { return fullReads_; }
  bool timedOut() const { return timedOut_; }

private:
  uint32_t* consumer_;
  uint32_t blockedValue_;
  uint32_t advancedValue_;
  std::mutex mutex_;
  std::condition_variable condition_;
  bool advanced_ = false;
  bool timedOut_ = false;
  int fullReads_ = 0;
  ScopedHook<void(const uint32_t*, uint32_t)> load_;
  std::thread watchdog_;
};

#if HIP_VERSION >= 71360850
TEST_F(RmaProxyBatchMemOpTest, MoreThanTheHipLimit_IsSubmittedInContiguousChunks) {
  struct Call {
    hipStream_t stream;
    unsigned int count;
    hipStreamBatchMemOpParams* params;
    unsigned int flags;
  };
  std::vector<Call> calls;
  std::vector<hipStreamBatchMemOpParams> params(600);
  hipStream_t stream = reinterpret_cast<hipStream_t>(0x1234);
  ScopedHook batch(g_hipStreamBatchMemOp,
                   [&](hipStream_t gotStream, unsigned int count,
                       hipStreamBatchMemOpParams* gotParams, unsigned int flags) {
                     calls.push_back({gotStream, count, gotParams, flags});
                     return hipSuccess;
                   });

  ASSERT_EQ(ncclSuccess,
            ncclCuStreamBatchMemOp(stream, params.size(), params.data()));

  ASSERT_EQ(3u, calls.size());
  EXPECT_EQ(3, batch.calls);
  EXPECT_EQ(stream, calls[0].stream);
  EXPECT_EQ(255u, calls[0].count);
  EXPECT_EQ(params.data(), calls[0].params);
  EXPECT_EQ(0u, calls[0].flags);
  EXPECT_EQ(255u, calls[1].count);
  EXPECT_EQ(params.data() + 255, calls[1].params);
  EXPECT_EQ(90u, calls[2].count);
  EXPECT_EQ(params.data() + 510, calls[2].params);
}

TEST_F(RmaProxyBatchMemOpTest, HipFailure_StopsBeforeSubmittingLaterChunks) {
  std::vector<hipStreamBatchMemOpParams*> submitted;
  std::vector<hipStreamBatchMemOpParams> params(600);
  ScopedHook batch(g_hipStreamBatchMemOp,
                   [&](hipStream_t, unsigned int, hipStreamBatchMemOpParams* gotParams,
                       unsigned int) {
                     submitted.push_back(gotParams);
                     return submitted.size() == 2 ? hipErrorInvalidValue : hipSuccess;
                   });

  EXPECT_EQ(ncclUnhandledCudaError,
            ncclCuStreamBatchMemOp(nullptr, params.size(), params.data()));
  ASSERT_EQ(2u, submitted.size());
  EXPECT_EQ(2, batch.calls);
  EXPECT_EQ(params.data(), submitted[0]);
  EXPECT_EQ(params.data() + 255, submitted[1]);
}
#else
enum class RmaProxyFallbackOp { Write, Wait };

struct RmaProxyFallbackCall {
  RmaProxyFallbackOp op;
  hipStream_t stream;
  void* address;
  uint64_t value;
  unsigned int flags;
  uint64_t mask;
};

TEST_F(RmaProxyBatchMemOpTest, Fallback_SubmitsMixedOperationsInOrder) {
  uint64_t first = 0;
  uint64_t waited = 0;
  uint64_t last = 0;
  hipStream_t stream = reinterpret_cast<hipStream_t>(0x1234);
  std::array<hipStreamBatchMemOpParams, 3> params{};
  params[0].writeValue.operation = hipStreamMemOpWriteValue64;
  params[0].writeValue.address = reinterpret_cast<hipDeviceptr_t>(&first);
  params[0].writeValue.value64 = 17;
  params[0].writeValue.flags = 3;
  params[1].waitValue.operation = hipStreamMemOpWaitValue64;
  params[1].waitValue.address = reinterpret_cast<hipDeviceptr_t>(&waited);
  params[1].waitValue.value64 = 23;
  params[1].waitValue.flags = 5;
  params[2].writeValue.operation = hipStreamMemOpWriteValue64;
  params[2].writeValue.address = reinterpret_cast<hipDeviceptr_t>(&last);
  params[2].writeValue.value64 = 29;
  params[2].writeValue.flags = 7;
  std::vector<RmaProxyFallbackCall> calls;
  ScopedHook write(
      g_hipStreamWriteValue64,
      [&](hipStream_t gotStream, void* address, uint64_t value,
          unsigned int flags) {
        calls.push_back(
            {RmaProxyFallbackOp::Write, gotStream, address, value, flags, 0});
        return hipSuccess;
      });
  ScopedHook wait(
      g_hipStreamWaitValue64,
      [&](hipStream_t gotStream, void* address, uint64_t value,
          unsigned int flags, uint64_t mask) {
        calls.push_back(
            {RmaProxyFallbackOp::Wait, gotStream, address, value, flags, mask});
        return hipSuccess;
      });

  ASSERT_EQ(ncclSuccess,
            ncclCuStreamBatchMemOp(stream, params.size(), params.data()));

  ASSERT_EQ(3u, calls.size());
  EXPECT_EQ(2, write.calls);
  EXPECT_EQ(1, wait.calls);
  EXPECT_EQ(RmaProxyFallbackOp::Write, calls[0].op);
  EXPECT_EQ(stream, calls[0].stream);
  EXPECT_EQ(static_cast<void*>(&first), calls[0].address);
  EXPECT_EQ(17u, calls[0].value);
  EXPECT_EQ(3u, calls[0].flags);
  EXPECT_EQ(RmaProxyFallbackOp::Wait, calls[1].op);
  EXPECT_EQ(stream, calls[1].stream);
  EXPECT_EQ(static_cast<void*>(&waited), calls[1].address);
  EXPECT_EQ(23u, calls[1].value);
  EXPECT_EQ(5u, calls[1].flags);
  EXPECT_EQ(UINT64_MAX, calls[1].mask);
  EXPECT_EQ(RmaProxyFallbackOp::Write, calls[2].op);
  EXPECT_EQ(stream, calls[2].stream);
  EXPECT_EQ(static_cast<void*>(&last), calls[2].address);
  EXPECT_EQ(29u, calls[2].value);
  EXPECT_EQ(7u, calls[2].flags);
}

TEST_F(RmaProxyBatchMemOpTest, Fallback_FailureStopsBeforeLaterOperations) {
  std::array<hipStreamBatchMemOpParams, 3> params{};
  params[0].writeValue.operation = hipStreamMemOpWriteValue64;
  params[1].waitValue.operation = hipStreamMemOpWaitValue64;
  params[2].writeValue.operation = hipStreamMemOpWriteValue64;
  std::vector<RmaProxyFallbackOp> submitted;
  ScopedHook write(
      g_hipStreamWriteValue64,
      [&](hipStream_t, void*, uint64_t, unsigned int) {
        submitted.push_back(RmaProxyFallbackOp::Write);
        return hipSuccess;
      });
  ScopedHook wait(
      g_hipStreamWaitValue64,
      [&](hipStream_t, void*, uint64_t, unsigned int, uint64_t) {
        submitted.push_back(RmaProxyFallbackOp::Wait);
        return hipErrorInvalidValue;
      });

  EXPECT_EQ(ncclUnhandledCudaError,
            ncclCuStreamBatchMemOp(nullptr, params.size(), params.data()));
  ASSERT_EQ(2u, submitted.size());
  EXPECT_EQ(RmaProxyFallbackOp::Write, submitted[0]);
  EXPECT_EQ(RmaProxyFallbackOp::Wait, submitted[1]);
  EXPECT_EQ(1, write.calls);
  EXPECT_EQ(1, wait.calls);
}
#endif

TEST_F(RmaProxyBatchMemOpTest, ZeroOperations_DoesNotCallHip) {
  NoStreamMemOpCalls noCalls("zero operations must not reach HIP");

  EXPECT_EQ(ncclSuccess, ncclCuStreamBatchMemOp(nullptr, 0, nullptr));
  EXPECT_EQ(0, noCalls.calls());
}

// ---------------------------------------------------------------------------
// Descriptor construction and ownership.
// ---------------------------------------------------------------------------

class RmaProxyDescriptorTest : public ::testing::Test {
protected:
  static constexpr int kNRanks = 7;
  static constexpr int kRank = 4;
  static constexpr int kPeer = 3;
  static constexpr int kContext = 2;

  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclKernelPlan> plan_;
  std::unique_ptr<ncclRmaProxyCtx> ctx_;
  ncclDevrWindow srcWin_{};
  ncclDevrWindow dstWin_{};
  std::vector<uint64_t> opSeqs_;
  std::vector<uint64_t> readySeqs_;
  std::vector<uint64_t> readySeqsDev_;
  std::vector<uint64_t> doneSeqs_;
  std::vector<uint64_t> doneSeqsDev_;

  struct WaitArrays {
    int* allocatedPeers;
    int* allocatedSignals;
    int* allocatedSignalIdxs;
    int* peers;
    int* signals;
    int* signalIdxs;
  };

  void SetUp() override {
    ResetRmaProxyCpuAllocFake();
    ResetRmaProxyHeapFake();
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = kNRanks;
    comm_->rank = kRank;
    plan_ = std::make_unique<ncclKernelPlan>();

    opSeqs_.assign(kNRanks, 0);
    readySeqs_.assign(kNRanks, 0);
    readySeqsDev_.assign(kNRanks, 0);
    doneSeqs_.assign(kNRanks, 0);
    doneSeqsDev_.assign(kNRanks, 0);

    ctx_ = std::make_unique<ncclRmaProxyCtx>();
    ctx_->comm = comm_.get();
    ctx_->collCommIdx = kContext;
    ctx_->opSeqs = opSeqs_.data();
    ctx_->readySeqs = readySeqs_.data();
    ctx_->readySeqsDev = readySeqsDev_.data();
    ctx_->readySeqsGdrHandle = reinterpret_cast<void*>(0x1110);
    ctx_->doneSeqs = doneSeqs_.data();
    ctx_->doneSeqsDev = doneSeqsDev_.data();
    ctx_->doneSeqsGdrHandle = reinterpret_cast<void*>(0x2220);
    ctx_->signalsMhandle = reinterpret_cast<void*>(0x3330);
    ctx_->cpuAccessSignalsMhandle = reinterpret_cast<void*>(0x4440);

    // A non-symmetric window stores one host MR handle per physical RMA
    // connection directly on the window. Using context 2 distinguishes the
    // selected handle from the surrounding entries.
    srcWin_.rmaHostWins[kContext] = reinterpret_cast<void*>(0x5550);
    dstWin_.rmaHostWins[kContext] = reinterpret_cast<void*>(0x6660);
  }

  ncclResult_t BuildPutDesc(ncclRmaProxyDesc* desc) {
    return ncclRmaProxyPutBuildDesc(comm_.get(), ctx_.get(), plan_.get(),
                                    &srcWin_, 7, &dstWin_, 13, 512, kPeer,
                                    kContext, 1, NCCL_SIGNAL, desc);
  }

  WaitArrays AllocateWaitArrays(size_t count) {
    WaitArrays arrays{};
    arrays.allocatedPeers = static_cast<int*>(std::calloc(count, sizeof(int)));
    arrays.allocatedSignals = static_cast<int*>(std::calloc(count, sizeof(int)));
    arrays.allocatedSignalIdxs = static_cast<int*>(std::calloc(count, sizeof(int)));
    arrays.peers = arrays.allocatedPeers;
    arrays.signals = arrays.allocatedSignals;
    arrays.signalIdxs = arrays.allocatedSignalIdxs;
    return arrays;
  }

  ncclResult_t BuildWaitDesc(int count, WaitArrays* arrays,
                             ncclRmaProxyDesc* desc) {
    return ncclRmaProxyWaitBuildDesc(comm_.get(), ctx_.get(), plan_.get(), count,
                                     &arrays->peers, &arrays->signals,
                                     &arrays->signalIdxs, desc);
  }

  void ExpectHeapFreedExactlyOnce(void* allocation) {
    EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(),
                            g_rmaProxyFreeCalls.end(), allocation));
  }

  void ExpectPersistentSequenceStorage(const ncclRmaProxyDesc* desc) {
    ASSERT_EQ(2u, g_rmaProxyCpuAllocCalls.size());
    EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].host, desc->readySeq);
    EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].device, desc->readySeqDev);
    EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].gdrHandle,
              desc->readySeqGdrHandle);
    EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].host, desc->doneSeq);
    EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].device, desc->doneSeqDev);
    EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].gdrHandle,
              desc->doneSeqGdrHandle);
  }
};

TEST_F(RmaProxyDescriptorTest, PutDesc_PersistentOwnsDedicatedSequencesUntilDestroyed) {
  plan_->persistent = true;
  g_rmaProxyCpuAllocUseGdrHandle = false;
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);

  ASSERT_EQ(ncclSuccess, BuildPutDesc(desc));

  ASSERT_EQ(2u, g_rmaProxyCpuAllocCalls.size());
  ExpectPersistentSequenceStorage(desc);
  EXPECT_EQ(1u, g_rmaProxyCpuAllocCalls[0].count);
  EXPECT_EQ(1u, g_rmaProxyCpuAllocCalls[1].count);
  EXPECT_EQ(1u, desc->opSeq);
  EXPECT_EQ(plan_.get(), desc->persistPlan);

  ASSERT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  EXPECT_EQ(nullptr, desc);
  ASSERT_EQ(2u, g_rmaProxyCpuFreeCalls.size());
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].host, g_rmaProxyCpuFreeCalls[0].host);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].host, g_rmaProxyCpuFreeCalls[1].host);
}

TEST_F(RmaProxyDescriptorTest, PutDesc_SecondSequenceAllocationFailsAndReleasesTheFirst) {
  plan_->persistent = true;
  g_rmaProxyCpuAllocFailAt = 1;
  ncclRmaProxyDesc desc{};

  EXPECT_EQ(ncclSystemError, BuildPutDesc(&desc));

  EXPECT_EQ(2, g_rmaProxyCpuAllocCallIndex);
  ASSERT_EQ(1u, g_rmaProxyCpuAllocCalls.size());
  ASSERT_EQ(1u, g_rmaProxyCpuFreeCalls.size());
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].host, g_rmaProxyCpuFreeCalls[0].host);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].gdrHandle,
            g_rmaProxyCpuFreeCalls[0].gdrHandle);
  EXPECT_EQ(nullptr, desc.readySeq);
  EXPECT_EQ(nullptr, desc.readySeqDev);
  EXPECT_EQ(nullptr, desc.readySeqGdrHandle);
}

TEST_F(RmaProxyDescriptorTest, PutDesc_FailedSecondAllocationWithMemoryReleasesBothSequences) {
  plan_->persistent = true;
  g_rmaProxyCpuAllocErrorAfterAllocAt = 1;
  ncclRmaProxyDesc desc{};

  EXPECT_EQ(ncclSystemError, BuildPutDesc(&desc));

  ASSERT_EQ(2u, g_rmaProxyCpuAllocCalls.size());
  ASSERT_EQ(2u, g_rmaProxyCpuFreeCalls.size());
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].host, g_rmaProxyCpuFreeCalls[0].host);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].host, g_rmaProxyCpuFreeCalls[1].host);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].gdrHandle,
            g_rmaProxyCpuFreeCalls[0].gdrHandle);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].gdrHandle,
            g_rmaProxyCpuFreeCalls[1].gdrHandle);
  EXPECT_EQ(nullptr, desc.readySeq);
  EXPECT_EQ(nullptr, desc.readySeqDev);
  EXPECT_EQ(nullptr, desc.readySeqGdrHandle);
  EXPECT_EQ(nullptr, desc.doneSeq);
  EXPECT_EQ(nullptr, desc.doneSeqDev);
  EXPECT_EQ(nullptr, desc.doneSeqGdrHandle);
}

TEST_F(RmaProxyDescriptorTest, PutGroupDesc_PersistentOwnsTheOpsAndDedicatedSequences) {
  plan_->persistent = true;
  auto* ops = static_cast<ncclRmaPutSignalOp*>(std::calloc(2, sizeof(ncclRmaPutSignalOp)));
  ASSERT_NE(nullptr, ops);
  ncclRmaPutSignalOp* submittedOps = ops;
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);
  ncclRmaProxyDesc* allocatedDesc = desc;

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutGroupBuildDesc(comm_.get(), ctx_.get(), plan_.get(),
                                          2, &submittedOps, kContext, desc));

  EXPECT_EQ(nullptr, submittedOps);
  EXPECT_EQ(ops, desc->putSignalGroup.ops);
  EXPECT_EQ(2, desc->putSignalGroup.nOps);
  EXPECT_EQ(1u, desc->opSeq);
  EXPECT_EQ(plan_.get(), desc->persistPlan);
  ASSERT_EQ(2u, g_rmaProxyCpuAllocCalls.size());
  ExpectPersistentSequenceStorage(desc);

  EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  EXPECT_EQ(nullptr, desc);
  ASSERT_EQ(2u, g_rmaProxyCpuFreeCalls.size());
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].host, g_rmaProxyCpuFreeCalls[0].host);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].host, g_rmaProxyCpuFreeCalls[1].host);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[0].gdrHandle,
            g_rmaProxyCpuFreeCalls[0].gdrHandle);
  EXPECT_EQ(g_rmaProxyCpuAllocCalls[1].gdrHandle,
            g_rmaProxyCpuFreeCalls[1].gdrHandle);
  ASSERT_EQ(2u, g_rmaProxyFreeCalls.size());
  ExpectHeapFreedExactlyOnce(ops);
  ExpectHeapFreedExactlyOnce(allocatedDesc);
}

TEST_F(RmaProxyDescriptorTest, PutGroupDesc_AllocationFailureLeavesOwnedOpsForDescriptorCleanup) {
  plan_->persistent = true;
  g_rmaProxyCpuAllocErrorAfterAllocAt = 1;
  auto* ops = static_cast<ncclRmaPutSignalOp*>(std::calloc(2, sizeof(ncclRmaPutSignalOp)));
  ASSERT_NE(nullptr, ops);
  ncclRmaPutSignalOp* submittedOps = ops;
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);
  ncclRmaProxyDesc* allocatedDesc = desc;

  EXPECT_EQ(ncclSystemError,
            ncclRmaProxyPutGroupBuildDesc(comm_.get(), ctx_.get(), plan_.get(),
                                          2, &submittedOps, kContext, desc));
  EXPECT_EQ(nullptr, submittedOps);
  EXPECT_EQ(ops, desc->putSignalGroup.ops);
  ASSERT_EQ(2u, g_rmaProxyCpuFreeCalls.size());

  EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  EXPECT_EQ(nullptr, desc);
  ASSERT_EQ(2u, g_rmaProxyFreeCalls.size());
  ExpectHeapFreedExactlyOnce(ops);
  ExpectHeapFreedExactlyOnce(allocatedDesc);
}

TEST_F(RmaProxyDescriptorTest, WaitDesc_PersistentWithoutGdrRequestsAFlush) {
  plan_->persistent = true;
  WaitArrays arrays = AllocateWaitArrays(1);
  ASSERT_NE(nullptr, arrays.allocatedPeers);
  ASSERT_NE(nullptr, arrays.allocatedSignals);
  ASSERT_NE(nullptr, arrays.allocatedSignalIdxs);
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);
  ncclRmaProxyDesc* allocatedDesc = desc;

  ASSERT_EQ(ncclSuccess, BuildWaitDesc(1, &arrays, desc));

  EXPECT_EQ(nullptr, arrays.peers);
  EXPECT_EQ(nullptr, arrays.signals);
  EXPECT_EQ(nullptr, arrays.signalIdxs);
  EXPECT_TRUE(desc->waitSignal.needFlush);
  EXPECT_EQ(1u, desc->opSeq);
  EXPECT_EQ(plan_.get(), desc->persistPlan);
  ASSERT_EQ(2u, g_rmaProxyCpuAllocCalls.size());
  ExpectPersistentSequenceStorage(desc);

  EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  EXPECT_EQ(nullptr, desc);
  EXPECT_EQ(2u, g_rmaProxyCpuFreeCalls.size());
  ASSERT_EQ(4u, g_rmaProxyFreeCalls.size());
  ExpectHeapFreedExactlyOnce(arrays.allocatedPeers);
  ExpectHeapFreedExactlyOnce(arrays.allocatedSignals);
  ExpectHeapFreedExactlyOnce(arrays.allocatedSignalIdxs);
  ExpectHeapFreedExactlyOnce(allocatedDesc);
}

TEST_F(RmaProxyDescriptorTest, WaitDesc_PersistentWithGdrDoesNotRequestAFlush) {
  plan_->persistent = true;
  ctx_->cpuAccessSignalsGdrHandle = reinterpret_cast<void*>(0x7770);
  int* peers = nullptr;
  int* nsignals = nullptr;
  int* signalIdxs = nullptr;
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);
  ncclRmaProxyDesc* allocatedDesc = desc;
  desc->waitSignal.needFlush = true;

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyWaitBuildDesc(comm_.get(), ctx_.get(), plan_.get(), 0,
                                      &peers, &nsignals, &signalIdxs, desc));

  EXPECT_FALSE(desc->waitSignal.needFlush);
  EXPECT_EQ(1u, desc->opSeq);
  EXPECT_EQ(plan_.get(), desc->persistPlan);
  ASSERT_EQ(2u, g_rmaProxyCpuAllocCalls.size());
  ExpectPersistentSequenceStorage(desc);
  EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  ASSERT_EQ(1u, g_rmaProxyFreeCalls.size());
  ExpectHeapFreedExactlyOnce(allocatedDesc);
}

TEST_F(RmaProxyDescriptorTest, WaitDesc_AllocationFailureLeavesArraysForDescriptorCleanup) {
  plan_->persistent = true;
  g_rmaProxyCpuAllocErrorAfterAllocAt = 1;
  WaitArrays arrays = AllocateWaitArrays(1);
  ASSERT_NE(nullptr, arrays.allocatedPeers);
  ASSERT_NE(nullptr, arrays.allocatedSignals);
  ASSERT_NE(nullptr, arrays.allocatedSignalIdxs);
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);
  ncclRmaProxyDesc* allocatedDesc = desc;

  EXPECT_EQ(ncclSystemError, BuildWaitDesc(1, &arrays, desc));
  EXPECT_EQ(nullptr, arrays.peers);
  EXPECT_EQ(nullptr, arrays.signals);
  EXPECT_EQ(nullptr, arrays.signalIdxs);
  ASSERT_EQ(2u, g_rmaProxyCpuFreeCalls.size());

  EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  EXPECT_EQ(nullptr, desc);
  ASSERT_EQ(4u, g_rmaProxyFreeCalls.size());
  ExpectHeapFreedExactlyOnce(arrays.allocatedPeers);
  ExpectHeapFreedExactlyOnce(arrays.allocatedSignals);
  ExpectHeapFreedExactlyOnce(arrays.allocatedSignalIdxs);
  ExpectHeapFreedExactlyOnce(allocatedDesc);
}

TEST_F(RmaProxyDescriptorTest, PutOp_NoSignalCopiesTheDataOperationOnly) {
  ncclDevrMemory srcMemory{};
  ncclDevrMemory dstMemory{};
  srcMemory.bigOffset = 1000;
  dstMemory.bigOffset = 2000;
  srcMemory.rmaHostWins[kContext] = reinterpret_cast<void*>(0x7550);
  dstMemory.rmaHostWins[kContext] = reinterpret_cast<void*>(0x7660);
  srcWin_.memory = &srcMemory;
  dstWin_.memory = &dstMemory;
  srcWin_.bigOffset = 1064;
  dstWin_.bigOffset = 2144;
  ncclRmaPutSignalOp op{};
  op.request = reinterpret_cast<void*>(0x7770);
  op.signal.op = NCCL_NET_SIGNAL_OP_ADD;

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutBuildOp(comm_.get(), ctx_.get(), kContext + 1, false,
                                   &srcWin_, 17, &dstWin_, 29, 4096, kPeer, 1,
                                   NCCL_SIGNAL_NONE, &op));

  EXPECT_EQ(81u, op.srcOff);
  EXPECT_EQ(srcMemory.rmaHostWins[kContext], op.srcHandle);
  EXPECT_EQ(173u, op.dstOff);
  EXPECT_EQ(dstMemory.rmaHostWins[kContext], op.dstHandle);
  EXPECT_EQ(4096u, op.size);
  EXPECT_EQ(kPeer, op.targetRank);
  EXPECT_EQ(nullptr, op.request);
  EXPECT_EQ(0u, op.signal.op);
}

// A window whose RMA registration was skipped has no handle; the op fails instead of posting with it.
TEST_F(RmaProxyDescriptorTest, PutOp_WindowWithoutRmaRegistrationFails) {
  ncclDevrMemory srcMemory{};
  ncclDevrMemory dstMemory{};
  srcMemory.rmaHostWins[kContext] = reinterpret_cast<void*>(0x7550);
  srcWin_.memory = &srcMemory;
  dstWin_.memory = &dstMemory;
  ncclRmaPutSignalOp op{};

  EXPECT_EQ(ncclInvalidUsage, ncclRmaProxyPutBuildOp(comm_.get(), ctx_.get(), kContext, false, &srcWin_, 0, &dstWin_,
                                                      0, 64, kPeer, 0, NCCL_SIGNAL_NONE, &op));
  dstMemory.rmaHostWins[kContext] = reinterpret_cast<void*>(0x7660);
  srcMemory.rmaHostWins[kContext] = nullptr;
  EXPECT_EQ(ncclInvalidUsage, ncclRmaProxyPutBuildOp(comm_.get(), ctx_.get(), kContext, false, &srcWin_, 0, &dstWin_,
                                                      0, 64, kPeer, 0, NCCL_SIGNAL_NONE, &op));
}

// Account for each window's offset within a shared backing allocation.
TEST_F(RmaProxyDescriptorTest, Put_TwoWindowsCarvedFromOneAllocationDoNotAlias) {
  void* allocation = reinterpret_cast<void*>(0x100000);
  constexpr size_t kHeadCarve = 0;
  constexpr size_t kTailCarve = 0x1000;
  constexpr size_t kCallerOff = 64;

  ncclDevrMemory headMemory{};
  ncclDevrMemory tailMemory{};
  headMemory.primaryAddr = allocation;
  tailMemory.primaryAddr = allocation;
  headMemory.bigOffset = 0x8000;
  tailMemory.bigOffset = 0xC000;
  headMemory.rmaHostWins[kContext] = reinterpret_cast<void*>(0xA110);
  tailMemory.rmaHostWins[kContext] = reinterpret_cast<void*>(0xA220);

  ncclDevrWindow head{};
  ncclDevrWindow tail{};
  head.memory = &headMemory;
  tail.memory = &tailMemory;
  head.userPtr = static_cast<char*>(allocation) + kHeadCarve;
  tail.userPtr = static_cast<char*>(allocation) + kTailCarve;
  head.bigOffset = headMemory.bigOffset + kHeadCarve;
  tail.bigOffset = tailMemory.bigOffset + kTailCarve;
  // Handles stored on the window itself must not win while backing memory is set.
  head.rmaHostWins[kContext] = reinterpret_cast<void*>(0x1111);
  tail.rmaHostWins[kContext] = reinterpret_cast<void*>(0x2222);

  ncclRmaPutSignalOp op{};
  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutBuildOp(comm_.get(), ctx_.get(), kContext, false,
                                   &head, kCallerOff, &tail, kCallerOff, 128,
                                   kPeer, 0, NCCL_SIGNAL_NONE, &op));

  EXPECT_EQ(kHeadCarve + kCallerOff, op.srcOff);
  EXPECT_EQ(kTailCarve + kCallerOff, op.dstOff);
  EXPECT_NE(op.srcOff, op.dstOff);
  EXPECT_EQ(headMemory.rmaHostWins[kContext], op.srcHandle);
  EXPECT_EQ(tailMemory.rmaHostWins[kContext], op.dstHandle);
  EXPECT_NE(op.srcHandle, op.dstHandle);
  EXPECT_NE(head.rmaHostWins[kContext], op.srcHandle);
  EXPECT_NE(tail.rmaHostWins[kContext], op.dstHandle);

  ncclTaskRma task{};
  task.srcWinHost = &tail;
  task.srcWinOffset = 0;
  task.peerWinHost = &head;
  task.peerWinOffset = 32;
  task.count = 16;
  task.datatype = ncclInt8;
  task.peer = kPeer;
  task.ctx = kContext;
  task.signalIdx = 0;
  task.signalMode = NCCL_SIGNAL_NONE;
  ncclRmaProxyDesc desc{};

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutDescFromTask(comm_.get(), ctx_.get(), plan_.get(),
                                        &task, &desc));

  EXPECT_EQ(kTailCarve, desc.putSignal.srcOff);
  EXPECT_EQ(kHeadCarve + 32, desc.putSignal.dstOff);
  EXPECT_EQ(16u, desc.putSignal.size);
  EXPECT_EQ(tailMemory.rmaHostWins[kContext], desc.putSignal.srcHandle);
  EXPECT_EQ(headMemory.rmaHostWins[kContext], desc.putSignal.dstHandle);
  EXPECT_NE(desc.putSignal.srcHandle, desc.putSignal.dstHandle);
}

TEST_F(RmaProxyDescriptorTest, PutOp_NonPersistentSignalUsesTheOrdinarySignalHandle) {
  ncclRmaPutSignalOp op{};

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutBuildOp(comm_.get(), ctx_.get(), kContext, false,
                                   &srcWin_, 5, &dstWin_, 11, 64, kPeer, 2,
                                   NCCL_SIGNAL, &op));

  EXPECT_EQ(NCCL_NET_SIGNAL_OP_ADD, op.signal.op);
  EXPECT_EQ(ncclRmaSignalOffset(kNRanks, 2, kRank), op.signal.offset);
  EXPECT_EQ(ctx_->signalsMhandle, op.signal.signalMhandle);
  EXPECT_EQ(1u, op.signal.val);
}

TEST_F(RmaProxyDescriptorTest, PutOp_PersistentSignalUsesTheCpuAccessibleHandle) {
  ncclRmaPutSignalOp op{};

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutBuildOp(comm_.get(), ctx_.get(), kContext, true,
                                   &srcWin_, 0, &dstWin_, 0, 1, kPeer, 1,
                                   NCCL_SIGNAL, &op));

  EXPECT_EQ(ctx_->cpuAccessSignalsMhandle, op.signal.signalMhandle);
}

TEST_F(RmaProxyDescriptorTest, PutDesc_NonPersistentUsesTheTargetSequenceSlot) {
  opSeqs_[kPeer] = 8;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypeWaitSignal;
  desc.persistPlan = plan_.get();
  desc.persistDescValid = true;

  ASSERT_EQ(ncclSuccess, BuildPutDesc(&desc));

  EXPECT_EQ(ncclRmaDescTypePutSignal, desc.rmaDescType);
  EXPECT_EQ(ncclRmaDescStateReady, desc.rmaDescState);
  EXPECT_EQ(9u, desc.opSeq);
  EXPECT_EQ(9u, opSeqs_[kPeer]);
  EXPECT_EQ(&readySeqs_[kPeer], desc.readySeq);
  EXPECT_EQ(&readySeqsDev_[kPeer], desc.readySeqDev);
  EXPECT_EQ(ctx_->readySeqsGdrHandle, desc.readySeqGdrHandle);
  EXPECT_EQ(&doneSeqs_[kPeer], desc.doneSeq);
  EXPECT_EQ(&doneSeqsDev_[kPeer], desc.doneSeqDev);
  EXPECT_EQ(ctx_->doneSeqsGdrHandle, desc.doneSeqGdrHandle);
  EXPECT_EQ(nullptr, desc.persistPlan);
  EXPECT_FALSE(desc.persistDescValid);
  EXPECT_EQ(kPeer, desc.putSignal.targetRank);
  EXPECT_EQ(512u, desc.putSignal.size);
}

TEST_F(RmaProxyDescriptorTest, PutDescFromTask_ForwardsFieldsAndConvertsCountToBytes) {
  ncclTaskRma task{};
  task.srcWinHost = &srcWin_;
  task.srcWinOffset = 17;
  task.peerWinHost = &dstWin_;
  task.peerWinOffset = 29;
  task.count = 9;
  task.datatype = ncclInt64;
  task.peer = kPeer;
  task.ctx = kContext + 1;
  task.signalIdx = 2;
  task.signalMode = NCCL_SIGNAL;
  ncclRmaProxyDesc desc{};

  ASSERT_NE(task.ctx, task.signalIdx);

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutDescFromTask(comm_.get(), ctx_.get(), plan_.get(),
                                        &task, &desc));

  EXPECT_EQ(17u, desc.putSignal.srcOff);
  EXPECT_EQ(srcWin_.rmaHostWins[kContext], desc.putSignal.srcHandle);
  EXPECT_EQ(29u, desc.putSignal.dstOff);
  EXPECT_EQ(dstWin_.rmaHostWins[kContext], desc.putSignal.dstHandle);
  EXPECT_EQ(9 * sizeof(int64_t), desc.putSignal.size);
  EXPECT_EQ(kPeer, desc.putSignal.targetRank);
  EXPECT_EQ(NCCL_NET_SIGNAL_OP_ADD, desc.putSignal.signal.op);
  EXPECT_EQ(ncclRmaSignalOffset(kNRanks, task.signalIdx, kRank),
            desc.putSignal.signal.offset);
}

TEST_F(RmaProxyDescriptorTest, PutGroupDesc_NonPersistentTakesOpsAndUsesTheLocalSequenceSlot) {
  opSeqs_[kRank] = 14;
  auto* ops = static_cast<ncclRmaPutSignalOp*>(std::calloc(3, sizeof(ncclRmaPutSignalOp)));
  ASSERT_NE(nullptr, ops);
  ncclRmaPutSignalOp* submittedOps = ops;
  auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
  ASSERT_NE(nullptr, desc);
  desc->putSignalGroup.nIssued = -1;
  desc->putSignalGroup.nCompleted = -1;
  desc->persistPlan = plan_.get();
  desc->persistDescValid = true;
  ncclRmaProxyDesc* allocatedDesc = desc;

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyPutGroupBuildDesc(comm_.get(), ctx_.get(), plan_.get(),
                                          3, &submittedOps, kContext, desc));

  EXPECT_EQ(nullptr, submittedOps);
  EXPECT_EQ(ncclRmaDescTypePutSignalGroup, desc->rmaDescType);
  EXPECT_EQ(ncclRmaDescStateReady, desc->rmaDescState);
  EXPECT_EQ(3, desc->putSignalGroup.nOps);
  EXPECT_EQ(ops, desc->putSignalGroup.ops);
  EXPECT_EQ(0, desc->putSignalGroup.nIssued);
  EXPECT_EQ(0, desc->putSignalGroup.nCompleted);
  EXPECT_EQ(15u, desc->opSeq);
  EXPECT_EQ(15u, opSeqs_[kRank]);
  EXPECT_EQ(&readySeqs_[kRank], desc->readySeq);
  EXPECT_EQ(&readySeqsDev_[kRank], desc->readySeqDev);
  EXPECT_EQ(ctx_->readySeqsGdrHandle, desc->readySeqGdrHandle);
  EXPECT_EQ(&doneSeqs_[kRank], desc->doneSeq);
  EXPECT_EQ(&doneSeqsDev_[kRank], desc->doneSeqDev);
  EXPECT_EQ(ctx_->doneSeqsGdrHandle, desc->doneSeqGdrHandle);
  EXPECT_EQ(nullptr, desc->persistPlan);
  EXPECT_FALSE(desc->persistDescValid);

  ASSERT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
  EXPECT_EQ(nullptr, desc);
  ASSERT_EQ(2u, g_rmaProxyFreeCalls.size());
  ExpectHeapFreedExactlyOnce(ops);
  ExpectHeapFreedExactlyOnce(allocatedDesc);
}

TEST_F(RmaProxyDescriptorTest, WaitDesc_NonPersistentTakesAllCallerArrays) {
  auto* peers = static_cast<int*>(std::malloc(2 * sizeof(int)));
  auto* nsignals = static_cast<int*>(std::malloc(2 * sizeof(int)));
  auto* signalIdxs = static_cast<int*>(std::malloc(2 * sizeof(int)));
  ASSERT_NE(nullptr, peers);
  ASSERT_NE(nullptr, nsignals);
  ASSERT_NE(nullptr, signalIdxs);
  peers[0] = 1;
  peers[1] = 5;
  nsignals[0] = 2;
  nsignals[1] = 9;
  signalIdxs[0] = 3;
  signalIdxs[1] = 4;
  int* submittedPeers = peers;
  int* submittedSignals = nsignals;
  int* submittedSignalIdxs = signalIdxs;
  ncclRmaProxyDesc desc{};
  desc.persistPlan = plan_.get();
  desc.persistDescValid = true;

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyWaitBuildDesc(comm_.get(), ctx_.get(), plan_.get(), 2,
                                      &submittedPeers, &submittedSignals,
                                      &submittedSignalIdxs, &desc));

  EXPECT_EQ(nullptr, submittedPeers);
  EXPECT_EQ(nullptr, submittedSignals);
  EXPECT_EQ(nullptr, submittedSignalIdxs);
  EXPECT_EQ(ncclRmaDescTypeWaitSignal, desc.rmaDescType);
  EXPECT_EQ(ncclRmaDescStateReady, desc.rmaDescState);
  EXPECT_EQ(2, desc.waitSignal.npeers);
  EXPECT_EQ(peers, desc.waitSignal.waitPeers);
  EXPECT_EQ(nsignals, desc.waitSignal.waitSignals);
  EXPECT_EQ(signalIdxs, desc.waitSignal.waitSignalIdxs);
  EXPECT_EQ(nullptr, desc.persistPlan);
  EXPECT_FALSE(desc.persistDescValid);

  std::free(peers);
  std::free(nsignals);
  std::free(signalIdxs);
}

// ---------------------------------------------------------------------------
// Public launch orchestration.
// ---------------------------------------------------------------------------

class RmaProxyLaunchTest : public ::testing::Test {
protected:
  static constexpr int kNRanks = 4;
  static constexpr int kContexts = 2;
  static constexpr size_t kQueueSize = 8;

  struct ContextStorage {
    ncclRmaProxyCtx ctx{};
    std::array<uint32_t, kNRanks> pis{};
    std::array<uint32_t, kNRanks> cis{};
    std::array<uint64_t, kNRanks> opSeqs{};
    std::array<uint64_t, kNRanks> readySeqs{};
    std::array<uint64_t, kNRanks> readySeqsDev{};
    std::array<uint64_t, kNRanks> doneSeqs{};
    std::array<uint64_t, kNRanks> doneSeqsDev{};
    std::array<uint64_t, 3 * kNRanks> signalsHost{};
    std::array<uint64_t, 3 * kNRanks> signalsDev{};
    std::array<ncclRmaProxyDesc*, kNRanks * kQueueSize> circular{};
    std::array<ncclIntruQueue<ncclRmaProxyDesc, &ncclRmaProxyDesc::next>, kNRanks>
        persistent{};

    void Init(ncclComm* comm, int collCommIdx) {
      ctx.comm = comm;
      ctx.collCommIdx = collCommIdx;
      ctx.queueSize = kQueueSize;
      ctx.pis = pis.data();
      ctx.cis = cis.data();
      ctx.opSeqs = opSeqs.data();
      ctx.readySeqs = readySeqs.data();
      ctx.readySeqsDev = readySeqsDev.data();
      ctx.doneSeqs = doneSeqs.data();
      ctx.doneSeqsDev = doneSeqsDev.data();
      ctx.signalsHost = signalsHost.data();
      ctx.signalsDev = signalsDev.data();
      ctx.circularBuffers = circular.data();
      ctx.persistentQueues = persistent.data();
      for (auto& queue : persistent) ncclIntruQueueConstruct(&queue);
    }
  };

  struct BatchCall {
    hipStream_t stream;
    std::vector<hipStreamBatchMemOpParams> params;
  };

  struct SubmissionRecorder {
    std::vector<BatchCall>* calls;
    std::function<void(size_t)> afterCall;
#if HIP_VERSION >= 71360850
    ScopedHook<hipError_t(hipStream_t, unsigned int,
                          hipStreamBatchMemOpParams*, unsigned int)> batch;

    SubmissionRecorder(std::vector<BatchCall>* calls,
                       std::function<void(size_t)> afterCall)
        : calls(calls),
          afterCall(std::move(afterCall)),
          batch(g_hipStreamBatchMemOp,
                [this](hipStream_t stream, unsigned int count,
                       hipStreamBatchMemOpParams* params, unsigned int) {
                  this->calls->push_back({stream, {params, params + count}});
                  if (this->afterCall) this->afterCall(this->calls->size());
                  return hipSuccess;
                }) {}

    int callCount() const { return batch.calls; }
#else
    ScopedHook<hipError_t(hipStream_t, void*, uint64_t, unsigned int)> write;
    ScopedHook<hipError_t(hipStream_t, void*, uint64_t, unsigned int,
                          uint64_t)> wait;

    SubmissionRecorder(std::vector<BatchCall>* calls,
                       std::function<void(size_t)> afterCall)
        : calls(calls),
          afterCall(std::move(afterCall)),
          write(g_hipStreamWriteValue64,
                [this](hipStream_t stream, void* address, uint64_t value,
                       unsigned int flags) {
                  hipStreamBatchMemOpParams param{};
                  param.writeValue.operation = hipStreamMemOpWriteValue64;
                  param.writeValue.address = reinterpret_cast<hipDeviceptr_t>(address);
                  param.writeValue.value64 = value;
                  param.writeValue.flags = flags;
                  this->calls->push_back({stream, {param}});
                  if (this->afterCall) this->afterCall(this->calls->size());
                  return hipSuccess;
                }),
          wait(g_hipStreamWaitValue64,
               [this](hipStream_t stream, void* address, uint64_t value,
                      unsigned int flags, uint64_t) {
                 hipStreamBatchMemOpParams param{};
                 param.waitValue.operation = hipStreamMemOpWaitValue64;
                 param.waitValue.address = reinterpret_cast<hipDeviceptr_t>(address);
                 param.waitValue.value64 = value;
                 param.waitValue.flags = flags;
                 this->calls->push_back({stream, {param}});
                 if (this->afterCall) this->afterCall(this->calls->size());
                 return hipSuccess;
               }) {}

    int callCount() const { return write.calls + wait.calls; }
#endif
  };

  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclKernelPlan> plan_;
  ncclRmaArgs args_{};
  std::array<ContextStorage, kContexts> contexts_;
  std::array<void*, kContexts> contextPtrs_{};
  ncclDevrWindow srcWin_{};
  ncclDevrWindow dstWin_{};
  std::vector<std::unique_ptr<ncclTaskRma>> tasks_;

  void SetUp() override {
    ResetHipFakes();
    ResetRmaProxyCpuAllocFake();
    ResetRmaProxyHeapFake();
    comm_ = std::make_unique<ncclComm>();
    comm_->rank = 1;
    comm_->nRanks = kNRanks;
    ncclMemoryPoolConstruct(&comm_->memPool_ncclTaskRma);
    comm_->rmaState.rmaProxyState.connected = true;
    comm_->rmaState.rmaProxyState.rmaProxyCtxs = contextPtrs_.data();

    for (int i = 0; i < kContexts; i++) {
      contexts_[i].Init(comm_.get(), i);
      contextPtrs_[i] = &contexts_[i].ctx;
      srcWin_.rmaHostWins[i] = reinterpret_cast<void*>(0x1000 + i * 0x100);
      dstWin_.rmaHostWins[i] = reinterpret_cast<void*>(0x2000 + i * 0x100);
    }

    plan_ = std::make_unique<ncclKernelPlan>();
    plan_->rmaArgs = &args_;
    ncclIntruQueueConstruct(&plan_->rmaTaskQueueProxy);
  }

  void TearDown() override {
    for (auto& storage : contexts_) {
      for (ncclRmaProxyDesc*& desc : storage.circular) {
        if (desc != nullptr) {
          EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
        }
      }
      for (auto& queue : storage.persistent) {
        while (!ncclIntruQueueEmpty(&queue)) {
          ncclRmaProxyDesc* desc = ncclIntruQueueDequeue(&queue);
          EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyDesc(comm_.get(), &desc));
        }
      }
    }
    ResetHipFakes();
    ResetRmaProxyCpuAllocFake();
    ResetRmaProxyHeapFake();
  }

  ncclTaskRma* PushPut(int context, int peer, size_t count,
                       ncclSignalMode_t signalMode = NCCL_SIGNAL_NONE) {
    auto task = std::make_unique<ncclTaskRma>();
    task->func = ncclFuncPutSignal;
    task->ctx = context;
    task->count = count;
    task->datatype = ncclUint8;
    task->srcWinOffset = 17 + context;
    task->srcWinHost = &srcWin_;
    task->peer = peer;
    task->peerWinOffset = 31 + context;
    task->peerWinHost = &dstWin_;
    task->signalMode = signalMode;
    task->signalIdx = 2;
    ncclTaskRma* raw = task.get();
    tasks_.push_back(std::move(task));
    ncclIntruQueueEnqueue(&plan_->rmaTaskQueueProxy, raw);
    args_.nRmaTasksProxy++;
    return raw;
  }

  struct WaitSpec {
    int peer;
    int nsignals;
    int signalIdx;
  };

  ncclTaskRma* PushWait(ncclFunc_t func, ncclSignalMode_t signalMode,
                        std::initializer_list<WaitSpec> waits = {},
                        int context = 0) {
    auto task = std::make_unique<ncclTaskRma>();
    task->func = func;
    task->ctx = context;
    task->signalMode = signalMode;
    task->npeers = waits.size();
    if (waits.size() != 0) {
      task->peers = static_cast<int*>(std::malloc(waits.size() * sizeof(int)));
      task->nsignals = static_cast<int*>(std::malloc(waits.size() * sizeof(int)));
      task->signalIdxs = static_cast<int*>(std::malloc(waits.size() * sizeof(int)));
      size_t i = 0;
      for (const WaitSpec& wait : waits) {
        task->peers[i] = wait.peer;
        task->nsignals[i] = wait.nsignals;
        task->signalIdxs[i] = wait.signalIdx;
        i++;
      }
    }
    ncclTaskRma* raw = task.get();
    tasks_.push_back(std::move(task));
    ncclIntruQueueEnqueue(&plan_->rmaTaskQueueProxy, raw);
    args_.nRmaTasksProxy++;
    return raw;
  }

  SubmissionRecorder RecordBatches(
      std::vector<BatchCall>* calls,
      std::function<void(size_t)> afterCall = {}) {
    return SubmissionRecorder(calls, std::move(afterCall));
  }

  void ExpectSubmissionCalls(const std::vector<BatchCall>& calls,
                             const SubmissionRecorder& recorder,
                             size_t fallbackCalls) {
#if HIP_VERSION >= 71360850
    (void)fallbackCalls;
    constexpr size_t expectedCalls = 1;
#else
    const size_t expectedCalls = fallbackCalls;
#endif
    EXPECT_EQ(expectedCalls, calls.size());
    EXPECT_EQ(expectedCalls, static_cast<size_t>(recorder.callCount()));
  }

  std::vector<hipStreamBatchMemOpParams> FlattenParams(
      const std::vector<BatchCall>& calls) {
    std::vector<hipStreamBatchMemOpParams> params;
    for (const BatchCall& call : calls) {
      params.insert(params.end(), call.params.begin(), call.params.end());
    }
    return params;
  }

  void ExpectFreedExactlyOnce(void* allocation) {
    EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(),
                            g_rmaProxyFreeCalls.end(), allocation));
  }
};

TEST_F(RmaProxyLaunchTest, PutLaunch_DisconnectedProxyIsRejectedBeforeReadingThePlan) {
  comm_->rmaState.rmaProxyState.connected = false;

  EXPECT_EQ(ncclInternalError,
            ncclRmaProxyPutLaunch(comm_.get(), nullptr, nullptr));
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_DisconnectedProxyIsRejectedBeforeReadingThePlan) {
  comm_->rmaState.rmaProxyState.connected = false;

  EXPECT_EQ(ncclInternalError,
            ncclRmaProxyWaitLaunch(comm_.get(), nullptr, nullptr));
}

TEST_F(RmaProxyLaunchTest, PutLaunch_NoTasksReturnsWithoutSubmittingMemops) {
  NoStreamMemOpCalls noCalls("an empty plan must not submit stream operations");

  EXPECT_EQ(ncclSuccess, ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr));
  EXPECT_EQ(0, noCalls.calls());
}

TEST_F(RmaProxyLaunchTest, PutLaunch_TasksFromDifferentContextsAreEnqueuedAndSubmittedTogether) {
  PushPut(1, 2, 64);
  PushPut(0, 3, 128, NCCL_SIGNAL);
  hipStream_t stream = reinterpret_cast<hipStream_t>(0x7770);
  std::vector<BatchCall> calls;
  auto batch = RecordBatches(&calls);

  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), stream));

  ExpectSubmissionCalls(calls, batch, 4);
  for (const BatchCall& call : calls) EXPECT_EQ(stream, call.stream);
  std::vector<hipStreamBatchMemOpParams> params = FlattenParams(calls);
  ASSERT_EQ(4u, params.size());
  ncclRmaProxyDesc* first = contexts_[1].circular[2 * kQueueSize];
  ncclRmaProxyDesc* second = contexts_[0].circular[3 * kQueueSize];
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  ExpectWriteValue(params[0], 0,
                   reinterpret_cast<hipDeviceptr_t>(&contexts_[1].readySeqsDev[2]),
                   first->opSeq);
  ExpectWriteValue(params[1], 1,
                   reinterpret_cast<hipDeviceptr_t>(&contexts_[0].readySeqsDev[3]),
                   second->opSeq);
  ExpectWaitValue(params[2], 2,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[1].doneSeqsDev[2]),
                  first->opSeq);
  ExpectWaitValue(params[3], 3,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[0].doneSeqsDev[3]),
                  second->opSeq);
  EXPECT_EQ(64u, first->putSignal.size);
  EXPECT_EQ(srcWin_.rmaHostWins[1], first->putSignal.srcHandle);
  EXPECT_EQ(dstWin_.rmaHostWins[1], first->putSignal.dstHandle);
  EXPECT_EQ(128u, second->putSignal.size);
  EXPECT_EQ(srcWin_.rmaHostWins[0], second->putSignal.srcHandle);
  EXPECT_EQ(dstWin_.rmaHostWins[0], second->putSignal.dstHandle);
  EXPECT_EQ(tasks_[1].get(), reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
}

TEST_F(RmaProxyLaunchTest, PutLaunch_PersistentTasksUseSeparateDoneParameterBlocks) {
  plan_->persistent = true;
  PushPut(1, 2, 256, NCCL_SIGNAL);
  PushPut(0, 3, 512);
  std::vector<BatchCall> calls;
  auto batch = RecordBatches(&calls);

  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr));

  ExpectSubmissionCalls(calls, batch, 6);
  std::vector<hipStreamBatchMemOpParams> params = FlattenParams(calls);
  ASSERT_EQ(6u, params.size());
  ncclRmaProxyDesc* first = ncclIntruQueueHead(&contexts_[1].persistent[2]);
  ncclRmaProxyDesc* second = ncclIntruQueueHead(&contexts_[0].persistent[3]);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);

  ExpectWriteValue(params[0], 0,
                   reinterpret_cast<hipDeviceptr_t>(first->readySeqDev),
                   first->opSeq);
  ExpectWriteValue(params[1], 1,
                   reinterpret_cast<hipDeviceptr_t>(second->readySeqDev),
                   second->opSeq);
  ExpectWaitValue(params[2], 2,
                  reinterpret_cast<hipDeviceptr_t>(first->doneSeqDev),
                  first->opSeq);
  ExpectWriteValue(params[3], 3,
                   reinterpret_cast<hipDeviceptr_t>(first->doneSeqDev), 0);
  ExpectWaitValue(params[4], 4,
                  reinterpret_cast<hipDeviceptr_t>(second->doneSeqDev),
                  second->opSeq);
  ExpectWriteValue(params[5], 5,
                   reinterpret_cast<hipDeviceptr_t>(second->doneSeqDev), 0);
  EXPECT_EQ(plan_.get(), first->persistPlan);
  EXPECT_EQ(plan_.get(), second->persistPlan);
  EXPECT_TRUE(first->persistDescValid);
  EXPECT_TRUE(second->persistDescValid);
  EXPECT_EQ(1u, first->opSeq);
  EXPECT_EQ(1u, second->opSeq);
}

TEST_F(RmaProxyLaunchTest, PutLaunch_FirstFullQueueRetriesAfterConsumerAdvances) {
  PushPut(0, 3, 128);
  contexts_[0].pis[3] = kQueueSize;
  contexts_[0].cis[3] = 0;
  FullQueueConsumerAdvance advance(&contexts_[0].cis[3], 0, kQueueSize);
  std::vector<BatchCall> calls;
  auto batch = RecordBatches(&calls);

  ncclResult_t result =
      ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr);
  advance.Wait();

  ASSERT_EQ(ncclSuccess, result);
  EXPECT_FALSE(advance.timedOut());
  EXPECT_EQ(1, advance.fullReads());
  ExpectSubmissionCalls(calls, batch, 2);
  std::vector<hipStreamBatchMemOpParams> params = FlattenParams(calls);
  ASSERT_EQ(2u, params.size());
  ncclRmaProxyDesc* desc = contexts_[0].circular[3 * kQueueSize];
  ASSERT_NE(nullptr, desc);
  ExpectWriteValue(params[0], 0,
                   reinterpret_cast<hipDeviceptr_t>(desc->readySeqDev),
                   desc->opSeq);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(desc->doneSeqDev),
                  desc->opSeq);
  EXPECT_EQ(static_cast<uint32_t>(kQueueSize + 1), contexts_[0].pis[3]);
  EXPECT_EQ(static_cast<uint32_t>(kQueueSize), contexts_[0].cis[3]);
}

TEST_F(RmaProxyLaunchTest, PutLaunch_LaterFullQueueFlushesEarlierTasksBeforeRetrying) {
  PushPut(1, 2, 64);
  PushPut(0, 2, 96);
  PushPut(0, 3, 128);
  contexts_[0].pis[3] = kQueueSize;
  contexts_[0].cis[3] = 0;
  FullQueueConsumerAdvance advance(&contexts_[0].cis[3], 0, kQueueSize);
  std::vector<BatchCall> calls;
  auto batch = RecordBatches(&calls);

  ncclResult_t result =
      ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr);
  advance.Wait();

  ASSERT_EQ(ncclSuccess, result);
  EXPECT_FALSE(advance.timedOut());
  EXPECT_EQ(1, advance.fullReads());
#if HIP_VERSION >= 71360850
  ASSERT_EQ(4u, calls.size());
  EXPECT_EQ(4, batch.callCount());
  ASSERT_EQ(2u, calls[0].params.size());
  ASSERT_EQ(2u, calls[1].params.size());
  ASSERT_EQ(1u, calls[2].params.size());
  ASSERT_EQ(1u, calls[3].params.size());
#else
  ASSERT_EQ(6u, calls.size());
  EXPECT_EQ(6, batch.callCount());
  for (const BatchCall& call : calls) ASSERT_EQ(1u, call.params.size());
#endif
  std::vector<hipStreamBatchMemOpParams> params = FlattenParams(calls);
  ASSERT_EQ(6u, params.size());
  ncclRmaProxyDesc* first = contexts_[1].circular[2 * kQueueSize];
  ncclRmaProxyDesc* second = contexts_[0].circular[2 * kQueueSize];
  ncclRmaProxyDesc* third = contexts_[0].circular[3 * kQueueSize];
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  ASSERT_NE(nullptr, third);
  ExpectWriteValue(params[0], 0,
                   reinterpret_cast<hipDeviceptr_t>(&contexts_[1].readySeqsDev[2]),
                   first->opSeq);
  ExpectWriteValue(params[1], 1,
                   reinterpret_cast<hipDeviceptr_t>(&contexts_[0].readySeqsDev[2]),
                   second->opSeq);
  ExpectWaitValue(params[2], 2,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[1].doneSeqsDev[2]),
                  first->opSeq);
  ExpectWaitValue(params[3], 3,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[0].doneSeqsDev[2]),
                  second->opSeq);
  ExpectWriteValue(params[4], 4,
                   reinterpret_cast<hipDeviceptr_t>(&contexts_[0].readySeqsDev[3]),
                   third->opSeq);
  ExpectWaitValue(params[5], 5,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[0].doneSeqsDev[3]),
                  third->opSeq);
}

TEST_F(RmaProxyLaunchTest, PutLaunch_BatchSubmissionFailurePropagates) {
  PushPut(0, 2, 64);
#if HIP_VERSION >= 71360850
  ScopedHook submission(
      g_hipStreamBatchMemOp,
      [](hipStream_t, unsigned int, hipStreamBatchMemOpParams*, unsigned int) {
        return hipErrorInvalidValue;
      });
#else
  ScopedHook submission(
      g_hipStreamWriteValue64,
      [](hipStream_t, void*, uint64_t, unsigned int) {
        return hipErrorInvalidValue;
      });
#endif

  EXPECT_EQ(ncclUnhandledCudaError,
            ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr));
  EXPECT_EQ(1, submission.calls);
  EXPECT_NE(nullptr, contexts_[0].circular[2 * kQueueSize]);
}

TEST_F(RmaProxyLaunchTest, PutLaunch_PartialBatchFailureDestroysTheUnqueuedDescriptor) {
  PushPut(1, 2, 64);
  PushPut(0, 3, 128);
  contexts_[0].pis[3] = kQueueSize;
#if HIP_VERSION >= 71360850
  ScopedHook submission(
      g_hipStreamBatchMemOp,
      [](hipStream_t, unsigned int, hipStreamBatchMemOpParams*, unsigned int) {
        return hipErrorInvalidValue;
      });
#else
  ScopedHook submission(
      g_hipStreamWriteValue64,
      [](hipStream_t, void*, uint64_t, unsigned int) {
        return hipErrorInvalidValue;
      });
#endif

  EXPECT_EQ(ncclUnhandledCudaError,
            ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr));

  EXPECT_EQ(1, submission.calls);
  ASSERT_EQ(5u, g_rmaProxyCallocCalls.size());
  ncclRmaProxyDesc* queued = static_cast<ncclRmaProxyDesc*>(
      g_rmaProxyCallocCalls[3].allocation);
  void* unqueued = g_rmaProxyCallocCalls[4].allocation;
  EXPECT_EQ(queued, contexts_[1].circular[2 * kQueueSize]);
  EXPECT_EQ(nullptr, contexts_[0].circular[3 * kQueueSize]);
  ASSERT_EQ(4u, g_rmaProxyFreeCalls.size());
  ExpectFreedExactlyOnce(g_rmaProxyCallocCalls[0].allocation);
  ExpectFreedExactlyOnce(g_rmaProxyCallocCalls[1].allocation);
  ExpectFreedExactlyOnce(g_rmaProxyCallocCalls[2].allocation);
  ExpectFreedExactlyOnce(unqueued);
  EXPECT_EQ(0, std::count(g_rmaProxyFreeCalls.begin(),
                          g_rmaProxyFreeCalls.end(), queued));
}

TEST_F(RmaProxyLaunchTest, PutLaunch_SecondDescriptorAllocationFailsAndDestroysTheFirst) {
  ncclTaskRma* first = PushPut(0, 2, 64);
  ncclTaskRma* second = PushPut(1, 3, 128);
  g_rmaProxyCallocFailAt = 4;

  EXPECT_EQ(ncclSystemError,
            ncclRmaProxyPutLaunch(comm_.get(), plan_.get(), nullptr));

  EXPECT_EQ(5, g_rmaProxyCallocCallIndex);
  ASSERT_EQ(4u, g_rmaProxyCallocCalls.size());
  ASSERT_EQ(4u, g_rmaProxyFreeCalls.size());
  for (const RmaProxyCallocCall& call : g_rmaProxyCallocCalls) {
    ExpectFreedExactlyOnce(call.allocation);
  }
  EXPECT_EQ(first, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
  // Known gap: the dequeued second task is not returned to the pool on this
  // failure path. Do not turn that loss into the launch contract.
  (void)second;
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_NonWaitTaskIsRejectedWithoutTouchingWaitArrays) {
  ncclTaskRma* task = PushWait(ncclFuncPutSignal, NCCL_SIGNAL_NONE,
                               {{2, 5, 1}});
  int* peers = task->peers;
  int* nsignals = task->nsignals;
  int* signalIdxs = task->signalIdxs;

  EXPECT_EQ(ncclInternalError,
            ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), nullptr));
  EXPECT_EQ(1, g_rmaProxyFreeCallCount);
  EXPECT_EQ(0, std::count(g_rmaProxyFreeCalls.begin(),
                          g_rmaProxyFreeCalls.end(), peers));
  EXPECT_EQ(0, std::count(g_rmaProxyFreeCalls.begin(),
                          g_rmaProxyFreeCalls.end(), nsignals));
  EXPECT_EQ(0, std::count(g_rmaProxyFreeCalls.begin(),
                          g_rmaProxyFreeCalls.end(), signalIdxs));
  EXPECT_EQ(task, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
  for (int* array : {peers, nsignals, signalIdxs}) {
    if (std::find(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), array) ==
        g_rmaProxyFreeCalls.end()) {
      std::free(array);
    }
  }
  task->peers = nullptr;
  task->nsignals = nullptr;
  task->signalIdxs = nullptr;
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_MoreThanOneTaskIsRejected) {
  ncclTaskRma* first = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL_NONE,
                                {{2, 5, 1}});
  ncclTaskRma* second = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL_NONE);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  int* peers = first->peers;
  int* nsignals = first->nsignals;
  int* signalIdxs = first->signalIdxs;

  EXPECT_EQ(ncclInternalError,
            ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), nullptr));
  ExpectFreedExactlyOnce(peers);
  ExpectFreedExactlyOnce(nsignals);
  ExpectFreedExactlyOnce(signalIdxs);
  first->peers = nullptr;
  first->nsignals = nullptr;
  first->signalIdxs = nullptr;
  EXPECT_EQ(first, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
  EXPECT_EQ(second, ncclIntruQueueHead(&plan_->rmaTaskQueueProxy));
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_NoSignalReturnsTheTaskWithoutSubmittingMemops) {
  ncclTaskRma* task = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL_NONE);
  NoStreamMemOpCalls noCalls("a wait without signalling must not submit stream operations");

  EXPECT_EQ(ncclSuccess,
            ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), nullptr));
  EXPECT_EQ(0, noCalls.calls());
  EXPECT_EQ(task, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_SignalTaskSubmitsAccumulatedPeerWaits) {
  ncclTaskRma* task = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL,
                               {{2, 5, 1}, {3, 7, 2}}, 1);
  int* peers = task->peers;
  int* nsignals = task->nsignals;
  int* signalIdxs = task->signalIdxs;
  const size_t firstSlot = ncclRmaSignalSlot(kNRanks, 1, 2);
  const size_t secondSlot = ncclRmaSignalSlot(kNRanks, 2, 3);
  contexts_[1].signalsHost[firstSlot] = 11;
  contexts_[1].signalsHost[secondSlot] = 13;
  hipStream_t stream = reinterpret_cast<hipStream_t>(0x8880);
  std::vector<BatchCall> calls;
  auto batch = RecordBatches(&calls);

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), stream));

  ExpectSubmissionCalls(calls, batch, 2);
  for (const BatchCall& call : calls) EXPECT_EQ(stream, call.stream);
  std::vector<hipStreamBatchMemOpParams> params = FlattenParams(calls);
  ASSERT_EQ(2u, params.size());
  ExpectWaitValue(params[0], 0,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[1].signalsDev[firstSlot]),
                  16);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(&contexts_[1].signalsDev[secondSlot]),
                  20);
  EXPECT_EQ(nullptr, task->peers);
  EXPECT_EQ(nullptr, task->nsignals);
  EXPECT_EQ(nullptr, task->signalIdxs);
  ASSERT_EQ(2u, g_rmaProxyCallocCalls.size());
  ExpectFreedExactlyOnce(peers);
  ExpectFreedExactlyOnce(nsignals);
  ExpectFreedExactlyOnce(signalIdxs);
  for (const RmaProxyCallocCall& call : g_rmaProxyCallocCalls) {
    ExpectFreedExactlyOnce(call.allocation);
  }
  EXPECT_EQ(task, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_PersistentTaskQueuesAReplayableDescriptor) {
  plan_->persistent = true;
  ncclTaskRma* task = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL, {{2, 5, 1}});
  std::vector<BatchCall> calls;
  auto batch = RecordBatches(&calls);

  ASSERT_EQ(ncclSuccess, ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), nullptr));

  ExpectSubmissionCalls(calls, batch, 3);
  std::vector<hipStreamBatchMemOpParams> params = FlattenParams(calls);
  ASSERT_EQ(3u, params.size());
  ncclRmaProxyDesc* desc = ncclIntruQueueHead(&contexts_[0].persistent[comm_->rank]);
  ASSERT_NE(nullptr, desc);
  ExpectWriteValue(params[0], 0,
                   reinterpret_cast<hipDeviceptr_t>(desc->readySeqDev),
                   desc->opSeq);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(desc->doneSeqDev),
                  desc->opSeq);
  ExpectWriteValue(params[2], 2,
                   reinterpret_cast<hipDeviceptr_t>(desc->doneSeqDev), 0);
  EXPECT_EQ(plan_.get(), desc->persistPlan);
  EXPECT_TRUE(desc->persistDescValid);
  EXPECT_TRUE(desc->waitSignal.needFlush);
  EXPECT_EQ(nullptr, task->peers);
  EXPECT_EQ(nullptr, task->nsignals);
  EXPECT_EQ(nullptr, task->signalIdxs);
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_BatchSubmissionFailurePropagatesAfterConsumingTheTask) {
  ncclTaskRma* task = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL, {{2, 5, 1}});
#if HIP_VERSION >= 71360850
  ScopedHook submission(
      g_hipStreamBatchMemOp,
      [](hipStream_t, unsigned int, hipStreamBatchMemOpParams*, unsigned int) {
        return hipErrorInvalidValue;
      });
#else
  ScopedHook submission(
      g_hipStreamWaitValue64,
      [](hipStream_t, void*, uint64_t, unsigned int, uint64_t) {
        return hipErrorInvalidValue;
      });
#endif

  EXPECT_EQ(ncclUnhandledCudaError,
            ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), nullptr));
  EXPECT_EQ(1, submission.calls);
  EXPECT_EQ(task, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
}

TEST_F(RmaProxyLaunchTest, WaitLaunch_BatchAllocationFailureDestroysTheBuiltDescriptor) {
  ncclTaskRma* task = PushWait(ncclFuncWaitSignal, NCCL_SIGNAL, {{2, 5, 1}});
  int* peers = task->peers;
  int* nsignals = task->nsignals;
  int* signalIdxs = task->signalIdxs;
  g_rmaProxyCallocFailAt = 1;

  EXPECT_EQ(ncclSystemError,
            ncclRmaProxyWaitLaunch(comm_.get(), plan_.get(), nullptr));

  EXPECT_EQ(2, g_rmaProxyCallocCallIndex);
  ASSERT_EQ(4u, g_rmaProxyFreeCalls.size());
  ExpectFreedExactlyOnce(peers);
  ExpectFreedExactlyOnce(nsignals);
  ExpectFreedExactlyOnce(signalIdxs);
  EXPECT_EQ(nullptr, task->peers);
  EXPECT_EQ(nullptr, task->nsignals);
  EXPECT_EQ(nullptr, task->signalIdxs);
  EXPECT_EQ(task, reinterpret_cast<ncclTaskRma*>(comm_->memPool_ncclTaskRma.head));
}

// ---------------------------------------------------------------------------
// Circular-buffer and descriptor-queue contracts.
// ---------------------------------------------------------------------------

class RmaProxyQueueTest : public ::testing::Test {
protected:
  static constexpr int kNRanks = 4;
  static constexpr size_t kQueueSize = 8;

  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclRmaProxyCtx> ctx_;
  std::vector<uint32_t> pis_;
  std::vector<uint32_t> cis_;
  std::vector<ncclRmaProxyDesc*> circular_;
  std::vector<ncclIntruQueue<ncclRmaProxyDesc, &ncclRmaProxyDesc::next>> persistent_;

  void SetUp() override {
    comm_ = std::make_unique<ncclComm>();
    comm_->rank = 1;
    comm_->nRanks = kNRanks;

    pis_.assign(kNRanks, 0);
    cis_.assign(kNRanks, 0);
    circular_.assign(kNRanks * kQueueSize, nullptr);
    persistent_.resize(kNRanks);
    for (auto& queue : persistent_) ncclIntruQueueConstruct(&queue);

    ctx_ = std::make_unique<ncclRmaProxyCtx>();
    ctx_->comm = comm_.get();
    ctx_->queueSize = kQueueSize;
    ctx_->pis = pis_.data();
    ctx_->cis = cis_.data();
    ctx_->circularBuffers = circular_.data();
    ctx_->persistentQueues = persistent_.data();
  }
};

TEST_F(RmaProxyQueueTest, CircularBuffer_ProducerAtConsumer_IsEmptyAndNotFull) {
  pis_[2] = 19;
  cis_[2] = 19;

  EXPECT_TRUE(ncclRmaProxyCircularBufEmpty(ctx_.get(), 2));
  EXPECT_FALSE(ncclRmaProxyCircularBufFull(ctx_.get(), 2));
}

TEST_F(RmaProxyQueueTest, CircularBuffer_PendingEntry_IsNotEmpty) {
  pis_[2] = 20;
  cis_[2] = 19;

  EXPECT_FALSE(ncclRmaProxyCircularBufEmpty(ctx_.get(), 2));
}

TEST_F(RmaProxyQueueTest, CircularBuffer_OneBelowCapacityIsNotFullAndExactlyAtCapacityIsFull) {
  pis_[2] = 26;
  cis_[2] = 19;

  EXPECT_FALSE(ncclRmaProxyCircularBufFull(ctx_.get(), 2));

  pis_[2] = 27;

  EXPECT_TRUE(ncclRmaProxyCircularBufFull(ctx_.get(), 2));
}

TEST_F(RmaProxyQueueTest, CircularBuffer_WrappedIndicesUseUnsignedDistance) {
  cis_[2] = UINT32_MAX - 2;
  pis_[2] = 3;
  EXPECT_FALSE(ncclRmaProxyCircularBufFull(ctx_.get(), 2));

  pis_[2] = 5;
  EXPECT_TRUE(ncclRmaProxyCircularBufFull(ctx_.get(), 2));
}

// AICOMRCCL-2680: entries queued across the 2^32 index wrap are still pending.
TEST_F(RmaProxyQueueTest, CircularBuffer_PendingEntriesAcrossIndexWrap_IsNotEmpty) {
  cis_[2] = UINT32_MAX;
  pis_[2] = 0;
  EXPECT_FALSE(ncclRmaProxyCircularBufEmpty(ctx_.get(), 2));

  pis_[2] = 3;
  EXPECT_FALSE(ncclRmaProxyCircularBufEmpty(ctx_.get(), 2));

  cis_[2] = 3;
  EXPECT_TRUE(ncclRmaProxyCircularBufEmpty(ctx_.get(), 2));
}

TEST_F(RmaProxyQueueTest, EnqueueFull_SinglePutUsesItsTargetRank) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.putSignal.targetRank = 3;
  pis_[comm_->rank] = kQueueSize;

  EXPECT_FALSE(ncclRmaProxyEnqueueFull(ctx_.get(), &desc));

  pis_[3] = kQueueSize;
  EXPECT_TRUE(ncclRmaProxyEnqueueFull(ctx_.get(), &desc));
}

TEST_F(RmaProxyQueueTest, EnqueueFull_GroupPutUsesTheLocalRank) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  pis_[3] = kQueueSize;

  EXPECT_FALSE(ncclRmaProxyEnqueueFull(ctx_.get(), &desc));

  pis_[comm_->rank] = kQueueSize;
  EXPECT_TRUE(ncclRmaProxyEnqueueFull(ctx_.get(), &desc));
}

TEST_F(RmaProxyQueueTest, EnqueueFull_WaitAndPersistentDescriptorsAreUnbounded) {
  ncclKernelPlan plan{};
  ncclRmaProxyDesc wait{};
  wait.rmaDescType = ncclRmaDescTypeWaitSignal;
  ncclRmaProxyDesc persistentPut{};
  persistentPut.rmaDescType = ncclRmaDescTypePutSignal;
  persistentPut.putSignal.targetRank = 3;
  persistentPut.persistPlan = &plan;
  ncclRmaProxyDesc capturedPut{};
  capturedPut.rmaDescType = ncclRmaDescTypePutSignal;
  capturedPut.putSignal.targetRank = 3;
  capturedPut.captured = true;
  pis_[comm_->rank] = kQueueSize;
  pis_[3] = kQueueSize;

  EXPECT_FALSE(ncclRmaProxyEnqueueFull(ctx_.get(), &wait));
  EXPECT_FALSE(ncclRmaProxyEnqueueFull(ctx_.get(), &persistentPut));
  EXPECT_FALSE(ncclRmaProxyEnqueueFull(ctx_.get(), &capturedPut));
}

TEST_F(RmaProxyQueueTest, EnqueueFull_UnknownDescriptorTypeIsTreatedAsUnbounded) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = static_cast<ncclRmaDescType_t>(99);
  std::fill(pis_.begin(), pis_.end(), kQueueSize);

  EXPECT_FALSE(ncclRmaProxyEnqueueFull(ctx_.get(), &desc));
}

TEST_F(RmaProxyQueueTest, EnqueueNonPersistent_FullQueueIsRejectedWithoutPublishing) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.putSignal.targetRank = 2;
  pis_[2] = kQueueSize;

  EXPECT_EQ(ncclInternalError,
            ncclRmaProxyEnqueueNonPersistentDesc(ctx_.get(), 2, &desc));
  EXPECT_EQ(nullptr, circular_[2 * kQueueSize]);
  EXPECT_EQ(kQueueSize, pis_[2]);
}

TEST_F(RmaProxyQueueTest, EnqueueDesc_FullQueueRetriesAfterConsumerAdvances) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.putSignal.targetRank = 3;
  pis_[3] = kQueueSize;
  cis_[3] = 0;
  ncclRmaProxyDesc* submitted = &desc;
  FullQueueConsumerAdvance advance(&cis_[3], 0, kQueueSize);

  ncclResult_t result = ncclRmaProxyEnqueueDesc(ctx_.get(), &submitted);
  advance.Wait();

  ASSERT_EQ(ncclSuccess, result);
  EXPECT_FALSE(advance.timedOut());
  EXPECT_EQ(1, advance.fullReads());
  EXPECT_EQ(nullptr, submitted);
  EXPECT_EQ(&desc, circular_[3 * kQueueSize]);
  EXPECT_EQ(static_cast<uint32_t>(kQueueSize + 1), pis_[3]);
  EXPECT_EQ(static_cast<uint32_t>(kQueueSize), cis_[3]);
}

TEST_F(RmaProxyQueueTest, EnqueueDesc_NonPersistentPutPublishesAtProducerSlot) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.putSignal.targetRank = 3;
  pis_[3] = 9;
  cis_[3] = 4;
  ncclRmaProxyDesc* submitted = &desc;

  ASSERT_EQ(ncclSuccess, ncclRmaProxyEnqueueDesc(ctx_.get(), &submitted));

  EXPECT_EQ(nullptr, submitted);
  EXPECT_EQ(&desc, circular_[3 * kQueueSize + 1]);
  EXPECT_EQ(10u, pis_[3]);
}

TEST_F(RmaProxyQueueTest, EnqueueDesc_NonPersistentGroupPublishesOnTheLocalRank) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  pis_[comm_->rank] = 2;
  ncclRmaProxyDesc* submitted = &desc;

  ASSERT_EQ(ncclSuccess, ncclRmaProxyEnqueueDesc(ctx_.get(), &submitted));

  EXPECT_EQ(nullptr, submitted);
  EXPECT_EQ(&desc, circular_[comm_->rank * kQueueSize + 2]);
  EXPECT_EQ(3u, pis_[comm_->rank]);
}

TEST_F(RmaProxyQueueTest, EnqueueDesc_PersistentPutAppendsAndMarksValid) {
  ncclKernelPlan plan{};
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.putSignal.targetRank = 3;
  desc.persistPlan = &plan;
  ncclRmaProxyDesc* submitted = &desc;

  ASSERT_EQ(ncclSuccess, ncclRmaProxyEnqueueDesc(ctx_.get(), &submitted));

  EXPECT_EQ(nullptr, submitted);
  EXPECT_EQ(&desc, ncclIntruQueueHead(&persistent_[3]));
  EXPECT_EQ(&desc, persistent_[3].tail);
  EXPECT_TRUE(desc.persistDescValid);
}

TEST_F(RmaProxyQueueTest, EnqueueDesc_CapturedWaitAppendsOnTheLocalRank) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypeWaitSignal;
  desc.captured = true;
  ncclRmaProxyDesc* submitted = &desc;

  ASSERT_EQ(ncclSuccess, ncclRmaProxyEnqueueDesc(ctx_.get(), &submitted));

  EXPECT_EQ(nullptr, submitted);
  EXPECT_EQ(&desc, ncclIntruQueueHead(&persistent_[comm_->rank]));
  EXPECT_TRUE(desc.persistDescValid);
}

TEST_F(RmaProxyQueueTest, EnqueueDesc_UnknownDescriptorTypeIsRejectedWithoutTransfer) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = static_cast<ncclRmaDescType_t>(99);
  ncclRmaProxyDesc* submitted = &desc;

  EXPECT_EQ(ncclInternalError, ncclRmaProxyEnqueueDesc(ctx_.get(), &submitted));
  EXPECT_EQ(&desc, submitted);
}

// ---------------------------------------------------------------------------
// Stream-memory-operation parameter construction.
// ---------------------------------------------------------------------------

// Known gap: the 64-bit stream operations below write descriptor sequences
// through the union's 32-bit `value` member. Keep active expectations within
// UINT32_MAX until production writes `value64`; otherwise zero-initialization
// masks truncation when the tests read the overlapping 64-bit member.

class RmaProxyParamsTest : public ::testing::Test {
protected:
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclRmaProxyCtx> ctx_;
  std::vector<uint64_t> signalsHost_;
  std::vector<uint64_t> signalsDev_;

  void SetUp() override {
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = 4;
    ctx_ = std::make_unique<ncclRmaProxyCtx>();
    ctx_->comm = comm_.get();
    signalsHost_.assign(12, 0);
    signalsDev_.assign(12, 0);
    ctx_->signalsHost = signalsHost_.data();
    ctx_->signalsDev = signalsDev_.data();
  }
};

TEST_F(RmaProxyParamsTest, PutStart_WritesTheReadySequence) {
  uint64_t ready = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.readySeqDev = &ready;
  desc.opSeq = 37;
  hipStreamBatchMemOpParams params{};
  params.writeValue.flags = ~0u;

  EXPECT_EQ(1, ncclRmaProxyPutStartNumOps(false));
  EXPECT_EQ(1, ncclRmaProxyPutStartNumOps(true));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutStartParams(&desc, &params));
  ExpectWriteValue(params, 0, reinterpret_cast<hipDeviceptr_t>(&ready), 37);
}

TEST_F(RmaProxyParamsTest, PutStart_NonPutDescriptorIsRejected) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypeWaitSignal;
  hipStreamBatchMemOpParams params{};

  EXPECT_EQ(ncclInternalError, ncclRmaProxyPutStartParams(&desc, &params));
}

TEST_F(RmaProxyParamsTest, PutDone_NonPersistentWaitsForTheDoneSequence) {
  uint64_t done = 0;
  uint64_t untouched = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.doneSeqDev = &done;
  desc.opSeq = 41;
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[0].waitValue.flags = ~0u;
  params[1].waitValue.operation = hipStreamMemOpWaitValue64;
  params[1].waitValue.address = reinterpret_cast<hipDeviceptr_t>(&untouched);
  params[1].waitValue.value64 = 71;
  params[1].waitValue.flags = 7;

  EXPECT_EQ(1, ncclRmaProxyPutDoneNumOps(false));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutDoneParams(&desc, params.data()));
  ExpectWaitValue(params[0], 0, reinterpret_cast<hipDeviceptr_t>(&done), 41);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(&untouched), 71, 7);
}

TEST_F(RmaProxyParamsTest, PutDone_PersistentWaitsThenResetsTheDoneSequence) {
  uint64_t done = 0;
  ncclKernelPlan plan{};
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.doneSeqDev = &done;
  desc.opSeq = 43;
  desc.persistPlan = &plan;
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[0].waitValue.flags = ~0u;
  params[1].writeValue.value = ~0u;
  params[1].writeValue.flags = ~0u;

  EXPECT_EQ(2, ncclRmaProxyPutDoneNumOps(true));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutDoneParams(&desc, params.data()));
  ExpectWaitValue(params[0], 0, reinterpret_cast<hipDeviceptr_t>(&done), 43);
  ExpectWriteValue(params[1], 1, reinterpret_cast<hipDeviceptr_t>(&done), 0);
}

TEST_F(RmaProxyParamsTest, PutDone_CapturedDescriptorAlsoResetsTheDoneSequence) {
  uint64_t done = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  desc.doneSeqDev = &done;
  desc.opSeq = 47;
  desc.captured = true;
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[1].writeValue.value = ~0u;
  params[1].writeValue.flags = ~0u;

  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutDoneParams(&desc, params.data()));
  ExpectWriteValue(params[1], 1, reinterpret_cast<hipDeviceptr_t>(&done), 0);
}

TEST_F(RmaProxyParamsTest, PutDone_NonPutDescriptorIsRejected) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  hipStreamBatchMemOpParams params{};

  EXPECT_EQ(ncclInternalError, ncclRmaProxyPutDoneParams(&desc, &params));
}

TEST_F(RmaProxyParamsTest, GroupStart_WritesTheSharedReadySequence) {
  uint64_t ready = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  desc.readySeqDev = &ready;
  desc.opSeq = 53;
  hipStreamBatchMemOpParams params{};
  params.writeValue.flags = ~0u;

  EXPECT_EQ(1, ncclRmaProxyPutGroupStartNumOps(false));
  EXPECT_EQ(1, ncclRmaProxyPutGroupStartNumOps(true));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutGroupStartParams(&desc, &params));
  ExpectWriteValue(params, 0, reinterpret_cast<hipDeviceptr_t>(&ready), 53);
}

TEST_F(RmaProxyParamsTest, GroupStart_NonGroupDescriptorIsRejected) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  hipStreamBatchMemOpParams params{};

  EXPECT_EQ(ncclInternalError, ncclRmaProxyPutGroupStartParams(&desc, &params));
}

TEST_F(RmaProxyParamsTest, GroupDone_NonPersistentWaitsForTheSharedDoneSequence) {
  uint64_t done = 0;
  uint64_t untouched = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  desc.doneSeqDev = &done;
  desc.opSeq = 57;
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[0].waitValue.flags = ~0u;
  params[1].waitValue.operation = hipStreamMemOpWaitValue64;
  params[1].waitValue.address = reinterpret_cast<hipDeviceptr_t>(&untouched);
  params[1].waitValue.value64 = 71;
  params[1].waitValue.flags = 7;

  EXPECT_EQ(1, ncclRmaProxyPutGroupDoneNumOps(false));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutGroupDoneParams(&desc, params.data()));
  ExpectWaitValue(params[0], 0, reinterpret_cast<hipDeviceptr_t>(&done), 57);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(&untouched), 71, 7);
}

TEST_F(RmaProxyParamsTest, GroupDone_PersistentWaitsThenResetsTheSharedDoneSequence) {
  uint64_t done = 0;
  ncclKernelPlan plan{};
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  desc.doneSeqDev = &done;
  desc.opSeq = 59;
  desc.persistPlan = &plan;
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[0].waitValue.flags = ~0u;
  params[1].writeValue.value = ~0u;
  params[1].writeValue.flags = ~0u;

  EXPECT_EQ(1, ncclRmaProxyPutGroupDoneNumOps(false));
  EXPECT_EQ(2, ncclRmaProxyPutGroupDoneNumOps(true));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutGroupDoneParams(&desc, params.data()));
  ExpectWaitValue(params[0], 0, reinterpret_cast<hipDeviceptr_t>(&done), 59);
  ExpectWriteValue(params[1], 1, reinterpret_cast<hipDeviceptr_t>(&done), 0);
}

TEST_F(RmaProxyParamsTest, GroupDone_CapturedDescriptorAlsoResetsTheSharedDoneSequence) {
  uint64_t done = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignalGroup;
  desc.doneSeqDev = &done;
  desc.opSeq = 61;
  desc.captured = true;
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[1].writeValue.value = ~0u;
  params[1].writeValue.flags = ~0u;

  ASSERT_EQ(ncclSuccess, ncclRmaProxyPutGroupDoneParams(&desc, params.data()));
  ExpectWriteValue(params[1], 1, reinterpret_cast<hipDeviceptr_t>(&done), 0);
}

TEST_F(RmaProxyParamsTest, GroupDone_NonGroupDescriptorIsRejected) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  hipStreamBatchMemOpParams params{};

  EXPECT_EQ(ncclInternalError, ncclRmaProxyPutGroupDoneParams(&desc, &params));
}

TEST_F(RmaProxyParamsTest, Wait_NonPersistentAccumulatesEachSignalSlot) {
  std::array<int, 2> peers{2, 1};
  std::array<int, 2> nsignals{3, 7};
  std::array<int, 2> signalIdxs{1, 2};
  const size_t firstSlot = ncclRmaSignalSlot(comm_->nRanks, signalIdxs[0], peers[0]);
  const size_t secondSlot = ncclRmaSignalSlot(comm_->nRanks, signalIdxs[1], peers[1]);
  signalsHost_[firstSlot] = 10;
  signalsHost_[secondSlot] = 20;

  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypeWaitSignal;
  desc.waitSignal.npeers = peers.size();
  desc.waitSignal.waitPeers = peers.data();
  desc.waitSignal.waitSignals = nsignals.data();
  desc.waitSignal.waitSignalIdxs = signalIdxs.data();
  std::array<hipStreamBatchMemOpParams, 2> params{};
  params[0].waitValue.flags = ~0u;
  params[1].waitValue.flags = ~0u;

  EXPECT_EQ(2, ncclRmaProxyWaitNumStreamOps(&desc));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyWaitParams(ctx_.get(), &desc, params.data()));

  EXPECT_EQ(13u, signalsHost_[firstSlot]);
  EXPECT_EQ(27u, signalsHost_[secondSlot]);
  ExpectWaitValue(params[0], 0,
                  reinterpret_cast<hipDeviceptr_t>(&signalsDev_[firstSlot]), 13);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(&signalsDev_[secondSlot]), 27);
}

TEST_F(RmaProxyParamsTest, Wait_CapturedDescriptorSignalsWaitsAndResets) {
  uint64_t ready = 0;
  uint64_t done = 0;
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypeWaitSignal;
  desc.readySeqDev = &ready;
  desc.doneSeqDev = &done;
  desc.opSeq = 61;
  desc.captured = true;
  std::array<hipStreamBatchMemOpParams, 3> params{};
  params[0].writeValue.flags = ~0u;
  params[1].waitValue.flags = ~0u;
  params[2].writeValue.value = ~0u;
  params[2].writeValue.flags = ~0u;

  EXPECT_EQ(3, ncclRmaProxyWaitNumStreamOps(&desc));
  ASSERT_EQ(ncclSuccess, ncclRmaProxyWaitParams(ctx_.get(), &desc, params.data()));
  ExpectWriteValue(params[0], 0,
                   reinterpret_cast<hipDeviceptr_t>(&ready), 61);
  ExpectWaitValue(params[1], 1,
                  reinterpret_cast<hipDeviceptr_t>(&done), 61);
  ExpectWriteValue(params[2], 2,
                   reinterpret_cast<hipDeviceptr_t>(&done), 0);
}

TEST_F(RmaProxyParamsTest, Wait_NonWaitDescriptorIsRejected) {
  ncclRmaProxyDesc desc{};
  desc.rmaDescType = ncclRmaDescTypePutSignal;
  hipStreamBatchMemOpParams params{};

  EXPECT_EQ(ncclInternalError, ncclRmaProxyWaitParams(ctx_.get(), &desc, &params));
}

// ---------------------------------------------------------------------------
// Persistent-descriptor reclaim.
// ---------------------------------------------------------------------------

class RmaProxyReclaimTest : public ::testing::Test {
protected:
  static constexpr int kNRanks = 3;
  static constexpr int kContexts = 3;

  struct ContextStorage {
    ncclRmaProxyCtx ctx{};
    std::array<ncclIntruQueue<ncclRmaProxyDesc, &ncclRmaProxyDesc::next>, kNRanks>
        persistent{};

    void Init(ncclComm* comm) {
      ctx.comm = comm;
      ctx.persistentQueues = persistent.data();
      for (auto& queue : persistent) ncclIntruQueueConstruct(&queue);
    }
  };

  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclKernelPlan> targetPlan_;
  std::unique_ptr<ncclKernelPlan> otherPlan_;
  std::array<ContextStorage, kContexts> contexts_;
  std::array<void*, kContexts> contextPtrs_{};

  void SetUp() override {
    ResetRmaProxyHeapFake();
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = kNRanks;
    targetPlan_ = std::make_unique<ncclKernelPlan>();
    otherPlan_ = std::make_unique<ncclKernelPlan>();

    for (int i = 0; i < kContexts; i++) {
      contexts_[i].Init(comm_.get());
      contextPtrs_[i] = &contexts_[i].ctx;
    }
    comm_->rmaState.rmaProxyState.comm = comm_.get();
    comm_->rmaState.rmaProxyState.rmaProxyCtxCount = kContexts;
    comm_->rmaState.rmaProxyState.rmaProxyCtxs = contextPtrs_.data();
  }

  void TearDown() override {
    for (auto& storage : contexts_) {
      for (auto& queue : storage.persistent) {
        while (!ncclIntruQueueEmpty(&queue)) {
          ncclRmaProxyDesc* desc = ncclIntruQueueDequeue(&queue);
          std::free(desc);
        }
      }
    }
  }

  ncclRmaProxyDesc* Append(int context, int peer, ncclKernelPlan* plan) {
    auto* desc = static_cast<ncclRmaProxyDesc*>(std::calloc(1, sizeof(ncclRmaProxyDesc)));
    EXPECT_NE(nullptr, desc);
    if (desc == nullptr) return nullptr;
    desc->rmaDescType = ncclRmaDescTypePutSignal;
    desc->persistPlan = plan;
    ncclIntruQueueEnqueue(&contexts_[context].persistent[peer], desc);
    return desc;
  }
};

TEST_F(RmaProxyReclaimTest, ReclaimPersistDescs_RemovesOnlyTheRequestedPlansDescriptors) {
  ncclRmaProxyDesc* firstTarget = Append(0, 1, targetPlan_.get());
  ncclRmaProxyDesc* middleTarget = Append(0, 1, targetPlan_.get());
  ncclRmaProxyDesc* firstOther = Append(0, 1, otherPlan_.get());
  ncclRmaProxyDesc* betweenTarget = Append(0, 1, targetPlan_.get());
  ncclRmaProxyDesc* secondOther = Append(0, 1, otherPlan_.get());
  ncclRmaProxyDesc* lastTarget = Append(0, 1, targetPlan_.get());
  ncclRmaProxyDesc* otherContextTarget = Append(2, 2, targetPlan_.get());
  ASSERT_NE(nullptr, firstTarget);
  ASSERT_NE(nullptr, firstOther);
  ASSERT_NE(nullptr, middleTarget);
  ASSERT_NE(nullptr, secondOther);
  ASSERT_NE(nullptr, betweenTarget);
  ASSERT_NE(nullptr, lastTarget);
  ASSERT_NE(nullptr, otherContextTarget);
  contextPtrs_[1] = nullptr;

  ASSERT_EQ(ncclSuccess,
            ncclRmaProxyReclaimPersistDescs(&comm_->rmaState.rmaProxyState,
                                            targetPlan_.get()));

  ASSERT_EQ(firstOther, ncclIntruQueueHead(&contexts_[0].persistent[1]));
  ASSERT_EQ(secondOther, firstOther->next);
  EXPECT_EQ(nullptr, secondOther->next);
  EXPECT_EQ(secondOther, contexts_[0].persistent[1].tail);
  EXPECT_EQ(nullptr, ncclIntruQueueHead(&contexts_[2].persistent[2]));
  EXPECT_EQ(nullptr, contexts_[2].persistent[2].tail);
  ASSERT_EQ(5u, g_rmaProxyFreeCalls.size());
  EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), firstTarget));
  EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), middleTarget));
  EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), betweenTarget));
  EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), lastTarget));
  EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), otherContextTarget));
}

TEST_F(RmaProxyReclaimTest, ReclaimPlan_DisconnectedProxyReturnsWithoutPausing) {
  comm_->rmaState.rmaProxyState.connected = false;
  comm_->rmaState.rmaProxyState.rmaProgress = 7;

  EXPECT_EQ(ncclSuccess,
            ncclRmaProxyReclaimPlan(comm_.get(), targetPlan_.get()));
  EXPECT_EQ(7, comm_->rmaState.rmaProxyState.rmaProgress);
}

TEST_F(RmaProxyReclaimTest, ReclaimPlan_ConnectedProxyPausesReclaimsAndResumes) {
  constexpr auto kCoordinationTimeout = std::chrono::seconds(2);
  constexpr auto kPreAcknowledgmentObservation = std::chrono::milliseconds(100);
  ncclRmaProxyState* state = &comm_->rmaState.rmaProxyState;
  state->connected = true;
  state->rmaProgress = 1;
  ncclRmaProxyDesc* reclaimed = Append(0, 2, targetPlan_.get());
  ASSERT_NE(nullptr, reclaimed);

  std::atomic<bool> proxyReady{false};
  std::atomic<bool> pauseObserved{false};
  std::atomic<bool> pauseAcknowledged{false};
  std::atomic<bool> allowPauseAcknowledgment{false};
  std::atomic<bool> abortCoordination{false};
  std::atomic<bool> reclaimWorkerReady{false};
  std::atomic<bool> startReclaim{false};
  std::atomic<bool> reclaimFinished{false};
  std::atomic<bool> freedBeforePauseAcknowledgment{false};
  bool pauseWaitTimedOut = false;
  bool acknowledgmentWaitTimedOut = false;
  bool reclaimStartWaitTimedOut = false;
  bool resumeWaitTimedOut = false;
  bool resumeObserved = false;
  std::mutex coordinationMutex;
  std::condition_variable coordinationCondition;
  // Set under coordinationMutex: an unlocked store+notify can land after a waiter's predicate check.
  auto publish = [&](std::atomic<bool>& flag) {
    {
      std::lock_guard<std::mutex> lock(coordinationMutex);
      flag.store(true, std::memory_order_release);
    }
    coordinationCondition.notify_all();
  };
  // The proxy loop also reads reclaimFinished under state->mutex, so cycle that lock before notifying state->cond.
  auto publishToProxy = [&](std::atomic<bool>& flag) {
    publish(flag);
    {
      std::lock_guard<std::mutex> lock(state->mutex);
    }
    state->cond.notify_all();
  };

  ScopedHook freeObserver(g_rmaProxyFreeObserver, [&](void* allocation) {
    if (allocation != reclaimed) return;
    if (!pauseAcknowledged.load(std::memory_order_acquire)) {
      publish(freedBeforePauseAcknowledgment);
    }
  });

  std::thread proxy([&] {
    std::unique_lock<std::mutex> lock(state->mutex);
    publish(proxyReady);
    while (state->rmaProgress != 2 &&
           !reclaimFinished.load(std::memory_order_acquire)) {
      if (state->cond.wait_for(lock, kCoordinationTimeout) ==
          std::cv_status::timeout) {
        pauseWaitTimedOut = true;
        // Release a UUT that waited for an acknowledgment without first
        // publishing its pause request, then remain available for a late
        // request so test cleanup cannot strand the caller.
        state->rmaProgress = 0;
        state->cond.notify_one();
      }
    }
    if (state->rmaProgress != 2) return;

    publish(pauseObserved);
    {
      std::unique_lock<std::mutex> coordinationLock(coordinationMutex);
      acknowledgmentWaitTimedOut = !coordinationCondition.wait_for(
          coordinationLock, kCoordinationTimeout, [&] {
            return allowPauseAcknowledgment.load(std::memory_order_acquire);
          });
    }

    state->rmaProgress = 0;
    pauseAcknowledged.store(true, std::memory_order_release);
    state->cond.notify_one();
    const auto resumeDeadline = std::chrono::steady_clock::now() +
                                kCoordinationTimeout;
    while (state->rmaProgress != 1) {
      if (state->cond.wait_until(lock, resumeDeadline) ==
          std::cv_status::timeout) {
        resumeWaitTimedOut = true;
        break;
      }
    }
    resumeObserved = !resumeWaitTimedOut && state->rmaProgress == 1;
  });

  bool proxyStarted = false;
  {
    std::unique_lock<std::mutex> lock(coordinationMutex);
    proxyStarted = coordinationCondition.wait_for(lock, kCoordinationTimeout, [&] {
      return proxyReady.load(std::memory_order_acquire);
    });
  }
  if (!proxyStarted) {
    publish(abortCoordination);
    publish(allowPauseAcknowledgment);
    publishToProxy(reclaimFinished);
    proxy.join();
    FAIL() << "proxy helper did not start before the coordination deadline";
  }

  ncclResult_t result = ncclInternalError;
  std::thread reclaim([&] {
    {
      std::unique_lock<std::mutex> lock(coordinationMutex);
      reclaimWorkerReady.store(true, std::memory_order_release);
      coordinationCondition.notify_all();
      reclaimStartWaitTimedOut = !coordinationCondition.wait_for(
          lock, kCoordinationTimeout, [&] {
            return startReclaim.load(std::memory_order_acquire) ||
                   abortCoordination.load(std::memory_order_acquire);
          });
    }
    if (reclaimStartWaitTimedOut ||
        abortCoordination.load(std::memory_order_acquire)) {
      publishToProxy(reclaimFinished);
      return;
    }
    result = ncclRmaProxyReclaimPlan(comm_.get(), targetPlan_.get());
    publishToProxy(reclaimFinished);
  });

  bool reclaimWorkerStarted = false;
  {
    std::unique_lock<std::mutex> lock(coordinationMutex);
    reclaimWorkerStarted = coordinationCondition.wait_for(
        lock, kCoordinationTimeout, [&] {
          return reclaimWorkerReady.load(std::memory_order_acquire);
        });
    startReclaim.store(true, std::memory_order_release);
  }
  coordinationCondition.notify_all();
  if (!reclaimWorkerStarted) {
    // The reclaim worker publishes reclaimFinished on both exits; doing it here strands it inside the UUT.
    publish(abortCoordination);
    publish(allowPauseAcknowledgment);
    reclaim.join();
    proxy.join();
    FAIL() << "reclaim worker did not start before the coordination deadline";
  }

  bool coordinationSettled = false;
  bool reclaimCompletedBeforeAcknowledgment = false;
  {
    std::unique_lock<std::mutex> lock(coordinationMutex);
    coordinationSettled = coordinationCondition.wait_for(
        lock, kCoordinationTimeout, [&] {
          return pauseObserved.load(std::memory_order_acquire) ||
                 reclaimFinished.load(std::memory_order_acquire);
        });
    if (pauseObserved.load(std::memory_order_acquire)) {
      coordinationCondition.wait_for(lock, kPreAcknowledgmentObservation, [&] {
        return freedBeforePauseAcknowledgment.load(std::memory_order_acquire) ||
               reclaimFinished.load(std::memory_order_acquire);
      });
      reclaimCompletedBeforeAcknowledgment =
          reclaimFinished.load(std::memory_order_acquire);
    }
    allowPauseAcknowledgment.store(true, std::memory_order_release);
  }
  coordinationCondition.notify_all();
  if (!coordinationSettled) {
    publish(abortCoordination);
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      state->rmaProgress = 0;
    }
    state->cond.notify_all();
  }

  reclaim.join();
  proxy.join();

  EXPECT_EQ(ncclSuccess, result);
  EXPECT_TRUE(coordinationSettled);
  EXPECT_TRUE(pauseObserved.load(std::memory_order_acquire));
  EXPECT_TRUE(pauseAcknowledged.load(std::memory_order_acquire));
  EXPECT_FALSE(pauseWaitTimedOut);
  EXPECT_FALSE(acknowledgmentWaitTimedOut);
  EXPECT_FALSE(reclaimStartWaitTimedOut);
  EXPECT_FALSE(reclaimCompletedBeforeAcknowledgment);
  EXPECT_FALSE(freedBeforePauseAcknowledgment.load(std::memory_order_acquire));
  EXPECT_TRUE(resumeObserved);
  EXPECT_FALSE(resumeWaitTimedOut);
  EXPECT_EQ(1, state->rmaProgress);
  EXPECT_EQ(nullptr, ncclIntruQueueHead(&contexts_[0].persistent[2]));
  EXPECT_EQ(1, freeObserver.calls);
  ASSERT_EQ(1u, g_rmaProxyFreeCalls.size());
  EXPECT_EQ(1, std::count(g_rmaProxyFreeCalls.begin(), g_rmaProxyFreeCalls.end(), reclaimed));
}

}  // namespace
