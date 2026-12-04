/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/gin/gin_host_proxy.cc, the GIN proxy backend over an RMA plugin, and the
// versioned GPU-context writers in src/gin/proxy_gpucontext/. The RMA plugin and the device allocators are
// seamed in this TU, HIP and logging come from the shared fakes; GFDs are posted straight into the host-side queues.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "nccl.h"
#include "alloc.h"

// Device allocators: host memory standing in for GPU buffers, each tagged with the allocator that made it.
namespace {
struct AllocCall {
  std::string kind;
  size_t bytes;
};

struct FakeMem {
  std::map<void*, std::string> live;
  std::vector<AllocCall> calls;
  int failAt = -1;  // index into calls that returns an error
  int memcpyCalls = 0;
  ncclResult_t memcpyResult = ncclSuccess;

  bool Record(const std::string& kind, size_t bytes) {
    calls.push_back({kind, bytes});
    return static_cast<int>(calls.size()) - 1 != failAt;
  }
  void* Alloc(const std::string& kind, size_t bytes) {
    void* p = std::calloc(1, bytes ? bytes : 1);
    live[p] = kind;
    return p;
  }
  // kinds: the allocators whose memory this free may release.
  ncclResult_t Free(void* p, std::initializer_list<const char*> kinds) {
    if (p == nullptr) return ncclSuccess;
    auto it = live.find(p);
    if (it == live.end()) {
      ADD_FAILURE() << "double free or foreign pointer " << p;
      return ncclInternalError;
    }
    if (std::find(kinds.begin(), kinds.end(), it->second) == kinds.end()) {
      ADD_FAILURE() << it->second << " memory " << p << " released by the wrong free";
      return ncclInternalError;
    }
    live.erase(it);
    std::free(p);
    return ncclSuccess;
  }
  void Reset() {
    for (auto& [p, kind] : live) std::free(p);
    *this = FakeMem{};
  }
};
FakeMem g_mem;
}  // namespace

ncclResult_t FakeCuMemAlloc(void** ptr, hipMemGenericAllocationHandle_t*, hipMemAllocationHandleType, size_t size,
                            struct ncclMemManager* = nullptr) {
  if (!g_mem.Record("cuMem", size)) return ncclUnhandledCudaError;
  *ptr = g_mem.Alloc("cuMem", size);
  std::memset(*ptr, 0xff, size);  // like fresh device memory, not pre-zeroed
  return ncclSuccess;
}

template <typename T>
ncclResult_t FakeCudaCalloc(T** ptr, size_t nelem) {
  if (!g_mem.Record("cudaCalloc", nelem * ncclSizeOfT<T>())) return ncclUnhandledCudaError;
  *ptr = static_cast<T*>(g_mem.Alloc("cudaCalloc", nelem * ncclSizeOfT<T>()));
  return ncclSuccess;
}

// ncclCudaFree hands a cuMem buffer to ncclCuMemFree, but only while cuMem is enabled.
template <typename T>
ncclResult_t FakeCudaFree(T* ptr, struct ncclMemManager*) {
  if (ncclCuMemEnable()) return g_mem.Free((void*)ptr, {"cudaCalloc", "cuMem"});
  return g_mem.Free((void*)ptr, {"cudaCalloc"});
}

template <typename T>
ncclResult_t FakeCudaMemcpy(T* dst, T* src, size_t nelem) {
  g_mem.memcpyCalls++;
  if (g_mem.memcpyResult != ncclSuccess) return g_mem.memcpyResult;
  std::memcpy((void*)dst, (void*)src, nelem * ncclSizeOfT<T>());
  return ncclSuccess;
}

// src/misc/rocmwrap.cc owns it; allocMemCPUAccessible takes the host cuMem arm while it reports 1.
int g_ginCuMemHostEnable = 0;
int ncclCuMemHostEnable() { return g_ginCuMemHostEnable; }

ncclResult_t FakeCuMemHostAlloc(void** ptr, hipMemGenericAllocationHandle_t*, size_t size) {
  if (!g_mem.Record("cuMemHost", size)) return ncclUnhandledCudaError;
  *ptr = g_mem.Alloc("cuMemHost", size);
  std::memset(*ptr, 0xff, size);
  return ncclSuccess;
}

ncclResult_t FakeCuMemHostFree(void* ptr) { return g_mem.Free(ptr, {"cuMemHost"}); }

// Before gdrwrap.h, so the real allocMemCPUAccessible/freeMemCPUAccessible templates reach these seams.
#define ncclCuMemAlloc FakeCuMemAlloc
#undef ncclCuMemHostAlloc
#define ncclCuMemHostAlloc FakeCuMemHostAlloc
#define ncclCuMemHostFree FakeCuMemHostFree
#undef ncclCudaCalloc
#define ncclCudaCalloc(ptr, nelem, ...) FakeCudaCalloc(ptr, nelem)
#define ncclCudaFree FakeCudaFree
#define ncclCudaMemcpy FakeCudaMemcpy

#include "gdrwrap.h"
#include "comm.h"
#include "plugin/nccl_rma.h"
#include "gin/gin_host_proxy.h"
#include "gin/proxy_gpucontext/gpucontext.h"

#include "../../common/LogCapture.hpp"
#include "ScopedHook.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/rccl_mseg_fakes.h"
#include "fakes/rma_vtable_fake.h"

using RcclUnitTesting::CaptureLog;
using RcclUnitTesting::LogHas;

// src/init.cc owns it; no shared fake defines it.
gdr_t ncclGdrCopy = nullptr;

#include "fakes/param_redirect.h"
// src/misc/rocmwrap.cc's param, which fakes/rocmwrap_fakes.cc does not define yet.
NCCL_PARAM(DmaBufEnable, "DMABUF_ENABLE", 1);
// CreateContext's error paths destroy the partial context; Create() records its host allocations to check that
// none survives a failure (and to release any that would, so one leak cannot cascade into later tests).
namespace {
bool g_trackCreate = false;
std::set<void*> g_createAllocs;
}  // namespace
template <typename T>
ncclResult_t GinTestCalloc(T** ptr, size_t nelem, const char* file, int line, const char* fn, bool log) {
  ncclResult_t res = ncclCallocDebug(ptr, nelem, file, line, fn, log);
  if (res == ncclSuccess && g_trackCreate) g_createAllocs.insert(*ptr);
  return res;
}
// Whatever the unit frees itself is not freed again, so cleanup added to those paths cannot double free.
static void GinTestFree(void* p) {
  g_createAllocs.erase(p);
  std::free(p);
}
#undef ncclCalloc
#define ncclCalloc(...) GinTestCalloc(__VA_ARGS__, __FILE__, __LINE__, __func__, true)
#define free(p) GinTestFree(p)

#include GIN_HOST_PROXY_CC_PATH
#include GPUCONTEXT_CC_PATH
#include GPUCONTEXT_V1_CC_PATH
#include GPUCONTEXT_V2_CC_PATH
#undef free

namespace {

void* const kPluginCtx = reinterpret_cast<void*>(0x10);

bool FdIsOpen(int fd) { return fcntl(fd, F_GETFD) != -1; }

// What ncclGdrInit() returns on a GDRCopy-capable AMD GPU.
gdr_t const kGdrEnabled = reinterpret_cast<gdr_t>(0x12345678L);

class GinHostProxyMicrotest : public ::testing::Test {
 protected:
  FakeRmaVtable rma_;
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  int64_t queueSizeParam_ = -1;
  int64_t pollBatchParam_ = 32;
  int64_t dmaBufEnable_ = 0;
  char handle_[NCCL_NET_HANDLE_MAXSIZE] = {};
  void* handles_[2] = {handle_, handle_};
  void* listenComm_ = nullptr;
  void* collComm_ = nullptr;
  volatile uint32_t abortFlag_ = 0;

  // The DMA-BUF exports hipMemGetHandleForAddressRange hands out, and their scripted results.
  std::deque<hipError_t> exportResults_;  // one per export; empty means success
  std::vector<size_t> exportSizes_;
  std::vector<int> exportedFds_;

  ScopedHook<int64_t(const char*, int64_t)> params_{g_loadParam, [this](const char* env, int64_t deft) -> int64_t {
    if (std::strcmp(env, "GIN_PROXY_QUEUE_SIZE") == 0) return queueSizeParam_;
    if (std::strcmp(env, "GIN_PROXY_POLL_BATCH") == 0) return pollBatchParam_;
    if (std::strcmp(env, "DMABUF_ENABLE") == 0) return dmaBufEnable_;
    return deft;
  }};
  // GIN needs symmetricSupport (gin_host.cc), which needs cuMem.
  ScopedHook<int()> cuMemEnable_{g_cuMemEnable, [] { return 1; }};
  // allocMemCPUAccessible's host arm.
  ScopedHook<hipError_t(void**, size_t, unsigned)> hostMalloc_{g_hipHostMalloc, [](void** ptr, size_t bytes, unsigned) {
    if (!g_mem.Record("hostMalloc", bytes)) return hipErrorOutOfMemory;
    *ptr = g_mem.Alloc("hostMalloc", bytes);
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void*)> hostFree_{g_hipHostFree, [](void* ptr) {
    return g_mem.Free(ptr, {"hostMalloc"}) == ncclSuccess ? hipSuccess : hipErrorInvalidValue;
  }};
  // The host arm exchanges the thread's capture mode around hipHostMalloc and
  // hipHostFree. The default fake returns g_hipAsyncOpsResult, which is
  // hipErrorInvalidValue, so Create() would fail before the allocation.
  hipStreamCaptureMode threadCaptureMode_ = hipStreamCaptureModeGlobal;
  ScopedHook<hipError_t(hipStreamCaptureMode*)> exchange_{
      g_hipThreadExchangeStreamCaptureMode, [this](hipStreamCaptureMode* mode) {
        if (mode == nullptr) return hipErrorInvalidValue;
        std::swap(*mode, threadCaptureMode_);
        return hipSuccess;
      }};
#if NCCL_CUMEM_DMABUF_EXPORT_GATE
  ScopedHook<hipError_t(void*, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long)> export_{
      g_hipMemGetHandleForAddressRange,
      [this](void* handle, hipDeviceptr_t, size_t size, hipMemRangeHandleType, unsigned long long) {
        exportSizes_.push_back(size);
        hipError_t res = hipSuccess;
        if (!exportResults_.empty()) {
          res = exportResults_.front();
          exportResults_.pop_front();
        }
        if (res != hipSuccess) return res;
        int fd = open("/dev/null", O_RDONLY);
        exportedFds_.push_back(fd);
        *static_cast<int*>(handle) = fd;
        return hipSuccess;
      }};
#endif

  void SetUp() override {
    threadCaptureMode_ = hipStreamCaptureModeGlobal;
    FakeRmaVtable::setCurrent(&rma_);
    g_mem.Reset();
    ncclGdrCopy = nullptr;
    g_ginCuMemHostEnable = 0;
    comm_->rmaState.rmaProxyState.ncclRma = &rma_.vtable;
    comm_->rmaState.rmaProxyState.rmaVersion = 16;
    ASSERT_EQ(ncclSuccess, ncclGinProxyInit(comm_.get()));
  }

  void TearDown() override {
    g_mem.Reset();
    ncclGdrCopy = nullptr;
    g_ginCuMemHostEnable = 0;
    FakeRmaVtable::setCurrent(nullptr);
  }

  ncclResult_t ListenAndConnect(int nRanks) {
    NCCLCHECK(ncclGinProxy.listen(kPluginCtx, /*dev=*/3, handle_, &listenComm_));
    return ncclGinProxy.connect(kPluginCtx, handles_, nRanks, /*rank=*/1, listenComm_, &collComm_, &abortFlag_);
  }

  void CloseAll() {
    if (collComm_) EXPECT_EQ(ncclSuccess, ncclGinProxy.closeColl(collComm_));
    if (listenComm_) EXPECT_EQ(ncclSuccess, ncclGinProxy.closeListen(listenComm_));
    collComm_ = listenComm_ = nullptr;
  }
  // Picks up plugin properties changed in rma_ after SetUp connected.
  ncclResult_t Reconnect() {
    CloseAll();
    return ListenAndConnect(/*nRanks=*/2);
  }

  ncclGinProxyCollComm* CollComm() { return static_cast<ncclGinProxyCollComm*>(collComm_); }
};

TEST_F(GinHostProxyMicrotest, Init_WithoutAnRmaBackendFails) {
  comm_->rmaState.rmaProxyState.ncclRma = nullptr;
  ncclResult_t res = ncclSuccess;
  std::string log = CaptureLog([&] { res = ncclGinProxyInit(comm_.get()); });
  EXPECT_EQ(ncclInvalidArgument, res) << log;
}

TEST_F(GinHostProxyMicrotest, Init_ForwardsThePluginEntryPointsAndVersion) {
  comm_->rmaState.rmaProxyState.rmaVersion = 15;
  ASSERT_EQ(ncclSuccess, ncclGinProxyInit(comm_.get()));
  EXPECT_STREQ("FakeRmaVtable", ncclGinProxy.name);
  EXPECT_EQ(rma_.vtable.init, ncclGinProxy.init);
  EXPECT_EQ(rma_.vtable.devices, ncclGinProxy.devices);
  EXPECT_EQ(rma_.vtable.getProperties, ncclGinProxy.getProperties);
  EXPECT_EQ(rma_.vtable.finalize, ncclGinProxy.finalize);
  EXPECT_EQ(15, ncclGinProxyVersion);
}

TEST_F(GinHostProxyMicrotest, GetGinProperties_SupportsStrongAndVaSignals) {
  ncclGinProperties_t props{};
  ASSERT_EQ(ncclSuccess, ncclGinProxy.getGinProperties(&props));
  EXPECT_TRUE(props.supportsStrongSignals);
  EXPECT_TRUE(props.supportsVASignals);
}

TEST_F(GinHostProxyMicrotest, GetGinProperties_ReportsTheDefaultBarrier) {
  ncclGinProperties_t props{};
  props.barrierOptions = NCCL_GIN_BARRIER_SIGNAL_EFFICIENT;
  ASSERT_EQ(ncclSuccess, ncclGinProxy.getGinProperties(&props));
  EXPECT_EQ(NCCL_GIN_BARRIER_DEFAULT, props.barrierOptions);
}

TEST_F(GinHostProxyMicrotest, ListenConnectClose_WrapThePluginComms) {
  rma_.maxRecvs = 4;
  ASSERT_EQ(ncclSuccess, ListenAndConnect(/*nRanks=*/2));
  EXPECT_EQ(3, rma_.listenDev);
  EXPECT_EQ(handle_, rma_.listenHandle);
  EXPECT_EQ(3, rma_.getPropertiesDev);
  EXPECT_EQ(FakeRmaVtable::kListenComm, rma_.connectListenComm);
  EXPECT_EQ(2, rma_.connectNranks);
  EXPECT_EQ(1, rma_.connectRank);
  EXPECT_EQ(&abortFlag_, rma_.connectAbortFlag);  // forwarded to the RMA plugin's connect
  ASSERT_NE(nullptr, collComm_);
  EXPECT_EQ(FakeRmaVtable::kCollComm, CollComm()->collComm);
  EXPECT_EQ(2, CollComm()->nRanks);
  EXPECT_EQ(4, CollComm()->props.maxRecvs);

  CloseAll();
  EXPECT_EQ(std::vector<void*>{FakeRmaVtable::kCollComm}, rma_.closedColls);
  EXPECT_EQ(std::vector<void*>{FakeRmaVtable::kListenComm}, rma_.closedListens);
}

TEST_F(GinHostProxyMicrotest, Listen_PluginFailureLeavesListenCommUnset) {
  rma_.listenResult = ncclSystemError;
  void* listenComm = kPluginCtx;
  EXPECT_EQ(ncclSystemError, ncclGinProxy.listen(kPluginCtx, 0, handle_, &listenComm));
  EXPECT_EQ(kPluginCtx, listenComm);
}

TEST_F(GinHostProxyMicrotest, Connect_GetPropertiesFailureSkipsConnect) {
  ASSERT_EQ(ncclSuccess, ncclGinProxy.listen(kPluginCtx, 0, handle_, &listenComm_));
  rma_.getPropertiesResult = ncclInternalError;
  void* collComm = kPluginCtx;
  EXPECT_EQ(ncclInternalError, ncclGinProxy.connect(kPluginCtx, handles_, 2, 0, listenComm_, &collComm, &abortFlag_));
  EXPECT_EQ(kPluginCtx, collComm);
  EXPECT_EQ(nullptr, rma_.connectListenComm);
  CloseAll();
}

TEST_F(GinHostProxyMicrotest, Connect_PluginFailureLeavesCollCommUnset) {
  ASSERT_EQ(ncclSuccess, ncclGinProxy.listen(kPluginCtx, 0, handle_, &listenComm_));
  rma_.connectResult = ncclRemoteError;
  void* collComm = kPluginCtx;
  EXPECT_EQ(ncclRemoteError, ncclGinProxy.connect(kPluginCtx, handles_, 2, 0, listenComm_, &collComm, &abortFlag_));
  EXPECT_EQ(kPluginCtx, collComm);
  CloseAll();
}

TEST_F(GinHostProxyMicrotest, Close_PropagatesPluginErrors) {
  ASSERT_EQ(ncclSuccess, ListenAndConnect(2));
  rma_.closeCollResult = ncclSystemError;
  rma_.closeListenResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclGinProxy.closeColl(collComm_));
  EXPECT_EQ(ncclSystemError, ncclGinProxy.closeListen(listenComm_));
  rma_.closeCollResult = rma_.closeListenResult = ncclSuccess;
  CloseAll();
}

TEST_F(GinHostProxyMicrotest, FlushesAllPutsOnAnySignal_ReportsThePluginProperty) {
  ASSERT_EQ(ncclSuccess, ListenAndConnect(2));
  bool flushesAll = false;
  rma_.flushesAll = true;
  ASSERT_EQ(ncclSuccess, ncclGinProxyFlushesAllPutsOnAnySignal(collComm_, &flushesAll));
  EXPECT_TRUE(flushesAll);
  rma_.flushesAll = false;
  ASSERT_EQ(ncclSuccess, ncclGinProxyFlushesAllPutsOnAnySignal(collComm_, &flushesAll));
  EXPECT_FALSE(flushesAll);
  rma_.getRmaPropertiesResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, ncclGinProxyFlushesAllPutsOnAnySignal(collComm_, &flushesAll));
  CloseAll();
}

class GinHostProxyRegMrMicrotest : public GinHostProxyMicrotest {
 protected:
  char buf_[100] = {};
  void* mhandle_ = nullptr;
  void* ginHandle_ = nullptr;

  void SetUp() override {
    GinHostProxyMicrotest::SetUp();
    rma_.ptrSupport |= NCCL_PTR_DMABUF;
    ASSERT_EQ(ncclSuccess, ListenAndConnect(2));
    dmaBufEnable_ = 1;
  }
  void TearDown() override {
    CloseAll();
    GinHostProxyMicrotest::TearDown();
  }
  ncclResult_t Reg(int type) {
    return ncclGinProxy.regMrSym(collComm_, buf_, sizeof(buf_), type, /*mrFlags=*/7, &mhandle_, &ginHandle_);
  }
};

TEST_F(GinHostProxyRegMrMicrotest, Host_RegistersPlainWithoutDmaBuf) {
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_HOST));
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(FakeRmaVtable::kCollComm, rma_.regs[0].collComm);
  EXPECT_EQ(buf_, rma_.regs[0].addr);
  EXPECT_EQ(sizeof(buf_), rma_.regs[0].size);
  EXPECT_EQ(NCCL_PTR_HOST, rma_.regs[0].type);
  EXPECT_EQ(7u, rma_.regs[0].mrFlags);
  EXPECT_EQ(-1, rma_.regs[0].fd);
  EXPECT_EQ(rma_.regs[0].mhandle, mhandle_);
  EXPECT_EQ(mhandle_, ginHandle_);
  EXPECT_TRUE(exportSizes_.empty());
}

#if NCCL_CUMEM_HOST_GATE && NCCL_CUMEM_DMABUF_EXPORT_GATE
// Host cuMem has no pages ibv_reg_mr can pin, so a host registration of it goes through its DMA-BUF fd.
class GinHostProxyHostCuMemRegMrMicrotest : public GinHostProxyRegMrMicrotest {
 protected:
  int retains_ = 0;
  int releases_ = 0;
  ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)> retain_{
      g_hipMemRetainAllocationHandle, [this](hipMemGenericAllocationHandle_t* handle, void* addr) {
        if (addr != buf_) return hipErrorInvalidValue;
        retains_++;
        *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
        return hipSuccess;
      }};
  ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)> release_{g_hipMemRelease,
                                                                   [this](hipMemGenericAllocationHandle_t) {
                                                                     releases_++;
                                                                     return hipSuccess;
                                                                   }};
  void SetUp() override {
    GinHostProxyRegMrMicrotest::SetUp();
    g_ginCuMemHostEnable = 1;
  }
};

TEST_F(GinHostProxyHostCuMemRegMrMicrotest, Host_HostCuMemRegistersThroughItsDmaBufAndClosesIt) {
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_HOST));
  EXPECT_EQ(1, retains_);
  EXPECT_EQ(retains_, releases_);
  ASSERT_EQ(1u, exportedFds_.size());
  EXPECT_EQ(std::vector<size_t>{(size_t)sysconf(_SC_PAGESIZE)}, exportSizes_);  // page-aligned length
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(exportedFds_[0], rma_.regs[0].fd);
  EXPECT_EQ(NCCL_PTR_HOST, rma_.regs[0].type);
  EXPECT_EQ(7u, rma_.regs[0].mrFlags);
  EXPECT_EQ(mhandle_, ginHandle_);
  EXPECT_FALSE(FdIsOpen(exportedFds_[0]));
}

// Host memory that is not a cuMem allocation (the hipHostMalloc fallback) keeps ibv_reg_mr without an export.
TEST_F(GinHostProxyHostCuMemRegMrMicrotest, Host_NonCuMemHostMemoryRegistersPlain) {
  char other[64] = {};
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSym(collComm_, other, sizeof(other), NCCL_PTR_HOST, 7, &mhandle_,
                                               &ginHandle_));
  EXPECT_EQ(0, retains_);
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
}

// A plugin that refuses the DMA-BUF registration fails it without a plain retry, and the fd is still closed.
TEST_F(GinHostProxyHostCuMemRegMrMicrotest, Host_RefusedDmaBufRegistrationIsReturnedAndClosesTheFd) {
  rma_.regMrSymDmaBufResults.push_back(ncclSystemError);
  EXPECT_EQ(ncclSystemError, Reg(NCCL_PTR_HOST));
  ASSERT_EQ(1u, exportedFds_.size());
  EXPECT_FALSE(FdIsOpen(exportedFds_[0]));
  for (const auto& r : rma_.regs) EXPECT_TRUE(r.dmaBuf) << "retried through plain ibv_reg_mr";
}

// ibv_reg_mr would fail on host cuMem with EFAULT, so a failed export fails the registration instead.
TEST_F(GinHostProxyHostCuMemRegMrMicrotest, Host_FailedExportFailsTheRegistration) {
  exportResults_.push_back(hipErrorNotSupported);
  EXPECT_EQ(ncclSystemError, Reg(NCCL_PTR_HOST));
  EXPECT_EQ(1u, exportSizes_.size());
  EXPECT_TRUE(exportedFds_.empty());
  EXPECT_TRUE(rma_.regs.empty());
}

// Host cuMem without DMA-BUF (disabled, or a plugin without it) fails the registration; with host cuMem off the
// buffer can't be host cuMem, so it registers plain.
TEST_F(GinHostProxyHostCuMemRegMrMicrotest, Host_HostCuMemWithoutDmaBufFailsAndHostCuMemOffRegistersPlain) {
  dmaBufEnable_ = 0;
  EXPECT_EQ(ncclSystemError, Reg(NCCL_PTR_HOST));
  dmaBufEnable_ = 1;
  rma_.ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA;
  ASSERT_EQ(ncclSuccess, Reconnect());
  EXPECT_EQ(ncclSystemError, Reg(NCCL_PTR_HOST));
  EXPECT_TRUE(rma_.regs.empty());
  g_ginCuMemHostEnable = 0;
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_HOST));
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
}
#endif

// getDmaBufFd's export arm compiles only where rocmwrap.h's NCCL_CUMEM_DMABUF_EXPORT_GATE is on: the CMake
// symbol probe agrees and HIP is >= 7.12.60540 or in the 7.0.2.x backport window. Elsewhere it always refuses.
#if NCCL_CUMEM_DMABUF_EXPORT_GATE
TEST_F(GinHostProxyRegMrMicrotest, Cuda_RegistersThroughAnExportedDmaBufAndClosesIt) {
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  ASSERT_EQ(1u, exportedFds_.size());
  EXPECT_EQ(std::vector<size_t>{(size_t)sysconf(_SC_PAGESIZE)}, exportSizes_);  // page-aligned length
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(exportedFds_[0], rma_.regs[0].fd);
  EXPECT_EQ(NCCL_PTR_CUDA, rma_.regs[0].type);
  EXPECT_EQ(7u, rma_.regs[0].mrFlags);
  EXPECT_EQ(mhandle_, ginHandle_);
  EXPECT_FALSE(FdIsOpen(exportedFds_[0]));
}
#else
TEST_F(GinHostProxyRegMrMicrotest, Cuda_WithoutTheExportArmRegistersPlain) {
#if NCCL_CUMEM_DMABUF_EXPORT_PROBE
  ScopedHook<hipError_t(void*, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long)> noExport(
      g_hipMemGetHandleForAddressRange, [](void*, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long) {
        ADD_FAILURE() << "exported without the export arm";
        return hipErrorNotSupported;
      });
#endif
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(NCCL_PTR_CUDA, rma_.regs[0].type);
  EXPECT_EQ(-1, rma_.regs[0].fd);
  EXPECT_EQ(mhandle_, ginHandle_);
}
#endif

TEST_F(GinHostProxyRegMrMicrotest, Cuda_DmaBufDisabledRegistersPlain) {
  dmaBufEnable_ = 0;
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
}

TEST_F(GinHostProxyRegMrMicrotest, Cuda_PluginWithoutDmaBufSupportRegistersPlain) {
  rma_.ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA;
  ASSERT_EQ(ncclSuccess, Reconnect());
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
}

// regMrSymDmaBuf forwards the caller's fd unchanged and publishes the plugin handle as the GIN handle.
TEST_F(GinHostProxyRegMrMicrotest, DmaBuf_ForwardsTheCallersFdToThePlugin) {
  ASSERT_NE(nullptr, ncclGinProxy.regMrSymDmaBuf);
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSymDmaBuf(collComm_, buf_, sizeof(buf_), NCCL_PTR_HOST, /*offset=*/0,
                                                     /*fd=*/23, /*mrFlags=*/7, &mhandle_, &ginHandle_));
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(FakeRmaVtable::kCollComm, rma_.regs[0].collComm);
  EXPECT_EQ(buf_, rma_.regs[0].addr);
  EXPECT_EQ(NCCL_PTR_HOST, rma_.regs[0].type);
  EXPECT_EQ(7u, rma_.regs[0].mrFlags);
  EXPECT_EQ(23, rma_.regs[0].fd);
  EXPECT_EQ(rma_.regs[0].mhandle, mhandle_);
  EXPECT_EQ(mhandle_, ginHandle_);
}

// A plugin without regMrSymDmaBuf, or without DMA-BUF support, falls back to a plain registration.
TEST_F(GinHostProxyRegMrMicrotest, DmaBuf_PluginWithoutDmaBufFallsBackToPlain) {
  ASSERT_NE(nullptr, ncclGinProxy.regMrSymDmaBuf);
  rma_.vtable.regMrSymDmaBuf = nullptr;
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSymDmaBuf(collComm_, buf_, sizeof(buf_), NCCL_PTR_HOST, /*offset=*/0,
                                                     /*fd=*/23, /*mrFlags=*/7, &mhandle_, &ginHandle_));
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
  EXPECT_EQ(mhandle_, ginHandle_);

  rma_.vtable.regMrSymDmaBuf = &FakeRmaVtable::RegMrSymDmaBuf;
  rma_.ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA;
  ASSERT_EQ(ncclSuccess, Reconnect());
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSymDmaBuf(collComm_, buf_, sizeof(buf_), NCCL_PTR_HOST, /*offset=*/0,
                                                     /*fd=*/23, /*mrFlags=*/7, &mhandle_, &ginHandle_));
  ASSERT_EQ(2u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[1].fd);
  EXPECT_EQ(rma_.regs[1].mhandle, mhandle_);
  EXPECT_EQ(mhandle_, ginHandle_);
}

// fd -1 asks a per-segment backend to walk the segments: the proxy forwards it and exports nothing itself.
TEST_F(GinHostProxyRegMrMicrotest, DmaBuf_FdMinusOne_ForwardedToThePerSegmentBackendWithoutAnExport) {
  rma_.walksSegments = true;
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSymDmaBuf(collComm_, buf_, sizeof(buf_), NCCL_PTR_CUDA, /*offset=*/0,
                                                     /*fd=*/-1, /*mrFlags=*/7, &mhandle_, &ginHandle_));
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_TRUE(rma_.regs[0].dmaBuf);
  EXPECT_EQ(-1, rma_.regs[0].fd);
  EXPECT_EQ(NCCL_PTR_CUDA, rma_.regs[0].type);
  EXPECT_EQ(rma_.regs[0].mhandle, mhandle_);
  EXPECT_EQ(mhandle_, ginHandle_);
}

// Without the backend's DMA-BUF entry, fd -1 registers plain instead of falling back to a whole-range export.
TEST_F(GinHostProxyRegMrMicrotest, DmaBuf_FdMinusOneWithoutPluginEntry_RegistersPlainWithoutAnExport) {
  rma_.vtable.regMrSymDmaBuf = nullptr;
  exportResults_ = {hipErrorNotSupported};  // a stray export fails rather than reaching the missing entry
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSymDmaBuf(collComm_, buf_, sizeof(buf_), NCCL_PTR_CUDA, /*offset=*/0,
                                                     /*fd=*/-1, /*mrFlags=*/7, &mhandle_, &ginHandle_));
  EXPECT_TRUE(exportSizes_.empty());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_FALSE(rma_.regs[0].dmaBuf);
  EXPECT_EQ(NCCL_PTR_CUDA, rma_.regs[0].type);
  EXPECT_EQ(mhandle_, ginHandle_);
  rma_.vtable.regMrSymDmaBuf = &FakeRmaVtable::RegMrSymDmaBuf;
}

// NCCL_DMABUF_ENABLE=0 keeps the caller's fd away from the plugin, as regMrSym does.
TEST_F(GinHostProxyRegMrMicrotest, DmaBuf_DisabledByParamFallsBackToPlain) {
  dmaBufEnable_ = 0;
  ASSERT_EQ(ncclSuccess, ncclGinProxy.regMrSymDmaBuf(collComm_, buf_, sizeof(buf_), NCCL_PTR_HOST, /*offset=*/0,
                                                     /*fd=*/23, /*mrFlags=*/7, &mhandle_, &ginHandle_));
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
  EXPECT_EQ(mhandle_, ginHandle_);
}

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
TEST_F(GinHostProxyRegMrMicrotest, Cuda_ExportFailureFallsBackToPlain) {
  exportResults_ = {hipErrorNotSupported};
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  EXPECT_EQ(1u, exportSizes_.size());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
  EXPECT_EQ(mhandle_, ginHandle_);
}

// A rejected DMA-BUF registration retries once with a second export. The retry asks for a non-DataDirect
// export, but that distinction is CUDA-only (CUDA_VERSION >= 12080), so on HIP it simply re-exports.
TEST_F(GinHostProxyRegMrMicrotest, Cuda_RejectedDmaBufRetriesWithASecondExport) {
  rma_.regMrSymDmaBufResults = {ncclSystemError, ncclSuccess};
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  ASSERT_EQ(2u, exportedFds_.size());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(exportedFds_[1], rma_.regs[0].fd);
  EXPECT_FALSE(FdIsOpen(exportedFds_[0]));
  EXPECT_FALSE(FdIsOpen(exportedFds_[1]));
}

TEST_F(GinHostProxyRegMrMicrotest, Cuda_RejectedDmaBufAndFailedReexportFallsBackToPlain) {
  rma_.regMrSymDmaBufResults = {ncclSystemError};
  exportResults_ = {hipSuccess, hipErrorNotSupported};
  ASSERT_EQ(ncclSuccess, Reg(NCCL_PTR_CUDA));
  EXPECT_EQ(2u, exportSizes_.size());
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(-1, rma_.regs[0].fd);
}

// When the retry is rejected too, NCCLCHECK returns before the second export's fd is closed.
// Pins AICOMRCCL-2991; a fix flips this pin.
TEST_F(GinHostProxyRegMrMicrotest, Cuda_BothDmaBufRegistrationsRejected_LeaksTheSecondFd) {
  rma_.regMrSymDmaBufResults = {ncclSystemError, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, Reg(NCCL_PTR_CUDA));
  ASSERT_EQ(2u, exportedFds_.size());
  EXPECT_TRUE(FdIsOpen(exportedFds_[1]));
  EXPECT_TRUE(rma_.regs.empty());
  close(exportedFds_[1]);
}
#endif

TEST_F(GinHostProxyRegMrMicrotest, UnknownPointerTypeIsRejected) {
  ginHandle_ = kPluginCtx;
  EXPECT_EQ(ncclInvalidUsage, Reg(NCCL_PTR_DMABUF));
  EXPECT_TRUE(rma_.regs.empty());
  EXPECT_EQ(kPluginCtx, ginHandle_);
}

TEST_F(GinHostProxyRegMrMicrotest, PlainRegistrationFailurePropagates) {
  rma_.regMrSymResult = ncclSystemError;
  ginHandle_ = kPluginCtx;
  EXPECT_EQ(ncclSystemError, Reg(NCCL_PTR_HOST));
  dmaBufEnable_ = 0;
  EXPECT_EQ(ncclSystemError, Reg(NCCL_PTR_CUDA));
  EXPECT_EQ(kPluginCtx, ginHandle_);
}

TEST_F(GinHostProxyRegMrMicrotest, Dereg_ForwardsThePluginCollCommAndHandle) {
  void* mh = reinterpret_cast<void*>(0x77);
  ASSERT_EQ(ncclSuccess, ncclGinProxy.deregMrSym(collComm_, mh));
  rma_.deregMrSymResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclGinProxy.deregMrSym(collComm_, mh));
  ASSERT_EQ(2u, rma_.deregs.size());
  EXPECT_EQ(FakeRmaVtable::kCollComm, rma_.deregs[0].first);
  EXPECT_EQ(mh, rma_.deregs[0].second);
}

class GinHostProxyContextMicrotest : public GinHostProxyMicrotest {
 protected:
  void* ginCtx_ = nullptr;
  ncclNetDeviceHandle_t* devHandle_ = nullptr;

  void SetUp() override {
    GinHostProxyMicrotest::SetUp();
    ASSERT_EQ(ncclSuccess, ListenAndConnect(/*nRanks=*/2));
  }
  void TearDown() override {
    if (ginCtx_) EXPECT_EQ(ncclSuccess, ncclGinProxy.destroyContext(ginCtx_));
    CloseAll();
    GinHostProxyMicrotest::TearDown();
  }

  static ncclGinConfig_t Config(int version, int nContexts = 2, int nSignals = 3, int nCounters = 4) {
    ncclGinConfig_t c{};
    c.nSignals = nSignals;
    c.nCounters = nCounters;
    c.nContexts = nContexts;
    c.trafficClass = 5;
    c.backendVersion = version;
    // GIN v15 hands the plugin a sorted peer list in place of the old rank stride.
    static int peers[] = {0, 1};
    c.peerArray = peers;
    c.peerArrayCount = 2;
    return c;
  }
  ncclResult_t Create(ncclGinConfig_t config) {
    g_createAllocs.clear();
    g_trackCreate = true;
    ncclResult_t res = ncclGinProxy.createContext(collComm_, &config, &ginCtx_, &devHandle_);
    g_trackCreate = false;
    if (res != ncclSuccess) {
      EXPECT_TRUE(g_createAllocs.empty()) << g_createAllocs.size() << " host allocations leaked by a failed create";
      for (void* p : g_createAllocs) std::free(p);
    }
    g_createAllocs.clear();
    return res;
  }
  void Destroy() {
    ASSERT_EQ(ncclSuccess, ncclGinProxy.destroyContext(ginCtx_));
    ginCtx_ = nullptr;
  }
  ginProxyCtx* Ctx() { return static_cast<ginProxyCtx*>(ginCtx_); }
  ncclGinProxyGpuCtx_t* GpuCtx() { return static_cast<ncclGinProxyGpuCtx_t*>(devHandle_->handle); }
  size_t QueueSizeFor(int64_t param) {
    queueSizeParam_ = param;
    void* ctx = nullptr;
    ncclNetDeviceHandle_t* dh = nullptr;
    ncclGinConfig_t c = Config(3, 1, 0, 0);
    if (ncclGinProxy.createContext(collComm_, &c, &ctx, &dh) != ncclSuccess) return 0;
    size_t q = static_cast<ginProxyCtx*>(ctx)->hostGpuCtx[0].queueSize;
    EXPECT_EQ(ncclSuccess, ncclGinProxy.destroyContext(ctx));
    return q;
  }
};

TEST_F(GinHostProxyContextMicrotest, Create_RejectsOutOfRangeBackendVersions) {
  EXPECT_EQ(ncclInternalError, Create(Config(-1)));
  EXPECT_EQ(ncclInternalError, Create(Config(NCCL_GIN_PROXY_GPU_CONTEXT_VERSION + 1)));
  EXPECT_EQ(nullptr, ginCtx_);
  EXPECT_TRUE(g_mem.calls.empty());
  EXPECT_EQ(0, rma_.createConfig.nContexts);
}

TEST_F(GinHostProxyContextMicrotest, Create_PublishesOneGpuContextPerContext) {
  rma_.flushesAll = true;
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  EXPECT_EQ(2, rma_.createConfig.nContexts);
  EXPECT_EQ(5, rma_.createConfig.trafficClass);
  // The peer list reaches the RMA plugin unchanged (RMA v17 takes it in place of rankStride).
  EXPECT_EQ(2, rma_.createConfig.peerArrayCount);
  EXPECT_EQ((std::vector<int>{0, 1}), rma_.createPeers);

  ASSERT_NE(nullptr, devHandle_);
  EXPECT_EQ(NCCL_NET_DEVICE_GIN_PROXY, devHandle_->netDeviceType);
  EXPECT_EQ(NCCL_GIN_PROXY_VERSION, devHandle_->netDeviceVersion);
  EXPECT_EQ(0u, devHandle_->size);
  EXPECT_EQ(1, devHandle_->needsProxyProgress);
  EXPECT_EQ(1, g_mem.memcpyCalls);

  for (int c = 0; c < 2; c++) {
    SCOPED_TRACE(c);
    ncclGinProxyGpuCtx_t& g = GpuCtx()[c];
    ginProxyHostGpuCtx& h = Ctx()->hostGpuCtx[c];
    EXPECT_EQ(c, h.contextId);
    EXPECT_EQ(2, g.nranks);
    EXPECT_EQ(32u, g.queueSize);  // NCCL_NET_MAX_REQUESTS * maxRecvs
    EXPECT_EQ(h.queues, g.queues);
    EXPECT_EQ(h.cis, g.cis);
    EXPECT_EQ(h.pis, g.pis);
    EXPECT_EQ(h.lastIssuedGet, g.lastIssuedGet);
    EXPECT_EQ(h.lastVisibleGet, g.lastVisibleGet);
    EXPECT_EQ(Ctx()->countersDev + c * 4, g.counters);
    EXPECT_EQ(Ctx()->signalsDev + c * 3, g.signals);
    EXPECT_EQ(Ctx()->signalOffsetsDev + c * 3, g.signalOffsets);
    EXPECT_TRUE(g.flushesAllPutsOnAnySignal);
  }
  EXPECT_NE(GpuCtx()[0].queues, GpuCtx()[1].queues);
  EXPECT_EQ(32, Ctx()->pollBatch);
}

TEST_F(GinHostProxyContextMicrotest, Create_AllocatesEachBufferWhereTheGpuAndProxyCanReachIt) {
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  ASSERT_EQ(10u, g_mem.calls.size());
  EXPECT_EQ("hostMalloc", g_mem.calls[0].kind);  // counters
  EXPECT_EQ(4 * sizeof(uint64_t), g_mem.calls[0].bytes);
  EXPECT_EQ("cuMem", g_mem.calls[1].kind);  // signals
  EXPECT_EQ(3 * sizeof(uint64_t), g_mem.calls[1].bytes);
  EXPECT_EQ("cudaCalloc", g_mem.calls[2].kind);  // signal offsets
  EXPECT_EQ(3 * sizeof(uint64_t), g_mem.calls[2].bytes);
  EXPECT_EQ("hostMalloc", g_mem.calls[3].kind);  // inline staging, registered with the NIC
  EXPECT_EQ(32 * 2 * sizeof(uint64_t), g_mem.calls[3].bytes);
  // pis: a producer index and a cached copy of the ci per rank.
  EXPECT_EQ("cudaCalloc", g_mem.calls[4].kind);
  EXPECT_EQ(ncclGinProxyGpuPeerQueueIndexCount * 2 * sizeof(uint32_t), g_mem.calls[4].bytes);
  // lastIssuedGet, lastVisibleGet: one uint32 per rank each.
  for (int i = 5; i < 7; i++) {
    EXPECT_EQ("cudaCalloc", g_mem.calls[i].kind) << i;
    EXPECT_EQ(2 * sizeof(uint32_t), g_mem.calls[i].bytes) << i;
  }
  EXPECT_EQ("hostMalloc", g_mem.calls[7].kind);  // queues
  EXPECT_EQ(32 * 2 * sizeof(ncclGinProxyGfd_t), g_mem.calls[7].bytes);
  EXPECT_EQ("hostMalloc", g_mem.calls[8].kind);  // cis
  EXPECT_EQ(2 * sizeof(uint32_t), g_mem.calls[8].bytes);
  EXPECT_EQ("cudaCalloc", g_mem.calls[9].kind);  // the GPU-context array
  EXPECT_EQ(NCCL_GIN_PROXY_GPU_CONTEXT_MAX_SIZE, g_mem.calls[9].bytes);
}

// With host cuMem on, the CPU-accessible buffers come from ncclCuMemHostAlloc and go back through
// ncclCuMemHostFree; GDRCopy still takes counters and CIs. Without DMA-BUF the NIC can't register host cuMem,
// so the inline staging it registers falls back to hipHostMalloc.
TEST_F(GinHostProxyContextMicrotest, Create_HostCuMemBacksTheCpuAccessibleBuffers) {
  ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)> retain{
      g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t* handle, void* addr) {
        auto it = g_mem.live.find(addr);
        if (it == g_mem.live.end() || it->second != "cuMemHost") return hipErrorInvalidValue;
        *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
        return hipSuccess;
      }};
  ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)> release{
      g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; }};
  g_ginCuMemHostEnable = 1;
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  EXPECT_EQ("cuMemHost", g_mem.live.at(Ctx()->counters));
  EXPECT_EQ("hostMalloc", g_mem.live.at(Ctx()->hostGpuCtx[0].inlineData));
  EXPECT_EQ("cuMemHost", g_mem.live.at(Ctx()->hostGpuCtx[0].queues));
  EXPECT_EQ("cuMemHost", g_mem.live.at(Ctx()->hostGpuCtx[0].cis));
  EXPECT_EQ(0u, Ctx()->hostGpuCtx[0].cis[0]);  // zeroed over the fake's 0xff fill
  Destroy();
  EXPECT_TRUE(g_mem.live.empty());

  ncclGdrCopy = kGdrEnabled;
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  EXPECT_EQ("cudaCalloc", g_mem.live.at(Ctx()->counters));
  EXPECT_EQ("hostMalloc", g_mem.live.at(Ctx()->hostGpuCtx[0].inlineData));
  EXPECT_EQ("cuMemHost", g_mem.live.at(Ctx()->hostGpuCtx[0].queues));
  Destroy();
  EXPECT_TRUE(g_mem.live.empty());

#if NCCL_CUMEM_HOST_GATE && NCCL_CUMEM_DMABUF_EXPORT_GATE
  // With DMA-BUF the inline staging is host cuMem too, registered through its fd.
  ncclGdrCopy = nullptr;
  dmaBufEnable_ = 1;
  rma_.ptrSupport |= NCCL_PTR_DMABUF;
  ASSERT_EQ(ncclSuccess, Reconnect());
  rma_.regs.clear();
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  EXPECT_EQ("cuMemHost", g_mem.live.at(Ctx()->hostGpuCtx[0].inlineData));
  EXPECT_EQ(0u, Ctx()->hostGpuCtx[0].inlineData[0]);
  bool inlineRegisteredByFd = false;
  for (const auto& r : rma_.regs) {
    if (r.addr == Ctx()->hostGpuCtx[0].inlineData) inlineRegisteredByFd = r.fd >= 0 && r.type == NCCL_PTR_HOST;
  }
  EXPECT_TRUE(inlineRegisteredByFd);
  Destroy();
  EXPECT_TRUE(g_mem.live.empty());

  // A NIC that refuses the DMA-BUF registration moves the inline staging to hipHostMalloc and ibv_reg_mr.
  rma_.regs.clear();
  rma_.regMrSymDmaBufResults = {ncclSuccess, ncclSystemError};  // the GPU signals register first
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  EXPECT_TRUE(rma_.regMrSymDmaBufResults.empty()) << "premise: the inline staging tried DMA-BUF first";
  EXPECT_EQ("hostMalloc", g_mem.live.at(Ctx()->hostGpuCtx[0].inlineData));
  EXPECT_EQ("cuMemHost", g_mem.live.at(Ctx()->hostGpuCtx[0].queues));
  bool inlineRegisteredPlain = false;
  for (const auto& r : rma_.regs) {
    if (r.addr == Ctx()->hostGpuCtx[0].inlineData) inlineRegisteredPlain = r.fd < 0 && r.type == NCCL_PTR_HOST;
  }
  EXPECT_TRUE(inlineRegisteredPlain);
  Destroy();
  EXPECT_TRUE(g_mem.live.empty());
#endif
}

// With GDRCopy, allocMemCPUAccessible puts counters and CIs in device memory; only the queues are forced to host.
TEST_F(GinHostProxyContextMicrotest, Create_GdrCopyForcesOnlyTheQueuesIntoHostMemory) {
  ncclGdrCopy = kGdrEnabled;
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  EXPECT_EQ("cudaCalloc", g_mem.live.at(Ctx()->counters));
  EXPECT_EQ("cudaCalloc", g_mem.live.at(Ctx()->hostGpuCtx[0].cis));
  EXPECT_EQ("hostMalloc", g_mem.live.at(Ctx()->hostGpuCtx[0].queues));
  EXPECT_NE(nullptr, Ctx()->countersGdrHandle);
  EXPECT_NE(nullptr, Ctx()->hostGpuCtx[0].cisGdrHandle);
}

TEST_F(GinHostProxyContextMicrotest, Create_ZeroesAndRegistersSignalsStronglyOrderedAndNeverReset) {
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  ASSERT_EQ(3u, rma_.regs.size());  // signals, then the inline staging buffer per context
  EXPECT_EQ(Ctx()->signalsDev, rma_.regs[0].addr);
  EXPECT_EQ(2 * 3 * sizeof(uint64_t), rma_.regs[0].size);
  EXPECT_EQ(NCCL_PTR_CUDA, rma_.regs[0].type);
  EXPECT_EQ((uint64_t)(NCCL_NET_MR_FLAG_FORCE_SO | NCCL_NET_MR_FLAG_SIGNAL_NEVER_RESET), rma_.regs[0].mrFlags);
  EXPECT_EQ(rma_.regs[0].mhandle, Ctx()->signalsGinHandle);
  for (int c = 0; c < 2; c++) {
    const FakeRmaVtable::MrReg& r = rma_.regs[1 + c];
    EXPECT_EQ(Ctx()->hostGpuCtx[c].inlineData, r.addr);
    // One slot per request the plugin allows outstanding: NCCL_NET_MAX_REQUESTS * maxRecvs per rank.
    EXPECT_EQ(32 * 2 * sizeof(uint64_t), r.size);
    EXPECT_EQ(NCCL_PTR_HOST, r.type);
    EXPECT_EQ(0u, r.mrFlags);
    EXPECT_EQ(r.mhandle, Ctx()->hostGpuCtx[c].inlineDataMhandle);
  }
}

// The fake cuMem allocation is 0xff-filled, so only the explicit memset can zero it.
TEST_F(GinHostProxyContextMicrotest, Create_ZeroesTheSignalBuffer) {
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  for (int i = 0; i < 2 * 3; i++) EXPECT_EQ(0u, Ctx()->signalsDev[i]) << i;
  Destroy();

  ScopedHook<hipError_t(void*, int, size_t)> failMemset(g_hipMemset,
                                                        [](void*, int, size_t) { return hipErrorInvalidValue; });
  EXPECT_EQ(ncclUnhandledCudaError, Create(Config(3)));
}

TEST_F(GinHostProxyContextMicrotest, Create_SignalMrFlagsFollowTheBackendVersion) {
  ASSERT_EQ(ncclSuccess, Create(Config(2)));
  EXPECT_EQ((uint64_t)(NCCL_NET_MR_FLAG_FORCE_SO | NCCL_NET_MR_FLAG_SIGNAL_NEVER_RESET), rma_.regs[0].mrFlags);
  Destroy();
  rma_.regs.clear();
  ASSERT_EQ(ncclSuccess, Create(Config(1)));
  EXPECT_EQ((uint64_t)NCCL_NET_MR_FLAG_FORCE_SO, rma_.regs[0].mrFlags);  // v1 always reset signals
}

TEST_F(GinHostProxyContextMicrotest, Create_OlderBackendVersionsUseTheirOwnGpuContextLayout) {
  ASSERT_EQ(ncclSuccess, Create(Config(1)));
  auto* v1 = static_cast<ncclGinProxyGpuCtx_v1_t*>(devHandle_->handle);
  EXPECT_EQ(2, v1[1].nranks);
  EXPECT_EQ(Ctx()->hostGpuCtx[1].queues, v1[1].queues);
  EXPECT_EQ(Ctx()->signalsDev + 3, v1[1].signals);
  Destroy();

  ASSERT_EQ(ncclSuccess, Create(Config(2)));
  auto* v2 = static_cast<ncclGinProxyGpuCtx_v2_t*>(devHandle_->handle);
  EXPECT_EQ(Ctx()->hostGpuCtx[1].queues, v2[1].queues);
  EXPECT_EQ(Ctx()->signalOffsetsDev + 3, v2[1].signalOffsets);
  EXPECT_EQ(Ctx()->hostGpuCtx[1].lastVisibleGet, v2[1].lastVisibleGet);
}

// 0 passes the version check up front, so the failure comes from the GPU-context writer after the RMA context
// and the first context's buffers exist. The fail path now tears down everything built so far (AICOMRCCL-2992,
// fixed by the v2.32.6 merge: CreateContext's error paths go through DestroyContext).
TEST_F(GinHostProxyContextMicrotest, Create_BackendVersionZero_FailsLateAndReleasesEverything) {
  ncclResult_t res = ncclSuccess;
  std::string log = CaptureLog([&] { res = Create(Config(0)); });
  EXPECT_EQ(ncclInternalError, res) << log;
  EXPECT_EQ(nullptr, ginCtx_);
  EXPECT_EQ(2, rma_.createConfig.nContexts);  // the RMA context was created ...
  EXPECT_EQ(std::vector<void*>{FakeRmaVtable::kRmaCtx}, rma_.destroyedContexts);  // ... and destroyed
  EXPECT_TRUE(g_mem.live.empty());
  ASSERT_FALSE(rma_.regs.empty());
  EXPECT_EQ(rma_.regs.size(), rma_.deregs.size());  // every registration was undone
}

TEST_F(GinHostProxyContextMicrotest, Create_WithoutSignalsOrCountersAllocatesNeither) {
  ASSERT_EQ(ncclSuccess, Create(Config(3, 1, /*nSignals=*/0, /*nCounters=*/0)));
  EXPECT_EQ(nullptr, Ctx()->counters);
  EXPECT_EQ(nullptr, Ctx()->signalsDev);
  EXPECT_EQ(nullptr, Ctx()->signalOffsetsDev);
  EXPECT_EQ(nullptr, GpuCtx()[0].counters);
  EXPECT_EQ(nullptr, GpuCtx()[0].signals);
  for (const auto& c : g_mem.calls) EXPECT_NE("cuMem", c.kind);
  ASSERT_EQ(1u, rma_.regs.size());
  EXPECT_EQ(NCCL_PTR_HOST, rma_.regs[0].type);
}

// Where counters live is allocMemCPUAccessible's call; the proxy logs the choice and hands the GPU the
// device-side pointer it got back.
TEST_F(GinHostProxyContextMicrotest, Create_GdrCopyChoosesWhereTheCountersLive) {
  RcclUnitTesting::ScopedDebugLogging info(NCCL_LOG_INFO, NCCL_ALL);
  ncclResult_t res = ncclInternalError;
  std::string log = CaptureLog([&] { res = Create(Config(3)); });
  ASSERT_EQ(ncclSuccess, res);
  EXPECT_TRUE(LogHas(log, "will not be using GDRCopy")) << log;
  EXPECT_EQ(nullptr, Ctx()->countersGdrHandle);
  EXPECT_EQ("hostMalloc", g_mem.live.at(Ctx()->counters));
  EXPECT_EQ(Ctx()->countersDev, GpuCtx()[0].counters);
  Destroy();
  ncclGdrCopy = kGdrEnabled;
  log = CaptureLog([&] { res = Create(Config(3)); });
  ASSERT_EQ(ncclSuccess, res);
  EXPECT_FALSE(LogHas(log, "GDRCopy")) << log;
  ASSERT_NE(nullptr, Ctx()->countersGdrHandle);
  EXPECT_EQ(Ctx()->counters, static_cast<gdr_mem_desc_t*>(Ctx()->countersGdrHandle)->gdrDevMem);
  EXPECT_EQ("cudaCalloc", g_mem.live.at(Ctx()->counters));
  EXPECT_EQ(Ctx()->countersDev, GpuCtx()[0].counters);
}

TEST_F(GinHostProxyContextMicrotest, Create_QueueSizeMustBeAPowerOfTwoWithinThePluginLimit) {
  RcclUnitTesting::ScopedDebugLogging info(NCCL_LOG_INFO, NCCL_ALL);
  EXPECT_EQ(32u, QueueSizeFor(-1));  // default
  EXPECT_EQ(16u, QueueSizeFor(16));
  EXPECT_EQ(1u, QueueSizeFor(1));
  EXPECT_EQ(32u, QueueSizeFor(32));
  std::string log = CaptureLog([&] { EXPECT_EQ(32u, QueueSizeFor(64)); });
  EXPECT_TRUE(LogHas(log, "greater than the maximum outstanding requests")) << log;
  log = CaptureLog([&] { EXPECT_EQ(32u, QueueSizeFor(-5)); });  // wraps to a huge unsigned value
  EXPECT_TRUE(LogHas(log, "greater than the maximum outstanding requests")) << log;
  EXPECT_FALSE(LogHas(log, "less than 1")) << log;
  log = CaptureLog([&] { EXPECT_EQ(32u, QueueSizeFor(0)); });
  EXPECT_TRUE(LogHas(log, "less than 1")) << log;
  EXPECT_FALSE(LogHas(log, "greater than")) << log;
  log = CaptureLog([&] { EXPECT_EQ(32u, QueueSizeFor(12)); });
  EXPECT_TRUE(LogHas(log, "not a power of two")) << log;
}

TEST_F(GinHostProxyContextMicrotest, Create_QueueLimitScalesWithMaxRecvs) {
  rma_.maxRecvs = 4;
  ASSERT_EQ(ncclSuccess, Reconnect());
  EXPECT_EQ(128u, QueueSizeFor(-1));
  EXPECT_EQ(64u, QueueSizeFor(64));
}

// Branch: the sanitized per-peer queue size goes through the multi-segment in-flight cap with the flag
// rcclGinProxySetMultiSeg set on the coll comm before createContext; Init itself does not read the comm flag.
TEST_F(GinHostProxyContextMicrotest, Create_MultiSegmentCapClampsQueueSize) {
  rma_.maxRecvs = 4;
  for (bool multiSeg : {true, false}) {
    SCOPED_TRACE(multiSeg);
    comm_->rcclMultiSegRma = !multiSeg;
    ASSERT_EQ(ncclSuccess, ncclGinProxyInit(comm_.get()));
    ASSERT_EQ(ncclSuccess, Reconnect());
    rcclGinProxySetMultiSeg(collComm_, multiSeg);
    std::vector<bool> flags;
    ScopedHook cap(g_rmaMaxInflightRequests, [&](bool flag, uint32_t n) {
      flags.push_back(flag);
      return flag ? std::min<uint32_t>(n, 32) : n;
    });
    EXPECT_EQ(multiSeg ? 32u : 128u, QueueSizeFor(-1));
    EXPECT_EQ(16u, QueueSizeFor(16));
    EXPECT_EQ(multiSeg ? 32u : 128u, QueueSizeFor(12)) << "the sanitized fallback";
    ASSERT_EQ(3u, flags.size());
    for (bool f : flags) EXPECT_EQ(multiSeg, f);
  }
}

// The flag lives on the coll comm, so a comm connected later does not inherit another comm's cap.
TEST_F(GinHostProxyContextMicrotest, Create_MultiSegmentFlagStaysWithItsCollComm) {
  rma_.maxRecvs = 4;
  ASSERT_EQ(ncclSuccess, Reconnect());
  rcclGinProxySetMultiSeg(collComm_, true);
  ScopedHook cap(g_rmaMaxInflightRequests,
                 [](bool flag, uint32_t n) { return flag ? std::min<uint32_t>(n, 32) : n; });
  EXPECT_EQ(32u, QueueSizeFor(-1));
  ASSERT_EQ(ncclSuccess, Reconnect());
  EXPECT_EQ(128u, QueueSizeFor(-1));
}

// The fallback size is never checked itself, so a plugin with a non-power-of-two maxRecvs gets a queue the
// index mask (queueSize - 1) cannot wrap.
TEST_F(GinHostProxyContextMicrotest, Create_NonPowerOfTwoMaxRecvs_KeepsANonPowerOfTwoQueue) {
  rma_.maxRecvs = 3;
  ASSERT_EQ(ncclSuccess, Reconnect());
  EXPECT_EQ(96u, QueueSizeFor(-1));
  EXPECT_EQ(96u, QueueSizeFor(12));
}

TEST_F(GinHostProxyContextMicrotest, Create_PollBatchIsAtLeastOne) {
  for (int64_t param : {0, -3}) {
    pollBatchParam_ = param;
    ASSERT_EQ(ncclSuccess, Create(Config(3)));
    EXPECT_EQ(1, Ctx()->pollBatch) << param;
    Destroy();
  }
  pollBatchParam_ = 5;
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  EXPECT_EQ(5, Ctx()->pollBatch);
}

TEST_F(GinHostProxyContextMicrotest, Create_PropagatesPluginAndAllocationFailures) {
  rma_.createContextResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, Create(Config(3)));
  rma_.createContextResult = ncclSuccess;
  rma_.getRmaPropertiesResult = ncclRemoteError;
  EXPECT_EQ(ncclRemoteError, Create(Config(3)));
  rma_.getRmaPropertiesResult = ncclSuccess;
  rma_.regMrSymResult = ncclInvalidUsage;
  EXPECT_EQ(ncclInvalidUsage, Create(Config(3)));
  rma_.regMrSymResult = ncclSuccess;
  g_mem.memcpyResult = ncclUnhandledCudaError;
  EXPECT_EQ(ncclUnhandledCudaError, Create(Config(3)));
  g_mem.memcpyResult = ncclSuccess;

  g_mem.Reset();
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  const int nAllocs = static_cast<int>(g_mem.calls.size());
  Destroy();
  // Each attempt starts from a clean fake heap, so a leak on one path cannot hide in the next.
  for (int failAt = 0; failAt < nAllocs; failAt++) {
    g_mem.Reset();
    g_mem.failAt = failAt;
    EXPECT_EQ(ncclUnhandledCudaError, Create(Config(3))) << failAt;
    EXPECT_EQ((size_t)failAt + 1, g_mem.calls.size()) << "stopped at the failing allocation";
    // The fail path destroys the partial context, so nothing allocated before the failure survives it.
    EXPECT_TRUE(g_mem.live.empty()) << failAt;
    EXPECT_EQ(rma_.regs.size(), rma_.deregs.size()) << failAt;
  }
}

TEST_F(GinHostProxyContextMicrotest, Destroy_NullIsANoOp) {
  EXPECT_EQ(ncclSuccess, ncclGinProxy.destroyContext(nullptr));
  EXPECT_TRUE(rma_.destroyedContexts.empty());
}

// Destroy releases everything CreateContext allocated, the signal-offsets buffer
// included (AICOMRCCL-2993, fixed by the v2.32.6 merge: Destroy now frees it).
TEST_F(GinHostProxyContextMicrotest, Destroy_ReleasesEverythingCreateAllocated) {
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  ASSERT_NE(nullptr, Ctx()->signalOffsetsDev);
  void* signalsMh = Ctx()->signalsMhandle;
  void* inlineMh0 = Ctx()->hostGpuCtx[0].inlineDataMhandle;
  void* inlineMh1 = Ctx()->hostGpuCtx[1].inlineDataMhandle;
  Destroy();

  EXPECT_EQ(std::vector<void*>{FakeRmaVtable::kRmaCtx}, rma_.destroyedContexts);
  std::vector<std::pair<void*, void*>> deregs = {{FakeRmaVtable::kCollComm, signalsMh},
                                                 {FakeRmaVtable::kCollComm, inlineMh0},
                                                 {FakeRmaVtable::kCollComm, inlineMh1}};
  EXPECT_EQ(deregs, rma_.deregs);
  EXPECT_TRUE(g_mem.live.empty());
}

TEST_F(GinHostProxyContextMicrotest, Destroy_FreesGdrMemoryThroughItsHandle) {
  ncclGdrCopy = kGdrEnabled;
  ASSERT_EQ(ncclSuccess, Create(Config(3, 1, 0, /*nCounters=*/2)));
  ASSERT_NE(nullptr, Ctx()->countersGdrHandle);
  ASSERT_NE(nullptr, Ctx()->hostGpuCtx[0].cisGdrHandle);
  Destroy();
  EXPECT_TRUE(g_mem.live.empty());
}

TEST_F(GinHostProxyContextMicrotest, Destroy_PluginFailureReturnsBeforeFreeing) {
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  rma_.destroyContextResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclGinProxy.destroyContext(ginCtx_));
  EXPECT_TRUE(rma_.deregs.empty());
  rma_.destroyContextResult = ncclSuccess;
}

TEST_F(GinHostProxyContextMicrotest, Destroy_IgnoresDeregistrationFailures) {
  ASSERT_EQ(ncclSuccess, Create(Config(3)));
  rma_.deregMrSymResult = ncclSystemError;
  EXPECT_EQ(ncclSuccess, ncclGinProxy.destroyContext(ginCtx_));
  ginCtx_ = nullptr;  // deregistration failures are ignored, so the context is gone
  EXPECT_EQ(3u, rma_.deregs.size());
}

class GinHostProxyProgressMicrotest : public GinHostProxyContextMicrotest {
 protected:
  static constexpr int kSignals = 4;
  static constexpr int kCounters = 5;
  std::map<std::pair<int, int>, uint32_t> pi_;

  void SetUp() override {
    GinHostProxyContextMicrotest::SetUp();
    queueSizeParam_ = 4;
    ASSERT_EQ(ncclSuccess, Create(Config(3, 2, kSignals, kCounters)));
  }

  static ncclGinProxyGfd_t Gfd(uint16_t op, uint64_t size = 0, int version = NCCL_GIN_PROXY_GFD_VERSION) {
    ncclGinProxyGfd_t g{};
    g.qword[ncclGinProxyGfdHeader].header.version = version;
    g.qword[ncclGinProxyGfdHeader].header.size = size;
    g.qword[ncclGinProxyGfdHeaderExt].headerExt.op = op;
    return g;
  }
  static ncclGinProxyGfd_t PutGfd(uint16_t op, uint64_t size) {
    ncclGinProxyGfd_t g = Gfd(ncclGinProxyOpPut | op, size);
    g.qword[ncclGinProxyGfdSrcOff].srcOff.srcOff = 0x10;
    g.qword[ncclGinProxyGfdSrcHandle].srcHandle.srcHandle = 0x2000;
    g.qword[ncclGinProxyGfdDstOff].dstOff.dstOff = 0x20;
    g.qword[ncclGinProxyGfdDstHandle].dstHandle.dstHandle = 0x3000;
    return g;
  }
  static void SetSignal(ncclGinProxyGfd_t& g, uint32_t signalId, uint64_t value, bool strong) {
    g.qword[ncclGinProxyGfdCompletion].completion.signalId = signalId;
    g.qword[ncclGinProxyGfdCompletion].completion.signalValLow = value & 0xffff;
    g.qword[ncclGinProxyGfdSignalVal].signalVal.signalValLow2 = (value >> 16) & 0xffff;
    g.qword[ncclGinProxyGfdSignalVal].signalVal.signalValHigh = value >> 32;
    g.qword[ncclGinProxyGfdSignalVal].signalVal.isStrongSignal = strong;
  }

  ncclGinProxyGfd_t* Slot(int context, int rank, uint32_t index) {
    ginProxyHostGpuCtx& h = Ctx()->hostGpuCtx[context];
    return h.queues + rank * h.queueSize + (index & (h.queueSize - 1));
  }
  // The qwords a GFD of this version occupies: short (64-byte) descriptors from
  // NCCL_GIN_PROXY_GFD_SHORT_VERSION on, the full 128-byte slot before that.
  static int GfdQwords(const ncclGinProxyGfd_t& g) {
    return g.qword[ncclGinProxyGfdHeader].header.version >= NCCL_GIN_PROXY_GFD_SHORT_VERSION
               ? ncclGinProxyGfdShortQwords
               : ncclGinProxyGfdQwords;
  }
  // Producer side: every qword the GFD occupies carries the flag bit, as the GPU writes it.
  void Post(int context, int rank, ncclGinProxyGfd_t g) {
    ncclGinProxyGfd_t* slot = Slot(context, rank, pi_[{context, rank}]++);
    for (int k = 0; k < GfdQwords(g); k++) slot->qword[k].raw = g.qword[k].raw | 1;
  }
  ncclResult_t Progress() { return ncclGinProxy.ginProgress(ginCtx_); }
  bool HasError() {
    bool hasError = false;
    EXPECT_EQ(ncclSuccess, ncclGinProxy.queryLastError(ginCtx_, &hasError));
    return hasError;
  }
  uint32_t Ci(int context, int rank) { return Ctx()->hostGpuCtx[context].cis[rank]; }
};

TEST_F(GinHostProxyProgressMicrotest, Put_SubmitsAnIputAndReleasesTheSlot) {
  Post(1, 1, PutGfd(0, 64));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  const FakeRmaVtable::Op& op = rma_.ops[0];
  EXPECT_EQ('p', op.kind);
  EXPECT_EQ(FakeRmaVtable::kRmaCtx, op.rmaCtx);
  EXPECT_EQ(1, op.context);
  EXPECT_EQ(0x10u, op.srcOff);
  EXPECT_EQ(reinterpret_cast<void*>(0x2000), op.srcHandle);
  EXPECT_EQ(64u, op.size);
  EXPECT_EQ(0x20u, op.dstOff);
  EXPECT_EQ(reinterpret_cast<void*>(0x3000), op.dstHandle);
  EXPECT_EQ(1u, op.rank);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsDefault, op.optFlags);
  // A current-version GFD is short: its eight qwords are cleared, and the unused tail of the slot was never written.
  for (const auto& q : Slot(1, 1, 0)->qword) EXPECT_EQ(0u, q.raw);
  EXPECT_EQ(1u, Ctx()->hostGpuCtx[1].sis[1]);
  EXPECT_EQ(std::vector<void*>{FakeRmaVtable::kRmaCtx}, rma_.progressed);
}

// The header flag makes a GFD visible; the proxy then waits for each later qword's flag before reading it.
TEST_F(GinHostProxyProgressMicrotest, Poll_WaitsForTheRestOfAPartiallyWrittenGfd) {
  ncclGinProxyGfd_t g = PutGfd(0, 64);
  for (auto& q : g.qword) q.raw |= 1;
  ncclGinProxyGfd_t* slot = Slot(0, 0, 0);
  __atomic_store_n(&slot->qword[0].raw, g.qword[0].raw, __ATOMIC_RELEASE);
  // The producer finishes the GFD only once Progress() is under way; nothing waits on the clock.
  std::atomic<bool> progressing{false};
  std::thread producer([&] {
    while (!progressing.load(std::memory_order_acquire)) {
    }
    for (int k = ncclGinProxyGfdShortQwords - 1; k > 0; k--) {  // a current-version GFD is short
      __atomic_store_n(&slot->qword[k].raw, g.qword[k].raw, __ATOMIC_RELEASE);
    }
  });
  progressing.store(true, std::memory_order_release);
  EXPECT_EQ(ncclSuccess, Progress());
  producer.join();
  ASSERT_EQ(1u, rma_.ops.size());
  EXPECT_EQ(0x20u, rma_.ops[0].dstOff);
  EXPECT_EQ(reinterpret_cast<void*>(0x3000), rma_.ops[0].dstHandle);
}

// A pre-short-descriptor GFD fills the whole 128-byte slot; the proxy waits for and clears all of it.
TEST_F(GinHostProxyProgressMicrotest, Poll_LongGfdFromOlderDeviceCodeIsReadAndClearedWhole) {
  ncclGinProxyGfd_t g = PutGfd(0, 64);
  g.qword[ncclGinProxyGfdHeader].header.version = NCCL_GIN_PROXY_GFD_SHORT_VERSION - 1;
  Post(0, 1, g);
  ASSERT_NE(0u, Slot(0, 1, 0)->qword[ncclGinProxyGfdQwords - 1].raw);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  EXPECT_EQ(0x20u, rma_.ops[0].dstOff);
  for (int k = 0; k < ncclGinProxyGfdQwords; k++) EXPECT_EQ(0u, Slot(0, 1, 0)->qword[k].raw) << k;
}

TEST_F(GinHostProxyProgressMicrotest, EmptyQueuesSubmitNothing) {
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_TRUE(rma_.ops.empty());
  EXPECT_TRUE(rma_.tested.empty());
  EXPECT_EQ(1u, rma_.progressed.size());
}

TEST_F(GinHostProxyProgressMicrotest, PutWithSignal_TargetsThisContextsSignalSlot) {
  const uint64_t value = 0x123456789abcdef0ull;
  ncclGinProxyGfd_t inc = PutGfd(ncclGinProxyOpWithSignalInc, 8);
  SetSignal(inc, /*signalId=*/2, value, /*strong=*/true);
  ncclGinProxyGfd_t add = PutGfd(ncclGinProxyOpWithSignalAdd, 8);
  SetSignal(add, /*signalId=*/3, 7, /*strong=*/false);
  Post(1, 0, inc);
  Post(1, 0, add);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(2u, rma_.ops.size());
  EXPECT_EQ('s', rma_.ops[0].kind);
  EXPECT_EQ((2 + 1 * kSignals) * sizeof(uint64_t), rma_.ops[0].signalOff);
  EXPECT_EQ(Ctx()->signalsGinHandle, rma_.ops[0].signalHandle);
  EXPECT_EQ(value, rma_.ops[0].signalValue);
  EXPECT_EQ((uint32_t)NCCL_NET_SIGNAL_OP_INC, rma_.ops[0].signalOp);
  EXPECT_TRUE(rma_.ops[0].isStrong);
  EXPECT_EQ(0x10u, rma_.ops[0].srcOff);
  EXPECT_EQ(0x20u, rma_.ops[0].dstOff);
  EXPECT_EQ((3 + 1 * kSignals) * sizeof(uint64_t), rma_.ops[1].signalOff);
  EXPECT_EQ(7u, rma_.ops[1].signalValue);
  EXPECT_EQ((uint32_t)NCCL_NET_SIGNAL_OP_ADD, rma_.ops[1].signalOp);
  EXPECT_FALSE(rma_.ops[1].isStrong);
}

TEST_F(GinHostProxyProgressMicrotest, PutWithSignal_VersionOneGfdsAreAlwaysStrong) {
  ncclGinProxyGfd_t g = PutGfd(ncclGinProxyOpWithSignalInc, 8);
  SetSignal(g, 0, 1, /*strong=*/false);
  g.qword[ncclGinProxyGfdHeader].header.version = 1;
  Post(0, 0, g);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  EXPECT_TRUE(rma_.ops[0].isStrong);
}

// Each in-flight inline put stages its value in the slot of the inline buffer that
// belongs to its outstanding-operation entry (one per request the plugin allows
// outstanding, not one per queue slot), so the three puts use three distinct slots.
TEST_F(GinHostProxyProgressMicrotest, InlinePut_SendsTheReassembledValueFromItsOwnInlineDataSlot) {
  const struct {
    uint64_t size, expected;
  } cases[] = {{4, 0x89abcdefull}, {6, 0x456789abcdefull}, {8, 0x0123456789abcdefull}};
  for (const auto& c : cases) {
    ncclGinProxyGfd_t g = PutGfd(ncclGinProxyOpWithInline, c.size);
    g.qword[ncclGinProxyGfdInlineLow].inlineLow.inlineValLow = 0x89abcdef;
    g.qword[ncclGinProxyGfdInlineLow].inlineLow.inlineValLow2 = 0x4567;
    g.qword[ncclGinProxyGfdInlineHigh].inlineHigh.inlineValHigh = 0x0123;
    Post(0, 1, g);
  }
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(3u, rma_.ops.size());
  ginProxyHostGpuCtx& h = Ctx()->hostGpuCtx[0];
  const size_t nInlineSlots = 32 * 2;  // NCCL_NET_MAX_REQUESTS * maxRecvs(1) per rank, 2 ranks
  std::set<uint64_t> slotsUsed;
  for (int i = 0; i < 3; i++) {
    SCOPED_TRACE(i);
    EXPECT_EQ('p', rma_.ops[i].kind);
    EXPECT_EQ(h.inlineDataMhandle, rma_.ops[i].srcHandle);
    EXPECT_EQ(cases[i].size, rma_.ops[i].size);
    // srcOff is the byte offset of the op's staging slot inside the inline MR.
    ASSERT_EQ(0u, rma_.ops[i].srcOff % sizeof(uint64_t));
    const size_t slot = rma_.ops[i].srcOff / sizeof(uint64_t);
    ASSERT_LT(slot, nInlineSlots);
    EXPECT_TRUE(slotsUsed.insert(slot).second) << "slot " << slot << " shared by two in-flight puts";
    EXPECT_EQ(cases[i].expected, h.inlineData[slot]);
  }
}

TEST_F(GinHostProxyProgressMicrotest, VaSignal_SignalsTheGfdsAddressWithoutAPut) {
  ncclGinProxyGfd_t g = Gfd(ncclGinProxyOpVASignal | ncclGinProxyOpWithSignalAdd);
  g.qword[ncclGinProxyGfdVASignalOff].vaSignalOff.vaSignalOff = 0x40;
  g.qword[ncclGinProxyGfdVASignalHandle].vaSignalHandle.vaSignalHandle = 0x7000;
  SetSignal(g, 0, 0xabcdef012345ull, /*strong=*/true);
  Post(1, 1, g);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  const FakeRmaVtable::Op& op = rma_.ops[0];
  EXPECT_EQ('s', op.kind);
  EXPECT_EQ(1, op.context);
  EXPECT_EQ(0u, op.srcOff);
  EXPECT_EQ(nullptr, op.srcHandle);
  EXPECT_EQ(0u, op.size);
  EXPECT_EQ(nullptr, op.dstHandle);
  EXPECT_EQ(1u, op.rank);
  EXPECT_EQ(0x40u, op.signalOff);
  EXPECT_EQ(reinterpret_cast<void*>(0x7000), op.signalHandle);
  EXPECT_EQ(0xabcdef012345ull, op.signalValue);
  EXPECT_EQ((uint32_t)NCCL_NET_SIGNAL_OP_ADD, op.signalOp);
  EXPECT_TRUE(op.isStrong);
}

TEST_F(GinHostProxyProgressMicrotest, Get_SubmitsAnIget) {
  ncclGinProxyGfd_t g = PutGfd(0, 128);
  g.qword[ncclGinProxyGfdHeaderExt].headerExt.op = ncclGinProxyOpGet;
  Post(0, 1, g);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  EXPECT_EQ('g', rma_.ops[0].kind);
  EXPECT_EQ(0x10u, rma_.ops[0].srcOff);
  EXPECT_EQ(reinterpret_cast<void*>(0x2000), rma_.ops[0].srcHandle);
  EXPECT_EQ(128u, rma_.ops[0].size);
  EXPECT_EQ(0x20u, rma_.ops[0].dstOff);
  EXPECT_EQ(reinterpret_cast<void*>(0x3000), rma_.ops[0].dstHandle);
  EXPECT_EQ(1u, rma_.ops[0].rank);
}

TEST_F(GinHostProxyProgressMicrotest, Get_PluginWithoutIgetIsAnError) {
  rma_.vtable.iget = nullptr;
  Post(0, 0, Gfd(ncclGinProxyOpGet, 8));
  ncclResult_t res = ncclSuccess;
  std::string log = CaptureLog([&] { res = Progress(); });
  EXPECT_EQ(ncclInvalidUsage, res) << log;
  EXPECT_TRUE(HasError());
  EXPECT_TRUE(rma_.ops.empty());
}

TEST_F(GinHostProxyProgressMicrotest, Flush_SubmitsAnIflushOnTheSignalsMr) {
  Post(1, 0, Gfd(ncclGinProxyOpFlush));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  EXPECT_EQ('f', rma_.ops[0].kind);
  EXPECT_EQ(1, rma_.ops[0].context);
  EXPECT_EQ(Ctx()->signalsGinHandle, rma_.ops[0].dstHandle);
  EXPECT_EQ(0u, rma_.ops[0].rank);
  EXPECT_EQ(0u, Ci(1, 0));
}

TEST_F(GinHostProxyProgressMicrotest, Flush_WithoutARequestCompletesWithoutATest) {
  rma_.flushReturnsNullRequest = true;
  Post(1, 0, Gfd(ncclGinProxyOpFlush));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_TRUE(rma_.tested.empty());
  EXPECT_EQ(1u, Ci(1, 0));
}

TEST_F(GinHostProxyProgressMicrotest, Flush_PluginWithoutIflushIsAnError) {
  rma_.vtable.iflush = nullptr;
  Post(0, 0, Gfd(ncclGinProxyOpFlush));
  ncclResult_t res = ncclSuccess;
  std::string log = CaptureLog([&] { res = Progress(); });
  EXPECT_EQ(ncclInvalidUsage, res) << log;
  EXPECT_TRUE(HasError());
  EXPECT_TRUE(rma_.ops.empty());
}

TEST_F(GinHostProxyProgressMicrotest, UnknownOpIsAnInternalError) {
  Post(0, 0, Gfd(ncclGinProxyOpWithCounter, 8));
  ncclResult_t res = ncclSuccess;
  std::string log = CaptureLog([&] { res = Progress(); });
  EXPECT_EQ(ncclInternalError, res) << log;
  EXPECT_TRUE(HasError());
  EXPECT_TRUE(rma_.ops.empty());
}

TEST_F(GinHostProxyProgressMicrotest, SubmitFailureSetsTheErrorFlag) {
  rma_.opResult = ncclRemoteError;
  Post(0, 0, PutGfd(0, 8));
  EXPECT_EQ(ncclRemoteError, Progress());
  EXPECT_TRUE(HasError());
  EXPECT_TRUE(rma_.queried.empty()) << "a local error answers without asking the plugin";
}

TEST_F(GinHostProxyProgressMicrotest, Completion_AdvancesTheCiAndBumpsTheGfdsCounter) {
  ncclGinProxyGfd_t g = PutGfd(ncclGinProxyOpWithCounter, 8);
  g.qword[ncclGinProxyGfdCompletion].completion.counterId = 3;
  Post(1, 1, g);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(1u, rma_.ops.size());
  void* request = rma_.ops[0].request;

  ASSERT_EQ(ncclSuccess, Progress());  // still in flight
  EXPECT_EQ(std::vector<void*>{request}, rma_.tested);
  EXPECT_EQ(0u, Ci(1, 1));

  rma_.done.insert(request);
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_EQ(1u, Ci(1, 1));
  EXPECT_EQ(1u, Ctx()->hostGpuCtx[1].cisShadow[1]);
  EXPECT_EQ(1u, Ctx()->counters[1 * kCounters + 3]);
  for (int i = 0; i < 2 * kCounters; i++) {
    if (i != 1 * kCounters + 3) EXPECT_EQ(0u, Ctx()->counters[i]) << i;
  }

  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_EQ(2u, rma_.tested.size()) << "a consumed GFD is not tested again";
}

TEST_F(GinHostProxyProgressMicrotest, Completion_OutOfOrderHoldsTheCiUntilTheHoleCloses) {
  Post(0, 1, PutGfd(0, 8));
  Post(0, 1, PutGfd(ncclGinProxyOpWithCounter, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(2u, rma_.ops.size());

  rma_.done.insert(rma_.ops[1].request);
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_EQ(0u, Ci(0, 1));
  EXPECT_EQ(1u, Ctx()->counters[0]) << "the counter moves as soon as its GFD completes";

  rma_.tested.clear();
  rma_.done.insert(rma_.ops[0].request);
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_EQ(std::vector<void*>{rma_.ops[0].request}, rma_.tested);
  EXPECT_EQ(2u, Ci(0, 1));
  EXPECT_EQ(1u, Ctx()->counters[0]) << "the counterless GFD leaves it alone";
}

TEST_F(GinHostProxyProgressMicrotest, Completion_TestFailureSetsTheErrorFlag) {
  Post(0, 0, PutGfd(0, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  rma_.testResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, Progress());
  EXPECT_TRUE(HasError());
  EXPECT_EQ(1u, rma_.progressed.size()) << "plugin progress is skipped after a failed test";
}

TEST_F(GinHostProxyProgressMicrotest, QueueIndicesWrapAroundTheQueue) {
  for (int i = 0; i < 6; i++) {
    Post(0, 0, PutGfd(0, 100 + i));
    ASSERT_EQ(ncclSuccess, Progress());
    rma_.done.insert(rma_.ops.back().request);
    ASSERT_EQ(ncclSuccess, Progress());
  }
  ASSERT_EQ(6u, rma_.ops.size());
  for (int i = 0; i < 6; i++) EXPECT_EQ(100u + i, rma_.ops[i].size);
  EXPECT_EQ(6u, Ci(0, 0));
  EXPECT_EQ(6u, Ctx()->hostGpuCtx[0].sis[0]);
}

// Device code from GFD version 3 on writes only the first 64 bytes of its slot; the proxy must not wait for the tail.
TEST_F(GinHostProxyProgressMicrotest, CompactGfd_IsConsumedWithoutTheUnusedTail) {
  constexpr int kCompactVersion = 3, kCompactQwords = 8;
  ncclGinProxyGfd_t g = PutGfd(0, 64);
  g.qword[ncclGinProxyGfdHeader].header.version = kCompactVersion;
  ncclGinProxyGfd_t* slot = Slot(0, 1, 0);
  for (int k = 0; k < kCompactQwords; k++) slot->qword[k].raw = g.qword[k].raw | 1;
  std::atomic<bool> returned{false};
  ncclResult_t res = ncclInternalError;
  std::thread proxy([&] {
    res = Progress();
    returned.store(true, std::memory_order_release);
  });
  for (int ms = 0; ms < 5000 && !returned.load(std::memory_order_acquire); ms++) usleep(1000);
  const bool tookCompactGfd = returned.load(std::memory_order_acquire);
  for (int k = kCompactQwords; !tookCompactGfd && k < ncclGinProxyGfdQwords; k++) {
    __atomic_store_n(&slot->qword[k].raw, g.qword[k].raw | 1, __ATOMIC_RELEASE);
  }
  proxy.join();
  EXPECT_TRUE(tookCompactGfd) << "the proxy waited for qwords a version-3 GFD never writes";
  EXPECT_EQ(ncclSuccess, res);
  ASSERT_EQ(1u, rma_.ops.size());
  EXPECT_EQ(0x20u, rma_.ops[0].dstOff);
  for (int k = 0; k < kCompactQwords; k++) EXPECT_EQ(0u, slot->qword[k].raw) << k;
}

// The GPU keeps a cached copy of each peer's ci beside its producer index, in the same device allocation.
TEST_F(GinHostProxyContextMicrotest, Create_PisHoldsAProducerIndexAndACachedCiPerRank) {
  ASSERT_EQ(ncclSuccess, Create(Config(3, /*nContexts=*/1)));
  ASSERT_LT(4u, g_mem.calls.size());
  EXPECT_EQ("cudaCalloc", g_mem.calls[4].kind);  // pis, after counters, signals, signal offsets and inline staging
  EXPECT_EQ(2 * 2 * sizeof(uint32_t), g_mem.calls[4].bytes) << "two indices for each of the two ranks";
}

// Issued requests live in a pool sized by what's outstanding, not the GPU queue; each owns an inline staging slot.
TEST_F(GinHostProxyProgressMicrotest, RequestPool_InlineStagingIsSizedByOutstandingRequests) {
  ASSERT_EQ(4u, Ctx()->hostGpuCtx[0].queueSize);
  ASSERT_EQ(3u, rma_.regs.size());  // signals, then one inline staging buffer per context
  for (int c = 0; c < 2; c++) EXPECT_EQ(32 * 2 * sizeof(uint64_t), rma_.regs[1 + c].size) << c;
}

// Completion polling walks active requests in issue order across peers, not by sweeping each peer's queue in turn.
TEST_F(GinHostProxyProgressMicrotest, RequestPool_CompletionsAreTestedInIssueOrder) {
  Post(0, 1, PutGfd(0, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  Post(0, 0, PutGfd(0, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(2u, rma_.ops.size());
  EXPECT_EQ(1u, rma_.ops[0].rank);
  EXPECT_EQ(0u, rma_.ops[1].rank);
  rma_.tested.clear();
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_EQ((std::vector<void*>{rma_.ops[0].request, rma_.ops[1].request}), rma_.tested);
}

// Requests are aggregated only while the peer's next GFD is already queued and the batch isn't over.
TEST_F(GinHostProxyProgressMicrotest, PollBatch_AggregatesAllButTheLastOfABatch) {
  for (int i = 0; i < 3; i++) Post(0, 0, PutGfd(0, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(3u, rma_.ops.size());
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsAggregateRequests, rma_.ops[0].optFlags);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsAggregateRequests, rma_.ops[1].optFlags);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsDefault, rma_.ops[2].optFlags);
}

TEST_F(GinHostProxyProgressMicrotest, PollBatch_BoundsGfdsPerPeerPerCall) {
  Ctx()->pollBatch = 2;  // the fixture's context is already created; Create_PollBatchIsAtLeastOne covers the param
  for (int i = 0; i < 3; i++) Post(0, 0, PutGfd(0, 8));
  Post(0, 1, PutGfd(0, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(3u, rma_.ops.size());
  EXPECT_EQ(0u, rma_.ops[0].rank);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsAggregateRequests, rma_.ops[0].optFlags);
  EXPECT_EQ(0u, rma_.ops[1].rank);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsDefault, rma_.ops[1].optFlags) << "last of the batch";
  EXPECT_EQ(1u, rma_.ops[2].rank);
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(4u, rma_.ops.size());
  EXPECT_EQ(0u, rma_.ops[3].rank);
}

TEST_F(GinHostProxyProgressMicrotest, PollBatch_HintReachesSignalGetAndVaSignalOps) {
  ncclGinProxyGfd_t signal = PutGfd(ncclGinProxyOpWithSignalInc, 8);
  SetSignal(signal, /*signalId=*/1, 1, /*strong=*/false);
  ncclGinProxyGfd_t get = PutGfd(0, 8);
  get.qword[ncclGinProxyGfdHeaderExt].headerExt.op = ncclGinProxyOpGet;
  ncclGinProxyGfd_t vaSignal = Gfd(ncclGinProxyOpVASignal | ncclGinProxyOpWithSignalAdd);
  SetSignal(vaSignal, 0, 1, /*strong=*/false);
  Post(0, 0, signal);
  Post(0, 0, get);
  Post(0, 0, vaSignal);
  Post(0, 0, PutGfd(0, 8));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(4u, rma_.ops.size());
  const char kinds[] = {'s', 'g', 's', 'p'};
  for (int i = 0; i < 4; i++) {
    SCOPED_TRACE(i);
    EXPECT_EQ(kinds[i], rma_.ops[i].kind);
    EXPECT_EQ(i < 3 ? (uint32_t)ncclRmaOptFlagsAggregateRequests : (uint32_t)ncclRmaOptFlagsDefault,
              rma_.ops[i].optFlags);
  }
}

// iflush takes no optFlags, so a backend holding hinted requests must submit them when the flush arrives.
TEST_F(GinHostProxyProgressMicrotest, PollBatch_FlushEndsAHintedRun) {
  rma_.flushReturnsNullRequest = true;
  Post(0, 0, PutGfd(0, 8));
  Post(0, 0, PutGfd(0, 8));
  Post(0, 0, Gfd(ncclGinProxyOpFlush));
  ASSERT_EQ(ncclSuccess, Progress());
  ASSERT_EQ(3u, rma_.ops.size());
  EXPECT_EQ('p', rma_.ops[0].kind);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsAggregateRequests, rma_.ops[0].optFlags);
  EXPECT_EQ('p', rma_.ops[1].kind);
  EXPECT_EQ((uint32_t)ncclRmaOptFlagsAggregateRequests, rma_.ops[1].optFlags);
  EXPECT_EQ('f', rma_.ops[2].kind);
  ASSERT_EQ(ncclSuccess, Progress());
  EXPECT_EQ(2u, rma_.tested.size()) << "only the two puts have requests to test";
}

TEST_F(GinHostProxyProgressMicrotest, Progress_PluginWithoutRmaProgressIsSkipped) {
  rma_.vtable.rmaProgress = nullptr;
  EXPECT_EQ(ncclSuccess, Progress());
  EXPECT_TRUE(rma_.progressed.empty());
}

TEST_F(GinHostProxyProgressMicrotest, QueryLastError_AsksThePluginWhenNoLocalError) {
  EXPECT_FALSE(HasError());
  EXPECT_EQ(std::vector<void*>{FakeRmaVtable::kRmaCtx}, rma_.queried);
  rma_.pluginHasError = true;
  EXPECT_TRUE(HasError());
  rma_.queryLastErrorResult = ncclSystemError;
  bool hasError = false;
  EXPECT_EQ(ncclSystemError, ncclGinProxy.queryLastError(ginCtx_, &hasError));
  rma_.vtable.queryLastError = nullptr;
  EXPECT_FALSE(HasError());
}

TEST(GinHostProxyGpuCtxMicrotest, Init_WritesEachVersionsLayoutAtItsIndex) {
  alignas(16) char array[3 * NCCL_GIN_PROXY_GPU_CONTEXT_MAX_SIZE];
  auto* queues = reinterpret_cast<ncclGinProxyGfd_t*>(0x100);
  auto* pis = reinterpret_cast<uint32_t*>(0x200);
  auto* cis = reinterpret_cast<uint32_t*>(0x300);
  auto* counters = reinterpret_cast<uint64_t*>(0x400);
  auto* signals = reinterpret_cast<uint64_t*>(0x500);
  auto* offsets = reinterpret_cast<uint64_t*>(0x600);
  auto* issued = reinterpret_cast<uint32_t*>(0x700);
  auto* visible = reinterpret_cast<uint32_t*>(0x800);
  auto init = [&](int version) {
    std::memset(array, 0xee, sizeof(array));
    return ncclGinProxyGpuCtx_init(version, array, 1, 8, 64, queues, pis, cis, counters, signals, offsets, issued,
                                   visible, true);
  };

  ASSERT_EQ(ncclSuccess, init(1));
  auto* v1 = reinterpret_cast<ncclGinProxyGpuCtx_v1_t*>(array);
  EXPECT_EQ(8, v1[1].nranks);
  EXPECT_EQ(64u, v1[1].queueSize);
  EXPECT_EQ(queues, v1[1].queues);
  EXPECT_EQ(pis, v1[1].pis);
  EXPECT_EQ(cis, v1[1].cis);
  EXPECT_EQ(counters, v1[1].counters);
  EXPECT_EQ(signals, v1[1].signals);
  EXPECT_EQ(0xeeeeeeee, (uint32_t)v1[0].nranks);
  EXPECT_EQ(0xeeeeeeee, (uint32_t)v1[2].nranks);

  ASSERT_EQ(ncclSuccess, init(2));
  auto* v2 = reinterpret_cast<ncclGinProxyGpuCtx_v2_t*>(array);
  EXPECT_EQ(8, v2[1].nranks);
  EXPECT_EQ(64u, v2[1].queueSize);
  EXPECT_EQ(queues, v2[1].queues);
  EXPECT_EQ(pis, v2[1].pis);
  EXPECT_EQ(cis, v2[1].cis);
  EXPECT_EQ(counters, v2[1].counters);
  EXPECT_EQ(signals, v2[1].signals);
  EXPECT_EQ(offsets, v2[1].signalOffsets);
  EXPECT_EQ(issued, v2[1].lastIssuedGet);
  EXPECT_EQ(visible, v2[1].lastVisibleGet);
  EXPECT_EQ(0xeeeeeeee, (uint32_t)v2[0].nranks);

  ASSERT_EQ(ncclSuccess, init(NCCL_GIN_PROXY_GPU_CONTEXT_VERSION));
  auto* v3 = reinterpret_cast<ncclGinProxyGpuCtx_t*>(array);
  EXPECT_EQ(8, v3[1].nranks);
  EXPECT_EQ(64u, v3[1].queueSize);
  EXPECT_EQ(queues, v3[1].queues);
  EXPECT_EQ(pis, v3[1].pis);
  EXPECT_EQ(cis, v3[1].cis);
  EXPECT_EQ(counters, v3[1].counters);
  EXPECT_EQ(signals, v3[1].signals);
  EXPECT_EQ(offsets, v3[1].signalOffsets);
  EXPECT_EQ(issued, v3[1].lastIssuedGet);
  EXPECT_EQ(visible, v3[1].lastVisibleGet);
  EXPECT_TRUE(v3[1].flushesAllPutsOnAnySignal);
  EXPECT_EQ(0xeeeeeeee, (uint32_t)v3[0].nranks);
}

TEST(GinHostProxyGpuCtxMicrotest, Init_RejectsUnknownVersionsWithoutWriting) {
  char array[NCCL_GIN_PROXY_GPU_CONTEXT_MAX_SIZE];
  for (int version : {0, NCCL_GIN_PROXY_GPU_CONTEXT_VERSION + 1}) {
    std::memset(array, 0xee, sizeof(array));
    EXPECT_EQ(ncclInternalError, ncclGinProxyGpuCtx_init(version, array, 0, 8, 64, nullptr, nullptr, nullptr, nullptr,
                                                         nullptr, nullptr, nullptr, nullptr, false));
    for (char c : array) ASSERT_EQ((char)0xee, c);
  }
}

}  // namespace
