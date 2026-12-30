/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/collectives.cc and the alltoallv_meta.h helpers it includes. Its externals come
// from their owners' fakes files; SharedHooks routes them into `fake` for the life of a test.

#include <gtest/gtest.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ScopedHook.h"
#include "fakes/bootstrap_stubs.h"
#include "fakes/ce_fakes.h"
#include "fakes/collconfig_fakes.h"
#include "fakes/comm_fakes.h"
#include "fakes/dda_fakes.h"
#include "fakes/dev_runtime_fakes.h"
#include "fakes/enqueue_fakes.h"
#include "fakes/group_fakes.h"
#include "fakes/hier_host_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/nccl_stubs.h"
#include "fakes/profiler_fakes.h"
#include "fakes/rccl_wrap_fakes.h"
#include "fakes/recorder_fakes.h"
#include "fakes/sched_stubs.h"
#include "fakes/strongstream_stubs.h"
#include "fakes/sym_kernels_fakes.h"

#include "fakes/param_redirect.h"
#include "fakes/nvtx_redirect.h"

#include COLLECTIVES_CC_PATH

namespace {

constexpr int kRank = 1;
constexpr int kNRanks = 4;
constexpr int kCudaDev = 3;
constexpr size_t kCount = 32;
constexpr int kRoot = 2;

struct Enqueued {
  ncclInfo info;
  bool directReduceScatter;
  std::vector<size_t> sizes;  // info.sizes points at the caller's stack, so snapshot it
  hipEvent_t doneEvent;       // info.comm->doneEvent at enqueue time
};

struct Recorded {
  rccl::rcclCall_t type;
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  int root;
  const size_t* sendcounts;
  const size_t* rdispls;
};

struct Select {
  std::string coll;
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  ncclRedOp_t op;
  hipStream_t stream;
  bool query;
  bool hint;
  int root = -1;
};

struct Addon {
  std::string fn;
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  ncclDataType_t datatype;
  ncclRedOp_t op;
  ncclComm* comm;
  hipStream_t stream;
  int root = -1;
};

struct DdaEnabledCall {
  size_t totalBytes;
  size_t threshold;
  bool query;
};

struct SymkQuery {
  ncclFunc_t coll;
  int red;
  ncclDataType_t type;
  size_t nElts;
};

struct CeEligibility {
  ncclDataType_t datatype;
  ncclSymRegType_t regType;
  ncclDevrWindow* sendWin;
  ncclDevrWindow* recvWin;
  bool sysmem;
  bool capturing;
};

struct P2p {
  bool send;
  const void* buff;
  size_t count;
  ncclDataType_t datatype;
  int peer;
};

struct Bcast {
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  int root;
};

struct CeAr {
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  ncclDataType_t datatype;
  ncclRedOp_t op;
  ncclDevrWindow* win;
  ncclCeCollArgs* args;
};

struct KernelLaunch {
  const void* fn;
  dim3 grid;
  dim3 block;
  size_t shmem;
  hipStream_t stream;
  hipEvent_t stopEvent;
  const char* src;
  char* dst;
  size_t rankOffset;
  int cols;
  int rows;
};

// Every seam's knobs and observations; SetUp resets them.
struct Fakes {
  std::vector<std::string> trace;  // dependency calls in issue order
  std::vector<Enqueued> enqueued;
  std::deque<ncclResult_t> enqueueResults;  // consumed per call; empty means success
  const ncclCollConfig_t* parsedConfig = nullptr;
  ncclResult_t parseResult = ncclSuccess;
  std::vector<Recorded> recorded;
  ncclResult_t recordResult = ncclSuccess;
  std::vector<Select> selects;
  rcclCollDecision decision{NCCL_ALGO_RING};
  ncclResult_t selectResult = ncclSuccess;
  ncclResult_t addonBeginResult = ncclSuccess;
  ncclResult_t addonEndSeen = ncclInternalError;
  std::vector<bool> addonForceOrdering;  // rcclAddonLaunchState::forceDoneEventOrdering at each prologue
  std::vector<Addon> addons;
  ncclResult_t addonResult = ncclSuccess;
  std::vector<DdaEnabledCall> ddaEnabledCalls;
  bool ddaEnabled = false;
  size_t ddaThreshold = 0;
  std::vector<ncclFunc_t> thresholdFuncs;
  std::function<bool(ncclComm*, size_t)> useAgDirect;
  std::function<bool(ncclComm*, size_t)> useRsDirect;
  ncclResult_t symkInitResult = ncclSuccess;
  bool symkAvailable = true;
  std::vector<SymkQuery> symkQueries;
  std::map<const void*, ncclDevrWindow*> windows;
  const void* findWindowFailPtr = nullptr;
  std::set<ncclDevrWindow*> sysmemWindows;
  ncclSymRegType_t regType = ncclSymSendNonregRecvNonreg;
  ncclResult_t regTypeResult = ncclSuccess;
  std::vector<std::pair<ncclDevrWindow*, ncclDevrWindow*>> regTypeArgs;
  std::vector<CeEligibility> ceEligCalls;
  std::vector<CeEligibility> hierEligCalls;
  bool ceElig = false;
  bool hierElig = false;
  bool capturing = false;
  ncclResult_t captureResult = ncclSuccess;
  std::vector<int> captureModes;
  std::vector<size_t> memAllocSizes;
  std::vector<void*> memAllocs;
  int memAllocFailAt = 0;
  int currentDevice = 9;
  hipError_t getDeviceResult = hipSuccess;
  int setDeviceCalls = 0;
  int setDeviceFailAt = 0;
  std::deque<hipError_t> memcpyResults;
  hipError_t syncResult = hipSuccess;
  hipError_t lastError = hipSuccess;
  ncclResult_t groupStartResult = ncclSuccess;
  ncclResult_t groupEndResult = ncclSuccess;
  ncclResult_t groupErrorAtEnd = ncclSuccess;
  std::vector<P2p> p2ps;
  int p2pFailAt = 0;
  std::map<int, std::vector<size_t>> peerMeta;  // copied into an ncclRecv buffer from that peer
  std::vector<Bcast> broadcasts;
  ncclResult_t commCountResult = ncclSuccess;
  ncclResult_t userRankResult = ncclSuccess;
  ncclResult_t profStartResult = ncclSuccess;
  ncclCeCollArgs profArgs{};
  std::vector<CeAr> ceArs;
  ncclResult_t ceArResult = ncclSuccess;
  std::vector<uint8_t> peerFlags;
  std::vector<uint8_t> gatheredOwnFlag;
  ncclResult_t bootstrapResult = ncclSuccess;
  std::vector<KernelLaunch> launches;
  std::vector<rcclDdaLaunchCap> ddaCaps;  // per capped fabric AllReduce launch
};
Fakes fake;

ncclResult_t RecordAddon(const char* fn, const void* s, void* r, size_t n, ncclDataType_t t, ncclRedOp_t o,
                         ncclComm* c, hipStream_t st) {
  fake.trace.push_back(fn);
  fake.addons.push_back({fn, s, r, n, t, o, c, st});
  return fake.addonResult;
}

ncclResult_t RecordRootAddon(const char* fn, const void* s, void* r, size_t n, ncclDataType_t t, int root, ncclComm* c,
                             hipStream_t st) {
  fake.trace.push_back(fn);
  fake.addons.push_back({fn, s, r, n, t, ncclNumOps, c, st, root});
  return fake.addonResult;
}

void RecordLaunch(const void* fn, dim3 grid, dim3 block, void** args, size_t shmem, hipStream_t stream,
                  hipEvent_t stop) {
  fake.trace.push_back("launch");
  fake.launches.push_back({fn, grid, block, shmem, stream, stop, *static_cast<const char**>(args[0]),
                           *static_cast<char**>(args[1]), *static_cast<size_t*>(args[2]),
                           *static_cast<int*>(args[3]), *static_cast<int*>(args[4])});
}

ncclResult_t RecordP2p(bool send, const void* buff, size_t count, ncclDataType_t datatype, int peer) {
  fake.p2ps.push_back({send, buff, count, datatype, peer});
  return static_cast<int>(fake.p2ps.size()) == fake.p2pFailAt ? ncclInternalError : ncclSuccess;
}

ncclResult_t RecordSelect(const char* coll, const void* sendbuff, void* recvbuff, size_t count, ncclRedOp_t op,
                          hipStream_t stream, bool query, bool hint, rcclCollDecision* d) {
  fake.trace.push_back("select");
  fake.selects.push_back({coll, sendbuff, recvbuff, count, op, stream, query, hint});
  *d = fake.decision;
  return fake.selectResult;
}

}  // namespace

// api_trace.cc's NCCL_API dispatch symbols. Their owner, fakes/api_trace_fakes.cc, forwards to init.cc's _impl
// functions, which this binary does not compile, so the AlltoAllv tests define the three they observe here.
ncclResult_t ncclSend(const void* buff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t, hipStream_t) {
  return RecordP2p(true, buff, count, datatype, peer);
}
ncclResult_t ncclRecv(void* buff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t, hipStream_t) {
  auto it = fake.peerMeta.find(peer);
  if (it != fake.peerMeta.end()) std::memcpy(buff, it->second.data(), it->second.size() * sizeof(size_t));
  return RecordP2p(false, buff, count, datatype, peer);
}
ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t, int root, ncclComm_t,
                           hipStream_t) {
  fake.broadcasts.push_back({sendbuff, recvbuff, count, root});
  return ncclSuccess;
}

#if defined(ENABLE_ROCSHMEM_GIN)
// The GIN-SDMA launchers (src/algorithms/gin/sdma/*.cu) have no fakes file yet.
ncclResult_t ncclAllGatherGinSdma(const void* s, void* r, size_t n, ncclDataType_t t, ncclComm* c, hipStream_t st) {
  return RecordAddon("ncclAllGatherGinSdma", s, r, n, t, ncclNumOps, c, st);
}
ncclResult_t ncclAllToAllGinSdma(const void* s, void* r, size_t n, ncclDataType_t t, ncclComm* c, hipStream_t st) {
  return RecordAddon("ncclAllToAllGinSdma", s, r, n, t, ncclNumOps, c, st);
}
ncclResult_t ncclAllReduceGinSdma(const void* s, void* r, size_t n, ncclDataType_t t, ncclRedOp_t o, ncclComm* c,
                                  hipStream_t st) {
  return RecordAddon("ncclAllReduceGinSdma", s, r, n, t, o, c, st);
}
#endif

namespace {

using DdaSig = ncclResult_t(const void*, void*, size_t, ncclDataType_t, ncclComm*, hipStream_t);
using DdaOpSig = ncclResult_t(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm*, hipStream_t);
using DdaCappedOpSig =
    ncclResult_t(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm*, hipStream_t, rcclDdaLaunchCap);
using DdaRootSig = ncclResult_t(const void*, void*, size_t, ncclDataType_t, int, ncclComm*, hipStream_t);
#define ADDON_HOOK(hook, fn)                                                                           \
  ScopedHook<DdaSig> hook##_{g_##hook,                                                                 \
                             [](const void* s, void* r, size_t n, ncclDataType_t t, ncclComm* c,      \
                                hipStream_t st) { return RecordAddon(fn, s, r, n, t, ncclNumOps, c, st); }};
#define ADDON_ROOT_HOOK(hook, fn)                                                                      \
  ScopedHook<DdaRootSig> hook##_{g_##hook, [](const void* s, void* r, size_t n, ncclDataType_t t, int root, \
                                              ncclComm* c, hipStream_t st) {                           \
    return RecordRootAddon(fn, s, r, n, t, root, c, st);                                                \
  }};
#define ADDON_OP_HOOK(hook, fn)                                                                        \
  ScopedHook<DdaOpSig> hook##_{g_##hook,                                                               \
                               [](const void* s, void* r, size_t n, ncclDataType_t t, ncclRedOp_t o,   \
                                  ncclComm* c, hipStream_t st) { return RecordAddon(fn, s, r, n, t, o, c, st); }};
#define ADDON_CAPPED_HOOK(hook, fn)                                                                    \
  ScopedHook<DdaCappedOpSig> hook##_{g_##hook, [](const void* s, void* r, size_t n, ncclDataType_t t, ncclRedOp_t o, \
                                                  ncclComm* c, hipStream_t st, rcclDdaLaunchCap cap) {             \
    fake.ddaCaps.push_back(cap);                                                                       \
    return RecordAddon(fn, s, r, n, t, o, c, st);                                                      \
  }};

// The shared fakes' hooks, routed into `fake` for the life of a test.
struct SharedHooks {
  ScopedHook<hipError_t(int*)> getDevice{g_hipGetDevice, [](int* dev) {
    *dev = fake.currentDevice;
    return fake.getDeviceResult;
  }};
  ScopedHook<hipError_t(int)> setDevice{g_hipSetDevice, [](int dev) {
    fake.trace.push_back("setDevice " + std::to_string(dev));
    if (++fake.setDeviceCalls == fake.setDeviceFailAt) return hipErrorInvalidDevice;
    fake.currentDevice = dev;
    return hipSuccess;
  }};
  // hip_fakes.cc records each copy in g_hipMemcpyAsyncArgs; this adds the order, the scripted result and the copy.
  ScopedHook<hipError_t(void*, const void*, size_t, hipMemcpyKind, hipStream_t)> memcpyAsync{
      g_hipMemcpyAsync, [](void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
        fake.trace.push_back("memcpy");
        if (dst == nullptr || src == nullptr) {
          ADD_FAILURE() << "hipMemcpyAsync with a null pointer";
          return hipErrorInvalidValue;
        }
        if (!fake.memcpyResults.empty()) {
          hipError_t res = fake.memcpyResults.front();
          fake.memcpyResults.pop_front();
          if (res != hipSuccess) return res;
        }
        std::memcpy(dst, src, bytes);
        return hipSuccess;
      }};
  ScopedHook<hipError_t(hipStream_t)> streamSync{g_hipStreamSynchronize, [](hipStream_t) {
    fake.trace.push_back("sync");
    return fake.syncResult;
  }};
  ScopedHook<hipError_t()> lastError{g_hipGetLastError, [] { return fake.lastError; }};
  ScopedHook<hipError_t(const void*, dim3, dim3, void**, size_t, hipStream_t)> launch{
      g_hipLaunchKernel, [](const void* fn, dim3 grid, dim3 block, void** args, size_t shmem, hipStream_t stream) {
        RecordLaunch(fn, grid, block, args, shmem, stream, nullptr);
        return hipSuccess;
      }};
  ScopedHook<hipError_t(const void*, dim3, dim3, void**, size_t, hipStream_t, hipEvent_t, hipEvent_t, int)> extLaunch{
      g_hipExtLaunchKernel, [](const void* fn, dim3 grid, dim3 block, void** args, size_t shmem, hipStream_t stream,
                               hipEvent_t, hipEvent_t stop, int) {
        RecordLaunch(fn, grid, block, args, shmem, stream, stop);
        return hipSuccess;
      }};
  ScopedHook<ncclResult_t(const RecorderCall&)> record{g_recorderCall, [](const RecorderCall& c) {
    fake.trace.push_back("record");
    fake.recorded.push_back({static_cast<rccl::rcclCall_t>(c.type), c.sendbuff, c.recvbuff, c.count, c.root,
                             c.sendcounts, c.rdispls});
    return fake.recordResult;
  }};
  ScopedHook<ncclResult_t(ncclComm*)> symkInit{g_symkInitOnce, [](ncclComm*) { return fake.symkInitResult; }};
  ScopedHook<bool(ncclComm*, ncclFunc_t, int, ncclDataType_t, size_t)> symkAvailable{
      g_symkAvailable, [](ncclComm*, ncclFunc_t coll, int red, ncclDataType_t ty, size_t nElts) {
        fake.symkQueries.push_back({coll, red, ty, nElts});
        return fake.symkAvailable;
      }};
  ScopedHook<ncclResult_t(ncclDevrWindow*, ncclDevrWindow*, ncclSymRegType_t*)> regType{
      g_getSymRegType, [](ncclDevrWindow* sendWin, ncclDevrWindow* recvWin, ncclSymRegType_t* winRegType) {
        fake.regTypeArgs.push_back({sendWin, recvWin});
        *winRegType = fake.regType;
        return fake.regTypeResult;
      }};
  ScopedHook<ncclResult_t(ncclComm*, void const*, ncclDevrWindow**)> findWindow{
      g_devrFindWindow, [](ncclComm*, void const* userPtr, ncclDevrWindow** outWin) {
        fake.trace.push_back("findWindow");
        if (userPtr != nullptr && userPtr == fake.findWindowFailPtr) return ncclInternalError;
        auto it = fake.windows.find(userPtr);
        *outWin = it == fake.windows.end() ? nullptr : it->second;
        return ncclSuccess;
      }};
  ScopedHook<bool(ncclDevrWindow*)> sysmem{g_devrWindowHasSysmemSegment,
                                           [](ncclDevrWindow* win) { return fake.sysmemWindows.count(win) != 0; }};
  ScopedHook<ncclResult_t(ncclCudaGraph*, hipStream_t, int)> capturing{
      g_cudaGetCapturingGraph, [](ncclCudaGraph* graph, hipStream_t, int graphUsageMode) {
        fake.captureModes.push_back(graphUsageMode);
        graph->graphId = fake.capturing ? 7 : ULLONG_MAX;
        return fake.captureResult;
      }};
  ScopedHook<ncclResult_t(void**, size_t)> memAlloc{g_ncclMemAlloc, [](void** ptr, size_t size) {
    fake.trace.push_back("memAlloc");
    fake.memAllocSizes.push_back(size);
    if (static_cast<int>(fake.memAllocSizes.size()) == fake.memAllocFailAt) return ncclSystemError;
    *ptr = std::calloc(size, 1);
    fake.memAllocs.push_back(*ptr);
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(void*, void*, int)> allGather{g_bootstrapAllGather, [](void*, void* allData, int) {
    fake.trace.push_back("allGather");
    uint8_t* flags = static_cast<uint8_t*>(allData);
    for (size_t r = 0; r < fake.peerFlags.size(); r++) {
      if (flags[r] == 0 || flags[r] == 1) fake.gatheredOwnFlag.push_back(flags[r]);
    }
    if (fake.bootstrapResult != ncclSuccess) return fake.bootstrapResult;
    for (size_t r = 0; r < fake.peerFlags.size(); r++) {
      if (fake.peerFlags[r] != 0xff) flags[r] = fake.peerFlags[r];
    }
    return ncclSuccess;
  }};

  // enqueue/enqueue.cc
  ScopedHook<ncclResult_t(ncclInfo*)> enqueueCheck{g_enqueueCheck, [](ncclInfo* info) {
    fake.trace.push_back(std::string("enqueue ") + info->opName);
    std::vector<size_t> sizes;
    if (info->sizes != nullptr) {
      const size_t n = info->comm->nRanks;
      sizes.assign(info->sizes, info->sizes + 4 * n * n);
    }
    fake.enqueued.push_back({*info, info->comm != nullptr && info->comm->enableDirectReduceScatter, sizes,
                             info->comm != nullptr ? info->comm->doneEvent : nullptr});
    if (fake.enqueueResults.empty()) return ncclSuccess;
    ncclResult_t res = fake.enqueueResults.front();
    fake.enqueueResults.pop_front();
    return res;
  }};
  ScopedHook<void(const ncclInfo&)> logCollInfo{
      g_rcclLogCollInfo, [](const ncclInfo& info) { fake.trace.push_back(std::string("log ") + info.opName); }};
  ScopedHook<ncclResult_t(ncclComm*, hipStream_t, rcclAddonLaunchState*)> addonBegin{
      g_rcclAddonLaunchBegin, [](ncclComm*, hipStream_t, rcclAddonLaunchState* state) {
        fake.trace.push_back("begin");
        fake.addonForceOrdering.push_back(state->forceDoneEventOrdering);
        return fake.addonBeginResult;
      }};
  ScopedHook<ncclResult_t(ncclComm*, hipStream_t, const rcclAddonLaunchState&, ncclResult_t)> addonEnd{
      g_rcclAddonLaunchEnd, [](ncclComm*, hipStream_t, const rcclAddonLaunchState&, ncclResult_t res) {
        fake.trace.push_back("end");
        fake.addonEndSeen = res;
        return res;
      }};

  // config/collconfig.cc
  ScopedHook<ncclResult_t(const ncclCollConfig_t*, ncclCollConfig_t*)> parseConfig{
      g_parseCollConfig, [](const ncclCollConfig_t* config, ncclCollConfig_t* internal) {
        fake.parsedConfig = config;
        if (fake.parseResult != ncclSuccess) return fake.parseResult;
        *internal = *config;
        return ncclSuccess;
      }};

  // rccl_wrap.cc
  ScopedHook<ncclResult_t(ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, hipStream_t, bool, bool,
                          rcclCollDecision*)>
      selectAllReduce{g_rcclSelectAllReduce, [](ncclComm*, const void* s, void* r, size_t n, ncclDataType_t,
                                                ncclRedOp_t op, hipStream_t st, bool q, bool h, rcclCollDecision* d) {
        return RecordSelect("AllReduce", s, r, n, op, st, q, h, d);
      }};
  ScopedHook<ncclResult_t(ncclComm*, const void*, void*, size_t, ncclDataType_t, hipStream_t, bool, bool,
                          rcclCollDecision*)>
      selectAllGather{g_rcclSelectAllGather, [](ncclComm*, const void* s, void* r, size_t n, ncclDataType_t,
                                                hipStream_t st, bool q, bool h, rcclCollDecision* d) {
        return RecordSelect("AllGather", s, r, n, ncclNumOps, st, q, h, d);
      }};
  ScopedHook<ncclResult_t(ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, bool, rcclCollDecision*,
                          bool)>
      selectReduceScatter{g_rcclSelectReduceScatter, [](ncclComm*, const void* s, void* r, size_t n, ncclDataType_t,
                                                        ncclRedOp_t op, bool q, rcclCollDecision* d, bool h) {
        return RecordSelect("ReduceScatter", s, r, n, op, nullptr, q, h, d);
      }};
  ScopedHook<ncclResult_t(ncclComm*, const void*, void*, size_t, ncclDataType_t, hipStream_t, bool, bool,
                          rcclCollDecision*)>
      selectAlltoAll{g_rcclSelectAlltoAll, [](ncclComm*, const void* s, void* r, size_t n, ncclDataType_t,
                                              hipStream_t st, bool q, bool h, rcclCollDecision* d) {
        return RecordSelect("AlltoAll", s, r, n, ncclNumOps, st, q, h, d);
      }};
  ScopedHook<ncclResult_t(ncclComm*, size_t, ncclDataType_t, int, bool, rcclCollDecision*)> selectBroadcast{
      g_rcclSelectBroadcast, [](ncclComm*, size_t n, ncclDataType_t, int root, bool q, rcclCollDecision* d) {
        ncclResult_t res = RecordSelect("Broadcast", nullptr, nullptr, n, ncclNumOps, nullptr, q, false, d);
        fake.selects.back().root = root;
        return res;
      }};
  ScopedHook<bool(const ncclComm*, size_t, size_t, bool, const char*)> ddaEnabled{
      g_rcclDdaEnabled, [](const ncclComm*, size_t totalBytes, size_t threshold, bool query, const char*) {
        fake.ddaEnabledCalls.push_back({totalBytes, threshold, query});
        return fake.ddaEnabled;
      }};
  ScopedHook<size_t(const ncclComm*, ncclFunc_t)> ddaThreshold{g_rcclDdaEntryThreshold,
                                                               [](const ncclComm*, ncclFunc_t func) {
                                                                 fake.thresholdFuncs.push_back(func);
                                                                 return fake.ddaThreshold;
                                                               }};
  ScopedHook<ncclResult_t(int, const char**)> algoName{g_rcclGetAlgoName, [](int algo, const char** name) {
    *name = "ADDON";
    return ncclSuccess;
  }};
  ScopedHook<bool(ncclComm*, size_t&)> useAgDirect{g_rcclUseAllGatherDirect, [](ncclComm* comm, size_t& msgSize) {
    return fake.useAgDirect && fake.useAgDirect(comm, msgSize);
  }};
  ScopedHook<bool(ncclComm*, size_t&)> useRsDirect{g_rcclUseReduceScatterDirect, [](ncclComm* comm, size_t& msgSize) {
    return fake.useRsDirect && fake.useRsDirect(comm, msgSize);
  }};

  // ce_coll.cc
  ScopedHook<bool(ncclComm*, ncclDataType_t, ncclSymRegType_t, bool, bool)> ceElig{
      g_ceAlltoAllvEligible, [](ncclComm*, ncclDataType_t datatype, ncclSymRegType_t regType, bool sysmem,
                                bool capturing) {
        fake.ceEligCalls.push_back({datatype, regType, nullptr, nullptr, sysmem, capturing});
        return fake.ceElig;
      }};
  ScopedHook<bool(ncclComm*, ncclDataType_t, ncclSymRegType_t, ncclDevrWindow*, ncclDevrWindow*, bool, bool)> hierElig{
      g_hierCeAlltoAllvEligible, [](ncclComm*, ncclDataType_t datatype, ncclSymRegType_t regType,
                                    ncclDevrWindow* sendWin, ncclDevrWindow* recvWin, bool sysmem, bool capturing) {
        fake.hierEligCalls.push_back({datatype, regType, sendWin, recvWin, sysmem, capturing});
        return fake.hierElig;
      }};
  ScopedHook<ncclResult_t(ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, hipStream_t,
                          ncclDevrWindow*, ncclCeCollArgs*)>
      ceAllReduce{g_ceAllReduce, [](ncclComm*, const void* sendbuff, void* recvbuff, size_t count,
                                    ncclDataType_t datatype, ncclRedOp_t op, hipStream_t, ncclDevrWindow* win,
                                    ncclCeCollArgs* args) {
        fake.trace.push_back("ceAllReduce");
        fake.ceArs.push_back({sendbuff, recvbuff, count, datatype, op, win, args});
        return fake.ceArResult;
      }};
  ScopedHook<ncclResult_t(ncclComm*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, hipStream_t,
                          ncclDevrWindow*, ncclCeCollArgs*)>
      ceReduceScatter{g_ceReduceScatter, [](ncclComm*, const void* sendbuff, void* recvbuff, size_t count,
                                            ncclDataType_t datatype, ncclRedOp_t op, hipStream_t, ncclDevrWindow* win,
                                            ncclCeCollArgs* args) {
        fake.trace.push_back("ceReduceScatter");
        fake.ceArs.push_back({sendbuff, recvbuff, count, datatype, op, win, args});
        return fake.ceArResult;
      }};

  // group.cc and init.cc
  ScopedHook<ncclResult_t()> groupStart{g_ncclGroupStart, [] {
    fake.trace.push_back("groupStart");
    if (fake.groupStartResult == ncclSuccess) ++ncclGroupDepth;
    return fake.groupStartResult;
  }};
  ScopedHook<ncclResult_t()> groupEnd{g_ncclGroupEnd, [] {
    fake.trace.push_back("groupEnd");
    fake.groupErrorAtEnd = ncclGroupError;
    if (ncclGroupDepth > 0) --ncclGroupDepth;
    if (ncclGroupDepth == 0) ncclGroupError = ncclSuccess;
    // Note: doesn't call ncclProfilerStopGroupApiEvent()
    return fake.groupEndResult;
  }};
  ScopedHook<ncclResult_t(const ncclComm_t, int*)> commCount{g_commCount, [](const ncclComm_t comm, int* count) {
    *count = comm->nRanks;
    return fake.commCountResult;
  }};
  ScopedHook<ncclResult_t(const ncclComm_t, int*)> userRank{g_commUserRank, [](const ncclComm_t comm, int* rank) {
    *rank = comm->rank;
    return fake.userRankResult;
  }};

  // plugin/profiler.cc
  ScopedHook<ncclResult_t(ncclInfo*, bool)> groupApiStart{g_profilerStartGroupApiEvent, [](ncclInfo*, bool) {
    if (ncclProfilerPluginLoaded()) fake.trace.push_back("profGroupApiStart");
    return fake.profStartResult;
  }};
  ScopedHook<ncclResult_t()> groupApiStop{g_profilerStopGroupApiEvent, []() {
    if (ncclProfilerPluginLoaded()) fake.trace.push_back("profGroupApiStop");
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(ncclInfo*, bool)> collApiStart{g_profilerStartCollApiEvent, [](ncclInfo* info, bool) {
    // ncclProfilerStartCollApiEvent uses ncclFuncToString(info->coll) rather than info->opName
    if (ncclProfilerPluginLoaded())
      fake.trace.push_back(std::string("profCollApiStart ") + ncclFuncToString(info->coll));
    return fake.profStartResult;
  }};
  ScopedHook<ncclResult_t()> collApiStop{g_profilerStopCollApiEvent, []() {
    if (ncclProfilerPluginLoaded()) fake.trace.push_back("profCollApiStop");
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(ncclInfo*, bool, struct ncclProfilerEventRef*, struct ncclProfilerEventRef*)> addonStart{
      g_profilerStartAddonEvent, [](ncclInfo* info, bool, struct ncclProfilerEventRef*, struct ncclProfilerEventRef*) {
        // ncclProfilerStartAddonEvent uses ncclFuncToString(info->coll) rather than info->opName
        if (ncclProfilerPluginLoaded()) {
          fake.trace.push_back("profGroupStart");
          fake.trace.push_back(std::string("profCollStart ") + ncclFuncToString(info->coll));
        }
        return fake.profStartResult;
      }};
  ScopedHook<ncclResult_t(struct ncclProfilerEventRef*, struct ncclProfilerEventRef*)> addonStop{
      g_profilerStopAddonEvent, [](struct ncclProfilerEventRef*, struct ncclProfilerEventRef*) {
        if (ncclProfilerPluginLoaded()) {
          fake.trace.push_back("profCollStop");
          fake.trace.push_back("profGroupStop");
        }
        return ncclSuccess;
      }};
  ScopedHook<ncclResult_t(ncclComm*, ncclCeCollArgs*, hipStream_t)> ceCollStart{
      g_profilerStartCeCollEvent, [](ncclComm*, ncclCeCollArgs* args, hipStream_t) {
        if (ncclProfilerPluginLoaded()) {
          fake.trace.push_back("profCeCollStart");
          fake.profArgs = *args;
        }
        return fake.profStartResult;
      }};
  ScopedHook<ncclResult_t(ncclComm*, ncclCeCollArgs*, hipStream_t)> ceCollStop{
      g_profilerStopCeCollEvent, [](ncclComm*, ncclCeCollArgs*, hipStream_t) {
        if (ncclProfilerPluginLoaded()) fake.trace.push_back("profCeCollStop");
        return ncclSuccess;
      }};

  // src/algorithms/dda launchers
  ADDON_HOOK(allGatherDdaFabricLL, "ncclAllGatherDdaFabricLL")
  ADDON_HOOK(allGatherDdaFabricLL128, "ncclAllGatherDdaFabricLL128")
  ADDON_HOOK(allGatherDdaFabric, "ncclAllGatherDdaFabric")
  ADDON_HOOK(allGatherDdaIpc, "ncclAllGatherDdaIpc")
  ADDON_HOOK(allToAllDdaFabricLL, "ncclAllToAllDdaFabricLL")
  ADDON_HOOK(allToAllDdaFabricLL128, "ncclAllToAllDdaFabricLL128")
  ADDON_HOOK(allToAllDdaFabric, "ncclAllToAllDdaFabric")
  ADDON_HOOK(allToAllDdaIpc, "ncclAllToAllDdaIpc")
  ADDON_CAPPED_HOOK(allReduceDdaFabricLL, "ncclAllReduceDdaFabricLL")
  ADDON_CAPPED_HOOK(allReduceDdaFabricLL128, "ncclAllReduceDdaFabricLL128")
  ADDON_CAPPED_HOOK(allReduceDdaFabric, "ncclAllReduceDdaFabric")
  ADDON_OP_HOOK(allReduceDdaIpc, "ncclAllReduceDdaIpc")
  ADDON_OP_HOOK(reduceScatterDdaFabricLL, "ncclReduceScatterDdaFabricLL")
  ADDON_OP_HOOK(reduceScatterDdaFabricLL128, "ncclReduceScatterDdaFabricLL128")
  ADDON_OP_HOOK(reduceScatterDdaFabric, "ncclReduceScatterDdaFabric")
  ADDON_OP_HOOK(reduceScatterDdaIpc, "ncclReduceScatterDdaIpc")
  ADDON_ROOT_HOOK(broadcastDdaFabricLL, "ncclBroadcastDdaFabricLL")
  ADDON_ROOT_HOOK(broadcastDdaFabricLL128, "ncclBroadcastDdaFabricLL128")

  // src/hier_host.cc
  ADDON_OP_HOOK(hostHierAllReduce, "rcclHostHierAllReduce")
  // src/algorithms/direct_a2a
  ADDON_OP_HOOK(allReduceDirectA2a, "rcclDirectA2aAllReduce")
};
#undef ADDON_HOOK
#undef ADDON_ROOT_HOOK
#undef ADDON_OP_HOOK
#undef ADDON_CAPPED_HOOK

class CollectivesMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    fake = Fakes{};
    ncclGroupDepth = 0;
    ncclGroupError = ncclSuccess;
    rccl::Recorder::instance().skip(false);
    g_recorderSkips.clear();

    comm_ = MakeComm(kRank, kNRanks);
    comm_->nNodes = 1;
    comm_->cudaDev = kCudaDev;
    comm_->config.graphUsageMode = 2;
  }

  void TearDown() override {
    ncclGroupDepth = 0;
    ncclGroupError = ncclSuccess;
    rccl::Recorder::instance().skip(false);
    g_recorderSkips.clear();
    for (void* p : fake.memAllocs) std::free(p);
    fake.memAllocs.clear();
    ResetHipFakes();       // g_hipMemcpyAsyncArgs
    ResetRcclWrapFakes();  // g_rcclParamDdaEnable
  }

  std::unique_ptr<ncclComm> MakeComm(int rank, int nRanks) {
    auto comm = std::make_unique<ncclComm>();
    comm->rank = rank;
    comm->nRanks = nRanks;
    comm->archName = arch_;
    return comm;
  }

  void SetArch(const char* arch) { std::snprintf(arch_, sizeof(arch_), "%s", arch); }

  const ncclInfo& Info(size_t i = 0) { return fake.enqueued.at(i).info; }

  ncclResult_t AllGather(size_t count = kCount) {
    return ncclAllGather_impl(send_.data(), recv_.data(), count, ncclFloat32, comm_.get(), stream_);
  }
  ncclResult_t AlltoAll(size_t count = kCount) {
    return ncclAlltoAll_impl(send_.data(), recv_.data(), count, ncclFloat32, comm_.get(), stream_);
  }
  ncclResult_t AllReduce(size_t count = kCount) {
    return ncclAllReduce_impl(send_.data(), recv_.data(), count, ncclFloat32, ncclProd, comm_.get(), stream_);
  }
  ncclResult_t Broadcast(int root = kRoot) {
    return ncclBroadcast_impl(send_.data(), recv_.data(), kCount, ncclFloat32, root, comm_.get(), stream_);
  }
  ncclResult_t ReduceScatter(size_t count = kCount) {
    return ncclReduceScatter_impl(send_.data(), recv_.data(), count, ncclFloat32, ncclMin, comm_.get(), stream_);
  }

  void Decide(int algo) { fake.decision.algo = algo; }

  // Expected trace, based on ncclProfilerPluginLoaded() and result
  std::vector<std::string> ExpectTrace(const char* fn, const std::string& coll, ncclResult_t result) {
    if (!ncclProfilerPluginLoaded()) {
      // No profiler plugin loaded, so profiler events are not logged.
      return {"record", "select", "log " + coll, "begin", fn, "end"};
    }
    if (result == ncclSuccess) {
      // Launch is successful (addonResult = ncclSuccess), so Group and Coll events are logged.
      return {"record", "select", "log " + coll, "begin",
              "profGroupApiStart", "profCollApiStart "+ coll, fn,
              "profGroupStart", "profCollStart " + coll, "profCollStop", "profGroupStop",
              "profCollApiStop", "end", "profGroupApiStop"};
    } else {
      // Launch is unsuccessful (addonResult = ncclRemoteError), so Group and Coll events are not logged.
      return {"record", "select", "log " + coll, "begin",
              "profGroupApiStart", "profCollApiStart "+ coll, fn,
              "profCollApiStop", "end", "profGroupApiStop"};
    }
  }

  // Each addon arm of one collective: bracketed by the launch prologue/epilogue, no enqueue.
  struct AddonArm {
    int algo;
    const char* fn;
  };
  void ExpectAddonArms(const std::vector<AddonArm>& arms, const std::function<ncclResult_t()>& call, ncclRedOp_t op,
                       const std::string& coll) {
    for (const AddonArm& arm : arms) {
      SCOPED_TRACE(arm.fn);
      Decide(arm.algo);
      for (auto&& result : {ncclRemoteError, ncclSuccess}) {
        SCOPED_TRACE(result);

        // Reset fake and comm_
        fake.trace.clear();
        fake.addons.clear();
        fake.enqueued.clear();
        fake.addonEndSeen = ncclInternalError;
        comm_->opCount = 0u;

        fake.addonResult = result;
        EXPECT_EQ(result, call());
        EXPECT_EQ(ExpectTrace(arm.fn, coll, result), fake.trace);
        EXPECT_EQ((result == ncclSuccess ? 1u : 0u), comm_->opCount);  // only a successful launch advances it
        EXPECT_EQ(result, fake.addonEndSeen);
        ASSERT_EQ(1u, fake.addons.size());
        EXPECT_EQ(send_.data(), fake.addons[0].sendbuff);
        EXPECT_EQ(recv_.data(), fake.addons[0].recvbuff);
        EXPECT_EQ(kCount, fake.addons[0].count);
        EXPECT_EQ(ncclFloat32, fake.addons[0].datatype);
        EXPECT_EQ(op, fake.addons[0].op);
        EXPECT_EQ(comm_.get(), fake.addons[0].comm);
        EXPECT_EQ(stream_, fake.addons[0].stream);
        EXPECT_TRUE(fake.enqueued.empty());
      }
    }
    fake.addonResult = ncclSuccess;
  }

  char arch_[16] = "gfx942";
  std::unique_ptr<ncclComm> comm_;
  hipStream_t stream_ = reinterpret_cast<hipStream_t>(0x5a);
  std::vector<float> send_ = std::vector<float>(kCount * kNRanks);
  std::vector<float> recv_ = std::vector<float>(kCount * kNRanks);
  std::vector<std::string> params_;
  ScopedHook<int64_t(const char*, int64_t)> paramHook_{g_loadParam, [this](const char* env, int64_t deftVal) {
    params_.push_back(env);
    return deftVal;
  }};
  SharedHooks hooks_;
};

// String helpers

// ncclFuncAlltoAllPivot is RCCL-only and has no case. Pins AICOMRCCL-2981; a fix flips this pin.
TEST_F(CollectivesMicrotest, FuncToString_NamesEveryHostFunc) {
  const std::vector<std::pair<ncclFunc_t, const char*>> names = {
      {ncclFuncAllGather, "AllGather"}, {ncclFuncAllReduce, "AllReduce"},   {ncclFuncAlltoAll, "AlltoAll"},
      {ncclFuncAlltoAllv, "AlltoAllv"}, {ncclFuncBroadcast, "Broadcast"},   {ncclFuncGather, "Gather"},
      {ncclFuncRecv, "Recv"},           {ncclFuncReduce, "Reduce"},         {ncclFuncReduceScatter, "ReduceScatter"},
      {ncclFuncScatter, "Scatter"},     {ncclFuncSendRecv, "SendRecv"},     {ncclFuncSend, "Send"},
      {ncclFuncPutSignal, "PutSignal"}, {ncclFuncSignal, "Signal"},         {ncclFuncWaitSignal, "WaitSignal"},
      {ncclFuncAlltoAllPivot, "Invalid"}, {ncclNumFuncs, "Invalid"}};
  for (const auto& [fn, name] : names) EXPECT_STREQ(name, ncclFuncToString(fn)) << fn;
}

TEST_F(CollectivesMicrotest, DevRedOpToString_NamesEveryDeviceOp) {
  EXPECT_STREQ("Sum", ncclDevRedOpToString(ncclDevSum));
  EXPECT_STREQ("Prod", ncclDevRedOpToString(ncclDevProd));
  EXPECT_STREQ("MinMax", ncclDevRedOpToString(ncclDevMinMax));
  EXPECT_STREQ("PreMulSum", ncclDevRedOpToString(ncclDevPreMulSum));
  EXPECT_STREQ("SumPostDiv", ncclDevRedOpToString(ncclDevSumPostDiv));
  EXPECT_STREQ("Unknown", ncclDevRedOpToString(ncclNumDevRedOps));
}

// ncclUint8 has no case, so it logs as "Unknown". Pins AICOMRCCL-2981; a fix flips this pin.
TEST_F(CollectivesMicrotest, DatatypeToString_NamesEveryTypeButUint8) {
  const std::vector<std::pair<ncclDataType_t, const char*>> names = {
      {ncclInt8, "ncclInt8"},       {ncclInt32, "ncclInt32"},           {ncclUint32, "ncclUint32"},
      {ncclInt64, "ncclInt64"},     {ncclUint64, "ncclUint64"},         {ncclFloat16, "ncclFloat16"},
      {ncclFloat32, "ncclFloat32"}, {ncclFloat64, "ncclFloat64"},       {ncclBfloat16, "ncclBfloat16"},
      {ncclFloat8e4m3, "ncclFloat8e4m3"}, {ncclFloat8e5m2, "ncclFloat8e5m2"}, {ncclUint8, "Unknown"}};
  for (const auto& [type, name] : names) EXPECT_STREQ(name, ncclDatatypeToString(type)) << type;
}

TEST_F(CollectivesMicrotest, AlgoAndProtoToString_NameEveryValue) {
  EXPECT_STREQ("TREE", ncclAlgoToString(NCCL_ALGO_TREE));
  EXPECT_STREQ("RING", ncclAlgoToString(NCCL_ALGO_RING));
  EXPECT_STREQ("COLLNET_DIRECT", ncclAlgoToString(NCCL_ALGO_COLLNET_DIRECT));
  EXPECT_STREQ("COLLNET_CHAIN", ncclAlgoToString(NCCL_ALGO_COLLNET_CHAIN));
  EXPECT_STREQ("NVLS", ncclAlgoToString(NCCL_ALGO_NVLS));
  EXPECT_STREQ("NVLS_TREE", ncclAlgoToString(NCCL_ALGO_NVLS_TREE));
  EXPECT_STREQ("PAT", ncclAlgoToString(NCCL_ALGO_PAT));
  EXPECT_STREQ("Unknown", ncclAlgoToString(NCCL_NUM_ALGORITHMS));
  EXPECT_STREQ("LL", ncclProtoToString(NCCL_PROTO_LL));
  EXPECT_STREQ("LL128", ncclProtoToString(NCCL_PROTO_LL128));
  EXPECT_STREQ("SIMPLE", ncclProtoToString(NCCL_PROTO_SIMPLE));
  EXPECT_STREQ("Unknown", ncclProtoToString(NCCL_NUM_PROTOCOLS));
}

TEST_F(CollectivesMicrotest, TypeSize_CoversEveryType) {
  for (ncclDataType_t t : {ncclInt8, ncclUint8, ncclFloat8e4m3, ncclFloat8e5m2}) EXPECT_EQ(1, ncclTypeSize(t)) << t;
  for (ncclDataType_t t : {ncclFloat16, ncclBfloat16}) EXPECT_EQ(2, ncclTypeSize(t)) << t;
  for (ncclDataType_t t : {ncclInt32, ncclUint32, ncclFloat32}) EXPECT_EQ(4, ncclTypeSize(t)) << t;
  for (ncclDataType_t t : {ncclInt64, ncclUint64, ncclFloat64}) EXPECT_EQ(8, ncclTypeSize(t)) << t;
  EXPECT_EQ(-1, ncclTypeSize(ncclNumTypes));
}

TEST_F(CollectivesMicrotest, AlltoAllPivotEnable_ReadsItsEnvWithDefaultOff) {
  EXPECT_EQ(0, rcclParamAlltoAllPivotEnable());
  EXPECT_EQ(std::vector<std::string>{"RCCL_ALL_TO_ALL_PIVOT_ENABLE"}, params_);
}

// Dispatch helpers

TEST_F(CollectivesMicrotest, AllReduceDda_SymmetricEligibleNeverTakesDda) {
  fake.ddaEnabled = true;
  EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm_.get(), kCount, ncclFloat32, true, false));
  EXPECT_TRUE(fake.ddaEnabledCalls.empty());
  EXPECT_TRUE(fake.thresholdFuncs.empty());
}

TEST_F(CollectivesMicrotest, AllReduceDda_Gfx1250FabricRunsEvenWhenCeIsAllowed) {
  SetArch("gfx1250");
  fake.ddaEnabled = true;
  fake.ddaThreshold = 4096;
  EXPECT_TRUE(rcclAllReduceShouldTakeDdaPath(comm_.get(), kCount, ncclFloat16, false, false));
  ASSERT_EQ(1u, fake.ddaEnabledCalls.size());
  EXPECT_EQ(kCount * 2, fake.ddaEnabledCalls[0].totalBytes);
  EXPECT_EQ(4096u, fake.ddaEnabledCalls[0].threshold);
  EXPECT_FALSE(fake.ddaEnabledCalls[0].query);
  EXPECT_EQ(std::vector<ncclFunc_t>{ncclFuncAllReduce}, fake.thresholdFuncs);
}

TEST_F(CollectivesMicrotest, AllReduceDda_MessageOverTheThresholdIsRejected) {
  fake.ddaThreshold = 64;
  EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm_.get(), kCount, ncclFloat64, false, false));
  ASSERT_EQ(1u, fake.ddaEnabledCalls.size());
  EXPECT_EQ(kCount * 8, fake.ddaEnabledCalls[0].totalBytes);
  EXPECT_EQ(64u, fake.ddaEnabledCalls[0].threshold);
  EXPECT_EQ(std::vector<ncclFunc_t>{ncclFuncAllReduce}, fake.thresholdFuncs);
}

TEST_F(CollectivesMicrotest, AllReduceDda_Gfx1250WithoutDdaEnabledReturnsFalse) {
  SetArch("gfx1250");
  EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm_.get(), kCount, ncclFloat32, false, false));
  EXPECT_EQ(1u, fake.ddaEnabledCalls.size());
}

TEST_F(CollectivesMicrotest, AllReduceDda_TakesDdaWhenNothingElseServesTheCall) {
  fake.ddaEnabled = true;
  EXPECT_TRUE(rcclAllReduceShouldTakeDdaPath(comm_.get(), kCount, ncclFloat32, false, false));
  EXPECT_EQ(1u, fake.thresholdFuncs.size());
}

TEST_F(CollectivesMicrotest, AlltoAllDda_YieldsToCe) {
  fake.ddaEnabled = true;
  EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(comm_.get(), 1024, true));
  EXPECT_TRUE(fake.ddaEnabledCalls.empty());
}

TEST_F(CollectivesMicrotest, AlltoAllDda_AsksDdaWithTheAlltoAllThreshold) {
  fake.ddaThreshold = 2048;
  EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(comm_.get(), 1024, false));
  fake.ddaEnabled = true;
  EXPECT_TRUE(rcclAlltoAllShouldTakeDdaPath(comm_.get(), 1024, false));
  ASSERT_EQ(2u, fake.ddaEnabledCalls.size());
  EXPECT_EQ(1024u, fake.ddaEnabledCalls[1].totalBytes);
  EXPECT_EQ(2048u, fake.ddaEnabledCalls[1].threshold);
  EXPECT_EQ(ncclFuncAlltoAll, fake.thresholdFuncs.at(1));
}

TEST_F(CollectivesMicrotest, CommIsSuspended_NeedsAMemoryManager) {
  EXPECT_FALSE(ncclCommIsSuspended(nullptr));
  ncclMemManagerTask task{};
  ncclIntruQueueEnqueue(&comm_->suspendTaskQueue, &task);
  EXPECT_FALSE(ncclCommIsSuspended(comm_.get()));
}

TEST_F(CollectivesMicrotest, CommIsSuspended_QueuedOrReleasedSuspendWithoutResume) {
  ncclMemManager manager{};
  comm_->memManager = &manager;
  EXPECT_FALSE(ncclCommIsSuspended(comm_.get()));
  manager.released = 1;
  EXPECT_TRUE(ncclCommIsSuspended(comm_.get()));
  manager.released = 0;
  ncclMemManagerTask suspend{};
  ncclIntruQueueEnqueue(&comm_->suspendTaskQueue, &suspend);
  EXPECT_TRUE(ncclCommIsSuspended(comm_.get()));
  ncclMemManagerTask resume{};
  ncclIntruQueueEnqueue(&comm_->resumeTaskQueue, &resume);
  EXPECT_FALSE(ncclCommIsSuspended(comm_.get()));
  manager.released = 1;
  EXPECT_FALSE(ncclCommIsSuspended(comm_.get()));
}

TEST_F(CollectivesMicrotest, MustUseEnqueuePath_NullCommCheckModeOrSuspend) {
  EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(nullptr));
  EXPECT_FALSE(rcclCollectiveMustUseEnqueuePath(comm_.get()));
  comm_->checkMode = ncclCheckModeDebugLocal;
  EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(comm_.get()));
  comm_->checkMode = ncclCheckModeDefault;
  ncclMemManager manager{};
  manager.released = 1;
  comm_->memManager = &manager;
  EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(comm_.get()));
}

TEST_F(CollectivesMicrotest, EnqueueWillPlan_RequiresCheckModeAndActiveComm) {
  EXPECT_FALSE(rcclCollectiveEnqueueWillPlan(nullptr));
  EXPECT_FALSE(rcclCollectiveEnqueueWillPlan(comm_.get()));
  comm_->checkMode = ncclCheckModeDebugLocal;
  EXPECT_TRUE(rcclCollectiveEnqueueWillPlan(comm_.get()));
  comm_->revokedFlag = 1;
  EXPECT_FALSE(rcclCollectiveEnqueueWillPlan(comm_.get()));
  comm_->revokedFlag = 0;
  ncclMemManager manager{};
  manager.released = 1;
  comm_->memManager = &manager;
  EXPECT_FALSE(rcclCollectiveEnqueueWillPlan(comm_.get()));
  manager.released = 0;
  EXPECT_TRUE(rcclCollectiveEnqueueWillPlan(comm_.get()));
}

TEST_F(CollectivesMicrotest, EnqueueRunsDecision_CeScratchIsCollectiveSpecific) {
  EXPECT_TRUE(rcclEnqueueRunsDecision(ncclFuncAllGather, RCCL_CE_SCRATCH));
  EXPECT_TRUE(rcclEnqueueRunsDecision(ncclFuncAlltoAll, RCCL_CE_SCRATCH));
  EXPECT_FALSE(rcclEnqueueRunsDecision(ncclFuncAllReduce, RCCL_CE_SCRATCH));
  EXPECT_FALSE(rcclEnqueueRunsDecision(ncclFuncReduceScatter, RCCL_CE_SCRATCH));
}

TEST_F(CollectivesMicrotest, EnqueueSetupNeedsSwitch_OnlyForAlgosThatRewriteTheInfo) {
#ifdef ENABLE_ROCSHMEM
  constexpr bool kGdaRewrites = true;
#else
  constexpr bool kGdaRewrites = false;
#endif
  for (int algo = 0; algo < RCCL_ALGO_COUNT; algo++) {
    const bool rewrites =
        algo == RCCL_DIRECT_ALLGATHER || algo == RCCL_A2A_PIVOT || (kGdaRewrites && algo == RCCL_A2A_GDA);
    EXPECT_EQ(rewrites, rcclEnqueueSetupNeedsSwitch(algo)) << algo;
  }
}

TEST_F(CollectivesMicrotest, HierarchicalShuffleBlocks_StepAt64KiBAnd16MiB) {
  EXPECT_EQ(8, hierarchicalShuffleNumBlocks(64 << 10));
  EXPECT_EQ(16, hierarchicalShuffleNumBlocks((64 << 10) + 1));
  EXPECT_EQ(16, hierarchicalShuffleNumBlocks(16 << 20));
  EXPECT_EQ(32, hierarchicalShuffleNumBlocks((16 << 20) + 1));
}

// Symmetric-kernel request

class CollectivesSymmetricMicrotest : public CollectivesMicrotest {
 protected:
  void SetUp() override {
    CollectivesMicrotest::SetUp();
    comm_->symmetricSupport = 1;
    sendWin_.winFlags = NCCL_WIN_COLL_SYMMETRIC;
    recvWin_.winFlags = NCCL_WIN_COLL_SYMMETRIC;
    fake.windows[send_.data()] = &sendWin_;
    fake.windows[recv_.data()] = &recvWin_;
  }
  bool RequestedWin() {
    return isSymmetricKernelRequestedWin(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat32, kCount, &sendWin_,
                                         &recvWin_);
  }
  bool Requested(bool agree) {
    return isSymmetricKernelRequested(comm_.get(), ncclFuncAllGather, ncclDevMinMax, ncclBfloat16, kCount,
                                      send_.data(), recv_.data(), agree);
  }
  ncclDevrWindow sendWin_{};
  ncclDevrWindow recvWin_{};
};

TEST_F(CollectivesSymmetricMicrotest, Win_BothWindowsSymmetricAndKernelAvailable) {
  EXPECT_TRUE(RequestedWin());
  ASSERT_EQ(1u, fake.symkQueries.size());
  EXPECT_EQ(ncclFuncAllReduce, fake.symkQueries[0].coll);
  EXPECT_EQ(ncclDevSum, fake.symkQueries[0].red);
  EXPECT_EQ(ncclFloat32, fake.symkQueries[0].type);
  EXPECT_EQ(kCount, fake.symkQueries[0].nElts);
}

TEST_F(CollectivesSymmetricMicrotest, Win_EachPrerequisiteIsRequired) {
  EXPECT_FALSE(isSymmetricKernelRequestedWin(nullptr, ncclFuncAllReduce, ncclDevSum, ncclFloat32, kCount, &sendWin_,
                                             &recvWin_));
  comm_->symmetricSupport = 0;
  EXPECT_FALSE(RequestedWin());
  comm_->symmetricSupport = 1;
  fake.symkInitResult = ncclInternalError;
  EXPECT_FALSE(RequestedWin());
  EXPECT_TRUE(fake.symkQueries.empty());
  fake.symkInitResult = ncclSuccess;
  fake.symkAvailable = false;
  EXPECT_FALSE(RequestedWin());
  fake.symkAvailable = true;
  EXPECT_FALSE(isSymmetricKernelRequestedWin(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat32, kCount, nullptr,
                                             &recvWin_));
  EXPECT_FALSE(isSymmetricKernelRequestedWin(comm_.get(), ncclFuncAllReduce, ncclDevSum, ncclFloat32, kCount, &sendWin_,
                                             nullptr));
  sendWin_.winFlags = 0;
  EXPECT_FALSE(RequestedWin());
  sendWin_.winFlags = NCCL_WIN_COLL_SYMMETRIC;
  recvWin_.winFlags = 0;
  EXPECT_FALSE(RequestedWin());
}

TEST_F(CollectivesSymmetricMicrotest, Request_LooksUpBothBuffersAndAnswersLocally) {
  comm_->bootstrap = reinterpret_cast<void*>(0xb007);
  EXPECT_TRUE(Requested(false));
  EXPECT_EQ((std::vector<std::string>{"findWindow", "findWindow"}), fake.trace);
  ASSERT_EQ(1u, fake.symkQueries.size());
  EXPECT_EQ(ncclFuncAllGather, fake.symkQueries[0].coll);
  EXPECT_EQ(ncclDevMinMax, fake.symkQueries[0].red);
  EXPECT_EQ(ncclBfloat16, fake.symkQueries[0].type);
  fake.windows.erase(recv_.data());
  EXPECT_FALSE(Requested(false));
  EXPECT_FALSE(isSymmetricKernelRequested(nullptr, ncclFuncAllGather, ncclDevSum, ncclFloat32, kCount, send_.data(),
                                          recv_.data(), true));
}

TEST_F(CollectivesSymmetricMicrotest, Request_AgreementNeedsPeersAndABootstrap) {
  EXPECT_TRUE(Requested(true));  // no bootstrap
  comm_->bootstrap = reinterpret_cast<void*>(0xb007);
  comm_->nRanks = 1;
  EXPECT_TRUE(Requested(true));
  EXPECT_EQ(0, std::count(fake.trace.begin(), fake.trace.end(), "allGather"));
}

TEST_F(CollectivesSymmetricMicrotest, Request_AgreementIsUnanimous) {
  comm_->bootstrap = reinterpret_cast<void*>(0xb007);
  fake.peerFlags = {1, 0xff, 1, 1};
  EXPECT_TRUE(Requested(true));
  EXPECT_EQ((std::vector<uint8_t>{0, 1, 0, 0}), fake.gatheredOwnFlag);  // only this rank's slot is set
  fake.peerFlags = {1, 0xff, 1, 0};
  EXPECT_FALSE(Requested(true));
  fake.peerFlags = {0, 0xff, 1, 1};
  EXPECT_FALSE(Requested(true));
}

// A rank that cannot run the kernel still joins the allgather, reporting 0.
TEST_F(CollectivesSymmetricMicrotest, Request_IneligibleRankStillJoinsTheAgreement) {
  comm_->bootstrap = reinterpret_cast<void*>(0xb007);
  comm_->symmetricSupport = 0;
  fake.peerFlags = {1, 0xff, 1, 1};
  EXPECT_FALSE(Requested(true));
  EXPECT_EQ((std::vector<uint8_t>{0, 0, 0, 0}), fake.gatheredOwnFlag);
}

TEST_F(CollectivesSymmetricMicrotest, Request_FailedAgreementIsNo) {
  comm_->bootstrap = reinterpret_cast<void*>(0xb007);
  fake.peerFlags = {1, 0xff, 1, 1};
  fake.bootstrapResult = ncclRemoteError;
  EXPECT_FALSE(Requested(true));
}

// Config entry points: parse the config, then enqueue with the collective's fixed steps.

TEST_F(CollectivesMicrotest, ConfigEntryPoints_EnqueueTheParsedConfig) {
  ncclCollConfig_t config{};
  config.minCTAs = 7;
  struct Case {
    std::function<ncclResult_t()> call;
    ncclFunc_t coll;
    const char* name;
    ncclRedOp_t op;
    int root;
    int chunkSteps;
    int sliceSteps;
  };
  void* s = send_.data();
  void* r = recv_.data();
  ncclComm* c = comm_.get();
  const std::vector<Case> cases = {
      {[&] { return ncclAllGatherConfig(s, r, kCount, ncclFloat32, c, stream_, &config); }, ncclFuncAllGather,
       "AllGather", ncclSum, 0, ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS},
      {[&] { return ncclAlltoAllConfig(s, r, kCount, ncclFloat32, c, stream_, &config); }, ncclFuncAlltoAll,
       "AlltoAll", ncclSum, 0, ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS},
      {[&] { return ncclAllReduceConfig(s, r, kCount, ncclFloat32, ncclMax, c, stream_, &config); },
       ncclFuncAllReduce, "AllReduce", ncclMax, 0, ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS},
      {[&] { return ncclBroadcastConfig(s, r, kCount, ncclFloat32, 2, c, stream_, &config); }, ncclFuncBroadcast,
       "Broadcast", ncclSum, 2, BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS},
      {[&] { return ncclGatherConfig(s, r, kCount, ncclFloat32, 3, c, stream_, &config); }, ncclFuncGather, "Gather",
       ncclSum, 3, GATHER_CHUNKSTEPS, GATHER_SLICESTEPS},
      {[&] { return ncclReduceConfig(s, r, kCount, ncclFloat32, ncclProd, 2, c, stream_, &config); }, ncclFuncReduce,
       "Reduce", ncclProd, 2, REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS},
      {[&] { return ncclReduceScatterConfig(s, r, kCount, ncclFloat32, ncclMin, c, stream_, &config); },
       ncclFuncReduceScatter, "ReduceScatter", ncclMin, 0, REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS},
      {[&] { return ncclScatterConfig(s, r, kCount, ncclFloat32, 1, c, stream_, &config); }, ncclFuncScatter,
       "Scatter", ncclSum, 1, SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS},
  };
  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    fake.enqueued.clear();
    fake.parsedConfig = nullptr;
    fake.enqueueResults = {ncclInvalidUsage};
    EXPECT_EQ(ncclInvalidUsage, tc.call());
    EXPECT_EQ(&config, fake.parsedConfig);
    ASSERT_EQ(1u, fake.enqueued.size());
    const ncclInfo& info = Info();
    EXPECT_EQ(tc.coll, info.coll);
    EXPECT_STREQ(tc.name, info.opName);
    EXPECT_EQ(s, info.sendbuff);
    EXPECT_EQ(r, info.recvbuff);
    EXPECT_EQ(kCount, info.count);
    EXPECT_EQ(ncclFloat32, info.datatype);
    EXPECT_EQ(tc.op, info.op);
    EXPECT_EQ(tc.root, info.root);
    EXPECT_EQ(c, info.comm);
    EXPECT_EQ(stream_, info.stream);
    EXPECT_EQ(tc.chunkSteps, info.chunkSteps);
    EXPECT_EQ(tc.sliceSteps, info.sliceSteps);
    EXPECT_EQ(7, info.collConfig.minCTAs);
    EXPECT_FALSE(info.decisionValid);
    EXPECT_TRUE(fake.recorded.empty());

    fake.enqueued.clear();
    fake.parseResult = ncclInvalidArgument;
    EXPECT_EQ(ncclInvalidArgument, tc.call());
    EXPECT_TRUE(fake.enqueued.empty());
    fake.parseResult = ncclSuccess;
  }
}

// Plain entry points: record the call, then enqueue it unchanged.

TEST_F(CollectivesMicrotest, PlainEntryPoints_RecordThenEnqueue) {
  struct Case {
    std::function<ncclResult_t()> call;
    rccl::rcclCall_t record;
    ncclFunc_t coll;
    const char* name;
    const void* sendbuff;
    void* recvbuff;
    ncclRedOp_t op;
    int root;
    int chunkSteps;
    int sliceSteps;
  };
  void* s = send_.data();
  void* r = recv_.data();
  ncclComm* c = comm_.get();
  const std::vector<Case> cases = {
      {[&] { return ncclGather_impl(s, r, kCount, ncclFloat32, 3, c, stream_); }, rccl::rrGather, ncclFuncGather,
       "Gather", s, r, ncclSum, 3, GATHER_CHUNKSTEPS, GATHER_SLICESTEPS},
      {[&] { return ncclReduce_impl(s, r, kCount, ncclFloat32, ncclMax, 1, c, stream_); }, rccl::rrReduce,
       ncclFuncReduce, "Reduce", s, r, ncclMax, 1, REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS},
      {[&] { return ncclScatter_impl(s, r, kCount, ncclFloat32, 2, c, stream_); }, rccl::rrScatter, ncclFuncScatter,
       "Scatter", s, r, ncclSum, 2, SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS},
      // Send carries its buffer in recvbuff; the peer travels as root.
      {[&] { return ncclSend_impl(s, kCount, ncclFloat32, 3, c, stream_); }, rccl::rrSend, ncclFuncSend, "Send",
       nullptr, s, ncclSum, 3, 1, 1},
      {[&] { return ncclRecv_impl(r, kCount, ncclFloat32, 2, c, stream_); }, rccl::rrRecv, ncclFuncRecv, "Recv",
       nullptr, r, ncclSum, 2, 1, 1},
  };
  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    fake.enqueued.clear();
    fake.recorded.clear();
    fake.trace.clear();
    fake.enqueueResults = {ncclInvalidUsage};
    EXPECT_EQ(ncclInvalidUsage, tc.call());
    EXPECT_EQ((std::vector<std::string>{"record", std::string("enqueue ") + tc.name}), fake.trace);
    ASSERT_EQ(1u, fake.recorded.size());
    EXPECT_EQ(tc.record, fake.recorded[0].type);
    EXPECT_EQ(kCount, fake.recorded[0].count);
    EXPECT_EQ(tc.root, fake.recorded[0].root);
    const ncclInfo& info = Info();
    EXPECT_EQ(tc.coll, info.coll);
    EXPECT_STREQ(tc.name, info.opName);
    EXPECT_EQ(tc.sendbuff, info.sendbuff);
    EXPECT_EQ(tc.recvbuff, info.recvbuff);
    EXPECT_EQ(kCount, info.count);
    EXPECT_EQ(ncclFloat32, info.datatype);
    EXPECT_EQ(tc.op, info.op);
    EXPECT_EQ(tc.root, info.root);
    EXPECT_EQ(c, info.comm);
    EXPECT_EQ(stream_, info.stream);
    EXPECT_EQ(tc.chunkSteps, info.chunkSteps);
    EXPECT_EQ(tc.sliceSteps, info.sliceSteps);
    EXPECT_EQ(nullptr, info.acc);
    EXPECT_FALSE(info.useDirect);

    fake.enqueued.clear();
    fake.recordResult = ncclSystemError;
    EXPECT_EQ(ncclSystemError, tc.call());
    EXPECT_TRUE(fake.enqueued.empty());
    fake.recordResult = ncclSuccess;
  }
}

TEST_F(CollectivesMicrotest, Bcast_RecordsInPlaceThenBroadcasts) {
  EXPECT_EQ(ncclSuccess, ncclBcast(recv_.data(), kCount, ncclInt8, 3, comm_.get(), stream_));
  ASSERT_EQ(1u, fake.recorded.size());
  EXPECT_EQ(rccl::rrBcast, fake.recorded[0].type);
  EXPECT_EQ(recv_.data(), fake.recorded[0].sendbuff);
  EXPECT_EQ(recv_.data(), fake.recorded[0].recvbuff);
  EXPECT_EQ(3, fake.recorded[0].root);
  ASSERT_EQ(1u, fake.broadcasts.size());
  EXPECT_EQ(recv_.data(), fake.broadcasts[0].sendbuff);
  EXPECT_EQ(recv_.data(), fake.broadcasts[0].recvbuff);
  EXPECT_EQ(kCount, fake.broadcasts[0].count);
  EXPECT_EQ(3, fake.broadcasts[0].root);

  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclBcast(recv_.data(), kCount, ncclInt8, 3, comm_.get(), stream_));
  EXPECT_EQ(1u, fake.broadcasts.size());
}

TEST_F(CollectivesMicrotest, OneSidedEntryPoints_CarryTheWindowAndSignal) {
  ncclWindow_t win = reinterpret_cast<ncclWindow_t>(0x77);
  EXPECT_EQ(ncclSuccess,
            ncclPutSignal_impl(send_.data(), kCount, ncclInt32, 2, win, 64, 5, 1, 0x3u, comm_.get(), stream_));
  const ncclInfo& put = Info(0);
  EXPECT_EQ(ncclFuncPutSignal, put.coll);
  EXPECT_STREQ("PutSignal", put.opName);
  EXPECT_EQ(send_.data(), put.sendbuff);
  EXPECT_EQ(nullptr, put.recvbuff);
  EXPECT_EQ(kCount, put.count);
  EXPECT_EQ(ncclInt32, put.datatype);
  EXPECT_EQ(2, put.root);
  EXPECT_EQ(64u, put.peerWinOffset);
  EXPECT_EQ(win, put.peerWin);
  EXPECT_EQ(5, put.sigIdx);
  EXPECT_EQ(1, put.ctx);
  EXPECT_EQ(0x3u, put.flags);
  EXPECT_EQ(1, put.chunkSteps);
  EXPECT_EQ(1, put.sliceSteps);

  EXPECT_EQ(ncclSuccess, ncclSignal_impl(3, 6, 2, 0x5u, comm_.get(), stream_));
  const ncclInfo& sig = Info(1);
  EXPECT_EQ(ncclFuncSignal, sig.coll);
  EXPECT_STREQ("Signal", sig.opName);
  EXPECT_EQ(0u, sig.count);
  EXPECT_EQ(ncclInt8, sig.datatype);
  EXPECT_EQ(3, sig.root);
  EXPECT_EQ(nullptr, sig.peerWin);
  EXPECT_EQ(6, sig.sigIdx);
  EXPECT_EQ(2, sig.ctx);
  EXPECT_EQ(0x5u, sig.flags);

  ncclWaitSignalDesc_t descs[2] = {};
  fake.enqueueResults = {ncclInProgress};
  EXPECT_EQ(ncclInProgress, ncclWaitSignal_impl(2, descs, comm_.get(), stream_));
  const ncclInfo& wait = Info(2);
  EXPECT_EQ(ncclFuncWaitSignal, wait.coll);
  EXPECT_STREQ("WaitSignal", wait.opName);
  EXPECT_EQ(ncclInt32, wait.datatype);
  EXPECT_EQ(0, wait.root);
  EXPECT_EQ(2, wait.nDesc);
  EXPECT_EQ(descs, wait.signalDescs);
  EXPECT_EQ(comm_.get(), wait.comm);
  EXPECT_EQ(stream_, wait.stream);
  EXPECT_TRUE(fake.recorded.empty());
}

TEST_F(CollectivesMicrotest, AllReduceWithBias_RejectsANullAccumulator) {
  EXPECT_EQ(ncclInvalidArgument,
            ncclAllReduceWithBias_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, comm_.get(), stream_,
                                       nullptr));
  EXPECT_TRUE(fake.recorded.empty());
  EXPECT_TRUE(fake.enqueued.empty());
}

// ROCM-37251: inside a group, a call rejected before it is enqueued still has to fail the group.
TEST_F(CollectivesMicrotest, ConfigCollectives_RejectedConfigInAGroup_IsRecordedForTheGroup) {
  ScopedHook parse(g_parseCollConfig, [](const ncclCollConfig_t*, ncclCollConfig_t*) { return ncclInvalidArgument; });
  ncclCollConfig_t config{};
  const std::function<ncclResult_t()> calls[] = {
      [&] {
        return ncclAllGatherConfig(send_.data(), recv_.data(), kCount, ncclFloat32, comm_.get(), stream_, &config);
      },
      [&] {
        return ncclAlltoAllConfig(send_.data(), recv_.data(), kCount, ncclFloat32, comm_.get(), stream_, &config);
      },
      [&] {
        return ncclAllReduceConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, comm_.get(), stream_,
                                        &config);
      },
      [&] {
        return ncclBroadcastConfig(send_.data(), recv_.data(), kCount, ncclFloat32, 0, comm_.get(), stream_,
                                        &config);
      },
      [&] {
        return ncclGatherConfig(send_.data(), recv_.data(), kCount, ncclFloat32, 0, comm_.get(), stream_, &config);
      },
      [&] {
        return ncclReduceConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, 0, comm_.get(), stream_,
                                     &config);
      },
      [&] {
        return ncclReduceScatterConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, comm_.get(),
                                            stream_, &config);
      },
      [&] {
        return ncclScatterConfig(send_.data(), recv_.data(), kCount, ncclFloat32, 0, comm_.get(), stream_, &config);
      },
  };
  ncclGroupDepth = 1;
  int index = 0;
  for (const auto& call : calls) {
    SCOPED_TRACE(index++);
    ncclGroupError = ncclSuccess;
    EXPECT_EQ(ncclInvalidArgument, call());
    EXPECT_EQ(ncclInvalidArgument, ncclGroupError);
  }
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, AllReduceWithBias_NullAccumulatorInAGroup_IsRecordedForTheGroup) {
  ncclGroupDepth = 1;
  EXPECT_EQ(ncclInvalidArgument,
            ncclAllReduceWithBias_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, comm_.get(), stream_,
                                       nullptr));
  EXPECT_EQ(ncclInvalidArgument, ncclGroupError);
}

TEST_F(CollectivesMicrotest, AllReduceWithBias_EnqueuesTheAccumulatorWithoutADecision) {
  float acc[kCount] = {};
  EXPECT_EQ(ncclSuccess, ncclAllReduceWithBias_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclMax,
                                                    comm_.get(), stream_, acc));
  ASSERT_EQ(1u, fake.recorded.size());
  EXPECT_EQ(rccl::rrAllReduceWithBias, fake.recorded[0].type);
  const ncclInfo& info = Info();
  EXPECT_EQ(ncclFuncAllReduce, info.coll);
  EXPECT_EQ(acc, info.acc);
  EXPECT_EQ(ncclMax, info.op);
  EXPECT_EQ(ALLREDUCE_CHUNKSTEPS, info.chunkSteps);
  EXPECT_EQ(ALLREDUCE_SLICESTEPS, info.sliceSteps);
  EXPECT_FALSE(info.decisionValid);
  EXPECT_TRUE(fake.selects.empty());

  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclAllReduceWithBias_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclMax,
                                                        comm_.get(), stream_, acc));
  EXPECT_EQ(1u, fake.enqueued.size());
}

// Ring/Simple steps per arch and rcclUseOneSlice: gfx950 single-node comms use one chunk and one slice
// step; gfx942 and gfx1250 single-node comms only shrink the slices.
struct RingSimpleStepsCase {
  const char* arch;
  int oneSlice;
  int arChunk, arSlice, agChunk, agSlice, rsChunk, rsSlice;
};
const RingSimpleStepsCase kRingSimpleStepsCases[] = {
    {"gfx942", 0, ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS, ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS,
     REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS},
    {"gfx942", 1, ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS_SINGLE_NODE, ALLGATHER_CHUNKSTEPS,
     ALLGATHER_SLICESTEPS_SINGLE_NODE, REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS_SINGLE_NODE},
    {"gfx950", 0, ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS, ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS,
     REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS},
    {"gfx950", 1, 1, 1, 1, 1, 1, 1},
    {"gfx1250", 1, ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS_SINGLE_NODE, ALLGATHER_CHUNKSTEPS,
     ALLGATHER_SLICESTEPS_SINGLE_NODE, REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS_SINGLE_NODE},
};

TEST_F(CollectivesMicrotest, SliceSteps_FollowArchAndOneSlice) {
  float acc[kCount] = {};
  for (const RingSimpleStepsCase& tc : kRingSimpleStepsCases) {
    SCOPED_TRACE(std::string(tc.arch) + " oneSlice=" + std::to_string(tc.oneSlice));
    SetArch(tc.arch);
    comm_->rcclUseOneSlice = tc.oneSlice;
    fake.enqueued.clear();
    ASSERT_EQ(ncclSuccess, ncclAllReduce_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, comm_.get(),
                                              stream_));
    ASSERT_EQ(ncclSuccess, ncclAllReduceWithBias_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum,
                                                      comm_.get(), stream_, acc));
    ASSERT_EQ(ncclSuccess, ncclAllGather_impl(send_.data(), recv_.data(), kCount, ncclFloat32, comm_.get(), stream_));
    ASSERT_EQ(ncclSuccess, ncclReduceScatter_impl(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum,
                                                  comm_.get(), stream_));
    ASSERT_EQ(4u, fake.enqueued.size());
    EXPECT_EQ(tc.arChunk, Info(0).chunkSteps);
    EXPECT_EQ(tc.arSlice, Info(0).sliceSteps);
    EXPECT_EQ(tc.arChunk, Info(1).chunkSteps);
    EXPECT_EQ(tc.arSlice, Info(1).sliceSteps);
    EXPECT_EQ(tc.agChunk, Info(2).chunkSteps);
    EXPECT_EQ(tc.agSlice, Info(2).sliceSteps);
    EXPECT_EQ(tc.rsChunk, Info(3).chunkSteps);
    EXPECT_EQ(tc.rsSlice, Info(3).sliceSteps);
  }
}

// The Config entry points enqueue the same Ring/Simple steps as the plain ones, which the
// one-slice kernels need: gfx950 single-node runs one step per chunk, so the default 4/2 steps
// put data at the wrong 512 KiB offset or fault.
TEST_F(CollectivesMicrotest, ConfigEntryPoints_UseThePlainSliceSteps) {
  ncclCollConfig_t config{};
  config.maxCTAs = 8;
  for (const RingSimpleStepsCase& tc : kRingSimpleStepsCases) {
    SCOPED_TRACE(std::string(tc.arch) + " oneSlice=" + std::to_string(tc.oneSlice));
    SetArch(tc.arch);
    comm_->rcclUseOneSlice = tc.oneSlice;
    fake.enqueued.clear();
    ASSERT_EQ(ncclSuccess, ncclAllReduceConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, comm_.get(),
                                               stream_, &config));
    ASSERT_EQ(ncclSuccess,
              ncclAllGatherConfig(send_.data(), recv_.data(), kCount, ncclFloat32, comm_.get(), stream_, &config));
    ASSERT_EQ(ncclSuccess, ncclReduceScatterConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum,
                                                   comm_.get(), stream_, &config));
    ASSERT_EQ(ncclSuccess, AllReduce());
    ASSERT_EQ(ncclSuccess, AllGather());
    ASSERT_EQ(ncclSuccess, ReduceScatter());
    ASSERT_EQ(6u, fake.enqueued.size());
    EXPECT_EQ(tc.arChunk, Info(0).chunkSteps);
    EXPECT_EQ(tc.arSlice, Info(0).sliceSteps);
    EXPECT_EQ(tc.agChunk, Info(1).chunkSteps);
    EXPECT_EQ(tc.agSlice, Info(1).sliceSteps);
    EXPECT_EQ(tc.rsChunk, Info(2).chunkSteps);
    EXPECT_EQ(tc.rsSlice, Info(2).sliceSteps);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(Info(i + 3).coll, Info(i).coll);
      EXPECT_EQ(Info(i + 3).chunkSteps, Info(i).chunkSteps);
      EXPECT_EQ(Info(i + 3).sliceSteps, Info(i).sliceSteps);
    }
  }
}

// A null comm must still reach ncclEnqueueCheck, which reports it, instead of being dereferenced for the steps.
TEST_F(CollectivesMicrotest, ConfigEntryPoints_NullCommKeepsTheDefaultSteps) {
  ncclCollConfig_t config{};
  fake.enqueueResults = {ncclInvalidArgument, ncclInvalidArgument, ncclInvalidArgument};
  EXPECT_EQ(ncclInvalidArgument,
            ncclAllReduceConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum, nullptr, stream_, &config));
  EXPECT_EQ(ncclInvalidArgument,
            ncclAllGatherConfig(send_.data(), recv_.data(), kCount, ncclFloat32, nullptr, stream_, &config));
  EXPECT_EQ(ncclInvalidArgument, ncclReduceScatterConfig(send_.data(), recv_.data(), kCount, ncclFloat32, ncclSum,
                                                         nullptr, stream_, &config));
  ASSERT_EQ(3u, fake.enqueued.size());
  EXPECT_EQ(ALLREDUCE_CHUNKSTEPS, Info(0).chunkSteps);
  EXPECT_EQ(ALLREDUCE_SLICESTEPS, Info(0).sliceSteps);
  EXPECT_EQ(ALLGATHER_CHUNKSTEPS, Info(1).chunkSteps);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, Info(1).sliceSteps);
  EXPECT_EQ(REDUCESCATTER_CHUNKSTEPS, Info(2).chunkSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, Info(2).sliceSteps);
}

// AllGather dispatch

TEST_F(CollectivesMicrotest, AllGather_SelectsOnceAndEnqueuesTheDecision) {
  fake.decision = {NCCL_ALGO_RING, NCCL_PROTO_LL, 3, true, true};
  fake.enqueueResults = {ncclInProgress};
  EXPECT_EQ(ncclInProgress, AllGather());
  EXPECT_EQ((std::vector<std::string>{"record", "select", "enqueue AllGather"}), fake.trace);
  ASSERT_EQ(1u, fake.recorded.size());
  EXPECT_EQ(rccl::rrAllGather, fake.recorded[0].type);
  ASSERT_EQ(1u, fake.selects.size());
  EXPECT_EQ("AllGather", fake.selects[0].coll);
  EXPECT_EQ(send_.data(), fake.selects[0].sendbuff);
  EXPECT_EQ(recv_.data(), fake.selects[0].recvbuff);
  EXPECT_EQ(kCount, fake.selects[0].count);
  EXPECT_EQ(stream_, fake.selects[0].stream);
  EXPECT_FALSE(fake.selects[0].query);
  EXPECT_FALSE(fake.selects[0].hint);
  const ncclInfo& info = Info();
  EXPECT_EQ(ncclFuncAllGather, info.coll);
  EXPECT_STREQ("AllGather", info.opName);
  EXPECT_EQ(send_.data(), info.sendbuff);
  EXPECT_EQ(recv_.data(), info.recvbuff);
  EXPECT_EQ(kCount, info.count);
  EXPECT_EQ(ncclSum, info.op);
  EXPECT_EQ(comm_.get(), info.comm);
  EXPECT_EQ(stream_, info.stream);
  EXPECT_TRUE(info.decisionValid);
  EXPECT_EQ(NCCL_ALGO_RING, info.decision.algo);
  EXPECT_EQ(NCCL_PROTO_LL, info.decision.protocol);
  EXPECT_EQ(3u, info.decision.nMaxChannels);
  EXPECT_TRUE(info.decision.ceCapturing);
  EXPECT_TRUE(info.decision.ceArGraphAllowed);
  EXPECT_FALSE(info.useDirect);
}

TEST_F(CollectivesMicrotest, AllGather_FailuresBeforeDispatchStopIt) {
  fake.commCountResult = ncclInvalidArgument;
  EXPECT_EQ(ncclInvalidArgument, AllGather());
  fake.commCountResult = ncclSuccess;
  fake.userRankResult = ncclInvalidArgument;
  EXPECT_EQ(ncclInvalidArgument, AllGather());
  EXPECT_TRUE(fake.recorded.empty());
  fake.userRankResult = ncclSuccess;
  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, AllGather());
  EXPECT_TRUE(fake.selects.empty());
  fake.recordResult = ncclSuccess;
  fake.selectResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, AllGather());
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, AllGather_DdaArmsLaunchAsAddons) {
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclAllGatherDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclAllGatherDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclAllGatherDdaFabric"},
                   {RCCL_DDA_IPC, "ncclAllGatherDdaIpc"}},
                  [&] { return AllGather(); }, ncclNumOps, "AllGather");
}

TEST_F(CollectivesMicrotest, AllGather_DdaArmsRunInsideAProfilerEvent) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclAllGatherDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclAllGatherDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclAllGatherDdaFabric"},
                   {RCCL_DDA_IPC, "ncclAllGatherDdaIpc"}},
                  [&] { return AllGather(); }, ncclNumOps, "AllGather");
}

TEST_F(CollectivesMicrotest, AllGather_FailedPrologueSkipsTheAddon) {
  Decide(RCCL_DDA_IPC);
  fake.addonBeginResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, AllGather());
  EXPECT_TRUE(fake.addons.empty());
  EXPECT_EQ(ncclSystemError, fake.addonEndSeen);
}

TEST_F(CollectivesMicrotest, AllGather_CeAndSymmetricEnqueueTheirDecision) {
  for (int algo : {RCCL_CE_REGISTERED, RCCL_CE_SCRATCH, RCCL_SYMMETRIC}) {
    SCOPED_TRACE(algo);
    Decide(algo);
    fake.enqueued.clear();
    EXPECT_EQ(ncclSuccess, AllGather());
    ASSERT_EQ(1u, fake.enqueued.size());
    EXPECT_EQ(algo, Info().decision.algo);
    EXPECT_FALSE(Info().useDirect);
    EXPECT_TRUE(fake.addons.empty());
  }
}

TEST_F(CollectivesMicrotest, AllGather_DirectMarksTheInfo) {
  Decide(RCCL_DIRECT_ALLGATHER);
  EXPECT_EQ(ncclSuccess, AllGather());
  ASSERT_EQ(1u, fake.enqueued.size());
  EXPECT_TRUE(Info().useDirect);
  EXPECT_EQ(RCCL_DIRECT_ALLGATHER, Info().decision.algo);
}

TEST_F(CollectivesMicrotest, AllGather_EmptyDirectCallIsANoOp) {
  Decide(RCCL_DIRECT_ALLGATHER);
  EXPECT_EQ(ncclSuccess, AllGather(0));
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, AllGather_CheckModeDivertsAddonsButKeepsDirect) {
  comm_->checkMode = ncclCheckModeDebugGlobal;
  comm_->rank = 0;
  Decide(RCCL_DDA_IPC);
  EXPECT_EQ(ncclSuccess, AllGather());
  ASSERT_EQ(1u, fake.enqueued.size());
  EXPECT_EQ(RCCL_DDA_IPC, Info().decision.algo);
  EXPECT_TRUE(fake.addons.empty());

  Decide(RCCL_DIRECT_ALLGATHER);
  EXPECT_EQ(ncclSuccess, AllGather());
  ASSERT_EQ(2u, fake.enqueued.size());
  EXPECT_TRUE(Info(1).useDirect);
}

// Broadcast

TEST_F(CollectivesMicrotest, Broadcast_DdaArmsLaunchAsAddons) {
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclBroadcastDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclBroadcastDdaFabricLL128"}},
                  [&] { return Broadcast(); }, ncclNumOps, "Broadcast");
}

TEST_F(CollectivesMicrotest, Broadcast_DdaArmsRunInsideAProfilerEvent) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclBroadcastDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclBroadcastDdaFabricLL128"}},
                  [&] { return Broadcast(); }, ncclNumOps, "Broadcast");
}

TEST_F(CollectivesMicrotest, Broadcast_DdaLaunchReceivesRoot) {
  for (int algo : {RCCL_DDA_FABRIC_LL, RCCL_DDA_FABRIC_LL128}) {
    SCOPED_TRACE(algo);
    Decide(algo);
    fake.addons.clear();
    EXPECT_EQ(ncclSuccess, Broadcast(/*root=*/3));
    ASSERT_EQ(1u, fake.addons.size());
    EXPECT_EQ(3, fake.addons[0].root);
  }
}

TEST_F(CollectivesMicrotest, Broadcast_SelectsLiveWithCountAndRoot) {
  Decide(NCCL_ALGO_RING);
  EXPECT_EQ(ncclSuccess, Broadcast());
  ASSERT_EQ(1u, fake.selects.size());
  EXPECT_EQ("Broadcast", fake.selects[0].coll);
  EXPECT_EQ(kCount, fake.selects[0].count);
  EXPECT_EQ(kRoot, fake.selects[0].root);
  EXPECT_FALSE(fake.selects[0].query);
}

TEST_F(CollectivesMicrotest, Broadcast_NonDdaDecisionEnqueuesWithoutDecision) {
  for (int algo : {NCCL_ALGO_RING, NCCL_ALGO_TREE}) {
    SCOPED_TRACE(algo);
    Decide(algo);
    fake.trace.clear();
    fake.enqueued.clear();
    fake.recorded.clear();
    fake.enqueueResults = {ncclInvalidUsage};
    EXPECT_EQ(ncclInvalidUsage, Broadcast());
    EXPECT_EQ((std::vector<std::string>{"record", "select", "enqueue Broadcast"}), fake.trace);
    ASSERT_EQ(1u, fake.recorded.size());
    EXPECT_EQ(rccl::rrBroadcast, fake.recorded[0].type);
    EXPECT_EQ(kCount, fake.recorded[0].count);
    EXPECT_EQ(kRoot, fake.recorded[0].root);
    ASSERT_EQ(1u, fake.enqueued.size());
    const ncclInfo& info = Info();
    EXPECT_FALSE(info.decisionValid);
    EXPECT_EQ(ncclFuncBroadcast, info.coll);
    EXPECT_STREQ("Broadcast", info.opName);
    EXPECT_EQ(send_.data(), info.sendbuff);
    EXPECT_EQ(recv_.data(), info.recvbuff);
    EXPECT_EQ(kCount, info.count);
    EXPECT_EQ(ncclFloat32, info.datatype);
    EXPECT_EQ(ncclSum, info.op);
    EXPECT_EQ(kRoot, info.root);
    EXPECT_EQ(comm_.get(), info.comm);
    EXPECT_EQ(stream_, info.stream);
    EXPECT_EQ(BROADCAST_CHUNKSTEPS, info.chunkSteps);
    EXPECT_EQ(BROADCAST_SLICESTEPS, info.sliceSteps);
    EXPECT_EQ(nullptr, info.acc);
    EXPECT_FALSE(info.useDirect);
    EXPECT_TRUE(fake.addons.empty());
  }
}

TEST_F(CollectivesMicrotest, Broadcast_CheckModeEnqueuesWithoutSelecting) {
  comm_->checkMode = ncclCheckModeDebugGlobal;
  Decide(RCCL_DDA_FABRIC_LL);
  EXPECT_EQ(ncclSuccess, Broadcast());
  EXPECT_TRUE(fake.selects.empty());
  ASSERT_EQ(1u, fake.enqueued.size());
  EXPECT_TRUE(fake.addons.empty());
}

TEST_F(CollectivesMicrotest, Broadcast_SelectFailureReturnsWithoutEnqueueOrLaunch) {
  Decide(RCCL_DDA_FABRIC_LL);
  fake.selectResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, Broadcast());
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_TRUE(fake.addons.empty());
}

TEST_F(CollectivesMicrotest, Broadcast_RecordFailureReturnsBeforeSelecting) {
  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, Broadcast());
  EXPECT_TRUE(fake.selects.empty());
  EXPECT_TRUE(fake.enqueued.empty());
}

// Hierarchical AllGather / ReduceScatter: 2 nodes x 4 local ranks, this rank is node 1, local rank 1.

class CollectivesHierarchicalMicrotest : public CollectivesMicrotest {
 protected:
  static constexpr int kLocal = 4;
  static constexpr int kNodes = 2;

  void SetUp() override {
    CollectivesMicrotest::SetUp();
    comm_->rank = 5;
    comm_->nRanks = kLocal * kNodes;
    comm_->nNodes = kNodes;
    intra_ = MakeComm(1, kLocal);
    inter_ = MakeComm(1, kNodes);
    intra_->tempBuff = &intraTemp_;
    inter_->tempBuff = &interTemp_;
    comm_->hierarchicalIntraComm = intra_.get();
    comm_->hierarchicalInterComm = inter_.get();
    comm_->hierarchicalTempBuffer = temp_.data();
    comm_->addonStopEvent = stopEvent_;
    inter_->doneEvent = interDone_;
    inter_->config.blocking = 1;  // production default; 0 keeps the inter done event (see below)
    send_.assign(kCount * kLocal * kNodes, 1.0f);
    recv_.assign(kCount * kLocal * kNodes, 0.0f);
    fake.useAgDirect = [this](ncclComm* comm, size_t msgSize) {
      directAsks_.push_back({comm, msgSize});
      return comm == directComm_ || directComm_ == &any_;
    };
    fake.useRsDirect = fake.useAgDirect;
    g_hipEventRecord = [this](hipEvent_t event, hipStream_t stream) {
      eventRecords_.push_back({event, stream});
      return eventRecordResult_;
    };
  }

  struct DirectAsk {
    ncclComm* comm;
    size_t msgSize;
  };
  struct EventRecord {
    hipEvent_t event;
    hipStream_t stream;
    bool operator==(const EventRecord& o) const { return event == o.event && stream == o.stream; }
  };
  std::unique_ptr<ncclComm> intra_;
  std::unique_ptr<ncclComm> inter_;
  std::vector<float> temp_ = std::vector<float>(kCount * kLocal * kNodes);
  int intraTemp_ = 0;
  int interTemp_ = 0;
  hipEvent_t stopEvent_ = reinterpret_cast<hipEvent_t>(0xe7);
  hipEvent_t interDone_ = reinterpret_cast<hipEvent_t>(0xd1);
  ncclComm any_{};
  ncclComm* directComm_ = nullptr;
  std::vector<DirectAsk> directAsks_;
  std::vector<EventRecord> eventRecords_;
  hipError_t eventRecordResult_ = hipSuccess;
};

TEST_F(CollectivesHierarchicalMicrotest, AllGather_InterThenIntraThenShuffle) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  EXPECT_EQ(ncclSuccess, AllGather());
  EXPECT_EQ((std::vector<std::string>{"record", "select", "log AllGather", "begin",
                                      "enqueue HierarchicalAllGather-Inter", "enqueue HierarchicalAllGather-Intra",
                                      "launch", "end"}),
            fake.trace);
  EXPECT_EQ(1u, comm_->opCount);
  ASSERT_EQ(2u, directAsks_.size());
  EXPECT_EQ(inter_.get(), directAsks_[0].comm);
  EXPECT_EQ(kCount * kNodes * sizeof(float), directAsks_[0].msgSize);
  EXPECT_EQ(intra_.get(), directAsks_[1].comm);
  EXPECT_EQ(kCount * kNodes * sizeof(float) * kLocal, directAsks_[1].msgSize);

  const ncclInfo& inter = Info(0);
  EXPECT_EQ(ncclFuncAllGather, inter.coll);
  EXPECT_EQ(send_.data(), inter.sendbuff);
  EXPECT_EQ(recv_.data(), inter.recvbuff);
  EXPECT_EQ(kCount, inter.count);
  EXPECT_EQ(inter_.get(), inter.comm);
  EXPECT_EQ(stream_, inter.stream);
  EXPECT_EQ(ALLGATHER_CHUNKSTEPS, inter.chunkSteps);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, inter.sliceSteps);
  EXPECT_FALSE(inter.useDirect);
  const ncclInfo& intra = Info(1);
  EXPECT_EQ(recv_.data(), intra.sendbuff);
  EXPECT_EQ(temp_.data(), intra.recvbuff);
  EXPECT_EQ(kCount * kNodes, intra.count);
  EXPECT_EQ(intra_.get(), intra.comm);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, intra.sliceSteps);

  ASSERT_EQ(1u, fake.launches.size());
  const KernelLaunch& k = fake.launches[0];
  EXPECT_EQ(reinterpret_cast<const void*>(hierarchicalShuffle), k.fn);
  EXPECT_EQ(8u, k.grid.x);
  EXPECT_EQ(static_cast<unsigned>(HIERARCHICAL_SHUFFLE_THREADS), k.block.x);
  EXPECT_EQ(stream_, k.stream);
  EXPECT_EQ(stopEvent_, k.stopEvent);
  EXPECT_EQ(nullptr, comm_->addonStopEvent);  // taken, so the epilogue does not record it again
  EXPECT_EQ(reinterpret_cast<const char*>(temp_.data()), k.src);
  EXPECT_EQ(reinterpret_cast<char*>(recv_.data()), k.dst);
  EXPECT_EQ(kCount * sizeof(float), k.rankOffset);
  EXPECT_EQ(kNodes, k.cols);
  EXPECT_EQ(kLocal, k.rows);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_SingleSliceIntraComm) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  intra_->rcclUseOneSlice = 1;
  EXPECT_EQ(ncclSuccess, AllGather());
  EXPECT_EQ(ALLGATHER_SLICESTEPS_SINGLE_NODE, Info(1).sliceSteps);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, Info(0).sliceSteps);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_Gfx950SingleSliceIntraCommUsesOneStep) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  SetArch("gfx950");
  intra_->rcclUseOneSlice = 1;
  EXPECT_EQ(ncclSuccess, AllGather());
  EXPECT_EQ(1, Info(1).chunkSteps);
  EXPECT_EQ(1, Info(1).sliceSteps);
  EXPECT_EQ(ALLGATHER_CHUNKSTEPS, Info(0).chunkSteps);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, Info(0).sliceSteps);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_InPlaceStagesTheOwnSliceFirst) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  const float* own = recv_.data() + comm_->rank * kCount;
  EXPECT_EQ(ncclSuccess, ncclAllGather_impl(own, recv_.data(), kCount, ncclFloat32, comm_.get(), stream_));
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(temp_.data(), g_hipMemcpyAsyncArgs[0].dst);
  EXPECT_EQ(own, g_hipMemcpyAsyncArgs[0].src);
  EXPECT_EQ(kCount * sizeof(float), g_hipMemcpyAsyncArgs[0].bytes);
  EXPECT_EQ(hipMemcpyDeviceToDevice, g_hipMemcpyAsyncArgs[0].kind);
  EXPECT_EQ(stream_, g_hipMemcpyAsyncArgs[0].stream);
  EXPECT_EQ(temp_.data(), Info(0).sendbuff);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_DirectStepsPostPerPeer) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  directComm_ = &any_;
  EXPECT_EQ(ncclSuccess, AllGather());
  ASSERT_EQ(2u, fake.enqueued.size());
  EXPECT_TRUE(Info(0).useDirect);
  EXPECT_STREQ("AllGather", Info(0).opName);
  EXPECT_EQ(inter_.get(), Info(0).comm);
  EXPECT_EQ(send_.data(), Info(0).sendbuff);
  EXPECT_EQ(kCount, Info(0).count);
  EXPECT_TRUE(Info(1).useDirect);
  EXPECT_EQ(intra_.get(), Info(1).comm);
  EXPECT_EQ(recv_.data(), Info(1).sendbuff);
  EXPECT_EQ(temp_.data(), Info(1).recvbuff);
  EXPECT_EQ(kCount * kNodes, Info(1).count);
  EXPECT_EQ(ALLGATHER_CHUNKSTEPS, Info(1).chunkSteps);
  EXPECT_EQ(ALLGATHER_SLICESTEPS, Info(1).sliceSteps);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_InterDirectOnlyUpTo16Nodes) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  directComm_ = inter_.get();
  inter_->nRanks = 16;
  EXPECT_EQ(ncclSuccess, AllGather());
  EXPECT_TRUE(Info(0).useDirect);
  inter_->nRanks = 17;
  directAsks_.clear();
  fake.enqueued.clear();
  EXPECT_EQ(ncclSuccess, AllGather());
  ASSERT_EQ(1u, directAsks_.size());
  EXPECT_EQ(intra_.get(), directAsks_[0].comm);
  EXPECT_FALSE(Info(0).useDirect);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_EmptyCallLaunchesNothing) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  EXPECT_EQ(ncclSuccess, AllGather(0));
  EXPECT_EQ((std::vector<std::string>{"record", "select", "log AllGather", "begin", "end"}), fake.trace);
}

TEST_F(CollectivesHierarchicalMicrotest, AllGather_EachStepFailureStopsTheRest) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  const float* own = recv_.data() + comm_->rank * kCount;
  fake.memcpyResults = {hipErrorOutOfMemory};
  EXPECT_EQ(ncclUnhandledCudaError,
            ncclAllGather_impl(own, recv_.data(), kCount, ncclFloat32, comm_.get(), stream_));
  EXPECT_TRUE(fake.enqueued.empty());

  fake.enqueueResults = {ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, AllGather());
  EXPECT_EQ(1u, fake.enqueued.size());

  fake.enqueued.clear();
  fake.enqueueResults = {ncclSuccess, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, AllGather());
  EXPECT_EQ(2u, fake.enqueued.size());
  EXPECT_TRUE(fake.launches.empty());

  directComm_ = &any_;
  fake.enqueued.clear();
  fake.enqueueResults = {ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, AllGather());
  EXPECT_EQ(1u, fake.enqueued.size());
  fake.enqueued.clear();
  fake.enqueueResults = {ncclSuccess, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, AllGather());
  EXPECT_TRUE(fake.launches.empty());

  fake.lastError = hipErrorLaunchFailure;
  EXPECT_EQ(ncclUnhandledCudaError, AllGather());
  EXPECT_EQ(1u, fake.launches.size());
}

TEST_F(CollectivesHierarchicalMicrotest, ShuffleBlocksScaleWithTheGatheredBytes) {
  Decide(RCCL_HIERARCHICAL_ALLGATHER);
  const size_t perRank = (64 << 10) / (kLocal * kNodes) / sizeof(float);
  send_.resize(perRank * kLocal * kNodes + 1);
  recv_.resize(perRank * kLocal * kNodes + kLocal * kNodes);
  temp_.resize(recv_.size());
  comm_->hierarchicalTempBuffer = temp_.data();
  EXPECT_EQ(ncclSuccess, AllGather(perRank));
  EXPECT_EQ(ncclSuccess, AllGather(perRank + 1));
  ASSERT_EQ(2u, fake.launches.size());
  EXPECT_EQ(8u, fake.launches[0].grid.x);
  EXPECT_EQ(16u, fake.launches[1].grid.x);
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_ShuffleThenIntraThenInter) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ((std::vector<std::string>{"record", "select", "log ReduceScatter", "begin", "launch",
                                      "enqueue HierarchicalReduceScatter-Intra",
                                      "enqueue HierarchicalReduceScatter-Inter", "end"}),
            fake.trace);
  ASSERT_EQ(1u, fake.launches.size());
  const KernelLaunch& k = fake.launches[0];
  EXPECT_EQ(reinterpret_cast<const void*>(hierarchicalShuffle), k.fn);
  EXPECT_EQ(8u, k.grid.x);
  EXPECT_EQ(static_cast<unsigned>(HIERARCHICAL_SHUFFLE_THREADS), k.block.x);
  EXPECT_EQ(0u, k.shmem);
  EXPECT_EQ(stream_, k.stream);
  EXPECT_EQ(reinterpret_cast<const char*>(send_.data()), k.src);
  EXPECT_EQ(reinterpret_cast<char*>(temp_.data()), k.dst);
  EXPECT_EQ(kCount * sizeof(float), k.rankOffset);
  EXPECT_EQ(kLocal, k.cols);
  EXPECT_EQ(kNodes, k.rows);

  float* intraOut = temp_.data() + intra_->rank * kCount * kNodes;
  const ncclInfo& intra = Info(0);
  EXPECT_EQ(ncclFuncReduceScatter, intra.coll);
  EXPECT_EQ(temp_.data(), intra.sendbuff);
  EXPECT_EQ(intraOut, intra.recvbuff);
  EXPECT_EQ(kCount * kNodes, intra.count);
  EXPECT_EQ(ncclMin, intra.op);
  EXPECT_EQ(intra_.get(), intra.comm);
  EXPECT_EQ(REDUCESCATTER_CHUNKSTEPS, intra.chunkSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, intra.sliceSteps);
  const ncclInfo& inter = Info(1);
  EXPECT_EQ(intraOut, inter.sendbuff);
  EXPECT_EQ(recv_.data(), inter.recvbuff);
  EXPECT_EQ(kCount, inter.count);
  EXPECT_EQ(ncclMin, inter.op);
  EXPECT_EQ(inter_.get(), inter.comm);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, inter.sliceSteps);
  ASSERT_EQ(1u, directAsks_.size());
  EXPECT_EQ(inter_.get(), directAsks_[0].comm);
  EXPECT_EQ(kCount * sizeof(float) * kNodes, directAsks_[0].msgSize);

  // The shuffle cannot carry the parent stop event; the last inter-node launch fuses it instead.
  EXPECT_EQ(nullptr, k.stopEvent);
  EXPECT_EQ(stopEvent_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(nullptr, comm_->addonStopEvent);  // taken, so the epilogue does not record it again
  // The redirected launch never records the inter event, so its first use primes it once.
  EXPECT_EQ((std::vector<EventRecord>{{interDone_, stream_}}), eventRecords_);
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_InterDoneIsPrimedOnlyBeforeItsFirstLaunch) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  inter_->lastStreamTag = 1;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ(stopEvent_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(nullptr, comm_->addonStopEvent);
  EXPECT_TRUE(eventRecords_.empty());
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_NoParentStopEventKeepsTheInterDoneEvent) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  comm_->addonStopEvent = nullptr;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ(interDone_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_TRUE(eventRecords_.empty());
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_NonBlockingInterCommIsNotRedirected) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  inter_->config.blocking = 0;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ(interDone_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(stopEvent_, comm_->addonStopEvent);
  EXPECT_TRUE(eventRecords_.empty());
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_InProgressReturnsSuccessWithoutRedirect) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  // ncclInProgress only comes from a non-blocking inter comm, which is not redirected. The call
  // still returns success, as NCCLCHECK does, so the epilogue records the parent stop event.
  inter_->config.blocking = 0;
  fake.enqueueResults = {ncclSuccess, ncclInProgress};
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ(interDone_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(stopEvent_, comm_->addonStopEvent);
  EXPECT_TRUE(eventRecords_.empty());
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_InterFailureRestoresTheInterEventAndKeepsTheStopEvent) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  fake.enqueueResults = {ncclSuccess, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, ReduceScatter());
  EXPECT_EQ(stopEvent_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(stopEvent_, comm_->addonStopEvent);  // the epilogue still records the parent event
  EXPECT_EQ((std::vector<EventRecord>{{interDone_, stream_}}), eventRecords_);

  // A failed prime record does not mask the inter-node error.
  comm_->addonStopEvent = stopEvent_;
  eventRecords_.clear();
  eventRecordResult_ = hipErrorInvalidValue;
  fake.enqueued.clear();
  fake.enqueueResults = {ncclSuccess, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, ReduceScatter());
  EXPECT_EQ(1u, eventRecords_.size());
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_FailedInterDonePrimeIsReported) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  eventRecordResult_ = hipErrorInvalidValue;
  EXPECT_EQ(ncclUnhandledCudaError, ReduceScatter());
  EXPECT_EQ(2u, fake.enqueued.size());
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(stopEvent_, comm_->addonStopEvent);
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_SingleSliceIntraComm) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  intra_->rcclUseOneSlice = 1;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS_SINGLE_NODE, Info(0).sliceSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, Info(1).sliceSteps);
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_Gfx950SingleSliceIntraCommUsesOneStep) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  SetArch("gfx950");
  intra_->rcclUseOneSlice = 1;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ(1, Info(0).chunkSteps);
  EXPECT_EQ(1, Info(0).sliceSteps);
  EXPECT_EQ(REDUCESCATTER_CHUNKSTEPS, Info(1).chunkSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, Info(1).sliceSteps);
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_DirectInterStep) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  directComm_ = inter_.get();
  inter_->rcclUseOneSlice = 1;  // the inter step keeps the multi-node steps regardless
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  ASSERT_EQ(3u, fake.enqueued.size());
  float* intraOut = temp_.data() + intra_->rank * kCount * kNodes;
  EXPECT_TRUE(Info(1).useDirect);
  EXPECT_EQ(intraOut, Info(1).sendbuff);
  EXPECT_EQ(&interTemp_, Info(1).recvbuff);
  EXPECT_EQ(inter_.get(), Info(1).comm);
  EXPECT_EQ(REDUCESCATTER_CHUNKSTEPS, Info(1).chunkSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS, Info(1).sliceSteps);
  EXPECT_FALSE(Info(2).useDirect);
  EXPECT_EQ(recv_.data(), Info(2).recvbuff);
  EXPECT_TRUE(fake.enqueued[1].directReduceScatter);
  EXPECT_TRUE(fake.enqueued[2].directReduceScatter);
  EXPECT_FALSE(inter_->enableDirectReduceScatter);
  // Both direct inter-node enqueues launch with the parent stop event; the last one is the fence.
  EXPECT_EQ(stopEvent_, fake.enqueued[1].doneEvent);
  EXPECT_EQ(stopEvent_, fake.enqueued[2].doneEvent);
  EXPECT_EQ(interDone_, inter_->doneEvent);
  EXPECT_EQ(nullptr, comm_->addonStopEvent);
  EXPECT_EQ((std::vector<EventRecord>{{interDone_, stream_}}), eventRecords_);
}

TEST_F(CollectivesHierarchicalMicrotest, ReduceScatter_EachStepFailureStopsTheRest) {
  Decide(RCCL_HIERARCHICAL_REDUCESCATTER);
  EXPECT_EQ(ncclSuccess, ReduceScatter(0));
  EXPECT_TRUE(fake.launches.empty());

  fake.lastError = hipErrorLaunchFailure;
  EXPECT_EQ(ncclUnhandledCudaError, ReduceScatter());
  EXPECT_TRUE(fake.enqueued.empty());
  fake.lastError = hipSuccess;

  fake.enqueueResults = {ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, ReduceScatter());
  EXPECT_EQ(1u, fake.enqueued.size());

  directComm_ = inter_.get();
  fake.enqueued.clear();
  fake.enqueueResults = {ncclSuccess, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, ReduceScatter());
  EXPECT_EQ(2u, fake.enqueued.size());
}

// AlltoAll dispatch

TEST_F(CollectivesMicrotest, AlltoAll_RecordsSelectsAndEnqueuesTheDecision) {
  for (int algo : std::vector<int>{NCCL_ALGO_RING, RCCL_CE_REGISTERED, RCCL_CE_SCRATCH, RCCL_DIRECT_ALLTOALL}) {
    SCOPED_TRACE(algo);
    Decide(algo);
    fake.trace.clear();
    fake.enqueued.clear();
    fake.recorded.clear();
    fake.selects.clear();
    EXPECT_EQ(ncclSuccess, AlltoAll());
    EXPECT_EQ((std::vector<std::string>{"record", "select", "enqueue AlltoAll"}), fake.trace);
    ASSERT_EQ(1u, fake.recorded.size());
    EXPECT_EQ(rccl::rrAllToAll, fake.recorded[0].type);
    EXPECT_EQ(send_.data(), fake.recorded[0].sendbuff);
    EXPECT_EQ(recv_.data(), fake.recorded[0].recvbuff);
    EXPECT_EQ(kCount, fake.recorded[0].count);
    ASSERT_EQ(1u, fake.selects.size());
    EXPECT_EQ("AlltoAll", fake.selects[0].coll);
    EXPECT_EQ(kCount, fake.selects[0].count);
    EXPECT_EQ(stream_, fake.selects[0].stream);
    EXPECT_FALSE(fake.selects[0].query);
    EXPECT_FALSE(fake.selects[0].hint);
    const ncclInfo& info = Info();
    EXPECT_EQ(ncclFuncAlltoAll, info.coll);
    EXPECT_EQ(send_.data(), info.sendbuff);
    EXPECT_EQ(recv_.data(), info.recvbuff);
    EXPECT_EQ(kCount, info.count);
    EXPECT_EQ(ALLTOALL_CHUNKSTEPS, info.chunkSteps);
    EXPECT_EQ(ALLTOALL_SLICESTEPS, info.sliceSteps);
    EXPECT_TRUE(info.decisionValid);
    EXPECT_EQ(algo, info.decision.algo);
  }
}

TEST_F(CollectivesMicrotest, AlltoAll_RecordOrSelectFailureStops) {
  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, AlltoAll());
  EXPECT_TRUE(fake.selects.empty());
  fake.recordResult = ncclSuccess;
  fake.selectResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, AlltoAll());
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, AlltoAll_PivotEnqueuesItsOwnInfoEvenInCheckMode) {
  Decide(RCCL_A2A_PIVOT);
  comm_->checkMode = ncclCheckModeDebugLocal;
  fake.enqueueResults = {ncclInProgress};
  EXPECT_EQ(ncclInProgress, AlltoAll());
  ASSERT_EQ(1u, fake.enqueued.size());
  const ncclInfo& info = Info();
  EXPECT_EQ(ncclFuncAlltoAllPivot, info.coll);
  EXPECT_STREQ("AlltoAllPivot", info.opName);
  EXPECT_EQ(send_.data(), info.sendbuff);
  EXPECT_EQ(recv_.data(), info.recvbuff);
  EXPECT_EQ(kCount, info.count);
  EXPECT_EQ(comm_.get(), info.comm);
  EXPECT_EQ(stream_, info.stream);
  EXPECT_EQ(ALLTOALL_PIVOT_CHUNKSTEPS, info.chunkSteps);
  EXPECT_EQ(ALLTOALL_PIVOT_SLICESTEPS, info.sliceSteps);
  EXPECT_FALSE(info.decisionValid);
}

TEST_F(CollectivesMicrotest, AlltoAll_DdaArmsLaunchAsAddons) {
  comm_->rank = 0;
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclAllToAllDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclAllToAllDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclAllToAllDdaFabric"},
                   {RCCL_DDA_IPC, "ncclAllToAllDdaIpc"}},
                  [&] { return AlltoAll(); }, ncclNumOps, "AlltoAll");
}

TEST_F(CollectivesMicrotest, AlltoAll_DdaArmsRunInsideAProfilerEvent) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  comm_->rank = 0;
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclAllToAllDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclAllToAllDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclAllToAllDdaFabric"},
                   {RCCL_DDA_IPC, "ncclAllToAllDdaIpc"}},
                  [&] { return AlltoAll(); }, ncclNumOps, "AlltoAll");
}

TEST_F(CollectivesMicrotest, AlltoAll_CheckModeDivertsDda) {
  comm_->checkMode = ncclCheckModeDebugLocal;
  comm_->rank = 0;
  Decide(RCCL_DDA_FABRIC_LL);
  EXPECT_EQ(ncclSuccess, AlltoAll());
  ASSERT_EQ(1u, fake.enqueued.size());
  EXPECT_EQ(ncclFuncAlltoAll, Info().coll);
  EXPECT_EQ(RCCL_DDA_FABRIC_LL, Info().decision.algo);
  EXPECT_TRUE(fake.addons.empty());
}

// AllReduce dispatch

TEST_F(CollectivesMicrotest, AllReduce_RecordsSelectsAndEnqueuesTheDecision) {
  for (int algo : std::vector<int>{NCCL_ALGO_TREE, RCCL_SYMMETRIC, RCCL_CE_REGISTERED}) {
    SCOPED_TRACE(algo);
    Decide(algo);
    fake.trace.clear();
    fake.enqueued.clear();
    fake.recorded.clear();
    fake.selects.clear();
    EXPECT_EQ(ncclSuccess, AllReduce());
    EXPECT_EQ((std::vector<std::string>{"record", "select", "enqueue AllReduce"}), fake.trace);
    ASSERT_EQ(1u, fake.recorded.size());
    EXPECT_EQ(rccl::rrAllReduce, fake.recorded[0].type);
    ASSERT_EQ(1u, fake.selects.size());
    EXPECT_EQ("AllReduce", fake.selects[0].coll);
    EXPECT_EQ(send_.data(), fake.selects[0].sendbuff);
    EXPECT_EQ(recv_.data(), fake.selects[0].recvbuff);
    EXPECT_EQ(kCount, fake.selects[0].count);
    EXPECT_EQ(ncclProd, fake.selects[0].op);
    EXPECT_EQ(stream_, fake.selects[0].stream);
    EXPECT_FALSE(fake.selects[0].query);
    EXPECT_FALSE(fake.selects[0].hint);
    const ncclInfo& info = Info();
    EXPECT_EQ(ncclFuncAllReduce, info.coll);
    EXPECT_EQ(ncclProd, info.op);
    EXPECT_EQ(nullptr, info.acc);
    EXPECT_TRUE(info.decisionValid);
    EXPECT_EQ(algo, info.decision.algo);
  }
}

TEST_F(CollectivesMicrotest, AllReduce_RecordOrSelectFailureStops) {
  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, AllReduce());
  EXPECT_TRUE(fake.selects.empty());
  fake.recordResult = ncclSuccess;
  fake.selectResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, AllReduce());
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, AllReduce_DdaArmsLaunchAsAddons) {
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclAllReduceDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclAllReduceDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclAllReduceDdaFabric"},
                   {RCCL_DDA_IPC, "ncclAllReduceDdaIpc"}},
                  [&] { return AllReduce(); }, ncclProd, "AllReduce");
}

TEST_F(CollectivesMicrotest, AllReduce_DdaArmsRunInsideAProfilerEvent) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclAllReduceDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclAllReduceDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclAllReduceDdaFabric"},
                   {RCCL_DDA_IPC, "ncclAllReduceDdaIpc"}},
                  [&] { return AllReduce(); }, ncclProd, "AllReduce");
}

// DIRECT_A2A's sum kernel and copies follow its internal P2P launch, so the addon prologue and epilogue bracket it:
// the epilogue records doneEvent after them. Its internal send/recv raise their own profiler events, so the arm opens
// no group and raises none, like the hierarchical arms; it still logs and counts the parent call once.
TEST_F(CollectivesMicrotest, AllReduce_DirectA2aLaunchesInsideTheAddonBracket) {
  Decide(RCCL_DIRECT_A2A);
  for (auto&& result : {ncclRemoteError, ncclSuccess}) {
    SCOPED_TRACE(result);
    fake.trace.clear();
    fake.addons.clear();
    comm_->opCount = 0u;
    fake.addonResult = result;
    EXPECT_EQ(result, AllReduce());
    EXPECT_EQ((std::vector<std::string>{"record", "select", "log AllReduce", "begin", "rcclDirectA2aAllReduce", "end"}),
              fake.trace);
    EXPECT_EQ((result == ncclSuccess ? 1u : 0u), comm_->opCount);
    EXPECT_EQ(result, fake.addonEndSeen);
    ASSERT_EQ(1u, fake.addons.size());
    EXPECT_EQ(send_.data(), fake.addons[0].sendbuff);
    EXPECT_EQ(recv_.data(), fake.addons[0].recvbuff);
    EXPECT_EQ(kCount, fake.addons[0].count);
    EXPECT_EQ(ncclFloat32, fake.addons[0].datatype);
    EXPECT_EQ(ncclProd, fake.addons[0].op);
    EXPECT_EQ(comm_.get(), fake.addons[0].comm);
    EXPECT_EQ(stream_, fake.addons[0].stream);
    EXPECT_TRUE(fake.enqueued.empty());
  }
  fake.addonResult = ncclSuccess;
}

// The decision's DDA cap (a re-routed call's, else none) reaches the fabric AllReduce launcher of each arm.
TEST_F(CollectivesMicrotest, AllReduce_FabricArmsPassTheDecisionsCap) {
  for (int algo : {RCCL_DDA_FABRIC_LL, RCCL_DDA_FABRIC_LL128, RCCL_DDA_FABRIC_VMM}) {
    SCOPED_TRACE(algo);
    Decide(algo);
    for (rcclDdaLaunchCap cap : {rcclDdaLaunchCap{46, 256}, rcclDdaLaunchCap{}}) {
      fake.ddaCaps.clear();
      fake.decision.ddaCap = cap;
      EXPECT_EQ(ncclSuccess, AllReduce());
      ASSERT_EQ(1u, fake.ddaCaps.size());
      EXPECT_EQ(cap.blocks, fake.ddaCaps[0].blocks);
      EXPECT_EQ(cap.threads, fake.ddaCaps[0].threads);
    }
  }
}

TEST_F(CollectivesMicrotest, AllReduce_HostHierLaunchesAsAddon) {
  ExpectAddonArms({{RCCL_HOST_HIER_ALLREDUCE, "rcclHostHierAllReduce"}}, [&] { return AllReduce(); }, ncclProd,
                  "AllReduce");
}

TEST_F(CollectivesMicrotest, AllReduce_CheckModeDivertsAddons) {
  comm_->checkMode = ncclCheckModeDebugLocal;
  for (int algo : {RCCL_CE_2SHOT, RCCL_DDA_IPC, RCCL_HOST_HIER_ALLREDUCE}) {
    Decide(algo);
    fake.enqueued.clear();
    EXPECT_EQ(ncclSuccess, AllReduce());
    ASSERT_EQ(1u, fake.enqueued.size());
    EXPECT_EQ(algo, Info().decision.algo);
  }
  EXPECT_TRUE(fake.addons.empty());
  EXPECT_TRUE(fake.ceArs.empty());
}

TEST_F(CollectivesMicrotest, AllReduce_CeTwoShotRunsInsideAProfilerEvent) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  Decide(RCCL_CE_2SHOT);
  fake.ceArResult = ncclRemoteError;
  EXPECT_EQ(ncclRemoteError, AllReduce());
  EXPECT_EQ((std::vector<std::string>{"record", "select", "profCeCollStart", "log AllReduce",
                                      "begin", "ceAllReduce", "end", "profCeCollStop"}),
            fake.trace);
  EXPECT_EQ(ncclFuncAllReduce, fake.profArgs.func);
  EXPECT_EQ(ncclFloat32, fake.profArgs.datatype);
  EXPECT_EQ(ncclProd, fake.profArgs.redOp);
  EXPECT_EQ(kCount, fake.profArgs.nElts);
  EXPECT_EQ(sizeof(float), fake.profArgs.eltSize);
  EXPECT_EQ(reinterpret_cast<uint8_t*>(send_.data()), fake.profArgs.sendBuff);
  EXPECT_EQ(reinterpret_cast<uint8_t*>(recv_.data()), fake.profArgs.recvBuff);
  // 2.32.6: the handle is an ncclProfilerEventRef holding one slot per profiler plugin; all must be empty.
  for (void* h : fake.profArgs.collApiEventHandle.h) EXPECT_EQ(nullptr, h);
  ASSERT_EQ(1u, fake.ceArs.size());
  EXPECT_EQ(send_.data(), fake.ceArs[0].sendbuff);
  EXPECT_EQ(recv_.data(), fake.ceArs[0].recvbuff);
  EXPECT_EQ(kCount, fake.ceArs[0].count);
  EXPECT_EQ(ncclFloat32, fake.ceArs[0].datatype);
  EXPECT_EQ(ncclProd, fake.ceArs[0].op);
  EXPECT_EQ(nullptr, fake.ceArs[0].win);
  EXPECT_NE(nullptr, fake.ceArs[0].args);
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, AllReduce_CeTwoShotSkipsEmptyCallsAndAFailedProfilerStart) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  Decide(RCCL_CE_2SHOT);
  EXPECT_EQ(ncclSuccess, AllReduce(0));
  EXPECT_EQ((std::vector<std::string>{"record", "select"}), fake.trace);
  fake.profStartResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, AllReduce());
  EXPECT_TRUE(fake.ceArs.empty());
  EXPECT_EQ(0, std::count(fake.trace.begin(), fake.trace.end(), "profCeCollStop"));
}

// ReduceScatter dispatch

TEST_F(CollectivesMicrotest, ReduceScatter_ProbesCaptureIntoTheDecision) {
  comm_->enableDirectReduceScatter = 1;
  fake.capturing = true;
  fake.decision.ceCapturing = false;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ((std::vector<std::string>{"record", "select", "enqueue ReduceScatter"}), fake.trace);
  ASSERT_EQ(1u, fake.recorded.size());
  EXPECT_EQ(rccl::rrReduceScatter, fake.recorded[0].type);
  ASSERT_EQ(1u, fake.selects.size());
  EXPECT_EQ("ReduceScatter", fake.selects[0].coll);
  EXPECT_EQ(send_.data(), fake.selects[0].sendbuff);
  EXPECT_EQ(recv_.data(), fake.selects[0].recvbuff);
  EXPECT_EQ(kCount, fake.selects[0].count);
  EXPECT_EQ(ncclMin, fake.selects[0].op);
  EXPECT_FALSE(fake.selects[0].query);
  EXPECT_EQ(std::vector<int>{2}, fake.captureModes);
  const ncclInfo& info = Info();
  EXPECT_EQ(ncclFuncReduceScatter, info.coll);
  EXPECT_EQ(ncclMin, info.op);
  EXPECT_TRUE(info.decisionValid);
  EXPECT_TRUE(info.decision.ceCapturing);
  EXPECT_FALSE(fake.enqueued[0].directReduceScatter);  // a stale force flag is cleared first

  fake.enqueued.clear();
  fake.capturing = false;
  fake.decision.ceCapturing = true;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_FALSE(Info().decision.ceCapturing);
}

TEST_F(CollectivesMicrotest, ReduceScatter_FailuresBeforeDispatchStopIt) {
  fake.commCountResult = ncclInvalidArgument;
  EXPECT_EQ(ncclInvalidArgument, ReduceScatter());
  EXPECT_TRUE(fake.recorded.empty());
  fake.commCountResult = ncclSuccess;
  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ReduceScatter());
  EXPECT_TRUE(fake.selects.empty());
  EXPECT_TRUE(fake.captureModes.empty());  // capture is after record
  fake.recordResult = ncclSuccess;
  fake.selectResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, ReduceScatter());
  // Capture is latched before select so CE sees graph mode; select failure
  // still stops before enqueue.
  EXPECT_EQ(std::vector<int>{2}, fake.captureModes);
  EXPECT_TRUE(fake.enqueued.empty());
  fake.selectResult = ncclSuccess;
  fake.captureResult = ncclInvalidUsage;
  EXPECT_EQ(ncclInvalidUsage, ReduceScatter());
  EXPECT_TRUE(fake.enqueued.empty());
}

TEST_F(CollectivesMicrotest, ReduceScatter_DdaArmsLaunchAsAddons) {
  comm_->rank = 0;
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclReduceScatterDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclReduceScatterDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclReduceScatterDdaFabric"},
                   {RCCL_DDA_IPC, "ncclReduceScatterDdaIpc"}},
                  [&] { return ReduceScatter(); }, ncclMin, "ReduceScatter");
  // Other addons keep following RCCL_ADDON_DONE_EVENT_ORDERING; only the fp8 widened ReduceScatter forces it.
  EXPECT_FALSE(fake.addonForceOrdering.empty());
  EXPECT_TRUE(std::none_of(fake.addonForceOrdering.begin(), fake.addonForceOrdering.end(), [](bool f) { return f; }));
}

TEST_F(CollectivesMicrotest, ReduceScatter_DdaArmsRunInsideAProfilerEvent) {
  ScopedHook<bool()> pluginLoaded{g_profilerPluginLoaded, []() { return true; }};
  comm_->rank = 0;
  ExpectAddonArms({{RCCL_DDA_FABRIC_LL, "ncclReduceScatterDdaFabricLL"},
                   {RCCL_DDA_FABRIC_LL128, "ncclReduceScatterDdaFabricLL128"},
                   {RCCL_DDA_FABRIC_VMM, "ncclReduceScatterDdaFabric"},
                   {RCCL_DDA_IPC, "ncclReduceScatterDdaIpc"}},
                  [&] { return ReduceScatter(); }, ncclMin, "ReduceScatter");
}

TEST_F(CollectivesMicrotest, ReduceScatter_CheckModeDivertsAddons) {
  comm_->checkMode = ncclCheckModeDebugLocal;
  comm_->rank = 0;
  Decide(RCCL_DIRECT_REDUCESCATTER);
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  ASSERT_EQ(1u, fake.enqueued.size());
  EXPECT_FALSE(Info().useDirect);
  EXPECT_FALSE(fake.enqueued[0].directReduceScatter);
}

// Direct ReduceScatter stages every peer slice into tempBuff, then reduces it, both under the force flag.
TEST_F(CollectivesMicrotest, ReduceScatter_DirectStagesThenReduces) {
  Decide(RCCL_DIRECT_REDUCESCATTER);
  int tempBuff = 0;
  comm_->tempBuff = &tempBuff;
  comm_->rcclUseOneSlice = 1;
  EXPECT_EQ(ncclSuccess, ReduceScatter());
  EXPECT_EQ((std::vector<std::string>{"record", "select", "enqueue ReduceScatter", "enqueue ReduceScatter"}),
            fake.trace);
  ASSERT_EQ(2u, fake.enqueued.size());
  const ncclInfo& stage = Info(0);
  EXPECT_TRUE(stage.useDirect);
  EXPECT_EQ(send_.data(), stage.sendbuff);
  EXPECT_EQ(&tempBuff, stage.recvbuff);
  EXPECT_EQ(kCount, stage.count);
  EXPECT_EQ(ncclMin, stage.op);
  EXPECT_EQ(REDUCESCATTER_CHUNKSTEPS, stage.chunkSteps);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS_SINGLE_NODE, stage.sliceSteps);
  const ncclInfo& reduce = Info(1);
  EXPECT_FALSE(reduce.useDirect);
  EXPECT_EQ(send_.data(), reduce.sendbuff);
  EXPECT_EQ(recv_.data(), reduce.recvbuff);
  EXPECT_EQ(REDUCESCATTER_SLICESTEPS_SINGLE_NODE, reduce.sliceSteps);
  EXPECT_TRUE(fake.enqueued[0].directReduceScatter);
  EXPECT_TRUE(fake.enqueued[1].directReduceScatter);
  EXPECT_FALSE(comm_->enableDirectReduceScatter);
}

TEST_F(CollectivesMicrotest, ReduceScatter_DirectClearsTheForceFlagOnFailure) {
  Decide(RCCL_DIRECT_REDUCESCATTER);
  fake.enqueueResults = {ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, ReduceScatter());
  EXPECT_EQ(1u, fake.enqueued.size());
  EXPECT_FALSE(comm_->enableDirectReduceScatter);
  fake.enqueued.clear();
  fake.enqueueResults = {ncclSuccess, ncclInvalidUsage};
  EXPECT_EQ(ncclInvalidUsage, ReduceScatter());
  EXPECT_EQ(2u, fake.enqueued.size());
  EXPECT_FALSE(comm_->enableDirectReduceScatter);
}

TEST_F(CollectivesMicrotest, ReduceScatter_EmptyDirectCallIsANoOp) {
  Decide(RCCL_DIRECT_REDUCESCATTER);
  comm_->enableDirectReduceScatter = 1;
  EXPECT_EQ(ncclSuccess, ReduceScatter(0));
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_FALSE(comm_->enableDirectReduceScatter);
}

// fp8 ReduceScatter widened to float (AICOMRCCL-4020): inside one addon launch, widen each column chunk into the
// communicator's persistent scratch, run a float ReduceScatter on it through the native enqueue, then narrow the
// result back to fp8. The float collective is an enqueued float ReduceScatter whose decision only denies the
// symmetric kernel, so a nested addon launch cannot reset the outer one.
class CollectivesFp8WidenMicrotest : public CollectivesMicrotest {
 protected:
  struct Widen {
    float* dst;
    const void* src;
    size_t rowStride, nRows, chunk;
    ncclDataType_t type;
  };
  struct Narrow {
    void* dst;
    const float* src;
    size_t n;
    float divisor;
    ncclDataType_t type;
  };

  void SetUp() override {
    CollectivesMicrotest::SetUp();
    comm_->fp8RsWidenMinRanks = 3;
    comm_->fp8RsWidenScratchMax = size_t(256) << 20;
    Decide(RCCL_FP8_WIDEN_REDUCESCATTER);
  }

  void TearDown() override {
    ResetSchedStubs();
    ResetCommFakes();
    for (void* p : allocs_) std::free(p);
    CollectivesMicrotest::TearDown();
  }

  ncclResult_t Fp8ReduceScatter(size_t count, ncclRedOp_t op = ncclAvg) {
    return ncclReduceScatter_impl(fp8Send_.data(), fp8Recv_.data(), count, ncclFloat8e4m3, op, comm_.get(), stream_);
  }

  std::vector<std::pair<void*, size_t>> mallocs_;
  std::vector<void*> allocs_;
  std::vector<Widen> widens_;
  std::vector<Narrow> narrows_;
  hipError_t mallocResult_ = hipSuccess;
  ncclResult_t widenResult_ = ncclSuccess;
  std::vector<uint8_t> fp8Send_ = std::vector<uint8_t>(kCount * kNRanks);
  std::vector<uint8_t> fp8Recv_ = std::vector<uint8_t>(kCount * kNRanks);

  // rcclFp8RsWidenScratch (init.cc, tested in init-test; it returns the scratch allocated at init): records each
  // request and hands back a fresh host buffer of that size, or fails while mallocResult_ is set.
  std::vector<size_t> scratchRequests_;
  ScopedHook<ncclResult_t(struct ncclComm*, size_t, float**)> scratch_{
      g_rcclFp8RsWidenScratch, [this](struct ncclComm*, size_t bytes, float** out) -> ncclResult_t {
        fake.trace.push_back("scratch");
        scratchRequests_.push_back(bytes);
        if (mallocResult_ != hipSuccess) return ncclUnhandledCudaError;
        void* buf = std::malloc(bytes);
        allocs_.push_back(buf);
        mallocs_.push_back({buf, bytes});
        *out = static_cast<float*>(buf);
        return ncclSuccess;
      }};
  ScopedHook<ncclResult_t(float*, void const*, size_t, size_t, size_t, ncclDataType_t, hipStream_t)> widen_{
      g_rcclLaunchFp8Widen, [this](float* dst, void const* src, size_t rowStride, size_t nRows, size_t chunk,
                                   ncclDataType_t type, hipStream_t st) {
        fake.trace.push_back("widen");
        EXPECT_EQ(stream_, st);
        widens_.push_back({dst, src, rowStride, nRows, chunk, type});
        return widenResult_;
      }};
  ScopedHook<ncclResult_t(void*, float const*, size_t, float, ncclDataType_t, hipStream_t)> narrow_{
      g_rcclLaunchFp8Narrow,
      [this](void* dst, float const* src, size_t n, float divisor, ncclDataType_t type, hipStream_t st) {
        fake.trace.push_back("narrow");
        EXPECT_EQ(stream_, st);
        narrows_.push_back({dst, src, n, divisor, type});
        return ncclSuccess;
      }};
};

TEST_F(CollectivesFp8WidenMicrotest, WidensReducesInFloatAndNarrowsInsideOneAddonLaunch) {
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount));
  // One bracket around the whole sequence: its prologue orders the widen after the previous collective, and its
  // epilogue records doneEvent after the narrow.
  EXPECT_EQ((std::vector<std::string>{"record", "select", "log ReduceScatter", "begin", "scratch", "widen",
                                      "enqueue ReduceScatter", "narrow", "end"}),
            fake.trace);
  // The scratch is shared by every call on the communicator, so the bracket orders through doneEvent even with
  // RCCL_ADDON_DONE_EVENT_ORDERING=0.
  EXPECT_EQ(std::vector<bool>{true}, fake.addonForceOrdering);
  // The bracket counts the fp8 call. In production each float chunk's ncclEnqueueCheck counts too; the fake
  // enqueue here does not.
  EXPECT_EQ(1u, comm_->opCount);
  // The call asks for exactly one chunk of float send and receive data.
  EXPECT_EQ(std::vector<size_t>{kCount * (kNRanks + 1) * sizeof(float)}, scratchRequests_);
  ASSERT_EQ(1u, mallocs_.size());
  float* scratch = static_cast<float*>(mallocs_[0].first);
  ASSERT_EQ(1u, widens_.size());
  EXPECT_EQ(scratch, widens_[0].dst);
  EXPECT_EQ(fp8Send_.data(), widens_[0].src);
  EXPECT_EQ(kCount, widens_[0].rowStride);
  EXPECT_EQ((size_t)kNRanks, widens_[0].nRows);
  EXPECT_EQ(kCount, widens_[0].chunk);
  EXPECT_EQ(ncclFloat8e4m3, widens_[0].type);
  ASSERT_EQ(1u, fake.enqueued.size());
  const ncclInfo& rs = Info(0);
  EXPECT_EQ(ncclFloat32, rs.datatype);
  // Avg runs as a float Sum; the narrow divides by nRanks once, like the two-level path.
  EXPECT_EQ(ncclSum, rs.op);
  EXPECT_EQ(kCount, rs.count);
  EXPECT_EQ(scratch, rs.sendbuff);
  EXPECT_EQ(scratch + kCount * kNRanks, rs.recvbuff);
  EXPECT_EQ(stream_, rs.stream);
  // The float collective is not re-selected into another addon: its decision denies the symmetric kernel.
  EXPECT_TRUE(rs.decisionValid);
  EXPECT_EQ(NCCL_ALGO_RING, rs.decision.algo);
  ASSERT_EQ(1u, narrows_.size());
  EXPECT_EQ(fp8Recv_.data(), narrows_[0].dst);
  EXPECT_EQ(scratch + kCount * kNRanks, narrows_[0].src);
  EXPECT_EQ(kCount, narrows_[0].n);
  EXPECT_EQ(float(kNRanks), narrows_[0].divisor);
  EXPECT_EQ(ncclFloat8e4m3, narrows_[0].type);
  EXPECT_EQ(ncclSuccess, fake.addonEndSeen);
}

// A message larger than the agreed scratch runs in column chunks: chunk k covers elements [o, o+c) of every rank's
// slice. The scratch never exceeds comm->fp8RsWidenScratchMax.
TEST_F(CollectivesFp8WidenMicrotest, LargeMessageRunsInColumnChunks) {
  comm_->fp8RsWidenScratchMax = size_t(1) << 20;
  const size_t chunk = (size_t(1) << 20) / (sizeof(float) * (kNRanks + 1));
  const size_t count = 2 * chunk + 5;
  fp8Send_.assign(count * kNRanks, 0);
  fp8Recv_.assign(count * kNRanks, 0);
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(count, ncclSum));
  EXPECT_EQ(std::vector<size_t>{chunk * (kNRanks + 1) * sizeof(float)}, scratchRequests_);
  EXPECT_LE(scratchRequests_[0], comm_->fp8RsWidenScratchMax);
  const std::vector<size_t> offsets{0, chunk, 2 * chunk};
  const std::vector<size_t> sizes{chunk, chunk, 5};
  ASSERT_EQ(3u, widens_.size());
  ASSERT_EQ(3u, narrows_.size());
  ASSERT_EQ(3u, fake.enqueued.size());
  for (size_t k = 0; k < 3; k++) {
    SCOPED_TRACE(k);
    EXPECT_EQ(fp8Send_.data() + offsets[k], widens_[k].src);
    EXPECT_EQ(count, widens_[k].rowStride);
    EXPECT_EQ(sizes[k], widens_[k].chunk);
    EXPECT_EQ(sizes[k], Info(k).count);
    EXPECT_EQ(ncclSum, Info(k).op);
    EXPECT_EQ(fp8Recv_.data() + offsets[k], narrows_[k].dst);
    EXPECT_EQ(sizes[k], narrows_[k].n);
    EXPECT_EQ(1.0f, narrows_[k].divisor);
  }
  // One launch bracket around every chunk.
  EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), std::string("begin")));
  EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), std::string("end")));
}

// rcclFp8RsWidenScratch failing (no scratch, or a call larger than the agreed size) ends the launch before any work.
TEST_F(CollectivesFp8WidenMicrotest, ScratchFailureIsReportedAndEndsTheLaunch) {
  mallocResult_ = hipErrorOutOfMemory;
  EXPECT_EQ(ncclUnhandledCudaError, Fp8ReduceScatter(kCount));
  EXPECT_TRUE(widens_.empty());
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_EQ(ncclUnhandledCudaError, fake.addonEndSeen);
}

TEST_F(CollectivesFp8WidenMicrotest, StepFailureStopsTheRest) {
  widenResult_ = ncclInternalError;
  EXPECT_EQ(ncclInternalError, Fp8ReduceScatter(kCount));
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_TRUE(narrows_.empty());
  EXPECT_EQ(ncclInternalError, fake.addonEndSeen);

  widenResult_ = ncclSuccess;
  fake.enqueueResults = {ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, Fp8ReduceScatter(kCount));
  EXPECT_TRUE(narrows_.empty());
  EXPECT_EQ(ncclRemoteError, fake.addonEndSeen);
}

TEST_F(CollectivesFp8WidenMicrotest, EmptyCallIsANoOp) {
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(0));
  EXPECT_TRUE(mallocs_.empty());
  EXPECT_TRUE(widens_.empty());
  EXPECT_TRUE(fake.enqueued.empty());
}

// Two-level fp8 ReduceScatter (rcclFp8TwoLevelReduceScatter), taken when every node has the same number of ranks:
// a grouped fp8 exchange inside the node, a float sum of the node's slices, a grouped exchange of float node partials
// between nodes, then a float sum, a divide for avg and a narrow. Chunk i's intra-node exchange shares a group with chunk i-1's
// inter-node exchange. The layout here is 2 nodes of 2 ranks with a non-compact rank order, so every rank lookup must
// go through nodeRanks: node 0 = ranks {0, 2}, node 1 = ranks {1, 3}. This rank (kRank = 1) is node 1, local rank 0.
class CollectivesFp8TwoLevelMicrotest : public CollectivesFp8WidenMicrotest {
 protected:
  static constexpr int kNodes = 2;
  static constexpr int kLocal = 2;
  struct SumSlices {
    float* dst;
    const void* src;
    size_t nSlices, n;
    ncclDataType_t type;
  };
  struct SumNarrow {
    void* dst;
    const float* src;
    const float* selfSrc;
    size_t self, nSlices, n;
    float divisor;
    ncclDataType_t type;
  };

  void SetUp() override {
    CollectivesFp8WidenMicrotest::SetUp();
    SetLayout({{0, 2}, {1, 3}}, /*node=*/1, /*localRank=*/0);
  }

  // nodes[n][l] is the rank of node n's local rank l.
  void SetLayout(std::vector<std::vector<int>> nodes, int node, int localRank) {
    layout_ = std::move(nodes);
    nodeRanks_.assign(layout_.size(), {});
    for (size_t n = 0; n < layout_.size(); n++) {
      nodeRanks_[n].localRanks = (int)layout_[n].size();
      nodeRanks_[n].localRankToRank = layout_[n].data();
    }
    comm_->nNodes = (int)layout_.size();
    comm_->node = node;
    comm_->localRank = localRank;
    comm_->localRanks = (int)layout_[node].size();
    comm_->minLocalRanks = comm_->maxLocalRanks = comm_->localRanks;
    comm_->nodeRanks = nodeRanks_.data();
    comm_->fp8RsWidenTwoLevel = true;  // init's decision (rcclFp8RsWidenTwoLevelAllowed, tested in wrap-test.cc)
  }

  // Trace with the p2p enqueues shortened to S<peer>/R<peer>.
  std::vector<std::string> Steps() const {
    std::vector<std::string> out;
    size_t e = 0;
    for (const std::string& t : fake.trace) {
      if (t == "enqueue Send" || t == "enqueue Recv") {
        const ncclInfo& info = fake.enqueued.at(e++).info;
        out.push_back((t == "enqueue Send" ? "S" : "R") + std::to_string(info.root));
      } else if (t.rfind("enqueue ", 0) == 0) {
        e++;
        out.push_back(t);
      } else if (t == "sumSlices" || t == "sumNarrow" || t == "memcpy" || t == "scratch" || t == "widen" ||
                 t.rfind("group", 0) == 0) {
        out.push_back(t);
      }
    }
    return out;
  }

  // Groups as the real ones behave: start raises ncclGroupDepth, so ncclGroupErrCheck records a failed enqueue in
  // ncclGroupError; the outermost end returns (and clears) it, a nested end returns success and keeps it. The trace
  // shows "{" and "}" (or "}!" when the outermost group carried an error), so a test can see which sends and receives
  // share a group.
  ScopedHook<ncclResult_t()> groupStart_{g_ncclGroupStartInternal, [] {
    fake.trace.push_back("group{");
    ncclGroupDepth++;
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(ncclSimInfo_t*)> groupEnd_{g_ncclGroupEndInternal, [](ncclSimInfo_t*) {
    if (--ncclGroupDepth > 0) {
      fake.trace.push_back("group}");
      return ncclSuccess;
    }
    const ncclResult_t res = ncclGroupError;
    ncclGroupError = ncclSuccess;
    fake.trace.push_back(res == ncclSuccess ? "group}" : "group}!");
    return res;
  }};
  std::vector<std::vector<int>> layout_;
  std::vector<ncclNodeRanks> nodeRanks_;
  std::vector<SumSlices> sumSlices_;
  std::vector<SumNarrow> sumNarrows_;
  ncclResult_t sumSlicesResult_ = ncclSuccess;
  ScopedHook<ncclResult_t(float*, void const*, size_t, size_t, ncclDataType_t, hipStream_t)> sumSlicesHook_{
      g_rcclLaunchFp8SumSlices,
      [this](float* dst, void const* src, size_t nSlices, size_t n, ncclDataType_t type, hipStream_t st) {
        fake.trace.push_back("sumSlices");
        EXPECT_EQ(stream_, st);
        sumSlices_.push_back({dst, src, nSlices, n, type});
        return sumSlicesResult_;
      }};
  ScopedHook<ncclResult_t(void*, float const*, float const*, size_t, size_t, size_t, float, ncclDataType_t,
                          hipStream_t)>
      sumNarrowHook_{g_rcclLaunchFp8SumNarrow,
                     [this](void* dst, float const* src, float const* selfSrc, size_t self, size_t nSlices, size_t n,
                            float divisor, ncclDataType_t type, hipStream_t st) {
                       fake.trace.push_back("sumNarrow");
                       EXPECT_EQ(stream_, st);
                       sumNarrows_.push_back({dst, src, selfSrc, self, nSlices, n, divisor, type});
                       return ncclSuccess;
                     }};
};

TEST_F(CollectivesFp8TwoLevelMicrotest, ExchangesFp8InsideTheNodeAndFloatPartialsBetweenNodes) {
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount, ncclSum));
  // One addon launch around everything, ordered through doneEvent like the flat path.
  EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), std::string("begin")));
  EXPECT_EQ(std::vector<bool>{true}, fake.addonForceOrdering);
  EXPECT_EQ(ncclSuccess, fake.addonEndSeen);
  // Own share copied, fp8 exchange with the other local rank (3), node sum, float exchange with the rank of the other
  // node that has this local index (0), final sum and narrow.
  EXPECT_EQ((std::vector<std::string>{"scratch", "memcpy", "memcpy", "group{", "S3", "R3", "S3", "R3", "group}",
                                      "sumSlices", "group{", "S0", "R0", "group}", "sumNarrow"}),
            Steps());
  // fp8 slices [L][N][c] + float partial [N][c] + float received partials [N][c], in one chunk.
  const size_t c = kCount;
  EXPECT_EQ(std::vector<size_t>{c * (kLocal * kNodes + 2 * kNodes * sizeof(float))}, scratchRequests_);
  float* partial = static_cast<float*>(mallocs_.at(0).first);
  float* peerPartial = partial + kNodes * c;
  uint8_t* slices = reinterpret_cast<uint8_t*>(partial + 2 * kNodes * c);
  // Own share: slices[myLocal = 0][n] = this rank's data for rank (n, 0), i.e. ranks 0 and 1.
  ASSERT_EQ(2u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(slices + 0 * c, g_hipMemcpyAsyncArgs[0].dst);
  EXPECT_EQ(fp8Send_.data() + 0 * c, g_hipMemcpyAsyncArgs[0].src);
  EXPECT_EQ(slices + 1 * c, g_hipMemcpyAsyncArgs[1].dst);
  EXPECT_EQ(fp8Send_.data() + 1 * c, g_hipMemcpyAsyncArgs[1].src);
  EXPECT_EQ(c, g_hipMemcpyAsyncArgs[1].bytes);
  // To local rank 1 (rank 3): this rank's data for ranks (0, 1) = 2 and (1, 1) = 3; from it, slices[1][0] and [1][1].
  ASSERT_EQ(6u, fake.enqueued.size());
  const std::vector<std::pair<ncclFunc_t, void*>> intra = {{ncclFuncSend, fp8Send_.data() + 2 * c},
                                                           {ncclFuncRecv, slices + (1 * kNodes + 0) * c},
                                                           {ncclFuncSend, fp8Send_.data() + 3 * c},
                                                           {ncclFuncRecv, slices + (1 * kNodes + 1) * c}};
  for (size_t i = 0; i < intra.size(); i++) {
    SCOPED_TRACE(i);
    EXPECT_EQ(intra[i].first, Info(i).coll);
    EXPECT_EQ(intra[i].second, Info(i).recvbuff);
    EXPECT_EQ(nullptr, Info(i).sendbuff);
    EXPECT_EQ(c, Info(i).count);
    EXPECT_EQ(ncclUint8, Info(i).datatype);
    EXPECT_EQ(comm_.get(), Info(i).comm);
    EXPECT_EQ(stream_, Info(i).stream);
  }
  ASSERT_EQ(1u, sumSlices_.size());
  EXPECT_EQ(partial, sumSlices_[0].dst);
  EXPECT_EQ(slices, sumSlices_[0].src);
  EXPECT_EQ((size_t)kLocal, sumSlices_[0].nSlices);
  EXPECT_EQ(kNodes * c, sumSlices_[0].n);
  EXPECT_EQ(ncclFloat8e4m3, sumSlices_[0].type);
  // partial[0], node 1's sum for rank (0, 0) = 0, goes to rank 0; rank 0's partial for this rank lands in
  // peerPartial[0].
  EXPECT_EQ(ncclFuncSend, Info(4).coll);
  EXPECT_EQ(partial + 0 * c, Info(4).recvbuff);
  EXPECT_EQ(ncclFuncRecv, Info(5).coll);
  EXPECT_EQ(peerPartial + 0 * c, Info(5).recvbuff);
  for (size_t i = 4; i < 6; i++) {
    EXPECT_EQ(c, Info(i).count);
    EXPECT_EQ(ncclFloat32, Info(i).datatype);
  }
  ASSERT_EQ(1u, sumNarrows_.size());
  EXPECT_EQ(fp8Recv_.data(), sumNarrows_[0].dst);
  EXPECT_EQ(peerPartial, sumNarrows_[0].src);
  EXPECT_EQ(partial + 1 * c, sumNarrows_[0].selfSrc);
  EXPECT_EQ(1u, sumNarrows_[0].self);
  EXPECT_EQ((size_t)kNodes, sumNarrows_[0].nSlices);
  EXPECT_EQ(c, sumNarrows_[0].n);
  EXPECT_EQ(1.0f, sumNarrows_[0].divisor);
  EXPECT_EQ(ncclFloat8e4m3, sumNarrows_[0].type);
  // Not the flat path.
  EXPECT_TRUE(widens_.empty());
  EXPECT_TRUE(narrows_.empty());
}

// Avg divides by nRanks once at the end (a correctly rounded divide, not a multiply by a rounded 1/nRanks).
TEST_F(CollectivesFp8TwoLevelMicrotest, AvgDividesByNRanksOnce) {
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount, ncclAvg));
  ASSERT_EQ(1u, sumNarrows_.size());
  EXPECT_EQ(float(kNRanks), sumNarrows_[0].divisor);
  // Every exchange is a plain copy of data; the op only reaches the final divide.
  for (const auto& e : fake.enqueued) EXPECT_EQ(ncclSum, e.info.op);
}

// Chunk i's intra-node exchange runs in the same group as chunk i-1's inter-node exchange, so the two links overlap.
// The single buffers stay safe by stream order: chunk i-1's final sum reads partial before chunk i's node sum
// overwrites it.
TEST_F(CollectivesFp8TwoLevelMicrotest, ChunksArePipelinedAcrossTheTwoExchanges) {
  const size_t perElem = kLocal * kNodes + 2 * kNodes * sizeof(float);
  comm_->fp8RsWidenScratchMax = 8 * perElem;
  const size_t count = 19;  // chunks of 8, 8, 3
  fp8Send_.assign(count * kNRanks, 0);
  fp8Recv_.assign(count * kNRanks, 0);
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(count, ncclSum));
  EXPECT_EQ((std::vector<std::string>{"scratch",
                                      // chunk 0: own copies, fp8 exchange, node sum
                                      "memcpy", "memcpy", "group{", "S3", "R3", "S3", "R3", "group}", "sumSlices",
                                      // chunk 1's own copies, then one group: chunk 1 fp8 + chunk 0 float
                                      "memcpy", "memcpy", "group{", "S3", "R3", "S3", "R3", "S0", "R0", "group}",
                                      // chunk 0 final sum before chunk 1's node sum overwrites partial
                                      "sumNarrow", "sumSlices",
                                      // chunk 2 (3 elements) + chunk 1 float
                                      "memcpy", "memcpy", "group{", "S3", "R3", "S3", "R3", "S0", "R0", "group}",
                                      "sumNarrow", "sumSlices",
                                      // chunk 2 float, final sum
                                      "group{", "S0", "R0", "group}", "sumNarrow"}),
            Steps());
  const std::vector<size_t> offsets{0, 8, 16};
  const std::vector<size_t> sizes{8, 8, 3};
  ASSERT_EQ(3u, sumSlices_.size());
  ASSERT_EQ(3u, sumNarrows_.size());
  for (size_t k = 0; k < 3; k++) {
    SCOPED_TRACE(k);
    EXPECT_EQ(kNodes * sizes[k], sumSlices_[k].n);
    EXPECT_EQ(fp8Recv_.data() + offsets[k], sumNarrows_[k].dst);
    EXPECT_EQ(sizes[k], sumNarrows_[k].n);
  }
  // The fp8 sends of chunk k start at column offsets[k] of the destination rank's slice, and the float sends of
  // chunk k-1 carry that chunk's size.
  std::vector<const ncclInfo*> fp8Sends, floatSends;
  for (const auto& e : fake.enqueued) {
    if (e.info.coll != ncclFuncSend) continue;
    (e.info.datatype == ncclUint8 ? fp8Sends : floatSends).push_back(&e.info);
  }
  ASSERT_EQ(6u, fp8Sends.size());
  ASSERT_EQ(3u, floatSends.size());
  for (size_t k = 0; k < 3; k++) {
    SCOPED_TRACE(k);
    EXPECT_EQ(fp8Send_.data() + 2 * count + offsets[k], fp8Sends[2 * k]->recvbuff);
    EXPECT_EQ(fp8Send_.data() + 3 * count + offsets[k], fp8Sends[2 * k + 1]->recvbuff);
    EXPECT_EQ(sizes[k], fp8Sends[2 * k]->count);
    EXPECT_EQ(sizes[k], floatSends[k]->count);
  }
  EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), std::string("begin")));
}

// One node: no inter-node exchange, and the final sum has the one node partial.
TEST_F(CollectivesFp8TwoLevelMicrotest, SingleNodeSkipsTheInterNodeExchange) {
  SetLayout({{0, 1, 2, 3}}, /*node=*/0, /*localRank=*/1);
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_EQ((std::vector<std::string>{"scratch", "memcpy", "group{", "S0", "R0", "S2", "R2", "S3", "R3", "group}",
                                      "sumSlices", "sumNarrow"}),
            Steps());
  ASSERT_EQ(1u, sumNarrows_.size());
  EXPECT_EQ(0u, sumNarrows_[0].self);
  EXPECT_EQ(1u, sumNarrows_[0].nSlices);
}

// One rank per node: no intra-node exchange, only the own copies and the float exchange.
TEST_F(CollectivesFp8TwoLevelMicrotest, OneRankPerNodeSkipsTheIntraNodeExchange) {
  SetLayout({{2}, {1}, {0}, {3}}, /*node=*/1, /*localRank=*/0);
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_EQ((std::vector<std::string>{"scratch", "memcpy", "memcpy", "memcpy", "memcpy", "sumSlices", "group{", "S2",
                                      "R2", "S0", "R0", "S3", "R3", "group}", "sumNarrow"}),
            Steps());
  ASSERT_EQ(1u, sumSlices_.size());
  EXPECT_EQ(1u, sumSlices_[0].nSlices);
}

// Where init ruled the two-level path out (uneven nodes, or a process with several ranks), the call takes the flat
// path; so does a comm without node tables.
TEST_F(CollectivesFp8TwoLevelMicrotest, TwoLevelRuledOutAtInitTakesTheFlatPath) {
  comm_->fp8RsWidenTwoLevel = false;
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_EQ(1u, widens_.size());
  EXPECT_TRUE(sumSlices_.empty());

  widens_.clear();
  comm_->fp8RsWidenTwoLevel = true;
  comm_->nodeRanks = nullptr;
  EXPECT_EQ(ncclSuccess, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_EQ(1u, widens_.size());
  EXPECT_TRUE(sumSlices_.empty());
}

TEST_F(CollectivesFp8TwoLevelMicrotest, ExchangeFailureStopsTheRest) {
  // The second fp8 send fails: no more enqueues, the group still closes and carries the error, nothing after it runs,
  // and the error ends the launch.
  fake.enqueueResults = {ncclSuccess, ncclSuccess, ncclRemoteError};
  EXPECT_EQ(ncclRemoteError, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_EQ(3u, fake.enqueued.size());
  EXPECT_EQ((std::vector<std::string>{"scratch", "memcpy", "memcpy", "group{", "S3", "R3", "S3", "group}!"}), Steps());
  EXPECT_EQ(0, ncclGroupDepth);
  EXPECT_TRUE(sumSlices_.empty());
  EXPECT_TRUE(sumNarrows_.empty());
  EXPECT_EQ(ncclRemoteError, fake.addonEndSeen);

  // The node sum fails: no float exchange.
  fake.enqueued.clear();
  sumSlicesResult_ = ncclInternalError;
  EXPECT_EQ(ncclInternalError, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_EQ(4u, fake.enqueued.size());
  EXPECT_TRUE(sumNarrows_.empty());
  EXPECT_EQ(ncclInternalError, fake.addonEndSeen);
}

TEST_F(CollectivesFp8TwoLevelMicrotest, ScratchAndCopyFailuresEndTheLaunchBeforeAnyExchange) {
  mallocResult_ = hipErrorOutOfMemory;
  EXPECT_EQ(ncclUnhandledCudaError, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_EQ(ncclUnhandledCudaError, fake.addonEndSeen);

  mallocResult_ = hipSuccess;
  fake.memcpyResults = {hipErrorInvalidValue};
  EXPECT_EQ(ncclUnhandledCudaError, Fp8ReduceScatter(kCount, ncclSum));
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_EQ(ncclUnhandledCudaError, fake.addonEndSeen);
}

// In place (recvbuff = sendbuff + rank * count): each chunk's result lands at its column of this rank's slice, after
// every read of those columns.
TEST_F(CollectivesFp8TwoLevelMicrotest, InPlaceWritesEachChunkToThisRanksSlice) {
  const size_t perElem = kLocal * kNodes + 2 * kNodes * sizeof(float);
  comm_->fp8RsWidenScratchMax = 8 * perElem;
  const size_t count = 16;
  fp8Send_.assign(count * kNRanks, 0);
  uint8_t* own = fp8Send_.data() + kRank * count;
  EXPECT_EQ(ncclSuccess, ncclReduceScatter_impl(fp8Send_.data(), own, count, ncclFloat8e4m3, ncclSum, comm_.get(),
                                                stream_));
  ASSERT_EQ(2u, sumNarrows_.size());
  EXPECT_EQ(own, sumNarrows_[0].dst);
  EXPECT_EQ(own + 8, sumNarrows_[1].dst);
  // This rank's own columns are read by the own-share copy of the same chunk (rank (1, 0) = this rank), which runs
  // before that chunk's final narrow.
  ASSERT_EQ(4u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(own, g_hipMemcpyAsyncArgs[1].src);
  EXPECT_EQ(own + 8, g_hipMemcpyAsyncArgs[3].src);
}

// AlltoAllv: per-peer Send/Recv, or a size-metadata exchange that feeds the CE planners.

class CollectivesAlltoAllvMicrotest : public CollectivesMicrotest {
 protected:
  void SetUp() override {
    CollectivesMicrotest::SetUp();
    comm_->config.blocking = 1;
    comm_->allRanksBlocking = true;
    fake.windows[send_.data()] = &sendWin_;
    fake.windows[recv_.data()] = &recvWin_;
    fake.regType = ncclSymSendRegRecvReg;
  }
  ncclResult_t AlltoAllv() {
    return ncclAlltoAllv_impl(send_.data(), sendcounts_, sdispls_, recv_.data(), recvcounts_, rdispls_, ncclFloat32,
                              comm_.get(), stream_);
  }
  // The [sendSizes, sendDispls, recvSizes, recvDispls] block this rank publishes, in bytes.
  std::vector<size_t> LocalBlock() {
    std::vector<size_t> block(4 * kNRanks);
    ncclAlltoAllvPackLocalSizes(block.data(), kNRanks, sendcounts_, sdispls_, recvcounts_, rdispls_);
    for (size_t& v : block) v *= sizeof(float);
    return block;
  }
  void ScriptPeerBlocks() {
    for (int r = 0; r < kNRanks; r++) {
      fake.peerMeta[r].assign(4 * kNRanks, 0);
      for (int i = 0; i < 4 * kNRanks; i++) fake.peerMeta[r][i] = 1000 * r + i;
    }
  }
  size_t sendcounts_[kNRanks] = {1, 2, 3, 4};
  size_t sdispls_[kNRanks] = {0, 1, 3, 6};
  size_t recvcounts_[kNRanks] = {4, 3, 2, 1};
  size_t rdispls_[kNRanks] = {0, 4, 7, 9};
  ncclDevrWindow sendWin_{};
  ncclDevrWindow recvWin_{};
};

TEST_F(CollectivesAlltoAllvMicrotest, PeerToPeer_PostsEveryPeerAtItsDisplacement) {
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  ASSERT_EQ(1u, fake.recorded.size());
  EXPECT_EQ(rccl::rrAllToAllv, fake.recorded[0].type);
  EXPECT_EQ(send_.data(), fake.recorded[0].sendbuff);
  EXPECT_EQ(recv_.data(), fake.recorded[0].recvbuff);
  EXPECT_EQ(0u, fake.recorded[0].count);
  EXPECT_EQ(sendcounts_, fake.recorded[0].sendcounts);
  EXPECT_EQ(rdispls_, fake.recorded[0].rdispls);
  EXPECT_EQ((std::vector<bool>{true, false}), g_recorderSkips);
  ASSERT_EQ(2u * kNRanks, fake.p2ps.size());
  for (int r = 0; r < kNRanks; r++) {
    SCOPED_TRACE(r);
    const P2p& send = fake.p2ps[2 * r];
    const P2p& recv = fake.p2ps[2 * r + 1];
    EXPECT_TRUE(send.send);
    EXPECT_EQ(send_.data() + sdispls_[r], send.buff);
    EXPECT_EQ(sendcounts_[r], send.count);
    EXPECT_EQ(ncclFloat32, send.datatype);
    EXPECT_EQ(r, send.peer);
    EXPECT_FALSE(recv.send);
    EXPECT_EQ(recv_.data() + rdispls_[r], recv.buff);
    EXPECT_EQ(recvcounts_[r], recv.count);
    EXPECT_EQ(r, recv.peer);
  }
  EXPECT_EQ((std::vector<std::string>{"record", "findWindow", "findWindow", "groupStart", "groupEnd"}), fake.trace);
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_TRUE(fake.memAllocSizes.empty());
}

TEST_F(CollectivesAlltoAllvMicrotest, Eligibility_SeesTheWindowsRegistrationSysmemAndCapture) {
  fake.sysmemWindows.insert(&recvWin_);
  fake.capturing = true;
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  ASSERT_EQ(1u, fake.regTypeArgs.size());
  EXPECT_EQ(&sendWin_, fake.regTypeArgs[0].first);
  EXPECT_EQ(&recvWin_, fake.regTypeArgs[0].second);
  EXPECT_EQ(std::vector<int>{2}, fake.captureModes);
  ASSERT_EQ(1u, fake.ceEligCalls.size());
  EXPECT_EQ(ncclFloat32, fake.ceEligCalls[0].datatype);
  EXPECT_EQ(ncclSymSendRegRecvReg, fake.ceEligCalls[0].regType);
  EXPECT_TRUE(fake.ceEligCalls[0].sysmem);
  EXPECT_TRUE(fake.ceEligCalls[0].capturing);
  ASSERT_EQ(1u, fake.hierEligCalls.size());
  EXPECT_EQ(&sendWin_, fake.hierEligCalls[0].sendWin);
  EXPECT_EQ(&recvWin_, fake.hierEligCalls[0].recvWin);
  EXPECT_TRUE(fake.hierEligCalls[0].sysmem);
  EXPECT_TRUE(fake.hierEligCalls[0].capturing);

  fake.sysmemWindows = {&sendWin_};
  fake.capturing = false;
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  EXPECT_TRUE(fake.ceEligCalls[1].sysmem);
  EXPECT_FALSE(fake.ceEligCalls[1].capturing);
  fake.sysmemWindows.clear();
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  EXPECT_FALSE(fake.ceEligCalls[2].sysmem);
  EXPECT_FALSE(fake.hierEligCalls[2].sysmem);
}

TEST_F(CollectivesAlltoAllvMicrotest, SetupFailuresStopBeforeAnyTraffic) {
  fake.recordResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, AlltoAllv());
  fake.recordResult = ncclSuccess;
  fake.commCountResult = ncclInvalidArgument;
  EXPECT_EQ(ncclInvalidArgument, AlltoAllv());
  fake.commCountResult = ncclSuccess;
  fake.userRankResult = ncclInvalidArgument;
  EXPECT_EQ(ncclInvalidArgument, AlltoAllv());
  fake.userRankResult = ncclSuccess;
  fake.findWindowFailPtr = send_.data();
  EXPECT_EQ(ncclInternalError, AlltoAllv());
  fake.findWindowFailPtr = recv_.data();
  EXPECT_EQ(ncclInternalError, AlltoAllv());
  fake.findWindowFailPtr = nullptr;
  fake.regTypeResult = ncclInvalidUsage;
  EXPECT_EQ(ncclInvalidUsage, AlltoAllv());
  EXPECT_TRUE(fake.captureModes.empty());
  fake.regTypeResult = ncclSuccess;
  fake.captureResult = ncclRemoteError;
  EXPECT_EQ(ncclRemoteError, AlltoAllv());
  EXPECT_TRUE(fake.ceEligCalls.empty());
  EXPECT_TRUE(fake.p2ps.empty());
}

TEST_F(CollectivesAlltoAllvMicrotest, PeerToPeer_GroupStartFailureRestoresRecorderState) {
  fake.groupStartResult = ncclInvalidUsage;
  for (bool skipped : {false, true}) {
    ncclGroupDepth = 2;
    rccl::Recorder::instance().skip(skipped);
    g_recorderSkips.clear();
    EXPECT_EQ(ncclInvalidUsage, AlltoAllv());
    EXPECT_EQ(ncclGroupDepth, 2);
    EXPECT_EQ(rccl::Recorder::instance().isSkipped(), skipped);
    EXPECT_EQ((std::vector<bool>{true, skipped}), g_recorderSkips);
  }
  EXPECT_TRUE(fake.p2ps.empty());
  EXPECT_EQ(0, std::count(fake.trace.begin(), fake.trace.end(), "groupEnd"));
}

TEST_F(CollectivesAlltoAllvMicrotest, PeerToPeer_FailureClosesOnlyItsOwnGroup) {
  fake.groupEndResult = ncclRemoteError;
  for (int depth : {0, 2}) {
    for (bool skipped : {false, true}) {
      for (int failAt = 1; failAt <= 2 * kNRanks; ++failAt) {
        SCOPED_TRACE(depth);
        SCOPED_TRACE(skipped);
        SCOPED_TRACE(failAt);
        ncclGroupDepth = depth;
        ncclGroupError = ncclSuccess;
        fake.groupErrorAtEnd = ncclSuccess;
        rccl::Recorder::instance().skip(skipped);
        fake.p2ps.clear();
        g_recorderSkips.clear();
        fake.trace.clear();
        fake.p2pFailAt = failAt;
        EXPECT_EQ(ncclInternalError, AlltoAllv());
        EXPECT_EQ(static_cast<size_t>(failAt), fake.p2ps.size());
        EXPECT_EQ(ncclGroupDepth, depth);
        EXPECT_EQ(fake.groupErrorAtEnd, ncclInternalError);
        EXPECT_EQ(rccl::Recorder::instance().isSkipped(), skipped);
        EXPECT_EQ((std::vector<bool>{true, skipped}), g_recorderSkips);
        EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), "groupEnd"));
      }
    }
  }
}

TEST_F(CollectivesAlltoAllvMicrotest, PeerToPeer_PropagatesGroupEndStatusAndRestoresRecorder) {
  for (bool skipped : {false, true}) {
    for (ncclResult_t result : {ncclSuccess, ncclInProgress, ncclRemoteError}) {
      SCOPED_TRACE(result);
      fake.p2ps.clear();
      rccl::Recorder::instance().skip(skipped);
      g_recorderSkips.clear();
      fake.groupEndResult = result;
      EXPECT_EQ(result, AlltoAllv());
      EXPECT_EQ(2u * kNRanks, fake.p2ps.size());
      EXPECT_EQ(ncclGroupDepth, 0);
      EXPECT_EQ(rccl::Recorder::instance().isSkipped(), skipped);
      EXPECT_EQ((std::vector<bool>{true, skipped}), g_recorderSkips);
    }
  }
}

TEST_F(CollectivesAlltoAllvMicrotest, PeerToPeer_NestedCallsPreserveTheOuterGroup) {
  ncclGroupDepth = 2;
  rccl::Recorder::instance().skip(true);
  for (int call = 0; call < 2; ++call) {
    SCOPED_TRACE(call);
    fake.p2ps.clear();
    fake.trace.clear();
    EXPECT_EQ(ncclSuccess, AlltoAllv());
    EXPECT_EQ(ncclGroupDepth, 2);
    EXPECT_EQ(ncclGroupError, ncclSuccess);
    EXPECT_TRUE(rccl::Recorder::instance().isSkipped());
    EXPECT_EQ(2u * kNRanks, fake.p2ps.size());
    EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), "groupEnd"));
  }
}

TEST_F(CollectivesAlltoAllvMicrotest, NonblockingPeer_UsesPayloadP2pRegardlessOfLocalBlockingMode) {
  comm_->allRanksBlocking = false;
  for (bool hierarchical : {false, true}) {
    fake.ceElig = !hierarchical;
    fake.hierElig = hierarchical;
    for (int blocking : {0, 1}) {
      comm_->config.blocking = blocking;
      SCOPED_TRACE(testing::Message() << "blocking=" << blocking);
      for (ncclResult_t result : {ncclSuccess, ncclInProgress}) {
        SCOPED_TRACE(hierarchical);
        SCOPED_TRACE(result);
        fake.p2ps.clear();
        fake.groupEndResult = result;
        EXPECT_EQ(result, AlltoAllv());
        EXPECT_TRUE(fake.memAllocSizes.empty());
        EXPECT_TRUE(g_hipMemcpyAsyncArgs.empty());
        EXPECT_TRUE(fake.enqueued.empty());
        EXPECT_EQ(ncclGroupDepth, 0);
        ASSERT_EQ(2u * kNRanks, fake.p2ps.size());
        for (int peer = 0; peer < kNRanks; ++peer) {
          EXPECT_EQ(fake.p2ps[2 * peer].buff, send_.data() + sdispls_[peer]);
          EXPECT_EQ(fake.p2ps[2 * peer].count, sendcounts_[peer]);
          EXPECT_EQ(fake.p2ps[2 * peer].datatype, ncclFloat32);
          EXPECT_EQ(fake.p2ps[2 * peer + 1].buff, recv_.data() + rdispls_[peer]);
          EXPECT_EQ(fake.p2ps[2 * peer + 1].count, recvcounts_[peer]);
        }
      }
    }
  }
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_ExchangesTheSizeMatrixThenEnqueuesIt) {
  fake.ceElig = true;
  ScriptPeerBlocks();
  fake.enqueueResults = {ncclInProgress};
  EXPECT_EQ(ncclInProgress, AlltoAllv());
  const size_t nLocal = 4 * kNRanks;
  EXPECT_EQ((std::vector<size_t>{nLocal * sizeof(size_t), nLocal * kNRanks * sizeof(size_t)}), fake.memAllocSizes);
  EXPECT_EQ((std::vector<std::string>{"record", "findWindow", "findWindow", "setDevice 3", "memAlloc", "memAlloc",
                                      "setDevice 9", "memcpy", "groupStart", "groupEnd", "memcpy", "sync",
                                      "enqueue AlltoAllv"}),
            fake.trace);
  EXPECT_EQ(9, fake.currentDevice);

  ASSERT_EQ(2u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(comm_->localSizes, g_hipMemcpyAsyncArgs[0].dst);
  EXPECT_EQ(nLocal * sizeof(size_t), g_hipMemcpyAsyncArgs[0].bytes);
  EXPECT_EQ(hipMemcpyHostToDevice, g_hipMemcpyAsyncArgs[0].kind);
  EXPECT_EQ(stream_, g_hipMemcpyAsyncArgs[0].stream);
  const size_t* local = static_cast<const size_t*>(comm_->localSizes);
  EXPECT_EQ(LocalBlock(), std::vector<size_t>(local, local + nLocal));
  EXPECT_EQ(comm_->gatheredSizes, g_hipMemcpyAsyncArgs[1].src);
  EXPECT_EQ(nLocal * kNRanks * sizeof(size_t), g_hipMemcpyAsyncArgs[1].bytes);
  EXPECT_EQ(hipMemcpyDeviceToHost, g_hipMemcpyAsyncArgs[1].kind);

  ASSERT_EQ(2u * kNRanks, fake.p2ps.size());
  for (int r = 0; r < kNRanks; r++) {
    SCOPED_TRACE(r);
    EXPECT_TRUE(fake.p2ps[2 * r].send);
    EXPECT_EQ(comm_->localSizes, fake.p2ps[2 * r].buff);
    EXPECT_EQ(nLocal, fake.p2ps[2 * r].count);
    EXPECT_EQ(ncclUint64, fake.p2ps[2 * r].datatype);
    EXPECT_EQ(r, fake.p2ps[2 * r].peer);
    EXPECT_FALSE(fake.p2ps[2 * r + 1].send);
    EXPECT_EQ(static_cast<size_t*>(comm_->gatheredSizes) + r * nLocal, fake.p2ps[2 * r + 1].buff);
    EXPECT_EQ(nLocal, fake.p2ps[2 * r + 1].count);
    EXPECT_EQ(ncclUint64, fake.p2ps[2 * r + 1].datatype);
    EXPECT_EQ(r, fake.p2ps[2 * r + 1].peer);
  }

  ASSERT_EQ(1u, fake.enqueued.size());
  const ncclInfo& info = Info();
  EXPECT_EQ(ncclFuncAlltoAllv, info.coll);
  EXPECT_STREQ("AlltoAllv", info.opName);
  EXPECT_EQ(send_.data(), info.sendbuff);
  EXPECT_EQ(recv_.data(), info.recvbuff);
  EXPECT_EQ(0u, info.count);
  EXPECT_EQ(ncclFloat32, info.datatype);
  EXPECT_EQ(ALLTOALL_CHUNKSTEPS, info.chunkSteps);
  EXPECT_EQ(ALLTOALL_SLICESTEPS, info.sliceSteps);
  std::vector<size_t> expected;
  for (int r = 0; r < kNRanks; r++) expected.insert(expected.end(), fake.peerMeta[r].begin(), fake.peerMeta[r].end());
  EXPECT_EQ(expected, fake.enqueued[0].sizes);
  EXPECT_TRUE(g_recorderSkips.empty());
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_ReusesTheMetadataBuffers) {
  fake.hierElig = true;
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  void* local = comm_->localSizes;
  void* gathered = comm_->gatheredSizes;
  fake.trace.clear();
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  EXPECT_EQ(2u, fake.memAllocSizes.size());
  EXPECT_EQ(0, std::count(fake.trace.begin(), fake.trace.end(), "setDevice 3"));
  EXPECT_EQ(local, comm_->localSizes);
  EXPECT_EQ(gathered, comm_->gatheredSizes);
  EXPECT_EQ(2u, fake.enqueued.size());
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_FailedAllocationRestoresTheDevice) {
  fake.ceElig = true;
  fake.memAllocFailAt = 1;
  EXPECT_EQ(ncclSystemError, AlltoAllv());
  EXPECT_EQ(1u, fake.memAllocSizes.size());
  EXPECT_EQ(9, fake.currentDevice);
  EXPECT_EQ(nullptr, comm_->localSizes);

  fake.memAllocSizes.clear();
  fake.memAllocFailAt = 2;
  EXPECT_EQ(ncclSystemError, AlltoAllv());
  EXPECT_EQ(9, fake.currentDevice);
  EXPECT_NE(nullptr, comm_->localSizes);
  EXPECT_EQ(nullptr, comm_->gatheredSizes);
  EXPECT_TRUE(fake.p2ps.empty());

  fake.memAllocSizes.clear();
  fake.memAllocFailAt = 0;
  EXPECT_EQ(ncclSuccess, AlltoAllv());
  EXPECT_EQ(std::vector<size_t>{4 * kNRanks * kNRanks * sizeof(size_t)}, fake.memAllocSizes);
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_DeviceSwitchFailuresStopTheCall) {
  fake.ceElig = true;
  fake.getDeviceResult = hipErrorInvalidContext;
  EXPECT_EQ(ncclUnhandledCudaError, AlltoAllv());
  EXPECT_EQ(0, fake.setDeviceCalls);
  fake.getDeviceResult = hipSuccess;
  fake.setDeviceFailAt = 1;
  EXPECT_EQ(ncclUnhandledCudaError, AlltoAllv());
  EXPECT_TRUE(fake.memAllocSizes.empty());
  fake.setDeviceCalls = 0;
  fake.setDeviceFailAt = 2;
  EXPECT_EQ(ncclUnhandledCudaError, AlltoAllv());
  EXPECT_EQ(2u, fake.memAllocSizes.size());
  EXPECT_TRUE(fake.p2ps.empty());
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_FailedExchangePostClosesTheGroup) {
  fake.ceElig = true;
  fake.groupEndResult = ncclRemoteError;
  for (int failAt = 1; failAt <= 2 * kNRanks; ++failAt) {
    SCOPED_TRACE(failAt);
    ncclGroupDepth = 0;
    ncclGroupError = ncclSuccess;
    fake.p2ps.clear();
    fake.trace.clear();
    g_hipMemcpyAsyncArgs.clear();
    fake.p2pFailAt = failAt;
    EXPECT_EQ(ncclInternalError, AlltoAllv());
    EXPECT_EQ(static_cast<size_t>(failAt), fake.p2ps.size());
    EXPECT_EQ(1, std::count(fake.trace.begin(), fake.trace.end(), "groupEnd"));
    EXPECT_EQ(ncclGroupDepth, 0);
    EXPECT_EQ(fake.groupErrorAtEnd, ncclInternalError);
    ASSERT_EQ(g_hipMemcpyAsyncArgs.size(), 1u);
    EXPECT_EQ(g_hipMemcpyAsyncArgs[0].kind, hipMemcpyHostToDevice);
    EXPECT_TRUE(fake.enqueued.empty());
  }
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_InProgressStopsBeforeReadingMetadata) {
  fake.ceElig = true;
  fake.groupEndResult = ncclInProgress;
  EXPECT_EQ(ncclInProgress, AlltoAllv());
  ASSERT_EQ(g_hipMemcpyAsyncArgs.size(), 1u);
  EXPECT_EQ(g_hipMemcpyAsyncArgs[0].kind, hipMemcpyHostToDevice);
  EXPECT_EQ(0, std::count(fake.trace.begin(), fake.trace.end(), "sync"));
  EXPECT_TRUE(fake.enqueued.empty());
  EXPECT_EQ(ncclGroupDepth, 0);
}

TEST_F(CollectivesAlltoAllvMicrotest, Ce_ExchangeFailuresReturnTheFirstError) {
  fake.ceElig = true;
  fake.memcpyResults = {hipErrorInvalidValue};
  EXPECT_EQ(ncclUnhandledCudaError, AlltoAllv());
  EXPECT_TRUE(fake.p2ps.empty());

  fake.groupStartResult = ncclInvalidUsage;
  EXPECT_EQ(ncclInvalidUsage, AlltoAllv());
  fake.groupStartResult = ncclSuccess;
  fake.groupEndResult = ncclRemoteError;
  EXPECT_EQ(ncclRemoteError, AlltoAllv());
  fake.groupEndResult = ncclSuccess;
  g_hipMemcpyAsyncArgs.clear();
  fake.memcpyResults = {hipSuccess, hipErrorInvalidValue};
  EXPECT_EQ(ncclUnhandledCudaError, AlltoAllv());
  EXPECT_EQ(2u, g_hipMemcpyAsyncArgs.size());
  fake.syncResult = hipErrorLaunchFailure;
  EXPECT_EQ(ncclUnhandledCudaError, AlltoAllv());
  EXPECT_TRUE(fake.enqueued.empty());
}

// alltoallv_meta.h

TEST_F(CollectivesMicrotest, AlltoAllvMeta_BlocksAreRankMajorQuadruples) {
  constexpr int n = 3;
  std::vector<size_t> gathered(4 * n * n);
  for (size_t i = 0; i < gathered.size(); i++) gathered[i] = i;
  size_t* g = gathered.data();
  EXPECT_EQ(24u, ncclAlltoAllvMetaBlockOffset(2, n));
  EXPECT_EQ(g + 12, ncclAlltoAllvRankMetaBlock(g, 1, n));
  EXPECT_EQ(g + 12, ncclAlltoAllvSendSizes(g, 1, n));
  EXPECT_EQ(g + 15, ncclAlltoAllvSendDispls(g, 1, n));
  EXPECT_EQ(g + 18, ncclAlltoAllvRecvSizes(g, 1, n));
  EXPECT_EQ(g + 21, ncclAlltoAllvRecvDispls(g, 1, n));
  EXPECT_EQ(12u + 13u + 14u, ncclAlltoAllvTrafficBytes(g, 1, n));
}

TEST_F(CollectivesMicrotest, AlltoAllvMeta_PackLaysOutCountsThenDisplacements) {
  const size_t sc[2] = {1, 2}, sd[2] = {3, 4}, rc[2] = {5, 6}, rd[2] = {7, 8};
  std::vector<size_t> sizes(8);
  ncclAlltoAllvPackLocalSizes(sizes.data(), 2, sc, sd, rc, rd);
  EXPECT_EQ((std::vector<size_t>{1, 2, 3, 4, 5, 6, 7, 8}), sizes);
}

// Each send size from src to dst must equal dst's recv size from src.
TEST_F(CollectivesMicrotest, AlltoAllvMeta_ValidateMatchesSendsAgainstReceives) {
  constexpr int n = 3;
  std::vector<size_t> gathered(4 * n * n, 0);
  size_t* g = gathered.data();
  for (int src = 0; src < n; src++) {
    for (int dst = 0; dst < n; dst++) {
      ncclAlltoAllvSendSizes(g, src, n)[dst] = 10 * src + dst + 1;
      ncclAlltoAllvRecvSizes(g, dst, n)[src] = 10 * src + dst + 1;
    }
  }
  EXPECT_EQ(ncclSuccess, ncclAlltoAllvValidateSizeMatrix(g, n));
  ncclAlltoAllvSendDispls(g, 1, n)[2] = 99;  // displacements are not cross-checked
  EXPECT_EQ(ncclSuccess, ncclAlltoAllvValidateSizeMatrix(g, n));
  ncclAlltoAllvRecvSizes(g, 2, n)[1] += 1;
  EXPECT_EQ(ncclInvalidUsage, ncclAlltoAllvValidateSizeMatrix(g, n));
  ncclAlltoAllvRecvSizes(g, 2, n)[1] -= 1;
  ncclAlltoAllvSendSizes(g, 2, n)[2] = 0;
  EXPECT_EQ(ncclInvalidUsage, ncclAlltoAllvValidateSizeMatrix(g, n));
}

// include/collectives.h: ring address generators the net proxy walks for registered buffers.

struct RingSlot {
  int buf;  // 0 send buffer, 1 recv buffer
  ssize_t offset;
  size_t size;
  void* mhandle;
};

class CollectivesRingMicrotest : public ::testing::Test {
 protected:
  static constexpr int kN = 4;
  static constexpr size_t kGrid = 64;

  void SetUp() override {
    for (int r = 0; r < kN; r++) {
      send_[r].assign(kBuf, 0);
      recv_[r].assign(kBuf, 0);
    }
  }
  RingSlot Classify(int rank, uint8_t* addr, size_t size, void* mhandle) {
    uint8_t* send = send_[rank].data() + kGrid;
    uint8_t* recv = recv_[rank].data() + kGrid;
    if (addr >= recv_[rank].data() && addr < recv_[rank].data() + kBuf) return {1, addr - recv, size, mhandle};
    EXPECT_TRUE(addr >= send_[rank].data() && addr < send_[rank].data() + kBuf) << "address outside both buffers";
    return {0, addr - send, size, mhandle};
  }
  RingSlot Send(RingAlgorithm& algo, int rank, int step) {
    uint8_t* addr = nullptr;
    size_t size = 1234;
    void* mh = nullptr;
    algo.getNextSendAddr(step, &addr, &size, &mh);
    return Classify(rank, addr, size, mh);
  }
  RingSlot Recv(RingAlgorithm& algo, int rank, int step) {
    uint8_t* addr = nullptr;
    size_t size = 1234;
    void* mh = nullptr;
    algo.getNextRecvAddr(step, &addr, &size, &mh);
    uint8_t* again = nullptr;
    algo.getNextRecvAddr(step, &again, nullptr, &mh);  // the proxy also asks without a size
    EXPECT_EQ(addr, again);
    return Classify(rank, addr, size, mh);
  }

  static constexpr size_t kBuf = 16384;
  std::vector<uint8_t> send_[kN];
  std::vector<uint8_t> recv_[kN];
  int sendMh_ = 0, recvMh_ = 0, srecvMh_ = 0;
};

// AllReduce: 4 ranks, 512-byte chunks in 2 slices, 2 full loops plus a 300-byte tail.
class CollectivesRingArMicrotest : public CollectivesRingMicrotest {
 protected:
  static constexpr int kChunkSteps = 4, kSliceSteps = 2;
  static constexpr size_t kChunk = 512, kSlice = 256, kLoop = kN * kChunk, kChannel = 2 * kLoop + 300;
  static constexpr int kStepsPerLoop = 2 * (kN - 1) * kChunkSteps;

  std::unique_ptr<RingARAlgorithm> Make(int rank) {
    return std::make_unique<RingARAlgorithm>(send_[rank].data(), recv_[rank].data(), kN, rank, kChunkSteps,
                                             kSliceSteps, kChunk, kSlice, kGrid, kChannel, sizeof(float), &sendMh_,
                                             &recvMh_, &srecvMh_);
  }
};

TEST_F(CollectivesRingArMicrotest, EverySendLandsWhereTheNextRankReceives) {
  for (int rank = 0; rank < kN; rank++) {
    auto sender = Make(rank);
    auto receiver = Make((rank + 1) % kN);
    for (int step = 0; step < 3 * kStepsPerLoop; step++) {
      SCOPED_TRACE("rank " + std::to_string(rank) + " step " + std::to_string(step));
      RingSlot s = Send(*sender, rank, step);
      RingSlot r = Recv(*receiver, (rank + 1) % kN, step);
      EXPECT_EQ(1, r.buf);
      EXPECT_EQ(&recvMh_, r.mhandle);
      EXPECT_EQ(s.offset, r.offset);
      EXPECT_EQ(s.size, r.size);
    }
  }
}

// Reduce-scatter then allgather: stage k sends chunk (ring index - 1 - k), the first from the user's input.
TEST_F(CollectivesRingArMicrotest, StagesWalkTheChunksBackwardsAroundTheRing) {
  const int rank = 2;
  auto algo = Make(rank);
  for (int loop = 0; loop < 2; loop++) {
    for (int stage = 0; stage < 2 * (kN - 1); stage++) {
      SCOPED_TRACE("loop " + std::to_string(loop) + " stage " + std::to_string(stage));
      const int step = loop * kStepsPerLoop + stage * kChunkSteps;
      const size_t chunk = (rank - 1 - stage + 2 * kN) % kN;
      RingSlot first = Send(*algo, rank, step);
      RingSlot second = Send(*algo, rank, step + kSliceSteps);
      EXPECT_EQ(stage == 0 ? 0 : 1, first.buf);
      EXPECT_EQ(stage == 0 ? static_cast<void*>(&sendMh_) : &srecvMh_, first.mhandle);
      EXPECT_EQ(static_cast<ssize_t>(loop * kLoop + chunk * kChunk), first.offset);
      EXPECT_EQ(first.offset + static_cast<ssize_t>(kSlice), second.offset);
      EXPECT_EQ(kSlice, first.size);
      EXPECT_EQ(kSlice, second.size);
      EXPECT_EQ(Send(*algo, rank, step + 1).offset, first.offset);  // steps within a slice share it
    }
  }
}

// The 300-byte tail splits into 16-byte-aligned chunks of 80 bytes; slices past a chunk's end are empty.
TEST_F(CollectivesRingArMicrotest, TailLoopSplitsTheRemainderAcrossRanks) {
  const int rank = 1;
  auto algo = Make(rank);
  size_t total = 0;
  for (int stage = 0; stage < kN; stage++) {
    SCOPED_TRACE(stage);
    const int step = 2 * kStepsPerLoop + stage * kChunkSteps;
    const size_t chunk = (rank - 1 - stage + 2 * kN) % kN;
    const size_t chunkBytes = std::min<size_t>(80, 300 - chunk * 80);
    RingSlot first = Send(*algo, rank, step);
    RingSlot second = Send(*algo, rank, step + kSliceSteps);
    EXPECT_EQ(static_cast<ssize_t>(2 * kLoop + chunk * 80), first.offset);
    EXPECT_EQ(chunkBytes, first.size + second.size);
    if (chunkBytes <= 64) {
      EXPECT_EQ(0, second.buf);  // nothing left: the base pointer and the send handle
      EXPECT_EQ(0, second.offset);
      EXPECT_EQ(&sendMh_, second.mhandle);
      EXPECT_EQ(0u, second.size);
    }
    total += first.size + second.size;
  }
  EXPECT_EQ(300u, total);
  uint8_t* addr = nullptr;
  size_t size = 1;
  void* mh = nullptr;
  algo->getNextRecvAddr(2 * kStepsPerLoop + kSliceSteps, &addr, &size, &mh);  // chunk 3's second slice
  EXPECT_EQ(recv_[rank].data() + kGrid, addr);  // a receive past its chunk's end also sits at the base
  EXPECT_EQ(0u, size);
}

// AllGather: ring order 0 -> 2 -> 1 -> 3, 256-byte loops in 2 slices, 1 KiB per-rank blocks.
class CollectivesRingAgMicrotest : public CollectivesRingMicrotest {
 protected:
  static constexpr int kChunkSteps = 2, kSliceSteps = 1;
  static constexpr size_t kChunk = 256, kSlice = 128, kChannel = 600, kBlock = 1024;
  static constexpr int kStepsPerLoop = (kN - 1) * kChunkSteps;

  std::unique_ptr<RingAGAlgorithm> Make(int pos) {
    for (int i = 0; i < kN; i++) ringRanks_[pos][i] = kRing[(pos + i) % kN];
    const int rank = kRing[pos];
    return std::make_unique<RingAGAlgorithm>(send_[rank].data(), recv_[rank].data(), kN, ringRanks_[pos],
                                             kChunkSteps, kSliceSteps, kChunk, kSlice, kGrid, kChannel,
                                             sizeof(float), kBlock, &sendMh_, &recvMh_, &srecvMh_);
  }
  // Which rank's block, and where inside it, a send or receive touches.
  std::pair<int, ssize_t> Block(const RingSlot& slot, int self) {
    if (slot.buf == 0) return {self, slot.offset};
    return {static_cast<int>(slot.offset / kBlock), slot.offset % kBlock};
  }

  static constexpr int kRing[kN] = {0, 2, 1, 3};
  int ringRanks_[kN][kN] = {};
};

TEST_F(CollectivesRingAgMicrotest, EverySendLandsWhereTheNextRankReceives) {
  for (int pos = 0; pos < kN; pos++) {
    const int self = kRing[pos], next = kRing[(pos + 1) % kN];
    auto sender = Make(pos);
    auto receiver = Make((pos + 1) % kN);
    for (int step = 0; step < 3 * kStepsPerLoop; step++) {
      SCOPED_TRACE("rank " + std::to_string(self) + " step " + std::to_string(step));
      RingSlot s = Send(*sender, self, step);
      RingSlot r = Recv(*receiver, next, step);
      EXPECT_EQ(1, r.buf);
      EXPECT_EQ(&recvMh_, r.mhandle);
      EXPECT_EQ(Block(s, self), Block(r, next));
      EXPECT_GE(r.size, s.size);  // receives post the full slice
    }
  }
}

TEST_F(CollectivesRingAgMicrotest, StageZeroSendsTheOwnInputThenForwardsPeerBlocks) {
  const int pos = 1, self = kRing[pos];
  auto algo = Make(pos);
  std::set<int> forwarded;
  for (int stage = 0; stage < kN - 1; stage++) {
    RingSlot s = Send(*algo, self, stage * kChunkSteps);
    EXPECT_EQ(stage == 0 ? 0 : 1, s.buf) << stage;
    EXPECT_EQ(stage == 0 ? static_cast<void*>(&sendMh_) : &srecvMh_, s.mhandle) << stage;
    forwarded.insert(Block(s, self).first);
  }
  EXPECT_EQ((std::set<int>{self, kRing[0], kRing[3]}), forwarded);  // everything but the next rank's block
}

TEST_F(CollectivesRingAgMicrotest, TailLoopSendsOnlyTheRemainder) {
  auto algo = Make(0);
  size_t perLoop[3] = {};
  for (int step = 0; step < 3 * kStepsPerLoop; step += kStepsPerLoop) {
    for (int slice = 0; slice < kChunkSteps; slice++) {
      perLoop[step / kStepsPerLoop] += Send(*algo, kRing[0], step + slice).size;
    }
  }
  EXPECT_EQ(kChunk, perLoop[0]);
  EXPECT_EQ(kChunk, perLoop[1]);
  EXPECT_EQ(kChannel - 2 * kChunk, perLoop[2]);
  RingSlot past = Send(*algo, kRing[0], 3 * kStepsPerLoop);
  EXPECT_EQ(0u, past.size);
  // Receives post a full slice, clipped only by the channel end.
  EXPECT_EQ(kSlice, Recv(*algo, kRing[0], 0).size);
  EXPECT_EQ(88u, Recv(*algo, kRing[0], 2 * kStepsPerLoop).size);
  EXPECT_EQ(24u, Recv(*algo, kRing[0], 2 * kStepsPerLoop + 1).size);
}

// Broadcast: 128-byte loops in two 64-byte slices over a 300-byte channel.
class CollectivesRingBcMicrotest : public CollectivesRingMicrotest {
 protected:
  std::unique_ptr<RingBCAlgorithm> Make(int rank, int root, size_t channelSize = 300) {
    return std::make_unique<RingBCAlgorithm>(send_[rank].data(), recv_[rank].data(), rank, root, kN, ringRanks_, 4, 2,
                                             128, 64, kGrid, channelSize, &sendMh_, &recvMh_, &srecvMh_);
  }
  int ringRanks_[kN] = {0, 1, 2, 3};
};

TEST_F(CollectivesRingBcMicrotest, RootSendsItsInputOthersForwardTheirOutput) {
  const std::vector<std::pair<ssize_t, size_t>> expected = {{0, 64},   {0, 64},   {64, 64},  {64, 64},
                                                            {128, 64}, {128, 64}, {192, 64}, {192, 64},
                                                            {256, 44}, {256, 44}, {0, 0},    {0, 0}};
  auto root = Make(2, 2);
  auto other = Make(3, 2);
  for (int step = 0; step < 12; step++) {
    SCOPED_TRACE(step);
    const bool past = step >= 10;
    RingSlot rs = Send(*root, 2, step);
    EXPECT_EQ(0, rs.buf);
    EXPECT_EQ(&sendMh_, rs.mhandle);
    EXPECT_EQ(expected[step].first, rs.offset);
    EXPECT_EQ(expected[step].second, rs.size);
    RingSlot os = Send(*other, 3, step);
    EXPECT_EQ(past ? 0 : 1, os.buf);
    EXPECT_EQ(past ? static_cast<void*>(&sendMh_) : &srecvMh_, os.mhandle);
    EXPECT_EQ(expected[step].first, os.offset);
    EXPECT_EQ(expected[step].second, os.size);
    RingSlot r = Recv(*other, 3, step);
    EXPECT_EQ(1, r.buf);
    EXPECT_EQ(&recvMh_, r.mhandle);
    EXPECT_EQ(expected[step].first, r.offset);
    EXPECT_EQ(expected[step].second, r.size);
  }
}

// A slice starting exactly at the channel end is empty and sits at the buffer base.
TEST_F(CollectivesRingBcMicrotest, SliceAtTheChannelEndIsEmpty) {
  auto other = Make(3, 2, 256);
  RingSlot s = Send(*other, 3, 8);
  EXPECT_EQ(0, s.buf);
  EXPECT_EQ(0, s.offset);
  EXPECT_EQ(0u, s.size);
  RingSlot r = Recv(*other, 3, 8);
  EXPECT_EQ(0, r.offset);
  EXPECT_EQ(0u, r.size);
}

TEST_F(CollectivesRingBcMicrotest, RefCountTracksTheProxyCopies) {
  std::unique_ptr<RingAlgorithm> algo = Make(0, 0);
  EXPECT_EQ(1, algo->incRefCount());
  EXPECT_EQ(2, algo->incRefCount());
  EXPECT_EQ(1, algo->decRefCount());
  EXPECT_EQ(0, algo->decRefCount());
}

// include/collectives.h: PAT step generators. The proxy counts each rank's posts per dimension
// (proxy.cc ncclPatternPatUp/PatDown), so every post must be met by the peer on that dimension.

struct PatPosts {
  std::vector<int> send;  // per dimension
  std::vector<int> recv;
  std::vector<ncclPatStep> ops;
};

template <typename Algo>
PatPosts RunPat(Algo& algo, int nranks) {
  PatPosts posts;
  posts.send.assign(log2Up(nranks) + 1, 0);
  posts.recv.assign(log2Up(nranks) + 1, 0);
  ncclPatStep ps{};
  for (int i = 0; i < 1 << 20; i++) {
    algo.getNextOp(&ps);
    EXPECT_NE(0, ps.flags & PatUsed);
    posts.ops.push_back(ps);
    if (!(ps.flags & PatSkipped)) {
      if (ps.recvDim != -1 && ps.postRecv) posts.recv.at(ps.recvDim)++;
      if (ps.sendDim != -1 && ps.postSend) posts.send.at(ps.sendDim)++;
    }
    if (ps.last == 2) return posts;
  }
  ADD_FAILURE() << "PAT schedule did not finish";
  return posts;
}

struct PatShape {
  int stepSize;
  int maxParallelFactor;
  size_t size;
  int chunkCount;
};

const std::vector<PatShape> kPatShapes = {
    {1024, 2, 64, 1024},     // one chunk, aggregated steps
    {4096, 4, 16, 4096},     // deep aggregation
    {256, 2, 1000, 256},     // several chunks, no aggregation
    {512, 1, 96, 32},        // several small chunks
    {65536, 8, 8, 65536},
};

template <typename T>
void ExpectPatPostsMatch(bool reduceScatter, int sharedConns) {
  for (int nranks : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17}) {
    for (const PatShape& shape : kPatShapes) {
      SCOPED_TRACE("nranks " + std::to_string(nranks) + " size " + std::to_string(shape.size) + " step " +
                   std::to_string(shape.stepSize));
      std::vector<PatPosts> posts;
      for (int rank = 0; rank < nranks; rank++) {
        if (reduceScatter) {
          PatRSAlgorithm<T> algo(shape.stepSize, NCCL_STEPS, shape.maxParallelFactor, 0, shape.size, shape.size,
                                 shape.chunkCount, rank, nranks);
          posts.push_back(RunPat(algo, nranks));
        } else {
          PatAGAlgorithm<T> algo(shape.stepSize, NCCL_STEPS, shape.maxParallelFactor, 0, shape.size, shape.size,
                                 shape.chunkCount, rank, nranks, sharedConns);
          posts.push_back(RunPat(algo, nranks));
        }
      }
      // ReduceScatter and shared-connection AllGather send up the ring of powers of two; plain AllGather down.
      const bool up = reduceScatter || sharedConns;
      for (int rank = 0; rank < nranks; rank++) {
        for (int dim = 0; (1 << dim) < nranks; dim++) {
          const int peer = up ? (rank + (1 << dim)) % nranks : (rank - (1 << dim) + nranks) % nranks;
          EXPECT_EQ(posts[rank].send[dim], posts[peer].recv[dim]) << "rank " << rank << " dim " << dim;
        }
        EXPECT_EQ(0, posts[rank].send[log2Up(nranks)]);
        EXPECT_EQ(0, posts[rank].recv[log2Up(nranks)]);
      }
    }
  }
}

TEST(CollectivesPatMicrotest, ReduceScatterPostsMatchAcrossPeers) { ExpectPatPostsMatch<char>(true, 0); }
TEST(CollectivesPatMicrotest, ReduceScatterPostsMatchForWideTypes) { ExpectPatPostsMatch<double>(true, 0); }
TEST(CollectivesPatMicrotest, AllGatherPostsMatchAcrossPeers) { ExpectPatPostsMatch<char>(false, 0); }
TEST(CollectivesPatMicrotest, SharedConnAllGatherPostsMatchAcrossPeers) { ExpectPatPostsMatch<float>(false, 1); }

TEST(CollectivesPatMicrotest, ReduceScatterTwoRanksSendsThePeerBlockThenReceivesItsOwn) {
  PatRSAlgorithm<char> algo(1024, NCCL_STEPS, 2, 0, 64, 64, 1024, 1, 2);
  EXPECT_EQ(1, algo.getParallelFactor());
  PatPosts posts = RunPat(algo, 2);
  ASSERT_EQ(2u, posts.ops.size());
  const ncclPatStep& send = posts.ops[0];
  EXPECT_EQ(0, send.sendDim);
  EXPECT_EQ(-1, send.recvDim);
  EXPECT_EQ(0u, send.inpIx);  // rank 0's block
  EXPECT_EQ(1, send.postSend);
  EXPECT_EQ(0, send.postRecv);
  EXPECT_EQ(64, send.nelem);
  EXPECT_EQ(0, send.last);
  EXPECT_EQ(PatUsed, send.flags);
  const ncclPatStep& recv = posts.ops[1];
  EXPECT_EQ(-1, recv.sendDim);
  EXPECT_EQ(0, recv.recvDim);
  EXPECT_EQ(64u, recv.inpIx);  // its own block
  EXPECT_EQ(1, recv.postRecv);
  EXPECT_EQ(0, recv.postSend);
  EXPECT_EQ(2, recv.last);
}

TEST(CollectivesPatMicrotest, AllGatherTwoRanksSendsItsBlockThenReceivesThePeers) {
  for (int shared : {0, 1}) {
    PatAGAlgorithm<char> algo(1024, NCCL_STEPS, 2, 0, 64, 64, 1024, 1, 2, shared);
    PatPosts posts = RunPat(algo, 2);
    ASSERT_EQ(2u, posts.ops.size()) << shared;
    EXPECT_EQ(0, posts.ops[0].sendDim);
    EXPECT_EQ(-1, posts.ops[0].recvDim);
    EXPECT_EQ(64u, posts.ops[0].outIx);
    EXPECT_EQ(1, posts.ops[0].postSend);
    EXPECT_EQ(-1, posts.ops[1].sendDim);
    EXPECT_EQ(0, posts.ops[1].recvDim);
    EXPECT_EQ(0u, posts.ops[1].outIx);
    EXPECT_EQ(1, posts.ops[1].postRecv);
    EXPECT_EQ(2, posts.ops[1].last);
  }
}

// Every rank ends each chunk by receiving its own fully reduced block.
TEST(CollectivesPatMicrotest, ReduceScatterReceivesEachOwnChunkOnceLast) {
  for (int nranks : {3, 4, 8, 13}) {
    for (int rank = 0; rank < nranks; rank++) {
      PatRSAlgorithm<char> algo(256, NCCL_STEPS, 2, 0, 1000, 1000, 256, rank, nranks);
      PatPosts posts = RunPat(algo, nranks);
      std::vector<size_t> own;
      for (const ncclPatStep& ps : posts.ops) {
        if (!(ps.flags & PatSkipped) && ps.sendDim == -1 && ps.recvDim == 0 && ps.postRecv) own.push_back(ps.inpIx);
      }
      EXPECT_EQ((std::vector<size_t>{rank * 1000u, rank * 1000u + 256, rank * 1000u + 512, rank * 1000u + 768}), own)
          << nranks << "/" << rank;
      EXPECT_EQ(2, posts.ops.back().last);
    }
  }
}

// Shared connections run the same schedule on mirrored peers, so each block index reflects through the rank.
TEST(CollectivesPatMicrotest, SharedConnAllGatherMirrorsTheBlockOrder) {
  for (int nranks : {3, 4, 5, 8, 12}) {
    for (const PatShape& shape : kPatShapes) {
      for (int rank = 0; rank < nranks; rank++) {
        SCOPED_TRACE(std::to_string(nranks) + "/" + std::to_string(rank) + " size " + std::to_string(shape.size));
        PatAGAlgorithm<char> plainAlgo(shape.stepSize, NCCL_STEPS, shape.maxParallelFactor, 0, shape.size,
                                       shape.size, shape.chunkCount, rank, nranks, 0);
        PatAGAlgorithm<char> sharedAlgo(shape.stepSize, NCCL_STEPS, shape.maxParallelFactor, 0, shape.size,
                                        shape.size, shape.chunkCount, rank, nranks, 1);
        PatPosts plain = RunPat(plainAlgo, nranks);
        PatPosts shared = RunPat(sharedAlgo, nranks);
        ASSERT_EQ(plain.ops.size(), shared.ops.size());
        for (size_t i = 0; i < plain.ops.size(); i++) {
          const ncclPatStep& a = plain.ops[i];
          const ncclPatStep& b = shared.ops[i];
          ASSERT_EQ(a.flags, b.flags) << i;
          EXPECT_EQ(a.sendDim, b.sendDim) << i;
          EXPECT_EQ(a.recvDim, b.recvDim) << i;
          if (a.flags & PatSkipped) continue;
          const size_t blockA = a.outIx / shape.size, blockB = b.outIx / shape.size;
          EXPECT_EQ(a.outIx % shape.size, b.outIx % shape.size) << i;
          EXPECT_EQ((2 * rank - static_cast<int>(blockA) + 2 * nranks) % nranks, static_cast<int>(blockB)) << i;
        }
      }
    }
  }
}

// The final reduce reads the slot where the left neighbour wrote that block's last dim-0 partial.
TEST(CollectivesPatMicrotest, ReduceScatterFinalReadMatchesTheLastPartialWritten) {
  for (int nranks : {3, 4, 5, 8, 16}) {
    for (const PatShape& shape : kPatShapes) {
      SCOPED_TRACE(std::to_string(nranks) + " size " + std::to_string(shape.size));
      std::vector<PatPosts> posts;
      for (int rank = 0; rank < nranks; rank++) {
        PatRSAlgorithm<char> algo(shape.stepSize, NCCL_STEPS, shape.maxParallelFactor, 0, shape.size, shape.size,
                                  shape.chunkCount, rank, nranks);
        posts.push_back(RunPat(algo, nranks));
      }
      for (int rank = 0; rank < nranks; rank++) {
        const PatPosts& left = posts[(rank - 1 + nranks) % nranks];
        for (const ncclPatStep& fin : posts[rank].ops) {
          if ((fin.flags & PatSkipped) || fin.sendDim != -1 || fin.recvDim != 0) continue;
          int lastSlot = -2;
          for (const ncclPatStep& ps : left.ops) {
            if (!(ps.flags & PatSkipped) && ps.sendDim == 0 && ps.inpIx == fin.inpIx) lastSlot = ps.sendOffset;
          }
          EXPECT_EQ(lastSlot, fin.recvOffset) << "rank " << rank << " inpIx " << fin.inpIx;
        }
      }
    }
  }
}

TEST(CollectivesPatMicrotest, ParallelFactorIsCappedByThePostFrequency) {
  PatRSAlgorithm<char> rs(4096, NCCL_STEPS, 8, 0, 16, 16, 4096, 0, 16);
  EXPECT_EQ(8, rs.getParallelFactor());
  PatRSAlgorithm<char> rsSmall(4096, NCCL_STEPS, 8, 0, 4096, 4096, 4096, 0, 16);
  EXPECT_EQ(1, rsSmall.getParallelFactor());
  PatAGAlgorithm<char> ag(4096, NCCL_STEPS, 8, 0, 16, 16, 4096, 0, 16, 0);
  EXPECT_EQ(8, ag.getParallelFactor());
  PatAGAlgorithm<char> agSmall(4096, NCCL_STEPS, 8, 0, 4096, 4096, 4096, 0, 16, 0);
  EXPECT_EQ(1, agSmall.getParallelFactor());
}

// Consecutive ops rotate through the parallel workers' slots in the shared NVLS buffer.
TEST(CollectivesPatMicrotest, NvlsOffsetRotatesThroughTheParallelSlots) {
  PatRSAlgorithm<char> rs(4096, NCCL_STEPS, 4, 0, 16, 16, 4096, 0, 16);
  PatAGAlgorithm<char> ag(4096, NCCL_STEPS, 4, 0, 16, 16, 4096, 0, 16, 0);
  ASSERT_EQ(4, rs.getParallelFactor());
  ASSERT_EQ(4, ag.getParallelFactor());
  ncclPatStep a{}, b{};
  for (int i = 0; i < 9; i++) {
    rs.getNextOp(&a);
    ag.getNextOp(&b);
    EXPECT_EQ((i % 4) * 16, a.nvlsOffset) << i;
    EXPECT_EQ((i % 4) * 16, b.nvlsOffset) << i;
  }
}

}  // namespace
