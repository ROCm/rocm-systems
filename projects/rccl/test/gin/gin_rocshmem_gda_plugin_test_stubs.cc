/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Test doubles for gin_plugin_rocshmem_gda.cc (bootstrap, rocSHMEM GIN QP factory, debug,
// and a HIP allocation ledger).

#include "gin_rocshmem_gda_plugin_test_stubs.h"

#include "gin/gin_rocshmem_gda_factory.h"

#include "bootstrap.h"
#include "debug.h"
#include "param.h"
#include "common_cast.h"  // ncclIbDev / IbCastDevs / MAX_IB_DEVS / MAXNAMESIZE
#include "capability_cast.h"  // IbCastCapProbeDevices
#include <cstdlib>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <set>

namespace GinRocshmemGdaPluginStubs {

struct State {
  int probeResult = 1;
  int bootstrapNranks = 1;
  int bootstrapRank = 0;
  bool createQpsFail = false;
  bool regMrFail = false;
  int nicAtomicSupported = 1;
  bool peersWantWriteOnly = false;
  int capProbeCalls = 0;
  std::vector<RegMrCall> regMrCalls;
  std::set<void*> liveMrs;
  int destroyQpsCalls = 0;
  std::set<const void*> liveHipAllocs;
};

static State g;
static char g_qpSetToken;
static char g_gpuQpsToken;

void Reset() {
  for (void* mr : g.liveMrs) delete static_cast<RegMrCall*>(mr);
  g = State{};
}

void SetProbeResult(int result) { g.probeResult = result; }
void SetBootstrapLayout(int nranks, int rank) {
  g.bootstrapNranks = nranks;
  g.bootstrapRank = rank;
}
void SetCreateQpsFail(bool fail) { g.createQpsFail = fail; }
void SetRegMrFail(bool fail) { g.regMrFail = fail; }
void SetNicAtomicSupported(int supported) { g.nicAtomicSupported = supported; }
void SetPeersWantWriteOnly(bool want) { g.peersWantWriteOnly = want; }

uint32_t PeerRkey(int pe) { return 0x5100u + static_cast<uint32_t>(pe); }
uintptr_t PeerAddr(int pe) { return 0x7f0000000000ULL + static_cast<uintptr_t>(pe) * 0x10000000ULL; }
void** FakeGpuQps() { return reinterpret_cast<void**>(&g_gpuQpsToken); }

const std::vector<RegMrCall>& GetRegMrCalls() { return g.regMrCalls; }
int GetLiveMrCount() { return static_cast<int>(g.liveMrs.size()); }
int GetDestroyQpsCalls() { return g.destroyQpsCalls; }
int GetCapProbeCalls() { return g.capProbeCalls; }
bool IsLiveHipAllocation(const void* ptr) { return g.liveHipAllocs.count(ptr) == 1; }
int GetLiveHipAllocationCount() { return static_cast<int>(g.liveHipAllocs.size()); }

static int regMr(void* addr, size_t size, int atomic, void** out_mr, uint32_t* out_lkey, uint32_t* out_rkey) {
  if (g.regMrFail) return -1;
  const uint32_t key = 0xA000u + static_cast<uint32_t>(g.regMrCalls.size());
  auto* mr = new RegMrCall{addr, size, atomic, key};
  g.regMrCalls.push_back(*mr);
  g.liveMrs.insert(mr);
  *out_mr = mr;
  *out_lkey = key;
  *out_rkey = key;
  return 0;
}

}  // namespace GinRocshmemGdaPluginStubs

namespace Stubs = GinRocshmemGdaPluginStubs;

uint32_t ncclDebugLevelMask = (1u << NCCL_LOG_ERROR) | (1u << NCCL_LOG_VERSION);
uint64_t ncclDebugMask = NCCL_INIT;
thread_local int ncclDebugNoWarn = 0;

// Defined in rocmwrap.cc in the real build; referenced by common/EnvVars.cpp's
// GPU probe. This binary never needs cuMem, so report it unsupported.
int ncclCuMemRuntimeSupported() { return 0; }

void ncclDebugLog(ncclDebugLogLevel level, unsigned long flags, const char* filefunc, int line,
                  const char* fmt, ...) {
  (void)level;
  (void)flags;
  (void)filefunc;
  (void)line;
  (void)fmt;
}

// Real definitions live in transport/net_ib/, which this target does not link.
// -1 is the NCCL_PARAM default and leaves the plugin on its comm->config rung.
int64_t ncclParamGinIbTc() { return -1; }
// NCCL_IB_TC is an ncclParam<int32_t> object (net_ib/connect.cc), left at NCCL_PARAM_VAL_AUTO (-1). The param
// runtime (src/param/) is not linked either: no env plugin, nothing registered, every read yields the default.
DEFINE_NCCL_PARAM(ncclParamIbTc, int32_t, NCCL_IB_TC, NCCL_PARAM_VAL_AUTO, NCCL_PARAM_FLAG_NONE, NCCL_PARAM_DEFAULT,
                  "stub");
ncclResult_t ncclParamRegistry::add(std::string /*key*/, ncclParamInfo_t /*info*/, ncclParamInterface* /*param*/) {
  return ncclSuccess;
}
extern "C" const char* ncclParamEnvPluginGet(const char* /*key*/, bool /*envInit*/) { return nullptr; }
extern "C" bool ncclParamIsCacheDisabled(const char* /*key*/) { return false; }

// Behind RCCL_PARAM (RCCL_GIN_GDA_WRITE_ONLY). Never caches, so each test's ScopedEnv takes effect.
int64_t ncclLoadParam(char const* env, int64_t deftVal, int64_t, int64_t*, int8_t* noCache) {
  const char* value = env == nullptr ? nullptr : getenv(env);
  if (noCache) *noCache = 1;
  return value == nullptr || *value == '\0' ? deftVal : strtoll(value, nullptr, 0);
}

// IB-CAST device table + enumeration. Real definitions live in
// transport/net_ib_cast/, which this target does not link. The plugin's NIC
// enumeration intersects rocshmem_gin_list_devices() names with IbCastDevs[],
// so the stub seeds IbCastDevs[0..probeResult) with matching "nicN" names.
int IbCastNDevs = 0;
struct ncclIbDev IbCastDevs[MAX_IB_DEVS];

ncclResult_t IbCastInitDevices(ncclDebugLogger_t, ncclProfilerCallback_t) {
  IbCastNDevs = Stubs::g.probeResult;
  if (IbCastNDevs > MAX_IB_DEVS) IbCastNDevs = MAX_IB_DEVS;
  for (int i = 0; i < IbCastNDevs; i++) {
    snprintf(IbCastDevs[i].devName, MAXNAMESIZE, "nic%d", i);
    IbCastDevs[i].atomicSupported = -1;  // not probed yet, as init.cc seeds it
  }
  return ncclSuccess;
}

ncclResult_t IbCastFinalizeDevices(void) { return ncclSuccess; }

// capability.cc: probes each device not probed yet; the FETCH_ADD result comes from SetNicAtomicSupported.
ncclResult_t IbCastCapProbeDevices() {
  ++Stubs::g.capProbeCalls;
  for (int i = 0; i < IbCastNDevs; i++) {
    int8_t& atomic = IbCastDevs[i].atomicSupported;
    if (atomic < 0) atomic = static_cast<int8_t>(Stubs::g.nicAtomicSupported);
  }
  return ncclSuccess;
}

ncclResult_t IbCastGetPhysProperties(int dev, ncclNetProperties_t* props) {
  if (dev < 0 || dev >= IbCastNDevs) return ncclInvalidUsage;
  memset(props, 0, sizeof(*props));
  props->name = IbCastDevs[dev].devName;
  return ncclSuccess;
}

extern "C" hipError_t hipMalloc(void** ptr, size_t size) {
  using Fn = hipError_t (*)(void**, size_t);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipMalloc"));
  const hipError_t err = real(ptr, size);
  if (err == hipSuccess) Stubs::g.liveHipAllocs.insert(*ptr);
  return err;
}

extern "C" hipError_t hipExtMallocWithFlags(void** ptr, size_t sizeBytes, unsigned int flags) {
  using Fn = hipError_t (*)(void**, size_t, unsigned int);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipExtMallocWithFlags"));
  const hipError_t err = real(ptr, sizeBytes, flags);
  if (err == hipSuccess) Stubs::g.liveHipAllocs.insert(*ptr);
  return err;
}

extern "C" hipError_t hipFree(void* ptr) {
  using Fn = hipError_t (*)(void*);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipFree"));
  Stubs::g.liveHipAllocs.erase(ptr);
  return real(ptr);
}

ncclResult_t bootstrapAllGather(void* commState, void* allData, int size) {
  (void)commState;
  for (int pe = 0; pe < Stubs::g.bootstrapNranks; ++pe) {
    if (pe == Stubs::g.bootstrapRank) continue;
    if (size == static_cast<int>(sizeof(uint8_t))) {
      static_cast<uint8_t*>(allData)[pe] = Stubs::g.peersWantWriteOnly ? 1 : 0;  // createContext's write-only vote
    } else if (size == static_cast<int>(sizeof(uint32_t))) {
      static_cast<uint32_t*>(allData)[pe] = Stubs::PeerRkey(pe);
    } else if (size == static_cast<int>(sizeof(uintptr_t))) {
      static_cast<uintptr_t*>(allData)[pe] = Stubs::PeerAddr(pe);
    }
  }
  return ncclSuccess;
}

extern "C" int rocshmem_gin_probe_devices(void) { return Stubs::g.probeResult; }

extern "C" int rocshmem_gin_list_devices(char* names, int max_count, int name_stride) {
  // Report the probe count; synthesize distinct names ("nic0", "nic1", ...) so
  // the plugin's name->IB-CAST-index match finds the stubbed IbCastDevs entries.
  int n = Stubs::g.probeResult;
  if (names) {
    for (int i = 0; i < n && i < max_count; i++) {
      snprintf(names + (size_t)i * name_stride, name_stride, "nic%d", i);
    }
  }
  return n;
}

extern "C" int rocshmem_gin_create_qps(int nRanks, int myRank, int (*allgather)(void*, void*, size_t),
                                       void* allgather_ctx, int traffic_class, const char* preferred_nic_name,
                                       rocshmem_gin_qp_set_t* out_qp_set, void*** out_gpu_qps) {
  (void)allgather_ctx;
  (void)traffic_class;
  (void)preferred_nic_name;
  if (Stubs::g.createQpsFail || !allgather || nRanks < 1 || myRank < 0 || myRank >= nRanks) return -1;
  *out_qp_set = reinterpret_cast<rocshmem_gin_qp_set_t>(&Stubs::g_qpSetToken);
  *out_gpu_qps = Stubs::FakeGpuQps();
  return 0;
}

extern "C" void rocshmem_gin_destroy_qps(rocshmem_gin_qp_set_t qp_set) {
  (void)qp_set;
  ++Stubs::g.destroyQpsCalls;
}

extern "C" int rocshmem_gin_reg_mr(rocshmem_gin_qp_set_t qp_set, void* addr, size_t size, int atomic, void** out_mr,
                                   uint32_t* out_lkey, uint32_t* out_rkey) {
  (void)qp_set;
  return Stubs::regMr(addr, size, atomic, out_mr, out_lkey, out_rkey);
}

extern "C" int rocshmem_gin_reg_mr_vmm(rocshmem_gin_qp_set_t qp_set, void* addr, size_t size, int atomic,
                                       void** out_mr, uint32_t* out_lkey, uint32_t* out_rkey) {
  (void)qp_set;
  return Stubs::regMr(addr, size, atomic, out_mr, out_lkey, out_rkey);
}

extern "C" void rocshmem_gin_dereg_mr(void* mr) {
  if (Stubs::g.liveMrs.erase(mr) == 1) delete static_cast<Stubs::RegMrCall*>(mr);
}

extern "C" int rocshmem_gin_get_provider(rocshmem_gin_qp_set_t qp_set) { return qp_set ? 0 : -1; }

extern "C" void rocshmem_gin_init_constmem(int provider, int rank) {
  (void)provider;
  (void)rank;
}
