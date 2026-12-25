/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/misc/rocmwrap.cc. Non-HIP calls are seamed inside rocmwrap.cc only
// (see the #defines before ROCMWRAP_CC_PATH). On ROCm 7.1/7.2 the cuMem tests pin the
// out-of-window arms of ncclCuMemEnable/ncclCuMemHostEnable.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "StickyHipLastError.h"
#include "fakes/hip_fakes.h"

#include "nccl.h"
#include "debug.h"
#include "rocmwrap.h"
#include "archinfo.h"
#include "kernel_config.h"
#include "hsa/hsa.h"
#include "bootstrap.h"

// --- Logging and params: this binary links no shared nccl fakes.
uint32_t ncclDebugLevelMask = NCCL_DEBUG_LEVEL_MASK_UNINITIALIZED;  // log everything
uint64_t ncclDebugMask = ~uint64_t(0);

namespace {
struct LoggedMessage {
  ncclDebugLogLevel level;
  std::string text;
};
std::vector<LoggedMessage> g_logged;
std::map<std::string, int64_t> g_params;
}  // namespace

void ncclDebugLog(ncclDebugLogLevel level, unsigned long /*flags*/, const char* /*filefunc*/, int /*line*/,
                  const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  g_logged.push_back({level, buf});
}

std::function<int64_t(const char*, int64_t)> g_loadParam = [](const char* env, int64_t deftVal) {
  auto it = g_params.find(env);
  return it == g_params.end() ? deftVal : it->second;
};

#include "fakes/param_redirect.h"

// --- HSA: the four ROCr entry points rocmwrap.cc calls.
namespace {
std::function<hsa_status_t(hsa_system_info_t, void*)> g_hsaSystemGetInfo;
int g_hsaInitCalls = 0;
hsa_status_t g_hsaInitResult = HSA_STATUS_SUCCESS;
int g_hsaShutDownCalls = 0;
}  // namespace

extern "C" hsa_status_t hsa_system_get_info(hsa_system_info_t attribute, void* value) {
  return g_hsaSystemGetInfo(attribute, value);
}
extern "C" hsa_status_t hsa_init() {
  ++g_hsaInitCalls;
  return g_hsaInitResult;
}
extern "C" hsa_status_t hsa_shut_down() {
  ++g_hsaShutDownCalls;
  return HSA_STATUS_SUCCESS;
}

// --- Seams scoped to rocmwrap.cc's own function bodies.
// Every header rocmwrap.cc includes is pulled in above, so their include guards
// keep the renames below from rewriting any declaration.

namespace {
std::function<int(struct utsname*)> g_uname;
std::function<FILE*(const char*, const char*)> g_fopen;
std::function<hipError_t(int*)> g_driverGetVersion;
std::function<hipError_t(hipDevice_t*, int)> g_deviceGet;
std::function<bool(std::string*, char*, size_t)> g_readKernelConfig;
std::function<ssize_t(const char*, char*, size_t)> g_readlink;
PFN_hsa_amd_portable_export_dmabuf g_exportDmabuf = nullptr;
}  // namespace

static ssize_t RocmWrapTestReadlink(const char* path, char* buf, size_t len) { return g_readlink(path, buf, len); }
static int RocmWrapTestUname(struct utsname* u) { return g_uname(u); }
static FILE* RocmWrapTestFopen(const char* path, const char* mode) { return g_fopen(path, mode); }
static hipError_t RocmWrapTestDriverGetVersion(int* v) { return g_driverGetVersion(v); }
static hipError_t RocmWrapTestDeviceGet(hipDevice_t* dev, int ordinal) { return g_deviceGet(dev, ordinal); }
static bool RocmWrapTestReadKernelConfig(std::string* content, char* pathOut, size_t pathOutLen) {
  return g_readKernelConfig(content, pathOut, pathOutLen);
}

#define uname RocmWrapTestUname
#define fopen RocmWrapTestFopen
#define hipDriverGetVersion RocmWrapTestDriverGetVersion
#define hipDeviceGet RocmWrapTestDeviceGet
#define ncclKernelConfigReadFirstAvailable RocmWrapTestReadKernelConfig
#define hsa_amd_portable_export_dmabuf g_exportDmabuf
#define readlink RocmWrapTestReadlink
#include ROCMWRAP_CC_PATH
#undef readlink
#undef hsa_amd_portable_export_dmabuf
#undef ncclKernelConfigReadFirstAvailable
#undef hipDeviceGet
#undef hipDriverGetVersion
#undef fopen
#undef uname

namespace {

constexpr int kKernel_6_8 = NCCL_KERNEL_VERSION_CODE(6, 8);
constexpr int kCuMemDriverVersion = ROCM_VER_7_12_60540;  // inside NCCL_CUMEM_VERSION_SUPPORTED
constexpr int kOldDriverVersion = 70002000;               // 7.0.2, below the backport window

hsa_status_t DmaBufExportStub(const void*, size_t, int*, uint64_t*) { return HSA_STATUS_SUCCESS; }

// Records each VMM call the functional probe makes, in order.
struct VmmLog {
  std::vector<std::string> calls;
  hipMemAllocationProp createProp{};
  hipMemAccessDesc accessDesc{};
  size_t createSize = 0;
  std::string failAt;  // the call that returns an error; empty means all succeed
  size_t granularity = 4096;
  bool exportInvalidFd = false;  // DMA-BUF export succeeds but hands back fd -1
  StickyHipLastError* lastError = nullptr;  // when set, the failing call also leaves its error pending
};

class RocmwrapMicrotest : public ::testing::Test {
protected:
  void SetUp() override {
    const char* saved = std::getenv("CUDA_LAUNCH_BLOCKING");
    hadLaunchBlocking_ = saved != nullptr;
    if (saved) savedLaunchBlocking_ = saved;
    Reset();
  }

  void TearDown() override {
    if (hadLaunchBlocking_) setenv("CUDA_LAUNCH_BLOCKING", savedLaunchBlocking_.c_str(), 1);
    else unsetenv("CUDA_LAUNCH_BLOCKING");
    ResetHipFakes();
  }

  // Every seam back to a working gfx1250 platform on kernel 6.8 with a cuMem-capable driver,
  // and rocmwrap.cc's file-scope state back to its initial values. Loops call it per case.
  void Reset() {
    ResetHipFakes();
    g_logged.clear();
    g_params.clear();
    g_hsaInitCalls = 0;
    g_hsaInitResult = HSA_STATUS_SUCCESS;
    g_hsaShutDownCalls = 0;
    rocrRefHeld = false;
    fopenPaths_.clear();
    unsetenv("CUDA_LAUNCH_BLOCKING");

    SetKernelRelease("6.8.0-generic");
    g_fopen = [this](const char* path, const char*) -> FILE* {
      fopenPaths_.push_back(path);
      return nullptr;
    };
    g_driverGetVersion = [](int* v) {
      *v = kCuMemDriverVersion;
      return hipSuccess;
    };
    g_deviceGet = [](hipDevice_t* dev, int ordinal) {
      *dev = ordinal;
      return hipSuccess;
    };
    g_readKernelConfig = [](std::string*, char*, size_t) { return false; };
    g_readlink = [](const char*, char*, size_t) -> ssize_t { return -1; };
    g_exportDmabuf = DmaBufExportStub;
    g_hsaSystemGetInfo = [](hsa_system_info_t attribute, void* value) {
      if (attribute == HSA_SYSTEM_INFO_VERSION_MAJOR) *static_cast<uint16_t*>(value) = 1;
      else if (attribute == HSA_SYSTEM_INFO_VERSION_MINOR) *static_cast<uint16_t*>(value) = 14;
      else *static_cast<bool*>(value) = true;  // 0x204: DMA-BUF supported
      return HSA_STATUS_SUCCESS;
    };
    SetArch("gfx1250");
    SetVmmAttribute(1);
    defaultVmm_ = VmmLog{};
    InstallVmm(defaultVmm_);

    // rocmwrap.cc's file-scope state.
    version_major = version_minor = 0;
    ncclCudaLaunchBlocking = false;
    ncclCuMemSupported = 0;
    ncclCumemHostEnable = -1;
    initResult = ncclSuccess;
    pfn_hsa_amd_portable_export_dmabuf = nullptr;
    cuMemExportFdBehaviour.store(cuMemExportFdUnknown);
  }

  // Makes every /proc fd link read as link.
  static void SetFdLink(std::string link) {
    g_readlink = [link](const char*, char* buf, size_t len) -> ssize_t {
      std::snprintf(buf, len, "%s", link.c_str());
      return (ssize_t)std::strlen(link.c_str());
    };
  }

  // Both forms in the ncclFdIsDmabuf check: the dma-buf pseudo filesystem reports
  // the first, a kernel without it the second.
  static std::vector<std::string> DmabufLinkForms() {
    return {"/dmabuf:nccl-export", "anon_inode:dmabuf"};
  }

  static void SetKernelRelease(std::string release) {
    g_uname = [release](struct utsname* u) {
      std::memset(u, 0, sizeof(*u));
      std::snprintf(u->release, sizeof(u->release), "%s", release.c_str());
      return 0;
    };
  }

  static void SetArch(std::string arch) {
    g_hipGetDeviceProperties = [arch](hipDeviceProp_t* prop, int) {
      *prop = hipDeviceProp_t{};
      std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s:sramecc+:xnack-", arch.c_str());
      return hipSuccess;
    };
  }

  static void SetVmmAttribute(int value) {
    g_hipDeviceGetAttribute = [value](int* pi, hipDeviceAttribute_t attr, int) {
      if (attr != hipDeviceAttributeVirtualMemoryManagementSupported) return hipErrorInvalidValue;
      *pi = value;
      return hipSuccess;
    };
  }

  // Installs hooks for every call the functional probe makes, recording each into `log`.
  static void InstallVmm(VmmLog& log) {
    auto step = [&log](const char* name) {
      log.calls.push_back(name);
      if (log.failAt != name) return hipSuccess;
      return log.lastError ? log.lastError->Fail(hipErrorInvalidValue) : hipErrorInvalidValue;
    };
    g_hipMemGetAllocationGranularity = [&log, step](size_t* g, const hipMemAllocationProp* prop,
                                                    hipMemAllocationGranularity_flags) {
      hipError_t e = step("granularity");
      log.createProp = *prop;
      *g = log.granularity;
      return e;
    };
    g_hipMemCreate = [&log, step](hipMemGenericAllocationHandle_t* h, size_t size, const hipMemAllocationProp*,
                                  unsigned long long) {
      log.createSize = size;
      *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
      return step("create");
    };
    g_hipMemAddressReserve = [step](void** ptr, size_t, size_t, void*, unsigned long long) {
      *ptr = reinterpret_cast<void*>(0x10000);
      return step("reserve");
    };
    g_hipMemMap = [step](void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) {
      return step("map");
    };
    g_hipMemSetAccess = [&log, step](void*, size_t, const hipMemAccessDesc* desc, size_t) {
      log.accessDesc = *desc;
      return step("setAccess");
    };
    g_hipMemGetAddressRange = [step](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
      *base = ptr;
      *size = 4096;
      return step("addressRange");
    };
    // As HIP answers for VMM memory.
    g_hipPointerGetAttribute = [step](void* data, hipPointer_attribute attribute, hipDeviceptr_t) {
      if (attribute == HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE) *static_cast<int*>(data) = 0;
      if (attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) *static_cast<hipMemoryType*>(data) = hipMemoryTypeDevice;
      return step("pointerAttr");
    };
#if NCCL_CUMEM_DMABUF_EXPORT_GATE
    g_hipMemGetHandleForAddressRange = [&log, step](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType type,
                                                    unsigned long long) {
      hipError_t e = step(type == hipMemRangeHandleTypeDmaBufFd ? "dmabufExport" : "exportWrongType");
      *static_cast<int*>(handle) = (e != hipSuccess || log.exportInvalidFd) ? -1 : open("/dev/null", O_RDONLY);
      return e;
    };
    g_hipMemRetainAllocationHandle = [step](hipMemGenericAllocationHandle_t* h, void*) {
      *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
      return step("retain");
    };
#endif
    g_hipMemUnmap = [step](void*, size_t) { return step("unmap"); };
    g_hipMemAddressFree = [step](void*, size_t) { return step("addressFree"); };
    g_hipMemRelease = [step](hipMemGenericAllocationHandle_t) { return step("release"); };
  }

  static bool Logged(ncclDebugLogLevel level, const char* needle) {
    for (const auto& m : g_logged) {
      if (m.level == level && m.text.find(needle) != std::string::npos) return true;
    }
    return false;
  }

  // A kernel config that has (or lacks) the two options DMA-BUF needs.
  static void SetKernelConfig(bool moveNotify, bool p2pdma) {
    g_readKernelConfig = [moveNotify, p2pdma](std::string* content, char* pathOut, size_t pathOutLen) {
      *content = "CONFIG_FOO=y\n";
      if (moveNotify) *content += "CONFIG_DMABUF_MOVE_NOTIFY=y\n";
      if (p2pdma) *content += "CONFIG_PCI_P2PDMA=y\n";
      std::snprintf(pathOut, pathOutLen, "/boot/config-test");
      return true;
    };
  }

  // /proc/kallsyms served from an in-memory buffer.
  void SetKallsyms(std::string content) {
    kallsyms_ = std::move(content);
    g_fopen = [this](const char* path, const char* mode) -> FILE* {
      fopenPaths_.push_back(path);
      return fmemopen(kallsyms_.data(), kallsyms_.size(), mode);
    };
  }

  std::string kallsyms_;
  std::vector<std::string> fopenPaths_;
  VmmLog defaultVmm_;

private:
  bool hadLaunchBlocking_ = false;
  std::string savedLaunchBlocking_;
};

}  // namespace

// ncclGetKernelVersionCode

TEST_F(RocmwrapMicrotest, KernelVersionCode_PacksMajorAndMinorFromTheRelease) {
  SetKernelRelease("6.11.4-45-generic");
  EXPECT_EQ(ncclGetKernelVersionCode(), (6 << 16) | (11 << 8));
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "Kernel version 6.11"));
}

TEST_F(RocmwrapMicrotest, KernelVersionCode_UnameFailureReturnsMinusOne) {
  g_uname = [](struct utsname*) { return -1; };
  EXPECT_EQ(ncclGetKernelVersionCode(), -1);
}

// sscanf matches nothing, so major and minor keep their zero initialisers.
TEST_F(RocmwrapMicrotest, KernelVersionCode_UnparseableReleaseIsZero) {
  SetKernelRelease("custom-kernel");
  EXPECT_EQ(ncclGetKernelVersionCode(), 0);
}

// ncclCuMemFunctionalProbe

TEST_F(RocmwrapMicrotest, FunctionalProbe_AllStepsSucceed_ReturnsOneAndUndoesEveryStep) {
  VmmLog log;
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemFunctionalProbe(/*dev=*/0, /*devOrdinal=*/3), 1);
  std::vector<std::string> expected = {"granularity", "create",       "reserve",     "map",        "setAccess",
                                       "addressRange", "pointerAttr", "unmap",       "addressFree", "release"};
#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
  expected.insert(expected.begin() + 7, "pointerAttr");  // the legacy-IPC capability query
#endif
#if NCCL_CUMEM_DMABUF_EXPORT_GATE
  // The export, then the wrapper's cuMem check (legacy query, retain) and its probe for a runtime-cached fd.
  expected.insert(expected.end() - 3, {"dmabufExport", "pointerAttr", "retain", "release", "dmabufExport"});
#endif
  EXPECT_EQ(log.calls, expected);
  // One granularity unit of pinned device memory on the probed ordinal.
  EXPECT_EQ(log.createSize, 4096u);
  EXPECT_EQ(log.createProp.type, hipMemAllocationTypePinned);
  EXPECT_EQ(log.createProp.location.type, hipMemLocationTypeDevice);
  EXPECT_EQ(log.createProp.location.id, 3);
  EXPECT_EQ(log.createProp.requestedHandleTypes, ncclCuMemHandleType);
  EXPECT_EQ(log.accessDesc.location.type, hipMemLocationTypeDevice);
  EXPECT_EQ(log.accessDesc.location.id, 3);
  EXPECT_EQ(log.accessDesc.flags, hipMemAccessFlagsProtReadWrite);
  EXPECT_FALSE(Logged(NCCL_LOG_INFO, "functional probe failed"));
}

TEST_F(RocmwrapMicrotest, FunctionalProbe_ZeroGranularityFailsBeforeCreating) {
  VmmLog log;
  log.granularity = 0;
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemFunctionalProbe(0, 0), 0);
  EXPECT_EQ(log.calls, std::vector<std::string>({"granularity"}));
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "cuMem functional probe failed on device 0"));
}

// Each failing step undoes exactly the steps that succeeded before it, in reverse order, and leaves no HIP
// last error behind -- including the early exits before anything was created.
TEST_F(RocmwrapMicrotest, FunctionalProbe_EachFailureUndoesOnlyTheCompletedSteps) {
  struct Case {
    const char* failAt;
    std::vector<std::string> calls;
  };
  const std::vector<Case> cases = {
    {"granularity", {"granularity"}},
    {"create", {"granularity", "create"}},
    {"reserve", {"granularity", "create", "reserve", "release"}},
    {"map", {"granularity", "create", "reserve", "map", "addressFree", "release"}},
    {"setAccess", {"granularity", "create", "reserve", "map", "setAccess", "unmap", "addressFree", "release"}},
    {"addressRange",
     {"granularity", "create", "reserve", "map", "setAccess", "addressRange", "unmap", "addressFree", "release"}},
    {"pointerAttr",
     {"granularity", "create", "reserve", "map", "setAccess", "addressRange", "pointerAttr", "unmap", "addressFree",
      "release"}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.failAt);
    g_logged.clear();
    StickyHipLastError lastError;
    VmmLog log;
    log.failAt = c.failAt;
    log.lastError = &lastError;
    InstallVmm(log);
    EXPECT_EQ(ncclCuMemFunctionalProbe(0, 1), 0);
    EXPECT_EQ(log.calls, c.calls);
    EXPECT_EQ(lastError.pending, hipSuccess) << "the failed probe left a HIP last error behind";
    EXPECT_TRUE(Logged(NCCL_LOG_INFO, "cuMem functional probe failed on device 1"));
  }
}

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
// A host without DMA-BUF export (e.g. kernel 5.15) must fail the probe, since the net transport exports every buffer.
TEST_F(RocmwrapMicrotest, FunctionalProbe_DmaBufExportFailureFailsTheProbe) {
  for (bool invalidFd : {false, true}) {
    SCOPED_TRACE(invalidFd ? "fd -1" : "export error");
    g_logged.clear();
    VmmLog log;
    if (invalidFd) log.exportInvalidFd = true;
    else log.failAt = "dmabufExport";
    InstallVmm(log);
    EXPECT_EQ(ncclCuMemFunctionalProbe(0, 0), 0);
    ASSERT_GE(log.calls.size(), 4u);
    EXPECT_EQ(std::vector<std::string>(log.calls.end() - 4, log.calls.end()),
              std::vector<std::string>({"dmabufExport", "unmap", "addressFree", "release"}));
    EXPECT_TRUE(Logged(NCCL_LOG_INFO, "cuMem functional probe failed on device 0"));
  }
}

// The wrapper's repeat export succeeding without an fd fails the probe, and the probe does not close the first fd.
TEST_F(RocmwrapMicrotest, FunctionalProbe_InvalidRepeatDmaBufExportFailsWithoutClosingTheFirstFd) {
  VmmLog log;
  InstallVmm(log);
  const int firstFd = ::dup(STDERR_FILENO);
  ASSERT_GE(firstFd, 0);
  int exports = 0;
  g_hipMemGetHandleForAddressRange = [&log, &exports, firstFd](void* handle, hipDeviceptr_t, size_t,
                                                               hipMemRangeHandleType, unsigned long long) {
    log.calls.push_back("dmabufExport");
    *static_cast<int*>(handle) = exports++ == 0 ? firstFd : -1;
    return hipSuccess;
  };
  EXPECT_EQ(ncclCuMemFunctionalProbe(0, 0), 0);
  EXPECT_EQ(exports, 2);
  EXPECT_NE(::fcntl(firstFd, F_GETFD), -1) << "the first fd may be the runtime's and must stay open";
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "cuMem functional probe failed on device 0"));
  EXPECT_EQ(::close(firstFd), 0);
}
#endif

// A failing cleanup call is only reported; the probe still answers from the steps before it.
TEST_F(RocmwrapMicrotest, FunctionalProbe_FailingCleanupIsReportedButDoesNotChangeTheAnswer) {
  VmmLog log;
  log.failAt = "unmap";
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemFunctionalProbe(0, 0), 1);
  EXPECT_EQ(log.calls.back(), "release");
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "HIP failure"));
}

// ncclCuMemCapabilityCheck / ncclIsCuMemSupported

TEST_F(RocmwrapMicrotest, CapabilityCheck_AllGatesPassAndProbeSucceeds_ReturnsOne) {
  VmmLog log;
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemCapabilityCheck(/*requireGfx1250ForAutoEnable=*/1), 1);
  EXPECT_FALSE(log.calls.empty());
  EXPECT_FALSE(Logged(NCCL_LOG_WARN, "cuMem support requires"));
}

TEST_F(RocmwrapMicrotest, CapabilityCheck_AutoEnableOutsideGfx1250_ReturnsZeroWithoutProbing) {
  SetArch("gfx942");
  VmmLog log;
  InstallVmm(log);
  bool unameCalled = false;
  g_uname = [&unameCalled](struct utsname*) {
    unameCalled = true;
    return -1;
  };
  EXPECT_EQ(ncclCuMemCapabilityCheck(1), 0);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "limited to gfx1250 (detected gfx942)"));
  EXPECT_FALSE(unameCalled);
  EXPECT_TRUE(log.calls.empty());
}

TEST_F(RocmwrapMicrotest, CapabilityCheck_ArchQueryFailureUnderAutoEnable_ReturnsZero) {
  g_hipGetDeviceProperties = [](hipDeviceProp_t*, int) { return hipErrorInvalidDevice; };
  EXPECT_EQ(ncclCuMemCapabilityCheck(1), 0);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "detected unknown"));
}

// NCCL_CUMEM_ENABLE=1's path skips the arch gate entirely.
TEST_F(RocmwrapMicrotest, CapabilityCheck_WithoutTheGfx1250Gate_AcceptsOtherArchs) {
  SetArch("gfx942");
  bool archQueried = false;
  g_hipGetDeviceProperties = [&archQueried](hipDeviceProp_t* prop, int) {
    archQueried = true;
    *prop = hipDeviceProp_t{};
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx942:sramecc+:xnack-");
    return hipSuccess;
  };
  VmmLog log;
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemCapabilityCheck(/*requireGfx1250ForAutoEnable=*/0), 1);
  EXPECT_FALSE(archQueried);
}

// Every cheap gate is evaluated (and WARNs) even after an earlier one failed, but the probe is skipped.
TEST_F(RocmwrapMicrotest, CapabilityCheck_EachCheapGateFailureReturnsZeroWithoutProbing) {
  struct Case {
    const char* name;
    std::function<void()> arrange;
    const char* warn;
  };
  const std::vector<Case> cases = {
    {"driver 7.0.2",
     [] {
       g_driverGetVersion = [](int* v) {
         *v = kOldDriverVersion;
         return hipSuccess;
       };
     },
     "requires ROCm >= 7.12 or the 7.0.2.x backport"},
    {"no VMM", [] { SetVmmAttribute(0); }, "requires VMM RDMA support"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    Reset();
    c.arrange();
    VmmLog log;
    InstallVmm(log);
    EXPECT_EQ(ncclCuMemCapabilityCheck(1), 0);
    EXPECT_TRUE(Logged(NCCL_LOG_WARN, c.warn));
    EXPECT_TRUE(log.calls.empty());
  }
}

// The kernel boundary itself: 6.8 passes, so the result rests on the probe alone.
TEST_F(RocmwrapMicrotest, CapabilityCheck_KernelExactly6_8Passes) {
  SetKernelRelease("6.8");
  VmmLog log;
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemCapabilityCheck(1), 1);
  EXPECT_FALSE(Logged(NCCL_LOG_WARN, "requires Linux kernel"));
  EXPECT_FALSE(Logged(NCCL_LOG_WARN, "may not be performant"));
  static_assert(kKernel_6_8 == ((6 << 16) | (8 << 8)), "NCCL_KERNEL_VERSION_CODE layout");
}

// Below 6.8 the kernel is only a performance advisory: the probe still runs and decides the result.
// The advisory comes from the check that decides: auto-detect (gfx1250 gate) for -2, the runtime check for force-on.
TEST_F(RocmwrapMicrotest, CapabilityCheck_KernelBelow6_8IsAdvisoryOnly) {
  struct Case {
    int64_t param;
    int requireGfx1250;
    bool advises;
  };
  for (const Case& c : std::vector<Case>{{-2, 1, true}, {1, 0, true}, {1, 1, false}, {-2, 0, false}, {-1, 1, false},
                                         {0, 1, false}}) {
    SCOPED_TRACE(::testing::Message() << "param " << c.param << " requireGfx1250 " << c.requireGfx1250);
    Reset();
    g_params["CUMEM_ENABLE"] = c.param;
    SetKernelRelease("6.7.12");
    VmmLog log;
    InstallVmm(log);
    EXPECT_EQ(ncclCuMemCapabilityCheck(c.requireGfx1250), 1);
    EXPECT_FALSE(log.calls.empty());
    EXPECT_FALSE(Logged(NCCL_LOG_WARN, "requires Linux kernel"));
    EXPECT_EQ(Logged(NCCL_LOG_WARN, "may not be performant"), c.advises);
  }
}

// No advisory when a later gate turns cuMem off anyway.
TEST_F(RocmwrapMicrotest, CapabilityCheck_KernelBelow6_8ProbeFailureSkipsTheAdvisory) {
  g_params["CUMEM_ENABLE"] = -2;
  SetKernelRelease("6.7.12");
  VmmLog log;
  log.failAt = "create";
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemCapabilityCheck(1), 0);
  EXPECT_FALSE(Logged(NCCL_LOG_WARN, "may not be performant"));
}

TEST_F(RocmwrapMicrotest, CapabilityCheck_BackportDriverWindowIsAccepted) {
  g_driverGetVersion = [](int* v) {
    *v = ROCM_VER_7_0_2_1;
    return hipSuccess;
  };
  VmmLog log;
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemCapabilityCheck(1), 1);
}

TEST_F(RocmwrapMicrotest, CapabilityCheck_ProbeFailureReturnsZero) {
  VmmLog log;
  log.failAt = "map";
  InstallVmm(log);
  EXPECT_EQ(ncclCuMemCapabilityCheck(1), 0);
  EXPECT_FALSE(log.calls.empty());
}

// HIP query failures jump straight to `error`, which returns 0 since ret is no longer ncclSuccess.
TEST_F(RocmwrapMicrotest, CapabilityCheck_HipQueryFailuresReturnZeroWithoutProbing) {
  struct Case {
    const char* name;
    std::function<void()> arrange;
  };
  const std::vector<Case> cases = {
    {"hipGetDevice", [] { g_hipGetDevice = [](int*) { return hipErrorNoDevice; }; }},
    {"hipDriverGetVersion", [] { g_driverGetVersion = [](int*) { return hipErrorNotInitialized; }; }},
    {"hipDeviceGet", [] { g_deviceGet = [](hipDevice_t*, int) { return hipErrorInvalidDevice; }; }},
    {"hipDeviceGetAttribute",
     [] { g_hipDeviceGetAttribute = [](int*, hipDeviceAttribute_t, int) { return hipErrorInvalidValue; }; }},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    Reset();
    c.arrange();
    VmmLog log;
    InstallVmm(log);
    EXPECT_EQ(ncclCuMemCapabilityCheck(0), 0);
    EXPECT_TRUE(log.calls.empty());
  }
}

TEST_F(RocmwrapMicrotest, IsCuMemSupported_AppliesTheGfx1250Gate) {
  VmmLog log;
  InstallVmm(log);
  EXPECT_EQ(ncclIsCuMemSupported(), 1);
  SetArch("gfx950");
  EXPECT_EQ(ncclIsCuMemSupported(), 0);
}

// The memo is process-wide (a function-local once_flag), so check it in a forked child.
TEST_F(RocmwrapMicrotest, RuntimeSupported_SkipsTheArchGateAndRunsTheCheckOnce) {
  EXPECT_EXIT(
    {
      SetArch("gfx942");
      VmmLog log;
      InstallVmm(log);
      int first = ncclCuMemRuntimeSupported();
      size_t probeCalls = log.calls.size();
      log.failAt = "create";  // would change the answer if the check ran again
      int second = ncclCuMemRuntimeSupported();
      bool ok = first == 1 && second == 1 && probeCalls > 0 && log.calls.size() == probeCalls;
      std::exit(ok ? 0 : 1);
    },
    ::testing::ExitedWithCode(0), "");
}

#if NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
// NCCL_CUMEM_ENABLE=1 on a non-gfx1250 GPU with kernel < 6.8 (MI308X on 6.6) must still enable cuMem.
TEST_F(RocmwrapMicrotest, CuMemEnable_ForceOnBelowKernel6_8EnablesCuMem) {
  EXPECT_EXIT(
    {
      SetArch("gfx942");
      SetKernelRelease("6.6.119-47.8.tl4.x86_64");
      g_params["CUMEM_ENABLE"] = 1;
      VmmLog log;
      InstallVmm(log);
      bool ok = ncclCuMemEnable() == 1 && !log.calls.empty() && !Logged(NCCL_LOG_WARN, "requires Linux kernel");
      std::exit(ok ? 0 : 1);
    },
    ::testing::ExitedWithCode(0), "");
}
#endif

// ncclCuMemEnable / ncclCuMemHostEnable (out-of-window HIP_VERSION arm)

#if !NCCL_CUMEM_VERSION_SUPPORTED(HIP_VERSION)
TEST_F(RocmwrapMicrotest, CuMemEnable_OutsideTheCompileTimeWindowIsAlwaysZero) {
  for (int64_t param : {int64_t{-2}, int64_t{0}}) {
    g_params["CUMEM_ENABLE"] = param;
    g_logged.clear();
    EXPECT_EQ(ncclCuMemEnable(), 0) << param;
    EXPECT_FALSE(Logged(NCCL_LOG_WARN, "NCCL_CUMEM_ENABLE=1")) << param;
  }
  g_params["CUMEM_ENABLE"] = 1;
  EXPECT_EQ(ncclCuMemEnable(), 0);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "NCCL_CUMEM_ENABLE=1 is set but cuMem VMM APIs are unavailable"));
}
#endif

#if !NCCL_CUMEM_HOST_VERSION_SUPPORTED(HIP_VERSION)
TEST_F(RocmwrapMicrotest, CuMemHostEnable_OutsideTheCompileTimeWindowCachesZero) {
  EXPECT_EQ(ncclCuMemHostEnable(), 0);
  EXPECT_EQ(ncclCumemHostEnable, 0);
}
#endif

// A cached answer is returned as-is, without re-deciding.
TEST_F(RocmwrapMicrotest, CuMemHostEnable_ReturnsTheCachedValue) {
  ncclCumemHostEnable = 1;
  EXPECT_EQ(ncclCuMemHostEnable(), 1);
}

#if NCCL_CUMEM_HOST_GATE
// The host probe's hipMemCreate is expected to fail where containers block get_mempolicy. The fallback
// must not leave that failure as the thread's HIP last error for the application to read later.
TEST_F(RocmwrapMicrotest, CuMemHostEnable_FailedHostProbeFallsBackAndClearsTheLastError) {
  g_params["CUMEM_HOST_ENABLE"] = 1;
  StickyHipLastError lastError;
  g_hipMemCreate = [&](hipMemGenericAllocationHandle_t*, size_t, const hipMemAllocationProp* prop,
                       unsigned long long) {
    EXPECT_EQ(prop->location.type, hipMemLocationTypeHost);
    return lastError.Fail(hipErrorNotSupported);
  };
  EXPECT_EQ(ncclCuMemHostEnable(), 0);
  EXPECT_EQ(lastError.pending, hipSuccess) << "the failed host probe left a HIP last error behind";
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "cuMem host allocations do not appear to be working"));
}

TEST_F(RocmwrapMicrotest, CuMemHostEnable_WorkingHostProbeEnablesAndReleasesTheHandle) {
  g_params["CUMEM_HOST_ENABLE"] = 1;
  EXPECT_EQ(ncclCuMemHostEnable(), 1);
  EXPECT_EQ(defaultVmm_.calls, (std::vector<std::string>{"granularity", "create", "release"}));
}
#endif

// initOnceFunc / rocmLibraryInit

// CUDA_LAUNCH_BLOCKING is on for any non-empty value other than exactly "0".
TEST_F(RocmwrapMicrotest, Init_ParsesCudaLaunchBlocking) {
  struct Case {
    const char* value;  // nullptr: unset
    bool expected;
  };
  for (const Case& c : {Case{nullptr, false}, Case{"", false}, Case{"0", false}, Case{"1", true}, Case{"00", true},
                        Case{"10", true}}) {
    SCOPED_TRACE(c.value ? c.value : "<unset>");
    if (c.value) setenv("CUDA_LAUNCH_BLOCKING", c.value, 1);
    else unsetenv("CUDA_LAUNCH_BLOCKING");
    ncclCudaLaunchBlocking = !c.expected;
    initOnceFunc();
    EXPECT_EQ(ncclCudaLaunchBlocking, c.expected);
  }
}

TEST_F(RocmwrapMicrotest, Init_ReadsTheRocrVersion) {
  SetKernelConfig(true, true);
  initOnceFunc();
  EXPECT_EQ(version_major, 1);
  EXPECT_EQ(version_minor, 14);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "ROCr version 1.14"));
}

TEST_F(RocmwrapMicrotest, Init_RocrVersionQueryFailureIsASystemErrorBeforeHsaInit) {
  for (hsa_system_info_t failing : {HSA_SYSTEM_INFO_VERSION_MAJOR, HSA_SYSTEM_INFO_VERSION_MINOR}) {
    SCOPED_TRACE(failing);
    Reset();
    g_hsaSystemGetInfo = [failing](hsa_system_info_t attribute, void* value) {
      if (attribute == failing) return HSA_STATUS_ERROR;
      *static_cast<uint16_t*>(value) = 1;
      return HSA_STATUS_SUCCESS;
    };
    initOnceFunc();
    EXPECT_EQ(initResult, ncclSystemError);
    EXPECT_TRUE(Logged(NCCL_LOG_WARN, "hsa_system_get_info failed"));
    EXPECT_EQ(g_hsaInitCalls, 0);
  }
}

// The gfx1250 auto-enable decision is taken once, here, and stored for ncclCuMemEnable.
TEST_F(RocmwrapMicrotest, Init_RecordsTheCuMemCapability) {
  SetKernelConfig(true, true);
  VmmLog log;
  InstallVmm(log);
  initOnceFunc();
  EXPECT_EQ(ncclCuMemSupported, 1);

  SetArch("gfx942");
  initOnceFunc();
  EXPECT_EQ(ncclCuMemSupported, 0);
}

// NCCL_CUMEM_ENABLE=0 never reaches the VMM probe: a driver that stalls in it would hang init.
TEST_F(RocmwrapMicrotest, Init_CuMemDisabledByParamSkipsTheProbe) {
  SetKernelConfig(true, true);
  g_params["CUMEM_ENABLE"] = 0;
  VmmLog log;
  InstallVmm(log);
  initOnceFunc();
  EXPECT_EQ(ncclCuMemSupported, 0);
  EXPECT_TRUE(log.calls.empty());
  EXPECT_EQ(ncclCuMemEnable(), 0);
  EXPECT_TRUE(log.calls.empty());
}

TEST_F(RocmwrapMicrotest, Init_DmaBufDisabledByParamStopsBeforeHsaInit) {
  g_params["DMABUF_ENABLE"] = 0;
  // Pin cuMem off: in-window builds would otherwise auto-enable it on this gfx1250 fixture, and
  // ncclCuMemEnable() force-enables DMA-BUF ahead of the NCCL_DMABUF_ENABLE=0 arm under test.
  g_params["CUMEM_ENABLE"] = 0;
  initOnceFunc();
  EXPECT_EQ(initResult, ncclSystemError);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "Dmabuf feature disabled"));
  EXPECT_EQ(g_hsaInitCalls, 0);
  EXPECT_EQ(pfn_hsa_amd_portable_export_dmabuf, nullptr);
}

TEST_F(RocmwrapMicrotest, Init_RocrWithoutDmaBufSupportStopsBeforeHsaInit) {
  struct Case {
    const char* name;
    hsa_status_t status;
    bool supported;
  };
  for (const Case& c :
       {Case{"query fails", HSA_STATUS_ERROR, true}, Case{"reports false", HSA_STATUS_SUCCESS, false}}) {
    SCOPED_TRACE(c.name);
    Reset();
    g_hsaSystemGetInfo = [c](hsa_system_info_t attribute, void* value) {
      if (attribute == HSA_SYSTEM_INFO_VERSION_MAJOR || attribute == HSA_SYSTEM_INFO_VERSION_MINOR) {
        *static_cast<uint16_t*>(value) = 1;
        return HSA_STATUS_SUCCESS;
      }
      EXPECT_EQ(attribute, static_cast<hsa_system_info_t>(0x204));
      *static_cast<bool*>(value) = c.supported;
      return c.status;
    };
    initOnceFunc();
    EXPECT_EQ(initResult, ncclSystemError);
    EXPECT_TRUE(Logged(NCCL_LOG_INFO, "does not support dmabuf"));
    EXPECT_EQ(g_hsaInitCalls, 0);
    // net.cc and coll_net.cc gate on the pointer itself, not on initResult.
    EXPECT_EQ(pfn_hsa_amd_portable_export_dmabuf, nullptr);
  }
}

// ROCr advertises DMA-BUF but its export entry did not resolve: disabled cleanly, gate left unarmed.
TEST_F(RocmwrapMicrotest, Init_MissingExportEntryLeavesTheGateUnarmed) {
  g_exportDmabuf = nullptr;
  initOnceFunc();
  EXPECT_EQ(initResult, ncclSystemError);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "does not export hsa_amd_portable_export_dmabuf"));
  EXPECT_EQ(pfn_hsa_amd_portable_export_dmabuf, nullptr);
  EXPECT_EQ(g_hsaInitCalls, 0);
}

TEST_F(RocmwrapMicrotest, Init_KernelConfigWithBothOptionsArmsTheGateAndInitsHsa) {
  SetKernelConfig(true, true);
  initOnceFunc();
  EXPECT_EQ(initResult, ncclSuccess);
  EXPECT_EQ(pfn_hsa_amd_portable_export_dmabuf, &DmaBufExportStub);
  EXPECT_EQ(g_hsaInitCalls, 1);
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "CONFIG_DMABUF_MOVE_NOTIFY=y in /boot/config-test"));
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "CONFIG_PCI_P2PDMA=y in /boot/config-test"));
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "DMA_BUF Support Enabled"));
  EXPECT_TRUE(fopenPaths_.empty());
}

// The pfn gate is armed before the kernel check, so it stays armed on this failure; a fix flips this pin.
TEST_F(RocmwrapMicrotest, Init_KnownBug_KernelConfigFailureLeavesTheExportGateArmed) {
  for (int missing = 0; missing < 2; ++missing) {
    SCOPED_TRACE(missing == 0 ? "no MOVE_NOTIFY" : "no P2PDMA");
    Reset();
    SetKernelConfig(missing != 0, missing != 1);
    initOnceFunc();
    EXPECT_EQ(initResult, ncclSystemError);
    EXPECT_TRUE(Logged(NCCL_LOG_INFO, "Failed due to OS kernel support"));
    EXPECT_EQ(g_hsaInitCalls, 0);
    EXPECT_EQ(pfn_hsa_amd_portable_export_dmabuf, &DmaBufExportStub);
  }
}

// Either order works: each symbol is matched once, whichever line it appears on.
TEST_F(RocmwrapMicrotest, Init_KallsymsFallbackWithBothSymbolsSucceeds) {
  for (const char* symbols : {"ffffffff81000000 T _stext\n"
                              "ffffffff81234560 T dma_buf_move_notify\n"
                              "ffffffff81234570 T pci_p2pdma_add_resource\n",
                              "ffffffff81234570 T pci_p2pdma_add_resource\n"
                              "ffffffff81234580 T pci_p2pdma_distance\n"
                              "ffffffff81234560 T dma_buf_move_notify\n"}) {
    SCOPED_TRACE(symbols);
    Reset();
    SetKallsyms(symbols);
    initOnceFunc();
    EXPECT_EQ(fopenPaths_, std::vector<std::string>({"/proc/kallsyms"}));
    EXPECT_EQ(initResult, ncclSuccess);
    EXPECT_EQ(g_hsaInitCalls, 1);
    EXPECT_TRUE(Logged(NCCL_LOG_INFO, "via /proc/kallsyms"));
  }
}

TEST_F(RocmwrapMicrotest, Init_KallsymsFallbackMissingEitherSymbolIsASystemError) {
  for (const char* symbols :
       {"ffffffff81234560 T dma_buf_move_notify\n", "ffffffff81234570 T pci_p2pdma_add_resource\n"}) {
    SCOPED_TRACE(symbols);
    Reset();
    SetKallsyms(symbols);
    initOnceFunc();
    EXPECT_EQ(initResult, ncclSystemError);
    EXPECT_TRUE(Logged(NCCL_LOG_INFO, "missing kernel symbols in /proc/kallsyms"));
    EXPECT_EQ(g_hsaInitCalls, 0);
  }
}

// An unreadable /proc/kallsyms is only logged, and init still succeeds; a fix flips this pin.
TEST_F(RocmwrapMicrotest, Init_KnownBug_UnreadableKallsymsStillSucceeds) {
  initOnceFunc();
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "Could not open /proc/kallsyms"));
  EXPECT_EQ(initResult, ncclSuccess);
  EXPECT_EQ(g_hsaInitCalls, 1);
}

// RCCL_FORCE_ENABLE_DMABUF=1 overrides NCCL_DMABUF_ENABLE=0 and skips the kernel checks.
TEST_F(RocmwrapMicrotest, Init_ForceEnableSkipsTheParamAndKernelChecks) {
  g_params["RCCL_FORCE_ENABLE_DMABUF"] = 1;
  g_params["DMABUF_ENABLE"] = 0;
  bool configRead = false;
  g_readKernelConfig = [&configRead](std::string*, char*, size_t) {
    configRead = true;
    return false;
  };
  initOnceFunc();
  EXPECT_EQ(initResult, ncclSuccess);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "DMA_BUF Support is force enabled"));
  EXPECT_FALSE(configRead);
  EXPECT_TRUE(fopenPaths_.empty());
  EXPECT_EQ(g_hsaInitCalls, 1);
}

// The library destructor drops the one ROCr reference init took, and only once.
TEST_F(RocmwrapMicrotest, Fini_ReleasesTheReferenceInitTookOnce) {
  initOnceFunc();
  ASSERT_EQ(g_hsaInitCalls, 1);
  rocmLibraryFini();
  EXPECT_EQ(g_hsaShutDownCalls, 1);
  rocmLibraryFini();
  EXPECT_EQ(g_hsaShutDownCalls, 1);
}

// No reference to drop when hsa_init() was never called or failed.
TEST_F(RocmwrapMicrotest, Fini_WithoutAReferenceDoesNotShutDown) {
  g_exportDmabuf = nullptr;
  initOnceFunc();
  ASSERT_EQ(g_hsaInitCalls, 0);
  rocmLibraryFini();
  EXPECT_EQ(g_hsaShutDownCalls, 0);

  Reset();
  g_hsaInitResult = HSA_STATUS_ERROR;
  initOnceFunc();
  ASSERT_EQ(g_hsaInitCalls, 1);
  rocmLibraryFini();
  EXPECT_EQ(g_hsaShutDownCalls, 0);
}

// --- ncclCuMemExportPosixFd: the ROCm 7.14 runtime-cached-fd workaround.

// A runtime that mints an fd per export is probed once; later exports skip the probe.
TEST_F(RocmwrapMicrotest, ExportPosixFd_FreshFdRuntimeIsProbedOnlyOnce) {
  std::vector<int> handedOut;
  g_hipMemExportToShareableHandle = [&handedOut](void* shareable, hipMemGenericAllocationHandle_t,
                                                 hipMemAllocationHandleType, unsigned long long) {
    const int fd = ::dup(STDERR_FILENO);
    handedOut.push_back(fd);
    *static_cast<int*>(shareable) = fd;
    return fd < 0 ? hipErrorOutOfMemory : hipSuccess;
  };

  int fd = -1;
  ASSERT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSuccess);
  ASSERT_EQ(handedOut.size(), 2u);
  EXPECT_EQ(fd, handedOut[0]);  // the caller owns the first export, not the probe's second
  EXPECT_EQ(::fcntl(handedOut[1], F_GETFD), -1) << "the probe's second fd was not closed";
  EXPECT_EQ(::close(fd), 0);

  ASSERT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSuccess);
  ASSERT_EQ(handedOut.size(), 3u) << "the probe repeated instead of reusing its verdict";
  EXPECT_EQ(fd, handedOut[2]);
  EXPECT_EQ(::close(fd), 0);
}

// A runtime that returns one fd it owns is handed out as a dup, and its own fd stays
// open. Runs once per dmabuf link form, so neither arm of ncclFdIsDmabuf is dead.
TEST_F(RocmwrapMicrotest, ExportPosixFd_CachedFdRuntimeHandsOutADup) {
  for (const std::string& link : DmabufLinkForms()) {
    SCOPED_TRACE(link);
    cuMemExportFdBehaviour.store(cuMemExportFdUnknown);
    const int runtimeFd = ::dup(STDERR_FILENO);
    ASSERT_GE(runtimeFd, 0);
    int exports = 0;
    g_hipMemExportToShareableHandle = [&exports, runtimeFd](void* shareable, hipMemGenericAllocationHandle_t,
                                                           hipMemAllocationHandleType, unsigned long long) {
      ++exports;
      *static_cast<int*>(shareable) = runtimeFd;
      return hipSuccess;
    };
    SetFdLink(link);

    int fd = -1;
    ASSERT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSuccess);
    EXPECT_EQ(exports, 2);
    EXPECT_NE(fd, runtimeFd);
    EXPECT_NE(::fcntl(fd, F_GETFD), -1);
    EXPECT_NE(::fcntl(runtimeFd, F_GETFD), -1) << "the runtime's own fd must not be closed";
    EXPECT_NE(::fcntl(fd, F_GETFD) & FD_CLOEXEC, 0);
    EXPECT_EQ(::close(fd), 0);

    int second = -1;
    ASSERT_EQ(ncclCuMemExportPosixFd(&second, nullptr), ncclSuccess);
    EXPECT_EQ(exports, 3) << "the probe repeated instead of reusing its verdict";
    EXPECT_NE(second, runtimeFd);
    EXPECT_EQ(::close(second), 0);
    EXPECT_EQ(::close(runtimeFd), 0);
  }
}

// A cached fd that no longer names a dmabuf is a stale number, not a buffer to share.
TEST_F(RocmwrapMicrotest, ExportPosixFd_CachedFdThatIsNoLongerADmabufFails) {
  const int runtimeFd = ::dup(STDERR_FILENO);
  ASSERT_GE(runtimeFd, 0);
  g_hipMemExportToShareableHandle = [runtimeFd](void* shareable, hipMemGenericAllocationHandle_t,
                                                hipMemAllocationHandleType, unsigned long long) {
    *static_cast<int*>(shareable) = runtimeFd;
    return hipSuccess;
  };

  // An unreadable link, then a live link that is not a dmabuf.
  for (const char* link : {static_cast<const char*>(nullptr), "/dev/pts/0"}) {
    SCOPED_TRACE(link ? link : "unreadable");
    if (link) SetFdLink(link);
    int fd = -1;
    EXPECT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSystemError);
    EXPECT_EQ(fd, -1);
    EXPECT_TRUE(Logged(NCCL_LOG_WARN, "stale runtime-cached fd"));
  }
  EXPECT_EQ(::close(runtimeFd), 0);
}

// A repeat export that fails, as on EMFILE with one slot left, means the first fd is the caller's.
TEST_F(RocmwrapMicrotest, ExportPosixFd_FailedProbeExportHandsOutTheFirstFd) {
  int exports = 0;
  const int firstFd = ::dup(STDERR_FILENO);
  ASSERT_GE(firstFd, 0);
  g_hipMemExportToShareableHandle = [&exports, firstFd](void* shareable, hipMemGenericAllocationHandle_t,
                                                        hipMemAllocationHandleType, unsigned long long) {
    if (exports++ == 0) {
      *static_cast<int*>(shareable) = firstFd;
      return hipSuccess;
    }
    return hipErrorOutOfMemory;
  };

  int fd = -1;
  EXPECT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSuccess);
  EXPECT_EQ(fd, firstFd);
  EXPECT_EQ(exports, 2);
  EXPECT_NE(::fcntl(firstFd, F_GETFD), -1) << "the first export's fd must stay open for the caller";
  EXPECT_FALSE(Logged(NCCL_LOG_WARN, ""));
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown) << "a failed probe must not record a verdict";
  EXPECT_EQ(::close(firstFd), 0);
}

// A repeat export that succeeds without an fd cannot tell whose the first fd is: it is neither handed out
// nor closed, no verdict is recorded, and the next export probes again.
TEST_F(RocmwrapMicrotest, ExportPosixFd_ProbeExportWithoutAnFdFailsAndRecordsNoVerdict) {
  int exports = 0;
  const int firstFd = ::dup(STDERR_FILENO);
  ASSERT_GE(firstFd, 0);
  g_hipMemExportToShareableHandle = [&exports, firstFd](void* shareable, hipMemGenericAllocationHandle_t,
                                                        hipMemAllocationHandleType, unsigned long long) {
    *static_cast<int*>(shareable) = exports++ == 0 ? firstFd : -1;
    return hipSuccess;
  };

  int fd = -1;
  EXPECT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSystemError);
  EXPECT_EQ(fd, NCCL_INVALID_IPC_FD);
  EXPECT_EQ(exports, 2);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "probe succeeded but returned invalid fd -1"));
  EXPECT_NE(::fcntl(firstFd, F_GETFD), -1) << "the first fd may be the runtime's and must stay open";
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown) << "an invalid probe must not record a verdict";

  exports = 0;
  EXPECT_EQ(ncclCuMemExportPosixFdQuiet(&fd, nullptr), ncclSystemError);
  EXPECT_EQ(exports, 2) << "the next export did not probe again";
  EXPECT_TRUE(Logged(NCCL_LOG_INFO, "probe succeeded but returned invalid fd -1"));
  EXPECT_EQ(::close(firstFd), 0);
}

// Handles expected to fail the export, such as imported ones, fail without a warning.
TEST_F(RocmwrapMicrotest, ExportPosixFdQuiet_FailedExportFailsWithoutWarning) {
  g_hipMemExportToShareableHandle = [](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                                       unsigned long long) { return hipErrorNotSupported; };

  int fd = -1;
  EXPECT_EQ(ncclCuMemExportPosixFdQuiet(&fd, nullptr), ncclUnhandledCudaError);
  EXPECT_EQ(fd, -1);
  EXPECT_TRUE(g_logged.empty());
  EXPECT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclUnhandledCudaError);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "HIP failure"));
}

// A successful export that hands back a negative fd fails before the probe, so no verdict is recorded.
TEST_F(RocmwrapMicrotest, ExportPosixFd_NegativeFdFromSuccessfulExportFails) {
  int exports = 0;
  g_hipMemExportToShareableHandle = [&exports](void* shareable, hipMemGenericAllocationHandle_t,
                                               hipMemAllocationHandleType, unsigned long long) {
    ++exports;
    *static_cast<int*>(shareable) = -1;
    return hipSuccess;
  };

  int fd = 0;
  EXPECT_EQ(ncclCuMemExportPosixFdQuiet(&fd, nullptr), ncclSystemError);
  EXPECT_EQ(fd, -1);
  EXPECT_TRUE(g_logged.empty());
  EXPECT_EQ(ncclCuMemExportPosixFd(&fd, nullptr), ncclSystemError);
  EXPECT_EQ(fd, -1);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "invalid fd"));
  EXPECT_EQ(exports, 2);
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown);
}

// The quiet variant still hands out a dup of a runtime-cached fd, never the runtime's own.
TEST_F(RocmwrapMicrotest, ExportPosixFdQuiet_CachedFdRuntimeHandsOutADup) {
  const int runtimeFd = ::dup(STDERR_FILENO);
  ASSERT_GE(runtimeFd, 0);
  g_hipMemExportToShareableHandle = [runtimeFd](void* shareable, hipMemGenericAllocationHandle_t,
                                                hipMemAllocationHandleType, unsigned long long) {
    *static_cast<int*>(shareable) = runtimeFd;
    return hipSuccess;
  };
  SetFdLink(DmabufLinkForms()[0]);

  int fd = -1;
  ASSERT_EQ(ncclCuMemExportPosixFdQuiet(&fd, nullptr), ncclSuccess);
  EXPECT_NE(fd, runtimeFd);
  EXPECT_EQ(::close(fd), 0);
  EXPECT_NE(::fcntl(runtimeFd, F_GETFD), -1) << "the runtime's own fd must not be closed";
  EXPECT_EQ(::close(runtimeFd), 0);
}

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
// --- ncclCuMemGetDmaBufFd: the same workaround for address-range DMA-BUF exports.

namespace {
// Counts retains and releases, failing the retain for memory that is not a cuMem allocation.
struct RetainLog {
  int retains = 0, releases = 0;
  void Install(bool cuMem) {
    g_hipMemRetainAllocationHandle = [this, cuMem](hipMemGenericAllocationHandle_t* h, void*) {
      if (!cuMem) return hipErrorInvalidValue;
      ++retains;
      *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
      return hipSuccess;
    };
    g_hipMemRelease = [this](hipMemGenericAllocationHandle_t) {
      ++releases;
      return hipSuccess;
    };
  }
};

// Every range export returns fd, as a runtime that caches it does.
void ExportAlways(int fd, int* exports) {
  g_hipMemGetHandleForAddressRange = [fd, exports](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType,
                                                   unsigned long long) {
    ++*exports;
    *static_cast<int*>(handle) = fd;
    return hipSuccess;
  };
}

// Every range export returns a new fd, recorded in handedOut.
void ExportFresh(std::vector<int>* handedOut) {
  g_hipMemGetHandleForAddressRange = [handedOut](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType,
                                                 unsigned long long) {
    const int fd = ::dup(STDERR_FILENO);
    handedOut->push_back(fd);
    *static_cast<int*>(handle) = fd;
    return fd < 0 ? hipErrorOutOfMemory : hipSuccess;
  };
}
}  // namespace

const hipDeviceptr_t kRangePtr = reinterpret_cast<hipDeviceptr_t>(0x200000);

// The double export also answers for a runtime that caches cuMem range exports: a dup, the runtime's fd kept open.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_CachedCuMemFdIsHandedOutAsADup) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  const int runtimeFd = ::dup(STDERR_FILENO);
  ASSERT_GE(runtimeFd, 0);
  int exports = 0;
  ExportAlways(runtimeFd, &exports);
  SetFdLink(DmabufLinkForms()[0]);

  int fd = -1;
  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  EXPECT_EQ(exports, 2);
  EXPECT_NE(fd, runtimeFd);
  EXPECT_NE(::fcntl(fd, F_GETFD) & FD_CLOEXEC, 0);
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdCached);
  EXPECT_EQ(::close(fd), 0);

  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  EXPECT_EQ(exports, 3) << "the probe repeated instead of reusing its verdict";
  EXPECT_NE(fd, runtimeFd);
  EXPECT_EQ(::close(fd), 0);
  EXPECT_NE(::fcntl(runtimeFd, F_GETFD), -1) << "the runtime's own fd must not be closed";
  EXPECT_EQ(retain.retains, retain.releases);
  EXPECT_EQ(::close(runtimeFd), 0);
}

// A runtime that mints an fd per export is probed once, and the probe's own fd is closed.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_FreshCuMemFdRuntimeIsProbedOnlyOnce) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  std::vector<int> handedOut;
  ExportFresh(&handedOut);

  int fd = -1;
  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  ASSERT_EQ(handedOut.size(), 2u);
  EXPECT_EQ(fd, handedOut[0]);
  EXPECT_EQ(::fcntl(handedOut[1], F_GETFD), -1) << "the probe's second fd was not closed";
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdFresh);
  EXPECT_EQ(::close(fd), 0);

  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  ASSERT_EQ(handedOut.size(), 3u);
  EXPECT_EQ(fd, handedOut[2]);
  EXPECT_EQ(::close(fd), 0);
  EXPECT_EQ(retain.retains, retain.releases);
}

// A POSIX export's verdict holds for range exports, which return the same cached fd.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_SharesThePosixExportVerdict) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  const int runtimeFd = ::dup(STDERR_FILENO);
  ASSERT_GE(runtimeFd, 0);
  g_hipMemExportToShareableHandle = [runtimeFd](void* shareable, hipMemGenericAllocationHandle_t,
                                                hipMemAllocationHandleType, unsigned long long) {
    *static_cast<int*>(shareable) = runtimeFd;
    return hipSuccess;
  };
  int exports = 0;
  ExportAlways(runtimeFd, &exports);
  SetFdLink(DmabufLinkForms()[1]);

  int posixFd = -1;
  ASSERT_EQ(ncclCuMemExportPosixFd(&posixFd, nullptr), ncclSuccess);
  int fd = -1;
  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  EXPECT_EQ(exports, 1) << "a recorded verdict needs no probe";
  EXPECT_NE(fd, runtimeFd);
  EXPECT_NE(fd, posixFd);
  EXPECT_EQ(::close(fd), 0);
  EXPECT_EQ(::close(posixFd), 0);
  EXPECT_EQ(::close(runtimeFd), 0);
}

// Memory that is not a cuMem allocation gets a fresh fd from every runtime: the caller's own, with no verdict.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_NonCuMemFdIsHandedOutAsIs) {
  RetainLog retain;
  retain.Install(/*cuMem=*/false);
  for (int verdict : {cuMemExportFdUnknown, cuMemExportFdFresh, cuMemExportFdCached}) {
    SCOPED_TRACE(verdict);
    cuMemExportFdBehaviour.store(verdict);
    std::vector<int> handedOut;
    ExportFresh(&handedOut);

    int fd = -1;
    ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
    ASSERT_EQ(handedOut.size(), 1u);
    EXPECT_EQ(fd, handedOut[0]);
    EXPECT_EQ(cuMemExportFdBehaviour.load(), verdict);
    EXPECT_EQ(::close(fd), 0);
  }
  EXPECT_EQ(retain.releases, 0);
}

// The export's error and flags reach the caller unchanged, and a successful export without an fd fails.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_PassesErrorsThroughAndRejectsANegativeFd) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  std::vector<unsigned long long> flagsSeen;
  hipError_t result = hipErrorNotSupported;
  g_hipMemGetHandleForAddressRange = [&flagsSeen, &result](void* handle, hipDeviceptr_t ptr, size_t size,
                                                           hipMemRangeHandleType type, unsigned long long flags) {
    EXPECT_EQ(ptr, kRangePtr);
    EXPECT_EQ(size, 8192u);
    EXPECT_EQ(type, hipMemRangeHandleTypeDmaBufFd);
    flagsSeen.push_back(flags);
    *static_cast<int*>(handle) = -1;
    return result;
  };

  int fd = 7;
  EXPECT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 8192, 5), hipErrorNotSupported);
  EXPECT_EQ(fd, -1);
  result = hipSuccess;
  fd = 7;
  EXPECT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 8192, 5), hipErrorInvalidValue);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(flagsSeen, std::vector<unsigned long long>({5, 5}));
  EXPECT_EQ(retain.retains, 0);
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown);
}

// Retaining a hipMalloc pointer segfaults before HIP 7.14, so legacy memory is classified without a retain.
TEST_F(RocmwrapMicrotest, IsCuMemPtr_LegacyMemoryIsNeverRetained) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  g_hipPointerGetAttribute = ForceLegacyIpcCapable();
  EXPECT_FALSE(ncclIsCuMemPtr(kRangePtr));
  EXPECT_EQ(retain.retains, 0);

  cuMemExportFdBehaviour.store(cuMemExportFdCached);
  std::vector<int> handedOut;
  ExportFresh(&handedOut);
  int fd = -1;
  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  ASSERT_EQ(handedOut.size(), 1u);
  EXPECT_EQ(fd, handedOut[0]);
  EXPECT_EQ(retain.retains, 0);
  EXPECT_EQ(::close(fd), 0);
}

// ROCm 7.0.1 answers the legacy query with hipErrorNotSupported for hipMalloc and VMM memory alike, and its retain
// segfaults on hipMalloc memory, so an unanswered query never leads to a retain. The export goes out undup'd.
TEST_F(RocmwrapMicrotest, IsCuMemPtr_UnsupportedLegacyQueryNeverRetains) {
  for (bool vmm : {false, true}) {
    SCOPED_TRACE(vmm ? "VMM" : "hipMalloc");
    int retains = 0;
    g_hipMemRetainAllocationHandle = [&retains, vmm](hipMemGenericAllocationHandle_t* h, void*) {
      ++retains;
      if (!vmm) ADD_FAILURE() << "retain of a hipMalloc pointer segfaults on ROCm 7.0.1";
      *h = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x1);
      return hipSuccess;
    };
    g_hipMemRelease = [](hipMemGenericAllocationHandle_t) { return hipSuccess; };
    g_hipPointerGetAttribute = [](void* data, hipPointer_attribute, hipDeviceptr_t) {
      *static_cast<int*>(data) = 0;
      return hipErrorNotSupported;
    };
    EXPECT_FALSE(ncclIsCuMemPtr(kRangePtr));

    cuMemExportFdBehaviour.store(cuMemExportFdCached);
    std::vector<int> handedOut;
    ExportFresh(&handedOut);
    int fd = -1;
    ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
    ASSERT_EQ(handedOut.size(), 1u);
    EXPECT_EQ(fd, handedOut[0]);
    EXPECT_EQ(::close(fd), 0);
    EXPECT_EQ(retains, 0);
  }
}

// A failed repeat export means the first fd is the caller's, and records no verdict.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_FailedProbeExportHandsOutTheFirstFd) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  int exports = 0;
  const int firstFd = ::dup(STDERR_FILENO);
  ASSERT_GE(firstFd, 0);
  g_hipMemGetHandleForAddressRange = [&exports, firstFd](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType,
                                                         unsigned long long) {
    if (exports++ == 0) {
      *static_cast<int*>(handle) = firstFd;
      return hipSuccess;
    }
    return hipErrorOutOfMemory;
  };

  int fd = -1;
  ASSERT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  EXPECT_EQ(fd, firstFd);
  EXPECT_EQ(exports, 2);
  EXPECT_FALSE(Logged(NCCL_LOG_WARN, ""));
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown);
  EXPECT_EQ(::close(firstFd), 0);
}

// A repeat range export that succeeds without an fd fails the export and records no verdict.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_ProbeExportWithoutAnFdFailsAndRecordsNoVerdict) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  int exports = 0;
  const int firstFd = ::dup(STDERR_FILENO);
  ASSERT_GE(firstFd, 0);
  g_hipMemGetHandleForAddressRange = [&exports, firstFd](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType,
                                                         unsigned long long) {
    *static_cast<int*>(handle) = exports++ == 0 ? firstFd : -1;
    return hipSuccess;
  };

  int fd = 7;
  EXPECT_EQ(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipErrorInvalidValue);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(exports, 2);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "probe succeeded but returned invalid fd -1"));
  EXPECT_NE(::fcntl(firstFd, F_GETFD), -1) << "the first fd may be the runtime's and must stay open";
  EXPECT_EQ(cuMemExportFdBehaviour.load(), cuMemExportFdUnknown);
  EXPECT_EQ(retain.retains, retain.releases);
  EXPECT_EQ(::close(firstFd), 0);
}

// A cached fd that no longer names a dmabuf fails the export instead of being shared.
TEST_F(RocmwrapMicrotest, GetDmaBufFd_StaleCachedFdFails) {
  RetainLog retain;
  retain.Install(/*cuMem=*/true);
  const int runtimeFd = ::dup(STDERR_FILENO);
  ASSERT_GE(runtimeFd, 0);
  int exports = 0;
  ExportAlways(runtimeFd, &exports);
  SetFdLink("/dev/pts/0");

  int fd = 0;
  EXPECT_NE(ncclCuMemGetDmaBufFd(&fd, kRangePtr, 4096, 0), hipSuccess);
  EXPECT_EQ(fd, -1);
  EXPECT_TRUE(Logged(NCCL_LOG_WARN, "stale runtime-cached fd"));
  EXPECT_NE(::fcntl(runtimeFd, F_GETFD), -1);
  EXPECT_EQ(::close(runtimeFd), 0);
}

// Only a range from the start of its mapping and inside it, as with one handle of a reservation that holds several.
TEST_F(RocmwrapMicrotest, RangeStartsMapping_OnlyFromTheMappingStartAndInsideIt) {
  const uintptr_t mapping = 0x400000;
  const size_t mappingSize = 0x200000;
  hipError_t result = hipSuccess;
  g_hipMemGetAddressRange = [&](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
    if (result != hipSuccess) return result;
    EXPECT_GE(reinterpret_cast<uintptr_t>(ptr), mapping);
    EXPECT_LT(reinterpret_cast<uintptr_t>(ptr), mapping + mappingSize);
    *base = reinterpret_cast<hipDeviceptr_t>(mapping);
    *size = mappingSize;
    return hipSuccess;
  };
  const auto at = [](uintptr_t p) { return reinterpret_cast<hipDeviceptr_t>(p); };

  EXPECT_TRUE(ncclCuMemRangeStartsMapping(at(mapping), mappingSize));
  EXPECT_TRUE(ncclCuMemRangeStartsMapping(at(mapping), 4096));
  EXPECT_FALSE(ncclCuMemRangeStartsMapping(at(mapping + 4096), 4096)) << "interior buffer";
  EXPECT_FALSE(ncclCuMemRangeStartsMapping(at(mapping), mappingSize + 4096)) << "runs into the next handle";
  result = hipErrorInvalidValue;
  EXPECT_FALSE(ncclCuMemRangeStartsMapping(at(mapping), 4096)) << "failed range query";
}
#endif

// Only the two dmabuf link forms count, not a live link to anything else.
TEST_F(RocmwrapMicrotest, FdIsDmabuf_AcceptsOnlyDmabufLinks) {
  for (const std::string& link : DmabufLinkForms()) {
    SetFdLink(link);
    EXPECT_TRUE(ncclFdIsDmabuf(3)) << link;
  }
  for (const char* link : {"/dev/pts/0", "pipe:[4242]", "anon_inode:[eventfd]", "/dmabuf", "anon_inode:dmabu"}) {
    SetFdLink(link);
    EXPECT_FALSE(ncclFdIsDmabuf(3)) << link;
  }
  g_readlink = [](const char*, char*, size_t) -> ssize_t { return -1; };
  EXPECT_FALSE(ncclFdIsDmabuf(3)) << "unreadable link";
}

// After the main thread exits only /proc/thread-self/fd resolves. A kernel without
// thread-self still resolves /proc/self/fd.
TEST_F(RocmwrapMicrotest, FdIsDmabuf_ResolvesThroughTheCallingThread) {
  for (const std::string resolves : {"/proc/thread-self/fd/3", "/proc/self/fd/3"}) {
    SCOPED_TRACE(resolves);
    std::vector<std::string> asked;
    g_readlink = [&asked, resolves](const char* path, char* buf, size_t len) -> ssize_t {
      asked.emplace_back(path);
      if (resolves != path) {
        errno = ENOENT;
        return -1;
      }
      std::snprintf(buf, len, "%s", "/dmabuf:nccl-export");
      return (ssize_t)std::strlen("/dmabuf:nccl-export");
    };
    EXPECT_TRUE(ncclFdIsDmabuf(3));
    ASSERT_FALSE(asked.empty());
    EXPECT_EQ(asked.front(), "/proc/thread-self/fd/3");
  }
}

// pthread_once state is process-wide, so check the once-only behaviour in a forked child.
TEST_F(RocmwrapMicrotest, LibraryInit_RunsInitOnceAndReturnsItsResult) {
  EXPECT_EXIT(
    {
      int majorQueries = 0;
      g_hsaSystemGetInfo = [&majorQueries](hsa_system_info_t attribute, void* value) {
        if (attribute == HSA_SYSTEM_INFO_VERSION_MAJOR) ++majorQueries;
        *static_cast<uint16_t*>(value) = 1;
        return attribute == HSA_SYSTEM_INFO_VERSION_MINOR ? HSA_STATUS_ERROR : HSA_STATUS_SUCCESS;
      };
      ncclResult_t first = rocmLibraryInit();
      ncclResult_t second = rocmLibraryInit();
      bool ok = first == ncclSystemError && second == ncclSystemError && majorQueries == 1;
      std::exit(ok ? 0 : 1);
    },
    ::testing::ExitedWithCode(0), "");
}
