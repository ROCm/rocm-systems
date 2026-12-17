/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// External GIN v15 / RMA v17 plugins (plugin/gin_rma_latest_plugin.cpp) must load and init, and ncclCommAbort must
// interrupt a connect() that blocks inside comm init.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <errno.h>
#include <semaphore.h>
#include <time.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>

#include "common/GpuCountProbe.hpp"
#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "nccl_device/host.h"
#include "plugin/gin_rma_test_plugin_state.h"

namespace RcclUnitTesting {
namespace {

// MAX_STR_LEN in src/plugin/plugin_open.cc: a longer plugin path is truncated and never loads.
constexpr size_t kPluginPathLimit = 255;

class ScopedTempFile {
 public:
  explicit ScopedTempFile(const char* pathTemplate) : path_(pathTemplate) {
    int fd = mkstemp(path_.data());
    if (fd >= 0) {
      valid_ = true;
      close(fd);
    }
  }

  ~ScopedTempFile() {
    if (valid_) {
      unlink(path_.c_str());
    }
  }

  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;

  bool valid() const { return valid_; }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
  bool valid_ = false;
};

int countLines(const std::string& path) {
  std::ifstream f(path);
  int count = 0;
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty()) {
      ++count;
    }
  }
  return count;
}

// In the build tree the plugin sits beside the test binary; in an install it is in the library directory.
std::string latestPluginPath() {
  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) {
    return "";
  }
  const std::filesystem::path dir = exe.parent_path();
  const std::filesystem::path candidates[] = {
    dir / RCCL_TEST_GIN_RMA_LATEST_PLUGIN_NAME,
    dir.parent_path() / RCCL_TEST_INSTALL_LIBDIR / RCCL_TEST_GIN_RMA_LATEST_PLUGIN_NAME,
  };
  for (const std::filesystem::path& candidate : candidates) {
    std::error_code existsEc;
    if (std::filesystem::exists(candidate, existsEc)) {
      return candidate.string();
    }
  }
  return "";
}

// Call before RUN_ISOLATED_TEST: the parent scores a GTEST_SKIP inside the isolated child as a pass.
std::string skipReason(bool usesLatestPlugin) {
  // The re-exec'd child runs the TEST body again on its way into RUN_ISOLATED_TEST; the parent has checked.
  if (getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr) {
    return "";
  }
  const int gpus = gpuCountViaFreshImage();
  if (gpus != kGpuCountProbeFailed && gpus < 1) {
    return "requires at least one GPU";
  }
  if (usesLatestPlugin) {
    const std::string path = latestPluginPath();
    if (path.size() >= kPluginPathLimit) {
      return "plugin path exceeds the " + std::to_string(kPluginPathLimit) + " byte plugin path limit: " + path;
    }
  }
  return "";
}

// Points RCCL at a plugin that appends a line to the first file in init() and to the second in finalize().
using PluginEnvSetter = std::function<void(const std::string& initFile, const std::string& finalizeFile)>;

// Runs a single-rank comm init and destroy after setEnv(); the plugin must be initialized and finalized once.
void expectPluginInitializedOnce(const std::string& plugin, const PluginEnvSetter& setEnv) {
  int deviceCount = 0;
  ASSERT_EQ(hipGetDeviceCount(&deviceCount), hipSuccess);
  ASSERT_GE(deviceCount, 1) << "no GPU visible in the isolated child";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  ScopedTempFile initFile("/tmp/rccl_gin_rma_plugin_init_XXXXXX");
  ScopedTempFile finalizeFile("/tmp/rccl_gin_rma_plugin_fin_XXXXXX");
  ASSERT_TRUE(initFile.valid());
  ASSERT_TRUE(finalizeFile.valid());
  setEnv(initFile.path(), finalizeFile.path());
  if (::testing::Test::HasFatalFailure()) {
    return;
  }

  ncclUniqueId id;
  ASSERT_EQ(ncclGetUniqueId(&id), ncclSuccess);
  ncclComm_t comm = nullptr;
  ASSERT_EQ(ncclCommInitRank(&comm, 1, id, 0), ncclSuccess);
  ASSERT_EQ(ncclCommDestroy(comm), ncclSuccess);

  EXPECT_EQ(countLines(initFile.path()), 1) << plugin << " was not loaded and initialized";
  EXPECT_EQ(countLines(finalizeFile.path()), 1) << plugin << " reporting no devices must be finalized after init";
}

// Loads the latest plugin as the external GIN ("GIN") or RMA ("RMA") plugin of a single-rank comm.
void expectLatestPluginInitialized(const char* kind) {
  const std::string path = latestPluginPath();
  ASSERT_FALSE(path.empty()) << "test plugin " << RCCL_TEST_GIN_RMA_LATEST_PLUGIN_NAME
                             << " not found beside the test binary or in ../" << RCCL_TEST_INSTALL_LIBDIR;
  ASSERT_LT(path.size(), kPluginPathLimit) << "plugin path exceeds the plugin path limit: " << path;

  const std::string k(kind);
  auto setEnv = [&](const std::string& initFile, const std::string& finalizeFile) {
    ASSERT_EQ(setenv(("RCCL_TEST_" + k + "_LATEST_INIT_FILE").c_str(), initFile.c_str(), 1), 0);
    ASSERT_EQ(setenv(("RCCL_TEST_" + k + "_LATEST_FINALIZE_FILE").c_str(), finalizeFile.c_str(), 1), 0);
    ASSERT_EQ(unsetenv("NCCL_GIN_PLUGIN"), 0);
    ASSERT_EQ(unsetenv("NCCL_RMA_PLUGIN"), 0);
    ASSERT_EQ(setenv(("NCCL_" + k + "_PLUGIN").c_str(), path.c_str(), 1), 0);
    ASSERT_EQ(setenv("NCCL_GIN_ENABLE", "1", 1), 0);
  };
  expectPluginInitializedOnce(k + " plugin exporting only the newest API symbol", setEnv);
}

constexpr int kRanks = 2;
constexpr int kBlockedConnectTimeoutMs = 30000;
// Every rank blocks in connect() within seconds; this only stops a hung init from hanging the test.
constexpr int kBlockedByDeadlineSeconds = 60;
// Names the file a child hands its skip reason to, since a GTEST_SKIP in an isolated child scores as a pass.
constexpr char kSkipFileEnv[] = "RCCL_UT_GIN_RMA_ABORT_SKIP_FILE";
// Set to 1 where cuMem works, so a comm without the device API fails the test instead of skipping it.
constexpr char kRequireEnv[] = "RCCL_TEST_GIN_RMA_ABORT_REQUIRE";
// Neither proxy reaches the plugin without symmetric memory, which needs cuMem.
constexpr char kNoDeviceApi[] = "no device API support (cuMem off), so no GIN/RMA proxy connects through the plugin";

// dlopen()s the plugin before RCCL does, so both share one copy of its state and it outlives RCCL's dlclose().
class ScopedPlugin {
 public:
  explicit ScopedPlugin(const std::string& path) : path_(path) {
    handle_ = dlopen(path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle_ != nullptr) {
      state_ = static_cast<RcclTestGinRmaPluginState*>(dlsym(handle_, RCCL_TEST_GIN_RMA_PLUGIN_STATE));
    }
  }

  ~ScopedPlugin() {
    if (handle_ != nullptr) {
      dlclose(handle_);
    }
  }

  ScopedPlugin(const ScopedPlugin&) = delete;
  ScopedPlugin& operator=(const ScopedPlugin&) = delete;

  const std::string& path() const { return path_; }
  RcclTestGinRmaPluginState* state() const { return state_; }

 private:
  std::string path_;
  void* handle_ = nullptr;
  RcclTestGinRmaPluginState* state_ = nullptr;
};

// One LSA team per rank and cross-NIC reach let both proxies connect through the plugin; the GIN proxy needs cuMem.
// One GIN connection and proxy thread keep it to one GIN connect per init thread, which the plugin relies on.
void usePlugin(const ScopedPlugin& plugin) {
  ASSERT_NE(plugin.state(), nullptr) << "could not load " << plugin.path() << ": " << dlerror();
  *plugin.state() = RcclTestGinRmaPluginState{};
  plugin.state()->rmaDevices = 1;
  ASSERT_EQ(unsetenv("NCCL_GIN_PLUGIN"), 0);
  ASSERT_EQ(setenv("NCCL_RMA_PLUGIN", plugin.path().c_str(), 1), 0);
  ASSERT_EQ(setenv("NCCL_LSA_TEAM_SIZE", "1", 1), 0);
  ASSERT_EQ(setenv("NCCL_CROSS_NIC", "1", 1), 0);
  ASSERT_EQ(setenv("NCCL_CUMEM_ENABLE", "1", 1), 0);
  ASSERT_EQ(setenv("NCCL_GIN_NCONNECTIONS", "1", 1), 0);
  ASSERT_EQ(setenv("NCCL_GIN_PROXY_NTHREADS", "1", 1), 0);
}

void keepFirstError(ncclResult_t& first, ncclResult_t res) {
  if (first == ncclSuccess && res != ncclSuccess && res != ncclInProgress) {
    first = res;
  }
}

// One comm per GPU; rmaEagerInit connects the RMA proxy, and so the plugin, inside comm init.
ncclResult_t initRanks(ncclComm_t (&comms)[kRanks], int blocking) {
  ncclUniqueId id;
  ncclResult_t res = ncclGetUniqueId(&id);
  if (res != ncclSuccess) {
    return res;
  }
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = blocking;
  config.numRmaCtx = 1;
  config.rmaEagerInit = 1;
  res = ncclGroupStart();
  if (res != ncclSuccess) {
    return res;
  }
  ncclResult_t first = ncclSuccess;
  for (int r = 0; r < kRanks && first == ncclSuccess; r++) {
    if (hipSetDevice(r) != hipSuccess) {
      first = ncclUnhandledCudaError;
    } else {
      // An error here also fails the group, so ncclGroupEnd releases the comms queued so far.
      keepFirstError(first, ncclCommInitRankConfig(&comms[r], kRanks, id, r, &config));
    }
  }
  keepFirstError(first, ncclGroupEnd());
  return first;
}

void abortRanks(ncclComm_t (&comms)[kRanks]) {
  for (ncclComm_t& comm : comms) {
    if (comm != nullptr) {
      ncclCommAbort(comm);
      comm = nullptr;
    }
  }
}

// Finalizes and destroys every comm, and returns the first error.
ncclResult_t destroyRanks(ncclComm_t (&comms)[kRanks]) {
  ncclResult_t first = ncclGroupStart();
  if (first == ncclSuccess) {
    for (ncclComm_t comm : comms) {
      keepFirstError(first, ncclCommFinalize(comm));
    }
    keepFirstError(first, ncclGroupEnd());
  }
  for (ncclComm_t& comm : comms) {
    keepFirstError(first, ncclCommDestroy(comm));
    comm = nullptr;
  }
  return first;
}

// Inits the comms. False, comms released, on an init or query error (fails) or without the device API (skips, or
// fails if kRequireEnv=1).
bool initRanksWithDeviceApi(ncclComm_t (&comms)[kRanks]) {
  const ncclResult_t res = initRanks(comms, /*blocking=*/1);
  if (res != ncclSuccess) {
    ADD_FAILURE() << "comm init failed: " << ncclGetErrorString(res);
    abortRanks(comms);
    return false;
  }
  bool supported = true;
  ncclResult_t query = ncclSuccess;
  for (ncclComm_t comm : comms) {
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    keepFirstError(query, ncclCommQueryProperties(comm, &props));
    supported = supported && props.deviceApiSupport;
  }
  if (query == ncclSuccess && supported) {
    return true;
  }
  abortRanks(comms);
  const char* require = getenv(kRequireEnv);
  if (query != ncclSuccess) {
    ADD_FAILURE() << "ncclCommQueryProperties failed: " << ncclGetErrorString(query);
  } else if (require != nullptr && strcmp(require, "1") == 0) {
    ADD_FAILURE() << kNoDeviceApi << ", but " << kRequireEnv << "=1 requires it";
  } else {
    SkipOrHandToParent(kSkipFileEnv, kNoDeviceApi);
  }
  return false;
}

// Waits until every rank's connect() blocks; the deadline only guards against a hang.
bool waitForBlockedConnects(RcclTestGinRmaPluginState& s) {
  timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += kBlockedByDeadlineSeconds;
  for (int r = 0; r < kRanks; r++) {
    int rc = 0;
    do {
      rc = sem_timedwait(&s.connectBlocked, &deadline);
    } while (rc != 0 && errno == EINTR);
    if (rc != 0) {
      return false;
    }
  }
  return true;
}

// ncclCommAbort must reach a v17 plugin blocked in a connect() from RCCL's GIN or RMA proxy during comm init.
void expectAbortInterruptsBlockedConnect(bool inRmaProxy) {
  int deviceCount = 0;
  if (hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount < kRanks) {
    SkipOrHandToParent(kSkipFileEnv, "requires " + std::to_string(kRanks) + " GPUs");
    return;
  }
  const std::string path = latestPluginPath();
  ASSERT_FALSE(path.empty()) << "test plugin " << RCCL_TEST_GIN_RMA_LATEST_PLUGIN_NAME << " not found";
  ScopedPlugin plugin(path);
  ASSERT_NO_FATAL_FAILURE(usePlugin(plugin));
  RcclTestGinRmaPluginState& s = *plugin.state();

  // A plain init first settles the skip, so the blocked init below must reach the plugin on every rank.
  ncclComm_t comms[kRanks] = {};
  if (!initRanksWithDeviceApi(comms)) {
    return;
  }
  ASSERT_EQ(destroyRanks(comms), ncclSuccess);

  s.ginProxyConnect = 0;
  s.rmaProxyConnect = 0;
  if (inRmaProxy) {
    s.blockRmaProxyConnect = 1;
  } else {
    s.blockGinProxyConnect = 1;
  }
  s.connectTimeoutMs = kBlockedConnectTimeoutMs;
  ASSERT_EQ(sem_init(&s.connectBlocked, 0, 0), 0);
  const ncclResult_t initRes = initRanks(comms, /*blocking=*/0);
  if (initRes != ncclSuccess) {
    abortRanks(comms);
    sem_destroy(&s.connectBlocked);
    FAIL() << "nonblocking comm init failed: " << ncclGetErrorString(initRes);
  }
  if (!waitForBlockedConnects(s)) {
    for (int r = 0; r < kRanks; r++) {
      ncclResult_t initState = ncclInProgress;
      ncclCommGetAsyncError(comms[r], &initState);
      ADD_FAILURE() << "rank " << r << " init state: " << ncclGetErrorString(initState);
    }
    abortRanks(comms);
    sem_destroy(&s.connectBlocked);
    FAIL() << "not every rank blocked in connect() within " << kBlockedByDeadlineSeconds << " s";
  }

  const auto start = std::chrono::steady_clock::now();
  std::thread aborters[kRanks];
  ncclResult_t abortResults[kRanks];
  for (int r = 0; r < kRanks; r++) {
    aborters[r] = std::thread([&, r] { abortResults[r] = ncclCommAbort(comms[r]); });
  }
  for (std::thread& t : aborters) {
    t.join();
  }
  const auto abortMs =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  sem_destroy(&s.connectBlocked);

  for (ncclResult_t res : abortResults) {
    EXPECT_EQ(res, ncclSuccess);
  }
  EXPECT_EQ(s.ginProxyConnect, kRanks);
  EXPECT_EQ(s.rmaProxyConnect, inRmaProxy ? kRanks : 0);
  EXPECT_EQ(__atomic_load_n(&s.rmaConnectAborted, __ATOMIC_RELAXED), kRanks);
  EXPECT_EQ(__atomic_load_n(&s.rmaConnectTimedOut, __ATOMIC_RELAXED), 0);
  EXPECT_LT(abortMs, kBlockedConnectTimeoutMs / 2) << "ncclCommAbort waited for connect() to time out";
}

// Runs body in an isolated child; a skip the child hands back via kSkipFileEnv skips this test.
void runAbortTest(const std::string& name, bool inRmaProxy) {
  if (getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr) {
    RUN_ISOLATED_TEST(name, [inRmaProxy]() { expectAbortInterruptsBlockedConnect(inRmaProxy); });
    return;
  }
  if (const std::string reason = skipReason(/*usesLatestPlugin=*/true); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
  const int gpus = gpuCountViaFreshImage();
  if (gpus != kGpuCountProbeFailed && gpus < kRanks) {
    GTEST_SKIP() << "requires " << kRanks << " GPUs";
  }
  ScopedTempFile skipFile("/tmp/rccl_gin_rma_skip_XXXXXX");
  ASSERT_TRUE(skipFile.valid());
  RUN_ISOLATED_TEST_WITH_ENV(name, [inRmaProxy]() { expectAbortInterruptsBlockedConnect(inRmaProxy); },
                             {{kSkipFileEnv, skipFile.path()}});
  if (const std::string reason = TakeHandedSkip(skipFile.path()); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
}

}  // namespace

TEST(GinRmaPluginVersion, LoadsGinPluginV15) {
  if (const std::string reason = skipReason(/*usesLatestPlugin=*/true); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
  RUN_ISOLATED_TEST("GinRmaPluginVersion.LoadsGinPluginV15", []() { expectLatestPluginInitialized("GIN"); });
}

TEST(GinRmaPluginVersion, LoadsRmaPluginV17) {
  if (const std::string reason = skipReason(/*usesLatestPlugin=*/true); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
  RUN_ISOLATED_TEST("GinRmaPluginVersion.LoadsRmaPluginV17", []() { expectLatestPluginInitialized("RMA"); });
}

// Control: the same comm init reaches plugin/net_reload_plugin.cpp's in-binary ncclGinPlugin_v13 via the v13 loader.
TEST(GinRmaPluginVersion, LoadsLegacyRmaPluginV13) {
  if (const std::string reason = skipReason(/*usesLatestPlugin=*/false); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
  RUN_ISOLATED_TEST("GinRmaPluginVersion.LoadsLegacyRmaPluginV13", []() {
    expectPluginInitializedOnce("v13 RMA plugin", [](const std::string& initFile, const std::string& finalizeFile) {
      ASSERT_EQ(setenv("RCCL_GIN_TEST_PLUGIN_MODE", "devices_zero", 1), 0);
      ASSERT_EQ(setenv("RCCL_GIN_TEST_INIT_FILE", initFile.c_str(), 1), 0);
      ASSERT_EQ(setenv("RCCL_GIN_TEST_FINALIZE_FILE", finalizeFile.c_str(), 1), 0);
      ASSERT_EQ(unsetenv("NCCL_GIN_PLUGIN"), 0);
      ASSERT_EQ(setenv("NCCL_RMA_PLUGIN", "STATIC_PLUGIN", 1), 0);
    });
  });
}

// RCCL's GIN proxy connects first in comm init (gin_host.cc, gin_host_proxy.cc); ncclCommAbort must reach it there.
TEST(GinRmaPluginVersion, CommAbortInterruptsAConnectBlockedInTheGinProxy) {
  runAbortTest("GinRmaPluginVersion.CommAbortInterruptsAConnectBlockedInTheGinProxy", /*inRmaProxy=*/false);
}

// The RMA proxy's eager connect comes second (rma_proxy.cc), so only this test blocks it.
TEST(GinRmaPluginVersion, CommAbortInterruptsAConnectBlockedInTheRmaProxy) {
  runAbortTest("GinRmaPluginVersion.CommAbortInterruptsAConnectBlockedInTheRmaProxy", /*inRmaProxy=*/true);
}

}  // namespace RcclUnitTesting
