/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// External GIN v15 / RMA v17 plugins (plugin/gin_rma_latest_plugin.cpp) must load and init.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

#include "common/GpuCountProbe.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"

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

}  // namespace RcclUnitTesting
