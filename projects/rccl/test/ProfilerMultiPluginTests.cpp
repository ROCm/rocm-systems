/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/


// Each profiler gets only its requested events, with its own contexts and parent handles.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>

#include <filesystem>
#include <string>

#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/ScopedEnvVar.hpp"
#include "nccl_common.h"
#include "nccl_profiler.h"

namespace RcclUnitTesting {
namespace {

constexpr int kPlugins = 2;
constexpr int kRanks = 2;
constexpr char kSkipFileEnv[] = "RCCL_UT_MULTI_PROFILER_SKIP_FILE";

struct PluginCopy {
  std::string path;
  void* library = nullptr;

  ~PluginCopy() {
    if (library) dlclose(library);
    if (!path.empty()) unlink(path.c_str());
  }
};

struct CollectiveResources {
  ncclComm_t comms[kRanks] = {};
  hipStream_t streams[kRanks] = {};
  float* buffers[kRanks] = {};
  bool completed = false;

  ~CollectiveResources() {
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(hipSetDevice(rank), hipSuccess);
      if (comms[rank]) {
        EXPECT_EQ(completed ? ncclCommDestroy(comms[rank]) : ncclCommAbort(comms[rank]), ncclSuccess);
      }
      if (streams[rank]) EXPECT_EQ(hipStreamDestroy(streams[rank]), hipSuccess);
      if (buffers[rank]) EXPECT_EQ(hipFree(buffers[rank]), hipSuccess);
    }
  }
};

void CheckPlugins(int collectiveSlot) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < kRanks) {
    SkipOrHandToParent(kSkipFileEnv, "requires at least 2 GPUs");
    return;
  }
  std::error_code error;
  const auto source = std::filesystem::read_symlink("/proc/self/exe", error).parent_path() /
                      RCCL_TEST_PROFILER_MULTI_NAME;
  ASSERT_FALSE(error) << error.message();

  // Separate files prevent dlopen from deduplicating the two plugin instances.
  PluginCopy plugins[kPlugins];
  std::string list;
  for (int slot = 0; slot < kPlugins; ++slot) {
    char name[] = "/tmp/rccl_profiler_multi_XXXXXX";
    const int descriptor = mkstemp(name);
    ASSERT_GE(descriptor, 0);
    plugins[slot].path = name;
    ASSERT_EQ(close(descriptor), 0);
    ASSERT_TRUE(std::filesystem::copy_file(source, plugins[slot].path,
                                          std::filesystem::copy_options::overwrite_existing, error))
        << source << ": " << error.message();
    plugins[slot].library = dlopen(plugins[slot].path.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(plugins[slot].library, nullptr) << dlerror();
    const auto setMask = reinterpret_cast<void (*)(int)>(dlsym(plugins[slot].library, "rcclMultiProfSetMask"));
    ASSERT_NE(setMask, nullptr) << dlerror();
    setMask(slot == collectiveSlot ? ncclProfileCollApi : ncclProfileGroupApi);
    list += (slot ? "," : "") + plugins[slot].path;
  }
  ScopedEnvVar profilerPlugins("NCCL_PROFILER_PLUGIN", list.c_str());

  {
    CollectiveResources resources;
    constexpr size_t kCount = 1024;
    ASSERT_EQ(ncclCommInitAll(resources.comms, kRanks, nullptr), ncclSuccess);
    for (int rank = 0; rank < kRanks; ++rank) {
      ASSERT_EQ(hipSetDevice(rank), hipSuccess);
      ASSERT_EQ(hipStreamCreate(&resources.streams[rank]), hipSuccess);
      ASSERT_EQ(hipMalloc(&resources.buffers[rank], kCount * sizeof(float)), hipSuccess);
      ASSERT_EQ(hipMemset(resources.buffers[rank], 0, kCount * sizeof(float)), hipSuccess);
    }
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(ncclAllReduce(resources.buffers[rank], resources.buffers[rank], kCount, ncclFloat, ncclSum,
                             resources.comms[rank], resources.streams[rank]), ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    for (int rank = 0; rank < kRanks; ++rank) {
      ASSERT_EQ(hipSetDevice(rank), hipSuccess);
      ASSERT_EQ(hipStreamSynchronize(resources.streams[rank]), hipSuccess);
    }
    resources.completed = true;
  }

  for (int slot = 0; slot < kPlugins; ++slot) {
    const auto initCount = reinterpret_cast<int (*)()>(dlsym(plugins[slot].library, "rcclMultiProfInitCount"));
    const auto seenTypes = reinterpret_cast<uint64_t (*)()>(dlsym(plugins[slot].library, "rcclMultiProfSeenTypes"));
    const auto wrongHandles = reinterpret_cast<int (*)()>(dlsym(plugins[slot].library, "rcclMultiProfWrongHandles"));
    ASSERT_NE(initCount, nullptr) << dlerror();
    ASSERT_NE(seenTypes, nullptr) << dlerror();
    ASSERT_NE(wrongHandles, nullptr) << dlerror();
    SCOPED_TRACE(slot);
    EXPECT_EQ(initCount(), kRanks);
    const uint64_t expected = slot == collectiveSlot ? ncclProfileCollApi | ncclProfileGroupApi : ncclProfileGroupApi;
    EXPECT_EQ(seenTypes(), expected);
    EXPECT_EQ(wrongHandles(), 0);
  }
}

void RunIsolated(const std::string& name, int collectiveSlot) {
  const std::string skipFile = "/tmp/rccl_ut_multi_profiler_skip_" + std::to_string(getpid());
  std::remove(skipFile.c_str());
  RUN_ISOLATED_TEST_WITH_ENV(name, [collectiveSlot]() { CheckPlugins(collectiveSlot); },
                            {{kSkipFileEnv, skipFile}});
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) GTEST_SKIP() << reason;
}

}  // namespace

// Isolated because profiler plugins are loaded once per process.
TEST(ProfilerMultiPlugin, EachListedPluginGetsItsOwnEvents) {
  RunIsolated("ProfilerMultiPlugin.EachListedPluginGetsItsOwnEvents", 0);
}

TEST(ProfilerMultiPlugin, SecondPluginGetsItsOwnChildEvents) {
  RunIsolated("ProfilerMultiPlugin.SecondPluginGetsItsOwnChildEvents", 1);
}

}  // namespace RcclUnitTesting
