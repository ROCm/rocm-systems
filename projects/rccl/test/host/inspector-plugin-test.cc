/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for test/common/InspectorPlugin.hpp: where the Inspector GPU tests find the
// plugin in a build tree and in an install, and when they skip.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "../common/InspectorPlugin.hpp"
#include "ScopedDir.h"

namespace {

using RcclUnitTesting::InspectorPluginPath;
using RcclUnitTesting::InspectorSkipReason;
namespace fs = std::filesystem;

constexpr char kName[] = "librccl-profiler-inspector.so";

void touch(const fs::path& file) {
  fs::create_directories(file.parent_path());
  std::ofstream(file) << "x";
}

// A <root>/bin/rccl-UnitTests next to <root>/<libDir>, as an install lays them out.
class InspectorPluginPathMicrotest : public ::testing::Test {
protected:
  ScopedDir root_{"inspector-plugin"};
  const fs::path exe_ = fs::path(root_.path()) / "bin" / "rccl-UnitTests";
};

TEST_F(InspectorPluginPathMicrotest, BuildPathWinsWhenItExists) {
  const fs::path built = fs::path(root_.path()) / "build" / "lib" / kName;
  touch(built);
  touch(fs::path(root_.path()) / "lib" / kName);
  EXPECT_EQ(InspectorPluginPath(built.string(), exe_, "lib", kName), built.string());
}

TEST_F(InspectorPluginPathMicrotest, InstalledCopyWhenTheBuildTreeIsGone) {
  const fs::path installed = fs::path(root_.path()) / "lib" / kName;
  touch(installed);
  EXPECT_EQ(InspectorPluginPath("/no/such/build/lib/librccl-profiler-inspector.so", exe_, "lib", kName),
            installed.string());
}

TEST_F(InspectorPluginPathMicrotest, InstalledCopyHonoursTheLibDir) {
  touch(fs::path(root_.path()) / "lib" / kName);
  const fs::path lib64 = fs::path(root_.path()) / "lib64" / kName;
  touch(lib64);
  EXPECT_EQ(InspectorPluginPath("", exe_, "lib64", kName), lib64.string());
}

// In a build tree the binary is <build>/test/rccl-UnitTests and the plugin <build>/lib/<name>, so the
// install-relative lookup still finds it after the tree is moved.
TEST_F(InspectorPluginPathMicrotest, MovedBuildTreeFoundRelativeToTheBinary) {
  const fs::path plugin = fs::path(root_.path()) / "lib" / kName;
  touch(plugin);
  const fs::path testExe = fs::path(root_.path()) / "test" / "rccl-UnitTests";
  EXPECT_EQ(InspectorPluginPath("/old/build/lib/librccl-profiler-inspector.so", testExe, "lib", kName),
            plugin.string());
}

TEST_F(InspectorPluginPathMicrotest, EmptyWhenNeitherExists) {
  EXPECT_EQ(InspectorPluginPath("/no/such/plugin.so", exe_, "lib", kName), "");
}

// Not built: both macros are "". <prefix>/lib/"" is the library directory itself, which must not count.
TEST_F(InspectorPluginPathMicrotest, EmptyWhenNotBuilt) {
  fs::create_directories(fs::path(root_.path()) / "lib");
  EXPECT_EQ(InspectorPluginPath("", exe_, "lib", ""), "");
}

TEST_F(InspectorPluginPathMicrotest, DirectoryAtThePathIsNotThePlugin) {
  fs::create_directories(fs::path(root_.path()) / "lib" / kName);
  EXPECT_EQ(InspectorPluginPath("", exe_, "lib", kName), "");
}

TEST_F(InspectorPluginPathMicrotest, UnknownExeFallsBackToNothing) {
  EXPECT_EQ(InspectorPluginPath("/no/such/plugin.so", fs::path(), "lib", kName), "");
}

TEST(InspectorPluginSkipMicrotest, ChildNeverSkips) {
  EXPECT_EQ(InspectorSkipReason(/*isolatedChild=*/true, /*pluginBuilt=*/false, 0, 2), "");
  EXPECT_EQ(InspectorSkipReason(/*isolatedChild=*/true, /*pluginBuilt=*/true, 1, 2), "");
}

TEST(InspectorPluginSkipMicrotest, NotBuiltSkips) {
  EXPECT_EQ(InspectorSkipReason(false, false, 8, 2), "Inspector plugin not built");
}

TEST(InspectorPluginSkipMicrotest, TooFewGpusSkips) {
  EXPECT_EQ(InspectorSkipReason(false, true, 1, 2), "requires 2 GPUs");
}

TEST(InspectorPluginSkipMicrotest, EnoughGpusRuns) {
  EXPECT_EQ(InspectorSkipReason(false, true, 2, 2), "");
  EXPECT_EQ(InspectorSkipReason(false, true, 8, 2), "");
}

// A failed GPU probe (-1) runs the test rather than skipping it: on a GPU node a skip would hide it.
TEST(InspectorPluginSkipMicrotest, UnknownGpuCountRuns) {
  EXPECT_EQ(InspectorSkipReason(false, true, -1, 2), "");
}

}  // namespace
