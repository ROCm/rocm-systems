/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_TEST_COMMON_INSPECTOR_PLUGIN_HPP
#define RCCL_TEST_COMMON_INSPECTOR_PLUGIN_HPP

#include <cstddef>
#include <filesystem>
#include <string>
#include <system_error>

namespace RcclUnitTesting
{
  // MAX_STR_LEN in src/plugin/plugin_open.cc: a longer NCCL_PROFILER_PLUGIN is truncated and never loads.
  constexpr size_t kProfilerPluginPathLimit = 255;

  // The Inspector plugin for the test binary at `exe`: the compiled-in build path, else the copy installed
  // in <prefix>/<libDir> for a binary in <prefix>/bin, since a packaged run has no build tree. "" if neither exists.
  inline std::string InspectorPluginPath(const std::string&           builtPath,
                                         const std::filesystem::path& exe,
                                         const std::string&           libDir,
                                         const std::string&           name)
  {
    std::error_code ec;
    if (!builtPath.empty() && std::filesystem::is_regular_file(builtPath, ec)) return builtPath;
    if (exe.empty() || name.empty()) return "";
    const std::filesystem::path installed = exe.parent_path().parent_path() / libDir / name;
    return std::filesystem::is_regular_file(installed, ec) ? installed.string() : "";
  }

  // Why an Inspector test should skip, or "" to run it. Only the parent may skip: a skip in the isolated
  // child is scored as a pass. A negative (unknown) GPU count runs the test, as does a built plugin that
  // cannot be found, which then fails in the child.
  inline std::string InspectorSkipReason(bool isolatedChild, bool pluginBuilt, int nGpus, int needGpus)
  {
    if (isolatedChild) return "";
    if (!pluginBuilt) return "Inspector plugin not built";
    if (nGpus >= 0 && nGpus < needGpus) return "requires " + std::to_string(needGpus) + " GPUs";
    return "";
  }
}  // namespace RcclUnitTesting

#endif  // RCCL_TEST_COMMON_INSPECTOR_PLUGIN_HPP
