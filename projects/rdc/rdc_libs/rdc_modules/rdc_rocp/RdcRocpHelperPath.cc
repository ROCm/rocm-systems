/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Where the profiler module finds its helper, and how long it waits for it. In a file of its own,
// so that a test that compiles the module's sources can define its own.

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <filesystem>
#include <string>
#include <system_error>

#include "rdc_lib/RdcLogger.h"
#include "rdc_modules/rdc_rocp/RdcRocpHelperClient.h"

#ifndef RDC_ROCP_HELPER_RELATIVE_PATH
#error "RDC_ROCP_HELPER_RELATIVE_PATH: the helper's path relative to the module's directory"
#endif

namespace amd {
namespace rdc {

namespace {

// A program the module can start: an executable file. It is installed with the module, which
// librdc loads from its own directory without more checks.
bool is_usable(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec) &&
         faccessat(AT_FDCWD, path.c_str(), X_OK, AT_EACCESS) == 0;
}

}  // namespace

std::string rocp_helper_path() {
  Dl_info info = {};
  if (dladdr(reinterpret_cast<const void*>(&rocp_helper_path), &info) == 0 ||
      info.dli_fname == nullptr) {
    return "";
  }
  std::error_code ec;
  const std::filesystem::path module = std::filesystem::canonical(info.dli_fname, ec);
  if (ec) {
    return "";
  }
  // Installed: <prefix>/<libexec>/rdc, found from <prefix>/<lib>/rdc. Built: next to the module.
  for (const auto& candidate : {module.parent_path() / RDC_ROCP_HELPER_RELATIVE_PATH,
                                module.parent_path() / "rdc_rocp_helper"}) {
    const std::filesystem::path path = candidate.lexically_normal();
    if (is_usable(path)) {
      return path.string();
    }
  }
  RDC_LOG(RDC_ERROR,
          "The profiler helper rdc_rocp_helper is not installed at "
              << (module.parent_path() / RDC_ROCP_HELPER_RELATIVE_PATH).lexically_normal().string()
              << " or " << (module.parent_path() / "rdc_rocp_helper").string()
              << ", or is not executable");
  return "";
}

std::string rocp_helper_device() { return "/dev/kfd"; }

RdcRocpHelperClient::Timeouts rocp_helper_timeouts() { return {}; }

}  // namespace rdc
}  // namespace amd
