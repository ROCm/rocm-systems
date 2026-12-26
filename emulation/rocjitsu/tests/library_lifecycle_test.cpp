// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/base/rj_version.h"

#include <cstdio>
#include <dlfcn.h>
#include <string_view>

int main(int argc, char **argv) {
  if (argc != 3) {
    return 2;
  }
  const int visibility = std::string_view(argv[2]) == "global" ? RTLD_GLOBAL : RTLD_LOCAL;
  for (int iteration = 0; iteration < 3; ++iteration) {
    void *library = ::dlopen(argv[1], RTLD_NOW | visibility);
    if (!library) {
      std::fprintf(stderr, "library load failed: %s\n", ::dlerror());
      return 1;
    }
    auto version = reinterpret_cast<decltype(&rj_get_version_string)>(
        ::dlsym(library, "rj_get_version_string"));
    const char *text = version ? version() : nullptr;
    const bool valid = text && std::string_view(text).starts_with("rocjitsu ");
    if (::dlclose(library) != 0 || !valid) {
      std::fprintf(stderr, "library version lookup or close failed\n");
      return 1;
    }
  }
  // Returning from main also exercises process-exit callbacks after dlclose.
  return 0;
}
