// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/rj_vm.h"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <string>

namespace {

template <typename Function> Function load_function(void *library, const char *name) {
  return reinterpret_cast<Function>(dlsym(library, name));
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    return 2;
  }
  void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::fprintf(stderr, "embedding library load failed: %s\n", dlerror());
    return 1;
  }
  const auto create = load_function<decltype(&rj_vm_create)>(library, "rj_vm_create");
  const auto load_plugins =
      load_function<decltype(&rj_vm_load_plugins)>(library, "rj_vm_load_plugins");
  const auto destroy =
      load_function<decltype(&rj_vm_destroy_checked)>(library, "rj_vm_destroy_checked");
  if (!create || !load_plugins || !destroy) {
    std::fprintf(stderr, "embedding API exports missing\n");
    static_cast<void>(dlclose(library));
    return 1;
  }

  rj_vm_t *vm = nullptr;
  if (create(argv[3], RJ_VM_MODE_LOCAL, &vm) != ROCJITSU_STATUS_SUCCESS) {
    static_cast<void>(dlclose(library));
    return 1;
  }
  constexpr const char *kPluginConfig =
      R"({"require_all_plugins":true,"plugins":{"register-reader":{}}})";
  const std::string plugin_directory = std::filesystem::path(argv[2]).parent_path().string();
  if (load_plugins(vm, kPluginConfig, plugin_directory.c_str()) != ROCJITSU_STATUS_SUCCESS) {
    static_cast<void>(destroy(vm));
    static_cast<void>(dlclose(library));
    return 1;
  }
  if (destroy(vm) != ROCJITSU_STATUS_SUCCESS) {
    return 1;
  }
  if (dlclose(library) != 0) {
    std::fprintf(stderr, "embedding library close failed: %s\n", dlerror());
    return 1;
  }
  void *retained = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  if (retained) {
    std::fprintf(stderr, "embedding library remained loaded after explicit teardown\n");
    std::_Exit(1);
  }

  // Returning from main runs dynamic-loader finalizers. A plugin reference
  // retained by the embedding image forms a dependency cycle and unmaps the
  // table destructor while it is returning.
  return 0;
}
