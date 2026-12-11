// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file hsa_init_race_fake_runtime.cpp
/// @brief A fake HSA runtime whose last hsa_shut_down() frees the runtime.
///
/// @details Preloaded after librocjitsu.so, so the interposer resolves these
/// definitions as ROCr's. Like ROCr, hsa_init() and hsa_shut_down() count
/// references under a lock, the last hsa_shut_down() frees the runtime object,
/// and hsa_system_get_info() checks whether the runtime is open without the
/// lock, reading the object through the global pointer. The freed object's
/// page is made inaccessible and never reused, so any later access faults.
///
/// A test arms a hook that runs once, at the first point where a call enters
/// the runtime without holding a reference: in hsa_init() before it takes the
/// lock, or in hsa_system_get_info() between reading the pointer and reading
/// the object. The hook can release another thread's last reference there.
///
/// The runtime also exports hsa_amd_register_system_event_handler(). An ASan
/// runtime with HSA support intercepts hsa_init(). After a successful call, it
/// registers an event handler through the definition it looked up at startup,
/// without checking that the lookup found one. If the runtime lacked it, that
/// call would jump to address 0.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

#define FAKE_HSA_EXPORT __attribute__((visibility("default")))

namespace {

struct Runtime {
  uint32_t ref_count = 0;
};

std::mutex bootstrap_lock;
std::atomic<Runtime *> runtime_singleton{nullptr};
std::atomic<void (*)()> race_hook{nullptr};

void run_race_hook() {
  if (void (*hook)() = race_hook.exchange(nullptr)) {
    hook();
  }
}

size_t page_size() { return static_cast<size_t>(::sysconf(_SC_PAGESIZE)); }

Runtime *allocate_runtime() {
  void *page =
      ::mmap(nullptr, page_size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (page == MAP_FAILED) {
    std::abort();
  }
  return new (page) Runtime();
}

void free_runtime(Runtime *runtime) {
  if (::mprotect(runtime, page_size(), PROT_NONE) != 0) {
    std::abort();
  }
}

} // namespace

extern "C" {

FAKE_HSA_EXPORT void fake_hsa_runtime_set_race_hook(void (*hook)()) { race_hook.store(hook); }

FAKE_HSA_EXPORT uint32_t fake_hsa_runtime_references() {
  const std::lock_guard<std::mutex> lock(bootstrap_lock);
  Runtime *runtime = runtime_singleton.load();
  return runtime != nullptr ? runtime->ref_count : 0;
}

FAKE_HSA_EXPORT hsa_status_t hsa_init() {
  run_race_hook();
  const std::lock_guard<std::mutex> lock(bootstrap_lock);
  Runtime *runtime = runtime_singleton.load();
  if (runtime == nullptr) {
    runtime = allocate_runtime();
    runtime_singleton.store(runtime);
  }
  ++runtime->ref_count;
  return HSA_STATUS_SUCCESS;
}

FAKE_HSA_EXPORT hsa_status_t hsa_shut_down() {
  const std::lock_guard<std::mutex> lock(bootstrap_lock);
  Runtime *runtime = runtime_singleton.load();
  if (runtime == nullptr) {
    return HSA_STATUS_ERROR_NOT_INITIALIZED;
  }
  if (--runtime->ref_count == 0) {
    runtime_singleton.store(nullptr);
    free_runtime(runtime);
  }
  return HSA_STATUS_SUCCESS;
}

FAKE_HSA_EXPORT hsa_status_t hsa_amd_register_system_event_handler(
    hsa_amd_system_event_callback_t /*callback*/, void * /*data*/) {
  const std::lock_guard<std::mutex> lock(bootstrap_lock);
  return runtime_singleton.load() != nullptr ? HSA_STATUS_SUCCESS
                                             : HSA_STATUS_ERROR_NOT_INITIALIZED;
}

FAKE_HSA_EXPORT hsa_status_t hsa_system_get_info(hsa_system_info_t attribute, void *value) {
  Runtime *runtime = runtime_singleton.load();
  if (runtime == nullptr) {
    return HSA_STATUS_ERROR_NOT_INITIALIZED;
  }
  run_race_hook();
  if (runtime->ref_count == 0) {
    return HSA_STATUS_ERROR_NOT_INITIALIZED;
  }
  switch (attribute) {
  case HSA_SYSTEM_INFO_VERSION_MAJOR:
    *static_cast<uint16_t *>(value) = 1;
    return HSA_STATUS_SUCCESS;
  default:
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

} // extern "C"
