// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Deliberately independent C ABI declaration: the runtime package does not
// require rocprofiler-register headers merely to verify its dynamic boundary.
#define AMD_INTERNAL_BUILD
#include <hsa/hsa_api_trace.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

using Mutator = int (*)(void *, void **, uint64_t, uint64_t);
struct Provider {
  size_t size;
  uint64_t version;
  void *data;
  uint32_t (*update)(void *, Mutator, void *);
  uint32_t (*run_cleanup)(void *, uint64_t, int (*)(void *), void *);
};
static_assert(sizeof(Provider) == 40);

namespace {
Provider provider{};
std::atomic<uint32_t> registrations{0}, refreshes{0}, quiesces{0}, prepares{0};
std::atomic<uint32_t> legacy_loads{0}, legacy_unloads{0};
std::atomic<uint32_t> legacy_unload_query{HSA_STATUS_ERROR};
enum class LegacyMode { Accept, Decline, InvalidTable };
LegacyMode legacy_mode = LegacyMode::Accept;
bool reported_missing_tool = false;
std::atomic<uint32_t> active_updates{0}, failed_quiesce{0}, nested_status{0};
std::atomic<uint32_t> delayed_cleanup_status{6};
std::atomic<uint32_t> delayed_cleanup_query{HSA_STATUS_ERROR};
std::atomic<bool> delay_cleanup{false};
std::atomic<decltype(CoreApiTable::hsa_system_get_info_fn)> original{nullptr};

// Keep both pointers from the first callback across updates and shutdown.
// The test checks them only after all callbacks have returned.
struct RetainedTable {
  const HsaApiTable *root = nullptr;
  const CoreApiTable *core = nullptr;
  decltype(CoreApiTable::hsa_system_get_info_fn) query = nullptr;

  void retain(const HsaApiTable *table) {
    if (!root) {
      root = table;
      core = table->core_;
      query = core->hsa_system_get_info_fn;
    }
  }

  bool unchanged() const {
    return root && root->core_ == core && core->hsa_system_get_info_fn == query;
  }
};
RetainedTable profiler_table, rejected_table, legacy_table;

decltype(CoreApiTable::hsa_signal_create_fn) signal_create = nullptr;
decltype(CoreApiTable::hsa_signal_destroy_fn) signal_destroy = nullptr;
decltype(CoreApiTable::hsa_signal_store_screlease_fn) signal_store = nullptr;
decltype(CoreApiTable::hsa_signal_wait_scacquire_fn) signal_wait = nullptr;
decltype(AmdExtTable::hsa_amd_signal_async_handler_fn) signal_handler = nullptr;
std::atomic<uint32_t> callback_status{HSA_STATUS_ERROR};
std::mutex pause_mutex;
std::condition_variable pause_cv;
bool paused = false;
bool released = false;
bool cleanup_finished = false;
uint64_t last_generation = 0;
bool expect_status(const char *stage, uint32_t actual, uint32_t expected = 0) {
  if (actual == expected)
    return true;
  std::fprintf(stderr, "profiler fixture %s: got 0x%x, expected 0x%x\n", stage,
               actual, expected);
  return false;
}

hsa_status_t query(hsa_system_info_t attribute, void *value, uint16_t marker) {
  auto status = original.load(std::memory_order_acquire)(attribute, value);
  if (status == HSA_STATUS_SUCCESS &&
      attribute == HSA_SYSTEM_INFO_VERSION_MAJOR)
    *static_cast<uint16_t *>(value) = marker;
  return status;
}
hsa_status_t alpha(hsa_system_info_t attribute, void *value) {
  return query(attribute, value, 111);
}
hsa_status_t beta(hsa_system_info_t attribute, void *value) {
  return query(attribute, value, 222);
}
void pause_operation() {
  std::unique_lock lock(pause_mutex);
  paused = true;
  pause_cv.notify_all();
  pause_cv.wait(lock, [] { return released; });
}
int mutate(void *data, void **tables, uint64_t count, uint64_t) {
  if (count != 1 || !tables || !tables[0])
    return -1;
  active_updates.fetch_add(1);
  auto *table = static_cast<HsaApiTable *>(tables[0]);
  auto expected = decltype(CoreApiTable::hsa_system_get_info_fn){};
  original.compare_exchange_strong(expected,
                                   table->core_->hsa_system_get_info_fn);
  if (!signal_create) {
    signal_create = table->core_->hsa_signal_create_fn;
    signal_destroy = table->core_->hsa_signal_destroy_fn;
    signal_store = table->core_->hsa_signal_store_screlease_fn;
    signal_wait = table->core_->hsa_signal_wait_scacquire_fn;
    signal_handler = table->amd_ext_->hsa_amd_signal_async_handler_fn;
  }
  auto mode = reinterpret_cast<uintptr_t>(data);
  table->core_->hsa_system_get_info_fn = mode == 1 || mode == 3 ? beta : alpha;
  (mode == 3 ? rejected_table : profiler_table).retain(table);
  if (mode == 2) {
    pause_operation();
    uint16_t version = 0;
    // This nested call must still inherit the admitted generation after its
    // public admission has closed on the shutdown thread.
    nested_status = original.load()(HSA_SYSTEM_INFO_VERSION_MAJOR, &version);
  }
  active_updates.fetch_sub(1);
  return mode == 3 ? -1 : 0;
}
int cleanup(void *) {
  uint16_t version = 0;
  if (original.load()(HSA_SYSTEM_INFO_VERSION_MAJOR, &version) !=
      HSA_STATUS_SUCCESS)
    return -1;
  // A native cleanup lease never grants table-update admission.
  return provider.update(provider.data, mutate, nullptr) == 9 ? 0 : -1;
}
bool signal_callback(hsa_signal_value_t, void *) {
  uint16_t version = 0;
  callback_status = original.load()(HSA_SYSTEM_INFO_VERSION_MAJOR, &version);
  return false;
}
int signal_cleanup(void *data) {
  auto signal = *static_cast<hsa_signal_t *>(data);
  signal_store(signal, 0);
  return signal_wait(signal, HSA_SIGNAL_CONDITION_EQ, 0, 0,
                     HSA_WAIT_STATE_ACTIVE) == 0
             ? 0
             : -1;
}
int paused_cleanup(void *) {
  pause_operation();
  uint16_t version = 0;
  delayed_cleanup_query =
      original.load()(HSA_SYSTEM_INFO_VERSION_MAJOR, &version);
  return delayed_cleanup_query == HSA_STATUS_SUCCESS ? 0 : -1;
}
} // namespace

extern "C" {
void test_reject_legacy(bool invalid_table) {
  legacy_mode = invalid_table ? LegacyMode::InvalidTable : LegacyMode::Decline;
}
bool OnLoad(HsaApiTable *tables, uint64_t, uint64_t failed_count,
            const char *const *failed_names) {
  if (legacy_mode != LegacyMode::Accept) {
    reported_missing_tool =
        failed_count == 1 && failed_names && failed_names[0] &&
        std::strcmp(failed_names[0], "/dev/null/missing tool.so") == 0;
    // A rejected edit must leave the profiler's alpha wrapper installed.
    tables->core_->hsa_system_get_info_fn = beta;
    if (legacy_mode == LegacyMode::InvalidTable)
      tables->core_->hsa_queue_create_fn = nullptr;
  }
  legacy_table.retain(tables);
  ++legacy_loads;
  return legacy_mode != LegacyMode::Decline;
}
void OnUnload() {
  ++legacy_unloads;
  uint16_t version = 0;
  legacy_unload_query =
      original.load()(HSA_SYSTEM_INFO_VERSION_MAJOR, &version);
}
uint32_t rocprofiler_register_library_api_table_v2(const char *name,
                                                   uint32_t (*import_version)(),
                                                   uint32_t version,
                                                   const Provider *input,
                                                   uint64_t *id) {
  if (!name || std::strcmp(name, "hsa") != 0 || !import_version || !version ||
      import_version() != version || !input ||
      input->size != sizeof(Provider) || input->version != 2)
    return 8;
  provider = *input;
  ++registrations;
  *id = 17;
  return provider.update(provider.data, mutate, nullptr);
}
uint32_t rocprofiler_register_refresh_library_api_table_v2(uint64_t id) {
  if (id != 17)
    return 8;
  ++refreshes;
  return provider.update(provider.data, mutate, nullptr);
}
uint32_t
rocprofiler_register_prepare_library_api_table_v2(uint64_t id,
                                                  uint64_t generation) {
  if (id != 17 || active_updates.load() != 0)
    return 6;
  ++prepares;
  hsa_signal_t signal{};
  callback_status = HSA_STATUS_ERROR;
  if (!expect_status("prepare signal create",
                     signal_create(1, 0, nullptr, &signal)))
    return 6;
  if (!expect_status("prepare signal handler",
                     signal_handler(signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                    signal_callback, nullptr)))
    return 6;
  uint32_t result = 6;
  std::thread worker([&] {
    uint16_t version = 0;
    // Ordinary callers remain outside the generation during preparation.
    if (!expect_status("outsider query",
                       original.load()(HSA_SYSTEM_INFO_VERSION_MAJOR, &version),
                       HSA_STATUS_ERROR_NOT_INITIALIZED))
      return;
    if (last_generation && provider.run_cleanup(provider.data, last_generation,
                                                cleanup, nullptr) != 9)
      return;
    result = provider.run_cleanup(provider.data, generation, cleanup, nullptr);
    expect_status("delegated query", result);
    if (result == 0)
      result = provider.run_cleanup(provider.data, generation, signal_cleanup,
                                    &signal);
    expect_status("delegated signal store/wait", result);
  });
  worker.join();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (callback_status == HSA_STATUS_ERROR &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  if (!expect_status("async callback query", callback_status) ||
      !expect_status("prepare signal destroy", signal_destroy(signal)))
    result = 6;
  last_generation = generation;
  if (result == 0 && delay_cleanup.exchange(false)) {
    // A known worker owns a delegated cleanup lease before prepare returns.
    // Holding it exercises the post-prepare drain without replaying prepare.
    std::thread([generation] {
      delayed_cleanup_status = provider.run_cleanup(
          provider.data, generation, paused_cleanup, nullptr);
      std::lock_guard lock(pause_mutex);
      cleanup_finished = true;
      pause_cv.notify_all();
    }).detach();
    std::unique_lock lock(pause_mutex);
    pause_cv.wait(lock, [] { return paused; });
  }
  return result;
}
uint32_t rocprofiler_register_quiesce_library_api_table_v2(uint64_t id) {
  if (id != 17 || active_updates.load() != 0 || failed_quiesce.load())
    return 6;
  if (!expect_status("nested final cleanup",
                     provider.run_cleanup(provider.data, last_generation,
                                          cleanup, nullptr)))
    return 6;
  uint32_t outsider = 0;
  std::thread worker([&] {
    outsider =
        provider.run_cleanup(provider.data, last_generation, cleanup, nullptr);
  });
  worker.join();
  if (!expect_status("closed worker cleanup", outsider, 9))
    return 6;
  ++quiesces;
  return 0;
}
uint32_t test_update(uint32_t mode) {
  return provider.update(provider.data, mutate,
                         reinterpret_cast<void *>(uintptr_t(mode)));
}
int test_retained_tables() {
  return profiler_table.unchanged() && rejected_table.unchanged() &&
         (legacy_loads.load() == 0 || legacy_table.unchanged());
}
uint32_t test_count(uint32_t index) {
  switch (index) {
  case 0:
    return registrations.load();
  case 1:
    return refreshes.load();
  case 2:
    return quiesces.load();
  case 3:
    return nested_status.load();
  case 4:
    return prepares.load();
  case 5:
    return delayed_cleanup_status.load();
  case 6:
    return delayed_cleanup_query.load();
  case 7:
    return legacy_loads.load();
  case 8:
    return legacy_unloads.load();
  case 9:
    return legacy_unload_query.load();
  case 10:
    return reported_missing_tool;
  default:
    return 0;
  }
}
void test_wait_paused() {
  std::unique_lock lock(pause_mutex);
  pause_cv.wait(lock, [] { return paused; });
}
void test_release() {
  std::lock_guard lock(pause_mutex);
  released = true;
  pause_cv.notify_all();
}
void test_hold_cleanup() { delay_cleanup = true; }
void test_wait_cleanup_finished() {
  std::unique_lock lock(pause_mutex);
  pause_cv.wait(lock, [] { return cleanup_finished; });
}
void test_fail_quiesce() { failed_quiesce = 1; }
}
