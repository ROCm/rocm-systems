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

// Watches of destroyed groups, samples for every job and health watch that holds them, the job
// stats that process events and power samples make, and what the cache keeps of events and
// returns from rdc_field_get_value_since(). Needs no GPU: the test builds
// RdcWatchTableImpl.cc, RdcGroupSettingsImpl.cc and RdcCacheManagerImpl.cc itself instead of
// linking librdc, with a telemetry module that records what it is asked, and links only
// librdc_bootstrap.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>  // NOLINT(build/c++11)
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_lib/RdcGroupSettings.h"
#include "rdc_lib/RdcMetricFetcher.h"
#include "rdc_lib/RdcModuleMgr.h"
#include "rdc_lib/RdcNotification.h"
#include "rdc_lib/RdcPartition.h"
#include "rdc_lib/RdcTelemetry.h"
#include "rdc_lib/impl/RdcCacheManagerImpl.h"
#include "rdc_lib/impl/RdcGroupSettingsImpl.h"
#include "rdc_lib/impl/RdcWatchTableImpl.h"
#include "rdc_lib/impl/SmiUtils.h"

// Defined in RdcNotificationImpl.cc, which this test does not build. Only
// rdc_field_listen_notif() reads it.
const uint32_t amd::rdc::kMaxRSMIEvents = 64;

// Defined in SmiUtils.cc, which this test does not build either. RdcGroupSettingsImpl.cc looks a
// GPU up only when the GPU's partition count is not found, which no test here sets up.
amdsmi_status_t amd::rdc::get_processor_handle_from_id(uint32_t, amdsmi_processor_handle*) {
  ADD_FAILURE() << "unexpected get_processor_handle_from_id()";
  return AMDSMI_STATUS_NOT_SUPPORTED;
}

namespace {

uint64_t now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// Supports the given fields, reads each of them as `value`, and records the fields it reads and
// the fields it is told to stop watching.
class RecordingTelemetry : public amd::rdc::RdcTelemetry {
 public:
  rdc_status_t rdc_telemetry_fields_query(uint32_t field_ids[MAX_NUM_FIELDS],
                                          uint32_t* field_count) override {
    std::copy(supported.begin(), supported.end(), field_ids);
    *field_count = supported.size();
    return RDC_ST_OK;
  }
  rdc_status_t rdc_telemetry_fields_value_get(rdc_gpu_field_t* fields, uint32_t fields_count,
                                              rdc_field_value_f callback,
                                              void* user_data) override {
    read.clear();
    std::vector<rdc_gpu_field_value_t> values(fields_count);
    for (uint32_t i = 0; i < fields_count; i++) {
      read.emplace_back(fields[i].gpu_index, fields[i].field_id);
      values[i] = {};
      values[i].gpu_index = fields[i].gpu_index;
      values[i].field_value.field_id = fields[i].field_id;
      values[i].field_value.status = RDC_ST_OK;
      values[i].field_value.type = INTEGER;
      values[i].field_value.ts = now_ms();
      values[i].field_value.value.l_int = value;
    }
    {
      // A held read waits here, as a read of slow fields does, until release_reads().
      std::unique_lock<std::mutex> lock(gate_mutex_);
      reads_started_++;
      reading_ = held_;
      gate_.wait(lock, [this] { return !held_; });
      reading_ = false;
    }
    if (fields_count > 0) callback(values.data(), fields_count, user_data);
    return RDC_ST_OK;
  }

  void hold_reads() {
    std::lock_guard<std::mutex> lock(gate_mutex_);
    held_ = true;
  }
  void release_reads() {
    {
      std::lock_guard<std::mutex> lock(gate_mutex_);
      held_ = false;
    }
    gate_.notify_all();
  }
  // Waits until a held read has started. Polls: GCC 11's ThreadSanitizer does not see
  // condition_variable::wait_for() unlock the mutex.
  bool wait_for_held_read() {
    for (int ms = 0; ms < 10000; ms++) {
      {
        std::lock_guard<std::mutex> lock(gate_mutex_);
        if (reading_) return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  int reads_started() {
    std::lock_guard<std::mutex> lock(gate_mutex_);
    return reads_started_;
  }
  rdc_status_t rdc_telemetry_fields_watch(rdc_gpu_field_t* fields, uint32_t fields_count) override {
    for (uint32_t i = 0; i < fields_count; i++) {
      watched.emplace_back(fields[i].gpu_index, fields[i].field_id);
    }
    return RDC_ST_OK;
  }
  rdc_status_t rdc_telemetry_fields_unwatch(rdc_gpu_field_t* fields,
                                            uint32_t fields_count) override {
    for (uint32_t i = 0; i < fields_count; i++) {
      unwatched.emplace_back(fields[i].gpu_index, fields[i].field_id);
    }
    return RDC_ST_OK;
  }

  std::mutex gate_mutex_;
  std::condition_variable gate_;
  bool held_ = false;
  bool reading_ = false;
  int reads_started_ = 0;

  std::vector<uint32_t> supported;
  std::vector<RdcFieldKey> read;       // the fields of the last read, in order
  std::vector<RdcFieldKey> watched;    // every field it was told to watch
  std::vector<RdcFieldKey> unwatched;  // every field it was told to stop watching
  int64_t value = 7000000;             // 7 W as a power usage
};

// Runs an update on a thread with the reads held; release() lets the read end and joins the
// thread, as the destructor does when an assertion ends the test early.
class HeldUpdate {
 public:
  HeldUpdate(RecordingTelemetry& telemetry, std::function<void()> update) : telemetry_(telemetry) {
    telemetry_.hold_reads();
    thread_ = std::thread(std::move(update));
  }
  ~HeldUpdate() { release(); }
  void release() {
    telemetry_.release_reads();
    if (thread_.joinable()) thread_.join();
  }

 private:
  RecordingTelemetry& telemetry_;
  std::thread thread_;
};

class TelemetryOnly : public amd::rdc::RdcModuleMgr {
 public:
  amd::rdc::RdcTelemetryPtr get_telemetry_module() override { return telemetry; }
  amd::rdc::RdcDiagnosticPtr get_diagnostic_module() override { return nullptr; }

  std::shared_ptr<RecordingTelemetry> telemetry = std::make_shared<RecordingTelemetry>();
};

// The first values of a health watch: every field reads 0. A process with an entry in
// process_gpus uses those GPUs; the others get the answer in others, by default
// RDC_ST_NOT_SUPPORTED, as where AMD SMI cannot tell. on_ask runs on each question. A thread
// ID in threads runs in that process; any other ID is a process's own.
class ZeroFetcher : public amd::rdc::RdcMetricFetcher {
 public:
  struct Process {
    rdc_status_t status;
    std::set<uint32_t> gpus;
  };
  rdc_status_t process_uses_gpus(uint32_t pid, const std::vector<uint32_t>& gpu_indexes,
                                 bool* uses) override {
    asks++;
    if (on_ask) on_ask();
    auto entry = process_gpus.find(pid);
    const Process& process = entry == process_gpus.end() ? others : entry->second;
    if (process.status != RDC_ST_OK) return process.status;
    *uses = std::any_of(gpu_indexes.begin(), gpu_indexes.end(),
                        [&](uint32_t gpu) { return process.gpus.count(gpu) != 0; });
    return RDC_ST_OK;
  }
  uint32_t process_of_thread(uint32_t id) override {
    auto thread = threads.find(id);
    return thread == threads.end() ? id : thread->second;
  }
  std::map<uint32_t, Process> process_gpus;
  Process others{RDC_ST_NOT_SUPPORTED, {}};
  std::map<uint32_t, uint32_t> threads;
  std::function<void()> on_ask;
  int asks = 0;

  rdc_status_t acquire_smi_handle(RdcFieldKey) override { return RDC_ST_OK; }
  rdc_status_t delete_smi_handle(RdcFieldKey) override { return RDC_ST_OK; }
  rdc_status_t fetch_smi_field(uint32_t, rdc_field_t field_id, rdc_field_value* value) override {
    *value = {};
    value->field_id = field_id;
    value->type = INTEGER;
    value->ts = now_ms();
    return RDC_ST_OK;
  }
  rdc_status_t bulk_fetch_smi_fields(rdc_gpu_field_t*, uint32_t,
                                     std::vector<rdc_gpu_field_value_t>&) override {
    return RDC_ST_NOT_SUPPORTED;
  }
};

// The event fields are the VM fault and the process start and end. Records the listeners that
// go, and listen() returns the queued events; after hold(), a listen() that took events returns
// only at release().
class RecordingEvents : public amd::rdc::RdcNotification {
 public:
  bool is_notification_event(rdc_field_t field) const override {
    return field == RDC_EVNT_NOTIF_VMFAULT || field == RDC_EVNT_NOTIF_PROCESS_START ||
           field == RDC_EVNT_NOTIF_PROCESS_END;
  }
  rdc_status_t add_event_listeners(const std::vector<RdcFieldKey>&) override {
    if (on_add) {
      auto hook = std::move(on_add);
      on_add = nullptr;
      hook();
    }
    return RDC_ST_OK;
  }
  rdc_status_t remove_event_listeners(const std::vector<RdcFieldKey>& fields) override {
    removed.insert(removed.end(), fields.begin(), fields.end());
    return RDC_ST_OK;
  }
  rdc_status_t listen(amd::rdc::rdc_evnt_notification_t* events, uint32_t* num_events,
                      uint32_t) override {
    std::unique_lock<std::mutex> lock(mutex_);
    const uint32_t count = std::min<uint32_t>(*num_events, queued.size());
    std::copy(queued.begin(), queued.begin() + count, events);
    queued.erase(queued.begin(), queued.begin() + count);
    *num_events = count;
    if (count > 0 && held_) {
      holding_ = true;
      cv_.notify_all();
      cv_.wait(lock, [this] { return !held_; });
    }
    return RDC_ST_OK;
  }

  void hold() {
    std::lock_guard<std::mutex> lock(mutex_);
    held_ = true;
  }
  void release() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      held_ = false;
    }
    cv_.notify_all();
  }
  // Waits until a listen() holds the events it took.
  bool wait_for_holding() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(30), [this] { return holding_; });
  }

  std::vector<RdcFieldKey> removed;
  std::vector<amd::rdc::rdc_evnt_notification_t> queued;
  std::function<void()> on_add;  // runs once, in the next add_event_listeners()

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool held_ = false;
  bool holding_ = false;
};

// Every GPU index is a GPU with one partition.
class OnePartition : public amd::rdc::RdcPartition {
 public:
  rdc_status_t rdc_instance_profile_get_impl(uint32_t, rdc_instance_resource_type_t,
                                             rdc_resource_profile_t*) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_get_num_partition_impl(uint32_t, uint16_t* num_partition) override {
    *num_partition = 1;
    return RDC_ST_OK;
  }
};

// The group table, with a hook that runs once, in the next rdc_group_gpu_get_info().
class HookedGroups : public amd::rdc::RdcGroupSettingsImpl {
 public:
  using RdcGroupSettingsImpl::RdcGroupSettingsImpl;
  rdc_status_t rdc_group_gpu_get_info(rdc_gpu_group_t group_id, rdc_group_info_t* info) override {
    if (on_get_info) {
      auto hook = std::move(on_get_info);
      on_get_info = nullptr;
      hook();
    }
    return RdcGroupSettingsImpl::rdc_group_gpu_get_info(group_id, info);
  }

  std::function<void()> on_get_info;
};

// The watch table with a real group table and cache, and a telemetry module that supports the
// job fields and the PCIe replay count.
class WatchTable : public ::testing::Test {
 protected:
  void SetUp() override {
    rdc_field_group_info_t job_fields = {};
    ASSERT_EQ(groups_->rdc_group_field_get_info(amd::rdc::JOB_FIELD_ID, &job_fields), RDC_ST_OK);
    auto& supported = modules_->telemetry->supported;
    supported.assign(job_fields.field_ids, job_fields.field_ids + job_fields.count);
    supported.push_back(RDC_HEALTH_PCIE_REPLAY_COUNT);
    for (uint32_t gpu : {0u, 1u}) {
      gauges_[{gpu, RDC_FI_GPU_MEMORY_TOTAL}] = 1ull << 34;
    }
  }

  rdc_gpu_group_t group(const char* name, std::initializer_list<uint32_t> gpus) {
    rdc_gpu_group_t id = 0;
    EXPECT_EQ(groups_->rdc_group_gpu_create(name, &id), RDC_ST_OK);
    for (uint32_t gpu : gpus) {
      EXPECT_EQ(groups_->rdc_group_gpu_add(id, gpu), RDC_ST_OK);
    }
    return id;
  }

  rdc_field_grp_t field_group(rdc_field_t field) {
    rdc_field_grp_t id = 0;
    EXPECT_EQ(groups_->rdc_group_field_create(1, &field, "watched", &id), RDC_ST_OK);
    return id;
  }

  // The fields that one rdc_field_update_all() reads, sorted. The first update also cleans up.
  std::vector<RdcFieldKey> update_all() {
    modules_->telemetry->read.clear();
    EXPECT_EQ(watch_table_.rdc_field_update_all(), RDC_ST_OK);
    std::vector<RdcFieldKey> read = modules_->telemetry->read;
    std::sort(read.begin(), read.end());
    return read;
  }

  // Queues an event for the next rdc_field_listen_notif().
  void deliver(uint32_t gpu, rdc_field_t field, const std::string& text, uint64_t ts) {
    amd::rdc::rdc_evnt_notification_t event = {};
    event.gpu_id = gpu;
    event.field.field_id = field;
    event.field.status = RDC_ST_OK;
    event.field.type = STRING;
    event.field.ts = ts;
    strncpy(event.field.value.str, text.c_str(), sizeof(event.field.value.str) - 1);
    events_->queued.push_back(event);
  }

  // The processes that the job's stats list.
  std::vector<rdc_process_status_info_t> processes(const char* job) {
    auto info = std::make_unique<rdc_job_info_t>();
    EXPECT_EQ(cache_->rdc_job_get_stats(job, gauges_, info.get()), RDC_ST_OK);
    return {info->processes, info->processes + info->num_processes};
  }

  // The texts of the event samples that the cache holds for the field, oldest first.
  std::vector<std::string> cached_events(uint32_t gpu, rdc_field_t field) {
    std::vector<std::string> texts;
    uint64_t since = 0;
    for (int i = 0; i < 100; i++) {
      rdc_field_value value = {};
      uint64_t next = 0;
      if (cache_->rdc_field_get_value_since(gpu, field, since, &next, &value) != RDC_ST_OK) break;
      texts.emplace_back(value.value.str);
      since = next;
    }
    return texts;
  }

  // The samples the cache holds for the field, also those too old to be returned, which only
  // a clean-up drops (get_cache_stats() lists each field as "<gpu,field:count>").
  size_t held_samples(uint32_t gpu, rdc_field_t field) {
    const std::string stats = cache_->get_cache_stats();
    const std::string key = "<" + std::to_string(gpu) + "," + std::to_string(field) + ":";
    const size_t at = stats.find(key);
    return at == std::string::npos ? 0 : std::stoul(stats.substr(at + key.size()));
  }

  // The number of the field's samples that the cache returns through rdc_field_get_value_since().
  size_t readable_samples(uint32_t gpu, rdc_field_t field) {
    size_t samples = 0;
    uint64_t since = 0;
    rdc_field_value value = {};
    for (uint64_t next = 0; samples < 100 && cache_->rdc_field_get_value_since(
                                                 gpu, field, since, &next, &value) == RDC_ST_OK;
         since = next) {
      samples++;
    }
    return samples;
  }

  std::shared_ptr<HookedGroups> groups_ =
      std::make_shared<HookedGroups>(std::make_shared<OnePartition>());
  std::shared_ptr<amd::rdc::RdcCacheManagerImpl> cache_ =
      std::make_shared<amd::rdc::RdcCacheManagerImpl>();
  std::shared_ptr<TelemetryOnly> modules_ = std::make_shared<TelemetryOnly>();
  std::shared_ptr<RecordingEvents> events_ = std::make_shared<RecordingEvents>();
  std::shared_ptr<ZeroFetcher> fetcher_ = std::make_shared<ZeroFetcher>();
  amd::rdc::RdcWatchTableImpl watch_table_{groups_, cache_, fetcher_, modules_, events_};
  rdc_gpu_gauges_t gauges_;
};

TEST_F(WatchTable, UnwatchWorksWhileAnotherWatchedGroupIsGone) {
  const rdc_gpu_group_t kept = group("kept", {0});
  const rdc_gpu_group_t gone = group("gone", {1});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  ASSERT_EQ(watch_table_.rdc_field_watch(kept, util, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(gone, util, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);

  EXPECT_EQ(watch_table_.rdc_field_unwatch(kept, util), RDC_ST_OK);
  EXPECT_EQ(watch_table_.watch_count(), 1u) << "the unwatch also removed the destroyed group's";
  EXPECT_EQ(watch_table_.rdc_field_unwatch(gone, util), RDC_ST_OK);
}

TEST_F(WatchTable, UnwatchWorksWhileAnotherWatchedFieldGroupIsGone) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  const rdc_field_grp_t power = field_group(RDC_FI_POWER_USAGE);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, util, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, power, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_field_destroy(power), RDC_ST_OK);

  EXPECT_EQ(watch_table_.rdc_field_unwatch(gpus, util), RDC_ST_OK);
}

TEST_F(WatchTable, FieldsOfADestroyedGroupAreNoLongerRead) {
  const rdc_gpu_group_t kept = group("kept", {0});
  const rdc_gpu_group_t gone = group("gone", {1});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  ASSERT_EQ(watch_table_.rdc_field_watch(kept, util, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(gone, util, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);

  // The first update reads both GPUs, then cleans up, which ends the watch of the destroyed group.
  update_all();
  EXPECT_EQ(update_all(), std::vector<RdcFieldKey>{RdcFieldKey(0, RDC_FI_GPU_UTIL)});
  EXPECT_EQ(modules_->telemetry->unwatched,
            std::vector<RdcFieldKey>{RdcFieldKey(1, RDC_FI_GPU_UTIL)});
}

TEST_F(WatchTable, WatchesOfDestroyedGroupsLeave) {
  const rdc_gpu_group_t kept = group("kept", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  // An unwatched watch, which would keep its data for a long time, of a group destroyed then.
  const rdc_gpu_group_t unwatched = group("unwatched", {1});
  ASSERT_EQ(watch_table_.rdc_field_watch(unwatched, util, 1, 1e9, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_unwatch(unwatched, util), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(unwatched), RDC_ST_OK);
  const rdc_field_grp_t power = field_group(RDC_FI_POWER_USAGE);
  ASSERT_EQ(watch_table_.rdc_field_watch(kept, util, 1, 0, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(kept, power, 1, 0, 1), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_field_destroy(power), RDC_ST_OK);
  std::vector<rdc_gpu_group_t> gone;
  for (const char* name : {"gone-1", "gone-2", "gone-3"}) {
    gone.push_back(group(name, {1}));
    ASSERT_EQ(watch_table_.rdc_field_watch(gone.back(), util, 1, 0, 1), RDC_ST_OK);
    ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone.back()), RDC_ST_OK);
  }
  const rdc_gpu_group_t job_group = group("job", {1});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(job_group, job, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(job_group), RDC_ST_OK);
  const rdc_gpu_group_t health_group = group("health", {1});
  ASSERT_EQ(watch_table_.rdc_health_set(health_group, RDC_HEALTH_WATCH_PCIE), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(health_group), RDC_ST_OK);
  ASSERT_EQ(watch_table_.watch_count(), 8u);

  // The first clean-up removes the watches whose group or field group is gone.
  update_all();
  EXPECT_EQ(watch_table_.watch_count(), 1u) << "only the watch of util on the kept group stays";
  EXPECT_EQ(update_all(), std::vector<RdcFieldKey>{RdcFieldKey(0, RDC_FI_GPU_UTIL)});

  // Their unwatch, the stop of the job and the clear of the health watch still work.
  EXPECT_EQ(watch_table_.rdc_field_unwatch(kept, power), RDC_ST_OK);
  for (rdc_gpu_group_t g : gone) {
    EXPECT_EQ(watch_table_.rdc_field_unwatch(g, util), RDC_ST_OK);
  }
  EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
  EXPECT_EQ(watch_table_.rdc_health_clear(health_group), RDC_ST_OK);
  EXPECT_EQ(watch_table_.rdc_field_unwatch(kept, util), RDC_ST_OK);
}

// A watch of a destroyed GPU group or field group is not found at once, also while the old watch
// is still in the table: RDC returned RDC_ST_CONFLICT until the old watch left.
TEST_F(WatchTable, AWatchOfADestroyedGroupIsNotFound) {
  const rdc_gpu_group_t gone = group("gone", {0});
  const rdc_gpu_group_t kept = group("kept", {1});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  const rdc_field_grp_t power = field_group(RDC_FI_POWER_USAGE);
  ASSERT_EQ(watch_table_.rdc_field_watch(gone, util, 1, 0, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(kept, power, 1, 0, 1), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_field_destroy(power), RDC_ST_OK);
  EXPECT_EQ(watch_table_.rdc_field_watch(gone, util, 1, 0, 1), RDC_ST_GROUP_NOT_FOUND);
  EXPECT_EQ(watch_table_.rdc_field_watch(kept, power, 1, 0, 1), RDC_ST_FLDGROUP_NOT_FOUND);
  // A watch of live groups still conflicts with itself.
  ASSERT_EQ(watch_table_.rdc_field_watch(kept, util, 1, 0, 1), RDC_ST_OK);
  EXPECT_EQ(watch_table_.rdc_field_watch(kept, util, 1, 0, 1), RDC_ST_CONFLICT);
}

// A job whose group is destroyed, and cleaned up, while the job adds its process event listeners:
// the clean-up came before the job recorded them, so the job drops them itself.
TEST_F(WatchTable, AJobWhoseGroupGoesWhileItStartsDropsItsListeners) {
  const rdc_gpu_group_t gone = group("gone", {1});
  events_->on_add = [this, gone] {
    ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);
    update_all();
  };
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(gone, job, 1, gauges_), RDC_ST_OK);
  const std::vector<RdcFieldKey> process_events = {RdcFieldKey(1, RDC_EVNT_NOTIF_PROCESS_START),
                                                   RdcFieldKey(1, RDC_EVNT_NOTIF_PROCESS_END)};
  EXPECT_EQ(events_->removed, process_events);
  // The job still stops, and its stop does not remove them again.
  EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
  EXPECT_EQ(events_->removed, process_events);
}

// The other order: the clean-up runs after the job recorded its listeners and before the job checks
// its group. The clean-up removes them, and the job's own release finds them gone.
TEST_F(WatchTable, AJobWhoseGroupGoesAfterItRecordsItsListenersRemovesThemOnce) {
  const rdc_gpu_group_t gone = group("gone", {1});
  // The first group lookup after the listeners are added is the job's check of its group.
  events_->on_add = [this, gone] {
    groups_->on_get_info = [this, gone] {
      ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);
      update_all();
    };
  };
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(gone, job, 1, gauges_), RDC_ST_OK);
  const std::vector<RdcFieldKey> process_events = {RdcFieldKey(1, RDC_EVNT_NOTIF_PROCESS_START),
                                                   RdcFieldKey(1, RDC_EVNT_NOTIF_PROCESS_END)};
  EXPECT_EQ(events_->removed, process_events);
  EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
  EXPECT_EQ(events_->removed, process_events);
}

// RDC cannot tell a destroyed group from one that never existed: the unwatch of either works.
TEST_F(WatchTable, UnwatchOfAGroupThatDoesNotExistWorks) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  EXPECT_EQ(watch_table_.rdc_field_unwatch(gpus + 100, util), RDC_ST_OK);
  EXPECT_EQ(watch_table_.rdc_field_unwatch(gpus, util + 100), RDC_ST_OK);
}

TEST_F(WatchTable, UnwatchOfAWatchThatDoesNotExistIsNotFound) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  EXPECT_EQ(watch_table_.rdc_field_unwatch(gpus, util), RDC_ST_NOT_FOUND);
}

TEST_F(WatchTable, EventListenersOfADestroyedGroupGo) {
  const rdc_gpu_group_t gone = group("gone", {1});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  ASSERT_EQ(watch_table_.rdc_field_watch(gone, faults, 1, 1, 1), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);

  update_all();
  EXPECT_EQ(events_->removed, std::vector<RdcFieldKey>{RdcFieldKey(1, RDC_EVNT_NOTIF_VMFAULT)});
}

TEST_F(WatchTable, ProcessEventListenersOfAJobOfADestroyedGroupGo) {
  const rdc_gpu_group_t gone = group("gone", {1});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(gone, job, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);

  update_all();
  const std::vector<RdcFieldKey> process_events = {RdcFieldKey(1, RDC_EVNT_NOTIF_PROCESS_START),
                                                   RdcFieldKey(1, RDC_EVNT_NOTIF_PROCESS_END)};
  EXPECT_EQ(events_->removed, process_events);
  // The job still stops, and its stop does not remove them again.
  EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
  EXPECT_EQ(events_->removed, process_events);
}

TEST_F(WatchTable, UnwatchLeavesTheFrequencyOfTheRemainingWatch) {
  const rdc_gpu_group_t hourly = group("hourly", {0});
  const rdc_gpu_group_t always = group("always", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  ASSERT_EQ(watch_table_.rdc_field_watch(hourly, util, 3600000000ull, 1, 1), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(always, util, 1, 1, 1), RDC_ST_OK);
  EXPECT_EQ(update_all(), std::vector<RdcFieldKey>{RdcFieldKey(0, RDC_FI_GPU_UTIL)});

  ASSERT_EQ(watch_table_.rdc_field_unwatch(always, util), RDC_ST_OK);
  // Read a moment ago, the field is not due again for an hour.
  EXPECT_TRUE(update_all().empty());
}

TEST_F(WatchTable, JobOfADestroyedGroupStops) {
  const rdc_gpu_group_t gone = group("gone", {0});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(gone, job, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(gone), RDC_ST_OK);

  EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
}

TEST_F(WatchTable, EveryJobOnAGpuGetsItsSamples) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0, 1});
  char job_a[64] = "job-a";
  char job_b[64] = "job-b";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_job_start_stats(b, job_b, 1, gauges_), RDC_ST_OK);

  update_all();
  for (const char* job : {job_a, job_b}) {
    auto info = std::make_unique<rdc_job_info_t>();
    ASSERT_EQ(cache_->rdc_job_get_stats(job, gauges_, info.get()), RDC_ST_OK);
    // The one power sample of GPU 0: 7 W.
    EXPECT_EQ(info->gpus[0].power_usage.max_value, 7u) << job;
    EXPECT_EQ(info->gpus[0].power_usage.min_value, 7u) << job;
  }
}

// Where AMD SMI cannot tell which GPUs a process uses, every job on a GPU that reports the
// process's start lists it at once.
TEST_F(WatchTable, EveryJobOnAGpuGetsItsProcessEvents) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0, 1});
  char job_a[64] = "job-a";
  char job_b[64] = "job-b";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_job_start_stats(b, job_b, 1, gauges_), RDC_ST_OK);

  amd::rdc::rdc_evnt_notification_t event = {};
  event.gpu_id = 0;
  event.field.field_id = RDC_EVNT_NOTIF_PROCESS_START;
  event.field.status = RDC_ST_OK;
  event.field.type = STRING;
  event.field.ts = now_ms();
  strncpy(event.field.value.str, "PID: 42  task: p", sizeof(event.field.value.str) - 1);
  events_->queued.push_back(event);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);

  for (const char* job : {job_a, job_b}) {
    auto info = std::make_unique<rdc_job_info_t>();
    ASSERT_EQ(cache_->rdc_job_get_stats(job, gauges_, info.get()), RDC_ST_OK);
    ASSERT_EQ(info->num_processes, 1u) << job;
    EXPECT_EQ(info->processes[0].pid, 42u) << job;
  }
}

// The ROCm runtime opens every GPU it can see, so every GPU reports the start and the end of a
// process that runs on one of them: a job lists the process once AMD SMI places it on one of
// the job's GPUs, also when that is after its start, with the time it started.
TEST_F(WatchTable, AJobListsOnlyTheProcessesOnItsGpus) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {1});
  char job_a[64] = "job-a";
  char job_b[64] = "job-b";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_job_start_stats(b, job_b, 1, gauges_), RDC_ST_OK);

  // Process 42 starts on no GPU, then runs on GPU 1.
  fetcher_->process_gpus[42] = {RDC_ST_OK, {}};
  const uint64_t start = now_ms() - 100;
  for (uint32_t gpu : {0u, 1u}) {
    deliver(gpu, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", start);
  }
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_EQ(fetcher_->asks, 2);  // once per job: each start, then not again in that pass
  EXPECT_TRUE(processes(job_a).empty());
  EXPECT_TRUE(processes(job_b).empty());

  fetcher_->process_gpus[42] = {RDC_ST_OK, {1}};
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);  // which asks again
  EXPECT_TRUE(processes(job_a).empty());
  ASSERT_EQ(processes(job_b).size(), 1u);
  EXPECT_EQ(processes(job_b)[0].pid, 42u);
  EXPECT_EQ(processes(job_b)[0].start_time, start * 1000);

  for (uint32_t gpu : {0u, 1u}) {
    deliver(gpu, RDC_EVNT_NOTIF_PROCESS_END, "PID: 42  task: p", start + 50);
  }
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_TRUE(processes(job_a).empty());
  ASSERT_EQ(processes(job_b).size(), 1u);
  EXPECT_EQ(processes(job_b)[0].stop_time, (start + 50) * 1000);
  EXPECT_EQ(watch_table_.job_process_count(), 0u);
}

// KFD's process events name the thread that opened the GPU, which AMD SMI does not know: the job
// asks about the process that the thread runs in, and lists it by the events' ID.
TEST_F(WatchTable, AJobListsAProcessWhoseGpuAnotherOfItsThreadsOpened) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->threads[43] = 42;
  fetcher_->process_gpus[42] = {RDC_ST_OK, {0}};
  fetcher_->others = {RDC_ST_OK, {}};  // as AMD SMI answers for an ID it does not know
  const uint64_t start = now_ms() - 100;
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 43  task: p", start);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(processes(job_a).size(), 1u);
  EXPECT_EQ(processes(job_a)[0].pid, 43u);

  deliver(0, RDC_EVNT_NOTIF_PROCESS_END, "PID: 43  task: p", start + 50);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(processes(job_a).size(), 1u);
  EXPECT_EQ(processes(job_a)[0].stop_time, (start + 50) * 1000);
}

// The thread that opened the GPU can end before AMD SMI places its process: the job keeps asking
// about the process that it found the first time.
TEST_F(WatchTable, AJobAsksAgainAboutTheProcessOfAThreadThatEnded) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->threads[43] = 42;
  fetcher_->process_gpus[42] = {RDC_ST_OK, {}};
  fetcher_->others = {RDC_ST_OK, {}};
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 43  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_TRUE(processes(job_a).empty());

  fetcher_->threads.clear();
  fetcher_->process_gpus[42] = {RDC_ST_OK, {0}};
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(processes(job_a).size(), 1u);
  EXPECT_EQ(processes(job_a)[0].pid, 43u);
}

// KFD reports the start of a process once per GPU. Another start of a process ID from a GPU that
// reported it already is of a new process with that ID, whose predecessor's end was lost: it takes
// the predecessor's place, and the job lists it with its own start once AMD SMI places it on the
// job's GPU.
TEST_F(WatchTable, ANewProcessWithTheIdOfOneWhoseEndWasLostTakesItsPlace) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_OK, {1}};
  const uint64_t first = now_ms() - 200;
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: first", first);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_TRUE(processes(job_a).empty());

  // Its end is lost, and the next process with ID 42 runs on the job's GPU.
  fetcher_->process_gpus[42] = {RDC_ST_OK, {0}};
  const uint64_t second = now_ms() - 100;
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: second", second);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  const auto listed = processes(job_a);
  ASSERT_EQ(listed.size(), 1u);
  EXPECT_EQ(listed[0].start_time, second * 1000);
  EXPECT_STREQ(listed[0].process_name, "second");
  EXPECT_EQ(watch_table_.job_process_count(), 1u);
}

// A job on two GPUs gets the start of a process from both: it lists the process once, from the
// first.
TEST_F(WatchTable, AJobOnTwoGpusListsAProcessOnce) {
  const rdc_gpu_group_t both = group("both", {0, 1});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(both, job, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_OK, {1}};
  const uint64_t start = now_ms() - 100;
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", start);
  deliver(1, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", start + 1);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(processes(job).size(), 1u);
  EXPECT_EQ(processes(job)[0].start_time, start * 1000);
  EXPECT_EQ(watch_table_.job_process_count(), 1u);
}

// A process that ends before AMD SMI places it on the job's GPUs is not the job's, also when
// its end event does not come and AMD SMI reports it as not found (as the fake AMD SMI does for
// a process it does not know); nor is one that the job's stop leaves unplaced. The table forgets
// each of them.
TEST_F(WatchTable, AJobForgetsTheProcessesItDoesNotList) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_OK, {1}};
  fetcher_->process_gpus[43] = {RDC_ST_OK, {1}};
  fetcher_->process_gpus[44] = {RDC_ST_OK, {1}};
  for (const char* text : {"PID: 42  task: p", "PID: 43  task: q", "PID: 44  task: r"}) {
    deliver(0, RDC_EVNT_NOTIF_PROCESS_START, text, now_ms());
  }
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(watch_table_.job_process_count(), 3u);

  deliver(0, RDC_EVNT_NOTIF_PROCESS_END, "PID: 42  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  fetcher_->process_gpus[43] = {RDC_ST_NOT_FOUND, {}};
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_TRUE(processes(job_a).empty());
  EXPECT_EQ(watch_table_.job_process_count(), 1u);

  ASSERT_EQ(watch_table_.rdc_job_stop_stats(job_a, gauges_), RDC_ST_OK);
  EXPECT_TRUE(processes(job_a).empty());
  EXPECT_EQ(watch_table_.job_process_count(), 0u);
}

// A process that AMD SMI cannot place is listed at once, as one that AMD SMI does not know
// (another PID namespace's), and with its end when both come in one batch.
TEST_F(WatchTable, AJobListsAtOnceAProcessThatAmdSmiCannotPlace) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_NOT_FOUND, {}};
  fetcher_->process_gpus[43] = {RDC_ST_UNKNOWN_ERROR, {}};
  const uint64_t start = now_ms() - 100;
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", start);
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 43  task: q", start);
  deliver(0, RDC_EVNT_NOTIF_PROCESS_END, "PID: 42  task: p", start + 50);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  const auto listed = processes(job_a);
  ASSERT_EQ(listed.size(), 2u);
  EXPECT_EQ(listed[0].pid, 42u);
  EXPECT_EQ(listed[0].start_time, start * 1000);
  EXPECT_EQ(listed[0].stop_time, (start + 50) * 1000);
  EXPECT_EQ(listed[1].pid, 43u);
  EXPECT_EQ(watch_table_.job_process_count(), 1u);
}

// A job that starts while AMD SMI is asked about a process's start gets that start without an
// answer: it asks later, as for the other processes it follows, and forgets the process once AMD
// SMI no longer finds it.
TEST_F(WatchTable, AJobThatStartsDuringAQuestionAsksLater) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0});
  char job_a[64] = "job-a";
  char job_b[64] = "job-b";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_OK, {1}};
  bool started = false;
  fetcher_->on_ask = [&] {
    if (!started) {
      started = true;
      EXPECT_EQ(watch_table_.rdc_job_start_stats(b, job_b, 1, gauges_), RDC_ST_OK);
    }
  };
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_TRUE(started);
  EXPECT_EQ(watch_table_.job_process_count(), 2u);  // each job follows it, neither lists it

  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_NOT_FOUND, {}};
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_TRUE(processes(job_a).empty());
  EXPECT_TRUE(processes(job_b).empty());
  EXPECT_EQ(watch_table_.job_process_count(), 0u);
}

// A job that starts during a question about a thread's start asks later about the process that
// the thread runs in, and keeps asking about that process once the thread has ended.
TEST_F(WatchTable, AJobThatStartsDuringAQuestionAsksLaterAboutTheProcessOfTheThread) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0});
  char job_a[64] = "job-a";
  char job_b[64] = "job-b";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->threads[43] = 42;
  fetcher_->process_gpus[42] = {RDC_ST_OK, {}};
  fetcher_->others = {RDC_ST_OK, {}};
  bool started = false;
  fetcher_->on_ask = [&] {
    if (!started) {
      started = true;
      EXPECT_EQ(watch_table_.rdc_job_start_stats(b, job_b, 1, gauges_), RDC_ST_OK);
    }
  };
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 43  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_TRUE(started);
  EXPECT_EQ(watch_table_.job_process_count(), 2u);  // each job follows it, neither lists it
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);  // job b asks the first time
  EXPECT_TRUE(processes(job_b).empty());

  fetcher_->threads.clear();
  fetcher_->process_gpus[42] = {RDC_ST_OK, {0}};
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_EQ(processes(job_a).size(), 1u);
  ASSERT_EQ(processes(job_b).size(), 1u);
  EXPECT_EQ(processes(job_b)[0].pid, 43u);
}

// A process event whose text names no process ID goes to the cache, which logs it, as before; the
// table follows nothing.
TEST_F(WatchTable, AnEventThatNamesNoProcessIsNotFollowed) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->others = {RDC_ST_OK, {0}};
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID:UNKNOWN  task:UNKNOWN", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_TRUE(processes(job_a).empty());
  EXPECT_EQ(watch_table_.job_process_count(), 0u);
}

// A job follows at most kMaxJobProcesses processes: past it, the oldest one that it does not
// list goes, and is not listed when AMD SMI later places it on the job's GPU. A listed one stays,
// so that its end still comes.
TEST_F(WatchTable, AJobFollowsABoundedNumberOfProcesses) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[999] = {RDC_ST_OK, {0}};
  fetcher_->others = {RDC_ST_OK, {1}};
  const uint64_t start = now_ms() - 100;
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 999  task: p", start);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  for (uint32_t pid = 1000; pid < 1000 + amd::rdc::RdcWatchTableImpl::kMaxJobProcesses; pid++) {
    deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: " + std::to_string(pid) + "  task: p", start);
  }
  while (!events_->queued.empty()) {
    ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  }
  EXPECT_EQ(watch_table_.job_process_count(), amd::rdc::RdcWatchTableImpl::kMaxJobProcesses);

  fetcher_->process_gpus[1000] = {RDC_ST_OK, {0}};
  fetcher_->process_gpus[1001] = {RDC_ST_OK, {0}};
  deliver(0, RDC_EVNT_NOTIF_PROCESS_END, "PID: 999  task: p", start + 50);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  const auto listed = processes(job_a);
  ASSERT_EQ(listed.size(), 2u);
  EXPECT_EQ(listed[0].pid, 999u);
  EXPECT_EQ(listed[0].stop_time, (start + 50) * 1000);
  EXPECT_EQ(listed[1].pid, 1001u);
}

// A job that lists all the processes it follows does not follow a new one, which its stats could
// not hold: the processes it lists keep their ends.
TEST_F(WatchTable, AJobThatListsAllItFollowsFollowsNoMore) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->others = {RDC_ST_OK, {0}};
  const uint64_t start = now_ms() - 100;
  for (uint32_t pid = 1000; pid <= 1000 + amd::rdc::RdcWatchTableImpl::kMaxJobProcesses; pid++) {
    deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: " + std::to_string(pid) + "  task: p", start);
  }
  while (!events_->queued.empty()) {
    ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  }
  EXPECT_EQ(watch_table_.job_process_count(), amd::rdc::RdcWatchTableImpl::kMaxJobProcesses);

  deliver(0, RDC_EVNT_NOTIF_PROCESS_END, "PID: 1000  task: p", start + 50);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  const auto listed = processes(job_a);
  ASSERT_EQ(listed.size(), static_cast<size_t>(RDC_MAX_NUM_PROCESSES_STATUS));
  EXPECT_EQ(listed[0].pid, 1000u);
  EXPECT_EQ(listed[0].stop_time, (start + 50) * 1000);
}

// An answer is for the GPUs it was asked about: a job that stops and starts again with the same
// ID on other GPUs while AMD SMI is asked does not use it, and asks later.
TEST_F(WatchTable, AJobThatStartsAgainDuringAQuestionAsksLater) {
  const rdc_gpu_group_t both = group("both", {0, 1});
  const rdc_gpu_group_t first = group("first", {0});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(both, job, 1, gauges_), RDC_ST_OK);
  fetcher_->process_gpus[42] = {RDC_ST_OK, {1}};
  bool restarted = false;
  fetcher_->on_ask = [&] {
    if (!restarted) {
      restarted = true;
      EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
      EXPECT_EQ(watch_table_.rdc_job_start_stats(first, job, 1, gauges_), RDC_ST_OK);
    }
  };
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_TRUE(restarted);
  EXPECT_TRUE(processes(job).empty());
  EXPECT_EQ(watch_table_.job_process_count(), 1u);

  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  EXPECT_TRUE(processes(job).empty());
  EXPECT_EQ(watch_table_.job_process_count(), 1u);
}

// Removing every job forgets their processes, also those of a job whose stop fails: a client
// unwatched its fields, and the clean-up dropped the ended watch.
TEST_F(WatchTable, RemovingEveryJobForgetsTheirProcesses) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->others = {RDC_ST_OK, {1}};
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(watch_table_.job_process_count(), 1u);

  ASSERT_EQ(watch_table_.rdc_field_unwatch(a, amd::rdc::JOB_FIELD_ID), RDC_ST_OK);
  std::this_thread::sleep_for(std::chrono::milliseconds(2));  // the job watch keeps nothing
  update_all();
  char stopped[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_stop_stats(stopped, gauges_), RDC_ST_NOT_FOUND);
  EXPECT_EQ(watch_table_.job_process_count(), 1u);
  EXPECT_EQ(watch_table_.rdc_job_remove_all(), RDC_ST_OK);
  EXPECT_EQ(watch_table_.job_process_count(), 0u);
}

// AMD SMI reads the files of a process, which can be slow: the table asks it without its lock,
// so that the other calls on the table go on.
TEST_F(WatchTable, AmdSmiIsAskedWithoutTheTableLock) {
  const rdc_gpu_group_t a = group("a", {0});
  char job_a[64] = "job-a";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  fetcher_->others = {RDC_ST_OK, {1}};
  for (int ask = 0; ask < 2; ask++) {  // when the process starts, then again
    std::promise<void> counted;
    std::future<void> done = counted.get_future();
    std::thread counter;
    bool unlocked = false;
    fetcher_->on_ask = [&] {
      if (counter.joinable()) return;
      counter = std::thread([&] {
        watch_table_.job_process_count();
        counted.set_value();
      });
      unlocked = done.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    };
    if (ask == 0) {
      deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", now_ms());
    }
    ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
    fetcher_->on_ask = nullptr;
    ASSERT_TRUE(counter.joinable());
    counter.join();
    EXPECT_TRUE(unlocked) << "ask " << ask;
  }
}

// A job stops after a read that finds no event waiting, as RdcEmbeddedHandler stops one: the
// events that another read took before are applied by then, so a process that ended just
// before the stop has its stop time.
TEST_F(WatchTable, AReadComesAfterTheEventsThatAnotherReadTook) {
  const rdc_gpu_group_t g = group("g", {0});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(g, job, 1, gauges_), RDC_ST_OK);
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", now_ms());
  deliver(0, RDC_EVNT_NOTIF_PROCESS_END, "PID: 42  task: p", now_ms() + 1);
  events_->hold();
  std::thread first([this] { EXPECT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK); });
  if (!events_->wait_for_holding()) {
    events_->release();
    first.join();
    FAIL() << "the first read did not take the events";
  }
  std::atomic<bool> stopped{false};
  std::thread stop([&] {
    EXPECT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
    EXPECT_EQ(watch_table_.rdc_job_stop_stats(job, gauges_), RDC_ST_OK);
    stopped = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_FALSE(stopped) << "the job stopped while another read held its events";
  events_->release();
  first.join();
  stop.join();

  auto info = std::make_unique<rdc_job_info_t>();
  ASSERT_EQ(cache_->rdc_job_get_stats(job, gauges_, info.get()), RDC_ST_OK);
  ASSERT_EQ(info->num_processes, 1u);
  EXPECT_EQ(info->processes[0].pid, 42u);
  EXPECT_NE(info->processes[0].stop_time, 0u);
}

TEST_F(WatchTable, EveryHealthWatchOnAGpuGetsItsSamples) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0});
  ASSERT_EQ(watch_table_.rdc_health_set(a, RDC_HEALTH_WATCH_PCIE), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_health_set(b, RDC_HEALTH_WATCH_PCIE), RDC_ST_OK);

  // The first values were 0; the telemetry module reads 7000000 replays.
  update_all();
  for (rdc_gpu_group_t g : {a, b}) {
    rdc_field_value latest = {};
    ASSERT_EQ(cache_->rdc_health_get_values(g, 0, RDC_HEALTH_PCIE_REPLAY_COUNT, 0, UINT64_MAX,
                                            nullptr, &latest),
              RDC_ST_OK);
    EXPECT_EQ(latest.value.l_int, 7000000) << "group " << g;
  }
}

// A read of slow fields can take seconds; the watch, job and health calls of every client do not
// wait for it.
TEST_F(WatchTable, ASlowReadHoldsUpNoWatchJobOrHealthCall) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  const rdc_field_grp_t power = field_group(RDC_FI_POWER_USAGE);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, util, 1, 60, 10), RDC_ST_OK);
  auto& telemetry = *modules_->telemetry;
  HeldUpdate update(telemetry, [this] { update_all(); });
  ASSERT_TRUE(telemetry.wait_for_held_read());

  auto calls = std::async(std::launch::async, [this, gpus, util, power] {
    char job[64] = "job";
    return std::vector<rdc_status_t>{
        watch_table_.rdc_field_watch(gpus, power, 1, 60, 10),
        watch_table_.rdc_field_unwatch(gpus, util),
        watch_table_.rdc_job_start_stats(gpus, job, 1, gauges_),
        watch_table_.rdc_job_stop_stats(job, gauges_),
        watch_table_.rdc_health_set(gpus, RDC_HEALTH_WATCH_PCIE),
        watch_table_.rdc_health_clear(gpus),
    };
  });
  const bool returned = calls.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  update.release();
  ASSERT_TRUE(returned) << "the calls waited for the read";
  EXPECT_EQ(calls.get(), std::vector<rdc_status_t>(6, RDC_ST_OK));
  // The read ended after the unwatch of util, whose value the cache did not take.
  EXPECT_EQ(readable_samples(0, RDC_FI_GPU_UTIL), 0u);
}

// A job or health watch that starts during a read gets none of its values, which can be older
// than the job or watch; one that started before gets them.
TEST_F(WatchTable, AReadGivesItsValuesOnlyToJobsAndHealthWatchesBeforeIt) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0});
  char job_a[64] = "job-a";
  char job_b[64] = "job-b";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(a, job_a, 1, gauges_), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_health_set(a, RDC_HEALTH_WATCH_PCIE), RDC_ST_OK);
  auto& telemetry = *modules_->telemetry;
  HeldUpdate update(telemetry, [this] { update_all(); });
  ASSERT_TRUE(telemetry.wait_for_held_read());

  auto starts = std::async(std::launch::async, [this, b, &job_b] {
    return std::vector<rdc_status_t>{watch_table_.rdc_job_start_stats(b, job_b, 1, gauges_),
                                     watch_table_.rdc_health_set(b, RDC_HEALTH_WATCH_PCIE)};
  });
  const bool returned = starts.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  update.release();
  ASSERT_TRUE(returned) << "the starts waited for the read";
  ASSERT_EQ(starts.get(), std::vector<rdc_status_t>(2, RDC_ST_OK));

  for (const char* job : {job_a, job_b}) {
    auto info = std::make_unique<rdc_job_info_t>();
    ASSERT_EQ(cache_->rdc_job_get_stats(job, gauges_, info.get()), RDC_ST_OK);
    // The read's power sample of GPU 0: 7 W.
    EXPECT_EQ(info->gpus[0].power_usage.max_value, job == job_a ? 7u : 0u) << job;
  }
  for (rdc_gpu_group_t g : {a, b}) {
    // The first value of a health watch is 0; the read's is 7000000.
    rdc_field_value latest = {};
    ASSERT_EQ(cache_->rdc_health_get_values(g, 0, RDC_HEALTH_PCIE_REPLAY_COUNT, 0, UINT64_MAX,
                                            nullptr, &latest),
              RDC_ST_OK);
    EXPECT_EQ(latest.value.l_int, g == a ? 7000000 : 0) << "group " << g;
  }
}

// A field that another watch still holds keeps the values of a read during which one of its
// watches ended.
TEST_F(WatchTable, AReadKeepsTheValuesOfAFieldThatAnotherWatchHolds) {
  const rdc_gpu_group_t a = group("a", {0});
  const rdc_gpu_group_t b = group("b", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  ASSERT_EQ(watch_table_.rdc_field_watch(a, util, 1, 60, 10), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(b, util, 1, 60, 10), RDC_ST_OK);
  auto& telemetry = *modules_->telemetry;
  HeldUpdate update(telemetry, [this] { update_all(); });
  ASSERT_TRUE(telemetry.wait_for_held_read());

  auto unwatch = std::async(std::launch::async,
                            [this, a, util] { return watch_table_.rdc_field_unwatch(a, util); });
  const bool returned = unwatch.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  update.release();
  ASSERT_TRUE(returned) << "the unwatch waited for the read";
  EXPECT_EQ(unwatch.get(), RDC_ST_OK);
  EXPECT_EQ(readable_samples(0, RDC_FI_GPU_UTIL), 1u);
}

// Reads run one at a time: a job or health watch that starts during a read is told apart by the
// number of the reads before it.
TEST_F(WatchTable, AReadWaitsForTheReadBeforeIt) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t util = field_group(RDC_FI_GPU_UTIL);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, util, 1, 60, 10), RDC_ST_OK);
  auto& telemetry = *modules_->telemetry;
  HeldUpdate first(telemetry,
                   [this] { EXPECT_EQ(watch_table_.rdc_field_update_all(), RDC_ST_OK); });
  ASSERT_TRUE(telemetry.wait_for_held_read());

  // util, read every microsecond, is due again at once.
  std::thread second([this] { EXPECT_EQ(watch_table_.rdc_field_update_all(), RDC_ST_OK); });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const int started = telemetry.reads_started();
  first.release();
  second.join();
  EXPECT_EQ(started, 1) << "a read started during the read before it";
  EXPECT_EQ(telemetry.reads_started(), 2);
}

TEST_F(WatchTable, EventSamplesFollowTheSampleLimitOfTheirWatch) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  // Samples are kept for 60 s, and 2 at most.
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, faults, 1000000, 60, 2), RDC_ST_OK);
  const uint64_t now = now_ms();
  for (int i = 1; i <= 4; i++) {
    deliver(0, RDC_EVNT_NOTIF_VMFAULT, "fault " + std::to_string(i), now + i);
  }
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);

  update_all();
  EXPECT_EQ(cached_events(0, RDC_EVNT_NOTIF_VMFAULT),
            (std::vector<std::string>{"fault 3", "fault 4"}));
}

// The watch gives its limits to the cache: they hold for each new sample, before any clean-up.
TEST_F(WatchTable, AWatchsSampleLimitHoldsBeforeTheFirstCleanUp) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, faults, 1000000, 60, 2), RDC_ST_OK);
  const uint64_t now = now_ms();
  for (int i = 1; i <= 4; i++) {
    deliver(0, RDC_EVNT_NOTIF_VMFAULT, "fault " + std::to_string(i), now + i);
  }
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);

  // No update_all(), which would clean up
  EXPECT_EQ(cached_events(0, RDC_EVNT_NOTIF_VMFAULT),
            (std::vector<std::string>{"fault 3", "fault 4"}));
}

TEST_F(WatchTable, ASampleLimitHoldsForEachUpdate) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  // Due at every update, and 2 samples at most
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, field_group(RDC_FI_POWER_USAGE), 1, 60, 2),
            RDC_ST_OK);
  for (int i = 0; i < 5; i++) {
    ASSERT_EQ(update_all(), std::vector<RdcFieldKey>{RdcFieldKey(0, RDC_FI_POWER_USAGE)});
  }
  // The first update also cleaned up, the next four, within a second of it, did not.
  EXPECT_EQ(readable_samples(0, RDC_FI_POWER_USAGE), 2u);
}

// A field's limits are the largest that its watches set. A job watches its fields with limits
// of 0: starting one keeps the samples that another watch of those fields holds.
TEST_F(WatchTable, AJobKeepsTheSamplesThatAnotherWatchHolds) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  // Due at every update; kept for 60 s, 10 at most
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, field_group(RDC_FI_POWER_USAGE), 1, 60, 10),
            RDC_ST_OK);
  for (int i = 0; i < 3; i++) {
    update_all();
  }
  ASSERT_EQ(readable_samples(0, RDC_FI_POWER_USAGE), 3u);

  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(gpus, job, 1, gauges_), RDC_ST_OK);
  EXPECT_EQ(readable_samples(0, RDC_FI_POWER_USAGE), 3u);
  update_all();
  EXPECT_EQ(readable_samples(0, RDC_FI_POWER_USAGE), 4u);
}

TEST_F(WatchTable, EventSamplesFollowTheAgeLimitOfTheirWatch) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  // Samples are kept for 60 s, and 10 at most: only the age can remove one of these three.
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, faults, 1000000, 60, 10), RDC_ST_OK);
  const uint64_t now = now_ms();
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "old", now - 120000);
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "fault 1", now + 1);
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "fault 2", now + 2);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);

  update_all();
  EXPECT_EQ(cached_events(0, RDC_EVNT_NOTIF_VMFAULT),
            (std::vector<std::string>{"fault 1", "fault 2"}));
}

TEST_F(WatchTable, EventSamplesOfAnUnwatchedFieldStillAgeOut) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  // Samples are kept for 1 s, and 10 at most. "old" is 600 ms old when it arrives.
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, faults, 1000000, 1, 10), RDC_ST_OK);
  const uint64_t now = now_ms();
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "old", now - 600);
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "new", now);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_unwatch(gpus, faults), RDC_ST_OK);

  // The clean-up keeps applying the limits of the watch that cached them: "old" is over 1 s old
  // now, and is dropped, not only hidden from reads.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  update_all();
  EXPECT_EQ(held_samples(0, RDC_EVNT_NOTIF_VMFAULT), 1u);
  EXPECT_EQ(cached_events(0, RDC_EVNT_NOTIF_VMFAULT), (std::vector<std::string>{"new"}));
  // The telemetry module never watched the event field, so it is not told to stop.
  EXPECT_TRUE(modules_->telemetry->unwatched.empty());
}

TEST_F(WatchTable, EverySampleOfAnUnwatchedFieldAgesOut) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  // Samples are kept for 1 s, and 1000 at most.
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, faults, 1000000, 1, 1000), RDC_ST_OK);
  // 1000 events of one millisecond 700 ms ago, the field's last update. The cache dates them a
  // millisecond apart, the last one 999 ms later.
  const uint64_t then = now_ms() - 700;
  for (int i = 0; i < 1000; i++) {
    deliver(0, RDC_EVNT_NOTIF_VMFAULT, "fault " + std::to_string(i), then);
  }
  while (!events_->queued.empty()) {
    ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  }
  ASSERT_EQ(watch_table_.rdc_field_unwatch(gpus, faults), RDC_ST_OK);

  // 400 ms later the field's last update is more than 1 s old, but the cache dated its last
  // samples less: the clean-up keeps them.
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  update_all();
  ASSERT_GT(held_samples(0, RDC_EVNT_NOTIF_VMFAULT), 0u);
  // The next clean-up, a second later, evicts them too.
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  update_all();
  EXPECT_EQ(held_samples(0, RDC_EVNT_NOTIF_VMFAULT), 0u);
}

TEST_F(WatchTable, EventFieldsAreNotWatchedByTheTelemetryModule) {
  modules_->telemetry->supported = {RDC_FI_GPU_UTIL};
  const rdc_gpu_group_t gpus = group("gpus", {0});
  rdc_field_t fields[] = {RDC_EVNT_NOTIF_VMFAULT, RDC_FI_GPU_UTIL};
  rdc_field_grp_t both = 0;
  ASSERT_EQ(groups_->rdc_group_field_create(2, fields, "both", &both), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, both, 1000000, 60, 10), RDC_ST_OK);
  EXPECT_EQ(modules_->telemetry->watched,
            std::vector<RdcFieldKey>{RdcFieldKey(0, RDC_FI_GPU_UTIL)});
}

TEST_F(WatchTable, AWatchOfEventFieldsOnlyWaitsForTheCleanUp) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  // Due every microsecond, if an event field were ever due.
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, field_group(RDC_EVNT_NOTIF_VMFAULT), 1, 60, 2),
            RDC_ST_OK);
  update_all();  // also the clean-up, due again a second from now
  // The wake-up that the updater's loop would get (the loop itself is not run here). If an event
  // field were due, it would be 0.
  EXPECT_GT(watch_table_.ms_until_next_update(), 100u);
}

TEST_F(WatchTable, EventsThatNoWatchHoldsAreNotCached) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  char job[64] = "job";
  ASSERT_EQ(watch_table_.rdc_job_start_stats(gpus, job, 1, gauges_), RDC_ST_OK);
  deliver(0, RDC_EVNT_NOTIF_PROCESS_START, "PID: 42  task: p", now_ms());
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);

  // The job lists the process; no watch holds the event field, so the cache keeps nothing.
  auto info = std::make_unique<rdc_job_info_t>();
  ASSERT_EQ(cache_->rdc_job_get_stats(job, gauges_, info.get()), RDC_ST_OK);
  EXPECT_EQ(info->num_processes, 1u);
  EXPECT_TRUE(cached_events(0, RDC_EVNT_NOTIF_PROCESS_START).empty());
}

TEST_F(WatchTable, EventsAfterTheUnwatchAreNotCached) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  const rdc_field_grp_t faults = field_group(RDC_EVNT_NOTIF_VMFAULT);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, faults, 1000000, 60, 10), RDC_ST_OK);
  const uint64_t now = now_ms();
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "watched", now);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_unwatch(gpus, faults), RDC_ST_OK);
  deliver(0, RDC_EVNT_NOTIF_VMFAULT, "unwatched", now + 1);
  ASSERT_EQ(watch_table_.rdc_field_listen_notif(0), RDC_ST_OK);

  // The samples of the watch stay until they age out; none is added after the unwatch.
  EXPECT_EQ(cached_events(0, RDC_EVNT_NOTIF_VMFAULT), (std::vector<std::string>{"watched"}));
}

TEST_F(WatchTable, EventFieldsAreNotRead) {
  const rdc_gpu_group_t gpus = group("gpus", {0});
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, field_group(RDC_EVNT_NOTIF_VMFAULT), 1, 60, 2),
            RDC_ST_OK);
  ASSERT_EQ(watch_table_.rdc_field_watch(gpus, field_group(RDC_FI_GPU_UTIL), 1, 60, 2), RDC_ST_OK);
  EXPECT_EQ(update_all(), std::vector<RdcFieldKey>{RdcFieldKey(0, RDC_FI_GPU_UTIL)});
}

// A job on GPU 0 whose field group holds only the power usage, in the cache alone.
class JobStats : public ::testing::Test {
 protected:
  void SetUp() override {
    rdc_group_info_t gpus = {};
    gpus.count = 1;
    gpus.entity_ids[0] = 0;
    rdc_field_group_info_t fields = {};
    fields.count = 1;
    fields.field_ids[0] = RDC_FI_POWER_USAGE;
    gauges_[{0, RDC_FI_GPU_MEMORY_TOTAL}] = 1ull << 34;
    ASSERT_EQ(cache_.rdc_job_start_stats(job_, gpus, fields, gauges_), RDC_ST_OK);
    cache_.rdc_job_start_done(job_);  // as the watch table does once the whole start worked
  }

  void process_event(rdc_field_t field, const char* text) {
    rdc_field_value value = {};
    value.field_id = field;
    value.type = STRING;
    value.ts = now_ms();
    strncpy(value.value.str, text, sizeof(value.value.str) - 1);
    cache_.rdc_update_job_stats(0, job_, value);
  }

  void power(uint64_t ts_ms, int64_t microwatts) {
    rdc_field_value value = {};
    value.field_id = RDC_FI_POWER_USAGE;
    value.type = INTEGER;
    value.ts = ts_ms;
    value.value.l_int = microwatts;
    cache_.rdc_update_job_stats(0, job_, value);
  }

  std::unique_ptr<rdc_job_info_t> stats() {
    auto info = std::make_unique<rdc_job_info_t>();
    EXPECT_EQ(cache_.rdc_job_get_stats(job_, gauges_, info.get()), RDC_ST_OK);
    return info;
  }

  amd::rdc::RdcCacheManagerImpl cache_;
  char job_[64] = "job";
  rdc_gpu_gauges_t gauges_;
};

TEST_F(JobStats, ProcessEventWithoutAPidIsIgnored) {
  process_event(RDC_EVNT_NOTIF_PROCESS_START, "unexpected text");
  EXPECT_EQ(stats()->num_processes, 0u);
}

TEST_F(JobStats, ProcessWithoutATaskNameIsKept) {
  process_event(RDC_EVNT_NOTIF_PROCESS_START, "PID: 77  task: ");
  auto info = stats();
  ASSERT_EQ(info->num_processes, 1u);
  EXPECT_EQ(info->processes[0].pid, 77u);
}

TEST_F(JobStats, AJobListsItsFirstProcessesAndLogsTheRestOnce) {
  testing::internal::CaptureStdout();
  for (uint32_t pid = 1; pid <= RDC_MAX_NUM_PROCESSES_STATUS + 2; pid++) {
    process_event(RDC_EVNT_NOTIF_PROCESS_START,
                  ("PID: " + std::to_string(pid) + "  task: p").c_str());
  }
  const std::string log = testing::internal::GetCapturedStdout();

  auto info = stats();
  ASSERT_EQ(info->num_processes, static_cast<uint32_t>(RDC_MAX_NUM_PROCESSES_STATUS));
  EXPECT_EQ(info->processes[RDC_MAX_NUM_PROCESSES_STATUS - 1].pid,
            static_cast<uint32_t>(RDC_MAX_NUM_PROCESSES_STATUS));
  const std::string dropped = "more than " + std::to_string(RDC_MAX_NUM_PROCESSES_STATUS);
  const size_t first = log.find(dropped);
  ASSERT_NE(first, std::string::npos) << log;
  EXPECT_EQ(log.find(dropped, first + 1), std::string::npos) << log;
}

TEST_F(JobStats, EnergyIgnoresASampleThatGoesBack) {
  power(1000, 100000000);  // 100 W from 1 s
  power(2000, 100000000);  // 100 J
  power(1500, 100000000);  // older than the last one
  power(3000, 100000000);  // 100 J more
  EXPECT_EQ(stats()->gpus[0].energy_consumed, 200u);
}

TEST_F(JobStats, EnergyOfAHugePowerReadingDoesNotOverflow) {
  power(1000, 100000000000000000);  // 1e11 W
  power(2000, 100000000000000000);  // 1e11 J in a second; 1e20 as an integer product
  EXPECT_EQ(stats()->gpus[0].energy_consumed, 100000000000u);
}

TEST_F(JobStats, EnergyIgnoresANegativePowerReading) {
  power(1000, 5000000);
  power(2000, -1);
  power(3000, 5000000);  // 10 J: 5 W for the 2 s since the last valid sample
  EXPECT_EQ(stats()->gpus[0].energy_consumed, 10u);
}

TEST_F(JobStats, EnergyKeepsFractionsOfAJoule) {
  power(1000, 5000000);  // 5 W
  for (uint64_t ts = 1100; ts <= 2000; ts += 100) {
    power(ts, 5000000);  // 0.5 J each
  }
  EXPECT_EQ(stats()->gpus[0].energy_consumed, 5u);
}

rdc_field_value util_sample(uint64_t ts, int64_t value) {
  rdc_field_value sample = {};
  sample.field_id = RDC_FI_GPU_UTIL;
  sample.status = RDC_ST_OK;
  sample.type = INTEGER;
  sample.ts = ts;
  sample.value.l_int = value;
  return sample;
}

// The values that a client loop over rdc_field_get_value_since() gets, from since 0 on; every
// next_since must be later than the sample it came with.
std::vector<int64_t> values_since(amd::rdc::RdcCacheManagerImpl& cache) {
  std::vector<int64_t> values;
  uint64_t since = 0;
  for (int i = 0; i < 10; i++) {
    rdc_field_value value = {};
    uint64_t next = 0;
    if (cache.rdc_field_get_value_since(0, RDC_FI_GPU_UTIL, since, &next, &value) != RDC_ST_OK) {
      break;
    }
    values.push_back(value.value.l_int);
    EXPECT_GT(next, value.ts);
    since = next;
  }
  return values;
}

TEST(Cache, ValueSinceReturnsEachSampleOnce) {
  amd::rdc::RdcCacheManagerImpl cache;
  for (int64_t i = 0; i < 3; i++) {
    cache.rdc_update_cache(0, util_sample(1000 + i, i));
  }
  EXPECT_EQ(values_since(cache), (std::vector<int64_t>{0, 1, 2}));
}

TEST(Cache, ValueSinceReturnsEachSampleThatSharesItsMillisecond) {
  amd::rdc::RdcCacheManagerImpl cache;
  cache.rdc_update_cache(0, util_sample(1000, 1));
  cache.rdc_update_cache(0, util_sample(1000, 2));
  cache.rdc_update_cache(0, util_sample(1001, 3));
  EXPECT_EQ(values_since(cache), (std::vector<int64_t>{1, 2, 3}));
}

// A sample that shares a millisecond with the one before, or comes in with an earlier timestamp,
// is cached a millisecond after it, so the samples keep their order.
TEST(Cache, ASampleIsCachedLaterThanTheOneBefore) {
  amd::rdc::RdcCacheManagerImpl cache;
  cache.rdc_update_cache(0, util_sample(1005, 1));
  cache.rdc_update_cache(0, util_sample(1005, 2));
  cache.rdc_update_cache(0, util_sample(1003, 3));
  cache.rdc_update_cache(0, util_sample(1010, 4));
  std::vector<uint64_t> ts;
  uint64_t since = 0;
  rdc_field_value value = {};
  uint64_t next = 0;
  while (cache.rdc_field_get_value_since(0, RDC_FI_GPU_UTIL, since, &next, &value) == RDC_ST_OK &&
         ts.size() < 10) {
    ts.push_back(value.ts);
    since = next;
  }
  EXPECT_EQ(ts, (std::vector<uint64_t>{1005, 1006, 1007, 1010}));
}

TEST(Cache, WarnsOnceAboveItsSampleThreshold) {
  amd::rdc::RdcCacheManagerImpl cache(10);
  testing::internal::CaptureStdout();
  for (uint64_t ts = 1; ts <= 30; ts++) {
    cache.rdc_update_cache(0, util_sample(ts, 1));
  }
  const std::string log = testing::internal::GetCapturedStdout();
  const size_t first = log.find("more than 10 samples");
  ASSERT_NE(first, std::string::npos) << log;
  EXPECT_EQ(log.find("more than 10 samples", first + 1), std::string::npos) << log;
}

TEST(Cache, CountsOnlyTheSamplesItHolds) {
  amd::rdc::RdcCacheManagerImpl cache(10);
  const uint64_t now = now_ms();
  testing::internal::CaptureStdout();
  // 10 samples are not more than 10. Eviction leaves 2 of them, and the 8 more stay within its
  // limit of 2: a count that missed the drops would reach 18.
  for (uint64_t i = 0; i < 10; i++) {
    cache.rdc_update_cache(0, util_sample(now + i, 1));
  }
  EXPECT_EQ(cache.evict_cache(0, RDC_FI_GPU_UTIL, 2, 3600), RDC_ST_OK);
  for (uint64_t i = 10; i < 18; i++) {
    cache.rdc_update_cache(0, util_sample(now + i, 1));
  }
  const std::string log = testing::internal::GetCapturedStdout();
  EXPECT_EQ(log.find("more than 10 samples"), std::string::npos) << log;
}

}  // namespace
