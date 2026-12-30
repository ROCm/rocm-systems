/*
Copyright (c) 2020 - present Advanced Micro Devices, Inc. All rights reserved.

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

#include "rdc_lib/impl/RdcWatchTableImpl.h"

#include <sys/time.h>

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

#include "amd_smi/amdsmi.h"
#include "common/rdc_utils.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/impl/RdcMetricFetcherImpl.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

RdcWatchTableImpl::RdcWatchTableImpl(const RdcGroupSettingsPtr& group_settings,
                                     const RdcCacheManagerPtr& cache_mgr,
                                     const RdcMetricFetcherPtr& metric_fetcher,
                                     const RdcModuleMgrPtr& module_mgr,
                                     const RdcNotificationPtr& notif)
    : group_settings_(group_settings),
      cache_mgr_(cache_mgr),
      metric_fetcher_(metric_fetcher),
      rdc_module_mgr_(module_mgr),
      notifications_(notif),
      last_cleanup_time_(0) {}

rdc_status_t RdcWatchTableImpl::rdc_job_start_stats(rdc_gpu_group_t group_id, const char job_id[64],
                                                    uint64_t update_freq,
                                                    const rdc_gpu_gauges_t& gpu_gauges) {
  std::lock_guard<std::mutex> job_guard(job_mutex_);
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    if (job_watch_table_.find(job_id) != job_watch_table_.end()) {
      return RDC_ST_ALREADY_EXIST;
    }
  } while (0);

  std::vector<RdcFieldKey> fields_in_watch;
  rdc_status_t result = get_fields_from_group(group_id, JOB_FIELD_ID, fields_in_watch);
  if (result != RDC_ST_OK) {
    return result;
  }
  if (fields_in_watch.size() == 0) {
    RDC_LOG(RDC_ERROR, "Fail to start job " << job_id << ". The group " << group_id
                                            << " must contain at least one GPU.");
    return RDC_ST_NOT_FOUND;
  }

  // Add process start/stop for all jobs
  rdc_group_info_t ginfo;
  result = group_settings_->rdc_group_gpu_get_info(group_id, &ginfo);
  if (result != RDC_ST_OK) {
    return result;
  }
  if (ginfo.count > RDC_MAX_NUM_GPUS_PER_JOB) {
    RDC_LOG(RDC_ERROR, "Fail to start job " << job_id << ". The group " << group_id << " has "
                                            << ginfo.count << " GPUs; a job holds at most "
                                            << RDC_MAX_NUM_GPUS_PER_JOB << ".");
    return RDC_ST_MAX_LIMIT;
  }

  for (uint32_t ix = 0; ix < ginfo.count; ++ix) {
    uint32_t gpu = ginfo.entity_ids[ix];
    fields_in_watch.emplace_back(gpu, RDC_EVNT_NOTIF_PROCESS_START);
    fields_in_watch.emplace_back(gpu, RDC_EVNT_NOTIF_PROCESS_END);
  }

  rdc_field_group_info_t finfo;

  result = group_settings_->rdc_group_field_get_info(JOB_FIELD_ID, &finfo);
  if (result != RDC_ST_OK) {
    return result;
  }

  // RDC watches the job fields of a group for one job at a time. Checked
  // before the job takes room, so a start that conflicts changes nothing;
  // rdc_field_watch() checks again below.
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    auto watch = watch_table_.find({group_id, JOB_FIELD_ID});
    if (watch != watch_table_.end() && watch->second.is_watching) {
      return RDC_ST_CONFLICT;
    }
  } while (0);

  // Fails when the cache holds the most jobs it keeps and all of them run.
  result = cache_mgr_->rdc_job_start_stats(job_id, ginfo, finfo, gpu_gauges);
  if (result == RDC_ST_MAX_LIMIT && stop_orphaned_job(gpu_gauges)) {
    // stop_orphaned_job() passes over at most one running job per live group,
    // its last, and RDC keeps at most RDC_MAX_NUM_GROUPS groups, so 256
    // running jobs always include one to stop: clients do not get
    // RDC_ST_MAX_LIMIT.
    result = cache_mgr_->rdc_job_start_stats(job_id, ginfo, finfo, gpu_gauges);
  }
  if (result != RDC_ST_OK) {
    return result;
  }

  JobWatchTableEntry jentry{group_id, fields_in_watch, next_start_order_++};
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    jentry.reads_before = reads_;
    job_watch_table_.insert({job_id, jentry});
  } while (0);

  // At last, when every thing sets up, starts to watch the fields.
  result = rdc_field_watch(group_id, JOB_FIELD_ID, update_freq, 0, 0);
  if (result == RDC_ST_OK) {
    std::vector<RdcFieldKey> proc_events;
    for (uint32_t ix = 0; ix < ginfo.count; ++ix) {
      uint32_t gpu = ginfo.entity_ids[ix];
      proc_events.emplace_back(gpu, RDC_EVNT_NOTIF_PROCESS_START);
      proc_events.emplace_back(gpu, RDC_EVNT_NOTIF_PROCESS_END);
    }
    result = notifications_->add_event_listeners(proc_events);
    // Recorded whatever the result: the listeners stay added until the job leaves the table.
    do {  //< lock guard for thread safe
      std::lock_guard<std::mutex> guard(watch_mutex_);
      job_listeners_[job_id] = proc_events;
    } while (0);
    // The group was destroyed while the job started: the clean-up that removed its job watch ran
    // before the listeners were recorded, so release them here.
    std::vector<RdcFieldKey> unused;
    if (get_fields_from_group(group_id, JOB_FIELD_ID, unused) != RDC_ST_OK) {
      release_job_listeners(job_id);
    }
    if (result != RDC_ST_OK) {
      // drop_job() below removes the job's listeners.
      rdc_field_unwatch(group_id, JOB_FIELD_ID);
    }
  }
  if (result != RDC_ST_OK) {
    // A job that fails to start leaves nothing behind. rdc_field_watch() fails
    // with RDC_ST_CONFLICT when the group's job fields are watched already,
    // for example by another job; that watch stays.
    drop_job(job_id);
    return result;
  }
  // rdc_job_get_stats() finds the job only now: the start could still fail above.
  cache_mgr_->rdc_job_start_done(job_id);
  // Only a job that started makes room, by removing a stopped job.
  cache_mgr_->evict_jobs();
  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::rdc_job_stop_stats(const char job_id[64],
                                                   const rdc_gpu_gauges_t& gpu_gauge) {
  std::lock_guard<std::mutex> job_guard(job_mutex_);
  return stop_job(job_id, gpu_gauge);
}

rdc_status_t RdcWatchTableImpl::stop_job(const char job_id[64], const rdc_gpu_gauges_t& gpu_gauge) {
  uint32_t job_group_id;
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    auto job = job_watch_table_.find(job_id);
    if (job == job_watch_table_.end()) {
      return RDC_ST_NOT_FOUND;
    }
    job_group_id = job->second.group_id;
  } while (0);

  // Before the unwatch, so that a stop that fails still releases the job's process events.
  release_job_listeners(job_id);

  rdc_status_t result = rdc_field_unwatch(job_group_id, JOB_FIELD_ID);
  if (result != RDC_ST_OK) {
    return result;
  }
  return stop_job_stats(job_id, gpu_gauge);
}

rdc_status_t RdcWatchTableImpl::stop_job_stats(const char job_id[64],
                                               const rdc_gpu_gauges_t& gpu_gauge) {
  // The job's listeners go with it: stop_orphaned_job() stops a job here, without stop_job().
  erase_job(job_id);
  return cache_mgr_->rdc_job_stop_stats(job_id, gpu_gauge);
}

rdc_status_t RdcWatchTableImpl::drop_job(const char job_id[64]) {
  erase_job(job_id);
  return cache_mgr_->rdc_job_remove(job_id);
}

bool RdcWatchTableImpl::stop_orphaned_job(const rdc_gpu_gauges_t& gpu_gauge) {
  // Running jobs without a group of their own: a group can be destroyed while
  // its job runs, and once a client unwatches a group's job fields, another
  // job can start on the group, and the group's earlier jobs share its watch.
  // They run until a client stops or removes them.
  struct RunningJob {
    uint64_t start_order;
    std::string job_id;
    rdc_gpu_group_t group_id;
  };
  std::vector<RunningJob> running;
  std::map<rdc_gpu_group_t, uint64_t> last_start;
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    for (const auto& job : job_watch_table_) {
      running.push_back({job.second.start_order, job.first, job.second.group_id});
      uint64_t& last = last_start[job.second.group_id];
      last = std::max(last, job.second.start_order);
    }
  } while (0);
  std::sort(running.begin(), running.end(),
            [](const RunningJob& a, const RunningJob& b) { return a.start_order < b.start_order; });

  for (const auto& job : running) {
    if (job.start_order < last_start[job.group_id]) {
      RDC_LOG(RDC_INFO,
              "Stopping job " << job.job_id << ", whose GPU group runs a later job, to make room");
      // Only its stats: its watch is the later job's.
      return stop_job_stats(job.job_id.c_str(), gpu_gauge) == RDC_ST_OK;
    }
    rdc_group_info_t ginfo{};
    if (group_settings_->rdc_group_gpu_get_info(job.group_id, &ginfo) == RDC_ST_GROUP_NOT_FOUND) {
      RDC_LOG(RDC_INFO,
              "Stopping job " << job.job_id << ", whose GPU group was destroyed, to make room");
      // The stats stop even when the unwatch fails, for example because a
      // client unwatched the group's job fields already.
      if (stop_job(job.job_id.c_str(), gpu_gauge) == RDC_ST_OK) {
        return true;
      }
      return stop_job_stats(job.job_id.c_str(), gpu_gauge) == RDC_ST_OK;
    }
  }
  return false;
}

rdc_status_t RdcWatchTableImpl::rdc_job_remove(const char job_id[64]) {
  std::lock_guard<std::mutex> job_guard(job_mutex_);
  rdc_gpu_gauges_t gpu_gauge;
  stop_job(job_id, gpu_gauge);
  // The job goes even when it cannot be stopped.
  return drop_job(job_id);
}

rdc_status_t RdcWatchTableImpl::rdc_job_remove_all() {
  std::lock_guard<std::mutex> job_guard(job_mutex_);
  // Get all the job ids;
  std::vector<std::string> v;
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    for (auto ite = job_watch_table_.begin(); ite != job_watch_table_.end(); ite++) {
      v.push_back(ite->first);
    }
  } while (0);

  // Stop them
  for (auto job = v.begin(); job != v.end(); job++) {
    rdc_gpu_gauges_t gpu_gauge;
    stop_job(job->c_str(), gpu_gauge);
  }

  // The jobs go even when they cannot be stopped, and so do their listeners.
  for (auto job = v.begin(); job != v.end(); job++) {
    release_job_listeners(*job);
  }
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    job_watch_table_.clear();
    job_processes_.clear();
  } while (0);
  return cache_mgr_->rdc_job_remove_all();
}

rdc_status_t RdcWatchTableImpl::get_fields_from_group(rdc_gpu_group_t group_id,
                                                      rdc_field_grp_t field_group_id,
                                                      std::vector<RdcFieldKey>& fields) {
  rdc_field_group_info_t finfo;
  rdc_group_info_t ginfo;
  rdc_status_t result = group_settings_->rdc_group_gpu_get_info(group_id, &ginfo);
  if (result != RDC_ST_OK) {
    return result;
  }

  result = group_settings_->rdc_group_field_get_info(field_group_id, &finfo);
  if (result != RDC_ST_OK) {
    return result;
  }

  for (uint32_t i = 0; i < ginfo.count; i++) {    // GPUs
    for (uint32_t j = 0; j < finfo.count; j++) {  // Fields
      fields.push_back(RdcFieldKey({ginfo.entity_ids[i], finfo.field_ids[j]}));
    }
  }

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::rdc_field_watch(rdc_gpu_group_t group_id,
                                                rdc_field_grp_t field_group_id,
                                                uint64_t update_freq, double max_keep_age,
                                                uint32_t max_keep_samples) {
  std::lock_guard<std::mutex> guard(watch_mutex_);
  RdcFieldGroupKey gkey({group_id, field_group_id});

  // Get individual fields for the watch. First: a group destroyed while watched is not found,
  // also before the clean-up removes its old watch.
  std::vector<RdcFieldKey> fields_in_watch;
  rdc_status_t result = get_fields_from_group(group_id, field_group_id, fields_in_watch);
  if (result != RDC_ST_OK) {
    return result;
  }

  auto table_iter = watch_table_.find(gkey);

  // Already in the watch table
  if (table_iter != watch_table_.end()) {
    if (table_iter->second.is_watching) {
      return RDC_ST_CONFLICT;
    } else {  // delete to overwrite
      watch_table_.erase(table_iter);
    }
  }

  // The field settings for this watch
  FieldSettings f;
  f.update_freq = update_freq;
  f.max_keep_age = max_keep_age;
  f.max_keep_samples = max_keep_samples;
  f.last_update_time = 0;
  f.is_watching = true;

  // See if any of the fields are notification fields, and listen for them, if so. The unwatch
  // removes exactly these listeners, whatever happens to the group meanwhile.
  std::vector<RdcFieldKey> event_fields;
  for (const auto& field : fields_in_watch) {
    if (notifications_->is_notification_event(field.second)) {
      event_fields.push_back(field);
    }
  }
  // A record left by an earlier watch of the key, if any. There is none today: a key that is
  // watching returned RDC_ST_CONFLICT above, and rdc_field_unwatch() releases the record before
  // the watch stops. This guards code that would drop a watch without unwatching it.
  release_watch_listeners(gkey);
  if (!event_fields.empty()) {
    result = notifications_->add_event_listeners(event_fields);
    if (result != RDC_ST_OK) {
      RDC_LOG(RDC_DEBUG, "Error in configuring for event notification. Return " << result);
    }
    watch_listeners_[gkey] = std::move(event_fields);
  }
  // Skip not supported fields
  uint32_t unsupported_fields = 0;
  auto rdc_telemetry = rdc_module_mgr_->get_telemetry_module();
  if (rdc_telemetry) {
    uint32_t field_ids[MAX_NUM_FIELDS];
    uint32_t field_count;
    result = rdc_telemetry->rdc_telemetry_fields_query(field_ids, &field_count);
    if (result == RDC_ST_OK) {
      RDC_LOG(RDC_DEBUG, "The system support " << field_count << " fields");
      for (auto it = fields_in_watch.begin(); it != fields_in_watch.end();) {
        bool not_supported = true;
        for (uint32_t fi = 0; fi < field_count; fi++) {
          if (field_ids[fi] == it->second) {
            not_supported = false;
            break;
          }
        }
        // Event fields come from the notifications, not from the telemetry module: they stay,
        // so that the watch's limits apply to their cached samples, and are never read.
        if (not_supported && !notifications_->is_notification_event(it->second)) {
          unsupported_fields++;
          it = fields_in_watch.erase(it);
        } else {
          it++;
        }
      }  // end for
    }  // end if
  }
  if (unsupported_fields > 0) {
    RDC_LOG(RDC_DEBUG, "Skip watch " << unsupported_fields << " fields as they are not supported.");
  }

  // Update the fields_to_watch_
  auto f_in_watch_iter = fields_in_watch.begin();

  for (; f_in_watch_iter != fields_in_watch.end(); f_in_watch_iter++) {
    auto ite = fields_to_watch_.find(*f_in_watch_iter);
    if (ite == fields_to_watch_.end()) {  // A new field
      fields_to_watch_.insert({*f_in_watch_iter, f});
    } else {  // Merge the settings
      auto& f_in_table = ite->second;
      f_in_table.max_keep_age = std::max(f_in_table.max_keep_age, max_keep_age);
      f_in_table.max_keep_samples = std::max(f_in_table.max_keep_samples, max_keep_samples);
      if (f_in_table.is_watching) {  // Already watching
        f_in_table.update_freq = std::min(f_in_table.update_freq, update_freq);
      } else {  // Not watching before
        f_in_table.is_watching = true;
        f_in_table.update_freq = update_freq;
      }
    }
    // The cache keeps the field's samples within its limits from now on, not only after the
    // next clean-up. These are the merged limits of all the field's watches, not this call's: a
    // watch with tighter limits, such as a job's (0, 0), must not drop the samples that another
    // watch keeps.
    const FieldSettings& settings = fields_to_watch_.at(*f_in_watch_iter);
    cache_mgr_->evict_cache(f_in_watch_iter->first, f_in_watch_iter->second,
                            settings.max_keep_samples, settings.max_keep_age);
  }

  // Add to the watch table
  watch_table_.insert({gkey, f});

  // Notify the telemetry_module to watch those fields
  if (rdc_telemetry) {
    std::vector<rdc_gpu_field_t> fields;
    auto fields_to_watch_iter = fields_to_watch_.begin();
    for (; fields_to_watch_iter != fields_to_watch_.end(); fields_to_watch_iter++) {
      if (fields_to_watch_iter->second.is_watching &&
          !notifications_->is_notification_event(fields_to_watch_iter->first.second)) {
        fields.push_back({fields_to_watch_iter->first.first, fields_to_watch_iter->first.second});
      }
    }
    // Not for an empty list: &fields[0] would be undefined, and there is nothing to watch.
    if (!fields.empty()) {
      rdc_status_t status = rdc_telemetry->rdc_telemetry_fields_watch(fields.data(), fields.size());
      if (status != RDC_ST_OK) {
        RDC_LOG(RDC_INFO, "A telemetry library failed to watch fields: " << status);
      }
    }
  }

  return RDC_ST_OK;
}

void RdcWatchTableImpl::refresh_fields_to_watch() {
  // Unwatch will only impact the update_freq, but not the max_keep_age
  // and max_keep_samples. Walk through  watch_table_ to get new update
  // frequency for all fields and store it in update_frequencies
  std::map<RdcFieldKey, uint64_t> update_frequencies;
  for (auto watch = watch_table_.begin(); watch != watch_table_.end();) {
    // Get all fields in current table. A watch whose group or field group is gone holds none,
    // and leaves the table, also one already unwatched: its unwatch still works
    // (rdc_field_unwatch()).
    std::vector<RdcFieldKey> watch_fields;
    if (get_fields_from_group(watch->first.first, watch->first.second, watch_fields) != RDC_ST_OK) {
      release_watch_listeners(watch->first);
      // The process events of the group's jobs go with its job watch.
      if (watch->first.second == JOB_FIELD_ID) {
        release_group_job_listeners(watch->first.first);
      }
      watch = watch_table_.erase(watch);
      continue;
    }

    // Skip the table is not in watching status
    if (watch->second.is_watching == false) {
      ++watch;
      continue;
    }

    // Get the update_freq
    for (const auto& field : watch_fields) {
      auto f_in_freq_iter = update_frequencies.find(field);
      if (f_in_freq_iter == update_frequencies.end()) {
        update_frequencies.insert({field, watch->second.update_freq});
      } else {
        f_in_freq_iter->second = std::min(f_in_freq_iter->second, watch->second.update_freq);
      }
    }
    ++watch;
  }

  // Update the watched fields, and stop watching the ones that no watch holds
  std::vector<rdc_gpu_field_t> unwatch_fields;
  for (auto& field : fields_to_watch_) {
    auto freq_iter = update_frequencies.find(field.first);
    if (freq_iter != update_frequencies.end()) {
      field.second.update_freq = freq_iter->second;
    } else if (field.second.is_watching) {
      field.second.is_watching = false;
      // Notification fields have no telemetry to unwatch; their watches' listeners went with them.
      if (!notifications_->is_notification_event(field.first.second)) {
        unwatch_fields.push_back({field.first.first, field.first.second});
      }
    }
  }

  // Notify the telemetry_module to unwatch those fields
  // Not for an empty list: &unwatch_fields[0] would be undefined.
  auto rdc_telemetry = rdc_module_mgr_->get_telemetry_module();
  if (rdc_telemetry && !unwatch_fields.empty()) {
    rdc_status_t status =
        rdc_telemetry->rdc_telemetry_fields_unwatch(unwatch_fields.data(), unwatch_fields.size());
    if (status != RDC_ST_OK) {
      RDC_LOG(RDC_INFO, "A telemetry library failed to stop watching fields: " << status);
    }
  }
}

rdc_status_t RdcWatchTableImpl::rdc_field_unwatch(rdc_gpu_group_t group_id,
                                                  rdc_field_grp_t field_group_id) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  uint64_t now = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;

  std::lock_guard<std::mutex> guard(watch_mutex_);
  // First, so that the watch's event listeners go whatever happens next.
  release_watch_listeners(RdcFieldGroupKey({group_id, field_group_id}));

  // Set is_watching = false
  auto ite = watch_table_.find(RdcFieldGroupKey({group_id, field_group_id}));
  if (ite == watch_table_.end()) {
    // The watch of a group or field group that does not exist left the table when the group was
    // found gone: its unwatch still works.
    std::vector<RdcFieldKey> fields;
    const rdc_status_t group_status = get_fields_from_group(group_id, field_group_id, fields);
    return group_status == RDC_ST_GROUP_NOT_FOUND || group_status == RDC_ST_FLDGROUP_NOT_FOUND
               ? RDC_ST_OK
               : RDC_ST_NOT_FOUND;
  }
  ite->second.is_watching = false;
  ite->second.last_update_time = now;

  // Update the fields_to_watch_ from the watches that remain. That needs neither the group nor
  // the field group of this watch, which may be gone.
  refresh_fields_to_watch();
  return RDC_ST_OK;
}

void RdcWatchTableImpl::release_watch_listeners(const RdcFieldGroupKey& key) {
  auto record = watch_listeners_.find(key);
  if (record == watch_listeners_.end()) {
    return;
  }
  std::vector<RdcFieldKey> fields = std::move(record->second);
  watch_listeners_.erase(record);
  rdc_status_t result = notifications_->remove_event_listeners(fields);
  if (result != RDC_ST_OK) {
    RDC_LOG(RDC_DEBUG, "Error in stopping event notification. Return " << result);
  }
}

void RdcWatchTableImpl::release_job_listeners(const std::string& job_id) {
  std::vector<RdcFieldKey> fields;
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    auto record = job_listeners_.find(job_id);
    if (record == job_listeners_.end()) {
      return;
    }
    fields = std::move(record->second);
    job_listeners_.erase(record);
  } while (0);
  rdc_status_t result = notifications_->remove_event_listeners(fields);
  if (result != RDC_ST_OK) {
    RDC_LOG(RDC_DEBUG, "Error in stopping event notification. Return " << result);
  }
}

void RdcWatchTableImpl::release_group_job_listeners(rdc_gpu_group_t group_id) {
  for (const auto& job : job_watch_table_) {
    if (job.second.group_id != group_id) {
      continue;
    }
    auto record = job_listeners_.find(job.first);
    if (record == job_listeners_.end()) {
      continue;
    }
    std::vector<RdcFieldKey> fields = std::move(record->second);
    job_listeners_.erase(record);
    rdc_status_t result = notifications_->remove_event_listeners(fields);
    if (result != RDC_ST_OK) {
      RDC_LOG(RDC_DEBUG, "Error in stopping event notification. Return " << result);
    }
  }
}

void RdcWatchTableImpl::erase_job(const std::string& job_id) {
  std::vector<RdcFieldKey> fields;
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    job_watch_table_.erase(job_id);
    job_processes_.erase(job_id);
    // A start records its listeners only while its job is in the table, so a record found now
    // is this job's; a start of the same id after the erase records its own, for its own stop.
    auto record = job_listeners_.find(job_id);
    if (record == job_listeners_.end()) {
      return;
    }
    fields = std::move(record->second);
    job_listeners_.erase(record);
  } while (0);
  rdc_status_t result = notifications_->remove_event_listeners(fields);
  if (result != RDC_ST_OK) {
    RDC_LOG(RDC_DEBUG, "Error in stopping event notification. Return " << result);
  }
}

rdc_status_t RdcWatchTableImpl::create_health_field_group(unsigned int components,
                                                          rdc_field_grp_t* field_group_id) {
  // set filed ids
  std::vector<rdc_field_t> field_ids{};
  if (components & RDC_HEALTH_WATCH_PCIE) {
    field_ids.push_back(RDC_HEALTH_PCIE_REPLAY_COUNT);
  }

  if (components & RDC_HEALTH_WATCH_XGMI) {
    field_ids.push_back(RDC_HEALTH_XGMI_ERROR);
  }

  if (components & RDC_HEALTH_WATCH_MEM) {
    field_ids.push_back(RDC_FI_ECC_UNCORRECT_TOTAL);
    field_ids.push_back(RDC_HEALTH_RETIRED_PAGE_NUM);
    field_ids.push_back(RDC_HEALTH_PENDING_PAGE_NUM);
    field_ids.push_back(RDC_HEALTH_RETIRED_PAGE_LIMIT);
  }

  if (components & RDC_HEALTH_WATCH_EEPROM) {
    field_ids.push_back(RDC_HEALTH_EEPROM_CONFIG_VALID);
  }

  if (components & RDC_HEALTH_WATCH_THERMAL) {
    field_ids.push_back(RDC_HEALTH_THERMAL_THROTTLE_TIME);
  }

  if (components & RDC_HEALTH_WATCH_POWER) {
    field_ids.push_back(RDC_HEALTH_POWER_THROTTLE_TIME);
  }

  if (0 == field_ids.size()) {
    RDC_LOG(RDC_ERROR, "Fail to health set. The components must contain at least one watch.");
    return RDC_ST_BAD_PARAMETER;
  }

  const std::string field_group_name("health-field-group");
  return group_settings_->rdc_group_field_create(field_ids.size(), field_ids.data(),
                                                 field_group_name.c_str(), field_group_id);
}

rdc_status_t RdcWatchTableImpl::rdc_health_set(rdc_gpu_group_t group_id, unsigned int components) {
  std::lock_guard<std::mutex> health_guard(health_mutex_);
  // remove old health for same group_id
  health_clear(group_id);

  // create a field group base on the components
  rdc_field_grp_t field_group_id;
  rdc_status_t result = create_health_field_group(components, &field_group_id);
  if (result != RDC_ST_OK) {
    return result;
  }

  // get field key
  std::vector<RdcFieldKey> fields_in_watch;
  result = get_fields_from_group(group_id, field_group_id, fields_in_watch);
  if (result != RDC_ST_OK) {
    // Nothing refers to the new field group yet, so destroy it.
    group_settings_->rdc_group_field_destroy(field_group_id);
    return result;
  }

  // add to the health watch table, replacing any entry of the group
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    HealthWatchTableEntry hentry{components, field_group_id, fields_in_watch};
    hentry.reads_before = reads_;
    health_watch_table_[group_id] = hentry;
  } while (0);

  for (auto fields = fields_in_watch.begin(); fields != fields_in_watch.end(); fields++) {
    // get initial values. A field that cannot be read gets none; a check that needs it then
    // reports that it did not complete.
    rdc_field_value value;
    if (metric_fetcher_->fetch_smi_field(fields->first, fields->second, &value) != RDC_ST_OK) {
      continue;
    }

    // set initial values to cache
    cache_mgr_->rdc_health_set(group_id, fields->first, value);
  }

  // Start to watch the fields and update fields per 1 second.
  result = rdc_field_watch(group_id, field_group_id, 1000000, 1, 1);
  if (result != RDC_ST_OK) {
    // Drop the entry, the field group and the initial values.
    health_clear(group_id);
  }
  return result;
}

rdc_status_t RdcWatchTableImpl::rdc_health_get(rdc_gpu_group_t group_id, unsigned int* components) {
  if (nullptr == components) return RDC_ST_BAD_PARAMETER;

  rdc_group_info_t ginfo;
  rdc_status_t result = group_settings_->rdc_group_gpu_get_info(group_id, &ginfo);
  if (result != RDC_ST_OK) return result;

  std::lock_guard<std::mutex> guard(watch_mutex_);
  auto table_iter = health_watch_table_.find(group_id);

  // already in the health watch table
  if (table_iter != health_watch_table_.end())
    *components = table_iter->second.components;
  else
    *components = 0;

  return RDC_ST_OK;
}

bool RdcWatchTableImpl::add_health_incident(uint32_t gpu_index, rdc_health_system_t component,
                                            rdc_health_result_t health, uint32_t err_code,
                                            std::string err_msg, rdc_health_incidents_t* incident,
                                            rdc_health_response_t* response) {
  bool result = false;

  incident->gpu_index = gpu_index;
  incident->component = component;
  incident->health = health;
  incident->error.code = err_code;
  strncpy_with_null(incident->error.msg, err_msg.c_str(), MAX_HEALTH_MSG_LENGTH);

  if (incident->health > response->overall_health) response->overall_health = incident->health;
  response->incidents_count++;
  if (response->incidents_count >= HEALTH_MAX_ERROR_ITEMS) {
    RDC_LOG(RDC_INFO, "Health incidents are full!");
    result = true;
  }

  return (result);
}

rdc_status_t RdcWatchTableImpl::get_start_end_values(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                                     rdc_field_t field, uint64_t start_timestamp,
                                                     rdc_field_value* start_value,
                                                     rdc_field_value* end_value) {
  // Every check reads the current value; start_value is for the checks that compare it with an
  // earlier one.
  if (nullptr == end_value) return RDC_ST_BAD_PARAMETER;

  // get end values first, so that a field that cannot be read fails with the status of the read
  rdc_status_t result = metric_fetcher_->fetch_smi_field(gpu_index, field, end_value);
  if (result != RDC_ST_OK) {
    RDC_LOG(RDC_ERROR, "Error get gpu: " << gpu_index << " field: " << field
                                         << " current data. Return: " << result);
    return result;
  }

  if (nullptr != start_value) {
    // get the values of the field at the start_timestamp/end_timestampe
    result = cache_mgr_->rdc_health_get_values(group_id, gpu_index, field, start_timestamp, 0,
                                               start_value, nullptr);
    if (result != RDC_ST_OK) {
      RDC_LOG(RDC_ERROR, "Error get gpu: " << gpu_index << " field: " << field
                                           << " history data. Return: " << result);
    }
  }

  return result;
}

namespace {

// How much a counter grew from start to end. A counter that went back restarted from zero (after a
// GPU reset, for example), so it grew by its new value.
uint64_t counter_increase(const rdc_field_value& start, const rdc_field_value& end) {
  const uint64_t from = static_cast<uint64_t>(start.value.l_int);
  const uint64_t to = static_cast<uint64_t>(end.value.l_int);
  return to >= from ? to - from : to;
}

}  // namespace

rdc_status_t RdcWatchTableImpl::pcie_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                           rdc_health_response_t* response) {
  // get field start/end values
  rdc_field_value start = {}, end = {};
  uint64_t start_timestamp = static_cast<uint64_t>(time(nullptr) - 60) * 1000;
  // get the history data last 1 minute
  rdc_status_t result = get_start_end_values(group_id, gpu_index, RDC_HEALTH_PCIE_REPLAY_COUNT,
                                             start_timestamp, &start, &end);
  if (result != RDC_ST_OK) return result;

  uint64_t pcie_replay_count = counter_increase(start, end);
  if (pcie_replay_count > PCIE_MAX_REPLAYS_PERMIN) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected ";
    err_msg += std::to_string(pcie_replay_count);
    err_msg += " PCIe replays per minute exceeding the max limit ";
    err_msg += std::to_string(PCIE_MAX_REPLAYS_PERMIN);
    err_msg += ".";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_PCIE, RDC_HEALTH_RESULT_WARN,
                            RDC_FR_PCI_REPLAY_RATE, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::xgmi_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                           rdc_health_response_t* response) {
  // get field start/end values
  rdc_field_value end = {};
  rdc_status_t result =
      get_start_end_values(group_id, gpu_index, RDC_HEALTH_XGMI_ERROR, 0, nullptr, &end);
  if (result != RDC_ST_OK) return result;

  amdsmi_xgmi_status_t status = static_cast<amdsmi_xgmi_status_t>(end.value.l_int);
  if (AMDSMI_XGMI_STATUS_NO_ERRORS != status) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    uint32_t err_code;
    std::string err_msg = "Detected ";
    if (AMDSMI_XGMI_STATUS_ERROR == status) {
      err_msg += " a single XGMI error";
      err_code = RDC_FR_XGMI_SINGLE_ERROR;
    } else {
      err_msg += " multiple XGMI errors";
      err_code = RDC_FR_XGMI_MULTIPLE_ERROR;
    }
    err_msg += ".";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_XGMI, RDC_HEALTH_RESULT_FAIL, err_code,
                            err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::memory_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                             rdc_health_response_t* response) {
  // get field start/end values
  rdc_field_value start = {}, end = {};
  rdc_status_t result =
      get_start_end_values(group_id, gpu_index, RDC_FI_ECC_UNCORRECT_TOTAL, 0, nullptr, &end);
  // A GPU without ECC has no count to check, but can still have retired pages. A failed
  // read keeps the RDC status of the failure in the value.
  if (result != RDC_ST_OK && end.status != RDC_ST_NOT_SUPPORTED) return result;

  uint64_t ecc_uncorrectable_count = 0;
  if (result == RDC_ST_OK) ecc_uncorrectable_count = end.value.l_int;
  if (ecc_uncorrectable_count > 0) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected ";
    err_msg += std::to_string(ecc_uncorrectable_count);
    err_msg += " uncorrectable ECC error(s) since last GPU reset.";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_MEM, RDC_HEALTH_RESULT_FAIL,
                            RDC_FR_ECC_UNCORRECTABLE_DETECTED, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  result = get_start_end_values(group_id, gpu_index, RDC_HEALTH_PENDING_PAGE_NUM, 0, nullptr, &end);
  if (result != RDC_ST_OK) return result;

  uint64_t num_pages = end.value.l_int;
  if (num_pages > 0) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected ";
    err_msg += std::to_string(num_pages);
    err_msg += " pending retired page(s).";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_MEM, RDC_HEALTH_RESULT_WARN,
                            RDC_FR_PENDING_PAGE_RETIREMENTS, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  // get retired page number
  result = get_start_end_values(group_id, gpu_index, RDC_HEALTH_RETIRED_PAGE_NUM, 0, nullptr, &end);
  if (result != RDC_ST_OK) return result;
  uint64_t retired_page = end.value.l_int;

  // get retired page threshold
  result =
      get_start_end_values(group_id, gpu_index, RDC_HEALTH_RETIRED_PAGE_LIMIT, 0, nullptr, &end);
  if (result != RDC_ST_OK) return result;
  uint32_t retired_page_threshold = end.value.l_int;

  if (retired_page > retired_page_threshold) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected ";
    err_msg += std::to_string(retired_page);
    err_msg += " retired pages exceeding the max limit: ";
    err_msg += std::to_string(retired_page_threshold);
    err_msg += ".";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_MEM, RDC_HEALTH_RESULT_FAIL,
                            RDC_FR_RETIRED_PAGES_LIMIT, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;

    return RDC_ST_OK;
  }

  if (retired_page > 0) {
    uint64_t start_timestamp = static_cast<uint64_t>(time(nullptr) - 604800) * 1000;
    // get retired page number last 1 week
    result = get_start_end_values(group_id, gpu_index, RDC_HEALTH_RETIRED_PAGE_NUM, start_timestamp,
                                  &start, &end);
    if (result != RDC_ST_OK) return result;

    retired_page = counter_increase(start, end);
    if (retired_page > 1) {
      rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

      std::string err_msg = "Detected ";
      err_msg += std::to_string(retired_page);
      err_msg += " retired pages more than one in the last week.";

      // add incident
      if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_MEM, RDC_HEALTH_RESULT_FAIL,
                              RDC_FR_RETIRED_PAGES_UNCORRECTABLE_LIMIT, err_msg, incident,
                              response))
        return RDC_ST_MAX_LIMIT;
    }
  }

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::eeprom_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                             rdc_health_response_t* response) {
  rdc_field_value end = {};
  rdc_status_t result =
      get_start_end_values(group_id, gpu_index, RDC_FI_ECC_UNCORRECT_TOTAL, 0, nullptr, &end);
  // As in memory_check(), a GPU without ECC has nothing to check.
  if (result != RDC_ST_OK && result != RDC_ST_CORRUPTED_EEPROM &&
      end.status != RDC_ST_NOT_SUPPORTED) {
    return result;
  }

  if (result == RDC_ST_CORRUPTED_EEPROM) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected a corrupt EEPROM since last GPU reset.";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_EEPROM, RDC_HEALTH_RESULT_WARN,
                            RDC_FR_CORRUPT_EEPROM, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::thermal_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                              rdc_health_response_t* response) {
  // get field start/end values
  rdc_field_value start = {}, end = {};
  uint64_t start_timestamp = static_cast<uint64_t>(time(nullptr) - 60) * 1000;
  // get the history data last 1 minute
  rdc_status_t result = get_start_end_values(group_id, gpu_index, RDC_HEALTH_THERMAL_THROTTLE_TIME,
                                             start_timestamp, &start, &end);
  if (result != RDC_ST_OK) return result;

  uint64_t acc_socket_thrm = counter_increase(start, end);
  if (0 < acc_socket_thrm) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected ";
    err_msg += std::to_string(acc_socket_thrm);
    err_msg += " clock throttling due to thermal violation in the last minute.";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_THERMAL, RDC_HEALTH_RESULT_WARN,
                            RDC_FR_CLOCKS_THROTTLE_THERMAL, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::power_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                            rdc_health_response_t* response) {
  // get field start/end values
  rdc_field_value start = {}, end = {};
  uint64_t start_timestamp = static_cast<uint64_t>(time(nullptr) - 60) * 1000;
  // get the history data last 1 minute
  rdc_status_t result = get_start_end_values(group_id, gpu_index, RDC_HEALTH_POWER_THROTTLE_TIME,
                                             start_timestamp, &start, &end);
  if (result != RDC_ST_OK) return result;

  uint64_t acc_ppt_pwr = counter_increase(start, end);
  if (0 < acc_ppt_pwr) {
    rdc_health_incidents_t* incident = &response->incidents[response->incidents_count];

    std::string err_msg = "Detected ";
    err_msg += std::to_string(acc_ppt_pwr);
    err_msg += " clock throttling due to power violation in the last minute.";

    // add incident
    if (add_health_incident(gpu_index, RDC_HEALTH_WATCH_POWER, RDC_HEALTH_RESULT_WARN,
                            RDC_FR_CLOCKS_THROTTLE_POWER, err_msg, incident, response))
      return RDC_ST_MAX_LIMIT;
  }

  return RDC_ST_OK;
}
rdc_status_t RdcWatchTableImpl::rdc_health_check(rdc_gpu_group_t group_id,
                                                 rdc_health_response_t* response) {
  if (nullptr == response) return RDC_ST_BAD_PARAMETER;

  unsigned int components = 0;
  std::vector<RdcFieldKey> fields_in_watch;
  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    auto health = health_watch_table_.find(group_id);
    if (health == health_watch_table_.end()) return RDC_ST_NOT_FOUND;
    components = health->second.components;
    fields_in_watch = health->second.fields;
  } while (0);

  rdc_group_info_t ginfo;
  rdc_status_t result = group_settings_->rdc_group_gpu_get_info(group_id, &ginfo);
  if (result != RDC_ST_OK) return result;

  for (auto fields = fields_in_watch.begin(); fields != fields_in_watch.end(); fields++) {
    // get current values. A field that cannot be read does not stop the others.
    rdc_field_value value;
    if (metric_fetcher_->fetch_smi_field(fields->first, fields->second, &value) != RDC_ST_OK) {
      continue;
    }

    // set current values to cache
    cache_mgr_->rdc_update_health_stats(group_id, fields->first, value);
  }

  // init response
  response->overall_health = RDC_HEALTH_RESULT_PASS;
  response->incidents_count = 0;

  // A check that did not complete adds a warning instead of passing. Returns true when the
  // incidents are full.
  auto not_complete = [this, response](uint32_t gpu_index, rdc_health_system_t component,
                                       const char* name, rdc_status_t status) {
    std::string err_msg = "The ";
    err_msg += name;
    err_msg += " health check did not complete (status ";
    err_msg += std::to_string(status);
    err_msg += ").";
    return add_health_incident(gpu_index, component, RDC_HEALTH_RESULT_WARN,
                               RDC_FR_HEALTH_CHECK_NOT_RUN, err_msg,
                               &response->incidents[response->incidents_count], response);
  };

  for (uint32_t gindex = 0; gindex < ginfo.count; gindex++) {
    // PCIe
    if (components & RDC_HEALTH_WATCH_PCIE) {
      result = pcie_check(group_id, ginfo.entity_ids[gindex], response);
      if (result == RDC_ST_MAX_LIMIT) return result;
      if (result != RDC_ST_OK &&
          not_complete(ginfo.entity_ids[gindex], RDC_HEALTH_WATCH_PCIE, "PCIe", result))
        return RDC_ST_MAX_LIMIT;
    }

    // XGMI
    if (components & RDC_HEALTH_WATCH_XGMI) {
      result = xgmi_check(group_id, ginfo.entity_ids[gindex], response);
      if (result == RDC_ST_MAX_LIMIT) return result;
      if (result != RDC_ST_OK &&
          not_complete(ginfo.entity_ids[gindex], RDC_HEALTH_WATCH_XGMI, "XGMI", result))
        return RDC_ST_MAX_LIMIT;
    }

    // Memory
    if (components & RDC_HEALTH_WATCH_MEM) {
      result = memory_check(group_id, ginfo.entity_ids[gindex], response);
      if (result == RDC_ST_MAX_LIMIT) return result;
      if (result != RDC_ST_OK &&
          not_complete(ginfo.entity_ids[gindex], RDC_HEALTH_WATCH_MEM, "memory", result))
        return RDC_ST_MAX_LIMIT;
    }

    // EEPROM
    if (components & RDC_HEALTH_WATCH_EEPROM) {
      result = eeprom_check(group_id, ginfo.entity_ids[gindex], response);
      if (result == RDC_ST_MAX_LIMIT) return result;
      if (result != RDC_ST_OK &&
          not_complete(ginfo.entity_ids[gindex], RDC_HEALTH_WATCH_EEPROM, "EEPROM", result))
        return RDC_ST_MAX_LIMIT;
    }

    // Thermal
    if (components & RDC_HEALTH_WATCH_THERMAL) {
      result = thermal_check(group_id, ginfo.entity_ids[gindex], response);
      if (result == RDC_ST_MAX_LIMIT) return result;
      if (result != RDC_ST_OK &&
          not_complete(ginfo.entity_ids[gindex], RDC_HEALTH_WATCH_THERMAL, "thermal", result))
        return RDC_ST_MAX_LIMIT;
    }

    // Power
    if (components & RDC_HEALTH_WATCH_POWER) {
      result = power_check(group_id, ginfo.entity_ids[gindex], response);
      if (result == RDC_ST_MAX_LIMIT) return result;
      if (result != RDC_ST_OK &&
          not_complete(ginfo.entity_ids[gindex], RDC_HEALTH_WATCH_POWER, "power", result))
        return RDC_ST_MAX_LIMIT;
    }
  }  // end of for gindex

  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::rdc_health_clear(rdc_gpu_group_t group_id) {
  std::lock_guard<std::mutex> health_guard(health_mutex_);
  return health_clear(group_id);
}

rdc_status_t RdcWatchTableImpl::health_clear(rdc_gpu_group_t group_id) {
  rdc_field_grp_t field_group_id;

  do {  //< lock guard for thread safe
    std::lock_guard<std::mutex> guard(watch_mutex_);
    auto health = health_watch_table_.find(group_id);
    if (health == health_watch_table_.end()) {
      return RDC_ST_NOT_FOUND;
    }
    field_group_id = health->second.field_group_id;
    health_watch_table_.erase(health);
  } while (0);

  // Unwatch the old fields. If that fails, the field group and the cached values go anyway:
  // nothing else uses them.
  rdc_status_t result = rdc_field_unwatch(group_id, field_group_id);

  // destroy the old field group
  group_settings_->rdc_group_field_destroy(field_group_id);

  cache_mgr_->rdc_health_clear(group_id);

  return result;
}

std::vector<std::string> RdcWatchTableImpl::jobs_holding(uint32_t gpu_index,
                                                         rdc_field_t field_id) const {
  RdcFieldKey key{gpu_index, field_id};
  std::vector<std::string> jobs;

  for (auto ite = job_watch_table_.begin(); ite != job_watch_table_.end(); ite++) {
    auto& fields = ite->second.fields;
    if (std::find(fields.begin(), fields.end(), key) != fields.end()) {
      jobs.push_back(ite->first);
    }
  }

  return jobs;
}

std::vector<rdc_gpu_group_t> RdcWatchTableImpl::health_watches_holding(uint32_t gpu_index,
                                                                       rdc_field_t field_id) const {
  RdcFieldKey key{gpu_index, field_id};
  std::vector<rdc_gpu_group_t> groups;

  for (auto ite = health_watch_table_.begin(); ite != health_watch_table_.end(); ite++) {
    auto& fields = ite->second.fields;
    if (std::find(fields.begin(), fields.end(), key) != fields.end()) {
      groups.push_back(ite->first);
    }
  }

  return groups;
}

rdc_status_t RdcWatchTableImpl::handle_fields(rdc_gpu_field_value_t* values, uint32_t num_values,
                                              void* user_data) {
  if (values == nullptr || user_data == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }
  RdcWatchTableImpl* watchTable = static_cast<RdcWatchTableImpl*>(user_data);
  std::lock_guard<std::mutex> guard(watchTable->watch_mutex_);

  for (uint32_t i = 0; i < num_values; i++) {
    auto gpu_index = values[i].gpu_index;
    auto field_id = values[i].field_value.field_id;

    // A watch can end while its fields are read: a field that no watch holds now takes no value,
    // and a job stopped during the read gets none of the values that arrive after its stop.
    auto ite = watchTable->fields_to_watch_.find({gpu_index, field_id});
    if (ite == watchTable->fields_to_watch_.end() || !ite->second.is_watching) {
      continue;
    }

    // Always Update the timestamp
    struct timeval tv;
    gettimeofday(&tv, NULL);
    uint64_t now = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
    ite->second.last_update_time = now;

    // Only cache valid results
    if (values[i].field_value.status != RDC_ST_OK) {
      continue;
    }

    // Update the cache
    watchTable->cache_mgr_->rdc_update_cache(gpu_index, values[i].field_value);

    // Update the stats cache of every job, and of every health watch, that holds the field. Not
    // of one that started during this read: the value can be older than the job or watch.
    for (const auto& job_id : watchTable->jobs_holding(gpu_index, field_id)) {
      if (watchTable->job_watch_table_.at(job_id).reads_before == watchTable->reads_) {
        continue;
      }
      watchTable->cache_mgr_->rdc_update_job_stats(gpu_index, job_id, values[i].field_value);
    }
    for (rdc_gpu_group_t group_id : watchTable->health_watches_holding(gpu_index, field_id)) {
      if (watchTable->health_watch_table_.at(group_id).reads_before == watchTable->reads_) {
        continue;
      }
      watchTable->cache_mgr_->rdc_update_health_stats(group_id, gpu_index, values[i].field_value);
    }
  }
  return RDC_ST_OK;
}

rdc_status_t RdcWatchTableImpl::rdc_field_update_all() {
  std::lock_guard<std::mutex> update_guard(update_mutex_);
  struct timeval tv;
  gettimeofday(&tv, NULL);
  uint64_t now = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;

  // Collect all fields need to be updated for bulk fetch
  std::vector<rdc_gpu_field_t> fields;
  std::unique_lock<std::mutex> guard(watch_mutex_);
  reads_++;
  auto fite = fields_to_watch_.begin();
  for (; fite != fields_to_watch_.end(); fite++) {
    // Is this field need to be updated?
    uint64_t track_freq = fite->second.update_freq / 1000;
    // Event fields are not read: their samples come with the events.
    if (!fite->second.is_watching || fite->second.last_update_time + track_freq > now ||
        notifications_->is_notification_event(fite->first.second)) {
      continue;
    }
    // Due again one interval from now, also when no module returns a value for it, as for a
    // GPU that AMD SMI cannot identify: else it is asked for again on every update.
    fite->second.last_update_time = now;
    fields.push_back({fite->first.first, fite->first.second});
  }

  // Read without watch_mutex_, which every client's watch, job and health calls take: a read of
  // slow fields can take seconds. handle_fields() takes it for the values.
  guard.unlock();
  if (fields.size() != 0) {
    auto rdc_telemetry = rdc_module_mgr_->get_telemetry_module();
    if (rdc_telemetry) {
      rdc_status_t status = rdc_telemetry->rdc_telemetry_fields_value_get(
          &fields[0], fields.size(), RdcWatchTableImpl::handle_fields, this);
      if (status != RDC_ST_OK) {
        RDC_LOG(RDC_DEBUG, "A telemetry library failed to read fields: " << status);
      }
    } else {
      RDC_LOG(RDC_ERROR, "RdcWatchTableImpl: Fail to get the telemetry module");
    }
  }

  guard.lock();
  // Clean up is expensive, only do it once per second
  if (now - last_cleanup_time_ > 1000) {
    clean_up();
    last_cleanup_time_ = now;
  }

  return RDC_ST_OK;
}

uint64_t RdcWatchTableImpl::ms_until_next_update() {
  // The clock is read with the lock held: an update that held it meanwhile may have moved the
  // fields' last update times on.
  std::lock_guard<std::mutex> guard(watch_mutex_);
  struct timeval tv;
  gettimeofday(&tv, NULL);
  uint64_t now = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;

  // As rdc_field_update_all() decides: the clean-up runs once more than a second has
  // passed, and a field falls due update_freq microseconds after its last update. Event fields
  // are never due: their samples come with the events.
  uint64_t next = last_cleanup_time_ + 1001;
  for (const auto& field : fields_to_watch_) {
    if (field.second.is_watching && !notifications_->is_notification_event(field.first.second)) {
      next = std::min(next, field.second.last_update_time + field.second.update_freq / 1000);
    }
  }
  return next > now ? next - now : 0;
}

rdc_status_t RdcWatchTableImpl::rdc_notif_update_cache(rdc_evnt_notification_t* events,
                                                       uint32_t num_events,
                                                       const Placements& placements) {
  if (events == nullptr || num_events == 0) {
    return RDC_ST_BAD_PARAMETER;
  }
  std::lock_guard<std::mutex> guard(watch_mutex_);

  for (uint32_t i = 0; i < num_events; i++) {
    auto gpu_index = events[i].gpu_id;
    auto field_id = events[i].field.field_id;

    // Always Update the timestamp
    auto ite = fields_to_watch_.find({gpu_index, field_id});
    if (ite != fields_to_watch_.end()) {
      ite->second.last_update_time = events[i].field.ts;
    }

    // Only cache valid results
    if (events[i].field.status != RDC_ST_OK) {
      continue;
    }

    // Update the cache, for a watch that holds the event field: its limits evict the samples
    if (ite != fields_to_watch_.end() && ite->second.is_watching) {
      cache_mgr_->rdc_update_cache(gpu_index, events[i].field);
    }

    // Update the stats cache of every job, and of every health watch, that holds the field
    for (const auto& job_id : jobs_holding(gpu_index, field_id)) {
      if (field_id == RDC_EVNT_NOTIF_PROCESS_START || field_id == RDC_EVNT_NOTIF_PROCESS_END) {
        process_event(job_id, gpu_index, events[i].field, placements);
      } else {
        cache_mgr_->rdc_update_job_stats(gpu_index, job_id, events[i].field);
      }
    }
    for (rdc_gpu_group_t group_id : health_watches_holding(gpu_index, field_id)) {
      cache_mgr_->rdc_update_health_stats(group_id, gpu_index, events[i].field);
    }
  }
  return RDC_ST_OK;
}

namespace {

// What a job does with a process from AMD SMI's answer: it lists the process if AMD SMI places it
// on one of the job's GPUs, or cannot tell (also when it does not know a process it never found),
// waits if AMD SMI places it elsewhere, and forgets it once AMD SMI no longer finds a process it
// found before.
enum class ProcessAction { kList, kWait, kForget };
ProcessAction process_action(rdc_status_t status, bool uses, bool placed) {
  if (status == RDC_ST_OK) {
    return uses ? ProcessAction::kList : ProcessAction::kWait;
  }
  return status == RDC_ST_NOT_FOUND && placed ? ProcessAction::kForget : ProcessAction::kList;
}

// The process ID of a process event, or false.
bool process_id(const rdc_field_value& value, uint32_t* pid) {
  return sscanf(value.value.str, "PID: %u", pid) == 1;
}

}  // namespace

std::vector<uint32_t> RdcWatchTableImpl::job_gpus(const std::string& job_id) const {
  std::vector<uint32_t> gpus;
  auto job = job_watch_table_.find(job_id);
  if (job != job_watch_table_.end()) {
    for (const auto& field : job->second.fields) {
      if (field.second == RDC_EVNT_NOTIF_PROCESS_START) {
        gpus.push_back(field.first);
      }
    }
  }
  return gpus;
}

RdcWatchTableImpl::Placements RdcWatchTableImpl::place_started_processes(
    const rdc_evnt_notification_t* events, uint32_t num_events) {
  struct Query {
    std::pair<std::string, uint32_t> key;
    std::vector<uint32_t> gpus;
  };
  std::vector<Query> queries;
  {
    std::lock_guard<std::mutex> guard(watch_mutex_);
    std::set<std::pair<std::string, uint32_t>> asked;
    for (uint32_t i = 0; i < num_events; i++) {
      uint32_t pid = 0;
      if (events[i].field.field_id != RDC_EVNT_NOTIF_PROCESS_START ||
          events[i].field.status != RDC_ST_OK || !process_id(events[i].field, &pid)) {
        continue;
      }
      for (const auto& job_id : jobs_holding(events[i].gpu_id, RDC_EVNT_NOTIF_PROCESS_START)) {
        // Another GPU's report of a start that the job follows needs no answer.
        auto job = job_processes_.find(job_id);
        if (job != job_processes_.end()) {
          auto process = job->second.find(pid);
          if (process != job->second.end() &&
              process->second.start_gpus.count(events[i].gpu_id) == 0) {
            continue;
          }
        }
        if (asked.insert({job_id, pid}).second) {
          queries.push_back({{job_id, pid}, job_gpus(job_id)});
        }
      }
    }
  }
  // AMD SMI reads the KFD files of the process that the start's thread runs in.
  Placements placements;
  for (const auto& query : queries) {
    Placement& placement = placements[query.key];
    placement.gpus = query.gpus;
    placement.process = metric_fetcher_->process_of_thread(query.key.second);
    placement.uses = false;
    placement.status =
        metric_fetcher_->process_uses_gpus(placement.process, query.gpus, &placement.uses);
  }
  return placements;
}

void RdcWatchTableImpl::process_event(const std::string& job_id, uint32_t gpu_index,
                                      const rdc_field_value& value, const Placements& placements) {
  uint32_t pid = 0;
  if (!process_id(value, &pid)) {
    cache_mgr_->rdc_update_job_stats(gpu_index, job_id, value);  // which logs it
    return;
  }
  auto& processes = job_processes_[job_id];
  auto process = processes.find(pid);
  if (value.field_id == RDC_EVNT_NOTIF_PROCESS_END) {
    // Every GPU reports the end too. A process that the job does not list is not its process.
    if (process != processes.end()) {
      if (process->second.listed) {
        cache_mgr_->rdc_update_job_stats(gpu_index, job_id, value);
      }
      processes.erase(process);
    }
  } else if (process == processes.end() || !process->second.start_gpus.insert(gpu_index).second) {
    // A process the job does not follow yet. The start of one it follows is another GPU's report
    // of the same start, unless that GPU reported it already: then it is a new process with the
    // same ID, whose predecessor's end was lost, and it takes the predecessor's place. Without an
    // answer for the job's GPUs, as for a job that started, or started again with the same ID,
    // after AMD SMI was asked, the job asks later.
    if (process != processes.end()) {
      processes.erase(process);
    }
    JobProcess entry{gpu_index, value, next_process_serial_++, false, false, {gpu_index}, 0};
    auto placement = placements.find({job_id, pid});
    if (placement != placements.end()) {
      entry.process = placement->second.process;
      if (placement->second.gpus == job_gpus(job_id)) {
        entry.placed = placement->second.status == RDC_ST_OK;
        entry.listed = process_action(placement->second.status, placement->second.uses, false) ==
                       ProcessAction::kList;
      }
    }
    if (processes.size() >= kMaxJobProcesses) {
      // The oldest process that the job does not list goes. A listed one stays, so that its end
      // still comes: when the job lists them all, it does not follow the new one, which its stats
      // could not hold anyway (they hold RDC_MAX_NUM_PROCESSES_STATUS processes).
      auto oldest = processes.end();
      for (auto it = processes.begin(); it != processes.end(); ++it) {
        if (!it->second.listed &&
            (oldest == processes.end() || it->second.serial < oldest->second.serial)) {
          oldest = it;
        }
      }
      if (oldest == processes.end()) {
        RDC_LOG(RDC_DEBUG, "Job " << job_id << " lists " << kMaxJobProcesses
                                  << " processes; it does not follow process " << pid);
        return;
      }
      RDC_LOG(RDC_DEBUG, "Job " << job_id << " follows " << kMaxJobProcesses
                                << " processes; it no longer follows process " << oldest->first);
      processes.erase(oldest);
    }
    processes[pid] = entry;
    if (entry.listed) {
      cache_mgr_->rdc_update_job_stats(gpu_index, job_id, value);
    }
  }
  if (processes.empty()) {
    job_processes_.erase(job_id);
  }
}

void RdcWatchTableImpl::list_job_processes(uint64_t before) {
  struct Query {
    std::string job_id;
    uint32_t pid;
    uint32_t process;
    std::vector<uint32_t> gpus;
  };
  std::vector<Query> queries;
  {
    std::lock_guard<std::mutex> guard(watch_mutex_);
    for (const auto& job : job_processes_) {
      const std::vector<uint32_t> gpus = job_gpus(job.first);
      for (const auto& process : job.second) {
        if (!process.second.listed && process.second.serial < before) {
          queries.push_back({job.first, process.first, process.second.process, gpus});
        }
      }
    }
  }
  if (queries.empty()) {
    return;
  }
  // AMD SMI reads the processes' KFD files. A process that a job began to follow without an
  // answer, as a job that started during a question, is looked up the first time.
  std::vector<Placement> answers(queries.size());
  for (size_t i = 0; i < queries.size(); i++) {
    if (queries[i].process == 0) {
      queries[i].process = metric_fetcher_->process_of_thread(queries[i].pid);
    }
    answers[i].uses = false;
    answers[i].status =
        metric_fetcher_->process_uses_gpus(queries[i].process, queries[i].gpus, &answers[i].uses);
  }
  // Only this thread adds, lists and ends processes: a job that stopped meanwhile has none.
  std::lock_guard<std::mutex> guard(watch_mutex_);
  for (size_t i = 0; i < queries.size(); i++) {
    auto job = job_processes_.find(queries[i].job_id);
    if (job == job_processes_.end()) {
      continue;
    }
    auto process = job->second.find(queries[i].pid);
    if (process != job->second.end()) {
      process->second.process = queries[i].process;
      switch (process_action(answers[i].status, answers[i].uses, process->second.placed)) {
        case ProcessAction::kForget:
          job->second.erase(process);
          break;
        case ProcessAction::kWait:
          process->second.placed = true;
          break;
        case ProcessAction::kList:
          process->second.listed = true;
          cache_mgr_->rdc_update_job_stats(process->second.gpu_index, job->first,
                                           process->second.start);
          break;
      }
    }
    if (job->second.empty()) {
      job_processes_.erase(job);
    }
  }
}

size_t RdcWatchTableImpl::job_process_count() {
  std::lock_guard<std::mutex> guard(watch_mutex_);
  size_t count = 0;
  for (const auto& job : job_processes_) {
    count += job.second.size();
  }
  return count;
}

rdc_status_t RdcWatchTableImpl::rdc_field_listen_notif(uint32_t timeout_ms) {
  std::lock_guard<std::mutex> guard(listen_mutex_);
  rdc_status_t ret;
  rdc_evnt_notification_t events[kMaxRSMIEvents];
  uint32_t num_events = kMaxRSMIEvents;

  ret = notifications_->listen(events, &num_events, timeout_ms);
  uint64_t first_new = 0;
  {
    std::lock_guard<std::mutex> guard(watch_mutex_);
    first_new = next_process_serial_;
  }

  // Update cache
  if (ret == RDC_ST_OK && num_events) {
    // Where each process that starts runs, asked before its start reaches the jobs.
    ret = rdc_notif_update_cache(events, num_events, place_started_processes(events, num_events));
  }

  // The processes that the jobs followed before these events and do not list yet, asked about
  // again: this runs every second or two. After the events, so that a new process with the ID of
  // one followed has taken its place.
  list_job_processes(first_new);
  return ret;
}

void RdcWatchTableImpl::clean_up() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  uint64_t now = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;

  // The watches of a group or field group that is gone stop reading their fields.
  refresh_fields_to_watch();

  // Clean the cache and the fields_to_watch_ table
  auto fite = fields_to_watch_.begin();
  while (fite != fields_to_watch_.end()) {
    const bool none_cached = cache_mgr_->evict_cache(fite->first.first, fite->first.second,
                                                     fite->second.max_keep_samples,
                                                     fite->second.max_keep_age) == RDC_ST_NOT_FOUND;
    // An unwatched field leaves the table only once the cache holds none of its samples: only
    // the samples of a field in the table are evicted, and the cache can date a sample later
    // than the field's last update (rdc_update_cache). The eviction's result tells; a
    // latest-value read would hide a sample that turned older than max_keep_age just after the
    // eviction, which would then stay cached.
    if (!fite->second.is_watching &&
        fite->second.last_update_time + fite->second.max_keep_age * 1000 < now && none_cached) {
      fite = fields_to_watch_.erase(fite);
    } else {
      ++fite;
    }
  }

  // Clean the watch table
  auto wite = watch_table_.begin();
  while (wite != watch_table_.end()) {
    if (!wite->second.is_watching &&
        wite->second.last_update_time + wite->second.max_keep_age * 1000 < now) {
      wite = watch_table_.erase(wite);
    } else {
      ++wite;
    }
  }

  // Debug log every 30 seconds
  if (now / 1000 % 30 == 0) {
    debug_status();
  }
}

size_t RdcWatchTableImpl::watch_count() {
  std::lock_guard<std::mutex> guard(watch_mutex_);
  return watch_table_.size();
}

void RdcWatchTableImpl::debug_status() {
  RDC_LOG(RDC_DEBUG, "fields_to_watch_:" << fields_to_watch_.size()
                                         << " watch_table_:" << watch_table_.size()
                                         << " job_watch_table_:" << job_watch_table_.size()
                                         << " health_watch_table_:" << health_watch_table_.size()
                                         << " cache stats:" << cache_mgr_->get_cache_stats());

  if (watch_table_.size() > 0) {
    RDC_LOG(RDC_DEBUG, "watch table details:");
  }
  for (auto wite = watch_table_.begin(); wite != watch_table_.end(); wite++) {
    RDC_LOG(RDC_DEBUG, wite->first.first << "," << wite->first.second
                                         << ": age:" << wite->second.max_keep_age
                                         << ", samples:" << wite->second.max_keep_samples
                                         << ", is_watching:" << wite->second.is_watching
                                         << ", last_update_time:" << wite->second.last_update_time
                                         << ", update_freq:" << wite->second.update_freq);
  }

  if (job_watch_table_.size() > 0) {
    RDC_LOG(RDC_DEBUG, "job watch table details: ");
  }
  for (auto jite = job_watch_table_.begin(); jite != job_watch_table_.end(); jite++) {
    std::stringstream strstream;
    for (const auto& p : jite->second.fields) {
      strstream << "<" << p.first << "," << p.second << "> ";
    }
    RDC_LOG(RDC_DEBUG,
            jite->first << ": " << jite->second.group_id << " fields : " << strstream.str());
  }

  if (health_watch_table_.size() > 0) {
    RDC_LOG(RDC_DEBUG, "health watch table details: ");
  }
  for (auto hite = health_watch_table_.begin(); hite != health_watch_table_.end(); hite++) {
    std::stringstream strstream;
    for (const auto& p : hite->second.fields) {
      strstream << "<" << p.first << "," << p.second << "> ";
    }
    RDC_LOG(RDC_DEBUG, "group id : " << hite->first << " components : " << hite->second.components
                                     << " fields : " << strstream.str());
  }

  if (fields_to_watch_.size() > 0) {
    RDC_LOG(RDC_DEBUG, "fields to watch details:");
  }
  for (auto fite = fields_to_watch_.begin(); fite != fields_to_watch_.end(); fite++) {
    RDC_LOG(RDC_DEBUG, fite->first.first << "," << fite->first.second
                                         << ": age:" << fite->second.max_keep_age
                                         << ", samples:" << fite->second.max_keep_samples
                                         << ", is_watching:" << fite->second.is_watching
                                         << ", last_update_time:" << fite->second.last_update_time
                                         << ", update_freq:" << fite->second.update_freq);
  }
}

}  // namespace rdc
}  // namespace amd
