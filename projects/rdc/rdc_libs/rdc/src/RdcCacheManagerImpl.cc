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
#include "rdc_lib/impl/RdcCacheManagerImpl.h"

#include <sys/time.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <sstream>
#include <tuple>

#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

namespace {

uint64_t now_ms() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
}

}  // namespace

RdcCacheManagerImpl::RdcCacheManagerImpl(uint64_t warn_samples) : warn_samples_(warn_samples) {}

bool RdcCacheManagerImpl::too_old(const RdcCacheEntry& entry, const FieldLimits* limits,
                                  uint64_t now) {
  // A max_keep_age of 0 keeps no sample, also one dated now or later: the events of a burst are
  // dated a millisecond apart (RdcNotificationImpl), some of them in the future.
  return limits != nullptr &&
         (limits->max_keep_age == 0 || !(entry.last_time + limits->max_keep_age * 1000 >= now));
}

void RdcCacheManagerImpl::apply_limits(std::deque<RdcCacheEntry>* samples,
                                       const FieldLimits& limits, uint64_t now) {
  const size_t samples_before = samples->size();
  while (samples->size() > limits.max_keep_samples) {
    samples->pop_front();
  }
  // The samples of a field get later timestamps one after the other (rdc_update_cache()), so the
  // ones that are too old come first.
  while (!samples->empty() && too_old(samples->front(), &limits, now)) {
    samples->pop_front();
  }
  num_samples_ -= samples_before - samples->size();
}

const RdcCacheManagerImpl::FieldLimits* RdcCacheManagerImpl::limits_of(
    const RdcFieldKey& field) const {
  auto limits = limits_.find(field);
  return limits == limits_.end() ? nullptr : &limits->second;
}

rdc_status_t RdcCacheManagerImpl::rdc_field_get_value_since(uint32_t gpu_index,
                                                            rdc_field_t field_id,
                                                            uint64_t since_time_stamp,
                                                            uint64_t* next_since_time_stamp,
                                                            rdc_field_value* value) {
  if (!next_since_time_stamp || !value) {
    return RDC_ST_BAD_PARAMETER;
  }

  std::lock_guard<std::mutex> guard(cache_mutex_);
  RdcFieldKey field{gpu_index, field_id};
  auto cache_samples_ite = cache_samples_.find(field);
  if (cache_samples_ite == cache_samples_.end() || cache_samples_ite->second.size() == 0) {
    return RDC_ST_NOT_FOUND;
  }

  // TODO(bill_liu): Optimize it using the binary search
  const auto& cache_values = cache_samples_ite->second;
  const FieldLimits* limits = limits_of(field);
  const uint64_t now = now_ms();
  for (auto cache_value = cache_values.begin(); cache_value != cache_values.end(); cache_value++) {
    // A sample older than the field's max_keep_age is gone, also before the clean-up drops it.
    if (cache_value->last_time >= since_time_stamp && !too_old(*cache_value, limits, now)) {
      // The next call starts after this sample, so that a loop always advances. Each sample of a
      // field has a later timestamp than the one before (rdc_update_cache), so none is skipped.
      auto next_iter = std::next(cache_value);
      while (next_iter != cache_values.end() && next_iter->last_time <= cache_value->last_time) {
        ++next_iter;
      }
      if (next_iter != cache_values.end()) {
        *next_since_time_stamp = next_iter->last_time;
      } else {  // Last item, set it to the future by adding 1 ms
        *next_since_time_stamp = cache_value->last_time + 1;
      }
      value->ts = cache_value->last_time;
      value->type = cache_value->type;

      if (value->type == STRING) {
        strncpy_with_null(value->value.str, cache_value->value.str, RDC_MAX_STR_LENGTH);
      } else {
        value->value = cache_value->value;
      }
      value->field_id = field_id;
      value->status = RDC_ST_OK;
      return RDC_ST_OK;
    }
  }

  *next_since_time_stamp = since_time_stamp;
  return RDC_ST_NOT_FOUND;
}

rdc_status_t RdcCacheManagerImpl::evict_cache(uint32_t gpu_index, rdc_field_t field_id,
                                              uint64_t max_keep_samples, double max_keep_age) {
  std::lock_guard<std::mutex> guard(cache_mutex_);

  RdcFieldKey field{gpu_index, field_id};
  const FieldLimits& limits = limits_[field] = FieldLimits{max_keep_samples, max_keep_age};
  auto cache_samples_ite = cache_samples_.find(field);
  if (cache_samples_ite == cache_samples_.end()) {
    return RDC_ST_NOT_FOUND;
  }

  apply_limits(&cache_samples_ite->second, limits, now_ms());
  return cache_samples_ite->second.empty() ? RDC_ST_NOT_FOUND : RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_field_get_latest_value(uint32_t gpu_index,
                                                             rdc_field_t field_id,
                                                             rdc_field_value* value) {
  if (!value) {
    return RDC_ST_BAD_PARAMETER;
  }

  std::lock_guard<std::mutex> guard(cache_mutex_);
  RdcFieldKey field{gpu_index, field_id};
  auto cache_samples_ite = cache_samples_.find(field);
  if (cache_samples_ite == cache_samples_.end() || cache_samples_ite->second.size() == 0) {
    return RDC_ST_NOT_FOUND;
  }

  auto& cache_value = cache_samples_ite->second.back();
  if (too_old(cache_value, limits_of(field), now_ms())) {
    return RDC_ST_NOT_FOUND;
  }
  value->ts = cache_value.last_time;
  value->type = cache_value.type;
  value->value = cache_value.value;
  value->field_id = field_id;
  value->status = RDC_ST_OK;

  return RDC_ST_OK;
}

std::string RdcCacheManagerImpl::get_cache_stats() {
  std::stringstream strstream;
  std::lock_guard<std::mutex> guard(cache_mutex_);

  strstream << "Cache samples:";
  auto cache_samples_ite = cache_samples_.begin();
  for (; cache_samples_ite != cache_samples_.end(); cache_samples_ite++) {
    strstream << "<" << cache_samples_ite->first.first << "," << cache_samples_ite->first.second
              << ":" << cache_samples_ite->second.size() << "> ";
  }

  strstream << " Job caches:";
  auto job_ite = cache_jobs_.begin();
  for (; job_ite != cache_jobs_.end(); job_ite++) {
    strstream << "<" << job_ite->first << ":" << job_ite->second.gpu_stats.size() << "> ";
  }

  return strstream.str();
}

rdc_status_t RdcCacheManagerImpl::rdc_update_cache(uint32_t gpu_index,
                                                   const rdc_field_value& value) {
  RdcCacheEntry entry;
  entry.last_time = value.ts;
  entry.value = value.value;
  entry.type = value.type;

  std::lock_guard<std::mutex> guard(cache_mutex_);
  RdcFieldKey field{gpu_index, value.field_id};
  // Each sample of a field gets a later timestamp than the one before, a millisecond later
  // where they would share one or a sample came in late: rdc_field_get_value_since() tells the
  // samples apart, and keeps them in order, by their timestamps.
  std::deque<RdcCacheEntry>& samples = cache_samples_[field];
  if (!samples.empty()) {
    entry.last_time = std::max(entry.last_time, samples.back().last_time + 1);
  }
  samples.push_back(entry);
  num_samples_++;

  // The field's limits hold from the first sample on, not only after the next clean-up
  const FieldLimits* limits = limits_of(field);
  if (limits != nullptr) {
    apply_limits(&samples, *limits, now_ms());
  }

  if (num_samples_ > warn_samples_) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    const uint64_t now = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
    if (last_warning_ms_ == 0 || now - last_warning_ms_ >= 60000) {
      last_warning_ms_ = now;
      RDC_LOG(RDC_ERROR, "The cache holds more than "
                             << warn_samples_ << " samples (" << num_samples_
                             << "); lower max_keep_samples or max_keep_age of the field watches");
    }
  }

  return RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_job_remove(const char job_id[64]) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  cache_jobs_.erase(job_id);
  return RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_job_remove_all() {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  cache_jobs_.clear();
  return RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_update_job_stats(uint32_t gpu_index,
                                                       const std::string& job_id,
                                                       const rdc_field_value& value) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto job_iter = cache_jobs_.find(job_id);
  if (job_iter == cache_jobs_.end()) {
    return RDC_ST_NOT_FOUND;
  }

  auto& je = cache_jobs_.at(job_id);

  // handle process‐start/stop
  if (value.field_id == RDC_EVNT_NOTIF_PROCESS_START ||
      value.field_id == RDC_EVNT_NOTIF_PROCESS_END) {
    rdc_process_status_info_t info{};
    // Without a process ID there is no process to record; the task name may be empty.
    if (sscanf(value.value.str, "PID: %u  task: %255s", &info.pid, info.process_name) < 1) {
      RDC_LOG(RDC_DEBUG, "Job " << job_id << ": a process event without a process ID");
      return RDC_ST_BAD_PARAMETER;
    }

    uint64_t ts_us = value.ts * 1000;
    if (value.field_id == RDC_EVNT_NOTIF_PROCESS_START) {
      info.start_time = ts_us;
    } else {
      info.stop_time = ts_us;
    }

    auto pit = je.pid_to_index.find(info.pid);
    if (pit == je.pid_to_index.end()) {
      uint32_t slot = je.num_processes;
      if (slot < RDC_MAX_NUM_PROCESSES_STATUS) {
        je.processes[slot] = info;
        je.pid_to_index[info.pid] = slot;
        je.num_processes = slot + 1;
      } else if (!je.processes_dropped) {
        je.processes_dropped = true;
        RDC_LOG(RDC_ERROR, "Job " << job_id << " has more than " << RDC_MAX_NUM_PROCESSES_STATUS
                                  << " processes; its stats list the first "
                                  << RDC_MAX_NUM_PROCESSES_STATUS);
      }
    } else {
      auto& entry = je.processes[pit->second];
      if (value.field_id == RDC_EVNT_NOTIF_PROCESS_START) {
        entry.start_time = info.start_time;
      } else {
        entry.stop_time = info.stop_time;
      }
    }
    return RDC_ST_OK;
  }

  auto gpu_iter = job_iter->second.gpu_stats.find(gpu_index);
  if (gpu_iter == job_iter->second.gpu_stats.end()) {
    return RDC_ST_NOT_FOUND;
  }

  auto fsummary = gpu_iter->second.field_summaries.find(value.field_id);
  if (fsummary == gpu_iter->second.field_summaries.end()) {
    return RDC_ST_NOT_FOUND;
  }
  if (fsummary->second.count == 0) {  // first item
    fsummary->second.count = 1;
    fsummary->second.max_value = value.value.l_int;
    fsummary->second.min_value = value.value.l_int;
    fsummary->second.total_value = value.value.l_int;
    fsummary->second.last_time = value.ts;
    if (value.field_id == RDC_FI_POWER_USAGE) {
      gpu_iter->second.energy_last_time = value.ts;
    }

    // https://www.johndcook.com/blog/standard_deviation/
    fsummary->second.old_s = 0;
    fsummary->second.old_m = fsummary->second.new_m = value.value.l_int;
    return RDC_ST_OK;
  }
  // Energy needs a power reading and a sample newer than the last one; times are in
  // milliseconds and power in microwatts.
  if (value.field_id == RDC_FI_POWER_USAGE && value.value.l_int >= 0 &&
      value.ts > gpu_iter->second.energy_last_time) {
    const double seconds = (value.ts - gpu_iter->second.energy_last_time) / 1000.0;
    gpu_iter->second.energy_consumed += seconds * static_cast<double>(value.value.l_int) / 1e6;
    gpu_iter->second.energy_last_time = value.ts;
  }
  fsummary->second.max_value =
      std::max(fsummary->second.max_value, static_cast<int64_t>(value.value.l_int));
  fsummary->second.min_value =
      std::min(fsummary->second.min_value, static_cast<int64_t>(value.value.l_int));
  fsummary->second.total_value += value.value.l_int;
  fsummary->second.last_time = value.ts;
  fsummary->second.count++;

  // https://www.johndcook.com/blog/standard_deviation/
  fsummary->second.new_m = fsummary->second.old_m +
                           (value.value.l_int - fsummary->second.old_m) / fsummary->second.count;
  fsummary->second.new_s =
      fsummary->second.old_s +
      (value.value.l_int - fsummary->second.old_m) * (value.value.l_int - fsummary->second.new_m);
  fsummary->second.old_m = fsummary->second.new_m;
  fsummary->second.old_s = fsummary->second.new_s;

  return RDC_ST_OK;
}

bool RdcCacheManagerImpl::set_summary(const FieldSummaryStats& stats, rdc_stats_summary_t& gpu,
                                      rdc_stats_summary_t& summary, int64_t adjuster) {
  if (stats.count == 0) {
    gpu.min_value = std::numeric_limits<uint64_t>::max();
    gpu.max_value = gpu.average = 0;
    return false;
  }

  gpu.max_value = stats.max_value / adjuster;
  gpu.min_value = stats.min_value / adjuster;
  gpu.average = stats.total_value / stats.count / adjuster;
  summary.max_value = std::max(summary.max_value, gpu.max_value);
  summary.min_value = std::min(summary.min_value, gpu.min_value);
  //< save total for future average calculation.
  summary.average += gpu.average;

  //< calculate the sample variance
  gpu.standard_deviation =
      std::sqrt((stats.count > 1) ? stats.new_s / (stats.count - 1) : 0.0) / adjuster;
  summary.standard_deviation += gpu.standard_deviation;
  return true;
}

// Marks every statistic of `info` as without samples (see rdc_stats_summary_t), as
// set_summary() also leaves a field without samples.
static void mark_unsampled(rdc_gpu_usage_info_t& info) {
  const rdc_stats_summary_t no_samples = {0, std::numeric_limits<uint64_t>::max(), 0, 0};
  for (auto* stats : {&info.power_usage, &info.gpu_clock, &info.memory_clock, &info.gpu_utilization,
                      &info.memory_utilization, &info.gpu_temperature, &info.pcie_tx, &info.pcie_rx,
                      &info.pcie_total}) {
    *stats = no_samples;
  }
}

rdc_status_t RdcCacheManagerImpl::rdc_job_get_stats(const char jobId[64],
                                                    const rdc_gpu_gauges_t& gpu_gauges,
                                                    rdc_job_info_t* p_job_info) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto job_stats = cache_jobs_.find(jobId);

  // A job whose start is still setting up is not there yet: the start can still fail.
  if (job_stats == cache_jobs_.end() || !job_stats->second.started) {
    return RDC_ST_NOT_FOUND;
  }

  // rdc_job_start_stats() rejects a group larger than gpus[].
  const auto& gpu_stats = job_stats->second.gpu_stats;
  if (gpu_stats.size() > RDC_MAX_NUM_GPUS_PER_JOB) {
    RDC_LOG(RDC_ERROR, "Job " << jobId << " has " << gpu_stats.size()
                              << " GPUs; a job holds at most " << RDC_MAX_NUM_GPUS_PER_JOB << ".");
    return RDC_ST_MAX_LIMIT;
  }

  // A call that fails leaves p_job_info as it was, as through rdcd.
  *p_job_info = {};

  //< Init the summary info
  bool is_job_stopped = (job_stats->second.end_time != 0);
  RDC_LOG(RDC_DEBUG, "rdc_job_get_stats for job " << jobId);
  auto& summary_info = p_job_info->summary;
  summary_info.gpu_id = GPU_ID_INVALID;
  summary_info.start_time = job_stats->second.start_time;
  if (job_stats->second.end_time == 0) {
    summary_info.end_time = time(nullptr);
  } else {
    summary_info.end_time = job_stats->second.end_time;
  }
  summary_info.energy_consumed = 0;
  summary_info.max_gpu_memory_used = 0;
  summary_info.ecc_correct = 0;
  summary_info.ecc_uncorrect = 0;
  summary_info.pcie_lc_perf_other_end_recovery_count = 0;
  summary_info.pcie_nak_sent_count_acc = 0;
  summary_info.pcie_nak_rcvd_count_acc = 0;
  mark_unsampled(summary_info);

  //< Populate information for each GPU. gpus[] is packed in GPU ID order;
  //< gpu_id, not the slot, names the GPU (an entity ID can exceed the array).
  //< Each summary average is over the GPUs with samples for that field.
  std::map<uint32_t, uint32_t> gpus_with_samples;
  p_job_info->num_gpus = 0;
  auto gpus = gpu_stats.begin();
  for (; gpus != gpu_stats.end(); gpus++) {
    auto& gpu_info = p_job_info->gpus[p_job_info->num_gpus++];
    mark_unsampled(gpu_info);
    gpu_info.gpu_id = gpus->first;
    gpu_info.start_time = summary_info.start_time;
    gpu_info.end_time = summary_info.end_time;
    gpu_info.energy_consumed = static_cast<uint64_t>(gpus->second.energy_consumed);
    summary_info.energy_consumed += gpu_info.energy_consumed;

    if (is_job_stopped) {
      gpu_info.ecc_correct = gpus->second.ecc_correct_init;
      summary_info.ecc_correct += gpu_info.ecc_correct;
    } else if (gpu_gauges.find({gpus->first, RDC_FI_ECC_CORRECT_TOTAL}) != gpu_gauges.end()) {
      gpu_info.ecc_correct =
          gpu_gauges.at({gpus->first, RDC_FI_ECC_CORRECT_TOTAL}) - gpus->second.ecc_correct_init;
      summary_info.ecc_correct += gpu_info.ecc_correct;
    } else {
      gpu_info.ecc_correct = 0;
    }

    if (is_job_stopped) {
      gpu_info.ecc_uncorrect = gpus->second.ecc_uncorrect_init;
      summary_info.ecc_uncorrect += gpu_info.ecc_uncorrect;
    } else if (gpu_gauges.find({gpus->first, RDC_FI_ECC_UNCORRECT_TOTAL}) != gpu_gauges.end()) {
      gpu_info.ecc_uncorrect = gpu_gauges.at({gpus->first, RDC_FI_ECC_UNCORRECT_TOTAL}) -
                               gpus->second.ecc_uncorrect_init;
      summary_info.ecc_uncorrect += gpu_info.ecc_uncorrect;
    } else {
      gpu_info.ecc_uncorrect = 0;
    }

    if (is_job_stopped) {
      gpu_info.pcie_lc_perf_other_end_recovery_count =
          gpus->second.pcie_lc_perf_other_end_recovery_count_init;
      summary_info.pcie_lc_perf_other_end_recovery_count +=
          gpu_info.pcie_lc_perf_other_end_recovery_count;
    } else if (gpu_gauges.find({gpus->first, RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY}) !=
               gpu_gauges.end()) {
      gpu_info.pcie_lc_perf_other_end_recovery_count =
          gpu_gauges.at({gpus->first, RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY}) -
          gpus->second.pcie_lc_perf_other_end_recovery_count_init;
      summary_info.pcie_lc_perf_other_end_recovery_count +=
          gpu_info.pcie_lc_perf_other_end_recovery_count;
    } else {
      gpu_info.pcie_lc_perf_other_end_recovery_count = 0;
    }

    if (is_job_stopped) {
      gpu_info.pcie_nak_sent_count_acc = gpus->second.pcie_nak_sent_count_acc_init;
      summary_info.pcie_nak_sent_count_acc += gpu_info.pcie_nak_sent_count_acc;
    } else if (gpu_gauges.find({gpus->first, RDC_FI_PCIE_NAK_SENT_COUNT_ACC}) != gpu_gauges.end()) {
      gpu_info.pcie_nak_sent_count_acc =
          gpu_gauges.at({gpus->first, RDC_FI_PCIE_NAK_SENT_COUNT_ACC}) -
          gpus->second.pcie_nak_sent_count_acc_init;
      summary_info.pcie_nak_sent_count_acc += gpu_info.pcie_nak_sent_count_acc;
    } else {
      gpu_info.pcie_nak_sent_count_acc = 0;
    }

    if (is_job_stopped) {
      gpu_info.pcie_nak_rcvd_count_acc = gpus->second.pcie_nak_rcvd_count_acc_init;
      summary_info.pcie_nak_rcvd_count_acc += gpu_info.pcie_nak_rcvd_count_acc;
    } else if (gpu_gauges.find({gpus->first, RDC_FI_PCIE_NAK_RCVD_COUNT_ACC}) != gpu_gauges.end()) {
      gpu_info.pcie_nak_rcvd_count_acc =
          gpu_gauges.at({gpus->first, RDC_FI_PCIE_NAK_RCVD_COUNT_ACC}) -
          gpus->second.pcie_nak_rcvd_count_acc_init;
      summary_info.pcie_nak_rcvd_count_acc += gpu_info.pcie_nak_rcvd_count_acc;
    } else {
      gpu_info.pcie_nak_rcvd_count_acc = 0;
    }

    // Total memory is known for the GPUs rdc_device_get_all() lists, not for
    // partition entities; without it, memory utilization is not available.
    uint64_t tmemory = 0;
    auto total = gpu_gauges.find({gpus->first, RDC_FI_GPU_MEMORY_TOTAL});
    if (total != gpu_gauges.end()) {
      tmemory = total->second;
    }

    auto ite = gpus->second.field_summaries.begin();
    for (; ite != gpus->second.field_summaries.end(); ite++) {
      bool sampled = false;
      if (ite->first == RDC_FI_POWER_USAGE) {
        sampled = set_summary(ite->second, gpu_info.power_usage, summary_info.power_usage, 1000000);
      } else if (ite->first == RDC_FI_GPU_MEMORY_USAGE) {
        // Utilization is in percent of the total memory, which a partition has no reading for.
        if (tmemory >= 100) {
          sampled = set_summary(ite->second, gpu_info.memory_utilization,
                                summary_info.memory_utilization, tmemory / 100);
        }
        gpu_info.max_gpu_memory_used = ite->second.max_value;
        summary_info.max_gpu_memory_used =
            std::max(summary_info.max_gpu_memory_used, gpu_info.max_gpu_memory_used);
      } else if (ite->first == RDC_FI_GPU_CLOCK) {
        sampled = set_summary(ite->second, gpu_info.gpu_clock, summary_info.gpu_clock, 1000000);
      } else if (ite->first == RDC_FI_GPU_UTIL) {
        sampled =
            set_summary(ite->second, gpu_info.gpu_utilization, summary_info.gpu_utilization, 1);
      } else if (ite->first == RDC_FI_GPU_TEMP) {
        sampled =
            set_summary(ite->second, gpu_info.gpu_temperature, summary_info.gpu_temperature, 1000);
      } else if (ite->first == RDC_FI_MEM_CLOCK) {
        sampled =
            set_summary(ite->second, gpu_info.memory_clock, summary_info.memory_clock, 1000000);
      } else if (ite->first == RDC_FI_PCIE_TX) {
        sampled = set_summary(ite->second, gpu_info.pcie_tx, summary_info.pcie_tx, 1024 * 1024);
      } else if (ite->first == RDC_FI_PCIE_RX) {
        sampled = set_summary(ite->second, gpu_info.pcie_rx, summary_info.pcie_rx, 1024 * 1024);
      } else if (ite->first == RDC_FI_PCIE_BANDWIDTH) {
        sampled = set_summary(ite->second, gpu_info.pcie_total, summary_info.pcie_total, 1);
      }
      if (sampled) {
        ++gpus_with_samples[ite->first];
      }
    }
  }

  set_average_summary(summary_info.power_usage, gpus_with_samples[RDC_FI_POWER_USAGE]);
  set_average_summary(summary_info.gpu_clock, gpus_with_samples[RDC_FI_GPU_CLOCK]);
  set_average_summary(summary_info.gpu_utilization, gpus_with_samples[RDC_FI_GPU_UTIL]);
  set_average_summary(summary_info.memory_utilization, gpus_with_samples[RDC_FI_GPU_MEMORY_USAGE]);
  set_average_summary(summary_info.pcie_tx, gpus_with_samples[RDC_FI_PCIE_TX]);
  set_average_summary(summary_info.pcie_rx, gpus_with_samples[RDC_FI_PCIE_RX]);
  set_average_summary(summary_info.pcie_total, gpus_with_samples[RDC_FI_PCIE_BANDWIDTH]);
  set_average_summary(summary_info.gpu_temperature, gpus_with_samples[RDC_FI_GPU_TEMP]);
  set_average_summary(summary_info.memory_clock, gpus_with_samples[RDC_FI_MEM_CLOCK]);

  // Set process start/stop info
  const auto& je = job_stats->second;
  p_job_info->num_processes = je.num_processes;
  for (uint32_t i = 0; i < je.num_processes; ++i) {
    p_job_info->processes[i] = je.processes[i];
  }

  return RDC_ST_OK;
}

void RdcCacheManagerImpl::set_average_summary(rdc_stats_summary_t& summary, uint32_t num_gpus) {
  if (num_gpus == 0) {
    return;  // No samples: the average stays 0 and min_value at its maximum (N/A).
  }
  summary.average = summary.average / num_gpus;
  summary.standard_deviation = summary.standard_deviation / num_gpus;
}

rdc_status_t RdcCacheManagerImpl::rdc_job_start_stats(const char job_id[64],
                                                      const rdc_group_info_t& ginfo,
                                                      const rdc_field_group_info_t& finfo,
                                                      const rdc_gpu_gauges_t& gpu_gauges) {
  RdcJobStatsCacheEntry cacheEntry{};
  cacheEntry.start_time = std::time(nullptr);
  cacheEntry.end_time = 0;
  cacheEntry.num_processes = 0;
  cacheEntry.pid_to_index.clear();
  for (auto& p : cacheEntry.processes) p = {};
  for (unsigned int i = 0; i < ginfo.count; i++) {  // GPUs
    GpuSummaryStats gstats;
    gstats.energy_consumed = 0;
    gstats.energy_last_time = 0;
    for (unsigned int j = 0; j < finfo.count; j++) {  // init fields
      FieldSummaryStats s;
      s.count = 0;
      s.max_value = s.min_value = s.total_value = 0;
      gstats.field_summaries.insert({finfo.field_ids[j], s});
    }

    gstats.ecc_correct_init = 0;
    if (gpu_gauges.find({ginfo.entity_ids[i], RDC_FI_ECC_CORRECT_TOTAL}) != gpu_gauges.end()) {
      gstats.ecc_correct_init = gpu_gauges.at({ginfo.entity_ids[i], RDC_FI_ECC_CORRECT_TOTAL});
    }

    gstats.ecc_uncorrect_init = 0;
    if (gpu_gauges.find({ginfo.entity_ids[i], RDC_FI_ECC_UNCORRECT_TOTAL}) != gpu_gauges.end()) {
      gstats.ecc_uncorrect_init = gpu_gauges.at({ginfo.entity_ids[i], RDC_FI_ECC_UNCORRECT_TOTAL});
    }

    gstats.pcie_lc_perf_other_end_recovery_count_init = 0;
    if (gpu_gauges.find({ginfo.entity_ids[i], RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY}) !=
        gpu_gauges.end()) {
      gstats.pcie_lc_perf_other_end_recovery_count_init =
          gpu_gauges.at({ginfo.entity_ids[i], RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY});
    }

    gstats.pcie_nak_sent_count_acc_init = 0;
    if (gpu_gauges.find({ginfo.entity_ids[i], RDC_FI_PCIE_NAK_SENT_COUNT_ACC}) !=
        gpu_gauges.end()) {
      gstats.pcie_nak_sent_count_acc_init =
          gpu_gauges.at({ginfo.entity_ids[i], RDC_FI_PCIE_NAK_SENT_COUNT_ACC});
    }

    gstats.pcie_nak_rcvd_count_acc_init = 0;
    if (gpu_gauges.find({ginfo.entity_ids[i], RDC_FI_PCIE_NAK_RCVD_COUNT_ACC}) !=
        gpu_gauges.end()) {
      gstats.pcie_nak_rcvd_count_acc_init =
          gpu_gauges.at({ginfo.entity_ids[i], RDC_FI_PCIE_NAK_RCVD_COUNT_ACC});
    }

    cacheEntry.gpu_stats.insert({ginfo.entity_ids[i], gstats});
  }

  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto old_stats = cache_jobs_.find(job_id);
  if (old_stats != cache_jobs_.end()) {
    // A job started again replaces its old stats.
    cache_jobs_.erase(old_stats);
  } else if (cache_jobs_.size() >= kMaxJobs && oldest_stopped_job() == cache_jobs_.end()) {
    return RDC_ST_MAX_LIMIT;
  }
  cacheEntry.start_order = job_starts_++;
  cache_jobs_.insert({job_id, std::move(cacheEntry)});
  return RDC_ST_OK;
}

void RdcCacheManagerImpl::evict_jobs() {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  while (cache_jobs_.size() > kMaxJobs) {
    auto oldest = oldest_stopped_job();
    if (oldest == cache_jobs_.end()) {
      return;
    }
    RDC_LOG(RDC_INFO,
            "Removed the stats of job " << oldest->first << ": RDC keeps " << kMaxJobs << " jobs");
    cache_jobs_.erase(oldest);
  }
}

RdcJobStatsCache::iterator RdcCacheManagerImpl::oldest_stopped_job() {
  auto oldest = cache_jobs_.end();
  for (auto job = cache_jobs_.begin(); job != cache_jobs_.end(); ++job) {
    const auto& stats = job->second;
    if (stats.end_time == 0) {
      continue;  // running
    }
    if (oldest == cache_jobs_.end() ||
        std::tie(stats.end_time, stats.start_order) <
            std::tie(oldest->second.end_time, oldest->second.start_order)) {
      oldest = job;
    }
  }
  return oldest;
}

void RdcCacheManagerImpl::rdc_job_start_done(const char job_id[64]) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto job = cache_jobs_.find(job_id);
  if (job != cache_jobs_.end()) {
    job->second.started = true;
  }
}

rdc_status_t RdcCacheManagerImpl::rdc_job_stop_stats(const char job_id[64],
                                                     const rdc_gpu_gauges_t& gpu_gauges) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto job_stats = cache_jobs_.find(job_id);

  if (job_stats == cache_jobs_.end()) {
    return RDC_ST_NOT_FOUND;
  }

  job_stats->second.end_time = std::time(nullptr);

  // update the ecc errors
  auto gpus = job_stats->second.gpu_stats.begin();
  for (; gpus != job_stats->second.gpu_stats.end(); gpus++) {
    if (gpu_gauges.find({gpus->first, RDC_FI_ECC_CORRECT_TOTAL}) != gpu_gauges.end()) {
      gpus->second.ecc_correct_init =
          gpu_gauges.at({gpus->first, RDC_FI_ECC_CORRECT_TOTAL}) - gpus->second.ecc_correct_init;
    }

    if (gpu_gauges.find({gpus->first, RDC_FI_ECC_UNCORRECT_TOTAL}) != gpu_gauges.end()) {
      gpus->second.ecc_uncorrect_init = gpu_gauges.at({gpus->first, RDC_FI_ECC_UNCORRECT_TOTAL}) -
                                        gpus->second.ecc_uncorrect_init;
    }

    if (gpu_gauges.find({gpus->first, RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY}) !=
        gpu_gauges.end()) {
      gpus->second.pcie_lc_perf_other_end_recovery_count_init =
          gpu_gauges.at({gpus->first, RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY}) -
          gpus->second.pcie_lc_perf_other_end_recovery_count_init;
    }

    if (gpu_gauges.find({gpus->first, RDC_FI_PCIE_NAK_SENT_COUNT_ACC}) != gpu_gauges.end()) {
      gpus->second.pcie_nak_sent_count_acc_init =
          gpu_gauges.at({gpus->first, RDC_FI_PCIE_NAK_SENT_COUNT_ACC}) -
          gpus->second.pcie_nak_sent_count_acc_init;
    }

    if (gpu_gauges.find({gpus->first, RDC_FI_PCIE_NAK_RCVD_COUNT_ACC}) != gpu_gauges.end()) {
      gpus->second.pcie_nak_rcvd_count_acc_init =
          gpu_gauges.at({gpus->first, RDC_FI_PCIE_NAK_RCVD_COUNT_ACC}) -
          gpus->second.pcie_nak_rcvd_count_acc_init;
    }
  }

  return RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_health_set(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                                 const rdc_field_value& value) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  RdcFieldKey field{gpu_index, value.field_id};

  // Set initial values
  RdcCacheEntry entry;
  entry.last_time = value.ts;
  entry.value = value.value;
  entry.type = value.type;

  auto health_ite = cache_health_.find(group_id);
  if (health_ite == cache_health_.end()) {
    std::vector<RdcCacheEntry> ve;
    ve.push_back(entry);

    RdcCacheSamples cache_sample;
    cache_sample.insert({field, ve});

    cache_health_.insert({group_id, cache_sample});
  } else {
    auto samples_ite = health_ite->second.find(field);
    if (samples_ite == health_ite->second.end()) {
      std::vector<RdcCacheEntry> ve;
      ve.push_back(entry);

      health_ite->second.insert({field, ve});
    } else {
      samples_ite->second.push_back(entry);
    }
  }

  return RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_health_get_values(
    rdc_gpu_group_t group_id, uint32_t gpu_index, rdc_field_t field_id, uint64_t start_timestamp,
    uint64_t end_timestamp, rdc_field_value* start_value, rdc_field_value* end_value) {
  if (!start_value && !end_value) return RDC_ST_BAD_PARAMETER;

  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto health_ite = cache_health_.find(group_id);
  if (health_ite == cache_health_.end()) return RDC_ST_NOT_FOUND;

  RdcFieldKey field{gpu_index, field_id};
  auto samples_ite = health_ite->second.find(field);
  if (samples_ite == health_ite->second.end() || samples_ite->second.size() == 0)
    return RDC_ST_NOT_FOUND;

  auto cache_values = samples_ite->second;
  rdc_status_t result = RDC_ST_OK;
  if (start_value != nullptr) {
    // get start value
    result = RDC_ST_NOT_FOUND;
    for (auto entry = cache_values.begin(); entry != cache_values.end(); entry++) {
      if (entry->last_time >= start_timestamp) {
        start_value->field_id = field_id;
        start_value->ts = entry->last_time;
        start_value->type = entry->type;
        if (entry->type == STRING)
          strncpy_with_null(start_value->value.str, entry->value.str, RDC_MAX_STR_LENGTH);
        else
          start_value->value.l_int = entry->value.l_int;
        result = RDC_ST_OK;
        break;
      }
    }  // end for
  }  // end if

  if ((RDC_ST_OK == result) && (end_value != nullptr)) {
    // get end value
    result = RDC_ST_NOT_FOUND;
    for (auto entry = cache_values.rbegin(); entry != cache_values.rend(); entry++) {
      if (entry->last_time <= end_timestamp) {
        end_value->field_id = field_id;
        end_value->ts = entry->last_time;
        end_value->type = entry->type;
        if (entry->type == STRING)
          strncpy_with_null(end_value->value.str, entry->value.str, RDC_MAX_STR_LENGTH);
        else
          end_value->value.l_int = entry->value.l_int;
        result = RDC_ST_OK;
        break;
      }
    }  // end for
  }  // end if

  return result;
}

rdc_status_t RdcCacheManagerImpl::rdc_health_clear(rdc_gpu_group_t group_id) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  cache_health_.erase(group_id);
  return RDC_ST_OK;
}

rdc_status_t RdcCacheManagerImpl::rdc_update_health_stats(rdc_gpu_group_t group_id,
                                                          uint32_t gpu_index,
                                                          const rdc_field_value& value) {
  std::lock_guard<std::mutex> guard(cache_mutex_);
  auto health_ite = cache_health_.find(group_id);
  if (health_ite == cache_health_.end()) {
    return RDC_ST_NOT_FOUND;
  }

  RdcFieldKey field{gpu_index, value.field_id};
  auto samples_ite = health_ite->second.find(field);
  if (samples_ite == health_ite->second.end()) {
    return RDC_ST_NOT_FOUND;
  }

  // Keep at most HEALTH_MAX_KEEP_SAMPLES, counting the new one.
  auto& cache_values = samples_ite->second;
  if (cache_values.size() >= HEALTH_MAX_KEEP_SAMPLES) {
    cache_values.erase(cache_values.begin(), cache_values.end() - (HEALTH_MAX_KEEP_SAMPLES - 1));
  }

  RdcCacheEntry entry;
  entry.last_time = value.ts;
  entry.value = value.value;
  entry.type = value.type;

  cache_values.push_back(entry);

  return RDC_ST_OK;
}

}  // namespace rdc
}  // namespace amd
