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
#ifndef INCLUDE_RDC_LIB_IMPL_RDCCACHEMANAGERIMPL_H_
#define INCLUDE_RDC_LIB_IMPL_RDCCACHEMANAGERIMPL_H_

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_lib/RdcCacheManager.h"
#include "rdc_lib/rdc_common.h"

#define HEALTH_MAX_KEEP_SAMPLES 300

namespace amd {
namespace rdc {

// Note, the .cc code relies on RdcCacheEntry only having plain-old-data
// types and arrays (no pointers). If a pointer is added, make sure to update
// any code that copies this structure.
struct RdcCacheEntry {
  uint64_t last_time;
  rdc_field_type_t type;
  rdc_field_value_data value;
};

typedef std::map<RdcFieldKey, std::vector<RdcCacheEntry>> RdcCacheSamples;

// The cached samples of each field, oldest first. A new sample can drop the oldest one
// (rdc_update_cache()), which a deque does without moving the others.
typedef std::map<RdcFieldKey, std::deque<RdcCacheEntry>> RdcFieldSamples;

struct FieldSummaryStats {
  int64_t max_value;
  int64_t min_value;
  int64_t total_value;

  // Use Welford algorithm to calculate the standard deviations.
  // https://en.wikipedia.org/wiki/Standard_deviation#Rapid_calculation_methods
  // https://www.johndcook.com/blog/standard_deviation/
  double old_m;
  double old_s;
  double new_m;
  double new_s;

  uint64_t last_time;
  uint64_t count;
};

struct GpuSummaryStats {
  double energy_consumed;  // joules
  uint64_t energy_last_time;
  uint64_t ecc_correct_init;                            // Init counter when job starts
  uint64_t ecc_uncorrect_init;                          // Init counter when job starts
  uint32_t pcie_lc_perf_other_end_recovery_count_init;  // Init counter when job starts
  uint32_t pcie_nak_sent_count_acc_init;                // Init counter when job starts
  uint32_t pcie_nak_rcvd_count_acc_init;                // Init counter when job starts
  std::map<uint32_t, FieldSummaryStats> field_summaries;
};

// Per job entry
struct RdcJobStatsCacheEntry {
  uint64_t start_time;
  uint64_t end_time;     // 0 while the job runs
  uint64_t start_order;  // counts job starts; orders jobs that stopped in the same second
  bool started = false;  // rdc_job_get_stats() finds the job once its start has worked
  std::map<uint32_t, GpuSummaryStats> gpu_stats;

  uint32_t num_processes = 0;
  bool processes_dropped = false;  // logged once, when a process does not fit
  std::array<rdc_process_status_info_t, RDC_MAX_NUM_PROCESSES_STATUS> processes{};
  std::map<uint32_t, uint32_t> pid_to_index;
};

// <job_id, job_stats>
typedef std::map<std::string, RdcJobStatsCacheEntry> RdcJobStatsCache;

// <group_id, health_samples>
typedef std::map<rdc_gpu_group_t, RdcCacheSamples> RdcHealthStatsCache;

class RdcCacheManagerImpl : public RdcCacheManager {
 public:
  // The most jobs, running or stopped, the cache keeps. rdc_job_start_stats()
  // of a new job fails with RDC_ST_MAX_LIMIT when that many jobs run; else it
  // may hold one job more until evict_jobs() removes the job that stopped first.
  static constexpr size_t kMaxJobs = 256;

  // Above this many field samples, the cache logs an error, at most once a minute.
  static constexpr uint64_t kWarnSamples = 4000000;
  explicit RdcCacheManagerImpl(uint64_t warn_samples = kWarnSamples);

  rdc_status_t rdc_field_get_latest_value(uint32_t gpu_index, rdc_field_t field,
                                          rdc_field_value* value) override;
  rdc_status_t rdc_field_get_value_since(uint32_t gpu_index, rdc_field_t field,
                                         uint64_t since_time_stamp, uint64_t* next_since_time_stamp,
                                         rdc_field_value* value) override;
  rdc_status_t rdc_update_cache(uint32_t gpu_index, const rdc_field_value& value) override;
  rdc_status_t evict_cache(uint32_t gpu_index, rdc_field_t field_id, uint64_t max_keep_samples,
                           double max_keep_age) override;
  std::string get_cache_stats() override;

  rdc_status_t rdc_job_get_stats(const char job_id[64], const rdc_gpu_gauges_t& gpu_gauges,
                                 rdc_job_info_t* p_job_info) override;
  rdc_status_t rdc_job_start_stats(const char job_id[64], const rdc_group_info_t& group,
                                   const rdc_field_group_info_t& finfo,
                                   const rdc_gpu_gauges_t& gpu_gauges) override;
  void rdc_job_start_done(const char job_id[64]) override;
  rdc_status_t rdc_job_stop_stats(const char job_id[64],
                                  const rdc_gpu_gauges_t& gpu_gauge) override;
  rdc_status_t rdc_update_job_stats(uint32_t gpu_index, const std::string& job_id,
                                    const rdc_field_value& value) override;
  rdc_status_t rdc_job_remove(const char job_id[64]) override;
  rdc_status_t rdc_job_remove_all() override;
  void evict_jobs() override;

  rdc_status_t rdc_health_set(rdc_gpu_group_t group_id, uint32_t gpu_index,
                              const rdc_field_value& value) override;
  rdc_status_t rdc_health_get_values(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                     rdc_field_t field_id, uint64_t start_timestamp,
                                     uint64_t end_timestamp, rdc_field_value* start_value,
                                     rdc_field_value* end_value) override;
  rdc_status_t rdc_health_clear(rdc_gpu_group_t group_id) override;
  rdc_status_t rdc_update_health_stats(rdc_gpu_group_t group_id, uint32_t gpu_index,
                                       const rdc_field_value& value) override;

 private:
  // Returns whether `stats` has samples, which are then added to `summary`.
  bool set_summary(const FieldSummaryStats& stats, rdc_stats_summary_t& gpu,
                   rdc_stats_summary_t& summary,  // NOLINT
                   int64_t adjuster);
  void set_average_summary(rdc_stats_summary_t& summary,
                           uint32_t num_gpus);  // NOLINT
  // The stopped job that stopped first (ties: the one started first), or
  // cache_jobs_.end(). The caller holds cache_mutex_.
  RdcJobStatsCache::iterator oldest_stopped_job();
  // The limits of a field's watches that evict_cache() was last given. rdc_update_cache()
  // applies them to each new sample, and the reads return no sample older than
  // max_keep_age: they hold between two clean-ups too.
  struct FieldLimits {
    uint64_t max_keep_samples;
    double max_keep_age;  // seconds
  };
  // Whether `entry` is older than limits->max_keep_age at `now` (milliseconds), as every sample
  // is with a max_keep_age of 0; false without limits.
  static bool too_old(const RdcCacheEntry& entry, const FieldLimits* limits, uint64_t now);
  // Drops the samples that `limits` does not keep at `now`: the oldest beyond
  // max_keep_samples, then the oldest while they are too old. The caller holds cache_mutex_.
  void apply_limits(std::deque<RdcCacheEntry>* samples, const FieldLimits& limits, uint64_t now);
  // The field's limits, or nullptr. The caller holds cache_mutex_.
  const FieldLimits* limits_of(const RdcFieldKey& field) const;
  RdcFieldSamples cache_samples_;
  std::map<RdcFieldKey, FieldLimits> limits_;  // guarded by cache_mutex_
  RdcJobStatsCache cache_jobs_;
  uint64_t job_starts_ = 0;
  RdcHealthStatsCache cache_health_;
  std::mutex cache_mutex_;
  // The samples in cache_samples_, the number above which the cache warns, and when it last
  // did, in milliseconds since 1970. Guarded by cache_mutex_.
  uint64_t num_samples_ = 0;
  const uint64_t warn_samples_;
  uint64_t last_warning_ms_ = 0;
};

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_IMPL_RDCCACHEMANAGERIMPL_H_
