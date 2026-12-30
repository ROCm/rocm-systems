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
#ifndef INCLUDE_RDC_LIB_IMPL_RDCWATCHTABLEIMPL_H_
#define INCLUDE_RDC_LIB_IMPL_RDCWATCHTABLEIMPL_H_

#include <atomic>
#include <map>
#include <memory>
#include <mutex>  // NOLINT
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "rdc_lib/RdcCacheManager.h"
#include "rdc_lib/RdcGroupSettings.h"
#include "rdc_lib/RdcMetricFetcher.h"
#include "rdc_lib/RdcModuleMgr.h"
#include "rdc_lib/RdcNotification.h"
#include "rdc_lib/RdcWatchTable.h"

namespace amd {
namespace rdc {

//!< The settings for a field or a group of field in the watch table.
struct FieldSettings {
  uint64_t update_freq;
  uint32_t max_keep_samples;
  double max_keep_age;
  bool is_watching;
  uint64_t last_update_time;
};

struct JobWatchTableEntry {
  uint32_t group_id;
  std::vector<RdcFieldKey> fields;  //< store fields for faster query
  uint64_t start_order;             //< the order of the job's start
  uint64_t reads_before = 0;        //< the reads that started before the job (reads_)
};

struct HealthWatchTableEntry {
  unsigned int components;
  rdc_field_grp_t field_group_id;
  std::vector<RdcFieldKey> fields;  //< store fields for faster query
  uint64_t reads_before = 0;        //< the reads that started before the watch (reads_)
};

class RdcWatchTableImpl : public RdcWatchTable {
 public:
  rdc_status_t rdc_job_start_stats(rdc_gpu_group_t group_id, const char job_id[64],
                                   uint64_t update_freq,
                                   const rdc_gpu_gauges_t& gpu_gauge) override;
  rdc_status_t rdc_job_stop_stats(const char job_id[64],
                                  const rdc_gpu_gauges_t& gpu_gauge) override;
  rdc_status_t rdc_job_remove(const char job_id[64]) override;
  rdc_status_t rdc_job_remove_all() override;

  rdc_status_t rdc_field_watch(rdc_gpu_group_t group_id, rdc_field_grp_t field_group_id,
                               uint64_t update_freq, double max_keep_age,
                               uint32_t max_keep_samples) override;

  //!< rdc_field_unwatch() will not remove the entry of a live group from watch_table.
  //!< The unwatched entry is still kept until the max_keep_age of the entry
  //!< is reached, or its group or field group is gone, which will be handled in the
  //!< clean_up() function.
  //!< RDC_ST_OK also for a group or field group that does not exist: its watch left the table.
  rdc_status_t rdc_field_unwatch(rdc_gpu_group_t group_id, rdc_field_grp_t field_group_id) override;

  //!< For tests: the watches in watch_table_, also unwatched ones that clean_up() has not removed
  //!< yet.
  size_t watch_count();

  rdc_status_t rdc_health_set(rdc_gpu_group_t group_id, unsigned int components) override;
  rdc_status_t rdc_health_get(rdc_gpu_group_t group_id, unsigned int* components) override;
  rdc_status_t rdc_health_check(rdc_gpu_group_t group_id, rdc_health_response_t* response) override;
  rdc_status_t rdc_health_clear(rdc_gpu_group_t group_id) override;

  //!< When the RDC is running as RDC_OPERATION_MODE_MANUAL, the user will
  //!< call this function periodically. Instead of providing other APIs to
  //!< cleanup the cache, this function will update and cleanup the cache.
  //!<
  //!< This function may be called very frequently, and the cache cleanup
  //!< is expensive. Internally, this function will throttle the cleanup to
  //!< once per second.
  rdc_status_t rdc_field_update_all() override;
  uint64_t ms_until_next_update() override;
  rdc_status_t rdc_field_listen_notif(uint32_t timeout_ms) override;

  //!< The processes of the running jobs that the table follows, listed or not. For tests.
  size_t job_process_count();

  //!< The processes a job follows at most, listed or not: past it, the unlisted one it began to
  //!< follow first goes, and a job that lists them all follows no new one. A process is forgotten
  //!< with its end event, or when AMD SMI
  //!< no longer finds a process it found before. AMD SMI places a process that ended on no GPU,
  //!< so one whose end event is lost stays until its job stops or this bound drops it.
  static constexpr size_t kMaxJobProcesses = 4 * RDC_MAX_NUM_PROCESSES_STATUS;

  RdcWatchTableImpl(const RdcGroupSettingsPtr& group_settings, const RdcCacheManagerPtr& cache_mgr,
                    const RdcMetricFetcherPtr& metric_fetcher, const RdcModuleMgrPtr& module_mgr,
                    const RdcNotificationPtr& notif);

 private:
  //!< Stops a running job: ends its watch, then its stats. The caller holds
  //!< job_mutex_.
  rdc_status_t stop_job(const char job_id[64], const rdc_gpu_gauges_t& gpu_gauge);

  //!< Stops the stats of a running job, not its watch. The caller holds
  //!< job_mutex_.
  rdc_status_t stop_job_stats(const char job_id[64], const rdc_gpu_gauges_t& gpu_gauge);

  //!< Removes a job from the job watch table and the cache. The caller holds
  //!< job_mutex_.
  rdc_status_t drop_job(const char job_id[64]);

  //!< Makes room for a job start when every kept job runs: stops the stats of
  //!< the running job, started first, whose GPU group was destroyed or runs a
  //!< later job. A later job keeps its watch; a destroyed group's watch is
  //!< unwatched, and its stats stop even when the unwatch fails. A start that
  //!< succeeds then removes the job as the job that stopped first.
  //!< Returns false if there is no such job or its stop fails. The caller
  //!< holds job_mutex_.
  bool stop_orphaned_job(const rdc_gpu_gauges_t& gpu_gauge);

  //!< Sets the update frequency of each watched field from the watches that hold it, and stops
  //!< watching the fields that no watch holds, in the telemetry module too. A watch whose group
  //!< or field group is gone holds no field, loses its event listeners and leaves watch_table_.
  //!< The caller holds watch_mutex_.
  void refresh_fields_to_watch();

  //!< Helper function to clean up the watch table and cache
  void clean_up();

  //!< Removes the event listeners that the watch of key added. The caller holds watch_mutex_.
  void release_watch_listeners(const RdcFieldGroupKey& key);

  //!< Removes the event listeners that the start of the job added. Takes watch_mutex_.
  void release_job_listeners(const std::string& job_id);

  //!< Removes the event listeners that the starts of the jobs on the group added. The caller
  //!< holds watch_mutex_.
  void release_group_job_listeners(rdc_gpu_group_t group_id);

  //!< Erases the job from job_watch_table_ and, in the same critical section, takes the record
  //!< of the event listeners that its start added, then removes them. Takes watch_mutex_.
  void erase_job(const std::string& job_id);

  //!< Helper function for debug information in watch table and cache
  void debug_status();

  //!< Helper function to get the fields using the group and the field group.
  rdc_status_t get_fields_from_group(rdc_gpu_group_t group_id, rdc_field_grp_t field_group_id,
                                     std::vector<RdcFieldKey>& fields);  // NOLINT

  //!< The jobs whose fields hold (gpu_index, field_id). The caller holds watch_mutex_.
  std::vector<std::string> jobs_holding(uint32_t gpu_index, rdc_field_t field_id) const;

  //!< The groups whose health watch holds (gpu_index, field_id). The caller holds watch_mutex_.
  std::vector<rdc_gpu_group_t> health_watches_holding(uint32_t gpu_index,
                                                      rdc_field_t field_id) const;

  //!< rdc_health_clear() for a caller that holds health_mutex_.
  rdc_status_t health_clear(rdc_gpu_group_t group_id);

  //!< A process whose start a GPU of a job reported. The ROCm runtime opens every GPU it can
  //!< see, so each of them reports the start of a process that runs on another: the job lists
  //!< the process once AMD SMI places it on one of the job's GPUs, or at once where AMD SMI
  //!< cannot tell which GPUs a process uses.
  struct JobProcess {
    uint32_t gpu_index;     //!< the GPU whose start event came first
    rdc_field_value start;  //!< that event, passed to the cache when the job lists the process
    uint64_t serial;        //!< the order in which the table began to follow it
    bool listed;            //!< the job lists it
    bool placed;            //!< AMD SMI found the process when asked
    //!< The job's GPUs that reported its start. KFD reports a start once per GPU, so another
    //!< start from one of them is of a new process with the same ID.
    std::set<uint32_t> start_gpus;
    //!< The process that AMD SMI is asked about: the one that the thread the events name runs
    //!< in (RdcMetricFetcher::process_of_thread()), kept for when that thread has ended. 0 until
    //!< the job asks.
    uint32_t process;
  };

  //!< What AMD SMI answered (RdcMetricFetcher::process_uses_gpus()) for a process and the GPUs
  //!< of a job, by job and the ID that the start names.
  struct Placement {
    std::vector<uint32_t> gpus;  //!< the GPUs asked about
    uint32_t process;            //!< the process asked about
    rdc_status_t status;
    bool uses;
  };
  using Placements = std::map<std::pair<std::string, uint32_t>, Placement>;

  //!< Asks AMD SMI, without watch_mutex_, where the processes run whose start the events report
  //!< to a job that does not follow them yet (or follows a process of the same ID that the start
  //!< replaces). It runs on the notification thread, as do list_job_processes() and, for process
  //!< events, process_event().
  Placements place_started_processes(const rdc_evnt_notification_t* events, uint32_t num_events);

  //!< Records a process start or end event of a GPU of the job, with what AMD SMI answered for a
  //!< start. The caller holds watch_mutex_.
  void process_event(const std::string& job_id, uint32_t gpu_index, const rdc_field_value& value,
                     const Placements& placements);

  //!< Asks AMD SMI again, without watch_mutex_, where the processes run that the jobs follow and
  //!< do not list yet, of those the table began to follow before the serial `before`: a job lists
  //!< those on its GPUs and forgets those that ended.
  void list_job_processes(uint64_t before);

  //!< The GPUs of the job. The caller holds watch_mutex_.
  std::vector<uint32_t> job_gpus(const std::string& job_id) const;

  rdc_status_t rdc_notif_update_cache(rdc_evnt_notification_t* events, uint32_t num_events,
                                      const Placements& placements);

  //!< The function will be pass as the callback for bulk fetch. Takes watch_mutex_, which
  //!< rdc_field_update_all() does not hold while it reads: a value of a field that is no longer
  //!< watched is dropped, and a job or health watch that started during the read gets none.
  static rdc_status_t handle_fields(rdc_gpu_field_value_t* values, uint32_t num_values,
                                    void* user_data);

  rdc_status_t create_health_field_group(unsigned int components, rdc_field_grp_t* field_group_id);
  //!< output: Whether health incidents are full
  bool add_health_incident(uint32_t gpu_index, rdc_health_system_t component,
                           rdc_health_result_t health, uint32_t err_code, std::string err_msg,
                           rdc_health_incidents_t* incident, rdc_health_response_t* response);
  rdc_status_t get_start_end_values(rdc_gpu_group_t group_id, uint32_t gpu_index, rdc_field_t field,
                                    uint64_t start_timestamp, rdc_field_value* start_value,
                                    rdc_field_value* end_value);
  rdc_status_t pcie_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                          rdc_health_response_t* response);
  rdc_status_t xgmi_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                          rdc_health_response_t* response);
  rdc_status_t memory_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                            rdc_health_response_t* response);
  rdc_status_t eeprom_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                            rdc_health_response_t* response);
  rdc_status_t thermal_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                             rdc_health_response_t* response);
  rdc_status_t power_check(rdc_gpu_group_t group_id, uint32_t gpu_index,
                           rdc_health_response_t* response);

  RdcGroupSettingsPtr group_settings_;
  RdcCacheManagerPtr cache_mgr_;
  RdcMetricFetcherPtr metric_fetcher_;
  RdcModuleMgrPtr rdc_module_mgr_;
  RdcNotificationPtr notifications_;

  //!< The watch table to store the watch settings.
  std::map<RdcFieldGroupKey, FieldSettings> watch_table_;

  //!< <job_id, gpu_group_id> pairs
  std::map<std::string, JobWatchTableEntry> job_watch_table_;

  //!< The event fields that each watch, and each job's start, added as listeners
  //!< (RdcNotification::add_event_listeners()): its unwatch, or the job's stop, removes them.
  std::map<RdcFieldGroupKey, std::vector<RdcFieldKey>> watch_listeners_;
  std::map<std::string, std::vector<RdcFieldKey>> job_listeners_;

  //!< The processes that started on the GPUs of each running job, by process ID, until they
  //!< end or the job stops. Guarded by watch_mutex_. Only the notification thread adds, lists
  //!< and ends them, asking AMD SMI without the lock; erase_job() and rdc_job_remove_all()
  //!< drop a job's.
  std::map<std::string, std::map<uint32_t, JobProcess>> job_processes_;
  uint64_t next_process_serial_ = 0;

  //!< The settings for each field can be deduced from watch_table. But every
  //!< rdc_field_update_all() call needs to deduce them. To improve the
  //!< performance, the fields_to_watch_ is used to track the field settings.
  //!< Those settings are updated when watching or unwatching, and once a
  //!< second by clean_up().
  std::map<RdcFieldKey, FieldSettings> fields_to_watch_;

  //!< The health watch table to store the health settings.
  std::map<uint32_t, HealthWatchTableEntry> health_watch_table_;

  //!< The last clean up time
  std::atomic<uint64_t> last_cleanup_time_;
  std::mutex watch_mutex_;

  //!< rdc_field_update_all() runs one at a time: it reads the fields without watch_mutex_, so
  //!< that a slow read holds up no watch, job or health call. Taken before watch_mutex_.
  std::mutex update_mutex_;

  //!< The reads that rdc_field_update_all() started. Guarded by watch_mutex_.
  uint64_t reads_ = 0;

  //!< Job starts, stops and removals run one at a time, so a start's check,
  //!< its entries and their rollback do not interleave with another job call.
  //!< Taken before watch_mutex_.
  std::mutex job_mutex_;

  //!< Health sets and clears run one at a time, so a set's rollback does not clear the
  //!< watch of another set, and no set or clear destroys the field group of a set in
  //!< progress. Taken before watch_mutex_.
  std::mutex health_mutex_;

  //!< Event reads run one at a time, each with the application of its events, so a read
  //!< that finds no event waiting comes after the application of every event read before
  //!< it: a job stopped after such a read has them. Taken before watch_mutex_.
  std::mutex listen_mutex_;

  //!< The start_order of the next job start. Guarded by job_mutex_.
  uint64_t next_start_order_ = 0;
};

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_IMPL_RDCWATCHTABLEIMPL_H_
