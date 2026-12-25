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
#ifndef INCLUDE_RDC_LIB_IMPL_RDCMETRICFETCHERIMPL_H_
#define INCLUDE_RDC_LIB_IMPL_RDCMETRICFETCHERIMPL_H_

#include <condition_variable>  // NOLINT(build/c++11)
#include <future>              // NOLINT(build/c++11)
#include <map>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <queue>

#include "amd_smi/amdsmi.h"
#include "rdc_lib/RdcMetricFetcher.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

//!< Some metrics, like PCIe throughput may take a second to retrieve. The
//!< MetricValue will cache those metrics for async retrieve.
struct MetricValue {
  uint64_t cache_ttl;
  uint64_t last_time;
  rdc_field_value value;
};

//!< Cached memory-activity accumulator sample. Used to derive current memory
//!< bandwidth from the change in mem_activity_acc over firmware time, which
//!< also reflects DMA/copy traffic that instantaneous UMC activity misses.
struct MemActivitySample {
  uint64_t mem_activity_acc;
  uint64_t firmware_timestamp;
};

// This union represents any SMI handles require initialization and/or
// shut down. There should only be one instance of this for each raw event
// used. For example, if a field group includes a pseudo-event and the
// underlying raw event, then only one FieldSMIData should be created,
// and it should be used by both events.
struct FieldSMIData {
  union {
    amdsmi_event_handle_t evt_handle;
  };
  //!< Held across the AMD SMI calls on the counter once it is in smi_data_, so that its unwatch
  //!< waits for a read of this counter only.
  std::mutex mutex;
  //!< Set under mutex when the counter is destroyed: a read that found it before reads nothing.
  bool destroyed = false;
  ~FieldSMIData() {}
  FieldSMIData() : evt_handle(0) {}
};

//!< The data structure to store the async fetch task
class RdcMetricFetcherImpl;
struct MetricTask {
  RdcFieldKey field;
  std::function<void(RdcMetricFetcherImpl&, RdcFieldKey)> task;
};

class RdcMetricFetcherImpl final : public RdcMetricFetcher {
 public:
  rdc_status_t fetch_smi_field(uint32_t gpu_index, rdc_field_t field_id,
                               rdc_field_value* value) override;
  rdc_status_t bulk_fetch_smi_fields(
      rdc_gpu_field_t* fields, uint32_t fields_count,
      std::vector<rdc_gpu_field_value_t>& results) override;  // NOLINT
  RdcMetricFetcherImpl();
  ~RdcMetricFetcherImpl() final;

  rdc_status_t acquire_smi_handle(RdcFieldKey fk) override;
  rdc_status_t delete_smi_handle(RdcFieldKey fk) override;

  //!< In a pass, the throttle health fields read a GPU's violation status, which takes AMD SMI
  //!< about 100 ms, once.
  void begin_pass() override;
  void end_pass() override;

 private:
  std::shared_ptr<FieldSMIData> get_smi_data(RdcFieldKey key);

  uint64_t now();
  void get_ecc(uint32_t gpu_index, rdc_field_t field_id, rdc_field_value* value);
  void get_afid(uint32_t gpu_index, rdc_field_value* value);
  void get_ecc_total(uint32_t gpu_index, rdc_field_t field_id, rdc_field_value* value);

  //!< return true if starting async_get
  bool async_get_pcie_throughput(uint32_t gpu_index, rdc_field_t field_id, rdc_field_value* value);
  void get_pcie_throughput(const RdcFieldKey& key);

  // fetch_smi_field() before its status conversion: value->status is an amdsmi_status_t.
  rdc_status_t read_smi_field_(uint32_t gpu_index, rdc_field_t field_id, rdc_field_value* value);
  rdc_status_t fetch_gpu_field_(uint32_t gpu_index, rdc_field_t field_id, rdc_field_value* value,
                                amdsmi_processor_handle& processor_handle);
  rdc_status_t fetch_gpu_partition_field_(uint32_t gpu_index, rdc_field_t field_id,
                                          rdc_field_value* value);
  bool is_partition_of_split_gpu_(uint32_t gpu_index);
#ifdef ENABLE_ESMI_LIB
  rdc_status_t fetch_cpu_field_(uint32_t gpu_index, rdc_field_t field_id, rdc_field_value* value);
#endif

  bool async_fetching = false;

  //!< Async metric retrieve
  std::map<RdcFieldKey, MetricValue> async_metrics_;
  // The event counters. A field's unwatch can destroy its counter while the fields are read
  // (RdcWatchTableImpl reads them without its watch_mutex_). smi_data_mutex_ guards the map
  // only: each counter is read and destroyed under its own mutex, and created before it is
  // in the map, so the fetcher holds up no read of a counter for an AMD SMI call on another.
  std::map<RdcFieldKey, std::shared_ptr<FieldSMIData>> smi_data_;
  std::mutex smi_data_mutex_;
  // Held by acquire_smi_handle() and delete_smi_handle() of an event field: counters are
  // created and destroyed one at a time, as RdcWatchTableImpl's watch_mutex_ already has them,
  // so that a field has one counter and an unwatch waits for a watch of its field. Taken
  // before smi_data_mutex_ and a counter's mutex.
  std::mutex smi_watch_mutex_;
  std::queue<MetricTask> updated_tasks_;
  std::mutex task_mutex_;
  std::future<void> updater_;  // keep the future of updater
  std::condition_variable cv_;
  std::atomic<bool> task_started_;

  //!< Previous memory-activity accumulator sample per GPU index, used to derive
  //!< current memory bandwidth (guarded by mem_activity_mutex_).
  std::map<uint32_t, MemActivitySample> mem_activity_cache_;
  std::mutex mem_activity_mutex_;

  //!< is_partition_of_split_gpu_()'s answers per GPU index, kept for the GPU table
  //!< split_gpu_table_ (guarded by split_gpu_mutex_).
  std::shared_ptr<const GpuHandleTable> split_gpu_table_;
  std::map<uint32_t, bool> split_gpu_answers_;
  std::mutex split_gpu_mutex_;
};

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_IMPL_RDCMETRICFETCHERIMPL_H_
