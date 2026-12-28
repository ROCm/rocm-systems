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
#ifndef INCLUDE_RDC_LIB_IMPL_RDCEMBEDDEDHANDLER_H_
#define INCLUDE_RDC_LIB_IMPL_RDCEMBEDDEDHANDLER_H_

#include <future>  // NOLINT(build/c++11)
#include <mutex>   // NOLINT(build/c++11)

#include "rdc_lib/RdcCacheManager.h"
#include "rdc_lib/RdcGroupSettings.h"
#include "rdc_lib/RdcHandler.h"
#include "rdc_lib/RdcMetricFetcher.h"
#include "rdc_lib/RdcModuleMgr.h"
#include "rdc_lib/RdcNotification.h"
#include "rdc_lib/RdcPartition.h"
#include "rdc_lib/RdcWatchTable.h"
#include "rdc_lib/impl/RdcConfigSettingsImpl.h"
#include "rdc_lib/impl/RdcMetricsUpdaterImpl.h"
#include "rdc_lib/impl/RdcPolicyImpl.h"
#include "rdc_lib/impl/RdcTopologyLinkImpl.h"
#include "rdc_lib/impl/SmiUtils.h"

namespace amd {
namespace rdc {

class RdcEmbeddedHandler final : public RdcHandler {
 public:
  // Job API
  rdc_status_t rdc_job_start_stats(rdc_gpu_group_t groupId, const char job_id[64],
                                   uint64_t update_freq) override;
  rdc_status_t rdc_job_get_stats(const char jobId[64], rdc_job_info_t* p_job_info) override;
  rdc_status_t rdc_job_stop_stats(const char job_id[64]) override;
  rdc_status_t rdc_job_remove(const char job_id[64]) override;
  rdc_status_t rdc_job_remove_all() override;

  // Discovery API
  rdc_status_t rdc_device_get_all(uint32_t gpu_index_list[RDC_MAX_NUM_DEVICES],
                                  uint32_t* count) override;
  rdc_status_t rdc_device_get_attributes(uint32_t gpu_index,
                                         rdc_device_attributes_t* p_rdc_attr) override;
  rdc_status_t rdc_device_get_component_version(rdc_component_t component,
                                                rdc_component_version_t* p_rdc_compv) override;

  // Group API
  rdc_status_t rdc_group_gpu_create(rdc_group_type_t type, const char* group_name,
                                    rdc_gpu_group_t* p_rdc_group_id) override;
  rdc_status_t rdc_group_gpu_add(rdc_gpu_group_t groupId, uint32_t gpu_index) override;
  rdc_status_t rdc_group_field_create(uint32_t num_field_ids, rdc_field_t* field_ids,
                                      const char* field_group_name,
                                      rdc_field_grp_t* rdc_field_group_id) override;
  rdc_status_t rdc_group_field_add_field(rdc_field_grp_t rdc_field_group_id,
                                         rdc_field_t field_id) override;
  rdc_status_t rdc_group_field_get_info(rdc_field_grp_t rdc_field_group_id,
                                        rdc_field_group_info_t* field_group_info) override;
  rdc_status_t rdc_group_gpu_get_info(rdc_gpu_group_t p_rdc_group_id,
                                      rdc_group_info_t* p_rdc_group_info) override;
  rdc_status_t rdc_group_get_all_ids(rdc_gpu_group_t group_id_list[], uint32_t* count) override;
  rdc_status_t rdc_group_field_get_all_ids(rdc_field_grp_t field_group_id_list[],
                                           uint32_t* count) override;
  rdc_status_t rdc_group_gpu_destroy(rdc_gpu_group_t p_rdc_group_id) override;
  rdc_status_t rdc_group_field_destroy(rdc_field_grp_t rdc_field_group_id) override;

  // Field API
  rdc_status_t rdc_field_watch(rdc_gpu_group_t group_id, rdc_field_grp_t field_group_id,
                               uint64_t update_freq, double max_keep_age,
                               uint32_t max_keep_samples) override;
  rdc_status_t rdc_field_get_latest_value(uint32_t gpu_index, rdc_field_t field,
                                          rdc_field_value* value) override;
  rdc_status_t rdc_field_get_value_since(uint32_t gpu_index, rdc_field_t field,
                                         uint64_t since_time_stamp, uint64_t* next_since_time_stamp,
                                         rdc_field_value* value) override;
  rdc_status_t rdc_field_unwatch(rdc_gpu_group_t group_id, rdc_field_grp_t field_group_id) override;
  // Diagnostic API
  rdc_status_t rdc_diagnostic_run(rdc_gpu_group_t group_id, rdc_diag_level_t level,
                                  const char* config, size_t config_size,
                                  rdc_diag_response_t* response,
                                  rdc_diag_callback_t* callback) override;
  rdc_status_t rdc_test_case_run(rdc_gpu_group_t group_id, rdc_diag_test_cases_t test_case,
                                 const char* config, size_t config_size,
                                 rdc_diag_test_result_t* result,
                                 rdc_diag_callback_t* callback) override;

  // Control API
  rdc_status_t rdc_field_update_all(uint32_t wait_for_update) override;

  // It is just a client interface under the GRPC framework and is not used as an RDC API.
  // Pure virtual functions need to be overridden.
  rdc_status_t get_mixed_component_version(mixed_component_t component,
                                           mixed_component_version_t* p_mixed_compv) override;
  // Policy API
  rdc_status_t rdc_policy_set(rdc_gpu_group_t group_id, rdc_policy_t policy) override;

  rdc_status_t rdc_policy_get(rdc_gpu_group_t group_id, uint32_t* count,
                              rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS]) override;

  rdc_status_t rdc_policy_delete(rdc_gpu_group_t group_id,
                                 rdc_policy_condition_type_t condition_type) override;

  rdc_status_t rdc_policy_register(rdc_gpu_group_t group_id,
                                   rdc_policy_register_callback callback) override;

  rdc_status_t rdc_policy_unregister(rdc_gpu_group_t group_id) override;

  // Health API
  rdc_status_t rdc_health_set(rdc_gpu_group_t group_id, unsigned int components) override;
  rdc_status_t rdc_health_get(rdc_gpu_group_t group_id, unsigned int* components) override;
  rdc_status_t rdc_health_check(rdc_gpu_group_t group_id, rdc_health_response_t* response) override;
  rdc_status_t rdc_health_clear(rdc_gpu_group_t group_id) override;
  rdc_status_t rdc_device_topology_get(uint32_t gpu_index, rdc_device_topology_t* results) override;

  rdc_status_t rdc_link_status_get(rdc_link_status_t* results) override;

  // Set one configure
  rdc_status_t rdc_config_set(rdc_gpu_group_t group_id, rdc_config_setting_t setting) override;

  // Get the setting
  rdc_status_t rdc_config_get(rdc_gpu_group_t group_id,
                              rdc_config_setting_list_t* settings) override;

  // Clear the setting
  rdc_status_t rdc_config_clear(rdc_gpu_group_t group_id) override;

  rdc_status_t rdc_get_num_partition(uint32_t index, uint16_t* num_partition) override;

  rdc_status_t rdc_instance_profile_get(uint32_t entity_index,
                                        rdc_instance_resource_type_t resource_type,
                                        rdc_resource_profile_t* profile) override;

  explicit RdcEmbeddedHandler(rdc_operation_mode_t op_mode);
  ~RdcEmbeddedHandler() final;

 private:
  rdc_status_t get_gpu_gauges(rdc_gpu_gauges_t* gpu_gauges);
  // Applies the notification events, such as process starts and ends, that wait in AMD SMI's
  // queue, without waiting for more.
  void apply_waiting_events();
  // First member: AMD SMI is initialized before the members below start their threads, and
  // released after every one of them is destroyed and has joined its threads.
  SmiSession smi_session_;
  RdcPartitionPtr partition_;
  RdcGroupSettingsPtr group_settings_;
  RdcCacheManagerPtr cache_mgr_;
  RdcMetricFetcherPtr metric_fetcher_;
  RdcModuleMgrPtr rdc_module_mgr_;
  RdcNotificationPtr rdc_notif_;
  RdcWatchTablePtr watch_table_;
  std::shared_ptr<RdcMetricsUpdaterImpl> metrics_updater_;
  std::shared_ptr<RdcPolicyImpl> policy_;
  std::shared_ptr<RdcTopologyLinkImpl> topologylink_;
  std::shared_ptr<RdcConfigSettingsImpl> config_handler_;
  std::mutex updater_mutex_;  // rdc_field_update_all() runs one update at a time
  std::future<void> updater_;
};

}  // namespace rdc
}  // namespace amd

extern "C" {
amd::rdc::RdcHandler* make_handler(rdc_operation_mode_t op_mode);
}

#endif  // INCLUDE_RDC_LIB_IMPL_RDCEMBEDDEDHANDLER_H_
