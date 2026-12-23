/*
Copyright (c) 2024 - present Advanced Micro Devices, Inc. All rights reserved.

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
#ifndef INCLUDE_RDC_LIB_IMPL_RDCPOLICYIMPL_H_
#define INCLUDE_RDC_LIB_IMPL_RDCPOLICYIMPL_H_

#include <chrono>              // NOLINT
#include <condition_variable>  // NOLINT
#include <future>
#include <map>
#include <memory>
#include <mutex>  // NOLINT
#include <set>
#include <string>
#include <thread>  // NOLINT
#include <tuple>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcGroupSettings.h"
#include "rdc_lib/RdcMetricFetcher.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

class RdcPolicyImpl {
 public:
  RdcPolicyImpl(const RdcGroupSettingsPtr& group_settings,
                const RdcMetricFetcherPtr& metric_fetcher);
  // Checks the conditions every check_period instead of every 500 ms, and waits reset_settle
  // instead of 5 s after a reset.
  RdcPolicyImpl(const RdcGroupSettingsPtr& group_settings,
                const RdcMetricFetcherPtr& metric_fetcher, std::chrono::milliseconds check_period,
                std::chrono::milliseconds reset_settle);
  ~RdcPolicyImpl();

  rdc_status_t rdc_policy_set(rdc_gpu_group_t group_id, rdc_policy_t policy);

  rdc_status_t rdc_policy_get(rdc_gpu_group_t group_id, uint32_t* count,
                              rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS]);

  rdc_status_t rdc_policy_delete(rdc_gpu_group_t group_id,
                                 rdc_policy_condition_type_t condition_type);

  rdc_status_t rdc_policy_register(rdc_gpu_group_t group_id, rdc_policy_register_callback callback);

  rdc_status_t rdc_policy_unregister(rdc_gpu_group_t group_id);

  // A violation of a GPU_RESET policy: group, GPU index and condition type.
  using ResetKey = std::tuple<rdc_gpu_group_t, uint32_t, rdc_policy_condition_type_t>;

 private:
  RdcGroupSettingsPtr group_settings_;
  RdcMetricFetcherPtr metric_fetcher_;
  const std::chrono::milliseconds reset_settle_;
  std::mutex policy_mutex_;  // guards settings_, callbacks_, reset_ and stop_
  std::condition_variable stop_cv_;
  bool stop_;
  std::thread thread_;

  std::map<rdc_gpu_group_t, std::vector<rdc_policy_t> > settings_;
  std::map<rdc_gpu_group_t, rdc_policy_register_callback> callbacks_;
  // The violations that a reset ended: the one that reset the GPU, and those of every GPU
  // that the reset reset with it. Such a violation resets its GPU again only after a read
  // shows the condition is no longer met, or after the policy is set again.
  std::set<ResetKey> reset_;

  void rdc_policy_check_condition();
  bool stopped_within(std::chrono::milliseconds period);
  bool latch(const ResetKey& key);
  bool over_limit(const ResetKey& key, int64_t value) const;
  void rearm_reset(rdc_gpu_group_t group_id, rdc_policy_condition_type_t type);
  void forget_group(rdc_gpu_group_t group_id);
};

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_IMPL_RDCPOLICYIMPL_H_
