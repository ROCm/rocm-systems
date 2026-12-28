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

#include "rdc_lib/impl/RdcPolicyImpl.h"

#include <sys/time.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <map>
#include <sstream>
#include <unordered_map>

#include "common/rdc_utils.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

// How often the policy thread checks the conditions.
static constexpr auto kPolicyCheckPeriod = std::chrono::milliseconds(500);
// amdsmi.h asks the caller of amdsmi_reset_gpu() to wait a few seconds before it calls AMD SMI
// again.
static constexpr auto kResetSettle = std::chrono::seconds(5);

// The field each condition type reads, by rdc_policy_condition_type_t.
static constexpr rdc_field_t kConditionFields[] = {RDC_FI_GPU_PAGE_RETRIED, RDC_FI_GPU_TEMP,
                                                   RDC_FI_POWER_USAGE};
static_assert(sizeof(kConditionFields) / sizeof(kConditionFields[0]) == RDC_POLICY_COND_MAX,
              "one field per policy condition type");

// rdc_policy_set() keeps at most one policy per condition type, so a group's
// policies fit in rdc_policy_get()'s output.
static_assert(RDC_POLICY_COND_MAX <= RDC_MAX_POLICY_SETTINGS, "rdc_policy_get() output too small");

RdcPolicyImpl::RdcPolicyImpl(const RdcGroupSettingsPtr& group_settings,
                             const RdcMetricFetcherPtr& metric_fetcher)
    : RdcPolicyImpl(group_settings, metric_fetcher, kPolicyCheckPeriod, kResetSettle) {}

RdcPolicyImpl::RdcPolicyImpl(const RdcGroupSettingsPtr& group_settings,
                             const RdcMetricFetcherPtr& metric_fetcher,
                             std::chrono::milliseconds check_period,
                             std::chrono::milliseconds reset_settle)
    : group_settings_(group_settings),
      metric_fetcher_(metric_fetcher),
      reset_settle_(reset_settle),
      stop_(false) {
  thread_ = std::thread([this, check_period]() {
    std::unique_lock<std::mutex> lock(policy_mutex_);
    while (!stop_cv_.wait_for(lock, check_period, [this] { return stop_; })) {
      lock.unlock();
      rdc_policy_check_condition();
      lock.lock();
    }
  });
}

RdcPolicyImpl::~RdcPolicyImpl() {
  {
    std::lock_guard<std::mutex> guard(policy_mutex_);
    stop_ = true;
  }
  stop_cv_.notify_all();
  thread_.join();
}

// Waits `period`, or less if RDC stops meanwhile: true if it stops.
bool RdcPolicyImpl::stopped_within(std::chrono::milliseconds period) {
  std::unique_lock<std::mutex> lock(policy_mutex_);
  return stop_cv_.wait_for(lock, period, [this] { return stop_; });
}

// The integer a caller put in an enum: a value the enum does not define, such as a negative
// one, is undefined behavior once loaded as the enum, so this copies its bytes.
template <typename Enum>
static int32_t enum_value(const Enum& value) {
  static_assert(sizeof(Enum) == sizeof(int32_t), "a 32-bit enum");
  int32_t v;
  std::memcpy(&v, &value, sizeof(v));
  return v;
}

rdc_status_t RdcPolicyImpl::rdc_policy_set(rdc_gpu_group_t group_id, rdc_policy_t policy) {
  rdc_status_t status = RDC_ST_NOT_SUPPORTED;
  std::lock_guard<std::mutex> guard(policy_mutex_);

  // parameters check: unsigned, so that a negative value fails too
  if (static_cast<uint32_t>(enum_value(policy.condition.type)) > RDC_POLICY_COND_LAST) {
    status = RDC_ST_BAD_PARAMETER;
    return status;
  }

  if (static_cast<uint32_t>(enum_value(policy.action)) > RDC_POLICY_ACTION_GPU_RESET) {
    status = RDC_ST_BAD_PARAMETER;
    return status;
  }

  rdc_group_info_t group_info;
  status = group_settings_->rdc_group_gpu_get_info(group_id, &group_info);
  if (status != RDC_ST_OK) {
    return status;
  }

  // check if support RDC_POLICY_COND_MAX_PAGE_RETRIED
  if (RDC_POLICY_COND_MAX_PAGE_RETRIED == policy.condition.type) {
    uint32_t gpu_index;
    rdc_field_value value;

    for (unsigned int i = 0; i < group_info.count; i++) {
      gpu_index = group_info.entity_ids[i];

      status = metric_fetcher_->fetch_smi_field(gpu_index, RDC_FI_GPU_PAGE_RETRIED, &value);
      if (status == RDC_ST_SMI_ERROR) return RDC_ST_NOT_SUPPORTED;
    }
  }

  auto it = settings_.find(group_id);
  if (it != settings_.end()) {
    std::vector<rdc_policy_t>& policies = it->second;

    bool exist = false;
    for (auto& itpolicy : policies) {
      // if exist, overwrite the value and action
      if (itpolicy.condition.type == policy.condition.type) {
        itpolicy.condition.value = policy.condition.value;
        itpolicy.action = policy.action;
        exist = true;
      }
    }
    if (!exist) {
      policies.push_back(policy);
    }

    status = RDC_ST_OK;
  } else {
    std::vector<rdc_policy_t> policies;
    policies.push_back(policy);

    settings_.insert(std::make_pair(group_id, policies));
    status = RDC_ST_OK;
  }

  rearm_reset(group_id, policy.condition.type);
  return status;
}

rdc_status_t RdcPolicyImpl::rdc_policy_get(rdc_gpu_group_t group_id, uint32_t* count,
                                           rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS]) {
  rdc_status_t status = RDC_ST_NOT_SUPPORTED;

  std::lock_guard<std::mutex> guard(policy_mutex_);

  auto it = settings_.find(group_id);
  if (it != settings_.end()) {
    std::vector<rdc_policy_t>& policies_ref = it->second;
    uint32_t i = 0;
    for (auto itpolicy : policies_ref) {
      // if exist
      policies[i].condition.type = itpolicy.condition.type;
      policies[i].condition.value = itpolicy.condition.value;
      policies[i].action = itpolicy.action;
      ++i;
    }
    *count = i;

    status = RDC_ST_OK;
  } else {
    status = RDC_ST_NOT_FOUND;
  }

  return status;
}

rdc_status_t RdcPolicyImpl::rdc_policy_delete(rdc_gpu_group_t group_id,
                                              rdc_policy_condition_type_t condition_type) {
  if (static_cast<uint32_t>(enum_value(condition_type)) > RDC_POLICY_COND_LAST) {
    return RDC_ST_BAD_PARAMETER;
  }
  rdc_status_t status = RDC_ST_NOT_FOUND;

  std::lock_guard<std::mutex> guard(policy_mutex_);

  auto it = settings_.find(group_id);
  if (it != settings_.end()) {
    std::vector<rdc_policy_t>& policies_ref = it->second;

    auto itpolicy = policies_ref.begin();
    while (itpolicy != policies_ref.end()) {
      if (itpolicy->condition.type == condition_type) {
        status = RDC_ST_OK;
        itpolicy = policies_ref.erase(itpolicy);
      } else {
        ++itpolicy;
      }
    }
    rearm_reset(group_id, condition_type);
    if (policies_ref.empty()) {
      settings_.erase(it);
    }
  } else {
    status = RDC_ST_NOT_FOUND;
  }

  return status;
}

rdc_status_t RdcPolicyImpl::rdc_policy_register(rdc_gpu_group_t group_id,
                                                rdc_policy_register_callback callback)

{
  std::lock_guard<std::mutex> guard(policy_mutex_);

  // A missing group returns RDC_ST_GROUP_NOT_FOUND.
  rdc_group_info_t group_info;
  rdc_status_t status = group_settings_->rdc_group_gpu_get_info(group_id, &group_info);
  if (status != RDC_ST_OK) {
    return status;
  }

  auto run = callbacks_.find(group_id);
  if (run != callbacks_.end()) {
    run->second = callback;
    status = RDC_ST_OK;
  } else {
    callbacks_.insert(std::make_pair(group_id, callback));
    status = RDC_ST_OK;
  }
  return status;
}

rdc_status_t RdcPolicyImpl::rdc_policy_unregister(rdc_gpu_group_t group_id) {
  rdc_status_t status = RDC_ST_OK;

  std::lock_guard<std::mutex> guard(policy_mutex_);

  callbacks_.erase(group_id);
  return status;
}

// Records that a reset ended the violation, unless its GPU_RESET policy is gone: deleted, or
// its group forgotten, since the check copied the policies. True if it was not recorded
// yet. The caller holds policy_mutex_.
bool RdcPolicyImpl::latch(const ResetKey& key) {
  const auto it = settings_.find(std::get<0>(key));
  if (it == settings_.end()) {
    return false;
  }
  for (const auto& policy : it->second) {
    if (policy.condition.type == std::get<2>(key) && policy.action == RDC_POLICY_ACTION_GPU_RESET) {
      return reset_.insert(key).second;
    }
  }
  return false;
}

// Whether a read of `value` meets the condition of the group's policy as it is now. The caller
// holds policy_mutex_.
bool RdcPolicyImpl::over_limit(const ResetKey& key, int64_t value) const {
  const auto it = settings_.find(std::get<0>(key));
  if (it == settings_.end()) {
    return false;
  }
  for (const auto& policy : it->second) {
    if (policy.condition.type == std::get<2>(key)) {
      return value > policy.condition.value;
    }
  }
  return false;
}

// Lets a GPU_RESET policy reset the group's GPUs again for the condition type. The
// caller holds policy_mutex_.
void RdcPolicyImpl::rearm_reset(rdc_gpu_group_t group_id, rdc_policy_condition_type_t type) {
  for (auto it = reset_.begin(); it != reset_.end();) {
    if (std::get<0>(*it) == group_id && std::get<2>(*it) == type) {
      it = reset_.erase(it);
    } else {
      ++it;
    }
  }
}

// Drops what RDC keeps for a destroyed group: its policies, its callback and the GPUs
// it reset. Group IDs are not reused.
void RdcPolicyImpl::forget_group(rdc_gpu_group_t group_id) {
  std::lock_guard<std::mutex> guard(policy_mutex_);
  settings_.erase(group_id);
  callbacks_.erase(group_id);
  for (auto it = reset_.begin(); it != reset_.end();) {
    if (std::get<0>(*it) == group_id) {
      it = reset_.erase(it);
    } else {
      ++it;
    }
  }
}

// True if the GPU is on UALink: amd-smi finds its UALink sysfs directory, which it answers
// NOT_SUPPORTED without. UALink GPUs share a KFD hive ID, so amd-smi reports them as linked
// by XGMI, but each resets alone (amdsmi_reset_gpu() in amdsmi.h), and amd-smi reset
// --gpureset resets each of them.
static bool on_ualink(amdsmi_processor_handle handle) {
  amdsmi_fabric_info_t info = {};
  const amdsmi_status_t status = amdsmi_get_gpu_fabric_info(handle, &info);
  return status == AMDSMI_STATUS_SUCCESS || status == AMDSMI_STATUS_NO_DATA;
}

// True if a reset of the GPU `reset` also resets the GPU `handle`: the same GPU, another
// partition of it, or a GPU of the same XGMI hive, which amd-smi reports as linked by XGMI
// or, for the same GPU, as INTERNAL.
// A link that amd-smi cannot read counts as none: each of the two GPUs is reset then.
// A GPU on UALink resets alone. The partitions of such a GPU are then each taken to reset
// alone too: at worst, a partition still over its limit after the reset is reset once more.
static bool resets_with(amdsmi_processor_handle reset, amdsmi_processor_handle handle) {
  if (reset == handle) {
    return true;
  }
  if (on_ualink(reset) || on_ualink(handle)) {
    return false;
  }
  uint64_t hops = 0;
  amdsmi_link_type_t type = AMDSMI_LINK_TYPE_UNKNOWN;
  return amdsmi_topo_get_link_type(reset, handle, &hops, &type) == AMDSMI_STATUS_SUCCESS &&
         (type == AMDSMI_LINK_TYPE_XGMI || type == AMDSMI_LINK_TYPE_INTERNAL);
}

// The violations of the GPU_RESET policies in settings whose GPU a reset of `reset` resets.
static std::vector<RdcPolicyImpl::ResetKey> ended_by_reset(
    RdcGroupSettings& groups, amdsmi_processor_handle reset,
    const std::map<rdc_gpu_group_t, std::vector<rdc_policy_t> >& settings) {
  std::vector<RdcPolicyImpl::ResetKey> ended;
  for (const auto& entry : settings) {
    rdc_group_info_t group_info;
    if (groups.rdc_group_gpu_get_info(entry.first, &group_info) != RDC_ST_OK) {
      continue;
    }
    for (unsigned int i = 0; i < group_info.count; i++) {
      amdsmi_processor_handle handle = {};
      if (get_processor_handle_from_id(group_info.entity_ids[i], &handle) !=
              AMDSMI_STATUS_SUCCESS ||
          !resets_with(reset, handle)) {
        continue;
      }
      for (const auto& policy : entry.second) {
        if (policy.action == RDC_POLICY_ACTION_GPU_RESET) {
          ended.emplace_back(entry.first, group_info.entity_ids[i], policy.condition.type);
        }
      }
    }
  }
  return ended;
}

void RdcPolicyImpl::rdc_policy_check_condition() {
  // Check a copy: the amd-smi reads, the resets and the callbacks run without the lock.
  std::map<rdc_gpu_group_t, std::vector<rdc_policy_t> > settings;
  std::map<rdc_gpu_group_t, rdc_policy_register_callback> callbacks;
  {
    std::lock_guard<std::mutex> guard(policy_mutex_);
    settings = settings_;
    callbacks = callbacks_;
  }
  // A group with a callback but no policy: drop the callback once the group is destroyed.
  for (const auto& entry : callbacks) {
    rdc_group_info_t group_info;
    if (settings.count(entry.first) == 0 &&
        group_settings_->rdc_group_gpu_get_info(entry.first, &group_info) ==
            RDC_ST_GROUP_NOT_FOUND) {
      forget_group(entry.first);
    }
  }
  for (const auto& entry : settings) {
    rdc_gpu_group_t group_id = entry.first;
    auto cb = callbacks.find(group_id);
    rdc_policy_register_callback callback = (cb != callbacks.end()) ? cb->second : nullptr;
    rdc_group_info_t group_info;
    rdc_status_t group_status = group_settings_->rdc_group_gpu_get_info(group_id, &group_info);
    if (group_status == RDC_ST_GROUP_NOT_FOUND) {
      forget_group(group_id);
      continue;
    }
    if (group_status != RDC_ST_OK) {
      continue;
    }
    bool group_gone = false;
    for (const auto& policy : entry.second) {
      for (unsigned int i = 0; i < group_info.count; i++) {
        uint32_t gpu_index = group_info.entity_ids[i];
        rdc_field_value value;
        rdc_status_t status = metric_fetcher_->fetch_smi_field(
            gpu_index, kConditionFields[policy.condition.type], &value);
        // A failed read, as while a GPU recovers from a reset, changes nothing.
        if (status != RDC_ST_OK) {
          continue;
        }
        const auto key = std::make_tuple(group_id, gpu_index, policy.condition.type);
        if (value.value.l_int <= policy.condition.value) {
          // The condition is no longer met: the next violation may reset the GPU again. Judged by
          // the policy as it is now: one replaced during this check, and ended by its reset, stays
          // ended while the GPU meets its condition. A read over a limit lowered during this check
          // is taken as a violation only at the next check, which reads the new limit.
          std::lock_guard<std::mutex> guard(policy_mutex_);
          if (!over_limit(key, value.value.l_int)) {
            reset_.erase(key);
          }
          continue;
        }
        // Reset a GPU once per violation, not at every check while the condition is met.
        bool reset = false;
        if (RDC_POLICY_ACTION_GPU_RESET == policy.action) {
          // The group can be destroyed during the check, as while the reset of another of its
          // GPUs blocks: its GPUs are not reset then.
          rdc_group_info_t still;
          if (group_settings_->rdc_group_gpu_get_info(group_id, &still) == RDC_ST_GROUP_NOT_FOUND) {
            forget_group(group_id);
            group_gone = true;
            break;
          }
          // Judged also by the policy as it is now, as above: a read that is not over the limit of
          // a policy relaxed during this check does not reset the GPU.
          std::lock_guard<std::mutex> guard(policy_mutex_);
          reset = over_limit(key, value.value.l_int) && latch(key);
        }
        // callback if needed
        if (callback) {
          rdc_policy_callback_response_t response = {
              1, policy.condition, group_id, value.value.l_int, gpu_index, reset};
          callback(&response);
        }
        if (!reset) {
          continue;
        }
        amdsmi_processor_handle processor_handle = {};
        amdsmi_status_t err = get_processor_handle_from_id(gpu_index, &processor_handle);
        if (err != AMDSMI_STATUS_SUCCESS) {
          RDC_LOG(RDC_ERROR, "Policy: cannot reset GPU " << gpu_index << ": no AMD SMI handle, "
                                                         << "error " << err);
          continue;
        }
        // The reset ends the violations of every GPU it resets, also of other groups and
        // conditions: else a GPU of the hive that reads over the limit after the reset, or
        // whose reads fail until it recovers, would reset the hive again. Found before the
        // reset, while the GPUs answer, from the policies as they are now: also a policy set
        // during this check. A policy set after this copy, as during the reset, is not ended
        // by it.
        std::map<rdc_gpu_group_t, std::vector<rdc_policy_t> > current;
        {
          std::lock_guard<std::mutex> guard(policy_mutex_);
          current = settings_;
        }
        const auto ended = ended_by_reset(*group_settings_, processor_handle, current);
        {
          std::lock_guard<std::mutex> guard(policy_mutex_);
          for (const auto& other : ended) {
            latch(other);
          }
        }
        RDC_LOG(RDC_INFO, "Policy: resetting GPU " << gpu_index << " of group " << group_id);
        err = amdsmi_reset_gpu(processor_handle);
        if (err != AMDSMI_STATUS_SUCCESS) {
          RDC_LOG(RDC_ERROR, "Policy: the reset of GPU " << gpu_index << " failed, error " << err
                                                         << ". RDC resets it again only after"
                                                         << " the condition clears.");
        } else {
          RDC_LOG(RDC_INFO, "Policy: reset GPU " << gpu_index << " of group " << group_id);
        }
        if (stopped_within(reset_settle_)) {
          return;
        }
      }
      if (group_gone) {
        break;
      }
    }
  }
}

}  // namespace rdc
}  // namespace amd
