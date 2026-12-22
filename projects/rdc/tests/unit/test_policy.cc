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

// The policy check on four fake GPUs: a GPU_RESET policy resets a GPU, and its XGMI
// hive, once per violation, and RDC forgets the policies of a group once they are
// deleted or the group is destroyed.
//
// librdc cannot be loaded without a GPU (it initializes amd-smi when loaded), so
// this binary builds RdcPolicyImpl.cc itself. The GPU groups, the field reads,
// the amd-smi calls that file makes and get_processor_handle_from_id() are the
// fakes below; librdc_bootstrap provides the logger. The policy thread checks
// every 5 ms.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcGroupSettings.h"
#include "rdc_lib/RdcMetricFetcher.h"
#include "rdc_lib/impl/RdcPolicyImpl.h"
#include "rdc_lib/impl/SmiUtils.h"

namespace {

constexpr uint32_t kGpus = 4;
constexpr auto kCheckPeriod = std::chrono::milliseconds(5);
constexpr int64_t kHot = 90000;    // millidegrees: above the threshold below
constexpr int64_t kCool = 30000;   // millidegrees: at or below it
constexpr int64_t kLimit = 60000;  // the THERMAL threshold of the policies

std::mutex g_mutex;
std::map<uint32_t, int64_t> g_temp;   // each GPU's temperature
std::map<uint32_t, int64_t> g_power;  // each GPU's power usage
bool g_reset_fails = false;           // amdsmi_reset_gpu() fails
std::set<uint32_t> g_failing;         // GPUs whose temperature read fails
std::map<uint32_t, int> g_reads;      // temperature reads per GPU
std::map<uint32_t, int> g_resets;     // amdsmi_reset_gpu() calls per GPU
std::map<uint32_t, int> g_hive;       // each GPU's XGMI hive; no entry: no hive
std::map<uint32_t, int> g_board;      // the GPU each partition is on: amd-smi says INTERNAL
bool g_topo_fails = false;            // amdsmi_topo_get_link_type() fails
bool g_hive_recovers = false;         // a reset fails the reads of the hive's other GPUs
std::chrono::steady_clock::time_point g_reset_at;  // the last amdsmi_reset_gpu() call
std::map<uint32_t, std::chrono::steady_clock::time_point> g_first_reset_at;  // per GPU
// Runs before each temperature read, on the policy thread, until it returns true.
std::function<bool(uint32_t)> g_on_read;
// What amdsmi_get_gpu_fabric_info() returns for a GPU on UALink. No entry: NOT_SUPPORTED, as
// for a GPU without a UALink sysfs directory.
std::map<uint32_t, amdsmi_status_t> g_ualink;

amdsmi_processor_handle handle_of(uint32_t gpu) {
  return reinterpret_cast<amdsmi_processor_handle>(static_cast<uintptr_t>(0x1000 + gpu));
}

uint32_t gpu_of(amdsmi_processor_handle handle) {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(handle) - 0x1000);
}

class FakeFetcher : public amd::rdc::RdcMetricFetcher {
 public:
  rdc_status_t acquire_smi_handle(RdcFieldKey) override { return RDC_ST_OK; }
  rdc_status_t delete_smi_handle(RdcFieldKey) override { return RDC_ST_OK; }
  rdc_status_t fetch_smi_field(uint32_t gpu, rdc_field_t field, rdc_field_value* value) override {
    std::function<bool(uint32_t)> hook;
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      hook = g_on_read;
    }
    if (hook && hook(gpu)) {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_on_read = nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (gpu >= kGpus) {
      return RDC_ST_NOT_SUPPORTED;
    }
    if (field == RDC_FI_POWER_USAGE) {
      value->field_id = field;
      value->status = RDC_ST_OK;
      value->type = INTEGER;
      value->value.l_int = g_power[gpu];
      return RDC_ST_OK;
    }
    if (field != RDC_FI_GPU_TEMP) {
      return RDC_ST_NOT_SUPPORTED;
    }
    ++g_reads[gpu];
    if (g_failing.count(gpu) != 0) {
      return RDC_ST_SMI_ERROR;
    }
    value->field_id = field;
    value->status = RDC_ST_OK;
    value->type = INTEGER;
    value->value.l_int = g_temp[gpu];
    return RDC_ST_OK;
  }
  rdc_status_t bulk_fetch_smi_fields(rdc_gpu_field_t*, uint32_t,
                                     std::vector<rdc_gpu_field_value_t>&) override {
    return RDC_ST_NOT_SUPPORTED;
  }
};

// Groups 1 to 5: {0}, {1}, {0, 1, 2, 3}, {2, 3} and {} (no GPU).
class FakeGroups : public amd::rdc::RdcGroupSettings {
 public:
  int info_calls(rdc_gpu_group_t group) {
    std::lock_guard<std::mutex> lock(mutex_);
    return info_calls_[group];
  }
  rdc_status_t rdc_group_gpu_get_info(rdc_gpu_group_t group, rdc_group_info_t* info) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++info_calls_[group];
    const auto it = gpus_.find(group);
    if (it == gpus_.end()) {
      return RDC_ST_GROUP_NOT_FOUND;
    }
    std::snprintf(info->group_name, sizeof(info->group_name), "group%u", group);
    info->count = static_cast<uint32_t>(it->second.size());
    for (uint32_t i = 0; i < info->count; ++i) {
      info->entity_ids[i] = it->second[i];
    }
    return RDC_ST_OK;
  }
  rdc_status_t rdc_group_gpu_destroy(rdc_gpu_group_t group) override {
    std::lock_guard<std::mutex> lock(mutex_);
    return gpus_.erase(group) == 1 ? RDC_ST_OK : RDC_ST_GROUP_NOT_FOUND;
  }
  rdc_status_t rdc_group_gpu_create(const char*, rdc_gpu_group_t*) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_group_gpu_add(rdc_gpu_group_t, uint32_t) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_group_get_all_ids(rdc_gpu_group_t[], uint32_t*) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_group_field_create(uint32_t, rdc_field_t*, const char*,
                                      rdc_field_grp_t*) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_group_field_add_field(rdc_field_grp_t, rdc_field_t) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_group_field_destroy(rdc_field_grp_t) override { return RDC_ST_NOT_SUPPORTED; }
  rdc_status_t rdc_group_field_get_info(rdc_field_grp_t, rdc_field_group_info_t*) override {
    return RDC_ST_NOT_SUPPORTED;
  }
  rdc_status_t rdc_group_field_get_all_ids(rdc_field_grp_t[], uint32_t*) override {
    return RDC_ST_NOT_SUPPORTED;
  }

 private:
  std::mutex mutex_;
  std::map<rdc_gpu_group_t, std::vector<uint32_t>> gpus_ = {
      {1, {0}}, {2, {1}}, {3, {0, 1, 2, 3}}, {4, {2, 3}}, {5, {}}};
  std::map<rdc_gpu_group_t, int> info_calls_;
};

constexpr rdc_gpu_group_t kGpu0 = 1, kGpu1 = 2, kAll = 3, kLastTwo = 4, kEmpty = 5;

rdc_policy_t thermal(rdc_policy_action_t action) {
  rdc_policy_t policy = {};
  policy.condition.type = RDC_POLICY_COND_THERMAL;
  policy.condition.value = kLimit;
  policy.action = action;
  return policy;
}

rdc_policy_t power(rdc_policy_action_t action) {
  rdc_policy_t policy = thermal(action);
  policy.condition.type = RDC_POLICY_COND_POWER;
  return policy;
}

int resets(uint32_t gpu) {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_resets[gpu];
}

int total_resets() {
  std::lock_guard<std::mutex> lock(g_mutex);
  int n = 0;
  for (const auto& r : g_resets) n += r.second;
  return n;
}

void set_temp(uint32_t gpu, int64_t millidegrees) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_temp[gpu] = millidegrees;
}

void set_failing(uint32_t gpu, bool failing) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (failing) {
    g_failing.insert(gpu);
  } else {
    g_failing.erase(gpu);
  }
}

// Waits until the policy thread has looked the group up `checks` more times.
void wait_lookups(FakeGroups& groups, rdc_gpu_group_t group, int checks) {
  const int start = groups.info_calls(group);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (groups.info_calls(group) < start + checks) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "the policy thread stopped looking group " << group << " up";
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Waits until the policy thread has read the GPU's temperature `checks` more times, so
// that many checks of the GPU ran since the call (the last one may still be finishing).
void wait_checks(uint32_t gpu, int checks) {
  int start;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    start = g_reads[gpu];
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      if (g_reads[gpu] >= start + checks) return;
    }
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "the policy thread stopped reading GPU " << gpu;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// The callbacks of the last policy registered with on_violation().
std::mutex g_callback_mutex;
std::vector<rdc_policy_callback_response_t> g_callbacks;

int on_violation(rdc_policy_callback_response_t* response) {
  std::lock_guard<std::mutex> lock(g_callback_mutex);
  g_callbacks.push_back(*response);
  return 0;
}

class Policy : public ::testing::Test {
 protected:
  void SetUp() override {
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_temp.clear();
      g_power.clear();
      g_reset_fails = false;
      g_failing.clear();
      g_reads.clear();
      g_resets.clear();
      g_hive.clear();
      g_board.clear();
      g_topo_fails = false;
      g_ualink.clear();
      g_hive_recovers = false;
      g_reset_at = {};
      g_first_reset_at.clear();
      g_on_read = nullptr;
      for (uint32_t gpu = 0; gpu < kGpus; ++gpu) g_temp[gpu] = kCool;
    }
    {
      std::lock_guard<std::mutex> lock(g_callback_mutex);
      g_callbacks.clear();
    }
    groups_ = std::make_shared<FakeGroups>();
    start(std::chrono::milliseconds(0));
  }
  // Replaces the policies with ones that wait `settle` after a reset.
  void start(std::chrono::milliseconds settle) {
    policy_.reset();
    policy_ = std::make_unique<amd::rdc::RdcPolicyImpl>(groups_, std::make_shared<FakeFetcher>(),
                                                        kCheckPeriod, settle);
  }
  void TearDown() override {
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_on_read = nullptr;  // it can refer to a test that has returned
    }
    policy_.reset();
  }

  std::shared_ptr<FakeGroups> groups_;
  std::unique_ptr<amd::rdc::RdcPolicyImpl> policy_;
};

}  // namespace

// The amd-smi calls RdcPolicyImpl.cc makes.
extern "C" {
amdsmi_status_t amdsmi_reset_gpu(amdsmi_processor_handle handle) {
  std::lock_guard<std::mutex> lock(g_mutex);
  const uint32_t gpu = gpu_of(handle);
  ++g_resets[gpu];
  g_reset_at = std::chrono::steady_clock::now();
  g_first_reset_at.emplace(gpu, g_reset_at);
  if (g_reset_fails) {
    return AMDSMI_STATUS_UNKNOWN_ERROR;
  }
  if (g_hive_recovers && g_hive.count(gpu) != 0) {
    for (const auto& other : g_hive) {
      if (other.first != gpu && other.second == g_hive[gpu]) g_failing.insert(other.first);
    }
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_topo_get_link_type(amdsmi_processor_handle src, amdsmi_processor_handle dst,
                                          uint64_t* hops, amdsmi_link_type_t* type) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_topo_fails) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  const uint32_t a = gpu_of(src), b = gpu_of(dst);
  if (a == b || (g_board.count(a) != 0 && g_board.count(b) != 0 && g_board[a] == g_board[b])) {
    *hops = 0;
    *type = AMDSMI_LINK_TYPE_INTERNAL;
  } else if (g_hive.count(a) != 0 && g_hive.count(b) != 0 && g_hive[a] == g_hive[b]) {
    *hops = 1;
    *type = AMDSMI_LINK_TYPE_XGMI;
  } else {
    *hops = 2;
    *type = AMDSMI_LINK_TYPE_PCIE;
  }
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_fabric_info(amdsmi_processor_handle handle,
                                           amdsmi_fabric_info_t* info) {
  std::lock_guard<std::mutex> lock(g_mutex);
  *info = {};
  const auto it = g_ualink.find(gpu_of(handle));
  return it == g_ualink.end() ? AMDSMI_STATUS_NOT_SUPPORTED : it->second;
}
}

namespace amd {
namespace rdc {
amdsmi_status_t get_processor_handle_from_id(uint32_t gpu_id,
                                             amdsmi_processor_handle* processor_handle) {
  if (gpu_id >= kGpus || processor_handle == nullptr) {
    return AMDSMI_STATUS_NOT_FOUND;
  }
  *processor_handle = handle_of(gpu_id);
  return AMDSMI_STATUS_SUCCESS;
}
}  // namespace rdc
}  // namespace amd

// One violation resets the GPU once, however many checks see it. RDC reset the GPU
// at every check, twice a second, which wedged a hive of MI300A GPUs.
TEST_F(Policy, ResetsAGpuOncePerViolation) {
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 1);
}

// The GPU is reset again for a new violation once a check saw the condition clear.
TEST_F(Policy, ResetsAgainAfterTheConditionClears) {
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 5);
  ASSERT_EQ(resets(0), 1);
  set_temp(0, kLimit);  // at the threshold: not a violation
  wait_checks(0, 5);
  EXPECT_EQ(resets(0), 1);
  set_temp(0, kHot);
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 2);
}

// A read that fails, as while a GPU recovers from its reset, does not end the violation.
TEST_F(Policy, AFailedReadDoesNotEndTheViolation) {
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 5);
  ASSERT_EQ(resets(0), 1);
  set_failing(0, true);
  wait_checks(0, 5);
  set_failing(0, false);
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 1);
}

// Setting the policy again starts over: the next check resets the GPU again.
TEST_F(Policy, SettingThePolicyAgainResetsAgain) {
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 5);
  ASSERT_EQ(resets(0), 1);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 2);
}

// The callback says which check reset the GPU: the first of the violation only.
TEST_F(Policy, TheCallbackReportsTheResetOnce) {
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_register(kGpu0, on_violation), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 20);
  ASSERT_EQ(policy_->rdc_policy_unregister(kGpu0), RDC_ST_OK);
  std::lock_guard<std::mutex> lock(g_callback_mutex);
  int triggered = 0;
  for (const auto& r : g_callbacks) triggered += r.reset_triggered ? 1 : 0;
  EXPECT_GE(g_callbacks.size(), 10u) << "a callback at every check of the violation";
  EXPECT_EQ(triggered, 1);
  EXPECT_TRUE(g_callbacks.front().reset_triggered);
}

// A policy without the reset action never resets, and calls back at every check.
TEST_F(Policy, NoActionNeverResets) {
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_register(kGpu0, on_violation), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  wait_checks(0, 20);
  ASSERT_EQ(policy_->rdc_policy_unregister(kGpu0), RDC_ST_OK);
  EXPECT_EQ(resets(0), 0);
  std::lock_guard<std::mutex> lock(g_callback_mutex);
  EXPECT_GE(g_callbacks.size(), 10u);
  for (const auto& r : g_callbacks) EXPECT_FALSE(r.reset_triggered);
}

// A reset of one GPU of an XGMI hive resets the others, so a check that finds every GPU
// of a hive over the limit resets the hive once.
TEST_F(Policy, ResetsAnXgmiHiveOnce) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (uint32_t gpu = 0; gpu < kGpus; ++gpu) {
      g_hive[gpu] = 7;
      g_temp[gpu] = kHot;
    }
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(3, 20);
  EXPECT_EQ(total_resets(), 1);
}

// amd-smi reports INTERNAL for the same GPU (it reports XGMI between the partitions of an
// MI300A). A GPU linked as INTERNAL is reset with it too: two hot partitions that the fake
// links as INTERNAL reset the GPU once.
TEST_F(Policy, ResetsTheInternallyLinkedPartitionsOfAGpuOnce) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_board[0] = 5;
    g_board[1] = 5;
    g_temp[0] = kHot;
    g_temp[1] = kHot;
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(1, 20);
  EXPECT_EQ(total_resets(), 1);
}

// The other GPUs of the hive fail their reads while they recover from the reset, then read
// over the limit: the reset ended their violations too, so the hive is still reset once.
TEST_F(Policy, ResetsAnXgmiHiveOnceAlsoWhileItsGpusRecover) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_hive_recovers = true;
    for (uint32_t gpu = 0; gpu < kGpus; ++gpu) {
      g_hive[gpu] = 7;
      g_temp[gpu] = kHot;
    }
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 5);
  ASSERT_EQ(total_resets(), 1);
  for (uint32_t gpu = 1; gpu < kGpus; ++gpu) set_failing(gpu, false);
  wait_checks(3, 20);
  EXPECT_EQ(total_resets(), 1);
}

// UALink GPUs share a KFD hive ID, so amd-smi reports them as linked by XGMI, but each
// resets alone: each is reset once, also one whose UALink files amd-smi cannot read.
TEST_F(Policy, ResetsEachUalinkGpuOfAHiveOnce) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (uint32_t gpu = 0; gpu < kGpus; ++gpu) {
      g_hive[gpu] = 16;
      g_temp[gpu] = kHot;
      g_ualink[gpu] = gpu < 2 ? AMDSMI_STATUS_SUCCESS : AMDSMI_STATUS_NO_DATA;
    }
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(3, 20);
  for (uint32_t gpu = 0; gpu < kGpus; ++gpu) EXPECT_EQ(resets(gpu), 1) << "GPU " << gpu;
}

// A hive where GPUs 0 and 3 are on UALink and GPUs 1 and 2 are not: the reset of GPU 0 resets
// no other GPU, and the reset of GPU 1 or 2 resets the other of the two but not GPU 3.
TEST_F(Policy, AGpuOnUalinkIsNotResetWithTheOthersOfItsHive) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (uint32_t gpu = 0; gpu < kGpus; ++gpu) {
      g_hive[gpu] = 16;
      g_temp[gpu] = kHot;
    }
    g_ualink = {{0, AMDSMI_STATUS_SUCCESS}, {3, AMDSMI_STATUS_SUCCESS}};
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(3, 20);
  EXPECT_EQ(resets(0), 1);
  EXPECT_EQ(resets(1) + resets(2), 1);
  EXPECT_EQ(resets(3), 1);
}

// amd-smi cannot read the links: RDC cannot tell that the GPUs share a hive, and resets each
// once.
TEST_F(Policy, ResetsEachGpuOnceWhenTheLinksCannotBeRead) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_topo_fails = true;
    g_hive = {{0, 1}, {1, 1}};
    g_temp[0] = kHot;
    g_temp[1] = kHot;
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(1, 20);
  EXPECT_EQ(resets(0), 1);
  EXPECT_EQ(resets(1), 1);
  EXPECT_EQ(total_resets(), 2);
}

// A policy deleted while a check reads its GPU over the limit does not reset the GPU.
TEST_F(Policy, APolicyDeletedDuringACheckDoesNotReset) {
  set_temp(0, kHot);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_on_read = [this](uint32_t gpu) {
      if (gpu != 0) return false;
      EXPECT_EQ(policy_->rdc_policy_delete(kGpu0, RDC_POLICY_COND_THERMAL), RDC_ST_OK);
      return true;
    };
  }
  // GPU 1's policy keeps the checks reading.
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(1, 10);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    ASSERT_FALSE(g_on_read) << "no check read GPU 0";
  }
  EXPECT_EQ(resets(0), 0);
}

// GPUs of two hives: one reset per hive. GPUs without a hive: one reset per GPU.
TEST_F(Policy, ResetsEachHiveAndEachGpuWithoutAHiveOnce) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_hive = {{0, 1}, {1, 1}, {2, 2}, {3, 2}};
    for (uint32_t gpu = 0; gpu < kGpus; ++gpu) g_temp[gpu] = kHot;
  }
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(3, 20);
  EXPECT_EQ(resets(0) + resets(1), 1);
  EXPECT_EQ(resets(2) + resets(3), 1);

  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_hive.clear();
  }
  const int before = resets(2) + resets(3);
  ASSERT_EQ(policy_->rdc_policy_set(kLastTwo, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(3, 20);
  EXPECT_EQ(resets(2) + resets(3), before + 2);
}

// Two groups with the same GPU: one reset of the GPU.
TEST_F(Policy, ResetsAGpuOnceForAllItsGroups) {
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  set_temp(0, kHot);
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 1);
}

// A GPU over two limits with the reset action: one reset ends both violations.
TEST_F(Policy, ResetsAGpuOnceForAllItsConditions) {
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, power(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_temp[0] = kHot;
    g_power[0] = kHot;
  }
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 1);
}

// A reset that fails is not repeated for the same violation either.
TEST_F(Policy, AFailedResetIsNotRepeated) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_reset_fails = true;
  }
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 20);
  EXPECT_EQ(resets(0), 1);
}

// Deleting a group's last policy frees the group's entry: rdc_policy_get() then finds no
// policy. RDC kept the entry, with no policy in it, until it exited.
TEST_F(Policy, DeletingTheLastPolicyFreesTheGroup) {
  uint32_t count = 99;
  rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS] = {};
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_get(kGpu1, &count, policies), RDC_ST_OK);
  ASSERT_EQ(count, 1u);
  ASSERT_EQ(policy_->rdc_policy_delete(kGpu1, RDC_POLICY_COND_THERMAL), RDC_ST_OK);
  EXPECT_EQ(policy_->rdc_policy_get(kGpu1, &count, policies), RDC_ST_NOT_FOUND);
  EXPECT_EQ(policy_->rdc_policy_delete(kGpu1, RDC_POLICY_COND_THERMAL), RDC_ST_NOT_FOUND);
}

// Deleting one of two policies keeps the other.
TEST_F(Policy, DeletingOnePolicyKeepsTheOther) {
  uint32_t count = 0;
  rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS] = {};
  rdc_policy_t power = thermal(RDC_POLICY_ACTION_NONE);
  power.condition.type = RDC_POLICY_COND_POWER;
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, power), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_delete(kGpu1, RDC_POLICY_COND_THERMAL), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_get(kGpu1, &count, policies), RDC_ST_OK);
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(policies[0].condition.type, RDC_POLICY_COND_POWER);
}

// The check forgets a destroyed group: its policies, and it stops looking the group up.
// RDC kept checking the group, and kept its policies, until it exited.
TEST_F(Policy, ForgetsADestroyedGroup) {
  uint32_t count = 0;
  rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS] = {};
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kEmpty, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(kGpu1), RDC_ST_OK);
  // kEmpty has no GPU to read, so wait for checks through the lookups of that group.
  wait_lookups(*groups_, kEmpty, 5);
  EXPECT_EQ(policy_->rdc_policy_get(kGpu1, &count, policies), RDC_ST_NOT_FOUND);
  const int lookups = groups_->info_calls(kGpu1);
  wait_lookups(*groups_, kEmpty, 5);
  EXPECT_EQ(groups_->info_calls(kGpu1), lookups) << "the check still looks the group up";
}

// A destroyed group with a callback and no policy is forgotten too: the check looks such a
// group up until it is destroyed, then no longer.
TEST_F(Policy, ForgetsADestroyedGroupWithOnlyACallback) {
  ASSERT_EQ(policy_->rdc_policy_set(kEmpty, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_register(kGpu1, on_violation), RDC_ST_OK);
  wait_lookups(*groups_, kGpu1, 3);
  ASSERT_EQ(groups_->rdc_group_gpu_destroy(kGpu1), RDC_ST_OK);
  wait_lookups(*groups_, kEmpty, 5);
  const int lookups = groups_->info_calls(kGpu1);
  wait_lookups(*groups_, kEmpty, 5);
  EXPECT_EQ(groups_->info_calls(kGpu1), lookups) << "the check still looks the group up";
}

// amdsmi.h asks for a few seconds after a reset before the next AMD SMI call: the next read
// of any GPU comes after the wait.
TEST_F(Policy, WaitsAfterAResetBeforeItReadsAGpu) {
  constexpr auto kSettle = std::chrono::milliseconds(300);
  start(kSettle);
  std::chrono::steady_clock::time_point read_at;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_on_read = [&read_at](uint32_t) {
      std::lock_guard<std::mutex> lock(g_mutex);
      if (g_reset_at == std::chrono::steady_clock::time_point{}) return false;
      read_at = std::chrono::steady_clock::now();
      return true;
    };
  }
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(1, 2);
  std::lock_guard<std::mutex> lock(g_mutex);
  ASSERT_FALSE(g_on_read) << "no read after the reset";
  EXPECT_GE(read_at - g_reset_at, kSettle);
}

// amdsmi.h asks for the wait before any other AMD SMI call: GPUs of different groups that meet
// their conditions at the same time are reset one wait apart.
TEST_F(Policy, ResetsGpusOfDifferentGroupsOneWaitApart) {
  constexpr auto kSettle = std::chrono::milliseconds(300);
  start(kSettle);
  set_temp(0, kHot);
  set_temp(1, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (resets(0) == 0 || resets(1) == 0) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "both GPUs were not reset";
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto first = std::min(g_first_reset_at[0], g_first_reset_at[1]);
  const auto second = std::max(g_first_reset_at[0], g_first_reset_at[1]);
  EXPECT_GE(second - first, kSettle);
}

// RDC stops without waiting out the time after a reset.
TEST_F(Policy, StopsDuringTheWaitAfterAReset) {
  start(std::chrono::minutes(1));
  set_temp(0, kHot);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (resets(0) == 0) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "no reset";
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const auto stop = std::chrono::steady_clock::now();
  policy_.reset();
  EXPECT_LT(std::chrono::steady_clock::now() - stop, std::chrono::seconds(5));
}

// A reset policy set for another group of the GPU while a check reads it is ended by the
// reset that check makes: the GPU is reset once.
TEST_F(Policy, APolicySetDuringACheckIsEndedByTheResetOfThatCheck) {
  set_temp(0, kHot);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_on_read = [this](uint32_t gpu) {
      if (gpu != 0) return false;
      EXPECT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
      return true;
    };
  }
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 20);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    ASSERT_FALSE(g_on_read) << "no policy was set during a check";
  }
  EXPECT_EQ(total_resets(), 1);
}

// A reset policy replaced during a check, with a limit that its GPU is over, stays ended by that
// check's reset: the check's copy of the old policy, whose limit the GPU is under, does not end
// it. The GPU is reset once.
TEST_F(Policy, APolicyReplacedDuringACheckStaysEndedByTheResetOfThatCheck) {
  rdc_policy_t high = thermal(RDC_POLICY_ACTION_GPU_RESET);
  high.condition.value = kHot + 10000;
  ASSERT_EQ(policy_->rdc_policy_set(kAll, high), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    // A check reads GPU 0 for kGpu0, then GPUs 0 to 3 for kAll. At kGpu0's read, GPU 0 turns hot
    // and kAll's policy gets the lower limit.
    // The fetcher calls a copy of the hook: the GPU read last is kept outside it.
    g_on_read = [this, last = std::make_shared<uint32_t>(kGpus)](uint32_t gpu) {
      const bool first = gpu == 0 && *last == kGpus - 1;
      *last = gpu;
      if (!first) return false;
      set_temp(0, kHot);
      EXPECT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
      return true;
    };
  }
  wait_checks(0, 20);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    ASSERT_FALSE(g_on_read) << "no policy was replaced during a check";
  }
  EXPECT_EQ(total_resets(), 1);
}

// A reset policy relaxed during a check, after the check copied it: a read over the old limit but
// not over the new one does not reset the GPU.
TEST_F(Policy, APolicyRelaxedDuringACheckDoesNotReset) {
  set_temp(0, kHot);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_on_read = [this](uint32_t gpu) {
      if (gpu != 0) return false;
      rdc_policy_t relaxed = thermal(RDC_POLICY_ACTION_GPU_RESET);
      relaxed.condition.value = kHot + 10000;
      EXPECT_EQ(policy_->rdc_policy_set(kGpu0, relaxed), RDC_ST_OK);
      return true;
    };
  }
  ASSERT_EQ(policy_->rdc_policy_set(kGpu0, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(0, 10);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    ASSERT_FALSE(g_on_read) << "no check read GPU 0";
  }
  EXPECT_EQ(resets(0), 0);
}

// A group destroyed during a check, as while the reset of one of its GPUs blocks: its other GPUs
// are not reset.
TEST_F(Policy, ADestroyedGroupIsNotResetAfterOneOfItsGpus) {
  for (uint32_t gpu = 0; gpu < kGpus; ++gpu) set_temp(gpu, kHot);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_on_read = [this](uint32_t gpu) {
      {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (gpu != 1 || g_resets[0] == 0) return false;
      }
      EXPECT_EQ(groups_->rdc_group_gpu_destroy(kAll), RDC_ST_OK);
      return true;
    };
  }
  // GPU 1's own policy keeps the checks reading.
  ASSERT_EQ(policy_->rdc_policy_set(kGpu1, thermal(RDC_POLICY_ACTION_NONE)), RDC_ST_OK);
  ASSERT_EQ(policy_->rdc_policy_set(kAll, thermal(RDC_POLICY_ACTION_GPU_RESET)), RDC_ST_OK);
  wait_checks(1, 20);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    ASSERT_FALSE(g_on_read) << "the group was not destroyed";
  }
  EXPECT_EQ(total_resets(), 1);
}
