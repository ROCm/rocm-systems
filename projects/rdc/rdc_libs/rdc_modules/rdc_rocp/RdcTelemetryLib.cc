/*
Copyright (c) 2022 - present Advanced Micro Devices, Inc. All rights reserved.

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

#include <sys/time.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/RdcTelemetryLibInterface.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_lib/rdc_common.h"
#include "rdc_modules/rdc_rocp/RdcRocpFields.h"
#include "rdc_modules/rdc_rocp/RdcRocpHelperClient.h"

// The profiler of the process. Each RDC handle in the process, embedded or rdcd's, calls
// rdc_module_init() when it starts and rdc_module_destroy() when it stops, from its own thread.
// The handles share this profiler: the first init makes it and the last destroy drops it, so
// that an init after that lists the GPUs of the AMD SMI session that is open then.
// The profiler itself runs in a helper process while profiling fields are watched
// (RdcRocpHelperClient.h): a process that has opened the GPUs' compute driver keeps them until it
// exits, so neither rdcd nor a process that embeds RDC opens it for the profiler.
std::shared_ptr<amd::rdc::RdcRocpHelperClient> rocp_p;

namespace {

std::mutex rocp_mutex;    // rocp_p and rocp_users
uint32_t rocp_users = 0;  // inits that no destroy has given back yet

std::shared_ptr<amd::rdc::RdcRocpHelperClient> current_rocp() {
  std::lock_guard<std::mutex> lock(rocp_mutex);
  return rocp_p;
}

// Every profiler field, as the module has always reported them: one that the GPUs cannot count
// fails its reads.
std::vector<rdc_field_t> all_fields() {
  std::vector<rdc_field_t> fields;
  for (const auto& [field, metric] : amd::rdc::rocp_field_metrics()) {
    fields.push_back(field);
  }
  return fields;
}

}  // namespace

bool is_rocp_disabled() {
  const char* value = std::getenv("RDC_DISABLE_ROCP");
  if (value == nullptr) return false;

  std::string value_str = value;
  std::transform(value_str.begin(), value_str.end(), value_str.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  const std::vector<const char*> positive_list = {"yes", "true", "1", "on", "y", "t"};

  return std::any_of(positive_list.begin(), positive_list.end(),
                     [&value_str](const char* val) { return value_str == val; });
}

rdc_status_t rdc_module_init(uint64_t /*flags*/) {
  std::lock_guard<std::mutex> lock(rocp_mutex);
  if (is_rocp_disabled()) {
    // RDC_DISABLE_ROCP turns the profiler off, for example in the tests of other parts of RDC,
    // which must not start helpers that use the GPUs. An environment variable, as RDC is
    // compiled before the tests are.
    return RDC_ST_DISABLED_MODULE;
  }

  if (rocp_users > 0) {
    // Another handle runs, and the AMD SMI session in which the module listed the GPUs is open.
    rocp_users++;
    return RDC_ST_OK;
  }

  // The helper finds rocprofiler-sdk's metrics itself, before it starts the profiler.
  const std::string helper = amd::rdc::rocp_helper_path();
  if (helper.empty()) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  // The module keeps its own GPU table, which stays loaded across rdc_shutdown() and
  // rdc_init(): list the GPUs again in this AMD SMI session.
  amd::rdc::reset_flat_gpu_table();
  rocp_p = std::make_shared<amd::rdc::RdcRocpHelperClient>(helper, amd::rdc::rocp_helper_device(),
                                                           amd::rdc::rocp_helper_timeouts());
  rocp_users = 1;
  return RDC_ST_OK;
}

rdc_status_t rdc_module_destroy() {
  std::shared_ptr<amd::rdc::RdcRocpHelperClient> last;
  {
    std::lock_guard<std::mutex> lock(rocp_mutex);
    if (rocp_users > 0) {
      rocp_users--;
    }
    if (rocp_users == 0) {
      last = std::move(rocp_p);
    }
  }
  if (last != nullptr) {
    // Also when a read still holds the profiler: the read ends at once, and reads nothing after.
    last->stop();
  }
  return RDC_ST_OK;
}

// get supported field ids
rdc_status_t rdc_telemetry_fields_query(uint32_t field_ids[MAX_NUM_FIELDS], uint32_t* field_count) {
  const std::shared_ptr<amd::rdc::RdcRocpHelperClient> rocp = current_rocp();
  if (rocp == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  const std::vector<rdc_field_t> fields = all_fields();
  *field_count = static_cast<uint32_t>(std::min<size_t>(fields.size(), MAX_NUM_FIELDS));
  std::copy_n(fields.begin(), *field_count, field_ids);
  return RDC_ST_OK;
}

// Fetch
rdc_status_t rdc_telemetry_fields_value_get(rdc_gpu_field_t* fields, const uint32_t fields_count,
                                            rdc_field_value_f callback, void* user_data) {
  const std::shared_ptr<amd::rdc::RdcRocpHelperClient> rocp = current_rocp();
  if (rocp == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  // Group fields by GPU index for bulk sampling
  std::map<uint32_t, std::vector<uint32_t>> gpu_to_field_indices;
  for (uint32_t i = 0; i < fields_count; i++) {
    gpu_to_field_indices[fields[i].gpu_index].push_back(i);
  }

  // Process each GPU group
  const int BULK_FIELDS_MAX = 16;
  rdc_gpu_field_value_t values[BULK_FIELDS_MAX];
  uint32_t bulk_count = 0;
  rdc_status_t status = RDC_ST_OK;

  for (const auto& [gpu_index, field_indices] : gpu_to_field_indices) {
    std::vector<rdc_field_t> gpu_fields;
    gpu_fields.reserve(field_indices.size());
    for (uint32_t idx : field_indices) {
      gpu_fields.push_back(fields[idx].field_id);
    }

    // The helper samples the GPU's fields in one batch; each field gets a status, also when the
    // profiler cannot read the GPU, so that the caller gets a status for every field it asked for.
    std::vector<rdc_field_value_data> bulk_data;
    std::vector<rdc_field_type_t> bulk_types;
    std::vector<rdc_status_t> bulk_statuses;
    if (!rocp->read(gpu_index, gpu_fields, &bulk_data, &bulk_types, &bulk_statuses)) {
      // No handle watches profiling fields any more: these fields are no longer read.
      continue;
    }

    // Stamp this GPU's values with the time its sampling ended. The GPUs are sampled one after
    // another, each for a window per counter profile, so one time for all of them would make a
    // later GPU's values look seconds older than they are, and the cache would drop them early.
    struct timeval tv{};
    gettimeofday(&tv, nullptr);
    const uint64_t sampled_at = static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;

    // Distribute results to callback buffer
    for (size_t j = 0; j < gpu_fields.size(); j++) {
      if (bulk_count >= BULK_FIELDS_MAX) {
        status = callback(values, bulk_count, user_data);
        if (status != RDC_ST_OK) {
          return status;
        }
        bulk_count = 0;
      }

      const uint32_t original_idx = field_indices[j];
      values[bulk_count].gpu_index = fields[original_idx].gpu_index;
      values[bulk_count].field_value.status = bulk_statuses[j];
      values[bulk_count].field_value.ts = sampled_at;
      values[bulk_count].field_value.type = bulk_types[j];
      values[bulk_count].field_value.field_id = fields[original_idx].field_id;

      switch (bulk_types[j]) {
        case DOUBLE:
          values[bulk_count].field_value.value.dbl = bulk_data[j].dbl;
          break;
        case INTEGER:
          values[bulk_count].field_value.value.l_int = bulk_data[j].l_int;
          break;
        default:
          break;
      }
      bulk_count++;
    }
  }

  // Flush remaining values
  if (bulk_count != 0) {
    status = callback(values, bulk_count, user_data);
    if (status != RDC_ST_OK) {
      return status;
    }
  }

  return status;
}

// librdc's RdcRocpLib calls these once per handle: watch when the handle starts watching profiling
// fields, unwatch when it stops watching the last of them. The fields are not used.
rdc_status_t rdc_telemetry_fields_watch(rdc_gpu_field_t* /*fields*/, uint32_t /*fields_count*/) {
  const std::shared_ptr<amd::rdc::RdcRocpHelperClient> rocp = current_rocp();
  if (rocp != nullptr) {
    rocp->add_watcher();
  }
  return RDC_ST_OK;
}

rdc_status_t rdc_telemetry_fields_unwatch(rdc_gpu_field_t* /*fields*/, uint32_t /*fields_count*/) {
  const std::shared_ptr<amd::rdc::RdcRocpHelperClient> rocp = current_rocp();
  if (rocp != nullptr) {
    rocp->remove_watcher();
  }
  return RDC_ST_OK;
}
