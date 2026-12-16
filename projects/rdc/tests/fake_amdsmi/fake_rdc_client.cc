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

// Test-only stand-in for replies rdci cannot get from a well-behaved rdcd, for
// tests/ci/test_fake_gpu_rdci.py. Preloaded into rdci (never into rdcd), it wraps these RDC
// client calls and passes everything else through:
//
//   RDC_FAKE_CLIENT_FAIL=<call>[=<status>]
//       rdc_field_watch or rdc_group_field_destroy returns <status> (a number; default
//       RDC_ST_UNKNOWN_ERROR) without asking rdcd.
//   RDC_FAKE_CLIENT_NAME=<text>
//       rdc_group_gpu_get_info's and rdc_group_field_get_info's replies carry <text> as the
//       group's name, and rdc_job_get_stats's reply as its first process's name (a reply with no
//       process gets one).
//   RDC_FAKE_CLIENT_TEXT=<text>
//       rdc_field_get_latest_value and rdc_field_get_value_since return <text> as each value, a
//       string; rdc_device_get_attributes as the device name, and rdc_device_get_component_version
//       and get_mixed_component_version as the version. rdc_health_check's incidents carry it as
//       their message (a reply with no incident gets one: a PCIe warning for GPU index 0), and
//       rdc_diagnostic_run's results as their information and as each GPU's message (a reply
//       with no result gets one, and a result with no GPU result one for GPU index 0), and
//       rdc_diagnostic_run passes it to the progress callback once, as a line from rdcd.
//
// It links no RDC library: it finds the real calls with dlsym(RTLD_NEXT).

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "rdc/rdc.h"
#include "rdc/rdc_private.h"

namespace {

template <typename Fn>
Fn real(const char* name) {
  void* sym = dlsym(RTLD_NEXT, name);
  if (sym == nullptr) {
    fprintf(stderr, "fake RDC client: no %s after this library\n", name);
    abort();
  }
  return reinterpret_cast<Fn>(sym);
}

// The status RDC_FAKE_CLIENT_FAIL gives `call`; RDC_ST_OK when it names no call or another.
rdc_status_t injected_failure(const char* call) {
  const char* rule = getenv("RDC_FAKE_CLIENT_FAIL");
  if (rule == nullptr) {
    return RDC_ST_OK;
  }
  const size_t length = strlen(call);
  if (strncmp(rule, call, length) != 0 || (rule[length] != '\0' && rule[length] != '=')) {
    return RDC_ST_OK;
  }
  if (rule[length] == '\0') {
    return RDC_ST_UNKNOWN_ERROR;
  }
  return static_cast<rdc_status_t>(strtol(rule + length + 1, nullptr, 0));
}

// Copies the environment variable `env` into a text buffer of `size` bytes; false when it is
// not set.
bool inject(const char* env, char* text, size_t size) {
  const char* value = getenv(env);
  if (value == nullptr) {
    return false;
  }
  const size_t length = strnlen(value, size - 1);
  memcpy(text, value, length);
  text[length] = '\0';
  return true;
}

// Copies RDC_FAKE_CLIENT_NAME into a name buffer of `size` bytes; false when it is not set.
bool inject_name(char* name, size_t size) { return inject("RDC_FAKE_CLIENT_NAME", name, size); }

// Copies RDC_FAKE_CLIENT_TEXT into a text buffer of `size` bytes; false when it is not set.
bool inject_text(char* text, size_t size) { return inject("RDC_FAKE_CLIENT_TEXT", text, size); }

// Makes a field value the string RDC_FAKE_CLIENT_TEXT, when it is set.
void inject_text(rdc_field_value* value) {
  if (inject_text(value->value.str, sizeof(value->value.str))) {
    value->type = STRING;
  }
}

}  // namespace

extern "C" {

rdc_status_t rdc_field_watch(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                             rdc_field_grp_t field_group_id, uint64_t update_freq,
                             double max_keep_age, uint32_t max_keep_samples) {
  if (rdc_status_t status = injected_failure("rdc_field_watch")) {
    return status;
  }
  return real<decltype(&rdc_field_watch)>("rdc_field_watch")(
      p_rdc_handle, group_id, field_group_id, update_freq, max_keep_age, max_keep_samples);
}

rdc_status_t rdc_group_field_destroy(rdc_handle_t p_rdc_handle,
                                     rdc_field_grp_t rdc_field_group_id) {
  if (rdc_status_t status = injected_failure("rdc_group_field_destroy")) {
    return status;
  }
  return real<decltype(&rdc_group_field_destroy)>("rdc_group_field_destroy")(p_rdc_handle,
                                                                             rdc_field_group_id);
}

rdc_status_t rdc_group_gpu_get_info(rdc_handle_t p_rdc_handle, rdc_gpu_group_t p_rdc_group_id,
                                    rdc_group_info_t* p_rdc_group_info) {
  rdc_status_t status = real<decltype(&rdc_group_gpu_get_info)>("rdc_group_gpu_get_info")(
      p_rdc_handle, p_rdc_group_id, p_rdc_group_info);
  if (status == RDC_ST_OK) {
    inject_name(p_rdc_group_info->group_name, sizeof(p_rdc_group_info->group_name));
  }
  return status;
}

rdc_status_t rdc_group_field_get_info(rdc_handle_t p_rdc_handle, rdc_field_grp_t rdc_field_group_id,
                                      rdc_field_group_info_t* field_group_info) {
  rdc_status_t status = real<decltype(&rdc_group_field_get_info)>("rdc_group_field_get_info")(
      p_rdc_handle, rdc_field_group_id, field_group_info);
  if (status == RDC_ST_OK) {
    inject_name(field_group_info->group_name, sizeof(field_group_info->group_name));
  }
  return status;
}

rdc_status_t rdc_job_get_stats(rdc_handle_t p_rdc_handle, const char job_id[64],
                               rdc_job_info_t* p_job_info) {
  rdc_status_t status =
      real<decltype(&rdc_job_get_stats)>("rdc_job_get_stats")(p_rdc_handle, job_id, p_job_info);
  if (status != RDC_ST_OK) {
    return status;
  }
  rdc_process_status_info_t& process = p_job_info->processes[0];
  if (inject_name(process.process_name, sizeof(process.process_name)) &&
      p_job_info->num_processes == 0) {
    p_job_info->num_processes = 1;
    process.pid = 4242;
    process.start_time = 1000000;
    process.stop_time = 2000000;
  }
  return status;
}

rdc_status_t rdc_field_get_latest_value(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                        rdc_field_t field, rdc_field_value* value) {
  rdc_status_t status = real<decltype(&rdc_field_get_latest_value)>("rdc_field_get_latest_value")(
      p_rdc_handle, gpu_index, field, value);
  if (status == RDC_ST_OK) {
    inject_text(value);
  }
  return status;
}

rdc_status_t rdc_field_get_value_since(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                       rdc_field_t field, uint64_t since_time_stamp,
                                       uint64_t* next_since_time_stamp, rdc_field_value* value) {
  rdc_status_t status = real<decltype(&rdc_field_get_value_since)>("rdc_field_get_value_since")(
      p_rdc_handle, gpu_index, field, since_time_stamp, next_since_time_stamp, value);
  if (status == RDC_ST_OK) {
    inject_text(value);
  }
  return status;
}

rdc_status_t rdc_device_get_attributes(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                       rdc_device_attributes_t* p_rdc_attr) {
  rdc_status_t status = real<decltype(&rdc_device_get_attributes)>("rdc_device_get_attributes")(
      p_rdc_handle, gpu_index, p_rdc_attr);
  if (status == RDC_ST_OK) {
    inject_text(p_rdc_attr->device_name, sizeof(p_rdc_attr->device_name));
  }
  return status;
}

rdc_status_t rdc_device_get_component_version(rdc_handle_t p_rdc_handle, rdc_component_t component,
                                              rdc_component_version_t* p_rdc_compv) {
  rdc_status_t status = real<decltype(&rdc_device_get_component_version)>(
      "rdc_device_get_component_version")(p_rdc_handle, component, p_rdc_compv);
  if (status == RDC_ST_OK) {
    inject_text(p_rdc_compv->version, sizeof(p_rdc_compv->version));
  }
  return status;
}

rdc_status_t get_mixed_component_version(rdc_handle_t p_rdc_handle, mixed_component_t component,
                                         mixed_component_version_t* p_mixed_compv) {
  rdc_status_t status = real<decltype(&get_mixed_component_version)>("get_mixed_component_version")(
      p_rdc_handle, component, p_mixed_compv);
  if (status == RDC_ST_OK) {
    inject_text(p_mixed_compv->version, sizeof(p_mixed_compv->version));
  }
  return status;
}

rdc_status_t rdc_health_check(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                              rdc_health_response_t* response) {
  rdc_status_t status =
      real<decltype(&rdc_health_check)>("rdc_health_check")(p_rdc_handle, group_id, response);
  if (status != RDC_ST_OK || getenv("RDC_FAKE_CLIENT_TEXT") == nullptr) {
    return status;
  }
  if (response->incidents_count == 0) {
    response->incidents_count = 1;
    response->incidents[0] = {};
    response->incidents[0].component = RDC_HEALTH_WATCH_PCIE;
    response->incidents[0].health = RDC_HEALTH_RESULT_WARN;
  }
  for (unsigned int i = 0; i < response->incidents_count && i < HEALTH_MAX_ERROR_ITEMS; ++i) {
    rdc_health_detail_t& error = response->incidents[i].error;
    inject_text(error.msg, sizeof(error.msg));
  }
  return status;
}

rdc_status_t rdc_diagnostic_run(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                                rdc_diag_level_t level, const char* config, size_t config_size,
                                rdc_diag_response_t* response, rdc_diag_callback_t* callback) {
  rdc_status_t status = real<decltype(&rdc_diagnostic_run)>("rdc_diagnostic_run")(
      p_rdc_handle, group_id, level, config, config_size, response, callback);
  if (status != RDC_ST_OK || getenv("RDC_FAKE_CLIENT_TEXT") == nullptr) {
    return status;
  }
  if (response->results_count == 0) {
    response->results_count = 1;
    response->diag_info[0] = {};
    response->diag_info[0].test_case = RDC_DIAG_COMPUTE_PROCESS;
    response->diag_info[0].status = RDC_DIAG_RESULT_PASS;
  }
  for (uint32_t i = 0; i < response->results_count && i < MAX_TEST_CASES; ++i) {
    rdc_diag_test_result_t& result = response->diag_info[i];
    inject_text(result.info, sizeof(result.info));
    if (result.per_gpu_result_count == 0) {
      result.per_gpu_result_count = 1;
      result.gpu_results[0] = {};
    }
    for (uint32_t j = 0; j < result.per_gpu_result_count && j < RDC_MAX_NUM_DEVICES; ++j) {
      rdc_diag_detail_t& detail = result.gpu_results[j].gpu_result;
      inject_text(detail.msg, sizeof(detail.msg));
    }
  }
  if (callback != nullptr && callback->callback != nullptr) {
    std::string line = getenv("RDC_FAKE_CLIENT_TEXT");
    callback->callback(callback->cookie, line.data());
  }
  return status;
}

}  // extern "C"
