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
#include <dlfcn.h>
#include <string.h>

#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>

#include "common/rdc_fields_supported.h"
#include "rdc/rdc.h"
#include "rdc/rdc_private.h"
#include "rdc_lib/RdcHandler.h"
#include "rdc_lib/RdcLibraryLoader.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/rdc_common.h"

// One loader per library, so that rdc_connect() never unloads the library behind an embedded
// handle and rdc_start_embedded() never unloads the client library.
static amd::rdc::RdcLibraryLoader rdc_client_loader;
static amd::rdc::RdcLibraryLoader rdc_embedded_loader;

rdc_status_t rdc_init(uint64_t) { return RDC_ST_OK; }

// Both libraries are loaded with RTLD_NODELETE, so open handles stay usable.
rdc_status_t rdc_shutdown() {
  rdc_status_t client_status = rdc_client_loader.unload();
  rdc_status_t embedded_status = rdc_embedded_loader.unload();
  return client_status != RDC_ST_OK ? client_status : embedded_status;
}

rdc_status_t rdc_connect(const char* ipAddress, rdc_handle_t* p_rdc_handle, const char* root_ca,
                         const char* client_cert, const char* client_key) {
  amd::rdc::RdcHandler* (*func_make_handler)(const char*, const char*, const char*, const char*) =
      nullptr;

  if (!p_rdc_handle) {
    return RDC_ST_BAD_PARAMETER;
  }
  if (!ipAddress) {
    *p_rdc_handle = nullptr;
    return RDC_ST_BAD_PARAMETER;
  }

  // TLS needs all three. The client used a plain text channel unless it had all of them,
  // so a caller that passed one or two connected without encryption.
  const int tls_parts = (root_ca != nullptr) + (client_cert != nullptr) + (client_key != nullptr);
  if (tls_parts != 0 && tls_parts != 3) {
    *p_rdc_handle = nullptr;
    return RDC_ST_BAD_PARAMETER;
  }

  // gRPC worker threads in librdc_client.so keep running after the channel is
  // destroyed, so rdc_shutdown() must not unmap the code they execute. With RTLD_NOW
  // a library from another build that needs a missing function fails to load here,
  // instead of stopping the process when it first calls that function.
  rdc_status_t status =
      rdc_client_loader.load("librdc_client.so", &func_make_handler, RTLD_NOW | RTLD_NODELETE);
  if (status != RDC_ST_OK) {
    *p_rdc_handle = nullptr;
    return status;
  }

  *p_rdc_handle =
      static_cast<rdc_handle_t>(func_make_handler(ipAddress, root_ca, client_cert, client_key));
  return RDC_ST_OK;
}

rdc_status_t rdc_disconnect(rdc_handle_t p_rdc_handle) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  delete static_cast<amd::rdc::RdcHandler*>(p_rdc_handle);
  p_rdc_handle = nullptr;
  return RDC_ST_OK;
}

rdc_status_t rdc_start_embedded(rdc_operation_mode_t op_mode, rdc_handle_t* p_rdc_handle) {
  amd::rdc::RdcHandler* (*func_make_handler)(rdc_operation_mode_t) = nullptr;
  if (!p_rdc_handle) {
    return RDC_ST_BAD_PARAMETER;
  }
  // Another value ran as RDC_OPERATION_MODE_MANUAL, which collects no data by itself.
  // Compare it as an integer: loading a value outside the enum through it is undefined.
  std::underlying_type_t<rdc_operation_mode_t> mode;
  memcpy(&mode, &op_mode, sizeof(mode));
  if (mode != RDC_OPERATION_MODE_AUTO && mode != RDC_OPERATION_MODE_MANUAL) {
    *p_rdc_handle = nullptr;
    return RDC_ST_BAD_PARAMETER;
  }

  // An open handle's threads run code of librdc.so, and its vtable is there, so
  // rdc_shutdown() must not unmap it; RTLD_NOW as for librdc_client.so.
  rdc_status_t status =
      rdc_embedded_loader.load("librdc.so", &func_make_handler, RTLD_NOW | RTLD_NODELETE);
  if (status != RDC_ST_OK) {
    *p_rdc_handle = nullptr;
    return status;
  }

  // nullptr when the handler cannot start, for example when AMD SMI fails to initialize.
  amd::rdc::RdcHandler* handler = func_make_handler(op_mode);
  if (handler == nullptr) {
    *p_rdc_handle = nullptr;
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  *p_rdc_handle = static_cast<rdc_handle_t>(handler);

  return RDC_ST_OK;
}

rdc_status_t rdc_stop_embedded(rdc_handle_t p_rdc_handle) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  delete static_cast<amd::rdc::RdcHandler*>(p_rdc_handle);
  p_rdc_handle = nullptr;
  return RDC_ST_OK;
}

rdc_status_t rdc_field_update_all(rdc_handle_t p_rdc_handle, uint32_t wait_for_update) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_field_update_all(wait_for_update);
}

rdc_status_t rdc_job_get_stats(rdc_handle_t p_rdc_handle, const char job_id[64],
                               rdc_job_info_t* p_job_info) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  if (!job_id || !rdc_valid_job_id(job_id, strnlen(job_id, kRdcJobIdSize))) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_job_get_stats(job_id, p_job_info);
}

rdc_status_t rdc_job_start_stats(rdc_handle_t p_rdc_handle, rdc_gpu_group_t groupId,
                                 const char job_id[64], uint64_t update_freq) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  if (!job_id || !rdc_valid_job_id(job_id, strnlen(job_id, kRdcJobIdSize))) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_job_start_stats(groupId, job_id, update_freq);
}

rdc_status_t rdc_job_remove(rdc_handle_t p_rdc_handle, const char job_id[64]) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  if (!job_id || !rdc_valid_job_id(job_id, strnlen(job_id, kRdcJobIdSize))) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_job_remove(job_id);
}

rdc_status_t rdc_job_remove_all(rdc_handle_t p_rdc_handle) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_job_remove_all();
}

rdc_status_t rdc_job_stop_stats(rdc_handle_t p_rdc_handle, const char job_id[64]) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  if (!job_id || !rdc_valid_job_id(job_id, strnlen(job_id, kRdcJobIdSize))) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_job_stop_stats(job_id);
}

rdc_status_t rdc_group_gpu_create(rdc_handle_t p_rdc_handle, rdc_group_type_t type,
                                  const char* group_name, rdc_gpu_group_t* p_rdc_group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  // Any other value made a group of all GPUs. Compare it as an integer before it goes on:
  // loading a value outside the enum through the enum type is undefined.
  std::underlying_type_t<rdc_group_type_t> value;
  memcpy(&value, &type, sizeof(value));
  if (value != RDC_GROUP_DEFAULT && value != RDC_GROUP_EMPTY) {
    return RDC_ST_BAD_PARAMETER;
  }
  if (!group_name || !rdc_valid_name(group_name, strnlen(group_name, RDC_MAX_STR_LENGTH))) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_gpu_create(type, group_name, p_rdc_group_id);
}

rdc_status_t rdc_group_gpu_add(rdc_handle_t p_rdc_handle, rdc_gpu_group_t groupId,
                               uint32_t gpuIndex) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_group_gpu_add(groupId, gpuIndex);
}

// TODO: rewrite get_all to allow different types
rdc_status_t rdc_device_get_all(rdc_handle_t p_rdc_handle,
                                uint32_t gpu_index_list[RDC_MAX_NUM_DEVICES], uint32_t* count) {
  if (!gpu_index_list || !count) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_device_get_all(gpu_index_list, count);
}

rdc_status_t rdc_device_get_attributes(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                       rdc_device_attributes_t* p_rdc_attr) {
  if (!p_rdc_attr) {
    return RDC_ST_BAD_PARAMETER;
  }
  *p_rdc_attr = {};  // fields the handler does not fill read as 0, as rdc.h documents
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_device_get_attributes(gpu_index, p_rdc_attr);
}

rdc_status_t rdc_device_get_component_version(rdc_handle_t p_rdc_handle, rdc_component_t component,
                                              rdc_component_version_t* p_rdc_compv) {
  if (!p_rdc_compv) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_device_get_component_version(component, p_rdc_compv);
}

rdc_status_t rdc_group_field_create(rdc_handle_t p_rdc_handle, uint32_t num_field_ids,
                                    rdc_field_t* field_ids, const char* field_group_name,
                                    rdc_field_grp_t* rdc_field_group_id) {
  if (!field_ids || !field_group_name || !rdc_field_group_id) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  if (!rdc_valid_name(field_group_name, strnlen(field_group_name, RDC_MAX_STR_LENGTH))) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_field_create(num_field_ids, field_ids, field_group_name, rdc_field_group_id);
}

rdc_status_t rdc_group_field_add_field(rdc_handle_t p_rdc_handle,
                                       rdc_field_grp_t rdc_field_group_id, rdc_field_t field_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_field_add_field(rdc_field_group_id, field_id);
}

rdc_status_t rdc_group_field_get_info(rdc_handle_t p_rdc_handle, rdc_field_grp_t rdc_field_group_id,
                                      rdc_field_group_info_t* field_group_info) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_field_get_info(rdc_field_group_id, field_group_info);
}

rdc_status_t rdc_group_gpu_get_info(rdc_handle_t p_rdc_handle, rdc_gpu_group_t p_rdc_group_id,
                                    rdc_group_info_t* p_rdc_group_info) {
  if (!p_rdc_group_info) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_gpu_get_info(p_rdc_group_id, p_rdc_group_info);
}

rdc_status_t rdc_group_get_all_ids(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id_list[],
                                   uint32_t* count) {
  if (!group_id_list || !count) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_get_all_ids(group_id_list, count);
}

rdc_status_t rdc_group_field_get_all_ids(rdc_handle_t p_rdc_handle,
                                         rdc_field_grp_t field_group_id_list[], uint32_t* count) {
  if (!field_group_id_list || !count) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_field_get_all_ids(field_group_id_list, count);
}

rdc_status_t rdc_field_watch(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                             rdc_field_grp_t field_group_id, uint64_t update_freq,
                             double max_keep_age, uint32_t max_keep_samples) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  // The cache compares sample ages with max_keep_age: NaN keeps no sample and makes
  // every later limit of the field NaN, and a negative age keeps none either.
  if (!std::isfinite(max_keep_age) || max_keep_age < 0) {
    return RDC_ST_BAD_PARAMETER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_field_watch(group_id, field_group_id, update_freq, max_keep_age, max_keep_samples);
}

rdc_status_t rdc_field_get_latest_value(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                        rdc_field_t field, rdc_field_value* value) {
  if (!value) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_field_get_latest_value(gpu_index, field, value);
}

rdc_status_t rdc_field_get_value_since(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                       rdc_field_t field, uint64_t since_time_stamp,
                                       uint64_t* next_since_time_stamp, rdc_field_value* value) {
  if (!next_since_time_stamp || !value) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_field_get_value_since(gpu_index, field, since_time_stamp, next_since_time_stamp, value);
}

rdc_status_t rdc_field_unwatch(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                               rdc_field_grp_t field_group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_field_unwatch(group_id, field_group_id);
}

rdc_status_t rdc_group_gpu_destroy(rdc_handle_t p_rdc_handle, rdc_gpu_group_t p_rdc_group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_group_gpu_destroy(p_rdc_group_id);
}

rdc_status_t rdc_group_field_destroy(rdc_handle_t p_rdc_handle,
                                     rdc_field_grp_t rdc_field_group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_group_field_destroy(rdc_field_group_id);
}

rdc_status_t rdc_diagnostic_run(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                                rdc_diag_level_t level, const char* config, size_t config_size,
                                rdc_diag_response_t* response, rdc_diag_callback_t* callback) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  // A C caller can pass values that cannot be loaded as a C++ enum.
  std::underlying_type_t<rdc_diag_level_t> raw_level;
  memcpy(&raw_level, &level, sizeof(raw_level));
  if (raw_level < RDC_DIAG_LVL_SHORT || raw_level > RDC_DIAG_LVL_LONG) {
    return RDC_ST_BAD_PARAMETER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_diagnostic_run(group_id, static_cast<rdc_diag_level_t>(raw_level), config, config_size,
                           response, callback);
}

rdc_status_t rdc_test_case_run(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                               rdc_diag_test_cases_t test_case, const char* config,
                               size_t config_size, rdc_diag_test_result_t* result,
                               rdc_diag_callback_t* callback) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_test_case_run(group_id, test_case, config, config_size, result, callback);
}

rdc_status_t get_mixed_component_version(rdc_handle_t p_rdc_handle, mixed_component_t component,
                                         mixed_component_version_t* p_mixed_compv) {
  if (!p_mixed_compv) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->get_mixed_component_version(component, p_mixed_compv);
}

const char* rdc_status_string(rdc_status_t result) {
  switch (result) {
    case RDC_ST_OK:
      return "Success";
    case RDC_ST_NOT_SUPPORTED:
      return "Not supported";
    case RDC_ST_FAIL_LOAD_MODULE:
      return "Fail to load module";
    case RDC_ST_INVALID_HANDLER:
      return "Invalid handler";
    case RDC_ST_NOT_FOUND:
      return "Cannot find the value";
    case RDC_ST_BAD_PARAMETER:
      return "Invalid parameters";
    case RDC_ST_SMI_ERROR:
      return "SMI error";
    case RDC_ST_MAX_LIMIT:
      return "The max limit reached";
    case RDC_ST_CONFLICT:
      return "Conflict with current state";
    case RDC_ST_ALREADY_EXIST:
      return "The value already exists";
    case RDC_ST_CLIENT_ERROR:
      return "RDC Client error";
    case RDC_ST_INSUFF_RESOURCES:
      return "Not enough resources to complete operation";
    case RDC_ST_FILE_ERROR:
      return "Failed to access a file";
    case RDC_ST_NO_DATA:
      return "Data was requested, but none was found";
    case RDC_ST_PERM_ERROR:
      return "Insufficient permission to complete operation";
    case RDC_ST_CORRUPTED_EEPROM:
      return "EEPROM is corrupted";
    case RDC_ST_DISABLED_MODULE:
      return "Attempted to load a disabled module";
    case RDC_ST_GROUP_NOT_FOUND:
      return "Group not found";
    case RDC_ST_FLDGROUP_NOT_FOUND:
      return "Fieldgroup not found";
    case RDC_ST_UNKNOWN_ERROR:
      return "Unknown error";
    default:
      return "Unknown";
  }
}

const char* rdc_diagnostic_result_string(rdc_diag_result_t result) {
  switch (result) {
    case RDC_DIAG_RESULT_PASS:
      return "Pass";
    case RDC_DIAG_RESULT_SKIP:
      return "Skip";
    case RDC_DIAG_RESULT_WARN:
      return "Warn";
    case RDC_DIAG_RESULT_FAIL:
      return "Fail";
    default:
      return "Unknown";
  }
}

rdc_status_t rdc_config_set(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                            rdc_config_setting_t setting) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_config_set(group_id, setting);
}

rdc_status_t rdc_config_get(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                            rdc_config_setting_list_t* settings) {
  if (settings == nullptr) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  // A call that fails reports no setting. total_settings was left as the caller had it.
  settings->total_settings = 0;
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_config_get(group_id, settings);
}

rdc_status_t rdc_config_clear(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_config_clear(group_id);
}

const char* field_id_string(rdc_field_t field_id) {
  amd::rdc::fld_id2name_map_t& field_id_to_descript = amd::rdc::get_field_id_description_from_id();
  auto found = field_id_to_descript.find(field_id);
  if (found == field_id_to_descript.end()) {
    return "INVALID";  // the label of RDC_FI_INVALID
  }
  return found->second.label.c_str();
}

rdc_field_t get_field_id_from_name(const char* name) {
  if (name == nullptr) {
    return RDC_FI_INVALID;
  }
  rdc_field_t value;
  if (amd::rdc::get_field_id_from_name(name, &value)) {
    return value;
  }
  // The name that field_id_string() returns, such as "GPU_TEMP" for RDC_FI_GPU_TEMP.
  for (const auto& field : amd::rdc::get_field_id_description_from_id()) {
    if (field.second.label == name) {
      return static_cast<rdc_field_t>(field.first);
    }
  }
  return RDC_FI_INVALID;
}

rdc_status_t rdc_health_set(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                            unsigned int components) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_health_set(group_id, components);
}

rdc_status_t rdc_health_get(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                            unsigned int* components) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_health_get(group_id, components);
}

rdc_status_t rdc_health_check(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                              rdc_health_response_t* response) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_health_check(group_id, response);
}

rdc_status_t rdc_health_clear(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_health_clear(group_id);
}

char* strncpy_with_null(char* dest, const char* src, size_t n) {
  if (n == 0) {
    return dest;
  }
  strncpy(dest, src, n - 1);
  dest[n - 1] = '\0';
  return dest;
}

rdc_status_t rdc_policy_set(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                            rdc_policy_t policy) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_policy_set(group_id, policy);
}

rdc_status_t rdc_policy_get(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id, uint32_t* count,
                            rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS]) {
  if (!count || !policies) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_policy_get(group_id, count, policies);
}

rdc_status_t rdc_policy_delete(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                               rdc_policy_condition_type_t condition_type) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }

  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_policy_delete(group_id, condition_type);
}

rdc_status_t rdc_policy_register(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id,
                                 rdc_policy_register_callback callback) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  // A handle from rdc_connect() calls the callback for each notification.
  if (callback == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_policy_register(group_id, callback);
}
rdc_status_t rdc_policy_unregister(rdc_handle_t p_rdc_handle, rdc_gpu_group_t group_id) {
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_policy_unregister(group_id);
}
rdc_status_t rdc_device_topology_get(rdc_handle_t p_rdc_handle, uint32_t gpu_index,
                                     rdc_device_topology_t* results) {
  if (!results) {
    return RDC_ST_BAD_PARAMETER;  // the client wrote through it
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_device_topology_get(gpu_index, results);
}
rdc_status_t rdc_link_status_get(rdc_handle_t p_rdc_handle, rdc_link_status_t* results) {
  if (!results) {
    return RDC_ST_BAD_PARAMETER;  // the client wrote through it
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)->rdc_link_status_get(results);
}

rdc_status_t rdc_get_num_partition(rdc_handle_t p_rdc_handle, uint32_t index,
                                   uint16_t* num_partition) {
  if (!num_partition) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_get_num_partition(index, num_partition);
}

rdc_status_t rdc_instance_profile_get(rdc_handle_t p_rdc_handle, uint32_t entity_index,
                                      rdc_instance_resource_type_t resource_type,
                                      rdc_resource_profile_t* profile) {
  if (!profile) {
    return RDC_ST_BAD_PARAMETER;  // a NULL argument, not a bad handle
  }
  if (!p_rdc_handle) {
    return RDC_ST_INVALID_HANDLER;
  }
  return static_cast<amd::rdc::RdcHandler*>(p_rdc_handle)
      ->rdc_instance_profile_get(entity_index, resource_type, profile);
}

// Keeps every path that get_rocm_path() returns, so that each returned pointer keeps its
// value whatever later calls, from any thread, return.
static const char* intern_rocm_path(const std::string& path) {
  static std::mutex mutex;
  static std::set<std::string> paths;
  std::lock_guard<std::mutex> lock(mutex);
  return paths.insert(path).first->c_str();
}

const char* get_rocm_path(const char* search_string) {
  // set default rocm path in case lookup fails
  std::string rocm_path("/opt/rocm");
  const char* rocm_path_env = getenv("ROCM_PATH");
  if (rocm_path_env != nullptr) {
    rocm_path = rocm_path_env;
  }
  if (search_string == nullptr || search_string[0] == '\0') {
    return intern_rocm_path(rocm_path);
  }

  std::ifstream file("/proc/self/maps");

  if (!file.is_open()) {
    RDC_LOG(RDC_DEBUG, "CANT OPEN FILE");
    return intern_rocm_path(rocm_path);
  }

  std::string line;
  while (getline(file, line)) {
    // The path is the last column and the only one with a '/'; it can hold spaces.
    const size_t path_start = line.find('/');
    if (path_start == std::string::npos ||
        line.find(search_string, path_start) == std::string::npos) {
      continue;  // no file, or not the file looked for
    }
    // The file's directory with "..", such as "/opt/rocm/lib/..".
    rocm_path = line.substr(path_start, line.rfind('/') - path_start + 1) + "..";
    RDC_LOG(RDC_DEBUG, "Found " << search_string << " in " << line.substr(path_start));
    return intern_rocm_path(rocm_path);
  }

  return intern_rocm_path(rocm_path);
}
