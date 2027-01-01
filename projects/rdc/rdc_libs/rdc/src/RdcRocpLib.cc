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
#include "rdc_lib/impl/RdcRocpLib.h"

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "rdc/rdc.h"
#include "rdc_lib/RdcException.h"
#include "rdc_lib/RdcTelemetryLibInterface.h"

namespace {

// HSA_TOOLS_LIB, which rocprofiler-v1 needed (librocprofiler64.so.1), makes HSA load that library
// next to rocprofiler-sdk, which breaks the SDK. RDC removes it once, when librdc.so loads: the
// bootstrap loads it under the lock that every rdc_start_embedded() takes first, so no handle is
// starting then. unsetenv() moves the entries of the environment, so a getenv() on another thread
// can miss a variable, and the starts of other handles call getenv().
__attribute__((constructor)) void unset_hsa_tools_lib() { unsetenv("HSA_TOOLS_LIB"); }

}  // namespace

namespace amd {
namespace rdc {

RdcRocpLib::RdcRocpLib()
    : telemetry_fields_query_(nullptr),
      telemetry_fields_value_get_(nullptr),
      telemetry_fields_watch_(nullptr),
      telemetry_fields_unwatch_(nullptr),
      rdc_module_init_(nullptr),
      rdc_module_destroy_(nullptr) {
  // RTLD_NOW binds every symbol the module needs at the load, so a module from another RDC
  // build fails here rather than at its first call of a missing symbol. RTLD_NODELETE keeps
  // it mapped after dlclose(): the threads that reap its helper process can outlive the handle.
  rdc_status_t status = lib_loader_.load("librdc_rocp.so", RTLD_NOW | RTLD_NODELETE);
  if (status != RDC_ST_OK) {
    RDC_LOG(RDC_ERROR, "Rocp related function will not work.");
    return;
  }

  // A symbol that does not load stays nullptr, and the calls that need it return
  // RDC_ST_FAIL_LOAD_MODULE; load_symbol() logs why.
  if (lib_loader_.load_symbol(&rdc_module_init_, "rdc_module_init") != RDC_ST_OK) {
    return;
  }

  status = rdc_module_init_(0);
  if (status != RDC_ST_OK) {
    if (status == RDC_ST_DISABLED_MODULE) {
      RDC_LOG(RDC_INFO, "Module: librdc_rocp.so is intentionally disabled!");
    } else {
      RDC_LOG(RDC_ERROR,
              "Fail to init librdc_rocp.so:" << rdc_status_string(status)
                                             << ". ROCP related function will not work.");
    }
    return;
  }

  lib_loader_.load_symbol(&rdc_module_destroy_, "rdc_module_destroy");
  lib_loader_.load_symbol(&telemetry_fields_query_, "rdc_telemetry_fields_query");
  lib_loader_.load_symbol(&telemetry_fields_value_get_, "rdc_telemetry_fields_value_get");
  lib_loader_.load_symbol(&telemetry_fields_watch_, "rdc_telemetry_fields_watch");
  lib_loader_.load_symbol(&telemetry_fields_unwatch_, "rdc_telemetry_fields_unwatch");
}

// Gives back the reference that the module's init took for this handle: the handles of the
// process share the module's profiler, and the last one to stop drops it. The destroy function is
// loaded only after an init that succeeded.
RdcRocpLib::~RdcRocpLib() {
  {
    // A handle that stops while it watches profiling fields gives its watch back first.
    std::lock_guard<std::mutex> lock(watched_mutex_);
    if (module_counts_this_handle_ && telemetry_fields_unwatch_ != nullptr) {
      rdc_gpu_field_t none = {};
      telemetry_fields_unwatch_(&none, 0);
      module_counts_this_handle_ = false;
    }
  }
  if (rdc_module_destroy_ != nullptr) {
    rdc_module_destroy_();
  }
}

// get support field ids
rdc_status_t RdcRocpLib::rdc_telemetry_fields_query(uint32_t field_ids[MAX_NUM_FIELDS],
                                                    uint32_t* field_count) {
  if (field_count == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }
  if (telemetry_fields_query_ == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  return telemetry_fields_query_(field_ids, field_count);
}

// Fetch
rdc_status_t RdcRocpLib::rdc_telemetry_fields_value_get(rdc_gpu_field_t* fields,
                                                        uint32_t fields_count,
                                                        rdc_field_value_f callback,
                                                        void* user_data) {
  if (fields == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }
  if (telemetry_fields_value_get_ == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  return telemetry_fields_value_get_(fields, fields_count, callback, user_data);
}

rdc_status_t RdcRocpLib::rdc_telemetry_fields_watch(rdc_gpu_field_t* fields,
                                                    uint32_t fields_count) {
  if (fields == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }
  if (telemetry_fields_watch_ == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  // The watch table passes all the profiling fields the handle watches to each watch.
  std::lock_guard<std::mutex> lock(watched_mutex_);
  watched_.clear();
  for (uint32_t i = 0; i < fields_count; i++) {
    watched_.insert({fields[i].gpu_index, fields[i].field_id});
  }
  if (!watched_.empty()) {
    if (module_counts_this_handle_) {
      return RDC_ST_OK;
    }
    module_counts_this_handle_ = true;
    return telemetry_fields_watch_(fields, fields_count);
  }
  // A watch of no profiling field ends the handle's watch, as the unwatch of its last one does.
  if (!module_counts_this_handle_ || telemetry_fields_unwatch_ == nullptr) {
    return RDC_ST_OK;
  }
  module_counts_this_handle_ = false;
  return telemetry_fields_unwatch_(fields, 0);
}

rdc_status_t RdcRocpLib::rdc_telemetry_fields_unwatch(rdc_gpu_field_t* fields,
                                                      uint32_t fields_count) {
  if (fields == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }
  if (telemetry_fields_unwatch_ == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  std::lock_guard<std::mutex> lock(watched_mutex_);
  for (uint32_t i = 0; i < fields_count; i++) {
    watched_.erase({fields[i].gpu_index, fields[i].field_id});
  }
  if (!watched_.empty() || !module_counts_this_handle_) {
    return RDC_ST_OK;
  }
  module_counts_this_handle_ = false;
  return telemetry_fields_unwatch_(fields, fields_count);
}

}  // namespace rdc
}  // namespace amd
