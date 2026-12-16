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
#include "rdc_lib/impl/RdcMetricFetcherImpl.h"

#include <assert.h>
#include <string.h>
#include <sys/time.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "common/rdc_capabilities.h"
#include "common/rdc_fields_supported.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

// Copies a string from AMD SMI into a field value: up to its first NUL, at most
// RDC_MAX_STR_LENGTH - 1 bytes, then a NUL.
template <size_t N>
static void copy_smi_string(char (&dest)[RDC_MAX_STR_LENGTH], const char (&src)[N]) {
  const size_t length = strnlen(src, std::min(N, sizeof(dest) - 1));
  memcpy(dest, src, length);
  dest[length] = '\0';
}

static const std::unordered_map<rdc_field_t, amdsmi_event_type_t> rdc_evnt_2_smi_field = {
    {RDC_EVNT_XGMI_0_NOP_TX, AMDSMI_EVNT_XGMI_0_NOP_TX},
    {RDC_EVNT_XGMI_0_REQ_TX, AMDSMI_EVNT_XGMI_0_REQUEST_TX},
    {RDC_EVNT_XGMI_0_RESP_TX, AMDSMI_EVNT_XGMI_0_RESPONSE_TX},
    {RDC_EVNT_XGMI_0_BEATS_TX, AMDSMI_EVNT_XGMI_0_BEATS_TX},
    {RDC_EVNT_XGMI_1_NOP_TX, AMDSMI_EVNT_XGMI_1_NOP_TX},
    {RDC_EVNT_XGMI_1_REQ_TX, AMDSMI_EVNT_XGMI_1_REQUEST_TX},
    {RDC_EVNT_XGMI_1_RESP_TX, AMDSMI_EVNT_XGMI_1_RESPONSE_TX},
    {RDC_EVNT_XGMI_1_BEATS_TX, AMDSMI_EVNT_XGMI_1_BEATS_TX},

    {RDC_EVNT_XGMI_0_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_0},
    {RDC_EVNT_XGMI_1_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_1},
    {RDC_EVNT_XGMI_2_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_2},
    {RDC_EVNT_XGMI_3_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_3},
    {RDC_EVNT_XGMI_4_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_4},
    {RDC_EVNT_XGMI_5_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_5},
};

// amd-smi reports a value it cannot read as the maximum of the value's type.
template <typename T>
static bool smi_not_available(T v) {
  static_assert(std::is_unsigned_v<T>, "amd-smi marks unsigned values only");
  return v == std::numeric_limits<T>::max();
}

// smi_not_available() for a uint32_t field amd-smi copies from a uint16_t value, such as a
// gpu_metrics field or the OAM ID: such a field can hold the uint16_t maximum, as older amd-smi
// did for power. Only for values that stay far below 65535: percentages, W, MHz, counts, IDs.
static bool smi_not_available_from_u16(uint32_t v) {
  return smi_not_available(v) || v == std::numeric_limits<uint16_t>::max();
}

// smi_not_available() for a uint64_t gpu_metrics field amd-smi copies from the driver's
// 32-bit one, such as the PCIe NAK counts: a value it cannot read is UINT32_MAX there.
static bool smi_not_available_from_u32(uint64_t v) {
  return smi_not_available(v) || v == std::numeric_limits<uint32_t>::max();
}

RdcMetricFetcherImpl::RdcMetricFetcherImpl() : task_started_(true) {
  // kick off another thread for async fetch
  updater_ = std::async(std::launch::async, [this]() {
    while (task_started_) {
      std::unique_lock<std::mutex> lk(task_mutex_);
      // Wait for tasks or stop signal
      cv_.wait(lk, [this] { return !updated_tasks_.empty() || !task_started_; });
      if (updated_tasks_.empty()) continue;

      // Get the tasks
      auto item = updated_tasks_.front();
      updated_tasks_.pop();
      // The task may take long time, release lock
      lk.unlock();

      // run task
      item.task(*this, item.field);
    }  // end while (task_started_)
  });
}

RdcMetricFetcherImpl::~RdcMetricFetcherImpl() {
  {
    // Under the worker's mutex, so a worker between its check and its wait cannot miss the
    // wake-up and block forever.
    std::lock_guard<std::mutex> lock(task_mutex_);
    task_started_ = false;
  }
  cv_.notify_all();
  // Join the worker before the members it uses are destroyed.
  if (updater_.valid()) {
    updater_.wait();
  }
}

uint64_t RdcMetricFetcherImpl::now() {
  // WHY does clang-format like to randomly add space after tv and then randomly remove it?
  // clang-format off
  struct timeval tv {};
  // clang-format on
  gettimeofday(&tv, nullptr);
  return static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
}

void RdcMetricFetcherImpl::get_ecc(uint32_t gpu_index, rdc_field_t field_id,
                                   rdc_field_value* value) {
  if (!value) {
    return;
  }
  amdsmi_status_t err = AMDSMI_STATUS_SUCCESS;
  amdsmi_ras_err_state_t err_state = AMDSMI_RAS_ERR_STATE_INVALID;

  amdsmi_processor_handle processor_handle = nullptr;
  err = get_processor_handle_from_id(gpu_index, &processor_handle);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;  // the GPU became unavailable since the caller looked it up
    return;
  }

  // because RDC already had an established order that is different from amd-smi : map blocks to
  // fields manually
  auto field_to_block_ = [](rdc_field_t field) -> amdsmi_gpu_block_t {
    switch (field) {
      case RDC_FI_ECC_SDMA_CE:
      case RDC_FI_ECC_SDMA_UE:
        return AMDSMI_GPU_BLOCK_SDMA;
      case RDC_FI_ECC_GFX_CE:
      case RDC_FI_ECC_GFX_UE:
        return AMDSMI_GPU_BLOCK_GFX;
      case RDC_FI_ECC_MMHUB_CE:
      case RDC_FI_ECC_MMHUB_UE:
        return AMDSMI_GPU_BLOCK_MMHUB;
      case RDC_FI_ECC_ATHUB_CE:
      case RDC_FI_ECC_ATHUB_UE:
        return AMDSMI_GPU_BLOCK_ATHUB;
      case RDC_FI_ECC_PCIE_BIF_CE:
      case RDC_FI_ECC_PCIE_BIF_UE:
        return AMDSMI_GPU_BLOCK_PCIE_BIF;
      case RDC_FI_ECC_HDP_CE:
      case RDC_FI_ECC_HDP_UE:
        return AMDSMI_GPU_BLOCK_HDP;
      case RDC_FI_ECC_XGMI_WAFL_CE:
      case RDC_FI_ECC_XGMI_WAFL_UE:
        return AMDSMI_GPU_BLOCK_XGMI_WAFL;
      case RDC_FI_ECC_DF_CE:
      case RDC_FI_ECC_DF_UE:
        return AMDSMI_GPU_BLOCK_DF;
      case RDC_FI_ECC_SMN_CE:
      case RDC_FI_ECC_SMN_UE:
        return AMDSMI_GPU_BLOCK_SMN;
      case RDC_FI_ECC_SEM_CE:
      case RDC_FI_ECC_SEM_UE:
        return AMDSMI_GPU_BLOCK_SEM;
      case RDC_FI_ECC_MP0_CE:
      case RDC_FI_ECC_MP0_UE:
        return AMDSMI_GPU_BLOCK_MP0;
      case RDC_FI_ECC_MP1_CE:
      case RDC_FI_ECC_MP1_UE:
        return AMDSMI_GPU_BLOCK_MP1;
      case RDC_FI_ECC_FUSE_CE:
      case RDC_FI_ECC_FUSE_UE:
        return AMDSMI_GPU_BLOCK_FUSE;
      case RDC_FI_ECC_UMC_CE:
      case RDC_FI_ECC_UMC_UE:
        return AMDSMI_GPU_BLOCK_UMC;
      case RDC_FI_ECC_MCA_CE:
      case RDC_FI_ECC_MCA_UE:
        return AMDSMI_GPU_BLOCK_MCA;
      case RDC_FI_ECC_VCN_CE:
      case RDC_FI_ECC_VCN_UE:
        return AMDSMI_GPU_BLOCK_VCN;
      case RDC_FI_ECC_JPEG_CE:
      case RDC_FI_ECC_JPEG_UE:
        return AMDSMI_GPU_BLOCK_JPEG;
      case RDC_FI_ECC_IH_CE:
      case RDC_FI_ECC_IH_UE:
        return AMDSMI_GPU_BLOCK_IH;
      case RDC_FI_ECC_MPIO_CE:
      case RDC_FI_ECC_MPIO_UE:
        return AMDSMI_GPU_BLOCK_MPIO;
      default:
        return AMDSMI_GPU_BLOCK_INVALID;
    }
  };

  const bool is_correctable = (field_id % 2 == 0);

  auto gpu_block = field_to_block_(field_id);
  if (gpu_block == AMDSMI_GPU_BLOCK_INVALID) {
    value->status = AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS;
    return;
  }

  err = amdsmi_get_gpu_ecc_status(processor_handle, gpu_block, &err_state);
  if (err != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_INFO, "Error in ecc status [" << gpu_block << "]:" << err);
    value->status = err;
    return;
  }

  amdsmi_error_count_t ec = {};
  err = amdsmi_get_gpu_ecc_count(processor_handle, gpu_block, &ec);
  if (err != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Error in ecc count [" << gpu_block << "]:" << err);
    value->status = err;
    return;
  }

  value->status = AMDSMI_STATUS_SUCCESS;
  value->type = INTEGER;
  if (is_correctable) {
    value->value.l_int = ec.correctable_count;
  } else {
    value->value.l_int = ec.uncorrectable_count;
  }
}

void RdcMetricFetcherImpl::get_afid(uint32_t gpu_index, rdc_field_value* value) {
  if (!value) {
    return;
  }

  value->type = STRING;

  amdsmi_processor_handle processor_handle = nullptr;
  amdsmi_status_t err = get_processor_handle_from_id(gpu_index, &processor_handle);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;
    return;
  }

  auto severity_str = [](amdsmi_cper_sev_t sev) -> const char* {
    switch (sev) {
      case AMDSMI_CPER_SEV_FATAL:
        return "FATAL";
      case AMDSMI_CPER_SEV_NON_FATAL_CORRECTED:
        return "CORRECTED";
      case AMDSMI_CPER_SEV_NON_FATAL_UNCORRECTED:
        return "UNCORRECTED";
      default:
        return "UNKNOWN";
    }
  };

  // Read CPER records straight from the driver ring; no manual folder/cursor setup needed.
  const uint32_t severity_mask = (1u << AMDSMI_CPER_SEV_FATAL) |
                                 (1u << AMDSMI_CPER_SEV_NON_FATAL_CORRECTED) |
                                 (1u << AMDSMI_CPER_SEV_NON_FATAL_UNCORRECTED);

  std::vector<char> cper_data(64 * 1024);
  uint64_t buf_size = cper_data.size();
  std::vector<amdsmi_cper_hdr_t*> cper_hdrs(256, nullptr);
  uint64_t entry_count = cper_hdrs.size();
  uint64_t cursor = 0;

  err = amdsmi_get_gpu_cper_entries(processor_handle, severity_mask, cper_data.data(), &buf_size,
                                    cper_hdrs.data(), &entry_count, &cursor);
  // MORE_DATA just means the buffers are full; the returned entries are still valid.
  if (err != AMDSMI_STATUS_SUCCESS && err != AMDSMI_STATUS_MORE_DATA) {
    RDC_LOG(RDC_INFO, "Error getting CPER entries for gpu " << gpu_index << ": " << err);
    value->status = err;
    return;
  }
  // No more entries than the headers buffer holds, whatever the library reports.
  entry_count = std::min<uint64_t>(entry_count, cper_hdrs.size());
  // The headers point into cper_data, of which the library wrote buf_size bytes.
  const uintptr_t data_begin = reinterpret_cast<uintptr_t>(cper_data.data());
  const uintptr_t data_end = data_begin + std::min<uint64_t>(buf_size, cper_data.size());

  std::string result;
  for (uint64_t i = 0; i < entry_count; ++i) {
    amdsmi_cper_hdr_t* hdr = cper_hdrs[i];
    const uintptr_t at = reinterpret_cast<uintptr_t>(hdr);
    if (at < data_begin || at >= data_end) {  // a null header too
      continue;
    }
    uint64_t afids[AMDSMI_MAX_NUMBER_OF_AFIDS_PER_RECORD] = {0};
    uint32_t num_afids = AMDSMI_MAX_NUMBER_OF_AFIDS_PER_RECORD;
    // AMD SMI checks the record's own length against the bytes from the record's start to the
    // end of the data it wrote, so it does not read a record that claims to run past them.
    amdsmi_status_t afid_err = amdsmi_get_afids_from_cper(
        reinterpret_cast<char*>(hdr), static_cast<uint32_t>(data_end - at), afids, &num_afids);
    if (afid_err != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    if (num_afids > AMDSMI_MAX_NUMBER_OF_AFIDS_PER_RECORD) {
      num_afids = AMDSMI_MAX_NUMBER_OF_AFIDS_PER_RECORD;
    }
    const char* sev = severity_str(hdr->error_severity);
    for (uint32_t a = 0; a < num_afids; ++a) {
      if (!result.empty()) {
        result += ",";
      }
      result += std::to_string(afids[a]);
      result += ":";
      result += sev;
    }
  }

  if (result.empty()) {
    result = "N/A";
  }
  snprintf(value->value.str, RDC_MAX_STR_LENGTH, "%s", result.c_str());
  value->status = AMDSMI_STATUS_SUCCESS;
}

void RdcMetricFetcherImpl::get_ecc_total(uint32_t gpu_index, rdc_field_t field_id,
                                         rdc_field_value* value) {
  amdsmi_status_t err = AMDSMI_STATUS_SUCCESS;
  uint64_t correctable_count = 0;
  uint64_t uncorrectable_count = 0;
  bool counted = false;  // a block reported its counts
  amdsmi_ras_err_state_t err_state = AMDSMI_RAS_ERR_STATE_INVALID;

  if (!value) {
    return;
  }
  amdsmi_processor_handle processor_handle = nullptr;
  err = get_processor_handle_from_id(gpu_index, &processor_handle);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;  // the GPU became unavailable since the caller looked it up
    return;
  }
  // amdsmi_gpu_block_t is a 64-bit flag enum; a 32-bit counter wraps to 0 and never exits.
  for (uint64_t b = AMDSMI_GPU_BLOCK_FIRST; b <= AMDSMI_GPU_BLOCK_LAST; b = b * 2) {
    err =
        amdsmi_get_gpu_ecc_status(processor_handle, static_cast<amdsmi_gpu_block_t>(b), &err_state);
    if (err != AMDSMI_STATUS_SUCCESS) {
      RDC_LOG(RDC_INFO, "Get the ecc Status error " << b << ":" << err);
      continue;
    }

    amdsmi_error_count_t ec = {};
    err = amdsmi_get_gpu_ecc_count(processor_handle, static_cast<amdsmi_gpu_block_t>(b), &ec);

    if (err == AMDSMI_STATUS_SUCCESS) {
      correctable_count += ec.correctable_count;
      uncorrectable_count += ec.uncorrectable_count;
      counted = true;
    }
  }

  // Without a count from any block, as on GPUs without ECC, report N/A rather than 0 errors.
  value->status = counted ? AMDSMI_STATUS_SUCCESS : AMDSMI_STATUS_NOT_SUPPORTED;
  value->type = INTEGER;
  if (field_id == RDC_FI_ECC_CORRECT_TOTAL) {
    value->value.l_int = correctable_count;
  }
  if (field_id == RDC_FI_ECC_UNCORRECT_TOTAL) {
    value->value.l_int = uncorrectable_count;
  }
}

void RdcMetricFetcherImpl::get_ecc_deferred(uint32_t gpu_index, rdc_field_t field_id,
                                            rdc_field_value* value) {
  if (!value) return;

  amdsmi_processor_handle processor_handle = nullptr;
  amdsmi_status_t err = get_processor_handle_from_id(gpu_index, &processor_handle);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;  // the GPU became unavailable since the caller looked it up
    return;
  }

  auto field_to_block_de = [](rdc_field_t field) -> amdsmi_gpu_block_t {
    switch (field) {
      case RDC_FI_ECC_SDMA_DE:
        return AMDSMI_GPU_BLOCK_SDMA;
      case RDC_FI_ECC_GFX_DE:
        return AMDSMI_GPU_BLOCK_GFX;
      case RDC_FI_ECC_MMHUB_DE:
        return AMDSMI_GPU_BLOCK_MMHUB;
      case RDC_FI_ECC_ATHUB_DE:
        return AMDSMI_GPU_BLOCK_ATHUB;
      case RDC_FI_ECC_PCIE_BIF_DE:
        return AMDSMI_GPU_BLOCK_PCIE_BIF;
      case RDC_FI_ECC_HDP_DE:
        return AMDSMI_GPU_BLOCK_HDP;
      case RDC_FI_ECC_XGMI_WAFL_DE:
        return AMDSMI_GPU_BLOCK_XGMI_WAFL;
      case RDC_FI_ECC_DF_DE:
        return AMDSMI_GPU_BLOCK_DF;
      case RDC_FI_ECC_SMN_DE:
        return AMDSMI_GPU_BLOCK_SMN;
      case RDC_FI_ECC_SEM_DE:
        return AMDSMI_GPU_BLOCK_SEM;
      case RDC_FI_ECC_MP0_DE:
        return AMDSMI_GPU_BLOCK_MP0;
      case RDC_FI_ECC_MP1_DE:
        return AMDSMI_GPU_BLOCK_MP1;
      case RDC_FI_ECC_FUSE_DE:
        return AMDSMI_GPU_BLOCK_FUSE;
      case RDC_FI_ECC_UMC_DE:
        return AMDSMI_GPU_BLOCK_UMC;
      case RDC_FI_ECC_MCA_DE:
        return AMDSMI_GPU_BLOCK_MCA;
      case RDC_FI_ECC_VCN_DE:
        return AMDSMI_GPU_BLOCK_VCN;
      case RDC_FI_ECC_JPEG_DE:
        return AMDSMI_GPU_BLOCK_JPEG;
      case RDC_FI_ECC_IH_DE:
        return AMDSMI_GPU_BLOCK_IH;
      case RDC_FI_ECC_MPIO_DE:
        return AMDSMI_GPU_BLOCK_MPIO;
      default:
        return AMDSMI_GPU_BLOCK_INVALID;
    }
  };

  auto gpu_block = field_to_block_de(field_id);
  if (gpu_block == AMDSMI_GPU_BLOCK_INVALID) {
    value->status = AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS;
    return;
  }

  amdsmi_ras_err_state_t err_state = AMDSMI_RAS_ERR_STATE_INVALID;
  err = amdsmi_get_gpu_ecc_status(processor_handle, gpu_block, &err_state);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;
    return;
  }

  amdsmi_error_count_t ec = {};
  err = amdsmi_get_gpu_ecc_count(processor_handle, gpu_block, &ec);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;
    return;
  }

  value->status = AMDSMI_STATUS_SUCCESS;
  value->type = INTEGER;
  value->value.l_int = ec.deferred_count;
}

void RdcMetricFetcherImpl::get_ecc_deferred_total(uint32_t gpu_index, rdc_field_value* value) {
  if (!value) return;

  amdsmi_processor_handle processor_handle = nullptr;
  amdsmi_status_t err = get_processor_handle_from_id(gpu_index, &processor_handle);
  if (err != AMDSMI_STATUS_SUCCESS) {
    value->status = err;  // the GPU became unavailable since the caller looked it up
    return;
  }

  uint64_t deferred_count = 0;
  bool counted = false;  // a block reported its counts
  // amdsmi_gpu_block_t is a 64-bit flag enum; a 32-bit counter wraps to 0 and never exits.
  for (uint64_t b = AMDSMI_GPU_BLOCK_FIRST; b <= AMDSMI_GPU_BLOCK_LAST; b = b * 2) {
    amdsmi_ras_err_state_t err_state = AMDSMI_RAS_ERR_STATE_INVALID;
    err =
        amdsmi_get_gpu_ecc_status(processor_handle, static_cast<amdsmi_gpu_block_t>(b), &err_state);
    if (err != AMDSMI_STATUS_SUCCESS) continue;

    amdsmi_error_count_t ec = {};
    err = amdsmi_get_gpu_ecc_count(processor_handle, static_cast<amdsmi_gpu_block_t>(b), &ec);
    if (err == AMDSMI_STATUS_SUCCESS) {
      deferred_count += ec.deferred_count;
      counted = true;
    }
  }

  value->status = counted ? AMDSMI_STATUS_SUCCESS : AMDSMI_STATUS_NOT_SUPPORTED;
  value->type = INTEGER;
  value->value.l_int = deferred_count;
}

bool RdcMetricFetcherImpl::async_get_pcie_throughput(uint32_t gpu_index, rdc_field_t field_id,
                                                     rdc_field_value* value) {
  if (!value) {
    return false;
  }

  do {
    std::lock_guard<std::mutex> guard(task_mutex_);
    auto metric = async_metrics_.find({gpu_index, field_id});
    if (metric != async_metrics_.end()) {
      if (now() < metric->second.last_time + metric->second.cache_ttl) {
        RDC_LOG(RDC_DEBUG,
                "Fetch " << gpu_index << ":" << field_id_string(field_id) << " from cache");
        value->status = metric->second.value.status;
        value->type = metric->second.value.type;
        value->value = metric->second.value.value;
        return false;
      }
    }

    // add to the async task queue
    MetricTask t;
    t.field = {gpu_index, field_id};
    t.task = &RdcMetricFetcherImpl::get_pcie_throughput;
    updated_tasks_.push(t);

    RDC_LOG(RDC_DEBUG,
            "Start async fetch " << gpu_index << ":" << field_id_string(field_id) << " to cache.");
  } while (0);
  cv_.notify_all();

  return true;
}

void RdcMetricFetcherImpl::get_pcie_throughput(const RdcFieldKey& key) {
  uint32_t gpu_index = key.first;
  uint64_t sent = 0, received = 0, max_pkt_sz = 0;
  amdsmi_status_t ret = AMDSMI_STATUS_INVAL;

  amdsmi_processor_handle processor_handle = nullptr;
  const amdsmi_status_t lookup = get_processor_handle_from_id(gpu_index, &processor_handle);

  // Return if the cache does not expire yet
  do {
    std::lock_guard<std::mutex> guard(task_mutex_);
    auto metric = async_metrics_.find(key);
    if (metric != async_metrics_.end() &&
        now() < metric->second.last_time + metric->second.cache_ttl) {
      return;
    }
  } while (0);

  // A GPU that cannot be found keeps the lookup's status, not that of a call made with a
  // null handle.
  ret = lookup != AMDSMI_STATUS_SUCCESS
            ? lookup
            : amdsmi_get_gpu_pci_throughput(processor_handle, &sent, &received, &max_pkt_sz);

  uint64_t curTime = now();
  MetricValue value{};
  value.cache_ttl = static_cast<long>(30) * 1000;  // cache 30 seconds
  value.value.type = INTEGER;
  do {
    std::lock_guard<std::mutex> guard(task_mutex_);
    // Create new cache entry it does not exist
    auto tx_metric = async_metrics_.find({gpu_index, RDC_FI_PCIE_TX});
    if (tx_metric == async_metrics_.end()) {
      tx_metric = async_metrics_.insert({{gpu_index, RDC_FI_PCIE_TX}, value}).first;
      tx_metric->second.value.field_id = RDC_FI_PCIE_TX;
    }
    auto rx_metric = async_metrics_.find({gpu_index, RDC_FI_PCIE_RX});
    if (rx_metric == async_metrics_.end()) {
      rx_metric = async_metrics_.insert({{gpu_index, RDC_FI_PCIE_RX}, value}).first;
      rx_metric->second.value.field_id = RDC_FI_PCIE_RX;
    }

    // Always update the status and last_time
    tx_metric->second.last_time = curTime;
    tx_metric->second.value.status = ret;
    tx_metric->second.value.ts = curTime;

    rx_metric->second.last_time = curTime;
    rx_metric->second.value.status = ret;
    rx_metric->second.value.ts = curTime;

    // A value, or "not supported", is kept for the cache's 30 seconds; another failure for a
    // second, so that it is read again soon, and the fetches until then (which queue a task
    // each while the entry is expired) do not each read it again.
    const uint64_t ttl = (ret == AMDSMI_STATUS_SUCCESS || ret == AMDSMI_STATUS_NOT_SUPPORTED)
                             ? value.cache_ttl
                             : 1000;
    tx_metric->second.cache_ttl = ttl;
    rx_metric->second.cache_ttl = ttl;

    if (ret == AMDSMI_STATUS_NOT_SUPPORTED) {
      RDC_LOG(RDC_ERROR, "PCIe throughput not supported on GPU " << gpu_index);
      return;
    }

    if (ret == AMDSMI_STATUS_SUCCESS) {
      rx_metric->second.value.value.l_int = received;
      tx_metric->second.value.value.l_int = sent;
      RDC_LOG(RDC_DEBUG, "Async updated " << gpu_index << ":"
                                          << "RDC_FI_PCIE_RX and RDC_FI_PCIE_TX to cache.");
    }
  } while (0);
}

rdc_status_t RdcMetricFetcherImpl::bulk_fetch_smi_fields(
    rdc_gpu_field_t* fields, uint32_t fields_count,
    std::vector<rdc_gpu_field_value_t>& results) {  // NOLINT
  const std::set<rdc_field_t> rdc_bulk_fields = {
      RDC_FI_GPU_CLOCK,                        // current_gfxclk * 1000000
      RDC_FI_MEMORY_TEMP,                      // temperature_mem
      RDC_FI_GPU_TEMP,                         // temperature_edge
      RDC_FI_POWER_USAGE,                      // average_socket_power
      RDC_FI_GPU_UTIL,                         // average_gfx_activity
      RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY,  // pcie_lc_perf_other_end_recovery
      RDC_FI_PCIE_NAK_SENT_COUNT_ACC,          // pcie_nak_sent_count_acc
      RDC_FI_PCIE_NAK_RCVD_COUNT_ACC           // pcie_nak_rcvd_count_acc
  };

  // Organize the fields per GPU. A partition's clock, activity and PCIe counts are left to
  // its own read (fetch_gpu_partition_field_()): gpu_metrics holds the whole GPU's.
  std::map<uint32_t, std::vector<rdc_field_t>> bulk_fields;
  for (uint32_t i = 0; i < fields_count; i++) {
    const rdc_field_t field_id = fields[i].field_id;
    const bool partition_reads_it = field_id == RDC_FI_GPU_CLOCK || field_id == RDC_FI_GPU_UTIL ||
                                    field_id == RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY ||
                                    field_id == RDC_FI_PCIE_NAK_SENT_COUNT_ACC ||
                                    field_id == RDC_FI_PCIE_NAK_RCVD_COUNT_ACC;
    if (partition_reads_it && rdc_get_info_from_entity_index(fields[i].gpu_index).entity_role ==
                                  RDC_DEVICE_ROLE_PARTITION_INSTANCE) {
      continue;
    }
    if (rdc_bulk_fields.find(field_id) != rdc_bulk_fields.end()) {
      bulk_fields[fields[i].gpu_index].push_back(field_id);
    }
  }

  // Call the amd_smi_lib API to bulk fetch the data
  auto cur_time = now();
  auto ite = bulk_fields.begin();
  for (; ite != bulk_fields.end(); ite++) {
    amdsmi_gpu_metrics_t gpu_metrics = {};
    amdsmi_processor_handle processor_handle = nullptr;
    if (get_processor_handle_from_id(ite->first, &processor_handle) != AMDSMI_STATUS_SUCCESS) {
      continue;  // an unavailable GPU: its fields are fetched one by one and read nothing
    }

    // A GPU whose metrics cannot be read now leaves its fields to the per-field fetch.
    if (amdsmi_get_gpu_metrics_info(processor_handle, &gpu_metrics) != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    for (uint32_t j = 0; j < ite->second.size(); j++) {
      auto field_id = ite->second[j];
      rdc_gpu_field_value_t value = {};
      value.gpu_index = ite->first;
      value.field_value.field_id = field_id;
      value.field_value.type = INTEGER;
      value.field_value.status = RDC_ST_OK;
      value.field_value.ts = cur_time;

      // A value amd-smi does not have is left out here, as for a power of 0, and fetched one
      // by one.
      switch (field_id) {
        case RDC_FI_GPU_CLOCK:  // current_gfxclk * 1000000
          if (smi_not_available(gpu_metrics.current_gfxclk)) continue;
          value.field_value.value.l_int =
              static_cast<int64_t>(gpu_metrics.current_gfxclk) * 1000000;
          break;
        case RDC_FI_MEMORY_TEMP:  // temperature_mem * 1000
          if (smi_not_available(gpu_metrics.temperature_mem)) continue;
          value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.temperature_mem) * 1000;
          break;
        case RDC_FI_GPU_TEMP:  // temperature_edge * 1000
          if (smi_not_available(gpu_metrics.temperature_edge)) continue;
          value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.temperature_edge) * 1000;
          break;
        case RDC_FI_POWER_USAGE:  // average_socket_power
          value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.average_socket_power);
          // Use current_socket_power if average_socket_power is not available
          if (value.field_value.value.l_int == std::numeric_limits<uint16_t>::max()) {
            RDC_LOG(RDC_DEBUG, "Bulk fetch "
                                   << value.gpu_index << ":"
                                   << "RDC_FI_POWER_USAGE fallback to current_socket_power.");
            value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.current_socket_power);
          }

          // Leave a power of 0 or one gpu_metrics cannot report (UINT16_MAX) to the
          // per-field fetch, which reads amdsmi_get_power_info() instead.
          if (value.field_value.value.l_int == 0 ||
              value.field_value.value.l_int == std::numeric_limits<uint16_t>::max()) {
            RDC_LOG(RDC_DEBUG, "Bulk fetch " << value.gpu_index << ":"
                                             << "RDC_FI_POWER_USAGE fallback to regular way.");
            continue;
          }
          value.field_value.value.l_int *= 1000000;
          break;
        case RDC_FI_GPU_UTIL:  // average_gfx_activity
          if (smi_not_available(gpu_metrics.average_gfx_activity)) continue;
          value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.average_gfx_activity);
          break;
        case RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY:
          if (smi_not_available_from_u32(gpu_metrics.pcie_lc_perf_other_end_recovery)) continue;
          value.field_value.value.l_int =
              static_cast<int64_t>(gpu_metrics.pcie_lc_perf_other_end_recovery);
          break;
        case RDC_FI_PCIE_NAK_SENT_COUNT_ACC:
          if (smi_not_available_from_u32(gpu_metrics.pcie_nak_sent_count_acc)) continue;
          value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.pcie_nak_sent_count_acc);
          break;
        case RDC_FI_PCIE_NAK_RCVD_COUNT_ACC:
          if (smi_not_available_from_u32(gpu_metrics.pcie_nak_rcvd_count_acc)) continue;
          value.field_value.value.l_int = static_cast<int64_t>(gpu_metrics.pcie_nak_rcvd_count_acc);
          break;
        default:
          value.field_value.status = RDC_ST_NOT_SUPPORTED;
          break;
      }
      if (value.field_value.status == RDC_ST_OK) {
        results.push_back(value);
      }
    }
  }

  return RDC_ST_OK;
}

constexpr double kGig = 1000000000.0;

static uint64_t sum_xgmi_read(const amdsmi_gpu_metrics_t& gpu_metrics) {
  uint64_t total = 0;
  const auto not_supported_metrics_data = std::numeric_limits<uint64_t>::max();
  for (unsigned long i : gpu_metrics.xgmi_read_data_acc) {
    if (i == not_supported_metrics_data) {
      continue;
    }
    total += i;
  }
  if (total == 0) {
    return not_supported_metrics_data;
  }
  return total;
}

static uint64_t sum_xgmi_write(const amdsmi_gpu_metrics_t& gpu_metrics) {
  uint64_t total = 0;
  const auto not_supported_metrics_data = std::numeric_limits<uint64_t>::max();
  for (unsigned long i : gpu_metrics.xgmi_write_data_acc) {
    if (i == not_supported_metrics_data) {
      continue;
    }
    total += i;
  }
  if (total == 0) {
    return not_supported_metrics_data;
  }
  return total;
}

std::shared_ptr<FieldSMIData> RdcMetricFetcherImpl::get_smi_data(RdcFieldKey key) {
  auto r_info = smi_data_.find(key);

  if (r_info != smi_data_.end()) {
    return r_info->second;
  }
  return nullptr;
}

rdc_status_t RdcMetricFetcherImpl::fetch_gpu_field_(uint32_t gpu_index, rdc_field_t field_id,
                                                    rdc_field_value* value,
                                                    amdsmi_processor_handle& processor_handle) {
  amdsmi_counter_value_t counter_val = {};
  amdsmi_status_t ret = AMDSMI_STATUS_INVAL;

  auto read_smi_counter = [&](void) {
    RdcFieldKey f_key(gpu_index, field_id);
    std::shared_ptr<FieldSMIData> smi_data = get_smi_data(f_key);
    if (smi_data == nullptr) {
      value->status = AMDSMI_STATUS_NOT_SUPPORTED;
      return;
    }

    value->status = amdsmi_gpu_read_counter(smi_data->evt_handle, &counter_val);
    // Only a read that succeeds gives a value.
    if (value->status != AMDSMI_STATUS_SUCCESS) {
      return;
    }
    value->value.l_int = counter_val.value;
    value->type = INTEGER;
  };

  auto read_gpu_metrics_uint64_t = [&]() {
    amdsmi_gpu_metrics_t gpu_metrics = {};
    value->status = amdsmi_get_gpu_metrics_info(processor_handle, &gpu_metrics);
    RDC_LOG(RDC_DEBUG, "Read the gpu metrics:" << value->status);
    if (value->status != AMDSMI_STATUS_SUCCESS) {
      return;
    }

    // Map a narrower field's "not available" maximum to uint64_t's maximum.
    auto widen = [](auto v) -> uint64_t {
      return smi_not_available(v) ? std::numeric_limits<uint64_t>::max() : v;
    };
    // amd-smi copies some fields from the driver's 32-bit ones: a value it cannot read is
    // UINT32_MAX in them.
    auto from_u32 = [](uint64_t v) -> uint64_t {
      return v == std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint64_t>::max() : v;
    };
    const std::unordered_map<rdc_field_t, uint64_t> rdc_field_to_gpu_metrics = {
        {RDC_FI_XGMI_0_READ_KB, gpu_metrics.xgmi_read_data_acc[0]},
        {RDC_FI_XGMI_1_READ_KB, gpu_metrics.xgmi_read_data_acc[1]},
        {RDC_FI_XGMI_2_READ_KB, gpu_metrics.xgmi_read_data_acc[2]},
        {RDC_FI_XGMI_3_READ_KB, gpu_metrics.xgmi_read_data_acc[3]},
        {RDC_FI_XGMI_4_READ_KB, gpu_metrics.xgmi_read_data_acc[4]},
        {RDC_FI_XGMI_5_READ_KB, gpu_metrics.xgmi_read_data_acc[5]},
        {RDC_FI_XGMI_6_READ_KB, gpu_metrics.xgmi_read_data_acc[6]},
        {RDC_FI_XGMI_7_READ_KB, gpu_metrics.xgmi_read_data_acc[7]},
        {RDC_FI_XGMI_TOTAL_READ_KB, sum_xgmi_read(gpu_metrics)},
        {RDC_FI_XGMI_0_WRITE_KB, gpu_metrics.xgmi_write_data_acc[0]},
        {RDC_FI_XGMI_1_WRITE_KB, gpu_metrics.xgmi_write_data_acc[1]},
        {RDC_FI_XGMI_2_WRITE_KB, gpu_metrics.xgmi_write_data_acc[2]},
        {RDC_FI_XGMI_3_WRITE_KB, gpu_metrics.xgmi_write_data_acc[3]},
        {RDC_FI_XGMI_4_WRITE_KB, gpu_metrics.xgmi_write_data_acc[4]},
        {RDC_FI_XGMI_5_WRITE_KB, gpu_metrics.xgmi_write_data_acc[5]},
        {RDC_FI_XGMI_6_WRITE_KB, gpu_metrics.xgmi_write_data_acc[6]},
        {RDC_FI_XGMI_7_WRITE_KB, gpu_metrics.xgmi_write_data_acc[7]},
        {RDC_FI_XGMI_TOTAL_WRITE_KB, sum_xgmi_write(gpu_metrics)},
        {RDC_FI_PCIE_BANDWIDTH, gpu_metrics.pcie_bandwidth_inst},
        {RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY,
         from_u32(gpu_metrics.pcie_lc_perf_other_end_recovery)},
        {RDC_FI_PCIE_NAK_RCVD_COUNT_ACC, from_u32(gpu_metrics.pcie_nak_rcvd_count_acc)},
        {RDC_FI_PCIE_NAK_SENT_COUNT_ACC, from_u32(gpu_metrics.pcie_nak_sent_count_acc)},
        {RDC_FI_GFX_ACTIVITY_ACC, from_u32(gpu_metrics.gfx_activity_acc)},
        {RDC_FI_MEM_ACTIVITY_ACC, from_u32(gpu_metrics.mem_activity_acc)},
        {RDC_FI_ACCUMULATION_COUNTER, from_u32(gpu_metrics.accumulation_counter)},
        {RDC_FI_GPU_GFX_BUSY_INST, widen(gpu_metrics.xcp_stats[0].gfx_busy_inst[0])},
        {RDC_FI_GPU_VCN_BUSY_INST, widen(gpu_metrics.xcp_stats[0].vcn_busy[0])},
        {RDC_FI_GPU_JPEG_BUSY_INST, widen(gpu_metrics.xcp_stats[0].jpeg_busy[0])},
    };

    // In gpu_metrics,the max value means not supported
    const auto not_supported_metrics_data = std::numeric_limits<uint64_t>::max();
    auto gpu_metrics_value_ite = rdc_field_to_gpu_metrics.find(field_id);
    if (gpu_metrics_value_ite != rdc_field_to_gpu_metrics.end()) {
      if (gpu_metrics_value_ite->second != not_supported_metrics_data) {
        value->value.l_int = gpu_metrics_value_ite->second;
        value->type = INTEGER;
        return;
      } else {
        RDC_LOG(RDC_DEBUG, "The gpu metrics return max value which indicate not supported:"
                               << gpu_metrics_value_ite->second);
      }
    }
    value->status = AMDSMI_STATUS_NOT_SUPPORTED;
  };

  switch (field_id) {
    case RDC_FI_GPU_MEMORY_USAGE: {
      uint64_t u64 = 0;
      value->status = amdsmi_get_gpu_memory_usage(processor_handle, AMDSMI_MEM_TYPE_VRAM, &u64);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(u64);
      }
      break;
    }
    case RDC_FI_GPU_MEMORY_TOTAL: {
      uint64_t u64 = 0;
      value->status = amdsmi_get_gpu_memory_total(processor_handle, AMDSMI_MEM_TYPE_VRAM, &u64);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(u64);
      }
      break;
    }
    case RDC_FI_GPU_MEMORY_ACTIVITY: {
      amdsmi_engine_usage_t engine_usage = {};
      value->status = amdsmi_get_gpu_activity(processor_handle, &engine_usage);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (smi_not_available_from_u16(engine_usage.umc_activity)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = static_cast<int64_t>(engine_usage.umc_activity);
        }
      }
      break;
    }
    case RDC_FI_GPU_MEMORY_MAX_BANDWIDTH: {
      amdsmi_vram_info_t vram_info = {};

      value->status = amdsmi_get_gpu_vram_info(processor_handle, &vram_info);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (smi_not_available(vram_info.vram_max_bandwidth)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = vram_info.vram_max_bandwidth;
        }
      }
      break;
    }
    case RDC_FI_GPU_MEMORY_CUR_BANDWIDTH: {
      amdsmi_gpu_metrics_t gpu_metrics = {};
      amdsmi_vram_info_t vram_info = {};
      value->type = INTEGER;

      // A single PMFW metrics snapshot provides both the instantaneous UMC
      // activity and the accumulator; amdsmi_get_gpu_activity() would fetch the
      // same snapshot internally, so query it once here.
      const amdsmi_status_t metrics_status =
          amdsmi_get_gpu_metrics_info(processor_handle, &gpu_metrics);

      // In gpu_metrics the max value of the type means "not supported".
      const uint16_t kU16NotSupported = std::numeric_limits<uint16_t>::max();
      const uint64_t kU64NotSupported = std::numeric_limits<uint64_t>::max();

      // Instantaneous UMC controller activity. On some ASICs this only reflects
      // compute-shader memory traffic and reads zero under DMA/copy traffic.
      double activity_pct = 0.0;
      bool have_activity = false;
      if (metrics_status == AMDSMI_STATUS_SUCCESS &&
          gpu_metrics.average_umc_activity != kU16NotSupported) {
        activity_pct = static_cast<double>(gpu_metrics.average_umc_activity);
        have_activity = true;
      }

      // Prefer the memory-activity accumulator when available: unlike the
      // instantaneous reading it also captures DMA/copy traffic. Track the
      // previous sample per GPU and derive a percentage from the accumulator
      // delta over firmware time (see derive_mem_activity_percent()).
      // The accumulator comes from a 32-bit driver field: UINT32_MAX means not available too.
      if (metrics_status == AMDSMI_STATUS_SUCCESS && gpu_metrics.firmware_timestamp != 0 &&
          gpu_metrics.firmware_timestamp != kU64NotSupported &&
          gpu_metrics.mem_activity_acc != kU64NotSupported &&
          gpu_metrics.mem_activity_acc != std::numeric_limits<uint32_t>::max()) {
        std::lock_guard<std::mutex> lock(mem_activity_mutex_);
        auto prev = mem_activity_cache_.find(gpu_index);
        const bool have_prev = prev != mem_activity_cache_.end();
        bool have_rate = false;
        activity_pct = derive_mem_activity_percent(
            activity_pct, have_prev, have_prev ? prev->second.mem_activity_acc : 0,
            have_prev ? prev->second.firmware_timestamp : 0, gpu_metrics.mem_activity_acc,
            gpu_metrics.firmware_timestamp, &have_rate);
        have_activity = have_activity || have_rate;
        // Only advance the cache with a newer firmware sample: the metrics read
        // happens before the lock, so concurrent fetches can take the lock out of
        // firmware-timestamp order and would otherwise cache an older sample last.
        if (!have_prev || gpu_metrics.firmware_timestamp > prev->second.firmware_timestamp) {
          mem_activity_cache_[gpu_index] = {gpu_metrics.mem_activity_acc,
                                            gpu_metrics.firmware_timestamp};
        }
      }

      const amdsmi_status_t vram_status = amdsmi_get_gpu_vram_info(processor_handle, &vram_info);
      // A maximum bandwidth that AMD SMI cannot read (UINT64_MAX) gives no bandwidth either.
      const bool have_max_bandwidth =
          vram_status == AMDSMI_STATUS_SUCCESS && !smi_not_available(vram_info.vram_max_bandwidth);
      // Report a bandwidth only when both reads succeeded; otherwise leave a zero
      // value (not a bare activity percentage) and surface the failing status.
      value->value.l_int =
          have_max_bandwidth
              ? static_cast<int64_t>(activity_pct * vram_info.vram_max_bandwidth / 100.0)
              : 0;
      // Don't mask a metrics-fetch failure with vram-info success.
      value->status = (metrics_status != AMDSMI_STATUS_SUCCESS) ? metrics_status : vram_status;
      if (value->status == AMDSMI_STATUS_SUCCESS && (!have_activity || !have_max_bandwidth)) {
        value->status = AMDSMI_STATUS_NOT_SUPPORTED;
      }
      break;
    }
    case RDC_FI_GPU_MEMORY_FREE: {
      uint64_t total = 0, used = 0;
      value->status = amdsmi_get_gpu_memory_total(processor_handle, AMDSMI_MEM_TYPE_VRAM, &total);
      if (value->status != AMDSMI_STATUS_SUCCESS) break;
      value->status = amdsmi_get_gpu_memory_usage(processor_handle, AMDSMI_MEM_TYPE_VRAM, &used);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(total - used);
      }
      break;
    }
    case RDC_FI_GPU_VIS_VRAM_TOTAL:
    case RDC_FI_GPU_VIS_VRAM_USED:
    case RDC_FI_GPU_VIS_VRAM_FREE: {
      uint64_t total = 0, used = 0;
      value->status =
          amdsmi_get_gpu_memory_total(processor_handle, AMDSMI_MEM_TYPE_VIS_VRAM, &total);
      if (value->status != AMDSMI_STATUS_SUCCESS) break;
      value->status =
          amdsmi_get_gpu_memory_usage(processor_handle, AMDSMI_MEM_TYPE_VIS_VRAM, &used);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (field_id == RDC_FI_GPU_VIS_VRAM_TOTAL)
          value->value.l_int = static_cast<int64_t>(total);
        else if (field_id == RDC_FI_GPU_VIS_VRAM_USED)
          value->value.l_int = static_cast<int64_t>(used);
        else
          value->value.l_int = static_cast<int64_t>(total - used);
      }
      break;
    }
    case RDC_FI_GPU_GTT_TOTAL:
    case RDC_FI_GPU_GTT_USED:
    case RDC_FI_GPU_GTT_FREE: {
      uint64_t total = 0, used = 0;
      value->status = amdsmi_get_gpu_memory_total(processor_handle, AMDSMI_MEM_TYPE_GTT, &total);
      if (value->status != AMDSMI_STATUS_SUCCESS) break;
      value->status = amdsmi_get_gpu_memory_usage(processor_handle, AMDSMI_MEM_TYPE_GTT, &used);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (field_id == RDC_FI_GPU_GTT_TOTAL)
          value->value.l_int = static_cast<int64_t>(total);
        else if (field_id == RDC_FI_GPU_GTT_USED)
          value->value.l_int = static_cast<int64_t>(used);
        else
          value->value.l_int = static_cast<int64_t>(total - used);
      }
      break;
    }
    case RDC_FI_PCIE_SPEED:
    case RDC_FI_PCIE_MAX_SPEED:
    case RDC_FI_PCIE_REPLAY_ROLLOVER:
    case RDC_FI_PCIE_BANDWIDTH_BIDIR: {
      amdsmi_pcie_info_t pcie_info = {};
      value->status = amdsmi_get_pcie_info(processor_handle, &pcie_info);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        uint64_t raw = 0;
        if (field_id == RDC_FI_PCIE_SPEED)
          raw = pcie_info.pcie_metric.pcie_speed;
        else if (field_id == RDC_FI_PCIE_MAX_SPEED)
          raw = pcie_info.pcie_static.max_pcie_speed;
        else if (field_id == RDC_FI_PCIE_REPLAY_ROLLOVER)
          raw = pcie_info.pcie_metric.pcie_replay_roll_over_count;
        else
          raw = pcie_info.pcie_metric.pcie_bandwidth;
        // Max value means not supported
        if (raw == std::numeric_limits<uint32_t>::max() ||
            raw == std::numeric_limits<uint64_t>::max()) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = static_cast<int64_t>(raw);
        }
      }
      break;
    }
    case RDC_FI_GPU_COUNT:  // answered by fetch_smi_field() before any GPU lookup
      break;
    case RDC_FI_GPU_PARTITION_COUNT: {
      // Only some drivers fill the gpu_metrics partition count (none that publish
      // gpu_metrics v1.9), so take the count from the GPU's partition profile, as
      // rdci discovery does.
      uint16_t num_partitions = 0;
      value->status = get_num_partition(gpu_index, &num_partitions);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(num_partitions);
      }
    } break;
    case RDC_FI_KFD_ID: {
      amdsmi_kfd_info_t kfd_info = {};
      value->status = amdsmi_get_gpu_kfd_info(processor_handle, &kfd_info);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(kfd_info.kfd_id);
      }
    } break;
    case RDC_FI_POWER_USAGE: {
      amdsmi_power_info_t power_info = {};
      value->status = amdsmi_get_power_info(processor_handle, &power_info);
      value->type = INTEGER;
      if (value->status != AMDSMI_STATUS_SUCCESS) {
        RDC_LOG(RDC_ERROR, "amdsmi_get_power_info failed!");
        break;
      }

      // amd-smi reports a power it cannot read as UINT32_MAX; older releases
      // reported UINT16_MAX.
      auto power_available = [](uint32_t watts) {
        return watts != std::numeric_limits<uint32_t>::max() &&
               watts != std::numeric_limits<uint16_t>::max();
      };

      // Use current_socket_power if average_socket_power is not available
      if (power_available(power_info.average_socket_power)) {
        RDC_LOG(RDC_DEBUG, "AMDSMI: using average_socket_power");
        value->value.l_int = static_cast<int64_t>(power_info.average_socket_power) * 1000 * 1000;
        break;
      }

      if (power_available(power_info.current_socket_power)) {
        RDC_LOG(RDC_DEBUG, "AMDSMI: using current_socket_power");
        value->value.l_int = static_cast<int64_t>(power_info.current_socket_power) * 1000 * 1000;
        break;
      }

      value->status = AMDSMI_STATUS_NOT_SUPPORTED;
      RDC_LOG(RDC_ERROR, "AMDSMI: cannot get POWER_USAGE");
      return RDC_ST_NO_DATA;
    }
    case RDC_FI_GPU_ENERGY: {
      uint64_t energy_accumulator = 0;
      float counter_resolution = 0;
      uint64_t timestamp = 0;
      value->status = amdsmi_get_energy_count(processor_handle, &energy_accumulator,
                                              &counter_resolution, &timestamp);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        // counter_resolution is in micro Joules per counter tick
        value->value.l_int =
            static_cast<int64_t>(static_cast<double>(energy_accumulator) * counter_resolution);
      }
      break;
    }
    case RDC_FI_GPU_CLOCK:
    case RDC_FI_MEM_CLOCK: {
      amdsmi_clk_type_t clk_type = AMDSMI_CLK_TYPE_SYS;
      if (field_id == RDC_FI_MEM_CLOCK) {
        clk_type = AMDSMI_CLK_TYPE_MEM;
      }
      amdsmi_frequencies_t f = {};
      value->status = amdsmi_get_clk_freq(processor_handle, clk_type, &f);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        // current is UINT32_MAX when no level is current, as for a power-gated clock domain.
        if (f.current < f.num_supported && f.current < AMDSMI_MAX_NUM_FREQUENCIES) {
          value->value.l_int = static_cast<int64_t>(f.frequency[f.current]);
        } else {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        }
      }
      break;
    }
    case RDC_FI_GPU_CLOCK_MIN:
    case RDC_FI_GPU_CLOCK_MAX: {
      amdsmi_clk_info_t clk_info = {};
      value->status = amdsmi_get_clock_info(processor_handle, AMDSMI_CLK_TYPE_SYS, &clk_info);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (field_id == RDC_FI_GPU_CLOCK_MIN)
          value->value.l_int = static_cast<int64_t>(clk_info.min_clk) * 1000000;
        else
          value->value.l_int = static_cast<int64_t>(clk_info.max_clk) * 1000000;
      }
      break;
    }
    case RDC_FI_SOC_CLOCK:
    case RDC_FI_VCLK0:
    case RDC_FI_DCLK0: {
      amdsmi_clk_type_t clk_type = AMDSMI_CLK_TYPE_SOC;
      if (field_id == RDC_FI_VCLK0) clk_type = AMDSMI_CLK_TYPE_VCLK0;
      if (field_id == RDC_FI_DCLK0) clk_type = AMDSMI_CLK_TYPE_DCLK0;
      amdsmi_clk_info_t clk_info = {};
      value->status = amdsmi_get_clock_info(processor_handle, clk_type, &clk_info);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (smi_not_available_from_u16(clk_info.clk)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = static_cast<int64_t>(clk_info.clk) * 1000000;
        }
      }
      break;
    }
    case RDC_FI_GPU_UTIL: {
      amdsmi_engine_usage_t engine_usage = {};
      value->status = amdsmi_get_gpu_activity(processor_handle, &engine_usage);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (smi_not_available_from_u16(engine_usage.gfx_activity)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = static_cast<int64_t>(engine_usage.gfx_activity);
        }
      }
      break;
    }
    case RDC_FI_DEV_NAME: {
      // source values from asic_info
      amdsmi_asic_info_t asic_info = {};
      value->status = amdsmi_get_gpu_asic_info(processor_handle, &asic_info);
      value->type = STRING;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        copy_smi_string(value->value.str, asic_info.market_name);
      }
      break;
    }
    case RDC_FI_GPU_TEMP:
    case RDC_FI_MEMORY_TEMP:
    case RDC_FI_GPU_JUNCTION_TEMP: {
      int64_t i64 = 0;
      amdsmi_temperature_type_t sensor_type = AMDSMI_TEMPERATURE_TYPE_EDGE;
      if (field_id == RDC_FI_MEMORY_TEMP) {
        sensor_type = AMDSMI_TEMPERATURE_TYPE_VRAM;
      } else if (field_id == RDC_FI_GPU_JUNCTION_TEMP) {
        sensor_type = AMDSMI_TEMPERATURE_TYPE_JUNCTION;
      }
      value->status =
          amdsmi_get_temp_metric(processor_handle, sensor_type, AMDSMI_TEMP_CURRENT, &i64);

      // fallback to hotspot temperature as some card may not have edge temperature.
      if (sensor_type == AMDSMI_TEMPERATURE_TYPE_EDGE &&
          value->status == AMDSMI_STATUS_NOT_SUPPORTED) {
        sensor_type = AMDSMI_TEMPERATURE_TYPE_JUNCTION;
        value->status =
            amdsmi_get_temp_metric(processor_handle, sensor_type, AMDSMI_TEMP_CURRENT, &i64);
      }

      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = i64 * 1000;
      }
      break;
    }
    case RDC_FI_GPU_PAGE_RETRIED: {
      uint32_t num_pages = 0;
      value->status = amdsmi_get_gpu_bad_page_info(processor_handle, &num_pages, nullptr);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = num_pages;
      }
      break;
    }
    case RDC_FI_OAM_ID:
    case RDC_FI_DEV_ID:
    case RDC_FI_REV_ID:
    case RDC_FI_TARGET_GRAPHICS_VERSION:
    case RDC_FI_NUM_OF_COMPUTE_UNITS:
    case RDC_FI_UUID: {
      amdsmi_asic_info_t asic_info = {};
      value->status = amdsmi_get_gpu_asic_info(processor_handle, &asic_info);
      value->type = INTEGER;
      if (value->status != AMDSMI_STATUS_SUCCESS) {
        break;
      }
      if (field_id == RDC_FI_OAM_ID) {
        // amd-smi reports a GPU without an OAM ID, such as a partition other than the first of
        // its GPU, as UINT32_MAX; older amd-smi, whose oam_id was a uint16_t, as 0xFFFF.
        if (smi_not_available_from_u16(asic_info.oam_id)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = asic_info.oam_id;
        }
      } else if (field_id == RDC_FI_DEV_ID) {
        // amd-smi reports a device ID that it cannot read as UINT64_MAX.
        if (asic_info.device_id == 0xFFFFFFFFFFFFFFFF) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = asic_info.device_id;
        }
      } else if (field_id == RDC_FI_REV_ID) {
        value->value.l_int = asic_info.rev_id;
      } else if (field_id == RDC_FI_TARGET_GRAPHICS_VERSION) {
        if (asic_info.target_graphics_version == 0xFFFFFFFFFFFFFFFF) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = asic_info.target_graphics_version;
        }
      } else if (field_id == RDC_FI_NUM_OF_COMPUTE_UNITS) {
        if (asic_info.num_of_compute_units == 0xFFFFFFFF) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = asic_info.num_of_compute_units;
        }
      } else if (field_id == RDC_FI_UUID) {
        value->type = STRING;
        copy_smi_string(value->value.str, asic_info.asic_serial);
      } else {
        // this should never happen as all fields are handled above
        RDC_LOG(RDC_ERROR, "Unexpected field id: " << field_id);
        value->status = AMDSMI_STATUS_INPUT_OUT_OF_BOUNDS;
      }
      break;
    }
    case RDC_FI_GPU_MM_ENC_UTIL: {
      value->status = AMDSMI_STATUS_NOT_SUPPORTED;
      RDC_LOG(RDC_ERROR, "AMDSMI Not Supported: cannot get MM_ENC_ACTIVITY");
      return RDC_ST_NO_DATA;
    }
    case RDC_FI_GPU_MM_DEC_UTIL: {
      constexpr uint32_t kUTILIZATION_COUNTERS(1);
      amdsmi_utilization_counter_t utilization_counters[kUTILIZATION_COUNTERS] = {};
      utilization_counters[0].type = AMDSMI_COARSE_DECODER_ACTIVITY;
      uint64_t timestamp = 0;

      value->status = amdsmi_get_utilization_count(processor_handle, utilization_counters,
                                                   kUTILIZATION_COUNTERS, &timestamp);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(utilization_counters[0].value);
      }
      break;
    }
    case RDC_FI_ECC_CORRECT_TOTAL:
    case RDC_FI_ECC_UNCORRECT_TOTAL:
      get_ecc_total(gpu_index, field_id, value);
      break;
    case RDC_FI_ECC_SDMA_CE:
    case RDC_FI_ECC_SDMA_UE:
    case RDC_FI_ECC_GFX_CE:
    case RDC_FI_ECC_GFX_UE:
    case RDC_FI_ECC_MMHUB_CE:
    case RDC_FI_ECC_MMHUB_UE:
    case RDC_FI_ECC_ATHUB_CE:
    case RDC_FI_ECC_ATHUB_UE:
    case RDC_FI_ECC_PCIE_BIF_CE:
    case RDC_FI_ECC_PCIE_BIF_UE:
    case RDC_FI_ECC_HDP_CE:
    case RDC_FI_ECC_HDP_UE:
    case RDC_FI_ECC_XGMI_WAFL_CE:
    case RDC_FI_ECC_XGMI_WAFL_UE:
    case RDC_FI_ECC_DF_CE:
    case RDC_FI_ECC_DF_UE:
    case RDC_FI_ECC_SMN_CE:
    case RDC_FI_ECC_SMN_UE:
    case RDC_FI_ECC_SEM_CE:
    case RDC_FI_ECC_SEM_UE:
    case RDC_FI_ECC_MP0_CE:
    case RDC_FI_ECC_MP0_UE:
    case RDC_FI_ECC_MP1_CE:
    case RDC_FI_ECC_MP1_UE:
    case RDC_FI_ECC_FUSE_CE:
    case RDC_FI_ECC_FUSE_UE:
    case RDC_FI_ECC_UMC_CE:
    case RDC_FI_ECC_UMC_UE:
    case RDC_FI_ECC_MCA_CE:
    case RDC_FI_ECC_MCA_UE:
    case RDC_FI_ECC_VCN_CE:
    case RDC_FI_ECC_VCN_UE:
    case RDC_FI_ECC_JPEG_CE:
    case RDC_FI_ECC_JPEG_UE:
    case RDC_FI_ECC_IH_CE:
    case RDC_FI_ECC_IH_UE:
    case RDC_FI_ECC_MPIO_CE:
    case RDC_FI_ECC_MPIO_UE:
      get_ecc(gpu_index, field_id, value);
      break;
    case RDC_FI_ECC_SDMA_DE:
    case RDC_FI_ECC_GFX_DE:
    case RDC_FI_ECC_MMHUB_DE:
    case RDC_FI_ECC_ATHUB_DE:
    case RDC_FI_ECC_PCIE_BIF_DE:
    case RDC_FI_ECC_HDP_DE:
    case RDC_FI_ECC_XGMI_WAFL_DE:
    case RDC_FI_ECC_DF_DE:
    case RDC_FI_ECC_SMN_DE:
    case RDC_FI_ECC_SEM_DE:
    case RDC_FI_ECC_MP0_DE:
    case RDC_FI_ECC_MP1_DE:
    case RDC_FI_ECC_FUSE_DE:
    case RDC_FI_ECC_UMC_DE:
    case RDC_FI_ECC_MCA_DE:
    case RDC_FI_ECC_VCN_DE:
    case RDC_FI_ECC_JPEG_DE:
    case RDC_FI_ECC_IH_DE:
    case RDC_FI_ECC_MPIO_DE:
      get_ecc_deferred(gpu_index, field_id, value);
      break;
    case RDC_FI_ECC_DEFERRED_TOTAL:
      get_ecc_deferred_total(gpu_index, value);
      break;
    case RDC_FI_AFID:
      get_afid(gpu_index, value);
      break;
    case RDC_FI_PCIE_TX:
    case RDC_FI_PCIE_RX:
      async_fetching = async_get_pcie_throughput(gpu_index, field_id, value);
      break;
    case RDC_EVNT_XGMI_0_NOP_TX:
    case RDC_EVNT_XGMI_0_REQ_TX:
    case RDC_EVNT_XGMI_0_RESP_TX:
    case RDC_EVNT_XGMI_0_BEATS_TX:
    case RDC_EVNT_XGMI_1_NOP_TX:
    case RDC_EVNT_XGMI_1_REQ_TX:
    case RDC_EVNT_XGMI_1_RESP_TX:
    case RDC_EVNT_XGMI_1_BEATS_TX:
      read_smi_counter();
      break;
    case RDC_EVNT_XGMI_0_THRPUT:
    case RDC_EVNT_XGMI_1_THRPUT:
    case RDC_EVNT_XGMI_2_THRPUT:
    case RDC_EVNT_XGMI_3_THRPUT:
    case RDC_EVNT_XGMI_4_THRPUT:
    case RDC_EVNT_XGMI_5_THRPUT: {
      double coll_time_sec = 0;
      read_smi_counter();
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (counter_val.time_running > 0) {
          coll_time_sec = static_cast<double>(counter_val.time_running) / kGig;
          value->value.l_int = (value->value.l_int * 32) / coll_time_sec;
        } else {
          value->value.l_int = 0;
        }
      }
      break;
    }
    case RDC_FI_XGMI_0_READ_KB:
    case RDC_FI_XGMI_1_READ_KB:
    case RDC_FI_XGMI_2_READ_KB:
    case RDC_FI_XGMI_3_READ_KB:
    case RDC_FI_XGMI_4_READ_KB:
    case RDC_FI_XGMI_5_READ_KB:
    case RDC_FI_XGMI_6_READ_KB:
    case RDC_FI_XGMI_7_READ_KB:
    case RDC_FI_XGMI_TOTAL_READ_KB:
    case RDC_FI_XGMI_0_WRITE_KB:
    case RDC_FI_XGMI_1_WRITE_KB:
    case RDC_FI_XGMI_2_WRITE_KB:
    case RDC_FI_XGMI_3_WRITE_KB:
    case RDC_FI_XGMI_4_WRITE_KB:
    case RDC_FI_XGMI_5_WRITE_KB:
    case RDC_FI_XGMI_6_WRITE_KB:
    case RDC_FI_XGMI_7_WRITE_KB:
    case RDC_FI_XGMI_TOTAL_WRITE_KB:
    case RDC_FI_PCIE_BANDWIDTH:
    case RDC_FI_PCIE_LC_PERF_OTHER_END_RECOVERY:
    case RDC_FI_PCIE_NAK_RCVD_COUNT_ACC:
    case RDC_FI_PCIE_NAK_SENT_COUNT_ACC:
    case RDC_FI_GFX_ACTIVITY_ACC:
    case RDC_FI_MEM_ACTIVITY_ACC:
    case RDC_FI_ACCUMULATION_COUNTER:
    case RDC_FI_GPU_GFX_BUSY_INST:
    case RDC_FI_GPU_VCN_BUSY_INST:
    case RDC_FI_GPU_JPEG_BUSY_INST:
      read_gpu_metrics_uint64_t();
      break;
    case RDC_HEALTH_XGMI_ERROR: {
      amdsmi_xgmi_status_t xgmi_status = AMDSMI_XGMI_STATUS_NO_ERRORS;
      ret = amdsmi_gpu_xgmi_error_status(processor_handle, &xgmi_status);
      value->status = ret;
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(xgmi_status);
      }
      break;
    }
    case RDC_HEALTH_PCIE_REPLAY_COUNT: {
      amdsmi_pcie_info_t pcie_info = {};
      ret = amdsmi_get_pcie_info(processor_handle, &pcie_info);
      value->status = ret;
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (smi_not_available(pcie_info.pcie_metric.pcie_replay_count)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = static_cast<int64_t>(pcie_info.pcie_metric.pcie_replay_count);
        }
      }
      break;
    }
    case RDC_HEALTH_RETIRED_PAGE_NUM:
    case RDC_HEALTH_PENDING_PAGE_NUM: {
      uint32_t num_pages = 0;
      ret = amdsmi_get_gpu_bad_page_info(processor_handle, &num_pages, nullptr);
      if (AMDSMI_STATUS_SUCCESS != ret) {
        value->status = ret;
        break;
      }

      value->type = INTEGER;

      if (RDC_HEALTH_RETIRED_PAGE_NUM == field_id) {
        value->status = AMDSMI_STATUS_SUCCESS;
        value->value.l_int = static_cast<int64_t>(num_pages);
        break;
      }

      // RDC_HEALTH_PENDING_PAGE_NUM: count pages pending retirement. When there are no
      // bad pages (num_pages == 0) the count is simply 0; report it as a valid value
      // instead of leaving the default NOT_SUPPORTED status, which surfaced as N/A.
      uint64_t pending_page_num = 0;
      if (0 < num_pages) {
        std::vector<amdsmi_retired_page_record_t> bad_page_info(num_pages);
        ret = amdsmi_get_gpu_bad_page_info(processor_handle, &num_pages, bad_page_info.data());
        if (AMDSMI_STATUS_SUCCESS != ret) {
          value->status = ret;
          break;
        }
        pending_page_num = count_pending_bad_pages(bad_page_info.data(), num_pages);
      }

      value->status = AMDSMI_STATUS_SUCCESS;
      value->value.l_int = static_cast<int64_t>(pending_page_num);
      break;
    }
    case RDC_HEALTH_RETIRED_PAGE_LIMIT: {
      uint32_t retired_page_threshold = 0;
      ret = amdsmi_get_gpu_bad_page_threshold(processor_handle, &retired_page_threshold);
      value->status = ret;
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(retired_page_threshold);
      }
      break;
    }
    case RDC_HEALTH_EEPROM_CONFIG_VALID: {
      ret = amdsmi_gpu_validate_ras_eeprom(processor_handle);
      value->type = INTEGER;
      // 1 if the EEPROM is valid, 0 if AMD SMI finds it corrupted; any other error is a failure
      // to check.
      value->value.l_int = (ret == AMDSMI_STATUS_SUCCESS) ? 1 : 0;
      value->status = ret == AMDSMI_STATUS_CORRUPTED_EEPROM ? AMDSMI_STATUS_SUCCESS : ret;
      break;
    }
    case RDC_HEALTH_POWER_THROTTLE_TIME:
    case RDC_HEALTH_THERMAL_THROTTLE_TIME:
    case RDC_HEALTH_VIOLATION_COUNTER:
    case RDC_HEALTH_PROCHOT_RESIDENCY_ACC:
    case RDC_HEALTH_PROCHOT_RESIDENCY_PCT:
    case RDC_HEALTH_PPT_RESIDENCY_PCT:
    case RDC_HEALTH_SOCKET_THRM_ACC:
    case RDC_HEALTH_SOCKET_THRM_PCT:
    case RDC_HEALTH_VR_THRM_ACC:
    case RDC_HEALTH_VR_THRM_PCT:
    case RDC_HEALTH_HBM_THRM_ACC:
    case RDC_HEALTH_HBM_THRM_PCT:
    case RDC_HEALTH_GFX_CLK_LMT_PWR_ACC:
    case RDC_HEALTH_GFX_CLK_LMT_PWR_PCT:
    case RDC_HEALTH_GFX_CLK_LMT_THM_ACC:
    case RDC_HEALTH_GFX_CLK_LMT_THM_PCT:
    case RDC_HEALTH_LOW_UTIL_ACC:
    case RDC_HEALTH_LOW_UTIL_PCT:
    case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC:
    case RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT: {
      amdsmi_violation_status_t violation_status = {};
      ret = amdsmi_get_violation_status(processor_handle, &violation_status);
      value->status = ret;
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        // amd-smi reports a counter the GPU does not provide as UINT64_MAX.
        uint64_t raw = std::numeric_limits<uint64_t>::max();
        switch (field_id) {
          case RDC_HEALTH_POWER_THROTTLE_TIME:
            raw = violation_status.acc_ppt_pwr;
            break;
          case RDC_HEALTH_THERMAL_THROTTLE_TIME:
          case RDC_HEALTH_SOCKET_THRM_ACC:  // alias — same underlying acc_socket_thrm counter
            raw = violation_status.acc_socket_thrm;
            break;
          case RDC_HEALTH_VIOLATION_COUNTER:
            raw = violation_status.acc_counter;
            break;
          case RDC_HEALTH_PROCHOT_RESIDENCY_ACC:
            raw = violation_status.acc_prochot_thrm;
            break;
          case RDC_HEALTH_PROCHOT_RESIDENCY_PCT:
            raw = violation_status.per_prochot_thrm;
            break;
          case RDC_HEALTH_PPT_RESIDENCY_PCT:
            raw = violation_status.per_ppt_pwr;
            break;
          case RDC_HEALTH_SOCKET_THRM_PCT:
            raw = violation_status.per_socket_thrm;
            break;
          case RDC_HEALTH_VR_THRM_ACC:
            raw = violation_status.acc_vr_thrm;
            break;
          case RDC_HEALTH_VR_THRM_PCT:
            raw = violation_status.per_vr_thrm;
            break;
          case RDC_HEALTH_HBM_THRM_ACC:
            raw = violation_status.acc_hbm_thrm;
            break;
          case RDC_HEALTH_HBM_THRM_PCT:
            raw = violation_status.per_hbm_thrm;
            break;
          case RDC_HEALTH_GFX_CLK_LMT_PWR_ACC:
          case RDC_HEALTH_GFX_CLK_LMT_PWR_PCT:
          case RDC_HEALTH_GFX_CLK_LMT_THM_ACC:
          case RDC_HEALTH_GFX_CLK_LMT_THM_PCT:
          case RDC_HEALTH_LOW_UTIL_ACC:
          case RDC_HEALTH_LOW_UTIL_PCT:
          case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC:
          case RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT: {
            // Driver 1.8 XCP/XCC fields
            switch (field_id) {
              case RDC_HEALTH_GFX_CLK_LMT_PWR_ACC:
                raw = violation_status.acc_gfx_clk_below_host_limit_pwr[0][0];
                break;
              case RDC_HEALTH_GFX_CLK_LMT_PWR_PCT:
                raw = violation_status.per_gfx_clk_below_host_limit_pwr[0][0];
                break;
              case RDC_HEALTH_GFX_CLK_LMT_THM_ACC:
                raw = violation_status.acc_gfx_clk_below_host_limit_thm[0][0];
                break;
              case RDC_HEALTH_GFX_CLK_LMT_THM_PCT:
                raw = violation_status.per_gfx_clk_below_host_limit_thm[0][0];
                break;
              case RDC_HEALTH_LOW_UTIL_ACC:
                raw = violation_status.acc_low_utilization[0][0];
                break;
              case RDC_HEALTH_LOW_UTIL_PCT:
                raw = violation_status.per_low_utilization[0][0];
                break;
              case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC:
                raw = violation_status.acc_gfx_clk_below_host_limit_total[0][0];
                break;
              case RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT:
                raw = violation_status.per_gfx_clk_below_host_limit_total[0][0];
                break;
              default:
                break;
            }
            break;
          }
          default:
            break;
        }
        if (smi_not_available(raw)) {
          value->status = AMDSMI_STATUS_NOT_SUPPORTED;
        } else {
          value->value.l_int = static_cast<int64_t>(raw);
        }
      }
      break;
    }
    case RDC_FI_GPU_BUSY_PERCENT: {
      uint32_t gpu_busy_percent = 0;
      ret = amdsmi_get_gpu_busy_percent(processor_handle, &gpu_busy_percent);
      value->status = ret;
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(gpu_busy_percent);
      }
      break;
    }
    default:
      break;
  }
  return Smi2RdcError(static_cast<amdsmi_status_t>(value->status));
}

rdc_status_t RdcMetricFetcherImpl::fetch_gpu_partition_field_(uint32_t gpu_index,
                                                              rdc_field_t field_id,
                                                              rdc_field_value* value) {
  rdc_entity_info_t info = rdc_get_info_from_entity_index(gpu_index);
  // Every exit leaves the AMD SMI status of its result in the value, which
  // fetch_smi_field() converts.
  auto fail = [value](amdsmi_status_t smi) {
    value->status = smi;
    return Smi2RdcError(smi);
  };
  uint16_t num_partitions = 0;
  // Pass the full entity index so get_num_partition resolves the correct socket for CPX
  // partition instances (info.device_index alone is only the socket index).
  amdsmi_status_t st = get_num_partition(gpu_index, &num_partitions);
  if (st != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Failed to get partition info for device " << info.device_index);
    return fail(st);
  }
  // A partition exists while its GPU reads more partitions than its index. When
  // the count cannot be read, the GPU counts as one partition
  // (get_num_partition()): the partitions past it read nothing, and partition 0
  // is the whole GPU.
  if (info.instance_index >= num_partitions) {
    return fail(AMDSMI_STATUS_NO_DATA);
  }

  // gpu_metrics needs the socket-primary (whole-GPU) handle; xcp_stats[] is indexed by
  // partition via info.instance_index below. Encode an instance-0 socket-path entity so the
  // socket dispatch picks procs[0] (passing info.device_index raw would hit the wrong CPX GPU).
  rdc_entity_info_t socket_primary_info = info;
  socket_primary_info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
  socket_primary_info.instance_index = 0;
  uint32_t socket_primary_index = rdc_get_entity_index_from_info(socket_primary_info);
  amdsmi_processor_handle processor_handle = {};
  amdsmi_status_t ret = get_processor_handle_from_id(socket_primary_index, &processor_handle);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Cannot get processor handle for device " << info.device_index);
    return fail(ret);
  }

  amdsmi_gpu_metrics_t gpu_metrics = {};
  ret = amdsmi_get_gpu_metrics_info(processor_handle, &gpu_metrics);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Failed to get GPU metrics info for partition " << info.instance_index);
    return fail(ret);
  }

  switch (field_id) {
    case RDC_FI_GPU_CLOCK: {
      const uint16_t* clock_array = gpu_metrics.current_gfxclks;
      std::vector<uint16_t> valid_clocks;
      // TODO: extract mapping to separate function
      valid_clocks.reserve(AMDSMI_MAX_NUM_GFX_CLKS);
      for (uint32_t i = 0; i < AMDSMI_MAX_NUM_GFX_CLKS; i++) {
        uint16_t clk = clock_array[i];
        // 0 MHz is a reading; only UINT16_MAX marks a clock that is not there.
        if (!smi_not_available(clk)) {
          valid_clocks.push_back(clk);
        }
      }
      uint32_t vc = static_cast<uint32_t>(valid_clocks.size());
      uint32_t pCount = static_cast<uint32_t>(num_partitions);
      uint32_t partIdx = info.instance_index;
      // The partition count can drop to the partition's index or below while it
      // is watched (a profile read that is not supported reports one partition),
      // and with fewer valid clocks than partitions a partition has no share.
      // Past this check, chunk_size is at least 1.
      if (partIdx >= pCount || vc < pCount) {
        RDC_LOG(RDC_ERROR, "No valid clocks for partition " << partIdx << " of " << pCount);
        return fail(AMDSMI_STATUS_NO_DATA);
      }

      // Each partition averages its share of the valid clocks, in order: one each when
      // there are as many valid clocks as partitions. The clocks past the last whole
      // share count for no partition.
      uint32_t chunk_size = vc / pCount;
      uint32_t start_idx = partIdx * chunk_size;
      uint32_t end_idx = start_idx + chunk_size;

      // Average partition clocks
      uint64_t sum = 0;
      for (uint32_t i = start_idx; i < end_idx; i++) {
        sum += valid_clocks[i];
      }
      uint64_t avg_clock = sum / chunk_size;

      value->value.l_int = avg_clock * 1000000;
      value->type = INTEGER;
      value->status = AMDSMI_STATUS_SUCCESS;
      return RDC_ST_OK;
    }
    case RDC_FI_GPU_UTIL: {
      uint32_t p = info.instance_index;
      if (p >= AMDSMI_MAX_NUM_XCP) {
        return fail(AMDSMI_STATUS_NO_DATA);
      }
      const amdsmi_gpu_xcp_metrics_t& xcp = gpu_metrics.xcp_stats[p];

      uint64_t sum = 0;
      uint32_t count = 0;
      for (unsigned int busy : xcp.gfx_busy_inst) {
        if (busy != UINT32_MAX) {
          sum += busy;
          count++;
        }
      }
      if (count == 0) {
        return fail(AMDSMI_STATUS_NO_DATA);
      }
      uint64_t avg_busy = sum / count;
      value->value.l_int = avg_busy;
      value->type = INTEGER;
      value->status = AMDSMI_STATUS_SUCCESS;
      return RDC_ST_OK;
    }
    case RDC_FI_GPU_MM_DEC_UTIL: {
      uint32_t p = info.instance_index;
      if (p >= AMDSMI_MAX_NUM_XCP) {
        return fail(AMDSMI_STATUS_NO_DATA);
      }
      const amdsmi_gpu_xcp_metrics_t& xcp = gpu_metrics.xcp_stats[p];

      uint64_t sum = 0;
      uint32_t count = 0;
      for (unsigned short vcn : xcp.vcn_busy) {
        if (vcn != UINT16_MAX) {
          sum += vcn;
          count++;
        }
      }
      if (count == 0) {
        return fail(AMDSMI_STATUS_NO_DATA);
      }
      uint64_t avg_decode = sum / count;
      value->value.l_int = avg_decode;
      value->type = INTEGER;
      value->status = AMDSMI_STATUS_SUCCESS;
      return RDC_ST_OK;
    }
    case RDC_FI_GPU_MEMORY_USAGE: {
      // Use the partition-specific handle for memory queries
      amdsmi_processor_handle part_handle = {};
      ret = get_processor_handle_from_id(gpu_index, &part_handle);
      if (ret != AMDSMI_STATUS_SUCCESS) {
        return fail(ret);
      }
      uint64_t u64 = 0;
      ret = amdsmi_get_gpu_memory_usage(part_handle, AMDSMI_MEM_TYPE_VRAM, &u64);
      value->type = INTEGER;
      value->status = ret;
      if (ret == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(u64);
      }
      return ret == AMDSMI_STATUS_SUCCESS ? RDC_ST_OK : Smi2RdcError(ret);
    }
    case RDC_FI_GPU_MEMORY_TOTAL: {
      amdsmi_processor_handle part_handle = {};
      ret = get_processor_handle_from_id(gpu_index, &part_handle);
      if (ret != AMDSMI_STATUS_SUCCESS) {
        return fail(ret);
      }
      uint64_t u64 = 0;
      ret = amdsmi_get_gpu_memory_total(part_handle, AMDSMI_MEM_TYPE_VRAM, &u64);
      value->type = INTEGER;
      value->status = ret;
      if (ret == AMDSMI_STATUS_SUCCESS) {
        // Partition 0 (primary handle) reports whole-GPU total.
        // Correct to per-partition by dividing by num_partitions.
        if (info.instance_index == 0 && num_partitions > 1) {
          u64 /= num_partitions;
        }
        value->value.l_int = static_cast<int64_t>(u64);
      }
      return ret == AMDSMI_STATUS_SUCCESS ? RDC_ST_OK : Smi2RdcError(ret);
    }
    default:
      // All other fields => N/A for partition IN AMDSMI
      return fail(AMDSMI_STATUS_NOT_SUPPORTED);
      break;
  }
}

#ifdef ENABLE_ESMI_LIB
rdc_status_t RdcMetricFetcherImpl::fetch_cpu_field_(uint32_t gpu_index, rdc_field_t field_id,
                                                    rdc_field_value* value) {
  amdsmi_processor_handle processor_handle = {};
  amdsmi_status_t ret = get_processor_handle_from_id(gpu_index, &processor_handle);

  if (ret != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Cannot get processor handle for CPU " << gpu_index);
    return Smi2RdcError(ret);
  }

  processor_type_t processor_type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
  ret = amdsmi_get_processor_type(processor_handle, &processor_type);

  if (ret != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Cannot get processor type for CPU " << gpu_index);
    return Smi2RdcError(ret);
  }

  RDC_LOG(RDC_DEBUG, "Processor type for CPU " << gpu_index << ": " << processor_type);

  // Initialize common values
  value->field_id = field_id;
  value->ts = now();

  switch (field_id) {
    case RDC_FI_CPU_MODEL: {
      amdsmi_cpu_info_t cpu_info = {};
      value->status = amdsmi_get_cpu_model_name(processor_handle, &cpu_info);
      value->type = STRING;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        // Use the actual CPU model name from AMD SMI
        snprintf(value->value.str, sizeof(value->value.str), "%s", cpu_info.model_name);
      }
      break;
    }
    case RDC_FI_CPU_SKT_ENERGY: {
      uint64_t energy = 0;
      value->status = amdsmi_get_cpu_socket_energy(processor_handle, &energy);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(energy);
      }
      break;
    }
    case RDC_FI_CPU_HSMP_DRIVER_VERSION: {
      amdsmi_hsmp_driver_version_t hsmp_driver_ver = {};
      value->status = amdsmi_get_cpu_hsmp_driver_version(processor_handle, &hsmp_driver_ver);
      value->type = STRING;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        snprintf(value->value.str, sizeof(value->value.str), "%u.%u", hsmp_driver_ver.major,
                 hsmp_driver_ver.minor);
      }
      break;
    }
    case RDC_FI_CPU_SMU_FW_VERSION: {
      amdsmi_smu_fw_version_t smu_fw = {};
      value->status = amdsmi_get_cpu_smu_fw_version(processor_handle, &smu_fw);
      value->type = STRING;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        snprintf(value->value.str, sizeof(value->value.str), "%u.%u.%u", smu_fw.major, smu_fw.minor,
                 smu_fw.debug);
      }
      break;
    }
    case RDC_FI_CPU_HSMP_PROTO_VERSION: {
      uint32_t proto_ver = 0;
      value->status = amdsmi_get_cpu_hsmp_proto_ver(processor_handle, &proto_ver);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(proto_ver);
      }
      break;
    }
    case RDC_FI_CPU_FCLK_FREQUENCY:
    case RDC_FI_CPU_MCLK_FREQUENCY: {
      uint32_t fclk = 0, mclk = 0;
      value->status = amdsmi_get_cpu_fclk_mclk(processor_handle, &fclk, &mclk);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (field_id == RDC_FI_CPU_FCLK_FREQUENCY) {
          value->value.l_int = static_cast<int64_t>(fclk);
        } else {
          value->value.l_int = static_cast<int64_t>(mclk);
        }
      }
      break;
    }
    case RDC_FI_CPU_CCLK_LIMIT: {
      uint32_t cclk = 0;
      value->status = amdsmi_get_cpu_cclk_limit(processor_handle, &cclk);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(cclk);
      }
      break;
    }
    case RDC_FI_CPU_SKT_ACTIVE_FREQ_LIMIT:
    case RDC_FI_CPU_SKT_FREQ_LIMIT_SRC: {
      uint16_t freq = 0;
      char* src_type = nullptr;
      value->status =
          amdsmi_get_cpu_socket_current_active_freq_limit(processor_handle, &freq, &src_type);
      if (field_id == RDC_FI_CPU_SKT_ACTIVE_FREQ_LIMIT) {
        value->type = INTEGER;
        if (value->status == AMDSMI_STATUS_SUCCESS) {
          value->value.l_int = static_cast<int64_t>(freq);
        }
      } else {
        value->type = STRING;
        if (value->status == AMDSMI_STATUS_SUCCESS && src_type != nullptr) {
          strncpy(value->value.str, src_type, sizeof(value->value.str) - 1);
          value->value.str[sizeof(value->value.str) - 1] = '\0';
        }
      }
      break;
    }
    case RDC_FI_CPU_SKT_FREQ_RANGE_MAX:
    case RDC_FI_CPU_SKT_FREQ_RANGE_MIN: {
      uint16_t fmax = 0, fmin = 0;
      value->status = amdsmi_get_cpu_socket_freq_range(processor_handle, &fmax, &fmin);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        if (field_id == RDC_FI_CPU_SKT_FREQ_RANGE_MAX) {
          value->value.l_int = static_cast<int64_t>(fmax);
        } else {
          value->value.l_int = static_cast<int64_t>(fmin);
        }
      }
      break;
    }
    case RDC_FI_CPU_SKT_C0_RESIDENCY: {
      uint32_t c0_residency = 0;
      value->status = amdsmi_get_cpu_socket_c0_residency(processor_handle, &c0_residency);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(c0_residency);
      }
      break;
    }
    case RDC_FI_CPU_SKT_LCLK_DPM_LEVEL: {
      uint8_t nbio_id = 0;
      amdsmi_dpm_level_t nbio = {};
      value->status = amdsmi_get_cpu_socket_lclk_dpm_level(processor_handle, nbio_id, &nbio);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(nbio.max_dpm_level);
      }
      break;
    }
    case RDC_FI_CPU_FAMILY: {
      uint32_t cpu_family = 0;
      value->status = amdsmi_get_cpu_family(&cpu_family);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(cpu_family);
      }
      break;
    }
    case RDC_FI_CPU_MODEL_ID: {
      uint32_t cpu_model = 0;
      value->status = amdsmi_get_cpu_model(&cpu_model);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(cpu_model);
      }
      break;
    }
    case RDC_FI_CPU_CORES_PER_SKT: {
      uint32_t sock_count = 0;
      amdsmi_status_t ret_count = amdsmi_get_cpu_socket_count(&sock_count);
      if (ret_count == AMDSMI_STATUS_SUCCESS && sock_count > 0) {
        std::vector<amdsmi_sock_info_t> soc_info(sock_count);
        value->status = amdsmi_get_cpu_cores_per_socket(sock_count, soc_info.data());
        value->type = INTEGER;
        if (value->status == AMDSMI_STATUS_SUCCESS) {
          // Return cores for the first socket or specific socket based on processor_handle
          value->value.l_int = static_cast<int64_t>(soc_info[0].cores_per_socket);
        }
      } else {
        value->status = ret_count;
      }
      break;
    }
    case RDC_FI_CPU_SKT_COUNT: {
      uint32_t sock_count = 0;
      value->status = amdsmi_get_cpu_socket_count(&sock_count);
      value->type = INTEGER;
      if (value->status == AMDSMI_STATUS_SUCCESS) {
        value->value.l_int = static_cast<int64_t>(sock_count);
      }
      break;
    }

    default:
      value->status = AMDSMI_STATUS_NOT_SUPPORTED;
      RDC_LOG(RDC_DEBUG, "CPU field " << field_id << " not supported");
      break;
  }

  return Smi2RdcError(static_cast<amdsmi_status_t>(value->status));
}
#endif  // ENABLE_ESMI_LIB

rdc_status_t RdcMetricFetcherImpl::fetch_smi_field(uint32_t gpu_index, rdc_field_t field_id,
                                                   rdc_field_value* value) {
  if (!value) {
    return RDC_ST_BAD_PARAMETER;
  }
  const rdc_status_t status = read_smi_field_(gpu_index, field_id, value);
  // The read works with AMD SMI statuses. The value leaves with the RDC status of its
  // result (rdc.h), converted here and nowhere else.
  value->status = Smi2RdcError(static_cast<amdsmi_status_t>(value->status));
  return status;
}

rdc_status_t RdcMetricFetcherImpl::read_smi_field_(uint32_t gpu_index, rdc_field_t field_id,
                                                   rdc_field_value* value) {
  // A defined value on every path, the early returns included: an integer 0, not
  // available, with no timestamp before the dispatch by device type (RdcSmiLib
  // drops a value whose fetch returned before that).
  *value = {};
  value->field_id = field_id;
  value->type = INTEGER;
  value->status = AMDSMI_STATUS_NOT_SUPPORTED;

  amdsmi_processor_handle processor_handle = {};
  rdc_status_t status = RDC_ST_UNKNOWN_ERROR;
  rdc_entity_info_t info = rdc_get_info_from_entity_index(gpu_index);

  if (field_id == RDC_FI_GPU_COUNT) {
    // A property of the table, not of a GPU, so GPU 0 being unavailable does not matter. With
    // no GPU, the lookup below fails as for any field.
    std::shared_ptr<const GpuHandleTable> table = get_flat_gpu_table();
    if (!table->empty()) {
      value->ts = now();
      value->field_id = field_id;
      value->type = INTEGER;
      value->status = AMDSMI_STATUS_SUCCESS;
      value->value.l_int = static_cast<int64_t>(table->size());
      return RDC_ST_OK;
    }
  }

  // Pass the full entity index, not info.device_index, so the flat/socket dispatch stays
  // correct for CPU, physical-GPU, and partition entities (matters in CPX).
  amdsmi_status_t ret = get_processor_handle_from_id(gpu_index, &processor_handle);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    std::string info_str;
    if (info.entity_role == RDC_DEVICE_ROLE_PARTITION_INSTANCE) {
      info_str =
          "g" + std::to_string(info.device_index) + "." + std::to_string(info.instance_index);
    } else {
      info_str = std::to_string(info.device_index);
    }
    // An unavailable GPU, or a partition instance of one, was logged once, when it became
    // unavailable; every field it is asked for fails the same way.
    bool unavailable = ret == AMDSMI_STATUS_NOT_FOUND;
    RDC_LOG(unavailable ? RDC_DEBUG : RDC_ERROR,
            "Failed to get processor handle for device " << info_str << " error: " << ret);
    value->status = ret;
    return Smi2RdcError(ret);
  }

  // Check if this is a CPU field being requested
  bool is_cpu_field = ((field_id >= RDC_FI_CPU_FIRST) && (field_id <= RDC_FI_CPU_LAST));

  // If it's a CPU field, validate device type or determine it automatically
  if (is_cpu_field) {
    // Check if device type is already set correctly
    if (info.device_type != RDC_DEVICE_TYPE_CPU) {
      // Try to determine if this is actually a CPU device
      // In a more complete implementation, you would query the processor type here
      processor_type_t processor_type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
      amdsmi_status_t type_ret = amdsmi_get_processor_type(processor_handle, &processor_type);

      if (type_ret == AMDSMI_STATUS_SUCCESS && processor_type == AMDSMI_PROCESSOR_TYPE_AMD_CPU) {
        RDC_LOG(RDC_DEBUG, "Auto-detected CPU device for index " << gpu_index);
        info.device_type = RDC_DEVICE_TYPE_CPU;
      } else {
        RDC_LOG(RDC_ERROR, "CPU field " << field_id_string(field_id)
                                        << " requested for non-CPU device " << gpu_index
                                        << " (type: " << info.device_type << ")");
        return RDC_ST_NOT_SUPPORTED;
      }
    }
  }

  if (is_field_valid(field_id) == false) {
    RDC_LOG(RDC_ERROR, "Fail to fetch field " << field_id << " which is not supported");
    return RDC_ST_NOT_SUPPORTED;
  }

  // A device type that nothing below reads from returns before the timestamp.
  if (info.device_type != RDC_DEVICE_TYPE_CPU &&
      info.entity_role != RDC_DEVICE_ROLE_PARTITION_INSTANCE &&
      info.device_type != RDC_DEVICE_TYPE_GPU) {
    RDC_LOG(RDC_ERROR, "Unsupported device type for fetching field: " << field_id_string(field_id));
    return RDC_ST_NOT_SUPPORTED;
  }

  value->ts = now();
  if (info.device_type == RDC_DEVICE_TYPE_CPU) {
// don't care about partition for CPUs
#ifdef ENABLE_ESMI_LIB
    status = fetch_cpu_field_(gpu_index, field_id, value);
#else
    status = RDC_ST_NOT_SUPPORTED;
#endif
  } else if (info.entity_role == RDC_DEVICE_ROLE_PARTITION_INSTANCE) {
    status = fetch_gpu_partition_field_(gpu_index, field_id, value);
  } else {
    status = fetch_gpu_field_(gpu_index, field_id, value, processor_handle);
  }

  if (status != RDC_ST_OK) {
    RDC_LOG(RDC_ERROR, "Fetch status is not ok error: " << status);
  }

  int64_t latency = now() - value->ts;
  if (value->status != AMDSMI_STATUS_SUCCESS) {
    if (async_fetching) {  //!< Async fetching is not an error
      RDC_LOG(RDC_DEBUG, "Async fetch " << field_id_string(field_id));
    } else {
      RDC_LOG(RDC_ERROR, "Fail to fetch " << gpu_index << ":" << field_id_string(field_id)
                                          << " with AMD SMI status " << value->status
                                          << ", latency " << latency);
    }
  } else if (value->type == INTEGER) {
    RDC_LOG(RDC_DEBUG, "Fetch " << gpu_index << ":" << field_id_string(field_id) << ":"
                                << value->value.l_int << ", latency " << latency);
  } else if (value->type == DOUBLE) {
    RDC_LOG(RDC_DEBUG, "Fetch " << gpu_index << ":" << field_id_string(field_id) << ":"
                                << value->value.dbl << ", latency " << latency);
  } else if (value->type == STRING) {
    RDC_LOG(RDC_DEBUG, "Fetch " << gpu_index << ":" << field_id_string(field_id) << ":"
                                << value->value.str << ", latency " << latency);
  }

  return value->status == AMDSMI_STATUS_SUCCESS ? RDC_ST_OK : RDC_ST_SMI_ERROR;
}

// Stops an event counter if it started, and destroys it, also when it did not stop. Logs
// each call that fails; returns the stop's failure, else the destroy's.
static amdsmi_status_t release_smi_counter(amdsmi_event_handle_t handle, bool started) {
  amdsmi_status_t stopped = AMDSMI_STATUS_SUCCESS;
  if (started) {
    stopped = amdsmi_gpu_control_counter(handle, AMDSMI_CNTR_CMD_STOP, nullptr);
    if (stopped != AMDSMI_STATUS_SUCCESS) {
      RDC_LOG(RDC_ERROR, "Error in stopping event counter: " << Smi2RdcError(stopped));
    }
  }
  const amdsmi_status_t destroyed = amdsmi_gpu_destroy_counter(handle);
  if (destroyed != AMDSMI_STATUS_SUCCESS) {
    RDC_LOG(RDC_ERROR, "Error in destroying event counter: " << Smi2RdcError(destroyed));
  }
  return stopped != AMDSMI_STATUS_SUCCESS ? stopped : destroyed;
}

static rdc_status_t init_smi_counter(RdcFieldKey fk, amdsmi_event_group_t grp,
                                     amdsmi_event_handle_t* handle) {
  amdsmi_status_t ret = AMDSMI_STATUS_INVAL;
  uint32_t counters_available = 0;
  uint32_t dv_ind = fk.first;
  rdc_field_t f = fk.second;

  if (handle == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }

  amdsmi_processor_handle processor_handle = nullptr;
  ret = get_processor_handle_from_id(dv_ind, &processor_handle);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return Smi2RdcError(ret);
  }

  ret = amdsmi_gpu_counter_group_supported(processor_handle, grp);

  if (ret != AMDSMI_STATUS_SUCCESS) {
    return Smi2RdcError(ret);
  }

  ret = amdsmi_get_gpu_available_counters(processor_handle, grp, &counters_available);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return Smi2RdcError(ret);
  }
  if (counters_available == 0) {
    return RDC_ST_INSUFF_RESOURCES;
  }

  amdsmi_event_type_t evt = rdc_evnt_2_smi_field.at(f);

  // Temporarily get DAC capability
  ScopedCapability sc(CAP_DAC_OVERRIDE, CAP_EFFECTIVE);

  if (sc.error()) {
    RDC_LOG(RDC_ERROR, "Failed to acquire required capabilities. Errno " << sc.error());
    return RDC_ST_PERM_ERROR;
  }

  ret = amdsmi_gpu_create_counter(processor_handle, evt, handle);
  if (ret != AMDSMI_STATUS_SUCCESS) {
    return Smi2RdcError(ret);
  }

  ret = amdsmi_gpu_control_counter(*handle, AMDSMI_CNTR_CMD_START, nullptr);

  // Release DAC capability
  sc.Relinquish();

  rdc_status_t result = Smi2RdcError(ret);
  if (sc.error()) {
    RDC_LOG(RDC_ERROR, "Failed to relinquish capabilities. Errno " << sc.error());
    result = RDC_ST_PERM_ERROR;
  }
  if (result != RDC_ST_OK) {
    // The caller keeps no handle of a counter that failed: stop it if it started, and
    // destroy it.
    release_smi_counter(*handle, ret == AMDSMI_STATUS_SUCCESS);
  }
  return result;
}

rdc_status_t RdcMetricFetcherImpl::delete_smi_handle(RdcFieldKey fk) {
  switch (fk.second) {
    case RDC_EVNT_XGMI_0_NOP_TX:
    case RDC_EVNT_XGMI_0_REQ_TX:
    case RDC_EVNT_XGMI_0_RESP_TX:
    case RDC_EVNT_XGMI_0_BEATS_TX:
    case RDC_EVNT_XGMI_1_NOP_TX:
    case RDC_EVNT_XGMI_1_REQ_TX:
    case RDC_EVNT_XGMI_1_RESP_TX:
    case RDC_EVNT_XGMI_1_BEATS_TX:
    case RDC_EVNT_XGMI_0_THRPUT:
    case RDC_EVNT_XGMI_1_THRPUT:
    case RDC_EVNT_XGMI_2_THRPUT:
    case RDC_EVNT_XGMI_3_THRPUT:
    case RDC_EVNT_XGMI_4_THRPUT:
    case RDC_EVNT_XGMI_5_THRPUT: {
      amdsmi_event_handle_t h = 0L;
      if (smi_data_.find(fk) == smi_data_.end()) {
        return RDC_ST_OK;  // no counter to stop
      }

      h = smi_data_[fk]->evt_handle;
      smi_data_.erase(fk);

      // Stop counting, and release all resources (e.g., counter and memory resources)
      // associated with evnt_handle, also when it did not stop: the field is no longer watched.
      return Smi2RdcError(release_smi_counter(h, true));
    }
    default:
      return RDC_ST_OK;  // not an event field: no counter
  }
  return RDC_ST_OK;
}

rdc_status_t RdcMetricFetcherImpl::acquire_smi_handle(RdcFieldKey fk) {
  rdc_status_t ret = RDC_ST_OK;

  auto get_evnt_handle = [&](amdsmi_event_group_t grp) {
    amdsmi_event_handle_t handle = 0L;
    rdc_status_t result = RDC_ST_UNKNOWN_ERROR;

    if (get_smi_data(fk) != nullptr) {
      // This event has already been initialized.
      return RDC_ST_ALREADY_EXIST;
    }

    result = init_smi_counter(fk, grp, &handle);
    if (result != RDC_ST_OK) {
      RDC_LOG(RDC_ERROR, "Failed to init SMI counter. Return:" << result);
      return result;
    }
    auto fsh = std::make_shared<FieldSMIData>();

    if (fsh == nullptr) {
      return RDC_ST_INSUFF_RESOURCES;
    }

    fsh->evt_handle = handle;

    smi_data_[fk] = fsh;

    return RDC_ST_OK;
  };

  switch (fk.second) {
    case RDC_EVNT_XGMI_0_NOP_TX:
    case RDC_EVNT_XGMI_0_REQ_TX:
    case RDC_EVNT_XGMI_0_RESP_TX:
    case RDC_EVNT_XGMI_0_BEATS_TX:
    case RDC_EVNT_XGMI_1_NOP_TX:
    case RDC_EVNT_XGMI_1_REQ_TX:
    case RDC_EVNT_XGMI_1_RESP_TX:
    case RDC_EVNT_XGMI_1_BEATS_TX:
      ret = get_evnt_handle(AMDSMI_EVNT_GRP_XGMI);
      break;
    case RDC_EVNT_XGMI_0_THRPUT:
    case RDC_EVNT_XGMI_1_THRPUT:
    case RDC_EVNT_XGMI_2_THRPUT:
    case RDC_EVNT_XGMI_3_THRPUT:
    case RDC_EVNT_XGMI_4_THRPUT:
    case RDC_EVNT_XGMI_5_THRPUT:
      ret = get_evnt_handle(AMDSMI_EVNT_GRP_XGMI_DATA_OUT);
      break;
    default:
      break;
  }

  if (ret == RDC_ST_INSUFF_RESOURCES) {
    amd::rdc::fld_id2name_map_t& field_id_to_descript =
        amd::rdc::get_field_id_description_from_id();

    RDC_LOG(RDC_ERROR, "No event counters are available for "
                           << field_id_to_descript.at(fk.second).enum_name << " event.");
  } else if (ret != RDC_ST_OK) {
    RDC_LOG(RDC_ERROR, "Error in getting event counter handle: " << ret);
  }
  return ret;
}

}  // namespace rdc
}  // namespace amd
