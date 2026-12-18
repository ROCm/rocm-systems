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

#include "rdc_modules/rdc_rocp/RdcRocpBase.h"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

// #include "hsa.h"
#include "amd_smi/amdsmi.h"
#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_lib/RdcTelemetryLibInterface.h"
#include "rdc_lib/impl/SmiUtils.h"
#include "rdc_modules/rdc_rocp/RdcRocpCounterSampler.h"

namespace amd {
namespace rdc {

static const std::map<rdc_field_t, const char*> temp_field_map_k = {
    {RDC_FI_PROF_OCCUPANCY_PERCENT, "OccupancyPercent"},
    {RDC_FI_PROF_ACTIVE_CYCLES, "GRBM_GUI_ACTIVE"},
    {RDC_FI_PROF_ACTIVE_WAVES, "SQ_WAVES"},
    {RDC_FI_PROF_ELAPSED_CYCLES, "GRBM_COUNT"},
    {RDC_FI_PROF_TENSOR_ACTIVE_PERCENT,
     "MfmaUtil"},  // same as TENSOR_ACTIVE but available for more GPUs
    {RDC_FI_PROF_GPU_UTIL_PERCENT, "GPU_UTIL"},  // metric is divided by 100 to get percent
    // metrics below are divided by time passed
    {RDC_FI_PROF_EVAL_MEM_R_BW, "FETCH_SIZE"},
    {RDC_FI_PROF_EVAL_MEM_W_BW, "WRITE_SIZE"},
    {RDC_FI_PROF_EVAL_FLOPS_16, "TOTAL_16_OPS"},
    {RDC_FI_PROF_EVAL_FLOPS_32, "TOTAL_32_OPS"},
    {RDC_FI_PROF_EVAL_FLOPS_64, "TOTAL_64_OPS"},
    // metrics below are not divided by time passed
    {RDC_FI_PROF_EVAL_FLOPS_16_PERCENT, "RDC_OPS_16_PER_SIMDCYCLE"},  // already per cycle
    {RDC_FI_PROF_EVAL_FLOPS_32_PERCENT, "RDC_OPS_32_PER_SIMDCYCLE"},
    {RDC_FI_PROF_EVAL_FLOPS_64_PERCENT, "RDC_OPS_64_PER_SIMDCYCLE"},
    {RDC_FI_PROF_VALU_PIPE_ISSUE_UTIL, "ValuPipeIssueUtil"},
    {RDC_FI_PROF_SM_ACTIVE, "VALUBusy"},
    {RDC_FI_PROF_OCC_PER_ACTIVE_CU, "MeanOccupancyPerActiveCU"},
    {RDC_FI_PROF_OCC_ELAPSED,
     "GRBM_GUI_ACTIVE"},  // derived from OCC_PER_ACTIVE_CU, ACTIVE_CYCLES and ELAPSED_CYCLES
    {RDC_FI_PROF_CPC_CPC_STAT_BUSY, "CPC_CPC_STAT_BUSY"},
    {RDC_FI_PROF_CPC_CPC_STAT_IDLE, "CPC_CPC_STAT_IDLE"},
    {RDC_FI_PROF_CPC_CPC_STAT_STALL, "CPC_CPC_STAT_STALL"},
    {RDC_FI_PROF_CPC_CPC_TCIU_BUSY, "CPC_CPC_TCIU_BUSY"},
    {RDC_FI_PROF_CPC_CPC_TCIU_IDLE, "CPC_CPC_TCIU_IDLE"},
    {RDC_FI_PROF_CPC_CPC_UTCL2IU_BUSY, "CPC_CPC_UTCL2IU_BUSY"},
    {RDC_FI_PROF_CPC_CPC_UTCL2IU_IDLE, "CPC_CPC_UTCL2IU_IDLE"},
    {RDC_FI_PROF_CPC_CPC_UTCL2IU_STALL, "CPC_CPC_UTCL2IU_STALL"},
    {RDC_FI_PROF_CPC_ME1_BUSY_FOR_PACKET_DECODE, "CPC_ME1_BUSY_FOR_PACKET_DECODE"},
    {RDC_FI_PROF_CPC_ME1_DC0_SPI_BUSY, "CPC_ME1_DC0_SPI_BUSY"},
    {RDC_FI_PROF_CPC_UTCL1_STALL_ON_TRANSLATION, "CPC_UTCL1_STALL_ON_TRANSLATION"},
    {RDC_FI_PROF_CPC_ALWAYS_COUNT, "CPC_ALWAYS_COUNT"},
    {RDC_FI_PROF_CPC_ADC_VALID_CHUNK_NOT_AVAIL, "CPC_ADC_VALID_CHUNK_NOT_AVAIL"},
    {RDC_FI_PROF_CPC_ADC_DISPATCH_ALLOC_DONE, "CPC_ADC_DISPATCH_ALLOC_DONE"},
    {RDC_FI_PROF_CPC_ADC_VALID_CHUNK_END, "CPC_ADC_VALID_CHUNK_END"},
    {RDC_FI_PROF_CPC_SYNC_FIFO_FULL_LEVEL, "CPC_SYNC_FIFO_FULL_LEVEL"},
    {RDC_FI_PROF_CPC_SYNC_FIFO_FULL, "CPC_SYNC_FIFO_FULL"},
    {RDC_FI_PROF_CPC_GD_BUSY, "CPC_GD_BUSY"},
    {RDC_FI_PROF_CPC_TG_SEND, "CPC_TG_SEND"},
    {RDC_FI_PROF_CPC_WALK_NEXT_CHUNK, "CPC_WALK_NEXT_CHUNK"},
    {RDC_FI_PROF_CPC_STALLED_BY_SE0_SPI, "CPC_STALLED_BY_SE0_SPI"},
    {RDC_FI_PROF_CPC_STALLED_BY_SE1_SPI, "CPC_STALLED_BY_SE1_SPI"},
    {RDC_FI_PROF_CPC_STALLED_BY_SE2_SPI, "CPC_STALLED_BY_SE2_SPI"},
    {RDC_FI_PROF_CPC_STALLED_BY_SE3_SPI, "CPC_STALLED_BY_SE3_SPI"},
    {RDC_FI_PROF_CPC_LTE_ALL, "CPC_LTE_ALL"},
    {RDC_FI_PROF_CPC_SYNC_WRREQ_FIFO_BUSY, "CPC_SYNC_WRREQ_FIFO_BUSY"},
    {RDC_FI_PROF_CPC_CANE_BUSY, "CPC_CANE_BUSY"},
    {RDC_FI_PROF_CPC_CANE_STALL, "CPC_CANE_STALL"},
    {RDC_FI_PROF_CPF_CMP_UTCL1_STALL_ON_TRANSLATION, "CPF_CMP_UTCL1_STALL_ON_TRANSLATION"},
    {RDC_FI_PROF_CPF_CPF_STAT_BUSY, "CPF_CPF_STAT_BUSY"},
    {RDC_FI_PROF_CPF_CPF_STAT_IDLE, "CPF_CPF_STAT_IDLE"},
    {RDC_FI_PROF_CPF_CPF_STAT_STALL, "CPF_CPF_STAT_STALL"},
    {RDC_FI_PROF_CPF_CPF_TCIU_BUSY, "CPF_CPF_TCIU_BUSY"},
    {RDC_FI_PROF_CPF_CPF_TCIU_IDLE, "CPF_CPF_TCIU_IDLE"},
    {RDC_FI_PROF_CPF_CPF_TCIU_STALL, "CPF_CPF_TCIU_STALL"},
    {RDC_FI_PROF_SIMD_UTILIZATION, "SIMD_UTILIZATION"},
};

rdc_status_t RdcRocpBase::run_profiler(uint32_t agent_index, rdc_field_t field, double* value) {
  // A local: a read gets its own sample's records only, never an earlier call's, which can
  // be another GPU's.
  std::vector<rocprofiler_record_counter_t> records;

  if (agent_index >= samplers.size() || !samplers[agent_index]) {
    RDC_LOG(RDC_ERROR, "Error: Counter sampler not found for GPU index " << agent_index);
    return RDC_ST_BAD_PARAMETER;
  }
  auto counter_sampler = samplers[agent_index];

  auto field_it = field_to_metric.find(field);
  if (field_it == field_to_metric.end()) {
    RDC_LOG(RDC_ERROR, "Error: Field " << field << " not found in field_to_metric map.");
    return RDC_ST_BAD_PARAMETER;
  }
  const std::string& metric_id = field_it->second;

  const uint32_t duration_us = (field == RDC_FI_PROF_SIMD_UTILIZATION)
                                   ? simd_utilization_duration_us_k
                                   : collection_duration_us_k;
  try {
    counter_sampler->sample_counter_values({metric_id}, records, duration_us);
  } catch (const std::exception& e) {
    RDC_LOG(RDC_ERROR, "Error while sampling counter values: " << e.what());
    return RDC_ST_UNKNOWN_ERROR;
  }

  // Aggregate counter values. Rocprof v1/v2 summed values across dimensions.
  double temp_value = 0.0;
  for (auto& record : records) {
    temp_value += record.counter_value;  // Summing up values from all dimensions.
  }
  *value = temp_value;

  return RDC_ST_OK;
}

const char* RdcRocpBase::get_field_id_from_name(rdc_field_t field) {
  auto it = field_to_metric.find(field);
  if (it == field_to_metric.end()) {
    RDC_LOG(RDC_ERROR, "Error: Field ID " << field << " not found in field_to_metric map.");
    return "";
  }

  return field_to_metric.at(field);
}

const std::vector<rdc_field_t> RdcRocpBase::get_field_ids() {
  std::vector<rdc_field_t> field_ids;
  field_ids.reserve(field_to_metric.size());
  for (auto& [k, v] : field_to_metric) {
    field_ids.push_back(k);
  }
  return field_ids;
}

namespace {
// The FLOPS percent fields, which divide by the SIMDs per CU.
bool needs_simds(rdc_field_t field) {
  return field == RDC_FI_PROF_EVAL_FLOPS_16_PERCENT || field == RDC_FI_PROF_EVAL_FLOPS_32_PERCENT ||
         field == RDC_FI_PROF_EVAL_FLOPS_64_PERCENT;
}
}  // namespace

rdc_status_t RdcRocpBase::map_entity_to_profiler() {
  typedef uint64_t kfd_id_t;
  std::map<uint32_t, kfd_id_t> prof_kfd_map;

  for (uint32_t prof_gpu_index = 0; prof_gpu_index < agents.size(); prof_gpu_index++) {
    prof_kfd_map.insert({prof_gpu_index, agents[prof_gpu_index].gpu_id});
  }

  std::shared_ptr<const GpuHandleTable> table = get_flat_gpu_table();
  const GpuHandleTable& flat_table = *table;

  for (uint32_t flat_idx = 0; flat_idx < flat_table.size(); flat_idx++) {
    if (!flat_table[flat_idx].available) {
      continue;  // a GPU AMD SMI cannot identify has no profiler agent
    }
    auto* processor = flat_table[flat_idx].handle;

    amdsmi_kfd_info_t kfd_info;
    auto amdsmi_status = amdsmi_get_gpu_kfd_info(processor, &kfd_info);
    if (amdsmi_status != AMDSMI_STATUS_SUCCESS) {
      RDC_LOG(RDC_ERROR, "Failed to get KFD info for flat GPU "
                             << flat_idx << " (socket " << flat_table[flat_idx].socket_index
                             << ", proc " << flat_table[flat_idx].proc_index
                             << "): " << amdsmi_status);
      continue;
    }

    for (const auto& [prof_index, prof_id] : prof_kfd_map) {
      if (std::memcmp(&kfd_info.kfd_id, &prof_id, sizeof(kfd_id_t)) == 0) {
        RDC_LOG(RDC_DEBUG, "Flat[" << flat_idx << "] <-> Profiler[" << prof_index << "] = KFD_ID["
                                   << prof_id << "]");
        entity_to_prof_map.insert({flat_idx, prof_index});

        // Downstream telemetry may key lookups by the encoded partition-instance entity
        // index (gS.P) rather than the bare flat index. Register that key too so CPX
        // partition entities resolve. In SPX the two coincide and the duplicate insert is
        // a no-op.
        rdc_entity_info_t part_info{};
        part_info.device_index = flat_table[flat_idx].socket_index;
        part_info.instance_index = flat_table[flat_idx].proc_index;
        part_info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
        uint32_t encoded_idx = rdc_get_entity_index_from_info(part_info);
        entity_to_prof_map.insert({encoded_idx, prof_index});
        break;
      }
    }
  }
  if (entity_to_prof_map.empty()) {
    // Every read would miss the map: the profiler has no sampler for any GPU.
    RDC_LOG(RDC_ERROR, "Profiler maps no GPU to a profiler agent");
    return RDC_ST_FAIL_LOAD_MODULE;
  }
  return RDC_ST_OK;
}

rdc_status_t RdcRocpBase::init_rocp_if_not() {
  if (m_is_initialized) {
    return m_init_status;
  }

  // ensure initialization is attempted only once, even if it fails: every later read gets
  // its status. Nothing between the module and the update thread catches an exception, so
  // none leaves here.
  m_is_initialized = true;
  m_init_status = RDC_ST_FAIL_LOAD_MODULE;

  // hsa_init() runs the module's tool_init() when it registers the module with rocprofiler-sdk.
  hsa_status_t status = HSA_STATUS_ERROR;
  try {
    status = hsa_init();
  } catch (const std::exception& e) {
    RDC_LOG(RDC_ERROR, "hsa_init failed: " << e.what());
    return m_init_status;
  }
  if (status != HSA_STATUS_SUCCESS) {
    const char* errstr = nullptr;
    hsa_status_string(status, &errstr);
    RDC_LOG(RDC_ERROR, "hsa error code: " << status << " " << (errstr != nullptr ? errstr : ""));
    return m_init_status;
  }
  // The destructor gives back this reference, and no other.
  m_hsa_initialized = true;

  // check rocprofiler
  if (int rocp_status = 0;
      rocprofiler_is_initialized(&rocp_status) == ROCPROFILER_STATUS_SUCCESS && rocp_status != 1) {
    RDC_LOG(RDC_ERROR, "Rocprofiler is not initialized. status: " << rocp_status);
    return m_init_status;
  }

  std::vector<std::string> all_fields;
  std::vector<std::string> checked_fields;

  try {
    // populate list of agents
    agents = CounterSampler::get_available_agents();
    RDC_LOG(RDC_DEBUG, "Agent count: " << agents.size());
    samplers = CounterSampler::get_samplers();

    // tool_init() made one sampler per GPU agent when hsa_init() registered this module,
    // and the reads index both by the agent's position.
    if (agents.empty()) {
      RDC_LOG(RDC_ERROR, "Profiler finds no GPU agent");
      m_init_status = RDC_ST_NOT_SUPPORTED;
      return m_init_status;
    }
    if (samplers.size() != agents.size()) {
      RDC_LOG(RDC_ERROR, "Profiler has " << agents.size() << " GPU agents and " << samplers.size()
                                         << " counter samplers");
      m_init_status = RDC_ST_FAIL_LOAD_MODULE;
      return m_init_status;
    }

    const rdc_status_t mapped = map_entity_to_profiler();
    if (mapped != RDC_ST_OK) {
      m_init_status = mapped;
      return m_init_status;
    }

    // find intersection of supported and requested fields
    uint32_t agent_index = 0;
    auto& cs = *samplers[agent_index];
    RDC_LOG(RDC_DEBUG, "agent_index[" << agent_index << "] location_id["
                                      << agents[agent_index].location_id << "]");

    for (auto& [str, id] : CounterSampler::get_supported_counters(cs.get_agent())) {
      checked_fields.emplace_back(str);
    }
  } catch (const std::exception& e) {
    RDC_LOG(RDC_ERROR, "Profiler failed to start: " << e.what());
    return m_init_status;
  }

  for (const auto& [k, v] : temp_field_map_k) {
    auto found = std::find(checked_fields.begin(), checked_fields.end(), v);
    if (found != checked_fields.end()) {
      field_to_metric.insert({k, v});
    }
  }

  // populate fields
  all_fields.reserve(temp_field_map_k.size());
  for (const auto& [k, v] : temp_field_map_k) {
    all_fields.emplace_back(v);
  }

  RDC_LOG(RDC_DEBUG, "Profiler supports " << field_to_metric.size() << " fields");
  m_init_status = RDC_ST_OK;
  return m_init_status;
}

RdcRocpBase::RdcRocpBase() {
  // To verify if a field is actually supported by rocprofiler,
  // initialization and agent querying are required.
  // This initialization is deferred until the first call to rocp_lookup.
  // Here, we define the potential fields that rocprofiler may support,
  // allowing get_field_ids() to return them.
  for (const auto& [k, v] : temp_field_map_k) {
    field_to_metric.insert({k, v});
  }

  RDC_LOG(RDC_DEBUG, "Rocprofiler by default supports " << field_to_metric.size() << " fields");
}

RdcRocpBase::~RdcRocpBase() {
  // Only the reference that hsa_init() gave: after a failed hsa_init(), the reference
  // another module took may be ROCr's last.
  if (!m_hsa_initialized) {
    return;
  }
  const hsa_status_t status = hsa_shut_down();
  if ((status == HSA_STATUS_SUCCESS) || (status == HSA_STATUS_ERROR_NOT_INITIALIZED)) {
    m_hsa_initialized = false;
  }
}

rdc_status_t RdcRocpBase::rocp_lookup(rdc_gpu_field_t gpu_field, rdc_field_value_data* data,
                                      rdc_field_type_t* type) {
  // default type
  *type = DOUBLE;

  if (data == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }

  // The profiler's start makes the map read below.
  const rdc_status_t init_status = init_rocp_if_not();
  if (init_status != RDC_ST_OK) {
    return init_status;
  }

  // look up the profiler agent index for the given flat GPU index
  auto entity_it = entity_to_prof_map.find(gpu_field.gpu_index);
  if (entity_it == entity_to_prof_map.end()) {
    RDC_LOG(RDC_ERROR, "gpu_index=" << gpu_field.gpu_index << " not found in entity_to_prof_map");
    return RDC_ST_BAD_PARAMETER;
  }
  uint32_t agent_index = entity_it->second;
  const auto& field = gpu_field.field_id;
  if (needs_simds(field) && agents[agent_index].simd_per_cu == 0) {
    return RDC_ST_NOT_SUPPORTED;  // not sampled: the value would be thrown away
  }

  // direct read from rocprofiler
  double read_dbl = 0.0;
  const auto status = run_profiler(agent_index, field, &read_dbl);

  if (status != RDC_ST_OK) {
    RDC_LOG(RDC_ERROR, "Profiler failed!");
    return status;
  }

  // Divide eval-field rates by the fixed collection window, not wall-clock, for stable values.
  const double sample_time_ms = static_cast<double>(collection_duration_us_k) / 1000.0;

  // OCC_ELAPSED also needs the occupancy and the elapsed cycles. Unlike rocp_lookup_bulk(), which
  // samples them together, this reads each in its own sample, so the three counters come from
  // different windows. rocp_lookup() has no production caller: the telemetry module uses
  // rocp_lookup_bulk().
  std::map<std::string, double> sampled_values;
  if (field == RDC_FI_PROF_OCC_ELAPSED) {
    for (const rdc_field_t input : {RDC_FI_PROF_OCC_PER_ACTIVE_CU, RDC_FI_PROF_ELAPSED_CYCLES}) {
      double input_val = 0.0;
      const auto status = run_profiler(agent_index, input, &input_val);
      if (status != RDC_ST_OK) {
        RDC_LOG(RDC_ERROR, "Read of field " << input << " for OCC_ELAPSED failed!");
        return status;
      }
      auto input_field_it = field_to_metric.find(input);
      if (input_field_it != field_to_metric.end()) {
        sampled_values[input_field_it->second] = input_val;
      }
    }
  }

  // Apply field transformations using the helper function
  return apply_field_transformation(field, agent_index, read_dbl, sample_time_ms, sampled_values,
                                    data, type);
}

rdc_status_t RdcRocpBase::rocp_lookup_bulk(const std::vector<rdc_gpu_field_t>& fields,
                                           std::vector<rdc_field_value_data>& values,
                                           std::vector<rdc_field_type_t>& types,
                                           std::vector<rdc_status_t>& statuses) {
  if (fields.empty()) {
    return RDC_ST_OK;
  }

  // Resize output vectors
  values.resize(fields.size());
  types.resize(fields.size());
  statuses.resize(fields.size());

  const rdc_status_t init_status = init_rocp_if_not();
  if (init_status != RDC_ST_OK) {
    statuses.assign(fields.size(), init_status);
    return init_status;
  }

  // All fields share one GPU; look up its profiler agent index (keyed by flat GPU index)
  auto entity_it = entity_to_prof_map.find(fields[0].gpu_index);
  if (entity_it == entity_to_prof_map.end()) {
    RDC_LOG(RDC_ERROR, "gpu_index=" << fields[0].gpu_index << " not found in entity_to_prof_map");
    statuses.assign(fields.size(), RDC_ST_BAD_PARAMETER);
    return RDC_ST_BAD_PARAMETER;
  }
  uint32_t agent_index = entity_it->second;

  // Collect the metric names to sample, each once, without relying on rocprofiler-sdk to drop a
  // repeated counter: fields can share one (ACTIVE_CYCLES and OCC_ELAPSED both read
  // GRBM_GUI_ACTIVE), and the sampler adds up the records of a name.
  std::vector<std::string> metrics_to_sample;
  const auto add_metric = [&metrics_to_sample](const std::string& name) {
    if (std::find(metrics_to_sample.begin(), metrics_to_sample.end(), name) ==
        metrics_to_sample.end()) {
      metrics_to_sample.push_back(name);
    }
  };

  for (size_t i = 0; i < fields.size(); i++) {
    const auto& field = fields[i].field_id;
    types[i] = DOUBLE;  // Default type
    statuses[i] = RDC_ST_OK;

    // Get metric name for this field
    auto field_it = field_to_metric.find(field);
    if (field_it == field_to_metric.end()) {
      RDC_LOG(RDC_ERROR, "Error: Field " << field << " not found in field_to_metric map.");
      statuses[i] = RDC_ST_BAD_PARAMETER;
      continue;
    }

    // A GPU that reports no SIMD per CU has no FLOPS percent: its counter is not sampled.
    if (needs_simds(field) && agents[agent_index].simd_per_cu == 0) {
      RDC_LOG(RDC_DEBUG,
              "Field " << field << ": GPU agent " << agent_index << " reports no SIMD per CU");
      statuses[i] = RDC_ST_NOT_SUPPORTED;
      continue;
    }

    add_metric(field_it->second);

    // Special case: RDC_FI_PROF_OCC_ELAPSED also needs the occupancy and the elapsed cycles
    if (field == RDC_FI_PROF_OCC_ELAPSED) {
      for (const rdc_field_t input : {RDC_FI_PROF_OCC_PER_ACTIVE_CU, RDC_FI_PROF_ELAPSED_CYCLES}) {
        const auto input_field_it = field_to_metric.find(input);
        if (input_field_it != field_to_metric.end()) {
          add_metric(input_field_it->second);
        }
      }
    }
  }

  // Sample all counters at once using greedy packing
  std::map<std::string, double> sampled_values;
  if (agent_index >= samplers.size() || !samplers[agent_index]) {
    RDC_LOG(RDC_ERROR, "Error: Counter sampler not found for GPU index " << agent_index);
    for (size_t i = 0; i < fields.size(); i++) {
      statuses[i] = RDC_ST_BAD_PARAMETER;
    }
    return RDC_ST_BAD_PARAMETER;
  }
  auto counter_sampler = samplers[agent_index];

  // Use a longer window for SIMD_UTILIZATION — the 100ms default is too short
  // for workloads with multi-second compute/idle cycles and produces oscillating
  // readings. 500ms averages across those cycles for a stable measurement.
  // Only on a GPU that can count it: on one that cannot, such as gfx1250, the
  // longer window would only slow down the batch's other counters.
  bool needs_simd_window = std::any_of(fields.begin(), fields.end(), [](const rdc_gpu_field_t& f) {
    return f.field_id == RDC_FI_PROF_SIMD_UTILIZATION;
  });
  if (needs_simd_window) {
    auto cached = counts_simd_utilization.find(agent_index);
    if (cached == counts_simd_utilization.end()) {
      try {
        const auto supported = CounterSampler::get_supported_counters(counter_sampler->get_agent());
        // An empty list is no answer: ask again with the next batch.
        if (!supported.empty()) {
          const auto metric = field_to_metric.find(RDC_FI_PROF_SIMD_UTILIZATION);
          const bool counted =
              metric != field_to_metric.end() && supported.count(metric->second) != 0;
          cached = counts_simd_utilization.emplace(agent_index, counted).first;
        }
      } catch (const std::exception& e) {
        // The failed rocprofiler-sdk call has logged the error.
        RDC_LOG(RDC_DEBUG,
                "Cannot list the counters of GPU index " << agent_index << ": " << e.what());
      }
    }
    // Keep the longer window for a GPU whose counters could not be listed.
    needs_simd_window = cached == counts_simd_utilization.end() || cached->second;
  }
  const uint32_t duration_us =
      needs_simd_window ? simd_utilization_duration_us_k : collection_duration_us_k;

  if (!metrics_to_sample.empty()) {
    try {
      counter_sampler->sample_counters_with_packing(metrics_to_sample, sampled_values, duration_us);
    } catch (const std::exception& e) {
      RDC_LOG(RDC_ERROR, "Error while sampling counter values: " << e.what());
      statuses.assign(fields.size(), RDC_ST_UNKNOWN_ERROR);
      return RDC_ST_UNKNOWN_ERROR;
    }
  }

  // Divide eval-field rates by this batch's actual window (duration_us), not wall-clock.
  const double sample_time_ms = static_cast<double>(duration_us) / 1000.0;

  // Process results for each field
  for (size_t i = 0; i < fields.size(); i++) {
    const auto& field = fields[i].field_id;

    // Skip fields that had errors earlier
    if (statuses[i] != RDC_ST_OK) {
      continue;
    }

    // Get the sampled value for this field
    auto field_it = field_to_metric.find(field);
    if (field_it == field_to_metric.end()) {
      continue;
    }

    const std::string& metric_name = field_it->second;
    auto sampled_it = sampled_values.find(metric_name);
    if (sampled_it == sampled_values.end()) {
      RDC_LOG(RDC_ERROR, "Error: Metric " << metric_name << " not found in sampled values.");
      statuses[i] = RDC_ST_BAD_PARAMETER;
      continue;
    }

    double read_dbl = sampled_it->second;

    // Apply field transformation using the helper function
    statuses[i] = apply_field_transformation(field, agent_index, read_dbl, sample_time_ms,
                                             sampled_values, &values[i], &types[i]);
  }

  return RDC_ST_OK;
}

rdc_status_t RdcRocpBase::apply_field_transformation(
    rdc_field_t field, uint32_t agent_index, double raw_value, double sample_time_ms,
    const std::map<std::string, double>& sampled_values, rdc_field_value_data* output,
    rdc_field_type_t* type) {
  // Default type is DOUBLE
  *type = DOUBLE;

  const bool is_eval_field = (eval_fields.find(field) != eval_fields.end());

  // Calculate divided value for eval fields
  double divided_dbl = NAN;
  if (is_eval_field) {
    if (sample_time_ms != 0.0) {
      divided_dbl = raw_value / sample_time_ms;
    } else {
      RDC_LOG(RDC_ERROR, "Error: Sample time is zero. Cannot divide by zero.");
      return RDC_ST_BAD_PARAMETER;
    }
  }

  // The FLOPS percents are per SIMD: a GPU that reports no SIMD per CU has no value for them.
  // The reads do not sample them; this guards the division.
  if (needs_simds(field) && agents[agent_index].simd_per_cu == 0) {
    RDC_LOG(RDC_DEBUG,
            "Field " << field << ": GPU agent " << agent_index << " reports no SIMD per CU");
    return RDC_ST_NOT_SUPPORTED;
  }

  switch (field) {
    case RDC_FI_PROF_GPU_UTIL_PERCENT:
      output->dbl = raw_value / 100.0F;
      break;

    case RDC_FI_PROF_OCC_ELAPSED: {
      // OCC_PER_ACTIVE_CU averages over the cycles the GPU was active; spread it over all the
      // elapsed cycles: OCC_PER_ACTIVE_CU * ACTIVE_CYCLES / ELAPSED_CYCLES.
      const auto sampled = [&](rdc_field_t input, double* value) {
        const auto metric_it = field_to_metric.find(input);
        if (metric_it == field_to_metric.end()) {
          return false;
        }
        const auto sampled_it = sampled_values.find(metric_it->second);
        if (sampled_it == sampled_values.end()) {
          return false;
        }
        *value = sampled_it->second;
        return true;
      };
      const double active_cycles_val = raw_value;
      double occupancy_val = 0.0;
      double elapsed_cycles_val = 0.0;
      if (!sampled(RDC_FI_PROF_OCC_PER_ACTIVE_CU, &occupancy_val) ||
          !sampled(RDC_FI_PROF_ELAPSED_CYCLES, &elapsed_cycles_val) || elapsed_cycles_val == 0.0) {
        return RDC_ST_BAD_PARAMETER;
      }
      output->dbl = occupancy_val * active_cycles_val / elapsed_cycles_val;
    } break;

    case RDC_FI_PROF_EVAL_FLOPS_16_PERCENT: {
      // RDC_OPS_*_PER_SIMDCYCLE is already ops per SIMD per cycle: divide it by the peak ops per
      // SIMD per cycle (the CDNA white papers' peak per CU over the SIMDs per CU), not by time.
      const std::string target_version = agents[agent_index].name;
      const bool isMI200 = (target_version.find("gfx90a") != std::string::npos);
      if (isMI200) {
        output->dbl = raw_value / (1024.0F / static_cast<double>(agents[agent_index].simd_per_cu));
      } else {
        // gfx94x (MI300 series), and gfx950 (MI350 series) as a stopgap: CDNA 4 changed the fp16
        // and fp64 matrix rates, so on gfx950 this and the fp64 percent below are ratios to the
        // MI300 peaks, not to its own.
        output->dbl = raw_value / (2048.0F / static_cast<double>(agents[agent_index].simd_per_cu));
      }
    } break;

    case RDC_FI_PROF_EVAL_FLOPS_32_PERCENT:
    case RDC_FI_PROF_EVAL_FLOPS_64_PERCENT:
      output->dbl = raw_value / (256.0F / static_cast<double>(agents[agent_index].simd_per_cu));
      break;

    default:
      if (is_eval_field) {
        output->dbl = divided_dbl;
      } else {
        output->dbl = raw_value;
      }
      break;
  }

  return RDC_ST_OK;
}

}  // namespace rdc
}  // namespace amd
