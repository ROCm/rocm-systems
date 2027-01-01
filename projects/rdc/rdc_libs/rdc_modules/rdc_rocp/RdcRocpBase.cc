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
#include "rdc/rdc.h"
#include "rdc_lib/RdcLogger.h"
#include "rdc_modules/rdc_rocp/RdcRocpCounterSampler.h"
#include "rdc_modules/rdc_rocp/RdcRocpFields.h"

namespace amd {
namespace rdc {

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

rdc_status_t RdcRocpBase::init_rocp_if_not() {
  if (m_is_initialized) {
    return m_init_status;
  }

  // ensure initialization is attempted only once, even if it fails: every later read gets
  // its status. Nothing in the helper catches an exception, so none leaves here.
  m_is_initialized = true;
  m_init_status = RDC_ST_FAIL_LOAD_MODULE;

  // hsa_init() runs tool_init() (RdcRocpCounterSampler.cc), which the helper registered with
  // rocprofiler_force_configure().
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

    // tool_init() made one sampler per GPU agent when hsa_init() ran it, and the reads index
    // both by the agent's position.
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

  for (const auto& [k, v] : rocp_field_metrics()) {
    auto found = std::find(checked_fields.begin(), checked_fields.end(), v);
    if (found != checked_fields.end()) {
      field_to_metric.insert({k, v});
    }
  }

  // populate fields
  all_fields.reserve(rocp_field_metrics().size());
  for (const auto& [k, v] : rocp_field_metrics()) {
    all_fields.emplace_back(v);
  }

  RDC_LOG(RDC_DEBUG, "Profiler supports " << field_to_metric.size() << " fields");
  m_init_status = RDC_ST_OK;
  return m_init_status;
}

RdcRocpBase::RdcRocpBase() {
  // To verify if a field is actually supported by rocprofiler,
  // initialization and agent querying are required.
  // This initialization is deferred until the helper starts the profiler, or the first read.
  // Here, we define the potential fields that rocprofiler may support,
  // allowing get_field_ids() to return them.
  for (const auto& [k, v] : rocp_field_metrics()) {
    field_to_metric.insert({k, v});
  }

  RDC_LOG(RDC_DEBUG, "Rocprofiler by default supports " << field_to_metric.size() << " fields");
}

RdcRocpBase::~RdcRocpBase() {
  // Only the reference that its hsa_init() gave: a failed hsa_init() gave none.
  if (!m_hsa_initialized) {
    return;
  }
  const hsa_status_t status = hsa_shut_down();
  if ((status == HSA_STATUS_SUCCESS) || (status == HSA_STATUS_ERROR_NOT_INITIALIZED)) {
    m_hsa_initialized = false;
  }
}

rdc_status_t RdcRocpBase::rocp_lookup(uint32_t agent_index, rdc_field_t field,
                                      rdc_field_value_data* data, rdc_field_type_t* type) {
  // default type
  *type = DOUBLE;

  if (data == nullptr) {
    return RDC_ST_BAD_PARAMETER;
  }

  // The profiler's start lists the agents checked below.
  const rdc_status_t init_status = init_rocp_if_not();
  if (init_status != RDC_ST_OK) {
    return init_status;
  }

  if (agent_index >= agents.size()) {
    RDC_LOG(RDC_ERROR, "No profiler agent " << agent_index);
    return RDC_ST_BAD_PARAMETER;
  }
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
  // different windows. rocp_lookup() has no production caller: the helper uses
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

rdc_status_t RdcRocpBase::rocp_lookup_bulk(uint32_t agent_index,
                                           const std::vector<rdc_field_t>& fields,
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

  if (agent_index >= agents.size()) {
    RDC_LOG(RDC_ERROR, "No profiler agent " << agent_index);
    statuses.assign(fields.size(), RDC_ST_BAD_PARAMETER);
    return RDC_ST_BAD_PARAMETER;
  }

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
    const auto& field = fields[i];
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
  bool needs_simd_window = std::any_of(fields.begin(), fields.end(), [](rdc_field_t f) {
    return f == RDC_FI_PROF_SIMD_UTILIZATION;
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
    const auto& field = fields[i];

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
