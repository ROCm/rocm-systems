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

#ifndef RDC_MODULES_RDC_ROCP_RDCROCPBASE_H_
#define RDC_MODULES_RDC_ROCP_RDCROCPBASE_H_
#include <rocprofiler-sdk/agent.h>

#include <cstdint>
#include <map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_modules/rdc_rocp/RdcRocpCounterSampler.h"

namespace amd {
namespace rdc {

/// The profiler: rocprofiler-sdk device counting on the GPU agents of ROCr. It runs in the helper
/// process (rdc_rocp_helper), which reads it by profiler agent index for the module.
class RdcRocpBase {
 public:
  RdcRocpBase();
  RdcRocpBase(const RdcRocpBase&) = default;
  RdcRocpBase(RdcRocpBase&&) = delete;
  RdcRocpBase& operator=(const RdcRocpBase&) = delete;
  RdcRocpBase& operator=(RdcRocpBase&&) = delete;
  ~RdcRocpBase();

  /**
   * @brief Lookup ROCProfiler counter
   *
   * @param[in] agent_index The GPU's profiler agent index (its place in get_agents())
   * @param[in] field The profiler field to read
   * @param[out] value A pointer that will be populated with returned value
   *
   * @retval ::RDC_ST_OK The function has been executed successfully.
   * @retval ::RDC_ST_BAD_PARAMETER No such agent, or not a profiler field
   */
  rdc_status_t rocp_lookup(uint32_t agent_index, rdc_field_t field, rdc_field_value_data* value,
                           rdc_field_type_t* type);

  /**
   * @brief Bulk lookup of multiple ROCProfiler counters for a single GPU
   *
   * @param[in] agent_index The GPU's profiler agent index (its place in get_agents())
   * @param[in] fields Vector of fields to lookup
   * @param[out] values Vector to be populated with returned values
   * @param[out] types Vector to be populated with returned types
   * @param[out] statuses Vector to be populated with status for each field
   *
   * @retval ::RDC_ST_OK The function has been executed successfully.
   * @retval ::RDC_ST_BAD_PARAMETER No such agent: every field has that status
   */
  rdc_status_t rocp_lookup_bulk(uint32_t agent_index, const std::vector<rdc_field_t>& fields,
                                std::vector<rdc_field_value_data>& values,
                                std::vector<rdc_field_type_t>& types,
                                std::vector<rdc_status_t>& statuses);

  /**
   * @brief Starts the profiler at the first call: hsa_init(), the agents and their samplers. Runs
   * once, and every later call returns the first one's status, so a profiler that cannot start
   * fails each read: RDC_ST_NOT_SUPPORTED when it finds no GPU agent, RDC_ST_FAIL_LOAD_MODULE
   * when it fails or lacks a sampler for an agent. The reads call it too. The helper sends the
   * status to the module and exits when it is not RDC_ST_OK.
   */
  rdc_status_t init_rocp_if_not();

  // The GPU agents of a profiler that started, by profiler agent index.
  const std::vector<rocprofiler_agent_v0_t>& get_agents() const { return agents; }

  const char* get_field_id_from_name(rdc_field_t);
  const std::vector<rdc_field_t> get_field_ids();

 protected:
 private:
  typedef std::pair<uint32_t, rdc_field_t> rdc_field_pair_t;
  /**
   * @brief Tweak this to change for how long each metric is collected.
   * Widened from 10ms to 100ms: eval fields are counter rates divided by this fixed
   * window, and the wider window averages out per-XCC dispatch jitter for a stable reading.
   */
  static const uint32_t collection_duration_us_k = 100000;

  /**
   * @brief SIMD_UTILIZATION is a derived metric (SQ_BUSY_CU_CYCLES/GRBM_COUNT/CU_NUM).
   * Even the 100ms default window is too short for workloads with multi-second compute/idle
   * cycles and produces oscillating 0/0.2/0.4 readings. 500ms averages across those
   * cycles and matches the stable value reported by direct rocprofiler kernel tracing.
   * rocp_lookup_bulk() uses it only on a GPU that can count SIMD_UTILIZATION
   * (counts_simd_utilization).
   */
  static const uint32_t simd_utilization_duration_us_k = 500000;

  /**
   * @brief By default all profiler values are read as doubles
   */
  rdc_status_t run_profiler(uint32_t agent_index, rdc_field_t field, double* value);

  std::vector<rocprofiler_agent_v0_t> agents = {};
  std::vector<std::shared_ptr<CounterSampler>> samplers = {};
  std::map<rdc_field_t, const char*> field_to_metric = {};
  // By profiler agent index: whether that GPU can count SIMD_UTILIZATION.
  std::map<uint32_t, bool> counts_simd_utilization = {};

  bool m_is_initialized = false;           // init_rocp_if_not() ran
  rdc_status_t m_init_status = RDC_ST_OK;  // and returned this
  bool m_hsa_initialized = false;          // its hsa_init() succeeded

  // Rate fields: divided by the sample time (the fixed collection window, not wall clock).
  // Not the EVAL_FLOPS_*_PERCENT fields: their metrics are already per cycle.
  std::unordered_set<rdc_field_t> eval_fields = {
      RDC_FI_PROF_EVAL_MEM_R_BW, RDC_FI_PROF_EVAL_MEM_W_BW, RDC_FI_PROF_EVAL_FLOPS_16,
      RDC_FI_PROF_EVAL_FLOPS_32, RDC_FI_PROF_EVAL_FLOPS_64,
  };

  /**
   * @brief Apply field-specific transformations to raw profiler values
   *
   * @param[in] field Field ID to transform
   * @param[in] agent_index Index of the agent/GPU
   * @param[in] raw_value Raw value from profiler
   * @param[in] sample_time_ms Counter collection duration in milliseconds (for eval fields)
   * @param[in] sampled_values Map of all sampled values (for fields needing multiple metrics)
   * @param[out] output Transformed output value
   * @param[out] type Output type
   *
   * @retval ::RDC_ST_OK Transformation successful
   * @retval ::RDC_ST_NOT_SUPPORTED A FLOPS percent field of a GPU that reports no SIMD per CU
   */
  rdc_status_t apply_field_transformation(rdc_field_t field, uint32_t agent_index, double raw_value,
                                          double sample_time_ms,
                                          const std::map<std::string, double>& sampled_values,
                                          rdc_field_value_data* output, rdc_field_type_t* type);
};

}  // namespace rdc
}  // namespace amd

#endif  // RDC_MODULES_RDC_ROCP_RDCROCPBASE_H_
