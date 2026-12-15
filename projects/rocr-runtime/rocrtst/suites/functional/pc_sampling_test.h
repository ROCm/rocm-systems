/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_PC_SAMPLING_TEST_H_
#define ROCRTST_SUITES_FUNCTIONAL_PC_SAMPLING_TEST_H_

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ven_amd_pc_sampling.h"
#include "suites/test_common/test_base.h"

/**
 * @brief Coverage for the hsa_ven_amd_pcs_* (PC sampling) extension.
 *
 * PC sampling is an optional, agent-reported capability. On an agent without
 * it, hsa_ven_amd_pcs_iterate_configuration() returns HSA_STATUS_ERROR, and
 * these tests skip. That status also covers a failing KFD query on a capable
 * agent, so a query regression is reported as a skip, not a failure.
 */
class PcSamplingTest : public TestBase {
 public:
  PcSamplingTest();
  virtual ~PcSamplingTest();

  virtual void SetUp() override;
  virtual void Run() override;
  virtual void Close() override;
  virtual void DisplayResults() const override;
  virtual void DisplayTestInfo(void) override;

  // Queries hsa_ven_amd_pcs_iterate_configuration() on every GPU agent and
  // checks the shape of whatever configurations are reported (method/units
  // are legal enum values, min_interval <= max_interval). Skips cleanly if no
  // agent on the system reports any configuration.
  void TestIterateConfigurations();

  // Exercises create/start/stop/flush/destroy for the host-trap sampling
  // method on the first GPU agent that advertises it.
  void TestHostTrapSessionLifecycle();

  // Same lifecycle, for the stochastic sampling method.
  void TestStochasticSessionLifecycle();

  // Runs a full create/start/dispatch/flush/stop/destroy lifecycle for each
  // method, twice in a row, in the same process. Regression coverage for a
  // hang where a second session after a torn-down first one never retired
  // its PM4 drain (AILIROCR; the CI isolated filter runs the host-trap and
  // stochastic tests back to back in one process, so a second-session defect
  // in either method is otherwise invisible here).
  void TestRepeatedSessionLifecycle();

 private:
  // Finds the first GPU agent advertising `method` and runs a full
  // create/start/dispatch/flush/stop/destroy session against it.
  // Returns false if no agent advertises the method at all, in which case
  // the caller should skip rather than fail.
  bool RunSessionLifecycle(hsa_ven_amd_pcs_method_kind_t method, const char* method_name);
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_PC_SAMPLING_TEST_H_
