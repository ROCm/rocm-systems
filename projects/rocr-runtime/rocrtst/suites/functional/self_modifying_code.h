/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_SELF_MODIFYING_CODE_H_
#define ROCRTST_SUITES_FUNCTIONAL_SELF_MODIFYING_CODE_H_

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

/**
 * @brief Host rewrites the machine code of a loaded kernel between dispatches
 *
 * The test loads a kernel, dispatches it once, then repeatedly overwrites the
 * literal of one instruction in the loaded code from the host and dispatches
 * the same kernel again. Every work item reports the literal it executed.
 *
 * ROCr invalidates the GPU code caches when it loads code, and on gfx125x only
 * for the address range it loaded. Nothing invalidates them when an
 * application writes into code that is already loaded, so the kernel has to
 * run s_icache_inv before it reaches the rewritten instruction.
 */
class SelfModifyingCodeTest : public TestBase {
 public:
  SelfModifyingCodeTest();
  virtual ~SelfModifyingCodeTest();

  // TestBase interface
  virtual void SetUp() override;
  virtual void Run() override;
  virtual void Close() override;
  virtual void DisplayResults() const override;
  virtual void DisplayTestInfo(void) override;

  /**
   * @brief The kernel runs s_icache_inv before the rewritten instruction
   *
   * Expects: every work item of every dispatch reports the newest literal.
   */
  void TestRewriteWithICacheInv();

  /**
   * @brief The kernel skips s_icache_inv
   *
   * Same expectation as TestRewriteWithICacheInv. A GPU that still holds the
   * previous instruction in its instruction cache fails it, which is what an
   * application sees when it rewrites code without invalidating.
   */
  void TestRewriteWithoutICacheInv();

 private:
  // Runs the rewrite loop on one GPU. Returns false on any failure. Sets
  // skipped when the host cannot write to the loaded kernel code.
  bool RunOnAgent(hsa_agent_t cpu_agent, hsa_agent_t gpu_agent, bool invalidate, bool* skipped);

  // Runs RunOnAgent on every GPU the test supports.
  void RunOnAllGPUs(bool invalidate);
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_SELF_MODIFYING_CODE_H_
