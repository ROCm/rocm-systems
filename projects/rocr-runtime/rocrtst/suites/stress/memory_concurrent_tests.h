/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2018, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */
#ifndef ROCRTST_SUITES_STRESS_MEMORY_CONCURRENT_TESTS_H_
#define ROCRTST_SUITES_STRESS_MEMORY_CONCURRENT_TESTS_H_


#include <chrono>

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

typedef std::chrono::steady_clock::time_point soak_deadline_t;


class MemoryConcurrentTest : public TestBase {
 public:
    MemoryConcurrentTest(bool launch_Concurrent_Allocate_,
                         bool launch_Concurrent_Free_ ,
                         bool launch_Concurrent_PoolGetInfo_);

  // @Brief: Destructor for test case of MemoryTest
  virtual ~MemoryConcurrentTest();

  // @Brief: Setup the environment for measurement
  virtual void SetUp();

  // @Brief: Core measurement execution
  virtual void Run();

  // @Brief: Clean up and retrive the resource
  virtual void Close();

  // @Brief: Display  results
  virtual void DisplayResults() const;

  // @Brief: Display information about what this test does
  virtual void DisplayTestInfo(void);


  // @Brief: This test verify check  memory can be
  // concurrently allocated from pool on ROCR agents
  void MemoryConcurrentAllocate(void);

  // @Brief: This test verify check  memory can be
  // concurrently freed from pool on ROCR agents
  void MemoryConcurrentFree(void);

  // @Brief: This test verify if each Agent pool's attribute information
  // is consistent across multiple thread.
  void MemoryConcurrentPoolGetInfo(void);

 private:
  void MemoryConcurrentAllocate(hsa_agent_t agent,
                             hsa_amd_memory_pool_t pool,
                             soak_deadline_t deadline);
  void MemoryConcurrentFree(hsa_agent_t agent,
                             hsa_amd_memory_pool_t pool,
                             soak_deadline_t deadline);
  void MemoryConcurrentPoolGetInfo(hsa_agent_t agent,
                             hsa_amd_memory_pool_t pool,
                             soak_deadline_t deadline);

  // @Brief: Indicate if launch concurrent allocate test
  bool launch_Concurrent_Allocate_;

  // @Brief: Indicate if launch concurrent Free test
  bool launch_Concurrent_Free_;

  // @Brief: Indicate if launch concurrent pool get info test
  bool launch_Concurrent_PoolGetInfo_;
};

#endif  // ROCRTST_SUITES_STRESS_MEMORY_CONCURRENT_TESTS_H_
