/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_CONCURRENT_FIRST_COPY_H_
#define ROCRTST_SUITES_FUNCTIONAL_CONCURRENT_FIRST_COPY_H_

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

/// Regression test for the GpuAgent peer-map lookups in the async copy path.
///
/// GpuAgent keeps per-peer maps (recommended SDMA engines and gang factors) that are
/// filled at topology init, only for GPU peers. A lookup with std::map::operator[] on a
/// missing key inserts it, so the first device-to-host copy, whose destination is the CPU
/// agent, used to write into the shared map without a lock. Several threads making their
/// first device-to-host copy at the same time could corrupt the map and crash the process.
///
/// The maps belong to the GpuAgent objects, and those are destroyed with the last
/// hsa_shut_down() and rebuilt by the next hsa_init(). The test therefore repeats the whole
/// runtime lifetime: every iteration gets a runtime in which no device-to-host copy has run
/// yet, and releases all threads at once into their first copy.
class ConcurrentFirstCopyTest : public TestBase {
 public:
  ConcurrentFirstCopyTest();
  virtual ~ConcurrentFirstCopyTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  /// @brief For each iteration, initialize the runtime, then start many threads that each
  /// make the first device-to-host copy of that runtime at the same moment. Check every
  /// copy completes with the right data, then shut the runtime down. A crash or hang of the
  /// process is the failure this test is looking for.
  void TestConcurrentFirstDeviceToHostCopy();

 private:
  /// @brief One runtime lifetime: hsa_init, the concurrent copies, hsa_shut_down.
  /// Returns false if the iteration failed.
  bool RunOneRuntimeLifetime(int iteration);

  /// @brief The concurrent copies, run while the runtime is initialized.
  bool RunConcurrentCopies(int iteration);
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_CONCURRENT_FIRST_COPY_H_
