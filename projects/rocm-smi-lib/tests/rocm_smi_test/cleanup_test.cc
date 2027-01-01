/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2026, Advanced Micro Devices, Inc.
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

// Tests for amd::smi::RocmSMI::Cleanup(), which rsmi_shut_down() calls.

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "gtest/gtest.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_kfd.h"
#include "rocm_smi/rocm_smi_main.h"

// rsmi_init() reference count, defined in src/rocm_smi.cc for tests.
extern int32_t rsmi_test_refcount(uint64_t refcnt_type);

namespace {

// No KFD topology has this node or GPU ID on any host.
constexpr uint32_t kMissingNode = 0xfffffffe;
constexpr uint64_t kMissingGpuId = 0xfffffffe;

// Hardware-free: a KFD node entry does not outlive Cleanup().
TEST(RsmiCleanup, ForgetsKfdNodes) {
  if (rsmi_test_refcount(0) != 0) {
    GTEST_SKIP() << "rocm-smi-lib is initialized";
  }
  auto& smi = amd::smi::RocmSMI::getInstance();
  smi.kfd_node_map()[kMissingGpuId] = std::make_shared<amd::smi::KFDNode>(kMissingNode);

  smi.Cleanup();
  bool forgotten = smi.kfd_node_map().empty();
  smi.kfd_node_map().erase(kMissingGpuId);  // keep later tests clean if Cleanup() did not
  EXPECT_TRUE(forgotten);
}

// Needs a GPU: after rsmi_shut_down(), device index 0 maps to no KFD node, so a
// later init that lists fewer GPUs cannot reach a node of this one.
TEST(RsmiCleanup, ShutDownForgetsDeviceIndices) {
  if (rsmi_test_refcount(0) != 0) {
    GTEST_SKIP() << "rocm-smi-lib is already initialized";
  }
  if (rsmi_init(0) != RSMI_STATUS_SUCCESS) {
    GTEST_SKIP() << "rsmi_init() failed";
  }
  auto& smi = amd::smi::RocmSMI::getInstance();
  uint32_t count = 0;
  uint32_t node = 0;
  bool listed = rsmi_num_monitor_devices(&count) == RSMI_STATUS_SUCCESS && count > 0;
  bool mapped = smi.get_node_index(0, &node) == 0;
  bool had_nodes = !smi.kfd_node_map().empty();
  // Shut down before any assertion, so a failure does not leave the library initialized.
  ASSERT_EQ(rsmi_shut_down(), RSMI_STATUS_SUCCESS);
  if (!listed) {
    GTEST_SKIP() << "no GPU";
  }
  ASSERT_TRUE(mapped);
  ASSERT_TRUE(had_nodes);

  EXPECT_NE(smi.get_node_index(0, &node), 0);
  EXPECT_TRUE(smi.kfd_node_map().empty());
}

// Needs root (the power monitors are in debugfs) and a GPU that has one: the
// init after rsmi_shut_down() gives its devices their power monitors again.
TEST(RsmiCleanup, ReinitFindsPowerMonitors) {
  if (rsmi_test_refcount(0) != 0) {
    GTEST_SKIP() << "rocm-smi-lib is already initialized";
  }
  if (geteuid() != 0) {
    GTEST_SKIP() << "needs root to read debugfs";
  }
  auto& smi = amd::smi::RocmSMI::getInstance();
  size_t with_monitor[2] = {0, 0};
  for (size_t i = 0; i < 2; ++i) {
    rsmi_status_t init = rsmi_init(0);
    if (i == 0 && init != RSMI_STATUS_SUCCESS) {
      GTEST_SKIP() << "rsmi_init() failed";
    }
    ASSERT_EQ(init, RSMI_STATUS_SUCCESS) << "rsmi_init() after rsmi_shut_down()";
    int ret = smi.DiscoverAMDPowerMonitors();
    for (const auto& dev : smi.devices()) {
      with_monitor[i] += dev->power_monitor() != nullptr;
    }
    // Shut down before any assertion, so a failure does not leave the library initialized.
    ASSERT_EQ(rsmi_shut_down(), RSMI_STATUS_SUCCESS);
    if (i == 0 && ret != 0) {
      GTEST_SKIP() << "cannot read debugfs (error " << ret << ")";
    }
    ASSERT_EQ(ret, 0) << "power monitor discovery after rsmi_shut_down()";
  }
  if (with_monitor[0] == 0) {
    GTEST_SKIP() << "no GPU with a power monitor";
  }
  EXPECT_EQ(with_monitor[1], with_monitor[0]);
}

}  // namespace
