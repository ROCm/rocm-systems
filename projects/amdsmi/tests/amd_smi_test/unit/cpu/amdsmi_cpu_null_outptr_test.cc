// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A NULL output pointer to a CPU query API must return AMDSMI_STATUS_INVAL, not
// crash. The handle-taking APIs are called with a non-null dummy handle: the
// output check must run before the handle is dereferenced, so no CPU hardware
// is needed. AMDSMI_CHECK_INIT() still takes precedence over the NULL check.

#include <gtest/gtest.h>

#include <cstdint>

#include "amd_smi/amdsmi.h"

#ifdef ENABLE_ESMI_LIB

namespace {

amdsmi_processor_handle DummyHandle() {
  return reinterpret_cast<amdsmi_processor_handle>(static_cast<uintptr_t>(0x1));
}

class ScopedAmdSmiInit {
 public:
  ScopedAmdSmiInit() { status_ = amdsmi_init(AMDSMI_INIT_AMD_GPUS); }
  ~ScopedAmdSmiInit() {
    if (status_ == AMDSMI_STATUS_SUCCESS) amdsmi_shut_down();
  }
  amdsmi_status_t status() const { return status_; }

 private:
  amdsmi_status_t status_;
};

}  // namespace

TEST(CpuUnit, NullOutputReturnsInvalWithoutHandle) {
  ScopedAmdSmiInit init;
  if (init.status() != AMDSMI_STATUS_SUCCESS) GTEST_SKIP() << "amdsmi_init failed";

  EXPECT_EQ(amdsmi_get_threads_per_core(nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_family(nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_model(nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_socket_count(nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_cores_per_socket(1, nullptr), AMDSMI_STATUS_INVAL);
}

TEST(CpuUnit, NullOutputReturnsInvalWithHandle) {
  ScopedAmdSmiInit init;
  if (init.status() != AMDSMI_STATUS_SUCCESS) GTEST_SKIP() << "amdsmi_init failed";

  const amdsmi_processor_handle h = DummyHandle();
  uint32_t u32 = 0;

  EXPECT_EQ(amdsmi_get_cpu_hsmp_proto_ver(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_hsmp_driver_version(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_smu_fw_version(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_prochot_status(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_cclk_limit(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_pwr_svi_telemetry_all_rails(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_socket_c0_residency(h, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_first_online_core_on_cpu_socket(h, nullptr), AMDSMI_STATUS_INVAL);

  // Each output is checked independently.
  EXPECT_EQ(amdsmi_get_cpu_fclk_mclk(h, nullptr, &u32), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_cpu_fclk_mclk(h, &u32, nullptr), AMDSMI_STATUS_INVAL);
}

// The library is not initialized here; each test above shuts it down on exit.
TEST(CpuUnit, NotInitTakesPrecedenceOverNullOutput) {
  const amdsmi_processor_handle h = DummyHandle();
  uint32_t u32 = 0;

  EXPECT_EQ(amdsmi_get_threads_per_core(nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_family(nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_model(nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_hsmp_proto_ver(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_hsmp_driver_version(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_smu_fw_version(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_prochot_status(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_fclk_mclk(h, nullptr, &u32), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_cclk_limit(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_pwr_svi_telemetry_all_rails(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_get_cpu_socket_c0_residency(h, nullptr), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(amdsmi_first_online_core_on_cpu_socket(h, nullptr), AMDSMI_STATUS_NOT_INIT);
}

#endif  // ENABLE_ESMI_LIB
