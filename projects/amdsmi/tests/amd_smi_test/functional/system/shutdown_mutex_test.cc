// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <pthread.h>
#include <unistd.h>

#include <cerrno>
#include <thread>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_utils.h"

TEST(SystemFunctionalReadOnly, ShutdownPreservesDeviceMutex) {
  const auto status = rsmi_init(RSMI_INIT_FLAG_THRAD_ONLY_MUTEX);
  // INIT_ERROR / DRIVER_NOT_LOADED also occur on the DXG backend (WSL), where
  // legacy rocm_smi device discovery can't run at all (no KFD topology). Gate on
  // /dev/dxg so a genuine init regression on real KFD/sysfs hardware still fails.
  const bool dxg_backend = access("/dev/dxg", F_OK) == 0;
  if (status == RSMI_STATUS_NOT_SUPPORTED ||
      (dxg_backend &&
       (status == RSMI_STATUS_INIT_ERROR || status == RSMI_STATUS_DRIVER_NOT_LOADED))) {
    GTEST_SKIP() << "ROCm driver is unavailable";
  }
  ASSERT_EQ(RSMI_STATUS_SUCCESS, status);
  MAKE_NAMED_SCOPE_GUARD(shutdown, []() { rsmi_shut_down(); });

  auto& devices = amd::smi::RocmSMI::getInstance().devices();
  if (devices.empty()) {
    GTEST_SKIP() << "No ROCm device mutex to exercise";
  }
  auto device = devices.front();
  auto* mutex = device->mutex();
  ASSERT_EQ(0, pthread_mutex_trylock(mutex));

  EXPECT_EQ(RSMI_STATUS_SUCCESS, rsmi_shut_down());
  shutdown.Dismiss();

  int lock_status = 0;
  std::thread contender([&]() {
    lock_status = pthread_mutex_trylock(mutex);
    if (lock_status == 0) {
      EXPECT_EQ(0, pthread_mutex_unlock(mutex));
    }
  });
  contender.join();

  EXPECT_EQ(EBUSY, lock_status);
  if (lock_status == EBUSY) {
    EXPECT_EQ(0, pthread_mutex_unlock(mutex));
  }
}
