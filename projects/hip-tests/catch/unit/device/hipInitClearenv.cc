/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

#include <string>

/**
 * @addtogroup hipInit hipInit
 * @{
 * @ingroup DriverTest
 */

/**
 * Test Description
 * ------------------------
 *  - Initialize HIP in a process that called clearenv() first. The runtime reads its settings from
 *    environ, which clearenv() sets to NULL.
 * Test source
 * ------------------------
 *  - unit/device/hipInitClearenv.cc
 * Test requirements
 * ------------------------
 *  - Linux, AMD
 */
HIP_TEST_CASE(Unit_hipInit_Positive_AfterClearenv) {
  hip::SpawnProc proc("hipInitClearenv_Exe", true, true);
  const int status = proc.run();
  INFO("hipInitClearenv_Exe: " << proc.getOutput());
  REQUIRE(status == 0);
}

/**
 * End doxygen group DriverTest.
 * @}
 */
