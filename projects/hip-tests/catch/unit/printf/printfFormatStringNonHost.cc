/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_process.hh>

/**
 * @addtogroup printf printf
 * @{
 * @ingroup PrintfTest
 * `int printf()` -
 * Method to print the content on output device.
 */
/**
 * Test Description
 * ------------------------
 * - Print literal format strings without arguments whose size is a multiple of 8 bytes, and format
 *   strings chosen at run time, from a process compiled with -mprintf-kind=buffered.
 * - The process must exit normally and print every line. A runtime that writes past its decoding
 *   buffer corrupts the heap and aborts.
 * Test source
 * ------------------------
 * - catch/unit/printf/printfFormatStringNonHost.cc
 * Test requirements
 * ------------------------
 * - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_Buffered_Printf_FormatString) {
  int pcieAtomic = 0;
  HIP_CHECK(hipDeviceGetAttribute(&pcieAtomic, hipDeviceAttributeHostNativeAtomicSupported, 0));
  if (!pcieAtomic) {
    HIP_SKIP_TEST(HipTest::SkipReason::kPcieAtomicUnsupported);
  }

  std::string reference;
  for (int i = 0; i < 100; i++) {
    reference += "23 characters, no args\n";
    reference += "a literal format string, 39 characters\n";
    reference += "a literal format string without args, 55 characters...\n";
    reference += "chosen at run time, 23\n";
    reference += "run time, with a value: " + std::to_string(i) + "\n";
  }

  hip::SpawnProc proc("printfFormatStringNonHost_exe", true);
  REQUIRE(proc.run() == 0);
  REQUIRE(proc.getOutput() == reference);
}

/**
 * End doxygen group PrintfTest.
 * @}
 */
