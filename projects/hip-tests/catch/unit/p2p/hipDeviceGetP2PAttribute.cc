/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <cstdlib>
#include <string>
#include <vector>

#include <hip_test_common.hh>
#include <hip_test_helper.hh>
#include <hip_test_process.hh>
#include "hip/hip_runtime_api.h"


/**
 * @addtogroup hipDeviceGetP2PAttribute hipDeviceGetP2PAttribute
 * @{
 * @ingroup DriverTest
 * `hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attr,
 * int srcDevice, int dstDevice)` -
 * Returns a value for attr of link between two devices.
 */

/**
 * Test Description
 * ------------------------
 *  - Get all possible combinations of attributes between all pairs of devices.
 * Test source
 * ------------------------
 *  - unit/device/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 5.2
 */

/**
 * Test Description
 * ------------------------
 *    - Test all possible combination of attributes and devices for hipDeviceGetP2PAttribute
 * Verify that the output is within the range of acceptable values.

 * Test source
 * ------------------------
 *    - catch/unit/p2p/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.5
 */

HIP_TEST_CASE(Unit_hipDeviceGetP2PAttribute_Basic) {
#if HT_AMD
  HIP_SKIP_TEST("tracked issue EXSWCPHIPT-119.");
#else

  int deviceCount = HipTest::getGeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  hipDeviceP2PAttr attribute =
      GENERATE(hipDevP2PAttrPerformanceRank, hipDevP2PAttrAccessSupported,
               hipDevP2PAttrNativeAtomicSupported, hipDevP2PAttrHipArrayAccessSupported,
               hipDevP2PAttrLinkActive);

  /* Test all combinations of devices in the system */
  for (int srcDevice = 0; srcDevice < deviceCount; ++srcDevice) {
    for (int dstDevice = 0; dstDevice < deviceCount; ++dstDevice) {
      if (srcDevice != dstDevice) {
        int value{-1};
        HIP_CHECK(hipDeviceGetP2PAttribute(&value, attribute, srcDevice, dstDevice));
        INFO("hipDeviceP2PAttr: " << attribute << "\nsrcDevice: " << srcDevice
                                  << "\ndstDevice: " << dstDevice << "\nValue: " << value);
        if (attribute == hipDevP2PAttrPerformanceRank) {
          REQUIRE(value >= 0);
        } else {
          REQUIRE((value == 0 || value == 1));
        }
      }
    }
  }
#endif
}

/**
 * Test Description
 * ------------------------
 *  - Verifies handling of invalid arguments:
 *    -# When output pointer to the value is `nullptr`
 *      - Expected output: return `hipErrorInvalidValue`
 *    -# When attribute is invalid, out of bounds
 *      - Expected output: return `hipErrorInvalidValue`
 *    -# When device ordinal is negative (-1)
 *      - Expected output: return `hipErrorInvalidDevice`
 *    -# When device ordinal is out of bounds
 *      - Expected output: return `hipErrorInvalidDevice`
 *    -# When the src and dst devices are the same one
 *      - Expected output: return `hipErrorInvalidDevice`
 *    -# When some devices are hidden using environment variables
 *      - Expected output: different scenarios produce different return value
 * Test source
 * ------------------------
 *  - unit/device/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *  - Platform specific (NVIDIA)
 *  - HIP_VERSION >= 5.2
 */

HIP_TEST_CASE(Unit_hipDeviceGetP2PAttribute_Negative) {
#if HT_AMD
  HIP_SKIP_TEST("tracked issue EXSWCPHIPT-122.");
#else

  int deviceCount = HipTest::getGeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  int value;
  int validSrcDevice = 0;
  int validDstDevice = 1;
  hipDeviceP2PAttr validAttr = hipDevP2PAttrAccessSupported;

  SECTION("Nullptr value") {
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(nullptr, validAttr, validSrcDevice, validDstDevice),
                    hipErrorInvalidValue);
  }

  SECTION("Invalid attribute") {
    hipDeviceP2PAttr invalidAttr = static_cast<hipDeviceP2PAttr>(10);
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, invalidAttr, validSrcDevice, validDstDevice),
                    hipErrorInvalidValue);
  }

  SECTION("Device is -1") {
    int invalidDevice = -1;
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, validAttr, invalidDevice, validDstDevice),
                    hipErrorInvalidDevice);
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, validAttr, validSrcDevice, invalidDevice),
                    hipErrorInvalidDevice);
  }

  SECTION("Device is out of bounds") {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    REQUIRE_FALSE(deviceCount == 0);

    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, validAttr, deviceCount, validDstDevice),
                    hipErrorInvalidDevice);
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, validAttr, validSrcDevice, deviceCount),
                    hipErrorInvalidDevice);
  }

  SECTION("Source and destination devices are the same") {
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, validAttr, validSrcDevice, validSrcDevice),
                    hipErrorInvalidDevice);
  }

  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#env-vars
  SECTION("Hidden devices using environment variables") {
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("") == hipSuccess);  // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("0") ==
            hipErrorInvalidDevice);  // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("1") ==
            hipErrorInvalidDevice);                                                    // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("0,1") == hipSuccess);  // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("-1,0") ==
            hipErrorNoDevice);  // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("0,-1") ==
            hipErrorInvalidDevice);                                                       // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("0,1,-1") == hipSuccess);  // NOLINT
    REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("0,-1,1") ==
            hipErrorInvalidDevice);  // NOLINT

    if (deviceCount > 2) {
      REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("2,1") == hipSuccess);  // NOLINT
      REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("2") ==
              hipErrorInvalidDevice);  // NOLINT
    } else {
      REQUIRE(hip::SpawnProc("hipDeviceGetP2PAttribute_exe").run("2,1") ==
              hipErrorNoDevice);  // NOLINT
    }
  }
#endif
}

/**
 * Test Description
 * ------------------------
 *  - Test hipDevP2PAttrLinkActive attribute specifically.
 *  - Verifies that the link active status is consistent with access supported status.
 *  - If link is active, access must be supported (but not vice versa).
 * Test source
 * ------------------------
 *  - catch/unit/p2p/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *  - Multi-GPU system
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipDeviceGetP2PAttribute_LinkActive_Basic) {
  int deviceCount = HipTest::getGeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  for (int srcDevice = 0; srcDevice < deviceCount; ++srcDevice) {
    for (int dstDevice = 0; dstDevice < deviceCount; ++dstDevice) {
      if (srcDevice != dstDevice) {
        int linkActive{-1};
        HIP_CHECK(hipDeviceGetP2PAttribute(&linkActive, hipDevP2PAttrLinkActive,
                                           srcDevice, dstDevice));
        INFO("srcDevice: " << srcDevice << "\ndstDevice: " << dstDevice
                           << "\nLinkActive: " << linkActive);
        // Link active must be boolean (0 or 1)
        REQUIRE((linkActive == 0 || linkActive == 1));
      }
    }
  }
}

/**
 * Test Description
 * ------------------------
 *  - Verifies that if link is active, access must be supported.
 *  - This tests the logical consistency between hipDevP2PAttrLinkActive
 *    and hipDevP2PAttrAccessSupported.
 * Test source
 * ------------------------
 *  - catch/unit/p2p/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *  - Multi-GPU system
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipDeviceGetP2PAttribute_LinkActive_ImpliesAccessSupported) {
  int deviceCount = HipTest::getGeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  for (int srcDevice = 0; srcDevice < deviceCount; ++srcDevice) {
    for (int dstDevice = 0; dstDevice < deviceCount; ++dstDevice) {
      if (srcDevice != dstDevice) {
        int linkActive{-1};
        int accessSupported{-1};

        HIP_CHECK(hipDeviceGetP2PAttribute(&linkActive, hipDevP2PAttrLinkActive,
                                           srcDevice, dstDevice));
        HIP_CHECK(hipDeviceGetP2PAttribute(&accessSupported, hipDevP2PAttrAccessSupported,
                                           srcDevice, dstDevice));

        INFO("srcDevice: " << srcDevice << "\ndstDevice: " << dstDevice
                           << "\nLinkActive: " << linkActive
                           << "\nAccessSupported: " << accessSupported);

        // If link is active, access must be supported
        // (The reverse is not necessarily true - access may be supported
        // but link not yet active, e.g., UALink fabric unconfigured)
        if (linkActive == 1) {
          REQUIRE(accessSupported == 1);
        }
      }
    }
  }
}

/**
 * Test Description
 * ------------------------
 *  - Verifies error handling for hipDevP2PAttrLinkActive with invalid arguments.
 * Test source
 * ------------------------
 *  - catch/unit/p2p/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *  - Multi-GPU system
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipDeviceGetP2PAttribute_LinkActive_Negative) {
  int deviceCount = HipTest::getGeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  int value;
  int validSrcDevice = 0;
  int validDstDevice = 1;

  SECTION("Nullptr value") {
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(nullptr, hipDevP2PAttrLinkActive,
                                             validSrcDevice, validDstDevice),
                    hipErrorInvalidValue);
  }

  SECTION("Device is -1") {
    int invalidDevice = -1;
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, hipDevP2PAttrLinkActive,
                                             invalidDevice, validDstDevice),
                    hipErrorInvalidDevice);
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, hipDevP2PAttrLinkActive,
                                             validSrcDevice, invalidDevice),
                    hipErrorInvalidDevice);
  }

  SECTION("Device is out of bounds") {
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, hipDevP2PAttrLinkActive,
                                             deviceCount, validDstDevice),
                    hipErrorInvalidDevice);
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, hipDevP2PAttrLinkActive,
                                             validSrcDevice, deviceCount),
                    hipErrorInvalidDevice);
  }

  SECTION("Source and destination devices are the same") {
    HIP_CHECK_ERROR(hipDeviceGetP2PAttribute(&value, hipDevP2PAttrLinkActive,
                                             validSrcDevice, validSrcDevice),
                    hipErrorInvalidDevice);
  }
}

/**
 * Test Description
 * ------------------------
 *  - Verifies that P2P memory copy succeeds when link is reported as active.
 *  - This is an integration test that validates the link active status
 *    correctly reflects whether P2P transfers will succeed.
 * Test source
 * ------------------------
 *  - catch/unit/p2p/hipDeviceGetP2PAttribute.cc
 * Test requirements
 * ------------------------
 *  - Multi-GPU system with P2P support
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipDeviceGetP2PAttribute_LinkActive_TransferSucceeds) {
  int deviceCount = HipTest::getGeviceCount();
  if (deviceCount < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  int srcDevice = 0;
  int dstDevice = 1;

  int linkActive{0};
  int canAccess{0};

  HIP_CHECK(hipDeviceGetP2PAttribute(&linkActive, hipDevP2PAttrLinkActive,
                                     srcDevice, dstDevice));
  HIP_CHECK(hipDeviceCanAccessPeer(&canAccess, srcDevice, dstDevice));

  if (!canAccess) {
    HIP_SKIP_TEST("P2P access not supported between devices");
  }

  if (!linkActive) {
    HIP_SKIP_TEST("Link not active - fabric may be unconfigured");
  }

  // Link is active - P2P transfer should succeed
  constexpr size_t bufferSize = 1024 * sizeof(int);
  int* srcPtr = nullptr;
  int* dstPtr = nullptr;

  // Allocate on source device
  HIP_CHECK(hipSetDevice(srcDevice));
  HIP_CHECK(hipMalloc(&srcPtr, bufferSize));

  // Initialize source buffer
  std::vector<int> hostData(1024, 42);
  HIP_CHECK(hipMemcpy(srcPtr, hostData.data(), bufferSize, hipMemcpyHostToDevice));

  // Allocate on destination device
  HIP_CHECK(hipSetDevice(dstDevice));
  HIP_CHECK(hipMalloc(&dstPtr, bufferSize));

  // Enable peer access and perform P2P copy
  HIP_CHECK(hipDeviceEnablePeerAccess(srcDevice, 0));
  HIP_CHECK(hipMemcpyPeer(dstPtr, dstDevice, srcPtr, srcDevice, bufferSize));

  // Verify the copy
  std::vector<int> resultData(1024, 0);
  HIP_CHECK(hipMemcpy(resultData.data(), dstPtr, bufferSize, hipMemcpyDeviceToHost));

  for (size_t i = 0; i < 1024; ++i) {
    REQUIRE(resultData[i] == 42);
  }

  // Cleanup
  HIP_CHECK(hipDeviceDisablePeerAccess(srcDevice));
  HIP_CHECK(hipFree(srcPtr));
  HIP_CHECK(hipFree(dstPtr));
}

/**
 * End doxygen group DriverTest.
 * @}
 */
