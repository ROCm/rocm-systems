/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <catch2/generators/catch_generators.hpp>
#include <cmd_options.hh>
#include <cstdlib>

#if defined(__linux__)
#include <signal.h>
#include <unistd.h>

namespace {
void passBody() {
  REQUIRE(std::getenv("HIP_TEST_ISOLATION_NAME") == nullptr);
  REQUIRE(std::getenv("HIP_TEST_ISOLATION_TOKEN") == nullptr);
  REQUIRE(std::getenv("HIP_TEST_ISOLATION_PARENT") == nullptr);
  REQUIRE(cmd_options.reduce_iterations == 7);
  REQUIRE(cmd_options.reduce_input_size == 11);
}
void sectionsBody() {
  const auto value = GENERATE(1, 2, 3);
  SECTION("first") { REQUIRE(value > 0); }
  SECTION("second") { REQUIRE(value < 4); }
}
void failBody() { FAIL("intentional isolated failure"); }
void skipBody() { SKIP("intentional isolated skip"); }
void mixedSkipBody() {
  SECTION("passing") { REQUIRE(true); }
  SECTION("skipping") { SKIP("intentional mixed skip"); }
}
void signalBody() { raise(SIGTERM); }
void missingRecordBody() { _exit(0); }
void timeoutBody() { for (;;) pause(); }
void nestedBody() { HipTest::Isolation::invoke("Isolation_Pass", passBody); }
void leakedErrorBody() { REQUIRE(hipSetDevice(-1) != hipSuccess); }
void noAssertionsBody() {}
void warningBody() {
  WARN("intentional isolated warning");
  REQUIRE(true);
}
}

TEST_CASE("00_Isolation_WarmParent", "[isolation-regression][.]") {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  REQUIRE(count > 0);
}

#define ISOLATION_REGRESSION_CASE(name, body) \
  TEST_CASE(name, "[hip-isolated][isolation-regression][.]") { \
    HipTest::Isolation::invoke(name, body); \
  }

ISOLATION_REGRESSION_CASE("Isolation_Pass", passBody)
ISOLATION_REGRESSION_CASE("Isolation_SectionsGenerate", sectionsBody)
ISOLATION_REGRESSION_CASE("Isolation_Fail", failBody)
ISOLATION_REGRESSION_CASE("Isolation_Skip", skipBody)
ISOLATION_REGRESSION_CASE("Isolation_MixedSkip", mixedSkipBody)
ISOLATION_REGRESSION_CASE("Isolation_Signal", signalBody)
ISOLATION_REGRESSION_CASE("Isolation_MissingRecord", missingRecordBody)
ISOLATION_REGRESSION_CASE("Isolation_Timeout", timeoutBody)
ISOLATION_REGRESSION_CASE("Isolation_Nested", nestedBody)
ISOLATION_REGRESSION_CASE("Isolation_LeakedError", leakedErrorBody)
ISOLATION_REGRESSION_CASE("Isolation_NoAssertions", noAssertionsBody)
ISOLATION_REGRESSION_CASE("Isolation_Warning", warningBody)

#undef ISOLATION_REGRESSION_CASE
#endif
