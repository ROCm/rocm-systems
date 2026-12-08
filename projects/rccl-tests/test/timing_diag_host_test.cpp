/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host unit tests for timing_diag.h helpers (built without MPI_SUPPORT). No GPU or MPI required.

#include <gtest/gtest.h>

#include <cstdlib>

// Host-only target: exercise the non-MPI paths even when the build defines MPI_SUPPORT.
#undef MPI_SUPPORT
#include "timing_diag.h"

namespace {

void resetState() {
  timing_diag::State& s = timing_diag::st();
  s.dir = nullptr;
  s.rank = 0;
  s.nranks = 1;
  s.injectRank = -1;
  s.injectNs = 0;
  unsetenv("RCCL_TESTS_TIMING_DIAG");
  unsetenv("RCCL_TESTS_INJECT_RANK");
  unsetenv("RCCL_TESTS_INJECT_DELAY_US");
}

class TimingDiagHost : public ::testing::Test {
 protected:
  void SetUp() override { resetState(); }
  void TearDown() override { resetState(); }
};

}  // namespace

TEST_F(TimingDiagHost, OffsetSampleRecoversSymmetricOffset) {
  // Peer clock is 1000 ns ahead; symmetric 40 ns legs.
  timing_diag::ClockSample c = timing_diag::offsetSample(3, 100, 1140, 180);
  EXPECT_EQ(c.rank, 3);
  EXPECT_EQ(c.offsetNs, 1000);
  EXPECT_EQ(c.rttNs, 80);
}

TEST_F(TimingDiagHost, CpuListCollapsesRanges) {
  cpu_set_t set;
  CPU_ZERO(&set);
  EXPECT_EQ(timing_diag::cpuList(set), "");
  for (int c : {0, 1, 2, 3, 8, 10, 11}) CPU_SET(c, &set);
  EXPECT_EQ(timing_diag::cpuList(set), "0-3,8,10-11");
}

TEST_F(TimingDiagHost, InjectRequiresDiagnostics) {
  setenv("RCCL_TESTS_INJECT_RANK", "0", 1);
  setenv("RCCL_TESTS_INJECT_DELAY_US", "50", 1);
  timing_diag::init(0, 1, 0);
  EXPECT_FALSE(timing_diag::enabled());
  EXPECT_EQ(timing_diag::inject(), 0);
}

TEST_F(TimingDiagHost, InjectDelaysOnlyTheSelectedRank) {
  setenv("RCCL_TESTS_TIMING_DIAG", "/tmp", 1);
  setenv("RCCL_TESTS_INJECT_RANK", "0", 1);
  setenv("RCCL_TESTS_INJECT_DELAY_US", "50", 1);
  timing_diag::init(0, 2, 0);
  ASSERT_TRUE(timing_diag::enabled());
  EXPECT_GE(timing_diag::inject(), 50000);
  timing_diag::st().rank = 1;
  EXPECT_EQ(timing_diag::inject(), 0);
}

TEST_F(TimingDiagHost, InjectRejectsOutOfRangeDelay) {
  for (const char* bad : {"-5", "inf", "nan", "1e12"}) {
    resetState();
    setenv("RCCL_TESTS_TIMING_DIAG", "/tmp", 1);
    setenv("RCCL_TESTS_INJECT_RANK", "0", 1);
    setenv("RCCL_TESTS_INJECT_DELAY_US", bad, 1);
    timing_diag::init(0, 1, 0);
    ASSERT_EQ(timing_diag::st().injectNs, 0) << bad;  // stop before a runaway busy-wait
    EXPECT_EQ(timing_diag::inject(), 0) << bad;
  }
}

TEST_F(TimingDiagHost, InjectRejectsInvalidRank) {
  for (const char* bad : {"x", "1x", "-1", "2"}) {
    resetState();
    setenv("RCCL_TESTS_TIMING_DIAG", "/tmp", 1);
    setenv("RCCL_TESTS_INJECT_RANK", bad, 1);
    setenv("RCCL_TESTS_INJECT_DELAY_US", "50", 1);
    timing_diag::init(0, 2, 0);
    EXPECT_EQ(timing_diag::st().injectRank, -1) << bad;
    EXPECT_EQ(timing_diag::st().injectNs, 0) << bad;
  }
}
