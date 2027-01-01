// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests of how the overdrive clock setters undo a rejected limit: the levels they
// read from pp_od_clk_voltage, and what they write when a stage or the commit fails.

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_utils.h"

namespace {

using amd::smi::od_clock_level_mhz;
using amd::smi::od_stage_and_commit;

// pp_od_clk_voltage of an MI300A, as lines.
const std::vector<std::string> kOdMi300 = {"OD_SCLK:",
                                           "0: 500Mhz",
                                           "1: 2100Mhz",
                                           "OD_MCLK:",
                                           "0: 900Mhz",
                                           "1: 1300Mhz",
                                           "OD_RANGE:",
                                           "SCLK:     500Mhz        2100Mhz",
                                           "MCLK:     900Mhz        1300Mhz"};

// A fake pp_od_clk_voltage: records each write, and fails the writes in `fails`.
struct FakeOdFile {
  std::vector<std::string> writes;
  std::set<std::string> fails;
  std::function<rsmi_status_t(const std::string&)> writer() {
    return [this](const std::string& line) {
      writes.push_back(line);
      return fails.count(line) != 0 ? RSMI_STATUS_INVALID_ARGS : RSMI_STATUS_SUCCESS;
    };
  }
};

TEST(GpuUnit, OdClockLevelReadsTheLevelsOfEachClock) {
  uint64_t mhz = 0;
  ASSERT_TRUE(od_clock_level_mhz(kOdMi300, RSMI_CLK_TYPE_SYS, 0, &mhz));
  EXPECT_EQ(mhz, 500u);
  ASSERT_TRUE(od_clock_level_mhz(kOdMi300, RSMI_CLK_TYPE_SYS, 1, &mhz));
  EXPECT_EQ(mhz, 2100u);
  ASSERT_TRUE(od_clock_level_mhz(kOdMi300, RSMI_CLK_TYPE_MEM, 1, &mhz));
  EXPECT_EQ(mhz, 1300u);
  EXPECT_FALSE(od_clock_level_mhz(kOdMi300, RSMI_CLK_TYPE_DF, 0, &mhz));   // no OD_FCLK section
  EXPECT_FALSE(od_clock_level_mhz(kOdMi300, RSMI_CLK_TYPE_SYS, 2, &mhz));  // no level 2
}

// Some GPUs name the sections GFXCLK, MCLK and FCLK. A clock's section ends at the next header:
// the levels of the voltage curve are not the clock's.
TEST(GpuUnit, OdClockLevelReadsAliasHeadersAndOnlyTheClocksSection) {
  const std::vector<std::string> lines = {
      "GFXCLK:", "1: 2000Mhz", "FCLK:", "0: 1000Mhz", "OD_VDDC_CURVE:", "0: 700Mhz 800mV"};
  uint64_t mhz = 0;
  ASSERT_TRUE(od_clock_level_mhz(lines, RSMI_CLK_TYPE_SYS, 1, &mhz));
  EXPECT_EQ(mhz, 2000u);
  ASSERT_TRUE(od_clock_level_mhz(lines, RSMI_CLK_TYPE_DF, 0, &mhz));
  EXPECT_EQ(mhz, 1000u);
  EXPECT_FALSE(od_clock_level_mhz(lines, RSMI_CLK_TYPE_SYS, 0, &mhz));
  EXPECT_FALSE(od_clock_level_mhz(lines, RSMI_CLK_TYPE_MEM, 0, &mhz));
}

TEST(GpuUnit, OdStageAndCommitUndoesNothingWhenTheCommitSucceeds) {
  FakeOdFile od;
  EXPECT_EQ(od_stage_and_commit(od.writer(), "s 1 1500\n", {"s 1 2100\n"}), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(od.writes, (std::vector<std::string>{"s 1 1500\n", "c"}));
}

// The driver keeps a limit whose commit it rejects, and every later commit fails on it: the
// level is staged again as it was.
TEST(GpuUnit, OdStageAndCommitStagesTheLevelAgainWhenTheCommitFails) {
  FakeOdFile od;
  od.fails = {"c"};
  EXPECT_EQ(od_stage_and_commit(od.writer(), "s 1 1\n", {"s 1 2100\n"}), RSMI_STATUS_INVALID_ARGS);
  EXPECT_EQ(od.writes, (std::vector<std::string>{"s 1 1\n", "c", "s 1 2100\n"}));
}

// A limit that the driver rejects when it is staged: nothing is committed, and the level is
// staged again as it was, in case the driver kept the rejected value.
TEST(GpuUnit, OdStageAndCommitStagesTheLevelAgainWhenTheStageFails) {
  FakeOdFile od;
  od.fails = {"s 1 9999\n"};
  EXPECT_EQ(od_stage_and_commit(od.writer(), "s 1 9999\n", {"s 1 2100\n"}),
            RSMI_STATUS_INVALID_ARGS);
  EXPECT_EQ(od.writes, (std::vector<std::string>{"s 1 9999\n", "s 1 2100\n"}));
}

}  // namespace
