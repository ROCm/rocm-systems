// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression coverage for the current_memory_partition sysfs pending-state
// parser. current_memory_partition's second line (when present) reports a
// pending NPS mode change and the action required to apply it; this test
// exercises the pure-parsing logic directly -- no sysfs, root, or
// mock-sysfs overlay required.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "rocm_smi/rocm_smi_memory_partition_pending.h"

namespace {

using amd::smi::parse_memory_partition_pending;

TEST(GpuUnit, MemoryPartitionPendingParseTwoLineDriverReloadPending) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_UNKNOWN;
  rsmi_memory_partition_pending_action_t pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  std::vector<std::string> lines{"NPS1", "P: NPS2 A: D"};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_NPS2);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
}

TEST(GpuUnit, MemoryPartitionPendingParseTwoLineSystemRebootPending) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_UNKNOWN;
  rsmi_memory_partition_pending_action_t pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  std::vector<std::string> lines{"NPS1", "P: NPS2 A: S"};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_NPS2);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT);
}

// A second line whose "P:" mode matches the active (first-line) mode is a
// stale leftover from a mode change that was requested then cancelled by
// cycling back to the original mode -- report no pending change instead of
// the stale entry.
TEST(GpuUnit, MemoryPartitionPendingParseStaleSecondLineMatchingActiveIsNoPending) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "P: NPS1 A: D"};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE);
}

// No second line at all: a driver that doesn't report pending state. It applies
// a change with a reload, and whether one is pending is not known.
TEST(GpuUnit, MemoryPartitionPendingParseSingleLineIsDriverReload) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT;
  std::vector<std::string> lines{"NPS1"};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
}

// "P: NONE" is how a driver that reports pending state says nothing is pending.
TEST(GpuUnit, MemoryPartitionPendingParseNoneLineIsNoPending) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "P: NONE"};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE);
}

// Without the active-mode line there is no driver answer to go by.
TEST(GpuUnit, MemoryPartitionPendingParseEmptyInputIsUnknown) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

// A second line present but not matching "P: <mode> A: <D|S>" is reported so
// the caller can log it, and the pending state is unknown rather than
// propagating garbage.
TEST(GpuUnit, MemoryPartitionPendingParseMalformedSecondLineIsUnexpectedData) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "some unrelated line"};
  EXPECT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_UNEXPECTED_DATA);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

// Each of the following changes exactly one token of an otherwise well-formed second line, so
// each fails only its own specific check -- unlike "some unrelated line" above, which fails
// several checks at once and would still pass if any one of them were deleted.
TEST(GpuUnit, MemoryPartitionPendingParseTrailingTokenIsUnexpectedData) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "P: NPS2 A: D extra"};
  EXPECT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_UNEXPECTED_DATA);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

TEST(GpuUnit, MemoryPartitionPendingParseWrongPendingTagIsUnexpectedData) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "X: NPS2 A: D"};
  EXPECT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_UNEXPECTED_DATA);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

TEST(GpuUnit, MemoryPartitionPendingParseWrongActionTagIsUnexpectedData) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "P: NPS2 X: D"};
  EXPECT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_UNEXPECTED_DATA);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

TEST(GpuUnit, MemoryPartitionPendingParseUnknownModeNameIsUnexpectedData) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_NPS2;
  rsmi_memory_partition_pending_action_t pending_action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  std::vector<std::string> lines{"NPS1", "P: NPS3 A: D"};
  EXPECT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_UNEXPECTED_DATA);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

TEST(GpuUnit, MemoryPartitionPendingParseUnrecognizedActionCodeIsUnexpectedData) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_UNKNOWN;
  rsmi_memory_partition_pending_action_t pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  std::vector<std::string> lines{"NPS1", "P: NPS2 A: Z"};
  EXPECT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_UNEXPECTED_DATA);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

TEST(GpuUnit, MemoryPartitionPendingParseExtraWhitespaceIsTolerated) {
  rsmi_memory_partition_type_t pending_mode = RSMI_MEMORY_PARTITION_UNKNOWN;
  rsmi_memory_partition_pending_action_t pending_action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  std::vector<std::string> lines{"  NPS1  ", "  P:  NPS4   A:  D  "};
  ASSERT_EQ(parse_memory_partition_pending(lines, &pending_mode, &pending_action),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(pending_mode, RSMI_MEMORY_PARTITION_NPS4);
  EXPECT_EQ(pending_action, RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
}

}  // namespace
