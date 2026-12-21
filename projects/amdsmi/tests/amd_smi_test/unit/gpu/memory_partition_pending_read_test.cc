// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for rsmi_dev_memory_partition_pending_get() on a fake
// card directory appended to the rocm_smi device list. Exercises the real
// sysfs read path (current_memory_partition's optional second line), on
// top of the pure parser covered by memory_partition_pending_parse_test.cc.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <linux/capability.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"

namespace {

namespace fs = std::filesystem;

class FakeCard {
 public:
  explicit FakeCard(const std::string& current_file_content) {
    std::string root = (fs::temp_directory_path() / "amdsmitst_nps_pending_XXXXXX").string();
    if (mkdtemp(root.data()) == nullptr) {
      return;
    }
    root_ = root;
    fs::create_directories(card() / "device");
    std::ofstream(current_file()) << current_file_content;
    amd::smi::RocmSMI& smi = amd::smi::RocmSMI::getInstance();
    index_ = static_cast<uint32_t>(smi.devices().size());
    smi.devices().push_back(std::make_shared<amd::smi::Device>(card().string(), &smi.getEnv()));
  }
  ~FakeCard() {
    if (root_.empty()) {
      return;
    }
    amd::smi::RocmSMI::getInstance().devices().resize(index_);
    std::error_code ec;
    fs::remove_all(root_, ec);
  }
  FakeCard(const FakeCard&) = delete;
  FakeCard& operator=(const FakeCard&) = delete;

  bool ok() const { return !root_.empty(); }
  uint32_t index() const { return index_; }
  fs::path current_file() const { return card() / "device" / "current_memory_partition"; }

 private:
  fs::path card() const { return root_ / "amdsmitst_nps_pending_card"; }

  fs::path root_;
  uint32_t index_ = 0;
};

// Root bypasses file modes through CAP_DAC_OVERRIDE and, independently,
// CAP_DAC_READ_SEARCH (which alone lets root read past permission checks);
// without dropping both, a 0000 file genuinely refuses root's reads the way
// a permission-denied sysfs attribute does. Same mechanism as
// memory_partition_set_test.cc's write-side tests.
class ScopedNoDacOverride {
 public:
  ScopedNoDacOverride() {
    if (syscall(SYS_capget, &header_, saved_) != 0) {
      error_ = errno;
      return;
    }
    __user_cap_data_struct reduced[2] = {saved_[0], saved_[1]};
    reduced[CAP_TO_INDEX(CAP_DAC_OVERRIDE)].effective &= ~CAP_TO_MASK(CAP_DAC_OVERRIDE);
    reduced[CAP_TO_INDEX(CAP_DAC_READ_SEARCH)].effective &= ~CAP_TO_MASK(CAP_DAC_READ_SEARCH);
    dropped_ = syscall(SYS_capset, &header_, reduced) == 0;
    error_ = dropped_ ? 0 : errno;
  }
  ~ScopedNoDacOverride() {
    if (dropped_ && syscall(SYS_capset, &header_, saved_) != 0) {
      ADD_FAILURE() << "could not restore CAP_DAC_OVERRIDE/CAP_DAC_READ_SEARCH: "
                    << std::strerror(errno);
    }
  }
  int error() const { return error_; }
  ScopedNoDacOverride(const ScopedNoDacOverride&) = delete;
  ScopedNoDacOverride& operator=(const ScopedNoDacOverride&) = delete;

 private:
  __user_cap_header_struct header_{_LINUX_CAPABILITY_VERSION_3, 0};
  __user_cap_data_struct saved_[2] = {};
  bool dropped_ = false;
  int error_ = 0;
};

}  // namespace

TEST(GpuUnit, MemoryPartitionPendingGetTwoLineReportsDriverReload) {
  FakeCard card("NPS1\nP: NPS2 A: D\n");
  ASSERT_TRUE(card.ok());

  char pending[16] = {};
  rsmi_memory_partition_pending_action_t action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  ASSERT_EQ(rsmi_dev_memory_partition_pending_get(card.index(), pending, sizeof(pending), &action),
            RSMI_STATUS_SUCCESS);
  EXPECT_STREQ(pending, "NPS2");
  EXPECT_EQ(action, RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
}

TEST(GpuUnit, MemoryPartitionPendingGetSingleLineReportsNoPending) {
  FakeCard card("NPS1\n");
  ASSERT_TRUE(card.ok());

  char pending[16] = {};
  rsmi_memory_partition_pending_action_t action =
      RSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD;
  ASSERT_EQ(rsmi_dev_memory_partition_pending_get(card.index(), pending, sizeof(pending), &action),
            RSMI_STATUS_SUCCESS);
  EXPECT_STREQ(pending, "UNKNOWN");
  EXPECT_EQ(action, RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE);
}

TEST(GpuUnit, MemoryPartitionPendingGetInvalidDeviceIndexIsInvalidArgs) {
  char pending[16] = {};
  rsmi_memory_partition_pending_action_t action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  EXPECT_EQ(rsmi_dev_memory_partition_pending_get(
                static_cast<uint32_t>(amd::smi::RocmSMI::getInstance().devices().size()) + 1000,
                pending, sizeof(pending), &action),
            RSMI_STATUS_INVALID_ARGS);
}

TEST(GpuUnit, MemoryPartitionPendingGetNullOutputsAreInvalidArgs) {
  FakeCard card("NPS1\n");
  ASSERT_TRUE(card.ok());
  rsmi_memory_partition_pending_action_t action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  EXPECT_EQ(rsmi_dev_memory_partition_pending_get(card.index(), nullptr, 16, &action),
            RSMI_STATUS_INVALID_ARGS);

  char pending[16] = {};
  EXPECT_EQ(rsmi_dev_memory_partition_pending_get(card.index(), pending, sizeof(pending), nullptr),
            RSMI_STATUS_INVALID_ARGS);
}

// A genuine sysfs read failure (here: permission denied) is distinct from
// "file absent" (-> NOT_SUPPORTED, see MemoryPartitionPendingGetSingleLine...
// not covered here) and must propagate as its own error, not collapse into
// the UNKNOWN/NONE "nothing pending" defaults.
TEST(GpuUnit, MemoryPartitionPendingGetUnreadableFileIsPermissionError) {
  FakeCard card("NPS1\nP: NPS2 A: D\n");
  ASSERT_TRUE(card.ok());
  ASSERT_EQ(chmod(card.current_file().c_str(), 0000), 0);

  ScopedNoDacOverride no_override;
  const int probe = open(card.current_file().c_str(), O_RDONLY);
  if (probe >= 0) {
    close(probe);
    GTEST_SKIP() << (no_override.error() != 0 ? std::strerror(no_override.error())
                                              : "the unreadable file is still readable");
  }

  char pending[16] = {};
  rsmi_memory_partition_pending_action_t action = RSMI_MEMORY_PARTITION_PENDING_ACTION_NONE;
  EXPECT_EQ(rsmi_dev_memory_partition_pending_get(card.index(), pending, sizeof(pending), &action),
            RSMI_STATUS_PERMISSION);
}
