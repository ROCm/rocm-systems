// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A secondary compute partition reads the partition mode of its GPU from the GPU's PCI device.
// amdgpu creates the partition attributes only on the PCI device. The render node of a secondary
// partition belongs to an amdgpu_xcp platform device, so a container given only that partition
// saw no mode. Runs the real discovery over a fake KFD, DRM and PCI tree, with no GPU.

#include <gtest/gtest.h>
#include <sys/inotify.h>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <limits>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_main.h"
#include "test_fixture_utils.h"

namespace {

namespace fs = std::filesystem;
using amd::smi::testing::RunAsUnprivilegedUser;
using amd::smi::testing::ScopedFileWatch;
using amd::smi::testing::ScopedOverride;

constexpr uint32_t kNode = 1;
constexpr uint32_t kBus = 0x85;
constexpr uint32_t kPartition = 1;
constexpr const char* kParent = "pci/0000:85:00.0/";

// KFD reports the partition at the address of its GPU, with the partition index in the function
// bits. Its render node belongs to the platform device amdgpu_xcp_3, not to the PCI device.
void WriteSecondaryPartition(FakeSysfsTree& tree) {
  tree.WriteFile(std::to_string(kNode) + "/gpu_id", "4242\n");
  tree.WriteFile(std::to_string(kNode) + "/properties",
                 "hive_id 0\nsimd_arrays_per_engine 1\narray_count 1\ncu_per_simd_array 1\n"
                 "location_id " +
                     std::to_string((kBus << 8) | kPartition) +
                     "\ndomain 0\ndrm_render_minor 129\n");
  tree.WriteFile(std::to_string(kNode) + "/io_links/.keep", "");
  tree.WriteFile("amdgpu_xcp_3/drm/card1/.keep", "");
  tree.WriteFile("amdgpu_xcp_3/drm/renderD129/.keep", "");
  const fs::path root(tree.root());
  fs::create_directory(root / "renderD129");
  fs::create_directory_symlink("../amdgpu_xcp_3", root / "renderD129" / "device");
  fs::create_directory_symlink("renderD129", root / "card1");
}

void WriteParent(FakeSysfsTree& tree, const std::string& mode, const std::string& isolation) {
  const std::string parent = kParent;
  tree.WriteFile(parent + "current_compute_partition", mode + "\n");
  tree.WriteFile(parent + "available_compute_partition", "SPX, DPX, QPX, CPX\n");
  tree.WriteFile(parent + "compute_partition_config/supported_xcp_configs", "SPX, DPX, QPX, CPX\n");
  tree.WriteFile(parent + "current_memory_partition", "NPS1\n");
  tree.WriteFile(parent + "available_memory_partition", "NPS1, NPS4\n");
  tree.WriteFile(parent + "enforce_isolation", isolation + "\n");
}

class PciRoot {
 public:
  explicit PciRoot(const FakeSysfsTree& tree, const std::string& dir = "pci")
      : guard_(amd::smi::test_hooks::SysfsPciDevicesRoot,
               amd::smi::test_hooks::SetSysfsPciDevicesRoot, tree.root() + "/" + dir) {}

 private:
  ScopedOverride<std::string> guard_;
};

}  // namespace

TEST(GpuUnit, SecondaryPartitionReportsTheModeOfItsGpu) {
  FakeSysfsTree tree;
  WriteSecondaryPartition(tree);
  WriteParent(tree, "DPX", "0 0");
  PciRoot pci(tree);
  FakeKfdTopology topology(tree);
  const amdsmi_processor_handle handle = topology.handle(kNode);

  amdsmi_accelerator_partition_profile_t profile{};
  uint32_t partition_id[8] = {};
  ASSERT_EQ(amdsmi_get_gpu_accelerator_partition_profile(handle, &profile, partition_id),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(profile.profile_type, AMDSMI_ACCELERATOR_PARTITION_DPX);
  EXPECT_EQ(profile.num_partitions, 2u);
  EXPECT_EQ(profile.profile_index, 1u);
  EXPECT_EQ(profile.memory_caps.nps_flags.nps4_cap, 1u);
  EXPECT_EQ(partition_id[0], kPartition);

  char mode[16] = {};
  ASSERT_EQ(amdsmi_get_gpu_compute_partition(handle, mode, sizeof(mode)), AMDSMI_STATUS_SUCCESS);
  EXPECT_STREQ(mode, "DPX");
  char nps[16] = {};
  ASSERT_EQ(amdsmi_get_gpu_memory_partition(handle, nps, sizeof(nps)), AMDSMI_STATUS_SUCCESS);
  EXPECT_STREQ(nps, "NPS1");
  amdsmi_memory_partition_config_t memory_config{};
  ASSERT_EQ(amdsmi_get_gpu_memory_partition_config(handle, &memory_config), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(memory_config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
  EXPECT_EQ(memory_config.partition_caps.nps_flags.nps4_cap, 1u);
  uint32_t isolation = 1;
  ASSERT_EQ(amdsmi_get_gpu_process_isolation(handle, &isolation), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(isolation, 0u);
  // The support probe agrees with the read.
  EXPECT_EQ(amdsmi_get_gpu_process_isolation(handle, nullptr), AMDSMI_STATUS_INVAL);
  // A direct rsmi getter reads only the partition's own files, and its probe agrees.
  uint32_t own_isolation = 0;
  EXPECT_EQ(rsmi_dev_process_isolation_get(0, nullptr), RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(rsmi_dev_process_isolation_get(0, &own_isolation), RSMI_STATUS_NOT_SUPPORTED);
  char own[16] = {};
  EXPECT_EQ(rsmi_dev_compute_partition_get(0, own, sizeof(own)), RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(rsmi_dev_memory_partition_get(0, own, sizeof(own)), RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(rsmi_dev_memory_partition_capabilities_get(0, own, sizeof(own)),
            RSMI_STATUS_NOT_SUPPORTED);
}

// CPX has no fixed partition count. Without gpu_metrics, the count is the number of per-partition
// values in the GPU's enforce_isolation.
TEST(GpuUnit, SecondaryCpxPartitionCountsThePartitionsOfItsGpu) {
  FakeSysfsTree tree;
  WriteSecondaryPartition(tree);
  WriteParent(tree, "CPX", "0 0 0 0 0 0 0 0");
  PciRoot pci(tree);
  FakeKfdTopology topology(tree);

  amdsmi_accelerator_partition_profile_t profile{};
  uint32_t partition_id[8] = {};
  ASSERT_EQ(
      amdsmi_get_gpu_accelerator_partition_profile(topology.handle(kNode), &profile, partition_id),
      AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(profile.profile_type, AMDSMI_ACCELERATOR_PARTITION_CPX);
  EXPECT_EQ(profile.num_partitions, 8u);

  // A single value or a partly numeric line is not a per-partition list.
  for (const char* isolation : {"0", "0 0 x 0"}) {
    tree.WriteFile(std::string(kParent) + "enforce_isolation", std::string(isolation) + "\n");
    profile = {};
    ASSERT_EQ(amdsmi_get_gpu_accelerator_partition_profile(topology.handle(kNode), &profile,
                                                           partition_id),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(profile.num_partitions, std::numeric_limits<uint32_t>::max()) << isolation;
  }
}

// A set on a secondary partition, through amd_smi or rsmi, and the profile config getter that tries
// a set per profile, fail with NOT_SUPPORTED, also for the GPU's current mode, and do not open the
// GPU's attributes, which only the getters read. A caller that is not root gets NO_PERM unless the
// root hook is set.
TEST(GpuUnit, SecondaryPartitionSetsAreNotSupported) {
  FakeSysfsTree tree;
  WriteSecondaryPartition(tree);
  WriteParent(tree, "DPX", "0 0");
  PciRoot pci(tree);
  FakeKfdTopology topology(tree);
  const amdsmi_processor_handle handle = topology.handle(kNode);
  ASSERT_EQ(amd::smi::RocmSMI::getInstance().devices().size(), 1u);
  std::deque<ScopedFileWatch> watches;
  for (const char* file :
       {"current_compute_partition", "available_compute_partition",
        "compute_partition_config/supported_xcp_configs", "current_memory_partition",
        "available_memory_partition", "enforce_isolation"}) {
    watches.emplace_back(tree.root() + "/" + kParent + file, IN_OPEN);
    if (!watches.back().IsAvailable()) GTEST_SKIP() << "inotify cannot watch " << file;
  }
  const auto set_mode = [handle] {
    return amdsmi_set_gpu_compute_partition(handle, AMDSMI_COMPUTE_PARTITION_DPX);
  };
  EXPECT_EQ(RunAsUnprivilegedUser(set_mode), AMDSMI_STATUS_NO_PERM);
  const ScopedOverride<bool> root(amd::smi::test_hooks::AssumeRoot,
                                  amd::smi::test_hooks::SetAssumeRoot, true);
  EXPECT_EQ(RunAsUnprivilegedUser(set_mode), AMDSMI_STATUS_NOT_SUPPORTED);

  amdsmi_accelerator_partition_profile_config_t config{};
  EXPECT_EQ(amdsmi_get_gpu_accelerator_partition_profile_config(handle, &config),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amdsmi_set_gpu_compute_partition(handle, AMDSMI_COMPUTE_PARTITION_DPX),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amdsmi_set_gpu_compute_partition(handle, AMDSMI_COMPUTE_PARTITION_SPX),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amdsmi_set_gpu_accelerator_partition_profile(handle, 1), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amdsmi_set_gpu_memory_partition_mode(handle, AMDSMI_MEMORY_PARTITION_NPS1),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amdsmi_set_gpu_process_isolation(handle, 1), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(rsmi_dev_compute_partition_set(0, RSMI_COMPUTE_PARTITION_DPX),
            RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(rsmi_dev_memory_partition_set(0, RSMI_MEMORY_PARTITION_NPS1),
            RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(rsmi_dev_process_isolation_set(0, 1), RSMI_STATUS_NOT_SUPPORTED);

  for (ScopedFileWatch& watch : watches) EXPECT_EQ(watch.OpenCount(), 0u);
  char mode[16] = {};
  EXPECT_EQ(amdsmi_get_gpu_compute_partition(handle, mode, sizeof(mode)), AMDSMI_STATUS_SUCCESS);
  EXPECT_GT(watches.front().OpenCount(), 0u);
  EXPECT_EQ(tree.ReadFile(std::string(kParent) + "current_compute_partition"), "DPX");
  EXPECT_EQ(tree.ReadFile(std::string(kParent) + "current_memory_partition"), "NPS1");
  EXPECT_EQ(tree.ReadFile(std::string(kParent) + "enforce_isolation"), "0 0");
  EXPECT_FALSE(fs::exists(tree.root() + "/amdgpu_xcp_3/current_compute_partition"));
}

// A device whose render node belongs to a PCI device, for example an SR-IOV VF, reports only its
// own attributes, even when a PCI device at function 0 of its address has a mode.
TEST(GpuUnit, PciDeviceWithoutModeDoesNotReadAnotherFunction) {
  constexpr uint32_t kGpuNode = 1;
  constexpr uint32_t kGpuCard = 0;
  FakeSysfsTree tree;
  WriteGpuNode(tree, kGpuNode, kGpuCard, 4242);
  tree.WriteFile("pci/0000:02:00.0/current_compute_partition", "DPX\n");
  PciRoot pci(tree);
  FakeKfdTopology topology(tree);

  char mode[16] = {};
  EXPECT_EQ(amdsmi_get_gpu_compute_partition(topology.handle(kGpuNode), mode, sizeof(mode)),
            AMDSMI_STATUS_NOT_SUPPORTED);
}
