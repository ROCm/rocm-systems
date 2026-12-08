// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Out-of-range arguments to per-GPU getters must return AMDSMI_STATUS_INVAL, never SUCCESS with
// data for a block or sensor that does not exist. Driven through the public API with a synthetic
// GPU, as in ras_features_test.cc; no GPU required.

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;
namespace test_hooks = amd::smi::test_hooks;

// Every defined block enabled, so a block that gets past the argument check reads as SUCCESS.
constexpr char kAllBlocksEnabledMaskLine[] = "feature mask: 0x7fffffffff\n";

// Each value is outside the contract "exactly one block from FIRST to LAST".
const uint64_t kInvalidBlocks[] = {
    AMDSMI_GPU_BLOCK_INVALID,
    static_cast<uint64_t>(AMDSMI_GPU_BLOCK_UMC) | static_cast<uint64_t>(AMDSMI_GPU_BLOCK_SDMA),
    12345,
    0xFFFFFFFF,
    static_cast<uint64_t>(AMDSMI_GPU_BLOCK_LAST) << 1,
    AMDSMI_GPU_BLOCK_RESERVED,
};

// A synthetic GPU registered with AMDSmiSystem whose ras/features enables every block.
class SyntheticGpu {
 public:
  SyntheticGpu()
      : root_guard_(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot, WriteTree(tree_)),
        rocm_device_(tree_.root() + "/card0"),
        gpu_device_(rocm_device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {}

  amdsmi_processor_handle handle() const { return registration_.handle(); }

 private:
  static std::string WriteTree(FakeSysfsTree& tree) {
    tree.WriteFile("card0/device/ras/features", kAllBlocksEnabledMaskLine);
    return tree.root();
  }

  FakeSysfsTree tree_;
  ScopedOverride<std::string> root_guard_;
  ScopedRocmSmiDevice rocm_device_;
  AMDSmiDrm drm_;
  AMDSmiGPUDevice gpu_device_;
  ScopedProcessorRegistration registration_;
};

TEST(GpuUnit, OUT_OF_RANGE_ARGS__EccStatusRejectsInvalidBlock) {
  ScopedAmdsmiInit smi_init;
  SyntheticGpu gpu;

  for (const auto value : kInvalidBlocks) {
    SCOPED_TRACE("block=" + std::to_string(value));
    const auto block = static_cast<amdsmi_gpu_block_t>(value);
    auto state = AMDSMI_RAS_ERR_STATE_INVALID;
    EXPECT_EQ(amdsmi_get_gpu_ecc_status(gpu.handle(), block, &state), AMDSMI_STATUS_INVAL);
    EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_INVALID);
    EXPECT_EQ(amdsmi_get_gpu_ecc_status(gpu.handle(), block, nullptr), AMDSMI_STATUS_INVAL);
  }
}

TEST(GpuUnit, OUT_OF_RANGE_ARGS__RasBlockFeaturesRejectsInvalidBlock) {
  ScopedAmdsmiInit smi_init;
  SyntheticGpu gpu;

  for (const auto value : kInvalidBlocks) {
    SCOPED_TRACE("block=" + std::to_string(value));
    const auto block = static_cast<amdsmi_gpu_block_t>(value);
    auto state = AMDSMI_RAS_ERR_STATE_INVALID;
    EXPECT_EQ(amdsmi_get_gpu_ras_block_features_enabled(gpu.handle(), block, &state),
              AMDSMI_STATUS_INVAL);
    EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_INVALID);
  }
}

// The last defined block is still accepted.
TEST(GpuUnit, OUT_OF_RANGE_ARGS__RasBlockFeaturesAcceptsLastBlock) {
  ScopedAmdsmiInit smi_init;
  SyntheticGpu gpu;

  auto state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(amdsmi_get_gpu_ras_block_features_enabled(gpu.handle(), AMDSMI_GPU_BLOCK_LAST, &state),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_ENABLED);
}

// The profile is device-wide; only index 0 exists.
TEST(GpuUnit, OUT_OF_RANGE_ARGS__PowerProfilePresetsRejectsNonzeroSensor) {
  ScopedAmdsmiInit smi_init;
  SyntheticGpu gpu;

  for (const uint32_t sensor_ind : {1u, 12345u, 0xFFFFFFFFu}) {
    SCOPED_TRACE("sensor_ind=" + std::to_string(sensor_ind));
    amdsmi_power_profile_status_t status = {};
    EXPECT_EQ(amdsmi_get_gpu_power_profile_presets(gpu.handle(), sensor_ind, &status),
              AMDSMI_STATUS_INVAL);
    EXPECT_EQ(amdsmi_get_gpu_power_profile_presets(gpu.handle(), sensor_ind, nullptr),
              AMDSMI_STATUS_INVAL);
  }
}

}  // namespace
