// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression tests for amdsmi_get_gpu_total_ecc_count()'s RAS enabled-blocks
// mask read, driven through the real, unmodified public API with a synthetic
// GPU registered via AMDSmiSystem and a real (hardware-inert) rocm_smi::Device
// -- no GPU required. See docs/design/faking-external-interfaces.md for the
// general pattern this instantiates.
//
// Guards the regression: a failed/malformed ras/features read previously fell
// through to AMDSMI_STATUS_SUCCESS with every ecc count left at 0,
// indistinguishable from a GPU that genuinely has no errors. It now propagates
// the failure so callers can tell "RAS state unknown" apart from a real zero.
// A cleanly-parsed 0x0 mask is a legitimate "no blocks enabled" reading,
// though, and must not be conflated with a failure.

#include <gtest/gtest.h>
#include <sys/inotify.h>
#include <sys/stat.h>

#include <cstdint>
#include <iostream>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "test_common.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::ScopedFileWatch;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;
namespace test_hooks = amd::smi::test_hooks;

// Fixture content for a real, arbitrary-but-valid RAS features mask, shared
// by every test that just needs "a mask that parses" rather than a specific
// bit pattern.
constexpr char kValidFeatureMaskLine[] = "feature mask: 0x1abf877\n";
constexpr char kZeroFeatureMaskLine[] = "feature mask: 0x0\n";
constexpr char kAllOnesFeatureMaskLine[] = "feature mask: 0xffffffffffffffff\n";
// SDMA | GFX | MMHUB with socket ID 7 packed into bits 31:29, as amdgpu does on multi-GPU systems.
constexpr char kSocketIdFeatureMaskLine[] = "feature mask: 0xe000000e\n";
constexpr uint64_t kSocketIdMaskBlocks =
    AMDSMI_GPU_BLOCK_SDMA | AMDSMI_GPU_BLOCK_GFX | AMDSMI_GPU_BLOCK_MMHUB;
// 64-bit layout: enable flag (bit 63), socket ID 3 (bits 62:60), then UCIE_PCS, OXRP, NBIO, NBIF
// and UMC as real blocks.
constexpr char kWideFeatureMaskLine[] = "feature mask: 0xb0000040e0000001\n";
constexpr uint64_t kWideMaskBlocks = AMDSMI_GPU_BLOCK_UCIE_PCS | AMDSMI_GPU_BLOCK_OXRP |
                                     AMDSMI_GPU_BLOCK_NBIO | AMDSMI_GPU_BLOCK_NBIF |
                                     AMDSMI_GPU_BLOCK_UMC;

// The call and its verbose printing, for a device stack the caller already built. Use it where
// building the stack inside the call would not work, such as in RunAsUnprivilegedUser().
amdsmi_status_t CallTotalEccCount_NoMock(amdsmi_processor_handle handle, const std::string& card,
                                         amdsmi_error_count_t* ec, amdsmi_status_t expected) {
  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_gpu_total_ecc_count", "card=" + card, verbose);
  amdsmi_status_t ret = amdsmi_get_gpu_total_ecc_count(handle, ec);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, ret, expected);
  return ret;
}

// Constructs the full synthetic device stack (rocm_smi::Device + AMDSmiDrm +
// AMDSmiGPUDevice + AMDSmiSystem registration) and calls the real public
// amdsmi_get_gpu_total_ecc_count() against it.
//
// `tree` supplies the SAME root to two independent things, which is why the
// production code and the test end up reading the exact same file:
//   1. The sysfs-root override the caller already pointed at tree.root() via
//      ScopedOverride, so smi_amdgpu_get_enabled_blocks() builds its path as
//      tree.root() + "/" + card + "/device/ras/features" -- e.g.
//      "/tmp/amdsmi_fake_sysfs_XXXXXX/card0/device/ras/features"
//      (production default, no override active: "/sys/class/drm/card0/device/ras/features").
//   2. The fake rocm_smi::Device's own path (tree.root() + "/" + card), used
//      only to satisfy SMIGPUDEVICE_MUTEX -- not read from in these tests.
amdsmi_status_t CallTotalEccCount(const FakeSysfsTree& tree, const std::string& card,
                                  amdsmi_error_count_t* ec, amdsmi_status_t expected) {
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + card);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), card, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);
  return CallTotalEccCount_NoMock(registration.handle(), card, ec, expected);
}

// Same synthetic device stack as CallTotalEccCount(), but calls
// amdsmi_get_gpu_ras_block_features_enabled() for a single block.
amdsmi_status_t CallFeaturesEnabled(const FakeSysfsTree& tree, const std::string& card,
                                    amdsmi_gpu_block_t block, amdsmi_ras_err_state_t* state,
                                    amdsmi_status_t expected) {
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + card);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), card, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_gpu_ras_block_features_enabled",
                     "card=" + card + ", block=" + GetBlockNameStr(block), verbose);
  amdsmi_status_t ret =
      amdsmi_get_gpu_ras_block_features_enabled(registration.handle(), block, state);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, ret, expected);
  return ret;
}

// Same synthetic device stack, calling amdsmi_get_gpu_ecc_enabled().
amdsmi_status_t CallEccEnabled(const FakeSysfsTree& tree, const std::string& card,
                               uint64_t* enabled_blocks, amdsmi_status_t expected) {
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + card);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), card, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_enabled", "card=" + card, verbose);
  amdsmi_status_t ret = amdsmi_get_gpu_ecc_enabled(registration.handle(), enabled_blocks);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, ret, expected);
  return ret;
}

// Same synthetic device stack, calling amdsmi_get_gpu_ecc_status() for a single block.
amdsmi_status_t CallEccStatus(const FakeSysfsTree& tree, const std::string& card,
                              amdsmi_gpu_block_t block, amdsmi_ras_err_state_t* state,
                              amdsmi_status_t expected) {
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + card);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), card, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_status",
                     "card=" + card + ", block=" + GetBlockNameStr(block), verbose);
  amdsmi_status_t ret = amdsmi_get_gpu_ecc_status(registration.handle(), block, state);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, ret, expected);
  return ret;
}

// Skips the assertion (rather than failing) when the watch itself couldn't be
// established -- see ScopedFileWatch::IsAvailable()'s doc comment.
void ExpectNoFileOpens(ScopedFileWatch& watch) {
  if (!watch.IsAvailable()) {
    std::cerr << "ScopedFileWatch unavailable; skipping OpenCount() assertion" << std::endl;
    return;
  }
  EXPECT_EQ(watch.OpenCount(), 0u);
}

TEST(GpuUnit, RAS_FEATURES__ValidMaskSucceeds) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
}

// Regression test: the accumulation loop only adds to *ec via +=; if the function
// didn't zero *ec up front, a caller-supplied struct holding stale values (e.g.
// reused across calls, as a real caller might) would leak straight through on
// AMDSMI_STATUS_SUCCESS. Writes a real per-block (UMC) count file so the final
// values are checked against the actual parsed counts, not just against zero --
// proving both that the stale sentinel didn't leak AND that accumulation works.
TEST(GpuUnit, RAS_FEATURES__ValidMaskOverwritesStaleOutput) {
  constexpr uint64_t kSentinelEccCount = 4242;
  constexpr uint64_t kUmcUncorrectable = 5;
  constexpr uint64_t kUmcCorrectable = 3;

  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);
  // kValidFeatureMaskLine enables the UMC block (bit 0); this is the file
  // amdsmi_get_gpu_ecc_count() reads for it.
  tree.WriteFile("card0/device/ras/umc_err_count", "ue: " + std::to_string(kUmcUncorrectable) +
                                                       "\nce: " + std::to_string(kUmcCorrectable) +
                                                       "\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  ec.correctable_count = ec.uncorrectable_count = ec.deferred_count = kSentinelEccCount;
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  // Neither the sentinel nor sentinel+real (accumulated onto stale data) --
  // exactly the real UMC counts, proving the reset happened before summing.
  constexpr const char* kLeakHint =
      "a result of sentinel + real count means *ec wasn't zeroed before accumulating";
  EXPECT_EQ(ec.correctable_count, kUmcCorrectable) << kLeakHint;
  EXPECT_EQ(ec.uncorrectable_count, kUmcUncorrectable) << kLeakHint;
  EXPECT_EQ(ec.deferred_count, 0u) << kLeakHint;
}

// ACA-based RAS exposes the UMC counts as ras/aca_umc; with the original umc_err_count absent they
// must be read from there.
TEST(GpuUnit, RAS_FEATURES__UmcCountFallsBackToAcaUmc) {
  constexpr uint64_t kAcaUncorrectable = 19;
  constexpr uint64_t kAcaCorrectable = 23;

  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);
  tree.WriteFile("card0/device/ras/aca_umc", "ue: " + std::to_string(kAcaUncorrectable) +
                                                 "\nce: " + std::to_string(kAcaCorrectable) + "\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(ec.uncorrectable_count, kAcaUncorrectable);
  EXPECT_EQ(ec.correctable_count, kAcaCorrectable);
}

// Two real blocks (UMC, SDMA) with distinct counts must sum correctly -- not
// overwrite each other -- proving accumulation works across blocks, not just
// within one. A third enabled block (GFX) has no err_count fixture, so its
// read fails; it must contribute 0 rather than garbage or abort the total.
TEST(GpuUnit, RAS_FEATURES__MultipleBlocksSumCorrectlyIgnoringUnreadableBlock) {
  constexpr uint64_t kUmcUncorrectable = 7;
  constexpr uint64_t kUmcCorrectable = 2;
  constexpr uint64_t kSdmaUncorrectable = 4;
  constexpr uint64_t kSdmaCorrectable = 1;
  // UMC (bit 0) | SDMA (bit 1) | GFX (bit 2).
  constexpr char kThreeBlockMaskLine[] = "feature mask: 0x7\n";

  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kThreeBlockMaskLine);
  tree.WriteFile("card0/device/ras/umc_err_count", "ue: " + std::to_string(kUmcUncorrectable) +
                                                       "\nce: " + std::to_string(kUmcCorrectable) +
                                                       "\n");
  tree.WriteFile("card0/device/ras/sdma_err_count",
                 "ue: " + std::to_string(kSdmaUncorrectable) +
                     "\nce: " + std::to_string(kSdmaCorrectable) + "\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(ec.uncorrectable_count, kUmcUncorrectable + kSdmaUncorrectable);
  EXPECT_EQ(ec.correctable_count, kUmcCorrectable + kSdmaCorrectable);
  EXPECT_EQ(ec.deferred_count, 0u);
}

// The PR's core performance claim: the mask is read exactly once per
// amdsmi_get_gpu_total_ecc_count() call, not once per RAS block (up to 39
// reads pre-fix). A multi-block mask exercises the full block-iteration
// loop, so a regression back to the old per-block read pattern would be
// caught here. Uses a real inotify watch (ScopedFileWatch) rather than an
// in-process counter -- see docs/design/faking-external-interfaces.md's
// "Monitoring file operations in tests" section for why.
TEST(GpuUnit, RAS_FEATURES__ReadsMaskExactlyOncePerCall) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  // IN_ACCESS is also watched so back-to-back IN_OPEN events can't coalesce
  // in the inotify queue -- see faking-external-interfaces.md's "Limitation:
  // inotify can't exactly count back-to-back identical events" section.
  ScopedFileWatch watch(tree.root() + "/card0/device/ras/features", IN_OPEN | IN_ACCESS);
  if (!watch.IsAvailable()) {
    GTEST_SKIP() << "inotify watch unavailable in this environment";
  }

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(watch.OpenCount(), 1u);
}

// A cleanly-parsed 0x0 is a legitimate "no RAS blocks enabled" reading on real
// hardware (RAS present but disabled), not a read failure -- it must succeed
// with a zeroed total rather than being conflated with a malformed mask.
TEST(GpuUnit, RAS_FEATURES__ZeroMaskSucceedsWithZeroedOutput) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kZeroFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(ec.correctable_count, 0u);
  EXPECT_EQ(ec.uncorrectable_count, 0u);
  EXPECT_EQ(ec.deferred_count, 0u);
}

// 0x0 is a legitimate mask for the per-block API too: SUCCESS with every block DISABLED.
TEST(GpuUnit, RAS_FEATURES__BlockFeaturesZeroMaskReportsDisabled) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kZeroFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(CallFeaturesEnabled(tree, "card0", AMDSMI_GPU_BLOCK_UMC, &state, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_DISABLED);
}

// kValidFeatureMaskLine (0x1abf877) has bit 0 (UMC) set and bit 3 (MMHUB) clear.
TEST(GpuUnit, RAS_FEATURES__BlockFeaturesValidMaskReportsPerBlockState) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(CallFeaturesEnabled(tree, "card0", AMDSMI_GPU_BLOCK_UMC, &state, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_ENABLED);
  EXPECT_EQ(
      CallFeaturesEnabled(tree, "card0", AMDSMI_GPU_BLOCK_MMHUB, &state, AMDSMI_STATUS_SUCCESS),
      AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_DISABLED);
}

// The socket ID shares bit positions with NBIF, NBIO and OXRP; it must not read as those blocks.
TEST(GpuUnit, RAS_FEATURES__BlockFeaturesSocketIdBitsAreNotBlocks) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kSocketIdFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  for (amdsmi_gpu_block_t block :
       {AMDSMI_GPU_BLOCK_NBIF, AMDSMI_GPU_BLOCK_NBIO, AMDSMI_GPU_BLOCK_OXRP}) {
    amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
    EXPECT_EQ(CallFeaturesEnabled(tree, "card0", block, &state, AMDSMI_STATUS_SUCCESS),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_DISABLED) << GetBlockNameStr(block);
  }
  amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(CallFeaturesEnabled(tree, "card0", AMDSMI_GPU_BLOCK_GFX, &state, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_ENABLED);
}

// In the 64-bit layout bits 31:29 are real blocks and must stay ENABLED.
TEST(GpuUnit, RAS_FEATURES__BlockFeaturesWideMaskKeepsBlocksAboveBit28) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kWideFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  for (amdsmi_gpu_block_t block :
       {AMDSMI_GPU_BLOCK_UMC, AMDSMI_GPU_BLOCK_NBIF, AMDSMI_GPU_BLOCK_NBIO, AMDSMI_GPU_BLOCK_OXRP,
        AMDSMI_GPU_BLOCK_UCIE_PCS}) {
    amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
    EXPECT_EQ(CallFeaturesEnabled(tree, "card0", block, &state, AMDSMI_STATUS_SUCCESS),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_ENABLED) << GetBlockNameStr(block);
  }
  amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(
      CallFeaturesEnabled(tree, "card0", AMDSMI_GPU_BLOCK_SDMA, &state, AMDSMI_STATUS_SUCCESS),
      AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_DISABLED);
}

TEST(GpuUnit, RAS_FEATURES__EccEnabledDropsSocketIdBits) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kSocketIdFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  uint64_t enabled_blocks = UINT64_MAX;
  EXPECT_EQ(CallEccEnabled(tree, "card0", &enabled_blocks, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(enabled_blocks, kSocketIdMaskBlocks);
}

TEST(GpuUnit, RAS_FEATURES__EccEnabledWideMaskReturnsBlockBitsOnly) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kWideFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  uint64_t enabled_blocks = UINT64_MAX;
  EXPECT_EQ(CallEccEnabled(tree, "card0", &enabled_blocks, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(enabled_blocks, kWideMaskBlocks);
}

TEST(GpuUnit, RAS_FEATURES__EccStatusSocketIdBitsAreNotBlocks) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kSocketIdFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  for (amdsmi_gpu_block_t block :
       {AMDSMI_GPU_BLOCK_NBIF, AMDSMI_GPU_BLOCK_NBIO, AMDSMI_GPU_BLOCK_OXRP}) {
    amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
    EXPECT_EQ(CallEccStatus(tree, "card0", block, &state, AMDSMI_STATUS_SUCCESS),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_DISABLED) << GetBlockNameStr(block);
  }
  amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(CallEccStatus(tree, "card0", AMDSMI_GPU_BLOCK_GFX, &state, AMDSMI_STATUS_SUCCESS),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(state, AMDSMI_RAS_ERR_STATE_ENABLED);
}

// A garbled mask now fails instead of silently reporting every block DISABLED.
TEST(GpuUnit, RAS_FEATURES__BlockFeaturesNonHexTokenFails) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", "feature mask: garbage\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_ras_err_state_t state = AMDSMI_RAS_ERR_STATE_INVALID;
  EXPECT_EQ(
      CallFeaturesEnabled(tree, "card0", AMDSMI_GPU_BLOCK_UMC, &state, AMDSMI_STATUS_API_FAILED),
      AMDSMI_STATUS_API_FAILED);
}

TEST(GpuUnit, RAS_FEATURES__UlongMaxMaskFails) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kAllOnesFeatureMaskLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_API_FAILED),
            AMDSMI_STATUS_API_FAILED);
}

TEST(GpuUnit, RAS_FEATURES__EmptyFileFails) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", "");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_API_FAILED),
            AMDSMI_STATUS_API_FAILED);
}

TEST(GpuUnit, RAS_FEATURES__MissingValueTokenFails) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", "feature mask:\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_API_FAILED),
            AMDSMI_STATUS_API_FAILED);
}

TEST(GpuUnit, RAS_FEATURES__NonHexTokenFails) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", "feature mask: garbage\n");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_API_FAILED),
            AMDSMI_STATUS_API_FAILED);
}

// No fixture file written at all: the real ifstream-open-fail branch, through
// the real default sysfs root (no guard active).
TEST(GpuUnit, RAS_FEATURES__MissingFileNeverWrittenIsNotSupported) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;  // card0/device/ras/features intentionally never written
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_NOT_SUPPORTED),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

// File present, then removed mid-scenario: same NOT_SUPPORTED path, reached a
// second, distinct way.
TEST(GpuUnit, RAS_FEATURES__FileRemovedAfterCreationIsNotSupported) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);
  tree.RemoveFile("card0/device/ras/features");
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_NOT_SUPPORTED),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

// Permission-denied read (EACCES): a 0000 file read as an unprivileged user. Root would bypass the
// mode, so RunAsUnprivilegedUser() drops to "nobody" in a child when the suite runs as root.
TEST(GpuUnit, RAS_FEATURES__PermissionDeniedIsNotSupported) {
  constexpr mode_t kNoPermissions = 0000;

  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kValidFeatureMaskLine);

  // Constructed BEFORE SetPermissions() below, while the file is still
  // readable -- inotify_add_watch() itself needs read permission at
  // attach time, but once attached the watch keeps observing that inode
  // regardless of later permission changes (verified empirically; see
  // ScopedFileWatch's doc comment). This keeps the watch valid under both
  // root and non-root test runs.
  ScopedFileWatch watch(tree.root() + "/card0/device/ras/features", IN_OPEN);

  tree.SetPermissions("card0/device/ras/features", kNoPermissions);

  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  // Built here, as root: a forked child inherits it and only reads, so any fixture failure happens
  // in the parent, where gtest records it.
  ScopedRocmSmiDevice rocm_device(tree.root() + "/card0");
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), "card0", amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  auto read_total_ecc_count = [&] {
    amdsmi_error_count_t ec = {};
    return CallTotalEccCount_NoMock(registration.handle(), "card0", &ec,
                                    AMDSMI_STATUS_NOT_SUPPORTED);
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(read_total_ecc_count),
            AMDSMI_STATUS_NOT_SUPPORTED);
  ExpectNoFileOpens(watch);
}

// UMC (bit 0) | SDMA (bit 1): two enabled blocks, so a failure in one must not
// be hidden by the other succeeding.
constexpr char kUmcSdmaMaskLine[] = "feature mask: 0x3\n";
constexpr char kSdmaCountLine[] = "ue: 2\nce: 1\n";

// An enabled block whose count file can't be opened (EACCES) must surface
// NO_PERM instead of SUCCESS with an undercounted total.
TEST(GpuUnit, RAS_FEATURES__BlockReadPermissionDeniedReturnsNoPerm) {
  constexpr mode_t kNoPermissions = 0000;

  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kUmcSdmaMaskLine);
  tree.WriteFile("card0/device/ras/umc_err_count", "ue: 50\nce: 50\n");
  tree.WriteFile("card0/device/ras/sdma_err_count", kSdmaCountLine);
  tree.SetPermissions("card0/device/ras/umc_err_count", kNoPermissions);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  ScopedRocmSmiDevice rocm_device(tree.root() + "/card0");
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), "card0", amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  auto read_total_ecc_count = [&] {
    amdsmi_error_count_t ec = {};
    return CallTotalEccCount_NoMock(registration.handle(), "card0", &ec, AMDSMI_STATUS_NO_PERM);
  };
  EXPECT_EQ(amd::smi::testing::RunAsUnprivilegedUser(read_total_ecc_count), AMDSMI_STATUS_NO_PERM);
}

// An enabled block whose count file is empty must surface UNEXPECTED_DATA
// instead of SUCCESS with an undercounted total.
TEST(GpuUnit, RAS_FEATURES__EmptyBlockCountFileReturnsUnexpectedData) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  tree.WriteFile("card0/device/ras/features", kUmcSdmaMaskLine);
  tree.WriteFile("card0/device/ras/umc_err_count", "");
  tree.WriteFile("card0/device/ras/sdma_err_count", kSdmaCountLine);
  ScopedOverride<std::string> root_guard(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot,
                                         tree.root());

  amdsmi_error_count_t ec = {};
  EXPECT_EQ(CallTotalEccCount(tree, "card0", &ec, AMDSMI_STATUS_UNEXPECTED_DATA),
            AMDSMI_STATUS_UNEXPECTED_DATA);
}

}  // namespace
