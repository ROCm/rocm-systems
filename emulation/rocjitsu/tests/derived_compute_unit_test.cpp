// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file derived_compute_unit_test.cpp
/// @brief create_compute_unit(): a model's class derived from ExecComputeUnit,
/// completed with the ISA of the configured architecture.

#include "command_processor_placement_test_access.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit_isa.h"
#include "rocjitsu/vm/amdgpu/cu/spi.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/diagnostic.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

constexpr uint64_t kProgram = 0x1000;
constexpr uint32_t kMovS5 = 0xBE850087u;  // s_mov_b32 s5, 7
constexpr uint32_t kEndpgm = 0xBFB00000u; // s_endpgm

/// A clocked CU model: state of its own, built ahead of the ISA parts. Its
/// private config_ hides ComputeUnitCore's, so the ISA parts must not read the
/// core's configuration through this class.
class ClockedComputeUnit : public ExecComputeUnit<simdojo::ExecMode::CLOCKED> {
public:
  template <typename... CoreArgs>
  ClockedComputeUnit(uint32_t tag, CoreArgs &&...core)
      : ExecComputeUnit<simdojo::ExecMode::CLOCKED>(std::forward<CoreArgs>(core)...), config_{tag},
        slots_at_construction_(num_wf_slots()) {}

  uint32_t tag() const { return config_.tag; }
  uint32_t slots_at_construction() const { return slots_at_construction_; }

  /// A clocked pipeline learns of new work here, so count the wakeups that
  /// reach this layer rather than stopping at the shell or the ISA parts.
  void schedule_work() override {
    ++schedule_work_calls_;
    ExecComputeUnit<simdojo::ExecMode::CLOCKED>::schedule_work();
  }
  uint32_t schedule_work_calls() const { return schedule_work_calls_; }

private:
  struct ModelConfig {
    uint32_t tag;
  };
  const ModelConfig config_;
  const uint32_t slots_at_construction_;
  uint32_t schedule_work_calls_ = 0;
};

ComputeUnitCore::Config config_for(rocjitsu::IsaFamily arch, uint32_t slots = 2) {
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.num_wf_slots = slots;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  return config;
}

class DerivedComputeUnitTest : public ::testing::Test {
protected:
  void SetUp() override { l2.set_backing_memory(&memory); }

  GpuMemory memory{"derived_memory"};
  L2Cache l2{"derived_l2"};
};

TEST_F(DerivedComputeUnitTest, CompletesTheModelWithTheConfiguredIsa) {
  std::unique_ptr<ClockedComputeUnit> cu = create_compute_unit<ClockedComputeUnit>(
      "clocked_cu", config_for(rocjitsu::IsaFamily::Rdna4), &memory, &l2, {}, 42u);
  ASSERT_NE(cu, nullptr);
  EXPECT_EQ(cu->tag(), 42u);
  // The core is complete before ClockedComputeUnit's own state is built.
  EXPECT_EQ(cu->slots_at_construction(), 2u);
  EXPECT_EQ(cu->name(), "clocked_cu");
  using Rdna4Cu = IsaExecComputeUnit<simdojo::ExecMode::CLOCKED, rdna4::Isa, ClockedComputeUnit>;
  EXPECT_NE(dynamic_cast<Rdna4Cu *>(cu.get()), nullptr);
  EXPECT_EQ(cu->wf_size(), rdna4::Isa::WF_SIZE);
}

TEST_F(DerivedComputeUnitTest, ExecutesThroughTheModelClass) {
  std::unique_ptr<ClockedComputeUnit> cu = create_compute_unit<ClockedComputeUnit>(
      "clocked_cu", config_for(rocjitsu::IsaFamily::Rdna4), &memory, &l2, {}, 0u);
  memory.write32(kProgram, kMovS5);
  for (uint32_t i = 1; i <= 4; ++i)
    memory.write32(kProgram + i * 4, kEndpgm);
  EXPECT_EQ(cu->schedule_work_calls(), 0u);
  Wavefront *wave = cu->dispatch_wf(0, kProgram, 104, 256);
  ASSERT_NE(wave, nullptr);
  // The test drives each cycle itself below, so only this count shows that
  // dispatch woke the model's override, as a clocked pipeline needs it to.
  EXPECT_EQ(cu->schedule_work_calls(), 1u);
  cu->write_vgpr(wave->vgpr_alloc().base, 3, 0x1234u);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base, 3), 0x1234u);

  EXPECT_EQ(cu->run_issue_cycle(0b1), 0b1u);
  EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 5), 7u);
  EXPECT_EQ(cu->run_issue_cycle(0b1), 0b1u);
  EXPECT_TRUE(wave->is_halted());
}

TEST_F(DerivedComputeUnitTest, SelectsEachArchitecturesIsa) {
  std::unique_ptr<ClockedComputeUnit> cu = create_compute_unit<ClockedComputeUnit>(
      "clocked_cu", config_for(rocjitsu::IsaFamily::Cdna3), &memory, &l2, {}, 0u);
  using Cdna3Cu = IsaExecComputeUnit<simdojo::ExecMode::CLOCKED, cdna3::Isa, ClockedComputeUnit>;
  EXPECT_NE(dynamic_cast<Cdna3Cu *>(cu.get()), nullptr);
  EXPECT_EQ(cu->wf_size(), cdna3::Isa::WF_SIZE);
}

TEST_F(DerivedComputeUnitTest, ValidatesTheConfigurationLikeCreate) {
  const ComputeUnitCore::Config too_many_slots =
      config_for(rocjitsu::IsaFamily::Rdna4, rdna4::Isa::MAX_WF_SLOTS + 1);
  util::StringDiagnostic derived;
  EXPECT_EQ(create_compute_unit<ClockedComputeUnit>("clocked_cu", too_many_slots, &memory, &l2,
                                                    derived.emitter(), 0u),
            nullptr);
  EXPECT_THAT(derived.message(), testing::HasSubstr("num_wf_slots exceeds the ISA maximum"));
  util::StringDiagnostic created;
  EXPECT_EQ(ComputeUnitCore::create("cu", too_many_slots, &memory, &l2,
                                    simdojo::ExecMode::FUNCTIONAL, created.emitter()),
            nullptr);
  EXPECT_EQ(derived.message(), created.message());
}

/// A clocked CU model whose four SIMDs each own a VGPR file of 512.
class SimdFileCu : public ExecComputeUnit<simdojo::ExecMode::CLOCKED> {
public:
  template <typename... CoreArgs>
  explicit SimdFileCu(CoreArgs &&...core)
      : ExecComputeUnit<simdojo::ExecMode::CLOCKED>(std::forward<CoreArgs>(core)...) {}

  uint32_t capacity = 512;

protected:
  uint32_t simd_vgpr_capacity() const override { return capacity; }
  uint32_t wave_slot_simd(uint32_t slot) const override { return slot % 4; }
};

TEST_F(DerivedComputeUnitTest, PerSimdVgprFileLimitsAdmission) {
  std::unique_ptr<SimdFileCu> cu = create_compute_unit<SimdFileCu>(
      "simd_file_cu", config_for(rocjitsu::IsaFamily::Cdna3, 8), &memory, &l2, {});
  ASSERT_NE(cu, nullptr);
  // Eight slots, two a SIMD: two 256-VGPR waves fit a SIMD, two of 264 do not.
  EXPECT_TRUE(cu->can_accept_workgroup(8, 0, UINT32_MAX, 256));
  EXPECT_TRUE(cu->can_accept_workgroup(4, 0, UINT32_MAX, 264));
  EXPECT_FALSE(cu->can_accept_workgroup(5, 0, UINT32_MAX, 264));
  EXPECT_FALSE(cu->can_accept_workgroup(5, 0, UINT32_MAX, 512));
  // Without a VGPR count only slots and register blocks are checked.
  EXPECT_TRUE(cu->can_accept_workgroup(8));

  for (uint32_t slot = 0; slot < 4; ++slot) {
    Wavefront *wave = cu->dispatch_wf(0, kProgram, 104, 512);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->wf_id(), slot);
  }
  // Slots 4 to 7 are idle, but every SIMD's file is full.
  EXPECT_FALSE(cu->can_accept_workgroup(1, 0, UINT32_MAX, 8));
  EXPECT_EQ(cu->dispatch_wf(0, kProgram, 104, 8), nullptr);

  // A halted wave frees its SIMD's file; the next waves fill SIMD 2 only.
  cu->wf(2)->halt();
  EXPECT_TRUE(cu->can_accept_workgroup(2, 0, UINT32_MAX, 256));
  EXPECT_FALSE(cu->can_accept_workgroup(3, 0, UINT32_MAX, 256));
  // Every slot holds a scratch ID, its own index, so a limit of 6 excludes
  // slot 6 by its ID alone: of slots 2 and 6, only slot 2 meets both limits.
  cu->set_scratch_slots_per_cu(8);
  constexpr uint32_t kScratchLimit = 6;
  EXPECT_TRUE(cu->can_accept_workgroup(1, 0, kScratchLimit, 256));
  EXPECT_FALSE(cu->can_accept_workgroup(2, 0, kScratchLimit, 256));
  Wavefront *first = cu->dispatch_wf(0, kProgram, 104, 256, 0, kScratchLimit);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->wf_id(), 2u);
  EXPECT_EQ(cu->dispatch_wf(0, kProgram, 104, 256, 0, kScratchLimit), nullptr);
  Wavefront *second = cu->dispatch_wf(0, kProgram, 104, 256);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->wf_id(), 6u);
  EXPECT_EQ(cu->dispatch_wf(0, kProgram, 104, 256), nullptr);
}

TEST_F(DerivedComputeUnitTest, PerSimdVgprFileAndScratchLimitBothApply) {
  std::unique_ptr<SimdFileCu> cu = create_compute_unit<SimdFileCu>(
      "simd_file_cu", config_for(rocjitsu::IsaFamily::Cdna3, 8), &memory, &l2, {});
  ASSERT_NE(cu, nullptr);
  // Scratch IDs 6 to 13 belong to this CU, so a limit of 12 leaves slots 0 to 5.
  cu->set_scratch_slots_per_cu(6);
  cu->set_shader_engine_location(0, 1);
  constexpr uint32_t kScratchLimit = 12;
  EXPECT_TRUE(cu->can_accept_workgroup(6, 0, kScratchLimit, 256));
  EXPECT_FALSE(cu->can_accept_workgroup(7, 0, kScratchLimit, 256));
  // Slots 4 and 5 share SIMDs 0 and 1 with slots 0 and 1.
  EXPECT_TRUE(cu->can_accept_workgroup(4, 0, kScratchLimit, 264));
  EXPECT_FALSE(cu->can_accept_workgroup(5, 0, kScratchLimit, 264));

  for (uint32_t slot = 0; slot < 4; ++slot) {
    Wavefront *wave = cu->dispatch_wf(0, kProgram, 104, 264, 0, kScratchLimit);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->wf_id(), slot);
  }
  // Every SIMD has room for 248 more VGPRs, but only slots 4 and 5 are eligible.
  EXPECT_TRUE(cu->can_accept_workgroup(2, 0, kScratchLimit, 248));
  EXPECT_FALSE(cu->can_accept_workgroup(3, 0, kScratchLimit, 248));
  EXPECT_TRUE(cu->can_accept_workgroup(3, 0, UINT32_MAX, 248));
  for (uint32_t slot = 4; slot < 6; ++slot) {
    Wavefront *wave = cu->dispatch_wf(0, kProgram, 104, 248, 0, kScratchLimit);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->wf_id(), slot);
  }
  EXPECT_EQ(cu->dispatch_wf(0, kProgram, 104, 248, 0, kScratchLimit), nullptr);
}

/// Places a grid of three four-wave workgroups of 256 VGPRs per wave through a
/// command processor whose one CU is a 12-slot SimdFileCu, by the command
/// processor's own CU scan or through an SPI.
void place_groups_by_simd_files(GpuMemory &memory, L2Cache &l2, bool through_spi) {
  std::unique_ptr<SimdFileCu> cu = create_compute_unit<SimdFileCu>(
      "simd_file_cu", config_for(rocjitsu::IsaFamily::Cdna3, 12), &memory, &l2, {});
  ASSERT_NE(cu, nullptr);
  CommandProcessor cp{"simd_file_cp"};
  cp.add_compute_unit(cu.get());
  std::optional<ShaderProcessorInput> spi;
  if (through_spi) {
    spi.emplace(std::vector<ComputeUnitCore *>{cu.get()});
    cp.add_spi(&*spi);
  }
  ASSERT_EQ(CommandProcessorPlacementTestAccess::spis(cp).size(), through_spi ? 1u : 0u);

  DispatchEntry entry;
  entry.kind = DispatchPacketKind::Kernel;
  entry.dispatch_id = 1;
  entry.kernel_entry_pc = kProgram;
  entry.total_wgs = entry.grid_wgs_x = 3;
  entry.grid_yz_valid = true;
  entry.sgprs_per_wf = 104;
  entry.vgprs_per_wf = 256;
  entry.kernel_wave_size = 64;
  entry.wfs_per_workgroup = 4;
  entry.workgroup_size_x = 256;
  entry.grid_size_x = 3 * 256;

  // Two groups fill every SIMD's file. Slots 8 to 11 stay idle, but the third
  // group waits rather than failing its dispatch.
  EXPECT_EQ(CommandProcessorPlacementTestAccess::place(cp, entry),
            (std::pair{2u, VmAccessOutcome::Complete}));
  EXPECT_EQ(entry.dispatched_wgs, 2u);
  EXPECT_EQ(cu->num_wfs(), 8u);
  EXPECT_TRUE(cu->can_accept_workgroup(4));
  EXPECT_EQ(CommandProcessorPlacementTestAccess::place(cp, entry),
            (std::pair{0u, VmAccessOutcome::Complete}));

  // Retiring the first group frees half of each SIMD's file.
  CommandProcessorPlacementTestAccess::retire(cp, entry, 0);
  EXPECT_EQ(cu->num_wfs(), 4u);
  EXPECT_EQ(CommandProcessorPlacementTestAccess::place(cp, entry),
            (std::pair{1u, VmAccessOutcome::Complete}));
  EXPECT_EQ(entry.dispatched_wgs, 3u);
  EXPECT_EQ(cu->num_wfs(), 8u);
  CommandProcessorPlacementTestAccess::retire(cp, entry, 1);
  CommandProcessorPlacementTestAccess::retire(cp, entry, 2);
}

TEST_F(DerivedComputeUnitTest, CommandProcessorPlacesWorkgroupsBySimdFiles) {
  place_groups_by_simd_files(memory, l2, false);
}

TEST_F(DerivedComputeUnitTest, SpiPlacesWorkgroupsBySimdFiles) {
  place_groups_by_simd_files(memory, l2, true);
}

TEST_F(DerivedComputeUnitTest, ZeroSimdVgprCapacityAdmitsBySlots) {
  std::unique_ptr<SimdFileCu> cu = create_compute_unit<SimdFileCu>(
      "simd_file_cu", config_for(rocjitsu::IsaFamily::Cdna3, 8), &memory, &l2, {});
  ASSERT_NE(cu, nullptr);
  cu->capacity = 0;
  EXPECT_TRUE(cu->can_accept_workgroup(8, 0, UINT32_MAX, 512));
  for (uint32_t slot = 0; slot < 8; ++slot) {
    Wavefront *wave = cu->dispatch_wf(0, kProgram, 104, 512);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->wf_id(), slot);
  }
}

} // namespace
