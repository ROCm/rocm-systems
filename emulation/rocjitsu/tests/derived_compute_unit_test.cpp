// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file derived_compute_unit_test.cpp
/// @brief create_compute_unit(): a model's class derived from ExecComputeUnit,
/// completed with the ISA of the configured architecture.

#include "command_processor_placement_test_access.h"
#include "rocjitsu/config/checkpoint.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit_isa.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/cu/spi.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/soc.h"
#include "scoped_temp.h"
#include "util/diagnostic.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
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

TEST_F(DerivedComputeUnitTest, IdleCapacityCountsPerSimdVgprFiles) {
  std::unique_ptr<SimdFileCu> cu = create_compute_unit<SimdFileCu>(
      "simd_file_cu", config_for(rocjitsu::IsaFamily::Cdna3, 12), &memory, &l2, {});
  ASSERT_NE(cu, nullptr);
  // Twelve slots, three a SIMD. A 512-VGPR file holds one 264-VGPR wave, so
  // four of them fit and a five-wave workgroup does not.
  EXPECT_EQ(cu->idle_workgroup_capacity(5, 0, UINT32_MAX, 264), 0u);
  EXPECT_EQ(cu->idle_workgroup_capacity(4, 0, UINT32_MAX, 264), 1u);
  EXPECT_EQ(cu->idle_workgroup_capacity(4, 0, UINT32_MAX, 256), 2u);
  // Without a VGPR count only the slots count.
  EXPECT_EQ(cu->idle_workgroup_capacity(5), 2u);
  // A 1024-VGPR file holds three such waves, as many as its SIMD's slots.
  cu->capacity = 1024;
  EXPECT_EQ(cu->idle_workgroup_capacity(5, 0, UINT32_MAX, 264), 2u);
  EXPECT_EQ(cu->idle_workgroup_capacity(4, 0, UINT32_MAX, 512), 2u);
  // Scratch IDs 0 to 5 leave SIMDs 0 and 1 two slots each and SIMDs 2 and 3
  // one each; the files then hold two, two, one and one 512-VGPR waves.
  cu->set_scratch_slots_per_cu(12);
  EXPECT_EQ(cu->idle_workgroup_capacity(1, 0, 6, 512), 6u);
  cu->capacity = 512;
  EXPECT_EQ(cu->idle_workgroup_capacity(1, 0, 6, 512), 4u);
  EXPECT_EQ(cu->idle_workgroup_capacity(1, 0, 6, 256), 6u);
}

TEST_F(DerivedComputeUnitTest, FanOutSkipsAnXcdWhoseSimdFilesCannotHoldAWorkgroup) {
  // Two XCDs of one 12-slot CU each, whose SIMD files hold 512 and 1024 VGPRs.
  for (const bool owner_fits : {false, true}) {
    SCOPED_TRACE(owner_fits ? "the owner's SIMD files fit" : "the peer's SIMD files fit");
    ComputeUnitCore::Config config = config_for(rocjitsu::IsaFamily::Cdna3, 12);
    config.vgprs_per_wf = 512;
    std::array<std::unique_ptr<SimdFileCu>, 2> cus;
    for (uint32_t rank = 0; rank < cus.size(); ++rank) {
      cus[rank] = create_compute_unit<SimdFileCu>("simd_file_cu" + std::to_string(rank), config,
                                                  &memory, &l2, {});
      ASSERT_NE(cus[rank], nullptr);
    }
    cus[owner_fits ? 0 : 1]->capacity = 1024;
    CommandProcessor owner{"owner"}, peer{"peer"};
    owner.add_compute_unit(cus[0].get());
    peer.add_compute_unit(cus[1].get());
    owner.set_xcd_topology(0, {&owner, &peer});
    peer.set_xcd_topology(1, {&owner, &peer});

    // Four five-wave workgroups of 264 VGPRs per wave: a 512-VGPR file holds
    // one such wave, so that XCD's four SIMDs hold four of a group's five.
    DispatchEntry entry;
    entry.kind = DispatchPacketKind::Kernel;
    entry.dispatch_id = 1;
    entry.kernel_entry_pc = kProgram;
    entry.total_wgs = entry.grid_wgs_x = 4;
    entry.grid_yz_valid = true;
    entry.sgprs_per_wf = 104;
    entry.vgprs_per_wf = 264;
    entry.kernel_wave_size = 64;
    entry.wfs_per_workgroup = 5;
    entry.workgroup_size_x = 320;
    entry.grid_size_x = 4 * 320;
    EXPECT_EQ(CommandProcessorPlacementTestAccess::fits_when_idle(owner, entry), owner_fits);
    EXPECT_EQ(CommandProcessorPlacementTestAccess::fits_when_idle(peer, entry), !owner_fits);
    // The XCD that fits takes the whole grid.
    CommandProcessorPlacementTestAccess::fan_out(owner, entry);
    EXPECT_EQ(entry.total_wgs, owner_fits ? 4u : 0u);
  }
}

/// One XCD's CUs for a WGP fan-out test: their VGPR blocks and wave slots, in
/// SPI order. The SPI pairs them two by two, so an odd last CU stays unpaired.
struct WgpXcdCus {
  std::vector<uint32_t> vgprs;
  uint32_t slots = 2;
};

TEST_F(DerivedComputeUnitTest, WgpFanOutNeedsOnePairThatHoldsAWorkgroup) {
  struct Case {
    const char *name;
    std::array<WgpXcdCus, 2> xcds;
    uint32_t waves;
  };
  // XCD 0 cannot hold the workgroup on either half of a single WGP; XCD 1 can.
  const std::array cases = {
      // The unpaired CU has wide enough VGPR blocks, but only the pair runs
      // WGP-mode work.
      Case{"narrow pair and wide unpaired CU",
           {WgpXcdCus{{128, 128, 256}, 2}, WgpXcdCus{{256, 256}, 2}},
           1},
      // Each half has one slot, and a workgroup's waves run on one half.
      Case{"one slot a half", {WgpXcdCus{{256, 256}, 1}, WgpXcdCus{{256, 256}, 2}}, 2},
  };
  for (const Case &c : cases) {
    for (const uint32_t owner_rank : {0u, 1u}) {
      SCOPED_TRACE(testing::Message() << c.name << ", owner XCD " << owner_rank);
      std::array<std::vector<std::unique_ptr<ClockedComputeUnit>>, 2> cus;
      std::array<std::optional<ShaderProcessorInput>, 2> spis;
      std::array<std::unique_ptr<CommandProcessor>, 2> cps;
      for (uint32_t rank = 0; rank < 2; ++rank) {
        cps[rank] = std::make_unique<CommandProcessor>("wgp_cp" + std::to_string(rank));
        std::vector<ComputeUnitCore *> spi_cus;
        for (const uint32_t vgprs : c.xcds[rank].vgprs) {
          ComputeUnitCore::Config config =
              config_for(rocjitsu::IsaFamily::Rdna2, c.xcds[rank].slots);
          config.vgprs_per_wf = vgprs;
          cus[rank].push_back(create_compute_unit<ClockedComputeUnit>(
              "wgp_cu" + std::to_string(spi_cus.size()), config, &memory, &l2, {}, 0u));
          ASSERT_NE(cus[rank].back(), nullptr);
          spi_cus.push_back(cus[rank].back().get());
          cps[rank]->add_compute_unit(spi_cus.back());
        }
        spis[rank].emplace(std::move(spi_cus));
        cps[rank]->add_spi(&*spis[rank]);
      }
      const std::vector<CommandProcessor *> peers = {cps[0].get(), cps[1].get()};
      for (uint32_t rank = 0; rank < 2; ++rank) {
        cps[rank]->set_xcd_topology(rank, peers);
      }

      // Two WGP-mode workgroups of 256 VGPRs per Wave64 wave.
      DispatchEntry entry;
      entry.kind = DispatchPacketKind::Kernel;
      entry.dispatch_id = 1;
      entry.kernel_entry_pc = kProgram;
      entry.total_wgs = entry.grid_wgs_x = 2;
      entry.grid_yz_valid = true;
      entry.wgp_mode = true;
      entry.sgprs_per_wf = 104;
      entry.vgprs_per_wf = 256;
      entry.kernel_wave_size = 64;
      entry.wfs_per_workgroup = c.waves;
      entry.workgroup_size_x = 64 * c.waves;
      entry.grid_size_x = 2 * entry.workgroup_size_x;
      EXPECT_FALSE(CommandProcessorPlacementTestAccess::fits_when_idle(*cps[0], entry));
      EXPECT_TRUE(CommandProcessorPlacementTestAccess::fits_when_idle(*cps[1], entry));
      // XCD 1 takes the whole grid, whichever XCD owns the queue.
      CommandProcessorPlacementTestAccess::fan_out(*cps[owner_rank], entry);
      EXPECT_EQ(entry.total_wgs, owner_rank == 1 ? 2u : 0u);
    }
  }
}

/// A clocked CU model whose waves take scratch IDs from their shader engine.
class SharedScratchCu : public ExecComputeUnit<simdojo::ExecMode::CLOCKED> {
public:
  template <typename... CoreArgs>
  explicit SharedScratchCu(CoreArgs &&...core)
      : ExecComputeUnit<simdojo::ExecMode::CLOCKED>(std::forward<CoreArgs>(core)...) {}

  bool shared = true;

protected:
  bool shares_shader_engine_scratch_ids() const override { return shared; }
};

/// Three CUs of four slots and four scratch slots each: CUs 0 and 1 in shader
/// engine 0 (fixed IDs 0..3 and 4..7), CU 2 in shader engine 1 (IDs 0..3).
class ShaderEngineScratchTest : public DerivedComputeUnitTest {
protected:
  void SetUp() override {
    DerivedComputeUnitTest::SetUp();
    constexpr std::array<uint32_t, 3> engine = {0, 0, 1};
    constexpr std::array<uint32_t, 3> index = {0, 1, 0};
    for (uint32_t i = 0; i < 3; ++i) {
      cus.push_back(create_compute_unit<SharedScratchCu>("scratch_cu" + std::to_string(i),
                                                         config_for(rocjitsu::IsaFamily::Cdna3, 4),
                                                         &memory, &l2, {}));
      ASSERT_NE(cus.back(), nullptr);
      cus.back()->set_shader_engine_location(engine[i], index[i]);
      cp.add_compute_unit(cus.back().get());
    }
    cp.set_scratch_slots_per_cu(4);
  }

  CommandProcessor cp{"scratch_cp"};
  std::vector<std::unique_ptr<SharedScratchCu>> cus;
};

TEST_F(ShaderEngineScratchTest, AnyCuOfTheEngineHostsScratchWaves) {
  ASSERT_EQ(cp.scratch_waves_per_se(), 8u);
  constexpr uint32_t kLimit = 4;
  // CU 1's fixed IDs start at the limit, but it may take the engine's IDs.
  EXPECT_TRUE(cus[1]->can_accept_workgroup(4, 0, kLimit));
  for (uint32_t id = 0; id < 3; ++id) {
    Wavefront *wave = cus[1]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->scratch_scoreboard_id(), id);
  }
  // One ID is left in engine 0, whichever CU asks; engine 1 has all four.
  EXPECT_TRUE(cus[0]->can_accept_workgroup(1, 0, kLimit));
  EXPECT_FALSE(cus[0]->can_accept_workgroup(2, 0, kLimit));
  EXPECT_FALSE(cus[1]->can_accept_workgroup(2, 0, kLimit));
  EXPECT_TRUE(cus[2]->can_accept_workgroup(4, 0, kLimit));
  Wavefront *last = cus[0]->dispatch_wf(1, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(last, nullptr);
  EXPECT_EQ(last->scratch_scoreboard_id(), 3u);
  EXPECT_EQ(cus[0]->dispatch_wf(1, kProgram, 104, 32, 0, kLimit), nullptr);
  Wavefront *other_engine = cus[2]->dispatch_wf(2, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(other_engine, nullptr);
  EXPECT_EQ(other_engine->scratch_scoreboard_id(), 0u);

  // A halted wave frees its ID, the lowest free one, to any CU of its engine.
  cus[1]->wf(1)->halt();
  EXPECT_TRUE(cus[0]->can_accept_workgroup(1, 0, kLimit));
  Wavefront *reuse = cus[0]->dispatch_wf(1, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(reuse, nullptr);
  EXPECT_EQ(reuse->scratch_scoreboard_id(), 1u);

  // A dispatch without a scratch limit keeps the fixed IDs and holds none of
  // the engine's: CU 0's next slot is 2, its fixed ID 2.
  Wavefront *unlimited = cus[0]->dispatch_wf(3, kProgram, 104, 32);
  ASSERT_NE(unlimited, nullptr);
  EXPECT_EQ(unlimited->scratch_scoreboard_id(), 2u);
  cus[0]->wf(0)->halt();
  Wavefront *after = cus[1]->dispatch_wf(4, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(after, nullptr);
  EXPECT_EQ(after->scratch_scoreboard_id(), 3u);
}

TEST_F(ShaderEngineScratchTest, WaveIsAnnouncedWithItsEngineId) {
  constexpr uint32_t kLimit = 4;
  std::vector<uint32_t> announced;
  cus[1]->set_wave_reservation_handler(
      [&](Wavefront &wave) { announced.push_back(wave.scratch_scoreboard_id()); });
  // CU 1's slot 0 has fixed ID 4; the handler sees the engine ID 0 instead.
  Wavefront *wave = cus[1]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(wave, nullptr);
  EXPECT_THAT(announced, ::testing::ElementsAre(0u));
  EXPECT_EQ(cus[1]->shader_engine_scratch_id(0), std::optional<uint32_t>{0u});
  wave->halt();
  EXPECT_EQ(cus[1]->shader_engine_scratch_id(0), std::nullopt);
}

TEST_F(ShaderEngineScratchTest, RestoredWaveKeepsItsEngineId) {
  constexpr uint32_t kLimit = 4;
  // Restore a wave into CU 1's slot 2 holding engine ID 1, as a checkpoint
  // that saved it would.
  Wavefront *restored = cus[1]->dispatch_wf_at(2, 0, kProgram, 104, 32, 0, std::nullopt, 1u);
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(restored->scratch_scoreboard_id(), 1u);
  EXPECT_EQ(cus[1]->shader_engine_scratch_id(2), std::optional<uint32_t>{1u});
  // The engine counts the restored ID as held: CU 0 takes 0, 2 and 3.
  std::vector<uint32_t> ids;
  for (uint32_t i = 0; i < 3; ++i) {
    Wavefront *wave = cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
    ASSERT_NE(wave, nullptr);
    ids.push_back(wave->scratch_scoreboard_id());
  }
  EXPECT_THAT(ids, ::testing::ElementsAre(0u, 2u, 3u));
  EXPECT_EQ(cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit), nullptr);
  // A second wave cannot restore an ID a live wave of the engine holds, nor
  // one past the engine's scratch waves.
  EXPECT_EQ(cus[1]->dispatch_wf_at(3, 0, kProgram, 104, 32, 0, std::nullopt, 1u), nullptr);
  EXPECT_EQ(cus[0]->dispatch_wf_at(3, 0, kProgram, 104, 32, 0, std::nullopt, 2u), nullptr);
  EXPECT_EQ(cus[0]->dispatch_wf_at(3, 0, kProgram, 104, 32, 0, std::nullopt, 8u), nullptr);
  // The restored wave holds its ID until it halts.
  restored->halt();
  Wavefront *reuse = cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(reuse, nullptr);
  EXPECT_EQ(reuse->scratch_scoreboard_id(), 1u);
  // Without an ID the restored wave takes the slot's fixed ID and holds none.
  Wavefront *fixed = cus[2]->dispatch_wf_at(1, 0, kProgram, 104, 32, 0, std::nullopt);
  ASSERT_NE(fixed, nullptr);
  EXPECT_EQ(fixed->scratch_scoreboard_id(), 1u);
  EXPECT_EQ(cus[2]->shader_engine_scratch_id(1), std::nullopt);
}

TEST_F(ShaderEngineScratchTest, IdsStayBelowTheEnginesScratchWaves) {
  // Two scratch slots a CU: engine 0's fixed ranges end at ID 4, which bounds
  // a larger limit, and each CU still hosts two scratch waves at most.
  cp.set_scratch_slots_per_cu(2);
  ASSERT_EQ(cp.scratch_waves_per_se(), 4u);
  std::vector<uint32_t> ids;
  for (uint32_t i = 0; i < 2; ++i) {
    for (uint32_t cu = 0; cu < 2; ++cu) {
      Wavefront *wave = cus[cu]->dispatch_wf(0, kProgram, 104, 32, 0, 100);
      ASSERT_NE(wave, nullptr);
      ids.push_back(wave->scratch_scoreboard_id());
    }
  }
  EXPECT_THAT(ids, ::testing::ElementsAre(0u, 1u, 2u, 3u));
  EXPECT_FALSE(cus[0]->can_accept_workgroup(1, 0, 100));
  EXPECT_EQ(cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, 100), nullptr);
  // CU 1's slot 0 frees ID 1, which CU 0 cannot take: its two scratch slots
  // are in use. CU 1 takes it back.
  cus[1]->wf(0)->halt();
  EXPECT_FALSE(cus[0]->can_accept_workgroup(1, 0, 100));
  Wavefront *again = cus[1]->dispatch_wf(0, kProgram, 104, 32, 0, 100);
  ASSERT_NE(again, nullptr);
  EXPECT_EQ(again->scratch_scoreboard_id(), 1u);
}

TEST_F(ShaderEngineScratchTest, IdleCapacityCountsTheEnginesSharedIds) {
  // CU 1's fixed IDs, 4 to 7, are all at or past a limit of 4, but it may take
  // any of engine 0's four IDs below the limit.
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(1, 0, 4), 4u);
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(2, 0, 4), 2u);
  // Its four scratch slots bound it too, and below the limit it never holds
  // more IDs than the engine has.
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(1, 0, 100), 4u);
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(1, 0, 3), 3u);
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(4, 0, 3), 0u);
  // CUs that keep their fixed IDs count only the slots whose IDs are below it.
  for (auto &cu : cus)
    cu->shared = false;
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(1, 0, 4), 0u);
  EXPECT_EQ(cus[1]->idle_workgroup_capacity(1, 0, 6), 2u);
}

TEST_F(ShaderEngineScratchTest, FitsWhenIdleSharesTheEnginesIdsAmongItsCus) {
  DispatchEntry entry;
  entry.kind = DispatchPacketKind::Kernel;
  entry.dispatch_id = 1;
  entry.kernel_entry_pc = kProgram;
  entry.total_wgs = entry.grid_wgs_x = 2;
  entry.grid_yz_valid = true;
  entry.sgprs_per_wf = 104;
  entry.vgprs_per_wf = 32;
  entry.kernel_wave_size = 64;
  entry.wfs_per_workgroup = 1;
  entry.scratch_wave_limit_per_se = 4;
  // With only CU 1 enabled, its fixed IDs are past the limit, but it may take
  // the engine's.
  entry.enabled_cus = std::vector<ComputeUnitCore *>{cus[1].get()};
  EXPECT_TRUE(CommandProcessorPlacementTestAccess::fits_when_idle(cp, entry));
  for (auto &cu : cus)
    cu->shared = false;
  EXPECT_FALSE(CommandProcessorPlacementTestAccess::fits_when_idle(cp, entry));
  for (auto &cu : cus)
    cu->shared = true;

  // A cluster of two three-wave workgroups needs six of engine 0's IDs, and
  // only four are below the limit, although each of CUs 0 and 1 holds one
  // such workgroup alone.
  entry.enabled_cus = std::vector<ComputeUnitCore *>{cus[0].get(), cus[1].get()};
  entry.wfs_per_workgroup = 3;
  entry.cluster_size_x = 2;
  entry.cluster_size_y = entry.cluster_size_z = 1;
  ASSERT_EQ(cus[0]->idle_workgroup_capacity(3, 0, 4), 1u);
  ASSERT_EQ(cus[1]->idle_workgroup_capacity(3, 0, 4), 1u);
  EXPECT_FALSE(CommandProcessorPlacementTestAccess::fits_when_idle(cp, entry));
  // A limit of 6 leaves the engine IDs for both.
  entry.scratch_wave_limit_per_se = 6;
  EXPECT_TRUE(CommandProcessorPlacementTestAccess::fits_when_idle(cp, entry));
}

TEST_F(ShaderEngineScratchTest, FixedCusCannotRestoreAnEngineId) {
  for (auto &cu : cus)
    cu->shared = false;
  EXPECT_FALSE(cus[0]->takes_shader_engine_scratch_ids());
  EXPECT_EQ(cus[0]->dispatch_wf_at(0, 0, kProgram, 104, 32, 0, std::nullopt, 1u), nullptr);
  // The slot stays idle and keeps its fixed ID for a restore without one.
  Wavefront *fixed = cus[0]->dispatch_wf_at(0, 0, kProgram, 104, 32, 0, std::nullopt);
  ASSERT_NE(fixed, nullptr);
  EXPECT_EQ(fixed->scratch_scoreboard_id(), 0u);
}

TEST_F(DerivedComputeUnitTest, FanOutParticipantsFollowTheFirstCuThatHoldsAWorkgroup) {
  // Four XCDs of two four-slot CUs in shader engine 0, with four scratch slots
  // each. XCD 0's first CU has too narrow an SGPR block and XCD 1's both do.
  // XCDs 0 to 2 take the engine's scratch IDs; XCD 3's CUs keep their fixed
  // IDs, its first CU 4 to 7 and its second 0 to 3.
  struct XcdCus {
    std::array<uint32_t, 2> sgprs;
    bool shared;
  };
  constexpr std::array<XcdCus, 4> kXcds = {
      {{{96, 104}, true}, {{96, 96}, true}, {{104, 104}, true}, {{104, 104}, false}}};
  struct Xcds {
    std::array<std::array<std::unique_ptr<SharedScratchCu>, 2>, 4> cus;
    std::array<std::unique_ptr<CommandProcessor>, 4> cps;
  };
  const auto build = [&](Xcds &xcds) {
    std::vector<CommandProcessor *> peers;
    for (uint32_t rank = 0; rank < kXcds.size(); ++rank) {
      xcds.cps[rank] = std::make_unique<CommandProcessor>("fan_out_cp" + std::to_string(rank));
      for (uint32_t i = 0; i < 2; ++i) {
        ComputeUnitCore::Config config = config_for(rocjitsu::IsaFamily::Cdna3, 4);
        config.sgprs_per_wf = kXcds[rank].sgprs[i];
        auto &cu = xcds.cus[rank][i];
        cu = create_compute_unit<SharedScratchCu>(
            "fan_out_cu" + std::to_string(rank) + std::to_string(i), config, &memory, &l2, {});
        ASSERT_NE(cu, nullptr);
        cu->shared = kXcds[rank].shared;
        cu->set_shader_engine_location(0, kXcds[rank].shared ? i : 1 - i);
        xcds.cps[rank]->add_compute_unit(cu.get());
      }
      xcds.cps[rank]->set_scratch_slots_per_cu(4);
      peers.push_back(xcds.cps[rank].get());
    }
    for (uint32_t rank = 0; rank < kXcds.size(); ++rank) {
      xcds.cps[rank]->set_xcd_topology(rank, peers);
    }
  };

  struct Case {
    const char *name;
    uint32_t waves;
    uint32_t scratch_wave_limit_per_se;
    std::array<bool, 4> fits;
  };
  const std::array cases = {
      Case{"scratch-free single wave", 1, UINT32_MAX, {true, false, true, true}},
      // XCD 3's second CU holds the IDs below the limit.
      Case{"four waves under a limit of 4", 4, 4, {true, false, true, true}},
      Case{"two waves under a limit of 2", 2, 2, {true, false, true, true}},
      // No CU holds two waves under a limit of 1, nor five waves; every XCD
      // then takes a share.
      Case{"two waves under a limit of 1", 2, 1, {false, false, false, false}},
      Case{"five waves", 5, UINT32_MAX, {false, false, false, false}},
  };
  for (const Case &c : cases) {
    const auto participants = static_cast<uint32_t>(std::ranges::count(c.fits, true));
    for (uint32_t owner = 0; owner < kXcds.size(); ++owner) {
      SCOPED_TRACE(testing::Message() << c.name << ", owner XCD " << owner);
      Xcds xcds;
      build(xcds);
      if (HasFatalFailure()) {
        return;
      }
      CommandProcessor &cp = *xcds.cps[owner];
      DispatchEntry entry;
      entry.kind = DispatchPacketKind::Kernel;
      entry.dispatch_id = 1;
      entry.kernel_entry_pc = kProgram;
      entry.total_wgs = entry.grid_wgs_x = 12;
      entry.grid_yz_valid = true;
      entry.sgprs_per_wf = 104;
      entry.vgprs_per_wf = 32;
      entry.kernel_wave_size = 64;
      entry.wfs_per_workgroup = c.waves;
      entry.workgroup_size_x = 64 * c.waves;
      entry.grid_size_x = 12 * entry.workgroup_size_x;
      entry.scratch_wave_limit_per_se = c.scratch_wave_limit_per_se;
      EXPECT_EQ(CommandProcessorPlacementTestAccess::fits_when_idle(cp, entry), c.fits[owner]);
      // The XCDs that fit share the grid evenly, or all four do if none fits.
      CommandProcessorPlacementTestAccess::fan_out(cp, entry);
      const bool takes_share = participants == 0 || c.fits[owner];
      EXPECT_EQ(entry.total_wgs, takes_share ? 12 / (participants == 0 ? 4 : participants) : 0u);
    }
  }
}

std::string read_file(const std::string &path) {
  std::ifstream stream(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

TEST_F(DerivedComputeUnitTest, CheckpointRefusesAWaveHoldingAnEngineScratchId) {
  // One XCD whose shader engine holds two CUs that share scratch IDs.
  SoC soc("soc", &memory, rocjitsu::IsaFamily::Cdna3);
  auto *xcd = static_cast<Xcd *>(soc.add_child(std::make_unique<Xcd>("xcd")));
  auto *cp = static_cast<CommandProcessor *>(
      xcd->add_child(std::make_unique<CommandProcessor>("scratch_cp")));
  auto *engine = static_cast<ShaderEngine *>(xcd->add_child(std::make_unique<ShaderEngine>("se")));
  xcd->set_command_processor(cp);
  xcd->set_l2_cache(&l2);
  xcd->add_shader_engine(engine);
  std::array<SharedScratchCu *, 2> cus{};
  for (uint32_t i = 0; i < cus.size(); ++i) {
    std::unique_ptr<SharedScratchCu> cu = create_compute_unit<SharedScratchCu>(
        "scratch_cu" + std::to_string(i), config_for(rocjitsu::IsaFamily::Cdna3, 4), &memory, &l2,
        {});
    ASSERT_NE(cu, nullptr);
    cu->set_shader_engine_location(0, i);
    cus[i] = cu.get();
    engine->add_child(std::move(cu));
    engine->add_compute_unit(cus[i]);
    cp->add_compute_unit(cus[i]);
  }
  cp->set_scratch_slots_per_cu(4);
  ASSERT_TRUE(soc.add_xcd(xcd).succeeded());

  test::ScopedTempFile checkpoint;
  ASSERT_TRUE(checkpoint.initialize("rocjitsu-engine-scratch-"));
  ASSERT_TRUE(checkpoint.write("previous checkpoint"));
  // CU 1's slot 0 has fixed ID 4; under a limit of one it takes engine ID 0,
  // which a restored CU, rebuilt with fixed IDs, could not hold.
  Wavefront *wave = cus[1]->dispatch_wf(0, kProgram, 104, 32, 0, 1);
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(cus[1]->shader_engine_scratch_id(0), std::optional<uint32_t>{0u});
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(
      config::save_checkpoint(checkpoint.path(), soc, 0, {}, 1, diagnostic.emitter()).failed());
  EXPECT_THAT(diagnostic.message(), ::testing::HasSubstr("shader-engine scratch ID"));
  // Compare as a bool: on failure the file is a binary checkpoint.
  EXPECT_TRUE(read_file(checkpoint.path()) == "previous checkpoint");

  // Once the wave halts, nothing holds an engine ID and the save succeeds.
  wave->halt();
  util::StringDiagnostic saved;
  EXPECT_TRUE(
      config::save_checkpoint(checkpoint.path(), soc, 0, {}, 1, saved.emitter()).succeeded())
      << saved.message();
  EXPECT_TRUE(read_file(checkpoint.path()) != "previous checkpoint");
}

TEST_F(ShaderEngineScratchTest, AFixedCuKeepsItsEngineOnFixedIds) {
  // CU 1 keeps fixed IDs, which CU 0's waves could otherwise also take, so
  // engine 0 keeps fixed IDs throughout; engine 1 still shares.
  cus[1]->shared = false;
  EXPECT_FALSE(cus[0]->takes_shader_engine_scratch_ids());
  EXPECT_FALSE(cus[1]->takes_shader_engine_scratch_ids());
  EXPECT_TRUE(cus[2]->takes_shader_engine_scratch_ids());
  constexpr uint32_t kLimit = 4;
  EXPECT_FALSE(cus[1]->can_accept_workgroup(1, 0, kLimit));
  Wavefront *wave = cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->scratch_scoreboard_id(), 0u);
  EXPECT_EQ(cus[0]->shader_engine_scratch_id(0), std::nullopt);
  EXPECT_EQ(cus[0]->dispatch_wf_at(1, 0, kProgram, 104, 32, 0, std::nullopt, 1u), nullptr);
  Wavefront *shared = cus[2]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(shared, nullptr);
  EXPECT_EQ(cus[2]->shader_engine_scratch_id(0), std::optional<uint32_t>{0u});
}

TEST_F(DerivedComputeUnitTest, CusWithoutACommandProcessorKeepFixedIds) {
  // Two CUs of one engine, as a standalone SPI would drive them: neither sees
  // the other's waves, so both keep their fixed IDs, 0..3 and 4..7.
  std::vector<std::unique_ptr<SharedScratchCu>> cus;
  for (uint32_t i = 0; i < 2; ++i) {
    cus.push_back(create_compute_unit<SharedScratchCu>("scratch_cu" + std::to_string(i),
                                                       config_for(rocjitsu::IsaFamily::Cdna3, 4),
                                                       &memory, &l2, {}));
    ASSERT_NE(cus.back(), nullptr);
    cus.back()->set_scratch_slots_per_cu(4);
    cus.back()->set_shader_engine_location(0, i);
    EXPECT_FALSE(cus.back()->takes_shader_engine_scratch_ids());
  }
  constexpr uint32_t kLimit = 1;
  Wavefront *wave = cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->scratch_scoreboard_id(), 0u);
  EXPECT_EQ(cus[0]->shader_engine_scratch_id(0), std::nullopt);
  EXPECT_FALSE(cus[1]->can_accept_workgroup(1, 0, kLimit));
  EXPECT_EQ(cus[1]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit), nullptr);
}

TEST_F(ShaderEngineScratchTest, ClusterPeersCountAgainstTheEnginesIds) {
  // Two-workgroup clusters of two waves each on engine 0, six of its IDs: the
  // first cluster leaves two IDs, enough for either peer of the second
  // cluster alone but not for both.
  DispatchEntry entry;
  entry.kind = DispatchPacketKind::Kernel;
  entry.dispatch_id = 1;
  entry.kernel_entry_pc = kProgram;
  entry.total_wgs = entry.grid_wgs_x = 4;
  entry.grid_yz_valid = true;
  entry.cluster_count_x = 2;
  entry.cluster_count_y = entry.cluster_count_z = 1;
  entry.cluster_size_x = 2;
  entry.sgprs_per_wf = 104;
  entry.vgprs_per_wf = 32;
  entry.kernel_wave_size = 64;
  entry.wfs_per_workgroup = 2;
  entry.workgroup_size_x = 128;
  entry.grid_size_x = 4 * 128;
  entry.scratch_wave_limit_per_se = 6;
  entry.enabled_cus = std::vector<ComputeUnitCore *>{cus[0].get(), cus[1].get()};
  ASSERT_TRUE(entry.has_workgroup_clusters());

  EXPECT_EQ(CommandProcessorPlacementTestAccess::place(cp, entry),
            (std::pair{2u, VmAccessOutcome::Complete}));
  EXPECT_EQ(cus[0]->num_wfs() + cus[1]->num_wfs(), 4u);
  // The second cluster waits for IDs rather than failing a peer's waves.
  EXPECT_EQ(CommandProcessorPlacementTestAccess::place(cp, entry),
            (std::pair{0u, VmAccessOutcome::Complete}));
  EXPECT_EQ(entry.dispatched_wgs, 2u);

  CommandProcessorPlacementTestAccess::retire(cp, entry, 0);
  CommandProcessorPlacementTestAccess::retire(cp, entry, 1);
  EXPECT_EQ(CommandProcessorPlacementTestAccess::place(cp, entry),
            (std::pair{2u, VmAccessOutcome::Complete}));
  EXPECT_EQ(entry.dispatched_wgs, 4u);
  CommandProcessorPlacementTestAccess::retire(cp, entry, 2);
  CommandProcessorPlacementTestAccess::retire(cp, entry, 3);
}

TEST_F(ShaderEngineScratchTest, FixedIdsConfineScratchWavesToTheirCus) {
  for (auto &cu : cus)
    cu->shared = false;
  constexpr uint32_t kLimit = 4;
  // CU 1's fixed IDs 4..7 all lie past the limit; CU 0 holds 0..3.
  EXPECT_FALSE(cus[1]->can_accept_workgroup(1, 0, kLimit));
  EXPECT_EQ(cus[1]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit), nullptr);
  EXPECT_TRUE(cus[0]->can_accept_workgroup(4, 0, kLimit));
  for (uint32_t slot = 0; slot < 4; ++slot) {
    Wavefront *wave = cus[0]->dispatch_wf(0, kProgram, 104, 32, 0, kLimit);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->scratch_scoreboard_id(), slot);
  }
}

} // namespace
