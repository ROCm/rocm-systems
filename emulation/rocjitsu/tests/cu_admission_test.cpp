// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/rdna4/isa.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

using BaseCu = IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, rdna4::Isa>;

// Two independent register files and a shared scratch range.
class PartitionedCu final : public BaseCu {
public:
  PartitionedCu(std::string name, const Config &config, GpuMemory *memory, L2Cache *l2)
      : BaseCu(std::move(name), config, memory, l2) {
    configure_vgpr_admission(32, [](uint32_t slot) { return slot % 2; });
  }

private:
  bool shares_shader_engine_scratch_ids() const override { return true; }
};

class CuAdmissionTest : public testing::Test {
protected:
  static constexpr uint32_t kExtent = 8;
  static ComputeUnitCore::Config config() {
    ComputeUnitCore::Config cfg{};
    cfg.arch = IsaFamily::Rdna4;
    cfg.num_wf_slots = 4;
    cfg.sgprs_per_wf = 104;
    cfg.vgprs_per_wf = 256;
    cfg.lds_size_kb = 64;
    return cfg;
  }

  void attach(ComputeUnitCore &cu, uint32_t engine, uint32_t index) {
    cu.set_shader_engine_location(engine, index);
    peers.push_back(&cu);
    cu.set_shader_engine_scratch_operations(&scratch);
  }

  GpuMemory memory{"memory"};
  L2Cache l2{"l2"};
  std::vector<ComputeUnitCore *> peers;
  ComputeUnitCore::ShaderEngineScratchOperations scratch{
      [this]() -> const std::vector<ComputeUnitCore *> & { return peers; }, [] { return kExtent; }};
  PartitionedCu cu{"cu", config(), &memory, &l2};
};

TEST_F(CuAdmissionTest, DirectReservationsRejectOversizedRegisterRequests) {
  BaseCu ordinary("cu", config(), &memory, &l2);
  EXPECT_EQ(ordinary.dispatch_wf(0, 0, config().sgprs_per_wf + 1, 32), nullptr);
  const auto oversized = ordinary.vgpr_allocation_block_size() + 1;
  EXPECT_FALSE(ordinary.can_accept_workgroup(1, 0, UINT32_MAX, oversized));
  EXPECT_EQ(ordinary.dispatch_wf(0, 0, 104, oversized), nullptr);
  EXPECT_FALSE(ordinary.has_active_wfs());
  EXPECT_NE(ordinary.dispatch_wf(0, 0, 104, 32), nullptr);
}

TEST_F(CuAdmissionTest, IdleCapacityIgnoresResidentsButAccountsForRegisterFilesScratchAndLds) {
  attach(cu, 0, 0);
  ASSERT_NE(cu.dispatch_wf(0, 0, 104, 32), nullptr);
  EXPECT_EQ(cu.idle_workgroup_capacity(1, 0, UINT32_MAX, 16), 4u);
  EXPECT_EQ(cu.idle_workgroup_capacity(1, 0, UINT32_MAX, 32), 2u);
  EXPECT_EQ(cu.idle_workgroup_capacity(2, 0, 3, 16), 1u);
  EXPECT_EQ(cu.idle_workgroup_capacity(1, 32 * 1024 + 1, UINT32_MAX, 16), 1u);
}

TEST_F(CuAdmissionTest, CheckAndBatchSkipFullRegisterFilesAndCountWavesOutsideScratchPrefix) {
  auto *first = cu.dispatch_wf(0, 0, 104, 32);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->wf_id(), 0u);
  EXPECT_TRUE(cu.can_accept_workgroup(2, 0, UINT32_MAX, 16));
  EXPECT_FALSE(cu.can_accept_workgroup(3, 0, UINT32_MAX, 16));
  std::array<Wavefront *, 2> batch{};
  ASSERT_EQ(cu.dispatch_wfs(batch, 1, 0, 104, 16, 0, UINT32_MAX), batch.size());
  EXPECT_EQ(batch[0]->wf_id(), 1u);
  EXPECT_EQ(batch[1]->wf_id(), 3u);
  EXPECT_EQ(cu.dispatch_wf(2, 0, 104, 8), nullptr);

  cu.free_wavefront_resources(*batch[0]);
  // Slot 1 is eligible for scratch and free. Slot 3 still shares its SIMD.
  EXPECT_FALSE(cu.can_accept_workgroup(1, 0, 2, 32));
  EXPECT_TRUE(cu.can_accept_workgroup(1, 0, 2, 16));
  EXPECT_EQ(cu.dispatch_wf(2, 0, 104, 32, 0, 2), nullptr);
  EXPECT_EQ(cu.dispatch_wf(2, 0, 104, 16, 0, 2), batch[0]);
}

TEST_F(CuAdmissionTest, EnginePeersReserveLowestFreeIdsAcrossDeferredBatchesAndReuse) {
  PartitionedCu peer("peer", config(), &memory, &l2);
  BaseCu other("other", config(), &memory, &l2);
  attach(cu, 0, 0);
  attach(peer, 0, 1);
  attach(other, 1, 0);
  EXPECT_FALSE(peer.uses_shader_engine_scratch_ids(UINT32_MAX));
  ASSERT_TRUE(peer.uses_shader_engine_scratch_ids(3));
  // An unlimited dispatch holds no ID, even if its slot has the same number.
  ASSERT_NE(cu.dispatch_wf(0, 0, 104, 8), nullptr);
  EXPECT_FALSE(cu.shader_engine_scratch_id(0));

  std::array<Wavefront *, 2> batch{};
  EXPECT_FALSE(peer.can_accept_workgroup(2, 0, 3, 8, 2));
  EXPECT_TRUE(peer.can_accept_workgroup(2, 0, 3, 8, 1));
  ASSERT_EQ(peer.dispatch_wfs(batch, 0, 0, 104, 8, 0, 3, ComputeUnitCore::Launch::Held),
            batch.size());
  EXPECT_EQ(peer.shader_engine_scratch_id(0), 0u);
  EXPECT_EQ(peer.shader_engine_scratch_id(1), 1u);
  EXPECT_EQ(batch[0]->scratch_scoreboard_id(), 0u);
  EXPECT_EQ(batch[1]->scratch_scoreboard_id(), 1u);
  EXPECT_FALSE(cu.can_accept_workgroup(2, 0, 3, 8));
  EXPECT_FALSE(cu.can_accept_workgroup(1, 0, 2, 8));
  auto *last = cu.dispatch_wf(1, 0, 104, 8, 0, 3);
  ASSERT_NE(last, nullptr);
  EXPECT_EQ(last->scratch_scoreboard_id(), 2u);
  EXPECT_EQ(cu.dispatch_wf(1, 0, 104, 8, 0, 3), nullptr);

  peer.free_wavefront_resources(*batch[0]);
  EXPECT_FALSE(peer.shader_engine_scratch_id(0));
  auto *replacement = cu.dispatch_wf(1, 0, 104, 8, 0, 3);
  ASSERT_NE(replacement, nullptr);
  EXPECT_EQ(replacement->scratch_scoreboard_id(), 0u);
}

TEST_F(CuAdmissionTest, UnboundOrMixedPeersRetainFixedScratchRanges) {
  EXPECT_FALSE(cu.uses_shader_engine_scratch_ids(4));
  BaseCu peer("peer", config(), &memory, &l2);
  attach(cu, 0, 1);
  attach(peer, 0, 0);
  EXPECT_FALSE(cu.uses_shader_engine_scratch_ids(4));
  EXPECT_FALSE(cu.can_accept_workgroup(1, 0, 4, 16));
  EXPECT_EQ(cu.dispatch_wf(0, 0, 104, 16, 0, 4), nullptr);
  EXPECT_TRUE(cu.can_accept_workgroup(1, 0, 5, 16, 1));
  auto *wave = cu.dispatch_wf(0, 0, 104, 16, 0, 5);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->scratch_scoreboard_id(), 4u);
  EXPECT_FALSE(cu.shader_engine_scratch_id(wave->wf_id()));
}

} // namespace
