// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cdna5_sim_test_common.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/addr_calc.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

namespace {

using namespace rocjitsu;
using namespace rocjitsu::test::cdna5;

class TestMemoryInstruction : public Instruction {
public:
  explicit TestMemoryInstruction(std::unique_ptr<DynamicInstState> state)
      : Instruction("test_mem", nullptr) {
    flags_ |= MEMORY_OP;
    set_data(std::move(state));
  }
};

class LdsWritebackPipeline : public amdgpu::GlobalMemPipeline {
public:
  explicit LdsWritebackPipeline(amdgpu::ComputeUnitCore &cu)
      : GlobalMemPipeline(&cu.l1_vector(), cu.l2()) {}
  using GlobalMemPipeline::complete_access;
  bool unavailable_once = false;

protected:
  amdgpu::VmAccessOutcome initiate_access(Instruction &, amdgpu::Wavefront &) override {
    if (std::exchange(unavailable_once, false)) {
      return amdgpu::VmAccessOutcome::Unavailable;
    }
    return amdgpu::VmAccessOutcome::Complete;
  }
};

class DeferredClusterLdsMulticastEngine : public amdgpu::ClusterLdsMulticastEngine {
public:
  amdgpu::ClusterLdsMulticastResult
  submit(amdgpu::ClusterLdsMulticastTransaction submitted,
         amdgpu::ClusterLdsMulticastCompletion submitted_completion) override {
    txn = std::move(submitted);
    completion = std::move(submitted_completion);
    return amdgpu::ClusterLdsMulticastResult::Deferred;
  }

  amdgpu::ClusterLdsMulticastTransaction txn;
  amdgpu::ClusterLdsMulticastCompletion completion;
};

std::string make_single_se_gfx1250_config(uint32_t num_cus) {
  std::string cu_range = "cu[0:" + std::to_string(num_cus) + "]";
  std::string links;
  for (uint32_t i = 0; i < num_cus; ++i) {
    if (i > 0) {
      links += ",";
    }
    links += R"({"src":"xcd0.cp.req_)" + std::to_string(i) + R"(","dst":"xcd0.se0.cu)" +
             std::to_string(i) + R"(.cpl","latency":1,"weight":2})";
    links += R"(,{"src":"xcd0.se0.cu)" + std::to_string(i) + R"(.req","dst":"xcd0.l2.cpl_)" +
             std::to_string(i) + R"(","latency":1,"weight":10})";
  }

  return R"({"config_version":1,"max_ticks":10000,"num_threads":1,"vm":{"arch":"cdna5"},)"
         R"("topology":{"root":{"name":"soc","type":"soc","children":[)"
         R"({"name":"vram","type":"gpu_memory"},)"
         R"({"name":"xcd0","type":"xcd","children":[)"
         R"({"name":"l2","type":"l2_cache"},)"
         R"({"name":"cp","type":"command_processor"},)"
         R"({"name":"se0","type":"shader_engine","children":[)"
         R"({"name":")" +
         cu_range +
         R"(","type":"compute_unit","config":[)"
         R"({"key":"num_wf_slots","value":")" +
         std::to_string(kGfx1250WaveSlotsPerCu) +
         R"("},)"
         R"({"key":"sgprs_per_wf","value":"128"},)"
         R"({"key":"vgprs_per_wf","value":"1024"},)"
         R"({"key":"lds_size_kb","value":"160"})"
         R"(]}]}]}]},"links":[)" +
         links + R"(]}})";
}

TEST(Gfx1250ExecutionTest, ClusterLoadsDecodeAndPopulateVectorMemState) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);
  wf->set_m0(0xffff0003u);

  constexpr uint64_t kGlobalBase = 0x180000u;
  write_wave_sgpr(*cu, *wf, 0, static_cast<uint32_t>(kGlobalBase));
  write_wave_sgpr(*cu, *wf, 1, static_cast<uint32_t>(kGlobalBase >> 32));

  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  auto write_vgpr_lane_offsets = [&](uint32_t reg, uint32_t stride, uint32_t base_offset = 0) {
    cu->write_vgpr(vgpr_base + reg, 0, base_offset);
    cu->write_vgpr(vgpr_base + reg, 1, base_offset + stride);
  };
  auto write_vgpr_lane_indices = [&](uint32_t reg) {
    cu->write_vgpr(vgpr_base + reg, 0, 0);
    cu->write_vgpr(vgpr_base + reg, 1, 1);
  };

  struct LoadCase {
    std::array<uint32_t, 3> words;
    std::string_view mnemonic;
    uint32_t num_elems;
    uint32_t dst_reg;
    bool scale_offset;
  };

  const LoadCase load_cases[] = {
      {{0xEE19C000u, 0x00000001u, 0x00000000u}, "cluster_load_b32", 1, 1, false},
      {{0xEE1A0000u, 0x00000000u, 0x00000002u}, "cluster_load_b64", 2, 0, false},
      {{0xEE1A4000u, 0x00010002u, 0x00000000u}, "cluster_load_b128", 4, 2, true},
  };

  for (const LoadCase &tc : load_cases) {
    if (tc.scale_offset) {
      write_vgpr_lane_indices(0);
    } else {
      write_vgpr_lane_offsets(tc.words[2] & 0xffu, 16);
    }

    auto inst = decode_gfx1250(tc.words, tc.mnemonic);
    ASSERT_NE(inst, nullptr);
    inst->execute(*inst, wf);
    auto *state = inst->data_as<amdgpu::VectorMemState>();
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->tag(), amdgpu::GLOBAL_MEM);
    EXPECT_EQ(state->dst_reg_base, vgpr_base + tc.dst_reg);
    EXPECT_EQ(state->elem_size, 4u);
    EXPECT_EQ(state->num_elems, tc.num_elems);
    EXPECT_TRUE(state->is_load);
    EXPECT_EQ(state->wait_counter_type, amdgpu::WaitCounterType::LOADCNT);
    EXPECT_FALSE(state->lds_dst);
    EXPECT_FALSE(state->cluster_multicast);
    EXPECT_TRUE(state->request_force_l1_bypass);
    EXPECT_EQ(state->lane_mask, 0x3u);
    EXPECT_EQ(state->per_lane_addr[0], kGlobalBase);
    EXPECT_EQ(state->per_lane_addr[1], kGlobalBase + 16);
  }

  struct AsyncCase {
    std::array<uint32_t, 3> words;
    std::string_view mnemonic;
    uint32_t elem_size;
    uint32_t num_elems;
    uint32_t lds_addr_reg;
    uint32_t global_stride;
    uint32_t lds_stride;
    uint32_t base_offset;
    int32_t instruction_offset;
    bool scale_offset;
    bool cluster_multicast;
  };

  const AsyncCase async_cases[] = {
      {.words = {0xEE1A8000u, 0x00000000u, 0x00000000u},
       .mnemonic = "cluster_load_async_to_lds_b8",
       .elem_size = 1,
       .num_elems = 1,
       .lds_addr_reg = 0,
       .global_stride = 1,
       .lds_stride = 1,
       .base_offset = 0,
       .instruction_offset = 0,
       .scale_offset = false,
       .cluster_multicast = true},
      {.words = {0xEE180000u, 0x00000000u, 0x00000800u},
       .mnemonic = "global_load_async_to_lds_b32",
       .elem_size = 4,
       .num_elems = 1,
       .lds_addr_reg = 0,
       .global_stride = 16,
       .lds_stride = 16,
       .base_offset = 0,
       .instruction_offset = 8,
       .scale_offset = false,
       .cluster_multicast = false},
      {.words = {0xEE1AC000u, 0x00000000u, 0x00000800u},
       .mnemonic = "cluster_load_async_to_lds_b32",
       .elem_size = 4,
       .num_elems = 1,
       .lds_addr_reg = 0,
       .global_stride = 16,
       .lds_stride = 16,
       .base_offset = 0,
       .instruction_offset = 8,
       .scale_offset = false,
       .cluster_multicast = true},
      {.words = {0xEE1AC000u, 0x00000000u, 0xFFFFC000u},
       .mnemonic = "cluster_load_async_to_lds_b32",
       .elem_size = 4,
       .num_elems = 1,
       .lds_addr_reg = 0,
       .global_stride = 16,
       .lds_stride = 16,
       .base_offset = 128,
       .instruction_offset = -64,
       .scale_offset = false,
       .cluster_multicast = true},
      {.words = {0xEE1B0000u, 0x00000004u, 0x00000004u},
       .mnemonic = "cluster_load_async_to_lds_b64",
       .elem_size = 4,
       .num_elems = 2,
       .lds_addr_reg = 4,
       .global_stride = 16,
       .lds_stride = 16,
       .base_offset = 0,
       .instruction_offset = 0,
       .scale_offset = false,
       .cluster_multicast = true},
      {.words = {0xEE1B4000u, 0x00010001u, 0x00000800u},
       .mnemonic = "cluster_load_async_to_lds_b128",
       .elem_size = 4,
       .num_elems = 4,
       .lds_addr_reg = 1,
       .global_stride = 16,
       .lds_stride = 16,
       .base_offset = 0,
       .instruction_offset = 8,
       .scale_offset = true,
       .cluster_multicast = true},
  };

  for (const AsyncCase &tc : async_cases) {
    if (tc.scale_offset) {
      write_vgpr_lane_indices(0);
      write_vgpr_lane_offsets(tc.lds_addr_reg, 16, tc.base_offset);
    } else {
      write_vgpr_lane_offsets(tc.lds_addr_reg, tc.global_stride, tc.base_offset);
    }

    auto inst = decode_gfx1250(tc.words, tc.mnemonic);
    ASSERT_NE(inst, nullptr);
    inst->execute(*inst, wf);
    auto *state = inst->data_as<amdgpu::VectorMemState>();
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->tag(), amdgpu::GLOBAL_MEM);
    EXPECT_EQ(state->elem_size, tc.elem_size);
    EXPECT_EQ(state->num_elems, tc.num_elems);
    EXPECT_TRUE(state->is_load);
    EXPECT_TRUE(state->lds_dst);
    EXPECT_TRUE(state->lds_per_lane_addr);
    EXPECT_EQ(state->lds_base, wf->lds_base());
    EXPECT_EQ(state->cluster_multicast, tc.cluster_multicast);
    EXPECT_EQ(state->cluster_mcast_mask, tc.cluster_multicast ? 0x3u : 0u);
    EXPECT_EQ(state->request_force_l1_bypass, tc.cluster_multicast);
    EXPECT_EQ(state->wait_counter_type, amdgpu::WaitCounterType::ASYNCCNT);
    EXPECT_EQ(state->lane_mask, 0x3u);
    uint64_t expected_global_base = static_cast<uint64_t>(
        static_cast<int64_t>(kGlobalBase + tc.base_offset) + tc.instruction_offset);
    uint32_t expected_lds_offset = tc.base_offset + static_cast<uint32_t>(tc.instruction_offset);
    EXPECT_EQ(state->per_lane_addr[0], expected_global_base);
    EXPECT_EQ(state->per_lane_addr[1], expected_global_base + tc.global_stride);
    EXPECT_EQ(state->per_lane_lds_addr[0], wf->lds_base() + expected_lds_offset);
    EXPECT_EQ(state->per_lane_lds_addr[1], wf->lds_base() + expected_lds_offset + tc.lds_stride);
  }
}

TEST(Gfx1250ExecutionTest, GlobalStoreAsyncFromLdsAppliesIoffsetToGlobalAndLdsSource) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);

  constexpr uint64_t kGlobalBase = 0x190000u;
  constexpr uint32_t kLane0Value = 0x12345678u;
  constexpr uint32_t kLane1Value = 0xabcdef01u;
  constexpr uint32_t kVgprOffset = 128;
  constexpr int32_t kIoffset = -64;
  constexpr uint32_t kEffectiveOffset =
      static_cast<uint32_t>(static_cast<int32_t>(kVgprOffset) + kIoffset);
  write_wave_sgpr(*cu, *wf, 0, static_cast<uint32_t>(kGlobalBase));
  write_wave_sgpr(*cu, *wf, 1, static_cast<uint32_t>(kGlobalBase >> 32));

  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr_base, 0, kVgprOffset);
  cu->write_vgpr(vgpr_base, 1, kVgprOffset + 16);
  cu->lds().write32(wf->lds_base() + kVgprOffset, ~kLane0Value);
  cu->lds().write32(wf->lds_base() + kVgprOffset + 16, ~kLane1Value);
  cu->lds().write32(wf->lds_base() + kEffectiveOffset, kLane0Value);
  cu->lds().write32(wf->lds_base() + kEffectiveOffset + 16, kLane1Value);

  auto inst =
      decode_gfx1250({0xEE190000u, 0x00000000u, 0xFFFFC000u}, "global_store_async_from_lds_b32");
  ASSERT_NE(inst, nullptr);
  inst->execute(*inst, wf);
  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->tag(), amdgpu::GLOBAL_MEM);
  EXPECT_FALSE(state->is_load);
  EXPECT_EQ(state->wait_counter_type, amdgpu::WaitCounterType::ASYNCCNT);
  EXPECT_EQ(state->lane_mask, 0x3u);
  EXPECT_EQ(state->per_lane_addr[0], kGlobalBase + kEffectiveOffset);
  EXPECT_EQ(state->per_lane_addr[1], kGlobalBase + kEffectiveOffset + 16);
  ASSERT_GE(state->store_data.size(), 8u);

  uint32_t lane0_value = 0;
  uint32_t lane1_value = 0;
  std::memcpy(&lane0_value, &state->store_data[0], sizeof(lane0_value));
  std::memcpy(&lane1_value, &state->store_data[4], sizeof(lane1_value));
  EXPECT_EQ(lane0_value, kLane0Value);
  EXPECT_EQ(lane1_value, kLane1Value);
}

TEST(Gfx1250ExecutionTest, GlobalStoreAsyncFromOutOfRangeLdsSourceProducesZeroPayload) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x1u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);

  constexpr uint64_t kGlobalBase = 0x1a0000u;
  write_wave_sgpr(*cu, *wf, 0, static_cast<uint32_t>(kGlobalBase));
  write_wave_sgpr(*cu, *wf, 1, static_cast<uint32_t>(kGlobalBase >> 32));
  cu->write_vgpr(wf->vgpr_alloc().base, 0, 256);

  auto inst =
      decode_gfx1250({0xEE190000u, 0x00000000u, 0x00000000u}, "global_store_async_from_lds_b32");
  ASSERT_NE(inst, nullptr);
  inst->execute(*inst, wf);
  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->lane_mask, 0x1u);
  ASSERT_GE(state->store_data.size(), sizeof(uint32_t));
  uint32_t value = UINT32_MAX;
  std::memcpy(&value, state->store_data.data(), sizeof(value));
  EXPECT_EQ(value, 0u);
}

// An async store reads LDS, so its state records the LDS address each lane
// read: the allocation base, plus the VSRC operand, plus IOFFSET. Lanes outside
// EXEC keep the invalid address.
TEST(Gfx1250ExecutionTest, GlobalStoreAsyncFromLdsRecordsLdsSourceAddresses) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x5u); // Lanes 0 and 2; lane 1 is inactive.
  // Allocate a block ahead of the wave's LDS so its base is nonzero.
  cu->allocate_lds(256);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);
  ASSERT_NE(wf->lds_base(), 0u);
  write_wave_sgpr(*cu, *wf, 0, 0x190000u);
  write_wave_sgpr(*cu, *wf, 1, 0u);

  constexpr uint32_t kVgprOffset = 128;
  constexpr int32_t kIoffset = -64;
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr_base, 0, kVgprOffset);
  cu->write_vgpr(vgpr_base, 1, kVgprOffset + 4);
  cu->write_vgpr(vgpr_base, 2, kVgprOffset + 8);

  auto inst =
      decode_gfx1250({0xEE190000u, 0x00000000u, 0xFFFFC000u}, "global_store_async_from_lds_b32");
  ASSERT_NE(inst, nullptr);
  inst->execute(*inst, wf);
  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_TRUE(state->lds_src);
  EXPECT_FALSE(state->lds_dst);
  EXPECT_TRUE(state->lds_per_lane_addr);
  const uint32_t lane0 = wf->lds_base() + kVgprOffset + kIoffset;
  EXPECT_EQ(state->per_lane_lds_addr[0], lane0);
  EXPECT_EQ(state->per_lane_lds_addr[1], amdgpu::kInvalidLdsAddress);
  EXPECT_EQ(state->per_lane_lds_addr[2], lane0 + 8);
  EXPECT_EQ(state->per_lane_lds_addr[3], amdgpu::kInvalidLdsAddress);
  EXPECT_EQ(state->per_lane_lds_src_bytes[0], 4u);
  EXPECT_EQ(state->per_lane_lds_src_bytes[1], 0u);
  EXPECT_EQ(state->per_lane_lds_src_bytes[2], 4u);
}

// A B32 lane straddling the end of the allocation reads its in-range bytes and
// zeros for the rest. The global store still issues for it.
TEST(Gfx1250ExecutionTest, GlobalStoreAsyncFromLdsStraddlingTheEndReadsItsInRangeBytes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);
  write_wave_sgpr(*cu, *wf, 0, 0x1a0000u);
  write_wave_sgpr(*cu, *wf, 1, 0u);
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr_base, 0, 252); // Last dword of the allocation.
  cu->write_vgpr(vgpr_base, 1, 254); // Straddles the end of the allocation.
  cu->lds().write32(wf->lds_base() + 252, 0x44332211u);

  auto inst =
      decode_gfx1250({0xEE190000u, 0x00000000u, 0x00000000u}, "global_store_async_from_lds_b32");
  ASSERT_NE(inst, nullptr);
  inst->execute(*inst, wf);
  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->lane_mask, 0x3u);
  EXPECT_EQ(state->per_lane_lds_addr[0], wf->lds_base() + 252);
  EXPECT_EQ(state->per_lane_lds_addr[1], wf->lds_base() + 254);
  EXPECT_EQ(state->per_lane_lds_src_bytes[0], 4u);
  EXPECT_EQ(state->per_lane_lds_src_bytes[1], 2u);
  ASSERT_GE(state->store_data.size(), 8u);
  uint32_t lane1 = UINT32_MAX;
  std::memcpy(&lane1, &state->store_data[4], sizeof(lane1));
  EXPECT_EQ(lane1, 0x4433u);
}

// A B128 lane straddling the end of the allocation reads its in-range bytes
// and zeros for the rest: at offset 248 of 256 bytes, it reads eight bytes.
TEST(Gfx1250ExecutionTest, GlobalStoreAsyncFromLdsB128StraddlingTheEndReadsItsInRangeBytes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x1u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);
  write_wave_sgpr(*cu, *wf, 0, 0x1c0000u);
  write_wave_sgpr(*cu, *wf, 1, 0u);
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr_base, 0, 0);       // v0: global offset.
  cu->write_vgpr(vgpr_base + 1, 0, 248); // v1: LDS source.
  cu->lds().write32(wf->lds_base() + 248, 0x11111111u);
  cu->lds().write32(wf->lds_base() + 252, 0x22222222u);

  constexpr auto words = cdna5::build_vglobal(cdna5::kGlobalStoreAsyncFromLdsB128Vglobal,
                                              {.saddr = 0, .vsrc = 1, .vaddr = 0});
  auto inst = decode_gfx1250(words, "global_store_async_from_lds_b128");
  ASSERT_NE(inst, nullptr);
  inst->execute(*inst, wf);
  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->lane_mask, 0x1u);
  EXPECT_EQ(state->per_lane_lds_addr[0], wf->lds_base() + 248);
  EXPECT_EQ(state->per_lane_lds_src_bytes[0], 8u);
  ASSERT_GE(state->store_data.size(), 16u);
  std::array<uint32_t, 4> payload{};
  std::memcpy(payload.data(), state->store_data.data(), sizeof(payload));
  EXPECT_EQ(payload, (std::array<uint32_t, 4>{0x11111111u, 0x22222222u, 0, 0}));
}

// B128 records each lane's base address; the lane reads 16 bytes from it. With
// SADDR, SCALE_OFFSET scales the VGPR global offset by the data size (CDNA5 ISA
// 10.8.1), but not the LDS address.
TEST(Gfx1250ExecutionTest, GlobalStoreAsyncFromLdsB128ScalesOnlyTheGlobalOffset) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);
  constexpr uint64_t kGlobalBase = 0x1b0000u;
  write_wave_sgpr(*cu, *wf, 0, static_cast<uint32_t>(kGlobalBase));
  write_wave_sgpr(*cu, *wf, 1, 0u);
  // v0 holds the global offset in elements and v1 the LDS source address.
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr_base, 0, 1);
  cu->write_vgpr(vgpr_base, 1, 2);
  cu->write_vgpr(vgpr_base + 1, 0, 32);
  cu->write_vgpr(vgpr_base + 1, 1, 48);

  constexpr auto words =
      cdna5::build_vglobal(cdna5::kGlobalStoreAsyncFromLdsB128Vglobal,
                           {.saddr = 0, .scale_offset = 1, .vsrc = 1, .vaddr = 0});
  auto inst = decode_gfx1250(words, "global_store_async_from_lds_b128");
  ASSERT_NE(inst, nullptr);
  inst->execute(*inst, wf);
  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->elem_size * state->num_elems, 16u);
  EXPECT_EQ(state->per_lane_addr[0], kGlobalBase + 16);
  EXPECT_EQ(state->per_lane_addr[1], kGlobalBase + 32);
  EXPECT_EQ(state->per_lane_lds_addr[0], wf->lds_base() + 32);
  EXPECT_EQ(state->per_lane_lds_addr[1], wf->lds_base() + 48);
  EXPECT_EQ(state->per_lane_lds_src_bytes[0], 16u);
  EXPECT_EQ(state->per_lane_lds_src_bytes[1], 16u);
}

TEST(Gfx1250ExecutionTest, AsyncLdsAddressRejectsAccessOutsideAllocation) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);

  cdna5::VglobalMachineInst inst{};
  inst.ioffset = 0xfffffcu;
  EXPECT_EQ(cdna5::signed_ioffset(inst.ioffset), -4);
  EXPECT_EQ(cdna5::async_lds_lane_address(inst, *wf, 0, 4), amdgpu::kInvalidLdsAddress);
  EXPECT_EQ(cdna5::async_lds_lane_address(inst, *wf, 8, 4), wf->lds_base() + 4);
  EXPECT_EQ(cdna5::async_lds_lane_address(inst, *wf, 256, 4), wf->lds_base() + 252);
  EXPECT_EQ(cdna5::async_lds_lane_address(inst, *wf, 256, 16), amdgpu::kInvalidLdsAddress);
  EXPECT_EQ(cdna5::async_lds_lane_address(inst, *wf, 260, 4), amdgpu::kInvalidLdsAddress);

  inst.ioffset = 64;
  EXPECT_EQ(cdna5::async_lds_lane_address(inst, *wf, UINT32_MAX - 63, 4), wf->lds_base());
}

// An async store's LDS source is every byte of the access inside the
// allocation; bytes past it read zero.
TEST(Gfx1250ExecutionTest, AsyncLdsLaneSourceKeepsInRangeBytes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  cu->allocate_lds(256);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);
  const uint32_t base = wf->lds_base();
  ASSERT_NE(base, 0u);

  cdna5::VglobalMachineInst inst{};
  const auto expect_source = [&](uint32_t operand, uint32_t size, uint32_t address,
                                 uint32_t bytes) {
    SCOPED_TRACE(testing::Message() << "operand=" << operand << " size=" << size);
    const auto source = cdna5::async_lds_lane_source(inst, *wf, operand, size);
    EXPECT_EQ(source.address, address);
    EXPECT_EQ(source.bytes, bytes);
  };
  expect_source(0, 16, base, 16);
  expect_source(240, 16, base + 240, 16);
  expect_source(248, 16, base + 248, 8);
  expect_source(252, 16, base + 252, 4);
  expect_source(250, 16, base + 250, 6);
  expect_source(252, 8, base + 252, 4);
  expect_source(254, 4, base + 254, 2);
  expect_source(255, 1, base + 255, 1);
  expect_source(256, 1, amdgpu::kInvalidLdsAddress, 0);
  expect_source(UINT32_MAX, 4, amdgpu::kInvalidLdsAddress, 0);

  // IOFFSET is added before the range check, and the 32-bit sum wraps.
  inst.ioffset = 0xfffff8u; // -8
  expect_source(256, 16, base + 248, 8);
  inst.ioffset = 64;
  expect_source(UINT32_MAX - 63, 4, base, 4);
}

TEST(Gfx1250ExecutionTest, DecodedAsyncLdsLoadsHonorEveryAccessWidthAtAllocationEnd) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x1u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);

  constexpr uint64_t kGlobalBase = 0x1a0000u;
  write_wave_sgpr(*cu, *wf, 0, static_cast<uint32_t>(kGlobalBase));
  write_wave_sgpr(*cu, *wf, 1, static_cast<uint32_t>(kGlobalBase >> 32));
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr_base, 0, 0);

  struct TestCase {
    uint16_t opcode;
    std::string_view mnemonic;
    uint32_t access_size;
  };
  constexpr TestCase cases[] = {
      {cdna5::kGlobalLoadAsyncToLdsB8Vglobal, "global_load_async_to_lds_b8", 1},
      {cdna5::kGlobalLoadAsyncToLdsB32Vglobal, "global_load_async_to_lds_b32", 4},
      {cdna5::kGlobalLoadAsyncToLdsB64Vglobal, "global_load_async_to_lds_b64", 8},
      {cdna5::kGlobalLoadAsyncToLdsB128Vglobal, "global_load_async_to_lds_b128", 16},
  };

  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.mnemonic);
    const auto words =
        cdna5::build_vglobal(tc.opcode, {.saddr = 0, .vdst = 1, .vaddr = 0, .ioffset = 0});
    auto execute_at = [&](uint32_t relative_addr) {
      cu->write_vgpr(vgpr_base + 1, 0, relative_addr);
      auto inst = decode_gfx1250(words, tc.mnemonic);
      EXPECT_NE(inst, nullptr);
      if (!inst) {
        return amdgpu::kInvalidLdsAddress;
      }
      inst->execute(*inst, wf);
      auto *state = inst->data_as<amdgpu::VectorMemState>();
      EXPECT_NE(state, nullptr);
      if (!state) {
        return amdgpu::kInvalidLdsAddress;
      }
      EXPECT_EQ(state->elem_size * state->num_elems, tc.access_size);
      return state->per_lane_lds_addr[0];
    };

    const uint32_t last_valid = wf->lds_size() - tc.access_size;
    EXPECT_EQ(execute_at(last_valid), wf->lds_base() + last_valid);
    EXPECT_EQ(execute_at(last_valid + 1), amdgpu::kInvalidLdsAddress);
  }
}

// A lane whose LDS address is out of range does not fetch its global address,
// so code can mask lanes off without a branch by setting only their LDS
// address out of range, leaving an unmapped global address
// (ROCm/rocm-systems#18948). Lanes 0 and 2 load; lane 1 is dropped from the
// request.
TEST(Gfx1250ExecutionTest, AsyncLdsLoadsSkipTheGlobalReadForAnOutOfRangeLdsAddress) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x7u);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_lds_size(256);

  constexpr uint64_t kGlobalBase = 0x1a0000u;
  write_wave_sgpr(*cu, *wf, 0, static_cast<uint32_t>(kGlobalBase));
  write_wave_sgpr(*cu, *wf, 1, static_cast<uint32_t>(kGlobalBase >> 32));
  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  constexpr uint32_t kOutOfRangeLdsAddress = 0x7fffffffu;
  for (uint32_t lane = 0; lane < 3; ++lane) {
    cu->write_vgpr(vgpr_base, lane, lane * 16);
    cu->write_vgpr(vgpr_base + 1, lane, lane == 1 ? kOutOfRangeLdsAddress : lane * 16);
  }

  struct TestCase {
    uint16_t opcode;
    std::string_view mnemonic;
  };
  constexpr TestCase cases[] = {
      {cdna5::kGlobalLoadAsyncToLdsB8Vglobal, "global_load_async_to_lds_b8"},
      {cdna5::kGlobalLoadAsyncToLdsB32Vglobal, "global_load_async_to_lds_b32"},
      {cdna5::kGlobalLoadAsyncToLdsB64Vglobal, "global_load_async_to_lds_b64"},
      {cdna5::kGlobalLoadAsyncToLdsB128Vglobal, "global_load_async_to_lds_b128"},
      {cdna5::kClusterLoadAsyncToLdsB8Vglobal, "cluster_load_async_to_lds_b8"},
      {cdna5::kClusterLoadAsyncToLdsB32Vglobal, "cluster_load_async_to_lds_b32"},
      {cdna5::kClusterLoadAsyncToLdsB64Vglobal, "cluster_load_async_to_lds_b64"},
      {cdna5::kClusterLoadAsyncToLdsB128Vglobal, "cluster_load_async_to_lds_b128"},
  };

  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.mnemonic);
    auto inst = decode_gfx1250(
        cdna5::build_vglobal(tc.opcode, {.saddr = 0, .vdst = 1, .vaddr = 0, .ioffset = 0}),
        tc.mnemonic);
    ASSERT_NE(inst, nullptr);
    inst->execute(*inst, wf);
    auto *state = inst->data_as<amdgpu::VectorMemState>();
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->exec_mask, 0x7u);
    EXPECT_EQ(state->lane_mask, 0x5u);
    EXPECT_EQ(state->per_lane_lds_addr[0], wf->lds_base());
    EXPECT_EQ(state->per_lane_lds_addr[1], amdgpu::kInvalidLdsAddress);
    EXPECT_EQ(state->per_lane_lds_addr[2], wf->lds_base() + 32);
  }
}

TEST(Gfx1250SimulationTest, GlobalLoadAsyncToLdsWrapsBeforeAddingAllocationBase) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t input_addr = 0x2a00;
  constexpr uint32_t lds_bytes_per_wg = 256;
  constexpr uint32_t expected = 0x12345678u;
  constexpr auto move_wrapping_lds =
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 255, .vdst = 1});
  constexpr auto async_load = cdna5::build_vglobal(
      cdna5::kGlobalLoadAsyncToLdsB32Vglobal, {.saddr = 0, .vdst = 1, .vaddr = 0, .ioffset = 64});
  const uint32_t code[] = {
      0xBE8000FFu,
      static_cast<uint32_t>(input_addr - 64), // s_mov_b32 s0, input_addr - 64
      0xBE810080u,                            // s_mov_b32 s1, 0
      0x7E000280u,                            // v_mov_b32_e32 v0, 0
      move_wrapping_lds[0],
      UINT32_MAX - 63, // v_mov_b32_e32 v1, 0xffffffc0
      async_load[0],
      async_load[1],
      async_load[2],
      0xBFCA0000u, // s_wait_asynccnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  sim.memory->write32(input_addr, expected);

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = 32;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.group_segment_size = lds_bytes_per_wg;
  pkt.kernel_object = kernel_object;
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  ASSERT_TRUE(sim.engine->step());

  auto *wf = sim.cu()->wf(0);
  ASSERT_NE(wf, nullptr);
  wf->set_lds_base(sim.cu()->allocate_lds(lds_bytes_per_wg));
  ASSERT_NE(wf->lds_base(), 0u);
  const uint32_t lds_base = wf->lds_base();
  sim.cu()->lds().write32(lds_base, 0xa5a5a5a5u);
  sim.engine->run();
  EXPECT_EQ(sim.cu()->lds().read32(lds_base), expected);
}

TEST(Gfx1250SimulationTest, GlobalStoreAsyncFromLdsWrapsBeforeAddingAllocationBase) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t output_addr = 0x2c00;
  constexpr uint32_t lds_bytes_per_wg = 256;
  constexpr uint32_t expected = 0x89abcdefu;
  constexpr auto move_wrapping_lds =
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 255, .vdst = 1});
  constexpr auto async_store =
      cdna5::build_vglobal(cdna5::kGlobalStoreAsyncFromLdsB32Vglobal,
                           {.saddr = 0, .vsrc = 1, .vaddr = 0, .ioffset = 64});
  const uint32_t code[] = {
      0xBE8000FFu,
      static_cast<uint32_t>(output_addr - 64), // s_mov_b32 s0, output_addr - 64
      0xBE810080u,                             // s_mov_b32 s1, 0
      0x7E000280u,                             // v_mov_b32_e32 v0, 0
      move_wrapping_lds[0],
      UINT32_MAX - 63, // v_mov_b32_e32 v1, 0xffffffc0
      async_store[0],
      async_store[1],
      async_store[2],
      0xBFCA0000u, // s_wait_asynccnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  sim.memory->write32(output_addr, 0u);

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = 32;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.group_segment_size = lds_bytes_per_wg;
  pkt.kernel_object = kernel_object;
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  ASSERT_TRUE(sim.engine->step());

  auto *wf = sim.cu()->wf(0);
  ASSERT_NE(wf, nullptr);
  wf->set_lds_base(sim.cu()->allocate_lds(lds_bytes_per_wg));
  ASSERT_NE(wf->lds_base(), 0u);
  const uint32_t lds_base = wf->lds_base();
  sim.cu()->lds().write32(lds_base, expected);
  sim.engine->run();
  EXPECT_EQ(sim.memory->read32(output_addr), expected);
}

TEST(Gfx1250ExecutionTest, DispatchEntryClusterMathCoversMultiDimensionalShapes) {
  auto expect_rank_period = [](const amdgpu::DispatchEntry &candidate, uint64_t expected_period) {
    ASSERT_TRUE(candidate.cluster_grid_is_complete());
    EXPECT_EQ(candidate.cluster_rank_period(), expected_period);
    const uint32_t workgroup_count =
        candidate.grid_wgs_x * candidate.grid_wgs_y * candidate.grid_wgs_z;
    for (uint32_t flat_wg_id = 0; flat_wg_id < workgroup_count; ++flat_wg_id) {
      EXPECT_EQ(candidate.cluster_rank_for_flat_wg_id(flat_wg_id),
                candidate.cluster_rank_for_flat_wg_id(
                    flat_wg_id + static_cast<uint32_t>(candidate.cluster_rank_period())));
    }
  };

  amdgpu::DispatchEntry entry{};
  entry.grid_wgs_x = 4;
  entry.grid_wgs_y = 4;
  entry.grid_wgs_z = 4;
  entry.cluster_count_x = 2;
  entry.cluster_count_y = 2;
  entry.cluster_count_z = 2;
  entry.cluster_size_x = 2;
  entry.cluster_size_y = 2;
  entry.cluster_size_z = 2;

  EXPECT_TRUE(entry.cluster_grid_is_complete());
  EXPECT_EQ(entry.cluster_size(), 8u);
  expect_rank_period(entry, 32u);
  EXPECT_EQ(entry.cluster_rank_for_flat_wg_id(0), 0u);
  EXPECT_EQ(entry.cluster_rank_for_flat_wg_id(5), 3u);
  EXPECT_EQ(entry.cluster_rank_for_flat_wg_id(21), 7u);
  entry.workgroup_id_offset = 32;
  EXPECT_EQ(entry.cluster_base_wg_id(32 + 21), 32u);
  EXPECT_EQ(entry.cluster_base_wg_id(32 + 23), 34u);
  entry.workgroup_id_offset = 0;
  EXPECT_EQ(entry.cluster_peer_local_wg_id(0, 0), 0u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(0, 1), 1u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(0, 2), 4u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(0, 3), 5u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(0, 4), 16u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(0, 7), 21u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(42, 0), 42u);
  EXPECT_EQ(entry.cluster_peer_local_wg_id(42, 7), 63u);
  EXPECT_EQ(entry.cluster_base_local_wg_id_for_ordinal(0), 0u);
  EXPECT_EQ(entry.cluster_base_local_wg_id_for_ordinal(1), 2u);
  EXPECT_EQ(entry.cluster_base_local_wg_id_for_ordinal(2), 8u);
  EXPECT_EQ(entry.cluster_base_local_wg_id_for_ordinal(4), 32u);

  amdgpu::DispatchEntry one_dimensional{};
  one_dimensional.grid_wgs_x = 8;
  one_dimensional.grid_wgs_y = 1;
  one_dimensional.grid_wgs_z = 1;
  one_dimensional.cluster_count_x = 2;
  one_dimensional.cluster_count_y = 1;
  one_dimensional.cluster_count_z = 1;
  one_dimensional.cluster_size_x = 4;
  one_dimensional.cluster_size_y = 1;
  one_dimensional.cluster_size_z = 1;
  expect_rank_period(one_dimensional, 4u);

  amdgpu::DispatchEntry two_dimensional{};
  two_dimensional.grid_wgs_x = 8;
  two_dimensional.grid_wgs_y = 6;
  two_dimensional.grid_wgs_z = 1;
  two_dimensional.cluster_count_x = 2;
  two_dimensional.cluster_count_y = 2;
  two_dimensional.cluster_count_z = 1;
  two_dimensional.cluster_size_x = 4;
  two_dimensional.cluster_size_y = 3;
  two_dimensional.cluster_size_z = 1;
  expect_rank_period(two_dimensional, 24u);

  entry.grid_wgs_x = 3;
  entry.grid_wgs_y = 2;
  entry.grid_wgs_z = 1;
  entry.cluster_count_x = 2;
  entry.cluster_count_y = 2;
  entry.cluster_count_z = 1;
  entry.cluster_size_x = 2;
  entry.cluster_size_y = 1;
  entry.cluster_size_z = 1;
  EXPECT_FALSE(entry.cluster_grid_is_complete());
}

TEST(Gfx1250ExecutionTest, ClusterLdsMulticastTransactionCapturesRemapState) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(9, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(7);
  wf->set_cluster_info(/*rank=*/1, /*size=*/4);
  wf->set_lds_base(0x100);

  amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
  state.elem_size = 4;
  state.num_elems = 2;
  state.wait_counter_type = amdgpu::WaitCounterType::ASYNCCNT;
  state.lds_base = wf->lds_base();
  state.lds_per_lane_addr = true;
  state.cluster_multicast = true;
  state.cluster_mcast_mask = 0xa;
  state.wf_size = 32;
  state.lane_mask = 0x3;
  state.per_lane_addr[0] = 0x8000;
  state.per_lane_addr[1] = 0x8020;
  state.per_lane_lds_addr[0] = state.lds_base + 0x10;
  state.per_lane_lds_addr[1] = state.lds_base + 0x24;
  state.response_data.resize(state.wf_size * state.num_elems * state.elem_size);

  std::vector<amdgpu::ClusterLdsTarget> targets = {{cu, /*wg_id=*/11, /*lds_base=*/0x400,
                                                    /*cluster_rank=*/3}};
  auto txn = amdgpu::make_cluster_lds_multicast_transaction(state, *wf, std::move(targets));

  EXPECT_EQ(txn.dispatch_id, 7u);
  EXPECT_EQ(txn.source_wg_id, 9u);
  EXPECT_EQ(txn.source_cluster_rank, 1u);
  EXPECT_EQ(txn.source_lds_base, 0x100u);
  EXPECT_EQ(txn.mcast_mask, 0xau);
  EXPECT_EQ(txn.wait_counter_type, amdgpu::WaitCounterType::ASYNCCNT);
  EXPECT_EQ(txn.bytes_per_lane, 8u);
  // Retained for deferred/timing backends that model global request coalescing.
  EXPECT_EQ(txn.per_lane_global_addr[0], 0x8000u);
  EXPECT_EQ(txn.per_lane_global_addr[1], 0x8020u);
  ASSERT_EQ(txn.targets.size(), 1u);
  EXPECT_EQ(txn.targets[0].wg_id, 11u);
  EXPECT_EQ(amdgpu::cluster_lds_lane_addr(txn, 0, txn.targets[0].lds_base), 0x410u);
  EXPECT_EQ(amdgpu::cluster_lds_lane_addr(txn, 1, txn.targets[0].lds_base), 0x424u);
  EXPECT_TRUE(amdgpu::remap_cluster_lds_addr(0x100, 0x400, 0xfc).failed());
}

TEST(Gfx1250ExecutionTest, ClusterLdsSourceRankSelectionCoversDefaultAndMasks) {
  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_cluster_rank = 2;

  txn.mcast_mask = 0;
  EXPECT_TRUE(amdgpu::cluster_lds_source_rank_selected(txn));

  txn.mcast_mask = amdgpu::cluster_multicast_rank_mask(2);
  EXPECT_TRUE(amdgpu::cluster_lds_source_rank_selected(txn));

  txn.mcast_mask = amdgpu::cluster_multicast_rank_mask(1);
  EXPECT_FALSE(amdgpu::cluster_lds_source_rank_selected(txn));
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineWritesOnlyIssuingParticipant) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  cu->clear_lds();

  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_wg_id = 1;
  txn.source_cluster_rank = 1;
  txn.source_lds_base = 0x300;
  txn.mcast_mask = 0x3;
  txn.bytes_per_lane = 4;
  txn.wf_size = 4;
  txn.lane_mask = 0x5;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = 0x304;
  txn.per_lane_lds_addr[2] = 0x30c;
  txn.payload.resize(txn.wf_size * txn.bytes_per_lane);
  const uint32_t lane0 = 0x11223344;
  const uint32_t lane2 = 0xaabbccdd;
  std::memcpy(&txn.payload[0 * txn.bytes_per_lane], &lane0, sizeof(lane0));
  std::memcpy(&txn.payload[2 * txn.bytes_per_lane], &lane2, sizeof(lane2));
  txn.targets = {{cu, /*wg_id=*/0, /*lds_base=*/0x200, /*cluster_rank=*/0},
                 {cu, /*wg_id=*/1, /*lds_base=*/0x300, /*cluster_rank=*/1}};

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  bool deferred_callback_called = false;
  EXPECT_EQ(engine.submit(std::move(txn), [&]() { deferred_callback_called = true; }),
            amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_FALSE(deferred_callback_called);
  EXPECT_EQ(cu->lds().read32(0x204), 0u);
  EXPECT_EQ(cu->lds().read32(0x20c), 0u);
  EXPECT_EQ(cu->lds().read32(0x304), lane0);
  EXPECT_EQ(cu->lds().read32(0x30c), lane2);
  EXPECT_EQ(cu->lds().read32(0x208), 0u);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineSkipsUnissuedSelectedPeer) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  cu->clear_lds();

  constexpr uint32_t kValue = 0x55667788;
  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_wg_id = 1;
  txn.source_cluster_rank = 1;
  txn.source_lds_base = 0x300;
  txn.mcast_mask = 0x1; // Selects rank 0, not the issuing rank 1.
  txn.bytes_per_lane = sizeof(kValue);
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = 0x310;
  txn.payload.resize(sizeof(kValue));
  std::memcpy(txn.payload.data(), &kValue, sizeof(kValue));
  txn.targets = {{cu, /*wg_id=*/0, /*lds_base=*/0x200, /*cluster_rank=*/0}};

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  EXPECT_EQ(engine.submit(std::move(txn), []() {}), amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_EQ(cu->lds().read32(0x210), 0u);
  EXPECT_EQ(cu->lds().read32(0x310), 0u);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineUsesRecipientOwnedDestinations) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  cu->clear_lds();

  constexpr uint32_t kWg0Value = 0x11112222;
  constexpr uint32_t kWg1Value = 0x33334444;

  auto make_txn = [&](uint32_t wg_id, uint32_t rank, uint32_t lds_base, uint32_t lds_offset,
                      uint32_t value) {
    amdgpu::ClusterLdsMulticastTransaction txn{};
    txn.source_wg_id = wg_id;
    txn.source_cluster_rank = rank;
    txn.source_lds_base = lds_base;
    txn.mcast_mask = 0x3;
    txn.bytes_per_lane = sizeof(value);
    txn.wf_size = 1;
    txn.lane_mask = 0x1;
    txn.per_lane_addr = true;
    txn.per_lane_lds_addr[0] = lds_base + lds_offset;
    txn.payload.resize(sizeof(value));
    std::memcpy(txn.payload.data(), &value, sizeof(value));
    txn.targets = {{cu, /*wg_id=*/0, /*lds_base=*/0x100, /*cluster_rank=*/0},
                   {cu, /*wg_id=*/1, /*lds_base=*/0x200, /*cluster_rank=*/1}};
    return txn;
  };

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  EXPECT_EQ(engine.submit(make_txn(/*wg_id=*/0, /*rank=*/0, /*lds_base=*/0x100,
                                   /*lds_offset=*/0x10, kWg0Value),
                          []() {}),
            amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_EQ(engine.submit(make_txn(/*wg_id=*/1, /*rank=*/1, /*lds_base=*/0x200,
                                   /*lds_offset=*/0x30, kWg1Value),
                          []() {}),
            amdgpu::ClusterLdsMulticastResult::Complete);

  EXPECT_EQ(cu->lds().read32(0x110), kWg0Value);
  EXPECT_EQ(cu->lds().read32(0x230), kWg1Value);
  EXPECT_EQ(cu->lds().read32(0x210), 0u);
  EXPECT_EQ(cu->lds().read32(0x130), 0u);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineRejectsUndersizedPayload) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();

  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.bytes_per_lane = 4;
  txn.wf_size = 2;
  txn.lane_mask = 0x3;
  txn.payload.resize(4);
  txn.targets = {{cu, /*wg_id=*/0, /*lds_base=*/0x200, /*cluster_rank=*/0}};

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  uint32_t callbacks = 0;
  const uint32_t sentinel = 0x12345678;
  cu->lds().write32(txn.targets[0].lds_base, sentinel);
  EXPECT_EQ(engine.submit(std::move(txn), [&]() { ++callbacks; }),
            amdgpu::ClusterLdsMulticastResult::InvalidPayload);
  EXPECT_EQ(callbacks, 0u);
  EXPECT_EQ(cu->lds().read32(0x200), 0u);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineDropsOutOfRangeTarget) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();

  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_lds_base = 0;
  txn.bytes_per_lane = 4;
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = 0;
  txn.payload.resize(4);
  txn.targets = {{cu, /*wg_id=*/0, static_cast<uint32_t>(cu->lds().size_bytes()) - 2,
                  /*cluster_rank=*/0}};

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  EXPECT_EQ(engine.submit(std::move(txn), []() {}), amdgpu::ClusterLdsMulticastResult::Complete);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineRejectsStridedOutOfRangeTarget) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();

  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_lds_base = 0;
  txn.bytes_per_lane = 4;
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.payload.resize(4, 0x5a);
  const uint32_t target_base = static_cast<uint32_t>(cu->lds().size_bytes()) - 2;
  txn.targets = {{cu, /*wg_id=*/0, target_base, /*cluster_rank=*/0}};
  constexpr uint32_t kSentinel = 0x11223344;
  cu->lds().write32(target_base - 2, kSentinel);

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  uint32_t callbacks = 0;
  EXPECT_EQ(engine.submit(std::move(txn), [&]() { ++callbacks; }),
            amdgpu::ClusterLdsMulticastResult::InvalidTarget);
  EXPECT_EQ(callbacks, 0u);
  EXPECT_EQ(cu->lds().read32(target_base - 2), kSentinel);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineDropsWidenedRemapOverflow) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  constexpr uint32_t kSentinel = 0xa5a5a5a5u;
  cu->lds().write32(0, kSentinel);

  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_lds_base = 0x100;
  txn.bytes_per_lane = 4;
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = 0xffffff00u;
  txn.payload.resize(4, 0x5a);
  txn.targets = {{cu, /*wg_id=*/0, /*lds_base=*/0x200, /*cluster_rank=*/0}};

  EXPECT_EQ(amdgpu::cluster_lds_lane_addr(txn, 0, txn.targets[0].lds_base), 0x100000000ULL);
  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  EXPECT_EQ(engine.submit(std::move(txn), []() {}), amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_EQ(cu->lds().read32(0), kSentinel);
}

TEST(Gfx1250ExecutionTest, ImmediateClusterLdsMulticastEngineDropsInvalidSignedOffsetAddress) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  cu->clear_lds();

  constexpr uint32_t kLdsBase = 0x200;
  constexpr uint32_t kValue = 0x12345678;
  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_lds_base = kLdsBase;
  txn.bytes_per_lane = sizeof(kValue);
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = amdgpu::kInvalidLdsAddress;
  txn.payload.resize(sizeof(kValue));
  std::memcpy(txn.payload.data(), &kValue, sizeof(kValue));
  txn.targets = {{cu, /*wg_id=*/0, kLdsBase, /*cluster_rank=*/0}};

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  EXPECT_EQ(engine.submit(std::move(txn), []() {}), amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_EQ(cu->lds().read32(kLdsBase), 0u);
}

TEST(Gfx1250ExecutionTest, ClusterLdsPinPreventsAllocatorReuseUntilClusterCompletes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();

  EXPECT_EQ(cu->allocate_lds(257), 0u);
  cu->pin_lds_until_cluster_retired(7);
  // A cluster pin blocks LDS reclamation even when the CU has no resident waves.
  cu->maybe_reset_lds_alloc();

  EXPECT_EQ(cu->allocate_lds(257), 2048u);
  cu->unpin_lds_for_cluster(7);
  // Once the pin is released and the CU is idle, the LDS allocator resets.
  cu->maybe_reset_lds_alloc();
  EXPECT_EQ(cu->allocate_lds(257), 0u);
}

TEST(Gfx1250ExecutionTest, LdsWritebackRejectsMalformedFirstLaneWithoutCompletion) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_cluster_info(0, 2);
  LdsWritebackPipeline pipeline(*cu);
  constexpr uint32_t kSentinel = 0x12345678;
  struct RejectionCase {
    const char *name;
    bool multicast;
    uint32_t response_bytes;
    uint32_t per_lane_bytes;
    uint32_t lds_base;
    const char *diagnostic;
  };
  const RejectionCase cases[] = {
      {"ordinary payload", false, 0, 4, 0, "LDS-destination load payload too small"},
      {"multicast payload", true, 0, 4, 0, "cluster LDS multicast payload too small"},
      {"multicast target", true, 8, 8, static_cast<uint32_t>(cu->lds().size_bytes() - 4),
       "cluster LDS multicast target out of range"},
  };
  for (const RejectionCase &test : cases) {
    SCOPED_TRACE(test.name);
    wf->set_lds_base(test.lds_base);
    wf->clear_instruction_execution_error();
    cu->lds().write32(test.lds_base, kSentinel);
    const auto make_state = [&]() {
      auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      state->elem_size = test.per_lane_bytes;
      state->num_elems = 1;
      state->is_load = true;
      state->lds_dst = true;
      state->cluster_multicast = test.multicast;
      state->lds_base = test.lds_base;
      state->wf_size = 32;
      state->lane_mask = 3;
      state->exec_mask = 3;
      state->response_data.resize(test.response_bytes, 0x5a);
      return state;
    };
    TestMemoryInstruction instruction(make_state());
    uint32_t callbacks = 0;
    const auto take_completion = [&] { return [&] { ++callbacks; }; };
    EXPECT_EQ(pipeline.complete_access(instruction, *wf,
                                       amdgpu::MemoryAccessCompletionFactory{take_completion}),
              amdgpu::MemoryAccessCompletion::Failed);
    EXPECT_EQ(callbacks, 0u);
    EXPECT_STREQ(wf->instruction_execution_error_detail(), test.diagnostic);
    EXPECT_EQ(wf->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
    EXPECT_EQ(cu->lds().read32(test.lds_base), kSentinel);

    wf->clear_instruction_execution_error();
    wf->set_state(amdgpu::WfState::ENDING);
    EXPECT_EQ(pipeline.issue(new TestMemoryInstruction(make_state()), *wf),
              amdgpu::VmAccessOutcome::Malformed);
    EXPECT_TRUE(pipeline.empty());
    EXPECT_EQ(wf->state(), amdgpu::WfState::ENDING);
    EXPECT_STREQ(wf->instruction_execution_error_detail(), test.diagnostic);
    wf->set_state(amdgpu::WfState::RUNNING);
    EXPECT_EQ(wf->wait_counters().vmcnt, 0u);
    EXPECT_EQ(wf->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
    EXPECT_EQ(cu->lds().read32(test.lds_base), kSentinel);

    for (bool with_fault_handler : {false, true}) {
      SCOPED_TRACE(with_fault_handler);
      wf->clear_instruction_execution_error();
      uint32_t faults = 0;
      pipeline.set_fault_handler({});
      if (with_fault_handler) {
        pipeline.set_fault_handler(
            [&](amdgpu::Wavefront &failed_wave, amdgpu::VmAccessOutcome outcome, uint64_t) {
              EXPECT_EQ(&failed_wave, wf);
              EXPECT_EQ(outcome, amdgpu::VmAccessOutcome::Malformed);
              EXPECT_EQ(failed_wave.state(), amdgpu::WfState::RUNNING);
              ++faults;
            });
      }
      pipeline.unavailable_once = true;
      EXPECT_EQ(pipeline.issue_deferred(new TestMemoryInstruction(make_state()), *wf),
                amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(wf->wait_counters().vmcnt, 1u);
      pipeline.tick();
      EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
      EXPECT_STREQ(wf->instruction_execution_error_detail(), test.diagnostic);
      EXPECT_EQ(faults, with_fault_handler ? 1u : 0u);
      EXPECT_TRUE(pipeline.empty());
      EXPECT_EQ(wf->wait_counters().vmcnt, 0u);
      EXPECT_EQ(cu->lds().read32(test.lds_base), kSentinel);
      EXPECT_EQ(wf->instruction_execution_error(),
                amdgpu::InstructionExecutionError::UnsupportedOperandValue);
      pipeline.tick();
      EXPECT_EQ(faults, with_fault_handler ? 1u : 0u);
    }
  }
}

TEST(Gfx1250ExecutionTest, MemoryPipelinesRejectUnsupportedIntegerAtomicBeforeSideEffects) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  constexpr uint32_t kSentinel = 0x12345678;
  amdgpu::ScalarMemPipeline scalar(&cu->l1_scalar());
  amdgpu::GlobalMemPipeline global(&cu->l1_vector(), cu->l2());
  amdgpu::LocalMemPipeline local;
  struct RejectionCase {
    const char *name;
    amdgpu::MemoryPipeline *pipeline;
    amdgpu::AtomicOp operation;
    uint32_t width;
  };
  const RejectionCase cases[] = {
      {"scalar unknown", &scalar, static_cast<amdgpu::AtomicOp>(0xff), 4},
      {"global unknown", &global, static_cast<amdgpu::AtomicOp>(0xff), 4},
      {"local unknown", &local, static_cast<amdgpu::AtomicOp>(0xff), 4},
      {"global packed f16 width", &global, amdgpu::AtomicOp::PK_ADD_F16, 8},
      {"local packed f16 width", &local, amdgpu::AtomicOp::PK_ADD_F16, 8},
      {"global packed bf16 width", &global, amdgpu::AtomicOp::PK_ADD_BF16, 8},
      {"local packed bf16 width", &local, amdgpu::AtomicOp::PK_ADD_BF16, 8},
      {"global append", &global, amdgpu::AtomicOp::APPEND, 4},
      {"global consume", &global, amdgpu::AtomicOp::CONSUME, 4},
      {"local barrier width", &local, amdgpu::AtomicOp::BARRIER_ARRIVE, 4},
  };
  for (const RejectionCase &test : cases) {
    SCOPED_TRACE(test.name);
    amdgpu::MemoryPipeline *pipeline = test.pipeline;
    wf->clear_instruction_execution_error();
    cu->lds().write32(0, kSentinel);
    sim.memory->write32(0x9000, kSentinel);
    std::unique_ptr<DynamicInstState> state;
    if (pipeline == &scalar) {
      auto scalar_state = std::make_unique<amdgpu::ScalarMemState>();
      scalar_state->atomic_op = test.operation;
      scalar_state->addr = 0x9000;
      scalar_state->elem_size = test.width;
      scalar_state->num_dwords = 1;
      state = std::move(scalar_state);
    } else {
      auto vector_state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
      vector_state->atomic_op = test.operation;
      vector_state->elem_size = test.width;
      vector_state->wf_size = 32;
      vector_state->lane_mask = 1;
      vector_state->per_lane_addr[0] = pipeline == &global ? 0x9000 : 0;
      state = std::move(vector_state);
    }
    EXPECT_EQ(pipeline->issue(new TestMemoryInstruction(std::move(state)), *wf),
              amdgpu::VmAccessOutcome::Malformed);
    EXPECT_EQ(wf->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
    EXPECT_STREQ(wf->instruction_execution_error_detail(),
                 pipeline == &scalar
                     ? "unsupported integer atomic operation"
                     : "unsupported atomic operation for this width or memory domain");
    EXPECT_TRUE(pipeline->empty());
    EXPECT_EQ(cu->lds().read32(0), kSentinel);
    EXPECT_EQ(sim.memory->read32(0x9000), kSentinel);
  }
}

TEST(Gfx1250ExecutionTest, OrdinaryLdsDstLoadWritesDirectlyAndCompletesAsyncCounter) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(3);
  wf->set_lds_base(cu->allocate_lds(256));

  constexpr uint64_t kGlobalAddr = 0x9000;
  constexpr uint32_t kLoadedValue = 0x12345678;
  for (uint32_t byte = 0; byte < sizeof(kLoadedValue); ++byte) {
    sim.memory->write8(kGlobalAddr + byte,
                       static_cast<uint8_t>((kLoadedValue >> (byte * 8)) & 0xffu));
  }

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = 4;
  state->num_elems = 1;
  state->is_load = true;
  state->wait_counter_type = amdgpu::WaitCounterType::ASYNCCNT;
  state->lds_dst = true;
  state->lds_per_lane_addr = true;
  state->lds_base = wf->lds_base();
  state->wf_size = 32;
  state->lane_mask = 0x1;
  state->exec_mask = 0x1;
  state->per_lane_addr[0] = kGlobalAddr;
  state->per_lane_lds_addr[0] = wf->lds_base() + 0x20;

  DeferredClusterLdsMulticastEngine deferred_engine;
  cu->set_cluster_lds_multicast_engine(&deferred_engine);
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
  pipeline.issue(new TestMemoryInstruction(std::move(state)), *wf);

  EXPECT_EQ(wf->wait_counters().asynccnt, 0u);
  EXPECT_FALSE(static_cast<bool>(deferred_engine.completion));
  EXPECT_EQ(cu->lds().read32(wf->lds_base() + 0x20), kLoadedValue);
  cu->set_cluster_lds_multicast_engine(nullptr);
}

TEST(Gfx1250ExecutionTest, NonClusterClusterLdsLoadDowngradesToOrdinaryAsyncToLds) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(5);
  wf->set_lds_base(cu->allocate_lds(256));

  constexpr uint64_t kGlobalAddr = 0x9080;
  constexpr uint32_t kLoadedValue = 0x78563412;
  for (uint32_t byte = 0; byte < sizeof(kLoadedValue); ++byte) {
    sim.memory->write8(kGlobalAddr + byte,
                       static_cast<uint8_t>((kLoadedValue >> (byte * 8)) & 0xffu));
  }

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = 4;
  state->num_elems = 1;
  state->is_load = true;
  state->wait_counter_type = amdgpu::WaitCounterType::ASYNCCNT;
  state->lds_dst = true;
  state->lds_per_lane_addr = true;
  state->lds_base = wf->lds_base();
  state->wf_size = 32;
  state->lane_mask = 0x1;
  state->exec_mask = 0x1;
  state->cluster_multicast = true;
  state->cluster_mcast_mask = 0x2; // Excludes rank 0, but non-clustered loads downgrade.
  state->per_lane_addr[0] = kGlobalAddr;
  state->per_lane_lds_addr[0] = wf->lds_base() + 0x24;

  DeferredClusterLdsMulticastEngine deferred_engine;
  cu->set_cluster_lds_multicast_engine(&deferred_engine);
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
  pipeline.issue(new TestMemoryInstruction(std::move(state)), *wf);

  EXPECT_EQ(wf->wait_counters().asynccnt, 0u);
  EXPECT_FALSE(static_cast<bool>(deferred_engine.completion));
  EXPECT_EQ(cu->lds().read32(wf->lds_base() + 0x24), kLoadedValue);
  cu->set_cluster_lds_multicast_engine(nullptr);
}

TEST(Gfx1250ExecutionTest, ClusterLoadRequestBypassesStaleL1VectorLine) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(6);
  wf->set_lds_base(cu->allocate_lds(256));

  constexpr uint64_t kGlobalAddr = 0xa000;
  constexpr uint32_t kOldValue = 0x11111111;
  constexpr uint32_t kNewValue = 0x22222222;
  for (uint32_t byte = 0; byte < sizeof(kOldValue); ++byte) {
    sim.memory->write8(kGlobalAddr + byte, static_cast<uint8_t>((kOldValue >> (byte * 8)) & 0xffu));
  }

  uint64_t addrs[64] = {};
  addrs[0] = kGlobalAddr;
  uint8_t l1_fill[64 * sizeof(kOldValue)] = {};
  cu->l1_vector().load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, l1_fill,
                       amdgpu::Mtype::RW, /*non_temporal=*/false,
                       /*request_l1_bypass=*/false, /*vmid=*/0);
  uint32_t filled_value = 0;
  std::memcpy(&filled_value, l1_fill, sizeof(filled_value));
  ASSERT_EQ(filled_value, kOldValue);

  cu->l2()->write(kGlobalAddr, reinterpret_cast<const uint8_t *>(&kNewValue), sizeof(kNewValue),
                  amdgpu::Mtype::RW, /*vmid=*/0);

  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());

  auto ordinary = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  ordinary->elem_size = 4;
  ordinary->num_elems = 1;
  ordinary->is_load = true;
  ordinary->wait_counter_type = amdgpu::WaitCounterType::LOADCNT;
  ordinary->wf_size = 32;
  ordinary->lane_mask = 0x1;
  ordinary->exec_mask = 0x1;
  ordinary->dst_reg_base = wf->vgpr_alloc().base;
  ordinary->per_lane_addr[0] = kGlobalAddr;
  pipeline.issue(new TestMemoryInstruction(std::move(ordinary)), *wf);
  EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base, 0), kOldValue);

  auto cluster = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  cluster->elem_size = 4;
  cluster->num_elems = 1;
  cluster->is_load = true;
  cluster->wait_counter_type = amdgpu::WaitCounterType::ASYNCCNT;
  cluster->request_force_l1_bypass = true;
  cluster->lds_dst = true;
  cluster->lds_per_lane_addr = true;
  cluster->lds_base = wf->lds_base();
  cluster->wf_size = 32;
  cluster->lane_mask = 0x1;
  cluster->exec_mask = 0x1;
  cluster->cluster_multicast = true;
  cluster->cluster_mcast_mask = 0x1;
  cluster->per_lane_addr[0] = kGlobalAddr;
  cluster->per_lane_lds_addr[0] = wf->lds_base() + 0x40;
  pipeline.issue(new TestMemoryInstruction(std::move(cluster)), *wf);

  EXPECT_EQ(cu->lds().read32(wf->lds_base() + 0x40), kNewValue);
}

TEST(Gfx1250ExecutionTest, ClusterLdsFallbackSkipsSelfWhenMaskExcludesSource) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(/*wg_id=*/3, /*pc=*/0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(17);
  wf->set_lds_base(cu->allocate_lds(256));
  wf->set_cluster_info(/*rank=*/1, /*size=*/2);

  constexpr uint64_t kGlobalAddr = 0x9100;
  constexpr uint32_t kLoadedValue = 0xabcdef01;
  for (uint32_t byte = 0; byte < sizeof(kLoadedValue); ++byte) {
    sim.memory->write8(kGlobalAddr + byte,
                       static_cast<uint8_t>((kLoadedValue >> (byte * 8)) & 0xffu));
  }

  auto state = std::make_unique<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  state->elem_size = 4;
  state->num_elems = 1;
  state->is_load = true;
  state->wait_counter_type = amdgpu::WaitCounterType::ASYNCCNT;
  state->lds_dst = true;
  state->lds_per_lane_addr = true;
  state->lds_base = wf->lds_base();
  state->wf_size = 32;
  state->lane_mask = 0x1;
  state->exec_mask = 0x1;
  state->cluster_multicast = true;
  state->cluster_mcast_mask = 0x1; // Selects rank 0, not the source rank 1.
  state->per_lane_addr[0] = kGlobalAddr;
  state->per_lane_lds_addr[0] = wf->lds_base() + 0x20;

  DeferredClusterLdsMulticastEngine deferred_engine;
  cu->set_cluster_lds_multicast_engine(&deferred_engine);
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), cu->l2());
  pipeline.issue(new TestMemoryInstruction(std::move(state)), *wf);

  EXPECT_EQ(wf->wait_counters().asynccnt, 1u);
  ASSERT_TRUE(static_cast<bool>(deferred_engine.completion));
  EXPECT_TRUE(deferred_engine.txn.targets.empty());

  cu->begin_workgroup(17, 3, 1);
  unsigned retirements = 0;
  cu->set_retirement_handler([&](auto groups) {
    ASSERT_EQ(groups.size(), 1u);
    EXPECT_EQ(groups.front().dispatch_id, 17u);
    EXPECT_EQ(groups.front().workgroup_id, 3u);
    ++retirements;
  });
  wf->end();
  EXPECT_EQ(wf->state(), amdgpu::WfState::ENDING);
  EXPECT_EQ(retirements, 0u);
  deferred_engine.completion();
  EXPECT_EQ(retirements, 1u);
  EXPECT_EQ(wf->wait_counters().asynccnt, 0u);
  cu->set_cluster_lds_multicast_engine(nullptr);
}

TEST(Gfx1250SimulationTest, ClusterLdsTargetsCoversMasksAndLifetime) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint32_t lds_bytes_per_wg = 256;
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32, /*kernarg_addr=*/0, lds_bytes_per_wg);

  ASSERT_TRUE(sim.engine->step());

  auto all = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0x3);
  ASSERT_EQ(all.size(), 2u);
  EXPECT_EQ(all[0].wg_id, 0u);
  EXPECT_EQ(all[1].wg_id, 1u);

  auto self = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0x1);
  ASSERT_EQ(self.size(), 1u);
  EXPECT_EQ(self[0].wg_id, 0u);

  auto peer = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0x2);
  ASSERT_EQ(peer.size(), 1u);
  EXPECT_EQ(peer[0].wg_id, 1u);

  auto peer_from_rank1 =
      sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/1, /*mcast_mask=*/0x1);
  ASSERT_EQ(peer_from_rank1.size(), 1u);
  EXPECT_EQ(peer_from_rank1[0].wg_id, 0u);

  auto zero_mask = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0);
  ASSERT_EQ(zero_mask.size(), 1u);
  EXPECT_EQ(zero_mask[0].wg_id, 0u);

  auto out_of_range =
      sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0x4);
  EXPECT_TRUE(out_of_range.empty());

  auto mixed_range =
      sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0x5);
  ASSERT_EQ(mixed_range.size(), 1u);
  EXPECT_EQ(mixed_range[0].wg_id, 0u);

  EXPECT_TRUE(sim.cp()
                  ->cluster_lds_targets(/*dispatch_id=*/999, /*wg_id=*/0,
                                        /*mcast_mask=*/0x3)
                  .empty());

  sim.engine->run();
  EXPECT_TRUE(sim.cp()
                  ->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0,
                                        /*mcast_mask=*/0x3)
                  .empty());
}

TEST(Gfx1250SimulationTest, ClusterLdsTargetsUseMultiDimensionalClusterPlacement) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint32_t lds_bytes_per_wg = 256;
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);

  amdgpu::AmdExtKernelDispatchPacket pkt{};
  pkt.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  pkt.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  pkt.setup = 2;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.cluster_count_x = 2;
  pkt.cluster_count_y = 2;
  pkt.cluster_count_z = 1;
  pkt.cluster_size_x = 2;
  pkt.cluster_size_y = 2;
  pkt.cluster_size_z = 1;
  pkt.group_segment_size = lds_bytes_per_wg;
  pkt.kernel_object = kernel_object;

  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  ASSERT_TRUE(sim.engine->step());

  auto cluster0 = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0xf);
  ASSERT_EQ(cluster0.size(), 4u);
  EXPECT_EQ(cluster0[0].wg_id, 0u);
  EXPECT_EQ(cluster0[1].wg_id, 1u);
  EXPECT_EQ(cluster0[2].wg_id, 4u);
  EXPECT_EQ(cluster0[3].wg_id, 5u);

  for (auto *cu : sim.cp()->compute_units()) {
    for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
      if (const auto *wave = cu->wf(slot); wave && !wave->is_halted()) {
        const auto base = sim.cp()->cluster_lds_targets(1, wave->wg_id(), /*mcast_mask=*/1);
        ASSERT_EQ(base.size(), 1u);
        EXPECT_EQ(wave->cluster_base_wg_id(), base.front().wg_id);
      }
    }
  }

  auto targets = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/5, /*mcast_mask=*/0x5);
  ASSERT_EQ(targets.size(), 2u);
  EXPECT_EQ(targets[0].wg_id, 0u);
  EXPECT_EQ(targets[1].wg_id, 4u);

  auto source = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/5, /*mcast_mask=*/0x8);
  ASSERT_EQ(source.size(), 1u);
  EXPECT_EQ(source[0].wg_id, 5u);

  constexpr uint32_t kValue = 0xfeed1234;
  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_wg_id = source[0].wg_id;
  txn.source_cluster_rank = source[0].cluster_rank;
  txn.source_lds_base = source[0].lds_base;
  txn.mcast_mask = 0x8;
  txn.bytes_per_lane = sizeof(kValue);
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = source[0].lds_base + 0x10;
  txn.payload.resize(sizeof(kValue));
  std::memcpy(txn.payload.data(), &kValue, sizeof(kValue));
  txn.targets = source;

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  bool deferred_callback_called = false;
  EXPECT_EQ(engine.submit(std::move(txn), [&]() { deferred_callback_called = true; }),
            amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_FALSE(deferred_callback_called);
  EXPECT_EQ(targets[0].cu->lds().read32(targets[0].lds_base + 0x10), 0u);
  EXPECT_EQ(targets[1].cu->lds().read32(targets[1].lds_base + 0x10), 0u);
  EXPECT_EQ(source[0].cu->lds().read32(source[0].lds_base + 0x10), kValue);

  sim.engine->run();
}

TEST(Gfx1250SimulationTest, ClusterLdsDoesNotRemapIntoNonParticipatingPeerLdsBase) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint32_t lds_bytes_per_wg = 256;
  constexpr uint32_t cluster_size = 8;
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize(make_single_se_gfx1250_config(/*num_cus=*/4)));
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, cluster_size,
                           /*workgroup_size_x=*/32, /*kernarg_addr=*/0, lds_bytes_per_wg);
  ASSERT_TRUE(sim.engine->step());

  struct RemapCase {
    amdgpu::ClusterLdsTarget source;
    amdgpu::ClusterLdsTarget target;
  };
  std::optional<RemapCase> remap_case;
  for (uint32_t wg_id = 0; wg_id < cluster_size && !remap_case; ++wg_id) {
    auto source = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, wg_id, /*mcast_mask=*/0);
    ASSERT_EQ(source.size(), 1u);
    ASSERT_NE(source[0].cu, nullptr);

    auto targets = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, wg_id,
                                                 /*mcast_mask=*/(1u << cluster_size) - 1);
    for (const auto &target : targets) {
      if (target.wg_id == wg_id) {
        continue;
      }
      if (target.cu == source[0].cu && target.lds_base != source[0].lds_base) {
        remap_case = RemapCase{source[0], target};
        break;
      }
    }
  }
  ASSERT_TRUE(remap_case.has_value());
  const auto source = remap_case->source;
  const auto target = remap_case->target;
  ASSERT_NE(target.cu, nullptr);
  EXPECT_EQ(target.cu, source.cu);
  EXPECT_NE(target.lds_base, source.lds_base);

  constexpr uint32_t kValue = 0x13579bdf;
  amdgpu::ClusterLdsMulticastTransaction txn{};
  txn.source_wg_id = source.wg_id;
  txn.source_cluster_rank = source.cluster_rank;
  txn.source_lds_base = source.lds_base;
  txn.mcast_mask = (1u << cluster_size) - 1;
  txn.bytes_per_lane = sizeof(kValue);
  txn.wf_size = 1;
  txn.lane_mask = 0x1;
  txn.per_lane_addr = true;
  txn.per_lane_lds_addr[0] = source.lds_base + 0x20;
  txn.payload.resize(sizeof(kValue));
  std::memcpy(txn.payload.data(), &kValue, sizeof(kValue));
  txn.targets = {target};

  amdgpu::ImmediateClusterLdsMulticastEngine engine;
  EXPECT_EQ(engine.submit(std::move(txn), []() {}), amdgpu::ClusterLdsMulticastResult::Complete);
  EXPECT_EQ(target.cu->lds().read32(target.lds_base + 0x20), 0u);
  EXPECT_EQ(source.cu->lds().read32(source.lds_base + 0x20), 0u);

  sim.engine->run();
}

TEST(Gfx1250SimulationTest, RejectsUnsupportedClusterSize) {
  constexpr uint64_t kernel_addr = 0x10000;
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1,
                           /*cluster_size_x=*/amdgpu::kClusterMulticastMaskBits + 1,
                           /*workgroup_size_x=*/32);

  (void)sim.engine->step();
  EXPECT_TRUE(sim.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(sim.memory->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(sim.cp()->dispatched_count(), 0u);
}

TEST(Gfx1250SimulationTest, RejectsMisalignedClusteredWorkgroupIdOffset) {
  constexpr uint64_t kernel_addr = 0x10000;
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  sim.cp()->set_workgroup_id_offset(1);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32);

  (void)sim.engine->step();
  EXPECT_TRUE(sim.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(sim.memory->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(sim.cp()->dispatched_count(), 0u);
}

TEST(Gfx1250SimulationTest, RejectsIncompleteClusterGrid) {
  constexpr uint64_t kernel_addr = 0x10000;
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/0);

  (void)sim.engine->step();
  EXPECT_TRUE(sim.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(sim.memory->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(sim.cp()->dispatched_count(), 0u);
}

// Each wave has one user cluster completion bit (CDNA5 ISA 5.6.6, Table 24).
// A wait can pass for round 0 after round 1 has already completed.
class ClusterWaitRecorder final : public ExecutionPlugin {
public:
  ClusterWaitRecorder() : ExecutionPlugin("cluster_wait_recorder") {}

  void onAmdgpuBarrierRoundCompleted(std::span<amdgpu::Wavefront *> notified,
                                     std::span<amdgpu::Wavefront *> armed,
                                     const BarrierRound &round) override {
    if (round.kind == BarrierKind::Cluster) {
      EXPECT_EQ(round.generation, armed_counts.size());
      EXPECT_EQ(notified.size(), 4u);
      armed_counts.push_back(armed.size());
    }
  }

  void onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wf, const BarrierRound &round) override {
    if (round.kind == BarrierKind::Cluster) {
      passed.at(wf.wg_id()).at(wf.wave_in_group()).push_back(round.generation);
    }
  }

  bool observes_memory_routing() const override { return true; }

  void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                  const amdgpu::Wavefront &wf) override {
    if (access.addresses.empty() || access.addresses.front() != wf.lds_base() + 64) {
      return;
    }
    if (wf.wave_in_group() == 1) {
      rounds_at_access.push_back(armed_counts.size());
    } else if (armed_counts.size() == 1) {
      overwrite_group = wf.wg_id();
      follower_waited_before_overwrite = !passed.at(wf.wg_id())[1].empty();
    }
  }

  std::vector<size_t> armed_counts;
  std::array<std::array<std::vector<uint64_t>, 2>, 2> passed;
  std::vector<size_t> rounds_at_access;
  std::optional<uint32_t> overwrite_group;
  bool follower_waited_before_overwrite = false;
};

enum class ClusterSchedule { LateRead, EarlyRead, BetweenRead, LateWrite, LocalJoin, BothWait };

bool waits_after_both_rounds(ClusterSchedule schedule) {
  return schedule == ClusterSchedule::LateRead || schedule == ClusterSchedule::LateWrite ||
         schedule == ClusterSchedule::LocalJoin;
}

// In each workgroup the leader publishes X and Y in round 0. Only one
// workgroup overwrites X before round 1, so deduplication by PC cannot hide
// a missing report from that workgroup. ADDTID gives each lane its own dword
// in X at byte 64 and Y at byte 192.
std::vector<uint32_t> cluster_race_kernel(ClusterSchedule schedule, uint32_t writer_group) {
  constexpr auto signal = cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 195})[0]; // -3
  constexpr auto wait = cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = 0xfffd})[0];
  constexpr auto local_signal =
      cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 193})[0]; // -1
  constexpr auto local_wait = cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = 0xffff})[0];
  constexpr auto drain = cdna5::build_sopp(cdna5::kSWaitDscntSopp)[0];
  constexpr auto nop = cdna5::build_sopp(cdna5::kSNopSopp)[0];
  constexpr auto store_x =
      cdna5::build_vds(cdna5::kDsStoreAddtidB32Vds, {.offset0 = 64, .data0 = 5});
  const auto data = [](uint16_t value) {
    return cdna5::build_vop1(cdna5::kVMovB32Vop1,
                             {.src0 = static_cast<uint16_t>(128 + value), .vdst = 5});
  };

  std::vector<uint32_t> leader;
  append_instruction(leader, data(11));
  append_instruction(leader, store_x);
  append_instruction(leader,
                     cdna5::build_vds(cdna5::kDsStoreAddtidB32Vds, {.offset0 = 192, .data0 = 5}));
  leader.insert(leader.end(), {drain, signal, wait});
  if (!waits_after_both_rounds(schedule)) {
    leader.insert(leader.end(), 40, nop);
  }
  // TTMP6 bit 0 selects the rank in this two-workgroup cluster.
  append_instruction(leader,
                     cdna5::build_sopc(cdna5::kSBitcmp0B32Sopc, {.ssrc0 = 114, .ssrc1 = 128}));
  const auto skip = writer_group == 0 ? cdna5::kSCbranchScc0Sopp : cdna5::kSCbranchScc1Sopp;
  // Skip the move, two-word store and DS wait on the other rank.
  append_instruction(leader, cdna5::build_sopp(skip, {.simm16 = 4}));
  append_instruction(leader, data(22));
  append_instruction(leader, store_x);
  leader.insert(leader.end(), {drain, signal, wait});
  if (schedule == ClusterSchedule::LocalJoin) {
    leader.insert(leader.end(), {local_signal, local_wait});
  }
  // Keep both waves alive until the tested accesses have issued.
  leader.insert(leader.end(), {local_signal, local_wait, S_ENDPGM_GFX12});

  std::vector<uint32_t> code;
  append_instruction(code,
                     cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 125})); // m0 = 0
  append_instruction(code,
                     cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4}));
  append_instruction(code, cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128}));
  append_instruction(code, cdna5::build_sopp(cdna5::kSCbranchScc0Sopp,
                                             {.simm16 = static_cast<uint16_t>(leader.size())}));
  code.insert(code.end(), leader.begin(), leader.end());

  // Only BothWait follows the ISA requirement to wait once per round.
  if (waits_after_both_rounds(schedule)) {
    code.insert(code.end(), 48, nop);
  }
  code.push_back(wait);
  if (schedule == ClusterSchedule::BothWait) {
    code.push_back(wait);
  } else if (schedule == ClusterSchedule::BetweenRead) {
    code.insert(code.end(), 64, nop);
  } else if (schedule == ClusterSchedule::LocalJoin) {
    code.insert(code.end(), {local_signal, local_wait});
  }
  append_instruction(code,
                     cdna5::build_vds(cdna5::kDsLoadAddtidB32Vds, {.offset0 = 192, .vdst = 9}));
  code.push_back(drain);
  if (schedule == ClusterSchedule::LateWrite) {
    append_instruction(code, data(33));
    append_instruction(code, store_x);
  } else {
    append_instruction(code,
                       cdna5::build_vds(cdna5::kDsLoadAddtidB32Vds, {.offset0 = 64, .vdst = 8}));
  }
  code.insert(code.end(), {drain, local_signal, local_wait, S_ENDPGM_GFX12});
  return code;
}

void check_cluster_race(ClusterSchedule schedule, uint32_t writer_group,
                        std::string_view conflict) {
  SCOPED_TRACE(writer_group);
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize(make_single_se_gfx1250_config(/*num_cus=*/2)));
  // Interleave the two CUs so delays apply to both workgroups.
  sim.cp()->set_dispatch_threads(1);
  for (auto *cu : sim.cp()->compute_units()) {
    cu->set_functional_quantum(1);
  }
  PluginSinkConfig config;
  auto &sink = config.emplace<StringSink>();
  sim.plugin_group = std::make_shared<ExecutionPluginGroup>(std::move(config));
  auto snapshots = std::make_unique<test::HaltSnapshotPlugin>();
  sim.snapshot = snapshots.get();
  ASSERT_TRUE(sim.plugin_group->add(std::move(snapshots)));
  auto recorder = std::make_unique<ClusterWaitRecorder>();
  const auto &rounds = *recorder;
  ASSERT_TRUE(sim.plugin_group->add(std::move(recorder)));
  auto race = std::make_unique<plugins::race_detector::RaceDetectorPlugin>();
  ASSERT_TRUE(race->initialize(R"({"lds_waw":true})").succeeded());
  ASSERT_TRUE(sim.plugin_group->add(std::move(race)));
  sim.soc->set_plugin_group(sim.plugin_group);
  sim.plugin_group->onInit();
  const auto code = cluster_race_kernel(schedule, writer_group);
  const auto kernel = sim.write_kernel(0x10000, code.data(), code.size());
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/64, /*kernarg_addr=*/0, /*group_segment_size=*/512);
  step_until_xcd_halted(sim);

  ASSERT_EQ(sim.snapshot->snapshots().size(), 4u);
  const bool early = schedule == ClusterSchedule::EarlyRead;
  const bool both = schedule == ClusterSchedule::BothWait;
  const bool stale = waits_after_both_rounds(schedule);
  EXPECT_EQ(rounds.armed_counts, (std::vector<size_t>{4, stale ? 2u : 4u}));
  EXPECT_EQ(rounds.overwrite_group, writer_group);
  EXPECT_EQ(rounds.follower_waited_before_overwrite, !stale);
  EXPECT_EQ(rounds.rounds_at_access, std::vector<size_t>(2, early ? 1 : 2));
  for (const auto &group : rounds.passed) {
    EXPECT_EQ(group[0], (std::vector<uint64_t>{0, 1}));
    EXPECT_EQ(group[1], both ? group[0] : std::vector<uint64_t>{0});
  }
  std::set<uint32_t> followers;
  for (const auto &wf : sim.snapshot->snapshots()) {
    if (wf.sgpr(4) != 32) {
      continue;
    }
    followers.insert(wf.wg_id);
    for (unsigned lane = 0; lane < 32; ++lane) {
      EXPECT_EQ(wf.vgpr(9, lane), 11u);
      if (schedule == ClusterSchedule::LateWrite) {
        EXPECT_EQ(wf.vgpr(5, lane), 33u);
      } else {
        EXPECT_EQ(wf.vgpr(8, lane), early || wf.wg_id != writer_group ? 11u : 22u);
      }
    }
  }
  EXPECT_EQ(followers, (std::set<uint32_t>{0, 1}));

  const auto &report = sink.str();
  if (conflict.empty()) {
    EXPECT_EQ(report.find("RACE "), std::string::npos) << report;
    return;
  }
  const auto expected = std::format("type=LDS access={} reg=64 wave={} lane=0 wg={},0,0 "
                                    "conflict={} producer_wave={} ",
                                    conflict == "RAW" ? "read" : "write", early ? 0 : 1,
                                    writer_group, conflict, early ? 1 : 0);
  EXPECT_NE(report.find(expected), std::string::npos) << report;
  EXPECT_EQ(report.find("RACE "), report.rfind("RACE ")) << report;
}

TEST(Gfx1250ClusterRaceTest, LateWaitAcquiresOnlyFirstRoundInEitherWorkgroup) {
  for (uint32_t group : {0u, 1u}) {
    check_cluster_race(ClusterSchedule::LateRead, group, "RAW");
  }
}

TEST(Gfx1250ClusterRaceTest, ReadAfterFirstWaitRacesWithLaterOverwrite) {
  check_cluster_race(ClusterSchedule::EarlyRead, 0, "WAR");
}

TEST(Gfx1250ClusterRaceTest, SecondCompletionWithoutWaitDoesNotOrderRead) {
  check_cluster_race(ClusterSchedule::BetweenRead, 1, "RAW");
}

TEST(Gfx1250ClusterRaceTest, WriteAfterStaleWaitRacesWithOverwrite) {
  check_cluster_race(ClusterSchedule::LateWrite, 1, "WAW");
}

TEST(Gfx1250ClusterRaceTest, WorkgroupBarrierOrdersReadAfterStaleWait) {
  check_cluster_race(ClusterSchedule::LocalJoin, 0, "");
}

TEST(Gfx1250ClusterRaceTest, WaitingForBothRoundsOrdersRead) {
  check_cluster_race(ClusterSchedule::BothWait, 1, "");
}

TEST(Gfx1250SimulationTest, ClusterLoadAsyncToLdsWritesOnlySelectedParticipants) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t input_addr = 0x2000;
  constexpr uint32_t lds_bytes_per_wg = 256;
  constexpr uint32_t lanes = 32;
  constexpr uint32_t canary = 0xa5c39e71u;

  for (uint32_t mask : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(mask);
    const auto set_mask =
        cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = uint8_t(128 + mask), .sdst = 125});
    // With mask zero, have only rank 1 issue the local load. The branch
    // skips the three-word load and the wait for rank 0.
    const auto skip_load =
        cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = uint16_t(mask == 0 ? 4 : 0)});
    const uint32_t code[] = {
        0xBE8000FFu,    static_cast<uint32_t>(input_addr), // s_mov_b32 s0, input_addr
        0xBE810080u,                                       // s_mov_b32 s1, 0
        set_mask[0],                                       // s_mov_b32 m0, mask
        0x30000082u,                                       // v_lshlrev_b32_e32 v0, 2, v0
        0xB8821D5Cu,                                       // s_getreg_b32 s2, hwreg(IB_STS2, 21, 4)
        0xBF068102u,                                       // s_cmp_eq_u32 s2, 1
        skip_load[0],   0xEE1AC000u,
        0x00000000u,    0x00000000u, // cluster_load_async_to_lds_b32 v0, v0, s[0:1]
        0xBFCA0000u,                 // s_wait_asynccnt 0
        S_ENDPGM_GFX12,
    };

    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize());
    const auto kernel = sim.write_kernel(kernel_addr, code, std::size(code), 128);
    std::array<uint32_t, lanes> input{};
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      input[lane] = 0x41000000u ^ (lane * 0x00010101u);
      sim.memory->write32(input_addr + lane * sizeof(uint32_t), input[lane]);
    }

    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch_clustered(kernel, /*cluster_count_x=*/1, /*cluster_size_x=*/2, lanes,
                             /*kernarg_addr=*/0, lds_bytes_per_wg);
    ASSERT_TRUE(sim.engine->step());
    auto targets =
        sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0, /*mcast_mask=*/0x3);
    ASSERT_EQ(targets.size(), 2u);
    ASSERT_NE(targets[0].cu, nullptr);
    ASSERT_NE(targets[1].cu, nullptr);
    EXPECT_NE(targets[0].cu, targets[1].cu);
    ASSERT_EQ(targets[0].cluster_rank, 0u);
    ASSERT_EQ(targets[1].cluster_rank, 1u);
    for (const auto &target : targets) {
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        target.cu->lds().write32(target.lds_base + lane * sizeof(uint32_t), canary);
      }
    }
    sim.engine->run();
    EXPECT_TRUE(sim.cp()->cluster_lds_targets(1, 0, 0x3).empty());

    const uint32_t selected_ranks = mask == 0 ? 2u : mask;
    for (const auto &target : targets) {
      const bool selected = selected_ranks & (1u << target.cluster_rank);
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        EXPECT_EQ(target.cu->lds().read32(target.lds_base + lane * sizeof(uint32_t)),
                  selected ? input[lane] : canary)
            << "rank " << target.cluster_rank << ", lane " << lane;
      }
    }
  }
}

TEST(Gfx1250SimulationTest, GlobalLoadAsyncToLdsDropsNetNegativeDestination) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t input_addr = 0x2600;
  constexpr uint32_t lds_bytes_per_wg = 2048;
  constexpr uint32_t kSentinel = 0xa5a5a5a5u;

  const uint32_t code[] = {
      0xBE8000FFu,    static_cast<uint32_t>(input_addr + 4), // s_mov_b32 s0, input_addr + 4
      0xBE810080u,                                           // s_mov_b32 s1, 0
      0x7E000280u,                                           // v_mov_b32_e32 v0, 0
      0xEE180000u,    0x00000000u,
      0xFFFFFC00u, // global_load_async_to_lds_b32 v0, v0, s[0:1] offset:-4
      0xBFCA0000u, // s_wait_asynccnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  sim.memory->write32(input_addr, 0x12345678u);

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = 32;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.group_segment_size = lds_bytes_per_wg;
  pkt.kernel_object = kernel_object;
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  ASSERT_TRUE(sim.engine->step());

  auto *wf = sim.cu()->wf(0);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->lds_size(), lds_bytes_per_wg);
  sim.cu()->lds().write32(wf->lds_base(), kSentinel);
  sim.engine->run();
  EXPECT_EQ(sim.cu()->lds().read32(wf->lds_base()), kSentinel);
}

TEST(Gfx1250SimulationTest, GlobalLoadAsyncToLdsDropsDestinationPastWorkgroupAllocation) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t input_addr = 0x2800;
  constexpr uint32_t lds_bytes_per_wg = 2048;
  constexpr uint32_t kSentinel = 0xa5a5a5a5u;

  const uint32_t code[] = {
      0xBE8000FFu,    static_cast<uint32_t>(input_addr - lds_bytes_per_wg),
      0xBE810080u, // s_mov_b32 s1, 0
      0x7E000280u, // v_mov_b32_e32 v0, 0
      0xEE180000u,    0x00000000u,
      0x00080000u, // global_load_async_to_lds_b32 v0, v0, s[0:1] offset:2048
      0xBFCA0000u, // s_wait_asynccnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  sim.memory->write32(input_addr, 0x12345678u);

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = 32;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.group_segment_size = lds_bytes_per_wg;
  pkt.kernel_object = kernel_object;
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  ASSERT_TRUE(sim.engine->step());

  auto *wf = sim.cu()->wf(0);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->lds_size(), lds_bytes_per_wg);
  const uint32_t outside_allocation = wf->lds_base() + lds_bytes_per_wg;
  sim.cu()->lds().write32(outside_allocation, kSentinel);
  sim.engine->run();
  EXPECT_EQ(sim.cu()->lds().read32(outside_allocation), kSentinel);
}

TEST(Gfx1250SimulationTest, ClusterLoadAsyncToLdsDropsNetNegativeDestination) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t input_addr = 0x2700;
  constexpr uint32_t lds_bytes_per_wg = 256;
  constexpr uint32_t kSentinel = 0xa5a5a5a5u;

  const uint32_t code[] = {
      0xBE8000FFu,    static_cast<uint32_t>(input_addr + 4), // s_mov_b32 s0, input_addr + 4
      0xBE810080u,                                           // s_mov_b32 s1, 0
      0xBEFD0083u,                                           // s_mov_b32 m0, 0x3
      0x7E000280u,                                           // v_mov_b32_e32 v0, 0
      0xEE1AC000u,    0x00000000u,
      0xFFFFFC00u, // cluster_load_async_to_lds_b32 v0, v0, s[0:1] offset:-4
      0xBFCA0000u, // s_wait_asynccnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  sim.memory->write32(input_addr, 0x12345678u);

  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32, /*kernarg_addr=*/0, lds_bytes_per_wg);
  ASSERT_TRUE(sim.engine->step());

  auto targets = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0,
                                               /*mcast_mask=*/0x3);
  ASSERT_EQ(targets.size(), 2u);
  for (const auto &target : targets) {
    target.cu->lds().write32(target.lds_base, kSentinel);
  }
  sim.engine->run();
  for (const auto &target : targets) {
    EXPECT_EQ(target.cu->lds().read32(target.lds_base), kSentinel);
  }
}

TEST(Gfx1250SimulationTest, ClusterLoadAsyncToLdsAppliesIoffsetToGlobalAndLds) {
  constexpr uint64_t kernel_addr = 0x10000;
  constexpr uint64_t input_addr = 0x2800;
  constexpr uint32_t lds_bytes_per_wg = 256;
  constexpr uint32_t instruction_offset = 4;

  const uint32_t code[] = {
      0xBE8000FFu,    static_cast<uint32_t>(input_addr), // s_mov_b32 s0, input_addr
      0xBE810080u,                                       // s_mov_b32 s1, 0
      0xBEFD0083u,                                       // s_mov_b32 m0, 0x3
      0x30000082u,                                       // v_lshlrev_b32_e32 v0, 2, v0
      0xEE1AC000u,    0x00000000u,
      0x00000400u, // cluster_load_async_to_lds_b32 v0, v0, s[0:1] offset:4
      0xBFCA0000u, // s_wait_asynccnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kernel_addr, code, std::size(code), 128);
  for (uint32_t byte = 0; byte < 256; ++byte) {
    sim.memory->write8(input_addr + byte, static_cast<uint8_t>(0xc0u + byte));
  }

  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32, /*kernarg_addr=*/0, lds_bytes_per_wg);
  ASSERT_TRUE(sim.engine->step());

  auto targets = sim.cp()->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0,
                                               /*mcast_mask=*/0x3);
  ASSERT_EQ(targets.size(), 2u);
  ASSERT_NE(targets[0].cu, nullptr);
  ASSERT_NE(targets[1].cu, nullptr);
  EXPECT_NE(targets[0].cu, targets[1].cu);
  sim.engine->run();

  auto read_unaligned_input = [&](uint32_t byte_offset) {
    uint32_t value = 0;
    for (uint32_t byte = 0; byte < 4; ++byte) {
      value |= static_cast<uint32_t>(sim.memory->read8(input_addr + byte_offset + byte))
               << (byte * 8);
    }
    return value;
  };

  for (uint32_t lane = 0; lane < 32; ++lane) {
    const uint32_t lds_offset = lane * 4 + instruction_offset;
    const uint32_t expected_value = read_unaligned_input(lds_offset);
    EXPECT_EQ(targets[0].cu->lds().read32(targets[0].lds_base + lds_offset), expected_value)
        << "lane " << lane;
    EXPECT_EQ(targets[1].cu->lds().read32(targets[1].lds_base + lds_offset), expected_value)
        << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, Ttmp7ClusterGridYDoesNotBleedIntoZAt16BitBoundary) {
  const uint32_t code[] = {S_ENDPGM_GFX12};

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(0x10000, code, std::size(code), 128);
  constexpr uint32_t kWorkgroupIdOffset = 0x10000;
  sim.cp()->set_workgroup_id_offset(kWorkgroupIdOffset);

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 2;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = 32;
  pkt.grid_size_y = 0x10001;
  pkt.grid_size_z = 1;
  pkt.kernel_object = kernel_object;

  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  ASSERT_TRUE(sim.engine->step());

  amdgpu::Wavefront *target = nullptr;
  amdgpu::ComputeUnitCore *target_cu = nullptr;
  for (uint32_t se_idx = 0; se_idx < sim.xcd()->num_shader_engines(); ++se_idx) {
    auto *se = sim.xcd()->shader_engine(se_idx);
    for (uint32_t cu_idx = 0; cu_idx < se->num_compute_units(); ++cu_idx) {
      auto *cu = se->compute_unit(cu_idx);
      for (uint32_t wf_idx = 0; wf_idx < cu->num_wf_slots(); ++wf_idx) {
        auto *wf = cu->wf(wf_idx);
        if (wf && wf->sgpr_alloc().count > 0 && wf->wg_id() == kWorkgroupIdOffset) {
          target = wf;
          target_cu = cu;
          break;
        }
      }
      if (target) {
        break;
      }
    }
    if (target) {
      break;
    }
  }

  ASSERT_NE(target, nullptr);
  ASSERT_NE(target_cu, nullptr);
  EXPECT_EQ(target_cu->read_sgpr(target->sgpr_alloc().base + 115), 0u);
}

TEST(Gfx1250SimulationTest, IbSts2ClusterFieldsAreZeroForOrdinaryDispatch) {
  const uint32_t code[] = {
      0xB882199Cu, // s_getreg_b32 s2, hwreg(IB_STS2, 6, 4)
      0xB8831D5Cu, // s_getreg_b32 s3, hwreg(IB_STS2, 21, 4)
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(0x10000, code, std::size(code), 128);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch(kernel_object, /*grid_size_x=*/32, /*workgroup_size_x=*/32);
  step_until_halted(*sim.engine, *sim.cu());

  ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
  const auto &wf = sim.snapshot->snapshots().front();
  EXPECT_EQ(wf.sgpr(2), 0u);
  EXPECT_EQ(wf.sgpr(3), 0u);
}

TEST(Gfx1250SimulationTest, DynamicClusterLaunchStateMatchesCompilerAbiWithAlignedOffset) {
  // Scalar workgroup-ID reconstruction emitted by clang 23 when cluster
  // dimensions are not fixed by an amdgpu-cluster-dims attribute.
  const uint32_t code[] = {
      0x9302FF72u,    0x0004000Cu, // s_bfe_u32 s2, ttmp6, 0x4000c
      0x9305FF72u,    0x00040010u, // s_bfe_u32 s5, ttmp6, 0x40010
      0x9309FF72u,    0x00040014u, // s_bfe_u32 s9, ttmp6, 0x40014
      0x81038102u,                 // s_add_co_i32 s3, s2, 1
      0x8B06FF73u,    0x0000FFFFu, // s_and_b32 s6, ttmp7, 0xffff
      0x81078105u,                 // s_add_co_i32 s7, s5, 1
      0x850A9073u,                 // s_lshr_b32 s10, ttmp7, 16
      0x810B8109u,                 // s_add_co_i32 s11, s9, 1
      0x8B048F72u,                 // s_and_b32 s4, ttmp6, 15
      0x96030375u,                 // s_mul_i32 s3, ttmp9, s3
      0x96070706u,                 // s_mul_i32 s7, s6, s7
      0x9308FF72u,    0x00040004u, // s_bfe_u32 s8, ttmp6, 0x40004
      0x960B0B0Au,                 // s_mul_i32 s11, s10, s11
      0x930CFF72u,    0x00040008u, // s_bfe_u32 s12, ttmp6, 0x40008
      0xB88D199Cu,                 // s_getreg_b32 s13, hwreg(IB_STS2, 6, 4)
      0x81030304u,                 // s_add_co_i32 s3, s4, s3
      0x81070708u,                 // s_add_co_i32 s7, s8, s7
      0x810B0B0Cu,                 // s_add_co_i32 s11, s12, s11
      0xBF06800Du,                 // s_cmp_eq_u32 s13, 0
      0x980A0B0Au,                 // s_cselect_b32 s10, s10, s11
      0x98030375u,                 // s_cselect_b32 s3, ttmp9, s3
      0x98060706u,                 // s_cselect_b32 s6, s6, s7
      0xB8821D5Cu,                 // s_getreg_b32 s2, hwreg(IB_STS2, 21, 4)
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(0x10000, code, std::size(code), 128);
  constexpr uint32_t kWorkgroupIdOffset = 16;
  sim.cp()->set_workgroup_id_offset(kWorkgroupIdOffset);

  amdgpu::AmdExtKernelDispatchPacket pkt{};
  pkt.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  pkt.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  pkt.setup = 3;
  pkt.workgroup_size_x = 32;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.cluster_count_x = 2;
  pkt.cluster_count_y = 2;
  pkt.cluster_count_z = 2;
  pkt.cluster_size_x = 4;
  pkt.cluster_size_y = 2;
  pkt.cluster_size_z = 1;
  pkt.kernel_object = kernel_object;

  test::AqlQueue queue(sim.memory, sim.cp());
  queue.submit(pkt);
  step_until_xcd_halted(sim);

  struct LaunchState {
    uint32_t workgroup_id;
    uint32_t ttmp6;
    uint32_t ttmp7;
    uint32_t ttmp9;
    uint32_t cluster_rank;
    uint32_t global_x;
    uint32_t global_y;
    uint32_t global_z;
    uint32_t cluster_id;
  };
  std::vector<LaunchState> states;
  for (const auto &wf : sim.snapshot->snapshots()) {
    states.push_back({wf.wg_id, wf.ttmp(6), wf.ttmp(7), wf.ttmp(9), wf.sgpr(2), wf.sgpr(3),
                      wf.sgpr(6), wf.sgpr(10), wf.sgpr(13)});
  }
  std::ranges::sort(states, [](const LaunchState &lhs, const LaunchState &rhs) {
    return lhs.workgroup_id < rhs.workgroup_id;
  });

  ASSERT_EQ(states.size(), 64u);
  for (uint32_t local_workgroup_id = 0; local_workgroup_id < states.size(); ++local_workgroup_id) {
    const uint32_t workgroup_id = local_workgroup_id + kWorkgroupIdOffset;
    const uint32_t workgroup_x = workgroup_id % 8;
    const uint32_t workgroup_y = (workgroup_id / 8) % 4;
    const uint32_t workgroup_z = workgroup_id / 32;
    const uint32_t local_x = workgroup_x % 4;
    const uint32_t local_y = workgroup_y % 2;
    const uint32_t local_z = workgroup_z % 1;
    const auto &state = states[local_workgroup_id];
    EXPECT_EQ(state.workgroup_id, workgroup_id);
    EXPECT_EQ(state.ttmp6, 0x07013000u | local_x | (local_y << 4) | (local_z << 8));
    EXPECT_EQ(state.ttmp7, (workgroup_z << 16) | (workgroup_y / 2));
    EXPECT_EQ(state.ttmp9, workgroup_x / 4);
    EXPECT_EQ(state.cluster_rank, local_x + 4 * local_y);
    EXPECT_EQ(state.global_x, workgroup_x);
    EXPECT_EQ(state.global_y, workgroup_y);
    EXPECT_EQ(state.global_z, workgroup_z);
    EXPECT_EQ(state.cluster_id, 1u);
  }
}

} // namespace
