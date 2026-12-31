// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wavefront_slot_test.cpp
/// @brief InstructionTiming and WavefrontSlots: the per-slot sequencer state a
/// cycle-level driver keeps for a compute unit.

#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_timing.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront_slot.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

// gfx1201 encodings (llvm-mc -mcpu=gfx1201).
constexpr uint32_t kMovS5Seven = 0xBE850087u;    // s_mov_b32 s5, 7
constexpr uint32_t kAddV2V1V0 = 0x4A040101u;     // v_add_nc_u32 v2, v1, v0 (reads v1)
constexpr uint32_t kSqrtV6V0 = 0x7E0C6700u;      // v_sqrt_f32 v6, v0
constexpr uint32_t kBranchSkipOne = 0xBFA00001u; // s_branch 1
constexpr uint32_t kWaitLoadcnt0 = 0xBFC00000u;  // s_wait_loadcnt 0
constexpr uint32_t kEndpgm = 0xBFB00000u;        // s_endpgm
constexpr uint32_t kSLoadS7 = 0xF40001C0u;       // s_load_b32 s7, s[0:1], 0x0
constexpr uint32_t kSLoadS7Hi = 0xF8000000u;
constexpr uint32_t kDsLoadV1 = 0xD8D80000u; // ds_load_b32 v1, v0
constexpr uint32_t kDsLoadV1Hi = 0x01000000u;
constexpr std::array<uint32_t, 3> kGlobalLoadV4{0xEE050000u, 4u,
                                                0u}; // global_load_b32 v4, v0, s[0:1]
constexpr std::array<uint32_t, 3> kFlatLoadV4{0xEC05007Cu, 4u, 0u}; // flat_load_b32 v4, v[0:1]
// s_sendmsg_rtn_b32 s4, sendmsg(MSG_RTN_GET_DOORBELL)
constexpr uint32_t kSendmsgRtnS4 = 0xBE844C80u;
// v_cndmask_b32_e64 v0, v1, v2, s4 (Wave32) / s[4:5] (Wave64): one encoding.
constexpr std::array<uint32_t, 2> kCndmaskMaskS4{0xD5010000u, 0x00120501u};

constexpr uint64_t kProgram = 0x1000;
constexpr uint64_t kOtherProgram = 0x2000;

/// Decode @p encoding as gfx1201 and classify it for a wave of @p wave_size lanes.
InstructionTiming classify_rdna4(Decoder &decoder, std::array<uint32_t, 4> encoding,
                                 uint8_t wave_size = 32) {
  auto decoded = decoder.decode(encoding.data());
  EXPECT_TRUE(decoded.succeeded());
  if (!decoded.succeeded()) {
    return {};
  }
  auto timing =
      InstructionTiming::classify(std::move(decoded.value()), IsaFamily::Rdna4, 0x100, wave_size);
  EXPECT_TRUE(timing.has_value());
  return timing ? std::move(*timing) : InstructionTiming{};
}

/// Decode @p encoding as gfx1250 and classify it for a Wave32 wave whose VGPR
/// banks before the instruction are @p banks.
InstructionTiming classify_gfx1250(Decoder &decoder, std::array<uint32_t, 4> encoding,
                                   const VgprMsbBanks *banks) {
  auto decoded = decoder.decode(encoding.data());
  EXPECT_TRUE(decoded.succeeded());
  if (!decoded.succeeded()) {
    return {};
  }
  auto timing =
      InstructionTiming::classify(std::move(decoded.value()), IsaFamily::Cdna5, 0x100, 32, banks);
  EXPECT_TRUE(timing.has_value());
  return timing ? std::move(*timing) : InstructionTiming{};
}

/// The counters the CU charges for a FLAT request once it has routed its
/// lanes, as MemoryPipeline::issue_counters() derives them.
MemoryPipeline::WaitCounterTokens routed_flat_counters(const InstructionTiming &flat, bool global,
                                                       bool lds) {
  MemoryPipeline::WaitCounterTokens tokens;
  const auto *issue = flat.instruction().amdgpu_memory_issue_info();
  EXPECT_NE(issue, nullptr);
  if (!issue) {
    return tokens;
  }
  // Hold the routed info: counter_obligations() is a view into it.
  const MemoryIssueInfo routed = issue->for_flat_memory_domains(global, lds);
  for (const auto obligation : routed.counter_obligations()) {
    for (uint8_t i = 0; i < obligation.counter_increment(); ++i) {
      tokens.types[tokens.size++] = obligation.wait_counter_type();
    }
  }
  return tokens;
}

class InstructionTimingTest : public ::testing::Test {
protected:
  InstructionTiming classify(std::array<uint32_t, 4> encoding, uint8_t wave_size = 32) {
    return classify_rdna4(*decoder, encoding, wave_size);
  }

  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
};

TEST_F(InstructionTimingTest, ClassifiesBlocksAndSerialization) {
  ASSERT_NE(decoder, nullptr);
  const auto salu = classify({kMovS5Seven, 0, 0, 0});
  ASSERT_NE(salu.inst, nullptr);
  EXPECT_EQ(salu.block(), ExecutionBlock::SALU);
  EXPECT_EQ(salu.pc, 0x100u);
  EXPECT_EQ(salu.size(), 4u);
  EXPECT_FALSE(salu.serializing());

  const auto valu = classify({kAddV2V1V0, 0, 0, 0});
  EXPECT_EQ(valu.block(), ExecutionBlock::VALU);
  EXPECT_TRUE(valu.hazards.contains({RegClass::VGPR, 1, 1}));
  EXPECT_TRUE(valu.writes.contains({RegClass::VGPR, 2, 1}));
  EXPECT_FALSE(valu.writes.contains({RegClass::VGPR, 1, 1}));
  EXPECT_FALSE(valu.instruction().is_transcendental());
  EXPECT_TRUE(classify({kSqrtV6V0, 0, 0, 0}).instruction().is_transcendental());

  const auto branch = classify({kBranchSkipOne, 0, 0, 0});
  EXPECT_EQ(branch.block(), ExecutionBlock::BRANCH);
  EXPECT_TRUE(branch.redirects_fetch());
  EXPECT_TRUE(branch.serializing());

  EXPECT_TRUE(classify({kEndpgm, 0, 0, 0}).instruction().is_program_terminator());

  const auto wait = classify({kWaitLoadcnt0, 0, 0, 0});
  EXPECT_TRUE(wait.instruction().is_waitcnt());
  EXPECT_TRUE(wait.serializing());
}

TEST_F(InstructionTimingTest, CopyRelocatedToOtherCodeSharesTheInstruction) {
  ASSERT_NE(decoder, nullptr);
  const InstructionTiming timing = classify({kAddV2V1V0, 0, 0, 0});
  ASSERT_NE(timing.inst, nullptr);
  // The same code words at another address: copy the record, rewrite its pc.
  InstructionTiming copy = timing;
  copy.pc = 0x200;
  EXPECT_EQ(copy.inst, timing.inst);
  EXPECT_EQ(copy.pc, 0x200u);
  EXPECT_EQ(timing.pc, 0x100u);
  EXPECT_EQ(copy.block(), ExecutionBlock::VALU);
  EXPECT_EQ(copy.hazards, timing.hazards);
  EXPECT_EQ(copy.writes, timing.writes);
}

TEST_F(InstructionTimingTest, WaveMaskOperandsFollowTheWaveSize) {
  ASSERT_NE(decoder, nullptr);
  // The mask is s4 in Wave32 and s[4:5] in Wave64: a fixed width would add a
  // false dependency on s5 in Wave32 or miss the real one in Wave64.
  const auto wave32 = classify({kCndmaskMaskS4[0], kCndmaskMaskS4[1], 0, 0}, 32);
  EXPECT_TRUE(wave32.hazards.contains({RegClass::SGPR, 4, 1}));
  EXPECT_FALSE(wave32.hazards.contains({RegClass::SGPR, 5, 1}));

  const auto wave64 = classify({kCndmaskMaskS4[0], kCndmaskMaskS4[1], 0, 0}, 64);
  EXPECT_TRUE(wave64.hazards.contains({RegClass::SGPR, 4, 1}));
  EXPECT_TRUE(wave64.hazards.contains({RegClass::SGPR, 5, 1}));
}

TEST(InstructionTimingVgprMsbTest, BanksSeparateTheSameEncodedIndex) {
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  // v_wmma_f32_16x16x32_f16 v[0:7], v[8:15], v[16:23], v[0:7] (llvm-mc -mcpu=gfx1250).
  const std::array<uint32_t, 4> wmma = {0xCC600000u, 0x1C022108u, 0, 0};
  const auto classify = [&](const VgprMsbBanks *banks) {
    return classify_gfx1250(*decoder, wmma, banks);
  };
  // S_SET_VGPR_MSB order: src0, src1, src2, dst, two bits each.
  const VgprMsbBanks low = unpack_vgpr_msb_banks(0x00);
  const VgprMsbBanks high = unpack_vgpr_msb_banks(0x50); // src2 and dst in bank 1
  VgprMsbBanks unknown_dst = low;
  unknown_dst[3].reset();

  const auto encoded = classify(nullptr);
  const auto bank0 = classify(&low);
  const auto bank1 = classify(&high);
  const auto unknown = classify(&unknown_dst);
  EXPECT_TRUE(encoded.writes.contains({RegClass::VGPR, 0, 8}));
  EXPECT_TRUE(bank0.writes.contains({RegClass::VGPR, 0, 8}));
  EXPECT_FALSE(bank0.writes.intersects(RegisterRef{RegClass::VGPR, 256, 8}));
  // Bank 1's accumulator is v[256:263]; srcA and srcB stay in bank 0.
  EXPECT_TRUE(bank1.writes.contains({RegClass::VGPR, 256, 8}));
  EXPECT_TRUE(bank1.hazards.contains({RegClass::VGPR, 256, 8}));
  EXPECT_TRUE(bank1.hazards.contains({RegClass::VGPR, 8, 16}));
  EXPECT_FALSE(bank1.hazards.intersects(RegisterRef{RegClass::VGPR, 0, 8}));
  EXPECT_FALSE(bank1.writes.intersects(bank0.writes));
  // A definition of unknown bank may be any of the four.
  for (uint16_t bank = 0; bank < 4; ++bank) {
    EXPECT_TRUE(unknown.writes.contains({RegClass::VGPR, static_cast<uint16_t>(bank * 256), 8}))
        << bank;
  }
}

TEST_F(InstructionTimingTest, CountsMemoryCounterIncrements) {
  ASSERT_NE(decoder, nullptr);
  const auto smem = classify({kSLoadS7, kSLoadS7Hi, 0, 0});
  EXPECT_EQ(smem.block(), ExecutionBlock::SMEM);
  ASSERT_EQ(smem.counters.size, 1u);

  const auto lds = classify({kDsLoadV1, kDsLoadV1Hi, 0, 0});
  EXPECT_EQ(lds.block(), ExecutionBlock::LDS);
  ASSERT_EQ(lds.counters.size, 1u);
  EXPECT_EQ(lds.counters.types[0], WaitCounterType::DSCNT);

  const auto load = classify({kGlobalLoadV4[0], kGlobalLoadV4[1], kGlobalLoadV4[2], 0});
  EXPECT_EQ(load.block(), ExecutionBlock::VMEM);
  EXPECT_EQ(load.size(), 12u);
  ASSERT_EQ(load.counters.size, 1u);
  EXPECT_EQ(load.counters.types[0], WaitCounterType::LOADCNT);
  EXPECT_TRUE(load.writes.contains({RegClass::VGPR, 4, 1}));

  // Before routing, a FLAT load may reach either domain: it reserves both.
  const auto flat = classify({kFlatLoadV4[0], kFlatLoadV4[1], kFlatLoadV4[2], 0});
  ASSERT_EQ(flat.counters.size, 2u);
  EXPECT_EQ(flat.counters.types[0], WaitCounterType::LOADCNT);
  EXPECT_EQ(flat.counters.types[1], WaitCounterType::DSCNT);

  EXPECT_EQ(classify({kMovS5Seven, 0, 0, 0}).counters.size, 0u);
}

TEST_F(InstructionTimingTest, CountsScalarMessageReturns) {
  ASSERT_NE(decoder, nullptr);
  // RDNA4 counts one KMCNT unit for the send and one for the returned value,
  // though the message issues through SALU.
  const auto message = classify({kSendmsgRtnS4, 0, 0, 0});
  EXPECT_EQ(message.block(), ExecutionBlock::SALU);
  ASSERT_EQ(message.counters.size, 2u);
  EXPECT_EQ(message.counters.types[0], WaitCounterType::KMCNT);
  EXPECT_EQ(message.counters.types[1], WaitCounterType::KMCNT);
  EXPECT_TRUE(message.writes.contains({RegClass::SGPR, 4, 1}));
}

// Deliberately misleading display names exercise the numeric classification
// contract without relying on the production generator's mnemonic spelling.
class TimingMetadataInstruction final : public Instruction {
public:
  TimingMetadataInstruction(std::string_view name, uint64_t flags, Operation operation,
                            MemoryKind kind = MemoryKind::None)
      : Instruction(name, nullptr) {
    flags_ = flags;
    set_amdgpu_operation(operation);
    if (kind != MemoryKind::None) {
      set_amdgpu_memory(MemoryAddressing::Global, kind);
    }
  }
};

TEST(InstructionTimingMetadata, CounterClassificationIgnoresDisplayNames) {
  const auto store = InstructionTiming::classify(
      std::make_unique<TimingMetadataInstruction>("display_load", VMEM, Operation::GLOBAL_STORE_B32,
                                                  MemoryKind::Store),
      IsaFamily::Rdna4, 0, 32);
  ASSERT_TRUE(store);
  ASSERT_EQ(store->counters.size, 1u);
  EXPECT_EQ(store->counters.types[0], WaitCounterType::STORECNT);

  const auto load = InstructionTiming::classify(
      std::make_unique<TimingMetadataInstruction>("global_store_b32", VMEM,
                                                  Operation::GLOBAL_LOAD_B32, MemoryKind::Load),
      IsaFamily::Rdna4, 0, 32);
  ASSERT_TRUE(load);
  ASSERT_EQ(load->counters.size, 1u);
  EXPECT_EQ(load->counters.types[0], WaitCounterType::LOADCNT);

  const auto message =
      InstructionTiming::classify(std::make_unique<TimingMetadataInstruction>(
                                      "display_message", SALU, Operation::S_SENDMSG_RTN_B32),
                                  IsaFamily::Rdna4, 0, 32);
  ASSERT_TRUE(message);
  ASSERT_EQ(message->counters.size, 2u);
  EXPECT_EQ(message->counters.types[0], WaitCounterType::KMCNT);
  EXPECT_EQ(message->counters.types[1], WaitCounterType::KMCNT);
}

ComputeUnitCore::Config cu_config(IsaFamily arch, rj_code_target_id_t target) {
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.target = target;
  config.num_wf_slots = 2;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  return config;
}

class StandaloneEngineTest : public ::testing::Test {
protected:
  void configure(IsaFamily arch, rj_code_target_id_t target, ArithmeticPolicy arithmetic = {},
                 simdojo::ExecMode mode = simdojo::ExecMode::FUNCTIONAL) {
    l2.set_backing_memory(&memory);
    ShaderEngine::Config config{2, cu_config(arch, target), 2};
    config.compute_unit.arithmetic = arithmetic;
    engine = ShaderEngine::create("se", config, arch, &memory, &l2, mode);
    ASSERT_NE(engine, nullptr);
    entry.kernel_entry_pc = kProgram;
    entry.grid_wgs_x = entry.grid_size_x = 2;
    entry.workgroup_size_x = 1;
    for (uint32_t i = 0; i < 2; ++i) {
      ASSERT_FALSE(engine->spi().enqueue_wg(0, i, &entry).failed());
    }
  }

  bool dispatch() {
    return engine->spi().try_dispatch([&](ComputeUnitCore *, Wavefront *wf, const DispatchEntry &,
                                          uint32_t wg, uint32_t) { waves[wg] = wf; });
  }

  GpuMemory memory{"memory"};
  L2Cache l2{"l2"};
  DispatchEntry entry{};
  std::unique_ptr<ShaderEngine> engine;
  std::array<Wavefront *, 2> waves{};
};

TEST_F(StandaloneEngineTest, DispatchModeRoundsFp32AddUp) {
  entry.initial_mode_raw = 0xf1;
  ASSERT_NO_FATAL_FAILURE(configure(IsaFamily::Rdna4, ROCJITSU_CODE_TARGET_GFX1201,
                                    {.semantics = ArithmeticSemantics::BitExactBestEffort}));
  memory.write32(kProgram, 0x060c0300u); // v_add_f32_e32 v6, v0, v1
  memory.write32(kProgram + 4, kEndpgm);
  ASSERT_TRUE(dispatch());
  auto &wave = *waves[0];
  EXPECT_EQ(wave.mode_raw(), entry.initial_mode_raw);
  // 1 + 2^-24 is halfway between adjacent FP32 values.
  wave.debug_write_vgpr(0, 0, 0x3f800000u);
  wave.debug_write_vgpr(1, 0, 0x33800000u);
  engine->compute_unit(0)->step();
  EXPECT_EQ(wave.debug_read_vgpr(6, 0), 0x3f800001u);
  engine->compute_unit(0)->step();
  EXPECT_TRUE(wave.is_halted());
}

TEST_F(StandaloneEngineTest, CuIdsAndScratchSlotsAreDistinct) {
  ASSERT_NO_FATAL_FAILURE(configure(IsaFamily::Cdna3, ROCJITSU_CODE_TARGET_GFX942));
  ASSERT_TRUE(dispatch());
  ASSERT_TRUE(dispatch());
  for (uint32_t i = 0; i < 2; ++i) {
    constexpr uint16_t cu_id_field = 4 | (8 << 6) | (3 << 11); // HW_ID[11:8]
    uint32_t id = 0;
    EXPECT_EQ(read_hwreg_field(*waves[i], cu_id_field, id), HwregAccessResult::Success);
    EXPECT_EQ(id, i);
    EXPECT_EQ(waves[i]->scratch_scoreboard_id(), i * 2);
    waves[i]->halt();
  }
}

TEST_F(StandaloneEngineTest, SecondGroupWaitsForEngineScratchSlot) {
  entry.scratch_wave_limit_per_se = 1;
  ASSERT_NO_FATAL_FAILURE(configure(IsaFamily::Cdna3, ROCJITSU_CODE_TARGET_GFX942));
  ASSERT_TRUE(dispatch());
  ASSERT_FALSE(dispatch());
  waves[0]->halt();
  ASSERT_TRUE(dispatch());
  EXPECT_EQ(waves[1]->scratch_scoreboard_id(), 0u);
  waves[1]->halt();
}

TEST_F(StandaloneEngineTest, FailedWaveSetupRewindsSharedLdsWithoutPublishingWaves) {
  ASSERT_NO_FATAL_FAILURE(configure(IsaFamily::Rdna4, ROCJITSU_CODE_TARGET_GFX1201));
  // Standalone pipe queues use CU mode. Exercise paired placement directly.
  auto paired = entry;
  paired.wgp_mode = true;
  paired.group_segment_fixed_size = 4096;
  paired.kernel_wave_size = 32;
  paired.grid_size_x = 128;
  paired.workgroup_size_x = 64;
  paired.wfs_per_workgroup = 2;
  paired.total_wgs = 2;
  uint32_t reservations = 0;
  auto &spi = engine->spi();
  for (auto *cu : spi.compute_units()) {
    cu->set_wave_reservation_handler([&](Wavefront &wf) {
      EXPECT_EQ(wf.wg_id(), reservations / 2);
      EXPECT_EQ(wf.wave_in_group(), reservations % 2);
      ++reservations;
    });
  }
  auto launch = [&](uint32_t group) {
    auto placement = spi.allocate_workgroup(paired, group);
    ASSERT_TRUE(placement);
    ASSERT_EQ(ShaderProcessorInput::launch_workgroup(
                  *placement, paired, group,
                  [](Wavefront *, uint32_t) { return VmAccessOutcome::Complete; },
                  [&](std::span<Wavefront *> placed) { waves[group] = placed.front(); }),
              VmAccessOutcome::Complete);
  };
  ASSERT_NO_FATAL_FAILURE(launch(0));
  EXPECT_EQ(reservations, 2u);

  auto second = spi.allocate_workgroup(paired, 1);
  ASSERT_TRUE(second);
  EXPECT_EQ(second->lds_base, 4096u);
  EXPECT_EQ(ShaderProcessorInput::launch_workgroup(
                *second, paired, 1,
                [](Wavefront *, uint32_t index) {
                  return index == 0 ? VmAccessOutcome::Complete : VmAccessOutcome::Malformed;
                },
                [](std::span<Wavefront *>) { ADD_FAILURE() << "published incomplete workgroup"; }),
            VmAccessOutcome::Malformed);
  EXPECT_FALSE(second->cu->has_active_wfs());
  EXPECT_EQ(reservations, 2u);
  ASSERT_NO_FATAL_FAILURE(launch(1));
  EXPECT_EQ(reservations, 4u);
  EXPECT_EQ(waves[1]->lds_base(), second->lds_base);
  EXPECT_FALSE(waves[0]->is_halted());
}

TEST_F(StandaloneEngineTest, ExternalDriverOwnsLiveAqlIssueAndRealtimeReads) {
  ASSERT_NO_FATAL_FAILURE(
      configure(IsaFamily::Cdna3, ROCJITSU_CODE_TARGET_GFX942, {}, simdojo::ExecMode::CLOCKED));
  entry.uses_kfd_queue_abi = true;
  auto *cu = engine->compute_unit(0);
  ASSERT_TRUE(cu->bind_issue_driver([] {}).succeeded());
  cu->restore_model_realtime(simdojo::TICKS_PER_SECOND);
  ASSERT_TRUE(dispatch());
  EXPECT_EQ(waves[0]->realtime_timestamp(), 1'000'000'000u);
  EXPECT_FALSE(engine->spi().step());
  EXPECT_EQ(cu->cycle_count(), 0u);

  ASSERT_TRUE(dispatch());
  // The sibling with no issue driver still uses the live guest's host epoch.
  EXPECT_GT(waves[1]->realtime_timestamp(), 0u);
}

TEST_F(StandaloneEngineTest, OrderedAppendSharesCounterAcrossCus) {
  entry.num_user_sgprs = 1;
  entry.enable_wg_info = true;
  entry.ordered_append = DispatchEntry::OrderedAppend::PerWorkgroup;
  ASSERT_NO_FATAL_FAILURE(configure(IsaFamily::Rdna2, ROCJITSU_CODE_TARGET_GFX1030));
  const uint32_t shader[] = {
      0x93fcff02, 0x000c0006, // s_bfe_u32 m0, s2, {offset=6, width=12}
      0x7e020281,             // v_mov_b32 v1, 1
      0xd8fe0300, 0x02000001, // ds_ordered_count v2, v1 release, done, gds
      0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
      0xbf810000,             // s_endpgm
  };
  memory.load_image(reinterpret_cast<const uint8_t *>(shader), sizeof(shader), kProgram);
  ASSERT_TRUE(dispatch());
  ASSERT_TRUE(dispatch());
  ASSERT_NE(&waves[0]->cu(), &waves[1]->cu());
  for (uint32_t i = 0; i < 2; ++i) {
    auto &wave = *waves[i];
    EXPECT_EQ((wave.debug_read_sgpr(2) >> 6) & 0xfff, i);
    const auto end = kProgram + sizeof(shader) - 4;
    for (unsigned step = 0; step < 100 && wave.pc != end && !wave.is_halted(); ++step) {
      engine->compute_unit(i)->step();
    }
    ASSERT_EQ(wave.pc, end);
    EXPECT_EQ(wave.debug_read_vgpr(2, 0), i);
    engine->compute_unit(i)->step();
    EXPECT_TRUE(wave.is_halted());
  }
  engine->compute_unit(0)->gws_device().access_gds(
      IsaFamily::Rdna2, entry.process_id, [](const Lds &gds) { EXPECT_EQ(gds.read32(0), 2u); });
}

class WavefrontSlotsTest : public ::testing::Test {
protected:
  void SetUp() override {
    l2.set_backing_memory(&memory);
    auto config = cu_config(IsaFamily::Rdna4, ROCJITSU_CODE_TARGET_GFX1201);
    cu = ComputeUnitCore::create("wavefront_slot_cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    for (size_t i = 0; i < 4; ++i) {
      memory.write32(kProgram + i * 4, kEndpgm);
      memory.write32(kOtherProgram + i * 4, kEndpgm);
    }
    slots = std::make_unique<WavefrontSlots>(*cu, 3);
  }

  void TearDown() override {
    for (uint32_t slot = 0; cu && slot < cu->num_wf_slots(); ++slot) {
      if (Wavefront *wave = cu->wf(slot); wave && !wave->is_halted()) {
        wave->halt();
      }
    }
  }

  Wavefront *dispatch(uint64_t pc = kProgram) { return cu->dispatch_wf(0, pc, 104, 256); }

  InstructionTiming classify(std::array<uint32_t, 4> encoding) {
    return classify_rdna4(*decoder, encoding);
  }

  /// A VALU instruction writing @p dst and reading @p src. Built by hand: the
  /// slot reads only the register sets and counters, never the instruction.
  static InstructionTiming valu(uint16_t dst, uint16_t src) {
    InstructionTiming inst;
    inst.writes.expand({RegClass::VGPR, dst, 1});
    inst.hazards.expand({RegClass::VGPR, src, 1});
    inst.hazards.expand({RegClass::VGPR, dst, 1});
    return inst;
  }

  GpuMemory memory{"wavefront_slot_memory"};
  L2Cache l2{"wavefront_slot_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  std::unique_ptr<WavefrontSlots> slots;
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
};

TEST_F(WavefrontSlotsTest, ExecutesScalarMoveAndTerminates) {
  memory.write32(kProgram, kMovS5Seven);
  auto *wave = dispatch();
  ASSERT_NE(wave, nullptr);
  cu->step();
  EXPECT_EQ(wave->debug_read_sgpr(5), 7u);
  cu->step();
  EXPECT_TRUE(wave->is_halted());
}

TEST_F(WavefrontSlotsTest, FunctionalQuantumDeliversRetirementBeforeTheNextStep) {
  // Both workgroups run in one quantum. The second retires one step after the first.
  constexpr uint32_t moves = 17;
  for (uint32_t i = 0; i < moves; ++i) {
    memory.write32(kProgram + i * 4, kMovS5Seven);
    memory.write32(kOtherProgram + i * 4, kMovS5Seven);
  }
  memory.write32(kProgram + moves * 4, kEndpgm);
  memory.write32(kOtherProgram + moves * 4, kMovS5Seven);
  memory.write32(kOtherProgram + (moves + 1) * 4, kEndpgm);
  auto *first = dispatch();
  auto *second = cu->dispatch_wf(1, kOtherProgram, 104, 256);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  cu->begin_workgroup(first->dispatch_id(), 0, 1);
  cu->begin_workgroup(second->dispatch_id(), 1, 1);

  unsigned notices = 0;
  cu->set_retirement_handler([&](auto retired) {
    ASSERT_EQ(retired.size(), 1u);
    EXPECT_EQ(retired.front().workgroup_id, notices);
    ++notices;
    if (retired.front().workgroup_id == 0) {
      EXPECT_FALSE(second->is_halted());
      EXPECT_EQ(second->pc, kOtherProgram + (moves + 1) * 4);
    }
  });
  const auto result = cu->run_quantum();
  cu->set_retirement_handler({});
  EXPECT_TRUE(result.ran);
  EXPECT_FALSE(result.yielded);
  EXPECT_EQ(result.iterations, moves + 1);
  EXPECT_EQ(notices, 2u);
  EXPECT_TRUE(second->is_halted());
}

TEST_F(WavefrontSlotsTest, RetiringInsideAFlushQueuesTheNextNotice) {
  memory.write32(kProgram, kEndpgm);
  memory.write32(kOtherProgram, kMovS5Seven);
  memory.write32(kOtherProgram + 4, kEndpgm);
  auto *first = dispatch();
  auto *second = cu->dispatch_wf(1, kOtherProgram, 104, 256);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  cu->begin_workgroup(first->dispatch_id(), 0, 1);
  cu->begin_workgroup(second->dispatch_id(), 1, 1);

  unsigned delivered = 0;
  cu->set_retirement_handler([&](auto retired) {
    ASSERT_EQ(retired.size(), 1u);
    EXPECT_EQ(retired.front().workgroup_id, delivered);
    ++delivered;
    if (retired.front().workgroup_id == 0) {
      ASSERT_FALSE(second->is_halted());
      EXPECT_FALSE(cu->step());
      EXPECT_TRUE(second->is_halted());
      // The outer flush delivers this notice after the handler returns.
      EXPECT_EQ(delivered, 1u);
    }
  });
  cu->run_quantum();
  cu->set_retirement_handler({});
  EXPECT_EQ(delivered, 2u);
}

TEST_F(WavefrontSlotsTest, LaunchFillsTheReservedSlotInArrivalOrder) {
  ASSERT_EQ(slots->size(), 2u);
  EXPECT_FALSE((*slots)[0].active());
  Wavefront *first = dispatch();
  Wavefront *second = dispatch();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  WavefrontSlot &slot0 = (*slots)[first->wf_id()];
  WavefrontSlot &slot1 = (*slots)[second->wf_id()];
  EXPECT_TRUE(slot0.active());
  EXPECT_EQ(slot0.wf, first);
  EXPECT_EQ(slot0.generation, first->dispatch_generation());
  EXPECT_TRUE(slot0.frontend_empty());
  EXPECT_LT(slot0.age, slot1.age);

  const WavefrontKey key = slots->key(first->wf_id());
  EXPECT_EQ(key.cu, 3u);
  EXPECT_EQ(key.slot, first->wf_id());
  EXPECT_EQ(key.generation, first->dispatch_generation());
  EXPECT_EQ(slots->live(key), &slot0);
  EXPECT_EQ(slots->live({.cu = 0, .slot = key.slot, .generation = key.generation}), nullptr);
}

TEST_F(WavefrontSlotsTest, LaunchStartsFetchAtTheEntryPc) {
  Wavefront *wave = dispatch(kProgram);
  ASSERT_NE(wave, nullptr);
  WavefrontSlot &slot = (*slots)[wave->wf_id()];
  EXPECT_EQ(slot.fetch_pc, kProgram);

  // The previous occupant's cursor does not survive into the slot's next wave.
  slot.fetch_pc = kProgram + 8;
  wave->halt();
  ASSERT_EQ(dispatch(kOtherProgram), wave);
  EXPECT_TRUE(slot.active());
  EXPECT_EQ(slot.fetch_pc, kOtherProgram);
}

TEST_F(WavefrontSlotsTest, ARolledBackDispatchLeavesTheSlotInactive) {
  Wavefront *wave = dispatch();
  ASSERT_NE(wave, nullptr);
  const WavefrontKey key = slots->key(wave->wf_id());
  ASSERT_NE(slots->live(key), nullptr);

  // The CU frees the wave without the slot hearing of it; active() sees it.
  cu->abort_dispatch(wave->dispatch_id());
  EXPECT_FALSE((*slots)[key.slot].active());
  EXPECT_EQ(slots->live(key), nullptr);
}

TEST_F(WavefrontSlotsTest, KeysGoStaleWhenTheWaveLeavesOrIsSquashed) {
  Wavefront *wave = dispatch();
  ASSERT_NE(wave, nullptr);
  const WavefrontKey key = slots->key(wave->wf_id());
  WavefrontSlot &slot = (*slots)[key.slot];
  const uint64_t epoch = slot.epoch;
  EXPECT_EQ(slots->current(key, epoch), &slot);

  // A squash leaves the wave live but discards work that precedes issue.
  slot.squash(/*flush=*/false);
  EXPECT_EQ(slots->live(key), &slot);
  EXPECT_EQ(slots->current(key, epoch), nullptr);

  // A halted wave, or a new dispatch into its slot, no longer matches.
  wave->halt();
  EXPECT_EQ(slots->live(key), nullptr);
  ASSERT_EQ(dispatch(), wave);
  EXPECT_EQ(slots->live(key), nullptr);
  EXPECT_EQ(slots->live(slots->key(key.slot)), &slot);
}

TEST_F(WavefrontSlotsTest, RegisterWritesBecomeVisibleAtWriteback) {
  ASSERT_NE(dispatch(), nullptr);
  WavefrontSlot &slot = (*slots)[0];
  const InstructionTiming producer = valu(2, 1);
  const InstructionTiming consumer = valu(3, 2);
  const InstructionTiming independent = valu(5, 4);

  slot.reserve(producer, 1);
  EXPECT_TRUE(slot.has_hazard(consumer));
  EXPECT_FALSE(slot.has_hazard(independent));

  slot.issued(1);
  slot.reserve(independent, 2);
  slot.issued(2);
  slot.written_back(1);
  EXPECT_TRUE(slot.has_hazard(valu(8, 5)));
  EXPECT_FALSE(slot.has_hazard(consumer));
  slot.written_back(1); // Duplicate callbacks cannot release another producer.
  EXPECT_TRUE(slot.has_hazard(valu(8, 5)));
  slot.written_back(2);
  EXPECT_FALSE(slot.has_hazard(valu(8, 5)));
}

TEST_F(WavefrontSlotsTest, YoungerValuWritebackLeavesOlderLoadPending) {
  ASSERT_NE(dispatch(), nullptr);
  WavefrontSlot &slot = (*slots)[0];
  const auto load = classify({kGlobalLoadV4[0], kGlobalLoadV4[1], kGlobalLoadV4[2], 0});
  const auto read_v4 = valu(10, 4);
  const auto read_v8 = valu(11, 8);

  slot.reserve(load, 1);
  slot.issued(1);
  slot.issued_memory(load, load.counters);
  slot.reserve(valu(8, 1), 2);
  slot.issued(2);
  EXPECT_TRUE(slot.has_hazard(read_v4));
  EXPECT_TRUE(slot.has_hazard(read_v8));

  slot.written_back(2);
  EXPECT_FALSE(slot.has_hazard(read_v8));
  EXPECT_TRUE(slot.has_hazard(read_v4));
  EXPECT_EQ(slot.outstanding.vmcnt, 1u);

  slot.memory_returned(1, load.counters);
  EXPECT_FALSE(slot.has_hazard(read_v4));
  EXPECT_EQ(slot.outstanding.vmcnt, 0u);
}

TEST_F(WavefrontSlotsTest, SquashThenCancelDiscardsABufferedReservation) {
  ASSERT_NE(dispatch(), nullptr);
  WavefrontSlot &slot = (*slots)[0];
  slot.buffer.push_back(classify({kGlobalLoadV4[0], kGlobalLoadV4[1], kGlobalLoadV4[2], 0}));
  const InstructionTiming &load = slot.buffer.front();
  const InstructionTiming reader = valu(5, 4);

  // Reserving takes the entry's registers and counter capacity; it stays buffered.
  ASSERT_EQ(slot.next_to_reserve(), &load);
  slot.reserve(load, 1);
  EXPECT_EQ(slot.reserved, 1u);
  EXPECT_EQ(slot.next_to_reserve(), nullptr);
  EXPECT_EQ(slot.memory_tokens, 1u);
  EXPECT_TRUE(slot.has_hazard(reader));

  // The squash rewinds the buffer and frees the registers at once; the
  // instruction may still be on its way to issue, so its capacity stays.
  slot.squash(/*flush=*/false);
  EXPECT_EQ(slot.reserved, 0u);
  EXPECT_EQ(slot.next_to_reserve(), &load);
  EXPECT_FALSE(slot.has_hazard(reader));
  EXPECT_EQ(slot.memory_tokens, 1u);

  // When it reaches issue with a stale epoch, its consumer cancels it.
  slot.cancel(1, load.counters.size);
  EXPECT_EQ(slot.memory_tokens, 0u);
  EXPECT_EQ(slot.next_to_reserve(), &load);

  // The entry is reserved again, as a new instruction.
  slot.reserve(load, 2);
  EXPECT_EQ(slot.next_to_reserve(), nullptr);
  EXPECT_EQ(slot.memory_tokens, 1u);
  EXPECT_TRUE(slot.has_hazard(reader));
}

TEST_F(WavefrontSlotsTest, SquashKeepsIssuedWrites) {
  ASSERT_NE(dispatch(), nullptr);
  WavefrontSlot &slot = (*slots)[0];
  const InstructionTiming consumer = valu(3, 2);

  slot.reserve(valu(2, 1), 2);
  slot.issued(2);
  slot.reserve(valu(3, 0), 3);
  slot.squash(/*flush=*/false);
  EXPECT_EQ(slot.reserved, 0u);
  // The issued write survives the squash; the unissued one is gone.
  EXPECT_TRUE(slot.has_hazard(consumer));
  EXPECT_FALSE(slot.has_hazard(valu(6, 3)));
}

TEST_F(WavefrontSlotsTest, CounterWaitHoldsUntilTheMemoryResponseReturns) {
  ASSERT_NE(dispatch(), nullptr);
  WavefrontSlot &slot = (*slots)[0];
  InstructionTiming load;
  load.writes.expand({RegClass::VGPR, 4, 1});
  load.counters.types[load.counters.size++] = WaitCounterType::LOADCNT;

  slot.reserve(load, 7);
  EXPECT_EQ(slot.memory_tokens, 1u);
  slot.issued(7);
  slot.issued_memory(load, load.counters);
  EXPECT_EQ(slot.outstanding.vmcnt, 1u);

  WaitTarget wait;
  wait.vmcnt = 0;
  slot.waiting = wait;
  EXPECT_TRUE(slot.waiting_on_counters());

  slot.memory_returned(7, load.counters);
  EXPECT_EQ(slot.outstanding.vmcnt, 0u);
  EXPECT_EQ(slot.memory_tokens, 0u);
  EXPECT_FALSE(slot.waiting_on_counters());
  EXPECT_FALSE(slot.waiting.has_value());
  EXPECT_FALSE(slot.has_hazard(valu(5, 4)));
}

/// Issue a FLAT load routed to @p global and/or @p lds, and check that only the
/// counters of the routed domain go outstanding and return.
void expect_flat_charges_only_its_route(WavefrontSlot &slot, const InstructionTiming &flat,
                                        bool global, bool lds) {
  const auto charged = routed_flat_counters(flat, global, lds);
  ASSERT_EQ(charged.size, 1u);

  slot.reserve(flat, 1);
  EXPECT_EQ(slot.memory_tokens, 2u);
  slot.issued(1);
  slot.issued_memory(flat, charged);
  // The unused domain's reservation is released at issue.
  EXPECT_EQ(slot.memory_tokens, 1u);
  EXPECT_EQ(slot.outstanding.vmcnt, global ? 1u : 0u);
  EXPECT_EQ(slot.outstanding.dscnt, lds ? 1u : 0u);

  // A wait on the other domain's counter does not stall behind this load.
  WaitTarget other;
  if (global) {
    other.dscnt = 0;
  } else {
    other.vmcnt = 0;
  }
  slot.waiting = other;
  EXPECT_FALSE(slot.waiting_on_counters());

  WaitTarget own;
  if (global) {
    own.vmcnt = 0;
  } else {
    own.dscnt = 0;
  }
  slot.waiting = own;
  EXPECT_TRUE(slot.waiting_on_counters());

  // The response returns exactly what was charged.
  slot.memory_returned(1, charged);
  EXPECT_EQ(slot.memory_tokens, 0u);
  EXPECT_TRUE(slot.outstanding.empty());
  EXPECT_FALSE(slot.waiting_on_counters());
}

TEST_F(WavefrontSlotsTest, GlobalOnlyFlatChargesOnlyLoadcnt) {
  ASSERT_NE(dispatch(), nullptr);
  const auto flat = classify({kFlatLoadV4[0], kFlatLoadV4[1], kFlatLoadV4[2], 0});
  expect_flat_charges_only_its_route((*slots)[0], flat, /*global=*/true, /*lds=*/false);
}

TEST_F(WavefrontSlotsTest, LdsOnlyFlatChargesOnlyDscnt) {
  ASSERT_NE(dispatch(), nullptr);
  const auto flat = classify({kFlatLoadV4[0], kFlatLoadV4[1], kFlatLoadV4[2], 0});
  expect_flat_charges_only_its_route((*slots)[0], flat, /*global=*/false, /*lds=*/true);
}

TEST_F(WavefrontSlotsTest, ScalarMessageReturnHoldsAKmcntWait) {
  ASSERT_NE(dispatch(), nullptr);
  WavefrontSlot &slot = (*slots)[0];
  const auto message = classify({kSendmsgRtnS4, 0, 0, 0});
  ASSERT_EQ(message.counters.size, 2u);

  slot.reserve(message, 1);
  slot.issued(1);
  slot.issued_memory(message, message.counters);
  EXPECT_EQ(slot.outstanding.kmcnt, 2u);

  // s_wait_kmcnt 0 holds until the returned value arrives.
  WaitTarget wait;
  wait.kmcnt = 0;
  slot.waiting = wait;
  EXPECT_TRUE(slot.waiting_on_counters());
  // The returned value is s4's write.
  InstructionTiming reads_s4;
  reads_s4.hazards.expand({RegClass::SGPR, 4, 1});
  EXPECT_TRUE(slot.has_hazard(reads_s4));

  slot.memory_returned(1, message.counters);
  EXPECT_EQ(slot.outstanding.kmcnt, 0u);
  EXPECT_EQ(slot.memory_tokens, 0u);
  EXPECT_FALSE(slot.waiting_on_counters());
  EXPECT_FALSE(slot.has_hazard(reads_s4));
}

TEST_F(WavefrontSlotsTest, ReleasesTheReservationHandler) {
  slots.reset();
  Wavefront *wave = dispatch();
  ASSERT_NE(wave, nullptr);
  WavefrontSlots fresh(*cu, 0);
  EXPECT_FALSE(fresh[wave->wf_id()].active());
}

} // namespace
