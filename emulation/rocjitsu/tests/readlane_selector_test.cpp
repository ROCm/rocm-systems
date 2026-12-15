// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

namespace {

using namespace rocjitsu;

class ReadlaneSelectorTest : public ::testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  void SetUp() override {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = GetParam();
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = gfx9() ? 102 : 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "readlane", cfg, &mem, &l2));
    decoder = Decoder::create(GetParam());
    wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
    ASSERT_NE(wf, nullptr);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(wf->vgpr_alloc().base, lane, 0xa5000000u + lane);
    }
  }

  void TearDown() override {
    if (wf) {
      wf->halt();
    }
  }

  amdgpu::GpuMemory mem{"readlane_mem"};
  amdgpu::L2Cache l2{"readlane_l2"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  bool gfx9() const {
    const auto arch = GetParam();
    return arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
           arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
  }
};

INSTANTIATE_TEST_SUITE_P(AllArchitectures, ReadlaneSelectorTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                           rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna1,
                                           rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                                           rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5));

TEST_P(ReadlaneSelectorTest, ReadlaneMasksInline64AndLiteralIndices) {
  wf->set_exec(0); // READLANE ignores EXEC, even for inactive source lanes.
  for (uint32_t selector : {192u, 255u}) {
    if (selector == 255 && (gfx9() || GetParam() == rocjitsu::IsaFamily::Cdna5)) {
      continue; // Only RDNA profiles accept a literal lane selector.
    }
    // v_readlane_b32 s4, v0, 64 / literal 95, followed by s_endpgm.
    std::array<uint32_t, 4> words{gfx9() ? 0xd2890004u : 0xd7600004u, 256u | (selector << 9), 95,
                                  0xbfb00000};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->size(), selector == 255 ? 12u : 8u);
    EXPECT_EQ(inst->disassemble(),
              selector == 255 ? "v_readlane_b32 s4, v0, 0x5f" : "v_readlane_b32 s4, v0, 64");
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    EXPECT_EQ(cu->read_sgpr(wf->sgpr_alloc().base + 4),
              0xa5000000u + ((selector == 255 ? 95u : 64u) & (wf->wf_size() - 1)));
  }
  if (GetParam() == rocjitsu::IsaFamily::Rdna2) {
    // An ordinary source VGPR beyond the 16-register allocation reads v0.
    // v_readlane_b32 s4,v40,5
    constexpr std::array<uint32_t, 2> words{0xd7600004, 0x02010b28};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    EXPECT_EQ(cu->read_sgpr(wf->sgpr_alloc().base + 4), 0xa5000005u);
  }
}

class Gfx10ReadlaneTest : public ReadlaneSelectorTest {};
INSTANTIATE_TEST_SUITE_P(Gfx10, Gfx10ReadlaneTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2));

TEST_P(Gfx10ReadlaneTest, LiteralLaneIndexUsesTheWaveWidth) {
  for (uint32_t width : {32u, 64u}) {
    SCOPED_TRACE(width);
    wf->halt();
    wf = cu->dispatch_wf(0, 0, 106, 16, width);
    ASSERT_NE(wf, nullptr);
    for (uint32_t lane = 0; lane < width; ++lane) {
      cu->write_vgpr(wf->vgpr_alloc().base, lane, lane);
    }
    wf->set_exec(0);
    // RADV uses literal 65 in subgroup broadcasts. Literal 97 distinguishes
    // the five-bit wave32 lane index from the six-bit wave64 lane index.
    for (uint32_t literal : {65u, 97u}) {
      const std::array<uint32_t, 3> words{0xd7600004u, 0x0001ff00u, literal};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->size(), 12u);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_sgpr(wf->sgpr_alloc().base + 4), literal % width);
    }
  }
}

class Mi200ReadlaneTest : public ReadlaneSelectorTest {};
INSTANTIATE_TEST_SUITE_P(Gfx90a, Mi200ReadlaneTest, ::testing::Values(rocjitsu::IsaFamily::Cdna2));

TEST_P(Mi200ReadlaneTest, OutOfRangeSourceUsesV0) {
  wf->set_exec(0);
  // v_readlane_b32 s4,v40,5. The wave has 16 architectural VGPRs.
  std::array<uint32_t, 2> words{0xd2890004u, (256u + 40) | (133u << 9)};
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_TRUE(inst);
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  EXPECT_EQ(cu->read_sgpr(wf->sgpr_alloc().base + 4), 0xa5000005u);
}

TEST_P(ReadlaneSelectorTest, ReadlaneWritesBothVccWordsWithEmptyExec) {
  wf->set_exec(0);
  // The lane index comes from s4, rather than its selector encoding.
  cu->write_sgpr(wf->sgpr_alloc().base + 4, 5);
  for (uint32_t dst : {106u, 107u}) {
    SCOPED_TRACE(dst);
    constexpr uint64_t initial = 0x1122334455667788ull;
    wf->set_vcc_raw(initial);
    std::array<uint32_t, 2> words{(gfx9() ? 0xd2890000u : 0xd7600000u) | dst, 256u | (4u << 9)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(
        inst->disassemble(),
        GetParam() == rocjitsu::IsaFamily::Cdna5
            ? (dst == 106 ? "v_readlane_b32 VCC_LO, v0, s4" : "v_readlane_b32 VCC_HI, v0, s4")
            : (dst == 106 ? "v_readlane_b32 vcc_lo, v0, s4" : "v_readlane_b32 vcc_hi, v0, s4"));
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    const uint64_t value = 0xa5000005u;
    EXPECT_EQ(wf->vcc(), dst == 106 ? (initial & 0xffffffff00000000ull) | value
                                    : (initial & 0xffffffffull) | (value << 32));
    EXPECT_EQ(wf->exec(), 0u);
  }
}

TEST_P(ReadlaneSelectorTest, ReadfirstlaneWritesBothVccWords) {
  for (bool e64 : {false, true}) {
    for (uint64_t exec : {uint64_t{0}, uint64_t{1} << 5 | uint64_t{1} << 7}) {
      for (uint32_t dst : {106u, 107u}) {
        SCOPED_TRACE(e64);
        SCOPED_TRACE(exec);
        SCOPED_TRACE(dst);
        constexpr uint64_t initial = 0x1122334455667788ull;
        wf->set_vcc_raw(initial);
        wf->set_exec(exec);
        // VOP1 and VOP3 forms from the architecture encoding tables.
        std::array<uint32_t, 2> words =
            e64 ? std::array<uint32_t, 2>{(gfx9() ? 0xd1420000u : 0xd5820000u) | dst, 256u}
                : std::array<uint32_t, 2>{0x7e000500u | (dst << 17), 0u};
        std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
        ASSERT_NE(inst, nullptr);
        EXPECT_EQ(inst->size(), e64 ? 8u : 4u);
        ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
        const uint64_t value = 0xa5000000u + (exec ? 5u : 0u);
        EXPECT_EQ(wf->vcc(), dst == 106 ? (initial & 0xffffffff00000000ull) | value
                                        : (initial & 0xffffffffull) | (value << 32));
        EXPECT_EQ(wf->exec(), exec);
      }
    }
  }
}

TEST_P(ReadlaneSelectorTest, WritelaneUsesVccSourceAndLaneIndexWithEmptyExec) {
  wf->set_exec(0);
  for (uint32_t src : {106u, 107u}) {
    SCOPED_TRACE(src);
    constexpr uint64_t initial = 0xdeadbeefcafebabeull;
    wf->set_vcc_raw(initial);
    // v_writelane_b32 v0, vcc_lo/hi, 5.
    std::array<uint32_t, 2> words{gfx9() ? 0xd28a0000u : 0xd7610000u, src | (133u << 9)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base, lane),
                lane == 5 ? (src == 106 ? 0xcafebabeu : 0xdeadbeefu) : 0xa5000000u + lane);
    }
    EXPECT_EQ(wf->vcc(), initial);
    // v_writelane_b32 v0, 42, vcc_lo/hi. Each encoding uses one scalar source.
    const uint64_t index = wf->wf_size() + 5u;
    wf->set_vcc_raw(src == 106 ? index : index << 32);
    words[1] = 170u | (src << 9);
    inst.reset(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base, lane), lane == 5 ? 42u : 0xa5000000u + lane);
    }
    EXPECT_EQ(wf->vcc(), src == 106 ? index : index << 32);
    EXPECT_EQ(wf->exec(), 0u);
  }
}

class RdnaWritelaneTest : public ReadlaneSelectorTest {};
INSTANTIATE_TEST_SUITE_P(LiteralLane, RdnaWritelaneTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                           rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4));

TEST_P(RdnaWritelaneTest, MasksLiteralLaneIndexWithEmptyExec) {
  wf->set_exec(0);
  cu->write_sgpr(wf->sgpr_alloc().base + 4, 42);
  // v_writelane_b32 v0, s4, literal 95.
  constexpr std::array<uint32_t, 3> words{0xd7610000u, 4u | (255u << 9), 95u};
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->size(), 12u);
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  const uint32_t selected_lane = words.back() & (wf->wf_size() - 1);
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base, lane),
              lane == selected_lane ? 42u : 0xa5000000u + lane)
        << "lane " << lane;
  }
  EXPECT_EQ(wf->exec(), 0u);
}

TEST_P(ReadlaneSelectorTest, LaneReadsRejectUnqualifiedScalarDestinations) {
  const bool rdna12 =
      GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
  const uint32_t m0 = gfx9() || rdna12 ? 124u : 125u;
  // LLVM assembles EXEC destinations, but their write behavior is not qualified.
  // Keep them explicitly unsupported alongside the architectural M0 exclusion.
  for (uint32_t dst : {m0, 126u, 127u}) {
    SCOPED_TRACE(dst);
    const std::array<uint32_t, 2> readlane{(gfx9() ? 0xd2890000u : 0xd7600000u) | dst,
                                           256u | (133u << 9)};
    const std::array<uint32_t, 2> firstlane_e32{0x7e000500u | (dst << 17), 0u};
    const std::array<uint32_t, 2> firstlane_e64{(gfx9() ? 0xd1420000u : 0xd5820000u) | dst, 256u};
    EXPECT_TRUE(decode_fails(*decoder, readlane.data()));
    EXPECT_TRUE(decode_fails(*decoder, firstlane_e32.data()));
    EXPECT_TRUE(decode_fails(*decoder, firstlane_e64.data()));
  }
}

TEST(CdnaReadlaneTest, RestoresBothVccHalvesFromInactiveSpillLanes) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    amdgpu::GpuMemory mem("readlane_mem");
    amdgpu::L2Cache l2("readlane_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 102;
    cfg.vgprs_per_wf = 128;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "readlane", cfg, &mem, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, 102, 128);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0);
    wf->set_vcc(0xaabbccdd11223344ull);
    cu->write_vgpr(wf->vgpr_alloc().base + 126, 33, 0x76543210u);
    cu->write_vgpr(wf->vgpr_alloc().base + 126, 34, 0xfedcba98u);
    // LLVM's tinygrad cumprod gradient restores VCC from VGPR spill lanes.
    const std::array<std::array<uint32_t, 2>, 2> words{{
        {0xd289006au, 0x0001437eu}, // v_readlane_b32 vcc_lo, v126, 33
        {0xd289006bu, 0x0001457eu}, // v_readlane_b32 vcc_hi, v126, 34
    }};
    for (unsigned i = 0; i < words.size(); ++i) {
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words[i].data()));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->disassemble(),
                i == 0 ? "v_readlane_b32 vcc_lo, v126, 33" : "v_readlane_b32 vcc_hi, v126, 34");
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(wf->vcc(), i == 0 ? 0xaabbccdd76543210ull : 0xfedcba9876543210ull);
      EXPECT_EQ(wf->exec(), 0u);
    }
    wf->halt();
  }
}

TEST(WaveBallotTest, PreservesMaskAndInverseAcrossWaveSizes) {
  using Case = std::pair<IsaFamily, uint32_t>;
  constexpr Case kCases[] = {
      {IsaFamily::Rdna4, 32},
      {IsaFamily::Rdna4, 64},
      {IsaFamily::Cdna5, 32},
  };
  for (const auto &[arch, lanes] : kCases) {
    SCOPED_TRACE(::testing::Message() << static_cast<int>(arch) << " wave" << lanes);
    amdgpu::GpuMemory memory{"ballot_mem"};
    amdgpu::L2Cache l2{"ballot_l2"};
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "ballot", config, &memory, &l2));
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    auto *wave = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf, lanes);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(wave->wf_size(), lanes);
    wave->set_exec(lanes == 64 ? ~uint64_t{0} : uint64_t{0xffffffff});
    const auto base = wave->vgpr_alloc().base;
    const auto predicate = [lanes](uint32_t lane) { return lane % 5 == 2 || lane == lanes - 1; };
    uint64_t expected_mask = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      cu->write_vgpr(base + 3, lane, lane);
      cu->write_vgpr(base + 8, lane, predicate(lane));
      if (predicate(lane)) {
        expected_mask |= uint64_t{1} << lane;
      }
    }

    auto execute = [&](std::array<uint32_t, 3> words) {
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
      ASSERT_NE(instruction, nullptr);
      ASSERT_TRUE(cu->execute_instruction(instruction.get(), *wave).succeeded());
    };
    // Include the last lane so the check observes the top mask bit.
    ASSERT_NO_FATAL_FAILURE(execute({0x7c9a1080})); // v_cmp_ne_u32 vcc, 0, v8
    ASSERT_NO_FATAL_FAILURE(execute({0x7e20026a})); // v_mov_b32 v16, vcc_lo
    if (lanes == 64) {
      ASSERT_NO_FATAL_FAILURE(execute({0x7e22026b})); // v_mov_b32 v17, vcc_hi
      // v_lshrrev_b64 v[18:19], v3, v[16:17]
      ASSERT_NO_FATAL_FAILURE(execute({0xd73d0012, 0x02022103}));
    } else {
      ASSERT_NO_FATAL_FAILURE(execute({0x32242103})); // v_lshrrev_b32 v18, v3, v16
    }
    ASSERT_NO_FATAL_FAILURE(execute({0x36242481})); // v_and_b32 v18, 1, v18

    for (uint32_t lane = 0; lane < lanes; ++lane) {
      SCOPED_TRACE(lane);
      EXPECT_EQ(cu->read_vgpr(base + 16, lane), uint32_t(expected_mask));
      if (lanes == 64) {
        EXPECT_EQ(cu->read_vgpr(base + 17, lane), uint32_t(expected_mask >> 32));
      }
      EXPECT_EQ(cu->read_vgpr(base + 18, lane), uint32_t(predicate(lane)));
    }
    wave->halt();
  }
}

TEST(WaveReductionTest, IntegerResultsMatchHostAcrossWaveSizes) {
  using InstructionWords = std::array<uint32_t, 3>;
  using Case = std::pair<IsaFamily, uint32_t>;
  constexpr Case kCases[] = {
      {IsaFamily::Rdna4, 32}, {IsaFamily::Rdna4, 64}, {IsaFamily::Cdna5, 32}};
  for (const auto &[arch, lanes] : kCases) {
    SCOPED_TRACE(::testing::Message() << static_cast<int>(arch) << " wave" << lanes);
    amdgpu::GpuMemory memory{"reduce_mem"};
    amdgpu::L2Cache cache{"reduce_l2"};
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "reduce", config, &memory, &cache));
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    auto *wave = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf, lanes);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(wave->wf_size(), lanes);
    wave->set_exec(lanes == 64 ? ~uint64_t{0} : uint64_t{0xffffffff});
    const auto base = wave->vgpr_alloc().base;

    const auto execute = [&](const InstructionWords &words) {
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded());
    };

    // DPP prefix sum within each row, then reduce the row tails.
    const auto scan_sum = [&] {
      for (uint32_t distance : {1u, 2u, 4u, 8u}) {
        // v_add_nc_u32_dpp v8, v8, v8 row_shr:distance row_mask:0xf bank_mask:0xf
        ASSERT_NO_FATAL_FAILURE(execute({0x4a1010fa, 0xff011008 | (distance << 8)}));
      }
      ASSERT_NO_FATAL_FAILURE(execute({0xbecb0080})); // s_mov_b32 s75, 0
      for (uint32_t lane = 15; lane < lanes; lane += 16) {
        // v_readlane_b32 s74, v8, lane (inline constant selector)
        ASSERT_NO_FATAL_FAILURE(execute({0xd760004a, 0x02000108 | ((128 + lane) << 9)}));
        ASSERT_NO_FATAL_FAILURE(execute({0x804b4a4b})); // s_add_u32 s75, s75, s74
      }
      ASSERT_NO_FATAL_FAILURE(execute({0x7e10024b})); // v_mov_b32 v8, s75
    };

    // XOR butterfly with native row permutations and a wave64 half swap.
    const auto butterfly = [&](bool wide, std::initializer_list<InstructionWords> combine) {
      for (uint32_t distance = 1; distance < lanes; distance *= 2) {
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          cu->write_vgpr(base + 12, lane, (lane ^ distance) & 15);
        }
        if (distance == 32) {
          ASSERT_NO_FATAL_FAILURE(execute({0x7e14cf08})); // v_permlane64_b32 v10, v8
          if (wide) {
            ASSERT_NO_FATAL_FAILURE(execute({0x7e16cf09})); // v_permlane64_b32 v11, v9
          }
        } else {
          // v_permlane16_var_b32 or v_permlanex16_var_b32, selectors in v12.
          const uint32_t opcode = distance == 16 ? 0xd7100000 : 0xd70f0000;
          ASSERT_NO_FATAL_FAILURE(execute({opcode | 10, 0x02021908}));
          if (wide) {
            ASSERT_NO_FATAL_FAILURE(execute({opcode | 11, 0x02021909}));
          }
        }
        for (const auto &instruction : combine) {
          ASSERT_NO_FATAL_FAILURE(execute(instruction));
        }
      }
    };

    const auto check = [&](const char *name, auto input, auto oracle, bool wide,
                           std::initializer_list<InstructionWords> combine, bool negate = false,
                           bool scan = false) {
      SCOPED_TRACE(name);
      uint64_t expected = input(0);
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        const uint64_t value = input(lane);
        cu->write_vgpr(base + 8, lane, static_cast<uint32_t>(value));
        cu->write_vgpr(base + 9, lane, static_cast<uint32_t>(value >> 32));
        if (lane != 0) {
          expected = oracle(expected, value);
        }
      }
      if (scan) {
        ASSERT_NO_FATAL_FAILURE(scan_sum());
      } else {
        ASSERT_NO_FATAL_FAILURE(butterfly(wide, combine));
      }
      if (negate) {
        if (wide) {
          ASSERT_NO_FATAL_FAILURE(execute({0xd7016a08, 0x02021080})); // v_sub_co_u32
          ASSERT_NO_FATAL_FAILURE(execute({0x42121280}));             // v_sub_co_ci_u32
        } else {
          ASSERT_NO_FATAL_FAILURE(execute({0x4c101080})); // v_sub_nc_u32
        }
      }
      if (negate) {
        expected = 0 - expected;
      }
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        SCOPED_TRACE(lane);
        EXPECT_EQ(cu->read_vgpr(base + 8, lane), static_cast<uint32_t>(expected));
        if (wide) {
          EXPECT_EQ(cu->read_vgpr(base + 9, lane), static_cast<uint32_t>(expected >> 32));
        }
      }
    };

    const auto ascending = [](uint32_t lane) -> uint64_t { return lane + 1; };
    const auto signed32 = [](uint32_t lane) -> uint64_t { return uint32_t(int32_t(lane) - 16); };
    const auto ordered32 = [](uint32_t lane) -> uint64_t { return ((lane * 17) ^ 0x5a) & 0xff; };
    const auto bits32 = [](uint32_t lane) -> uint64_t { return 0xffff0000 | (lane * 37); };
    const auto carry_inputs = [](uint32_t lane) -> uint64_t {
      // Adjacent low words overflow and each lane contributes a distinct high word.
      return (uint64_t{lane + 1} << 32) | (0x90000001u + lane * 1000003u);
    };
    const auto unordered64 = [](uint32_t lane) -> uint64_t {
      return (lane * 0x100000001ull) ^ 0x5a5a5a5a12345678ull;
    };
    const auto ordered64 = [](uint32_t lane) -> uint64_t {
      const int64_t base_value = lane * 1000000003ll + 17;
      return uint64_t(lane % 3 == 0 ? -base_value : base_value - 12000000000ll);
    };
    const auto add = [](uint64_t a, uint64_t b) { return a + b; };
    const auto less32 = [](uint64_t a, uint64_t b) {
      return std::bit_cast<int32_t>(uint32_t(a)) < std::bit_cast<int32_t>(uint32_t(b)) ? a : b;
    };
    const auto greater32 = [](uint64_t a, uint64_t b) {
      return std::bit_cast<int32_t>(uint32_t(a)) > std::bit_cast<int32_t>(uint32_t(b)) ? a : b;
    };
    const auto less64 = [](uint64_t a, uint64_t b) {
      return std::bit_cast<int64_t>(a) < std::bit_cast<int64_t>(b) ? a : b;
    };
    const auto greater64 = [](uint64_t a, uint64_t b) {
      return std::bit_cast<int64_t>(a) > std::bit_cast<int64_t>(b) ? a : b;
    };
    const auto min = [](uint64_t a, uint64_t b) { return std::min(a, b); };
    const auto max = [](uint64_t a, uint64_t b) { return std::max(a, b); };
    const auto bit_and = [](uint64_t a, uint64_t b) { return a & b; };
    const auto bit_or = [](uint64_t a, uint64_t b) { return a | b; };
    const auto bit_xor = [](uint64_t a, uint64_t b) { return a ^ b; };
    // Check the subtract result against zero minus the host sum. The device
    // sequence deliberately uses a separate final VALU negate.
    const auto check_sum_and_sub = [&](const char *sum_name, const char *sub_name, auto input,
                                       bool wide, std::initializer_list<InstructionWords> combine,
                                       bool scan = false) {
      ASSERT_NO_FATAL_FAILURE(check(sum_name, input, add, wide, combine, false, scan));
      ASSERT_NO_FATAL_FAILURE(check(sub_name, input, add, wide, combine, true, scan));
    };
    ASSERT_NO_FATAL_FAILURE(check_sum_and_sub("u32 add butterfly", "u32 sub butterfly", ascending,
                                              false, {{0x4a101508}}));
    ASSERT_NO_FATAL_FAILURE(
        check_sum_and_sub("u32 add DPP", "u32 sub DPP", ascending, false, {}, true));
    ASSERT_NO_FATAL_FAILURE(check("u32 min", ordered32, min, false, {{0x26101508}}));
    ASSERT_NO_FATAL_FAILURE(check("u32 max", ordered32, max, false, {{0x28101508}}));
    ASSERT_NO_FATAL_FAILURE(check("u32 and", bits32, bit_and, false, {{0x36101508}}));
    ASSERT_NO_FATAL_FAILURE(check("u32 or", bits32, bit_or, false, {{0x38101508}}));
    ASSERT_NO_FATAL_FAILURE(check("u32 xor", bits32, bit_xor, false, {{0x3a101508}}));
    ASSERT_NO_FATAL_FAILURE(check("i32 add", signed32, add, false, {{0x4a101508}}));
    ASSERT_NO_FATAL_FAILURE(check("i32 min", signed32, less32, false, {{0x22101508}}));
    ASSERT_NO_FATAL_FAILURE(check("i32 max", signed32, greater32, false, {{0x24101508}}));

    // The high word consumes the carry produced by the low word.
    ASSERT_NO_FATAL_FAILURE(check_sum_and_sub("u64 add", "u64 sub", carry_inputs, true,
                                              {{0xd7006a08, 0x02021508}, {0x40121709}}));
    // The comparison sets VCC and two cndmask instructions select an entire pair.
    ASSERT_NO_FATAL_FAILURE(
        check("u64 min", unordered64, min, true, {{0x7cb2110a}, {0x02101508}, {0x02121709}}));
    ASSERT_NO_FATAL_FAILURE(
        check("u64 max", unordered64, max, true, {{0x7cb8110a}, {0x02101508}, {0x02121709}}));
    ASSERT_NO_FATAL_FAILURE(
        check("i64 min", ordered64, less64, true, {{0x7ca2110a}, {0x02101508}, {0x02121709}}));
    ASSERT_NO_FATAL_FAILURE(
        check("i64 max", ordered64, greater64, true, {{0x7ca8110a}, {0x02101508}, {0x02121709}}));
    ASSERT_NO_FATAL_FAILURE(
        check("u64 and", unordered64, bit_and, true, {{0x36101508}, {0x36121709}}));
    ASSERT_NO_FATAL_FAILURE(
        check("u64 or", unordered64, bit_or, true, {{0x38101508}, {0x38121709}}));
    ASSERT_NO_FATAL_FAILURE(
        check("u64 xor", unordered64, bit_xor, true, {{0x3a101508}, {0x3a121709}}));
    wave->halt();
  }
}

} // namespace
