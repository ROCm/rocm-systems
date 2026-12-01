// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/wavefront.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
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
    if (selector == 255 && GetParam() != rocjitsu::IsaFamily::Rdna3 &&
        GetParam() != rocjitsu::IsaFamily::Rdna3_5 && GetParam() != rocjitsu::IsaFamily::Rdna4) {
      continue; // Literal lane indices are qualified on GFX11 and RDNA4.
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
    // Same instructions as the corpus ballot case. The last lane tests the top mask bit.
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

class Rdna35WritelaneTest : public ReadlaneSelectorTest {};
INSTANTIATE_TEST_SUITE_P(Gfx1151, Rdna35WritelaneTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna3_5));

TEST_P(Rdna35WritelaneTest, MasksLiteralLaneIndexWithEmptyExec) {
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

} // namespace
