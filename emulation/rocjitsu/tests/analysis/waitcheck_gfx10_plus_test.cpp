// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "waitcheck_test_helpers.h"

namespace {
using namespace waitcheck_helpers;

TEST(WaitcheckTest, ReachableGfx1250DecodePreservesFourWordInstruction) {
  std::vector<uint32_t> program(kGfx1250ScaledWmma.begin(), kGfx1250ScaledWmma.end());
  program.push_back(0xbfb00000u); // s_endpgm.
  TestCodeObject code_object(program);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint64_t, 1> entries{0};
  auto blocks =
      BasicBlock::build_reachable(code_object, *decoder, rocjitsu::IsaFamily::Cdna5, entries);
  ASSERT_TRUE(blocks.succeeded());

  ASSERT_FALSE(blocks.value().empty());
  const Instruction &instruction = *blocks.value().front()->instructions().begin();
  ASSERT_EQ(instruction.size(), 4 * sizeof(uint32_t));
  ASSERT_EQ(instruction.num_dst_operands(), 1);
  ASSERT_EQ(instruction.num_src_operands(), 5);
  EXPECT_EQ(instruction.dst_operand(0)->to_register_ref(), (RegisterRef{RegClass::VGPR, 8, 8}));
  EXPECT_EQ(instruction.src_operand(0)->to_register_ref(), (RegisterRef{RegClass::VGPR, 16, 8}));
  EXPECT_EQ(instruction.src_operand(1)->to_register_ref(), (RegisterRef{RegClass::VGPR, 24, 8}));
  EXPECT_EQ(instruction.src_operand(2)->to_register_ref(), (RegisterRef{RegClass::VGPR, 8, 8}));
  ASSERT_NE(instruction.raw_encoding(), nullptr);
  EXPECT_EQ(instruction.raw_encoding()[3], program[3]);
}

TEST(WaitcheckTest, MapsGfx1250AndGfx1251TargetsToCdna5) {
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX1250), rocjitsu::IsaFamily::Cdna5);
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX1251), rocjitsu::IsaFamily::Cdna5);

  const auto image = waitcheck_test::make_gfx_code_object(
      {build_s_endpgm(rocjitsu::IsaFamily::Cdna5).value()}, EF_AMDGPU_MACH_AMDGCN_GFX1251);
  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_EQ(object.target_id(), ROCJITSU_CODE_TARGET_GFX1251);
  EXPECT_EQ(waitcheck_kernels(object).size(), 1u);
}

TEST(WaitcheckTest, MapsGfx1100TargetToRdna3) {
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX1100), rocjitsu::IsaFamily::Rdna3);
}

TEST(WaitcheckTest, MapsGfx1150AndGfx1151TargetsToRdna35) {
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX1150), rocjitsu::IsaFamily::Rdna3_5);
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX1151), rocjitsu::IsaFamily::Rdna3_5);
}

TEST(WaitcheckTest, DecodesRdna4CombinedStoreDsWait) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(73, 0));

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, program.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "s_wait_storecnt_dscnt");
  EXPECT_TRUE(inst->is_waitcnt());
}

TEST(WaitcheckTest, Gfx1250StreamDecodePreservesFourWordInstructionAtEnd) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(16));
  program.insert(program.end(), kGfx1250ScaledWmma.begin(), kGfx1250ScaledWmma.end());

  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  const auto diagnostic =
      std::ranges::find_if(report.diagnostics, [](const WaitcheckDiagnostic &candidate) {
        return candidate.instruction.starts_with("v_wmma_scale16_f32_16x16x128_f8f6f4");
      });
  ASSERT_NE(diagnostic, report.diagnostics.end()) << diagnostic_summary(report);
  EXPECT_EQ(diagnostic->counter, WaitCounterKind::Load);
  EXPECT_EQ(diagnostic->access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic->reg, (RegisterRef{RegClass::VGPR, 16, 1}));
}

TEST(WaitcheckTest, Gfx1100DecodesLegacyAndSopkWaitcnts) {
  std::vector<uint32_t> program;
  append_gfx1100_s_waitcnt_vmcnt_0(program);
  append_gfx1100_s_waitcnt_vscnt_0(program);
  append_gfx1100_s_waitcnt_vmcnt_sopk_0(program);
  append_gfx1100_s_waitcnt_expcnt_sopk_0(program);
  append_gfx1100_s_waitcnt_lgkmcnt_sopk_0(program);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(decoder, nullptr);

  const std::array<std::string_view, 5> expected = {
      "s_waitcnt", "s_waitcnt_vscnt", "s_waitcnt_vmcnt", "s_waitcnt_expcnt", "s_waitcnt_lgkmcnt"};
  size_t word_index = 0;
  for (const std::string_view mnemonic : expected) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, &program[word_index]));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->mnemonic(), mnemonic);
    EXPECT_TRUE(inst->is_waitcnt());
    word_index += static_cast<size_t>(inst->size() / sizeof(uint32_t));
  }
  EXPECT_EQ(word_index, program.size());
}

TEST(WaitcheckTest, Gfx1100ReportsMissingVmcntBeforeGlobalLoadUse) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt vmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Rdna35ReportsMissingVmcntBeforeGlobalLoadUse) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3_5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt vmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Rdna4ComplementaryD16LoadsPreserveIndependentHalves) {
  const std::vector<uint32_t> program{
      0xee08007c, 0x00000004, 0x00000000, // global_load_d16_b16 v4, v[0:1], off
      0xee08c07c, 0x00000004, 0x00000000, // global_load_d16_hi_b16 v4, v[0:1], off
      0xda980000, 0x04000000,             // ds_load_u16_d16 v4, v0
      0xda9c0000, 0x04000000,             // ds_load_u16_d16_hi v4, v0
  };
  for (size_t prefix : {6u, 10u}) {
    const size_t first = prefix == 6 ? 0 : 6;
    auto pair = std::vector<uint32_t>(program.begin() + first, program.begin() + prefix);
    auto report = analyze_waitcnts(pair, rocjitsu::IsaFamily::Rdna4);
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);

    pair.push_back(0x7e100304); // v_mov_b32_e32 v8, v4
    report = analyze_waitcnts(pair, rocjitsu::IsaFamily::Rdna4);
    ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
    EXPECT_EQ(report.diagnostics[1].reg.index, 4u);
  }
}

TEST(WaitcheckTest, Rdna4True16SourcesAndPreservedDestinationsUseSelectedHalves) {
  for (bool high : {false, true}) {
    SCOPED_TRACE(high);
    const uint32_t load = high ? 0xee08c07cu : 0xee08007cu;
    for (bool alias : {false, true}) {
      for (bool source_high : {false, true}) {
        SCOPED_TRACE(alias);
        SCOPED_TRACE(source_high);
        // GLOBAL_LOAD_D16[_HI]_B16 v7 followed by
        // V_CNDMASK_B16 {v5,v7}.h, 0, v7.{l,h}, vcc_lo.
        std::vector<uint32_t> program{
            load, 7u, 0u, 0xd65d4000u | (source_high ? 0x1000u : 0u) | (alias ? 7u : 5u),
            0x01aa0e80u};
        auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
        ASSERT_EQ(report.diagnostics.size(), source_high == high || alias ? 1u : 0u)
            << diagnostic_summary(report);
        if (!report.diagnostics.empty()) {
          const bool read = source_high == high || (alias && !high);
          EXPECT_EQ(report.diagnostics[0].access,
                    read ? WaitcheckAccessKind::Use : WaitcheckAccessKind::Def);
        }
        program.insert(program.begin() + 3, 0xbfc00000u); // S_WAIT_LOADCNT 0
        report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      }
    }
    // V_MOV_B16 v7.l, 1 writes the low half and preserves the high half.
    const std::vector<uint32_t> program{load, 7u, 0u, 0x7e0e3881u};
    auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].access,
              high ? WaitcheckAccessKind::Use : WaitcheckAccessKind::Def);
  }
}

TEST(WaitcheckTest, Rdna4True16FallbackReadsTheSelectedHalf) {
  for (bool high : {false, true}) {
    // Out-of-range v32.h substitutes v0.h, which can hold a pending D16 result.
    const std::vector<uint32_t> program{high ? 0xee08c07cu : 0xee08007cu,
                                        0u,
                                        2u, // global_load_d16[_hi]_b16 v0, v[2:3], off
                                        0xd65d5005u,
                                        0x01aa4080u, // v_cndmask_b16 v5.h, 0, v32.h, vcc_lo
                                        0xbfc00000u,
                                        0xbfb00000u}; // s_wait_loadcnt 0, s_endpgm
    const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                           rocjitsu::IsaFamily::Rdna4, true, 16);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), high ? 1u : 0u) << diagnostic_summary(report);
    if (high) {
      EXPECT_EQ(report.diagnostics.front().reg.index, 0u);
      EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
    }
  }
}

TEST(WaitcheckTest, Gfx1250D16ResultsKeepThePhysicalDestinationBank) {
  for (bool high : {false, true}) {
    SCOPED_TRACE(high);
    std::vector<uint32_t> program;
    append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
    // GLOBAL_LOAD_D16[_HI]_B16 v263, v[2:3], off
    program.insert(program.end(), {high ? 0xee08c07cu : 0xee08007cu, 7u, 2u});
    auto analyze = [&](std::vector<uint32_t> body) {
      body.insert(body.end(), {0xbfc00000u, 0xbfb00000u});
      return analyze_gfx12_with_vgpr_allocation(
          body, EF_AMDGPU_MACH_AMDGCN_GFX1250 | EF_AMDGPU_FEATURE_SRAMECC_OFF_V4,
          rocjitsu::IsaFamily::Cdna5, true, 272);
    };
    // V_MOV_B16 v263.l, 1 preserves v263.h.
    auto overwrite = program;
    overwrite.push_back(0x7e0e3881u);
    auto report = analyze(overwrite);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].reg.index, 263);
    EXPECT_EQ(report.diagnostics[0].access,
              high ? WaitcheckAccessKind::Use : WaitcheckAccessKind::Def);

    // DS_LOAD_U16_D16 v263, v0 writes the low half without reading the high half.
    auto pair = program;
    pair.insert(pair.end(), {0xda980000u, 0x07000000u});
    report = analyze(pair);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), high ? 0u : 1u) << diagnostic_summary(report);
    if (!high) {
      EXPECT_EQ(report.diagnostics[0].reg.index, 263);
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
    }

    append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 1, 0, 0)));
    // V_CNDMASK_B16 v5.h, 0, v263.h, vcc_lo reads only the high half.
    program.insert(program.end(), {0xd65d5005u, 0x01aa0e80u});
    report = analyze(program);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), high ? 1u : 0u) << diagnostic_summary(report);
    if (high) {
      EXPECT_EQ(report.diagnostics[0].reg.index, 263);
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
    }
  }
}

TEST(WaitcheckTest, Rdna4D16AddressAndPackedFormatUseFullVgpr) {
  const std::vector<uint32_t> address{
      0xee08007c, 0x00000004, 0x00000000, // global_load_d16_b16 v4, v[0:1], off
      0xee08c07c, 0x00000004, 0x00000004, // global_load_d16_hi_b16 v4, v[4:5], off
  };
  auto report = analyze_waitcnts(address, rocjitsu::IsaFamily::Rdna4);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().reg.index, 4u);

  const std::vector<uint32_t> packed{
      0xc4024003, 0x00801004, 0x00000000, // buffer_load_d16_format_xy v4, off, s[8:11], s3
      0xc4094003, 0x00801004, 0x00000000, // buffer_store_d16_hi_b16 v4, off, s[8:11], s3
  };
  report = analyze_waitcnts(packed, rocjitsu::IsaFamily::Rdna4);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().reg.index, 4u);
}

TEST(WaitcheckTest, Rdna4D16StoreAddressReadsBothHalvesWhenAliasedWithData) {
  for (bool high_load : {false, true}) {
    for (uint32_t addr : {0u, 3u, 4u}) {
      SCOPED_TRACE(high_load);
      SCOPED_TRACE(addr);
      // Opposite halves of v4, with v4 outside, second or first in the address pair.
      const std::vector<uint32_t> program{
          high_load ? 0xee08c07cu : 0xee08007cu, 0x00000004, 0,    // global_load_d16[_hi]_b16
          high_load ? 0xee06407cu : 0xee09407cu, 0x02000000, addr, // global_store[_d16_hi]_b16
      };
      const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
      ASSERT_EQ(report.diagnostics.size(), addr ? 1u : 0u) << diagnostic_summary(report);
      if (addr) {
        EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
        EXPECT_EQ(report.diagnostics.front().reg.index, 4u);
      }
    }
  }
}

TEST(WaitcheckTest, Rdna35AcceptsPendingD16LoadToOppositeVgprHalf) {
  std::vector<uint32_t> program;
  append_gfx1150_ds_load_u8_d16_hi_v1_v1(program);
  append_gfx1150_ds_load_u8_d16_v1_v5_offset512(program);
  append_gfx1150_s_waitcnt_lgkmcnt_1(program);
  append_gfx1150_global_store_d16_hi_b8_v2_v1(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3_5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Rdna35ReportsPendingD16LoadToSameVgprHalf) {
  std::vector<uint32_t> program;
  append_gfx1150_ds_load_u8_d16_v1_v5_offset512(program);
  append_gfx1150_ds_load_u8_d16_hi_v1_v6(program);
  append_gfx1150_s_waitcnt_lgkmcnt_1(program);
  append_gfx1150_global_store_d16_hi_b8_v2_v1(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3_5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 1, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, LegacyRdnaAcquireNeedsThePendingCoherentResultAndBothInvalidations) {
  enum class Case {
    Load,
    Atomic,
    NoReturn,
    Inbound,
    Empty,
    Clipped,
    NoGlc,
    NoDlc,
    WrongCounter,
    OnlyL0,
    OnlyL1,
    Reversed,
    Gap,
    Companion,
    Partial,
    Missing
  };
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna1, EF_AMDGPU_MACH_AMDGCN_GFX1010},
        std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150}}) {
    const bool gfx10 = arch == rocjitsu::IsaFamily::Rdna1;
    for (Case test :
         {Case::Load, Case::Atomic, Case::NoReturn, Case::Inbound, Case::Empty, Case::Clipped,
          Case::NoGlc, Case::NoDlc, Case::WrongCounter, Case::OnlyL0, Case::OnlyL1, Case::Reversed,
          Case::Gap, Case::Companion, Case::Partial, Case::Missing}) {
      if (!gfx10 && test == Case::NoDlc) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << machine << '/' << static_cast<int>(test));
      std::vector<uint32_t> code{gfx10 ? 0xdc359018u : 0xdc564018u, 0x06020003u};
      // global_load_dwordx2/b64 v[6:7], v3, s[2:3] offset:24 glc [dlc]
      if (test == Case::Atomic) {
        // GLOBAL_ATOMIC_ADD returns a value only with GLC set.
        code = {gfx10 ? 0xdcc98000u : 0xdcd64000u, 0x06020403u};
      } else if (test == Case::NoReturn) {
        code = {gfx10 ? 0xdcc88000u : 0xdcd60000u, 0x00020403u};
      } else if (test == Case::Inbound) {
        code.insert(code.begin(), gfx10 ? 0xbf840002u : 0xbfa10002u); // s_cbranch_scc0 wait
      } else if (test == Case::Empty) {
        code.insert(code.begin(), gfx10 ? 0xbefe0380u : 0xbefe0080u); // s_mov_b32 exec_lo, 0
      } else if (test == Case::Clipped) {
        code[1] = 0x07020003u; // v[7:8] straddles the allocated v0 through v7.
      } else if (test == Case::NoGlc) {
        code[0] &= ~(1u << (gfx10 ? 16 : 14));
      } else if (test == Case::NoDlc) {
        code[0] &= ~(1u << 12);
      } else if (test == Case::Gap) {
        code.push_back(0xbf800000u); // s_nop 0
      }
      if (test == Case::Missing) {
        code.push_back(0x7e000306u); // v_mov_b32_e32 v0, v6 before completion
      } else if (test == Case::WrongCounter) {
        code.push_back(gfx10 ? 0xbf8cc07fu : 0xbf89fc07u); // lgkmcnt(0)
      } else if (test == Case::Companion) {
        code.push_back(gfx10 ? 0xbf8c0070u : 0xbf890007u); // vmcnt(0) lgkmcnt(0)
      } else if (test == Case::Partial) {
        code.push_back(gfx10 ? 0xbf8c3f71u : 0xbf8907f7u); // vmcnt(1)
      } else {
        code.push_back(gfx10 ? 0xbf8c3f70u : 0xbf8903f7u); // vmcnt(0)
      }
      uint32_t l1 = gfx10 ? 0xe1c80000u : 0xe0b00000u; // buffer_gl1_inv
      uint32_t l0 = gfx10 ? 0xe1c40000u : 0xe0ac0000u; // buffer_gl0_inv
      if (test == Case::Reversed) {
        std::swap(l1, l0);
      }
      if (test != Case::OnlyL0) {
        code.insert(code.end(), {l1, 0u});
      }
      if (test != Case::OnlyL1) {
        code.insert(code.end(), {l0, 0u});
      }
      code.push_back(build_s_endpgm(arch).value());
      const auto image =
          waitcheck_test::make_gfx_code_object(code, machine, true, /*allocation_alias=*/false);
      const AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = gfx10 ? analyze_rdna1_waitcnts_for_qualification(object, options)
                                : analyze_waitcnts_for_kernel(object, arch, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), test == Case::Missing ? 1u : 0u)
          << diagnostic_summary(report);
      const bool exact = test == Case::Load || test == Case::Atomic || test == Case::Companion;
      EXPECT_EQ(report.counter_parity_exact, exact ? 1u : 0u);
      const bool unmodeled = test == Case::Companion || (!exact && test != Case::Missing);
      EXPECT_EQ(report.counter_unmodeled_wait_observed, unmodeled ? 1u : 0u);
    }
  }
}

TEST(WaitcheckTest, Gfx1100AcceptsLegacySWaitcntVmcntZeroBeforeGlobalLoadUse) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_s_waitcnt_vmcnt_0(program);
  append_gfx1100_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1100AcceptsSopkSWaitcntVmcntZeroBeforeGlobalLoadUse) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_s_waitcnt_vmcnt_sopk_0(program);
  append_gfx1100_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1100SopkSWaitcntVmcntOneLeavesYoungerLoadPending) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_global_load_b32_v2_v8_s0(program);
  append_gfx1100_s_waitcnt_vmcnt_sopk_1(program);
  append_gfx1100_v_mov_b32_v1_v0(program);
  append_gfx1100_v_mov_b32_v3_v2(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 2u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1100ReportsMissingLgkmcntBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_gfx1100_s_load_b32_s4_s0(program);
  append_gfx1100_s_mov_b32_s8_s4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt lgkmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1100AcceptsSopkSWaitcntLgkmcntZeroBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_gfx1100_s_load_b32_s4_s0(program);
  append_gfx1100_s_waitcnt_lgkmcnt_sopk_0(program);
  append_gfx1100_s_mov_b32_s8_s4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1100Wave32Vop3CarryOutDoesNotDefineAdjacentSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 0));
  append_gfx1100_v_add_co_u32_v0_s1_s4_v0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1100Wave64Vop3CarryOutDefinesBothMaskSgprs) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 0));
  append_gfx1100_v_add_co_u32_v0_s1_s4_v0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 2, 1}));
}

TEST(WaitcheckTest, Gfx1100Wave32Vop3CarryInDoesNotUseAdjacentSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 0));
  append_gfx1100_v_add_co_ci_u32_v2_null_s25_0_s1(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1100Wave64Vop3CarryInUsesBothMaskSgprs) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 0));
  append_gfx1100_v_add_co_ci_u32_v2_null_s25_0_s1(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 2, 1}));
}

TEST(WaitcheckTest, Gfx1100ScratchStoreFollowsTheSavedLowExecWord) {
  const std::vector<uint32_t> code{
      0xbe88007e,            // s_mov_b32 s8, exec_lo
      0x7d945080,            // v_cmpx_eq_u32_e32 0, v40
      0xdc500000, 0x47c0002, // flat_load_b32 v4, v[2:3]
      0xbf8903f7,            // s_waitcnt vmcnt(0)
      0x7e0e0304,            // v_mov_b32_e32 v7, v4
      0x8c7e087e,            // s_or_b32 exec_lo, exec_lo, s8
      0xbe88007e,            // s_mov_b32 s8, exec_lo
      0x8d0ac108,            // s_xor_b32 s10, s8, -1
      0x8c7e0c7e,            // s_or_b32 exec_lo, exec_lo, s12
      0x92087e0a,            // s_or_not1_b32 s8, s10, exec_lo
      0x8c7e0e7e,            // s_or_b32 exec_lo, exec_lo, s14
      0xbe8c2008,            // s_and_saveexec_b32 s12, s8
      0xdc750024, 0x210200,  // scratch_store_b128 off, v[2:5], s33 offset:36
      0xbf89fc07,            // s_waitcnt lgkmcnt(0)
      0xbfb00000,            // s_endpgm
  };
  for (bool replace_mask : {false, true}) {
    auto words = code;
    if (replace_mask) {
      words[10] = 0xbe8800c1; // s_mov_b32 s8, -1
    }
    const auto elf =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
    AmdGpuCodeObject obj(elf.data(), elf.size());
    const auto report = analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Rdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &d) {
                                    return d.counter == WaitCounterKind::Ds &&
                                           d.producer_section_offset == 8 && d.section_offset == 52;
                                  }),
              replace_mask)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1100RestoredIssuingLaneCreditsAYoungerFlatBeforeScratchOverwrite) {
  for (const auto &[restore, wait, missing] :
       std::initializer_list<std::tuple<uint32_t, uint32_t, bool>>{
           {0x8c7e007e, 0xbf890017, false}, // restore EXEC from s0; LGKM1
           {0xbe800080, 0xbf890017, true},  // clobber s0 instead of restoring EXEC
           {0x8c7e007e, 0xbf890027, true},  // LGKM2 leaves the older result outstanding
           {0xbe800080, 0xbf890007, false}, // LGKM0 also clears the result
       }) {
    const std::vector<uint32_t> code{
        0xdc540000, 0x017c0004,             // flat_load_b64 v[1:2], v[4:5]
        0xbf8903f7,                         // VM0 makes zero-EXEC FLAT issue depend on active lanes
        0xbe803000,                         // s_and_not1_saveexec_b32 s0, s0
        0xbfa50001, 0xbf89fc07,             // Skip LGKM0 if the new EXEC is zero
        restore,    0xdc500000, 0x067c0004, // flat_load_b32 v6, v[4:5]
        wait,                               // VM0 plus tested LGKM threshold
        0xbefe00c1,                         // s_mov_b32 exec_lo, -1
        0xdc5d000c, 0x00210000,             // scratch_load_b128 v[0:3], off, s33 offset:12
        0xbf89fc07, 0xbfb00000,
    };
    const auto elf =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
    AmdGpuCodeObject obj(elf.data(), elf.size());
    const auto report = analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Rdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [](const auto &d) {
                                    return d.counter == WaitCounterKind::Ds &&
                                           d.producer_section_offset == 0 && d.section_offset == 44;
                                  }),
              missing)
        << std::hex << restore << " wait=" << wait << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx11MaskedConsumerProvesTheYoungerFlatIssued) {
  enum class Case { Covered, Looser, MaskChange, Bypass, NewProducer };
  for (const auto machine : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = machine == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                               : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto test :
         {Case::Covered, Case::Looser, Case::MaskChange, Case::Bypass, Case::NewProducer}) {
      std::vector<uint32_t> words{
          0xdc540080, 0x067c0000, // flat_load_b64 v[6:7], v[0:1] offset:128
          0xbf8903f7,             // VM0 permits a zero-EXEC younger FLAT to be skipped
          0xbe803000,             // s_and_not1_saveexec_b32 s0, s0
      };
      if (test == Case::Bypass) {
        words.push_back(0xbfa10002); // s_cbranch_scc0 skips the younger FLAT
      }
      words.insert(words.end(), {0xdc500014, 0x037c0004}); // flat_load_b32 v3, v[4:5]
      if (test == Case::NewProducer) {
        words.insert(words.end(), {0xdc540080, 0x067c0000});
      }
      words.push_back(test == Case::Looser ? 0xbf890427 : 0xbf890417);
      if (test == Case::MaskChange) {
        words.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
      }
      const auto consumer = 4 * words.size();
      words.insert(words.end(), {0xdccc4088, 0x067c0500, 0xbfb00000});
      const auto elf = waitcheck_test::make_gfx_code_object(words, machine, true);
      AmdGpuCodeObject obj(elf.data(), elf.size());
      const auto report = analyze_waitcnts_for_kernel(obj, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::Ds &&
                                             d.section_offset == consumer && d.reg.index == 6;
                                    }),
                test != Case::Covered)
          << static_cast<int>(test) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx11MaskedValuRequiresYoungerWideFlatToIssue) {
  enum class Case { Covered, Looser, MaskChange, Unconditional, Unallocated, ScratchOnly };
  for (const auto machine : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = machine == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                               : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto test : {Case::Covered, Case::Looser, Case::MaskChange, Case::Unconditional,
                            Case::Unallocated, Case::ScratchOnly}) {
      std::vector<uint32_t> words{
          0xdc500018, 0x067c0000, // flat_load_b32 v6, v[0:1] offset:24
          0xbf8903f7,             // VM0 permits a zero-EXEC younger FLAT to skip
          0xbe802000,             // s_and_saveexec_b32 s0, s0
          0xdc500000, 0x007c0004, // flat_load_b32 v0, v[4:5]
      };
      if (test != Case::ScratchOnly) {
        // A b64 load needs both destination VGPRs inside the minimum allocation.
        words.insert(words.end(),
                     {0xdc540000, test == Case::Unallocated ? 0x077c0004u : 0x027c0004u});
      }
      words.insert(words.end(),
                   {
                       0xdc510028, 0x01210000, // scratch_load_b32 v1, off, s33 offset:40
                       0xbe904700,             // s_getpc_b64 s[16:17]
                       0x80108010, 0x82118011, // s_add_u32 s16, s16, 0 and s_addc_u32 s17, s17, 0
                       0x8102a821,             // s_add_i32 s2, s33, 40
                       0x7e0a0280,             // v_mov_b32 v5, 0
                       test == Case::Looser ? 0xbf890037u : 0xbf890027u, // VM0 and LGKM3 or LGKM2
                   });
      if (test == Case::MaskChange) {
        words.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
      }
      const auto consumer = 4 * words.size();
      if (test == Case::Unconditional) {
        words.push_back(0x7e000506); // v_readfirstlane_b32 s0, v6 can read with EXEC=0
      } else {
        words.insert(words.end(), {0xca100105, 0x01060002}); // v_dual_mov into v1 and v6
      }
      words.push_back(0xbfb00000);
      const auto elf = waitcheck_test::make_gfx_code_object(words, machine, true);
      AmdGpuCodeObject obj(elf.data(), elf.size());
      const auto report = analyze_waitcnts_for_kernel(obj, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::Ds &&
                                             d.producer_section_offset == 0 &&
                                             d.section_offset == consumer && d.reg.index == 6;
                                    }),
                test != Case::Covered)
          << static_cast<int>(test) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1100ParityCannotUseTheWaitBeingMeasuredToProveScratchSafe) {
  const std::vector<uint32_t> words{
      0xdc540000, 0x017c0004, // flat_load_b64 v[1:2], v[4:5]
      0xbf890007,             // s_waitcnt vmcnt(0) lgkmcnt(0)
      0xdc5d000c, 0x00210000, // scratch_load_b128 v[0:3], off, s33 offset:12
      0xbfb00000,             // s_endpgm
  };
  const auto elf = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
  AmdGpuCodeObject obj(elf.data(), elf.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Rdna3, 0, options);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  // Both writes use the ordered VM load pipe. The LDS half of an unknown
  // FLAT address still needs the LGKM wait for the overwrite.
  EXPECT_EQ(report.counter_parity_exact, 1u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics.front().counter, WaitCounterKind::Load);
}

TEST(WaitcheckTest, Gfx1100FlatPrivateApertureSeparatesResultAndIssueCounter) {
  const auto check = [](std::vector<uint32_t> setup, bool wait_vm, bool expect_ds) {
    // Every path ends in FLAT v2 from v[6:7], optionally VM zero, then reads v2.
    setup.insert(setup.end(), {0xdc500000u, 0x027c0006u});
    if (wait_vm) {
      setup.push_back(0xbf8903f7u);
    }
    setup.insert(setup.end(), {0x7e080302u, 0xbfb00000u});
    const auto image =
        waitcheck_test::make_gfx_code_object(setup, EF_AMDGPU_MACH_AMDGCN_GFX1100, /*wave32=*/true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, unsigned(!wait_vm) + unsigned(expect_ds))
        << diagnostic_summary(report);
    if (!report.diagnostics.empty()) {
      EXPECT_EQ(report.diagnostics.front().counter,
                expect_ds ? WaitCounterKind::Ds : WaitCounterKind::Load);
    }
  };
  constexpr uint32_t private_base = 0xbe8c01edu;    // s_mov_b64 s[12:13], src_private_base
  constexpr uint32_t shared_base = 0xbe8c01ebu;     // s_mov_b64 s[12:13], src_shared_base
  constexpr uint32_t move_high = 0x7e0e020du;       // v_mov_b32_e32 v7, s13
  constexpr uint32_t save_high = 0xbe8f000du;       // s_mov_b32 s15, s13
  constexpr uint32_t save_pair = 0xbe8e010cu;       // s_mov_b64 s[14:15], s[12:13]
  constexpr uint32_t copy_saved_high = 0x7e0e020fu; // v_mov_b32 v7, s15
  constexpr uint32_t clobber = 0xbe8f0008u;         // s_mov_b32 s15, s8
  constexpr uint32_t nop = 0xbf800000u;
  constexpr uint32_t branch_one = 0xbfa00001u;
  constexpr uint32_t branch_if_scc0_two = 0xbfa10002u;
  // The reaching scalar value can span branches and survive EXEC changes.
  for (auto save : {save_high, save_pair}) {
    check({private_base, save, copy_saved_high}, true, false);
    check({shared_base, save, copy_saved_high}, true, true);
    check({private_base, save, clobber, copy_saved_high}, true, true);
    std::vector<uint32_t> long_lived{private_base, save, 0xbe88007eu, 0xbefe0081u, 0xbefe0008u};
    long_lived.insert(long_lived.end(), 80, nop);
    long_lived.push_back(copy_saved_high);
    check(long_lived, true, false);
    check(long_lived, false, false);
  }
  check({private_base, save_high, branch_if_scc0_two, save_pair, branch_one, save_high,
         copy_saved_high},
        true, false);
  check({private_base, save_high, branch_if_scc0_two, shared_base, save_high, copy_saved_high},
        true, true);
  check({private_base, save_high, branch_if_scc0_two, clobber, nop, copy_saved_high}, true, true);
  check({private_base, save_high, branch_one, nop, 0xbe88007eu, 0xbefe0081u, copy_saved_high,
         0xbefe0008u},
        true, true); // Restoring EXEC can expose lanes that missed the vector write.
  check({private_base, move_high}, true, false);
  check({private_base, move_high}, false, false);
  check({shared_base, move_high}, true, true);
  check({private_base, shared_base, move_high}, true, true);
  check({private_base, 0xca100080u, 0x0806000du}, true, false); // MOV in VOPD Y
  check({private_base, 0xca10000du, 0x07080080u}, true, false); // MOV in VOPD X

  // The mask skips the private write for a lane that subsequently executes FLAT.
  check({shared_base, move_high, 0xbefe0080u, private_base, move_high, 0xbefe0081u}, true, true);
  // One incoming branch goes directly to FLAT with the original LDS tag.
  check({shared_base, move_high, 0xbf068009u, 0xbfa20002u, private_base, move_high}, true, true);
}

TEST(WaitcheckTest, Gfx11FlatResultIsWrittenOnlyByItsProvenAperture) {
  constexpr uint32_t private_base = 0xbe8c01ed, shared_base = 0xbe8c01eb;
  constexpr uint32_t vm0 = 0xbf8903f7, ds0 = 0xbf89fc07, both0 = 0xbf890007;
  for (const bool gfx115 : {false, true}) {
    const auto arch = gfx115 ? rocjitsu::IsaFamily::Rdna3_5 : rocjitsu::IsaFamily::Rdna3;
    for (const auto selector : {private_base, shared_base}) {
      const auto counter = selector == private_base ? WaitCounterKind::Load : WaitCounterKind::Ds;
      for (const auto wait : {0u, vm0, ds0, both0}) {
        std::vector<uint32_t> words{selector, 0x7e0e020du, 0xdc500000u, 0x027c0006u};
        if (wait) {
          words.push_back(wait);
        }
        words.insert(words.end(), {0x7e080302u, 0xbfb00000u});
        const auto mach = gfx115 ? EF_AMDGPU_MACH_AMDGCN_GFX1150 : EF_AMDGPU_MACH_AMDGCN_GFX1100;
        const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool unsafe = wait != both0 && wait != (selector == private_base ? vm0 : ds0);
        ASSERT_EQ(report.diagnostics_observed, unsigned(unsafe)) << diagnostic_summary(report);
        if (unsafe) {
          EXPECT_EQ(report.diagnostics.front().counter, counter);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Rdna3IssuedTransReachesAGuardedDrainOrGlobalStore) {
  constexpr uint32_t wait0 = 0xbf880f9f, wait1 = 0xbf881f9f;
  constexpr uint32_t all = 0xbe8400c1, empty = 0xbe840080; // s_mov_b32 s4, -1 or 0
  constexpr uint32_t nop = 0xbf800000;
  for (bool vcc : {false, true}) {
    const auto check = [&](uint32_t mask, uint32_t wait, bool store, bool clear, bool hazard) {
      SCOPED_TRACE(testing::Message()
                   << vcc << '/' << mask << '/' << wait << '/' << store << '/' << clear);
      // Either store the half directly or wait when (EXEC & s4) is nonzero.
      // Reactivation at the join makes a reachable bypass unsafe.
      const std::vector<uint32_t> code{
          0xbefe000c, // s_mov_b32 exec_lo, s12
          0x7e00a900, // v_rcp_f16_e32 v0.l, v0.l
          0xbfa20006, // s_cbranch_scc1 store
          clear ? 0xbefe0080u : nop,
          mask,
          vcc ? 0x8b6a047eu : 0x8b05047eu, // s_and_b32 vcc_lo or s5, exec_lo, s4
          vcc ? 0xbfa30004u : 0xbfa10004u, // s_cbranch_vccz or s_cbranch_scc0 join
          wait,
          0xbfa00002, // s_branch join
          store ? 0xdc660000u : nop,
          store ? 0x007c0001u : nop, // global_store_b16 v[1:2], v0, off
          0xbefe0081,
          0x7e140300,
          0xbfb00000}; // exec_lo = 1; v_mov_b32 v10, v0; s_endpgm
      WaitcheckKernelInfo kernel;
      kernel.code_size = code.size() * sizeof(uint32_t);
      kernel.wavefront_size = 32;
      kernel.min_vgprs = kernel.max_vgprs = 16;
      const auto report =
          analyze_waitcnts_for_kernel(TestCodeObject(code), rocjitsu::IsaFamily::Rdna3, kernel);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
      if (hazard) {
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::VaVdst);
        EXPECT_EQ(report.diagnostics.front().producer_section_offset, 4u);
        EXPECT_EQ(report.diagnostics.front().section_offset, 48u);
      }
    };
    check(all, wait0, true, false, false);
    check(all, wait1, true, false, true);
    check(empty, wait0, true, false, true);
    check(all, wait0, false, false, true);
    check(all, wait0, true, true, true);
  }
}

TEST(WaitcheckTest, Rdna3TransGuardRequiresAnUnconditionalSccUpdate) {
  constexpr uint32_t trans = 0x7e065504; // v_rcp_f32 v3, v4
  for (bool prior : {false, true}) {
    for (uint32_t dst : {5u, 108u}) { // s5 or ttmp0
      SCOPED_TRACE(testing::Message() << prior << '/' << dst);
      const uint32_t guard = 0x8b00c17eu | (dst << 16); // s_and_b32 dst, exec_lo, -1
      // With s6 = 1, the reciprocal issues. A nonprivileged write to
      // ttmp0 leaves SCC false, so the branch can bypass the drain.
      const std::vector<uint32_t> words{
          0xbefe0006,
          0xbf068006, // s_mov_b32 exec_lo, s6; s_cmp_eq_u32 s6, 0
          prior ? guard : trans,
          prior ? trans : guard,
          0xbfa10001,
          0xbf880f9f, // s_cbranch_scc0 +1; s_waitcnt_depctr depctr_va_vdst(0)
          0xbefe0081,
          0x7e140303,
          0xbfb00000}; // exec_lo = 1; v_mov_b32 v10, v3; s_endpgm
      WaitcheckKernelInfo kernel;
      kernel.code_size = words.size() * sizeof(uint32_t);
      kernel.wavefront_size = 32;
      const auto report =
          analyze_waitcnts_for_kernel(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), dst == 108 ? 1u : 0u) << diagnostic_summary(report);
      if (dst == 108) {
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::VaVdst);
        EXPECT_EQ(report.diagnostics.front().producer_section_offset, prior ? 12u : 8u);
      }
    }
  }
}

TEST(WaitcheckTest, Rdna3TransUseNeedsZeroVaVdstWithinBothIssueWindows) {
  constexpr uint32_t log_v3 = 0x7e064f04;      // v_log_f32 v3, v4
  constexpr uint32_t read_v3 = 0x7e140303;     // v_mov_b32 v10, v3
  constexpr uint32_t other_valu = 0x7e14030b;  // v_mov_b32 v10, v11
  constexpr uint32_t other_trans = 0x7e0a5506; // v_rcp_f32 v5, v6
  constexpr uint32_t wait0 = 0xbf880f9f;       // s_waitcnt_depctr depctr_va_vdst(0)
  constexpr uint32_t wait1 = 0xbf881f9f;       // s_waitcnt_depctr depctr_va_vdst(1)
  struct Probe {
    std::vector<uint32_t> words;
    bool missing;
    unsigned exact;
  };
  const Probe probes[] = {
      {{log_v3, read_v3}, true, 0},
      {{log_v3, wait0, read_v3}, false, 1},
      {{log_v3, wait0, other_valu, read_v3}, false, 1},
      {{log_v3, wait0, other_valu, wait1, read_v3}, false, 1},
      {{log_v3, wait0, other_valu, other_valu, other_valu, other_valu, other_valu, other_valu,
        read_v3},
       false,
       0},
      {{log_v3, wait0, 0xbfa00001, other_valu, read_v3}, false, 1}, // direct branch to use
      {{0xbfa10001, log_v3, read_v3}, true, 0}, // one incoming path issues TRANS
      {{log_v3, wait1, read_v3}, true, 0},
      {{log_v3, other_valu, other_valu, other_valu, other_valu, other_valu, read_v3}, true, 0},
      {{log_v3, other_valu, other_valu, other_valu, other_valu, other_valu, other_valu, read_v3},
       false,
       0},
      {{log_v3, other_trans, read_v3}, true, 0},
      {{log_v3, other_trans, other_trans, read_v3}, false, 0},
      {{log_v3, other_valu}, false, 0},
      {{0xbefe0180, log_v3, 0xbefe0181, read_v3}, false, 0}, // Skipped producer.
      {{log_v3, 0xbefe0180, read_v3}, false, 0},             // Skipped consumer.
      {{log_v3, 0xbefe0180, 0xd8500000, 0, 0xbefe0181, read_v3}, false, 0},
      {{log_v3, 0xf8000001, 0, read_v3}, false, 0}, // An issued MRT0 drains VA_VDST.
      {{log_v3, 0xbefe0180, 0xf8000001, 0, 0xbefe0181, read_v3}, true, 0},
      {{log_v3, wait0, 0xbefe0180, 0xf8000001, 0, 0xbefe0181, read_v3}, false, 1},
      {{log_v3, 0xd8500000, 0, read_v3}, false, 0}, // ds_nop drains VA_VDST
      {{0x7e085f04, 0x7e020305}, true, 0},          // v_rcp_f64 v[4:5]; use its second VGPR
      {{log_v3, 0xbf800000, read_v3}, true, 0},     // scalar instructions do not age the hazard
  };
  for (const auto &probe : probes) {
    for (uint32_t wave : {32u, 64u}) {
      std::vector<uint32_t> words = probe.words;
      words.push_back(0xbfb00000); // s_endpgm
      WaitcheckKernelInfo kernel;
      kernel.code_size = words.size() * sizeof(uint32_t);
      kernel.wavefront_size = wave;
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts_for_kernel(TestCodeObject(words),
                                                      rocjitsu::IsaFamily::Rdna3, kernel, options);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), probe.missing ? 1u : 0u) << diagnostic_summary(report);
      EXPECT_EQ(report.counter_parity_exact, probe.exact);
      if (!report.diagnostics.empty()) {
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::VaVdst);
        EXPECT_EQ(report.diagnostics.front().required_count, 0u);
        EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
      }
    }
  }
  for (auto arch : {rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    const std::vector<uint32_t> words{log_v3, read_v3, 0xbfb00000};
    const auto report = analyze_waitcnts(TestCodeObject(words), arch);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna3TransWindowsAdvanceOnlyForGuaranteedIssues) {
  constexpr uint32_t active = 0xbefe0081;   // s_mov_b32 exec_lo, 1
  constexpr uint32_t empty = 0xbefe0080;    // s_mov_b32 exec_lo, 0
  constexpr uint32_t unknown = 0xbefe0004;  // s_mov_b32 exec_lo, s4
  constexpr uint32_t producer = 0x7e065504; // v_rcp_f32 v3, v4
  constexpr uint32_t other = 0x7e14030b;    // v_mov_b32 v10, v11
  constexpr uint32_t trans = 0x7e0a5506;    // v_rcp_f32 v5, v6
  constexpr uint32_t nop = 0x7e000000;      // v_nop issues with empty EXEC
  for (const uint32_t mask : {active, empty, unknown}) {
    for (const uint32_t gap : {other, trans, nop}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(testing::Message() << mask << '/' << gap << '/' << wait);
        std::vector<uint32_t> words{active, producer};
        if (wait) {
          words.push_back(0xbf880f9f); // s_waitcnt_depctr depctr_va_vdst(0)
        }
        words.push_back(mask);
        words.insert(words.end(), gap == trans ? 2u : 6u, gap);
        words.insert(words.end(), {active, 0x7e140303, 0xbfb00000}); // read v3
        WaitcheckKernelInfo kernel;
        kernel.code_size = words.size() * sizeof(uint32_t);
        kernel.wavefront_size = 32;
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts_for_kernel(
            TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool needed = gap != nop && mask != active;
        EXPECT_EQ(report.diagnostics_observed, unsigned(needed && !wait))
            << diagnostic_summary(report);
        EXPECT_EQ(report.counter_parity_exact, unsigned(needed && wait));
      }
    }
  }
}

TEST(WaitcheckTest, Rdna3TransWindowsResumeOnNonemptyExecEdges) {
  constexpr uint32_t producer = 0x7e066d04; // v_cos_f32 v3, v4
  constexpr uint32_t cmpx = 0x7d940c80;     // v_cmpx_eq_u32 0, v6
  constexpr uint32_t execz = 0xbfa50000, execnz = 0xbfa60000;
  constexpr uint32_t end = 0xbfb00000;
  const auto check = [&](std::vector<uint32_t> guard, unsigned gap, bool needed) {
    std::vector<uint32_t> words{producer, cmpx};
    words.insert(words.end(), guard.begin(), guard.end());
    words.insert(words.end(), gap, 0x7e14030b); // v_mov_b32 v10, v11
    words.insert(words.end(), {0xbefe0081,      // s_mov_b32 exec_lo, 1
                               0x10120b03,      // v_mul_f32 v9, v3, v5
                               end});
    WaitcheckKernelInfo kernel;
    kernel.code_size = words.size() * sizeof(uint32_t);
    kernel.wavefront_size = 32;
    const auto report =
        analyze_waitcnts_for_kernel(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, unsigned(needed)) << diagnostic_summary(report);
  };
  // CMPX issues with the producer's mask. The next five must also issue.
  check({execz + 7}, 5, false);
  check({execnz + 1, end}, 5, false);
  check({execz + 6}, 4, true);
  check({execnz + 7}, 5, true);            // Only the empty edge reaches the moves.
  check({execz + 8, 0xbefe0080}, 5, true); // Clear EXEC after the guard.
  check({0xbfa40001, execz + 7}, 5, true); // VCCNZ can bypass the guard.
}

TEST(WaitcheckTest, Rdna3TransWindowsResumeAfterExecPartitionMerge) {
  constexpr uint32_t producer = 0x7e065504; // v_rcp_f32 v3, v4
  constexpr uint32_t split = 0xbe812002;    // s_and_saveexec_b32 s1, s2
  constexpr uint32_t toggle = 0x8d7e017e;   // s_xor_b32 exec_lo, exec_lo, s1
  constexpr uint32_t restore = 0x8c7e7e01;  // s_or_b32 exec_lo, s1, exec_lo
  constexpr uint32_t branch = 0xbfa50001;   // s_cbranch_execz +1
  constexpr uint32_t zero = 0xbf880f9f;     // s_waitcnt_depctr depctr_va_vdst(0)
  constexpr uint32_t clear = 0xbe810080;    // s_mov_b32 s1, 0
  constexpr uint32_t save = 0xbe81007e;     // s_mov_b32 s1, exec_lo
  constexpr uint32_t compare = 0x7d881002;  // v_cmpx_gt_i32_e32 s2, v8
  const auto check = [&](std::vector<uint32_t> words, unsigned gap, bool needed,
                         bool early_save = false) {
    words.insert(words.begin(), {0xbefe0006, producer}); // Unknown producer EXEC.
    if (early_save) {
      words.insert(words.begin() + 1, save);
    }
    words.push_back(restore);
    words.insert(words.end(), gap, 0x7e14030b);                      // v_mov_b32 v10, v11
    words.insert(words.end(), {0xbefe0081, 0x7e140303, 0xbfb00000}); // Activate lane 0, read v3.
    WaitcheckKernelInfo kernel;
    kernel.code_size = words.size() * sizeof(uint32_t);
    kernel.wavefront_size = 32;
    const auto report =
        analyze_waitcnts_for_kernel(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, unsigned(needed)) << diagnostic_summary(report);
  };
  for (auto mask : {split, toggle}) {
    SCOPED_TRACE(mask);
    check({mask, branch, zero}, 6, false);
    check({mask, branch, zero}, 5, true);
    check({mask, clear}, 6, true);
    check({mask, 0xbfa40001, clear}, 6, true); // s_cbranch_vccnz skips the clobber on one arm.
  }
  // CMPX issues under the producer's active mask and takes one slot.
  check({save, compare, branch, zero}, 5, false);
  check({compare, branch, zero}, 5, false, true);
  check({save, compare, branch, zero}, 4, true);
  check({0xbe81007f, compare}, 5, true); // EXEC_HI cannot supply a wave32 lane.
  check({save, 0xbfa40001, clear, compare}, 5, true);
  check({save, compare, 0xbfa40001, clear}, 5, true);
  // With s1 == 0 an intervening EXEC write can lose the last lane.
  check({toggle, 0xbefe0080}, 6, true);
}

TEST(WaitcheckTest, Rdna3TransExecCopyChecksOutstandingScalarDestinations) {
  for (bool overlaps : {false, true}) {
    SCOPED_TRACE(overlaps);
    const uint32_t load = overlaps ? 0xf4040007 : 0xf4040107; // s_load_b64 s[0:1] or s[4:5]
    std::vector<uint32_t> words{0xbefe0006,                   // s_mov_b32 exec_lo, s6
                                load,       0xf8000000,       // s[14:15], 0
                                0xbe81007e,                   // s_mov_b32 s1, exec_lo
                                0x7e065504,                   // v_rcp_f32 v3, v4
                                0x7d881002,                   // v_cmpx_gt_i32_e32 s2, v8
                                0x8c7e7e01};                  // s_or_b32 exec_lo, s1, exec_lo
    words.insert(words.end(), 5, 0x7e14030b);                 // v_mov_b32 v10, v11
    words.insert(words.end(), {0xbefe0081, 0x7e140303, 0xbfb00000}); // Reactivate, read v3.
    WaitcheckKernelInfo kernel;
    kernel.code_size = words.size() * sizeof(uint32_t);
    kernel.wavefront_size = 32;
    const auto report =
        analyze_waitcnts_for_kernel(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto trans = std::ranges::count_if(report.diagnostics, [](const auto &diagnostic) {
      return diagnostic.counter == WaitCounterKind::VaVdst;
    });
    EXPECT_EQ(trans, unsigned(overlaps)) << diagnostic_summary(report);
    EXPECT_EQ(report.passed(), !overlaps) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna3MisalignedScalarResultsMayClobberSavedExec) {
  // Each encoded tuple misses s0, but its aligned destination includes s0.
  for (const auto &write : {std::vector<uint32_t>{0xf40800c7, 0xf8000000}, // s_load_b128 s[3:6]
                            std::vector<uint32_t>{0xf4040047, 0xf8000000}, // s_load_b64 s[1:2]
                            std::vector<uint32_t>{0xbe814d01}}) { // s_sendmsg_rtn_b64 s[1:2]
    for (bool early : {false, true}) {
      SCOPED_TRACE(testing::Message() << write.front() << " early=" << early);
      std::vector<uint32_t> words{0xbefe0009}; // s_mov_b32 exec_lo, s9
      if (early) {
        words.insert(words.end(), write.begin(), write.end());
      }
      words.insert(words.end(), {0xbe80007e,   // s_mov_b32 s0, exec_lo
                                 0x7e065504,   // v_rcp_f32 v3, v4
                                 0x7d881008}); // v_cmpx_gt_i32_e32 s8, v8
      if (!early) {
        words.insert(words.end(), write.begin(), write.end());
        words.push_back(0xbf89fc07); // LGKMCNT(0) cannot recover the saved value.
      }
      words.push_back(0x8c7e7e00);              // s_or_b32 exec_lo, s0, exec_lo
      words.insert(words.end(), 5, 0x7e14030b); // v_mov_b32 v10, v11
      words.insert(words.end(), {0xbefe0081, 0x7e140303, 0xbfb00000}); // Reactivate, read v3.
      WaitcheckKernelInfo kernel;
      kernel.code_size = words.size() * sizeof(uint32_t);
      kernel.wavefront_size = 32;
      const auto report =
          analyze_waitcnts_for_kernel(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.reg.index == 3;
      })) << diagnostic_summary(report);
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [](const auto &d) {
                                      return d.counter == WaitCounterKind::Ds && d.reg.index == 0;
                                    }),
                early)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Rdna3TransSurvivesAnExportThatMaySkip) {
  constexpr uint32_t active = 0xbefe0081, empty = 0xbefe0080, unknown = 0xbefe0004;
  constexpr uint32_t mrt = 0xf8000001, pos0 = 0xf80000c1, done = 0xf8000801;
  for (uint32_t mask : {active, empty, unknown}) {
    for (uint32_t output : {mrt, pos0, done}) {
      const std::vector<uint32_t> words{
          active,     0x7e065504,    // v_rcp_f32 v3, v4
          mask,       output,     0, // Set EXEC_LO and export v0.
          0xbf89fff0,                // s_waitcnt expcnt(0) permits writing EXEC.
          active,     0x7e140303,    // v_mov_b32 v10, v3
          0xbfb00000,                // s_endpgm
      };
      WaitcheckKernelInfo kernel;
      kernel.code_size = words.size() * sizeof(uint32_t);
      kernel.wavefront_size = 32;
      const auto report =
          analyze_waitcnts_for_kernel(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool missing = output == mrt && mask != active;
      ASSERT_EQ(report.diagnostics.size(), unsigned(missing)) << diagnostic_summary(report);
      if (missing) {
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::VaVdst);
      }
    }
  }
}

TEST(WaitcheckTest, Rdna3TransSurvivesAFlatThatMaySkip) {
  constexpr uint32_t active = 0xbefe0181, empty = 0xbefe0180, unknown = 0xbefe0104;
  for (uint32_t wave : {32u, 64u}) {
    for (uint32_t mask : {active, empty, unknown}) {
      for (uint32_t dst : {8u, 32u}) {
        for (bool wait : {false, true}) {
          SCOPED_TRACE(testing::Message() << wave << '/' << mask << '/' << dst << '/' << wait);
          std::vector<uint32_t> words{active, 0x7e065504}; // v_rcp_f32 v3, v4
          if (wait) {
            words.push_back(0xbf880f9f); // depctr_va_vdst(0)
          }
          words.insert(words.end(), {mask, 0xdc500000, 0x007c0000 | (dst << 24), // flat_load_b32
                                     active, 0x7e140303, 0xbfb00000}); // v_mov_b32 v10, v3
          WaitcheckKernelInfo kernel;
          kernel.code_size = words.size() * sizeof(uint32_t);
          kernel.wavefront_size = wave;
          kernel.min_vgprs = kernel.max_vgprs = kernel.max_memory_vgprs = 32;
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts_for_kernel(
              TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, kernel, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          const bool needed = mask != active || dst == 32;
          EXPECT_EQ(report.diagnostics_observed, unsigned(needed && !wait))
              << diagnostic_summary(report);
          EXPECT_EQ(report.counter_parity_exact, unsigned(needed && wait));
        }
      }
    }
  }
}

TEST(WaitcheckTest, Rdna3TransUseChecksEveryReachableProducerAndOperand) {
  constexpr uint32_t cmp = 0xbf068004; // s_cmp_eq_u32 s4, 0
  for (bool same_reg : {false, true}) {
    for (bool wait : {false, true}) {
      // The repeated predicate excludes the first producer from the use.
      std::vector<uint32_t> words{
          cmp,
          0xbfa20002,                           // s_cbranch_scc1 B
          same_reg ? 0x7e065504u : 0x7e025504u, // v_rcp_f32 v3 (or v1), v4
          0xbfa00001,                           // s_branch join
          same_reg ? 0x7e065505u : 0x7e045505u, // B: v_rcp_f32 v3 (or v2), v5
      };
      if (wait) {
        words.push_back(0xbf880f9f); // s_waitcnt_depctr depctr_va_vdst(0)
      }
      words.insert(
          words.end(),
          {
              cmp, 0xbfa10001,                      // s_cbranch_scc0 end
              same_reg ? 0x7e0c0303u : 0x060c0501u, // v_mov_b32 v6, v3 or v_add_f32 v6, v1, v2
              0xbfb00000,                           // s_endpgm
          });
      WaitcheckKernelInfo kernel;
      kernel.code_size = words.size() * sizeof(uint32_t);
      kernel.wavefront_size = 32;
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts_for_kernel(TestCodeObject(words),
                                                      rocjitsu::IsaFamily::Rdna3, kernel, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), unsigned(!wait)) << diagnostic_summary(report);
      EXPECT_EQ(report.counter_parity_exact, unsigned(wait));
      if (!wait) {
        EXPECT_EQ(report.diagnostics.front().producer_section_offset, 16u);
        EXPECT_EQ(report.diagnostics.front().reg.index, same_reg ? 3u : 2u);
      }
    }
  }
}

TEST(WaitcheckTest, Rdna3TransWaitUsesPhysicalM0AndTrue16Sources) {
  constexpr uint32_t trans = 0x7e064f04;    // v_log_f32 v3, v4
  constexpr uint32_t wait = 0xbf880f9f;     // s_waitcnt_depctr depctr_va_vdst(0)
  constexpr uint32_t other = 0x7e14030b;    // v_mov_b32 v10, v11
  constexpr uint32_t use = 0x7e140303;      // v_mov_b32 v10, v3
  constexpr uint32_t m0_one = 0xbefd0081;   // s_mov_b32 m0, 1
  constexpr uint32_t lds_zero = 0xce100008; // lds_direct_load v8 wait_vdst:0
  struct Probe {
    std::vector<uint32_t> words;
    unsigned missing;
    unsigned exact;
    std::vector<uint64_t> unmodeled;
  };
  const Probe probes[] = {
      {{trans, wait, other, lds_zero, use}, 0, 0, {4, 12}},
      {{trans, other, lds_zero, use}, 0, 1, {}},
      {{trans, other, use}, 1, 0, {}},
      {{m0_one, trans, wait, other, 0x7e148703}, 0, 0, {8}}, // MOVRELS base v3 reads v4
      {{m0_one, trans, wait, other, 0x7e148702}, 0, 1, {}},  // MOVRELS base v2 reads v3
      {{m0_one, trans, other, 0x7e148703}, 0, 0, {}},
      {{m0_one, trans, other, 0x7e148702}, 1, 0, {}},
      {{0x7e06a904, 0x7f06a905}, 0, 0, {}},             // rcp v3.lo; rcp v3.hi reads only v5.lo
      {{0x7e06a904, 0x7e06a905}, 0, 0, {}},             // rcp v3.lo; rcp v3.lo reads only v5.lo
      {{0x7e065504, 0x7e0638ff, 0x7fc0}, 0, 0, {}},     // mov literal into previous RCP's VDST
      {{0x7e065504, 0xd7390003, 0x02020a82}, 0, 0, {}}, // shift reads v5.lo, writes v3.lo
      {{0x7e06a904, 0x6c060b04}, 1, 0, {}},             // fmac reads its tied v3.lo accumulator
      {{0x7e06a904, 0x6d060b04}, 0, 0, {}},             // fmac reads the opposite v3.hi accumulator
      {{0x7e065504, 0x7e0638fa, 0x3f00e404}, 1, 0, {}}, // masked DPP may read original v3
      {{0x7f06a904, 0xd5364003, 0x02020b04}, 1, 0, {}}, // e64 high FMAC reads high VDST
      {{0x7e06a904, 0xd5364003, 0x02020b04}, 0, 0, {}}, // e64 high FMAC ignores low VDST
      {{0x7f06a904, wait, other, 0xd5364003, 0x02020b04}, 0, 1, {}},
      {{0x7e06a904, wait, other, 0xd5364003, 0x02020b04}, 0, 0, {4}},
      {{0x7e065504, wait, other, 0x7e0638ff, 0x7fc0}, 0, 0, {4}},
      {{0x7e06a904, wait, other, 0x6c060b04}, 0, 1, {}},
      {{0x7e00b100, 0x6b010180}, 0, 0, {}}, // exp v0.lo; mul v0.hi, v0.hi, v0.hi
      {{0x7e06af04, 0x6b150703}, 1, 0, {}}, // log v3.lo; mul reads both v3 halves
      {{0x7f06af04, 0x7f143983}, 1, 0, {}}, // log v3.hi; mov reads v3.hi
      {{0x7f06af04, 0x7e140303}, 1, 0, {}}, // a full dword read includes both halves
      {{0xd5d74003, 0x02010104, wait, other, 0x7e143903}, 0, 0, {8}}, // e64 log v3.hi; use v3.lo
      {{0xd5d74003, 0x02010104, wait, other, 0x7f143983}, 0, 1, {}},  // e64 log v3.hi; use v3.hi
  };
  for (const auto &probe : probes) {
    auto words = probe.words;
    words.push_back(0xbfb00000); // s_endpgm
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report =
        analyze_waitcnts(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3, options);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), probe.missing) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_exact, probe.exact);
    std::vector<uint64_t> unmodeled;
    for (const auto &row : report.counter_underaccounting_diagnostics) {
      if (row.counter == WaitCounterKind::VaVdst && !row.has_required_dependency) {
        unmodeled.push_back(row.wait_section_offset);
      }
    }
    EXPECT_EQ(unmodeled, probe.unmodeled);
  }
}

TEST(WaitcheckTest, Gfx1100CounterParityMatchesSopkVmcnt) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_global_load_b32_v2_v8_s0(program);
  append_gfx1100_s_waitcnt_vmcnt_sopk_1(program);
  append_gfx1100_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1100CounterParityLooksPastAdjacentDepctrWait) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  append_gfx1100_s_waitcnt_vmcnt_0(program);
  program.push_back(0xBF880000u); // s_waitcnt_depctr 0.
  append_gfx1100_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 3u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 2u);
  EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
}

TEST(WaitcheckTest, Gfx1100CounterParityNormalizesWaitIdle) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  program.push_back(0xBF8A0000u); // s_wait_idle.
  append_gfx1100_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 6u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 5u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 5u);
  EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
}

TEST(WaitcheckTest, Gfx1100CounterParityDecodesVscnt) {
  std::vector<uint32_t> program;
  append_gfx1100_s_waitcnt_vscnt_0(program);
  append_gfx1100_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_EQ(diag.counter, WaitCounterKind::Store);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 63u);
  EXPECT_FALSE(diag.has_required_dependency);
}

TEST(WaitcheckTest, Gfx1100CounterParityCatalogsConservativePairedD16Wait) {
  // Final ISA from PyTorch 2.9.1 code object 139, entry 0, .text+0x4dc.
  // The first wait already completes the low half read by V_AND_B16.
  std::vector<uint32_t> program{
      0xDA880000u, 0x0000000Eu, // ds_load_u8_d16 v0, v14.
      0xBF89FC07u,              // s_waitcnt lgkmcnt(0).
      0xDA8C0002u, 0x0000000Eu, // ds_load_u8_d16_hi v0, v14 offset:2.
      0xDA880000u, 0x0100000Fu, // ds_load_u8_d16 v1, v15.
      0xBF89FC07u,              // s_waitcnt lgkmcnt(0).
      0xDA8C0002u, 0x0100000Fu, // ds_load_u8_d16_hi v1, v15 offset:2.
      0xD7620012u, 0x02020081u, // v_and_b16 v18.l, 1, v0.l.
      0xBF810000u,              // s_endpgm.
  };

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna3, options);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 2u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 2u);

  // Select v0.h instead. Only the second wait can protect this source.
  program[10] |= 0x1000u;
  TestCodeObject high_source(program);
  report = analyze_waitcnts(high_source, rocjitsu::IsaFamily::Rdna3, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 2u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 1u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 2u);
  const auto diag_it =
      std::ranges::find_if(report.counter_underaccounting_diagnostics,
                           [](const WaitcheckCounterUnderaccountingDiagnostic &diag) {
                             return diag.has_required_dependency;
                           });
  ASSERT_NE(diag_it, report.counter_underaccounting_diagnostics.end());
  const auto &diag = *diag_it;
  EXPECT_EQ(diag.counter, WaitCounterKind::Ds);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 1u);
  EXPECT_EQ(diag.producer_instruction, "ds_load_u8_d16_hi v0, v14 offset:2");
  EXPECT_EQ(diag.consumer_instruction, "v_and_b16 v18.l, 1, v0.h op_sel:[0,1,0]");
}

TEST(WaitcheckTest, Gfx1250CounterParityMatchesSplitLoadcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(2));
  append_inst(program, sopp(64, 1)); // s_wait_loadcnt 1.
  append_inst(program, v_mov_b32(1, 0));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityNormalizesCombinedLoadAndDsWait) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, global_load_b32(2));
  append_inst(program, ds_load_b32(4, 12));
  append_inst(program, sopp(72, 0x0101)); // s_wait_loadcnt_dscnt 1, 1.
  append_inst(program, v_mov_b32(1, 0));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 2u);
  EXPECT_EQ(report.counter_parity_exact, 2u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx11CalleeLgkmWaitUsesTheGuardedFlatIssuePath) {
  for (const uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (const bool drained : {false, true}) {
      for (const unsigned count : {0u, 1u, 2u}) {
        SCOPED_TRACE(testing::Message() << "arch " << arch << " alternate drain " << drained
                                        << " helper LGKM " << count);
        // The v8 result can reach the helper after either a younger FLAT or
        // an alternate branch. A drain on the alternate branch means that
        // every live result has a younger request despite the joined age.
        const std::vector<uint32_t> words{
            0xbefe0000, // s_mov_b32 exec_lo, s0
            0xbfa50009, // s_cbranch_execz call_helper
            0xdc500000,
            0x087c0000,                          // flat_load_b32 v8, v[0:1]
            0xbf068003,                          // s_cmp_eq_u32 s3, 0
            0xbfa20002,                          // s_cbranch_scc1 extra
            drained ? 0xbf890007u : 0xbf800000u, // s_waitcnt vmcnt(0) lgkmcnt(0), or s_nop 0
            0xbfa00003,                          // s_branch call_helper
            0xbfa50002,                          // extra: s_cbranch_execz call_helper
            0xdc500000,
            0x097c0000, // flat_load_b32 v9, v[0:1]
            0xbe904700, // call_helper: s_getpc_b64 s[16:17]
            0x8010ff10,
            0x00000014,                 // s_add_u32 s16, s16, helper - (call_helper + 4)
            0x82118011,                 // s_addc_u32 s17, s17, 0
            0xbe9e4910,                 // s_swappc_b64 s[30:31], s[16:17]
            0xbfb00000,                 // s_endpgm
            0xbf890000u | (count << 4), // helper: s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(count)
            0xbefe00c1,                 // s_mov_b32 exec_lo, -1
            0x7e060308,                 // v_mov_b32 v3, v8
            0xbe80481e};                // s_setpc_b64 s[30:31]
        const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool unsafe = count > (drained ? 1u : 0u);
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [](const auto &d) {
                                        return d.section_offset == 0x4c &&
                                               d.producer_section_offset == 8 &&
                                               d.counter == WaitCounterKind::Ds;
                                      }),
                  unsafe)
            << diagnostic_summary(report);
        if (count != 0) {
          continue;
        }
        const auto &fields = report.counter_underaccounting_diagnostics;
        const auto found = std::ranges::find_if(fields, [](const auto &d) {
          return d.wait_section_offset == 0x44 && d.counter == WaitCounterKind::Ds;
        });
        if (drained) {
          ASSERT_NE(found, fields.end());
          EXPECT_FALSE(found->has_required_dependency);
          EXPECT_NE(found->message.find("function-boundary policy"), std::string::npos);
        } else {
          EXPECT_EQ(found, fields.end());
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11CalleeLgkmFindsOtherGuardedFlatResults) {
  // With a nonempty EXEC both loads issue. Only v8 has a younger LGKM event.
  // The zero wait is necessary if v9 is used before another full drain.
  enum class Uses {
    Older,
    Younger,
    Both,
    BothAfterExec,
    PartialBetween,
    FullBetween,
    MaskedAfterPartial,
    OnlyEmptyPath,
    DisjointLanes,
    OverlappingLanes,
    Complement,
    ClobberedComplement,
    RestoredAfterPartial,
    PartialFirst,
    OlderAfterPartial
  };
  for (const uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (auto uses :
         {Uses::Older, Uses::Younger, Uses::Both, Uses::BothAfterExec, Uses::PartialBetween,
          Uses::FullBetween, Uses::MaskedAfterPartial, Uses::OnlyEmptyPath, Uses::DisjointLanes,
          Uses::OverlappingLanes, Uses::Complement, Uses::ClobberedComplement,
          Uses::RestoredAfterPartial, Uses::PartialFirst, Uses::OlderAfterPartial}) {
      for (const unsigned count : {0u, 1u}) {
        SCOPED_TRACE(testing::Message() << "arch " << arch << " uses " << static_cast<int>(uses)
                                        << " count " << count);
        std::vector<uint32_t> words{
            0xbefe0000,
            0xbfa50005, // s_mov_b32 exec_lo, s0; s_cbranch_execz call_helper
            0xdc500000,
            0x087c0000, // flat_load_b32 v8, v[0:1]
            0xbfa50002, // s_cbranch_execz call_helper
            0xdc500000,
            0x097c0000, // flat_load_b32 v9, v[0:1]
            0xbe904700, // call_helper: s_getpc_b64 s[16:17]
            0x8010ff10,
            0x14, // s_add_u32 s16, s16, helper - (call_helper + 4)
            0x82118011,
            0xbe9e4910,                  // s_addc_u32 s17, s17, 0; s_swappc_b64 s[30:31], s[16:17]
            0xbfb00000,                  // s_endpgm
            0xbf890000u | (count << 4)}; // helper: s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(count)
        const bool literal_mask = uses == Uses::DisjointLanes || uses == Uses::OverlappingLanes;
        if (literal_mask) {
          words[0] = 0xbefe0081; // s_mov_b32 exec_lo, 1
        }
        if (uses == Uses::BothAfterExec) {
          words.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
        }
        if (uses == Uses::Both || uses == Uses::BothAfterExec) {
          words.push_back(0x4a061308); // v_add_nc_u32_e32 v3, v8, v9
        } else {
          if (uses != Uses::Younger) {
            const bool independent = uses == Uses::PartialFirst || uses == Uses::OlderAfterPartial;
            words.push_back(independent ? 0x7e060301 : 0x7e060308); // v_mov v3,v1/v8
          }
          if (uses == Uses::MaskedAfterPartial || uses == Uses::RestoredAfterPartial) {
            words.push_back(0xbefe0080); // s_mov_b32 exec_lo, 0
          }
          if (literal_mask) {
            words.push_back(uses == Uses::DisjointLanes ? 0xbefe0082 : 0xbefe0083);
          }
          if (uses == Uses::ClobberedComplement) {
            words.push_back(0xbe800001); // s_mov_b32 s0, s1
          }
          if (uses == Uses::Complement || uses == Uses::ClobberedComplement) {
            words.push_back(0xbefe1e00); // s_not_b32 exec_lo, s0
          }
          if (uses == Uses::OnlyEmptyPath) {
            words.push_back(0xbfa60002); // s_cbranch_execnz return
          }
          if (uses == Uses::PartialBetween || uses == Uses::PartialFirst ||
              uses == Uses::MaskedAfterPartial || uses == Uses::OnlyEmptyPath ||
              uses == Uses::RestoredAfterPartial || literal_mask || uses == Uses::Complement ||
              uses == Uses::ClobberedComplement) {
            words.push_back(0xbf89fc17); // s_waitcnt lgkmcnt(1)
          }
          if (uses == Uses::RestoredAfterPartial) {
            words.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
          }
          if (uses == Uses::OlderAfterPartial) {
            words.push_back(0xbf89fc27); // s_waitcnt lgkmcnt(2)
          }
          if (uses == Uses::FullBetween) {
            words.push_back(0xbf89fc07); // s_waitcnt lgkmcnt(0)
          }
          if (uses != Uses::Older) {
            words.push_back(uses == Uses::OlderAfterPartial ? 0x7e060308 : 0x7e060309);
          }
        }
        words.push_back(0xbe80481e); // s_setpc_b64 s[30:31]
        const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool needs_zero = uses != Uses::Older && uses != Uses::FullBetween &&
                                uses != Uses::OlderAfterPartial &&
                                uses != Uses::MaskedAfterPartial && uses != Uses::OnlyEmptyPath &&
                                uses != Uses::DisjointLanes && uses != Uses::Complement;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [](const auto &d) {
                                        return d.counter == WaitCounterKind::Ds &&
                                               d.producer_section_offset == 0x14;
                                      }),
                  count == 1 &&
                      (needs_zero || uses == Uses::DisjointLanes || uses == Uses::Complement))
            << diagnostic_summary(report);
        if (count == 0) {
          const auto field =
              std::ranges::find_if(report.counter_underaccounting_diagnostics, [](const auto &d) {
                return d.counter == WaitCounterKind::Ds && d.wait_section_offset == 0x34;
              });
          EXPECT_EQ(field == report.counter_underaccounting_diagnostics.end(), needs_zero);
          if (uses == Uses::OlderAfterPartial) {
            ASSERT_NE(field, report.counter_underaccounting_diagnostics.end());
            EXPECT_NE(field->message.find("a dependency was found"), std::string::npos);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11GuardedFlatUsesPhysicalSourceAndDestinationLanes) {
  enum Witness { Disjoint, UnwrittenValuLane, Overlap, Unknown };
  struct Case {
    const char *name;
    std::vector<uint32_t> instruction;
    uint32_t active, issuing;
    Witness witness;
  };
  const Case cases[] = {
      {"DPP16 FI", {0x7e0a02fa, 0xff04b109}, 2, 1, Overlap},
      {"DPP16 active sources", {0x7e0a02fa, 0xff00b109}, 2, 1, Disjoint},
      {"DPP16 identity", {0x7e0a02fa, 0xff04e409}, 2, 1, UnwrittenValuLane},
      {"DPP8 FI", {0x7e0a02ea, 0xde54c109}, 2, 1, Overlap},
      {"DPP8 active sources", {0x7e0a02e9, 0xde54c109}, 2, 1, Disjoint},
      {"DPP ordinary operand", {0x4a0a12fa, 0xff04b104}, 2, 1, UnwrittenValuLane},
      {"DPP both sources", {0x4a0a12fa, 0xff04b109}, 2, 1, Overlap},
      {"DPP destination", {0x7e1202fa, 0xff04b104}, 2, 1, UnwrittenValuLane},
      {"PERMLANE16 FI", {0xd65b0805, 0x02010109}, 2, 1, Overlap},
      {"PERMLANE16 active sources", {0xd65b0005, 0x02010109}, 2, 1, Disjoint},
      {"PERMLANEX16 other row", {0xd65c0805, 0x02010109}, 2, 1, UnwrittenValuLane},
      {"PERMLANE16 unknown selector", {0xd65b0805, 0x00100709}, 2, 1, Unknown},
      {"PERMLANE64 wave32", {0x7e0acf09}, 2, 1, Disjoint},
      {"DS_SWIZZLE inactive", {0xd8d480b1, 0x05000009}, 2, 1, Disjoint},
      {"DS_SWIZZLE active", {0xd8d480b1, 0x05000009}, 3, 1, Overlap},
      {"DS_PERMUTE active writers", {0xdac80000, 0x05000904}, 2, 1, Disjoint},
      {"DS_BPERMUTE inactive", {0xdacc0000, 0x05000904}, 2, 1, Disjoint},
      {"DS_BPERMUTE unknown address", {0xdacc0000, 0x05000904}, 3, 1, Unknown},
      {"INTERP P10 source2 quad lane 0", {0xcd000005, 0x04260704}, 2, 1, Overlap},
      {"INTERP P2 source0 quad lane 2", {0xcd010005, 0x04120709}, 2, 1, UnwrittenValuLane},
      {"INTERP P2 source0 quad lane 2 active", {0xcd010005, 0x04120709}, 2, 4, Overlap},
      {"READLANE selected 0", {0xd7600005, 0x02010109}, 2, 1, Overlap},
      {"READLANE selected 1", {0xd7600005, 0x02010309}, 2, 1, UnwrittenValuLane},
      {"READFIRSTLANE selected 1", {0x7e0a0509}, 2, 1, UnwrittenValuLane},
      {"READFIRSTLANE empty selects 0", {0x7e0a0509}, 0, 1, Overlap},
      {"READFIRSTLANE empty selects unwritten 0", {0x7e0a0509}, 0, 2, UnwrittenValuLane},
      {"WRITELANE selected 0", {0xd7610009, 0x02010005}, 2, 1, Overlap},
      {"LDS_DIRECT_LOAD valid M0 can write quad", {0xce100009}, 2, 1, Unknown},
      {"LDS_DIRECT_LOAD other quad", {0xce100009}, 16, 1, Disjoint},
      {"LDS_PARAM_LOAD complete quad", {0xce000009}, 2, 1, Overlap},
      {"LDS_PARAM_LOAD other quad", {0xce000009}, 16, 1, Disjoint},
  };
  for (const auto mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto &tc : cases) {
      for (bool vm : {false, true}) {
        const auto counter = vm ? WaitCounterKind::Load : WaitCounterKind::Ds;
        for (const uint32_t count : {0u, 1u}) {
          SCOPED_TRACE(testing::Message()
                       << tc.name << ", machine " << mach << ", VM " << vm << ", count " << count);
          std::vector<uint32_t> words{
              0xbefe0080u | tc.issuing,
              0xbfa50005, // EXEC_LO = issuing; branch to call if empty
              0xdc500000,
              0x087c0000, // flat_load_b32 v8, v[0:1]
              0xbfa50002,
              0xdc500000,
              0x097c0000, // branch if empty; flat_load_b32 v9, v[0:1]
              0xba1e0001,
              0xbfb00000,                             // s_call_b64 s[30:31], helper; s_endpgm
              0xbf890000u | (count << (vm ? 10 : 4)), // helper: wait all except the selected field
              0x7e060308,                             // read older v8
              0xbefe0080u | tc.active,
              vm ? 0xbf8907f7u
                 : 0xbf89fc17u}; // EXEC_LO = active; partial wait on the selected field
          words.insert(words.end(), tc.instruction.begin(), tc.instruction.end());
          words.push_back(0xbe80481e); // return
          const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, arch, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [&](const auto &d) {
                                          return d.counter == counter &&
                                                 d.producer_section_offset == 0x14 &&
                                                 d.section_offset == 0x34;
                                        }),
                    count == 1 && tc.witness != Disjoint)
              << diagnostic_summary(report);
          if (!count) {
            EXPECT_EQ(std::ranges::none_of(report.counter_underaccounting_diagnostics,
                                           [&](const auto &d) {
                                             return d.counter == counter &&
                                                    d.wait_section_offset == 0x24;
                                           }),
                      tc.witness == Overlap);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11UsesScalarValuesForPhysicalLaneSelectors) {
  struct Case {
    const char *name;
    std::array<uint32_t, 2> op;
    uint32_t active, disjoint_selector;
  };
  const Case cases[] = {
      {"PERMLANE16 low selector", {0xd65b0805, 0x02000709}, 2, 0x11111111},
      {"PERMLANE16 high selector", {0xd65b0805, 0x000d0109}, 256, 0x11111111},
      {"READLANE", {0xd7600005, 0x02000709}, 2, 1},
      {"WRITELANE", {0xd7610009, 0x02000605}, 2, 1},
  };
  for (uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto &tc : cases) {
      for (uint32_t selector : {0u, tc.disjoint_selector}) {
        for (uint32_t count : {0u, 1u}) {
          SCOPED_TRACE(testing::Message()
                       << mach << " " << tc.name << " selector " << selector << " count " << count);
          std::vector<uint32_t> words{0xbefe0081,
                                      0xbfa50005,
                                      0xdc500000,
                                      0x087c0000, // lane 0 loads v8
                                      0xbfa50002,
                                      0xdc500000,
                                      0x097c0000, // then v9
                                      0xba1e0001,
                                      0xbfb00000, // call helper; endpgm
                                      0xbf890000u | (count << 4),
                                      0x7e060308, // helper: wait, read v8
                                      0xbefe00ff,
                                      tc.active,
                                      0xbe8300ff,
                                      selector, // set EXEC_LO and s3
                                      0xbf89fc17,
                                      tc.op[0],
                                      tc.op[1],
                                      0xbe80481e}; // LGKM(1), access v9, return
          const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, arch, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [](const auto &d) {
                                          return d.counter == WaitCounterKind::Ds &&
                                                 d.producer_section_offset == 0x14 &&
                                                 d.section_offset == 0x40;
                                        }),
                    count == 1)
              << diagnostic_summary(report);
          if (count == 0) {
            EXPECT_EQ(std::ranges::any_of(report.counter_underaccounting_diagnostics,
                                          [](const auto &d) {
                                            return d.counter == WaitCounterKind::Ds &&
                                                   d.wait_section_offset == 0x24;
                                          }),
                      selector != 0);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11DefiniteTupleWriteJustifiesWaitWithUnresolvedSourceSelector) {
  for (uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (bool vm : {false, true}) {
      const auto counter = vm ? WaitCounterKind::Load : WaitCounterKind::Ds;
      for (bool immediate_consumer : {false, true}) {
        for (bool writes_tuple : {false, true}) {
          for (uint32_t count : {0u, 1u}) {
            SCOPED_TRACE(testing::Message()
                         << mach << " VM " << vm << " immediate " << immediate_consumer
                         << " writes tuple " << writes_tuple << " count " << count);
            std::vector<uint32_t> words{
                0xbefe0081, 0xbfa50005, 0xdc500000, 0x087c0000,
                0xbfa50002, 0xdc540000, 0x097c0000,              // lane 0 loads v8 and v[9:10]
                0xba1e0001, 0xbfb00000, 0xbf800000, 0x7e3c031f}; // call, end, helper
            if (immediate_consumer) {
              words.push_back(0xbefe0083); // lanes 0 and 1
            }
            words.push_back(0xbf890000u | (count << (vm ? 10 : 4)));
            if (!immediate_consumer) {
              words.push_back(0xbefe0083);
            }
            // The unknown selector may read v9. With FI set, both active
            // lanes write the destination regardless of the selected lane.
            words.insert(words.end(),
                         {0xd65b0800u | (writes_tuple ? 10u : 11u), 0x02000709, 0xbe80481e});
            const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
            AmdGpuCodeObject object(image.data(), image.size());
            WaitcheckOptions options;
            options.check_counter_parity = true;
            const auto report = analyze_waitcnts(object, arch, options);
            ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
            for (uint16_t v : {9, 10}) {
              EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                            [&](const auto &d) {
                                              return d.counter == counter &&
                                                     d.reg == (RegisterRef{RegClass::VGPR, v, 1}) &&
                                                     d.producer_section_offset == 0x14 &&
                                                     d.section_offset == 0x34;
                                            }),
                        count == 1 && (v == 9 || writes_tuple))
                  << diagnostic_summary(report);
            }
            EXPECT_EQ(report.counter_parity_indeterminate_groups, writes_tuple ? 0u : 1u);
            if (!count) {
              EXPECT_EQ(report.counter_parity_exact, writes_tuple ? 2u : 0u);
            }
          }
        }
      }
    }
  }
}

void check_gfx11_memory_result_lanes(const std::array<unsigned, 2> &masks) {
  for (uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto &producer : std::vector<std::vector<uint32_t>>{
             {0xdc500000, 0x027c0000}, // flat_load_b32 v2, v[0:1]
             {0xdc520000, 0x027c0000}, // global_load_b32 v2, v[0:1], off
             {0xdc510000, 0x02fc0000}, // scratch_load_b32 v2, v0, off
             {0xd8d80000, 0x02000000}, // ds_load_b32 v2, v0
             {0xce000002}}) {          // lds_param_load v2, attr0.x writes the active quad
      for (unsigned active : masks) {
        for (bool drained : {false, true}) {
          SCOPED_TRACE(testing::Message() << mach << " opcode " << std::hex << producer.front()
                                          << " EXEC_LO " << active << " drained " << drained);
          std::vector<uint32_t> words{0xbefe0081}; // issue in lane zero
          words.insert(words.end(), producer.begin(), producer.end());
          words.insert(words.end(), {drained ? 0xbf890000u : 0xbf800000u, 0xbefe0080u | active,
                                     0x7e080302, 0xbfb00000}); // read v2 in the selected lanes
          const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
          AmdGpuCodeObject object(image.data(), image.size());
          const auto report = analyze_waitcnts(object, arch);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          for (const auto counter :
               {WaitCounterKind::Load, WaitCounterKind::Ds, WaitCounterKind::Exp}) {
            const auto opcode = producer.front();
            const bool routes = counter == WaitCounterKind::Load ? (opcode >> 24) == 0xdc
                                : counter == WaitCounterKind::Ds
                                    ? opcode == 0xdc500000 || opcode == 0xd8d80000
                                    : opcode == 0xce000002;
            EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                          [&](const auto &d) {
                                            return d.producer_section_offset == 4 &&
                                                   d.section_offset == (words.size() - 2) * 4 &&
                                                   d.counter == counter &&
                                                   d.reg == (RegisterRef{RegClass::VGPR, 2, 1});
                                          }),
                      routes && !drained && active != 0)
                << diagnostic_summary(report);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11PerLaneMemoryResultsIntersectTheConsumersPhysicalLanes) {
  check_gfx11_memory_result_lanes({1, 3});
}

TEST(WaitcheckTest, Gfx11ValuCannotAssumeUnwrittenMemoryResultLanesAreReady) {
  check_gfx11_memory_result_lanes({0, 2});
}

TEST(WaitcheckTest, Gfx11GuardedFlatUsesScalarFactsAcrossResolvedCalls) {
  enum class Guard { SameScc, UnknownScc, ClobberedScc, SavedMask, ChangedMask, YoungerIssue };
  for (const uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (auto guard : {Guard::SameScc, Guard::UnknownScc, Guard::ClobberedScc, Guard::SavedMask,
                       Guard::ChangedMask, Guard::YoungerIssue}) {
      SCOPED_TRACE(testing::Message() << "arch " << arch << " guard " << static_cast<int>(guard));
      std::vector<uint32_t> words{
          0xbe870000,             // s_mov_b32 s7, s0
          0xbefe0007, 0xbfa50005, // s_mov_b32 exec_lo, s7; s_cbranch_execz call_helper
          0xdc500000, 0x087c0000, // flat_load_b32 v8, v[0:1]
          0xbfa50002,             // s_cbranch_execz call_helper
          0xdc500000, 0x097c0000, // flat_load_b32 v9, v[0:1]
          0xbe904700,             // call_helper: s_getpc_b64 s[16:17]
          0x8010ff10, 0x14,       // s_add_u32 s16, s16, helper - (call_helper + 4)
          0x82118011, 0xbe9e4910, // s_addc_u32 s17, s17, 0; s_swappc_b64 s[30:31], s[16:17]
          0xbfb00000,             // s_endpgm
          0xbf890010,             // helper: s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(1)
          0x7e060308};            // v_mov_b32 v3, v8
      if (guard == Guard::YoungerIssue) {
        append_inst(words, std::array<uint32_t, 2>{0xdc500000, 0x0a7c0000}); // flat load v10
        words.push_back(0xbf89fc17);                                         // s_waitcnt lgkmcnt(1)
      } else if (guard == Guard::SavedMask || guard == Guard::ChangedMask) {
        if (guard == Guard::ChangedMask) {
          words.push_back(0xbe870008); // s_mov_b32 s7, s8: retains a reachable v9 use
        }
        words.push_back(0xbefe0007); // s_mov_b32 exec_lo, s7
        words.push_back(0xbfa60002); // s_cbranch_execnz ret
        words.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
      } else {
        words.push_back(guard == Guard::UnknownScc ? 0xbf060100 : 0xbf060000);
        if (guard == Guard::ClobberedScc) {
          words.push_back(0xbf060100); // s_cmp_eq_u32 s0, s1 overwrites the identity comparison
        }
        words.push_back(0xbfa20001); // s_cbranch_scc1 ret
      }
      words.push_back(0x7e060309); // v_mov_b32 v3, v9
      words.push_back(0xbe80481e); // ret: s_setpc_b64 s[30:31]
      const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, arch);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool reachable =
          guard == Guard::UnknownScc || guard == Guard::ClobberedScc || guard == Guard::ChangedMask;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [](const auto &finding) {
                                      return finding.counter == WaitCounterKind::Ds &&
                                             finding.reg == RegisterRef{RegClass::VGPR, 9, 1};
                                    }),
                reachable)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx11IncompleteGuardedSearchKeepsHelperWaitPolicy) {
  // Independent mask diamonds consume the feasibility budget before the
  // helper consumer. Its local zero cannot be attributed to that search.
  std::vector<uint32_t> words;
  for (uint32_t sgpr = 4; sgpr < 20; ++sgpr) {
    words.insert(words.end(), {0xbefe0000u | sgpr, 0xbfa50001, 0xbe830004}); // s_mov_b32 s3, s4
  }
  const size_t body_offset = words.size() * sizeof(uint32_t);
  words.insert(words.end(),
               {0xbefe0000, 0xbfa50005, 0xdc500000, 0x087c0000, 0xbfa50002, 0xdc500000, 0x097c0000,
                0xbe904700, 0x8010ff10, 0x14, 0x82118011, 0xbe9e4910, 0xbfb00000, 0xbf890000,
                0x7e060308, 0xbefe0080, 0xbf89fc17, 0x7e060309, 0xbe80481e});
  const auto image =
      waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
  AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3, options);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  const auto found =
      std::ranges::find_if(report.counter_underaccounting_diagnostics, [&](const auto &d) {
        return d.wait_section_offset == body_offset + 0x34 && d.counter == WaitCounterKind::Ds;
      });
  ASSERT_NE(found, report.counter_underaccounting_diagnostics.end());
  EXPECT_FALSE(found->has_required_dependency);
}

TEST(WaitcheckTest, Gfx11GuardedFlatJoinsNopOnlyExecBranches) {
  for (uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (uint32_t branch : {0xbfa50002u, 0xbfa60002u}) {
      for (uint32_t count : {0u, 1u, 2u}) {
        SCOPED_TRACE(testing::Message()
                     << arch << " conditional branch " << branch << " LGKM " << count);
        std::vector<uint32_t> words;
        for (uint32_t sgpr = 4; sgpr < 20; ++sgpr) {
          words.insert(words.end(), {0xbefe0000u | sgpr, branch, 0xbf800000, 0xbf800001});
        }
        const uint64_t body = words.size() * sizeof(uint32_t);
        words.insert(words.end(), {0xbefe0000, 0xbfa50005, 0xdc500000, 0x087c0000, 0xbfa50002,
                                   0xdc500000, 0x097c0000, 0xbe904700, 0x8010ff10, 0x14, 0x82118011,
                                   0xbe9e4910, 0xbfb00000, 0xbf890000u | (count << 4), 0x7e060308,
                                   0xbefe0080, 0xbf89fc17, 0x7e060309, 0xbe80481e});
        const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::Ds &&
                                               d.section_offset == body + 0x38 &&
                                               d.producer_section_offset == body + 8;
                                      }),
                  count == 2);
        EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::Ds && d.section_offset == body + 0x44;
        }));
        if (count == 0) {
          const auto found =
              std::ranges::find_if(report.counter_underaccounting_diagnostics, [&](const auto &d) {
                return d.counter == WaitCounterKind::Ds && d.wait_section_offset == body + 0x34;
              });
          ASSERT_NE(found, report.counter_underaccounting_diagnostics.end());
          EXPECT_FALSE(found->has_required_dependency);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11ExecBranchPreservesAConditionalScalarMaskWrite) {
  for (uint32_t branch : {0xbfa50001u, 0xbfa60001u}) {
    // Depending on s0, the fallthrough changes s7 and enables lane zero at the read.
    const std::vector<uint32_t> words{
        0xbefe0081, 0xdc500000, 0x097c0000,  // EXEC_LO=1; flat_load_b32 v9, v[0:1]
        0xbe870080, 0xbefe0000, branch,      // s7=0; EXEC_LO=s0; conditional skip
        0xbe870081, 0xbefe0007,              // s7=1; join: EXEC_LO=s7
        0xbf890010, 0x7e060309, 0xbfb00000}; // s_waitcnt lgkmcnt(1) vmcnt(0); consume v9
    const auto image =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &finding) {
      return finding.counter == WaitCounterKind::Ds && finding.section_offset == 0x24 &&
             finding.producer_section_offset == 4;
    })) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx11GuardedFlatUsesTheProvedYoungerLgkmCount) {
  for (const uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (bool drained : {false, true}) {
      for (unsigned count : {0u, 1u, 2u, 3u}) {
        SCOPED_TRACE(testing::Message()
                     << arch << " alternate drain " << drained << " LGKM " << count);
        const std::vector<uint32_t> words{
            0xbefe0000, // s_mov_b32 exec_lo, s0
            0xbfa50009, // s_cbranch_execz join
            0xdc500000,
            0x027c0000,                          // flat_load_b32 v2, v[0:1]
            0xbf068003,                          // s_cmp_eq_u32 s3, 0
            0xbfa20002,                          // s_cbranch_scc1 extra
            drained ? 0xbf890007u : 0xbf800000u, // s_waitcnt vmcnt(0) lgkmcnt(0), or s_nop 0
            0xbfa00003,                          // s_branch join
            0xbfa50002,                          // extra: s_cbranch_execz join
            0xdc680000,
            0x007c0400, // flat_store_b32 v[0:1], v4
            0xbefe00c1, // join: s_mov_b32 exec_lo, -1
            0xdc680000,
            0x007c0400,                 // flat_store_b32 v[0:1], v4
            0xbf89fc07u | (count << 4), // s_waitcnt lgkmcnt(count)
            0x7e060302,                 // v_mov_b32 v3, v2
            0xbfb00000};                // s_endpgm
        const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const uint32_t safe = drained ? 2u : 1u;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [](const auto &d) {
                                        return d.section_offset == 0x3c &&
                                               d.producer_section_offset == 8 &&
                                               d.counter == WaitCounterKind::Ds;
                                      }),
                  count > safe);
        if (count) {
          continue;
        }
        const auto &fields = report.counter_underaccounting_diagnostics;
        const auto found = std::ranges::find_if(fields, [](const auto &d) {
          return d.wait_section_offset == 0x38 && d.counter == WaitCounterKind::Ds;
        });
        ASSERT_NE(found, fields.end());
        EXPECT_EQ(found->required_count, safe);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11ImmediateGuardedFlatKeepsTheStrongestProvedFiniteCount) {
  for (const uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (unsigned guarded_stores : {2u, 6u, 61u}) {
      for (bool drained : {false, true}) {
        const uint32_t safe = drained ? guarded_stores + 1 : 1;
        for (uint32_t count : {0u, safe, safe + 1}) {
          SCOPED_TRACE(testing::Message() << arch << " guarded stores " << guarded_stores
                                          << " alternate drain " << drained << " LGKM " << count);
          const uint32_t skip_stores = 2 * guarded_stores;
          std::vector<uint32_t> words{0xbefe0000,                      // s_mov_b32 exec_lo, s0
                                      0xbfa50000u | (7 + skip_stores), // s_cbranch_execz join
                                      0xdc500000,
                                      0x027c0000, // flat_load_b32 v2, v[0:1]
                                      0xbf068003,
                                      0xbfa20002, // s_cmp_eq_u32 s3, 0; s_cbranch_scc1 extra
                                      drained ? 0xbf890007u
                                              : 0xbf800000u, // drain the alternate path, or s_nop
                                      0xbfa00000u | (1 + skip_stores), // s_branch join
                                      0xbfa50000u | skip_stores}; // extra: s_cbranch_execz join
          for (unsigned i = 0; i < guarded_stores; ++i) {
            append_inst(words, std::array<uint32_t, 2>{0xdc680000, 0x007c0400}); // flat_store_b32
          }
          words.push_back(0xbefe00c1); // join: s_mov_b32 exec_lo, -1
          append_inst(words, std::array<uint32_t, 2>{0xdc680000, 0x007c0400}); // flat_store_b32
          const uint64_t wait = words.size() * sizeof(uint32_t);
          words.push_back(0xbf89fc07u | (count << 4)); // s_waitcnt lgkmcnt(count)
          words.push_back(0x7e060302);                 // v_mov_b32 v3, v2
          words.push_back(0xbfb00000);                 // s_endpgm
          const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, arch, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [&](const auto &finding) {
                                          return finding.section_offset == wait + 4 &&
                                                 finding.producer_section_offset == 8 &&
                                                 finding.counter == WaitCounterKind::Ds;
                                        }),
                    count > safe)
              << diagnostic_summary(report);
          if (count == 0) {
            const auto &fields = report.counter_underaccounting_diagnostics;
            const auto found = std::ranges::find_if(fields, [&](const auto &finding) {
              return finding.wait_section_offset == wait && finding.counter == WaitCounterKind::Ds;
            });
            ASSERT_NE(found, fields.end());
            EXPECT_EQ(found->required_count, safe);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250OrdinaryLoadParityTracksLaterQueueAdmission) {
  constexpr uint32_t scratch = 0xed05007c;
  constexpr uint32_t global = 0xee05007c;
  for (uint32_t producer_op : {scratch, global}) {
    for (bool independent_queue : {false, true}) {
      for (unsigned younger : {61u, 62u, 63u}) {
        SCOPED_TRACE(testing::Message() << producer_op << " independent " << independent_queue
                                        << " younger " << younger);
        std::vector<uint32_t> words{producer_op, 9, 0, scratch, 8, 0, 0xbfc00000, 0xbf800000};
        for (unsigned i = 0; i < younger; ++i) {
          if (independent_queue) {
            words.insert(words.end(), {0xd8d80000, (10u + i) << 24});
          } else {
            words.insert(words.end(), {global, 10u + i, 0});
          }
        }
        const auto consumer_pc = words.size() * sizeof(uint32_t);
        words.insert(words.end(), {0x7e060309, 0xbfb00000}); // v_mov_b32 v3, v9; s_endpgm
        const bool pending = independent_queue || 1u + younger < 63u;
        for (uint32_t count : {0u, 1u, 2u, 63u}) {
          words[6] = 0xbfc00000 | count;
          const auto image =
              waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [&](const auto &d) {
                                          return d.counter == WaitCounterKind::Load &&
                                                 d.producer_section_offset == 0 &&
                                                 d.section_offset == consumer_pc;
                                        }),
                    count > 1 && pending);
          if (count) {
            continue;
          }
          const auto field =
              std::ranges::find_if(report.counter_underaccounting_diagnostics, [](const auto &d) {
                return d.counter == WaitCounterKind::Load && d.wait_section_offset == 24;
              });
          ASSERT_NE(field, report.counter_underaccounting_diagnostics.end());
          EXPECT_EQ(field->has_required_dependency, pending);
          if (pending) {
            EXPECT_EQ(field->required_count, 1u);
            EXPECT_EQ(field->consumer_section_offset, consumer_pc);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11GuardedFlatWaitChecksEveryLaterConsumerBeforeRelaxing) {
  for (uint32_t mach : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = mach == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                            : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto [first_access, competing_use] :
         {std::pair{false, false}, std::pair{false, true}, std::pair{true, false},
          std::pair{true, true}}) {
      for (bool partial_wait : {false, true}) {
        for (uint32_t count : {0u, 1u, 2u, 3u, 63u}) {
          const uint32_t first_exec = first_access ? 0xbefe0082u : 0xbefe0080u;
          SCOPED_TRACE(testing::Message()
                       << arch << " first access " << first_access << " later use " << competing_use
                       << " partial " << partial_wait << " LGKM " << count);
          const std::vector<uint32_t> words{
              0xbefe0081,
              0xbfa50009, // EXEC_LO=1; s_cbranch_execz join
              0xdc500000,
              0x027c0000, // flat_load_b32 v2, v[0:1]
              0xbf068003,
              0xbfa20002, // s_cmp_eq_u32 s3,0; s_cbranch_scc1 extra
              0xbf890007,
              0xbfa00003, // drain alternate path; s_branch join
              0xbfa50002,
              0xdc680000,
              0x007c0400, // extra: skip masked flat_store_b32
              0xbefe00c1,
              0xdc680000,
              0x007c0400,                 // join: EXEC_LO=-1; flat_store_b32
              0xbf89fc07u | (count << 4), // target s_waitcnt lgkmcnt(count)
              first_exec,
              0x7e060302,                               // select lane 1 or disable the access
              partial_wait ? 0xbf89fc37u : 0xbf800000u, // optional later lgkmcnt(3)
              competing_use ? 0xbefe0081u : first_exec,
              0x7e080302,
              0xbfb00000}; // second use of v2; s_endpgm
          const auto image = waitcheck_test::make_gfx_code_object(words, mach, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, arch, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [](const auto &d) {
                                          return d.counter == WaitCounterKind::Ds &&
                                                 d.section_offset == 0x40;
                                        }),
                    first_access && count > 2);
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [](const auto &d) {
                                          return d.counter == WaitCounterKind::Ds &&
                                                 d.section_offset == 0x4c;
                                        }),
                    (competing_use || first_access) && count > 2);
          if (count != 0) {
            continue;
          }
          const auto found =
              std::ranges::find_if(report.counter_underaccounting_diagnostics, [](const auto &d) {
                return d.counter == WaitCounterKind::Ds && d.wait_section_offset == 0x38;
              });
          ASSERT_NE(found, report.counter_underaccounting_diagnostics.end());
          EXPECT_EQ(found->has_required_dependency, competing_use || first_access);
          if (competing_use || first_access) {
            EXPECT_EQ(found->required_count, 2u);
            EXPECT_EQ(found->consumer_section_offset, first_access ? 0x40u : 0x4cu);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11EmptyExecFlatCannotAgeAnIsolatedLdsResult) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint32_t exec : {0xbefe0080u, 0xbefe0008u, 0xbefe00c1u}) {
      SCOPED_TRACE(testing::Message() << arch << " EXEC_LO write " << exec);
      const std::vector<uint32_t> words{0xd8d80000, 0x02000001,  // ds_load_b32 v2,v1
                                        exec,                    // s_mov_b32 exec_lo, 0 / s8 / -1
                                        0xdc680000, 0x007c0503,  // flat_store_b32 v[3:4],v5
                                        0xbefe00c1,              // s_mov_b32 exec_lo, -1
                                        0xbf89fc17,              // s_waitcnt lgkmcnt(1)
                                        0x7e0c0302, 0xbfb00000}; // v_mov_b32 v6,v2; s_endpgm
      const auto report = analyze_waitcnts(TestCodeObject(words), arch);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), exec != 0xbefe00c1) << diagnostic_summary(report);
      if (!report.diagnostics.empty()) {
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 2, 1}));
        EXPECT_EQ(report.diagnostics[0].required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11ModeledVmPositionDoesNotProveEmptyExecFlatDsIssue) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool active : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << " active " << active);
      const std::vector<uint32_t> words{0xd8d80000,
                                        0x02000001, // ds_load_b32 v2,v1
                                        0xdc520000,
                                        0x080a0009, // global_load_b32 v8,v9,s[10:11]
                                        active ? 0xbefe0081u : 0xbefe0080u, // EXEC_LO=1 or 0
                                        0xdc680000,
                                        0x007c0503, // flat_store_b32 v[3:4],v5
                                        0xbefe00c1, // EXEC_LO=-1
                                        0xbf89fc17, // s_waitcnt lgkmcnt(1)
                                        0x7e0c0302,
                                        0xbfb00000}; // v_mov_b32 v6,v2; s_endpgm
      const auto report = analyze_waitcnts(TestCodeObject(words), arch);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto source = std::ranges::find_if(report.diagnostics, [](const auto &diagnostic) {
        return diagnostic.reg == RegisterRef{RegClass::VGPR, 2, 1} &&
               diagnostic.counter == WaitCounterKind::Ds;
      });
      EXPECT_EQ(source != report.diagnostics.end(), !active) << diagnostic_summary(report);
      if (source != report.diagnostics.end()) {
        EXPECT_EQ(source->required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11SkippedFlatDoesNotForceLdsAdmission) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool active : {false, true}) {
      std::vector<uint32_t> words{0xbefe00c1u, 0xd8d80000, 0x02000001}; // EXEC_LO=-1; load v2.
      for (unsigned younger = 0; younger < 62; ++younger) {
        words.insert(words.end(), {0xd8d80000, 0x07000001}); // ds_load_b32 v7,v1
      }
      words.insert(words.end(), {active ? 0xbefe00c1u : 0xbefe0080u, 0xdc680000, 0x007c0503,
                                 0xbefe00c1, 0x7e0c0302, 0xbfb00000});
      const auto report = analyze_waitcnts(TestCodeObject(words), arch);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), !active) << diagnostic_summary(report);
      if (!active) {
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 2, 1}));
        EXPECT_EQ(report.diagnostics[0].required_count, 62u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11LiveFlatResultOnlyProvesItsAllocationGranule) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool crosses : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << '/' << crosses);
      const std::vector<uint32_t> words{
          0xbefe0000, 0xbfa50004, // Set EXEC from s0 and skip both loads if empty.
          0xdc500000, 0x087c0000, // flat_load_b32 v8, v[0:1]
          0xdc540000, crosses ? 0x0f7c0000u : 0x0e7c0000u, // v[15:16] or v[14:15]
          0xbf890017,                                      // vmcnt(0) lgkmcnt(1)
          0xbefe00c1, 0x7e060308,                          // Restore EXEC and read v8.
          0xbfb00000};                                     // s_endpgm
      WaitcheckKernelInfo kernel;
      kernel.code_size = words.size() * sizeof(uint32_t);
      kernel.wavefront_size = 32;
      kernel.min_vgprs = 8;
      kernel.max_vgprs = kernel.max_memory_vgprs = 24;
      const auto report = analyze_waitcnts_for_kernel(TestCodeObject(words), arch, kernel);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [](const auto &d) {
                                      return d.counter == WaitCounterKind::Ds && d.reg.index == 8;
                                    }),
                crosses)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx11FlatIssueRequiresAnAllocatedResultTuple) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (const auto &[minimum, maximum] :
         {std::pair{32u, 32u}, std::pair{32u, 64u}, std::pair{64u, 64u}}) {
      for (bool full : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << '/' << minimum << '/' << maximum << '/' << full);
        std::vector<uint32_t> words{0xbefe0081, 0xd8d80000, 0x02000001}; // EXEC=1, DS load v2.
        if (full) {
          for (unsigned i = 0; i < 62; ++i) {
            words.insert(words.end(), {0xd8d80000, 0x07000001}); // DS load v7.
          }
        }
        words.insert(words.end(), {0xdc540000, 0x1f7c0004}); // flat_load_b64 v[31:32], v[4:5]
        if (!full) {
          words.push_back(0xbf890017); // vmcnt(0) lgkmcnt(1)
        }
        words.insert(words.end(), {0x7e0c0302, 0x7e0c031f, 0xbfb00000}); // Read v2 and v31.
        WaitcheckKernelInfo kernel;
        kernel.code_size = words.size() * sizeof(uint32_t);
        kernel.wavefront_size = 32;
        kernel.min_vgprs = minimum;
        kernel.max_vgprs = kernel.max_memory_vgprs = maximum;
        const auto report = analyze_waitcnts_for_kernel(TestCodeObject(words), arch, kernel);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const auto pending_ds = [&](unsigned reg) {
          return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
            return d.counter == WaitCounterKind::Ds && d.reg.index == reg;
          });
        };
        EXPECT_EQ(pending_ds(2), minimum == 32) << diagnostic_summary(report);
        EXPECT_EQ(pending_ds(31), maximum == 64) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11EmptyExecFlatDoesNotAgeOlderDsWithModeledVmPending) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool active : {false, true}) {
      SCOPED_TRACE(testing::Message() << arch << '/' << active);
      std::vector<uint32_t> words{0xd8d80000,
                                  0x02000001, // ds_load_b32 v2,v1
                                  0xdc520000,
                                  0x080a0009, // global_load_b32 v8,v9,s[10:11]
                                  active ? 0xbefe00c1u : 0xbefe0080u, // EXEC_LO=-1 or 0
                                  0xdc680000,
                                  0x007c0503,  // flat_store_b32 v[3:4],v5
                                  0xbefe00c1,  // Restore EXEC before consuming v2.
                                  0xbf890017,  // s_waitcnt vmcnt(0) lgkmcnt(1)
                                  0x7e0c0302,  // v_mov_b32 v6,v2
                                  0xbfb00000}; // s_endpgm
      const auto report = analyze_waitcnts(TestCodeObject(words), arch);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), !active) << diagnostic_summary(report);
      if (!active) {
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
        EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
        EXPECT_EQ(report.diagnostics[0].section_offset, 36u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11PartialLgkmWaitCoversRestoredIssuingLanes) {
  enum class Variant { Store, D16Load, Looser, LostMask, Global, Bypass, NoVmDrain };
  for (const auto machine : {EF_AMDGPU_MACH_AMDGCN_GFX1100, EF_AMDGPU_MACH_AMDGCN_GFX1150}) {
    const auto arch = machine == EF_AMDGPU_MACH_AMDGCN_GFX1100 ? rocjitsu::IsaFamily::Rdna3
                                                               : rocjitsu::IsaFamily::Rdna3_5;
    for (const auto test : {Variant::Store, Variant::D16Load, Variant::Looser, Variant::LostMask,
                            Variant::Global, Variant::Bypass, Variant::NoVmDrain}) {
      std::vector<uint32_t> code{
          0xbe80007e,             // s_mov_b32 s0, exec_lo
          0xdc540000, 0x027c0000, // flat_load_b64 v[2:3], v[0:1]
          0xbf8903f7,             // s_waitcnt vmcnt(0)
          0x7d2e0b04,             // v_cmpx_o_f32_e32 v4, v5
          0x8d01007e,             // s_xor_b32 s1, exec_lo, s0
          0xbfa50001,             // s_cbranch_execz skips the full wait
          0xbf89fc07,             // s_waitcnt lgkmcnt(0)
          0x8c7e017e,             // s_or_b32 exec_lo, exec_lo, s1
          0xdc680000, 0x007c0500, // flat_store_b32 v[0:1], v5
          0xbf89fc17,             // s_waitcnt lgkmcnt(1)
          0xbefe00c1,             // s_mov_b32 exec_lo, -1
          0x7e0e0302,             // v_mov_b32_e32 v7, v2
          0xbfb00000,
      };
      if (test == Variant::D16Load) {
        code[9] = 0xdc840000; // flat_load_d16_hi_u8 v6, v[0:1]
        code[10] = 0x067c0000;
      } else if (test == Variant::Looser) {
        code[11] = 0xbf89fc27; // lgkmcnt(2)
      } else if (test == Variant::LostMask) {
        code[5] = 0xbe810080; // s_mov_b32 s1, 0
      } else if (test == Variant::Global) {
        code[9] = 0xdc6a0000; // global_store_b32 does not occupy LGKM
      } else if (test == Variant::Bypass) {
        code[6] = 0xbfa50004; // skip both the full drain and the younger issue
      } else if (test == Variant::NoVmDrain) {
        code[3] = 0xbf800000; // s_nop 0
      }
      const auto elf = waitcheck_test::make_gfx_code_object(code, machine, true);
      const AmdGpuCodeObject obj(elf.data(), elf.size());
      const auto report = analyze_waitcnts_for_kernel(obj, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto missing = [&](WaitCounterKind counter) {
        return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == counter && d.producer_section_offset == 4 && d.section_offset == 52;
        });
      };
      EXPECT_EQ(missing(WaitCounterKind::Ds),
                test != Variant::Store && test != Variant::D16Load && test != Variant::NoVmDrain)
          << static_cast<int>(test) << diagnostic_summary(report);
      EXPECT_EQ(missing(WaitCounterKind::Load), test == Variant::NoVmDrain)
          << static_cast<int>(test) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx11ComplementaryExecGuardsCannotBothSkipTheLgkmDrain) {
  for (bool lose_complement : {false, true}) {
    const std::vector<uint32_t> words{
        0xdc540000,
        0x027c0000, // flat_load_b64 v[2:3], v[0:1]
        0xbf8903f7, // s_waitcnt vmcnt(0)
        0xbe812000, // s_and_saveexec_b32 s1, s0
        0x8d00017e, // s_xor_b32 s0, exec_lo, s1
        0xbfa50001,
        0xbf89fc07,                                  // Skip a full LGKM drain if EXEC is empty.
        lose_complement ? 0xbe812280u : 0xbe812200u, // s_or_saveexec_b32 s1, 0 or s0
        0x8d7e017e,                                  // s_xor_b32 exec_lo, exec_lo, s1
        0xbfa50001,
        0xbf89fc07, // Test the remaining lanes.
        0xbefe00c1, // s_mov_b32 exec_lo, -1
        0x7e0e0302, // v_mov_b32_e32 v7, v2
        0xbfb00000,
    };
    const auto elf =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
    const AmdGpuCodeObject obj(elf.data(), elf.size());
    const auto report = analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Rdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [](const auto &d) {
                                    return d.counter == WaitCounterKind::Ds &&
                                           d.producer_section_offset == 0 && d.section_offset == 48;
                                  }),
              lose_complement)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx11FlatStoreAgesTheDsSideOfAnEarlierFlatLoad) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint32_t ds : {1u, 2u}) {
      SCOPED_TRACE(testing::Message() << arch << " lgkm=" << ds);
      std::vector<uint32_t> words{0xdc500000,
                                  0x027c0000, // flat_load_b32 v2,v[0:1]
                                  0xdc680000,
                                  0x007c0300,             // flat_store_b32 v[0:1],v3
                                  0xbfbd0000,             // s_barrier
                                  0xbf890007 | (ds << 4), // s_waitcnt vmcnt(0) lgkmcnt(ds)
                                  0xdc680000,
                                  0x007c0200,  // flat_store_b32 v[0:1],v2
                                  0xbfb00000}; // s_endpgm
      TestCodeObject object(words);
      const auto report = analyze_waitcnts(object, arch);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), ds > 1) << diagnostic_summary(report);
      if (ds > 1) {
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Ds);
        EXPECT_EQ(report.diagnostics.front().required_count, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250CombinedWaitCompletesFlatReplayOnEitherRoute) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  for (bool same_family : {false, true}) {
    for (uint32_t load : {1u, 2u}) {
      for (uint32_t ds : {1u, 2u}) {
        SCOPED_TRACE(testing::Message() << same_family << " load=" << load << " ds=" << ds);
        // Independent destination and address pairs keep the observer specific
        // to the older address. A GLOBAL_LOAD adds no guaranteed DS credit.
        std::vector<uint32_t> program{0xb9800641u, 1u,      // MODE.REPLAY_MODE
                                      0xec05407cu, 8u, 4u}; // flat_load_b64 v[8:9], v[4:5]
        if (same_family) {
          program.insert(program.end(), {0xec05407cu, 10u, 6u});
        } else {
          append_inst(program, global_load_b32(10, 6));
        }
        append_inst(program, sopp(72, (load << 8) | ds));
        append_inst(program, v_mov_b32(4, 0));
        append_inst(program, s_endpgm());
        const auto image =
            waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
        ASSERT_TRUE(report.complete) << report.analysis_error;
        const bool warned = std::ranges::any_of(report.diagnostics, [](const auto &diagnostic) {
          return diagnostic.counter == WaitCounterKind::X && diagnostic.reg.index == 4;
        });
        EXPECT_EQ(warned, !(same_family && load == 1 && ds == 1)) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250XcntParityRetainsJointFlatCompletion) {
  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (bool stores : {false, true}) {
    for (uint32_t split : {1u, 2u}) {
      for (uint32_t x : {1u, 2u, 63u}) {
        SCOPED_TRACE(testing::Message() << stores << " split=" << split << " x=" << x);
        // The older global store protects v40. Each FLAT contributes a younger
        // X credit; clearing the first FLAT also retires the ordered store.
        std::vector<uint32_t> words{0xb9800641u, 1u, 0xee06807cu, 0x14000000u, 100u};
        if (stores) {
          words.insert(words.end(), {0xec06807cu, 0x16000000u, 4u, 0xec06807cu, 0x17000000u, 6u});
        } else {
          words.insert(words.end(), {0xec05007cu, 44u, 4u, 0xec05007cu, 46u, 6u});
        }
        append_inst(words, sopp(stores ? 73 : 72, (split << 8) | split));
        append_inst(words, s_wait_xcnt(x));
        append_inst(words, v_mov_b32(40, 0));
        append_inst(words, s_endpgm());
        const auto bytes =
            waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject obj(bytes.data(), bytes.size());
        const auto report =
            analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Cdna5, 0, options);
        ASSERT_TRUE(report.complete) << report.analysis_error;
        const auto &rows = report.counter_underaccounting_diagnostics;
        const auto found = std::ranges::find(rows, WaitCounterKind::X,
                                             &WaitcheckCounterUnderaccountingDiagnostic::counter);
        // For stores, STORECNT(2) also completes the older same-family store directly.
        const bool needs_x = !stores && split == 2;
        if (x < 63 && (!needs_x || x == 1)) {
          ASSERT_NE(found, rows.end());
          EXPECT_EQ(found->has_required_dependency, needs_x);
          EXPECT_EQ(found->required_count, needs_x ? 2u : 63u);
        } else {
          EXPECT_EQ(found, rows.end());
        }
        const bool missing = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
          return diag.counter == WaitCounterKind::X && diag.reg.index == 40;
        });
        EXPECT_EQ(missing, needs_x && x == 63);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250CompletedFlatRetiresOnlyGuaranteedOlderTranslations) {
  for (bool store_first : {false, true}) {
    for (uint32_t count : {0u, 1u, 2u}) {
      SCOPED_TRACE(testing::Message() << store_first << " count=" << count);
      std::vector<uint32_t> program{0xb9800641u, 1u}; // MODE.REPLAY_MODE
      // global_store_b64 v4, v[2:3], s[4:5]
      const std::initializer_list<uint32_t> store{0xee06c004u, 0x01000000u, 4u};
      if (store_first) {
        program.insert(program.end(), store);
      }
      // flat_load_b64 v[0:1], v4, s[10:11]
      program.insert(program.end(), {0xec05400au, 0u, 4u});
      if (count) {
        program.insert(program.end(), {0xec05400au, 8u, 4u});
      }
      if (!store_first) {
        program.insert(program.end(), store);
      }
      append_inst(program, sopp(72, (count << 8) | count));
      append_inst(program, v_mov_b32(2, 0));
      append_inst(program, s_endpgm());
      const auto bytes =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      AmdGpuCodeObject object(bytes.data(), bytes.size());
      const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      const bool warns = std::ranges::any_of(report.diagnostics, [](const auto &diagnostic) {
        return diagnostic.counter == WaitCounterKind::X && diagnostic.reg.index == 2;
      });
      EXPECT_EQ(warns, !store_first || count == 2) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityRecognizesOrderedDsOverwriteNeedsNoWait) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 12));
  append_inst(program, ds_load_b32(2, 12));
  append_inst(program, ds_load_b32(4, 12));
  append_inst(program, sopp(70, 2)); // s_wait_dscnt 2 retires the oldest result.
  append_inst(program, ds_load_b32(0, 12));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
}

TEST(WaitcheckTest, Gfx1250CounterParityMatchesXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_wait_xcnt_0());
  append_inst(program, v_mov_b32(8, 10));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityTracksTheOriginalTranslationThroughLaterMemory) {
  for (const bool switch_class : {false, true}) {
    std::vector<uint32_t> words;
    append_inst(words, global_load_b32(0, 8));
    append_inst(words, global_load_b32(1, 9));
    append_inst(words, s_wait_xcnt(0));
    if (switch_class) {
      append_inst(words, s_load_b32(20, 0));
    } else {
      append_inst(words, global_load_b32(2, 10));
    }
    append_inst(words, v_mov_b32(8, 11));
    append_inst(words, s_endpgm());
    TestCodeObject object(words);
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto field =
        std::ranges::find_if(report.counter_underaccounting_diagnostics, [](const auto &d) {
          return d.counter == WaitCounterKind::X && d.wait_section_offset == 0x18;
        });
    ASSERT_NE(field, report.counter_underaccounting_diagnostics.end())
        << diagnostic_summary(report);
    EXPECT_EQ(field->has_required_dependency, !switch_class);
    if (!switch_class) {
      EXPECT_EQ(field->required_count, 1u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250GroupedCompletionCanDischargeAnOrdinaryXcntDependency) {
  for (const uint32_t completion : {2u, 3u}) {
    std::vector<uint32_t> words;
    append_inst(words, global_load_b32(0, 8));
    append_inst(words, global_load_b32(1, 9));
    append_inst(words, global_load_b32(2, 10));
    append_inst(words, s_wait_xcnt(1));
    append_inst(words, sopp(64, completion)); // s_wait_loadcnt
    append_inst(words, v_mov_b32(8, 11));
    append_inst(words, s_endpgm());
    TestCodeObject object(words);
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto field =
        std::ranges::find_if(report.counter_underaccounting_diagnostics, [](const auto &d) {
          return d.counter == WaitCounterKind::X && d.wait_section_offset == 0x24;
        });
    ASSERT_NE(field, report.counter_underaccounting_diagnostics.end())
        << diagnostic_summary(report);
    EXPECT_EQ(field->has_required_dependency, completion == 3);
    if (completion == 3) {
      EXPECT_EQ(field->required_count, 2u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityStopsReplayAtImplicitXcntDrains) {
  for (const uint32_t intervening : {0xbf86c003u, 0xbfa00000u, 0xbf800000u}) {
    for (const bool wait_for_load : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << std::hex << intervening << " wait_for_load=" << wait_for_load);
      std::vector<uint32_t> program = {0xee05007cu, 0, 10}; // global_load_b32 v0, v[10:11], off
      append_inst(program, wait_for_load ? 0xbfc00000u : 0xbfc50000u);
      // s_set_vgpr_msb 0xc003, s_branch to the next instruction, or s_nop.
      append_inst(program, intervening);
      append_inst(program, 0x8c7e007eu); // s_or_b32 exec_lo, exec_lo, s0
      append_inst(program, 0xbfb00000u); // s_endpgm
      WaitcheckOptions options;
      options.check_counter_parity = true;
      TestCodeObject obj(program);
      const auto report = analyze_waitcnts(obj, rocjitsu::IsaFamily::Cdna5, options);
      ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
      const bool drains = intervening != 0xbf800000u;
      EXPECT_EQ(report.counter_parity_exact, drains ? 0u : 1u);
      EXPECT_EQ(report.counter_unmodeled_wait_observed, drains ? 1u : 0u);
      if (wait_for_load && drains) {
        program.pop_back();
        // The bank-changing case selected bank 3 for src0. Restore bank 0
        // so the result use really reads the load's physical destination.
        if (intervening == 0xbf86c003u) {
          append_inst(program, s_set_vgpr_msb(0));
        }
        append_inst(program, v_mov_b32(1, 0));
        append_inst(program, 0xbfb00000u);
        TestCodeObject use_result(program);
        const auto actual = analyze_waitcnts(use_result, rocjitsu::IsaFamily::Cdna5, options);
        EXPECT_EQ(actual.counter_parity_exact, 1u) << diagnostic_summary(actual);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityMatchesXcntBeforeImplicitCmpxExecDef) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_wait_xcnt_0());
  // v_cmpx_ne_u16_e32 0, v1.h implicitly defines EXEC, but the final encoding
  // has no explicit destination operand.
  append_inst(program, 0x7D7B0280u);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityCatalogsConservativeXcntClauseDrain) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(16, 2));
  append_inst(program, global_load_b32(17, 7));
  append_inst(program, global_load_b32(18, 10));
  append_inst(program, global_load_b32(19, 12));
  // LLVM's global-load clause policy emits one all-zero XCNT drain before a
  // staged sequence of partial loadcnt waits and address-register reuses.
  append_inst(program, s_wait_xcnt_0());
  append_inst(program, v_mov_b32(2, 20));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics[0].has_required_dependency);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].emitted_count, 0u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].required_count, 3u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 2, 1}));
}

TEST(WaitcheckTest, Gfx1250CounterParityCatalogsConservativeScratchStoreXcnt) {
  std::vector<uint32_t> program = {
      // Four scratch_store_b128 instructions from the final gfx1250 corpus.
      0xED0740FCu, 0x20000000u, 0x00002000u, 0xED0740FCu, 0x22000000u, 0x00003000u,
      0xED0740FCu, 0x24000000u, 0x00004000u, 0xED0740FCu, 0x26000000u, 0x00005000u,
  };
  append_inst(program, s_wait_xcnt_0());
  append_inst(program, v_mov_b32(68, 100));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics[0].has_required_dependency);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].emitted_count, 0u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].required_count, 2u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].reg,
            (RegisterRef{RegClass::VGPR, 68, 1}));
}

TEST(WaitcheckTest, Gfx1250CounterParityCatalogsConservativeScratchLoadReplacement) {
  std::vector<uint32_t> program;
  for (uint32_t vdst = 0; vdst != 64; vdst += 4) {
    append_inst(program, scratch_load_b128_off(vdst));
  }
  append_inst(program, sopp(64, 8)); // s_wait_loadcnt 8.
  append_inst(program, v_mov_b32(0, 100));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics[0].has_required_dependency);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].emitted_count, 8u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].required_count, 15u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
}

TEST(WaitcheckTest, Gfx1250CounterParityMatchesVmVsrc) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(8, 10));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityKeepsPrimaryWaitsWhenAuditingVmVsrc) {
  // Each request consumes a VGPR that is subsequently overwritten. The
  // primary zero wait already releases the source. A partial wait that
  // leaves the only request live still needs VM_VSRC.
  for (uint32_t opcode : {64u, 65u, 70u}) {
    for (bool source_first : {false, true}) {
      for (uint32_t count : {0u, 1u}) {
        SCOPED_TRACE(opcode);
        SCOPED_TRACE(source_first);
        SCOPED_TRACE(count);
        std::vector<uint32_t> program;
        append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        constexpr uint32_t source = 100;
        switch (opcode) {
        case 64:
          append_inst(program, global_load_b32(40, source));
          break;
        case 65:
          append_inst(program, global_store_b32(40, source));
          break;
        case 70:
          append_gfx1250_ds_bpermute_b32(program, 40, 2, source);
          break;
        }
        const auto wait = program.size() * sizeof(uint32_t);
        if (source_first) {
          append_inst(program, s_wait_alu_vm_vsrc_0());
        }
        append_inst(program, sopp(opcode, count));
        if (!source_first) {
          append_inst(program, s_wait_alu_vm_vsrc_0());
        }
        append_inst(program, s_wait_xcnt(0));
        append_inst(program, v_mov_b32(source, 0));

        WaitcheckOptions options;
        options.check_counter_parity = true;
        TestCodeObject object(program);
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        ASSERT_TRUE(report.complete) << report.analysis_error;
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
        const auto vm_source = std::ranges::find_if(
            report.counter_underaccounting_diagnostics, [&](const auto &diagnostic) {
              return diagnostic.wait_section_offset == wait &&
                     diagnostic.counter == WaitCounterKind::VmVsrc;
            });
        if (count == 0) {
          ASSERT_NE(vm_source, report.counter_underaccounting_diagnostics.end());
          EXPECT_FALSE(vm_source->has_required_dependency);
          EXPECT_EQ(vm_source->required_count, 7u);
        } else {
          EXPECT_EQ(vm_source, report.counter_underaccounting_diagnostics.end());
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityCreditsOnlyDefinitelyCompletedVmVsrc) {
  for (bool use_younger : {false, true}) {
    SCOPED_TRACE(use_younger);
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(program, global_load_b32(40, 100));
    append_inst(program, global_load_b32(41, 102));
    const auto wait = program.size() * sizeof(uint32_t);
    append_inst(program, sopp(64, 1)); // Retires the older primary request.
    append_inst(program, s_wait_alu_vm_vsrc_0());
    append_inst(program, s_wait_xcnt(0));
    append_inst(program, v_mov_b32(use_younger ? 102 : 100, 0));

    WaitcheckOptions options;
    options.check_counter_parity = true;
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    const auto vm_source = std::ranges::find_if(
        report.counter_underaccounting_diagnostics, [&](const auto &diagnostic) {
          return diagnostic.wait_section_offset == wait &&
                 diagnostic.counter == WaitCounterKind::VmVsrc;
        });
    if (use_younger) {
      EXPECT_EQ(vm_source, report.counter_underaccounting_diagnostics.end());
    } else {
      ASSERT_NE(vm_source, report.counter_underaccounting_diagnostics.end());
      EXPECT_FALSE(vm_source->has_required_dependency);
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityReplaysLaterPrimarySourceWait) {
  for (const auto [opcode, count] : {std::pair{64u, 0u}, std::pair{65u, 0u}, std::pair{65u, 1u}}) {
    SCOPED_TRACE(opcode);
    SCOPED_TRACE(count);
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(program, s_mov_b32(126, 129)); // exec_lo = 1
    append_inst(program, global_store_b32(11, 0, 124));
    const auto field = program.size() * sizeof(uint32_t);
    append_inst(program, s_wait_xcnt(0));
    append_inst(program, s_wait_alu_vm_vsrc_0());
    program.push_back(build_s_nop(0, rocjitsu::IsaFamily::Cdna5).value());
    append_inst(program, sopp(opcode, count));
    program.push_back(build_s_nop(0, rocjitsu::IsaFamily::Cdna5).value());
    append_inst(program, v_mov_b32(11, 13));
    append_inst(program, s_endpgm());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report =
        analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    const auto row = std::ranges::find_if(report.counter_underaccounting_diagnostics,
                                          [&](const auto &diagnostic) {
                                            return diagnostic.wait_section_offset == field &&
                                                   diagnostic.counter == WaitCounterKind::VmVsrc;
                                          });
    if (opcode == 65 && count == 0) {
      ASSERT_NE(row, report.counter_underaccounting_diagnostics.end());
      EXPECT_FALSE(row->has_required_dependency);
    } else {
      EXPECT_EQ(row, report.counter_underaccounting_diagnostics.end());
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityRetainsVmVsrcForUnknownFlatRoute) {
  for (bool both_routes : {false, true}) {
    SCOPED_TRACE(both_routes);
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(program, flat_load_b32(40));
    const auto wait = program.size() * sizeof(uint32_t);
    append_inst(program, sopp(both_routes ? 72 : 64, 0));
    append_inst(program, s_wait_alu_vm_vsrc_0());
    append_inst(program, s_wait_xcnt(0));
    append_inst(program, v_mov_b32(8, 0));

    WaitcheckOptions options;
    options.check_counter_parity = true;
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    const auto vm_source = std::ranges::find_if(
        report.counter_underaccounting_diagnostics, [&](const auto &diagnostic) {
          return diagnostic.wait_section_offset == wait &&
                 diagnostic.counter == WaitCounterKind::VmVsrc;
        });
    if (both_routes) {
      ASSERT_NE(vm_source, report.counter_underaccounting_diagnostics.end());
      EXPECT_FALSE(vm_source->has_required_dependency);
    } else {
      EXPECT_EQ(vm_source, report.counter_underaccounting_diagnostics.end());
    }
  }
}

TEST(WaitcheckTest, Gfx1250FlatSourceSurvivesOtherRoutesCompletion) {
  for (bool wait_ds : {false, true}) {
    for (bool wait_store : {false, true}) {
      SCOPED_TRACE(testing::Message() << "DS=" << wait_ds << " STORE=" << wait_store);
      std::vector<uint32_t> program{0xb980081au, 2u}; // Enable expert scheduling.
      // Match the decoded runtime control: two FLAT stores read v8, while
      // their address pairs select global memory and LDS respectively.
      const auto global = cdna5::build_vflat(
          cdna5::kFlatStoreB32Vflat, {.saddr = amdgpu::kModernNullSelector, .vsrc = 8, .vaddr = 0});
      const auto lds = cdna5::build_vflat(
          cdna5::kFlatStoreB32Vflat, {.saddr = amdgpu::kModernNullSelector, .vsrc = 8, .vaddr = 2});
      program.insert(program.end(), global.begin(), global.end());
      program.insert(program.end(), lds.begin(), lds.end());
      if (wait_ds) {
        append_inst(program, sopp(70, 0));
      }
      if (wait_store) {
        append_inst(program, sopp(65, 0));
      }
      append_inst(program, v_mov_b32(8, 0));
      append_inst(program, s_endpgm());
      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      const bool source_hazard = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc &&
               diag.reg == RegisterRef{RegClass::VGPR, 8, 1} &&
               diag.access == WaitcheckAccessKind::Def;
      });
      EXPECT_EQ(source_hazard, !wait_ds || !wait_store) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250PartialVmVsrcWaitTracksEachSourceFifo) {
  enum class Later { Mixed, FullDrain, SameKind, Independent, Youngest };
  for (const auto field : {WaitCounterKind::VmVsrc, WaitCounterKind::Load}) {
    SCOPED_TRACE(static_cast<int>(field));
    for (const auto later :
         {Later::Mixed, Later::FullDrain, Later::SameKind, Later::Independent, Later::Youngest}) {
      for (const uint32_t count : {0u, 1u}) {
        SCOPED_TRACE(static_cast<int>(later));
        SCOPED_TRACE(count);
        std::vector<uint32_t> program;
        append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(program, global_load_b32(40, 100));
        append_inst(program, global_load_b32(41, 102));
        const auto wait = program.size() * sizeof(uint32_t);
        if (field == WaitCounterKind::VmVsrc) {
          append_inst(program, s_wait_alu_vm_vsrc(count));
        } else {
          append_inst(program, sopp(64, count)); // s_wait_loadcnt.
        }
        append_inst(program, s_wait_xcnt(0));
        append_inst(program, v_mov_b32(100, 0));
        if (later == Later::SameKind) {
          append_inst(program, global_load_b32(42, 104));
          append_inst(program, global_load_b32(43, 106));
        } else {
          append_gfx1250_ds_bpermute_b32(program, 42, 2, 104);
          append_gfx1250_ds_bpermute_b32(program, 43, 2, 106);
        }
        append_inst(program, s_wait_alu_vm_vsrc(later == Later::FullDrain ? 0 : 1));
        append_inst(program, s_wait_xcnt(0));
        const uint32_t src = later == Later::Youngest ? 106 : 104;
        append_inst(program, v_mov_b32(later == Later::Independent ? 120 : src, 0));
        WaitcheckOptions options;
        options.check_counter_parity = true;
        TestCodeObject object(program);
        auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        ASSERT_TRUE(report.complete) << report.analysis_error;
        // The older of two LDS source reads is released at one even while a VMEM
        // source is outstanding. The younger read still requires zero.
        EXPECT_EQ(report.diagnostics.empty(), later != Later::Youngest)
            << diagnostic_summary(report);
        if (count == 0) {
          const bool suggests_one = std::ranges::any_of(
              report.counter_underaccounting_diagnostics, [&](const auto &diagnostic) {
                return diagnostic.wait_section_offset == wait && diagnostic.counter == field &&
                       diagnostic.has_required_dependency && diagnostic.required_count == 1;
              });
          EXPECT_TRUE(suggests_one);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250SourceWaitRetainsPerFifoCreditAtAJoin) {
  for (auto field : {WaitCounterKind::Load, WaitCounterKind::VmVsrc}) {
    for (uint32_t count : {0u, 1u}) {
      for (uint32_t later : {0u, 1u}) {
        SCOPED_TRACE(static_cast<int>(field));
        SCOPED_TRACE(count);
        SCOPED_TRACE(later);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, sopp(33, 10)); // s_cbranch_scc0 to the DS arm.
        append_inst(code, global_load_b32(40, 100));
        append_inst(code, global_load_b32(41, 102));
        const auto wait = code.size() * sizeof(uint32_t);
        if (field == WaitCounterKind::Load) {
          append_inst(code, sopp(64, count));
        } else {
          append_inst(code, s_wait_alu_vm_vsrc(count));
        }
        append_inst(code, s_wait_xcnt(0));
        append_inst(code, v_mov_b32(100, 0));
        append_inst(code, sopp(32, 4)); // s_branch to the shared wait.
        append_gfx1250_ds_bpermute_b32(code, 42, 2, 104);
        append_gfx1250_ds_bpermute_b32(code, 43, 2, 106);
        append_inst(code, s_wait_alu_vm_vsrc(later));
        append_inst(code, s_wait_xcnt(0));
        append_inst(code, v_mov_b32(104, 0));
        append_inst(code, s_endpgm());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        TestCodeObject object(code);
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
        ASSERT_TRUE(report.complete) << report.analysis_error;
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
        if (count == 0) {
          const bool suggests_one =
              std::ranges::any_of(report.counter_underaccounting_diagnostics, [&](const auto &d) {
                return d.wait_section_offset == wait && d.counter == field &&
                       d.has_required_dependency && d.required_count == 1;
              });
          EXPECT_TRUE(suggests_one);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250SourceWaitChecksLowerCountsAcrossAPlateau) {
  for (const auto field : {WaitCounterKind::VmVsrc, WaitCounterKind::Load}) {
    for (const uint32_t later : {0u, 1u}) {
      for (const uint32_t count : {0u, 1u, 2u}) {
        SCOPED_TRACE(static_cast<int>(field));
        SCOPED_TRACE(later);
        SCOPED_TRACE(count);
        std::vector<uint32_t> program;
        append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(program, global_load_b32(40, 100));
        append_inst(program, global_load_b32(41, 102));
        append_inst(program, global_load_b32(42, 108));
        const auto pc = program.size() * sizeof(uint32_t);
        if (field == WaitCounterKind::Load) {
          append_inst(program, sopp(64, count));
        } else {
          append_inst(program, s_wait_alu_vm_vsrc(count));
        }
        append_inst(program, s_wait_xcnt(0));
        append_inst(program, v_mov_b32(100, 0));
        append_gfx1250_ds_bpermute_b32(program, 52, 2, 104);
        append_gfx1250_ds_bpermute_b32(program, 53, 2, 106);
        append_inst(program, s_wait_alu_vm_vsrc(later));
        append_inst(program, s_wait_xcnt(0));
        append_inst(program, v_mov_b32(104, 0));
        append_inst(program, s_endpgm());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        TestCodeObject object(program);
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
        ASSERT_TRUE(report.complete) << report.analysis_error;
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
        if (count == 1) {
          const bool suggests_two =
              std::ranges::any_of(report.counter_underaccounting_diagnostics, [&](const auto &d) {
                return d.wait_section_offset == pc && d.counter == field &&
                       d.has_required_dependency && d.required_count == 2;
              });
          EXPECT_TRUE(suggests_two);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250PositiveSourceWaitAccountsForYoungerLdsUses) {
  for (const uint32_t later : {0u, 1u}) {
    SCOPED_TRACE(later);
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(program, global_store_b32(40, 100));
    append_inst(program, global_store_b32(41, 102));
    append_inst(program, global_store_b32(42, 104));
    append_inst(program, global_load_b32(52, 106));
    append_inst(program, s_wait_alu_vm_vsrc(2));
    append_inst(program, s_wait_xcnt(0));
    append_inst(program, v_mov_b32(102, 0));
    append_inst(program, sopp(64, 0)); // s_wait_loadcnt.
    append_gfx1250_ds_bpermute_b32(program, 52, 2, 116);
    append_gfx1250_ds_bpermute_b32(program, 53, 2, 118);
    append_inst(program, s_wait_alu_vm_vsrc(later));
    append_inst(program, s_wait_xcnt(0));
    append_inst(program, v_mov_b32(116, 0));
    append_inst(program, sopp(65, 0)); // s_wait_storecnt.
    append_inst(program, s_endpgm());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    // The younger returning requests need their full VGPR tuple allocated.
    const uint32_t rsrc1 = 7; // 128 VGPRs, covering v118.
    std::memcpy(image.data() + 0x100 + program.size() * sizeof(uint32_t) + 48, &rsrc1,
                sizeof(rsrc1));
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    // Both thresholds release the older LDS source. Only one is exact.
    EXPECT_EQ(report.counter_parity_exact, later == 1 ? 3u : 2u);
  }
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesKmcnt) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0.
  append_inst(program, s_mov_b32(8, 4));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesSamplecnt) {
  std::vector<uint32_t> program;
  append_inst(program, image_sample(4));
  append_inst(program, sopp(66, 0)); // s_wait_samplecnt 0.
  append_inst(program, v_mov_b32(8, 4));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesBvhcnt) {
  std::vector<uint32_t> program;
  append_inst(program, image_bvh_intersect_ray(4));
  append_inst(program, sopp(67, 0)); // s_wait_bvhcnt 0.
  append_inst(program, v_mov_b32(8, 4));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesExpcnt) {
  std::vector<uint32_t> program;
  append_inst(program, export_mrt0_v0());
  append_inst(program, sopp(68, 0)); // s_wait_expcnt 0.
  append_inst(program, s_mov_b64_exec_from_s0());

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityMatchesAsynccnt) {
  std::vector<uint32_t> program;
  append_global_load_async_to_lds_b32(program);
  append_inst(program, s_wait_asynccnt(0));
  append_inst(program, ds_load_b32(4, 12));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityMatchesTensorcnt) {
  std::vector<uint32_t> program;
  append_tensor_load_to_lds(program);
  append_inst(program, s_wait_tensorcnt(0));
  append_inst(program, ds_load_b32(4, 12));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesEmbeddedVmVsrc) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0)); // Uses v8 as the vector offset.
  append_inst(program, ds_param_load_with_waits(8, 15, 0));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesEmbeddedVaVdst) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, ds_param_load_with_waits(1, 0, 1));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesEmbeddedVinterpExpcnt) {
  std::vector<uint32_t> program;
  append_inst(program, ds_direct_load(1));
  append_inst(program, v_interp_p10_f32(2, 1, 0));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityAttributesImpliedVmVsrcToLoadcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0)); // Uses v8 as the vector offset.
  append_inst(program, sopp(64, 0));        // s_wait_loadcnt 0 also waits VM_VSRC.
  append_inst(program, v_mov_b32(8, 10));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityAttributesImpliedXcntToLoadcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0)); // Uses s[0:1] as the scalar address.
  append_inst(program, sopp(64, 0));        // s_wait_loadcnt 0 also waits VMEM X_CNT.
  append_inst(program, s_mov_b32(0, 128));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250CounterParityAttributesImpliedXcntToKmcnt) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0)); // Uses s[0:1] as the scalar address.
  append_inst(program, sopp(71, 0));      // s_wait_kmcnt 0 also waits SMEM X_CNT.
  append_inst(program, s_mov_b32(0, 128));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesStoreDataWar) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  append_inst(program, global_store_b32(10));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(10, 0));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesUncertainLoadOrderAtCfgMerge) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 7)); // s_cbranch_scc0 to the else path.
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(32, 6)); // s_branch to the join.
  append_inst(program, global_load_b32(1));
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0.
  append_inst(program, v_mov_b32(2, 0));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesLoopCarriedDsDependency) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(70, 0)); // Loop header: s_wait_dscnt 0.
  append_inst(program, v_mov_b32(1, 0));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(34, static_cast<uint16_t>(-5))); // Back to the loop header.
  append_inst(program, sopp(48, 0));                         // s_endpgm on the fallthrough path.

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityFollowsOriginalLoadsPastPartialWait) {
  for (uint32_t first_source : {4u, 6u}) {
    SCOPED_TRACE(first_source);
    for (const uint32_t second_count : {0u, 1u}) {
      SCOPED_TRACE(second_count);
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(4));
      append_inst(program, global_load_b32(5));
      append_inst(program, sopp(64, 0));                // s_wait_loadcnt 0.
      append_inst(program, v_mov_b32(7, first_source)); // v6 is independent of both loads.
      // A different wait group follows. Its partial value does not protect v5.
      append_inst(program, sopp(64, second_count));
      append_inst(program, v_mov_b32(8, 5));

      WaitcheckOptions options;
      options.check_counter_parity = true;
      TestCodeObject obj(program);
      const auto report = analyze_waitcnts(obj, rocjitsu::IsaFamily::Rdna4, options);
      ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
      const auto &fields = report.counter_underaccounting_diagnostics;
      const auto first = std::ranges::find_if(fields, [](const auto &field) {
        return field.wait_section_offset == 2 * sizeof(global_load_b32(4));
      });
      if (second_count == 0) {
        ASSERT_NE(first, fields.end());
        EXPECT_EQ(first->has_required_dependency, first_source == 4u);
        if (first_source == 4u) {
          EXPECT_EQ(first->required_count, 1u);
        }
      } else {
        EXPECT_EQ(first, fields.end());
        EXPECT_EQ(report.counter_parity_exact, 1u);
        EXPECT_EQ(report.counter_unmodeled_wait_observed, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250CounterParityUsesBankAtGuardedConsumer) {
  for (uint32_t consumer_bank : {0u, 1u, 2u}) {
    SCOPED_TRACE(consumer_bank);
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(4)); // v4 has one younger load.
    append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
    append_inst(program, global_load_b32(4)); // v260 is the youngest.
    append_inst(program, s_set_vgpr_msb(0));
    append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0.
    append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(consumer_bank, 0, 0, 0)));
    append_inst(program, v_mov_b32(8, 4));
    append_inst(program, s_endpgm());

    WaitcheckOptions options;
    options.check_counter_parity = true;
    TestCodeObject code_object(program);
    const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_fields_checked, 1u);
    if (consumer_bank == 1) {
      EXPECT_EQ(report.counter_parity_exact, 1u);
      EXPECT_EQ(report.counter_underaccounting_observed, 0u);
    } else {
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
      const auto &diag = report.counter_underaccounting_diagnostics.front();
      EXPECT_EQ(diag.has_required_dependency, consumer_bank == 0);
      if (consumer_bank == 0) {
        EXPECT_EQ(diag.required_count, 1u);
        EXPECT_EQ(diag.reg, (RegisterRef{RegClass::VGPR, 4, 1}));
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1201CounterParityAttributesDsDrainToSplitBarrierSignal) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 12));
  append_inst(program, sopp(70, 0));     // s_wait_dscnt 0.
  append_inst(program, v_mov_b32(8, 9)); // Independent work scheduled before the signal.
  program.push_back(0xBE804EC1u);        // s_barrier_signal -1.
  program.push_back(0xBF810000u);        // s_endpgm.

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201CounterParityAttributesAcquireFenceWaitBeforeGlobalInv) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(1));
  append_inst(program, ds_load_b32(0, 12));
  append_inst(program, ds_store_b32(13, 2));
  append_inst(program, sopp(72, 0));     // s_wait_loadcnt_dscnt 0.
  append_inst(program, v_mov_b32(8, 9)); // Independent work scheduled before the invalidate.
  append_inst(program, global_inv());
  append_inst(program, v_mov_b32(3, 1));
  append_inst(program, ds_load_b32(0, 12));
  program.push_back(0xBF810000u); // s_endpgm.

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 2u);
  EXPECT_EQ(report.counter_parity_exact, 2u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1250AcquireFenceKeepsZeroLoadCountAcrossIndependentWork) {
  for (bool separated : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(9, 0));
    append_inst(program, global_load_b32(10, 0));
    append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
    if (separated) {
      append_inst(program, v_mov_b32(16, 17));
    }
    auto invalidate = global_inv();
    invalidate[1] = 2u << 18; // SCOPE_DEV
    append_inst(program, invalidate);
    append_inst(program, v_mov_b32(12, 9));
    program.push_back(0xBFB00000u);

    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report =
        analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_fields_checked, 1u);
    EXPECT_EQ(report.counter_parity_exact, 1u);
    EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  }
}

TEST(WaitcheckTest, Gfx12StoreWaitAcknowledgesScopedWriteback) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned scope : {1u, 2u, 3u}) {
      auto wb = global_wb();
      wb[1] = scope << 18;
      auto inv = global_inv();
      inv[1] = scope << 18;
      auto store = global_store_b32(16);
      store.scope = scope;
      auto atomic = global_atomic_add_u32(16, 8, 124, true);
      atomic.scope = scope;

      const auto check = [&](auto next, bool should_match) {
        std::vector<uint32_t> program;
        append_inst(program, wb);
        append_inst(program, sopp(65, 0)); // s_wait_storecnt 0
        append_inst(program, v_mov_b32(20, 21));
        append_inst(program, next);
        append_inst(program, s_endpgm());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(TestCodeObject(program), arch, options);
        ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
        EXPECT_EQ(report.counter_parity_fields_checked, 1u);
        EXPECT_EQ(report.counter_parity_exact, should_match ? 1u : 0u);
        EXPECT_EQ(report.counter_unmodeled_wait_observed, should_match ? 0u : 1u);
      };

      // GFX120x only needs release writeback at system scope.
      const bool release = scope == 3 || (scope == 2 && arch == rocjitsu::IsaFamily::Cdna5);
      check(inv, release);
      check(store, release);
      check(atomic, release);
      auto flat_store = flat_store_b32(16);
      flat_store.scope = scope;
      check(flat_store, release);
      // flat_atomic_cmpswap_b32 v7, v[5:6], v[3:4] th:TH_ATOMIC_RETURN
      std::array<uint32_t, 3> flat_cas{0xEC0D007Cu, 0x01900007u | (scope << 18), 0x00000005u};
      check(flat_cas, release);
      flat_store.scope = scope ^ 1u;
      check(flat_store, false);
      auto flat_load = flat_load_b32(16);
      flat_load.scope = scope;
      check(flat_load, false);
      store.scope = scope ^ 1u;
      check(store, false);
      auto load = global_load_b32(16);
      load.scope = scope;
      check(load, false);
    }
  }
}

TEST(WaitcheckTest, Gfx12WritebackDoesNotJustifyAnotherStoreWait) {
  auto wb = global_wb();
  wb[1] = 3u << 18;
  auto inv = global_inv();
  inv[1] = 3u << 18;
  std::vector<uint32_t> program;
  append_inst(program, wb);
  append_inst(program, sopp(65, 0));
  append_inst(program, inv);
  append_inst(program, sopp(65, 0));
  append_inst(program, inv);
  append_inst(program, s_endpgm());

  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const auto report = analyze_waitcnts(TestCodeObject(program), arch, options);
    ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_fields_checked, 2u);
    EXPECT_EQ(report.counter_parity_exact, 1u);
    EXPECT_EQ(report.counter_unmodeled_wait_observed, 1u);
  }
}

TEST(WaitcheckTest, Gfx1250ReleaseWritebackDistinguishesWritesFromReads) {
  const auto run = [](rocjitsu::IsaFamily arch, unsigned scope, std::vector<uint32_t> program,
                      unsigned wanted) {
    append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
    append_inst(program, sopp(65, 0)); // s_wait_storecnt 0
    append_inst(program, sopp(70, 0)); // s_wait_dscnt 0
    append_inst(program, v_mov_b32(20, 21));
    auto wb = global_wb();
    wb[1] |= scope << 18;
    append_inst(program, wb);
    append_inst(program, s_endpgm());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, arch, options);
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.counter_parity_fields_checked, 3u);
    EXPECT_EQ(report.counter_parity_exact, wanted) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_unmodeled_wait_observed, 3u - wanted);
  };
  std::vector<uint32_t> store, returning_atomic, nonreturning_atomic, load, lds;
  append_inst(store, global_store_b32(16));
  append_inst(returning_atomic, global_atomic_add_u32(4, 8, 124, true));
  append_inst(nonreturning_atomic, global_atomic_add_u32(4));
  append_inst(load, global_load_b32(4));
  append_inst(lds, ds_store_b32(24, 28));
  for (unsigned scope : {2u, 3u}) {
    run(rocjitsu::IsaFamily::Cdna5, scope, store, 1);
    run(rocjitsu::IsaFamily::Cdna5, scope, returning_atomic, 1);
    run(rocjitsu::IsaFamily::Cdna5, scope, nonreturning_atomic, 1);
    run(rocjitsu::IsaFamily::Cdna5, scope, load, 0);
    run(rocjitsu::IsaFamily::Cdna5, scope, lds, 0);
    run(rocjitsu::IsaFamily::Cdna5, scope, {0xed0680fcu, 0u, 0x0002a800u}, 0); // scratch store
    run(rocjitsu::IsaFamily::Cdna5, scope, {}, 0);
  }
  run(rocjitsu::IsaFamily::Cdna5, 1, store, 0);
  run(rocjitsu::IsaFamily::Rdna4, 3, store, 0);
}

TEST(WaitcheckTest, Gfx1250AcquireInvalidateWaitOrdersFollowingGlobalRead) {
  const auto run = [](rocjitsu::IsaFamily arch, unsigned scope, bool store, bool earlier_drain,
                      bool omit_invalidate, unsigned expected_unmodeled) {
    std::vector<uint32_t> program;
    if (!omit_invalidate) {
      auto inv = global_inv();
      inv[1] |= scope << 18;
      append_inst(program, inv);
    }
    if (earlier_drain) {
      append_inst(program, sopp(64, 0));
      append_inst(program, v_mov_b32(0, 1));
    }
    append_inst(program, sopp(64, 0));
    append_inst(program, v_mov_b32(1, 0));
    if (store) {
      append_inst(program, global_store_b32(16));
    } else {
      append_inst(program, global_load_b32(16));
    }
    append_inst(program, s_endpgm());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, arch, options);
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.counter_unmodeled_wait_observed, expected_unmodeled)
        << diagnostic_summary(report);
  };
  run(rocjitsu::IsaFamily::Cdna5, 2, false, false, false, 0);
  run(rocjitsu::IsaFamily::Cdna5, 3, false, false, false, 0);
  run(rocjitsu::IsaFamily::Cdna5, 3, true, false, false, 1);
  run(rocjitsu::IsaFamily::Cdna5, 3, false, false, true, 1);
  run(rocjitsu::IsaFamily::Cdna5, 1, false, false, false, 1);
  run(rocjitsu::IsaFamily::Cdna5, 3, false, true, false, 2);
  run(rocjitsu::IsaFamily::Rdna4, 3, false, false, false, 1);
}

TEST(WaitcheckTest, Gfx1201CounterParityHandlesConsecutiveWaitsAcrossCfgLabel) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 6)); // Branch target is the second wait below.
  append_inst(program, global_load_b32(0));
  append_inst(program, ds_load_b32(1, 12));
  append_inst(program, sopp(70, 0)); // s_wait_dscnt 0.
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0 at a CFG label.
  append_inst(program, v_mov_b32(2, 0));
  append_inst(program, v_mov_b32(3, 1));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 2u);
  EXPECT_EQ(report.counter_parity_exact, 2u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
}

TEST(WaitcheckTest, RepeatedFullWaitAcrossLabelKeepsTheOtherIncomingPath) {
  for (const uint32_t later_count : {0u, 1u}) {
    SCOPED_TRACE(later_count);
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(0));
    append_inst(program, ds_load_b32(1, 12));
    append_inst(program, sopp(33, 2)); // An alternate path enters at the second LOAD wait.
    const auto first = program.size() * sizeof(uint32_t);
    append_inst(program, sopp(70, 0)); // s_wait_dscnt 0
    append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
    append_inst(program, sopp(64, later_count));
    append_inst(program, v_mov_b32(2, 0));
    append_inst(program, v_mov_b32(3, 1));

    WaitcheckOptions options;
    options.check_counter_parity = true;
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    // The alternate path skips the DS drain. A partial second wait also
    // leaves the load pending on that path.
    EXPECT_EQ(report.diagnostics.size(), later_count == 0 ? 1u : 2u) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_indeterminate_groups, later_count == 0 ? 0u : 1u);
    if (later_count == 0) {
      EXPECT_EQ(report.counter_parity_fields_checked, 3u);
      EXPECT_EQ(report.counter_parity_exact, 2u);
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
      const auto &row = report.counter_underaccounting_diagnostics.front();
      EXPECT_FALSE(row.has_required_dependency);
      EXPECT_EQ(row.wait_section_offset, first);
      EXPECT_EQ(row.counter, WaitCounterKind::Load);
    }
  }
}

TEST(WaitcheckTest, RepeatedTranslationDrainsCanBeJointlyNecessary) {
  for (const bool wait : {false, true}) {
    std::vector<uint32_t> words;
    append_inst(words, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
    append_inst(words, sopp(34, 4)); // Jump to the second wait, skipping the store.
    words.insert(words.end(), {0xee068000u, 0x00800000u, 0u}); // global_store_b32 v0, v1, s[0:1]
    words.insert(words.end(), 2, wait ? 0xbfc50000u : 0xbf800000u); // s_wait_xcnt 0 or s_nop 0
    words.push_back(0x7e000282u); // v_mov_b32 v0, 2 overwrites the address.
    append_inst(words, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
    if (wait) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      EXPECT_EQ(report.counter_unmodeled_wait_observed, 2u);
    } else {
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::X);
    }
  }
}

TEST(WaitcheckTest, Gfx1150CounterParityMatchesPartialLoopCarriedDsDependency) {
  std::vector<uint32_t> program;
  append_gfx1150_s_waitcnt_lgkmcnt_1(program); // 0x00 loop header.
  program.push_back(0x7E040300u);              // 0x04: v_mov_b32_e32 v2, v0.
  program.push_back(0xD8D80000u);              // 0x08: ds_load_b32 v0, v4.
  program.push_back(0x00000004u);
  program.push_back(0xD8340000u); // 0x10: ds_store_b32 v4, v2.
  program.push_back(0x00000204u);
  program.push_back(0xBFA0FFF9u); // 0x18: s_branch to loop header.

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_gfx12_with_vgpr_allocation(
      program, EF_AMDGPU_MACH_AMDGCN_GFX1150, rocjitsu::IsaFamily::Rdna3_5, false, 32, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  if (!report.counter_underaccounting_diagnostics.empty()) {
    ADD_FAILURE() << report.counter_underaccounting_diagnostics.front().message << " from "
                  << report.counter_underaccounting_diagnostics.front().producer_instruction;
  }
}

// Reduced final ISA from a gfx1150 PyTorch CK kernel.  The compiler-emitted
// vmcnt(2) is one step stronger than the vmcnt(3) required before the VOPD
// reads v[24:25].  Keep the encoded instruction stream here so parity remains
// anchored to the artifact rather than to an assembler or a synthetic opcode.
TEST(WaitcheckTest, Gfx1150CounterParityCapturesConservativeScratchClauseWait) {
  const std::vector<uint32_t> program = {
      0xBF850003u,              // s_clause 0x3.
      0xDC5D0640u, 0x187C0000u, // scratch_load_b128 v[24:27].
      0xDC5D0650u, 0x1C7C0000u, // scratch_load_b128 v[28:31].
      0xDC5D0040u, 0x007C0000u, // scratch_load_b128 v[0:3].
      0xDC5D0050u, 0x047C0000u, // scratch_load_b128 v[4:7].
      0xBF890BF7u,              // s_waitcnt vmcnt(2).
      0xCA100118u, 0x10100119u, // v_dual_mov_b32 v16, v24 :: v17, v25.
      0xBF810000u,              // s_endpgm.
  };

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_gfx12_with_vgpr_allocation(
      program, EF_AMDGPU_MACH_AMDGCN_GFX1150, rocjitsu::IsaFamily::Rdna3_5, false, 32, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 0u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_EQ(diag.counter, WaitCounterKind::Load);
  EXPECT_EQ(diag.emitted_count, 2u);
  EXPECT_EQ(diag.required_count, 3u);
  EXPECT_TRUE(diag.has_required_dependency);
  EXPECT_EQ(diag.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diag.reg, (RegisterRef{RegClass::VGPR, 24, 1}));
  EXPECT_EQ(diag.wait_section_offset, 36u);
  EXPECT_EQ(diag.consumer_section_offset, 40u);
  EXPECT_EQ(diag.producer_section_offset, 4u);
}

TEST(WaitcheckTest, Gfx1150CounterParityChecksTheGuardOfAConditionalScratchResult) {
  for (const bool bypass_producer_consumer : {false, true}) {
    SCOPED_TRACE(bypass_producer_consumer);
    const std::vector<uint32_t> words{
        0xbe8300c1, // s_mov_b32 s3, -1
        0xbf068004, // s_cmp_eq_u32 s4, 0
        0xbfa20007, // s_cbranch_scc1 join
        0xdc5d004c,
        0x297c0000, // scratch_load_b128 v[41:44], off, off offset:76
        0xdc51008c,
        0x527c0000, // scratch_load_b32 v82, off, off offset:140
        bypass_producer_consumer ? 0xbe830080u : 0xbe8300c1u, // s_mov_b32 s3, 0 or -1
        0xbfa00001,                                           // s_branch join
        0xbf800000,                                           // unreachable s_nop 0
        0x8b6a037e,                                           // join: s_and_b32 vcc_lo, exec_lo, s3
        0xbfa30004,                                           // s_cbranch_vccz done
        0xbf8903f7,                                           // s_waitcnt vmcnt(0)
        0xbf870193,                                           // s_delay_alu
        0xca100080,
        0x2c580080, // v_dual_mov_b32 v44, 0 :: v89, 0
        0xbfb00000, // done: s_endpgm
    };
    const auto elf =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
    AmdGpuCodeObject object(elf.data(), elf.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report =
        analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
    const bool has_scratch_dependency =
        std::ranges::any_of(report.counter_underaccounting_diagnostics, [](const auto &diagnostic) {
          return diagnostic.counter == WaitCounterKind::Load &&
                 diagnostic.has_required_dependency && diagnostic.producer_section_offset == 12 &&
                 diagnostic.reg.index == 44 && diagnostic.required_count == 1;
        });
    EXPECT_EQ(has_scratch_dependency, !bypass_producer_consumer) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx11ChecksGuardedScratchInOrdinaryAndParity) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150}}) {
    for (const bool split_wait_block : {false, true}) {
      for (const bool open_guard : {false, true}) {
        for (const uint32_t threshold : {0u, 63u}) {
          SCOPED_TRACE(testing::Message() << machine << '/' << split_wait_block << '/' << open_guard
                                          << '/' << threshold);
          std::vector<uint32_t> words{
              0xbf068004, // s_cmp_eq_u32 s4, 0
              0xbfa20006, // s_cbranch_scc1 consumer
              0xdc51004c,
              0x2a7c0000,                             // scratch_load_b32 v42, off, off offset:76
              open_guard ? 0xbe8300c1u : 0xbe830080u, // s_mov_b32 s3, -1 or 0
          };
          if (split_wait_block) {
            ++words[1];
            words.push_back(0xbfa00000); // s_branch wait
          }
          const uint64_t wait = words.size() * 4;
          words.insert(words.end(), {0xbf8903f7u | (threshold << 10), // s_waitcnt vmcnt(N)
                                     0x8b6a037e,   // s_and_b32 vcc_lo, exec_lo, s3
                                     0xbfa30001,   // s_cbranch_vccz end
                                     0x7e02032a,   // v_mov_b32_e32 v1, v42
                                     0xbfb00000}); // end: s_endpgm
          const auto elf = waitcheck_test::make_gfx_code_object(words, machine, true);
          AmdGpuCodeObject object(elf.data(), elf.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts_for_kernel(object, arch, 0, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          const bool missing = std::ranges::any_of(report.diagnostics, [](const auto &d) {
            return d.counter == WaitCounterKind::Load && d.reg.index == 42 &&
                   d.producer_section_offset == 8 && d.required_count == 0;
          });
          EXPECT_EQ(missing, open_guard && threshold == 63) << diagnostic_summary(report);
          if (threshold == 0) {
            EXPECT_EQ(report.counter_parity_exact, open_guard ? 1u : 0u);
            const bool unattributed =
                std::ranges::any_of(report.counter_underaccounting_diagnostics, [&](const auto &d) {
                  return d.wait_section_offset == wait && d.counter == WaitCounterKind::Load &&
                         d.required_count == 63 && !d.has_required_dependency;
                });
            EXPECT_EQ(unattributed, !open_guard);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11GuardedScratchResolvesAdjacentRelativeScalarWrite) {
  enum class M0 { Disjoint, Aliases, Unknown, Mixed, BranchBypassesLiteral };
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150}}) {
    for (const auto offset :
         {M0::Disjoint, M0::Aliases, M0::Unknown, M0::Mixed, M0::BranchBypassesLiteral}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(static_cast<unsigned>(offset));
      for (const uint32_t count : {0u, 63u}) {
        SCOPED_TRACE(count);
        std::vector<uint32_t> code{0xbefe0081, 0xbf068004, 0xbfa20000};
        const auto producer = code.size() * sizeof(uint32_t);
        code.insert(code.end(), {0xdc51004c, 0x2a7c0000, 0xbe830080}); // scratch v42, s3=0.
        if (offset == M0::Mixed) {
          code.insert(code.end(), {
                                      0xbf068005, // s_cmp_eq_u32 s5, 0
                                      0xbfa20002, // s_cbranch_scc1 second
                                      0xbefd0080, // s_mov_b32 m0, 0
                                      0xbfa00001, // s_branch join
                                      0xbefd0081, // second: s_mov_b32 m0, 1
                                  });
        } else if (offset == M0::BranchBypassesLiteral) {
          code.insert(code.end(), {
                                      0xbefd0081, // s_mov_b32 m0, 1
                                      0xbf068005, // s_cmp_eq_u32 s5, 0
                                      0xbfa20001, // s_cbranch_scc1 join
                                      0xbefd0080, // s_mov_b32 m0, 0
                                  });
        } else {
          const uint32_t source = offset == M0::Unknown ? 5 : offset == M0::Disjoint ? 128 : 129;
          code.push_back(0xbefd0000u | source); // s_mov_b32 m0, s5/0/1
        }
        code.push_back(0xbe8242c1); // join: s_movreld_b32 s2, -1
        const auto wait = code.size() * sizeof(uint32_t);
        code.insert(code.end(), {0xbf8903f7u | (count << 10), 0x8b6a037e, 0xbfa30002, 0xd760000a,
                                 0x0201012a, 0xbfb00000});
        const auto consumer = wait + 3 * sizeof(uint32_t);
        code[2] |= static_cast<uint32_t>(consumer / sizeof(uint32_t) - 3);
        const auto bytes = waitcheck_test::make_gfx_code_object(code, machine, true);
        const AmdGpuCodeObject object(bytes.data(), bytes.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts_for_kernel(object, arch, 0, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool can_warn = offset != M0::Disjoint;
        ASSERT_EQ(report.diagnostics_observed, can_warn && count != 0 ? 1u : 0u)
            << diagnostic_summary(report);
        if (report.diagnostics_observed) {
          const auto &diagnostic = report.diagnostics.front();
          EXPECT_EQ(diagnostic.producer_section_offset, producer);
          EXPECT_EQ(diagnostic.section_offset, consumer);
          EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 42, 1}));
          EXPECT_EQ(diagnostic.counter, WaitCounterKind::Load);
          EXPECT_EQ(diagnostic.required_count, 0u);
        }
        if (count == 0 && !can_warn) {
          const auto &rows = report.counter_underaccounting_diagnostics;
          const auto field = std::ranges::find_if(rows, [&](const auto &row) {
            return row.counter == WaitCounterKind::Load && row.wait_section_offset == wait;
          });
          ASSERT_NE(field, rows.end());
          EXPECT_FALSE(field->has_required_dependency);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11GuardedScratchKeepsScalarFullDrainProof) {
  constexpr uint32_t kPrefixInstructions = 9600;
  const std::vector<uint32_t> prefix = [] {
    std::vector<uint32_t> words{0xbe8300c1, 0xbefe0081}; // s3 = -1, exec_lo = 1.
    std::vector<size_t> to_prefix;
    // The scalar search merges these routes; the lane search keeps each mask.
    for (uint32_t lane = 1; lane < 32; ++lane) {
      words.insert(words.end(), {0xbf068000u | (lane + 128) << 8, // s_cmp_eq_u32 s0, lane.
                                 0xbfa10003,                      // s_cbranch_scc0 next.
                                 0xbefe00ff, 1u << lane});        // s_mov_b32 exec_lo, mask.
      to_prefix.push_back(words.size());
      words.push_back(0xbfa00000); // s_branch prefix.
    }
    for (const size_t branch : to_prefix) {
      words[branch] |= static_cast<uint32_t>(words.size() - branch - 1);
    }
    words.insert(words.end(), kPrefixInstructions, 0xbf800000); // s_nop 0.
    return words;
  }();

  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150}}) {
    for (const uint32_t threshold : {0u, 63u}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << threshold);
      auto words = prefix;
      words.insert(words.end(), {0xbf068004, 0xbfa10002}); // If s4 == 0, issue the scratch load.
      const uint64_t producer = words.size() * 4;
      words.insert(words.end(), {0xdc510004, 0x087c0000, // scratch_load_b32 v8, off, off offset:4.
                                 0xbf068004, 0xbfa10001, // The same arm executes the full drain.
                                 0xbf8903f7u | (threshold << 10), 0x8b6a037e,
                                 0xbfa30001}); // VCC mask and branch to s_endpgm.
      const uint64_t consumer = words.size() * 4;
      words.insert(words.end(), {0x7e120308, 0xbfb00000}); // v_mov_b32 v9, v8; s_endpgm.
      const auto elf = waitcheck_test::make_gfx_code_object(words, machine, true);
      AmdGpuCodeObject object(elf.data(), elf.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics_observed, threshold == 63 ? 1u : 0u)
          << diagnostic_summary(report);
      if (threshold == 63 && !report.diagnostics.empty()) {
        const auto &diagnostic = report.diagnostics.front();
        EXPECT_EQ(diagnostic.counter, WaitCounterKind::Load);
        EXPECT_EQ(diagnostic.producer_section_offset, producer);
        EXPECT_EQ(diagnostic.section_offset, consumer);
        EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 8, 1}));
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11GuardedScratchKeepsVccAcrossRelativeSgprWrite) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150}}) {
    for (const uint32_t offset : {0u, 104u}) {
      for (const uint32_t count : {0u, 63u}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << offset << '/' << count);
        const std::vector<uint32_t> words{
            0xbefe0081, 0xbe8300c1,
            0x8b6a037e, 0xbfa3000d, // Guarded scratch CFG.
            0xbf068004, 0xbfa20009, // Bypass the scratch load.
            0xdc51004c, 0x2a7c0000, // scratch_load_b32 v42.
            0xbe830080, 0xbf8903f7 | (count << 10),
            0x8b6a037e, // Capture VCC=0.
            0xbefd00ff, offset,
            0xbe8242c1, // Index s2 or VCC_LO.
            0xbfa30002, 0xd760000a,
            0x0201012a, 0xbfb00000 // Branch, read v42, exit.
        };
        const auto elf = waitcheck_test::make_gfx_code_object(words, machine, true);
        AmdGpuCodeObject object(elf.data(), elf.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts_for_kernel(object, arch, 0, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        ASSERT_EQ(report.diagnostics_observed, offset == 104 && count == 63 ? 1u : 0u)
            << diagnostic_summary(report);
        if (report.diagnostics_observed) {
          const auto &diagnostic = report.diagnostics.front();
          EXPECT_EQ(diagnostic.producer_section_offset, 0x18u);
          EXPECT_EQ(diagnostic.section_offset, 0x3cu);
          EXPECT_EQ(diagnostic.required_count, 0u);
        }
        if (offset == 0 && count == 0) {
          const auto &rows = report.counter_underaccounting_diagnostics;
          const auto field = std::ranges::find_if(rows, [](const auto &row) {
            return row.counter == WaitCounterKind::Load && row.wait_section_offset == 0x24u;
          });
          ASSERT_NE(field, rows.end());
          EXPECT_FALSE(field->has_required_dependency);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1150CounterParityRetainsStrongerCyclicWaitDependency) {
  std::vector<uint32_t> program;
  program.push_back(0xBF89FC07u); // 0x00 loop header: s_waitcnt lgkmcnt(0).
  program.push_back(0x7E040300u); // 0x04: v_mov_b32_e32 v2, v0.
  program.push_back(0xD8D80000u); // 0x08: ds_load_b32 v0, v4.
  program.push_back(0x00000004u);
  program.push_back(0xD8340000u); // 0x10: ds_store_b32 v4, v2.
  program.push_back(0x00000204u);
  program.push_back(0xBFA0FFF9u); // 0x18: s_branch to loop header.

  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_gfx12_with_vgpr_allocation(
      program, EF_AMDGPU_MACH_AMDGCN_GFX1150, rocjitsu::IsaFamily::Rdna3_5, false, 32, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 0u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diagnostic = report.counter_underaccounting_diagnostics.front();
  EXPECT_TRUE(diagnostic.has_required_dependency);
  EXPECT_EQ(diagnostic.producer_section_offset, 8u);
  EXPECT_EQ(diagnostic.consumer_section_offset, 4u);
  EXPECT_EQ(diagnostic.required_count, 1u);
  EXPECT_NE(diagnostic.message.find("loop-carried"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201CounterParityMatchesSaturatedCounterAge) {
  std::vector<uint32_t> program;
  append_global_loads(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, sopp(64, kOverflowRequiredCount)); // s_wait_loadcnt 39.
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  TestCodeObject code_object(program);
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950DoesNotTrackGfx12VmVsrcSourceOverwrite) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_v_mov_b32_v8_v10(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250GlobalLoadWithSaddrUsesSingleVaddrRegister) {
  std::vector<uint32_t> program;
  append_global_load_b64_v8_v7_s0_offset16(program);
  append_global_load_b128_v2_v7_s0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, AcceptsWaitXcntZeroBeforeVmemSourceOverwriteOnGfx1250) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_wait_xcnt_0());
  append_inst(program, v_mov_b32(8, 10));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250CodeObjectTracksXcntInNormalMode) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, v_mov_b32(8, 10));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeExecOverwriteAfterVmemLoad) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_or_b32_exec_lo(18));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::EXEC, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeImplicitCmpxExecDef) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  // v_cmpx_ne_u16_e32 0, v1.h implicitly defines EXEC.
  append_inst(program, 0x7D7B0280u);

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::EXEC, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeExecOverwriteAfterVmemStore) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(4));
  append_inst(program, s_or_b32_exec_lo(29));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::EXEC, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeSmemBaseOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, s_mov_b32(0, 128));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250AcceptsXcntZeroBeforeSmemBaseOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, s_wait_xcnt(0));
  append_inst(program, s_mov_b32(0, 128));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250TranslationAdmissionPreservesOnlyTheYoungerSources) {
  for (const bool store_first : {false, true}) {
    for (const unsigned intervening : {60u, 61u, 62u}) {
      for (const bool wait_load : {false, true}) {
        SCOPED_TRACE(testing::Message() << store_first << '/' << intervening << '/' << wait_load);
        std::vector<uint32_t> words;
        append_inst(words, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
        words.push_back(0xbefe0081u); // s_mov_b32 exec_lo, 1
        if (store_first) {
          append_inst(words, global_store_b32(6, 8));
        }
        append_inst(words, global_load_b32(3, 12, 2));
        if (!store_first) {
          append_inst(words, global_store_b32(6, 8));
        }
        for (unsigned i = 0; i < intervening; ++i) {
          if (i % 2 == 0) {
            append_inst(words, global_store_b32(16, 10, 4));
          } else {
            auto load = flat_load_b32(32 + i / 2);
            load.vaddr = 24;
            append_inst(words, load);
          }
        }
        append_inst(words, sopp(64, wait_load ? 0 : 63));
        append_inst(words, global_load_b32(12, 20, 6));
        append_inst(words, v_mov_b32(8, 28));
        const auto report = analyze_gfx1250_normal(words);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        const bool outstanding = !store_first && intervening < 62;
        ASSERT_EQ(report.diagnostics.size(), outstanding) << diagnostic_summary(report);
        if (outstanding) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250PartialXcntRetiresOldestVmemTranslation) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, global_load_b32(1, 10));
  append_inst(program, s_wait_xcnt(1));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250PartialXcntKeepsYoungestVmemTranslation) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, global_load_b32(1, 10));
  append_inst(program, s_wait_xcnt(1));
  append_inst(program, v_mov_b32(10, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 10, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250NonzeroXcntCannotRetireSmemTranslation) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, s_load_b32(5, 4));
  append_inst(program, s_wait_xcnt(1));
  append_inst(program, s_mov_b32(0, 128));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250SmemAfterVmemImplicitlyDrainsVmemXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250VmemAfterSmemImplicitlyDrainsSmemXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(12, 0));
  append_inst(program, global_load_b32(0, 8, 4));
  append_inst(program, s_mov_b32(0, 128));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250LoadcntWaitAlsoRetiresVmemLoadXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250LoadcntWaitDoesNotRetireVmemStoreXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(4, 8));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
}

TEST(WaitcheckTest, Gfx1250FlatScratchTranslationFollowsItsPrimaryCounter) {
  const std::vector<uint32_t> scratch{
      0xd71f0001u, 0x020100c1u, // v_mbcnt_lo_u32_b32 v1, -1, 0
      0x30060294u,              // v_lshlrev_b32_e32 v3, 20, v1
      0x7e040284u,              // v_mov_b32_e32 v2, 4
      0x500804e6u,              // v_add_nc_u64_e32 v[4:5], src_flat_scratch_base_lo, v[2:3]
  };
  const auto check = [&](const std::vector<uint32_t> &prefix, const std::vector<uint32_t> &address,
                         const std::vector<uint32_t> &suffix, bool store, uint32_t wait,
                         bool expect_x, unsigned first_address_vgpr = 4) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
    code.insert(code.end(), prefix.begin(), prefix.end());
    code.insert(code.end(), address.begin(), address.end());
    code.insert(code.end(), suffix.begin(), suffix.end());
    const size_t producer = code.size() * sizeof(uint32_t);
    if (store) {
      code.insert(code.end(), {0xec06807cu, 0x04000000u, 0x00000004u}); // flat_store_b32 v[4:5], v8
    } else {
      code.insert(code.end(),
                  {0xec05007cu, 0x00000008u, first_address_vgpr}); // flat_load_b32 v8, v[4:5]
    }
    if (wait) {
      code.push_back(wait);
    }
    const size_t consumer = code.size() * sizeof(uint32_t);
    code.push_back(0x7e080280u); // v_mov_b32_e32 v4, 0
    append_inst(code, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, /*wave32=*/true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &diagnostic) {
                                    return diagnostic.counter == WaitCounterKind::X &&
                                           diagnostic.producer_section_offset == producer &&
                                           diagnostic.section_offset == consumer;
                                  }),
              expect_x)
        << diagnostic_summary(report);
  };
  constexpr uint32_t load_zero = 0xbfc00000u, store_zero = 0xbfc10000u;
  check({}, scratch, {}, false, load_zero, false);
  check({}, scratch, {}, true, store_zero, false);
  check({}, scratch, {}, false, 0, true);
  check({}, scratch, {}, false, store_zero, true);
  check({}, scratch, {}, true, load_zero, true);
  check({}, scratch, {}, false, load_zero, true, 3); // v4 is the low result, used as a high tag
  for (bool shift_in_y : {false, true}) {
    // Extended VOPD3 shifts in native gfx1250 PyTorch complex math kernels.
    auto address = scratch;
    address.erase(address.begin() + 2);
    const std::array<uint32_t, 3> shift =
        shift_in_y ? std::array<uint32_t, 3>{0xcf551090, 0x00020094, 0x03000100}
                   : std::array<uint32_t, 3>{0xcf455094, 0x00010090, 0x00000203};
    address.insert(address.begin() + 2, shift.begin(), shift.end());
    check({}, address, {}, false, load_zero, false);
    check({}, address, {}, true, store_zero, false);
    check({}, address, {}, false, store_zero, true);
    auto modified = address;
    modified[3] |= 1u << (shift_in_y ? 12 : 9);
    check({}, modified, {}, false, load_zero, true);
    auto wrong_count = address;
    ++wrong_count[shift_in_y ? 3 : 2];
    check({}, wrong_count, {}, false, load_zero, true);
    auto wrong_word = address;
    wrong_word[4] ^= 2u << (shift_in_y ? 24 : 0);
    check({}, wrong_word, {}, false, load_zero, true);
    auto uninitialized_lane = address;
    uninitialized_lane.insert(uninitialized_lane.begin() + 5,
                              0xbefe00c1u); // widen EXEC after shift
    check({}, uninitialized_lane, {}, false, load_zero, true);
  }
  const auto offset_with_masks = [&](std::vector<uint32_t> masks) {
    auto address = scratch;
    address.insert(address.end() - 1, masks.begin(), masks.end());
    return address;
  };
  // Save the incoming EXEC, narrow it, then restore lanes using a mask derived
  // from the same incoming EXEC. The prologue initialized every returning lane.
  check({}, offset_with_masks({0xbe8a007eu, 0xbe8b2009u, 0xbe8c300bu, 0x8c7e0b7eu}), {}, false,
        load_zero, false);
  check({}, offset_with_masks({0xbe8a007eu, 0xbe8b2009u, 0xbefe000au}), {}, false, load_zero,
        false);
  // A caller-supplied mask can introduce previously inactive lanes.
  check({}, offset_with_masks({0xbe8a007eu, 0xbe8b2009u, 0x8c0b090bu, 0x8c7e0b7eu}), {}, false,
        load_zero, true);
  check({}, offset_with_masks({0xbe8a007eu, 0xbe8b2009u, 0xbe8a00c1u, 0xbefe000au}), {}, false,
        load_zero, true);
  check({}, offset_with_masks({0xbe8b2009u, 0x7e060282u, 0x8c7e0b7eu}), {}, false, load_zero, true);
  // The incoming mask may also cover the completed address pair itself.
  check({}, scratch, {0xbe8a007eu, 0xbe8b2009u, 0xbefe000au}, false, load_zero, false);
  check({}, scratch, {0xbe8a007eu, 0xbe8b2009u, 0xbefe0009u}, false, load_zero, true);
  check({}, scratch, {0xbe8b2009u, 0x7e0a0282u, 0x8c7e0b7eu}, false, load_zero, true);
  // The shift itself may execute after divergence. A saved mask from its
  // current region can restore its own lanes, a mask saved before it can add others.
  const std::vector<uint32_t> narrowed{0xbe8a007eu, 0xbe8b2009u};
  check(narrowed, offset_with_masks({0xbe8c007eu, 0xbe8d2009u, 0xbefe000cu}), {}, false, load_zero,
        false);
  check(narrowed, offset_with_masks({0xbe8c007eu, 0xbe8d2009u, 0xbefe000au}), {}, false, load_zero,
        true);
  // Preserve a mask saved before this writer when no intervening instruction
  // changed EXEC. A pre-narrowing mask and a clobbered SGPR remain unknown.
  auto saved_before_shift = scratch;
  saved_before_shift.insert(saved_before_shift.begin() + 2, 0xbe8c007eu);
  saved_before_shift.insert(saved_before_shift.end() - 1, {0x7d940480u, 0x8d0b0c7eu, 0x8c7e0b7eu});
  check(narrowed, saved_before_shift, {}, false, load_zero, false);
  auto clobbered_save = saved_before_shift;
  clobbered_save.insert(clobbered_save.begin() + 3, 0xbe8c00c1u);
  check(narrowed, clobbered_save, {}, false, load_zero, true);
  // The call returns past a branch over its body. Certify v3 only when
  // every returning path preserves that dword and the incoming lane set.
  const auto through_call = [&](std::uint32_t body, bool hazard) {
    auto address = scratch;
    const std::array<std::uint32_t, 4> helper{
        build_s_call_b64(30, 1, rocjitsu::IsaFamily::Cdna5).value(), 0xbfa00002u, body,
        0xbe80481eu};
    address.insert(address.end() - 1, helper.begin(), helper.end());
    check({}, address, {}, false, load_zero, hazard);
  };
  through_call(0x7e0c0280u, false); // v_mov_b32 v6, 0
  through_call(0x7e060280u, true);  // v_mov_b32 v3, 0
  through_call(0xbefe00c1u, true);  // s_mov_b32 exec_lo, -1
  // In wave32 a write to EXEC_HI does not modify the mask that issues VALU.
  check({}, offset_with_masks({0xbe8a007eu, 0xbefe0082u, 0xbeff000au}), {}, false, load_zero, true);
  check({}, offset_with_masks({0xbe8a007eu, 0xbeff0082u, 0xbefe000au}), {}, false, load_zero,
        false);
  check({}, offset_with_masks({0xbeff0082u, 0xbe8b007fu, 0xbefe000bu}), {}, false, load_zero, true);
  check({}, offset_with_masks({0xbe8a007eu, 0xbe8a0182u, 0xbefe000au}), {}, false, load_zero, true);
  // An AND sourced from EXEC_HI can enable low lanes that missed the shift.
  check({0xbeff0082u}, offset_with_masks({0x8b7ec17fu}), {}, false, load_zero, true);
  check({0xbeff0082u}, offset_with_masks({0x8b7ec17eu}), {}, false, load_zero, false);
  // Both arms construct private addresses. The restored lanes may keep
  // either definition; an opaque address word blocks that conclusion.
  auto arm = scratch;
  arm.insert(arm.end() - 1, 0xbe890082u); // s_mov_b32 s9, 2
  arm.insert(arm.end(), {0xbe8a2009u, 0xbfa50001u, 0x500804e6u, 0x8c7e0a7eu});
  check({}, arm, {}, false, load_zero, false);
  check({}, arm, {}, false, 0xbfc00001u, true);
  auto opaque = arm;
  opaque[opaque.size() - 2] = 0x7e0a020fu; // v_mov_b32 v5, s15
  check({}, opaque, {}, false, load_zero, true);
  // The b64 result replaces its address pair in active lanes. Only the
  // complement of those same lanes may keep the older address.
  arm.push_back(0x8b7e817eu); // s_and_b32 exec_lo, exec_lo, 1
  arm.insert(arm.end(), {0xec05407cu, 0x00000004u, 0x00000004u, load_zero, 0xbfc50000u});
  check({}, arm, {0x8c7e807eu, 0xbe8b300au}, false, load_zero, false);
  check({}, arm, {0x8b7e817eu}, false, load_zero, true);
  auto unknown_high = scratch;
  unknown_high[2] = 0x7e06020fu; // v_mov_b32_e32 v3, s15
  check({}, unknown_high, {}, false, load_zero, true);
  check({}, scratch, {0x8b7e817eu}, false, load_zero, false); // narrow EXEC after address
  check({}, scratch, {0x7e080280u}, false, load_zero, false); // low word cannot change the aperture
  check({}, scratch, {0x7e0a0282u}, false, load_zero, true);  // overwrite high word with LDS tag
  check({0x7e0a0282u, 0xbf068009u, 0xbfa20005u}, scratch, {}, false, load_zero, true);
  check({0x7e0a0282u, 0xbefe0080u}, scratch, {0xbefe0081u}, false, load_zero, true);
}

TEST(WaitcheckTest, Gfx1250PrivateToFlatCompilerLoweringsExcludeTheLdsAperture) {
  // LLVM private-to-flat addrspacecast, using SelectionDAG or GlobalISel.
  const std::vector<uint32_t> sdag{
      0xd71f0000, 0x020100c1, // v_mbcnt_lo_u32_b32 v0, -1, 0
      0xca220002, 0x00000094, // v_dual_mov_b32 v0, s2 :: v_dual_lshlrev_b32 v1, 20, v0
      0x500000e6,             // v_add_nc_u64_e32 v[0:1], src_flat_scratch_base_lo, v[0:1]
  };
  const std::vector<uint32_t> gisel{
      0x7e003ae6,             // v_mov_b64_e32 v[0:1], src_flat_scratch_base_lo
      0xd71f0002, 0x020100c1, // v_mbcnt_lo_u32_b32 v2, -1, 0
      0x30040494,             // v_lshlrev_b32_e32 v2, 20, v2
      0xd7006a00, 0x02020002, // v_add_co_u32 v0, vcc_lo, s2, v0
      0xd5207c01, 0x01aa0302, // v_add_co_ci_u32_e64 v1, null, v2, v1, vcc_lo
  };
  const auto check = [&](const std::vector<uint32_t> &address, std::initializer_list<uint32_t> mask,
                         unsigned load_wait, bool expect_x) {
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
    program.insert(program.end(), address.begin(), address.end());
    program.insert(program.end(), mask.begin(), mask.end());
    const size_t producer = program.size() * sizeof(uint32_t);
    program.insert(program.end(), {0xec05007c, 0x000c0000, 0}); // flat_load_b32 v0, v[0:1]
    append_inst(program, sopp(64, load_wait));
    const size_t consumer = program.size() * sizeof(uint32_t);
    program.push_back(0x7e020280); // v_mov_b32_e32 v1, 0
    append_inst(program, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &d) {
                                    return d.counter == WaitCounterKind::X &&
                                           d.producer_section_offset == producer &&
                                           d.section_offset == consumer;
                                  }),
              expect_x)
        << diagnostic_summary(report);
  };
  check(sdag, {}, 0, false);
  check(gisel, {}, 0, false);
  check(sdag, {0xca520280, 0x01000080}, 0, false);  // CNDMASK of zero vs scratch high in X
  check(gisel, {0xca520080, 0x00000280}, 0, false); // CNDMASK of zero vs scratch high in Y
  check(sdag, {0xca520282, 0x01000080}, 0, true);   // X may select high word 2
  check(gisel, {0xca520080, 0x00000282}, 0, true);  // Y may select high word 2
  check(gisel, {0x7e020282}, 0, true);              // Clobbered high word
  check(gisel, {}, 1, true);                        // The primary counter still needs zero
  auto wrong_shift = sdag;
  wrong_shift[3] = 0x00000093; // Shift by 19 is outside the matched compiler form
  check(wrong_shift, {}, 0, true);
  auto unknown_base = gisel;
  unknown_base[0] = 0x7e003a14; // v_mov_b64_e32 v[0:1], s[20:21]
  check(unknown_base, {}, 0, true);
  auto unknown_offset = gisel;
  unknown_offset[7] = 0x01aa0303; // Carry-add reads v3 instead of the proven v2
  check(unknown_offset, {}, 0, true);
}

TEST(WaitcheckTest, Gfx1250StoresRetireTranslationsByTheirOwnFifoPosition) {
  for (unsigned younger_stores : {0u, 1u}) {
    SCOPED_TRACE(younger_stores);
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
    append_inst(program, global_atomic_add_u32(4));
    // An interleaved ordinary load ages X but cannot age the atomic in STORE.
    append_inst(program, global_load_b32(20, 16));
    if (younger_stores) {
      append_inst(program, global_store_b32(10, 18));
    }
    append_inst(program, sopp(65, 1)); // s_wait_storecnt 1
    append_inst(program, v_mov_b32(4, 12));

    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), younger_stores ? 0u : 1u) << diagnostic_summary(report);
    if (!younger_stores) {
      EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::X);
    }
  }
}

TEST(WaitcheckTest, Gfx1250FullStoreCompletionReleasesAtomicReplaySources) {
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
  append_inst(program, global_atomic_add_u32(4));
  append_inst(program, sopp(65, 0)); // s_wait_storecnt 0
  append_inst(program, v_mov_b32(4, 12));
  const auto report = analyze_gfx1250_normal(program);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250KmcntZeroAlsoRetiresSmemXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_mov_b32(0, 128));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250SetVgprMsbImplicitlyDrainsXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, s_set_vgpr_msb(0));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250ModeSetregUpdatesVgprMsbAndDropsImmediateSetVgprMsb) {
  constexpr uint32_t kHwRegMode = 1;
  // MODE stores dst/src0/src1/src2, so 0x04 corresponds to the
  // S_SET_VGPR_MSB layout src0=1, src1=src2=dst=0.
  constexpr uint32_t kModeSrc0V256 = 0x04u << 12u;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegMode, 0, 16), kModeSrc0V256));
  append_inst(program, s_set_vgpr_msb(0)); // Dropped by the gfx1250 hazard.
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, TargetlessCdna5ModeBankWriteIsIncomplete) {
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(1, 24, 1), 0x1001));
  for (uint32_t word : {0xed0680fcu, 0u, 0x0002a800u, // scratch_store_b32 off,v0,off
                        0xd7610000u, 0x02010205u,     // v_writelane_b32 v0,s5,1
                        0xbfb00000u}) {               // s_endpgm
    program.push_back(word);
  }

  const auto targetless = analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Cdna5);
  EXPECT_TRUE(targetless.supported) << targetless.analysis_error;
  EXPECT_FALSE(targetless.complete);
  EXPECT_NE(targetless.analysis_error.find("concrete GPU target"), std::string::npos);
  const auto raw_targetless =
      analyze_waitcnts(std::span<const uint32_t>(program), rocjitsu::IsaFamily::Cdna5);
  EXPECT_TRUE(raw_targetless.supported) << raw_targetless.analysis_error;
  EXPECT_FALSE(raw_targetless.complete);

  WaitcheckOptions options;
  options.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1250;
  const auto gfx1250 =
      analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Cdna5, options);
  EXPECT_TRUE(gfx1250.supported && gfx1250.complete) << gfx1250.analysis_error;
  EXPECT_TRUE(gfx1250.diagnostics.empty()) << diagnostic_summary(gfx1250);

  options.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1251;
  const auto gfx1251 =
      analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Cdna5, options);
  EXPECT_TRUE(gfx1251.supported && gfx1251.complete) << gfx1251.analysis_error;
  ASSERT_EQ(gfx1251.diagnostics.size(), 1u) << diagnostic_summary(gfx1251);
  EXPECT_EQ(gfx1251.diagnostics.front().counter, WaitCounterKind::X);
}

TEST(WaitcheckTest, Gfx1250IndirectCallRequiresAllocatedPhysicalLaneStash) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  constexpr auto machine = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  std::vector<uint32_t> program{
      0xbe8c4700u,                  // s_get_pc_i64 s[12:13]
      0xa98cfe0cu, 0x38u,       0u, // s_add_nc_u64 s[12:13], s[12:13], 0x38
      0xd761007cu, 0x0201000cu,     // v_writelane_b32 v124, s12, 0
      0xd761007cu, 0x0201020du,     // v_writelane_b32 v124, s13, 1
      0xbe8c0180u,                  // s_mov_b64 s[12:13], 0
      0xd760000cu, 0x0201017cu,     // v_readlane_b32 s12, v124, 0
      0xd760000du, 0x0201037cu,     // v_readlane_b32 s13, v124, 1
      0xbe9e490cu,                  // s_swap_pc_i64 s[30:31], s[12:13]
      0xbfb00000u,                  // s_endpgm
      0xbe80481eu,                  // s_set_pc_i64 s[30:31]
  };
  const auto check = [&](uint32_t vgprs, bool complete) {
    SCOPED_TRACE(vgprs);
    const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, vgprs);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, complete) << report.analysis_error;
    if (!complete) {
      EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
    }
  };
  check(32, false);
  check(128, true);
  // The wider alias cannot guarantee the smaller dispatch writes v124.
  const auto image = waitcheck_test::make_gfx_code_object(program, machine, true);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto aliased = analyze_waitcnts_for_kernel(object, arch, 0);
  ASSERT_TRUE(aliased.supported) << aliased.analysis_error;
  EXPECT_FALSE(aliased.complete);

  program.insert(program.begin(), 0xbf860041u); // s_set_vgpr_msb 0x41 selects v380.
  check(256, false);
  check(384, true);
  program.front() = 0xbe805308u; // s_alloc_vgpr s8
  check(128, false);

  // The first discovery pass sees the call before it can decode the callee.
  // A later allocation change there can invalidate the stash on the backedge.
  program.erase(program.begin());
  program[14] = 0xbfa0fff1u; // s_branch -15
  check(128, true);
  program.insert(program.end() - 1, 0xbe805308u);
  check(128, false);
}

TEST(WaitcheckTest, Cdna5ConcreteTargetControlsIndirectPcStashAndBundlePolicy) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  constexpr uint16_t mode_bit_25_hwreg = 1u | (25u << 6);
  constexpr auto set_mode_bit_25 =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = mode_bit_25_hwreg});
  for (const bool stash_in_bank_one : {true, false}) {
    SCOPED_TRACE(stash_in_bank_one);
    const auto set_lane_banks = cdna5::build_sopp(
        cdna5::kSSetVgprMsbSopp, {.simm16 = static_cast<uint16_t>(stash_in_bank_one ? 0x41 : 0)});
    const auto set_mode = stash_in_bank_one
                              ? set_mode_bit_25
                              : cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk,
                                                  {.simm16 = 1u | (12u << 6) | (7u << 11)});
    const std::vector<uint32_t> words{
        0xbe804700u, // getpc s[0:1]
        0xa980fe00u,
        64u,
        0u, // target .text+0x44
        set_lane_banks[0],
        0xd761002cu,
        0x02010000u, // stash low PC in v44 or v300 lane 0
        0xd761002cu,
        0x02010201u, // stash high PC in lane 1
        set_mode[0],
        stash_in_bank_one ? 1u : 4u,
        0xd7600000u,
        0x0201012cu, // recover low PC
        0xd7600001u,
        0x0201032cu, // recover high PC
        0xbe9e4900u, // swap_pc to recovered target
        0xbfb00000u, // continuation
        0xbe80481eu, // callee return
    };
    const auto untagged = make_gfx12_with_vgpr_allocation(words, 0, arch, true, 320);
    const auto tagged =
        make_gfx12_with_vgpr_allocation(words, EF_AMDGPU_MACH_AMDGCN_GFX1251, arch, true, 320);
    const AmdGpuCodeObject explicit_object(untagged.data(), untagged.size());
    const AmdGpuCodeObject tagged_object(tagged.data(), tagged.size());
    const AmdGpuCodeObject bundle_object(untagged.data(), untagged.size(), "hipv4", "gfx1251");
    ASSERT_EQ(bundle_object.target_id(), ROCJITSU_CODE_TARGET_GFX1251);
    WaitcheckOptions explicit_target;
    explicit_target.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1251;
    const auto explicit_report = analyze_waitcnts(explicit_object, arch, explicit_target);
    const auto tagged_report = analyze_waitcnts(tagged_object, arch);
    const auto bundle_report = analyze_waitcnts(bundle_object, arch);
    for (const auto *report : {&explicit_report, &tagged_report, &bundle_report}) {
      ASSERT_TRUE(report->supported) << report->analysis_error;
      EXPECT_EQ(report->complete, stash_in_bank_one) << report->analysis_error;
      EXPECT_EQ(report->passed(), stash_in_bank_one) << report->analysis_error;
    }
    EXPECT_EQ(explicit_report.instructions_analyzed, tagged_report.instructions_analyzed);
    EXPECT_EQ(bundle_report.instructions_analyzed, tagged_report.instructions_analyzed);

    explicit_target.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1250;
    const auto conflict = analyze_waitcnts(bundle_object, arch, explicit_target);
    EXPECT_FALSE(conflict.supported);
    EXPECT_NE(conflict.analysis_error.find("conflicts with code object target"), std::string::npos);
  }
}

TEST(WaitcheckTest, Gfx1250NopMakesSetVgprMsbAfterModeSetregEffective) {
  constexpr uint32_t kHwRegMode = 1;
  constexpr uint32_t kModeSrc0V256 = 0x04u << 12u;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegMode, 0, 16), kModeSrc0V256));
  append_inst(program, sopp(0, 0)); // s_nop 0
  append_inst(program, s_set_vgpr_msb(0));
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
}

TEST(WaitcheckTest, Gfx1250SetregImplicitlyDrainsXcnt) {
  constexpr uint32_t kHwRegStatus = 2;
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegStatus, 0, 1), 0));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250ConditionalBranchImplicitlyDrainsXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, sopp(33, 0)); // s_cbranch_scc0 to the fallthrough.
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx12BlockLoadsSkipIndividualUnallocatedWords) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool scratch : {false, true}) {
      for (const auto target : {31u, 32u}) {
        std::vector<uint32_t> program;
        append_inst(program, s_mov_b32(125, 6)); // M0 = unknown s6
        // Load v[16:47] from a disjoint address. Only v[16:31]
        // can receive data regardless of which words M0 selects.
        program.insert(program.end(),
                       {scratch ? 0xed14c07cu : 0xee14c07cu, scratch ? 0x20010u : 0x10u, 8u});
        append_inst(program, v_mov_b32(target, 4));
        append_inst(program, s_endpgm());
        const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 32);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), target == 31 ? 1u : 0u) << diagnostic_summary(report);
        if (target == 31) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 31, 1}));
        }
      }
    }
  }
}

TEST(WaitcheckTest, Rdna4BlockTransfersSelectIndividualDwords) {
  for (bool scratch : {false, true}) {
    for (bool store : {false, true}) {
      for (uint32_t ssrc : {128u, 129u, 130u, 6u}) {
        std::vector<uint32_t> program;
        // M0 = 0, 1, 2 or an unknown s6. The second block word is v17.
        append_inst(program, s_mov_b32(125, ssrc));
        if (store) {
          append_inst(program, global_load_b32(17, 12));
          program.insert(program.end(), {scratch ? 0xed15007cu : 0xee15007cu,
                                         scratch ? 0x08020000u : 0x08000000u, 8u});
        } else {
          program.insert(program.end(),
                         {scratch ? 0xed14c07cu : 0xee14c07cu, scratch ? 0x20010u : 0x10u, 8u});
          append_inst(program, v_mov_b32(4, 17));
        }
        const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        const bool pending = ssrc == 130 || ssrc == 6;
        ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u) << diagnostic_summary(report);
        if (pending) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 17, 1}));
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250ReplayOrderingRequiresOverlapAcrossDescriptorAllocations) {
  // Two descriptors at the same PC allocate 16 and 1,024 VGPRs.
  // The store can read v0 through fallback or its encoded v40.
  for (uint32_t source : {0u, 40u}) {
    for (uint32_t result : {0u, 40u}) {
      for (bool drain : {false, true}) {
        std::vector<uint32_t> program;
        append_inst(program, global_store_b32(source, 8, 124));
        append_inst(program, global_load_b32(result, 12));
        if (drain) {
          append_inst(program, s_wait_xcnt(0));
        }
        append_inst(program, v_mov_b32(8, 4));
        append_inst(program, s_endpgm());
        const auto image = waitcheck_test::make_gfx1250_code_object(program);
        const AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool pending = !drain && (source != 0 || result != 0);
        ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u) << diagnostic_summary(report);
        if (pending) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
          EXPECT_EQ(report.diagnostics[0].required_count, 1u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250PossiblyRejectedLoadCannotReleaseAnEarlierTranslation) {
  for (const auto [result, flat] :
       {std::pair{4u, false}, std::pair{40u, false}, std::pair{4u, true}, std::pair{40u, true}}) {
    for (bool overlap : {false, true}) {
      for (bool drain : {false, true}) {
        // Descriptors share this body but allocate 16 and 1,024 VGPRs.
        // Only the larger descriptor issues the load into v40.
        std::vector<uint32_t> program;
        append_inst(program, global_store_b32(0, 8, 124));
        if (flat) {
          program.insert(program.end(), {0xec05007cu, result, 12u});
        } else {
          append_inst(program, global_load_b32(result, 12));
        }
        if (overlap) {
          append_inst(program, global_load_b32(12, 14));
        } else {
          // A pending store forces both FLAT positions even if the load
          // returns no data. A joint drain still orders the older store.
          append_inst(program, sopp(flat ? 72 : 64, 0));
        }
        const uint32_t count = overlap ? 2u : 1u;
        if (drain) {
          append_inst(program, s_wait_xcnt(count));
        }
        append_inst(program, v_mov_b32(8, 9));
        append_inst(program, s_endpgm());
        const auto image = waitcheck_test::make_gfx1250_code_object(program);
        const AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool pending = result == 40 && !drain && (overlap || !flat);
        ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u) << diagnostic_summary(report);
        if (pending) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
          EXPECT_EQ(report.diagnostics[0].required_count, count);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250UnknownDestinationBankCanNullifyALoad) {
  for (uint32_t allocation : {32u, 1024u}) {
    for (bool drain : {false, true}) {
      // s_setreg_b32 hwreg(HW_REG_WAVE_MODE, 12, 2), s2
      std::vector<uint32_t> program{0xb9020b01u};
      append_inst(program, global_store_b32(16, 8, 20));
      append_inst(program, global_load_b32(0, 12));
      append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
      if (drain) {
        append_inst(program, s_wait_xcnt(1));
      }
      append_inst(program, s_mov_b32(20, 137));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(
          program, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true, allocation);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool pending = allocation == 32 && !drain;
      ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u) << diagnostic_summary(report);
      if (pending) {
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 20, 1}));
        EXPECT_EQ(report.diagnostics[0].required_count, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250BlockLoadOrdersAnInRangeWordAcrossDescriptorAllocations) {
  for (uint32_t mask : {0x100u, 0x101u}) {
    std::vector<uint32_t> program{0xbefd00ffu, mask}; // s_mov_b32 m0, literal
    append_inst(program, global_store_b32(8, 12, 124));
    // global_load_block v[8:39], v[2:3], off. The smaller descriptor
    // skips v16 but can still overwrite the store's v8 source.
    program.insert(program.end(), {0xee14c07cu, 8u, 2u});
    append_inst(program, v_mov_b32(12, 4));
    append_inst(program, s_endpgm());
    const auto image = waitcheck_test::make_gfx1250_code_object(program);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), mask == 0x101u ? 0u : 1u) << diagnostic_summary(report);
    if (mask == 0x100u) {
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
      EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 12, 1}));
      EXPECT_EQ(report.diagnostics[0].required_count, 1u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250UnknownBankCannotReleaseUnrelatedReplaySources) {
  for (bool known : {false, true}) {
    for (bool drain : {false, true}) {
      std::vector<uint32_t> program;
      if (known) {
        append_inst(program, s_set_vgpr_msb(0));
      } else {
        // s_setreg_b32 hwreg(HW_REG_WAVE_MODE, 16, 2), s2.
        program.push_back(0xb9020c01u);
      }
      // Equal encoded indexes overlap only when SRC1 and DST select
      // the same bank. The load itself is ordered in that case.
      append_inst(program, global_store_b32(16, 8, 124));
      append_inst(program, global_load_b32(16, 12));
      if (drain) {
        append_inst(program, s_wait_xcnt(1));
      }
      append_inst(program, v_mov_b32(8, 4));
      const auto report = analyze_gfx1250_normal(program);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      const bool pending = !known && !drain;
      ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u) << diagnostic_summary(report);
      if (pending) {
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
        EXPECT_EQ(report.diagnostics[0].required_count, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250BlockLoadOrdersOnlyWrittenDwords) {
  // M0 = 0, 4, an unknown s6, 1 or 2. Either of the first two
  // destination dwords overlaps the older store address.
  for (uint32_t ssrc : {128u, 132u, 6u, 129u, 130u}) {
    for (bool scratch : {false, true}) {
      for (bool drain : {false, true}) {
        std::vector<uint32_t> program;
        append_inst(program, s_mov_b32(125, ssrc));
        append_inst(program, global_store_b32(10, 16, 124));
        // {global,scratch}_load_block v[16:47], v[12:13] or v12, off.
        program.insert(program.end(),
                       {scratch ? 0xed14c07cu : 0xee14c07cu, scratch ? 0x20010u : 0x10u, 12u});
        if (drain) {
          append_inst(program, s_wait_xcnt(1));
        }
        append_inst(program, v_mov_b32(10, 4));

        auto report = analyze_gfx1250_normal(program);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        const bool pending = !drain && ssrc != 129 && ssrc != 130;
        ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u) << diagnostic_summary(report);
        if (pending) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 10, 1}));
          EXPECT_EQ(report.diagnostics[0].required_count, 1u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250BlockStoreOrdersOnlyCapturedDwords) {
  for (uint32_t ssrc : {128u, 132u, 6u, 129u}) {
    for (bool scratch : {false, true}) {
      std::vector<uint32_t> program;
      append_inst(program, s_mov_b32(125, ssrc));
      // {global,scratch}_store_block v[8:9] or v8, v[16:47], off.
      program.insert(program.end(), {scratch ? 0xed15007cu : 0xee15007cu,
                                     scratch ? 0x08020000u : 0x08000000u, 8u});
      append_inst(program, global_load_b32(16, 12));
      append_inst(program, v_mov_b32(8, 4));

      auto report = analyze_gfx1250_normal(program);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      // Only M0=1 guarantees that v16 was a source of the older store.
      ASSERT_EQ(report.diagnostics.size(), ssrc == 129 ? 0u : 1u) << diagnostic_summary(report);
      if (ssrc != 129) {
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
        EXPECT_EQ(report.diagnostics[0].required_count, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250BlockStoreAddressIsIndependentOfDataMask) {
  for (uint32_t ssrc : {132u, 6u}) {
    std::vector<uint32_t> program;
    append_inst(program, s_mov_b32(125, ssrc));
    // global_store_block v[16:17], v[16:47], off. Even when the
    // first data word is skipped, v16 is still an address operand.
    program.insert(program.end(), {0xee15007cu, 0x08000000u, 16u});
    append_inst(program, global_load_b32(16, 12));
    append_inst(program, v_mov_b32(18, 4));

    auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250BlockDataSkipsDisabledDwords) {
  for (bool load : {false, true}) {
    std::vector<uint32_t> program{0xbefd0084}; // s_mov_b32 m0, 4
    // Only v18 participates in the v[16:47] block.
    if (load) {
      program.insert(program.end(), {0xee14c07cu, 16u, 12u});
    } else {
      program.insert(program.end(), {0xee15007cu, 0x08000000u, 8u});
    }
    append_inst(program, v_mov_b32(16, 4));

    auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250BlockLoadNeedsOverlapOnEveryIncomingMask) {
  for (uint32_t alt : {2u, 4u}) {
    std::vector<uint32_t> program{
        0xbfa20002,        // s_cbranch_scc1 alternate
        0xbefd0081,        // s_mov_b32 m0, 1
        0xbfa00001,        // s_branch join
        0xbefd0080u + alt, // alternate: s_mov_b32 m0, 2 or 4
    };
    append_inst(program, global_store_b32(10, 16, 124));
    program.insert(program.end(), {0xee14c07cu, 16u, 12u}); // global_load_block v[16:47]
    append_inst(program, v_mov_b32(10, 4));

    auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    // Either v16 or v17 suffices, even if neither dword is always written.
    ASSERT_EQ(report.diagnostics.size(), alt == 2 ? 0u : 1u) << diagnostic_summary(report);
    if (alt == 4) {
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
      EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 10, 1}));
    }
  }
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeVmemStoreDataOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(4, 8));
  append_inst(program, v_mov_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeVmemAtomicDataOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_atomic_add_u32(4));
  append_inst(program, v_mov_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
}

TEST(WaitcheckTest, Gfx1250LoadcntRetiresReturningVmemAtomicXcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_atomic_add_u32(4, 8, 124, true));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250SingleAccessAtomicsUseOutstandingTranslation) {
  // The returning atomic's destination can implicitly order an older address,
  // and two RMWs following a drain do not require a wait between them.
  for (bool returning : {false, true}) {
    for (bool overlaps_address : {false, true}) {
      for (int wait : {-1, 0, 1, 2}) {
        SCOPED_TRACE(testing::Message() << returning << overlaps_address << wait);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(14, 8));
        if (wait == 2) {
          append_inst(program, sopp(64, 0)); // LOADcnt(0)
        } else if (wait >= 0) {
          append_inst(program, s_wait_xcnt(wait));
        }
        append_inst(program, global_atomic_add_u32(overlaps_address ? 8 : 6, 16, 124, returning));
        append_inst(program, global_atomic_add_u32(12, 20));
        const auto report = analyze_gfx1250_normal(program);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        // On an unsafe path the older load stays live at both atomics.
        const bool unsafe = wait != 0 && wait != 2 && !(returning && overlaps_address);
        EXPECT_EQ(report.diagnostics_observed, unsafe ? 2u : 0u) << diagnostic_summary(report);
        for (const auto &diag : report.diagnostics) {
          EXPECT_EQ(diag.counter, WaitCounterKind::X);
          EXPECT_EQ(diag.access, WaitcheckAccessKind::MemoryOrder);
          EXPECT_EQ(diag.producer_section_offset, 0u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Rdna1LoadIssueProofSurvivesEarlierResultRetirement) {
  constexpr uint32_t vm_zero = 0xbf8c3f70u;
  for (const auto [dst, branch, wait, first, second] :
       {std::tuple{2u, false, vm_zero, false, false},
        std::tuple{2u, true, vm_zero, true, true},      // A path bypasses the full wait.
        std::tuple{2u, false, 0xbbfd0000u, true, true}, // Store drain.
        std::tuple{254u, false, vm_zero, true, false}}) {
    SCOPED_TRACE(testing::Message() << dst << ' ' << branch << ' ' << wait);
    std::vector<uint32_t> code{
        0xbefe0381u,                              // s_mov_b32 exec_lo, 1
        0xdc308000u,  (dst << 24u) | 0x00180000u, // global_load_dword vdst, v0, s[24:25]
        0xdc308000u,  0x031c0000u,                // global_load_dword v3, v0, s[28:29]
        vm_zero | 1u,                             // s_waitcnt vmcnt(1)
    };
    if (branch) {
      code.insert(code.end(), {0xbf068014u, 0xbf840001u}); // s_cmp_eq_u32 s20, 0. Branch on SCC0.
    }
    code.insert(code.end(), {wait, 0xbe980387u, 0xbe9c0387u, 0xbf810000u}); // Write s24, s28.
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    for (const auto [producer, expected] : {std::pair{4u, first}, std::pair{12u, second}}) {
      const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::SGPR &&
               diag.producer_section_offset == producer;
      });
      EXPECT_EQ(hazard, expected) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Rdna1LoadIssueProofDoesNotTransferToSkippedLoopIterations) {
  for (bool bypass : {false, true}) {
    for (bool drain_source : {false, true}) {
      SCOPED_TRACE(testing::Message() << bypass << ' ' << drain_source);
      const std::vector<uint32_t> code{
          0xbefe0380u,                        // s_mov_b32 exec_lo, 0
          bypass ? 0xbf880007u : 0xbf800000u, // Optionally branch to the restore on empty EXEC.
          0xdc308000u,
          0x02180000u, // global_load_dword v2, v0, s[24:25]
          0xdc308000u,
          0x031c0000u, // global_load_dword v3, v0, s[28:29]
          0xbf8c3f71u,
          0xbf8c3f70u,                              // s_waitcnt vmcnt(1), then vmcnt(0)
          0xbf890002u,                              // s_cbranch_execnz past the backedge
          0xbefe0381u,                              // s_mov_b32 exec_lo, 1
          0xbf82fff6u,                              // s_branch to the optional guard
          drain_source ? 0xbfa3ff03u : 0xbf800000u, // VM_VSRC(0) or s_nop 0
          0xbe980387u,                              // s_mov_b32 s24, 7
          0xbf810000u,
      };
      const auto report = analyze_rdna1_workgroup_id_x(code);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool hazard = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::SGPR &&
               diag.producer_section_offset == 8 && diag.section_offset == 48;
      });
      EXPECT_EQ(hazard, !bypass && !drain_source) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Rdna1LoadDrainNeedsAnActiveAllocatedGlobalResult) {
  constexpr uint32_t vm_zero = 0xbf8c3f70u;
  for (const auto [active, dst, wait, warn] :
       {std::tuple{true, 2u, vm_zero, false}, std::tuple{true, 2u, vm_zero | 1u, true}, // VMCNT(1)
        std::tuple{true, 2u, 0xbbfd0000u, true},                                        // VSCNT(0)
        std::tuple{false, 2u, vm_zero, true}, std::tuple{true, 254u, vm_zero, true}}) {
    SCOPED_TRACE(testing::Message() << active << ' ' << dst << ' ' << wait);
    const std::vector<uint32_t> code{
        active ? 0xbefe0381u : 0xbefe0380u, // s_mov_b32 exec_lo, 1 or 0
        0xdc308000u,
        (dst << 24u) | 0x00180000u, // global_load_dword vdst, v0, s[24:25]
        wait,
        0xbe980387u, // s_mov_b32 s24, 7
        0xbe843c00u, // s_and_saveexec_b32 s4, s0
        0xbf810000u,
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    for (auto reg : {RegClass::SGPR, RegClass::EXEC}) {
      const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == reg &&
               diag.producer_section_offset == 4;
      });
      EXPECT_EQ(hazard, warn) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, ScalarInvalidationsKeepOlderRdna1Sources) {
  for (uint32_t inv : {0xe1c40000u, 0xe1c80000u}) { // BUFFER_GL0_INV, BUFFER_GL1_INV
    for (bool older : {false, true}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(testing::Message() << inv << ' ' << older << ' ' << wait);
        std::vector<uint32_t> code;
        if (older) {
          code = {0xdc308000u, 0x02180000u}; // GLOBAL_LOAD_DWORD v2, v0, s[24:25]
        }
        code.insert(code.end(), {inv, 0u});
        if (wait) {
          code.push_back(0xbfa3ff03u); // DEPCTR_VM_VSRC(0)
        }
        code.insert(code.end(),
                    {0xbe843c00u, 0xbe980387u, 0xbf810000u}); // SAVEEXEC, write s24, end
        const auto bytes =
            waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1010,
                                                 /*wave32=*/true, /*allocation_alias=*/false);
        const AmdGpuCodeObject object(bytes.data(), bytes.size());
        const auto original = analyze_rdna1_waitcnts_for_qualification(object);
        WaitcheckOptions options;
        options.assume_gfx101x_scalar_invalidations = true;
        const auto scalar = analyze_rdna1_waitcnts_for_qualification(object, options);
        ASSERT_TRUE(original.supported && original.complete) << original.analysis_error;
        ASSERT_TRUE(scalar.supported && scalar.complete) << scalar.analysis_error;
        EXPECT_EQ(scalar.memory_events_tracked, original.memory_events_tracked);
        const auto hits = [](const WaitcheckReport &report, uint64_t pc, RegClass reg) {
          return std::ranges::count_if(report.diagnostics, [&](const auto &diag) {
            return diag.producer_section_offset == pc && diag.reg.cls == reg &&
                   diag.counter == WaitCounterKind::VmVsrc;
          });
        };
        EXPECT_EQ(hits(original, older ? 8 : 0, RegClass::EXEC), int(!wait));
        EXPECT_EQ(hits(scalar, older ? 8 : 0, RegClass::EXEC), 0);
        if (older) {
          EXPECT_EQ(hits(scalar, 0, RegClass::EXEC), int(!wait));
          EXPECT_EQ(hits(scalar, 0, RegClass::SGPR), int(!wait));
        }
      }
    }
  }
}

TEST(WaitcheckTest, Rdna1FlatLoadSourceNeedsBothCompletionCounters) {
  constexpr uint32_t both = 0xbf8c0070u;    // s_waitcnt vmcnt(0) lgkmcnt(0)
  constexpr uint32_t active = 0xbefe0381u;  // s_mov_b32 exec_lo, 1
  constexpr uint32_t empty = 0xbefe0380u;   // s_mov_b32 exec_lo, 0
  constexpr uint32_t unknown = 0xbefe0300u; // s_mov_b32 exec_lo, s0
  for (const auto [exec, dst, wait, warn] :
       {std::tuple{active, 2u, both, false}, std::tuple{active, 2u, both | 1u, true},
        std::tuple{active, 2u, both | 0x100u, true}, std::tuple{active, 2u, 0xbf8c3f70u, true},
        std::tuple{active, 2u, 0xbf8cc07fu, true}, std::tuple{empty, 2u, both, true},
        std::tuple{unknown, 2u, both, true}, std::tuple{active, 254u, both, true}}) {
    SCOPED_TRACE(testing::Message() << exec << ' ' << dst << ' ' << wait);
    const std::vector<uint32_t> code{
        exec,
        0xdc340000u,
        (dst << 24u) | 0x007d0000u, // flat_load_dwordx2 v[dst:dst+1], v[0:1]
        wait,
        0xbe843c00u, // s_and_saveexec_b32 s4, s0
        0xbf810000u,
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
             diag.producer_section_offset == 4 && diag.section_offset == 16;
    });
    EXPECT_EQ(hazard, warn) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1SplitFlatDrainsRequireBothDomainsForEachIssueAndPath) {
  constexpr uint32_t vm = 0xbf8c3f70u, lgkm = 0xbf8cc07fu;
  constexpr uint32_t active = 0xbefe0381u, unknown = 0xbefe0300u; // Set EXEC to 1 or s0.
  constexpr uint32_t load = 0xdc340000u, dst = 0x027d0000u; // flat_load_dwordx2 v[2:3], v[0:1]
  const auto check = [](std::vector<uint32_t> code, std::vector<uint64_t> expected) {
    const uint64_t consumer = code.size() * sizeof(uint32_t);
    code.insert(code.end(), {0xbe843c00u, 0xbf810000u}); // s_and_saveexec_b32 s4, s0; end
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    std::vector<uint64_t> producers;
    for (const auto &diag : report.diagnostics) {
      if (diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
          diag.section_offset == consumer) {
        producers.push_back(diag.producer_section_offset);
      }
    }
    EXPECT_EQ(producers, expected) << diagnostic_summary(report);
  };
  for (uint32_t first : {vm, lgkm}) {
    SCOPED_TRACE(first);
    const uint32_t second = first == vm ? lgkm : vm;
    check({active, load, dst, first, second}, {});
    check({active, load, dst, first, load, 0x047d0000u, second}, {16}); // Younger v[4:5].
    check({unknown, load, dst, first, second}, {4});
    check({active, load, 0xfe7d0000u, first, second}, {4}); // Unallocated destination.
    // One incoming path skips the first drain. A common second drain alone
    // cannot release the source at the join.
    check({active, load, dst, 0xbf068001u, 0xbf840001u, first, second}, {4});
  }
}

TEST(WaitcheckTest, Rdna1StoreDrainReleasesActiveGlobalSourceOnly) {
  constexpr uint32_t store = 0xdc708000u; // global_store_dword v[0:1], v2, off
  for (const auto [active, wait, warn] :
       {std::tuple{true, 0xbbfd0000u, false}, // s_waitcnt_vscnt null, 0
        std::tuple{true, 0xbbfd0001u, true},  // s_waitcnt_vscnt null, 1
        std::tuple{true, 0xbf8c3f70u, true},  // s_waitcnt vmcnt(0)
        std::tuple{false, 0xbbfd0000u, true}}) {
    SCOPED_TRACE(active);
    SCOPED_TRACE(wait);
    const std::vector<uint32_t> code{
        active ? 0xbefe0381u : 0xbefe0380u, // s_mov_b32 exec_lo, 1 or 0
        store,
        0x007d0200u,
        wait,
        0xbe843c00u, // s_and_saveexec_b32 s4, s0
        0xbf810000u, // s_endpgm
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
             diag.producer_section_offset == 4 && diag.section_offset == 16;
    });
    EXPECT_EQ(hazard, warn) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1LinkedPointerNullGuardKeepsUnprovedAndReachableSourceHazards) {
  enum class Case {
    Data,
    Code,
    SegmentStart,
    Unmapped,
    MissingCarry,
    Relocation,
    DynamicRelocation,
    NoExecutableLoad,
    ClobberPair,
    ReplaceMask,
    BypassGuard,
    PendingPair,
    PendingMask,
    DirectEq,
    DirectLg,
    DirectTaken,
    DirectBypass,
    DirectPending
  };
  for (Case test :
       {Case::Data, Case::Code, Case::SegmentStart, Case::Unmapped, Case::MissingCarry,
        Case::Relocation, Case::DynamicRelocation, Case::NoExecutableLoad, Case::ClobberPair,
        Case::ReplaceMask, Case::BypassGuard, Case::PendingPair, Case::PendingMask, Case::DirectEq,
        Case::DirectLg, Case::DirectTaken, Case::DirectBypass, Case::DirectPending}) {
    SCOPED_TRACE(static_cast<int>(test));
    constexpr uint32_t nop = 0xbf800000u;
    std::vector<uint32_t> code{
        nop,         nop,
        0xbe801f00u,     // s_getpc_b64 s[0:1]
        0x8000ff00u, 0u, // s_add_u32 s0, s0, displacement_lo
        0x8201ff01u, 0u, // s_addc_u32 s1, s1, displacement_hi
        0xbe840480u,     // s_mov_b64 s[4:5], 0
        0xbf128000u,     // s_cmp_eq_u64 s[0:1], 0
        0x850680c1u,     // s_cselect_b32 s6, -1, 0
        0x876a067eu,     // s_and_b32 vcc_lo, exec_lo, s6
        0xbf870001u,     // s_cbranch_vccnz join
        nop,
        0x8700067eu,              // join: s_and_b32 s0, exec_lo, s6
        0xbf850004u,              // s_cbranch_scc1 null
        0xdc748000u, 0x00080400u, // global_store_dwordx2 v0, v[4:5], s[8:9]
        0xbe813c00u, 0xbf810000u, // s_and_saveexec_b32 s1, s0 / s_endpgm
        0xdc748000u, 0x00080400u, // null: same hazard
        0xbe813c00u, 0xbf810000u,
    };
    if (test == Case::DirectEq || test == Case::DirectLg || test == Case::DirectTaken ||
        test == Case::DirectBypass || test == Case::DirectPending) {
      code[8] = test == Case::DirectEq ? 0xbf128000u : 0xbf138000u; // s_cmp_eq/lg_u64
      code[9] = test == Case::DirectEq || test == Case::DirectTaken ? 0xbf850009u : 0xbf840009u;
      std::fill(code.begin() + 10, code.begin() + 15, nop);
    }
    if (test == Case::DirectBypass) {
      code[0] = 0xbf840007u; // Enter at the compare with an unknown address.
    } else if (test == Case::MissingCarry) {
      code[5] = 0x8001ff01u; // s_add_u32 ignores the carry from the low half.
    } else if (test == Case::ClobberPair) {
      code[7] = 0xbe800480u; // s_mov_b64 s[0:1], 0
    } else if (test == Case::ReplaceMask) {
      code[12] = 0xbe860303u; // s_mov_b32 s6, s3
    } else if (test == Case::BypassGuard) {
      code[0] = 0xbf84000cu; // s_cbranch_scc0 join
    } else if (test == Case::PendingPair || test == Case::PendingMask ||
               test == Case::DirectPending) {
      code[0] = test == Case::PendingMask ? 0xf4000180u : 0xf4000040u; // s_load_dword s1/s6
      code[1] = 0xfa000000u;
    }
    auto image = waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1010, true);
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    const auto sh =
        read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
    ASSERT_TRUE(sh);
    const auto &text = sh->at(1);
    const auto &data = sh->at(2);
    const uint64_t address = test == Case::Code           ? text.sh_addr + 4
                             : test == Case::SegmentStart ? data.sh_addr
                             : test == Case::Unmapped     ? data.sh_addr - 1
                                                          : data.sh_addr + 1;
    const uint64_t delta = address - (text.sh_addr + 12);
    code[4] = static_cast<uint32_t>(delta);
    code[6] = static_cast<uint32_t>(delta >> 32);
    std::memcpy(image.data() + text.sh_offset, code.data(), code.size() * sizeof(uint32_t));
    if (test == Case::Relocation) {
      Elf64_Shdr reloc{};
      reloc.sh_type = SHT_RELA;
      reloc.sh_entsize = sizeof(Elf64_Rela);
      image.resize(image.size() + sizeof(reloc));
      std::memcpy(image.data() + header.e_shoff + header.e_shnum * sizeof(reloc), &reloc,
                  sizeof(reloc));
      ++header.e_shnum;
      std::memcpy(image.data(), &header, sizeof(header));
    } else if (test == Case::DynamicRelocation) {
      std::array<Elf64_Dyn, 2> tags{};
      tags[0].d_tag = 7; // DT_RELA
      Elf64_Phdr dynamic{};
      dynamic.p_type = PT_DYNAMIC;
      dynamic.p_offset = image.size();
      dynamic.p_filesz = sizeof(tags);
      image.resize(image.size() + sizeof(tags));
      std::memcpy(image.data() + dynamic.p_offset, tags.data(), sizeof(tags));
      const auto offset = header.e_phoff + header.e_phnum * sizeof(dynamic);
      ASSERT_LE(offset + sizeof(dynamic), text.sh_offset);
      std::memcpy(image.data() + offset, &dynamic, sizeof(dynamic));
      ++header.e_phnum;
      std::memcpy(image.data(), &header, sizeof(header));
    } else if (test == Case::NoExecutableLoad) {
      Elf64_Phdr load{};
      std::memcpy(&load, image.data() + header.e_phoff, sizeof(load));
      load.p_flags &= ~PF_X;
      std::memcpy(image.data() + header.e_phoff, &load, sizeof(load));
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_rdna1_waitcnts_for_qualification(object);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto source_hazard = [&](uint64_t producer) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
               diag.producer_section_offset == producer && diag.section_offset == producer + 8;
      });
    };
    EXPECT_EQ(source_hazard(60), test != Case::DirectTaken) << diagnostic_summary(report);
    EXPECT_EQ(source_hazard(76), test != Case::Data && test != Case::Code &&
                                     test != Case::DirectEq && test != Case::DirectLg)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1SavedExecProvesNativeDsDrainOnlyOnIntactActivePaths) {
  enum class Case {
    Restore,
    XorEmptyEdge,
    Clobber,
    XorClobber,
    PartialWait,
    PendingScalar,
    SkippedLoop,
    SkippedLoopDrained,
    FirstPassSkipsDs
  };
  for (const auto [test, expect_source_warning] :
       {std::pair{Case::Restore, false}, std::pair{Case::XorEmptyEdge, false},
        std::pair{Case::Clobber, true}, std::pair{Case::XorClobber, true},
        std::pair{Case::PartialWait, true}, std::pair{Case::PendingScalar, true},
        std::pair{Case::SkippedLoop, true}, std::pair{Case::SkippedLoopDrained, false},
        std::pair{Case::FirstPassSkipsDs, false}}) {
    SCOPED_TRACE(static_cast<int>(test));
    std::vector<uint32_t> code;
    const bool two_pass = test == Case::SkippedLoop || test == Case::SkippedLoopDrained;
    const bool skip_first = test == Case::FirstPassSkipsDs;
    code.push_back(two_pass || skip_first ? 0xbefe0380u : 0xbefe0381u); // EXEC_LO = 0 or 1.
    if (!two_pass && !skip_first) {
      if (test == Case::PendingScalar) {
        code.insert(code.end(), {0xf4000100u, 0xfa000000u}); // s_load_dword s4, s[0:1], 0.
      }
      code.push_back(0xbe843c00u); // s_and_saveexec_b32 s4, s0.
      if (test == Case::XorEmptyEdge || test == Case::XorClobber) {
        code.push_back(0x8904047eu); // s_xor_b32 s4, exec_lo, s4.
        code.push_back(test == Case::XorClobber ? 0xbf890002u : 0xbf890001u);
      }
      if (test == Case::Clobber || test == Case::XorClobber) {
        code.push_back(0xbe840380u); // s_mov_b32 s4, 0.
      }
      code.push_back(0x887e047eu); // s_or_b32 exec_lo, exec_lo, s4.
    }
    const auto guard = code.size();
    if (skip_first) {
      code.push_back(0); // s_cbranch_execz over the DS instruction on the first pass.
    }
    const auto producer = code.size() * sizeof(uint32_t);
    code.insert(code.end(), {0xd9340800u, 0x00002b34u}); // ds_write_b64 v52, v[43:44].
    code.push_back(test == Case::PartialWait ? 0xbf8cc17fu : 0xbf8cc07fu);
    const auto repeat = code.size();
    if (two_pass) {
      code.push_back(0); // Empty EXEC repeats the same DS PC after restoring EXEC.
    }
    if (test == Case::SkippedLoopDrained) {
      code.push_back(0xbfa3ff03u); // VM_VSRC(0) also retires the earlier skipped source.
    }
    const auto consumer = code.size() * sizeof(uint32_t);
    code.push_back(two_pass || skip_first ? 0xbefe0380u : 0xbefe0381u);
    code.push_back(0xbf810000u); // s_endpgm.
    if (two_pass || skip_first) {
      const auto restore = code.size();
      code.push_back(0xbefe0381u); // s_mov_b32 exec_lo, 1.
      const auto back = code.size();
      code.push_back(0xbf820000u |
                     (static_cast<uint32_t>(
                          static_cast<int>(skip_first ? guard : producer / sizeof(uint32_t)) -
                          static_cast<int>(back + 1)) &
                      0xffffu));
      const auto branch = skip_first ? guard : repeat;
      code[branch] = 0xbf880000u | static_cast<uint32_t>(restore - branch - 1);
    }
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1010, true, false);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto default_report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna1);
    EXPECT_FALSE(default_report.supported);
    const auto report = analyze_rdna1_waitcnts_for_qualification(object);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool source_warning = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == producer &&
             diag.section_offset == consumer && diag.reg.cls == RegClass::EXEC;
    });
    EXPECT_EQ(source_warning, expect_source_warning) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1RepeatedIntersectionMustTakeTheSameSccEdge) {
  enum class Case {
    BothTrue,
    BothFalse,
    OtherScc,
    OtherMask,
    WritePair,
    IndirectWrite,
    WriteExec,
    LoadBefore,
    LoadBetween,
    ClobberScc,
    Bypass,
    Opposite,
    Partial,
  };
  constexpr uint32_t kNop = 0xbf800000u;
  for (auto test :
       {Case::BothTrue, Case::BothFalse, Case::OtherScc, Case::OtherMask, Case::WritePair,
        Case::IndirectWrite, Case::WriteExec, Case::LoadBefore, Case::LoadBetween, Case::ClobberScc,
        Case::Bypass, Case::Opposite, Case::Partial}) {
    SCOPED_TRACE(static_cast<int>(test));
    std::vector<uint32_t> code{
        kNop,        kNop,
        0x8701007eu, // s_and_b32 s1, exec_lo, s0.
        kNop,
        0xbf840008u,                                       // s_cbranch_scc0 exit.
        kNop,        kNop, kNop, 0xdc708000u, 0x00080100u, // global_store_dword v0, v1, s[8:9].
        0x87007e00u,                                       // s_and_b32 s0, s0, exec_lo.
        0xbf840001u,                                       // s_cbranch_scc0 exit.
        0xbfa3ff03u,                                       // s_waitcnt_depctr depctr_vm_vsrc(0).
        0xbe833d03u,                                       // exit: s_or_saveexec_b32 s3, s3.
        0xbf810000u,                                       // s_endpgm.
    };
    if (test == Case::BothFalse) {
      code[4] = 0xbf850008u; // s_cbranch_scc1 exit.
    }
    if (test == Case::BothFalse || test == Case::Opposite) {
      code[11] = 0xbf850001u; // s_cbranch_scc1 exit.
    } else if (test == Case::OtherScc || test == Case::ClobberScc) {
      code[test == Case::OtherScc ? 5 : 3] = 0xbf068104u; // s_cmp_eq_u32 s4, 1.
    } else if (test == Case::OtherMask) {
      code[10] = 0x87007e02u; // s_and_b32 s0, s2, exec_lo.
    } else if (test == Case::WritePair) {
      code[5] = 0xbe800480u; // s_mov_b64 s[0:1], 0.
    } else if (test == Case::IndirectWrite) {
      code[5] = 0xbe803080u; // s_movreld_b32 s0, 0.
    } else if (test == Case::WriteExec) {
      code[5] = 0xbefe0382u; // s_mov_b32 exec_lo, 2.
    } else if (test == Case::LoadBefore || test == Case::LoadBetween) {
      const auto offset = test == Case::LoadBefore ? 0 : 5;
      code[offset] = 0xf4000004u; // s_load_dword s0, s[8:9], 0.
      code[offset + 1] = 0xfa000000u;
      code[7] = 0xbf8cc07fu; // s_waitcnt lgkmcnt(0).
    } else if (test == Case::Bypass) {
      code[0] = 0xbf840007u; // s_cbranch_scc0 store.
    } else if (test == Case::Partial) {
      code[12] = 0xbfa3ff07u; // s_waitcnt_depctr depctr_vm_vsrc(1).
    }
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool conflict = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 32 &&
             diag.section_offset == 52 && diag.reg.cls == RegClass::EXEC;
    });
    EXPECT_EQ(conflict, test != Case::BothTrue && test != Case::BothFalse && test != Case::OtherScc)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1SignedCountBranchDeterminesTheSelectedMask) {
  enum class Case { Match, Zero, Negative, Gap, Unsigned, Other, Alias, Wrap, Pending, Replace };
  for (auto test : {Case::Match, Case::Zero, Case::Negative, Case::Gap, Case::Unsigned, Case::Other,
                    Case::Alias, Case::Wrap, Case::Pending, Case::Replace}) {
    SCOPED_TRACE(static_cast<int>(test));
    std::vector<uint32_t> code;
    if (test == Case::Pending) {
      code.insert(code.end(), {0xf4000004u, 0xfa000000u}); // s_load_dword s0, s[8:9], 0.
    }
    if (test == Case::Wrap) {
      code.insert(code.end(), {0xbf02ff00u, 0x7fffffffu,   // s_cmp_gt_i32 s0, INT32_MAX.
                               0x850180c1u,                // s_cselect_b32 s1, -1, 0.
                               0xbf04ff00u, 0x80000000u}); // s_cmp_lt_i32 s0, INT32_MIN.
    } else {
      const auto start = code.size();
      code.insert(code.end(), {0xbf028000u,   // s_cmp_gt_i32 s0, 0.
                               0x850180c1u,   // s_cselect_b32 s1, -1, 0.
                               0xbf048100u}); // s_cmp_lt_i32 s0, 1.
      if (test == Case::Negative) {
        code[start] = 0xbf02c200u;     // s_cmp_gt_i32 s0, -2.
        code[start + 2] = 0xbf04c100u; // s_cmp_lt_i32 s0, -1.
      } else if (test == Case::Gap) {
        code[start + 2] = 0xbf048000u; // s_cmp_lt_i32 s0, 0.
      } else if (test == Case::Unsigned) {
        code[start + 2] = 0xbf0a8100u; // s_cmp_lt_u32 s0, 1.
      } else if (test == Case::Other) {
        code[start + 2] = 0xbf048102u; // s_cmp_lt_i32 s2, 1.
      } else if (test == Case::Alias) {
        code[start] = 0xbf02c100u;     // s_cmp_gt_i32 s0, -1.
        code[start + 1] = 0x850080c1u; // s_cselect_b32 s0, -1, 0.
        code[start + 2] = 0xbf048000u; // s_cmp_lt_i32 s0, 0.
      }
    }
    code.push_back(test == Case::Zero ? 0xbf840006u : 0xbf850006u); // s_cbranch_scc0/1 exit.
    // Overwrite the selected mask, or drain any earlier count load.
    code.push_back(test == Case::Replace ? 0xbe810380u : 0xbf8cc07fu);
    const auto producer = code.size() * sizeof(uint32_t);
    code.insert(code.end(), {0xdc708000u, 0x00080100u}); // global_store_dword v0, v1, s[8:9].
    code.push_back(test == Case::Alias ? 0x87007e00u : 0x87017e01u); // AND mask with EXEC.
    code.push_back(test == Case::Zero ? 0xbf850001u : 0xbf840001u);  // s_cbranch_scc1/0 exit.
    code.push_back(0xbfa3ff03u); // s_waitcnt_depctr depctr_vm_vsrc(0).
    const auto consumer = code.size() * sizeof(uint32_t);
    code.insert(code.end(), {0xbe833d03u, 0xbf810000u}); // exit: OR_SAVEEXEC / S_ENDPGM.
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool conflict = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == producer &&
             diag.section_offset == consumer && diag.reg.cls == RegClass::EXEC;
    });
    EXPECT_EQ(conflict, test != Case::Match && test != Case::Zero && test != Case::Negative)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1B32SaveexecFamilyPreservesOldExecForNativeDsDrain) {
  for (const auto [saveexec, name] :
       {std::pair{0xbe843c00u, "and"}, std::pair{0xbe843f00u, "andn2"},
        std::pair{0xbe843d00u, "or"}, std::pair{0xbe843e00u, "xor"},
        std::pair{0xbe844100u, "nand"}}) {
    for (bool native_ds_wait : {false, true}) {
      SCOPED_TRACE(name);
      SCOPED_TRACE(native_ds_wait);
      const std::vector<uint32_t> code{
          0xbefe0381u, // s_mov_b32 exec_lo, 1.
          saveexec,    // sX = old EXEC; the Boolean operation may then change EXEC.
          0xbefe0304u, // s_mov_b32 exec_lo, s4 restores a nonzero mask.
          0xd8340000u,
          0u, // ds_write_b32 v0, v0.
          native_ds_wait ? 0xbf8cc07fu : 0xbf800000u,
          0xbefe0380u, // s_mov_b32 exec_lo, 0.
          0xbf810000u, // s_endpgm.
      };
      const auto report = analyze_rdna1_workgroup_id_x(code);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool source_warning = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 12 &&
               diag.section_offset == 24 && diag.reg.cls == RegClass::EXEC;
      });
      EXPECT_EQ(source_warning, !native_ds_wait) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Rdna1RestoredExecCannotSkipAValuSeparator) {
  for (bool clobber : {false, true}) {
    const std::vector<uint32_t> code{
        0xbe843c00u,                         // s_and_saveexec_b32 s4, s0
        clobber ? 0xbe840380u : 0xbf800000u, // s_mov_b32 s4, 0 or s_nop 0
        0x887e047eu,                         // s_or_b32 exec_lo, exec_lo, s4
        0xe1c40000u,
        0u,          // buffer_gl0_inv
        0xbf880001u, // s_cbranch_execz writer
        0x7e000000u, // v_nop
        0xbe843c00u, // s_and_saveexec_b32 s4, s0
        0xbf810000u,
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
             diag.producer_section_offset == 12 && diag.section_offset == 28;
    });
    EXPECT_EQ(hazard, clobber) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1ActivePartitionSurvivesReconvergence) {
  enum class Case { Intact, DifferentSource, ScalarClobber, ExecClobber, PendingResult };
  for (const auto test : {Case::Intact, Case::DifferentSource, Case::ScalarClobber,
                          Case::ExecClobber, Case::PendingResult}) {
    SCOPED_TRACE(static_cast<int>(test));
    std::vector<uint32_t> code{
        0xbe843c00u, // s_and_saveexec_b32 s4, s0
    };
    if (test == Case::PendingResult) {
      code.insert(code.end(), {0xf4000140u, 0xfa000000u}); // s_load_dword s5, s[0:1], 0
    }
    code.push_back(0x8905047eu); // s_xor_b32 s5, exec_lo, s4
    if (test == Case::ExecClobber) {
      code.push_back(0xbefe0380u); // s_mov_b32 exec_lo, 0
    }
    code.insert(code.end(), {
                                test == Case::DifferentSource ? 0xbe843f01u : 0xbe843f05u,
                                // s_andn2_saveexec_b32 s4, s1 or s5
                                0xbf880002u, // s_cbranch_execz restore
                                0x8a7e017eu, // s_andn2_b32 exec_lo, exec_lo, s1
                                0x887e7e01u, // s_or_b32 exec_lo, s1, exec_lo
                            });
    if (test == Case::ScalarClobber) {
      code.push_back(0xbe840380u); // s_mov_b32 s4, 0
    }
    code.push_back(0x887e047eu); // s_or_b32 exec_lo, exec_lo, s4
    const auto producer = code.size() * sizeof(uint32_t);
    code.insert(code.end(), {0xdc708000u, 0x007d0200u, // global_store_dword v[0:1], v2, off
                             0xbbfd0000u,              // s_waitcnt_vscnt null, 0
                             0xbefe0381u,              // s_mov_b32 exec_lo, 1
                             0xbf810000u});
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
             diag.producer_section_offset == producer && diag.section_offset == producer + 12;
    });
    EXPECT_EQ(hazard, test != Case::Intact) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1OrSaveexecRejoinsAnXorPartition) {
  enum class Case { Intact, ReversedXor, WrongSource, Clobber, Pending, SavedOldMask };
  for (auto test : {Case::Intact, Case::ReversedXor, Case::WrongSource, Case::Clobber,
                    Case::Pending, Case::SavedOldMask}) {
    SCOPED_TRACE(static_cast<int>(test));
    std::vector<uint32_t> code{
        0xbe843c00u, // s_and_saveexec_b32 s4, s0
        0x8904047eu, // s_xor_b32 s4, exec_lo, s4
        test == Case::WrongSource ? 0xbe843d01u : 0xbe843d04u,
        // s_or_saveexec_b32 s4, s1 or s4
    };
    if (test == Case::SavedOldMask) {
      // SAVEEXEC writes the pre-OR mask to s4. It may be empty.
      code.push_back(0xbefe0304u); // s_mov_b32 exec_lo, s4
    } else {
      if (test == Case::Pending) {
        code.insert(code.end(), {0xf4000100u, 0xfa000000u}); // s_load_dword s4, s[0:1], 0
      }
      code.push_back(test == Case::ReversedXor ? 0x897e7e04u : 0x897e047eu);
      // s_xor_b32 exec_lo, s4, exec_lo or s_xor_b32 exec_lo, exec_lo, s4
      if (test == Case::Clobber) {
        code.push_back(0xbe840380u); // s_mov_b32 s4, 0
      }
      code.push_back(0x887e047eu); // s_or_b32 exec_lo, exec_lo, s4
    }
    const auto producer = code.size() * sizeof(uint32_t);
    code.insert(code.end(), {0xdc708000u, 0x007d0200u, // global_store_dword v[0:1], v2, off
                             0xbbfd0000u,              // s_waitcnt_vscnt null, 0
                             0xbefe0381u,              // s_mov_b32 exec_lo, 1
                             0xbf810000u});
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
             diag.producer_section_offset == producer && diag.section_offset == producer + 12;
    });
    EXPECT_EQ(hazard, test != Case::Intact && test != Case::ReversedXor)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1RemovedLanesRejoinOnlyWithTheOriginalMask) {
  for (bool clobber : {false, true}) {
    const std::vector<uint32_t> code{
        0x8a7e007eu,                         // s_andn2_b32 exec_lo, exec_lo, s0
        0xbf890002u,                         // s_cbranch_execnz issue
        clobber ? 0xbe800380u : 0xbf800000u, // s_mov_b32 s0, 0 or s_nop 0
        0x887e007eu,                         // s_or_b32 exec_lo, exec_lo, s0
        0xd8340000u,
        0x00000100u, // ds_write_b32 v0, v1
        0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
        0xbefe0381u, // s_mov_b32 exec_lo, 1
        0xbf810000u,
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
             diag.producer_section_offset == 16 && diag.section_offset == 28;
    });
    EXPECT_EQ(hazard, clobber) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1PrimaryParityFollowsIndependentScalarSourceRelease) {
  enum class Path { Valu, Explicit, Bypass, ResultUse };
  for (const auto path : {Path::Valu, Path::Explicit, Path::Bypass, Path::ResultUse}) {
    SCOPED_TRACE(static_cast<int>(path));
    std::vector<uint32_t> code{
        0xbefe0381,             // s_mov_b32 exec_lo, 1
        0xd8d80000, 0x02000000, // ds_read_b32 v2, v0
        0xbf8cc17f,             // s_waitcnt lgkmcnt(1)
        0xbf068000,             // s_cmp_eq_u32 s0, 0
    };
    if (path == Path::Bypass) {
      code.push_back(0xbf850001); // s_cbranch_scc1 +1 skips the VALU.
    }
    // s_waitcnt_depctr vm_vsrc(0) or v_mov_b32 v3, v0
    code.push_back(path == Path::Explicit ? 0xbfa3ff03 : 0x7e060300);
    if (path == Path::ResultUse) {
      code.push_back(0x7e060302); // v_mov_b32 v3, v2 still needs the DS result.
    }
    code.insert(code.end(), {0xbefe0382, 0xbf810000}); // s_mov_b32 exec_lo, 2 and s_endpgm
    const auto image = waitcheck_test::make_gfx_code_object(
        code, EF_AMDGPU_MACH_AMDGCN_GFX1010, /*wave32=*/true, /*allocation_alias=*/false);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_rdna1_waitcnts_for_qualification(object, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto &fields = report.counter_underaccounting_diagnostics;
    const bool unmodeled = std::ranges::any_of(fields, [](const auto &d) {
      return d.wait_section_offset == 12 && d.counter == WaitCounterKind::Ds &&
             !d.has_required_dependency;
    });
    EXPECT_EQ(unmodeled, path == Path::Valu || path == Path::Explicit);
    const auto pending = [&](WaitCounterKind k) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &d) { return d.counter == k; });
    };
    EXPECT_EQ(pending(WaitCounterKind::VmVsrc), path == Path::Bypass) << diagnostic_summary(report);
    EXPECT_EQ(pending(WaitCounterKind::Ds), path == Path::ResultUse) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1ComplementaryDrainsExcludeOnlyTheRetiredDsResult) {
  enum class Arms { Complementary, ClobberSavedMask, MissingDrain };
  for (Arms arms : {Arms::Complementary, Arms::ClobberSavedMask, Arms::MissingDrain}) {
    SCOPED_TRACE(static_cast<unsigned>(arms));
    const bool clobber = arms == Arms::ClobberSavedMask;
    const bool missing = arms == Arms::MissingDrain;
    const std::vector<uint32_t> code{
        0xd8d80000u,
        0x02000000u,                         // ds_read_b32 v2, v0
        0x7e060300u,                         // v_mov_b32 v3, v0
        0xbe843c00u,                         // s_and_saveexec_b32 s4, s0
        0x8904047eu,                         // s_xor_b32 s4, exec_lo, s4
        0xbf880001u,                         // s_cbranch_execz +1
        0xbf8cc07fu,                         // s_waitcnt lgkmcnt(0)
        0xbe853d04u,                         // s_or_saveexec_b32 s5, s4
        clobber ? 0xbe85037eu : 0xbf800000u, // s_mov_b32 s5, exec_lo or s_nop 0
        0x897e057eu,                         // s_xor_b32 exec_lo, exec_lo, s5
        0xbf880001u,                         // s_cbranch_execz +1
        missing ? 0xbf800000u : 0xbf8cc07fu, // s_nop 0 or s_waitcnt lgkmcnt(0)
        0x887e057eu,                         // s_or_b32 exec_lo, exec_lo, s5
        0xd8340000u,
        0x00000100u, // ds_write_b32 v0, v1
        0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
        0x7e040301u, // v_mov_b32 v2, v1
        0xbf810000u, // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(
        code, EF_AMDGPU_MACH_AMDGCN_GFX1010, /*wave32=*/true, /*allocation_alias=*/false);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_rdna1_waitcnts_for_qualification(object, options);
    ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
    const auto &fields = report.counter_underaccounting_diagnostics;
    const auto last = std::ranges::find_if(fields, [](const auto &diag) {
      return diag.wait_section_offset == 60 && diag.counter == WaitCounterKind::Ds;
    });
    ASSERT_NE(last, fields.end());
    // With s0 == 0, clobbering s5 skips the second arm. Dropping
    // its wait also leaves the result pending at the final field.
    EXPECT_EQ(last->has_required_dependency, clobber || missing);
    EXPECT_EQ(last->required_count, (clobber || missing) ? 1u : 63u);
  }
}

TEST(WaitcheckTest, Rdna1XorSavedMaskDiesWhenExecChangesBeforeBranch) {
  for (bool partial_wait : {false, true}) {
    SCOPED_TRACE(partial_wait);
    std::vector<uint32_t> code{
        0xbefe0381u, // s_mov_b32 exec_lo, 1.
        0xbe843c00u, // s_and_saveexec_b32 s4, s0; s4 = 1.
        0xbefe0304u, // s_mov_b32 exec_lo, s4; exec = 1.
        0x8904047eu, // s_xor_b32 s4, exec_lo, s4; s4 = 0.
        0x877e007eu, // s_and_b32 exec_lo, exec_lo, s0 may empty EXEC.
        0xbf880001u, // s_cbranch_execz over the next instruction.
        partial_wait ? 0xbf800000u : 0xbf810000u,
        0x887e047eu, // s_or_b32 exec_lo, exec_lo, s4; zero edge stays empty.
        0xd8340000u,
        0u, // ds_write_b32 v0, v0; skipped on the zero edge.
    };
    if (partial_wait) {
      code.insert(code.end(), {0xd8340000u, 0x00000101u}); // ds_write_b32 v1, v1.
    }
    code.push_back(partial_wait ? 0xbf8cc17fu : 0xbf8cc07fu);
    const auto consumer = code.size() * sizeof(uint32_t);
    code.push_back(0xbefe0381u); // s_mov_b32 exec_lo, 1.
    code.push_back(0xbf810000u); // s_endpgm.
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 32 &&
             diag.section_offset == consumer && diag.reg.cls == RegClass::EXEC;
    })) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1NativeDsCompletionFollowsBranchesAcrossLayoutOrder) {
  // One arm of the diamond issues a DS write. Only an issued request
  // reaching the full wait on that arm has released its EXEC source.
  enum class Path { FullWait, PartialWait, BypassWait, EmptyExec };
  for (Path path : {Path::FullWait, Path::PartialWait, Path::BypassWait, Path::EmptyExec}) {
    for (bool producer_last : {false, true}) {
      SCOPED_TRACE(static_cast<int>(path));
      SCOPED_TRACE(producer_last);
      const uint32_t wait = path == Path::PartialWait ? 0xbf8cc17fu : 0xbf8cc07fu;
      std::vector<uint32_t> code{
          path == Path::EmptyExec ? 0xbefe0380u : 0xbefe0381u, // s_mov_b32 exec_lo, 0 or 1.
          0xbf068000u,                                         // s_cmp_eq_u32 s0, 0.
      };
      if (producer_last) {
        code.insert(
            code.end(),
            {
                0xbf850003u,     // s_cbranch_scc1 producer.
                wait,            // join: s_waitcnt lgkmcnt(0 or 1).
                0xbefe0382u,     // consumer: s_mov_b32 exec_lo, 2.
                0xbf810000u,     // s_endpgm.
                0xd8340000u, 0u, // producer: ds_write_b32 v0, v0.
                path == Path::BypassWait ? 0xbf82fffbu : 0xbf82fffau, // s_branch consumer or join.
            });
      } else {
        code.insert(
            code.end(),
            {
                0xbf850005u,     // s_cbranch_scc1 join.
                0xd8340000u, 0u, // producer: ds_write_b32 v0, v0.
                path == Path::BypassWait ? 0xbf800000u : 0xbf820002u, // s_nop or s_branch join.
                0xbefe0382u, // consumer: s_mov_b32 exec_lo, 2.
                0xbf810000u, // s_endpgm.
                wait,        // join: s_waitcnt lgkmcnt(0 or 1).
                0xbf82fffcu, // s_branch consumer.
            });
      }
      const auto report = analyze_rdna1_workgroup_id_x(code);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
               diag.producer_section_offset == (producer_last ? 24u : 12u) &&
               diag.section_offset == (producer_last ? 16u : 24u);
      });
      EXPECT_EQ(hazard, path != Path::FullWait) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Rdna1DispatchEntryBackedgeRetainsInitialUnsavedPath) {
  for (bool explicit_source_wait : {false, true}) {
    SCOPED_TRACE(explicit_source_wait);
    const std::vector<uint32_t> code{
        0xbefe0300u, // s_mov_b32 exec_lo, s0; workgroup zero skips the DS issue.
        0xd8340000u,
        0u, // ds_write_b32 v0, v0.
        explicit_source_wait ? 0xbfa3ff03u : 0xbf8cc07fu,
        0xbefe0381u, // s_mov_b32 exec_lo, 1; the skipped source is still pending.
        0xbfa3ff03u, // Retire the source before the loop backedge.
        0xbf068000u, // s_cmp_eq_u32 s0, 0.
        0xbf840003u, // s_cbranch_scc0 exit.
        0xbe803c80u, // s_and_saveexec_b32 s0, 0; save full EXEC for the second pass.
        0xbf82fff6u, // s_branch entry.
        0xbf800000u, // s_nop 0.
        0xbf810000u, // exit: s_endpgm.
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool source_warning = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 4 &&
             diag.section_offset == 16 && diag.reg.cls == RegClass::EXEC;
    });
    EXPECT_EQ(source_warning, !explicit_source_wait) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1XorSavedMaskPromotesOnlyOnEmptyExecEdge) {
  const std::vector<uint32_t> code{
      0xbefe0381u,              // s_mov_b32 exec_lo, 1.
      0xbe843c00u,              // s_and_saveexec_b32 s4, s0.
      0x8904047eu,              // s_xor_b32 s4, exec_lo, s4.
      0xbf880005u,              // s_cbranch_execz exit; fallthrough has s4 = 0.
      0xbefe0304u,              // s_mov_b32 exec_lo, s4.
      0xd9340000u, 0x00000302u, // ds_write_b64 v2, v[3:4] with empty EXEC.
      0xbf8cc07fu,              // s_waitcnt lgkmcnt(0) cannot retire the skipped source.
      0xbefe0381u,              // s_mov_b32 exec_lo, 1.
      0xbf810000u,              // exit: s_endpgm.
  };
  const auto report = analyze_rdna1_workgroup_id_x(code);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &diag) {
    return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 20 &&
           diag.section_offset == 32 && diag.reg.cls == RegClass::EXEC;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Rdna1OverwrittenVccCannotSupplyAnEmptyEdgeMask) {
  const std::vector<uint32_t> code{
      0xbeea3c00u,              // s_and_saveexec_b32 vcc_lo, s0
      0xbf820001u,              // s_branch overwrite
      0xbf810000u,              // s_endpgm
      0xbeea0380u,              // s_mov_b32 vcc_lo, 0
      0xbf880001u,              // s_cbranch_execz restore
      0xbf810000u,              // s_endpgm
      0x887e6a7eu,              // s_or_b32 exec_lo, exec_lo, vcc_lo
      0xdc708000u, 0x007d0200u, // global_store_dword v[0:1], v2, off
      0xbbfd0000u,              // s_waitcnt_vscnt null, 0
      0xbefe0381u,              // s_mov_b32 exec_lo, 1
      0xbf810000u,
  };
  const auto report = analyze_rdna1_workgroup_id_x(code);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &diag) {
    return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
           diag.producer_section_offset == 28 && diag.section_offset == 40;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Rdna1ScalarSourceWindowAfterIndependentMaskBranches) {
  enum class Guard { None, NearbyVcc, DistantExec };
  for (auto guard : {Guard::None, Guard::NearbyVcc, Guard::DistantExec}) {
    SCOPED_TRACE(static_cast<int>(guard));
    const bool incoming_guard = guard != Guard::None;
    for (bool reaches_write : {false, true}) {
      SCOPED_TRACE(reaches_write);
      std::vector<uint32_t> code;
      // Each diamond can leave a different scalar mask for later tests.
      // Enumerating all combinations before the load exceeds the replay budget.
      for (uint32_t reg = 8; reg < 24; ++reg) {
        code.push_back(0xbf068000u | reg);         // s_cmp_eq_u32 sN, 0
        code.push_back(0xbf850001u);               // s_cbranch_scc1 +1
        code.push_back(0xbe800381u | (reg << 16)); // s_mov_b32 sN, 1
      }
      if (incoming_guard) {
        // An earlier load may write s6 but cannot change either mask. Both
        // arms need active lanes at the guard. One can clear EXEC afterward.
        code.push_back(0xf4000180u); // s_load_dword s6, s[0:1], 0
        code.push_back(0xfa000000u);
        code.push_back(0xbf820000u); // s_branch into the mask test
        code.push_back(0xbe843c03u); // s_and_saveexec_b32 s4, s3
        if (guard == Guard::DistantExec) {
          // Put the EXEC guard beyond the bounded predecessor search.
          code.push_back(0xbf88000eu);             // s_cbranch_execz past the implicit write
          code.insert(code.end(), 4, 0xbf820000u); // s_branch to next block
        } else {
          code.push_back(0x876a057eu); // s_and_b32 vcc_lo, exec_lo, s5
          code.push_back(0xbf86000au); // s_cbranch_vccz past the implicit write
        }
        code.push_back(0xbf068000u); // s_cmp_eq_u32 s0, 0
        code.push_back(0xbf850001u); // s_cbranch_scc1 +1
        // One incoming mask can be empty or unknown at the merge.
        const uint32_t replace_exec =
            guard == Guard::DistantExec ? 0xbefe0302u : 0xbefe0380u; // s_mov exec_lo, s2 or 0
        code.push_back(reaches_write ? replace_exec : 0xbf800000u);  // or s_nop 0
      }
      const auto producer = code.size() * sizeof(uint32_t);
      code.insert(code.end(), {0xdc308000u, 0x067d0000u}); // global_load_dword v6, v[0:1], off
      code.push_back(incoming_guard || reaches_write ? 0xbe8403c1u
                                                     : 0xbe840380u); // s_mov_b32 s4, -1 or 0
      code.push_back(0x876a047eu); // s_and_b32 vcc_lo, exec_lo, s4
      code.push_back(0xbf860001u); // s_cbranch_vccz over the VALU or implicit EXEC write
      if (incoming_guard) {
        code.push_back(0x7e020280u); // v_mov_b32_e32 v1, 0 retires source capture
      }
      const auto consumer = code.size() * sizeof(uint32_t);
      code.push_back(0xbe853c00u); // s_and_saveexec_b32 s5, s0
      code.push_back(0xbfa3ff03u); // s_waitcnt_depctr depctr_vm_vsrc(0)
      for (uint32_t reg = 8; reg < 24; ++reg) {
        code.push_back(0x876a007eu | (reg << 8)); // s_and_b32 vcc_lo, exec_lo, sN
      }
      code.push_back(0xbf810000u);
      const auto report = analyze_rdna1_workgroup_id_x(code);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool source_warning = std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc &&
               diag.producer_section_offset == producer && diag.section_offset == consumer &&
               diag.reg.cls == RegClass::EXEC;
      });
      EXPECT_EQ(source_warning, reaches_write) << diagnostic_summary(report);

      if (incoming_guard) {
        // Put the source wait before the writer. The same short window
        // determines whether the emitted field has a dependency.
        const auto index = consumer / sizeof(uint32_t);
        std::swap(code[index], code[index + 1]);
        const auto image = waitcheck_test::make_gfx_code_object(
            code, EF_AMDGPU_MACH_AMDGCN_GFX1010, /*wave32=*/true, /*allocation_alias=*/false);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto waited = analyze_rdna1_waitcnts_for_qualification(object, options);
        ASSERT_TRUE(waited.passed()) << diagnostic_summary(waited);
        EXPECT_EQ(waited.counter_parity_fields_checked, 1u);
        EXPECT_EQ(waited.counter_parity_exact, reaches_write ? 1u : 0u);
        EXPECT_EQ(waited.counter_unmodeled_wait_observed, reaches_write ? 0u : 1u);
      }
    }
  }
}

TEST(WaitcheckTest, Rdna1ScalarSourceWindowIncludesEmptyBackedgeToProducer) {
  const std::vector<uint32_t> code{
      0xbefe0381u,              // s_mov_b32 exec_lo, 1
      0xdc308000u, 0x067d0000u, // global_load_dword v6, v[0:1], off
      0xbe8403c1u,              // s_mov_b32 s4, -1
      0x876a047eu,              // s_and_b32 vcc_lo, exec_lo, s4
      0xbf860001u,              // s_cbranch_vccz over the VALU
      0x7e020280u,              // v_mov_b32_e32 v1, 0
      0xbe853c00u,              // s_and_saveexec_b32 s5, s0
      0xbfa3ff03u,              // s_waitcnt_depctr depctr_vm_vsrc(0)
      0xbefe0380u,              // s_mov_b32 exec_lo, 0
      0xbf85fff6u,              // s_cbranch_scc1 to the load
      0xbf810000u,
  };
  const auto report = analyze_rdna1_workgroup_id_x(code);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &diag) {
    return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 4 &&
           diag.section_offset == 28 && diag.reg.cls == RegClass::EXEC;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Rdna1ScalarSourceWindowRejectsPendingMaskRestore) {
  for (bool wait_before_save : {false, true}) {
    SCOPED_TRACE(wait_before_save);
    const std::vector<uint32_t> code{
        0xf4000180u,
        0xfa000000u,                                  // s_load_dword s6, s[0:1], 0
        wait_before_save ? 0xbf8cc07fu : 0xbf800000u, // s_waitcnt lgkmcnt(0) or s_nop
        0xbe86037eu,                                  // s_mov_b32 s6, exec_lo
        0xbf8cc07fu,                                  // s_waitcnt lgkmcnt(0)
        0xbefe0306u,                                  // s_mov_b32 exec_lo, s6
        0xbf820000u,
        0xbf820000u,
        0xbf820000u,
        0xbf820000u, // move outside the window
        0xdc308000u,
        0x067d0000u, // global_load_dword v6, v[0:1], off
        0xbe8403c1u, // s_mov_b32 s4, -1
        0x876a047eu, // s_and_b32 vcc_lo, exec_lo, s4
        0xbf860001u, // s_cbranch_vccz over the VALU
        0x7e020280u, // v_mov_b32_e32 v1, 0
        0xbe853c00u, // s_and_saveexec_b32 s5, s0
        0xbf810000u,
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool source_warning = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 40 &&
             diag.section_offset == 64 && diag.reg.cls == RegClass::EXEC;
    });
    EXPECT_EQ(source_warning, !wait_before_save) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1DominatingSourceCanRetireBeforeWait) {
  for (bool skip_valu : {false, true}) {
    SCOPED_TRACE(skip_valu);
    const std::vector<uint32_t> code{
        0x876a057eu, // s_and_b32 vcc_lo, exec_lo, s5
        0xbf860008u, // s_cbranch_vccz exit
        0xdc308000u,
        0x067d0000u,                           // global_load_dword v6, v[0:1], off
        skip_valu ? 0xbe840380u : 0xbe8403c1u, // s_mov_b32 s4, 0 or -1
        0x876a047eu,                           // s_and_b32 vcc_lo, exec_lo, s4
        0xbf860001u,                           // s_cbranch_vccz wait
        0x7e020280u,                           // v_mov_b32_e32 v1, 0
        0xbfa3ff03u,                           // s_waitcnt_depctr depctr_vm_vsrc(0)
        0xbe853c00u,                           // s_and_saveexec_b32 s5, s0
        0xbf810000u,                           // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(
        code, EF_AMDGPU_MACH_AMDGCN_GFX1010, /*wave32=*/true, /*allocation_alias=*/false);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_rdna1_waitcnts_for_qualification(object, options);
    ASSERT_TRUE(report.passed()) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_fields_checked, 1u);
    EXPECT_EQ(report.counter_parity_exact, skip_valu ? 1u : 0u);
    EXPECT_EQ(report.counter_unmodeled_wait_observed, skip_valu ? 0u : 1u);
  }
}

TEST(WaitcheckTest, Rdna1ScalarSourceWindowKeepsLateMaskWritesFromPredecessors) {
  const std::vector<uint32_t> code{
      0xf4000100u, 0xfa000000u, // s_load_dword s4, s[0:1], 0
      0xbf820000u,              // s_branch into the producer block
      0xdc308000u, 0x067d0000u, // global_load_dword v6, v[0:1], off
      0xbe840380u,              // s_mov_b32 s4, 0 while s4 is still pending
      0x876a047eu,              // s_and_b32 vcc_lo, exec_lo, s4
      0xbf860001u,              // s_cbranch_vccz +1
      0xbe853c00u,              // s_and_saveexec_b32 s5, s0
      0xbf810000u,
  };
  const auto report = analyze_rdna1_workgroup_id_x(code);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &diag) {
    return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 12 &&
           diag.section_offset == 32 && diag.reg.cls == RegClass::EXEC;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Rdna1RepeatedVccFilterCannotDropAllGuardedLanes) {
  enum class Case { Intact, ChangedVcc, PendingVcc, ReplacedExec, Unguarded };
  for (auto path :
       {Case::Intact, Case::ChangedVcc, Case::PendingVcc, Case::ReplacedExec, Case::Unguarded}) {
    SCOPED_TRACE(static_cast<int>(path));
    std::vector<uint32_t> code{
        0xbe843c6au,              // s_and_saveexec_b32 s4, vcc_lo
        0xbf880009u,              // s_cbranch_execz exit
        0xdc788000u, 0x007d0200u, // global_store_dwordx4 v[0:1], v[2:5], off
        0xbf8c3f70u,              // s_waitcnt vmcnt(0)
        0x887e047eu,              // s_or_b32 exec_lo, exec_lo, s4
        0xbf800000u, 0xbf800000u, // s_nop 0, s_nop 0
        0xbe843c6au,              // s_and_saveexec_b32 s4, vcc_lo
        0xbf890001u,              // s_cbranch_execnz exit
        0x887e047eu,              // s_or_b32 exec_lo, exec_lo, s4
        0x7e000000u,              // exit: v_nop
        0xbf810000u,
    };
    if (path == Case::Unguarded) {
      code[1] = 0xbf800000u; // s_nop 0
    } else if (path == Case::ChangedVcc) {
      code[6] = 0xbeea0380u; // s_mov_b32 vcc_lo, 0
    } else if (path == Case::ReplacedExec) {
      code[6] = 0xbefe0301u; // s_mov_b32 exec_lo, s1
    } else if (path == Case::PendingVcc) {
      code[6] = 0xf4001a80u; // s_load_dword vcc_lo, s[0:1], 0x0
      code[7] = 0xfa000000u;
    }
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto conflict = [&](uint64_t offset) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &diag) {
        return diag.counter == WaitCounterKind::VmVsrc && diag.reg.cls == RegClass::EXEC &&
               diag.producer_section_offset == 8 && diag.section_offset == offset;
      });
    };
    EXPECT_TRUE(conflict(20)) << diagnostic_summary(report);
    EXPECT_TRUE(conflict(32)) << diagnostic_summary(report);
    EXPECT_EQ(conflict(40), path != Case::Intact) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Rdna1VccSavedMaskRestoreProvesNativeDsDrain) {
  for (bool native_ds_wait : {false, true}) {
    SCOPED_TRACE(native_ds_wait);
    const std::vector<uint32_t> code{
        0xbefe0381u, // s_mov_b32 exec_lo, 1.
        0xbeea3c00u, // s_and_saveexec_b32 vcc_lo, s0.
        0xbefe036au, // s_mov_b32 exec_lo, vcc_lo restores a nonzero mask.
        0xd8340000u,
        0u, // ds_write_b32 v0, v0.
        native_ds_wait ? 0xbf8cc07fu : 0xbf800000u,
        0xbefe0380u, // s_mov_b32 exec_lo, 0.
        0xbf810000u, // s_endpgm.
    };
    const auto report = analyze_rdna1_workgroup_id_x(code);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool source_warning = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.counter == WaitCounterKind::VmVsrc && diag.producer_section_offset == 12 &&
             diag.section_offset == 24 && diag.reg.cls == RegClass::EXEC;
    });
    EXPECT_EQ(source_warning, !native_ds_wait) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250FlatResultNeedsAVmemRouteToOrderTranslation) {
  // The returning dword overlaps the older load's address. Unknown FLAT may
  // return through LDS; a lane-private scratch dword uses VMEM instead.
  const std::vector<uint32_t> scratch{
      0xd71f0001u, 0x020100c1u, // v_mbcnt_lo_u32_b32 v1, -1, 0
      0x30060294u,              // v_lshlrev_b32_e32 v3, 20, v1
      0x7e040284u,              // v_mov_b32_e32 v2, 4
      0x500804e6u,              // v_add_nc_u64_e32 v[4:5], src_flat_scratch_base_lo, v[2:3]
  };
  for (bool private_address : {false, true}) {
    for (bool atomic : {false, true}) {
      for (int wait : {-1, 0, 1}) {
        SCOPED_TRACE(testing::Message() << private_address << ' ' << atomic << ' ' << wait);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(1, 25, 1), 1));
        if (private_address) {
          code.insert(code.end(), scratch.begin(), scratch.end());
        }
        const auto producer = code.size() * sizeof(uint32_t);
        append_inst(code, global_load_b32(14, 8));
        if (wait >= 0) {
          append_inst(code, s_wait_xcnt(wait));
        }
        const auto consumer = code.size() * sizeof(uint32_t);
        // flat_atomic_add_u32 v8, v[4:5], v3 th:TH_ATOMIC_RETURN
        if (atomic) {
          code.insert(code.end(), {0xec0d407cu, 0x01900008u, 0x00000004u});
        } else { // flat_load_b32 v8, v[4:5]
          code.insert(code.end(), {0xec05007cu, 8u, 4u});
        }
        append_inst(code, s_endpgm());
        const auto image =
            waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report =
            analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool found = std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
          return diagnostic.counter == WaitCounterKind::X &&
                 diagnostic.producer_section_offset == producer &&
                 diagnostic.section_offset == consumer;
        });
        EXPECT_EQ(found, !private_address && wait != 0) << diagnostic_summary(report);
        if (wait == 0) {
          EXPECT_EQ(report.counter_parity_exact, private_address ? 0u : 1u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250JoinedAtomicKeepsUnorderedIncomingSource) {
  for (bool scalar_first_path : {false, true}) {
    std::vector<uint32_t> program;
    // Only the fallthrough can issue the first VMEM. The branch itself drains
    // translation; a second candidate after the join is always visible.
    append_inst(program, sopp(34, 3)); // s_cbranch_scc1 over the load
    append_inst(program, global_load_b32(14, 8));
    if (scalar_first_path) {
      append_inst(program, s_load_b32(36, 2));
    }
    append_inst(program, global_load_b32(20, 16));
    append_inst(program, global_atomic_add_u32(8, 24, 124, true));
    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics_observed, 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
    EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
  }
}

TEST(WaitcheckTest, Gfx12ReturningAtomicsRetireOlderLoadsAtCapacity) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool buffer : {false, true}) {
      for (bool out_of_range : {false, true}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << buffer << '/' << out_of_range);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(9, 8));
        for (unsigned i = 0; i < 62; ++i) {
          append_inst(program, global_load_b32(0, 8));
        }
        const uint32_t dest = out_of_range ? 16 : 15;
        if (buffer) {
          append_inst(program, buffer_atomic_add_u32(dest));
        } else {
          append_inst(program, global_atomic_add_u32(dest, 8, 124, true));
        }
        const uint64_t consumer = program.size() * sizeof(uint32_t);
        append_inst(program, v_mov_b32(3, 9));
        append_inst(program, s_endpgm());
        const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool older_load_survives =
            std::ranges::any_of(report.diagnostics, [&](const auto &d) {
              return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
                     d.section_offset == consumer && d.reg.index == 9;
            });
        EXPECT_FALSE(older_load_survives) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, GenericGfx1250FixtureKeepsAllocationBoundsSeparate) {
  const auto image = waitcheck_test::make_gfx1250_code_object({0xbfb00000u});
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto found = scan_kernel_descriptors(image, object.text_sections().front()->sectionOffset(),
                                             object.text_sections().front()->size(),
                                             object.text_sections().front()->sectionHeaderIndex());
  EXPECT_EQ(found.size(), 2u);
  const auto kernels = waitcheck_kernels(object);
  ASSERT_EQ(kernels.size(), 1u);
  EXPECT_EQ(kernels[0].min_vgprs, 16u);
  EXPECT_EQ(kernels[0].max_vgprs, 1024u);
  EXPECT_EQ(kernels[0].max_memory_vgprs, 1024u);
  const auto exact = waitcheck_kernels_exact(object);
  ASSERT_EQ(exact.size(), 2u);
  EXPECT_NE(exact[0].descriptor_vaddr, exact[1].descriptor_vaddr);
  EXPECT_EQ(exact[0].entry_offset, exact[1].entry_offset);
  EXPECT_EQ(exact[0].min_vgprs, exact[0].max_vgprs);
  EXPECT_EQ(exact[1].min_vgprs, exact[1].max_vgprs);
  EXPECT_NE(exact[0].max_vgprs, exact[1].max_vgprs);
}

TEST(WaitcheckTest, Gfx11DescriptorsExposeOrdinaryMemoryAllocation) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1151}}) {
    SCOPED_TRACE(machine);
    const auto image = waitcheck_test::make_gfx_code_object({0xbfb00000u}, machine, /*wave32=*/true,
                                                            /*allocation_alias=*/false);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto exact = waitcheck_kernels_exact(object);
    ASSERT_EQ(exact.size(), 1u);
    EXPECT_EQ(exact[0].max_memory_vgprs, exact[0].max_vgprs);
    EXPECT_GT(exact[0].max_memory_vgprs, 0u);
  }
}

TEST(WaitcheckTest, Gfx1250ReturningAtomicRespectsVgprMsbDestinationBank) {
  for (bool buffer : {false, true}) {
    for (uint32_t allocation : {16u, 272u}) {
      SCOPED_TRACE(testing::Message() << buffer << '/' << allocation);
      std::vector<uint32_t> program;
      append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(1, 0, 0, 1)));
      const uint64_t atomic = program.size() * sizeof(uint32_t);
      if (buffer) {
        append_inst(program, buffer_atomic_add_u32(0));
      } else {
        append_inst(program, global_atomic_add_u32(0, 8, 124, true));
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      append_inst(program, v_mov_b32(1, 0));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(
          program, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true, allocation);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool pending_return = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Load && d.producer_section_offset == atomic &&
               d.section_offset == consumer && d.reg.index == 256;
      });
      EXPECT_EQ(pending_return, allocation == 272) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx12NullifiedGlobalAtomicSkipsPayloadAndAddressReads) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool out_of_range : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << out_of_range);
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(9, 4));
      const uint64_t atomic_pc = program.size() * sizeof(uint32_t);
      auto atomic = global_atomic_add_u32(out_of_range ? 16 : 15, 9, 124, true);
      atomic.vsrc = 9;
      append_inst(program, atomic);
      const uint64_t consumer_pc = program.size() * sizeof(uint32_t);
      append_inst(program, v_mov_b32(3, 9));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::Load &&
                                             d.producer_section_offset == 0 &&
                                             d.section_offset == atomic_pc && d.reg.index == 9;
                                    }),
                !out_of_range)
          << diagnostic_summary(report);
      EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
               d.section_offset == consumer_pc && d.reg.index == 9;
      })) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250DescriptorAloneProvesNullifiedMemoryResult) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(16, 8));
  const uint64_t consumer = program.size() * sizeof(uint32_t);
  append_inst(program, v_mov_b32(3, 16));
  append_inst(program, s_endpgm());
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                          true, /*allocation_alias=*/false);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna5, 0);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
    return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
           d.section_offset == consumer;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx12NullifiedAtomicDoesNotJustifyAnEmittedLoadWait) {
  for (bool out_of_range : {false, true}) {
    SCOPED_TRACE(out_of_range);
    std::vector<uint32_t> program;
    const uint32_t dest = out_of_range ? 16 : 15;
    append_inst(program, global_atomic_add_u32(dest, 8, 124, true));
    append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
    append_inst(program, v_mov_b32(3, dest));
    append_inst(program, s_endpgm());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_gfx12_with_vgpr_allocation(
        program, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true, 16, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.counter_parity_exact, out_of_range ? 0u : 1u);
    EXPECT_EQ(report.counter_unmodeled_wait_observed, out_of_range ? 1u : 0u);
  }
}

TEST(WaitcheckTest, Gfx12OutOfRangeOrdinaryLoadsDoNotReadTheirAddresses) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (unsigned kind = 0; kind < 3; ++kind) {
      for (bool out_of_range : {false, true}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << kind << '/' << out_of_range);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(8, 4));
        const uint64_t second = program.size() * sizeof(uint32_t);
        const uint32_t dest = out_of_range ? 16 : 15;
        if (kind == 0) {
          append_inst(program, global_load_b32(dest, 8));
        } else if (kind == 1) {
          auto load = std::bit_cast<rdna4::VbufferMachineInst>(
              std::array<uint32_t, 3>{0xC4050000U, 0, 0}); // buffer_load_b32
          load.vdata = dest;
          load.vaddr = 8;
          load.rsrc = 40;
          load.soffset = 124;
          load.offen = 1;
          append_inst(program, load);
        } else {
          program.insert(program.end(), {0xEC05007CU, dest, 8u}); // flat_load_b32
        }
        const uint64_t consumer = program.size() * sizeof(uint32_t);
        append_inst(program, v_mov_b32(3, 8));
        append_inst(program, s_endpgm());
        const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool address_hazard = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.producer_section_offset == 0 && d.section_offset == second && d.reg.index == 8;
        });
        EXPECT_EQ(address_hazard, !out_of_range) << diagnostic_summary(report);
        EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.producer_section_offset == 0 && d.section_offset == consumer && d.reg.index == 8;
        })) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx12OutOfRangeDsResultsNullifyAddressAndPayloadReads) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool returning_atomic : {false, true}) {
      for (bool out_of_range : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << machine << '/' << returning_atomic << '/' << out_of_range);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(8, 4));
        const uint64_t ds_pc = program.size() * sizeof(uint32_t);
        const uint8_t dest = returning_atomic ? (out_of_range ? 16 : 15) : (out_of_range ? 15 : 14);
        const uint16_t op = returning_atomic ? rdna4::kDsAddRtnU32Vds : rdna4::kDsLoad2addrB32Vds;
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          append_inst(program, cdna5::build_vds(op, {.addr = 8, .data0 = 8, .vdst = dest}));
        } else {
          append_inst(program, rdna4::build_vds(op, {.addr = 8, .data0 = 8, .vdst = dest}));
        }
        const uint64_t source_consumer = program.size() * sizeof(uint32_t);
        append_inst(program, v_mov_b32(3, 8));
        const uint64_t result_consumer = program.size() * sizeof(uint32_t);
        append_inst(program, v_mov_b32(4, dest));
        append_inst(program, s_endpgm());
        const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::Load &&
                                               d.producer_section_offset == 0 &&
                                               d.section_offset == ds_pc && d.reg.index == 8;
                                      }),
                  !out_of_range)
            << diagnostic_summary(report);
        EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
                 d.section_offset == source_consumer && d.reg.index == 8;
        })) << diagnostic_summary(report);
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::Ds &&
                                               d.producer_section_offset == ds_pc &&
                                               d.section_offset == result_consumer &&
                                               d.reg.index == dest;
                                      }),
                  !out_of_range)
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx115xOutOfRangeVopdSourcePreservesIndexModuloFour) {
  for (uint32_t machine : {EF_AMDGPU_MACH_AMDGCN_GFX1150, EF_AMDGPU_MACH_AMDGCN_GFX1151}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << waited);
      std::vector<uint32_t> program{0xd8d80000u, 0x02000004u}; // ds_load_b32 v2,v4
      if (waited) {
        program.push_back(0xbf89fc07u); // s_waitcnt lgkmcnt(0)
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      program.insert(program.end(), {0xca100122u, 0x04040108u}); // v_dual_mov v4,v34 :: v5,v8
      program.push_back(0xbf89fc07u);
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(
          program, machine, rocjitsu::IsaFamily::Rdna3_5, true, 32);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Ds && d.producer_section_offset == 0 &&
               d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 2;
      });
      EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1100OutOfRangeValuTupleAndVopdSources) {
  for (bool vopd : {false, true}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << vopd << '/' << waited);
      std::vector<uint32_t> program{0xd8d80000u, 0x01000004u}; // ds_load_b32 v1,v4
      if (waited) {
        program.push_back(0xbf89fc07u); // s_waitcnt lgkmcnt(0)
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      if (vopd) {
        program.insert(program.end(), {0xca100121u, 0x04040102u}); // v_dual_mov v4,v33 :: v5,v2
      } else {
        // The first source is v[7:8], crossing this wave's v0-v7 allocation.
        append_inst(program,
                    rdna3::build_vop3(rdna3::kVAddF64Vop3, {.vdst = 4, .src0 = 263, .src1 = 258}));
      }
      program.push_back(0xbf89fc07u);
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1100,
                                                             rocjitsu::IsaFamily::Rdna3, true, 8);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Ds && d.producer_section_offset == 0 &&
               d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 1;
      });
      EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1201OutOfRangeValuTupleDropsImpossibleEncodedUse) {
  for (uint32_t destination : {1u, 7u}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << destination << '/' << waited);
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(destination, 2));
      if (waited) {
        append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      program.push_back(0x3e080080u | (7u << 9)); // v_lshlrev_b64 v[4:5],0,v[7:8]
      append_inst(program, sopp(64, 0));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                             rocjitsu::IsaFamily::Rdna4, true, 8);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Load && d.section_offset == consumer &&
               d.reg.cls == RegClass::VGPR && d.reg.index == destination;
      });
      EXPECT_EQ(count, !waited && destination == 1 ? 1 : 0) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1201D16StoreAddressFallbackReadsBothHalves) {
  for (bool waited : {false, true}) {
    SCOPED_TRACE(waited);
    std::vector<uint32_t> program{0xee08007cu, 0u, 2u}; // global_load_d16_b16 v0,v[2:3],off
    if (waited) {
      append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
    }
    const uint64_t consumer = program.size() * sizeof(uint32_t);
    program.insert(program.end(), {0xee094004u, 0u, 32u});
    // global_store_d16_hi_b16 v32,v0,s[4:5]; v32 aliases address v0.
    append_inst(program, sopp(64, 0));
    append_inst(program, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                           rocjitsu::IsaFamily::Rdna4, true, 8);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
             d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 0;
    });
    EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1100True16FallbackUnionsSourceHalves) {
  enum class Sources { AliasedAndDirect, FallbackOnly, Direct };
  for (Sources sources : {Sources::AliasedAndDirect, Sources::FallbackOnly, Sources::Direct}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << static_cast<int>(sources) << '/' << waited);
      std::vector<uint32_t> program{0xd5d74000u, 0x02010104u}; // v_log_f16 v0.h,v4.l
      if (waited) {
        program.push_back(0xbf880f9fu); // depctr_va_vdst(0)
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      const uint32_t second = sources == Sources::FallbackOnly ? 0x02020510u : 0x02020110u;
      program.insert(program.end(),
                     {0xd5350804u, sources == Sources::Direct ? 0x02020100u : second});
      append_inst(program, s_endpgm());
      const auto image = waitcheck_test::make_gfx_code_object(
          program, EF_AMDGPU_MACH_AMDGCN_GFX1100, /*wave32=*/true,
          /*allocation_alias=*/false);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == 0 &&
               d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 0;
      });
      EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
    }
  }
}

void check_gfx1250_direct_valu_allocation(std::array<uint32_t, 2> ops) {
  struct Case {
    uint32_t allocated;
    bool dynamic;
    bool branch;
  };
  for (uint32_t op : ops) {
    for (const auto test : {Case{32, false, false}, Case{512, false, false}, Case{32, true, false},
                            Case{32, false, true}}) {
      SCOPED_TRACE(testing::Message()
                   << op << '/' << test.allocated << '/' << test.dynamic << '/' << test.branch);
      std::vector<uint32_t> program;
      if (test.dynamic) {
        program.push_back(0xbe805308u); // s_alloc_vgpr s8
      }
      append_inst(program, global_load_b32(1, 2));
      if (test.branch) {
        program.push_back(0xbfa20001u); // s_cbranch_scc1 can leave bank zero selected.
      }
      program.push_back(0xbf860040u); // s_set_vgpr_msb 64 selects v256 and v1.
      const size_t valu_pc = 4 * program.size();
      program.push_back(op);
      program.push_back(0xbf860000u); // s_set_vgpr_msb 0
      const size_t user_pc = 4 * program.size();
      program.push_back(0x7e080301u); // v_mov_b32 v4, v1
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(
          program, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true, test.allocated);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto uses_load = [&](size_t pc) {
        return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.section_offset == pc && d.counter == WaitCounterKind::Load &&
                 d.reg == (RegisterRef{RegClass::VGPR, 1, 1}) &&
                 d.access == WaitcheckAccessKind::Use;
        });
      };
      EXPECT_EQ(uses_load(valu_pc), test.allocated >= 257 || test.dynamic || test.branch)
          << diagnostic_summary(report);
      EXPECT_TRUE(uses_load(user_pc)) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250SwapRequiresTwoAllocatedDestinations) {
  // v_swap_b32 v0, v1 and v_permlane16_swap_b32 v0, v1
  check_gfx1250_direct_valu_allocation({0x7e00cb01u, 0x7e009301u});
}

TEST(WaitcheckTest, Gfx1250DiscardedValuKeepsLaterDependencies) {
  // v_mov_b32 v0, v1 and v_add_nc_u32 v0, 0, v1
  check_gfx1250_direct_valu_allocation({0x7e000301u, 0x4a000280u});
}

TEST(WaitcheckTest, Gfx1250WritelaneDoesNotReadAnAllocationFallback) {
  for (bool dynamic : {false, true}) {
    SCOPED_TRACE(dynamic);
    std::vector<uint32_t> program;
    if (dynamic) {
      program.push_back(0xbe805308u); // s_alloc_vgpr s8
    }
    append_inst(program, global_load_b32(0, 2));
    append_inst(program, sopp(69, 0)); // s_wait_xcnt 0 isolates the load result.
    program.insert(program.end(), {0xd761007cu, 0x0201020du}); // v_writelane_b32 v124, s13, 1
    program.insert(program.end(), {0xd760000du, 0x0201037cu}); // v_readlane_b32 s13, v124, 1
    program.insert(program.end(), {0xd7610000u, 0x0201020du}); // v_writelane_b32 v0, s13, 1
    append_inst(program, s_endpgm());
    const auto report =
        analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                           rocjitsu::IsaFamily::Cdna5, true, dynamic ? 128 : 32);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
    EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
    EXPECT_TRUE(report.diagnostics[0].instruction.starts_with("v_readlane"));
    EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
    EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
    EXPECT_TRUE(report.diagnostics[1].instruction.starts_with("v_writelane"));
  }
}

TEST(WaitcheckTest, Gfx1250OutOfRangeValuSourceKeepsSelectedBankPossible) {
  for (bool vopd : {false, true}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << vopd << '/' << waited);
      std::vector<uint32_t> program;
      append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
      const uint64_t producer = program.size() * sizeof(uint32_t);
      append_inst(program, global_load_b32(1, 2)); // Result v257 in the selected bank.
      if (waited) {
        append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
      }
      append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(1, 1, 1, 0)));
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      if (vopd) {
        program.insert(program.end(), {0xca100121u, 0x04040102u}); // Source v289.
      } else {
        program.push_back(0x3e084080u); // Wide source v[288:289].
      }
      append_inst(program, sopp(64, 0));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             rocjitsu::IsaFamily::Cdna5, true, 272);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Load && d.producer_section_offset == producer &&
               d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 257;
      });
      EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx12OutOfRangeGlobalAddtidDoesNotReadPendingScalarAddress) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool out_of_range : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << out_of_range);
      std::vector<uint32_t> program;
      append_inst(program, s_load_b32(8, 0));
      const uint64_t load_pc = program.size() * sizeof(uint32_t);
      const uint8_t dest = out_of_range ? 16 : 15;
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        append_inst(program, cdna5::build_vglobal(cdna5::kGlobalLoadAddtidB32Vglobal,
                                                  {.saddr = 8, .vdst = dest}));
      } else {
        append_inst(program, rdna4::build_vglobal(rdna4::kGlobalLoadAddtidB32Vglobal,
                                                  {.saddr = 8, .vdst = dest}));
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      append_inst(program, s_mov_b32(12, 8));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto source_warning = [&](uint64_t pc) {
        return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::Km && d.producer_section_offset == 0 &&
                 d.section_offset == pc && d.reg.index == 8;
        });
      };
      EXPECT_EQ(source_warning(load_pc), !out_of_range) << diagnostic_summary(report);
      EXPECT_TRUE(source_warning(consumer)) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx12NullifiedDsResultKeepsAnOlderDsCounterPosition) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool returning_atomic : {false, true}) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << returning_atomic << '/' << wait);
        std::vector<uint32_t> program;
        append_inst(program, ds_load_b32(2, 4));
        const uint16_t op = returning_atomic ? rdna4::kDsAddRtnU32Vds : rdna4::kDsLoad2addrB32Vds;
        const uint8_t dest = returning_atomic ? 16 : 15;
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          append_inst(program, cdna5::build_vds(op, {.addr = 4, .data0 = 5, .vdst = dest}));
        } else {
          append_inst(program, rdna4::build_vds(op, {.addr = 4, .data0 = 5, .vdst = dest}));
        }
        if (wait) {
          append_inst(program, sopp(70, 1)); // Oldest DS result is one slot behind.
        }
        const uint64_t consumer = program.size() * sizeof(uint32_t);
        append_inst(program, v_mov_b32(3, 2));
        append_inst(program, s_endpgm());
        const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::Ds &&
                                               d.producer_section_offset == 0 &&
                                               d.section_offset == consumer && d.reg.index == 2;
                                      }),
                  !wait)
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx12OutOfRangeD16LoadsDoNotReadTheirAddresses) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool scratch : {false, true}) {
      for (bool high : {false, true}) {
        for (bool out_of_range : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << machine << '/' << scratch << '/' << high << '/' << out_of_range);
          std::vector<uint32_t> program;
          append_inst(program, global_load_b32(8, 4));
          const uint64_t second = program.size() * sizeof(uint32_t);
          const uint8_t dest = out_of_range ? 16 : 15;
          if (scratch) {
            append_inst(program, rdna4::build_vscratch(high ? rdna4::kScratchLoadD16HiB16Vscratch
                                                            : rdna4::kScratchLoadD16B16Vscratch,
                                                       {.vdst = dest, .sve = 1, .vaddr = 8}));
          } else {
            append_inst(program, rdna4::build_vglobal(high ? rdna4::kGlobalLoadD16HiB16Vglobal
                                                           : rdna4::kGlobalLoadD16B16Vglobal,
                                                      {.vdst = dest, .vaddr = 8}));
          }
          const uint64_t consumer = program.size() * sizeof(uint32_t);
          append_inst(program, v_mov_b32(3, 8));
          append_inst(program, s_endpgm());
          const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          const bool address_hazard = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
            return d.producer_section_offset == 0 && d.section_offset == second && d.reg.index == 8;
          });
          EXPECT_EQ(address_hazard, !out_of_range) << diagnostic_summary(report);
          EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
            return d.producer_section_offset == 0 && d.section_offset == consumer &&
                   d.reg.index == 8;
          })) << diagnostic_summary(report);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx12NullifiedFlatStillOccupiesAnOlderLoadsCounterPosition) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool wait : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << wait);
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(2, 8));
      append_inst(program, flat_load_b32(16)); // Beyond the 16-VGPR allocation.
      if (wait) {
        append_inst(program, sopp(64, 1)); // Older load is one position behind FLAT.
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      append_inst(program, v_mov_b32(3, 2));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::Load &&
                                             d.producer_section_offset == 0 &&
                                             d.section_offset == consumer && d.reg.index == 2;
                                    }),
                !wait)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx12NullifiedVmemStillOccupiesAnOlderLoadsCounterPosition) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (unsigned kind = 0; kind < 6; ++kind) {
      for (bool wait : {false, true}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << kind << '/' << wait);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(2, 8));
        if (kind == 1) {
          auto load = std::bit_cast<rdna4::VbufferMachineInst>(
              std::array<uint32_t, 3>{0xC4050000U, 0, 0}); // buffer_load_b32
          load.vdata = 16;                                 // Beyond the 16-VGPR allocation.
          load.vaddr = 8;
          load.rsrc = 40;
          load.soffset = 124;
          load.offen = 1;
          append_inst(program, load);
        } else if (kind == 0) {
          append_inst(program, global_load_b32(16, 8));
        } else if (kind == 2) {
          append_inst(program, global_atomic_add_u32(16, 8, 124, true));
        } else if (kind == 3) {
          append_inst(program, buffer_atomic_add_u32(16));
        } else if (kind == 4) {
          append_inst(program, rdna4::build_vglobal(rdna4::kGlobalLoadD16B16Vglobal,
                                                    {.vdst = 16, .vaddr = 8}));
        } else {
          append_inst(program, rdna4::build_vscratch(rdna4::kScratchLoadD16B16Vscratch,
                                                     {.vdst = 16, .sve = 1, .vaddr = 8}));
        }
        if (wait) {
          append_inst(program, sopp(64, 1));
        }
        const uint64_t consumer = program.size() * sizeof(uint32_t);
        append_inst(program, v_mov_b32(3, 2));
        append_inst(program, s_endpgm());
        const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::Load &&
                                               d.producer_section_offset == 0 &&
                                               d.section_offset == consumer && d.reg.index == 2;
                                      }),
                  !wait)
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx12NullifiedVmemWithoutOlderRequestDoesNotJustifyWait) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (unsigned kind = 0; kind < 6; ++kind) {
      SCOPED_TRACE(testing::Message() << machine << '/' << kind);
      std::vector<uint32_t> program;
      if (kind == 1) {
        auto load = std::bit_cast<rdna4::VbufferMachineInst>(
            std::array<uint32_t, 3>{0xC4050000U, 0, 0}); // buffer_load_b32
        load.vdata = 16;
        load.vaddr = 8;
        load.rsrc = 40;
        load.soffset = 124;
        load.offen = 1;
        append_inst(program, load);
      } else if (kind == 0) {
        append_inst(program, global_load_b32(16, 8));
      } else if (kind == 2) {
        append_inst(program, global_atomic_add_u32(16, 8, 124, true));
      } else if (kind == 3) {
        append_inst(program, buffer_atomic_add_u32(16));
      } else if (kind == 4) {
        append_inst(program, rdna4::build_vglobal(rdna4::kGlobalLoadD16B16Vglobal,
                                                  {.vdst = 16, .vaddr = 8}));
      } else {
        append_inst(program, rdna4::build_vscratch(rdna4::kScratchLoadD16B16Vscratch,
                                                   {.vdst = 16, .sve = 1, .vaddr = 8}));
      }
      append_inst(program, sopp(64, 0));
      append_inst(program, s_endpgm());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report =
          analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.counter_parity_exact, 0u) << diagnostic_summary(report);
      EXPECT_EQ(report.counter_unmodeled_wait_observed, 1u) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx12NullifiedFlatWithoutOlderRequestDoesNotJustifyWait) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    std::vector<uint32_t> program;
    append_inst(program, flat_load_b32(16));
    append_inst(program, sopp(64, 0));
    append_inst(program, s_endpgm());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report =
        analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.counter_parity_exact, 0u) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_unmodeled_wait_observed, 1u) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1201FlatChecksAddressBeforeQueueCapacityAdmission) {
  for (unsigned younger : {61u, 62u}) {
    for (bool wait : {false, true}) {
      SCOPED_TRACE(testing::Message() << younger << '/' << wait);
      std::vector<uint32_t> program;
      append_global_load_b64_v8_v7_s0_offset16(program);
      for (unsigned i = 0; i < younger; ++i) {
        append_inst(program, global_load_b32(0, 4));
      }
      if (wait) {
        append_inst(program, sopp(64, 0));
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      append_inst(program, flat_load_b32(1)); // Address v[8:9] reads the oldest load.
      append_inst(program, s_endpgm());
      const auto image = waitcheck_test::make_gfx1201_code_object(program);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::Load &&
                                             d.producer_section_offset == 0 &&
                                             d.section_offset == consumer && d.reg.index == 8;
                                    }),
                !wait)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx12BufferTfeStatusWordParticipatesInResultBounds) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (bool tfe : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << tfe);
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(8, 4));
      const uint64_t load_pc = program.size() * sizeof(uint32_t);
      auto load = std::bit_cast<rdna4::VbufferMachineInst>(
          std::array<uint32_t, 3>{0xC4050000U, 0, 0}); // buffer_load_b32
      load.vdata = 15;
      load.vaddr = 8;
      load.rsrc = 40;
      load.soffset = 124;
      load.offen = 1;
      load.tfe = tfe;
      append_inst(program, load);
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::Load &&
                                             d.producer_section_offset == 0 &&
                                             d.section_offset == load_pc && d.reg.index == 8;
                                    }),
                !tfe)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1201FormattedLoadUsesOpcodeResultWidthBeforeAddressRead) {
  for (uint32_t dest : {14u, 15u}) {
    SCOPED_TRACE(dest);
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(8, 4));
    const uint64_t load_pc = program.size() * sizeof(uint32_t);
    auto load = std::bit_cast<rdna4::VbufferMachineInst>(
        std::array<uint32_t, 3>{0xC4204000U, 0, 0}); // tbuffer_load_format_xy
    load.vdata = dest;
    load.vaddr = 8;
    load.rsrc = 40;
    load.soffset = 124;
    load.offen = 1;
    append_inst(program, load);
    append_inst(program, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                           rocjitsu::IsaFamily::Rdna4, true, 16);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &d) {
                                    return d.counter == WaitCounterKind::Load &&
                                           d.producer_section_offset == 0 &&
                                           d.section_offset == load_pc && d.reg.index == 8;
                                  }),
              dest == 14)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1201CompactWave64MemoryResultUsesPhysicalExtent) {
  for (uint32_t dest : {14u, 15u}) {
    SCOPED_TRACE(dest);
    std::vector<uint32_t> program;
    auto load = std::bit_cast<rdna4::VglobalMachineInst>(
        std::array<uint32_t, 3>{0xEE15C000U, 0, 0}); // global_load_tr_b128
    load.vdst = dest;
    load.vaddr = 8;
    load.saddr = 124;
    append_inst(program, load);
    const uint64_t consumer = program.size() * sizeof(uint32_t);
    append_inst(program, v_mov_b32(3, dest));
    append_inst(program, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                           rocjitsu::IsaFamily::Rdna4, false, 16);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool pending_return = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
             d.section_offset == consumer && d.reg.index == dest;
    });
    EXPECT_EQ(pending_return, dest == 14) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250AtomicParityKeepsCompanionCompletionAndOlderCredits) {
  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (bool companion_load_zero : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(14, 8));
    append_inst(program, s_wait_xcnt_0());
    if (companion_load_zero) {
      append_inst(program, sopp(64, 0));
    }
    append_inst(program, global_atomic_add_u32(6, 16));
    const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5, options);
    EXPECT_EQ(report.diagnostics_observed, 0u) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_exact, companion_load_zero ? 0u : 1u);
  }

  // The first atomic does not create another ordinary translation to flush.
  // X(1) retires the older load and may leave the atomic outstanding.
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(14, 8));
  append_inst(program, global_atomic_add_u32(6, 16));
  append_inst(program, s_wait_xcnt(1));
  append_inst(program, global_atomic_add_u32(12, 20));
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5, options);
  EXPECT_EQ(report.diagnostics_observed, 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_exact, 1u);
}

TEST(WaitcheckTest, Gfx1250ScalarPrefetchRequiresPriorTranslationDrain) {
  for (bool drain : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(1, 8));
    if (drain) {
      append_inst(program, s_wait_xcnt_0());
    }
    append_inst(program, s_prefetch_data());
    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported);
    EXPECT_EQ(report.diagnostics_observed, drain ? 0u : 1u);
    if (!drain) {
      ASSERT_FALSE(report.diagnostics.empty());
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
      EXPECT_EQ(report.diagnostics[0].required_count, 0u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250ParityAttributesOnlyEnabledScalarPrefetch) {
  for (const bool enabled : {false, true}) {
    for (const bool initial_scalar_load : {false, true}) {
      std::vector<uint32_t> program;
      append_inst(program, s_setreg_imm32_b32(hwreg(1, 24, 1), unsigned(enabled)));
      if (initial_scalar_load) {
        append_inst(program, s_load_b32(8, 0));
      } else {
        append_inst(program, global_load_b32(1, 8));
      }
      append_inst(program, s_wait_xcnt_0());
      append_inst(program, v_mov_b32(20, 21));
      append_inst(program, s_prefetch_data());
      TestCodeObject object(program);
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.counter_parity_exact, enabled ? 1u : 0u);
      EXPECT_EQ(report.counter_unmodeled_wait_observed, enabled ? 0u : 1u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250PrefetchUsesTheOutstandingTranslationAfterCompanionWaits) {
  for (bool enable : {false, true}) {
    for (bool reverse : {false, true}) {
      for (bool separated : {false, true}) {
        for (bool x_wait : {false, true}) {
          for (unsigned load_count : {0u, 1u}) {
            SCOPED_TRACE(testing::Message() << enable << ", " << reverse << ", " << separated
                                            << ", " << x_wait << ", " << load_count);
            std::vector<uint32_t> program;
            append_inst(program, s_setreg_imm32_b32(hwreg(1, 24, 1), unsigned(enable)));
            append_inst(program, global_load_b32(1, 8));
            if (reverse) {
              append_inst(program, sopp(64, load_count));
            } else if (x_wait) {
              append_inst(program, s_wait_xcnt_0());
            }
            if (separated) {
              append_inst(program, v_mov_b32(20, 21));
            }
            if (!reverse) {
              append_inst(program, sopp(64, load_count));
            } else if (x_wait) {
              append_inst(program, s_wait_xcnt_0());
            }
            append_inst(program, s_prefetch_data());
            WaitcheckOptions options;
            options.check_counter_parity = true;
            TestCodeObject object(program);
            const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
            ASSERT_TRUE(report.supported) << report.analysis_error;
            EXPECT_EQ(report.diagnostics_observed, unsigned(enable && !x_wait && load_count));
            if (!enable || (!x_wait && load_count)) {
              EXPECT_EQ(report.counter_parity_exact, 0u);
              continue;
            }
            const bool sequential_drains = x_wait && !load_count && separated;
            EXPECT_EQ(report.counter_parity_exact, sequential_drains ? 0u : 1u);
            if (x_wait && !sequential_drains) {
              const auto &rows = report.counter_underaccounting_diagnostics;
              ASSERT_EQ(rows.size(), 1u);
              EXPECT_EQ(rows.front().counter,
                        load_count ? WaitCounterKind::Load : WaitCounterKind::X);
            }
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250PrefetchPartialCompanionLeavesTheYoungerTranslationForX) {
  WaitcheckOptions options;
  options.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1250;
  options.check_counter_parity = true;
  for (bool x_wait : {false, true}) {
    for (unsigned load_count : {0u, 1u, 2u}) {
      SCOPED_TRACE(testing::Message() << x_wait << ", " << load_count);
      std::vector<uint32_t> program;
      append_inst(program, s_setreg_imm32_b32(hwreg(1, 24, 1), 1));
      append_inst(program, global_load_b32(1, 8));
      append_inst(program, global_load_b32(2, 10));
      if (x_wait) {
        append_inst(program, s_wait_xcnt_0());
      }
      append_inst(program, sopp(64, load_count));
      append_inst(program, s_prefetch_data());
      TestCodeObject object(program);
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics_observed, x_wait ? 0u : load_count);
      EXPECT_EQ(report.counter_parity_exact, unsigned(x_wait || load_count == 0));
      if (x_wait) {
        ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
        EXPECT_EQ(report.counter_underaccounting_diagnostics.front().counter,
                  load_count ? WaitCounterKind::Load : WaitCounterKind::X);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250ScalarPrefetchHonorsExplicitEnable) {
  for (bool enabled : {false, true}) {
    for (bool idle : {false, true}) {
      std::vector<uint32_t> program;
      append_inst(program, s_setreg_imm32_b32(hwreg(1, 24, 1), unsigned(enabled)));
      if (idle) {
        append_inst(program, s_wait_idle());
      }
      append_inst(program, global_load_b32(1, 8));
      append_inst(program, s_prefetch_data());
      const auto report = analyze_gfx1250_normal(program);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.diagnostics_observed, enabled ? 1u : 0u) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250ReportsXcntBeforeScalarPrefetchBaseOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_prefetch_data());
  append_inst(program, s_mov_b32(0, 128));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 0, 1}));
}

TEST(WaitcheckTest, Gfx1250VmemTranslationOrderingHandlesVmemDestinationOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(4, 8));
  append_inst(program, global_load_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250NullSaddrGlobalTracksBothVaddrRegisters) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(4, 2, 124));
  append_inst(program, v_mov_b32(3, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 3, 1}));
}

TEST(WaitcheckTest, Gfx1250VmemOrderingHandlesNullSaddrVaddrHighOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(4, 2, 124));
  append_inst(program, global_load_b32(3, 10, 124));
  append_inst(program, v_mov_b32(2, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250PartialXcntAcrossFallthroughJoinRetiresOldestTranslation) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 6)); // s_cbranch_scc0 over both VMEM operations.
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, global_load_b32(1, 10));
  append_inst(program, s_wait_xcnt(1));
  append_inst(program, v_mov_b32(8, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250PartialXcntAcrossFallthroughJoinKeepsYoungestTranslation) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 6)); // s_cbranch_scc0 over both VMEM operations.
  append_inst(program, global_load_b32(0, 8));
  append_inst(program, global_load_b32(1, 10));
  append_inst(program, s_wait_xcnt(1));
  append_inst(program, v_mov_b32(10, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 10, 1}));
}

TEST(WaitcheckTest, Gfx1250ReportsAsynccntBeforeLdsUse) {
  std::vector<uint32_t> program;
  append_global_load_async_to_lds_b32(program);
  append_inst(program, ds_load_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Async);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250AcceptsAsynccntBeforeLdsUse) {
  std::vector<uint32_t> program;
  append_global_load_async_to_lds_b32(program);
  append_inst(program, s_wait_asynccnt(0));
  append_inst(program, ds_load_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250AsyncStoreAllowsLdsReadsButStillConflictsWithWrites) {
  std::vector<uint32_t> program;
  append_global_store_async_from_lds_b32(program);
  append_inst(program, s_wait_xcnt(0));
  append_inst(program, ds_load_b32(4, 8));
  const auto write_offset = program.size() * sizeof(uint32_t);
  append_inst(program, ds_store_b32(8, 5));

  const auto report = analyze_gfx1250_normal(program);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Async);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
  EXPECT_EQ(report.diagnostics[0].section_offset, write_offset);
}

TEST(WaitcheckTest, Gfx1250PartialAsynccntKeepsBothLoadAndStore) {
  for (bool write : {false, true}) {
    SCOPED_TRACE(write);
    std::vector<uint32_t> program;
    append_global_load_async_to_lds_b32(program);
    append_global_store_async_from_lds_b32(program);
    append_inst(program, s_wait_asynccnt(1));
    append_inst(program, write ? ds_store_b32(8, 5) : ds_load_b32(4, 8));

    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), write ? 2u : 1u) << diagnostic_summary(report);
    for (const auto &diagnostic : report.diagnostics) {
      EXPECT_EQ(diagnostic.counter, WaitCounterKind::Async);
      EXPECT_EQ(diagnostic.required_count, 0u);
      if (!write) {
        EXPECT_EQ(diagnostic.producer_section_offset, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250PartialAsynccntRetiresOlderAsyncLoad) {
  std::vector<uint32_t> program;
  append_global_load_async_to_lds_b32(program);
  append_global_load_async_to_lds_b32(program);
  append_inst(program, s_wait_asynccnt(1));
  append_inst(program, ds_load_b32(4, 12));
  auto report = analyze_gfx1250_normal(program);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Async);
  EXPECT_EQ(report.diagnostics.front().required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250AsyncLoadDoesNotAdvanceLoadcntAge) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(20, 16));
  append_global_load_async_to_lds_b32(program);
  append_inst(program, sopp(64, 1)); // s_wait_loadcnt 1
  append_inst(program, v_mov_b32(4, 20));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics.front().required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250AsyncReplaySourcesAndLdsTransferHaveIndependentWaits) {
  for (bool store : {false, true}) {
    for (auto wait : {WaitCounterKind::Load, WaitCounterKind::X, WaitCounterKind::Async}) {
      SCOPED_TRACE(testing::Message() << store << '/' << static_cast<unsigned>(wait));
      std::vector<uint32_t> words;
      (store ? append_global_store_async_from_lds_b32 : append_global_load_async_to_lds_b32)(words);
      if (wait == WaitCounterKind::Load) {
        append_inst(words, sopp(64, 0));
      } else if (wait == WaitCounterKind::X) {
        append_inst(words, s_wait_xcnt(0));
      } else {
        append_inst(words, s_wait_asynccnt(0));
      }
      append_inst(words, s_mov_b32(0, 128)); // Overwrite the scalar address.
      append_inst(words, ds_store_b32(4, 12));
      const auto report = analyze_gfx1250_normal(words);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      const auto count = [&](WaitCounterKind counter) {
        return std::ranges::count(report.diagnostics, counter, &WaitcheckDiagnostic::counter);
      };
      EXPECT_EQ(count(WaitCounterKind::X), wait == WaitCounterKind::Load)
          << diagnostic_summary(report);
      EXPECT_EQ(count(WaitCounterKind::Async), wait != WaitCounterKind::Async)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250PossibleAsyncTranslationCannotReleaseAnotherSource) {
  for (bool scalar : {false, true}) {
    for (bool drain : {false, true}) {
      SCOPED_TRACE(testing::Message() << scalar << '/' << drain);
      std::vector<uint32_t> words;
      if (scalar) {
        append_inst(words, s_load_b32(20, 4)); // Scalar base s[8:9].
      } else {
        append_inst(words, global_load_b32(20, 8));
      }
      append_global_load_async_to_lds_b32(words);
      append_inst(words, s_wait_xcnt(drain ? 0 : 1));
      if (scalar) {
        append_inst(words, s_mov_b32(8, 128));
      } else {
        append_inst(words, v_mov_b32(8, 12));
      }
      const auto report = analyze_gfx1250_normal(words);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), !drain) << diagnostic_summary(report);
      if (!drain) {
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
        EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
        EXPECT_EQ(report.diagnostics[0].required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250AsyncReplayFollowsItsOwnCompletionClass) {
  for (bool younger_store : {false, true}) {
    std::vector<uint32_t> words;
    append_global_load_async_to_lds_b32(words);
    // The younger operation uses a different scalar address pair.
    (younger_store ? append_global_store_async_from_lds_b32
                   : append_global_load_async_to_lds_b32)(words);
    words[3] |= 8; // SADDR = s[8:9].
    append_inst(words, s_wait_asynccnt(1));
    append_inst(words, s_mov_b32(0, 128));
    const auto report = analyze_gfx1250_normal(words);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), younger_store) << diagnostic_summary(report);
    if (younger_store) {
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
      EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250DoesNotInventAsynccntBeforeProgramEnd) {
  std::vector<uint32_t> program;
  append_global_store_async_from_lds_b32(program);
  append_inst(program, s_endpgm());

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250AsyncArriveNeedsGuaranteedIssueToAgeAnOlderLoad) {
  for (bool modeled_ds_pending : {false, true}) {
    for (uint32_t exec : {0u, 1u}) {
      for (uint32_t wait : {0u, 1u}) {
        SCOPED_TRACE(testing::Message() << modeled_ds_pending << '/' << exec << '/' << wait);
        std::vector<uint32_t> words;
        if (modeled_ds_pending) {
          append_inst(words, ds_load_b32(14, 12)); // Pending before the async transfer issues.
        }
        const auto async_offset = words.size() * sizeof(uint32_t);
        append_global_load_async_to_lds_b32(words);
        append_inst(words, s_wait_xcnt(0));  // Release EXEC without completing the LDS transfer.
        words.push_back(0xbefe0080u | exec); // s_mov_b32 exec_lo, 0 or 1
        append_inst(words, s_wait_alu_vm_vsrc_0());
        append_ds_atomic_async_barrier_arrive_b64(words);
        append_inst(words, s_wait_alu_vm_vsrc_0());
        words.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
        append_inst(words, s_wait_asynccnt(wait));
        append_inst(words, ds_load_b32(4, 12));
        const auto report = analyze_gfx1250_normal(words);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), !exec && wait) << diagnostic_summary(report);
        if (!report.diagnostics.empty()) {
          EXPECT_EQ(report.diagnostics.front().producer_section_offset, async_offset);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250AsyncBarrierUsesOnlyTheGuardedNonemptyExecEdge) {
  // EXECZ can fall through to the arrive or EXECNZ can jump to it. Reversing
  // either guard makes the arrive reachable with no active lanes.
  enum Guard { None, Execz, Execnz };
  for (Guard guard : {None, Execz, Execnz}) {
    for (bool taken : {false, true}) {
      for (unsigned wait : {0u, 1u, 2u}) {
        if (guard == None && taken) {
          continue;
        }
        SCOPED_TRACE(testing::Message() << guard << '/' << taken << '/' << wait);
        std::vector<uint32_t> words;
        append_global_load_async_to_lds_b32(words);
        append_inst(words, s_wait_xcnt(0));
        words.push_back(0xbe842108); // s_and_saveexec_b64 s[4:5],s[8:9]
        const size_t branch = words.size();
        if (guard != None) {
          words.push_back(guard == Execz ? 0xbfa50000u : 0xbfa60000u);
          if (taken) {
            append_inst(words, s_wait_asynccnt(0));
            append_inst(words, s_endpgm());
            words[branch] |= words.size() - branch - 1;
          }
        }
        append_inst(words, s_wait_alu_vm_vsrc_0());
        append_ds_atomic_async_barrier_arrive_b64(words);
        append_inst(words, s_wait_alu_vm_vsrc_0());
        words.push_back(0xbefe01c1); // Restore EXEC before the LDS read.
        append_inst(words, s_wait_asynccnt(wait));
        append_inst(words, ds_load_b32(4, 12));
        append_inst(words, s_endpgm());
        if (guard != None && !taken) {
          words[branch] |= words.size() - branch - 1;
          append_inst(words, s_wait_asynccnt(0));
          append_inst(words, s_endpgm());
        }
        auto image =
            waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        const bool nonempty = (guard == Execz && !taken) || (guard == Execnz && taken);
        const bool hazard = wait > static_cast<unsigned>(nonempty);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), hazard) << diagnostic_summary(report);
        if (hazard) {
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Async);
          EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
          EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250AsyncBarrierArriveRequiresWaitBeforeBarrierWait) {
  std::vector<uint32_t> program;
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_ds_atomic_async_barrier_arrive_b64(program);
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, sopp(20, 0)); // s_barrier_wait 0

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Async);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
}

TEST(WaitcheckTest, Gfx1250ReportsMissingVmVsrcWaitBeforeAsyncBarrierArrive) {
  std::vector<uint32_t> program;
  append_ds_atomic_async_barrier_arrive_b64(program);
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, s_wait_asynccnt(0));
  append_inst(program, s_endpgm());

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::AsyncBarrierPreWait);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
  EXPECT_NE(report.diagnostics[0].message.find("immediately before"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1250ReportsMissingVmVsrcWaitAfterAsyncBarrierArrive) {
  std::vector<uint32_t> program;
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_ds_atomic_async_barrier_arrive_b64(program);
  append_inst(program, s_wait_asynccnt(0));
  append_inst(program, s_endpgm());

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::AsyncBarrierPostWait);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
  EXPECT_NE(report.diagnostics[0].message.find("immediately after"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1250ReportsTensorcntBeforeLdsUse) {
  std::vector<uint32_t> program;
  append_tensor_load_to_lds(program);
  append_inst(program, ds_load_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Tensor);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
}

TEST(WaitcheckTest, Gfx1250AcceptsTensorcntBeforeLdsUse) {
  std::vector<uint32_t> program;
  append_tensor_load_to_lds(program);
  append_inst(program, s_wait_tensorcnt(0));
  append_inst(program, ds_load_b32(4, 12));

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250LanePermutesDoNotAccessPendingLdsTransfers) {
  for (bool tensor : {true, false}) {
    SCOPED_TRACE(tensor);
    std::vector<uint32_t> program;
    if (tensor) {
      append_tensor_load_to_lds(program);
    } else {
      append_global_load_async_to_lds_b32(program);
    }
    append_inst(program, ds_nop());
    append_inst(program, ds_swizzle_b32(20, 12));
    append_gfx1250_ds_bpermute_b32(program, 21, 12, 13);
    append_inst(program, v_mov_b32(22, 21));
    append_inst(program, ds_load_b32(23, 12));

    auto report = analyze_gfx1250_normal(program);

    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
    EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
    EXPECT_EQ(report.diagnostics[1].counter,
              tensor ? WaitCounterKind::Tensor : WaitCounterKind::Async);
    EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::MemoryOrder);
    EXPECT_EQ(report.diagnostics[1].section_offset, 40u);
  }
}

TEST(WaitcheckTest, Gfx1250TensorStoreWithoutAnArrivalAllowsOtherLdsReads) {
  std::vector<uint32_t> program;
  append_inst(program, s_mov_b32(12, 128)); // D# group 1, no atomic barrier.
  append_tensor_store_from_lds(program);
  append_inst(program, s_mov_b32(12, 255));
  program.push_back(1u << 18u); // Does not affect the store already issued.
  append_inst(program, ds_load_b32(4, 12));
  append_inst(program, ds_store_b32(12, 5));

  const auto report = analyze_gfx1250_normal(program);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Tensor);
  EXPECT_EQ(report.diagnostics[0].section_offset, 32u);
}

TEST(WaitcheckTest, Gfx1250TensorStoreWithPossibleArrivalStillConflictsWithLdsReads) {
  for (bool conditional : {true, false}) {
    std::vector<uint32_t> program;
    if (conditional) {
      append_inst(program, s_mov_b32(12, 128));
      append_inst(program, sopp(34, 2)); // s_cbranch_scc1 over the barrier enable.
      append_inst(program, s_mov_b32(12, 255));
      program.push_back(1u << 18u);
    }
    // Otherwise the descriptor is unknown.
    append_tensor_store_from_lds(program);
    append_inst(program, s_mov_b32(12, 128));
    append_inst(program, ds_load_b32(4, 12));

    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Tensor);
    EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::MemoryOrder);
  }
}

TEST(WaitcheckTest, Gfx1250DoesNotInventTensorcntBeforeProgramEnd) {
  std::vector<uint32_t> program;
  append_tensor_store_from_lds(program);
  append_inst(program, s_endpgm());

  auto report = analyze_gfx1250_normal(program);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201CodeObjectTracksSgprHazardsInNormalMode) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::SgprDepctr);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201DisablingExpertModeDoesNotClearSgprHazards) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 0));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::SgprDepctr);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201CodeObjectTracksAluDependenciesInExpertMode) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, OptionalExpertDelayDoesNotCompleteCdna5TransVaForMemory) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool trans : {false, true}) {
      for (unsigned dep : {0u, 1u, 2u, 5u, 6u}) {
        SCOPED_TRACE(testing::Message() << arch << "/" << trans << "/" << dep);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        if (trans) {
          append_inst(code, v_sqrt_f32(8, 3));
        } else {
          append_inst(code, v_mov_b32(8, 3));
        }
        append_inst(code, sopp(7, dep)); // Optional issue hint before the following VALU.
        append_inst(code, v_mov_b32(12, 11));
        append_inst(code, global_load_b32(4, 8));
        append_inst(code, s_endpgm());
        const auto report = analyze_waitcnts(TestCodeObject(code), arch);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &d) {
          return d.counter == WaitCounterKind::VaVdst && d.reg.index == 8;
        })) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250PartialTransDestinationNeedsFourValusOrVaVdstZero) {
  constexpr uint32_t trans = 0x7f06a904;    // v_rcp_f16 v3.h, v4.l
  constexpr uint32_t opposite = 0x7e063905; // v_mov_b16 v3.l, v5.l
  constexpr uint32_t other = 0x7e14030b;    // v_mov_b32 v10, v11
  constexpr uint32_t zero = 0xbf880f9f;     // s_wait_alu depctr_va_vdst(0)
  constexpr uint32_t one = 0xbf881f9f;      // s_wait_alu depctr_va_vdst(1)
  struct Probe {
    std::vector<uint32_t> words;
    bool missing;
    unsigned exact = 0;
  };
  const Probe probes[] = {
      {{trans, opposite}, true},
      {{trans, zero, opposite}, false, 1},
      {{trans, one, opposite}, true},
      {{trans, zero, other, opposite}, false, 1},
      {{trans, other, other, other, opposite}, true},
      {{trans, other, other, other, other, opposite}, false},
      {{trans, 0x7e08a985, 0x7e08a985, opposite}, true},        // Two intervening TRANS.
      {{trans, 0x7f063905}, false},                             // Same half.
      {{trans, 0x7e060305}, false},                             // Full dword.
      {{trans, 0x7e143983}, false},                             // Read the result.
      {{0x7e065504, opposite}, false},                          // Full-width TRANS.
      {{0x7f06f304, opposite}, true},                           // v_rcp_bf16 v3.h, v4.l
      {{0xd5d40803, 0x02010104, 0xd59c4003, 0x02010105}, true}, // e64 low then high.
      {{0xd5d40803, 0x02010104, opposite}, false},
      {{trans, 0xbf800000, 0xbfa00001, zero, opposite}, true}, // Branch skips wait.
      {{trans, 0xd8500000, 0, opposite}, true},                // DS_NOP is not a VALU slot.
      {{trans, 0xbefe0080, other, other, other, other, 0xbefe0081, opposite}, true},
      {{0xb980081a, 2, trans, other, opposite}, true}, // Expert co-execution gap.
      {{0xb980081a, 2, trans, other, zero, opposite}, false, 1},
      {{trans, zero, 0xbfa00001, other, opposite}, false, 1},
      {{trans, zero, other, other, other, other, opposite}, false},
      {{trans, 0xbf860040, opposite}, false}, // VDST now targets v259.
      {{0xbf860040, trans, opposite}, true},
      {{0xbefe0081, trans, 0xbefe0082, opposite}, false}, // Disjoint EXEC masks.
      // A second write of the same half under a different lane mask
      // cannot hide the original producer (or vice versa).
      {{0xbefe0081, trans, 0xbefe0082, trans, 0xbefe0081, opposite}, true},
      {{0xbefe0081, trans, 0xbefe0082, trans, opposite}, true},
      {{0xbefe0081, trans, 0xbefe0082, trans, 0xbefe0084, opposite}, false},
      {{0xbefe0081, trans, 0xbefe0082, trans, zero, 0xbefe0081, opposite}, false, 1},
      {{0xbefe0081, trans, 0xbefe0082, trans, zero, opposite}, false, 1},
      {{0xbefe0081, trans, 0xbefe0082, trans, zero, 0xbefe0084, opposite}, false},
      {{trans, 0xbefe0080, opposite}, false}, // No active lane.
  };
  for (const auto &probe : probes) {
    SCOPED_TRACE(&probe - probes);
    std::vector<uint32_t> words = probe.words;
    words.push_back(0xbfb00000); // s_endpgm
    WaitcheckKernelInfo kernel;
    kernel.code_size = words.size() * sizeof(uint32_t);
    kernel.wavefront_size = 32;
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts_for_kernel(TestCodeObject(words),
                                                    rocjitsu::IsaFamily::Cdna5, kernel, options);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), probe.missing ? 1u : 0u) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_exact, probe.exact);
    if (!report.diagnostics.empty()) {
      EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::VaVdst);
      EXPECT_EQ(report.diagnostics.front().required_count, 0u);
      EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Def);
    }
  }
  const std::vector<uint32_t> words{trans, opposite, 0xbfb00000};
  const auto report = analyze_waitcnts(TestCodeObject(words), rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250TransNeedsAnIndependentIssuedValuBeforeItsRegistersAreReused) {
  enum class Gap {
    None,
    Independent,
    SharedRead,
    DependentRead,
    DependentWrite,
    DestinationOverwrite,
    Nop,
    Matrix,
    EmptyExec,
    UnknownExec
  };
  for (const auto gap :
       {Gap::None, Gap::Independent, Gap::SharedRead, Gap::DependentRead, Gap::DependentWrite,
        Gap::DestinationOverwrite, Gap::Nop, Gap::Matrix, Gap::EmptyExec, Gap::UnknownExec}) {
    for (const bool memory_def : {false, true}) {
      SCOPED_TRACE(testing::Message() << static_cast<int>(gap) << '/' << memory_def);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      const auto producer = code.size() * sizeof(uint32_t);
      append_inst(code,
                  v_exp_f32(6, gap == Gap::DependentWrite || gap == Gap::DestinationOverwrite ||
                                       gap == Gap::SharedRead
                                   ? 3
                                   : 6));
      const auto gap_pc = code.size() * sizeof(uint32_t);
      switch (gap) {
      case Gap::None:
        append_inst(code, sopp(0));
        break;
      case Gap::Independent:
        append_inst(code, v_mov_b32(12, 11));
        break;
      case Gap::SharedRead:
        append_inst(code, v_mov_b32(12, 3));
        break;
      case Gap::DependentRead:
        append_inst(code, v_mov_b32(12, 6));
        break;
      case Gap::DependentWrite:
        append_inst(code, v_mov_b32(3, 11));
        break;
      case Gap::DestinationOverwrite:
        append_inst(code, v_mov_b32(6, 11));
        break;
      case Gap::Nop:
        code.push_back(0x7e000000u);
        break;
      case Gap::Matrix:
        code.insert(code.end(), {0xcc600010u, 0x1c42e528u}); // Disjoint WMMA slot.
        break;
      case Gap::EmptyExec:
        append_inst(code, s_mov_b32(126, 128));
        append_inst(code, v_mov_b32(12, 11));
        append_inst(code, s_mov_b32(126, 129));
        break;
      case Gap::UnknownExec:
        append_inst(code, s_mov_b32(126, 0));
        append_inst(code, v_mov_b32(12, 11));
        append_inst(code, s_mov_b32(126, 129));
        break;
      }
      const auto consumer = code.size() * sizeof(uint32_t);
      append_inst(code, global_load_b32(memory_def ? 6 : 4, memory_def ? 8 : 6));
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             rocjitsu::IsaFamily::Cdna5, true, 128);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto missing_at = [&](uint64_t pc, WaitcheckAccessKind access) {
        return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
                 d.section_offset == pc &&
                 d.reg.index == (gap == Gap::DependentWrite && pc == gap_pc ? 3 : 6) &&
                 d.access == access;
        });
      };
      const bool dependent = gap == Gap::DependentRead || gap == Gap::DependentWrite ||
                             gap == Gap::DestinationOverwrite;
      if (dependent) {
        EXPECT_TRUE(missing_at(gap_pc, gap == Gap::DependentRead ? WaitcheckAccessKind::Use
                                                                 : WaitcheckAccessKind::Def))
            << diagnostic_summary(report);
      }
      EXPECT_TRUE(
          missing_at(consumer, memory_def ? WaitcheckAccessKind::Def : WaitcheckAccessKind::Use))
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250TransGapMustExecuteOnEveryPathToTheConsumer) {
  std::vector<uint32_t> code;
  append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
  const auto producer = code.size() * sizeof(uint32_t);
  append_inst(code, v_exp_f32(6, 6));
  append_inst(code, sopp(33, 1)); // One arm skips the independent VALU.
  append_inst(code, v_mov_b32(12, 11));
  const auto consumer = code.size() * sizeof(uint32_t);
  append_inst(code, v_mov_b32(13, 6));
  append_inst(code, s_endpgm());
  const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                         rocjitsu::IsaFamily::Cdna5, true, 128);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
    return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
           d.section_offset == consumer && d.reg.index == 6;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250TransGapOnlyClosesTheSourceAndValuCoexecutionWindow) {
  enum class MemoryAccess {
    ReadOutput,
    WriteOutput,
    WriteSource,
    ReadInPlaceOutput,
    WriteInPlaceOutput
  };
  for (const auto access :
       {MemoryAccess::ReadOutput, MemoryAccess::WriteOutput, MemoryAccess::WriteSource,
        MemoryAccess::ReadInPlaceOutput, MemoryAccess::WriteInPlaceOutput}) {
    for (const bool wait_va : {false, true}) {
      SCOPED_TRACE(testing::Message() << static_cast<int>(access) << '/' << wait_va);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      const auto producer = code.size() * sizeof(uint32_t);
      append_inst(code, v_exp_f32(6, access == MemoryAccess::ReadInPlaceOutput ||
                                             access == MemoryAccess::WriteInPlaceOutput
                                         ? 6
                                         : 3));
      append_inst(code, v_mov_b32(12, 11)); // Independent issued VALU slot.
      if (wait_va) {
        append_inst(code, sopp(8, 0x0f9f));
      }
      const auto consumer = code.size() * sizeof(uint32_t);
      switch (access) {
      case MemoryAccess::ReadOutput:
      case MemoryAccess::ReadInPlaceOutput:
        append_inst(code, global_load_b32(4, 6));
        break;
      case MemoryAccess::WriteOutput:
      case MemoryAccess::WriteInPlaceOutput:
        append_inst(code, global_load_b32(6, 8));
        break;
      case MemoryAccess::WriteSource:
        append_inst(code, global_load_b32(3, 8));
        break;
      }
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             rocjitsu::IsaFamily::Cdna5, true, 128);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::VaVdst &&
                                             d.producer_section_offset == producer &&
                                             d.section_offset == consumer &&
                                             d.reg.index ==
                                                 (access == MemoryAccess::WriteSource ? 3 : 6);
                                    }),
                !wait_va && access != MemoryAccess::WriteSource)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250FullValuOverwriteCoversOnlyProvenExecLanes) {
  enum class Path {
    SameExec,
    SaveAndRestoreCoveredExec,
    RestoreUncoveredExec,
    SkipOverwrite,
    UnknownExecWrite,
    UnknownExecBeforeOverwrite,
    ComplementExecAfterOverwrite,
    NoPriorSlot,
    MemoryDef,
    InPlaceTrans,
    PartialOverwrite,
    WideOverwrite
  };
  for (const Path path :
       {Path::SameExec, Path::SaveAndRestoreCoveredExec, Path::RestoreUncoveredExec,
        Path::SkipOverwrite, Path::UnknownExecWrite, Path::UnknownExecBeforeOverwrite,
        Path::ComplementExecAfterOverwrite, Path::NoPriorSlot, Path::MemoryDef, Path::InPlaceTrans,
        Path::PartialOverwrite, Path::WideOverwrite}) {
    SCOPED_TRACE(static_cast<int>(path));
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(6, path == Path::InPlaceTrans ? 6 : 3));
    if (path != Path::NoPriorSlot) {
      append_inst(code, v_mov_b32(12, 11)); // The independent coexecution slot.
    }
    if (path == Path::RestoreUncoveredExec) {
      code.push_back(0xbe842006u); // s_and_saveexec_b32 s4,s6 before the overwrite.
    }
    if (path == Path::SkipOverwrite) {
      append_inst(code, sopp(33, 1)); // One edge bypasses the overwrite.
    }
    if (path == Path::UnknownExecBeforeOverwrite) {
      append_inst(code, s_mov_b32(126, 0)); // Unknown but stable EXEC at both uses.
    }
    if (path == Path::PartialOverwrite) {
      code.push_back(0x7f0c3880u); // v_mov_b16_e32 v6.h,0 preserves the other half.
    } else if (path == Path::WideOverwrite) {
      code.insert(code.end(), {0xd6520006u, 0x05a90226u}); // v_lshl_add_u64 v[6:7].
    } else {
      append_inst(code, v_mov_b32(6, 10)); // A full physical VGPR write.
    }
    if (path == Path::SaveAndRestoreCoveredExec) {
      code.push_back(0xbe842006u); // Save the already covered EXEC into s4.
    }
    if (path == Path::SaveAndRestoreCoveredExec || path == Path::RestoreUncoveredExec) {
      code.push_back(0x8c7e047eu); // s_or_b32 exec_lo,exec_lo,s4.
    }
    if (path == Path::UnknownExecWrite) {
      append_inst(code, s_mov_b32(126, 0)); // May enable uncovered lanes.
    }
    if (path == Path::ComplementExecAfterOverwrite) {
      code.push_back(0xbe843006u); // EXEC = s6 & ~EXEC may enable uncovered lanes.
    }
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code,
                global_load_b32(path == Path::MemoryDef ? 6 : 4, path == Path::MemoryDef ? 8 : 6));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool warning = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
             d.section_offset == consumer && d.reg.index == 6;
    });
    EXPECT_EQ(warning, path == Path::RestoreUncoveredExec || path == Path::SkipOverwrite ||
                           path == Path::UnknownExecWrite ||
                           path == Path::ComplementExecAfterOverwrite ||
                           path == Path::NoPriorSlot || path == Path::MemoryDef ||
                           path == Path::PartialOverwrite)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250PackedFmaFullOverwriteCoversOnlyItsWrittenWordsAndLanes) {
  enum class Variation {
    LowWord,
    HighWord,
    NoPriorSlot,
    ReadsOldOutput,
    MaskedOverwrite,
    DifferentDestinationBank,
    MemoryDef,
  };
  for (const auto variation :
       {Variation::LowWord, Variation::HighWord, Variation::NoPriorSlot, Variation::ReadsOldOutput,
        Variation::MaskedOverwrite, Variation::DifferentDestinationBank, Variation::MemoryDef}) {
    SCOPED_TRACE(static_cast<int>(variation));
    const unsigned output = variation == Variation::LowWord ? 6 : 7;
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(output, 3));
    if (variation != Variation::NoPriorSlot) {
      append_inst(code, v_mov_b32(12, 11));
    }
    if (variation == Variation::MaskedOverwrite) {
      code.push_back(0xbe842006u); // s_and_saveexec_b32 s4,s6 narrows EXEC.
    }
    if (variation == Variation::DifferentDestinationBank) {
      append_inst(code, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
    }
    const auto packed = cdna5::build_vop3p(
        cdna5::kVPkFmaF32Vop3p,
        {.vdst = 6,
         .src0 = cdna5::OPR_SRC_VGPR_MIN + 40,
         .src1 = cdna5::OPR_SRC_VGPR_MIN + 42,
         .src2 = static_cast<uint16_t>(cdna5::OPR_SRC_VGPR_MIN +
                                       (variation == Variation::ReadsOldOutput ? 6 : 44))});
    append_inst(code, packed);
    if (variation == Variation::MaskedOverwrite) {
      code.push_back(0x8c7e047eu); // Restore lanes omitted by the overwrite.
    }
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, global_load_b32(variation == Variation::MemoryDef ? output : 4,
                                      variation == Variation::MemoryDef ? 8 : output));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(
        code, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true,
        variation == Variation::DifferentDestinationBank ? 272 : 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool warning = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
             d.section_offset == consumer && d.reg.index == output;
    });
    EXPECT_EQ(warning, variation != Variation::LowWord && variation != Variation::HighWord)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250TransOverwriteMustCoverEveryLoopBackedge) {
  for (const bool skip_overwrite : {false, true}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const size_t loop_header = code.size();
    append_inst(code, sopp(33, 0)); // Exit path; the other edge repeats the loop.
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, global_load_b32(4, 6));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(6, 3));
    append_inst(code, v_mov_b32(12, 11)); // Independent slot.
    if (skip_overwrite) {
      append_inst(code, s_cmp_eq_u32(0, 1));
      append_inst(code, sopp(33, 1)); // One loop edge omits the full write.
    }
    append_inst(code, v_mov_b32(6, 10));
    append_inst(code, s_cmp_eq_u32(2, 3)); // Independent predicate for the next loop header.
    const size_t backedge = code.size();
    append_inst(code, sopp(32, static_cast<int>(loop_header) - static_cast<int>(backedge) - 1));
    code[loop_header] = std::bit_cast<uint32_t>(sopp(33, code.size() - loop_header - 1));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &d) {
                                    return d.counter == WaitCounterKind::VaVdst &&
                                           d.producer_section_offset == producer &&
                                           d.section_offset == consumer && d.reg.index == 6;
                                  }),
              skip_overwrite)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250TransGapMayIssueWithEmptyExec) {
  enum class Gap { OrdinaryValu, Nop, ReadFirstLane, Matrix, VccCompare };
  for (const Gap gap :
       {Gap::OrdinaryValu, Gap::Nop, Gap::ReadFirstLane, Gap::Matrix, Gap::VccCompare}) {
    SCOPED_TRACE(static_cast<int>(gap));
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(6, 3));
    append_inst(code, s_mov_b32(126, 128)); // EXEC_LO = 0.
    switch (gap) {
    case Gap::OrdinaryValu:
      append_inst(code, v_mov_b32(12, 11));
      break;
    case Gap::Nop:
      code.push_back(0x7e000000u); // V_NOP_e32 is issued with empty EXEC.
      break;
    case Gap::ReadFirstLane:
      code.push_back(0x7e100500u); // v_readfirstlane_b32 s8, v0.
      break;
    case Gap::Matrix:
      code.insert(code.end(), {0xcc600010u, 0x1c42e528u});
      break;
    case Gap::VccCompare:
      append_inst(code, v_cmp_gt_u32_e32(5, 12));
      break;
    }
    append_inst(code, s_mov_b32(126, 129)); // Restore one active lane.
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(13, 6));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &d) {
                                    return d.counter == WaitCounterKind::VaVdst &&
                                           d.producer_section_offset == producer &&
                                           d.section_offset == consumer && d.reg.index == 6;
                                  }),
              gap == Gap::OrdinaryValu)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250TransLoopBackedgeDoesNotCompleteMemoryVa) {
  for (const bool independent_gap : {false, true}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const size_t loop_header = code.size();
    append_inst(code, sopp(33, 0)); // One path exits; another repeats the loop.
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, global_load_b32(4, 6));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(6, 6));
    if (independent_gap) {
      append_inst(code, v_mov_b32(12, 11));
    } else {
      append_inst(code, sopp(0));
    }
    const size_t backedge = code.size();
    append_inst(code, sopp(32, static_cast<int>(loop_header) - static_cast<int>(backedge) - 1));
    code[loop_header] = std::bit_cast<uint32_t>(sopp(33, code.size() - loop_header - 1));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [&](const auto &d) {
                                    return d.counter == WaitCounterKind::VaVdst &&
                                           d.producer_section_offset == producer &&
                                           d.section_offset == consumer && d.reg.index == 6;
                                  }),
              true)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250PendingTransImpliesNonemptyExecUntilTheGap) {
  std::vector<uint32_t> code;
  append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
  append_inst(code, s_mov_b32(126, 0)); // EXEC is unknown at the TRANS issue.
  const auto producer = code.size() * sizeof(uint32_t);
  append_inst(code, v_exp_f32(6, 6));
  append_inst(code, v_mov_b32(12, 11)); // An outstanding result proves EXEC was nonempty.
  const auto consumer = code.size() * sizeof(uint32_t);
  append_inst(code, v_mov_b32(13, 6));
  append_inst(code, s_endpgm());
  const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                         rocjitsu::IsaFamily::Cdna5, true, 128);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
    return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
           d.section_offset == consumer && d.reg.index == 6;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250RestoredTransSourceMaskCreditsAnIndependentSlot) {
  enum class Gap {
    Independent,
    ClobberedMask,
    UnallocatedMask,
    UnallocatedDestination,
    AliasedSource,
    Dependent
  };
  for (Gap gap : {Gap::Independent, Gap::ClobberedMask, Gap::UnallocatedMask,
                  Gap::UnallocatedDestination, Gap::AliasedSource, Gap::Dependent}) {
    SCOPED_TRACE(static_cast<int>(gap));
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(code, s_mov_b32(126, 0)); // Unknown EXEC.
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(0, 3));
    code.push_back(0xbe882007u); // s_and_saveexec_b32 s8, s7
    code.push_back(0xbfa50001u); // s_cbranch_execz past the drain
    append_inst(code, sopp(8, 0x0f9f));
    if (gap == Gap::ClobberedMask) {
      append_inst(code, s_mov_b32(8, 128)); // The restore can leave EXEC empty.
    }
    code.push_back(0x8c7e087eu); // s_or_b32 exec_lo, exec_lo, s8
    // An out-of-range VALU input can read the pending v0 result.
    const unsigned dst = gap == Gap::Dependent ? 3 : gap == Gap::UnallocatedDestination ? 32 : 12;
    append_inst(code, v_mov_b32(dst, gap == Gap::AliasedSource ? 32 : 11));
    append_inst(code, s_mov_b32(126, 193)); // EXEC = -1 after the candidate slot.
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(3, 5));
    append_inst(code, s_endpgm());
    WaitcheckKernelInfo kernel;
    kernel.code_size = code.size() * sizeof(uint32_t);
    kernel.wavefront_size = 32;
    kernel.min_sgprs = gap == Gap::UnallocatedMask ? 8 : 106;
    kernel.min_vgprs = kernel.max_vgprs = 16;
    const auto report =
        analyze_waitcnts_for_kernel(TestCodeObject(code), rocjitsu::IsaFamily::Cdna5, kernel, {});
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
             d.section_offset == consumer && d.reg.index == 3;
    });
    EXPECT_EQ(hazard, gap != Gap::Independent) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250IssuedTransCoversThePreviousTransEvenWithRawOrWar) {
  for (const auto [next_dst, next_src] : {
           std::pair{7u, 4u}, // Independent.
           std::pair{7u, 6u}, // RAW from the prior TRANS output.
           std::pair{3u, 4u}, // WAR on the prior TRANS source.
       }) {
    SCOPED_TRACE(testing::Message() << next_dst << '/' << next_src);
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(6, 3));
    const auto gap = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(next_dst, next_src));
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(13, 6));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
             (d.section_offset == gap || d.section_offset == consumer);
    })) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250TransParityDistinguishesForwardingFromVaCompletion) {
  enum class Gap { Masked, Core, Trans };
  enum class Consumer { Valu, ReadResult, ReplaceSource };
  for (Gap gap : {Gap::Masked, Gap::Core, Gap::Trans}) {
    for (Consumer consumer : {Consumer::Valu, Consumer::ReadResult, Consumer::ReplaceSource}) {
      SCOPED_TRACE(testing::Message()
                   << static_cast<int>(gap) << '/' << static_cast<int>(consumer));
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      append_inst(code, v_exp_f32(6, 3));
      if (consumer == Consumer::ReplaceSource) {
        append_inst(code, sopp(8, 0x0f9f)); // VA_VDST(0) before the gap.
      }
      if (gap == Gap::Masked) {
        append_inst(code, s_mov_b32(126, 128)); // EXEC = 0.
      }
      if (gap == Gap::Core) {
        append_inst(code, v_mov_b32(8, 4));
      } else {
        append_inst(code, v_exp_f32(8, 4));
      }
      if (gap == Gap::Masked) {
        append_inst(code, s_mov_b32(126, 129)); // Restore lane zero.
      }
      if (consumer != Consumer::ReplaceSource) {
        append_inst(code, sopp(8, 0x0f9f)); // VA_VDST(0) after the gap.
        append_inst(code, v_mov_b32(14, 6));
      }
      const auto memory_pc = code.size() * sizeof(uint32_t);
      if (consumer == Consumer::ReadResult) {
        append_inst(code, global_load_b32(20, 6));
      } else if (consumer == Consumer::ReplaceSource) {
        append_inst(code, global_load_b32(3, 20));
      }
      append_inst(code, s_endpgm());
      const auto image =
          waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics_observed, 0u) << diagnostic_summary(report);
      const bool slot_suffices = gap != Gap::Masked && consumer != Consumer::ReadResult;
      const bool partial = gap == Gap::Trans && consumer == Consumer::ReadResult;
      EXPECT_EQ(report.counter_parity_exact, unsigned(!slot_suffices && !partial));
      EXPECT_EQ(report.counter_unmodeled_wait_observed, unsigned(slot_suffices));
      if (partial) {
        ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
        const auto &field = report.counter_underaccounting_diagnostics.front();
        EXPECT_EQ(field.required_count, 1u);
        EXPECT_EQ(field.consumer_section_offset, memory_pc);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250TransParityTracksTheLanesReplacedBeforeMemoryUse) {
  for (bool replaces_all : {false, true}) {
    SCOPED_TRACE(replaces_all);
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto trans_pc = code.size() * sizeof(uint32_t);
    append_inst(code, v_exp_f32(6, 3));
    append_inst(code, v_exp_f32(8, 4));
    if (!replaces_all) {
      append_inst(code, s_mov_b32(126, 129)); // Replace lane zero only.
    }
    const auto replacement_pc = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(6, 5));
    if (!replaces_all) {
      append_inst(code, s_mov_b32(126, 131)); // The read also observes lane one.
    }
    append_inst(code, v_mov_b32(13, 14));
    append_inst(code, v_mov_b32(15, 16));
    append_inst(code, sopp(8, 0x0f9f)); // VA_VDST(0).
    append_inst(code, global_load_b32(20, 6));
    append_inst(code, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, 0u) << diagnostic_summary(report);
    ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
    const auto &field = report.counter_underaccounting_diagnostics.front();
    EXPECT_EQ(field.producer_section_offset, replaces_all ? replacement_pc : trans_pc);
    EXPECT_EQ(field.required_count, replaces_all ? 2u : 1u);
  }
}

TEST(WaitcheckTest, Gfx1250TransSkippedWithEmptyExecCannotCoverAnOlderTrans) {
  std::vector<uint32_t> code;
  append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
  const auto producer = code.size() * sizeof(uint32_t);
  append_inst(code, v_exp_f32(6, 3));
  append_inst(code, s_mov_b32(126, 128)); // EXEC=0 skips this VALU.
  append_inst(code, v_exp_f32(7, 4));
  append_inst(code, s_mov_b32(126, 129)); // Restore one active lane.
  const auto consumer = code.size() * sizeof(uint32_t);
  append_inst(code, v_mov_b32(13, 6));
  append_inst(code, s_endpgm());
  const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                         rocjitsu::IsaFamily::Cdna5, true, 128);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
    return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
           d.section_offset == consumer && d.reg.index == 6;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250TransGapAfterExecChangingCallDoesNotCredit) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  std::vector<uint32_t> code;
  append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
  const auto producer = code.size() * sizeof(uint32_t);
  append_inst(code, v_exp_f32(6, 3));
  const size_t call_word = code.size();
  code.push_back(0);
  append_inst(code, v_mov_b32(12, 11)); // Helper makes this masked off.
  append_inst(code, s_mov_b32(126, 129));
  const auto consumer = code.size() * sizeof(uint32_t);
  append_inst(code, v_mov_b32(13, 6));
  append_inst(code, s_endpgm());
  const size_t helper_word = code.size();
  append_inst(code, s_mov_b32(126, 128));
  code.push_back(build_s_setpc_b64(30, arch).value());
  code[call_word] = build_s_call_b64(30, helper_word - call_word - 1, arch).value();
  const auto report =
      analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, arch, true, 128);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
    return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
           d.section_offset == consumer && d.reg.index == 6;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250F64TransKeepsOrdinaryValuInterlockAndVaLifetime) {
  for (const bool dependent_gap : {false, true}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_sqrt_f64(6, 8));
    const auto gap = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(12, dependent_gap ? 6 : 11));
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, global_load_b32(6, 20));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 128);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto missing_at = [&](uint64_t pc) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
               d.section_offset == pc && d.reg.index == 6;
      });
    };
    EXPECT_FALSE(missing_at(gap)) << diagnostic_summary(report);
    EXPECT_TRUE(missing_at(consumer)) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250ScalarCompareUseReleasesOlderCoreSourceOnly) {
  for (const bool reads_mask : {false, true}) {
    for (const unsigned dest : {2u, 12u}) {
      SCOPED_TRACE(testing::Message() << reads_mask << "/" << dest);
      // The compare consumes every active lane of the OR. S_AND reading
      // its mask proves that the OR has already captured v2. Keep the
      // result dependency if memory instead overwrites v12.
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      code.insert(code.end(), {0x3818042au,                // v_or_b32 v12, s42, v2.
                               0xbf870001u,                // s_delay_alu VALU_DEP_1.
                               0xd4440006u, 0x02021864u,   // v_cmp_gt_i32 s6, s100, v12.
                               reads_mask ? 0x8b060602u    // s_and_b32 s6, s2, s6.
                                          : 0xbf800000u}); // s_nop 0.
      append_inst(code, global_load_b32(dest, 8));
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx1250_normal(code);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      const bool pending = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.reg.index == dest &&
               d.producer_section_offset == 8 && d.section_offset == 28;
      });
      EXPECT_EQ(pending, !reads_mask || dest == 12) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250ScalarResultUseReleasesItsOwnVectorInputs) {
  const auto check = [](std::initializer_list<uint32_t> producer, uint32_t read) {
    for (const bool consume : {false, true}) {
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      code.insert(code.end(), producer);
      code.push_back(consume ? read : 0xbf800000u); // s_nop 0 leaves the source pending.
      append_inst(code, global_load_b32(40, 8));
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx1250_normal(code);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      const bool pending = std::ranges::any_of(report.diagnostics, [](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.reg.index == 40;
      });
      EXPECT_EQ(pending, !consume) << diagnostic_summary(report);
    }
  };
  constexpr uint32_t use_s6 = 0x8b0c7e06u; // s_and_b32 s12, s6, exec_lo.
  check({0x7e0c0528}, use_s6);             // v_readfirstlane_b32 s6, v40.
  check({0xd7600006, 0x02010728}, use_s6); // v_readlane_b32 s6, v40, 3.
  check({0xd4440006, 0x02025005}, use_s6); // v_cmp_gt_i32_e64 s6, s5, v40.
  check({0x7c885005}, 0x8b0c7e6a);         // Compare and read vcc_lo.
  check({0x7e0c0528}, 0x818c0506);         // s_sub_co_i32 s12, s6, s5.
  check({0x7e0c0528}, 0x818c0605);         // s_sub_co_i32 s12, s5, s6.
}

TEST(WaitcheckTest, Gfx1250ScalarDependencyAfterOverlapWindowReleasesOnlyMatrixSources) {
  const auto check = [](unsigned slots, std::initializer_list<uint32_t> dependency,
                        bool expect_pending, unsigned mode = 2) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 3), mode));
    const auto producer = code.size() * 4;
    code.insert(code.end(), {0xcc620000, 0x1c022108}); // D = v[0:7], A = v[8:15].
    code.insert(code.end(), slots, 0x7e000000u);       // v_nop
    code.insert(code.end(), dependency);
    append_inst(code, global_load_b32(8, 24));
    append_inst(code, global_load_b32(0, 24));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 64);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    const auto pending = [&](unsigned reg) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
               d.reg.index == reg;
      });
    };
    EXPECT_EQ(pending(8), expect_pending) << diagnostic_summary(report);
    EXPECT_TRUE(pending(0)) << diagnostic_summary(report);
  };
  constexpr uint32_t read = 0x7e0c0528, use = 0x8b0c7e06; // readfirstlane s6, then s_and s6
  check(3, {read, use}, true);
  // An independent WMMA fills the last overlap slot.
  check(3, {0xcc600028, 0x1ca27130, read, use}, false);
  check(4, {read, use}, false);
  check(4, {read, use}, true, 6);                 // WMMA arbitration disabled.
  check(4, {read, 0x8b0c7e07}, true);             // Reads s7.
  check(4, {read, 0xbe860080, use}, true);        // Overwrites s6.
  check(4, {read, 0x81860504, use}, true);        // s_sub_co_i32 s6, s4, s5 clobbers s6.
  check(3, {read, 0x818c0506}, true);             // Reads s6 inside the matrix window.
  check(4, {0xd7600006, 0x02010728, use}, false); // readlane s6, v40, 3
  check(4, {0x7c885005, 0x8b0c7e6a}, false);      // Compare produces implicit VCC_LO.
  check(4, {0x7c885005, 0x8b0c7e6b}, true);       // Reads VCC_HI.
  // s_mul_u64 s[0:1], s[6:7], s[8:9] reads both words.
  constexpr uint32_t read_high = 0x7e0e0528, multiply = 0xaa800806;
  check(4, {read, multiply}, false);
  check(3, {read_high, multiply}, true);
  // Shift s14, move to v36 and v37, then write s15 and s12. None clobbers s7.
  check(4, {read_high, 0x840e8118, 0xca100080, 0x24240080, 0x860f9f0e, 0x8c0c0e0e, multiply},
        false);
  check(4, {read_high, 0xaa86080a, 0x8b087e07}, true); // Multiply clobbers s[6:7].
  // v_cmp_gt_i32 s6, s5, v40. A scalar shift and v_add_nc_u64 preserve s6.
  check(4, {0xd4440006, 0x02025005, 0x86079f05, 0x50303404, 0xbe832006}, false);
  // The halfword move and shifted address addition only write vector registers.
  // Keep the comparison's VCC_LO result until S_AND_B32 unless it is overwritten.
  check(4, {0x7c884823, 0x7e4439a2, 0xd6520026, 0x04810324, 0x8b1a6a02}, false);
  check(4, {0x7c884823, 0x7e4439a2, 0xd6520026, 0x04810324, 0xbeea0080, 0x8b1a6a02}, true);
}

TEST(WaitcheckTest, Gfx1250RestoringSavedExecGuaranteesIndependentIssuesAfterWmma) {
  const auto check = [](bool clobber, unsigned source, unsigned destination, bool pending,
                        bool copy = false) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    if (copy) {
      code.push_back(0xbe94007e); // s_mov_b32 s20, exec_lo.
      code.push_back(0xbe952005); // s_and_saveexec_b32 s21, s5.
    } else {
      code.push_back(0xbe942005); // s_and_saveexec_b32 s20, s5.
    }
    if (clobber) {
      code.push_back(0xbe940080); // s_mov_b32 s20, 0.
    }
    code.push_back(0x8c7e147e); // s_or_b32 exec_lo, exec_lo, s20.
    const auto producer = code.size() * 4;
    code.insert(code.end(), {0xcc620000, 0x1c022108}); // D = v[0:7], A = v[8:15].
    for (unsigned i = 0; i < 3; ++i) {
      append_inst(code, v_mov_b32(28 + i, 27));
    }
    // A fourth independent issue puts the scalar result outside the overlap window.
    code.insert(code.end(), {0xcc600000u | destination, 0x1ca27100u | source});
    code.insert(code.end(), {0xd7600006, 0x02010724, // v_readlane_b32 s6, v36, 3.
                             0x8b0c7e06,             // s_and_b32 s12, s6, exec_lo.
                             0xbefe00c1});           // s_mov_b32 exec_lo, -1.
    append_inst(code, global_load_b32(8, 24));
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 64);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::VaVdst && d.reg.index == 8 &&
             d.producer_section_offset == producer;
    });
    EXPECT_EQ(hazard, pending) << diagnostic_summary(report);
  };
  check(false, 48, 40, false);
  check(true, 48, 40, true);
  check(false, 48, 40, false, true);
  check(true, 48, 40, true, true);
  check(false, 0, 40, true);  // Reads the first WMMA's destination.
  check(false, 48, 80, true); // Destination lies outside the allocation.
}

TEST(WaitcheckTest, Gfx1250MatrixOperandWaitThresholdIncludesCorePositions) {
  // A younger matrix counts once in matrix order. If it also fills one
  // of the first four slots, four of the seven later core positions
  // must still be pending while the first WMMA is pending.
  struct Case {
    unsigned preceding;
    unsigned destination;
    unsigned safe;
    unsigned source = 48;
  };
  constexpr Case cases[] = {
      {7, 40, 3},     // No second matrix.
      {0, 40, 5},     // First slot.
      {3, 40, 5},     // Last slot.
      {4, 40, 4},     // Too late to displace a core position.
      {0, 0, 4},      // Shared destination.
      {0, 256, 5},    // Same encoded destination in a different VGPR bank.
      {0, 40, 4, 60}, // Source v[60:67] exceeds the allocation and can alias v0.
  };
  for (const auto [preceding, destination, safe, source] : cases) {
    for (const unsigned count : {0u, 2u, 3u, 4u, 5u, 6u, 15u}) {
      SCOPED_TRACE(testing::Message() << preceding << "/" << destination << "/" << count);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      // v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7].
      code.insert(code.end(), {0xcc620000, 0x1c022108});
      for (unsigned i = 0; i < 7; ++i) {
        if (i == preceding) {
          // v_wmma_f32_16x16x32_f16 v[40:47], v[48:55], v[56:63], v[40:47].
          if (destination == 256) {
            append_inst(code, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
          }
          code.insert(code.end(), {0xcc600000u | (destination & 255u), 0x1ca27100u | source});
          if (destination == 256) {
            append_inst(code, s_set_vgpr_msb(0));
          }
        }
        append_inst(code, v_mov_b32(28 + i, 27));
      }
      append_inst(code, sopp(8, 0x0f9f | (count << 12)));
      append_inst(code, global_load_b32(8, 24));
      append_inst(code, s_endpgm());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_gfx12_with_vgpr_allocation(
          code, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true,
          destination == 256 ? 288 : 64, options);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      auto hazard = std::ranges::find_if(report.diagnostics, [](const auto &diagnostic) {
        return diagnostic.counter == WaitCounterKind::VaVdst && diagnostic.reg.index == 8;
      });
      ASSERT_EQ(hazard != report.diagnostics.end(), count > safe) << diagnostic_summary(report);
      if (hazard != report.diagnostics.end()) {
        EXPECT_EQ(hazard->required_count, safe);
      }
      EXPECT_EQ(report.counter_parity_exact, unsigned(count == safe));
    }
  }
}

TEST(WaitcheckTest, Gfx1250WideXdlAddsOneYoungerPositionAcrossValuPipes) {
  const std::array<uint32_t, 2> dense{0xcc600000u, 0x1c022108u};
  const std::array<uint32_t, 2> narrow{0xcc610000u, 0x1c022108u};
  for (auto matrix : {std::span<const uint32_t>{dense}, std::span<const uint32_t>{narrow},
                      std::span<const uint32_t>{kGfx1250ScaledWmma}}) {
    for (const auto target : {ROCJITSU_CODE_TARGET_GFX1250, ROCJITSU_CODE_TARGET_GFX1251}) {
      // One younger core position, plus one ordered XDL on gfx1250 for a
      // 32-bit accumulator. VOP3PX2's scale contributes no second XDL.
      const unsigned safe =
          target == ROCJITSU_CODE_TARGET_GFX1250 && matrix.front() != narrow.front() ? 2u : 1u;
      for (const unsigned count : {safe, safe + 1}) {
        SCOPED_TRACE(testing::Message() << matrix.front() << "/" << target << "/" << count);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, v_mov_b32(72, 73));
        append_inst(code, v_mov_b32(74, 75));
        code.insert(code.end(), matrix.begin(), matrix.end());
        append_inst(code, sopp(8, 0x0f9f | (count << 12)));
        append_inst(code, global_load_b32(73, 72)); // Reads the result and writes a source.
        append_inst(code, s_endpgm());
        WaitcheckOptions options;
        options.concrete_gpu_target = target;
        options.fallback_wavefront_size = 32;
        const auto report = analyze_waitcnts(code, rocjitsu::IsaFamily::Cdna5, options);
        ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
        for (unsigned reg : {72u, 73u}) {
          const auto hazard = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
            return d.counter == WaitCounterKind::VaVdst && d.reg.index == reg;
          });
          ASSERT_EQ(hazard != report.diagnostics.end(), count > safe) << diagnostic_summary(report);
          if (hazard != report.diagnostics.end()) {
            EXPECT_EQ(hazard->required_count, safe);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250TransInheritsYoungerOrderedWmmaWindow) {
  enum class Path { Normal, Disabled, Branch, Late, Narrow, DoublePrecision, Mixed };
  // If EXP is still pending, its younger ordered WMMA must also be
  // pending. At most four of the eight subsequent core VALUs can retire.
  const std::array cases{std::pair{Path::Normal, 5u}, std::pair{Path::Disabled, 1u},
                         std::pair{Path::Branch, 0u}, std::pair{Path::Late, 1u},
                         std::pair{Path::Narrow, 0u}, std::pair{Path::DoublePrecision, 5u},
                         std::pair{Path::Mixed, 7u}};
  for (const auto &[path, safe] : cases) {
    for (auto count : {safe, safe + 1}) {
      SCOPED_TRACE(testing::Message() << static_cast<unsigned>(path) << "/" << count);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 3), path == Path::Disabled ? 6 : 2));
      if (path == Path::DoublePrecision) {
        code.push_back(0x04909d4cu); // v_add_f64 v[72:73], v[76:77], v[78:79].
      } else {
        append_inst(code, v_exp_f32(72, 73));
      }
      if (path == Path::Late) {
        code.insert(code.end(), 8, 0x7e000000u); // V_NOP before the WMMA cannot cover its window.
      }
      if (path == Path::Branch) {
        append_inst(code, sopp(33, 2));
      }
      code.insert(code.end(), {path == Path::Narrow ? 0xcc610000u : 0xcc600000u, 0x1c022108u});
      if (path == Path::Mixed) {
        // Count another TRANS and ordered XDL but start the core window at the first WMMA.
        code.insert(code.end(), 4, 0x7e000000u);
        append_inst(code, v_exp_f32(74, 75));
        code.insert(code.end(), {0xcc600000u, 0x1c022108u});
        code.insert(code.end(), 4, 0x7e000000u);
      } else if (path != Path::Late) {
        code.insert(code.end(), 8, 0x7e000000u);
      }
      append_inst(code, sopp(8, 0x0f9f | (count << 12)));
      append_inst(code, global_load_b32(72));
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx1250_normal(code);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      const auto hazard = std::ranges::find_if(report.diagnostics, [](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.reg.index == 72;
      });
      ASSERT_EQ(hazard != report.diagnostics.end(), count > safe) << diagnostic_summary(report);
      if (hazard != report.diagnostics.end()) {
        EXPECT_EQ(hazard->required_count, safe);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250OrderedXdlOnOneArmCannotDischargeEarlierValu) {
  std::vector<uint32_t> code;
  append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
  append_inst(code, v_mov_b32(72, 73));
  append_inst(code, sopp(33, 2)); // One arm skips the matrix instruction.
  code.insert(code.end(), {0xcc600000, 0x1c022108});
  append_inst(code, sopp(8, 0x1f9f));
  append_inst(code, global_load_b32(72));
  append_inst(code, s_endpgm());
  const auto report = analyze_gfx1250_normal(code);
  ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &d) {
    return d.counter == WaitCounterKind::VaVdst && d.reg.index == 72 && !d.required_count;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250CompletedCoreValuOrdersEarlierMatrixOperand) {
  // v_wmma_f32_16x16x32_f16 v[0:7], v[40:47], v[114:121], v[0:7].
  for (unsigned unrelated : {4u, 5u, 6u}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    code.insert(code.end(), {0xcc600000, 0x1c02e528});
    for (unsigned i = 0; i < unrelated; ++i) {
      append_inst(code, v_mov_b32(12, 11));
    }
    append_inst(code, sopp(8, 0x1f9f)); // VA_VDST(1) leaves at most one instruction.
    append_inst(code, global_load_b32(42, 8));
    append_inst(code, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [](const auto &d) {
                                    return d.counter == WaitCounterKind::VaVdst &&
                                           d.reg.index == 42;
                                  }),
              unrelated < 5)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, TargetlessCdna5UsesConservativeWmmaCompletionWindow) {
  std::vector<uint32_t> code;
  append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
  code.insert(code.end(), {0xcc600000, 0x1c02e528}); // Dense f16 WMMA reads v42.
  for (unsigned i = 0; i < 6; ++i) {
    append_inst(code, v_mov_b32(12, 11));
  }
  append_inst(code, sopp(8, 0x1f9f)); // VA_VDST(1).
  append_inst(code, global_load_b32(42, 8));
  append_inst(code, s_endpgm());

  const auto has_hazard = [](const WaitcheckReport &report) {
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    return std::ranges::any_of(report.diagnostics, [](const auto &row) {
      return row.counter == WaitCounterKind::VaVdst && row.reg.index == 42;
    });
  };
  EXPECT_TRUE(
      has_hazard(analyze_waitcnts(std::span<const uint32_t>(code), rocjitsu::IsaFamily::Cdna5)));
  for (const auto [machine, expected] : {std::pair{EF_AMDGPU_MACH_AMDGCN_GFX1250, false},
                                         std::pair{EF_AMDGPU_MACH_AMDGCN_GFX1251, true}}) {
    WaitcheckOptions options;
    options.concrete_gpu_target =
        expected ? ROCJITSU_CODE_TARGET_GFX1251 : ROCJITSU_CODE_TARGET_GFX1250;
    EXPECT_EQ(has_hazard(analyze_waitcnts(std::span<const uint32_t>(code),
                                          rocjitsu::IsaFamily::Cdna5, options)),
              expected);
    const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    EXPECT_EQ(has_hazard(analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5)), expected);
  }
}

TEST(WaitcheckTest, Gfx1250SavedNonemptyExecRestoresCoreIssueCredit) {
  for (bool copy : {false, true}) {
    for (bool clobber : {false, true}) {
      for (bool other : {false, true}) {
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, s_mov_b32(126, 129));
        if (copy) {
          append_inst(code, s_mov_b32(8, 126));
          append_inst(code, s_mov_b32(126, 6));
        } else {
          code.push_back(0xbe882006); // s_and_saveexec_b32 s8, s6.
        }
        // One predecessor may clobber the saved mask.
        append_inst(code, s_cmp_eq_u32(3, 128));
        append_inst(code, sopp(34, 1));
        if (clobber) {
          append_inst(code, s_mov_b32(8, 128));
        } else {
          append_inst(code, sopp(0));
        }
        code.push_back(other ? 0x8c7e097e : 0x8c7e087e);   // s_or_b32 exec_lo, exec_lo, s9/s8.
        code.insert(code.end(), {0xcc600000, 0x1c02e528}); // WMMA reads v42 even with empty EXEC.
        for (unsigned i = 0; i < 6; ++i) {
          append_inst(code, v_mov_b32(12, 11));
        }
        // A later full mask cannot supply issue credit retroactively.
        append_inst(code, s_mov_b32(126, 129));
        append_inst(code, sopp(8, 0x1f9f));
        append_inst(code, ds_load_b32(42, 8));
        append_inst(code, s_endpgm());
        const auto image =
            waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        ASSERT_TRUE(report.complete);
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [](const auto &d) {
                                        return d.counter == WaitCounterKind::VaVdst &&
                                               d.reg.index == 42;
                                      }),
                  clobber || other)
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250SavedExecRejectsUnstableScalarRegisters) {
  enum class Change { NestedCopy, PendingLoad, RelativeWrite, ScalarValuWrite, PairWrite };
  for (auto change : {Change::NestedCopy, Change::PendingLoad, Change::RelativeWrite,
                      Change::ScalarValuWrite, Change::PairWrite}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(code, s_mov_b32(126, 129));
    if (change == Change::PendingLoad) {
      append_inst(code, s_load_b32(8, 12));
    }
    append_inst(code, s_mov_b32(8, 126)); // Save the known nonempty outer mask.
    switch (change) {
    case Change::NestedCopy:
      append_inst(code, s_mov_b32(9, 126));
      break;
    case Change::RelativeWrite:
      code.push_back(0xbe804280); // s_movreld_b32 s0, 0
      break;
    case Change::ScalarValuWrite:
      code.push_back(0x7e100500); // v_readfirstlane_b32 s8, v0
      break;
    case Change::PairWrite:
      code.push_back(0xbe880180); // s_mov_b64 s[8:9], 0
      break;
    case Change::PendingLoad:
      break;
    }
    append_inst(code, s_mov_b32(126, 6));
    append_inst(code, s_mov_b32(126, 8));              // Restore s8, which must still be stable.
    code.insert(code.end(), {0xcc600000, 0x1c02e528}); // WMMA reads v42.
    for (unsigned i = 0; i < 6; ++i) {
      append_inst(code, v_mov_b32(12, 11));
    }
    append_inst(code, s_mov_b32(126, 129));
    append_inst(code, sopp(8, 0x1f9f));
    append_inst(code, ds_load_b32(42, 8));
    append_inst(code, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(report.complete);
    EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                  [](const auto &d) {
                                    return d.counter == WaitCounterKind::VaVdst &&
                                           d.reg.index == 42;
                                  }),
              change != Change::NestedCopy)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250EmptyExecValuDoesNotFillWmmaCoexecutionWindow) {
  for (bool nop : {false, true}) {
    for (unsigned wait : {0u, 1u, 2u}) {
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      append_inst(code, s_mov_b32(126, 129));
      code.insert(code.end(), {0xcc600000, 0x1c02e528}); // WMMA reads v42.
      for (unsigned i = 0; i < 5; ++i) {
        append_inst(code, v_mov_b32(12, 11));
      }
      append_inst(code, s_mov_b32(126, 128));
      if (nop) {
        code.push_back(0x7e000000); // V_NOP issues even with empty EXEC.
      } else {
        append_inst(code, v_mov_b32(20, 21));
      }
      append_inst(code, s_mov_b32(126, 129));
      append_inst(code, sopp(8, 0x0f9f | (wait << 12)));
      append_inst(code, ds_load_b32(42, 8));
      append_inst(code, s_endpgm());
      const auto image =
          waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [](const auto &d) {
                                      return d.counter == WaitCounterKind::VaVdst &&
                                             d.reg.index == 42;
                                    }),
                wait == 2 && !nop)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250OptionalExpertDelayDoesNotCompleteMatrixVa) {
  for (unsigned younger : {4u, 5u, 6u}) {
    for (unsigned tag : {0u, 1u, 2u, 5u}) {
      SCOPED_TRACE(testing::Message() << younger << '/' << tag);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      const auto producer = code.size() * sizeof(uint32_t);
      code.insert(code.end(), {0xcc600000, 0x1c02e528}); // WMMA reads v[40:47].
      for (unsigned i = 0; i < younger; ++i) {
        append_inst(code, v_mov_b32(12, 11));
      }
      // TRANS32_DEP_1 selects this independent trans instruction. Its
      // completion gives no information about the younger core VALUs.
      append_inst(code, v_sqrt_f32(15, 16));
      append_inst(code, sopp(7, tag));
      append_inst(code, v_mov_b32(14, 13));
      const auto consumer = code.size() * sizeof(uint32_t);
      append_inst(code, ds_load_b32(42, 8));
      append_inst(code, s_endpgm());
      const auto image =
          waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::VaVdst &&
                                             d.producer_section_offset == producer &&
                                             d.section_offset == consumer && d.reg.index == 42;
                                    }),
                true)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250OmittedVaFieldCannotDischargeAnOldValu) {
  for (unsigned count : {13u, 14u, 15u}) {
    SCOPED_TRACE(count);
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(code, v_mov_b32(72, 73));
    for (unsigned i = 0; i < 16; ++i) {
      // v_wmma_f32_16x16x4_f32 v[18:25], v[68:69], v[118:119], 0
      code.insert(code.end(), {0xcc5d0012, 0x1a02ed44});
    }
    // Reapplying the same EXEC filter triggers a path replay at the load.
    code.push_back(0xbe8a2009); // s_and_saveexec_b32 s10, s9
    code.push_back(0xbfa50005); // s_cbranch_execz restore
    append_inst(code, sopp(8, 0x0f9f | (count << 12)));
    append_inst(code, global_load_b32(72, 116));
    append_inst(code, s_wait_xcnt_0());
    code.push_back(0x8c7e0a7e); // s_or_b32 exec_lo, exec_lo, s10
    code.push_back(0xbe8a2009); // s_and_saveexec_b32 s10, s9
    code.push_back(0xbfa50001); // s_cbranch_execz end
    code.push_back(0xbf800000); // s_nop 0
    append_inst(code, s_endpgm());

    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), count == 15 ? 1u : 0u) << diagnostic_summary(report);
    if (count == 15) {
      EXPECT_EQ(report.diagnostics.front().reg.index, 72);
      EXPECT_EQ(report.diagnostics.front().required_count, 14u);
    }
    const auto &fields = report.counter_underaccounting_diagnostics;
    const auto va = std::ranges::find(fields, WaitCounterKind::VaVdst,
                                      [](const auto &row) { return row.counter; });
    ASSERT_EQ(va != fields.end(), count < 14);
    if (va != fields.end()) {
      EXPECT_TRUE(va->has_required_dependency);
      EXPECT_EQ(va->required_count, 14u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250ReappliedExecFilterCountsCoreIssuesOnTheLiveConsumerPath) {
  enum class Guard { Same, Different, ChangeMask, ChangeSaved, WidenExec, EnterAtRestore };
  for (Guard guard : {Guard::Same, Guard::Different, Guard::ChangeMask, Guard::ChangeSaved,
                      Guard::WidenExec, Guard::EnterAtRestore}) {
    for (unsigned count : {1u, 2u, 3u}) {
      SCOPED_TRACE(testing::Message() << static_cast<unsigned>(guard) << '/' << count);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      const auto producer = code.size() * sizeof(uint32_t);
      append_inst(code, v_mov_b32(8, 3));
      append_inst(code, v_mov_b32(12, 11));
      const auto alternative = code.size();
      if (guard == Guard::EnterAtRestore) {
        code.push_back(0xbfa10000); // s_cbranch_scc0 restore
      }
      code.push_back(0xbe8a2009); // s_and_saveexec_b32 s10, s9
      const auto first_branch = code.size();
      code.push_back(0xbfa50000); // s_cbranch_execz restore
      append_inst(code, v_mov_b32(14, 13));
      const auto restore = code.size();
      code[first_branch] |= restore - first_branch - 1;
      if (guard == Guard::EnterAtRestore) {
        code[alternative] |= restore - alternative - 1;
      }
      if (guard == Guard::ChangeSaved) {
        code.push_back(0xbe8a00c1); // s_mov_b32 s10, -1
      }
      code.push_back(0x8c7e0a7e); // s_or_b32 exec_lo, exec_lo, s10
      if (guard == Guard::ChangeMask) {
        code.push_back(0xbe8900c1); // s_mov_b32 s9, -1
      }
      if (guard == Guard::WidenExec) {
        code.push_back(0xbefe00c1); // s_mov_b32 exec_lo, -1
      }
      code.push_back(guard == Guard::Different ? 0xbe8a200b : 0xbe8a2009);
      const auto second_branch = code.size();
      code.push_back(0xbfa50000); // s_cbranch_execz end
      append_inst(code, sopp(8, 0x0f9f | (count << 12)));
      const auto consumer = code.size() * sizeof(uint32_t);
      append_inst(code, global_load_b32(8, 2));
      code[second_branch] |= code.size() - second_branch - 1;
      append_inst(code, s_endpgm());
      const auto image =
          waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const unsigned required = guard == Guard::Same ? 2 : 1;
      const auto hazard = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.section_offset == consumer &&
               d.producer_section_offset == producer && d.reg.index == 8;
      });
      EXPECT_EQ(hazard != report.diagnostics.end(), count > required) << diagnostic_summary(report);
      if (hazard != report.diagnostics.end()) {
        EXPECT_EQ(hazard->required_count, required);
      }
      const auto &fields = report.counter_underaccounting_diagnostics;
      const auto stronger = std::ranges::find_if(fields, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.wait_section_offset + 4 == consumer;
      });
      EXPECT_EQ(stronger != fields.end(), count < required);
      if (stronger != fields.end()) {
        EXPECT_EQ(stronger->required_count, required);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250OrderedSignedMaskGuardsProveEarlierVaDrain) {
  enum class Variation {
    Ordered,
    Reversed,
    ChangedBound,
    ChangedBase,
    ChangedCommonMask,
    PartialWait,
    BypassWait,
    AmbiguousBank,
    BoundLoadWait,
    BoundLoadNoWait,
    RepeatedKernargSameReg,
    RepeatedKernargDifferentReg,
    SameLoadDifferentBoundWord,
    RepeatedKernargDifferentBytes,
    RepeatedKernargChangedBase,
    RepeatedKernargAlternateBase,
    RepeatedKernargNoFirstDrain,
    RepeatedKernargNoSecondDrain,
    RepeatedKernargNoAbi,
    RepeatedKernargShortExtent,
    CommonLoadWait,
    CommonLoadNoWait,
    Backedge,
    LoopBeforeProducer,
    LoopEntersAfterProducer,
    LoopBypassesWait,
    LoopChangedBound,
    LoopChangedCommonMask,
    LoopCarriesYounger,
    YoungerProducer,
  };
  const auto check = [](Variation variation) {
    const bool repeated_kernarg = variation >= Variation::RepeatedKernargSameReg &&
                                  variation <= Variation::RepeatedKernargShortExtent;
    std::vector<uint32_t> code;
    const auto append_kernarg_bound = [&](uint32_t destination, uint32_t offset) {
      const std::array<uint32_t, 2> original{0xf4102200u, 0xf8000110u};
      cdna5::SmemMachineInst load{};
      std::memcpy(&load, original.data(), sizeof(load));
      load.sdata = destination;
      load.ioffset = offset;
      append_inst(code, load);
    };
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    if (repeated_kernarg) {
      append_kernarg_bound(68, 0x110);
      if (variation != Variation::RepeatedKernargNoFirstDrain) {
        append_inst(code, sopp(71, 0));
      }
    } else if (variation == Variation::BoundLoadWait || variation == Variation::BoundLoadNoWait) {
      append_inst(code, s_load_b32(68, 0));
      if (variation == Variation::BoundLoadWait) {
        append_inst(code, sopp(71, 0)); // full KMCNT before either compare
      }
    } else {
      const bool changed_bound =
          variation == Variation::ChangedBound || variation == Variation::LoopChangedBound;
      append_inst(code, s_mov_b32(68, changed_bound ? 132 : 133));
    }
    append_inst(code, s_mov_b32(106, 193)); // vcc_lo = -1
    if (variation == Variation::CommonLoadWait || variation == Variation::CommonLoadNoWait) {
      append_inst(code, s_load_b32(29, 0));
      if (variation == Variation::CommonLoadWait) {
        append_inst(code, sopp(71, 0));
      }
    }
    if (variation == Variation::AmbiguousBank) {
      const auto alternate = code.size();
      code.push_back(0xbfa20000u); // s_cbranch_scc0 alternate VGPR bank
      append_inst(code, s_set_vgpr_msb(0));
      const auto join_branch = code.size();
      code.push_back(0xbfa00000u);
      code[alternate] |= static_cast<uint32_t>(code.size() - alternate - 1);
      append_inst(code, s_set_vgpr_msb(vgpr_msb_mode(1, 0, 0, 1)));
      code[join_branch] |= static_cast<uint32_t>(code.size() - join_branch - 1);
    }
    code.push_back(0x36240298u); // v18 = v1 & 24
    code.push_back(variation == Variation::Reversed ? 0x38262482u : 0x38262481u);
    code.insert(code.end(), {0xd4440003u, 0x02022644u}); // s3 = s68 > v19
    if (variation == Variation::ChangedBound || variation == Variation::LoopChangedBound) {
      append_inst(code, s_mov_b32(68, 133)); // A looser second bound cannot prove subset
    }
    if (variation == Variation::ChangedBase) {
      code.push_back(0x36240290u); // v18 = v1 & 16 before the later index
    }
    code.push_back(variation == Variation::Reversed ? 0x38282481u : 0x38282482u);
    if (repeated_kernarg) {
      if (variation == Variation::RepeatedKernargAlternateBase) {
        append_inst(code, sopp(33, 1)); // One path skips the kernarg pointer write.
      }
      if (variation == Variation::RepeatedKernargChangedBase) {
        append_inst(code, s_mov_b32(0, 128)); // the second address is no longer kernarg
      }
      if (variation == Variation::RepeatedKernargAlternateBase) {
        append_inst(code, s_mov_b32(0, 128));
      }
      const bool different_register = variation == Variation::RepeatedKernargDifferentReg;
      const uint32_t second_offset =
          variation == Variation::RepeatedKernargDifferentBytes ? 0x118 : 0x110;
      if (variation != Variation::SameLoadDifferentBoundWord) {
        append_kernarg_bound(different_register ? 70 : 68, second_offset);
        if (variation != Variation::RepeatedKernargNoSecondDrain) {
          append_inst(code, sopp(71, 0));
        }
      }
      uint32_t compare_word = different_register ? 0x02022846u : 0x02022844u;
      if (variation == Variation::SameLoadDifferentBoundWord) {
        compare_word = 0x02022845u;
      }
      code.insert(code.end(), {0xd4440004u, compare_word});
    } else {
      code.insert(code.end(), {0xd4440004u, 0x02022844u}); // s4 = s68 > v20
    }
    const bool common_load =
        variation == Variation::CommonLoadWait || variation == Variation::CommonLoadNoWait;
    const size_t loop_entry = code.size();
    code.push_back(common_load ? 0x8b051d03u : 0x8b056a03u); // s5 = s3 & common
    if (variation == Variation::AmbiguousBank) {
      append_inst(code, s_set_vgpr_msb(0)); // producer and consumer banks are known
    }
    const uint64_t producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(8, 3));
    if (variation == Variation::LoopBeforeProducer || variation == Variation::LoopChangedBound ||
        variation == Variation::LoopChangedCommonMask) {
      append_inst(code, s_cmp_eq_u32(0, 1)); // independent, unknown loop decision
      const int32_t displacement =
          static_cast<int32_t>(loop_entry) - static_cast<int32_t>(code.size()) - 1;
      code.push_back(0xbfa20000u | static_cast<uint16_t>(displacement));
      code.push_back(common_load ? 0x8b051d03u : 0x8b056a03u); // mask for this iteration
    }
    std::optional<size_t> bypass;
    if (variation == Variation::BypassWait || variation == Variation::LoopBypassesWait) {
      bypass = code.size();
      code.push_back(0xbfa00000u); // direct path to the later active consumer
    }
    const size_t first_save = code.size();
    code.push_back(0xbe8a2005u); // s_and_saveexec_b32 s10,s5
    const auto first_branch = code.size();
    code.push_back(0xbfa50000u); // s_cbranch_execz past the VA drain
    append_inst(code, sopp(8, variation == Variation::PartialWait ? 0x1f9f : 0x0f9f));
    code[first_branch] |= static_cast<uint32_t>(code.size() - first_branch - 1);
    code.push_back(0x8c7e0a7eu); // s_or_b32 exec_lo,exec_lo,s10
    if (variation == Variation::Backedge) {
      const int32_t displacement =
          static_cast<int32_t>(producer / sizeof(uint32_t)) - static_cast<int32_t>(code.size()) - 1;
      code.push_back(0xbfa50000u | static_cast<uint16_t>(displacement));
    }
    if (bypass) {
      code[*bypass] |= static_cast<uint32_t>(code.size() - *bypass - 1);
    }
    if (variation == Variation::ChangedCommonMask ||
        variation == Variation::LoopChangedCommonMask) {
      append_inst(code, s_mov_b32(106, 0)); // an unknown new common mask
    }
    uint64_t expected_producer = producer;
    if (variation == Variation::YoungerProducer || variation == Variation::LoopCarriesYounger) {
      expected_producer = code.size() * sizeof(uint32_t);
      append_inst(code, v_mov_b32(8, 3)); // issued after the earlier full drain
    }
    code.push_back(common_load ? 0x8b061d04u : 0x8b066a04u); // s6 = s4 & common
    code.push_back(0xbe8b2006u);                             // s_and_saveexec_b32 s11,s6
    const auto second_branch = code.size();
    code.push_back(0xbfa50000u); // s_cbranch_execz past the load
    const uint64_t consumer = code.size() * sizeof(uint32_t);
    append_inst(code, global_load_b32(8, 2));
    code[second_branch] |= static_cast<uint32_t>(code.size() - second_branch - 1);
    append_inst(code, s_wait_xcnt_0());
    code.push_back(0x8c7e0b7eu); // s_or_b32 exec_lo,exec_lo,s11
    if (variation == Variation::LoopEntersAfterProducer ||
        variation == Variation::LoopBypassesWait || variation == Variation::LoopCarriesYounger) {
      const size_t target = variation == Variation::LoopEntersAfterProducer ? first_save
                            : variation == Variation::LoopCarriesYounger
                                ? expected_producer / sizeof(uint32_t)
                                : producer / sizeof(uint32_t);
      const int32_t displacement =
          static_cast<int32_t>(target) - static_cast<int32_t>(code.size()) - 1;
      code.push_back(0xbfa20000u | static_cast<uint16_t>(displacement));
    }
    append_inst(code, s_endpgm());
    auto image = waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true,
                                                      !repeated_kernarg);
    if (repeated_kernarg) {
      Elf64_Ehdr header{};
      std::memcpy(&header, image.data(), sizeof(header));
      Elf64_Shdr rodata{};
      std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
      const size_t kd = rodata.sh_offset;
      const uint32_t extent = variation == Variation::RepeatedKernargShortExtent ? 0x110 : 0x120;
      const uint32_t full_vgprs = 63;
      const uint16_t properties =
          variation == Variation::RepeatedKernargNoAbi ? 1u << 10 : (1u << 10) | 8u;
      std::memcpy(image.data() + kd + offsetof(amdhsa::kernel_descriptor_t, kernarg_size), &extent,
                  sizeof(extent));
      std::memcpy(image.data() + kd + offsetof(amdhsa::kernel_descriptor_t, compute_pgm_rsrc1),
                  &full_vgprs, sizeof(full_vgprs));
      std::memcpy(image.data() + kd + offsetof(amdhsa::kernel_descriptor_t, kernel_code_properties),
                  &properties, sizeof(properties));
    }
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto hazard = std::ranges::find_if(report.diagnostics, [&](const auto &row) {
      return row.counter == WaitCounterKind::VaVdst &&
             row.producer_section_offset == expected_producer && row.section_offset == consumer &&
             row.reg == RegisterRef{RegClass::VGPR, 8, 1};
    });
    EXPECT_EQ(hazard == report.diagnostics.end(),
              variation == Variation::Ordered || variation == Variation::BoundLoadWait ||
                  variation == Variation::RepeatedKernargSameReg ||
                  variation == Variation::RepeatedKernargDifferentReg ||
                  variation == Variation::CommonLoadWait ||
                  variation == Variation::LoopBeforeProducer)
        << diagnostic_summary(report);
  };
  for (const auto variation : {Variation::Ordered,
                               Variation::Reversed,
                               Variation::ChangedBound,
                               Variation::ChangedBase,
                               Variation::ChangedCommonMask,
                               Variation::PartialWait,
                               Variation::BypassWait,
                               Variation::AmbiguousBank,
                               Variation::BoundLoadWait,
                               Variation::BoundLoadNoWait,
                               Variation::RepeatedKernargSameReg,
                               Variation::RepeatedKernargDifferentReg,
                               Variation::SameLoadDifferentBoundWord,
                               Variation::RepeatedKernargDifferentBytes,
                               Variation::RepeatedKernargChangedBase,
                               Variation::RepeatedKernargAlternateBase,
                               Variation::RepeatedKernargNoFirstDrain,
                               Variation::RepeatedKernargNoSecondDrain,
                               Variation::RepeatedKernargNoAbi,
                               Variation::RepeatedKernargShortExtent,
                               Variation::CommonLoadWait,
                               Variation::CommonLoadNoWait,
                               Variation::Backedge,
                               Variation::LoopBeforeProducer,
                               Variation::LoopEntersAfterProducer,
                               Variation::LoopBypassesWait,
                               Variation::LoopChangedBound,
                               Variation::LoopChangedCommonMask,
                               Variation::LoopCarriesYounger,
                               Variation::YoungerProducer}) {
    SCOPED_TRACE(static_cast<int>(variation));
    check(variation);
  }
}

TEST(WaitcheckTest, Gfx1250KernelPathUsesWmmaProgressAtEachPhysicalWait) {
  // Reduced from the AOTriton dQ bf16 schedule. VA(1) is adjacent to the
  // WMMA. It cannot use any of the eleven independent core VALUs that follow.
  for (unsigned prior : {0u, 1u}) {
    for (unsigned final : {0u, 6u, 7u, 8u, 9u, 15u}) {
      for (unsigned consumer_mask : {0u, 1u}) {
        SCOPED_TRACE(testing::Message() << prior << '/' << final << '/' << consumer_mask);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        const auto producer = code.size() * sizeof(uint32_t);
        code.insert(code.end(), {0xcc600000, 0x1c02e528}); // WMMA reads v[40:47].
        append_inst(code, sopp(8, 0x0f9f | (prior << 12)));
        for (unsigned i = 0; i < 11; ++i) {
          append_inst(code, v_mov_b32(12, 11));
        }
        append_inst(code, sopp(8, 0x0f9f | (final << 12)));
        append_inst(code, s_mov_b32(126, 128 + consumer_mask));
        const auto consumer = code.size() * sizeof(uint32_t);
        append_inst(code, ds_load_b32(42, 8));
        append_inst(code, s_endpgm());
        const auto image =
            waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::VaVdst &&
                                               d.producer_section_offset == producer &&
                                               d.section_offset == consumer && d.reg.index == 42;
                                      }),
                  prior != 0 && final > 7 && consumer_mask != 0)
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250DisabledWmmaArbStallCannotProvePartialVaWait) {
  for (unsigned mode : {2u, 6u}) {
    for (bool write_after_matrix : {false, true}) {
      SCOPED_TRACE(testing::Message() << mode << '/' << write_after_matrix);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 3), 2));
      if (!write_after_matrix && mode == 6) {
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 3), 6));
      }
      const auto producer = code.size() * sizeof(uint32_t);
      code.insert(code.end(), {0xcc600000, 0x1c02e528}); // WMMA reads v42.
      if (write_after_matrix && mode == 6) {
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 3), 6));
      }
      for (unsigned i = 0; i < 6; ++i) {
        append_inst(code, v_mov_b32(12, 11));
      }
      append_inst(code, sopp(8, 0x1f9f)); // depctr_va_vdst(1)
      const auto consumer = code.size() * sizeof(uint32_t);
      append_inst(code, global_load_b32(42, 8));
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             rocjitsu::IsaFamily::Cdna5, true, 128);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool warning = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
               d.section_offset == consumer && d.reg.index == 42;
      });
      EXPECT_EQ(warning, mode == 6) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250OutOfRangeValuDestinationStillSuppliesWmmaIssueCredit) {
  enum class IndependentValu { InRangeMove, OutOfRangeMove, Nop };
  for (auto instruction :
       {IndependentValu::InRangeMove, IndependentValu::OutOfRangeMove, IndependentValu::Nop}) {
    for (unsigned mode : {2u, 6u}) {
      SCOPED_TRACE(testing::Message() << static_cast<int>(instruction) << '/' << mode);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 3), mode));
      const auto producer = code.size() * sizeof(uint32_t);
      code.insert(code.end(), {0xcc600000u, 0x1c02e528u}); // WMMA reads v42.
      for (unsigned i = 0; i < 6; ++i) {
        if (instruction == IndependentValu::Nop) {
          code.push_back(0x7e000000u); // v_nop.
        } else {
          append_inst(code, v_mov_b32(instruction == IndependentValu::InRangeMove ? 12 : 128, 11));
        }
      }
      append_inst(code, sopp(8, 0x1f9f)); // VA_VDST(1).
      const auto consumer = code.size() * sizeof(uint32_t);
      append_inst(code, global_load_b32(42, 8));
      append_inst(code, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             rocjitsu::IsaFamily::Cdna5, true, 128);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::VaVdst &&
                                             d.producer_section_offset == producer &&
                                             d.section_offset == consumer && d.reg.index == 42;
                                    }),
                mode == 6)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250EffectiveExecQualifiesExpertVmSourceCredit) {
  for (const bool scratch : {false, true}) {
    for (const unsigned bank : {0u, 64u}) {
      for (const unsigned allocated : {48u, 320u}) {
        for (const unsigned wait : {0u, 1u, 2u}) {
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, s_mov_b32(126, 129)); // EXEC_LO=1 on every path.
          const auto producer = code.size() * sizeof(uint32_t);
          append_inst(code, global_store_b32(11, 0, 124));
          append_inst(code, s_wait_xcnt(0));
          append_inst(code, s_set_vgpr_msb(bank));
          if (scratch) {
            append_inst(code, scratch_load_b128_off(24));
          } else {
            append_inst(code, global_load_b32(24, 20, 124));
          }
          append_inst(code, s_set_vgpr_msb(0));
          const auto field = code.size() * sizeof(uint32_t);
          append_inst(code, s_wait_xcnt(0));
          append_inst(code, s_wait_alu_vm_vsrc(wait));
          const auto consumer = code.size() * sizeof(uint32_t);
          append_inst(code, v_mov_b32(11, 13));
          append_inst(code, s_endpgm());
          auto image =
              waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
          const uint32_t rsrc1 = allocated / 16 - 1;
          std::memcpy(image.data() + 0x100 + code.size() * sizeof(uint32_t) + 48, &rsrc1,
                      sizeof(rsrc1));
          AmdGpuCodeObject object(image.data(), image.size());
          for (bool parity : {false, true}) {
            SCOPED_TRACE(testing::Message() << scratch << '/' << bank << '/' << allocated << '/'
                                            << wait << '/' << parity);
            WaitcheckOptions options;
            options.check_counter_parity = parity;
            const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
            ASSERT_TRUE(report.complete);
            const unsigned bound = bank == 0 || allocated == 320;
            const auto it = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
              return d.counter == WaitCounterKind::VmVsrc && d.section_offset == consumer &&
                     d.producer_section_offset == producer && d.reg.index == 11;
            });
            EXPECT_EQ(it != report.diagnostics.end(), wait > bound) << diagnostic_summary(report);
            if (it != report.diagnostics.end()) {
              EXPECT_EQ(it->required_count, bound);
            }
            const bool recommendation =
                std::ranges::any_of(report.counter_underaccounting_diagnostics, [&](const auto &d) {
                  return d.counter == WaitCounterKind::VmVsrc && d.wait_section_offset == field &&
                         d.has_required_dependency && d.required_count == bound;
                });
            EXPECT_EQ(recommendation, parity && wait < bound);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1201VmSourceAuditKeepsIndependentPrimaryWaits) {
  for (const unsigned reg : {5u, 8u}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    append_inst(code, global_store_b32(5, 0, 124));
    append_inst(code, global_load_b32(4, 8, 124));
    const auto field = code.size() * sizeof(uint32_t);
    append_inst(code, sopp(65, 0)); // STORECNT(0) releases only the store.
    append_inst(code, s_wait_alu_vm_vsrc(0));
    append_inst(code, v_mov_b32(reg, 13));
    append_inst(code, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1201, true);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4, options);
    ASSERT_TRUE(report.complete);
    const auto it =
        std::ranges::find_if(report.counter_underaccounting_diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::VmVsrc && d.wait_section_offset == field;
        });
    ASSERT_EQ(it != report.counter_underaccounting_diagnostics.end(), reg == 5);
    if (it != report.counter_underaccounting_diagnostics.end()) {
      EXPECT_FALSE(it->has_required_dependency);
      EXPECT_EQ(it->required_count, 7u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250ExpertSourceChecksAllocatedBankInBothAnalysisModes) {
  enum class Bank { Low, High, Either };
  for (const Bank bank : {Bank::Low, Bank::High, Bank::Either}) {
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = 4 * code.size();
    append_inst(code, global_store_b32(11, 0, 124));
    code.push_back(0x8c7e0f7eu); // s_or_b32 exec_lo,exec_lo,s15
    code.push_back(0xbe842006u); // s_and_saveexec_b32 s4,s6
    code.push_back(0xbfa50001u); // s_cbranch_execz over the NOP.
    append_inst(code, sopp(0, 0));
    code.push_back(0x8c7e047eu); // s_or_b32 exec_lo,exec_lo,s4
    if (bank == Bank::Either) {
      // rsrc1 allocates only the low bank. The scalar predicate admits both choices.
      code.push_back(0xbf060709u); // s_cmp_eq_u32 s9,s7
      code.push_back(0xbfa10001u); // s_cbranch_scc0 skips the high-bank switch.
    }
    append_inst(code, s_set_vgpr_msb(bank == Bank::Low ? 0 : 64));
    append_inst(code, scratch_load_b128_off(4));
    append_inst(code, s_set_vgpr_msb(0));
    append_inst(code, s_wait_alu_vm_vsrc(1));
    append_inst(code, s_mov_b32(126, 129));
    const auto consumer = 4 * code.size();
    append_inst(code, scratch_load_b128_off(8));
    append_inst(code, s_endpgm());
    const auto image =
        waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    AmdGpuCodeObject object(image.data(), image.size());
    for (const bool parity : {false, true}) {
      WaitcheckOptions options;
      options.check_counter_parity = parity;
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [&](const auto &d) {
                                      return d.counter == WaitCounterKind::VmVsrc &&
                                             d.reg.index == 11 &&
                                             d.producer_section_offset == producer &&
                                             d.section_offset == consumer && d.required_count == 0;
                                    }),
                bank != Bank::Low)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx1250CodeObjectTracksVmVsrcInExpertMode) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  append_inst(program, global_load_b32(0));
  append_inst(program, v_mov_b32(8, 10));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 8u);
}

TEST(WaitcheckTest, Gfx1250WaitIdlePreservesExpertSchedulingMode) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  append_inst(program, s_wait_idle());
  append_inst(program, global_load_b32(0));
  append_inst(program, v_mov_b32(8, 10));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::X);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 8u);
}

TEST(WaitcheckTest, PreGfx12FlatReadsItsAddressBeforeCounterCapacityRetirement) {
  // A full VMcnt queue cannot retire the oldest load before the incoming
  // generic FLAT reads that load's address result.
  std::vector<uint32_t> program{
      0xBEFE01C1u,              // s_mov_b64 exec, -1
      0xDC548000u, 0x0C7F0002u, // global_load_dwordx2 v[12:13], v[2:3], off
  };
  for (uint32_t dest = 16; dest < 78; ++dest) {
    program.push_back(0xDC508000u);                // global_load_dword
    program.push_back((dest << 24) | 0x007F0002u); // v{dest}, v[2:3], off
  }
  const auto flat_offset = program.size() * sizeof(uint32_t);
  program.insert(program.end(), {0xDC500000u, 0x0000000Cu}); // flat_load_dword v0, v[12:13]
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    const auto report = analyze_waitcnts(program, arch);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_FALSE(report.diagnostics.empty()) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);
    EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
    EXPECT_EQ(report.diagnostics.front().section_offset, flat_offset);
    auto waited = program;
    waited.insert(waited.end() - 2, 0xBF8C0070u); // vmcnt(0) lgkmcnt(0)
    const auto safe = analyze_waitcnts(waited, arch);
    ASSERT_TRUE(safe.supported && safe.complete) << safe.analysis_error;
    EXPECT_TRUE(safe.diagnostics.empty()) << diagnostic_summary(safe);
  }
}

// Encodings from the standalone gfx1250 reproducer in issue #11843.
TEST(WaitcheckTest, Gfx1250ImplicitUsesRespectRegisterWindows) {
  struct Case {
    const char *name;
    std::vector<uint32_t> consumer;
    bool hazard;
    WaitcheckAccessKind access = WaitcheckAccessKind::Use;
  };
  const Case cases[] = {
      {"windowed writelane", {0xbf860140, 0xd7610001, 0x02010800}, false},
      {"same-register writelane", {0xd7610001, 0x02010800}, true, WaitcheckAccessKind::Def},
      {"disjoint writelane", {0xd7610005, 0x02010800}, false},
      {"real explicit read", {0x06040301}, true},                  // v_add_f32 v2, v1, v1
      {"windowed explicit read", {0xbf860101, 0x7e040301}, false}, // v_mov_b32 v2, v1
      {"windowed full write", {0xbf860140, 0x06020702}, false},
      {"windowed partial write", {0xbf860140, 0x64020702}, false},
      // An explicit low-bank source must survive remapping an implicit use of
      // the same encoded VGPR through the destination's different bank.
      {"low source aliases encoded destination", {0xbf860140, 0x64020701}, true},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    // buffer_load_b32 v1, v28, s[0:3], null offen
    std::vector<uint32_t> program{0xc405007c, 0x40800001, 0x0000001c};
    program.insert(program.end(), test.consumer.begin(), test.consumer.end());
    auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), test.hazard ? 1u : 0u) << diagnostic_summary(report);
    if (test.hazard) {
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
      EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 1, 1}));
      EXPECT_EQ(report.diagnostics[0].access, test.access);
      EXPECT_EQ(report.diagnostics[0].required_count, 0u);
    }
  }
}

TEST(WaitcheckTest, Gfx1250ImplicitUsesRetainHighBankDependencies) {
  for (uint32_t bank = 1; bank < 4; ++bank) {
    for (bool wait : {false, true}) {
      SCOPED_TRACE(bank);
      SCOPED_TRACE(wait);
      std::vector<uint32_t> program;
      append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, bank)));
      // Load and preserve-read the same high-bank v1, with low-bank sources.
      program.insert(program.end(), {0xc405007c, 0x40800001, 0x0000001c});
      if (wait) {
        append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
      }
      program.push_back(0x64020702); // v_add_f16 v1, v2, v3
      auto report = analyze_gfx1250_normal(program);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), wait ? 0u : 1u) << diagnostic_summary(report);
      if (!wait) {
        EXPECT_EQ(report.diagnostics[0].reg,
                  (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(1 + 256 * bank), 1}));
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250UnknownWindowKeepsImplicitHighBankDependency) {
  // Load v257, then make the window unknown. The partial write must retain
  // its possible dependency on v257 rather than assuming bank zero.
  const std::vector<uint32_t> program{
      0xbf860140,                         // s_set_vgpr_msb 0x140
      0xc405007c, 0x40800001, 0x0000001c, // buffer_load_b32 v1, v28, s[0:3], null offen
      0xb908f801,                         // s_setreg_b32 hwreg(HW_REG_MODE), s8
      0x64020702,                         // v_add_f16 v1, v2, v3
  };
  auto report = analyze_gfx1250_normal(program);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 257, 1}));
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
}

TEST(WaitcheckTest, Gfx1250HighVgprModeSeparatesLowLoadFromHighStoreData) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 0)));
  append_inst(program, flat_load_b32(0));
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 1, 0, 0)));
  append_inst(program, flat_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250HighVgprModeSeparatesLowLoadFromV512StoreData) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 0)));
  append_inst(program, flat_load_b32(0));
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 2, 0, 0)));
  append_inst(program, flat_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250HighVgprModeReportsSameHighStoreDataUse) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
  append_inst(program, flat_load_b32(255));
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 1, 0, 0)));
  append_inst(program, flat_store_b32(255));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 511u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 511u);
}

TEST(WaitcheckTest, Gfx1250HighVgprModeAcceptsCombinedWaitBeforeSameHighStoreDataUse) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 2)));
  append_inst(program, flat_load_b32(0));
  append_inst(program, sopp(72, 0)); // s_wait_loadcnt_dscnt loadcnt(0), dscnt(0)
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 2, 0, 0)));
  append_inst(program, flat_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250HighVgprModeReportsSameV768StoreDataUse) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 3)));
  append_inst(program, flat_load_b32(0));
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 3, 0, 0)));
  append_inst(program, flat_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 768u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 768u);
}

TEST(WaitcheckTest, Gfx1250HighVgprModeSeparatesDifferentHighBanks) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 3)));
  append_inst(program, flat_load_b32(0));
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 2, 0, 0)));
  append_inst(program, flat_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250WaitIdlePreservesHighVgprMode) {
  std::vector<uint32_t> program;
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 2)));
  append_inst(program, s_wait_idle());
  append_inst(program, flat_load_b32(0));
  append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 2, 0, 0)));
  append_inst(program, flat_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 512u);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 512u);
}

TEST(WaitcheckTest, Gfx1201Wave32MadCarryDoesNotDefineEncodedHighSgpr) {
  for (const uint16_t opcode : {rdna4::kVMadCoU64U32Vop3SdstEnc, rdna4::kVMadCoI64I32Vop3SdstEnc}) {
    SCOPED_TRACE(opcode);
    std::vector<uint32_t> program;
    append_inst(program, v_add_f32_e32(4, 2, 4)); // Track the s[2:3] pair.
    append_v_mad_co_s2(program, opcode);
    append_inst(program, v_add_f32_e32(5, 3, 5));

    WaitcheckOptions options;
    options.fallback_wavefront_size = 32;
    auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

    EXPECT_TRUE(report.supported) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1201Wave32MadCarryStillRequiresWaitForLowSgpr) {
  for (const uint16_t opcode : {rdna4::kVMadCoU64U32Vop3SdstEnc, rdna4::kVMadCoI64I32Vop3SdstEnc}) {
    SCOPED_TRACE(opcode);
    std::vector<uint32_t> program;
    append_inst(program, v_add_f32_e32(4, 2, 4));
    append_v_mad_co_s2(program, opcode);
    append_inst(program, v_add_f32_e32(5, 2, 5));

    auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].reg.index, 2u);
    EXPECT_NE(report.diagnostics[0].message.find("depctr_va_sdst(0)"), std::string::npos);
  }
}

TEST(WaitcheckTest, Gfx1201Wave64MadCarryDefinesEncodedHighSgpr) {
  for (const uint16_t opcode : {rdna4::kVMadCoU64U32Vop3SdstEnc, rdna4::kVMadCoI64I32Vop3SdstEnc}) {
    SCOPED_TRACE(opcode);
    std::vector<uint32_t> program;
    append_inst(program, v_add_f32_e32(4, 2, 4));
    append_v_mad_co_s2(program, opcode);
    append_inst(program, v_add_f32_e32(5, 3, 5));

    const auto image =
        rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
    AmdGpuCodeObject code_object(image.data(), image.size());
    auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].reg.index, 3u);
    EXPECT_NE(report.diagnostics[0].message.find("depctr_va_sdst(0)"), std::string::npos);
  }
}

TEST(WaitcheckTest, Gfx1250VopdCndmaskDoesNotRequireWaitAluVaVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1)); // VALU reads VCC, tracking it.
  append_inst(program, v_cmp_gt_u32_e32(5, 12));      // VALU writes VCC.
  append_v_dual_cndmask_b32_v2_v1_v2_dual_mov_b32_v1_0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ScalarVccBranchesClearValuVccBeforeIndirectTransfer) {
  for (const uint32_t branch : {33u, 34u, 35u, 36u, 37u, 38u}) {
    SCOPED_TRACE(branch);
    std::vector<uint32_t> program;
    append_inst(program, v_cndmask_b32_e32(0, 128, 1));
    append_inst(program, v_cmp_gt_u32_e32(5, 12));
    append_inst(program, sopp(branch, 0));
    program.push_back(build_s_setpc_b64(8, rocjitsu::IsaFamily::Rdna4).value());
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                            /*wave32=*/true);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, 0);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    if (branch == 35u || branch == 36u) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    } else {
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::ControlTransfer);
      EXPECT_NE(report.diagnostics.front().message.find("depctr_va_vcc(0)"), std::string::npos);
    }
  }
}

// Minimized from a gfx1150 CK kernel in the PyTorch nightly corpus.  The
// producer has 61 younger VMEM events at vmcnt(62), so that wait may leave it
// pending. Eight further ordered loads force its retirement at admission.
TEST(WaitcheckTest, Gfx1150NewLoadsRetireOldResultAfterMaximumPartialWait) {
  std::vector<uint32_t> program;
  append_gfx1150_global_load_b32(program, 32);
  for (uint32_t i = 0; i < 61; ++i) {
    append_gfx1150_global_load_b32(program, static_cast<uint8_t>(64 + i));
  }
  program.push_back(0xBF89FBF7u); // s_waitcnt vmcnt(62)
  for (uint32_t i = 0; i < 8; ++i) {
    append_gfx1150_global_load_b32(program, static_cast<uint8_t>(160 + i));
  }
  append_inst(program, v_mov_b32(200, 32));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3_5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

// Internal ordering ages may exceed VM_VSRC's 3-bit wait field, but a reported
// dependency must remain encodable.
TEST(WaitcheckTest, Gfx1250ClampsVmVsrcDiagnosticPastDependencyWaitLimit) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  for (uint32_t i = 0; i < 8; ++i) {
    append_gfx1250_ds_bpermute_b32(program, 10 + i, 1, 100 + i);
  }
  append_inst(program, v_mov_b32(100, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].required_count, 6u);
}

// depctr_vm_vsrc(7) is the no-wait sentinel. Other s_wait_alu fields must not
// make it retire an old VM_VSRC hazard whose internal ordering age exceeds 6.
TEST(WaitcheckTest, Gfx1250WaitAluNoWaitPreservesVmVsrcPastDependencyWaitLimit) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  for (uint32_t i = 0; i < 8; ++i) {
    append_gfx1250_ds_bpermute_b32(program, 10 + i, 1, 100 + i);
  }
  append_inst(program, s_wait_alu_sa_sdst_0());
  append_inst(program, v_mov_b32(100, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 100, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 6u);
}

TEST(WaitcheckTest, Gfx1250MaximumWaitAluRetiresOldVmVsrcPastDependencyWaitLimit) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  for (uint32_t i = 0; i < 8; ++i) {
    append_gfx1250_ds_bpermute_b32(program, 10 + i, 1, 100 + i);
  }
  append_inst(program, s_wait_alu_vm_vsrc(6));
  append_inst(program, v_mov_b32(100, 0));
  append_inst(program, v_mov_b32(102, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 102, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 5u);
}

// Reduced from the gfx1250 top-k/top-p kernel attached to #11864. VM_VSRC has
// only a 3-bit wait field, but DS_CNT can distinguish more than seven younger
// source reads. Saturating internal VM_VSRC ages at depctr_vm_vsrc(6) makes the
// first wait spuriously lose the ordering needed by the second wait.
TEST(WaitcheckTest, Gfx1250DscntPartialWaitsRetireVmVsrcPastDependencyWaitLimit) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  for (uint32_t i = 0; i < 8; ++i) {
    append_gfx1250_ds_bpermute_b32(program, 10 + i, 1, 100 + i);
  }
  append_inst(program, sopp(70, 7)); // s_wait_dscnt 7 retires the oldest operation.
  append_inst(program, sopp(70, 1)); // The source read of v106 is now complete.
  append_inst(program, v_mov_b32(106, 0));
  append_inst(program, v_mov_b32(107, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 107, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx1250DscntMaximumPartialWaitRetiresSaturatedVmVsrcAges) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  for (uint32_t i = 0; i < 64; ++i) {
    append_gfx1250_ds_bpermute_b32(program, 10 + i, 1, 100 + i);
  }
  append_inst(program, sopp(70, 62)); // Leaves the 62 youngest DS operations pending.
  append_inst(program, v_mov_b32(100, 0));
  append_inst(program, v_mov_b32(102, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 102, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 6u);
}

TEST(WaitcheckTest, Gfx1250DscntNoWaitPreservesTheOldestStillAdmittedVmVsrc) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  for (uint32_t i = 0; i < 64; ++i) {
    append_gfx1250_ds_bpermute_b32(program, 10 + i, 1, 100 + i);
  }
  append_inst(program, sopp(70, 63)); // DSCNT's all-ones no-wait sentinel.
  append_inst(program, v_mov_b32(101, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 101, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 6u);
}

// Interleaved VMEM requests do not count as younger LDS source reads.
// The DSCNT wait releases the first DS, and one younger DS still orders the second.
TEST(WaitcheckTest, Gfx1250DscntUsesPrimaryOrderPastInterleavedVmVsrcSaturation) {
  constexpr uint32_t kHwRegWaveSchedMode = 26;
  std::vector<uint32_t> program;
  append_inst(program, s_setreg_imm32_b32(hwreg(kHwRegWaveSchedMode, 0, 2), 2));
  append_gfx1250_ds_bpermute_b32(program, 10, 1, 100);
  append_gfx1250_ds_bpermute_b32(program, 11, 1, 101);
  append_global_loads(program, 63, 20);
  append_gfx1250_ds_bpermute_b32(program, 12, 1, 102);
  append_inst(program, sopp(70, 2)); // Leaves the two youngest DS operations pending.
  append_inst(program, v_mov_b32(100, 0));
  append_inst(program, v_mov_b32(101, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 101, 1}));
  EXPECT_EQ(report.diagnostics[0].required_count, 1u);
}

TEST(WaitcheckTest, Gfx1201CndmaskDoesNotReadAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_s_load_b64_s2_s16_imm196(program);
  append_v_cndmask_b32_e64_v6_0_1_s(program, 1);

  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201CndmaskReportsPendingMaskSgpr) {
  std::vector<uint32_t> program;
  append_s_load_b64_s2_s16_imm196(program);
  append_v_cndmask_b32_e64_v6_0_1_s(program, 2);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 2, 1}));
}

TEST(WaitcheckTest, Gfx1201Vop3CarryOutDoesNotDefineAdjacentSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(1, 16));
  append_v_sub_co_u32_v0_s0_v0_v8(program);

  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsPendingVop3CarryOutSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(0, 16));
  append_v_sub_co_u32_v0_s0_v0_v8(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 0, 1}));
}

TEST(WaitcheckTest, Gfx1201DivScaleDoesNotDefineAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_div_scale_f32_v5_s2_s8_s9_s8(program);

  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsPendingDivScaleMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 16));
  append_v_div_scale_f32_v5_s2_s8_s9_s8(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 2, 1}));
}

TEST(WaitcheckTest, Gfx1201Wave32CodeObjectDivScaleDoesNotDefineAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_div_scale_f32_v5_s2_s8_s9_s8(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  const auto kernels = waitcheck_kernels(code_object);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_EQ(kernels.size(), 1u);
  EXPECT_EQ(kernels[0].wavefront_size, 32u);
  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201Wave64DivScaleDefinesBothMaskSgprs) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_div_scale_f32_v5_s2_s8_s9_s8(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 3, 1}));
}

TEST(WaitcheckTest, SymbolLessRdna4KeepsTargetDerivedWave32Default) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_div_scale_f32_v5_s2_s8_s9_s8(program);
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_endpgm());
  const auto image = waitcheck_test::make_gfx_symbol_less_code_object(
      program, EF_AMDGPU_MACH_AMDGCN_GFX1201, /*wave32=*/true);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_TRUE(waitcheck_kernels(object).empty());
  const auto automatic = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4);
  WaitcheckOptions wave64;
  wave64.fallback_wavefront_size = 64;
  const auto explicit64 = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4, wave64);
  ASSERT_TRUE(automatic.supported && explicit64.supported);
  EXPECT_TRUE(automatic.diagnostics.empty()) << diagnostic_summary(automatic);
  EXPECT_EQ(explicit64.diagnostics_observed, 1u) << diagnostic_summary(explicit64);
}

TEST(WaitcheckTest, Gfx1250Wave32VopCompareDoesNotDefineAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 16));
  append_v_cmp_gt_u32_sdst_s5_v12(program, 1);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250Wave64DescriptorPreservesFixedCompareWidth) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 16));
  append_v_cmp_gt_u32_sdst_s5_v12(program, 1);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250Wave32VopdCndmaskDoesNotUseAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(1, 16));
  append_v_dual_add_nc_u32_v11_1_v10_cndmask_v8_v8_v12_s0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250LegacyDescriptorVopdCndmaskUsesWave32Mask) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(1, 16));
  append_v_dual_add_nc_u32_v11_1_v10_cndmask_v8_v8_v12_s0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250Wave32Vop3CndmaskDoesNotUseAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(1, 16));
  append_v_cndmask_b32_v8_v8_v12_s0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250LegacyDescriptorVop3CndmaskUsesWave32Mask) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(1, 16));
  append_v_cndmask_b32_v8_v8_v12_s0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250Wave32Vop3CndmaskB16DoesNotUseAdjacentMaskSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_cndmask_b16_v1_v1_v14_s2(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250LegacyDescriptorVop3CndmaskB16UsesWave32Mask) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_cndmask_b16_v1_v1_v14_s2(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250Vop3True16DestinationUsesFullEightBitVgprIndex) {
  std::vector<uint32_t> program;
  append_global_load_b128_v6_v137_s2(program);
  append_v_and_b16_v134_ff_v134(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201Vop3CarryInDoesNotReadAdjacentSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(1, 16));
  append_v_sub_co_ci_u32_v1_null_v1_v12_s0(program);

  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsPendingVop3CarryInSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(0, 16));
  append_v_sub_co_ci_u32_v1_null_v1_v12_s0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 0, 1}));
}

TEST(WaitcheckTest, Gfx1250SBufferLoadSbaseUsesPhysicalDescriptorRegister) {
  std::vector<uint32_t> program;
  append_s_buffer_load_b128_s8_s12_imm48(program);
  append_s_buffer_load_b64_s20_s12_imm64(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201SBufferLoadSbaseUsesPhysicalDescriptorRegister) {
  std::vector<uint32_t> program;
  append_s_buffer_load_b128_s16_s8_imm32(program);
  append_s_buffer_load_b128_s0_s8_imm0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsKmcntBeforeSBufferDescriptorUse) {
  std::vector<uint32_t> program;
  append_s_buffer_load_b128_s8_s12_imm48(program);
  append_s_buffer_load_b128_s0_s8_imm0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 8, 1}));
}

TEST(WaitcheckTest, Gfx1201CounterParityForcesZeroForMixedKmcntEventKinds) {
  std::vector<uint32_t> program;
  append_inst(program, s_sendmsg_rtn_b32(4));
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0.
  append_inst(program, s_mov_b32(8, 4));

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx1201RejectsPartialWaitForMixedKmcntEventKinds) {
  std::vector<uint32_t> program;
  append_inst(program, s_sendmsg_rtn_b32(4));
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, sopp(71, 1)); // s_wait_kmcnt 1 cannot advance a mixed counter.
  append_inst(program, s_mov_b32(8, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_EQ(report.diagnostics[0].producer_instruction, "s_sendmsg_rtn_b32 s4, 1");
}

TEST(WaitcheckTest, Gfx1201TrapTwoKeepsUnboundHandlerFallthrough) {
  for (uint16_t trap_id : {uint16_t{2}, uint16_t{0x12}, uint16_t{0x102}}) {
    for (bool waited : {false, true}) {
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(0));
      program.push_back(build_s_trap(rocjitsu::IsaFamily::Rdna4, trap_id).value());
      if (waited) {
        append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0.
      }
      const auto consumer = program.size() * sizeof(uint32_t);
      append_inst(program, v_mov_b32(1, 0));
      append_inst(program, s_endpgm());
      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201, true);
      AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u) << diagnostic_summary(report);
      if (!waited) {
        EXPECT_EQ(report.diagnostics.front().section_offset, consumer);
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);
      }
      const auto raw =
          analyze_waitcnts(std::span<const uint32_t>(program), rocjitsu::IsaFamily::Rdna4);
      EXPECT_FALSE(raw.complete);
    }
  }
}

TEST(WaitcheckTest, Gfx1150TrapTwoWithValidFallthroughRetainsHazard) {
  std::vector<uint32_t> program;
  append_gfx1150_global_load_b32(program, 0);
  program.push_back(build_s_trap(rocjitsu::IsaFamily::Rdna3_5, 2).value());
  append_gfx1100_v_mov_b32_v1_v0(program);
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Rdna3_5).value());
  const auto image =
      waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().section_offset, 12u);
}

TEST(WaitcheckTest, Gfx1100TrapTwoRetainsReachableLoadConsumer) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  program.push_back(build_s_trap(rocjitsu::IsaFamily::Rdna3, 2).value());
  append_gfx1100_v_mov_b32_v1_v0(program);
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Rdna3).value());

  const auto report = analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Rdna3);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_TRUE(report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics.front().section_offset, 12u);

  program.insert(program.begin() + 3, 0xbf8903f7u); // s_waitcnt vmcnt(0).
  const auto protected_report =
      analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Rdna3);
  EXPECT_TRUE(protected_report.supported) << protected_report.analysis_error;
  EXPECT_TRUE(protected_report.complete) << protected_report.analysis_error;
  EXPECT_TRUE(protected_report.diagnostics.empty()) << diagnostic_summary(protected_report);
}

TEST(WaitcheckTest, Gfx1100TrapTwoRawSpanDoesNotClaimCleanFallthrough) {
  std::vector<uint32_t> program;
  append_gfx1100_global_load_b32_v0_v8_s0(program);
  program.push_back(build_s_trap(rocjitsu::IsaFamily::Rdna3, 2).value());
  append_gfx1100_v_mov_b32_v1_v0(program);

  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna3);
  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete);
}

TEST(WaitcheckTest, Gfx1201ResolvedSwappcPreservesCanonicalizedPcHighHalf) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;

  // PyTorch's gfx1201 address builder canonicalizes the upper 16 bits of the
  // getpc result before applying its PC-relative delta. The helper entry wait
  // must still flow back to the continuation that consumes v0.
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));                                              // 0x00.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Rdna4).value()); // 0x0c.
  program.push_back(0xBE890F09u); // 0x10: s_sext_i32_i16 s9, s9.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Rdna4)
                        .value()); // 0x14.
  program.push_back(28);           // Base 0x10 -> helper 0x2c.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Rdna4)
                        .value()); // 0x1c.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Rdna4).value()); // 0x20.
  append_inst(program, v_mov_b32(1, 0));                                                 // 0x24.
  append_inst(program, s_endpgm());                                                      // 0x28.
  append_inst(program, sopp(64, 0)); // 0x2c helper.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Rdna4, 0x48, 0,
                                        kReturnSreg)
                        .value()); // 0x30 return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsValuSgprHazardBeforeResolvedSwappcCall) {
  const std::vector<uint32_t> program =
      gfx1201_swappc_valu_sgpr_boundary_program(/*include_wait=*/false);
  ASSERT_FALSE(program.empty());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.kind, WaitcheckDiagnosticKind::SgprDepctr);
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.instruction.find("s_swappc_b64"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("depctr_va_sdst(0)"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("control transfer"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201AcceptsValuSgprWaitBeforeResolvedSwappcCall) {
  const std::vector<uint32_t> program =
      gfx1201_swappc_valu_sgpr_boundary_program(/*include_wait=*/true);
  ASSERT_FALSE(program.empty());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsValuSgprHazardBeforeResolvedDirectCall) {
  const std::vector<uint32_t> program =
      gfx1201_call_valu_sgpr_boundary_program(/*include_wait=*/false);
  ASSERT_FALSE(program.empty());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.instruction.find("s_call_b64"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("depctr_va_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201AcceptsValuSgprWaitBeforeResolvedDirectCall) {
  const std::vector<uint32_t> program =
      gfx1201_call_valu_sgpr_boundary_program(/*include_wait=*/true);
  ASSERT_FALSE(program.empty());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsSaluSgprHazardBeforeResolvedFunctionReturn) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  program.push_back(build_s_call_b64(kReturnSreg, 1, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.instruction.find("s_setpc_b64"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201AcceptsSaluSgprWaitBeforeResolvedFunctionReturn) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  program.push_back(build_s_call_b64(kReturnSreg, 1, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  append_inst(program, s_wait_alu_sa_sdst_0());
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ReportsValuVccHazardBeforeResolvedSwappcCall) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;
  std::vector<uint32_t> program;
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Rdna4).value());
  program.push_back(
      build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand, rocjitsu::IsaFamily::Rdna4)
          .value());
  const size_t delta_word = program.size();
  program.push_back(0);
  program.push_back(
      build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0, rocjitsu::IsaFamily::Rdna4)
          .value());
  append_inst(program, v_cndmask_b32_e32(/*vdst=*/0, /*src0=*/0, /*vsrc1=*/0));
  append_inst(program, v_cmp_gt_u32_e32(/*src0=*/0, /*vsrc1=*/0));
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  const uint64_t helper_offset = program.size() * sizeof(uint32_t);
  constexpr uint64_t kGetpcResultOffset = sizeof(uint32_t);
  program[delta_word] = static_cast<uint32_t>(helper_offset - kGetpcResultOffset);
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VCC, 0, 1}));
  EXPECT_NE(diagnostic.message.find("depctr_va_vcc(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201UnresolvedSetpcStillChecksSgprBoundaryHazards) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  program.push_back(build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_FALSE(report.complete);
  EXPECT_FALSE(report.passed());
  EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_NE(report.diagnostics.front().message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201UnresolvedSwappcConservativelySeedsItsContinuation) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  program.push_back(
      build_s_swappc_b64(kReturnSreg, /*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, s_endpgm());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_FALSE(report.complete);
  EXPECT_FALSE(report.passed());
  EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201UnresolvedSwappcLinkRegisterIsPendingAtContinuation) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  program.push_back(
      build_s_swappc_b64(kReturnSreg, /*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/kReturnSreg, /*vsrc1=*/0));
  append_inst(program, s_endpgm());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_FALSE(report.complete);
  EXPECT_FALSE(report.passed());
  EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, kReturnSreg, 1}));
  EXPECT_NE(diagnostic.producer_instruction.find("s_swappc_b64"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201ResolvedCallLinkRegisterIsPendingAtContinuation) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  program.push_back(
      build_s_call_b64(kReturnSreg, /*offset_dwords=*/2, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/kReturnSreg, /*vsrc1=*/0));
  append_inst(program, s_endpgm());
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, kReturnSreg, 1}));
  EXPECT_NE(diagnostic.producer_instruction.find("s_call_b64"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201WaitClearsResolvedCallLinkRegisterAtContinuation) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  program.push_back(
      build_s_call_b64(kReturnSreg, /*offset_dwords=*/3, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_wait_alu_sa_sdst_0());
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/kReturnSreg, /*vsrc1=*/0));
  append_inst(program, s_endpgm());
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250ClosesBankPreservingNestedDeviceCalls) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  for (bool unknown_callee : {false, true}) {
    for (bool changes_bank : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "unknown callee " << unknown_callee << ", changes bank " << changes_bank);
      const uint32_t end = build_s_endpgm(arch).value();
      const uint32_t ret = build_s_setpc_b64(30, arch).value();
      const std::vector<uint32_t> entry = {
          0xbe804700u, // 0x00: getpc s[0:1]
          0xa980fe00u,
          80u,
          0u, // 0x04: s[0:1] = .text+0x54
          0xd761002cu,
          0x02010000u, // 0x10: stash both halves in v44
          0xd761002cu,
          0x02010201u,                           // 0x18: v44 lane 1
          build_s_call_b64(30, 6, arch).value(), // 0x20: nested device helper at 0x3c
          0xd7600000u,
          0x0201012cu, // 0x24: readlane s0, v44, 0
          0xd7600001u,
          0x0201032cu,                             // 0x2c: readlane s1, v44, 1
          build_s_swappc_b64(30, 0, arch).value(), // 0x34: use stashed target
          end,                                     // 0x38
      };
      const std::vector<uint32_t> helper = {
          0xbec0011eu,                           // 0x3c: save caller return address in s[64:65]
          build_s_call_b64(30, 2, arch).value(), // 0x40: nested leaf at 0x4c
          0xbe9e0140u,                           // 0x44: restore s[30:31]
          ret,                                   // 0x48: return to entry
          unknown_callee ? build_s_swappc_b64(4, 8, arch).value()
          : changes_bank ? 0xbf860041u
                         : build_s_nop(0, arch).value(),
          ret, // 0x50
      };
      auto program = entry;
      // Independent callee at 0x54 is reached through the reconstructed pair.
      program.insert(program.end(), helper.begin(), helper.end());
      program.push_back(ret);
      const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             arch, true, 320);
      EXPECT_EQ(report.complete, !unknown_callee && !changes_bank) << report.analysis_error;
    }
  }
}

TEST(WaitcheckTest, Gfx1250NestedIndirectCallWaitsForReachablePredecessorProof) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  const uint32_t ret = build_s_setpc_b64(30, arch).value();
  const uint32_t call = build_s_swappc_b64(30, 0, arch).value();
  for (bool bypass_builder : {false, true}) {
    SCOPED_TRACE(bypass_builder);
    // The branch in the first helper delays discovery of the second helper.
    // Its local call can be found before the caller edge, then lose its proof
    // when discovery splits the address builder from the call.
    const uint32_t branch = bypass_builder ? 0xbfa20004u : build_s_nop(0, arch).value();
    const std::vector<uint32_t> program{
        0xbe804700,
        0xa980fe00,
        20,
        0, // getpc + 20 in s[0:1]
        call,
        build_s_endpgm(arch).value(),
        0xbeb2011e, // 0x18 save the link in s[50:51]
        0xbe804700,
        0xa980fe00,
        28,
        0, // getpc + 28 in s[0:1]
        0xbfa00000,
        call, // s_branch to the call
        0xbe9e0132,
        ret, // restore the link and return
        0xbeb4011e,
        branch, // 0x3c save in s[52:53], optionally skip the builder
        0xbe824700,
        0xa982fe02,
        24,
        0, // getpc + 24 in s[2:3]
        build_s_swappc_b64(30, 2, arch).value(),
        0xbe9e0134,
        ret, // restore the link and return
        0xee05007c,
        0,
        8,          // 0x60 global_load_b32 v0, v[8:9], off
        0x7e020300, // v_mov_b32 v1, v0 without a wait
        ret};
    const auto report =
        analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, arch, true, 16);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, !bypass_builder) << report.analysis_error;
    if (!bypass_builder) {
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
      EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0x60u);
      EXPECT_EQ(report.diagnostics[0].section_offset, 0x6cu);
    }
  }
}

TEST(WaitcheckTest, Gfx1250DecodesReferencedHelperToVerifyItsLoopCarriedCallTarget) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  for (bool clobber_target : {false, true}) {
    SCOPED_TRACE(clobber_target);
    const uint32_t end = build_s_endpgm(arch).value();
    const uint32_t ret = build_s_setpc_b64(30, arch).value();
    // The backward branch reaches the copy from the temporary's previous
    // call. Only a leaf that leaves s72:s73 intact permits the next iteration.
    const std::vector<uint32_t> caller{0xbec84700u, // 0x00: s_get_pc_i64 s[72:73]
                                       0xa9c8fe48u,
                                       28u,
                                       0u,          // 0x04: s[72:73] = .text+0x20
                                       0xbe800148u, // 0x10: s_mov_b64 s[0:1], s[72:73]
                                       build_s_swappc_b64(30, 0, arch).value(),
                                       0xbfa1fffdu, // 0x18: s_cbranch_scc0 back to the copy
                                       end};
    const std::vector<uint32_t> helper{clobber_target ? 0xbec80080u : build_s_nop(0, arch).value(),
                                       ret};
    const auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"caller", caller}, {"helper", helper}}, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    EXPECT_EQ(report.complete, !clobber_target) << report.analysis_error;
  }
}

TEST(WaitcheckTest, Gfx1201RelaxedProgramExitPreservesOnlyTheObservableTransferHazards) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna4;
  for (bool program_exit : {false, true}) {
    for (bool report_sgpr : {false, true}) {
      SCOPED_TRACE(::testing::Message() << program_exit << " " << report_sgpr);
      std::vector<uint32_t> program;
      append_inst(program, v_cndmask_b32_e32(0, 0, 0)); // Track VCC through a VALU read.
      append_inst(program, v_add_f32_e32(1, 2, 1));     // Track s2 independently.
      append_inst(program, v_cmp_gt_u32_e32(0, 0));
      program.push_back(build_s_getpc_b64(8, arch).value());
      const size_t getpc_next = program.size();
      append_inst(program, s_wait_alu_sa_sdst_0());
      program.push_back(build_s_add_u32(8, 8, 255, arch).value());
      const size_t delta_word = program.size();
      program.push_back(0);
      program.push_back(build_s_addc_u32(9, 9, 128, arch).value());
      append_inst(program, s_wait_alu_sa_sdst_0());
      if (report_sgpr) {
        append_inst(program, s_mov_b32(2, 128));
      }
      const size_t branch = program.size() * sizeof(uint32_t);
      program.push_back(build_s_setpc_b64(8, arch).value());
      append_inst(program, s_endpgm());
      program[delta_word] = static_cast<uint32_t>((program.size() - getpc_next) * sizeof(uint32_t));
      if (!program_exit) {
        append_inst(program, v_cndmask_b32_e32(3, 0, 3));
      }
      append_inst(program, s_endpgm());
      const auto image = waitcheck_test::make_gfx1201_code_object(program);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), unsigned(!program_exit) + unsigned(report_sgpr))
          << diagnostic_summary(report);
      for (const auto &diagnostic : report.diagnostics) {
        EXPECT_EQ(diagnostic.section_offset, branch);
        EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
        EXPECT_TRUE((!program_exit && diagnostic.reg.cls == RegClass::VCC) ||
                    (report_sgpr && diagnostic.reg == (RegisterRef{RegClass::SGPR, 2, 1})));
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1201ResolvedIndirectBranchPreservesOrdinarySgprState) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;
  std::vector<uint32_t> program;
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Rdna4).value());
  program.push_back(
      build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand, rocjitsu::IsaFamily::Rdna4)
          .value());
  const size_t delta_word = program.size();
  program.push_back(0);
  program.push_back(
      build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0, rocjitsu::IsaFamily::Rdna4)
          .value());
  program.push_back(build_s_setpc_b64(kTargetSreg, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  const uint64_t target_offset = program.size() * sizeof(uint32_t);
  constexpr uint64_t kGetpcResultOffset = sizeof(uint32_t);
  program[delta_word] = static_cast<uint32_t>(target_offset - kGetpcResultOffset);
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, s_endpgm());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_GE(report.instructions_analyzed, 7u);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201DirectBranchPreservesPendingSgprHazard) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  program.push_back(build_s_branch(/*offset_dwords=*/1, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  append_inst(program, v_add_f32_e32(/*vdst=*/1, /*src0=*/2, /*vsrc1=*/1));
  append_inst(program, s_endpgm());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.instruction.find("v_add_f32"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201SymbolLessSectionConservativelySeedsEveryCfgRoot) {
  std::vector<uint32_t> program;
  append_inst(program, s_endpgm());
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, s_endpgm());
  const auto image = rocjitsu::waitcheck_test::make_gfx_symbol_less_code_object(
      program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::SGPR, 2, 1}));
}

TEST(WaitcheckTest, Gfx1201ReportsSaluVccHazardAtControlTransfer) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(/*vdst=*/0, /*src0=*/0, /*vsrc1=*/0));
  append_inst(program, s_mov_b32(/*sdst=*/106, /*ssrc0=*/128)); // vcc_lo.
  program.push_back(build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VCC, 0, 1}));
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201ControlTransferReportsOneRepresentativePerDepctrField) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, v_cndmask_b32_e32(/*vdst=*/1, /*src0=*/0, /*vsrc1=*/1));
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  append_inst(program, s_mov_b32(/*sdst=*/106, /*ssrc0=*/128)); // vcc_lo.
  program.push_back(build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201ScalarIssueStallClearsValuSgprHazardBeforeTransfer) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(readlane.succeeded());
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  // Any register-bearing SALU instruction supplies the hardware issue stall
  // modeled by AMDGPUInsertDelayAlu, even when its operands are unrelated.
  append_inst(program, s_mov_b32(/*sdst=*/4, /*ssrc0=*/128));
  program.push_back(build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250DoesNotApplyRdna4SgprControlTransferRules) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  program.push_back(build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Cdna5).value());
  const auto image = rocjitsu::waitcheck_test::make_gfx1250_code_object(program);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1201ControlTransferReportsEveryOutstandingSgprWaitField) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(program, v_add_f32_e32(/*vdst=*/1, /*src0=*/4, /*vsrc1=*/1));
  append_inst(program, v_cndmask_b32_e32(/*vdst=*/2, /*src0=*/0, /*vsrc1=*/2));
  append_inst(program, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/4, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(readlane.succeeded());
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  append_inst(program, v_cmp_gt_u32_e32(/*src0=*/0, /*vsrc1=*/0));
  program.push_back(build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 3u) << diagnostic_summary(report);
  // A single all-zero depctr wait repairs every register covered by a field.
  // Report one representative register per required field instead of emitting
  // a duplicate diagnostic for every outstanding lane.
  std::set<std::string> fields;
  for (const WaitcheckDiagnostic &diagnostic : report.diagnostics) {
    EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::ControlTransfer);
    if (diagnostic.message.find("depctr_sa_sdst(0)") != std::string::npos) {
      fields.insert("sa_sdst");
    }
    if (diagnostic.message.find("depctr_va_sdst(0)") != std::string::npos) {
      fields.insert("va_sdst");
    }
    if (diagnostic.message.find("depctr_va_vcc(0)") != std::string::npos) {
      fields.insert("va_vcc");
    }
  }
  EXPECT_EQ(fields, (std::set<std::string>{"sa_sdst", "va_sdst", "va_vcc"}));
}

TEST(WaitcheckTest, Gfx1201NonEntryFunctionConservativelyTracksEverySgprPair) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> function;
  append_inst(function, s_mov_b32(/*sdst=*/2, /*ssrc0=*/128));
  append_inst(function, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  append_inst(function, s_wait_alu_sa_sdst_0());
  function.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx1201_function_only_code_object({{"helper", function}});
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::SGPR, 2, 1}));
  EXPECT_NE(diagnostic.message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1201NonEntryFunctionConservativelyTracksVcc) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> function;
  append_inst(function, v_cmp_gt_u32_e32(/*src0=*/0, /*vsrc1=*/0));
  append_inst(function, v_cndmask_b32_e32(/*vdst=*/0, /*src0=*/0, /*vsrc1=*/0));
  append_inst(function, s_wait_alu_va_vcc_0());
  function.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  const auto image =
      rocjitsu::waitcheck_test::make_gfx1201_function_only_code_object({{"helper", function}});
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const WaitcheckDiagnostic &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VCC, 0, 1}));
  EXPECT_NE(diagnostic.message.find("depctr_va_vcc(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx1250ResolvedSwappcLiteral64HelperWaitAppliesBeforeContinuation) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;

  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));                                              // 0x00.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna5).value()); // 0x0c.
  program.push_back(0xA988FE08u); // 0x10: s_add_nc_u64 s[8:9], s[8:9], literal64.
  program.push_back(24);          // getpc next 0x10 + 24 -> helper 0x28.
  program.push_back(0);
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna5).value()); // 0x1c.
  append_inst(program, v_mov_b32(1, 0));                                                 // 0x20.
  append_inst(program, s_endpgm());                                                      // 0x24.
  append_inst(program, sopp(64, 0)); // 0x28 helper: s_wait_loadcnt 0.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna5, 0x48, 0,
                                        kReturnSreg)
                        .value()); // 0x2c return.

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  std::unique_ptr<Instruction> add_inst(decode_valid(*decoder, &program[4], 0x10));
  ASSERT_NE(add_inst, nullptr);
  EXPECT_EQ(add_inst->mnemonic(), "s_add_nc_u64");
  ASSERT_EQ(add_inst->num_dst_operands(), 1);
  ASSERT_EQ(add_inst->num_src_operands(), 2);
  EXPECT_EQ(add_inst->dst_operand(0)->to_register_ref(),
            (RegisterRef{RegClass::SGPR, kTargetSreg, 2}));
  EXPECT_EQ(add_inst->src_operand(0)->to_register_ref(),
            (RegisterRef{RegClass::SGPR, kTargetSreg, 2}));
  EXPECT_EQ(add_inst->src_operand(1)->literal64_value(), 24u);

  std::vector<std::unique_ptr<Instruction>> decoded;
  std::vector<const Instruction *> decoded_ptrs;
  for (uint64_t offset = 0; offset < program.size() * sizeof(uint32_t);) {
    std::unique_ptr<Instruction> inst(
        decode_valid(*decoder, &program[offset / sizeof(uint32_t)], offset));
    ASSERT_NE(inst, nullptr);
    offset += static_cast<uint64_t>(inst->size());
    decoded_ptrs.push_back(inst.get());
    decoded.push_back(std::move(inst));
  }
  const auto text = std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(program.data()),
                                             program.size() * sizeof(uint32_t));
  const auto fixups =
      discover_indirect_branch_edges(decoded_ptrs, text, rocjitsu::IsaFamily::Cdna5);
  ASSERT_EQ(fixups.size(), 1u);
  EXPECT_EQ(fixups[0].source_target_offset, 0x28u);
  EXPECT_TRUE(fixups[0].source_is_call);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  EXPECT_GE(report.instructions_analyzed, 8u);
}

TEST(WaitcheckTest, Gfx1250Wave32VopcDoesNotClobberAdjacentSwappcTarget) {
  constexpr uint16_t kTargetSreg = 4;
  constexpr uint16_t kReturnSreg = 30;

  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));                                              // 0x00.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna5).value()); // 0x0c.
  program.push_back(0xA984FE04u); // 0x10: s_add_nc_u64 s[4:5], s[4:5], literal64.
  program.push_back(32);          // getpc next 0x10 + 32 -> helper 0x30.
  program.push_back(0);
  program.push_back(0xD4410003u); // 0x1c: v_cmp_lt_i32_e64 s3, v20, v101.
  program.push_back(0x0202CB14u);
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna5).value()); // 0x24.
  append_inst(program, v_mov_b32(1, 0));                                                 // 0x28.
  append_inst(program, s_endpgm());                                                      // 0x2c.
  append_inst(program, sopp(72, 0)); // 0x30 helper: s_wait_loadcnt_dscnt 0.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna5, 0x48, 0,
                                        kReturnSreg)
                        .value()); // 0x34 return.

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  std::unique_ptr<Instruction> cmp_inst(decode_valid(*decoder, &program[7], 0x1c));
  ASSERT_NE(cmp_inst, nullptr);
  EXPECT_EQ(cmp_inst->mnemonic(), "v_cmp_lt_i32");
  ASSERT_EQ(cmp_inst->num_dst_operands(), 1);
  EXPECT_EQ(cmp_inst->dst_operand(0)->to_register_ref(), (RegisterRef{RegClass::SGPR, 3, 1}));

  std::vector<std::unique_ptr<Instruction>> decoded;
  std::vector<const Instruction *> decoded_ptrs;
  for (uint64_t offset = 0; offset < program.size() * sizeof(uint32_t);) {
    std::unique_ptr<Instruction> inst(
        decode_valid(*decoder, &program[offset / sizeof(uint32_t)], offset));
    ASSERT_NE(inst, nullptr);
    offset += static_cast<uint64_t>(inst->size());
    decoded_ptrs.push_back(inst.get());
    decoded.push_back(std::move(inst));
  }
  const auto text = std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(program.data()),
                                             program.size() * sizeof(uint32_t));
  const auto fixups = discover_indirect_branch_edges(
      decoded_ptrs, text, rocjitsu::IsaFamily::Cdna5, {}, ExternalEntryPolicy::InferPredecessorless,
      nullptr, {}, {}, ROCJITSU_CODE_TARGET_GFX1250, 32);
  ASSERT_EQ(fixups.size(), 1u);
  EXPECT_EQ(fixups[0].source_target_offset, 0x30u);
  EXPECT_TRUE(fixups[0].source_is_call);
  EXPECT_EQ(discover_indirect_branch_edges(decoded_ptrs, text, rocjitsu::IsaFamily::Cdna5, {},
                                           ExternalEntryPolicy::InferPredecessorless, nullptr, {},
                                           {}, ROCJITSU_CODE_TARGET_GFX1250, 64)
                .size(),
            1u);

  auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                   rocjitsu::IsaFamily::Cdna5, true, 128);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx1250RelativeDestinationWriteInvalidatesReturnLink) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  std::vector<uint32_t> program;
  program.push_back(build_s_call_b64(30, 1, arch).value()); // Helper at 0x08.
  program.push_back(build_s_endpgm(arch).value());
  program.push_back(0xbefd00ffu); // s_mov_b32 m0, 2 << 16.
  program.push_back(0x00020000u);
  program.push_back(build_sop1_encoding(arch, 0x44, 28, 8).value());
  program.push_back(build_s_setpc_b64(30, arch).value());

  auto decoder = Decoder::create(arch);
  std::unique_ptr<Instruction> relative_write(decode_valid(*decoder, &program[4], 0x10));
  ASSERT_NE(relative_write, nullptr);
  ASSERT_EQ(relative_write->mnemonic(), "s_movrelsd_2_b32");

  const auto image =
      waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, /*wave32=*/true);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete) << diagnostic_summary(report);
  EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos)
      << report.analysis_error;
}

TEST(WaitcheckTest, Gfx11And12NestedCallRestoresLinkFromProvenVgprLanes) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (unsigned clobber_spill : {0u, 1u, 2u}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << clobber_spill);
      std::vector<uint32_t> program;
      program.push_back(build_s_call_b64(30, 1, arch).value()); // Helper at 0x08.
      program.push_back(build_s_endpgm(arch).value());
      program.insert(program.end(), {0xd7610002u, 0x0201001eu,   // v_writelane v2,s30,0.
                                     0xd7610002u, 0x0201021fu}); // v_writelane v2,s31,1.
      const size_t inner_call = program.size();
      program.push_back(0);
      if (clobber_spill == 1) {
        append_inst(program, v_mov_b32(2, 0)); // Destroy both saved lanes.
      }
      if (clobber_spill == 2) {
        program.push_back(0xbefd0081u); // s_mov_b32 m0, 1.
        program.push_back(0x7e028480u); // v_movreld_b32 v1, 0 writes v2.
      }
      program.insert(program.end(), {0xd760001eu, 0x02010102u,   // v_readlane s30,v2,0.
                                     0xd760001fu, 0x02010302u}); // v_readlane s31,v2,1.
      program.push_back(build_s_setpc_b64(30, arch).value());
      const size_t leaf = program.size();
      program[inner_call] =
          build_s_call_b64(30, static_cast<int>(leaf - inner_call - 1), arch).value();
      program.push_back(build_s_setpc_b64(30, arch).value());

      const auto image = waitcheck_test::make_gfx_code_object(program, machine, /*wave32=*/true);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.complete, clobber_spill == 0) << diagnostic_summary(report);
      if (clobber_spill) {
        EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos)
            << report.analysis_error;
      }
    }
  }
}

TEST(WaitcheckTest, Gfx11And12ReturnLinkSpillsRequireAllocatedVgprs) {
  for (const auto [arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna3, EF_AMDGPU_MACH_AMDGCN_GFX1100},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150},
        std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    SCOPED_TRACE(machine);
    std::vector<uint32_t> program{
        build_s_call_b64(30, 1, arch).value(),
        build_s_endpgm(arch).value(),
        0xd761007cu,
        0x0201001eu, // v_writelane_b32 v124, s30, 0
        0xd761007cu,
        0x0201021fu, // v_writelane_b32 v124, s31, 1
        0xd760001eu,
        0x0201017cu, // v_readlane_b32 s30, v124, 0
        0xd760001fu,
        0x0201037cu, // v_readlane_b32 s31, v124, 1
        build_s_setpc_b64(30, arch).value(),
    };
    const auto check = [&](uint32_t vgprs, bool complete) {
      SCOPED_TRACE(vgprs);
      const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, vgprs);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.complete, complete) << report.analysis_error;
      if (!complete) {
        EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
      }
    };
    // With 32 VGPRs the writes are dropped and both reads use v0.
    check(32, false);
    check(128, true);
    if (arch == rocjitsu::IsaFamily::Cdna5) {
      program.insert(program.begin(), 0xbe805308u); // s_alloc_vgpr s8
      check(128, false);
    }
  }
}

TEST(WaitcheckTest, Gfx1250NestedCallRequiresMatchingPhysicalLinkLaneBank) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  for (uint32_t mode : {0x41u, 0x40u}) {
    SCOPED_TRACE(mode);
    std::vector<uint32_t> program;
    program.push_back(build_s_call_b64(30, 1, arch).value());
    program.push_back(build_s_endpgm(arch).value());
    append_inst(program, s_set_vgpr_msb(mode));
    program.insert(program.end(), {0xd7610002u, 0x0201001eu,   // v_writelane v2,s30,0.
                                   0xd7610002u, 0x0201021fu}); // v_writelane v2,s31,1.
    const size_t inner_call = program.size();
    program.push_back(0);
    program.insert(program.end(), {0xd760001eu, 0x02010102u,   // v_readlane s30,v2,0.
                                   0xd760001fu, 0x02010302u}); // v_readlane s31,v2,1.
    program.push_back(build_s_setpc_b64(30, arch).value());
    const size_t leaf = program.size();
    program[inner_call] =
        build_s_call_b64(30, static_cast<int>(leaf - inner_call - 1), arch).value();
    program.push_back(build_s_setpc_b64(30, arch).value());
    // A matching bank selects v258. Its allocation is independent of the mode.
    for (uint32_t vgprs : {256u, 272u}) {
      SCOPED_TRACE(vgprs);
      const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                             arch, true, vgprs);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      const bool complete = mode == 0x41 && vgprs > 258;
      EXPECT_EQ(report.complete, complete) << diagnostic_summary(report);
      if (!complete) {
        EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
      }
    }
    const auto image =
        waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                             /*wave32=*/true, /*allocation_alias=*/true);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto aliased = analyze_waitcnts_for_kernel(object, arch, 0);
    EXPECT_FALSE(aliased.complete) << "The smaller alias cannot use v258.";
  }
}

} // namespace
