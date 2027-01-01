// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "waitcheck_test_helpers.h"

#include <cstddef>
#include <cstring>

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

TEST(WaitcheckTest, Gfx1250ScaledWmmaIgnoresExecButChecksTheResultAllocation) {
  // Full EXEC is required on hardware. Match the simulator's full-wave
  // tuple accesses even if a kernel violates that precondition.
  for (bool wide : {false, true}) {
    for (bool crossing : {false, true}) {
      const uint8_t dst = crossing ? 252 : 64;
      for (bool write : {false, true}) {
        const uint16_t pending = write ? dst : 16;
        SCOPED_TRACE(wide);
        SCOPED_TRACE(crossing);
        SCOPED_TRACE(write);
        std::vector<uint32_t> program;
        append_inst(program, ds_load_b32(pending, 40));
        append_inst(program, s_mov_b32(126, 128)); // EXEC_LO = 0
        append_inst(program, cdna5::build_vop3p(0x35, {.src0 = 128, .src1 = 128, .src2 = 256}));
        append_inst(program,
                    cdna5::build_vop3p(wide ? cdna5::kVWmmaF3232x16x128F4Vop3p
                                            : cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                                       {.vdst = dst, .src0 = 272, .src1 = 288, .src2 = 128}));
        program.push_back(0xbfb00000u); // s_endpgm
        const auto report = analyze_gfx12_with_vgpr_allocation(
            program, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true, 256);
        ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), crossing ? 0u : 1u) << diagnostic_summary(report);
        if (!crossing) {
          EXPECT_EQ(report.diagnostics[0].reg.index, pending);
          EXPECT_EQ(report.diagnostics[0].access,
                    write ? WaitcheckAccessKind::Def : WaitcheckAccessKind::Use);
          EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
        }
      }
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

TEST(WaitcheckTest, Gfx1250FlatReplayUsesIndependentVmemAndLdsCredits) {
  for (bool store : {false, true}) {
    std::vector<uint32_t> prefix;
    // The dedicated request adds a VMEM credit. The opposite FLAT
    // family adds an LDS credit but uses a different VMEM counter.
    constexpr auto off = amdgpu::kModernNullSelector;
    const auto load = [&](uint8_t address) {
      append_inst(prefix, cdna5::build_vflat(cdna5::kFlatLoadB32Vflat,
                                             {.saddr = off, .vdst = 10, .vaddr = address}));
    };
    const auto write = [&](uint8_t address) {
      append_inst(prefix, cdna5::build_vflat(cdna5::kFlatStoreB32Vflat,
                                             {.saddr = off, .vsrc = 3, .vaddr = address}));
    };
    if (store) {
      write(4);
      append_inst(prefix, global_store_b32(3, 6, off));
      load(8);
    } else {
      load(4);
      append_inst(prefix, global_load_b32(12, 6, off));
      write(8);
    }
    for (unsigned vm : {1u, 2u}) {
      for (unsigned ds : {1u, 2u}) {
        for (unsigned form : {0u, 1u, 2u}) {
          SCOPED_TRACE(testing::Message()
                       << store << " vm=" << vm << " ds=" << ds << " form=" << form);
          auto program = prefix;
          const auto vwait = sopp(store ? 73 : 72, (vm << 8) | ds);
          if (form == 0) {
            append_inst(program, vwait);
          } else {
            const auto primary = sopp(store ? 65 : 64, vm);
            const auto local = sopp(70, ds);
            append_inst(program, form == 1 ? primary : local);
            append_inst(program, form == 1 ? local : primary);
          }
          append_inst(program, v_mov_b32(4, 0));
          const auto report = analyze_gfx1250_normal(program);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          const bool warned = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
            return diag.counter == WaitCounterKind::X && diag.reg.index == 4;
          });
          EXPECT_EQ(warned, vm > 1 || ds > 1) << diagnostic_summary(report);
        }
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
  for (const auto &[opcode, count] : {std::pair{64u, 0u}, std::pair{65u, 0u}, std::pair{65u, 1u}}) {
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

TEST(WaitcheckTest, Gfx1250ClusterLoadsShareGlobalLoadOrderingAcrossAJoin) {
  for (const auto opcode : {cdna5::kClusterLoadB32Vglobal, cdna5::kClusterLoadB64Vglobal,
                            cdna5::kClusterLoadB128Vglobal}) {
    SCOPED_TRACE(opcode);
    std::vector<uint32_t> program;
    append_inst(program,
                cdna5::build_vglobal(
                    opcode, {.saddr = amdgpu::kModernNullSelector, .vdst = 0, .vaddr = 8}));
    append_inst(program, global_load_b32(4));
    const auto branch = program.size();
    program.push_back(0xbfa10001u); // s_cbranch_scc0 skips the wait.
    append_inst(program, waitcheck_test::s_wait_loadcnt(1));
    append_inst(program, v_mov_b32(5, 0));
    append_inst(program, s_endpgm());
    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
    EXPECT_EQ(report.diagnostics[0].required_count, 1u);
    program[branch] = 0xbfa10000u; // Both paths wait.
    const auto guarded = analyze_gfx1250_normal(program);
    EXPECT_TRUE(guarded.passed()) << diagnostic_summary(guarded);
  }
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
  for (const auto &[result, flat] :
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

TEST(WaitcheckTest, Gfx1250PcRelativePrefetchProtectsOnlyTheOffset) {
  for (const auto op : {cdna5::kSPrefetchInstPcRel, cdna5::kSPrefetchDataPcRel}) {
    SCOPED_TRACE(op);
    for (bool enabled : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(enabled);
        SCOPED_TRACE(waited);
        std::vector<uint32_t> program;
        append_inst(program, s_setreg_imm32_b32(hwreg(1, 24, 1), unsigned(enabled)));
        append_inst(program, cdna5::build_smem(op, {.soffset = 4}));
        if (waited) {
          append_inst(program, s_wait_xcnt(0));
        }
        append_inst(program, s_mov_b32(4, 128));
        append_inst(program, s_mov_b32(0, 128)); // PC-relative forms have no base SGPR.
        const auto report = analyze_gfx1250_normal(program);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(report.memory_events_tracked, enabled ? 1u : 0u);
        EXPECT_EQ(report.diagnostics.size(), enabled && !waited ? 1u : 0u)
            << diagnostic_summary(report);
        if (!report.diagnostics.empty()) {
          const auto &diag = report.diagnostics.front();
          EXPECT_EQ(diag.counter, WaitCounterKind::X);
          EXPECT_EQ(diag.access, WaitcheckAccessKind::Def);
          EXPECT_EQ(diag.reg, (RegisterRef{RegClass::SGPR, 4, 1}));
          EXPECT_EQ(diag.required_count, 0u);
        }
      }
    }
  }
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

TEST(WaitcheckTest, Cdna5AsyncLdsUsesUniformByteRanges) {
  // Both LDS bases are zero. The store offset is the only difference
  // between the disjoint and overlapping programs.
  const std::vector<uint32_t> program{
      0x7e000280u, 0x7e020280u, 0x7e0402aau, // v0 = 0, v1 = 0, v2 = 42
      0xbefd0083u,                           // s_mov_b32 m0, 3
      0xee1ac000u, 0x00010000u, 0x00000001u, // cluster_load_async_to_lds_b32 ... scale_offset
      0xd8340000u, 0x00000200u,              // ds_store_b32 v0, v2
      0xbfca0000u, 0xbfb00000u};             // s_wait_asynccnt 0, s_endpgm
  auto check = [](const auto &words, bool conflict, std::string_view modifier = {}) {
    for (auto mach : {EF_AMDGPU_MACH_AMDGCN_GFX1250, EF_AMDGPU_MACH_AMDGCN_GFX1251}) {
      auto image = waitcheck_test::make_gfx_code_object(words, mach, true, false);
      AmdGpuCodeObject object(image.data(), image.size());
      auto report = analyze_waitcnts_for_kernel(object, IsaFamily::Cdna5, 0);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), conflict ? 1u : 0u) << diagnostic_summary(report);
      if (conflict) {
        const auto &diag = report.diagnostics.front();
        EXPECT_EQ(diag.counter, WaitCounterKind::Async);
        EXPECT_EQ(diag.access, WaitcheckAccessKind::MemoryOrder);
        EXPECT_EQ(diag.required_count, 0u);
        EXPECT_NE(diag.instruction.find(modifier), std::string::npos);
        EXPECT_NE(diag.producer_instruction.find("scale_offset"), std::string::npos);
      }
    }
  };
  check(program, true);
  auto words = program;
  words[7] |= 128;
  check(words, false);
  words[6] |= 128u << 8; // IOFFSET applies to LDS, too.
  check(words, true, "offset:128");
  words = program;
  words[4] += 2u << 14; // cluster_load_async_to_lds_b128
  words[7] |= 12;
  check(words, true, "offset:12");
  words[7] += 4;
  check(words, false);

  words = program;
  // Aligned DS accesses round a misaligned address down. A wide store
  // can therefore overlap the async write even at an offset of four.
  for (auto opcode : {cdna5::kDsStoreB64Vds, cdna5::kDsStoreB96Vds, cdna5::kDsStoreB128Vds}) {
    const auto store = cdna5::build_vds(opcode, {.addr = 0, .data0 = 2});
    words[8] = store[1];
    words[7] = store[0] | 4;
    check(words, true, "offset:4");
    words[7] = store[0] | 8;
    check(words, opcode != cdna5::kDsStoreB64Vds);
    words[7] = store[0] | 16;
    check(words, false);
  }

  words = program;
  words[6] |= 256u << 8;
  words[7] |= 256; // Check the high byte of the DS offset.
  check(words, true, "offset:256");
  words = program;
  words[0] = 0x7e0002c4u; // v0 = -4
  words[6] |= 4u << 8;    // The 32-bit LDS address wraps to zero.
  words[8] |= 1;          // Use v1 = 0 for the store.
  check(words, true);

  // Newly active lanes may have missed the constant move.
  words = program;
  words[7] |= 128;
  words.insert(words.begin() + 4, 0xbefe00c1u); // s_mov_b32 exec_lo, -1
  words.insert(words.begin(), 0xbefe0081u);     // s_mov_b32 exec_lo, 1
  check(words, true, "offset:128");

  // With a varying v0, one lane's store can alias another lane's transfer.
  words = program;
  words[0] = 0xbf800000u; // s_nop 0
  words[7] |= 128;
  check(words, true, "offset:128");
}

auto async_lds_transfer(uint16_t op, uint8_t lds, uint8_t global) {
  cdna5::VglobalBuilderFields fields{.saddr = amdgpu::kModernNullSelector, .vaddr = global};
  if (op == cdna5::kGlobalStoreAsyncFromLdsB32Vglobal ||
      op == cdna5::kGlobalStoreAsyncFromLdsB64Vglobal) {
    fields.vsrc = lds;
  } else {
    fields.vdst = lds;
  }
  return cdna5::build_vglobal(op, fields);
}

auto analyze_async_lds(const std::vector<uint32_t> &words, uint32_t lds_bytes,
                       bool alias_without_lds = false) {
  auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1250, true,
                                                    alias_without_lds);
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr rodata{};
  std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
  std::memcpy(image.data() + rodata.sh_offset +
                  offsetof(amdhsa::kernel_descriptor_t, group_segment_fixed_size),
              &lds_bytes, sizeof(lds_bytes));
  const AmdGpuCodeObject object(image.data(), image.size());
  return analyze_waitcnts_for_kernel(object, IsaFamily::Cdna5, 0);
}

TEST(WaitcheckTest, Cdna5ReportsOverlappingAsyncLdsTransfers) {
  constexpr auto load = cdna5::kGlobalLoadAsyncToLdsB32Vglobal;
  constexpr auto wide_load = cdna5::kGlobalLoadAsyncToLdsB64Vglobal;
  constexpr auto store = cdna5::kGlobalStoreAsyncFromLdsB32Vglobal;
  struct Case {
    uint16_t first;
    uint16_t second;
    uint32_t second_address;
    bool wait;
    bool conflict;
    uint32_t lds_bytes = 16;
    bool alias_without_lds = false;
  };
  constexpr Case cases[] = {
      {load, store, 0, false, true},
      {wide_load, store, 4, false, true},
      {load, load, 0, false, true},
      {store, load, 0, false, true},
      {store, store, 0, false, false},
      {wide_load, store, 8, false, false},
      {load, store, 0, true, false},
      {load, store, 0, false, false, 0},
      {wide_load, store, 4, false, true, 8},
      {wide_load, store, 4, false, false, 7},
      {load, store, 0, false, false, 16, true},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(testing::Message()
                 << test.first << ", " << test.second << ", " << test.second_address << ", "
                 << test.wait << ", " << test.lds_bytes << ", " << test.alias_without_lds);
    std::vector<uint32_t> words{0x7e060280u, 0x7e080280u + test.second_address}; // v3, v4
    append_inst(words, async_lds_transfer(test.first, 3, 8));
    if (test.wait) {
      append_inst(words, sopp(74, 0)); // s_wait_asynccnt 0
    }
    append_inst(words, async_lds_transfer(test.second, 4, 10));
    append_inst(words, sopp(74, 0));
    append_inst(words, s_endpgm());

    const auto report = analyze_async_lds(words, test.lds_bytes, test.alias_without_lds);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), test.conflict ? 1u : 0u) << diagnostic_summary(report);
    if (test.conflict) {
      EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Async);
      EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::MemoryOrder);
      EXPECT_EQ(report.diagnostics.front().required_count, 0u);
    }
  }
}

TEST(WaitcheckTest, Cdna5AsyncLdsKeepsConstantAcrossUnrelatedWrites) {
  for (bool clobber : {false, true}) {
    SCOPED_TRACE(clobber);
    std::vector<uint32_t> words{0x7e060280u, 0x7e080280u}; // v3 = v4 = 0
    append_inst(words, async_lds_transfer(cdna5::kGlobalLoadAsyncToLdsB32Vglobal, 3, 8));
    words.push_back(build_s_add_u32(12, 12, 129, IsaFamily::Cdna5).value());
    if (clobber) {
      words.push_back(0x7e08020cu); // v_mov_b32_e32 v4, s12
    }
    append_inst(words, async_lds_transfer(cdna5::kGlobalStoreAsyncFromLdsB32Vglobal, 4, 10));
    append_inst(words, s_wait_asynccnt(0));
    append_inst(words, s_endpgm());
    const auto report = analyze_async_lds(words, 2048);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), clobber ? 0u : 1u) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Cdna5AsyncStoreReadsTheInBoundsPrefixOfLds) {
  for (bool store_first : {false, true}) {
    SCOPED_TRACE(store_first);
    std::vector<uint32_t> words{0x7e0602ffu, 2044, 0x7e0802ffu, 2044}; // v3 = v4 = 2044
    const auto load = async_lds_transfer(cdna5::kGlobalLoadAsyncToLdsB32Vglobal, 3, 8);
    const auto store = async_lds_transfer(cdna5::kGlobalStoreAsyncFromLdsB64Vglobal, 4, 10);
    append_inst(words, store_first ? store : load);
    append_inst(words, store_first ? load : store);
    append_inst(words, s_wait_asynccnt(0));
    append_inst(words, s_endpgm());
    for (uint32_t bytes : {2044u, 2047u, 2048u, 4096u}) {
      SCOPED_TRACE(bytes);
      const auto report = analyze_async_lds(words, bytes);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), bytes >= 2048 ? 1u : 0u) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Cdna5EmptyAsyncTransferCountsWithoutTouchingLds) {
  for (uint32_t first : {0u, 1u}) {
    for (uint32_t second : {0u, 1u}) {
      SCOPED_TRACE(testing::Message() << first << '/' << second);
      std::vector<uint32_t> words{0xbefe0080u | first, 0x7e060280u}; // exec_lo, v3
      append_inst(words, async_lds_transfer(cdna5::kGlobalLoadAsyncToLdsB32Vglobal, 3, 8));
      if (first != second) {
        append_inst(words, s_wait_xcnt(0)); // Release EXEC but leave the LDS transfer pending.
        words.push_back(0xbefe0080u | second);
      }
      words.push_back(0x7e080280u); // v4 = 0
      append_inst(words, async_lds_transfer(cdna5::kGlobalStoreAsyncFromLdsB32Vglobal, 4, 10));
      append_inst(words, s_wait_asynccnt(0));
      append_inst(words, s_endpgm());
      const auto report = analyze_async_lds(words, 16);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), first && second ? 1u : 0u) << diagnostic_summary(report);
      EXPECT_GE(report.memory_events_tracked, 2u);
    }
  }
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

TEST(WaitcheckTest, Gfx1250SavedMaskCanGuardTensorDrainBeforeBarrier) {
  enum class Variant {
    Intact,
    MaskWrite,
    SavedWrite,
    WeakWait,
    LateWrite,
    DrainedWrite,
    NarrowAgain
  };
  for (auto variant : {Variant::Intact, Variant::MaskWrite, Variant::SavedWrite, Variant::WeakWait,
                       Variant::LateWrite, Variant::DrainedWrite, Variant::NarrowAgain}) {
    SCOPED_TRACE(static_cast<int>(variant));
    std::vector<uint32_t> code = {
        0x8b1e7e14u, // s_and_b32 s30, s20, exec_lo
        0xbfa1000au, // s_cbranch_scc0 end
    };
    if (variant == Variant::LateWrite || variant == Variant::DrainedWrite) {
      // A scalar load can change s20 between tests even after an overwrite.
      code.insert(code.begin(),
                  {
                      0xf4000500u,
                      0xf8000000u, // s_load_b32 s20, s[0:1], 0
                      variant == Variant::DrainedWrite ? 0xbfc70000u : 0xbfc70001u, // s_wait_kmcnt
                      0xbe940016u, // s_mov_b32 s20, s22
                  });
    }
    append_tensor_load_to_lds(code);
    code.push_back(0xbe982015u); // s_and_saveexec_b32 s24, s21
    if (variant == Variant::MaskWrite) {
      code.push_back(0xbe940016u); // s_mov_b32 s20, s22
    } else if (variant == Variant::SavedWrite) {
      code.push_back(0xbe980016u); // s_mov_b32 s24, s22
    } else {
      append_inst(code, sopp(0, 0)); // s_nop 0
    }
    if (variant == Variant::NarrowAgain) {
      code.push_back(0x8b7e197eu); // s_and_b32 exec_lo, exec_lo, s25
    } else {
      code.push_back(0x8c7e187eu); // s_or_b32 exec_lo, exec_lo, s24
    }
    code.push_back(0x8b6a147eu); // s_and_b32 vcc_lo, exec_lo, s20
    code.push_back(0xbfa30001u); // s_cbranch_vccz barrier
    append_inst(code, s_wait_tensorcnt(variant == Variant::WeakWait ? 1 : 0));
    append_inst(code, sopp(20, 0xffff)); // s_barrier_wait
    append_inst(code, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 32);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool warned = std::ranges::any_of(report.diagnostics, [](const auto &diagnostic) {
      return diagnostic.counter == WaitCounterKind::Tensor;
    });
    EXPECT_EQ(warned, variant != Variant::Intact && variant != Variant::DrainedWrite)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx1250GuardedTensorDrainCanBeProducerSpecific) {
  for (bool other_store : {false, true}) {
    SCOPED_TRACE(other_store);
    std::vector<uint32_t> code = {
        0x8b1e7e14u, // s_and_b32 s30, s20, exec_lo
        0xbfa10000u, // s_cbranch_scc0 other
    };
    append_tensor_load_to_lds(code);
    code.push_back(0x8b6a147eu); // s_and_b32 vcc_lo, exec_lo, s20
    code.push_back(0xbfa30001u); // s_cbranch_vccz read
    append_inst(code, s_wait_tensorcnt(0));
    const auto read = code.size();
    append_inst(code, ds_load_b32(4, 12));
    append_inst(code, s_endpgm());
    code[1] |= static_cast<uint32_t>(code.size() - 2);
    append_inst(code, s_mov_b32(12, 128)); // Descriptor bit 18 clear.
    const auto other = code.size();
    if (other_store) {
      append_tensor_store_from_lds(code); // Two LDS reads can overlap.
    } else {
      append_tensor_load_to_lds(code);
    }
    code.push_back(0xbfa00000u | static_cast<uint16_t>(read - code.size() - 1)); // s_branch read
    const auto report = analyze_gfx12_with_vgpr_allocation(code, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 32);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    bool warned = false;
    for (const auto &d : report.diagnostics) {
      if (d.counter == WaitCounterKind::Tensor && d.section_offset == read * sizeof(uint32_t)) {
        EXPECT_EQ(d.producer_section_offset, other * sizeof(uint32_t));
        warned = true;
      }
    }
    EXPECT_EQ(warned, !other_store) << diagnostic_summary(report);
  }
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
  for (const auto &[next_dst, next_src] : {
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
  for (const auto &[preceding, destination, safe, source] : cases) {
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
  for (const auto &[machine, expected] : {std::pair{EF_AMDGPU_MACH_AMDGCN_GFX1250, false},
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

TEST(WaitcheckTest, Gfx1250VopdCndmaskDoesNotRequireWaitAluVaVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1)); // VALU reads VCC, tracking it.
  append_inst(program, v_cmp_gt_u32_e32(5, 12));      // VALU writes VCC.
  append_v_dual_cndmask_b32_v2_v1_v2_dual_mov_b32_v1_0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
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

TEST(WaitcheckTest, Gfx1250SBufferLoadSbaseUsesPhysicalDescriptorRegister) {
  std::vector<uint32_t> program;
  append_s_buffer_load_b128_s8_s12_imm48(program);
  append_s_buffer_load_b64_s20_s12_imm64(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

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

// hipBLASLt stores a tile through a two-iteration loop. One SGPR supplies M0
// and a second counts iterations. V_MOVRELSD_2_B32 then reads src + M0[9:0]
// and writes dst + M0[25:16].
TEST(WaitcheckTest, Gfx1250RelativeMoveLoopUsesEachIterationOffset) {
  constexpr uint32_t index_zero = 0xbe8a0080u; // s_mov_b32 s10, 0
  constexpr uint32_t count_two = 0xbe8b0082u;  // s_mov_b32 s11, 2
  struct Case {
    const char *name;
    uint32_t producer;
    std::optional<WaitcheckAccessKind> expected;
    std::vector<uint32_t> setup = {index_zero, count_two};
    uint32_t step = 0x100;
    bool branch_before_move = false;
    uint32_t vgprs = 1024;
  };
  constexpr auto use = WaitcheckAccessKind::Use;
  constexpr auto def = WaitcheckAccessKind::Def;
  const std::vector<Case> cases{
      {"first source", 8, use},
      {"second source", 264, use},
      {"unread", 20, std::nullopt},
      {"third source after two iterations", 520, std::nullopt},
      {"destination", 11, def},
      {"unwritten destination", 12, std::nullopt},
      {"second destination", 12, def, {index_zero, count_two}, 0x10100},
      {"unknown index", 20, use, {0xbe8a0014u, count_two}},        // s_mov_b32 s10, s20
      {"unknown trip count", 520, use, {index_zero, 0xbe8b0015u}}, // s_mov_b32 s11, s21
      {"three iterations", 520, use, {index_zero, 0xbe8b0083u}},
      {"three iterations unread", 776, std::nullopt, {index_zero, 0xbe8b0083u}},
      // More iterations than the scalar enumeration visits a block.
      {"long loop", 520, use, {index_zero, 0xbe8b00ffu, 100}},
      // s_cmp_eq_u32 s20, 0; s_cbranch_scc1 +1; s_mov_b32 s10, 12
      {"other path", 276, use, {index_zero, count_two, 0xbf068014u, 0xbfa20001u, 0xbe8a008cu}},
      {"neither path",
       30,
       std::nullopt,
       {index_zero, count_two, 0xbf068014u, 0xbfa20001u, 0xbe8a008cu}},
      {"branch before move", 264, use, {index_zero, count_two}, 0x100, true},
      {"branch before unread move", 20, std::nullopt, {index_zero, count_two}, 0x100, true},
      // s_load_b32 s10, s[0:1], 0 can complete after the younger constant.
      {"pending scalar load", 20, use, {0xf4000280u, 0xf8000000u, index_zero, count_two}},
      {"drained scalar load",
       20,
       std::nullopt,
       {0xf4000280u, 0xf8000000u, 0xbfc70000u, index_zero, count_two}},
      // v264 is outside the allocation and reads v0 instead.
      {"source outside allocation", 0, use, {index_zero, count_two}, 0x100, false, 256},
      {"source inside allocation", 0, std::nullopt},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    std::vector<uint32_t> program;
    append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, test.producer / 256)));
    const auto load_offset = program.size() * sizeof(uint32_t);
    program.insert(program.end(), {0xee05007cu, test.producer % 256, 2u}); // global_load_b32
    append_inst(program, s_set_vgpr_msb(0));
    program.insert(program.end(), test.setup.begin(), test.setup.end());
    const auto loop = program.size();
    program.insert(program.end(), {0xbefd000au, 0x800aff0au, test.step}); // M0 = s10; s10 += step
    if (test.branch_before_move) {
      // s_cmp_eq_u32 s20, 0; s_cbranch_scc1 +1; s_nop 0
      program.insert(program.end(), {0xbf068014u, 0xbfa20001u, 0xbf800000u});
    }
    program.insert(program.end(), {
                                      0x7e169108u, // v_movrelsd_2_b32 v11, v8
                                      0x818b810bu, // s_sub_co_i32 s11, s11, 1
                                      0xbf06800bu, // s_cmp_eq_u32 s11, 0
                                  });
    const auto branch = static_cast<uint16_t>(loop - program.size() - 1);
    program.insert(program.end(), {0xbfa10000u | branch, 0xbfb00000u}); // s_cbranch_scc0 loop
    const auto report = analyze_gfx12_with_vgpr_allocation(
        program, EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, true, test.vgprs);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    std::vector<WaitcheckDiagnostic> loaded;
    std::ranges::copy_if(report.diagnostics, std::back_inserter(loaded),
                         [&](const WaitcheckDiagnostic &diag) {
                           return diag.producer_section_offset == load_offset;
                         });
    ASSERT_EQ(loaded.size(), test.expected ? 1u : 0u) << diagnostic_summary(report);
    if (test.expected) {
      EXPECT_EQ(loaded[0].reg,
                (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(test.producer), 1}));
      EXPECT_EQ(loaded[0].access, *test.expected);
      EXPECT_TRUE(loaded[0].instruction.starts_with("v_movrelsd_2_b32")) << loaded[0].instruction;
    }
  }
}

TEST(WaitcheckTest, Gfx1250RelativeMoveUsesAddedScalarOffset) {
  for (const auto &[producer, expected] : {std::pair{280u, true}, std::pair{20u, false}}) {
    SCOPED_TRACE(producer);
    std::vector<uint32_t> program;
    append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, producer / 256)));
    program.insert(program.end(), {0xee05007cu, producer % 256, 2u}); // global_load_b32
    append_inst(program, s_set_vgpr_msb(0));
    program.insert(program.end(), {
                                      0xbe8a0090u,             // s_mov_b32 s10, 16
                                      0x800aff0au, 0x00000100, // s_add_co_u32 s10, s10, 0x100
                                      0xbefd000au,             // s_mov_b32 m0, s10
                                      0x7e169108u,             // v_movrelsd_2_b32 v11, v8
                                      0xbfb00000u,             // s_endpgm
                                  });
    const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           rocjitsu::IsaFamily::Cdna5, true, 512);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), expected ? 1u : 0u) << diagnostic_summary(report);
    if (expected) {
      EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 280, 1}));
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
    }
  }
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
