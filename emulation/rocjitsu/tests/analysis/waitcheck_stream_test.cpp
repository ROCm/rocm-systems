// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/stream.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <ios>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {
using Program = std::vector<uint32_t>;

template <typename T> void append(Program &program, T inst) {
  auto words = std::bit_cast<std::array<uint32_t, sizeof(T) / 4>>(inst);
  program.insert(program.end(), words.begin(), words.end());
}

uint32_t v_mov(uint32_t dst, uint32_t src) { return 0x7e000300u | (dst << 17) | src; }

void load(Program &program, uint8_t dst = 0) {
  rdna4::VglobalMachineInst inst{};
  inst.encoding = 0xee;
  inst.op = 20;
  inst.vdst = dst;
  inst.vaddr = 8;
  append(program, inst); // global_load_b32 vdst, v8, s[0:1].
}

// ds_load_b32 (ds_read_b32 on CDNA3/4) v<dst>, v<addr>.
void ds_load(Program &program, rocjitsu::IsaFamily arch, uint8_t dst = 0, bool gds = false,
             uint8_t addr = 8) {
  const uint8_t gds_bit = gds ? 1 : 0;
  std::array<uint32_t, 2> words{};
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna3:
    words = cdna3::build_ds(cdna3::kDsReadB32Ds, {.gds = gds_bit, .addr = addr, .vdst = dst});
    break;
  case rocjitsu::IsaFamily::Cdna4:
    words = cdna4::build_ds(cdna4::kDsReadB32Ds, {.gds = gds_bit, .addr = addr, .vdst = dst});
    break;
  case rocjitsu::IsaFamily::Rdna3:
    words = rdna3::build_ds(rdna3::kDsLoadB32Ds, {.gds = gds_bit, .addr = addr, .vdst = dst});
    break;
  case rocjitsu::IsaFamily::Rdna3_5:
    words = rdna3_5::build_ds(rdna3_5::kDsLoadB32Ds, {.gds = gds_bit, .addr = addr, .vdst = dst});
    break;
  case rocjitsu::IsaFamily::Rdna4:
    EXPECT_FALSE(gds) << "GFX12 has no GDS";
    words = rdna4::build_vds(rdna4::kDsLoadB32Vds, {.addr = addr, .vdst = dst});
    break;
  case rocjitsu::IsaFamily::Cdna5:
    EXPECT_FALSE(gds) << "GFX12 has no GDS";
    words = cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = addr, .vdst = dst});
    break;
  default:
    ADD_FAILURE() << "no DS encoding for arch " << arch;
    return;
  }
  program.insert(program.end(), words.begin(), words.end());
}

// flat_load_dword (flat_load_b32 on RDNA4) v0, v[8:9].
void flat_load(Program &program, rocjitsu::IsaFamily arch) {
  if (arch == rocjitsu::IsaFamily::Cdna3) {
    append(program, cdna3::build_flat(cdna3::kFlatLoadDwordFlat, {.addr = 8, .saddr = 127}));
  } else if (arch == rocjitsu::IsaFamily::Rdna4) {
    append(program, rdna4::build_vflat(rdna4::kFlatLoadB32Vflat, {.saddr = 124, .vaddr = 8}));
  } else {
    ADD_FAILURE() << "no FLAT encoding for arch " << arch;
  }
}

void direct_load(Program &program, rocjitsu::IsaFamily arch, bool parameter, uint8_t dst = 2) {
  if (arch == rocjitsu::IsaFamily::Rdna3) {
    append(program,
           rdna3::build_ldsdir(parameter ? rdna3::kLdsParamLoadLdsdir : rdna3::kLdsDirectLoadLdsdir,
                               {.vdst = dst}));
  } else if (arch == rocjitsu::IsaFamily::Rdna3_5) {
    append(program, rdna3_5::build_ldsdir(parameter ? rdna3_5::kLdsParamLoadLdsdir
                                                    : rdna3_5::kLdsDirectLoadLdsdir,
                                          {.vdst = dst}));
  } else {
    append(program,
           rdna4::build_vdsdir(parameter ? rdna4::kDsParamLoadVdsdir : rdna4::kDsDirectLoadVdsdir,
                               {.vdst = dst}));
  }
}

WaitcheckStreamReport analyze(const Program &program,
                              rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna4,
                              bool expert_scheduling = false, uint32_t wave_size = 64) {
  util::StringDiagnostic error;
  auto result = analyze_waitcheck_stream(
      program, arch, {.wave_size = wave_size, .expert_scheduling = expert_scheduling},
      error.emitter());
  EXPECT_TRUE(result.succeeded()) << error.message();
  if (result.failed()) {
    return {{}, WaitcheckStreamStop{0, "", error.message()}, 0};
  }
  return std::move(result).value();
}

TEST(WaitcheckStream, ReportsProducerConsumerAndRequiredWait) {
  Program program;
  load(program);
  program.push_back(v_mov(1, 0));
  const auto report = analyze(program);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  const auto &diagnostic = report.diagnostics[0];
  EXPECT_EQ(diagnostic.producer_offset, 0u);
  EXPECT_EQ(diagnostic.consumer_offset, 12u);
  EXPECT_EQ(diagnostic.counter, amdgpu::WaitCounterKind::Load);
  EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(diagnostic.access, WaitcheckAccess::Read);
  EXPECT_EQ(diagnostic.required_count, 0u);
  EXPECT_EQ(diagnostic.required_wait, "s_wait_loadcnt 0");
  EXPECT_TRUE(diagnostic.producer.starts_with("global_load_b32"));
  EXPECT_TRUE(diagnostic.consumer.starts_with("v_mov_b32"));
  EXPECT_EQ(report.instructions_analyzed, 2u);
}

TEST(WaitcheckStream, Gfx1150ExportOnlyProtectsEnabledSources) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna3_5;
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    // Disabled channels often encode zero. Only enabling the first channel
    // adds a v0 dependency, both when EXP issues and while it is outstanding.
    const auto export_inst =
        rdna3_5::build_exp({.en = static_cast<uint8_t>(enabled ? 3 : 2), .vsrc1 = 5});
    Program before;
    ds_load(before, arch);
    append(before, export_inst);
    const auto issue = analyze(before, arch, false, 32);
    ASSERT_FALSE(issue.incomplete);
    EXPECT_EQ(issue.diagnostics.size(), enabled ? 1u : 0u);
    if (!issue.diagnostics.empty()) {
      EXPECT_EQ(issue.diagnostics[0].counter, amdgpu::WaitCounterKind::Ds);
      EXPECT_EQ(issue.diagnostics[0].access, WaitcheckAccess::Read);
    }
    Program after;
    append(after, export_inst);
    after.push_back(v_mov(0, 7));
    const auto pending = analyze(after, arch, false, 32);
    ASSERT_FALSE(pending.incomplete);
    EXPECT_EQ(pending.diagnostics.size(), enabled ? 1u : 0u);
    if (!pending.diagnostics.empty()) {
      EXPECT_EQ(pending.diagnostics[0].counter, amdgpu::WaitCounterKind::Exp);
      EXPECT_EQ(pending.diagnostics[0].access, WaitcheckAccess::Write);
    }
  }
}

TEST(WaitcheckStream, Cdna5SendmsgReturnToM0RequiresACompletionWait) {
  Program program;
  append(program, cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1, {.ssrc0 = 128, .sdst = 125}));
  append(program, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 125, .sdst = 2}));
  const auto report = analyze(program, rocjitsu::IsaFamily::Cdna5);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::M0);
}

TEST(WaitcheckStream, ShaderExportsReadTheRowAtIssueAndRetainExecAndDataUntilCompletion) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool row : {false, true}) {
      SCOPED_TRACE(testing::Message() << static_cast<unsigned>(arch) << " row=" << row);
      const auto exp = arch == rocjitsu::IsaFamily::Rdna4
                           ? rdna4::build_vexport({.en = 1, .tgt = 12, .row_en = row, .vsrc0 = 9})
                           : rdna3::build_exp({.en = 1, .tgt = 12, .row_en = row, .vsrc0 = 9});
      // S_SENDMSG_RTN_B32 M0, MSG_RTN_GET_DOORBELL has an asynchronous destination.
      Program before{rdna3::build_sop1(rdna3::kSSendmsgRtnB32Sop1, {.ssrc0 = 128, .sdst = 125})[0]};
      append(before, exp);
      const auto issue = analyze(before, arch);
      ASSERT_FALSE(issue.incomplete);
      ASSERT_EQ(issue.diagnostics.size(), unsigned(row));
      if (row) {
        EXPECT_EQ(issue.diagnostics[0].reg.cls, RegClass::M0);
        EXPECT_EQ(issue.diagnostics[0].access, WaitcheckAccess::Read);
      }

      for (const uint8_t reg : {125, 126, 127}) {
        Program after;
        append(after, exp);
        // S_MOV_B32 M0/EXEC_LO/EXEC_HI, 1.
        append(after, rdna3::build_sop1(rdna3::kSMovB32Sop1, {.ssrc0 = 129, .sdst = reg}));
        after.push_back(v_mov(9, 0));
        const auto pending = analyze(after, arch);
        ASSERT_FALSE(pending.incomplete);
        ASSERT_EQ(pending.diagnostics.size(), reg == 125 ? 1u : 2u);
        if (reg != 125) {
          EXPECT_EQ(pending.diagnostics.front().reg.cls, RegClass::EXEC);
          EXPECT_EQ(pending.diagnostics.front().access, WaitcheckAccess::Write);
        }
        EXPECT_EQ(pending.diagnostics.back().reg, (RegisterRef{RegClass::VGPR, 9, 1}));
        EXPECT_EQ(pending.diagnostics.back().counter, amdgpu::WaitCounterKind::Exp);
      }
    }
  }
}

TEST(WaitcheckStream, TypedPartialExpcntWaitsReleaseOnlyOlderRequestsOfTheSameType) {
  constexpr int lds_direct = -1;
  struct Case {
    std::vector<int> targets;
    std::vector<unsigned> younger_in_fifo;
    std::vector<unsigned> gfx12_younger = {};
  };
  const Case cases[]{
      {{12, 16}, {1, 0}}, // POS0 and POS4
      {{0, 7}, {1, 0}},   // MRT0 and MRT7
      {{21, 22}, {1, 0}}, // dual-source MRT0/MRT1
      {{0, 21, 22}, {2, 1, 0}, {0, 1, 0}},
      {{21, 22, 2}, {2, 1, 0}, {1, 0, 0}},
      {{8, 2, 4}, {0, 1, 0}, {2, 1, 0}},
      {{8, 20}, {0, 0}},        // Z and primitive
      {{0, 8}, {0, 0}, {1, 0}}, // color and Z
      {{12, 0, 16}, {1, 0, 0}}, // a younger position guarantees progress across a color export
      {{12, lds_direct, 16}, {1, 0, 0}},
  };
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    for (const auto &test : cases) {
      const auto &younger = arch == rocjitsu::IsaFamily::Rdna4 && !test.gfx12_younger.empty()
                                ? test.gfx12_younger
                                : test.younger_in_fifo;
      for (int threshold : {-1, 0, 1, 2}) {
        SCOPED_TRACE(testing::Message() << "first=" << test.targets.front() << " last="
                                        << test.targets.back() << " threshold=" << threshold);
        Program program;
        for (size_t i = 0; i < test.targets.size(); ++i) {
          const auto reg = static_cast<uint8_t>(10 + i);
          if (test.targets[i] == lds_direct) {
            direct_load(program, arch, false, reg);
          } else if (arch == rocjitsu::IsaFamily::Rdna4) {
            append(program, rdna4::build_vexport({.en = 1,
                                                  .tgt = static_cast<uint8_t>(test.targets[i]),
                                                  .done = test.targets[i] == 20,
                                                  .vsrc0 = reg}));
          } else {
            append(program, rdna3_5::build_exp({.en = 1,
                                                .tgt = static_cast<uint8_t>(test.targets[i]),
                                                .done = test.targets[i] == 20,
                                                .vsrc0 = reg}));
          }
        }
        if (threshold >= 0) {
          if (arch == rocjitsu::IsaFamily::Rdna4) {
            append(program, rdna4::build_sopp(rdna4::kSWaitExpcntSopp,
                                              {.simm16 = static_cast<uint16_t>(threshold)}));
          } else {
            append(program,
                   rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp,
                                       {.simm16 = static_cast<uint16_t>(0xfff0 | threshold)}));
          }
        }
        for (size_t i = 0; i < test.targets.size(); ++i) {
          program.push_back(v_mov(10 + i, 30));
        }
        const auto report = analyze(program, arch, false, 32);
        ASSERT_FALSE(report.incomplete);
        size_t diagnostic = 0;
        for (size_t i = 0; i < test.targets.size(); ++i) {
          if (threshold >= 0 && younger[i] >= static_cast<unsigned>(threshold)) {
            continue;
          }
          ASSERT_LT(diagnostic, report.diagnostics.size()) << "source " << i;
          const auto &hazard = report.diagnostics[diagnostic++];
          EXPECT_EQ(hazard.counter, amdgpu::WaitCounterKind::Exp);
          EXPECT_EQ(hazard.reg, (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(10 + i), 1}));
          EXPECT_EQ(hazard.required_count, younger[i]);
        }
        EXPECT_EQ(diagnostic, report.diagnostics.size());
      }
    }
  }
}

TEST(WaitcheckStream, Gfx1251PackedArithmeticPreservesSubsequentMemoryChecks) {
  for (bool waited : {false, true}) {
    SCOPED_TRACE(waited);
    // v_pk_fma_f64 v[4:7], v[8:11], v[12:15], v[16:19].
    Program program{0xcc3b4004u, 0x1c421908u};
    load(program);
    if (waited) {
      program.push_back(0xbfc00000u); // s_wait_loadcnt 0.
    }
    program.push_back(v_mov(1, 0));

    // Architecture-only CDNA5 lookup selects gfx1250, which rejects the FMA.
    EXPECT_TRUE(analyze_waitcheck_stream(program, rocjitsu::IsaFamily::Cdna5, {}).failed());
    EXPECT_TRUE(analyze_waitcheck_stream(program, default_isa_target_registry(),
                                         ROCJITSU_CODE_TARGET_GFX1250, {})
                    .failed());

    util::StringDiagnostic error;
    auto result = analyze_waitcheck_stream(program, default_isa_target_registry(),
                                           ROCJITSU_CODE_TARGET_GFX1251, {}, error.emitter());
    ASSERT_TRUE(result.succeeded()) << error.message();
    const auto &report = result.value();
    ASSERT_FALSE(report.incomplete);
    EXPECT_EQ(report.instructions_analyzed, waited ? 4u : 3u);
    ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u);
    if (!waited) {
      const auto &diagnostic = report.diagnostics[0];
      EXPECT_EQ(diagnostic.producer_offset, 8u);
      EXPECT_EQ(diagnostic.consumer_offset, 20u);
      EXPECT_EQ(diagnostic.counter, amdgpu::WaitCounterKind::Load);
      EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 0, 1}));
      EXPECT_EQ(diagnostic.access, WaitcheckAccess::Read);
      EXPECT_EQ(diagnostic.required_wait, "s_wait_loadcnt 0");
    }
  }
}

TEST(WaitcheckStream, ConcreteTargetsUseTheirArchitectureOptions) {
  for (auto target : {ROCJITSU_CODE_TARGET_GFX942, ROCJITSU_CODE_TARGET_GFX950,
                      ROCJITSU_CODE_TARGET_GFX1250, ROCJITSU_CODE_TARGET_GFX1251}) {
    SCOPED_TRACE(target);
    const bool cdna5 =
        target == ROCJITSU_CODE_TARGET_GFX1250 || target == ROCJITSU_CODE_TARGET_GFX1251;
    EXPECT_TRUE(
        analyze_waitcheck_stream({}, default_isa_target_registry(), target, {}).succeeded());
    EXPECT_EQ(analyze_waitcheck_stream({}, default_isa_target_registry(), target, {.wave_size = 32})
                  .succeeded(),
              cdna5);
    EXPECT_EQ(analyze_waitcheck_stream({}, default_isa_target_registry(), target,
                                       {.expert_scheduling = true})
                  .succeeded(),
              cdna5);
  }
}

TEST(WaitcheckStream, ConcreteCdna5TargetSelectsMatrixCompletionWindow) {
  Program program{0xbefe0081u, 0xcc600000u, 0x1c02e528u};
  // Set EXEC_LO nonzero so the six independent VALUs are known to issue.
  // The dense f16 WMMA reads v42.
  for (unsigned i = 0; i < 6; ++i) {
    program.push_back(v_mov(12, 11));
  }
  append(program, cdna5::build_sopp(cdna5::kSWaitAluSopp, {.simm16 = 0x1f9f}));
  append(program, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                       {.saddr = 124, .vdst = 42, .vaddr = 8}));

  const auto has_matrix_hazard = [&](rj_code_target_id_t target) {
    util::StringDiagnostic error;
    auto result =
        analyze_waitcheck_stream(program, default_isa_target_registry(), target,
                                 {.wave_size = 32, .expert_scheduling = true}, error.emitter());
    EXPECT_TRUE(result.succeeded()) << error.message();
    if (result.failed()) {
      return false;
    }
    EXPECT_FALSE(result.value().incomplete);
    return std::ranges::any_of(result.value().diagnostics, [](const auto &row) {
      return row.counter == amdgpu::WaitCounterKind::VaVdst && row.reg.index == 42;
    });
  };
  EXPECT_FALSE(has_matrix_hazard(ROCJITSU_CODE_TARGET_GFX1250));
  EXPECT_TRUE(has_matrix_hazard(ROCJITSU_CODE_TARGET_GFX1251));
  const auto targetless = analyze(program, rocjitsu::IsaFamily::Cdna5, true, 32);
  EXPECT_FALSE(targetless.incomplete);
  EXPECT_TRUE(std::ranges::any_of(targetless.diagnostics, [](const auto &row) {
    return row.counter == amdgpu::WaitCounterKind::VaVdst && row.reg.index == 42;
  }));
}

TEST(WaitcheckStream, LegacyTargetsTrackLdsAndValidateWaveSize) {
  for (auto target : {ROCJITSU_CODE_TARGET_GFX908, ROCJITSU_CODE_TARGET_GFX90A,
                      ROCJITSU_CODE_TARGET_GFX1010, ROCJITSU_CODE_TARGET_GFX1030}) {
    SCOPED_TRACE(target);
    const bool gfx9 =
        target == ROCJITSU_CODE_TARGET_GFX908 || target == ROCJITSU_CODE_TARGET_GFX90A;
    const auto &registry = default_isa_target_registry();
    const auto *model = registry.find(target);
    ASSERT_NE(model, nullptr);
    EXPECT_TRUE(analyze_waitcheck_stream({}, model->family, {.wave_size = 64}).succeeded());
    EXPECT_EQ(analyze_waitcheck_stream({}, registry, target, {.wave_size = 32}).succeeded(), !gfx9);
    for (bool wait : {false, true}) {
      Program words{gfx9 ? 0xd86c0000u : 0xd8d80000u, 1}; // ds_read_b32 v0, v1
      if (wait)
        words.push_back(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
      words.push_back(v_mov(1, 0));
      auto report = analyze_waitcheck_stream(words, registry, target, {});
      ASSERT_TRUE(report.succeeded());
      ASSERT_FALSE(report.value().incomplete);
      ASSERT_EQ(report.value().diagnostics.size(), wait ? 0u : 1u);
      if (!wait)
        EXPECT_EQ(report.value().diagnostics.front().counter, amdgpu::WaitCounterKind::Ds);
    }
  }
}

TEST(WaitcheckStream, UnknownAndUnsupportedConcreteTargetsFail) {
  for (auto target : {ROCJITSU_CODE_TARGET_INVALID, ROCJITSU_CODE_TARGET_RV64I}) {
    SCOPED_TRACE(target);
    util::StringDiagnostic error;
    EXPECT_TRUE(
        analyze_waitcheck_stream({}, default_isa_target_registry(), target, {}, error.emitter())
            .failed());
    EXPECT_FALSE(error.message().empty());
  }
  const std::array<IsaTargetDescriptor, 0> targets{};
  const IsaTargetRegistry empty_registry{targets};
  util::StringDiagnostic error;
  EXPECT_TRUE(analyze_waitcheck_stream({}, empty_registry, ROCJITSU_CODE_TARGET_GFX1251, {},
                                       error.emitter())
                  .failed());
  EXPECT_FALSE(error.message().empty());
}

TEST(WaitcheckStream, GlobalTransposeUsesTheWaveSizedReturnRegisters) {
  for (unsigned wave_size : {32u, 64u}) {
    for (unsigned width : {2u, 4u}) {
      const uint32_t op = width == 2 ? 0xee16007cu : 0xee15c07cu;
      for (unsigned reg : {28u, 29u, 30u}) {
        const auto report =
            analyze({op, 27u, 2u, v_mov(0, reg)}, rocjitsu::IsaFamily::Rdna4, false, wave_size);
        ASSERT_FALSE(report.incomplete);
        const unsigned result_words = wave_size == 64 ? width / 2 : width;
        EXPECT_EQ(report.diagnostics.size(), unsigned(reg < 27 + result_words));
      }
    }
  }
}

TEST(WaitcheckStream, LoadWaitAndSentinelHaveDifferentEffects) {
  for (uint32_t count : {0u, 1u, 63u}) {
    Program program;
    load(program);
    program.push_back(0xbfc00000u | count);
    program.push_back(v_mov(1, 0));
    const auto report = analyze(program);
    ASSERT_FALSE(report.incomplete);
    EXPECT_EQ(report.diagnostics.size(), count == 0 ? 0u : 1u);
  }
}

TEST(WaitcheckStream, PartialWaitRetiresOnlyOlderLoads) {
  Program program;
  load(program, 0);
  load(program, 2);
  program.insert(program.end(), {0xbfc00001u, v_mov(4, 0), v_mov(5, 2)});
  const auto report = analyze(program);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].producer_offset, 12u);
  EXPECT_EQ(report.diagnostics[0].consumer_offset, 32u);
  EXPECT_EQ(report.diagnostics[0].reg.index, 2u);
}

TEST(WaitcheckStream, GlobalInvalidateAdvancesTheOlderLoadOnGfx12) {
  for (unsigned threshold : {0u, 1u, 2u}) {
    SCOPED_TRACE(threshold);
    Program program;
    load(program);
    program.insert(program.end(), {0xee0ac07cu, 0, 0}); // global_inv
    program.insert(program.end(), {0xbfc00000u | threshold, v_mov(1, 0)});
    const auto report = analyze(program);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), threshold > 1 ? 1u : 0u);
    if (threshold > 1) {
      EXPECT_EQ(report.diagnostics.front().required_count, 1u);
    }
  }
}

TEST(WaitcheckStream, GlobalWritebackDoesNotAdvanceALoadOnGfx12) {
  Program program;
  load(program);
  program.insert(program.end(), {0xee0b007cu, 0, 0}); // global_wb
  program.insert(program.end(), {0xbfc00001u, v_mov(1, 0)});
  const auto report = analyze(program);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics.front().required_count, 0u);
}

TEST(WaitcheckStream, CdnaBufferCacheAcknowledgmentsAdvanceAnOlderLoad) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (bool invalidate : {false, true}) {
      for (unsigned threshold : {0u, 1u, 2u}) {
        SCOPED_TRACE(arch);
        SCOPED_TRACE(invalidate);
        SCOPED_TRACE(threshold);
        Program program{0xe0501000u, 0x80000008u}; // buffer_load_dword v0
        append(program,
               cdna3::build_mubuf(invalidate ? cdna3::kBufferInvMubuf : cdna3::kBufferWbl2Mubuf));
        program.insert(program.end(), {0xbf8c0f70u | threshold, v_mov(1, 0)});
        const auto report = analyze(program, arch);
        ASSERT_FALSE(report.incomplete);
        const unsigned required = 1;
        ASSERT_EQ(report.diagnostics.size(), threshold > required ? 1u : 0u);
        if (threshold > required) {
          EXPECT_EQ(report.diagnostics.front().required_count, required);
        }
      }
    }
  }
}

TEST(WaitcheckStream, LongSequenceOfInvalidationsAdvancesAnOlderLoad) {
  Program program;
  load(program);
  for (unsigned i = 0; i < 300; ++i) {
    program.insert(program.end(), {0xee0ac07cu, 0, 0});
  }
  program.insert(program.end(), {0xbfc0003eu, v_mov(4, 0)});
  const auto report = analyze(program);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, WrongCounterWaitDoesNotRetireLoad) {
  Program program;
  load(program);
  program.insert(program.end(), {0xbfc60000u, v_mov(1, 0)}); // s_wait_dscnt 0.
  const auto report = analyze(program);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Load);
}

TEST(WaitcheckStream, EveryUnorderedPendingLoadProtectsItsDestination) {
  Program program;
  load(program);
  load(program);
  auto unwaited = analyze(program);
  EXPECT_FALSE(unwaited.incomplete);
  ASSERT_EQ(unwaited.diagnostics.size(), 1u);
  EXPECT_EQ(unwaited.diagnostics[0].access, WaitcheckAccess::Write);
  program.push_back(v_mov(0, 2));
  auto overwrite = analyze(program);
  ASSERT_EQ(overwrite.diagnostics.size(), 3u);
  EXPECT_EQ(overwrite.diagnostics[0].access, WaitcheckAccess::Write);
  EXPECT_EQ(overwrite.diagnostics[2].required_count, 0u);
}

TEST(WaitcheckStream, LdsDirectAndParameterResultsUseQualifiedWritebackOrder) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool first_parameter : {false, true}) {
      for (bool second_parameter : {false, true}) {
        SCOPED_TRACE(arch);
        SCOPED_TRACE(first_parameter);
        SCOPED_TRACE(second_parameter);
        Program program;
        for (bool parameter : {first_parameter, second_parameter}) {
          direct_load(program, arch, parameter);
        }
        const auto report = analyze(program, arch);
        ASSERT_FALSE(report.incomplete);
        EXPECT_TRUE(report.diagnostics.empty());
      }
    }
  }
}

TEST(WaitcheckStream, DirectAndIndexedLdsKeepIndependentWritebackOrder) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (bool direct_first : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(direct_first);
      Program program;
      for (unsigned i = 0; i < 2; ++i) {
        if (direct_first != static_cast<bool>(i)) {
          direct_load(program, arch, /*parameter=*/false);
        } else {
          ds_load(program, arch, 2);
        }
      }
      const auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), 1u);
      EXPECT_EQ(report.diagnostics[0].counter,
                direct_first ? amdgpu::WaitCounterKind::Exp : amdgpu::WaitCounterKind::Ds);
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
    }
  }
}

TEST(WaitcheckStream, LdsOverwritesKeepIssueOrder) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5,
        rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    Program program;
    ds_load(program, arch);
    ds_load(program, arch);
    auto report = analyze(program, arch);
    ASSERT_FALSE(report.incomplete);
    EXPECT_TRUE(report.diagnostics.empty());
  }
}

TEST(WaitcheckStream, OrdinaryDsAtomicResultsRetainDependencyChecks) {
  Program program;
  append(program, cdna4::build_ds(cdna4::kDsAddRtnU32Ds, {.addr = 8, .data0 = 4, .vdst = 6}));
  program.push_back(v_mov(1, 6));
  const auto report = analyze(program, rocjitsu::IsaFamily::Cdna4);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 6, 1}));
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Read);
}

TEST(WaitcheckStream, GdsAndLdsOverwritesRequireAWait) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (bool gds_first : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(gds_first);
      Program program;
      ds_load(program, arch, 0, /*gds=*/gds_first);
      ds_load(program, arch, 0, /*gds=*/!gds_first);
      auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), 1u);
      EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Ds);
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
    }
  }
}

TEST(WaitcheckStream, FlatAndLdsOverwritesRequireAWait) {
  // The analyzer cannot tell which FLAT lanes LDS services, so these overwrites
  // need a wait even where the runtime checker exempts LDS-serviced lanes.
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Rdna4}) {
    for (bool flat_first : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(flat_first);
      Program program;
      for (bool flat : {flat_first, !flat_first}) {
        flat ? flat_load(program, arch) : ds_load(program, arch);
      }
      auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_FALSE(report.diagnostics.empty());
      for (const auto &diagnostic : report.diagnostics) {
        EXPECT_EQ(diagnostic.access, WaitcheckAccess::Write);
      }
    }
  }
}

TEST(WaitcheckStream, LdsOrderDoesNotEndExpertModeDsSourceLifetimes) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    Program program;
    ds_load(program, arch, /*dst=*/0);
    ds_load(program, arch, /*dst=*/8, /*gds=*/false, /*addr=*/9); // Overwrites the first address.
    EXPECT_TRUE(analyze(program, arch).diagnostics.empty());
    auto report = analyze(program, arch, /*expert_scheduling=*/true);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::VmVsrc);
    EXPECT_EQ(report.diagnostics[0].reg.index, 8u);
  }
}

TEST(WaitcheckStream, OptionalExpertDelayDoesNotCompleteVa) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (const uint32_t mask : {0xbefe0080u, 0xbefe0081u, 0xbefe0007u}) {
      Program delayed{0xbefe0081, v_mov(8, 3), mask, 0xbf870001, v_mov(22, 23), 0xbefe0081};
      load(delayed, 9);
      const auto delayed_report = analyze(delayed, arch, true, 32);
      ASSERT_FALSE(delayed_report.incomplete);
      EXPECT_EQ(std::ranges::any_of(delayed_report.diagnostics,
                                    [](const auto &diag) {
                                      return diag.counter == amdgpu::WaitCounterKind::VaVdst &&
                                             diag.reg.index == 8;
                                    }),
                true);
      // The optional hint does not prove completion for the later memory read.
      Program younger{0xbefe0081, v_mov(22, 23), mask,         v_mov(8, 3),
                      0xbefe0081, 0xbf870002,    v_mov(16, 18)};
      load(younger, 9);
      const auto younger_report = analyze(younger, arch, true, 32);
      ASSERT_FALSE(younger_report.incomplete);
      EXPECT_EQ(std::ranges::any_of(younger_report.diagnostics,
                                    [](const auto &diag) {
                                      return diag.counter == amdgpu::WaitCounterKind::VaVdst &&
                                             diag.reg.index == 8;
                                    }),
                mask != 0xbefe0080);
      for (const auto tag : {0u, 1u, 2u}) {
        Program program{0xbefe0081, v_mov(8, 3),       mask,         v_mov(22, 23),
                        0xbefe0081, 0xbf870000u | tag, v_mov(16, 18)};
        load(program, 9); // Uses the earlier v8 as its address.
        const auto report = analyze(program, arch, true, 32);
        ASSERT_FALSE(report.incomplete);
        const auto observer = std::ranges::find_if(report.diagnostics, [](const auto &diag) {
          return diag.counter == amdgpu::WaitCounterKind::VaVdst && diag.reg.index == 8;
        });
        EXPECT_NE(observer, report.diagnostics.end());
        if (observer != report.diagnostics.end()) {
          EXPECT_EQ(observer->required_count, mask == 0xbefe0081 ? 2u : 1u);
        }
      }
    }
  }
}

TEST(WaitcheckStream, ExpertEmptyExecLoadCountsWithoutReadingAnAddressRegister) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (uint32_t wave_size : {32u, 64u}) {
      for (uint32_t count : {0u, 1u, 2u}) {
        SCOPED_TRACE(testing::Message() << arch << '/' << wave_size << '/' << count);
        Program program;
        load(program, 2);
        program.push_back(0xbefe0080); // s_mov_b32 exec_lo, 0.
        const auto younger = program.size() * sizeof(uint32_t);
        load(program, 3);
        program.push_back(0xbf88ff83u | (count << 2)); // s_wait_alu depctr_vm_vsrc(count).
        program.push_back(0xbefe0081);                 // s_mov_b32 exec_lo, 1.
        program.push_back(v_mov(8, 13));
        const auto report = analyze(program, arch, true, wave_size);
        ASSERT_FALSE(report.incomplete);
        std::vector<std::pair<uint64_t, uint32_t>> sources;
        for (const auto &d : report.diagnostics) {
          if (d.counter == amdgpu::WaitCounterKind::VmVsrc) {
            sources.emplace_back(d.producer_offset, d.required_count);
          }
        }
        std::vector<std::pair<uint64_t, uint32_t>> expected;
        if (count > 1) {
          expected.emplace_back(0, 1);
        }
        // Writing EXEC_LO alone leaves the upper lanes possible in wave64.
        if (wave_size == 64 && count > 0) {
          expected.emplace_back(younger, 0);
        }
        EXPECT_EQ(sources, expected);
      }
    }
  }
}

TEST(WaitcheckStream, UnorderedVmemWritebackRequiresAWait) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool waited : {false, true}) {
      Program program;
      load(program);
      if (waited) {
        program.push_back(0xbfc00000u);
      }
      load(program);
      const auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u);
      if (!waited) {
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
        EXPECT_EQ(report.diagnostics[0].required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckStream, LegacyVmemWritebackRemainsOrdered) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                    rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    const bool cdna = arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
    Program program = cdna ? Program{0xe0501000u, 0x80000008u, 0xe0501000u, 0x80000008u}
                           : Program{0xdc520000u, 8u, 0xdc520000u, 8u};
    const auto report = analyze(program, arch);
    ASSERT_FALSE(report.incomplete);
    EXPECT_TRUE(report.diagnostics.empty());
  }
}

TEST(WaitcheckStream, ScalarMemoryCannotUseAPartialWait) {
  Program program{0xf4000100u, 0xf8000000u,  // s_load_b32 s4, s[0:1], 0.
                  0xf4000180u, 0xf8000000u,  // s_load_b32 s6, s[0:1], 0.
                  0xbfc70001u, 0xbe880004u}; // s_wait_kmcnt 1; s_mov_b32 s8, s4.
  auto report = analyze(program);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  program[4] = 0xbfc70000u;
  report = analyze(program);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, AsynchronousExecResultsRequireObjectAnalysis) {
  // s_sendmsg_rtn_b32 exec_lo/hi or s_sendmsg_rtn_b64 exec, then v_mov_b32 v2, 0.
  for (uint32_t send : {0xbefe4c80u, 0xbeff4c80u, 0xbefe4d80u}) {
    SCOPED_TRACE(send);
    const auto report = analyze({send, 0x7e040280}, rocjitsu::IsaFamily::Cdna5, false, 32);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.incomplete->offset, 0u);
    EXPECT_EQ(report.instructions_analyzed, 0u);
    EXPECT_NE(report.incomplete->reason.find("EXEC"), std::string::npos);
  }
}

TEST(WaitcheckStream, UntrackedScalarMemoryDestinationsStopBeforeLosingDependencies) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    // Encodings assembled for gfx942: TTMP0, VCC, FLAT_SCRATCH and XNACK_MASK.
    for (const auto &[load, consumers] :
         std::array<std::pair<uint32_t, std::array<uint32_t, 3>>, 4>{{
             {0xc0021b00u, {0xbe84006cu, 0xbeec0004u, 0xbe84006cu}},
             {0xc0061a80u, {0xbe84016au, 0xbeea0104u, 0xbf860001u}},
             {0xc0061980u, {0xbe840166u, 0xbee60104u, 0xbe840166u}},
             {0xc0061a00u, {0xbe840168u, 0xbee80104u, 0xbe840168u}},
         }}) {
      for (uint32_t consumer : consumers) {
        SCOPED_TRACE(testing::Message()
                     << "arch=" << arch << " load=" << load << " consumer=" << consumer);
        const auto report = analyze({load, 0, consumer}, arch);
        ASSERT_TRUE(report.incomplete);
        EXPECT_EQ(report.incomplete->offset, 0u);
        EXPECT_EQ(report.instructions_analyzed, 0u);
        EXPECT_FALSE(report.incomplete->reason.empty());
      }
    }
  }
}

TEST(WaitcheckStream, BranchStackInstructionsStopTheStream) {
  // S_CBRANCH_I_FORK has no PC destination operand, so only its branch flag
  // marks it as a control-flow transfer.
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint32_t instruction : {
             0xB86A0002u, // s_cbranch_i_fork vcc, 2
             0x9480246Au, // s_cbranch_g_fork vcc, s[36:37]
             0xBE802E22u, // s_cbranch_join s34
         }) {
      SCOPED_TRACE(testing::Message() << "arch=" << arch << " instruction=" << instruction);
      const auto report = analyze({instruction}, arch);
      ASSERT_TRUE(report.incomplete);
      EXPECT_EQ(report.incomplete->offset, 0u);
      EXPECT_EQ(report.instructions_analyzed, 0u);
      EXPECT_NE(report.incomplete->reason.find("control flow"), std::string::npos)
          << report.incomplete->reason;
    }
  }
}

TEST(WaitcheckStream, TrapTemporaryUsesAndOverwritesAreIncomplete) {
  for (uint32_t instruction : {0xbe84006cu, 0xbeec0004u}) {
    const auto report = analyze({instruction}, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.incomplete->offset, 0u);
    EXPECT_EQ(report.instructions_analyzed, 0u);
  }
}

TEST(WaitcheckStream, ScalarPrefetchRequiresModeAndMemoryOrderAnalysis) {
  for (auto opcode :
       {cdna5::kSPrefetchInstSmem, cdna5::kSPrefetchInstPcRelSmem, cdna5::kSPrefetchDataSmem,
        cdna5::kSBufferPrefetchDataSmem, cdna5::kSPrefetchDataPcRelSmem}) {
    SCOPED_TRACE(opcode);
    Program program;
    load(program, 4);
    const auto offset = program.size() * sizeof(uint32_t);
    append(program, cdna5::build_smem(opcode, {.sbase = 2, .soffset = 124}));
    program.push_back(v_mov(8, 10));
    const auto report = analyze(program, rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.incomplete->offset, offset);
    EXPECT_EQ(report.instructions_analyzed, 1u);
  }
  Program rdna_program;
  append(rdna_program, rdna4::build_smem(rdna4::kSPrefetchDataSmem, {.sbase = 2, .soffset = 124}));
  ds_load(rdna_program, rocjitsu::IsaFamily::Rdna4, 8);
  rdna_program.push_back(v_mov(8, 10));
  const auto report = analyze(rdna_program, rocjitsu::IsaFamily::Rdna4);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
}

TEST(WaitcheckStream, ScalarBufferStoresUseDecodedDataAndDescriptorWidths) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint32_t width : {1u, 2u}) {
      for (uint16_t loaded : {4u, 5u, 6u, 8u, 10u}) {
        // s_load_dword sN, s[0:1], 0; s_buffer_store_dword[x2] s4, s[8:11], 0.
        Program program{0xc0020000u | (loaded << 6), 0, width == 1 ? 0xc0620104u : 0xc0660104u, 0};
        const auto report = analyze(program, arch);
        ASSERT_FALSE(report.incomplete);
        const bool overlap = loaded < 4 + width || loaded >= 8;
        ASSERT_EQ(report.diagnostics.size(), overlap ? 1u : 0u);
        if (overlap) {
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, loaded, 1}));
          EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Read);
        }
      }
    }
  }
}

TEST(WaitcheckStream, FlatLoadRequiresBothMemoryCounters) {
  Program program{0xec050000u, 0, 8, 0xbfc00000u, v_mov(1, 0)};
  auto report = analyze(program);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Ds);
  program.insert(program.begin() + 4, 0xbfc60000u);
  report = analyze(program);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, MixedFlatAndGlobalStoreSourcesRequireTheirCompletionRoutes) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool flat_first : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(flat_first);
      Program program;
      for (unsigned i = 0; i < 2; ++i) {
        const uint8_t data = 8 + i;
        if (flat_first != static_cast<bool>(i)) {
          // v[0:1] has no address-space proof and may point into the LDS aperture.
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            append(program, cdna5::build_vflat(cdna5::kFlatStoreB32Vflat,
                                               {.saddr = 124, .vsrc = data, .vaddr = 0}));
          } else {
            append(program, rdna4::build_vflat(rdna4::kFlatStoreB32Vflat,
                                               {.saddr = 124, .vsrc = data, .vaddr = 0}));
          }
        } else {
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            append(program, cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                                 {.saddr = 124, .vsrc = data, .vaddr = 4}));
          } else {
            append(program, rdna4::build_vglobal(rdna4::kGlobalStoreB32Vglobal,
                                                 {.saddr = 124, .vsrc = data, .vaddr = 4}));
          }
        }
      }
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        program.push_back(0xbfc50000u); // s_wait_xcnt 0; isolate the VM_VSRC lifetime.
      }
      constexpr uint32_t store_zero = 0xbfc10000u;
      constexpr uint32_t store_one = 0xbfc10001u;
      constexpr uint32_t ds_zero = 0xbfc60000u;
      constexpr uint32_t ds_one = 0xbfc60001u;
      constexpr uint32_t source_zero = 0xbf88ffe3u; // depctr_vm_vsrc(0).
      struct WaitCase {
        Program waits;
        bool flat_pending;
        bool global_pending;
      };
      const WaitCase cases[] = {
          {{store_one}, true, flat_first},
          {{store_zero}, true, false},
          {{ds_zero}, true, true},
          // Either store occupies a VMEM position. Only the FLAT store
          // also needs its independent LDS route to complete.
          {{ds_zero, store_one}, !flat_first, flat_first},
          {{store_one, ds_zero}, !flat_first, flat_first},
          {{ds_one, store_zero}, true, false},
          {{store_zero, ds_one}, true, false},
          {{ds_zero, store_zero}, false, false},
          {{store_zero, ds_zero}, false, false},
          {{source_zero}, false, false},
      };
      for (const auto &test : cases) {
        SCOPED_TRACE(::testing::PrintToString(test.waits));
        Program waited = program;
        waited.insert(waited.end(), test.waits.begin(), test.waits.end());
        waited.push_back(v_mov(8, 10));
        waited.push_back(v_mov(9, 10));
        const auto report = analyze(waited, arch, /*expert_scheduling=*/true);
        ASSERT_FALSE(report.incomplete);
        std::vector<uint16_t> expected;
        if (flat_first ? test.flat_pending : test.global_pending) {
          expected.push_back(8);
        }
        if (flat_first ? test.global_pending : test.flat_pending) {
          expected.push_back(9);
        }
        EXPECT_EQ(report.diagnostics.size(), expected.size());
        if (report.diagnostics.size() != expected.size()) {
          continue;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(report.diagnostics[i].counter, amdgpu::WaitCounterKind::VmVsrc);
          EXPECT_EQ(report.diagnostics[i].reg, (RegisterRef{RegClass::VGPR, expected[i], 1}));
          EXPECT_EQ(report.diagnostics[i].access, WaitcheckAccess::Write);
        }
      }
    }
  }
}

TEST(WaitcheckStream, FlatLoadSourcesRequireBothCompletionRoutes) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    Program program;
    if (arch == rocjitsu::IsaFamily::Cdna5) {
      append(program,
             cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 2, .vaddr = 8}));
      program.push_back(0xbfc50000u); // s_wait_xcnt 0; isolate the VM_VSRC lifetime.
    } else {
      append(program,
             rdna4::build_vflat(rdna4::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 2, .vaddr = 8}));
    }
    for (const Program &waits :
         {Program{0xbfc00000u}, Program{0xbfc60000u}, Program{0xbfc00000u, 0xbfc60000u},
          Program{0xbfc60000u, 0xbfc00000u}, Program{0xbf88ffe3u}}) {
      SCOPED_TRACE(::testing::PrintToString(waits));
      Program waited = program;
      waited.insert(waited.end(), waits.begin(), waits.end());
      waited.push_back(v_mov(8, 10));
      const auto report = analyze(waited, arch, /*expert_scheduling=*/true);
      ASSERT_FALSE(report.incomplete);
      const bool pending = waits.size() == 1 && waits[0] != 0xbf88ffe3u;
      ASSERT_EQ(report.diagnostics.size(), pending ? 1u : 0u);
      if (pending) {
        EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::VmVsrc);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 8, 1}));
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
      }
    }
  }
}

TEST(WaitcheckStream, PartialStoreWaitReleasesOnlyTheOlderStoreSource) {
  for (const uint32_t dst : {5u, 11u}) {
    Program program = {0xbefe0081u, 0xee06807cu, 0x2800000u,  0x10u,         0xee06807cu,
                       0x5800000u,  0x12u,       0xbfc10001u, v_mov(dst, 25)};
    for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        program.insert(program.end() - 1, 0xbfc50000u); // XCNT(0)
      }
      const auto report = analyze(program, arch, true, 32);
      ASSERT_FALSE(report.incomplete);
      const auto it =
          std::find_if(report.diagnostics.begin(), report.diagnostics.end(),
                       [](const auto &d) { return d.counter == amdgpu::WaitCounterKind::VmVsrc; });
      EXPECT_EQ(it != report.diagnostics.end(), dst == 11);
      if (it != report.diagnostics.end()) {
        EXPECT_EQ(it->required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckStream, DynamicVgprAllocationStopsBeforeCreditingYoungerMemorySources) {
  // Active global_store v0, scratch_load v[4:7], VM_VSRC(1), then overwrite v0.
  Program fixed = {0xbefe0081u, 0xee06807cu, 0,           2,           0xed05c07cu, 4,
                   0,           0xbf88ff87u, v_mov(0, 1), 0xbfc00000u, 0xbfc10000u, 0xbfb00000u};
  auto resized = fixed;
  resized.insert(resized.begin() + 7, 0xbe805390u); // s_alloc_vgpr 16
  resized.insert(resized.begin() + 4, 0xbe805380u); // s_alloc_vgpr 0
  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (const bool expert : {false, true}) {
      const auto report = analyze(resized, arch, expert, 32);
      ASSERT_TRUE(report.incomplete);
      EXPECT_EQ(report.instructions_analyzed, 2u);
      EXPECT_EQ(report.incomplete->offset, 0x10u);
      EXPECT_EQ(report.incomplete->reason, "dynamic VGPR allocation requires dispatch state");
      EXPECT_TRUE(report.diagnostics.empty());
    }
  }

  const auto covered = analyze(fixed, rocjitsu::IsaFamily::Rdna4, true, 32);
  EXPECT_FALSE(covered.incomplete);
  EXPECT_TRUE(covered.diagnostics.empty());
  fixed[7] = 0xbf88ff8bu; // VM_VSRC(2) leaves the store source live.
  const auto pending = analyze(fixed, rocjitsu::IsaFamily::Rdna4, true, 32);
  EXPECT_FALSE(pending.incomplete);
  ASSERT_EQ(pending.diagnostics.size(), 1u);
  EXPECT_EQ(pending.diagnostics[0].counter, amdgpu::WaitCounterKind::VmVsrc);
  EXPECT_EQ(pending.diagnostics[0].required_count, 1u);
}

TEST(WaitcheckStream, ExpertModeProtectsVmemAddressSources) {
  Program program;
  load(program);
  program.push_back(v_mov(8, 10));
  const auto normal = analyze(program);
  EXPECT_FALSE(normal.incomplete);
  EXPECT_TRUE(normal.diagnostics.empty());
  auto report = analyze(program, rocjitsu::IsaFamily::Rdna4, true);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].reg.index, 8u);
  program.insert(program.begin() + 3, 0xbf88ffe3u); // depctr_vm_vsrc(0).
  report = analyze(program, rocjitsu::IsaFamily::Rdna4, true);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, DependentExpertMovesOnlyConflictWithThePendingDsAddress) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    Program program;
    ds_load(program, arch, /*dst=*/0, /*gds=*/false, /*addr=*/8);
    program.push_back(v_mov(6, 5));
    program.push_back(v_mov(8, 6));
    const auto report = analyze(program, arch, /*expert_scheduling=*/true, /*wave_size=*/32);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    const auto &diagnostic = report.diagnostics.front();
    EXPECT_EQ(diagnostic.counter, amdgpu::WaitCounterKind::VmVsrc);
    EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 8, 1}));
    EXPECT_EQ(diagnostic.access, WaitcheckAccess::Write);
    EXPECT_EQ(diagnostic.required_count, 0u);
  }
}

TEST(WaitcheckStream, MemoryWaitImpliesSourceLifetimeCompletion) {
  Program program;
  load(program);
  program.insert(program.end(), {0xbfc00000u, v_mov(8, 10)});
  const auto report = analyze(program, rocjitsu::IsaFamily::Rdna4, true);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, SplitTargetsUseTheSameLoadCompletionPolicy) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    Program program;
    load(program);
    program.push_back(v_mov(1, 0));
    auto report = analyze(program, arch);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Load);
    program.insert(program.begin() + 3, 0xbfc00000u);
    report = analyze(program, arch);
    EXPECT_FALSE(report.incomplete);
    EXPECT_TRUE(report.diagnostics.empty());
  }
}

TEST(WaitcheckStream, LegacyTargetsDecodeTheirOwnPackedWaitLayouts) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                    rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    const bool rdna = arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
    Program program = rdna ? Program{0xdc520000u, 8, v_mov(1, 0)}
                           : Program{0xe0501000u, 0x80000008u, v_mov(1, 0)};
    auto report = analyze(program, arch);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    EXPECT_EQ(report.diagnostics[0].required_wait, "s_waitcnt vmcnt(0)");
    program.insert(program.begin() + 2, rdna ? 0xbf8903f7u : 0xbf8c0f70u);
    report = analyze(program, arch);
    EXPECT_FALSE(report.incomplete);
    EXPECT_TRUE(report.diagnostics.empty());
  }
}

TEST(WaitcheckStream, CdnaGdsSourceReuseNeedsExpcntOnlyBeforeCdna4) {
  // GDS=1 is reserved on CDNA4 (ISA Table 57); that half of the test checks
  // defensive classification rather than an executable CDNA4 GDS contract.
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    // ds_read_b32 v0, v1 gds; s_waitcnt lgkmcnt(0); read v0; overwrite v1.
    Program program{0xd86d0000u, 1u, 0xbf8cc07fu, v_mov(3, 0), v_mov(1, 2)};
    const auto report = analyze(program, arch);
    ASSERT_FALSE(report.incomplete);
    EXPECT_EQ(report.instructions_analyzed, 4u);
    if (arch == rocjitsu::IsaFamily::Cdna4) {
      EXPECT_TRUE(report.diagnostics.empty());
    } else {
      ASSERT_EQ(report.diagnostics.size(), 1u);
      EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Exp);
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
      EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 1, 1}));
      EXPECT_EQ(report.diagnostics[0].required_wait, "s_waitcnt expcnt(0)");
      program.insert(program.end() - 1, 0xbf8ccf0fu); // s_waitcnt expcnt(0).
      const auto waited = analyze(program, arch);
      ASSERT_FALSE(waited.incomplete);
      EXPECT_TRUE(waited.diagnostics.empty());
    }
  }

  // Removing EXP must preserve the CDNA4 returned-value dependency on LGKM.
  const auto missing_wait = analyze({0xd86d0000u, 1u, v_mov(3, 0)}, rocjitsu::IsaFamily::Cdna4);
  ASSERT_FALSE(missing_wait.incomplete);
  ASSERT_EQ(missing_wait.diagnostics.size(), 1u);
  EXPECT_EQ(missing_wait.diagnostics[0].counter, amdgpu::WaitCounterKind::Ds);
  EXPECT_EQ(missing_wait.diagnostics[0].access, WaitcheckAccess::Read);
  EXPECT_EQ(missing_wait.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(missing_wait.diagnostics[0].required_wait, "s_waitcnt lgkmcnt(0)");
}

TEST(WaitcheckStream, CdnaReadsWaitForPendingPhysicalDestinations) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (uint32_t establish : {v_mov(4, 2), v_mov(5, 4)}) {
      SCOPED_TRACE(establish);
      for (bool waited : {false, true}) {
        SCOPED_TRACE(waited);
        Program program{establish, 0xd86c0000u, 0x04000000u}; // ds_read_b32 v4, v0
        if (waited) {
          program.push_back(0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
        }
        program.insert(program.end(), {v_mov(5, 4), 0xbf8cc07fu, v_mov(4, 2), v_mov(5, 4)});
        const auto report = analyze(program, arch);
        ASSERT_FALSE(report.incomplete);
        ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u);
        if (!waited) {
          EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Read);
          EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
          EXPECT_EQ(report.diagnostics[0].producer_offset, 4u);
          EXPECT_EQ(report.diagnostics[0].consumer_offset, 12u);
          EXPECT_EQ(report.diagnostics[0].required_wait, "s_waitcnt lgkmcnt(0)");
        }
      }
    }
  }
}

TEST(WaitcheckStream, CdnaSynchronousOverwriteDoesNotRetireLoadResult) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool masked : {false, true}) {
      SCOPED_TRACE(masked);
      for (bool waited : {false, true}) {
        SCOPED_TRACE(waited);
        Program program{0xd86c0000u, 0x04000000u}; // ds_read_b32 v4, v0
        if (waited) {
          program.push_back(0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
        }
        if (masked) {
          program.push_back(0xbe842000u); // s_and_saveexec_b64 s[4:5], s[0:1]
        }
        program.push_back(v_mov(4, 2));
        if (masked) {
          program.push_back(0xbefe0104u); // s_mov_b64 exec, s[4:5]
        }
        program.insert(program.end(), {v_mov(5, 4), 0xbf8cc07fu, v_mov(5, 4)});
        const auto report = analyze(program, arch);
        ASSERT_FALSE(report.incomplete);
        ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 2u);
        if (!waited) {
          EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
          EXPECT_EQ(report.diagnostics[0].consumer_offset, masked ? 12u : 8u);
          EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccess::Read);
          EXPECT_EQ(report.diagnostics[1].consumer_offset, masked ? 20u : 12u);
          for (const auto &diagnostic : report.diagnostics) {
            EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 4, 1}));
            EXPECT_EQ(diagnostic.producer_offset, 0u);
            EXPECT_EQ(diagnostic.required_wait, "s_waitcnt lgkmcnt(0)");
          }
        }
      }
    }
  }
}

TEST(WaitcheckStream, CdnaPartialWaitKeepsNewerDestinationPending) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool waited : {false, true}) {
      SCOPED_TRACE(waited);
      Program program{0xe0501000u, 0x80000008u, 0xe0501000u, 0x80000008u, 0xbf8c0f71u};
      // Two ordered buffer_load_dword v0 writes followed by vmcnt(1).
      if (waited) {
        program.push_back(0xbf8c0f70u); // s_waitcnt vmcnt(0)
      }
      program.push_back(v_mov(1, 0));
      const auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u);
      if (!waited) {
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Read);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
        EXPECT_EQ(report.diagnostics[0].producer_offset, 8u);
        EXPECT_EQ(report.diagnostics[0].consumer_offset, 20u);
        EXPECT_EQ(report.diagnostics[0].required_wait, "s_waitcnt vmcnt(0)");
      }
    }
  }
}

TEST(WaitcheckStream, Gfx950FmoeDsOverwritesRequireOrderedWaits) {
  for (bool waited : {false, true}) {
    SCOPED_TRACE(waited);
    Program program{0xd9fe1140u, 0x60000006u, 0xd9fe1180u, 0x64000006u};
    // ds_read_b128 v[96:99], v6 offset:4416; ds_read_b128 v[100:103], v6 offset:4480
    if (waited) {
      program.push_back(0xbf8cc17fu); // s_waitcnt lgkmcnt(1)
    }
    program.insert(program.end(), {0xd1340060u, 0x00007902u}); // v_add_u32 v96, v2, s60
    if (waited) {
      program.push_back(0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
    }
    program.insert(program.end(), {0xd1340064u, 0x00007902u}); // v_add_u32 v100, v2, s60
    const auto report = analyze(program, rocjitsu::IsaFamily::Cdna4);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 2u);
    if (!waited) {
      EXPECT_EQ(report.diagnostics[0].required_wait, "s_waitcnt lgkmcnt(1)");
      EXPECT_EQ(report.diagnostics[1].required_wait, "s_waitcnt lgkmcnt(0)");
      for (size_t i = 0; i < report.diagnostics.size(); ++i) {
        EXPECT_EQ(report.diagnostics[i].access, WaitcheckAccess::Write);
        EXPECT_EQ(report.diagnostics[i].reg,
                  (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(96 + 4 * i), 1}));
        EXPECT_EQ(report.diagnostics[i].producer_offset, 8 * i);
        EXPECT_EQ(report.diagnostics[i].consumer_offset, 16 + 8 * i);
      }
    }
  }
}

TEST(WaitcheckStream, CdnaWritesCannotReuseAnOldRegisterGeneration) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (bool old_value : {false, true}) {
      for (bool waited : {false, true}) {
        Program program;
        if (old_value) {
          program.push_back(v_mov(0, 2));
        }
        program.insert(program.end(), {0xe0501000u, 0x80000008u});
        if (waited) {
          program.push_back(0xbf8c0f70u);
        }
        program.push_back(v_mov(0, 2));
        const auto report = analyze(program, arch);
        ASSERT_FALSE(report.incomplete);
        ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u);
        if (!waited) {
          EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
        }
      }
    }
  }
}

TEST(WaitcheckStream, EndProgramBoundsAnalysisBeforeUnrelatedBytes) {
  const auto report = analyze({0xbfb00000u, 0xffffffffu});
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
  EXPECT_EQ(report.instructions_analyzed, 1u);
}

TEST(WaitcheckStream, TrapWithoutKnownHandlerStopsAnalysisAsIncomplete) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const auto abort = analyze({0xbf900002u, 0xffffffffu}, arch);
    ASSERT_TRUE(abort.incomplete);
    EXPECT_EQ(abort.instructions_analyzed, 0u);
    const auto returning = analyze({0xbf900001u, 0xbfc00000u}, arch);
    ASSERT_TRUE(returning.incomplete);
    EXPECT_EQ(returning.instructions_analyzed, 0u);
  }
  const auto gfx1100 = analyze({0xbf900002u, 0xbfc00000u}, rocjitsu::IsaFamily::Rdna3);
  ASSERT_TRUE(gfx1100.incomplete);
  EXPECT_EQ(gfx1100.incomplete->offset, 0u);
  EXPECT_EQ(gfx1100.instructions_analyzed, 0u);

  const auto gfx1150 = analyze({0xbf900002u, 0xffffffffu}, rocjitsu::IsaFamily::Rdna3_5);
  EXPECT_TRUE(gfx1150.incomplete);
  EXPECT_EQ(gfx1150.instructions_analyzed, 0u);
}

TEST(WaitcheckStream, ControlFlowStopsBeforeAFallthroughWait) {
  Program program;
  load(program);
  program.insert(program.end(), {v_mov(1, 0), 0xbfa00001u, 0xbfc00000u, v_mov(2, 0)});
  const auto report = analyze(program);
  ASSERT_TRUE(report.incomplete);
  EXPECT_EQ(report.incomplete->offset, 16u);
  EXPECT_EQ(report.instructions_analyzed, 2u);
  EXPECT_EQ(report.diagnostics.size(), 1u);
}

TEST(WaitcheckStream, PcDestinationsStopBeforeAFallthroughWait) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint32_t transfer : {0xbe801f00u, 0x95800000u, 0xbe802e00u, 0x94800200u}) {
      // s_rfe_b64, s_rfe_restore_b64, s_cbranch_join, s_cbranch_g_fork have
      // explicit PC destinations.
      Program program{0xe0501000u, 0x80000008u, transfer, 0xbf8c0f70u, v_mov(1, 0)};
      const auto report = analyze(program, arch);
      ASSERT_TRUE(report.incomplete);
      EXPECT_EQ(report.incomplete->offset, 8u);
      EXPECT_EQ(report.instructions_analyzed, 1u);
    }
  }
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    Program program;
    load(program);
    // s_rfe_b64 on RDNA4; s_rfe_i64 on CDNA5.
    program.insert(program.end(), {0xbe804a00u, 0xbfc00000u, v_mov(1, 0)});
    const auto report = analyze(program, arch);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.incomplete->offset, 12u);
    EXPECT_EQ(report.instructions_analyzed, 1u);
  }
}

TEST(WaitcheckStream, RegisterModeChangesAreIncomplete) {
  const auto report = analyze({0xbf860001u, v_mov(1, 0)}, rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(report.incomplete);
  EXPECT_EQ(report.incomplete->offset, 0u);
  EXPECT_EQ(report.instructions_analyzed, 0u);
}

TEST(WaitcheckStream, PartialMemoryInstructionsAreIncomplete) {
  const auto report = analyze({0xda8c0000u, 0x01000001u}, rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_TRUE(report.incomplete);
  EXPECT_NE(report.incomplete->reason.find("partial"), std::string::npos);
  EXPECT_EQ(report.instructions_analyzed, 0u);
}

TEST(WaitcheckStream, DirectToLdsParityOrderingIsIncomplete) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    // CDNA3 supports buffer_load_dword lds. CDNA4 also supports buffer_load_dwordx4 lds.
    const uint32_t load = arch == rocjitsu::IsaFamily::Cdna3 ? 0xe0511000u : 0xe05d1000u;
    const auto report = analyze({load, 0x80100008u}, arch);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.instructions_analyzed, 0u);
    EXPECT_NE(report.incomplete->reason.find("parity"), std::string::npos);
  }
}

TEST(WaitcheckStream, FlatFamilyLdsTransfersDoNotCertifyUnwaitedLdsConsumers) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint32_t segment : {1u, 2u}) {
      for (uint32_t opcode = 38; opcode <= 42; ++opcode) {
        SCOPED_TRACE(testing::Message()
                     << "arch=" << arch << " segment=" << segment << " opcode=" << opcode);
        const Program program{0xdc000000u | (opcode << 18) | (segment << 14),
                              0x08040002u,              // scratch/global_load_lds_*.
                              0xd86c0000u, 0x00000001u, // ds_read_b32 v0, v1.
                              0xbf810000u};             // s_endpgm.
        const auto report = analyze(program, arch);
        ASSERT_TRUE(report.incomplete);
        EXPECT_EQ(report.instructions_analyzed, 0u);
        EXPECT_NE(report.incomplete->reason.find("parity"), std::string::npos);
      }
    }
  }
}

TEST(WaitcheckStream, InvalidOptionsAndTruncatedInputFail) {
  for (auto options :
       {WaitcheckStreamOptions{.wave_size = 16}, WaitcheckStreamOptions{.wave_size = 128}}) {
    util::StringDiagnostic error;
    EXPECT_TRUE(analyze_waitcheck_stream({}, rocjitsu::IsaFamily::Rdna4, options, error.emitter())
                    .failed());
    EXPECT_FALSE(error.message().empty());
  }
  EXPECT_TRUE(analyze_waitcheck_stream({}, rocjitsu::IsaFamily::Cdna3, {.wave_size = 32}).failed());
  EXPECT_TRUE(analyze_waitcheck_stream({}, rocjitsu::IsaFamily::Rdna3, {.expert_scheduling = true})
                  .failed());
  EXPECT_TRUE(analyze_waitcheck_stream({}, rocjitsu::IsaFamily::Invalid, {}).failed());
  for (const auto &words : {Program{0xee050000u}, Program{0xee050000u, 0}, Program{0xffffffffu}}) {
    util::StringDiagnostic error;
    EXPECT_TRUE(analyze_waitcheck_stream(words, rocjitsu::IsaFamily::Rdna4, {.wave_size = 64},
                                         error.emitter())
                    .failed());
    EXPECT_FALSE(error.message().empty());
  }
}

TEST(WaitcheckStream, AtomicAndBarrierInstructionsAreIncomplete) {
  for (const auto &program : {Program{0xee0d4000u, 0x011c0000u, 1u}, Program{0xbf94ffffu}}) {
    const auto report = analyze(program);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.instructions_analyzed, 0u);
  }
}

TEST(WaitcheckStream, ScalarLoadsDoNotReuseOldRegisterGenerations) {
  const Program program{0xc0020100u, 0, 0xbf8cc07fu, 0xbe880004u, 0xc0020100u, 0, 0xbe880004u};
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    const auto report = analyze(program, arch);
    ASSERT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    EXPECT_EQ(report.diagnostics[0].consumer_offset, 24u);
    EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 4, 1}));
  }
}

TEST(WaitcheckStream, Gfx1250TranslationWaitProtectsAddressSources) {
  Program program;
  load(program);
  program.push_back(v_mov(8, 10));
  auto report = analyze(program, rocjitsu::IsaFamily::Cdna5);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::X);
  program.insert(program.begin() + 3, 0xbfc50000u);
  report = analyze(program, rocjitsu::IsaFamily::Cdna5);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, Gfx1250TranslationGroupsDrainAtAGroupSwitch) {
  Program program;
  load(program);
  program.insert(program.end(), {0xf4000100u, 0xf8000000u, v_mov(8, 10)});
  const auto report = analyze(program, rocjitsu::IsaFamily::Cdna5);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, Gfx1250VmemDestinationsImplicitlyWaitForAddressTranslations) {
  Program program;
  load(program);
  load(program, 8);
  const auto report = analyze(program, rocjitsu::IsaFamily::Cdna5);
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckStream, Gfx1250FlatResultMayOverwriteAnOlderReplaySourceThroughLds) {
  for (bool flat : {false, true}) {
    for (bool drained : {false, true}) {
      SCOPED_TRACE(testing::Message() << flat << ' ' << drained);
      Program program;
      append(program,
             cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 30, .vaddr = 30}));
      if (drained) {
        program.push_back(0xbfc50000u); // s_wait_xcnt 0
      }
      if (flat) {
        append(program, cdna5::build_vflat(cdna5::kFlatLoadU16Vflat,
                                           {.saddr = 124, .vdst = 31, .vaddr = 32}));
      } else {
        append(program, cdna5::build_vglobal(cdna5::kGlobalLoadU16Vglobal,
                                             {.saddr = 124, .vdst = 31, .vaddr = 32}));
      }
      const auto report = analyze(program, rocjitsu::IsaFamily::Cdna5, false, 32);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), flat && !drained ? 1u : 0u);
      if (flat && !drained) {
        const auto &hazard = report.diagnostics.front();
        EXPECT_EQ(hazard.counter, amdgpu::WaitCounterKind::X);
        EXPECT_EQ(hazard.reg, (RegisterRef{RegClass::VGPR, 31, 1}));
        EXPECT_EQ(hazard.access, WaitcheckAccess::Write);
        EXPECT_EQ(hazard.producer_offset, 0u);
        EXPECT_EQ(hazard.consumer_offset, 12u);
        EXPECT_EQ(hazard.required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckStream, BothWaveSizesAcceptOrdinaryMemoryStreams) {
  Program program;
  load(program);
  program.insert(program.end(), {0xbfc00000u, v_mov(1, 0)});
  for (uint32_t wave_size : {32u, 64u}) {
    const auto report = analyze(program, rocjitsu::IsaFamily::Rdna4, false, wave_size);
    EXPECT_FALSE(report.incomplete);
    EXPECT_TRUE(report.diagnostics.empty());
  }
}

TEST(WaitcheckStream, ScratchStoreReadsUpperPayloadWithOrWithoutVectorAddress) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint32_t addr : {0x00210200u, 0x00a10200u}) {
      const Program program{
          0xdc520000u, 0x047c0008u, // global_load_b32 v4, v[8:9], off
          0xdc750000u, addr,        // scratch_store_b128 off/v0, v[2:5], s33
      };
      const auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), 1u);
      EXPECT_EQ(report.diagnostics[0].consumer_offset, 8u);
      EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
    }
  }
}

TEST(WaitcheckStream, ScratchAddressEnableDistinguishesV0FromNoAddress) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const bool cdna = arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
    const bool split = arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
    for (bool enabled : {false, true}) {
      Program program;
      if (split) {
        load(program);
      } else {
        program = cdna ? Program{0xe0501000u, 0x80000008u} : Program{0xdc520000u, 8};
      }
      // scratch_load_{dword,b32} v1, {v0,off}, {off,s0}.
      const Program scratch = [&]() -> Program {
        if (split) {
          return enabled ? Program{0xed05007cu, 0x00020001u, 0} : Program{0xed050000u, 1, 0};
        }
        if (cdna) {
          return enabled ? Program{0xdc506000u, 0x017f0000u} : Program{0xdc504000u, 0x01000000u};
        }
        return enabled ? Program{0xdc510000u, 0x01fc0000u} : Program{0xdc510000u, 0x01000000u};
      }();
      const auto scratch_offset = program.size() * sizeof(uint32_t);
      program.insert(program.end(), scratch.begin(), scratch.end());
      const auto report = analyze(program, arch);
      ASSERT_FALSE(report.incomplete);
      ASSERT_EQ(report.diagnostics.size(), enabled ? 1u : 0u);
      if (enabled) {
        EXPECT_EQ(report.diagnostics[0].consumer_offset, scratch_offset);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
      }
      if (split) {
        Program lifetime = scratch;
        lifetime.push_back(v_mov(0, 2));
        const auto source_report = analyze(lifetime, arch, true);
        ASSERT_FALSE(source_report.incomplete);
        if (enabled) {
          ASSERT_FALSE(source_report.diagnostics.empty());
          EXPECT_EQ(source_report.diagnostics[0].access, WaitcheckAccess::Write);
        } else {
          EXPECT_TRUE(source_report.diagnostics.empty());
        }
      }
    }
  }
}

TEST(WaitcheckStream, VectorSkipStopsBeforeCountingSkippedMemory) {
  const Program program{0xe0501000u, 0x80000008u, 0xbf108081u, // load v0; s_setvskip 1, 0.
                        0xe0501000u, 0x80000208u, 0xbf108080u, // load v2; s_setvskip 0, 0.
                        0xbf8c0f71u, v_mov(1, 0)};             // vmcnt(1); consume v0.
  const auto report = analyze(program, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(report.incomplete);
  EXPECT_EQ(report.incomplete->offset, 8u);
  EXPECT_EQ(report.instructions_analyzed, 1u);
}

TEST(WaitcheckStream, CdnaLoadAddressDoesNotMakeItsNewResultReady) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    // global_load_dword v0, v0, s[0:1]; v_mov_b32 v1, v0.
    const auto report = analyze({0xdc508000u, 0, v_mov(1, 0)}, arch);
    EXPECT_FALSE(report.incomplete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  }
}

TEST(WaitcheckStream, AluSpacingDoesNotHideLaterMemoryDependencies) {
  const auto report =
      analyze({0xdc520000u, 8, 0xbf870001u, v_mov(1, 0)}, rocjitsu::IsaFamily::Rdna3);
  ASSERT_FALSE(report.incomplete);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].consumer_offset, 12u);
}

TEST(WaitcheckStream, ControlFlowBoundaryChecksKnownScalarOperands) {
  for (bool write : {false, true}) {
    for (bool waited : {false, true}) {
      // s_load_b64 s[0:1] or s[4:5], s[2:3], 0.
      Program program{write ? 0xf4002101u : 0xf4002001u, 0xf8000000u};
      if (waited) {
        program.push_back(0xbfc70000u); // s_wait_kmcnt 0.
      }
      // s_setpc_b64 s[0:1] or s_swappc_b64 s[4:5], s[0:1].
      const auto boundary = program.size() * sizeof(uint32_t);
      program.push_back(write ? 0xbe844900u : 0xbe804800u);
      const auto report = analyze(program);
      ASSERT_TRUE(report.incomplete);
      EXPECT_EQ(report.incomplete->offset, boundary);
      EXPECT_EQ(report.instructions_analyzed, waited ? 2u : 1u);
      ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u);
      if (!waited) {
        EXPECT_EQ(report.diagnostics[0].counter, amdgpu::WaitCounterKind::Km);
        EXPECT_EQ(report.diagnostics[0].consumer_offset, boundary);
        EXPECT_EQ(report.diagnostics[0].access,
                  write ? WaitcheckAccess::Write : WaitcheckAccess::Read);
      }
    }
  }
}

TEST(WaitcheckStream, RelativeRegisterOperandsAreIncomplete) {
  // Effective operands use m0 rather than the encoded base register alone.
  for (uint32_t relative : {0x7e00d101u, 0x7e028700u, 0x7e008501u, 0xbe804004u, 0xbe804104u,
                            0xbe804204u, 0xbe804304u}) {
    Program program{0xbefd0084u}; // s_mov_b32 m0, 4.
    load(program, 4);
    program.insert(program.end(), {relative, 0xbfb00000u});
    const auto report = analyze(program);
    ASSERT_TRUE(report.incomplete);
    EXPECT_EQ(report.incomplete->offset, 16u);
    EXPECT_EQ(report.instructions_analyzed, 2u);
    EXPECT_NE(report.incomplete->reason.find("relative-register"), std::string::npos);
  }
}

TEST(WaitcheckStream, ScalarMaskDestinationsFollowWaveWidth) {
  // Carry outputs (add/subtract/multiply-add), f32/f64 divide-scale and a VOP3
  // compare define s2 in Wave32 and s[2:3] in Wave64. Encodings checked with
  // LLVM's assembler.
  const std::array<std::array<uint32_t, 2>, 11> encodings{{{0xd7000200u, 0x02020501u},
                                                           {0xd7010200u, 0x02020501u},
                                                           {0xd7020200u, 0x02020501u},
                                                           {0xd5200200u, 0x00120501u},
                                                           {0xd5210200u, 0x00120501u},
                                                           {0xd5220200u, 0x00120501u},
                                                           {0xd6fc0200u, 0x040e0501u},
                                                           {0xd6fd0200u, 0x041a0902u},
                                                           {0xd6fe0200u, 0x040e0501u},
                                                           {0xd6ff0200u, 0x040e0501u},
                                                           {0xd44a0002u, 0x02020501u}}};
  for (const std::array<uint32_t, 2> &encoding : encodings) {
    for (uint32_t wave_size : {32u, 64u}) {
      for (uint32_t loaded : {2u, 3u}) {
        const auto report =
            analyze({0xf4000002u | (loaded << 6), 0xf8000000u, encoding[0], encoding[1]},
                    rocjitsu::IsaFamily::Rdna4, false, wave_size);
        ASSERT_FALSE(report.incomplete);
        const bool conflicts = wave_size == 64 || loaded == 2;
        ASSERT_EQ(report.diagnostics.size(), conflicts ? 1u : 0u);
        if (conflicts) {
          EXPECT_EQ(report.diagnostics[0].reg.index, loaded);
          EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
        }
      }
    }
  }
}

TEST(WaitcheckStream, Cdna5CompareDestinationIsOneSgprAtEitherWaveSize) {
  // gfx1250 decodes v_cmp_eq_u32_e64 s2, v1, v2 as s2 alone, so Wave64 (the
  // default options) must not widen it to s[2:3]. Encodings checked with LLVM's
  // assembler.
  for (uint32_t wave_size : {32u, 64u}) {
    for (uint32_t loaded : {2u, 3u}) {
      const auto report =
          analyze({0xf4000002u | (loaded << 6), 0xf8000000u, 0xd44a0002u, 0x00020501u},
                  rocjitsu::IsaFamily::Cdna5, false, wave_size);
      ASSERT_FALSE(report.incomplete);
      const bool conflicts = loaded == 2;
      ASSERT_EQ(report.diagnostics.size(), conflicts ? 1u : 0u);
      if (conflicts) {
        EXPECT_EQ(report.diagnostics[0].reg.index, loaded);
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Write);
      }
    }
  }
}

TEST(WaitcheckStream, LegacyMadScalarDestinationsFollowWaveWidth) {
  // RDNA3/3.5 use v_mad_{u64_u32,i64_i32}; RDNA4 adds _co to their names.
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint32_t opcode : {0xd6fe0200u, 0xd6ff0200u}) {
      for (uint32_t wave_size : {32u, 64u}) {
        for (uint32_t loaded : {2u, 3u}) {
          const auto report =
              analyze({0xf4000002u | (loaded << 6), 0xf8000000u, opcode, 0x040e0501u}, arch, false,
                      wave_size);
          ASSERT_FALSE(report.incomplete);
          EXPECT_EQ(report.diagnostics.size(), wave_size == 64 || loaded == 2 ? 1u : 0u);
        }
      }
    }
  }
}

TEST(WaitcheckStream, ScalarMaskSourcesFollowWaveWidth) {
  // src2 names s8 (s[8:9] in Wave64) as the v_cndmask_b32 selector and the
  // v_add_co_ci_u32 carry-in, but s[8:9] in either wave size as the 64-bit
  // addend of v_mad_co_u64_u32 (v_mad_u64_u32 on RDNA3/3.5). Encodings
  // checked with LLVM's disassembler.
  constexpr uint32_t kSources = 257u | (258u << 9) | (8u << 18); // v1, v2, s8.
  struct Case {
    uint32_t word0;
    bool wave_mask;
  };
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (const Case &tc :
         {Case{0xd5010000u, true}, Case{0xd5200200u, true}, Case{0xd6fe0200u, false}}) {
      for (uint32_t wave : {32u, 64u}) {
        for (uint32_t loaded : {8u, 9u}) {
          SCOPED_TRACE(testing::Message()
                       << std::hex << tc.word0 << std::dec << " wave" << wave << " s" << loaded);
          const auto report = analyze(
              {0xf4000002u | (loaded << 6), 0xf8000000u, tc.word0, kSources}, arch, false, wave);
          ASSERT_FALSE(report.incomplete);
          const bool reads = !tc.wave_mask || wave == 64 || loaded == 8;
          ASSERT_EQ(report.diagnostics.size(), reads ? 1u : 0u);
          if (reads) {
            EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccess::Read);
            EXPECT_EQ(report.diagnostics[0].reg.index, loaded);
          }
        }
      }
    }
  }
}

TEST(WaitcheckStream, EmptyStreamHasNoHazards) {
  const auto report = analyze({});
  EXPECT_FALSE(report.incomplete);
  EXPECT_TRUE(report.diagnostics.empty());
  EXPECT_EQ(report.instructions_analyzed, 0u);
}
} // namespace
} // namespace rocjitsu
