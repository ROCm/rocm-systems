// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file expert_wait_hazard_test.cpp
/// @brief gfx1250 VA_VDST and VM_VSRC dependencies in expert scheduling mode 2.

#include "compute_unit_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace rocjitsu::test {
namespace {
using namespace amdgpu;

constexpr uint16_t kVgpr = 256;
constexpr uint16_t kZero = 128;

std::vector<uint32_t> words_of(std::span<const uint32_t> words) {
  return {words.begin(), words.end()};
}
std::vector<uint32_t> v_mov(uint8_t vdst, uint16_t src0 = kZero) {
  return words_of(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = src0, .vdst = vdst}));
}
std::vector<uint32_t> v_exp(uint8_t vdst) {
  return words_of(cdna5::build_vop1(cdna5::kVExpF32Vop1, {.src0 = kZero, .vdst = vdst}));
}
std::vector<uint32_t> v_add(uint8_t vdst, uint8_t a, uint8_t b) {
  return words_of(cdna5::build_vop2(
      cdna5::kVAddNcU32Vop2, {.src0 = static_cast<uint16_t>(kVgpr + a), .vsrc1 = b, .vdst = vdst}));
}
// v_wmma_f32_16x16x128_fp8_fp8 v[64:71], v[0:15], v[B:B+15], v[64:71]
std::vector<uint32_t> wmma(uint8_t b = 16, uint8_t d = 64) {
  return words_of(cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p,
                                     {.vdst = d,
                                      .src0 = kVgpr,
                                      .src1 = static_cast<uint16_t>(kVgpr + b),
                                      .src2 = static_cast<uint16_t>(kVgpr + d),
                                      .opsel_hi = 3}));
}
std::vector<uint32_t> ds_store(uint8_t data) {
  return words_of(cdna5::build_vds(cdna5::kDsStoreB32Vds, {.addr = 0, .data0 = data}));
}
std::vector<uint32_t> ds_load(uint8_t vdst) {
  return words_of(cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 0, .vdst = vdst}));
}
std::vector<uint32_t> s_wait_alu(uint16_t simm16) {
  return words_of(cdna5::build_sopp(cdna5::kSWaitAluSopp, {.simm16 = simm16}));
}
std::vector<uint32_t> s_wait(uint16_t op, uint16_t threshold) {
  return words_of(cdna5::build_sopp(op, {.simm16 = threshold}));
}
// GLOBAL with a NULL SADDR takes a 64-bit address in v[0:1].
constexpr uint8_t kNullSgpr = 124;
std::vector<uint32_t> global_store(uint8_t data) {
  return words_of(cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                       {.saddr = kNullSgpr, .vsrc = data, .vaddr = 0}));
}
std::vector<uint32_t> global_load(uint8_t vdst) {
  return words_of(cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                       {.saddr = kNullSgpr, .vdst = vdst, .vaddr = 0}));
}
std::vector<uint32_t> flat_load(uint8_t vdst) {
  return words_of(
      cdna5::build_vflat(cdna5::kFlatLoadB32Vflat, {.saddr = kNullSgpr, .vdst = vdst, .vaddr = 0}));
}
// depctr_va_vdst(N) with every other dependency field left at "no wait".
constexpr uint16_t va_vdst(uint16_t n) { return static_cast<uint16_t>(n << 12 | 0x0fff); }
// depctr_vm_vsrc(N) with every other dependency field left at "no wait".
constexpr uint16_t vm_vsrc(uint16_t n) { return static_cast<uint16_t>(0xffe3 | n << 2); }

class ExpertWaitTest : public ::testing::Test {
protected:
  GpuMemory memory{"expert_wait_memory"};
  L2Cache l2{"expert_wait_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  Wavefront *wf = nullptr;
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);

  void setup(uint32_t dep_mode = 2, MemoryWaitDiagnostics setting = MemoryWaitDiagnostics::Warn,
             uint64_t entry = 0x1000) {
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.expert_wait_diagnostics = setting;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(initialize_compute_unit(cu, "expert_wait_cu", config, &memory, &l2));
    wf = cu->dispatch_wf(0, entry, 106, 256);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0xffffffffu);
    wf->set_wave_sched_mode_raw(dep_mode);
  }

  // VALUs and waits execute through the CU. A memory instruction's footprint
  // does not depend on its result, so it is only checked.
  void issue(const std::vector<uint32_t> &words) {
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    std::unique_ptr<Instruction> inst(std::move(decoded).value());
    if (inst->is_memory_op()) {
      cu->check_issue_hazards(*inst, *wf);
    } else {
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    }
    wf->pc += inst->size();
  }
  void repeat(const std::vector<uint32_t> &words, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
      ASSERT_NO_FATAL_FAILURE(issue(words));
    }
  }
  uint64_t hazards() const { return cu->expert_wait_diagnostic_count(); }
};

TEST_F(ExpertWaitTest, MemoryReadOfAValuResultNeedsAVaVdstWait) {
  struct Case {
    const char *name;
    uint32_t dep_mode;
    std::vector<uint32_t> between;
    uint64_t expected;
  };
  const std::array cases = {
      Case{"no wait", 2, {}, 1},
      Case{"va_vdst(0)", 2, s_wait_alu(va_vdst(0)), 0},
      Case{"s_wait_idle", 2, words_of(cdna5::build_sopp(cdna5::kSWaitIdleSopp)), 0},
      // Scalar instructions take no VA_VDST position.
      Case{"s_nop", 2, words_of(cdna5::build_sopp(cdna5::kSNopSopp, {.simm16 = 15})), 1},
      // Other modes keep the hardware interlock.
      Case{"DEP_MODE 0", 0, {}, 0},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    ASSERT_NO_FATAL_FAILURE(setup(c.dep_mode));
    ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
    if (!c.between.empty()) {
      ASSERT_NO_FATAL_FAILURE(issue(c.between));
    }
    ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
    EXPECT_EQ(hazards(), c.expected);
  }
}

TEST_F(ExpertWaitTest, YoungerValusOfTheSamePipeAllowANonzeroWait) {
  for (uint16_t threshold : {3, 4}) {
    SCOPED_TRACE(threshold);
    ASSERT_NO_FATAL_FAILURE(setup());
    testing::internal::CaptureStderr();
    ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
    ASSERT_NO_FATAL_FAILURE(repeat(v_mov(5), 3));
    ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(va_vdst(threshold))));
    ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(hazards(), threshold == 3 ? 0u : 1u);
    if (threshold == 4) {
      EXPECT_NE(log.find("pc=0x1014: memory read of v4, written by the VALU at pc=0x1000, "
                         "which can still be in flight with DEP_MODE=2. 3 VA_VDST positions "
                         "issued since, 3 known to complete after it; s_wait_alu "
                         "depctr_va_vdst(3) is required."),
                std::string::npos)
          << log;
    }
  }
}

TEST_F(ExpertWaitTest, OnlyOrderedXdlIssuesProveAnOlderTranscendentalComplete) {
  // Core VALUs can complete before an older transcendental. A WMMA writing
  // eight VGPRs completes after every older VALU.
  for (bool ordered : {false, true}) {
    SCOPED_TRACE(ordered);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(v_exp(4)));
    ASSERT_NO_FATAL_FAILURE(repeat(v_mov(5), 3));
    if (ordered) {
      ASSERT_NO_FATAL_FAILURE(issue(wmma()));
    }
    ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(va_vdst(1))));
    ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
    EXPECT_EQ(hazards(), ordered ? 0u : 1u);
  }
}

TEST_F(ExpertWaitTest, DependenciesLeftWithoutAnyWaitAreReportedSeparately) {
  ASSERT_NO_FATAL_FAILURE(setup());
  testing::internal::CaptureStderr();
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
  // More younger positions than the largest encodable threshold.
  ASSERT_NO_FATAL_FAILURE(repeat(v_mov(5), 15));
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(hazards(), 1u);
  EXPECT_NE(log.find("15 VA_VDST positions issued since, 15 known to complete after it; no "
                     "s_wait_alu depctr_va_vdst wait follows it, and any would prove it."),
            std::string::npos)
      << log;
}

TEST_F(ExpertWaitTest, ValuOverwriteOfAnUnreadMemorySourceNeedsAVmVsrcWait) {
  struct Case {
    const char *name;
    uint32_t dep_mode;
    std::vector<uint32_t> between;
    uint64_t expected;
  };
  const std::array cases = {
      Case{"no wait", 2, {}, 1},
      Case{"vm_vsrc(0)", 2, s_wait_alu(vm_vsrc(0)), 0},
      // A completed LDS store has read its data.
      Case{"dscnt(0)", 2, s_wait(cdna5::kSWaitDscntSopp, 0), 0},
      Case{"loadcnt(0)", 2, s_wait(cdna5::kSWaitLoadcntSopp, 0), 1},
      Case{"DEP_MODE 0", 0, {}, 0},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    ASSERT_NO_FATAL_FAILURE(setup(c.dep_mode));
    ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
    if (!c.between.empty()) {
      ASSERT_NO_FATAL_FAILURE(issue(c.between));
    }
    ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
    EXPECT_EQ(hazards(), c.expected);
  }
}

TEST_F(ExpertWaitTest, YoungerInstructionsOfTheSameGroupAllowANonzeroVmVsrcWait) {
  for (uint16_t threshold : {2, 3}) {
    SCOPED_TRACE(threshold);
    ASSERT_NO_FATAL_FAILURE(setup());
    testing::internal::CaptureStderr();
    ASSERT_NO_FATAL_FAILURE(issue(global_store(4)));
    ASSERT_NO_FATAL_FAILURE(repeat(global_store(5), 2));
    // LDS instructions read their sources in a separate order.
    ASSERT_NO_FATAL_FAILURE(repeat(ds_store(6), 3));
    ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(vm_vsrc(threshold))));
    ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(hazards(), threshold == 2 ? 0u : 1u);
    if (threshold == 3) {
      EXPECT_NE(log.find("VALU overwrite of v4, read by the memory instruction at pc=0x1000, "
                         "which may not have read it yet with DEP_MODE=2. 2 younger "
                         "instructions of its VM_VSRC ordering group issued since; s_wait_alu "
                         "depctr_vm_vsrc(2) is required."),
                std::string::npos)
          << log;
    }
  }
}

TEST_F(ExpertWaitTest, MemoryOverwritesOfAnUnreadSourceNeedAVmVsrcWait) {
  struct Case {
    const char *name;
    std::vector<uint32_t> reader;
    std::vector<uint32_t> writer;
  };
  // Both groups, and FLAT in both, are checked: nothing documents that a younger
  // instruction of the same group writes only after the older one has read.
  const std::array cases = {
      Case{"VMEM reads, LDS writes", global_store(4), ds_load(4)},
      Case{"LDS reads, VMEM writes", ds_store(4), global_load(4)},
      Case{"VMEM reads, VMEM writes", global_store(4), global_load(4)},
      Case{"LDS reads, LDS writes", ds_store(4), ds_load(4)},
      Case{"LDS reads, FLAT writes", ds_store(4), flat_load(4)},
      Case{"VMEM reads, FLAT writes", global_store(4), flat_load(4)},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(c.reader));
    ASSERT_NO_FATAL_FAILURE(issue(c.writer));
    EXPECT_EQ(hazards(), 1u);
  }
  // A same-group writer takes its own position after the wait, so it cannot count.
  for (uint16_t threshold : {1, 2}) {
    SCOPED_TRACE(threshold);
    ASSERT_NO_FATAL_FAILURE(setup());
    testing::internal::CaptureStderr();
    ASSERT_NO_FATAL_FAILURE(issue(global_store(4)));
    ASSERT_NO_FATAL_FAILURE(issue(global_store(5)));
    ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(vm_vsrc(threshold))));
    ASSERT_NO_FATAL_FAILURE(issue(global_load(4)));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(hazards(), threshold == 1 ? 0u : 1u);
    if (threshold == 2) {
      EXPECT_NE(log.find("memory overwrite of v4, read by the memory instruction at pc=0x1000, "
                         "which may not have read it yet with DEP_MODE=2. 1 younger "
                         "instruction of its VM_VSRC ordering group issued since; s_wait_alu "
                         "depctr_vm_vsrc(1) is required."),
                std::string::npos)
          << log;
    }
  }
  // A completed store has read its data, but a load wait proves nothing about it.
  for (const uint16_t op : {cdna5::kSWaitStorecntSopp, cdna5::kSWaitLoadcntSopp}) {
    SCOPED_TRACE(op);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(global_store(4)));
    ASSERT_NO_FATAL_FAILURE(issue(s_wait(op, 0)));
    ASSERT_NO_FATAL_FAILURE(issue(ds_load(4)));
    EXPECT_EQ(hazards(), op == cdna5::kSWaitStorecntSopp ? 0u : 1u);
  }
}

TEST_F(ExpertWaitTest, MemoryInstructionsWithoutActiveLanesReadNoSources) {
  ASSERT_NO_FATAL_FAILURE(setup());
  wf->set_exec(0);
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
  wf->set_exec(0xffffffffu);
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
  EXPECT_EQ(hazards(), 0u);
  // It still takes a position that proves an older source read.
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(5)));
  wf->set_exec(0);
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(6)));
  wf->set_exec(0xffffffffu);
  ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(vm_vsrc(1))));
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(5)));
  EXPECT_EQ(hazards(), 0u);
}

TEST_F(ExpertWaitTest, PrefetchesTakeVmVsrcPositionsInTheirGroups) {
  // A FLAT prefetch belongs to the LDS group too; a global prefetch does not.
  const auto flat_prefetch =
      words_of(cdna5::build_vflat(cdna5::kFlatPrefetchB8Vflat, {.saddr = kNullSgpr, .vaddr = 0}));
  const auto global_prefetch = words_of(
      cdna5::build_vglobal(cdna5::kGlobalPrefetchB8Vglobal, {.saddr = kNullSgpr, .vaddr = 0}));
  for (const auto &[prefetch, expected] :
       {std::pair{flat_prefetch, 0u}, std::pair{global_prefetch, 1u}}) {
    SCOPED_TRACE(expected);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
    ASSERT_NO_FATAL_FAILURE(issue(prefetch));
    ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(vm_vsrc(1))));
    ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
    EXPECT_EQ(hazards(), expected);
  }
  // A prefetch address only affects performance, so it is never checked.
  ASSERT_NO_FATAL_FAILURE(setup());
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(0)));
  ASSERT_NO_FATAL_FAILURE(issue(global_prefetch));
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(1)));
  EXPECT_EQ(hazards(), 0u);
}

TEST_F(ExpertWaitTest, MemoryOverwritesOfValuSourcesAndResultsNeedAWait) {
  struct Case {
    const char *name;
    std::vector<uint32_t> producer;
    uint8_t overwritten;
  };
  const std::array cases = {
      Case{"WAR on a WMMA B source", wmma(), 31},
      Case{"WAR on a VALU source", v_add(6, 7, 8), 8},
      Case{"WAW on a VALU result", v_mov(4), 4},
  };
  for (const auto &c : cases) {
    for (bool wait : {false, true}) {
      SCOPED_TRACE(std::string(c.name) + (wait ? " with va_vdst(0)" : ""));
      ASSERT_NO_FATAL_FAILURE(setup());
      ASSERT_NO_FATAL_FAILURE(issue(c.producer));
      if (wait) {
        ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(va_vdst(0))));
      }
      ASSERT_NO_FATAL_FAILURE(issue(ds_load(c.overwritten)));
      EXPECT_EQ(hazards(), wait ? 0u : 1u);
    }
  }
}

TEST_F(ExpertWaitTest, ValuConsumersAndEmptyExecValusAreNotChecked) {
  ASSERT_NO_FATAL_FAILURE(setup());
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
  ASSERT_NO_FATAL_FAILURE(issue(v_add(6, 4, 4)));
  EXPECT_EQ(hazards(), 0u);
  // A skipped VALU neither writes v9 nor fills the position v4 needs.
  ASSERT_NO_FATAL_FAILURE(setup());
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
  wf->set_exec(0);
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(9)));
  wf->set_exec(0xffffffffu);
  ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(va_vdst(1))));
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(9)));
  EXPECT_EQ(hazards(), 0u);
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
  EXPECT_EQ(hazards(), 1u);
}

TEST_F(ExpertWaitTest, LoopBackedgeCarriesAWmmaSourceIntoTheNextLoad) {
  // A reduced software-pipelined loop: the head waits for VA_VDST <= 12 and
  // refills B, which the WMMA at the end of the previous iteration read.
  for (uint16_t head : {12, 0}) {
    SCOPED_TRACE(head);
    ASSERT_NO_FATAL_FAILURE(setup());
    for (int iteration = 0; iteration < 2; ++iteration) {
      wf->pc = 0x1000;
      ASSERT_NO_FATAL_FAILURE(issue(s_wait_alu(va_vdst(head))));
      ASSERT_NO_FATAL_FAILURE(issue(ds_load(31)));
      ASSERT_NO_FATAL_FAILURE(issue(wmma()));
      // The first traversal has no older WMMA.
      EXPECT_EQ(hazards(), iteration == 1 && head == 12 ? 1u : 0u);
    }
  }
}

TEST_F(ExpertWaitTest, OffByDefault) {
  ASSERT_NO_FATAL_FAILURE(setup(2, MemoryWaitDiagnostics::Off));
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(4)));
  ASSERT_NO_FATAL_FAILURE(issue(ds_store(4)));
  EXPECT_EQ(hazards(), 0u);
  ComputeUnitCore::Config defaults{};
  EXPECT_EQ(defaults.expert_wait_diagnostics, MemoryWaitDiagnostics::Off);
}

TEST_F(ExpertWaitTest, IssuedProgramSeesEachValuAndWaitOnce) {
  constexpr uint64_t pc = 0x200000;
  l2.set_backing_memory(&memory);
  for (uint16_t threshold : {1, 2}) {
    SCOPED_TRACE(threshold);
    ASSERT_NO_FATAL_FAILURE(setup(2, MemoryWaitDiagnostics::Warn, pc));
    std::vector<uint32_t> program;
    for (const auto &words : {v_mov(4), v_mov(5), s_wait_alu(va_vdst(threshold)), ds_store(4)}) {
      program.insert(program.end(), words.begin(), words.end());
    }
    for (size_t i = 0; i < program.size(); ++i) {
      memory.write32(pc + 4 * i, program[i]);
    }
    const uint64_t end = pc + 4 * program.size();
    memory.write32(end, cdna5::build_sopp(cdna5::kSBranchSopp, {.simm16 = 0xffff})[0]);
    for (int steps = 0; wf->pc < end && steps != 64; ++steps) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, end);
    EXPECT_EQ(hazards(), threshold == 1 ? 0u : 1u);
  }
}

} // namespace
} // namespace rocjitsu::test
