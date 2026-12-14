// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file dbi_spill_sim_test.cpp
/// @brief Simulator end-to-end for DBI VGPR and SGPR register spilling on CDNA3
/// (gfx942, wave64), CDNA4 (gfx950, wave64), and RDNA4 (gfx1200, wave32).
///
/// The static InstrumentorProbeSpill.* tests (tests/patch/instrumentor_test.cpp)
/// prove the patched ELF *contains* the scratch store/load/wait bracket and the
/// bumped descriptor. This test proves the spill is *correct at runtime*: it
/// patches a kernel so a probe clobbers a register that is live across the anchor,
/// executes the patched kernel in the rocjitsu simulator, and confirms the live
/// value survives the probe call (i.e. it was saved to scratch and restored).
///
/// This test runs entirely in the simulator, so it exercises the spill path on any
/// host. A wavefront frees its register file at s_endpgm, so the final register
/// state is read from a HaltSnapshotPlugin captured at halt.
///
/// VGPR kernel (entry at .text offset 0):
///   v_mov_b32 v2, K   ; offset 0: sentinel into v2
///   v_mov_b32 v3, v2  ; offset 4: ANCHOR -- reads v2 into v3 (v2 live here)
///   s_endpgm          ; offset 8
/// Probe: { v_mov_b32 v2, 0 ; s_setpc_b64 s[30:31] } clobbers v2.
/// With a correct spill: v2 is saved before the probe and restored after, so the
/// relocated `v_mov v3, v2` copies K into v3. Read v3 back: it must equal K.
///
/// The SGPR case mirrors this with a live s8 (clobbered by the probe) copied into
/// v3 after the probe returns; the spill bridges the scalar through a VGPR via
/// v_writelane/v_readlane. Read v3 back: it must equal K.

#include "../amdhsa_metadata_test_util.h"
#include "../dbi_test_util.h"
#include "dbi_sim.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/spill_builders.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

using test::kAccReadV3A0Hi;
using test::kAccReadV3A0Lo;
using test::kAccReadV7A0Hi;
using test::kAccReadV7A0Lo;
using test::kAccWriteA0ZeroHi;
using test::kAccWriteA0ZeroLo;
using test::kMovS8Zero;
using test::kMovS9Zero;
using test::kMovV2Zero;
using test::kMovV3S8;
using test::kMovV3V2;
using test::kMovV4S9;
using test::kMovV5V2;
using test::kMovV6S8;

constexpr uint32_t kSentinel = 7;  // Inline-const value placed into the spilled reg (1..64).
constexpr uint32_t kSentinel2 = 9; // Distinct value for a second reg, to catch swapped restores.

// v_add_u32 (gfx9) / v_add_nc_u32 (gfx11) vdst, src0, v{vsrc1}: a VOP2 that reads two
// operands and writes one VGPR. src0 is the 9-bit VOP2 src field (VGPR = 256 + index, SGPR
// = index); vsrc1 and vdst are VGPR indices. Reading a register as a source keeps it live
// across the anchor without clobbering it -- used to pin many registers live at once.
util::FailureOr<uint32_t> build_v_add_u32(uint16_t vdst, uint16_t src0, uint16_t vsrc1,
                                          rocjitsu::IsaFamily arch,
                                          util::DiagnosticEmitter emit_error = {}) {
  const uint8_t d = static_cast<uint8_t>(vdst);
  const uint8_t s1 = static_cast<uint8_t>(vsrc1);
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::build_vop2(cdna3::kVAddU32Vop2, {.src0 = src0, .vsrc1 = s1, .vdst = d})[0];
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::build_vop2(cdna4::kVAddU32Vop2, {.src0 = src0, .vsrc1 = s1, .vdst = d})[0];
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = src0, .vsrc1 = s1, .vdst = d})[0];
  default:
    return emit_error.emit() << "Unimplemented instruction: v_add_u32 for target architecture";
  }
}

TEST(DbiSpillBuilders, UnsupportedArchitectureReturnsFailure) {
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(
      build_v_add_u32(1, 256, 1, rocjitsu::IsaFamily::Invalid, diagnostic.emitter()).failed());
  EXPECT_EQ(diagnostic.message(), "Unimplemented instruction: v_add_u32 for target architecture");
}

// VGPR / SGPR spill, executed on CDNA3 (gfx942, wave64), CDNA4 (gfx950, wave64),
// and RDNA4 (gfx1200, wave32). The arches share one base fixture each; the
// DbiCdna3*/DbiCdna4*/DbiRdna4* fixtures are thin wrappers selecting the arch config.

// Per-arch knobs for a spill sim fixture: the sim/config arch string, the code
// arch (for builders), the ELF machine flag, and the wavefront size.
struct SpillSimArch {
  const char *sim_arch;
  rocjitsu::IsaFamily arch;
  uint32_t e_flags;
  uint32_t wave_size;
};

inline constexpr SpillSimArch kCdna3SpillArch{"cdna3", rocjitsu::IsaFamily::Cdna3,
                                              EF_AMDGPU_MACH_AMDGCN_GFX942, /*wave_size=*/64};
inline constexpr SpillSimArch kCdna4SpillArch{"cdna4", rocjitsu::IsaFamily::Cdna4,
                                              EF_AMDGPU_MACH_AMDGCN_GFX950, /*wave_size=*/64};
inline constexpr SpillSimArch kRdna4SpillArch{"rdna4", rocjitsu::IsaFamily::Rdna4,
                                              EF_AMDGPU_MACH_AMDGCN_GFX1200, /*wave_size=*/32};

// Patches a kernel with a probe that clobbers the live VGPR v2, forcing a spill,
// then runs it. Arch-parameterized; SpilledVgprSurvives/MissingRestore bodies are
// shared helpers so the per-arch fixtures below stay thin.
class DbiVgprSpillSimBase : public ::testing::Test {
protected:
  explicit DbiVgprSpillSimBase(const SpillSimArch &a) : a_(a) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_54 = build_s_endpgm(a_.arch);
    ASSERT_TRUE(maybe_s_endpgm_54.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_54.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_53 = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_53.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_53.value();
    // v_mov v2, K ; v_mov v3, v2 (ANCHOR at offset 4, v2 live) ; s_endpgm.
    auto target = test::make_amdgpu_kernel_elf(
        {test::make_mov_vgpr_inline(2, kSentinel), kMovV3V2, endpgm}, /*private_bytes=*/64,
        test::kCallableProbeGranulatedSgprCount, a_.e_flags);
    target = test::with_descriptor_metadata(target, a_.arch);
    auto probe = test::make_amdgpu_probe_elf("rj_test_probe", {kMovV2Zero, setpc}, a_.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 4; // v_mov_b32 v3, v2 -> reads v2 (v2 live at the anchor).
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
  }

  // The spilled VGPR survives the clobbering probe: v3 (a copy of the restored v2,
  // made after the probe returns) equals the sentinel on every active lane, and
  // the descriptor scratch grew (64 -> 68) to hold the per-lane slot.
  void expect_spilled_vgpr_survives() {
    EXPECT_EQ(patched_scratch_, 68u) << "descriptor scratch must grow to cover the spill slot";
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3 =
        sim.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3.size(), a_.wave_size) << "kernel did not run to completion (no dispatched wave)";
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3[lane], kSentinel)
          << "lane " << lane << ": v2 was not restored after the probe clobbered it";
    }
  }

  // Negative control: prove the *restore* preserves the value. Nop the epilogue
  // scratch/VSCRATCH load so v2 stays clobbered (0) and v3 reads 0; then confirm
  // the intact text restores it.
  void expect_missing_restore_clobbers_vgpr() {
    const util::FailureOr<std::vector<uint32_t>> maybe_load =
        build_scratch_load_dword(2, 64, a_.arch);
    ASSERT_TRUE(maybe_load.succeeded());
    const std::vector<uint32_t> &load = maybe_load.value();
    util::FailureOr<uint32_t> maybe_s_nop_52 = build_s_nop(0, a_.arch);
    ASSERT_TRUE(maybe_s_nop_52.succeeded());
    const uint32_t nop = maybe_s_nop_52.value();

    std::vector<uint32_t> sabotaged = patched_text_;
    auto it = std::ranges::search(sabotaged, load).begin();
    ASSERT_NE(it, sabotaged.end()) << "epilogue scratch load (the restore) not found";
    for (size_t i = 0; i < load.size(); ++i) {
      *(it + static_cast<std::ptrdiff_t>(i)) = nop;
    }

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3_broken =
        broken.run_and_read_vgpr(sabotaged, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3_broken.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3_broken[lane], 0u)
          << "lane " << lane << ": without the restore, v3 should read the clobbered 0";
    }

    test::DbiSim intact;
    ASSERT_NO_FATAL_FAILURE(intact.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3_intact =
        intact.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3_intact.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3_intact[lane], kSentinel)
          << "lane " << lane << ": intact restore should recover v2";
    }
  }

  SpillSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3VgprSpillSimFixture : public DbiVgprSpillSimBase {
protected:
  DbiCdna3VgprSpillSimFixture() : DbiVgprSpillSimBase(kCdna3SpillArch) {}
};
class DbiCdna4VgprSpillSimFixture : public DbiVgprSpillSimBase {
protected:
  DbiCdna4VgprSpillSimFixture() : DbiVgprSpillSimBase(kCdna4SpillArch) {}
};
class DbiRdna4VgprSpillSimFixture : public DbiVgprSpillSimBase {
protected:
  DbiRdna4VgprSpillSimFixture() : DbiVgprSpillSimBase(kRdna4SpillArch) {}
};

TEST_F(DbiCdna3VgprSpillSimFixture, SpilledVgprSurvivesClobberingProbe) {
  expect_spilled_vgpr_survives();
}
TEST_F(DbiCdna3VgprSpillSimFixture, MissingRestoreLeavesVgprClobbered) {
  expect_missing_restore_clobbers_vgpr();
}
TEST_F(DbiCdna4VgprSpillSimFixture, SpilledVgprSurvivesClobberingProbe) {
  expect_spilled_vgpr_survives();
}
TEST_F(DbiCdna4VgprSpillSimFixture, MissingRestoreLeavesVgprClobbered) {
  expect_missing_restore_clobbers_vgpr();
}
TEST_F(DbiRdna4VgprSpillSimFixture, SpilledVgprSurvivesClobberingProbe) {
  expect_spilled_vgpr_survives();
}
TEST_F(DbiRdna4VgprSpillSimFixture, MissingRestoreLeavesVgprClobbered) {
  expect_missing_restore_clobbers_vgpr();
}

// SGPR spill (bridged through a VGPR), on CDNA3, CDNA4, and RDNA4.

constexpr uint16_t kSpilledSgpr = 8;

// Patches a kernel with a probe that clobbers the live SGPR s8, forcing an SGPR
// spill (v_writelane -> scratch -> v_readlane through a bridge VGPR). Arch config
// as in DbiVgprSpillSimBase; the DbiCdna4*/DbiRdna4* wrappers select it.
class DbiSgprSpillSimBase : public ::testing::Test {
protected:
  explicit DbiSgprSpillSimBase(const SpillSimArch &a) : a_(a) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_51 = build_s_endpgm(a_.arch);
    ASSERT_TRUE(maybe_s_endpgm_51.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_51.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_50 = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_50.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_50.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_49 =
        build_s_mov_b32(kSpilledSgpr, static_cast<uint16_t>(128 + kSentinel), a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_49.succeeded());
    const uint32_t mov_s8_k = maybe_s_mov_b32_49.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_48 = build_s_mov_b32(kSpilledSgpr, 128, a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_48.succeeded());
    const uint32_t mov_s8_0 = maybe_s_mov_b32_48.value();
    // s_mov s8, K ; v_mov v3, s8 (ANCHOR at offset 4, s8 live) ; s_endpgm.
    auto target = test::make_amdgpu_kernel_elf({mov_s8_k, kMovV3S8, endpgm}, /*private_bytes=*/64,
                                               test::kCallableProbeGranulatedSgprCount, a_.e_flags);
    target = test::with_descriptor_metadata(target, a_.arch);
    auto probe = test::make_amdgpu_probe_elf("rj_test_probe", {mov_s8_0, setpc}, a_.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 4; // v_mov_b32 v3, s8 -> reads s8 (s8 live at the anchor).
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
  }

  // The spilled SGPR survives the clobbering probe: v3 (a copy of the restored s8,
  // made after the probe returns) equals the sentinel on every active lane.
  void expect_spilled_sgpr_survives() {
    EXPECT_EQ(patched_scratch_, 68u) << "descriptor scratch must grow to cover the spill slot";
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3 =
        sim.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3.size(), a_.wave_size) << "kernel did not run to completion (no dispatched wave)";
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3[lane], kSentinel)
          << "lane " << lane << ": s8 was not restored after the probe clobbered it";
    }
  }

  // Negative control: nop the epilogue v_readlane (the scalar restore) so s8 stays
  // clobbered (0) and v3 reads 0; then confirm the intact text restores it.
  void expect_missing_readlane_clobbers_sgpr() {
    const util::FailureOr<std::array<uint32_t, 2>> maybe_readlane =
        build_v_readlane_b32(kSpilledSgpr, /*bridge=*/0, /*lane=*/0, a_.arch);
    ASSERT_TRUE(maybe_readlane.succeeded());
    const std::array<uint32_t, 2> readlane = maybe_readlane.value();
    util::FailureOr<uint32_t> maybe_s_nop_47 = build_s_nop(0, a_.arch);
    ASSERT_TRUE(maybe_s_nop_47.succeeded());
    const uint32_t nop = maybe_s_nop_47.value();

    std::vector<uint32_t> sabotaged = patched_text_;
    auto it = std::ranges::search(sabotaged, readlane).begin();
    ASSERT_NE(it, sabotaged.end()) << "epilogue v_readlane (the scalar restore) not found";
    for (size_t i = 0; i < readlane.size(); ++i) {
      *(it + static_cast<std::ptrdiff_t>(i)) = nop;
    }

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3_broken =
        broken.run_and_read_vgpr(sabotaged, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3_broken.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3_broken[lane], 0u)
          << "lane " << lane << ": without the readlane, v3 should read the clobbered 0";
    }

    test::DbiSim intact;
    ASSERT_NO_FATAL_FAILURE(intact.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3_intact =
        intact.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3_intact.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3_intact[lane], kSentinel)
          << "lane " << lane << ": intact restore should recover s8";
    }
  }

  SpillSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3SgprSpillSimFixture : public DbiSgprSpillSimBase {
protected:
  DbiCdna3SgprSpillSimFixture() : DbiSgprSpillSimBase(kCdna3SpillArch) {}
};
class DbiCdna4SgprSpillSimFixture : public DbiSgprSpillSimBase {
protected:
  DbiCdna4SgprSpillSimFixture() : DbiSgprSpillSimBase(kCdna4SpillArch) {}
};
class DbiRdna4SgprSpillSimFixture : public DbiSgprSpillSimBase {
protected:
  DbiRdna4SgprSpillSimFixture() : DbiSgprSpillSimBase(kRdna4SpillArch) {}
};

TEST_F(DbiCdna3SgprSpillSimFixture, SpilledSgprSurvivesClobberingProbe) {
  expect_spilled_sgpr_survives();
}
TEST_F(DbiCdna3SgprSpillSimFixture, MissingReadlaneLeavesSgprClobbered) {
  expect_missing_readlane_clobbers_sgpr();
}
TEST_F(DbiCdna4SgprSpillSimFixture, SpilledSgprSurvivesClobberingProbe) {
  expect_spilled_sgpr_survives();
}
TEST_F(DbiCdna4SgprSpillSimFixture, MissingReadlaneLeavesSgprClobbered) {
  expect_missing_readlane_clobbers_sgpr();
}
TEST_F(DbiRdna4SgprSpillSimFixture, SpilledSgprSurvivesClobberingProbe) {
  expect_spilled_sgpr_survives();
}
TEST_F(DbiRdna4SgprSpillSimFixture, MissingReadlaneLeavesSgprClobbered) {
  expect_missing_readlane_clobbers_sgpr();
}

// Two live+clobbered SGPRs spilled through one shared bridge VGPR, on CDNA3/CDNA4/
// RDNA4. Runtime counterpart of the static SpillsMultipleLiveClobberedSgprs: it
// asserts both restored scalar values survive, not just that the words were emitted.

constexpr uint16_t kSpilledSgprHi = 9;

class DbiTwoSgprSpillSimBase : public ::testing::Test {
protected:
  explicit DbiTwoSgprSpillSimBase(const SpillSimArch &a) : a_(a) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_46 = build_s_endpgm(a_.arch);
    ASSERT_TRUE(maybe_s_endpgm_46.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_46.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_45 = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_45.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_45.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_44 =
        build_s_mov_b32(kSpilledSgpr, static_cast<uint16_t>(128 + kSentinel), a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_44.succeeded());
    const uint32_t mov_s8_k = maybe_s_mov_b32_44.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_43 =
        build_s_mov_b32(kSpilledSgprHi, static_cast<uint16_t>(128 + kSentinel2), a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_43.succeeded());
    const uint32_t mov_s9_k = maybe_s_mov_b32_43.value();
    // s_mov s8,K1 ; s_mov s9,K2 ; v_mov v3,s8 (ANCHOR at offset 8: reads s8, s9 read
    // next -> both live) ; v_mov v4,s9 ; s_endpgm.
    auto target = test::make_amdgpu_kernel_elf({mov_s8_k, mov_s9_k, kMovV3S8, kMovV4S9, endpgm},
                                               /*private_bytes=*/64,
                                               test::kCallableProbeGranulatedSgprCount, a_.e_flags);
    target = test::with_descriptor_metadata(target, a_.arch);
    auto probe =
        test::make_amdgpu_probe_elf("rj_test_probe", {kMovS8Zero, kMovS9Zero, setpc}, a_.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 8; // v_mov v3, s8 -> reads s8; v_mov v4, s9 next -> s9 also live.
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
  }

  // Both SGPRs survive the clobbering probe through the one shared bridge: v3
  // (restored s8) reads kSentinel and v4 (restored s9) reads kSentinel2 on every
  // lane; the distinct sentinels also catch a swapped restore. v3 and v4 come from
  // two deterministic runs (identical code -> identical register file), mirroring the
  // two-instance pattern the controls above use.
  void expect_both_sgprs_survive() {
    EXPECT_EQ(patched_scratch_, 72u) << "descriptor scratch must grow to cover both spill slots";

    test::DbiSim sim_s8;
    ASSERT_NO_FATAL_FAILURE(sim_s8.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3 =
        sim_s8.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    test::DbiSim sim_s9;
    ASSERT_NO_FATAL_FAILURE(sim_s9.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v4 =
        sim_s9.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/4);
    ASSERT_EQ(v3.size(), a_.wave_size) << "kernel did not run to completion (no dispatched wave)";
    ASSERT_EQ(v4.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3[lane], kSentinel) << "lane " << lane << ": s8 was not restored";
      EXPECT_EQ(v4[lane], kSentinel2) << "lane " << lane << ": s9 was not restored";
    }
  }

  SpillSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3TwoSgprSpillSimFixture : public DbiTwoSgprSpillSimBase {
protected:
  DbiCdna3TwoSgprSpillSimFixture() : DbiTwoSgprSpillSimBase(kCdna3SpillArch) {}
};
class DbiCdna4TwoSgprSpillSimFixture : public DbiTwoSgprSpillSimBase {
protected:
  DbiCdna4TwoSgprSpillSimFixture() : DbiTwoSgprSpillSimBase(kCdna4SpillArch) {}
};
class DbiRdna4TwoSgprSpillSimFixture : public DbiTwoSgprSpillSimBase {
protected:
  DbiRdna4TwoSgprSpillSimFixture() : DbiTwoSgprSpillSimBase(kRdna4SpillArch) {}
};

TEST_F(DbiCdna3TwoSgprSpillSimFixture, BothSpilledSgprsSurviveClobberingProbe) {
  expect_both_sgprs_survive();
}
TEST_F(DbiCdna4TwoSgprSpillSimFixture, BothSpilledSgprsSurviveClobberingProbe) {
  expect_both_sgprs_survive();
}
TEST_F(DbiRdna4TwoSgprSpillSimFixture, BothSpilledSgprsSurviveClobberingProbe) {
  expect_both_sgprs_survive();
}

//==============================================================================
// AccVGPR (AGPR) spill, on CDNA3 and CDNA4. AGPRs are CDNA-only, so there is no
// RDNA4 variant. The spill is direct (scratch store/load with the FLAT acc bit,
// no bridge VGPR), unlike the SGPR path.
//==============================================================================

// Patches a kernel with a probe that clobbers the live AGPR acc0, forcing an
// AccVGPR spill (acc=1 scratch store -> acc=1 scratch load). Arch config as in
// DbiVgprSpillSimBase; the DbiCdna3*/DbiCdna4* wrappers select it.
class DbiAccVgprSpillSimBase : public ::testing::Test {
protected:
  explicit DbiAccVgprSpillSimBase(const SpillSimArch &a) : a_(a) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_42 = build_s_endpgm(a_.arch);
    ASSERT_TRUE(maybe_s_endpgm_42.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_42.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_41 = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_41.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_41.value();
    // v_accvgpr_write a0, K ; v_accvgpr_read v3, a0 (ANCHOR at offset 8, acc0
    // live) ; s_endpgm. The read copies restored acc0 into v3 for observability.
    auto target = test::make_amdgpu_kernel_elf(
        {kAccWriteA0ZeroLo, test::make_accvgpr_write_a0_inline_hi(kSentinel), kAccReadV3A0Lo,
         kAccReadV3A0Hi, endpgm},
        /*private_bytes=*/64, test::kCallableProbeGranulatedSgprCount, a_.e_flags);
    target = test::with_descriptor_metadata(target, a_.arch);
    auto probe = test::make_amdgpu_probe_elf(
        "rj_test_probe", {kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc}, a_.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 8; // v_accvgpr_read v3, a0 -> reads acc0 (acc0 live at the anchor).
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
  }

  // The spilled AGPR survives the clobbering probe: v3 (a copy of the restored
  // acc0, read after the probe returns) equals the sentinel on every active lane,
  // and the descriptor scratch grew (64 -> 68) to hold the per-lane slot.
  void expect_spilled_accvgpr_survives() {
    EXPECT_EQ(patched_scratch_, 68u) << "descriptor scratch must grow to cover the spill slot";
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3 =
        sim.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3.size(), a_.wave_size) << "kernel did not run to completion (no dispatched wave)";
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3[lane], kSentinel)
          << "lane " << lane << ": acc0 was not restored after the probe clobbered it";
    }
  }

  // Negative control: nop the epilogue acc=1 scratch load (the AGPR restore) so
  // acc0 stays clobbered (0) and v3 reads 0; then confirm the intact text
  // restores it.
  void expect_missing_restore_clobbers_accvgpr() {
    const util::FailureOr<std::vector<uint32_t>> maybe_load =
        build_scratch_load_dword(/*acc0=*/0, 64, a_.arch, nullptr, /*acc=*/true);
    ASSERT_TRUE(maybe_load.succeeded());
    const std::vector<uint32_t> &load = maybe_load.value();
    util::FailureOr<uint32_t> maybe_s_nop_40 = build_s_nop(0, a_.arch);
    ASSERT_TRUE(maybe_s_nop_40.succeeded());
    const uint32_t nop = maybe_s_nop_40.value();

    std::vector<uint32_t> sabotaged = patched_text_;
    auto it = std::ranges::search(sabotaged, load).begin();
    ASSERT_NE(it, sabotaged.end()) << "epilogue acc scratch load (the restore) not found";
    for (size_t i = 0; i < load.size(); ++i) {
      *(it + static_cast<std::ptrdiff_t>(i)) = nop;
    }

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3_broken =
        broken.run_and_read_vgpr(sabotaged, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3_broken.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3_broken[lane], 0u)
          << "lane " << lane << ": without the restore, v3 should read the clobbered 0";
    }

    test::DbiSim intact;
    ASSERT_NO_FATAL_FAILURE(intact.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v3_intact =
        intact.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3_intact.size(), a_.wave_size);
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v3_intact[lane], kSentinel)
          << "lane " << lane << ": intact restore should recover acc0";
    }
  }

  SpillSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3AccVgprSpillSimFixture : public DbiAccVgprSpillSimBase {
protected:
  DbiCdna3AccVgprSpillSimFixture() : DbiAccVgprSpillSimBase(kCdna3SpillArch) {}
};
class DbiCdna4AccVgprSpillSimFixture : public DbiAccVgprSpillSimBase {
protected:
  DbiCdna4AccVgprSpillSimFixture() : DbiAccVgprSpillSimBase(kCdna4SpillArch) {}
};

TEST_F(DbiCdna3AccVgprSpillSimFixture, SpilledAccVgprSurvivesClobberingProbe) {
  expect_spilled_accvgpr_survives();
}
TEST_F(DbiCdna3AccVgprSpillSimFixture, MissingRestoreLeavesAccVgprClobbered) {
  expect_missing_restore_clobbers_accvgpr();
}
TEST_F(DbiCdna4AccVgprSpillSimFixture, SpilledAccVgprSurvivesClobberingProbe) {
  expect_spilled_accvgpr_survives();
}
TEST_F(DbiCdna4AccVgprSpillSimFixture, MissingRestoreLeavesAccVgprClobbered) {
  expect_missing_restore_clobbers_accvgpr();
}

//==============================================================================
// Combined VGPR + SGPR + AccVGPR spill in a single bracket, on CDNA3 and CDNA4.
// Proves the three spill paths (direct VGPR scratch, SGPR bridge, direct acc-bit
// scratch) coexist in one trampoline and all round-trip. AGPR is CDNA-only, so no
// RDNA4 variant. Shares the kernel/probe shape with the static
// InstrumentorProbeSpill.Cdna4SpillsLiveClobberedVgprSgprAndAccVgpr.
//==============================================================================

// Kernel inits v2, s8, acc0 to the sentinel; the anchor reads v2 and the two
// following instructions read s8 then acc0 into distinct dests (v5/v6/v7), so all
// three are live at the anchor. The probe clobbers all three, forcing a combined
// spill; after it returns the reads copy the restored values out for observation.
class DbiCombinedSpillSimBase : public ::testing::Test {
protected:
  explicit DbiCombinedSpillSimBase(const SpillSimArch &a) : a_(a) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_39 = build_s_endpgm(a_.arch);
    ASSERT_TRUE(maybe_s_endpgm_39.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_39.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_38 = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_38.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_38.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_37 =
        build_s_mov_b32(kSpilledSgpr, static_cast<uint16_t>(128 + kSentinel), a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_37.succeeded());
    const uint32_t mov_s8_k = maybe_s_mov_b32_37.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_36 = build_s_mov_b32(kSpilledSgpr, 128, a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_36.succeeded());
    const uint32_t mov_s8_0 = maybe_s_mov_b32_36.value();
    // v_mov v2,K ; s_mov s8,K ; v_accvgpr_write a0,K ; (ANCHOR at offset 16)
    // v_mov v5,v2 ; v_mov v6,s8 ; v_accvgpr_read v7,a0 ; s_endpgm.
    // 16 VGPRs with ACCUM_OFFSET=1 puts the accumulator window at v8-v15, so v2 and
    // the v5/v6/v7 dests are genuine ordinary VGPRs and acc0 sits in a nonempty
    // window -- the same layout as the static twin
    // (InstrumentorProbeSpill.Cdna4SpillsLiveClobberedVgprSgprAndAccVgpr).
    auto target = test::make_amdgpu_kernel_elf(
        {test::make_mov_vgpr_inline(2, kSentinel), mov_s8_k, kAccWriteA0ZeroLo,
         test::make_accvgpr_write_a0_inline_hi(kSentinel), kMovV5V2, kMovV6S8, kAccReadV7A0Lo,
         kAccReadV7A0Hi, endpgm},
        /*private_bytes=*/64, test::kCallableProbeGranulatedSgprCount, a_.e_flags,
        /*granulated_vgpr_count=*/1, /*accum_offset=*/1);
    target = test::with_descriptor_metadata(target, a_.arch);
    auto probe = test::make_amdgpu_probe_elf(
        "rj_test_probe", {kMovV2Zero, mov_s8_0, kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc},
        a_.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 16; // v_mov v5, v2 -> reads v2 (v2, s8, acc0 all live here).
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
  }

  // All three restored values (v5<-v2, v6<-s8, v7<-acc0) equal the sentinel on
  // every active lane, and the descriptor grew to cover three slots (64 -> 76).
  void expect_all_survive() {
    EXPECT_EQ(patched_scratch_, 76u) << "descriptor scratch must cover three spill slots";
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.sim_arch, a_.wave_size));
    // One dispatch per reg: the harness snapshots a fresh run each call, which is
    // fine here since the kernel is deterministic.
    for (const auto &[reg, src] :
         {std::pair{uint32_t{5}, "v2"}, {uint32_t{6}, "s8"}, {uint32_t{7}, "acc0"}}) {
      const std::vector<uint32_t> v = sim.run_and_read_vgpr(patched_text_, patched_scratch_, reg);
      ASSERT_EQ(v.size(), a_.wave_size) << "kernel did not run to completion";
      for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
        EXPECT_EQ(v[lane], kSentinel)
            << "lane " << lane << ": " << src << " was not restored after the probe clobbered it";
      }
    }
  }

  // Negative control: nop all three restores (VGPR scratch load, SGPR readlane,
  // acc scratch load) so every value stays clobbered (0); confirm the intact text
  // restores all three.
  void expect_missing_restores_clobber_all() {
    const util::FailureOr<std::vector<uint32_t>> maybe_vload =
        build_scratch_load_dword(2, 64, a_.arch);
    ASSERT_TRUE(maybe_vload.succeeded());
    const std::vector<uint32_t> &vload = maybe_vload.value();
    const util::FailureOr<std::array<uint32_t, 2>> maybe_readlane =
        build_v_readlane_b32(kSpilledSgpr, /*bridge=*/0, /*lane=*/0, a_.arch);
    ASSERT_TRUE(maybe_readlane.succeeded());
    const std::array<uint32_t, 2> readlane = maybe_readlane.value();
    const util::FailureOr<std::vector<uint32_t>> maybe_aload =
        build_scratch_load_dword(/*acc0=*/0, 72, a_.arch, nullptr, /*acc=*/true);
    ASSERT_TRUE(maybe_aload.succeeded());
    const std::vector<uint32_t> &aload = maybe_aload.value();
    util::FailureOr<uint32_t> maybe_s_nop_35 = build_s_nop(0, a_.arch);
    ASSERT_TRUE(maybe_s_nop_35.succeeded());
    const uint32_t nop = maybe_s_nop_35.value();

    std::vector<uint32_t> sabotaged = patched_text_;
    const auto nop_seq = [&](const auto &seq, const char *what) {
      auto it = std::ranges::search(sabotaged, seq).begin();
      ASSERT_NE(it, sabotaged.end()) << "restore not found: " << what;
      for (size_t i = 0; i < seq.size(); ++i) {
        *(it + static_cast<std::ptrdiff_t>(i)) = nop;
      }
    };
    nop_seq(vload, "VGPR scratch load");
    nop_seq(readlane, "SGPR readlane");
    nop_seq(aload, "acc scratch load");

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.sim_arch, a_.wave_size));
    for (uint32_t reg : {5u, 6u, 7u}) {
      const std::vector<uint32_t> v = broken.run_and_read_vgpr(sabotaged, patched_scratch_, reg);
      ASSERT_EQ(v.size(), a_.wave_size);
      for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
        EXPECT_EQ(v[lane], 0u) << "lane " << lane << ": v" << reg << " should read the clobbered 0";
      }
    }

    test::DbiSim intact;
    ASSERT_NO_FATAL_FAILURE(intact.initialize(a_.sim_arch, a_.wave_size));
    for (uint32_t reg : {5u, 6u, 7u}) {
      const std::vector<uint32_t> v =
          intact.run_and_read_vgpr(patched_text_, patched_scratch_, reg);
      ASSERT_EQ(v.size(), a_.wave_size);
      for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
        EXPECT_EQ(v[lane], kSentinel)
            << "lane " << lane << ": intact restore should recover v" << reg;
      }
    }
  }

  SpillSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3CombinedSpillSimFixture : public DbiCombinedSpillSimBase {
protected:
  DbiCdna3CombinedSpillSimFixture() : DbiCombinedSpillSimBase(kCdna3SpillArch) {}
};
class DbiCdna4CombinedSpillSimFixture : public DbiCombinedSpillSimBase {
protected:
  DbiCdna4CombinedSpillSimFixture() : DbiCombinedSpillSimBase(kCdna4SpillArch) {}
};

TEST_F(DbiCdna3CombinedSpillSimFixture, AllClassesSurviveClobberingProbe) { expect_all_survive(); }
TEST_F(DbiCdna3CombinedSpillSimFixture, MissingRestoresLeaveAllClobbered) {
  expect_missing_restores_clobber_all();
}
TEST_F(DbiCdna4CombinedSpillSimFixture, AllClassesSurviveClobberingProbe) { expect_all_survive(); }
TEST_F(DbiCdna4CombinedSpillSimFixture, MissingRestoresLeaveAllClobbered) {
  expect_missing_restores_clobber_all();
}

//==============================================================================
// A live+clobbered SGPR bridged through a *spilled* VGPR (reused bridge), on CDNA3/CDNA4/
// RDNA4. When no VGPR in the kernel's allocation is dead, the SGPR bridge reuses a clobbered
// VGPR that is itself being spilled; the epilogue must restore the SGPR (readlane out of the
// bridge) before it reloads the bridge VGPR's own value. A swapped reload would leave the
// bridge holding the writelaned scalar in lane 0. Runtime counterpart of the static
// PlanSgprSpillsReusesSpilledBridgeWhenNoneDead, which only checks bridge *selection*.
//
// The kernel allocates the minimum 8 VGPRs (encoding granule 8) and keeps all of v0-v7 live
// at the anchor via an add chain that reads each without writing v0, so the bridge search
// finds no dead VGPR in [0,8) and must reuse spilled v0. The probe clobbers v0 and s8 with
// distinct sentinels (v0 = kSentinel, s8 = kSentinel2): a correct restore leaves v0 = kSentinel
// on every lane; a swapped reload leaves v0[lane 0] = kSentinel2 (s8's writelaned value).
class DbiReusedBridgeSpillSimBase : public ::testing::Test {
protected:
  explicit DbiReusedBridgeSpillSimBase(const SpillSimArch &a) : a_(a) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_34 = build_s_endpgm(a_.arch);
    ASSERT_TRUE(maybe_s_endpgm_34.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_34.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_33 = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_33.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_33.value();
    util::FailureOr<uint32_t> maybe_s_mov_b32_32 =
        build_s_mov_b32(kSpilledSgpr, static_cast<uint16_t>(128 + kSentinel2), a_.arch);
    ASSERT_TRUE(maybe_s_mov_b32_32.succeeded());
    const uint32_t mov_s8_k = maybe_s_mov_b32_32.value();
    constexpr uint16_t kVgprSrc = 256; // VOP2 src field: VGPR = 256 + index.
    util::StringDiagnostic diagnostic;
    const std::array<util::FailureOr<uint32_t>, 5> adds = {
        build_v_add_u32(1, kVgprSrc + 0, 1, a_.arch, diagnostic.emitter()),
        build_v_add_u32(3, kVgprSrc + 2, 3, a_.arch, diagnostic.emitter()),
        build_v_add_u32(5, kVgprSrc + 4, 5, a_.arch, diagnostic.emitter()),
        build_v_add_u32(7, kVgprSrc + 6, 7, a_.arch, diagnostic.emitter()),
        build_v_add_u32(1, kSpilledSgpr, 1, a_.arch, diagnostic.emitter())};
    for (const util::FailureOr<uint32_t> &add : adds) {
      ASSERT_TRUE(add.succeeded()) << diagnostic.message();
    }
    // v_mov v0,K ; s_mov s8,K2 ; then an add chain (ANCHOR at offset 8) that reads v0..v7
    // and s8 -- keeping all eight VGPRs and s8 live -- while writing only v1/v3/v5/v7, so v0
    // and s8 stay intact for readback. s_endpgm.
    auto target = test::make_amdgpu_kernel_elf(
        {test::make_mov_vgpr_inline(0, kSentinel), mov_s8_k, adds[0].value(), adds[1].value(),
         adds[2].value(), adds[3].value(), adds[4].value(), endpgm},
        /*private_bytes=*/64, test::kCallableProbeGranulatedSgprCount, a_.e_flags);
    target = test::with_descriptor_metadata(target, a_.arch);
    auto probe = test::make_amdgpu_probe_elf(
        "rj_test_probe", {test::make_mov_vgpr_inline(0, 0), kMovS8Zero, setpc}, a_.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 8; // first add: reads v0; the chain keeps v0-v7 and s8 live.
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
  }

  // The reused bridge is restored in the right order: v0 (the spilled bridge) reads its own
  // sentinel on every lane. A swapped reload -- bridge VGPR reloaded before the SGPR readlane
  // -- would leave lane 0 holding s8's sentinel. The target ELF's descriptor declares 8 VGPRs
  // (make_amdgpu_kernel_elf leaves the VGPR-count field 0 -> (0+1)*8), so the patch-time bridge
  // window is [0,8); with v0-v7 all live there is no dead bridge and the spiller must reuse
  // spilled v0. Scratch grows by v0's and s8's slots (64 -> 72).
  void expect_reused_bridge_restored_in_order() {
    EXPECT_EQ(patched_scratch_, 72u) << "descriptor scratch must grow for the v0 and s8 slots";
    // Guard non-triviality: the bridge must be the reused spilled v0, not a dead VGPR. A live
    // VGPR can only become the bridge via the reuse fallback, so an epilogue readlane pulling
    // s8 out of v0 proves the reused-bridge path was taken.
    const util::FailureOr<std::array<uint32_t, 2>> maybe_readlane =
        build_v_readlane_b32(kSpilledSgpr, /*bridge=*/0, /*lane=*/0, a_.arch);
    ASSERT_TRUE(maybe_readlane.succeeded());
    const auto &readlane = maybe_readlane.value();
    EXPECT_NE(std::ranges::search(patched_text_, readlane).begin(), patched_text_.end())
        << "SGPR bridge is not the reused spilled v0";
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.sim_arch, a_.wave_size));
    const std::vector<uint32_t> v0 =
        sim.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/0);
    ASSERT_EQ(v0.size(), a_.wave_size) << "kernel did not run to completion (no dispatched wave)";
    for (uint32_t lane = 0; lane < a_.wave_size; ++lane) {
      EXPECT_EQ(v0[lane], kSentinel)
          << "lane " << lane << ": bridge v0 not restored; a swapped reload corrupts lane 0";
    }
  }

  SpillSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3ReusedBridgeSpillSimFixture : public DbiReusedBridgeSpillSimBase {
protected:
  DbiCdna3ReusedBridgeSpillSimFixture() : DbiReusedBridgeSpillSimBase(kCdna3SpillArch) {}
};
class DbiCdna4ReusedBridgeSpillSimFixture : public DbiReusedBridgeSpillSimBase {
protected:
  DbiCdna4ReusedBridgeSpillSimFixture() : DbiReusedBridgeSpillSimBase(kCdna4SpillArch) {}
};
class DbiRdna4ReusedBridgeSpillSimFixture : public DbiReusedBridgeSpillSimBase {
protected:
  DbiRdna4ReusedBridgeSpillSimFixture() : DbiReusedBridgeSpillSimBase(kRdna4SpillArch) {}
};

TEST_F(DbiCdna3ReusedBridgeSpillSimFixture, ReusedSpilledBridgeRestoredBeforeOwnReload) {
  expect_reused_bridge_restored_in_order();
}
TEST_F(DbiCdna4ReusedBridgeSpillSimFixture, ReusedSpilledBridgeRestoredBeforeOwnReload) {
  expect_reused_bridge_restored_in_order();
}
TEST_F(DbiRdna4ReusedBridgeSpillSimFixture, ReusedSpilledBridgeRestoredBeforeOwnReload) {
  expect_reused_bridge_restored_in_order();
}

//==============================================================================
// EXEC preservation + full-mask spilling on CDNA3 (wave64), CDNA4 (wave64), and
// RDNA4 (wave32). The partial-EXEC-mask scenario is wave-size-specific, so it rides
// a per-arch config (ExecSimArch) with thin DbiCdna3*/DbiCdna4*/DbiRdna4* wrappers.
// Only EXEC is runtime-observable; VCC/M0 are static-only
// (InstrumentorProbeSpill.*Preserves*).
//
// wave32 caveat: EXEC save/restore + full-mask toggle stay wave64-shaped
// (s_mov_b64); on wave32 the extra EXEC_HI write is harmless (EXEC_LO round-trips).

// Per-arch EXEC-sim config. set_partial_mask narrows EXEC to [0, active_lanes);
// restore_full_mask widens it back (both variable length).
struct ExecSimArch {
  SpillSimArch base;
  uint32_t active_lanes;
  std::vector<uint32_t> set_partial_mask;
  std::vector<uint32_t> restore_full_mask;
};

// CDNA3 wave64: clear exec_hi -> lanes 0..31; restore with exec_hi = -1.
[[nodiscard]] inline ExecSimArch cdna3_exec_arch() {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna3;
  constexpr util::FailureOr<uint16_t> maybe_scalar_inline_neg_one_28 = scalar_inline_neg_one(kArch);
  static_assert(maybe_scalar_inline_neg_one_28.succeeded());
  constexpr util::FailureOr<uint32_t> maybe_s_mov_b32_29 =
      build_s_mov_b32(/*exec_hi=*/127, maybe_scalar_inline_neg_one_28.value(), kArch);
  static_assert(maybe_s_mov_b32_29.succeeded());
  constexpr util::FailureOr<uint32_t> maybe_s_mov_b32_30 =
      build_s_mov_b32(/*exec_hi=*/127, /*inline 0=*/128, kArch);
  static_assert(maybe_s_mov_b32_30.succeeded());
  return {kCdna3SpillArch,
          /*active_lanes=*/32,
          {maybe_s_mov_b32_30.value()},
          {maybe_s_mov_b32_29.value()}};
}

// CDNA4 wave64: clear exec_hi -> lanes 0..31; restore with exec_hi = -1.
[[nodiscard]] inline ExecSimArch cdna4_exec_arch() {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr util::FailureOr<uint16_t> maybe_scalar_inline_neg_one_25 = scalar_inline_neg_one(kArch);
  static_assert(maybe_scalar_inline_neg_one_25.succeeded());
  constexpr util::FailureOr<uint32_t> maybe_s_mov_b32_26 =
      build_s_mov_b32(/*exec_hi=*/127, maybe_scalar_inline_neg_one_25.value(), kArch);
  static_assert(maybe_s_mov_b32_26.succeeded());
  constexpr util::FailureOr<uint32_t> maybe_s_mov_b32_27 =
      build_s_mov_b32(/*exec_hi=*/127, /*inline 0=*/128, kArch);
  static_assert(maybe_s_mov_b32_27.succeeded());
  return {kCdna4SpillArch,
          /*active_lanes=*/32,
          {maybe_s_mov_b32_27.value()},
          {maybe_s_mov_b32_26.value()}};
}

// RDNA4 wave32: narrow exec_lo to 0x0000FFFF (lanes 0..15); restore with exec_lo = -1.
[[nodiscard]] inline ExecSimArch rdna4_exec_arch() {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr util::FailureOr<uint16_t> maybe_scalar_inline_neg_one_21 = scalar_inline_neg_one(kArch);
  static_assert(maybe_scalar_inline_neg_one_21.succeeded());
  constexpr util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_22 =
      scalar_operand_exec_lo(kArch);
  static_assert(maybe_scalar_operand_exec_lo_22.succeeded());
  constexpr util::FailureOr<uint32_t> maybe_s_mov_b32_23 = build_s_mov_b32(
      maybe_scalar_operand_exec_lo_22.value(), maybe_scalar_inline_neg_one_21.value(), kArch);
  static_assert(maybe_s_mov_b32_23.succeeded());
  constexpr util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_24 =
      scalar_operand_exec_lo(kArch);
  static_assert(maybe_scalar_operand_exec_lo_24.succeeded());
  constexpr util::FailureOr<uint32_t> partial =
      build_s_mov_b32(maybe_scalar_operand_exec_lo_24.value(), 255, kArch);
  static_assert(partial.succeeded());
  return {kRdna4SpillArch,
          /*active_lanes=*/16,
          {partial.value(), /*lanes 0..15=*/0x0000FFFFu},
          {maybe_s_mov_b32_23.value()}};
}

// Index of the trampoline's EXEC restore: an s_mov_b64 writing EXEC_LO from a
// dead SGPR temp (< VCC_LO), not the probe's own `s_mov_b64 exec, 0` (reads
// inline 0 = 128). text.size() if absent.
[[nodiscard]] size_t find_exec_restore(const std::vector<uint32_t> &text,
                                       rocjitsu::IsaFamily arch) {
  util::FailureOr<uint32_t> maybe_sop1_op_mov_b64_20 = sop1_op_mov_b64(arch);
  EXPECT_TRUE(maybe_sop1_op_mov_b64_20.succeeded());
  if (maybe_sop1_op_mov_b64_20.failed()) {
    return text.size();
  }
  const uint32_t mov64 = maybe_sop1_op_mov_b64_20.value();
  util::FailureOr<uint16_t> maybe_scalar_operand_vcc_lo_18 = scalar_operand_vcc_lo(arch);
  EXPECT_TRUE(maybe_scalar_operand_vcc_lo_18.succeeded());
  if (maybe_scalar_operand_vcc_lo_18.failed()) {
    return text.size();
  }
  util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_19 = scalar_operand_exec_lo(arch);
  EXPECT_TRUE(maybe_scalar_operand_exec_lo_19.succeeded());
  if (maybe_scalar_operand_exec_lo_19.failed()) {
    return text.size();
  }
  for (size_t i = 0; i < text.size(); ++i) {
    const uint32_t w = text[i];
    if ((w >> 23) == kSop1EncodingPrefix && ((w >> 8) & 0xFFu) == mov64 &&
        ((w >> 16) & 0x7Fu) == maybe_scalar_operand_exec_lo_19.value() &&
        (w & 0xFFu) < maybe_scalar_operand_vcc_lo_18.value()) {
      return i;
    }
  }
  return text.size();
}

// Patch a kernel whose anchor (v_mov_b32 v3, K) runs under a partial EXEC mask,
// with a probe that clobbers EXEC (s_mov_b64 exec, 0). If EXEC is preserved, the
// relocated v_mov writes K only to the originally-active [0, active_lanes) lanes.
class DbiExecPreserveSimBase : public ::testing::Test {
protected:
  explicit DbiExecPreserveSimBase(ExecSimArch a) : a_(std::move(a)) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_17 = build_s_endpgm(a_.base.arch);
    ASSERT_TRUE(maybe_s_endpgm_17.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_17.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_16 =
        build_s_setpc_b64(/*s[30:31]=*/30, a_.base.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_16.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_16.value();
    const uint32_t mov_v3_0 = 0x7E060280u;                      // v_mov_b32 v3, 0
    const uint32_t mov_v3_k = 0x7E060200u | (128u + kSentinel); // v_mov_b32 v3, K
    // Probe clobbers the whole EXEC pair: s_mov_b64 exec, 0.
    util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_14 =
        scalar_operand_exec_lo(a_.base.arch);
    ASSERT_TRUE(maybe_scalar_operand_exec_lo_14.succeeded());
    util::FailureOr<uint32_t> maybe_s_mov_b64_15 =
        build_s_mov_b64(maybe_scalar_operand_exec_lo_14.value(), /*inline 0=*/128, a_.base.arch);
    ASSERT_TRUE(maybe_s_mov_b64_15.succeeded());
    const uint32_t probe_clobber_exec = maybe_s_mov_b64_15.value();

    // v_mov v3,0 (all lanes) ; <narrow EXEC> ; ANCHOR v_mov v3,K ; s_endpgm.
    std::vector<uint32_t> code = {mov_v3_0};
    code.insert(code.end(), a_.set_partial_mask.begin(), a_.set_partial_mask.end());
    const uint32_t anchor_off = static_cast<uint32_t>(code.size() * sizeof(uint32_t));
    code.push_back(mov_v3_k);
    code.push_back(endpgm);

    auto target = test::make_amdgpu_kernel_elf(
        code, /*private_bytes=*/0, test::kCallableProbeGranulatedSgprCount, a_.base.e_flags);

    target = test::with_descriptor_metadata(target, a_.base.arch);
    auto probe =
        test::make_amdgpu_probe_elf("rj_test_probe", {probe_clobber_exec, setpc}, a_.base.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.base.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = anchor_off; // v_mov_b32 v3, K, run under the partial exec mask.
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    // EXEC preservation needs no scratch, so the descriptor is untouched.
    ASSERT_EQ(test::patched_private_segment_size(patched), 0u);
  }

  // EXEC survives: the relocated v_mov writes K to the active low lanes, leaving
  // the inactive high lanes at their prior 0.
  void expect_preserved_exec_survives() {
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v3 = sim.run_and_read_vgpr(patched_text_, /*private_bytes=*/0,
                                                           /*reg=*/3);
    ASSERT_EQ(v3.size(), a_.base.wave_size) << "kernel did not run to completion";
    for (uint32_t lane = 0; lane < a_.base.wave_size; ++lane) {
      const uint32_t expected = lane < a_.active_lanes ? kSentinel : 0u;
      EXPECT_EQ(v3[lane], expected)
          << "lane " << lane << ": EXEC not restored to its anchor value after the probe";
    }
  }

  // Negative control: nop the EXEC restore, so exec stays 0 and the relocated
  // v_mov writes no lane -- v3 keeps its prior 0 everywhere.
  void expect_missing_exec_restore_clobbers_all() {
    const size_t restore = find_exec_restore(patched_text_, a_.base.arch);
    ASSERT_LT(restore, patched_text_.size()) << "EXEC restore (s_mov_b64 exec, tmp) not found";

    std::vector<uint32_t> sabotaged = patched_text_;
    util::FailureOr<uint32_t> maybe_s_nop_13 = build_s_nop(0, a_.base.arch);
    ASSERT_TRUE(maybe_s_nop_13.succeeded());
    sabotaged[restore] = maybe_s_nop_13.value();

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v3_broken =
        broken.run_and_read_vgpr(sabotaged, /*private_bytes=*/0, /*reg=*/3);
    ASSERT_EQ(v3_broken.size(), a_.base.wave_size);
    for (uint32_t lane = 0; lane < a_.base.wave_size; ++lane) {
      EXPECT_EQ(v3_broken[lane], 0u)
          << "lane " << lane << ": without the EXEC restore, no lane should be written";
    }

    // Revert: the intact restore recovers the low-lane writes.
    test::DbiSim intact;
    ASSERT_NO_FATAL_FAILURE(intact.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v3_intact =
        intact.run_and_read_vgpr(patched_text_, /*private_bytes=*/0, /*reg=*/3);
    ASSERT_EQ(v3_intact.size(), a_.base.wave_size);
    for (uint32_t lane = 0; lane < a_.base.wave_size; ++lane) {
      EXPECT_EQ(v3_intact[lane], lane < a_.active_lanes ? kSentinel : 0u)
          << "lane " << lane << ": intact EXEC restore should recover the low-lane writes";
    }
  }

  ExecSimArch a_;
  std::vector<uint32_t> patched_text_;
};

class DbiCdna3ExecPreserveSimFixture : public DbiExecPreserveSimBase {
protected:
  DbiCdna3ExecPreserveSimFixture() : DbiExecPreserveSimBase(cdna3_exec_arch()) {}
};
class DbiCdna4ExecPreserveSimFixture : public DbiExecPreserveSimBase {
protected:
  DbiCdna4ExecPreserveSimFixture() : DbiExecPreserveSimBase(cdna4_exec_arch()) {}
};
class DbiRdna4ExecPreserveSimFixture : public DbiExecPreserveSimBase {
protected:
  DbiRdna4ExecPreserveSimFixture() : DbiExecPreserveSimBase(rdna4_exec_arch()) {}
};

TEST_F(DbiCdna3ExecPreserveSimFixture, PreservedExecSurvivesClobberingProbe) {
  expect_preserved_exec_survives();
}
TEST_F(DbiCdna3ExecPreserveSimFixture, MissingExecRestoreLeavesAllLanesClobbered) {
  expect_missing_exec_restore_clobbers_all();
}
TEST_F(DbiCdna4ExecPreserveSimFixture, PreservedExecSurvivesClobberingProbe) {
  expect_preserved_exec_survives();
}
TEST_F(DbiCdna4ExecPreserveSimFixture, MissingExecRestoreLeavesAllLanesClobbered) {
  expect_missing_exec_restore_clobbers_all();
}
TEST_F(DbiRdna4ExecPreserveSimFixture, PreservedExecSurvivesClobberingProbe) {
  expect_preserved_exec_survives();
}
TEST_F(DbiRdna4ExecPreserveSimFixture, MissingExecRestoreLeavesAllLanesClobbered) {
  expect_missing_exec_restore_clobbers_all();
}

// Full-mask spilling: an EXEC-widening probe must not corrupt inactive-lane
// spilled registers. Executed on CDNA3 (wave64), CDNA4 (wave64), and RDNA4 (wave32).

// Spill a live VGPR (v2) at an anchor under a partial EXEC mask, with a probe that
// *widens* EXEC then clobbers v2. Full-mask spilling runs the store/load under
// EXEC=-1, saving/restoring v2 on all lanes; v2 is then copied to the observable v3.
class DbiExecWidenSpillSimBase : public ::testing::Test {
protected:
  explicit DbiExecWidenSpillSimBase(ExecSimArch a) : a_(std::move(a)) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_12 = build_s_endpgm(a_.base.arch);
    ASSERT_TRUE(maybe_s_endpgm_12.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_12.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_11 =
        build_s_setpc_b64(/*s[30:31]=*/30, a_.base.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_11.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_11.value();
    const uint32_t mov_v2_k = test::make_mov_vgpr_inline(2, kSentinel); // v_mov v2, K (all lanes)
    const uint32_t mov_v3_0 = 0x7E060280u;                              // v_mov v3, 0
    const uint32_t mov_v4_v2 = 0x7E080302u;                             // v_mov v4, v2 (v2 live)
    const uint32_t mov_v3_v2 = kMovV3V2;                                // v_mov v3, v2
    // Probe widens EXEC to all lanes, then clobbers v2 on all of them.
    util::FailureOr<uint16_t> maybe_scalar_inline_neg_one_8 = scalar_inline_neg_one(a_.base.arch);
    ASSERT_TRUE(maybe_scalar_inline_neg_one_8.succeeded());
    util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_9 = scalar_operand_exec_lo(a_.base.arch);
    ASSERT_TRUE(maybe_scalar_operand_exec_lo_9.succeeded());
    util::FailureOr<uint32_t> maybe_s_mov_b64_10 =
        build_s_mov_b64(maybe_scalar_operand_exec_lo_9.value(),
                        maybe_scalar_inline_neg_one_8.value(), a_.base.arch);
    ASSERT_TRUE(maybe_s_mov_b64_10.succeeded());
    const uint32_t probe_widen = maybe_s_mov_b64_10.value();

    // v2=K ; v3=0 ; <narrow EXEC> ; ANCHOR v_mov v4,v2 ; <widen EXEC> ; v3=v2 ; endpgm.
    std::vector<uint32_t> code = {mov_v2_k, mov_v3_0};
    code.insert(code.end(), a_.set_partial_mask.begin(), a_.set_partial_mask.end());
    const uint32_t anchor_off = static_cast<uint32_t>(code.size() * sizeof(uint32_t));
    code.push_back(mov_v4_v2);
    code.insert(code.end(), a_.restore_full_mask.begin(), a_.restore_full_mask.end());
    code.push_back(mov_v3_v2);
    code.push_back(endpgm);

    auto target = test::make_amdgpu_kernel_elf(
        code, /*private_bytes=*/64, test::kCallableProbeGranulatedSgprCount, a_.base.e_flags);

    target = test::with_descriptor_metadata(target, a_.base.arch);
    auto probe = test::make_amdgpu_probe_elf("rj_test_probe", {probe_widen, kMovV2Zero, setpc},
                                             a_.base.e_flags);

    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.base.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = anchor_off; // v_mov v4, v2 -> v2 live at the anchor, under the partial mask.
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
    ASSERT_EQ(patched_scratch_, 68u) << "descriptor scratch must grow to cover the spill slot";
  }

  // Full-mask spilling saves/restores v2 on all lanes, so v3 (a full-mask copy made
  // after the probe) reads the sentinel everywhere despite the widening probe.
  void expect_full_mask_spill_survives() {
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v3 =
        sim.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3.size(), a_.base.wave_size) << "kernel did not run to completion";
    for (uint32_t lane = 0; lane < a_.base.wave_size; ++lane) {
      EXPECT_EQ(v3[lane], kSentinel)
          << "lane " << lane
          << ": v2 was not saved/restored under full mask across the widening probe";
    }
  }

  // Negative control: nop the store-side EXEC=-1 toggle, so the store runs under the
  // anchor mask and v2's inactive lanes are never saved -- they lose the sentinel.
  void expect_missing_store_full_mask_loses_high_lanes() {
    const util::FailureOr<std::vector<uint32_t>> maybe_store =
        build_scratch_store_dword(2, 64, a_.base.arch);
    ASSERT_TRUE(maybe_store.succeeded());
    const std::vector<uint32_t> &store = maybe_store.value();
    util::FailureOr<uint16_t> maybe_scalar_inline_neg_one_5 = scalar_inline_neg_one(a_.base.arch);
    ASSERT_TRUE(maybe_scalar_inline_neg_one_5.succeeded());
    util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_6 = scalar_operand_exec_lo(a_.base.arch);
    ASSERT_TRUE(maybe_scalar_operand_exec_lo_6.succeeded());
    util::FailureOr<uint32_t> maybe_s_mov_b64_7 =
        build_s_mov_b64(maybe_scalar_operand_exec_lo_6.value(),
                        maybe_scalar_inline_neg_one_5.value(), a_.base.arch);
    ASSERT_TRUE(maybe_s_mov_b64_7.succeeded());
    const uint32_t toggle = maybe_s_mov_b64_7.value();
    // The in-flight-load drain now sits at the envelope top, not in the spill
    // prologue, so the store's immediately preceding word is the EXEC=-1 toggle.
    auto it = std::ranges::search(patched_text_, store).begin();
    ASSERT_NE(it, patched_text_.end()) << "spill scratch_store not found";
    const size_t store_idx = static_cast<size_t>(it - patched_text_.begin());
    ASSERT_GE(store_idx, 1u);
    const size_t toggle_idx = store_idx - 1;
    ASSERT_EQ(patched_text_[toggle_idx], toggle)
        << "word before the store should be the prologue EXEC=-1 toggle";

    std::vector<uint32_t> sabotaged = patched_text_;
    util::FailureOr<uint32_t> maybe_s_nop_4 = build_s_nop(0, a_.base.arch);
    ASSERT_TRUE(maybe_s_nop_4.succeeded());
    sabotaged[toggle_idx] = maybe_s_nop_4.value();

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v3 =
        broken.run_and_read_vgpr(sabotaged, patched_scratch_, /*reg=*/3);
    ASSERT_EQ(v3.size(), a_.base.wave_size);
    for (uint32_t lane = 0; lane < a_.active_lanes; ++lane) {
      EXPECT_EQ(v3[lane], kSentinel)
          << "lane " << lane << ": active-lane spill should still round-trip";
    }
    for (uint32_t lane = a_.active_lanes; lane < a_.base.wave_size; ++lane) {
      EXPECT_NE(v3[lane], kSentinel)
          << "lane " << lane << ": without the store full-mask, this lane must not be recovered";
    }
  }

  ExecSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3ExecWidenSpillSimFixture : public DbiExecWidenSpillSimBase {
protected:
  DbiCdna3ExecWidenSpillSimFixture() : DbiExecWidenSpillSimBase(cdna3_exec_arch()) {}
};
class DbiCdna4ExecWidenSpillSimFixture : public DbiExecWidenSpillSimBase {
protected:
  DbiCdna4ExecWidenSpillSimFixture() : DbiExecWidenSpillSimBase(cdna4_exec_arch()) {}
};
class DbiRdna4ExecWidenSpillSimFixture : public DbiExecWidenSpillSimBase {
protected:
  DbiRdna4ExecWidenSpillSimFixture() : DbiExecWidenSpillSimBase(rdna4_exec_arch()) {}
};

TEST_F(DbiCdna3ExecWidenSpillSimFixture, FullMaskSpillSurvivesExecWideningProbe) {
  expect_full_mask_spill_survives();
}
TEST_F(DbiCdna3ExecWidenSpillSimFixture, MissingStoreFullMaskLosesHighLanes) {
  expect_missing_store_full_mask_loses_high_lanes();
}
TEST_F(DbiCdna4ExecWidenSpillSimFixture, FullMaskSpillSurvivesExecWideningProbe) {
  expect_full_mask_spill_survives();
}
TEST_F(DbiCdna4ExecWidenSpillSimFixture, MissingStoreFullMaskLosesHighLanes) {
  expect_missing_store_full_mask_loses_high_lanes();
}
TEST_F(DbiRdna4ExecWidenSpillSimFixture, FullMaskSpillSurvivesExecWideningProbe) {
  expect_full_mask_spill_survives();
}
TEST_F(DbiRdna4ExecWidenSpillSimFixture, MissingStoreFullMaskLosesHighLanes) {
  expect_missing_store_full_mask_loses_high_lanes();
}

// Spilling site: the probe body runs under the ANCHOR mask, not EXEC=-1.
//
// The store bracket forces EXEC=-1 to spill all lanes; the trampoline must restore
// the anchor mask before the call so a probe doing per-lane work only touches
// anchor-active lanes. Observed via v5, which the probe writes but the kernel never
// reads -- so it is dead at the anchor and NOT spilled, letting the probe's write
// (and thus the mask it ran under) survive to the end. v2 is the spilled register
// (live + clobbered) that makes this a spilling site.
class DbiExecMaskAtSpillSimBase : public ::testing::Test {
protected:
  explicit DbiExecMaskAtSpillSimBase(ExecSimArch a) : a_(std::move(a)) {}

  void SetUp() override {
    util::FailureOr<uint32_t> maybe_s_endpgm_3 = build_s_endpgm(a_.base.arch);
    ASSERT_TRUE(maybe_s_endpgm_3.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_3.value();
    util::FailureOr<uint32_t> maybe_s_setpc_b64_2 =
        build_s_setpc_b64(/*s[30:31]=*/30, a_.base.arch);
    ASSERT_TRUE(maybe_s_setpc_b64_2.succeeded());
    const uint32_t setpc = maybe_s_setpc_b64_2.value();
    const uint32_t mov_v5_0 = 0x7E0A0280u;                      // v_mov v5, 0 (all lanes)
    const uint32_t mov_v5_k = 0x7E0A0200u | (128u + kSentinel); // v_mov v5, K (probe marker)
    const uint32_t mov_v2_k = test::make_mov_vgpr_inline(2, kSentinel); // v_mov v2, K (spilled reg)
    const uint32_t mov_v4_v2 = 0x7E080302u;                             // v_mov v4, v2 (v2 live)
    // Probe marks v5 per lane, then clobbers v2 (forcing the spill + EXEC toggles).
    auto probe = test::make_amdgpu_probe_elf("rj_test_probe", {mov_v5_k, kMovV2Zero, setpc},
                                             a_.base.e_flags);

    // v5=0 ; v2=K ; <narrow EXEC> ; ANCHOR v_mov v4,v2 ; <widen EXEC> ; endpgm.
    std::vector<uint32_t> code = {mov_v5_0, mov_v2_k};
    code.insert(code.end(), a_.set_partial_mask.begin(), a_.set_partial_mask.end());
    const uint32_t anchor_off = static_cast<uint32_t>(code.size() * sizeof(uint32_t));
    code.push_back(mov_v4_v2);
    code.insert(code.end(), a_.restore_full_mask.begin(), a_.restore_full_mask.end());
    code.push_back(endpgm);

    auto target = test::make_amdgpu_kernel_elf(
        code, /*private_bytes=*/64, test::kCallableProbeGranulatedSgprCount, a_.base.e_flags);

    target = test::with_descriptor_metadata(target, a_.base.arch);
    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    ASSERT_TRUE(obj.is_valid());
    ASSERT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.base.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = anchor_off;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    ASSERT_EQ(result.patches.size(), 1u);
    ASSERT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    patched_text_ = test::section_words(patched, ".text");
    ASSERT_FALSE(patched_text_.empty());
    patched_scratch_ = test::patched_private_segment_size(patched);
    ASSERT_EQ(patched_scratch_, 68u) << "descriptor scratch must grow to cover the spill slot";
  }

  // The probe ran under the anchor mask: v5 holds the marker only on the lanes that
  // were active at the anchor; the rest keep their prior 0.
  void expect_probe_runs_under_anchor_mask() {
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v5 =
        sim.run_and_read_vgpr(patched_text_, patched_scratch_, /*reg=*/5);
    ASSERT_EQ(v5.size(), a_.base.wave_size) << "kernel did not run to completion";
    for (uint32_t lane = 0; lane < a_.base.wave_size; ++lane) {
      EXPECT_EQ(v5[lane], lane < a_.active_lanes ? kSentinel : 0u)
          << "lane " << lane << ": probe write should honor the anchor mask";
    }
  }

  // Negative control: nop the pre-call anchor-mask restore, so the probe runs under
  // the store-side EXEC=-1 and marks every lane, including anchor-inactive ones.
  void expect_missing_anchor_restore_runs_probe_full_mask() {
    const size_t restore = find_exec_restore(patched_text_, a_.base.arch);
    ASSERT_LT(restore, patched_text_.size()) << "pre-call EXEC anchor-restore not found";

    std::vector<uint32_t> sabotaged = patched_text_;
    util::FailureOr<uint32_t> maybe_s_nop_1 = build_s_nop(0, a_.base.arch);
    ASSERT_TRUE(maybe_s_nop_1.succeeded());
    sabotaged[restore] = maybe_s_nop_1.value();

    test::DbiSim broken;
    ASSERT_NO_FATAL_FAILURE(broken.initialize(a_.base.sim_arch, a_.base.wave_size));
    const std::vector<uint32_t> v5 =
        broken.run_and_read_vgpr(sabotaged, patched_scratch_, /*reg=*/5);
    ASSERT_EQ(v5.size(), a_.base.wave_size);
    for (uint32_t lane = a_.active_lanes; lane < a_.base.wave_size; ++lane) {
      EXPECT_EQ(v5[lane], kSentinel)
          << "lane " << lane
          << ": without the restore the probe runs full-mask and marks this lane";
    }
  }

  ExecSimArch a_;
  std::vector<uint32_t> patched_text_;
  uint32_t patched_scratch_ = 0;
};

class DbiCdna3ExecMaskAtSpillSimFixture : public DbiExecMaskAtSpillSimBase {
protected:
  DbiCdna3ExecMaskAtSpillSimFixture() : DbiExecMaskAtSpillSimBase(cdna3_exec_arch()) {}
};
class DbiCdna4ExecMaskAtSpillSimFixture : public DbiExecMaskAtSpillSimBase {
protected:
  DbiCdna4ExecMaskAtSpillSimFixture() : DbiExecMaskAtSpillSimBase(cdna4_exec_arch()) {}
};
class DbiRdna4ExecMaskAtSpillSimFixture : public DbiExecMaskAtSpillSimBase {
protected:
  DbiRdna4ExecMaskAtSpillSimFixture() : DbiExecMaskAtSpillSimBase(rdna4_exec_arch()) {}
};

TEST_F(DbiCdna3ExecMaskAtSpillSimFixture, ProbeRunsUnderAnchorMask) {
  expect_probe_runs_under_anchor_mask();
}
TEST_F(DbiCdna3ExecMaskAtSpillSimFixture, MissingAnchorRestoreRunsProbeFullMask) {
  expect_missing_anchor_restore_runs_probe_full_mask();
}
TEST_F(DbiCdna4ExecMaskAtSpillSimFixture, ProbeRunsUnderAnchorMask) {
  expect_probe_runs_under_anchor_mask();
}
TEST_F(DbiCdna4ExecMaskAtSpillSimFixture, MissingAnchorRestoreRunsProbeFullMask) {
  expect_missing_anchor_restore_runs_probe_full_mask();
}
TEST_F(DbiRdna4ExecMaskAtSpillSimFixture, ProbeRunsUnderAnchorMask) {
  expect_probe_runs_under_anchor_mask();
}
TEST_F(DbiRdna4ExecMaskAtSpillSimFixture, MissingAnchorRestoreRunsProbeFullMask) {
  expect_missing_anchor_restore_runs_probe_full_mask();
}

void expect_scalar_relative_probe(bool relative_source, bool with_probe,
                                  uint16_t selected_value = 7) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  ASSERT_LE(selected_value, 64);
  const util::FailureOr<uint16_t> m0_operand = scalar_operand_m0(kArch);
  ASSERT_TRUE(m0_operand.succeeded());
  const std::array<util::FailureOr<uint32_t>, 6> setup = {
      build_s_mov_b32(0, 128, kArch),
      build_s_mov_b32(2, static_cast<uint16_t>(128 + selected_value), kArch),
      build_s_mov_b32(4, 139, kArch),
      build_s_mov_b32(m0_operand.value(), 130, kArch),
      relative_source ? build_sop1_encoding(kArch, cdna4::kSMovrelsB32Sop1, 10, 0)
                      : build_s_mov_b32(10, 4, kArch),
      build_s_endpgm(kArch)};
  std::vector<uint32_t> words;
  for (const util::FailureOr<uint32_t> &word : setup) {
    ASSERT_TRUE(word.succeeded());
    words.push_back(word.value());
  }
  if (with_probe) {
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
    ASSERT_TRUE(ret.succeeded());
    const std::vector<uint8_t> image = test::make_gfx950_kernel_elf(words, 0);
    const std::vector<uint8_t> probe_image =
        test::make_gfx950_probe_elf("relative_guest_probe", {ret.value()});
    const AmdGpuCodeObject source(image.data(), image.size());
    const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
    ASSERT_TRUE(source.is_valid() && probe.is_valid());
    Instrumentor instrumentor(source, kArch);
    instrumentor.add_point({.anchor_offset = 16,
                            .probe_obj = &probe,
                            .probe_symbol = "relative_guest_probe",
                            .probe_args = {}});
    const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
    if (relative_source) {
      EXPECT_FALSE(result.errors.empty());
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_TRUE(result.patches.empty());
    } else {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      ASSERT_EQ(result.sites.size(), 1u);
    }
    // On rejection execute the pristine program. An erroneously admitted image
    // is executed too, so the hidden read exposes actual register corruption.
    if (!result.elf_bytes.empty()) {
      const AmdGpuCodeObject candidate(result.elf_bytes.data(), result.elf_bytes.size());
      ASSERT_TRUE(candidate.is_valid());
      words = test::section_words(candidate, ".text");
    }
    EXPECT_EQ(std::memcmp(source.image_data(), image.data(), image.size()), 0);
  }
  test::DbiSim simulator;
  ASSERT_NO_FATAL_FAILURE(simulator.initialize("cdna4", 64));
  const std::optional<uint64_t> observed = simulator.run_and_read_sgpr64(words, 0, 10);
  ASSERT_TRUE(observed) << "guest did not halt";
  EXPECT_EQ(static_cast<uint32_t>(*observed), relative_source ? selected_value : 11u);
}

TEST(DbiScalarRelativeProbe, DirectGuestWithoutProbeIsEleven) {
  expect_scalar_relative_probe(false, false);
}

TEST(DbiScalarRelativeProbe, DirectGuestWithProbeIsEleven) {
  expect_scalar_relative_probe(false, true);
}

TEST(DbiScalarRelativeProbe, RelativeGuestWithoutProbeReadsTheM0SelectedRegister) {
  expect_scalar_relative_probe(true, false);
  expect_scalar_relative_probe(true, false, 17);
}

TEST(DbiScalarRelativeProbe, RejectsProbeWithoutChangingTheRelativeGuest) {
  expect_scalar_relative_probe(true, true);
}

} // namespace
} // namespace rocjitsu
