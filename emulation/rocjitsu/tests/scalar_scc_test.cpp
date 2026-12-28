// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file scalar_scc_test.cpp
/// @brief Cross-architecture scalar SCC execution and preservation tests.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/data_types.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/test_encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/test_encodings.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace rocjitsu;

using EncodingWords = std::array<uint32_t, 2>;
using EncodingLookup = std::optional<EncodingWords> (*)(std::string_view);

enum class WrexecDialect {
  Andn,
  AndNot,
};

template <typename Entry, size_t N>
std::optional<EncodingWords> find_test_encoding(const Entry (&encodings)[N],
                                                std::string_view mnemonic) {
  for (const auto &encoding : encodings) {
    if (encoding.mnemonic == mnemonic) {
      return encoding.words;
    }
  }
  return std::nullopt;
}

std::optional<EncodingWords> cdna1_encoding(std::string_view mnemonic) {
  return find_test_encoding(cdna1::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> cdna2_encoding(std::string_view mnemonic) {
  return find_test_encoding(cdna2::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> cdna3_encoding(std::string_view mnemonic) {
  return find_test_encoding(cdna3::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> cdna4_encoding(std::string_view mnemonic) {
  return find_test_encoding(cdna4::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> rdna1_encoding(std::string_view mnemonic) {
  return find_test_encoding(rdna1::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> rdna2_encoding(std::string_view mnemonic) {
  return find_test_encoding(rdna2::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> rdna3_encoding(std::string_view mnemonic) {
  return find_test_encoding(rdna3::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> rdna3_5_encoding(std::string_view mnemonic) {
  return find_test_encoding(rdna3_5::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> rdna4_encoding(std::string_view mnemonic) {
  return find_test_encoding(rdna4::test_data::ENCODINGS, mnemonic);
}

std::optional<EncodingWords> gfx1250_encoding(std::string_view mnemonic) {
  return find_test_encoding(cdna5::test_data::ENCODINGS, mnemonic);
}

class ScalarSccProfile {
public:
  rocjitsu::IsaFamily arch;
  std::string_view name;
  EncodingLookup find_encoding;
  WrexecDialect wrexec_dialect;
  bool has_wrexec_b32;
};

const std::array<ScalarSccProfile, 10> kScalarSccProfiles{{
    {rocjitsu::IsaFamily::Cdna1, "cdna1", cdna1_encoding, WrexecDialect::Andn, false},
    {rocjitsu::IsaFamily::Cdna2, "cdna2", cdna2_encoding, WrexecDialect::Andn, false},
    {rocjitsu::IsaFamily::Cdna3, "cdna3", cdna3_encoding, WrexecDialect::Andn, false},
    {rocjitsu::IsaFamily::Cdna4, "cdna4", cdna4_encoding, WrexecDialect::Andn, false},
    {rocjitsu::IsaFamily::Rdna1, "rdna1", rdna1_encoding, WrexecDialect::Andn, true},
    {rocjitsu::IsaFamily::Rdna2, "rdna2", rdna2_encoding, WrexecDialect::Andn, true},
    {rocjitsu::IsaFamily::Rdna3, "rdna3", rdna3_encoding, WrexecDialect::AndNot, true},
    {rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", rdna3_5_encoding, WrexecDialect::AndNot, true},
    {rocjitsu::IsaFamily::Rdna4, "rdna4", rdna4_encoding, WrexecDialect::AndNot, true},
    {rocjitsu::IsaFamily::Cdna5, "gfx1250", gfx1250_encoding, WrexecDialect::AndNot, true},
}};

EncodingWords require_encoding(const ScalarSccProfile &profile, std::string_view mnemonic) {
  auto words = profile.find_encoding(mnemonic);
  if (!words) {
    ADD_FAILURE() << profile.name << " missing generated encoding for " << mnemonic;
    return {};
  }
  return *words;
}

std::optional<std::string_view> first_supported(const ScalarSccProfile &profile,
                                                std::initializer_list<std::string_view> mnemonics) {
  for (const auto mnemonic : mnemonics) {
    if (profile.find_encoding(mnemonic)) {
      return mnemonic;
    }
  }
  return std::nullopt;
}

std::string_view require_first_supported(const ScalarSccProfile &profile,
                                         std::initializer_list<std::string_view> mnemonics,
                                         std::string_view instruction_family) {
  auto mnemonic = first_supported(profile, mnemonics);
  if (!mnemonic) {
    ADD_FAILURE() << profile.name << " has no encoding for " << instruction_family;
    return {};
  }
  return *mnemonic;
}

EncodingWords encode_sop1(const ScalarSccProfile &profile, std::string_view mnemonic, uint32_t sdst,
                          uint32_t ssrc0) {
  auto words = require_encoding(profile, mnemonic);
  constexpr uint32_t kOperandMask = 0xFFu | (0x7Fu << 16);
  words[0] = (words[0] & ~kOperandMask) | (ssrc0 & 0xFFu) | ((sdst & 0x7Fu) << 16);
  return words;
}

EncodingWords encode_sop2(const ScalarSccProfile &profile, std::string_view mnemonic, uint32_t sdst,
                          uint32_t ssrc0, uint32_t ssrc1) {
  auto words = require_encoding(profile, mnemonic);
  constexpr uint32_t kOperandMask = 0xFFFFu | (0x7Fu << 16);
  words[0] = (words[0] & ~kOperandMask) | (ssrc0 & 0xFFu) | ((ssrc1 & 0xFFu) << 8) |
             ((sdst & 0x7Fu) << 16);
  return words;
}

EncodingWords encode_sopc(const ScalarSccProfile &profile, std::string_view mnemonic,
                          uint32_t ssrc0, uint32_t ssrc1) {
  auto words = require_encoding(profile, mnemonic);
  words[0] = (words[0] & ~0xFFFFu) | (ssrc0 & 0xFFu) | ((ssrc1 & 0xFFu) << 8);
  return words;
}

EncodingWords encode_sopk(const ScalarSccProfile &profile, std::string_view mnemonic, uint32_t sdst,
                          uint32_t simm16) {
  auto words = require_encoding(profile, mnemonic);
  constexpr uint32_t kOperandMask = 0xFFFFu | (0x7Fu << 16);
  words[0] = (words[0] & ~kOperandMask) | (simm16 & 0xFFFFu) | ((sdst & 0x7Fu) << 16);
  return words;
}

class ScalarSccFixture {
public:
  ScalarSccFixture(const ScalarSccProfile &profile, std::string_view test_name,
                   uint32_t wave_size = 0, uint32_t num_sgprs = 106,
                   amdgpu::ArithmeticPolicy arithmetic = {})
      : profile(profile),
        gpu_mem(std::string(profile.name) + "_" + std::string(test_name) + "_mem"),
        l2(std::string(profile.name) + "_" + std::string(test_name) + "_l2") {
    config.arch = profile.arch;
    config.arithmetic = arithmetic;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = num_sgprs;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, std::string(profile.name), config, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(profile.arch);
    if (cu) {
      wf = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf, wave_size);
    }
  }

  ~ScalarSccFixture() {
    // A wave frees its SGPR/VGPR blocks when it halts (s_endpgm-equivalent
    // termination), so halt the resident wave to release its resources rather
    // than a CU-wide reset.
    if (wf && !wf->is_halted()) {
      wf->halt();
    }
  }

  bool ready() const { return cu != nullptr && decoder != nullptr && wf != nullptr; }

  std::unique_ptr<Instruction> decode(const EncodingWords &words,
                                      std::string_view expected_mnemonic) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    if (inst) {
      EXPECT_EQ(std::string_view(inst->mnemonic()), expected_mnemonic) << profile.name;
    }
    return inst;
  }

  void expect_scc_consumer(bool expected_scc, std::string_view context) {
    constexpr uint32_t kCmovSentinel = 0xDEADBEEFu;
    const auto cmov_words = encode_sopk(profile, "s_cmovk_i32", /*sdst=*/8, /*simm16=*/0x1234u);
    auto cmov = decode(cmov_words, "s_cmovk_i32");
    ASSERT_NE(cmov, nullptr) << profile.name;
    EXPECT_EQ(wf->read_scc(), expected_scc) << profile.name << " " << context;
    cu->write_sgpr(sgpr_base() + 8, kCmovSentinel);
    EXPECT_TRUE(cu->execute_instruction(cmov.get(), *wf).succeeded());
    EXPECT_EQ(cu->read_sgpr(sgpr_base() + 8), expected_scc ? 0x1234u : kCmovSentinel)
        << profile.name << " " << context;
  }

  uint32_t sgpr_base() const { return wf->sgpr_alloc().base; }

  const ScalarSccProfile &profile;
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  amdgpu::ComputeUnitCore::Config config{};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;
};

TEST(ScalarSccTest, Gfx10SubvectorLoopUsesOnlyExecAndItsScratchSgpr) {
  for (const auto &profile : kScalarSccProfiles) {
    if (profile.arch != rocjitsu::IsaFamily::Rdna1 && profile.arch != rocjitsu::IsaFamily::Rdna2) {
      continue;
    }
    ScalarSccFixture f(profile, "subvector", 64);
    ASSERT_TRUE(f.ready());
    // GFX10: s_subvector_loop_begin s2, +4 and s_subvector_loop_end s2, -3.
    const auto begin =
        f.decode(encode_sopk(profile, "s_subvector_loop_begin", 2, 4), "s_subvector_loop_begin");
    const auto end =
        f.decode(encode_sopk(profile, "s_subvector_loop_end", 2, 0xfffd), "s_subvector_loop_end");
    ASSERT_TRUE(begin && end);
    EXPECT_EQ(begin->branch_offset_bytes(), 16);
    EXPECT_EQ(end->branch_offset_bytes(), -12);
    EXPECT_NE(begin->flags() & COND_BRANCH, 0u);
    EXPECT_NE(end->flags() & COND_BRANCH, 0u);
    const RegisterRef scratch{RegClass::SGPR, 2, 1};
    EXPECT_EQ(InstDefUse(*begin, 64).uses.contains(scratch),
              profile.arch == rocjitsu::IsaFamily::Rdna1);
    EXPECT_TRUE(InstDefUse(*end, 64).uses.contains(scratch));
    EXPECT_EQ(begin->disassemble(), "s_subvector_loop_begin s2, 4");
    const auto execute = [&](Instruction &inst, uint64_t pc) {
      f.wf->pc = pc;
      EXPECT_TRUE(f.cu->execute_instruction(&inst, *f.wf).succeeded());
      return f.wf->pc + inst.size();
    };

    const auto temp = f.sgpr_base() + 2;
    f.cu->write_sgpr(temp, 0xdeadbeef);
    f.wf->write_exec(0);
    EXPECT_EQ(execute(*begin, 0x1000), 0x1014u);
    EXPECT_EQ(f.cu->read_sgpr(temp), 0xdeadbeefu);

    constexpr uint64_t mask = 0x0000000b00000005ull;
    f.wf->write_exec(mask);
    EXPECT_EQ(execute(*begin, 0x1000), 0x1004u);
    EXPECT_EQ(f.wf->exec_raw(), 5u);
    EXPECT_EQ(f.cu->read_sgpr(temp), 11u);
    EXPECT_EQ(execute(*end, 0x100c), 0x1004u);
    EXPECT_EQ(f.wf->exec_raw(), 11ull << 32);
    EXPECT_EQ(f.cu->read_sgpr(temp), 5u);
    EXPECT_EQ(execute(*end, 0x100c), 0x1010u);
    EXPECT_EQ(f.wf->exec_raw(), mask);

    auto andexec =
        f.decode(encode_sop1(profile, "s_and_saveexec_b32", 2, 128), "s_and_saveexec_b32");
    ASSERT_TRUE(andexec);
    EXPECT_EQ(execute(*andexec, 0x1010), 0x1014u);
    EXPECT_EQ(f.wf->exec_raw(), 11ull << 32);
    EXPECT_EQ(f.cu->read_sgpr(temp), 5u);
    EXPECT_FALSE(f.wf->read_scc());
  }
}

TEST(ScalarSccTest, Gfx10WaitRegisterValueIsDynamicAndWraps) {
  using amdgpu::WaitCounterKind;
  using amdgpu::WaitCounterPolicy;
  for (const auto &profile : kScalarSccProfiles) {
    if (profile.arch != rocjitsu::IsaFamily::Rdna1 && profile.arch != rocjitsu::IsaFamily::Rdna2) {
      continue;
    }
    ScalarSccFixture f(profile, "wait_register");
    ASSERT_TRUE(f.ready());
    const auto dynamic = f.decode(encode_sopk(profile, "s_waitcnt_vmcnt", /*sdst=*/0, /*simm16=*/1),
                                  "s_waitcnt_vmcnt");
    const auto immediate = f.decode(
        encode_sopk(profile, "s_waitcnt_vmcnt", /*sdst=*/125, /*simm16=*/0x40), "s_waitcnt_vmcnt");
    ASSERT_TRUE(dynamic && immediate);
    const auto unknown = WaitCounterPolicy::explicit_wait_fields(*dynamic, profile.arch);
    ASSERT_TRUE(unknown.succeeded());
    // Without the executing wave's SGPR, a static checker cannot prove a threshold.
    ASSERT_TRUE(unknown.value());
    for (const auto &field : *unknown.value()) {
      EXPECT_FALSE(field);
    }
    const auto zero = WaitCounterPolicy::explicit_wait_fields(*immediate, profile.arch);
    ASSERT_TRUE(zero.succeeded() && zero.value());
    const auto load = static_cast<size_t>(WaitCounterKind::Load);
    EXPECT_EQ((*zero.value())[load], 0u);
    // Adding SIMM16 to the SGPR wraps at the counter width: (63 + 1) & 0x3f == 0.
    f.cu->write_sgpr(f.sgpr_base(), 63);
    f.wf->wait_counters().vmcnt = 1;
    ASSERT_TRUE(f.cu->execute_instruction(dynamic.get(), *f.wf).succeeded());
    const auto resolved = WaitCounterPolicy::executed_wait_fields(
        *dynamic, profile.arch, f.wf->wait_target().gfx10_wait_fields());
    ASSERT_TRUE(resolved.succeeded() && resolved.value());
    EXPECT_EQ((*resolved.value())[load], 0u);
    EXPECT_EQ(f.wf->wait_target().vmcnt, 0u);
    EXPECT_EQ(f.wf->state(), amdgpu::WfState::WAITCNT);
    f.wf->wait_counters().vmcnt = 0;
    f.wf->set_state(amdgpu::WfState::RUNNING);
    f.wf->wait_for({.expcnt = 0});
    f.wf->wait_counters().expcnt = 1;
    EXPECT_TRUE(f.cu->execute_instruction(immediate.get(), *f.wf).succeeded());
    EXPECT_EQ(f.wf->state(), amdgpu::WfState::RUNNING);
    f.wf->wait_counters().expcnt = 0;
  }
}

TEST(ScalarSccTest, Rdna2HwregsUseTheExecutingWavesState) {
  const auto profile =
      std::ranges::find(kScalarSccProfiles, rocjitsu::IsaFamily::Rdna2, &ScalarSccProfile::arch);
  ASSERT_NE(profile, kScalarSccProfiles.end());
  ScalarSccFixture f(*profile, "hwreg");
  ASSERT_TRUE(f.ready());
  f.wf->set_lds_base(512);
  f.wf->set_lds_size(4096);
  f.wf->wait_counters().vmcnt = 45;
  f.wf->wait_counters().vscnt = 12;
  f.wf->wait_counters().expcnt = 2;
  f.wf->wait_counters().lgkmcnt = 5;
  f.wf->set_apertures(0x1234000000000000ull, 0x12340000ffffffffull, 0xabcd000000000000ull,
                      0xabcd0000ffffffffull, /*override_launch=*/true);
  f.cu->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
    return amdgpu::ComputeUnitCore::TrapHandlerConfig{.tba = 0x3456789abc00, .tma = 0x123456778800};
  });
  for (const auto &[id, expected] :
       {std::pair{6u, 0x10002u}, std::pair{7u, 0x3080052du}, std::pair{15u, 0x1234abcdu},
        std::pair{16u, 0x56789abcu}, std::pair{17u, 0x34u}, std::pair{18u, 0x34567788u},
        std::pair{19u, 0x12u}, std::pair{25u, 0u}}) {
    SCOPED_TRACE(id);
    const auto read =
        f.decode(encode_sopk(*profile, "s_getreg_b32", 2, id | (31u << 11)), "s_getreg_b32");
    ASSERT_TRUE(read);
    EXPECT_TRUE(f.cu->execute_instruction(read.get(), *f.wf).succeeded());
    EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 2), expected);
  }
  for (unsigned i = 0; i < 2; ++i) {
    const auto read = f.decode(encode_sopk(*profile, "s_getreg_b32", 2 + i, (18 + i) | (31u << 11)),
                               "s_getreg_b32");
    ASSERT_TRUE(read);
    ASSERT_TRUE(f.cu->execute_instruction(read.get(), *f.wf).succeeded());
  }
  const auto encoded_tma = uint64_t{f.cu->read_sgpr(f.sgpr_base() + 2)} |
                           (uint64_t{f.cu->read_sgpr(f.sgpr_base() + 3)} << 32);
  EXPECT_EQ(encoded_tma << 8, 0x123456778800ull);
}

TEST(ScalarSccTest, RdnaApertureSourcesSelectTheLowWordOfTheAddress) {
  for (const auto &profile : kScalarSccProfiles) {
    if (!arch_is_rdna(profile.arch)) {
      continue;
    }
    ScalarSccFixture f(profile, "aperture");
    ASSERT_TRUE(f.ready());
    f.wf->set_apertures(0x1234000000000000ull, 0x12340000ffffffffull, 0xabcd000000000000ull,
                        0xabcd0000ffffffffull, /*override_launch=*/true);
    for (const auto &[selector, address] : {std::pair{235u, f.wf->shared_aperture_base()},
                                            std::pair{236u, f.wf->shared_aperture_limit()},
                                            std::pair{237u, f.wf->private_aperture_base()},
                                            std::pair{238u, f.wf->private_aperture_limit()}}) {
      SCOPED_TRACE(selector);
      for (std::string_view mnemonic : {"s_mov_b32", "s_mov_b64"}) {
        const auto read = f.decode(encode_sop1(profile, mnemonic, 2, selector), mnemonic);
        ASSERT_TRUE(read);
        EXPECT_TRUE(f.cu->execute_instruction(read.get(), *f.wf).succeeded());
        EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 2), static_cast<uint32_t>(address));
        if (mnemonic == "s_mov_b64") {
          EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 3), address >> 32);
        }
      }
    }
  }
}

TEST(ScalarSccTest, Cdna1ReadsUnallocatedSourcesAndZeroPredicates) {
  ScalarSccFixture f(kScalarSccProfiles.front(), "scalar_sources", /*wave_size=*/0,
                     /*num_sgprs=*/32);
  ASSERT_TRUE(f.ready());
  f.cu->write_sgpr(f.sgpr_base(), 0x12345678);
  f.cu->write_sgpr(f.sgpr_base() + 1, 0xabcdef01);
  f.wf->write_exec(0);
  f.wf->set_vcc_raw(0);
  for (const auto &[selector, expected] : std::array<std::pair<unsigned, uint64_t>, 3>{
           {{40, 0xabcdef0112345678ULL}, {251, 1}, {252, 1}}}) {
    auto mov = f.decode({0xbe840100u | selector, 0}, "s_mov_b64");
    ASSERT_TRUE(mov);
    ASSERT_TRUE(f.cu->execute_instruction(mov.get(), *f.wf).succeeded());
    EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 4), static_cast<uint32_t>(expected));
    EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 5), expected >> 32);
  }
  auto mov = f.decode({0xbe840028, 0}, "s_mov_b32"); // s4, s40
  ASSERT_TRUE(mov);
  ASSERT_TRUE(f.cu->execute_instruction(mov.get(), *f.wf).succeeded());
  EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 4), 0x12345678u);
}

TEST(ScalarSccTest, CdnaForkConsumesOneSharedLiteralWord) {
  struct ForkCase {
    uint32_t word, register_value, literal, target;
  };
  constexpr ForkCase cases[] = {
      {0x948000ffu, 0x200, 0x100, 0x200}, // Literal mask, SGPR target.
      {0x9480ff00u, 0x100, 0x200, 0x200}, // SGPR mask, literal target.
      {0x9480ffffu, 0, 0x100, 0x100},     // One literal shared by both sources.
  };
  for (const auto &profile : kScalarSccProfiles) {
    if (profile.arch > rocjitsu::IsaFamily::Cdna4) {
      continue;
    }
    SCOPED_TRACE(profile.name);
    ScalarSccFixture f(profile, "fork_literal");
    ASSERT_TRUE(f.ready());
    f.cu->write_sgpr(f.sgpr_base() + 1, 0);
    for (const auto &c : cases) {
      SCOPED_TRACE(c.word);
      f.cu->write_sgpr(f.sgpr_base(), c.register_value);
      auto fork = f.decode({c.word, c.literal}, "s_cbranch_g_fork");
      ASSERT_TRUE(fork);
      EXPECT_EQ(fork->size(), 8u);
      f.wf->pc = 0x400;
      f.wf->write_exec(0x100);
      ASSERT_TRUE(f.cu->execute_instruction(fork.get(), *f.wf).succeeded());
      EXPECT_EQ(f.wf->pc + fork->size(), c.target);
      EXPECT_EQ(f.wf->cond_stack_ptr(), 0u);
    }
  }
}

TEST(ScalarSccTest, Cdna1ConditionalDebugBranchesReadBothStatusFlags) {
  ScalarSccFixture f(kScalarSccProfiles.front(), "debug_branches");
  ASSERT_TRUE(f.ready());
  constexpr std::array names{"s_cbranch_cdbgsys", "s_cbranch_cdbguser", "s_cbranch_cdbgsys_or_user",
                             "s_cbranch_cdbgsys_and_user"};
  for (unsigned flags = 0; flags < 4; ++flags) {
    f.wf->set_status_raw(flags << 20);
    const std::array expected{bool(flags & 2), bool(flags & 1), flags != 0, flags == 3};
    for (unsigned i = 0; i < names.size(); ++i) {
      auto branch = f.decode({0xbf970002u + (i << 16), 0}, names[i]);
      ASSERT_TRUE(branch);
      EXPECT_TRUE(branch->writes_pc());
      f.wf->pc = 0x100;
      ASSERT_TRUE(f.cu->execute_instruction(branch.get(), *f.wf).succeeded());
      EXPECT_EQ(f.wf->pc + branch->size(), expected[i] ? 0x10cu : 0x104u);
    }
  }
}

TEST(ScalarSccTest, Cdna1RestrictsShaderWritesToTrapTemporaryPairs) {
  ScalarSccFixture f(kScalarSccProfiles.front(), "trap_temporaries");
  ASSERT_TRUE(f.ready());
  auto mov = f.decode({0xbeec0181u, 0}, "s_mov_b64"); // ttmp[0:1], 1
  ASSERT_TRUE(mov);
  f.wf->set_ttmp(0, 12);
  f.wf->set_ttmp(1, 34);
  ASSERT_TRUE(f.cu->execute_instruction(mov.get(), *f.wf).succeeded());
  EXPECT_EQ(f.wf->ttmp(0), 12u);
  EXPECT_EQ(f.wf->ttmp(1), 34u);
  f.wf->set_in_trap_handler(true);
  ASSERT_TRUE(f.cu->execute_instruction(mov.get(), *f.wf).succeeded());
  EXPECT_EQ(f.wf->ttmp(0), 1u);
  EXPECT_EQ(f.wf->ttmp(1), 0u);
  auto rfe = f.decode({0x95800200u, 0}, "s_rfe_restore_b64"); // s[0:1], s2
  ASSERT_TRUE(rfe);
  f.cu->write_sgpr(f.sgpr_base(), 0x100);
  f.cu->write_sgpr(f.sgpr_base() + 1, 0);
  ASSERT_TRUE(f.cu->execute_instruction(rfe.get(), *f.wf).succeeded());
  EXPECT_EQ(f.wf->pc + rfe->size(), 0x100u);
  EXPECT_FALSE(f.wf->in_trap_handler());
  EXPECT_EQ(f.wf->status_raw() & (1u << 5), 0u);
}

TEST(ScalarSccTest, Cdna1TrapDrainsCountersBeforeEnteringConfiguredHandler) {
  ScalarSccFixture f(kScalarSccProfiles.front(), "trap_order");
  ASSERT_TRUE(f.ready());
  f.cu->set_functional_quantum(1);
  constexpr uint64_t trap_pc = 0x1000, handler = 0x2000;
  f.gpu_mem.write32(trap_pc, 0xbf920007u);     // s_trap 7
  f.gpu_mem.write32(handler, 0xb8840142u);     // s_getreg_b32 s4, hwreg(STATUS,5,1)
  f.gpu_mem.write32(handler + 4, 0xb885f810u); // s5 = TBA_LO
  f.gpu_mem.write32(handler + 8, 0xb886f812u); // s6 = TMA_LO
  f.cu->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
    return amdgpu::ComputeUnitCore::TrapHandlerConfig{handler, 0x3000, true};
  });
  f.wf->pc = trap_pc;
  f.wf->wait_counters().vmcnt = 1;
  f.cu->step();
  EXPECT_FALSE(f.wf->in_trap_handler());
  EXPECT_EQ(f.wf->pc, trap_pc);
  f.wf->release_wait_counter(amdgpu::WaitCounterType::VMCNT);
  for (unsigned i = 0; i < 3 && !f.wf->in_trap_handler(); ++i) {
    f.cu->step();
  }
  ASSERT_TRUE(f.wf->in_trap_handler());
  ASSERT_EQ(f.wf->pc, handler);
  f.cu->step();
  f.cu->step();
  f.cu->step();
  EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 4), 1u);
  EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 5), handler >> 8);
  EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 6), 0x3000u >> 8);
}

TEST(ScalarSccTest, Cdna1TrapRetiresImplicitMemoryWaitOnlyOnHandlerEntry) {
  constexpr uint64_t program = 0x1000, handler = 0x2000, data = 0x3000;
  for (bool install_handler : {false, true}) {
    SCOPED_TRACE(install_handler);
    ScalarSccFixture f(kScalarSccProfiles.front(), "trap_wait_check");
    ASSERT_TRUE(f.ready());
    f.cu->set_functional_quantum(1);
    f.l2.set_backing_memory(&f.gpu_mem);
    f.gpu_mem.write32(data, 123);
    f.gpu_mem.write32(program, 0xc0020200u); // s_load_dword s8, s[0:1], 0
    f.gpu_mem.write32(program + 4, 0);
    f.gpu_mem.write32(program + 8, 0xbf920007u);  // s_trap 7
    f.gpu_mem.write32(program + 12, 0xbe890008u); // s_mov_b32 s9, s8
    f.gpu_mem.write32(handler, 0xbe890008u);
    if (install_handler) {
      f.cu->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
        return amdgpu::ComputeUnitCore::TrapHandlerConfig{handler, 0, false};
      });
    }
    f.cu->write_sgpr(f.sgpr_base(), data);
    f.cu->write_sgpr(f.sgpr_base() + 1, 0);
    f.wf->pc = program;
    f.cu->step();
    ASSERT_EQ(f.wf->pc, program + 8);
    ASSERT_NE(f.wf->memory_wait_scoreboard(), nullptr);
    ASSERT_FALSE(f.wf->memory_wait_scoreboard()->empty());
    const uint64_t consumer = install_handler ? handler : program + 12;
    for (unsigned i = 0; i < 8 && f.wf->pc != consumer; ++i) {
      f.cu->step();
    }
    ASSERT_EQ(f.wf->pc, consumer);
    f.cu->step();
    EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 9), 123u);
    EXPECT_EQ(f.cu->memory_wait_diagnostic_count(), install_handler ? 0u : 1u);
  }
}

TEST(ScalarSccTest, Gfx10AluTrapRetiresImplicitMemoryWaitOnHandlerEntry) {
  constexpr uint64_t program = 0x1000, handler = 0x2000, data = 0x3000;
  enum class Entry { STrap, AluImmediate, AluDeferred, AluWithoutHandler };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    for (auto entry :
         {Entry::STrap, Entry::AluImmediate, Entry::AluDeferred, Entry::AluWithoutHandler}) {
      SCOPED_TRACE(testing::Message()
                   << static_cast<int>(arch) << " entry " << static_cast<int>(entry));
      auto profile = std::ranges::find(kScalarSccProfiles, arch, &ScalarSccProfile::arch);
      // Mode 3 reports the gfx10 CLAMP-signaling INVALID of a NaN compare operand.
      ScalarSccFixture f(*profile, "alu_trap_wait_check", 0, 106,
                         {amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
      ASSERT_TRUE(f.ready());
      f.cu->set_functional_quantum(1);
      f.l2.set_backing_memory(&f.gpu_mem);
      f.gpu_mem.write32(data, 123);
      f.gpu_mem.write32(program, 0xf4000200u); // s_load_dword s8, s[0:1], 0
      f.gpu_mem.write32(program + 4, 0xfa000000u);
      if (entry == Entry::STrap) {
        f.gpu_mem.write32(program + 8, 0xbf920007u);  // s_trap 7
        f.gpu_mem.write32(program + 12, 0xbf800000u); // s_nop 0
      } else {
        f.gpu_mem.write32(program + 8, 0xd4008004u); // v_cmp_f_f32_e64 s[4:5], v1, v2 clamp
        f.gpu_mem.write32(program + 12, 0x00020501u);
      }
      f.gpu_mem.write32(program + 16, 0xbe890308u); // s_mov_b32 s9, s8
      f.gpu_mem.write32(handler, 0xbe890308u);
      if (entry != Entry::AluWithoutHandler) {
        f.cu->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
          return amdgpu::ComputeUnitCore::TrapHandlerConfig{handler, 0, false};
        });
      }
      f.wf->set_exec(1);
      // MODE.EXCP_EN.INVALID; the NaN operand signals INVALID under CLAMP.
      f.wf->set_mode_raw(1u << 12);
      f.cu->write_vgpr(f.wf->vgpr_alloc().base + 1, 0, 0x7fc00000);
      f.cu->write_vgpr(f.wf->vgpr_alloc().base + 2, 0, 0x3f800000);
      f.cu->write_sgpr(f.sgpr_base(), data);
      f.cu->write_sgpr(f.sgpr_base() + 1, 0);
      f.wf->pc = program;
      f.cu->step();
      ASSERT_EQ(f.wf->pc, program + 8);
      ASSERT_NE(f.wf->memory_wait_scoreboard(), nullptr);
      ASSERT_FALSE(f.wf->memory_wait_scoreboard()->empty());
      if (entry == Entry::AluDeferred) {
        f.wf->wait_counters().increment(amdgpu::WaitCounterType::LGKMCNT);
        f.cu->step();
        ASSERT_EQ(f.wf->pc, program + 16);
        ASSERT_TRUE(f.wf->alu_trap_pending());
        f.cu->step();
        ASSERT_EQ(f.wf->pc, program + 16);
        f.wf->release_wait_counter(amdgpu::WaitCounterType::LGKMCNT);
      }
      const uint64_t consumer = entry == Entry::AluWithoutHandler ? program + 16 : handler;
      f.cu->step();
      ASSERT_EQ(f.wf->pc, consumer);
      EXPECT_EQ(f.wf->in_trap_handler(), entry != Entry::AluWithoutHandler);
      f.cu->step();
      EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 9), 123u);
      EXPECT_EQ(f.cu->memory_wait_diagnostic_count(), entry == Entry::AluWithoutHandler ? 1u : 0u);
    }
  }
}

TEST(ScalarSccTest, Cdna1ShaderHaltStopsNextInstruction) {
  ScalarSccFixture f(kScalarSccProfiles.front(), "shader_halt");
  ASSERT_TRUE(f.ready());
  f.cu->set_functional_quantum(1);
  f.wf->pc = 0x1000;
  f.gpu_mem.write32(0x1000, 0xbf8f0003u); // s_setprio 3
  f.gpu_mem.write32(0x1004, 0xbf8d0001u); // s_sethalt 1
  f.gpu_mem.write32(0x1008, 0xb004007bu); // s_movk_i32 s4,123
  f.cu->step();
  EXPECT_EQ((f.wf->status_raw() >> 3) & 3u, 3u);
  f.cu->step();
  EXPECT_TRUE(f.wf->debug_halted());
  EXPECT_TRUE(f.wf->status_halt());
  f.cu->step();
  EXPECT_EQ(f.wf->pc, 0x1008u);
  EXPECT_EQ(f.cu->read_sgpr(f.sgpr_base() + 4), 0u);
}

class WrexecPair {
public:
  WrexecDialect dialect;
  std::string_view first;
  std::string_view second;
  bool is_b64;
};

constexpr std::array<WrexecPair, 4> kWrexecPairs{{
    {WrexecDialect::Andn, "s_andn1_wrexec_b32", "s_andn2_wrexec_b32", false},
    {WrexecDialect::Andn, "s_andn1_wrexec_b64", "s_andn2_wrexec_b64", true},
    {WrexecDialect::AndNot, "s_and_not0_wrexec_b32", "s_and_not1_wrexec_b32", false},
    {WrexecDialect::AndNot, "s_and_not0_wrexec_b64", "s_and_not1_wrexec_b64", true},
}};

bool profile_expects_wrexec_pair(const ScalarSccProfile &profile, const WrexecPair &pair) {
  return profile.wrexec_dialect == pair.dialect && (pair.is_b64 || profile.has_wrexec_b32);
}

bool expect_wrexec_availability(const ScalarSccProfile &profile, const WrexecPair &pair) {
  const bool expected = profile_expects_wrexec_pair(profile, pair);
  const bool first_available = profile.find_encoding(pair.first).has_value();
  const bool second_available = profile.find_encoding(pair.second).has_value();
  EXPECT_EQ(first_available, expected) << profile.name << " " << pair.first;
  EXPECT_EQ(second_available, expected) << profile.name << " " << pair.second;
  return first_available && second_available;
}

void expect_wrexec_def_use(const ScalarSccProfile &profile, const WrexecPair &pair) {
  auto decoder = Decoder::create(profile.arch);
  ASSERT_NE(decoder, nullptr) << profile.name;

  constexpr uint32_t kSourceSgpr = 0;
  constexpr uint32_t kDestSgpr = 4;
  const uint8_t width = pair.is_b64 ? 2 : 1;
  for (const auto mnemonic : {pair.first, pair.second}) {
    const auto words = encode_sop1(profile, mnemonic, kDestSgpr, kSourceSgpr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr) << profile.name << " " << mnemonic;
    ASSERT_EQ(std::string_view(inst->mnemonic()), mnemonic) << profile.name;

    const RegisterRef source{RegClass::SGPR, kSourceSgpr, width};
    const RegisterRef destination{RegClass::SGPR, kDestSgpr, width};
    // The implicit EXEC read/write and SCC def are fieldless special operands
    // (to_register_ref() == nullopt): they become singleton special members of
    // the def/use sets, but stay out of the ordinary projection asserted below.
    // The field-bearing SGPR source/dest stay at index 0.
    ASSERT_EQ(inst->num_src_operands(), 2) << profile.name << " " << mnemonic;
    ASSERT_EQ(inst->num_dst_operands(), 3) << profile.name << " " << mnemonic;
    EXPECT_EQ(inst->src_operand(0)->to_register_ref(), source) << profile.name << " " << mnemonic;
    EXPECT_EQ(inst->dst_operand(0)->to_register_ref(), destination)
        << profile.name << " " << mnemonic;
    for (uint8_t i = 1; i < inst->num_src_operands(); ++i) {
      EXPECT_TRUE(inst->src_operand(i)->is_fieldless()) << profile.name << " " << mnemonic;
      EXPECT_FALSE(inst->src_operand(i)->to_register_ref()) << profile.name << " " << mnemonic;
    }
    for (uint8_t i = 1; i < inst->num_dst_operands(); ++i) {
      EXPECT_TRUE(inst->dst_operand(i)->is_fieldless()) << profile.name << " " << mnemonic;
      EXPECT_FALSE(inst->dst_operand(i)->to_register_ref()) << profile.name << " " << mnemonic;
    }

    const InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.uses.contains(source)) << profile.name << " " << mnemonic;
    EXPECT_FALSE(def_use.uses.contains(destination)) << profile.name << " " << mnemonic;
    EXPECT_TRUE(def_use.defs.contains(destination)) << profile.name << " " << mnemonic;
    EXPECT_FALSE(def_use.defs.contains(source)) << profile.name << " " << mnemonic;
    EXPECT_EQ(def_use.uses.ordinary_size(), static_cast<size_t>(width))
        << profile.name << " " << mnemonic;
    EXPECT_EQ(def_use.defs.ordinary_size(), static_cast<size_t>(width))
        << profile.name << " " << mnemonic;

    // wrexec reads and writes EXEC and sets SCC: these fieldless special
    // operands are singleton members of the def/use sets (outside the ordinary
    // projection asserted above).
    EXPECT_TRUE(def_use.uses.contains(RegisterRef{RegClass::EXEC, 0, 1}))
        << profile.name << " " << mnemonic;
    EXPECT_TRUE(def_use.defs.contains(RegisterRef{RegClass::EXEC, 0, 1}))
        << profile.name << " " << mnemonic;
    EXPECT_TRUE(def_use.defs.contains(RegisterRef{RegClass::SCC, 0, 1}))
        << profile.name << " " << mnemonic;
  }
}

void run_wrexec_scc_cases(const ScalarSccProfile &profile, const WrexecPair &pair) {
  ScalarSccFixture fixture(profile, "wrexec_scc");
  ASSERT_TRUE(fixture.ready()) << profile.name;

  class Case {
  public:
    std::string_view mnemonic;
    uint64_t old_exec;
    uint64_t src;
    uint64_t expected;
  };

  const uint64_t mask = pair.is_b64 ? ~uint64_t{0} : uint64_t{0xFFFFFFFFu};
  const std::array<Case, 4> cases{{
      {pair.first, 0x00FF00FF00FF00FFULL, 0x000F000F000F000FULL, 0x00F000F000F000F0ULL & mask},
      {pair.first, 0x00FF00FF00FF00FFULL, ~uint64_t{0}, 0u},
      {pair.second, 0x0F0F0F0F0F0F0F0FULL, 0xF0F0F0F0F0F0F0F0ULL, 0xF0F0F0F0F0F0F0F0ULL & mask},
      {pair.second, ~uint64_t{0}, 0xF0F0F0F0F0F0F0F0ULL, 0u},
  }};

  constexpr uint32_t kSourceSgpr = 0;
  constexpr uint32_t kDestSgpr = 4;
  constexpr uint32_t kSourceHighSentinel = 0xA5A55A5Au;
  constexpr uint32_t kDestHighSentinel = 0x5A5AA5A5u;
  constexpr uint32_t kExecHighSentinel = 0xC3C33C3Cu;
  const uint32_t sb = fixture.sgpr_base();
  for (const auto &test_case : cases) {
    const auto words = encode_sop1(profile, test_case.mnemonic, kDestSgpr, kSourceSgpr);
    auto inst = fixture.decode(words, test_case.mnemonic);
    ASSERT_NE(inst, nullptr) << profile.name;

    fixture.cu->write_sgpr(sb + kSourceSgpr, static_cast<uint32_t>(test_case.src));
    fixture.cu->write_sgpr(sb + kSourceSgpr + 1, pair.is_b64
                                                     ? static_cast<uint32_t>(test_case.src >> 32)
                                                     : kSourceHighSentinel);
    fixture.cu->write_sgpr(sb + kDestSgpr, 0xBAD0D57u);
    fixture.cu->write_sgpr(sb + kDestSgpr + 1, kDestHighSentinel);
    const uint64_t raw_exec = pair.is_b64 ? test_case.old_exec
                                          : (static_cast<uint64_t>(kExecHighSentinel) << 32) |
                                                (test_case.old_exec & 0xFFFFFFFFULL);
    fixture.wf->set_exec_raw(raw_exec);
    const bool expected_scc = test_case.expected != 0;
    fixture.wf->write_scc(!expected_scc);
    EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());

    uint64_t actual = fixture.cu->read_sgpr(sb + kDestSgpr);
    if (pair.is_b64) {
      actual |= static_cast<uint64_t>(fixture.cu->read_sgpr(sb + kDestSgpr + 1)) << 32;
      EXPECT_EQ(fixture.wf->exec_raw(), test_case.expected)
          << profile.name << " " << test_case.mnemonic;
    } else {
      EXPECT_EQ(fixture.cu->read_sgpr(sb + kSourceSgpr + 1), kSourceHighSentinel)
          << profile.name << " " << test_case.mnemonic;
      EXPECT_EQ(fixture.cu->read_sgpr(sb + kDestSgpr + 1), kDestHighSentinel)
          << profile.name << " " << test_case.mnemonic;
      EXPECT_EQ(static_cast<uint32_t>(fixture.wf->exec_raw() >> 32), kExecHighSentinel)
          << profile.name << " " << test_case.mnemonic;
    }
    EXPECT_EQ(actual, test_case.expected) << profile.name << " " << test_case.mnemonic;
    const uint64_t lane_mask = fixture.wf->wf_size() == 64 ? ~uint64_t{0} : uint64_t{0xFFFFFFFFu};
    EXPECT_EQ(fixture.wf->exec(), test_case.expected & lane_mask)
        << profile.name << " " << test_case.mnemonic;
    fixture.expect_scc_consumer(expected_scc, test_case.mnemonic);
  }
}

TEST(ScalarSccTest, B32ExecInstructionsPreserveTheOtherHalfOfAWave) {
  for (const auto &profile : kScalarSccProfiles) {
    if (!profile.has_wrexec_b32) {
      continue;
    }
    SCOPED_TRACE(profile.name);
    // The CDNA5 ISA exposes these B32 operations on wave32.
    const uint32_t wave_size = profile.arch == rocjitsu::IsaFamily::Cdna5 ? 32 : 64;
    ScalarSccFixture fixture(profile, "b32_exec", wave_size);
    ASSERT_TRUE(fixture.ready());
    const char *wrexec = profile.wrexec_dialect == WrexecDialect::Andn ? "s_andn1_wrexec_b32"
                                                                       : "s_and_not0_wrexec_b32";
    for (const std::string_view mnemonic : {"s_and_saveexec_b32", wrexec}) {
      SCOPED_TRACE(mnemonic);
      auto inst = fixture.decode(encode_sop1(profile, mnemonic, 4, 0), mnemonic);
      ASSERT_NE(inst, nullptr);
      const uint64_t high = wave_size == 64 ? uint64_t{0xdeadbeef} << 32 : 0;
      fixture.wf->set_exec_raw(high | 15);
      fixture.cu->write_sgpr(fixture.sgpr_base(), mnemonic == "s_and_saveexec_b32" ? 0 : 15);
      ASSERT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
      EXPECT_EQ(fixture.wf->exec_raw(), high);
      EXPECT_FALSE(fixture.wf->read_scc());
      EXPECT_EQ(fixture.cu->read_sgpr(fixture.sgpr_base() + 4),
                mnemonic == "s_and_saveexec_b32" ? 15u : 0u);
    }
  }
}

TEST(ScalarSccTest, Gfx10WaitUsesTheRegisterAndForgetsEarlierCounterLimits) {
  for (const auto &profile : kScalarSccProfiles) {
    if (profile.arch != rocjitsu::IsaFamily::Rdna1 && profile.arch != rocjitsu::IsaFamily::Rdna2) {
      continue;
    }
    ScalarSccFixture f(profile, "gfx10_wait");
    ASSERT_TRUE(f.ready());
    auto vm = f.decode(encode_sopk(profile, "s_waitcnt_vmcnt", /*sdst=*/4, /*simm16=*/2),
                       "s_waitcnt_vmcnt");
    auto ds = f.decode(encode_sopk(profile, "s_waitcnt_lgkmcnt", /*sdst=*/4, /*simm16=*/1),
                       "s_waitcnt_lgkmcnt");
    ASSERT_NE(vm, nullptr);
    ASSERT_NE(ds, nullptr);
    f.cu->write_sgpr(f.sgpr_base() + 4, 63);
    ASSERT_TRUE(f.cu->execute_instruction(vm.get(), *f.wf).succeeded());
    EXPECT_EQ(f.wf->wait_target().vmcnt, 1u);
    f.wf->wait_counters().vmcnt = 2;
    ASSERT_TRUE(f.cu->execute_instruction(ds.get(), *f.wf).succeeded());
    EXPECT_EQ(f.wf->wait_target().lgkmcnt, 0u);
    EXPECT_EQ(f.wf->state(), amdgpu::WfState::RUNNING);
    f.wf->wait_counters().vmcnt = 0;
  }
}

TEST(ScalarSccTest, WrexecWritesDestinationExecAndScc) {
  for (const auto &profile : kScalarSccProfiles) {
    for (const auto &candidate : kWrexecPairs) {
      const bool expected = profile_expects_wrexec_pair(profile, candidate);
      const bool available = expect_wrexec_availability(profile, candidate);
      if (expected && available) {
        run_wrexec_scc_cases(profile, candidate);
      }
    }
  }
}

TEST(ScalarSccTest, WrexecRegisterDefUseMatchesArchitectureMatrix) {
  for (const auto &profile : kScalarSccProfiles) {
    for (const auto &candidate : kWrexecPairs) {
      const bool expected = profile_expects_wrexec_pair(profile, candidate);
      const bool available = expect_wrexec_availability(profile, candidate);
      if (expected && available) {
        expect_wrexec_def_use(profile, candidate);
      }
    }
  }
}

enum class SaveexecOp {
  And,
  Or,
  Xor,
  ExecAndNotSrc,
  ExecOrNotSrc,
  SrcAndNotExec,
  SrcOrNotExec,
  Nand,
  Nor,
  Xnor,
};

class SaveexecVariant {
public:
  std::string_view mnemonic_stem;
  SaveexecOp operation;
};

constexpr std::array<SaveexecVariant, 14> kSaveexecVariants{{
    {"s_and_saveexec", SaveexecOp::And},
    {"s_or_saveexec", SaveexecOp::Or},
    {"s_xor_saveexec", SaveexecOp::Xor},
    {"s_andn1_saveexec", SaveexecOp::ExecAndNotSrc},
    {"s_orn1_saveexec", SaveexecOp::ExecOrNotSrc},
    {"s_andn2_saveexec", SaveexecOp::SrcAndNotExec},
    {"s_orn2_saveexec", SaveexecOp::SrcOrNotExec},
    {"s_and_not0_saveexec", SaveexecOp::ExecAndNotSrc},
    {"s_or_not0_saveexec", SaveexecOp::ExecOrNotSrc},
    {"s_and_not1_saveexec", SaveexecOp::SrcAndNotExec},
    {"s_or_not1_saveexec", SaveexecOp::SrcOrNotExec},
    {"s_nand_saveexec", SaveexecOp::Nand},
    {"s_nor_saveexec", SaveexecOp::Nor},
    {"s_xnor_saveexec", SaveexecOp::Xnor},
}};

uint64_t evaluate_saveexec(SaveexecOp operation, uint64_t old_exec, uint64_t src) {
  switch (operation) {
  case SaveexecOp::And:
    return old_exec & src;
  case SaveexecOp::Or:
    return old_exec | src;
  case SaveexecOp::Xor:
    return old_exec ^ src;
  case SaveexecOp::ExecAndNotSrc:
    return old_exec & ~src;
  case SaveexecOp::ExecOrNotSrc:
    return old_exec | ~src;
  case SaveexecOp::SrcAndNotExec:
    return src & ~old_exec;
  case SaveexecOp::SrcOrNotExec:
    return src | ~old_exec;
  case SaveexecOp::Nand:
    return ~(old_exec & src);
  case SaveexecOp::Nor:
    return ~(old_exec | src);
  case SaveexecOp::Xnor:
    return ~(old_exec ^ src);
  }
  return 0;
}

std::pair<uint64_t, uint64_t> zero_result_saveexec_inputs(SaveexecOp operation) {
  constexpr uint64_t kAll = ~uint64_t{0};
  switch (operation) {
  case SaveexecOp::And:
  case SaveexecOp::Or:
    return {0, 0};
  case SaveexecOp::Xor:
  case SaveexecOp::ExecAndNotSrc:
  case SaveexecOp::SrcAndNotExec:
  case SaveexecOp::Nand:
    return {kAll, kAll};
  case SaveexecOp::ExecOrNotSrc:
    return {0, kAll};
  case SaveexecOp::SrcOrNotExec:
  case SaveexecOp::Nor:
    return {kAll, 0};
  case SaveexecOp::Xnor:
    return {0, kAll};
  }
  return {0, 0};
}

void run_saveexec_case(ScalarSccFixture &fixture, const ScalarSccProfile &profile,
                       const SaveexecVariant &variant, bool is_b64, uint64_t old_exec, uint64_t src,
                       uint32_t sdst = 4) {
  constexpr uint32_t kHighSentinel = 0xA5A55A5Au;
  const uint64_t width_mask = is_b64 ? ~uint64_t{0} : uint64_t{0xFFFFFFFFu};
  old_exec &= width_mask;
  src &= width_mask;
  const uint64_t expected = evaluate_saveexec(variant.operation, old_exec, src) & width_mask;
  const std::string mnemonic = std::string(variant.mnemonic_stem) + (is_b64 ? "_b64" : "_b32");
  const auto words = encode_sop1(profile, mnemonic, sdst, /*ssrc0=*/0);
  auto inst = fixture.decode(words, mnemonic);
  ASSERT_NE(inst, nullptr) << profile.name;

  const uint32_t sb = fixture.sgpr_base();
  fixture.cu->write_sgpr(sb, static_cast<uint32_t>(src));
  if (is_b64) {
    fixture.cu->write_sgpr(sb + 1, static_cast<uint32_t>(src >> 32));
  } else {
    fixture.cu->write_sgpr(sb + sdst + 1, kHighSentinel);
  }

  const uint64_t initial_raw_exec =
      is_b64 ? old_exec : (static_cast<uint64_t>(kHighSentinel) << 32) | old_exec;
  fixture.wf->set_exec_raw(initial_raw_exec);
  fixture.wf->write_scc(expected == 0);
  EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());

  if (is_b64) {
    const uint64_t saved = fixture.cu->read_sgpr(sb + sdst) |
                           (static_cast<uint64_t>(fixture.cu->read_sgpr(sb + sdst + 1)) << 32);
    EXPECT_EQ(saved, old_exec) << profile.name << " " << mnemonic;
    EXPECT_EQ(fixture.wf->exec_raw(), expected) << profile.name << " " << mnemonic;
  } else {
    EXPECT_EQ(fixture.cu->read_sgpr(sb + sdst), static_cast<uint32_t>(old_exec))
        << profile.name << " " << mnemonic;
    EXPECT_EQ(fixture.cu->read_sgpr(sb + sdst + 1), kHighSentinel)
        << profile.name << " " << mnemonic;
    EXPECT_EQ(fixture.wf->exec_raw(), (static_cast<uint64_t>(kHighSentinel) << 32) | expected)
        << profile.name << " " << mnemonic;
  }

  const uint64_t lane_mask = fixture.wf->wf_size() == 64 ? ~uint64_t{0} : uint64_t{0xFFFFFFFFu};
  EXPECT_EQ(fixture.wf->exec(), expected & lane_mask) << profile.name << " " << mnemonic;
  fixture.expect_scc_consumer(expected != 0, mnemonic);
}

TEST(ScalarSccTest, SaveexecSupportsAliasedSourceAndDestination) {
  constexpr uint64_t kOldExec = 0x0F0FF0F00FF00FF0ULL;
  constexpr uint64_t kSource = 0x3333CCCC5555AAAAULL;
  const auto &variant = kSaveexecVariants.front();
  size_t b32_coverage = 0;
  size_t b64_coverage = 0;

  for (const auto &profile : kScalarSccProfiles) {
    ScalarSccFixture fixture(profile, "saveexec_alias");
    ASSERT_TRUE(fixture.ready()) << profile.name;

    for (const bool is_b64 : {false, true}) {
      const std::string mnemonic = std::string(variant.mnemonic_stem) + (is_b64 ? "_b64" : "_b32");
      if (!profile.find_encoding(mnemonic)) {
        continue;
      }

      run_saveexec_case(fixture, profile, variant, is_b64, kOldExec, kSource, /*sdst=*/0);
      ++(is_b64 ? b64_coverage : b32_coverage);
    }
  }

  EXPECT_GT(b32_coverage, 0u);
  EXPECT_GT(b64_coverage, 0u);
}

TEST(ScalarSccTest, SaveexecBooleanMatrixPreservesExecAndWritesScc) {
  constexpr uint64_t kDistinguishingOldExec = 0x0F0FF0F00FF00FF0ULL;
  constexpr uint64_t kDistinguishingSource = 0x3333CCCC5555AAAAULL;
  std::array<size_t, kSaveexecVariants.size()> b32_coverage{};
  std::array<size_t, kSaveexecVariants.size()> b64_coverage{};

  for (const auto &profile : kScalarSccProfiles) {
    ScalarSccFixture fixture(profile, "saveexec_boolean_scc");
    ASSERT_TRUE(fixture.ready()) << profile.name;

    for (size_t index = 0; index < kSaveexecVariants.size(); ++index) {
      const auto &variant = kSaveexecVariants[index];
      for (const bool is_b64 : {false, true}) {
        const std::string mnemonic =
            std::string(variant.mnemonic_stem) + (is_b64 ? "_b64" : "_b32");
        if (!profile.find_encoding(mnemonic)) {
          continue;
        }

        const uint64_t width_mask = is_b64 ? ~uint64_t{0} : uint64_t{0xFFFFFFFFu};
        ASSERT_NE(
            evaluate_saveexec(variant.operation, kDistinguishingOldExec, kDistinguishingSource) &
                width_mask,
            0u)
            << mnemonic;
        run_saveexec_case(fixture, profile, variant, is_b64, kDistinguishingOldExec,
                          kDistinguishingSource);

        const auto [zero_old_exec, zero_source] = zero_result_saveexec_inputs(variant.operation);
        ASSERT_EQ(evaluate_saveexec(variant.operation, zero_old_exec, zero_source) & width_mask, 0u)
            << mnemonic;
        run_saveexec_case(fixture, profile, variant, is_b64, zero_old_exec, zero_source);

        ++(is_b64 ? b64_coverage[index] : b32_coverage[index]);
      }
    }
  }

  for (size_t index = 0; index < kSaveexecVariants.size(); ++index) {
    EXPECT_GT(b32_coverage[index], 0u) << kSaveexecVariants[index].mnemonic_stem;
    EXPECT_GT(b64_coverage[index], 0u) << kSaveexecVariants[index].mnemonic_stem;
  }
}

std::string_view addk_mnemonic(const ScalarSccProfile &profile) {
  return require_first_supported(profile, {"s_addk_i32", "s_addk_co_i32"}, "ADDK");
}

void run_addk_scc_cases(const ScalarSccProfile &profile) {
  ScalarSccFixture fixture(profile, "addk_scc");
  ASSERT_TRUE(fixture.ready()) << profile.name;

  class Case {
  public:
    uint32_t initial;
    uint16_t immediate;
    uint32_t expected;
    bool expected_scc;
  };
  constexpr std::array<Case, 4> cases{{
      {0x7FFFFFFFu, 1u, 0x80000000u, true},
      {0xFFFFFFFFu, 1u, 0u, false},
      {0x80000000u, 0xFFFFu, 0x7FFFFFFFu, true},
      {5u, 0xFFFDu, 2u, false},
  }};

  const auto mnemonic = addk_mnemonic(profile);
  const uint32_t sb = fixture.sgpr_base();
  for (const auto &test_case : cases) {
    const auto words = encode_sopk(profile, mnemonic, /*sdst=*/4, test_case.immediate);
    auto inst = fixture.decode(words, mnemonic);
    ASSERT_NE(inst, nullptr) << profile.name;

    fixture.cu->write_sgpr(sb + 4, test_case.initial);
    fixture.wf->write_scc(!test_case.expected_scc);
    EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
    EXPECT_EQ(fixture.cu->read_sgpr(sb + 4), test_case.expected) << profile.name;
    fixture.expect_scc_consumer(test_case.expected_scc, mnemonic);
  }
}

TEST(ScalarSccTest, AddkUsesSignedOverflowAndFeedsSccConsumer) {
  for (const auto &profile : kScalarSccProfiles) {
    run_addk_scc_cases(profile);
  }
}

void run_mulk_cases(const ScalarSccProfile &profile) {
  ScalarSccFixture fixture(profile, "mulk");
  ASSERT_TRUE(fixture.ready()) << profile.name;

  class Case {
  public:
    uint32_t initial;
    uint16_t immediate;
    uint32_t expected;
  };
  constexpr std::array<Case, 4> cases{{
      {7u, 3u, 21u},
      {7u, 0xFFFDu, 0xFFFFFFEBu},
      {0x12345678u, 0u, 0u},
      {0x80000001u, 2u, 2u},
  }};

  const uint32_t sb = fixture.sgpr_base();
  for (const auto &test_case : cases) {
    const auto words = encode_sopk(profile, "s_mulk_i32", /*sdst=*/4, test_case.immediate);
    auto inst = fixture.decode(words, "s_mulk_i32");
    ASSERT_NE(inst, nullptr) << profile.name;

    for (const bool initial_scc : {false, true}) {
      fixture.cu->write_sgpr(sb + 4, test_case.initial);
      fixture.wf->write_scc(initial_scc);
      EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
      EXPECT_EQ(fixture.cu->read_sgpr(sb + 4), test_case.expected) << profile.name;
      fixture.expect_scc_consumer(initial_scc, "s_mulk_i32");
    }
  }
}

TEST(ScalarSccTest, MulkUsesOldDestinationAndSignedImmediate) {
  for (const auto &profile : kScalarSccProfiles) {
    run_mulk_cases(profile);
  }
}

TEST(ScalarSccTest, AddkAndMulkRegisterDestinationRead) {
  for (const auto &profile : kScalarSccProfiles) {
    auto decoder = Decoder::create(profile.arch);
    ASSERT_NE(decoder, nullptr) << profile.name;
    const std::array mnemonics{addk_mnemonic(profile), std::string_view{"s_mulk_i32"}};
    for (const auto mnemonic : mnemonics) {
      const auto words = encode_sopk(profile, mnemonic, /*sdst=*/4, /*simm16=*/1);
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr) << profile.name << " " << mnemonic;
      ASSERT_EQ(std::string_view(inst->mnemonic()), mnemonic) << profile.name;

      // s_addk_i32 sets SCC through a fieldless dst operand (no RegisterRef);
      // s_mulk_i32 does not. InstDefUse records that SCC write as a singleton
      // special member of defs, kept out of the ordinary projection below.
      const bool sets_scc = mnemonic != std::string_view{"s_mulk_i32"};
      ASSERT_EQ(inst->num_src_operands(), 2) << profile.name << " " << mnemonic;
      ASSERT_EQ(inst->num_dst_operands(), sets_scc ? 2 : 1) << profile.name << " " << mnemonic;
      if (sets_scc) {
        EXPECT_TRUE(inst->dst_operand(1)->is_fieldless()) << profile.name << " " << mnemonic;
        EXPECT_FALSE(inst->dst_operand(1)->to_register_ref()) << profile.name << " " << mnemonic;
      }
      EXPECT_EQ(inst->src_operand(0)->to_register_ref(), (RegisterRef{RegClass::SGPR, 4, 1}))
          << profile.name << " " << mnemonic;
      EXPECT_EQ(inst->src_operand(0), inst->dst_operand(0)) << profile.name << " " << mnemonic;
      EXPECT_EQ(inst->src_operand(0)->name(), "s4") << profile.name << " " << mnemonic;
      EXPECT_FALSE(inst->src_operand(1)->to_register_ref()) << profile.name << " " << mnemonic;
      EXPECT_EQ(inst->src_operand(1)->encoding_value(), 1) << profile.name << " " << mnemonic;
      EXPECT_EQ(inst->src_operand(1)->name(), "1") << profile.name << " " << mnemonic;
      EXPECT_EQ(inst->dst_operand(0)->to_register_ref(), (RegisterRef{RegClass::SGPR, 4, 1}))
          << profile.name << " " << mnemonic;

      const InstDefUse def_use(*inst, 64);
      EXPECT_TRUE(def_use.uses.contains(RegisterRef{RegClass::SGPR, 4, 1}))
          << profile.name << " " << mnemonic;
      EXPECT_TRUE(def_use.defs.contains(RegisterRef{RegClass::SGPR, 4, 1}))
          << profile.name << " " << mnemonic;
      // The implicit SCC def is a special member of defs; the ordinary
      // projection is just the s4 read-modify-write.
      EXPECT_EQ(def_use.defs.contains(RegisterRef{RegClass::SCC, 0, 1}), sets_scc)
          << profile.name << " " << mnemonic;
      EXPECT_EQ(def_use.uses.ordinary_size(), 1u) << profile.name << " " << mnemonic;
      EXPECT_EQ(def_use.defs.ordinary_size(), 1u) << profile.name << " " << mnemonic;
    }
  }
}

void run_sop2_scc_cases(const ScalarSccProfile &profile) {
  ScalarSccFixture fixture(profile, "sop2_scc");
  ASSERT_TRUE(fixture.ready()) << profile.name;

  const auto add_u32 =
      require_first_supported(profile, {"s_add_u32", "s_add_co_u32"}, "unsigned ADD");
  const auto sub_u32 =
      require_first_supported(profile, {"s_sub_u32", "s_sub_co_u32"}, "unsigned SUB");
  const auto add_i32 =
      require_first_supported(profile, {"s_add_i32", "s_add_co_i32"}, "signed ADD");
  const auto sub_i32 =
      require_first_supported(profile, {"s_sub_i32", "s_sub_co_i32"}, "signed SUB");

  class Case {
  public:
    std::string_view mnemonic;
    uint32_t lhs;
    uint32_t rhs;
    uint32_t expected_result;
    bool expected_scc;
  };
  const std::array<Case, 18> cases{{
      {add_u32, 0xFFFFFFFFu, 1u, 0u, true},
      {add_u32, 7u, 5u, 12u, false},
      {sub_u32, 0u, 1u, 0xFFFFFFFFu, true},
      {sub_u32, 7u, 5u, 2u, false},
      {add_i32, 0x7FFFFFFFu, 1u, 0x80000000u, true},
      {add_i32, 0xFFFFFFFFu, 1u, 0u, false},
      {sub_i32, 0x80000000u, 1u, 0x7FFFFFFFu, true},
      {sub_i32, 5u, 3u, 2u, false},
      {"s_and_b32", 0xF3u, 0x0Fu, 3u, true},
      {"s_and_b32", 0xF0u, 0x0Fu, 0u, false},
      {"s_min_i32", 0xFFFFFFFCu, 3u, 0xFFFFFFFCu, true},
      {"s_min_i32", 4u, 0xFFFFFFFEu, 0xFFFFFFFEu, false},
      {"s_max_i32", 7u, 3u, 7u, true},
      {"s_max_i32", 0xFFFFFFFCu, 3u, 3u, false},
      {"s_max_i32", 0x80000000u, 0x80000000u, 0x80000000u, false},
      {"s_max_u32", 7u, 3u, 7u, true},
      {"s_max_u32", 3u, 7u, 7u, false},
      {"s_max_u32", 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, false},
  }};

  const uint32_t sb = fixture.sgpr_base();
  for (const auto &test_case : cases) {
    const auto words =
        encode_sop2(profile, test_case.mnemonic, /*sdst=*/2, /*ssrc0=*/0, /*ssrc1=*/1);
    auto inst = fixture.decode(words, test_case.mnemonic);
    ASSERT_NE(inst, nullptr) << profile.name;

    fixture.cu->write_sgpr(sb, test_case.lhs);
    fixture.cu->write_sgpr(sb + 1, test_case.rhs);
    fixture.wf->write_scc(!test_case.expected_scc);
    EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
    EXPECT_EQ(fixture.cu->read_sgpr(sb + 2), test_case.expected_result)
        << profile.name << " " << test_case.mnemonic;
    fixture.expect_scc_consumer(test_case.expected_scc, test_case.mnemonic);
  }
}

TEST(ScalarSccTest, Sop2SccModesFeedSccConsumer) {
  for (const auto &profile : kScalarSccProfiles) {
    run_sop2_scc_cases(profile);
  }
}

void run_sop2_carry_input_cases(const ScalarSccProfile &profile) {
  ScalarSccFixture fixture(profile, "sop2_carry_input_scc");
  ASSERT_TRUE(fixture.ready()) << profile.name;

  const auto addc =
      require_first_supported(profile, {"s_addc_u32", "s_addc_co_u32", "s_add_co_ci_u32"}, "ADDC");
  const auto subb =
      require_first_supported(profile, {"s_subb_u32", "s_subb_co_u32", "s_sub_co_ci_u32"}, "SUBB");
  ASSERT_FALSE(addc.empty()) << profile.name;
  ASSERT_FALSE(subb.empty()) << profile.name;

  class Case {
  public:
    std::string_view mnemonic;
    uint32_t lhs;
    uint32_t rhs;
    bool input_scc;
    uint32_t expected_result;
    bool expected_scc;
  };
  const std::array<Case, 8> cases{{
      {addc, 1u, 2u, false, 3u, false},
      {addc, 1u, 2u, true, 4u, false},
      {addc, 0xFFFFFFFFu, 1u, false, 0u, true},
      {addc, 0xFFFFFFFFu, 0u, true, 0u, true},
      {subb, 5u, 3u, false, 2u, false},
      {subb, 5u, 3u, true, 1u, false},
      {subb, 0u, 1u, false, 0xFFFFFFFFu, true},
      {subb, 0u, 0u, true, 0xFFFFFFFFu, true},
  }};

  const uint32_t sb = fixture.sgpr_base();
  for (const auto &test_case : cases) {
    const auto words =
        encode_sop2(profile, test_case.mnemonic, /*sdst=*/2, /*ssrc0=*/0, /*ssrc1=*/1);
    auto inst = fixture.decode(words, test_case.mnemonic);
    ASSERT_NE(inst, nullptr) << profile.name;

    fixture.cu->write_sgpr(sb, test_case.lhs);
    fixture.cu->write_sgpr(sb + 1, test_case.rhs);
    fixture.wf->write_scc(test_case.input_scc);
    EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
    EXPECT_EQ(fixture.cu->read_sgpr(sb + 2), test_case.expected_result)
        << profile.name << " " << test_case.mnemonic;
    fixture.expect_scc_consumer(test_case.expected_scc, test_case.mnemonic);
  }
}

TEST(ScalarSccTest, Sop2CarryInputReadsAndWritesScc) {
  for (const auto &profile : kScalarSccProfiles) {
    run_sop2_carry_input_cases(profile);
  }
}

void run_sopc_sopk_compare_scc_cases(const ScalarSccProfile &profile) {
  ScalarSccFixture fixture(profile, "scalar_compare_scc");
  ASSERT_TRUE(fixture.ready()) << profile.name;

  class SopcCase {
  public:
    std::string_view mnemonic;
    uint32_t lhs;
    uint32_t rhs;
    bool expected_scc;
  };
  constexpr std::array<SopcCase, 4> sopc_cases{{
      {"s_cmp_eq_i32", 5u, 5u, true},
      {"s_cmp_eq_i32", 5u, 6u, false},
      {"s_bitcmp0_b32", 0u, 31u, true},
      {"s_bitcmp0_b32", 0x80000000u, 31u, false},
  }};

  const uint32_t sb = fixture.sgpr_base();
  for (const auto &test_case : sopc_cases) {
    const auto words = encode_sopc(profile, test_case.mnemonic, /*ssrc0=*/0, /*ssrc1=*/1);
    auto inst = fixture.decode(words, test_case.mnemonic);
    ASSERT_NE(inst, nullptr) << profile.name;

    fixture.cu->write_sgpr(sb, test_case.lhs);
    fixture.cu->write_sgpr(sb + 1, test_case.rhs);
    fixture.wf->write_scc(!test_case.expected_scc);
    EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
    fixture.expect_scc_consumer(test_case.expected_scc, test_case.mnemonic);
  }

  if (!profile.find_encoding("s_cmpk_eq_i32")) {
    return;
  }

  class SopkCase {
  public:
    uint32_t src;
    uint16_t immediate;
    bool expected_scc;
  };
  constexpr std::array<SopkCase, 2> sopk_cases{{
      {0xFFFFFFFFu, 0xFFFFu, true},
      {0x0000FFFFu, 0xFFFFu, false},
  }};
  for (const auto &test_case : sopk_cases) {
    const auto words = encode_sopk(profile, "s_cmpk_eq_i32", /*sdst=*/4, test_case.immediate);
    auto inst = fixture.decode(words, "s_cmpk_eq_i32");
    ASSERT_NE(inst, nullptr) << profile.name;

    fixture.cu->write_sgpr(sb + 4, test_case.src);
    fixture.wf->write_scc(!test_case.expected_scc);
    EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());
    fixture.expect_scc_consumer(test_case.expected_scc, "s_cmpk_eq_i32");
  }
}

TEST(ScalarSccTest, SopcAndSopkCompareFeedSccConsumer) {
  for (const auto &profile : kScalarSccProfiles) {
    run_sopc_sopk_compare_scc_cases(profile);
  }
}

class ScalarUnarySccCase {
public:
  std::string_view mnemonic;
  uint64_t src;
  uint64_t expected;
  bool result_is_64_bit = false;
};

template <size_t N>
void run_scalar_unary_preserves_scc(const ScalarSccProfile &profile,
                                    const std::array<ScalarUnarySccCase, N> &cases,
                                    std::string_view test_name) {
  bool has_supported_case = false;
  for (const auto &test_case : cases) {
    has_supported_case |= profile.find_encoding(test_case.mnemonic).has_value();
  }
  if (!has_supported_case) {
    return;
  }

  ScalarSccFixture fixture(profile, test_name);
  ASSERT_TRUE(fixture.ready()) << profile.name;
  const uint32_t sb = fixture.sgpr_base();
  constexpr uint32_t kHighDestinationSentinel = 0xA5A55A5Au;

  for (const auto &test_case : cases) {
    if (!profile.find_encoding(test_case.mnemonic)) {
      continue;
    }
    const auto words = encode_sop1(profile, test_case.mnemonic, /*sdst=*/2, /*ssrc0=*/0);
    for (bool initial_scc : std::array<bool, 2>{false, true}) {
      auto inst = fixture.decode(words, test_case.mnemonic);
      ASSERT_NE(inst, nullptr) << profile.name;

      fixture.cu->write_sgpr(sb, static_cast<uint32_t>(test_case.src));
      fixture.cu->write_sgpr(sb + 1, static_cast<uint32_t>(test_case.src >> 32));
      fixture.cu->write_sgpr(sb + 2, 0u);
      fixture.cu->write_sgpr(sb + 3, kHighDestinationSentinel);
      fixture.wf->write_scc(initial_scc);
      EXPECT_TRUE(fixture.cu->execute_instruction(inst.get(), *fixture.wf).succeeded());

      uint64_t actual = fixture.cu->read_sgpr(sb + 2);
      if (test_case.result_is_64_bit) {
        actual |= static_cast<uint64_t>(fixture.cu->read_sgpr(sb + 3)) << 32;
      } else {
        EXPECT_EQ(fixture.cu->read_sgpr(sb + 3), kHighDestinationSentinel)
            << profile.name << " " << test_case.mnemonic;
      }
      EXPECT_EQ(actual, test_case.expected) << profile.name << " " << test_case.mnemonic;
      EXPECT_EQ(fixture.wf->read_scc(), initial_scc)
          << profile.name << " " << test_case.mnemonic << " initial_scc=" << initial_scc;
    }
  }
}

TEST(ScalarSccTest, ScalarCvtPreservesScc) {
  const uint32_t one_f32 = std::bit_cast<uint32_t>(1.0f);
  const uint32_t one_f16 = util::f32_to_f16(1.0f);
  const uint32_t qnan_f32 = 0x7FC00000u;
  const uint32_t i32_overflow_f32 = std::bit_cast<uint32_t>(2147483648.0f);
  const uint32_t below_i32_min_f32 = std::bit_cast<uint32_t>(-2147483904.0f);
  const uint32_t u32_overflow_f32 = std::bit_cast<uint32_t>(4294967296.0f);

  const std::array<ScalarUnarySccCase, 13> cases{{
      {"s_cvt_f32_i32", 1u, one_f32},
      {"s_cvt_f32_u32", 1u, one_f32},
      {"s_cvt_i32_f32", one_f32, 1u},
      {"s_cvt_i32_f32", qnan_f32, 0u},
      {"s_cvt_i32_f32", i32_overflow_f32, 0x7FFFFFFFu},
      {"s_cvt_i32_f32", below_i32_min_f32, 0x80000000u},
      {"s_cvt_u32_f32", one_f32, 1u},
      {"s_cvt_u32_f32", qnan_f32, 0u},
      {"s_cvt_u32_f32", std::bit_cast<uint32_t>(-1.0f), 0u},
      {"s_cvt_u32_f32", u32_overflow_f32, 0xFFFFFFFFu},
      {"s_cvt_f16_f32", one_f32, one_f16},
      {"s_cvt_f32_f16", one_f16, one_f32},
      {"s_cvt_hi_f32_f16", one_f16 << 16, one_f32},
  }};

  for (const auto &profile : kScalarSccProfiles) {
    run_scalar_unary_preserves_scc(profile, cases, "scalar_cvt_scc");
  }
}

TEST(ScalarSccTest, ScalarScanPreservesScc) {
  constexpr std::array<ScalarUnarySccCase, 18> cases{{
      {"s_ff0_i32_b32", 0x0000000FULL, 4u},
      {"s_ff0_i32_b64", 0x00000000FFFFFFFFULL, 32u},
      {"s_ff1_i32_b32", 0x00000100ULL, 8u},
      {"s_ff1_i32_b64", 0x0000000100000000ULL, 32u},
      {"s_flbit_i32_b32", 0x00F00000ULL, 8u},
      {"s_flbit_i32_b64", 0x0000000100000000ULL, 31u},
      {"s_flbit_i32", 0x40000000ULL, 1u},
      {"s_flbit_i32_i64", 0x0000000100000000ULL, 31u},
      {"s_ctz_i32_b32", 0x00000100ULL, 8u},
      {"s_ctz_i32_b64", 0x0000000100000000ULL, 32u},
      {"s_clz_i32_u32", 0x00F00000ULL, 8u},
      {"s_clz_i32_u64", 0x0000000100000000ULL, 31u},
      {"s_cls_i32", 0x40000000ULL, 1u},
      {"s_cls_i32", 0u, 0xFFFFFFFFu},
      {"s_cls_i32", 0xFFFFFFFFULL, 0xFFFFFFFFu},
      {"s_cls_i32_i64", 0x0000010080000000ULL, 23u},
      {"s_cls_i32_i64", 0u, 0xFFFFFFFFu},
      {"s_cls_i32_i64", 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFu},
  }};

  for (const auto &profile : kScalarSccProfiles) {
    run_scalar_unary_preserves_scc(profile, cases, "scalar_scan_scc");
  }
}

TEST(ScalarSccTest, ScalarMiscUnaryPreservesScc) {
  constexpr std::array<ScalarUnarySccCase, 10> cases{{
      {"s_brev_b32", 1u, 0x80000000u},
      {"s_brev_b64", 1u, 0x8000000000000000ULL, true},
      {"s_ceil_f32", 0x3FC00000u, 0x40000000u},
      {"s_floor_f32", 0x3FC00000u, 0x3F800000u},
      {"s_trunc_f32", 0x3FC00000u, 0x3F800000u},
      {"s_rndne_f32", 0x3FC00000u, 0x40000000u},
      {"s_ceil_f16", 0x3E00u, 0x4000u},
      {"s_floor_f16", 0x3E00u, 0x3C00u},
      {"s_trunc_f16", 0x3E00u, 0x3C00u},
      {"s_rndne_f16", 0x3E00u, 0x4000u},
  }};

  for (const auto &profile : kScalarSccProfiles) {
    run_scalar_unary_preserves_scc(profile, cases, "scalar_misc_unary_scc");
  }
}

void run_scalar_scan_carry_chain(const ScalarSccProfile &profile) {
  const auto scan_mnemonic = first_supported(profile, {"s_ff1_i32_b32", "s_ctz_i32_b32"});
  const auto add_mnemonic = first_supported(profile, {"s_add_u32", "s_add_co_u32"});
  const auto addc_mnemonic =
      first_supported(profile, {"s_addc_u32", "s_addc_co_u32", "s_add_co_ci_u32"});
  ASSERT_TRUE(scan_mnemonic.has_value()) << profile.name;
  ASSERT_TRUE(add_mnemonic.has_value()) << profile.name;
  ASSERT_TRUE(addc_mnemonic.has_value()) << profile.name;

  ScalarSccFixture fixture(profile, "scalar_scan_carry");
  ASSERT_TRUE(fixture.ready()) << profile.name;
  const uint32_t sb = fixture.sgpr_base();
  const auto add_words = encode_sop2(profile, *add_mnemonic, /*sdst=*/0, /*ssrc0=*/4, /*ssrc1=*/0);
  const auto scan_words = encode_sop1(profile, *scan_mnemonic, /*sdst=*/10, /*ssrc0=*/12);
  const auto addc_words =
      encode_sop2(profile, *addc_mnemonic, /*sdst=*/1, /*ssrc0=*/5, /*ssrc1=*/1);

  auto add = fixture.decode(add_words, *add_mnemonic);
  auto scan = fixture.decode(scan_words, *scan_mnemonic);
  auto addc = fixture.decode(addc_words, *addc_mnemonic);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(scan, nullptr);
  ASSERT_NE(addc, nullptr);

  fixture.cu->write_sgpr(sb, 1u);
  fixture.cu->write_sgpr(sb + 1, 0u);
  fixture.cu->write_sgpr(sb + 4, 0xFFFFFFFFu);
  fixture.cu->write_sgpr(sb + 5, 0x54u);
  fixture.cu->write_sgpr(sb + 10, 0u);
  fixture.cu->write_sgpr(sb + 12, 1u);
  fixture.wf->write_scc(false);

  EXPECT_TRUE(fixture.cu->execute_instruction(add.get(), *fixture.wf).succeeded());
  ASSERT_EQ(fixture.cu->read_sgpr(sb), 0u);
  ASSERT_TRUE(fixture.wf->read_scc());

  EXPECT_TRUE(fixture.cu->execute_instruction(scan.get(), *fixture.wf).succeeded());
  ASSERT_EQ(fixture.cu->read_sgpr(sb + 10), 0u);
  ASSERT_TRUE(fixture.wf->read_scc());

  EXPECT_TRUE(fixture.cu->execute_instruction(addc.get(), *fixture.wf).succeeded());
  EXPECT_EQ(fixture.cu->read_sgpr(sb + 1), 0x55u);
  EXPECT_FALSE(fixture.wf->read_scc());
}

TEST(ScalarSccTest, ScalarScanDoesNotBreakAddcCarryChain) {
  for (const auto &profile : kScalarSccProfiles) {
    run_scalar_scan_carry_chain(profile);
  }
}

} // namespace
