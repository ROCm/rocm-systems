// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "execution_plugin_test_util.h"
#include "instruction_failure_test_util.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/dbt/generated/encoding_cdna4_to_rdna4.h"
#include "rocjitsu/code/dbt/generated/legalization_rdna3_5_to_rdna4.h"
#include "rocjitsu/code/dbt/generated/legalization_rdna3_to_rdna4.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_buffer.h"
#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/atomic_op.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l1_vector_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/data_types.h"
#include "util/result.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>
using namespace rocjitsu;
namespace {
constexpr uint32_t kGfx9DataFormat32 = 4u << 15;
constexpr uint32_t kRdnaFormat32 = 20u << 12; // V# word3 FORMAT = BUF_FMT_32_UINT

class InstructionPolicyMachine {
public:
  explicit InstructionPolicyMachine(rocjitsu::IsaFamily arch)
      : memory("policy_memory"), cache("policy_cache") {
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    cache.set_backing_memory(&memory);
    rocjitsu::test::initialize_compute_unit(cu, "instruction_policy", config, &memory, &cache);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(arch);
    wave = cu->dispatch_wf(0, 0, 106, 256);
    wave->set_lds_size(1024);
    wave->set_exec(1);
    base = wave->vgpr_alloc().base;
  }
  ~InstructionPolicyMachine() {
    if (wave) {
      wave->halt();
    }
  }
  template <size_t N>
  util::FailureOr<uint32_t> run(const std::array<uint32_t, N> &words, uint32_t a, uint32_t b = 0,
                                uint32_t c = 0, uint32_t mode = 0xf0, bool memory_op = false,
                                bool buffer = false) {
    wave->set_mode_raw(mode);
    cu->write_vgpr(base, 0, a);
    cu->write_vgpr(base + 1, 0, b);
    cu->write_vgpr(base + 2, 0, c);
    cu->write_vgpr(base + 6, 0, 0xfacebeef);
    std::array<uint32_t, 4> padded{};
    std::ranges::copy(words, padded.begin());
    DecodeResult decoded = decoder->decode(padded.data());
    if (decoded.failed()) {
      return util::Result::failure();
    }
    std::unique_ptr<Instruction> instruction(std::move(decoded).value());
    if (cu->execute_instruction(instruction.get(), *wave).failed()) {
      return util::Result::failure();
    }
    if (memory_op) {
      amdgpu::L1VectorCache l1(&cache);
      amdgpu::GlobalMemPipeline pipeline(&l1, &cache);
      if (pipeline.issue(instruction.release(), *wave) != amdgpu::VmAccessOutcome::Complete) {
        return util::Result::failure();
      }
      l1.flush_all();
      cache.flush_all();
    }
    return cu->read_vgpr(base + (buffer ? 0 : 6), 0);
  }
  template <size_t N>
  util::FailureOr<uint32_t> global(const std::array<uint32_t, N> &words, uint32_t old, uint32_t src,
                                   bool buffer, bool returns = true) {
    memory.write32(0x1000, old);
    const uint32_t scalar = wave->sgpr_alloc().base;
    cu->write_sgpr(scalar + 4, 0x1000);
    cu->write_sgpr(scalar + 5, 0);
    cu->write_sgpr(scalar + 6, 4096);
    // CDNA and RDNA require a valid format; RDNA selects COMPLETE byte-range bounds.
    cu->write_sgpr(scalar + 7, arch_is_cdna_4_or_lower(cu->arch()) ? kGfx9DataFormat32
                                                                   : (3u << 28) | kRdnaFormat32);
    cu->write_vgpr(base + 4, 0, 0);
    cu->write_vgpr(base + 5, 0, 0);
    util::FailureOr<uint32_t> returned = run(words, src, 0, 0, 0xf0, true, buffer);
    if (returned.failed()) {
      return util::Result::failure();
    }
    EXPECT_EQ(returned.value(), returns ? old : (buffer ? src : 0xfacebeef));
    return memory.read32(0x1000);
  }
  amdgpu::GpuMemory memory;
  amdgpu::L2Cache cache;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wave = nullptr;
  uint32_t base = 0;
};
TEST(AtomicSemanticsAndDecode, Gfx1250LdsCtsReturnsAndExceptionalFloatResults) {
  InstructionPolicyMachine machine(rocjitsu::IsaFamily::Cdna5);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  struct Case {
    uint16_t opcode;
    uint32_t initial;
    uint32_t source;
    uint32_t expected;
  };
  // Returning atomics expose the old bits even when the stored result changes.
  constexpr Case kCases[] = {
      {cdna5::kDsAddRtnU32Vds, 41u, 1u, 42u},
      // When both F32 inputs are NaNs, DATA0 wins and is quieted.
      {cdna5::kDsAddRtnF32Vds, 0x7f812345u, 0x7f854321u, 0x7fc54321u},
      // MinNum selects -0 and MaxNum selects +0 from a mixed-sign zero pair.
      {cdna5::kDsMinNumRtnF32Vds, 0x80000000u, 0u, 0x80000000u},
      {cdna5::kDsMaxNumRtnF32Vds, 0u, 0x80000000u, 0u},
  };
  constexpr uint32_t kAddress = 0x100;
  amdgpu::LocalMemPipeline pipeline;
  for (const Case &test_case : kCases) {
    SCOPED_TRACE(testing::Message() << "opcode=" << test_case.opcode);
    machine.wave->lds().write32(kAddress, test_case.initial);
    machine.wave->set_mode_raw(0xf0);
    machine.cu->write_vgpr(machine.base, 0, test_case.source);
    machine.cu->write_vgpr(machine.base + 4, 0, kAddress);
    machine.cu->write_vgpr(machine.base + 6, 0, 0xdeadbeef);
    const auto words = cdna5::build_vds(test_case.opcode, {.addr = 4, .data0 = 0, .vdst = 6});
    std::unique_ptr<Instruction> instruction(decode_valid(*machine.decoder, words.data()));
    ASSERT_NE(instruction, nullptr);
    ASSERT_TRUE(machine.cu->execute_instruction(instruction.get(), *machine.wave).succeeded());
    pipeline.issue(instruction.release(), *machine.wave);
    EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), test_case.initial);
    EXPECT_EQ(machine.wave->lds().read32(kAddress), test_case.expected);
  }
}

TEST(AtomicSemanticsAndDecode, Gfx1250GlobalCtsReturnsAndExceptionalFloatResults) {
  InstructionPolicyMachine machine(IsaFamily::Cdna5);
  ASSERT_NE(machine.wave, nullptr);
  constexpr struct {
    uint16_t opcode;
    uint32_t initial;
    uint32_t source;
    uint32_t expected;
  } kCases[] = {
      {cdna5::kGlobalAtomicAddF32Vglobal, 0x80000000u, 0x80000000u, 0x80000000u},
      {cdna5::kGlobalAtomicAddF32Vglobal, 0x7f800000u, 0xff800000u, 0xffc00000u},
      {cdna5::kGlobalAtomicMinNumF32Vglobal, 0x3f800000u, 0x7fc12345u, 0x3f800000u},
      {cdna5::kGlobalAtomicMaxNumF32Vglobal, 0u, 0x80000000u, 0u},
      {cdna5::kGlobalAtomicMaxNumF32Vglobal, 0u, 1u, 1u},
  };
  for (const auto &test_case : kCases) {
    SCOPED_TRACE(testing::Message() << "opcode=" << test_case.opcode << std::hex << " initial="
                                    << test_case.initial << " source=" << test_case.source);
    const auto words = cdna5::build_vglobal(
        test_case.opcode, {.saddr = 4, .vdst = 6, .scope = 2, .th = 1, .vsrc = 0, .vaddr = 4});
    auto stored = machine.global(words, test_case.initial, test_case.source, /*buffer=*/false);
    ASSERT_TRUE(stored.succeeded());
    EXPECT_EQ(stored.value(), test_case.expected);
  }
}

TEST(AtomicSemanticsAndDecode, NativeGlobalF64AddAccumulatesAllContendingLanes) {
  for (const auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<int>(arch));
    InstructionPolicyMachine machine(arch);
    ASSERT_NE(machine.wave, nullptr);
    constexpr uint64_t kAddress = 0x1000;
    const auto scalar = machine.wave->sgpr_alloc().base;
    machine.cu->write_sgpr(scalar + 4, kAddress);
    machine.cu->write_sgpr(scalar + 5, 0);
    machine.wave->set_exec(machine.wave->wf_size() == 64 ? UINT64_MAX : UINT32_MAX);
    machine.memory.write64(kAddress, std::bit_cast<uint64_t>(2.0));
    double expected = 2.0;
    for (uint32_t lane = 0; lane < machine.wave->wf_size(); ++lane) {
      const double contribution = int(lane % 8) - 3;
      const auto bits = std::bit_cast<uint64_t>(contribution);
      machine.cu->write_vgpr(machine.base, lane, uint32_t(bits));
      machine.cu->write_vgpr(machine.base + 1, lane, uint32_t(bits >> 32));
      machine.cu->write_vgpr(machine.base + 4, lane, 0);
      expected += contribution;
    }
    std::array<uint32_t, 3> words{};
    if (arch == IsaFamily::Cdna5) {
      words = cdna5::build_vglobal(cdna5::kGlobalAtomicAddF64Vglobal,
                                   {.saddr = 4, .scope = 2, .vsrc = 0, .vaddr = 4});
    } else if (arch == IsaFamily::Cdna3) {
      const auto encoding = cdna3::build_flat(cdna3::kFlatAtomicAddF64Flat,
                                              {.seg = 2, .addr = 4, .data = 0, .saddr = 4});
      std::ranges::copy(encoding, words.begin());
    } else {
      const auto encoding = cdna4::build_flat(cdna4::kFlatAtomicAddF64Flat,
                                              {.seg = 2, .addr = 4, .data = 0, .saddr = 4});
      std::ranges::copy(encoding, words.begin());
    }
    std::unique_ptr<Instruction> instruction(decode_valid(*machine.decoder, words.data()));
    ASSERT_NE(instruction, nullptr);
    ASSERT_TRUE(machine.cu->execute_instruction(instruction.get(), *machine.wave).succeeded());
    amdgpu::L1VectorCache l1(&machine.cache);
    amdgpu::GlobalMemPipeline pipeline(&l1, &machine.cache);
    ASSERT_EQ(pipeline.issue(instruction.release(), *machine.wave),
              amdgpu::VmAccessOutcome::Complete);
    l1.flush_all();
    machine.cache.flush_all();
    EXPECT_EQ(machine.memory.read64(kAddress), std::bit_cast<uint64_t>(expected));
  }
}

TEST(AtomicSemanticsAndDecode, Gfx1250ContendedAddReturnsPermutation) {
  InstructionPolicyMachine machine(IsaFamily::Cdna5);
  ASSERT_NE(machine.wave, nullptr);
  ASSERT_EQ(machine.wave->wf_size(), 32u);
  constexpr uint32_t kAddress = 0x1000;
  constexpr uint32_t kInitial = 100;
  const auto scalar = machine.wave->sgpr_alloc().base;
  machine.cu->write_sgpr(scalar + 4, kAddress);
  machine.cu->write_sgpr(scalar + 5, 0);
  machine.wave->set_exec(UINT32_MAX);
  for (bool lds : {false, true}) {
    SCOPED_TRACE(lds);
    machine.memory.write32(kAddress, kInitial);
    machine.wave->lds().write32(0, kInitial);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      machine.cu->write_vgpr(machine.base, lane, 1);
      machine.cu->write_vgpr(machine.base + 4, lane, 0);
      machine.cu->write_vgpr(machine.base + 6, lane, 0xdeadbeef);
    }
    std::array<uint32_t, 3> words{};
    if (lds) {
      const auto encoding =
          cdna5::build_vds(cdna5::kDsAddRtnU32Vds, {.addr = 4, .data0 = 0, .vdst = 6});
      std::ranges::copy(encoding, words.begin());
    } else {
      words =
          cdna5::build_vglobal(cdna5::kGlobalAtomicAddU32Vglobal,
                               {.saddr = 4, .vdst = 6, .scope = 2, .th = 1, .vsrc = 0, .vaddr = 4});
    }
    std::unique_ptr<Instruction> instruction(decode_valid(*machine.decoder, words.data()));
    ASSERT_NE(instruction, nullptr);
    ASSERT_TRUE(machine.cu->execute_instruction(instruction.get(), *machine.wave).succeeded());
    if (lds) {
      amdgpu::LocalMemPipeline pipeline;
      pipeline.issue(instruction.release(), *machine.wave);
    } else {
      amdgpu::L1VectorCache l1(&machine.cache);
      amdgpu::GlobalMemPipeline pipeline(&l1, &machine.cache);
      ASSERT_EQ(pipeline.issue(instruction.release(), *machine.wave),
                amdgpu::VmAccessOutcome::Complete);
      l1.flush_all();
      machine.cache.flush_all();
    }
    EXPECT_EQ(lds ? machine.wave->lds().read32(0) : machine.memory.read32(kAddress), kInitial + 32);
    std::array<uint32_t, 32> returned{};
    for (uint32_t lane = 0; lane < returned.size(); ++lane) {
      returned[lane] = machine.cu->read_vgpr(machine.base + 6, lane);
    }
    std::ranges::sort(returned);
    for (uint32_t lane = 0; lane < returned.size(); ++lane) {
      EXPECT_EQ(returned[lane], kInitial + lane);
    }
  }
}

TEST(AtomicSemanticsAndDecode, RejectsInvalidFixtureInstruction) {
  InstructionPolicyMachine machine(rocjitsu::IsaFamily::Cdna5);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  const std::array<uint32_t, 1> invalid_words{test::kUndecodableInstruction};
  EXPECT_TRUE(machine.run(invalid_words, 0).failed());
}

TEST(AtomicSemanticsAndDecode, RejectsFailedFixtureExecutionBeforeMemoryIssue) {
  InstructionPolicyMachine machine(rocjitsu::IsaFamily::Rdna2);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  const uint32_t scalar_base = machine.wave->sgpr_alloc().base;
  machine.cu->write_sgpr(scalar_base + 4, 0x1000);
  machine.cu->write_sgpr(scalar_base + 5, 4u << 16);
  machine.cu->write_sgpr(scalar_base + 6, 4);
  // Format 34 is reserved, so execution must fail before preparing a memory request.
  machine.cu->write_sgpr(scalar_base + 7, 4u | (5u << 3) | (6u << 6) | (7u << 9) | (34u << 12));
  // buffer_load_format_xyzw v[6:9], off, s[4:7], 0.
  const std::array<uint32_t, 2> words{0xe00c0000u, 0x80010600u};
  ASSERT_FALSE(machine.decoder->decode(words.data()).failed());
  EXPECT_TRUE(machine.run(words, 0, 0, 0, 0xf0, true).failed());
  EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), 0xfacebeefu);
}

TEST(AtomicSemanticsAndDecode, RejectsFailedFixtureMemoryIssue) {
  InstructionPolicyMachine machine(rocjitsu::IsaFamily::Rdna3);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  machine.wave->set_address_space({.slot = 0, .generation = 1});
  const std::array<uint32_t, 2> words = rdna3::build_flat(40, {.seg = 2, .saddr = 4, .vdst = 6});
  EXPECT_TRUE(machine.run(words, 0, 0, 0, 0xf0, true).failed());
  EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), 0xfacebeefu);
}

void witness(const char *name, rocjitsu::IsaFamily arch, uint32_t got, uint32_t expected) {
  EXPECT_EQ(got, expected) << name << " arch=" << unsigned(arch);
}
TEST(AtomicSemanticsAndDecode, IntegerEvaluatorRejectsUnsupportedOperations) {
  for (amdgpu::AtomicOp op :
       {amdgpu::AtomicOp::NONE, amdgpu::AtomicOp::FCMPSWAP, amdgpu::AtomicOp::FADD,
        amdgpu::AtomicOp::FMIN, amdgpu::AtomicOp::FMAX, amdgpu::AtomicOp::PK_ADD_F16,
        amdgpu::AtomicOp::PK_ADD_BF16, amdgpu::AtomicOp::APPEND, amdgpu::AtomicOp::CONSUME,
        amdgpu::AtomicOp::BARRIER_ARRIVE, static_cast<amdgpu::AtomicOp>(0xff)}) {
    SCOPED_TRACE(static_cast<unsigned>(op));
    EXPECT_TRUE(amdgpu::apply_int_atomic<uint32_t>(op, 1, 2, 1).failed());
    EXPECT_TRUE(amdgpu::apply_int_atomic<uint64_t>(op, 1, 2, 1).failed());
  }
}

TEST(AtomicSemanticsAndDecode, OrderedAddRequiresThePackedIdAndValue) {
  constexpr auto op = amdgpu::AtomicOp::ORDERED_ADD;
  EXPECT_TRUE(amdgpu::apply_int_atomic<uint32_t>(op, 1, 1, 0).failed());
  const auto result = amdgpu::apply_int_atomic<uint64_t>(op, 0x200000001ull, 0x300000001ull, 0);
  ASSERT_TRUE(result.succeeded());
  EXPECT_EQ(result.value(), 0x500000002ull);
}

TEST(AtomicSemanticsAndDecode, ConditionalAndClampedMemorySubtract) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    for (uint16_t opcode : {uint16_t{55}, uint16_t{80}}) {
      const char *name = opcode == 55 ? "sub_clamp" : "cond_sub";
      for (uint32_t old : {2u, 5u, 7u}) {
        const uint32_t expected = old >= 5 ? old - 5 : (opcode == 55 ? 0 : old);
        const std::array<uint32_t, 3> buffer = cdna5::build_vbuffer(
            opcode,
            {.soffset = 124, .vdata = 0, .rsrc = 4, .scope = 2, .th = 1, .offen = 1, .vaddr = 4});
        {
          util::FailureOr<uint32_t> result = machine.global(buffer, old, 5, true);
          ASSERT_TRUE(result.succeeded());
          witness(name, arch, result.value(), expected);
        }
        const std::array<uint32_t, 3> global = cdna5::build_vglobal(
            opcode, {.saddr = 4, .vdst = 6, .scope = 2, .th = 1, .vsrc = 0, .vaddr = 4});
        {
          util::FailureOr<uint32_t> result = machine.global(global, old, 5, false);
          ASSERT_TRUE(result.succeeded());
          witness(name, arch, result.value(), expected);
        }
      }
    }
  }
}
// Measured on gfx1030, gfx1100 and gfx1201: a resource whose FORMAT is INVALID
// turns raw buffer loads, stores and atomics into no-ops for every OOB_SELECT,
// with or without ADD_TID. Loads and returning atomics produce zero.
TEST(AtomicSemanticsAndDecode, RdnaInvalidFormatBufferAccessesTouchNoMemory) {
  enum class Op { Load, Store, AtomicAdd };
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    // s[4:7] holds the resource, v0 the data, v4 the unused address and base 0x1000 the target.
    const auto words = [arch](Op op) {
      const bool atomic = op == Op::AtomicAdd;
      std::array<uint32_t, 3> words{};
      const auto copy = [&](const auto &built) { std::ranges::copy(built, words.begin()); };
      switch (arch) {
      case rocjitsu::IsaFamily::Rdna1:
        copy(rdna1::build_mubuf(
            op == Op::Load    ? rdna1::kBufferLoadDwordMubuf
            : op == Op::Store ? rdna1::kBufferStoreDwordMubuf
                              : rdna1::kBufferAtomicAddMubuf,
            {.glc = atomic, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128}));
        break;
      case rocjitsu::IsaFamily::Rdna2:
        copy(rdna2::build_mubuf(
            op == Op::Load    ? rdna2::kBufferLoadDwordMubuf
            : op == Op::Store ? rdna2::kBufferStoreDwordMubuf
                              : rdna2::kBufferAtomicAddMubuf,
            {.glc = atomic, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128}));
        break;
      case rocjitsu::IsaFamily::Rdna3:
        copy(rdna3::build_mubuf(
            op == Op::Load    ? rdna3::kBufferLoadB32Mubuf
            : op == Op::Store ? rdna3::kBufferStoreB32Mubuf
                              : rdna3::kBufferAtomicAddU32Mubuf,
            {.glc = atomic, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128}));
        break;
      case rocjitsu::IsaFamily::Rdna3_5:
        copy(rdna3_5::build_mubuf(
            op == Op::Load    ? rdna3_5::kBufferLoadB32Mubuf
            : op == Op::Store ? rdna3_5::kBufferStoreB32Mubuf
                              : rdna3_5::kBufferAtomicAddU32Mubuf,
            {.glc = atomic, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128}));
        break;
      default:
        copy(rdna4::build_vbuffer(
            op == Op::Load    ? rdna4::kBufferLoadB32Vbuffer
            : op == Op::Store ? rdna4::kBufferStoreB32Vbuffer
                              : rdna4::kBufferAtomicAddU32Vbuffer,
            {.soffset = 124, .vdata = 0, .rsrc = 4, .th = atomic, .vaddr = 4}));
        break;
      }
      return words;
    };
    // Each OOB_SELECT and ADD_TID pairs FORMAT 0 with a bound control, so the
    // bounds check alone cannot account for an unbound result.
    std::vector<uint32_t> word3s;
    for (uint32_t oob = 0; oob < 4; ++oob) {
      for (uint32_t add_tid : {0u, 1u << 23}) {
        for (uint32_t format : {0u, kRdnaFormat32}) {
          word3s.push_back((oob << 28) | add_tid | format);
        }
      }
    }
    // Word3 bit 18 is outside GFX11 and RDNA4 FORMAT (it selects STRIDE_SCALE on RDNA4).
    if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
        arch == rocjitsu::IsaFamily::Rdna4) {
      word3s.push_back(0x30040000u);
    }
    for (uint32_t word3 : word3s) {
      SCOPED_TRACE(word3);
      const bool bound = word3 & kRdnaFormat32;
      for (Op op : {Op::Load, Op::Store, Op::AtomicAdd}) {
        SCOPED_TRACE(static_cast<int>(op));
        InstructionPolicyMachine machine(arch);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        machine.memory.write32(0x1000, 7);
        const uint32_t scalar = machine.wave->sgpr_alloc().base;
        machine.cu->write_sgpr(scalar + 4, 0x1000);
        machine.cu->write_sgpr(scalar + 5, 4u << 16); // A zero stride fails OOB_SELECT 0 on RDNA3+.
        machine.cu->write_sgpr(scalar + 6, 4096);
        machine.cu->write_sgpr(scalar + 7, word3);
        machine.cu->write_vgpr(machine.base + 4, 0, 0);
        const util::FailureOr<uint32_t> returned =
            machine.run(words(op), 5, 0, 0, 0xf0, true, true);
        ASSERT_TRUE(returned.succeeded());
        EXPECT_EQ(returned.value(), op == Op::Store ? 5u : bound ? 7u : 0u);
        EXPECT_EQ(machine.memory.read32(0x1000), !bound            ? 7u
                                                 : op == Op::Load  ? 7u
                                                 : op == Op::Store ? 5u
                                                                   : 12u);
      }
    }
  }
}

TEST(AtomicSemanticsAndDecode, ConditionalAndClampedLegacyCsub) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    std::array<uint32_t, 2> buffer{}, global{};
    if (arch == rocjitsu::IsaFamily::Rdna2) {
      buffer =
          rdna2::build_mubuf(52, {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      global =
          rdna2::build_flat(52, {.seg = 2, .glc = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
    } else {
      buffer =
          rdna3::build_mubuf(55, {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      global =
          rdna3::build_flat(55, {.glc = 1, .seg = 2, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
    }
    {
      util::FailureOr<uint32_t> result = machine.global(buffer, 2, 5, true);
      ASSERT_TRUE(result.succeeded());
      witness("legacy_csub_buffer", arch, result.value(), 0);
    }
    ASSERT_FALSE(machine.decoder->decode(global.data()).failed());
    {
      util::FailureOr<uint32_t> result = machine.global(global, 2, 5, false);
      ASSERT_TRUE(result.succeeded());
      witness("legacy_csub_global", arch, result.value(), 0);
    }
  }
}
TEST(AtomicSemanticsAndDecode, LegacyCsubLegalizesToClampedSubtract) {
  const std::array<uint32_t, 2> source =
      rdna3::build_flat(rdna3::kGlobalAtomicCsubU32Flat,
                        {.glc = 1, .seg = 2, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
  for (bool rdna35 : {false, true}) {
    const InstructionLegalization *entry =
        rdna35 ? lookup(kLegalization_rdna3_5_to_rdna4, source[0] >> 23,
                        rdna3::kGlobalAtomicCsubU32Flat)
               : lookup(kLegalization_rdna3_to_rdna4, source[0] >> 23,
                        rdna3::kGlobalAtomicCsubU32Flat);
    ASSERT_NE(entry, nullptr);
    ASSERT_EQ(entry->target_opcode, rdna4::kGlobalAtomicSubClampU32Vglobal);
    InstructionPolicyMachine machine(rocjitsu::IsaFamily::Rdna4);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const std::array<uint32_t, 3> target = rdna4::build_vglobal(
        entry->target_opcode, {.saddr = 4, .vdst = 6, .scope = 2, .th = 1, .vsrc = 0, .vaddr = 4});
    {
      util::FailureOr<uint32_t> result = machine.global(target, 2, 5, false);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), 0u);
    }
    {
      util::FailureOr<uint32_t> result = machine.global(target, 7, 5, false);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), 2u);
    }
  }
}

TEST(AtomicSemanticsAndDecode, TranslatedCompareStorePreservesOperandOrder) {
  for (uint16_t opcode : {cdna4::kDsCmpstB32Ds, cdna4::kDsCmpstRtnB32Ds, cdna4::kDsCmpstB64Ds,
                          cdna4::kDsCmpstRtnB64Ds}) {
    const std::array<uint32_t, 2> source =
        cdna4::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    const TranslationResult translated =
        cdna4_to_rdna4::translate_encoding_cdna4_to_rdna4(kEnc_DS, source[0], source[1], 0, opcode);
    ASSERT_EQ(translated.word_count, 2);
    for (bool equal : {false, true}) {
      InstructionPolicyMachine machine(rocjitsu::IsaFamily::Rdna4);
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      machine.wave->lds().write32(0x100, equal ? 2 : 3);
      machine.wave->lds().write32(0x104, 0);
      machine.cu->write_vgpr(machine.base, 0, 2);
      machine.cu->write_vgpr(machine.base + 1, 0, 0);
      machine.cu->write_vgpr(machine.base + 2, 0, 5);
      machine.cu->write_vgpr(machine.base + 3, 0, 0);
      machine.cu->write_vgpr(machine.base + 4, 0, 0x100);
      DecodeResult decoded = machine.decoder->decode(translated.words);
      ASSERT_FALSE(decoded.failed());
      std::unique_ptr<Instruction> instruction(std::move(decoded).value());
      EXPECT_TRUE(machine.cu->execute_instruction(instruction.get(), *machine.wave).succeeded());
      amdgpu::LocalMemPipeline pipeline;
      pipeline.issue(instruction.release(), *machine.wave);
      EXPECT_EQ(machine.wave->lds().read32(0x100), equal ? 5u : 3u);
      EXPECT_EQ(machine.wave->lds().read32(0x104), 0u);
      if (opcode == cdna4::kDsCmpstRtnB32Ds || opcode == cdna4::kDsCmpstRtnB64Ds) {
        EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), equal ? 2u : 3u);
      }
    }
  }
}

TEST(AtomicSemanticsAndDecode, ConditionalAndClampedDsSubtract) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    for (uint16_t opcode : {uint16_t{152}, uint16_t{153}, uint16_t{168}, uint16_t{169}}) {
      machine.wave->lds().write32(0x100, 2);
      machine.cu->write_vgpr(machine.base + 4, 0, 0x100);
      const std::array<uint32_t, 2> words =
          cdna5::build_vds(opcode, {.addr = 4, .data0 = 0, .vdst = 6});
      machine.wave->set_mode_raw(0xf0);
      machine.cu->write_vgpr(machine.base, 0, 5);
      machine.cu->write_vgpr(machine.base + 6, 0, 0xbad);
      std::unique_ptr<Instruction> instruction(machine.decoder->decode(words.data()).value());
      EXPECT_TRUE(machine.cu->execute_instruction(instruction.get(), *machine.wave).succeeded());
      amdgpu::LocalMemPipeline pipeline;
      pipeline.issue(instruction.release(), *machine.wave);
      witness("ds_conditional_clamped_sub", arch, machine.wave->lds().read32(0x100),
              (opcode & 1) ? 0 : 2);
      if (opcode >= 168) {
        EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), 2u);
      }
    }
  }
}

TEST(AtomicSemanticsAndDecode, GlobalOnlyPackedHalfAndScalarFloatAtomics) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const bool returns =
        arch != rocjitsu::IsaFamily::Cdna1; // MI100 forbids GLC on floating atomics.
    // Both opcodes are GLOBAL-only on these targets; FLAT and SCRATCH must reject them.
    for (uint16_t opcode : {uint16_t{77}, uint16_t{78}}) {
      for (uint8_t segment : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
        const std::array<uint32_t, 2> words = cdna1::build_flat(
            opcode, {.seg = segment, .glc = returns, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
        EXPECT_EQ(machine.decoder->decode(words.data()).failed(), segment != 2);
        if (segment != 2) {
          continue;
        }
        if (opcode == 78) {
          {
            util::FailureOr<uint32_t> result =
                machine.global(words, 0x3c004000, 0x42004400, false, returns);
            ASSERT_TRUE(result.succeeded());
            EXPECT_EQ(result.value(), 0x44004600u);
          }
          {
            util::FailureOr<uint32_t> result =
                machine.global(words, 0x00010001, 0x00010001, false, returns);
            ASSERT_TRUE(result.succeeded());
            EXPECT_EQ(result.value(), 0x00020002u);
          }
          {
            util::FailureOr<uint32_t> result =
                machine.global(words, 0x7bff7bff, 0x7bff7bff, false, returns);
            ASSERT_TRUE(result.succeeded());
            EXPECT_EQ(result.value(), 0x7c007c00u);
          }
        } else {
          {
            util::FailureOr<uint32_t> result = machine.global(words, 1, 1, false, returns);
            ASSERT_TRUE(result.succeeded());
            EXPECT_EQ(result.value(), 0u);
          }
        }
      }
    }
  }
}

TEST(AtomicSemanticsAndDecode, CdnaFlatOpcodesRespectSegment) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                   rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (uint8_t segment = 0; segment < 4; ++segment) {
      SCOPED_TRACE(::testing::Message() << "architecture " << arch << ", segment " << +segment);
      const auto load = cdna3::build_flat(cdna3::kFlatLoadDwordFlat, {.seg = segment});
      const auto atomic = cdna3::build_flat(cdna3::kFlatAtomicAddFlat, {.seg = segment});
      EXPECT_EQ(decoder->decode(load.data()).succeeded(), segment != 3);
      EXPECT_EQ(decoder->decode(atomic.data()).succeeded(), segment == 0 || segment == 2);
    }
  }
}
TEST(AtomicSemanticsAndDecode, FlatOpcodeGapsAndIllegalSegmentsHaveDistinctDiagnostics) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Rdna2}) {
    auto decoder = Decoder::create(arch);
    // FLAT_LOAD_UBYTE uses opcode 16 on CDNA3 and 8 on RDNA2. Segment 3 is reserved.
    const uint32_t load = arch == rocjitsu::IsaFamily::Cdna3 ? 0xdc400000u : 0xdc200000u;
    for (auto [word, expected] : {std::pair{0xdc000000u, "Invalid instruction opcode"},
                                  std::pair{load | 0xc000u, "invalid segment"}}) {
      const std::array<uint32_t, 2> words = {word, 0x007f0000};
      util::StringDiagnostic error;
      EXPECT_TRUE(decoder->decode_window(words, 0, error.emitter()).failed());
      EXPECT_NE(error.message().find(expected), std::string::npos) << error.message();
    }
  }
}

TEST(AtomicSemanticsAndDecode, GlobalOnlyCsubRejectsOtherSegments) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    for (uint8_t segment : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
      const std::array<uint32_t, 2> words =
          arch == rocjitsu::IsaFamily::Rdna2
              ? rdna2::build_flat(
                    52, {.seg = segment, .glc = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6})
              : rdna3::build_flat(
                    55, {.glc = 1, .seg = segment, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      EXPECT_EQ(machine.decoder->decode(words.data()).failed(), segment != 2);
    }
  }
}

TEST(AtomicSemanticsAndDecode, LegacyGlobalAddtidUsesScalarAddressAndSignedOffset) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const uint32_t scalar = machine.wave->sgpr_alloc().base;
    machine.cu->write_sgpr(scalar + 4, 0x1004);
    machine.cu->write_sgpr(scalar + 5, 0);
    machine.memory.write32(0x1000, 0x12345678);
    const std::array<uint32_t, 2> load =
        arch == rocjitsu::IsaFamily::Rdna2
            ? rdna2::build_flat(22, {.offset = 0x1ffc, .seg = 2, .saddr = 4, .vdst = 6})
            : rdna3::build_flat(40, {.offset = 0x1ffc, .seg = 2, .saddr = 4, .vdst = 6});
    {
      util::FailureOr<uint32_t> result = machine.run(load, 0, 0, 0, 0xf0, true);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), 0x12345678u);
    }
    const std::array<uint32_t, 2> store =
        arch == rocjitsu::IsaFamily::Rdna2
            ? rdna2::build_flat(23, {.offset = 0x1ffc, .seg = 2, .data = 0, .saddr = 4})
            : rdna3::build_flat(41, {.offset = 0x1ffc, .seg = 2, .data = 0, .saddr = 4});
    {
      util::FailureOr<uint32_t> result = machine.run(store, 0xabcdef01, 0, 0, 0xf0, true);
      ASSERT_TRUE(result.succeeded());
    }
    EXPECT_EQ(machine.memory.read32(0x1000), 0xabcdef01u);
    machine.cu->write_sgpr(scalar + 4, 0x2000);
    machine.memory.write32(0x2000, 0x11223344);
    const std::array<uint32_t, 2> boundary_load =
        arch == rocjitsu::IsaFamily::Rdna2
            ? rdna2::build_flat(22, {.offset = 0x1000, .seg = 2, .saddr = 4, .vdst = 6})
            : rdna3::build_flat(40, {.offset = 0x1000, .seg = 2, .saddr = 4, .vdst = 6});
    {
      util::FailureOr<uint32_t> result = machine.run(boundary_load, 0, 0, 0, 0xf0, true);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), arch == rocjitsu::IsaFamily::Rdna2 ? 0x11223344u : 0xabcdef01u);
    }
  }
}

TEST(AtomicSemanticsAndDecode, PackedAtomicsAcrossOlderTargets) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                   rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const bool returns =
        arch != rocjitsu::IsaFamily::Cdna1; // MI100 forbids GLC on floating atomics.
    const std::array<uint32_t, 2> buffer = cdna1::build_mubuf(
        78, {.glc = returns, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
    {
      util::FailureOr<uint32_t> result =
          machine.global(buffer, 0x3c004000, 0x42004400, true, returns);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), 0x44004600u);
    }
    {
      util::FailureOr<uint32_t> result =
          machine.global(buffer, 0x00010001, 0x00010001, true, returns);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), 0x00020002u);
    }
    {
      util::FailureOr<uint32_t> result =
          machine.global(buffer, 0x3c003c00, 0x10001000, true, returns);
      ASSERT_TRUE(result.succeeded());
      EXPECT_EQ(result.value(), 0x3c003c00u);
    }
    if (arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2) {
      continue;
    }
    for (bool bf16 : {false, true}) {
      const std::array<uint32_t, 2> global = cdna3::build_flat(
          bf16 ? 82 : 78, {.seg = 2, .sc0 = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      const uint32_t one_two = bf16 ? 0x3f804000u : 0x3c004000u;
      const uint32_t three_four = bf16 ? 0x40404080u : 0x42004400u;
      const uint32_t four_six = bf16 ? 0x408040c0u : 0x44004600u;
      {
        util::FailureOr<uint32_t> result =
            machine.global(global, one_two, three_four, false, returns);
        ASSERT_TRUE(result.succeeded());
        EXPECT_EQ(result.value(), four_six);
      }
      {
        util::FailureOr<uint32_t> result =
            machine.global(global, 0x00010001, 0x00010001, false, returns);
        ASSERT_TRUE(result.succeeded());
        EXPECT_EQ(result.value(), 0x00020002u);
      }
    }
  }
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna4}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    for (bool bf16 : {false, true}) {
      const std::array<uint32_t, 2> words =
          arch == rocjitsu::IsaFamily::Rdna4
              ? rdna4::build_vds(bf16 ? 171 : 170, {.addr = 4, .data0 = 0, .vdst = 6})
              : cdna3::build_ds(bf16 ? 184 : 183, {.addr = 4, .data0 = 0, .vdst = 6});
      for (uint32_t mode : {0u, 0xf0u}) {
        machine.wave->set_mode_raw(mode);
        machine.wave->lds().write32(0x100, 0x00010001);
        machine.cu->write_vgpr(machine.base + 4, 0, 0x100);
        machine.cu->write_vgpr(machine.base, 0, 0x00010001);
        DecodeResult decoded = machine.decoder->decode(words.data());
        ASSERT_FALSE(decoded.failed());
        std::unique_ptr<Instruction> instruction(std::move(decoded).value());
        EXPECT_TRUE(machine.cu->execute_instruction(instruction.get(), *machine.wave).succeeded());
        amdgpu::LocalMemPipeline pipeline;
        pipeline.issue(instruction.release(), *machine.wave);
        EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), 0x00010001u);
        EXPECT_EQ(machine.wave->lds().read32(0x100), mode ? 0x00020002u : 0u);
      }
    }
  }
}
} // namespace

namespace {
class AtomicPolicyExecutionTest : public testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  void SetUp() override { initialize(GetParam(), 1); }

  void initialize(rocjitsu::IsaFamily arch, uint32_t num_wf_slots) {
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = num_wf_slots;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    cache_.set_backing_memory(&memory_);
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(compute_unit_, "atomic_policy",
                                                                    config, &memory_, &cache_));
    decoder_ = Decoder::create(arch);
    wave_ = compute_unit_->dispatch_wf(0, 0, 106, 256);
    ASSERT_NE(wave_, nullptr);
    wave_->set_lds_base(compute_unit_->allocate_lds(512));
    wave_->set_lds_size(512);
    wave_->set_exec(1);
    wave_->set_lds_size(config.lds_size_kb * 1024);
    base_ = wave_->vgpr_alloc().base;
  }

  void TearDown() override {
    if (wave_) {
      wave_->halt();
    }
  }

  bool modern_policy() const {
    return GetParam() == rocjitsu::IsaFamily::Cdna5 || GetParam() == rocjitsu::IsaFamily::Rdna4;
  }

  // Float atomic rules captured on MI300A (gfx942) and MI350X (gfx950).
  bool measured_cdna() const {
    return GetParam() == rocjitsu::IsaFamily::Cdna3 || GetParam() == rocjitsu::IsaFamily::Cdna4;
  }

  bool gfx10() const {
    return GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
  }

  bool gfx11() const {
    return GetParam() == rocjitsu::IsaFamily::Rdna3 || GetParam() == rocjitsu::IsaFamily::Rdna3_5;
  }

  bool minmax_snan_wins() const { return gfx10() || gfx11() || measured_cdna(); }

  bool compare_first() const {
    return GetParam() == rocjitsu::IsaFamily::Cdna1 || GetParam() == rocjitsu::IsaFamily::Cdna2 ||
           GetParam() == rocjitsu::IsaFamily::Cdna3 || GetParam() == rocjitsu::IsaFamily::Cdna4 ||
           GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
  }

  std::array<uint32_t, 2> ds_words(uint16_t opcode) const {
    switch (GetParam()) {
    case rocjitsu::IsaFamily::Cdna1:
      return cdna1::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Cdna2:
      return cdna2::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Cdna3:
      return cdna3::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Cdna4:
      return cdna4::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Rdna1:
      return rdna1::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Rdna2:
      return rdna2::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Rdna3:
      return rdna3::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Rdna3_5:
      return rdna3_5::build_ds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Rdna4:
      return rdna4::build_vds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    case rocjitsu::IsaFamily::Cdna5:
      return cdna5::build_vds(opcode, {.addr = 4, .data0 = 0, .data1 = 2, .vdst = 6});
    default:
      ADD_FAILURE() << "Unexpected architecture";
      return {};
    }
  }

  uint16_t ds_add_return_opcode() const {
    switch (GetParam()) {
    case rocjitsu::IsaFamily::Cdna1:
      return cdna1::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Cdna2:
      return cdna2::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Cdna3:
      return cdna3::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Cdna4:
      return cdna4::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Cdna5:
      return cdna5::kDsAddRtnF32Vds;
    case rocjitsu::IsaFamily::Rdna1:
      return rdna1::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Rdna2:
      return rdna2::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Rdna3:
      return rdna3::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Rdna3_5:
      return rdna3_5::kDsAddRtnF32Ds;
    case rocjitsu::IsaFamily::Rdna4:
      return rdna4::kDsAddRtnF32Vds;
    default:
      return 0;
    }
  }

  uint64_t execute_ds(uint16_t opcode, uint64_t old_bits, uint64_t source_bits,
                      uint64_t compare_bits, uint32_t mode, uint32_t width = 4,
                      uint32_t address = 0x100) {
    constexpr uint32_t kAddress = 0x100;
    wave_->set_mode_raw(mode);
    if (width == 8) {
      wave_->lds().write64(kAddress, old_bits);
    } else {
      wave_->lds().write32(kAddress, static_cast<uint32_t>(old_bits));
    }
    const bool comparison = opcode == cdna4::kDsCmpstB32Ds || opcode == cdna4::kDsCmpstF32Ds ||
                            opcode == cdna4::kDsCmpstRtnB32Ds ||
                            opcode == cdna4::kDsCmpstRtnF32Ds || opcode == cdna4::kDsCmpstB64Ds ||
                            opcode == cdna4::kDsCmpstF64Ds || opcode == cdna4::kDsCmpstRtnB64Ds ||
                            opcode == cdna4::kDsCmpstRtnF64Ds;
    const bool reversed = comparison && compare_first();
    const uint64_t data0 = reversed ? compare_bits : source_bits;
    const uint64_t data1 = reversed ? source_bits : compare_bits;
    compute_unit_->write_vgpr(base_, 0, static_cast<uint32_t>(data0));
    compute_unit_->write_vgpr(base_ + 1, 0, static_cast<uint32_t>(data0 >> 32));
    compute_unit_->write_vgpr(base_ + 2, 0, static_cast<uint32_t>(data1));
    compute_unit_->write_vgpr(base_ + 3, 0, static_cast<uint32_t>(data1 >> 32));
    compute_unit_->write_vgpr(base_ + 4, 0, address);
    compute_unit_->write_vgpr(base_ + 6, 0, 0xbad);
    compute_unit_->write_vgpr(base_ + 7, 0, 0xbad);
    const std::array<uint32_t, 2> words = ds_words(opcode);
    std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
    if (!instruction) {
      ADD_FAILURE() << "Invalid DS opcode " << opcode;
      return 0;
    }
    EXPECT_TRUE(compute_unit_->execute_instruction(instruction.get(), *wave_).succeeded());
    if (!instruction->data()) {
      ADD_FAILURE() << "No memory request for " << instruction->mnemonic();
      return old_bits;
    }
    const bool returns = instruction->data_as<amdgpu::VectorMemState>()->is_load;
    // Requests must snapshot MODE during execution, before deferred memory work.
    wave_->set_mode_raw(mode ^ 0xf0);
    amdgpu::LocalMemPipeline pipeline;
    pipeline.issue(instruction.release(), *wave_);
    if (returns) {
      EXPECT_EQ(compute_unit_->read_vgpr(base_ + 6, 0), static_cast<uint32_t>(old_bits));
      if (width == 8) {
        EXPECT_EQ(compute_unit_->read_vgpr(base_ + 7, 0), static_cast<uint32_t>(old_bits >> 32));
      }
    }
    return width == 8 ? wave_->lds().read64(kAddress) : wave_->lds().read32(kAddress);
  }

  std::array<uint32_t, 3> memory_words(bool buffer, bool compare = false) const {
    std::array<uint32_t, 2> words{};
    switch (GetParam()) {
    case rocjitsu::IsaFamily::Cdna1:
      if (buffer) {
        words = cdna1::build_mubuf(cdna1::kBufferAtomicAddF32Mubuf,
                                   {.vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words = cdna1::build_flat(cdna1::kGlobalAtomicAddF32Flat,
                                  {.seg = 2, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Cdna2:
      if (buffer) {
        words = cdna2::build_mubuf(cdna2::kBufferAtomicAddF32Mubuf,
                                   {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words =
            cdna2::build_flat(cdna2::kGlobalAtomicAddF32Flat,
                              {.seg = 2, .glc = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Cdna3:
      if (buffer) {
        words = cdna3::build_mubuf(cdna3::kBufferAtomicAddF32Mubuf,
                                   {.sc0 = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words =
            cdna3::build_flat(cdna3::kFlatAtomicAddF32Flat,
                              {.seg = 2, .sc0 = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Cdna4:
      if (buffer) {
        words = cdna4::build_mubuf(cdna4::kBufferAtomicAddF32Mubuf,
                                   {.sc0 = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words =
            cdna4::build_flat(cdna4::kFlatAtomicAddF32Flat,
                              {.seg = 2, .sc0 = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Rdna1:
      if (buffer) {
        words = rdna1::build_mubuf(rdna1::kBufferAtomicFcmpswapMubuf,
                                   {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words =
            rdna1::build_flat(rdna1::kFlatAtomicFcmpswapFlat,
                              {.seg = 2, .glc = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Rdna2:
      if (buffer) {
        words = rdna2::build_mubuf(rdna2::kBufferAtomicFcmpswapMubuf,
                                   {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words =
            rdna2::build_flat(rdna2::kFlatAtomicFcmpswapFlat,
                              {.seg = 2, .glc = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Rdna3:
      if (buffer) {
        words = rdna3::build_mubuf(
            (compare ? rdna3::kBufferAtomicCmpswapF32Mubuf : rdna3::kBufferAtomicAddF32Mubuf),
            {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words = rdna3::build_flat(
            (compare ? rdna3::kFlatAtomicCmpswapF32Flat : rdna3::kFlatAtomicAddF32Flat),
            {.glc = 1, .seg = 2, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Rdna3_5:
      if (buffer) {
        words = rdna3_5::build_mubuf(
            (compare ? rdna3_5::kBufferAtomicCmpswapF32Mubuf : rdna3_5::kBufferAtomicAddF32Mubuf),
            {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128});
      } else {
        words = rdna3_5::build_flat(
            (compare ? rdna3_5::kFlatAtomicCmpswapF32Flat : rdna3_5::kFlatAtomicAddF32Flat),
            {.glc = 1, .seg = 2, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
      }
      break;
    case rocjitsu::IsaFamily::Rdna4:
      if (buffer) {
        return rdna4::build_vbuffer(
            rdna4::kBufferAtomicAddF32Vbuffer,
            {.soffset = 124, .vdata = 0, .rsrc = 4, .scope = 2, .th = 1, .offen = 1, .vaddr = 4});
      }
      return rdna4::build_vglobal(
          rdna4::kGlobalAtomicAddF32Vglobal,
          {.saddr = 4, .vdst = 6, .scope = 2, .th = 1, .vsrc = 0, .vaddr = 4});
    case rocjitsu::IsaFamily::Cdna5:
      if (buffer) {
        return cdna5::build_vbuffer(
            cdna5::kBufferAtomicAddF32Vbuffer,
            {.soffset = 124, .vdata = 0, .rsrc = 4, .scope = 2, .th = 1, .offen = 1, .vaddr = 4});
      }
      return cdna5::build_vglobal(
          cdna5::kGlobalAtomicAddF32Vglobal,
          {.saddr = 4, .vdst = 6, .scope = 2, .th = 1, .vsrc = 0, .vaddr = 4});
    default:
      ADD_FAILURE() << "Unexpected memory architecture";
      break;
    }
    return {words[0], words[1], 0};
  }

  uint32_t execute_memory(bool buffer, uint32_t old_bits, uint32_t source_bits, uint32_t mode,
                          bool comparison = false, uint32_t compare_bits = 0) {
    return static_cast<uint32_t>(execute_memory_words(
        memory_words(buffer, comparison), buffer, old_bits, source_bits, mode, 4, compare_bits));
  }

  // CDNA3/4 BUFFER or GLOBAL atomic with an explicit opcode and width.
  uint64_t execute_cdna_memory(uint16_t opcode, bool buffer, uint64_t old_bits,
                               uint64_t source_bits, uint32_t mode, uint32_t width) {
    std::array<uint32_t, 2> words{};
    if (GetParam() == rocjitsu::IsaFamily::Cdna4) {
      words = buffer
                  ? cdna4::build_mubuf(
                        opcode, {.sc0 = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128})
                  : cdna4::build_flat(
                        opcode, {.seg = 2, .sc0 = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
    } else {
      words = buffer
                  ? cdna3::build_mubuf(
                        opcode, {.sc0 = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128})
                  : cdna3::build_flat(
                        opcode, {.seg = 2, .sc0 = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
    }
    return execute_memory_words({words[0], words[1], 0}, buffer, old_bits, source_bits, mode,
                                width);
  }

  uint64_t execute_memory_words(const std::array<uint32_t, 3> &words, bool buffer,
                                uint64_t old_bits, uint64_t source_bits, uint32_t mode,
                                uint32_t width, uint32_t compare_bits = 0) {
    constexpr uint32_t kAddress = 0x1000;
    if (width == 8) {
      memory_.write64(kAddress, old_bits);
    } else {
      memory_.write32(kAddress, static_cast<uint32_t>(old_bits));
    }
    wave_->set_mode_raw(mode);
    const uint32_t scalar_base = wave_->sgpr_alloc().base;
    compute_unit_->write_sgpr(scalar_base + 4, kAddress);
    compute_unit_->write_sgpr(scalar_base + 5, 0);
    compute_unit_->write_sgpr(scalar_base + 6, 4096);
    // RDNA3+ selects this fixture's range rule; CDNA1-4 and RDNA need a valid format.
    // CDNA5 uses the default descriptor encoding.
    uint32_t word3 = 0;
    if (amdgpu::addr_calc::uses_rdna_buffer_range_check(GetParam())) {
      word3 = (2u << 28) | kRdnaFormat32;
    } else if (amdgpu::addr_calc::uses_rdna_buffer_addressing(GetParam())) {
      word3 = kRdnaFormat32;
    } else if (arch_is_cdna_4_or_lower(GetParam())) {
      word3 = kGfx9DataFormat32;
    }
    compute_unit_->write_sgpr(scalar_base + 7, word3);
    compute_unit_->write_vgpr(base_, 0, static_cast<uint32_t>(source_bits));
    compute_unit_->write_vgpr(base_ + 1, 0,
                              width == 8 ? static_cast<uint32_t>(source_bits >> 32) : compare_bits);
    compute_unit_->write_vgpr(base_ + 4, 0, 0);
    compute_unit_->write_vgpr(base_ + 5, 0, 0);
    compute_unit_->write_vgpr(base_ + 6, 0, 0xbad);
    compute_unit_->write_vgpr(base_ + 7, 0, 0xbad);
    std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
    if (!instruction) {
      ADD_FAILURE() << "Invalid memory atomic";
      return old_bits;
    }
    EXPECT_TRUE(compute_unit_->execute_instruction(instruction.get(), *wave_).succeeded());
    if (!instruction->data()) {
      ADD_FAILURE() << "No request for " << instruction->mnemonic();
      return old_bits;
    }
    wave_->set_mode_raw(mode ^ 0xf0);
    amdgpu::GlobalMemPipeline pipeline(nullptr, &cache_);
    pipeline.issue(instruction.release(), *wave_);
    // MI100 floating atomics only support the non-returning encoding.
    const uint32_t returned = base_ + (buffer ? 0 : 6);
    if (GetParam() == rocjitsu::IsaFamily::Cdna1) {
      EXPECT_EQ(compute_unit_->read_vgpr(returned, 0),
                buffer ? static_cast<uint32_t>(source_bits) : 0xbadu);
    } else {
      EXPECT_EQ(compute_unit_->read_vgpr(returned, 0), static_cast<uint32_t>(old_bits));
      if (width == 8) {
        EXPECT_EQ(compute_unit_->read_vgpr(returned + 1, 0), static_cast<uint32_t>(old_bits >> 32));
      }
    }
    if (width == 8) {
      return memory_.read64(kAddress);
    }
    return memory_.read32(kAddress);
  }

  amdgpu::GpuMemory memory_{"atomic_policy_memory"};
  amdgpu::L2Cache cache_{"atomic_policy_cache"};
  std::unique_ptr<amdgpu::ComputeUnitCore> compute_unit_;
  std::unique_ptr<Decoder> decoder_;
  amdgpu::Wavefront *wave_ = nullptr;
  uint32_t base_ = 0;
};

TEST(AtomicPolicyExecutionTestSetup, RejectedComputeUnitAllowsTearDown) {
  class RejectedFixture : public AtomicPolicyExecutionTest {
  public:
    void TestBody() override {}
    void SetUp() override { initialize(rocjitsu::IsaFamily::Cdna3, 33); }
    using AtomicPolicyExecutionTest::TearDown;

    bool setup_stopped() const { return !compute_unit_ && !wave_; }
  };

  RejectedFixture fixture;
  ::testing::TestPartResultArray failures;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &failures);
    fixture.SetUp();
  }
  EXPECT_TRUE(fixture.setup_stopped());
  fixture.TearDown();
  ASSERT_GE(failures.size(), 1);
  EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
  EXPECT_NE(std::string(failures.GetTestPartResult(0).message())
                .find("num_wf_slots exceeds the ISA maximum of 32"),
            std::string::npos);
}

TEST_P(AtomicPolicyExecutionTest, DirectLdsLoadConvertsAndBroadcastsToActiveQuads) {
  const bool gfx12 = GetParam() == rocjitsu::IsaFamily::Rdna4;
  if (!gfx12 && GetParam() != rocjitsu::IsaFamily::Rdna3 &&
      GetParam() != rocjitsu::IsaFamily::Rdna3_5) {
    GTEST_SKIP() << "Direct LDS loads start with RDNA3";
  }
  // Physical GFX1100/1201: M0 addresses one DWORD; any active lane enables
  // all four writes in its quad. Preserve the workgroup allocation offset.
  wave_->set_lds_base(4096);
  wave_->lds().write32(16, 0xfacefeed);
  wave_->lds().write32(4096 + 16, 0x918293e4);
  const std::array<uint32_t, 5> types{0, 1, 2, 4, 5};
  const std::array<uint32_t, 5> values{0xe4, 0x93e4, 0x918293e4, 0xffffffe4, 0xffff93e4};
  for (uint32_t i = 0; i < types.size(); ++i) {
    for (uint64_t mask :
         {uint64_t{0}, uint64_t{0x81810101}, uint64_t{1} << (wave_->wf_size() - 1)}) {
      SCOPED_TRACE(testing::Message() << types[i] << ',' << mask);
      wave_->set_exec(mask);
      wave_->set_m0((types[i] << 16) | 16);
      for (uint32_t lane = 0; lane < wave_->wf_size(); ++lane) {
        compute_unit_->write_vgpr(base_ + 6, lane, 0xdeadbeef);
      }
      std::array<uint32_t, 1> words;
      if (gfx12) {
        words = rdna4::build_vdsdir(1, {.vdst = 6});
      } else {
        words = rdna3::build_ldsdir(1, {.vdst = 6});
      }
      auto decoded = decoder_->decode(words.data());
      ASSERT_FALSE(decoded.failed());
      auto instruction = std::move(decoded).value();
      ASSERT_TRUE(compute_unit_->execute_instruction(instruction.get(), *wave_).succeeded());
      ASSERT_FALSE(wave_->instruction_execution_failed());
      ASSERT_TRUE(instruction->is_memory_op());
      if (mask) {
        ASSERT_NE(instruction->data(), nullptr);
        amdgpu::LocalMemPipeline pipeline;
        pipeline.issue(instruction.release(), *wave_);
      } else {
        EXPECT_EQ(instruction->data(), nullptr);
      }
      for (uint32_t lane = 0; lane < wave_->wf_size(); ++lane) {
        EXPECT_EQ(compute_unit_->read_vgpr(base_ + 6, lane),
                  mask & (uint64_t{15} << (lane & ~3u)) ? values[i] : 0xdeadbeefu)
            << lane;
      }
      EXPECT_EQ(wave_->exec(), mask);
      EXPECT_TRUE(wave_->wait_counters().empty());
    }
  }
  EXPECT_EQ(wave_->lds().read32(16), 0xfacefeedu);
}

TEST_P(AtomicPolicyExecutionTest, DsScalarDenormalModesAndRounding) {
  for (uint16_t opcode : {uint16_t{21}, ds_add_return_opcode()}) {
    for (uint32_t denorm_mode = 0; denorm_mode < 4; ++denorm_mode) {
      const uint32_t mode = denorm_mode << 4;
      EXPECT_EQ(execute_ds(opcode, 1, 1, 0, mode), denorm_mode == 3 ? 2u : 0u);
      EXPECT_EQ(execute_ds(opcode, 0x00800001, 0x80800000, 0, mode), (denorm_mode & 2) ? 1u : 0u);
    }
    EXPECT_EQ(execute_ds(opcode, 0x3f800000, 0x33800000, 0, 0xff), 0x3f800000u);
  }
  EXPECT_EQ(execute_ds(18, 1, 0x3f800000, 0, 0), modern_policy() || minmax_snan_wins() ? 0u : 1u);
  EXPECT_EQ(execute_ds(18, 0, 0x80000000, 0, 0xf0), 0x80000000u);
  EXPECT_EQ(execute_ds(19, 0x80000000, 0, 0, 0xf0), 0u);
  EXPECT_EQ(execute_ds(21, 0x7fc00002, 0x7fc00004, 0, 0), 0x7fc00004u);
  EXPECT_EQ(execute_ds(21, 0x7f800000, 0xff800000, 0, 0), 0xffc00000u);
  EXPECT_EQ(execute_ds(21, 0xff800000, 0x7f800000, 0, 0), 0xffc00000u);
  for (uint16_t opcode : {18, 19}) {
    EXPECT_EQ(execute_ds(opcode, 0x7f800002, 0x3f800000, 0, 0),
              modern_policy() ? 0x3f800000u : 0x7fc00002u);
    EXPECT_EQ(execute_ds(opcode, 0x3f800000, 0x7f800004, 0, 0),
              modern_policy() ? 0x3f800000u : 0x7fc00004u);
    EXPECT_EQ(execute_ds(opcode, 0x7fc00002, 0x3f800000, 0, 0), 0x3f800000u);
    EXPECT_EQ(execute_ds(opcode, 0x3f800000, 0x7fc00004, 0, 0), 0x3f800000u);
    EXPECT_EQ(execute_ds(opcode, 0x7fc00002, 0x7fc00004, 0, 0),
              modern_policy() || minmax_snan_wins() ? 0x7fc00004u : 0x7fc00002u);
    EXPECT_EQ(execute_ds(opcode, 0x7fc00002, 0x7f800004, 0, 0), 0x7fc00004u);
  }
}

TEST_P(AtomicPolicyExecutionTest, DsMinMaxIgnoreOutputDenormalControl) {
  for (uint16_t opcode : {18, 19, 82, 83}) {
    const bool wide = opcode >= 64;
    const uint32_t width = wide ? 8 : 4;
    const uint64_t sign = wide ? 0x8000000000000000ULL : 0x80000000ULL;
    const uint64_t nan = wide ? 0x7ff8000000000002ULL : 0x7fc00002ULL;
    const bool minimum = (opcode & 1) == 0;
    const uint64_t selected = minimum ? 1 : 2;
    // MIN/MAX only use the input-denormal control, including NaN selection.
    for (uint32_t mode : {0x50u, 0xf0u}) {
      EXPECT_EQ(execute_ds(opcode, 1, 2, 0, mode, width), selected);
      EXPECT_EQ(execute_ds(opcode, sign | 1, sign | 2, 0, mode, width), sign | (minimum ? 2 : 1));
      EXPECT_EQ(execute_ds(opcode, 1, nan, 0, mode, width), 1u);
      EXPECT_EQ(execute_ds(opcode, nan, sign | 1, 0, mode, width), sign | 1);
    }
  }
}

TEST_P(AtomicPolicyExecutionTest, DsMinMaxBothNanPayloads) {
  for (uint16_t opcode : {uint16_t{18}, uint16_t{19}, uint16_t{82}, uint16_t{83}}) {
    const bool wide = opcode >= 64;
    const uint32_t width = wide ? 8 : 4;
    const uint64_t quiet = wide ? 0x8000000000000ULL : 0x400000ULL;
    const uint64_t old_nan = wide ? 0x7ff0000000000002ULL : 0x7f800002ULL;
    const uint64_t source_nan = wide ? 0xfff0000000000004ULL : 0xff800004ULL;
    for (bool quiet_old : {false, true}) {
      for (bool quiet_source : {false, true}) {
        const uint64_t old_bits = old_nan | (quiet_old ? quiet : 0);
        const uint64_t source_bits = source_nan | (quiet_source ? quiet : 0);
        // GFX10, GFX11 and MI300A/MI350X prefer signaling data, then signaling memory.
        uint64_t selected = source_bits;
        if (minmax_snan_wins()) {
          selected = quiet_source && !quiet_old ? old_bits : source_bits;
        } else if (!modern_policy() && !(quiet_old && !quiet_source)) {
          selected = old_bits;
        }
        EXPECT_EQ(execute_ds(opcode, old_bits, source_bits, 0, 0xf0, width), selected | quiet);
      }
    }
  }
}

// MI300A and MI350X capture rows. The returning and non-returning forms on
// GFX10 and GFX11 also select among MODE-flushed inputs.
TEST_P(AtomicPolicyExecutionTest, DsMinMaxSelectFlushedInputsAndPreferSignalingData) {
  if (!minmax_snan_wins()) {
    GTEST_SKIP() << "Captured on GFX10, GFX11, MI300A and MI350X";
  }
  struct Row {
    uint16_t opcode;
    uint32_t width, mode;
    uint64_t memory, data, expected;
  };
  constexpr std::array<Row, 10> kRows = {{
      {cdna4::kDsMaxF32Ds, 4, 0x300, 0x00000001, 0x80000000, 0x00000000},        // lane 54
      {cdna4::kDsMinF32Ds, 4, 0x300, 0x00000001, 0x00000001, 0x00000000},        // lane 106
      {cdna4::kDsMinF32Ds, 4, 0x300, 0x80000001, 0x00000000, 0x80000000},        // lane 14
      {cdna4::kDsMaxF32Ds, 4, 0x310, 0x00000001, 0x00000000, 0x00000001},        // lane 2
      {cdna4::kDsMaxF32Ds, 4, 0x320, 0x00000001, 0x00000000, 0x00000000},        // lane 2
      {cdna4::kDsMaxF32Ds, 4, 0x300, 0xffc00000, 0x7fc00000, 0x7fc00000},        // lane 594
      {cdna4::kDsMaxF32Ds, 4, 0x300, 0x7fa12345, 0x7f800001, 0x7fc00001},        // lane 648
      {cdna4::kDsMinF64Ds, 8, 0x300, 0x8000000000000001, 0, 0x8000000000000000}, // lane 14
      {cdna4::kDsMaxF64Ds, 8, 0x300, 0xfff8000000000000, 0x7ff8000000000000,
       0x7ff8000000000000}, // lane 517
      {cdna4::kDsMaxF64Ds, 8, 0x300, 0x7ff4000012345678, 0x7ff0000000000001,
       0x7ff8000000000001}, // lane 564
  }};
  for (const Row &row : kRows) {
    for (uint16_t opcode : {row.opcode, static_cast<uint16_t>(row.opcode + 32)}) {
      SCOPED_TRACE(testing::Message() << std::hex << "opcode=" << opcode << " mode=" << row.mode
                                      << " memory=" << row.memory << " data=" << row.data);
      EXPECT_EQ(execute_ds(opcode, row.memory, row.data, 0, row.mode, row.width), row.expected);
    }
  }
}

TEST_P(AtomicPolicyExecutionTest, DsConditionalExchangeUsesData0SignBits) {
  // Both halves have independent enables; DATA1 is deliberately unrelated.
  constexpr uint64_t kOld = 0x1234567800000002ULL;
  constexpr uint64_t kUnrelatedData1 = 0xfedcba9876543210ULL;
  for (uint32_t enables = 0; enables < 4; ++enables) {
    const uint64_t source = 0x0000000500000007ULL | ((enables & 1u) ? 0x80000000ULL : 0) |
                            ((enables & 2u) ? 0x8000000000000000ULL : 0);
    const uint64_t expected = ((enables & 1u) ? 7ULL : 2ULL) |
                              ((enables & 2u) ? 0x0000000500000000ULL : 0x1234567800000000ULL);
    EXPECT_EQ(execute_ds(cdna4::kDsCondxchg32RtnB64Ds, kOld, source, kUnrelatedData1, 0, 8,
                         /*address=*/0x10107),
              expected);
  }
}

TEST_P(AtomicPolicyExecutionTest, DsIntegerCompareStoreOrderAndReturn) {
  for (uint16_t opcode : {16, 48, 80, 112}) {
    const uint32_t width = opcode >= 80 ? 8 : 4;
    const uint64_t old_bits = width == 8 ? 0x1234567800000002ULL : 2;
    const uint64_t replacement = width == 8 ? 0x9876543200000005ULL : 5;
    EXPECT_EQ(execute_ds(opcode, old_bits, replacement, old_bits, 0, width), replacement);
    EXPECT_EQ(execute_ds(opcode, old_bits, replacement, old_bits + 1, 0, width), old_bits);
  }
}

TEST_P(AtomicPolicyExecutionTest, DsWrapUsesUnsignedComparisonAndBothSourceRegisters) {
  if (modern_policy()) {
    GTEST_SKIP() << "RDNA4 and CDNA5 do not expose DS_WRAP_RTN_B32";
  }
  struct Case {
    uint32_t old, sub, add, expected;
  };
  // These boundary cases also match a compute-only witness on physical gfx1100.
  constexpr Case cases[] = {
      {9, 4, 20, 5},
      {3, 4, 20, 23},
      {4, 4, 20, 0},
      {0, 0, 1, 0},
      {0x80000000u, 1, 7, 0x7fffffffu},
      {1, 0x80000000u, 7, 8},
      {0xffffffffu, 0xffffffffu, 17, 0},
      {0xfffffff0u, 0xffffffffu, 32, 16},
  };
  for (const auto &c : cases) {
    EXPECT_EQ(execute_ds(cdna4::kDsWrapRtnB32Ds, c.old, c.sub, c.add, 0), c.expected);
  }
}

TEST_P(AtomicPolicyExecutionTest, DsWrapSerializesSharedAddressesAndPreservesInactiveLanes) {
  if (modern_policy()) {
    GTEST_SKIP() << "RDNA4 and CDNA5 do not expose DS_WRAP_RTN_B32";
  }
  const uint32_t last = wave_->wf_size() - 1;
  wave_->set_exec(1 | (uint64_t{1} << last));
  wave_->lds().write32(0x100, 9);
  for (uint32_t lane : {0u, 1u, last}) {
    compute_unit_->write_vgpr(base_, lane, 4);
    compute_unit_->write_vgpr(base_ + 2, lane, 20);
    compute_unit_->write_vgpr(base_ + 4, lane, 0x100);
    compute_unit_->write_vgpr(base_ + 6, lane, 0xdeadbeef);
  }
  const auto words = ds_words(cdna4::kDsWrapRtnB32Ds);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
  ASSERT_NE(inst, nullptr);
  ASSERT_TRUE(compute_unit_->execute_instruction(inst.get(), *wave_).succeeded());
  ASSERT_NE(inst->data(), nullptr);
  const auto *request = inst->data_as<amdgpu::VectorMemState>();
  EXPECT_EQ(request->wait_counter_type,
            GetParam() == rocjitsu::IsaFamily::Rdna3 || GetParam() == rocjitsu::IsaFamily::Rdna3_5
                ? amdgpu::WaitCounterType::DSCNT
                : amdgpu::WaitCounterType::LGKMCNT);
  EXPECT_EQ(request->lane_mask, wave_->exec());
  amdgpu::LocalMemPipeline pipeline;
  pipeline.issue(inst.release(), *wave_);
  EXPECT_EQ(wave_->lds().read32(0x100), 1);
  const auto first = compute_unit_->read_vgpr(base_ + 6, 0);
  const auto second = compute_unit_->read_vgpr(base_ + 6, last);
  EXPECT_TRUE((first == 9 && second == 5) || (first == 5 && second == 9));
  EXPECT_EQ(compute_unit_->read_vgpr(base_ + 6, 1), 0xdeadbeef);
}

TEST_P(AtomicPolicyExecutionTest, TwoAddressDsWrapsEachOffsetBeforeRelocation) {
  if (GetParam() != rocjitsu::IsaFamily::Rdna3 && GetParam() != rocjitsu::IsaFamily::Rdna3_5 &&
      GetParam() != rocjitsu::IsaFamily::Rdna4) {
    GTEST_SKIP() << "GFX11/GFX12 DS encodings";
  }
  wave_->set_lds_base(512);
  wave_->set_lds_size(512);
  wave_->lds().write32(wave_->lds_base(), 0xabcddcba);
  wave_->lds().write32(wave_->lds_base() + 4, 0x31323334u);
  compute_unit_->write_vgpr(base_ + 2, 0, 0xfffffffcu);
  compute_unit_->write_vgpr(base_ + 3, 0, 31);
  compute_unit_->write_vgpr(base_ + 4, 0, 32);
  for (bool store : {false, true}) {
    // ds_load_2addr_b32 or ds_store_2addr_b32, at DWORD offsets one and two.
    const std::array words =
        store ? std::array{0xd8380201u, 0x00040302u} : std::array{0xd8dc0201u, 0x14000002u};
    auto inst = decoder_->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(compute_unit_->execute_instruction(inst.value().get(), *wave_).succeeded());
    ASSERT_NE(inst.value()->data(), nullptr);
    const auto *payload = inst.value()->data_as<amdgpu::VectorMemState>();
    EXPECT_EQ(payload->per_lane_addr[0], wave_->lds_base());
    EXPECT_EQ(payload->ds2_per_lane_addr[0], wave_->lds_base() + 4);
    amdgpu::LocalMemPipeline pipeline;
    pipeline.issue(std::move(inst).value().release(), *wave_);
    EXPECT_EQ(wave_->lds().read32(wave_->lds_base()), store ? 31u : 0xabcddcbau);
    EXPECT_EQ(wave_->lds().read32(wave_->lds_base() + 4), store ? 32u : 0x31323334u);
    EXPECT_EQ(compute_unit_->read_vgpr(base_ + 20, 0), 0xabcddcbau);
    EXPECT_EQ(compute_unit_->read_vgpr(base_ + 21, 0), 0x31323334u);
  }
}

TEST_P(AtomicPolicyExecutionTest, LdsStackUpdatesPointerAndResultWithoutAnIntersectionEngine) {
  const bool gfx12 = GetParam() == rocjitsu::IsaFamily::Rdna4;
  if (!gfx12 && GetParam() != rocjitsu::IsaFamily::Rdna3 &&
      GetParam() != rocjitsu::IsaFamily::Rdna3_5) {
    GTEST_SKIP() << "This target has no LDS stack instruction";
  }
  const uint32_t high = wave_->wf_size() - 1;
  wave_->set_exec(1 | (uint64_t{1} << high));
  std::array<uint32_t, 2> words;
  if (gfx12) {
    words = rdna4::build_vds(rdna4::kDsBvhStackPush4Pop1RtnB32Vds,
                             {.offset0 = 16, .addr = 16, .data0 = 0, .data1 = 4, .vdst = 12});
  } else if (GetParam() == rocjitsu::IsaFamily::Rdna3) {
    words = rdna3::build_ds(rdna3::kDsBvhStackRtnB32Ds,
                            {.offset1 = 16, .addr = 16, .data0 = 0, .data1 = 4, .vdst = 12});
  } else {
    words = rdna3_5::build_ds(rdna3_5::kDsBvhStackRtnB32Ds,
                              {.offset1 = 16, .addr = 16, .data0 = 0, .data1 = 4, .vdst = 12});
  }
  for (uint32_t lane : {0u, 1u, high}) {
    compute_unit_->write_vgpr(base_, lane, 0xffffffff);
    compute_unit_->write_vgpr(base_ + 16, lane, lane << (gfx12 ? 15 : 18));
    compute_unit_->write_vgpr(base_ + 12, lane, 0xdeadbeef);
  }
  for (uint32_t step = 0; step < 8; ++step) {
    for (uint32_t lane : {0u, high}) {
      compute_unit_->write_vgpr(base_, lane, step == 7 ? 0xfffffff8 : 0xffffffff);
      for (uint32_t i = 0; i < 4; ++i) {
        compute_unit_->write_vgpr(base_ + 4 + i, lane,
                                  step == 0 || step == 7 ? 0x104 + i * 0x100
                                  : step == 6 && i == 0  ? 0xfffffffd
                                                         : 0xffffffff);
      }
    }
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    const InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.uses.contains(RegisterRef{RegClass::VGPR, 16, 1}));
    EXPECT_TRUE(def_use.defs.contains(RegisterRef{RegClass::VGPR, 16, 1}));
    ASSERT_TRUE(compute_unit_->execute_instruction(inst.get(), *wave_).succeeded());
    ASSERT_NE(inst->data(), nullptr);
    EXPECT_EQ(inst->data_as<amdgpu::VectorMemState>()->wait_counter_type,
              amdgpu::WaitCounterType::DSCNT);
    amdgpu::LocalMemPipeline pipeline;
    pipeline.issue(inst.release(), *wave_);
    EXPECT_TRUE(wave_->wait_counters().empty());
    for (uint32_t lane : {0u, high}) {
      EXPECT_EQ(compute_unit_->read_vgpr(base_ + 12, lane), step < 4 ? 0x104 + step * 0x100
                                                            : step == 6 && !gfx12 ? 0xfffffffd
                                                            : step == 7 && gfx12  ? 0x104
                                                                                  : 0xfffffffe);
      const uint32_t left = step == 7 && gfx12 ? 3 : step < 3 ? 3 - step : 0;
      EXPECT_EQ(compute_unit_->read_vgpr(base_ + 16, lane),
                (lane << (gfx12 ? 15 : 18)) | (gfx12 ? (left << 10) | (left << 5) | left : left));
    }
    EXPECT_EQ(compute_unit_->read_vgpr(base_ + 12, 1), 0xdeadbeef);
    EXPECT_EQ(compute_unit_->read_vgpr(base_ + 16, 1), 1u << (gfx12 ? 15 : 18));
  }
  if (!gfx12) {
    // Child slot zero is empty. The next child takes an LDS round trip,
    // clearing the popped ring slot even when the index wraps.
    wave_->set_exec(1);
    compute_unit_->write_vgpr(base_, 0, 0xffffffffu);
    constexpr uint32_t children[] = {0xffffffffu, 0x204, 0x304, 0xffffffffu};
    for (unsigned i = 0; i < 4; ++i) {
      compute_unit_->write_vgpr(base_ + 4 + i, 0, children[i]);
    }
    for (uint32_t index : {15u, 0xffffu, 0x3ffffu}) {
      SCOPED_TRACE(index);
      const bool saturated = index == 0x3ffff;
      compute_unit_->write_vgpr(base_ + 16, 0, index);
      // Saturating both pushes overwrites slot 15. The pop consumes slot 14.
      const uint32_t popped = wave_->lds_base() + (saturated ? 14 * 128 : 0);
      wave_->lds().write32(popped, 0xdeadbeef);
      auto decoded = decoder_->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_TRUE(compute_unit_->execute_instruction(decoded.value().get(), *wave_).succeeded());
      amdgpu::LocalMemPipeline pipeline;
      pipeline.issue(decoded.value().release(), *wave_);
      EXPECT_EQ(compute_unit_->read_vgpr(base_ + 12, 0), saturated ? 0xdeadbeefu : 0x204u);
      EXPECT_EQ(compute_unit_->read_vgpr(base_ + 16, 0), saturated ? index - 1 : index + 1);
      EXPECT_EQ(wave_->lds().read32(popped), 0xffffffffu);
      EXPECT_EQ(wave_->lds().read32(wave_->lds_base() + 15 * 128), saturated ? 0x204u : 0x304u);
    }
  }
  // The stack base lies in another workgroup's allocation. The first GFX11 child
  // returns directly. Pop operations that require an out-of-window LDS word read zero.
  wave_->set_lds_size(512);
  wave_->set_exec(1);
  constexpr uint32_t neighbor = 1024;
  compute_unit_->write_vgpr(base_ + 16, 0, (neighbor / 4) << (gfx12 ? 15 : 18));
  compute_unit_->write_vgpr(base_, 0, 0xffffffff);
  for (unsigned slot = 0; slot < 4; ++slot) {
    wave_->lds().write32(wave_->lds_base() + neighbor + slot * 128, 0xdeadbeef);
  }
  for (bool push : {true, false}) {
    for (unsigned slot = 0; slot < 4; ++slot) {
      compute_unit_->write_vgpr(base_ + 4 + slot, 0, push ? 0x104 + slot * 0x100 : 0xffffffff);
    }
    auto inst = decoder_->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(compute_unit_->execute_instruction(inst.value().get(), *wave_).succeeded());
    amdgpu::LocalMemPipeline pipeline;
    pipeline.issue(std::move(inst).value().release(), *wave_);
    EXPECT_EQ(compute_unit_->read_vgpr(base_ + 12, 0), push && !gfx12 ? 0x104u : 0u);
    for (unsigned slot = 0; slot < 4; ++slot) {
      EXPECT_EQ(wave_->lds().read32(wave_->lds_base() + neighbor + slot * 128), 0xdeadbeefu);
    }
  }
}

TEST_P(AtomicPolicyExecutionTest, Rdna4StackPairsParentTransitionsAndPrimitiveRanges) {
  if (GetParam() != rocjitsu::IsaFamily::Rdna4) {
    GTEST_SKIP() << "RDNA4 stack variants";
  }
  struct Case {
    uint32_t pop, size, flags, last, first, seventh, eighth, ptr, result0, result1;
    uint32_t second = 0x1104;
  };
  constexpr Case cases[] = {
      {2, 16, 0, 0xffffffff, 0x1004, 0x1604, 0x1704, 0x18c6, 0x1004, 0x1104},
      {2, 16, 0, 0xffffffff, 0x1005, 0x1604, 0x1704, 0x1ce7, 0x1005, 0xffffffff, 0x1103},
      {2, 16, 1, 0xffffffff, 0x1000, 0x1604, 0x1704, 0x1ce7, 0x1000, 0xffffffff, 0x1101},
      {2, 16, 0, 0xffffffff, 0x1000, 0x1604, 0x1704, 0x18c6, 0x1000, 0x1101, 0x1101},
      {2, 16, 0, 0xffffffff, 0x1006, 0x1604, 0x1704, 0x20001c07, 0x1006, 0xffffffff},
      {2, 16, 1, 0xffffffff, 0x1001, 0x1604, 0x1704, 0x1ce7, 0x1001, 0x1000},
      {1, 16, 2, 0xfffffff8, 0x1004, 0x1604, 0x4001, 0, 0x4002, 0xdeadbeef},
      {1, 16, 2, 0xfffffff9, 0x1004, 0x1604, 0x4001, 0, 0x4010, 0xdeadbeef},
      {1, 16, 2, 0xfffffffa, 0x1004, 0x1604, 0x4001, 0, 0xfffffffe, 0xdeadbeef},
      {1, 16, 0, 0xffffffff, 0x1004, 0xfffffffb, 0x1704, 0x1084, 0x1004, 0xdeadbeef},
      {1, 16, 0, 0xffffffff, 0x1004, 0xfffffffd, 0x1704, 0x842, 0x1404, 0xdeadbeef},
      {1, 0, 0, 0xffffffff, 0x1004, 0x1604, 0x1704, 0x40002000, 0xffffffff, 0xdeadbeef},
  };
  // Use a nonzero allocation to catch accidental sharing between workgroups.
  wave_->set_lds_base(4096);
  const uint32_t high = wave_->wf_size() - 1;
  wave_->set_exec(1 | (uint64_t{1} << high));
  const uint32_t last_vgpr = wave_->vgpr_alloc().count - 1;
  ASSERT_LE(last_vgpr, 255u);
  for (uint32_t addr : {16u, last_vgpr}) {
    for (const auto &c : cases) {
      SCOPED_TRACE(testing::Message() << "addr=" << addr << " pop=" << c.pop << " flags=" << c.flags
                                      << " last=" << std::hex << c.last);
      for (uint32_t lane : {0u, 1u, high}) {
        compute_unit_->write_vgpr(base_, lane, c.last);
        compute_unit_->write_vgpr(base_ + addr, lane, lane << 15);
        compute_unit_->write_vgpr(base_ + 12, lane, 0xdeadbeef);
        compute_unit_->write_vgpr(base_ + 13, lane, 0xdeadbeef);
        if (addr != last_vgpr) {
          compute_unit_->write_vgpr(base_ + addr + 1, lane, 0xfacefeed);
        }
        for (uint32_t i = 0; i < 8; ++i) {
          compute_unit_->write_vgpr(base_ + 4 + i, lane,
                                    i == 0   ? c.first
                                    : i == 1 ? c.second
                                    : i == 6 ? c.seventh
                                    : i == 7 ? c.eighth
                                             : 0x1004 + i * 0x100);
        }
      }
      wave_->lds().write32(0, 0xfacefeed);
      const auto words = rdna4::build_vds(c.pop == 2 ? rdna4::kDsBvhStackPush8Pop2RtnB64Vds
                                                     : rdna4::kDsBvhStackPush8Pop1RtnB32Vds,
                                          {.offset0 = static_cast<uint8_t>(c.size),
                                           .offset1 = static_cast<uint8_t>(c.flags),
                                           .addr = static_cast<uint8_t>(addr),
                                           .data0 = 0,
                                           .data1 = 4,
                                           .vdst = 12});
      std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(compute_unit_->execute_instruction(inst.get(), *wave_).succeeded());
      amdgpu::LocalMemPipeline pipeline;
      pipeline.issue(inst.release(), *wave_);
      for (uint32_t lane : {0u, 1u, high}) {
        SCOPED_TRACE(testing::Message() << "lane=" << lane);
        const bool active = lane != 1;
        EXPECT_EQ(compute_unit_->read_vgpr(base_ + addr, lane),
                  (lane << 15) | (active ? c.ptr : 0));
        EXPECT_EQ(compute_unit_->read_vgpr(base_ + 12, lane), active ? c.result0 : 0xdeadbeef);
        EXPECT_EQ(compute_unit_->read_vgpr(base_ + 13, lane), active ? c.result1 : 0xdeadbeef);
        if (addr != last_vgpr) {
          EXPECT_EQ(compute_unit_->read_vgpr(base_ + addr + 1, lane), 0xfacefeed);
        }
      }
      EXPECT_EQ(wave_->lds().read32(0), 0xfacefeed);
    }
  }
}

// LDS F32/F64 expectations are captured on gfx1010/gfx1030/gfx1100. CDNA1-4 and RDNA3.5
// inherit them without equivalent captures (CDNA5/RDNA4 skip this test). RDNA3/3.5 ISA 13.2
// and CDNA2 ISA 9.5.2 / CDNA3/4 ISA 9.2.2 specify flushing the CompareStore result; the
// measured paths instead flush comparison inputs and preserve the stored/retained bits.
TEST_P(AtomicPolicyExecutionTest, DsFloatCompareStoreEqualityAndDenormals) {
  if (modern_policy()) {
    GTEST_SKIP() << "This ISA exposes integer compare-store only";
  }
  for (uint16_t opcode : {17, 49, 81, 113}) {
    const uint32_t width = opcode >= 81 ? 8 : 4;
    const uint64_t one = width == 8 ? 0x3ff0000000000000ULL : 0x3f800000;
    const uint64_t negative_zero = width == 8 ? 0x8000000000000000ULL : 0x80000000;
    const uint64_t nan = width == 8 ? 0x7ff8000000000002ULL : 0x7fc00002;
    EXPECT_EQ(execute_ds(opcode, one, 0, one, 0xf0, width), 0u);
    EXPECT_EQ(execute_ds(opcode, 0, one, negative_zero, 0xf0, width), one);
    EXPECT_EQ(execute_ds(opcode, nan, one, nan, 0xf0, width), nan);
    EXPECT_EQ(execute_ds(opcode, 1, one, 0, 0, width), one);
    EXPECT_EQ(execute_ds(opcode, 1, one, 0, 0xf0, width), 1u);
    // Flushing applies only to the comparison: RDNA1, RDNA2 and RDNA3 hardware
    // stores a matching denormal source unchanged and leaves memory untouched
    // on a mismatch.
    EXPECT_EQ(execute_ds(opcode, one, 1, one, 0, width), 1u);
    EXPECT_EQ(execute_ds(opcode, 1, one, one, 0, width), 1u);
    EXPECT_EQ(execute_ds(opcode, negative_zero | 1, one, one, 0, width), negative_zero | 1);
    EXPECT_EQ(execute_ds(opcode, 1, one, one, 0x50, width), 1u);
  }
}

TEST_P(AtomicPolicyExecutionTest, MemoryAddDenormalsAndRounding) {
  if (GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2) {
    GTEST_SKIP() << "No F32 atomic add on this ISA";
  }
  for (bool buffer : {false, true}) {
    for (uint32_t mode : {0u, 0xffu}) {
      // Physical RDNA3 L2 chooses memory's NaN; RDNA3.5, RDNA4 and measured CDNA choose DATA.
      const bool source_nan = GetParam() == rocjitsu::IsaFamily::Rdna3_5 ||
                              GetParam() == rocjitsu::IsaFamily::Rdna4 || measured_cdna();
      for (uint32_t old_nan : {0x7f800002u, 0x7fc00002u}) {
        for (uint32_t source_nan_bits : {0xff800004u, 0xffc00004u}) {
          EXPECT_EQ(execute_memory(buffer, old_nan, source_nan_bits, mode),
                    (source_nan ? source_nan_bits : old_nan) | 0x400000u);
        }
      }
      EXPECT_EQ(execute_memory(buffer, 1, 1, mode), modern_policy() || measured_cdna() ? 2u : 0u);
      EXPECT_EQ(execute_memory(buffer, 0x00800001, 0x80800000, mode), 1u);
      EXPECT_EQ(execute_memory(buffer, 0x3f800000, 0x33800000, mode), 0x3f800000u);
    }
  }
}

// MI300A (gfx942) and MI350X (gfx950) probe lanes, identical on both chips: L2 float atomics
// never flush and the data operand's NaN wins. Each row holds at all 21 captured MODEs and in
// the BUFFER and GLOBAL, returning and non-returning captures.
TEST_P(AtomicPolicyExecutionTest, MemoryFloatAtomicsMatchMi300aAndMi350x) {
  if (!measured_cdna()) {
    GTEST_SKIP() << "Captured on MI300A and MI350X";
  }
  struct Row {
    uint16_t opcode; ///< Shared by MUBUF and FLAT.
    uint32_t width;
    uint64_t memory, data, expected;
  };
  constexpr std::array<Row, 13> kRows = {{
      {cdna4::kFlatAtomicAddF32Flat, 4, 0x00800000, 0x807fffff, 0x00000001}, // lane 160
      {cdna4::kFlatAtomicAddF32Flat, 4, 0x00000001, 0x00000001, 0x00000002}, // lane 106
      {cdna4::kFlatAtomicAddF32Flat, 4, 0x7f800001, 0x7fc00000, 0x7fc00000}, // lane 584
      {cdna4::kFlatAtomicAddF32Flat, 4, 0x7fc00000, 0x7f800001, 0x7fc00001}, // lane 635
      {cdna4::kFlatAtomicAddF64Flat, 8, 0x7ff0000000000001, 0x7ff8000000000000,
       0x7ff8000000000000},                       // lane 507
      {cdna4::kFlatAtomicAddF64Flat, 8, 1, 1, 2}, // lane 92
      {cdna4::kFlatAtomicMaxF64Flat, 8, 0xfff8000000000000, 0x7ff8000000000000,
       0x7ff8000000000000},                       // lane 517
      {cdna4::kFlatAtomicMaxF64Flat, 8, 1, 0, 1}, // lane 2
      {cdna4::kFlatAtomicMaxF64Flat, 8, 0x7ff4000012345678, 0x7ff0000000000001,
       0x7ff8000000000001}, // lane 564
      {cdna4::kFlatAtomicMinF64Flat, 8, 0x7ff0000000000001, 0x7ff8000000000000,
       0x7ff8000000000001},                                                         // lane 507
      {cdna4::kFlatAtomicMinF64Flat, 8, 1, 0x8000000000000000, 0x8000000000000000}, // lane 47
      {cdna4::kFlatAtomicPkAddF16Flat, 4, 0x7c013800, 0x7e00bc00, 0x7e00b800},      // lane 265
      {cdna4::kFlatAtomicPkAddBf16Flat, 4, 0x7f813f00, 0x7fc0bf80, 0x7fc0bf00},     // lane 211
  }};
  for (const Row &row : kRows) {
    for (bool buffer : {false, true}) {
      // CDNA3 has GLOBAL_ATOMIC_PK_ADD_BF16 only.
      if (buffer && row.opcode == cdna4::kFlatAtomicPkAddBf16Flat &&
          GetParam() == rocjitsu::IsaFamily::Cdna3) {
        continue;
      }
      for (uint32_t mode : {0x300u, 0x3f0u}) {
        SCOPED_TRACE(testing::Message()
                     << std::hex << "opcode=" << row.opcode << " buffer=" << buffer
                     << " mode=" << mode << " memory=" << row.memory << " data=" << row.data);
        EXPECT_EQ(execute_cdna_memory(row.opcode, buffer, row.memory, row.data, mode, row.width),
                  row.expected);
      }
    }
  }
}

// gfx1010 and gfx1030 use the width-specific input denormal
// control and prefer signaling DATA over signaling memory on both paths.
TEST_P(AtomicPolicyExecutionTest, Gfx10MemoryMinMaxUseOperandWidthAndDataNanPriority) {
  if (!gfx10()) {
    GTEST_SKIP() << "GFX10 memory encodings";
  }
  for (bool buffer : {false, true}) {
    for (bool wide : {false, true}) {
      for (bool minimum : {false, true}) {
        SCOPED_TRACE(testing::Message() << buffer << wide << minimum);
        // Opcode numbers and register fields are shared across GFX10.
        const uint16_t opcode =
            wide ? (minimum ? rdna2::kFlatAtomicFminX2Flat : rdna2::kFlatAtomicFmaxX2Flat)
                 : (minimum ? rdna2::kFlatAtomicFminFlat : rdna2::kFlatAtomicFmaxFlat);
        auto words =
            buffer ? rdna2::build_mubuf(
                         opcode, {.glc = 1, .vaddr = 4, .vdata = 0, .srsrc = 1, .soffset = 128})
                   : rdna2::build_flat(
                         opcode, {.seg = 2, .glc = 1, .addr = 4, .data = 0, .saddr = 4, .vdst = 6});
        auto run = [&](uint64_t memory, uint64_t data, uint32_t mode) {
          return execute_memory_words({words[0], words[1], 0}, buffer, memory, data, mode,
                                      wide ? 8 : 4);
        };
        const uint64_t sign = minimum ? (1ULL << (wide ? 63 : 31)) : 0;
        EXPECT_EQ(run(sign | 1, 0, wide ? 0x40 : 0x10), sign | 1);
        EXPECT_EQ(run(sign | 1, 0, wide ? 0x10 : 0x40), sign);
        const uint64_t nan = wide ? 0x7ff0000000000000ULL : 0x7f800000u;
        const uint64_t quiet = wide ? 0x8000000000000ULL : 0x400000u;
        EXPECT_EQ(run(nan | 2, nan | 1, 0), nan | quiet | 1);
        EXPECT_EQ(run(nan | 2, nan | quiet | 1, 0), nan | quiet | 2);
      }
    }
  }
}

TEST_P(AtomicPolicyExecutionTest, BufferFloatCompareSwapDefinesOnlyReturnedElement) {
  if (GetParam() != rocjitsu::IsaFamily::Rdna1 && GetParam() != rocjitsu::IsaFamily::Rdna2 &&
      GetParam() != rocjitsu::IsaFamily::Rdna3 && GetParam() != rocjitsu::IsaFamily::Rdna3_5) {
    GTEST_SKIP() << "No floating buffer compare-swap on this ISA";
  }
  for (uint32_t width : {1u, 2u}) {
    if (width == 2 && GetParam() != rocjitsu::IsaFamily::Rdna1 &&
        GetParam() != rocjitsu::IsaFamily::Rdna2) {
      continue;
    }
    std::array<uint32_t, 3> words = memory_words(/*buffer=*/true, /*compare=*/true);
    if (width == 2) {
      const std::array<uint32_t, 2> wide_words =
          GetParam() == rocjitsu::IsaFamily::Rdna1
              ? rdna1::build_mubuf(rdna1::kBufferAtomicFcmpswapX2Mubuf, {.glc = 1})
              : rdna2::build_mubuf(rdna2::kBufferAtomicFcmpswapX2Mubuf, {.glc = 1});
      std::ranges::copy(wide_words, words.begin());
    }
    std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
    ASSERT_NE(instruction, nullptr);
    ASSERT_EQ(instruction->num_dst_operands(), 2);
    EXPECT_EQ(instruction->dst_operand(1)->size_bits(), width * 32);
    const InstDefUse def_use(*instruction, 64);
    EXPECT_TRUE(
        def_use.uses.contains(RegisterRef{RegClass::VGPR, 0, static_cast<uint8_t>(width * 2)}));
    EXPECT_TRUE(def_use.defs.contains(RegisterRef{RegClass::VGPR, 0, static_cast<uint8_t>(width)}));
    // The comparison half remains live through the atomic return.
    EXPECT_FALSE(
        def_use.defs.contains(RegisterRef{RegClass::VGPR, static_cast<uint16_t>(width), 1}));
  }
}

// Captured on GFX10 BUFFER and GLOBAL, and gfx1100 GLOBAL. RDNA3 BUFFER
// and RDNA3.5 inherit the same comparison policy.
TEST_P(AtomicPolicyExecutionTest, MemoryFloatCompareStore) {
  if (GetParam() != rocjitsu::IsaFamily::Rdna1 && GetParam() != rocjitsu::IsaFamily::Rdna2 &&
      GetParam() != rocjitsu::IsaFamily::Rdna3 && GetParam() != rocjitsu::IsaFamily::Rdna3_5) {
    GTEST_SKIP() << "This witness covers RDNA1 through RDNA3.5 memory compare-swap";
  }
  for (bool buffer : {false, true}) {
    EXPECT_EQ(execute_memory(buffer, 0, 0x3f800000, 0xf0, true, 0x80000000), 0x3f800000u);
    EXPECT_EQ(execute_memory(buffer, 0x7fc00002, 0x3f800000, 0xf0, true, 0x7fc00002), 0x7fc00002u);
    EXPECT_EQ(execute_memory(buffer, 1, 0x3f800000, 0, true, 0), 0x3f800000u);
    // Flushing applies only to the comparison: a matching denormal replacement is
    // stored unchanged and a mismatch leaves denormal memory untouched.
    EXPECT_EQ(execute_memory(buffer, 0x3f800000, 1, 0, true, 0x3f800000), 1u);
    EXPECT_EQ(execute_memory(buffer, 1, 0x3f800000, 0, true, 0x40400000), 1u);
    EXPECT_EQ(execute_memory(buffer, 0x80000001, 0x3f800000, 0, true, 0x3f800000), 0x80000001u);
  }
}

TEST_P(AtomicPolicyExecutionTest, DsF64AddPreservesDenormalsAndRoundsToNearest) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna2 && GetParam() != rocjitsu::IsaFamily::Cdna3 &&
      GetParam() != rocjitsu::IsaFamily::Cdna4 && GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP() << "No F64 LDS add on this ISA";
  }
  const uint16_t add_opcode = modern_policy() ? cdna5::kDsAddF64Vds : cdna4::kDsAddF64Ds;
  for (uint16_t opcode : {add_opcode, static_cast<uint16_t>(add_opcode + 32)}) {
    EXPECT_EQ(execute_ds(opcode, 1, 1, 0, 0, 8), 2u);
    EXPECT_EQ(execute_ds(opcode, 0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0, 0, 8),
              0xfff8000000000000ULL);
    EXPECT_EQ(execute_ds(opcode, 0xfff0000000000000ULL, 0x7ff0000000000000ULL, 0, 0, 8),
              0xfff8000000000000ULL);
    EXPECT_EQ(execute_ds(opcode, 0x3ff0000000000000ULL, 0x3ca0000000000000ULL, 0, 0, 8),
              0x3ff0000000000000ULL);
  }
}

INSTANTIATE_TEST_SUITE_P(AllAmdgpu, AtomicPolicyExecutionTest,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                                         rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
                                         rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
                                         rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4));

class Gfx12AtomicTemporalHintTest : public testing::TestWithParam<rocjitsu::IsaFamily> {};

TEST_P(Gfx12AtomicTemporalHintTest, ReturnBitIsIndependentOfTemporalAndCascadeHints) {
  amdgpu::GpuMemory memory("atomic_th_memory");
  amdgpu::L2Cache l2("atomic_th_l2");
  l2.set_backing_memory(&memory);
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = GetParam();
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  auto compute_unit = amdgpu::ComputeUnitCore::create("atomic_th_cu", config, &memory, &l2);
  ASSERT_NE(compute_unit, nullptr);
  auto *wave = compute_unit->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(1);
  auto decoder = Decoder::create(GetParam());
  ASSERT_NE(decoder, nullptr);
  const uint32_t sgpr_base = wave->sgpr_alloc().base;
  const uint32_t vgpr_base = wave->vgpr_alloc().base;
  constexpr uint64_t kAddress = 0x1000;
  constexpr uint32_t kSentinel = 0xDEADBEEF;
  constexpr uint8_t kDeviceScope = 2;
  constexpr uint8_t kSystemScope = 3;
  amdgpu::GlobalMemPipeline pipeline(&compute_unit->l1_vector(), &l2);
  enum class Form { Buffer, Global, Flat };
  for (const auto memory_form : {Form::Buffer, Form::Global, Form::Flat}) {
    for (const bool is_64bit : {false, true}) {
      for (const uint8_t memory_scope : {kDeviceScope, kSystemScope}) {
        for (const uint8_t th : {0, 1, 2, 3, 4, 5, 6, 7}) {
          // SYS coverage uses the physically qualified returning forms.
          if (memory_scope == kSystemScope && th != amdgpu::GFX12_TH_ATOMIC_RETURN &&
              th != (amdgpu::GFX12_TH_ATOMIC_RETURN | amdgpu::GFX12_TH_ATOMIC_CASCADE)) {
            continue;
          }
          SCOPED_TRACE(testing::Message()
                       << "arch=" << GetParam() << " memory_form=" << static_cast<int>(memory_form)
                       << " is_64bit=" << is_64bit << " scope=" << unsigned(memory_scope)
                       << " th=" << unsigned(th));
          const bool returns_value = (th & amdgpu::GFX12_TH_ATOMIC_RETURN) != 0;
          const auto expected_counter =
              returns_value ? amdgpu::WaitCounterType::LOADCNT : amdgpu::WaitCounterType::STORECNT;
          const uint64_t old_value = is_64bit ? 0x1234'5678'0000'0007ULL : 7;
          memory.write64(kAddress, old_value);
          l2.invalidate_all();
          compute_unit->write_sgpr(sgpr_base + 4, kAddress);
          compute_unit->write_sgpr(sgpr_base + 5, memory_form == Form::Buffer &&
                                                          GetParam() == rocjitsu::IsaFamily::Cdna5
                                                      ? 64u << 25
                                                      : 0);
          compute_unit->write_sgpr(
              sgpr_base + 6,
              memory_form == Form::Buffer && GetParam() == rocjitsu::IsaFamily::Rdna4 ? 64 : 0);
          compute_unit->write_sgpr(sgpr_base + 7,
                                   GetParam() == rocjitsu::IsaFamily::Rdna4 ? 0x30020000 : 0);
          compute_unit->write_sgpr(sgpr_base + 12, 0);
          compute_unit->write_vgpr(vgpr_base + 2, 0, memory_form == Form::Flat ? kAddress : 0);
          compute_unit->write_vgpr(vgpr_base + 3, 0, 0);
          compute_unit->write_vgpr(vgpr_base, 0, kSentinel);
          compute_unit->write_vgpr(vgpr_base + 1, 0, kSentinel);
          compute_unit->write_vgpr(vgpr_base + 8, 0, 5);
          compute_unit->write_vgpr(vgpr_base + 9, 0, 0);
          for (uint32_t reg : {0u, 1u, 8u, 9u}) {
            compute_unit->write_vgpr(vgpr_base + reg, 1, kSentinel);
          }

          // These ADD encodings and operand layouts are shared by both GFX12 targets.
          std::array<uint32_t, 3> encoded_instruction;
          if (memory_form == Form::Buffer) {
            encoded_instruction = cdna5::build_vbuffer(is_64bit ? cdna5::kBufferAtomicAddU64Vbuffer
                                                                : cdna5::kBufferAtomicAddU32Vbuffer,
                                                       {.soffset = 12,
                                                        .vdata = 8,
                                                        .rsrc = 4,
                                                        .scope = memory_scope,
                                                        .th = th,
                                                        .offen = 1,
                                                        .vaddr = 2});
          } else if (memory_form == Form::Global) {
            encoded_instruction = cdna5::build_vglobal(
                is_64bit ? cdna5::kGlobalAtomicAddU64Vglobal : cdna5::kGlobalAtomicAddU32Vglobal,
                {.saddr = 4, .vdst = 0, .scope = memory_scope, .th = th, .vsrc = 8, .vaddr = 2});
          } else {
            encoded_instruction = cdna5::build_vflat(is_64bit ? cdna5::kFlatAtomicAddU64Vflat
                                                              : cdna5::kFlatAtomicAddU32Vflat,
                                                     {.saddr = amdgpu::kModernNullSelector,
                                                      .vdst = 0,
                                                      .scope = memory_scope,
                                                      .th = th,
                                                      .vsrc = 8,
                                                      .vaddr = 2});
          }
          std::unique_ptr<Instruction> instruction(
              decode_valid(*decoder, encoded_instruction.data()));
          ASSERT_NE(instruction, nullptr);
          const uint32_t result_vgpr = memory_form == Form::Buffer ? 8 : 0;
          bool has_vgpr_result = false;
          for (int i = 0; i < instruction->num_dst_operands(); ++i) {
            has_vgpr_result |= instruction->dst_operand(i)->is_vgpr();
          }
          EXPECT_EQ(has_vgpr_result, returns_value);
          ASSERT_NE(instruction->amdgpu_memory_issue_info(), nullptr);
          const auto counter_obligations =
              instruction->amdgpu_memory_issue_info()->counter_obligations();
          EXPECT_TRUE(std::ranges::any_of(counter_obligations, [&](const auto &obligation) {
            return obligation.wait_counter_type() == expected_counter;
          }));
          ASSERT_TRUE(compute_unit->execute_instruction(instruction.get(), *wave).succeeded());
          const auto *memory_state = instruction->data_as<amdgpu::VectorMemState>();
          ASSERT_NE(memory_state, nullptr);
          EXPECT_EQ(memory_state->is_load, returns_value);
          EXPECT_EQ(memory_state->wait_counter_type, expected_counter);
          ASSERT_EQ(pipeline.issue(instruction.release(), *wave),
                    amdgpu::VmAccessOutcome::Complete);
          EXPECT_EQ(is_64bit ? memory.read64(kAddress) : memory.read32(kAddress), old_value + 5);
          EXPECT_EQ(compute_unit->read_vgpr(vgpr_base + result_vgpr, 0),
                    returns_value                 ? static_cast<uint32_t>(old_value)
                    : memory_form == Form::Buffer ? 5u
                                                  : kSentinel);
          if (is_64bit) {
            EXPECT_EQ(compute_unit->read_vgpr(vgpr_base + result_vgpr + 1, 0),
                      returns_value                 ? static_cast<uint32_t>(old_value >> 32)
                      : memory_form == Form::Buffer ? 0u
                                                    : kSentinel);
          }
          for (uint32_t reg : {0u, 1u, 8u, 9u}) {
            EXPECT_EQ(compute_unit->read_vgpr(vgpr_base + reg, 1), kSentinel);
          }
        }
      }
    }
  }
  wave->halt();
}

INSTANTIATE_TEST_SUITE_P(Gfx12Targets, Gfx12AtomicTemporalHintTest,
                         testing::Values(rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5));

// MI300X (gfx942) and MI350X (gfx950) Wave-8 qualification: FLAT_ATOMIC_PK_ADD_{F16,BF16}
// preserves subnormals on lanes routed to L2/global memory while honoring
// MODE.FP16_64_DENORM on lanes routed through the LDS aperture; GFX12 (RDNA4/CDNA5)
// preserves subnormals on both routes. Rounding is fixed RNE, VALU FP16_OVFL is ignored,
// returning forms yield the pre-update words, and CU TRAPSTS is never modified.
TEST(AtomicSemanticsAndDecode, FlatPackedFpAtomicsRouteDenormPolicyPerLaneAndIgnoreOvflAndTrapsts) {
  constexpr uint64_t kSharedBase = uint64_t{1} << 48;
  constexpr uint64_t kGlobalAddr = 0x4000;
  constexpr uint32_t kLdsOffset = 0x40;

  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
    InstructionPolicyMachine machine(arch);
    ASSERT_NE(machine.cu, nullptr);
    ASSERT_NE(machine.wave, nullptr);
    machine.cu->set_apertures(kSharedBase, kSharedBase + UINT32_MAX, 0, 0);
    const uint32_t lds_base = machine.cu->allocate_lds(1024);
    machine.wave->set_lds_base(lds_base);
    machine.wave->set_lds_size(1024);
    machine.wave->set_exec(0x3); // Lane 0 -> global memory, lane 1 -> LDS aperture.

    for (bool bf16 : {false, true}) {
      // Subnormal pairs: high half tests subnormal + subnormal -> subnormal (0x0001 + 0x0001),
      // low half tests max_subnormal + min_subnormal -> min_normal (0x03ff/0x007f + 0x0001).
      const uint32_t sub_old = bf16 ? 0x0001007fu : 0x000103ffu;
      const uint32_t sub_src = 0x00010001u;
      const uint32_t sub_preserved = bf16 ? 0x00020080u : 0x00020400u;

      // Overflow + sNaN pair: low half overflows to +Inf even when MODE.FP16_OVFL=1;
      // high half carries an sNaN to confirm CU TRAPSTS stays untouched.
      const uint32_t ovfl_old = bf16 ? 0x7f817f7fu : 0x7c017bffu;
      const uint32_t ovfl_src = bf16 ? 0x3f807f7fu : 0x3c007bffu;
      const uint32_t ovfl_expected = bf16 ? 0x7fc17f80u : 0x7e017c00u;

      for (bool test_ovfl : {false, true}) {
        for (uint32_t mode :
             {0x00u, 0x20u, 0x40u, 0x80u, 0xf0u, amdgpu::Wavefront::FP16_OVFL_BIT | 0xf0u}) {
          SCOPED_TRACE(testing::Message() << "arch=" << arch << " bf16=" << bf16 << " ovfl="
                                          << test_ovfl << " mode=0x" << std::hex << mode);
          const uint32_t old_val = test_ovfl ? ovfl_old : sub_old;
          const uint32_t src_val = test_ovfl ? ovfl_src : sub_src;

          machine.memory.write32(kGlobalAddr, old_val);
          machine.cache.invalidate_all();
          machine.wave->lds().write32(lds_base + kLdsOffset, old_val);

          // Lane 0 addresses global memory; lane 1 addresses the LDS aperture.
          machine.cu->write_vgpr(machine.base + 2, 0, static_cast<uint32_t>(kGlobalAddr));
          machine.cu->write_vgpr(machine.base + 3, 0, static_cast<uint32_t>(kGlobalAddr >> 32));
          machine.cu->write_vgpr(machine.base + 2, 1,
                                 static_cast<uint32_t>(kSharedBase + kLdsOffset));
          machine.cu->write_vgpr(machine.base + 3, 1,
                                 static_cast<uint32_t>((kSharedBase + kLdsOffset) >> 32));
          for (uint32_t lane : {0u, 1u}) {
            machine.cu->write_vgpr(machine.base + 8, lane, src_val);
            machine.cu->write_vgpr(machine.base + 6, lane, 0xdeadbeefu);
          }

          std::array<uint32_t, 3> words{};
          if (arch == rocjitsu::IsaFamily::Cdna3) {
            const auto enc = cdna3::build_flat(
                bf16 ? cdna3::kFlatAtomicPkAddBf16Flat : cdna3::kFlatAtomicPkAddF16Flat,
                {.seg = 0, .sc0 = 1, .addr = 2, .data = 8, .saddr = 127, .vdst = 6});
            std::ranges::copy(enc, words.begin());
          } else if (arch == rocjitsu::IsaFamily::Cdna4) {
            const auto enc = cdna4::build_flat(
                bf16 ? cdna4::kFlatAtomicPkAddBf16Flat : cdna4::kFlatAtomicPkAddF16Flat,
                {.seg = 0, .sc0 = 1, .addr = 2, .data = 8, .saddr = 127, .vdst = 6});
            std::ranges::copy(enc, words.begin());
          } else if (arch == rocjitsu::IsaFamily::Rdna4) {
            words = rdna4::build_vflat(bf16 ? rdna4::kFlatAtomicPkAddBf16Vflat
                                            : rdna4::kFlatAtomicPkAddF16Vflat,
                                       {.saddr = amdgpu::kModernNullSelector,
                                        .vdst = 6,
                                        .scope = 2,
                                        .th = amdgpu::GFX12_TH_ATOMIC_RETURN,
                                        .vsrc = 8,
                                        .vaddr = 2});
          } else {
            words = cdna5::build_vflat(bf16 ? cdna5::kFlatAtomicPkAddBf16Vflat
                                            : cdna5::kFlatAtomicPkAddF16Vflat,
                                       {.saddr = amdgpu::kModernNullSelector,
                                        .vdst = 6,
                                        .scope = 2,
                                        .th = amdgpu::GFX12_TH_ATOMIC_RETURN,
                                        .vsrc = 8,
                                        .vaddr = 2});
          }

          machine.wave->set_mode_raw(mode);
          machine.wave->set_trapsts(0x54u);
          std::unique_ptr<Instruction> inst(decode_valid(*machine.decoder, words.data()));
          ASSERT_NE(inst, nullptr);
          ASSERT_TRUE(machine.cu->execute_instruction(inst.get(), *machine.wave).succeeded());
          ASSERT_EQ(test::ComputeUnitTestAccess::route_memory_inst(*machine.cu, std::move(inst),
                                                                   *machine.wave),
                    amdgpu::VmAccessOutcome::Complete);
          machine.cache.flush_all();

          EXPECT_EQ(machine.wave->trapsts(), 0x54u);
          EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 0), old_val);
          EXPECT_EQ(machine.cu->read_vgpr(machine.base + 6, 1), old_val);

          const uint32_t expected_global = test_ovfl ? ovfl_expected : sub_preserved;
          uint32_t expected_lds = expected_global;
          if (!test_ovfl && !gfx12) {
            const uint32_t dm = machine.wave->fp_denorm_mode_f16_f64();
            const uint32_t lo = (dm & 1u) ? (bf16 ? 0x0080u : 0x0400u) : 0x0000u;
            const uint32_t hi = ((dm & 1u) && (dm & 2u)) ? 0x0002u : 0x0000u;
            expected_lds = (hi << 16) | lo;
          }
          EXPECT_EQ(machine.memory.read32(kGlobalAddr), expected_global);
          EXPECT_EQ(machine.wave->lds().read32(lds_base + kLdsOffset), expected_lds);
        }
      }
    }
  }
}

// MI300X (CDNA3) and MI350X (CDNA4) Wave-8 qualification across DS / FLAT-to-LDS F64
// atomics: DS_ADD_F64 and FLAT_ATOMIC_ADD_F64 targeting LDS always preserve subnormals
// regardless of MODE.FP16_64_DENORM, while DS_{MIN,MAX,CMPST}_F64 and
// FLAT_ATOMIC_{MIN,MAX}_F64 targeting LDS honor MODE.FP16_64_DENORM, and TRAPSTS is untouched.
TEST(AtomicSemanticsAndDecode, Cdna3AndCdna4F64LdsAtomicsSplitAddVersusMinMaxDenorms) {
  constexpr uint64_t kSharedBase = uint64_t{1} << 48;
  constexpr uint32_t kLdsOffset = 0x80;

  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    InstructionPolicyMachine machine(arch);
    ASSERT_NE(machine.cu, nullptr);
    ASSERT_NE(machine.wave, nullptr);
    machine.cu->set_apertures(kSharedBase, kSharedBase + UINT32_MAX, 0, 0);
    const uint32_t lds_base = machine.cu->allocate_lds(1024);
    machine.wave->set_lds_base(lds_base);
    machine.wave->set_lds_size(1024);
    machine.wave->set_exec(1);

    auto run_f64_lds = [&](const auto &words2, uint64_t old_bits, uint64_t src_bits,
                           uint32_t mode) {
      machine.wave->lds().write64(lds_base + kLdsOffset, old_bits);
      machine.cu->write_vgpr(machine.base + 0, 0, static_cast<uint32_t>(src_bits));
      machine.cu->write_vgpr(machine.base + 1, 0, static_cast<uint32_t>(src_bits >> 32));
      machine.cu->write_vgpr(machine.base + 2, 0, static_cast<uint32_t>(kSharedBase + kLdsOffset));
      machine.cu->write_vgpr(machine.base + 3, 0,
                             static_cast<uint32_t>((kSharedBase + kLdsOffset) >> 32));
      machine.cu->write_vgpr(machine.base + 4, 0, kLdsOffset);
      machine.cu->write_vgpr(machine.base + 6, 0, 0xdeadbeefu);
      machine.cu->write_vgpr(machine.base + 7, 0, 0xdeadbeefu);
      machine.wave->set_mode_raw(mode);
      machine.wave->set_trapsts(0x55u);
      std::array<uint32_t, 4> padded{words2[0], words2[1], 0, 0};
      std::unique_ptr<Instruction> inst(decode_valid(*machine.decoder, padded.data()));
      EXPECT_NE(inst, nullptr);
      EXPECT_TRUE(machine.cu->execute_instruction(inst.get(), *machine.wave).succeeded());
      EXPECT_EQ(test::ComputeUnitTestAccess::route_memory_inst(*machine.cu, std::move(inst),
                                                               *machine.wave),
                amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(machine.wave->trapsts(), 0x55u);
      const uint64_t rtn =
          (static_cast<uint64_t>(machine.cu->read_vgpr(machine.base + 7, 0)) << 32) |
          machine.cu->read_vgpr(machine.base + 6, 0);
      EXPECT_EQ(rtn, old_bits);
      return machine.wave->lds().read64(lds_base + kLdsOffset);
    };

    const bool is_cdna4 = arch == rocjitsu::IsaFamily::Cdna4;
    const auto ds_add =
        is_cdna4 ? cdna4::build_ds(cdna4::kDsAddRtnF64Ds, {.addr = 4, .data0 = 0, .vdst = 6})
                 : cdna3::build_ds(cdna3::kDsAddRtnF64Ds, {.addr = 4, .data0 = 0, .vdst = 6});
    const auto flat_add =
        is_cdna4
            ? cdna4::build_flat(cdna4::kFlatAtomicAddF64Flat,
                                {.seg = 0, .sc0 = 1, .addr = 2, .data = 0, .saddr = 127, .vdst = 6})
            : cdna3::build_flat(
                  cdna3::kFlatAtomicAddF64Flat,
                  {.seg = 0, .sc0 = 1, .addr = 2, .data = 0, .saddr = 127, .vdst = 6});
    const auto ds_max =
        is_cdna4 ? cdna4::build_ds(cdna4::kDsMaxRtnF64Ds, {.addr = 4, .data0 = 0, .vdst = 6})
                 : cdna3::build_ds(cdna3::kDsMaxRtnF64Ds, {.addr = 4, .data0 = 0, .vdst = 6});
    const auto flat_max =
        is_cdna4
            ? cdna4::build_flat(cdna4::kFlatAtomicMaxF64Flat,
                                {.seg = 0, .sc0 = 1, .addr = 2, .data = 0, .saddr = 127, .vdst = 6})
            : cdna3::build_flat(
                  cdna3::kFlatAtomicMaxF64Flat,
                  {.seg = 0, .sc0 = 1, .addr = 2, .data = 0, .saddr = 127, .vdst = 6});

    // F64 LDS ADD preserves subnormals even when MODE = 0x00 (all denorm bits 0).
    EXPECT_EQ(run_f64_lds(ds_add, 1ULL, 1ULL, 0x00u), 2ULL);
    EXPECT_EQ(run_f64_lds(flat_add, 1ULL, 1ULL, 0x00u), 2ULL);

    // F64 LDS MAX flushes subnormal inputs against -0.0 when MODE = 0x00, returning -0.0
    // (or +0.0/old bits per legacy minmax: max(-0.0, +subnormal) selects +subnormal at 0xf0,
    // whereas at 0x00 +subnormal flushes to +0.0 and max(-0.0, +0.0) selects +0.0/src or old!).
    // Compare +subnormal (1ULL) against 0ULL: at MODE=0xf0 max(0.0, 1ULL) == 1ULL,
    // whereas at MODE=0x00 input 1ULL flushes to 0.0 so max(0.0, 0.0) == 0ULL!
    EXPECT_EQ(run_f64_lds(ds_max, 0ULL, 1ULL, 0xf0u), 1ULL);
    EXPECT_EQ(run_f64_lds(ds_max, 0ULL, 1ULL, 0x00u), 0ULL);
    EXPECT_EQ(run_f64_lds(flat_max, 0ULL, 1ULL, 0xf0u), 1ULL);
    EXPECT_EQ(run_f64_lds(flat_max, 0ULL, 1ULL, 0x00u), 0ULL);
  }
}

} // namespace
