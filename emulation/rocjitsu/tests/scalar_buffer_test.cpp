// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "counting_gpu_memory.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/isa.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/rdna1/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna1/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna2/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna2/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3_5/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3_5/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna4/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna4/isa.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/l1_scalar_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <optional>

namespace {

using namespace rocjitsu;

bool is_gfx9(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
         arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
}

// Identity translation with nothing mapped at or above @p unmapped_base.
class UnmappedAboveTranslator final : public amdgpu::AddressSpaceTranslator {
public:
  explicit UnmappedAboveTranslator(uint64_t unmapped_base) : unmapped_base_(unmapped_base) {}

  [[nodiscard]] amdgpu::VmTranslationResult translate(uint64_t address, std::size_t size,
                                                      amdgpu::VmAccessKind access) const override {
    if (address >= unmapped_base_) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted, .translation = {}};
    }
    return identity_.translate(address, size, access);
  }

private:
  amdgpu::IdentityAddressSpaceTranslator identity_;
  uint64_t unmapped_base_;
};

// One wave executing scalar buffer instructions through the scalar pipeline, on
// physical memory or through a translated address space (identity by default).
class ScalarBufferHarness {
public:
  ~ScalarBufferHarness() {
    if (wf) {
      wf->halt();
    }
  }

  void init(rocjitsu::IsaFamily arch, bool translated,
            std::shared_ptr<amdgpu::AddressSpaceTranslator> translator = nullptr) {
    l2.set_backing_memory(&mem);
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = is_gfx9(arch) ? 102 : 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "scalar_buffer", cfg, &mem, &l2));
    decoder = Decoder::create(arch);
    wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
    ASSERT_NE(wf, nullptr);
    if (translated) {
      if (!translator) {
        translator = std::make_shared<amdgpu::IdentityAddressSpaceTranslator>();
      }
      const auto address_space = vm.register_address_space(
          0, std::move(translator), std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(mem));
      ASSERT_TRUE(address_space);
      cu->set_gpu_vm(&vm);
      wf->set_address_space(address_space);
    }
  }

  void write_sgpr(unsigned reg, uint32_t value) {
    cu->write_sgpr(wf->sgpr_alloc().base + reg, value);
  }
  uint32_t read_sgpr(unsigned reg) { return cu->read_sgpr(wf->sgpr_alloc().base + reg); }

  void execute(const std::array<uint32_t, 2> &words) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    ASSERT_NE(inst->data(), nullptr);
    ASSERT_EQ(pipeline.issue(inst.release(), *wf), amdgpu::VmAccessOutcome::Complete);
  }

  amdgpu::GpuMemory mem{"scalar_buffer_mem"};
  amdgpu::L2Cache l2{"scalar_buffer_l2"};
  amdgpu::L1ScalarCache l1{&l2};
  amdgpu::ScalarMemPipeline pipeline{&l1};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;
  amdgpu::GpuVm vm;
};

class ScalarBufferInstructionTest : public ::testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  bool gfx9() const { return is_gfx9(GetParam()); }
};

INSTANTIATE_TEST_SUITE_P(AllArchitectures, ScalarBufferInstructionTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                           rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna1,
                                           rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                                           rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5));

TEST(ScalarBufferTest, TranslatedNarrowLoadsSuppressMaskedReadsAndZeroDestinations) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    amdgpu::GpuMemory memory("narrow_scalar_memory");
    amdgpu::L2Cache l2("narrow_scalar_l2");
    l2.set_backing_memory(&memory);
    amdgpu::L1ScalarCache l1(&l2);
    amdgpu::ScalarMemPipeline pipeline(&l1);
    amdgpu::GpuVm vm;
    auto physical = std::make_shared<test::CountingGpuMemory>(memory);
    const auto address_space = vm.register_address_space(
        0, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
    ASSERT_TRUE(address_space);
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "narrow_scalar", cfg, &memory, &l2));
    cu->set_gpu_vm(&vm);
    auto *wf = cu->dispatch_wf(0, 0, 106, 16);
    ASSERT_NE(wf, nullptr);
    wf->set_address_space(address_space);
    auto decoder = Decoder::create(arch);
    constexpr uint32_t base = 0x1000;
    memory.write32(base, 0xfedcba98);
    const auto sb = wf->sgpr_alloc().base;
    for (bool faulting : {false, true}) {
      physical->fault_reads = faulting;
      for (bool masked : {true, false}) {
        const uint32_t records = masked ? 0 : 4;
        cu->write_sgpr(sb, base);
        cu->write_sgpr(sb + 1, arch == rocjitsu::IsaFamily::Cdna5 ? records << 25 : 0);
        cu->write_sgpr(sb + 2, arch == rocjitsu::IsaFamily::Cdna5 ? 0 : records);
        cu->write_sgpr(sb + 3, 0);
        for (uint32_t op : {24u, 25u, 26u, 27u}) {
          SCOPED_TRACE(testing::Message() << "arch=" << arch << " op=" << op << " masked=" << masked
                                          << " faulting=" << faulting);
          const std::array<uint32_t, 2> words{0xf4000200u | (op << 13), 0xf8000000u};
          std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
          ASSERT_NE(inst, nullptr);
          cu->write_sgpr(sb + 8, 0xdeadbeef);
          ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
          ASSERT_EQ(inst->data_as<amdgpu::ScalarMemState>()->load_dword_mask, masked ? 0 : 1);
          physical->reads = 0;
          const auto result = pipeline.issue(inst.release(), *wf);
          EXPECT_EQ(physical->reads, masked ? 0 : 1);
          EXPECT_EQ(result, faulting && !masked ? amdgpu::VmAccessOutcome::Faulted
                                                : amdgpu::VmAccessOutcome::Complete);
          const uint32_t expected = op == 24   ? 0xffffff98u
                                    : op == 25 ? 0x98u
                                    : op == 26 ? 0xffffba98u
                                               : 0xba98u;
          EXPECT_EQ(cu->read_sgpr(sb + 8), masked ? 0 : faulting ? 0xdeadbeef : expected);
        }
      }
    }
    wf->halt();
  }
}

TEST_P(ScalarBufferInstructionTest, ScalarBufferLoadsZeroOnlyOutOfRangeDwords) {
  for (bool translated : {false, true}) {
    SCOPED_TRACE(translated);
    const auto arch = GetParam();
    const bool gfx12 = arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
    ScalarBufferHarness harness;
    ASSERT_NO_FATAL_FAILURE(harness.init(arch, translated));
    constexpr uint64_t base = 0x1000;
    for (uint32_t i = 0; i < 32; ++i) {
      harness.mem.write32(base + 4 * i, 100 + i);
    }
    for (uint32_t stride : {0u, 4u}) {
      const uint32_t records = stride ? 3 : 12;
      harness.write_sgpr(0, base);
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        harness.write_sgpr(1, records << 25);
        harness.write_sgpr(2, 0);
        // S_BUFFER ignores VBUFFER stride scaling, swizzle, and OOB_SELECT.
        harness.write_sgpr(3, (stride << 12) | 0x3c000000u);
      } else {
        harness.write_sgpr(1, stride << 16);
        harness.write_sgpr(2, records);
        harness.write_sgpr(3, 0);
      }
      for (uint32_t offset : {0u, 4u, 12u, 16u}) {
        for (uint32_t i = 0; i < 4; ++i) {
          harness.write_sgpr(8 + i, 0xdeadbeef);
        }
        // s_buffer_load_{dwordx4,b128} s[8:11], s[0:3], offset.
        const uint32_t null_offset =
            (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2)
                ? 0xfa000000u
                : 0xf8000000u;
        const std::array<uint32_t, 2> words{gfx9()  ? 0xc02a0200u
                                            : gfx12 ? 0xf4024200u
                                                    : 0xf4280200u,
                                            offset | (gfx9() ? 0u : null_offset)};
        ASSERT_NO_FATAL_FAILURE(harness.execute(words));
        for (uint32_t i = 0; i < 4; ++i) {
          EXPECT_EQ(harness.read_sgpr(8 + i), offset + i * 4 < 12 ? 100 + offset / 4 + i : 0)
              << "offset=" << offset << " stride=" << stride << " dword=" << i;
        }
      }
    }
    // Fully out-of-bounds loads must not touch even an unmapped base address.
    for (uint32_t i = 0; i < 4; ++i) {
      harness.write_sgpr(i, 0);
    }
    const uint32_t null_offset =
        (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) ? 0xfa000000u
                                                                                   : 0xf8000000u;
    const std::array<uint32_t, 2> words{gfx9()  ? 0xc02a0200u
                                        : gfx12 ? 0xf4024200u
                                                : 0xf4280200u,
                                        gfx9() ? 0u : null_offset};
    ASSERT_NO_FATAL_FAILURE(harness.execute(words));
    for (uint32_t i = 0; i < 4; ++i) {
      EXPECT_EQ(harness.read_sgpr(8 + i), 0u);
    }
  }
}

// Every case is a gfx90a hardware result: a DWORD only partly inside the buffer
// reads zero.
TEST_P(ScalarBufferInstructionTest, Gfx9LoadsZeroDwordsThatEndPastTheBuffer) {
  if (!gfx9()) {
    GTEST_SKIP() << "GFX9 scalar buffer bounds";
  }
  struct Case {
    uint16_t opcode;
    uint32_t offset;
    uint32_t stride;
    uint32_t records;
    std::array<uint32_t, 2> expected;
  };
  constexpr std::array cases{
      Case{cdna3::kSBufferLoadDwordSmem, 12, 0, 12, {0, 0}},
      Case{cdna3::kSBufferLoadDwordSmem, 12, 0, 13, {0, 0}},
      Case{cdna3::kSBufferLoadDwordSmem, 12, 0, 15, {0, 0}},
      Case{cdna3::kSBufferLoadDwordSmem, 12, 0, 16, {103, 0}},
      // Stride 5 with 3 records gives a 15-byte bound: the DWORD at offset 4 fits,
      // and the one at offset 12 extends past the end.
      Case{cdna3::kSBufferLoadDwordSmem, 4, 5, 3, {101, 0}},
      Case{cdna3::kSBufferLoadDwordSmem, 12, 5, 3, {0, 0}},
      Case{cdna3::kSBufferLoadDwordx2Smem, 16, 0, 17, {0, 0}},
      Case{cdna3::kSBufferLoadDwordx2Smem, 16, 0, 20, {104, 0}},
      Case{cdna3::kSBufferLoadDwordx2Smem, 16, 0, 23, {104, 0}},
      Case{cdna3::kSBufferLoadDwordx2Smem, 16, 0, 24, {104, 105}},
  };
  for (bool translated : {false, true}) {
    SCOPED_TRACE(translated);
    ScalarBufferHarness harness;
    ASSERT_NO_FATAL_FAILURE(harness.init(GetParam(), translated));
    constexpr uint64_t base = 0x1000;
    for (uint32_t i = 0; i < 8; ++i) {
      harness.mem.write32(base + 4 * i, 100 + i);
    }
    harness.write_sgpr(0, base);
    harness.write_sgpr(3, 0);
    for (const auto &test_case : cases) {
      SCOPED_TRACE(testing::Message()
                   << "op=" << test_case.opcode << " offset=" << test_case.offset
                   << " stride=" << test_case.stride << " records=" << test_case.records);
      harness.write_sgpr(1, test_case.stride << 16);
      harness.write_sgpr(2, test_case.records);
      harness.write_sgpr(8, 0xdeadbeef);
      harness.write_sgpr(9, 0xdeadbeef);
      ASSERT_NO_FATAL_FAILURE(harness.execute(
          cdna3::build_smem(test_case.opcode, {.sdata = 8, .imm = 1, .offset = test_case.offset})));
      const bool two_dwords = test_case.opcode == cdna3::kSBufferLoadDwordx2Smem;
      EXPECT_EQ(harness.read_sgpr(8), test_case.expected[0]);
      EXPECT_EQ(harness.read_sgpr(9), two_dwords ? test_case.expected[1] : 0xdeadbeefu);
    }
  }
}

// A DWORD outside the buffer is not read, so it cannot fault on an unmapped page.
TEST_P(ScalarBufferInstructionTest, Gfx9LoadSkipsOutOfRangeDwordOnUnmappedPage) {
  if (!gfx9()) {
    GTEST_SKIP() << "GFX9 scalar buffer bounds";
  }
  constexpr uint64_t kUnmappedBase = 0x2000;
  ScalarBufferHarness harness;
  ASSERT_NO_FATAL_FAILURE(harness.init(GetParam(), /*translated=*/true,
                                       std::make_shared<UnmappedAboveTranslator>(kUnmappedBase)));
  constexpr uint64_t base = kUnmappedBase - 4;
  harness.mem.write32(base, 100);
  harness.write_sgpr(0, base);
  harness.write_sgpr(1, 0);
  // Seven bytes cover only the DWORD below the unmapped page.
  harness.write_sgpr(2, 7);
  harness.write_sgpr(3, 0);
  harness.write_sgpr(8, 0xdeadbeef);
  harness.write_sgpr(9, 0xdeadbeef);
  ASSERT_NO_FATAL_FAILURE(
      harness.execute(cdna3::build_smem(cdna3::kSBufferLoadDwordx2Smem, {.sdata = 8, .imm = 1})));
  EXPECT_EQ(harness.read_sgpr(8), 100u);
  EXPECT_EQ(harness.read_sgpr(9), 0u);
}

TEST(RdnaAddrCalcTest, ScalarAndVectorBuffersUseCanonicalHighAddresses) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<int>(arch));
    amdgpu::GpuMemory mem("high_buffer_mem");
    amdgpu::L2Cache l2("high_buffer_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 128;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "high_buffer_cu", cfg, &mem, &l2));
    auto *wf = cu->dispatch_wf(0, 0, 128, 16);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    // RADV places buffers in the high half of the 48-bit GPU VA space.
    constexpr uint64_t base = 0xffff800108200000ull;
    const uint32_t s = wf->sgpr_alloc().base;
    cu->write_sgpr(s + 4, static_cast<uint32_t>(base));
    cu->write_sgpr(s + 5, (base >> 32) & 0xffff);
    cu->write_sgpr(s + 6, 1024);
    cu->write_sgpr(s + 7, 0x30016fac);
    cu->write_vgpr(wf->vgpr_alloc().base, 0, 12);
    amdgpu::VectorMemState vector(amdgpu::GLOBAL_MEM);
    std::optional<uint64_t> scalar;
    if (arch == rocjitsu::IsaFamily::Rdna3) {
      rdna3::MubufMachineInst inst{};
      inst.srsrc = 1;
      inst.soffset = 0x80;
      inst.offen = 1;
      rdna3::mubuf_calculate_addresses(inst, *wf, vector);
      rdna3::MtbufMachineInst typed{};
      typed.srsrc = 1;
      typed.soffset = 0x80;
      typed.offen = 1;
      amdgpu::VectorMemState typed_vector(amdgpu::GLOBAL_MEM);
      rdna3::mtbuf_calculate_addresses(typed, *wf, typed_vector);
      EXPECT_EQ(typed_vector.lane_mask, 1);
      EXPECT_EQ(typed_vector.per_lane_addr[0], base + 12);
      rdna3::SmemMachineInst smem{};
      smem.op = 8; // s_buffer_load_b32
      smem.sbase = 2;
      smem.soffset = rdna3::OPR_SMEM_OFFSET_NULL;
      smem.offset = 12;
      scalar = rdna3::smem_calculate_address(smem, *wf);
    } else {
      rdna4::VbufferMachineInst inst{};
      inst.rsrc = 4;
      inst.soffset = rdna4::OPR_SREG_M0_NULL;
      inst.offen = 1;
      rdna4::mubuf_calculate_addresses(inst, *wf, vector);
      rdna4::SmemMachineInst smem{};
      smem.op = 16; // s_buffer_load_b32
      smem.sbase = 2;
      smem.soffset = rdna4::OPR_SMEM_OFFSET_NULL;
      smem.ioffset = 12;
      for (uint32_t opcode : {16u, 17u, 18u, 19u, 20u, 21u, 24u, 25u, 26u, 27u}) {
        smem.op = opcode;
        scalar = rdna4::smem_calculate_address(smem, *wf);
        ASSERT_TRUE(scalar);
        EXPECT_EQ(*scalar, base + 12) << "opcode " << opcode;
      }
    }
    ASSERT_TRUE(scalar);
    EXPECT_EQ(*scalar, base + 12);
    EXPECT_EQ(vector.lane_mask, 1);
    EXPECT_EQ(vector.per_lane_addr[0], base + 12);
  }
}

TEST(RdnaAddrCalcTest, ScalarBufferLoadsMaskEachDwordAndHonorStride) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    amdgpu::GpuMemory mem("scalar_bounds_mem");
    amdgpu::L2Cache l2("scalar_bounds_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "scalar_bounds", cfg, &mem, &l2));
    auto *wf = cu->dispatch_wf(0, 0, 106, 16);
    ASSERT_NE(wf, nullptr);
    const uint32_t sb = wf->sgpr_alloc().base;
    constexpr uint64_t base = 0xffff800000001000ull;
    for (uint32_t stride : {0u, 4u, 5u}) {
      SCOPED_TRACE(testing::Message() << "stride=" << stride);
      cu->write_sgpr(sb, uint32_t(base));
      cu->write_sgpr(sb + 1, (uint32_t(base >> 32) & 0xffff) | (stride << 16));
      // Every descriptor bounds the buffer at 12 bytes: the first two expose it
      // directly, and three 5-byte records expose 15 bytes, which both gfx1100 and
      // gfx1201 round down to whole DWORDs. A 16-byte load at offset 4 must return
      // two dwords from memory and two zero dwords.
      cu->write_sgpr(sb + 2, stride ? 3 : 12);
      for (uint32_t offset : {0u, 4u, 12u, 16u}) {
        amdgpu::ScalarMemState state;
        state.num_dwords = 4;
        std::optional<uint64_t> address;
        if (arch == rocjitsu::IsaFamily::Rdna3) {
          rdna3::SmemMachineInst inst{};
          inst.op = 10;
          inst.offset = offset;
          inst.soffset = rdna3::OPR_SMEM_OFFSET_NULL;
          address = rdna3::smem_calculate_address(inst, *wf, &state);
        } else {
          rdna4::SmemMachineInst inst{};
          inst.op = 18;
          inst.ioffset = offset;
          inst.soffset = rdna4::OPR_SMEM_OFFSET_NULL;
          address = rdna4::smem_calculate_address(inst, *wf, &state);
        }
        ASSERT_TRUE(address);
        EXPECT_EQ(*address, base + offset);
        EXPECT_EQ(state.load_dword_mask, offset == 0 ? 7u : offset == 4 ? 3u : 0u);
      }
    }
    // Non-multiple-of-4 NUM_RECORDS rounds down to whole DWORDs on both RDNA3 and RDNA4.
    cu->write_sgpr(sb + 1, uint32_t(base >> 32) & 0xffff);
    for (uint32_t records : {0u, 1u, 3u, 4u, 5u, 7u, 8u, 11u, 12u}) {
      cu->write_sgpr(sb + 2, records);
      amdgpu::ScalarMemState state;
      state.num_dwords = 4;
      std::optional<uint64_t> address;
      if (arch == rocjitsu::IsaFamily::Rdna3) {
        rdna3::SmemMachineInst inst{};
        inst.op = 10;
        inst.offset = 0;
        inst.soffset = rdna3::OPR_SMEM_OFFSET_NULL;
        address = rdna3::smem_calculate_address(inst, *wf, &state);
      } else {
        rdna4::SmemMachineInst inst{};
        inst.op = 18;
        inst.ioffset = 0;
        inst.soffset = rdna4::OPR_SMEM_OFFSET_NULL;
        address = rdna4::smem_calculate_address(inst, *wf, &state);
      }
      ASSERT_TRUE(address);
      const uint32_t full_dwords = std::min(4u, records / 4u);
      const uint32_t expected_mask = (1u << full_dwords) - 1u;
      EXPECT_EQ(state.load_dword_mask, expected_mask) << "records=" << records;
    }
    if (arch == rocjitsu::IsaFamily::Rdna4) {
      cu->write_sgpr(sb + 1, uint32_t(base >> 32) & 0xffff);
      for (uint32_t records : {2u, 3u, 4u, 5u, 12u}) {
        cu->write_sgpr(sb + 2, records);
        for (uint32_t size : {1u, 2u}) {
          for (uint32_t offset : {0u, 1u, 2u, 3u, 4u, 11u, 12u}) {
            rdna4::SmemMachineInst inst{};
            inst.op = size == 1 ? 24 : 26;
            inst.ioffset = offset;
            inst.soffset = rdna4::OPR_SMEM_OFFSET_NULL;
            amdgpu::ScalarMemState state;
            state.num_dwords = 1;
            state.elem_size = size;
            const auto address = rdna4::smem_calculate_address(inst, *wf, &state);
            ASSERT_TRUE(address);
            EXPECT_EQ(*address, (base + offset) & ~uint64_t(size - 1));
            const uint32_t aligned_offset = offset & ~(size - 1);
            EXPECT_EQ(state.load_dword_mask, aligned_offset < (records & ~3u) ? 1u : 0u)
                << "records=" << records << " size=" << size << " offset=" << offset;
          }
        }
      }
    }
    wf->halt();
  }
}

TEST(Gfx1250AddrCalcTest, ScalarBufferUsesWideDescriptorAndUnscaledStride) {
  amdgpu::GpuMemory mem("wide_scalar_buffer_mem");
  amdgpu::L2Cache l2("wide_scalar_buffer_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "wide_scalar_buffer", cfg, &mem, &l2));
  auto *wf = cu->dispatch_wf(0, 0, 106, 16);
  ASSERT_NE(wf, nullptr);
  const auto sb = wf->sgpr_alloc().base;
  constexpr uint64_t base = 0x123456789abc000ull;
  // Bit 56 of the 57-bit base is set, so loads address its canonical form.
  constexpr uint64_t address = 0xff23456789abc000ull;
  const auto descriptor = [&](uint64_t records, uint32_t stride) {
    cu->write_sgpr(sb, uint32_t(base));
    cu->write_sgpr(sb + 1, uint32_t(base >> 32) | (uint32_t(records & 127) << 25));
    cu->write_sgpr(sb + 2, uint32_t(records >> 7));
    cu->write_sgpr(sb + 3, uint32_t(records >> 39) | (stride << 12) | 0x3c000000u);
  };
  cdna5::SmemMachineInst inst{};
  inst.op = 18;
  inst.soffset = cdna5::OPR_SREG_M0_NULL;
  inst.ioffset = 4;
  amdgpu::ScalarMemState state;
  state.num_dwords = 4;
  state.elem_size = 4;
  descriptor(3, 4);
  EXPECT_EQ(cdna5::smem_calculate_address(inst, *wf, 16, &state), address + 4);
  EXPECT_EQ(state.load_dword_mask, 3u);
  descriptor((uint64_t{1} << 40) | 3, 4);
  EXPECT_EQ(cdna5::smem_calculate_address(inst, *wf, 16, &state), address + 4);
  EXPECT_EQ(state.load_dword_mask, 15u);
  descriptor(3, 4);
  inst.soffset = 4;
  cu->write_sgpr(sb + 4, 5);
  inst.scale_offset = 1; // This bit has no effect on buffer loads.
  inst.ioffset = 7;
  EXPECT_EQ(cdna5::smem_calculate_address(inst, *wf, 16, &state), address + 8);
  EXPECT_EQ(state.load_dword_mask, 1u);
  for (uint32_t size : {1u, 2u}) {
    state.num_dwords = 1;
    state.elem_size = size;
    inst.op = size == 1 ? 25 : 27;
    inst.ioffset = 3;
    inst.soffset = cdna5::OPR_SREG_M0_NULL;
    descriptor(4, 0);
    EXPECT_EQ(cdna5::smem_calculate_address(inst, *wf, size, &state),
              address + (size == 1 ? 3 : 2));
    EXPECT_EQ(state.load_dword_mask, 1u);
    inst.ioffset = 4;
    EXPECT_EQ(cdna5::smem_calculate_address(inst, *wf, size, &state), address + 4);
    EXPECT_EQ(state.load_dword_mask, 0u);
  }
  wf->halt();
}

TEST(Gfx12AddrCalcTest, ScalarLoadsAlignEachComponentAndBufferSize) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    amdgpu::GpuMemory mem("scalar_component_mem");
    amdgpu::L2Cache l2("scalar_component_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "scalar_component", cfg, &mem, &l2));
    auto *wf = cu->dispatch_wf(0, 0, 106, 16);
    ASSERT_NE(wf, nullptr);
    const auto sb = wf->sgpr_alloc().base;
    for (uint32_t size : {1u, 2u, 4u}) {
      for (bool buffer : {false, true}) {
        const auto address = [&](uint32_t base, uint32_t immediate, uint32_t reg, uint32_t records,
                                 amdgpu::ScalarMemState &state) {
          cu->write_sgpr(sb, base);
          cu->write_sgpr(sb + 1, buffer && arch == rocjitsu::IsaFamily::Cdna5 ? records << 25 : 0);
          cu->write_sgpr(sb + 2, arch == rocjitsu::IsaFamily::Cdna5 ? 0 : records);
          cu->write_sgpr(sb + 3, 0);
          cu->write_sgpr(sb + 4, reg);
          const uint32_t opcode = (size == 1 ? 9 : size == 2 ? 11 : 0) + (buffer ? 16 : 0);
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            cdna5::SmemMachineInst inst{};
            inst.op = opcode;
            inst.ioffset = immediate;
            inst.soffset = 4;
            return cdna5::smem_calculate_address(inst, *wf, size, &state);
          }
          rdna4::SmemMachineInst inst{};
          inst.op = opcode;
          inst.ioffset = immediate;
          inst.soffset = 4;
          return rdna4::smem_calculate_address(inst, *wf, &state);
        };
        amdgpu::ScalarMemState state;
        state.num_dwords = 1;
        state.elem_size = size;
        EXPECT_EQ(address(0x1001, 3, 5, 64, state), size == 1   ? 0x1009u
                                                    : size == 2 ? 0x1006u
                                                                : 0x1004u);
        if (buffer) {
          EXPECT_EQ(state.load_dword_mask, 1u);
          EXPECT_EQ(address(0x1000, size, 0, size + 1, state), 0x1000u + size);
          // gfx1201 rounds the bound down to whole dwords, so a 2-byte buffer holds none.
          EXPECT_EQ(state.load_dword_mask,
                    size == 1 && arch == rocjitsu::IsaFamily::Cdna5 ? 1u : 0u);
          EXPECT_EQ(address(0x1000, 0, 0, size - 1, state), 0x1000u);
          EXPECT_EQ(state.load_dword_mask, 0u);
        }
      }
    }
    wf->halt();
  }
}

} // namespace
