// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Wave32 and wave64 carry instructions consume and write mask operands at the guest wave width.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"
#include "rocjitsu/isa/arch/amdgpu/rdna4/isa.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <memory>

namespace {
using namespace rocjitsu;

constexpr uint32_t SGPRS_PER_WF = 106;
constexpr uint32_t VGPRS_PER_WF = 256;
constexpr uint32_t DST_SENTINEL = 0xCAFEF00Du;

// The production RDNA4 factory uses its default Wave32 form. Exercise the
// supported Wave64 path with a test-only ISA trait so upper-half mask bits are
// observable by the generated instruction body.
struct Rdna4Wave64CarryTestIsa : rdna4::Isa {
  static constexpr uint32_t WF_SIZE = 64;
  static constexpr uint32_t WF_SIZE_MAX = 64;
};

static_assert(GpuIsa<Rdna4Wave64CarryTestIsa>);

enum class CarryOp { Add, Subtract, ReverseSubtract };
// Wave32 reads and writes one mask register. Wave64 uses an SGPR pair.
template <int WaveSize>
void check_carry_operands(IsaFamily arch, uint32_t opcode, CarryOp operation, bool has_carry_in) {
  const uint32_t marker = arch == IsaFamily::Cdna4 ? 0x34 : 0x35;
  const uint32_t words[] = {(marker << 26) | (opcode << 16) | 2u,
                            256u | (257u << 9) | ((has_carry_in ? 2u : 0u) << 18)};
  auto decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);

  amdgpu::GpuMemory memory("carry_mem");
  amdgpu::L2Cache cache("carry_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = SGPRS_PER_WF;
  cfg.vgprs_per_wf = VGPRS_PER_WF;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  if (arch == IsaFamily::Rdna4 && WaveSize == 64) {
    cu = std::make_unique<
        amdgpu::IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, Rdna4Wave64CarryTestIsa>>(
        "carry_cu", cfg, &memory, &cache);
  } else {
    test::initialize_compute_unit(cu, "carry_cu", cfg, &memory, &cache);
  }
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(wave->wf_size(), WaveSize);
  constexpr uint64_t carry = 0xa5a50000'00000009ULL;
  constexpr uint64_t exec = 0xfffffff7'fffffffdULL;
  const auto sb = wave->sgpr_alloc().base;
  const auto vb = wave->vgpr_alloc().base;
  wave->set_exec(exec);
  wave->set_vcc(0);
  cu->write_sgpr(sb, 0);
  cu->write_sgpr(sb + 1, DST_SENTINEL);
  cu->write_sgpr(sb + 2, static_cast<uint32_t>(carry));
  cu->write_sgpr(sb + 3, static_cast<uint32_t>(carry >> 32));
  // Overflow on a different bit in each SDST word, even without carry-in.
  auto source_b = [](int lane) { return lane == 4 || lane == 40 ? 1u : (lane & 2) ? 5u : 0u; };
  for (int lane = 0; lane < WaveSize; ++lane) {
    cu->write_vgpr(vb, lane, (lane & 2) ? 2u : UINT32_MAX);
    cu->write_vgpr(vb + 1, lane, source_b(lane));
    cu->write_vgpr(vb + 2, lane, DST_SENTINEL);
  }
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wave).succeeded());

  uint64_t carry_out = 0;
  for (int lane = 0; lane < WaveSize; ++lane) {
    uint32_t expected = DST_SENTINEL;
    if ((exec >> lane) & 1) {
      const int64_t a = (lane & 2) ? 2u : UINT32_MAX;
      const int64_t b = source_b(lane);
      const int64_t cin = has_carry_in && ((carry >> lane) & 1);
      const auto wide = operation == CarryOp::Add        ? a + b + cin
                        : operation == CarryOp::Subtract ? a - b - cin
                                                         : b - a - cin;
      expected = uint32_t(wide);
      if (wide < 0 || wide > UINT32_MAX) {
        carry_out |= uint64_t{1} << lane;
      }
    }
    EXPECT_EQ(cu->read_vgpr(vb + 2, lane), expected) << "lane " << lane;
  }
  EXPECT_EQ(cu->read_sgpr(sb) & static_cast<uint32_t>(exec), static_cast<uint32_t>(carry_out));
  if constexpr (WaveSize == 64) {
    EXPECT_EQ(cu->read_sgpr(sb + 1) & (exec >> 32), carry_out >> 32);
  } else {
    EXPECT_EQ(cu->read_sgpr(sb + 1), DST_SENTINEL);
  }
}

template <int WaveSize> void check_carry_ops(IsaFamily arch) {
  const bool cdna4 = arch == IsaFamily::Cdna4;
  for (bool cin : {false, true}) {
    if (!cdna4 && !cin) {
      continue;
    }
    const uint32_t first = cdna4 ? (cin ? 284 : 281) : 288;
    check_carry_operands<WaveSize>(arch, first, CarryOp::Add, cin);
    check_carry_operands<WaveSize>(arch, first + 1, CarryOp::Subtract, cin);
    check_carry_operands<WaveSize>(arch, first + 2, CarryOp::ReverseSubtract, cin);
  }
}
TEST(Vop3CarryDecoded, Cdna4MaskOperands) { check_carry_ops<64>(IsaFamily::Cdna4); }
TEST(Vop3CarryDecoded, Rdna3MaskOperands) { check_carry_ops<32>(IsaFamily::Rdna3); }
TEST(Vop3CarryDecoded, Gfx1250Wave32MaskOperands) { check_carry_ops<32>(IsaFamily::Cdna5); }
TEST(Vop3CarryDecoded, Rdna4Wave64MaskOperands) { check_carry_ops<64>(IsaFamily::Rdna4); }
} // namespace
