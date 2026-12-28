// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Guest FP rounding must preserve host controls and previously raised exceptions.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "scoped_fp_environment.h"
#include "util/host_target.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <array>
#include <cfenv>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <tuple>

#if RJ_HOST_ARCH_X86
#include <xmmintrin.h>
#endif

namespace {
using namespace rocjitsu;

std::array<uint32_t, 2> encoding(IsaFamily arch, unsigned operation) {
  // CDNA2 through CDNA4 share these opcode numbers.
  const std::array<uint16_t, 3> older_ops = {cdna2::kVPkAddF32Vop3p, cdna2::kVPkMulF32Vop3p,
                                             cdna2::kVPkFmaF32Vop3p};
  const auto older = [&](auto builder, auto fields) {
    fields.vdst = 6;
    fields.src0 = 256;
    fields.src1 = 258;
    fields.src2 = 260;
    return builder(older_ops[operation], fields);
  };
  std::array<uint32_t, 2> words{};
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna2:
    words = older(cdna2::build_vop3p, cdna2::Vop3pBuilderFields{});
    break;
  case rocjitsu::IsaFamily::Cdna3:
    words = older(cdna3::build_vop3p, cdna3::Vop3pBuilderFields{});
    break;
  case rocjitsu::IsaFamily::Cdna4:
    words = older(cdna4::build_vop3p, cdna4::Vop3pBuilderFields{});
    break;
  case rocjitsu::IsaFamily::Cdna5: {
    const std::array<uint16_t, 3> ops = {cdna5::kVPkAddF32Vop3p, cdna5::kVPkMulF32Vop3p,
                                         cdna5::kVPkFmaF32Vop3p};
    words = cdna5::build_vop3p(ops[operation], {.vdst = 6, .src0 = 256, .src1 = 258, .src2 = 260});
    break;
  }
  default:
    ADD_FAILURE() << "unsupported architecture";
  }
  return words;
}

class PackedF32HostControls : public testing::TestWithParam<std::tuple<IsaFamily, unsigned>> {};

TEST_P(PackedF32HostControls, LeavesHostControlsUnchanged) {
  const auto [arch, operation] = GetParam();
  const auto words = encoding(arch, operation);
  auto decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);

  amdgpu::GpuMemory memory("packed_f32_memory");
  amdgpu::L2Cache cache("packed_f32_cache");
  cache.set_backing_memory(&memory);
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = arch;
  config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactBestEffort;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  test::initialize_compute_unit(cu, "packed_f32", config, &memory, &cache);
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(0, 0, 106, 256);
  ASSERT_NE(wave, nullptr);
  const auto base = wave->vgpr_alloc().base;
  cu->write_vgpr(base, 0, 0x3f800001);
  cu->write_vgpr(base + 2, 0, 0x3f800001);
  cu->write_vgpr(base + 4, 0, 0x33800000);
  wave->set_mode_raw(0xf1); // Guest FP32 rounds toward positive infinity.
  wave->set_exec(1);

  ScopedDefaultFpEnvironment saved;
  ASSERT_EQ(std::feraiseexcept(FE_DIVBYZERO), 0);
#if RJ_HOST_ARCH_X86
  const uint32_t controls = _mm_getcsr() & ~0x3fu;
#endif
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wave).succeeded());
  EXPECT_EQ(std::fegetround(), FE_TONEAREST);
  EXPECT_NE(std::fetestexcept(FE_DIVBYZERO), 0);
#if RJ_HOST_ARCH_X86
  EXPECT_EQ(_mm_getcsr() & ~0x3fu, controls);
#endif
}

INSTANTIATE_TEST_SUITE_P(
    Cdna, PackedF32HostControls,
    testing::Combine(testing::Values(rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                                     rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5),
                     testing::Values(0u, 1u, 2u)));
} // namespace
