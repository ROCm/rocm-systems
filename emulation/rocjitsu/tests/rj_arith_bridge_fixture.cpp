// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rj_arith_bridge_fixture.h"

#include "compute_unit_test_util.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_float_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_wide_conversion_exec.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"

#include <gtest/gtest.h>

#include <utility>

namespace rocjitsu::amdgpu::arith_test {
namespace {

// Match the fixture's execution table to its decoder and compute unit.
const IsaExecutionBackend *bridge_backend(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Rdna1:
    return &rdna1::execution_backend();
  case rocjitsu::IsaFamily::Rdna2:
    return &rdna2::execution_backend();
  case rocjitsu::IsaFamily::Rdna3_5:
    return &rocjitsu::rdna3_5::execution_backend();
  case rocjitsu::IsaFamily::Rdna3:
    return &rdna3::execution_backend();
  case rocjitsu::IsaFamily::Rdna4:
    return &rdna4::execution_backend();
  case rocjitsu::IsaFamily::Cdna1:
    return &rocjitsu::cdna1::execution_backend();
  case rocjitsu::IsaFamily::Cdna2:
    return &cdna2::execution_backend();
  case rocjitsu::IsaFamily::Cdna3:
    return &cdna3::execution_backend();
  case rocjitsu::IsaFamily::Cdna4:
    return &cdna4::execution_backend();
  case rocjitsu::IsaFamily::Cdna5:
    return &cdna5::execution_backend();
  default:
    return nullptr;
  }
}

} // namespace

BridgeFixture::BridgeFixture(bool rdna3, uint32_t lanes, ArithmeticPolicy policy, uint32_t vgprs)
    : BridgeFixture(rdna3 ? rocjitsu::IsaFamily::Rdna3 : rocjitsu::IsaFamily::Rdna4, lanes, policy,
                    vgprs) {}

BridgeFixture::BridgeFixture(rocjitsu::IsaFamily arch, uint32_t lanes, ArithmeticPolicy policy,
                             uint32_t vgprs, uint32_t sgprs)
    : backend(bridge_backend(arch)) {
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.arithmetic = policy;
  decoder = Decoder::create(config.arch);
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  rocjitsu::test::initialize_compute_unit(cu, "rj_arith_bridge", config, &memory, &l2);
  if (!cu) {
    return;
  }
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto observer = std::make_unique<WriteRecorder>();
  recorder = observer.get();
  group->add(std::move(observer));
  cu->set_plugin_group(group);
  wave = cu->dispatch_wf(0, 0, sgprs, vgprs, lanes);
  if (!wave) {
    ADD_FAILURE() << "Could not dispatch fixture wave";
    return;
  }
  for (uint32_t reg = 0; reg < 24; ++reg) {
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      cu->write_vgpr(base() + reg, lane, reg < 16 ? 0x3c003c00u : 0u);
    }
  }
}

BridgeFixture::~BridgeFixture() = default;

void check_indexed_vop3_reads() {
  BridgeFixture fixture(rocjitsu::IsaFamily::Cdna4, 64, {}, 16);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  fixture.cu->set_plugin_group(nullptr);
  fixture.recorder = nullptr;
  auto &wave = *fixture.wave;
  auto &cu = *fixture.cu;
  wave.set_exec(1ULL << 63);
  cu.write_sgpr(wave.sgpr_alloc().base + 5, 7);
  for (unsigned reg : {0u, 2u, 3u, 4u, 15u, 17u}) {
    cu.write_vgpr(fixture.base() + reg, 63, 10 + reg);
  }
  const auto words = cdna4::build_vop3(cdna4::kVMulLoU32Vop3, {.vdst = 1, .src0 = 258, .src1 = 5});
  auto inst = fixture.decoder->decode_window(words);
  ASSERT_TRUE(inst.succeeded());
  RegisterAccess registers(wave);
  cdna4::Operand pair(64, cdna4::OperandType::OPR_SRC, 258);
  pair.set_vgpr_msb_role(VgprMsbRole::Src0);
  for (unsigned index : {0u, 1u, 13u, 15u}) {
    SCOPED_TRACE(index);
    wave.set_mode_raw(index ? Wavefront::GPR_IDX_EN_BIT : 0u);
    wave.set_m0((1u << 12) | index); // Index SRC0 only.
    ASSERT_TRUE(cu.execute_instruction(inst.value().get(), wave).succeeded());
    // The indexed V17 is physically backed but outside the allocation, so reads V0.
    const unsigned reg = index == 15 ? 0 : 2 + index;
    EXPECT_EQ(cu.read_vgpr(fixture.base() + 1, 63), 7u * (10 + reg));
    EXPECT_EQ(cu.read_vgpr(fixture.base() + 1, 0), 0x3c003c00u);
    arith::VectorInput64 input(registers, wave, pair, wave.exec());
    EXPECT_EQ(input.data[0][63], 10 + reg);
    // A pair beginning at V15 keeps its low word and substitutes V0 for its high word.
    EXPECT_EQ(input.data[1][63], 10 + (index >= 13 ? 0 : 3 + index));
  }
}

void check_fp8_sdwa_pending_failure() {
  BridgeFixture fixture(rocjitsu::IsaFamily::Cdna4, 64);
  fixture.wave->set_exec(1);
  fixture.wave->report_instruction_execution_error(
      InstructionExecutionError::InvalidRegisterAccess);
  cdna4::Operand a(32, cdna4::OperandType::OPR_VGPR, 0);
  cdna4::Operand d(32, cdna4::OperandType::OPR_VGPR, 16);
  int inst = 0;
  arith::execute_fp8_widen_sdwa(inst, *fixture.wave, rj_internal_arith_v_cvt_f32_fp8_w32_gfx950,
                                rj_internal_arith_v_cvt_f32_fp8_w64_gfx950, d, a);
  EXPECT_EQ(fixture.cu->read_vgpr(fixture.base() + 16, 0), 0U);
  EXPECT_TRUE(fixture.recorder->writes.empty());
}

void check_bf16_sdwa_pending_failure() {
  BridgeFixture fixture(rocjitsu::IsaFamily::Cdna4, 64);
  fixture.wave->set_exec(1);
  fixture.wave->report_instruction_execution_error(
      InstructionExecutionError::InvalidRegisterAccess);
  cdna4::Operand a(32, cdna4::OperandType::OPR_VGPR, 0);
  cdna4::Operand d(32, cdna4::OperandType::OPR_VGPR, 16);
  int inst = 0;
  const uint64_t flags =
      arith::float32_flags(*fixture.wave, fixture.cu->arithmetic_flags(), /*rdna3=*/true);
  arith::execute_bf16_widen_sdwa(inst, *fixture.wave, rj_internal_arith_v_cvt_f32_bf16_w32_gfx950,
                                 rj_internal_arith_v_cvt_f32_bf16_w64_gfx950, flags, d, a);
  EXPECT_EQ(fixture.cu->read_vgpr(fixture.base() + 16, 0), 0U);
  EXPECT_TRUE(fixture.recorder->writes.empty());
}

void widen_cdna4_fp6(BridgeFixture &fixture, uint32_t destination, uint32_t source) {
  cdna4::Operand scale(32, cdna4::OperandType::OPR_SRC, 263);
  arith::execute_wide_scaled_widen(*fixture.wave,
                                   rj_internal_arith_v_cvt_scalef32_pk32_f32_fp6_w32_gfx950,
                                   rj_internal_arith_v_cvt_scalef32_pk32_f32_fp6_w64_gfx950,
                                   fixture.cu->arithmetic_flags(), destination, source, scale, 32);
}

void check_fp6_narrow_register_bounds() {
  for (int invalid_operand : {0, 1, 2}) {
    BridgeFixture fixture(rocjitsu::IsaFamily::Cdna4, 64);
    fixture.wave->set_exec(~0ULL);
    // CDNA physical backing includes accumulator storage beyond encoded VGPRs.
    uint32_t valid = fixture.base();
    uint32_t invalid = valid + fixture.cu->vgpr_allocation_block_size() - 4;
    cdna4::Operand scale(32, cdna4::OperandType::OPR_SRC, 304);
    fixture.recorder->reads.clear();
    fixture.recorder->writes.clear();
    arith::execute_wide_scaled_narrow<true>(
        *fixture.wave, rj_internal_arith_v_cvt_scalef32_2xpk16_fp6_f32_w32_gfx950,
        rj_internal_arith_v_cvt_scalef32_2xpk16_fp6_f32_w64_gfx950, fixture.cu->arithmetic_flags(),
        invalid_operand == 0 ? invalid : valid, invalid_operand == 1 ? invalid : valid,
        invalid_operand == 2 ? invalid : valid, 16, true, nullptr, scale);
    EXPECT_TRUE(fixture.recorder->reads.empty());
    EXPECT_TRUE(fixture.recorder->writes.empty());
  }
  for (bool invalid_destination : {false, true}) {
    BridgeFixture fixture(rocjitsu::IsaFamily::Cdna5, 32);
    fixture.wave->set_exec(~0U);
    uint32_t valid = fixture.base();
    uint32_t invalid = valid + fixture.cu->vgpr_allocation_block_size() - 2;
    cdna5::Operand scale(32, cdna5::OperandType::OPR_SRC, 304);
    fixture.recorder->reads.clear();
    fixture.recorder->writes.clear();
    arith::execute_wide_scaled_narrow<false, true>(
        *fixture.wave, rj_internal_arith_v_cvt_scalef32_pk16_fp6_f32_w32_gfx1250, nullptr,
        fixture.cu->arithmetic_flags(), invalid_destination ? invalid : valid,
        invalid_destination ? valid : invalid, 0, 16, false, nullptr, scale);
    EXPECT_TRUE(fixture.recorder->reads.empty());
    EXPECT_TRUE(fixture.recorder->writes.empty());
  }
}

void check_gfx1250_tanh_dpp() {
  BridgeFixture fixture(rocjitsu::IsaFamily::Cdna5);
  fixture.wave->set_exec((1U << 0) | (1U << 16) | (1U << 17));
  fixture.cu->write_vgpr(fixture.base(), 16, 0x7f800000U);
  cdna5::Vop1VopDpp16MachineInst raw{};
  raw.src0 = SRC_DPP;
  raw.vsrc0 = 0;
  raw.vdst = 1;
  raw.dpp_ctrl = dpp::ROW_SHR1;
  raw.fi = 1;
  raw.bank_mask = 0xf;
  raw.row_mask = 2;
  cdna5::VTanhF32Vop1 instruction(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  fixture.recorder->writes.clear();
  instruction.execute_impl(*fixture.wave);
  ASSERT_FALSE(fixture.wave->instruction_execution_failed());
  uint64_t writes = 0;
  for (const auto &write : fixture.recorder->writes) {
    writes |= write.lanes;
  }
  EXPECT_EQ(writes, 1ULL << 17);
  EXPECT_EQ(fixture.cu->read_vgpr(fixture.base() + 1, 17), 0x3f800000U);
  EXPECT_EQ(fixture.wave->trapsts(), 0U);
}

} // namespace rocjitsu::amdgpu::arith_test
